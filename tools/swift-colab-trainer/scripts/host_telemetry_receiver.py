#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, Literal, TypedDict, cast

type EventKind = Literal["train", "finetune", "telemetry", "bench", "resource", "rollback", "abort", "summary", "tick"]
type JSONScalar = str | int | float | bool | None

MAX_BODY_BYTES: Final[int] = 1_048_576
MAX_PULL_BYTES: Final[int] = 4_194_304
MAX_JSON_DEPTH: Final[int] = 16
MAX_ABS_NUMERIC: Final[float] = 1e30
MAX_INT64: Final[int] = (1 << 63) - 1
MAX_CONCURRENT_REQUESTS: Final[int] = 16
SOCKET_TIMEOUT_SECONDS: Final[float] = 10.0
DEFAULT_HOST: Final[str] = "127.0.0.1"
DEFAULT_PORT: Final[int] = 8787
DEFAULT_REPLAY_WINDOW_SECONDS: Final[int] = 300
DEFAULT_OUTPUT_PATH: Final[Path] = Path(".basalt/colab-telemetry.jsonl")
ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
SESSION_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
REMOTE_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_./-]{1,256}$")
VALID_MODES: Final[frozenset[str]] = frozenset({"train", "finetune", "telemetry", "bench"})
NONFINITE_TOKENS: Final[frozenset[str]] = frozenset({"NaN", "Infinity", "-Infinity"})


class StepMetricsPayload(TypedDict, total=False):
    step: int
    loss: float | str
    gradNorm: float | str
    learningRate: float | str
    tokensPerSecond: float | str
    stepDurationMs: float | str
    isFinite: bool


class ResourcePayload(TypedDict, total=False):
    gpuName: str | None
    gpuUtilPercent: float | None
    gpuMemUsedMB: float | None
    gpuMemTotalMB: float | None
    gpuTempC: float | None
    freeDiskGB: float | None
    rssMB: float | None


class TelemetryEnvelopePayload(TypedDict, total=False):
    runID: str
    generationID: str
    seq: int
    epoch: int
    mode: str
    timestampUnix: float
    kind: str
    metrics: StepMetricsPayload | None
    resources: ResourcePayload | None
    message: str | None


class SummaryResponse(TypedDict):
    accepted: int
    duplicates: int
    rejected: int
    runs: dict[str, int]
    lastLossByRun: dict[str, float]


class ReceiverConfig(TypedDict):
    host: str
    port: int
    outputPath: Path
    hmacSecret: bytes | None
    allowUnauthenticatedLoopback: bool
    replayWindowSeconds: int
    maxBodyBytes: int


def _reject_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON constant not allowed: {token}")


def _within_depth(obj: object, max_depth: int) -> bool:
    stack: list[tuple[object, int]] = [(obj, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            return False
        if isinstance(current, dict):
            for value in current.values():
                if isinstance(value, (dict, list)):
                    stack.append((value, depth + 1))
        elif isinstance(current, list):
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
    return True


def _safe_float(value: object, *, allow_nonfinite_string: bool = False) -> tuple[bool, float | str | None]:
    if isinstance(value, str) and allow_nonfinite_string and value in NONFINITE_TOKENS:
        return True, value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False, None
    try:
        num = float(value)
    except OverflowError:
        return False, None
    if not math.isfinite(num) or abs(num) > MAX_ABS_NUMERIC:
        return False, None
    return True, num


def _validate_metrics(raw: object) -> tuple[bool, str]:
    if raw is None:
        return True, "ok"
    if not isinstance(raw, dict):
        return False, "metrics must be an object"
    step = raw.get("step")
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0 or step > MAX_INT64):
        return False, "invalid metrics.step"
    is_finite = raw.get("isFinite")
    if is_finite is not None and not isinstance(is_finite, bool):
        return False, "invalid metrics.isFinite"
    for field in ("loss", "gradNorm", "learningRate", "tokensPerSecond", "stepDurationMs"):
        if field in raw:
            ok, _ = _safe_float(raw[field], allow_nonfinite_string=True)
            if not ok:
                return False, f"invalid metrics.{field}"
    return True, "ok"


def _validate_resources(raw: object) -> tuple[bool, str]:
    if raw is None:
        return True, "ok"
    if not isinstance(raw, dict):
        return False, "resources must be an object"
    gpu_name = raw.get("gpuName")
    if gpu_name is not None and (not isinstance(gpu_name, str) or len(gpu_name) > 128):
        return False, "invalid resources.gpuName"
    for field in ("gpuUtilPercent", "gpuMemUsedMB", "gpuMemTotalMB", "gpuTempC", "freeDiskGB", "rssMB"):
        if field in raw and raw[field] is not None:
            ok, _ = _safe_float(raw[field], allow_nonfinite_string=False)
            if not ok:
                return False, f"invalid resources.{field}"
    return True, "ok"


def verify_hmac_signature(
    *,
    secret: bytes,
    timestamp_header: str,
    raw_body: bytes,
    signature_header: str,
    now_unix: float,
    replay_window_seconds: int,
) -> tuple[bool, str]:
    try:
        ts_val = int(timestamp_header)
    except ValueError:
        return False, "invalid timestamp header"
    if abs(now_unix - float(ts_val)) > float(replay_window_seconds):
        return False, "timestamp outside replay window"
    signed = f"{ts_val}.".encode("utf-8") + raw_body
    expected = hmac.new(secret, signed, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature_header.lower()):
        return False, "hmac signature mismatch"
    return True, "ok"


def parse_envelope(raw_body: bytes) -> tuple[TelemetryEnvelopePayload | None, str]:
    try:
        parsed_obj: object = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        return None, f"invalid json: {exc}"
    if not _within_depth(parsed_obj, MAX_JSON_DEPTH):
        return None, "json nesting depth exceeded"
    if not isinstance(parsed_obj, dict):
        return None, "payload must be a JSON object"
    run_id = parsed_obj.get("runID")
    gen_id = parsed_obj.get("generationID")
    seq = parsed_obj.get("seq")
    epoch = parsed_obj.get("epoch")
    mode = parsed_obj.get("mode")
    kind = parsed_obj.get("kind")
    if not isinstance(run_id, str) or not ID_RE.fullmatch(run_id):
        return None, "invalid runID"
    if not isinstance(gen_id, str) or not ID_RE.fullmatch(gen_id):
        return None, "invalid generationID"
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0 or seq > MAX_INT64:
        return None, "invalid seq"
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0 or epoch > MAX_INT64:
        return None, "invalid epoch"
    if not isinstance(mode, str) or mode not in VALID_MODES:
        return None, "invalid mode"
    if not isinstance(kind, str) or not kind or len(kind) > 64:
        return None, "invalid kind"
    ts_raw = parsed_obj.get("timestampUnix")
    if ts_raw is not None:
        ok, _ = _safe_float(ts_raw, allow_nonfinite_string=False)
        if not ok:
            return None, "invalid timestampUnix"
    msg = parsed_obj.get("message")
    if msg is not None and (not isinstance(msg, str) or len(msg) > 1024):
        return None, "invalid message"
    ok_m, err_m = _validate_metrics(parsed_obj.get("metrics"))
    if not ok_m:
        return None, err_m
    ok_r, err_r = _validate_resources(parsed_obj.get("resources"))
    if not ok_r:
        return None, err_r
    return cast(TelemetryEnvelopePayload, parsed_obj), "ok"


type DedupKey = tuple[str, str, int, int]


def _envelope_key(envelope: TelemetryEnvelopePayload) -> DedupKey:
    return (
        envelope.get("runID", ""),
        envelope.get("generationID", ""),
        int(envelope.get("epoch", 0)),
        int(envelope.get("seq", 0)),
    )


class TelemetryStore:
    def __init__(self, output_path: Path) -> None:
        self._output_path: Path = output_path
        self._lock: threading.Lock = threading.Lock()
        self._seen: set[DedupKey] = set()
        self._accepted: int = 0
        self._duplicates: int = 0
        self._rejected: int = 0
        self._runs: dict[str, int] = {}
        self._last_loss_by_run: dict[str, float] = {}
        self._load_existing()

    def _record_loss(self, run_id: str, envelope: TelemetryEnvelopePayload) -> None:
        metrics = envelope.get("metrics")
        if isinstance(metrics, dict):
            loss = metrics.get("loss")
            ok, parsed = _safe_float(loss, allow_nonfinite_string=False)
            if ok and isinstance(parsed, float):
                self._last_loss_by_run[run_id] = parsed

    def _load_existing(self) -> None:
        if not self._output_path.exists():
            return
        with self._output_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                env, err = parse_envelope(stripped.encode("utf-8"))
                if env is None or err != "ok":
                    continue
                key = _envelope_key(env)
                if key in self._seen:
                    continue
                self._seen.add(key)
                run_id = key[0]
                self._runs[run_id] = self._runs.get(run_id, 0) + 1
                self._accepted += 1
                self._record_loss(run_id, env)

    def record_rejected(self) -> None:
        with self._lock:
            self._rejected += 1

    def append(self, envelope: TelemetryEnvelopePayload) -> Literal["accepted", "duplicate"]:
        key = _envelope_key(envelope)
        run_id = key[0]
        encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            if key in self._seen:
                self._duplicates += 1
                return "duplicate"
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            with self._output_path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            self._seen.add(key)
            self._accepted += 1
            self._runs[run_id] = self._runs.get(run_id, 0) + 1
            self._record_loss(run_id, envelope)
            return "accepted"

    def summary(self) -> SummaryResponse:
        with self._lock:
            return SummaryResponse(
                accepted=self._accepted,
                duplicates=self._duplicates,
                rejected=self._rejected,
                runs=dict(self._runs),
                lastLossByRun=dict(self._last_loss_by_run),
            )


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        max_concurrent: int = MAX_CONCURRENT_REQUESTS,
    ) -> None:
        self._sem: threading.BoundedSemaphore = threading.BoundedSemaphore(max_concurrent)
        super().__init__(server_address, handler_class)

    def process_request(self, request: object, client_address: object) -> None:
        if not self._sem.acquire(blocking=False):
            self.shutdown_request(request)  # type: ignore[arg-type]
            return
        try:
            super().process_request(request, client_address)  # type: ignore[arg-type]
        except Exception:
            self._sem.release()
            raise

    def process_request_thread(self, request: object, client_address: object) -> None:
        try:
            super().process_request_thread(request, client_address)  # type: ignore[arg-type]
        finally:
            self._sem.release()


def _authorize_request(handler: BaseHTTPRequestHandler, config: ReceiverConfig, signed_body: bytes, now_unix: float) -> tuple[bool, str]:
    secret = config["hmacSecret"]
    if secret is None:
        if config["allowUnauthenticatedLoopback"]:
            return True, "ok"
        return False, "authentication required"
    ts_header = handler.headers.get("X-Basalt-Timestamp", "")
    sig_header = handler.headers.get("X-Basalt-Signature", "")
    return verify_hmac_signature(
        secret=secret,
        timestamp_header=ts_header,
        raw_body=signed_body,
        signature_header=sig_header,
        now_unix=now_unix,
        replay_window_seconds=config["replayWindowSeconds"],
    )


def make_handler(
    store: TelemetryStore,
    config: ReceiverConfig,
    clock_fn: Callable[[], float] = time.time,
) -> type[BaseHTTPRequestHandler]:
    class TelemetryHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(SOCKET_TIMEOUT_SECONDS)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def _send_json(self, status: HTTPStatus, payload: dict[str, object] | SummaryResponse) -> None:
            raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
            elif self.path == "/summary":
                ok, reason = _authorize_request(self, config, b"GET /summary", clock_fn())
                if not ok:
                    store.record_rejected()
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": reason})
                    return
                self._send_json(HTTPStatus.OK, store.summary())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/telemetry":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            content_len_header = self.headers.get("Content-Length")
            if content_len_header is None:
                store.record_rejected()
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "missing Content-Length"})
                return
            try:
                content_len = int(content_len_header)
            except ValueError:
                store.record_rejected()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
                return
            if content_len < 0 or content_len > config["maxBodyBytes"]:
                store.record_rejected()
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"})
                return
            raw_body = self.rfile.read(content_len)
            if len(raw_body) != content_len:
                store.record_rejected()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "truncated body"})
                return
            ok, reason = _authorize_request(self, config, raw_body, clock_fn())
            if not ok:
                store.record_rejected()
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": reason})
                return
            env, err = parse_envelope(raw_body)
            if env is None:
                store.record_rejected()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                return
            try:
                result = store.append(env)
            except ValueError as exc:
                store.record_rejected()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            key = _envelope_key(env)
            self._send_json(
                HTTPStatus.OK,
                {"status": result, "runID": key[0], "generationID": key[1], "epoch": key[2], "seq": key[3]},
            )

    return TelemetryHandler


def pull_spool_from_colab(
    *,
    session: str,
    remote_spool: str,
    store: TelemetryStore,
    output_path: Path,
    colab_config: str | None = None,
) -> tuple[int, int]:
    if not SESSION_RE.fullmatch(session):
        raise ValueError(f"invalid session name: {session}")
    if not REMOTE_PATH_RE.fullmatch(remote_spool) or ".." in remote_spool:
        raise ValueError(f"invalid remote spool path: {remote_spool}")
    cursor_path = output_path.with_suffix(output_path.suffix + ".pull_cursor.json")
    cursor_key = f"{session}::{remote_spool}"
    cursors: dict[str, dict[str, object]] = {}
    if cursor_path.exists():
        try:
            loaded = json.loads(cursor_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cursors = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError):
            cursors = {}
    entry = cursors.get(cursor_key, {})
    saved_offset = int(entry["offset"]) if isinstance(entry.get("offset"), int) and not isinstance(entry.get("offset"), bool) and int(entry["offset"]) >= 0 else 0
    saved_prefix = str(entry.get("prefix_sha256", "")) if isinstance(entry.get("prefix_sha256"), str) else ""
    cmd: list[str] = ["colab"]
    if colab_config:
        cmd.extend(["--config", colab_config])
    cmd.extend(["exec", "-s", session, "--timeout", "18"])
    probe = (
        "import hashlib, json\n"
        "from pathlib import Path\n"
        f"p = Path({remote_spool!r})\n"
        f"off = {saved_offset}\n"
        f"prev_prefix = {saved_prefix!r}\n"
        f"cap = {MAX_PULL_BYTES}\n"
        "if not p.exists():\n"
        "    print(json.dumps({'offset': 0, 'size': 0, 'prefix_sha256': '', 'chunk': ''}))\n"
        "else:\n"
        "    size = p.stat().st_size\n"
        "    with p.open('rb') as h:\n"
        "        prefix = h.read(4096)\n"
        "        cur_prefix = hashlib.sha256(prefix).hexdigest()\n"
        "        if off > size or (prev_prefix and cur_prefix != prev_prefix):\n"
        "            off = 0\n"
        "        h.seek(off)\n"
        "        data = h.read(cap)\n"
        "    nl = data.rfind(b'\\n')\n"
        "    complete = data[:nl+1] if nl >= 0 else b''\n"
        "    print(json.dumps({'offset': off + len(complete), 'size': size, 'prefix_sha256': cur_prefix, 'chunk': complete.decode('utf-8', errors='replace')}))\n"
    )
    res = subprocess.run(cmd, input=probe, text=True, capture_output=True, timeout=20, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"colab pull failed ({res.returncode}): {res.stderr.strip()}")
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    next_offset = int(payload["offset"])
    next_size = int(payload.get("size", next_offset))
    next_prefix = str(payload.get("prefix_sha256", ""))
    chunk = str(payload["chunk"])
    accepted = 0
    duplicates = 0
    for line in chunk.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        env, err = parse_envelope(stripped.encode("utf-8"))
        if env is None or err != "ok":
            store.record_rejected()
            continue
        outcome = store.append(env)
        if outcome == "accepted":
            accepted += 1
        else:
            duplicates += 1
    cursors[cursor_key] = {"size": next_size, "prefix_sha256": next_prefix, "offset": next_offset}
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    cursor_path.write_text(json.dumps(cursors, sort_keys=True), encoding="utf-8")
    return accepted, duplicates


def main() -> int:
    parser = argparse.ArgumentParser(description="Basalt host telemetry receiver for Colab Swift trainer")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--secret-env", default="BASALT_TELEMETRY_SECRET")
    parser.add_argument("--allow-unauthenticated-loopback", action="store_true")
    parser.add_argument("--replay-window", type=int, default=DEFAULT_REPLAY_WINDOW_SECONDS)
    parser.add_argument("--pull-session", default=None)
    parser.add_argument("--remote-spool", default="/content/swift_trainer/telemetry_spool.jsonl")
    parser.add_argument("--colab-config", default=None)
    args = parser.parse_args()

    out_path = Path(args.output)
    store = TelemetryStore(out_path)
    if args.pull_session:
        accepted, duplicates = pull_spool_from_colab(
            session=str(args.pull_session),
            remote_spool=str(args.remote_spool),
            store=store,
            output_path=out_path,
            colab_config=str(args.colab_config) if args.colab_config else None,
        )
        print(json.dumps({"accepted": accepted, "duplicates": duplicates}))
        return 0

    raw_secret = os.environ.get(str(args.secret_env), "")
    secret_bytes = raw_secret.encode("utf-8") if raw_secret else None
    host = str(args.host)
    allow_unauth = bool(args.allow_unauthenticated_loopback)
    if secret_bytes is None:
        if not allow_unauth:
            print(
                f"error: missing HMAC secret in env '{args.secret_env}' (pass --allow-unauthenticated-loopback only for local loopback testing)",
                file=sys.stderr,
            )
            return 2
        if host not in {"127.0.0.1", "localhost", "::1"}:
            print("error: --allow-unauthenticated-loopback is only permitted on loopback hosts", file=sys.stderr)
            return 2
    config = ReceiverConfig(
        host=host,
        port=int(args.port),
        outputPath=out_path,
        hmacSecret=secret_bytes,
        allowUnauthenticatedLoopback=allow_unauth,
        replayWindowSeconds=int(args.replay_window),
        maxBodyBytes=MAX_BODY_BYTES,
    )
    server = BoundedThreadingHTTPServer((config["host"], config["port"]), make_handler(store, config))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
