from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("host_telemetry_receiver.py")
SPEC = importlib.util.spec_from_file_location("host_telemetry_receiver", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
RECEIVER = importlib.util.module_from_spec(SPEC)
sys.modules["host_telemetry_receiver"] = RECEIVER
SPEC.loader.exec_module(RECEIVER)


def _sign(secret: bytes, payload: bytes, ts: str) -> str:
    return hmac.new(secret, f"{ts}.".encode("utf-8") + payload, hashlib.sha256).hexdigest()


class HostTelemetryReceiverTests(unittest.TestCase):
    def test_hmac_verify_and_replay_window(self) -> None:
        secret = b"test-secret"
        body = b'{"runID":"r1","generationID":"g1","seq":1,"epoch":0,"mode":"train","kind":"train"}'
        now = 1_700_000_000.0
        ts = str(int(now))
        sig = _sign(secret, body, ts)
        ok, reason = RECEIVER.verify_hmac_signature(
            secret=secret, timestamp_header=ts, raw_body=body, signature_header=sig, now_unix=now, replay_window_seconds=300
        )
        self.assertTrue(ok, reason)
        stale_ok, _ = RECEIVER.verify_hmac_signature(
            secret=secret, timestamp_header=str(int(now - 900)), raw_body=body, signature_header=sig, now_unix=now, replay_window_seconds=300
        )
        self.assertFalse(stale_ok)
        bad_ok, _ = RECEIVER.verify_hmac_signature(
            secret=secret, timestamp_header=ts, raw_body=body, signature_header="0" * 64, now_unix=now, replay_window_seconds=300
        )
        self.assertFalse(bad_ok)

    def test_strict_validation_rejects_bad_types_and_huge_ints(self) -> None:
        bad_mode = b'{"runID":"r1","generationID":"g1","seq":1,"epoch":0,"mode":["train"],"kind":"train"}'
        env, err = RECEIVER.parse_envelope(bad_mode)
        self.assertIsNone(env)
        self.assertEqual(err, "invalid mode")

        huge_loss = b'{"runID":"r1","generationID":"g1","seq":1,"epoch":0,"mode":"train","kind":"train","metrics":{"loss":' + str(10**320).encode("ascii") + b"}}"
        env2, err2 = RECEIVER.parse_envelope(huge_loss)
        self.assertIsNone(env2)
        self.assertIn("metrics.loss", err2)

        bare_nan = b'{"runID":"r1","generationID":"g1","seq":1,"epoch":0,"mode":"train","kind":"train","metrics":{"loss":NaN}}'
        env3, _ = RECEIVER.parse_envelope(bare_nan)
        self.assertIsNone(env3)

        nan_token = b'{"runID":"r1","generationID":"g1","seq":1,"epoch":0,"mode":"train","kind":"rollback","metrics":{"loss":"NaN"}}'
        env4, err4 = RECEIVER.parse_envelope(nan_token)
        self.assertIsNotNone(env4, err4)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            out_path.write_bytes(huge_loss + b"\n" + nan_token + b"\n")
            reloaded = RECEIVER.TelemetryStore(out_path)
            self.assertEqual(reloaded.summary()["accepted"], 1)

    def test_loopback_http_dedup_epoch_and_summary_auth(self) -> None:
        secret = b"loopback-key"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            store = RECEIVER.TelemetryStore(out_path)
            config: RECEIVER.ReceiverConfig = {
                "host": "127.0.0.1",
                "port": 0,
                "outputPath": out_path,
                "hmacSecret": secret,
                "allowUnauthenticatedLoopback": False,
                "replayWindowSeconds": 300,
                "maxBodyBytes": 4_096,
            }
            server = RECEIVER.BoundedThreadingHTTPServer(("127.0.0.1", 0), RECEIVER.make_handler(store, config))
            port = int(server.server_address[1])
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                ts = str(int(time.time()))
                body_e1 = json.dumps(
                    {
                        "runID": "r-http", "generationID": "g-1", "seq": 7, "epoch": 1, "mode": "train",
                        "timestampUnix": time.time(), "kind": "train", "metrics": {"step": 7, "loss": 1.25},
                    }
                ).encode("utf-8")
                sig_e1 = _sign(secret, body_e1, ts)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/telemetry", data=body_e1,
                    headers={"Content-Type": "application/json", "X-Basalt-Timestamp": ts, "X-Basalt-Signature": sig_e1}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    first = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(first, {"status": "accepted", "runID": "r-http", "generationID": "g-1", "epoch": 1, "seq": 7})

                with urllib.request.urlopen(req, timeout=5) as resp:
                    dup = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(dup["status"], "duplicate")

                body_e2 = json.dumps(
                    {
                        "runID": "r-http", "generationID": "g-2", "seq": 7, "epoch": 2, "mode": "train",
                        "timestampUnix": time.time(), "kind": "train", "metrics": {"step": 7, "loss": 0.95},
                    }
                ).encode("utf-8")
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/telemetry", data=body_e2,
                    headers={"Content-Type": "application/json", "X-Basalt-Timestamp": ts, "X-Basalt-Signature": _sign(secret, body_e2, ts)}, method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5) as resp:
                    second = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(second["status"], "accepted")

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/summary", timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                sum_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/summary",
                    headers={"X-Basalt-Timestamp": ts, "X-Basalt-Signature": _sign(secret, b"GET /summary", ts)}, method="GET",
                )
                with urllib.request.urlopen(sum_req, timeout=5) as resp:
                    summary = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(summary["accepted"], 2)
                self.assertEqual(summary["duplicates"], 1)
                self.assertAlmostEqual(summary["lastLossByRun"]["r-http"], 0.95)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_deny_by_default_without_secret_or_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            env = {k: v for k, v in os.environ.items() if k != "BASALT_TELEMETRY_SECRET"}
            refused = subprocess.run([sys.executable, str(MODULE_PATH), "--output", str(out_path)], env=env, capture_output=True, text=True, timeout=5, check=False)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("missing HMAC secret", refused.stderr)
            non_loopback = subprocess.run(
                [sys.executable, str(MODULE_PATH), "--host", "0.0.0.0", "--allow-unauthenticated-loopback", "--output", str(out_path)],
                env=env, capture_output=True, text=True, timeout=5, check=False,
            )
            self.assertNotEqual(non_loopback.returncode, 0)
            self.assertIn("loopback", non_loopback.stderr)

    def test_pull_spool_detects_same_size_rotation_and_keys_by_session(self) -> None:
        from unittest.mock import patch

        e_a = json.dumps({"runID": "r1", "generationID": "g1", "seq": 1, "epoch": 0, "mode": "train", "kind": "tick"})
        e_b = json.dumps({"runID": "r1", "generationID": "g1", "seq": 2, "epoch": 0, "mode": "train", "kind": "tick"})
        e_c = json.dumps({"runID": "r1", "generationID": "g1", "seq": 3, "epoch": 0, "mode": "train", "kind": "tick"})
        self.assertEqual(len(e_a), len(e_c))
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            remote = Path(tmpdir) / "remote_spool.jsonl"
            remote.write_text(e_a + "\n" + e_b + "\n", encoding="utf-8")
            store = RECEIVER.TelemetryStore(out_path)

            def fake_run(cmd: list[str], input: str, **kwargs: object) -> subprocess.CompletedProcess[str]:
                ns: dict[str, object] = {}
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(input, ns)
                return subprocess.CompletedProcess(cmd, 0, stdout=buf.getvalue(), stderr="")

            with patch.object(RECEIVER.subprocess, "run", side_effect=fake_run):
                a1, d1 = RECEIVER.pull_spool_from_colab(session="s1", remote_spool=str(remote), store=store, output_path=out_path)
                self.assertEqual((a1, d1), (2, 0))
                remote.write_text(e_b + "\n" + e_c + "\n", encoding="utf-8")
                a2, d2 = RECEIVER.pull_spool_from_colab(session="s1", remote_spool=str(remote), store=store, output_path=out_path)
                self.assertEqual((a2, d2), (1, 1))
                a3, d3 = RECEIVER.pull_spool_from_colab(session="s2", remote_spool=str(remote), store=store, output_path=out_path)
                self.assertEqual((a3, d3), (0, 2))
            self.assertEqual(store.summary()["accepted"], 3)

    def test_bounded_server_rejects_excess_before_thread_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            store = RECEIVER.TelemetryStore(out_path)
            cfg: RECEIVER.ReceiverConfig = {
                "host": "127.0.0.1", "port": 0, "outputPath": out_path, "hmacSecret": None,
                "allowUnauthenticatedLoopback": True, "replayWindowSeconds": 300, "maxBodyBytes": 4_096,
            }
            server = RECEIVER.BoundedThreadingHTTPServer(("127.0.0.1", 0), RECEIVER.make_handler(store, cfg), max_concurrent=1)
            try:
                self.assertTrue(server._sem.acquire(blocking=False))
                closed: list[object] = []
                server.shutdown_request = lambda req: closed.append(req)  # type: ignore[method-assign]
                sentinel = object()
                server.process_request(sentinel, ("127.0.0.1", 1234))
                self.assertEqual(closed, [sentinel])
                server._sem.release()
            finally:
                server.server_close()


if __name__ == "__main__":
    unittest.main()
