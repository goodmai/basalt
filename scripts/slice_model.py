#!/usr/bin/env python3
import argparse
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MAX_HEADER_BYTES = 64 * 1024 * 1024
DEFAULT_MERGE_GAP = 65536
REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
LAYER_INDEX_RE = re.compile(
    r"(?:^|\.)(?:layers|h|blocks|decoder_layers|encoder_layers|transformer_blocks)\.(\d+)(?:\.|$)"
)
AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "preprocessor_config.json",
)


class SliceError(RuntimeError):
    pass


def validate_repo_id(repo_id: str) -> str:
    if not REPO_ID_RE.match(repo_id) or ".." in repo_id:
        raise SliceError(f"Invalid Hugging Face repo id: {repo_id!r}")
    return repo_id


def validate_endpoint(endpoint: str) -> str:
    parsed = urllib.parse.urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return endpoint.rstrip("/")
    if parsed.scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return endpoint.rstrip("/")
    raise SliceError(f"Unsafe endpoint URL (expected https:// or localhost): {endpoint!r}")


def auth_headers() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"User-Agent": "basalt-slice-model/1.0"}
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def resolve_contained_path(base_dir: Path, relative_name: str) -> Path:
    if not relative_name or Path(relative_name).is_absolute():
        raise SliceError(f"Refusing non-relative shard path: {relative_name!r}")
    base_real = base_dir.resolve()
    candidate = (base_real / relative_name).resolve()
    try:
        candidate.relative_to(base_real)
    except ValueError as exc:
        raise SliceError(f"Path escapes source directory: {relative_name!r}") from exc
    return candidate


def should_keep_tensor(name: str, num_layers: int) -> bool:
    match = LAYER_INDEX_RE.search(name)
    if match is None:
        return True
    return int(match.group(1)) < num_layers


def parse_safetensors_header(raw_header: bytes, file_size: int | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    if not raw_header or len(raw_header) > MAX_HEADER_BYTES:
        raise SliceError(f"Invalid safetensors header byte length: {len(raw_header)}")
    try:
        parsed = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SliceError(f"Malformed safetensors JSON header: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SliceError("Safetensors header must be a JSON object")

    metadata: dict[str, str] = {}
    raw_meta = parsed.get("__metadata__")
    if isinstance(raw_meta, dict):
        for key, value in raw_meta.items():
            if isinstance(key, str) and isinstance(value, str):
                metadata[key] = value

    tensors: dict[str, Any] = {}
    payload_base = 8 + len(raw_header)
    for name, info in parsed.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise SliceError(f"Invalid tensor entry for {name!r}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            raise SliceError(f"Invalid data_offsets for {name!r}: {offsets!r}")
        if file_size is not None and payload_base + offsets[1] > file_size:
            raise SliceError(f"Tensor {name!r} exceeds file bounds ({payload_base + offsets[1]} > {file_size})")
        tensors[name] = info
    return tensors, metadata


def coalesce_ranges(ranges: list[tuple[int, int]], merge_gap: int) -> list[tuple[int, int]]:
    non_empty = sorted((start, end) for start, end in ranges if end >= start)
    if not non_empty:
        return []
    merged: list[tuple[int, int]] = [non_empty[0]]
    for start, end in non_empty[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1 + merge_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def http_get_bytes(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 30) -> bytes:
    headers = auth_headers()
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise SliceError(f"HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise SliceError(f"Network error fetching {url}: {exc.reason}") from exc


def read_local_header(path: Path) -> tuple[int, dict[str, Any], dict[str, str], int]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise SliceError(f"Truncated safetensors file: {path}")
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > file_size:
            raise SliceError(f"Invalid safetensors header_len={header_len} in {path}")
        raw_header = handle.read(header_len)
    tensors, metadata = parse_safetensors_header(raw_header, file_size=file_size)
    return header_len, tensors, metadata, file_size


def read_remote_header(url: str) -> tuple[int, dict[str, Any], dict[str, str]]:
    prefix = http_get_bytes(url, byte_range=(0, 7))
    if len(prefix) != 8:
        raise SliceError(f"Short header prefix from {url}")
    header_len = struct.unpack("<Q", prefix)[0]
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise SliceError(f"Invalid remote safetensors header_len={header_len} at {url}")
    raw_header = http_get_bytes(url, byte_range=(8, 8 + header_len - 1))
    if len(raw_header) != header_len:
        raise SliceError(f"Short header read from {url}: got {len(raw_header)}, expected {header_len}")
    tensors, metadata = parse_safetensors_header(raw_header, file_size=None)
    return header_len, tensors, metadata


def patch_config(config: dict[str, Any], num_layers: int) -> dict[str, Any]:
    patched = dict(config)
    for key in ("num_hidden_layers", "n_layer", "num_layers"):
        if isinstance(patched.get(key), int) and patched[key] > num_layers:
            patched[key] = num_layers
    text_cfg = patched.get("text_config")
    if isinstance(text_cfg, dict):
        patched_text = dict(text_cfg)
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            if isinstance(patched_text.get(key), int) and patched_text[key] > num_layers:
                patched_text[key] = num_layers
        patched["text_config"] = patched_text
    patched["basalt_sliced"] = True
    return patched


def write_sliced_safetensors(
    out_path: Path,
    tensor_entries: list[tuple[str, dict[str, Any], bytes]],
    metadata: dict[str, str],
    num_layers: int,
) -> int:
    header: dict[str, Any] = {}
    out_meta = dict(metadata)
    out_meta["basalt_sliced"] = "true"
    out_meta["basalt_num_layers"] = str(num_layers)
    header["__metadata__"] = out_meta

    cursor = 0
    ordered_payloads: list[bytes] = []
    for name, info, payload in sorted(tensor_entries, key=lambda item: item[0]):
        size = len(payload)
        header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [cursor, cursor + size],
        }
        ordered_payloads.append(payload)
        cursor += size

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for payload in ordered_payloads:
            handle.write(payload)
    return 8 + len(header_bytes) + cursor


def discover_local_shards(local_dir: Path) -> list[str]:
    index_path = local_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise SliceError("Invalid model.safetensors.index.json weight_map")
        shards = sorted({str(v) for v in weight_map.values()})
        for shard in shards:
            resolve_contained_path(local_dir, shard)
        return shards
    single = local_dir / "model.safetensors"
    if single.is_file():
        return ["model.safetensors"]
    raise SliceError(f"No model.safetensors or model.safetensors.index.json in {local_dir}")


def slice_local_directory(
    local_dir: Path,
    output_dir: Path | None,
    num_layers: int,
    merge_gap: int,
    dry_run: bool,
) -> dict[str, Any]:
    shards = discover_local_shards(local_dir)
    selected_names: list[str] = []
    dropped_names: list[str] = []
    original_bytes = 0
    sliced_payload_bytes = 0
    range_count = 0
    merged_meta: dict[str, str] = {}
    tensor_entries: list[tuple[str, dict[str, Any], bytes]] = []

    for shard_name in shards:
        shard_path = resolve_contained_path(local_dir, shard_name)
        header_len, tensors, meta, _ = read_local_header(shard_path)
        merged_meta.update(meta)
        payload_base = 8 + header_len
        needed: list[tuple[str, dict[str, Any], int, int]] = []
        for name, info in sorted(tensors.items()):
            start, end = info["data_offsets"]
            t_bytes = end - start
            original_bytes += t_bytes
            if should_keep_tensor(name, num_layers):
                selected_names.append(name)
                sliced_payload_bytes += t_bytes
                needed.append((name, info, payload_base + start, payload_base + end - 1))
            else:
                dropped_names.append(name)

        spans = coalesce_ranges([(s, e) for _, _, s, e in needed if e >= s], merge_gap)
        range_count += len(spans)
        if not dry_run and needed:
            with shard_path.open("rb") as handle:
                span_bufs: list[tuple[int, int, bytes]] = []
                for span_start, span_end in spans:
                    handle.seek(span_start)
                    span_bufs.append((span_start, span_end, handle.read(span_end - span_start + 1)))
            for name, info, abs_start, abs_end in needed:
                if abs_end < abs_start:
                    tensor_entries.append((name, info, b""))
                    continue
                for span_start, span_end, buf in span_bufs:
                    if span_start <= abs_start and abs_end <= span_end:
                        rel = abs_start - span_start
                        tensor_entries.append((name, info, buf[rel : rel + (abs_end - abs_start + 1)]))
                        break

    output_files: list[str] = []
    written_bytes = 0
    if not dry_run:
        if output_dir is None:
            raise SliceError("--output is required unless --dry-run is set")
        output_dir.mkdir(parents=True, exist_ok=True)
        out_weights = output_dir / "model.safetensors"
        written_bytes = write_sliced_safetensors(out_weights, tensor_entries, merged_meta, num_layers)
        output_files.append("model.safetensors")

        config_path = local_dir / "config.json"
        if config_path.is_file():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            patched = patch_config(cfg, num_layers)
            (output_dir / "config.json").write_text(json.dumps(patched, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            output_files.append("config.json")

        for aux in AUX_FILES:
            aux_src = local_dir / aux
            if aux_src.is_file():
                (output_dir / aux).write_bytes(aux_src.read_bytes())
                output_files.append(aux)

    ratio = (1.0 - (sliced_payload_bytes / original_bytes)) if original_bytes > 0 else 0.0
    return {
        "mode": "local",
        "num_layers": num_layers,
        "dry_run": dry_run,
        "shards_scanned": len(shards),
        "selected_tensors": len(selected_names),
        "dropped_tensors": len(dropped_names),
        "original_bytes": original_bytes,
        "sliced_bytes": sliced_payload_bytes,
        "written_bytes": written_bytes,
        "savings_ratio": round(ratio, 4),
        "range_requests": range_count,
        "output_files": output_files,
    }


def slice_remote_repo(
    repo_id: str,
    revision: str,
    endpoint: str,
    output_dir: Path | None,
    num_layers: int,
    merge_gap: int,
    dry_run: bool,
) -> dict[str, Any]:
    validate_repo_id(repo_id)
    base_url = f"{validate_endpoint(endpoint)}/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}"

    shards: list[str]
    try:
        index_raw = http_get_bytes(f"{base_url}/model.safetensors.index.json")
        index_data = json.loads(index_raw.decode("utf-8"))
        weight_map = index_data.get("weight_map", {})
        needed_shards = sorted({str(v) for k, v in weight_map.items() if should_keep_tensor(k, num_layers)})
        shards = needed_shards or ["model.safetensors"]
    except SliceError:
        shards = ["model.safetensors"]

    selected_names: list[str] = []
    dropped_names: list[str] = []
    original_bytes = 0
    sliced_payload_bytes = 0
    range_count = 0
    merged_meta: dict[str, str] = {}
    tensor_entries: list[tuple[str, dict[str, Any], bytes]] = []

    for shard_name in shards:
        shard_url = f"{base_url}/{urllib.parse.quote(shard_name, safe='/')}"
        header_len, tensors, meta = read_remote_header(shard_url)
        merged_meta.update(meta)
        payload_base = 8 + header_len
        needed: list[tuple[str, dict[str, Any], int, int]] = []
        for name, info in sorted(tensors.items()):
            start, end = info["data_offsets"]
            t_bytes = end - start
            original_bytes += t_bytes
            if should_keep_tensor(name, num_layers):
                selected_names.append(name)
                sliced_payload_bytes += t_bytes
                needed.append((name, info, payload_base + start, payload_base + end - 1))
            else:
                dropped_names.append(name)

        spans = coalesce_ranges([(s, e) for _, _, s, e in needed if e >= s], merge_gap)
        range_count += len(spans)
        if not dry_run and needed:
            span_bufs = [(s, e, http_get_bytes(shard_url, byte_range=(s, e))) for s, e in spans]
            for name, info, abs_start, abs_end in needed:
                if abs_end < abs_start:
                    tensor_entries.append((name, info, b""))
                    continue
                for span_start, span_end, buf in span_bufs:
                    if span_start <= abs_start and abs_end <= span_end:
                        rel = abs_start - span_start
                        tensor_entries.append((name, info, buf[rel : rel + (abs_end - abs_start + 1)]))
                        break

    output_files: list[str] = []
    written_bytes = 0
    if not dry_run:
        if output_dir is None:
            raise SliceError("--output is required unless --dry-run is set")
        output_dir.mkdir(parents=True, exist_ok=True)
        written_bytes = write_sliced_safetensors(output_dir / "model.safetensors", tensor_entries, merged_meta, num_layers)
        output_files.append("model.safetensors")
        try:
            cfg = json.loads(http_get_bytes(f"{base_url}/config.json").decode("utf-8"))
            patched = patch_config(cfg, num_layers)
            (output_dir / "config.json").write_text(json.dumps(patched, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            output_files.append("config.json")
        except SliceError:
            pass
        for aux in AUX_FILES:
            try:
                data = http_get_bytes(f"{base_url}/{aux}")
                (output_dir / aux).write_bytes(data)
                output_files.append(aux)
            except SliceError:
                continue

    ratio = (1.0 - (sliced_payload_bytes / original_bytes)) if original_bytes > 0 else 0.0
    return {
        "mode": "remote",
        "repo": repo_id,
        "revision": revision,
        "num_layers": num_layers,
        "dry_run": dry_run,
        "shards_scanned": len(shards),
        "selected_tensors": len(selected_names),
        "dropped_tensors": len(dropped_names),
        "original_bytes": original_bytes,
        "sliced_bytes": sliced_payload_bytes,
        "written_bytes": written_bytes,
        "savings_ratio": round(ratio, 4),
        "range_requests": range_count,
        "output_files": output_files,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Slice a multi-layer HuggingFace or local safetensors model into a tiny real-weight fixture via byte ranges."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="Hugging Face repo id (org/model)")
    source.add_argument("--local-dir", type=Path, help="Local safetensors model directory")
    parser.add_argument("--output", type=Path, help="Output directory for sliced model")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of transformer layers to retain (default: 2)")
    parser.add_argument("--revision", default="main", help="Hugging Face git revision (default: main)")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="Hugging Face endpoint URL (default: HF_ENDPOINT or https://huggingface.co)",
    )
    parser.add_argument("--merge-gap-bytes", type=int, default=DEFAULT_MERGE_GAP, help="Coalesce adjacent ranges within this gap")
    parser.add_argument("--dry-run", action="store_true", help="Inspect headers and print slice plan without writing weights")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(argv)

    if args.num_layers < 1:
        raise SliceError("--num-layers must be >= 1")
    if args.merge_gap_bytes < 0:
        raise SliceError("--merge-gap-bytes must be >= 0")

    if args.local_dir is not None:
        summary = slice_local_directory(args.local_dir, args.output, args.num_layers, args.merge_gap_bytes, args.dry_run)
    else:
        summary = slice_remote_repo(
            args.repo, args.revision, args.endpoint, args.output, args.num_layers, args.merge_gap_bytes, args.dry_run
        )

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"slice-model ({summary['mode']}): kept {summary['selected_tensors']} tensors, "
            f"dropped {summary['dropped_tensors']}, "
            f"{summary['sliced_bytes']}/{summary['original_bytes']} bytes "
            f"({summary['savings_ratio'] * 100:.1f}% saved, {summary['range_requests']} ranges)"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SliceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
