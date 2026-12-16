#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

DTYPE_SPEC: dict[str, tuple[str, int]] = {
    "F32": ("f", 4),
    "I32": ("i", 4),
    "I16": ("h", 2),
    "I8": ("b", 1),
}

ARCH_ALIASES: dict[str, str] = {
    "fairy_stockfish": "fairy_stockfish_nnue",
    "fairy_stockfish_nnue": "fairy_stockfish_nnue",
    "crazyara_risev2": "crazyara_risev2",
    "crazyara_alphavile": "crazyara_alphavile",
    "polygames_resnet": "polygames_resnet",
    "ludii_spatial": "ludii_spatial_pattern",
    "ludii_spatial_pattern": "ludii_spatial_pattern",
}

ECOSYSTEM_FOR_ARCH: dict[str, str] = {
    "fairy_stockfish_nnue": "fairy_stockfish",
    "crazyara_risev2": "crazyara",
    "crazyara_alphavile": "crazyara",
    "polygames_resnet": "polygames",
    "ludii_spatial_pattern": "ludii",
}

GAME_DEFAULTS: dict[str, dict[str, Any]] = {
    "crazyhouse": {"width": 8, "height": 8, "pocket": 5, "piece_types": 6, "buckets": 8},
    "chess": {"width": 8, "height": 8, "pocket": 0, "piece_types": 6, "buckets": 8},
    "shogi": {"width": 9, "height": 9, "pocket": 7, "piece_types": 14, "buckets": 9},
    "xiangqi": {"width": 9, "height": 10, "pocket": 0, "piece_types": 7, "buckets": 9},
    "capablanca": {"width": 10, "height": 8, "pocket": 0, "piece_types": 8, "buckets": 8},
    "hex9": {"width": 9, "height": 9, "pocket": 0, "piece_types": 2, "buckets": 1},
    "ludii_grid": {"width": 7, "height": 7, "pocket": 0, "piece_types": 2, "buckets": 1},
}

DEFAULT_GAME_FOR_ARCH: dict[str, str] = {
    "fairy_stockfish_nnue": "crazyhouse",
    "crazyara_risev2": "crazyhouse",
    "crazyara_alphavile": "chess",
    "polygames_resnet": "hex9",
    "ludii_spatial_pattern": "ludii_grid",
}


def num_elements(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Negative dimension in shape {shape}")
        total *= dim
    return total


def deterministic_floats(count: int, seed_tag: str, scale: float = 0.05) -> list[float]:
    h = 2166136261
    for b in seed_tag.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    out: list[float] = []
    for i in range(count):
        h = (h * 1664525 + 1013904223) & 0xFFFFFFFF
        unit = ((h & 0xFFFF) / 32767.5) - 1.0
        out.append(float(unit * scale))
    return out


def deterministic_ints(count: int, seed_tag: str, bound: int) -> list[int]:
    h = 2166136261
    for b in seed_tag.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    out: list[int] = []
    span = max(1, bound)
    for _ in range(count):
        h = (h * 1664525 + 1013904223) & 0xFFFFFFFF
        val = int((h >> 16) % (2 * span + 1)) - span
        out.append(val)
    return out


def transpose_4d_nchw_to_ohwi(values: list[float], shape: list[int]) -> tuple[list[float], list[int]]:
    if len(shape) != 4:
        return values, shape
    o, i_ch, h, w = shape
    out = [0.0] * len(values)
    for oc in range(o):
        for ic in range(i_ch):
            for y in range(h):
                for x in range(w):
                    src_idx = ((oc * i_ch + ic) * h + y) * w + x
                    dst_idx = ((oc * h + y) * w + x) * i_ch + ic
                    out[dst_idx] = values[src_idx]
    return out, [o, h, w, i_ch]


def write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    metadata: dict[str, str],
) -> None:
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    payload_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype, shape, values = tensors[name]
        if dtype not in DTYPE_SPEC:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")
        fmt_char, item_size = DTYPE_SPEC[dtype]
        expected_count = num_elements(shape)
        if len(values) != expected_count:
            raise ValueError(f"Tensor {name}: expected {expected_count} elements, got {len(values)}")
        raw = struct.pack(f"<{expected_count}{fmt_char}", *values)
        end_offset = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end_offset],
        }
        payload_chunks.append(raw)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payload_chunks:
            fh.write(chunk)


def read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, tuple[str, list[int], list[Any]]]]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Safetensors file too small: {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    body_start = 8 + header_len
    if body_start > len(raw):
        raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(raw[8:body_start].decode("utf-8"))
    metadata = {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}
    tensors: dict[str, tuple[str, list[int], list[Any]]] = {}
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        dtype = desc["dtype"]
        shape = [int(d) for d in desc["shape"]]
        start, end = [int(x) for x in desc["data_offsets"]]
        if dtype not in DTYPE_SPEC:
            raise ValueError(f"Unsupported dtype {dtype} in {path}")
        fmt_char, item_size = DTYPE_SPEC[dtype]
        count = num_elements(shape)
        if end - start != count * item_size or body_start + end > len(raw):
            raise ValueError(f"Invalid tensor byte range for {name}")
        values = list(struct.unpack(f"<{count}{fmt_char}", raw[body_start + start : body_start + end]))
        tensors[name] = (dtype, shape, values)
    return metadata, tensors


def load_source_tensors(input_path: Path | None) -> dict[str, tuple[str, list[int], list[Any]]]:
    if input_path is None:
        return {}
    suffix = input_path.suffix.lower()
    if suffix == ".safetensors":
        _, tensors = read_safetensors(input_path)
        return tensors
    if suffix in (".pt", ".pth"):
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Converting .pt/.pth checkpoints requires PyTorch (`torch`)") from exc
        loaded = torch.load(str(input_path), map_location="cpu", weights_only=True)
        state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else loaded
        if not isinstance(state, dict):
            raise ValueError(f"Unsupported PyTorch checkpoint structure in {input_path}")
        out: dict[str, tuple[str, list[int], list[Any]]] = {}
        for k, v in state.items():
            if hasattr(v, "detach"):
                t = v.detach().cpu()
                shape = list(t.shape)
                if t.dtype in (torch.int16,):
                    out[str(k)] = ("I16", shape, t.flatten().tolist())
                elif t.dtype in (torch.int32, torch.int64):
                    out[str(k)] = ("I32", shape, [int(x) for x in t.flatten().tolist()])
                elif t.dtype in (torch.int8,):
                    out[str(k)] = ("I8", shape, [int(x) for x in t.flatten().tolist()])
                else:
                    out[str(k)] = ("F32", shape, [float(x) for x in t.float().flatten().tolist()])
        return out
    if suffix == ".onnx":
        try:
            import onnx  # type: ignore
            from onnx import numpy_helper  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Converting .onnx models requires `onnx`") from exc
        model = onnx.load(str(input_path))
        out = {}
        for init in model.graph.initializer:
            arr = numpy_helper.to_array(init)
            out[init.name] = ("F32", list(arr.shape), [float(x) for x in arr.astype("float32").flatten().tolist()])
        return out
    if suffix == ".nnue":
        raise ValueError(
            f"Raw binary .nnue conversion is not yet supported for {input_path}; export to safetensors or JSON-mapped tensors first."
        )
    raise ValueError(f"Unsupported input format '{suffix}' for {input_path}")


def add_bn(
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    prefix: str,
    channels: int,
    source: dict[str, tuple[str, list[int], list[Any]]],
) -> None:
    add_float_tensor(tensors, f"{prefix}.weight", [channels], source, default_ones=True)
    add_float_tensor(tensors, f"{prefix}.bias", [channels], source, default_zeros=True)
    add_float_tensor(tensors, f"{prefix}.running_mean", [channels], source, default_zeros=True)
    add_float_tensor(tensors, f"{prefix}.running_var", [channels], source, default_ones=True)


def add_layernorm(
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    prefix: str,
    dim: int,
    source: dict[str, tuple[str, list[int], list[Any]]],
) -> None:
    add_float_tensor(tensors, f"{prefix}.weight", [dim], source, default_ones=True)
    add_float_tensor(tensors, f"{prefix}.bias", [dim], source, default_zeros=True)


def add_linear(
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    prefix: str,
    in_dim: int,
    out_dim: int,
    source: dict[str, tuple[str, list[int], list[Any]]],
) -> None:
    add_float_tensor(tensors, f"{prefix}.weight", [out_dim, in_dim], source)
    add_float_tensor(tensors, f"{prefix}.bias", [out_dim], source, default_zeros=True)


def add_float_tensor(
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    name: str,
    shape: list[int],
    source: dict[str, tuple[str, list[int], list[Any]]],
    default_ones: bool = False,
    default_zeros: bool = False,
) -> None:
    count = num_elements(shape)
    if name in source:
        _, src_shape, src_vals = source[name]
        floats = [float(x) for x in src_vals]
        if len(shape) == 4 and len(src_shape) == 4 and src_shape != shape:
            if [src_shape[0], src_shape[2], src_shape[3], src_shape[1]] == shape:
                floats, src_shape = transpose_4d_nchw_to_ohwi(floats, src_shape)
        if src_shape == shape and len(floats) == count:
            tensors[name] = ("F32", shape, floats)
            return
    if default_ones:
        vals = [1.0] * count
    elif default_zeros:
        vals = [0.0] * count
    else:
        vals = deterministic_floats(count, name)
    tensors[name] = ("F32", shape, vals)


def add_int_tensor(
    tensors: dict[str, tuple[str, list[int], list[Any]]],
    name: str,
    dtype: str,
    shape: list[int],
    source: dict[str, tuple[str, list[int], list[Any]]],
    bound: int,
) -> None:
    count = num_elements(shape)
    if name in source:
        src_dtype, src_shape, src_vals = source[name]
        if src_dtype == dtype and num_elements(src_shape) == count and len(src_vals) == count:
            tensors[name] = (dtype, shape, [int(x) for x in src_vals])
            return
    tensors[name] = (dtype, shape, deterministic_ints(count, name, bound))


def build_manifest_and_tensors(
    arch_raw: str,
    game: str | None,
    width: int | None,
    height: int | None,
    pocket: int | None,
    source: dict[str, tuple[str, list[int], list[Any]]],
) -> tuple[dict[str, Any], dict[str, tuple[str, list[int], list[Any]]]]:
    arch = ARCH_ALIASES[arch_raw]
    ecosystem = ECOSYSTEM_FOR_ARCH[arch]
    variant = game or DEFAULT_GAME_FOR_ARCH[arch]
    gdef = GAME_DEFAULTS.get(variant, {"width": 8, "height": 8, "pocket": 0, "piece_types": 6, "buckets": 8})
    w = width if width is not None else int(gdef["width"])
    h = height if height is not None else int(gdef["height"])
    p = pocket if pocket is not None else int(gdef["pocket"])
    if w <= 0 or h <= 0 or p < 0:
        raise ValueError(f"Invalid board geometry width={w} height={h} pocket={p}")
    sq = w * h
    geometry = {"width": w, "height": h, "pocketPieceTypes": p}
    tensors: dict[str, tuple[str, list[int], list[Any]]] = {}

    if arch == "fairy_stockfish_nnue":
        half_ka = 64
        l1 = half_ka * 2
        l2 = 16
        l3 = 16
        buckets = int(gdef["buckets"])
        piece_types = int(gdef["piece_types"])
        max_pocket = 16
        features_per_bucket = (piece_types * 2) * sq + (p * 2 * max_pocket)
        ft_count = buckets * features_per_bucket
        nnue_spec = {
            "boardWidth": w,
            "boardHeight": h,
            "pocketPieceTypes": p,
            "halfKADim": half_ka,
            "kingBucketCount": buckets,
            "l1Dim": l1,
            "l2Dim": l2,
            "l3Dim": l3,
            "pieceTypeCount": piece_types,
            "maxPocketCount": max_pocket,
            "mirrorHorizontal": variant != "shogi",
        }
        spec = {
            "inputChannels": 1,
            "policyDim": 1,
            "hiddenDim": half_ka,
            "layerCount": 3,
            "nnueSpec": nnue_spec,
            "tupleVocabSize": 256,
        }
        add_int_tensor(tensors, "ft_biases", "I16", [half_ka], source, 24)
        add_int_tensor(tensors, "ft_weights", "I16", [ft_count, half_ka], source, 32)
        add_int_tensor(tensors, "ft_psqt_weights", "I32", [ft_count], source, 48)
        add_int_tensor(tensors, "fc0_weights", "I8", [l2, l1], source, 16)
        add_int_tensor(tensors, "fc0_biases", "I32", [l2], source, 64)
        add_int_tensor(tensors, "fc1_weights", "I8", [l3, l2], source, 16)
        add_int_tensor(tensors, "fc1_biases", "I32", [l3], source, 64)
        add_int_tensor(tensors, "fc2_weights", "I8", [l3], source, 16)
        add_int_tensor(tensors, "fc2_bias", "I32", [1], source, 64)
    elif arch == "crazyara_risev2":
        in_ch, hid, layers = 52, 32, 2
        pol_dim = 2272 if variant == "crazyhouse" else max(1, sq * 32)
        spec = {"inputChannels": in_ch, "policyDim": pol_dim, "hiddenDim": hid, "layerCount": layers, "tupleVocabSize": 256}
        add_float_tensor(tensors, "stem_conv.weight", [hid, 3, 3, in_ch], source)
        add_bn(tensors, "stem_bn", hid, source)
        mid = hid * 2
        squeezed = max(1, mid // 4)
        for i in range(layers):
            b = f"blocks.{i}"
            add_float_tensor(tensors, f"{b}.expand_conv.weight", [mid, 1, 1, hid], source)
            add_bn(tensors, f"{b}.expand_bn", mid, source)
            add_float_tensor(tensors, f"{b}.dw_conv.weight", [mid, 3, 3, 1], source)
            add_bn(tensors, f"{b}.dw_bn", mid, source)
            add_linear(tensors, f"{b}.se.fc1", mid, squeezed, source)
            add_linear(tensors, f"{b}.se.fc2", squeezed, mid, source)
            add_float_tensor(tensors, f"{b}.proj_conv.weight", [hid, 1, 1, mid], source)
            add_bn(tensors, f"{b}.proj_bn", hid, source)
        add_float_tensor(tensors, "pol_conv.weight", [16, 1, 1, hid], source)
        add_bn(tensors, "pol_bn", 16, source)
        add_linear(tensors, "pol_linear", sq * 16, pol_dim, source)
        add_float_tensor(tensors, "val_conv.weight", [8, 1, 1, hid], source)
        add_bn(tensors, "val_bn", 8, source)
        add_linear(tensors, "val_fc1", 8, 64, source)
        add_linear(tensors, "val_out", 64, 1, source)
        add_linear(tensors, "wdl_out", 64, 3, source)
        add_linear(tensors, "moves_left_out", 64, 1, source)
    elif arch == "crazyara_alphavile":
        in_ch, hid, layers = 52, 32, 2
        pol_dim = 1858 if variant == "chess" else max(1, sq * 32)
        ffn_dim = hid * 2
        spec = {"inputChannels": in_ch, "policyDim": pol_dim, "hiddenDim": hid, "layerCount": layers, "tupleVocabSize": 256}
        add_float_tensor(tensors, "stem_conv.weight", [hid, 3, 3, in_ch], source)
        add_bn(tensors, "stem_bn", hid, source)
        add_float_tensor(tensors, "conv_stack.0.conv1.weight", [hid, 3, 3, hid], source)
        add_bn(tensors, "conv_stack.0.bn1", hid, source)
        add_float_tensor(tensors, "conv_stack.0.conv2.weight", [hid, 3, 3, hid], source)
        add_bn(tensors, "conv_stack.0.bn2", hid, source)
        add_linear(tensors, "token_proj", hid, hid, source)
        add_float_tensor(tensors, "pos_embed", [1, sq, hid], source)
        for i in range(layers):
            t = f"transformer_layers.{i}"
            add_layernorm(tensors, f"{t}.norm1", hid, source)
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                add_linear(tensors, f"{t}.attn.{proj}", hid, hid, source)
            add_layernorm(tensors, f"{t}.norm2", hid, source)
            add_linear(tensors, f"{t}.ffn1", hid, ffn_dim, source)
            add_linear(tensors, f"{t}.ffn2", ffn_dim, hid, source)
        add_layernorm(tensors, "final_norm", hid, source)
        add_linear(tensors, "pol_token_proj", hid, 8, source)
        add_linear(tensors, "pol_linear", sq * 8, pol_dim, source)
        add_linear(tensors, "val_fc1", hid, 64, source)
        add_linear(tensors, "val_out", 64, 1, source)
    elif arch == "polygames_resnet":
        in_ch, hid, layers = 12, 32, 2
        pol_dim = sq
        spec = {"inputChannels": in_ch, "policyDim": pol_dim, "hiddenDim": hid, "layerCount": layers, "tupleVocabSize": 256}
        add_float_tensor(tensors, "stem_conv.weight", [hid, 3, 3, in_ch], source)
        add_bn(tensors, "stem_bn", hid, source)
        for i in range(layers):
            b = f"blocks.{i}"
            add_float_tensor(tensors, f"{b}.conv1.weight", [hid, 3, 3, hid], source)
            add_bn(tensors, f"{b}.bn1", hid, source)
            add_float_tensor(tensors, f"{b}.conv2.weight", [hid, 3, 3, hid], source)
            add_bn(tensors, f"{b}.bn2", hid, source)
        add_float_tensor(tensors, "pol_conv.weight", [8, 1, 1, hid], source)
        add_bn(tensors, "pol_bn", 8, source)
        add_linear(tensors, "pol_linear", sq * 8, pol_dim, source)
        add_float_tensor(tensors, "val_conv.weight", [8, 1, 1, hid], source)
        add_bn(tensors, "val_bn", 8, source)
        add_linear(tensors, "val_fc1", 16, 64, source)
        add_linear(tensors, "val_out", 64, 1, source)
    else:
        in_ch, hid, layers, vocab = 10, 32, 2, 256
        pol_dim = sq
        bank_ch = max(2, hid // 4)
        spec = {"inputChannels": in_ch, "policyDim": pol_dim, "hiddenDim": hid, "layerCount": layers, "tupleVocabSize": vocab}
        add_float_tensor(tensors, "pattern_bank.conv_1x1.weight", [bank_ch, 1, 1, in_ch], source)
        add_float_tensor(tensors, "pattern_bank.conv_3x3.weight", [bank_ch, 3, 3, in_ch], source)
        add_float_tensor(tensors, "pattern_bank.conv_1x3.weight", [bank_ch, 1, 3, in_ch], source)
        add_float_tensor(tensors, "pattern_bank.conv_3x1.weight", [bank_ch, 3, 1, in_ch], source)
        add_float_tensor(tensors, "pattern_bank.proj.weight", [hid, 1, 1, bank_ch * 4], source)
        add_bn(tensors, "pattern_bank.norm", hid, source)
        add_float_tensor(tensors, "tuple_embed.weight", [vocab, 32], source)
        add_linear(tensors, "tuple_gate", 32, hid, source)
        for i in range(layers):
            c = f"conv_blocks.{i}"
            add_float_tensor(tensors, f"{c}.conv.weight", [hid, 3, 3, hid], source)
            add_bn(tensors, f"{c}.bn", hid, source)
        add_float_tensor(tensors, "pol_conv.weight", [8, 1, 1, hid], source)
        add_bn(tensors, "pol_bn", 8, source)
        add_linear(tensors, "pol_linear", sq * 8, pol_dim, source)
        add_linear(tensors, "val_fc1", hid + 32, 64, source)
        add_linear(tensors, "val_out", 64, 1, source)

    manifest = {
        "id": f"{arch.replace('_', '-')}-{variant}",
        "ecosystem": ecosystem,
        "architecture": arch,
        "variantName": variant,
        "geometry": geometry,
        "spec": spec,
    }
    return manifest, tensors


def convert_checkpoint(
    arch_raw: str,
    output_dir: Path,
    input_path: Path | None = None,
    game: str | None = None,
    board_width: int | None = None,
    board_height: int | None = None,
    pocket_piece_types: int | None = None,
) -> tuple[Path, Path]:
    source = load_source_tensors(input_path)
    manifest, tensors = build_manifest_and_tensors(
        arch_raw=arch_raw,
        game=game,
        width=board_width,
        height=board_height,
        pocket=pocket_piece_types,
        source=source,
    )
    if input_path is not None and not any(name in source for name in tensors):
        raise ValueError(f"Input '{input_path}' matched zero expected tensors for '{arch_raw}'")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    weights_path = output_dir / "model.safetensors"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metadata = {
        "architecture": manifest["architecture"],
        "ecosystem": manifest["ecosystem"],
        "variant_name": manifest["variantName"],
        "board_width": str(manifest["geometry"]["width"]),
        "board_height": str(manifest["geometry"]["height"]),
    }
    write_safetensors(weights_path, tensors, metadata)
    return manifest_path, weights_path


def run_self_test() -> None:
    arches = [
        "fairy_stockfish",
        "crazyara_risev2",
        "crazyara_alphavile",
        "polygames_resnet",
        "ludii_spatial",
    ]
    with tempfile.TemporaryDirectory(prefix="multigame-convert-selftest-") as tmp:
        root = Path(tmp)
        for arch in arches:
            out_dir = root / arch
            m_path, w_path = convert_checkpoint(arch_raw=arch, output_dir=out_dir)
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
            assert manifest["architecture"] == ARCH_ALIASES[arch]
            assert manifest["ecosystem"] == ECOSYSTEM_FOR_ARCH[manifest["architecture"]]
            assert manifest["geometry"]["width"] > 0 and manifest["geometry"]["height"] > 0
            metadata, tensors = read_safetensors(w_path)
            assert metadata["architecture"] == manifest["architecture"]
            assert len(tensors) > 0
            if arch == "crazyara_alphavile":
                assert tensors["final_norm.weight"][1] == [32], tensors["final_norm.weight"][1]
                assert tensors["transformer_layers.0.norm1.weight"][1] == [32]
            for t_name, (dtype, shape, vals) in tensors.items():
                assert dtype in DTYPE_SPEC, f"Unexpected dtype {dtype} on {t_name}"
                assert len(vals) == num_elements(shape), f"Length mismatch on {t_name}"
                if dtype == "F32":
                    assert all(math.isfinite(x) for x in vals), f"Non-finite value in {t_name}"
            reconvert_dir = root / f"{arch}_roundtrip"
            _, w2_path = convert_checkpoint(arch_raw=arch, output_dir=reconvert_dir, input_path=w_path)
            _, tensors2 = read_safetensors(w2_path)
            assert tensors2 == tensors, f"Safetensors round-trip mismatch for {arch}"

        vals_nchw = [float(i) for i in range(2 * 3 * 2 * 2)]
        vals_ohwi, shape_ohwi = transpose_4d_nchw_to_ohwi(vals_nchw, [2, 3, 2, 2])
        assert shape_ohwi == [2, 2, 2, 3]
        assert len(vals_ohwi) == len(vals_nchw)
        assert vals_ohwi[0] == 0.0 and vals_ohwi[1] == 4.0 and vals_ohwi[2] == 8.0
    print("MULTIGAME_CONVERTER_SELF_TEST PASS (5/5 architectures + NCHW->OHWI transpose)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert multi-game model weights to Basalt manifest + safetensors.")
    parser.add_argument(
        "--arch",
        choices=sorted(ARCH_ALIASES.keys()),
        help="Target multi-game architecture.",
    )
    parser.add_argument("--input", type=Path, default=None, help="Optional input weights (.safetensors, .pt, .onnx, .nnue).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for manifest.json + model.safetensors.")
    parser.add_argument("--game", type=str, default=None, help="Game or variant name.")
    parser.add_argument("--board-width", type=int, default=None, help="Board width override.")
    parser.add_argument("--board-height", type=int, default=None, help="Board height override.")
    parser.add_argument("--pocket-piece-types", type=int, default=None, help="Pocket piece types override.")
    parser.add_argument("--self-test", action="store_true", help="Verify round-trip conversion for all 5 architectures.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.arch or args.output_dir is None:
        print("Error: --arch and --output-dir are required unless --self-test is set.", file=sys.stderr)
        return 2
    m_path, w_path = convert_checkpoint(
        arch_raw=args.arch,
        output_dir=args.output_dir,
        input_path=args.input,
        game=args.game,
        board_width=args.board_width,
        board_height=args.board_height,
        pocket_piece_types=args.pocket_piece_types,
    )
    print(f"Converted {args.arch} -> manifest={m_path} weights={w_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
