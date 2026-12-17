#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Callable

import numpy as np

STANDARD_TYPES_17: tuple[str, ...] = (
    "Q2_0",
    "Q4_0",
    "Q5_0",
    "Q8_0",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "IQ4_NL",
    "IQ4_XS",
    "BF16",
    "F16",
)

GYRO_TRELLIS_TYPES: tuple[str, ...] = ("TQ2_T", "TQK6", "TQK7", "TQP5", "TQP6", "TQP7")

BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F16": (1, 2),
    "BF16": (1, 2),
    "Q4_0": (32, 18),
    "Q5_0": (32, 22),
    "Q8_0": (32, 34),
    "Q2_0": (64, 18),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82),
    "IQ3_XXS": (256, 98),
    "IQ3_S": (256, 110),
    "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136),
    "TQ2_T": (128, 34),
    "TQK6": (128, 26),
    "TQK7": (128, 30),
    "TQP5": (128, 42),
    "TQP6": (128, 50),
    "TQP7": (128, 58),
}


def dequantize_q2_0(raw: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.ascontiguousarray(b[:, :2]).view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = b[:, 2:]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :]
    q = ((qs[:, :, None] >> shifts) & 0x3).astype(np.int32) - 1
    return (d * q.reshape(-1, 64)).astype(np.float32)


def dequantize_q4_0(raw: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.ascontiguousarray(b[:, :2]).view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = b[:, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    return (d * np.concatenate([lo, hi], axis=1)).astype(np.float32)


def dequantize_q8_0(raw: np.ndarray) -> np.ndarray:
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(b[:, :2]).view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = b[:, 2:].view(np.int8).astype(np.float32)
    return (d * qs).astype(np.float32)


def dequantize_f16(raw: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(raw, dtype=np.uint8).view(np.float16).astype(np.float32)


def dequantize_bf16(raw: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(raw, dtype=np.uint8).view(np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32)


BUILTIN_DEQUANTIZERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Q2_0": dequantize_q2_0,
    "Q4_0": dequantize_q4_0,
    "Q8_0": dequantize_q8_0,
    "F16": dequantize_f16,
    "BF16": dequantize_bf16,
}


def load_gguf_dequantizer() -> tuple[Callable[[np.ndarray, object], np.ndarray], object] | None:
    try:
        import gguf  # type: ignore
        return gguf.quants.dequantize, gguf.GGMLQuantizationType
    except ImportError:
        return None


def dequantize_reference(name: str, raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    if name == "Q2_0":
        return dequantize_q2_0(raw).reshape(rows, cols)
    gguf_mod = load_gguf_dequantizer()
    if gguf_mod is not None:
        dequant_fn, qtype_enum = gguf_mod
        if hasattr(qtype_enum, "__members__") and name in qtype_enum.__members__:
            return dequant_fn(raw.reshape(rows, -1), qtype_enum[name]).astype(np.float32).reshape(rows, cols)
    if name in BUILTIN_DEQUANTIZERS:
        return BUILTIN_DEQUANTIZERS[name](raw).reshape(rows, cols)
    raise RuntimeError(f"gguf-py is required to reference-dequantize {name} (pip install gguf)")


def verify_directory(dump_dir: pathlib.Path, rows: int, cols: int, include_gyro: bool) -> int:
    types = list(STANDARD_TYPES_17) + (list(GYRO_TRELLIS_TYPES) if include_gyro else [])
    bad = 0
    for name in types:
        bin_path = dump_dir / f"{name}.bin"
        f32_path = dump_dir / f"{name}.f32"
        if not bin_path.is_file() or not f32_path.is_file():
            print(f"{name:8s} MISSING dump files in {dump_dir}")
            bad += 1
            continue
        raw = np.fromfile(bin_path, dtype=np.uint8)
        ref = np.fromfile(f32_path, dtype=np.float32).reshape(rows, cols)
        got = dequantize_reference(name, raw, rows, cols)
        diff = float(np.max(np.abs(got - ref)))
        scale = float(np.max(np.abs(got))) if got.size else 0.0
        status = "ok" if diff == 0.0 else "DIFF"
        print(f"{name:8s} max |ref_quant - gguf-py| = {diff:.3e}  (max |w| {scale:.3e})  {status}")
        if diff != 0.0:
            bad += 1
    return 1 if bad else 0


def run_self_test() -> int:
    assert len(STANDARD_TYPES_17) == 17, f"expected 17 types, got {len(STANDARD_TYPES_17)}"
    rng = np.random.default_rng(1478)
    for name in ("Q2_0", "Q4_0", "Q8_0", "F16", "BF16"):
        elems, bbytes = BLOCK_GEOMETRY[name]
        blocks = (16 * 2560) // elems
        raw = rng.integers(0, 256, size=blocks * bbytes, dtype=np.uint8)
        if name in ("F16", "BF16"):
            raw = rng.integers(0x38, 0x45, size=blocks * bbytes, dtype=np.uint8)
        elif bbytes >= 2:
            view = raw.reshape(blocks, bbytes)
            view[:, 1] &= 0x7B
        out = dequantize_reference(name, raw, 16, 2560)
        assert out.shape == (16, 2560) and out.dtype == np.float32
    print(f"self-test ok: {len(STANDARD_TYPES_17)} standard types + {len(GYRO_TRELLIS_TYPES)} gyro types registered")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="17-type bitwise GGUF dequantization verifier against gguf-py")
    parser.add_argument("dump_dir", nargs="?", default="", help="Directory containing <TYPE>.bin and <TYPE>.f32 dumps")
    parser.add_argument("--rows", type=int, default=16, help="Matrix row count (default: 16)")
    parser.add_argument("--cols", type=int, default=2560, help="Matrix column count (default: 2560)")
    parser.add_argument("--include-gyro", action="store_true", help="Also verify TQ2_T/TQK6/TQK7/TQP5..TQP7")
    parser.add_argument("--self-test", action="store_true", help="Verify internal 17-type table and builtin decoders")
    args = parser.parse_args()
    if args.self_test or not args.dump_dir:
        return run_self_test()
    return verify_directory(pathlib.Path(args.dump_dir), args.rows, args.cols, args.include_gyro)


if __name__ == "__main__":
    raise SystemExit(main())
