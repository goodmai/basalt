#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def is_cjk_or_non_target_script(cp: int) -> bool:
    if (
        0x2E80 <= cp <= 0x2FFF
        or 0x3000 <= cp <= 0x33FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xA000 <= cp <= 0xA4CF
        or 0xAC00 <= cp <= 0xD7AF
        or 0xF900 <= cp <= 0xFAFF
        or 0xFE30 <= cp <= 0xFE4F
        or 0xFF00 <= cp <= 0xFFEF
        or 0x1B000 <= cp <= 0x1B2FF
        or 0x20000 <= cp <= 0x323AF
    ):
        return True
    if (
        0x0590 <= cp <= 0x109F
        or 0x1200 <= cp <= 0x139F
        or 0x1700 <= cp <= 0x1AFF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
    ):
        return True
    return False


_EXTRA_SYMBOLS = set("—–…«»“”‘’•·×÷±≤≥≠≈∞√∑∏∫→←↑↓⇒⇔°€£¥₽№§©®™")


def is_allowed_text(s: str, include_cyrillic: bool) -> bool:
    for ch in s:
        cp = ord(ch)
        if is_cjk_or_non_target_script(cp):
            return False
        if cp < 0x0080:
            continue
        if include_cyrillic and (0x0400 <= cp <= 0x04FF):
            continue
        if 0x0370 <= cp <= 0x03FF or ch in _EXTRA_SYMBOLS:
            continue
        return False
    return True


def select_zero_cjk_ids(
    vocab: dict[str, int],
    include_cyrillic: bool = True,
    max_tokens: int = 85611,
    max_cyrillic: int = 16000,
) -> list[int]:
    dec = gpt2_byte_decoder()
    special_ids: list[int] = []
    cyrillic_ids: list[int] = []
    ascii_ids: list[int] = []
    for tok, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid < 256 or tid >= 248000 or (tok.startswith("<|") and tok.endswith("|>")):
            special_ids.append(tid)
            continue
        try:
            raw = bytes(dec[c] for c in tok)
            text = raw.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        if not is_allowed_text(text, include_cyrillic):
            continue
        if include_cyrillic and any(0x0400 <= ord(ch) <= 0x04FF for ch in text):
            cyrillic_ids.append(tid)
        else:
            ascii_ids.append(tid)
    if max_tokens > 0:
        ru_keep = cyrillic_ids[: min(len(cyrillic_ids), max_cyrillic)] if include_cyrillic else []
        rem = max(0, max_tokens - len(special_ids) - len(ru_keep))
        return sorted(set(special_ids + ru_keep + ascii_ids[:rem]))
    return sorted(set(special_ids + cyrillic_ids + ascii_ids))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-CJK DFlash 2 draft vocab .bin from tokenizer vocab.json")
    ap.add_argument("--tokenizer-dir", required=True, help="Path to pack/tokenizer directory (containing vocab.json)")
    ap.add_argument("--out", required=True, help="Output .bin path")
    ap.add_argument("--no-cyrillic", action="store_true", help="Exclude Cyrillic tokens (EN + Code only)")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=85611,
        help="Target vocab size keeping all byte/special + Cyrillic + highest-frequency ASCII/code tokens (0 = unlimited)",
    )
    args = ap.parse_args()

    tok_dir = Path(args.tokenizer_dir).resolve()
    vocab_path = tok_dir / "vocab.json"
    if not vocab_path.is_file():
        raise SystemExit(f"vocab.json not found in {tok_dir}")

    vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
    include_ru = not args.no_cyrillic
    kept = select_zero_cjk_ids(vocab, include_cyrillic=include_ru, max_tokens=args.max_tokens)

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack(f"<{len(kept)}I", *kept))

    print(
        f"Wrote {out} ({len(kept)} / {len(vocab)} tokens, {out.stat().st_size / 1024:.1f} KiB, "
        f"zero-CJK, cyrillic={'on' if include_ru else 'off'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
