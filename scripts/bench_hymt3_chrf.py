#!/usr/bin/env python3
"""Reproducible chrF++ evaluation harness for Hy-MT3 (1.8B, 7B, 30B-A3B) (#920).

Evaluates en->ru, ru->en, and zh->en against a live `Basalt serve` endpoint using
the Hy-MT3 model card prompt and computes both exact chrF++ (matching
`TranslationMetrics.chrfPP` in `BasaltBench`) and `sacrebleu` chrF++ if installed.
Also computes the 8-bit 30B-A3B fit arithmetic from cached safetensors headers.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from typing import Any

DEFAULT_DATASET = pathlib.Path(__file__).resolve().parent / "fixtures" / "hymt3_chrf_eval.jsonl"
DEFAULT_COMPOSE_SWIFT = pathlib.Path(__file__).resolve().parent.parent / "Sources" / "BasaltCore" / "ComposeProfileCatalog+HyMT3.swift"
DEFAULT_PAIRS = ("en-ru", "ru-en", "zh-en")

GIB_BYTES = 1024.0 ** 3
DEFAULT_24GB_EXPERT_CACHE_GIB = 10.5
TIER_WORKING_SET_GIB = {
    "16gb": 11.5,
    "24gb": 17.5,
    "32-36gb": 26.5,
    "64gb": 48.0,
}

MODEL_CARD_CHRF = {
    "Xylolabs/Hy-MT3-1.8B-MLX-8bit": {"zh-en": None, "overall_6dir": None},
    "Xylolabs/Hy-MT3-7B-MLX-4bit": {"zh-en": None, "overall_6dir": None},
    "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit": {"zh-en": 52.27, "overall_6dir": 43.77},
    "Xylolabs/Hy-MT3-30B-A3B-MLX-8bit": {"zh-en": 52.40, "overall_6dir": 43.91},
    "tencent/Hy-MT3-30B-A3B": {"zh-en": 52.45, "overall_6dir": 43.80},
}

_NON_EXPERT_30B_BYTES = 1_794_222_592
HYMT3_LINE_SPECS: list[dict[str, Any]] = [
    {
        "variant_id": "hy-mt3-1.8b-8bit",
        "family": "1.8B",
        "bits": 8,
        "model_id": "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
        "model_type": "hunyuan_v1_dense",
        "is_moe": False,
        "non_expert_bytes": 1_932_735_283,
        "expert_bytes": 0,
        "runtime_overhead_gib": 0.4,
        "compose_profiles": [
            {"id": "16gb-translate-hymt3-1.8b", "tier": "16gb", "peak_gb": 2.2, "expert_cache_gb": None},
        ],
    },
    {
        "variant_id": "hy-mt3-7b-4bit",
        "family": "7B",
        "bits": 4,
        "model_id": "Xylolabs/Hy-MT3-7B-MLX-4bit",
        "model_type": "hunyuan_v1_dense",
        "is_moe": False,
        "non_expert_bytes": 4_294_967_296,
        "expert_bytes": 0,
        "runtime_overhead_gib": 0.8,
        "compose_profiles": [
            {"id": "24gb-translate-hymt3-7b", "tier": "24gb", "peak_gb": 4.8, "expert_cache_gb": None},
        ],
    },
    {
        "variant_id": "hy-mt3-30b-a3b-4bit",
        "family": "30B-A3B",
        "bits": 4,
        "model_id": "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit",
        "model_type": "hy_v3",
        "is_moe": True,
        "non_expert_bytes": _NON_EXPERT_30B_BYTES,
        "expert_bytes": 17_500_000_000 - _NON_EXPERT_30B_BYTES,
        "runtime_overhead_gib": 2.5,
        "compose_profiles": [
            {"id": "24gb-translate-hymt3-30b", "tier": "24gb", "peak_gb": 15.8, "expert_cache_gb": 10.5},
            {"id": "36gb-translate-hymt3-30b", "tier": "32-36gb", "peak_gb": 18.8, "expert_cache_gb": None},
        ],
    },
    {
        "variant_id": "hy-mt3-30b-a3b-8bit",
        "family": "30B-A3B",
        "bits": 8,
        "model_id": "Xylolabs/Hy-MT3-30B-A3B-MLX-8bit",
        "model_type": "hy_v3",
        "is_moe": True,
        "non_expert_bytes": _NON_EXPERT_30B_BYTES,
        "expert_bytes": 31_960_000_000 - _NON_EXPERT_30B_BYTES,
        "runtime_overhead_gib": 2.5,
        "compose_profiles": [],
    },
]


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def tokenize_words(text: str) -> list[str]:
    return [tok for tok in re.split(r"[^\w]+", text.lower(), flags=re.UNICODE) if tok]


def ngram_pr(hyp: list[Any], ref: list[Any], n: int) -> tuple[float, float]:
    if len(hyp) < n or len(ref) < n:
        return 0.0, 0.0
    hyp_counts = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
    ref_counts = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
    overlap = sum(min(c, ref_counts[g]) for g, c in hyp_counts.items() if g in ref_counts)
    p = overlap / max(1, len(hyp) - n + 1)
    r = overlap / max(1, len(ref) - n + 1)
    return p, r


def chrf_pp_sentence(hypothesis: str, reference: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    hyp_norm = collapse_whitespace(hypothesis)
    ref_norm = collapse_whitespace(reference)
    if not hyp_norm or not ref_norm:
        return 0.0
    hyp_chars = list(hyp_norm)
    ref_chars = list(ref_norm)
    hyp_words = tokenize_words(hyp_norm)
    ref_words = tokenize_words(ref_norm)

    precision_sum = 0.0
    recall_sum = 0.0
    orders = 0
    for n in range(1, max(1, char_order) + 1):
        p, r = ngram_pr(hyp_chars, ref_chars, n)
        precision_sum += p
        recall_sum += r
        orders += 1
    for n in range(1, max(0, word_order) + 1):
        p, r = ngram_pr(hyp_words, ref_words, n)
        precision_sum += p
        recall_sum += r
        orders += 1
    avg_p = precision_sum / max(1, orders)
    avg_r = recall_sum / max(1, orders)
    if avg_p + avg_r <= 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def score_sacrebleu_chrf(hyps: list[str], refs: list[str]) -> tuple[float | None, str]:
    try:
        import sacrebleu  # type: ignore

        metric = sacrebleu.metrics.CHRF(word_order=2)
        corpus = metric.corpus_score(hyps, [refs])
        return float(corpus.score), str(metric.get_signature())
    except ImportError:
        return None, "sacrebleu-not-installed"


def build_hymt3_prompt(source: str, target_name: str) -> str:
    return (
        f"Translate the following text into {target_name}. "
        f"Note that you should only output the translated result without any additional explanation:\n\n"
        f"{source}"
    )


def load_dataset(path: pathlib.Path, pairs: tuple[str, ...], limit_per_pair: int | None) -> list[dict[str, Any]]:
    allowed = {p.lower() for p in pairs}
    counts: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            src_lang = item.get("source_lang", "en")
            tgt_lang = item["target_lang"]
            pair = f"{src_lang}-{tgt_lang}".lower()
            if allowed and pair not in allowed:
                continue
            if limit_per_pair is not None and counts[pair] >= limit_per_pair:
                continue
            item["lang_pair"] = pair
            rows.append(item)
            counts[pair] += 1
    return rows


def translate_chat(base_url: str, model: str, source: str, target_name: str, max_tokens: int, timeout: float) -> tuple[str, float, dict[str, Any]]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": build_hymt3_prompt(source, target_name)}],
    }
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    content = body["choices"][0]["message"]["content"].strip()
    return content, elapsed_ms, body.get("usage", {})


def wait_for_server(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = base_url.rstrip("/") + "/api/v1/stats"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Basalt serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for Basalt serve at {base_url}")


def compute_8bit_30b_fit() -> dict[str, Any]:
    cache_root = pathlib.Path.home() / ".cache/huggingface/hub/models--Xylolabs--Hy-MT3-30B-A3B-MLX-4bit/snapshots"
    snaps = sorted(glob.glob(str(cache_root / "*")))
    if not snaps:
        return {"cached_4bit_found": False}
    snap = snaps[-1]
    expert_4bit = 0
    non_expert = 0
    for sf in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        with open(sf, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                size = meta["data_offsets"][1] - meta["data_offsets"][0]
                if "switch_mlp" in key:
                    expert_4bit += size
                else:
                    non_expert += size
    gib = 1024.0 ** 3
    non_exp_gib = non_expert / gib
    exp_4bit_gib = expert_4bit / gib
    est_8bit_total_gib = 31.96 * (1e9 / gib)
    est_8bit_exp_gib = max(0.0, est_8bit_total_gib - non_exp_gib)
    resident_plus_arena_24gb = non_exp_gib + 10.5 + 2.5
    return {
        "cached_4bit_found": True,
        "non_expert_gib": round(non_exp_gib, 3),
        "experts_4bit_gib": round(exp_4bit_gib, 3),
        "total_4bit_gib": round(non_exp_gib + exp_4bit_gib, 3),
        "estimated_8bit_total_gib": round(est_8bit_total_gib, 3),
        "estimated_8bit_experts_gib": round(est_8bit_exp_gib, 3),
        "fits_24gb_streamed_non_expert": non_exp_gib < 4.0 and resident_plus_arena_24gb < 18.0,
        "estimated_24gb_streamed_peak_gib": round(resident_plus_arena_24gb, 2),
    }


def render_markdown_table(model: str, summary: dict[str, dict[str, Any]]) -> str:
    lines = [
        f"### Hy-MT3 chrF++ (`{model}`)",
        "",
        "| Direction | Segments | Basalt chrF++ | sacreBLEU chrF++ | Card ref (zh-en) | Mean latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    card = MODEL_CARD_CHRF.get(model, {})
    for pair in DEFAULT_PAIRS:
        if pair not in summary:
            continue
        row = summary[pair]
        sb = f"{row['sacrebleu_chrf_pp']:.2f}" if row["sacrebleu_chrf_pp"] is not None else "—"
        ref = f"{card[pair]:.2f}" if card.get(pair) is not None else "—"
        lines.append(
            f"| `{pair}` | {row['segments']} | {row['basalt_chrf_pp']:.2f} | {sb} | {ref} | {row['mean_latency_ms']:.1f} |"
        )
    overall = summary.get("_overall")
    if overall:
        sb = f"{overall['sacrebleu_chrf_pp']:.2f}" if overall["sacrebleu_chrf_pp"] is not None else "—"
        lines.append(
            f"| **mean** | {overall['segments']} | **{overall['basalt_chrf_pp']:.2f}** | {sb} | — | {overall['mean_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def evaluate_rows(
    rows: list[dict[str, Any]],
    model: str,
    translator: Any,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    for item in rows:
        hyp, elapsed_ms, usage = translator(item)
        score = chrf_pp_sentence(hyp, item["reference"])
        rec = {
            "id": item["id"],
            "lang_pair": item["lang_pair"],
            "source": item["source"],
            "reference": item["reference"],
            "hypothesis": hyp,
            "basalt_chrf_pp": round(score, 4),
            "latency_ms": round(elapsed_ms, 2),
            "usage": usage,
        }
        records.append(rec)
        by_pair[item["lang_pair"]].append(rec)

    summary: dict[str, dict[str, Any]] = {}
    all_hyps: list[str] = []
    all_refs: list[str] = []
    all_scores: list[float] = []
    all_lat: list[float] = []
    for pair, items in sorted(by_pair.items()):
        hyps = [x["hypothesis"] for x in items]
        refs = [x["reference"] for x in items]
        sb, sig = score_sacrebleu_chrf(hyps, refs)
        scores = [x["basalt_chrf_pp"] for x in items]
        lats = [x["latency_ms"] for x in items]
        summary[pair] = {
            "segments": len(items),
            "basalt_chrf_pp": sum(scores) / max(1, len(scores)),
            "sacrebleu_chrf_pp": sb,
            "sacrebleu_signature": sig,
            "mean_latency_ms": sum(lats) / max(1, len(lats)),
        }
        all_hyps.extend(hyps)
        all_refs.extend(refs)
        all_scores.extend(scores)
        all_lat.extend(lats)

    overall_sb, overall_sig = score_sacrebleu_chrf(all_hyps, all_refs)
    summary["_overall"] = {
        "segments": len(records),
        "basalt_chrf_pp": sum(all_scores) / max(1, len(all_scores)),
        "sacrebleu_chrf_pp": overall_sb,
        "sacrebleu_signature": overall_sig,
        "mean_latency_ms": sum(all_lat) / max(1, len(all_lat)),
    }
    return records, summary


def compute_offline_variant_fit(spec: dict[str, Any], tier: str) -> dict[str, Any]:
    non_exp_gib = spec["non_expert_bytes"] / GIB_BYTES
    exp_gib = spec["expert_bytes"] / GIB_BYTES
    total_gib = (spec["non_expert_bytes"] + spec["expert_bytes"]) / GIB_BYTES
    overhead = spec["runtime_overhead_gib"]
    cap = TIER_WORKING_SET_GIB[tier]
    fits_resident = (total_gib + overhead) <= cap
    needs_streaming = spec["is_moe"] and not fits_resident
    cache_gib = DEFAULT_24GB_EXPERT_CACHE_GIB if needs_streaming else None
    resident_gib = non_exp_gib + (cache_gib if cache_gib is not None else exp_gib)
    peak_gib = resident_gib + overhead
    fits_24gb_streamed = (
        spec["is_moe"]
        and non_exp_gib < 4.0
        and (non_exp_gib + DEFAULT_24GB_EXPERT_CACHE_GIB + overhead) < 18.0
        and (non_exp_gib + DEFAULT_24GB_EXPERT_CACHE_GIB + overhead) <= TIER_WORKING_SET_GIB["24gb"]
    )
    return {
        "tier": tier,
        "working_set_cap_gib": cap,
        "total_gib": round(total_gib, 3),
        "non_expert_gib": round(non_exp_gib, 3),
        "expert_gib": round(exp_gib, 3),
        "expert_cache_gib": cache_gib,
        "streamed_peak_gib": round(peak_gib, 2),
        "fits_resident": fits_resident,
        "fits_working_set": peak_gib <= cap,
        "fits_24gb_streamed": fits_24gb_streamed,
    }


def compute_offline_8bit_30b_fit() -> dict[str, Any]:
    spec = next(s for s in HYMT3_LINE_SPECS if s["variant_id"] == "hy-mt3-30b-a3b-8bit")
    fit_24 = compute_offline_variant_fit(spec, "24gb")
    fit_64 = compute_offline_variant_fit(spec, "64gb")
    return {
        "model_id": spec["model_id"],
        "total_gib": fit_24["total_gib"],
        "non_expert_gib": fit_24["non_expert_gib"],
        "experts_gib": fit_24["expert_gib"],
        "streamed_24gb_peak_gib": fit_24["streamed_peak_gib"],
        "fits_24gb_streamed": fit_24["fits_24gb_streamed"],
        "fits_24gb_working_set": fit_24["fits_working_set"],
        "fits_64gb_resident": fit_64["fits_resident"],
    }


def verify_compose_alignment(compose_swift_path: pathlib.Path = DEFAULT_COMPOSE_SWIFT) -> dict[str, Any]:
    if not compose_swift_path.exists():
        return {"compose_file_found": False, "aligned": False, "profiles": {}}
    text = compose_swift_path.read_text(encoding="utf-8")
    pack_consts = {
        "hyMT3CompactPack": "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
        "hyMT37BPack": "Xylolabs/Hy-MT3-7B-MLX-4bit",
        "hyMT330BPack": "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit",
    }
    for const_name, expected_val in pack_consts.items():
        if f'static let {const_name} = "{expected_val}"' not in text:
            return {"compose_file_found": True, "aligned": False, "error": f"missing {const_name}", "profiles": {}}

    pattern = re.compile(
        r'id:\s*"([^"]+)",\s*tier:\s*\.(\w+),.*?model:\s*(\w+),\s*expertCacheGB:\s*(nil|[0-9.]+),\s*peakGB:\s*([0-9.]+)',
        re.DOTALL,
    )
    tier_map = {"gb16": "16gb", "gb24": "24gb", "gb36": "32-36gb", "gb64": "64gb"}
    parsed: dict[str, dict[str, Any]] = {}
    for m in pattern.finditer(text):
        pid, tier_enum, model_sym, cache_raw, peak_raw = m.groups()
        parsed[pid] = {
            "id": pid,
            "tier": tier_map.get(tier_enum, tier_enum),
            "model_id": pack_consts.get(model_sym, model_sym),
            "expert_cache_gb": None if cache_raw == "nil" else float(cache_raw),
            "peak_gb": float(peak_raw),
        }

    mismatches: list[str] = []
    expected_profiles = {
        p["id"]: {**p, "model_id": s["model_id"]}
        for s in HYMT3_LINE_SPECS
        for p in s["compose_profiles"]
    }
    for pid, exp in expected_profiles.items():
        actual = parsed.get(pid)
        if actual is None:
            mismatches.append(f"missing:{pid}")
            continue
        for field in ("tier", "model_id", "expert_cache_gb", "peak_gb"):
            if actual[field] != exp[field]:
                mismatches.append(f"{pid}.{field}:{actual[field]}!={exp[field]}")
        cap = TIER_WORKING_SET_GIB[exp["tier"]]
        if actual["peak_gb"] > cap:
            mismatches.append(f"{pid}.peak_gt_cap:{actual['peak_gb']}>{cap}")

    return {
        "compose_file_found": True,
        "aligned": not mismatches and len(parsed) == len(expected_profiles),
        "mismatches": mismatches,
        "profiles": parsed,
    }


def build_line_report(input_jsons: list[pathlib.Path] | None = None) -> dict[str, Any]:
    measured_by_model: dict[str, dict[str, Any]] = {}
    for path in input_jsons or []:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model_id = payload["model"]
        measured_by_model[model_id] = payload.get("summary", {})

    variants_out: list[dict[str, Any]] = []
    for spec in HYMT3_LINE_SPECS:
        model_id = spec["model_id"]
        card = MODEL_CARD_CHRF.get(model_id, {})
        summary = measured_by_model.get(model_id, {})
        zh_en_measured = summary.get("zh-en", {}).get("basalt_chrf_pp") if summary else None
        zh_en_ref = card.get("zh-en")
        delta = (zh_en_measured - zh_en_ref) if (zh_en_measured is not None and zh_en_ref is not None) else None
        tiers = {t: compute_offline_variant_fit(spec, t) for t in TIER_WORKING_SET_GIB}
        variants_out.append({
            "variant_id": spec["variant_id"],
            "family": spec["family"],
            "bits": spec["bits"],
            "model_id": model_id,
            "model_type": spec["model_type"],
            "is_moe": spec["is_moe"],
            "card_baseline": card,
            "compose_profiles": spec["compose_profiles"],
            "tiers": tiers,
            "measured_chrf": {
                pair: summary[pair]["basalt_chrf_pp"]
                for pair in DEFAULT_PAIRS
                if pair in summary
            },
            "zh_en_delta_from_card": round(delta, 4) if delta is not None else None,
        })

    return {
        "line": "Hy-MT3",
        "required_pairs": list(DEFAULT_PAIRS),
        "offline_8bit_30b_fit": compute_offline_8bit_30b_fit(),
        "compose_alignment": verify_compose_alignment(),
        "variants": variants_out,
    }


def run_self_test() -> int:
    assert abs(chrf_pp_sentence("The weather is very nice today.", "The weather is very nice today.") - 100.0) < 1e-6
    assert chrf_pp_sentence("zzzz", "Сегодня утром погода ясная.") < 5.0
    assert chrf_pp_sentence("", "hello") == 0.0
    prompt = build_hymt3_prompt("今天天气很好。", "English")
    assert "Translate the following text into English." in prompt and prompt.endswith("今天天气很好。")
    rows = load_dataset(DEFAULT_DATASET, DEFAULT_PAIRS, limit_per_pair=None)
    assert len(rows) == 45, f"expected 45 curated rows, got {len(rows)}"
    by_pair = Counter(r["lang_pair"] for r in rows)
    assert by_pair == {"en-ru": 15, "ru-en": 15, "zh-en": 15}, f"unexpected pair counts: {by_pair}"
    _, summary = evaluate_rows(rows, "Xylolabs/Hy-MT3-30B-A3B-MLX-4bit", lambda item: (item["reference"], 12.5, {}))
    assert summary["en-ru"]["basalt_chrf_pp"] > 99.9
    assert summary["ru-en"]["basalt_chrf_pp"] > 99.9
    assert summary["zh-en"]["basalt_chrf_pp"] > 99.9
    table = render_markdown_table("Xylolabs/Hy-MT3-30B-A3B-MLX-4bit", summary)
    assert "`en-ru`" in table and "`ru-en`" in table and "`zh-en`" in table
    table_18b = render_markdown_table("Xylolabs/Hy-MT3-1.8B-MLX-8bit", summary)
    assert "`zh-en`" in table_18b and "| — |" in table_18b

    fit_8bit = compute_offline_8bit_30b_fit()
    assert abs(fit_8bit["total_gib"] - 29.765) < 0.005, fit_8bit
    assert abs(fit_8bit["non_expert_gib"] - 1.671) < 0.002, fit_8bit
    assert abs(fit_8bit["streamed_24gb_peak_gib"] - 14.67) < 0.01, fit_8bit
    assert fit_8bit["fits_24gb_streamed"] is True and fit_8bit["fits_24gb_working_set"] is True
    assert fit_8bit["fits_64gb_resident"] is True

    compose_check = verify_compose_alignment()
    assert compose_check["compose_file_found"] is True, compose_check
    assert compose_check["aligned"] is True, compose_check

    assert len(HYMT3_LINE_SPECS) == 4
    assert {s["family"] for s in HYMT3_LINE_SPECS} == {"1.8B", "7B", "30B-A3B"}
    assert MODEL_CARD_CHRF["Xylolabs/Hy-MT3-30B-A3B-MLX-4bit"]["zh-en"] == 52.27
    assert MODEL_CARD_CHRF["Xylolabs/Hy-MT3-30B-A3B-MLX-8bit"]["zh-en"] == 52.40

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_paths: list[pathlib.Path] = []
        for idx, spec in enumerate(HYMT3_LINE_SPECS):
            _, var_summary = evaluate_rows(rows, spec["model_id"], lambda item: (item["reference"], 10.0 + idx, {}))
            p = pathlib.Path(tmpdir) / f"var_{idx}.json"
            p.write_text(json.dumps({"model": spec["model_id"], "summary": var_summary}), encoding="utf-8")
            tmp_paths.append(p)
        line_rep = build_line_report(tmp_paths)
        assert len(line_rep["variants"]) == 4
        assert line_rep["compose_alignment"]["aligned"] is True
        v30_4 = next(v for v in line_rep["variants"] if v["variant_id"] == "hy-mt3-30b-a3b-4bit")
        assert abs(v30_4["zh_en_delta_from_card"] - (100.0 - 52.27)) < 1e-3
        assert v30_4["tiers"]["16gb"]["fits_working_set"] is False
        assert v30_4["tiers"]["24gb"]["fits_working_set"] is True
        assert v30_4["tiers"]["32-36gb"]["fits_resident"] is True

    print("bench_hymt3_chrf.py self-test OK (45 curated segments, 4 Hy-MT3 variants, Compose alignment, 8-bit 30B fit)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Hy-MT3 chrF++ on en->ru, ru->en, zh->en (#920)")
    parser.add_argument("--model", default="Xylolabs/Hy-MT3-30B-A3B-MLX-4bit")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--dataset", type=pathlib.Path, default=DEFAULT_DATASET)
    parser.add_argument("--pairs", default=",".join(DEFAULT_PAIRS))
    parser.add_argument("--limit-per-pair", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--spawn-serve", action="store_true", help="Launch Release Basalt serve automatically")
    parser.add_argument("--basalt-bin", default=".build/out/Products/Release/Basalt")
    parser.add_argument("--port", type=int, default=18920)
    parser.add_argument("--expert-cache-gb", type=float, default=None)
    parser.add_argument("--output-json", type=pathlib.Path, default=None)
    parser.add_argument("--input-json", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--fit-8bit-30b", action="store_true", help="Print 8-bit 30B-A3B fit arithmetic and exit")
    parser.add_argument("--line-report", action="store_true", help="Print full Hy-MT3 line readiness & Compose report offline")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test with zero GPU")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.line_report:
        print(json.dumps(build_line_report(args.input_json), indent=2))
        return 0
    if args.fit_8bit_30b:
        print(json.dumps(compute_8bit_30b_fit(), indent=2))
        return 0

    pairs = tuple(p.strip().lower() for p in args.pairs.split(",") if p.strip())
    rows = load_dataset(args.dataset, pairs, args.limit_per_pair)
    if not rows:
        print("No evaluation segments matched requested pairs.", file=sys.stderr)
        return 2

    serve_proc: subprocess.Popen[bytes] | None = None
    serve_stderr: Any = None
    base_url = args.url
    try:
        if args.spawn_serve:
            base_url = f"http://127.0.0.1:{args.port}"
            cmd = [args.basalt_bin, "serve", "--model", args.model, "--rest", "--port", str(args.port)]
            if "30B" in args.model or args.expert_cache_gb is not None:
                cache_gb = args.expert_cache_gb if args.expert_cache_gb is not None else 10.5
                cmd += ["--experimental-expert-streaming", "--expert-cache-gb", str(cache_gb)]
            serve_stderr = tempfile.TemporaryFile()
            serve_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=serve_stderr)
            wait_for_server(base_url, serve_proc)

        records, summary = evaluate_rows(
            rows,
            args.model,
            lambda item: translate_chat(base_url, args.model, item["source"], item["target_name"], args.max_tokens, args.timeout),
        )
        print(render_markdown_table(args.model, summary))
        fit_info = compute_8bit_30b_fit()
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps({"model": args.model, "summary": summary, "fit_8bit_30b": fit_info, "samples": records}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    finally:
        try:
            if serve_proc is not None and serve_proc.poll() is None:
                serve_proc.send_signal(signal.SIGTERM)
                try:
                    serve_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    serve_proc.kill()
                    serve_proc.wait(timeout=5)
        finally:
            if serve_stderr is not None:
                serve_stderr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
