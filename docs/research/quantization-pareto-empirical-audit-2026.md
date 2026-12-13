# Empirical Apple Silicon Quantization Pareto Audit (2026) — Issue #1214

> **Audit Snapshot:** `origin/main` (`244072d`) · **Date:** 2026-12-13  
> **Scope:** Strictly directly observed repository infrastructure, real-weight measurements in [`docs/models.md`](../models.md), public Hugging Face artifacts under `goodmai/*`, and publication targets (`goodmai/basalt-site`, `goodmai/apple-silicon-quantization-pareto-2026`). No numbers are interpolated or extrapolated.

---

## 1. Deliverable Status Summary (`#1214`)

| Acceptance Criterion | Status | Observed Evidence | Remaining Gap |
|---|---|---|---|
| **1. Reproducible benchmark harness (`scripts/` or `basalt bench`) emitting JSONL** | **Harness implemented & unit-tested** | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift), [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift), [`QuantizationParetoTests.swift`](../../Tests/BasaltTests/Quantization/QuantizationParetoTests.swift), [`apple-silicon-quantization-pareto-2026.md`](apple-silicon-quantization-pareto-2026.md) | Controlled multi-method real-weight sweep JSONL (`samples.jsonl`, `pareto-frontier.jsonl`, `pareto-table.csv`) has not yet been executed and committed. |
| **2. Practitioner decision matrix by model class & Apple Silicon RAM tier (`16/24/32/64/128+ GB`)** | **Partial (24 GB M4 Pro measurements in `docs/models.md`)** | Real-weight measurements exist in [`docs/models.md`](../models.md) for Dense, Hybrid-Recurrent, Sparse-MoE+PLE, and Vision-Multimodal checkpoints on M4 Pro 24 GB, plus [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift). | Cross-archetype controlled comparison across all 13 `QuantizationParetoMethod`s and 16/24/32/64/128+ GB UMA tiers is not yet measured/compiled. |
| **3. New `/blog/` article + section in `goodmai/basalt-site`** | **Not started** | `goodmai/basalt-site` root contains only `.github`, `.nojekyll`, `LICENSE`, `README.md`, `app.js`, `assets`, `i18n.js`, `index.html`, `monograph`, `scripts`, `styles.css`, `volcano-sky.js` — no `/blog/` directory exists. | Generate `ParetoSiteChartPayload` via `QuantizationParetoAnalyzer.renderSiteChartJSON(...)` and add `/blog/` article + charts in `goodmai/basalt-site`. |
| **4. Raw data + Markdown article published on Hugging Face (`goodmai/apple-silicon-quantization-pareto-2026`)** | **Not started** | `https://huggingface.co/api/datasets/goodmai/apple-silicon-quantization-pareto-2026` and `.../api/models/...` both return HTTP `401` (`datasets?author=goodmai` lists only the 3 monograph datasets). | Publish `samples.jsonl`, `pareto-frontier.jsonl`, `pareto-table.csv`, and dataset card via `QuantizationParetoAnalyzer.renderHFDatasetCard(...)`. |

---

## 2. Implemented Tooling & Schema Coverage

[`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) and [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) already implement the deterministic evaluation substrate:

- **Methods (`QuantizationParetoMethod`, 13 cases):** `bf16`, `affine_rtn`, `mxfp4`, `nvfp4`, `nf4`, `sinq`, `macaq_hadamard`, `macaq_procrustes`, `flatquant`, `macaq_lv`, `macaq_vq`, `pv_tuning`, `hybrid_moe`.
- **Archetypes (`ParetoModelArchetype`, 4 cases):** `dense`, `hybrid_recurrent`, `sparse_moe_ple`, `vision_multimodal`.
- **Zero-Swap Watchdog & Fail-Closed Validation:** Rejects any sample with `vm_compressions > 0 || vm_swapouts > 0` (captured via `/usr/bin/vm_stat` pre/post deltas) as well as non-finite or out-of-range metrics (`effective_bpw`, `wikitext_ppl`, `decode_tok_per_sec`, `top1_agreement`, `passkey_retention`, `mbu_percent`).
- **Harness Pipeline:** [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) checks CI `Unit Tests` idle status, acquires `/private/tmp/basalt-gpu.lock/owner`, verifies `Basalt models inspect <model> --json` (`intact: true`), scores WikiText-2 via `Basalt serve --rest` (`POST /v1/score`, `GET /api/v1/stats`), measures decode/TTFT/peak memory via `.build/release/PerformanceBenchmark`, and writes `samples.jsonl`, `pareto-frontier.jsonl`, `pareto-table.csv`, and `pareto-report.md`.

---

## 3. Directly Observed Real-Weight Measurements (`docs/models.md`, M4 Pro 24 GB)

The following measurements are compiled verbatim from [`docs/models.md`](../models.md) (release builds on Apple M4 Pro 24 GB). Cells not recorded in `docs/models.md` are marked `—` rather than estimated.

### 3.1 Controlled Quality vs BF16 Reference (`basalt models quality`, 96 prompts, `0.14`)

| Model / Pack | Quantization | KL Mean | KL p99 | Top-1 Agreement | PPL Ratio | Chat Top-1 | Reasoning Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` affine | **0.0145** | **0.184** | **96.68%** | **1.014** | 93.85% | 98.41% |
| `goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX` | `PV-MACaQ 3-bit` affine | 0.0567 | 0.730 | 93.74% | 1.058 | 88.28% | 96.79% |
| `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | Plain `3-bit` affine (`g64`) | 0.0954 | 1.177 | 91.88% | 1.108 | 85.61% | 95.64% |
| `mlx-community/gemma-4-12B-it-qat-4bit` | QAT `4-bit` | 0.0419 | 0.697 | 95.63% | 1.054 | 92.85% | 97.58% |

### 3.2 Directly Observed Memory, Throughput & Fidelity Across Archetypes (`0.8`–`0.16+`)

| Archetype | Model / Checkpoint | Format / Bit-Width | Active / Peak RAM | Decode (`tok/s`) | Quality / Notes (`docs/models.md`) |
|---|---|---|---|---|---|
| **Dense / Hybrid-Dense** | `KRAFTON/Raon-1-nano-mlx` | BF16 | `5971 MB` active | `43.95` (`TTFT 0.080 s`) | Ladder `1/5` (`0.15`) |
| **Dense / Hybrid-Dense** | `KRAFTON/Raon-1-nano-mlx` | Stock `affine:4:64` | `1722 MB` active (`2.03 GB` peak at 9.7K, `0` swap-outs) | `58.55` (`TTFT 0.066 s`) | Ladder `0/5`, `max KL 0.0`, Passkey `20/20` (`4K–64K`) (`0.15`) |
| **Dense / Hybrid-Dense** | `KRAFTON/Raon-1-nano-mlx` | `PV-MACaQ 4-bit` | `4472 MB` active (`4.37 GB` disk) | `52.42` (`TTFT 0.066 s`) | `valKL 0.0071 → 0.0069` (`0.15`) |
| **Dense / Hybrid-Dense** | `Qwen3.5-9B-PV-MACaQ-4bit` | `PV-MACaQ 4-bit` (`g64`) | `6.68 GB` (`−33%` vs `8-bit`) | `35.6–41.6` (p50 `43.22`, `+52%` vs `8-bit` `24.7–27.3`) | `valKL = 0.0044`, `probe_ppl = 1.28`, 4/5 rungs (`0.12`) |
| **Dense / Hybrid-Dense** | `goodmai/gemma-4-12B-it-qat-4bit` | QAT `4-bit` | `10.51 GB` (`0.12`) / `11.32 GB` peak (`0.14`) | `19.6–21.0` plain (mean `20.6`); `34.5` `--mtp` | 4/5 rungs + Lunar `6/6` (`0.12`, `0.14`) |
| **Dense / Hybrid-Dense** | `goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` | `PV-MACaQ 3.2 bpw` | `15.1 GB` (`18.09 GB` peak) | `11.6–13.5` (p50 `14.07`, p95 `14.42`) | `probe_ppl = 2.39`, 4/5 rungs + Lunar `4/6`; fits 24 GB where 4-bit OOMs (`0.12`) |
| **Dense / Hybrid-Dense** | `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` (`g64`) | `15.3 GB` (`17.45 GB` peak) | `9.4–11.4` (p50 `11.59`, p95 `11.86`) | `probe_ppl = 1.23`, SQNR `20.61 → 21.59 dB` (`MSE −19.5%`), 4/5 rungs (`0.12`) |
| **Dense / Hybrid-Dense** | `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | Plain `3-bit` affine | `~11.8 GB` | `15–19` | Thinking necessity gap `+0.30` (`20/20` on vs `14/20` off) (`0.8`, `0.14`) |
| **Dense / Hybrid-Dense** | `goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native` | `GSQ-RCO IQ3_S` | `~12.4 GB` | `5.2` | WikiText-2 PPL `4.169`, `300/300` System One (`0.8`) |
| **Dense / Hybrid-Dense** | `goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` | `2-bit` ternary (`prism_hadamard_qwen35`) | `7.4 GB` | `20.9–21.5` plain (`27.1` `--mtp` code) | Hybrid GDN (`0.8`) |
| **Hybrid-Recurrent** | `goodmai/flung-8b-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4/6-bit` mixed | `8800 MB` | `48 tok / 14.50 s` | Real-weight REST verified (`0.16+`) |
| **Hybrid-Recurrent** | `goodmai/Lumine2-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `6170 MB` | `38.13` | `ModelProbe` pass PPL `1.62` (`0.16+`) |
| **Sparse-MoE+PLE** | `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` | `MACaQ` mixed `3/4/6-bit` affine | `16.15 GB` active (`17.48 GB` peak, `--expert-streaming --expert-cache-gb 2`) | `34.27` (`33.9–35.8`; prefill `128.95`, `TTFT 0.359 s`) | `ModelProbe` PPL `1.18`, entropy `0.42 nats`, `0` refused admissions (`0.15`) |
| **Sparse-MoE+PLE** | `goodmai/gemma-4-26B-A4B-it-qat-4bit` | QAT `4-bit` | `14.92 GB` (`0.12`) / `15.17 GB` peak (`0.14`) | `56.0–63.4` (`0.12`) / `58.7–68.5` mean `66.4` (`0.14`) | 4/5 rungs, Lunar `5/6` (`0.12`, `0.14`) |
| **Sparse-MoE+PLE** | `goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` (`g32` + 8-bit shared) | `16.75 GB` | `49.2–54.8` | `3.41×` switch WHT kernel speedup (`0.12`) |
| **Sparse-MoE+PLE** | `goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX` | `MACaQ 3-bit` | `14.64 GB` | `64.0–74.7` (`68.7` at 8K) | `probe_ppl = 1.46` (`0.12`) |
| **Sparse-MoE+PLE** | `goodmai/Qwen3.6-35B-A3B-8bit` | `8-bit` (`--experimental-expert-streaming`) | `9.00 GiB` expert cache | `13.75 ± 0.00` | `0` swapouts (`0.14`) |
| **Sparse-MoE+PLE** | `Recursive/Flint-40B-A2.5B` | `flint-oQ3e` (`g32`) | `17.61 GB` | `67.02` decode (`273.5` prefill) | `0` swap on 24 GB (`0.11`) |
| **Sparse-MoE+PLE** | `KRAFTON/Raon-1-mini-mlx` | `nvfp4:4:16` | `16727 MB` active (`16.82 GB` peak) | `39.67` (`TTFT 0.128 s`) | `85605–152028` swap-outs on 24 GB (fails Zero-Swap Watchdog at 24 GB) (`0.15`) |
| **Vision-Multimodal** | `goodmai/granite-docling-v2-2b-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `1889 MB` | `95.29` (`TTFT 0.100 s`) | Real-weight REST verified (`0.16+`) |
| **Vision-Multimodal** | `goodmai/Unlimited-SVG-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `2426 MB` | `305.95` (`TTFT 0.069 s`) | Real-weight REST verified (`0.16+`) |

---

## 4. Published `goodmai/*` Hugging Face Model Inventory

Querying `https://huggingface.co/api/models?author=goodmai&limit=200` on `2026-12-13` returned **91 public model repositories** totaling **13,137** 30-day downloads:

| Category | Repo Count | Notable Published Packs Not Yet in `docs/models.md` / Pareto Sweeps |
|---|---:|---|
| `PV-MACaQ` / `PV-Tuned` | 37 | `gpt-oss-20b-PV-MACaQ-{3bit,4bit}-Affine-MLX`, `Raon-1-mini-PV-MACaQ-{3bit,4bit}-Affine-MLX`, `Flint-40B-A2.5B-PV-MACaQ-3bit-MLX`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-PV-MACaQ-{3bit,4bit-MXFP4}-MLX`, `MiniCPM5-15B-A2.5B-PV-MACaQ-3bit-Affine-MLX`, `Inkling-2-Mini-PV-MACaQ-3bit-Affine-MLX`, `gemma-4-{E2B,E4B,12B,31B}-it-PV-MACaQ-4bit-MXFP4-MLX` |
| Stock / QAT / OCR / Embed / MTP | 32 | `Qwen3.8-27B-GPTQ-4bit`, `Qwen3.8-27B-MTPLX-Optimized-Speed`, `Qwen3.5-9B-MTP` |
| `MACaQ` (without PV tag) | 9 | `LFM3-1.7B-MLX-MACaQ-4.25bpw`, `OLMoE-1B-7B-MLX-MACaQ-4.25bpw`, `Spark-X2.6-4B-MLX-MACaQ-Hadamard-4.25bpw`, `Qwen3.5-9B-MLX-MACaQ-Hadamard-4.25bpw`, `Ornith-1.5-9B-MACaQ-{3bit,MXFP4}-MLX`, `Z-Image-MACaQ-Diff4Diff-W4A4`, `Wan2.2-TI2V-5B-MACaQ-Diff4Diff-W4A4` |
| `QTIP` | 5 | `Qwen3.8-27B-QTIP-{2.0,2.5,3.0}bpw-MLX`, `gemma-4-26B-A4B-it-QTIP-{2.5,3.0}bpw-MLX` |
| `GSQ-RCO` | 3 | `Qwen3.8-27B-GSQ-RCO-IQ3_S-GGUF` (1,354 dl), `Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native` (453 dl), `Qwen3.8-27B-GSQ-RCO-MLX` (256 dl) |
| `TS Solver` | 3 | `basalt-ts-v2-solver`, `basalt-ts-v3-solver`, `basalt-ts-v3-narde-expert` |
| `PHOTON` | 2 | `Qwen3-4B-Instruct-2507-PHOTON-MLX` (324 dl), `Llama-3.2-1B-Instruct-PHOTON-MLX` (33 dl) |

---

## 5. Unmeasured Matrix Cells Needed to Close `#1214`

1. **Controlled `quant_pareto_runner.swift` sweeps (Zero-Swap Watchdog enforced):** No repository sweep yet covers `sinq`, `macaq_procrustes`, `flatquant`, `macaq_lv`, `macaq_vq`, `nf4`, `mxfp4`, or `nvfp4` side-by-side on identical WikiText-2 / KL / passkey prompts, nor `goodmai`'s published `QTIP` (`2.0/2.5/3.0 bpw`) packs.
2. **Multi-tier UMA coverage:** Existing measurements in `docs/models.md` are almost exclusively on **M4 Pro 24 GB**; `16 GB`, `32 GB`, `64 GB`, and `128+ GB` UMA tiers are not yet systematically benchmarked.
3. **External publication deliverables:**
   - Add `/blog/` section + `ParetoSiteChartPayload` JSON charts to `goodmai/basalt-site`.
   - Create and populate `goodmai/apple-silicon-quantization-pareto-2026` on Hugging Face with raw `samples.jsonl`, `pareto-frontier.jsonl`, `pareto-table.csv`, and dataset card.
