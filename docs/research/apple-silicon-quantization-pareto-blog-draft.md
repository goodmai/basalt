# Empirical Quantization Pareto Frontier on Apple Silicon Unified Memory (2026)

> **Publication Targets:** `goodmai/basalt-site` (`/blog/apple-silicon-quantization-pareto-2026`) · Hugging Face Dataset (`goodmai/apple-silicon-quantization-pareto-2026`)  
> **Reproducible Implementation:** [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) · [`QuantizationParetoDecisionMatrix.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoDecisionMatrix.swift) · [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift)  
> **Data Integrity Policy:** Every numeric measurement cited below comes verbatim from real-weight release runs on Apple M4 Pro (24 GB UMA) recorded in [`docs/models.md`](../models.md) and [`quantization-pareto-empirical-audit-2026.md`](quantization-pareto-empirical-audit-2026.md). Unmeasured method cells and non-24 GB hardware tiers are explicitly labeled **Pending Hardware Sweep**.

---

## Abstract (EN / RU)

### English
On Apple Silicon Unified Memory Architecture (UMA), LLM inference is constrained simultaneously by total memory footprint and DRAM bandwidth. Standard server-GPU quantization rankings break down when unified memory compression or swapouts occur (`vm_compressions > 0 || vm_swapouts > 0`), collapsing decode throughput and distorting latency measurements. Under Basalt's **Zero-Swap Watchdog**, we define a deterministic multi-objective Pareto frontier over `(effective_bpw min, wikitext_ppl min, logit_kl_divergence min, decode_tok_per_sec max)` across four model classes (`Dense`, `Hybrid-Recurrent`, `Sparse-MoE+PLE`, `Vision-Multimodal`) and five Apple Silicon UMA tiers (`16/24/32/64/128+ GB`). Directly observed M4 Pro 24 GB measurements show that `PV-MACaQ 4-bit` on `Qwen3.8-27B` achieves **0.0145 mean KL divergence**, **96.68% top-1 agreement**, and **1.014 PPL ratio** against BF16 at `15.3 GB` active RAM (`17.45 GB` peak), while `PV-MACaQ 3-bit` cuts `3-bit` KL by ~40% (`0.0954 -> 0.0567`) and halves the PPL penalty (`1.108 -> 1.058`). For 31B+ dense and 35B–40B sparse MoE models on 24 GB UMA, `PV-MACaQ 3.2 bpw` (`15.1 GB`), `MACaQ 3-bit` (`14.64–16.15 GB`, `34.27–74.7 tok/s`), and `flint-oQ3e` (`17.61 GB`, `67.02 tok/s`) stay zero-swap resident or cleanly streamed, whereas `KRAFTON/Raon-1-mini-mlx` (`nvfp4:4:16`, `16727 MB` active / `16.82 GB` peak) triggered `85,605–152,028` swap-outs at 24 GB and is rejected by the Zero-Swap Watchdog.

### Русский
На унифицированной памяти Apple Silicon (UMA) скорость и качество локального инференса одновременно ограничены объёмом памяти и пропускной способностью DRAM. Как только система начинает сжимать или сбрасывать страницы памяти (`vm_compressions > 0 || vm_swapouts > 0`), замеры пропускной способности и задержки становятся недействительными. В рамках **Zero-Swap Watchdog** мы строим детерминированный фронт Парето по `(effective_bpw min, wikitext_ppl min, logit_kl_divergence min, decode_tok_per_sec max)` для четырёх классов моделей (`Dense`, `Hybrid-Recurrent`, `Sparse-MoE+PLE`, `Vision-Multimodal`) и пяти уровней UMA (`16/24/32/64/128+ GB`). По прямым измерениям на Apple M4 Pro 24 GB, `PV-MACaQ 4-bit` на `Qwen3.8-27B` даёт среднюю KL-дивергенцию **0.0145**, совпадение **top-1 96.68%** и отношение перплексии **1.014** к BF16 при `15.3 GB` активной памяти (`17.45 GB` пик), а `PV-MACaQ 3-bit` снижает KL обычного 3-битного квантования примерно на 40% (`0.0954 -> 0.0567`) и вдвое уменьшает штраф PPL (`1.108 -> 1.058`). Напротив, `KRAFTON/Raon-1-mini-mlx` (`nvfp4:4:16`, `16727 MB` / `16.82 GB` пик) вызвал `85,605–152,028` свопов на 24 GB и был отклонён Zero-Swap Watchdog. Ячейки без контролируемых прогонов (`sinq`, `macaq_procrustes`, `flatquant`, `macaq_lv`, `macaq_vq`, `nf4`, `mxfp4`, `QTIP`, а также уровни `16/32/64/128+ GB`) отмечены как **Pending Hardware Sweep**.

---

## 1. Zero-Swap Watchdog & UMA Safety Ceilings

On macOS unified memory, GPU buffers and CPU allocations share the same physical RAM pool. `QuantizationParetoDecisionMatrix` models each Apple Silicon tier with explicit reserves for macOS/WindowServer/Metal runtime and KV-cache scratch space:

| UMA Tier | Total UMA | OS + Metal Reserve | KV + Scratch Budget | Safe Peak RSS Ceiling | Safe Resident Weight Ceiling | Hardware Coverage Status |
|---|---:|---:|---:|---:|---:|---|
| `16 GB UMA` (`uma16GB`) | `16.0 GiB` | `4.5 GiB` | `2.0 GiB` | `11.5 GiB` | **`9.5 GiB`** | Pending Hardware Sweep |
| `24 GB UMA` (`uma24GB`) | `24.0 GiB` | `5.5 GiB` | `2.5 GiB` | `18.5 GiB` | **`16.0 GiB`** | **Measured (M4 Pro 24 GB)** |
| `32 GB UMA` (`uma32GB`) | `32.0 GiB` | `6.0 GiB` | `3.5 GiB` | `26.0 GiB` | **`22.5 GiB`** | Pending Hardware Sweep |
| `64 GB UMA` (`uma64GB`) | `64.0 GiB` | `8.0 GiB` | `6.0 GiB` | `56.0 GiB` | **`50.0 GiB`** | Pending Hardware Sweep |
| `128+ GB UMA` (`uma128PlusGB`) | `128.0 GiB` | `12.0 GiB` | `12.0 GiB` | `116.0 GiB` | **`104.0 GiB`** | Pending Hardware Sweep |

Empirical validation on M4 Pro 24 GB matches this boundary:
- `goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` (`15.1 GB` active, `18.09 GB` peak) and `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` (`15.3 GB` active, `17.45 GB` peak) stay below `18.5 GiB` peak and complete cleanly with zero swap.
- `KRAFTON/Raon-1-mini-mlx` (`nvfp4:4:16`, `16727 MB` active / `16.82 GB` peak at 9.7K) exceeded available zero-swap headroom under 24 GB unified memory pressure, recording `85,605–152,028` swap-outs and failing the Zero-Swap Watchdog.

---

## 2. Observed Real-Weight Measurements (`M4 Pro 24 GB`)

### 2.1 Controlled Quality vs. BF16 Reference (`basalt models quality`, 96 prompts, `0.14`)

| Model / Pack | Format | KL Mean | KL p99 | Top-1 Agreement | PPL Ratio | Chat Top-1 | Reasoning Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` affine (`g64`) | **0.0145** | **0.184** | **96.68%** | **1.014** | 93.85% | 98.41% |
| `mlx-community/gemma-4-12B-it-qat-4bit` | QAT `4-bit` | 0.0419 | 0.697 | 95.63% | 1.054 | 92.85% | 97.58% |
| `goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX` | `PV-MACaQ 3-bit` affine | 0.0567 | 0.730 | 93.74% | 1.058 | 88.28% | 96.79% |
| `goodmai/Qwen3.8-27B-3bit-MLX-TextOnly` | Plain `3-bit` affine (`g64`) | 0.0954 | 1.177 | 91.88% | 1.108 | 85.61% | 95.64% |

### 2.2 Observed Archetype Footprint & Decode Throughput (`docs/models.md`)

| Archetype | Checkpoint | Format | Active / Peak RAM | Decode (`tok/s`) | Zero-Swap & Quality Notes |
|---|---|---|---|---|---|
| `dense` | `KRAFTON/Raon-1-nano-mlx` | `BF16` | `5971 MB` active | `43.95` (`TTFT 0.080 s`) | Ladder `1/5` |
| `dense` | `KRAFTON/Raon-1-nano-mlx` | Stock `affine:4:64` | `1722 MB` (`2.03 GB` peak at 9.7K) | `58.55` (`TTFT 0.066 s`) | `0` swap-outs, `max KL 0.0`, Passkey `20/20` (`4K–64K`), Ladder `0/5` |
| `dense` | `KRAFTON/Raon-1-nano-mlx` | `PV-MACaQ 4-bit` | `4472 MB` active (`4.37 GB` disk) | `52.42` (`TTFT 0.066 s`) | `valKL 0.0071 -> 0.0069` |
| `dense` | `Qwen3.5-9B-PV-MACaQ-4bit` | `PV-MACaQ 4-bit` (`g64`) | `6.68 GB` (`-33%` vs `8-bit`) | `35.6–41.6` (p50 `43.22`) | `valKL = 0.0044`, `probe_ppl = 1.28`, `4/5` rungs |
| `dense` | `goodmai/gemma-4-12B-it-qat-4bit` | QAT `4-bit` | `10.51 GB` (`11.32 GB` peak) | `19.6–21.0` (`34.5` `--mtp`) | `4/5` rungs + Lunar `6/6` |
| `dense` | `goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` | `PV-MACaQ 3.2 bpw` | `15.1 GB` (`18.09 GB` peak) | `11.6–13.5` (p50 `14.07`) | `probe_ppl = 2.39`, `4/5` rungs + Lunar `4/6`; fits 24 GB where 4-bit OOMs |
| `dense` | `goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` (`g64`) | `15.3 GB` (`17.45 GB` peak) | `9.4–11.4` (p50 `11.59`) | `probe_ppl = 1.23`, SQNR `20.61 -> 21.59 dB`, `4/5` rungs |
| `dense` | `goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native` | `GSQ-RCO IQ3_S` | `~12.4 GB` | `5.2` | WikiText-2 PPL `4.169`, `300/300` System One |
| `dense` | `goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` | `2-bit` ternary | `7.4 GB` | `20.9–21.5` (`27.1` `--mtp`) | Hybrid Gated DeltaNet |
| `hybrid_recurrent` | `goodmai/flung-8b-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4/6-bit` | `8800 MB` | `48 tok / 14.50 s` | Real-weight REST verified |
| `hybrid_recurrent` | `goodmai/Lumine2-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `6170 MB` | `38.13` | `ModelProbe` pass PPL `1.62` |
| `sparse_moe_ple` | `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` | `MACaQ` `3/4/6-bit` | `16.15 GB` (`17.48 GB` peak) | `34.27` (`128.95` prefill, `TTFT 0.359 s`) | `--expert-streaming --expert-cache-gb 2`, `ModelProbe` PPL `1.18`, `0` refused admissions |
| `sparse_moe_ple` | `goodmai/gemma-4-26B-A4B-it-qat-4bit` | QAT `4-bit` | `14.92 GB` (`15.17 GB` peak) | `56.0–63.4` / `58.7–68.5` (mean `66.4`) | `4/5` rungs, Lunar `5/6` |
| `sparse_moe_ple` | `goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` (`g32`) | `16.75 GB` | `49.2–54.8` | `3.41x` switch WHT kernel speedup |
| `sparse_moe_ple` | `goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX` | `MACaQ 3-bit` | `14.64 GB` | `64.0–74.7` (`68.7` at 8K) | `probe_ppl = 1.46` |
| `sparse_moe_ple` | `goodmai/Qwen3.6-35B-A3B-8bit` | `8-bit` (streamed) | `9.00 GiB` expert cache | `13.75 +/- 0.00` | `0` swapouts via `--experimental-expert-streaming` |
| `sparse_moe_ple` | `Recursive/Flint-40B-A2.5B` | `flint-oQ3e` (`g32`) | `17.61 GB` | `67.02` (`273.5` prefill) | `0` swap on 24 GB |
| `sparse_moe_ple` | `KRAFTON/Raon-1-mini-mlx` | `nvfp4:4:16` | `16727 MB` (`16.82 GB` peak) | `39.67` (`TTFT 0.128 s`) | **`85,605–152,028` swap-outs on 24 GB (Watchdog Rejected)** |
| `vision_multimodal` | `goodmai/granite-docling-v2-2b-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `1889 MB` | `95.29` (`TTFT 0.100 s`) | Real-weight REST verified |
| `vision_multimodal` | `goodmai/Unlimited-SVG-PV-MACaQ-4bit-Affine-MLX` | `PV-MACaQ 4-bit` | `2426 MB` | `305.95` (`TTFT 0.069 s`) | Real-weight REST verified |

### 2.3 Method Matrix Status (Pending Hardware Sweep Cells)

The following `QuantizationParetoMethod` formats defined in `QuantizationParetoCore.swift` do **not** yet have controlled side-by-side WikiText-2 / KL / passkey sweeps on identical checkpoints and remain **Pending Hardware Sweep**:
- `sinq`, `macaq_procrustes`, `flatquant`, `macaq_lv`, `macaq_vq`, `nf4`, `mxfp4`, `nvfp4` (outside `Raon-1-mini-mlx` 24 GB swap observation)
- Published `goodmai/*-QTIP-{2.0,2.5,3.0}bpw-MLX` checkpoints
- Hardware tiers `16 GB`, `32 GB`, `64 GB`, and `128+ GB` UMA

---

## 3. Practitioner Decision Matrix (`16..128+ GB` UMA × Model Class)

Generated deterministically by `QuantizationParetoDecisionMatrix.recommend(tier:modelClass:weightParamsBillions:prefersSpeed:)` at default class sizes (`Dense Small = 8B`, `Dense Mid = 27B`, `Sparse MoE = 35B`, `VLM = 8B`):

| UMA Tier | Safe Weight Ceiling | Model Class | Quality-First Method (`targetSpec`, BPW) | Speed-First Method | Est. Weight GiB (Quality) | Resident / Streaming | Empirical / Sweep Status |
|---|---:|---|---|---|---|---|---|
| `16 GB UMA` | `9.5 GiB` | Dense Small (`8B`) | `macaq_hadamard` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`16 GB`) |
| `16 GB UMA` | `9.5 GiB` | Dense Mid (`27B`) | `pv_tuning` (`macaq:affine:2:64`, `2.52`) | `pv_tuning` (`2.52`) | `7.92 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`16 GB`) |
| `16 GB UMA` | `9.5 GiB` | Sparse MoE (`35B`) | `hybrid_moe` (`macaq:moe:3.20`, `3.20`) | `hybrid_moe` (`3.20`) | `13.04 GiB` | **`Stream`** (`--expert-streaming`) | Pending Hardware Sweep (`16 GB`) |
| `16 GB UMA` | `9.5 GiB` | VLM (`8B`) | `pv_tuning` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`16 GB`) |
| `24 GB UMA` | `16.0 GiB` | Dense Small (`8B`) | `macaq_hadamard` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | **Observed (`Qwen3.5-9B`, `Raon-1-nano`)** |
| `24 GB UMA` | `16.0 GiB` | Dense Mid (`27B`) | `pv_tuning` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `14.21 GiB` | Resident (`Yes`; 31B steps to `3.20 bpw`) | **Observed (`Qwen3.8-27B`, `gemma-4-31B`)** |
| `24 GB UMA` | `16.0 GiB` | Sparse MoE (`35B`) | `macaq_hadamard` (`macaq:affine:3:64`, `3.52`) | `macaq_hadamard` (`3.52`) | `14.34 GiB` | Resident / `hybrid_moe` Stream | **Observed (`Qwen4-35B-A3B`, `Ornith-35B-A3B`)** |
| `24 GB UMA` | `16.0 GiB` | VLM (`8B`) | `pv_tuning` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | **Observed (`Granite-Docling-2B`, `Unlimited-SVG`)** |
| `32 GB UMA` | `22.5 GiB` | Dense Small (`8B`) | `macaq_hadamard` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`32 GB`) |
| `32 GB UMA` | `22.5 GiB` | Dense Mid (`27B`) | `pv_tuning` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `14.21 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`32 GB`) |
| `32 GB UMA` | `22.5 GiB` | Sparse MoE (`35B`) | `mxfp4` (`mxfp4`, `4.25`) | `mxfp4` (`4.25`) | `17.32 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`32 GB`) |
| `32 GB UMA` | `22.5 GiB` | VLM (`8B`) | `pv_tuning` (`macaq:affine:4:64`, `4.52`) | `mxfp4` (`4.25`) | `4.21 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`32 GB`) |
| `64 GB UMA` | `50.0 GiB` | Dense Small (`8B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `14.90 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`64 GB`) |
| `64 GB UMA` | `50.0 GiB` | Dense Mid (`27B`) | `affine_rtn` (`affine:8:64`, `8.50`) | `mxfp4` (`4.25`) | `26.72 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`64 GB`) |
| `64 GB UMA` | `50.0 GiB` | Sparse MoE (`35B`) | `affine_rtn` (`affine:8:64`, `8.50`) | `mxfp4` (`4.25`) | `34.63 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`64 GB`) |
| `64 GB UMA` | `50.0 GiB` | VLM (`8B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `14.90 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`64 GB`) |
| `128+ GB UMA` | `104.0 GiB` | Dense Small (`8B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `14.90 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`128+ GB`) |
| `128+ GB UMA` | `104.0 GiB` | Dense Mid (`27B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `50.29 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`128+ GB`) |
| `128+ GB UMA` | `104.0 GiB` | Sparse MoE (`35B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `65.19 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`128+ GB`) |
| `128+ GB UMA` | `104.0 GiB` | VLM (`8B`) | `bf16` (`dense:bf16`, `16.00`) | `mxfp4` (`4.25`) | `14.90 GiB` | Resident (`Yes`) | Pending Hardware Sweep (`128+ GB`) |

---

## 4. `/blog/` Chart Payload Schema (`goodmai/basalt-site`)

`QuantizationParetoDecisionMatrix.renderBlogChartJSON(samples:hardwareLabel:objective:)` and `scripts/quant_pareto_runner.swift` emit `pareto-site-chart.json` conforming strictly to `ParetoSiteChartPayload`:

```json
{
  "schema_version": 1,
  "study_id": "apple-silicon-quantization-pareto-2026",
  "hardware": "Apple M4 Pro (24 GiB UMA)",
  "zero_swap_required": true,
  "archetypes": [
    {
      "archetype": "dense",
      "display_name": "Dense",
      "total_samples": 0,
      "admissible_samples": 0,
      "frontier": [],
      "samples": []
    }
  ]
}
```

Key invariants enforced by `QuantizationParetoAnalyzer` and `quant_pareto_runner.swift`:
1. `zero_swap_required` is always `true`; samples with `vm_compressions > 0 || vm_swapouts > 0` remain counted in `total_samples` but are excluded from `admissible_samples`, `samples`, and `frontier`.
2. Non-finite metrics (`NaN`, `Inf`) and out-of-range fields are rejected fail-closed before frontier dominance comparison.
3. Frontier ordering is deterministic across input permutations by `(archetype, effective_bpw, wikitext_ppl, logit_kl_divergence, -decode_tok_per_sec, model_id, method, timestamp_iso8601)`.

---

## 5. Hugging Face Dataset Mapping (`goodmai/apple-silicon-quantization-pareto-2026`)

| Dataset File | Producer | Purpose |
|---|---|---|
| `samples.jsonl` | `QuantizationParetoAnalyzer.renderJSONL` / `quant_pareto_runner.swift` | Canonical all-sample JSONL records (20 snake_case fields per row) |
| `pareto-frontier.jsonl` | `QuantizationParetoAnalyzer.paretoFrontier` / `quant_pareto_runner.swift` | Non-dominated zero-swap frontier points per archetype |
| `pareto-table.csv` | `QuantizationParetoAnalyzer.renderCSV` / `quant_pareto_runner.swift` | Flat CSV table with explicit `passes_zero_swap` column |
| `pareto-site-chart.json` | `QuantizationParetoDecisionMatrix.renderBlogChartJSON` | `goodmai/basalt-site` `/blog/` interactive chart payload |
| `decision-matrix.md` | `QuantizationParetoDecisionMatrix.renderMarkdownMatrix` | `16..128+ GB` UMA practitioner recommendation table |
| `README.md` | `QuantizationParetoAnalyzer.renderHFDatasetCard` | Apache-2.0 Hugging Face dataset card & frontier scorecard |

### Reproducing Locally

```bash
swift scripts/quant_pareto_runner.swift --self-test
swift scripts/quant_pareto_runner.swift --synthetic-sweep --output /tmp/pareto-preview
swift scripts/quant_pareto_runner.swift --from-logs /path/to/samples.jsonl --output /tmp/pareto-published
```
