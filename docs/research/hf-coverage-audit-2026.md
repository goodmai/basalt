# Hugging Face Model & Quantization Coverage Audit (2026) — Issue #670

> **Audit Snapshot:** `origin/main` (`244072d`) · **Date:** 2026-12-13  
> **Baseline Reference:** `#670` static scan of 29,611 `mlx` Hub repos on `2026-11-22`.  
> **Scope:** Strictly directly observed codebase facts in [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift), [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift), [`Package.swift`](../../Package.swift), [`Sources/BasaltInference/Quantization/`](../../Sources/BasaltInference/Quantization/), [`GGUFImporter.swift`](../../Sources/BasaltInference/GGUFImporter.swift), [`GGUFNativeLoader.swift`](../../Sources/BasaltInference/GGUFNativeLoader.swift), [`GGUFFile.swift`](../../Sources/BasaltCore/GGUF/GGUFFile.swift), [`ExternalMACaQLoader.swift`](../../Sources/BasaltInference/MACaQ/ExternalMACaQLoader.swift), [`docs/models.md`](../models.md), and `Tests/BasaltTests/`.

---

## 1. Current Catalog & Dependency Coverage (`244072d`)

| Surface | `2026-11-22` Baseline (`#670`) | Wave 19 (`docs/models.md`) | `origin/main` (`244072d`) | Source of Truth |
|---|---:|---:|---:|---|
| `mlx-swift` pin | `0.33.x` (`7ede4fd`) | `0.33.0` | `>= 0.33.0` | [`Package.swift`](../../Package.swift) |
| `goodmai/mlx-swift-lm` pin | `aeaa1ec` | — | `9beed38ca9d5f34bff3e5714045c960c405888d9` | [`Package.swift`](../../Package.swift) |
| Fork `LLMModelFactory` / `VLMModelFactory` / `MLXEmbedders` keys | `62` / `20` / `7` | — | **`65`** / **`26`** / **`10`** | `.build/checkouts/mlx-swift-lm` |
| Supported HF modalities (`HFSupportedModalities`) | LLM / VLM / Embed | `8` | **`8`** | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |
| `HFReadinessClassifier.knownGoTypes` | — | `210` (Wave 20: `219`) | **`247`** | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |
| `HFReadinessClassifier.experimentalFlagByModelType` | — | `30` | **`39`** (`15` video, `15` image, `4` TTS, `2` dLLM, `2` music, `1` duplex) | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |
| Total distinct catalog `model_type` entries (union, 0 overlap) | — | `240` | **`286`** | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |
| `HFSupportedModalities.modelTypeModalityMap` | — | — | **`124`** | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |
| `HFReadinessClassifier.brokenCheckpoints` | — | `2` | **`2`** (`gemma-4-26b-a4b-it-4bit`, `qwen3.6-27b-4bit`) | [`HFCoverageSnapshotCore.swift`](../../Sources/BasaltCore/HFCoverageSnapshotCore.swift) |

> **Doc drift noted:** [`docs/models.md`](../models.md) lines 7 and 32 still mention `240 catalog model_type entries (210 GO + 30 experimental-flag types)`, whereas `HFCoverageSnapshotCore.swift` on `origin/main` now registers **286** (`247` GO + `39` experimental).

---

## 2. Quantization Gaps 1–10 Status Matrix

| # | Gap in `#670` | Status on `244072d` | Verified Implementation & Tests | Remaining Work |
|---|---|---|---|---|
| **1** | **Config-parsing traps** (`quantization_config`, omitted `group_size`, non-layer metadata keys, ignored-key surface) | **CLOSED** (`#677`) | [`QuantizationConfigTrapsTests.swift`](../../Tests/BasaltTests/QuantizationConfigTrapsTests.swift), `BaseConfiguration` in `mlx-swift-lm`, `ModelInspector.QuantizationConfig` | None |
| **2** | **`nvfp4` + `global_scale` on MoE `QuantizedSwitchLinear`** | **CLOSED** (`#677`) | [`NVFP4GlobalScaleSwitchTests.swift`](../../Tests/BasaltTests/NVFP4GlobalScaleSwitchTests.swift), [`UniversalSourceReader+Formats.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader+Formats.swift), `StreamedSwitchLinear`, `WeightConverter` | None |
| **3** | **ModelOpt NVFP4 / FP8 / MXFP8 import** (`quant_method: "modelopt"`) | **CLOSED** (`#677`) | [`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [`ModelOptImporter+Run.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter+Run.swift), [`ModelOptImporter+FP8MXFP8.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter+FP8MXFP8.swift), [`ModelOptAutoImport.swift`](../../Sources/BasaltInference/Quantization/ModelOptAutoImport.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), [`ModelOptImporterTests.swift`](../../Tests/BasaltTests/ModelOptImporterTests.swift), [`ModelOptConverterWiringTests.swift`](../../Tests/BasaltTests/ModelOptConverterWiringTests.swift) | None |
| **4** | **Standalone HF FP8 (`quant_method: "fp8"`, non-ModelOpt block FP8)** | **PARTIAL** | `UniversalSourceReader+Formats.swift` handles `hf:mxfp8` / `weight_scale_inv` blockwise dequantization in `exportHFMXFP8Shards`; `DeepseekV3` sanitizes block FP8; `ModelOptImporter` handles ModelOpt `FP8` / `FP8_PER_CHANNEL_PER_TOKEN` / `MXFP8`. | Generic convert-only importer for arbitrary HF `quant_method: "fp8"` checkpoints across all families (`#546` any-to-any). |
| **5** | **int4 + zero-point family (`AWQ`, `GPTQ`, `compressed-tensors`, `AutoRound`)** | **OPEN** | No reader or converter in `Sources/` (`ModelOptAutoImportTests.swift` confirms `org/awq` is skipped). | Unified convert-only importer wired through `QuantizationTarget` / `UniversalSourceReader` / `UniversalModelConverter` (`#546`). |
| **6** | **GGUF generic layouts & remaining block types** | **PARTIAL** | Layouts implemented for `GGUFQwen35Layout`, `GGUFQwen3NextLayout`, `GGUFQwen4ExpLayout`, `GGUFFlintLayout`, `GGUFRicursiveLayout`, `GGUFMuseGlimmerLayout`; direct `Q4_0 -> affine:4:32` repack (`GGUFQ4Repacker.swift`); Metal kernels for `f32`, `f16`, `bf16`, `q4_0`, `q2_0`, `q8_0`, `q2K..q6K`, `iq1S`, `iq1M`, `iq2XXS/XS/S`, `iq3XXS/S`, `iq4NL`, `iq4XS`. | Generic GGUF layouts (`llama`, `qwen2`, `qwen3`, `gemma4`, `qwen3vl`) and block kernels/dequant for `Q4_1`, `Q5_0`, `Q5_1`, `TQ1_0`, `TQ2_0`. |
| **7** | **Gemma QAT / broken community 4-bit** | **CLASSIFIED** | `mlx-community/gemma-4-26b-a4b-it-4bit` is explicitly flagged in `HFReadinessClassifier.brokenCheckpoints` with guidance to use `google/gemma-4-26B-A4B-it-qat-4bit`. | — |
| **8** | **`bitsandbytes` (`nf4` / `int8`)** | **OPEN (deferred)** | No HF `bitsandbytes` importer (only Basalt-native `nf4` checkpoints). | Deferred per `#670` priority. |
| **9** | **External formats (`TurboQuant`, `JANG`, external `MACaQ`)** | **PARTIAL** | Wave F (`#1347`) added [`ExternalMACaQManifestCore.swift`](../../Sources/BasaltCore/Quantization/ExternalMACaQManifestCore.swift) + [`ExternalMACaQLoader.swift`](../../Sources/BasaltInference/MACaQ/ExternalMACaQLoader.swift) + [`ExternalMACaQCompat1347Tests.swift`](../../Tests/BasaltTests/ExternalMACaQCompat1347Tests.swift) for `hermitdave/macaq-mlx` and `huawei-csl/MACaQ` diffusers. | `turboquant` / `jangtq2` remain unsupported (deferred per `#670`). |
| **10** | **Affine 7-bit** | **OPEN (deferred)** | `QuantizationTarget` supports bits `{2, 3, 4, 5, 6, 8}`. | Deferred per `#670` priority. |

---

## 3. Top Missing Architectures from `2026-11-22` Survey

| `model_type` | `2026-11-22` Repos / DL | Current Status on `244072d` | Evidence |
|---|---:|---|---|
| `qwen4_exp` (`#639`) | `308` / `721,032` | **SUPPORTED (`GO`)** | `Qwen4ExpModel`, `NGramRowStore`, `Q2_0`, `knownGoTypes`; `#639` closed. |
| `bailing_hybrid` (`#672`) | `64` / `435,918` | **SUPPORTED (`GO`)** | `BailingHybridModel`, per-channel KDA, absorbed MLA; `#672` closed. |
| `deepseek_v4`, `deepseek_v41` | `81+48` / `63k+84k` | **SUPPORTED (`GO`)** | `DeepseekV4Model`, `knownGoTypes`, `DeepseekV4ModelTests.swift` (tiny/unit parity). |
| `qwen3_5_mtp` | `80` / `23,592` | **REGISTERED IN FORK** | Registered in `mlx-swift-lm` (`Qwen35TextMTPRegistration.swift`, `Qwen35VLMMTPRegistration.swift`). |
| `lfm3_omni` | `24` / `21,958` | **SUPPORTED (`GO`)** | `knownGoTypes`, `ModelCapabilities.swift`, real-weight verified in `docs/models.md`. |
| `glm4v`, `kimi_k25`, `glm5_next`, `seed_oss`, `laguna`, `k2_horizon` | `22–93` each | **STILL MISSING** | Not present in `Sources/` or `.build/checkouts/mlx-swift-lm/`. |

---

## 4. Remaining Work Before Closing `#670`

1. **Quantization Gap #4:** Universal convert-only importer for generic HF `quant_method: "fp8"` checkpoints.
2. **Quantization Gap #5:** Unified `int4 + zero-point` (`awq`, `gptq`, `compressed-tensors`, `autoround`) convert-only importer with `#546` parity.
3. **Quantization Gap #6:** Generic GGUF layouts (`llama`, `qwen2`, `qwen3`, `gemma4`, `qwen3vl`) and fallback decoders/kernels for `Q4_1`, `Q5_0`, `Q5_1`, `TQ1_0`, `TQ2_0`.
4. **Refreshed Full-Hub Re-Scan:** Re-run `scripts/hf_model_coverage.swift` across the full `mlx` Hub tag to publish updated 2026-12 coverage percentages post-Wave-F.
