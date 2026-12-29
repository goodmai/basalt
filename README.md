<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — your Mac is the AI lab now.

> Serve, train, quantize, compose and dissect open LLMs, VLMs, image/video/music DiTs, segmentation, neural TTS, ASR and OCR models on Apple Silicon. One Swift 6.4 binary speaks the **OpenAI API, the Anthropic API and MCP**, with a native macOS 27 Liquid Glass app on top. No Python at runtime. No cloud unless you ask for it.

**English** · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **Monograph 1:** [Evolution of neural network architectures, 1958–2027](docs/monograph/evo.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · checklist [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monograph 2:** [Chronological evolution of neural network fine-tuning methods, 2018–2027](docs/monograph/finetune.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · checklist [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monograph 3:** [Interpretability via feature interactions and additive models, 2006–2027](docs/monograph/additive.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · checklist [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monograph 4:** [Modular MoE architecture, expert merging, grafting & lifecycle control (2024–2027)](docs/monograph/moe-experts.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · epic [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monograph 5:** [Weight-space surgery, abliteration, unlearning & 4-bit knowledge resurrection (2024–2027)](docs/monograph/weight-surgery.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · checklist [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monograph 6:** [December 2026 Frontier Digest — sub-cubic prefill, sparse attention, sealed KV & safe MoE routing](docs/monograph/frontier-dec2026.en.md) by Aleksei Boklag, in 12 languages ([all](docs/monograph/README.md)) · checklist [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monograph 7:** [3D visualization and projections of weight spaces and MoE architectures (2000–2027)](docs/monograph/weight-viz-3d.en.md) by Aleksei Boklag, in EN & RU ([all](docs/monograph/README.md)) · checklist [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monograph 8:** [Global AI Frontier Review — 19 clusters across 11 languages (Dec 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) by Aleksei Boklag, RU source ([all](docs/monograph/README.md)) · checklist [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monograph 9:** [AI in 3D/4D worlds, game engines & spatiotemporal generation (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) by Aleksei Boklag, RU source ([all](docs/monograph/README.md)) · checklist [#1813](https://github.com/goodmai/basalt/issues/1813) · taxonomy [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monograph 10:** [Recursive self-improvement, activation steering, abliteration & reasoning-agent quantization (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) by Aleksei Boklag, RU source ([all](docs/monograph/README.md)) · checklist [#1829](https://github.com/goodmai/basalt/issues/1829) · taxonomy [#1312](https://github.com/goodmai/basalt/issues/1312)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Open models basalt runs: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Runs open-weight models on Apple Silicon. Logit-verified families below; verified packs live in <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (see <a href="docs/models.md#verified-models">docs/models.md</a>). Anthropic's models are closed-weight and not in the hive; the Anthropic <i>API</i> is supported so Claude Code talks directly to local models.</sub></p>

**Five things in one repo:** a local inference server speaking OpenAI/Anthropic/MCP, universal any-to-any quantization & LoRA/PV-MACaQ training, declarative multi-model `basalt compose`, a live **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) microscope, and a native macOS 27 Liquid Glass app.

### Find the right documentation

[Agent index](llms.txt) · [Web reference](https://bas-alt.vercel.app/llms-full.txt) · [Local MCP configuration](https://bas-alt.vercel.app/.well-known/mcp.json)

| I want to | Start here |
| --- | --- |
| Run a local model on Apple Silicon | [Install](docs/install.md) and [choose a checkpoint](docs/models.md) from [Hugging Face](https://huggingface.co/goodmai) or [ModelScope](https://www.modelscope.ai/models/goodmai/Basalt) |
| Connect an application or coding agent | [REST API](docs/rest-api.md) for OpenAI and Anthropic clients, [integrations](docs/integrations.md) for MCP over standard input and output |
| Run more than one model | [Compose configuration](docs/compose.md) and [CLI commands](docs/commands.md) |
| Detect harmful, deceptive, or anomalous models | [Offline aggregate audits](docs/compose.md#offline-aggregate-audits) (`basalt bench report --audit`, 86 methods) and [anomaly audit guide](docs/ANOMALY_AUDIT.md) |

Use the [v0.24.0 documentation](https://github.com/goodmai/basalt/tree/v0.24.0/docs) for the published binaries. These pages follow `main` and also cover later additions such as [Sculta](docs/examples/sculta/README.md).

### What's new in v0.24.0 ([changelog](CHANGELOG.md))

- **Wave 21 Workspace & Safety Stack ([#1695](https://github.com/goodmai/basalt/pull/1695)) + Zero Crash Traps.** Shipped 10-language Global Corpus & EU AI Act provenance gate (`#1690`, closed), offline Pro Audit Center (`#1676`, closed), Pro Observability/Distillation/Labs/Postiz/Vikado contracts (`35` Astra review rounds), `0` crash traps (`17 → 0`), `0` concurrency hatches across `3,128` files (`747,763` LOC), `9,336` Swift Testing cases in `1,871` suites (`43.8%` test/source), and `1,462/1,462` EN/RU parity.
- **FWEM (`#1629`), Sculta (`#1621`), Corpus Specialization (`#1658`), Nemotron Compose v3 (`#1693`, `#1694`) & Sharded Test Runner (`#1696`).** Landed clean-room Fast Weight External Memory (`#1635`), Sculta studio/Metal weights (`#1623`), 2D/3D H-Net & ClusteredHead Metal GEMV (`#1622`), `--specialize` with Auditor gate (`#1680`), Nemotron Decision 8B + Cascade-3/DFlash2 PV-MACaQ + live Compose Blocks editing, `DJ-30` defect journal, and multi-process MLX/CPU test runner (`scripts/fast_test_runner.swift`).
- **Verified Release Gate C (`86086d9c`, M4 Pro 24 GB).** `gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX` (`28.45 tok/s`, TTFT `0.228s`, `6,648 MB`, `4/4` X-Ray MCP), `NVIDIA-Nemotron-3-Nano-4B-4bit` (`88.65 tok/s`, TTFT `0.066s`, `25/25` Mamba layers healthy, `4/4` X-Ray MCP), and `Qwen3-0.6B-FP8` (`162.49 tok/s`, TTFT `0.023s`, `4/4` X-Ray MCP) — `100%` native Metal kernels, `0` fallbacks.

### What's new in v0.23.0 ([changelog](CHANGELOG.md))

- **Complete `86/86` Offline Audit Suite (`--audit`), Multi-Game Solvers (`#1365`) & 6-Axis Math Apparatus (`#1310`).** Finished all 18 waves (`86/86` methods) of offline safety, alignment, safeguard, interpretability, readout, and deception audits (`64/64 PASS` on Release CLI `--audit` fixtures, `AuditAll86MethodsContractTests`, `docs/compose.md`), shipped `Fairy-Stockfish`, `CrazyAra`, `Polygames`, and `Ludii`/`PlayStrategy` multi-game cores plus `AlphaEvolve` bilinear matmul/schedule mutator and `LeanKernelProofCertificate` math cores (`#1620`), and added four workspace modes across `BasaltMac` and offline `/admin` (`#1604`).
- **2027 Frontier Models, PHOTON 7-Wave Stack, Uzu/DFlash Parity (`+176%`) & `mlx-swift 0.33.1`.** Landed `MatFormer`/`Matryoshka`, `Cartesia H-Net`, `LLaDA 2.0 MoE`, `GatedDeltaNet`, `Titans-MAC`, Meta Muse Glimmer 1.5 30B (`#1489`), Monograph 1 Waves 14–15 (`#1610`, `#1611`), 7-wave PHOTON orchestration (`#1593`), DFlash2 beating Uzu on `LFM2.5-1.2B`/`Qwen3.5-4B` (`#1491`), and upstream HF FP8 `weight_scale_inv` loading (`#1600`).
- **Verified Live Release Regression (Gate C + 10/10 Agent Tool-Use + Model X-Ray Glassbox MCP).** On M4 Pro 24 GB (`4,064` Swift files, `8,208` `@Test` cases, `0` concurrency hatches): `gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX` (`34.23 tok/s` SLO, `8.93 GB`, `8/10` tool-use OFF/ON, `4/4` X-Ray MCP), `NVIDIA-Nemotron-3-Nano-4B-4bit` (`69.50 tok/s` SLO, `21/21` Mamba layers healthy, **`10/10`** tool-use OFF / `9/10` ON, `4/4` X-Ray MCP), and `Qwen3-0.6B-FP8` (`114.24 tok/s`, `9/10` tool-use OFF/ON, `4/4` X-Ray MCP) — `100%` native Metal kernels, `0` fallbacks.

### What's new in v0.22.0 ([changelog](CHANGELOG.md))

- **Strata-Metal Parity (`79.18 tok/s` vs `78.7 tok/s`) & 6-Model Release Speedups.** On Apple M4 Pro 24 GB (`Qwen4-35B-A3B-PV-MACaQ-3bit`, `--expert-streaming --expert-cache-gb 9 --dflash-pack dflash2-q4_0-sel4.pack`), grouped Q3 verify MoE Metal kernels, split-MoE `lio_listio` overlap, native BF16 DFlash2 (`draft 18.7 → 5.5 ms`, `commit 4.8 → 0.6 ms`), and auto-installed `SmallMQuantizedLinear` lifted decode **`+60.8%`** (`49.25 → 79.18 tok/s`: `80.25` LRU / `82.36` math / `74.94` code edit, `11.51 GiB` peak GPU, `0` swap), **beating Strata-Metal Stock T=1 (`78.7 tok/s`)** with zero regressions across all 6 tested models (`Qwen4` no-draft `31.96`, `Gemma-4-12B MACaQ` `31.34`, `Nemotron-4B` `96.95`, `Ling-3.0-tiny` `166.44`, `GigaChat3.1-10B` `133.25 tok/s`).
- **Strata-Metal `F01–F100`, Uzu Kernels/Formats, Raon-1 Prefill & Self-Update ([#1458](https://github.com/goodmai/basalt/pull/1458), [#1460](https://github.com/goodmai/basalt/pull/1460), [#1468](https://github.com/goodmai/basalt/pull/1468), [#1482](https://github.com/goodmai/basalt/pull/1482), [#1484](https://github.com/goodmai/basalt/pull/1484)–[#1486](https://github.com/goodmai/basalt/pull/1486)).** Strata-Metal Waves 1–10 + Compose 2.2 Strata profiles, 25+ Uzu Metal kernels & `D4S4`/`QtipGaussian` formats, automatic CLI/app background self-update, Raon-1 Flash MLA/RDA prefill (`508–541 tok/s`), joint PCA-3D weight trajectories, and DFlash wraparound rollback + streamed slot hardening.

### What's new in v0.21.0 ([changelog](CHANGELOG.md))

- **LookAtMyQuant Waves 1–4 & Solo M4 Pro Head-to-Head Parity ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** KL knapsack compiler, Softmax-Fisher bucketed embeddings, accuracy-first thinking calibration, Sylvester×Paley RHT & SRAM trellis Metal kernels, `k2v1`/`k2v1_disk` KV spill, nested multi-rate weights/KV, Float64 LDLQ, dynamic GDN beam-tree verification, and native `OpGraph`/`Turbo4` loaders (**`83.30 tok/s`** plain REST on `Turbo4-3.6GB`, **`96.6%`** of donor plain speed; **`124.09 tok/s`** on `gemma-4-e2b-it-4bit` beating `donor-omlx` `121.44 tok/s`).
- **3D Weight Observatory, Step-JEPA & PHOTON Decode Hypotheses ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Interactive `BasaltMac` 3D Weight-Space & MoE Routing Observatory (Loss Landscape, TDA Mapper, RMT Spectrum, M-PHATE Trajectory, Outlier Compare, MoE & Spatial) + 4 `xray_*` MCP tools (`90` total / `55` experiment MCP tools), single-backbone Step-JEPA latent reasoning, and `H1`/`H2` PHOTON speedups (`141.75 tok/s` SLO on PHOTON-16x MACaQ 4-bit).
- **Magnitude Hardening, Main Audit & GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** GigaChat4-37B-A4B DFlash2 `70.2%` acceptance (`26.33 tok/s` SLO, `35.76 tok/s` peak, `-59.3%` SSD reads), SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), bounded tool-call DFA & PGID isolation, container/symlink containment (`DJ-16`), Mutex pipe I/O (`DJ-9`), and ReDoS guards (`DJ-21`).

### What's new in v0.20.0 ([changelog](CHANGELOG.md))

- **Gemma-4 PHOTON-16x Native Runtime, Vectorized `2.8K tok/s` Prefill & MACaQ 4-bit/3-bit Packs ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Native heterogeneous Gemma-4 `PHOTONForCausalLM` decoding (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), macro-chunked vectorized encoder prefill (`2,704–2,807 tok/s`), 3D `Conv1d` quantization guard, bounded-RAM buffered `MACaQRefiner` Hessians, and real-weight M4 Pro MACaQ **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) & **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`) packs.
- **7 Native In-Process Chess Evaluators, GM v2 `512×8` Draughts NNUE & Live PlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Native Swift SIMD + MLX GPU Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover & Searchless chess evaluators, TS-21 INT16 HalfKAv2 + LazySMP, UCI/SPRT REST endpoints, GM v2 `512×8` Draughts NNUE with incremental bitboard-XOR accumulator, `--draughts-time-ms`, and live PlayStrategy.org multi-capture/clock bridge.
- **Waves G–I Frontier: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & HF Quant/CAS Blobs ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo-PHOTON & Looped-PHOTON (`stable_stop`, PV-MACaQ), Qwen4-35B-A3B 1x frozen Engram PLE, `ClusteredOutputHead` CLI, `NVFP4`, external Metal kernel consumer + `KernelIR`, UMA Pareto decision matrix, HY-MT3 chrF++ readiness, Math Frontier (`AletheiaLoopCore`/`LatticeVQ`), HF AWQ/GPTQ/FP8/AutoRound/`compressed-tensors` dense export routing, and HF Hub shared CAS blob resolution.

### What's new in v0.19.0 ([changelog](CHANGELOG.md))

- **Zero-Copy `pread` MoE Offload, Hot Metal Kernels, `Affine4/8` TensorOps KV & `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Two-tier GPU+RAM `pread64` MoE slab offload with S3-FIFO/LFU/LRU eviction & anti-eviction shield, strict `index.json` + 64-bit offsets, `native_kernel_status` self-audit, `FusedGPUSampler`, `verify_gemm`, `oq_a8` INT8 prefill, `metalfe` NAX parity canary, Cold-L2 rotating-buffer microbenchmarks, `Affine4/8` TensorOps KV, `BoundarySnapshotStore`, `VisionFeatureCache`, `RotatingKVCache` multi-token SWA fix, `DFlash2` (`Qwen4-35B-A3B`) shared-IO & `LoopCD`.
- **Production Serving Hardening, Multi-Registry Hub, Offline Web Admin & `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (1-click Claude Code/Codex/OpenCode/Copilot integration + live TCP/HTTP readiness), TLS/mTLS, `ForwardFairnessScheduler`, zero-zombie SSE cancellation, `IOGPUMemoryGuard`, deny-by-default auth + SSRF/DFA/param DoS caps, `ModelScopeHubClient` + custom mirrors + resumable SHA-256 queue + zero-copy Ollama/LM Studio discovery, 100% offline `/admin` + `/admin/chat` dashboard (Gridstack, `iogpu.wired_limit_mb`, 365-day Usage Heatmap, Benchmark Runner), and `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Anti-Jitter Menubar, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, `556/556` EN/RU L10n).
- **Universal Control Tokens, LTX-2.5 Visual Parity, CSA+HCA/PhaseKV, Real-Weight Speech/Omni & Linear-SSM, SwiGLU Implant & Modular Expert Lifecycle ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Day-0 tokenizer auto-discovery, LTX-2.5 7-bug visual/3D-VAE parity fix, ICLR 2027 BF16 FlashAttn backward & per-channel FP8/MXFP8 `#546`, F5-TTS/CosyVoice3/Moshi/Omni, RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2 real-weight parity, SwiGLU conditional neuron implantation, **6 research monographs in 12 languages (including Portuguese & Korean)**, and **12-locale READMEs**.
- **Monographs 4–6 Engine, STEEL Sparse MLA Cluster/ANE, PlayStrategy.org Bot API, External MACaQ Loaders & SHA-Pinned 3-Volume KDP Book ([#1324](https://github.com/goodmai/basalt/issues/1324)–[#1329](https://github.com/goodmai/basalt/issues/1329), [#1332](https://github.com/goodmai/basalt/issues/1332), [#1338](https://github.com/goodmai/basalt/issues/1338), [#1340](https://github.com/goodmai/basalt/issues/1340), [#1346](https://github.com/goodmai/basalt/issues/1346), [#1347](https://github.com/goodmai/basalt/issues/1347), [#1349](https://github.com/goodmai/basalt/pull/1349)).** `THESEUS`/`HARC`/`PRIME`/`TIES`/`DARE`/`DELLA` expert merging & `8→10` zero-forgetting grafting, `SteerMoE`/`GRIP`/`MoTE` reversible soft-disable, `REAP`/`OptEP+EWU`/`AlphaEdit`/`LEACE`/`MPOA` hard excision + 4-bit resurrection gate, `Wanda 2:4` & `SVD-LLM`, all `22/22` Dec 2026 Frontier methods (`DropKS`, `MiniMesh SSR`, `CHALICE`, `PSA`, `SealKV`, `CAR-KV`), STEEL Sparse MLA + shard-before-load cluster + opt-in `!hasNAX` ANE, `SECURITY.md` + `slice_model.py` + `DJ-23`, PlayStrategy.org Draughts/Backgammon Bot API (`basalt solver playstrategy --uci-stdio`), native `hermitdave/macaq-mlx` & `huawei-csl/MACaQ` loaders, **`Qwen3-4B-PHOTON`** (`13.37 PPL` / `7.63` chat), **`TS-21` NNUE** & **`TS-22` Narde** HF releases, and 3-volume KDP book *Evolution of AI* pinned to commit `35d7015545b5`.
- **TS Solver v3 Multi-Game Expansion (`1919` Rated Lichess Blitz, 10-Board Chess/Draughts/Narde & `TS-23` Replay Auto-Train, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** `TS-20` `rsLoRA` DoRA zero-overhead merging (`100%` wins up to 1754 Elo, 10-board simultaneous play), Short & Long Narde (`BackgammonNardeEnv` + 21-roll Expectiminimax + 10 boards), and autonomous Lichess replay DAgger relabeling + 3-tier `SPRTShadowGate`.

| Model | Architecture | Golden |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 experts, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### One-click launch (`Run with Basalt` · 95+ verified packs on [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Every model card carries a **Run with Basalt** button ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) opening `Basalt.app` via `basalt://run?model=...` or printing the exact CLI command:

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.22** · 35B MoE (`A3B`) 3-bit PV-MACaQ (**`79.18 tok/s`** with DFlash2 in `11.51 GiB`, `31.96` no-draft streaming, `0` swap), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 GB`, vision + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Single-cell biology `CellGemma-E4B` 4-bit PV-MACaQ with gene-vocab guard | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT daily driver for chat, vision and audio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense 3.2 bpw PV-MACaQ for 24 GB Macs (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`, `64–75` tok/s with switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in `37.7 GB` streamed from SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary (`7.4 GB`, `27.1` tok/s with `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Recommended 24 GB Compose stack (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>More verified models (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verified (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense 4-bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (`10.0 GB`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO native i-quant (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, golden-verified (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B hybrid conv/attention (`156–170` tok/s, `1.16 GB` GPU peak) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B vision-language (`138–157` tok/s, `1.72 GB` GPU peak, verified OCR) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 44.1 kHz neural TTS across 43 languages (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | Vision-encoder OCR with official 768 tiling (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B local System One decider (`98.9%` acc, `−77%` LLM tokens) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inference, Multimodal & Streaming

- **Drop-in APIs for your tools.** Point Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDKs, Continue, Cline, aider, Claude Desktop, and Cursor (via MCP with `--mcp-enable`/`--mcp-disable`) straight at your Mac.
- **Fast on 24 GB Apple Silicon.** On M4 Pro 24 GB: `Qwen4-35B-A3B-PV-MACaQ-3bit` hits **`79.18` tok/s** with DFlash2 (`11.51 GiB` streaming, `0` swap; `31.96` no-draft), `Ling-3.0-tiny-4bit` `166.44` tok/s (`4.34 GiB`), `GigaChat3.1-10B-A1.8B` `133.25` tok/s (`6.55 GiB`), `Nemotron-3-Nano-4B` `96.95` tok/s (`2.45 GiB`), `Flint-40B-A2.5B` `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Gemma-4-12B-PV-MACaQ-4bit` `31.34` tok/s (`7.42 GiB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`), and `Ternary Bonsai 2 27B` `27.1` tok/s with `--mtp` (`7.4 GB`).
- **Models larger than RAM, zero swap.** `--expert-streaming` streams MoE experts from NVMe via coalesced AIO (`Qwen3.6-35B-A3B-8bit` 37.7 GB at `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` in `11.51 GiB` at **`79.18` tok/s** with DFlash2 / `31.96` tok/s plain), paired with prefix-tree `PromptCache`, 2–8-bit KV quantization (`kvarn`, `qjl`, `turbo4`, `polar4`), and prompt-lookup speculative decoding (`1.8–3.6×` on code edits).
- **Verified real-weight multimodal stack.** Image/video/audio/vision backends verified on real weights: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, and `DeepSeek-OCR-2`.

Details: [REST API](docs/rest-api.md) · [integrations](docs/integrations.md) · [commands and flags](docs/commands.md) · [models](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Training & Quantization

- **Universal any-to-any converter (`basalt models convert`).** Convert across `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (dense, MoE, and 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw), and `GSQ-RCO` — wired identically across CLI, REST `/v1/models/convert*`, and macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ.** Alternates continuous scale/bias updates with discrete Hessian flip-refinement over Walsh–Hadamard blocks (now accelerated by a fused Metal flip kernel): on `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` cuts RAM `33%` and speeds up decode `+52%` with exact `4/5` Ladder parity.
- **LoRA / PHM / OFT, `PHOTON` upcycling & quality-gated serving.** Run `basalt models train`, `distill`, `cluster`, and time-sliced MCP `train_experts` with automatic bit-for-bit rollback if held-out KL or perplexity regresses.

Details: [training commands](docs/commands.md) · [self-training & quality gate](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) & Governance

- **Declarative multi-model systems.** Combine local and cloud models, RAM deduplication, `resident` / `on-demand` / `sequential` modes, `LANTERN` semantic cache, `HITL` approval gate (`/v1/mcp/approvals`), and `SymbolicKnowledgeGraph` in one YAML file.
- **117 built-in profiles (`16–256 GB` Macs).** Size before download (`basalt compose plan`), launch in one command (`basalt compose up 24gb-voice-zonos`), hot-reload diffs, and benchmark declaratively (`compose bench`).

Details: [compose reference](docs/compose.md) · [pipelines](docs/pipelines.md) · [cloud decisions](docs/cloud-decisions.md)

## Research: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Live introspection & Monograph 3 (`28 / 28`).** Inspect running models via `basalt xray` (`glassbox`), `POST /v1/xray/*`, and MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, Belnap `SIXTEEN_3` epistemic states, Marchenko–Pastur spectra, OpenMetrics).
- **Reversible surgery (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, and `introspect` — every change is an undoable in-memory overlay with TTL and audit journal; weights on disk are never touched.
- **Executable benchmarks.** Official 5-rung coding ladder (including Earth-to-Moon lunar mission), ARC-AGI pass@2, and `TS Solver v3` (**95.0%** 7-bucket mastery).

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-loss-landscape-3d.gif" alt="Live BasaltMac 3D Loss Landscape on Qwen4-35B-A3B"><br><sub><b>3D Loss Landscape</b> (<code>Qwen4-35B-A3B</code>, <code>47.5 ms</code>)</sub></td>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-trajectory-pca3d.gif" alt="Live BasaltMac PCA-3D Weight Trajectory on Qwen4-35B-A3B"><br><sub><b>3D Trajectory (<code>PCA-3D</code>)</b> (<code>T=0.85, C=0.88</code>)</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-smoothquant-alpha-sweep.gif" alt="Live BasaltMac SmoothQuant / MACaQ alpha sweep on Qwen4-35B-A3B"><br><sub><b>SmoothQuant / MACaQ α-Sweep</b> (<code>10.54×</code> peak reduction)</sub></td>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-moe-routing-domains.gif" alt="Live BasaltMac 6-Domain MoE Routing on Qwen4-35B-A3B"><br><sub><b>Live 6-Domain MoE Routing</b> (<code>256</code> experts, <code>97.98%</code> SIEVE+PSR)</sub></td>
  </tr>
</table>

Details: [Model X-Ray (Glass-Box) & research tools](docs/research-tools.md) · [research foundations (95+ papers)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md)

## Basalt for Mac

Native macOS 27 Liquid Glass SwiftUI app (EN/RU) on a supervised engine: 257 ms warm window, 0 idle wakeups, `ConvertModelSheet`, Hugging Face Xet browser, Compose Profiles (`⌥⌘C`), local voice, `⌥Space` quick ask, and `basalt://run?model=...` 1-click links.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose profile active on the engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat with the inspector open" width="49%"></picture></p>

Details: [Basalt for Mac](docs/mac-app.md)

---

## Quick start

Requirements: macOS 27+, Apple Silicon M1–M4, 2–38 GB disk depending on the model (source builds need Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; see [docs/install.md](docs/install.md)).

**Prebuilt Apple Silicon binary (no Xcode needed):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew & Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # picks a model that fits your Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# in another terminal: Claude Code backed by your local GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE streaming, Compose & Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Community verification for `> 81B` models

The maintainer test bench is a 24 GB Apple Silicon Mac, so architectures exceeding **81B total parameters** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) ship with unit/tiny-fixture parity (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) and depend on **community real-weight runs** on 64–512 GB Macs (or large-NVMe `--expert-streaming` rigs). Open a [Community Model Verification issue](.github/ISSUE_TEMPLATE/community-model-verification.yml) or attach the checklist below (full guide in [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Community Verification Checklist & Metrics Template (&gt; 81B Models)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Real weights loaded (zero stub) · [ ] `basalt explain` UMA ≤ 0.85 working set · [ ] Zero OOM/Metal errors · [ ] `nonfinite_markers = 0` · [ ] Coherent multi-turn + prefix-cache reuse
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Documentation

> Localized docs under `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Topic | Doc |
|---|---|
| Install, requirements, build from source, `./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI commands, `serve` flags, `basalt xray` (`glassbox`), prompt cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, Converter, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDKs, MCP for Claude Desktop & Cursor | [docs/integrations.md](docs/integrations.md) |
| Verified models, `goodmai` Hub stack & downloading | [docs/models.md](docs/models.md) |
| Benchmarks, coding ladder, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose reference, pipelines & cloud decisions | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt for Mac & `basalt://` deep links | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetry, experiments, self-training, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Research foundations (95+ papers) & architecture | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Cloud guides (OpenRouter, cost, model comparison) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Working with AI agents, roadmap, privacy | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Contributing & changelog | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## License

[MIT](LICENSE) © 2026 goodmai

Model weights are **not** covered by this license — each model on HuggingFace carries its own terms.
