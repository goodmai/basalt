<p align="center"><img src="images/logo.svg" alt="basalt-Logo" width="128"></p>

# basalt — dein Mac ist jetzt das KI-Labor.

> Stelle offene LLMs, VLMs, Bild-/Video-/Musik-DiTs, Segmentierungs-, neuronale TTS-, ASR- und OCR-Modelle auf Apple Silicon bereit, trainiere, quantisiere, komponiere und durchleuchte sie. Eine einzige Swift-6.4-Binary spricht die **OpenAI API, die Anthropic API und MCP**, gekrönt von einer nativen macOS-27-Liquid-Glass-App. Kein Python zur Laufzeit. Keine Cloud, außer du verlangst danach.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · **Deutsch** · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Nicht verbunden mit [jesdga95/basalt](https://github.com/jesdga95/basalt).** Dieses Projekt — goodmai/basalt, Swift und MLX für Apple Silicon, in Entwicklung seit April 2026 — steht in keinem Zusammenhang mit der C++/CUDA-Inferenz-Engine für NVIDIA-GPUs, die im Oktober 2026 denselben Namen angenommen hat. Wir werden in einem späteren Release auf einen neuen Namen wechseln.

📖 **Monographie 1:** [Evolution neuronaler Netzwerkarchitekturen, 1958–2027](docs/monograph/evo.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Checkliste [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monographie 2:** [Chronologische Evolution der Fine-Tuning-Methoden neuronaler Netzwerke, 2018–2027](docs/monograph/finetune.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Checkliste [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monographie 3:** [Interpretierbarkeit durch Feature-Interaktionen und additive Modelle, 2006–2027](docs/monograph/additive.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Checkliste [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monographie 4:** [Modulare MoE-Architektur, Expert-Merging, Grafting & Lebenszyklussteuerung (2024–2027)](docs/monograph/moe-experts.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Epic [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monographie 5:** [Gewichtsraum-Chirurgie, Abliteration, Unlearning & 4-Bit-Wissenswiederherstellung (2024–2027)](docs/monograph/weight-surgery.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Checkliste [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monographie 6:** [Frontier Digest Dezember 2026 — subkubisches Prefill, Sparse Attention, versiegelter KV & sicheres MoE-Routing](docs/monograph/frontier-dec2026.de.md) von Aleksei Boklag, in 12 Sprachen ([alle](docs/monograph/README.md)) · Checkliste [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monographie 7:** [3D-Visualisierung und Projektionen von Gewichtsräumen und MoE-Architekturen (2000–2027)](docs/monograph/weight-viz-3d.en.md) von Aleksei Boklag, auf EN & RU ([alle](docs/monograph/README.md)) · Checkliste [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monographie 8:** [Globaler KI-Frontier-Überblick — 19 Cluster in 11 Sprachen (Dez. 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) von Aleksei Boklag, RU-Original ([alle](docs/monograph/README.md)) · Checkliste [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monographie 9:** [KI in 3D/4D-Welten, Game-Engines & raumzeitlicher Generierung (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) von Aleksei Boklag, RU-Original ([alle](docs/monograph/README.md)) · Checkliste [#1813](https://github.com/goodmai/basalt/issues/1813) · Taxonomie [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monographie 10:** [Rekursive Selbstverbesserung, Aktivierungs-Steering, Abliteration & Quantisierung von Reasoning-Agenten (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) von Aleksei Boklag, RU-Original ([alle](docs/monograph/README.md)) · Checkliste [#1829](https://github.com/goodmai/basalt/issues/1829) · Taxonomie [#1312](https://github.com/goodmai/basalt/issues/1312)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI-Release](https://img.shields.io/badge/ci-release-blue)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Sicherheitsaudit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![Lizenz: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Modelle auf HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM ladbar](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Plattform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Qualitätsmetriken](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency-Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Dateien ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash-Fallen](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Lieferkette](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Goldene Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Offene Modelle, die basalt ausführt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Führt Open-Weight-Modelle auf Apple Silicon aus. Logit-verifizierte Familien unten; verifizierte Pakete liegen auf <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (siehe <a href="docs/models.md#verified-models">docs/models.md</a>). Die Modelle von Anthropic sind Closed-Weight und nicht im Hive enthalten; die Anthropic-<i>API</i> wird unterstützt, sodass Claude Code direkt mit lokalen Modellen kommuniziert.</sub></p>

**Fünf Dinge in einem Repository:** ein lokaler Inferenzserver für OpenAI/Anthropic/MCP, universelle Any-to-Any-Quantisierung & LoRA/PV-MACaQ-Training, deklaratives Multi-Modell-`basalt compose`, ein Live-**Model X-Ray (Glass-Box)** (`xray` / `glassbox`)-Mikroskop sowie eine native macOS-27-Liquid-Glass-App.

### Neuigkeiten in v0.22.0 ([Änderungsprotokoll](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 erreichte im Mittel 79,18 Token/s bei drei Aufgaben. Bei derselben Codeänderung waren es 74,94 statt 31,68 Token/s ohne Entwurfsmodell.

### Neuigkeiten in v0.21.0 ([Änderungsprotokoll](CHANGELOG.md))

- **LookAtMyQuant (Waves 1–4) & Solo-M4-Pro-Parität ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** KL-Rucksack-Compiler, Softmax-Fisher-Embeddings, Thinking-Trace-Kalibrierung, Sylvester×Paley-RHT & SRAM-Trellis-Metal-Kernels, `k2v1`/`k2v1_disk` NVMe-KV-Spill, Float64-LDLQ, GDN-Baumverifikation sowie native `OpGraph`/`Turbo4`-Loader (**`83.30 tok/s`** Plain-REST auf `Turbo4-3.6GB` = **`96.6%`** Donor-Parität; **`124.09 tok/s`** auf `gemma-4-e2b-it-4bit` vor `donor-omlx` `121.44 tok/s`).
- **3D Weight Observatory, Step-JEPA & PHOTON-Decode-Hypothesen ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Interaktives `BasaltMac` 3D-Weight-Space- & MoE-Routing-Observatorium (6 Monograph-7-Verfahren) + 4 `xray_*` MCP-Tools (`90` gesamt / `55` experimentell), Single-Backbone Step-JEPA und `H1`/`H2` PHOTON-Hypothesen (`141.75 tok/s` SLO auf PHOTON-16x MACaQ 4-bit).
- **Magnitude-Hardening, `main`-Audit & GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** GigaChat4-37B-A4B DFlash2 `70.2%` Akzeptanz (`26.33 tok/s` SLO, `-59.3%` SSD-Reads), SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), begrenztes Tool-Call-DFA, Container-/Symlink-Schutz (`DJ-16`), Mutex-Pipe-I/O (`DJ-9`) und ReDoS-Guards (`DJ-21`).

### Neuigkeiten in v0.20.0 ([Änderungsprotokoll](CHANGELOG.md))

- **Natives Gemma-4 PHOTON-16x, vektorisierter `2.8K tok/s`-Prefill & MACaQ 4-/3-Bit-Pakete ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Natives heterogenes Gemma-4 `PHOTONForCausalLM` (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), vektorisierter Encoder-Prefill (`2,704–2,807 tok/s`), 3D-`Conv1d`-Quantisierungsschutz, gepufferte `MACaQRefiner`-Hessian-Matrizen sowie M4-Pro-Pakete in **4-Bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) und **3-Bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **7 native In-Process-Schach-Engines auf Swift SIMD + MLX GPU, GM v2 `512×8` Dame-NNUE & PlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Native Evaluatoren für Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover & Searchless, TS-21 INT16 HalfKAv2 + LazySMP, UCI/SPRT-REST-Endpunkte, GM v2 `512×8` Dame-NNUE mit inkrementellem Bitboard-XOR-Akkumulator, `--draughts-time-ms` und Live-PlayStrategy.org-Bridge.
- **Waves G–I Frontier: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & HF-CAS-Blobs ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4-35B-A3B Engram PLE, `ClusteredOutputHead`-CLI, `NVFP4`, externer Metal-Kernel-Consumer + `KernelIR`, UMA-Pareto-Matrix, HY-MT3-chrF++-Readiness, `MathFrontier`, HF AWQ/GPTQ/FP8/AutoRound-Routing & CAS-Blob-Auflösung.

### Neuigkeiten in v0.19.0 ([Änderungsprotokoll](CHANGELOG.md))

- **Zero-Copy-`pread`-MoE-Offload, heiße Metal-Kernel, `Affine4/8`-TensorOps-KV & `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Zweistufiger GPU+RAM-`pread64`-MoE-Slab-Offload mit S3-FIFO/LFU/LRU-Verdrängung & Anti-Eviction-Schutzschild, striktem `index.json` + 64-Bit-Offsets, `native_kernel_status`-Selbstprüfung, `FusedGPUSampler`, `verify_gemm`, `oq_a8`-INT8-Prefill, `metalfe`-NAX-Paritäts-Canary, Cold-L2-Rotating-Buffer-Mikrobenchmarks, `Affine4/8`-TensorOps-KV, `BoundarySnapshotStore`, `VisionFeatureCache`, Multi-Token-SWA-Fix für `RotatingKVCache`, `DFlash2` (`Qwen4-35B-A3B`) Shared-IO & `LoopCD`.
- **Härtung für den Produktivbetrieb, Multi-Registry-Hub, Offline-Web-Admin & `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (1-Klick-Integration für Claude Code/Codex/OpenCode/Copilot + Live-TCP/HTTP-Bereitschaftsprüfung), TLS/mTLS, `ForwardFairnessScheduler`, Zero-Zombie-SSE-Abbruch, `IOGPUMemoryGuard`, Deny-by-Default-Authentifizierung + SSRF/DFA/Parameter-DoS-Obergrenzen, `ModelScopeHubClient` + benutzerdefinierte Mirrors + fortsetzbare SHA-256-Warteschlange + Zero-Copy-Erkennung für Ollama/LM Studio, 100 % Offline-Dashboard `/admin` + `/admin/chat` (Gridstack, `iogpu.wired_limit_mb`, 365-Tage-Nutzungs-Heatmap, Benchmark-Runner) und `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Anti-Jitter-Menüleiste, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, `556/556` EN/RU L10n).
- **Universelle Control-Tokens, visuelle Parität für LTX-2.5, CSA+HCA/PhaseKV, Real-Weight-Speech/Omni & Linear-SSM, SwiGLU-Implantat & modularer Expert-Lebenszyklus ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Day-0-Tokenizer-Auto-Erkennung, 7-Bug-Fix für visuelle/3D-VAE-Parität bei LTX-2.5, ICLR-2027-BF16-FlashAttn-Backward & kanalweises FP8/MXFP8 `#546`, F5-TTS/CosyVoice3/Moshi/Omni, Real-Weight-Parität für RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, bedingte SwiGLU-Neuronen-Implantation, **6 Forschungsmonographien in 11 Sprachen (einschließlich Portugiesisch & Koreanisch)** sowie **READMEs in 12 Sprachen**.
- **TS Solver v3 Multi-Game-Erweiterung (`1919` gewertetes Lichess-Blitz, 10-Brett-Schach/Dame/Narde & `TS-23` Replay-Auto-Train, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** `TS-20` `rsLoRA` DoRA Zero-Overhead-Merging (`100%` Siege bis 1754 Elo, simultanes 10-Brett-Spiel), kurzes & langes Narde (`BackgammonNardeEnv` + 21-Wurf-Expectiminimax + 10 Bretter) sowie autonomes Lichess-Replay-DAgger-Relabeling + 3-stufiges `SPRTShadowGate`.

| Modell | Architektur | Referenz |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | Sliding-Window + Full Attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybride Linear-/Full-Attention, Dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybride Conv + Attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, Dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 Experts, Top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Ein-Klick-Start (`Run with Basalt` · 95+ verifizierte Pakete auf [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Jede Modellkarte trägt eine Schaltfläche **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)), die `Basalt.app` über `basalt://run?model=...` öffnet oder den exakten CLI-Befehl ausgibt:

| Modell / Stack | Rolle & Speicherbedarf auf einem 24-GB-Mac | Starten |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-Bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; `13.2 GB` Streaming), PromptCache + X-Ray | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-Bit PV-MACaQ (`~15 GB`, Vision + Chat) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Einzelzellbiologie `CellGemma-E4B` 4-Bit PV-MACaQ mit Gen-Vokabular-Schutz | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT Alltagsmodell für Chat, Vision und Audio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B Dense 3.2 bpw PV-MACaQ für 24-GB-Macs (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B Dense 3-Bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-Bit MACaQ (`14.6 GB`, `64–75` tok/s mit Switch-WHT) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in `37.7 GB` von SSD gestreamt (`8.77` tok/s, `0` Swap) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternär (`7.4 GB`, `27.1` tok/s mit `--mtp`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Empfohlener 24-GB-Compose-Stack (Chat + ZONOS3 TTS) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Weitere verifizierte Modelle (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Modell / Stack | Rolle & Speicherbedarf auf einem 24-GB-Mac | Starten |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), Golden-verifiziert (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B Dense 4-Bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs. BF16) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw Trellis (`10.0 GB`, 16k PPL `4.621`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO natives i-Quant (`11.8 GB`, PPL `4.17`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B Hybrid-Conv + Attention MoE, Golden-verifiziert (`~12.6 GB`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B Hybrid-Conv/Attention (`156–170` tok/s, `1.16 GB` GPU-Spitze) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B Vision-Language (`138–157` tok/s, `1.72 GB` GPU-Spitze, verifiziertes OCR) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 44.1-kHz-neuronales TTS in 43 Sprachen (`2.24 GB`, RTF `0.23–0.26`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | Vision-Encoder-OCR mit offiziellem 768-Tiling (`/v1/pipeline`) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B lokaler System-One-Entscheider (`98.9%` Genauigkeit, `−77%` LLM-Tokens) | [![Mit Basalt ausführen](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inferenz, Multimodalität & Streaming

- **Drop-in-APIs für deine Werkzeuge.** Richte Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI-SDKs, Continue, Cline, aider, Claude Desktop und Cursor (über MCP mit `--mcp-enable`/`--mcp-disable`) direkt auf deinen Mac.
- **Schnell auf 24 GB Apple Silicon.** Auf einem M4 Pro 24 GB erreicht `Flint-40B-A2.5B` `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`) und `Ternary Bonsai 2 27B` `27.1` tok/s mit `--mtp` (`7.4 GB`).
- **Modelle größer als RAM, null Swap.** `--expert-streaming` streamt MoE-Experten per koalesziertem AIO von NVMe (`Qwen3.6-35B-A3B-8bit` 37.7 GB mit `8.77` tok/s, `0` Swap; `Qwen4-35B-A3B` in `13.2 GB` mit `26.5` tok/s), kombiniert mit Präfixbaum-`PromptCache`, 2–8-Bit-KV-Quantisierung (`kvarn`, `qjl`, `turbo4`, `polar4`) und Prompt-Lookup-Speculative-Decoding (`1.8–3.6×` bei Code-Bearbeitungen).
- **Verifizierter multimodaler Stack auf echten Gewichten.** Auf echten Gewichten verifizierte Bild-/Video-/Audio-/Vision-Backends: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` und `DeepSeek-OCR-2`.

Details: [REST API](docs/rest-api.md) · [Integrationen](docs/integrations.md) · [Befehle und Flags](docs/commands.md) · [Modelle](docs/models.md) · [Benchmarks](docs/benchmarks.md)

## Training & Quantisierung

- **Universeller Any-to-Any-Konverter (`basalt models convert`).** Konvertiere zwischen `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (Dense, MoE und 3D-MoE-GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw) und `GSQ-RCO` — identisch verdrahtet über CLI, REST `/v1/models/convert*` und macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ.** Wechselt kontinuierliche Skalierungs-/Bias-Updates mit diskreter Hessian-Flip-Verfeinerung über Walsh–Hadamard-Blöcke ab (jetzt beschleunigt durch einen fusionierten Metal-Flip-Kernel): Bei `Qwen3.5-9B` senkt `8-bit → 4-bit PV-MACaQ` den RAM-Bedarf um `33%` und beschleunigt das Decoding um `+52%` bei exakter `4/5`-Ladder-Parität.
- **LoRA / PHM / OFT, `PHOTON`-Upcycling & qualitätsgesichertes Serving.** Führe `basalt models train`, `distill`, `cluster` und zeitgeslicetes MCP `train_experts` aus, inklusive automatischem Bit-für-Bit-Rollback, falls sich die Held-out-KL oder Perplexität verschlechtert.

Details: [Trainingsbefehle](docs/commands.md) · [Selbsttraining & Quality Gate](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) & Governance

- **Deklarative Multi-Modell-Systeme.** Kombiniere lokale und Cloud-Modelle, RAM-Deduplizierung, die Modi `resident` / `on-demand` / `sequential`, den semantischen Cache `LANTERN`, das `HITL`-Freigabe-Gate (`/v1/mcp/approvals`) und `SymbolicKnowledgeGraph` in einer einzigen YAML-Datei.
- **117 integrierte Profile (`16–256 GB` Macs).** Dimensioniere vor dem Download (`basalt compose plan`), starte mit einem Befehl (`basalt compose up 24gb-voice-zonos`), lade Diffs per Hot-Reload neu und führe Benchmarks deklarativ aus (`compose bench`).

Details: [Compose-Referenz](docs/compose.md) · [Pipelines](docs/pipelines.md) · [Cloud-Entscheidungen](docs/cloud-decisions.md)

## Forschung: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Live-Introspektion & Monographie 3 (`28 / 28`).** Inspiziere laufende Modelle über `basalt xray` (`glassbox`), `POST /v1/xray/*` und MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, epistemische Zustände nach Belnap `SIXTEEN_3`, Marchenko–Pastur-Spektren, OpenMetrics).
- **Reversible Chirurgie (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` und `introspect` — jede Änderung ist ein rückgängig machbares In-Memory-Overlay mit TTL und Audit-Journal; Gewichte auf der Festplatte werden niemals angetastet.
- **Ausführbare Benchmarks.** Offizielle 5-stufige Coding-Ladder (einschließlich der Mondmission Earth-to-Moon), ARC-AGI pass@2 und `TS Solver v3` (**95.0%** Beherrschung über 7 Buckets).

Details: [Model X-Ray (Glass-Box) & Forschungswerkzeuge](docs/research-tools.md) · [Forschungsgrundlagen (95+ Paper)](docs/research-foundations.md) · [Benchmarks](docs/benchmarks.md)

## Basalt für Mac

Native macOS-27-Liquid-Glass-SwiftUI-App (EN/RU) auf einer überwachten Engine: 257 ms Warm-Window, 0 Idle-Wakeups, `ConvertModelSheet`, Hugging-Face-Xet-Browser, Compose-Profile (`⌥⌘C`), lokale Spracheingabe/-ausgabe, `⌥Space`-Schnellabfrage und `basalt://run?model=...`-1-Klick-Links.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — aktives Compose-Profil auf der Engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — Chat mit geöffnetem Inspektor" width="49%"></picture></p>

Details: [Basalt für Mac](docs/mac-app.md)

---

## Schnellstart

Voraussetzungen: macOS 27+, Apple Silicon M1–M4, 2–38 GB Speicherplatz je nach Modell (Source-Builds benötigen Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; siehe [docs/install.md](docs/install.md)).

**Vorkompilierte Apple-Silicon-Binary (kein Xcode erforderlich):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew & Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # wählt ein Modell, das auf deinen Mac passt
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# in einem anderen Terminal: Claude Code gestützt auf deine lokale GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE-Streaming, Compose & Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 Profile für Macs mit 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Community-Verifizierung für Modelle `> 81B`

Der Testplatz des Maintainers ist ein Apple-Silicon-Mac mit 24 GB; daher werden Architekturen mit mehr als **81B Gesamtparametern** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) mit Unit-/Tiny-Fixture-Parität (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) ausgeliefert und sind auf **Real-Weight-Läufe aus der Community** auf Macs mit 64–512 GB (oder Large-NVMe-`--expert-streaming`-Systemen) angewiesen. Eröffne ein [Community-Modellverifizierungs-Issue](.github/ISSUE_TEMPLATE/community-model-verification.yml) oder hänge die folgende Checkliste an (vollständige Anleitung in [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Checkliste &amp; Metrikvorlage für die Community-Verifizierung (&gt; 81B-Modelle)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Real weights loaded (zero stub) · [ ] `basalt explain` UMA ≤ 0.85 working set · [ ] Zero OOM/Metal errors · [ ] `nonfinite_markers = 0` · [ ] Coherent multi-turn + prefix-cache reuse
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Dokumentation

> Lokalisierte Dokumentation unter `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Thema | Dokumentation |
|---|---|
| Installation, Anforderungen, Build aus den Quellen, `./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI-Befehle, `serve`-Flags, `basalt xray` (`glassbox`), Prompt-Cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST-API: OpenAI, Anthropic, Converter, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI-SDKs, MCP für Claude Desktop & Cursor | [docs/integrations.md](docs/integrations.md) |
| Verifizierte Modelle, `goodmai`-Hub-Stack & Download | [docs/models.md](docs/models.md) |
| Benchmarks, Coding-Ladder, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose-Referenz, Pipelines & Cloud-Entscheidungen | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt für Mac & `basalt://`-Deep-Links | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), Telemetrie, Experimente, Selbsttraining, Destillation | [docs/research-tools.md](docs/research-tools.md) |
| Forschungsgrundlagen (95+ Paper) & Architektur | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Cloud-Leitfäden (OpenRouter, Kosten, Modellvergleich) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Arbeit mit KI-Agenten, Roadmap, Datenschutz | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Mitwirken & Änderungsprotokoll | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Lizenz

[MIT](LICENSE) © 2026 goodmai

Modellgewichte fallen **nicht** unter diese Lizenz — jedes Modell auf HuggingFace unterliegt seinen eigenen Bedingungen.
