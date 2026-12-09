<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — dein Mac ist jetzt das KI-Labor.

> Offene LLMs, neuronales TTS, ASR, OCR- und Vision-Modelle (sowie Bild-/Video-/TTS-Scaffolds) auf Apple Silicon bereitstellen, trainieren, quantisieren, komponieren und analysieren. Ein einziges Swift-6.4-Binary spricht die **OpenAI API, die Anthropic API und MCP**, mit einer nativen macOS-27-Liquid-Glass-App obendrauf. Kein Python zur Laufzeit. Keine Cloud, außer du forderst sie an.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · **Deutsch** · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **Monografie:** [Evolution neuronaler Netzarchitekturen, 1958–2027](docs/monograph/README.md) von Aleksei Boklag, in den sechs UN-Sprachen · **Aufgabensammlung:** was basalt daraus bereits ausführt, Checkliste [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografie 2:** [Chronologische Evolution der Fine-Tuning-Methoden großer neuronaler Netze, 2018–2027](docs/monograph/README.md) von Aleksei Boklag, in den sechs UN-Sprachen · **Aufgabensammlung:** was basalt daraus bereits ausführt, Checkliste [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografie 3:** [Additive Modelle und Merkmalsinteraktionen: Interpretierbarkeit im ML, 2006–2027](docs/monograph/README.md) von Aleksei Boklag, in den sechs UN-Sprachen · **Aufgabensammlung:** was basalt daraus bereits ausführt, Checkliste [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.16.0](https://img.shields.io/badge/release-v0.16.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.16.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/de/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/de/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/de/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/de/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Offene Modelle, die basalt ausführt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Führt Open-Weight-Modelle auf Apple Silicon aus. Logit-verifiziert: Gemma 4, Qwen3.8 und LFM2.5 (siehe Tabelle unten); vermessen und paketiert auf <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>: Ornith, Bonsai, Qwen3.6-35B-A3B, DeepSeek-OCR-2, OpenJev und Laya (siehe <a href="docs/i18n/de/models.md#verified-models">die Modelltabelle</a>); gpt-oss und Llama sind MLX-kompatibel. Logos sind Marken ihrer jeweiligen Eigentümer und dienen ausschließlich der Anzeige von Kompatibilität. Die Modelle von Anthropic sind Closed-Weight und daher nicht im Hive enthalten; die Anthropic-<i>API</i> wird unterstützt, damit Claude Code mit einem lokalen Modell sprechen kann.</sub></p>

**Fünf Dinge in einem Repo:** ein lokaler Inferenzserver, den deine Tools bereits ansprechen können, LoRA-Distillation und Post-Quantization-Tuning, ein docker-compose für Multi-Modell-Systeme, ein Live-Model-X-Ray (Glass-Box)-Mikroskop für das Innenleben des Modells und eine native Mac-App, die alles auf einen Tastendruck bereitstellt.

**Bei jeder Änderung am Inferenzpfad gegen Referenz-Logits geprüft:** [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) spielt aufgezeichnete Prompts erneut ab und schlägt fehl, sobald sich ein Greedy-Token oder ein Logit verschiebt. Familienspezifische Referenz-Logits für qwen3, qwen3_5, gemma4, lfm2 und nemotron_h — sowohl Dense als auch MoE — liegen in [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits).

| Golden-getestetes Modell | Klasse | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | Sliding-Window- + Full-Attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | Hybride Linear-/Full-Attention, Dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | Hybride Conv- + Attention-Architektur, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, Dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering, MoE (128 Experten, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Ein-Klick-Start über [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) (65+ verifizierte Modelle)

Jede Model Card unter [`goodmai`](https://huggingface.co/goodmai) enthält eine Schaltfläche **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)), die `Basalt.app` via `basalt://run?model=...` öffnet oder den exakten `basalt serve`- bzw. `basalt compose`-CLI-Befehl ausgibt:

**Top-Auswahl** für Macs mit 24–64 GB; die vollständige Liste steht im aufklappbaren Block unter der Tabelle.

| Modell / Stack | Rolle & Speicherbedarf auf 24-GB-Mac | Start |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT Alltagsmodell für Chat, Vision und Audio-Eingabe (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` mit `google/gemma-4-12B-it-assistant` ≈1.7× schnelleres Decoding ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verifiziert (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B Dense PV-MACaQ 3.2 bpw für 24-GB-Mac (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B Dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); gegenüber BF16: KL 0.0145, Top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B Dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); gegenüber BF16: KL 0.057 statt 0.095 bei einfachem 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s mit `#628` Switch-WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in 37.7 GB direkt von SSD gestreamt mit 8.77 tok/s, 0 Swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard-ternär in 7.4 GB, 27.1 tok/s mit `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B Hybrid-Conv- + Attention-MoE, golden-verifiziert (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/de/compose.md#bundled-hardware-tiered-profiles-526) | Empfohlener 24-GB-Compose-Stack (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 angebunden [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Vollständige Liste (16 Modelle + 1 Compose-Stack)</summary>

| Modell / Stack | Rolle & Speicherbedarf auf 24-GB-Mac | Start |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT Alltagsmodell für Chat, Vision und Audio-Eingabe (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` mit `google/gemma-4-12B-it-assistant` ≈1.7× schnelleres Decoding ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verifiziert (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B Dense PV-MACaQ 3.2 bpw für 24-GB-Mac (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B Dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); gegenüber BF16: KL 0.0145, Top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B Dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); gegenüber BF16: KL 0.057 statt 0.095 bei einfachem 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s mit `#628` Switch-WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw Trellis (10.0 GB, 16k PPL 4.621) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO natives i-Quant (11.8 GB, PPL 4.17, 300/300 System One) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in 37.7 GB direkt von SSD gestreamt mit 8.77 tok/s, 0 Swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard-ternär in 7.4 GB, 27.1 tok/s mit `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B Hybrid-Conv- + Attention-MoE, golden-verifiziert (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **neu** · 1.7B Hybrid aus Conv-, Full- und Sliding-Window-Attention (`lfm3`), Thinking über `enable_thinking`; 156–170 tok/s, 1.16 GB GPU-Spitze ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **neu** · 2B Vision-Language (`lfm3_vl`), 138–157 tok/s, 1,72 GB GPU-Peak, OCR verifiziert ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=de) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 44.1 kHz neuronales TTS in 43 Sprachen (2.24 GB, RTF 0.23–0.26) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | Vision-Encoder-OCR mit offiziellem 768-Tiling (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B lokaler System-One-Entscheider (98.9% Genauigkeit, −77% LLM-Tokens) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/de/compose.md#bundled-hardware-tiered-profiles-526) | Empfohlener 24-GB-Compose-Stack (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 angebunden [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### Neu in v0.16.0 ([Änderungsprotokoll](CHANGELOG.md))

- **Raon-1 Boost, MACaQ `e-means` & Quantisierungs-Qualitätssuite.** Fusionierte MLA/RDA/SiTU-Kernel steigern `Raon-1-nano-mlx` von `63.39 → 94.44` tok/s (**+49.0%**) und `Raon-1-mini-mlx` von `38.86 → 46.56` tok/s (**+19.8%**, `47.19` mit `--speculative-lookup`, [#1112](https://github.com/goodmai/basalt/issues/1112)); `macaq-lv:4:64` senkt KLD um **3.21×** gegenüber `affine:4:64` ([#929](https://github.com/goodmai/basalt/issues/929)); `.bqrf` `basalt quality reference|score` bewertet Gewichte & KV ([#958](https://github.com/goodmai/basalt/issues/958)).
- **Echtgewichts-TTS, Sage-A1.5, YaRN & deterministischer MoE-Cache.** Striktes Laden für `Kokoro-82M-bf16` (**`RTF 0.034–0.062`**, **`0.000` WER** mit Whisper `large-v3-turbo`), `CosyVoice 3` und `F5-TTS` ([#821](https://github.com/goodmai/basalt/issues/821)); `Sage-A1.5` MoE mit `50.5` tok/s + `verification` ([#980](https://github.com/goodmai/basalt/issues/980)); `--rope-yarn 2` für Qwen 3.8 (`524K`) & Gemma-4-Fallback ([#729](https://github.com/goodmai/basalt/issues/729)); deterministischer MoE-Cache (`10.50 GiB`, `96.0%` Hit-Rate) + `--expert-profile` ([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **Self-Rewriting v3, BasaltWSC Mode A/B, BasaltDKE & Platonic Reasoning.** `basalt selfedit` auf `gemma-4-12B` & `Qwen3.8-27B` mit 0 Parserfehlern ([#1070](https://github.com/goodmai/basalt/issues/1070)); Tier-1-`.bwst`-Drafting & Mode-B-Adapter ([#1036](https://github.com/goodmai/basalt/issues/1036)–[#1038](https://github.com/goodmai/basalt/issues/1038)); `basalt dke` mit `0.0000` PPL-Delta ([#1033](https://github.com/goodmai/basalt/issues/1033)); Ridge-Procrustes-Brücke (`basalt platonic`, [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **Token-Zeilen-Chirurgie, CoT-Monitorability & Evolve 1–4.** `audit-vocab`/`heal-vocab` ([#981](https://github.com/goodmai/basalt/issues/981)), `basalt bench monitorability` ([#928](https://github.com/goodmai/basalt/issues/928)), sowie `integrations/evolution/`, Quittungen, `/v1/compose/plan`, Shared-KV-Benchmark und L2/L3-Eskalation ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **Monographie-2-Trainingswellen & Audit-Runden 1–3 + Gate C.** STE QAT/QAD/QARL, LoftQ/QA-LoRA/QPiSSA/IR-QLoRA, GaLore/Q-GaLore, ZeRO-2/DiLoCo/GEPA, RLVR (RLOO/GDPO), PPO-ptx, Edge0-120B/145B, `cr.hf.co` OCI-Container und 120+ Audit-Fixes ([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ & fusionierte Kernels.** `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` (`qwen4_moe`, `16.15 GB` aktiv auf 24-GB-Mac) dekodiert mit **`34.27` tok/s** (`128.95` tok/s Prefill, `0.359 s` TTFT, `0` nicht-finite Zustände, [#1205](https://github.com/goodmai/basalt/issues/1205)) dank fusionierter Qwen4-Metal-Primitive, dünnbesetztem MoE-Router und `NR=4` `MACaQFusedMatmul` ([#1232](https://github.com/goodmai/basalt/pull/1232)).
- **Monographie 3 (`#1175`) Wellen 11–14 + BSL-101 (`#1217`) & Wave-15-Roadmap.** **21 / 28** Methoden aus Anhang C sind über `basalt xray` (`glassbox`), `basalt models circuit`, `basalt models train --data-valuation`, `basalt verify` (`FP64 BPB_canon`), MCP und REST (`/v1/xray/*`, `/v1/explain/*`) aktiv: `Auto-Rubric`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT-Faithfulness, `FIxLIP`, `CB-AE` Concept Control, `Data Shapley`, `TensorTopologyScanner`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts` und `survival`; Wave-15-Tabellen-GAMs (`#1203`/`#1204`) vervollständigen **28 / 28**.
---

## Inferenz: 40B-MoE mit 67 tok/s, 27B in 7.4 GB oder 37.7-GB-MoE ohne Swap — hinter den APIs, die du bereits nutzt

- **Claude Code auf deiner eigenen GPU in einer Zeile.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — dein echter API-Key wird nicht angerührt. OpenAI-SDKs, OpenCode, Continue, Cline und aider verbinden sich über die OpenAI API, Claude Desktop und Cursor über MCP (mit `--mcp-enable` / `--mcp-disable` pro Tool und Gruppe, [#488](https://github.com/goodmai/basalt/pull/488)).
- **Schnell auf einem Laptop.** Auf einem M4 Pro mit 24 GB: Rekursives `Flint-40B-A2.5B` (`oQ3e`) dekodiert mit 67.02 tok/s in 17.61 GB ([#522](https://github.com/goodmai/basalt/pull/522)); `Ornith-1.5-35B-A3B-MACaQ-3bit` dekodiert mit 64–75 tok/s in 14.6 GB dank unseres Single-Pass-`MACaQSwitchLinear`-WHT- + `gatherQuantizedMM`-Kernels (`3.41×` schnellerer MoE-Kernel, `+82%` End-to-End auf Gemma 4 26B-A4B, [#628](https://github.com/goodmai/basalt/pull/628)); `Qwen3.5-9B-PV-MACaQ-4bit` erreicht `43.2 tok/s` p50 (`+52%` Geschwindigkeit, `−33%` RAM ggü. 8-bit) bei exakter `4/5`-Ladder-Parität; `Gemma-4-31B-it-PV-MACaQ-3.2bpw` passt als 31B Dense in `15.1 GB` (`14.1 tok/s`, Ladder `4/5` + Lunar `4/6`) auf einen 24-GB-Mac, auf dem 4-bit OOM läuft; Qwen3-4B dekodiert mit 78–89 tok/s; Ternary Bonsai 2 27B passt in 7.4 GB und läuft mit 20.9–21.5 tok/s, 27.1 mit seinem MTP-Head und 31–38 mit Prompt-Lookup bei Code ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)); `.gguf` GSQ-RCO- / `i-quant`-Checkpoints laufen direkt auf eigenen Metal-Kernels ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **Modelle größer als RAM, null Swap.** `Qwen3.6-35B-A3B-8bit` (37.7 GB) dekodiert auf einem 24-GB-Mac mit 8.77 tok/s bei 0 Swap über gebatchtes POSIX-AIO und `LIO_NOWAIT`-SSD-Expert-Prefetch für den nächsten Layer (`--expert-streaming`, [#477](https://github.com/goodmai/basalt/pull/477), [#478](https://github.com/goodmai/basalt/pull/478), [#516](https://github.com/goodmai/basalt/pull/516)), ergänzt um UMA-bewusstes L0/L1/L2-Tiered-KV-Caching (`TieredKVHierarchyCore`) und adaptive heterogene Planung ([#627](https://github.com/goodmai/basalt/pull/627)).
- **Spekulatives & experimentelles Decoding.** Prompt-Lookup liefert 1.84–2.66× bei Code-Edits (Bonsai 2 27B, [#239](https://github.com/goodmai/basalt/pull/239)) und 3.45–3.62× (Gemma 4 12B, [#265](https://github.com/goodmai/basalt/pull/265)) bei unverändertem Greedy-Output; `--mtp` läuft auf Bonsai 2 und Inkling 2, `--experimental-smallm-kernel` beschleunigt `M=4..8`-Prüffenster ([#208](https://github.com/goodmai/basalt/issues/208)), `--experimental-dllm` führt Fast-dLLM auf `llada` aus ([#819](https://github.com/goodmai/basalt/issues/819)) und `--experimental-loop-exit` beendet geloopte Modelle vorzeitig ([#820](https://github.com/goodmai/basalt/issues/820)). `SpecTr` OT + `Residual Race`, `EAGLE-3` und `DiffuCD` sind interne Forschungs-Kernels (noch nicht in `serve` verdrahtet), und `--experimental-dflash` wird bis zur Verdrahtung von der CLI abgewiesen ([#574](https://github.com/goodmai/basalt/issues/574)).
- **Der nächste Turn kostet nur seine neuen Tokens.** Ein Präfixbaum-Prompt-Cache, auch für Hybrid-Modelle: Bei Ornith-1.5-9B mit einem 12.6k-Token-Agent-Prompt dauert der zweite Turn etwa 1 s statt rund 36 s ([#82](https://github.com/goodmai/basalt/pull/82)).
- **Lange Kontexte mit weniger Speicher.** KV-Quantisierung mit exakten Zonen (`4|8|k8v4`, plus `KVarN`-2D-Balancing, unverzerrtem 1-bit-`QJL`, `ChanMix`/`ThinKV`, sprachübergreifendem `HeadKV`-RBO-Transfer, Centroid-`RQ-KV`, `turbo3|turbo4|turbo8v4` und `polar4`-RoPE-Paar-Keys, [#472](https://github.com/goodmai/basalt/pull/472), [#590](https://github.com/goodmai/basalt/pull/590), [#602](https://github.com/goodmai/basalt/pull/602)): Ein 16k-Prompt erreicht bei Qwen3-4B einen Peak von 1.03 GB statt 3.11 GB ([#159](https://github.com/goodmai/basalt/pull/159)).
- **Neuronales TTS, ASR, OCR & Vision — plus Bild-/Video-/TTS-Scaffolds.** Heute mit echten Gewichten verifiziert: `Zyphra/ZONOS3-Mini-hf` (`44.1 kHz`, 43 Sprachen, 2.24 GB, RTF 0.228–0.263, [#527](https://github.com/goodmai/basalt/pull/527)), `Nemotron Transcribe` / Apple `SpeechAnalyzer` (`--speech-analyzer`), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)) und Vision-VLMs (Gemma 4, Qwen3.5). Das Video Studio (`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`), Bild-/Musikgeneratoren (`FLUX.3`, `Z-Image-Turbo`, `SeedVR2`, `ACE-Step 1.5`, `Iris-3B`, `SANA-1.5`) und weitere TTS-/Audio-Backends (`Kokoro-82M`, `Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS`, `LFM2.5-Audio`) sind derzeit **Scaffolds** (fester Zufalls-Seed, partielles Tensor-Matching) — echte Gewichte werden in [#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#818](https://github.com/goodmai/basalt/issues/818) und [#826](https://github.com/goodmai/basalt/issues/826) verfolgt.
- **Ein kompletter lokaler Stack + Swift SDK.** Tool-Aufrufe, JSON-Schema-, Regex- und Grammatik-Ausgabe (XGrammar), Meta `Muse-Glimmer-30B` ([#534](https://github.com/goodmai/basalt/pull/534)), `Ripple-65B`, `Nemotron-3.5-Lightning` ([#522](https://github.com/goodmai/basalt/pull/522)), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), `/v1/embeddings`, `/v1/rerank`, `BasaltFoundationModels` Swift SDK ([#606](https://github.com/goodmai/basalt/pull/606)), `swift-huggingface`-Xet-Downloads ([#587](https://github.com/goodmai/basalt/pull/587)), pro Request wählbare LoRA/PHM/OFT-Adapter sowie geordnete LAN-vor-Cloud-Fallback-Stufen ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-Bit: 27B passt und fliegt auf 24 GB.** `Qwen3.8-27B-PV-MACaQ-3bit` besteht die Official Ladder 5/5 (inkl. `lunar` 6/6) in 11.5–12.4 GB mit 15.6–16.7 tok/s auf einem M4 Pro, gegenüber 4/5 Sprossen, 15.3 GB und 11.6 tok/s beim Standard-4-Bit. `--speculative-lookup` läuft jetzt auch auf Qwen3.5/3.8-Checkpoints mit Vision-Tower (43–51 % Draft-Akzeptanz, +17 % bei Code-Edits), und `--kv-bits kvarn|kvarn-qjl` (2-Bit-KV) sowie `--attention-backend moba` sind in `basalt serve` verdrahtet und bestehen einen 4k-Passkey ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)). Checkpoints: [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX), [`goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX).

Details: [REST-API](docs/i18n/de/rest-api.md) · [Integrationen](docs/i18n/de/integrations.md) · [Befehle und Flags](docs/i18n/de/commands.md) · [Modelle](docs/i18n/de/models.md) · [Benchmarks](docs/i18n/de/benchmarks.md)

## Training & Quantisierung: universeller Any-to-Any-Konverter, PV-MACaQ & LoRA/PHM/OFT

- **Universeller Any-to-Any-Quantisierungskonverter (`basalt models convert`).** Konvertiere zwischen `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (`affine` / `mxfp4` / `moe` 2.8 bpw Router-gewichtete Hesse-Matrix, [#537](https://github.com/goodmai/basalt/pull/537), [#599](https://github.com/goodmai/basalt/pull/599)), `FlatQuant` & `LIRQuant` ([#588](https://github.com/goodmai/basalt/pull/588), [#594](https://github.com/goodmai/basalt/pull/594)), `SINQ` / `A-SINQ` / `EAQuant` ([#561](https://github.com/goodmai/basalt/pull/561)), `QTIP` (`2.0–3.0 bpw`, [#494](https://github.com/goodmai/basalt/pull/494)), `GSQ-RCO`, `.gguf` i-Quants & `MACaQ-R` — identisch verdrahtet über CLI, REST `/v1/models/convert*` und `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)). `QuIP# E8P` (`E8PLinear`), `TurboBoA` Babai–LLL und `SVD-LLM V2` / `OptimalBrainRestoration` sind interne Module, die noch nicht über `--to` erreichbar sind; `--qat-refine` (`QAT STE`) und `--audit` (`QuantizationAuditCore`) sind im Konverter noch nicht verdrahtet ([#616](https://github.com/goodmai/basalt/issues/616)).
- **Post-Quantisierungs-PV-Tuning & PV-MACaQ.** `basalt models convert --to macaq:affine:4:64 --pv-tune` wechselt kontinuierliche Scale/Bias-Updates mit diskretem Hesse-Flip-Refinement über Walsh–Hadamard-Blöcke ab: Bei `Qwen3.5-9B` reduziert `8-bit → 4-bit PV-MACaQ` den RAM um 33% (`9.97 → 6.68 GB`) und beschleunigt das Decoding um `+52%` (`27.3 → 41.6 tok/s`, p50 `43.2`) bei exakter `4/5`-Ladder-Parität (`valKL = 0.0044`); bei 2–3-bit-Checkpoints senkt PV-Tuning den Perplexity-Verlust um 8.7–29% in unter 3 Minuten ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **Distillation, Nachtraining & Cluster-Kalibrierung.** `basalt models distill` und `basalt models train` (SFT) trainieren `lora`-, `phm`- und `oft`-Adapter mit optionalem `--quantized-base-bits` (`LR/40`, [#501](https://github.com/goodmai/basalt/pull/501), [#508](https://github.com/goodmai/basalt/pull/508)), Online-`ADPO` läuft in der Engine, und `basalt cluster` + `--cluster-peers` koppeln Macs für verteilte Kalibrierung ([#565](https://github.com/goodmai/basalt/issues/565)). `--dpo-pairs` (`SFT → DPO`) und `--adalora-target-rank` werden von `models train` derzeit abgewiesen (Offline-DPO/GRPO in [#822](https://github.com/goodmai/basalt/issues/822)); `DDP + ZeRO-2`, `DiLoCo` + `PowerSGD`, `ZB-H1` und `Expert-Parallel MoE` sind interne Forschungs-Cores, noch nicht an Multi-Mac-Training verdrahtet.
- **Trainieren im laufenden Betrieb, mit Quality Gate.** Zeitscheibenbasiertes MCP-`distill`, nur verifiziertes `train_experts`, `train-jepa` sowie bitgenauer Rollback, falls Held-out-KL oder Perplexity regressieren.

Details: [Trainingsbefehle](docs/i18n/de/commands.md) · [Selbsttraining, Distillation und Quality Gate](docs/i18n/de/research-tools.md#self-training-train_experts)

## Compose: deklaratives `basalt.yaml v2.2`, Business-Governance & 117 Hardware-Profile

- **docker-compose, für Modelle (`basalt.yaml v2.2`).** Lokale und Cloud-Modelle, RAM-Deduplizierungsplaner, Spezialistenprofile, `resident` / `on-demand` / `sequential`-Speichermodi, 5-Komponenten-Routing mit `BusinessOrchestrator`, semantisches `LANTERN`-Caching, `HITL`-Freigabe-Gate (`/v1/mcp/approvals`) und neuro-symbolischer Wissenskern nach `LAAS-CNRS` (`SymbolicKnowledgeGraph`) — alles in einer deklarativen Datei ([#607](https://github.com/goodmai/basalt/pull/607), [#625](https://github.com/goodmai/basalt/pull/625), [#626](https://github.com/goodmai/basalt/pull/626)).
- **117 integrierte Profile für jeden Mac (`16 GB` bis `256 GB`).** Neun Unified-Memory-Stufen (`16gb`, `24gb`, `32-36gb`, `48gb`, `64gb`, `96gb`, `128gb`, `192gb`, `256gb`) × 13 Workload-Archetypen starten mit einem Befehl (`basalt compose up 24gb-voice-zonos`, [#528](https://github.com/goodmai/basalt/pull/528)).
- **Lehnt ab, was nicht passt, und ändert im laufenden Betrieb.** `basalt compose plan` bemisst Modelle vom Hub vor dem Download und verweigert Überläufe; `compose diff` / `compose up` laden Änderungen sauber im laufenden Betrieb neu; `compose bench` führt deklarative Benchmark-Suites aus und exportiert Leaderboard-Bundles ([#505](https://github.com/goodmai/basalt/pull/505)).
- **Lokale Judges, kalibriertes Routing & Cloud-Budgets.** `OpenJev-Flash-9B-4bit` erreicht 98.9% Triage-Genauigkeit bei 77% weniger nachgelagerten LLM-Tokens ([#465](https://github.com/goodmai/basalt/pull/465)), temperatur-skaliertes `CalibratedRouterGate` + `Gemini Decision 1` leiten schwierige Anfragen sauber innerhalb täglicher USD-Obergrenzen ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)), und wahrgenommener Dokument- oder Audio-Text verlässt deinen Mac standardmäßig nie.

Details: [Compose-Referenz und Messwerte](docs/i18n/de/compose.md) · [Pipeline-Presets und Speichermodi](docs/i18n/de/pipelines.md) · [Cloud-Entscheidungen mit Gemini](docs/i18n/de/cloud-decisions.md)

## Forschung: das Modell im laufenden Betrieb öffnen

- **Model X-Ray (Glass-Box), Pro-Token-Attribution & epistemisches Belnap-Gating.** `model_describe` (mit `MACaQ`- / `FlatQuant`- / `LIRQuant`-Modulmanifesten, [#630](https://github.com/goodmai/basalt/pull/630)), `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens` (mit automatischem Gemma-BOS-Handling, [#630](https://github.com/goodmai/basalt/pull/630)), `/v1/xray/tokens` Pro-Token-Logprobs & Halluzinationsrisiko ([#613](https://github.com/goodmai/basalt/pull/613)), Monographie-3-`xray`-(`glassbox`)-Erklärbarkeit (**21 / 28** über Wellen 11–14: `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT-Faithfulness, `FIxLIP`, `CB-AE`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival` plus `TensorTopologyScanner`; **28 / 28** mit Wave 15 `#1203`/`#1204`, [#1175](https://github.com/goodmai/basalt/issues/1175)), `Score d'influence` Head-Attribution ([#622](https://github.com/goodmai/basalt/pull/622)), Marchenko–Pastur-Spektren, vierwertige Belnap-`SIXTEEN_3`-Evidenzzustände ([#500](https://github.com/goodmai/basalt/pull/500)), komplexe MVN-Phasor-Probes ([#509](https://github.com/goodmai/basalt/pull/509)), Fisher–Rao-Drift ([#503](https://github.com/goodmai/basalt/pull/503)) und OpenMetrics unter `/api/v1/metrics` ([#458](https://github.com/goodmai/basalt/pull/458)).
- **Reversible Chirurgie & mechanistische Schaltkreise.** Mit `serve --research-tools`: `intervene` (inklusive bedingter Ablation, GQA-Group-Patching, kognitivem Nullspace & Anti-Steering-Guard, [#600](https://github.com/goodmai/basalt/pull/600)), `MAO-SNMF`-Feature-Zerlegung, `weights_delta`, Live-`tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` und `introspect`. Jedes Experiment ist ein rückgängig machbares Overlay mit TTL und Journal; Gewichte auf der Festplatte werden nie verändert.
- **Benchmarks, die den Code des Modells ausführen.** Eine fünfstufige Leiter, die in einer Erde-zum-Mond-Mission gipfelt, führt den eigenen Code des Modells gegen ungesehene Eingaben aus, und ARC-AGI läuft nach offiziellen pass@2-Regeln.

Details: [Forschungstools](docs/i18n/de/research-tools.md) · [Wissenschaftliche Grundlagen (95+ Paper)](docs/i18n/de/research-foundations.md) · [Benchmarks](docs/i18n/de/benchmarks.md) · [Serve-Flags](docs/i18n/de/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass, nur einen Tastendruck oder Klick entfernt

- **Eine native SwiftUI-App auf einer überwachten Engine.** Gebaut für macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479)) auf Englisch und Russisch ([#456](https://github.com/goodmai/basalt/pull/456)): 257 ms warmes Fenster, 0 Idle-Wakeups, 7.4 ms p95 pro gestreamtem Token in einem 2,000-Nachrichten-Transkript und 40 ms `⌥Space`-Schnellanfrage-Overhead ([#463](https://github.com/goodmai/basalt/pull/463)).
- **Universal Converter UI, Hugging Face Hub & experimentelle Studio-Panels.** Konvertiere Modelle direkt in `ConvertModelSheet` (QAT-/Audit-Schalter geplant [#616](https://github.com/goodmai/basalt/issues/616)), durchstöbere/veröffentliche auf Hugging Face mit 10-Hz-SSE-Telemetrie & Xet ([#587](https://github.com/goodmai/basalt/pull/587)) und nutze die Video-/Image-Studio-Vorschau (heute auf Scaffolds; echte Gewichte in [#824](https://github.com/goodmai/basalt/issues/824)).
- **Compose Profiles (`⌥⌘C`), lokale Sprache & `basalt://`-1-Klick-Start.** Empfiehlt passende Profile für die RAM-Stufe deines Macs (`16–256 GB`, [#528](https://github.com/goodmai/basalt/pull/528)), betreibt lokale Sprache mit echten Gewichten über Apple `SpeechAnalyzer` + `ZONOS3-Mini` (weitere TTS-/Duplex-Backends als Scaffolds: [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)) und unterstützt `basalt://run?model=...`, `⌥Space`, Kurzbefehle, Spotlight und notarisierte `.dmg`-Pakete.


**Basalt.app: laufendes Compose auf der Engine und der Chat mit Inspektor** (macOS 27 Liquid Glass, dunkel & hell):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose-Profil aktiv auf der Engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — Chat mit geöffnetem Inspektor" width="49%"></picture></p>

Details: [Basalt for Mac](docs/i18n/de/mac-app.md)

---

## Schnellstart

Voraussetzungen: macOS 27+, Xcode 27.0+ / Swift 6.4 mit der Metal-Toolchain (`xcodebuild -downloadComponent MetalToolchain`), Apple Silicon M1–M4, 2–38 GB Speicherplatz je nach Modell. Alle Schritte, Bauen aus dem Quelltext und der `./basalt-claude`-Launcher stehen in [docs/i18n/de/install.md](docs/i18n/de/install.md).

**Ohne Xcode, ohne Build — das vorkompilierte Apple-Silicon-Binary in zwei Zeilen starten** (macOS 27+, Apple Silicon; `mlx.metallib` liegt im Archiv; der erste Start lädt das 12-GB-Modell, für einen leichteren Einstieg `goodmai/gemma-4-12B-it-qat-4bit` nehmen):

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX --speculative-lookup --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt          # builds CLI & server from source

basalt onboard                              # picks a model that fits your Mac and downloads it
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# in another terminal: Claude Code, backed by your own GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

Streame ein 37.7-GB-MoE-Modell auf einem 24-GB-Mac oder starte ein vollständiges Multi-Modell-Compose-System:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

Die Mac-App aus einem Checkout (registriert `basalt://`-1-Klick-Links beim ersten Öffnen automatisch):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

Lokale 4B–12B-Modelle sind kein direkter Ersatz für ein Frontier-Modell — sie sind für private, offline laufende, kostenfreie Agentenarbeit und für hybride Lokal/Cloud-Systeme gedacht. `basalt fit` sagt dir, was deine Maschine tatsächlich ausführen kann. Die Modelltabelle führt auch auf, was *nicht funktioniert hat*.

**Vergib einen Stern**, wenn du dir mehr MLX-native Werkzeuge in Swift wünschst, und eröffne ein Issue mit deinem Mac und deinen tok/s — [PRs mit einer neuen Zeile für die Benchmark-Tabelle](docs/i18n/de/benchmarks.md#benchmarks) sind willkommen.

---

## Dokumentation

> Übersetzte Dokumentation liegt unter `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Thema | Dokument |
|---|---|
| Installation, Voraussetzungen, Bauen aus dem Quelltext, `./basalt-claude` | [docs/i18n/de/install.md](docs/i18n/de/install.md) |
| CLI-Befehle, `serve`-Flags, Prompt-Cache, CacheBlend, PV-Tuning | [docs/i18n/de/commands.md](docs/i18n/de/commands.md) |
| REST-API: Sicherheit, Modellverwaltung, OpenAI, Anthropic, Bilder, SSE, OpenMetrics, Swagger | [docs/i18n/de/rest-api.md](docs/i18n/de/rest-api.md) |
| Claude Code, OpenCode, OpenAI-SDKs, MCP für Claude Desktop und Cursor | [docs/i18n/de/integrations.md](docs/i18n/de/integrations.md) |
| Verifizierte Modelle, `goodmai`-Hub-Stack und Download | [docs/i18n/de/models.md](docs/i18n/de/models.md) |
| Funktionen im Überblick, Benchmark-Leiter, ARC-AGI, Herkunftsnachweis | [docs/i18n/de/benchmarks.md](docs/i18n/de/benchmarks.md) |
| Pipeline-Presets und Speichermodi | [docs/i18n/de/pipelines.md](docs/i18n/de/pipelines.md) |
| Cloud-Entscheidungen: Gemini Decision 1, multimodale Medien, Kalibrierungs-Teacher | [docs/i18n/de/cloud-decisions.md](docs/i18n/de/cloud-decisions.md) |
| `basalt compose`-Referenz und Messwerte | [docs/i18n/de/compose.md](docs/i18n/de/compose.md) |
| Basalt for Mac & `basalt://`-Deep-Links | [docs/i18n/de/mac-app.md](docs/i18n/de/mac-app.md) |
| Model X-Ray (Glass-Box), Telemetrie, Experimente, Selbsttraining, Distillation | [docs/i18n/de/research-tools.md](docs/i18n/de/research-tools.md) |
| Mathematische & wissenschaftliche Grundlagen (85+ Paper & Danksagungen) | [docs/i18n/de/research-foundations.md](docs/i18n/de/research-foundations.md) |
| Projektstruktur, Architekturhinweise, Skripte, Abhängigkeiten | [docs/i18n/de/architecture.md](docs/i18n/de/architecture.md) |
| Architekturmuster und Module (Russisch) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| Cloud: OpenRouter-Einrichtung, Kostenoptimierung, Modellvergleich | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Mit KI-Agenten an basalt arbeiten | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| Roadmap, Datenschutzrichtlinie | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Forschungsnotizen zu Agent-CLIs, Checklisten, Spezifikationen (Russisch) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| Mitwirken, Changelog | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Lizenz

[MIT](LICENSE) © 2026 goodmai

Modellgewichte sind **nicht** von dieser Lizenz abgedeckt — jedes Modell auf HuggingFace unterliegt seinen eigenen Nutzungsbedingungen.
