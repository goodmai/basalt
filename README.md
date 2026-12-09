<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — your Mac is the AI lab now.

> Serve, train, quantize, compose and dissect open LLMs, neural TTS, ASR, OCR and vision models (plus image/video/TTS scaffolds) on Apple Silicon. One Swift 6.4 binary speaks the **OpenAI API, the Anthropic API and MCP**, and a native macOS 27 Liquid Glass app sits on top. No Python at runtime. No cloud unless you ask for it.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **Monograph:** [Evolution of neural network architectures, 1958–2027](docs/monograph/evo.en.md) by Aleksei Boklag, in the six UN languages ([all](docs/monograph/README.md)) · **problem book:** what basalt already runs from it, checklist [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monograph 2:** [Chronological evolution of neural network fine-tuning methods, 2018–2027](docs/monograph/finetune.en.md) by Aleksei Boklag, in the six UN languages ([all](docs/monograph/README.md)) · **problem book:** what basalt already runs from it, checklist [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monograph 3:** [Interpretability via feature interactions and additive models, 2006–2027](docs/monograph/additive.en.md) by Aleksei Boklag, in the six UN languages ([all](docs/monograph/README.md)) · **problem book:** what basalt already runs from it, checklist [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.16.0](https://img.shields.io/badge/release-v0.16.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.16.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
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
<p align="center"><sub>Runs open-weight models on Apple Silicon. Logit-verified here: Gemma 4, Qwen3.8 and LFM2.5 (the table below); measured and packaged in <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>: Ornith, Bonsai, Qwen3.6-35B-A3B, DeepSeek-OCR-2, OpenJev and Laya (see <a href="docs/models.md#verified-models">the models table</a>); gpt-oss and Llama are MLX-compatible. Logos are trademarks of their owners, shown only to indicate compatibility. Anthropic's models are closed-weight, so they are not in the hive; the Anthropic <i>API</i> is supported so that Claude Code can talk to a local model.</sub></p>

**Five things in one repo:** a local inference server your tools already know how to talk to, LoRA distillation and post-quantization tuning, a docker-compose for multi-model systems, a live Model X-Ray (Glass-Box) microscope for what happens inside the model, and a native Mac app that puts it all one keystroke away.

**Checked against reference logits on every change** to the inference path: [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) replays recorded prompts and fails when a greedy token or a logit moves. Per-family reference logits for qwen3, qwen3_5, gemma4, lfm2 and nemotron_h, dense and MoE, are in [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits).

| Golden-tested model | Class | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering, MoE (128 experts, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### One-click launch from [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) (65+ verified models)

Every model card under [`goodmai`](https://huggingface.co/goodmai) carries a **Run with Basalt** button ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) that opens `Basalt.app` via `basalt://run?model=...` or prints the exact `basalt serve` / `basalt compose` CLI command:

**Top picks** for 24–64 GB Macs; the complete list is in the collapsible block below the table.

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT daily driver for chat, vision and audio input (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` with `google/gemma-4-12B-it-assistant` ≈1.7× decode ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verified (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense PV-MACaQ 3.2 bpw for 24 GB Mac (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); vs BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); vs BF16: KL 0.057 against 0.095 for plain 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s with `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in 37.7 GB streamed from SSD at 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary in 7.4 GB, 27.1 tok/s with `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, golden-verified (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Recommended 24 GB Compose stack (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 wired [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Full list (16 models + 1 Compose stack)</summary>

| Model / Stack | Role & footprint on 24 GB Mac | Launch |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT daily driver for chat, vision and audio input (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` with `google/gemma-4-12B-it-assistant` ≈1.7× decode ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), golden-verified (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense PV-MACaQ 3.2 bpw for 24 GB Mac (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); vs BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); vs BF16: KL 0.057 against 0.095 for plain 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s with `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (10.0 GB, 16k PPL 4.621) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO native i-quant (11.8 GB, PPL 4.17, 300/300 System One) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE in 37.7 GB streamed from SSD at 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary in 7.4 GB, 27.1 tok/s with `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, golden-verified (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **new** · 1.7B hybrid conv + full + sliding-window attention (`lfm3`), thinking via `enable_thinking`; 156–170 tok/s, 1.16 GB GPU peak ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **new** · 2B vision-language (`lfm3_vl`), 138–157 tok/s, 1.72 GB GPU peak, verified OCR ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 44.1 kHz neural TTS across 43 languages (2.24 GB, RTF 0.23–0.26) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | Vision-encoder OCR with official 768 tiling (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B local System One decider (98.9% acc, −77% LLM tokens) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Recommended 24 GB Compose stack (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 wired [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### What's new in v0.16.0 ([changelog](CHANGELOG.md))

- **Raon-1 Boost, MACaQ `e-means` & Quantization Quality Suite.** Fused MLA/RDA/SiTU kernels lift `Raon-1-nano-mlx` `63.39 → 94.44` tok/s (**+49.0%**) and `Raon-1-mini-mlx` `38.86 → 46.56` tok/s (**+19.8%**, `47.19` with `--speculative-lookup`, [#1112](https://github.com/goodmai/basalt/issues/1112)); `macaq-lv:4:64` cuts KLD **3.21×** vs stock 4-bit affine (`0.0573` vs `0.1838`, [#929](https://github.com/goodmai/basalt/issues/929)); compact `.bqrf` `basalt quality reference|score` grades weight & KV packs ([#958](https://github.com/goodmai/basalt/issues/958)).
- **Real-weight TTS, Sage-A1.5, YaRN & Deterministic MoE Cache.** Strict real-weight `Kokoro-82M-bf16` (**`RTF 0.034–0.062`**, **`0.000` WER** via Whisper `large-v3-turbo`), `CosyVoice 3`, and `F5-TTS` ([#821](https://github.com/goodmai/basalt/issues/821)); unfused `Sage-A1.5` MoE at `50.5` tok/s + `verification` flag ([#980](https://github.com/goodmai/basalt/issues/980)); opt-in `--rope-yarn 2` on Qwen 3.8 (`524K`, `-0.57%`) with Gemma 4 p-RoPE fallback ([#729](https://github.com/goodmai/basalt/issues/729)); deterministic MoE cache sizing (`10.50 GiB`, `96.0%` hit rate) + `--expert-profile` `0o600` persistence ([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **Self-Rewriting v3, BasaltWSC Mode A/B, BasaltDKE & Platonic Reasoning.** Live `basalt selfedit` passed on `gemma-4-12B` & `Qwen3.8-27B` with 0 parser errors ([#1070](https://github.com/goodmai/basalt/issues/1070)); Tier-1 `.bwst` lossless speculative drafting & Mode B residual adapter ([#1036](https://github.com/goodmai/basalt/issues/1036), [#1037](https://github.com/goodmai/basalt/issues/1037), [#1038](https://github.com/goodmai/basalt/issues/1038)); `basalt dke recompile|bench` with `0.0000` symmetric held-out PPL delta ([#1033](https://github.com/goodmai/basalt/issues/1033)); rectangular Ridge-Procrustes cross-modal bridge (`basalt platonic`, [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **Token-Row Surgery, CoT Monitorability & Evolution Campaigns 1–4.** Zero-load `audit-vocab` / `heal-vocab` ([#981](https://github.com/goodmai/basalt/issues/981)), live `basalt bench monitorability` & `--reasoning-monitor` ([#928](https://github.com/goodmai/basalt/issues/928)), and full `integrations/evolution/` adapter + receipts + `/v1/compose/plan` + shared-KV probe + L2/L3 escalation ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **Full Monograph 2 Training Waves & Self-Fix Audit Rounds 1–3.** STE QAT/QAD/QARL, LoftQ/QA-LoRA/QPiSSA/IR-QLoRA, GaLore/Q-GaLore, ZeRO-2/DiLoCo/Per-FedLoRA/GEPA, RLVR (RLOO/GDPO), PPO-ptx, Edge0-120B/145B, `cr.hf.co` OCI containers, plus 120+ audit & Gate C hardening fixes ([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ & Fused Kernels.** `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` (`qwen4_moe`, `16.15 GB` active on 24 GB Mac) decodes at **`34.27` tok/s** (`128.95` tok/s prefill, `0.359 s` TTFT, `0` non-finite states, [#1205](https://github.com/goodmai/basalt/issues/1205)) via fused Qwen4 Metal primitives, sparse MoE router, and `NR=4` `MACaQFusedMatmul` ([#1232](https://github.com/goodmai/basalt/pull/1232)).
- **Monograph 3 (`#1175`) Waves 11–14 + BSL-101 (`#1217`) & Wave 15 Roadmap.** **21 / 28** Appendix C methods live across `basalt xray` (`glassbox`), `basalt models circuit`, `basalt models train --data-valuation`, `basalt verify` (`FP64 BPB_canon`), MCP, and REST (`/v1/xray/*`, `/v1/explain/*`): `Auto-Rubric`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT faithfulness, `FIxLIP`, `CB-AE` concept control, `Data Shapley`, `TensorTopologyScanner`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, and `survival`; Wave 15 tabular GAMs (`#1203`/`#1204`) complete **28 / 28**.
---

## Inference: 40B MoE at 67 tok/s, 27B in 7.4 GB, or 37.7 GB MoE with zero swap — behind the APIs you already use

- **Claude Code on your own GPU in one line.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — your real API key is never touched. OpenAI SDKs, OpenCode, Continue, Cline and aider connect over the OpenAI API, Claude Desktop and Cursor over MCP (with per-tool and per-group `--mcp-enable` / `--mcp-disable`, [#488](https://github.com/goodmai/basalt/pull/488)).
- **Fast on a laptop.** On an M4 Pro with 24 GB: Recursive `Flint-40B-A2.5B` (`oQ3e`) decodes at 67.02 tok/s in 17.61 GB ([#522](https://github.com/goodmai/basalt/pull/522)); `Ornith-1.5-35B-A3B-MACaQ-3bit` decodes at 64–75 tok/s in 14.6 GB with our single-pass `MACaQSwitchLinear` WHT + `gatherQuantizedMM` kernel (`3.41×` faster MoE kernel, `+82%` end-to-end on Gemma 4 26B-A4B, [#628](https://github.com/goodmai/basalt/pull/628)); `Qwen3.5-9B-PV-MACaQ-4bit` reaches `43.2 tok/s` p50 (`+52%` speed, `−33%` RAM vs 8-bit) with exact `4/5` Ladder parity; `Gemma-4-31B-it-PV-MACaQ-3.2bpw` fits 31B dense in `15.1 GB` (`14.1 tok/s`, Ladder `4/5` + Lunar `4/6`) on 24 GB Mac where 4-bit OOMs; Qwen3-4B decodes at 78–89 tok/s; Ternary Bonsai 2 27B fits in 7.4 GB and runs at 20.9–21.5 tok/s, 27.1 with its MTP head and 31–38 with prompt lookup on code ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)); `.gguf` GSQ-RCO / `i-quant` checkpoints execute directly on custom Metal kernels ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **Models larger than RAM, zero swap.** `Qwen3.6-35B-A3B-8bit` (37.7 GB) decodes at 8.77 tok/s on a 24 GB Mac with 0 swap via batched POSIX AIO and `LIO_NOWAIT` next-layer SSD expert prefetch (`--expert-streaming`, [#477](https://github.com/goodmai/basalt/pull/477), [#478](https://github.com/goodmai/basalt/pull/478), [#516](https://github.com/goodmai/basalt/pull/516)), alongside UMA-aware L0/L1/L2 tiered KV caching (`TieredKVHierarchyCore`) and adaptive heterogeneous planning ([#627](https://github.com/goodmai/basalt/pull/627)).
- **Speculative & experimental decoding.** Prompt lookup gives 1.84–2.66× on code edits (Bonsai 2 27B, [#239](https://github.com/goodmai/basalt/pull/239)) and 3.45–3.62× (Gemma 4 12B, [#265](https://github.com/goodmai/basalt/pull/265)), with greedy output unchanged; `--mtp` runs on Bonsai 2 and Inkling 2, `--experimental-smallm-kernel` accelerates `M=4..8` verify windows ([#208](https://github.com/goodmai/basalt/issues/208)), `--experimental-dllm` runs Fast-dLLM on `llada` ([#819](https://github.com/goodmai/basalt/issues/819)), and `--experimental-loop-exit` exits looped models early ([#820](https://github.com/goodmai/basalt/issues/820)). `SpecTr` OT + `Residual Race`, `EAGLE-3` and `DiffuCD` ship as internal research kernels (not yet wired to `serve`), and `--experimental-dflash` is refused until wired ([#574](https://github.com/goodmai/basalt/issues/574)).
- **The next turn costs only its new tokens.** A prefix-tree prompt cache, even for hybrid models: on Ornith-1.5-9B with a 12.6k-token agent prompt, the second turn takes about 1 s instead of about 36 s ([#82](https://github.com/goodmai/basalt/pull/82)).
- **Long contexts in less memory.** KV quantization with exact zones (`4|8|k8v4`, plus `KVarN` 2D balancing, unbiased 1-bit `QJL`, `ChanMix`/`ThinKV`, cross-lingual `HeadKV` RBO transfer, centroid `RQ-KV`, `turbo3|turbo4|turbo8v4` and `polar4` RoPE-pair keys, [#472](https://github.com/goodmai/basalt/pull/472), [#590](https://github.com/goodmai/basalt/pull/590), [#602](https://github.com/goodmai/basalt/pull/602)): a 16k prompt peaks at 1.03 GB instead of 3.11 GB on Qwen3-4B ([#159](https://github.com/goodmai/basalt/pull/159)).
- **Neural TTS, ASR, OCR & vision — plus image/video/TTS scaffolds.** Real-weight backends verified today: `Zyphra/ZONOS3-Mini-hf` (`44.1 kHz` neural TTS, 43 languages, 2.24 GB, RTF 0.228–0.263, [#527](https://github.com/goodmai/basalt/pull/527)), `mlx-community/Kokoro-82M-bf16` (`24 kHz` neural TTS, 1.48% EN WER, no Russian voice, [#902](https://github.com/goodmai/basalt/pull/902), [#910](https://github.com/goodmai/basalt/pull/910)), `F5-TTS v1` + `Vocos-24kHz` (`24 kHz` zero-shot TTS via `lucasnewman/f5-tts-mlx` 1.48% EN / `Misha24-10/F5-TTS_RUSSIAN` 4.03% RU WER, [#902](https://github.com/goodmai/basalt/pull/902), [#910](https://github.com/goodmai/basalt/pull/910)), `Nemotron Transcribe` / Apple `SpeechAnalyzer` (`--speech-analyzer`), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), and vision-encoder VLMs (Gemma 4, Qwen3.5). The phased Video Studio (`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`), image/music generators (`FLUX.3`, `Z-Image-Turbo`, `SeedVR2`, `ACE-Step 1.5`, `Iris-3B`, `SANA-1.5`), and remaining speech/TTS backends (`Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS`, `LFM2.5-Audio`) currently ship as **scaffolds** (fixed random seed, partial weight matching) — real-weight work is tracked in [#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#818](https://github.com/goodmai/basalt/issues/818) and [#826](https://github.com/goodmai/basalt/issues/826).
- **A whole local stack + Swift SDK.** Tool calls, JSON-schema, regex and grammar output (XGrammar), Meta `Muse-Glimmer-30B` ([#534](https://github.com/goodmai/basalt/pull/534)), `Ripple-65B`, `Nemotron-3.5-Lightning` ([#522](https://github.com/goodmai/basalt/pull/522)), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), `/v1/embeddings`, `/v1/rerank`, `BasaltFoundationModels` Swift SDK ([#606](https://github.com/goodmai/basalt/pull/606)), `swift-huggingface` Xet downloads ([#587](https://github.com/goodmai/basalt/pull/587)), LoRA/PHM/OFT adapters picked per request, and ordered LAN-before-cloud fallback tiers ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-bit makes 27B fit and fly on 24 GB.** `Qwen3.8-27B-PV-MACaQ-3bit` passes the Official Ladder 5/5 (including `lunar` 6/6) in 11.5–12.4 GB at 15.6–16.7 tok/s on an M4 Pro, against 4/5 rungs, 15.3 GB and 11.6 tok/s for the stock 4-bit. `--speculative-lookup` now also runs on Qwen3.5/3.8 checkpoints that ship a vision tower (43–51% draft acceptance, +17% on code edits), and `--kv-bits kvarn|kvarn-qjl` (2-bit KV) and `--attention-backend moba` are wired into `basalt serve` and pass a 4k passkey ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)). Checkpoints: [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX), [`goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX).

Details: [REST API](docs/rest-api.md) · [integrations](docs/integrations.md) · [commands and flags](docs/commands.md) · [models](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Training & Quantization: universal any-to-any converter, PV-MACaQ & LoRA/PHM/OFT

- **Universal any-to-any quantization converter (`basalt models convert`).** Convert across `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (`affine` / `mxfp4` / `moe` 2.8 bpw router-weighted Hessian, [#537](https://github.com/goodmai/basalt/pull/537), [#599](https://github.com/goodmai/basalt/pull/599)), `FlatQuant` & `LIRQuant` ([#588](https://github.com/goodmai/basalt/pull/588), [#594](https://github.com/goodmai/basalt/pull/594)), `SINQ` / `A-SINQ` / `EAQuant` dual-axis normalization ([#561](https://github.com/goodmai/basalt/pull/561)), `QTIP` bitshift trellis (`2.0–3.0 bpw`, [#494](https://github.com/goodmai/basalt/pull/494)), `GSQ-RCO`, `.gguf` i-quants & `MACaQ-R` — wired identically across CLI, REST `/v1/models/convert*` and macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)). `QuIP# E8P` (`E8PLinear`), `TurboBoA` Babai–LLL, `SVD-LLM V2` / `OptimalBrainRestoration` ship as internal kernel/research modules not yet exposed on `--to`; `--qat-refine` (`QAT STE`) and `--audit` (`QuantizationAuditCore`) are planned/unwired in the converter ([#616](https://github.com/goodmai/basalt/issues/616)).
- **Post-quantization PV-Tuning & PV-MACaQ.** `basalt models convert --to macaq:affine:4:64 --pv-tune` alternates continuous scale/bias updates with discrete Hessian flip-refinement over Walsh–Hadamard blocks: on `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` cuts RAM by 33% (`9.97 → 6.68 GB`) and speeds up decode by `+52%` (`27.3 → 41.6 tok/s`, p50 `43.2`) with exact `4/5` Ladder parity (`valKL = 0.0044`); on 2–3-bit checkpoints, PV-Tuning cuts perplexity loss by 8.7–29% in under 3 minutes ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **Distill, post-train & cluster calibration.** `basalt models distill` and `basalt models train` (SFT) train `lora`, `phm` and `oft` adapters with optional `--quantized-base-bits` (`LR/40`, [#501](https://github.com/goodmai/basalt/pull/501), [#508](https://github.com/goodmai/basalt/pull/508)), online lab `ADPO` runs in-engine, and `basalt cluster` + `--cluster-peers` pair Macs for distributed calibration ([#565](https://github.com/goodmai/basalt/issues/565)). `--dpo-pairs` (`SFT → DPO`) and `--adalora-target-rank` are currently refused on `models train` (offline DPO/GRPO tracked in [#822](https://github.com/goodmai/basalt/issues/822)); `DDP + ZeRO-2`, `DiLoCo` + `PowerSGD`, `ZB-H1` and `Expert-Parallel MoE` ship as internal research cores not yet wired to multi-Mac training.
- **Train while you serve, with a quality gate.** Time-sliced MCP `distill`, verified-only `train_experts`, `train-jepa`, and bit-for-bit rollback if held-out KL or perplexity regresses.

Details: [training commands](docs/commands.md) · [self-training, distillation and the quality gate](docs/research-tools.md#self-training-train_experts)

## Compose: declarative `basalt.yaml v2.2`, business governance & 117 hardware profiles

- **docker-compose, for models (`basalt.yaml v2.2`).** Local and cloud models, RAM deduplication planner, specialist profiles, `resident` / `on-demand` / `sequential` memory modes, `BusinessOrchestrator` 5-component routing, `LANTERN` semantic caching, `HITL` approval gate (`/v1/mcp/approvals`), and `LAAS-CNRS` neuro-symbolic knowledge core (`SymbolicKnowledgeGraph`) — in one declarative file ([#607](https://github.com/goodmai/basalt/pull/607), [#625](https://github.com/goodmai/basalt/pull/625), [#626](https://github.com/goodmai/basalt/pull/626)).
- **117 built-in profiles for every Mac (`16 GB` to `256 GB`).** Nine unified-memory tiers (`16gb`, `24gb`, `32-36gb`, `48gb`, `64gb`, `96gb`, `128gb`, `192gb`, `256gb`) × 13 workload archetypes launch in one command (`basalt compose up 24gb-voice-zonos`, [#528](https://github.com/goodmai/basalt/pull/528)).
- **Refuses what will not fit, changes live.** `basalt compose plan` sizes models from the Hub before download and refuses overflows; `compose diff` / `compose up` hot-reload diffs cleanly; `compose bench` runs declarative benchmark suites and exports leaderboard bundles ([#505](https://github.com/goodmai/basalt/pull/505)).
- **Local judges, calibrated routing & cloud budgets.** `OpenJev-Flash-9B-4bit` reaches 98.9% triage accuracy while cutting downstream LLM tokens by 77% ([#465](https://github.com/goodmai/basalt/pull/465)), temperature-scaled `CalibratedRouterGate` + `Gemini Decision 1` route hard queries cleanly within daily USD caps ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)), and perceived document/audio text never leaves your Mac by default.

Details: [compose reference and measurements](docs/compose.md) · [pipeline presets and memory modes](docs/pipelines.md) · [cloud decisions with Gemini](docs/cloud-decisions.md)

## Research: open the model up while it runs

- **Model X-Ray (Glass-Box), per-token attribution & Belnap epistemic gating.** `model_describe` (reporting `MACaQ` / `FlatQuant` / `LIRQuant` module manifests, [#630](https://github.com/goodmai/basalt/pull/630)), `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens` (with automatic Gemma BOS handling, [#630](https://github.com/goodmai/basalt/pull/630)), `/v1/xray/tokens` per-token logprobs & hallucination risk ([#613](https://github.com/goodmai/basalt/pull/613)), Monograph 3 `xray` (`glassbox`) explainability (**21 / 28** live across Waves 11–14: `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT faithfulness, `FIxLIP`, `CB-AE` concept control, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival`, plus `TensorTopologyScanner`; **28 / 28** with Wave 15 `#1203`/`#1204`, [#1175](https://github.com/goodmai/basalt/issues/1175)), `Score d'influence` head attribution ([#622](https://github.com/goodmai/basalt/pull/622)), Marchenko–Pastur spectra, four-valued Belnap `SIXTEEN_3` evidence states ([#500](https://github.com/goodmai/basalt/pull/500)), complex MVN phasor probes ([#509](https://github.com/goodmai/basalt/pull/509)), Fisher–Rao drift ([#503](https://github.com/goodmai/basalt/pull/503)), and OpenMetrics at `/api/v1/metrics` ([#458](https://github.com/goodmai/basalt/pull/458)).
- **Reversible surgery & mechanistic circuits.** With `serve --research-tools`: `intervene` (including conditional ablation, GQA group patching, cognitive nullspace & anti-steering guard, [#600](https://github.com/goodmai/basalt/pull/600)), `MAO-SNMF` feature decomposition, `weights_delta`, live `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, and `introspect`. Every experiment is an undoable overlay with a TTL and journal; weights on disk are never modified.
- **Benchmarks that run the model's code.** A five-rung ladder ending in an Earth-to-Moon mission executes the model's own code against unseen inputs, and ARC-AGI runs under official pass@2 rules.

Details: [research tools](docs/research-tools.md) · [research foundations (95+ papers)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md) · [serve flags](docs/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass, one keystroke or one click away

- **A native SwiftUI app on a supervised engine.** Built for macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479)) in English and Russian ([#456](https://github.com/goodmai/basalt/pull/456)): 257 ms warm window, 0 idle wakeups, 7.4 ms p95 per streamed token in a 2,000-message transcript, and 40 ms `⌥Space` quick-ask overhead ([#463](https://github.com/goodmai/basalt/pull/463)).
- **Universal Converter UI, Hugging Face Hub & experimental Studio panels.** Convert models directly in `ConvertModelSheet` (QAT/audit toggles planned [#616](https://github.com/goodmai/basalt/issues/616)), browse/publish on Hugging Face with 10 Hz SSE telemetry & Xet downloads ([#587](https://github.com/goodmai/basalt/pull/587)), and preview the Video/Image Studio UI (backed by scaffolds today, real-weight generation tracked in [#824](https://github.com/goodmai/basalt/issues/824)).
- **Compose Profiles (`⌥⌘C`), local voice & `basalt://` 1-click launch.** Auto-recommends top profiles for your Mac's RAM tier (`16–256 GB`, [#528](https://github.com/goodmai/basalt/pull/528)), runs real-weight voice via Apple `SpeechAnalyzer` + `ZONOS3-Mini`, `Kokoro-82M`, and `F5-TTS v1` (other TTS/duplex backends are scaffolds: [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)), and handles `basalt://run?model=...` links, `⌥Space` quick ask, Shortcuts, Spotlight, and notarized `.dmg` packaging.


**Basalt.app: Compose running on the engine and the chat with its inspector** (macOS 27 Liquid Glass, dark & light):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose profile active on the engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat with the inspector open" width="49%"></picture></p>

Details: [Basalt for Mac](docs/mac-app.md)

---

## Quick start

Requirements: macOS 27+, Xcode 27.0+ / Swift 6.4 with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`), Apple Silicon M1–M4, 2–38 GB of disk depending on the model. Full steps, building from source and the `./basalt-claude` launcher are in [docs/install.md](docs/install.md).

**No Xcode, no build — run the prebuilt Apple Silicon binary in two lines** (macOS 27+, Apple Silicon; `mlx.metallib` ships inside the archive; the first run downloads the 12 GB model, use `goodmai/gemma-4-12B-it-qat-4bit` for a lighter start):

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

Stream a 37.7 GB MoE model on a 24 GB Mac, or run a full multi-model compose system:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

The Mac app, from a checkout (registers `basalt://` 1-click links automatically on first open):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

Local 4B–12B models are not a drop-in replacement for a frontier model — they are for private, offline, zero-cost agentic work and for hybrid local/cloud systems. `basalt fit` tells you what your machine can actually run. The model table lists what *broke* too.

**Star it** if you want more MLX-native tooling in Swift, and open an issue with your Mac and your tok/s — [PRs adding a row to the benchmark table](docs/benchmarks.md#benchmarks) are welcome.

---

## Documentation

> Translated documentation is available under `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Topic | Doc |
|---|---|
| Install, requirements, build from source, `./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI commands, `serve` flags, prompt cache, CacheBlend, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: security, model management, OpenAI, Anthropic, images, SSE, OpenMetrics, Swagger | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDKs, MCP for Claude Desktop and Cursor | [docs/integrations.md](docs/integrations.md) |
| Verified models, `goodmai` Hub stack and downloading | [docs/models.md](docs/models.md) |
| Features at a glance, benchmark ladder, ARC-AGI, provenance | [docs/benchmarks.md](docs/benchmarks.md) |
| Pipeline presets and memory modes | [docs/pipelines.md](docs/pipelines.md) |
| Cloud decisions: Gemini Decision 1, multimodal media, the calibration teacher | [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| `basalt compose` reference and measurements | [docs/compose.md](docs/compose.md) |
| Basalt for Mac & `basalt://` deep links | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetry, experiments, self-training, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Mathematical & scientific research foundations (85+ papers & acknowledgements) | [docs/research-foundations.md](docs/research-foundations.md) |
| Project structure, architecture notes, scripts, dependencies | [docs/architecture.md](docs/architecture.md) |
| Architecture patterns and modules (Russian) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| Cloud: OpenRouter setup, cost optimization, model comparison | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Working on basalt with AI agents | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| Roadmap, privacy policy | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Research notes on agent CLIs, checklists, specs (Russian) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| Contributing, changelog | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## License

[MIT](LICENSE) © 2026 goodmai

Model weights are **not** covered by this license — each model on HuggingFace carries its own terms.
