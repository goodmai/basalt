<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — 이제 당신의 Mac이 AI 연구실입니다.

> Apple Silicon에서 오픈 웨이트 LLM, 뉴럴 TTS, ASR, OCR 및 비전 모델(및 이미지/비디오/TTS 스캐폴드)을 서빙, 학습, 양자화, 구성(compose)하고 내부까지 분석하세요. 단일 Swift 6.4 바이너리가 **OpenAI API, Anthropic API, MCP**를 모두 지원하며, 그 위에 네이티브 macOS 27 Liquid Glass 앱이 올라갑니다. 런타임 Python 불필요. 요청하지 않는 한 클라우드 통신 없음.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · **한국어** · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **단행본:** [신경망 아키텍처의 진화, 1958–2027](docs/monograph/README.md) (저자 Aleksei Boklag, 유엔 6개 공용어) · **문제집:** basalt가 이미 실행하는 내용 체크리스트 [#816](https://github.com/goodmai/basalt/issues/816)

📖 **단행본 2:** [대규모 신경망 미세 조정(Fine-Tuning) 기법의 연대기적 진화, 2018–2027](docs/monograph/README.md) (저자 Aleksei Boklag, 유엔 6개 공용어) · **문제집:** basalt가 이미 실행하는 내용 체크리스트 [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **단행본 3:** [가법 모델과 특성 상호작용: 머신러닝 해석 가능성, 2006–2027](docs/monograph/README.md) (저자 Aleksei Boklag, 유엔 6개 공용어) · **문제집:** basalt가 이미 실행하는 내용 체크리스트 [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.16.0](https://img.shields.io/badge/release-v0.16.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.16.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/ko/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/ko/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/ko/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/ko/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Open models basalt runs: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Apple Silicon에서 오픈 웨이트 모델을 실행합니다. 여기서 로짓 검증 완료: Gemma 4, Qwen3.8, LFM2.5(아래 표 참조); <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>에서 측정 및 패키징: Ornith, Bonsai, Qwen3.6-35B-A3B, DeepSeek-OCR-2, OpenJev, Laya(<a href="docs/i18n/ko/models.md#verified-models">모델 표</a> 참조); gpt-oss 및 Llama는 MLX 호환. 로고는 각 소유자의 상표이며 호환성 표시 목적으로만 사용됩니다. Anthropic 모델은 클로즈드 웨이트이므로 포함되지 않으며, Claude Code가 로컬 모델과 통신할 수 있도록 Anthropic <i>API</i>를 지원합니다.</sub></p>

**하나의 저장소에 담긴 다섯 가지 도구:** 기존 도구들이 바로 연결되는 로컬 추론 서버, LoRA 증류 및 양자화 후 튜닝, 멀티 모델 시스템을 위한 docker-compose, 모델 내부를 실시간으로 들여다보는 Model X-Ray (Glass-Box) 현미경, 그리고 단축키 한 번으로 이 모든 것을 여는 네이티브 Mac 앱.

**추론 경로의 모든 변경마다 참조 로짓과 대조 검증:** [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift)가 기록된 프롬프트를 재생하며 greedy 토큰이나 로짓이 달라지면 실패합니다. qwen3, qwen3_5, gemma4, lfm2, nemotron_h(dense 및 MoE) 패밀리별 참조 로짓은 [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits)에 있습니다.

| 골든 검증 모델 | 아키텍처 계열 | 픽스처 |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering, MoE (128 전문가, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) 원클릭 실행 (검증된 모델 65종 이상)

[`goodmai`](https://huggingface.co/goodmai)의 모든 모델 카드에는 **Run with Basalt** 버튼([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en))이 포함되어 있으며, `basalt://run?model=...` 링크로 `Basalt.app`을 열거나 정확한 `basalt serve` / `basalt compose` CLI 명령을 출력합니다:

24–64 GB Mac용 **추천 모델**입니다. 전체 목록은 표 아래 접이식 블록에 있습니다.

| 모델 / 스택 | 역할 및 24 GB Mac 메모리 점유 | 실행 |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 일상 채팅, 비전 & 오디오 입력 (~7.6 GB, Ladder 4/5 + Lunar 6/6); `google/gemma-4-12B-it-assistant`와 함께 `--mtp` 사용 시 디코딩 ≈1.7× ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), 골든 검증 완료 (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac용 31B dense PV-MACaQ 3.2 bpw (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); BF16 대비 KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); BF16 대비 KL 0.057 (일반 3-bit는 0.095) ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, `#628` switch WHT로 64–75 tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 37.7 GB 35B MoE를 SSD에서 8.77 tok/s, 0 swap으로 스트리밍 | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary를 7.4 GB에 적재, `--mtp`로 27.1 tok/s | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B 하이브리드 conv + attention MoE, 골든 검증 완료 (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ko/compose.md#bundled-hardware-tiered-profiles-526) | 추천 24 GB Compose 스택 (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 연결 완료 [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>전체 목록 (모델 16개 + Compose 스택 1개)</summary>

| 모델 / 스택 | 역할 및 24 GB Mac 메모리 점유 | 실행 |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 일상 채팅, 비전 & 오디오 입력 (~7.6 GB, Ladder 4/5 + Lunar 6/6); `google/gemma-4-12B-it-assistant`와 함께 `--mtp` 사용 시 디코딩 ≈1.7× ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), 골든 검증 완료 (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac용 31B dense PV-MACaQ 3.2 bpw (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); BF16 대비 KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); BF16 대비 KL 0.057 (일반 3-bit는 0.095) ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, `#628` switch WHT로 64–75 tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw 트렐리스 (10.0 GB, 16k PPL 4.621) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO 네이티브 i-quant (11.8 GB, PPL 4.17, System One 300/300) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 37.7 GB 35B MoE를 SSD에서 8.77 tok/s, 0 swap으로 스트리밍 | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary를 7.4 GB에 적재, `--mtp`로 27.1 tok/s | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B 하이브리드 conv + attention MoE, 골든 검증 완료 (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **신규** · 1.7B 하이브리드 conv + full + sliding-window attention (`lfm3`), `enable_thinking`으로 thinking 전환; 156–170 tok/s, GPU 최대 1.16 GB ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **신규** · 2B 비전-언어 모델 (`lfm3_vl`), 138–157 tok/s, GPU 피크 1.72 GB, OCR 검증됨 ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=ko) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 43개 언어 지원 44.1 kHz 뉴럴 TTS (2.24 GB, RTF 0.23–0.26) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | 공식 768 타일링 비전 인코더 OCR (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B 로컬 System One 판단기 (정확도 98.9%, LLM 토큰 −77%) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ko/compose.md#bundled-hardware-tiered-profiles-526) | 추천 24 GB Compose 스택 (Chat + ZONOS3 TTS; Kokoro-82M & F5-TTS v1 연결 완료 [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### v0.16.0 새로운 기능 ([변경 기록](CHANGELOG.md))

- **Raon-1 Boost, MACaQ `e-means` 및 양자화 품질 스위트.** 융합 MLA/RDA/SiTU 커널로 `Raon-1-nano-mlx` `63.39 → 94.44` tok/s(**+49.0%**), `Raon-1-mini-mlx` `38.86 → 46.56` tok/s(**+19.8%**, `--speculative-lookup` 적용 시 `47.19` tok/s, [#1112](https://github.com/goodmai/basalt/issues/1112)); `macaq-lv:4:64`는 `affine:4:64` 대비 KLD **3.21×** 감소([#929](https://github.com/goodmai/basalt/issues/929)); `.bqrf` `basalt quality reference|score`로 가중치 및 KV 정밀도 평가([#958](https://github.com/goodmai/basalt/issues/958)).
- **실제 가중치 TTS, Sage-A1.5, YaRN 및 결정적 MoE 캐시.** `Kokoro-82M-bf16`(**`RTF 0.034–0.062`**, Whisper `large-v3-turbo` 기준 **`0.000` WER**), `CosyVoice 3`, `F5-TTS` 엄격 로딩([#821](https://github.com/goodmai/basalt/issues/821)); `Sage-A1.5` MoE `50.5` tok/s + `verification`([#980](https://github.com/goodmai/basalt/issues/980)); Qwen 3.8용 `--rope-yarn 2`(`524K`) 및 Gemma 4 폴백([#729](https://github.com/goodmai/basalt/issues/729)); 결정적 MoE 캐시(`10.50 GiB`, `96.0%` 적중률) + `--expert-profile`([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **Self-Rewriting v3, BasaltWSC Mode A/B, BasaltDKE 및 Platonic Reasoning.** `gemma-4-12B` 및 `Qwen3.8-27B`에서 파서 오류 0으로 `basalt selfedit` 통과([#1070](https://github.com/goodmai/basalt/issues/1070)); Tier-1 `.bwst` 투기적 디코딩 및 Mode B 어댑터([#1036](https://github.com/goodmai/basalt/issues/1036)–[#1038](https://github.com/goodmai/basalt/issues/1038)); `basalt dke` 대칭 PPL 편차 `0.0000`([#1033](https://github.com/goodmai/basalt/issues/1033)); Ridge-Procrustes 브리지(`basalt platonic`, [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **미학습 토큰 복구, CoT 모니터링 및 Evolve 1–4.** `audit-vocab`/`heal-vocab`([#981](https://github.com/goodmai/basalt/issues/981)), `basalt bench monitorability`([#928](https://github.com/goodmai/basalt/issues/928)), `integrations/evolution/`, 영수증, `/v1/compose/plan`, Shared-KV 벤치마크, L2/L3 에스컬레이션([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **모노그래프 2 전체 학습 웨이브 및 자가 감사 1–3라운드 + Gate C.** STE QAT/QAD/QARL, LoftQ/QA-LoRA/QPiSSA/IR-QLoRA, GaLore/Q-GaLore, ZeRO-2/DiLoCo/GEPA, RLVR(RLOO/GDPO), PPO-ptx, Edge0-120B/145B, `cr.hf.co` OCI 컨테이너 및 120+ 감사 수정([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ 및 융합 커널.** `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`(`qwen4_moe`, 24 GB Mac에서 `16.15 GB` 활성)가 융합 Qwen4 Metal 프리미티브, 희소 MoE 라우터, `NR=4` `MACaQFusedMatmul`([#1232](https://github.com/goodmai/basalt/pull/1232))을 통해 **`34.27` tok/s** 디코딩(`128.95` tok/s 프리필, TTFT `0.359 s`, 비유한 상태 `0`, [#1205](https://github.com/goodmai/basalt/issues/1205))을 달성했습니다.
- **모노그래프 3(`#1175`) 웨이브 11–14 + BSL-101(`#1217`) 및 웨이브 15 로드맵.** 부록 C의 **21 / 28** 기법이 `basalt xray`(`glassbox`), `basalt models circuit`, `basalt models train --data-valuation`, `basalt verify`(`FP64 BPB_canon`), MCP, REST(`/v1/xray/*`, `/v1/explain/*`)에 적용되었습니다: `Auto-Rubric`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT 충실도, `FIxLIP`, `CB-AE` 개념 제어, `Data Shapley`, `TensorTopologyScanner`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival`; 웨이브 15 표형 GAM(`#1203`/`#1204`) 완료 시 **28 / 28**을 달성합니다.
---

## 추론: 40B MoE 67 tok/s, 27B를 7.4 GB에, 37.7 GB MoE를 스왑 없이 — 익숙한 API 그대로

- **한 줄로 내 GPU에서 Claude Code 실행.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — 실제 API 키는 건드리지 않습니다. OpenAI SDK, OpenCode, Continue, Cline, aider는 OpenAI API로, Claude Desktop과 Cursor는 MCP로 연결됩니다(도구/그룹별 `--mcp-enable` / `--mcp-disable`, [#488](https://github.com/goodmai/basalt/pull/488)).
- **노트북에서 빠른 속도.** M4 Pro 24 GB 기준: Recursive `Flint-40B-A2.5B`(`oQ3e`) 17.61 GB에서 67.02 tok/s ([#522](https://github.com/goodmai/basalt/pull/522)); `Ornith-1.5-35B-A3B-MACaQ-3bit`는 단일 패스 `MACaQSwitchLinear` WHT + `gatherQuantizedMM` 커널로 14.6 GB에서 64–75 tok/s(MoE 커널 `3.41×` 가속, Gemma 4 26B-A4B 종단간 `+82%`, [#628](https://github.com/goodmai/basalt/pull/628)); `Qwen3.5-9B-PV-MACaQ-4bit`는 `43.2 tok/s` p50(8-bit 대비 속도 `+52%`, RAM `−33%`)과 정확한 `4/5` Ladder 동등성; `Gemma-4-31B-it-PV-MACaQ-3.2bpw`는 4-bit가 OOM 나는 24 GB Mac에서 31B dense를 `15.1 GB`에 실행(`14.1 tok/s`, Ladder `4/5` + Lunar `4/6`); Qwen3-4B 78–89 tok/s; Ternary Bonsai 2 27B는 7.4 GB에서 20.9–21.5 tok/s, MTP 헤드로 27.1 tok/s, 코드 편집 시 prompt lookup으로 31–38 tok/s ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)); `.gguf` GSQ-RCO / `i-quant` 체크포인트는 커스텀 Metal 커널에서 직접 실행됩니다 ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **RAM보다 큰 모델도 스왑 0으로.** `Qwen3.6-35B-A3B-8bit`(37.7 GB)를 배치 POSIX AIO와 `LIO_NOWAIT` 다음 레이어 SSD 익스퍼트 프리페치(`--expert-streaming`, [#477](https://github.com/goodmai/basalt/pull/477), [#478](https://github.com/goodmai/basalt/pull/478), [#516](https://github.com/goodmai/basalt/pull/516))로 24 GB Mac에서 스왑 0, 8.77 tok/s로 디코딩하며, UMA 인식 L0/L1/L2 계층형 KV 캐싱(`TieredKVHierarchyCore`)과 적응형 이기종 플래닝을 지원합니다 ([#627](https://github.com/goodmai/basalt/pull/627)).
- **투기적 및 실험적 디코딩.** Prompt lookup은 greedy 출력을 바꾸지 않고 코드 편집에서 1.84–2.66×(Bonsai 2 27B, [#239](https://github.com/goodmai/basalt/pull/239)), 3.45–3.62×(Gemma 4 12B, [#265](https://github.com/goodmai/basalt/pull/265)) 가속을 제공합니다; `--mtp`는 Bonsai 2와 Inkling 2에서 동작하고, `--experimental-smallm-kernel`은 `M=4..8` 검증 윈도우를 가속하며([#208](https://github.com/goodmai/basalt/issues/208)), `--experimental-dllm`은 `llada`에서 Fast-dLLM을 실행([#819](https://github.com/goodmai/basalt/issues/819)), `--experimental-loop-exit`는 루프 모델의 조기 종료를 수행합니다([#820](https://github.com/goodmai/basalt/issues/820)). `SpecTr` OT + `Residual Race`, `EAGLE-3`, `DiffuCD`는 내부 연구 커널(`serve` 미연결)이며 `--experimental-dflash`는 연결 전까지 CLI에서 거부됩니다([#574](https://github.com/goodmai/basalt/issues/574)).
- **다음 턴은 새 토큰 비용만 지불.** 하이브리드 모델까지 지원하는 프리픽스 트리 프롬프트 캐시: 12.6k 토큰 에이전트 프롬프트가 있는 Ornith-1.5-9B에서 두 번째 턴은 약 36초 대신 약 1초가 걸립니다 ([#82](https://github.com/goodmai/basalt/pull/82)).
- **더 적은 메모리로 긴 컨텍스트.** 정확한 구간 기반 KV 양자화(`4|8|k8v4`, `KVarN` 2D 밸런싱, 비편향 1-bit `QJL`, `ChanMix`/`ThinKV`, 크로스 링구얼 `HeadKV` RBO 전이, 센트로이드 `RQ-KV`, `turbo3|turbo4|turbo8v4`, `polar4` RoPE 페어 키, [#472](https://github.com/goodmai/basalt/pull/472), [#590](https://github.com/goodmai/basalt/pull/590), [#602](https://github.com/goodmai/basalt/pull/602)): Qwen3-4B에서 16k 프롬프트 피크 메모리가 3.11 GB에서 1.03 GB로 줄어듭니다 ([#159](https://github.com/goodmai/basalt/pull/159)).
- **뉴럴 TTS, ASR, OCR 및 비전 — 이미지/비디오/TTS 스캐폴드 포함.** 실제 가중치로 검증된 백엔드: `Zyphra/ZONOS3-Mini-hf`(44.1 kHz, 43개 언어, 2.24 GB, RTF 0.228–0.263, [#527](https://github.com/goodmai/basalt/pull/527)), `Nemotron Transcribe` / Apple `SpeechAnalyzer`(`--speech-analyzer`), `DeepSeek-OCR-2`([#476](https://github.com/goodmai/basalt/pull/476)), 비전 VLM(Gemma 4, Qwen3.5). Video Studio(`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`), 이미지/음악 생성기(`FLUX.3`, `Z-Image-Turbo`, `SeedVR2`, `ACE-Step 1.5`, `Iris-3B`, `SANA-1.5`) 및 기타 TTS/음성 백엔드(`Kokoro-82M`, `Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS`, `LFM2.5-Audio`)는 현재 **스캐폴드(scaffold)**(고정 시드·부분 텐서 일치)로 제공되며 실제 가중치 작업은 [#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#818](https://github.com/goodmai/basalt/issues/818), [#826](https://github.com/goodmai/basalt/issues/826)에서 추적합니다.
- **완전한 로컬 스택 + Swift SDK.** 도구 호출, JSON 스키마·정규식·문법 제약 출력(XGrammar), Meta `Muse-Glimmer-30B` ([#534](https://github.com/goodmai/basalt/pull/534)), `Ripple-65B`, `Nemotron-3.5-Lightning` ([#522](https://github.com/goodmai/basalt/pull/522)), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), `/v1/embeddings`, `/v1/rerank`, `BasaltFoundationModels` Swift SDK ([#606](https://github.com/goodmai/basalt/pull/606)), `swift-huggingface` Xet 다운로드 ([#587](https://github.com/goodmai/basalt/pull/587)), 요청별 LoRA/PHM/OFT 어댑터 선택, LAN 우선 클라우드 폴백 계층을 지원합니다 ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-bit로 27B가 24 GB에서 빠르게 동작.** `Qwen3.8-27B-PV-MACaQ-3bit`는 M4 Pro 11.5–12.4 GB에서 15.6–16.7 tok/s로 공식 Ladder 5/5(`lunar` 6/6 포함)를 통과합니다(기본 4-bit는 4/5, 15.3 GB, 11.6 tok/s). `--speculative-lookup`은 비전 타워가 포함된 Qwen3.5/3.8 체크포인트에서도 동작하며, `--kv-bits kvarn|kvarn-qjl`(2-bit KV)과 `--attention-backend moba`가 `basalt serve`에 연결되어 4k passkey를 통과합니다 ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)). 체크포인트: [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX), [`goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX).

자세히 보기: [REST API](docs/i18n/ko/rest-api.md) · [연동 가이드](docs/i18n/ko/integrations.md) · [명령어 및 플래그](docs/i18n/ko/commands.md) · [모델](docs/i18n/ko/models.md) · [벤치마크](docs/i18n/ko/benchmarks.md)

## 학습 및 양자화: 범용 any-to-any 변환기, PV-MACaQ 및 LoRA/PHM/OFT

- **범용 any-to-any 양자화 변환기 (`basalt models convert`).** `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ`(`affine` / `mxfp4` / `moe` 2.8 bpw 라우터 가중 Hessian, [#537](https://github.com/goodmai/basalt/pull/537), [#599](https://github.com/goodmai/basalt/pull/599)), `FlatQuant` & `LIRQuant` ([#588](https://github.com/goodmai/basalt/pull/588), [#594](https://github.com/goodmai/basalt/pull/594)), `SINQ` / `A-SINQ` / `EAQuant` ([#561](https://github.com/goodmai/basalt/pull/561)), `QTIP` (`2.0–3.0 bpw`, [#494](https://github.com/goodmai/basalt/pull/494)), `GSQ-RCO`, `.gguf` i-quants & `MACaQ-R`을 CLI, REST `/v1/models/convert*`, macOS `ConvertModelSheet`에서 동일하게 지원합니다 ([#546](https://github.com/goodmai/basalt/issues/546)). `QuIP# E8P`(`E8PLinear`), `TurboBoA` Babai–LLL 및 `SVD-LLM V2` / `OptimalBrainRestoration`은 `--to`에 아직 노출되지 않은 내부 모듈이며, `--qat-refine`(`QAT STE`) 및 `--audit`(`QuantizationAuditCore`)은 변환기 미연결 상태입니다 ([#616](https://github.com/goodmai/basalt/issues/616)).
- **양자화 후 PV-Tuning 및 PV-MACaQ.** `basalt models convert --to macaq:affine:4:64 --pv-tune`은 Walsh–Hadamard 블록 위에서 연속 스케일/바이어스 업데이트와 이산 Hessian 플립 정제를 번갈아 수행합니다: `Qwen3.5-9B`에서 `8-bit → 4-bit PV-MACaQ`는 RAM을 33% 절감(`9.97 → 6.68 GB`)하고 디코딩을 `+52%` 가속(`27.3 → 41.6 tok/s`, p50 `43.2`)하면서도 `4/5` Ladder 동등성(`valKL = 0.0044`)을 유지합니다 ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **증류, 사후 학습 및 클러스터 보정.** `basalt models distill`과 `basalt models train`(SFT)이 `lora`, `phm`, `oft` 어댑터(선택적 `--quantized-base-bits` `LR/40`, [#501](https://github.com/goodmai/basalt/pull/501), [#508](https://github.com/goodmai/basalt/pull/508))를 학습하고, 온라인 `ADPO`가 엔진 내에서 동작하며, `basalt cluster` + `--cluster-peers`가 멀티 Mac 분산 보정을 연결합니다 ([#565](https://github.com/goodmai/basalt/issues/565)). `--dpo-pairs`(`SFT → DPO`)와 `--adalora-target-rank`는 현재 `models train`에서 거부되며(오프라인 DPO/GRPO는 [#822](https://github.com/goodmai/basalt/issues/822)), `DDP + ZeRO-2`, `DiLoCo` + `PowerSGD`, `ZB-H1`, `Expert-Parallel MoE`는 멀티 Mac 학습에 미연결된 내부 연구 코어입니다.
- **품질 게이트와 함께 서빙 중 학습.** 타임슬라이스 MCP `distill`, 검증 전용 `train_experts`, `train-jepa`, 그리고 홀드아웃 KL 또는 perplexity 회귀 시 비트 단위 롤백을 제공합니다.

자세히 보기: [학습 명령어](docs/i18n/ko/commands.md) · [자가 학습, 증류 및 품질 게이트](docs/i18n/ko/research-tools.md#self-training-train_experts)

## Compose: 선언형 `basalt.yaml v2.2`, 거버넌스 및 117개 하드웨어 프로필

- **모델을 위한 docker-compose (`basalt.yaml v2.2`).** 로컬 및 클라우드 모델, RAM 중복 제거 플래너, 전문가 프로필, `resident` / `on-demand` / `sequential` 메모리 모드, `BusinessOrchestrator` 5요소 라우팅, `LANTERN` 시맨틱 캐싱, `HITL` 승인 게이트(`/v1/mcp/approvals`), `LAAS-CNRS` 뉴로-심볼릭 지식 코어(`SymbolicKnowledgeGraph`)를 하나의 선언형 파일로 정의합니다 ([#607](https://github.com/goodmai/basalt/pull/607), [#625](https://github.com/goodmai/basalt/pull/625), [#626](https://github.com/goodmai/basalt/pull/626)).
- **모든 Mac(`16 GB`~`256 GB`)을 위한 117개 내장 프로필.** 9개 통합 메모리 티어 × 13개 워크로드 아키타입을 한 줄로 실행합니다 (`basalt compose up 24gb-voice-zonos`, [#528](https://github.com/goodmai/basalt/pull/528)).
- **적재 불가능한 구성은 사전 거부, 변경은 라이브 반영.** `basalt compose plan`은 다운로드 전 Hub에서 크기를 계산해 오버플로를 차단하며, `compose diff` / `compose up`이 무중단 리로드를 수행하고, `compose bench`가 선언형 벤치마크 스위트를 실행합니다 ([#505](https://github.com/goodmai/basalt/pull/505)).
- **로컬 판별기, 보정된 라우팅 및 클라우드 예산 제한.** `OpenJev-Flash-9B-4bit`는 다운스트림 LLM 토큰을 77% 절감하면서 98.9% 분류 정확도를 달성하고 ([#465](https://github.com/goodmai/basalt/pull/465)), `CalibratedRouterGate` + `Gemini Decision 1`이 일일 USD 예산 내에서 어려운 질의만 라우팅합니다 ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)).

자세히 보기: [compose 레퍼런스 및 측정](docs/i18n/ko/compose.md) · [파이프라인 프리셋 및 메모리 모드](docs/i18n/ko/pipelines.md) · [Gemini 클라우드 의사결정](docs/i18n/ko/cloud-decisions.md)

## 연구 도구: 실행 중인 모델을 열어 내부까지 분석

- **Model X-Ray (Glass-Box), 토큰별 기여도 및 Belnap 인식론적 게이팅.** `model_describe` ([#630](https://github.com/goodmai/basalt/pull/630)), `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `/v1/xray/tokens` 토큰별 logprobs 및 환각 위험 ([#613](https://github.com/goodmai/basalt/pull/613)), 모노그래프 3 `xray`(`glassbox`) 설명 가능성(웨이브 11–14 기준 **21 / 28**: `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT 충실도, `FIxLIP`, `CB-AE`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival`, `TensorTopologyScanner`; 웨이브 15 `#1203`/`#1204`로 **28 / 28**, [#1175](https://github.com/goodmai/basalt/issues/1175)), `Score d'influence` 헤드 기여도 ([#622](https://github.com/goodmai/basalt/pull/622)), Marchenko–Pastur 스펙트럼, 4치 Belnap `SIXTEEN_3` 증거 상태 ([#500](https://github.com/goodmai/basalt/pull/500)), 복소 MVN 페이저 프로브 ([#509](https://github.com/goodmai/basalt/pull/509)), Fisher–Rao 드리프트 ([#503](https://github.com/goodmai/basalt/pull/503)), `/api/v1/metrics` OpenMetrics ([#458](https://github.com/goodmai/basalt/pull/458)).
- **가역적 모델 수술 및 메커니즘 회로 분석.** `serve --research-tools`로 `intervene` ([#600](https://github.com/goodmai/basalt/pull/600)), `MAO-SNMF`, `weights_delta`, 라이브 `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, `introspect`를 실행합니다. 모든 실험은 TTL과 저널이 있는 되돌리기 가능한 오버레이이며 디스크의 가중치는 절대 수정되지 않습니다.
- **모델이 작성한 코드를 직접 실행하는 벤치마크.** 지구-달 임무까지 이어지는 5단계 Ladder가 보이지 않는 입력으로 모델 코드를 실행하며, ARC-AGI는 공식 pass@2 규칙으로 평가합니다.

자세히 보기: [연구 도구](docs/i18n/ko/research-tools.md) · [연구 기반 (논문 95편+)](docs/i18n/ko/research-foundations.md) · [벤치마크](docs/i18n/ko/benchmarks.md) · [serve 플래그](docs/i18n/ko/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass, 단축키 또는 클릭 한 번으로

- **관리형 엔진 위의 네이티브 SwiftUI 앱.** macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479))용으로 설계되었으며 영어·러시아어를 지원합니다 ([#456](https://github.com/goodmai/basalt/pull/456)): 257 ms 웜 윈도우, 유휴 웨이크업 0, 2,000개 메시지 대화에서 스트리밍 토큰당 p95 7.4 ms, `⌥Space` 퀵 질문 오버헤드 40 ms ([#463](https://github.com/goodmai/basalt/pull/463)).
- **범용 변환기 UI, Hugging Face Hub 및 실험적 Studio 패널.** `ConvertModelSheet`에서 모델을 직접 변환하고(QAT/감사 토글은 계획됨 [#616](https://github.com/goodmai/basalt/issues/616)), 10 Hz SSE 텔레메트리 및 Xet 다운로드로 Hugging Face를 탐색·배포하며([#587](https://github.com/goodmai/basalt/pull/587)), Video/Image Studio UI를 미리 볼 수 있습니다(현재 스캐폴드 기반; 실제 가중치 생성은 [#824](https://github.com/goodmai/basalt/issues/824)).
- **Compose 프로필 (`⌥⌘C`), 로컬 음성 및 `basalt://` 원클릭 실행.** Mac RAM 티어(`16–256 GB`, [#528](https://github.com/goodmai/basalt/pull/528))에 맞는 최적 프로필을 자동 추천하고, Apple `SpeechAnalyzer` + `ZONOS3-Mini`로 실제 가중치 로컬 음성을 실행하며(기타 TTS/전이중 백엔드는 스캐폴드: [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)), `basalt://run?model=...`, `⌥Space`, 단축어, Spotlight, 공증 `.dmg`를 지원합니다.

**Basalt.app: 엔진에서 실행 중인 Compose와 인스펙터가 열린 채팅 화면** (macOS 27 Liquid Glass, 다크 & 라이트):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose profile active on the engine" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat with the inspector open" width="49%"></picture></p>

자세히 보기: [Basalt for Mac](docs/i18n/ko/mac-app.md)

---

## 빠른 시작

요구 사항: macOS 27+, Xcode 27.0+ / Swift 6.4 및 Metal 툴체인(`xcodebuild -downloadComponent MetalToolchain`), Apple Silicon M1–M4, 모델에 따라 디스크 공간 2–38 GB. 전체 단계와 소스 빌드, `./basalt-claude` 런처는 [docs/i18n/ko/install.md](docs/i18n/ko/install.md)를 참조하세요.

**Xcode·빌드 없이 두 줄로 사전 빌드 Apple Silicon 바이너리 실행** (macOS 27+, Apple Silicon; `mlx.metallib` 포함; 첫 실행 시 12 GB 모델 다운로드, 가볍게 시작하려면 `goodmai/gemma-4-12B-it-qat-4bit` 사용):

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

24 GB Mac에서 37.7 GB MoE 모델을 스트리밍하거나 전체 멀티 모델 compose 시스템을 실행하세요:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

소스 체크아웃에서 Mac 앱 빌드(최초 실행 시 `basalt://` 원클릭 링크 자동 등록):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

로컬 4B–12B 모델은 프런티어 모델의 완전한 대체재가 아니라, 프라이빗·오프라인·비용 0 에이전트 작업과 하이브리드 로컬/클라우드 시스템을 위한 것입니다. `basalt fit`으로 현재 Mac에서 실제로 실행 가능한 모델을 확인할 수 있습니다.

Swift 기반 MLX 네이티브 도구를 응원하신다면 **Star**를 눌러주시고, 사용 중인 Mac과 tok/s 측정 결과를 이슈나 [벤치마크 표 PR](docs/i18n/ko/benchmarks.md#benchmarks)로 공유해 주세요.

---

## 문서

> 번역된 문서는 `docs/i18n/`에 있습니다: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| 주제 | 문서 |
|---|---|
| 설치, 요구 사항, 소스 빌드, `./basalt-claude` | [docs/i18n/ko/install.md](docs/i18n/ko/install.md) |
| CLI 명령어, `serve` 플래그, 프롬프트 캐시, CacheBlend, PV-Tuning | [docs/i18n/ko/commands.md](docs/i18n/ko/commands.md) |
| REST API: 보안, 모델 관리, OpenAI, Anthropic, 이미지, SSE, OpenMetrics, Swagger | [docs/i18n/ko/rest-api.md](docs/i18n/ko/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDK, Claude Desktop·Cursor용 MCP | [docs/i18n/ko/integrations.md](docs/i18n/ko/integrations.md) |
| 검증된 모델, `goodmai` Hub 스택 및 다운로드 | [docs/i18n/ko/models.md](docs/i18n/ko/models.md) |
| 기능 요약, 벤치마크 래더, ARC-AGI, 프로비넌스 | [docs/i18n/ko/benchmarks.md](docs/i18n/ko/benchmarks.md) |
| 파이프라인 프리셋 및 메모리 모드 | [docs/i18n/ko/pipelines.md](docs/i18n/ko/pipelines.md) |
| 클라우드 의사결정: Gemini Decision 1, 멀티모달 미디어, 보정 교사 | [docs/i18n/ko/cloud-decisions.md](docs/i18n/ko/cloud-decisions.md) |
| `basalt compose` 레퍼런스 및 측정 | [docs/i18n/ko/compose.md](docs/i18n/ko/compose.md) |
| Basalt for Mac 및 `basalt://` 딥링크 | [docs/i18n/ko/mac-app.md](docs/i18n/ko/mac-app.md) |
| Model X-Ray (Glass-Box), 텔레메트리, 실험, 자가 학습, 증류 | [docs/i18n/ko/research-tools.md](docs/i18n/ko/research-tools.md) |
| 수학적·과학적 연구 기반 (논문 85편+ 및 감사의 글) | [docs/i18n/ko/research-foundations.md](docs/i18n/ko/research-foundations.md) |
| 프로젝트 구조, 아키텍처 노트, 스크립트, 의존성 | [docs/i18n/ko/architecture.md](docs/i18n/ko/architecture.md) |
| 아키텍처 패턴 및 모듈 (러시아어) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| 클라우드: OpenRouter 설정, 비용 최적화, 모델 비교 | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| AI 에이전트와 함께 basalt 작업하기 | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| 로드맵, 개인정보 처리방침 | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| 에이전트 CLI 연구 노트, 체크리스트, 스펙 (러시아어) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| 기여 가이드, 변경 이력 | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## 라이선스

[MIT](LICENSE) © 2026 goodmai

모델 가중치는 이 라이선스에 포함되지 **않으며**, HuggingFace의 각 모델에는 자체 라이선스 조건이 적용됩니다.
