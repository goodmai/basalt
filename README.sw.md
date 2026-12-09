<p align="center"><img src="images/logo.svg" alt="nembo ya basalt" width="128"></p>

# basalt — Mac yako sasa ni maabara ya AI.

> Endesha, fanya mafunzo, fanya quantize, unda mifumo ya miundo mingi na chunguza kwa undani LLMs huria, neural TTS, ASR, OCR na miundo ya maono (pamoja na scaffolds za picha/video/TTS) kwenye Apple Silicon. Faili moja ya Swift 6.4 inazungumza **OpenAI API, Anthropic API na MCP**, ikiwa na programu asili ya macOS 27 Liquid Glass juu yake. Hakuna Python wakati wa utekelezaji. Hakuna wingu isipokuwa ukiliomba.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · **Kiswahili** · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **Monografu 1:** [Mageuzi ya usanifu wa mitandao ya neva, 1958–2027](docs/monograph/README.md) na Aleksei Boklag, katika lugha sita za Umoja wa Mataifa · **kitabu cha mazoezi:** kile ambacho `basalt` tayari inaendesha, orodha [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografu 2:** [Mageuzi ya mbinu za fine-tuning ya mitandao mikubwa ya neva, 2018–2027](docs/monograph/README.md) na Aleksei Boklag, katika lugha sita za Umoja wa Mataifa · **kitabu cha mazoezi:** kile ambacho `basalt` tayari inaendesha, orodha [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografu 3:** [Uelewekaji kupitia mwingiliano wa sifa na miundo ya nyongeza, 2006–2027](docs/monograph/README.md) na Aleksei Boklag, katika lugha sita za Umoja wa Mataifa · **kitabu cha mazoezi:** kile ambacho `basalt` tayari inaendesha, orodha [#1175](https://github.com/goodmai/basalt/issues/1175)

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

<p align="center"><img src="images/models-hive.svg" alt="Miundo huria inayowashwa na basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Huendesha miundo yenye uzito huria kwenye Apple Silicon. Imethibitishwa kwa logits hapa: Gemma 4, Qwen3.8 na LFM2.5 (jedwali hapa chini); imepimwa na kufungashwa katika <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>: Ornith, Bonsai, Qwen3.6-35B-A3B, DeepSeek-OCR-2, OpenJev na Laya (tazama <a href="docs/models.md#verified-models">jedwali la miundo</a>); gpt-oss na Llama zinatumika na MLX. Nembo ni alama za biashara za wamiliki wake, zinaonyeshwa kuthibitisha utangamano pekee. Miundo ya Anthropic ina uzito uliofungwa, hivyo haiko hapa; <i>API</i> ya Anthropic inaungwa mkono ili Claude Code iwasiliane na muundo wa ndani.</sub></p>

**Vitu vitano katika hazina moja:** seva ya inference ya ndani ambayo zana zako tayari zinaijua, LoRA distillation na urekebishaji baada ya quantization, mfumo wa docker-compose kwa miundo mingi, darubini hai ya Model X-Ray (Glass-Box) kuona kinachotokea ndani ya muundo, na programu asili ya Mac inayoweka yote kwa mkato mmoja wa kibodi.

**Inakaguliwa dhidi ya reference logits kwa kila badiliko** kwenye njia ya inference: [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) hurudia prompts zilizorekodiwa na kushindwa iwapo token ya greedy au logit itasogea. Reference logits za familia za `qwen3`, `qwen3_5`, `gemma4`, `lfm2` na `nemotron_h` (dense na MoE) zipo katika [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits).

| Muundo uliothibitishwa kwa Golden | Aina ya usanifu | Fixture |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering, MoE (wataalamu 128, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Uzinduzi kwa mbofyo mmoja kutoka [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) (miundo 65+ iliyothibitishwa)

Kila kadi ya muundo chini ya [`goodmai`](https://huggingface.co/goodmai) ina kitufe cha **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) kinachofungua `Basalt.app` kupitia `basalt://run?model=...` au kuchapisha amri kamili ya `basalt serve` / `basalt compose`:

**Chaguo bora** kwa Mac za 24–64 GB; orodha kamili iko kwenye sehemu inayokunjuka chini ya jedwali.

| Muundo / Mkusanyiko | Jukumu na matumizi ya RAM kwenye Mac ya 24 GB | Uzinduzi |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT ya kila siku kwa mazungumzo, maono na sauti (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` na `google/gemma-4-12B-it-assistant` ≈1.7× haraka ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), imethibitishwa kwa golden (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense PV-MACaQ 3.2 bpw kwa Mac ya 24 GB (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); dhidi ya BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); dhidi ya BF16: KL 0.057 dhidi ya 0.095 kwa 3-bit ya kawaida ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s kwa `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE yenye 37.7 GB ikitiririshwa kutoka SSD kwa 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary katika 7.4 GB, 27.1 tok/s na `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, imethibitishwa kwa golden (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Mkusanyiko unaopendekezwa wa Compose kwa 24 GB (Chat + ZONOS3 TTS; Kokoro-82M na F5-TTS v1 zimeunganishwa [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Orodha kamili (miundo 16 + mkusanyiko 1 wa Compose)</summary>

| Muundo / Mkusanyiko | Jukumu na matumizi ya RAM kwenye Mac ya 24 GB | Uzinduzi |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT ya kila siku kwa mazungumzo, maono na sauti (~7.6 GB, Ladder 4/5 + Lunar 6/6); `--mtp` na `google/gemma-4-12B-it-assistant` ≈1.7× ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), imethibitishwa kwa golden (14.9 GB, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense PV-MACaQ 3.2 bpw kwa Mac ya 24 GB (15.1 GB, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit (15.3 GB, 11.6 tok/s p50, Ladder 4/5); dhidi ya BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 GB, 15.6–16.7 tok/s); dhidi ya BF16: KL 0.057 dhidi ya 0.095 ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 GB, 64–75 tok/s kwa `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (10.0 GB, 16k PPL 4.621) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO native i-quant (11.8 GB, PPL 4.17, 300/300 System One) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE yenye 37.7 GB ikitiririshwa kutoka SSD kwa 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary katika 7.4 GB, 27.1 tok/s na `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, imethibitishwa kwa golden (~12.6 GB) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **mpya** · 1.7B hybrid (`lfm3`), kufikiri kupitia `enable_thinking`; 156–170 tok/s, kilele cha GPU 1.16 GB ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **mpya** · 2B vision-language (`lfm3_vl`), 138–157 tok/s, kilele cha GPU 1.72 GB, OCR imethibitishwa ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | Neural TTS 44.1 kHz katika lugha 43 (2.24 GB, RTF 0.23–0.26) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR yenye vision encoder na tiling rasmi ya 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Mfanya-maamuzi wa ndani System One 9B (usahihi 98.9%, −77% tokens za LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Mkusanyiko unaopendekezwa wa Compose kwa 24 GB (Chat + ZONOS3 TTS; Kokoro-82M na F5-TTS v1 zimeunganishwa [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### Mapya katika v0.16.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **Raon-1 Boost, MACaQ `e-means` na Suite ya Ubora wa Quantization.** Kernel zilizounganishwa za MLA/RDA/SiTU huinua `Raon-1-nano-mlx` kutoka `63.39 → 94.44` tok/s (**+49.0%**) na `Raon-1-mini-mlx` kutoka `38.86 → 46.56` tok/s (**+19.8%**, `47.19` na `--speculative-lookup`, [#1112](https://github.com/goodmai/basalt/issues/1112)); `macaq-lv:4:64` hupunguza KLD kwa **3.21×** dhidi ya 4-bit affine (`0.0573` vs `0.1838`, [#929](https://github.com/goodmai/basalt/issues/929)); `.bqrf` `basalt quality reference|score` hupima uzito na KV ([#958](https://github.com/goodmai/basalt/issues/958)).
- **TTS yenye Uzito Halisi, Sage-A1.5, YaRN na Akiba ya MoE.** Upakiaji mkali wa `Kokoro-82M-bf16` (**`RTF 0.034–0.062`**, **`0.000` WER** via Whisper `large-v3-turbo`), `CosyVoice 3`, na `F5-TTS` ([#821](https://github.com/goodmai/basalt/issues/821)); `Sage-A1.5` MoE kwa `50.5` tok/s + `verification` ([#980](https://github.com/goodmai/basalt/issues/980)); `--rope-yarn 2` kwenye Qwen 3.8 (`524K`, `-0.57%`) na fallback ya Gemma 4 ([#729](https://github.com/goodmai/basalt/issues/729)); akiba ya MoE (`10.50 GiB`, kiwango cha hit `96.0%`) + `--expert-profile` `0o600` ([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **Self-Rewriting v3, BasaltWSC Mode A/B, BasaltDKE na Platonic Reasoning.** `basalt selfedit` imepita kwenye `gemma-4-12B` na `Qwen3.8-27B` na makosa 0 ya parser ([#1070](https://github.com/goodmai/basalt/issues/1070)); `.bwst` lossless speculative drafting na Mode B ([#1036](https://github.com/goodmai/basalt/issues/1036)–[#1038](https://github.com/goodmai/basalt/issues/1038)); `basalt dke recompile|bench` na `0.0000` held-out PPL delta ([#1033](https://github.com/goodmai/basalt/issues/1033)); daraja la Ridge-Procrustes (`basalt platonic`, [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **Upasuaji wa Tokeni, Ufuatiliaji wa CoT na Evolution Campaigns 1–4.** `audit-vocab`/`heal-vocab` bila kupakia uzito wote ([#981](https://github.com/goodmai/basalt/issues/981)), `basalt bench monitorability` & `--reasoning-monitor` ([#928](https://github.com/goodmai/basalt/issues/928)), pamoja na `integrations/evolution/`, risiti, `/v1/compose/plan`, Shared-KV probe na L2/L3 escalation ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **Mawimbi Kamili ya Mafunzo ya Monografu 2 & Ukaguzi 1–3 + Gate C.** STE QAT/QAD/QARL, LoftQ/QA-LoRA/QPiSSA/IR-QLoRA, GaLore/Q-GaLore, ZeRO-2/DiLoCo/GEPA, RLVR (RLOO/GDPO), PPO-ptx, Edge0-120B/145B, kontena za OCI `cr.hf.co`, na marekebisho 120+ ya ukaguzi ([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ na Kernel Zilizounganishwa.** `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` (`qwen4_moe`, `16.15 GB` active kwenye Mac ya 24 GB) huendesha **`34.27` tok/s** decode (`128.95` tok/s prefill, `0.359 s` TTFT, hali 0 zisizo finiti, [#1205](https://github.com/goodmai/basalt/issues/1205)) kupitia primitives za Metal za Qwen4 zilizounganishwa, sparse MoE router, na `NR=4` `MACaQFusedMatmul` ([#1232](https://github.com/goodmai/basalt/pull/1232)).
- **Monografu 3 (`#1175`) Mawimbi 11–14 + BSL-101 (`#1217`) & Ramani ya Wimbi 15.** Mbinu **21 / 28** za Kiambatisho C zipo hai kupitia `basalt xray` (`glassbox`), `basalt models circuit`, `basalt models train --data-valuation`, `basalt verify` (`FP64 BPB_canon`), MCP, na REST (`/v1/xray/*`, `/v1/explain/*`): `Auto-Rubric`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/uaminifu wa CoT, `FIxLIP`, udhibiti wa dhana `CB-AE`, `Data Shapley`, `TensorTopologyScanner`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, na `survival`; tabular GAMs za Wimbi 15 (`#1203`/`#1204`) zinakamilisha **28 / 28**.
---

## Inference: 40B MoE kwa 67 tok/s, 27B katika 7.4 GB, au 37.7 GB MoE bila swap — nyuma ya APIs unazotumia tayari

- **Claude Code kwenye GPU yako kwa mstari mmoja.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — ufunguo wako halisi hauguswi kamwe. OpenAI SDKs, OpenCode, Continue, Cline na aider huunganishwa kupitia OpenAI API; Claude Desktop na Cursor kupitia MCP (`--mcp-enable` / `--mcp-disable`, [#488](https://github.com/goodmai/basalt/pull/488)).
- **Kasi kubwa kwenye kompyuta mpakato.** Kwenye M4 Pro ya 24 GB: Recursive `Flint-40B-A2.5B` (`oQ3e`) huendesha 67.02 tok/s katika 17.61 GB ([#522](https://github.com/goodmai/basalt/pull/522)); `Ornith-1.5-35B-A3B-MACaQ-3bit` huendesha 64–75 tok/s katika 14.6 GB na `MACaQSwitchLinear` WHT + `gatherQuantizedMM` (`3.41×` kasi ya MoE kernel, `+82%` kwenye Gemma 4 26B-A4B, [#628](https://github.com/goodmai/basalt/pull/628)); `Qwen3.5-9B-PV-MACaQ-4bit` hufikia `43.2 tok/s` p50 (`+52%` kasi, `−33%` RAM); `Gemma-4-31B-it-PV-MACaQ-3.2bpw` hukaa katika `15.1 GB` (`14.1 tok/s`); Ternary Bonsai 2 27B hukaa katika 7.4 GB kwa 27.1 tok/s na `--mtp` na 31–38 na prompt lookup ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)); na checkpoints za `.gguf` GSQ-RCO / `i-quant` huendeshwa moja kwa moja kwenye Metal kernels zetu ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **Miundo mikubwa kuliko RAM, bila swap.** `Qwen3.6-35B-A3B-8bit` (37.7 GB) huendesha 8.77 tok/s kwenye Mac ya 24 GB na 0 swap kupitia POSIX AIO na SSD prefetch `LIO_NOWAIT` (`--expert-streaming`, [#477](https://github.com/goodmai/basalt/pull/477), [#516](https://github.com/goodmai/basalt/pull/516)) pamoja na Tiered KV L0/L1/L2 (`TieredKVHierarchyCore`, [#627](https://github.com/goodmai/basalt/pull/627)).
- **Speculative & experimental decoding.** Prompt lookup hutoa `1.84–2.66×` kwenye msimbo (Bonsai 2 27B, [#239](https://github.com/goodmai/basalt/pull/239)) na `3.45–3.62×` (Gemma 4 12B, [#265](https://github.com/goodmai/basalt/pull/265)); `--mtp`, `--experimental-smallm-kernel` ([#208](https://github.com/goodmai/basalt/issues/208)), `--experimental-dllm` (`llada`, [#819](https://github.com/goodmai/basalt/issues/819)), na `--experimental-loop-exit` ([#820](https://github.com/goodmai/basalt/issues/820)) zinapatikana.
- **Zamu inayofuata hulipa tokeni zake mpya pekee.** Akiba ya prefix-tree kwa miundo yote ikiwemo hybrid: kwenye Ornith-1.5-9B na prompt ya 12.6k, zamu ya pili huchukua ~1 s badala ya ~36 s ([#82](https://github.com/goodmai/basalt/pull/82)).
- **Miktadha mirefu katika kumbukumbu ndogo.** KV quantization na kanda sahihi (`4|8|k8v4`, `KVarN`, 1-bit `QJL`, `ChanMix`/`ThinKV`, `HeadKV`, `RQ-KV`, `turbo*`, `polar4`, [#472](https://github.com/goodmai/basalt/pull/472), [#602](https://github.com/goodmai/basalt/pull/602)): kilele cha prompt ya 16k hushuka hadi 1.03 GB badala ya 3.11 GB kwenye Qwen3-4B ([#159](https://github.com/goodmai/basalt/pull/159)).
- **Neural TTS, ASR, OCR & maono — pamoja na scaffolds za picha/video/TTS.** Backends zilizothibitishwa kwa uzito halisi: `Zyphra/ZONOS3-Mini-hf` (`44.1 kHz`, lugha 43), `Kokoro-82M-bf16`, `F5-TTS v1` + `Vocos-24kHz`, `Nemotron Transcribe` / Apple `SpeechAnalyzer` (`--speech-analyzer`), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), na VLMs (Gemma 4, Qwen3.5). Video Studio (`LTX-2.5`, `Wan 2.2`), picha/muziki (`FLUX.3`, `ACE-Step 1.5`), na backends nyingine za sauti kwa sasa ni **scaffolds** ([#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)).
- **Mfumo kamili wa ndani + Swift SDK.** Tool calls, JSON-schema/regex/grammar (`XGrammar`), `/v1/embeddings`, `/v1/rerank`, `BasaltFoundationModels` Swift SDK ([#606](https://github.com/goodmai/basalt/pull/606)), upakuaji wa Xet ([#587](https://github.com/goodmai/basalt/pull/587)), adapta za LoRA/PHM/OFT kwa kila ombi, na LAN-kabla-ya-wingu ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-bit hufanya 27B kutosha na kwenda kasi kwenye 24 GB.** `Qwen3.8-27B-PV-MACaQ-3bit` hupita Official Ladder 5/5 (`lunar` 6/6) katika 11.5–12.4 GB kwa 15.6–16.7 tok/s kwenye M4 Pro; `--kv-bits kvarn|kvarn-qjl` na `--attention-backend moba` zimeunganishwa na `basalt serve` ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)).

Maelezo: [REST API](docs/rest-api.md) · [uunganishaji](docs/integrations.md) · [amri na bendera](docs/commands.md) · [miundo](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Mafunzo & Quantization: kibadilishaji jumla any-to-any, PV-MACaQ & LoRA/PHM/OFT

- **Kibadilishaji jumla cha quantization any-to-any (`basalt models convert`).** Badilisha kati ya `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ`, `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0 bpw`), `GSQ-RCO`, `.gguf` i-quants & `MACaQ-R` — sawasawa kwenye CLI, REST `/v1/models/convert*` na `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ baada ya quantization.** `basalt models convert --to macaq:affine:4:64 --pv-tune` huchanganya masasisho endelevu ya scale/bias na uboreshaji wa Hessian flip kwenye vitalu vya Walsh–Hadamard: kwenye `Qwen3.5-9B`, hupunguza RAM kwa 33% na kuongeza kasi `+52%` na usawa wa `4/5` Ladder (`valKL = 0.0044`) ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **Distillation, post-training & urekebishaji wa kundi.** `basalt models distill` na `basalt models train` (SFT) hufunza adapta za `lora`, `phm` na `oft`, `ADPO` huendesha ndani ya injini, na `basalt cluster` huunganisha Macs ([#501](https://github.com/goodmai/basalt/pull/501), [#565](https://github.com/goodmai/basalt/issues/565)).
- **Fanya mafunzo ukiwa unahudumia, kwa lango la ubora.** MCP `distill`, `train_experts` iliyothibitishwa tu, `train-jepa`, na urejeshaji wa bit-kwa-bit iwapo held-out KL au perplexity itashuka.

Maelezo: [amri za mafunzo](docs/commands.md) · [kujifunza binafsi, distillation na lango la ubora](docs/research-tools.md#self-training-train_experts)

## Compose: `basalt.yaml v2.2` ya tamko, utawala na profaili 117 za maunzi

- **`docker-compose`, kwa miundo (`basalt.yaml v2.2`).** Miundo ya ndani na wingu, kipanga RAM deduplication, hali za kumbukumbu `resident` / `on-demand` / `sequential`, uelekezaji wa `BusinessOrchestrator`, akiba ya kimaana `LANTERN`, lango la idhini `HITL` (`/v1/mcp/approvals`), na msingi wa maarifa `SymbolicKnowledgeGraph` ([#607](https://github.com/goodmai/basalt/pull/607), [#626](https://github.com/goodmai/basalt/pull/626)).
- **Profaili 117 zilizojengwa kwa kila Mac (`16 GB` hadi `256 GB`).** Ngazi tisa za kumbukumbu × mitindo 13 ya kazi huanzishwa kwa amri moja (`basalt compose up 24gb-voice-zonos`, [#528](https://github.com/goodmai/basalt/pull/528)).
- **Hukataa kisichotosha, hubadilika moja kwa moja.** `basalt compose plan` hupima ukubwa kutoka Hub kabla ya kupakua, `compose diff` / `compose up` hupakia upya mabadiliko, na `compose bench` huendesha majaribio ([#505](https://github.com/goodmai/basalt/pull/505)).
- **Waamuzi wa ndani, uelekezaji uliopimwa & bajeti ya wingu.** `OpenJev-Flash-9B-4bit` hufikia usahihi wa 98.9% ikipunguza tokeni za LLM kwa 77% ([#465](https://github.com/goodmai/basalt/pull/465)), na `CalibratedRouterGate` + `Gemini Decision 1` huheshimu kikomo cha bajeti ya USD ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)).

Maelezo: [marejeleo ya compose](docs/compose.md) · [hali za kumbukumbu](docs/pipelines.md) · [maamuzi ya wingu na Gemini](docs/cloud-decisions.md)

## Utafiti: fungua muundo ukiwa unaendesha

- **Model X-Ray (Glass-Box), ulinganifu wa kila tokeni na lango la Belnap.** `model_describe` ([#630](https://github.com/goodmai/basalt/pull/630)), `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, logprobs na hatari ya upotoshaji kwenye `/v1/xray/tokens` ([#613](https://github.com/goodmai/basalt/pull/613)), ufafanuzi wa `xray` (`glassbox`) wa Monografu 3 (**21 / 28** hai katika Mawimbi 11–14: `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL & Causal PC, `TextGenSHAP`/CoT, `FIxLIP`, `CB-AE`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival`, na `TensorTopologyScanner`; **28 / 28** na Wimbi 15 `#1203`/`#1204`, [#1175](https://github.com/goodmai/basalt/issues/1175)), `Score d'influence` ([#622](https://github.com/goodmai/basalt/pull/622)), spektra za Marchenko–Pastur, hali za ushahidi za Belnap `SIXTEEN_3` ([#500](https://github.com/goodmai/basalt/pull/500)), na OpenMetrics kwenye `/api/v1/metrics` ([#458](https://github.com/goodmai/basalt/pull/458)).
- **Upasuaji unaoweza kutenduliwa na saketi za kimechanistic.** Pamoja na `serve --research-tools`: `intervene` ([#600](https://github.com/goodmai/basalt/pull/600)), `MAO-SNMF`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, na `introspect`. Kila jaribio lina TTL na shajara; uzito kwenye diski haubadilishwi kamwe.
- **Vipimo vinavyoendesha msimbo wa muundo.** Ngazi tano zinazoishia na misheni ya Dunia-hadi-Mwezi huendesha msimbo wa muundo dhidi ya data mpya, na ARC-AGI hufuata sheria rasmi za `pass@2`.

Maelezo: [zana za utafiti](docs/research-tools.md) · [misingi ya utafiti (majarida 95+)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md) · [bendera za serve](docs/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass, kwa mguso mmoja wa kitufe au kipanya

- **Programu asili ya SwiftUI juu ya injini inayodhibitiwa.** Imejengwa kwa macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479)) kwa Kiingereza na Kirusi ([#456](https://github.com/goodmai/basalt/pull/456)): dirisha la joto 257 ms, 0 idle wakeups, 7.4 ms p95 kwa kila tokeni, na 40 ms kwa `⌥Space` ([#463](https://github.com/goodmai/basalt/pull/463)).
- **UI ya Kibadilishaji Jumla, Hugging Face Hub & paneli za majaribio za Studio.** Badilisha miundo katika `ConvertModelSheet` ([#616](https://github.com/goodmai/basalt/issues/616)), vinjari/chapisha kwenye Hugging Face kwa 10 Hz SSE & Xet ([#587](https://github.com/goodmai/basalt/pull/587)), na tazama Video/Image Studio ([#824](https://github.com/goodmai/basalt/issues/824)).
- **Profaili za Compose (`⌥⌘C`), sauti ya ndani & uzinduzi wa 1-click `basalt://`.** Hupendekeza profaili za RAM (`16–256 GB`, [#528](https://github.com/goodmai/basalt/pull/528)), sauti halisi kupitia Apple `SpeechAnalyzer` + `ZONOS3-Mini`, `Kokoro-82M`, na `F5-TTS v1`, viungo vya `basalt://run?model=...`, Shortcuts, Spotlight, na `.dmg` iliyothibitishwa.

**Basalt.app: Compose ikifanya kazi na mazungumzo pamoja na mkaguzi wake** (macOS 27 Liquid Glass, giza & mwanga):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Profaili ya Compose ikiwa hai kwenye injini" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — mazungumzo na mkaguzi wazi" width="49%"></picture></p>

Maelezo: [Basalt for Mac](docs/mac-app.md)

---

## Kuanza haraka

Mahitaji: macOS 27+, Xcode 27.0+ / Swift 6.4 na zana za Metal (`xcodebuild -downloadComponent MetalToolchain`), Apple Silicon M1–M4, nafasi ya diski 2–38 GB kulingana na muundo. Hatua kamili na kizinduzi `./basalt-claude` zipo katika [docs/install.md](docs/install.md).

**Bila Xcode, bila kuunda — endesha binary tayari ya Apple Silicon kwa mistari miwili** (`mlx.metallib` imo ndani ya kifurushi; mara ya kwanza hupakua muundo wa 12 GB, tumia `goodmai/gemma-4-12B-it-qat-4bit` kwa mwanzo mwepesi):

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

Tiririsha muundo wa MoE wa 37.7 GB kwenye Mac ya 24 GB, au endesha mfumo kamili wa compose:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

Programu ya Mac kutoka kwenye msimbo (husajili viungo vya `basalt://` moja kwa moja):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

Miundo ya ndani ya 4B–12B si mbadala wa moja kwa moja wa miundo mikubwa ya wingu — ni kwa kazi binafsi za kiwakala bila intaneti na bila gharama, na kwa mifumo mseto. `basalt fit` hukuambia kile ambacho mashine yako inaweza kuendesha.

**Weka nyota (Star)** ikiwa unataka zana zaidi za MLX katika Swift, na fungua issue ukitaja Mac yako na tok/s — [PR zinazoongeza safu kwenye jedwali la benchmark](docs/benchmarks.md#benchmarks) zinakaribishwa.

---

## Nyaraka

> Nyaraka zilizotafsiriwa zinapatikana chini ya `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Mada | Nyaraka |
|---|---|
| Usakinishaji, mahitaji, ujenzi kutoka chanzo, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Amri za CLI, bendera za `serve`, akiba ya prompt, CacheBlend, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: usalama, usimamizi wa miundo, OpenAI, Anthropic, picha, SSE, OpenMetrics, Swagger | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDKs, MCP ya Claude Desktop na Cursor | [docs/integrations.md](docs/integrations.md) |
| Miundo iliyothibitishwa, `goodmai` Hub na upakuaji | [docs/models.md](docs/models.md) |
| Muhtasari wa vipengele, ngazi za benchmark, ARC-AGI, chanzo | [docs/benchmarks.md](docs/benchmarks.md) |
| Mipangilio ya pipeline na hali za kumbukumbu | [docs/pipelines.md](docs/pipelines.md) |
| Maamuzi ya wingu: Gemini Decision 1, media, mwalimu wa urekebishaji | [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Marejeleo na vipimo vya `basalt compose` | [docs/compose.md](docs/compose.md) |
| Basalt for Mac & viungo vya `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetry, majaribio, kujifunza binafsi, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Misingi ya kihisabati na kisayansi (majarida 85+ na shukrani) | [docs/research-foundations.md](docs/research-foundations.md) |
| Muundo wa mradi, maelezo ya usanifu, hati, utegemezi | [docs/architecture.md](docs/architecture.md) |
| Mitindo ya usanifu na moduli (Kirusi) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| Wingu: usanidi wa OpenRouter, uboreshaji wa gharama, ulinganisho wa miundo | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Kufanya kazi kwenye basalt na mawakala wa AI | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| Ramani ya barabara, sera ya faragha | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Maelezo ya utafiti kuhusu CLIs za mawakala, orodha na vipimo (Kirusi) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| Kuchangia, orodha ya mabadiliko | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Leseni

[MIT](LICENSE) © 2026 goodmai

Uzito wa miundo **hauko** chini ya leseni hii — kila muundo kwenye HuggingFace una masharti yake.
