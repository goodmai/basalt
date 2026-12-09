<p align="center"><img src="images/logo.svg" alt="Логотип basalt" width="128"></p>

# basalt — ваш Mac теперь AI-лаборатория.

> Запускайте, дообучайте, квантуйте, объединяйте в стеки и разбирайте изнутри открытые LLM, нейросетевой TTS, ASR, OCR и vision-модели (плюс каркасы для видео, изображений и TTS) на Apple Silicon. Один бинарный файл на Swift 6.4 говорит на **OpenAI API, Anthropic API и MCP**, а поверх работает нативное приложение для macOS 27 Liquid Glass. Без Python в рантайме. Без облака — пока вы сами его не запросите.

[English](README.md) · **Русский** · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Не связан с [jesdga95/basalt](https://github.com/jesdga95/basalt).** Этот проект — goodmai/basalt, Swift и MLX для Apple Silicon, в разработке с апреля 2026 года — не имеет отношения к движку инференса на C++/CUDA для видеокарт NVIDIA, получившему то же имя в октябре 2026 года. В одном из следующих релизов мы перейдём на новое название.

📖 **Монография:** [Эволюция архитектур нейронных сетей, 1958–2027](docs/monograph/evo.ru.md), автор Алексей Боклаг, на шести языках ООН ([все](docs/monograph/README.md)) · **задачник:** что из неё уже запускает basalt, чек-лист [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Монография 2:** [Хронологическая эволюция методов дообучения больших нейросетей, 2018–2027](docs/monograph/finetune.ru.md), автор Алексей Боклаг, на шести языках ООН ([все](docs/monograph/README.md)) · **задачник:** что из неё уже запускает basalt, чек-лист [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Монография 3:** [Аддитивные модели и взаимодействия признаков: интерпретируемость ML, 2006–2027](docs/monograph/additive.ru.md), автор Алексей Боклаг, на шести языках ООН ([все](docs/monograph/README.md)) · **задачник:** что из неё уже запускает basalt, чек-лист [#1175](https://github.com/goodmai/basalt/issues/1175)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.16.0](https://img.shields.io/badge/release-v0.16.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.16.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/ru/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/ru/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/ru/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/ru/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Открытые модели, которые запускает basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Запускает модели с открытыми весами на Apple Silicon. Проверены по эталонным логитам: Gemma 4, Qwen3.8 и LFM2.5 (таблица ниже); измерены и собраны в <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>: Ornith, Bonsai, Qwen3.6-35B-A3B, DeepSeek-OCR-2, OpenJev и Laya (см. <a href="docs/i18n/ru/models.md#verified-models">таблицу моделей</a>); gpt-oss и Llama совместимы с MLX. Логотипы являются товарными знаками их владельцев и приведены только для указания совместимости. Модели Anthropic имеют закрытые веса, поэтому их нет в этом списке; <i>API</i> Anthropic поддерживается, чтобы Claude Code мог работать с локальной моделью.</sub></p>

**Пять инструментов в одном репозитории:** локальный сервер инференса, с которым уже умеют работать ваши инструменты, дистилляция LoRA и доводка после квантования, аналог docker-compose для мультимодельных систем, живой рентген-микроскоп Model X-Ray (Glass-Box) того, что происходит внутри модели, и нативное приложение для Mac, где всё доступно по одной горячей клавише.

**Проверка по эталонным логитам при каждом изменении** в пути инференса: [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) прогоняет записанные промпты и падает, если сдвигается хотя бы один жадный токен или значение логита. Эталонные логиты по семействам для qwen3, qwen3_5, gemma4, lfm2 и nemotron_h — как плотных, так и MoE — лежат в [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits).

| Модель с golden-проверкой | Класс | Фикстура |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | гибридное linear/full attention, плотная | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | гибрид conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | гибрид RDA + NoPE Gated MLA + Helmert mHC + PLE v2, плотная | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | гибрид RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering, MoE (128 экспертов, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Запуск в один клик из [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) (65+ проверенных моделей)

Каждая карточка модели в [`goodmai`](https://huggingface.co/goodmai) содержит кнопку **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)), которая открывает `Basalt.app` по ссылке `basalt://run?model=...` или выводит точную CLI-команду `basalt serve` / `basalt compose`:

**Лучший выбор** для Mac с 24–64 ГБ; полный список — в раскрывающемся блоке под таблицей.

| Модель / Стек | Назначение и объём памяти на Mac с 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT на каждый день: чат, vision и аудиовход (~7.6 ГБ, Ladder 4/5 + Lunar 6/6); `--mtp` с `google/gemma-4-12B-it-assistant` ускоряет декодирование ≈1.7× ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), проверена по golden-логитам (14.9 ГБ, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B плотная PV-MACaQ 3.2 bpw для Mac с 24 ГБ (15.1 ГБ, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B плотная PV-MACaQ 4-bit (15.3 ГБ, 11.6 tok/s p50, Ladder 4/5); против BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B плотная PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 ГБ, 15.6–16.7 tok/s); против BF16: KL 0.057 против 0.095 у обычной 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 ГБ, 64–75 tok/s с switch WHT из `#628`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE на 37.7 ГБ со стримингом с SSD на 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary в 7.4 ГБ, 27.1 tok/s с `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B гибрид conv + attention MoE, проверена по golden-логитам (~12.6 ГБ) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ru/compose.md#bundled-hardware-tiered-profiles-526) | Рекомендуемый Compose-стек для 24 ГБ (Chat + ZONOS3 TTS; подключены Kokoro-82M и F5-TTS v1 [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Полный список (16 моделей + 1 Compose-стек)</summary>

| Модель / Стек | Назначение и объём памяти на Mac с 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT на каждый день: чат, vision и аудиовход (~7.6 ГБ, Ladder 4/5 + Lunar 6/6); `--mtp` с `google/gemma-4-12B-it-assistant` ускоряет декодирование ≈1.7× ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), проверена по golden-логитам (14.9 ГБ, 56–63 tok/s, Ladder 4/5) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B плотная PV-MACaQ 3.2 bpw для Mac с 24 ГБ (15.1 ГБ, 14.1 tok/s, Ladder 4/5 + Lunar 4/6) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B плотная PV-MACaQ 4-bit (15.3 ГБ, 11.6 tok/s p50, Ladder 4/5); против BF16: KL 0.0145, top-1 96.7 %, PPL +1.4 % ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B плотная PV-MACaQ 3-bit, Ladder 5/5 (11.5–12.4 ГБ, 15.6–16.7 tok/s); против BF16: KL 0.057 против 0.095 у обычной 3-bit ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (14.6 ГБ, 64–75 tok/s с switch WHT из `#628`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (10.0 ГБ, 16k PPL 4.621) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO нативный i-quant (11.8 ГБ, PPL 4.17, 300/300 System One) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE на 37.7 ГБ со стримингом с SSD на 8.77 tok/s, 0 swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary в 7.4 ГБ, 27.1 tok/s с `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B гибрид conv + attention MoE, проверена по golden-логитам (~12.6 ГБ) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **новая** · 1.7B гибрид из свёрток, полного и скользящего внимания (`lfm3`), мышление включается через `enable_thinking`; 156–170 tok/s, пик GPU 1.16 ГБ ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **новая** · 2B vision-language (`lfm3_vl`), 138–157 tok/s, пик 1,72 ГБ GPU, проверен OCR ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=ru) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | Нейросетевой TTS 44.1 кГц на 43 языках (2.24 ГБ, RTF 0.23–0.26) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR с vision-энкодером и официальным тайлингом 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B локальный диспетчер System One (точность 98.9%, −77% токенов LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ru/compose.md#bundled-hardware-tiered-profiles-526) | Рекомендуемый Compose-стек для 24 ГБ (Chat + ZONOS3 TTS; подключены Kokoro-82M и F5-TTS v1 [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### Что нового в v0.16.0 ([список изменений](CHANGELOG.md))

- **Raon-1 Boost, MACaQ `e-means` и набор оценки качества квантизации.** Слитые Metal-ядра MLA/RDA/SiTU ускорили `Raon-1-nano-mlx` с `63.39 → 94.44` tok/s (**+49.0%**) и `Raon-1-mini-mlx` с `38.86 → 46.56` tok/s (**+19.8%**, `47.19` с `--speculative-lookup`, [#1112](https://github.com/goodmai/basalt/issues/1112)); `macaq-lv:4:64` снизил KLD в **3.21×** относительно `affine:4:64` (`0.0573` vs `0.1838`, [#929](https://github.com/goodmai/basalt/issues/929)); компактный `.bqrf` (`basalt quality reference|score`) измеряет KLD и PPL-ratio весов и KV ([#958](https://github.com/goodmai/basalt/issues/958)).
- **Реальные веса TTS, Sage-A1.5, YaRN и детерминированный MoE-кэш.** Строгая загрузка реальных весов `Kokoro-82M-bf16` (**`RTF 0.034–0.062`**, **`0.000` WER** через Whisper `large-v3-turbo`), `CosyVoice 3` и `F5-TTS` ([#821](https://github.com/goodmai/basalt/issues/821)); стриминг `Sage-A1.5` на `50.5` tok/s + флаг `verification` ([#980](https://github.com/goodmai/basalt/issues/980)); `--rope-yarn 2` на Qwen 3.8 (`524K`, `-0.57%`) и откат p-RoPE на Gemma 4 ([#729](https://github.com/goodmai/basalt/issues/729)); детерминированный MoE-кэш (`10.50 GiB`, `96.0%` hit rate) и `--expert-profile` `0o600` ([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **Self-Rewriting v3, BasaltWSC Mode A/B, BasaltDKE и Platonic Reasoning.** `basalt selfedit` прошёл на `gemma-4-12B` и `Qwen3.8-27B` без единой ошибки парсера ([#1070](https://github.com/goodmai/basalt/issues/1070)); Tier-1 `.bwst` спекулятивный драфтинг и Mode B адаптер ([#1036](https://github.com/goodmai/basalt/issues/1036)–[#1038](https://github.com/goodmai/basalt/issues/1038)); `basalt dke recompile|bench` с нулевым дрейфом PPL (`0.0000`, [#1033](https://github.com/goodmai/basalt/issues/1033)); кросс-модальный мост Ridge-Procrustes (`basalt platonic`, [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **Хирургия мёртвых токенов, CoT Monitorability и Evolve 1–4.** `audit-vocab` / `heal-vocab` без загрузки модели ([#981](https://github.com/goodmai/basalt/issues/981)), `basalt bench monitorability` и `--reasoning-monitor` ([#928](https://github.com/goodmai/basalt/issues/928)), а также `integrations/evolution/`, квитанции, `/v1/compose/plan`, `probe_prefix_bench` и L2/L3-эскалация ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **Все волны обучения Монографии 2 и 3 раунда самоаудита + Gate C.** STE QAT/QAD/QARL, LoftQ/QA-LoRA/QPiSSA/IR-QLoRA, GaLore/Q-GaLore, ZeRO-2/DiLoCo/Per-FedLoRA/GEPA, RLVR (RLOO/GDPO), PPO-ptx, Edge0-120B/145B, OCI-контейнеры `cr.hf.co` и 120+ исправлений аудита и Gate C ([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ и слитые Metal-ядра.** `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` (`qwen4_moe`, `16.15 ГБ` в памяти на Mac 24 ГБ) декодирует со скоростью **`34.27` tok/s** (prefill `128.95` tok/s, TTFT `0.359` с, `0` нечисловых состояний, [#1205](https://github.com/goodmai/basalt/issues/1205)) на слитых примитивах Qwen4, разреженном MoE-роутере и `NR=4` `MACaQFusedMatmul` ([#1232](https://github.com/goodmai/basalt/pull/1232)).
- **Монография 3 (`#1175`), волны 11–14 + BSL-101 (`#1217`) и дорожная карта волны 15.** **21 / 28** методов Приложения В уже работают через `basalt xray` (`glassbox`), `basalt models circuit`, `basalt models train --data-valuation`, `basalt verify` (`FP64 BPB_canon`), MCP и REST (`/v1/xray/*`, `/v1/explain/*`): `Auto-Rubric`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL и Causal PC, `TextGenSHAP`/верность CoT, `FIxLIP`, контроль концептов `CB-AE`, `Data Shapley`, `TensorTopologyScanner`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts` и `survival`; табличные GAM волны 15 (`#1203`/`#1204`) закроют **28 / 28**.
---

## Инференс: 40B MoE на 67 tok/s, 27B в 7.4 ГБ или 37.7 ГБ MoE без единого байта swap — за привычными вам API

- **Claude Code на собственном GPU в одну строку.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — ваш настоящий API-ключ даже не задействуется. OpenAI SDK, OpenCode, Continue, Cline и aider подключаются по OpenAI API, а Claude Desktop и Cursor — по MCP (с гранулярным включением и отключением инструментов и групп через `--mcp-enable` / `--mcp-disable`, [#488](https://github.com/goodmai/basalt/pull/488)).
- **Быстро на ноутбуке.** На M4 Pro с 24 ГБ: рекурсивная `Flint-40B-A2.5B` (`oQ3e`) декодирует на 67.02 tok/s в 17.61 ГБ ([#522](https://github.com/goodmai/basalt/pull/522)); `Ornith-1.5-35B-A3B-MACaQ-3bit` декодирует на 64–75 tok/s в 14.6 ГБ за счёт однопроходного ядра `MACaQSwitchLinear` WHT + `gatherQuantizedMM` (ускорение MoE-ядра в `3.41×`, `+82%` end-to-end на Gemma 4 26B-A4B, [#628](https://github.com/goodmai/basalt/pull/628)); `Qwen3.5-9B-PV-MACaQ-4bit` достигает `43.2 tok/s` по p50 (`+52%` скорости, `−33%` RAM по сравнению с 8-bit) при точном паритете `4/5` на Ladder; `Gemma-4-31B-it-PV-MACaQ-3.2bpw` умещает плотную 31B-модель в `15.1 ГБ` (`14.1 tok/s`, Ladder `4/5` + Lunar `4/6`) на Mac с 24 ГБ, где 4-bit падает с OOM; Qwen3-4B декодирует на 78–89 tok/s; Ternary Bonsai 2 27B помещается в 7.4 ГБ и выдаёт 20.9–21.5 tok/s, 27.1 со своей MTP-головой и 31–38 с prompt lookup на коде ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)); `.gguf`-чекпоинты GSQ-RCO / `i-quant` выполняются напрямую на специализированных Metal-ядрах ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **Модели больше объёма RAM с нулевым swap.** `Qwen3.6-35B-A3B-8bit` (37.7 ГБ) декодирует на 8.77 tok/s на Mac с 24 ГБ и 0 swap через пакетный POSIX AIO и упреждающую подкачку экспертов следующего слоя с SSD через `LIO_NOWAIT` (`--expert-streaming`, [#477](https://github.com/goodmai/basalt/pull/477), [#478](https://github.com/goodmai/basalt/pull/478), [#516](https://github.com/goodmai/basalt/pull/516)), в связке с UMA-осведомлённой иерархией KV-кэша L0/L1/L2 (`TieredKVHierarchyCore`) и адаптивным гетерогенным планированием ([#627](https://github.com/goodmai/basalt/pull/627)).
- **Спекулятивное и экспериментальное декодирование.** Prompt lookup даёт ускорение 1.84–2.66× на правках кода (Bonsai 2 27B, [#239](https://github.com/goodmai/basalt/pull/239)) и 3.45–3.62× (Gemma 4 12B, [#265](https://github.com/goodmai/basalt/pull/265)) с неизменным жадным выводом; `--mtp` работает на Bonsai 2 и Inkling 2, `--experimental-smallm-kernel` ускоряет окна верификации `M=4..8` ([#208](https://github.com/goodmai/basalt/issues/208)), `--experimental-dllm` запускает Fast-dLLM на `llada` ([#819](https://github.com/goodmai/basalt/issues/819)), а `--experimental-loop-exit` выполняет ранний выход в циклических моделях ([#820](https://github.com/goodmai/basalt/issues/820)). `SpecTr` OT + `Residual Race`, `EAGLE-3` и `DiffuCD` — внутренние исследовательские ядра (ещё не подключены к `serve`), а `--experimental-dflash` пока отклоняется CLI ([#574](https://github.com/goodmai/basalt/issues/574)).
- **Следующий ход стоит только новых токенов.** Префикс-дерево кэша промптов работает даже для гибридных моделей: на Ornith-1.5-9B с агентным промптом на 12.6k токенов второй ход занимает около 1 с вместо 36 с ([#82](https://github.com/goodmai/basalt/pull/82)).
- **Длинный контекст в меньшей памяти.** Квантование KV с точными зонами (`4|8|k8v4`, а также 2D-балансировка `KVarN`, несмещённый 1-bit `QJL`, `ChanMix`/`ThinKV`, кросс-языковой перенос `HeadKV` RBO, центроидный `RQ-KV`, `turbo3|turbo4|turbo8v4` и парные RoPE-ключи `polar4`, [#472](https://github.com/goodmai/basalt/pull/472), [#590](https://github.com/goodmai/basalt/pull/590), [#602](https://github.com/goodmai/basalt/pull/602)): пик памяти на 16k-промпте — 1.03 ГБ вместо 3.11 ГБ на Qwen3-4B ([#159](https://github.com/goodmai/basalt/pull/159)).
- **Нейросетевой TTS, ASR, OCR и vision — плюс каркасы видео, изображений и TTS.** Проверенные на реальных весах бэкенды: `Zyphra/ZONOS3-Mini-hf` (`44.1 kHz`, 43 языка, 2.24 ГБ, RTF 0.228–0.263, [#527](https://github.com/goodmai/basalt/pull/527)), `Nemotron Transcribe` / Apple `SpeechAnalyzer` (`--speech-analyzer`), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)) и vision-VLM (Gemma 4, Qwen3.5). Video Studio (`LTX-2.5 AV-DiT`, `Kandinsky 6.0`, `LingBot-Video`, `Wan 2.2`), генераторы изображений/музыки (`FLUX.3`, `Z-Image-Turbo`, `SeedVR2`, `ACE-Step 1.5`, `Iris-3B`, `SANA-1.5`) и прочие TTS/аудио-движки (`Kokoro-82M`, `Qwen3-TTS`, `CosyVoice 3`, `Chatterbox`, `Pocket TTS`, `LFM2.5-Audio`) сейчас поставляются как **каркасы (scaffolds)** с фиксированным случайным seed и частичной загрузкой тензоров — перенос на реальные веса ведётся в [#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#818](https://github.com/goodmai/basalt/issues/818) и [#826](https://github.com/goodmai/basalt/issues/826).
- **Полный локальный стек + Swift SDK.** Вызов инструментов, вывод по JSON-schema, regex и грамматике (XGrammar), Meta `Muse-Glimmer-30B` ([#534](https://github.com/goodmai/basalt/pull/534)), `Ripple-65B`, `Nemotron-3.5-Lightning` ([#522](https://github.com/goodmai/basalt/pull/522)), `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476)), `/v1/embeddings`, `/v1/rerank`, Swift SDK `BasaltFoundationModels` ([#606](https://github.com/goodmai/basalt/pull/606)), загрузка через Xet в `swift-huggingface` ([#587](https://github.com/goodmai/basalt/pull/587)), выбор адаптеров LoRA/PHM/OFT на уровне запроса и упорядоченные уровни резервного фолбэка LAN-перед-облаком ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-bit: 27B помещается и летает на 24 ГБ.** `Qwen3.8-27B-PV-MACaQ-3bit` проходит Official Ladder 5/5 (включая `lunar` 6/6) в 11.5–12.4 ГБ на 15.6–16.7 tok/s на M4 Pro против 4/5 ступеней, 15.3 ГБ и 11.6 tok/s у обычного 4-bit. `--speculative-lookup` теперь работает и на чекпоинтах Qwen3.5/3.8 с vision-башней (принятие драфта 43–51%, +17% на правках кода), а `--kv-bits kvarn|kvarn-qjl` (2-bit KV) и `--attention-backend moba` подключены к `basalt serve` и проходят 4k passkey ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)). Чекпоинты: [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX), [`goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX).

Подробнее: [REST API](docs/i18n/ru/rest-api.md) · [интеграции](docs/i18n/ru/integrations.md) · [команды и флаги](docs/i18n/ru/commands.md) · [модели](docs/i18n/ru/models.md) · [бенчмарки](docs/i18n/ru/benchmarks.md)

## Обучение и квантование: универсальный конвертер «любой-в-любой», PV-MACaQ и LoRA/PHM/OFT

- **Универсальный конвертер квантования any-to-any (`basalt models convert`).** Конвертация между `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (`affine` / `mxfp4` / `moe` 2.8 bpw с гессианом, взвешенным по роутеру, [#537](https://github.com/goodmai/basalt/pull/537), [#599](https://github.com/goodmai/basalt/pull/599)), `FlatQuant` и `LIRQuant` ([#588](https://github.com/goodmai/basalt/pull/588), [#594](https://github.com/goodmai/basalt/pull/594)), двухосевой нормализацией `SINQ` / `A-SINQ` / `EAQuant` ([#561](https://github.com/goodmai/basalt/pull/561)), `QTIP` (`2.0–3.0 bpw`, [#494](https://github.com/goodmai/basalt/pull/494)), `GSQ-RCO`, `.gguf` i-quants и `MACaQ-R` — единообразно в CLI, REST `/v1/models/convert*` и macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)). `QuIP# E8P` (`E8PLinear`), `TurboBoA` Babai–LLL и `SVD-LLM V2` / `OptimalBrainRestoration` — внутренние модули/ядра (ещё не выведены в `--to`); `--qat-refine` (`QAT STE`) и `--audit` (`QuantizationAuditCore`) запланированы и ещё не подключены в конвертере ([#616](https://github.com/goodmai/basalt/issues/616)).
- **Постквантовательная доводка PV-Tuning и PV-MACaQ.** Команда `basalt models convert --to macaq:affine:4:64 --pv-tune` чередует непрерывное обновление масштабов/смещений с дискретным перебором переворотов по гессиану на блоках Уолша–Адамара: на `Qwen3.5-9B` переход `8-bit → 4-bit PV-MACaQ` снижает потребление RAM на 33% (`9.97 → 6.68 ГБ`) и ускоряет декодирование на `+52%` (`27.3 → 41.6 tok/s`, p50 `43.2`) при точном паритете `4/5` на Ladder (`valKL = 0.0044`); на 2–3-битных чекпоинтах PV-Tuning сокращает потери перплексии на 8.7–29% менее чем за 3 минуты ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **Дистилляция, дообучение и калибровка на кластере.** `basalt models distill` и `basalt models train` (SFT) обучают адаптеры `lora`, `phm` и `oft` с опциональным `--quantized-base-bits` (`LR/40`, [#501](https://github.com/goodmai/basalt/pull/501), [#508](https://github.com/goodmai/basalt/pull/508)), внутри движка работает онлайн-`ADPO`, а `basalt cluster` + `--cluster-peers` связывают Mac для распределённой калибровки ([#565](https://github.com/goodmai/basalt/issues/565)). Флаги `--dpo-pairs` (`SFT → DPO`) и `--adalora-target-rank` пока отклоняются `models train` (офлайн DPO/GRPO в [#822](https://github.com/goodmai/basalt/issues/822)); `DDP + ZeRO-2`, `DiLoCo` + `PowerSGD`, `ZB-H1` и `Expert-Parallel MoE` — внутренние модули, ещё не подключённые к многомашинному обучению.
- **Обучение прямо во время обслуживания с контролем качества.** Выделенный по тайм-слайсам MCP `distill`, строгий `train_experts` только по верифицированным данным, `train-jepa` и побитовый откат при деградации отложенной KL-дивергенции или перплексии.

Подробнее: [команды обучения](docs/i18n/ru/commands.md) · [самообучение, дистилляция и контроль качества](docs/i18n/ru/research-tools.md#self-training-train_experts)

## Compose: декларативный `basalt.yaml v2.2`, бизнес-управление и 117 аппаратных профилей

- **docker-compose, но для моделей (`basalt.yaml v2.2`).** Локальные и облачные модели, планировщик дедупликации RAM, профили специалистов, режимы памяти `resident` / `on-demand` / `sequential`, 5-компонентная маршрутизация `BusinessOrchestrator`, семантический кэш `LANTERN`, шлюз ручного подтверждения `HITL` (`/v1/mcp/approvals`) и нейро-символическое ядро знаний `LAAS-CNRS` (`SymbolicKnowledgeGraph`) — в одном декларативном файле ([#607](https://github.com/goodmai/basalt/pull/607), [#625](https://github.com/goodmai/basalt/pull/625), [#626](https://github.com/goodmai/basalt/pull/626)).
- **117 встроенных профилей для любого Mac (`16 ГБ` — `256 ГБ`).** Девять уровней объединённой памяти (`16gb`, `24gb`, `32-36gb`, `48gb`, `64gb`, `96gb`, `128gb`, `192gb`, `256gb`) × 13 архетипов рабочих нагрузок запускаются одной командой (`basalt compose up 24gb-voice-zonos`, [#528](https://github.com/goodmai/basalt/pull/528)).
- **Отклоняет то, что не поместится, обновляется на лету.** `basalt compose plan` оценивает размеры моделей с Hub ещё до скачивания и не допускает переполнения; `compose diff` / `compose up` аккуратно применяют горячие diff-обновления; `compose bench` прогоняет декларативные наборы бенчмарков и экспортирует бандлы для лидерборда ([#505](https://github.com/goodmai/basalt/pull/505)).
- **Локальные судьи, калиброванная маршрутизация и облачные бюджеты.** `OpenJev-Flash-9B-4bit` достигает точности сортировки 98.9% и сокращает расход токенов последующих LLM на 77% ([#465](https://github.com/goodmai/basalt/pull/465)), откалиброванный по температуре `CalibratedRouterGate` + `Gemini Decision 1` чисто направляют сложные запросы в пределах дневных лимитов в USD ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)), а распознанный текст документов и аудио по умолчанию никогда не покидает ваш Mac.

Подробнее: [справочник и замеры compose](docs/i18n/ru/compose.md) · [пресеты пайплайнов и режимы памяти](docs/i18n/ru/pipelines.md) · [облачные решения с Gemini](docs/i18n/ru/cloud-decisions.md)

## Исследования: вскройте модель прямо во время работы

- **Model X-Ray (Glass-Box), по-токенная атрибуция и эпистемический шлюз Белнапа.** `model_describe` (выводит манифесты модулей `MACaQ` / `FlatQuant` / `LIRQuant`, [#630](https://github.com/goodmai/basalt/pull/630)), `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens` (с автоматической обработкой BOS у Gemma, [#630](https://github.com/goodmai/basalt/pull/630)), по-токенные logprobs и риск галлюцинаций `/v1/xray/tokens` ([#613](https://github.com/goodmai/basalt/pull/613)), объяснимость `xray` (`glassbox`) по Монографии 3 (**21 / 28** в волнах 11–14: `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, EBM KL и Causal PC, `TextGenSHAP`/верность CoT, `FIxLIP`, `CB-AE`, `screen`, `amortized`, `fanova`, `causal-explain`, `explain-graph`, `vision-concepts`, `survival`, плюс `TensorTopologyScanner`; **28 / 28** с волной 15 `#1203`/`#1204`, [#1175](https://github.com/goodmai/basalt/issues/1175)), атрибуция голов `Score d'influence` ([#622](https://github.com/goodmai/basalt/pull/622)), спектры Марченко–Пастура, четырёхзначные состояния свидетельств Белнапа `SIXTEEN_3` ([#500](https://github.com/goodmai/basalt/pull/500)), комплексные MVN-зонды фазоров ([#509](https://github.com/goodmai/basalt/pull/509)), дрейф Фишера–Рао ([#503](https://github.com/goodmai/basalt/pull/503)) и OpenMetrics на `/api/v1/metrics` ([#458](https://github.com/goodmai/basalt/pull/458)).
- **Обратимая хирургия и механистические схемы.** С флагом `serve --research-tools`: `intervene` (включая условную абляцию, патчинг групп GQA, когнитивное нуль-пространство и защиту от анти-стиринга, [#600](https://github.com/goodmai/basalt/pull/600)), разложение признаков `MAO-SNMF`, `weights_delta`, живые `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` и `introspect`. Каждый эксперимент — это отменяемый оверлей с TTL и журналом; веса на диске не изменяются никогда.
- **Бенчмарки, которые исполняют код модели.** Пятиступенчатая лестница задач, завершающаяся миссией Земля–Луна, запускает написанный моделью код на скрытых входных данных, а ARC-AGI оценивается по официальным правилам pass@2.

Подробнее: [инструменты исследования](docs/i18n/ru/research-tools.md) · [научные основы (95+ статей)](docs/i18n/ru/research-foundations.md) · [бенчмарки](docs/i18n/ru/benchmarks.md) · [флаги serve](docs/i18n/ru/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass в одном нажатии или клике

- **Нативное приложение SwiftUI поверх управляемого движка.** Создано для macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479)) на английском и русском языках ([#456](https://github.com/goodmai/basalt/pull/456)): тёплое открытие окна за 257 мс, 0 пробуждений в простое, 7.4 мс p95 на потоковый токен в переписке из 2 000 сообщений и задержка быстрого вызова `⌥Space` всего 40 мс ([#463](https://github.com/goodmai/basalt/pull/463)).
- **UI универсального конвертера, Hugging Face Hub и экспериментальные панели Studio.** Конвертируйте модели прямо в `ConvertModelSheet` (опции QAT/аудита запланированы [#616](https://github.com/goodmai/basalt/issues/616)), просматривайте и публикуйте модели на Hugging Face с SSE-телеметрией 10 Гц и загрузкой через Xet ([#587](https://github.com/goodmai/basalt/pull/587)); UI Video/Image Studio пока опирается на каркасы, перенос на реальные веса в [#824](https://github.com/goodmai/basalt/issues/824).
- **Профили Compose (`⌥⌘C`), локальный голос и запуск в 1 клик по `basalt://`.** Автоматически подбирает лучшие профили под объём RAM вашего Mac (`16–256 GB`, [#528](https://github.com/goodmai/basalt/pull/528)), обеспечивает локальный голос на реальных весах через Apple `SpeechAnalyzer` + `ZONOS3-Mini` (остальные TTS/дуплекс-движки — каркасы: [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)), поддерживает ссылки `basalt://run?model=...`, быстрый запрос по `⌥Space`, Быстрые команды (Shortcuts), Spotlight и нотаризованную упаковку в `.dmg`.


**Basalt.app: запущенный Compose и чат с инспектором** (macOS 27 Liquid Glass, тёмная и светлая темы):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Compose-профиль активен на движке" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — чат с открытым инспектором" width="49%"></picture></p>

Подробнее: [Basalt for Mac](docs/i18n/ru/mac-app.md)

---

## Быстрый старт

Требования: macOS 27+, Xcode 27.0+ / Swift 6.4 с Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`), Apple Silicon M1–M4, от 2 до 38 ГБ на диске в зависимости от модели. Подробные шаги, сборка из исходников и лаунчер `./basalt-claude` описаны в [docs/i18n/ru/install.md](docs/i18n/ru/install.md).

**Без Xcode и сборки — готовый бинарник для Apple Silicon в две строки** (macOS 27+, Apple Silicon; `mlx.metallib` внутри архива; первый запуск скачает модель на 12 ГБ, для лёгкого старта возьмите `goodmai/gemma-4-12B-it-qat-4bit`):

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

Стриминг MoE-модели на 37.7 ГБ на Mac с 24 ГБ или запуск полноценной мультимодельной системы Compose:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

Приложение для Mac из клона репозитория (при первом запуске автоматически регистрирует ссылки `basalt://` для запуска в 1 клик):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

Локальные модели на 4B–12B — не прямая замена передовым облачным моделям; они нужны для приватной, автономной, бесплатной агентной работы и гибридных локально-облачных систем. Команда `basalt fit` подскажет, что реально сможет запустить ваша машина. А в таблице моделей честно отмечено и то, что *сломалось*.

**Поставьте звезду**, если хотите видеть больше инструментов для MLX на Swift, и откройте issue со своим Mac и скоростью tok/s — [PR с добавлением строки в таблицу бенчмарков](docs/i18n/ru/benchmarks.md#benchmarks) приветствуются.

---

## Документация

> Переводы документации находятся в `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Тема | Документ |
|---|---|
| Установка, требования, сборка из исходников, `./basalt-claude` | [docs/i18n/ru/install.md](docs/i18n/ru/install.md) |
| Команды CLI, флаги `serve`, кэш промптов, CacheBlend, PV-Tuning | [docs/i18n/ru/commands.md](docs/i18n/ru/commands.md) |
| REST API: безопасность, управление моделями, OpenAI, Anthropic, изображения, SSE, OpenMetrics, Swagger | [docs/i18n/ru/rest-api.md](docs/i18n/ru/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDK, MCP для Claude Desktop и Cursor | [docs/i18n/ru/integrations.md](docs/i18n/ru/integrations.md) |
| Проверенные модели, стек `goodmai` на Hub и скачивание | [docs/i18n/ru/models.md](docs/i18n/ru/models.md) |
| Обзор возможностей, лестница бенчмарков, ARC-AGI, происхождение замеров | [docs/i18n/ru/benchmarks.md](docs/i18n/ru/benchmarks.md) |
| Пресеты пайплайнов и режимы памяти | [docs/i18n/ru/pipelines.md](docs/i18n/ru/pipelines.md) |
| Облачные решения: Gemini Decision 1, мультимодальные медиа, учитель калибровки | [docs/i18n/ru/cloud-decisions.md](docs/i18n/ru/cloud-decisions.md) |
| Справочник и замеры `basalt compose` | [docs/i18n/ru/compose.md](docs/i18n/ru/compose.md) |
| Basalt for Mac и диплинки `basalt://` | [docs/i18n/ru/mac-app.md](docs/i18n/ru/mac-app.md) |
| Model X-Ray (Glass-Box), рентген модели, телеметрия, эксперименты, самообучение, дистилляция | [docs/i18n/ru/research-tools.md](docs/i18n/ru/research-tools.md) |
| Математические и научные основы (85+ статей и благодарности) | [docs/i18n/ru/research-foundations.md](docs/i18n/ru/research-foundations.md) |
| Структура проекта, архитектурные заметки, скрипты, зависимости | [docs/i18n/ru/architecture.md](docs/i18n/ru/architecture.md) |
| Паттерны архитектуры и модули (на русском) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| Облако: настройка OpenRouter, оптимизация затрат, сравнение моделей | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Работа над basalt с AI-агентами | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| Дорожная карта, политика конфиденциальности | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Заметки по агентным CLI, чеклисты, спецификации (на русском) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| Участие в разработке, список изменений | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Лицензия

[MIT](LICENSE) © 2026 goodmai

Веса моделей **не** покрываются этой лицензией — у каждой модели на HuggingFace действуют собственные условия.
