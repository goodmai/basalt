<p align="center"><img src="images/logo.svg" alt="شعار basalt" width="128"></p>

# basalt — جهاز Mac الخاص بك أصبح الآن مختبر الذكاء الاصطناعي.

> شغّل ودرّب وكمِّم وركّب وحلّل من الداخل نماذج اللغة الكبيرة المفتوحة (LLMs) ونماذج التحويل العصبي للنص إلى كلام (TTS) والتعرف على الكلام (ASR) والتعرف الضوئي على النصوص (OCR) ونماذج الرؤية (مع هياكل أولية للصور والفيديو وTTS) على Apple Silicon. ملف تنفيذي واحد بلغة Swift 6.4 يتحدث **واجهات OpenAI API وAnthropic API وMCP**، ويعلوه تطبيق أصيل لنظام macOS 27 Liquid Glass. دون Python وقت التشغيل، ودون اتصال بالسحابة إلا إذا طلبت ذلك.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · **العربية** · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **المونوغراف 1:** [تطور معماريات الشبكات العصبية، 1958–2027](docs/monograph/evo.ar.md) تأليف Aleksei Boklag، باللغات الرسمية الست للأمم المتحدة ([الكل](docs/monograph/README.md)) · **كتاب التمارين:** ما يشغّله `basalt` فعليًا منها، قائمة التحقق [#816](https://github.com/goodmai/basalt/issues/816)

📖 **المونوغراف 2:** [التطور الزمني لأساليب الضبط الدقيق للشبكات العصبية، 2018–2027](docs/monograph/finetune.ar.md) تأليف Aleksei Boklag، باللغات الرسمية الست للأمم المتحدة ([الكل](docs/monograph/README.md)) · **كتاب التمارين:** ما يشغّله `basalt` فعليًا منها، قائمة التحقق [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **المونوغراف 3:** [القابلية للتفسير عبر تفاعلات السمات والنماذج الجمعية، 2006–2027](docs/monograph/additive.ar.md) تأليف Aleksei Boklag، باللغات الرسمية الست للأمم المتحدة ([الكل](docs/monograph/README.md)) · **كتاب التمارين:** ما يشغّله `basalt` فعليًا منها، قائمة التحقق [#1175](https://github.com/goodmai/basalt/issues/1175)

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

<p align="center"><img src="images/models-hive.svg" alt="نماذج مفتوحة يشغّلها basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>يشغّل نماذج مفتوحة الأوزان على Apple Silicon. المتحقَّق من قيم logits لها هنا: Gemma 4 وQwen3.8 وLFM2.5 (الجدول أدناه)؛ والمقاسة والمحزَّمة في <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>: Ornith وBonsai وQwen3.6-35B-A3B وDeepSeek-OCR-2 وOpenJev وLaya (انظر <a href="docs/models.md#verified-models">جدول النماذج</a>)؛ بينما تتوافق gpt-oss وLlama مع MLX. الشعارات علامات تجارية لمالكيها وتُعرض لبيان التوافق فقط. نماذج Anthropic مغلقة الأوزان ولذلك لا تظهر هنا؛ وتُدعَم <i>واجهة</i> Anthropic ليتواصل Claude Code مع نموذج محلي.</sub></p>

**خمس قدرات في مستودع واحد:** خادم استدلال محلي تتخاطب معه أدواتك مباشرة، تقطير LoRA وضبط ما بعد التكميم، مكافئ `docker-compose` للأنظمة متعددة النماذج، مجهر `Model X-Ray (Glass-Box)` حي لمراقبة ما يجري داخل النموذج، وتطبيق Mac أصيل يضع كل ذلك على بُعد اختصار لوحة مفاتيح واحد.

**فحص مقابل قيم `logits` المرجعية عند كل تعديل** على مسار الاستدلال: يعيد [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) تشغيل المحفزات المسجَّلة ويفشل فور تغيّر أي رمز جشع أو قيمة logit. وتوجد القيم المرجعية لعائلات `qwen3` و`qwen3_5` و`gemma4` و`lfm2` و`nemotron_h` (الكثيفة وMoE) في [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits).

| نموذج باختبار golden | الفئة المعمارية | المثبِّت المرجعي |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | انتباه نافذة منزلقة + انتباه كامل، MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | انتباه هجين خطي/كامل، كثيف | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | هجين التفاف + انتباه، MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | هجين RDA + NoPE Gated MLA + Helmert mHC + PLE v2، كثيف | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | هجين RDA + NoPE Gated MLA + Helmert mHC + SiTU + توجيه الجهد، MoE (128 خبيرًا، top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### تشغيل بنقرة واحدة من [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) (أكثر من 65 نموذجًا متحققًا منها)

تحمل كل بطاقة نموذج تحت [`goodmai`](https://huggingface.co/goodmai) زر **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) يفتح `Basalt.app` عبر `basalt://run?model=...` أو يطبع أمر `basalt serve` / `basalt compose` الدقيق:

**أبرز الاختيارات** لأجهزة Mac بذاكرة `24–64 GB`؛ القائمة الكاملة داخل القسم القابل للطي أسفل الجدول.

| النموذج / الحزمة | الدور وبصمة الذاكرة على Mac بذاكرة `24 GB` | التشغيل |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | نموذج 12B QAT يومي للمحادثة والرؤية والصوت (`~7.6 GB`، `Ladder 4/5` + `Lunar 6/6`)؛ `--mtp` مع `google/gemma-4-12B-it-assistant` يسرّع فك الترميز ≈`1.7×` ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`)، متحقق باختبار golden (`14.9 GB`، `56–63 tok/s`، `Ladder 4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B كثيف PV-MACaQ بدقة `3.2 bpw` لجهاز Mac بذاكرة `24 GB` (`15.1 GB`، `14.1 tok/s`، `Ladder 4/5` + `Lunar 4/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B كثيف PV-MACaQ 4-bit (`15.3 GB`، `11.6 tok/s p50`، `Ladder 4/5`)؛ مقابل BF16: `KL 0.0145`، `top-1 96.7%`، `PPL +1.4%` ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B كثيف PV-MACaQ 3-bit، `Ladder 5/5` (`11.5–12.4 GB`، `15.6–16.7 tok/s`)؛ مقابل BF16: `KL 0.057` مقابل `0.095` لـ 3-bit العادي ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`، `64–75 tok/s` مع `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE بحجم `37.7 GB` يُبثّ من SSD بسرعة `8.77 tok/s` مع صفر swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B ثلاثي Hadamard بحجم `7.4 GB`، `27.1 tok/s` مع `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B MoE هجين التفاف + انتباه، متحقق باختبار golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | حزمة Compose الموصى بها لذاكرة `24 GB` (Chat + ZONOS3 TTS؛ مع ربط `Kokoro-82M` و`F5-TTS v1` [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>القائمة الكاملة (16 نموذجًا + حزمة Compose واحدة)</summary>

| النموذج / الحزمة | الدور وبصمة الذاكرة على Mac بذاكرة `24 GB` | التشغيل |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | نموذج 12B QAT يومي للمحادثة والرؤية والصوت (`~7.6 GB`، `Ladder 4/5` + `Lunar 6/6`)؛ `--mtp` مع `google/gemma-4-12B-it-assistant` ≈`1.7×` ([#935](https://github.com/goodmai/basalt/issues/935)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`)، متحقق باختبار golden (`14.9 GB`، `56–63 tok/s`، `Ladder 4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B كثيف PV-MACaQ بدقة `3.2 bpw` لجهاز Mac بذاكرة `24 GB` (`15.1 GB`، `14.1 tok/s`، `Ladder 4/5` + `Lunar 4/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B كثيف PV-MACaQ 4-bit (`15.3 GB`، `11.6 tok/s p50`، `Ladder 4/5`)؛ مقابل BF16: `KL 0.0145`، `top-1 96.7%`، `PPL +1.4%` ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B كثيف PV-MACaQ 3-bit، `Ladder 5/5` (`11.5–12.4 GB`، `15.6–16.7 tok/s`)؛ مقابل BF16: `KL 0.057` مقابل `0.095` ([#958](https://github.com/goodmai/basalt/issues/958)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`، `64–75 tok/s` مع `#628` switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw شبكي (`10.0 GB`، `16k PPL 4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO i-quant أصيل (`11.8 GB`، `PPL 4.17`، `300/300 System One`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE بحجم `37.7 GB` يُبثّ من SSD بسرعة `8.77 tok/s` مع صفر swap | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B ثلاثي Hadamard بحجم `7.4 GB`، `27.1 tok/s` مع `--mtp` | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B MoE هجين التفاف + انتباه، متحقق باختبار golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **جديد** · 1.7B هجين (`lfm3`)، تفكير عبر `enable_thinking`؛ `156–170 tok/s`، ذروة GPU `1.16 GB` ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **جديد** · 2B رؤية-لغة (`lfm3_vl`)، `138–157 tok/s`، ذروة GPU `1.72 GB`، OCR متحقق ([#971](https://github.com/goodmai/basalt/issues/971), [#973](https://github.com/goodmai/basalt/pull/973)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | تحويل نص إلى كلام عصبي `44.1 kHz` عبر 43 لغة (`2.24 GB`، `RTF 0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR بمشفّر رؤية وتقطيع رسمي `768` (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | مقرر System One محلي بحجم 9B (دقة `98.9%`، خفض `77%` من رموز LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | حزمة Compose الموصى بها لذاكرة `24 GB` (Chat + ZONOS3 TTS؛ مع ربط `Kokoro-82M` و`F5-TTS v1` [#821](https://github.com/goodmai/basalt/issues/821), [#903](https://github.com/goodmai/basalt/issues/903)) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### الجديد في الإصدار v0.16.0 ([سجل التغييرات](CHANGELOG.md))

- **تسريع Raon-1 و`MACaQ e-means` ومجموعة جودة التكميم.** نوى Metal مدمجة `MLA/RDA/SiTU` ترفع `Raon-1-nano-mlx` من `63.39 → 94.44 tok/s` (**+49.0%**) و`Raon-1-mini-mlx` من `38.86 → 46.56 tok/s` (**+19.8%**، و`47.19` مع `--speculative-lookup`، [#1112](https://github.com/goodmai/basalt/issues/1112))؛ يقلل `macaq-lv:4:64` تباعد KLD بمقدار **3.21×** مقارنة بـ `affine:4:64` (`0.0573` مقابل `0.1838`، [#929](https://github.com/goodmai/basalt/issues/929))؛ ويقيّم `.bqrf` `basalt quality reference|score` الأوزان وذاكرة KV ([#958](https://github.com/goodmai/basalt/issues/958)).
- **TTS بأوزان حقيقية وSage-A1.5 وYaRN وذاكرة MoE حتمية.** تحميل صارم لـ `Kokoro-82M-bf16` (**`RTF 0.034–0.062`**، و**`0.000` WER** عبر `whisper-large-v3-turbo`) و`CosyVoice 3` و`F5-TTS` ([#821](https://github.com/goodmai/basalt/issues/821))؛ بث `Sage-A1.5` MoE بسرعة `50.5 tok/s` + علم `verification` ([#980](https://github.com/goodmai/basalt/issues/980))؛ `--rope-yarn 2` على Qwen 3.8 (`524K`، `-0.57%`) مع تراجع Gemma 4 ([#729](https://github.com/goodmai/basalt/issues/729))؛ تحجيم حتمي لذاكرة MoE (`10.50 GiB`، إصابة `96.0%`) + حفظ `--expert-profile` بصلاحية `0o600` ([#925](https://github.com/goodmai/basalt/issues/925), [#957](https://github.com/goodmai/basalt/issues/957)).
- **إعادة الكتابة الذاتية v3 وBasaltWSC وBasaltDKE وPlatonic Reasoning.** نجاح `basalt selfedit` على `gemma-4-12B` و`Qwen3.8-27B` بصفر أخطاء محلّل ([#1070](https://github.com/goodmai/basalt/issues/1070))؛ مسودة `.bwst` دون فقدان ومحول Mode B ([#1036](https://github.com/goodmai/basalt/issues/1036)–[#1038](https://github.com/goodmai/basalt/issues/1038))؛ `basalt dke recompile|bench` بفارق `0.0000` في PPL المتماثل ([#1033](https://github.com/goodmai/basalt/issues/1033))؛ جسر Ridge-Procrustes عبر الوسائط (`basalt platonic`، [#1101](https://github.com/goodmai/basalt/issues/1101)).
- **جراحة الرموز ومراقبة CoT وحملات Evolve 1–4.** `audit-vocab`/`heal-vocab` دون تحميل كامل ([#981](https://github.com/goodmai/basalt/issues/981))، `basalt bench monitorability` و`--reasoning-monitor` ([#928](https://github.com/goodmai/basalt/issues/928))، و`integrations/evolution/` مع الإيصالات و`/v1/compose/plan` واختبار Shared-KV وتصعيد L2/L3 ([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979)).
- **موجات التدريب الكاملة للمونوغراف 2 وجولات التدقيق 1–3 + Gate C.** STE QAT/QAD/QARL وLoftQ/QA-LoRA/QPiSSA/IR-QLoRA وGaLore/Q-GaLore وZeRO-2/DiLoCo/GEPA وRLVR (RLOO/GDPO) وPPO-ptx وEdge0-120B/145B وحاويات OCI `cr.hf.co` وأكثر من 120 إصلاح تدقيق ([#1155](https://github.com/goodmai/basalt/pull/1155)–[#1167](https://github.com/goodmai/basalt/pull/1167)).
- **Qwen4-35B-A3B MACaQ والنوى المدمجة.** يفكّ `goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX` (`qwen4_moe`، `16.15 GB` نشطًا على Mac بذاكرة `24 GB`) بسرعة **`34.27` tok/s** (`128.95 tok/s` prefill، TTFT `0.359 s`، `0` حالات غير منتهية، [#1205](https://github.com/goodmai/basalt/issues/1205)) عبر نوى Metal المدمجة لـ Qwen4 وموجّه MoE المتناثر و`NR=4` `MACaQFusedMatmul` ([#1232](https://github.com/goodmai/basalt/pull/1232)).
- **المونوغراف 3 (`#1175`) الموجات 11–14 + BSL-101 (`#1217`) وخارطة Wave 15.** **21 / 28** طريقة من الملحق C فعّالة عبر `basalt xray` (`glassbox`) و`basalt models circuit` و`basalt models train --data-valuation` و`basalt verify` (`FP64 BPB_canon`) وMCP وREST (`/v1/xray/*`, `/v1/explain/*`): `Auto-Rubric` و`SARM` و`SHAP-RM` و`Poly/Odd/ProxySHAP` وEBM KL وCausal PC و`TextGenSHAP`/أمانة CoT و`FIxLIP` والتحكم بالمفاهيم `CB-AE` و`Data Shapley` و`TensorTopologyScanner` و`screen` و`amortized` و`fanova` و`causal-explain` و`explain-graph` و`vision-concepts` و`survival`؛ وتُتمّ نماذج GAM الجدولية في Wave 15 (`#1203`/`#1204`) النسبة الكاملة **28 / 28**.
---

## الاستدلال: نموذج 40B MoE بسرعة 67 tok/s، و27B في 7.4 GB، و37.7 GB MoE بصفر swap — خلف واجهات API التي تستخدمها

- **Claude Code على GPU جهازك في سطر واحد.** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — دون لمس مفتاحك الحقيقي. وتتصل حزم OpenAI وOpenCode وContinue وCline وaider عبر OpenAI API، بينما يتصل Claude Desktop وCursor عبر MCP (مع `--mcp-enable` / `--mcp-disable`، [#488](https://github.com/goodmai/basalt/pull/488)).
- **سرعة فائقة على المحمول.** على M4 Pro بذاكرة `24 GB`: يفكّ `Flint-40B-A2.5B` (`oQ3e`) بسرعة `67.02 tok/s` في `17.61 GB` ([#522](https://github.com/goodmai/basalt/pull/522))؛ ويصل `Ornith-1.5-35B-A3B-MACaQ-3bit` إلى `64–75 tok/s` في `14.6 GB` بنواة `MACaQSwitchLinear` WHT + `gatherQuantizedMM` (`3.41×` أسرع لنواة MoE، [#628](https://github.com/goodmai/basalt/pull/628))؛ ويحقق `Qwen3.5-9B-PV-MACaQ-4bit` سرعة `43.2 tok/s` p50 (`+52%` سرعة، `−33%` ذاكرة)؛ ويُلائم `Gemma-4-31B-it-PV-MACaQ-3.2bpw` حجم `15.1 GB` (`14.1 tok/s`، `Ladder 4/5` + `Lunar 4/6`)؛ ويعمل Ternary Bonsai 2 27B في `7.4 GB` بسرعة `27.1 tok/s` مع `--mtp` و`31–38 tok/s` مع prompt lookup ([#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263))؛ وتُنفَّذ نقاط `.gguf` GSQ-RCO / `i-quant` مباشرة على نوى Metal مخصصة ([#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)).
- **نماذج أكبر من RAM دون أي swap.** يبثّ `Qwen3.6-35B-A3B-8bit` (`37.7 GB`) على Mac بذاكرة `24 GB` بسرعة `8.77 tok/s` عبر POSIX AIO واستباق خبراء SSD بـ `LIO_NOWAIT` (`--expert-streaming`، [#477](https://github.com/goodmai/basalt/pull/477), [#516](https://github.com/goodmai/basalt/pull/516)) مع ذاكرة KV طبقية L0/L1/L2 ([#627](https://github.com/goodmai/basalt/pull/627)).
- **فك الترميز التخميني والتجريبي.** يمنح prompt lookup تسريعًا `1.84–2.66×` على Bonsai 2 27B و`3.45–3.62×` على Gemma 4 12B دون تغيير المخرج الجشع ([#239](https://github.com/goodmai/basalt/pull/239), [#265](https://github.com/goodmai/basalt/pull/265))؛ وتعمل أعلام `--mtp` و`--experimental-smallm-kernel` ([#208](https://github.com/goodmai/basalt/issues/208)) و`--experimental-dllm` (`llada`، [#819](https://github.com/goodmai/basalt/issues/819)) و`--experimental-loop-exit` ([#820](https://github.com/goodmai/basalt/issues/820)).
- **الدور التالي يكلّف رموزه الجديدة فقط.** ذاكرة تخزين مؤقت للمحفزات بشجرة البادئات حتى للنماذج الهجينة: على `Ornith-1.5-9B` مع محفز `12.6k` رمز، يستغرق الدور الثاني ~1 ثانية بدل ~36 ثانية ([#82](https://github.com/goodmai/basalt/pull/82)).
- **سياقات طويلة في ذاكرة أقل.** تكميم KV بمناطق دقيقة (`4|8|k8v4` + `KVarN` + `QJL` 1-bit + `ChanMix`/`ThinKV` + `HeadKV` + `RQ-KV` + `turbo*` + `polar4`، [#472](https://github.com/goodmai/basalt/pull/472), [#602](https://github.com/goodmai/basalt/pull/602)): يبلغ محفز `16k` ذروة `1.03 GB` بدل `3.11 GB` على Qwen3-4B ([#159](https://github.com/goodmai/basalt/pull/159)).
- **TTS وASR وOCR والرؤية — وهياكل الوسائط الأولية.** الخلفيات المتحققة بأوزان حقيقية: `Zyphra/ZONOS3-Mini-hf` (`44.1 kHz`، 43 لغة)، `Kokoro-82M-bf16`، `F5-TTS v1` + `Vocos-24kHz`، `Nemotron Transcribe` / Apple `SpeechAnalyzer` (`--speech-analyzer`)، `DeepSeek-OCR-2` ([#476](https://github.com/goodmai/basalt/pull/476))، وVLMs (Gemma 4 وQwen3.5). بينما تعمل استوديوهات الفيديو والصور والموسيقى (`LTX-2.5` و`Wan 2.2` و`FLUX.3` و`ACE-Step 1.5`) وبعض محركات TTS كـ**هياكل أولية (scaffolds)** الآن ([#824](https://github.com/goodmai/basalt/issues/824), [#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)).
- **مكدس محلي متكامل + حزمة Swift SDK.** استدعاء الأدوات والمخرجات المقيدة (`XGrammar`) و`/v1/embeddings` و`/v1/rerank` وحزمة `BasaltFoundationModels` ([#606](https://github.com/goodmai/basalt/pull/606)) وتنزيلات Xet ([#587](https://github.com/goodmai/basalt/pull/587)) وتبديل محولات LoRA/PHM/OFT لكل طلب ومستويات LAN قبل السحابة ([#480](https://github.com/goodmai/basalt/pull/480)).
- **PV-MACaQ 3-bit يلائم 27B على `24 GB`.** يجتاز `Qwen3.8-27B-PV-MACaQ-3bit` معيار Official Ladder `5/5` (`lunar 6/6`) في `11.5–12.4 GB` بسرعة `15.6–16.7 tok/s` على M4 Pro، وتعمل `--kv-bits kvarn|kvarn-qjl` و`--attention-backend moba` مع `basalt serve` ([#632](https://github.com/goodmai/basalt/issues/632), [#634](https://github.com/goodmai/basalt/issues/634)).

التفاصيل: [واجهة REST API](docs/rest-api.md) · [التكاملات](docs/integrations.md) · [الأوامر والأعلام](docs/commands.md) · [النماذج](docs/models.md) · [المعايير](docs/benchmarks.md)

## التدريب والتكميم: محوّل شامل من أي صيغة لأخرى وPV-MACaQ وLoRA/PHM/OFT

- **محوّل التكميم الشامل (`basalt models convert`).** التحويل المتبادل بين `affine` و`mixed` و`mxfp4` و`nvfp4` و`nf4` و`MACaQ` و`FlatQuant` و`LIRQuant` و`SINQ`/`A-SINQ`/`EAQuant` و`QTIP` (`2.0–3.0 bpw`) و`GSQ-RCO` و`.gguf` i-quants و`MACaQ-R` — موحَّدًا عبر CLI وREST `/v1/models/convert*` وواجهة `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning وPV-MACaQ بعد التكميم.** يوازن `basalt models convert --to macaq:affine:4:64 --pv-tune` بين تحديثات المقياس/الإزاحة المستمرة وصقل هسي المتقطع على كتل Walsh–Hadamard: على `Qwen3.5-9B` يخفض الذاكرة `33%` ويسرّع فك الترميز `+52%` مع تكافؤ `4/5` (`valKL = 0.0044`) ([#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)).
- **التقطير والتدريب اللاحق ومعايرة العنقود.** يدعم `basalt models distill` و`basalt models train` محولات `lora` و`phm` و`oft` و`ADPO` المدمج و`basalt cluster` عبر عدة أجهزة Mac ([#501](https://github.com/goodmai/basalt/pull/501), [#565](https://github.com/goodmai/basalt/issues/565)).
- **التدريب أثناء الخدمة مع بوابة جودة.** `distill` عبر MCP بتقاسم الوقت، و`train_experts` على الإجابات المتحقَّق منها فقط، و`train-jepa`، والتراجع الدقيق بالبت عند تدهور KL أو PPL.

التفاصيل: [أوامر التدريب](docs/commands.md) · [التدريب الذاتي وبوابة الجودة](docs/research-tools.md#self-training-train_experts)

## Compose: ملف `basalt.yaml v2.2` التصريحي والحوكمة و117 ملف عتاد

- **`docker-compose` للنماذج (`basalt.yaml v2.2`).** نماذج محلية وسحابية، مخطط إزالة تكرار RAM، أوضاع ذاكرة `resident` / `on-demand` / `sequential`، توجيه `BusinessOrchestrator`، ذاكرة دلالية `LANTERN`، بوابة موافقة بشرية `HITL` (`/v1/mcp/approvals`)، ونواة المعرفة الرمزية `SymbolicKnowledgeGraph` ([#607](https://github.com/goodmai/basalt/pull/607), [#626](https://github.com/goodmai/basalt/pull/626)).
- **117 ملفًا مدمجًا لكل جهاز Mac (`16 GB` إلى `256 GB`).** تسع فئات ذاكرة موحدة × 13 نمط تشغيل بأمر واحد (`basalt compose up 24gb-voice-zonos`، [#528](https://github.com/goodmai/basalt/pull/528)).
- **يرفض ما لا يتسع، ويحدّث حيًّا.** يفحص `basalt compose plan` الأحجام من Hub قبل التنزيل، ويدعم `compose diff` / `compose up` التحديث الساخن و`compose bench` ([#505](https://github.com/goodmai/basalt/pull/505)).
- **محكّمات محلية وتوجيه معاير وميزانيات سحابية.** يحقق `OpenJev-Flash-9B-4bit` دقة فرز `98.9%` مع خفض رموز LLM بنسبة `77%` ([#465](https://github.com/goodmai/basalt/pull/465))، وتلتزم بوابة `CalibratedRouterGate` + `Gemini Decision 1` بسقوف الإنفاق اليومية ([#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)).

التفاصيل: [مرجع compose](docs/compose.md) · [أوضاع الذاكرة](docs/pipelines.md) · [قرارات السحابة](docs/cloud-decisions.md)

## الأبحاث: تشريح النموذج أثناء تشغيله

- **Model X-Ray (Glass-Box)، والإسناد لكل رمز وبوابات بيلناب المعرفية.** `model_describe` ([#630](https://github.com/goodmai/basalt/pull/630))، و`model_tensors`، و`model_tensor`، و`kv_inspect`، و`trace_run`، و`trace_tokens`، ولوغاريتمات الاحتمال ومخاطر الهلوسة على `/v1/xray/tokens` ([#613](https://github.com/goodmai/basalt/pull/613))، وقابلية التفسير `xray` (`glassbox`) من المونوغراف 3 (**21 / 28** فعّالة في الموجات 11–14: `SARM`، `SHAP-RM`، `Poly/Odd/ProxySHAP`، EBM KL وCausal PC، `TextGenSHAP`/CoT، `FIxLIP`، `CB-AE`، `screen`، `amortized`، `fanova`، `causal-explain`، `explain-graph`، `vision-concepts`، `survival`، و`TensorTopologyScanner`؛ وتبلغ **28 / 28** مع الموجة 15 `#1203`/`#1204`، [#1175](https://github.com/goodmai/basalt/issues/1175))، و`Score d'influence` ([#622](https://github.com/goodmai/basalt/pull/622))، وأطياف Marchenko–Pastur، وحالات Belnap `SIXTEEN_3` ([#500](https://github.com/goodmai/basalt/pull/500))، وOpenMetrics على `/api/v1/metrics` ([#458](https://github.com/goodmai/basalt/pull/458)).
- **جراحة قابلة للعكس ودوائر ميكانيكية.** عبر `serve --research-tools`: `intervene` ([#600](https://github.com/goodmai/basalt/pull/600)) و`MAO-SNMF` و`weights_delta` و`tensor_pack`/`tensor_unpack` و`activation_contrast` و`steer_search`/`steer_commit` و`experiment_compare` و`introspect`. كل تجربة طبقة قابلة للإلغاء بمدة صلاحية وسجل دون تعديل الأوزان على القرص.
- **معايير تنفّذ شيفرة النموذج.** سُلّم من خمس درجات ينتهي بمهمة أرض–قمر على مدخلات غير مرئية، ومعيار ARC-AGI بقواعد `pass@2` الرسمية.

التفاصيل: [أدوات البحث](docs/research-tools.md) · [الأسس البحثية (أكثر من 95 ورقة)](docs/research-foundations.md) · [المعايير](docs/benchmarks.md) · [أعلام serve](docs/commands.md)

## Basalt for Mac: واجهة macOS 27 Liquid Glass بضغطة مفتاح أو نقرة واحدة

- **تطبيق SwiftUI أصيل فوق محرك مراقَب.** مصمَّم لـ macOS 27 Liquid Glass ([#479](https://github.com/goodmai/basalt/pull/479)) بالإنجليزية والروسية ([#456](https://github.com/goodmai/basalt/pull/456)): فتح نافذة ساخن خلال `257 ms`، `0` إيقاظات في الخمول، `7.4 ms p95` لكل رمز متدفق في محادثة من 2,000 رسالة، و`40 ms` لاستدعاء `⌥Space` ([#463](https://github.com/goodmai/basalt/pull/463)).
- **واجهة المحوّل الشامل وHugging Face Hub ولوحات Studio التجريبية.** تحويل مباشر في `ConvertModelSheet` ([#616](https://github.com/goodmai/basalt/issues/616))، وتصفّح/نشر عبر Xet وSSE بتردد `10 Hz` ([#587](https://github.com/goodmai/basalt/pull/587))، ومعاينة Video/Image Studio ([#824](https://github.com/goodmai/basalt/issues/824)).
- **ملفات Compose (`⌥⌘C`) والصوت المحلي والتشغيل بنقرة واحدة عبر `basalt://`.** توصية تلقائية لفئة ذاكرة Mac (`16–256 GB`، [#528](https://github.com/goodmai/basalt/pull/528))، وصوت محلي عبر Apple `SpeechAnalyzer` + `ZONOS3-Mini` و`Kokoro-82M` و`F5-TTS v1`، وروابط `basalt://run?model=...`، وShortcuts، وSpotlight، وحزم `.dmg` موثّقة.

**Basalt.app: تشغيل Compose على المحرك والمحادثة مع الفاحص** (macOS 27 Liquid Glass، الداكن والفاتح):

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — ملف Compose نشط على المحرك" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — المحادثة مع الفاحص المفتوح" width="49%"></picture></p>

التفاصيل: [Basalt for Mac](docs/mac-app.md)

---

## البدء السريع

المتطلبات: macOS 27+، Xcode 27.0+ / Swift 6.4 مع سلسلة أدوات Metal (`xcodebuild -downloadComponent MetalToolchain`)، معالج Apple Silicon M1–M4، ومساحة قرص `2–38 GB` حسب النموذج. الخطوات الكاملة والبناء من المصدر ومشغّل `./basalt-claude` في [docs/install.md](docs/install.md).

**دون Xcode ودون بناء — شغّل الملف التنفيذي الجاهز لـ Apple Silicon في سطرين** (`mlx.metallib` مضمَّن داخل الأرشيف؛ التشغيل الأول ينزّل نموذج `12 GB`، أو استخدم `goodmai/gemma-4-12B-it-qat-4bit` لبداية أخف):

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

بثّ نموذج MoE بحجم `37.7 GB` على Mac بذاكرة `24 GB`، أو شغّل منظومة Compose متعددة النماذج:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

تشغيل تطبيق Mac من نسخة المستودع (يسجّل روابط `basalt://` تلقائيًا عند أول فتح):

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

النماذج المحلية بحجم `4B–12B` ليست بديلًا مباشرًا لنماذج القمة السحابية — بل هي للعمل الوكيلي الخاص دون اتصال وبكلفة صفرية، وللأنظمة الهجينة محلي/سحابي. يخبرك `basalt fit` بما يستطيع جهازك تشغيله فعليًا، ويوضح جدول النماذج ما *تعثّر* أيضًا.

**أضف نجمة للمشروع** إذا أردت المزيد من أدوات MLX الأصلية بلغة Swift، وافتح issue بمواصفات Mac وسرعة `tok/s` لديك — ونرحب بـ [طلبات الدمج لإضافة صف إلى جدول المعايير](docs/benchmarks.md#benchmarks).

---

## الوثائق

> تتوفر وثائق مترجمة تحت `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| الموضوع | الوثيقة |
|---|---|
| التثبيت والمتطلبات والبناء من المصدر و`./basalt-claude` | [docs/install.md](docs/install.md) |
| أوامر CLI وأعلام `serve` وذاكرة المحفزات وCacheBlend وPV-Tuning | [docs/commands.md](docs/commands.md) |
| واجهة REST API: الأمان وإدارة النماذج وOpenAI وAnthropic والصور وSSE وOpenMetrics وSwagger | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code وOpenCode وOpenAI SDKs وMCP لـ Claude Desktop وCursor | [docs/integrations.md](docs/integrations.md) |
| النماذج المتحققة وحزمة `goodmai` على Hub والتنزيل | [docs/models.md](docs/models.md) |
| نظرة عامة على الميزات وسُلّم المعايير وARC-AGI والمصدر | [docs/benchmarks.md](docs/benchmarks.md) |
| القوالب الجاهزة للأنابيب وأوضاع الذاكرة | [docs/pipelines.md](docs/pipelines.md) |
| القرارات السحابية: Gemini Decision 1 والوسائط ومعلم المعايرة | [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| مرجع `basalt compose` والقياسات | [docs/compose.md](docs/compose.md) |
| Basalt for Mac والروابط العميقة `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box) والقياس عن بُعد والتجارب والتدريب الذاتي والتقطير | [docs/research-tools.md](docs/research-tools.md) |
| الأسس الرياضية والعلمية (أكثر من 85 ورقة وشكر وتقدير) | [docs/research-foundations.md](docs/research-foundations.md) |
| بنية المشروع وملاحظات المعمارية والسكربتات والاعتماديات | [docs/architecture.md](docs/architecture.md) |
| أنماط المعمارية والوحدات (بالروسية) | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| السحابة: إعداد OpenRouter وتحسين التكلفة ومقارنة النماذج | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| العمل على basalt مع وكلاء الذكاء الاصطناعي | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| خارطة الطريق وسياسة الخصوصية | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| ملاحظات بحثية حول أدوات الوكلاء وقوائم التحقق والمواصفات (بالروسية) | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| المساهمة وسجل التغييرات | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## الترخيص

[MIT](LICENSE) © 2026 goodmai

أوزان النماذج **غير** مشمولة بهذا الترخيص — لكل نموذج على HuggingFace شروطه الخاصة.
