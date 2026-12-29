<p align="center"><img src="images/logo.svg" alt="شعار basalt" width="128"></p>

# basalt — جهاز Mac الخاص بك أصبح الآن مختبر الذكاء الاصطناعي.

> شغّل ودرّب وكمّم وركّب وحلّل نماذج اللغة الكبيرة (LLMs) المفتوحة، ونماذج الرؤية واللغة (VLMs)، ونماذج الانتشار (DiTs) للصور/الفيديو/الموسيقى، ونماذج التجزئة، ونماذج تحويل النص إلى كلام العصبية (TTS)، والتعرف التلقائي على الكلام (ASR)، والتعرف الضوئي على الحروف (OCR) على Apple Silicon. ملف تنفيذي واحد بلغة Swift 6.4 يتحدث **OpenAI API وAnthropic API وMCP**، مع تطبيق macOS 27 Liquid Glass أصلي في الواجهة. دون Python أثناء التشغيل. ودون سحابة إلا إذا طلبت ذلك.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · **العربية** · [Kiswahili](README.sw.md) · **[الموقع الإلكتروني — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **غير مرتبط بمشروع [jesdga95/basalt](https://github.com/jesdga95/basalt).** هذا المشروع — goodmai/basalt، المبني بلغة Swift وMLX لمعالجات Apple Silicon، وقيد التطوير منذ أبريل 2026 — لا علاقة له بمحرك الاستدلال C++/CUDA لوحدات معالجة الرسومات NVIDIA الذي اتخذ الاسم نفسه في أكتوبر 2026. سننتقل إلى اسم جديد في إصدار لاحق.

📖 **الدراسة البحثية 1:** [تطور معماريات الشبكات العصبية، 1958–2027](docs/monograph/evo.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · قائمة التحقق [#816](https://github.com/goodmai/basalt/issues/816)

📖 **الدراسة البحثية 2:** [التطور الزمني لأساليب الضبط الدقيق للشبكات العصبية، 2018–2027](docs/monograph/finetune.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **الدراسة البحثية 3:** [قابلية التفسير عبر تفاعلات الميزات والنماذج الجمعية، 2006–2027](docs/monograph/additive.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **الدراسة البحثية 4:** [معمارية MoE المعيارية، ودمج الخبراء، والتطعيم والتحكم في دورة الحياة (2024–2027)](docs/monograph/moe-experts.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · الملحمة [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **الدراسة البحثية 5:** [الجراحة في فضاء الأوزان، والإزالة الموجّهة، وإلغاء التعلّم وإحياء المعرفة ذات 4 بتات (2024–2027)](docs/monograph/weight-surgery.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **الدراسة البحثية 6:** [موجز الطليعة لشهر ديسمبر 2026 — التعبئة المسبقة دون التكعيبية، والانتباه المتناثر، وKV المختوم، وتوجيه MoE الآمن](docs/monograph/frontier-dec2026.ar.md) بقلم Aleksei Boklag، بـ 12 لغة ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **الدراسة البحثية 7:** [التصور ثلاثي الأبعاد وإسقاطات فضاءات الأوزان ومعماريات MoE ‏(2000–2027)](docs/monograph/weight-viz-3d.en.md) بقلم Aleksei Boklag، بالإنجليزية والروسية ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **الدراسة البحثية 8:** [مراجعة طليعة الذكاء الاصطناعي العالمية — 19 مجموعة عبر 11 لغة (ديسمبر 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) بقلم Aleksei Boklag، الأصل بالروسية ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **الدراسة البحثية 9:** [الذكاء الاصطناعي في العوالم ثلاثية ورباعية الأبعاد، ومحركات الألعاب والتوليد الزمكاني (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) بقلم Aleksei Boklag، الأصل بالروسية ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1813](https://github.com/goodmai/basalt/issues/1813) · التصنيف [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **الدراسة البحثية 10:** [التحسين الذاتي التكراري، وتوجيه التنشيطات، والإزالة الموجّهة وتكميم وكلاء الاستدلال (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) بقلم Aleksei Boklag، الأصل بالروسية ([الكل](docs/monograph/README.md)) · قائمة التحقق [#1829](https://github.com/goodmai/basalt/issues/1829) · التصنيف [#1312](https://github.com/goodmai/basalt/issues/1312)

[![الموقع الإلكتروني](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![الإصدار v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![إصدار CI](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![التدقيق الأمني](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![الترخيص: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![النماذج على HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![قابلية تحميل mlx-community LLM/VLM](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![تشغيل باستخدام Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![المنصة](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![السُلّم](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![مقاييس الجودة](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![منافذ التزامن](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![الاختبارات](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![الملفات ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![مصائد الأعطال](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![تكافؤ الترجمة EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![سلسلة التوريد](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![القيم المرجعية للّوجيتات](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="النماذج المفتوحة التي يشغّلها basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>يشغّل النماذج مفتوحة الأوزان على Apple Silicon. العائلات المُتحقق من لوجيتاتها أدناه؛ وتوجد الحزم المُتحقق منها في <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (انظر <a href="docs/models.md#verified-models">docs/models.md</a>). نماذج Anthropic مغلقة الأوزان وليست ضمن الخلية؛ بينما واجهة برمجة تطبيقات Anthropic <i>API</i> مدعومة بحيث يتواصل Claude Code مباشرة مع النماذج المحلية.</sub></p>

**خمسة أشياء في مستودع واحد:** خادم استدلال محلي يتحدث OpenAI/Anthropic/MCP، وتكميم شامل من أي صيغة إلى أي صيغة وتدريب LoRA/PV-MACaQ، وأداة `basalt compose` التصريحية متعددة النماذج، ومجهر حي **Model X-Ray (Glass-Box)** (`xray` / `glassbox`)، وتطبيق macOS 27 Liquid Glass أصلي.

### ما الجديد في v0.22.0 ([سجل التغييرات](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — بلغ متوسط سرعة DFlash2 في ثلاث مهام 79.18 رمزًا في الثانية. وفي مهمة تعديل الشيفرة نفسها زادت السرعة من 31.68 إلى 74.94 رمزًا في الثانية عند تفعيله.

### ما الجديد في v0.21.0 ([سجل التغييرات](CHANGELOG.md))

- **LookAtMyQuant (الموجات 1–4) وتكافؤ الأداء على M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** مترجم الحقيبة KL، وتضمينات Softmax-Fisher، ومعايرة مسارات التفكير، ونوى Metal لـ RHT Sylvester×Paley و SRAM trellis، وتفريغ NVMe لـ `k2v1`/`k2v1_disk`، وFloat64 LDLQ، والتحقق الشجري GDN، ومحملات `OpGraph`/`Turbo4` الأصلية (**`83.30 tok/s`** على `Turbo4-3.6GB` بنسبة **`96.6%`**؛ و **`124.09 tok/s`** على `gemma-4-e2b-it-4bit` متفوقاً على `donor-omlx` `121.44 tok/s`).
- **مرصد الأوزان ثلاثي الأبعاد، Step-JEPA وفرضيات PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** مرصد `BasaltMac` ثلاثي الأبعاد لتضاريس الأوزان وتوجيه MoE (6 أساليب) + 4 أدوات MCP `xray_*` (`90` إجمالاً / `55` تجريبية)، ونظام Step-JEPA الموحد، وتسريعات `H1`/`H2` (`141.75 tok/s` SLO على PHOTON-16x MACaQ 4-bit).
- **تحصين Magnitude، مراجعة `main` و GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** نموذج GigaChat4-37B-A4B مع DFlash2 (قبول `70.2%`، `26.33 tok/s` SLO، تقليل قراءة SSD بنسبة `-59.3%`)، وسياسات SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO)، وحماية الروابط الرمزية (`DJ-16`) و I/O غير حاصر (`DJ-9`) وحماية ReDoS (`DJ-21`).

### ما الجديد في v0.20.0 ([سجل التغييرات](CHANGELOG.md))

- **دعم Gemma-4 PHOTON-16x الأصلي وPrefill متجه بسرعة `2.8K tok/s` وحزم MACaQ 4/3 بت ([#1348](https://github.com/goodmai/basalt/issues/1348)، [#1368](https://github.com/goodmai/basalt/pull/1368)).** دعم أصلي غير متجانس لنموذج `PHOTONForCausalLM` مع `k_eq_v` و`v_norm` و`ProportionalRoPE` و`bos_latent`، وتعبئة مسبقة متجهة (`2,704–2,807 tok/s`)، وحماية `Conv1d` من التكميم، وتخزين مؤقت لمصفوفات Hessian في `MACaQRefiner`، وحزم M4 Pro **4-bit** (`8.40 GB`، `131.4 tok/s`، `10.06 GB` عند `35K`) و**3-bit** (`6.91 GB`، `139.4 tok/s`، `8.49 GB` عند `35K`).
- **7 محركات شطرنج أصلية على Swift SIMD + MLX GPU وداما GM v2 `512×8` NNUE وPlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322)، [#1323](https://github.com/goodmai/basalt/issues/1323)، [#1353](https://github.com/goodmai/basalt/pull/1353)، [#1357](https://github.com/goodmai/basalt/issues/1357)، [#1358](https://github.com/goodmai/basalt/issues/1358)، [#1363](https://github.com/goodmai/basalt/pull/1363)، [#1364](https://github.com/goodmai/basalt/pull/1364)، [#1366](https://github.com/goodmai/basalt/pull/1366)).** مقيّمات مدمجة لـ Stockfish وLc0 وMaia وMaia-2 وBerserk وKoivisto وClover وSearchless، مع TS-21 INT16 HalfKAv2 + LazySMP، ومجمّع XOR تزايدي للداما `512×8`، وجسر PlayStrategy.org الحي.
- **موجات G–I: Turbo/Looped PHOTON وQwen4 Engram وNVFP4 وKernelIR وQuant Pareto وHF CAS ([#782](https://github.com/goodmai/basalt/issues/782)، [#920](https://github.com/goodmai/basalt/issues/920)، [#1075](https://github.com/goodmai/basalt/issues/1075)، [#1214](https://github.com/goodmai/basalt/issues/1214)، [#1308](https://github.com/goodmai/basalt/issues/1308)، [#1310](https://github.com/goodmai/basalt/issues/1310)، [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** إضافة Turbo-PHOTON وLooped-PHOTON وQwen4 Engram PLE و`ClusteredOutputHead` و`NVFP4` ومستهلك نوى Metal الخارجية + `KernelIR` ومصفوفة Pareto وجاهزية HY-MT3 ودعم AWQ/GPTQ/FP8/AutoRound وCAS blobs.

### ما الجديد في v0.19.0 ([سجل التغييرات](CHANGELOG.md))

- **تفريغ MoE بالنسخ الصفري عبر `pread`، ونوى Metal السريعة، و`Affine4/8` TensorOps KV، و`DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333)، [#1334](https://github.com/goodmai/basalt/issues/1334)، [#1342](https://github.com/goodmai/basalt/pull/1342)).** تفريغ ألواح MoE ثنائي الطبقة GPU+RAM عبر `pread64` مع استبدال S3-FIFO/LFU/LRU ودرع منع الإخلاء، و`index.json` صارم + إزاحات 64 بت، وتدقيق ذاتي `native_kernel_status`، و`FusedGPUSampler`، و`verify_gemm`، وتعبئة مسبقة `oq_a8` INT8، ومسبار تكافؤ `metalfe` NAX، وقياسات دقيقة للمخازن الدوارة L2 الباردة، و`Affine4/8` TensorOps KV، و`BoundarySnapshotStore`، و`VisionFeatureCache`، وإصلاح SWA متعدد الرموز في `RotatingKVCache`، والإدخال/الإخراج المشترك لـ `DFlash2` (`Qwen4-35B-A3B`) و`LoopCD`.
- **تعزيز موثوقية الخادم الإنتاجي، ومستودعات متعددة، ولوحة إدارة ويب دون اتصال و`BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335)، [#1336](https://github.com/goodmai/basalt/issues/1336)، [#1337](https://github.com/goodmai/basalt/issues/1337)، [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (تكامل بنقرة واحدة مع Claude Code/Codex/OpenCode/Copilot + فحص جاهزية TCP/HTTP حي)، وTLS/mTLS، و`ForwardFairnessScheduler`، وإلغاء SSE دون عمليات يتيمة، و`IOGPUMemoryGuard`، ومصادقة الرفض الافتراضي + حدود DoS لـ SSRF/DFA/المعاملات، و`ModelScopeHubClient` + مرايا مخصصة + طابور SHA-256 قابل للاستئناف + اكتشاف Ollama/LM Studio دون نسخ، ولوحة `/admin` + `/admin/chat` تعمل 100% دون اتصال (Gridstack، `iogpu.wired_limit_mb`، خريطة حرارية للاستخدام لمدة 365 يومًا، مشغّل اختبارات الأداء)، و`BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`، شريط قوائم مانع للاهتزاز، `SettingsSearch`، `OKLCHThemeStudio`، `WelcomeWizard`، تكافؤ توطين EN/RU بنسبة `556/556`).
- **رموز تحكم شاملة، وتكافؤ بصري لـ LTX-2.5، وCSA+HCA/PhaseKV، وكلام/شمولي بأوزان حقيقية وLinear-SSM، وزراعة SwiGLU ودورة حياة الخبراء المعياريين ([#1311](https://github.com/goodmai/basalt/issues/1311)، [#1254](https://github.com/goodmai/basalt/issues/1254)، [#1294](https://github.com/goodmai/basalt/issues/1294)، [#1298](https://github.com/goodmai/basalt/issues/1298)، [#1296](https://github.com/goodmai/basalt/issues/1296)، [#1293](https://github.com/goodmai/basalt/issues/1293)، [#1302](https://github.com/goodmai/basalt/issues/1302)، [#1328](https://github.com/goodmai/basalt/issues/1328)، [#1341](https://github.com/goodmai/basalt/pull/1341)).** الاكتشاف التلقائي للمجزّئ في اليوم الأول، وإصلاح تكافؤ بصري/3D-VAE لـ 7 أخطاء في LTX-2.5، وتمرير عكسي ICLR 2027 BF16 FlashAttn وFP8/MXFP8 لكل قناة `#546`، وF5-TTS/CosyVoice3/Moshi/Omni، وتكافؤ بأوزان حقيقية لـ RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2، وزراعة عصبونات SwiGLU الشرطية، و**6 دراسات بحثية بـ 11 لغة (بما في ذلك البرتغالية والكورية)**، و**ملفات README بـ 12 لغة**.
- **توسيع حلّال TS Solver v3 متعدد الألعاب (`1919` تصنيف Lichess Blitz، و10 رقعات شطرنج/داما/طاولة نرد وتدريب ذاتي عبر إعادة التشغيل `TS-23`، [#1318](https://github.com/goodmai/basalt/issues/1318)، [#1319](https://github.com/goodmai/basalt/issues/1319)، [#1323](https://github.com/goodmai/basalt/issues/1323)، [#1330](https://github.com/goodmai/basalt/issues/1330)).** دمج `TS-20` `rsLoRA` DoRA دون أي عبء إضافي (`100%` انتصارات حتى تصنيف 1754 Elo، لعب متزامن على 10 رقعات)، والنرد القصير والطويل (`BackgammonNardeEnv` + Expectiminimax لـ 21 رمية + 10 رقعات)، وإعادة توسيم DAgger التلقائية لإعادات Lichess + بوابة `SPRTShadowGate` ثلاثية المستويات.

| النموذج | البنية | المرجع |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | نافذة منزلقة + انتباه كامل، MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | انتباه هجين خطي/كامل، كثيف | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | التفاف هجين + انتباه، MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2، كثيف | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU، MoE (128 خبيرًا، top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### التشغيل بنقرة واحدة (`Run with Basalt` · أكثر من 65 حزمة مُتحقق منها على [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

تحمل كل بطاقة نموذج زر **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) الذي يفتح `Basalt.app` عبر `basalt://run?model=...` أو يطبع أمر CLI الدقيق:

| النموذج / الحزمة | الدور والبصمة على جهاز Mac بسعة 24 GB | التشغيل |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · نموذج 35B MoE (`A3B`) بتكميم 3-bit PV-MACaQ (`16.1 GB`، `34.3–37.7` tok/s؛ `13.2 GB` بالبث)، PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · نموذج 26B MoE (`A4B`) بتكميم 4-bit PV-MACaQ (`~15 GB`، رؤية + محادثة) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · نموذج بيولوجيا الخلية الواحدة `CellGemma-E4B` بتكميم 4-bit PV-MACaQ مع حارس مفردات الجينات | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | نموذج 12B QAT للاستخدام اليومي للمحادثة والرؤية والصوت (`~7.6 GB`، Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | نموذج 31B كثيف بتكميم 3.2 bpw PV-MACaQ لأجهزة Mac بسعة 24 GB (`15.1 GB`، `14.1` tok/s، Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | نموذج 27B كثيف بتكميم 3-bit PV-MACaQ، Ladder `5/5` (`11.5–12.4 GB`، `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | نموذج 35B MoE (`A3B`) بتكميم 3-bit MACaQ (`14.6 GB`، `64–75` tok/s مع switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | نموذج 35B MoE بحجم `37.7 GB` يُبث من SSD (`8.77` tok/s، `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | نموذج 27B ثلاثي القيم Hadamard (`7.4 GB`، `27.1` tok/s مع `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | حزمة Compose الموصى بها لسعة 24 GB (محادثة + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>المزيد من النماذج المُتحقق منها (LFM3، QTIP، GSQ-RCO، ZONOS3، DeepSeek-OCR-2، OpenJev)</summary>

| النموذج / الحزمة | الدور والبصمة على جهاز Mac بسعة 24 GB | التشغيل |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | نموذج 26B MoE (`A4B`)، مُتحقق منه ذهبيًا (`14.9 GB`، `56–63` tok/s، Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | نموذج 27B كثيف بتكميم 4-bit PV-MACaQ (`15.3 GB`، `11.6` tok/s، KL `0.0145` مقابل BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | نموذج 27B بتكميم QTIP trellis 2.5 bpw (`10.0 GB`، حيرة 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | نموذج 27B بتكميم GSQ-RCO i-quant أصلي (`11.8 GB`، PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | نموذج 24B MoE هجين التفاف + انتباه، مُتحقق منه ذهبيًا (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | نموذج 1.7B هجين التفاف/انتباه (`156–170` tok/s، ذروة GPU `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | نموذج 2B للرؤية واللغة (`138–157` tok/s، ذروة GPU `1.72 GB`، OCR مُتحقق منه) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | تحويل نص إلى كلام عصبي بتردد 44.1 kHz عبر 43 لغة (`2.24 GB`، RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | تعرّف ضوئي على الحروف بمشفر رؤية مع تجزئة 768 الرسمية (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | مقرر محلي System One بحجم 9B (`98.9%` دقة، `−77%` من رموز LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## الاستدلال والوسائط المتعددة والبث

- **واجهات برمجة تطبيقات جاهزة لأدواتك.** وجّه Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`)، وحزم OpenAI SDKs، وContinue، وCline، وaider، وClaude Desktop، وCursor (عبر MCP مع `--mcp-enable`/`--mcp-disable`) مباشرة إلى جهاز Mac الخاص بك.
- **سريع على أجهزة Apple Silicon بسعة 24 GB.** على M4 Pro بسعة 24 GB: يصل `Flint-40B-A2.5B` إلى `67.0` tok/s (`17.6 GB`)، و`Ornith-1.5-35B-A3B-MACaQ-3bit` إلى `64–75` tok/s (`14.6 GB`)، و`Qwen4-35B-A3B-PV-MACaQ-3bit` إلى `34.3–37.7` tok/s (`16.1 GB`)، و`Qwen3.8-27B-PV-MACaQ-3bit` إلى `15.6–16.7` tok/s (`11.5–12.4 GB`، Ladder `5/5`)، و`Ternary Bonsai 2 27B` إلى `27.1` tok/s مع `--mtp` (`7.4 GB`).
- **نماذج أكبر من الذاكرة العشوائية، دون تبديل (swap).** يبث `--expert-streaming` خبراء MoE من NVMe عبر AIO المجمّع (`Qwen3.6-35B-A3B-8bit` بحجم 37.7 GB بسرعة `8.77` tok/s، `0` swap؛ و`Qwen4-35B-A3B` ضمن `13.2 GB` بسرعة `26.5` tok/s)، مقترنًا بشجرة بادئات `PromptCache`، وتكميم KV من 2 إلى 8 بتات (`kvarn`، `qjl`، `turbo4`، `polar4`)، وفك الترميز التخميني بالبحث في المحفز (`1.8–3.6×` في تعديلات الشيفرة).
- **مكدس متعدد الوسائط مُتحقق منه بأوزان حقيقية.** خلفيات الصور/الفيديو/الصوت/الرؤية مُتحقق منها بأوزان حقيقية: `Ideogram-4.6-dev`، و`LTX-2.5` (48L DiT + 3D VAE)، و`Kandinsky-ImageSR-2.0`، و`Magenta-RT3`، و`SAM3`، و`SAM3DBody`، و`Cactus-Compute/mirage`، و`UniversalBrain`، و`Theta-3B`، و`ZONOS3-Mini`، و`Kokoro-82M`، و`F5-TTS v1`، و`Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`، و`DeepSeek-OCR-2`.

التفاصيل: [واجهة REST API](docs/rest-api.md) · [التكاملات](docs/integrations.md) · [الأوامر والأعلام](docs/commands.md) · [النماذج](docs/models.md) · [اختبارات الأداء](docs/benchmarks.md)

## التدريب والتكميم

- **محول شامل من أي صيغة إلى أي صيغة (`basalt models convert`).** حوّل عبر `affine`، و`mixed`، و`mxfp4`، و`nvfp4`، و`nf4`، و`MACaQ` (الكثيف، وMoE، و3D MoE GGUF)، و`FlatQuant`، و`LIRQuant`، و`SINQ`/`A-SINQ`/`EAQuant`، و`QTIP` (`2.0–3.0` bpw)، و`GSQ-RCO` — موصولة بشكل متطابق عبر CLI، وREST `/v1/models/convert*`، و`ConvertModelSheet` على macOS ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning وPV-MACaQ.** يتناوب بين تحديثات المقياس/الانحياز المستمرة وتنقيح القلب المنفصل بهسيان فوق كتل Walsh–Hadamard (المُسرَّع الآن بنواة Metal مدمجة للقلب): في `Qwen3.5-9B`، يقلل `8-bit → 4-bit PV-MACaQ` استهلاك RAM بنسبة `33%` ويسرّع فك الترميز بنسبة `+52%` مع تكافؤ دقيق `4/5` على Ladder.
- **LoRA / PHM / OFT، والترقية الهرمية `PHOTON` والخدمة ببوابة الجودة.** شغّل `basalt models train`، و`distill`، و`cluster`، وأداة MCP المقسمة زمنيًا `train_experts` مع التراجع التلقائي بتًّا ببتّ إذا تراجعت KL أو الحيرة على مجموعة الاحتجاز.

التفاصيل: [أوامر التدريب](docs/commands.md) · [التدريب الذاتي وبوابة الجودة](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) والحوكمة

- **أنظمة تصريحية متعددة النماذج.** اجمع بين النماذج المحلية والسحابية، وإزالة تكرار RAM، وأوضاع `resident` / `on-demand` / `sequential`، وذاكرة التخزين الدلالي `LANTERN`، وبوابة موافقة `HITL` (`/v1/mcp/approvals`)، و`SymbolicKnowledgeGraph` في ملف YAML واحد.
- **117 ملف تعريف مدمجًا (أجهزة Mac بسعة `16–256 GB`).** احسب الحجم قبل التنزيل (`basalt compose plan`)، وشغّل بأمر واحد (`basalt compose up 24gb-voice-zonos`)، وأعد التحميل الفوري للفروق، وقِس الأداء تصريحيًا (`compose bench`).

التفاصيل: [مرجع compose](docs/compose.md) · [خطوط الأنابيب](docs/pipelines.md) · [قرارات السحابة](docs/cloud-decisions.md)

## البحث: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **الاستبطان الحي والدراسة البحثية 3 (`28 / 28`).** افحص النماذج قيد التشغيل عبر `basalt xray` (`glassbox`)، و`POST /v1/xray/*`، وMCP (`model_describe`، `model_tensors`، `model_tensor`، `kv_inspect`، `trace_run`، `trace_tokens`، `SARM`، `SHAP-RM`، `Poly/Odd/ProxySHAP`، `TN-SHAP`، `TextGenSHAP`، `FIxLIP`، `CausalPC`، `BasaltAdditiveMLX`، الحالات المعرفية Belnap `SIXTEEN_3`، أطياف Marchenko–Pastur، وOpenMetrics).
- **جراحة قابلة للعكس (`--research-tools`).** `intervene`، و`weights_delta`، و`tensor_pack`/`tensor_unpack`، و`activation_contrast`، و`steer_search`/`steer_commit`، و`experiment_compare`، و`introspect` — كل تغيير هو طبقة تراكب في الذاكرة قابلة للتراجع مع TTL وسجل تدقيق؛ ولا تُمسّ الأوزان على القرص أبدًا.
- **اختبارات أداء قابلة للتنفيذ.** سُلّم البرمجة الرسمي ذو 5 درجات (بما في ذلك مهمة الهبوط على القمر من الأرض إلى القمر)، وARC-AGI pass@2، و`TS Solver v3` (إتقان **95.0%** عبر 7 فئات).

التفاصيل: [Model X-Ray (Glass-Box) وأدوات البحث](docs/research-tools.md) · [الأسس البحثية (أكثر من 95 ورقة)](docs/research-foundations.md) · [اختبارات الأداء](docs/benchmarks.md)

## Basalt لنظام Mac

تطبيق macOS 27 Liquid Glass أصلي بواجهة SwiftUI (EN/RU) على محرك مُراقَب: نافذة دافئة خلال 257 مللي ثانية، و0 استيقاظات في الخمول، و`ConvertModelSheet`، ومتصفح Hugging Face Xet، وملفات Compose Profiles (`⌥⌘C`)، وصوت محلي، وسؤال سريع بـ `⌥Space`، وروابط بنقرة واحدة `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — ملف تعريف Compose نشط على المحرك" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — محادثة مع فتح أداة الفحص" width="49%"></picture></p>

التفاصيل: [Basalt لنظام Mac](docs/mac-app.md)

---

## البدء السريع

المتطلبات: macOS 27+، وApple Silicon M1–M4، وقرص بسعة 2–38 GB تبعًا للنموذج (يتطلب البناء من المصدر Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`؛ انظر [docs/install.md](docs/install.md)).

**ملف ثنائي مُبنى مسبقًا لـ Apple Silicon (دون الحاجة إلى Xcode):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew وClaude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # يختار نموذجًا يناسب جهاز Mac الخاص بك
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# في طرفية أخرى: Claude Code مدعومًا بوحدة معالجة الرسومات المحلية لديك
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**بث MoE، وCompose، وModel X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 ملف تعريف عبر أجهزة Mac بسعة 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## التحقق المجتمعي للنماذج `> 81B`

منصة اختبار المشرف هي جهاز Apple Silicon Mac بسعة 24 GB، لذا فإن المعماريات التي تتجاوز **81B معاملًا إجماليًا** (`Amazon-FMR/Ergo` بحجم 1.1T، و`DeepSeek-V4`، و`GigaChat3.5-Omni` بحجم 432B، و`Edge0` بحجم 120B/145B) تُشحن مع تكافؤ اختبارات الوحدة/النماذج المصغرة (`TinyModel`، `ArchitectureIntrospector`، `ModelCapabilities`) وتعتمد على **تشغيلات المجتمع بالأوزان الحقيقية** على أجهزة Mac بسعة 64–512 GB (أو منصات `--expert-streaming` ذات NVMe كبيرة). افتح [بلاغ تحقق مجتمعي من نموذج](.github/ISSUE_TEMPLATE/community-model-verification.yml) أو أرفق قائمة التحقق أدناه (الدليل الكامل في [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>قائمة التحقق المجتمعي وقالب المقاييس (للنماذج &gt; 81B)</summary>

```markdown
- **النموذج والتكميم:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **العتاد والبناء:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **البوابات:** [ ] تحميل أوزان حقيقية (دون بدائل وهمية) · [ ] `basalt explain` UMA ≤ 0.85 من مجموعة العمل · [ ] صفر أخطاء OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] تعدد أدوار متماسك + إعادة استخدام ذاكرة البادئة
- **المقاييس:** التعبئة المسبقة (`tok/s`) | فك الترميز (`tok/s`) | TTFT/ITL (`ms`) | ذروة UMA (`GB`) | التبديل (`MB`) | قراءة SSD أثناء البث (`GB`) / إصابة الذاكرة المخبئية (`%`)
```

</details>

---

## التوثيق

> الوثائق الموطّنة تحت `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| الموضوع | المستند |
|---|---|
| التثبيت، المتطلبات، البناء من المصدر، `./basalt-claude` | [docs/install.md](docs/install.md) |
| أوامر CLI، أعلام `serve`، `basalt xray` (`glassbox`)، ذاكرة المحفز المخبئية، PV-Tuning | [docs/commands.md](docs/commands.md) |
| واجهة REST API: OpenAI، Anthropic، المحول، Model X-Ray (Glass-Box)، SSE، OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code، OpenCode، حزم OpenAI SDKs، وMCP لـ Claude Desktop وCursor | [docs/integrations.md](docs/integrations.md) |
| النماذج المُتحقق منها، حزمة `goodmai` على Hub والتنزيل | [docs/models.md](docs/models.md) |
| اختبارات الأداء، سُلّم البرمجة، ARC-AGI، `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| مرجع Compose، خطوط الأنابيب وقرارات السحابة | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt لنظام Mac والروابط العميقة `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box)، القياس عن بُعد، التجارب، التدريب الذاتي، التقطير | [docs/research-tools.md](docs/research-tools.md) |
| الأسس البحثية (أكثر من 95 ورقة) والمعمارية | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| أدلة السحابة (OpenRouter، التكلفة، مقارنة النماذج) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| العمل مع وكلاء الذكاء الاصطناعي، خارطة الطريق، الخصوصية | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| المساهمة وسجل التغييرات | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## الترخيص

[MIT](LICENSE) © 2026 goodmai

أوزان النماذج **غير** مشمولة بهذا الترخيص — كل نموذج على HuggingFace يحمل شروطه الخاصة.
