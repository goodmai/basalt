> **Серия «Эволюция ИИ» · Том I** · Автор: Алексей Боклаг (Aleksei Boklag) · [Серия](../README.md) · [← Часть II](02-part2-finetuning-2018-2027.md) · [Перейти к Тому II →](../vol2/README.md)

# Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры

Приложение сводит все верифицированные модули, листинги Swift 6.4 / Metal и тесты `Swift Testing`, сопровождающие Части I и II Тома I: архитектуры (1958–2027), полнодуплексную речь, дообучение LoRA / DoRA / AdaLoRA / PiSSA, выравнивание DPO / GRPO / ADPO / RLVR и 4-битную квантизацию NVFP4 / MXFP4 / NF4 / PV-MACaQ.

## 1. Таргеты `Package.swift`, охваченные Томом I

| Модуль | Каталог | Файлов | Строк | Ключевая роль в Томе I |
|---|---|---:|---:|---|
| `BasaltCore` | [`Sources/BasaltCore`](../../../../Sources/BasaltCore) | 518 | 139,393 | Чистое ядро значений (Value Core): конфигурации 219+ моделей, планировщик UMA, RLVR/DPO/GRPO, Explainability/SHAP, `.bslt` RFC-001, TLS и телеметрия. |
| `BasaltInference` | [`Sources/BasaltInference`](../../../../Sources/BasaltInference) | 934 | 261,238 | Вычислительное сердце на MLX-Swift и Metal 3.2/4: трансформеры, SSM/DeltaNet, PHOTON, MoE/pread64, MACaQ, NSA/DSA, DFlash2, хирургия весов и обучение. |
| `BasaltSpeech` | [`Sources/BasaltSpeech`](../../../../Sources/BasaltSpeech) | 10 | 3,398 | Полнодуплексная речь (Moshi/PersonaPlex), кодек Mimi, Flow-Matching TTS и мультимодальная транскрипция. |
| `BasaltHarness` | [`Sources/BasaltHarness`](../../../../Sources/BasaltHarness) | 14 | 4,267 | Эволюционная оптимизация промптов и агентских харнесов (GEPA, Парето-пул, структурный поиск графов, карантин). |
| `BasaltCLI` | [`Sources/BasaltCLI`](../../../../Sources/BasaltCLI) | 186 | 28,685 | Интерфейс командной строки (`serve`, `chat`, `models train/convert`, `additive`, `xray`, `solver`, `explain`, `lock`). |
| `BasaltAppCore` | [`Sources/BasaltAppCore`](../../../../Sources/BasaltAppCore) | 42 | 6,578 | Редьюсеры и REST-клиенты настольного приложения (`ModelConvertReducer`, `EngineClient`, `AntiJitterTelemetryCore`). |
| `BasaltApp` | [`Sources/BasaltApp`](../../../../Sources/BasaltApp) | 37 | 7,298 | Нативные SwiftUI-представления: чат, инспектор, универсальный `ConvertModelSheet`, студия тем OKLCH. |

## 2. Сводная матрица верифицированных листингов Тома I

| Часть | Модуль | Файл и строки | Назначение | Алгоритм |
|---|---|---|---|---|
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltCore` | [`TensorTopologyScanner.swift#L1-L90`](../../../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift#L1-L90) | Сканер топологии весов BSL-101 и автодетект архитектур | Интроспекция графа тензоров и классификация 219+ model_type |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltCore` | [`ArchitectureIntrospector.swift#L1-L95`](../../../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift#L1-L95) | Интроспектор архитектурных примитивов (BSL-401) | Диагностика нестандартных IR-узлов и планирование графа |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltCore` | [`UMACapacityPlanner.swift#L1-L95`](../../../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift#L1-L95) | Планировщик единой памяти Apple Silicon UMA (BSL-103) | Бюджетирование весов, KV-кэша и активаций без свопинга |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltInference` | [`GatedDeltaFastPath.swift#L6-L77`](../../../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift#L6-L77) | Быстрый путь рекуррентного внимания Gated DeltaNet (Qwen3.5/4) | Экспоненциальное затухание состояния и дельта-правило |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltInference` | [`PHOTONModel.swift#L8-L80`](../../../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift#L8-L80) | Иерархическая контекстно-сжимающая архитектура PHOTON | Многоуровневый encoder/decoder с освобождением нижних кэшей |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltInference` | [`GatedMLAAttention.swift#L1-L90`](../../../../Sources/BasaltInference/Attention/GatedMLAAttention.swift#L1-L90) | Multi-Head Latent Attention (MLA) с вентилированием выхода | Низкоранговое сжатие KV-проекций и поглощённый RoPE |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltInference` | [`ImageDiTModules.swift#L1-L95`](../../../../Sources/BasaltInference/Image/ImageDiTModules.swift#L1-L95) | Модули диффузионных трансформеров (DiT / Flow Matching) | AdaLN-Zero, мультимодальное внимание и генерация изображений |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltInference` | [`FastDLLMRunner.swift#L1-L95`](../../../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift#L1-L95) | Блочно-диффузионный раннер языковых моделей (Fast-dLLM) | Параллельное размаскирование блоков токенов |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltSpeech` | [`MoshiPersonaDuplexCore.swift#L1-L95`](../../../../Sources/BasaltSpeech/MoshiPersonaDuplexCore.swift#L1-L95) | Полнодуплексный речевой конвейер (Moshi / PersonaPlex) | Параллельные аудиопотоки кодека Mimi и нулевая задержка отклика |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltSpeech` | [`FlowMatchingTTSCore.swift#L1-L90`](../../../../Sources/BasaltSpeech/FlowMatchingTTSCore.swift#L1-L90) | Синтез речи на основе Conditional Flow Matching | ОДУ-траектории мел-спектрограмм и потоковое чанкование |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltEnvs` | [`Chess+Moves.swift#L1-L95`](../../../../Sources/BasaltEnvs/Chess+Moves.swift#L1-L95) | Битборд-генератор ходов шахмат и Chess960 | Детерминированная среда планирования и самообучения |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltEnvs` | [`BackgammonNardeEnv.swift#L1-L95`](../../../../Sources/BasaltEnvs/BackgammonNardeEnv.swift#L1-L95) | Стохастическая среда длинных нард (Backgammon/Narde) | Деревья ожидания (Expectiminimax) и маска допустимых ходов |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltSolver` | [`ChessFullThreatsEvaluator.swift#L1-L95`](../../../../Sources/BasaltSolver/ChessFullThreatsEvaluator.swift#L1-L95) | Оценщик NNUE FullThreats для глубокого поиска | Инкрементально обновляемые аккумуляторы угроз и позиций |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltSolverMLX` | [`SolverArchitecture.swift#L1-L95`](../../../../Sources/BasaltSolverMLX/SolverArchitecture.swift#L1-L95) | Нейросетевая архитектура решателя TS Solver v3 на MLX | Политика + ценность + фазовые вспомогательные головы |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`DPOGRPOConfig.swift#L1-L95`](../../../../Sources/BasaltCore/DPOGRPOConfig.swift#L1-L95) | Конфигурация выравнивания DPO / GRPO / DAPO / ORPO / SimPO | Гиперпараметры KL-штрафа, асимметричного клиппинга и групп роллаутов |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`RLVRAdvantage.swift#L1-L90`](../../../../Sources/BasaltCore/RLVRAdvantage.swift#L1-L90) | Оценщики преимущества RLVR: GRPO, RLOO и многоканальный GDPO | Нормализация верифицируемых наград без критика |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`RLVRVerifiers.swift#L1-L95`](../../../../Sources/BasaltCore/RLVRVerifiers.swift#L1-L95) | Детерминированные верификаторы ответов для RLVR | Автоматическая проверка математических и кодовых траекторий |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`AdaLoRAAndQuantizedLR.swift#L1-L95`](../../../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift#L1-L95) | Политики рангового бюджета AdaLoRA и расписания шага для квантованных слоёв | SVD-перераспределение рангов и стабилизация QAT/QLoRA |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`QuantizationParetoCore.swift#L1-L95`](../../../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift#L1-L95) | Фронт Парето квантизации на Apple Silicon (#1214) | Оптимальный выбор битности и форматов (NVFP4/MXFP4/NF4/MACaQ) |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCore` | [`PEFTKVCoDesign.swift#L1-L95`](../../../../Sources/BasaltCore/PEFTKVCoDesign.swift#L1-L95) | Совместное проектирование PEFT-адаптеров и сжатия KV-кэша (PatchKV) | Адаптивная компенсация потерь квантования ключей и значений |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltInference` | [`ADPOTrainer.swift#L1-L95`](../../../../Sources/BasaltInference/ADPOTrainer.swift#L1-L95) | Трейнер Anchored Direct Preference Optimization (ADPO) | Якорная стабилизация предпочтений в MLX-графе |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltInference` | [`QuantAlignedInitializers.swift#L7-L65`](../../../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift#L7-L65) | Квантизационно-согласованная инициализация адаптеров (NF4/MXFP4/NVFP4) | Учёт ошибки деквантования в стартовых матрицах LoRA/PiSSA |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltInference` | [`SpectralLoRALinear+Quantized.swift#L1-L90`](../../../../Sources/BasaltInference/Adapters/SpectralLoRALinear+Quantized.swift#L1-L90) | Спектральные низкоранговые слои поверх квантованных весов | PiSSA/DoRA-разложение на Apple Silicon без полной деквантизации |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltInference` | [`DiLoCoTrainer.swift#L1-L95`](../../../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift#L1-L95) | Распределённое обучение со слабой синхронизацией (DiLoCo) | Локальный AdamW + редкий внешний Nesterov-обмен псевдоградиентами |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltInference` | [`ZeRO2AdapterTrainer.swift#L1-L95`](../../../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift#L1-L95) | Шардирование градиентов и состояний оптимизатора (ZeRO-2) | Снижение пиковой памяти UMA при кластерном PEFT |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltHarness` | [`GEPAOptimizer.swift#L1-L95`](../../../../Sources/BasaltHarness/GEPAOptimizer.swift#L1-L95) | Рефлексивная эволюция промптов и харнесов (GEPA / BetterTogether) | Парето-пул кандидатов и текстовые градиенты обратной связи |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCLI` | [`ModelsTrainCommand.swift#L1-L95`](../../../../Sources/BasaltCLI/ModelsTrainCommand.swift#L1-L95) | CLI-команда `basalt models train` (LoRA/DoRA/DPO/GRPO/ADPO) | Единая точка запуска дообучения и выравнивания |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltCLI` | [`ModelsConvertCommand.swift#L1-L95`](../../../../Sources/BasaltCLI/ModelsConvertCommand.swift#L1-L95) | Универсальный any-to-any конвертер весов `basalt models convert` | Конвертация, переквантование и упаковка адаптеров (#546) |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltAppCore` | [`ModelConvertReducer.swift#L1-L95`](../../../../Sources/BasaltAppCore/Library/ModelConvertReducer.swift#L1-L95) | Детерминированный редьюсер состояния конвертации и квантизации | Чистое ядро состояния UI без побочных эффектов |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltApp` | [`ConvertModelSheet.swift#L1-L95`](../../../../Sources/BasaltApp/Library/ConvertModelSheet.swift#L1-L95) | Нативный SwiftUI-интерфейс универсального конвертера (`BasaltMac`) | Графический выбор рецептов квантизации, MACaQ и QAT-аудита |

## 3. Верификационные наборы `Swift Testing` Тома I

| Часть | Тестовый таргет | Файл и строки | Инвариант | Охват |
|---|---|---|---|---|
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltTests` | [`PHOTONModelTests.swift#L1-L90`](../../../../Tests/BasaltTests/PHOTONModelTests.swift#L1-L90) | Паритет и тесты кэширования уровней PHOTON | Проверка иерархического recGen и отпечатка памяти |
| [Часть I](01-part1-architectures-1958-2027.md) | `BasaltTests` | [`Qwen4FusedKernelsTests.swift#L1-L90`](../../../../Tests/BasaltTests/Qwen4/Qwen4FusedKernelsTests.swift#L1-L90) | Тесты паритета fused Metal-ядер Qwen4 (#228) | Сверка логитов и тензоров со штатным графом MLX |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltTests` | [`OfflineDPOAndGRPOTests.swift#L1-L90`](../../../../Tests/BasaltTests/OfflineDPOAndGRPOTests.swift#L1-L90) | Тесты расчёта потерь DPO, ORPO, SimPO и преимуществ GRPO/RLOO/GDPO | Детерминированная проверка градиентов и масок длины |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltTests` | [`DoRAAndAdaLoRATests.swift#L1-L90`](../../../../Tests/BasaltTests/DoRAAndAdaLoRATests.swift#L1-L90) | Тесты декомпозиции магнитуды/направления DoRA и бюджетирования AdaLoRA | Верификация спектральной ортогональности и динамического прунинга рангов |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltTests` | [`ADPOAndEMAQLoRATests.swift#L1-L90`](../../../../Tests/BasaltTests/ADPOAndEMAQLoRATests.swift#L1-L90) | Тесты ADPO-якорей и EMA-стабилизации QLoRA | Проверка сходимости и численной устойчивости в FP16/BF16 |
| [Часть II](02-part2-finetuning-2018-2027.md) | `BasaltTests` | [`PVMACaQStreamedPipelineTests.swift#L1-L90`](../../../../Tests/BasaltTests/Quantization/PVMACaQStreamedPipelineTests.swift#L1-L90) | Тесты потокового конвейера PV-MACaQ квантизации и восстановления | Проверка послойной оптимизации уровней без переполнения UMA |

## Продолжение серии и выходные данные Тома I

- **Далее в серии:** [Том II. Интерпретируемость Glass-Box, модульные эксперты и хирургия весов](../vol2/README.md) — Часть III (аддитивные модели и взаимодействия Шепли), Часть IV (жизненный цикл и слияние MoE-экспертов) и Часть V (хирургия весов, аблитерация, разучивание и 4-битное воскрешение MACaQ).
- **Полный каталог всех 26 таргетов `Package.swift`:** [Сводный указатель серии (Том III)](../vol3/03-master-module-and-listing-index.md).
- **Об авторе:** Алексей Боклаг (Aleksei Boklag) — автор платформы `basalt` и цикла монографий по архитектурам, дообучению, интерпретируемости и системной оптимизации нейронных сетей на Apple Silicon.

> **Серия «Эволюция ИИ» · Том I** · [Серия](../README.md) · [Оглавление Тома I](README.md) · [Том II →](../vol2/README.md)
