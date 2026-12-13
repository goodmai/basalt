> **Серия «Эволюция ИИ» · Том II** · Автор: Алексей Боклаг (Aleksei Boklag) · [Серия](../README.md) · [← Часть V](03-part5-weight-surgery-abliteration.md) · [Перейти к Тому III →](../vol3/README.md)

# Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и жизненный цикл экспертов

Приложение систематизирует реализацию всех механизмов Тома II в `basalt`: стеклянных аддитивных моделей (28/28 семейств Монографии 3), интерфейса `Model X-Ray (Glass-Box)`, модульного жизненного цикла MoE-экспертов (`ExpertPackIO`, `TwoTierExpertSlabTier`, `FusedMoERouterKernel`, `MoERouterWeightedHessian`), хирургии весов (`EditRankOneLinear`, `SwiGLUNeuronImplantCore`, `BasaltDKECore`, `BasaltWSC`) и 4-битного восстановления `MACaQFlipKernel`.

## 1. Таргеты `Package.swift`, охваченные Томом II

| Модуль | Каталог | Файлов | Строк | Ключевая роль в Томе II |
|---|---|---:|---:|---|
| `BasaltAdditive` | [`Sources/BasaltAdditive`](../../../../Sources/BasaltAdditive) | 5 | 2,518 | Классические и непараметрические стеклянные аддитивные модели: Spline GAM, COSSO, SpAM, HDAM, EBM, GA2M, OAK, GP, SKIM-FA, LSS. |
| `BasaltAdditiveMLX` | [`Sources/BasaltAdditiveMLX`](../../../../Sources/BasaltAdditiveMLX) | 6 | 2,861 | 16 нейронных аддитивных семейств на Apple Silicon MLX: NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, SIAN, ORSF, ANOVA-TPNN, CALM, GAMformer. |
| `BasaltDKECore` | [`Sources/BasaltDKECore`](../../../../Sources/BasaltDKECore) | 10 | 3,656 | Ядро динамического редактирования знаний (DKE): правила фактов, бинарный кодек `.bwse`, шлюз Ахо — Корасика и EVT-калибровка. |
| `BasaltWSC` | [`Sources/BasaltWSC`](../../../../Sources/BasaltWSC) | 13 | 4,808 | World-Scale Corpus (`.bwst`): минимальные совершенные хеш-таблицы (SwiftMPHF) и модифицированное сглаживание Кнесера — Нея для контроля сдвига. |
| `BasaltCore` | [`Sources/BasaltCore`](../../../../Sources/BasaltCore) | 518 | 139,393 | Чистое ядро значений (Value Core): конфигурации 219+ моделей, планировщик UMA, RLVR/DPO/GRPO, Explainability/SHAP, `.bslt` RFC-001, TLS и телеметрия. |
| `BasaltInference` | [`Sources/BasaltInference`](../../../../Sources/BasaltInference) | 934 | 261,238 | Вычислительное сердце на MLX-Swift и Metal 3.2/4: трансформеры, SSM/DeltaNet, PHOTON, MoE/pread64, MACaQ, NSA/DSA, DFlash2, хирургия весов и обучение. |
| `BasaltServer` | [`Sources/BasaltServer`](../../../../Sources/BasaltServer) | 170 | 28,369 | HTTP/SSE/GraphQL/MCP сервер на Hummingbird 2, офлайн Web Admin (`/admin`), Model X-Ray и телеметрия `/v1/telemetry/frontier`. |

## 2. Контрольный листинг Тома II: аналитическая нормировка имплантируемых SwiGLU/GeGLU-нейронов

Источник: [`Sources/BasaltCore/SwiGLUNeuronImplantCore.swift#L3-L35`](../../../../Sources/BasaltCore/SwiGLUNeuronImplantCore.swift#L3-L35)

```swift
public enum MLPActivationKind: String, Sendable, Codable, Equatable, CaseIterable {
    case swiglu
    case geglu

    public func activation(_ x: Double) -> Double {
        switch self {
        case .swiglu:
            return x * Self.sigmoid(x)
        case .geglu:
            let coeff = (2.0 / Double.pi).squareRoot()
            let inner = coeff * (x + 0.044715 * x * x * x)
            return 0.5 * x * (1.0 + Foundation.tanh(inner))
        }
    }

    public func gain(gateSharpness k: Double) -> Double {
        activation(k)
    }

    public func normalizedResponse(projection z: Double, gateSharpness k: Double) -> Double {
        let g = gain(gateSharpness: k)
        guard g.isFinite, abs(g) > 1e-18 else { return 0 }
        return (activation(k * z) * z) / g
    }

    private static func sigmoid(_ x: Double) -> Double {
        if x >= 0 {
            return 1.0 / (1.0 + Foundation.exp(-x))
        }
        let ex = Foundation.exp(x)
        return ex / (1.0 + ex)
    }
}
```

*Нормировка `normalizedResponse(projection:gateSharpness:)` гарантирует единичный пиковый отклик имплантируемого нейрона при крутизне вентиля `k`, ограничивая коллатеральное возмущение остаточного потока при точечном редактировании SwiGLU/GeGLU-слоёв.*

## 3. Сводная матрица верифицированных листингов Тома II

| Часть | Модуль | Файл и строки | Назначение | Алгоритм |
|---|---|---|---|---|
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditive` | [`AdditiveDispatcher.swift#L1-L95`](../../../../Sources/BasaltAdditive/AdditiveDispatcher.swift#L1-L95) | Диспетчер классических и непараметрических аддитивных моделей | Spline/COSSO/SpAM/HDAM/EBM/GA2M/OAK/GP/SKIM-FA/LSS |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditive` | [`BoostedEBMCore.swift#L17-L80`](../../../../Sources/BasaltAdditive/BoostedEBMCore.swift#L17-L80) | Циклический бустинг EBM и быстрый поиск парных взаимодействий FAST (GA2M) | Бинирование признаков, 1D/2D таблицы формы и префиксные сетки |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditive` | [`SplineGAMCore.swift#L1-L95`](../../../../Sources/BasaltAdditive/SplineGAMCore.swift#L1-L95) | Регуляризованные сплайновые GAM и функциональное разреживание | Кубические B-сплайны, COSSO и разреженная аддитивная регрессия SpAM |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditive` | [`DistributionalGAMCore.swift#L1-L95`](../../../../Sources/BasaltAdditive/DistributionalGAMCore.swift#L1-L95) | Дистрибутивные аддитивные модели GAMLSS / LSS и квантильные GAM | Одновременная оценка положения, масштаба и формы распределения |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLX` | [`AdditiveMLXDispatcher.swift#L1-L95`](../../../../Sources/BasaltAdditiveMLX/AdditiveMLXDispatcher.swift#L1-L95) | Единый MLX-диспетчер 16 нейронных аддитивных архитектур (#1204) | NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, SIAN, ORSF, ANOVA-TPNN, CALM, GAMformer |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLX` | [`NeuralGAMModules.swift#L1-L90`](../../../../Sources/BasaltAdditiveMLX/NeuralGAMModules.swift#L1-L90) | Базовые нейросетевые модули стандартизации и обучения Neural GAM на MLX | Попризнаковые башни и разделяемые базисные сети NBM |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLX` | [`HigherOrderGAMMLX.swift#L1-L95`](../../../../Sources/BasaltAdditiveMLX/HigherOrderGAMMLX.swift#L1-L95) | Нейронные аддитивные модели высших порядков (HONAM / SIAN / NIT) | Автоматический отбор взаимодействий и тензорная регуляризация |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLX` | [`GAMformerInContext.swift#L7-L65`](../../../../Sources/BasaltAdditiveMLX/GAMformerInContext.swift#L7-L65) | In-Context аддитивный трансформер (GAMformer) на MLX | Двойное внимание по признакам и примерам с извлечением кривых формы |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLX` | [`PurifiedAndRegionalGAM.swift#L1-L95`](../../../../Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift#L1-L95) | Функциональная очистка (Purification / ANOVA-TPNN) и региональные GAM (RAM/CALM) | Ортогонализация главных эффектов и локальная кластеризация режимов |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCore` | [`PolySHAPCore.swift#L1-L95`](../../../../Sources/BasaltCore/Explainability/PolySHAPCore.swift#L1-L95) | Полиномиальные взаимодействия Шепли (PolySHAP / Faith-SHAP / k-SII) | Точные и регрессионные индексы взаимодействий произвольного порядка |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCore` | [`CausalDoShapley1199Core.swift#L1-L95`](../../../../Sources/BasaltCore/Explainability/CausalDoShapley1199Core.swift#L1-L95) | Каузальный do-Shapley и асимметричная атрибуция на графах | Интервенционные распределения и учёт причинной структуры |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCore` | [`TensorNetworkSHAP1197Solver.swift#L1-L95`](../../../../Sources/BasaltCore/Explainability/TensorNetworkSHAP1197Solver.swift#L1-L95) | Тензорно-сетевой решатель TN-SHAP и амортизированные объяснения | Полиномиальное вычисление значений Шепли на структурированных функциях |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCore` | [`AutoRubricCore.swift#L1-L95`](../../../../Sources/BasaltCore/AutoRubricCore.swift#L1-L95) | Rubrics-as-Rewards / Auto-Rubric — интерпретируемые рубрики оценки | Аддитивная декомпозиция наградных сигналов выравнивания |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCore` | [`SARMFeatureAttribution.swift#L1-L95`](../../../../Sources/BasaltCore/SARMFeatureAttribution.swift#L1-L95) | Sparse Autoencoder Reward Models (SARM) — атрибуция наград по концептам | Разреженное разложение латентов модели вознаграждения |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltInference` | [`SHAPRMExplainer.swift#L1-L95`](../../../../Sources/BasaltInference/Xray/SHAPRMExplainer.swift#L1-L95) | SHAP-RM — объяснение предпочтений Reward Model в живом MLX-графе | Атрибуция вклада фрагментов текста в итоговый скаляр награды |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltInference` | [`CoTFaithfulnessProbe.swift#L1-L95`](../../../../Sources/BasaltInference/CoTFaithfulnessProbe.swift#L1-L95) | Зонд верности цепочки рассуждений (TextGenSHAP / CoT Faithfulness) | Каузальная проверка влияния шагов рассуждения на финальный ответ |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltServer` | [`MCPServer+SARM.swift#L1-L50`](../../../../Sources/BasaltServer/MCP/MCPServer+SARM.swift#L1-L50) | MCP-инструменты Model X-Ray (Glass-Box) для SARM и атрибуции | Интерактивный доступ агентов к стеклянным моделям вознаграждения |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCLI` | [`AdditiveCommand1203.swift#L1-L95`](../../../../Sources/BasaltCLI/AdditiveCommand1203.swift#L1-L95) | CLI `basalt additive` (классические аддитивные модели) | Обучение, инференс и экспорт функций формы из командной строки |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltCLI` | [`AdditiveNeuralCommand1204.swift#L1-L95`](../../../../Sources/BasaltCLI/AdditiveNeuralCommand1204.swift#L1-L95) | CLI `basalt additive neural` (16 нейронных GAM на Apple Silicon MLX) | Единая точка запуска NAM/EBM-аналогов и GAMformer на GPU |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltCore` | [`MoELoadBalanceCore.swift#L1-L95`](../../../../Sources/BasaltCore/MoELoadBalanceCore.swift#L1-L95) | Метрики балансировки нагрузки и энтропии активаций экспертов | Оценка перекоса маршрутизации, коллапса и auxiliary-loss-free коррекции |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltCore` | [`MoESlabOffloadPolicy.swift#L1-L95`](../../../../Sources/BasaltCore/MoESlabOffloadPolicy.swift#L1-L95) | Политика двухуровневого размещения и выгрузки экспертных слэбов | LRU/LFU-кэширование горячих экспертов в UMA и подкачка с NVMe SSD |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltCore` | [`ExpertArenaPlanner.swift#L1-L95`](../../../../Sources/BasaltCore/ExpertArenaPlanner.swift#L1-L95) | Планировщик пула памяти (арены) экспертов под бюджет GPU | Детерминированная раскладка слотов экспертов без фрагментации |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`FusedMoERouterKernel.swift#L14-L99`](../../../../Sources/BasaltInference/FusedMoERouterKernel.swift#L14-L99) | Слитое Metal-ядро маршрутизации Top-K + Softmax на SIMD-группах | Безопасный softmax (NaN/+Inf guard), выбор Top-K и перенормировка за 1 проход GPU |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`MoEWeightedSumKernel.swift#L1-L95`](../../../../Sources/BasaltInference/Kernels/MoEWeightedSumKernel.swift#L1-L95) | Fused Metal-ядро взвешенного суммирования выходов активных экспертов | Снижение трафика памяти UMA при агрегации Top-K активаций |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`ExpertPackIO.swift#L8-L80`](../../../../Sources/BasaltInference/ExpertPackIO.swift#L8-L80) | Упаковщик `model.experts` с выравниванием 16 КБ под `pread64` | Нулевой копирующий жизненный цикл слэбов на Apple Silicon |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`ExpertStreamingLoader.swift#L1-L95`](../../../../Sources/BasaltInference/ExpertStreamingLoader.swift#L1-L95) | Потоковый `pread`-загрузчик экспертов MoE с SSD | Выполнение сверхбольших MoE-моделей при нехватке оперативной памяти |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`TwoTierExpertSlabTier.swift#L1-L95`](../../../../Sources/BasaltInference/ExpertStreaming/TwoTierExpertSlabTier.swift#L1-L95) | Двухуровневый кэш слэбов экспертов (горячий GPU-резидент + холодный SSD) | Нулевой копирующий обмен слотов и учёт локальности экспертов |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`ExpertStreamingPrefillFastPath.swift#L1-L95`](../../../../Sources/BasaltInference/ExpertStreaming/ExpertStreamingPrefillFastPath.swift#L1-L95) | Ускоренный prefill-путь для потоковых MoE с группировкой по экспертам | Пакетное считывание экспертов на весь промпт вместо по-токенного I/O |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`MACaQStreamedSwitchLinear.swift#L1-L95`](../../../../Sources/BasaltInference/ExpertStreaming/MACaQStreamedSwitchLinear.swift#L1-L95) | Потоковый `SwitchLinear` с 4-битным MACaQ-квантованием экспертов | Совмещение потоковой подкачки и нелинейного кодового квантования |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`MoERouterWeightedHessian.swift#L1-L95`](../../../../Sources/BasaltInference/Quantization/MoERouterWeightedHessian.swift#L1-L95) | Роутер-взвешенный гессиан (MoE-RW) для калибровки и сжатия экспертов | Взвешивание кривизны потерь квадратами вероятностей маршрутизатора |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`MoERWPipeline.swift#L1-L95`](../../../../Sources/BasaltInference/Quantization/MoERWPipeline.swift#L1-L95) | Конвейер роутер-взвешенной переквантизации и коррекции экспертов | Сквозная адаптация битности под неравномерную активность экспертов |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`OBRAndSharedBasisMoE.swift#L1-L95`](../../../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift#L1-L95) | Optimal Brain Reconstruction и общий базис сжатия MoE-экспертов | Выделение разделяемого подпространства и остаточных компонент |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`MoELoRAAdapter.swift#L1-L95`](../../../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift#L1-L95) | Экспертно-специфичные адаптеры MoE-LoRA и калибровка маршрутизатора | Точечная донастройка выбранных экспертов без деградации остальных |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`AdapterMergeComposer.swift#L1-L95`](../../../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift#L1-L95) | Композитор слияния адаптеров и весов (TIES / DARE / SVD-merging) | Разрешение интерференции знаков и ортогональная композиция дельт |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`Qwen4MoePLE.swift#L1-L95`](../../../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift#L1-L95) | Per-Layer Embeddings (PLE) и разреженные MoE-блоки Qwen4 | Стриминг послойных эмбеддингов и мелкозернистых экспертов |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltInference` | [`ZeroBubbleAndExpertParallel.swift#L1-L95`](../../../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift#L1-L95) | Zero-Bubble Pipeline и Expert Parallelism для многоузловых MoE | Перекрытие All-to-All коммуникаций и вычислений экспертов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltDKECore` | [`FactEditRule.swift#L1-L95`](../../../../Sources/BasaltDKECore/FactEditRule.swift#L1-L95) | Спецификация правил динамического редактирования фактов (DKE) | Декларативное описание субъекта, отношения, старого и нового объекта |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltDKECore` | [`BWSECodec.swift#L1-L95`](../../../../Sources/BasaltDKECore/BWSECodec.swift#L1-L95) | Бинарный кодек оверлеев редактирования весов (BWSE) | Компактная сериализация и версионирование хирургических дельт |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltDKECore` | [`AhoCorasickGate.swift#L1-L95`](../../../../Sources/BasaltDKECore/AhoCorasickGate.swift#L1-L95) | Детерминированный автомат Ахо — Корасика для шлюзования фактовых правок | O(n)-локализация триггеров без ложных срабатываний на постороннем контексте |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltDKECore` | [`EVTThresholdEngine.swift#L1-L95`](../../../../Sources/BasaltDKECore/EVTThresholdEngine.swift#L1-L95) | Калибровка порогов активации правок по теории экстремальных значений (EVT) | Статистический контроль радиуса локальности редактирования |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltWSC` | [`BWSTArchive.swift#L1-L95`](../../../../Sources/BasaltWSC/BWSTArchive.swift#L1-L95) | Высокоплотный архив корпусной статистики (World-Scale Corpus / BWST) | Быстрый поиск фоновых n-грамм для контроля сохранности языкового распределения |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltWSC` | [`ModifiedKneserNey.swift#L1-L95`](../../../../Sources/BasaltWSC/ModifiedKneserNey.swift#L1-L95) | Модифицированное сглаживание Кнесера — Нея в `BasaltWSC` | Оценка перплексии и сдвига распределения после хирургии весов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltWSC` | [`SwiftMPHF.swift#L1-L95`](../../../../Sources/BasaltWSC/SwiftMPHF.swift#L1-L95) | Минимальная совершенная хеш-функция (MPHF) на Swift 6.4 | O(1)-индексация миллиардов токенов при минимальном расходе памяти |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltCore` | [`SwiGLUNeuronImplantCore.swift#L1-L80`](../../../../Sources/BasaltCore/SwiGLUNeuronImplantCore.swift#L1-L80) | Ядро хирургической имплантации нейронов в SwiGLU/GeGLU-слои | Точная нормировка отклика нейрона и контроль коллатеральной ошибки |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`EditRankOneLinear.swift#L6-L53`](../../../../Sources/BasaltInference/SelfRewrite/EditRankOneLinear.swift#L6-L53) | Обратимый и вплавляемый слой ранга-1 (`EditRankOneLinear`) | Горячее наложение, откат (`reverted`) и слияние (`fused`) правок в квантованные веса |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`EditOpExecutor.swift#L1-L95`](../../../../Sources/BasaltInference/SelfRewrite/EditOpExecutor.swift#L1-L95) | Исполнитель операций хирургии весов (`weights_delta`, `adapter_apply`, `implant`) | Транзакционное применение оверлеев с контрольными шлюзами |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`EditOpExecutor+Quantized.swift#L7-L80`](../../../../Sources/BasaltInference/SelfRewrite/EditOpExecutor+Quantized.swift#L7-L80) | Точная работа хирургии по 4-битным линейным слоям (MACaQ/NF4/NVFP4/QuantizedLinear) | Точное транспонированное умножение и переупаковка весов без потери масштабов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`EditOpExecutor+ImplantNeuron.swift#L1-L95`](../../../../Sources/BasaltInference/SelfRewrite/EditOpExecutor+ImplantNeuron.swift#L1-L95) | Исполнитель имплантации SwiGLU-нейронов в живой MLX-граф | Выбор донорского канала и безопасная запись параметров |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`WhiteningCalibrator.swift#L1-L95`](../../../../Sources/BasaltInference/DKE/WhiteningCalibrator.swift#L1-L95) | Калибратор ковариационного отбеливания нуль-пространства (AlphaEdit / MEMIT) | Проекция обновления весов в ядро сохранённых ключей |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`GeodesicSteer.swift#L1-L95`](../../../../Sources/BasaltInference/GeodesicSteer.swift#L1-L95) | Геодезическое руление и ортогональное стирание направлений на сфере активаций | Аблитерация и направленное управление без искажения нормы скрытого состояния |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`MLXInferenceEngine+XRayOverlays.swift#L1-L95`](../../../../Sources/BasaltInference/MLXInferenceEngine+XRayOverlays.swift#L1-L95) | Стек обратимых оверлеев и верифицированный откат (`overlay_undo`) | Изоляция экспериментов Model Surgery в работающем движке |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltInference` | [`MACaQFlipKernel.swift#L4-L120`](../../../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift#L4-L120) | Fused Metal-ядро дискретного покоординатного спуска MACaQ (4-битное воскрешение) | Поиск оптимального bit-flip по диагонали гессиана `2*d*g - d^2*H` на GPU |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltServer` | [`MCPServer+Overlay.swift#L1-L95`](../../../../Sources/BasaltServer/MCP/MCPServer+Overlay.swift#L1-L95) | MCP-интерфейс живой хирургии весов (`weights_delta`, `overlays_list`, `overlay_undo`) | Управляемые эксперименты редактирования с обязательным `gate_check` |

## 4. Верификационные наборы `Swift Testing` Тома II

| Часть | Тестовый таргет | Файл и строки | Инвариант | Охват |
|---|---|---|---|---|
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveTests` | [`BasaltAdditiveTests.swift#L1-L95`](../../../../Tests/BasaltAdditiveTests/BasaltAdditiveTests.swift#L1-L95) | Полный набор Swift Testing для классических аддитивных моделей (#1203) | Проверка сходимости EBM, GA2M, SplineGAM, LSS и REST/CLI-контрактов |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltAdditiveMLXTests` | [`BasaltAdditiveMLXTests.swift#L1-L95`](../../../../Tests/BasaltAdditiveMLXTests/BasaltAdditiveMLXTests.swift#L1-L95) | Набор Swift Testing для всех 16 MLX Neural GAM (#1204) | Верификация качества, purification-инвариантов и кривых формы на GPU |
| [Часть III](01-part3-interpretability-additive.md) | `BasaltTests` | [`BelnapXRayTests.swift#L1-L95`](../../../../Tests/BasaltTests/BelnapXRayTests.swift#L1-L95) | Тесты логики Belnap SIXTEEN_3 и шлюзов Model X-Ray (Glass-Box) | Проверка четырёхзначной и 16-значной логики доказательств при зондировании |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltTests` | [`MoEPreadOffload1333Tests.swift#L1-L95`](../../../../Tests/BasaltTests/MoEPreadOffload1333Tests.swift#L1-L95) | Тесты потоковой выгрузки MoE через `pread` и двухуровневых слэбов (#1333) | Проверка побитового паритета резидентного и выгруженного прогона |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltTests` | [`MoERouterWeightedHessianTests.swift#L1-L95`](../../../../Tests/BasaltTests/MoERouterWeightedHessianTests.swift#L1-L95) | Тесты роутер-взвешенного гессиана и калибровки маршрутизаторов | Проверка монотонности ошибки при разной энтропии роутера |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltTests` | [`MoELoRAEndToEndTests.swift#L1-L95`](../../../../Tests/BasaltTests/MoELoRAEndToEndTests.swift#L1-L95) | Сквозные тесты обучения и инференса MoE-LoRA | Проверка обновления градиентов и слияния экспертных адаптеров |
| [Часть IV](02-part4-moe-merging-lifecycle.md) | `BasaltTests` | [`Qwen4MACaQExpertStreamingTests.swift#L1-L45`](../../../../Tests/BasaltTests/Qwen4/Qwen4MACaQExpertStreamingTests.swift#L1-L45) | Тесты потокового инференса Qwen4 MoE с MACaQ-экспертами | Валидация стриминга квантованных экспертов без утечек памяти |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`AbliterationRealModelTests.swift#L1-L74`](../../../../Tests/BasaltTests/AbliterationRealModelTests.swift#L1-L74) | Реально-модельные тесты ортогональной аблитерации и контроля сохранности | Проверка подавления целевого направления при стабильном качестве ответов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`DKELocalityAndCalibrationRegressionTests.swift#L1-L95`](../../../../Tests/BasaltTests/DKELocalityAndCalibrationRegressionTests.swift#L1-L95) | Регрессионные тесты локальности и EVT-калибровки DKE | Контроль специфичности фактовых правок без побочного забывания |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`MACaQPVTuneTests.swift#L1-L95`](../../../../Tests/BasaltTests/MACaQPVTuneTests.swift#L1-L95) | Тесты PV-Tuning и MACaQ bit-flip восстановления 4-битных весов | Проверка монотонного снижения квадратичной ошибки реконструкции |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`SwiGLUNeuronImplantTests.swift#L1-L95`](../../../../Tests/BasaltTests/SwiGLUNeuronImplantTests.swift#L1-L95) | Тесты хирургической имплантации нейронов SwiGLU и коллатеральной точности | Проверка точного и переквантованного режимов внедрения нейронов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`TokenRowSurgeryTests.swift#L1-L95`](../../../../Tests/BasaltTests/TokenRowSurgeryTests.swift#L1-L95) | Тесты точечной хирургии строк эмбеддингов и матрицы lm_head | Проверка обратимости и точности обновления отдельных токенов |
| [Часть V](03-part5-weight-surgery-abliteration.md) | `BasaltTests` | [`SelfRewriteWSCBridgeTests.swift#L1-L95`](../../../../Tests/BasaltTests/SelfRewriteWSCBridgeTests.swift#L1-L95) | Интеграционные тесты связки SelfRewrite + BasaltWSC | Верификация контроля языкового сдвига через корпусную статистику |

## Продолжение серии и выходные данные Тома II

- **Далее в серии:** [Том III. Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027](../vol3/README.md) — Часть VI (декабрьский фронтир), глубокий инженерный разбор 14 Swift 6.4 модулей `basalt` и полный сводный указатель серии.
- **Об авторе:** Алексей Боклаг (Aleksei Boklag).

> **Серия «Эволюция ИИ» · Том II** · [Серия](../README.md) · [Оглавление Тома II](README.md) · [Том III →](../vol3/README.md)
