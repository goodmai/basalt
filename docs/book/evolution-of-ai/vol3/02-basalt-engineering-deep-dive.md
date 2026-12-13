> **Серия «Эволюция ИИ» · Том III** · Автор: Алексей Боклаг (Aleksei Boklag) · [Серия](../README.md) · [← Часть VI](01-part6-frontier-2026-2027.md) · [Сводный указатель →](03-master-module-and-listing-index.md)

# Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal 3.2/4 Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..DJ-22` и `TS-LAJEPA-MoE`

Эта глава переводит теоретический фронтир Части VI в законченную системную инженерию на Apple Silicon. Ниже разобраны шесть несущих подсистем `basalt` с точными ссылками на исходный код Swift 6.4, шейдеры Metal 3.2/4 и верификационные инварианты.

## 1. Архитектурная стратификация 14 Swift 6.4 модулей

Разбиение кодовой базы на 14 ключевых модулей подчиняется строгому ациклическому графу зависимостей (проверяемому компилятором SwiftPM) и принципу **Value Core / Actor Shell**:

| Слой | Модули | Строк кода | Инвариант изоляции |
|---|---|---:|---|
| **1. Детерминированные ядра (Value Core)** | `BasaltCore`, `BasaltAdditive`, `BasaltDKECore`, `BasaltWSC`, `BasaltEnvs`, `BasaltSolver` | 186,340 | 0 зависимостей от MLX/UI/сети; чистые `Sendable`-редьюсеры и `throws(BasaltError)` |
| **2. Вычислительные MLX/Metal-движки** | `BasaltInference`, `BasaltAdditiveMLX`, `BasaltSolverMLX`, `BasaltSpeech` | 281,843 | Объекты `MLXArray` не покидают актор-владелец; паритет #228 для каждого Metal-ядра |
| **3. Сервер, CLI и нативный UI** | `BasaltServer`, `BasaltCLI`, `BasaltAppCore`, `BasaltApp` | 71,129 | Клиент `BasaltApp` общается с `BasaltServer` строго по REST/SSE; офлайн `/admin` и MCP |

Подробная статистика каждого из 14 модулей (`BasaltCore`, `BasaltInference`, `BasaltAdditive`, `BasaltAdditiveMLX`, `BasaltDKECore`, `BasaltWSC`, `BasaltSpeech`, `BasaltEnvs`, `BasaltSolver`, `BasaltSolverMLX`, `BasaltServer`, `BasaltCLI`, `BasaltAppCore`, `BasaltApp`) и вспомогательных таргетов приведена в [Сводном указателе модулей и листингов](03-master-module-and-listing-index.md).

## 2. Metal 3.2/4 Roofline на Apple Silicon: преодоление стены памяти UMA

На унифицированной памяти Apple Silicon (M3/M4 Pro/Max/Ultra) авторегрессионное декодирование при `batch = 1` почти всегда упирается в пропускную способность памяти (`memory-bound`), тогда как длинный `prefill` и блочное спекулятивное декодирование смещают рабочую точку к вычислительному потолку ALU/AMX (`compute-bound`). В `basalt` это контролируется в реальном времени через `/v1/telemetry/frontier` ([`Sources/BasaltServer/REST/XrayController.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltServer/REST/XrayController.swift#L1-L95)) и стенд `PerformanceBenchmark` ([`Sources/PerformanceBenchmark/MetalKernelBenchCommand.swift#L1-L80`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/PerformanceBenchmark/MetalKernelBenchCommand.swift#L1-L80)):

- **Слитая маршрутизация MoE в регистрах SIMD:** [`Sources/BasaltInference/FusedMoERouterKernel.swift#L14-L219`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/FusedMoERouterKernel.swift#L14-L219) устраняет 3–4 лишних прохода по глобальной памяти UMA (softmax → argSort → gather → renormalize), удерживая логиты до 1024 экспертов в регистрах одной 32-поточной SIMD-группы.
- **Широкие головы внимания (`D = 512`) и NSA/DSA:** [`Sources/BasaltInference/FlashAttentionD512Metal.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/FlashAttentionD512Metal.swift#L1-L95), [`Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift#L5-L93`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift#L5-L93) и [`Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift#L5-L80`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift#L5-L80) реализуют тайлинг в `threadgroup memory` и субквадратичный отбор блоков для контекстов 64K–256K токенов.
- **4-битное восстановление кодов на GPU:** [`Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift#L4-L120`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift#L4-L120) выполняет дискретный покоординатный спуск по гессиану прямо в Metal с редукцией через `simd_shuffle_down`.

## 3. Потоковая выгрузка экспертов MoE через `pread64` и PLE SSD

Для запуска крупных разреженных моделей (например, `Qwen4-35B-A3B` и 100B+ MoE) на машинах с 24–64 ГБ UMA без системного свопа `basalt` использует двухуровневую арену экспертов с выравниванием на страницу Apple Silicon (`16_384` байт) и прямым позиционным чтением `pread64` без блокировки файлового указателя:

- Планировщик и политика выгрузки: [`Sources/BasaltCore/ExpertArenaPlanner.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltCore/ExpertArenaPlanner.swift#L1-L95) и [`Sources/BasaltCore/MoESlabOffloadPolicy.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltCore/MoESlabOffloadPolicy.swift#L1-L95).
- Двухуровневый кэш горячих слэбов + пакетный prefill: [`Sources/BasaltInference/ExpertStreaming/TwoTierExpertSlabTier.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/ExpertStreaming/TwoTierExpertSlabTier.swift#L1-L95) и [`Sources/BasaltInference/ExpertStreaming/ExpertStreamingPrefillFastPath.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/ExpertStreaming/ExpertStreamingPrefillFastPath.swift#L1-L95).
- Послойные эмбеддинги PLE и потоковый `SwitchLinear` MACaQ: [`Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift#L1-L95) и [`Sources/BasaltInference/ExpertStreaming/MACaQStreamedSwitchLinear.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/ExpertStreaming/MACaQStreamedSwitchLinear.swift#L1-L95).
- Регрессионный тест паритета (#1333): [`Tests/BasaltTests/MoEPreadOffload1333Tests.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Tests/BasaltTests/MoEPreadOffload1333Tests.swift#L1-L95).

### Листинг III.1. Упаковщик `model.experts` с выравниванием 16 КБ и `UniqueArray<OwnedFileDescriptor>` (`ExpertPackIO.swift`)

Источник: [`Sources/BasaltInference/ExpertPackIO.swift#L53-L90`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/ExpertPackIO.swift#L53-L90)

```swift
    static func writeFromPlan(
        plan: ExpertPlan,
        groups: [LayerState],
        shards: [SafetensorsShard],
        to outputURL: URL,
        freeDiskMarginBytes: Int64
    ) throws -> ExpertPackWriteOutcome {
        let layouts = plan.layouts
        let expertsPerLayer = layouts[groups[0].entry].numExperts
        guard expertsPerLayer > 0,
              let header = try buildHeader(groups: groups, layouts: layouts, expertsPerLayer: expertsPerLayer),
              let expectedBytes = header.expectedFileBytes else {
            return .skippedNoExperts
        }
        let parentDir = outputURL.deletingLastPathComponent()
        let available = availableCapacity(at: parentDir)
        let (required, ov) = expectedBytes.addingReportingOverflow(freeDiskMarginBytes)
        let needed = ov ? Int64.max : required
        if available < needed {
            return .skippedInsufficientDisk(requiredBytes: needed, availableBytes: available)
        }
        var fds = UniqueArray<OwnedFileDescriptor>()
        fds.reserveCapacity(shards.count)
        for shard in shards {
            fds.append(try OwnedFileDescriptor(opening: shard.url, noCache: false))
        }
        defer {
            while !fds.isEmpty {
                fds.removeLast().close()
            }
        }
        try writePackFile(
            to: outputURL,
            header: header,
            groups: groups,
            layouts: layouts,
            fds: &fds
        )
```

*Обратите внимание на строгий контроль порога оперативной памяти (`skipAt96GBPlus`), резерва свободного места на диске (`10 GB`) и детерминированное управление дескрипторами через Swift 6.4 `UniqueArray<OwnedFileDescriptor>`.*

## 4. `DFlash2` блочное спекулятивное декодирование и `Affine4/8` KV-кэш

Совмещение диффузионного драфтера `DFlash2` (`blockSize = 16`) с трёхсегментным аффинно-квантованным KV-кэшем (`sink` в FP16 + квантованное тело `affine4/8` + горячий хвост `tail`) одновременно решает обе главные проблемы длинного контекста: **скорость генерации токенов** (за счёт параллельной верификации блока черновиков) и **объём памяти KV** (сжатие 4–8× с распаковкой прямо в регистрах Metal-ядра):

- Кэш и fused Metal-ядро: [`Sources/BasaltInference/KV/AffineTensorOpsKVCache.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/KV/AffineTensorOpsKVCache.swift#L1-L95) и [`Sources/BasaltInference/KV/AffineTensorOpsKVMetal.swift#L33-L420`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/KV/AffineTensorOpsKVMetal.swift#L33-L420).
- Тест граничных переходов сегментов: [`Tests/BasaltTests/KVDFlashBoundary1334BTests.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Tests/BasaltTests/KVDFlashBoundary1334BTests.swift#L1-L95).

### Листинг III.2. Конфигурация блочного диффузионного драфтера `DFlash2Config` для Qwen4-35B-A3B (`DFlash2Qwen4Drafter.swift`)

Источник: [`Sources/BasaltInference/DiffusionLLM/DFlash2Qwen4Drafter.swift#L8-L65`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltInference/DiffusionLLM/DFlash2Qwen4Drafter.swift#L8-L65)

```swift
public struct DFlash2Config: Codable, Equatable, Sendable {
    public var hiddenSize: Int
    public var targetHiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var intermediateSize: Int
    public var blockSize: Int
    public var maskTokenId: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var targetLayerIds: [Int]
    public var loadTimeQuantBits: Int?
    public var loadTimeQuantGroupSize: Int
    public var poolReleaseInterval: Int

    public init(
        hiddenSize: Int = 64,
        numHiddenLayers: Int = 2,
        numAttentionHeads: Int = 4,
        blockSize: Int = 8,
        maskTokenId: Int = 0,
        targetLayerIds: [Int] = [0, 1]
    ) {
        let heads = max(1, numAttentionHeads)
        let hidden = max(heads, hiddenSize)
        self.hiddenSize = hidden
        self.targetHiddenSize = hidden
        self.numHiddenLayers = max(1, numHiddenLayers)
        self.numAttentionHeads = heads
        self.numKeyValueHeads = heads.isMultiple(of: 2) ? max(1, heads / 2) : heads
        self.intermediateSize = hidden * 2
        self.blockSize = max(1, blockSize)
        self.maskTokenId = maskTokenId
        self.rmsNormEps = 1e-6
        self.ropeTheta = 10_000.0
        self.targetLayerIds = targetLayerIds.isEmpty ? [0] : targetLayerIds
        self.loadTimeQuantBits = nil
        self.loadTimeQuantGroupSize = 64
        self.poolReleaseInterval = 1
    }

    public static let qwen4_35B_A3B: DFlash2Config = {
        var cfg = DFlash2Config(
            hiddenSize: 2048,
            numHiddenLayers: 5,
            numAttentionHeads: 16,
            blockSize: 16,
            maskTokenId: 151_669,
            targetLayerIds: [1, 10, 19, 28, 37]
        )
        cfg.numKeyValueHeads = 4
        cfg.intermediateSize = 6144
        cfg.ropeTheta = 10_000_000.0
        cfg.loadTimeQuantBits = 4
        cfg.loadTimeQuantGroupSize = 64
        return cfg
    }()
```

## 5. Серверная устойчивость, TLS и антирегрессионный протокол `DJ-1..DJ-22`

Эксплуатационная надёжность `basalt` закреплена автоматизированным журналом дефектов [`scripts/defect_journal.swift`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/scripts/defect_journal.swift#L1-L90), кодифицирующим 22 класса инженерных инвариантов (`DJ-1..DJ-22`), проверяемых на каждом коммите:

| Группа правил | Диапазон | Защищаемый класс отказов в `basalt` |
|---|---|---|
| **Квантизация и форматы** | `DJ-1`–`DJ-4` | Матрица форматов (`affine`/`mxfp4`/`nvfp4`/`nf4`/`macaq`), запрет дублирования веток режимов, единый контракт `#546` (CLI/REST/MCP/SwiftUI). |
| **Численная и потоковая безопасность** | `DJ-5`–`DJ-8` | Step-0 инициализация, NaN-устойчивость FP16/BF16, epoch-проверки после `await` (#300), отказ от `Task.sleep`, Unicode-безопасное срезание строк. |
| **Процессы, GPU-блокировки и fail-closed** | `DJ-9`–`DJ-13` | Отсутствие зависаний на 64 КБ `Pipe()`, каноническая директория GPU-lock, fail-closed шлюзы, `invalidateCompiledTraces()` после подмены весов, запрет `Mirror`-кастов замыканий. |
| **Безопасность парсеров, ФС и песочниц** | `DJ-14`–`DJ-16` | Изоляция окружения `Process()`, лимиты глубины JSON/GraphQL, `O_NOFOLLOW | O_NONBLOCK` при открытии файлов, pre-decode лимиты изображений и EXIF. |
| **Модельные зонды, приватность и Metal 4** | `DJ-17`–`DJ-22` | Изоляция `@ParameterInfo`, `withBasaltForwardProbe`, zero-reciprocal E8M0, `no-store` приватность, 2-secret изоляция KV между запросами, защита от IOGPU panic, 64-битные смещения MoE и `metalfe` NAX canary. |

### Листинг III.3. Конфигурация TLS 1.3 / mTLS и fail-closed контроль прав приватного ключа (`TLSServerConfig.swift`)

Источник: [`Sources/BasaltCore/Server/TLSServerConfig.swift#L9-L58`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltCore/Server/TLSServerConfig.swift#L9-L58)

```swift
public enum TLSConfigError: Error, Sendable, Equatable, LocalizedError {
    case invalidPort(Int)
    case missingPath(field: String)
    case unreadableFile(field: String, path: String, reason: String)
    case invalidPEM(field: String, path: String, expectedHeader: String)
    case missingClientCAForMTLS
    case insecureKeyPermissions(path: String, mode: UInt16)

    public var errorDescription: String? {
        switch self {
        case .invalidPort(let port):
            "TLS port must be in 1...65535, got \(port)"
        case .missingPath(let field):
            "TLS \(field) path must not be empty"
        case .unreadableFile(let field, let path, let reason):
            "TLS \(field) file '\(path)' cannot be read: \(reason)"
        case .invalidPEM(let field, let path, let expectedHeader):
            "TLS \(field) file '\(path)' is missing PEM block \(expectedHeader)"
        case .missingClientCAForMTLS:
            "mTLS (--tls-require-client-cert) requires --tls-client-ca"
        case .insecureKeyPermissions(let path, let mode):
            "TLS private key '\(path)' has overly broad permissions (0o\(String(mode, radix: 8))); restrict to 0600 or 0400"
        }
    }
}

public struct TLSServerConfig: Sendable, Equatable, Codable {
    public let port: Int
    public let certPath: String
    public let keyPath: String
    public let clientCAPath: String?
    public let requireClientCert: Bool
    public let minimumVersion: TLSProtocolVersion
    public var enforceStrictKeyPermissions: Bool = true

    public init(
        port: Int = 8443,
        certPath: String,
        keyPath: String,
        clientCAPath: String? = nil,
        requireClientCert: Bool = false,
        minimumVersion: TLSProtocolVersion = .tls13
    ) {
        self.port = port
        self.certPath = certPath
        self.keyPath = keyPath
        self.clientCAPath = clientCAPath
        self.requireClientCert = requireClientCert
        self.minimumVersion = minimumVersion
    }
```

## 6. Нейросимволический решатель `TS-LAJEPA-MoE`: Шахматы, Международные шашки и Длинные нарды

Помимо языковых и мультимодальных моделей, `basalt` включает полноценный нейросимволический стек для дискретного планирования и стохастических игр — связку `BasaltEnvs` → `BasaltSolver` → `BasaltSolverMLX` → `BasaltArena`. Универсальная система вех `TS Solver v3` (достигшая 95.00% мастерства по 7 бакетам `ckpt-95`, #1278) объединяет:

- **7 доменных бакетов и строгий аудит вех `TS-LAJEPA-MoE`:** [`Sources/BasaltSolver/TSV3MilestoneGateCore.swift#L3-L80`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/TSV3MilestoneGateCore.swift#L3-L80) и [`Sources/BasaltSolver/TSV3ScaleAndReplayCore.swift#L1-L90`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/TSV3ScaleAndReplayCore.swift#L1-L90).
- **Шахматы и Chess960 (NNUE FullThreats + глубокий поиск):** [`Sources/BasaltEnvs/Chess+Moves.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltEnvs/Chess+Moves.swift#L1-L95), [`Sources/BasaltSolver/ChessFullThreatsEvaluator.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/ChessFullThreatsEvaluator.swift#L1-L95) и [`Sources/BasaltSolver/ChessDeepSearch.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/ChessDeepSearch.swift#L1-L95).
- **Международные шашки 100 и Длинные нарды (стохастический Expectiminimax + реплеи):** [`Sources/BasaltEnvs/Checkers.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltEnvs/Checkers.swift#L1-L95), [`Sources/BasaltEnvs/BackgammonNardeEnv.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltEnvs/BackgammonNardeEnv.swift#L1-L95) и [`Sources/BasaltSolver/BackgammonDeepSearch.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/BackgammonDeepSearch.swift#L1-L95).
- **Сферические банки E-Means и пакетная оценка MLX:** [`Sources/BasaltSolverMLX/SolverArchitecture.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolverMLX/SolverArchitecture.swift#L1-L95) и [`Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift#L1-L95`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift#L1-L95).

### Листинг III.4. Таксономия 7 доменов и строгий гейт вех TS Solver v3 (`TSV3MilestoneGateCore.swift`)

Источник: [`Sources/BasaltSolver/TSV3MilestoneGateCore.swift#L3-L49`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/TSV3MilestoneGateCore.swift#L3-L49)

```swift
public enum TSV3DomainBucket: String, CaseIterable, Sendable, Codable, Equatable, Hashable {
    case rubik2x2 = "rubik_2x2"
    case rubik3x3 = "rubik_3x3"
    case rubik4x4 = "rubik_4x4"
    case rubik5x5 = "rubik_5x5"
    case draughts100 = "draughts100"
    case chess = "chess"
    case chess960 = "chess960"

    public var rubikSize: Int? {
        switch self {
        case .rubik2x2: 2
        case .rubik3x3: 3
        case .rubik4x4: 4
        case .rubik5x5: 5
        case .draughts100, .chess, .chess960: nil
        }
    }

    public var isRubik: Bool { rubikSize != nil }
    public var isTwoPlayer: Bool { !isRubik }

    public static func rubikBucket(for size: Int) -> TSV3DomainBucket? {
        switch size {
        case 2: .rubik2x2
        case 3: .rubik3x3
        case 4: .rubik4x4
        case 5: .rubik5x5
        default: nil
        }
    }
}

public enum TSV3SolveRateSource: String, Sendable, Codable, Equatable {
    case neuralOnly = "neural_only_solve_rate"
    case rubikComplete = "rubik_complete_solve_rate"
}

public struct TSV3MilestoneTarget: Sendable, Codable, Equatable, Hashable {
    public let threshold: Double
    public let label: String

    public init(threshold: Double, label: String? = nil) {
        self.threshold = threshold
        self.label = label ?? "ckpt-\(Int((threshold * 100.0).rounded()))"
    }
}
```

### Листинг III.5. Целочисленные активации NNUE (`CReLU`/`SCReLU`) и стохастическое пространство костей длинных нард

Источники: [`Sources/BasaltSolver/ChessFullThreatsEvaluator.swift#L4-L27`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltSolver/ChessFullThreatsEvaluator.swift#L4-L27) и [`Sources/BasaltEnvs/BackgammonNardeEnv.swift#L41-L79`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Sources/BasaltEnvs/BackgammonNardeEnv.swift#L41-L79)

```swift
public enum NNUEActivationMode: String, Sendable, Codable, Equatable, CaseIterable {
    case crelu
    case screlu

    public func activateInt32(_ raw: Int32) -> Int32 {
        let clamped = max(Int32(0), min(Int32(127), raw))
        switch self {
        case .crelu: return clamped
        case .screlu: return (clamped * clamped) / 127
        }
    }

    public func activateInt16(_ raw: Int16) -> Int32 {
        activateInt32(Int32(raw))
    }

    public func activateFloat(_ x: Float, maxValue: Float = 1.0) -> Float {
        let clamped = min(maxValue, max(0.0, x))
        switch self {
        case .crelu: return clamped
        case .screlu: return (clamped * clamped) / max(Float(1e-6), maxValue)
        }
    }
}

public struct BackgammonDiceRoll: Sendable, Codable, Equatable, Hashable {
    public let high: UInt8
    public let low: UInt8

    public init(die1: Int, die2: Int) throws(BackgammonError) {
        guard (1 ... 6).contains(die1), (1 ... 6).contains(die2) else {
            throw .invalidDie(die1, die2)
        }
        self.high = UInt8(max(die1, die2))
        self.low = UInt8(min(die1, die2))
    }

    init(uncheckedHigh: UInt8, low: UInt8) {
        self.high = uncheckedHigh
        self.low = low
    }

    public var isDouble: Bool { high == low }
    public var weight36: Int { isDouble ? 1 : 2 }
    public var probability: Double { Double(weight36) / 36.0 }

    public var subDice: [Int] {
        if isDouble {
            let v = Int(high)
            return [v, v, v, v]
        }
        return [Int(high), Int(low)]
    }

    public static let all21: [BackgammonDiceRoll] = {
        var rolls: [BackgammonDiceRoll] = []
        rolls.reserveCapacity(21)
        for h in UInt8(1) ... UInt8(6) {
            for l in UInt8(1) ... h {
                rolls.append(BackgammonDiceRoll(uncheckedHigh: h, low: l))
            }
        }
        return rolls
    }()
```

> **Серия «Эволюция ИИ» · Том III** · [Серия](../README.md) · [← Часть VI](01-part6-frontier-2026-2027.md) · [Сводный указатель серии →](03-master-module-and-listing-index.md)
