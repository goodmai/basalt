> **Серия «Эволюция ИИ» · Том I** · Автор: Алексей Боклаг (Aleksei Boklag) · [Серия](../README.md) · [Оглавление Тома I](README.md) · [Часть I →](01-part1-architectures-1958-2027.md)

# Предисловие к серии «Эволюция ИИ» и сквозная архитектура `basalt`

Трёхтомная серия **«Эволюция ИИ»** объединяет без единого сокращения шесть авторских русскоязычных монографий (1958–2027) и связывает академическую математическую теорию с живой кодовой базой **`basalt`** на Apple Silicon (`Swift 6.4`, strict concurrency `.v6`, `macOS 27`, `MLX-Swift`, `Metal 3.2/4`).

Издание спроектировано специально под формат трёхтомной книжной серии **Amazon KDP `6" × 9"` (152.4 × 228.6 мм)** и **EPUB3**: каждый том обладает законченной тематической дугой, комфортным печатным объёмом (~280–370 страниц), верифицированными листингами Swift 6.4 / Metal MSL и воспроизводимыми тестами `Swift Testing`.

## Логика трёх томов

1. **[Том I](README.md) — Архитектуры и дообучение нейронных сетей (1958–2027):** фундаментальная эволюция архитектур (Часть I) и методов пост-обучения, PEFT, RLVR и квантизации (Часть II).
2. **[Том II](../vol2/README.md) — Интерпретируемость Glass-Box, модульные эксперты и хирургия весов:** аддитивные стеклянные модели и взаимодействия Шепли (Часть III), модульный жизненный цикл MoE (Часть IV) и посттренировочная хирургия весов, аблитерация, разучивание и 4-битное воскрешение MACaQ (Часть V).
3. **[Том III](../vol3/README.md) — Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027:** декабрьский исследовательский фронтир (Часть VI), сквозной инженерный разбор 14 Swift 6.4 модулей `basalt` (`Metal 3.2/4 Roofline`, `pread64` MoE offload, `DFlash2`/`Affine4/8` KV, `DJ-1..DJ-22`, `TS-LAJEPA-MoE`) и полный сводный указатель всех 26 таргетов `Package.swift`.

## Инженерные инварианты кодовой базы `basalt`

На момент сборки серии (зафиксированный коммит: [`613d2a9ab10865187bce6dc77d709747a6d1633c`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c)) [`Package.swift`](https://github.com/goodmai/basalt/blob/613d2a9ab10865187bce6dc77d709747a6d1633c/Package.swift#L1-L286) объединяет **26 таргетов** (**3,128** файлов `.swift`, **793,540** строк кода):

- **Value Core / Actor Shell:** математические редьюсеры, планировщики UMA, расчёт преимуществ RLVR, таблицы EBM/GA2M, кодеки `.bwse`/`.bslt` и правила игр изолированы в чистых `Sendable`-типах; владение GPU-ресурсами и сетевыми потоками локализовано в акторах без `NSLock`/`DispatchQueue`/`@unchecked Sendable`.
- **Swift 6.4 Ownership:** `InlineArray`, `Span`/`RawSpan`, `UniqueBox`/`UniqueArray` и типизированные ошибки `throws(BasaltError)` устраняют лишний ARC/CoW-трафик на горячих путях.
- **Правило допуска Metal-ядер (#228):** каждое ядро `MLXFast.metalKernel` принимается строго вместе с паритетным тестом против штатного графа MLX на `TinyModel.make(_:)`.
- **Строгая изоляция UI:** `BasaltApp`/`BasaltMac` и офлайн Web Admin (`/admin`) работают строго через REST/SSE.

## Карта 14 ключевых модулей `basalt`

| № | Модуль | Файлов `.swift` | Строк кода | Тома серии | Назначение |
|---:|---|---:|---:|---|---|
| 1 | `BasaltCore` ([`Sources/BasaltCore/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltCore)) | 518 | 139,393 | Тома I–III | Чистое ядро значений (Value Core): конфигурации 219+ моделей, планировщик UMA, RLVR/DPO/GRPO, Explainability/SHAP, `.bslt` RFC-001, TLS и телеметрия. |
| 2 | `BasaltInference` ([`Sources/BasaltInference/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltInference)) | 934 | 261,238 | Тома I–III | Вычислительное сердце на MLX-Swift и Metal 3.2/4: трансформеры, SSM/DeltaNet, PHOTON, MoE/pread64, MACaQ, NSA/DSA, DFlash2, хирургия весов и обучение. |
| 3 | `BasaltAdditive` ([`Sources/BasaltAdditive/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltAdditive)) | 5 | 2,518 | Том II (Часть III) | Классические и непараметрические стеклянные аддитивные модели: Spline GAM, COSSO, SpAM, HDAM, EBM, GA2M, OAK, GP, SKIM-FA, LSS. |
| 4 | `BasaltAdditiveMLX` ([`Sources/BasaltAdditiveMLX/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltAdditiveMLX)) | 6 | 2,861 | Том II (Часть III) | 16 нейронных аддитивных семейств на Apple Silicon MLX: NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, SIAN, ORSF, ANOVA-TPNN, CALM, GAMformer. |
| 5 | `BasaltDKECore` ([`Sources/BasaltDKECore/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltDKECore)) | 10 | 3,656 | Том II (Часть V) | Ядро динамического редактирования знаний (DKE): правила фактов, бинарный кодек `.bwse`, шлюз Ахо — Корасика и EVT-калибровка. |
| 6 | `BasaltWSC` ([`Sources/BasaltWSC/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltWSC)) | 13 | 4,808 | Том II (Часть V) | World-Scale Corpus (`.bwst`): минимальные совершенные хеш-таблицы (SwiftMPHF) и модифицированное сглаживание Кнесера — Нея для контроля сдвига. |
| 7 | `BasaltSpeech` ([`Sources/BasaltSpeech/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltSpeech)) | 10 | 3,398 | Том I (Часть I) | Полнодуплексная речь (Moshi/PersonaPlex), кодек Mimi, Flow-Matching TTS и мультимодальная транскрипция. |
| 8 | `BasaltEnvs` ([`Sources/BasaltEnvs/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltEnvs)) | 54 | 9,761 | Тома I, III | Детерминированные и стохастические игровые среды (шахматы, Chess960, международные шашки 100, длинные нарды, кубик Рубика). |
| 9 | `BasaltSolver` ([`Sources/BasaltSolver/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltSolver)) | 51 | 14,891 | Тома I, III | Классический и гибридный поиск: NNUE FullThreats / HalfKAv2, альфа-бета, таблицы транспозиций, TS-LAJEPA-MoE реплеи и вехи. |
| 10 | `BasaltSolverMLX` ([`Sources/BasaltSolverMLX/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltSolverMLX)) | 40 | 7,325 | Тома I, III | Нейросетевые решатели на MLX: TS Solver v3, сферические онлайн-банки E-Means и пакетные оценщики политики/ценности. |
| 11 | `BasaltServer` ([`Sources/BasaltServer/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltServer)) | 170 | 28,369 | Тома II, III | HTTP/SSE/GraphQL/MCP сервер на Hummingbird 2, офлайн Web Admin (`/admin`), Model X-Ray и телеметрия `/v1/telemetry/frontier`. |
| 12 | `BasaltCLI` ([`Sources/BasaltCLI/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltCLI)) | 186 | 28,685 | Тома I–III | Интерфейс командной строки (`serve`, `chat`, `models train/convert`, `additive`, `xray`, `solver`, `explain`, `lock`). |
| 13 | `BasaltAppCore` ([`Sources/BasaltAppCore/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltAppCore)) | 42 | 6,578 | Тома I, III | Редьюсеры и REST-клиенты настольного приложения (`ModelConvertReducer`, `EngineClient`, `AntiJitterTelemetryCore`). |
| 14 | `BasaltApp` ([`Sources/BasaltApp/`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c/Sources/BasaltApp)) | 37 | 7,298 | Тома I, III | Нативные SwiftUI-представления: чат, инспектор, универсальный `ConvertModelSheet`, студия тем OKLCH. |

## Граф зависимостей модулей `basalt`

```mermaid
flowchart LR
    Core["BasaltCore (Value Core, UMA, RLVR, BSLT)"]
    Add["BasaltAdditive (EBM, GA2M, Spline, LSS)"]
    AddMLX["BasaltAdditiveMLX (16 Neural GAMs / MLX)"]
    DKE["BasaltDKECore (BWSE, Aho-Corasick, EVT)"]
    WSC["BasaltWSC (BWST, MPHF, Kneser-Ney)"]
    Speech["BasaltSpeech (Moshi Duplex, Flow TTS)"]
    Envs["BasaltEnvs (Chess, Checkers, Narde)"]
    Solver["BasaltSolver (NNUE FullThreats, TS-LAJEPA-MoE)"]
    SolverMLX["BasaltSolverMLX (TS Solver v3 / MLX)"]
    Inf["BasaltInference (MLX, Metal 3.2/4, MoE, Surgery)"]
    Srv["BasaltServer (Hummingbird 2, REST, MCP, /admin)"]
    AppCore["BasaltAppCore (REST Client, Reducers)"]
    App["BasaltApp / BasaltMac (SwiftUI Pro)"]
    CLI["BasaltCLI / Basalt (Unified CLI)"]

    Core --> Add
    Core --> AddMLX
    Add --> AddMLX
    Core --> DKE
    Core --> WSC
    Core --> Speech
    Core --> Inf
    DKE --> Inf
    WSC --> Inf
    Envs --> Solver
    Core --> SolverMLX
    Solver --> SolverMLX
    Core --> Srv
    Add --> Srv
    AddMLX --> Srv
    Core --> AppCore
    AppCore --> App
    Inf --> CLI
    Srv --> CLI
    Speech --> CLI
    SolverMLX --> CLI
```

> **Серия «Эволюция ИИ» · Том I** · [Оглавление Тома I](README.md) · [Перейти к Части I →](01-part1-architectures-1958-2027.md)
