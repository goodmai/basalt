<p align="center"><img src="images/logo.svg" alt="логотип basalt" width="128"></p>

# basalt — теперь ваш Mac стал AI-лабораторией.

> Запускайте, обучайте, квантуйте, компонуйте и исследуйте открытые LLM, VLM, DiT-модели для изображений/видео/музыки, модели сегментации, нейросетевого TTS, ASR и OCR на Apple Silicon. Один бинарный файл на Swift 6.4 говорит на **OpenAI API, Anthropic API и MCP**, а поверх него — нативное приложение macOS 27 Liquid Glass. Без Python в рантайме. Без облака, если вы сами его не запросите.

[English](README.md) · **Русский** · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Сайт — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Не связан с [jesdga95/basalt](https://github.com/jesdga95/basalt).** Этот проект — goodmai/basalt на Swift и MLX для Apple Silicon, разрабатывается с апреля 2026 года — не имеет отношения к движку инференса на C++/CUDA для GPU NVIDIA, который взял то же название в октябре 2026 года. В одном из следующих релизов мы перейдём на новое название.

📖 **Монография 1:** [Эволюция архитектур нейронных сетей, 1958–2027](docs/monograph/evo.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · чек-лист [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Монография 2:** [Хронологическая эволюция методов дообучения нейронных сетей, 2018–2027](docs/monograph/finetune.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · чек-лист [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Монография 3:** [Интерпретируемость через взаимодействия признаков и аддитивные модели, 2006–2027](docs/monograph/additive.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · чек-лист [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Монография 4:** [Модульная архитектура MoE, слияние, приживление и управление жизненным циклом экспертов (2024–2027)](docs/monograph/moe-experts.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · эпик [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Монография 5:** [Хирургия в пространстве весов, аблитерация, отучение и воскрешение знаний в 4-битных моделях (2024–2027)](docs/monograph/weight-surgery.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · чек-лист [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Монография 6:** [Фронтирный дайджест декабря 2026 года — субкубический prefill, разреженное внимание, запечатанный KV и безопасная маршрутизация MoE](docs/monograph/frontier-dec2026.ru.md), автор Алексей Боклаг, на 12 языках ([все](docs/monograph/README.md)) · чек-лист [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Монография 7:** [Трёхмерная визуализация и проекции пространств весов и архитектур MoE (2000–2027)](docs/monograph/weight-viz-3d.ru.md), автор Алексей Боклаг, на русском и английском ([все](docs/monograph/README.md)) · чек-лист [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Монография 8:** [Глобальный фронтирный обзор ИИ — 19 кластеров на 11 языках (дек. 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md), автор Алексей Боклаг, RU-оригинал ([все](docs/monograph/README.md)) · чек-лист [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Монография 9:** [ИИ в 3D/4D-мирах, игровых движках и пространственно-временной генерации (2025–2027)](docs/monograph/worlds-3d-4d.ru.md), автор Алексей Боклаг, RU-оригинал ([все](docs/monograph/README.md)) · чек-лист [#1813](https://github.com/goodmai/basalt/issues/1813) · таксономия [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Монография 10:** [Рекурсивное самоулучшение ИИ, инженерия активаций, абилитерация и квантизация рассуждающих агентов (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md), автор Алексей Боклаг, RU-оригинал ([все](docs/monograph/README.md)) · чек-лист [#1829](https://github.com/goodmai/basalt/issues/1829) · таксономия [#1312](https://github.com/goodmai/basalt/issues/1312)

[![Сайт](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Релиз v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI Release](https://img.shields.io/badge/CI%20Release-passing-brightgreen)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Аудит безопасности](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![Лицензия: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Модели на HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![Загружаемость LLM/VLM с mlx-community](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Запустить в Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Платформа](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Лестница](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Метрики качества](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Люки конкурентности](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Тесты](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Файлы ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Ловушки падений](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![Локализация EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Цепочка поставок](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Эталонные логиты](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Открытые модели, которые запускает basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Запускает модели с открытыми весами на Apple Silicon. Семейства с верификацией по логитам перечислены ниже; проверенные сборки размещены на <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (см. <a href="docs/models.md#verified-models">docs/models.md</a>). Модели Anthropic имеют закрытые веса и не входят в набор; <i>API</i> Anthropic поддерживается, поэтому Claude Code общается напрямую с локальными моделями.</sub></p>

**Пять возможностей в одном репозитории:** локальный сервер инференса с поддержкой OpenAI/Anthropic/MCP, универсальное квантование «из любого формата в любой» и обучение LoRA/PV-MACaQ, декларативная мультимодельная оркестрация `basalt compose`, живой микроскоп **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) и нативное приложение для macOS 27 Liquid Glass.

### С чего начать

[Индекс для агентов](llms.txt) · [Веб-справочник](https://bas-alt.vercel.app/llms-full.txt) · [Локальная конфигурация MCP](https://bas-alt.vercel.app/.well-known/mcp.json)

| Я хочу | С чего начать |
| --- | --- |
| Запустить локальную модель на Apple Silicon | [Установка](docs/install.md) и [выбор чекпойнта](docs/models.md) на [Hugging Face](https://huggingface.co/goodmai) или [ModelScope](https://www.modelscope.ai/models/goodmai/Basalt) |
| Подключить приложение или код-агента | [REST API](docs/rest-api.md) для клиентов OpenAI и Anthropic, [интеграции](docs/integrations.md) для MCP через stdin/stdout |
| Запустить несколько моделей | [Конфигурация Compose](docs/compose.md) и [команды CLI](docs/commands.md) |
| Распознать вредные, обманчивые или аномальные модели | [Офлайн-аудиты](docs/compose.md#offline-aggregate-audits) (`basalt bench report --audit`, 86 методов) и [руководство по аудиту аномалий](docs/ANOMALY_AUDIT.md) |

### Что нового в v0.24.0 ([список изменений](CHANGELOG.md))

- **Стек Wave 21 ([#1695](https://github.com/goodmai/basalt/pull/1695)) и ноль краш-ловушек.** Выпущены 10-язычный каталог корпусов и лицензионный гейт EU AI Act (`#1690`, закрыто), офлайн Pro Audit Center (`#1676`, закрыто), контракты Pro Observability/Distillation/Labs/Postiz/Vikado (`35` раундов ревью Codex Astra), **`0` crash traps** (`17 → 0`), **`0` люков конкурентности** на `3,128` файлов (`747,763` LOC), **`9,336` тестов / `1,871` сьют** (`43.8%` test/source) и **`1,462/1,462`** EN/RU.
- **FWEM (`#1629`), Sculta (`#1621`), специализация корпусов (`#1658`), Nemotron Compose v3 (`#1693`, `#1694`) и шардированный раннер тестов (`#1696`).** Добавлены Fast Weight External Memory (`#1635`), Sculta студия/Metal-веса (`#1623`), 2D/3D H-Net и ClusteredHead GEMV (`#1622`), `--specialize` с гейтом Auditor (`#1680`), Nemotron Decision 8B + Cascade-3/DFlash2 PV-MACaQ + живое редактирование блоков Compose, `DJ-30` и многопроцессный раннер тестов (`scripts/fast_test_runner.swift`).
- **Проверенный Release Gate C (`86086d9c`, M4 Pro 24 ГБ).** `gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX` (`28.45 tok/s`, TTFT `0.228с`, `6,648 МБ`, `4/4` X-Ray MCP), `NVIDIA-Nemotron-3-Nano-4B-4bit` (`88.65 tok/s`, TTFT `0.066с`, все `25/25` слои Mamba здоровы, `4/4` X-Ray MCP) и `Qwen3-0.6B-FP8` (`162.49 tok/s`, TTFT `0.023с`, `4/4` X-Ray MCP) — `100%` нативные ядра Metal, `0` фоллбэков.

### Что нового в v0.23.0 ([список изменений](CHANGELOG.md))

- **Полный офлайн-аудит `86/86` (`--audit`), мульти-игровые солверы (`#1365`) и 6-осевой математический аппарат (`#1310`).** Завершены все 18 волн (`86/86` методов) офлайн-аудита безопасности, выравнивания, интерпретируемости и поведения (`64/64 PASS` на Release CLI `--audit`, `AuditAll86MethodsContractTests`, `docs/compose.md`), добавлены ядра `Fairy-Stockfish`, `CrazyAra`, `Polygames` и `Ludii`/`PlayStrategy`, а также `AlphaEvolve` (билинейный matmul и мутатор расписаний) и `LeanKernelProofCertificate` (`#1620`), и 4 режима рабочего пространства в `BasaltMac` и офлайн `/admin` (`#1604`).
- **Модели фронтира 2027, 7-волновой стек PHOTON, паритет Uzu/DFlash (`+176%`) и `mlx-swift 0.33.1`.** Добавлены `MatFormer`/`Matryoshka`, `Cartesia H-Net`, `LLaDA 2.0 MoE`, `GatedDeltaNet`, `Titans-MAC`, Meta Muse Glimmer 1.5 30B (`#1489`), волны 14–15 Монографии 1 (`#1610`, `#1611`), 7-волновая оркестрация PHOTON (`#1593`), ускорение DFlash2 быстрее Uzu на `LFM2.5-1.2B`/`Qwen3.5-4B` (`#1491`) и загрузчик upstream HF FP8 `weight_scale_inv` (`#1600`).
- **Живая регрессия релиза (Gate C + 10/10 Agent Tool-Use + Model X-Ray Glassbox MCP).** На M4 Pro 24 ГБ (`4,064` Swift-файлов, `8,208` `@Test`, `0` люков конкурентности): `gemma-4-12B-it-PV-MACaQ-4bit-MXFP4-MLX` (`34.23 tok/s` SLO, `8.93 ГБ`, `8/10` tool-use OFF/ON, `4/4` X-Ray MCP), `NVIDIA-Nemotron-3-Nano-4B-4bit` (`69.50 tok/s` SLO, все `21/21` слои Mamba здоровы, **`10/10`** tool-use OFF / `9/10` ON, `4/4` X-Ray MCP) и `Qwen3-0.6B-FP8` (`114.24 tok/s`, `9/10` tool-use OFF/ON, `4/4` X-Ray MCP) — `100%` нативные ядра Metal, `0` фоллбэков.

### Что нового в v0.22.0 ([список изменений](CHANGELOG.md))

- **Паритет со Strata-Metal (`79.18 tok/s` против `78.7 tok/s`) и ускорение по 6 моделям.** На Apple M4 Pro 24 ГБ (`Qwen4-35B-A3B-PV-MACaQ-3bit`, `--expert-streaming --expert-cache-gb 9 --dflash-pack dflash2-q4_0-sel4.pack`) групповые Q3 Metal-ядра верификации MoE, асинхронное перекрытие split-MoE через `lio_listio`, нативный BF16 DFlash2 (`draft 18.7 → 5.5 мс`, `commit 4.8 → 0.6 мс`) и автоустановка `SmallMQuantizedLinear` ускорили декодирование на **`+60.8%`** (`49.25 → 79.18 tok/s`: `80.25` LRU / `82.36` математика / `74.94` правка кода, пик GPU `11.51 GiB`, `0` свопа), **обогнав Strata-Metal Stock T=1 (`78.7 tok/s`)** без регрессий по всем 6 проверенным моделям (`Qwen4` без драфтера `31.96`, `Gemma-4-12B MACaQ` `31.34`, `Nemotron-4B` `96.95`, `Ling-3.0-tiny` `166.44`, `GigaChat3.1-10B` `133.25 tok/s`).
- **Strata-Metal `F01–F100`, ядра/форматы Uzu, prefill Raon-1 и автообновление ([#1458](https://github.com/goodmai/basalt/pull/1458), [#1460](https://github.com/goodmai/basalt/pull/1460), [#1468](https://github.com/goodmai/basalt/pull/1468), [#1482](https://github.com/goodmai/basalt/pull/1482), [#1484](https://github.com/goodmai/basalt/pull/1484)–[#1486](https://github.com/goodmai/basalt/pull/1486)).** Волны 1–10 Strata-Metal + профили Compose 2.2, 25+ Metal-ядер Uzu и форматы `D4S4`/`QtipGaussian`, фоновое автообновление CLI/приложения, Flash MLA/RDA prefill на Raon-1 (`508–541 tok/s`), совместные 3D-траектории PCA-3D в обсерватории весов и фиксы отката DFlash при wraparound кэша.

### Что нового в v0.21.0 ([список изменений](CHANGELOG.md))

- **LookAtMyQuant (волны 1–4) и сольный паритет на M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** KL-компилятор ранца, частотно-корзинные эмбеддинги Softmax-Fisher, калибровка thinking-трасс, RHT Сильвестра×Пэли и SRAM-треллис ядра Metal, NVMe-сброс KV `k2v1`/`k2v1_disk`, вложенные веса/KV `4→3→2`, Float64 LDLQ, древовидная верификация GDN и нативные загрузчики `OpGraph`/`Turbo4` (**`83.30 tok/s`** plain на `Turbo4-3.6GB` — **`96.6%`** от скорости донора `86.26 tok/s`; **`124.09 tok/s`** на `gemma-4-e2b-it-4bit`, быстрее `donor-omlx` `121.44 tok/s`).
- **3D Weight Observatory, Step-JEPA и гипотезы декодирования PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Интерактивная 3D-обсерватория весов и MoE-маршрутизации в `BasaltMac` (Loss Landscape, TDA Mapper, RMT Spectrum, M-PHATE Trajectory, Outlier Compare, MoE & Spatial) + 4 `xray_*` MCP-инструмента (`90` всего / `55` экспериментальных), единый бэкбон Step-JEPA и гипотезы `H1`/`H2` (`141.75 tok/s` SLO на PHOTON-16x MACaQ 4-bit).
- **Укрепление Magnitude, аудит `main` и GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 на GigaChat4-37B-A4B (принятие `70.2%`, `26.33 tok/s` SLO, `35.76 tok/s` пик, чтение SSD `-59.3%`), кэш-политики SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), ограниченные DFA-грамматики tool-call, изоляция PGID, защита симлинков и путей (`DJ-16`), неблокирующий Mutex pipe I/O (`DJ-9`) и ReDoS-фильтры (`DJ-21`).

### Что нового в v0.20.0 ([список изменений](CHANGELOG.md))

- **Нативный Gemma-4 PHOTON-16x, векторизованный prefill `2.8K tok/s` и паки MACaQ 4/3 бита ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Нативный гетерогенный декодер `PHOTONForCausalLM` для Gemma-4 (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), макроблочный векторизованный prefill энкодера (`2,704–2,807 tok/s`), защита 3D `Conv1d` от квантизации, буферизованные гессианы `MACaQRefiner` и проверенные на M4 Pro паки MACaQ **4-bit** (`8.40 ГБ`, `131.4 tok/s`, `10.06 ГБ` на `35K`) и **3-bit** (`6.91 ГБ`, `139.4 tok/s`, `8.49 ГБ` на `35K`).
- **7 нативных движков шахмат на Swift SIMD + MLX GPU, шашечный GM v2 `512×8` NNUE и живой PlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Внутрипроцессные оценщики Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover и Searchless, `TS-21` INT16 HalfKAv2 + LazySMP, UCI/SPRT REST эндпоинты, GM v2 `512×8` Draughts NNUE с инкрементальным bitboard-XOR аккумулятором, `--draughts-time-ms` и живой мост PlayStrategy.org.
- **Волны G–I: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto и HF CAS-блобы ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo-PHOTON и Looped-PHOTON (`stable_stop`, PV-MACaQ), Qwen4-35B-A3B 1x Engram PLE, `ClusteredOutputHead` CLI, `NVFP4`, приёмник внешних Metal-ядер + `KernelIR`, матрица Парето для UMA, готовность HY-MT3 chrF++, `MathFrontier` (`AletheiaLoopCore`/`LatticeVQ`), маршрутизация HF AWQ/GPTQ/FP8/AutoRound/`compressed-tensors` и поддержка общих CAS-блобов HF Hub.

### Что нового в v0.19.0 ([список изменений](CHANGELOG.md))

- **Zero-Copy `pread` выгрузка MoE, горячие Metal-ядра, KV `Affine4/8` на TensorOps и `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Двухуровневая выгрузка MoE-слэбов GPU+RAM через `pread64` с вытеснением S3-FIFO/LFU/LRU и защитой от преждевременного вытеснения, строгий `index.json` + 64-битные смещения, самоаудит `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, INT8 prefill `oq_a8`, канарейка паритета NAX в `metalfe`, микробенчмарки Cold-L2 с ротируемым буфером, KV `Affine4/8` на TensorOps, `BoundarySnapshotStore`, `VisionFeatureCache`, исправление многотокенного SWA в `RotatingKVCache`, shared-IO в `DFlash2` (`Qwen4-35B-A3B`) и `LoopCD`.
- **Закалка продакшн-сервинга, мультиреестровый хаб, офлайн веб-админка и `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (интеграция в 1 клик с Claude Code/Codex/OpenCode/Copilot + проверка готовности TCP/HTTP), TLS/mTLS, `ForwardFairnessScheduler`, отмена SSE без зомби-задач, `IOGPUMemoryGuard`, аутентификация с запретом по умолчанию + ограничения от SSRF/DFA/параметрического DoS, `ModelScopeHubClient` + пользовательские зеркала + возобновляемая очередь с проверкой SHA-256 + zero-copy обнаружение моделей Ollama/LM Studio, полностью офлайн-панель `/admin` + `/admin/chat` (Gridstack, `iogpu.wired_limit_mb`, тепловая карта использования за 365 дней, Benchmark Runner) и `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Anti-Jitter Menubar, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, паритет локализации EN/RU `556/556`).
- **Универсальные управляющие токены, визуальный паритет LTX-2.5, CSA+HCA/PhaseKV, речь/Omni и линейные SSM на реальных весах, имплантация SwiGLU и модульный жизненный цикл экспертов ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Автообнаружение токенизаторов с нулевого дня, исправление 7 багов визуального/3D-VAE паритета LTX-2.5, обратный проход BF16 FlashAttn уровня ICLR 2027 и поканальный FP8/MXFP8 `#546`, F5-TTS/CosyVoice3/Moshi/Omni, паритет на реальных весах для RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, условная имплантация нейронов SwiGLU, **6 исследовательских монографий на 11 языках (включая португальский и корейский)** и **README на 12 локалях**.
- **Движок Монографий 4–6, STEEL Sparse MLA кластер/ANE, PlayStrategy.org Bot API, внешние загрузчики MACaQ и 3-томная KDP-книга на пин-коммите ([#1324](https://github.com/goodmai/basalt/issues/1324)–[#1329](https://github.com/goodmai/basalt/issues/1329), [#1332](https://github.com/goodmai/basalt/issues/1332), [#1338](https://github.com/goodmai/basalt/issues/1338), [#1340](https://github.com/goodmai/basalt/issues/1340), [#1346](https://github.com/goodmai/basalt/issues/1346), [#1347](https://github.com/goodmai/basalt/issues/1347), [#1349](https://github.com/goodmai/basalt/pull/1349)).** Слияние и прививка экспертов `THESEUS`/`HARC`/`PRIME`/`TIES`/`DARE`/`DELLA`, обратимый soft-disable `SteerMoE`/`GRIP`/`MoTE`, физическая эксцизия `REAP`/`OptEP+EWU`/`AlphaEdit`/`LEACE`/`MPOA` + 4-битный шлюз воскрешения, `Wanda 2:4` и `SVD-LLM`, все `22/22` метода Декабрьского фронтира (`DropKS`, `MiniMesh SSR`, `CHALICE`, `PSA`, `SealKV`, `CAR-KV`), STEEL Sparse MLA + shard-before-load кластер + opt-in `!hasNAX` ANE, `SECURITY.md` + `slice_model.py` + `DJ-23`, PlayStrategy.org Bot API для шашек/нард (`basalt solver playstrategy --uci-stdio`), нативные загрузчики `hermitdave/macaq-mlx` и `huawei-csl/MACaQ`, релизы **`Qwen3-4B-PHOTON`** (`13.37 PPL` / `7.63` чат), **`TS-21` NNUE** и **`TS-22` Нарды** на HF, а также 3-томник Amazon KDP «Эволюция ИИ» с 860 ссылками, зафиксированными на коммит `35d7015545b5`.
- **Расширение TS Solver v3 на несколько игр (рейтинг `1919` в блиц на Lichess, игра на 10 досках в шахматы/шашки/нарды и автообучение на повторах `TS-23`, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Слияние `TS-20` `rsLoRA` DoRA с нулевыми накладными расходами (`100%` побед вплоть до 1754 Эло, одновременная игра на 10 досках), короткие и длинные нарды (`BackgammonNardeEnv` + Expectiminimax по 21 броску + 10 досок), а также автономная переразметка DAgger на повторах Lichess + 3-уровневый гейт `SPRTShadowGate`.

| Модель | Архитектура | Эталон |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | скользящее окно + полное внимание, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | гибридное линейное/полное внимание, плотная | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | гибридная свёртка + внимание, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | гибридный RDA + NoPE Gated MLA + Helmert mHC + PLE v2, плотная | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | гибридный RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 экспертов, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Запуск в один клик (`Run with Basalt` · более 65 проверенных сборок на [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

На каждой карточке модели есть кнопка **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)), которая открывает `Basalt.app` по ссылке `basalt://run?model=...` или выводит точную команду для CLI:

| Модель / Стек | Назначение и расход памяти на Mac 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.22** · 35B MoE (`A3B`) 3-бит PV-MACaQ (**`79.18 tok/s`** с DFlash2 в `11.51 GiB`, `31.96` без драфтера, `0` свопа), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-бит PV-MACaQ (`~15 ГБ`, зрение + чат) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Модель биологии отдельных клеток `CellGemma-E4B` 4-бит PV-MACaQ с защитой словаря генов | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT на каждый день для чата, зрения и аудио (`~7.6 ГБ`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B плотная 3.2 bpw PV-MACaQ для Mac на 24 ГБ (`15.1 ГБ`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B плотная 3-бит PV-MACaQ, Ladder `5/5` (`11.5–12.4 ГБ`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-бит MACaQ (`14.6 ГБ`, `64–75` tok/s со switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE в `37.7 ГБ` со стримингом с SSD (`8.77` tok/s, `0` свопа) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B тернарная Hadamard (`7.4 ГБ`, `27.1` tok/s с `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Рекомендуемый Compose-стек для 24 ГБ (Чат + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Другие проверенные модели (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Модель / Стек | Назначение и расход памяти на Mac 24 ГБ | Запуск |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), эталонно верифицирована (`14.9 ГБ`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B плотная 4-бит PV-MACaQ (`15.3 ГБ`, `11.6` tok/s, KL `0.0145` отн. BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (`10.0 ГБ`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO нативный i-quant (`11.8 ГБ`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B гибридная свёртка + внимание MoE, эталонно верифицирована (`~12.6 ГБ`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B гибрид свёртка/внимание (`156–170` tok/s, пик GPU `1.16 ГБ`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B зрение-язык (`138–157` tok/s, пик GPU `1.72 ГБ`, верифицированное OCR) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | Нейросетевой TTS 44.1 кГц на 43 языках (`2.24 ГБ`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR на энкодере зрения с официальным тайлингом 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B локальный решатель System One (точность `98.9%`, `−77%` токенов LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Инференс, мультимодальность и стриминг

- **Совместимые API для ваших инструментов.** Направьте Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDK, Continue, Cline, aider, Claude Desktop и Cursor (через MCP с `--mcp-enable`/`--mcp-disable`) напрямую на ваш Mac.
- **Быстрая работа на Apple Silicon 24 ГБ.** На M4 Pro 24 ГБ: `Qwen4-35B-A3B-PV-MACaQ-3bit` выдаёт **`79.18` tok/s** с DFlash2 (`11.51 GiB` со стримингом, `0` свопа; `31.96` без драфтера), `Ling-3.0-tiny-4bit` — `166.44` tok/s (`4.34 GiB`), `GigaChat3.1-10B-A1.8B` — `133.25` tok/s (`6.55 GiB`), `Nemotron-3-Nano-4B` — `96.95` tok/s (`2.45 GiB`), `Flint-40B-A2.5B` — `67.0` tok/s (`17.6 ГБ`), `Ornith-1.5-35B-A3B-MACaQ-3bit` — `64–75` tok/s (`14.6 ГБ`), `Gemma-4-12B-PV-MACaQ-4bit` — `31.34` tok/s (`7.42 GiB`), `Qwen3.8-27B-PV-MACaQ-3bit` — `15.6–16.7` tok/s (`11.5–12.4 ГБ`, Ladder `5/5`), а `Ternary Bonsai 2 27B` — `27.1` tok/s с `--mtp` (`7.4 ГБ`).
- **Модели больше объёма ОЗУ при нулевом свопе.** `--expert-streaming` подгружает экспертов MoE с NVMe через коалесцированный AIO (`Qwen3.6-35B-A3B-8bit` 37.7 ГБ на `8.77` tok/s, `0` свопа; `Qwen4-35B-A3B` в `11.51 GiB` на **`79.18` tok/s** с DFlash2 / `31.96` tok/s без драфтера) в сочетании с префиксным деревом `PromptCache`, 2–8-битным квантованием KV (`kvarn`, `qjl`, `turbo4`, `polar4`) и спекулятивным декодированием по поиску в промпте (`1.8–3.6×` на правках кода).
- **Мультимодальный стек, проверенный на реальных весах.** Бэкенды изображений/видео/аудио/зрения верифицированы на реальных весах: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` и `DeepSeek-OCR-2`.

Подробнее: [REST API](docs/rest-api.md) · [интеграции](docs/integrations.md) · [команды и флаги](docs/commands.md) · [модели](docs/models.md) · [бенчмарки](docs/benchmarks.md)

## Обучение и квантование

- **Универсальный конвертер «из любого формата в любой» (`basalt models convert`).** Конвертируйте между `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (плотные, MoE и 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw) и `GSQ-RCO` — с единой поддержкой в CLI, REST `/v1/models/convert*` и macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning и PV-MACaQ.** Чередует непрерывное обновление масштаба/смещения с дискретным гессианским уточнением переворота знаков/битов по блокам Уолша–Адамара (теперь ускорено слитым Metal-ядром переворота): на `Qwen3.5-9B` переход `8-bit → 4-bit PV-MACaQ` сокращает расход ОЗУ на `33%` и ускоряет декодирование на `+52%` с точным паритетом `4/5` на Ladder.
- **LoRA / PHM / OFT, апсайклинг `PHOTON` и сервисинг с контролем качества.** Запускайте `basalt models train`, `distill`, `cluster` и квантованное по времени MCP `train_experts` с автоматическим побитовым откатом при деградации KL или перплексии на отложенной выборке.

Подробнее: [команды обучения](docs/commands.md) · [самообучение и гейт качества](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) и управление

- **Декларативные мультимодельные системы.** Объединяйте локальные и облачные модели, дедупликацию ОЗУ, режимы `resident` / `on-demand` / `sequential`, семантический кэш `LANTERN`, гейт подтверждения `HITL` (`/v1/mcp/approvals`) и `SymbolicKnowledgeGraph` в одном YAML-файле.
- **117 встроенных профилей (`16–256 ГБ` Mac).** Оцените объём до скачивания (`basalt compose plan`), запустите одной командой (`basalt compose up 24gb-voice-zonos`), применяйте изменения на лету и проводите бенчмарки декларативно (`compose bench`).

Подробнее: [справочник Compose](docs/compose.md) · [пайплайны](docs/pipelines.md) · [облачные решения](docs/cloud-decisions.md)

## Исследования: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Живая интроспекция и Монография 3 (`28 / 28`).** Инспектируйте работающие модели через `basalt xray` (`glassbox`), `POST /v1/xray/*` и MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, эпистемические состояния Белнапа `SIXTEEN_3`, спектры Марченко–Пастура, OpenMetrics).
- **Обратимая хирургия (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` и `introspect` — любое изменение представляет собой отменяемое наложение в памяти с TTL и журналом аудита; веса на диске никогда не затрагиваются.
- **Исполняемые бенчмарки.** Официальная 5-ступенчатая лестница программирования (включая лунную миссию Земля–Луна), ARC-AGI pass@2 и `TS Solver v3` (**95.0%** мастерства по 7 бакетам).

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-loss-landscape-3d.gif" alt="Живой 3D Loss Landscape в BasaltMac на Qwen4-35B-A3B"><br><sub><b>3D Loss Landscape</b> (<code>Qwen4-35B-A3B</code>, <code>47.5 мс</code>)</sub></td>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-trajectory-pca3d.gif" alt="Живая 3D-траектория PCA-3D в BasaltMac на Qwen4-35B-A3B"><br><sub><b>3D-траектория (<code>PCA-3D</code>)</b> (<code>T=0.85, C=0.88</code>)</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-smoothquant-alpha-sweep.gif" alt="Живой SmoothQuant / MACaQ свип альфы в BasaltMac на Qwen4-35B-A3B"><br><sub><b>Свип SmoothQuant / MACaQ α</b> (<code>10.54×</code> снижение пиков)</sub></td>
    <td align="center" width="50%"><img src="docs/monograph/images/weight-viz-3d/qwen4-moe-routing-domains.gif" alt="Живая маршрутизация MoE по 6 доменам в BasaltMac на Qwen4-35B-A3B"><br><sub><b>Живой роутинг MoE (6 доменов)</b> (<code>256</code> экспертов, <code>97.98%</code> SIEVE+PSR)</sub></td>
  </tr>
</table>

Подробнее: [Model X-Ray (Glass-Box) и инструменты исследований](docs/research-tools.md) · [научные основы (95+ статей)](docs/research-foundations.md) · [бенчмарки](docs/benchmarks.md)

## Basalt для Mac

Нативное приложение на SwiftUI для macOS 27 Liquid Glass (EN/RU) поверх управляемого движка: тёплое окно за 257 мс, 0 пробуждений в простое, `ConvertModelSheet`, браузер Hugging Face Xet, профили Compose (`⌥⌘C`), локальная речь, быстрый запрос `⌥Space` и ссылки в 1 клик `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — профиль Compose активен на движке" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — чат с открытым инспектором" width="49%"></picture></p>

Подробнее: [Basalt для Mac](docs/mac-app.md)

---

## Быстрый старт

Требования: macOS 27+, Apple Silicon M1–M4, 2–38 ГБ на диске в зависимости от модели (для сборки из исходников требуются Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; см. [docs/install.md](docs/install.md)).

**Готовый бинарный файл для Apple Silicon (Xcode не нужен):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew и Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # подбирает модель, подходящую для вашего Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# в другом терминале: Claude Code на базе вашего локального GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Стриминг MoE, Compose и Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 профилей для Mac с 16–256 ГБ
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Верификация сообществом для моделей `> 81B`

Тестовый стенд мейнтейнера — Mac на Apple Silicon с 24 ГБ памяти, поэтому архитектуры с более чем **81B общих параметров** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) поставляются с паритетом на юнит- и мини-фикстурах (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) и полагаются на **прогоны на реальных весах силами сообщества** на Mac с 64–512 ГБ (или на машинах с большим NVMe и `--expert-streaming`). Откройте [заявку верификации модели сообществом](.github/ISSUE_TEMPLATE/community-model-verification.yml) или приложите чек-лист ниже (полное руководство см. в [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Чек-лист верификации сообществом и шаблон метрик (модели &gt; 81B)</summary>

```markdown
- **Модель и квантование:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Оборудование и сборка:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Гейты:** [ ] Реальные веса загружены (без заглушек) · [ ] `basalt explain` UMA ≤ 0.85 рабочего набора · [ ] Ноль ошибок OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Связный многоходовой диалог + повторное использование prefix-cache
- **Метрики:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Пик UMA (`GB`) | Своп (`MB`) | Чтение SSD при стриминге (`GB`) / Попадания в кэш (`%`)
```

</details>

---

## Документация

> Локализованная документация в `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Тема | Документ |
|---|---|
| Установка, требования, сборка из исходников, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Команды CLI, флаги `serve`, `basalt xray` (`glassbox`), prompt cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, конвертер, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDK, MCP для Claude Desktop и Cursor | [docs/integrations.md](docs/integrations.md) |
| Проверенные модели, стек на Hub `goodmai` и загрузка | [docs/models.md](docs/models.md) |
| Бенчмарки, лестница программирования, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Справочник Compose, пайплайны и облачные решения | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt для Mac и глубокие ссылки `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), телеметрия, эксперименты, самообучение, дистилляция | [docs/research-tools.md](docs/research-tools.md) |
| Научные основы (95+ статей) и архитектура | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Руководства по облаку (OpenRouter, стоимость, сравнение моделей) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Работа с AI-агентами, дорожная карта, конфиденциальность | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Участие в разработке и список изменений | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Лицензия

[MIT](LICENSE) © 2026 goodmai

Веса моделей **не** покрываются этой лицензией — каждая модель на HuggingFace распространяется на собственных условиях.
