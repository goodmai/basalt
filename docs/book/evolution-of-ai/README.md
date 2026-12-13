# Эволюция ИИ — Серия в 3 томах (Amazon KDP `6" × 9"` & EPUB3)

**Автор:** Алексей Боклаг (Aleksei Boklag)  
**Формат серии:** 3 самостоятельных тома для печати Amazon KDP (`6" × 9"`, 152.4 × 228.6 мм), Kindle EPUB3, Leanpub и ЛитРес  
**Инженерная платформа:** `basalt` — Swift 6.4 (`strict concurrency .v6`), MLX-Swift, Metal 3.2/4, macOS 27  
**Зафиксированный коммит кода:** [`35d7015545b5e6f3368c434543b4010fb5dfa478`](https://github.com/goodmai/basalt/tree/35d7015545b5e6f3368c434543b4010fb5dfa478) *(все ссылки на исходный код и `#Lstart-Lend` неизменяемы)*  
**Лицензия:** текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), листинги кода — MIT

---

## Концепция трёхтомного издания

**«Эволюция ИИ»** объединяет без сокращений все шесть русскоязычных монографий из [`docs/monograph/`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/docs/monograph/README.md) и добавляет сквозной инженерный разбор 14 ключевых Swift 6.4 модулей **`basalt`**, превращая почти 70 лет математической теории (1958–2027) в воспроизводимую трёхтомную инженерную серию с автоматически проверяемыми ссылками на реальный код и тесты `Swift Testing`.

- **Суммарный объём 3 томов:** ~128,441 слов · 7,606 строк · 502 формульных изображений · **~588 печ. стр. KDP `6"×9"`**
- **Курируемых верифицированных ссылок на `Sources/` и `Tests/`:** 124 (плюс все ссылки Приложений В исходных монографий)
- **Полный охват репозитория:** все 26 таргетов [`Package.swift`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/Package.swift#L1-L286)
- **Гарантия целостности:** `python3 scripts/build_book_ru.py --build --verify` проверяет 100% пермалинков к зафиксированному коммиту (`git cat-file`), относительных ссылок, формульных изображений и диапазонов `#Lstart-Lend`.

## Каталог томов и спецификация Amazon KDP (`6" × 9"`)

| Том | Название и состав | Слов | Формул | Оценка стр. (`6"×9"`) | Корешок KDP (бел. / крем.) | Поля (gutter) |
|---|---|---:|---:|---:|---|---|
| **[Том I](vol1/README.md)** | **Эволюция ИИ. Том I: Архитектуры и дообучение нейронных сетей (1958–2027)**<br>Предисловие к серии · Часть I (`evo`) · Часть II (`finetune`) · Приложение Тома I | 63,687 | 502 | ~304 стр. | `0.685 in` (17.4 мм) / `0.76 in` | `0.75 in` |
| **[Том II](vol2/README.md)** | **Эволюция ИИ. Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов**<br>Часть III (`additive`) · Часть IV (`moe-experts`) · Часть V (`weight-surgery`) · Приложение Тома II | 46,120 | 0 | ~196 стр. | `0.441 in` (11.2 мм) / `0.49 in` | `0.625 in` |
| **[Том III](vol3/README.md)** | **Эволюция ИИ. Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027**<br>Часть VI (`frontier-dec2026`) · Инженерный разбор 14 Swift 6.4 модулей `basalt` · Сводный указатель серии | 18,634 | 0 | ~88 стр. | `0.198 in` (5.03 мм) / `0.22 in` | `0.5 in` |

## Полная структура глав серии

### [Том I: Архитектуры и дообучение нейронных сетей (1958–2027)](vol1/README.md)
- [Предисловие к серии и сквозная архитектура 14 модулей `basalt`](vol1/00-series-preface.md)
- [Часть I. Эволюция архитектур, механизмов и алгоритмов обучения (1958–2027)](vol1/01-part1-architectures-1958-2027.md)
- [Часть II. Хронологическая эволюция методов дообучения и выравнивания (2018–2027)](vol1/02-part2-finetuning-2018-2027.md)
- [Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры](vol1/03-appendix-vol1-modules-and-listings.md)

### [Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов](vol2/README.md)
- [Часть III. Интерпретируемость через взаимодействия признаков и аддитивные модели (2006–2027)](vol2/01-part3-interpretability-additive.md)
- [Часть IV. Модульная MoE-архитектура, слияние, пересадка и жизненный цикл экспертов (2024–2027)](vol2/02-part4-moe-merging-lifecycle.md)
- [Часть V. Хирургия пространства весов, аблитерация, разучивание и 4-битное воскрешение (2024–2027)](vol2/03-part5-weight-surgery-abliteration.md)
- [Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и MoE](vol2/04-appendix-vol2-modules-and-listings.md)

### [Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027](vol3/README.md)
- [Часть VI. Декабрьский фронтир 2026–2027: субкубический prefill, разреженное внимание, KV-защита и MoE](vol3/01-part6-frontier-2026-2027.md)
- [Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..DJ-22`, `TS-LAJEPA-MoE`](vol3/02-basalt-engineering-deep-dive.md)
- [Полный сводный указатель всех 26 таргетов `Package.swift`, листингов кода и тестов](vol3/03-master-module-and-listing-index.md)

## Архитектура трёхтомника и отображение на модули `basalt`

```mermaid
flowchart LR
    V1["Том I: Архитектуры 1958-2027 и Дообучение"]
    V2["Том II: Glass-Box XAI, Модульные MoE и Хирургия весов"]
    V3["Том III: Apple Silicon, Metal 3.2/4 и Фронтир 2026-2027"]

    M1["BasaltCore + BasaltSpeech + BasaltHarness"]
    M2["BasaltAdditive + BasaltAdditiveMLX"]
    M3["BasaltDKECore + BasaltWSC"]
    M4["BasaltInference (MLX + Metal 3.2/4)"]
    M5["BasaltServer + BasaltCLI + BasaltApp"]
    M6["BasaltEnvs + BasaltSolver + BasaltSolverMLX"]

    V1 --> M1
    V1 --> M4
    V1 --> M5
    V2 --> M2
    V2 --> M3
    V2 --> M4
    V2 --> M5
    V3 --> M4
    V3 --> M5
    V3 --> M6
```

## Матрица международной дистрибуции (Amazon KDP / Leanpub / ЛитРес)

Компилятор `scripts/build_book_ru.py` поддерживает флаг `--lang <code>` для сборки изданий на 12 языках (`ru, en, de, es, pt, fr, ja, ko, zh, id, ar, sw`) из корпуса `docs/monograph/*.<lang>.md`:

| Язык (`--lang`) | Площадки дистрибуции | Статус монографий в дереве | Команда KDP-экспорта |
|---|---|---|---|
| `ru` (Эволюция ИИ) | Leanpub / ЛитРес / Direct PDF & EPUB3 | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang ru --kdp-export --out-dir /tmp/kdp-ru` |
| `en` (Evolution of AI) | Amazon KDP (US / UK / EU / Global Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang en --kdp-export --out-dir /tmp/kdp-en` |
| `de` (Evolution der KI) | Amazon KDP (DE / AT / CH Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang de --kdp-export --out-dir /tmp/kdp-de` |
| `es` (Evolución de la IA) | Amazon KDP (ES / MX / US-ES Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang es --kdp-export --out-dir /tmp/kdp-es` |
| `pt` (Evolução da IA) | Amazon KDP (BR / PT Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang pt --kdp-export --out-dir /tmp/kdp-pt` |
| `fr` (Évolution de l'IA) | Amazon KDP (FR / CA / BE / CH Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang fr --kdp-export --out-dir /tmp/kdp-fr` |
| `ja` (AIの進化) | Amazon KDP (JP Paperback 6×9 & Kindle EPUB3) | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang ja --kdp-export --out-dir /tmp/kdp-ja` |
| `zh` (人工智能的演进) | Leanpub / Direct EPUB3 & 6×9 Print PDF | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang zh --kdp-export --out-dir /tmp/kdp-zh` |
| `ko` (AI의 진화) | Leanpub / Ridibooks / EPUB3 & Print PDF | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang ko --kdp-export --out-dir /tmp/kdp-ko` |
| `id` (Evolusi AI) | Google Play Books / Leanpub / EPUB3 & Print PDF | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang id --kdp-export --out-dir /tmp/kdp-id` |
| `ar` (تطور الذكاء الاصطناعي) | Amazon KDP Kindle (AR EPUB3) / Leanpub | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang ar --kdp-export --out-dir /tmp/kdp-ar` |
| `sw` (Mageuzi ya Akili Bandia (AI)) | Leanpub / Open Access EPUB3 & 6×9 Print PDF | **6 / 6 (100% готово)** | `python3 scripts/build_book_ru.py --lang sw --kdp-export --out-dir /tmp/kdp-sw` |

## Сборка, строгая проверка ссылок и экспорт в Amazon KDP (EPUB3 + Print PDF `6"×9"`)

```bash
# 1. Пересобрать все 3 тома в docs/book/evolution-of-ai/ и проверить 100% ссылок и изображений
python3 scripts/build_book_ru.py --build --verify

# 2. Сформировать готовый KDP-пакет (vol1.md, vol2.md, vol3.md, kdp-metadata.yaml, build_kdp.sh)
python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai

# 3. Собрать KDP-пакет на английском / немецком / испанском / японском (для Amazon KDP)
python3 scripts/build_book_ru.py --lang en --kdp-export --out-dir /tmp/kdp-evolution-of-ai-en

# 4. Скомпилировать 3 тома в EPUB3 и печатные PDF 6"×9" через pandoc + xelatex
bash /tmp/kdp-evolution-of-ai/build_kdp.sh
```

Компилятор и валидатор: [`scripts/build_book_ru.py`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/scripts/build_book_ru.py#L1-L75).
