> **Серия «Эволюция ИИ»** · [← Том I](../vol1/README.md) · [Хаб серии](../README.md) · [Том III →](../vol3/README.md)

# Эволюция ИИ. Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов

*Аддитивные модели, взаимодействия Шепли, жизненный цикл MoE, аблитерация, разучивание и 4-битное воскрешение*

**Автор:** Алексей Боклаг (Aleksei Boklag)  
**Том:** II из 3 · **Формат печати:** Amazon KDP `6" × 9"` (152.4 × 228.6 мм) + EPUB3  
**Зафиксированный коммит кода:** [`613d2a9ab10865187bce6dc77d709747a6d1633c`](https://github.com/goodmai/basalt/tree/613d2a9ab10865187bce6dc77d709747a6d1633c)  
**Оценка объёма (6"×9"):** ~196 стр. (46,120 слов, 0 формульных изображений)  
**Толщина корешка (KDP):** белая бумага `55 lb` — **0.441 in** (11.2 мм) · кремовая `55 lb` — **0.49 in** (12.45 мм)  
**Размер полной обложки с вылетами (белая бумага):** `12.691 × 9.25 in`  
**ISBN (Paperback 6"×9"):** `978-X-XXXX-XXXX-X` *(резерв под выпуск KDP)*  
**ISBN / ASIN (Kindle EPUB3):** `B0XXXXXXXX` *(резерв под выпуск KDP)*  
**Copyright:** © 2026–2027 Алексей Боклаг (Aleksei Boklag). Текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); листинги кода `basalt` — MIT.

---

## Оглавление Тома II

| Раздел | Файл главы | Слов | Строк | Формул |
|---|---|---:|---:|---:|
| Часть III. Интерпретируемость: взаимодействия признаков и аддитивные модели (2006–2027) | [`01-part3-interpretability-additive.md`](01-part3-interpretability-additive.md) | 9,802 | 473 | 0 |
| Часть IV. Модульная MoE-архитектура, слияние, пересадка и жизненный цикл экспертов (2024–2027) | [`02-part4-moe-merging-lifecycle.md`](02-part4-moe-merging-lifecycle.md) | 17,076 | 1,009 | 0 |
| Часть V. Хирургия пространства весов, аблитерация, разучивание и 4-битное воскрешение (2024–2027) | [`03-part5-weight-surgery-abliteration.md`](03-part5-weight-surgery-abliteration.md) | 17,021 | 1,001 | 0 |
| Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и MoE | [`04-appendix-vol2-modules-and-listings.md`](04-appendix-vol2-modules-and-listings.md) | 2,221 | 142 | 0 |

## Технические параметры печати Amazon KDP (`6" × 9"`)

- **Обрезной формат (Trim):** `6.0 × 9.0 in` (152.4 × 228.6 мм), вылеты под обрез (bleed): `0.125 in`.
- **Поля разворота:** внутреннее (gutter) `0.625 in`, внешнее `0.5 in`, верх/низ `0.75 in`.
- **Ключевые Swift-модули тома:** `BasaltAdditive`, `BasaltAdditiveMLX`, `BasaltDKECore`, `BasaltWSC`, `BasaltInference`, `BasaltServer`.
- **Экспорт тома в KDP EPUB3 / Print PDF:** `python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai` (см. [`scripts/build_book_ru.py`](https://github.com/goodmai/basalt/blob/613d2a9ab10865187bce6dc77d709747a6d1633c/scripts/build_book_ru.py#L1-L75)).

> **Серия «Эволюция ИИ»** · [← Том I](../vol1/README.md) · [Хаб серии](../README.md) · [Том III →](../vol3/README.md)
