> **Серия «Эволюция ИИ»** · [← Хаб серии](../README.md) · [Хаб серии](../README.md) · [Том II →](../vol2/README.md)

# Эволюция ИИ. Том I: Архитектуры и дообучение нейронных сетей (1958–2027)

*От перцептрона Марк I и Gated DeltaNet до LoRA, DoRA, GRPO, RLVR и квантизации на Apple Silicon*

**Автор:** Алексей Боклаг (Aleksei Boklag)  
**Том:** I из 3 · **Формат печати:** Amazon KDP `6" × 9"` (152.4 × 228.6 мм) + EPUB3  
**Зафиксированный коммит кода:** [`35d7015545b5e6f3368c434543b4010fb5dfa478`](https://github.com/goodmai/basalt/tree/35d7015545b5e6f3368c434543b4010fb5dfa478)  
**Оценка объёма (6"×9"):** ~304 стр. (63,687 слов, 502 формульных изображений)  
**Толщина корешка (KDP):** белая бумага `55 lb` — **0.685 in** (17.4 мм) · кремовая `55 lb` — **0.76 in** (19.3 мм)  
**Размер полной обложки с вылетами (белая бумага):** `12.935 × 9.25 in`  
**ISBN (Paperback 6"×9"):** `978-X-XXXX-XXXX-X` *(резерв под выпуск KDP)*  
**ISBN / ASIN (Kindle EPUB3):** `B0XXXXXXXX` *(резерв под выпуск KDP)*  
**Copyright:** © 2026–2027 Алексей Боклаг (Aleksei Boklag). Текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); листинги кода `basalt` — MIT.

---

## Оглавление Тома I

| Раздел | Файл главы | Слов | Строк | Формул |
|---|---|---:|---:|---:|
| Предисловие к серии и сквозная архитектура 14 модулей `basalt` | [`00-series-preface.md`](00-series-preface.md) | 921 | 85 | 0 |
| Часть I. Архитектуры, механизмы и алгоритмы обучения (1958–2027) | [`01-part1-architectures-1958-2027.md`](01-part1-architectures-1958-2027.md) | 45,577 | 2,710 | 502 |
| Часть II. Методы дообучения и выравнивания нейросетей (2018–2027) | [`02-part2-finetuning-2018-2027.md`](02-part2-finetuning-2018-2027.md) | 15,956 | 1,209 | 0 |
| Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры | [`03-appendix-vol1-modules-and-listings.md`](03-appendix-vol1-modules-and-listings.md) | 1,233 | 71 | 0 |

## Технические параметры печати Amazon KDP (`6" × 9"`)

- **Обрезной формат (Trim):** `6.0 × 9.0 in` (152.4 × 228.6 мм), вылеты под обрез (bleed): `0.125 in`.
- **Поля разворота:** внутреннее (gutter) `0.75 in`, внешнее `0.5 in`, верх/низ `0.75 in`.
- **Ключевые Swift-модули тома:** `BasaltCore`, `BasaltInference`, `BasaltSpeech`, `BasaltHarness`, `BasaltCLI`, `BasaltApp`.
- **Экспорт тома в KDP EPUB3 / Print PDF:** `python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai` (см. [`scripts/build_book_ru.py`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/scripts/build_book_ru.py#L1-L75)).

> **Серия «Эволюция ИИ»** · [← Хаб серии](../README.md) · [Хаб серии](../README.md) · [Том II →](../vol2/README.md)
