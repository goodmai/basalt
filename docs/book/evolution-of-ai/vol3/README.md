> **Серия «Эволюция ИИ»** · [← Том II](../vol2/README.md) · [Хаб серии](../README.md) · [Сводный указатель серии](03-master-module-and-listing-index.md)

# Эволюция ИИ. Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027

*Субкубический prefill, разреженное внимание, Metal 3.2/4 Roofline, pread64 MoE, DFlash2/Affine KV, DJ-1..22 и TS-LAJEPA-MoE*

**Автор:** Алексей Боклаг (Aleksei Boklag)  
**Том:** III из 3 · **Формат печати:** Amazon KDP `6" × 9"` (152.4 × 228.6 мм) + EPUB3  
**Зафиксированный коммит кода:** [`35d7015545b5e6f3368c434543b4010fb5dfa478`](https://github.com/goodmai/basalt/tree/35d7015545b5e6f3368c434543b4010fb5dfa478)  
**Оценка объёма (6"×9"):** ~88 стр. (18,634 слов, 0 формульных изображений)  
**Толщина корешка (KDP):** белая бумага `55 lb` — **0.198 in** (5.03 мм) · кремовая `55 lb` — **0.22 in** (5.59 мм)  
**Размер полной обложки с вылетами (белая бумага):** `12.448 × 9.25 in`  
**ISBN (Paperback 6"×9"):** `978-X-XXXX-XXXX-X` *(резерв под выпуск KDP)*  
**ISBN / ASIN (Kindle EPUB3):** `B0XXXXXXXX` *(резерв под выпуск KDP)*  
**Copyright:** © 2026–2027 Алексей Боклаг (Aleksei Boklag). Текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); листинги кода `basalt` — MIT.

---

## Оглавление Тома III

| Раздел | Файл главы | Слов | Строк | Формул |
|---|---|---:|---:|---:|
| Часть VI. Декабрьский фронтир 2026–2027: субкубический prefill, разреженное внимание, KV-защита и MoE | [`01-part6-frontier-2026-2027.md`](01-part6-frontier-2026-2027.md) | 12,016 | 346 | 0 |
| Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..22`, `TS-LAJEPA-MoE` | [`02-basalt-engineering-deep-dive.md`](02-basalt-engineering-deep-dive.md) | 1,856 | 358 | 0 |
| Полный сводный указатель всех 26 таргетов `Package.swift`, листингов кода и тестов | [`03-master-module-and-listing-index.md`](03-master-module-and-listing-index.md) | 4,762 | 202 | 0 |

## Технические параметры печати Amazon KDP (`6" × 9"`)

- **Обрезной формат (Trim):** `6.0 × 9.0 in` (152.4 × 228.6 мм), вылеты под обрез (bleed): `0.125 in`.
- **Поля разворота:** внутреннее (gutter) `0.5 in`, внешнее `0.5 in`, верх/низ `0.75 in`.
- **Ключевые Swift-модули тома:** `BasaltInference`, `BasaltCore`, `BasaltServer`, `BasaltEnvs`, `BasaltSolver`, `BasaltSolverMLX`, `BasaltAppCore`, `BasaltApp`.
- **Экспорт тома в KDP EPUB3 / Print PDF:** `python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai` (см. [`scripts/build_book_ru.py`](https://github.com/goodmai/basalt/blob/35d7015545b5e6f3368c434543b4010fb5dfa478/scripts/build_book_ru.py#L1-L75)).

> **Серия «Эволюция ИИ»** · [← Том II](../vol2/README.md) · [Хаб серии](../README.md) · [Сводный указатель серии](03-master-module-and-listing-index.md)
