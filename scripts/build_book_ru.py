#!/usr/bin/env python3
"""Deterministic 3-volume Amazon KDP book compiler, i18n builder, and strict link verifier for «Эволюция ИИ»."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MONOGRAPH_DIR = REPO_ROOT / "docs" / "monograph"
BOOK_DIR = REPO_ROOT / "docs" / "book" / "evolution-of-ai"
PACKAGE_SWIFT = REPO_ROOT / "Package.swift"
GITHUB_REPO_URL = "https://github.com/goodmai/basalt"
DEFAULT_PIN_COMMIT_REF = "origin/main"

SUPPORTED_LANGS: Tuple[str, ...] = (
    "ru", "en", "de", "es", "pt", "fr", "ja", "ko", "zh", "id", "ar", "sw"
)

LANG_META: Dict[str, Dict[str, str]] = {
    "ru": {
        "series_title": "Эволюция ИИ",
        "author": "Алексей Боклаг (Aleksei Boklag)",
        "kdp_channel": "Leanpub / ЛитРес / Direct PDF & EPUB3",
        "dir": "ltr",
        "vol1_title": "Эволюция ИИ. Том I: Архитектуры и дообучение нейронных сетей (1958–2027)",
        "vol2_title": "Эволюция ИИ. Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов",
        "vol3_title": "Эволюция ИИ. Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027",
    },
    "en": {
        "series_title": "Evolution of AI",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (US / UK / EU / Global Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "Evolution of AI, Volume I: Neural Architectures & Fine-Tuning (1958–2027)",
        "vol2_title": "Evolution of AI, Volume II: Glass-Box Interpretability, Modular MoE & Weight Surgery",
        "vol3_title": "Evolution of AI, Volume III: Apple Silicon Inference Systems, Metal Kernels & 2026–2027 Frontier",
    },
    "de": {
        "series_title": "Evolution der KI",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (DE / AT / CH Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "Evolution der KI, Band I: Neuronale Architekturen und Fine-Tuning (1958–2027)",
        "vol2_title": "Evolution der KI, Band II: Glass-Box-Interpretierbarkeit, Modulare MoE und Gewichtschirurgie",
        "vol3_title": "Evolution der KI, Band III: Apple-Silicon-Inferenzsysteme, Metal-Kernel und Grenze 2026–2027",
    },
    "es": {
        "series_title": "Evolución de la IA",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (ES / MX / US-ES Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "Evolución de la IA, Volumen I: Arquitecturas Neuronales y Ajuste Fino (1958–2027)",
        "vol2_title": "Evolución de la IA, Volumen II: Interpretabilidad Glass-Box, MoE Modular y Cirugía de Pesos",
        "vol3_title": "Evolución de la IA, Volumen III: Sistemas de Inferencia en Apple Silicon, Kernels Metal y Frontera 2026–2027",
    },
    "pt": {
        "series_title": "Evolução da IA",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (BR / PT Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "Evolução da IA, Volume I: Arquiteturas Neurais e Ajuste Fino (1958–2027)",
        "vol2_title": "Evolução da IA, Volume II: Interpretabilidade Glass-Box, MoE Modular e Cirurgia de Pesos",
        "vol3_title": "Evolução da IA, Volume III: Sistemas de Inferência em Apple Silicon, Kernels Metal e Fronteira 2026–2027",
    },
    "fr": {
        "series_title": "Évolution de l'IA",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (FR / CA / BE / CH Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "Évolution de l'IA, Tome I : Architectures Neuronales et Fine-Tuning (1958–2027)",
        "vol2_title": "Évolution de l'IA, Tome II : Interprétabilité Glass-Box, MoE Modulaire et Chirurgie des Poids",
        "vol3_title": "Évolution de l'IA, Tome III : Systèmes d'Inférence Apple Silicon, Noyaux Metal et Frontière 2026–2027",
    },
    "ja": {
        "series_title": "AIの進化",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP (JP Paperback 6×9 & Kindle EPUB3)",
        "dir": "ltr",
        "vol1_title": "AIの進化 第1巻：ニューラルアーキテクチャとファインチューニング（1958–2027）",
        "vol2_title": "AIの進化 第2巻：グラスボックス解釈性・モジュラーMoE・重み外科手術",
        "vol3_title": "AIの進化 第3巻：Apple Silicon推論システム・Metalカーネル・2026–2027フロンティア",
    },
    "ko": {
        "series_title": "AI의 진화",
        "author": "Aleksei Boklag",
        "kdp_channel": "Leanpub / Ridibooks / EPUB3 & Print PDF",
        "dir": "ltr",
        "vol1_title": "AI의 진화 제1권: 신경망 아키텍처와 파인튜닝 (1958–2027)",
        "vol2_title": "AI의 진화 제2권: 글래스박스 해석성, 모듈형 MoE 및 가중치 수술",
        "vol3_title": "AI의 진화 제3권: Apple Silicon 추론 시스템, Metal 커널과 2026–2027 프론티어",
    },
    "zh": {
        "series_title": "人工智能的演进",
        "author": "Aleksei Boklag",
        "kdp_channel": "Leanpub / Direct EPUB3 & 6×9 Print PDF",
        "dir": "ltr",
        "vol1_title": "人工智能的演进 第一卷：神经网络架构与微调方法（1958–2027）",
        "vol2_title": "人工智能的演进 第二卷：白盒可解释性、模块化MoE与权重手术",
        "vol3_title": "人工智能的演进 第三卷：Apple Silicon推理系统、Metal内核与2026–2027前沿",
    },
    "id": {
        "series_title": "Evolusi AI",
        "author": "Aleksei Boklag",
        "kdp_channel": "Google Play Books / Leanpub / EPUB3 & Print PDF",
        "dir": "ltr",
        "vol1_title": "Evolusi AI, Jilid I: Arsitektur Jaringan Saraf & Fine-Tuning (1958–2027)",
        "vol2_title": "Evolusi AI, Jilid II: Interpretabilitas Glass-Box, MoE Modular & Bedah Bobot",
        "vol3_title": "Evolusi AI, Jilid III: Sistem Inferensi Apple Silicon, Kernel Metal & Frontier 2026–2027",
    },
    "ar": {
        "series_title": "تطور الذكاء الاصطناعي",
        "author": "Aleksei Boklag",
        "kdp_channel": "Amazon KDP Kindle (AR EPUB3) / Leanpub",
        "dir": "rtl",
        "vol1_title": "تطور الذكاء الاصطناعي — المجلد الأول: معماريات الشبكات العصبية والضبط الدقيق (1958–2027)",
        "vol2_title": "تطور الذكاء الاصطناعي — المجلد الثاني: قابلية التفسير الصندوق الزجاجي وخبراء MoE وجراحة الأوزان",
        "vol3_title": "تطور الذكاء الاصطناعي — المجلد الثالث: أنظمة الاستدلال على Apple Silicon ونوى Metal وآفاق 2026–2027",
    },
    "sw": {
        "series_title": "Mageuzi ya Akili Bandia (AI)",
        "author": "Aleksei Boklag",
        "kdp_channel": "Leanpub / Open Access EPUB3 & 6×9 Print PDF",
        "dir": "ltr",
        "vol1_title": "Mageuzi ya AI, Juzuu I: Miundo ya Mitandao ya Neva na Uboreshaji (1958–2027)",
        "vol2_title": "Mageuzi ya AI, Juzuu II: Ufafanuzi wa Glass-Box, MoE na Upasuaji wa Uzito",
        "vol3_title": "Mageuzi ya AI, Juzuu III: Mifumo ya Apple Silicon, Metal na Mipaka ya 2026–2027",
    },
}

BOOK_TITLE = LANG_META["ru"]["series_title"]
BOOK_AUTHOR = LANG_META["ru"]["author"]


@dataclass(frozen=True)
class CodeLink:
    module: str
    path: str
    start_line: int
    end_line: int
    role_ru: str
    algorithm_ru: str


@dataclass(frozen=True)
class CodeExcerpt:
    title_ru: str
    path: str
    start_line: int
    end_line: int
    language: str
    note_ru: str


@dataclass(frozen=True)
class PartSpec:
    number: int
    roman: str
    volume: int
    chapter_rel: str
    source_stem: str
    short_title_ru: str
    full_title_ru: str
    years: str
    summary_ru: str
    primary_modules: Tuple[str, ...]
    code_links: Tuple[CodeLink, ...]
    test_links: Tuple[CodeLink, ...]
    excerpts: Tuple[CodeExcerpt, ...]
    cli_rest_mcp_ru: Tuple[str, ...]


@dataclass(frozen=True)
class VolumeSpec:
    number: int
    roman: str
    slug: str
    title_ru: str
    subtitle_ru: str
    scope_ru: str
    part_numbers: Tuple[int, ...]
    ordered_chapters: Tuple[str, ...]
    key_modules: Tuple[str, ...]
    target_kdp_pages: str


VOLUMES: Tuple[VolumeSpec, ...] = (
    VolumeSpec(
        number=1,
        roman="I",
        slug="vol1",
        title_ru="Эволюция ИИ. Том I: Архитектуры и дообучение нейронных сетей (1958–2027)",
        subtitle_ru="От перцептрона Марк I и Gated DeltaNet до LoRA, DoRA, GRPO, RLVR и квантизации на Apple Silicon",
        scope_ru="Предисловие к серии · Часть I (`evo`) · Часть II (`finetune`) · Приложение Тома I",
        part_numbers=(1, 2),
        ordered_chapters=(
            "vol1/00-series-preface.md",
            "vol1/01-part1-architectures-1958-2027.md",
            "vol1/02-part2-finetuning-2018-2027.md",
            "vol1/03-appendix-vol1-modules-and-listings.md",
        ),
        key_modules=("BasaltCore", "BasaltInference", "BasaltSpeech", "BasaltHarness", "BasaltCLI", "BasaltApp"),
        target_kdp_pages="~330–370 стр. (KDP 6\"×9\")",
    ),
    VolumeSpec(
        number=2,
        roman="II",
        slug="vol2",
        title_ru="Эволюция ИИ. Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов",
        subtitle_ru="Аддитивные модели, взаимодействия Шепли, жизненный цикл MoE, аблитерация, разучивание и 4-битное воскрешение",
        scope_ru="Часть III (`additive`) · Часть IV (`moe-experts`) · Часть V (`weight-surgery`) · Приложение Тома II",
        part_numbers=(3, 4, 5),
        ordered_chapters=(
            "vol2/01-part3-interpretability-additive.md",
            "vol2/02-part4-moe-merging-lifecycle.md",
            "vol2/03-part5-weight-surgery-abliteration.md",
            "vol2/04-appendix-vol2-modules-and-listings.md",
        ),
        key_modules=("BasaltAdditive", "BasaltAdditiveMLX", "BasaltDKECore", "BasaltWSC", "BasaltInference", "BasaltServer"),
        target_kdp_pages="~300–340 стр. (KDP 6\"×9\")",
    ),
    VolumeSpec(
        number=3,
        roman="III",
        slug="vol3",
        title_ru="Эволюция ИИ. Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027",
        subtitle_ru="Субкубический prefill, разреженное внимание, Metal 3.2/4 Roofline, pread64 MoE, DFlash2/Affine KV, DJ-1..22 и TS-LAJEPA-MoE",
        scope_ru="Часть VI (`frontier-dec2026`) · Инженерный разбор 14 Swift 6.4 модулей `basalt` · Сводный указатель серии",
        part_numbers=(6,),
        ordered_chapters=(
            "vol3/01-part6-frontier-2026-2027.md",
            "vol3/02-basalt-engineering-deep-dive.md",
            "vol3/03-master-module-and-listing-index.md",
        ),
        key_modules=("BasaltInference", "BasaltCore", "BasaltServer", "BasaltEnvs", "BasaltSolver", "BasaltSolverMLX", "BasaltAppCore", "BasaltApp"),
        target_kdp_pages="~280–320 стр. (KDP 6\"×9\")",
    ),
)


PARTS: Tuple[PartSpec, ...] = (
    PartSpec(
        number=1,
        roman="I",
        volume=1,
        chapter_rel="vol1/01-part1-architectures-1958-2027.md",
        source_stem="evo",
        short_title_ru="Архитектуры, механизмы и алгоритмы обучения (1958–2027)",
        full_title_ru="Часть I. Эволюция архитектур нейронных сетей, математических механизмов и алгоритмов обучения (1958–2027)",
        years="1958–2027",
        summary_ru=(
            "Хронологическая монография от перцептрона Марк I (1958) до гибридных SSM/Gated DeltaNet, "
            "иерархического PHOTON, полнодуплексной речи, рекуррентно-глубинных диффузий, адаптивного "
            "рантайма BSL-101..402 и игровых решателей NNUE/AlphaZero (2026–2027)."
        ),
        primary_modules=(
            "BasaltCore",
            "BasaltInference",
            "BasaltSpeech",
            "BasaltEnvs",
            "BasaltSolver",
            "BasaltSolverMLX",
        ),
        code_links=(
            CodeLink("BasaltCore", "Sources/BasaltCore/Topology/TensorTopologyScanner.swift", 1, 90,
                     "Сканер топологии весов BSL-101 и автодетект архитектур",
                     "Интроспекция графа тензоров и классификация 219+ model_type"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Topology/ArchitectureIntrospector.swift", 1, 95,
                     "Интроспектор архитектурных примитивов (BSL-401)",
                     "Диагностика нестандартных IR-узлов и планирование графа"),
            CodeLink("BasaltCore", "Sources/BasaltCore/UMA/UMACapacityPlanner.swift", 1, 95,
                     "Планировщик единой памяти Apple Silicon UMA (BSL-103)",
                     "Бюджетирование весов, KV-кэша и активаций без свопинга"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift", 6, 77,
                     "Быстрый путь рекуррентного внимания Gated DeltaNet (Qwen3.5/4)",
                     "Экспоненциальное затухание состояния и дельта-правило"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift", 8, 80,
                     "Иерархическая контекстно-сжимающая архитектура PHOTON",
                     "Многоуровневый encoder/decoder с освобождением нижних кэшей"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Attention/GatedMLAAttention.swift", 1, 90,
                     "Multi-Head Latent Attention (MLA) с вентилированием выхода",
                     "Низкоранговое сжатие KV-проекций и поглощённый RoPE"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Image/ImageDiTModules.swift", 1, 95,
                     "Модули диффузионных трансформеров (DiT / Flow Matching)",
                     "AdaLN-Zero, мультимодальное внимание и генерация изображений"),
            CodeLink("BasaltInference", "Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift", 1, 95,
                     "Блочно-диффузионный раннер языковых моделей (Fast-dLLM)",
                     "Параллельное размаскирование блоков токенов"),
            CodeLink("BasaltSpeech", "Sources/BasaltSpeech/MoshiPersonaDuplexCore.swift", 1, 95,
                     "Полнодуплексный речевой конвейер (Moshi / PersonaPlex)",
                     "Параллельные аудиопотоки кодека Mimi и нулевая задержка отклика"),
            CodeLink("BasaltSpeech", "Sources/BasaltSpeech/FlowMatchingTTSCore.swift", 1, 90,
                     "Синтез речи на основе Conditional Flow Matching",
                     "ОДУ-траектории мел-спектрограмм и потоковое чанкование"),
            CodeLink("BasaltEnvs", "Sources/BasaltEnvs/Chess+Moves.swift", 1, 95,
                     "Битборд-генератор ходов шахмат и Chess960",
                     "Детерминированная среда планирования и самообучения"),
            CodeLink("BasaltEnvs", "Sources/BasaltEnvs/BackgammonNardeEnv.swift", 1, 95,
                     "Стохастическая среда длинных нард (Backgammon/Narde)",
                     "Деревья ожидания (Expectiminimax) и маска допустимых ходов"),
            CodeLink("BasaltSolver", "Sources/BasaltSolver/ChessFullThreatsEvaluator.swift", 1, 95,
                     "Оценщик NNUE FullThreats для глубокого поиска",
                     "Инкрементально обновляемые аккумуляторы угроз и позиций"),
            CodeLink("BasaltSolverMLX", "Sources/BasaltSolverMLX/SolverArchitecture.swift", 1, 95,
                     "Нейросетевая архитектура решателя TS Solver v3 на MLX",
                     "Политика + ценность + фазовые вспомогательные головы"),
        ),
        test_links=(
            CodeLink("BasaltTests", "Tests/BasaltTests/PHOTONModelTests.swift", 1, 90,
                     "Паритет и тесты кэширования уровней PHOTON",
                     "Проверка иерархического recGen и отпечатка памяти"),
            CodeLink("BasaltTests", "Tests/BasaltTests/Qwen4/Qwen4FusedKernelsTests.swift", 1, 90,
                     "Тесты паритета fused Metal-ядер Qwen4 (#228)",
                     "Сверка логитов и тензоров со штатным графом MLX"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 1.1. Вентили затухания и скорости записи Gated DeltaNet (`GatedDeltaFastPath.swift`)",
                "Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift", 6, 26, "swift",
                "Чистая реализация параметризации коэффициента забывания "
                "gamma = exp(-exp(a_log) * softplus(a + dt_bias)) и шага дельта-коррекции "
                "beta = sigmoid(b) для линейно-временных гибридов поколения 2025–2027.",
            ),
            CodeExcerpt(
                "Листинг 1.2. Иерархическая архитектура PHOTON и освобождение нижних KV-кэшей (`PHOTONModel.swift`)",
                "Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift", 8, 65, "swift",
                "Демонстрирует многоуровневое иерархическое сжатие контекста в `BasaltInference`: "
                "после агрегации верхнего уровня нижние энкодерные KV-кэши детерминированно освобождаются "
                "методом `releaseLowerEncoderCaches`, сокращая пиковое потребление единой памяти UMA.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`basalt explain`, `basalt lock`, `basalt conformance run` — интроспекция и воспроизводимый план запуска (`BSL-101..402`).",
            "`basalt solver` и `BasaltArena` — нейросимволические решатели (NNUE FullThreats, TS Solver v3, шахматы, шашки, нарды).",
            "`/v1/chat/completions`, `/v1/audio/*`, `/v1/images/generations` — единый OpenAI-совместимый слой инференса поверх `BasaltInference` и `BasaltSpeech`.",
        ),
    ),
    PartSpec(
        number=2,
        roman="II",
        volume=1,
        chapter_rel="vol1/02-part2-finetuning-2018-2027.md",
        source_stem="finetune",
        short_title_ru="Методы дообучения и выравнивания нейросетей (2018–2027)",
        full_title_ru="Часть II. Хронологическая эволюция методов дообучения и выравнивания больших нейросетей (2018–2027)",
        years="2018–2027",
        summary_ru=(
            "Таксономия, математические механизмы и бенчмарки пост-обучения: от ULMFiT и адаптеров "
            "до LoRA, QLoRA, DoRA, AdaLoRA, PiSSA, GaLore, DPO, GRPO, DAPO, ORPO, SimPO, ADPO, "
            "RLVR, GEPA, нативного FP4 (NVFP4/MXFP4), DiLoCo/ZeRO-2 и Pareto-квантизации Apple Silicon."
        ),
        primary_modules=(
            "BasaltCore",
            "BasaltInference",
            "BasaltHarness",
            "BasaltCLI",
            "BasaltAppCore",
            "BasaltApp",
        ),
        code_links=(
            CodeLink("BasaltCore", "Sources/BasaltCore/DPOGRPOConfig.swift", 1, 95,
                     "Конфигурация выравнивания DPO / GRPO / DAPO / ORPO / SimPO",
                     "Гиперпараметры KL-штрафа, асимметричного клиппинга и групп роллаутов"),
            CodeLink("BasaltCore", "Sources/BasaltCore/RLVRAdvantage.swift", 1, 90,
                     "Оценщики преимущества RLVR: GRPO, RLOO и многоканальный GDPO",
                     "Нормализация верифицируемых наград без критика"),
            CodeLink("BasaltCore", "Sources/BasaltCore/RLVRVerifiers.swift", 1, 95,
                     "Детерминированные верификаторы ответов для RLVR",
                     "Автоматическая проверка математических и кодовых траекторий"),
            CodeLink("BasaltCore", "Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift", 1, 95,
                     "Политики рангового бюджета AdaLoRA и расписания шага для квантованных слоёв",
                     "SVD-перераспределение рангов и стабилизация QAT/QLoRA"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Quantization/QuantizationParetoCore.swift", 1, 95,
                     "Фронт Парето квантизации на Apple Silicon (#1214)",
                     "Оптимальный выбор битности и форматов (NVFP4/MXFP4/NF4/MACaQ)"),
            CodeLink("BasaltCore", "Sources/BasaltCore/PEFTKVCoDesign.swift", 1, 95,
                     "Совместное проектирование PEFT-адаптеров и сжатия KV-кэша (PatchKV)",
                     "Адаптивная компенсация потерь квантования ключей и значений"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ADPOTrainer.swift", 1, 95,
                     "Трейнер Anchored Direct Preference Optimization (ADPO)",
                     "Якорная стабилизация предпочтений в MLX-графе"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift", 7, 65,
                     "Квантизационно-согласованная инициализация адаптеров (NF4/MXFP4/NVFP4)",
                     "Учёт ошибки деквантования в стартовых матрицах LoRA/PiSSA"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Adapters/SpectralLoRALinear+Quantized.swift", 1, 90,
                     "Спектральные низкоранговые слои поверх квантованных весов",
                     "PiSSA/DoRA-разложение на Apple Silicon без полной деквантизации"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Distributed/DiLoCoTrainer.swift", 1, 95,
                     "Распределённое обучение со слабой синхронизацией (DiLoCo)",
                     "Локальный AdamW + редкий внешний Nesterov-обмен псевдоградиентами"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift", 1, 95,
                     "Шардирование градиентов и состояний оптимизатора (ZeRO-2)",
                     "Снижение пиковой памяти UMA при кластерном PEFT"),
            CodeLink("BasaltHarness", "Sources/BasaltHarness/GEPAOptimizer.swift", 1, 95,
                     "Рефлексивная эволюция промптов и харнесов (GEPA / BetterTogether)",
                     "Парето-пул кандидатов и текстовые градиенты обратной связи"),
            CodeLink("BasaltCLI", "Sources/BasaltCLI/ModelsTrainCommand.swift", 1, 95,
                     "CLI-команда `basalt models train` (LoRA/DoRA/DPO/GRPO/ADPO)",
                     "Единая точка запуска дообучения и выравнивания"),
            CodeLink("BasaltCLI", "Sources/BasaltCLI/ModelsConvertCommand.swift", 1, 95,
                     "Универсальный any-to-any конвертер весов `basalt models convert`",
                     "Конвертация, переквантование и упаковка адаптеров (#546)"),
            CodeLink("BasaltAppCore", "Sources/BasaltAppCore/Library/ModelConvertReducer.swift", 1, 95,
                     "Детерминированный редьюсер состояния конвертации и квантизации",
                     "Чистое ядро состояния UI без побочных эффектов"),
            CodeLink("BasaltApp", "Sources/BasaltApp/Library/ConvertModelSheet.swift", 1, 95,
                     "Нативный SwiftUI-интерфейс универсального конвертера (`BasaltMac`)",
                     "Графический выбор рецептов квантизации, MACaQ и QAT-аудита"),
        ),
        test_links=(
            CodeLink("BasaltTests", "Tests/BasaltTests/OfflineDPOAndGRPOTests.swift", 1, 90,
                     "Тесты расчёта потерь DPO, ORPO, SimPO и преимуществ GRPO/RLOO/GDPO",
                     "Детерминированная проверка градиентов и масок длины"),
            CodeLink("BasaltTests", "Tests/BasaltTests/DoRAAndAdaLoRATests.swift", 1, 90,
                     "Тесты декомпозиции магнитуды/направления DoRA и бюджетирования AdaLoRA",
                     "Верификация спектральной ортогональности и динамического прунинга рангов"),
            CodeLink("BasaltTests", "Tests/BasaltTests/ADPOAndEMAQLoRATests.swift", 1, 90,
                     "Тесты ADPO-якорей и EMA-стабилизации QLoRA",
                     "Проверка сходимости и численной устойчивости в FP16/BF16"),
            CodeLink("BasaltTests", "Tests/BasaltTests/Quantization/PVMACaQStreamedPipelineTests.swift", 1, 90,
                     "Тесты потокового конвейера PV-MACaQ квантизации и восстановления",
                     "Проверка послойной оптимизации уровней без переполнения UMA"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 2.1. Нормализация преимуществ RLOO и многоканального GDPO (`RLVRAdvantage.swift`)",
                "Sources/BasaltCore/RLVRAdvantage.swift", 33, 66, "swift",
                "Чистый value-core алгоритм `RLVRAdvantageMath` из `BasaltCore`: вычисляет несмещённую "
                "leave-one-out оценку `rloo` с множителем G/(G-1) и взвешенную многоканальную "
                "нормализацию `gdpo` по верифицируемым каналам награды в двойной точности.",
            ),
            CodeExcerpt(
                "Листинг 2.2. Единая диспетчеризация 4-битных форматов для адаптеров (`QuantAlignedInitializers.swift`)",
                "Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift", 7, 45, "swift",
                "Показывает, как `BasaltInference` унифицирует групповые размеры (`groupSize = 16` для NVFP4, "
                "`32` для MXFP4, произвольный для NF4/affine) при согласованной инициализации адаптеров "
                "на замороженных 4-битных слоях Apple Silicon.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`basalt models train` / `POST /v1/models/train` — запуск LoRA, DoRA, AdaLoRA, PiSSA, DPO, GRPO, DAPO, ADPO.",
            "`basalt models convert` / `POST /v1/models/convert` / `ConvertModelSheet` — единый any-to-any конвейер квантизации и слияния адаптеров.",
            "`basalt harness` / `GEPAOptimizer` — ко-эволюция системных промптов и весов (`BetterTogether`).",
        ),
    ),
    PartSpec(
        number=3,
        roman="III",
        volume=2,
        chapter_rel="vol2/01-part3-interpretability-additive.md",
        source_stem="additive",
        short_title_ru="Интерпретируемость: взаимодействия признаков и аддитивные модели (2006–2027)",
        full_title_ru="Часть III. Интерпретируемость машинного обучения через взаимодействия признаков и аддитивные модели (2006–2027)",
        years="2006–2027",
        summary_ru=(
            "От RuleFit, SHAP и EBM/GA2M до высших порядков взаимодействий (Faith-SHAP, k-SII, PolySHAP, "
            "OddSHAP, ProxySHAP, TN-SHAP), нейронных аддитивных семейств (NAM, NODE-GA2M, NBM, HONAM, "
            "ORSF, ANOVA-TPNN, CALM, GAMformer), обобщённой fANOVA (Amari-ANOVA, DIP), каузального "
            "do-Shapley и генеративного выравнивания (SARM, SHAP-RM, Auto-Rubric, Model X-Ray Glass-Box)."
        ),
        primary_modules=(
            "BasaltAdditive",
            "BasaltAdditiveMLX",
            "BasaltCore",
            "BasaltInference",
            "BasaltServer",
            "BasaltCLI",
        ),
        code_links=(
            CodeLink("BasaltAdditive", "Sources/BasaltAdditive/AdditiveDispatcher.swift", 1, 95,
                     "Диспетчер классических и непараметрических аддитивных моделей",
                     "Spline/COSSO/SpAM/HDAM/EBM/GA2M/OAK/GP/SKIM-FA/LSS"),
            CodeLink("BasaltAdditive", "Sources/BasaltAdditive/BoostedEBMCore.swift", 17, 80,
                     "Циклический бустинг EBM и быстрый поиск парных взаимодействий FAST (GA2M)",
                     "Бинирование признаков, 1D/2D таблицы формы и префиксные сетки"),
            CodeLink("BasaltAdditive", "Sources/BasaltAdditive/SplineGAMCore.swift", 1, 95,
                     "Регуляризованные сплайновые GAM и функциональное разреживание",
                     "Кубические B-сплайны, COSSO и разреженная аддитивная регрессия SpAM"),
            CodeLink("BasaltAdditive", "Sources/BasaltAdditive/DistributionalGAMCore.swift", 1, 95,
                     "Дистрибутивные аддитивные модели GAMLSS / LSS и квантильные GAM",
                     "Одновременная оценка положения, масштаба и формы распределения"),
            CodeLink("BasaltAdditiveMLX", "Sources/BasaltAdditiveMLX/AdditiveMLXDispatcher.swift", 1, 95,
                     "Единый MLX-диспетчер 16 нейронных аддитивных архитектур (#1204)",
                     "NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, SIAN, ORSF, ANOVA-TPNN, CALM, GAMformer"),
            CodeLink("BasaltAdditiveMLX", "Sources/BasaltAdditiveMLX/NeuralGAMModules.swift", 1, 90,
                     "Базовые нейросетевые модули стандартизации и обучения Neural GAM на MLX",
                     "Попризнаковые башни и разделяемые базисные сети NBM"),
            CodeLink("BasaltAdditiveMLX", "Sources/BasaltAdditiveMLX/HigherOrderGAMMLX.swift", 1, 95,
                     "Нейронные аддитивные модели высших порядков (HONAM / SIAN / NIT)",
                     "Автоматический отбор взаимодействий и тензорная регуляризация"),
            CodeLink("BasaltAdditiveMLX", "Sources/BasaltAdditiveMLX/GAMformerInContext.swift", 7, 65,
                     "In-Context аддитивный трансформер (GAMformer) на MLX",
                     "Двойное внимание по признакам и примерам с извлечением кривых формы"),
            CodeLink("BasaltAdditiveMLX", "Sources/BasaltAdditiveMLX/PurifiedAndRegionalGAM.swift", 1, 95,
                     "Функциональная очистка (Purification / ANOVA-TPNN) и региональные GAM (RAM/CALM)",
                     "Ортогонализация главных эффектов и локальная кластеризация режимов"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Explainability/PolySHAPCore.swift", 1, 95,
                     "Полиномиальные взаимодействия Шепли (PolySHAP / Faith-SHAP / k-SII)",
                     "Точные и регрессионные индексы взаимодействий произвольного порядка"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Explainability/CausalDoShapley1199Core.swift", 1, 95,
                     "Каузальный do-Shapley и асимметричная атрибуция на графах",
                     "Интервенционные распределения и учёт причинной структуры"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Explainability/TensorNetworkSHAP1197Solver.swift", 1, 95,
                     "Тензорно-сетевой решатель TN-SHAP и амортизированные объяснения",
                     "Полиномиальное вычисление значений Шепли на структурированных функциях"),
            CodeLink("BasaltCore", "Sources/BasaltCore/AutoRubricCore.swift", 1, 95,
                     "Rubrics-as-Rewards / Auto-Rubric — интерпретируемые рубрики оценки",
                     "Аддитивная декомпозиция наградных сигналов выравнивания"),
            CodeLink("BasaltCore", "Sources/BasaltCore/SARMFeatureAttribution.swift", 1, 95,
                     "Sparse Autoencoder Reward Models (SARM) — атрибуция наград по концептам",
                     "Разреженное разложение латентов модели вознаграждения"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Xray/SHAPRMExplainer.swift", 1, 95,
                     "SHAP-RM — объяснение предпочтений Reward Model в живом MLX-графе",
                     "Атрибуция вклада фрагментов текста в итоговый скаляр награды"),
            CodeLink("BasaltInference", "Sources/BasaltInference/CoTFaithfulnessProbe.swift", 1, 95,
                     "Зонд верности цепочки рассуждений (TextGenSHAP / CoT Faithfulness)",
                     "Каузальная проверка влияния шагов рассуждения на финальный ответ"),
            CodeLink("BasaltServer", "Sources/BasaltServer/MCP/MCPServer+SARM.swift", 1, 50,
                     "MCP-инструменты Model X-Ray (Glass-Box) для SARM и атрибуции",
                     "Интерактивный доступ агентов к стеклянным моделям вознаграждения"),
            CodeLink("BasaltCLI", "Sources/BasaltCLI/AdditiveCommand1203.swift", 1, 95,
                     "CLI `basalt additive` (классические аддитивные модели)",
                     "Обучение, инференс и экспорт функций формы из командной строки"),
            CodeLink("BasaltCLI", "Sources/BasaltCLI/AdditiveNeuralCommand1204.swift", 1, 95,
                     "CLI `basalt additive neural` (16 нейронных GAM на Apple Silicon MLX)",
                     "Единая точка запуска NAM/EBM-аналогов и GAMformer на GPU"),
        ),
        test_links=(
            CodeLink("BasaltAdditiveTests", "Tests/BasaltAdditiveTests/BasaltAdditiveTests.swift", 1, 95,
                     "Полный набор Swift Testing для классических аддитивных моделей (#1203)",
                     "Проверка сходимости EBM, GA2M, SplineGAM, LSS и REST/CLI-контрактов"),
            CodeLink("BasaltAdditiveMLXTests", "Tests/BasaltAdditiveMLXTests/BasaltAdditiveMLXTests.swift", 1, 95,
                     "Набор Swift Testing для всех 16 MLX Neural GAM (#1204)",
                     "Верификация качества, purification-инвариантов и кривых формы на GPU"),
            CodeLink("BasaltTests", "Tests/BasaltTests/BelnapXRayTests.swift", 1, 95,
                     "Тесты логики Belnap SIXTEEN_3 и шлюзов Model X-Ray (Glass-Box)",
                     "Проверка четырёхзначной и 16-значной логики доказательств при зондировании"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 3.1. Циклический 1D-бустинг EBM и FAST-отбор парных взаимодействий (`BoostedEBMCore.swift`)",
                "Sources/BasaltAdditive/BoostedEBMCore.swift", 17, 58, "swift",
                "Идиоматичный Swift 6.4 с типизированными ошибками `throws(BasaltError)`: "
                "сначала обучаются аддитивные 1D-таблицы формы `boost1D`, затем по остаткам запускается "
                "алгоритм `detectFASTPairs` для отбора парных взаимодействий GA2M, после чего предсказание "
                "сводится к O(d + K) бинарным поискам по таблицам без чёрного ящика.",
            ),
            CodeExcerpt(
                "Листинг 3.2. Блок двойного внимания по признакам и примерам GAMformer (`GAMformerInContext.swift`)",
                "Sources/BasaltAdditiveMLX/GAMformerInContext.swift", 17, 65, "swift",
                "Реализация in-context аддитивного трансформера в `BasaltAdditiveMLX`: "
                "последовательное многоголовое внимание вдоль оси признаков (`hFeat`) и оси обучающих "
                "примеров (`hSamp`) с обучаемым нуль-инициализированным гейтом `residualGate`.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`basalt additive` и `basalt additive neural` — полное покрытие 28/28 семейств Монографии 3 (#1175).",
            "`basalt xray` (`glassbox`), `POST /v1/additive/*`, `POST /v1/xray/*` — парный интерфейс «Model X-Ray (Glass-Box)».",
            "MCP-группа `xray` / `glassbox` (`additive_neural`, `sarm_*`, `rubric_*`, `shap_*`) — живой аудит моделей для автономных агентов.",
        ),
    ),
    PartSpec(
        number=4,
        roman="IV",
        volume=2,
        chapter_rel="vol2/02-part4-moe-merging-lifecycle.md",
        source_stem="moe-experts",
        short_title_ru="Модульная MoE-архитектура, слияние, пересадка и жизненный цикл экспертов (2024–2027)",
        full_title_ru="Часть IV. Модульная MoE-архитектура, слияние, пересадка (grafting) и жизненный цикл экспертов (2024–2027)",
        years="2024–2027",
        summary_ru=(
            "Глубокий инженерный анализ разреженных смесей экспертов (MoE): выделение и прунинг экспертов, "
            "гомогенный и гетерогенный перенос/пересадка (grafting), синхронизация весов и частот активации, "
            "хирургия и калибровка маршрутизаторов, роутер-взвешенные гессианы, SSD-подкачка (`pread`/PLE) "
            "и SIMD-ядра маршрутизации Metal."
        ),
        primary_modules=(
            "BasaltCore",
            "BasaltInference",
            "BasaltCLI",
            "BasaltTests",
        ),
        code_links=(
            CodeLink("BasaltCore", "Sources/BasaltCore/MoELoadBalanceCore.swift", 1, 95,
                     "Метрики балансировки нагрузки и энтропии активаций экспертов",
                     "Оценка перекоса маршрутизации, коллапса и auxiliary-loss-free коррекции"),
            CodeLink("BasaltCore", "Sources/BasaltCore/MoESlabOffloadPolicy.swift", 1, 95,
                     "Политика двухуровневого размещения и выгрузки экспертных слэбов",
                     "LRU/LFU-кэширование горячих экспертов в UMA и подкачка с NVMe SSD"),
            CodeLink("BasaltCore", "Sources/BasaltCore/ExpertArenaPlanner.swift", 1, 95,
                     "Планировщик пула памяти (арены) экспертов под бюджет GPU",
                     "Детерминированная раскладка слотов экспертов без фрагментации"),
            CodeLink("BasaltInference", "Sources/BasaltInference/FusedMoERouterKernel.swift", 14, 99,
                     "Слитое Metal-ядро маршрутизации Top-K + Softmax на SIMD-группах",
                     "Безопасный softmax (NaN/+Inf guard), выбор Top-K и перенормировка за 1 проход GPU"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Kernels/MoEWeightedSumKernel.swift", 1, 95,
                     "Fused Metal-ядро взвешенного суммирования выходов активных экспертов",
                     "Снижение трафика памяти UMA при агрегации Top-K активаций"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ExpertPackIO.swift", 8, 80,
                     "Упаковщик `model.experts` с выравниванием 16 КБ под `pread64`",
                     "Нулевой копирующий жизненный цикл слэбов на Apple Silicon"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ExpertStreamingLoader.swift", 1, 95,
                     "Потоковый `pread`-загрузчик экспертов MoE с SSD",
                     "Выполнение сверхбольших MoE-моделей при нехватке оперативной памяти"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ExpertStreaming/TwoTierExpertSlabTier.swift", 1, 95,
                     "Двухуровневый кэш слэбов экспертов (горячий GPU-резидент + холодный SSD)",
                     "Нулевой копирующий обмен слотов и учёт локальности экспертов"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ExpertStreaming/ExpertStreamingPrefillFastPath.swift", 1, 95,
                     "Ускоренный prefill-путь для потоковых MoE с группировкой по экспертам",
                     "Пакетное считывание экспертов на весь промпт вместо по-токенного I/O"),
            CodeLink("BasaltInference", "Sources/BasaltInference/ExpertStreaming/MACaQStreamedSwitchLinear.swift", 1, 95,
                     "Потоковый `SwitchLinear` с 4-битным MACaQ-квантованием экспертов",
                     "Совмещение потоковой подкачки и нелинейного кодового квантования"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Quantization/MoERouterWeightedHessian.swift", 1, 95,
                     "Роутер-взвешенный гессиан (MoE-RW) для калибровки и сжатия экспертов",
                     "Взвешивание кривизны потерь квадратами вероятностей маршрутизатора"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Quantization/MoERWPipeline.swift", 1, 95,
                     "Конвейер роутер-взвешенной переквантизации и коррекции экспертов",
                     "Сквозная адаптация битности под неравномерную активность экспертов"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift", 1, 95,
                     "Optimal Brain Reconstruction и общий базис сжатия MoE-экспертов",
                     "Выделение разделяемого подпространства и остаточных компонент"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Adapters/MoELoRAAdapter.swift", 1, 95,
                     "Экспертно-специфичные адаптеры MoE-LoRA и калибровка маршрутизатора",
                     "Точечная донастройка выбранных экспертов без деградации остальных"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Adapters/AdapterMergeComposer.swift", 1, 95,
                     "Композитор слияния адаптеров и весов (TIES / DARE / SVD-merging)",
                     "Разрешение интерференции знаков и ортогональная композиция дельт"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift", 1, 95,
                     "Per-Layer Embeddings (PLE) и разреженные MoE-блоки Qwen4",
                     "Стриминг послойных эмбеддингов и мелкозернистых экспертов"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift", 1, 95,
                     "Zero-Bubble Pipeline и Expert Parallelism для многоузловых MoE",
                     "Перекрытие All-to-All коммуникаций и вычислений экспертов"),
        ),
        test_links=(
            CodeLink("BasaltTests", "Tests/BasaltTests/MoEPreadOffload1333Tests.swift", 1, 95,
                     "Тесты потоковой выгрузки MoE через `pread` и двухуровневых слэбов (#1333)",
                     "Проверка побитового паритета резидентного и выгруженного прогона"),
            CodeLink("BasaltTests", "Tests/BasaltTests/MoERouterWeightedHessianTests.swift", 1, 95,
                     "Тесты роутер-взвешенного гессиана и калибровки маршрутизаторов",
                     "Проверка монотонности ошибки при разной энтропии роутера"),
            CodeLink("BasaltTests", "Tests/BasaltTests/MoELoRAEndToEndTests.swift", 1, 95,
                     "Сквозные тесты обучения и инференса MoE-LoRA",
                     "Проверка обновления градиентов и слияния экспертных адаптеров"),
            CodeLink("BasaltTests", "Tests/BasaltTests/Qwen4/Qwen4MACaQExpertStreamingTests.swift", 1, 45,
                     "Тесты потокового инференса Qwen4 MoE с MACaQ-экспертами",
                     "Валидация стриминга квантованных экспертов без утечек памяти"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 4.1. Диспетчеризация GPU-ядра маршрутизации MoE (`FusedMoERouterKernel.swift`)",
                "Sources/BasaltInference/FusedMoERouterKernel.swift", 27, 58, "swift",
                "Связывает хост-код Swift 6.4 с шаблонным Metal-ядром `moeRouterTopkSoftmaxKernel`: "
                "размер экспертной таблицы до `1024` раскладывается по 32 линиям SIMD-группы (`perLane`), "
                "исключая материализацию промежуточных тензоров softmax и argSort в памяти GPU.",
            ),
            CodeExcerpt(
                "Листинг 4.2. SIMD-выбор Top-K экспертов с детерминированным тай-брейком в Metal (`FusedMoERouterKernel.swift`)",
                "Sources/BasaltInference/FusedMoERouterKernel.swift", 168, 219, "metal",
                "Фрагмент реального MSL-шейдера: `simd_max` и `simd_min` находят максимальный логит и "
                "наименьший индекс эксперта при равенстве, маскируют выбранный бит в `active_mask` и "
                "перенормируют вероятности Top-K через `simd_sum` в регистрах без синхронизации threadgroup.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`basalt serve --expert-offload` / `MoESlabOffloadPolicy` — автоматическое переключение на `pread`/PLE-подкачку экспертов.",
            "`basalt models convert --moe-rw` — роутер-взвешенная калибровка гессианов при сжатии MoE-моделей.",
            "`/api/v1/stats` и `TelemetryExport+MoE.swift` — живая телеметрия энтропии, частоты попаданий кэша слэбов и загрузки экспертов.",
        ),
    ),
    PartSpec(
        number=5,
        roman="V",
        volume=2,
        chapter_rel="vol2/03-part5-weight-surgery-abliteration.md",
        source_stem="weight-surgery",
        short_title_ru="Хирургия пространства весов, аблитерация, разучивание и 4-битное воскрешение (2024–2027)",
        full_title_ru="Часть V. Хирургия пространства весов, аблитерация, машинное разучивание и 4-битное воскрешение знаний (2024–2027)",
        years="2024–2027",
        summary_ru=(
            "Посттренировочная хирургия весов без полного переобучения: локальное редактирование фактов "
            "(ROME, MEMIT, AlphaEdit, DKE/BWSE), ортогональная аблитерация концептов и отказных направлений, "
            "машинное разучивание (NPO, RMU), структурный прунинг, анализ кросс-операторной интерференции "
            "и 4-битное «воскрешение» знаний через PV-Tuning и MACaQ bit-flip оптимизацию."
        ),
        primary_modules=(
            "BasaltDKECore",
            "BasaltWSC",
            "BasaltCore",
            "BasaltInference",
            "BasaltServer",
        ),
        code_links=(
            CodeLink("BasaltDKECore", "Sources/BasaltDKECore/FactEditRule.swift", 1, 95,
                     "Спецификация правил динамического редактирования фактов (DKE)",
                     "Декларативное описание субъекта, отношения, старого и нового объекта"),
            CodeLink("BasaltDKECore", "Sources/BasaltDKECore/BWSECodec.swift", 1, 95,
                     "Бинарный кодек оверлеев редактирования весов (BWSE)",
                     "Компактная сериализация и версионирование хирургических дельт"),
            CodeLink("BasaltDKECore", "Sources/BasaltDKECore/AhoCorasickGate.swift", 1, 95,
                     "Детерминированный автомат Ахо — Корасика для шлюзования фактовых правок",
                     "O(n)-локализация триггеров без ложных срабатываний на постороннем контексте"),
            CodeLink("BasaltDKECore", "Sources/BasaltDKECore/EVTThresholdEngine.swift", 1, 95,
                     "Калибровка порогов активации правок по теории экстремальных значений (EVT)",
                     "Статистический контроль радиуса локальности редактирования"),
            CodeLink("BasaltWSC", "Sources/BasaltWSC/BWSTArchive.swift", 1, 95,
                     "Высокоплотный архив корпусной статистики (World-Scale Corpus / BWST)",
                     "Быстрый поиск фоновых n-грамм для контроля сохранности языкового распределения"),
            CodeLink("BasaltWSC", "Sources/BasaltWSC/ModifiedKneserNey.swift", 1, 95,
                     "Модифицированное сглаживание Кнесера — Нея в `BasaltWSC`",
                     "Оценка перплексии и сдвига распределения после хирургии весов"),
            CodeLink("BasaltWSC", "Sources/BasaltWSC/SwiftMPHF.swift", 1, 95,
                     "Минимальная совершенная хеш-функция (MPHF) на Swift 6.4",
                     "O(1)-индексация миллиардов токенов при минимальном расходе памяти"),
            CodeLink("BasaltCore", "Sources/BasaltCore/SwiGLUNeuronImplantCore.swift", 1, 80,
                     "Ядро хирургической имплантации нейронов в SwiGLU/GeGLU-слои",
                     "Точная нормировка отклика нейрона и контроль коллатеральной ошибки"),
            CodeLink("BasaltInference", "Sources/BasaltInference/SelfRewrite/EditRankOneLinear.swift", 6, 53,
                     "Обратимый и вплавляемый слой ранга-1 (`EditRankOneLinear`)",
                     "Горячее наложение, откат (`reverted`) и слияние (`fused`) правок в квантованные веса"),
            CodeLink("BasaltInference", "Sources/BasaltInference/SelfRewrite/EditOpExecutor.swift", 1, 95,
                     "Исполнитель операций хирургии весов (`weights_delta`, `adapter_apply`, `implant`)",
                     "Транзакционное применение оверлеев с контрольными шлюзами"),
            CodeLink("BasaltInference", "Sources/BasaltInference/SelfRewrite/EditOpExecutor+Quantized.swift", 7, 80,
                     "Точная работа хирургии по 4-битным линейным слоям (MACaQ/NF4/NVFP4/QuantizedLinear)",
                     "Точное транспонированное умножение и переупаковка весов без потери масштабов"),
            CodeLink("BasaltInference", "Sources/BasaltInference/SelfRewrite/EditOpExecutor+ImplantNeuron.swift", 1, 95,
                     "Исполнитель имплантации SwiGLU-нейронов в живой MLX-граф",
                     "Выбор донорского канала и безопасная запись параметров"),
            CodeLink("BasaltInference", "Sources/BasaltInference/DKE/WhiteningCalibrator.swift", 1, 95,
                     "Калибратор ковариационного отбеливания нуль-пространства (AlphaEdit / MEMIT)",
                     "Проекция обновления весов в ядро сохранённых ключей"),
            CodeLink("BasaltInference", "Sources/BasaltInference/GeodesicSteer.swift", 1, 95,
                     "Геодезическое руление и ортогональное стирание направлений на сфере активаций",
                     "Аблитерация и направленное управление без искажения нормы скрытого состояния"),
            CodeLink("BasaltInference", "Sources/BasaltInference/MLXInferenceEngine+XRayOverlays.swift", 1, 95,
                     "Стек обратимых оверлеев и верифицированный откат (`overlay_undo`)",
                     "Изоляция экспериментов Model Surgery в работающем движке"),
            CodeLink("BasaltInference", "Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift", 4, 120,
                     "Fused Metal-ядро дискретного покоординатного спуска MACaQ (4-битное воскрешение)",
                     "Поиск оптимального bit-flip по диагонали гессиана `2*d*g - d^2*H` на GPU"),
            CodeLink("BasaltServer", "Sources/BasaltServer/MCP/MCPServer+Overlay.swift", 1, 95,
                     "MCP-интерфейс живой хирургии весов (`weights_delta`, `overlays_list`, `overlay_undo`)",
                     "Управляемые эксперименты редактирования с обязательным `gate_check`"),
        ),
        test_links=(
            CodeLink("BasaltTests", "Tests/BasaltTests/AbliterationRealModelTests.swift", 1, 74,
                     "Реально-модельные тесты ортогональной аблитерации и контроля сохранности",
                     "Проверка подавления целевого направления при стабильном качестве ответов"),
            CodeLink("BasaltTests", "Tests/BasaltTests/DKELocalityAndCalibrationRegressionTests.swift", 1, 95,
                     "Регрессионные тесты локальности и EVT-калибровки DKE",
                     "Контроль специфичности фактовых правок без побочного забывания"),
            CodeLink("BasaltTests", "Tests/BasaltTests/MACaQPVTuneTests.swift", 1, 95,
                     "Тесты PV-Tuning и MACaQ bit-flip восстановления 4-битных весов",
                     "Проверка монотонного снижения квадратичной ошибки реконструкции"),
            CodeLink("BasaltTests", "Tests/BasaltTests/SwiGLUNeuronImplantTests.swift", 1, 95,
                     "Тесты хирургической имплантации нейронов SwiGLU и коллатеральной точности",
                     "Проверка точного и переквантованного режимов внедрения нейронов"),
            CodeLink("BasaltTests", "Tests/BasaltTests/TokenRowSurgeryTests.swift", 1, 95,
                     "Тесты точечной хирургии строк эмбеддингов и матрицы lm_head",
                     "Проверка обратимости и точности обновления отдельных токенов"),
            CodeLink("BasaltTests", "Tests/BasaltTests/SelfRewriteWSCBridgeTests.swift", 1, 95,
                     "Интеграционные тесты связки SelfRewrite + BasaltWSC",
                     "Верификация контроля языкового сдвига через корпусную статистику"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 5.1. Обратимая и вплавляемая правка ранга-1 (`EditRankOneLinear.swift`)",
                "Sources/BasaltInference/SelfRewrite/EditRankOneLinear.swift", 6, 53, "swift",
                "Показывает полный жизненный цикл хирургической правки ранга-1 (ROME/MEMIT/steer_commit): "
                "в горячем режиме дельта `scale * (x @ loraA) @ loraB` добавляется без модификации базовых "
                "квантованных весов, мгновенно откатывается через `reverted()`, а после прохождения контрольного "
                "шлюза `gate_check` вплавляется и переупаковывается в исходный формат через `fused()`.",
            ),
            CodeExcerpt(
                "Листинг 5.2. Metal-ядро покоординатного 4-битного воскрешения весов (`MACaQFlipKernel.swift`)",
                "Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift", 66, 110, "metal",
                "Настоящий MSL-шейдер MACaQ (`#include <metal_simdgroup>`): каждый поток оценивает "
                "точный выигрыш второго порядка `2*delta*g - delta^2*H_diag` при сдвиге квантованного уровня "
                "на `+1` или `-1` (как для равномерной сетки, так и для обучаемой кодовой таблицы `HAS_TABLE`), "
                "возвращая утраченную точность 4-битных весов на Apple Silicon.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`basalt serve --research-tools` — включает MCP-инструменты `weights_delta`, `adapter_apply`, `steer_search`, `steer_commit`, `gate_check`, `overlay_undo`.",
            "`basalt self-edit` и `BasaltDKECore` — компиляция и применение переносимых `.bwse`-оверлеев фактовых правок.",
            "`basalt models convert --macaq` — 4-битное воскрешение весов с кодовыми книгами и fused Metal flip-ядром.",
        ),
    ),
    PartSpec(
        number=6,
        roman="VI",
        volume=3,
        chapter_rel="vol3/01-part6-frontier-2026-2027.md",
        source_stem="frontier-dec2026",
        short_title_ru="Декабрьский фронтир 2026–2027: субкубический prefill, разреженное внимание, KV-защита и MoE",
        full_title_ru="Часть VI. Декабрьский фронтир 2026–2027 — субкубический prefill, разреженное внимание, криптографически защищённый KV-кэш и безопасная маршрутизация MoE",
        years="2026–2027",
        summary_ru=(
            "Срез переднего края исследований и системной инженерии конца 2026 — начала 2027 года: "
            "формальная верификация и аудит ядер, аппаратно-выровненное разреженное внимание (NSA/DSA), "
            "субкубический prefill и аффинно-квантованный KV-кэш, DFlash2 блочное спекулятивное декодирование, "
            "криптографическое удостоверение артефактов и TLS/DJ-21 защита сервера, Ring Attention и кластеры UMA."
        ),
        primary_modules=(
            "BasaltCore",
            "BasaltInference",
            "BasaltServer",
            "BasaltAppCore",
            "BasaltApp",
        ),
        code_links=(
            CodeLink("BasaltCore", "Sources/BasaltCore/Artifact/BSLTFormat.swift", 1, 92,
                     "Криптографически подписываемый контейнерный формат `.bslt` (RFC-001)",
                     "CryptoKit-подпись трейлера, дайджест lock-файла и декларативный IR"),
            CodeLink("BasaltCore", "Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift", 1, 95,
                     "Детерминированный `basalt.lock` с каноническим хешем плана исполнения",
                     "Воспроизводимость графа весов, квантизации и KV-конфигурации"),
            CodeLink("BasaltCore", "Sources/BasaltCore/RuntimePlan/CanonicalManifestDigest.swift", 1, 34,
                     "Канонический SHA-256 дайджест манифестов исполнения",
                     "Защита от подмены метаданных и проверка целостности артефактов"),
            CodeLink("BasaltCore", "Sources/BasaltCore/Server/TLSServerConfig.swift", 1, 60,
                     "Конфигурация TLS 1.3/mTLS и контроль прав ключа (0600/0400)",
                     "Защита локального и кластерного API-инференса (DJ-21)"),
            CodeLink("BasaltCore", "Sources/BasaltCore/KV/RingClusterPlanCore.swift", 1, 95,
                     "Планировщик кольцевого распределённого внимания (Ring Attention P3)",
                     "Разбиение сверхдлинного контекста по узлам кластера Apple Silicon"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift", 5, 93,
                     "Трёхветвевое аппаратно-выровненное разреженное внимание (NSA) на Metal",
                     "Композиция сжатия центроидов, выбора Top-B блоков и скользящего окна"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift", 5, 80,
                     "Молниеносный индексатор разреженного латентного внимания (DSA) на Metal",
                     "Быстрый скоринг латентных ключей для субквадратичного длинного контекста"),
            CodeLink("BasaltInference", "Sources/BasaltInference/Attention/SageMXAttentionMetal.swift", 1, 95,
                     "Квантованное внимание SageMX с микромасштабированием на Metal",
                     "Ускорение prefill за счёт 8/4-битного представления Q/K/V"),
            CodeLink("BasaltInference", "Sources/BasaltInference/KV/AffineTensorOpsKVCache.swift", 1, 95,
                     "Трёхсегментный аффинно-квантованный KV-кэш (sink + affine4/8 + hot tail)",
                     "Сжатие контекста в 4–8× с сохранением attention sinks и свежего хвоста"),
            CodeLink("BasaltInference", "Sources/BasaltInference/KV/AffineTensorOpsKVMetal.swift", 33, 99,
                     "Fused Metal-ядро онлайн-softmax внимания прямо по упакованному KV-кэшу",
                     "Распаковка 4/8-битных кодов «на лету» в регистрах SIMD без материализации FP16"),
            CodeLink("BasaltInference", "Sources/BasaltInference/DiffusionLLM/DFlash2Qwen4Drafter.swift", 8, 60,
                     "Диффузионный блок-драфтер DFlash2 для спекулятивного декодирования Qwen4",
                     "Многотокенная генерация черновиков (`blockSize=16`) с единой верификацией"),
            CodeLink("BasaltInference", "Sources/BasaltInference/FlashAttentionD512Metal.swift", 1, 95,
                     "Специализированное ядро FlashAttention для широких голов D=512 (Gemma 4 / MLA)",
                     "Тайлинг в threadgroup memory без выхода в глобальную память UMA"),
            CodeLink("BasaltInference", "Sources/BasaltInference/KV/DistributedRingSession.swift", 1, 95,
                     "Сессия распределённого Ring Attention поверх локальных и сетевых узлов",
                     "Поэтапная пересылка KV-блоков и онлайн-агрегация log-sum-exp"),
            CodeLink("BasaltServer", "Sources/BasaltServer/REST/RESTServer.swift", 1, 95,
                     "Сервер Hummingbird 2: OpenAPI, офлайн Web Admin (`/admin`), TLS и `/v1/telemetry/frontier`",
                     "Изолированная подача телеметрии roofline и потокового SSE-инференса"),
            CodeLink("BasaltServer", "Sources/BasaltServer/REST/XrayController.swift", 1, 95,
                     "Контроллер фронтирной телеметрии и Model X-Ray REST-эндпоинтов",
                     "Экспорт метрик пропускной способности памяти и профилирования слоёв"),
            CodeLink("BasaltAppCore", "Sources/BasaltAppCore/Pro/AntiJitterTelemetryCore.swift", 1, 95,
                     "Детерминированное сглаживание телеметрии tok/s и пропускной способности UMA",
                     "Антиджиттер-фильтрация для живой панели мониторинга `BasaltMac Pro`"),
            CodeLink("BasaltApp", "Sources/BasaltApp/Pro/OKLCHThemeStudioView.swift", 1, 95,
                     "Перцептивно-равномерная студия тем OKLCH в нативном macOS-приложении",
                     "Клиентский слой визуализации строго поверх REST/SSE без прямых ссылок на движок"),
        ),
        test_links=(
            CodeLink("BasaltTests", "Tests/BasaltTests/SageMXAttentionAndNSATests.swift", 1, 95,
                     "Тесты паритета SageMX и блочно-разреженного внимания NSA (#228)",
                     "Сверка трёхветвевого Metal-ядра с эталонным графом MLX"),
            CodeLink("BasaltTests", "Tests/BasaltTests/KVDFlashBoundary1334BTests.swift", 1, 95,
                     "Тесты граничных переходов DFlash2 и аффинно-квантованного KV-кэша",
                     "Проверка точности на стыках сегментов sink / quantized / tail"),
            CodeLink("BasaltTests", "Tests/BasaltTests/Artifact/BSLTFormatTests.swift", 1, 95,
                     "Тесты криптографической целостности и парсинга контейнера `.bslt`",
                     "Верификация подписей, TLV-записей и защиты от порчи заголовка"),
            CodeLink("BasaltTests", "Tests/BasaltTests/UMA/AdaptiveKVSchedulerTests.swift", 1, 95,
                     "Тесты адаптивного планировщика KV-кэша под жёсткий лимит UMA",
                     "Проверка вытеснения и сжатия кэша без аварийного свопинга"),
            CodeLink("BasaltTests", "Tests/BasaltTests/BackgammonNarde1323Tests.swift", 1, 95,
                     "Тесты среды длинных нард и воспроизведения реплеев TS Solver (#1323)",
                     "Проверка вероятностной полноты 21 комбинации костей и легальных ходов"),
        ),
        excerpts=(
            CodeExcerpt(
                "Листинг 6.1. Конфигурация трёхветвевого разреженного внимания NSA (`BlockSparseRoutingMetal.swift`)",
                "Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift", 9, 38, "swift",
                "Реализует каноническую формулу Native Sparse Attention: объединение сжатой ветви "
                "(`compressionGate`), селективной ветви Top-B блоков (`selectionGate`) и локального "
                "скользящего окна (`windowGate`) с аппаратно-выровненным размером блока.",
            ),
            CodeExcerpt(
                "Листинг 6.2. Онлайн-softmax прямо по 4/8-битному KV-кэшу в Metal (`AffineTensorOpsKVMetal.swift`)",
                "Sources/BasaltInference/KV/AffineTensorOpsKVMetal.swift", 393, 420, "metal",
                "Внутренний цикл Metal-ядра `basalt_affine_kv_tensorops_attend`: функция "
                "`affine_unpack_val<BITS>` распаковывает упакованные ключи и значения погруппно прямо "
                "в регистрах SIMD-группы и обновляет бегущую статистику `(m_run, l_run, o_acc)` за один "
                "проход по полосе памяти UMA, не выделяя промежуточный FP16-тензор.",
            ),
        ),
        cli_rest_mcp_ru=(
            "`/v1/telemetry/frontier` и `/api/v1/stats` — диагностика аппаратного потолка (roofline) prefill/decode на Apple Silicon.",
            "`basalt-export` и `.bslt` (RFC-001) — криптографически подписанные воспроизводимые артефакты моделей.",
            "`basalt serve --tls-*` и `BasaltMac` — защищённый локальный/кластерный сервер и офлайн-панель `/admin`.",
        ),
    ),
)

PART_BY_NUM: Dict[int, PartSpec] = {p.number: p for p in PARTS}
STEM_TO_CHAPTER_REL: Dict[str, str] = {p.source_stem: p.chapter_rel for p in PARTS}


TARGET_DESCRIPTIONS_RU: Dict[str, Tuple[str, str]] = {
    "BasaltCore": ("Тома I–III", "Чистое ядро значений (Value Core): конфигурации 219+ моделей, планировщик UMA, RLVR/DPO/GRPO, Explainability/SHAP, `.bslt` RFC-001, TLS и телеметрия."),
    "BasaltAdditive": ("Том II (Часть III)", "Классические и непараметрические стеклянные аддитивные модели: Spline GAM, COSSO, SpAM, HDAM, EBM, GA2M, OAK, GP, SKIM-FA, LSS."),
    "BasaltAdditiveMLX": ("Том II (Часть III)", "16 нейронных аддитивных семейств на Apple Silicon MLX: NAM, GAMI-Net, NODE-GA2M, NBM, HONAM, SIAN, ORSF, ANOVA-TPNN, CALM, GAMformer."),
    "BasaltDKECore": ("Том II (Часть V)", "Ядро динамического редактирования знаний (DKE): правила фактов, бинарный кодек `.bwse`, шлюз Ахо — Корасика и EVT-калибровка."),
    "BasaltWSC": ("Том II (Часть V)", "World-Scale Corpus (`.bwst`): минимальные совершенные хеш-таблицы (SwiftMPHF) и модифицированное сглаживание Кнесера — Нея для контроля сдвига."),
    "BasaltEnvs": ("Тома I, III", "Детерминированные и стохастические игровые среды (шахматы, Chess960, международные шашки 100, длинные нарды, кубик Рубика)."),
    "BasaltSolver": ("Тома I, III", "Классический и гибридный поиск: NNUE FullThreats / HalfKAv2, альфа-бета, таблицы транспозиций, TS-LAJEPA-MoE реплеи и вехи."),
    "BasaltSolverMLX": ("Тома I, III", "Нейросетевые решатели на MLX: TS Solver v3, сферические онлайн-банки E-Means и пакетные оценщики политики/ценности."),
    "BasaltHarness": ("Том I (Часть II)", "Эволюционная оптимизация промптов и агентских харнесов (GEPA, Парето-пул, структурный поиск графов, карантин)."),
    "BasaltBench": ("Тома I, III", "Автоматизированные бенчмарки и адаптеры FrontierMath, ARC-AGI, HFE, monitorability и GPU-блокировка."),
    "BasaltInference": ("Тома I–III", "Вычислительное сердце на MLX-Swift и Metal 3.2/4: трансформеры, SSM/DeltaNet, PHOTON, MoE/pread64, MACaQ, NSA/DSA, DFlash2, хирургия весов и обучение."),
    "BasaltSpeech": ("Том I (Часть I)", "Полнодуплексная речь (Moshi/PersonaPlex), кодек Mimi, Flow-Matching TTS и мультимодальная транскрипция."),
    "BasaltCloud": ("Том III", "Каскадная маршрутизация локальных и облачных моделей (Bradley-Terry, fallback-уровни, контроль стоимости)."),
    "BasaltServer": ("Тома II, III", "HTTP/SSE/GraphQL/MCP сервер на Hummingbird 2, офлайн Web Admin (`/admin`), Model X-Ray и телеметрия `/v1/telemetry/frontier`."),
    "BasaltUI": ("Тома I, III", "Терминальный интерфейс: рендеринг Markdown, диффов, таблиц и прогресс-баров в CLI."),
    "BasaltAppCore": ("Тома I, III", "Редьюсеры и REST-клиенты настольного приложения (`ModelConvertReducer`, `EngineClient`, `AntiJitterTelemetryCore`)."),
    "BasaltFoundationModels": ("Том I", "Адаптер интеграции `basalt` с системным фреймворком Apple Foundation Models."),
    "BasaltArena": ("Тома I, III", "Интерактивная арена настольных игр и визуализация партий поверх `BasaltEnvs` и `BasaltSolver`."),
    "BasaltApp": ("Тома I, III", "Нативные SwiftUI-представления: чат, инспектор, универсальный `ConvertModelSheet`, студия тем OKLCH."),
    "BasaltMac": ("Тома I, III", "Исполняемая оболочка macOS-приложения `BasaltMac` (горячие клавиши, QuickAsk, системные сервисы)."),
    "BasaltCLI": ("Тома I–III", "Интерфейс командной строки (`serve`, `chat`, `models train/convert`, `additive`, `xray`, `solver`, `explain`, `lock`)."),
    "Basalt": ("Тома I–III", "Главная точка входа бинарного исполняемого файла `basalt` (`Sources/BasaltBin/AppEntry.swift`)."),
    "PerformanceBenchmark": ("Тома II, III", "Исполняемый стенд roofline-профилирования Metal-ядер и масштабирования."),
    "BasaltTests": ("Тома I–III", "Основной пакет модульных, паритетных (#228) и реально-модельных тестов Swift Testing."),
    "BasaltAdditiveTests": ("Том II (Часть III)", "Пакет Swift Testing для классических аддитивных моделей `BasaltAdditive`."),
    "BasaltAdditiveMLXTests": ("Том II (Часть III)", "Пакет Swift Testing для всех 16 нейронных аддитивных моделей `BasaltAdditiveMLX`."),
}


FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
LINE_TOKEN_RE = re.compile(
    r"(?P<code>`+[^`\n]+`+)"
    r"|(?P<math>\$\$[^$\n]+\$\$|(?<!\\)\$[^$\n]+(?<!\\)\$)"
    r'|(?P<link>(?P<bang>!?)\[(?P<label>(?:`[^`\n]+`|[^\]\n])*)\]\((?P<target>[^)\s]+)(?P<title>(?:\s+"[^"]*")?)\))'
)
LINE_ANCHOR_RE = re.compile(r"^L(\d+)(?:-L(\d+))?$")
PINNED_GITHUB_LINK_RE = re.compile(
    r"^https://github\.com/goodmai/basalt/(?P<kind>blob|tree)/(?P<sha>[0-9a-f]{40})/(?P<path>[^#]+)(?:#(?P<anchor>.+))?$"
)
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

_GIT_TREE_INDEX_CACHE: Dict[str, Dict[str, str]] = {}
_GIT_FILE_TEXT_CACHE: Dict[Tuple[str, str], str] = {}


def resolve_pin_commit(pin_commit: Optional[str]) -> Optional[str]:
    ref = DEFAULT_PIN_COMMIT_REF if pin_commit is None else pin_commit.strip()
    if not ref or ref.lower() == "none":
        return None
    candidates = [ref]
    if ref == DEFAULT_PIN_COMMIT_REF:
        candidates.append("HEAD")
    last_err = ""
    for cand in candidates:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{cand}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip().lower()
            if SHA40_RE.match(sha):
                return sha
        last_err = proc.stderr.strip() or proc.stdout.strip()
    raise ValueError(f"Could not resolve commit ref '{ref}' in {REPO_ROOT}: {last_err}")


def _load_git_tree_index(sha: str) -> Dict[str, str]:
    if sha not in _GIT_TREE_INDEX_CACHE:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-tree", "-r", "-t", "-z", sha],
            capture_output=True,
            check=False,
        )
        index: Dict[str, str] = {}
        if proc.returncode == 0:
            for entry in proc.stdout.split(b"\x00"):
                if not entry or b"\t" not in entry:
                    continue
                meta, path_b = entry.split(b"\t", 1)
                parts = meta.decode("ascii", errors="ignore").split()
                if len(parts) >= 2:
                    index[path_b.decode("utf-8", errors="replace")] = parts[1]
        _GIT_TREE_INDEX_CACHE[sha] = index
    return _GIT_TREE_INDEX_CACHE[sha]


def git_object_type(sha: str, repo_rel_path: str) -> Optional[str]:
    clean = repo_rel_path.strip("/")
    return _load_git_tree_index(sha).get(clean)


def git_file_text(sha: str, repo_rel_path: str) -> str:
    clean = repo_rel_path.strip("/")
    key = (sha, clean)
    if key not in _GIT_FILE_TEXT_CACHE:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "cat-file", "-p", f"{sha}:{clean}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise FileNotFoundError(f"Missing blob {sha}:{clean} in git repository")
        _GIT_FILE_TEXT_CACHE[key] = proc.stdout.decode("utf-8", errors="replace")
    return _GIT_FILE_TEXT_CACHE[key]


def rel_from_dir(from_dir: pathlib.Path, repo_rel_path: str) -> str:
    abs_target = (REPO_ROOT / repo_rel_path).resolve()
    return os.path.relpath(abs_target, start=from_dir.resolve()).replace(os.sep, "/")


def format_repo_target(
    from_dir: pathlib.Path,
    repo_rel_path: str,
    pin_commit: Optional[str],
    anchor: str = "",
) -> str:
    clean = repo_rel_path.strip("/")
    if not pin_commit:
        rel = rel_from_dir(from_dir, clean)
        return f"{rel}#{anchor}" if anchor else rel
    obj_type = git_object_type(pin_commit, clean)
    if obj_type is None:
        raise FileNotFoundError(f"Path '{clean}' does not exist in pinned commit {pin_commit}")
    kind = "tree" if obj_type == "tree" else "blob"
    url = f"{GITHUB_REPO_URL}/{kind}/{pin_commit}/{clean}"
    return f"{url}#{anchor}" if anchor else url


def rel_between_book_files(from_rel: str, to_rel: str, root_dir: pathlib.Path) -> str:
    src_dir = (root_dir / from_rel).parent.resolve()
    dst_path = (root_dir / to_rel).resolve()
    return os.path.relpath(dst_path, start=src_dir).replace(os.sep, "/")


def format_code_link(link: CodeLink, from_dir: pathlib.Path, pin_commit: Optional[str] = None) -> str:
    target = format_repo_target(from_dir, link.path, pin_commit, anchor=f"L{link.start_line}-L{link.end_line}")
    basename = pathlib.Path(link.path).name
    return f"[`{basename}#L{link.start_line}-L{link.end_line}`]({target})"


def extract_code_lines(
    repo_rel_path: str, start_line: int, end_line: int, pin_commit: Optional[str] = None
) -> str:
    if pin_commit:
        lines = git_file_text(pin_commit, repo_rel_path).splitlines()
    else:
        full_path = REPO_ROOT / repo_rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"Missing source file for excerpt: {repo_rel_path}")
        lines = full_path.read_text(encoding="utf-8").splitlines()
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        raise ValueError(
            f"Invalid excerpt line range {start_line}-{end_line} for {repo_rel_path} (lines={len(lines)})"
        )
    return "\n".join(lines[start_line - 1 : end_line])


def resolve_monograph_source(stem: str, lang: str) -> Tuple[pathlib.Path, bool]:
    """Return (path, used_fallback_ru) for a given monograph stem and language code."""
    candidate = MONOGRAPH_DIR / f"{stem}.{lang}.md"
    if candidate.exists():
        return candidate, False
    fallback = MONOGRAPH_DIR / f"{stem}.ru.md"
    if fallback.exists():
        return fallback, True
    raise FileNotFoundError(f"Neither {candidate} nor fallback {fallback} exists.")


def rebase_monograph_target(
    target: str,
    is_image: bool,
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    lang: str,
    pin_commit: Optional[str] = None,
) -> str:
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return target
    if "#" in target:
        path_part, anchor = target.split("#", 1)
    else:
        path_part, anchor = target, ""

    matched_chapter: Optional[str] = None
    if not is_image:
        m = re.match(r"^([a-z0-9-]+)\.([a-z]{2})\.md$", path_part)
        if m and m.group(1) in STEM_TO_CHAPTER_REL and m.group(2) in (lang, "ru"):
            if m.group(2) == lang or (m.group(2) == "ru" and lang == "ru"):
                matched_chapter = STEM_TO_CHAPTER_REL[m.group(1)]

    if matched_chapter is not None:
        abs_target = (book_root / matched_chapter).resolve()
        rebased = os.path.relpath(abs_target, start=chapter_dir.resolve()).replace(os.sep, "/")
        return f"{rebased}#{anchor}" if anchor else rebased

    abs_target = (MONOGRAPH_DIR / path_part).resolve()
    if not is_image and pin_commit:
        try:
            repo_rel = str(abs_target.relative_to(REPO_ROOT.resolve())).replace(os.sep, "/")
        except ValueError:
            repo_rel = ""
        if repo_rel and not repo_rel.startswith("docs/book/"):
            return format_repo_target(chapter_dir, repo_rel, pin_commit, anchor)

    rebased = os.path.relpath(abs_target, start=chapter_dir.resolve()).replace(os.sep, "/")
    return f"{rebased}#{anchor}" if anchor else rebased


def rewrite_line_links(
    line: str,
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    lang: str,
    pin_commit: Optional[str] = None,
) -> str:
    def _repl(match: re.Match[str]) -> str:
        if match.group("link") is None:
            return match.group(0)
        bang = match.group("bang")
        label = match.group("label")
        target = match.group("target")
        title_part = match.group("title") or ""
        new_target = rebase_monograph_target(
            target,
            is_image=(bang == "!"),
            chapter_dir=chapter_dir,
            book_root=book_root,
            lang=lang,
            pin_commit=pin_commit,
        )
        return f"{bang}[{label}]({new_target}{title_part})"

    return LINE_TOKEN_RE.sub(_repl, line)


def rebase_monograph_text(
    raw_text: str,
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    lang: str,
    pin_commit: Optional[str] = None,
) -> str:
    out_lines: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in raw_text.splitlines():
        m = FENCE_RE.match(line)
        if m:
            tok = m.group(2)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                out_lines.append(line)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and line.strip() == tok:
                in_fence = False
                fence_char = ""
                fence_len = 0
                out_lines.append(line)
                continue
        if in_fence:
            out_lines.append(line)
        else:
            out_lines.append(rewrite_line_links(line, chapter_dir, book_root, lang, pin_commit))
    trailing_nl = "\n" if raw_text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl


def estimate_kdp_metrics(words: int, images: int, code_blocks: int, tables: int) -> Dict[str, object]:
    """Estimate Amazon KDP 6\"×9\" technical paperback page count and spine dimensions."""
    text_pages = words / 285.0
    formula_pages = images * 0.08
    code_pages = code_blocks * 0.45
    table_pages = tables * 0.35
    front_back_matter = 14.0
    raw_pages = text_pages + formula_pages + code_pages + table_pages + front_back_matter
    pages = int(math.ceil(raw_pages / 2.0) * 2)
    pages = max(24, pages)

    if pages <= 150:
        inner_in = 0.5
    elif pages <= 300:
        inner_in = 0.625
    elif pages <= 500:
        inner_in = 0.75
    elif pages <= 700:
        inner_in = 0.875
    else:
        inner_in = 1.0

    spine_white_in = round(pages * 0.002252, 3)
    spine_cream_in = round(pages * 0.0025, 3)
    spine_white_mm = round(spine_white_in * 25.4, 2)
    spine_cream_mm = round(spine_cream_in * 25.4, 2)
    full_cover_width_white_in = round(12.0 + spine_white_in + 0.25, 3)
    full_cover_height_in = 9.25

    return {
        "estimated_pages_6x9": pages,
        "trim_width_in": 6.0,
        "trim_height_in": 9.0,
        "bleed_in": 0.125,
        "inner_gutter_in": inner_in,
        "outer_margin_in": 0.5,
        "top_margin_in": 0.75,
        "bottom_margin_in": 0.75,
        "spine_white_in": spine_white_in,
        "spine_white_mm": spine_white_mm,
        "spine_cream_in": spine_cream_in,
        "spine_cream_mm": spine_cream_mm,
        "cover_wrap_white_in": f"{full_cover_width_white_in} × {full_cover_height_in}",
    }


def count_markdown_structures(text: str) -> Dict[str, int]:
    imgs = count_images_outside_code(text)
    fences = sum(1 for line in text.splitlines() if FENCE_RE.match(line)) // 2
    tables = sum(1 for line in text.splitlines() if re.match(r"^\s*\|[-:| ]+\|\s*$", line))
    return {
        "words": len(text.split()),
        "chars": len(text),
        "lines": len(text.splitlines()),
        "images": imgs,
        "code_blocks": fences,
        "tables": tables,
    }


def render_part_nav(part: PartSpec, book_root: pathlib.Path) -> str:
    vol = VOLUMES[part.volume - 1]
    series_home = rel_between_book_files(part.chapter_rel, "README.md", book_root)
    vol_home = rel_between_book_files(part.chapter_rel, f"{vol.slug}/README.md", book_root)
    master_idx = rel_between_book_files(part.chapter_rel, "vol3/03-master-module-and-listing-index.md", book_root)

    if part.number == 1:
        prev_rel = rel_between_book_files(part.chapter_rel, "vol1/00-series-preface.md", book_root)
        prev_link = f"[← Предисловие к серии]({prev_rel})"
    else:
        prev_p = PARTS[part.number - 2]
        prev_rel = rel_between_book_files(part.chapter_rel, prev_p.chapter_rel, book_root)
        prev_link = f"[← Часть {prev_p.roman}]({prev_rel})"

    if part.number == len(PARTS):
        next_rel = rel_between_book_files(part.chapter_rel, "vol3/02-basalt-engineering-deep-dive.md", book_root)
        next_link = f"[Инженерный разбор 14 модулей →]({next_rel})"
    else:
        next_p = PARTS[part.number]
        next_rel = rel_between_book_files(part.chapter_rel, next_p.chapter_rel, book_root)
        next_link = f"[Часть {next_p.roman} →]({next_rel})"

    return (
        f"> **Серия «{BOOK_TITLE}» · Том {vol.roman}** · Автор: {BOOK_AUTHOR} · "
        f"[Серия]({series_home}) · [Оглавление Тома {vol.roman}]({vol_home}) · "
        f"{prev_link} · {next_link} · [Сводный указатель]({master_idx})"
    )


def render_opening_code_map(
    part: PartSpec,
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    source_path: pathlib.Path,
    used_fallback: bool,
    lang: str,
    pin_commit: Optional[str] = None,
) -> str:
    src_repo_rel = str(source_path.resolve().relative_to(REPO_ROOT.resolve())).replace(os.sep, "/")
    src_link = format_repo_target(chapter_dir, src_repo_rel, pin_commit)
    pin_badge = (
        f" · **Коммит кода:** [`{pin_commit[:12]}`]({GITHUB_REPO_URL}/tree/{pin_commit})"
        if pin_commit
        else ""
    )
    lines: List[str] = []
    lines.append(render_part_nav(part, book_root))
    lines.append("")
    lines.append(f"## Карта модулей и листингов кода `basalt` к Части {part.roman}")
    lines.append("")
    lines.append(
        f"**Том {VOLUMES[part.volume - 1].roman} · Горизонт:** {part.years} · **Ключевые Swift-модули:** "
        + ", ".join(f"`{m}`" for m in part.primary_modules)
        + f" · **Первоисточник монографии:** [`docs/monograph/{source_path.name}`]({src_link})"
        + pin_badge
    )
    if used_fallback and lang != "ru":
        lines.append("")
        lines.append(
            f"> [!NOTE]\n> Перевод `docs/monograph/{part.source_stem}.{lang}.md` ещё не добавлен в это дерево; "
            f"временно подключён авторитетный русский первоисточник `{source_path.name}`."
        )
    lines.append("")
    lines.append(part.summary_ru)
    lines.append("")
    lines.append("| Модуль | Верифицированный файл и строки (`Swift 6.4` / `Metal`) | Назначение в `basalt` | Связь с теорией Части |")
    lines.append("|---|---|---|---|")
    for link in part.code_links:
        lines.append(
            f"| `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
        )
    lines.append("")
    lines.append("### Флагманские листинги реализации на Apple Silicon (`Swift 6.4` / `Metal 3.2–4`)")
    lines.append("")
    for ex in part.excerpts:
        ex_url = format_repo_target(chapter_dir, ex.path, pin_commit, anchor=f"L{ex.start_line}-L{ex.end_line}")
        code_body = extract_code_lines(ex.path, ex.start_line, ex.end_line, pin_commit)
        lines.append(f"#### {ex.title_ru}")
        lines.append("")
        lines.append(
            f"Источник: [`{ex.path}#L{ex.start_line}-L{ex.end_line}`]({ex_url})"
        )
        lines.append("")
        lines.append(f"```{ex.language}")
        lines.append(code_body)
        lines.append("```")
        lines.append("")
        lines.append(f"*{ex.note_ru}*")
        lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_closing_code_map(
    part: PartSpec,
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    lines: List[str] = []
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## Карта модулей и листингов кода `basalt` (итог Части {part.roman}: тесты и точки входа)")
    lines.append("")
    lines.append("### Верификационные наборы `Swift Testing` (`swift test --parallel`)")
    lines.append("")
    lines.append("| Тестовый таргет | Файл и диапазон строк | Проверяемый инвариант | Алгоритмический охват |")
    lines.append("|---|---|---|---|")
    for link in part.test_links:
        lines.append(
            f"| `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
        )
    lines.append("")
    lines.append("### Практические точки входа (`CLI` / `REST` / `MCP` / `BasaltMac`)")
    lines.append("")
    for item in part.cli_rest_mcp_ru:
        lines.append(f"- {item}")
    lines.append("")
    lines.append(render_part_nav(part, book_root))
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class PackageTarget:
    name: str
    kind: str
    path: str
    dependencies: Tuple[str, ...]
    swift_files: int
    total_loc: int


def parse_package_targets() -> List[PackageTarget]:
    text = PACKAGE_SWIFT.read_text(encoding="utf-8")
    target_re = re.compile(
        r"\.(target|executableTarget|testTarget)\s*\((.*?)\n        \)",
        re.DOTALL,
    )
    results: List[PackageTarget] = []
    for m in target_re.finditer(text):
        kind_raw, block = m.group(1), m.group(2)
        name_m = re.search(r'name:\s*"([^"]+)"', block)
        path_m = re.search(r'path:\s*"([^"]+)"', block)
        if not name_m or not path_m:
            continue
        name = name_m.group(1)
        rel_path = path_m.group(1)
        kind = {"target": "library", "executableTarget": "executable", "testTarget": "test"}[kind_raw]

        deps: List[str] = []
        dep_block_m = re.search(r"dependencies:\s*\[(.*?)\]", block, re.DOTALL)
        if dep_block_m:
            for dm in re.finditer(r'(?:\.product\([^)]*name:\s*"([^"]+)"[^)]*\)|"([^"]+)")', dep_block_m.group(1)):
                dep_name = dm.group(1) or dm.group(2)
                if dep_name and dep_name not in deps:
                    deps.append(dep_name)

        target_dir = REPO_ROOT / rel_path
        swift_paths = sorted(target_dir.rglob("*.swift")) if target_dir.exists() else []
        total_loc = sum(
            len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
            for p in swift_paths
        )
        results.append(
            PackageTarget(
                name=name,
                kind=kind,
                path=rel_path,
                dependencies=tuple(deps),
                swift_files=len(swift_paths),
                total_loc=total_loc,
            )
        )
    return results


def render_series_preface(
    targets: Sequence[PackageTarget],
    chapter_dir: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    total_files = sum(t.swift_files for t in targets)
    total_loc = sum(t.total_loc for t in targets)
    core_14 = [
        "BasaltCore", "BasaltInference", "BasaltAdditive", "BasaltAdditiveMLX",
        "BasaltDKECore", "BasaltWSC", "BasaltSpeech", "BasaltEnvs",
        "BasaltSolver", "BasaltSolverMLX", "BasaltServer", "BasaltCLI",
        "BasaltAppCore", "BasaltApp",
    ]
    tmap = {t.name: t for t in targets}
    pkg_link = format_repo_target(chapter_dir, "Package.swift", pin_commit, anchor="L1-L286")
    pin_note = (
        f" (зафиксированный коммит: [`{pin_commit}`]({GITHUB_REPO_URL}/tree/{pin_commit}))"
        if pin_commit
        else ""
    )

    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}» · Том I** · Автор: {BOOK_AUTHOR} · "
        "[Серия](../README.md) · [Оглавление Тома I](README.md) · "
        "[Часть I →](01-part1-architectures-1958-2027.md)",
        "",
        "# Предисловие к серии «Эволюция ИИ» и сквозная архитектура `basalt`",
        "",
        "Трёхтомная серия **«Эволюция ИИ»** объединяет без единого сокращения шесть авторских "
        "русскоязычных монографий (1958–2027) и связывает академическую математическую теорию с живой "
        "кодовой базой **`basalt`** на Apple Silicon (`Swift 6.4`, strict concurrency `.v6`, `macOS 27`, "
        "`MLX-Swift`, `Metal 3.2/4`).",
        "",
        "Издание спроектировано специально под формат трёхтомной книжной серии **Amazon KDP `6\" × 9\"` "
        "(152.4 × 228.6 мм)** и **EPUB3**: каждый том обладает законченной тематической дугой, "
        "комфортным печатным объёмом (~280–370 страниц), верифицированными листингами Swift 6.4 / Metal MSL "
        "и воспроизводимыми тестами `Swift Testing`.",
        "",
        "## Логика трёх томов",
        "",
        "1. **[Том I](README.md) — Архитектуры и дообучение нейронных сетей (1958–2027):** "
        "фундаментальная эволюция архитектур (Часть I) и методов пост-обучения, PEFT, RLVR и квантизации (Часть II).",
        "2. **[Том II](../vol2/README.md) — Интерпретируемость Glass-Box, модульные эксперты и хирургия весов:** "
        "аддитивные стеклянные модели и взаимодействия Шепли (Часть III), модульный жизненный цикл MoE (Часть IV) "
        "и посттренировочная хирургия весов, аблитерация, разучивание и 4-битное воскрешение MACaQ (Часть V).",
        "3. **[Том III](../vol3/README.md) — Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027:** "
        "декабрьский исследовательский фронтир (Часть VI), сквозной инженерный разбор 14 Swift 6.4 модулей `basalt` "
        "(`Metal 3.2/4 Roofline`, `pread64` MoE offload, `DFlash2`/`Affine4/8` KV, `DJ-1..DJ-22`, `TS-LAJEPA-MoE`) "
        "и полный сводный указатель всех 26 таргетов `Package.swift`.",
        "",
        "## Инженерные инварианты кодовой базы `basalt`",
        "",
        f"На момент сборки серии{pin_note} [`Package.swift`]({pkg_link}) "
        f"объединяет **{len(targets)} таргетов** (**{total_files:,}** файлов `.swift`, **{total_loc:,}** строк кода):",
        "",
        "- **Value Core / Actor Shell:** математические редьюсеры, планировщики UMA, расчёт преимуществ RLVR, "
        "таблицы EBM/GA2M, кодеки `.bwse`/`.bslt` и правила игр изолированы в чистых `Sendable`-типах; "
        "владение GPU-ресурсами и сетевыми потоками локализовано в акторах без `NSLock`/`DispatchQueue`/`@unchecked Sendable`.",
        "- **Swift 6.4 Ownership:** `InlineArray`, `Span`/`RawSpan`, `UniqueBox`/`UniqueArray` и типизированные "
        "ошибки `throws(BasaltError)` устраняют лишний ARC/CoW-трафик на горячих путях.",
        "- **Правило допуска Metal-ядер (#228):** каждое ядро `MLXFast.metalKernel` принимается строго вместе с "
        "паритетным тестом против штатного графа MLX на `TinyModel.make(_:)`.",
        "- **Строгая изоляция UI:** `BasaltApp`/`BasaltMac` и офлайн Web Admin (`/admin`) работают строго через REST/SSE.",
        "",
        "## Карта 14 ключевых модулей `basalt`",
        "",
        "| № | Модуль | Файлов `.swift` | Строк кода | Тома серии | Назначение |",
        "|---:|---|---:|---:|---|---|",
    ]
    for idx, name in enumerate(core_14, 1):
        t = tmap[name]
        vol_label, desc = TARGET_DESCRIPTIONS_RU[name]
        dir_link = f"[`{t.path}/`]({format_repo_target(chapter_dir, t.path, pin_commit)})"
        lines.append(f"| {idx} | `{t.name}` ({dir_link}) | {t.swift_files} | {t.total_loc:,} | {vol_label} | {desc} |")

    lines.extend(
        [
            "",
            "## Граф зависимостей модулей `basalt`",
            "",
            "```mermaid",
            "flowchart LR",
            '    Core["BasaltCore (Value Core, UMA, RLVR, BSLT)"]',
            '    Add["BasaltAdditive (EBM, GA2M, Spline, LSS)"]',
            '    AddMLX["BasaltAdditiveMLX (16 Neural GAMs / MLX)"]',
            '    DKE["BasaltDKECore (BWSE, Aho-Corasick, EVT)"]',
            '    WSC["BasaltWSC (BWST, MPHF, Kneser-Ney)"]',
            '    Speech["BasaltSpeech (Moshi Duplex, Flow TTS)"]',
            '    Envs["BasaltEnvs (Chess, Checkers, Narde)"]',
            '    Solver["BasaltSolver (NNUE FullThreats, TS-LAJEPA-MoE)"]',
            '    SolverMLX["BasaltSolverMLX (TS Solver v3 / MLX)"]',
            '    Inf["BasaltInference (MLX, Metal 3.2/4, MoE, Surgery)"]',
            '    Srv["BasaltServer (Hummingbird 2, REST, MCP, /admin)"]',
            '    AppCore["BasaltAppCore (REST Client, Reducers)"]',
            '    App["BasaltApp / BasaltMac (SwiftUI Pro)"]',
            '    CLI["BasaltCLI / Basalt (Unified CLI)"]',
            "",
            "    Core --> Add",
            "    Core --> AddMLX",
            "    Add --> AddMLX",
            "    Core --> DKE",
            "    Core --> WSC",
            "    Core --> Speech",
            "    Core --> Inf",
            "    DKE --> Inf",
            "    WSC --> Inf",
            "    Envs --> Solver",
            "    Core --> SolverMLX",
            "    Solver --> SolverMLX",
            "    Core --> Srv",
            "    Add --> Srv",
            "    AddMLX --> Srv",
            "    Core --> AppCore",
            "    AppCore --> App",
            "    Inf --> CLI",
            "    Srv --> CLI",
            "    Speech --> CLI",
            "    SolverMLX --> CLI",
            "```",
            "",
            f"> **Серия «{BOOK_TITLE}» · Том I** · [Оглавление Тома I](README.md) · "
            "[Перейти к Части I →](01-part1-architectures-1958-2027.md)",
            "",
        ]
    )
    return "\n".join(lines)


def render_vol1_appendix(
    targets: Sequence[PackageTarget],
    chapter_dir: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    vol1_mods = ("BasaltCore", "BasaltInference", "BasaltSpeech", "BasaltHarness", "BasaltCLI", "BasaltAppCore", "BasaltApp")
    tmap = {t.name: t for t in targets}
    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}» · Том I** · Автор: {BOOK_AUTHOR} · "
        "[Серия](../README.md) · [← Часть II](02-part2-finetuning-2018-2027.md) · "
        "[Перейти к Тому II →](../vol2/README.md)",
        "",
        "# Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры",
        "",
        "Приложение сводит все верифицированные модули, листинги Swift 6.4 / Metal и тесты `Swift Testing`, "
        "сопровождающие Части I и II Тома I: архитектуры (1958–2027), полнодуплексную речь, дообучение "
        "LoRA / DoRA / AdaLoRA / PiSSA, выравнивание DPO / GRPO / ADPO / RLVR и 4-битную квантизацию "
        "NVFP4 / MXFP4 / NF4 / PV-MACaQ.",
        "",
        "## 1. Таргеты `Package.swift`, охваченные Томом I",
        "",
        "| Модуль | Каталог | Файлов | Строк | Ключевая роль в Томе I |",
        "|---|---|---:|---:|---|",
    ]
    for name in vol1_mods:
        t = tmap[name]
        _, desc = TARGET_DESCRIPTIONS_RU[name]
        lines.append(
            f"| `{t.name}` | [`{t.path}`]({format_repo_target(chapter_dir, t.path, pin_commit)}) | {t.swift_files} | {t.total_loc:,} | {desc} |"
        )

    lines.extend(
        [
            "",
            "## 2. Сводная матрица верифицированных листингов Тома I",
            "",
            "| Часть | Модуль | Файл и строки | Назначение | Алгоритм |",
            "|---|---|---|---|---|",
        ]
    )
    for pnum in (1, 2):
        p = PART_BY_NUM[pnum]
        pref = f"[Часть {p.roman}]({pathlib.Path(p.chapter_rel).name})"
        for link in p.code_links:
            lines.append(
                f"| {pref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## 3. Верификационные наборы `Swift Testing` Тома I",
            "",
            "| Часть | Тестовый таргет | Файл и строки | Инвариант | Охват |",
            "|---|---|---|---|---|",
        ]
    )
    for pnum in (1, 2):
        p = PART_BY_NUM[pnum]
        pref = f"[Часть {p.roman}]({pathlib.Path(p.chapter_rel).name})"
        for link in p.test_links:
            lines.append(
                f"| {pref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## Продолжение серии и выходные данные Тома I",
            "",
            "- **Далее в серии:** [Том II. Интерпретируемость Glass-Box, модульные эксперты и хирургия весов](../vol2/README.md) — "
            "Часть III (аддитивные модели и взаимодействия Шепли), Часть IV (жизненный цикл и слияние MoE-экспертов) и "
            "Часть V (хирургия весов, аблитерация, разучивание и 4-битное воскрешение MACaQ).",
            "- **Полный каталог всех 26 таргетов `Package.swift`:** [Сводный указатель серии (Том III)](../vol3/03-master-module-and-listing-index.md).",
            f"- **Об авторе:** {BOOK_AUTHOR} — автор платформы `basalt` и цикла монографий по архитектурам, дообучению, "
            "интерпретируемости и системной оптимизации нейронных сетей на Apple Silicon.",
            "",
            f"> **Серия «{BOOK_TITLE}» · Том I** · [Серия](../README.md) · [Оглавление Тома I](README.md) · "
            "[Том II →](../vol2/README.md)",
            "",
        ]
    )
    return "\n".join(lines)


def render_vol2_appendix(
    targets: Sequence[PackageTarget],
    chapter_dir: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    vol2_mods = ("BasaltAdditive", "BasaltAdditiveMLX", "BasaltDKECore", "BasaltWSC", "BasaltCore", "BasaltInference", "BasaltServer")
    tmap = {t.name: t for t in targets}
    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}» · Том II** · Автор: {BOOK_AUTHOR} · "
        "[Серия](../README.md) · [← Часть V](03-part5-weight-surgery-abliteration.md) · "
        "[Перейти к Тому III →](../vol3/README.md)",
        "",
        "# Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и жизненный цикл экспертов",
        "",
        "Приложение систематизирует реализацию всех механизмов Тома II в `basalt`: стеклянных аддитивных моделей "
        "(28/28 семейств Монографии 3), интерфейса `Model X-Ray (Glass-Box)`, модульного жизненного цикла "
        "MoE-экспертов (`ExpertPackIO`, `TwoTierExpertSlabTier`, `FusedMoERouterKernel`, `MoERouterWeightedHessian`), "
        "хирургии весов (`EditRankOneLinear`, `SwiGLUNeuronImplantCore`, `BasaltDKECore`, `BasaltWSC`) и "
        "4-битного восстановления `MACaQFlipKernel`.",
        "",
        "## 1. Таргеты `Package.swift`, охваченные Томом II",
        "",
        "| Модуль | Каталог | Файлов | Строк | Ключевая роль в Томе II |",
        "|---|---|---:|---:|---|",
    ]
    for name in vol2_mods:
        t = tmap[name]
        _, desc = TARGET_DESCRIPTIONS_RU[name]
        lines.append(
            f"| `{t.name}` | [`{t.path}`]({format_repo_target(chapter_dir, t.path, pin_commit)}) | {t.swift_files} | {t.total_loc:,} | {desc} |"
        )

    swi_code = extract_code_lines("Sources/BasaltCore/SwiGLUNeuronImplantCore.swift", 3, 35, pin_commit)
    swi_url = format_repo_target(
        chapter_dir, "Sources/BasaltCore/SwiGLUNeuronImplantCore.swift", pin_commit, anchor="L3-L35"
    )
    lines.extend(
        [
            "",
            "## 2. Контрольный листинг Тома II: аналитическая нормировка имплантируемых SwiGLU/GeGLU-нейронов",
            "",
            f"Источник: [`Sources/BasaltCore/SwiGLUNeuronImplantCore.swift#L3-L35`]({swi_url})",
            "",
            "```swift",
            swi_code,
            "```",
            "",
            "*Нормировка `normalizedResponse(projection:gateSharpness:)` гарантирует единичный пиковый отклик "
            "имплантируемого нейрона при крутизне вентиля `k`, ограничивая коллатеральное возмущение "
            "остаточного потока при точечном редактировании SwiGLU/GeGLU-слоёв.*",
            "",
            "## 3. Сводная матрица верифицированных листингов Тома II",
            "",
            "| Часть | Модуль | Файл и строки | Назначение | Алгоритм |",
            "|---|---|---|---|---|",
        ]
    )
    for pnum in (3, 4, 5):
        p = PART_BY_NUM[pnum]
        pref = f"[Часть {p.roman}]({pathlib.Path(p.chapter_rel).name})"
        for link in p.code_links:
            lines.append(
                f"| {pref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## 4. Верификационные наборы `Swift Testing` Тома II",
            "",
            "| Часть | Тестовый таргет | Файл и строки | Инвариант | Охват |",
            "|---|---|---|---|---|",
        ]
    )
    for pnum in (3, 4, 5):
        p = PART_BY_NUM[pnum]
        pref = f"[Часть {p.roman}]({pathlib.Path(p.chapter_rel).name})"
        for link in p.test_links:
            lines.append(
                f"| {pref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## Продолжение серии и выходные данные Тома II",
            "",
            "- **Далее в серии:** [Том III. Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027](../vol3/README.md) — "
            "Часть VI (декабрьский фронтир), глубокий инженерный разбор 14 Swift 6.4 модулей `basalt` и полный сводный указатель серии.",
            f"- **Об авторе:** {BOOK_AUTHOR}.",
            "",
            f"> **Серия «{BOOK_TITLE}» · Том II** · [Серия](../README.md) · [Оглавление Тома II](README.md) · "
            "[Том III →](../vol3/README.md)",
            "",
        ]
    )
    return "\n".join(lines)


def render_vol3_engineering_deep_dive(
    targets: Sequence[PackageTarget],
    chapter_dir: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    tmap = {t.name: t for t in targets}
    core_14 = [
        "BasaltCore", "BasaltInference", "BasaltAdditive", "BasaltAdditiveMLX",
        "BasaltDKECore", "BasaltWSC", "BasaltSpeech", "BasaltEnvs",
        "BasaltSolver", "BasaltSolverMLX", "BasaltServer", "BasaltCLI",
        "BasaltAppCore", "BasaltApp",
    ]

    ex_pread = extract_code_lines("Sources/BasaltInference/ExpertPackIO.swift", 53, 90, pin_commit)
    ex_dflash = extract_code_lines("Sources/BasaltInference/DiffusionLLM/DFlash2Qwen4Drafter.swift", 8, 65, pin_commit)
    ex_tls = extract_code_lines("Sources/BasaltCore/Server/TLSServerConfig.swift", 9, 58, pin_commit)
    ex_ts = extract_code_lines("Sources/BasaltSolver/TSV3MilestoneGateCore.swift", 3, 49, pin_commit)
    ex_nnue = extract_code_lines("Sources/BasaltSolver/ChessFullThreatsEvaluator.swift", 4, 27, pin_commit)
    ex_narde = extract_code_lines("Sources/BasaltEnvs/BackgammonNardeEnv.swift", 41, 79, pin_commit)

    def cl(path: str, s: int, e: int) -> str:
        url = format_repo_target(chapter_dir, path, pin_commit, anchor=f"L{s}-L{e}")
        return f"[`{path}#L{s}-L{e}`]({url})"

    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}» · Том III** · Автор: {BOOK_AUTHOR} · "
        "[Серия](../README.md) · [← Часть VI](01-part6-frontier-2026-2027.md) · "
        "[Сводный указатель →](03-master-module-and-listing-index.md)",
        "",
        "# Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal 3.2/4 Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..DJ-22` и `TS-LAJEPA-MoE`",
        "",
        "Эта глава переводит теоретический фронтир Части VI в законченную системную инженерию на "
        "Apple Silicon. Ниже разобраны шесть несущих подсистем `basalt` с точными ссылками на исходный код "
        "Swift 6.4, шейдеры Metal 3.2/4 и верификационные инварианты.",
        "",
        "## 1. Архитектурная стратификация 14 Swift 6.4 модулей",
        "",
        "Разбиение кодовой базы на 14 ключевых модулей подчиняется строгому ациклическому графу "
        "зависимостей (проверяемому компилятором SwiftPM) и принципу **Value Core / Actor Shell**:",
        "",
        "| Слой | Модули | Строк кода | Инвариант изоляции |",
        "|---|---|---:|---|",
        f"| **1. Детерминированные ядра (Value Core)** | `BasaltCore`, `BasaltAdditive`, `BasaltDKECore`, `BasaltWSC`, `BasaltEnvs`, `BasaltSolver` | "
        f"{sum(tmap[m].total_loc for m in ('BasaltCore','BasaltAdditive','BasaltDKECore','BasaltWSC','BasaltEnvs','BasaltSolver')):,} | "
        "0 зависимостей от MLX/UI/сети; чистые `Sendable`-редьюсеры и `throws(BasaltError)` |",
        f"| **2. Вычислительные MLX/Metal-движки** | `BasaltInference`, `BasaltAdditiveMLX`, `BasaltSolverMLX`, `BasaltSpeech` | "
        f"{sum(tmap[m].total_loc for m in ('BasaltInference','BasaltAdditiveMLX','BasaltSolverMLX','BasaltSpeech')):,} | "
        "Объекты `MLXArray` не покидают актор-владелец; паритет #228 для каждого Metal-ядра |",
        f"| **3. Сервер, CLI и нативный UI** | `BasaltServer`, `BasaltCLI`, `BasaltAppCore`, `BasaltApp` | "
        f"{sum(tmap[m].total_loc for m in ('BasaltServer','BasaltCLI','BasaltAppCore','BasaltApp')):,} | "
        "Клиент `BasaltApp` общается с `BasaltServer` строго по REST/SSE; офлайн `/admin` и MCP |",
        "",
        "Подробная статистика каждого из 14 модулей (`" + "`, `".join(core_14) + "`) и вспомогательных таргетов "
        "приведена в [Сводном указателе модулей и листингов](03-master-module-and-listing-index.md).",
        "",
        "## 2. Metal 3.2/4 Roofline на Apple Silicon: преодоление стены памяти UMA",
        "",
        "На унифицированной памяти Apple Silicon (M3/M4 Pro/Max/Ultra) авторегрессионное декодирование "
        "при `batch = 1` почти всегда упирается в пропускную способность памяти (`memory-bound`), тогда как "
        "длинный `prefill` и блочное спекулятивное декодирование смещают рабочую точку к вычислительному "
        "потолку ALU/AMX (`compute-bound`). В `basalt` это контролируется в реальном времени через "
        f"`/v1/telemetry/frontier` ({cl('Sources/BasaltServer/REST/XrayController.swift', 1, 95)}) и стенд "
        f"`PerformanceBenchmark` ({cl('Sources/PerformanceBenchmark/MetalKernelBenchCommand.swift', 1, 80)}):",
        "",
        f"- **Слитая маршрутизация MoE в регистрах SIMD:** {cl('Sources/BasaltInference/FusedMoERouterKernel.swift', 14, 219)} "
        "устраняет 3–4 лишних прохода по глобальной памяти UMA (softmax → argSort → gather → renormalize), "
        "удерживая логиты до 1024 экспертов в регистрах одной 32-поточной SIMD-группы.",
        f"- **Широкие головы внимания (`D = 512`) и NSA/DSA:** {cl('Sources/BasaltInference/FlashAttentionD512Metal.swift', 1, 95)}, "
        f"{cl('Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift', 5, 93)} и "
        f"{cl('Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift', 5, 80)} реализуют тайлинг "
        "в `threadgroup memory` и субквадратичный отбор блоков для контекстов 64K–256K токенов.",
        f"- **4-битное восстановление кодов на GPU:** {cl('Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift', 4, 120)} "
        "выполняет дискретный покоординатный спуск по гессиану прямо в Metal с редукцией через `simd_shuffle_down`.",
        "",
        "## 3. Потоковая выгрузка экспертов MoE через `pread64` и PLE SSD",
        "",
        "Для запуска крупных разреженных моделей (например, `Qwen4-35B-A3B` и 100B+ MoE) на машинах с 24–64 ГБ "
        "UMA без системного свопа `basalt` использует двухуровневую арену экспертов с выравниванием на страницу "
        "Apple Silicon (`16_384` байт) и прямым позиционным чтением `pread64` без блокировки файлового указателя:",
        "",
        f"- Планировщик и политика выгрузки: {cl('Sources/BasaltCore/ExpertArenaPlanner.swift', 1, 95)} и "
        f"{cl('Sources/BasaltCore/MoESlabOffloadPolicy.swift', 1, 95)}.",
        f"- Двухуровневый кэш горячих слэбов + пакетный prefill: {cl('Sources/BasaltInference/ExpertStreaming/TwoTierExpertSlabTier.swift', 1, 95)} "
        f"и {cl('Sources/BasaltInference/ExpertStreaming/ExpertStreamingPrefillFastPath.swift', 1, 95)}.",
        f"- Послойные эмбеддинги PLE и потоковый `SwitchLinear` MACaQ: {cl('Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift', 1, 95)} "
        f"и {cl('Sources/BasaltInference/ExpertStreaming/MACaQStreamedSwitchLinear.swift', 1, 95)}.",
        f"- Регрессионный тест паритета (#1333): {cl('Tests/BasaltTests/MoEPreadOffload1333Tests.swift', 1, 95)}.",
        "",
        "### Листинг III.1. Упаковщик `model.experts` с выравниванием 16 КБ и `UniqueArray<OwnedFileDescriptor>` (`ExpertPackIO.swift`)",
        "",
        f"Источник: {cl('Sources/BasaltInference/ExpertPackIO.swift', 53, 90)}",
        "",
        "```swift",
        ex_pread,
        "```",
        "",
        "*Обратите внимание на строгий контроль порога оперативной памяти (`skipAt96GBPlus`), резерва свободного места "
        "на диске (`10 GB`) и детерминированное управление дескрипторами через Swift 6.4 `UniqueArray<OwnedFileDescriptor>`.*",
        "",
        "## 4. `DFlash2` блочное спекулятивное декодирование и `Affine4/8` KV-кэш",
        "",
        "Совмещение диффузионного драфтера `DFlash2` (`blockSize = 16`) с трёхсегментным аффинно-квантованным "
        "KV-кэшем (`sink` в FP16 + квантованное тело `affine4/8` + горячий хвост `tail`) одновременно решает "
        "обе главные проблемы длинного контекста: **скорость генерации токенов** (за счёт параллельной верификации "
        "блока черновиков) и **объём памяти KV** (сжатие 4–8× с распаковкой прямо в регистрах Metal-ядра):",
        "",
        f"- Кэш и fused Metal-ядро: {cl('Sources/BasaltInference/KV/AffineTensorOpsKVCache.swift', 1, 95)} и "
        f"{cl('Sources/BasaltInference/KV/AffineTensorOpsKVMetal.swift', 33, 420)}.",
        f"- Тест граничных переходов сегментов: {cl('Tests/BasaltTests/KVDFlashBoundary1334BTests.swift', 1, 95)}.",
        "",
        "### Листинг III.2. Конфигурация блочного диффузионного драфтера `DFlash2Config` для Qwen4-35B-A3B (`DFlash2Qwen4Drafter.swift`)",
        "",
        f"Источник: {cl('Sources/BasaltInference/DiffusionLLM/DFlash2Qwen4Drafter.swift', 8, 65)}",
        "",
        "```swift",
        ex_dflash,
        "```",
        "",
        "## 5. Серверная устойчивость, TLS и антирегрессионный протокол `DJ-1..DJ-22`",
        "",
        "Эксплуатационная надёжность `basalt` закреплена автоматизированным журналом дефектов "
        f"[`scripts/defect_journal.swift`]({format_repo_target(chapter_dir, 'scripts/defect_journal.swift', pin_commit, anchor='L1-L90')}), "
        "кодифицирующим 22 класса инженерных инвариантов (`DJ-1..DJ-22`), проверяемых на каждом коммите:",
        "",
        "| Группа правил | Диапазон | Защищаемый класс отказов в `basalt` |",
        "|---|---|---|",
        "| **Квантизация и форматы** | `DJ-1`–`DJ-4` | Матрица форматов (`affine`/`mxfp4`/`nvfp4`/`nf4`/`macaq`), запрет дублирования веток режимов, единый контракт `#546` (CLI/REST/MCP/SwiftUI). |",
        "| **Численная и потоковая безопасность** | `DJ-5`–`DJ-8` | Step-0 инициализация, NaN-устойчивость FP16/BF16, epoch-проверки после `await` (#300), отказ от `Task.sleep`, Unicode-безопасное срезание строк. |",
        "| **Процессы, GPU-блокировки и fail-closed** | `DJ-9`–`DJ-13` | Отсутствие зависаний на 64 КБ `Pipe()`, каноническая директория GPU-lock, fail-closed шлюзы, `invalidateCompiledTraces()` после подмены весов, запрет `Mirror`-кастов замыканий. |",
        "| **Безопасность парсеров, ФС и песочниц** | `DJ-14`–`DJ-16` | Изоляция окружения `Process()`, лимиты глубины JSON/GraphQL, `O_NOFOLLOW | O_NONBLOCK` при открытии файлов, pre-decode лимиты изображений и EXIF. |",
        "| **Модельные зонды, приватность и Metal 4** | `DJ-17`–`DJ-22` | Изоляция `@ParameterInfo`, `withBasaltForwardProbe`, zero-reciprocal E8M0, `no-store` приватность, 2-secret изоляция KV между запросами, защита от IOGPU panic, 64-битные смещения MoE и `metalfe` NAX canary. |",
        "",
        "### Листинг III.3. Конфигурация TLS 1.3 / mTLS и fail-closed контроль прав приватного ключа (`TLSServerConfig.swift`)",
        "",
        f"Источник: {cl('Sources/BasaltCore/Server/TLSServerConfig.swift', 9, 58)}",
        "",
        "```swift",
        ex_tls,
        "```",
        "",
        "## 6. Нейросимволический решатель `TS-LAJEPA-MoE`: Шахматы, Международные шашки и Длинные нарды",
        "",
        "Помимо языковых и мультимодальных моделей, `basalt` включает полноценный нейросимволический стек "
        "для дискретного планирования и стохастических игр — связку `BasaltEnvs` → `BasaltSolver` → "
        "`BasaltSolverMLX` → `BasaltArena`. Универсальная система вех `TS Solver v3` (достигшая 95.00% "
        "мастерства по 7 бакетам `ckpt-95`, #1278) объединяет:",
        "",
        f"- **7 доменных бакетов и строгий аудит вех `TS-LAJEPA-MoE`:** {cl('Sources/BasaltSolver/TSV3MilestoneGateCore.swift', 3, 80)} "
        f"и {cl('Sources/BasaltSolver/TSV3ScaleAndReplayCore.swift', 1, 90)}.",
        f"- **Шахматы и Chess960 (NNUE FullThreats + глубокий поиск):** {cl('Sources/BasaltEnvs/Chess+Moves.swift', 1, 95)}, "
        f"{cl('Sources/BasaltSolver/ChessFullThreatsEvaluator.swift', 1, 95)} и {cl('Sources/BasaltSolver/ChessDeepSearch.swift', 1, 95)}.",
        f"- **Международные шашки 100 и Длинные нарды (стохастический Expectiminimax + реплеи):** "
        f"{cl('Sources/BasaltEnvs/Checkers.swift', 1, 95)}, {cl('Sources/BasaltEnvs/BackgammonNardeEnv.swift', 1, 95)} "
        f"и {cl('Sources/BasaltSolver/BackgammonDeepSearch.swift', 1, 95)}.",
        f"- **Сферические банки E-Means и пакетная оценка MLX:** {cl('Sources/BasaltSolverMLX/SolverArchitecture.swift', 1, 95)} "
        f"и {cl('Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift', 1, 95)}.",
        "",
        "### Листинг III.4. Таксономия 7 доменов и строгий гейт вех TS Solver v3 (`TSV3MilestoneGateCore.swift`)",
        "",
        f"Источник: {cl('Sources/BasaltSolver/TSV3MilestoneGateCore.swift', 3, 49)}",
        "",
        "```swift",
        ex_ts,
        "```",
        "",
        "### Листинг III.5. Целочисленные активации NNUE (`CReLU`/`SCReLU`) и стохастическое пространство костей длинных нард",
        "",
        f"Источники: {cl('Sources/BasaltSolver/ChessFullThreatsEvaluator.swift', 4, 27)} и "
        f"{cl('Sources/BasaltEnvs/BackgammonNardeEnv.swift', 41, 79)}",
        "",
        "```swift",
        ex_nnue,
        "",
        ex_narde,
        "```",
        "",
        f"> **Серия «{BOOK_TITLE}» · Том III** · [Серия](../README.md) · [← Часть VI](01-part6-frontier-2026-2027.md) · "
        "[Сводный указатель серии →](03-master-module-and-listing-index.md)",
        "",
    ]
    return "\n".join(lines)


def render_master_index(
    targets: Sequence[PackageTarget],
    chapter_dir: pathlib.Path,
    book_root: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    total_files = sum(t.swift_files for t in targets)
    total_loc = sum(t.total_loc for t in targets)
    pkg_url = format_repo_target(chapter_dir, "Package.swift", pin_commit, anchor="L1-L286")
    builder_url = format_repo_target(chapter_dir, "scripts/build_book_ru.py", pin_commit, anchor="L1-L75")
    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}» · Том III** · Автор: {BOOK_AUTHOR} · "
        "[Серия](../README.md) · [← Инженерный разбор 14 модулей](02-basalt-engineering-deep-dive.md) · "
        "[Оглавление Тома III](README.md)",
        "",
        "# Полный сводный указатель модулей, листингов кода и тестов `basalt` (Тома I–III)",
        "",
        f"Этот указатель автоматически строится напрямую из [`Package.swift`]({pkg_url}) "
        f"компилятором [`scripts/build_book_ru.py`]({builder_url}) "
        "и проверяется строгим валидатором на существование каждого файла и каждого диапазона `#Lstart-Lend`.",
        "",
        f"- **Всего таргетов в `Package.swift`:** {len(targets)}",
        f"- **Всего `.swift`-файлов:** {total_files:,}",
        f"- **Всего строк Swift-кода:** {total_loc:,}",
        *(
            [f"- **Зафиксированный коммит исходного кода:** [`{pin_commit}`]({GITHUB_REPO_URL}/tree/{pin_commit})"]
            if pin_commit
            else []
        ),
        "",
        "## 1. Полный каталог всех 26 таргетов `Package.swift`",
        "",
        "| Таргет | Тип | Каталог | Файлов | Строк | Тома серии | Основные зависимости | Назначение |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for t in targets:
        vol_label, desc = TARGET_DESCRIPTIONS_RU.get(t.name, ("Тома I–III", "Вспомогательный таргет `basalt`."))
        deps_str = ", ".join(f"`{d}`" for d in t.dependencies[:6]) or "—"
        if len(t.dependencies) > 6:
            deps_str += f" (+{len(t.dependencies) - 6})"
        dir_link = f"[`{t.path}`]({format_repo_target(chapter_dir, t.path, pin_commit)})"
        lines.append(
            f"| `{t.name}` | `{t.kind}` | {dir_link} | {t.swift_files} | {t.total_loc:,} | "
            f"{vol_label} | {deps_str} | {desc} |"
        )

    lines.extend(
        [
            "",
            "## 2. Сводный реестр верифицированных исходных листингов (Части I–VI)",
            "",
            "| Том / Часть | Модуль | Верифицированный файл и строки | Назначение | Алгоритм / тема |",
            "|---|---|---|---|---|",
        ]
    )
    for part in PARTS:
        rel_part = rel_between_book_files("vol3/03-master-module-and-listing-index.md", part.chapter_rel, book_root)
        part_ref = f"[Том {VOLUMES[part.volume - 1].roman} · Часть {part.roman}]({rel_part})"
        for link in part.code_links:
            lines.append(
                f"| {part_ref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## 3. Сводный реестр верификационных наборов `Swift Testing`",
            "",
            "| Том / Часть | Тестовый таргет | Верифицированный файл и строки | Инвариант | Охват |",
            "|---|---|---|---|---|",
        ]
    )
    for part in PARTS:
        rel_part = rel_between_book_files("vol3/03-master-module-and-listing-index.md", part.chapter_rel, book_root)
        part_ref = f"[Том {VOLUMES[part.volume - 1].roman} · Часть {part.roman}]({rel_part})"
        for link in part.test_links:
            lines.append(
                f"| {part_ref} | `{link.module}` | {format_code_link(link, chapter_dir, pin_commit)} | {link.role_ru} | {link.algorithm_ru} |"
            )

    lines.extend(
        [
            "",
            "## 4. Реестр встроенных флагманских листингов серии",
            "",
            "| Том / Часть | Заголовок листинга | Язык | Прямая ссылка на исходник |",
            "|---|---|---|---|",
        ]
    )
    for part in PARTS:
        rel_part = rel_between_book_files("vol3/03-master-module-and-listing-index.md", part.chapter_rel, book_root)
        part_ref = f"[Том {VOLUMES[part.volume - 1].roman} · Часть {part.roman}]({rel_part})"
        for ex in part.excerpts:
            ex_url = format_repo_target(chapter_dir, ex.path, pin_commit, anchor=f"L{ex.start_line}-L{ex.end_line}")
            lines.append(
                f"| {part_ref} | {ex.title_ru} | `{ex.language}` | "
                f"[`{ex.path}#L{ex.start_line}-L{ex.end_line}`]({ex_url}) |"
            )

    lines.extend(
        [
            "",
            "## Выходные данные серии (Colophon)",
            "",
            f"- **Серия:** «{BOOK_TITLE}» (в 3 томах, Amazon KDP `6\" × 9\"` & EPUB3)",
            f"- **Автор:** {BOOK_AUTHOR}",
            *(
                [f"- **Зафиксированный коммит кода (`goodmai/basalt`):** [`{pin_commit}`]({GITHUB_REPO_URL}/tree/{pin_commit})"]
                if pin_commit
                else []
            ),
            "- **Лицензия:** текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), листинги кода — MIT",
            "- **Платформа верификации:** Apple Silicon, Swift 6.4 (`strict concurrency .v6`), MLX-Swift, Metal 3.2/4",
            "",
            f"> **Серия «{BOOK_TITLE}» · Том III** · [Серия](../README.md) · [Том I](../vol1/README.md) · [Том II](../vol2/README.md)",
            "",
        ]
    )
    return "\n".join(lines)


def render_volume_readme(
    vol: VolumeSpec,
    vol_stats: Dict[str, int],
    kdp: Dict[str, object],
    chapter_stats: Dict[str, Dict[str, int]],
    book_root: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    vol_dir = book_root / vol.slug
    prev_vol = f"[← Том {VOLUMES[vol.number - 2].roman}](../{VOLUMES[vol.number - 2].slug}/README.md)" if vol.number > 1 else "[← Хаб серии](../README.md)"
    next_vol = f"[Том {VOLUMES[vol.number].roman} →](../{VOLUMES[vol.number].slug}/README.md)" if vol.number < len(VOLUMES) else "[Сводный указатель серии](03-master-module-and-listing-index.md)"

    lines: List[str] = [
        f"> **Серия «{BOOK_TITLE}»** · {prev_vol} · [Хаб серии](../README.md) · {next_vol}",
        "",
        f"# {vol.title_ru}",
        "",
        f"*{vol.subtitle_ru}*",
        "",
        f"**Автор:** {BOOK_AUTHOR}  ",
        f"**Том:** {vol.roman} из 3 · **Формат печати:** Amazon KDP `6\" × 9\"` (152.4 × 228.6 мм) + EPUB3  ",
        *(
            [f"**Зафиксированный коммит кода:** [`{pin_commit}`]({GITHUB_REPO_URL}/tree/{pin_commit})  "]
            if pin_commit
            else []
        ),
        f"**Оценка объёма (6\"×9\"):** ~{kdp['estimated_pages_6x9']} стр. ({vol_stats['words']:,} слов, {vol_stats['images']} формульных изображений)  ",
        f"**Толщина корешка (KDP):** белая бумага `55 lb` — **{kdp['spine_white_in']} in** ({kdp['spine_white_mm']} мм) · кремовая `55 lb` — **{kdp['spine_cream_in']} in** ({kdp['spine_cream_mm']} мм)  ",
        f"**Размер полной обложки с вылетами (белая бумага):** `{kdp['cover_wrap_white_in']} in`  ",
        f"**ISBN (Paperback 6\"×9\"):** `978-X-XXXX-XXXX-X` *(резерв под выпуск KDP)*  ",
        f"**ISBN / ASIN (Kindle EPUB3):** `B0XXXXXXXX` *(резерв под выпуск KDP)*  ",
        "**Copyright:** © 2026–2027 Алексей Боклаг (Aleksei Boklag). Текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); листинги кода `basalt` — MIT.",
        "",
        "---",
        "",
        f"## Оглавление Тома {vol.roman}",
        "",
        "| Раздел | Файл главы | Слов | Строк | Формул |",
        "|---|---|---:|---:|---:|",
    ]
    chapter_titles: Dict[str, str] = {
        "vol1/00-series-preface.md": "Предисловие к серии и сквозная архитектура 14 модулей `basalt`",
        "vol1/01-part1-architectures-1958-2027.md": "Часть I. Архитектуры, механизмы и алгоритмы обучения (1958–2027)",
        "vol1/02-part2-finetuning-2018-2027.md": "Часть II. Методы дообучения и выравнивания нейросетей (2018–2027)",
        "vol1/03-appendix-vol1-modules-and-listings.md": "Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры",
        "vol2/01-part3-interpretability-additive.md": "Часть III. Интерпретируемость: взаимодействия признаков и аддитивные модели (2006–2027)",
        "vol2/02-part4-moe-merging-lifecycle.md": "Часть IV. Модульная MoE-архитектура, слияние, пересадка и жизненный цикл экспертов (2024–2027)",
        "vol2/03-part5-weight-surgery-abliteration.md": "Часть V. Хирургия пространства весов, аблитерация, разучивание и 4-битное воскрешение (2024–2027)",
        "vol2/04-appendix-vol2-modules-and-listings.md": "Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и MoE",
        "vol3/01-part6-frontier-2026-2027.md": "Часть VI. Декабрьский фронтир 2026–2027: субкубический prefill, разреженное внимание, KV-защита и MoE",
        "vol3/02-basalt-engineering-deep-dive.md": "Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..22`, `TS-LAJEPA-MoE`",
        "vol3/03-master-module-and-listing-index.md": "Полный сводный указатель всех 26 таргетов `Package.swift`, листингов кода и тестов",
    }
    for ch_rel in vol.ordered_chapters:
        st = chapter_stats[ch_rel]
        fname = pathlib.Path(ch_rel).name
        lines.append(
            f"| {chapter_titles[ch_rel]} | [`{fname}`]({fname}) | {st['words']:,} | {st['lines']:,} | {st['images']} |"
        )

    builder_url = format_repo_target(vol_dir, "scripts/build_book_ru.py", pin_commit, anchor="L1-L75")
    lines.extend(
        [
            "",
            "## Технические параметры печати Amazon KDP (`6\" × 9\"`)",
            "",
            f"- **Обрезной формат (Trim):** `6.0 × 9.0 in` (152.4 × 228.6 мм), вылеты под обрез (bleed): `{kdp['bleed_in']} in`.",
            f"- **Поля разворота:** внутреннее (gutter) `{kdp['inner_gutter_in']} in`, внешнее `{kdp['outer_margin_in']} in`, верх/низ `{kdp['top_margin_in']} in`.",
            "- **Ключевые Swift-модули тома:** " + ", ".join(f"`{m}`" for m in vol.key_modules) + ".",
            f"- **Экспорт тома в KDP EPUB3 / Print PDF:** `python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai` "
            f"(см. [`scripts/build_book_ru.py`]({builder_url})).",
            "",
            f"> **Серия «{BOOK_TITLE}»** · {prev_vol} · [Хаб серии](../README.md) · {next_vol}",
            "",
        ]
    )
    return "\n".join(lines)


def render_series_readme(
    vol_metrics: Dict[int, Dict[str, int]],
    vol_kdp: Dict[int, Dict[str, object]],
    targets: Sequence[PackageTarget],
    book_root: pathlib.Path,
    pin_commit: Optional[str] = None,
) -> str:
    total_words = sum(m["words"] for m in vol_metrics.values())
    total_lines = sum(m["lines"] for m in vol_metrics.values())
    total_imgs = sum(m["images"] for m in vol_metrics.values())
    total_pages = sum(int(k["estimated_pages_6x9"]) for k in vol_kdp.values())
    total_code_links = sum(len(p.code_links) + len(p.test_links) for p in PARTS)
    monograph_readme_url = format_repo_target(book_root, "docs/monograph/README.md", pin_commit)
    pkg_url = format_repo_target(book_root, "Package.swift", pin_commit, anchor="L1-L286")

    lines: List[str] = [
        f"# {BOOK_TITLE} — Серия в 3 томах (Amazon KDP `6\" × 9\"` & EPUB3)",
        "",
        f"**Автор:** {BOOK_AUTHOR}  ",
        "**Формат серии:** 3 самостоятельных тома для печати Amazon KDP (`6\" × 9\"`, 152.4 × 228.6 мм), Kindle EPUB3, Leanpub и ЛитРес  ",
        "**Инженерная платформа:** `basalt` — Swift 6.4 (`strict concurrency .v6`), MLX-Swift, Metal 3.2/4, macOS 27  ",
        *(
            [f"**Зафиксированный коммит кода:** [`{pin_commit}`]({GITHUB_REPO_URL}/tree/{pin_commit}) *(все ссылки на исходный код и `#Lstart-Lend` неизменяемы)*  "]
            if pin_commit
            else []
        ),
        "**Лицензия:** текст — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), листинги кода — MIT",
        "",
        "---",
        "",
        "## Концепция трёхтомного издания",
        "",
        "**«Эволюция ИИ»** объединяет без сокращений все шесть русскоязычных монографий из "
        f"[`docs/monograph/`]({monograph_readme_url}) и добавляет сквозной "
        "инженерный разбор 14 ключевых Swift 6.4 модулей **`basalt`**, превращая почти 70 лет математической "
        "теории (1958–2027) в воспроизводимую трёхтомную инженерную серию с автоматически проверяемыми "
        "ссылками на реальный код и тесты `Swift Testing`.",
        "",
        f"- **Суммарный объём 3 томов:** ~{total_words:,} слов · {total_lines:,} строк · {total_imgs} формульных изображений · **~{total_pages} печ. стр. KDP `6\"×9\"`**",
        f"- **Курируемых верифицированных ссылок на `Sources/` и `Tests/`:** {total_code_links} (плюс все ссылки Приложений В исходных монографий)",
        f"- **Полный охват репозитория:** все {len(targets)} таргетов [`Package.swift`]({pkg_url})",
        "- **Гарантия целостности:** `python3 scripts/build_book_ru.py --build --verify` проверяет 100% пермалинков к зафиксированному коммиту (`git cat-file`), относительных ссылок, формульных изображений и диапазонов `#Lstart-Lend`.",
        "",
        "## Каталог томов и спецификация Amazon KDP (`6\" × 9\"`)",
        "",
        "| Том | Название и состав | Слов | Формул | Оценка стр. (`6\"×9\"`) | Корешок KDP (бел. / крем.) | Поля (gutter) |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for v in VOLUMES:
        m = vol_metrics[v.number]
        k = vol_kdp[v.number]
        lines.append(
            f"| **[Том {v.roman}]({v.slug}/README.md)** | **{v.title_ru}**<br>{v.scope_ru} | "
            f"{m['words']:,} | {m['images']} | ~{k['estimated_pages_6x9']} стр. | "
            f"`{k['spine_white_in']} in` ({k['spine_white_mm']} мм) / `{k['spine_cream_in']} in` | "
            f"`{k['inner_gutter_in']} in` |"
        )

    lines.extend(
        [
            "",
            "## Полная структура глав серии",
            "",
            "### [Том I: Архитектуры и дообучение нейронных сетей (1958–2027)](vol1/README.md)",
            "- [Предисловие к серии и сквозная архитектура 14 модулей `basalt`](vol1/00-series-preface.md)",
            "- [Часть I. Эволюция архитектур, механизмов и алгоритмов обучения (1958–2027)](vol1/01-part1-architectures-1958-2027.md)",
            "- [Часть II. Хронологическая эволюция методов дообучения и выравнивания (2018–2027)](vol1/02-part2-finetuning-2018-2027.md)",
            "- [Приложение Тома I. Модули `BasaltCore`, `BasaltInference`, `BasaltSpeech`, квантизация и адаптеры](vol1/03-appendix-vol1-modules-and-listings.md)",
            "",
            "### [Том II: Интерпретируемость Glass-Box, модульные эксперты и хирургия весов](vol2/README.md)",
            "- [Часть III. Интерпретируемость через взаимодействия признаков и аддитивные модели (2006–2027)](vol2/01-part3-interpretability-additive.md)",
            "- [Часть IV. Модульная MoE-архитектура, слияние, пересадка и жизненный цикл экспертов (2024–2027)](vol2/02-part4-moe-merging-lifecycle.md)",
            "- [Часть V. Хирургия пространства весов, аблитерация, разучивание и 4-битное воскрешение (2024–2027)](vol2/03-part5-weight-surgery-abliteration.md)",
            "- [Приложение Тома II. `BasaltAdditive`, `BasaltAdditiveMLX`, `Model X-Ray`, `SwiGLUNeuronImplant` и MoE](vol2/04-appendix-vol2-modules-and-listings.md)",
            "",
            "### [Том III: Системы инференса на Apple Silicon, Metal-ядра и фронтир 2026–2027](vol3/README.md)",
            "- [Часть VI. Декабрьский фронтир 2026–2027: субкубический prefill, разреженное внимание, KV-защита и MoE](vol3/01-part6-frontier-2026-2027.md)",
            "- [Инженерный разбор 14 Swift 6.4 модулей `basalt`: Metal Roofline, `pread64` MoE, `DFlash2`/`Affine` KV, `DJ-1..DJ-22`, `TS-LAJEPA-MoE`](vol3/02-basalt-engineering-deep-dive.md)",
            "- [Полный сводный указатель всех 26 таргетов `Package.swift`, листингов кода и тестов](vol3/03-master-module-and-listing-index.md)",
            "",
            "## Архитектура трёхтомника и отображение на модули `basalt`",
            "",
            "```mermaid",
            "flowchart LR",
            '    V1["Том I: Архитектуры 1958-2027 и Дообучение"]',
            '    V2["Том II: Glass-Box XAI, Модульные MoE и Хирургия весов"]',
            '    V3["Том III: Apple Silicon, Metal 3.2/4 и Фронтир 2026-2027"]',
            "",
            '    M1["BasaltCore + BasaltSpeech + BasaltHarness"]',
            '    M2["BasaltAdditive + BasaltAdditiveMLX"]',
            '    M3["BasaltDKECore + BasaltWSC"]',
            '    M4["BasaltInference (MLX + Metal 3.2/4)"]',
            '    M5["BasaltServer + BasaltCLI + BasaltApp"]',
            '    M6["BasaltEnvs + BasaltSolver + BasaltSolverMLX"]',
            "",
            "    V1 --> M1",
            "    V1 --> M4",
            "    V1 --> M5",
            "    V2 --> M2",
            "    V2 --> M3",
            "    V2 --> M4",
            "    V2 --> M5",
            "    V3 --> M4",
            "    V3 --> M5",
            "    V3 --> M6",
            "```",
            "",
            "## Матрица международной дистрибуции (Amazon KDP / Leanpub / ЛитРес)",
            "",
            "Компилятор `scripts/build_book_ru.py` поддерживает флаг `--lang <code>` для сборки изданий на "
            "12 языках (`ru, en, de, es, pt, fr, ja, ko, zh, id, ar, sw`) из корпуса `docs/monograph/*.<lang>.md`:",
            "",
            "| Язык (`--lang`) | Площадки дистрибуции | Статус монографий в дереве | Команда KDP-экспорта |",
            "|---|---|---|---|",
        ]
    )

    priority_langs = ("ru", "en", "de", "es", "pt", "fr", "ja", "zh", "ko", "id", "ar", "sw")
    for code in priority_langs:
        available = sum(1 for p in PARTS if (MONOGRAPH_DIR / f"{p.source_stem}.{code}.md").exists())
        status_str = f"{available} / {len(PARTS)} монографий (авто-фолбэк на `ru` для остальных)" if available < len(PARTS) else f"**{available} / {len(PARTS)} (100% готово)**"
        meta = LANG_META[code]
        lines.append(
            f"| `{code}` ({meta['series_title']}) | {meta['kdp_channel']} | {status_str} | "
            f"`python3 scripts/build_book_ru.py --lang {code} --kdp-export --out-dir /tmp/kdp-{code}` |"
        )

    lines.extend(
        [
            "",
            "## Сборка, строгая проверка ссылок и экспорт в Amazon KDP (EPUB3 + Print PDF `6\"×9\"`)",
            "",
            "```bash",
            "# 1. Пересобрать все 3 тома в docs/book/evolution-of-ai/ и проверить 100% ссылок и изображений",
            "python3 scripts/build_book_ru.py --build --verify",
            "",
            "# 2. Сформировать готовый KDP-пакет (vol1.md, vol2.md, vol3.md, kdp-metadata.yaml, build_kdp.sh)",
            "python3 scripts/build_book_ru.py --kdp-export --out-dir /tmp/kdp-evolution-of-ai",
            "",
            "# 3. Собрать KDP-пакет на английском / немецком / испанском / японском (для Amazon KDP)",
            "python3 scripts/build_book_ru.py --lang en --kdp-export --out-dir /tmp/kdp-evolution-of-ai-en",
            "",
            "# 4. Скомпилировать 3 тома в EPUB3 и печатные PDF 6\"×9\" через pandoc + xelatex",
            "bash /tmp/kdp-evolution-of-ai/build_kdp.sh",
            "```",
            "",
            f"Компилятор и валидатор: [`scripts/build_book_ru.py`]({format_repo_target(book_root, 'scripts/build_book_ru.py', pin_commit, anchor='L1-L75')}).",
            "",
        ]
    )
    return "\n".join(lines)


def build_book(
    lang: str = "ru",
    book_root: pathlib.Path = BOOK_DIR,
    pin_commit: Optional[str] = None,
) -> Dict[str, object]:
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language '{lang}'. Supported: {', '.join(SUPPORTED_LANGS)}")

    book_root.mkdir(parents=True, exist_ok=True)
    for v in VOLUMES:
        (book_root / v.slug).mkdir(parents=True, exist_ok=True)

    targets = parse_package_targets()
    chapter_stats: Dict[str, Dict[str, int]] = {}
    fallback_parts: List[int] = []

    preface_rel = "vol1/00-series-preface.md"
    preface_path = book_root / preface_rel
    preface_txt = render_series_preface(targets, preface_path.parent, pin_commit)
    preface_path.write_text(preface_txt, encoding="utf-8")
    chapter_stats[preface_rel] = count_markdown_structures(preface_txt)

    for part in PARTS:
        src_path, used_fallback = resolve_monograph_source(part.source_stem, lang)
        if used_fallback:
            fallback_parts.append(part.number)
        out_path = book_root / part.chapter_rel
        raw_monograph = src_path.read_text(encoding="utf-8")
        rebased = rebase_monograph_text(raw_monograph, out_path.parent, book_root, lang, pin_commit)
        opening = render_opening_code_map(part, out_path.parent, book_root, src_path, used_fallback, lang, pin_commit)
        closing = render_closing_code_map(part, out_path.parent, book_root, pin_commit)
        chapter_txt = opening + rebased.rstrip("\n") + "\n" + closing
        out_path.write_text(chapter_txt, encoding="utf-8")
        chapter_stats[part.chapter_rel] = count_markdown_structures(chapter_txt)

    vol1_app_rel = "vol1/03-appendix-vol1-modules-and-listings.md"
    vol1_app_path = book_root / vol1_app_rel
    vol1_app_txt = render_vol1_appendix(targets, vol1_app_path.parent, pin_commit)
    vol1_app_path.write_text(vol1_app_txt, encoding="utf-8")
    chapter_stats[vol1_app_rel] = count_markdown_structures(vol1_app_txt)

    vol2_app_rel = "vol2/04-appendix-vol2-modules-and-listings.md"
    vol2_app_path = book_root / vol2_app_rel
    vol2_app_txt = render_vol2_appendix(targets, vol2_app_path.parent, pin_commit)
    vol2_app_path.write_text(vol2_app_txt, encoding="utf-8")
    chapter_stats[vol2_app_rel] = count_markdown_structures(vol2_app_txt)

    vol3_deep_rel = "vol3/02-basalt-engineering-deep-dive.md"
    vol3_deep_path = book_root / vol3_deep_rel
    vol3_deep_txt = render_vol3_engineering_deep_dive(targets, vol3_deep_path.parent, pin_commit)
    vol3_deep_path.write_text(vol3_deep_txt, encoding="utf-8")
    chapter_stats[vol3_deep_rel] = count_markdown_structures(vol3_deep_txt)

    vol3_idx_rel = "vol3/03-master-module-and-listing-index.md"
    vol3_idx_path = book_root / vol3_idx_rel
    vol3_idx_txt = render_master_index(targets, vol3_idx_path.parent, book_root, pin_commit)
    vol3_idx_path.write_text(vol3_idx_txt, encoding="utf-8")
    chapter_stats[vol3_idx_rel] = count_markdown_structures(vol3_idx_txt)

    vol_metrics: Dict[int, Dict[str, int]] = {}
    vol_kdp: Dict[int, Dict[str, object]] = {}
    for vol in VOLUMES:
        agg = {
            "words": sum(chapter_stats[c]["words"] for c in vol.ordered_chapters),
            "chars": sum(chapter_stats[c]["chars"] for c in vol.ordered_chapters),
            "lines": sum(chapter_stats[c]["lines"] for c in vol.ordered_chapters),
            "images": sum(chapter_stats[c]["images"] for c in vol.ordered_chapters),
            "code_blocks": sum(chapter_stats[c]["code_blocks"] for c in vol.ordered_chapters),
            "tables": sum(chapter_stats[c]["tables"] for c in vol.ordered_chapters),
        }
        kdp = estimate_kdp_metrics(agg["words"], agg["images"], agg["code_blocks"], agg["tables"])
        vol_metrics[vol.number] = agg
        vol_kdp[vol.number] = kdp
        vol_readme_txt = render_volume_readme(vol, agg, kdp, chapter_stats, book_root, pin_commit)
        (book_root / vol.slug / "README.md").write_text(vol_readme_txt, encoding="utf-8")

    series_readme_txt = render_series_readme(vol_metrics, vol_kdp, targets, book_root, pin_commit)
    (book_root / "README.md").write_text(series_readme_txt, encoding="utf-8")

    return {
        "lang": lang,
        "pin_commit": pin_commit,
        "volumes": len(VOLUMES),
        "files": len(chapter_stats) + len(VOLUMES) + 1,
        "targets": len(targets),
        "fallback_parts": fallback_parts,
        "vol_metrics": vol_metrics,
        "vol_kdp": vol_kdp,
    }


def rebase_for_export(
    text: str,
    src_file: pathlib.Path,
    out_dir: pathlib.Path,
    internal_anchors: Dict[pathlib.Path, str],
) -> str:
    out_lines: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        m = FENCE_RE.match(line)
        if m:
            tok = m.group(2)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                out_lines.append(line)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and line.strip() == tok:
                in_fence = False
                fence_char = ""
                fence_len = 0
                out_lines.append(line)
                continue
        if in_fence:
            out_lines.append(line)
            continue

        def _repl(match: re.Match[str]) -> str:
            if match.group("link") is None:
                return match.group(0)
            bang = match.group("bang")
            label = match.group("label")
            target = match.group("target")
            title_part = match.group("title") or ""
            if target.startswith(("http://", "https://", "mailto:", "#")):
                return match.group(0)
            if "#" in target:
                path_part, anchor = target.split("#", 1)
            else:
                path_part, anchor = target, ""
            abs_target = (src_file.parent / path_part).resolve()
            if not bang and abs_target in internal_anchors:
                return f"[{label}]({internal_anchors[abs_target]}{title_part})"
            rel = os.path.relpath(abs_target, start=out_dir.resolve()).replace(os.sep, "/")
            new_t = f"{rel}#{anchor}" if anchor else rel
            return f"{bang}[{label}]({new_t}{title_part})"

        out_lines.append(LINE_TOKEN_RE.sub(_repl, line))
    return "\n".join(out_lines)


def kdp_yaml_frontmatter(
    vol: VolumeSpec,
    lang: str,
    kdp: Dict[str, object],
    pin_commit: Optional[str] = None,
) -> str:
    lmeta = LANG_META[lang]
    vol_title = lmeta[f"vol{vol.number}_title"]
    yaml_lines = [
        "---",
        f'title: "{vol_title}"',
        f'subtitle: "{vol.subtitle_ru}"',
        f'author: "{lmeta["author"]}"',
        f'series: "{lmeta["series_title"]}"',
        f"volume: {vol.number}",
        f'lang: "{lang}"',
        f'dir: "{lmeta["dir"]}"',
        *(
            [
                f'code_commit: "{pin_commit}"',
                f'code_tree_url: "{GITHUB_REPO_URL}/tree/{pin_commit}"',
            ]
            if pin_commit
            else []
        ),
        'rights: "© 2026-2027 Aleksei Boklag. Text: CC BY 4.0; Code Listings: MIT."',
        'publisher: "Basalt Press (Independent KDP Edition)"',
        'identifier: "urn:isbn:978-X-XXXX-XXXX-X"',
        "documentclass: book",
        "classoption:",
        "  - openright",
        "  - twoside",
        "fontsize: 10pt",
        "linestretch: 1.15",
        "toc: true",
        "toc-depth: 2",
        "geometry:",
        f'  - paperwidth={kdp["trim_width_in"]}in',
        f'  - paperheight={kdp["trim_height_in"]}in',
        f'  - inner={kdp["inner_gutter_in"]}in',
        f'  - outer={kdp["outer_margin_in"]}in',
        f'  - top={kdp["top_margin_in"]}in',
        f'  - bottom={kdp["bottom_margin_in"]}in',
        "---",
        "",
    ]
    return "\n".join(yaml_lines)


def export_kdp_bundle(
    out_dir: pathlib.Path,
    lang: str = "ru",
    book_root: pathlib.Path = BOOK_DIR,
    pin_commit: Optional[str] = None,
) -> Dict[str, object]:
    build_info = build_book(lang=lang, book_root=book_root, pin_commit=pin_commit)
    out_dir.mkdir(parents=True, exist_ok=True)
    lmeta = LANG_META[lang]
    vol_metrics = build_info["vol_metrics"]
    vol_kdp = build_info["vol_kdp"]

    yaml_meta_lines: List[str] = [
        f'series_title: "{lmeta["series_title"]}"',
        f'author: "{lmeta["author"]}"',
        f'lang: "{lang}"',
        f'direction: "{lmeta["dir"]}"',
        f'distribution_channel: "{lmeta["kdp_channel"]}"',
        *(
            [
                f'pinned_code_commit: "{pin_commit}"',
                f'pinned_code_tree_url: "{GITHUB_REPO_URL}/tree/{pin_commit}"',
            ]
            if pin_commit
            else []
        ),
        'trim_size: "6in x 9in (152.4mm x 228.6mm)"',
        'bleed: "0.125in (3.175mm)"',
        "volumes:",
    ]

    sh_lines: List[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'DIR="$(cd "$(dirname "$0")" && pwd)"',
        f'RES_PATH="{book_root.resolve()}:{MONOGRAPH_DIR.resolve()}"',
        "",
    ]

    exported_files: List[str] = []
    for vol in VOLUMES:
        kdp = vol_kdp[vol.number]
        m = vol_metrics[vol.number]
        vol_files = [book_root / vol.slug / "README.md", *(book_root / ch for ch in vol.ordered_chapters)]
        anchors: Dict[pathlib.Path, str] = {}
        for idx, vf in enumerate(vol_files):
            anchors[vf.resolve()] = f"#v{vol.number}-sec-{idx}"

        sections: List[str] = []
        for idx, vf in enumerate(vol_files):
            raw = vf.read_text(encoding="utf-8")
            rebased = rebase_for_export(raw, vf, out_dir, anchors)
            sections.append(f'<a id="v{vol.number}-sec-{idx}"></a>\n\n' + rebased.strip())

        vol_md_name = f"vol{vol.number}.md"
        vol_md_path = out_dir / vol_md_name
        full_md = kdp_yaml_frontmatter(vol, lang, kdp, pin_commit) + "\n\n\\newpage\n\n".join(sections) + "\n"
        vol_md_path.write_text(full_md, encoding="utf-8")
        exported_files.append(str(vol_md_path))

        vol_title = lmeta[f"vol{vol.number}_title"]
        epub_name = f"evolution-of-ai-vol{vol.number}-{lang}.epub"
        pdf_name = f"evolution-of-ai-vol{vol.number}-{lang}-kdp-6x9.pdf"
        pandoc_epub = (
            f'pandoc "$DIR/{vol_md_name}" --from=markdown --to=epub3 '
            f'--resource-path="$RES_PATH" --toc --toc-depth=2 '
            f'-o "$DIR/{epub_name}"'
        )
        pandoc_pdf = (
            f'pandoc "$DIR/{vol_md_name}" --from=markdown --pdf-engine=xelatex '
            f'--resource-path="$RES_PATH" -V mainfont="PT Serif" -V monofont="JetBrains Mono" '
            f'--toc --toc-depth=2 -o "$DIR/{pdf_name}"'
        )
        sh_lines.append(f'echo "[KDP] Building Volume {vol.roman} ({lang}) EPUB3 + 6x9 PDF..."')
        sh_lines.append(pandoc_epub)
        sh_lines.append(pandoc_pdf)
        sh_lines.append("")

        yaml_meta_lines.extend(
            [
                f"  - volume: {vol.number}",
                f'    roman: "{vol.roman}"',
                f'    title: "{vol_title}"',
                f'    source_markdown: "{vol_md_name}"',
                f'    isbn_paperback: "978-X-XXXX-XXXX-X"',
                f'    asin_kindle: "B0XXXXXXXX"',
                f"    words: {m['words']}",
                f"    formula_images: {m['images']}",
                f"    estimated_pages_6x9: {kdp['estimated_pages_6x9']}",
                f"    inner_gutter_in: {kdp['inner_gutter_in']}",
                f"    outer_margin_in: {kdp['outer_margin_in']}",
                f"    spine_width_white_55lb_in: {kdp['spine_white_in']}",
                f"    spine_width_white_55lb_mm: {kdp['spine_white_mm']}",
                f"    spine_width_cream_55lb_in: {kdp['spine_cream_in']}",
                f"    spine_width_cream_55lb_mm: {kdp['spine_cream_mm']}",
                f'    full_cover_wrap_white_in: "{kdp["cover_wrap_white_in"]}"',
                f'    epub3_command: "pandoc {vol_md_name} --from=markdown --to=epub3 --resource-path={book_root.resolve()}:{MONOGRAPH_DIR.resolve()} --toc --toc-depth=2 -o {epub_name}"',
                f'    pdf_6x9_command: "pandoc {vol_md_name} --from=markdown --pdf-engine=xelatex --resource-path={book_root.resolve()}:{MONOGRAPH_DIR.resolve()} -V mainfont=\\"PT Serif\\" -V monofont=\\"JetBrains Mono\\" --toc --toc-depth=2 -o {pdf_name}"',
            ]
        )

    meta_path = out_dir / "kdp-metadata.yaml"
    meta_path.write_text("\n".join(yaml_meta_lines) + "\n", encoding="utf-8")
    exported_files.append(str(meta_path))

    sh_path = out_dir / "build_kdp.sh"
    sh_path.write_text("\n".join(sh_lines), encoding="utf-8")
    sh_path.chmod(sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    exported_files.append(str(sh_path))

    return {
        "lang": lang,
        "pin_commit": pin_commit,
        "out_dir": str(out_dir),
        "exported_files": exported_files,
        "vol_kdp": vol_kdp,
    }


def assemble_single(
    output_path: pathlib.Path,
    lang: str = "ru",
    book_root: pathlib.Path = BOOK_DIR,
    pin_commit: Optional[str] = None,
) -> pathlib.Path:
    ordered_rels = ["README.md"]
    for v in VOLUMES:
        ordered_rels.append(f"{v.slug}/README.md")
        ordered_rels.extend(v.ordered_chapters)

    if any(not (book_root / r).exists() for r in ordered_rels):
        build_book(lang=lang, book_root=book_root, pin_commit=pin_commit)

    out_dir = output_path.resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors = {(book_root / r).resolve(): f"#omnibus-{i}" for i, r in enumerate(ordered_rels)}

    chunks: List[str] = []
    for i, r in enumerate(ordered_rels):
        src = book_root / r
        rebased = rebase_for_export(src.read_text(encoding="utf-8"), src, out_dir, anchors)
        chunks.append(f'<a id="omnibus-{i}"></a>\n\n' + rebased.strip())

    output_path.write_text("\n\n---\n\n".join(chunks) + "\n", encoding="utf-8")
    return output_path


def iter_markdown_links(text: str) -> List[Tuple[int, bool, str, str]]:
    """Return list of (line_no, is_image, label, target) outside fenced code, inline code, and math."""
    found: List[Tuple[int, bool, str, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            tok = m.group(2)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                continue
            if tok[0] == fence_char and len(tok) >= fence_len and line.strip() == tok:
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue
        if in_fence:
            continue
        for lm in LINE_TOKEN_RE.finditer(line):
            if lm.group("link") is not None:
                found.append((lineno, lm.group("bang") == "!", lm.group("label"), lm.group("target")))
    return found


def count_images_outside_code(text: str) -> int:
    return sum(1 for _, is_img, _, _ in iter_markdown_links(text) if is_img)


def verify_book(
    lang: str = "ru",
    book_root: pathlib.Path = BOOK_DIR,
    pin_commit: Optional[str] = None,
) -> Tuple[bool, Dict[str, object]]:
    errors: List[str] = []
    expected_rels = ["README.md"]
    for v in VOLUMES:
        expected_rels.append(f"{v.slug}/README.md")
        expected_rels.extend(v.ordered_chapters)

    for rel in expected_rels:
        if not (book_root / rel).exists():
            errors.append(f"Missing expected book file: {book_root / rel}")

    md_files = sorted(book_root.rglob("*.md"))
    line_count_cache: Dict[pathlib.Path, int] = {}
    git_line_count_cache: Dict[Tuple[str, str], int] = {}

    def get_line_count(path: pathlib.Path) -> int:
        if path not in line_count_cache:
            line_count_cache[path] = len(path.read_text(encoding="utf-8", errors="ignore").splitlines())
        return line_count_cache[path]

    def get_git_line_count(sha: str, repo_rel: str) -> int:
        key = (sha, repo_rel)
        if key not in git_line_count_cache:
            git_line_count_cache[key] = len(git_file_text(sha, repo_rel).splitlines())
        return git_line_count_cache[key]

    stats: Dict[str, object] = {
        "lang": lang,
        "pin_commit": pin_commit,
        "volumes": len(VOLUMES),
        "files_checked": len(md_files),
        "total_words": 0,
        "total_chars": 0,
        "total_lines": 0,
        "relative_links_verified": 0,
        "pinned_commit_links_verified": 0,
        "code_links_verified": 0,
        "test_links_verified": 0,
        "image_links_verified": 0,
        "internal_and_doc_links_verified": 0,
        "line_range_anchors_verified": 0,
        "unpinned_code_links": 0,
        "monographs_verbatim_verified": 0,
        "broken_links": 0,
    }

    for md_path in md_files:
        txt = md_path.read_text(encoding="utf-8")
        stats["total_words"] = int(stats["total_words"]) + len(txt.split())
        stats["total_chars"] = int(stats["total_chars"]) + len(txt)
        stats["total_lines"] = int(stats["total_lines"]) + len(txt.splitlines())

        rel_md = str(md_path.relative_to(book_root)).replace(os.sep, "/")
        for lineno, is_img, _label, target in iter_markdown_links(txt):
            pm = PINNED_GITHUB_LINK_RE.match(target)
            if pm:
                kind = pm.group("kind")
                sha = pm.group("sha")
                repo_rel = pm.group("path").strip("/")
                anchor = pm.group("anchor") or ""
                if pin_commit and sha != pin_commit:
                    errors.append(
                        f"{rel_md}:{lineno}: pinned link uses SHA {sha[:12]} != expected {pin_commit[:12]} for '{repo_rel}'"
                    )
                    stats["broken_links"] = int(stats["broken_links"]) + 1
                    continue
                obj_type = git_object_type(sha, repo_rel)
                expected_type = "tree" if kind == "tree" else "blob"
                if obj_type != expected_type:
                    errors.append(
                        f"{rel_md}:{lineno}: pinned git object '{sha[:12]}:{repo_rel}' expected {expected_type}, got {obj_type}"
                    )
                    stats["broken_links"] = int(stats["broken_links"]) + 1
                    continue
                if anchor:
                    am = LINE_ANCHOR_RE.match(anchor)
                    if am:
                        if obj_type != "blob":
                            errors.append(f"{rel_md}:{lineno}: line anchor '#{anchor}' on non-blob '{target}'")
                            stats["broken_links"] = int(stats["broken_links"]) + 1
                            continue
                        s_line = int(am.group(1))
                        e_line = int(am.group(2)) if am.group(2) else s_line
                        actual = get_git_line_count(sha, repo_rel)
                        if s_line < 1 or e_line < s_line or e_line > actual:
                            errors.append(
                                f"{rel_md}:{lineno}: pinned line range '#{anchor}' out of bounds "
                                f"(actual={actual} at {sha[:12]}) for '{repo_rel}'"
                            )
                            stats["broken_links"] = int(stats["broken_links"]) + 1
                            continue
                        stats["line_range_anchors_verified"] = int(stats["line_range_anchors_verified"]) + 1
                stats["pinned_commit_links_verified"] = int(stats["pinned_commit_links_verified"]) + 1
                if repo_rel.startswith("Sources/"):
                    stats["code_links_verified"] = int(stats["code_links_verified"]) + 1
                elif repo_rel.startswith("Tests/"):
                    stats["test_links_verified"] = int(stats["test_links_verified"]) + 1
                else:
                    stats["internal_and_doc_links_verified"] = int(stats["internal_and_doc_links_verified"]) + 1
                continue

            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if "#" in target:
                path_part, anchor = target.split("#", 1)
            else:
                path_part, anchor = target, ""

            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                errors.append(f"{rel_md}:{lineno}: broken target '{target}' -> {resolved}")
                stats["broken_links"] = int(stats["broken_links"]) + 1
                continue

            if anchor:
                am = LINE_ANCHOR_RE.match(anchor)
                if am:
                    if not resolved.is_file():
                        errors.append(f"{rel_md}:{lineno}: line anchor '#{anchor}' on non-file '{target}'")
                        stats["broken_links"] = int(stats["broken_links"]) + 1
                        continue
                    s_line = int(am.group(1))
                    e_line = int(am.group(2)) if am.group(2) else s_line
                    actual = get_line_count(resolved)
                    if s_line < 1 or e_line < s_line or e_line > actual:
                        errors.append(
                            f"{rel_md}:{lineno}: line range '#{anchor}' out of bounds "
                            f"(actual={actual}) for '{target}'"
                        )
                        stats["broken_links"] = int(stats["broken_links"]) + 1
                        continue
                    stats["line_range_anchors_verified"] = int(stats["line_range_anchors_verified"]) + 1

            stats["relative_links_verified"] = int(stats["relative_links_verified"]) + 1
            try:
                rel_repo = str(resolved.relative_to(REPO_ROOT.resolve())).replace(os.sep, "/")
            except ValueError:
                rel_repo = str(resolved)

            if is_img:
                stats["image_links_verified"] = int(stats["image_links_verified"]) + 1
            elif rel_repo.startswith(("Sources/", "Tests/", "scripts/")) or rel_repo == "Package.swift":
                if pin_commit:
                    errors.append(
                        f"{rel_md}:{lineno}: unpinned relative code link '{target}' (expected commit {pin_commit[:12]})"
                    )
                    stats["unpinned_code_links"] = int(stats["unpinned_code_links"]) + 1
                    stats["broken_links"] = int(stats["broken_links"]) + 1
                if rel_repo.startswith("Sources/"):
                    stats["code_links_verified"] = int(stats["code_links_verified"]) + 1
                elif rel_repo.startswith("Tests/"):
                    stats["test_links_verified"] = int(stats["test_links_verified"]) + 1
                else:
                    stats["internal_and_doc_links_verified"] = int(stats["internal_and_doc_links_verified"]) + 1
            else:
                stats["internal_and_doc_links_verified"] = int(stats["internal_and_doc_links_verified"]) + 1

    for part in PARTS:
        src_path, _ = resolve_monograph_source(part.source_stem, lang)
        chapter_path = book_root / part.chapter_rel
        if not chapter_path.exists():
            continue
        expected_body = rebase_monograph_text(
            src_path.read_text(encoding="utf-8"), chapter_path.parent, book_root, lang, pin_commit
        ).strip()
        chapter_txt = chapter_path.read_text(encoding="utf-8")
        if expected_body not in chapter_txt:
            errors.append(
                f"{part.chapter_rel}: verbatim source monograph '{src_path.name}' not preserved intact"
            )
        else:
            stats["monographs_verbatim_verified"] = int(stats["monographs_verbatim_verified"]) + 1

    stats["errors"] = errors
    return len(errors) == 0, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile, export to Amazon KDP (3-volume 6x9 + EPUB3), and strictly verify «Эволюция ИИ»."
    )
    parser.add_argument("--lang", default="ru", choices=SUPPORTED_LANGS, help="Edition language code (default: ru).")
    parser.add_argument(
        "--pin-commit",
        default=None,
        help="Git commit SHA or ref to pin all repository code/doc links to immutable GitHub permalinks (default: origin/main; pass 'none' for relative links).",
    )
    parser.add_argument("--build", action="store_true", help="Compile the 3-volume modular series into docs/book/evolution-of-ai/ (or --book-dir).")
    parser.add_argument("--verify", action="store_true", help="Strictly verify all pinned permalinks, relative links, images, line ranges, and verbatim preservation.")
    parser.add_argument("--kdp-export", action="store_true", help="Export KDP-ready vol1.md, vol2.md, vol3.md, kdp-metadata.yaml, and build_kdp.sh.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory for --kdp-export.")
    parser.add_argument("--book-dir", type=pathlib.Path, default=BOOK_DIR, help="Root directory for modular book chapters.")
    parser.add_argument("--assemble-single", action="store_true", help="Compile a single omnibus Markdown file across all 3 volumes.")
    parser.add_argument(
        "--single-out",
        type=pathlib.Path,
        default=BOOK_DIR / "evolution-of-ai.ru.md",
        help="Output path for --assemble-single.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    args = parser.parse_args(argv)

    if not (args.build or args.verify or args.kdp_export or args.assemble_single):
        parser.print_help()
        return 1

    pin_commit = resolve_pin_commit(args.pin_commit)
    book_root = args.book_dir
    if args.build:
        info = build_book(lang=args.lang, book_root=book_root, pin_commit=pin_commit)
        if not args.json:
            print(
                f"[build] lang={info['lang']} pin={pin_commit[:12] if pin_commit else 'none'} "
                f"volumes={info['volumes']} files={info['files']} "
                f"targets={info['targets']} fallback_parts={info['fallback_parts']}"
            )
            for v in VOLUMES:
                m = info["vol_metrics"][v.number]
                k = info["vol_kdp"][v.number]
                print(
                    f"  Vol {v.roman}: {m['words']:,} words, {m['images']} imgs, "
                    f"~{k['estimated_pages_6x9']} pp (6x9), spine={k['spine_white_in']}in ({k['spine_white_mm']}mm)"
                )

    if args.kdp_export:
        out_dir = args.out_dir or (pathlib.Path("/tmp") / f"kdp-evolution-of-ai-{args.lang}")
        exp = export_kdp_bundle(out_dir=out_dir, lang=args.lang, book_root=book_root, pin_commit=pin_commit)
        if not args.json:
            print(
                f"[kdp-export] lang={exp['lang']} pin={pin_commit[:12] if pin_commit else 'none'} "
                f"out_dir={exp['out_dir']} files={len(exp['exported_files'])}"
            )
            for f in exp["exported_files"]:
                print(f"  -> {f}")

    if args.assemble_single:
        out = assemble_single(args.single_out, lang=args.lang, book_root=book_root, pin_commit=pin_commit)
        txt = out.read_text(encoding="utf-8")
        if not args.json:
            print(f"[single] Assembled {out} ({len(txt.split()):,} words, {len(txt):,} chars).")

    if args.verify:
        ok, stats = verify_book(lang=args.lang, book_root=book_root, pin_commit=pin_commit)
        if args.json:
            print(json.dumps({"ok": ok, **stats}, ensure_ascii=False, indent=2))
        else:
            print(
                f"[verify] lang={stats['lang']} pin={pin_commit[:12] if pin_commit else 'none'} "
                f"volumes={stats['volumes']} files={stats['files_checked']} "
                f"words={stats['total_words']:,} chars={stats['total_chars']:,} lines={stats['total_lines']:,}"
            )
            print(
                f"[verify] pinned_commit_links={stats['pinned_commit_links_verified']} "
                f"relative_links={stats['relative_links_verified']} "
                f"(code={stats['code_links_verified']}, tests={stats['test_links_verified']}, "
                f"images={stats['image_links_verified']}, docs/internal={stats['internal_and_doc_links_verified']}, "
                f"line_ranges={stats['line_range_anchors_verified']}, unpinned_code={stats['unpinned_code_links']})"
            )
            print(
                f"[verify] verbatim_monographs={stats['monographs_verbatim_verified']}/{len(PARTS)} "
                f"broken={stats['broken_links']}"
            )
            for err in stats["errors"]:
                print(f"[ERROR] {err}", file=sys.stderr)
        if not ok:
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
