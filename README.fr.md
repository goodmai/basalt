<p align="center"><img src="images/logo.svg" alt="Logo basalt" width="128"></p>

# basalt — votre Mac devient désormais le laboratoire d'IA.

> Servez, entraînez, quantifiez, composez et disséquez des LLM ouverts, des VLM, des DiT image/vidéo/musique, ainsi que des modèles de segmentation, de TTS neuronal, d'ASR et d'OCR sur Apple Silicon. Un seul binaire Swift 6.4 parle **l'API OpenAI, l'API Anthropic et MCP**, avec une application native macOS 27 Liquid Glass par-dessus. Sans Python à l'exécution. Sans cloud, sauf si vous le demandez.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · **Français** · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Site web — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Non affilié à [jesdga95/basalt](https://github.com/jesdga95/basalt).** Ce projet — goodmai/basalt, en Swift et MLX pour Apple Silicon, développé depuis avril 2026 — est sans lien avec le moteur d'inférence C++/CUDA pour GPU NVIDIA qui a pris le même nom en octobre 2026. Nous adopterons un nouveau nom dans une version ultérieure.

📖 **Monographie 1 :** [Évolution des architectures de réseaux de neurones, 1958–2027](docs/monograph/evo.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · liste de contrôle [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monographie 2 :** [Évolution chronologique des méthodes d'affinage des réseaux de neurones, 2018–2027](docs/monograph/finetune.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · liste de contrôle [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monographie 3 :** [Interprétabilité par interactions de caractéristiques et modèles additifs, 2006–2027](docs/monograph/additive.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · liste de contrôle [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monographie 4 :** [Architecture MoE modulaire, fusion d'experts, greffe et contrôle du cycle de vie (2024–2027)](docs/monograph/moe-experts.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · épopée [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monographie 5 :** [Chirurgie dans l'espace des poids, ablitération, désapprentissage et résurrection des connaissances en 4 bits (2024–2027)](docs/monograph/weight-surgery.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · liste de contrôle [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monographie 6 :** [Synthèse frontière de décembre 2026 — préremplissage sous-cubique, attention éparse, KV scellé et routage MoE sûr](docs/monograph/frontier-dec2026.fr.md) par Aleksei Boklag, en 12 langues ([toutes](docs/monograph/README.md)) · liste de contrôle [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monographie 7 :** [Visualisation 3D et projections des espaces de poids et architectures MoE (2000–2027)](docs/monograph/weight-viz-3d.en.md) par Aleksei Boklag, en EN et RU ([toutes](docs/monograph/README.md)) · liste de contrôle [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monographie 8 :** [Revue mondiale frontière de l'IA — 19 clusters en 11 langues (déc. 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) par Aleksei Boklag, source RU ([toutes](docs/monograph/README.md)) · liste de contrôle [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monographie 9 :** [IA dans les mondes 3D/4D, moteurs de jeu et génération spatio-temporelle (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) par Aleksei Boklag, source RU ([toutes](docs/monograph/README.md)) · liste de contrôle [#1813](https://github.com/goodmai/basalt/issues/1813) · taxonomie [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monographie 10 :** [Auto-amélioration récursive, pilotage des activations, ablitération et quantification des agents de raisonnement (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) par Aleksei Boklag, source RU ([toutes](docs/monograph/README.md)) · liste de contrôle [#1829](https://github.com/goodmai/basalt/issues/1829) · taxonomie [#1312](https://github.com/goodmai/basalt/issues/1312)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Modèles ouverts exécutés par basalt : Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Exécute des modèles à poids ouverts sur Apple Silicon. Familles vérifiées par logits ci-dessous ; les packs vérifiés se trouvent dans <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (voir <a href="docs/models.md#verified-models">docs/models.md</a>). Les modèles d'Anthropic sont à poids fermés et ne figurent pas dans la ruche ; l'<i>API</i> Anthropic est prise en charge afin que Claude Code dialogue directement avec les modèles locaux.</sub></p>

**Cinq éléments dans un seul dépôt :** un serveur d'inférence local parlant OpenAI/Anthropic/MCP, la quantification universelle de n'importe quel format vers n'importe quel autre et l'entraînement LoRA/PV-MACaQ, le déclaratif multi-modèles `basalt compose`, un microscope en direct **Model X-Ray (Glass-Box)** (`xray` / `glassbox`), et une application native macOS 27 Liquid Glass.

### Nouveautés de la v0.22.0 ([journal des modifications](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 atteint 79,18 tokens/s en moyenne sur trois tâches. Pour la même modification de code, le débit passe de 31,68 à 74,94 tokens/s avec DFlash2.

### Nouveautés de la v0.21.0 ([journal des modifications](CHANGELOG.md))

- **LookAtMyQuant (Waves 1–4) et parité solo sur M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** Compilateur sac-à-dos KL, embeddings Softmax-Fisher, calibration de raisonnement, RHT Sylvester×Paley et noyaux Metal trellis SRAM, `k2v1`/`k2v1_disk` sur NVMe, LDLQ Float64, vérification arborescente GDN et chargeurs natifs `OpGraph`/`Turbo4` (**`83.30 tok/s`** sur `Turbo4-3.6GB`, soit **`96.6%`** du débit donneur `86.26 tok/s` ; **`124.09 tok/s`** sur `gemma-4-e2b-it-4bit`, devant `donor-omlx` `121.44 tok/s`).
- **Observatoire 3D des Poids, Step-JEPA et hypothèses PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Observatoire interactif `BasaltMac` (6 méthodes de la Monographie 7) + 4 outils MCP `xray_*` (`90` au total / `55` expérimentaux), Step-JEPA à tronc commun et accélérations `H1`/`H2` (`141.75 tok/s` SLO sur PHOTON-16x MACaQ 4-bit).
- **Durcissement Magnitude, audit `main` et GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 GigaChat4-37B-A4B (`70.2%` d'acceptation, `26.33 tok/s` SLO, `-59.3%` lectures SSD), SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), grammaire DFA bornée, confinement des liens symboliques (`DJ-16`), I/O pipe Mutex non bloquant (`DJ-9`) et gardes ReDoS (`DJ-21`).

### Nouveautés de la v0.20.0 ([journal des modifications](CHANGELOG.md))

- **Gemma-4 PHOTON-16x natif, prefill vectorisé à `2.8K tok/s` et packs MACaQ 4/3 bits ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Runtime hétérogène natif `PHOTONForCausalLM` pour Gemma-4 (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), prefill encodeur vectorisé (`2,704–2,807 tok/s`), protection `Conv1d`, hessiens tamponnés `MACaQRefiner` et packs M4 Pro **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) & **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **7 moteurs d'échecs natifs Swift SIMD + MLX GPU, NNUE dames GM v2 `512×8` & PlayStrategy en direct ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Évaluateurs intégrés Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover & Searchless, TS-21 INT16 HalfKAv2 + LazySMP, accumulateur bitboard-XOR incrémental dames GM v2 `512×8` et pont PlayStrategy.org.
- **Vagues G–I : Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & blobs CAS HF ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, `ClusteredOutputHead`, `NVFP4`, consommateur de noyaux Metal externes + `KernelIR`, matrice Pareto UMA, HY-MT3 chrF++, `MathFrontier`, routage HF AWQ/GPTQ/FP8/AutoRound et résolution des blobs CAS HF.

### Nouveautés de la v0.19.0 ([journal des modifications](CHANGELOG.md))

- **Déchargement MoE zéro-copie `pread`, noyaux Metal à chaud, KV TensorOps `Affine4/8` et `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Déchargement de slabs MoE à deux niveaux GPU+RAM via `pread64` avec éviction S3-FIFO/LFU/LRU et bouclier anti-éviction, `index.json` strict + décalages 64 bits, auto-audit `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, préremplissage INT8 `oq_a8`, canari de parité NAX `metalfe`, microbenchmarks à tampons rotatifs L2 à froid, KV TensorOps `Affine4/8`, `BoundarySnapshotStore`, `VisionFeatureCache`, correctif SWA multi-jetons de `RotatingKVCache`, IO partagé `DFlash2` (`Qwen4-35B-A3B`) et `LoopCD`.
- **Durcissement du service en production, hub multi-registres, administration Web hors ligne et `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (intégration en 1 clic de Claude Code/Codex/OpenCode/Copilot + disponibilité TCP/HTTP en direct), TLS/mTLS, `ForwardFairnessScheduler`, annulation SSE sans zombie, `IOGPUMemoryGuard`, authentification refus-par-défaut + plafonds DoS SSRF/DFA/paramètres, `ModelScopeHubClient` + miroirs personnalisés + file SHA-256 reprenable + découverte zéro-copie Ollama/LM Studio, tableau de bord `/admin` + `/admin/chat` 100 % hors ligne (Gridstack, `iogpu.wired_limit_mb`, carte thermique d'usage sur 365 jours, lanceur de benchmarks), et `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, barre de menus anti-gigue, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, parité L10n EN/RU `556/556`).
- **Jetons de contrôle universels, parité visuelle LTX-2.5, CSA+HCA/PhaseKV, Parole/Omni et SSM linéaires sur poids réels, implantation SwiGLU et cycle de vie modulaire des experts ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Découverte automatique dès le jour 0 du tokenizer, correctif de parité visuelle/VAE 3D en 7 points sur LTX-2.5, passe arrière FlashAttn BF16 ICLR 2027 et FP8/MXFP8 par canal `#546`, F5-TTS/CosyVoice3/Moshi/Omni, parité sur poids réels RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, implantation conditionnelle de neurones SwiGLU, **6 monographies de recherche en 11 langues (dont le portugais et le coréen)**, et **README en 12 langues**.
- **Extension multi-jeux TS Solver v3 (`1919` en Blitz classé Lichess, échecs/dames/narde sur 10 plateaux et auto-entraînement par relecture `TS-23`, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Fusion sans surcoût `rsLoRA` DoRA `TS-20` (`100%` de victoires jusqu'à 1754 Elo, jeu simultané sur 10 plateaux), narde court et long (`BackgammonNardeEnv` + Expectiminimax à 21 lancers + 10 plateaux), et réétiquetage DAgger autonome sur relectures Lichess + `SPRTShadowGate` à 3 niveaux.

| Modèle | Architecture | Référence |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | attention à fenêtre glissante + complète, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | attention hybride linéaire/complète, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybride conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | RDA hybride + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | RDA hybride + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 experts, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Lancement en un clic (`Run with Basalt` · 95+ packs vérifiés sur [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Chaque fiche de modèle comporte un bouton **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) qui ouvre `Basalt.app` via `basalt://run?model=...` ou affiche la commande CLI exacte :

| Modèle / Pile | Rôle et empreinte sur Mac 24 Go | Lancement |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · MoE 35B (`A3B`) PV-MACaQ 3 bits (`16.1 GB`, `34.3–37.7` tok/s ; `13.2 GB` en streaming), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · MoE 26B (`A4B`) PV-MACaQ 4 bits (`~15 GB`, vision + discussion) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biologie unicellulaire `CellGemma-E4B` PV-MACaQ 4 bits avec garde de vocabulaire génique | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | Modèle QAT 12B du quotidien pour discussion, vision et audio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | Dense 31B PV-MACaQ 3,2 bpw pour Mac 24 Go (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | Dense 27B PV-MACaQ 3 bits, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | MoE 35B (`A3B`) MACaQ 3 bits (`14.6 GB`, `64–75` tok/s avec WHT commuté) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | MoE 35B en `37.7 GB` diffusé en flux depuis le SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | Ternaire Hadamard 27B (`7.4 GB`, `27.1` tok/s avec `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Pile Compose recommandée pour 24 Go (Discussion + TTS ZONOS3) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Autres modèles vérifiés (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Modèle / Pile | Rôle et empreinte sur Mac 24 Go | Lancement |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | MoE 26B (`A4B`), vérifié par golden (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | Dense 27B PV-MACaQ 4 bits (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | Treillis QTIP 27B 2,5 bpw (`10.0 GB`, PPL 16k `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | i-quant natif GSQ-RCO 27B (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | MoE hybride conv + attention 24B, vérifié par golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | Hybride conv/attention 1.7B (`156–170` tok/s, pic GPU `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | Vision-langage 2B (`138–157` tok/s, pic GPU `1.72 GB`, OCR vérifié) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | TTS neuronal à 44,1 kHz dans 43 langues (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR par encodeur de vision avec découpage officiel en tuiles 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Décideur local Système Un 9B (`98.9%` de précision, `−77%` de jetons LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inférence, multimodal et streaming

- **Des API prêtes à l'emploi pour vos outils.** Pointez Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), les SDK OpenAI, Continue, Cline, aider, Claude Desktop et Cursor (via MCP avec `--mcp-enable`/`--mcp-disable`) directement vers votre Mac.
- **Rapide sur Apple Silicon 24 Go.** Sur M4 Pro 24 Go : `Flint-40B-A2.5B` atteint `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`), et `Ternary Bonsai 2 27B` `27.1` tok/s avec `--mtp` (`7.4 GB`).
- **Modèles plus grands que la RAM, zéro swap.** `--expert-streaming` diffuse les experts MoE depuis le NVMe via AIO coalescé (`Qwen3.6-35B-A3B-8bit` 37,7 Go à `8.77` tok/s, `0` swap ; `Qwen4-35B-A3B` dans `13.2 GB` à `26.5` tok/s), couplé à un `PromptCache` en arbre de préfixes, à la quantification KV 2–8 bits (`kvarn`, `qjl`, `turbo4`, `polar4`) et au décodage spéculatif par recherche de prompt (`1.8–3.6×` sur les éditions de code).
- **Pile multimodale vérifiée sur poids réels.** Backends image/vidéo/audio/vision vérifiés sur poids réels : `Ideogram-4.6-dev`, `LTX-2.5` (DiT 48L + VAE 3D), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, et `DeepSeek-OCR-2`.

Détails : [API REST](docs/rest-api.md) · [intégrations](docs/integrations.md) · [commandes et options](docs/commands.md) · [modèles](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Entraînement et quantification

- **Convertisseur universel de n'importe quel format vers n'importe quel autre (`basalt models convert`).** Convertissez entre `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (dense, MoE et GGUF MoE 3D), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw) et `GSQ-RCO` — câblé à l'identique entre la CLI, l'API REST `/v1/models/convert*` et `ConvertModelSheet` sous macOS ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ.** Alterne les mises à jour continues d'échelle/biais avec un raffinement discret par retournement hessien sur blocs Walsh–Hadamard (désormais accéléré par un noyau Metal fusionné de retournement) : sur `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` réduit la RAM de `33%` et accélère le décodage de `+52%` avec une parité Ladder exacte de `4/5`.
- **LoRA / PHM / OFT, surcyclage `PHOTON` et service contrôlé par la qualité.** Exécutez `basalt models train`, `distill`, `cluster`, ainsi que l'outil MCP à tranches temporelles `train_experts` avec restauration automatique bit à bit si la divergence KL ou la perplexité hors échantillon régresse.

Détails : [commandes d'entraînement](docs/commands.md) · [auto-entraînement et contrôle qualité](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) et gouvernance

- **Systèmes multi-modèles déclaratifs.** Combinez modèles locaux et cloud, déduplication en RAM, modes `resident` / `on-demand` / `sequential`, cache sémantique `LANTERN`, porte d'approbation `HITL` (`/v1/mcp/approvals`) et `SymbolicKnowledgeGraph` dans un seul fichier YAML.
- **117 profils intégrés (Mac `16–256 GB`).** Dimensionnez avant de télécharger (`basalt compose plan`), lancez en une commande (`basalt compose up 24gb-voice-zonos`), rechargez à chaud les différentiels et évaluez de manière déclarative (`compose bench`).

Détails : [référence Compose](docs/compose.md) · [pipelines](docs/pipelines.md) · [décisions cloud](docs/cloud-decisions.md)

## Recherche : Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Introspection en direct et Monographie 3 (`28 / 28`).** Inspectez les modèles en cours d'exécution via `basalt xray` (`glassbox`), `POST /v1/xray/*` et MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, états épistémiques `SIXTEEN_3` de Belnap, spectres de Marchenko–Pastur, OpenMetrics).
- **Chirurgie réversible (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` et `introspect` — chaque modification est une surcouche en mémoire annulable avec TTL et journal d'audit ; les poids sur disque ne sont jamais modifiés.
- **Benchmarks exécutables.** Échelle de code officielle à 5 échelons (incluant la mission lunaire Terre-Lune), ARC-AGI pass@2 et `TS Solver v3` (**95.0%** de maîtrise sur 7 catégories).

Détails : [Model X-Ray (Glass-Box) et outils de recherche](docs/research-tools.md) · [fondements de recherche (95+ articles)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md)

## Basalt pour Mac

Application native SwiftUI Liquid Glass pour macOS 27 (EN/RU) reposant sur un moteur supervisé : fenêtre à chaud en 257 ms, 0 réveil au repos, `ConvertModelSheet`, navigateur Hugging Face Xet, Profils Compose (`⌥⌘C`), voix locale, requête rapide `⌥Space` et liens en 1 clic `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — profil Compose actif sur le moteur" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — discussion avec l'inspecteur ouvert" width="49%"></picture></p>

Détails : [Basalt pour Mac](docs/mac-app.md)

---

## Démarrage rapide

Prérequis : macOS 27+, Apple Silicon M1–M4, 2 à 38 Go d'espace disque selon le modèle (la compilation depuis les sources nécessite Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain` ; voir [docs/install.md](docs/install.md)).

**Binaire Apple Silicon précompilé (sans Xcode requis) :**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew et Claude Code :**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # choisit un modèle adapté à votre Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# dans un autre terminal : Claude Code propulsé par votre GPU local
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Streaming MoE, Compose et Model X-Ray (Glass-Box) :**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 profils sur des Mac de 16 à 256 Go
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Vérification communautaire pour les modèles `> 81B`

Le banc d'essai du mainteneur est un Mac Apple Silicon de 24 Go ; par conséquent, les architectures dépassant **81B paramètres au total** (`Amazon-FMR/Ergo` 1,1 T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432 B, `Edge0` 120 B/145 B) sont livrées avec une parité unitaire/sur petits gabarits (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) et reposent sur des **exécutions communautaires sur poids réels** sur des Mac de 64 à 512 Go (ou des configurations `--expert-streaming` sur grand NVMe). Ouvrez un ticket [Community Model Verification](.github/ISSUE_TEMPLATE/community-model-verification.yml) ou joignez la liste de contrôle ci-dessous (guide complet dans [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)) :

<details><summary>Liste de contrôle de vérification communautaire et modèle de métriques (Modèles &gt; 81B)</summary>

```markdown
- **Modèle & Quant :** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rév `<sha>`)
- **Matériel & Build :** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Portes :** [ ] Poids réels chargés (zéro bouchon) · [ ] `basalt explain` UMA ≤ 0.85 du jeu de travail · [ ] Zéro erreur OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multi-tours cohérent + réutilisation du cache de préfixes
- **Métriques :** Préremplissage (`tok/s`) | Décodage (`tok/s`) | TTFT/ITL (`ms`) | Pic UMA (`GB`) | Swap (`MB`) | Lecture SSD en streaming (`GB`) / Taux de succès cache (`%`)
```

</details>

---

## Documentation

> Documentation traduite sous `docs/i18n/` : [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Sujet | Document |
|---|---|
| Installation, prérequis, compilation depuis les sources, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Commandes CLI, options de `serve`, `basalt xray` (`glassbox`), cache de prompt, PV-Tuning | [docs/commands.md](docs/commands.md) |
| API REST : OpenAI, Anthropic, Convertisseur, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, SDK OpenAI, MCP pour Claude Desktop et Cursor | [docs/integrations.md](docs/integrations.md) |
| Modèles vérifiés, pile du Hub `goodmai` et téléchargement | [docs/models.md](docs/models.md) |
| Benchmarks, échelle de code, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Référence Compose, pipelines et décisions cloud | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt pour Mac et liens profonds `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), télémétrie, expériences, auto-entraînement, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Fondements de recherche (95+ articles) et architecture | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Guides cloud (OpenRouter, coût, comparaison de modèles) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Travailler avec des agents IA, feuille de route, confidentialité | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Contribuer et journal des modifications | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Licence

[MIT](LICENSE) © 2026 goodmai

Les poids des modèles ne sont **pas** couverts par cette licence — chaque modèle sur HuggingFace possède ses propres conditions.
