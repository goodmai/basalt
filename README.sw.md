<p align="center"><img src="images/logo.svg" alt="nembo ya basalt" width="128"></p>

# basalt — Mac yako sasa ni maabara ya AI.

> Hudumia, fundisha, fanya quantization, unda muunganiko na chambua LLM huria, VLM, DiT za picha/video/muziki, mifumo ya ugawaji (segmentation), TTS ya neva, ASR na OCR kwenye Apple Silicon. Faili moja ya Swift 6.4 inazungumza **OpenAI API, Anthropic API na MCP**, ikiwa na programu asili ya macOS 27 Liquid Glass juu yake. Hakuna Python wakati wa utekelezaji. Hakuna wingu isipokuwa ukihitaji.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · **Kiswahili** · **[Tovuti — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Haihusiani na [jesdga95/basalt](https://github.com/jesdga95/basalt).** Mradi huu — goodmai/basalt, Swift na MLX kwa Apple Silicon, unaoendelezwa tangu Aprili 2026 — hauhusiani na injini ya ubashiri ya C++/CUDA kwa GPU za NVIDIA iliyochukua jina hilohilo mnamo Oktoba 2026. Tutahamia kwenye jina jipya katika toleo lijalo.

📖 **Monografia 1:** [Mageuzi ya usanifu wa mitandao ya neva, 1958–2027](docs/monograph/evo.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · orodha hakiki [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografia 2:** [Mageuzi ya kihistoria ya mbinu za urekebishaji (fine-tuning) wa mitandao ya neva, 2018–2027](docs/monograph/finetune.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · orodha hakiki [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografia 3:** [Ufasiri kupitia mwingiliano wa sifa na modeli nyongeza, 2006–2027](docs/monograph/additive.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · orodha hakiki [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monografia 4:** [Usanifu wa kawaida wa MoE, uunganishaji wa wataalamu, upandikizaji na udhibiti wa mzunguko wa maisha (2024–2027)](docs/monograph/moe-experts.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · mradi mkuu [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monografia 5:** [Upasuaji wa nafasi ya uzito, abliteration, uondoaji wa maarifa (unlearning) na ufufuo wa maarifa ya biti-4 (2024–2027)](docs/monograph/weight-surgery.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · orodha hakiki [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monografia 6:** [Muhtasari wa Mipaka ya Desemba 2026 — prefill chini ya kipimo cha mchemraba, umakini mwembamba, KV iliyofungwa na uelekezaji salama wa MoE](docs/monograph/frontier-dec2026.sw.md) na Aleksei Boklag, katika lugha 12 ([zote](docs/monograph/README.md)) · orodha hakiki [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monografia 7:** [Taswira ya 3D na makadirio ya nafasi za uzito na miundo ya MoE (2000–2027)](docs/monograph/weight-viz-3d.en.md) na Aleksei Boklag, katika EN na RU ([zote](docs/monograph/README.md)) · orodha hakiki [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monografia 8:** [Mapitio ya Kimataifa ya Mipaka ya AI — makundi 19 katika lugha 11 (Des 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) na Aleksei Boklag, chanzo RU ([zote](docs/monograph/README.md)) · orodha hakiki [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monografia 9:** [AI katika ulimwengu wa 3D/4D, injini za michezo na uundaji wa nafasi-wakati (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) na Aleksei Boklag, chanzo RU ([zote](docs/monograph/README.md)) · orodha hakiki [#1813](https://github.com/goodmai/basalt/issues/1813) · uainishaji [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monografia 10:** [Uboreshaji wa kibinafsi wa kujirudia, uelekezaji wa uamilishaji, abliteration na upunguzaji biti wa mawakala wa kufikiri (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) na Aleksei Boklag, chanzo RU ([zote](docs/monograph/README.md)) · orodha hakiki [#1829](https://github.com/goodmai/basalt/issues/1829) · uainishaji [#1312](https://github.com/goodmai/basalt/issues/1312)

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

<p align="center"><img src="images/models-hive.svg" alt="Modeli huria zinazoendeshwa na basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Huendesha modeli zenye uzito huria kwenye Apple Silicon. Familia zilizothibitishwa kwa logit ziko hapa chini; vifurushi vilivyothibitishwa viko katika <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (tazama <a href="docs/models.md#verified-models">docs/models.md</a>). Modeli za Anthropic zina uzito funge na haziko kwenye mzinga; <i>API</i> ya Anthropic inaungwa mkono ili Claude Code iwasiliane moja kwa moja na modeli za ndani.</sub></p>

**Vitu vitano katika hazina moja:** seva ya ubashiri ya ndani inayozungumza OpenAI/Anthropic/MCP, quantization ya ulimwengu wote ya aina-yoyote-kwenda-yoyote na mafunzo ya LoRA/PV-MACaQ, `basalt compose` ya kutangaza modeli nyingi, darubini hai ya **Model X-Ray (Glass-Box)** (`xray` / `glassbox`), na programu asili ya macOS 27 Liquid Glass.

### Mambo mapya katika v0.22.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 ilifikia wastani wa tokeni 79.18 kwa sekunde katika kazi tatu. Katika uhariri uleule wa msimbo, DFlash2 iliongeza kasi kutoka tokeni 31.68 hadi 74.94 kwa sekunde.

### Mambo mapya katika v0.21.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **LookAtMyQuant (Waves 1–4) na Usawa wa M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** Kikusanya mkoba cha KL, upachikaji wa Softmax-Fisher, urekebishaji wa fikra, RHT Sylvester×Paley na kokwa za Metal SRAM trellis, hifadhi ya NVMe `k2v1`/`k2v1_disk`, Float64 LDLQ, uthibitishaji wa mti wa GDN, na vipakiaji asili vya `OpGraph`/`Turbo4` (**`83.30 tok/s`** kwenye `Turbo4-3.6GB` — **`96.6%`** ya mfadhili `86.26 tok/s`; **`124.09 tok/s`** kwenye `gemma-4-e2b-it-4bit` mbele ya `donor-omlx` `121.44 tok/s`).
- **Mtazamo wa 3D wa Uzito, Step-JEPA na Nadharia za PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Mtazamo mwingiliano wa `BasaltMac` (mbinu 6 za Monograph 7) + zana 4 za MCP `xray_*` (`90` jumla / `55` za majaribio), Step-JEPA ya uti mmoja, na kasi ya `H1`/`H2` (`141.75 tok/s` SLO kwenye PHOTON-16x MACaQ 4-bit).
- **Uimarishaji wa Magnitude, Ukaguzi wa `main` na GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 kwenye GigaChat4-37B-A4B (`70.2%` kukubalika, `26.33 tok/s` SLO, usomaji wa SSD `-59.3%`), sera za akiba SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), ulinzi wa symlink (`DJ-16`), I/O isiyokwama ya Mutex (`DJ-9`), na ulinzi wa ReDoS (`DJ-21`).

### Mambo mapya katika v0.20.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **Gemma-4 PHOTON-16x Asili, Prefill ya Vekta `2.8K tok/s` & Vifurushi vya MACaQ 4/3-bit ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Utekelezaji wa asili wa `PHOTONForCausalLM` (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), prefill ya vekta (`2,704–2,807 tok/s`), ulinzi wa `Conv1d`, hifadhi ya Hessian kwenye `MACaQRefiner`, na vifurushi vya M4 Pro vya **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) na **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **Injini 7 Asili za Chess kwenye Swift SIMD + MLX GPU, Draughts NNUE GM v2 `512×8` & PlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Wakadiriaji wa ndani wa Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover & Searchless, TS-21 INT16 HalfKAv2 + LazySMP, kiunganishi cha bitboard-XOR cha `512×8` Draughts NNUE, na daraja la moja kwa moja la PlayStrategy.org.
- **Mawimbi G–I: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & HF CAS Blobs ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, `ClusteredOutputHead`, `NVFP4`, mtumiaji wa kernel za nje za Metal + `KernelIR`, matriki ya UMA Pareto, utayari wa HY-MT3 chrF++, `MathFrontier`, uelekezaji wa HF AWQ/GPTQ/FP8/AutoRound na utatuzi wa HF CAS blob.

### Mambo mapya katika v0.19.0 ([orodha ya mabadiliko](CHANGELOG.md))

- **Upakiaji-nje wa MoE wa `pread` Bila Kunakili, Kernel za Moto za Metal, `Affine4/8` TensorOps KV na `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Upakiaji-nje wa bamba (slab) za MoE wa ngazi mbili wa GPU+RAM kwa `pread64` wenye uondoaji wa S3-FIFO/LFU/LRU na ngao ya kuzuia uondoaji, `index.json` kali + mihimili ya biti-64, ukaguzi wa ndani wa `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, prefill ya `oq_a8` INT8, kificho cha usawa cha `metalfe` NAX, vipimo vidogo vya bafa zinazozunguka za Cold-L2, `Affine4/8` TensorOps KV, `BoundarySnapshotStore`, `VisionFeatureCache`, marekebisho ya `RotatingKVCache` kwa SWA ya tokeni nyingi, `DFlash2` (`Qwen4-35B-A3B`) shared-IO na `LoopCD`.
- **Uimarishaji wa Uhudumiaji wa Uzalishaji, Kitovu cha Usajili Mwingi, Msimamizi wa Wavuti Nje ya Mtandao na `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (uunganishaji wa kubofya mara 1 wa Claude Code/Codex/OpenCode/Copilot + utayari wa moja kwa moja wa TCP/HTTP), TLS/mTLS, `ForwardFairnessScheduler`, ufutaji wa SSE bila zombie, `IOGPUMemoryGuard`, uthibitishaji wa kukataa-kwa-chaguo-msingi + vizuizi vya SSRF/DFA/param DoS, `ModelScopeHubClient` + vioo maalum + foleni ya SHA-256 inayoweza kuendelezwa + ugunduzi wa Ollama/LM Studio bila kunakili, dashibodi ya 100% nje ya mtandao ya `/admin` + `/admin/chat` (Gridstack, `iogpu.wired_limit_mb`, Ramani ya Joto ya Matumizi ya siku 365, Kianzisha Kipimo), na `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Upau wa Menyu wa Kuzuia Mtetemo, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, usawa wa `556/556` EN/RU L10n).
- **Tokeni za Udhibiti za Ulimwengu Wote, Usawa wa Kuona wa LTX-2.5, CSA+HCA/PhaseKV, Hotuba/Omni ya Uzito Halisi na Linear-SSM, Upandikizaji wa SwiGLU na Mzunguko wa Maisha wa Mtaalamu wa Kawaida ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Ugunduzi wa kiotomatiki wa tokenizer siku ya 0, marekebisho ya hitilafu 7 za usawa wa kuona/3D-VAE za LTX-2.5, ICLR 2027 BF16 FlashAttn backward na FP8/MXFP8 ya kila chaneli `#546`, F5-TTS/CosyVoice3/Moshi/Omni, usawa wa uzito halisi wa RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, upandikizaji wa neva wenye masharti wa SwiGLU, **monografia 6 za utafiti katika lugha 11 (ikijumuisha Kireno na Kikorea)**, na **README katika lugha 12**.
- **Upanuzi wa Michezo Mingi wa TS Solver v3 (`1919` Iliyokadiriwa Lichess Blitz, Bodi 10 za Chess/Draughts/Narde na `TS-23` Mafunzo ya Kiotomatiki ya Marudio, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Uunganishaji bila mzigo wa ziada wa `TS-20` `rsLoRA` DoRA (`100%` ushindi hadi Elo 1754, mchezo wa bodi 10 kwa wakati mmoja), Narde Fupi na Ndefu (`BackgammonNardeEnv` + Expectiminimax ya kete-21 + bodi 10), na uwekaji lebo upya wa DAgger wa marudio ya Lichess unaojitegemea + `SPRTShadowGate` ya ngazi 3.

| Modeli | Muundo | Kiwango |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | umakini wa dirisha-la-kuteleza + kamili, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | umakini mseto wa mstari/kamili, mnene | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | mseto wa conv + umakini, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Mseto wa RDA + NoPE Gated MLA + Helmert mHC + PLE v2, mnene | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Mseto wa RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (wataalamu 128, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Uzinduzi kwa kubofya mara moja (`Run with Basalt` · vifurushi 95+ vilivyothibitishwa kwenye [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Kila kadi ya modeli ina kitufe cha **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) kinachofungua `Basalt.app` kupitia `basalt://run?model=...` au kuchapisha amri halisi ya CLI:

| Modeli / Mfumo | Jukumu na matumizi ya nafasi kwenye Mac ya 24 GB | Uzinduzi |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; `13.2 GB` ikitiririsha), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 GB`, kuona + mazungumzo) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biolojia ya seli moja `CellGemma-E4B` 4-bit PV-MACaQ yenye mlinzi wa msamiati wa jeni | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT ya matumizi ya kila siku kwa mazungumzo, kuona na sauti (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B mnene 3.2 bpw PV-MACaQ kwa Mac za 24 GB (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B mnene 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`, `64–75` tok/s ikiwa na switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE katika `37.7 GB` ikitiririshwa kutoka SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard ternary (`7.4 GB`, `27.1` tok/s ikiwa na `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Mfumo uliopendekezwa wa Compose wa 24 GB (Mazungumzo + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Modeli zaidi zilizothibitishwa (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Modeli / Mfumo | Jukumu na matumizi ya nafasi kwenye Mac ya 24 GB | Uzinduzi |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), iliyothibitishwa kwa golden (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B mnene 4-bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` dhidi ya BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (`10.0 GB`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO native i-quant (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B mseto wa conv + umakini MoE, iliyothibitishwa kwa golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B mseto wa conv/umakini (`156–170` tok/s, kilele cha GPU `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B kuona-lugha (`138–157` tok/s, kilele cha GPU `1.72 GB`, OCR iliyothibitishwa) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | TTS ya neva ya 44.1 kHz katika lugha 43 (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR ya kisimbaji cha kuona yenye vigae rasmi vya 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B mwamuzi wa ndani wa System One (usahihi `98.9%`, `−77%` tokeni za LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Ubashiri, Multimodal na Utiririshaji

- **API za kuweka moja kwa moja kwa zana zako.** Elekeza Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), SDK za OpenAI, Continue, Cline, aider, Claude Desktop, na Cursor (kupitia MCP yenye `--mcp-enable`/`--mcp-disable`) moja kwa moja kwenye Mac yako.
- **Kasi kwenye Apple Silicon ya 24 GB.** Kwenye M4 Pro 24 GB: `Flint-40B-A2.5B` inafikia `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`), na `Ternary Bonsai 2 27B` `27.1` tok/s ikiwa na `--mtp` (`7.4 GB`).
- **Modeli kubwa kuliko RAM, bila swap.** `--expert-streaming` inatiririsha wataalamu wa MoE kutoka NVMe kupitia AIO iliyounganishwa (`Qwen3.6-35B-A3B-8bit` 37.7 GB kwa `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` katika `13.2 GB` kwa `26.5` tok/s), ikiunganishwa na `PromptCache` ya mti wa viambishi awali, quantization ya KV ya biti 2–8 (`kvarn`, `qjl`, `turbo4`, `polar4`), na ubashiri wa kubahatisha wa utafutaji wa prompt (`1.8–3.6×` kwenye uhariri wa msimbo).
- **Mfumo wa multimodal uliothibitishwa kwa uzito halisi.** Mifumo ya nyuma ya picha/video/sauti/kuona iliyothibitishwa kwenye uzito halisi: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, na `DeepSeek-OCR-2`.

Maelezo: [REST API](docs/rest-api.md) · [miunganisho](docs/integrations.md) · [amri na bendera](docs/commands.md) · [modeli](docs/models.md) · [vipimo](docs/benchmarks.md)

## Mafunzo na Quantization

- **Kigeuzi cha ulimwengu wote cha aina-yoyote-kwenda-yoyote (`basalt models convert`).** Badilisha kati ya `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (mnene, MoE, na 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw), na `GSQ-RCO` — imeunganishwa kwa usawa katika CLI, REST `/v1/models/convert*`, na macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning na PV-MACaQ.** Hubadilishana masasisho endelevu ya kipimo/upendeleo na uboreshaji tofauti wa kugeuza wa Hessian juu ya vitalu vya Walsh–Hadamard (sasa ikiharakishwa na kernel ya kugeuza ya Metal iliyounganishwa): kwenye `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` inapunguza RAM kwa `33%` na kuongeza kasi ya decode kwa `+52%` ikiwa na usawa kamili wa Ladder `4/5`.
- **LoRA / PHM / OFT, upandishaji wa `PHOTON` na uhudumiaji uliodhibitiwa ubora.** Endesha `basalt models train`, `distill`, `cluster`, na MCP `train_experts` iliyogawanywa kwa muda ikiwa na urejeshaji wa kiotomatiki wa biti-kwa-biti iwapo KL au perplexity iliyoshikiliwa itashuka.

Maelezo: [amri za mafunzo](docs/commands.md) · [mafunzo binafsi na lango la ubora](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) na Utawala

- **Mifumo ya modeli nyingi ya kutangaza.** Unganisha modeli za ndani na za wingu, uondoaji wa nakala za RAM, hali za `resident` / `on-demand` / `sequential`, kache ya semantiki ya `LANTERN`, lango la idhini ya `HITL` (`/v1/mcp/approvals`), na `SymbolicKnowledgeGraph` katika faili moja ya YAML.
- **Wasifu 117 uliojengewa ndani (Mac za `16–256 GB`).** Pima ukubwa kabla ya kupakua (`basalt compose plan`), zindua kwa amri moja (`basalt compose up 24gb-voice-zonos`), pakia upya tofauti moja kwa moja, na pima kwa njia ya kutangaza (`compose bench`).

Maelezo: [marejeleo ya compose](docs/compose.md) · [mabomba (pipelines)](docs/pipelines.md) · [maamuzi ya wingu](docs/cloud-decisions.md)

## Utafiti: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Uchunguzi wa ndani wa moja kwa moja na Monografia 3 (`28 / 28`).** Kagua modeli zinazoendeshwa kupitia `basalt xray` (`glassbox`), `POST /v1/xray/*`, na MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, hali za kielimu za Belnap `SIXTEEN_3`, wigo wa Marchenko–Pastur, OpenMetrics).
- **Upasuaji unaoweza kurejeshwa (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, na `introspect` — kila badiliko ni tabaka la kumbukumbu linaloweza kutenduliwa lenye TTL na daftari la ukaguzi; uzito kwenye diski hauguswi kamwe.
- **Vipimo vinavyoweza kutekelezwa.** Ngazi rasmi ya uwekaji msimbo yenye hatua 5 (ikijumuisha misheni ya mwezini kutoka Dunia-kwenda-Mwezi), ARC-AGI pass@2, na `TS Solver v3` (umilisi wa ndoo 7 wa **95.0%**).

Maelezo: [Model X-Ray (Glass-Box) na zana za utafiti](docs/research-tools.md) · [misingi ya utafiti (makala 95+)](docs/research-foundations.md) · [vipimo](docs/benchmarks.md)

## Basalt kwa Mac

Programu asili ya macOS 27 Liquid Glass SwiftUI (EN/RU) juu ya injini inayosimamiwa: dirisha la joto la 257 ms, uamsho 0 wakati wa kupumzika, `ConvertModelSheet`, kivinjari cha Hugging Face Xet, Wasifu wa Compose (`⌥⌘C`), sauti ya ndani, ulizo la haraka la `⌥Space`, na viungo vya kubofya mara 1 vya `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Wasifu wa Compose ukiwa amilifu kwenye injini" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — mazungumzo yakiwa na mkaguzi wazi" width="49%"></picture></p>

Maelezo: [Basalt kwa Mac](docs/mac-app.md)

---

## Kuanza haraka

Mahitaji: macOS 27+, Apple Silicon M1–M4, diski ya 2–38 GB kulingana na modeli (ujenzi kutoka msimbo chanzo unahitaji Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; tazama [docs/install.md](docs/install.md)).

**Faili iliyoundwa awali ya Apple Silicon (hakuna Xcode inayohitajika):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew na Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # huchagua modeli inayolingana na Mac yako
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# katika terminal nyingine: Claude Code inayotumia GPU yako ya ndani
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Utiririshaji wa MoE, Compose na Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # wasifu 117 katika Mac za 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Uthibitishaji wa jamii kwa modeli za `> 81B`

Benchi ya majaribio ya mtunzaji ni Mac ya Apple Silicon ya 24 GB, kwa hivyo usanifu unaozidi **jumla ya vigezo 81B** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) unakuja na usawa wa vipimo vya vitengo/vipimo vidogo (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) na unategemea **uendeshaji wa uzito halisi wa jamii** kwenye Mac za 64–512 GB (au mitambo ya `--expert-streaming` yenye NVMe kubwa). Fungua [suala la Uthibitishaji wa Modeli wa Jamii](.github/ISSUE_TEMPLATE/community-model-verification.yml) au ambatisha orodha hakiki hapa chini (mwongozo kamili katika [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Orodha Hakiki ya Uthibitishaji wa Jamii na Kiolezo cha Vipimo (Modeli za &gt; 81B)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] Uzito halisi umepakiwa (sifuri stub) · [ ] `basalt explain` UMA ≤ 0.85 seti ya kazi · [ ] Hitilafu sifuri za OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Mazungumzo ya zamu nyingi yanayolingana + utumiaji tena wa prefix-cache
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Kilele cha UMA (`GB`) | Swap (`MB`) | Usomaji wa SSD wa Utiririshaji (`GB`) / Kiwango cha Kache (`%`)
```

</details>

---

## Nyaraka

> Nyaraka zilizotafsiriwa chini ya `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Mada | Nyaraka |
|---|---|
| Usakinishaji, mahitaji, ujenzi kutoka msimbo chanzo, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Amri za CLI, bendera za `serve`, `basalt xray` (`glassbox`), prompt cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, Converter, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, SDK za OpenAI, MCP kwa Claude Desktop na Cursor | [docs/integrations.md](docs/integrations.md) |
| Modeli zilizothibitishwa, mfumo wa Hub wa `goodmai` na upakuaji | [docs/models.md](docs/models.md) |
| Vipimo, ngazi ya uwekaji msimbo, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Marejeleo ya Compose, mabomba na maamuzi ya wingu | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt kwa Mac na viungo vya kina vya `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetri, majaribio, mafunzo binafsi, distillation | [docs/research-tools.md](docs/research-tools.md) |
| Misingi ya utafiti (makala 95+) na usanifu | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Miongozo ya wingu (OpenRouter, gharama, ulinganisho wa modeli) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Kufanya kazi na maajenti wa AI, ramani ya njia, faragha | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Kuchangia na orodha ya mabadiliko | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Leseni

[MIT](LICENSE) © 2026 goodmai

Uzito wa modeli **haujafunikwa** na leseni hii — kila modeli kwenye HuggingFace ina masharti yake yenyewe.
