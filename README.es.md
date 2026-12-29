<p align="center"><img src="images/logo.svg" alt="logotipo de basalt" width="128"></p>

# basalt — ahora tu Mac es el laboratorio de IA.

> Sirve, entrena, cuantiza, compone e inspecciona LLMs abiertos, VLMs, DiTs de imagen/vídeo/música, modelos de segmentación, TTS neuronal, ASR y OCR en Apple Silicon. Un único binario en Swift 6.4 habla la **API de OpenAI, la API de Anthropic y MCP**, con una app nativa de macOS 27 Liquid Glass encima. Sin Python en tiempo de ejecución. Sin nube salvo que lo pidas.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · **Español** · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Sitio web — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Sin afiliación con [jesdga95/basalt](https://github.com/jesdga95/basalt).** Este proyecto — goodmai/basalt, Swift y MLX para Apple Silicon, en desarrollo desde abril de 2026 — no tiene relación con el motor de inferencia C++/CUDA para GPUs NVIDIA que adoptó el mismo nombre en octubre de 2026. Cambiaremos a un nuevo nombre en una versión posterior.

📖 **Monografía 1:** [Evolución de las arquitecturas de redes neuronales, 1958–2027](docs/monograph/evo.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · lista de verificación [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografía 2:** [Evolución cronológica de los métodos de ajuste fino de redes neuronales, 2018–2027](docs/monograph/finetune.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · lista de verificación [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografía 3:** [Interpretabilidad mediante interacciones de características y modelos aditivos, 2006–2027](docs/monograph/additive.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · lista de verificación [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monografía 4:** [Arquitectura MoE modular, fusión de expertos, injerto y control del ciclo de vida (2024–2027)](docs/monograph/moe-experts.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · épica [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monografía 5:** [Cirugía en el espacio de pesos, abliteración, desaprendizaje y resurrección de conocimiento en 4 bits (2024–2027)](docs/monograph/weight-surgery.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · lista de verificación [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monografía 6:** [Compendio de frontera de diciembre de 2026 — prefill subcúbico, atención dispersa, KV sellado y enrutamiento MoE seguro](docs/monograph/frontier-dec2026.es.md) por Aleksei Boklag, en 12 idiomas ([todos](docs/monograph/README.md)) · lista de verificación [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monografía 7:** [Visualización 3D y proyecciones de espacios de pesos y arquitecturas MoE (2000–2027)](docs/monograph/weight-viz-3d.en.md) por Aleksei Boklag, en EN y RU ([todos](docs/monograph/README.md)) · lista de verificación [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monografía 8:** [Revisión global de frontera de IA — 19 clústeres en 11 idiomas (dic. 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) por Aleksei Boklag, fuente RU ([todos](docs/monograph/README.md)) · lista de verificación [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monografía 9:** [IA en mundos 3D/4D, motores de videojuegos y generación espaciotemporal (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) por Aleksei Boklag, fuente RU ([todos](docs/monograph/README.md)) · lista de verificación [#1813](https://github.com/goodmai/basalt/issues/1813) · taxonomía [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monografía 10:** [Automejora recursiva, direccionamiento de activaciones, abliteración y cuantización de agentes de razonamiento (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) por Aleksei Boklag, fuente RU ([todos](docs/monograph/README.md)) · lista de verificación [#1829](https://github.com/goodmai/basalt/issues/1829) · taxonomía [#1312](https://github.com/goodmai/basalt/issues/1312)

[![Sitio web](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Versión v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI Release](https://img.shields.io/badge/CI%20Release-passing-brightgreen.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Auditoría de seguridad](https://img.shields.io/badge/Security%20Audit-passing-brightgreen.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![Licencia: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Modelos en HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2895%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM cargables](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-84%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Ejecutar con Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Plataforma](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/install.md#install-with-homebrew)
[![Escalera](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/benchmarks.md#benchmarks)

[![Métricas de calidad](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Válvulas de concurrencia](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Pruebas](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Archivos ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Trampas de fallo](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Cadena de suministro](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Logits dorados](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="Modelos abiertos que ejecuta basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Ejecuta modelos de pesos abiertos en Apple Silicon. Familias verificadas por logits más abajo; los paquetes verificados viven en <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (ver <a href="docs/models.md#verified-models">docs/models.md</a>). Los modelos de Anthropic son de pesos cerrados y no están en la colmena; la <i>API</i> de Anthropic es compatible para que Claude Code hable directamente con modelos locales.</sub></p>

**Cinco cosas en un solo repositorio:** un servidor de inferencia local que habla OpenAI/Anthropic/MCP, cuantización universal de cualquiera a cualquiera y entrenamiento LoRA/PV-MACaQ, `basalt compose` declarativo multimodelo, un microscopio en vivo **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) y una app nativa de macOS 27 Liquid Glass.

### Novedades de v0.22.0 ([registro de cambios](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 promedió 79,18 tokens/s en tres tareas. En la misma edición de código pasó de 31,68 a 74,94 tokens/s al activar DFlash2.

### Novedades de v0.21.0 ([registro de cambios](CHANGELOG.md))

- **LookAtMyQuant (Waves 1–4) y paridad en M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** Compilador KL mochila, embeddings Softmax-Fisher, calibración de trazas de razonamiento, RHT Sylvester×Paley y kernels SRAM trellis Metal, `k2v1`/`k2v1_disk` en NVMe, Float64 LDLQ, verificación en árbol GDN y cargadores nativos `OpGraph`/`Turbo4` (**`83.30 tok/s`** en `Turbo4-3.6GB`, **`96.6%`** frente al donante `86.26 tok/s`; **`124.09 tok/s`** en `gemma-4-e2b-it-4bit`, superando a `donor-omlx` `121.44 tok/s`).
- **Observatorio 3D de Pesos, Step-JEPA e hipótesis PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Observatorio interactivo en `BasaltMac` (6 métodos de la Monografía 7) + 4 herramientas MCP `xray_*` (`90` totales / `55` experimentales), Step-JEPA y aceleraciones `H1`/`H2` (`141.75 tok/s` SLO en PHOTON-16x MACaQ 4-bit).
- **Endurecimiento Magnitude, auditoría `main` y GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 en GigaChat4-37B-A4B (`70.2%` aceptación, `26.33 tok/s` SLO, `-59.3%` lecturas SSD), políticas SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), DFA acotado de tool-calls, contención symlink (`DJ-16`), Mutex pipe I/O (`DJ-9`) y guardas ReDoS (`DJ-21`).

### Novedades de v0.20.0 ([registro de cambios](CHANGELOG.md))

- **Gemma-4 PHOTON-16x nativo, prefill vectorizado a `2.8K tok/s` y paquetes MACaQ de 4/3 bits ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Decodificación heterogénea nativa `PHOTONForCausalLM` para Gemma-4 (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), prefill vectorizado (`2,704–2,807 tok/s`), guardia `Conv1d`, Hessianos con búfer en `MACaQRefiner` y paquetes M4 Pro en **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) y **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **7 motores nativos de ajedrez en Swift SIMD + MLX GPU, NNUE de damas GM v2 `512×8` y PlayStrategy en vivo ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Evaluadores Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover y Searchless en proceso, TS-21 INT16 HalfKAv2 + LazySMP, acumulador bitboard-XOR incremental para damas GM v2 `512×8` y puente PlayStrategy.org en vivo.
- **Olas G–I: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto y blobs CAS de HF ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, `ClusteredOutputHead`, `NVFP4`, consumidor de kernels Metal externos + `KernelIR`, matriz Pareto UMA, HY-MT3 chrF++, `MathFrontier`, enrutamiento HF AWQ/GPTQ/FP8/AutoRound y resolución de blobs CAS.

### Novedades de v0.19.0 ([registro de cambios](CHANGELOG.md))

- **Descarga MoE sin copias con `pread`, kernels Metal calientes, KV `Affine4/8` TensorOps y `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Descarga de slabs MoE en dos niveles GPU+RAM con `pread64` con desalojo S3-FIFO/LFU/LRU y escudo anti-desalojo, `index.json` estricto + desplazamientos de 64 bits, autoauditoría `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, prefill INT8 `oq_a8`, canario de paridad NAX `metalfe`, microbenchmarks de búfer rotatorio Cold-L2, KV `Affine4/8` TensorOps, `BoundarySnapshotStore`, `VisionFeatureCache`, corrección SWA multitoken en `RotatingKVCache`, E/S compartida `DFlash2` (`Qwen4-35B-A3B`) y `LoopCD`.
- **Endurecimiento del servicio en producción, hub multirregistro, administración web sin conexión y `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (integración en 1 clic con Claude Code/Codex/OpenCode/Copilot + disponibilidad TCP/HTTP en vivo), TLS/mTLS, `ForwardFairnessScheduler`, cancelación SSE sin zombis, `IOGPUMemoryGuard`, autenticación de denegación por defecto + límites DoS para SSRF/DFA/parámetros, `ModelScopeHubClient` + espejos personalizados + cola SHA-256 reanudable + descubrimiento sin copias de Ollama/LM Studio, panel 100% sin conexión `/admin` + `/admin/chat` (Gridstack, `iogpu.wired_limit_mb`, mapa de calor de uso de 365 días, Benchmark Runner) y `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Menubar antitemblor, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, L10n EN/RU `556/556`).
- **Tokens de control universales, paridad visual de LTX-2.5, CSA+HCA/PhaseKV, Voz/Omni y Linear-SSM con pesos reales, implante SwiGLU y ciclo de vida modular de expertos ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Autodescubrimiento de tokenizador desde el día 0, corrección de 7 errores de paridad visual/3D-VAE en LTX-2.5, retropropagación BF16 FlashAttn ICLR 2027 y FP8/MXFP8 por canal `#546`, F5-TTS/CosyVoice3/Moshi/Omni, paridad con pesos reales para RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, implantación condicional de neuronas SwiGLU, **6 monografías de investigación en 11 idiomas (incluidos portugués y coreano)** y **READMEs en 12 locales**.
- **Expansión multijuego de TS Solver v3 (`1919` Elo en Blitz de Lichess, ajedrez/damas/narde en 10 tableros y autoentrenamiento por repetición `TS-23`, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Fusión sin sobrecarga `TS-20` `rsLoRA` DoRA (`100%` de victorias hasta 1754 Elo, juego simultáneo en 10 tableros), Narde corto y largo (`BackgammonNardeEnv` + Expectiminimax de 21 tiradas + 10 tableros) y reetiquetado autónomo DAgger de repeticiones de Lichess + `SPRTShadowGate` de 3 niveles.

| Modelo | Arquitectura | Referencia |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | ventana deslizante + atención completa, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | atención híbrida lineal/completa, denso | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | híbrido conv + atención, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | RDA híbrido + MLA con compuerta NoPE + Helmert mHC + PLE v2, denso | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | RDA híbrido + MLA con compuerta NoPE + Helmert mHC + SiTU, MoE (128 expertos, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Lanzamiento en un clic (`Run with Basalt` · 95+ paquetes verificados en [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Cada ficha de modelo incluye un botón **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) que abre `Basalt.app` mediante `basalt://run?model=...` o imprime el comando CLI exacto:

| Modelo / Stack | Rol y huella en Mac de 24 GB | Lanzamiento |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · MoE de 35B (`A3B`) PV-MACaQ de 3 bits (`16.1 GB`, `34.3–37.7` tok/s; `13.2 GB` en streaming), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · MoE de 26B (`A4B`) PV-MACaQ de 4 bits (`~15 GB`, visión + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biología unicelular `CellGemma-E4B` PV-MACaQ de 4 bits con guardia de vocabulario génico | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | Modelo diario QAT de 12B para chat, visión y audio (`~7.6 GB`, Escalera `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | Modelo denso de 31B PV-MACaQ a 3.2 bpw para Macs de 24 GB (`15.1 GB`, `14.1` tok/s, Escalera `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | Modelo denso de 27B PV-MACaQ de 3 bits, Escalera `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | MoE de 35B (`A3B`) MACaQ de 3 bits (`14.6 GB`, `64–75` tok/s con switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | MoE de 35B en `37.7 GB` transmitido por streaming desde SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | Ternario Hadamard de 27B (`7.4 GB`, `27.1` tok/s con `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Stack Compose recomendado de 24 GB (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Más modelos verificados (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Modelo / Stack | Rol y huella en Mac de 24 GB | Lanzamiento |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | MoE de 26B (`A4B`), verificado con golden (`14.9 GB`, `56–63` tok/s, Escalera `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | Modelo denso de 27B PV-MACaQ de 4 bits (`15.3 GB`, `11.6` tok/s, KL `0.0145` frente a BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP trellis de 2.5 bpw (`10.0 GB`, PPL a 16k `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO i-quant nativo (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | MoE híbrido conv + atención de 24B, verificado con golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | Híbrido conv/atención de 1.7B (`156–170` tok/s, pico de GPU de `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | Visión-lenguaje de 2B (`138–157` tok/s, pico de GPU de `1.72 GB`, OCR verificado) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | TTS neuronal de 44.1 kHz en 43 idiomas (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR con codificador visual y teselado oficial 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Decisor local System One de 9B (`98.9%` de precisión, `−77%` tokens LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inferencia, multimodalidad y streaming

- **APIs listas para reemplazar en tus herramientas.** Apunta Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), los SDKs de OpenAI, Continue, Cline, aider, Claude Desktop y Cursor (vía MCP con `--mcp-enable`/`--mcp-disable`) directamente hacia tu Mac.
- **Rápido en Apple Silicon de 24 GB.** En M4 Pro de 24 GB: `Flint-40B-A2.5B` alcanza `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Escalera `5/5`) y `Ternary Bonsai 2 27B` `27.1` tok/s con `--mtp` (`7.4 GB`).
- **Modelos más grandes que la RAM, cero swap.** `--expert-streaming` transmite expertos MoE desde NVMe mediante AIO fusionado (`Qwen3.6-35B-A3B-8bit` de 37.7 GB a `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` en `13.2 GB` a `26.5` tok/s), emparejado con árbol de prefijos `PromptCache`, cuantización KV de 2–8 bits (`kvarn`, `qjl`, `turbo4`, `polar4`) y decodificación especulativa por búsqueda en prompt (`1.8–3.6×` en ediciones de código).
- **Pila multimodal verificada con pesos reales.** Backends de imagen/vídeo/audio/visión verificados con pesos reales: `Ideogram-4.6-dev`, `LTX-2.5` (DiT 48L + VAE 3D), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` y `DeepSeek-OCR-2`.

Detalles: [API REST](docs/rest-api.md) · [integraciones](docs/integrations.md) · [comandos y flags](docs/commands.md) · [modelos](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Entrenamiento y cuantización

- **Conversor universal de cualquiera a cualquiera (`basalt models convert`).** Convierte entre `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (denso, MoE y GGUF MoE 3D), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw) y `GSQ-RCO` — conectado de forma idéntica en CLI, REST `/v1/models/convert*` y `ConvertModelSheet` de macOS ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning y PV-MACaQ.** Alterna actualizaciones continuas de escala/sesgo con refinamiento discreto de volteo hessiano sobre bloques de Walsh–Hadamard (ahora acelerado por un kernel Metal fusionado de volteo): en `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` reduce la RAM en `33%` y acelera la decodificación `+52%` con paridad exacta `4/5` en Escalera.
- **LoRA / PHM / OFT, reciclaje ascendente `PHOTON` y servicio controlado por calidad.** Ejecuta `basalt models train`, `distill`, `cluster` y `train_experts` MCP en rodajas temporales con reversión automática bit a bit si la KL o la perplejidad reservada empeoran.

Detalles: [comandos de entrenamiento](docs/commands.md) · [autoentrenamiento y puerta de calidad](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) y gobernanza

- **Sistemas declarativos multimodelo.** Combina modelos locales y en la nube, deduplicación de RAM, modos `resident` / `on-demand` / `sequential`, caché semántica `LANTERN`, puerta de aprobación `HITL` (`/v1/mcp/approvals`) y `SymbolicKnowledgeGraph` en un solo archivo YAML.
- **117 perfiles integrados (Macs de `16–256 GB`).** Dimensiona antes de descargar (`basalt compose plan`), lanza en un comando (`basalt compose up 24gb-voice-zonos`), recarga diffs en caliente y ejecuta benchmarks declarativamente (`compose bench`).

Detalles: [referencia de Compose](docs/compose.md) · [pipelines](docs/pipelines.md) · [decisiones en la nube](docs/cloud-decisions.md)

## Investigación: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Introspección en vivo y Monografía 3 (`28 / 28`).** Inspecciona modelos en ejecución vía `basalt xray` (`glassbox`), `POST /v1/xray/*` y MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, estados epistémicos `SIXTEEN_3` de Belnap, espectros de Marchenko–Pastur, OpenMetrics).
- **Cirugía reversible (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` e `introspect` — cada cambio es una superposición reversible en memoria con TTL y diario de auditoría; los pesos en disco nunca se tocan.
- **Benchmarks ejecutables.** Escalera oficial de programación de 5 peldaños (incluida la misión lunar Tierra-Luna), ARC-AGI pass@2 y `TS Solver v3` (**95.0%** de dominio en 7 categorías).

Detalles: [Model X-Ray (Glass-Box) y herramientas de investigación](docs/research-tools.md) · [fundamentos de investigación (95+ artículos)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md)

## Basalt para Mac

App nativa de macOS 27 en SwiftUI Liquid Glass (EN/RU) sobre un motor supervisado: ventana en caliente en 257 ms, 0 despertares en reposo, `ConvertModelSheet`, explorador Hugging Face Xet, Perfiles Compose (`⌥⌘C`), voz local, consulta rápida `⌥Space` y enlaces en 1 clic `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — perfil Compose activo en el motor" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat con el inspector abierto" width="49%"></picture></p>

Detalles: [Basalt para Mac](docs/mac-app.md)

---

## Inicio rápido

Requisitos: macOS 27+, Apple Silicon M1–M4, 2–38 GB de disco según el modelo (las compilaciones desde código fuente requieren Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; consulta [docs/install.md](docs/install.md)).

**Binario precompilado para Apple Silicon (no requiere Xcode):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew y Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # elige un modelo que quepa en tu Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# en otra terminal: Claude Code respaldado por tu GPU local
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Streaming MoE, Compose y Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 perfiles para Macs de 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Verificación comunitaria para modelos `> 81B`

El banco de pruebas de los mantenedores es un Mac Apple Silicon de 24 GB, por lo que las arquitecturas que superan los **81B parámetros totales** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) se entregan con paridad unitaria/de microdatos (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) y dependen de **ejecuciones comunitarias con pesos reales** en Macs de 64–512 GB (o equipos `--expert-streaming` con NVMe amplio). Abre una [incidencia de Verificación Comunitaria de Modelos](.github/ISSUE_TEMPLATE/community-model-verification.yml) o adjunta la lista de verificación siguiente (guía completa en [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Lista de verificación comunitaria y plantilla de métricas (Modelos &gt; 81B)</summary>

```markdown
- **Modelo y cuantización:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware y compilación:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Puertas:** [ ] Pesos reales cargados (cero stub) · [ ] `basalt explain` UMA ≤ 0.85 conjunto de trabajo · [ ] Cero errores OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multiturno coherente + reutilización de caché de prefijos
- **Métricas:** Prefill (`tok/s`) | Decodificación (`tok/s`) | TTFT/ITL (`ms`) | Pico UMA (`GB`) | Swap (`MB`) | Lectura SSD en streaming (`GB`) / Tasa de acierto de caché (`%`)
```

</details>

---

## Documentación

> Documentación localizada en `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Tema | Documento |
|---|---|
| Instalación, requisitos, compilación desde código fuente, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Comandos CLI, flags de `serve`, `basalt xray` (`glassbox`), caché de prompts, PV-Tuning | [docs/commands.md](docs/commands.md) |
| API REST: OpenAI, Anthropic, Conversor, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, SDKs de OpenAI, MCP para Claude Desktop y Cursor | [docs/integrations.md](docs/integrations.md) |
| Modelos verificados, pila del Hub `goodmai` y descarga | [docs/models.md](docs/models.md) |
| Benchmarks, escalera de programación, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Referencia de Compose, pipelines y decisiones en la nube | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt para Mac y enlaces profundos `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetría, experimentos, autoentrenamiento, destilación | [docs/research-tools.md](docs/research-tools.md) |
| Fundamentos de investigación (95+ artículos) y arquitectura | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Guías en la nube (OpenRouter, coste, comparación de modelos) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Trabajo con agentes de IA, hoja de ruta, privacidad | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Contribuir y registro de cambios | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Licencia

[MIT](LICENSE) © 2026 goodmai

Los pesos de los modelos **no** están cubiertos por esta licencia — cada modelo en HuggingFace tiene sus propios términos.
