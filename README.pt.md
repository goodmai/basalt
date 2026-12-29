<p align="center"><img src="images/logo.svg" alt="logotipo do basalt" width="128"></p>

# basalt — o seu Mac agora é o laboratório de IA.

> Sirva, treine, quantize, componha e disseque LLMs abertos, VLMs, DiTs de imagem/vídeo/música, modelos de segmentação, TTS neural, ASR e OCR no Apple Silicon. Um único binário Swift 6.4 fala a **API OpenAI, a API Anthropic e MCP**, com um app nativo macOS 27 Liquid Glass por cima. Sem Python em tempo de execução. Sem nuvem, a menos que você peça.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · **Português** · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Sem afiliação com [jesdga95/basalt](https://github.com/jesdga95/basalt).** Este projeto — goodmai/basalt, Swift e MLX para Apple Silicon, em desenvolvimento desde abril de 2026 — não tem relação com o motor de inferência C++/CUDA para GPUs NVIDIA que adotou o mesmo nome em outubro de 2026. Mudaremos para um novo nome em uma versão futura.

📖 **Monografia 1:** [Evolução das arquiteturas de redes neurais, 1958–2027](docs/monograph/evo.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · checklist [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monografia 2:** [Evolução cronológica dos métodos de fine-tuning de redes neurais, 2018–2027](docs/monograph/finetune.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · checklist [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monografia 3:** [Interpretabilidade via interações de atributos e modelos aditivos, 2006–2027](docs/monograph/additive.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · checklist [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monografia 4:** [Arquitetura MoE modular, fusão de especialistas, enxertia e controle de ciclo de vida (2024–2027)](docs/monograph/moe-experts.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · épico [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monografia 5:** [Cirurgia no espaço de pesos, abliteração, desaprendizado e ressurreição de conhecimento em 4 bits (2024–2027)](docs/monograph/weight-surgery.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · checklist [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monografia 6:** [Resumo de Fronteira de Dezembro de 2026 — prefill subcúbico, atenção esparsa, KV selado e roteamento MoE seguro](docs/monograph/frontier-dec2026.pt.md) por Aleksei Boklag, em 12 idiomas ([todos](docs/monograph/README.md)) · checklist [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monografia 7:** [Visualização 3D e projeções de espaços de pesos e arquiteturas MoE (2000–2027)](docs/monograph/weight-viz-3d.en.md) por Aleksei Boklag, em EN e RU ([todos](docs/monograph/README.md)) · checklist [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monografia 8:** [Revisão Global de Fronteira de IA — 19 clusters em 11 idiomas (dez. 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) por Aleksei Boklag, fonte RU ([todos](docs/monograph/README.md)) · checklist [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monografia 9:** [IA em mundos 3D/4D, motores de jogos e geração espaço-temporal (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) por Aleksei Boklag, fonte RU ([todos](docs/monograph/README.md)) · checklist [#1813](https://github.com/goodmai/basalt/issues/1813) · taxonomia [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monografia 10:** [Autoaperfeiçoamento recursivo, direcionamento de ativações, abliteração e quantização de agentes de raciocínio (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) por Aleksei Boklag, fonte RU ([todos](docs/monograph/README.md)) · checklist [#1829](https://github.com/goodmai/basalt/issues/1829) · taxonomia [#1312](https://github.com/goodmai/basalt/issues/1312)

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

<p align="center"><img src="images/models-hive.svg" alt="Modelos abertos que o basalt executa: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Executa modelos de pesos abertos no Apple Silicon. Famílias verificadas por logits abaixo; pacotes verificados ficam em <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (veja <a href="docs/models.md#verified-models">docs/models.md</a>). Os modelos da Anthropic são de pesos fechados e não estão na colmeia; a <i>API</i> Anthropic é suportada para que o Claude Code fale diretamente com modelos locais.</sub></p>

**Cinco coisas em um único repositório:** um servidor de inferência local que fala OpenAI/Anthropic/MCP, quantização universal any-to-any e treinamento LoRA/PV-MACaQ, `basalt compose` declarativo multimodelo, um microscópio ao vivo **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) e um app nativo macOS 27 Liquid Glass.

### Novidades na v0.22.0 ([changelog](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — O DFlash2 atingiu em média 79,18 tokens/s em três tarefas. Na mesma edição de código, a taxa passou de 31,68 para 74,94 tokens/s com o DFlash2.

### Novidades na v0.21.0 ([changelog](CHANGELOG.md))

- **LookAtMyQuant (Waves 1–4) e paridade solo no M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** Compilador mochila KL, embeddings Softmax-Fisher, calibração de traces de raciocínio, RHT Sylvester×Paley e kernels Metal trellis SRAM, `k2v1`/`k2v1_disk` em NVMe, Float64 LDLQ, verificação em árvore GDN e loaders nativos `OpGraph`/`Turbo4` (**`83.30 tok/s`** em `Turbo4-3.6GB`, **`96.6%`** do doador `86.26 tok/s`; **`124.09 tok/s`** em `gemma-4-e2b-it-4bit`, à frente do `donor-omlx` `121.44 tok/s`).
- **Observatório 3D de Pesos, Step-JEPA e hipóteses PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Observatório interativo `BasaltMac` (6 métodos da Monografia 7) + 4 ferramentas MCP `xray_*` (`90` totais / `55` experimentais), Step-JEPA unificado e acelerações `H1`/`H2` (`141.75 tok/s` SLO em PHOTON-16x MACaQ 4-bit).
- **Blindagem Magnitude, auditoria `main` e GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 no GigaChat4-37B-A4B (`70.2%` aceitação, `26.33 tok/s` SLO, `-59.3%` leituras SSD), políticas SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), DFA limitado de tool-calls, contenção symlink (`DJ-16`), Mutex pipe I/O (`DJ-9`) e guardas ReDoS (`DJ-21`).

### Novidades na v0.20.0 ([changelog](CHANGELOG.md))

- **Gemma-4 PHOTON-16x Nativo, Prefill Vetorizado a `2.8K tok/s` & Pacotes MACaQ 4/3 bits ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Runtime heterogêneo nativo `PHOTONForCausalLM` para Gemma-4 (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), prefill vetorizado (`2,704–2,807 tok/s`), proteção `Conv1d`, hessianos em buffer no `MACaQRefiner` e pacotes verificados no M4 Pro em **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) e **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **7 Motores Nativos de Xadrez em Swift SIMD + MLX GPU, NNUE de Damas GM v2 `512×8` & PlayStrategy ao Vivo ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Avaliadores em processo Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover e Searchless, TS-21 INT16 HalfKAv2 + LazySMP, acumulador bitboard-XOR incremental para damas `512×8` e ponte ao vivo PlayStrategy.org.
- **Ondas G–I Frontier: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & Blobs CAS HF ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, CLI `ClusteredOutputHead`, `NVFP4`, consumidor de kernels Metal externos + `KernelIR`, matriz Pareto UMA, HY-MT3 chrF++, `MathFrontier`, roteamento HF AWQ/GPTQ/FP8/AutoRound e resolução de blobs CAS.

### Novidades na v0.19.0 ([changelog](CHANGELOG.md))

- **Offload de MoE Zero-Copy com `pread`, Kernels Metal Quentes, KV `Affine4/8` TensorOps e `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Offload de slabs MoE em duas camadas GPU+RAM com `pread64`, despejo S3-FIFO/LFU/LRU e escudo antidespejo, `index.json` estrito + deslocamentos de 64 bits, autoauditoria `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, prefill INT8 `oq_a8`, canário de paridade NAX `metalfe`, microbenchmarks Cold-L2 com buffer rotativo, KV `Affine4/8` TensorOps, `BoundarySnapshotStore`, `VisionFeatureCache`, correção SWA multitoken em `RotatingKVCache`, `DFlash2` (`Qwen4-35B-A3B`) com E/S compartilhada e `LoopCD`.
- **Endurecimento de Serving em Produção, Hub Multirregistro, Web Admin Offline e `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (integração em 1 clique para Claude Code/Codex/OpenCode/Copilot + prontidão TCP/HTTP ao vivo), TLS/mTLS, `ForwardFairnessScheduler`, cancelamento SSE sem zumbis, `IOGPUMemoryGuard`, autenticação deny-by-default + limites contra SSRF/DFA/DoS por parâmetros, `ModelScopeHubClient` + espelhos personalizados + fila SHA-256 retomável + descoberta zero-copy de Ollama/LM Studio, painel `/admin` + `/admin/chat` 100% offline (Gridstack, `iogpu.wired_limit_mb`, mapa de calor de uso de 365 dias, executor de benchmarks) e `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, barra de menu antijitter, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, paridade L10n `556/556` EN/RU).
- **Tokens de Controle Universais, Paridade Visual do LTX-2.5, CSA+HCA/PhaseKV, Fala/Omni e Linear-SSM com Pesos Reais, Implante SwiGLU e Ciclo de Vida Modular de Especialistas ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Autodescoberta de tokenizadores no dia zero, correção de 7 bugs de paridade visual/3D-VAE no LTX-2.5, backward FlashAttn BF16 da ICLR 2027 e FP8/MXFP8 por canal `#546`, F5-TTS/CosyVoice3/Moshi/Omni, paridade com pesos reais para RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, implantação condicional de neurônios SwiGLU, **6 monografias de pesquisa em 11 idiomas (incluindo português e coreano)** e **READMEs em 12 idiomas**.
- **Expansão Multijogo do TS Solver v3 (`1919` Blitz Ranqueado no Lichess, Xadrez/Damas/Narde em 10 Tabuleiros e Autotreinamento por Replay `TS-23`, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Mesclagem sem sobrecarga `TS-20` `rsLoRA` DoRA (`100%` de vitórias até 1754 Elo, jogo simultâneo em 10 tabuleiros), Narde Curto e Longo (`BackgammonNardeEnv` + Expectiminimax de 21 rolagens + 10 tabuleiros) e rerrotulagem autônoma DAgger de replays do Lichess + `SPRTShadowGate` de 3 níveis.

| Modelo | Arquitetura | Referência |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | atenção por janela deslizante + atenção completa, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | atenção híbrida linear/completa, denso | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | híbrido conv + atenção, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | RDA Híbrido + NoPE Gated MLA + Helmert mHC + PLE v2, denso | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | RDA Híbrido + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 especialistas, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Inicialização com um clique (`Run with Basalt` · 95+ pacotes verificados em [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Cada cartão de modelo traz um botão **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) que abre o `Basalt.app` via `basalt://run?model=...` ou imprime o comando exato da CLI:

| Modelo / Stack | Função e consumo em um Mac de 24 GB | Iniciar |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · MoE 35B (`A3B`) 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; `13.2 GB` com streaming), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · MoE 26B (`A4B`) 4-bit PV-MACaQ (`~15 GB`, visão + chat) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biologia unicelular `CellGemma-E4B` 4-bit PV-MACaQ com guarda de vocabulário gênico | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT para uso diário em chat, visão e áudio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | Denso 31B 3.2 bpw PV-MACaQ para Macs de 24 GB (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | Denso 27B 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | MoE 35B (`A3B`) 3-bit MACaQ (`14.6 GB`, `64–75` tok/s com switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | MoE 35B em `37.7 GB` transmitido do SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | Ternário de Hadamard 27B (`7.4 GB`, `27.1` tok/s com `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Stack Compose recomendado de 24 GB (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Mais modelos verificados (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Modelo / Stack | Função e consumo em um Mac de 24 GB | Iniciar |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | MoE 26B (`A4B`), verificado por golden (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | Denso 27B 4-bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | Treliça QTIP 2.5 bpw de 27B (`10.0 GB`, PPL 16k `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | i-quant nativo GSQ-RCO de 27B (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | MoE híbrido conv + atenção de 24B, verificado por golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | Híbrido conv/atenção de 1.7B (`156–170` tok/s, pico de GPU `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | Visão-linguagem de 2B (`138–157` tok/s, pico de GPU `1.72 GB`, OCR verificado) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | TTS neural a 44.1 kHz em 43 idiomas (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR com encoder de visão e fatiamento oficial 768 (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Decisor local Sistema Um de 9B (`98.9%` acc, `−77%` tokens de LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inferência, Multimodal e Streaming

- **APIs prontas para suas ferramentas.** Aponte o Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), SDKs da OpenAI, Continue, Cline, aider, Claude Desktop e Cursor (via MCP com `--mcp-enable`/`--mcp-disable`) diretamente para o seu Mac.
- **Rápido em Apple Silicon de 24 GB.** No M4 Pro 24 GB: `Flint-40B-A2.5B` atinge `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`) e `Ternary Bonsai 2 27B` `27.1` tok/s com `--mtp` (`7.4 GB`).
- **Modelos maiores que a RAM, zero swap.** `--expert-streaming` transmite especialistas MoE do NVMe via AIO coalescido (`Qwen3.6-35B-A3B-8bit` 37.7 GB a `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` em `13.2 GB` a `26.5` tok/s), combinado com `PromptCache` em árvore de prefixos, quantização de KV de 2–8 bits (`kvarn`, `qjl`, `turbo4`, `polar4`) e decodificação especulativa por busca no prompt (`1.8–3.6×` em edições de código).
- **Stack multimodal verificado com pesos reais.** Backends de imagem/vídeo/áudio/visão verificados com pesos reais: `Ideogram-4.6-dev`, `LTX-2.5` (DiT 48L + VAE 3D), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` e `DeepSeek-OCR-2`.

Detalhes: [API REST](docs/rest-api.md) · [integrações](docs/integrations.md) · [comandos e flags](docs/commands.md) · [modelos](docs/models.md) · [benchmarks](docs/benchmarks.md)

## Treinamento e Quantização

- **Conversor universal any-to-any (`basalt models convert`).** Converta entre `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (denso, MoE e MoE 3D GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw) e `GSQ-RCO` — conectado de forma idêntica entre CLI, REST `/v1/models/convert*` e `ConvertModelSheet` no macOS ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning e PV-MACaQ.** Alterna atualizações contínuas de escala/viés com refinamento discreto de flips por Hessiana sobre blocos de Walsh–Hadamard (agora acelerado por um kernel Metal fundido de flip): no `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` reduz a RAM em `33%` e acelera a decodificação em `+52%` com paridade exata de `4/5` na Ladder.
- **LoRA / PHM / OFT, upcycling `PHOTON` e serving com porta de qualidade.** Execute `basalt models train`, `distill`, `cluster` e `train_experts` via MCP com fatiamento de tempo, com rollback automático bit a bit se a KL ou perplexidade em conjunto reservado regredir.

Detalhes: [comandos de treinamento](docs/commands.md) · [autotreinamento e porta de qualidade](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) e Governança

- **Sistemas multimodelo declarativos.** Combine modelos locais e na nuvem, deduplicação de RAM, modos `resident` / `on-demand` / `sequential`, cache semântico `LANTERN`, porta de aprovação `HITL` (`/v1/mcp/approvals`) e `SymbolicKnowledgeGraph` em um único arquivo YAML.
- **117 perfis integrados (Macs de `16–256 GB`).** Dimensione antes de baixar (`basalt compose plan`), inicie com um comando (`basalt compose up 24gb-voice-zonos`), aplique diffs com recarga a quente e faça benchmarks de forma declarativa (`compose bench`).

Detalhes: [referência do compose](docs/compose.md) · [pipelines](docs/pipelines.md) · [decisões na nuvem](docs/cloud-decisions.md)

## Pesquisa: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Introspecção ao vivo e Monografia 3 (`28 / 28`).** Inspecione modelos em execução via `basalt xray` (`glassbox`), `POST /v1/xray/*` e MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, estados epistêmicos `SIXTEEN_3` de Belnap, espectros de Marchenko–Pastur, OpenMetrics).
- **Cirurgia reversível (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare` e `introspect` — toda alteração é uma sobreposição em memória reversível com TTL e registro de auditoria; os pesos em disco nunca são tocados.
- **Benchmarks executáveis.** Escada oficial de codificação de 5 degraus (incluindo missão lunar Terra-à-Lua), ARC-AGI pass@2 e `TS Solver v3` (**95.0%** de domínio em 7 categorias).

Detalhes: [Model X-Ray (Glass-Box) e ferramentas de pesquisa](docs/research-tools.md) · [bases de pesquisa (95+ artigos)](docs/research-foundations.md) · [benchmarks](docs/benchmarks.md)

## Basalt para Mac

App nativo SwiftUI Liquid Glass para macOS 27 (EN/RU) sobre um motor supervisionado: janela quente em 257 ms, 0 despertares ociosos, `ConvertModelSheet`, navegador Hugging Face Xet, Perfis Compose (`⌥⌘C`), voz local, pergunta rápida `⌥Space` e links de 1 clique `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — perfil Compose ativo no motor" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — chat com o inspetor aberto" width="49%"></picture></p>

Detalhes: [Basalt para Mac](docs/mac-app.md)

---

## Início rápido

Requisitos: macOS 27+, Apple Silicon M1–M4, 2–38 GB de disco dependendo do modelo (compilações a partir do código-fonte exigem Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; veja [docs/install.md](docs/install.md)).

**Binário pré-compilado para Apple Silicon (sem necessidade de Xcode):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew e Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # escolhe um modelo adequado ao seu Mac
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# em outro terminal: Claude Code apoiado pela sua GPU local
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Streaming de MoE, Compose e Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 perfis em Macs de 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Verificação comunitária para modelos `> 81B`

A bancada de testes do mantenedor é um Mac Apple Silicon de 24 GB, portanto arquiteturas que excedem **81B parâmetros totais** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) são entregues com paridade unitária/tiny-fixture (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) e dependem de **execuções comunitárias com pesos reais** em Macs de 64–512 GB (ou rigs `--expert-streaming` com NVMe grande). Abra uma [issue de Verificação Comunitária de Modelo](.github/ISSUE_TEMPLATE/community-model-verification.yml) ou anexe a checklist abaixo (guia completo em [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Checklist de Verificação Comunitária e Modelo de Métricas (&gt; Modelos 81B)</summary>

```markdown
- **Modelo e Quantização:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware e Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Portões:** [ ] Pesos reais carregados (zero stub) · [ ] `basalt explain` UMA ≤ 0.85 do conjunto de trabalho · [ ] Zero erros de OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multiturno coerente + reuso de prefix-cache
- **Métricas:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Pico UMA (`GB`) | Swap (`MB`) | Leitura SSD em Streaming (`GB`) / Acerto de Cache (`%`)
```

</details>

---

## Documentação

> Documentação localizada em `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Tópico | Documento |
|---|---|
| Instalação, requisitos, compilação a partir do código-fonte, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Comandos CLI, flags de `serve`, `basalt xray` (`glassbox`), prompt cache, PV-Tuning | [docs/commands.md](docs/commands.md) |
| API REST: OpenAI, Anthropic, Conversor, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, SDKs da OpenAI, MCP para Claude Desktop e Cursor | [docs/integrations.md](docs/integrations.md) |
| Modelos verificados, stack no Hub `goodmai` e download | [docs/models.md](docs/models.md) |
| Benchmarks, escada de codificação, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Referência do Compose, pipelines e decisões na nuvem | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt para Mac e deep links `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetria, experimentos, autotreinamento, destilação | [docs/research-tools.md](docs/research-tools.md) |
| Bases de pesquisa (95+ artigos) e arquitetura | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Guias de nuvem (OpenRouter, custo, comparação de modelos) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Trabalho com agentes de IA, roadmap, privacidade | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Contribuição e changelog | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Licença

[MIT](LICENSE) © 2026 goodmai

Os pesos dos modelos **não** são cobertos por esta licença — cada modelo no HuggingFace possui seus próprios termos.
