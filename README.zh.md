<p align="center"><img src="images/logo.svg" alt="basalt 标志" width="128"></p>

# basalt — 现在，你的 Mac 就是 AI 实验室。

> 在 Apple Silicon 上部署服务、训练、量化、编排并剖析开源 LLM、VLM、图像/视频/音乐 DiT、分割、神经 TTS、ASR 及 OCR 模型。单个 Swift 6.4 二进制文件即可原生支持 **OpenAI API、Anthropic API 与 MCP**，并配备原生 macOS 27 Liquid Glass 应用。运行时无需 Python；除非你主动指定，否则绝不依赖云端。

[English](README.md) · [Русский](README.ru.md) · **中文** · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[官网 — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **与 [jesdga95/basalt](https://github.com/jesdga95/basalt) 无关。** 本项目（goodmai/basalt，面向 Apple Silicon 的 Swift 与 MLX 项目，自 2026 年 4 月起开发）与 2026 年 10 月起采用相同名称、面向 NVIDIA GPU 的 C++/CUDA 推理引擎没有任何关联。我们将在后续版本中更换为新名称。

📖 **专题论文 1：** [神经网络架构的演进，1958–2027](docs/monograph/evo.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 清单 [#816](https://github.com/goodmai/basalt/issues/816)

📖 **专题论文 2：** [神经网络微调方法的时间线演进，2018–2027](docs/monograph/finetune.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 清单 [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **专题论文 3：** [通过特征交互与加性模型实现可解释性，2006–2027](docs/monograph/additive.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 清单 [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **专题论文 4：** [模块化 MoE 架构、专家合并、嫁接与生命周期控制（2024–2027）](docs/monograph/moe-experts.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 史诗议题 [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **专题论文 5：** [权重空间外科手术、消融解除、遗忘学习与 4-bit 知识复苏（2024–2027）](docs/monograph/weight-surgery.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 清单 [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **专题论文 6：** [2026 年 12 月前沿文摘 — 亚三次方 Prefill、稀疏注意力、封装 KV 与安全 MoE 路由](docs/monograph/frontier-dec2026.zh.md)，作者 Aleksei Boklag，提供 12 种语言版本（[全部版本](docs/monograph/README.md)） · 清单 [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **专题论文 7：** [权重空间与 MoE 架构的三维可视化与投影（2000–2027）](docs/monograph/weight-viz-3d.en.md)，作者 Aleksei Boklag，提供英/俄双语版本（[全部版本](docs/monograph/README.md)） · 清单 [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **专题论文 8：** [全球 AI 前沿综述 — 11 种语言 19 大聚类（2026 年 12 月–2027）](docs/monograph/frontier-dec2026-2027.ru.md)，作者 Aleksei Boklag，俄语原文（[全部版本](docs/monograph/README.md)） · 清单 [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **专题论文 9：** [3D/4D 世界、游戏引擎与时空生成中的 AI（2025–2027）](docs/monograph/worlds-3d-4d.ru.md)，作者 Aleksei Boklag，俄语原文（[全部版本](docs/monograph/README.md)） · 清单 [#1813](https://github.com/goodmai/basalt/issues/1813) · 分类体系 [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **专题论文 10：** [递归自我改进、激活引导、消融解除与推理智能体量化（2026–2027）](docs/monograph/rsi-steering-abliteration-quant.ru.md)，作者 Aleksei Boklag，俄语原文（[全部版本](docs/monograph/README.md)） · 清单 [#1829](https://github.com/goodmai/basalt/issues/1829) · 分类体系 [#1312](https://github.com/goodmai/basalt/issues/1312)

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

<p align="center"><img src="images/models-hive.svg" alt="basalt 运行的开源模型：Qwen、Gemma、Ornith、gpt-oss、DeepSeek、Llama" width="240"></p>
<p align="center"><sub>在 Apple Silicon 上运行开放权重模型。以下为经过 Logit 验证的家族；已验证模型包位于 <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>（参见 <a href="docs/models.md#verified-models">docs/models.md</a>）。Anthropic 的模型为闭源权重且不在支持矩阵中；但本项目支持 Anthropic <i>API</i>，因此 Claude Code 可直接对接本地模型。</sub></p>

**一个仓库包含五大核心能力：** 支持 OpenAI/Anthropic/MCP 的本地推理服务器、通用任意格式互转量化与 LoRA/PV-MACaQ 训练、声明式多模型编排 `basalt compose`、实时**模型 X-Ray（玻璃盒）**（`xray` / `glassbox`）显微镜，以及原生 macOS 27 Liquid Glass 应用。

### v0.22.0 更新亮点（[更新日志](CHANGELOG.md)）

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 在三项任务中的平均速度为 79.18 token/秒。同一代码编辑任务中，启用 DFlash2 后速度从 31.68 提升至 74.94 token/秒。

### v0.21.0 更新亮点（[更新日志](CHANGELOG.md)）

- **LookAtMyQuant（Wave 1–4）与 M4 Pro 单机对比实测（[#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)）。** KL 背包编译器、Softmax-Fisher 分桶词嵌入、思维链校准、Sylvester×Paley RHT 与 SRAM 网格 Metal 内核、`k2v1`/`k2v1_disk` NVMe KV 溢写、嵌套多比特权重/KV、Float64 LDLQ、GDN 树状投机验证以及原生 `OpGraph`/`Turbo4` 加载器（`Turbo4-3.6GB` 纯解码 **`83.30 tok/s`**，达原版 **`96.6%`**；`gemma-4-e2b-it-4bit` **`124.09 tok/s`** 领先 `donor-omlx` 的 `121.44 tok/s`）。
- **3D 权重观测台、Step-JEPA 与 PHOTON 解码假设（[#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)）。** `BasaltMac` 交互式 3D 权重空间与 MoE 路由观测台（Loss Landscape、TDA Mapper、RMT Spectrum、M-PHATE 轨迹、异常值对比、MoE 与空间分布）+ 4 个 `xray_*` MCP 工具（总计 90 / 实验 55），单主干 Step-JEPA 潜空间推理，以及 `H1`/`H2` PHOTON 加速（PHOTON-16x MACaQ 4-bit 达 `141.75 tok/s` SLO）。
- **Magnitude 生产加固、`main` 全量审计与 GigaChat4 DFlash2 + SIEVE/PSR（[#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)）。** GigaChat4-37B-A4B DFlash2 接受率 `70.2%`（`26.33 tok/s` SLO，峰值 `35.76 tok/s`，SSD 读取 `-59.3%`）、SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR（`Qwen3-Coder-Next` `14.74 tok/s` SLO）、有界 tool-call DFA、PGID 隔离、符号链接容器防逃逸（`DJ-16`）、无锁阻塞 Mutex 管道 I/O（`DJ-9`）与 ReDoS 防护（`DJ-21`）。

### v0.20.0 更新亮点（[更新日志](CHANGELOG.md)）

- **原生 Gemma-4 PHOTON-16x 运行时、向量化 `2.8K tok/s` Prefill 与 MACaQ 4/3-bit 量化包（[#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)）。** 原生异构 `PHOTONForCausalLM` 解码（`k_eq_v`、`v_norm`、`ProportionalRoPE`、`bos_latent`、`fourNormBlock`）、分块向量化编码器 Prefill（`2,704–2,807 tok/s`）、3D `Conv1d` 量化保护、有界内存 `MACaQRefiner` Hessian 缓冲，以及 M4 Pro 实测 **4-bit**（`8.40 GB`、`131.4 tok/s`、`35K` 峰值 `10.06 GB`）与 **3-bit**（`6.91 GB`、`139.4 tok/s`、`35K` 峰值 `8.49 GB`）发布包。
- **7 个进程内 Swift SIMD + MLX GPU 国际象棋评估器、GM v2 `512×8` 国际跳棋 NNUE 与实时 PlayStrategy（[#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)）。** 集成 Stockfish、Lc0、Maia、Maia-2、Berserk、Koivisto、Clover 与 Searchless 评估器，TS-21 INT16 HalfKAv2 + LazySMP、增量 bitboard-XOR `512×8` 跳棋 NNUE、`--draughts-time-ms` 及 PlayStrategy.org 实时桥接。
- **Wave G–I 前沿特性：Turbo/Looped PHOTON、Qwen4 Engram、NVFP4、KernelIR、量化帕累托与 HF CAS Blobs（[#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)）。** 新增 Turbo/Looped PHOTON、Qwen4 Engram PLE、`ClusteredOutputHead` CLI、`NVFP4`、外部 Metal 内核消费者 + `KernelIR`、UMA 帕累托矩阵、HY-MT3 chrF++ 就绪检查、`MathFrontier`、HF AWQ/GPTQ/FP8/AutoRound 路由与 HF Hub 共享 CAS blob 解析。

### v0.19.0 更新亮点（[更新日志](CHANGELOG.md)）

- **零拷贝 `pread` MoE 卸载、热 Metal 内核、`Affine4/8` TensorOps KV 与 `DFlash2`/`LoopCD`（[#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)）。** 双层 GPU+RAM `pread64` MoE 分片卸载，支持 S3-FIFO/LFU/LRU 淘汰与防淘汰保护；严格的 `index.json` + 64 位偏移量、`native_kernel_status` 自检、`FusedGPUSampler`、`verify_gemm`、`oq_a8` INT8 Prefill、`metalfe` NAX 校验金丝雀、Cold-L2 轮转缓冲区微基准测试、`Affine4/8` TensorOps KV、`BoundarySnapshotStore`、`VisionFeatureCache`、`RotatingKVCache` 多 token SWA 修复、`DFlash2`（`Qwen4-35B-A3B`）共享 I/O 以及 `LoopCD`。
- **生产级服务加固、多镜像源 Hub、离线 Web 管理后台与 `BasaltMac` SwiftUI Pro（[#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)）。** `basalt launch`（一键集成 Claude Code/Codex/OpenCode/Copilot + 实时 TCP/HTTP 就绪探测）、TLS/mTLS、`ForwardFairnessScheduler`、零僵尸 SSE 取消、`IOGPUMemoryGuard`、默认拒绝鉴权 + SSRF/DFA/参数 DoS 限制、`ModelScopeHubClient` + 自定义镜像 + 可断点续传 SHA-256 队列 + 零拷贝 Ollama/LM Studio 自动发现、100% 离线的 `/admin` + `/admin/chat` 控制台（Gridstack、`iogpu.wired_limit_mb`、365 天用量热力图、基准测试运行器），以及 `BasaltMac` SwiftUI Pro（`AskAI`/`TalkAI`、防抖动菜单栏、`SettingsSearch`、`OKLCHThemeStudio`、`WelcomeWizard`、`556/556` EN/RU 本地化对齐）。
- **通用控制 Token、LTX-2.5 视觉校验、CSA+HCA/PhaseKV、真实权重语音/全模态与线性 SSM、SwiGLU 植入与模块化专家生命周期（[#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)）。** 第 0 天分词器自动发现、LTX-2.5 7 处视觉/3D-VAE 一致性修复、ICLR 2027 BF16 FlashAttn 反向传播与逐通道 FP8/MXFP8 `#546`、F5-TTS/CosyVoice3/Moshi/Omni、RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2 真实权重一致性、SwiGLU 条件神经元植入、**11 种语言（含葡萄牙语与韩语）的 6 篇专题研究论文**，以及 **12 种语言本地化 README**。
- **TS Solver v3 多棋类扩展（Lichess 闪电战 `1919` 积分、10 盘同步国际象棋/跳棋/Narde 与 `TS-23` 复盘自动训练，[#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)）。** `TS-20` `rsLoRA` DoRA 零开销合并（直到 1754 Elo 保持 `100%` 胜率、10 盘同时对弈）、短盘与长盘 Narde（`BackgammonNardeEnv` + 21 点骰面 Expectiminimax + 10 盘同步），以及自主 Lichess 对局复盘 DAgger 重标注 + 三级 `SPRTShadowGate`。

| 模型 | 架构 | 基准 |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | 滑动窗口 + 全局注意力，MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | 混合线性/全局注意力，稠密 | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | 混合卷积 + 注意力，MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | 混合 RDA + NoPE Gated MLA + Helmert mHC + PLE v2，稠密 | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | 混合 RDA + NoPE Gated MLA + Helmert mHC + SiTU，MoE（128 位专家，top-6） | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### 一键启动（`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) 上超过 95 个已验证模型包）

每张模型卡片均带有 **Run with Basalt** 按钮（[`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)），可通过 `basalt://run?model=...` 打开 `Basalt.app` 或打印准确的 CLI 命令：

| 模型 / 配置栈 | 定位与在 24 GB Mac 上的占用 | 启动 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE（`A3B`）3-bit PV-MACaQ（`16.1 GB`，`34.3–37.7` tok/s；流式 `13.2 GB`），支持 PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE（`A4B`）4-bit PV-MACaQ（`~15 GB`，视觉 + 对话） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 单细胞生物学 `CellGemma-E4B` 4-bit PV-MACaQ，内置基因词表防护 | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 日常主力模型，支持对话、视觉与音频（`~7.6 GB`，Ladder `4/5` + 登月任务 `6/6`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 面向 24 GB Mac 的 31B 稠密 3.2 bpw PV-MACaQ（`15.1 GB`，`14.1` tok/s，Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B 稠密 3-bit PV-MACaQ，Ladder `5/5`（`11.5–12.4 GB`，`15.6–16.7` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE（`A3B`）3-bit MACaQ（`14.6 GB`，配合 switch WHT 可达 `64–75` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | `37.7 GB` 35B MoE 从 SSD 流式推理（`8.77` tok/s，`0` 交换空间） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard 三值化模型（`7.4 GB`，开启 `--mtp` 可达 `27.1` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | 推荐的 24 GB Compose 配置栈（对话 + ZONOS3 TTS） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>更多已验证模型（LFM3、QTIP、GSQ-RCO、ZONOS3、DeepSeek-OCR-2、OpenJev）</summary>

| 模型 / 配置栈 | 定位与在 24 GB Mac 上的占用 | 启动 |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE（`A4B`），通过 Golden 验证（`14.9 GB`，`56–63` tok/s，Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B 稠密 4-bit PV-MACaQ（`15.3 GB`，`11.6` tok/s，相对 BF16 KL 为 `0.0145`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw 网格量化（`10.0 GB`，16k PPL `4.621`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO 原生 i-quant（`11.8 GB`，PPL `4.17`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B 混合卷积 + 注意力 MoE，通过 Golden 验证（`~12.6 GB`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B 混合卷积/注意力（`156–170` tok/s，GPU 峰值 `1.16 GB`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B 视觉-语言模型（`138–157` tok/s，GPU 峰值 `1.72 GB`，OCR 已验证） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 支持 43 种语言的 44.1 kHz 神经 TTS（`2.24 GB`，RTF `0.23–0.26`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | 采用官方 768 分块策略的视觉编码器 OCR（`/v1/pipeline`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B 本地系统一决策器（准确率 `98.9%`，LLM token 消耗 `−77%`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## 推理、多模态与流式传输

- **即插即用的工具 API。** 直接将 Claude Code（`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`）、OpenAI SDK、Continue、Cline、aider、Claude Desktop 以及 Cursor（通过带有 `--mcp-enable`/`--mcp-disable` 的 MCP）指向你的 Mac。
- **在 24 GB Apple Silicon 上高速运行。** 在 M4 Pro 24 GB 上：`Flint-40B-A2.5B` 达到 `67.0` tok/s（`17.6 GB`），`Ornith-1.5-35B-A3B-MACaQ-3bit` 达到 `64–75` tok/s（`14.6 GB`），`Qwen4-35B-A3B-PV-MACaQ-3bit` 达到 `34.3–37.7` tok/s（`16.1 GB`），`Qwen3.8-27B-PV-MACaQ-3bit` 达到 `15.6–16.7` tok/s（`11.5–12.4 GB`，Ladder `5/5`），而 `Ternary Bonsai 2 27B` 开启 `--mtp` 可达 `27.1` tok/s（`7.4 GB`）。
- **突破内存容量的模型，零交换空间。** `--expert-streaming` 通过合并异步 I/O 从 NVMe 流式加载 MoE 专家（37.7 GB 的 `Qwen3.6-35B-A3B-8bit` 可达 `8.77` tok/s，交换空间为 `0`；`Qwen4-35B-A3B` 仅占用 `13.2 GB` 达到 `26.5` tok/s），结合前缀树 `PromptCache`、2–8-bit KV 量化（`kvarn`、`qjl`、`turbo4`、`polar4`）以及提示词查找推测解码（代码编辑场景提速 `1.8–3.6×`）。
- **经过真实权重验证的多模态技术栈。** 图像/视频/音频/视觉后端均已在真实权重上验证通过：`Ideogram-4.6-dev`、`LTX-2.5`（48 层 DiT + 3D VAE）、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`Cactus-Compute/mirage`、`UniversalBrain`、`Theta-3B`、`ZONOS3-Mini`、`Kokoro-82M`、`F5-TTS v1`、`Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer` 以及 `DeepSeek-OCR-2`。

详情：[REST API](docs/rest-api.md) · [集成指南](docs/integrations.md) · [命令与标志](docs/commands.md) · [模型列表](docs/models.md) · [基准测试](docs/benchmarks.md)

## 训练与量化

- **通用任意格式互转器（`basalt models convert`）。** 支持在 `affine`、`mixed`、`mxfp4`、`nvfp4`、`nf4`、`MACaQ`（稠密、MoE 与 3D MoE GGUF）、`FlatQuant`、`LIRQuant`、`SINQ`/`A-SINQ`/`EAQuant`、`QTIP`（`2.0–3.0` bpw）以及 `GSQ-RCO` 之间互转——CLI、REST `/v1/models/convert*` 与 macOS `ConvertModelSheet` 全链路一致打通（[#546](https://github.com/goodmai/basalt/issues/546)）。
- **PV-Tuning 与 PV-MACaQ。** 在 Walsh–Hadamard 分块上交替执行连续缩放/偏置更新与离散 Hessian 翻转微调（现已由融合 Metal 翻转内核加速）：在 `Qwen3.5-9B` 上，`8-bit → 4-bit PV-MACaQ` 将内存占用降低 `33%`、解码提速 `+52%`，同时保持 Ladder `4/5` 的精确一致。
- **LoRA / PHM / OFT、`PHOTON` 升级训练与质量门控服务。** 运行 `basalt models train`、`distill`、`cluster` 以及时间片切分的 MCP `train_experts`，一旦留出集 KL 或困惑度退化即自动逐比特回滚。

详情：[训练命令](docs/commands.md) · [自训练与质量门控](docs/research-tools.md#self-training-train_experts)

## Compose 编排（`basalt.yaml`）与治理

- **声明式多模型系统。** 在单个 YAML 文件中整合本地与云端模型、内存去重、`resident` / `on-demand` / `sequential` 模式、`LANTERN` 语义缓存、`HITL` 人工审批门控（`/v1/mcp/approvals`）以及 `SymbolicKnowledgeGraph`。
- **117 个内置配置方案（覆盖 `16–256 GB` Mac）。** 下载前预估规模（`basalt compose plan`），一条命令启动（`basalt compose up 24gb-voice-zonos`），支持热重载差异更新与声明式基准测试（`compose bench`）。

详情：[Compose 参考](docs/compose.md) · [流水线](docs/pipelines.md) · [云端决策](docs/cloud-decisions.md)

## 研究：模型 X-Ray（玻璃盒）/ Model X-Ray (Glass-Box)（`xray` / `glassbox`）

- **实时内省与专题论文 3（`28 / 28`）。** 通过 `basalt xray`（`glassbox`）、`POST /v1/xray/*` 与 MCP（`model_describe`、`model_tensors`、`model_tensor`、`kv_inspect`、`trace_run`、`trace_tokens`、`SARM`、`SHAP-RM`、`Poly/Odd/ProxySHAP`、`TN-SHAP`、`TextGenSHAP`、`FIxLIP`、`CausalPC`、`BasaltAdditiveMLX`、Belnap `SIXTEEN_3` 认知状态、Marchenko–Pastur 谱、OpenMetrics）检查运行中的模型。
- **可逆外科手术（`--research-tools`）。** `intervene`、`weights_delta`、`tensor_pack`/`tensor_unpack`、`activation_contrast`、`steer_search`/`steer_commit`、`experiment_compare` 与 `introspect`——每次修改均为带有 TTL 与审计日志的可撤销内存叠加层；磁盘上的权重文件绝不会被修改。
- **可执行基准测试。** 官方 5 级编程阶梯评测（含地月登月任务）、ARC-AGI pass@2 以及 `TS Solver v3`（7 个难度分桶掌握率达 **95.0%**）。

详情：[模型 X-Ray（玻璃盒）与研究工具](docs/research-tools.md) · [研究基础（95+ 篇论文）](docs/research-foundations.md) · [基准测试](docs/benchmarks.md)

## Basalt for Mac

基于受监管引擎构建的原生 macOS 27 Liquid Glass SwiftUI 应用（支持中英文界面，EN/RU）：257 ms 热窗口响应、0 次空闲唤醒、`ConvertModelSheet`、Hugging Face Xet 浏览器、Compose 配置方案（`⌥⌘C`）、本地语音、`⌥Space` 快捷提问以及 `basalt://run?model=...` 一键链接。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — 引擎上已激活的 Compose 配置方案" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — 打开检查器面板的对话界面" width="49%"></picture></p>

详情：[Basalt for Mac](docs/mac-app.md)

---

## 快速开始

系统要求：macOS 27+、Apple Silicon M1–M4、2–38 GB 磁盘空间（取决于模型；从源码构建需要 Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`；参见 [docs/install.md](docs/install.md)）。

**预编译 Apple Silicon 二进制文件（无需 Xcode）：**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew 与 Claude Code：**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # 选择适配你 Mac 内存的模型
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# 在另一个终端中：由你的本地 GPU 驱动 Claude Code
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE 流式推理、Compose 编排与模型 X-Ray（玻璃盒）：**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 覆盖 16–256 GB Mac 的 117 个配置方案
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## `> 81B` 模型的社区验证

维护者的测试台是一台 24 GB 的 Apple Silicon Mac，因此总参数量超过 **81B** 的架构（`Amazon-FMR/Ergo` 1.1T、`DeepSeek-V4`、`GigaChat3.5-Omni` 432B、`Edge0` 120B/145B）随附单元测试/微缩夹具校验（`TinyModel`、`ArchitectureIntrospector`、`ModelCapabilities`），其真实权重运行有赖于**社区**在 64–512 GB Mac（或大容量 NVMe `--expert-streaming` 设备）上的验证。请提交 [社区模型验证议题](.github/ISSUE_TEMPLATE/community-model-verification.yml) 并附上以下清单（完整指南见 [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)）：

<details><summary>社区验证清单与指标模板（&gt; 81B 模型）</summary>

```markdown
- **模型与量化：** `<org/repo>`（`bf16 | mxfp4 | macaq-3bit`，rev `<sha>`）
- **硬件与构建：** `<Mac Studio M3 Ultra / M4 Max>`，`<RAM> GB UMA`，`macOS <ver>`，`basalt v0.18.0+`（`<git_sha>`）
- **验证门禁：** [ ] 已加载真实权重（零桩实现） · [ ] `basalt explain` UMA ≤ 0.85 工作集 · [ ] 零 OOM/Metal 错误 · [ ] `nonfinite_markers = 0` · [ ] 多轮对话连贯 + 前缀缓存复用
- **性能指标：** Prefill（`tok/s`） | Decode（`tok/s`） | TTFT/ITL（`ms`） | 峰值 UMA（`GB`） | Swap（`MB`） | 流式 SSD 读取（`GB`） / 缓存命中率（`%`）
```

</details>

---

## 文档

> 多语言文档位于 `docs/i18n/`：[Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/)。

| 主题 | 文档 |
|---|---|
| 安装、系统要求、从源码构建、`./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI 命令、`serve` 参数、`basalt xray`（`glassbox`）、提示词缓存、PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API：OpenAI、Anthropic、转换器、模型 X-Ray（玻璃盒）、SSE、OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code、OpenCode、OpenAI SDK、面向 Claude Desktop 与 Cursor 的 MCP | [docs/integrations.md](docs/integrations.md) |
| 已验证模型、`goodmai` Hub 模型栈与下载 | [docs/models.md](docs/models.md) |
| 基准测试、编程阶梯评测、ARC-AGI、`TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose 参考、流水线与云端决策 | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt for Mac 与 `basalt://` 深度链接 | [docs/mac-app.md](docs/mac-app.md) |
| 模型 X-Ray（玻璃盒）、遥测、实验、自训练与蒸馏 | [docs/research-tools.md](docs/research-tools.md) |
| 研究基础（95+ 篇论文）与系统架构 | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| 云端指南（OpenRouter、成本优化、模型对比） | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| 与 AI 智能体协作、路线图、隐私政策 | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| 参与贡献与更新日志 | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## 许可证

[MIT](LICENSE) © 2026 goodmai

模型权重**不**受此许可证覆盖——HuggingFace 上的每个模型均适用其各自的授权条款。
