<p align="center"><img src="images/logo.svg" alt="basalt ロゴ" width="128"></p>

# basalt — あなたの Mac が今、AI ラボになる。

> Apple Silicon 上でオープンな LLM、VLM、画像/動画/音楽 DiT、セグメンテーション、ニューラル TTS、ASR、OCR モデルをサーブ、学習、量子化、合成、解剖します。単一の Swift 6.4 バイナリが **OpenAI API、Anthropic API、MCP** に対応し、その上にネイティブの macOS 27 Liquid Glass アプリを搭載。ランタイムに Python は不要。明示的に求めない限りクラウドも不要です。

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · **日本語** · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[ウェブサイト — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **[jesdga95/basalt](https://github.com/jesdga95/basalt) とは無関係です。** 本プロジェクト（goodmai/basalt、Apple Silicon 向けの Swift および MLX 実装、2026 年 4 月から開発中）は、2026 年 10 月に同じ名称を採用した NVIDIA GPU 向けの C++/CUDA 推論エンジンとは一切関係ありません。今後のリリースで新しい名称へ移行する予定です。

📖 **モノグラフ 1:** [ニューラルネットワークアーキテクチャの進化、1958–2027](docs/monograph/evo.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · チェックリスト [#816](https://github.com/goodmai/basalt/issues/816)）

📖 **モノグラフ 2:** [ニューラルネットワークのファインチューニング手法の時系列進化、2018–2027](docs/monograph/finetune.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · チェックリスト [#1075](https://github.com/goodmai/basalt/issues/1075)）

📖 **モノグラフ 3:** [特徴量交互作用と加法モデルによる解釈可能性、2006–2027](docs/monograph/additive.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · チェックリスト [#1175](https://github.com/goodmai/basalt/issues/1175)）

📖 **モノグラフ 4:** [モジュラー MoE アーキテクチャ、エキスパートのマージ、グラフティングおよびライフサイクル制御（2024–2027）](docs/monograph/moe-experts.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · エピック [#1328](https://github.com/goodmai/basalt/issues/1328)）

📖 **モノグラフ 5:** [重み空間の外科手術、アブリテレーション、アンラーニングおよび 4-bit 知識の復元（2024–2027）](docs/monograph/weight-surgery.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · チェックリスト [#1340](https://github.com/goodmai/basalt/issues/1340)）

📖 **モノグラフ 6:** [2026 年 12 月フロンティアダイジェスト — サブキュービック・プリフィル、スパースアテンション、シール済み KV および安全な MoE ルーティング](docs/monograph/frontier-dec2026.ja.md)（Aleksei Boklag 著、12 言語対応（[一覧](docs/monograph/README.md)） · チェックリスト [#1329](https://github.com/goodmai/basalt/issues/1329)）

📖 **モノグラフ 7:** [重み空間と MoE アーキテクチャの 3D 可視化と射影（2000–2027）](docs/monograph/weight-viz-3d.en.md)（Aleksei Boklag 著、EN・RU 対応（[一覧](docs/monograph/README.md)） · チェックリスト [#1429](https://github.com/goodmai/basalt/issues/1429)）

📖 **モノグラフ 8:** [グローバル AI フロンティアレビュー — 11 言語・19 クラスタ（2026 年 12 月–2027）](docs/monograph/frontier-dec2026-2027.ru.md)（Aleksei Boklag 著、RU 原典（[一覧](docs/monograph/README.md)） · チェックリスト [#1714](https://github.com/goodmai/basalt/issues/1714)）

📖 **モノグラフ 9:** [3D/4D ワールド・ゲームエンジン・時空間生成における AI（2025–2027）](docs/monograph/worlds-3d-4d.ru.md)（Aleksei Boklag 著、RU 原典（[一覧](docs/monograph/README.md)） · チェックリスト [#1813](https://github.com/goodmai/basalt/issues/1813) · 分類 [#1312](https://github.com/goodmai/basalt/issues/1312)）

📖 **モノグラフ 10:** [再帰的自己改善、活性化ステアリング、アブリテレーションおよび推論エージェント量子化（2026–2027）](docs/monograph/rsi-steering-abliteration-quant.ru.md)（Aleksei Boklag 著、RU 原典（[一覧](docs/monograph/README.md)） · チェックリスト [#1829](https://github.com/goodmai/basalt/issues/1829) · 分類 [#1312](https://github.com/goodmai/basalt/issues/1312)）

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.24.0](https://img.shields.io/badge/release-v0.24.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.24.0)
[![CI Release](https://img.shields.io/badge/actions-release-0A84FF.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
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

<p align="center"><img src="images/models-hive.svg" alt="basalt が実行するオープンモデル: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Apple Silicon 上でオープンウェイトモデルを実行します。ロジット検証済みファミリーは以下の通りで、検証済みパックは <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> にあります（<a href="docs/models.md#verified-models">docs/models.md</a> を参照）。Anthropic のモデルはクローズドウェイトでありハイブには含まれませんが、Anthropic <i>API</i> をサポートしているため、Claude Code からローカルモデルへ直接接続できます。</sub></p>

**1 つのリポジトリに 5 つの機能:** OpenAI/Anthropic/MCP に対応するローカル推論サーバー、汎用 any-to-any 量子化および LoRA/PV-MACaQ 学習、宣言的マルチモデル `basalt compose`、ライブ **Model X-Ray (Glass-Box)**（`xray` / `glassbox`）顕微鏡、そしてネイティブの macOS 27 Liquid Glass アプリ。

### v0.22.0 の新機能（[変更履歴](CHANGELOG.md)）

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 は3タスク平均で 79.18 トークン/秒を記録。同じコード編集では無効時の 31.68 から 74.94 トークン/秒に向上しました。

### v0.21.0 の新機能（[変更履歴](CHANGELOG.md)）

- **LookAtMyQuant（Wave 1–4）と M4 Pro 実測パリティ（[#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)）。** KL ナップサックコンパイラ、Softmax-Fisher バケット埋め込み、推論トレース較正、Sylvester×Paley RHT & SRAM トレリス Metal カーネル、`k2v1`/`k2v1_disk` NVMe KV スピル、Float64 LDLQ、GDN ツリー投機検証、ネイティブ `OpGraph`/`Turbo4` ローダー（`Turbo4-3.6GB` で **`83.30 tok/s`**、ドナー `86.26 tok/s` の **`96.6%`**；`gemma-4-e2b-it-4bit` で **`124.09 tok/s`** と `donor-omlx` `121.44 tok/s` を上回る）。
- **3D Weight Observatory、Step-JEPA と PHOTON デコード仮説（[#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)）。** `BasaltMac` 対話型 3D 重み空間・MoE ルーティング観測所（Monograph 7 の 6 手法）＋ `xray_*` MCP ツール 4 種（合計 90 / 実験 55）、単一バックボーン Step-JEPA、`H1`/`H2` PHOTON 高速化（PHOTON-16x MACaQ 4-bit で `141.75 tok/s` SLO）。
- **Magnitude 強化、`main` 監査と GigaChat4 DFlash2 + SIEVE/PSR（[#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)）。** GigaChat4-37B-A4B DFlash2（採用率 `70.2%`、`26.33 tok/s` SLO、SSD 読込 `-59.3%`）、SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR（`Qwen3-Coder-Next` `14.74 tok/s` SLO）、有界 tool-call DFA、シンボリックリンク格納保護（`DJ-16`）、非ブロッキング Mutex パイプ I/O（`DJ-9`）、ReDoS ガード（`DJ-21`）。

### v0.20.0 の新機能（[変更履歴](CHANGELOG.md)）

- **Gemma-4 PHOTON-16x ネイティブ対応、ベクトル化 `2.8K tok/s` Prefill・MACaQ 4/3-bit パック（[#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)）。** Gemma-4 `PHOTONForCausalLM`（`k_eq_v`、`v_norm`、`ProportionalRoPE`、`bos_latent`、`fourNormBlock`）をネイティブ実装し、エンコーダ並列 Prefill（`2,704–2,807 tok/s`）、3D `Conv1d` 量子化保護、低メモリ `MACaQRefiner` バッファリング、M4 Pro 検証済み **4-bit**（`8.40 GB`、`131.4 tok/s`、`35K` で `10.06 GB`）& **3-bit**（`6.91 GB`、`139.4 tok/s`、`35K` で `8.49 GB`）を公開。
- **7 種のインプロセスチェス評価器（Swift SIMD + MLX GPU）・GM v2 `512×8` ドラフツ NNUE・PlayStrategy（[#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)）。** Stockfish / Lc0 / Maia / Maia-2 / Berserk / Koivisto / Clover / Searchless をネイティブ統合、TS-21 INT16 HalfKAv2 + LazySMP、差分 bitboard-XOR 付き `512×8` ドラフツ NNUE、および PlayStrategy.org ライブ対局ブリッジを実装。
- **Wave G–I フロンティア：Turbo/Looped PHOTON、Qwen4 Engram、NVFP4、KernelIR、量子化パレート、HF CAS Blob（[#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)）。** Turbo/Looped PHOTON、Qwen4 Engram PLE、`ClusteredOutputHead` CLI、`NVFP4`、外部 Metal カーネル + `KernelIR`、UMA パレート行列、HY-MT3 chrF++、MathFrontier、HF AWQ/GPTQ/FP8/AutoRound ルーティング、CAS Blob 解決を追加。

### v0.19.0 の新機能（[変更履歴](CHANGELOG.md)）

- **ゼロコピー `pread` MoE オフロード、ホット Metal カーネル、`Affine4/8` TensorOps KV および `DFlash2`/`LoopCD`（[#1333](https://github.com/goodmai/basalt/issues/1333)、[#1334](https://github.com/goodmai/basalt/issues/1334)、[#1342](https://github.com/goodmai/basalt/pull/1342)）。** S3-FIFO/LFU/LRU エビクションとアンチエビクション保護を備えた 2 層 GPU+RAM `pread64` MoE スラブオフロード、厳格な `index.json` + 64-bit オフセット、`native_kernel_status` 自己監査、`FusedGPUSampler`、`verify_gemm`、`oq_a8` INT8 プリフィル、`metalfe` NAX パリティカナリア、Cold-L2 ローテーティングバッファマイクロベンチマーク、`Affine4/8` TensorOps KV、`BoundarySnapshotStore`、`VisionFeatureCache`、`RotatingKVCache` のマルチトークン SWA 修正、`DFlash2`（`Qwen4-35B-A3B`）共有 IO および `LoopCD`。
- **本番サービングの堅牢化、マルチレジストリハブ、オフライン Web 管理画面および `BasaltMac` SwiftUI Pro（[#1335](https://github.com/goodmai/basalt/issues/1335)、[#1336](https://github.com/goodmai/basalt/issues/1336)、[#1337](https://github.com/goodmai/basalt/issues/1337)、[#1339](https://github.com/goodmai/basalt/issues/1339)）。** `basalt launch`（Claude Code/Codex/OpenCode/Copilot ワンクリック統合 + ライブ TCP/HTTP レディネス）、TLS/mTLS、`ForwardFairnessScheduler`、ゼロゾンビ SSE キャンセル、`IOGPUMemoryGuard`、デフォルト拒否認証 + SSRF/DFA/パラメータ DoS 上限、`ModelScopeHubClient` + カスタムミラー + 再開可能な SHA-256 キュー + ゼロコピー Ollama/LM Studio 検出、100% オフライン `/admin` + `/admin/chat` ダッシュボード（Gridstack、`iogpu.wired_limit_mb`、365 日利用ヒートマップ、ベンチマークランナー）、および `BasaltMac` SwiftUI Pro（`AskAI`/`TalkAI`、アンチジッターメニューバー、`SettingsSearch`、`OKLCHThemeStudio`、`WelcomeWizard`、`556/556` EN/RU ローカライズ）。
- **ユニバーサル制御トークン、LTX-2.5 視覚パリティ、CSA+HCA/PhaseKV、実重み音声/Omni & Linear-SSM、SwiGLU インプラントおよびモジュラーエキスパートライフサイクル（[#1311](https://github.com/goodmai/basalt/issues/1311)、[#1254](https://github.com/goodmai/basalt/issues/1254)、[#1294](https://github.com/goodmai/basalt/issues/1294)、[#1298](https://github.com/goodmai/basalt/issues/1298)、[#1296](https://github.com/goodmai/basalt/issues/1296)、[#1293](https://github.com/goodmai/basalt/issues/1293)、[#1302](https://github.com/goodmai/basalt/issues/1302)、[#1328](https://github.com/goodmai/basalt/issues/1328)、[#1341](https://github.com/goodmai/basalt/pull/1341)）。** トークナイザーの Day-0 自動検出、LTX-2.5 の 7 つの視覚/3D-VAE パリティバグ修正、ICLR 2027 BF16 FlashAttn バックワードおよびチャネル単位 FP8/MXFP8 `#546`、F5-TTS/CosyVoice3/Moshi/Omni、RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2 の実重みパリティ、SwiGLU 条件付きニューロンインプラント、**11 言語対応の 6 本の研究モノグラフ（ポルトガル語・韓国語を含む）**、および **12 ロケール README**。
- **TS Solver v3 マルチゲーム拡張（Lichess Blitz レーティング `1919`、10 面チェス/ドラフツ/ナルデおよび `TS-23` リプレイ自動学習、[#1318](https://github.com/goodmai/basalt/issues/1318)、[#1319](https://github.com/goodmai/basalt/issues/1319)、[#1323](https://github.com/goodmai/basalt/issues/1323)、[#1330](https://github.com/goodmai/basalt/issues/1330)）。** `TS-20` `rsLoRA` DoRA ゼロオーバーヘッドマージ（Elo 1754 まで勝率 `100%`、10 面同時対局）、ショート＆ロング・ナルデ（`BackgammonNardeEnv` + 21 出目 Expectiminimax + 10 面）、および自律型 Lichess リプレイ DAgger 再ラベリング + 3 層 `SPRTShadowGate`。

| モデル | アーキテクチャ | 基準 |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | スライディングウィンドウ + フルアテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | ハイブリッド線形/フルアテンション、デンス | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | ハイブリッド畳み込み + アテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | ハイブリッド RDA + NoPE Gated MLA + Helmert mHC + PLE v2、デンス | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | ハイブリッド RDA + NoPE Gated MLA + Helmert mHC + SiTU、MoE（128 エキスパート、top-6） | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### ワンクリック起動（`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) に 65 以上の検証済みパック）

すべてのモデルカードに **Run with Basalt** ボタン（[`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)）があり、`basalt://run?model=...` で `Basalt.app` を開くか、正確な CLI コマンドを表示します:

| モデル / スタック | 24 GB Mac での役割とメモリ使用量 | 起動 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; ストリーミング時 `13.2 GB`)、PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 GB`、ビジョン + チャット) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 単一細胞生物学 `CellGemma-E4B` 4-bit PV-MACaQ（遺伝子語彙ガード付き） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | チャット・ビジョン・音声向けの常用 12B QAT モデル（`~7.6 GB`、Ladder `4/5` + Lunar `6/6`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac 向け 31B デンス 3.2 bpw PV-MACaQ（`15.1 GB`、`14.1` tok/s、Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B デンス 3-bit PV-MACaQ、Ladder `5/5`（`11.5–12.4 GB`、`15.6–16.7` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ（`14.6 GB`、switch WHT 併用時 `64–75` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | SSD からストリーミングする `37.7 GB` の 35B MoE（`8.77` tok/s、スワップ `0`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard 3 値モデル（`7.4 GB`、`--mtp` 併用時 `27.1` tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | 推奨 24 GB Compose スタック（チャット + ZONOS3 TTS） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>その他の検証済みモデル（LFM3、QTIP、GSQ-RCO、ZONOS3、DeepSeek-OCR-2、OpenJev）</summary>

| モデル / スタック | 24 GB Mac での役割とメモリ使用量 | 起動 |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`)、golden 検証済み（`14.9 GB`、`56–63` tok/s、Ladder `4/5`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B デンス 4-bit PV-MACaQ（`15.3 GB`、`11.6` tok/s、BF16 対比 KL `0.0145`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw トレリス（`10.0 GB`、16k PPL `4.621`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO ネイティブ i-quant（`11.8 GB`、PPL `4.17`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B ハイブリッド畳み込み + アテンション MoE、golden 検証済み（`~12.6 GB`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B ハイブリッド畳み込み/アテンション（`156–170` tok/s、GPU ピーク `1.16 GB`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B ビジョン言語モデル（`138–157` tok/s、GPU ピーク `1.72 GB`、OCR 検証済み） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 43 言語対応 44.1 kHz ニューラル TTS（`2.24 GB`、RTF `0.23–0.26`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | 公式 768 タイリング対応ビジョンエンコーダ OCR（`/v1/pipeline`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B ローカル System One 判定器（精度 `98.9%`、LLM トークン `−77%`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## 推論・マルチモーダル・ストリーミング

- **既存ツールのためのドロップイン API。** Claude Code（`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`）、OpenAI SDK、Continue、Cline、aider、Claude Desktop、および Cursor（`--mcp-enable`/`--mcp-disable` による MCP 経由）をそのまま自分の Mac に向けられます。
- **24 GB Apple Silicon 上で高速動作。** M4 Pro 24 GB での実測: `Flint-40B-A2.5B` は `67.0` tok/s（`17.6 GB`）、`Ornith-1.5-35B-A3B-MACaQ-3bit` は `64–75` tok/s（`14.6 GB`）、`Qwen4-35B-A3B-PV-MACaQ-3bit` は `34.3–37.7` tok/s（`16.1 GB`）、`Qwen3.8-27B-PV-MACaQ-3bit` は `15.6–16.7` tok/s（`11.5–12.4 GB`、Ladder `5/5`）、`Ternary Bonsai 2 27B` は `--mtp` 併用時 `27.1` tok/s（`7.4 GB`）。
- **RAM を超えるモデルをスワップなしで実行。** `--expert-streaming` はコアレス AIO を用いて NVMe から MoE エキスパートをストリーミングし（`Qwen3.6-35B-A3B-8bit` 37.7 GB で `8.77` tok/s、スワップ `0`、`Qwen4-35B-A3B` は `13.2 GB` で `26.5` tok/s）、プレフィックスツリー `PromptCache`、2–8-bit KV 量子化（`kvarn`、`qjl`、`turbo4`、`polar4`）、およびプロンプトルックアップ投機的デコーディング（コード編集で `1.8–3.6×`）と連携します。
- **検証済み実重みマルチモーダルスタック。** 実重みで検証済みの画像/動画/音声/ビジョンバックエンド: `Ideogram-4.6-dev`、`LTX-2.5`（48L DiT + 3D VAE）、`Kandinsky-ImageSR-2.0`、`Magenta-RT3`、`SAM3`、`SAM3DBody`、`Cactus-Compute/mirage`、`UniversalBrain`、`Theta-3B`、`ZONOS3-Mini`、`Kokoro-82M`、`F5-TTS v1`、`Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`、および `DeepSeek-OCR-2`。

詳細: [REST API](docs/rest-api.md) · [統合ガイド](docs/integrations.md) · [コマンドとフラグ](docs/commands.md) · [モデル](docs/models.md) · [ベンチマーク](docs/benchmarks.md)

## 学習と量子化

- **ユニバーサル any-to-any コンバータ（`basalt models convert`）。** `affine`、`mixed`、`mxfp4`、`nvfp4`、`nf4`、`MACaQ`（デンス、MoE、および 3D MoE GGUF）、`FlatQuant`、`LIRQuant`、`SINQ`/`A-SINQ`/`EAQuant`、`QTIP`（`2.0–3.0` bpw）、および `GSQ-RCO` 間の相互変換に対応 — CLI、REST `/v1/models/convert*`、および macOS `ConvertModelSheet` で同一に配線されています（[#546](https://github.com/goodmai/basalt/issues/546)）。
- **PV-Tuning および PV-MACaQ。** 連続的なスケール/バイアス更新と、Walsh–Hadamard ブロック上の離散 Hessian フリップ改善（融合 Metal フリップカーネルで高速化済み）を交互に実行します: `Qwen3.5-9B` では、`8-bit → 4-bit PV-MACaQ` により RAM を `33%` 削減し、デコード速度を `+52%` 向上させつつ、`4/5` Ladder の完全なパリティを維持します。
- **LoRA / PHM / OFT、`PHOTON` アプサイクリングおよび品質ゲート付きサービング。** `basalt models train`、`distill`、`cluster`、およびタイムスライスされた MCP `train_experts` を実行でき、ホールドアウト KL またはパープレキシティが悪化した場合は自動的かつビット単位で完全にロールバックされます。

詳細: [学習コマンド](docs/commands.md) · [自己学習と品質ゲート](docs/research-tools.md#self-training-train_experts)

## Compose（`basalt.yaml`）とガバナンス

- **宣言的マルチモデルシステム。** ローカルモデルとクラウドモデル、RAM 重複排除、`resident` / `on-demand` / `sequential` モード、`LANTERN` セマンティックキャッシュ、`HITL` 承認ゲート（`/v1/mcp/approvals`）、および `SymbolicKnowledgeGraph` を 1 つの YAML ファイルに統合できます。
- **117 種類の組み込みプロファイル（`16–256 GB` Mac 対応）。** ダウンロード前にサイズを見積もり（`basalt compose plan`）、1 コマンドで起動し（`basalt compose up 24gb-voice-zonos`）、差分をホットリロードし、宣言的にベンチマークを実行できます（`compose bench`）。

詳細: [Compose リファレンス](docs/compose.md) · [パイプライン](docs/pipelines.md) · [クラウド判定](docs/cloud-decisions.md)

## 研究: Model X-Ray (Glass-Box)（`xray` / `glassbox`）

- **ライブイントロスペクションとモノグラフ 3（`28 / 28`）。** `basalt xray`（`glassbox`）、`POST /v1/xray/*`、および MCP（`model_describe`、`model_tensors`、`model_tensor`、`kv_inspect`、`trace_run`、`trace_tokens`、`SARM`、`SHAP-RM`、`Poly/Odd/ProxySHAP`、`TN-SHAP`、`TextGenSHAP`、`FIxLIP`、`CausalPC`、`BasaltAdditiveMLX`、Belnap `SIXTEEN_3` 認識状態、Marchenko–Pastur スペクトル、OpenMetrics）を通じて稼働中のモデルを検査できます。
- **可逆的な外科手術（`--research-tools`）。** `intervene`、`weights_delta`、`tensor_pack`/`tensor_unpack`、`activation_contrast`、`steer_search`/`steer_commit`、`experiment_compare`、および `introspect` — すべての変更は TTL と監査ジャーナル付きの取り消し可能なインメモリオーバーレイであり、ディスク上の重みは一切変更されません。
- **実行可能なベンチマーク。** 公式 5 段階コーディングラダー（Earth-to-Moon 月面ミッションを含む）、ARC-AGI pass@2、および `TS Solver v3`（7 バケット習熟度 **95.0%**）。

詳細: [Model X-Ray (Glass-Box) と研究ツール](docs/research-tools.md) · [研究基盤（95 本以上の論文）](docs/research-foundations.md) · [ベンチマーク](docs/benchmarks.md)

## Basalt for Mac

監視付きエンジン上で動作するネイティブ macOS 27 Liquid Glass SwiftUI アプリ（EN/RU 対応）: 257 ms ウォームウィンドウ起動、アイドル時ウェイクアップ 0、`ConvertModelSheet`、Hugging Face Xet ブラウザ、Compose プロファイル（`⌥⌘C`）、ローカル音声、`⌥Space` クイック質問、および `basalt://run?model=...` ワンクリックリンクを備えています。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — エンジン上で有効な Compose プロファイル" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — インスペクタを開いたチャット画面" width="49%"></picture></p>

詳細: [Basalt for Mac](docs/mac-app.md)

---

## クイックスタート

動作要件: macOS 27+、Apple Silicon M1–M4、モデルに応じて 2–38 GB のディスク容量（ソースからのビルドには Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain` が必要です。[docs/install.md](docs/install.md) を参照）。

**ビルド済み Apple Silicon バイナリ（Xcode 不要）:**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew と Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # Mac のスペックに合うモデルを選択
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# 別ターミナルで: ローカル GPU をバックエンドにして Claude Code を実行
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE ストリーミング、Compose および Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 16–256 GB Mac 向けの 117 種類のプロファイル
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## `> 81B` モデルのコミュニティ検証

メンテナーのテスト環境は 24 GB Apple Silicon Mac であるため、**総パラメータ数 81B を超える**アーキテクチャ（`Amazon-FMR/Ergo` 1.1T、`DeepSeek-V4`、`GigaChat3.5-Omni` 432B、`Edge0` 120B/145B）はユニット/微小フィクスチャパリティ（`TinyModel`、`ArchitectureIntrospector`、`ModelCapabilities`）付きで出荷されており、64–512 GB Mac（または大容量 NVMe の `--expert-streaming` 構成）における**コミュニティによる実重み検証ラン**に依存しています。[Community Model Verification issue](.github/ISSUE_TEMPLATE/community-model-verification.yml) を作成するか、以下のチェックリストを添付してください（完全なガイドは [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models) を参照）:

<details><summary>コミュニティ検証チェックリストおよびメトリクステンプレート（&gt; 81B モデル）</summary>

```markdown
- **モデルと量子化:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **ハードウェアとビルド:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **ゲート:** [ ] 実重みをロード済み（スタブなし） · [ ] `basalt explain` の UMA ≤ 0.85 ワーキングセット · [ ] OOM/Metal エラー 0 · [ ] `nonfinite_markers = 0` · [ ] 一貫したマルチターン会話 + プレフィックスキャッシュ再利用
- **メトリクス:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | ピーク UMA (`GB`) | スワップ (`MB`) | ストリーミング SSD 読込 (`GB`) / キャッシュヒット (`%`)
```

</details>

---

## ドキュメント

> `docs/i18n/` 配下のローカライズ済みドキュメント: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/)。

| トピック | ドキュメント |
|---|---|
| インストール、要件、ソースからのビルド、`./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI コマンド、`serve` フラグ、`basalt xray`（`glassbox`）、プロンプトキャッシュ、PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI、Anthropic、コンバータ、Model X-Ray (Glass-Box)、SSE、OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code、OpenCode、OpenAI SDK、Claude Desktop および Cursor 向け MCP | [docs/integrations.md](docs/integrations.md) |
| 検証済みモデル、`goodmai` Hub スタックおよびダウンロード | [docs/models.md](docs/models.md) |
| ベンチマーク、コーディングラダー、ARC-AGI、`TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose リファレンス、パイプラインおよびクラウド判定 | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt for Mac と `basalt://` ディープリンク | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box)、テレメトリ、実験、自己学習、蒸留 | [docs/research-tools.md](docs/research-tools.md) |
| 研究基盤（95 本以上の論文）とアーキテクチャ | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| クラウドガイド（OpenRouter、コスト、モデル比較） | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| AI エージェントとの連携、ロードマップ、プライバシー | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| コントリビュートと変更履歴 | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## ライセンス

[MIT](LICENSE) © 2026 goodmai

モデルの重みはこのライセンスの対象**ではありません** — HuggingFace 上の各モデルにはそれぞれ独自の利用条件が適用されます。
