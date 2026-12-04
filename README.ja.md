<p align="center"><img src="images/logo.svg" alt="basalt logo" width="128"></p>

# basalt — あなたの Mac がそのまま AI ラボになる。

> Apple Silicon 上で、オープンウェイト LLM、ニューラル TTS、ASR、OCR、ビジョンモデル（および画像/動画/TTS のスキャフォールド）を推論サービング、学習、量子化、構成、解析できます。単一の Swift 6.4 バイナリが **OpenAI API、Anthropic API、MCP** に対応し、その上にネイティブの macOS 27 Liquid Glass アプリを備えています。実行時に Python は不要。明示的に指定しない限りクラウド通信も一切行いません。

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · **日本語** · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Bahasa Indonesia](README.id.md) · **[Website — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Not affiliated with [jesdga95/basalt](https://github.com/jesdga95/basalt).** This project — goodmai/basalt, Swift and MLX for Apple Silicon, in development since April 2026 — is unrelated to the C++/CUDA inference engine for NVIDIA GPUs that took the same name in October 2026. We will move to a new name in a later release.

📖 **モノグラフ：** [ニューラルネットワーク・アーキテクチャの進化（1958–2027）](docs/monograph/README.md)（著者 Aleksei Boklag、国連 6 公用語版）· **問題集：** basalt がすでに実行できる内容のチェックリスト [#816](https://github.com/goodmai/basalt/issues/816)

📖 **モノグラフ 2：** [大規模ニューラルネットワークのファインチューニング手法の編年史的進化（2018–2027）](docs/monograph/README.md)（著者 Aleksei Boklag、国連 6 公用語版）· **問題集：** basalt がすでに実行できる内容のチェックリスト [#1075](https://github.com/goodmai/basalt/issues/1075)

[![Website](https://img.shields.io/badge/website-bas--alt.vercel.app-FF5E36.svg)](https://bas-alt.vercel.app)
[![Release v0.14.0](https://img.shields.io/badge/release-v0.14.0-0A84FF.svg)](https://github.com/goodmai/basalt/releases/tag/v0.14.0)
[![CI Release](https://github.com/goodmai/basalt/actions/workflows/release.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/release.yml)
[![Security Audit](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/security-audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Models-goodmai%20%2865%2B%29-black.svg)](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)
[![mlx-community LLM/VLM loadable](https://img.shields.io/badge/mlx--community%20LLM%2FVLM-82%25%20loadable-0A84FF.svg)](scripts/hf_model_coverage.swift)
[![Run with Basalt](https://img.shields.io/badge/%E2%96%B6%20Run%20with%20Basalt-1--click-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?lang=en)

[![Platform](https://img.shields.io/badge/platform-macOS%2027%2B%20%C2%B7%20Apple%20Silicon-black.svg)](docs/i18n/ja/install.md#requirements)
[![Swift 6.4](https://img.shields.io/badge/Swift-6.4-black.svg)](Package.swift)
[![Homebrew](https://img.shields.io/badge/brew-goodmai%2Fbasalt%2Fbasalt-black.svg)](docs/i18n/ja/install.md#install-with-homebrew)
[![Ladder](https://img.shields.io/badge/ladder-6%20tasks-black.svg)](docs/i18n/ja/benchmarks.md#benchmarks)
[![ARC-AGI](https://img.shields.io/badge/ARC--AGI-pass%402-black.svg)](docs/i18n/ja/benchmarks.md#benchmarks)

[![Quality Metrics](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml/badge.svg)](https://github.com/goodmai/basalt/actions/workflows/quality-metrics.yml)
[![Concurrency Hatches](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/concurrency-hatches.json)](scripts/concurrency-hatches.allow)
[![Tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/swift-testing.json)](Tests/BasaltTests)
[![Files ≤600 LOC](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/file-size.json)](scripts/check_size_limits.swift)
[![Crash Traps](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/crash-traps.json)](scripts/check_quality_metrics.swift)
[![L10n EN/RU](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/l10n-parity.json)](Localization)
[![Supply Chain](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/supply-chain.json)](.github/workflows/quality-metrics.yml)
[![Golden Logits](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/goodmai/basalt/badges/golden-logits.json)](Tests/BasaltTests/Fixtures/ReferenceLogits)

<p align="center"><img src="images/models-hive.svg" alt="basalt で動作するオープンモデル: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Apple Silicon 上でオープンウェイトモデルを実行します。ここでロジット検証済みのモデル: Gemma 4、Qwen3.8、LFM2.5（下の表）。<a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> で実測・パッケージ済みのモデル: Ornith、Bonsai、Qwen3.6-35B-A3B、DeepSeek-OCR-2、OpenJev、Laya（<a href="docs/i18n/ja/models.md#verified-models">モデル一覧表</a>を参照）。gpt-oss と Llama は MLX 互換です。各ロゴはそれぞれの所有者の商標であり、互換性を示す目的でのみ掲載しています。Anthropic のモデルはクローズドウェイトのため一覧には含まれていませんが、Claude Code がローカルモデルと通信できるよう Anthropic <i>API</i> に対応しています。</sub></p>

**1 つのリポジトリに 5 つの機能を集約:** 既存ツールがそのまま接続できるローカル推論サーバー、LoRA 蒸留および量子化後チューニング、マルチモデル構成のための docker-compose 相当のオーケストレーション、モデル内部を可視化するライブ X-ray 顕微鏡、そしてワンキー操作で呼び出せるネイティブ Mac アプリを提供します。

**推論パスの変更ごとに参照ロジットと照合:** [`GoldenLogitsTests`](Tests/BasaltTests/GoldenLogitsTests.swift) は記録済みプロンプトを再生し、greedy トークンまたはロジットが 1 つでもずれるとテストが失敗します。dense および MoE 向けの qwen3、qwen3_5、gemma4、lfm2、nemotron_h 各ファミリーの参照ロジットは [`Fixtures/ReferenceLogits`](Tests/BasaltTests/Fixtures/ReferenceLogits) に格納されています。

| Golden テスト済みモデル | クラス | フィクスチャ |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | スライディングウィンドウ + フルアテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | ハイブリッド線形/フルアテンション、dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | ハイブリッド畳み込み + アテンション、MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | ハイブリッド RDA + NoPE Gated MLA + Helmert mHC + PLE v2、dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | ハイブリッド RDA + NoPE Gated MLA + Helmert mHC + SiTU + effort steering、MoE（128 エキスパート、top-6） | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc) からワンクリック起動（検証済みモデル 65 種以上）

[`goodmai`](https://huggingface.co/goodmai) 配下の各モデルカードには **Run with Basalt** ボタン（[`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)）があり、`basalt://run?model=...` 経由で `Basalt.app` を起動するか、正確な `basalt serve` / `basalt compose` CLI コマンドを表示します:

24–64 GB の Mac 向けの**おすすめモデル**です。全モデルの一覧は表の下の折りたたみブロックにあります。

| モデル / スタック | 用途と 24 GB Mac でのメモリ使用量 | 起動 |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 普段使い向けチャット、ビジョン、音声入力（約 7.6 GB、Ladder 4/5 + Lunar 6/6）；`google/gemma-4-12B-it-assistant` を使う `--mtp` でデコード約 1.7 倍（[#935](https://github.com/goodmai/basalt/issues/935)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE（`A4B`）、Golden 検証済み（14.9 GB、56–63 tok/s、Ladder 4/5） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac 向け 31B dense PV-MACaQ 3.2 bpw（15.1 GB、14.1 tok/s、Ladder 4/5 + Lunar 4/6） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit（15.3 GB、p50 11.6 tok/s、Ladder 4/5）；BF16 比：KL 0.0145、top-1 96.7 %、PPL +1.4 %（[#958](https://github.com/goodmai/basalt/issues/958)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit、Ladder 5/5（11.5–12.4 GB、15.6–16.7 tok/s）；BF16 比：KL 0.057（通常の 3-bit は 0.095）（[#958](https://github.com/goodmai/basalt/issues/958)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE（`A3B`）3-bit MACaQ（14.6 GB、`#628` スイッチ WHT により 64–75 tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 37.7 GB の 35B MoE を SSD から 8.77 tok/s、スワップ 0 でストリーミング実行 | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 7.4 GB の 27B Hadamard 三値モデル、`--mtp` 有効時 27.1 tok/s | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B ハイブリッド畳み込み + アテンション MoE、Golden 検証済み（約 12.6 GB） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ja/compose.md#bundled-hardware-tiered-profiles-526) | 推奨 24 GB Compose スタック（Chat + ZONOS3 TTS；Kokoro-82M と F5-TTS v1 は接続済み [#821](https://github.com/goodmai/basalt/issues/821)、[#903](https://github.com/goodmai/basalt/issues/903)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>全モデル一覧（16 モデル + Compose スタック 1 件）</summary>

| モデル / スタック | 用途と 24 GB Mac でのメモリ使用量 | 起動 |
|---|---|---|
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 12B QAT 普段使い向けチャット、ビジョン、音声入力（約 7.6 GB、Ladder 4/5 + Lunar 6/6）；`google/gemma-4-12B-it-assistant` を使う `--mtp` でデコード約 1.7 倍（[#935](https://github.com/goodmai/basalt/issues/935)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE（`A4B`）、Golden 検証済み（14.9 GB、56–63 tok/s、Ladder 4/5） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac 向け 31B dense PV-MACaQ 3.2 bpw（15.1 GB、14.1 tok/s、Ladder 4/5 + Lunar 4/6） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense PV-MACaQ 4-bit（15.3 GB、p50 11.6 tok/s、Ladder 4/5）；BF16 比：KL 0.0145、top-1 96.7 %、PPL +1.4 %（[#958](https://github.com/goodmai/basalt/issues/958)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense PV-MACaQ 3-bit、Ladder 5/5（11.5–12.4 GB、15.6–16.7 tok/s）；BF16 比：KL 0.057（通常の 3-bit は 0.095）（[#958](https://github.com/goodmai/basalt/issues/958)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE（`A3B`）3-bit MACaQ（14.6 GB、`#628` スイッチ WHT により 64–75 tok/s） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw トレリス量子化（10.0 GB、16k PPL 4.621） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO ネイティブ i-quant（11.8 GB、PPL 4.17、System One 300/300） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 37.7 GB の 35B MoE を SSD から 8.77 tok/s、スワップ 0 でストリーミング実行 | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 7.4 GB の 27B Hadamard 三値モデル、`--mtp` 有効時 27.1 tok/s | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B ハイブリッド畳み込み + アテンション MoE、Golden 検証済み（約 12.6 GB） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | **新規** · 1.7B ハイブリッド（畳み込み + フルアテンション + スライディングウィンドウアテンション、`lfm3`）、思考は `enable_thinking` で切り替え；156–170 tok/s、GPU ピーク 1.16 GB（[#971](https://github.com/goodmai/basalt/issues/971)、[#973](https://github.com/goodmai/basalt/pull/973)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | **新規** · 2B ビジョン言語モデル（`lfm3_vl`）、138–157 tok/s、GPU ピーク 1.72 GB、OCR 検証済み（[#971](https://github.com/goodmai/basalt/issues/971)、[#973](https://github.com/goodmai/basalt/pull/973)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=ja) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 43 言語対応 44.1 kHz ニューラル TTS（2.24 GB、RTF 0.23–0.26） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | 公式 768 タイリング対応ビジョンエンコーダ OCR（`/v1/pipeline`） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B ローカル System One 判定器（精度 98.9%、LLM トークン −77%） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |
| [`24gb-voice-zonos`](docs/i18n/ja/compose.md#bundled-hardware-tiered-profiles-526) | 推奨 24 GB Compose スタック（Chat + ZONOS3 TTS；Kokoro-82M と F5-TTS v1 は接続済み [#821](https://github.com/goodmai/basalt/issues/821)、[#903](https://github.com/goodmai/basalt/issues/903)） | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

</details>

### v0.14.0 の新機能（[変更履歴](CHANGELOG.md)）

- **Google のドラフターで動く Gemma 4。** `--mtp` は公式の `google/gemma-4-*-it-assistant` チェックポイントでドラフトします。12B ではデコードが平均 34.5 tok/s（1.68 倍、コールド TTFT 0.89 秒、M4 Pro、24 GB）に向上しました。26B-A4B MoE では明示的な `--mtp-model` に有意な高速化が見られないため（コールド TTFT 4.76 秒）、`--mtp` 単独では自動ドラフトをスキップします（TTFT 0.46 秒、常駐）（[#935](https://github.com/goodmai/basalt/issues/935)、[#946](https://github.com/goodmai/basalt/pull/946)、[#967](https://github.com/goodmai/basalt/issues/967)）。
- **Gemma 4 のその他の改善。** K=V 共有行が `--kv-bits` と併用でき、通常のプレフィルは KV 共有レイヤーを飛ばし、E2B/E4B のレイヤー別埋め込みテーブルはディスクに置いたままにでき（`--experimental-ple-on-disk`）、12B 統合モデルは OpenAI の `input_audio` を受け付け、`image_url.detail` でリクエストごとの画像トークン予算を指定できます（low → 70、high → 1120 トークン）（[#946](https://github.com/goodmai/basalt/pull/946)）。
- **思考は予算内に収まります。** `max_tokens` は回答だけを制限し、思考には独自の予算があります。これはすべてのエンドポイントに適用され、以前は 12B が空の応答を返していた Gemma 4 にも適用されるようになりました（[#908](https://github.com/goodmai/basalt/issues/908)、[#921](https://github.com/goodmai/basalt/issues/921)、[#953](https://github.com/goodmai/basalt/issues/953)）。強制的に閉じた思考は再開されず、`chat_template_kwargs.enable_thinking` で思考を切り替えられ、Qwen にはオプトインのループ脱出遷移が加わりました（[#962](https://github.com/goodmai/basalt/issues/962)、[#965](https://github.com/goodmai/basalt/pull/965)、[#923](https://github.com/goodmai/basalt/issues/923)）。Nemotron、Mistral、Inkling 2 には強制終了の遷移が入ります（[#922](https://github.com/goodmai/basalt/issues/922)、[#973](https://github.com/goodmai/basalt/pull/973)）。
- **品質を数値で測定。** `basalt models quality <pack> --reference <file>` は、BF16 リファレンスに対する KL、top-1 一致率、PPL 比でパックを採点します。最初の結果：`Qwen3.8-27B-PV-MACaQ-4bit` は KL 0.0145、top-1 96.7 %、PPL +1.4 %；PV-MACaQ 3-bit は KL 0.057（通常の 3-bit は 0.095）；`gemma-4-12B-it-qat-4bit` は KL 0.042（[#958](https://github.com/goodmai/basalt/issues/958)）。
- **新しいモデル。** GigaChat3.1-10B-A1.8B と GigaEdge-LLM（[#900](https://github.com/goodmai/basalt/pull/900)）、`Hy-MT3-30B-A3B`（`hy_v3`、[#911](https://github.com/goodmai/basalt/pull/911)）までの Hy-MT3 翻訳ファミリー、実重みで動く Kokoro-82M と F5-TTS（[#902](https://github.com/goodmai/basalt/pull/902)、[#910](https://github.com/goodmai/basalt/pull/910)）、そして LiquidAI **LFM3-1.7B**（`lfm3`：156–170 tok/s、ピーク 1.16 GB；[#971](https://github.com/goodmai/basalt/issues/971)、[#973](https://github.com/goodmai/basalt/pull/973)）。
- **エキスパートのストリーミング。** エキスパートキャッシュはアリーナプランナーがサイズを決め、減衰付きの使用頻度で追い出します：`Hy-MT3-30B-A3B` は 7.75 → 16.46 tok/s、`Qwen3.6-35B-A3B` 8-bit は +9 %（[#914](https://github.com/goodmai/basalt/pull/914)）。`--expert-profile` はルーティング回数から常駐させるエキスパートを学習し、再起動後に読み込み直します（[#957](https://github.com/goodmai/basalt/issues/957)、未計測）。
- **エージェントと API 互換性。** Qwen3-Coder-Next ではエージェントの 2 ターン目のプレフィルが 3,342 トークン中 61 トークンで済み、TTFT が 50 s から 3.4 s に短縮しました（[#885](https://github.com/goodmai/basalt/pull/885)）。強制ツール呼び出しには XML 文法が使われます（[#642](https://github.com/goodmai/basalt/issues/642)）。`--pin-model`、131072 を超える `max_tokens` の切り詰め、Anthropic の prompt-too-long の文言、OpenCode のセッションヘッダーに対応しました（[#959](https://github.com/goodmai/basalt/issues/959)、[#965](https://github.com/goodmai/basalt/pull/965)）。
- **テレメトリーとテスト。** 帯域テレメトリーはフォワードごとにドラフターと検証の重みバイトを数えます（[#954](https://github.com/goodmai/basalt/issues/954)）。`retokenized_prefix_mismatches` カウンターとプロンプトキャッシュ破損テスト（[#964](https://github.com/goodmai/basalt/issues/964)）、ツール呼び出しのエッジケーステスト（[#963](https://github.com/goodmai/basalt/issues/963)）、LeJEPA の qrels とサーブ時 SIGReg（[#930](https://github.com/goodmai/basalt/issues/930)）、e-means のホスト同期削減（[#836](https://github.com/goodmai/basalt/issues/836)）。

---

## 推論: 40B MoE を 67 tok/s、27B を 7.4 GB、37.7 GB MoE をスワップ 0 で — 使い慣れた API の裏側で高速動作

- **1 行で Claude Code を自分の GPU 上で実行。** `ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude` — 本番の API キーには一切触れません。OpenAI SDK、OpenCode、Continue、Cline、aider は OpenAI API 経由で接続でき、Claude Desktop と Cursor は MCP 経由で接続できます（ツール単位・グループ単位の `--mcp-enable` / `--mcp-disable` に対応、[#488](https://github.com/goodmai/basalt/pull/488)）。
- **ノート PC でも高速。** M4 Pro 24 GB 環境で: Recursive `Flint-40B-A2.5B`（`oQ3e`）が 17.61 GB で 67.02 tok/s のデコード速度を達成（[#522](https://github.com/goodmai/basalt/pull/522)）。`Ornith-1.5-35B-A3B-MACaQ-3bit` はシングルパス `MACaQSwitchLinear` WHT + `gatherQuantizedMM` カーネル（MoE カーネル `3.41×` 高速化、Gemma 4 26B-A4B のエンドツーエンド `+82%`、[#628](https://github.com/goodmai/basalt/pull/628)）により 14.6 GB で 64–75 tok/s で動作。`Qwen3.5-9B-PV-MACaQ-4bit` は 8-bit と完全な `4/5` Ladder 一致を保ったまま p50 `43.2 tok/s`（8-bit 比 `+52%` 高速化、`−33%` RAM）に到達。`Gemma-4-31B-it-PV-MACaQ-3.2bpw` は 4-bit では OOM となる 24 GB Mac に 31B dense を `15.1 GB` で収容し（`14.1 tok/s`、Ladder `4/5` + Lunar `4/6`）動作。Qwen3-4B は 78–89 tok/s。Ternary Bonsai 2 27B は 7.4 GB に収まり 20.9–21.5 tok/s、MTP ヘッド併用で 27.1 tok/s、コード編集時のプロンプトルックアップで 31–38 tok/s（[#239](https://github.com/goodmai/basalt/pull/239), [#263](https://github.com/goodmai/basalt/pull/263)）。`.gguf` GSQ-RCO / `i-quant` チェックポイントはカスタム Metal カーネル上で直接実行できます（[#433](https://github.com/goodmai/basalt/pull/433), [#515](https://github.com/goodmai/basalt/pull/515)）。
- **RAM を超えるモデルをスワップ 0 で実行。** `Qwen3.6-35B-A3B-8bit`（37.7 GB）はバッチ化 POSIX AIO と `LIO_NOWAIT` 次層 SSD エキスパート先読み（`--expert-streaming`、[#477](https://github.com/goodmai/basalt/pull/477), [#478](https://github.com/goodmai/basalt/pull/478), [#516](https://github.com/goodmai/basalt/pull/516)）、さらに UMA 対応 L0/L1/L2 階層化 KV キャッシュ（`TieredKVHierarchyCore`）および適応型ヘテロジニアスプランニング（[#627](https://github.com/goodmai/basalt/pull/627)）により、24 GB Mac 上でスワップ 0 のまま 8.77 tok/s でデコードします。
- **投機的・実験的デコーディング。** プロンプトルックアップにより、greedy 出力を一切変えずにコード編集で 1.84–2.66×（Bonsai 2 27B、[#239](https://github.com/goodmai/basalt/pull/239)）、3.45–3.62×（Gemma 4 12B、[#265](https://github.com/goodmai/basalt/pull/265)）の高速化を実現。`--mtp` は Bonsai 2 / Inkling 2 で動作、`--experimental-smallm-kernel` は `M=4..8` 検証ウィンドウを高速化（[#208](https://github.com/goodmai/basalt/issues/208)）、`--experimental-dllm` は `llada` で Fast-dLLM を実行（[#819](https://github.com/goodmai/basalt/issues/819)）、`--experimental-loop-exit` はループモデルの早期終了を行います（[#820](https://github.com/goodmai/basalt/issues/820)）。`SpecTr` OT + `Residual Race`、`EAGLE-3`、`DiffuCD` は内部研究カーネル（`serve` 未接続）、`--experimental-dflash` は接続まで CLI で拒否されます（[#574](https://github.com/goodmai/basalt/issues/574)）。
- **次のターンは新規トークン分だけのコストに。** ハイブリッドモデルにも対応したプレフィックスツリー・プロンプトキャッシュを搭載。Ornith-1.5-9B で 12.6k トークンのエージェントプロンプトを使った場合、2 ターン目は約 36 秒ではなく約 1 秒で完了します（[#82](https://github.com/goodmai/basalt/pull/82)）。
- **より少ないメモリでロングコンテキストを実現。** 厳密ゾーン指定付き KV 量子化（`4|8|k8v4` に加え、`KVarN` 2D バランシング、不偏 1-bit `QJL`、`ChanMix`/`ThinKV`、クロスリンガル `HeadKV` RBO 転移、セントロイド `RQ-KV`、`turbo3|turbo4|turbo8v4`、RoPE ペアキー用 `polar4`、[#472](https://github.com/goodmai/basalt/pull/472), [#590](https://github.com/goodmai/basalt/pull/590), [#602](https://github.com/goodmai/basalt/pull/602)）により、Qwen3-4B で 16k プロンプトのピークメモリが 3.11 GB から 1.03 GB に削減されます（[#159](https://github.com/goodmai/basalt/pull/159)）。
- **ニューラル TTS、ASR、OCR、ビジョン — および画像/動画/TTS スキャフォールド。** 実ウェイトで検証済みのバックエンド：`Zyphra/ZONOS3-Mini-hf`（`44.1 kHz`、43 言語、2.24 GB、RTF 0.228–0.263、[#527](https://github.com/goodmai/basalt/pull/527)）、`Nemotron Transcribe` / Apple `SpeechAnalyzer`（`--speech-analyzer`）、`DeepSeek-OCR-2`（[#476](https://github.com/goodmai/basalt/pull/476)）、ビジョン VLM（Gemma 4、Qwen3.5）。Video Studio（`LTX-2.5 AV-DiT`、`Kandinsky 6.0`、`LingBot-Video`、`Wan 2.2`）、画像/音楽生成（`FLUX.3`、`Z-Image-Turbo`、`SeedVR2`、`ACE-Step 1.5`、`Iris-3B`、`SANA-1.5`）、およびその他の TTS/音声エンジン（`Kokoro-82M`、`Qwen3-TTS`、`CosyVoice 3`、`Chatterbox`、`Pocket TTS`、`LFM2.5-Audio`）は現在 **スキャフォールド（scaffold）**（固定シード・部分テンソル一致）として同梱されており、実ウェイト対応は [#824](https://github.com/goodmai/basalt/issues/824)、[#821](https://github.com/goodmai/basalt/issues/821)、[#818](https://github.com/goodmai/basalt/issues/818)、[#826](https://github.com/goodmai/basalt/issues/826) で追跡しています。
- **包括的なローカルスタック + Swift SDK。** ツール呼び出し、JSON スキーマ・正規表現・文法制約出力（XGrammar）、Meta `Muse-Glimmer-30B`（[#534](https://github.com/goodmai/basalt/pull/534)）、`Ripple-65B`、`Nemotron-3.5-Lightning`（[#522](https://github.com/goodmai/basalt/pull/522)）、`DeepSeek-OCR-2`（[#476](https://github.com/goodmai/basalt/pull/476)）、`/v1/embeddings`、`/v1/rerank`、`BasaltFoundationModels` Swift SDK（[#606](https://github.com/goodmai/basalt/pull/606)）、`swift-huggingface` Xet ダウンロード（[#587](https://github.com/goodmai/basalt/pull/587)）、リクエストごとの LoRA/PHM/OFT アダプタ切り替え、クラウドより LAN を優先する順序付きフォールバックティア（[#480](https://github.com/goodmai/basalt/pull/480)）を備えています。
- **PV-MACaQ 3-bit で 27B が 24 GB に収まり高速動作。** `Qwen3.8-27B-PV-MACaQ-3bit` は M4 Pro で 11.5–12.4 GB・15.6–16.7 tok/s のまま Official Ladder 5/5（`lunar` 6/6 を含む）を通過。標準 4-bit は 4/5 段、15.3 GB、11.6 tok/s でした。`--speculative-lookup` はビジョンタワー付き Qwen3.5/3.8 チェックポイントでも動作するようになり（ドラフト採択率 43–51%、コード編集で +17%）、`--kv-bits kvarn|kvarn-qjl`（2-bit KV）と `--attention-backend moba` が `basalt serve` に接続され 4k passkey を通過します（[#632](https://github.com/goodmai/basalt/issues/632)、[#634](https://github.com/goodmai/basalt/issues/634)）。チェックポイント: [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX)、[`goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX)。

詳細: [REST API](docs/i18n/ja/rest-api.md) · [外部ツール連携](docs/i18n/ja/integrations.md) · [コマンドとフラグ](docs/i18n/ja/commands.md) · [モデル一覧](docs/i18n/ja/models.md) · [ベンチマーク](docs/i18n/ja/benchmarks.md)

## 学習と量子化: ユニバーサル any-to-any 変換、PV-MACaQ & LoRA/PHM/OFT

- **ユニバーサル any-to-any 量子化コンバータ（`basalt models convert`）。** `affine`、`mixed`、`mxfp4`、`nvfp4`、`nf4`、`MACaQ`（`affine` / `mxfp4` / `moe` 2.8 bpw ルータ重み付き Hessian、[#537](https://github.com/goodmai/basalt/pull/537), [#599](https://github.com/goodmai/basalt/pull/599)）、`FlatQuant` & `LIRQuant`（[#588](https://github.com/goodmai/basalt/pull/588), [#594](https://github.com/goodmai/basalt/pull/594)）、`SINQ` / `A-SINQ` / `EAQuant`（[#561](https://github.com/goodmai/basalt/pull/561)）、`QTIP`（`2.0–3.0 bpw`、[#494](https://github.com/goodmai/basalt/pull/494)）、`GSQ-RCO`、`.gguf` i-quant & `MACaQ-R` を CLI、REST `/v1/models/convert*`、macOS `ConvertModelSheet` で同一仕様で相互変換できます（[#546](https://github.com/goodmai/basalt/issues/546)）。`QuIP# E8P`（`E8PLinear`）、`TurboBoA` Babai–LLL、`SVD-LLM V2` / `OptimalBrainRestoration` は `--to` 未接続の内部モジュールであり、`--qat-refine`（`QAT STE`）と `--audit`（`QuantizationAuditCore`）は計画中・未接続です（[#616](https://github.com/goodmai/basalt/issues/616)）。
- **量子化後 PV-Tuning & PV-MACaQ。** `basalt models convert --to macaq:affine:4:64 --pv-tune` は、連続値スケール/バイアス更新と Walsh–Hadamard ブロック上の離散 Hessian 反転リファインメントを交互に実行します。`Qwen3.5-9B` では `8-bit → 4-bit PV-MACaQ` により RAM を 33% 削減（`9.97 → 6.68 GB`）、デコード速度を `+52%` 向上（`27.3 → 41.6 tok/s`、p50 `43.2`）させつつ `4/5` Ladder の完全一致を維持（`valKL = 0.0044`）。2–3-bit チェックポイントでは 3 分未満でパープレキシティ劣化を 8.7–29% 回復します（[#486](https://github.com/goodmai/basalt/pull/486), [#545](https://github.com/goodmai/basalt/pull/545)）。
- **蒸留、事後学習、クラスタキャリブレーション。** `basalt models distill` と `basalt models train`（SFT）が `lora` / `phm` / `oft` アダプタ（任意の `--quantized-base-bits` `LR/40` 対応、[#501](https://github.com/goodmai/basalt/pull/501), [#508](https://github.com/goodmai/basalt/pull/508)）を学習し、オンライン `ADPO` がエンジン内で動作、`basalt cluster` + `--cluster-peers` が複数 Mac の分散キャリブレーションを接続します（[#565](https://github.com/goodmai/basalt/issues/565)）。`--dpo-pairs`（`SFT → DPO`）と `--adalora-target-rank` は現在 `models train` で拒否されます（オフライン DPO/GRPO は [#822](https://github.com/goodmai/basalt/issues/822)）。`DDP + ZeRO-2`、`DiLoCo` + `PowerSGD`、`ZB-H1`、`Expert-Parallel MoE` は複数 Mac 学習に未接続の内部研究コアです。
- **品質ゲート付きでサービング中に学習。** タイムスライス方式の MCP `distill`、検証済みデータのみを使う `train_experts`、`train-jepa`、そしてホールドアウト KL またはパープレキシティが悪化した場合のビット単位ロールバックを備えています。

詳細: [学習コマンド](docs/i18n/ja/commands.md) · [自己学習、蒸留と品質ゲート](docs/i18n/ja/research-tools.md#self-training-train_experts)

## Compose: 宣言的 `basalt.yaml v2.2`、ビジネスガバナンス & 117 種のハードウェアプロファイル

- **モデルのための docker-compose（`basalt.yaml v2.2`）。** ローカルおよびクラウドモデル、RAM 重複排除プランナ、スペシャリストプロファイル、`resident` / `on-demand` / `sequential` メモリモード、`BusinessOrchestrator` 5 コンポーネントルーティング、`LANTERN` セマンティックキャッシュ、`HITL` 承認ゲート（`/v1/mcp/approvals`）、`LAAS-CNRS` ニューロシンボリック知識コア（`SymbolicKnowledgeGraph`）を 1 つの宣言的ファイルで定義できます（[#607](https://github.com/goodmai/basalt/pull/607), [#625](https://github.com/goodmai/basalt/pull/625), [#626](https://github.com/goodmai/basalt/pull/626)）。
- **あらゆる Mac（`16 GB`〜`256 GB`）向け 117 種の組み込みプロファイル。** 9 つのユニファイドメモリ階層（`16gb`、`24gb`、`32-36gb`、`48gb`、`64gb`、`96gb`、`128gb`、`192gb`、`256gb`）× 13 のワークロード類型を 1 コマンドで起動できます（`basalt compose up 24gb-voice-zonos`、[#528](https://github.com/goodmai/basalt/pull/528)）。
- **収まらない構成は事前拒否、差分はライブ適用。** `basalt compose plan` はダウンロード前に Hub からモデルサイズを算出してメモリ超過を拒否し、`compose diff` / `compose up` は差分をクリーンにホットリロードします。`compose bench` は宣言的ベンチマークスイートを実行し、リーダーボードバンドルをエクスポートします（[#505](https://github.com/goodmai/basalt/pull/505)）。
- **ローカル判定器、キャリブレーション済みルーティング & クラウド予算管理。** `OpenJev-Flash-9B-4bit` は 98.9% のトリアージ精度を達成しながら後段 LLM のトークン消費を 77% 削減します（[#465](https://github.com/goodmai/basalt/pull/465)）。温度スケーリング付き `CalibratedRouterGate` + `Gemini Decision 1` が日次 USD 上限内で高難度クエリを適切にルーティングし（[#418](https://github.com/goodmai/basalt/pull/418), [#622](https://github.com/goodmai/basalt/pull/622)）、知覚された文書や音声テキストはデフォルトで Mac の外に出ません。

詳細: [compose リファレンスと実測値](docs/i18n/ja/compose.md) · [パイプラインプリセットとメモリモード](docs/i18n/ja/pipelines.md) · [Gemini によるクラウド判断](docs/i18n/ja/cloud-decisions.md)

## Research: 実行中のモデルを解剖する

- **Model X-ray、トークン単位寄与度 & Belnap 認識論的ゲーティング。** `model_describe`（`MACaQ` / `FlatQuant` / `LIRQuant` モジュールマニフェストを報告、[#630](https://github.com/goodmai/basalt/pull/630)）、`model_tensors`、`model_tensor`、`kv_inspect`、`trace_run`、`trace_tokens`（Gemma BOS 自動処理付き、[#630](https://github.com/goodmai/basalt/pull/630)）、`/v1/xray/tokens` のトークン単位対数確率およびハルシネーションリスク（[#613](https://github.com/goodmai/basalt/pull/613)）、`Score d'influence` ヘッド寄与度（[#622](https://github.com/goodmai/basalt/pull/622)）、Marchenko–Pastur スペクトル、4 値 Belnap `SIXTEEN_3` 証拠状態（[#500](https://github.com/goodmai/basalt/pull/500)）、複素 MVN フェーザプローブ（[#509](https://github.com/goodmai/basalt/pull/509)）、Fisher–Rao ドリフト（[#503](https://github.com/goodmai/basalt/pull/503)）、`/api/v1/metrics` の OpenMetrics（[#458](https://github.com/goodmai/basalt/pull/458)）を提供します。
- **可逆サージェリー & 機構的回路解析。** `serve --research-tools` により、`intervene`（条件付きアブレーション、GQA グループパッチング、認知ヌルスペース & アンチステアリングガードを含む、[#600](https://github.com/goodmai/basalt/pull/600)）、`MAO-SNMF` 特徴分解、`weights_delta`、ライブ `tensor_pack`/`tensor_unpack`、`activation_contrast`、`steer_search`/`steer_commit`、`experiment_compare`、`introspect` が利用可能です。すべての実験は TTL とジャーナルを持つ取り消し可能なオーバーレイとして適用され、ディスク上の重みは一切変更されません。
- **モデルが書いたコードを実際に実行するベンチマーク。** 地球から月へのミッションを最終段とする 5 段のラダーは、未知の入力に対してモデル自身のコードを実際に実行して採点します。ARC-AGI は公式の pass@2 ルールで評価します。

詳細: [リサーチツール](docs/i18n/ja/research-tools.md) · [研究基盤（95 本以上の論文）](docs/i18n/ja/research-foundations.md) · [ベンチマーク](docs/i18n/ja/benchmarks.md) · [serve フラグ](docs/i18n/ja/commands.md)

## Basalt for Mac: macOS 27 Liquid Glass をワンキーまたはワンクリックで

- **監視付きエンジン上のネイティブ SwiftUI アプリ。** macOS 27 Liquid Glass 向けに構築され（[#479](https://github.com/goodmai/basalt/pull/479)）、英語とロシア語に対応（[#456](https://github.com/goodmai/basalt/pull/456)）: ウォームウィンドウ起動 257 ms、アイドルウェイクアップ 0 回、2,000 メッセージのスレッドでもストリーミングトークンあたり p95 7.4 ms、`⌥Space` クイック質問オーバーヘッド 40 ms を実現しています（[#463](https://github.com/goodmai/basalt/pull/463)）。
- **ユニバーサルコンバータ UI、Hugging Face Hub & 実験的 Studio パネル。** `ConvertModelSheet` からモデル変換を直接実行（QAT/監査トグルは計画中 [#616](https://github.com/goodmai/basalt/issues/616)）、10 Hz SSE テレメトリと Xet ダウンロードで Hugging Face を閲覧・公開（[#587](https://github.com/goodmai/basalt/pull/587)）、Video/Image Studio UI をプレビュー可能（現在はスキャフォールド；実ウェイト生成は [#824](https://github.com/goodmai/basalt/issues/824)）。
- **Compose Profiles（`⌥⌘C`）、ローカル音声 & `basalt://` ワンクリック起動。** Mac の RAM 階層（`16–256 GB`、[#528](https://github.com/goodmai/basalt/pull/528)）に応じた上位プロファイルを自動推奨し、Apple `SpeechAnalyzer` + `ZONOS3-Mini` で実ウェイト音声を実行（その他の TTS/全二重バックエンドはスキャフォールド：[#821](https://github.com/goodmai/basalt/issues/821), [#826](https://github.com/goodmai/basalt/issues/826)）。`basalt://run?model=...`、`⌥Space`、Shortcuts、Spotlight、公証済み `.dmg` に対応します。


**Basalt.app: エンジン上で稼働中の Compose とインスペクタ付きチャット**（macOS 27 Liquid Glass、ダーク/ライト）:

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — エンジン上で有効な Compose プロファイル" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — インスペクタを開いたチャット" width="49%"></picture></p>

詳細: [Basalt for Mac](docs/i18n/ja/mac-app.md)

---

## クイックスタート

動作要件: macOS 27+、Xcode 27.0+ / Swift 6.4（Metal ツールチェーン `xcodebuild -downloadComponent MetalToolchain` を含む）、Apple Silicon M1–M4、モデルに応じて 2–38 GB のディスク空き容量。詳細な手順、ソースからのビルド、および `./basalt-claude` ランチャーについては [docs/i18n/ja/install.md](docs/i18n/ja/install.md) を参照してください。

**Xcode もビルドも不要 — ビルド済み Apple Silicon バイナリを 2 行で実行**（macOS 27+、Apple Silicon。`mlx.metallib` はアーカイブに同梱。初回起動で 12 GB のモデルをダウンロードします。軽く始めるなら `goodmai/gemma-4-12B-it-qat-4bit` を指定）:

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX --speculative-lookup --rest
```

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt          # builds CLI & server from source

basalt onboard                              # picks a model that fits your Mac and downloads it
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# in another terminal: Claude Code, backed by your own GPU
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

24 GB Mac で 37.7 GB の MoE モデルをストリーミング実行する、あるいはマルチモデル Compose システムを起動する:

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest

basalt compose plan 24gb-voice-zonos
basalt compose up 24gb-voice-zonos          # 117 profiles across 16–256 GB Macs
```

チェックアウトから Mac アプリを起動する（初回起動時に `basalt://` ワンクリックリンクが自動登録されます）:

```bash
./scripts/bundle_app.swift                  # release build, Metal kernels, then .build/Basalt.app
open .build/Basalt.app
```

ローカルの 4B–12B モデルはフロンティアモデルの単純な置き換えではありません。プライベート、オフライン、コストゼロのエージェント作業や、ローカル/クラウドのハイブリッドシステムのための選択肢です。`basalt fit` はお使いのマシンで実際に何が動作するかを判定します。モデル一覧表では、何が *動作しなかったか* も併せて記載しています。

Swift 製 MLX ネイティブツールを増やしたい方は **Star** を押してください。また、お使いの Mac の機種と tok/s を添えて Issue を立ててください — [ベンチマーク表への行追加 PR](docs/i18n/ja/benchmarks.md#benchmarks) も歓迎します。

---

## ドキュメント

> 翻訳済みドキュメントは `docs/i18n/` にあります: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/)。

| トピック | ドキュメント |
|---|---|
| インストール、動作要件、ソースビルド、`./basalt-claude` | [docs/i18n/ja/install.md](docs/i18n/ja/install.md) |
| CLI コマンド、`serve` フラグ、プロンプトキャッシュ、CacheBlend、PV-Tuning | [docs/i18n/ja/commands.md](docs/i18n/ja/commands.md) |
| REST API: セキュリティ、モデル管理、OpenAI、Anthropic、画像、SSE、OpenMetrics、Swagger | [docs/i18n/ja/rest-api.md](docs/i18n/ja/rest-api.md) |
| Claude Code、OpenCode、OpenAI SDK、Claude Desktop・Cursor 向け MCP | [docs/i18n/ja/integrations.md](docs/i18n/ja/integrations.md) |
| 検証済みモデル、`goodmai` Hub スタックとダウンロード | [docs/i18n/ja/models.md](docs/i18n/ja/models.md) |
| 機能一覧、ベンチマークラダー、ARC-AGI、実測値の出典 | [docs/i18n/ja/benchmarks.md](docs/i18n/ja/benchmarks.md) |
| パイプラインプリセットとメモリモード | [docs/i18n/ja/pipelines.md](docs/i18n/ja/pipelines.md) |
| クラウド判断: Gemini Decision 1、マルチモーダルメディア、キャリブレーション教師 | [docs/i18n/ja/cloud-decisions.md](docs/i18n/ja/cloud-decisions.md) |
| `basalt compose` リファレンスと実測値 | [docs/i18n/ja/compose.md](docs/i18n/ja/compose.md) |
| Basalt for Mac と `basalt://` ディープリンク | [docs/i18n/ja/mac-app.md](docs/i18n/ja/mac-app.md) |
| Model X-ray、テレメトリ、実験、自己学習、蒸留 | [docs/i18n/ja/research-tools.md](docs/i18n/ja/research-tools.md) |
| 数学的・科学的研究基盤（85 本以上の論文と謝辞） | [docs/i18n/ja/research-foundations.md](docs/i18n/ja/research-foundations.md) |
| プロジェクト構成、アーキテクチャ解説、スクリプト、依存関係 | [docs/i18n/ja/architecture.md](docs/i18n/ja/architecture.md) |
| アーキテクチャパターンとモジュール（ロシア語） | [docs/ARCHITECTURE_PATTERNS_AND_MODULES.md](docs/ARCHITECTURE_PATTERNS_AND_MODULES.md) |
| クラウド: OpenRouter 設定、コスト最適化、モデル比較 | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| AI エージェントを用いた basalt 開発 | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) |
| ロードマップ、プライバシーポリシー | [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| エージェント CLI に関する研究ノート、チェックリスト、仕様（ロシア語） | [docs/features.md](docs/features.md) · [docs/specs/FEATURES_CHECKLIST.md](docs/specs/FEATURES_CHECKLIST.md) · [docs/specs/AUDIT_CHECKLIST.md](docs/specs/AUDIT_CHECKLIST.md) · [docs/specs/EMOJI_AS_CODE.md](docs/specs/EMOJI_AS_CODE.md) |
| コントリビュート、変更履歴 | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## ライセンス

[MIT](LICENSE) © 2026 goodmai

モデルの重みは本ライセンスの対象**外**です — HuggingFace 上の各モデルにはそれぞれ独自のライセンス条件が適用されます。
