<p align="center"><img src="images/logo.svg" alt="logo basalt" width="128"></p>

# basalt — Mac Anda kini menjadi lab AI.

> Layani, latih, kuantisasi, susun, dan bedah LLM terbuka, VLM, DiT gambar/video/musik, model segmentasi, neural TTS, ASR, dan OCR di Apple Silicon. Satu biner Swift 6.4 mendukung **OpenAI API, Anthropic API, dan MCP**, dengan aplikasi native macOS 27 Liquid Glass di atasnya. Tanpa Python saat runtime. Tanpa cloud kecuali Anda memintanya.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [한국어](README.ko.md) · [Português](README.pt.md) · **Bahasa Indonesia** · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[Situs Web — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **Tidak berafiliasi dengan [jesdga95/basalt](https://github.com/jesdga95/basalt).** Proyek ini — goodmai/basalt, Swift dan MLX untuk Apple Silicon, yang dikembangkan sejak April 2026 — tidak terkait dengan mesin inferensi C++/CUDA untuk GPU NVIDIA yang menggunakan nama yang sama pada Oktober 2026. Kami akan beralih ke nama baru pada rilis mendatang.

📖 **Monograf 1:** [Evolusi arsitektur jaringan saraf, 1958–2027](docs/monograph/evo.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#816](https://github.com/goodmai/basalt/issues/816)

📖 **Monograf 2:** [Evolusi kronologis metode fine-tuning jaringan saraf, 2018–2027](docs/monograph/finetune.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **Monograf 3:** [Interpretabilitas melalui interaksi fitur dan model aditif, 2006–2027](docs/monograph/additive.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **Monograf 4:** [Arsitektur MoE modular, penggabungan pakar, pencangkokan & kontrol siklus hidup (2024–2027)](docs/monograph/moe-experts.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · epik [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **Monograf 5:** [Bedah ruang bobot, abliterasi, unlearning & kebangkitan pengetahuan 4-bit (2024–2027)](docs/monograph/weight-surgery.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **Monograf 6:** [Intisari Frontier Desember 2026 — prefill sub-kubik, atensi jarang, KV tersegel & perutean MoE aman](docs/monograph/frontier-dec2026.id.md) oleh Aleksei Boklag, dalam 12 bahasa ([semua](docs/monograph/README.md)) · daftar periksa [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **Monograf 7:** [Visualisasi 3D dan proyeksi ruang bobot serta arsitektur MoE (2000–2027)](docs/monograph/weight-viz-3d.en.md) oleh Aleksei Boklag, dalam EN & RU ([semua](docs/monograph/README.md)) · daftar periksa [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **Monograf 8:** [Tinjauan Frontier AI Global — 19 klaster dalam 11 bahasa (Des 2026–2027)](docs/monograph/frontier-dec2026-2027.ru.md) oleh Aleksei Boklag, sumber RU ([semua](docs/monograph/README.md)) · daftar periksa [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **Monograf 9:** [AI di dunia 3D/4D, mesin gim & generasi ruang-waktu (2025–2027)](docs/monograph/worlds-3d-4d.ru.md) oleh Aleksei Boklag, sumber RU ([semua](docs/monograph/README.md)) · daftar periksa [#1813](https://github.com/goodmai/basalt/issues/1813) · taksonomi [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **Monograf 10:** [Perbaikan diri rekursif, pengemudian aktivasi, abliterasi & kuantisasi agen penalaran (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md) oleh Aleksei Boklag, sumber RU ([semua](docs/monograph/README.md)) · daftar periksa [#1829](https://github.com/goodmai/basalt/issues/1829) · taksonomi [#1312](https://github.com/goodmai/basalt/issues/1312)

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

<p align="center"><img src="images/models-hive.svg" alt="Model terbuka yang dijalankan basalt: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Menjalankan model open-weight di Apple Silicon. Keluarga terverifikasi logit ada di bawah; paket terverifikasi tersedia di <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a> (lihat <a href="docs/models.md#verified-models">docs/models.md</a>). Model Anthropic bersifat closed-weight dan tidak ada di dalam hive; <i>API</i> Anthropic didukung sehingga Claude Code dapat berkomunikasi langsung dengan model lokal.</sub></p>

**Lima hal dalam satu repositori:** server inferensi lokal yang berbicara OpenAI/Anthropic/MCP, kuantisasi universal any-to-any & pelatihan LoRA/PV-MACaQ, `basalt compose` multi-model deklaratif, mikroskop **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) langsung, dan aplikasi native macOS 27 Liquid Glass.

### Yang baru di v0.22.0 ([catatan perubahan](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2 mencapai rata-rata 79,18 token/detik pada tiga tugas. Pada penyuntingan kode yang sama, DFlash2 meningkatkan laju dari 31,68 menjadi 74,94 token/detik.

### Yang baru di v0.21.0 ([catatan perubahan](CHANGELOG.md))

- **LookAtMyQuant (Wave 1–4) & Paritas Solo M4 Pro ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** Kompilator knapsack KL, embedding Softmax-Fisher, kalibrasi jejak berpikir, RHT Sylvester×Paley & kernel Metal trellis SRAM, spill NVMe `k2v1`/`k2v1_disk`, Float64 LDLQ, verifikasi pohon GDN, serta loader natif `OpGraph`/`Turbo4` (**`83.30 tok/s`** plain di `Turbo4-3.6GB` — **`96.6%`** dari donor `86.26 tok/s`; **`124.09 tok/s`** di `gemma-4-e2b-it-4bit`, mengungguli `donor-omlx` `121.44 tok/s`).
- **Observatorium Bobot 3D, Step-JEPA & Hipotesis PHOTON ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** Observatorium interaktif `BasaltMac` (6 metode Monografi 7) + 4 alat MCP `xray_*` (`90` total / `55` eksperimental), Step-JEPA tulang punggung tunggal, dan percepatan `H1`/`H2` (`141.75 tok/s` SLO di PHOTON-16x MACaQ 4-bit).
- **Penguatan Magnitude, Audit `main` & GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** DFlash2 GigaChat4-37B-A4B (penerimaan `70.2%`, `26.33 tok/s` SLO, baca SSD `-59.3%`), kebijakan cache SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR (`Qwen3-Coder-Next` `14.74 tok/s` SLO), penahanan symlink (`DJ-16`), I/O pipe Mutex non-blocking (`DJ-9`), dan penjaga ReDoS (`DJ-21`).

### Yang baru di v0.20.0 ([catatan perubahan](CHANGELOG.md))

- **Runtime Asli Gemma-4 PHOTON-16x, Prefill Vektor `2.8K tok/s` & Paket MACaQ 4/3-bit ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** Dukungan heterogen `PHOTONForCausalLM` (`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), prefill encoder vektor (`2,704–2,807 tok/s`), proteksi `Conv1d`, Hessian buffer `MACaQRefiner`, serta paket M4 Pro **4-bit** (`8.40 GB`, `131.4 tok/s`, `10.06 GB` @ `35K`) & **3-bit** (`6.91 GB`, `139.4 tok/s`, `8.49 GB` @ `35K`).
- **7 Mesin Catur Asli Swift SIMD + MLX GPU, Draughts NNUE GM v2 `512×8` & PlayStrategy Langsung ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Evaluator in-process Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover & Searchless, TS-21 INT16 HalfKAv2 + LazySMP, akumulator bitboard-XOR inkremental untuk Draughts NNUE `512×8`, dan bridge langsung PlayStrategy.org.
- **Gelombang G–I: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & Blob CAS HF ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, `ClusteredOutputHead`, `NVFP4`, konsumen kernel Metal eksternal + `KernelIR`, matriks Pareto UMA, kesiapan HY-MT3 chrF++, `MathFrontier`, routing HF AWQ/GPTQ/FP8/AutoRound, dan resolusi blob CAS HF Hub.

### Yang baru di v0.19.0 ([catatan perubahan](CHANGELOG.md))

- **Zero-Copy `pread` MoE Offload, Kernel Metal Panas, `Affine4/8` TensorOps KV & `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** Offload slab MoE GPU+RAM dua tingkat `pread64` dengan pengusiran S3-FIFO/LFU/LRU & perisai anti-pengusiran, `index.json` ketat + offset 64-bit, audit mandiri `native_kernel_status`, `FusedGPUSampler`, `verify_gemm`, prefill INT8 `oq_a8`, kenari paritas NAX `metalfe`, tolok ukur mikro rotating-buffer Cold-L2, `Affine4/8` TensorOps KV, `BoundarySnapshotStore`, `VisionFeatureCache`, perbaikan SWA multi-token `RotatingKVCache`, IO bersama `DFlash2` (`Qwen4-35B-A3B`) & `LoopCD`.
- **Penguatan Penyajian Produksi, Hub Multi-Registri, Admin Web Offline & `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (integrasi 1-klik Claude Code/Codex/OpenCode/Copilot + kesiapan TCP/HTTP langsung), TLS/mTLS, `ForwardFairnessScheduler`, pembatalan SSE bebas zombi, `IOGPUMemoryGuard`, autentikasi deny-by-default + batas DoS SSRF/DFA/param, `ModelScopeHubClient` + mirror kustom + antrean SHA-256 yang dapat dilanjutkan + penemuan Ollama/LM Studio zero-copy, dasbor `/admin` + `/admin/chat` 100% offline (Gridstack, `iogpu.wired_limit_mb`, Peta Panas Penggunaan 365 hari, Benchmark Runner), dan `BasaltMac` SwiftUI Pro (`AskAI`/`TalkAI`, Menubar Anti-Jitter, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, L10n EN/RU `556/556`).
- **Token Kontrol Universal, Paritas Visual LTX-2.5, CSA+HCA/PhaseKV, Speech/Omni & Linear-SSM Bobot Nyata, Implan SwiGLU & Siklus Hidup Pakar Modular ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** Penemuan otomatis tokenizer hari-0, perbaikan paritas visual/3D-VAE 7-bug LTX-2.5, backward FlashAttn BF16 ICLR 2027 & FP8/MXFP8 per-kanal `#546`, F5-TTS/CosyVoice3/Moshi/Omni, paritas bobot nyata RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2, implantasi neuron kondisional SwiGLU, **6 monograf riset dalam 11 bahasa (termasuk Portugis & Korea)**, dan **README 12-lokal**.
- **Ekspansi Multi-Permainan TS Solver v3 (`1919` Lichess Blitz Berperingkat, Catur/Dam/Narde 10-Papan & Pelatihan Otomatis Replay `TS-23`, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** Penggabungan tanpa overhead `TS-20` `rsLoRA` DoRA (`100%` menang hingga 1754 Elo, permainan simultan 10-papan), Short & Long Narde (`BackgammonNardeEnv` + Expectiminimax 21-lemparan + 10 papan), dan pelabelan ulang DAgger replay Lichess otonom + `SPRTShadowGate` 3-tingkat.

| Model | Arsitektur | Referensi |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | sliding-window + full attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | hybrid linear/full attention, dense | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | hybrid conv + attention, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + PLE v2, dense | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | Hybrid RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (128 pakar, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### Peluncuran satu klik (`Run with Basalt` · 95+ paket terverifikasi di [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc))

Setiap kartu model memiliki tombol **Run with Basalt** ([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en)) yang membuka `Basalt.app` melalui `basalt://run?model=...` atau mencetak perintah CLI yang tepat:

| Model / Stack | Peran & jejak memori di Mac 24 GB | Luncurkan |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3-bit PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; streaming `13.2 GB`), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4-bit PV-MACaQ (`~15 GB`, visi + obrolan) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · Biologi sel tunggal `CellGemma-E4B` 4-bit PV-MACaQ dengan penjaga kosakata gen | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | Model harian 12B QAT untuk obrolan, visi, dan audio (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 31B dense 3.2 bpw PV-MACaQ untuk Mac 24 GB (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B dense 3-bit PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3-bit MACaQ (`14.6 GB`, `64–75` tok/s dengan switch WHT) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | 35B MoE dalam `37.7 GB` yang di-streaming dari SSD (`8.77` tok/s, `0` swap) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard terner (`7.4 GB`, `27.1` tok/s dengan `--mtp`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | Stack Compose 24 GB yang direkomendasikan (Obrolan + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>Model terverifikasi lainnya (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| Model / Stack | Peran & jejak memori di Mac 24 GB | Luncurkan |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), terverifikasi golden (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B dense 4-bit PV-MACaQ (`15.3 GB`, `11.6` tok/s, KL `0.0145` vs BF16) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw trellis (`10.0 GB`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO i-quant native (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B hybrid conv + attention MoE, terverifikasi golden (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B hybrid conv/attention (`156–170` tok/s, puncak GPU `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B vision-language (`138–157` tok/s, puncak GPU `1.72 GB`, OCR terverifikasi) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | Neural TTS 44.1 kHz di 43 bahasa (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | OCR vision-encoder dengan tiling 768 resmi (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | Pengambil keputusan System One lokal 9B (`98.9%` akurasi, `−77%` token LLM) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## Inferensi, Multimodal & Streaming

- **API langsung pakai untuk alat Anda.** Arahkan Claude Code (`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDK, Continue, Cline, aider, Claude Desktop, dan Cursor (melalui MCP dengan `--mcp-enable`/`--mcp-disable`) langsung ke Mac Anda.
- **Cepat di Apple Silicon 24 GB.** Di M4 Pro 24 GB: `Flint-40B-A2.5B` mencapai `67.0` tok/s (`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit` `64–75` tok/s (`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit` `34.3–37.7` tok/s (`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit` `15.6–16.7` tok/s (`11.5–12.4 GB`, Ladder `5/5`), dan `Ternary Bonsai 2 27B` `27.1` tok/s dengan `--mtp` (`7.4 GB`).
- **Model lebih besar dari RAM, tanpa swap.** `--expert-streaming` melakukan streaming pakar MoE dari NVMe melalui AIO tergabung (`Qwen3.6-35B-A3B-8bit` 37.7 GB pada `8.77` tok/s, `0` swap; `Qwen4-35B-A3B` dalam `13.2 GB` pada `26.5` tok/s), dipasangkan dengan prefix-tree `PromptCache`, kuantisasi KV 2–8-bit (`kvarn`, `qjl`, `turbo4`, `polar4`), dan dekode spekulatif prompt-lookup (`1.8–3.6×` pada pengeditan kode).
- **Stack multimodal bobot nyata terverifikasi.** Backend gambar/video/audio/visi terverifikasi pada bobot nyata: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, dan `DeepSeek-OCR-2`.

Detail: [REST API](docs/rest-api.md) · [integrasi](docs/integrations.md) · [perintah dan flag](docs/commands.md) · [model](docs/models.md) · [tolok ukur](docs/benchmarks.md)

## Pelatihan & Kuantisasi

- **Konverter universal any-to-any (`basalt models convert`).** Konversi lintas `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ` (dense, MoE, dan 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP` (`2.0–3.0` bpw), dan `GSQ-RCO` — terhubung identik di seluruh CLI, REST `/v1/models/convert*`, dan macOS `ConvertModelSheet` ([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning & PV-MACaQ.** Menggilir pembaruan skala/bias kontinu dengan penyempurnaan flip Hessian diskret pada blok Walsh–Hadamard (kini dipercepat oleh kernel flip Metal terfusi): pada `Qwen3.5-9B`, `8-bit → 4-bit PV-MACaQ` memangkas RAM `33%` dan mempercepat dekode `+52%` dengan paritas Ladder `4/5` yang persis.
- **LoRA / PHM / OFT, upcycling `PHOTON` & penyajian berpagar kualitas.** Jalankan `basalt models train`, `distill`, `cluster`, dan MCP `train_experts` berbasis irisan waktu dengan rollback bit-demi-bit otomatis jika KL held-out atau perpleksitas mengalami regresi.

Detail: [perintah pelatihan](docs/commands.md) · [pelatihan mandiri & gerbang kualitas](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) & Tata Kelola

- **Sistem multi-model deklaratif.** Gabungkan model lokal dan cloud, deduplikasi RAM, mode `resident` / `on-demand` / `sequential`, cache semantik `LANTERN`, gerbang persetujuan `HITL` (`/v1/mcp/approvals`), dan `SymbolicKnowledgeGraph` dalam satu berkas YAML.
- **117 profil bawaan (Mac `16–256 GB`).** Hitung ukuran sebelum mengunduh (`basalt compose plan`), luncurkan dalam satu perintah (`basalt compose up 24gb-voice-zonos`), muat ulang diferensial secara langsung, dan uji tolok ukur secara deklaratif (`compose bench`).

Detail: [referensi compose](docs/compose.md) · [pipeline](docs/pipelines.md) · [keputusan cloud](docs/cloud-decisions.md)

## Riset: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **Introspeksi langsung & Monograf 3 (`28 / 28`).** Inspeksi model yang sedang berjalan melalui `basalt xray` (`glassbox`), `POST /v1/xray/*`, dan MCP (`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, status epistemik Belnap `SIXTEEN_3`, spektrum Marchenko–Pastur, OpenMetrics).
- **Bedah reversibel (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, dan `introspect` — setiap perubahan adalah overlay dalam memori yang dapat dibatalkan dengan TTL dan jurnal audit; bobot di disk tidak pernah disentuh.
- **Tolok ukur yang dapat dieksekusi.** Tangga pengodean 5 tingkat resmi (termasuk misi bulan Bumi-ke-Bulan), ARC-AGI pass@2, dan `TS Solver v3` (penguasaan 7-bucket **95.0%**).

Detail: [Model X-Ray (Glass-Box) & alat riset](docs/research-tools.md) · [fondasi riset (95+ makalah)](docs/research-foundations.md) · [tolok ukur](docs/benchmarks.md)

## Basalt untuk Mac

Aplikasi native macOS 27 Liquid Glass SwiftUI (EN/RU) di atas mesin terawasi: jendela hangat 257 ms, 0 idle wakeup, `ConvertModelSheet`, peramban Hugging Face Xet, Profil Compose (`⌥⌘C`), suara lokal, tanya cepat `⌥Space`, dan tautan 1-klik `basalt://run?model=...`.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — Profil Compose aktif pada mesin" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — obrolan dengan inspektor terbuka" width="49%"></picture></p>

Detail: [Basalt untuk Mac](docs/mac-app.md)

---

## Mulai cepat

Persyaratan: macOS 27+, Apple Silicon M1–M4, ruang disk 2–38 GB bergantung pada model (build dari sumber memerlukan Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain`; lihat [docs/install.md](docs/install.md)).

**Biner Apple Silicon prabangun (tidak perlu Xcode):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew & Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # memilih model yang sesuai dengan Mac Anda
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# di terminal lain: Claude Code yang didukung GPU lokal Anda
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**Streaming MoE, Compose & Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 117 profil di Mac 16–256 GB
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## Verifikasi komunitas untuk model `> 81B`

Meja uji pengelola adalah Mac Apple Silicon 24 GB, sehingga arsitektur yang melebihi **81B parameter total** (`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B) hadir dengan paritas unit/tiny-fixture (`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`) dan bergantung pada **pengujian bobot nyata komunitas** pada Mac 64–512 GB (atau rig `--expert-streaming` NVMe besar). Buka [isu Verifikasi Model Komunitas](.github/ISSUE_TEMPLATE/community-model-verification.yml) atau lampirkan daftar periksa di bawah ini (panduan lengkap di [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models)):

<details><summary>Daftar Periksa Verifikasi Komunitas &amp; Templat Metrik (&gt; Model 81B)</summary>

```markdown
- **Model & Kuant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Perangkat Keras & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gerbang:** [ ] Bobot nyata dimuat (nol stub) · [ ] `basalt explain` UMA ≤ 0.85 working set · [ ] Nol galat OOM/Metal · [ ] `nonfinite_markers = 0` · [ ] Multi-giliran koheren + penggunaan ulang prefix-cache
- **Metrik:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## Dokumentasi

> Dokumentasi terlokalisasi di bawah `docs/i18n/`: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| Topik | Dokumen |
|---|---|
| Instalasi, persyaratan, build dari sumber, `./basalt-claude` | [docs/install.md](docs/install.md) |
| Perintah CLI, flag `serve`, `basalt xray` (`glassbox`), cache prompt, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, Converter, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDK, MCP untuk Claude Desktop & Cursor | [docs/integrations.md](docs/integrations.md) |
| Model terverifikasi, stack `goodmai` Hub & pengunduhan | [docs/models.md](docs/models.md) |
| Tolok ukur, tangga pengodean, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Referensi Compose, pipeline & keputusan cloud | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt untuk Mac & tautan dalam `basalt://` | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), telemetri, eksperimen, pelatihan mandiri, distilasi | [docs/research-tools.md](docs/research-tools.md) |
| Fondasi riset (95+ makalah) & arsitektur | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| Panduan cloud (OpenRouter, biaya, perbandingan model) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| Bekerja dengan agen AI, peta jalan, privasi | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| Berkontribusi & catatan perubahan | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## Lisensi

[MIT](LICENSE) © 2026 goodmai

Bobot model **tidak** tercakup oleh lisensi ini — setiap model di HuggingFace memiliki ketentuannya masing-masing.
