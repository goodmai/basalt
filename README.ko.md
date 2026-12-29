<p align="center"><img src="images/logo.svg" alt="basalt 로고" width="128"></p>

# basalt — 이제 당신의 Mac이 AI 연구실입니다.

> Apple Silicon에서 오픈 LLM, VLM, 이미지/비디오/음악 DiT, 세그멘테이션, 신경망 TTS, ASR 및 OCR 모델을 서빙, 학습, 양자화, 조합(compose), 해부하세요. 단일 Swift 6.4 바이너리가 **OpenAI API, Anthropic API 및 MCP**를 지원하며, 그 위에 네이티브 macOS 27 Liquid Glass 앱이 탑재되어 있습니다. 런타임에 Python이 필요 없습니다. 사용자가 요청하지 않는 한 클라우드도 사용하지 않습니다.

[English](README.md) · [Русский](README.ru.md) · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · **한국어** · [Português](README.pt.md) · [Bahasa Indonesia](README.id.md) · [العربية](README.ar.md) · [Kiswahili](README.sw.md) · **[웹사이트 — bas-alt.vercel.app](https://bas-alt.vercel.app)**

> **[jesdga95/basalt](https://github.com/jesdga95/basalt)와 무관합니다.** Apple Silicon용 Swift 및 MLX 기반 프로젝트인 goodmai/basalt는 2026년 4월부터 개발되어 왔으며, 2026년 10월에 동일한 이름을 사용한 NVIDIA GPU용 C++/CUDA 추론 엔진과는 관련이 없습니다. 추후 릴리스에서 새로운 이름으로 이전할 예정입니다.

📖 **모노그래프 1:** Aleksei Boklag 저 [신경망 아키텍처의 진화, 1958–2027](docs/monograph/evo.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#816](https://github.com/goodmai/basalt/issues/816)

📖 **모노그래프 2:** Aleksei Boklag 저 [신경망 미세 조정 방법의 연대기적 진화, 2018–2027](docs/monograph/finetune.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1075](https://github.com/goodmai/basalt/issues/1075)

📖 **모노그래프 3:** Aleksei Boklag 저 [특성 상호작용과 가법 모델을 통한 해석 가능성, 2006–2027](docs/monograph/additive.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1175](https://github.com/goodmai/basalt/issues/1175)

📖 **모노그래프 4:** Aleksei Boklag 저 [모듈형 MoE 아키텍처, 전문가 병합, 접합(grafting) 및 수명 주기 제어(2024–2027)](docs/monograph/moe-experts.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 에픽 [#1328](https://github.com/goodmai/basalt/issues/1328)

📖 **모노그래프 5:** Aleksei Boklag 저 [가중치 공간 수술, 어블리터레이션(abliteration), 언러닝 및 4비트 지식 복원(2024–2027)](docs/monograph/weight-surgery.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1340](https://github.com/goodmai/basalt/issues/1340)

📖 **모노그래프 6:** Aleksei Boklag 저 [2026년 12월 프런티어 다이제스트 — 서브큐빅 프리필, 희소 어텐션, 봉인 KV 및 안전 MoE 라우팅](docs/monograph/frontier-dec2026.ko.md), 12개 언어 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1329](https://github.com/goodmai/basalt/issues/1329)

📖 **모노그래프 7:** Aleksei Boklag 저 [가중치 공간 및 MoE 아키텍처의 3D 시각화와 투영 (2000–2027)](docs/monograph/weight-viz-3d.en.md), EN·RU 지원([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1429](https://github.com/goodmai/basalt/issues/1429)

📖 **모노그래프 8:** Aleksei Boklag 저 [글로벌 AI 프런티어 리뷰 — 11개 언어 19개 클러스터 (2026년 12월–2027)](docs/monograph/frontier-dec2026-2027.ru.md), RU 원문([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1714](https://github.com/goodmai/basalt/issues/1714)

📖 **모노그래프 9:** Aleksei Boklag 저 [3D/4D 월드, 게임 엔진 및 시공간 생성 AI (2025–2027)](docs/monograph/worlds-3d-4d.ru.md), RU 원문([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1813](https://github.com/goodmai/basalt/issues/1813) · 분류체계 [#1312](https://github.com/goodmai/basalt/issues/1312)

📖 **모노그래프 10:** Aleksei Boklag 저 [재귀적 자기개선, 활성화 스티어링, 어블리터레이션 및 추론 에이전트 양자화 (2026–2027)](docs/monograph/rsi-steering-abliteration-quant.ru.md), RU 원문([전체 보기](docs/monograph/README.md)) · 체크리스트 [#1829](https://github.com/goodmai/basalt/issues/1829) · 분류체계 [#1312](https://github.com/goodmai/basalt/issues/1312)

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

<p align="center"><img src="images/models-hive.svg" alt="basalt가 실행하는 오픈 모델: Qwen, Gemma, Ornith, gpt-oss, DeepSeek, Llama" width="240"></p>
<p align="center"><sub>Apple Silicon에서 오픈 웨이트(open-weight) 모델을 실행합니다. 로짓 검증을 통과한 모델 계열은 아래와 같으며, 검증된 팩은 <a href="https://huggingface.co/goodmai">huggingface.co/goodmai</a>에 있습니다(<a href="docs/models.md#verified-models">docs/models.md</a> 참조). Anthropic의 모델은 클로즈드 웨이트이므로 하이브에 포함되지 않지만, Anthropic <i>API</i>를 지원하므로 Claude Code가 로컬 모델과 직접 통신할 수 있습니다.</sub></p>

**하나의 저장소에 담긴 다섯 가지 기능:** OpenAI/Anthropic/MCP를 지원하는 로컬 추론 서버, 범용 any-to-any 양자화 및 LoRA/PV-MACaQ 학습, 선언형 멀티 모델 `basalt compose`, 실시간 **Model X-Ray (Glass-Box)** (`xray` / `glassbox`) 현미경, 그리고 네이티브 macOS 27 Liquid Glass 앱.

### v0.22.0의 새로운 기능 ([변경 로그](CHANGELOG.md))

- **Qwen4-35B-A3B · PV-MACaQ 3-bit · 9 GB expert cache** — DFlash2는 세 작업에서 평균 79.18토큰/초를 기록했습니다. 같은 코드 편집 작업에서 DFlash2를 켜면 31.68에서 74.94토큰/초로 빨라졌습니다.

### v0.21.0의 새로운 기능 ([변경 로그](CHANGELOG.md))

- **LookAtMyQuant (Wave 1–4) 및 M4 Pro 단독 비교 패리티 ([#1381](https://github.com/goodmai/basalt/issues/1381), [#1422](https://github.com/goodmai/basalt/pull/1422), [#1424](https://github.com/goodmai/basalt/pull/1424), [#1426](https://github.com/goodmai/basalt/pull/1426), [#1427](https://github.com/goodmai/basalt/pull/1427), [#1439](https://github.com/goodmai/basalt/pull/1439)).** KL 배낭 컴파일러, Softmax-Fisher 버킷 임베딩, 추론 트레이스 캘리브레이션, Sylvester×Paley RHT 및 SRAM 트렐리스 Metal 커널, `k2v1`/`k2v1_disk` NVMe KV 스필, Float64 LDLQ, GDN 트리 검증, 네이티브 `OpGraph`/`Turbo4` 로더(`Turbo4-3.6GB` plain **`83.30 tok/s`**, 도너 대비 **`96.6%`**; `gemma-4-e2b-it-4bit` **`124.09 tok/s`**로 `donor-omlx` `121.44 tok/s` 추월).
- **3D Weight Observatory, Step-JEPA 및 PHOTON 디코드 가설 ([#1425](https://github.com/goodmai/basalt/pull/1440), [#1428](https://github.com/goodmai/basalt/pull/1428), [#1429](https://github.com/goodmai/basalt/pull/1441), [#1430](https://github.com/goodmai/basalt/pull/1430)).** `BasaltMac` 대화형 3D 가중치·MoE 라우팅 관측소(Monograph 7 6대 기법) + 4개 `xray_*` MCP 도구(총 90 / 실험 55), 단일 백본 Step-JEPA, `H1`/`H2` PHOTON 가속(PHOTON-16x MACaQ 4-bit `141.75 tok/s` SLO).
- **Magnitude 강화, `main` 감사 및 GigaChat4 DFlash2 + SIEVE/PSR ([#1377](https://github.com/goodmai/basalt/pull/1379)–[#1380](https://github.com/goodmai/basalt/pull/1380), [#1443](https://github.com/goodmai/basalt/pull/1443), [#1447](https://github.com/goodmai/basalt/pull/1447)).** GigaChat4-37B-A4B DFlash2 `70.2%` 수락률(`26.33 tok/s` SLO, SSD 읽기 `-59.3%`), SIEVE/LFU/LRU/S3-FIFO + Route Prior + PSR(`Qwen3-Coder-Next` `14.74 tok/s` SLO), 유한 tool-call DFA, 심볼릭 링크 격리(`DJ-16`), 논블로킹 Mutex 파이프 I/O(`DJ-9`), ReDoS 가드(`DJ-21`).

### v0.20.0의 새로운 기능 ([변경 로그](CHANGELOG.md))

- **Gemma-4 PHOTON-16x 네이티브 런타임, 벡터화 `2.8K tok/s` Prefill & MACaQ 4/3비트 팩 ([#1348](https://github.com/goodmai/basalt/issues/1348), [#1368](https://github.com/goodmai/basalt/pull/1368)).** 이종 Gemma-4 `PHOTONForCausalLM`(`k_eq_v`, `v_norm`, `ProportionalRoPE`, `bos_latent`, `fourNormBlock`), 벡터화 인코더 prefill(`2,704–2,807 tok/s`), 3D `Conv1d` 양자화 보호, 버퍼드 `MACaQRefiner` 헤시안, M4 Pro 실측 **4-bit**(`8.40 GB`, `131.4 tok/s`, `35K`에서 `10.06 GB`) & **3-bit**(`6.91 GB`, `139.4 tok/s`, `35K`에서 `8.49 GB`) 팩을 제공합니다.
- **7개 인프로세스 Swift SIMD + MLX GPU 체스 평가기, GM v2 `512×8` 체커 NNUE & PlayStrategy ([#1322](https://github.com/goodmai/basalt/issues/1322), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1353](https://github.com/goodmai/basalt/pull/1353), [#1357](https://github.com/goodmai/basalt/issues/1357), [#1358](https://github.com/goodmai/basalt/issues/1358), [#1363](https://github.com/goodmai/basalt/pull/1363), [#1364](https://github.com/goodmai/basalt/pull/1364), [#1366](https://github.com/goodmai/basalt/pull/1366)).** Stockfish, Lc0, Maia, Maia-2, Berserk, Koivisto, Clover, Searchless 내장 평가기, TS-21 INT16 HalfKAv2 + LazySMP, 증분 bitboard-XOR `512×8` 체커 NNUE 및 실시간 PlayStrategy.org 브리지를 통합했습니다.
- **Wave G–I 프런티어: Turbo/Looped PHOTON, Qwen4 Engram, NVFP4, KernelIR, Quant Pareto & HF CAS Blob ([#782](https://github.com/goodmai/basalt/issues/782), [#920](https://github.com/goodmai/basalt/issues/920), [#1075](https://github.com/goodmai/basalt/issues/1075), [#1214](https://github.com/goodmai/basalt/issues/1214), [#1308](https://github.com/goodmai/basalt/issues/1308), [#1310](https://github.com/goodmai/basalt/issues/1310), [#1351](https://github.com/goodmai/basalt/issues/1351)–[#1362](https://github.com/goodmai/basalt/pull/1362)).** Turbo/Looped PHOTON, Qwen4 Engram PLE, `ClusteredOutputHead` CLI, `NVFP4`, 외부 Metal 커널 컨슈머 + `KernelIR`, UMA 파레토 매트릭스, HY-MT3 chrF++, MathFrontier, HF AWQ/GPTQ/FP8/AutoRound 라우팅 및 CAS Blob 해석을 지원합니다.

### v0.19.0의 새로운 기능 ([변경 로그](CHANGELOG.md))

- **제로 카피 `pread` MoE 오프로드, 핫 Metal 커널, `Affine4/8` TensorOps KV 및 `DFlash2`/`LoopCD` ([#1333](https://github.com/goodmai/basalt/issues/1333), [#1334](https://github.com/goodmai/basalt/issues/1334), [#1342](https://github.com/goodmai/basalt/pull/1342)).** S3-FIFO/LFU/LRU 축출 및 축출 방지 보호막(anti-eviction shield)을 갖춘 2계층 GPU+RAM `pread64` MoE 슬랩 오프로드, 엄격한 `index.json` + 64비트 오프셋, `native_kernel_status` 자체 감사, `FusedGPUSampler`, `verify_gemm`, `oq_a8` INT8 프리필, `metalfe` NAX 패리티 카나리, Cold-L2 순환 버퍼 마이크로벤치마크, `Affine4/8` TensorOps KV, `BoundarySnapshotStore`, `VisionFeatureCache`, `RotatingKVCache` 다중 토큰 SWA 수정, `DFlash2` (`Qwen4-35B-A3B`) 공유 IO 및 `LoopCD`.
- **프로덕션 서빙 강화, 멀티 레지스트리 허브, 오프라인 웹 어드민 및 `BasaltMac` SwiftUI Pro ([#1335](https://github.com/goodmai/basalt/issues/1335), [#1336](https://github.com/goodmai/basalt/issues/1336), [#1337](https://github.com/goodmai/basalt/issues/1337), [#1339](https://github.com/goodmai/basalt/issues/1339)).** `basalt launch` (원클릭 Claude Code/Codex/OpenCode/Copilot 연동 + 실시간 TCP/HTTP 준비 상태 확인), TLS/mTLS, `ForwardFairnessScheduler`, 제로 좀비 SSE 취소, `IOGPUMemoryGuard`, 기본 거부 인증 + SSRF/DFA/매개변수 DoS 상한, `ModelScopeHubClient` + 커스텀 미러 + 재개 가능한 SHA-256 큐 + 제로 카피 Ollama/LM Studio 검색, 100% 오프라인 `/admin` + `/admin/chat` 대시보드(Gridstack, `iogpu.wired_limit_mb`, 365일 사용량 히트맵, 벤치마크 러너), 그리고 `BasaltMac` SwiftUI Pro(`AskAI`/`TalkAI`, 지터 방지 메뉴바, `SettingsSearch`, `OKLCHThemeStudio`, `WelcomeWizard`, `556/556` EN/RU 현지화).
- **범용 제어 토큰, LTX-2.5 시각적 패리티, CSA+HCA/PhaseKV, 실가중치 음성/옴니 및 Linear-SSM, SwiGLU 임플란트 및 모듈형 전문가 수명 주기 ([#1311](https://github.com/goodmai/basalt/issues/1311), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1294](https://github.com/goodmai/basalt/issues/1294), [#1298](https://github.com/goodmai/basalt/issues/1298), [#1296](https://github.com/goodmai/basalt/issues/1296), [#1293](https://github.com/goodmai/basalt/issues/1293), [#1302](https://github.com/goodmai/basalt/issues/1302), [#1328](https://github.com/goodmai/basalt/issues/1328), [#1341](https://github.com/goodmai/basalt/pull/1341)).** 데이제로(Day-0) 토크나이저 자동 탐색, LTX-2.5 7개 버그 시각/3D-VAE 패리티 수정, ICLR 2027 BF16 FlashAttn 역전파 및 채널별 FP8/MXFP8 `#546`, F5-TTS/CosyVoice3/Moshi/Omni, RetNet/xLSTM/TTT/Titans/LaCT/Mamba-3/GDN-2 실가중치 패리티, SwiGLU 조건부 뉴런 이식, **11개 언어로 된 6편의 연구 모노그래프(포르투갈어 및 한국어 포함)**, 그리고 **12개 로케일 README**.
- **TS Solver v3 멀티 게임 확장 (`1919` 레이팅 Lichess 블리츠, 10보드 체스/체커/나르드 및 `TS-23` 리플레이 자동 학습, [#1318](https://github.com/goodmai/basalt/issues/1318), [#1319](https://github.com/goodmai/basalt/issues/1319), [#1323](https://github.com/goodmai/basalt/issues/1323), [#1330](https://github.com/goodmai/basalt/issues/1330)).** `TS-20` `rsLoRA` DoRA 제로 오버헤드 병합(1754 Elo까지 `100%` 승리, 10보드 동시 플레이), 쇼트 및 롱 나르드(`BackgammonNardeEnv` + 21-주사위 Expectiminimax + 10보드), 그리고 자율 Lichess 리플레이 DAgger 재라벨링 + 3계층 `SPRTShadowGate`.

| 모델 | 아키텍처 | 골든 |
|---|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | 슬라이딩 윈도우 + 전체 어텐션, MoE | [golden](Tests/BasaltTests/Fixtures/golden/mlx-community--gemma-4-26B-A4B-it-qat-4bit.json) |
| [`lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly`](https://huggingface.co/lukaskremla/Qwen3.8-27B-3bit-MLX-TextOnly) | 하이브리드 선형/전체 어텐션, 밀집(dense) | [golden](Tests/BasaltTests/Fixtures/golden/lukaskremla--Qwen3.8-27B-3bit-MLX-TextOnly.json) |
| [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) | 하이브리드 합성곱 + 어텐션, MoE | [golden](Tests/BasaltTests/Fixtures/golden/LiquidAI--LFM2.5-24B-A2B-MLX-4bit.json) |
| [`KRAFTON/Raon-1-nano-mlx`](https://huggingface.co/KRAFTON/Raon-1-nano-mlx) | 하이브리드 RDA + NoPE Gated MLA + Helmert mHC + PLE v2, 밀집(dense) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-nano-mlx.json) |
| [`KRAFTON/Raon-1-mini-mlx`](https://huggingface.co/KRAFTON/Raon-1-mini-mlx) | 하이브리드 RDA + NoPE Gated MLA + Helmert mHC + SiTU, MoE (전문가 128개, top-6) | [golden](Tests/BasaltTests/Fixtures/golden/KRAFTON--Raon-1-mini-mlx.json) |

### 원클릭 실행 (`Run with Basalt` · [`huggingface.co/goodmai`](https://huggingface.co/collections/goodmai/basalt-inference-and-quantization-stack-6af94bed95c64cce97e188fc)의 검증된 65개 이상 팩)

모든 모델 카드에는 **Run with Basalt** 버튼([`goodmai-run-with-basalt.static.hf.space`](https://goodmai-run-with-basalt.static.hf.space/?lang=en))이 있어 `basalt://run?model=...`을 통해 `Basalt.app`을 열거나 정확한 CLI 명령을 출력합니다:

| 모델 / 스택 | 역할 및 24 GB Mac 기준 메모리 점유 | 실행 |
|---|---|---|
| [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX) | **v0.18** · 35B MoE (`A3B`) 3비트 PV-MACaQ (`16.1 GB`, `34.3–37.7` tok/s; 스트리밍 시 `13.2 GB`), PromptCache + X-Ray | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-PV-MACaQ-4bit) | **v0.18** · 26B MoE (`A4B`) 4비트 PV-MACaQ (`~15 GB`, 비전 + 채팅) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/cellgemma-e4b-PV-MACaQ-4bit`](https://huggingface.co/goodmai/cellgemma-e4b-PV-MACaQ-4bit) | **v0.18** · 단일 세포 생물학 `CellGemma-E4B` 4비트 PV-MACaQ (유전자 어휘 가드 포함) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fcellgemma-e4b-PV-MACaQ-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-12B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-12B-it-qat-4bit) | 채팅, 비전, 오디오용 12B QAT 주력 모델 (`~7.6 GB`, Ladder `4/5` + Lunar `6/6`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-12B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) | 24 GB Mac용 31B 밀집 3.2 bpw PV-MACaQ (`15.1 GB`, `14.1` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-31B-it-PV-MACaQ-3.2bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-3bit-Affine-MLX) | 27B 밀집 3비트 PV-MACaQ, Ladder `5/5` (`11.5–12.4 GB`, `15.6–16.7` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-3bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX`](https://huggingface.co/goodmai/Ornith-1.5-35B-A3B-MACaQ-3bit-MLX) | 35B MoE (`A3B`) 3비트 MACaQ (`14.6 GB`, switch WHT 적용 시 `64–75` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOrnith-1.5-35B-A3B-MACaQ-3bit-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.6-35B-A3B-8bit`](https://huggingface.co/goodmai/Qwen3.6-35B-A3B-8bit) | SSD에서 스트리밍되는 `37.7 GB` 35B MoE (`8.77` tok/s, `0` 스왑) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.6-35B-A3B-8bit&role=moe-stream&lang=en) |
| [`goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed`](https://huggingface.co/goodmai/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed) | 27B Hadamard 삼진 모델 (`7.4 GB`, `--mtp` 적용 시 `27.1` tok/s) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FTernary-Bonsai-2-27B-MTPLX-Optimized-Speed&role=mtp&lang=en) |
| [`24gb-voice-zonos`](docs/compose.md#bundled-hardware-tiered-profiles-526) | 권장 24 GB Compose 스택 (Chat + ZONOS3 TTS) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?profile=24gb-voice-zonos&lang=en) |

<details><summary>검증된 추가 모델 (LFM3, QTIP, GSQ-RCO, ZONOS3, DeepSeek-OCR-2, OpenJev)</summary>

| 모델 / 스택 | 역할 및 24 GB Mac 기준 메모리 점유 | 실행 |
|---|---|---|
| [`goodmai/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/goodmai/gemma-4-26B-A4B-it-qat-4bit) | 26B MoE (`A4B`), 골든 검증 완료 (`14.9 GB`, `56–63` tok/s, Ladder `4/5`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2Fgemma-4-26B-A4B-it-qat-4bit&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-PV-MACaQ-4bit-Affine-MLX) | 27B 밀집 4비트 PV-MACaQ (`15.3 GB`, `11.6` tok/s, BF16 대비 KL `0.0145`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-PV-MACaQ-4bit-Affine-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX`](https://huggingface.co/goodmai/Qwen3.8-27B-QTIP-2.5bpw-MLX) | 27B QTIP 2.5 bpw 트렐리스 (`10.0 GB`, 16k PPL `4.621`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-QTIP-2.5bpw-MLX&role=chat&lang=en) |
| [`goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native`](https://huggingface.co/goodmai/Qwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native) | 27B GSQ-RCO 네이티브 i-quant (`11.8 GB`, PPL `4.17`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FQwen3.8-27B-GSQ-RCO-IQ3_S-Basalt-Native&role=chat&lang=en) |
| [`goodmai/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/goodmai/LFM2.5-24B-A2B-MLX-4bit) | 24B 하이브리드 합성곱 + 어텐션 MoE, 골든 검증 완료 (`~12.6 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-1.7B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) | 1.7B 하이브리드 합성곱/어텐션 (`156–170` tok/s, GPU 피크 `1.16 GB`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-1.7B-MLX-4bit&role=chat&lang=en) |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 2B 비전-언어 (`138–157` tok/s, GPU 피크 `1.72 GB`, OCR 검증 완료) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=LiquidAI%2FLFM3-VL-2B-MLX-4bit&role=chat&lang=en) |
| [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) | 43개 언어 지원 44.1 kHz 신경망 TTS (`2.24 GB`, RTF `0.23–0.26`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=Zyphra%2FZONOS3-Mini-hf&role=tts&lang=en) |
| [`goodmai/DeepSeek-OCR-2-8bit`](https://huggingface.co/goodmai/DeepSeek-OCR-2-8bit) | 공식 768 타일링을 적용한 비전 인코더 OCR (`/v1/pipeline`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FDeepSeek-OCR-2-8bit&role=ocr&lang=en) |
| [`goodmai/OpenJev-Flash-9B-MLX-4bit`](https://huggingface.co/goodmai/OpenJev-Flash-9B-MLX-4bit) | 9B 로컬 System One 결정 모델 (정확도 `98.9%`, LLM 토큰 `−77%`) | [![Run with Basalt](https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-0A84FF.svg)](https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FOpenJev-Flash-9B-MLX-4bit&role=decide&lang=en) |

</details>

---

## 추론, 멀티모달 및 스트리밍

- **사용 중인 도구를 위한 즉시 호환 API.** Claude Code(`ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude`), OpenAI SDK, Continue, Cline, aider, Claude Desktop 및 Cursor(`--mcp-enable`/`--mcp-disable`을 통한 MCP)를 Mac에 바로 연결하세요.
- **24 GB Apple Silicon에서의 빠른 속도.** M4 Pro 24 GB 기준: `Flint-40B-A2.5B`는 `67.0` tok/s(`17.6 GB`), `Ornith-1.5-35B-A3B-MACaQ-3bit`는 `64–75` tok/s(`14.6 GB`), `Qwen4-35B-A3B-PV-MACaQ-3bit`는 `34.3–37.7` tok/s(`16.1 GB`), `Qwen3.8-27B-PV-MACaQ-3bit`는 `15.6–16.7` tok/s(`11.5–12.4 GB`, Ladder `5/5`), `Ternary Bonsai 2 27B`는 `--mtp` 적용 시 `27.1` tok/s(`7.4 GB`)를 기록합니다.
- **RAM보다 큰 모델, 스왑 제로.** `--expert-streaming`은 병합된 AIO를 통해 NVMe에서 MoE 전문가를 스트리밍합니다(`Qwen3.6-35B-A3B-8bit` 37.7 GB를 `8.77` tok/s, `0` 스왑으로 실행; `Qwen4-35B-A3B`를 `13.2 GB`에서 `26.5` tok/s로 실행). 여기에 접두사 트리 `PromptCache`, 2–8비트 KV 양자화(`kvarn`, `qjl`, `turbo4`, `polar4`) 및 프롬프트 조회(prompt-lookup) 투기적 디코딩(코드 편집 시 `1.8–3.6×`)이 결합됩니다.
- **실가중치로 검증된 멀티모달 스택.** 실제 가중치로 검증된 이미지/비디오/오디오/비전 백엔드: `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `Cactus-Compute/mirage`, `UniversalBrain`, `Theta-3B`, `ZONOS3-Mini`, `Kokoro-82M`, `F5-TTS v1`, `Cohere ASR v2` / `Whisper` / `Parakeet` / Apple `SpeechAnalyzer`, 및 `DeepSeek-OCR-2`.

세부 정보: [REST API](docs/rest-api.md) · [연동 가이드](docs/integrations.md) · [명령어 및 플래그](docs/commands.md) · [모델 목록](docs/models.md) · [벤치마크](docs/benchmarks.md)

## 학습 및 양자화

- **범용 any-to-any 변환기 (`basalt models convert`).** `affine`, `mixed`, `mxfp4`, `nvfp4`, `nf4`, `MACaQ`(밀집, MoE 및 3D MoE GGUF), `FlatQuant`, `LIRQuant`, `SINQ`/`A-SINQ`/`EAQuant`, `QTIP`(`2.0–3.0` bpw) 및 `GSQ-RCO` 간 변환을 지원하며, CLI, REST `/v1/models/convert*`, macOS `ConvertModelSheet`에 동일하게 연결되어 있습니다([#546](https://github.com/goodmai/basalt/issues/546)).
- **PV-Tuning 및 PV-MACaQ.** 연속 스케일/바이어스 업데이트와 Walsh–Hadamard 블록에 걸친 이산 헤시안(Hessian) 플립 정제(현재 융합 Metal 플립 커널로 가속)를 번갈아 수행합니다. `Qwen3.5-9B`에서 `8-bit → 4-bit PV-MACaQ`는 정확한 `4/5` Ladder 패리티를 유지하면서 RAM을 `33%` 절감하고 디코드 속도를 `+52%` 향상시킵니다.
- **LoRA / PHM / OFT, `PHOTON` 업사이클링 및 품질 게이트 서빙.** `basalt models train`, `distill`, `cluster` 및 시간 분할 MCP `train_experts`를 실행하며, 홀드아웃(held-out) KL 또는 퍼플렉시티(perplexity)가 퇴보하면 자동 비트 단위 롤백(bit-for-bit rollback)을 수행합니다.

세부 정보: [학습 명령어](docs/commands.md) · [자가 학습 및 품질 게이트](docs/research-tools.md#self-training-train_experts)

## Compose (`basalt.yaml`) 및 거버넌스

- **선언형 멀티 모델 시스템.** 하나의 YAML 파일에서 로컬 및 클라우드 모델, RAM 중복 제거, `resident` / `on-demand` / `sequential` 모드, `LANTERN` 시맨틱 캐시, `HITL` 승인 게이트(`/v1/mcp/approvals`) 및 `SymbolicKnowledgeGraph`를 조합합니다.
- **117개의 내장 프로필 (`16–256 GB` Mac 지원).** 다운로드 전 용량 산정(`basalt compose plan`), 한 줄 명령 실행(`basalt compose up 24gb-voice-zonos`), 핫 리로드 변경 사항 반영(diff), 선언형 벤치마크(`compose bench`)를 제공합니다.

세부 정보: [compose 레퍼런스](docs/compose.md) · [파이프라인](docs/pipelines.md) · [클라우드 의사결정](docs/cloud-decisions.md)

## 연구: Model X-Ray (Glass-Box) (`xray` / `glassbox`)

- **실시간 내부 관찰 및 모노그래프 3 (`28 / 28`).** `basalt xray`(`glassbox`), `POST /v1/xray/*` 및 MCP(`model_describe`, `model_tensors`, `model_tensor`, `kv_inspect`, `trace_run`, `trace_tokens`, `SARM`, `SHAP-RM`, `Poly/Odd/ProxySHAP`, `TN-SHAP`, `TextGenSHAP`, `FIxLIP`, `CausalPC`, `BasaltAdditiveMLX`, Belnap `SIXTEEN_3` 인식론적 상태, Marchenko–Pastur 스펙트럼, OpenMetrics)를 통해 실행 중인 모델을 검사합니다.
- **가역적 수술 (`--research-tools`).** `intervene`, `weights_delta`, `tensor_pack`/`tensor_unpack`, `activation_contrast`, `steer_search`/`steer_commit`, `experiment_compare`, `introspect` — 모든 변경 사항은 TTL과 감사 저널이 있는 실행 취소 가능한 인메모리 오버레이이며, 디스크의 가중치는 절대 수정되지 않습니다.
- **실행 가능한 벤치마크.** 공식 5단계 코딩 래더(지구-달 우주 임무 포함), ARC-AGI pass@2 및 `TS Solver v3` (7-버킷 마스터리 **95.0%**).

세부 정보: [Model X-Ray (Glass-Box) 및 연구 도구](docs/research-tools.md) · [연구 기반(95편 이상 논문)](docs/research-foundations.md) · [벤치마크](docs/benchmarks.md)

## Basalt for Mac

감독형 엔진(supervised engine) 위에 구축된 네이티브 macOS 27 Liquid Glass SwiftUI 앱(EN/RU)입니다. 257 ms 웜 윈도우, 유휴 웨이크업 0회, `ConvertModelSheet`, Hugging Face Xet 브라우저, Compose Profiles (`⌥⌘C`), 로컬 음성, `⌥Space` 빠른 질문 및 `basalt://run?model=...` 원클릭 링크를 제공합니다.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-compose-dark.png"><img src="docs/assets/screenshots/app-compose-light.png" alt="Basalt.app — 엔진에서 Compose 프로필이 활성화됨" width="49%"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshots/app-chat-dark.png"><img src="docs/assets/screenshots/app-chat-light.png" alt="Basalt.app — 인스펙터가 열린 채팅 화면" width="49%"></picture></p>

세부 정보: [Basalt for Mac](docs/mac-app.md)

---

## 빠른 시작

요구 사항: macOS 27+, Apple Silicon M1–M4, 모델에 따라 2–38 GB 디스크 여유 공간(소스 빌드는 Xcode 27 / Swift 6.4 + `xcodebuild -downloadComponent MetalToolchain` 필요; [docs/install.md](docs/install.md) 참조).

**사전 빌드된 Apple Silicon 바이너리 (Xcode 불필요):**

```bash
curl -fsSL https://github.com/goodmai/basalt/releases/latest/download/basalt-macos-arm64.tar.gz | tar -xz
./basalt-macos-arm64/basalt serve --model goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX --rest
```

**Homebrew 및 Claude Code:**

```bash
brew tap goodmai/basalt https://github.com/goodmai/basalt
brew trust goodmai/basalt
brew install goodmai/basalt/basalt

basalt onboard                              # 보유한 Mac 사양에 맞는 모델을 자동 선택
basalt serve --model goodmai/gemma-4-12B-it-qat-4bit --rest

# 다른 터미널에서: 로컬 GPU를 백엔드로 사용하는 Claude Code 실행
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=local claude
```

**MoE 스트리밍, Compose 및 Model X-Ray (Glass-Box):**

```bash
basalt serve --model goodmai/Qwen3.6-35B-A3B-8bit --expert-streaming --rest
basalt compose up 24gb-voice-zonos          # 16–256 GB Mac을 아우르는 117개 프로필
basalt xray inspect goodmai/gemma-4-12B-it-qat-4bit
```

## `> 81B` 모델에 대한 커뮤니티 검증

메인테이너 테스트 환경은 24 GB Apple Silicon Mac이므로, **총 매개변수 81B를 초과하는** 아키텍처(`Amazon-FMR/Ergo` 1.1T, `DeepSeek-V4`, `GigaChat3.5-Omni` 432B, `Edge0` 120B/145B)는 단위/소형 픽스처 패리티(`TinyModel`, `ArchitectureIntrospector`, `ModelCapabilities`)와 함께 제공되며, 64–512 GB Mac(또는 대용량 NVMe `--expert-streaming` 장비)에서의 **커뮤니티 실가중치 실행 결과**에 의존합니다. [커뮤니티 모델 검증 이슈](.github/ISSUE_TEMPLATE/community-model-verification.yml)를 열거나 아래 체크리스트를 첨부해 주세요(전체 가이드는 [CONTRIBUTING.md](CONTRIBUTING.md#community-verification-for--81b-models) 참조):

<details><summary>커뮤니티 검증 체크리스트 및 지표 템플릿 (&gt; 81B 모델)</summary>

```markdown
- **Model & Quant:** `<org/repo>` (`bf16 | mxfp4 | macaq-3bit`, rev `<sha>`)
- **Hardware & Build:** `<Mac Studio M3 Ultra / M4 Max>`, `<RAM> GB UMA`, `macOS <ver>`, `basalt v0.18.0+` (`<git_sha>`)
- **Gates:** [ ] 실가중치 로드 완료(스텁 없음) · [ ] `basalt explain` UMA ≤ 0.85 워킹 셋 · [ ] OOM/Metal 오류 0건 · [ ] `nonfinite_markers = 0` · [ ] 일관된 멀티턴 대화 + 접두사 캐시 재사용
- **Metrics:** Prefill (`tok/s`) | Decode (`tok/s`) | TTFT/ITL (`ms`) | Peak UMA (`GB`) | Swap (`MB`) | Streaming SSD Read (`GB`) / Cache Hit (`%`)
```

</details>

---

## 문서

> `docs/i18n/` 아래의 현지화 문서: [Русский](docs/i18n/ru/) · [中文](docs/i18n/zh/) · [Español](docs/i18n/es/) · [Français](docs/i18n/fr/) · [日本語](docs/i18n/ja/) · [Deutsch](docs/i18n/de/) · [한국어](docs/i18n/ko/) · [Bahasa Indonesia](docs/i18n/id/).

| 주제 | 문서 |
|---|---|
| 설치, 요구 사항, 소스 빌드, `./basalt-claude` | [docs/install.md](docs/install.md) |
| CLI 명령어, `serve` 플래그, `basalt xray` (`glassbox`), 프롬프트 캐시, PV-Tuning | [docs/commands.md](docs/commands.md) |
| REST API: OpenAI, Anthropic, 변환기, Model X-Ray (Glass-Box), SSE, OpenMetrics | [docs/rest-api.md](docs/rest-api.md) |
| Claude Code, OpenCode, OpenAI SDK, Claude Desktop 및 Cursor용 MCP | [docs/integrations.md](docs/integrations.md) |
| 검증된 모델, `goodmai` Hub 스택 및 다운로드 | [docs/models.md](docs/models.md) |
| 벤치마크, 코딩 래더, ARC-AGI, `TS Solver v3` | [docs/benchmarks.md](docs/benchmarks.md) |
| Compose 레퍼런스, 파이프라인 및 클라우드 의사결정 | [docs/compose.md](docs/compose.md) · [docs/pipelines.md](docs/pipelines.md) · [docs/cloud-decisions.md](docs/cloud-decisions.md) |
| Basalt for Mac 및 `basalt://` 딥 링크 | [docs/mac-app.md](docs/mac-app.md) |
| Model X-Ray (Glass-Box), 텔레메트리, 실험, 자가 학습, 증류(distillation) | [docs/research-tools.md](docs/research-tools.md) |
| 연구 기반(95편 이상 논문) 및 아키텍처 | [docs/research-foundations.md](docs/research-foundations.md) · [docs/architecture.md](docs/architecture.md) |
| 클라우드 가이드 (OpenRouter, 비용, 모델 비교) | [docs/cloud/OPENROUTER_SETUP.md](docs/cloud/OPENROUTER_SETUP.md) · [docs/cloud/COST_OPTIMIZATION.md](docs/cloud/COST_OPTIMIZATION.md) · [docs/cloud/MODEL_COMPARISON.md](docs/cloud/MODEL_COMPARISON.md) |
| AI 에이전트 활용, 로드맵, 개인정보 처리방침 | [docs/AI_SETUP.md](docs/AI_SETUP.md) · [docs/AGENT_OPERATIONS.md](docs/AGENT_OPERATIONS.md) · [docs/ROADMAP.md](docs/ROADMAP.md) · [docs/PRIVACY_POLICY.md](docs/PRIVACY_POLICY.md) |
| 기여 가이드 및 변경 로그 | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## 라이선스

[MIT](LICENSE) © 2026 goodmai

모델 가중치는 이 라이선스의 적용을 받지 **않으며**, HuggingFace의 각 모델마다 자체 약관이 적용됩니다.
