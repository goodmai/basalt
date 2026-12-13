# **신경망 아키텍처, 수학적 메커니즘 및 학습 알고리즘의 진화 (1958–2027): 연대기적 모노그래프, 벤치마크, 참조 구현 및 참고문헌**

**저자:** Aleksei Boklag · **라이선스:** 본문 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 코드 리스팅 MIT · [basalt](https://github.com/goodmai/basalt)에 2026년 11월 26일 출간 · AI의 도움을 받아 러시아어 원문에서 번역됨. [러시아어판](evo.ru.md)이 정본(authoritative)입니다. · 언어: [Русский](evo.ru.md) · **English** · [Français](evo.fr.md) · [Español](evo.es.md) · [中文](evo.zh.md) · [العربية](evo.ar.md) · [日本語](evo.ja.md) · [Bahasa Indonesia](evo.id.md) · [Kiswahili](evo.sw.md)

하드웨어 Mark I 퍼셉트론(1958)에서부터 2026–2027년 전환기의 1조 파라미터급 희소 하이브리드 모델, 전이중(full-duplex) 음성 시스템 및 순환 깊이 확산 트랜스포머(recurrent-depth diffusion transformers)에 이르기까지 70년간의 발전 동안, 신경망의 이론과 공학은 네 가지 근본적인 수학적 축을 따라 진화해 왔습니다: **가중치 라우팅 토폴로지**(밀집 행렬에서 잠재 부분공간 내 세분화된 Mixture-of-Experts로), **시간적 문맥 압축**(비선형 RNN과 이차 복잡도 어텐션 ![](images/image1.png)에서 쌍대 상태 공간 모델, 델타 규칙 및 하드웨어 정렬 희소 어텐션으로), **반복적 연산 깊이**(잔차 연결에서 Birkhoff 다양체 위로 투영된 하이퍼-커넥션 및 잠재 추론 루프로), 그리고 **연속 및 이산 확률적 수송**(변분 하한에서 정류된 Flow Matching 흐름, 3D 인과 오토인코더 및 오디오의 잔차 벡터 양자화로)1. 본 모노그래프는 **1958년부터 2027년까지** 70년 전체 기간에 걸쳐 정확히 한 장당 1년의 입도로 이 진화를 연속적으로 연도별로 재구성합니다. 본서는 읽기 가이드와 엄격한 텐서 표기법 용어집으로 시작하여, 검증된 벤치마크 요약 표(부록 A), 모든 핵심 메커니즘의 실행 가능한 PyTorch 참조 구현(부록 B), 그리고 **445편의 과학 논문, 기초 서적 및 오픈 저장소**로 이루어진 체계적 참고문헌으로 마무리됩니다6.  
경험적 지표를 해석할 때는 **2026년 11월 25일** 기준의 두 가지 방법론적 유의사항을 염두에 두어야 합니다. 첫째, 2025–2026년 주력 아키텍처(DeepSeek-V3.2 및 V4 Pro, Kimi K2.5 및 K3, Qwen3.8, Gemma 4, GLM-5, Nemotron 3 및 3.5, Wan 2.2, LTX-2.5, PersonaPlex)의 결과는 추론 시 할당된 추론 예산(reasoning\_effort, CoT 궤적의 길이), 양자화 형식(BF16, FP8, MXFP4, NVFP4) 및 평가 프로토콜에 크게 의존합니다. 따라서 본문과 부록 A의 표에서는 개발자의 기술 보고서 데이터와 독립적 측정치(Artificial Analysis, Epoch AI, InferenceX, Full-Duplex-Bench)를 구분하여 제시합니다10. 둘째, **2027** 장은 추측성 전망 없이, 2026년 11월까지 문서화되어 2027년 동계–춘계 학회(WACV 2027, AAAI/IAAI 2027, WSDM 2027, DATE 2027)의 프로시딩에 채택된 연구와 OpenReview 플랫폼에 공개된 동료 심사 ICLR 2027 제출 논문들에만 전적으로 의존합니다15.

## **서론: 신경망 진화의 구조학과 읽기 가이드**

딥러닝의 역사는 흔히 단절된 "겨울"과 갑작스러운 경험적 도약의 연속으로 서술되지만, 일차 문헌을 분석해 보면 아이디어의 연속적인 수학적 계보가 드러납니다7. Henry Kelley의 연속 수반 방정식(adjoint-equation) 방법(1960), Shun'ichi Amari의 5층 신경망을 위한 종단 간 확률적 경사 하강법(1967), Alexey Ivakhnenko의 8층 다항식 신경망(1965–1971), 그리고 Seppo Linnainmaa의 역방향 모드 자동 미분(1970, 1976\)은 역전파(backpropagation)가 1986년에 널리 보급되기 훨씬 이전에 이미 학습의 완전한 해석적 장치를 형성했습니다 7. 마찬가지로 직접적인 계통적 연결이 Widrow–Hoff 오차 수정 규칙(1960)과 Fast Weight Programmers(1991–1992, 2021\)를 델타 규칙에 기반한 현대 선형 트랜스포머(DeltaNet, Gated DeltaNet, Kimi Delta Attention, RWKV-7)와 이어주며, 이는 GPU 텐서 코어 상의 블록-병렬 행렬 연산으로 재구성되었습니다9.  
거시적으로 볼 때, 70년의 궤적은 세 가지 기술 시대를 거쳐 역사적으로 고립되어 있던 네 갈래의 흐름이 2026–2027년의 단일 멀티모달 스택으로 합류하는 과정으로 귀결됩니다 1:

| 설계 축 | 고전적 토대 (1958–2011) | 심층 신경망과 어텐션의 시대 (2012–2023) | 수렴된 핵심 (2024–2027) |
| :---- | :---- | :---- | :---- |
| **가중치 용량과 라우팅** | 퍼셉트론, MLP, 국소 전문가 혼합(MoE, 1991) | Sparsely-Gated MoE, Switch Top-1, Mixtral Top-2 | 손실 없는 균형화(보조 손실 페널티 없음)를 갖춘 세분화된 Shared \+ Routed **LatentMoE**27 |
| **시간적 문맥 메모리** | Amari–Hopfield 네트워크, RNN, 망각 게이트가 있는 LSTM, Fast Weights | 스케일드 어텐션 ![](images/image1.png), RoPE, GQA, FlashAttention, S4, Mamba | 1M+ 토큰 윈도우를 갖춘 3:1 하이브리드(**Gated DeltaNet / KDA / Mamba-3** \+ **MLA / DSA / CSA**)4 |
| **토폴로지와 연산 깊이** | Neocognitron, LeNet, 계층별 오토인코더, 가중치 정규화 | ResNet, Pre-LN, RMSNorm, ACT, Universal Transformer, DEQ, ViT | Birkhoff 다포체 상의 하이퍼-커넥션(**mHC**), **Attention Residuals** 및 루프형 네트워크(**Huginn, Ouro, PLT**)2 |
| **확률적 수송과 코덱** | 볼츠만 머신, RBM (CD\-![](images/image2.png)), Score Matching 및 DSM (2005–2011) | VAE, GAN, VQ-VAE, DDPM/SDE, SoundStream/EnCodec (RVQ), LDM, DiT | **Rectified Flow / MMDiT**, **REPA** 정렬, 마스크드 텍스트 확산(**dLLM**) 및 Full-Duplex 코덱 **Mimi** (12.5 Hz)26 |

이 참고 문헌을 효율적으로 활용하기 위해 다음의 읽기 순서를 권장합니다:

> 1. **통일된 표기 체계 (다음 절):** 수식과 코드를 읽기 전에 텐서 차원과 22가지 기본 메커니즘 용어집을 참조하십시오. 이는 제어 이론(SSM), 통계 물리학(확산), 음성 처리(트랜스듀서 및 코덱) 간의 용어 불일치를 해소합니다.  
> 2. **장별 연대순 및 도메인 기반 탐색 (1958–2027):** 70개의 각 장은 연도로 제목이 붙어 있으며, 첫 줄에 도메인 필터 태그(Foundations, Optimization, Encoder, Attention/LLM, MoE, Loops/SSM, Diffusion, Video, STT, TTS, STS)가 제공됩니다. 장 내부에는 해당 연도의 핵심 메커니즘에 대한 수학적 유도, 계산적 트레이드오프, 그리고 전체 서지 색인을 가리키는 (No. 1)–(No. 445\) 형식의 참조가 수록되어 있습니다.  
> 3. **정량적 검증 (부록 A):** 모델 간의 빠른 비교를 위해 표 A.1(70년에 걸친 연도별 색인)과 프로필 표 A.2–A.6(LLM, 루프형 및 확산 모델, 비디오 생성기, 음성 시스템 및 오픈소스 라이브러리의 아키텍처와 벤치마크)을 활용하십시오.  
> 4. **공학적 구현 (부록 B):** 12개의 모듈형 PyTorch 리스팅(B.1–B.12)을 통해 해석적 방정식에서 각 메커니즘의 동작하는 텐서 코드로 곧바로 넘어갈 수 있습니다.

## **용어 및 수학적 표기법 용어집**

아래 표는 본 모노그래프의 모든 장과 리스팅에서 사용되는 공통 차원과 연산자를 고정합니다:

| 표기법 | 수학적 대상과 차원 | 물리적 / 알고리즘적 의미 |
| :---- | :---- | :---- |
| **![](images/image3.png)** | 자연수 ![](images/image4.png) | 미니배치 크기 (![](images/image5.png)), 토큰 또는 프레임 시퀀스의 길이 (![](images/image6.png)), 모델의 은닉 차원 (![](images/image7.png) 또는 ![](images/image8.png)) |
| ![](images/image9.png) | 자연수 ![](images/image4.png) | 물리적 고유 레이어 수 (![](images/image10.png)) 및 깊이/루프 방향의 순환 반복 횟수 (![](images/image11.png))3 |
| ![](images/image12.png) | 자연수 ![](images/image4.png) | 쿼리 헤드 수 (![](images/image13.png)), 키-값 헤드 수 (GQA/MQA에서의 ![](images/image14.png)) 및 단일 헤드의 차원 (![](images/image15.png))30 |
| ![](images/image16.png) | 벡터 ![](images/image17.png) | 단계 ![](images/image18.png)에서의 입력 벡터 및 단계 ![](images/image18.png), 레이어 ![](images/image19.png)에서의 은닉 상태 |
| ![](images/image20.png) | 행렬 ![](images/image21.png) 또는 벡터 ![](images/image22.png) | SSM 및 선형 어텐션에서의 고정 크기 순환 상태 (고속 가중치 / 연관 메모리)25 |
| ![](images/image23.png) | 이항 텐서 연산자 | 원소별 Hadamard 곱 (![](images/image24.png)) 및 외적 / Kronecker 곱 (![](images/image25.png)) |
| ![](images/image26.png) | 비선형 활성화 함수 | 로지스틱 시그모이드 ![](images/image27.png) 및 함수 ![](images/image28.png) (Swish-1) |
| ![](images/image29.png) | 범함수 ![](images/image30.png) | Kullback–Leibler 발산 ![](images/image31.png) |

아래는 핵심 아키텍처 및 알고리즘 메커니즘에 대한 엄격한 정의입니다:

* **역방향 모드 자동 미분 (Reverse-Mode Automatic Differentiation, Reverse-Mode AD / Backpropagation)** — 수반 도함수(adjoint derivatives) ![](images/image33.png)를 출력에서 입력으로 재귀적으로 전파함으로써, 비순환 계산 그래프의 모든 노드에 대한 스칼라 손실 함수 ![](images/image32.png)의 기울기를 단일 순전파에 비례하는 시간 안에 정확하게 계산하는 알고리즘7.  
* **적응형 연산 시간 (Adaptive Computation Time, ACT / Early Exit Gate)** — 학습 가능한 정지 게이트(halting gate) ![](images/image35.png)를 통해 각 토큰에 순환 반복 횟수 ![](images/image34.png)를 동적으로 할당하여, 논리적으로 어려운 위치에 더 많은 산술 연산을 투입할 수 있게 하는 메커니즘41.  
* **고속 가중치와 테스트 시점 학습 (Fast Weights and Test-Time Training, Fast Weights / Test-Time Training, TTT)** — 긴 문맥을 고정된 크기의 메모리에 압축하기 위해 추론 시점에(Hebbian 규칙, 델타 규칙 또는 자기지도 손실에 대한 경사 하강 단계를 통해) 동적으로 업데이트되는 내부 하위 네트워크 또는 연관 메모리 행렬 ![](images/image36.png)의 파라미터44.  
* **벡터, 잔차 및 유한 스칼라 양자화 (Vector, Residual and Finite Scalar Quantization, VQ / RVQ / FSQ)** — 가장 가까운 코드북 항목을 탐색하거나(VQ), ![](images/image38.png)개의 코드북에 걸쳐 잔차를 계단식으로 양자화하거나(SoundStream, EnCodec, Mimi의 Residual VQ), 학습 가능한 코드북 없이 유계 정수 격자 위에서 좌표별 반올림을 직접 수행하여(CosyVoice 3의 Finite Scalar Quantization) 연속 잠재 벡터 ![](images/image37.png)를 이산화하는 기법46.  
* **그룹화된 쿼리 어텐션과 다중 쿼리 어텐션 (Grouped-Query Attention, GQA and Multi-Query Attention, MQA)** — 디코딩 중 KV-캐시 크기와 HBM 비디오 메모리로부터의 트래픽을 큰 폭으로 줄이기 위해 단일 키·값 투영 집합 ![](images/image39.png)을 모든 ![](images/image13.png)개의 쿼리 헤드 간에 공유하거나(![](images/image40.png), MQA) ![](images/image14.png)개의 그룹 내에서 공유하는 기법(![](images/image41.png), GQA)39.  
* **다중 헤드 잠재 어텐션 (Multi-Head Latent Attention, MLA)** — 은닉 상태를 단일 저계수(low-rank) 벡터 ![](images/image42.png) (![](images/image43.png))로 투영하고 Decoupled RoPE 위치 인코딩을 위한 별도의 소차원 분기를 두는 메커니즘으로, 추론 시에는 압축된 잠재 벡터만 캐싱하여 128-헤드 MHA 대비 모델 수준에서 KV-캐시 메모리를 93.3%(레이어당 최대 98.24%) 절감합니다50.  
* **그룹 상대 정책 최적화 (Group Relative Policy Optimization, GRPO)** — 별도의 비평가 네트워크(value model) 없이, 단일 프롬프트에 대해 생성된 ![](images/image45.png)개의 궤적 그룹 내에서 보상을 표준화하여 어드밴티지(advantage) ![](images/image44.png)를 추정하는 강화학습 알고리즘53.  
* **선형 어텐션에서의 델타 규칙 (DeltaNet / Gated DeltaNet / KDA)** — 덧셈 기반 기록 ![](images/image46.png)을 감쇠를 동반한 일반화된 Householder 반사 ![](images/image47.png)로 대체하여, 새로운 값 ![](images/image49.png)을 기록하기 전에 키 ![](images/image48.png)에 저장된 이전 값을 지우는 메커니즘(여기서 ![](images/image50.png)는 GDN에서는 스칼라 ![](images/image51.png), KDA에서는 대각 행렬 ![](images/image52.png)임)24.  
* **이산 텍스트 확산 (Masked / Uniform Diffusion Language Models, dLLM / MDM / UDLM)** — 가중 변분 가능도 하한을 최소화함으로써 \[MASK\] 마스크(MDM: MDLM, LLaDA, Dream, Mercury)나 무작위 어휘 치환(UDLM)으로부터 토큰을 병렬로 복원하는, 양방향 트랜스포머 기반의 비자기회귀(non-autoregressive) 언어 모델35.  
* **표현 정렬 (Representation Alignment, REPA / JEPA)** — 학습 원리의 한 계열: 시각 세계의 이해(I-JEPA, V-JEPA)에서는 픽셀을 생성하지 않고 EMA 인코더의 공간에서 마스킹된 블록의 은닉 표현을 예측하며, 확산 생성(REPA)에서는 DiT의 중간 레이어를 코사인 유사도를 통해 사전 학습된 시각 교사 모델(예: DINOv2)의 특징과 정렬합니다36.  
* **다양체 제약 하이퍼-커넥션 (Manifold-Constrained Hyper-Connections, mHC)** — 트랜스포머의 잔차 스트림을 단일 벡터 ![](images/image17.png)에서 ![](images/image53.png)개의 병렬 레인 ![](images/image54.png)으로 확장하고, 임의의 깊이에서도 비확장적(non-expansive) 신호 전파(![](images/image55.png))가 이루어지도록 레인 혼합 행렬을 Sinkhorn–Knopp 알고리즘을 통해 이중 확률 행렬의 Birkhoff 다포체 위로 투영하는 기법2.  
* **구조화 상태 공간 모델 (Structured State Space Models, SSM / S4 / Mamba)** — 단계 ![](images/image57.png)로 이산화된 선형 동역학 시스템 ![](images/image56.png)으로, 선택적 SSM(Mamba-1/2/3)에서는 파라미터 ![](images/image58.png)가 입력에 의존하여 ![](images/image6.png)에 선형인 병렬 학습과 추론 시 단계당 상수 메모리 ![](images/image59.png)를 제공합니다32.  
* **다중 토큰 예측 (Multi-Token Prediction, MTP)** — 공유된 모델 본체 위에 계단식 헤드를 두어 여러 미래 텍스트 토큰이나 RVQ 오디오 코드북의 잔차 레벨을 예측하는 학습 및 자기-추측 디코딩(self-speculative decoding) 아키텍처29.  
* **직교화된 행렬 모멘텀 (Orthogonalized Matrix Momentum, Muon / MuonClip)** — 2차원 행렬 레이어를 위한 옵티마이저로, 좌표별 기울기 스케일링을 Newton–Schulz 다항식 반복(![](images/image61.png))에 의한 모멘텀 행렬 ![](images/image60.png)의 근사 직교화로 대체하여 업데이트 단계의 특잇값 스펙트럼을 평탄화합니다65.  
* **깊이 방향 어텐션이 있는 잔차 연결 (Attention Residuals, AttnRes)** — 이전 모든 레이어의 출력을 고정적으로 합산하는 방식을 깊이 축(이전 블록들)을 따라 학습 가능한 소프트맥스 어텐션으로 대체하여, 심층 Pre-LN 트랜스포머에서의 특징 노름 희석(dilution)을 제거하는 기법34.  
* **전이중 음성-대-음성 모델 (Full-Duplex Speech-to-Speech, STS)** — 사용자의 입력 오디오 토큰 스트림을 동기적으로 처리하면서 동시에 "내적 독백(inner monologue)"(텍스트) 스트림과 응답 오디오 토큰 스트림을 생성하는 아키텍처(Moshi, PersonaPlex, NemotronLabs VoiceChat)로, 턴 테이킹 발화로 분할하지 않아 160–205 ms의 지연 시간으로 끼어들기(interruptions)와 맞장구(backchannels)를 지원합니다68.  
* **회전 위치 임베딩 (Rotary Position Embedding, RoPE / p-RoPE / 3D-RoPE / TMRoPE)** — 쿼리 좌표 쌍 ![](images/image62.png)과 키 좌표 쌍 ![](images/image63.png)을 각도 ![](images/image64.png)만큼 회전시켜 내적 ![](images/image65.png)이 상대 오프셋 ![](images/image66.png)에만 의존하도록 상대 위치를 인코딩하며, 부분공간 일부만 회전하는 방식(![](images/image67.png)\-RoPE)과 비디오·오디오의 시공간 축(3D-RoPE, TMRoPE)으로 일반화됩니다71.  
* **희소 전문가 혼합 (Sparse Mixture-of-Experts, MoE / LatentMoE)** — 밀집 FFN 레이어를 ![](images/image68.png)개의 전문가 하위 네트워크 풀로 대체하여 토큰당 ![](images/image69.png)개의 전문가를 활성화하는 기법으로, **LatentMoE**에서는 가중치 읽기 트래픽과 서버 간 All-to-All 전송을 줄이기 위해 입력 벡터를 먼저 저차원 잠재 공간으로 압축합니다27.  
* **하드웨어 정렬 희소 어텐션 (NSA / DSA / CSA)** — 계층적 블록 압축이나 경량 인덱서(lightning indexer)를 사용하여 쿼리당 상위 ![](images/image2.png)개의 키를 선택함으로써 어텐션의 복잡도를 ![](images/image1.png)에서 ![](images/image70.png)로 줄이는 학습 가능한 희소 어텐션 메커니즘(Native Sparse Attention, DeepSeek Sparse Attention, Compressed Sparse Attention)31.  
* **순환 깊이(루프형) 트랜스포머 (Looped / Recurrent-Depth Transformer, PLT)** — 깊이 방향으로 가중치를 공유하여 공유된 레이어 블록에 은닉 상태를 ![](images/image11.png)회 통과시키는 아키텍처(Huginn, Ouro)로, **Parallel Loop Transformer (PLT)**에서는 인접 토큰들의 순차적 반복을 단일 병렬 패스 내에서 파이프라이닝합니다(Cross-Loop Parallelism)3.  
* **정류된 흐름과 플로우 매칭 (Flow Matching / Rectified Flow)** — 데이터와 가우시안 노이즈 사이의 선형 보간 ![](images/image72.png)을 따라 속도장을 직접 회귀함으로써 생성 ODE ![](images/image71.png)를 학습하여, 적은 수의 오일러 단계로 빠른 결정론적 생성을 가능하게 하는 기법5.  
* **토큰-지속시간 트랜스듀서 (Token-and-Duration Transducer, TDT)** — 스트리밍 ASR 디코더인 RNN-T의 확장으로, 추론 시 정지 구간과 휴지기를 건너뛰기 위해 서브워드 토큰과 그것이 포괄하는 음향 프레임 수 ![](images/image73.png)를 공동으로 예측합니다79.

## **1958**

**도메인:** Foundations  
인공신경망의 파라미터 학습이 시작된 기점은 Frank Rosenblatt가 학술지 *Psychological Review*에 발표한 논문 *"The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"* (No. 1\)과 코넬 항공 연구소(Cornell Aeronautical Laboratory)에서 이루어진 Mark I Perceptron 기계의 하드웨어 구현(이전에 IBM 704 메인프레임에서 시뮬레이션됨\)이었습니다82. McCulloch와 Pitts(1943)의 고정된 논리 소자와 달리, Rosenblatt의 퍼셉트론은 감각 망막(![](images/image74.png)\-unit), 무작위 비선형 연관 투영층(![](images/image75.png)\-unit, 특징 ![](images/image76.png)), 그리고 분리 초평면을 정의하는 학습 가능한 임계값 가산기(![](images/image11.png)\-unit)를 분리했습니다:  
![](images/image77.png)  
오차 수정 규칙은 ![](images/image80.png)인 오분류 샘플 ![](images/image79.png)에 대해서만 가중치 ![](images/image78.png)를 공식 ![](images/image81.png)에 따라 업데이트했습니다83. 같은 1958년에 John von Neumann의 모노그래프 *"The Computer and the Brain"* (No. 2)이 사후 출간되었으며, 이 책은 뇌의 시냅스 메모리가 지닌 대규모 병렬·저주파 아키텍처와 디지털 컴퓨터의 순차적 병목을 최초로 대조했습니다. Rosenblatt은 1958년에 이미 다층 구조를 고려했으나, 은닉층을 위한 미분 가능한 신용 할당(credit-assignment) 알고리즘이 부족했습니다7.

## **1959**

**도메인:** Encoder Foundations  
1959년에는 미래 심층 신경망의 세 가지 개념적 기둥이 등장했습니다: 시각 필터의 신경생리학적 계층 구조, 병렬 계단식 인식, 그리고 시간에 걸친 평가 함수의 부트스트래핑입니다. David Hubel과 Torsten Wiesel은 *The Journal of Physiology*에 게재한 논문 (No. 3\)에서 고양이 선조 피질(striate cortex)의 국소적 방향 선택성 수용장을 발견했으며, 이는 합성곱 커널의 생물학적 원형이 되었습니다85. 동시에 Oliver Selfridge는 Teddington 심포지엄에서 **Pandemonium** 아키텍처 (No. 4\)를 발표했는데, 이는 "특징 악마(feature demons)", 이들에게 가중치를 부여하는 "인지 악마(cognitive demons)", 그리고 최대 응답 ![](images/image82.png)을 선택하는 최상위 "결정 악마(decision demon)"의 병렬 계층 구조였습니다87. 같은 해 Arthur Samuel은 *IBM Journal of Research and Development*에 자가 학습 체커 플레이어에 관한 유명한 논문 (No. 5)을 발표하여 *machine learning*이라는 용어를 정립하고, 현재 위치와 다음 위치의 평가값 차이를 통해 평가 다항식의 가중치를 업데이트하는 방식을 도입했습니다. 이는 시간차 학습(TD learning) 방법과 강화학습의 비평가(critic)의 직접적인 원형이었습니다.

## **1960**

**도메인:** Foundations Optimization  
퍼셉트론의 불연속 임계값 규칙에서 매끄러운 경사 최적화로의 전환은 적응형 선형 노드 **ADALINE**과 최소 평균 제곱 알고리즘 **LMS** (Widrow–Hoff / Delta Rule, No. 6\)를 제시한 Bernard Widrow와 Marcian Hoff에 의해 이루어졌습니다88. ADALINE의 핵심적인 참신함은 이진 임계값 양자화기 *이전*의 연속 선형 출력 ![](images/image83.png)으로부터 오차를 계산했다는 점에 있었습니다. 순간 제곱 오차 ![](images/image84.png)에 대한 확률적 경사 하강법은 고전적인 델타 규칙을 도출했습니다:  
![](images/image85.png)  
행렬 연관 메모리 형태 ![](images/image86.png)로 다시 쓰인 바로 이 방정식이 현대 선형 트랜스포머 **DeltaNet**과 **Gated DeltaNet** (2024–2026)의 토대를 이룹니다25. 같은 1960년에 Henry Kelley는 *ARS Journal*에 논문 *"Gradient Theory of Optimal Flight Paths"* (No. 7)을 발표하여 동역학 시스템의 궤적을 따라 비용 범함수의 도함수를 역전파하는 연속 수반 방정식 방법을 유도했으며, 이는 역전파와 Neural ODE 모두의 해석적 선구자였습니다7.

## **1961**

**도메인:** Loops Memory Foundations  
1961년 독일의 사이버네틱스 학자 Karl Steinbuch는 학술지 *Kybernetik* 창간호에 논문 *"Die Lernmatrix"* ("학습 행렬", No. 8\)를 발표했습니다. 이는 도체들의 크로스바(crossbar) 격자 위에 구현된 최초의 이종연관(heteroassociative) 메모리 행렬 아키텍처였습니다91. Steinbuch의 행렬에서는 입력 특징 벡터 ![](images/image87.png)와 클래스 코드 ![](images/image88.png)가 국소적인 Hebbian 유형 규칙 ![](images/image89.png)으로 결합되었으며, 인출은 경쟁적 최댓값 선택을 동반한 병렬 행렬–벡터 곱셈 ![](images/image90.png)으로 수행되었습니다. 대수적으로 "학습 행렬"은 현대 선형 키–값 연관 메모리 ![](images/image91.png)의 원형을 놓았습니다. 같은 해 Eduardo Caianiello는 *Journal of Theoretical Biology* (No. 9\)에서 신경망 동역학을 두 가지 결합된 시간 척도로 나누었습니다: 활성화의 이완을 다루는 빠른 "뉴런 방정식(neuronic equations)"과 시냅스 가중치의 가소성을 다루는 느리고 단열적인 "기억 방정식(mnemonic equations)"입니다.

## **1962**

**도메인:** Foundations Encoder  
1962년 4월 수학자 Albert Novikoff는 **퍼셉트론 수렴 정리**에 대한 엄밀하고 간결한 증명을 제시했습니다 (No. 10; 관련 경계는 같은 해 H. D. Block에 의해 발표됨, No. 13\)92. Novikoff는 유계 입력 노름 ![](images/image93.png)을 가진 표본 ![](images/image92.png)이 양의 마진 ![](images/image96.png)을 갖는 단위 벡터 ![](images/image94.png) (![](images/image95.png))에 의해 선형 분리 가능하다면, 영벡터 ![](images/image97.png)에서 시작한 퍼셉트론 알고리즘이 최대 ![](images/image98.png)회의 업데이트 후 종료됨을 보였습니다. 매 오분류마다 오라클(oracle)과의 내적은 최소 ![](images/image99.png)만큼 증가하는 반면(![](images/image100.png)), 오차 조건 ![](images/image101.png)은 제곱 노름의 성장을 위로부터 ![](images/image102.png)로 제한하며(![](images/image103.png)), 이로부터 공간의 차원 ![](images/image104.png)에 완전히 독립적인 경계가 도출됩니다83:  
![](images/image105.png)  
같은 해에 Frank Rosenblatt의 종합 모노그래프 *"Principles of Neurodynamics"* (No. 11), Bernard Widrow의 구간별 선형(piecewise-linear) 아키텍처 **MADALINE** (No. 12\), 그리고 시각 피질에서 *simple cells*(국소 선형 에지 검출기)과 *complex cells*(공간 불변 풀링)의 교대를 기술한 Hubel과 Wiesel의 고전적 논문 (No. 14)이 발표되었습니다87.
## **1963**

**도메인:** 기초 최적화  
분리 마진 ![](images/image99.png)의 기하학을 발전시키며, 블라디미르 바프니크(Vladimir Vapnik)와 알렉산더 러너(Alexander Lerner)는 학술지 *Avtomatika i Telemekhanika*(*Automation and Remote Control*)에 논문 *"Pattern Recognition Using Generalized Portraits"* (No. 15\)97를 발표했다. 저자들은 임의의 분리 초평면을 탐색하는 대신, 유일한 **최대 마진 초평면(maximum-margin hyperplane)**(서포트 벡터 기법, SVM의 선형 원형)을 찾는 이차 최적화 문제를 정식화했으며, 이 초평면의 법선 벡터는 표본의 극단 서포트 벡터들 ![](images/image106.png)만으로 전개된다. 이로써 분류기 용량(capacity)의 척도로서 가중치 노름 ![](images/image107.png)을 제어하는 원리가 학습 이론에 도입되었다. 같은 해 슈타인부흐(Steinbuch)와 피스케(Piske)는 *IEEE Transactions on Electronic Computers*에 잡음 신호 하에서의 연속 메모리 행렬 분석을 발표했고(No. 16), 스튜어트 드레이퍼스(Stuart Dreyfus)는 동적 계획법을 통해 수반 승수(adjoint multipliers)의 연쇄 법칙 유도를 단순화했다(No. 17\)7.

## **1964**

**도메인:** 최적화 기초  
1964년에는 현대 딥러닝 프레임워크에서 직접 작동하는 세 가지 수학적 도구가 만들어졌다. 보리스 테오도로비치 폴랴크(Boris Teodorovich Polyak)는 *Zhurnal Vychislitel'noi Matematiki i Matematicheskoi Fiziki*(*USSR Computational Mathematics and Mathematical Physics*)에 불량 조건(ill-conditioned)의 협곡형 문제에서 경사 하강법을 가속하기 위한 관성 **"헤비 볼(heavy ball)" 방법(Heavy-Ball Momentum)** (No. 18\)을 발표했다100:  
![](images/image108.png)  
관성 항 ![](images/image109.png)은 기울기의 횡방향 진동을 억제하고 이차 문제의 유효 조건수(condition number)를 ![](images/image110.png)에서 ![](images/image111.png)로 감소시킨다. 동시에 마르크 아이저만(Mark Aizerman), 엠마누일 브라베르만(Emmanuil Braverman), 레프 로조노에르(Lev Rozonoer)는 *Avtomatika i Telemekhanika*에 **퍼텐셜 함수 방법(method of potential functions)** (No. 19\)을 소개했는데, 이는 향후 선형 어텐션(linear attention)의 커널 인수분해와 직접적으로 연결되는 *커널 트릭(kernel trick)* ![](images/image112.png)에 대한 엄밀한 정당화였다20. 같은 해 로버트 웽거트(Robert Wengert)는 *Communications of the ACM* (No. 20\)에 기본 연산 목록을 기반으로 한 **전진 모드 자동 미분(Forward-Mode AD)** 프로그램 알고리즘을 제시했다.

## **1965**

**도메인:** 기초 최적화  
1965년 알렉세이 그리고리예비치 이바흐넨코(Alexey Grigorievich Ivakhnenko)와 발렌틴 그리고리예비치 라파(Valentin Grigorievich Lapa)는 단행본 *"Cybernetic Predicting Devices"* (No. 21)를 출간하여 임의 개수의 은닉층을 가진 **심층 다층 퍼셉트론(deep multilayer perceptrons)**을 층별로 학습시키는 최초의 작동 알고리즘을 기술했다7. 네트워크의 각 노드는 입력의 곱셈 항들을 포함한 콜모고로프-가보르(Kolmogorov–Gabor) 이차 다항식(![](images/image113.png) — 게이팅 블록 GLU 및 SwiGLU의 대수적 선구자)을 계산했고, 계수는 최소제곱법으로 구했으며, 다음 층을 구축하기 전에 검증 표본으로 과적합된 뉴런을 걸러냈다7.  
이와 병행하여 토마스 커버(Thomas Cover)는 *IEEE Transactions on Electronic Computers*에서 **선형 분리 용량에 관한 커버의 정리(Cover's theorem)** (No. 22)를 증명했다. 즉, ![](images/image115.png) 공간의 일반 위치(general position)에 있는 ![](images/image114.png)개의 점에 대해 선형적으로 구현 가능한 이진 분할의 수는 ![](images/image116.png)와 같으며, 이는 ![](images/image118.png)일 때 전체 ![](images/image117.png)개의 이분할 중 정확히 절반을 차지하고 ![](images/image119.png)일 때는 지수적으로 0에 수렴한다. 이 기하학적 사실은 MLP와 MoE의 은닉층에서 넓은 특징 투영이 필요한 이유를 설명한다. 이 해에는 닐스 닐슨(Nils Nilsson)의 고전 저서 *"Learning Machines"* (No. 23\)88과 선형 부등식 계를 위한 호-카샵(Ho–Kashyap) 경사법(No. 24)이 더해졌다.

## **1966**

**도메인:** 최적화 기초  
1966년 야코프 잘마노비치 치프킨(Yakov Zalmanovich Tsypkin)은 논문 *"Adaptation, Learning and Self-Learning in Automatic Systems"* (*Avtomatika i Telemekhanika*, No. 25\)에서 흩어져 있던 퍼셉트론, ADALINE 및 필터링 규칙들을 로빈스-몬로(Robbins–Monro) 순환 확률적 근사 ![](images/image121.png)를 통해 **손실 함수의 기댓값(평균 위험)을 최소화**하는 ![](images/image120.png) 단일 변분 문제로 통합했다105. 이 정식화는 현대 신경망 최적화 이론의 표준 언어가 되었다. 같은 해 엠마누일 브라베르만(Emmanuil Braverman)은 퍼텐셜 함수 방법을 자기 학습 및 비지도 군집화 문제로 확장했고(No. 26\)20, 로렌스 포겔(Lawrence Fogel), 앨빈 오언스(Alvin Owens), 마이클 월시(Michael Walsh)는 단행본 *"Artificial Intelligence through Simulated Evolution"* (No. 27)을 출간하여 기울기 없는 진화 탐색 분야를 열었다.

## **1967**

**도메인:** 기초 최적화  
1967년 6월 아마리 슌이치(Shun'ichi Amari)는 *IEEE Transactions on Electronic Computers*에 논문 *"A Theory of Adaptive Pattern Classifiers"* (No. 28\)를 발표했는데, 이는 선형 분리 불가능한 분포 위에서 비선형 은닉층을 가진 다층 신경망을 학습시키는 데 **종단간 확률적 경사 하강법(end-to-end SGD)**을 적용한 역사상 최초의 연구였다7. 임계 계단 함수를 매끄러운 미분 가능한 활성화 함수로 대체함으로써, 아마리는 은닉 가중치 ![](images/image122.png)를 보정하는 연쇄 법칙을 유도했고, *Nature*의 1986년 논문보다 19년 앞서 5층 분류기를 실험적으로 학습시켰다7.  
같은 해 미래에 막대한 중요성을 지니게 될 두 편의 연구가 발표되었다. 토마스 커버(Thomas Cover)와 피터 하트(Peter Hart)는 최근접 이웃 규칙의 오차에 대한 점근적 상계(![](images/image123.png), No. 29)를 증명하여 벡터 검색과 RAG 시스템의 이론적 토대를 놓았고, 리처드 싱크혼(Richard Sinkhorn)과 폴 크노프(Paul Knopp)는 *Pacific Journal of Mathematics*에 양수 행렬의 행과 열을 번갈아 정규화하여 이중 확률 행렬(doubly stochastic form)로 만드는 정리와 반복 알고리즘을 발표했다(No. 30\) — 이것이 바로 2025–2026년 무렵 DeepSeek 아키텍처의 다중 레인 **mHC** 하이퍼 연결(hyper-connections)에 안정성을 제공한 그 **Sinkhorn–Knopp** 연산자다2.

## **1968**

**도메인:** 기초 루프  
1968년 알렉세이 이바흐넨코(Alexey Ivakhnenko)는 학술지 *Avtomatika*에서 **데이터 처리 그룹화 방법(Group Method of Data Handling, GMDH)** (No. 31\)104을 정식화하여, 독립적인 검증 세트에서 최적 뉴런을 주기적으로 선택하고 깊이를 조기 종료하는 심층 다항식 네트워크의 자동 성장을 체계화했다. 이와 병행하여 스티븐 그로스버그(Stephen Grossberg)는 *PNAS*에 비선형 연상 학습 모델 **Outstar**와 단기 기억(STM) 및 장기 기억(LTM)을 위한 미분방정식 계(No. 32\)109를 발표하여:  
![](images/image124.png)  
시냅스 가중치가 입력 패턴의 공간적 비율로 무조건 수렴함을 증명했다. 같은 해 블라디미르 바프니크(Vladimir Vapnik)와 알렉세이 체르보넨키스(Alexey Chervonenkis)는 *Doklady Akademii Nauk SSSR*(*Proceedings of the USSR Academy of Sciences*)에 사건 부류에 걸친 경험적 빈도의 확률로의 균등 수렴에 관한 정리를 발표하며 함수족 용량의 조합적 척도인 **바프니크-체르보넨키스 차원(VC-dimension)** (No. 33)을 도입했다.

## **1969**

**도메인:** 기초 인코더 최적화  
1969년 마빈 민스키(Marvin Minsky)와 시모어 패퍼트(Seymour Papert)는 분석 단행본 *"Perceptrons: An Introduction to Computational Geometry"* (No. 34\)7를 출간했다. 군 불변성 이론을 사용하여 저자들은 유계 차수의 국소 특징을 가진 단층 퍼셉트론이 패리티 술어(2비트 **XOR** 포함)나 위상적 연결성 술어를 구현할 수 없음을 엄밀하게 증명했다. 저자들은 다층 네트워크에는 이러한 한계가 없다고 언급했지만, 서구권에 널리 알려진 효율적인 은닉층 학습 알고리즘이 부재했기 때문에 영어권 학계에서 연결주의(connectionism)에 대한 관심이 식는 계기가 되었다7.  
그러나 같은 1969년에 현대 딥러닝의 두 가지 핵심 요소가 발표되었다. 아서 브라이슨(Arthur Bryson)과 유-치 호(Yu-Chi Ho)는 저서 *"Applied Optimal Control"* (No. 35\)에서 다단계 캐스케이드 ![](images/image125.png)를 통해 라그랑주 승수를 역전파하는 명시적 이산 공식을 기술했다7. 동시에 후쿠시마 구니히코(Kunihiko Fukushima)는 논문 *"Visual Feature Extraction by a Multilayered Network of Analog Threshold Elements"* (*IEEE Transactions on Systems Science and Cybernetics*, No. 36\)85에서 **아날로그 반파 정류기(analog half-wave rectifiers)** ![](images/image126.png)를 갖춘 다층 시각 네트워크를 도입했는데, 이는 역사상 다층 신경망에서 **ReLU** 활성화 함수를 최초로 사용한 사례였다7.

## **1970**

**도메인:** 기초 최적화  
1970년 핀란드 수학자 세포 리나인마(Seppo Linnainmaa)는 헬싱키 대학교에서 석사 학위 논문을 통과시켰는데(No. 37\)7, 여기서 그는 임의의 계산 그래프에 대한 **역방향 모드 자동 미분(Reverse-Mode Automatic Differentiation)**의 일반 알고리즘을 최초로 정식화하고 기계어로 구현했다. 스칼라 손실 함수 ![](images/image127.png)의 계산이 기본 노드 ![](images/image128.png) (![](images/image129.png))들로 분해된다면, ![](images/image130.png)에서 ![](images/image131.png)로의 역방향 패스는 편미분을 재귀적으로 누적한다:  
![](images/image132.png)  
임의 개수의 매개변수 ![](images/image134.png)에 대한 전체 기울기 벡터 ![](images/image133.png)를 계산하는 데에는 단 한 번의 순방향 패스 연산 횟수의 상수 배수만큼만 필요하다114. 같은 1970년에 브로이든(Broyden), 플레처(Fletcher), 골드파브(Goldfarb), 섀노(Shanno)는 2차 준뉴턴 방법 **BFGS**를 독립적으로 유도했고(No. 38), 이바흐넨코(Ivakhnenko)는 국제 학술지 *Automatica*에 심층 네트워크의 휴리스틱 자기 조직화에 관한 리뷰 논문을 발표했다(No. 39\)115.

## **1971**

**도메인:** 기초 메모리  
1971년 10월 알렉세이 이바흐넨코(Alexey Ivakhnenko)는 *IEEE Transactions on Systems, Man, and Cybernetics*에 논문 *"Polynomial Theory of Complex Systems"* (No. 40\)115를 발표하여, 검증 표본에서의 정규화된 특징 선택을 포함한 GMDH 방법으로 **8층 깊이의** 순방향(feedforward) 네트워크를 구축하고 학습시키는 과정을 상세히 기술했다7. 이 논문은 8층 심층 아키텍처의 실용적 학습을 보여준 국제 문헌상 최초의 널리 인용된 사례 중 하나가 되었다7.  
같은 해 데이비드 마(David Marr)는 *Philosophical Transactions of the Royal Society B*에 해마의 수학적 모델인 *"Simple Memory: A Theory for Archicortex"* (No. 41\)7를 발표했다. 마는 고차원 공간에서의 입력 벡터의 희소 부호화(sparse coding)가 국소 헵 가소성(Hebbian plasticity) 및 적응형 억제 임계값과 결합되면, 단 한 번의 패스로 방대한 수의 일화적 연상을 저장하고 부분 단서로부터 오류 없이 복구할 수 있음을 보였으며, 이는 현대의 외부 및 매개변수 메모리(parametric memory)의 희소 모듈들의 기저가 되는 원리다.

## **1972**

**도메인:** 루프 메모리  
1972년 11월 아마리 슌이치(Shun'ichi Amari)는 *IEEE Transactions on Computers*에 논문 *"Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements"* (No. 42)를 발표하여, 홉필드(Hopfield)의 논문보다 10년 앞서 대칭 가중치 행렬을 가진 정적 끌개와 비대칭 행렬을 가진 동적 시퀀스 사슬 모두에 대한 이산 순환 연상 네트워크(**아마리-홉필드 네트워크, Amari–Hopfield network**)의 안정성 방정식을 유도했다7:  
![](images/image135.png)  
같은 1972년에 테우보 코호넨(Teuvo Kohonen)은 *IEEE Transactions on Computers*에서 상관 행렬 메모리를 독립적으로 소개했고(No. 43\)118, 제임스 앤더슨(James Anderson)은 *Mathematical Biosciences*에서 선형-임계값 상호작용 메모리를 기술했으며(No. 44), 나카노 가오루(Kaoru Nakano)는 연상 시스템 **Associatron**을 구축했고(No. 45\)7, 휴 윌슨(Hugh Wilson)과 잭 코완(Jack Cowan)은 *Biophysical Journal*에서 결합된 흥분성 및 억제성 신경 집단에 대한 비선형 상미분방정식 계(![](images/image136.png), No. 46)를 유도하여 진동의 극한 주기(limit cycles)와 다중 안정 메모리 이력 현상 사이의 연결을 해석적으로 증명했다119.

## **1973**

**도메인:** 인코더 루프  
1973년 크리스토프 폰 데어 말스부르크(Christoph von der Malsburg)는 *Kybernetik*에 논문 *"Self-Organization of Orientation Sensitive Cells in the Striate Cortex"* (No. 47\)115를 발표했는데, 이는 국소 특징 검출기의 **경쟁 학습(competitive learning)**에 대한 최초의 컴퓨터 시연이었다. 단거리 피질 내 흥분, 측방 억제, 그리고 **각 뉴런의 입력 시냅스의 ![](images/image137.png)\-노름 보존**(![](images/image138.png))을 결합한 헵 규칙을 통해 폰 데어 말스부르크는 교사 신호 없이도 방위 기둥의 질서 있는 지도가 자발적으로 형성됨을 입증했다.  
동시에 스티븐 그로스버그(Stephen Grossberg)는 *Studies in Applied Mathematics*에 곱셈적 포화와 나눗셈적 측방 억제를 갖는 **션팅 순환 네트워크(shunting recurrent networks)**에 대한 엄밀한 분석(No. 48\)109을 발표했다. 그는 입력의 전체 밝기가 임의로 커져도 포화 없이 작은 진폭의 배경 잡음을 억제하고 패턴의 상대적 대비를 보존하는 것이 바로 시그모이드 전달 특성임을 증명했으며, 이는 활성화 정규화 층의 이론적 토대가 되었다. 휴 윌슨과 잭 코완은 자신들의 집단 동역학을 대뇌 피질과 시상의 공간적으로 연속적인 신경장(neural fields)으로 일반화했다(No. 49\)124.

## **1974**

**도메인:** 기초 최적화 루프  
1974년 폴 워보스(Paul Werbos)는 하버드 대학교에서 박사 학위 논문 *"Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"* (No. 50\)7를 통과시켰다. 워보스는 "동적 피드백" 방법 — 비선형 노드를 가진 임의의 다층 네트워크를 통해 목적 함수의 도함수를 연쇄 역전파하는 명시적 공식 — 을 정식화하여 1980년대 초반 신경망에 이 방법을 직접 적용할 수 있는 토대를 마련했다115.  
같은 해 물리학자 윌리엄 리틀(William Little)은 *Mathematical Biosciences*에 논문 *"The Existence of Persistent States in the Brain"* (No. 51\)126을 발표하여, **이징 스핀 계(Ising spin systems)**의 통계 물리학과 확률적 순환 신경망 사이의 직접적인 대응 관계를 확립했다. 시냅스 잡음의 유효 온도 ![](images/image139.png)와 뉴런의 로지스틱 발화 확률 ![](images/image140.png)를 도입하여, 리틀은 장기 기억을 마르코프 전이 행렬의 축퇴된 주 고유상태(leading eigenstates)로 기술했으며, 이는 볼츠만 머신과 열역학적 생성 모델의 기반이 되었다.

## **1975**

**도메인:** 인코더 메모리 기초  
1975년 후쿠시마 구니히코(Kunihiko Fukushima)는 *Biological Cybernetics*에 다층 자기 조직화 네트워크 **Cognitron** (No. 52\)86을 발표했다. Cognitron에서는 국소 흥분성 및 억제성 수용야가 션팅 나눗셈 비율 ![](images/image141.png) 및 이웃에서 가장 활발한 뉴런만의 시냅스를 경쟁적으로 강화하는 방식과 결합되었다. 그러나 이 네트워크는 아직 전체 평면에 걸쳐 가중치를 공유하지 않았기 때문에 이미지의 위치 이동(shift)에 여전히 민감했다129.  
이와 병행하여 인접 분야에서도 세 편의 획기적인 연구가 등장했다. 제임스 알부스(James Albus)는 중첩되는 거친 수용야를 가진 소뇌 제어기 **CMAC**의 빠른 국소 해싱 아키텍처를 만들었고(No. 53\)130, 데이비드 셰링턴(David Sherrington)과 스콧 커크패트릭(Scott Kirkpatrick)은 *Physical Review Letters*에 무작위 부호 교대 결합 ![](images/image142.png)을 갖는 가해성(solvable) **SK 스핀-글라스(SK spin-glass)** 모델을 소개했는데(No. 54\)126, 이 모델의 해석적 레플리카 방법(replica method)은 신경망의 상전이와 용량을 계산하는 기초가 되었으며, 존 홀랜드(John Holland)는 유전 알고리즘의 수학적 토대를 놓은 단행본 *"Adaptation in Natural and Artificial Systems"* (No. 55)를 출간했다.

## **1976**

**도메인:** 최적화 루프 기초  
1976년 6월 세포 리나인마(Seppo Linnainmaa)는 국제 학술지 *BIT Numerical Mathematics*에 영문 논문 *"Taylor Expansion of the Accumulated Rounding Error"* (No. 56\)23을 발표했다. 계산 그래프 위에서의 완전한 1차 및 고차 역방향 미분 알고리즘 외에도, 리나인마는 역방향 패스의 근본적인 메모리 문제 — 모든 연산의 중간 상태를 저장해야 하는 필요성과 피크 메모리 소비를 줄이는 방법 — 를 최초로 분석하여, 현대의 선택적 활성화 재계산 기법(**활성화 / 그래디언트 체크포인팅(activation / gradient checkpointing)**, 특히 Ring Attention 및 DeepSeek mHC2 학습에 사용됨)을 예견했다.  
같은 해 스티븐 그로스버그(Stephen Grossberg)는 *Biological Cybernetics*에 실린 2부작 논문(No. 57\)126에서 **안정성-가소성 딜레마(stability–plasticity dilemma)**(이전에 학습한 표현을 파국적으로 파괴하지 않으면서 새로운 클래스에 대해 네트워크를 추가 학습시키는 방법)를 정식화하고, 하향식 기대에 의한 상향식 특징의 공명 필터링 메커니즘(**적응 공명 이론, Adaptive Resonance Theory, ART**)을 제안했으며, 데이비드 윌쇼(David Willshaw)와 크리스토프 폰 데어 말스부르크(Christoph von der Malsburg)는 망막의 연속적 지형 투영의 자기 조직화에 대한 시냅스 모델을 구축했다(No. 58).

## **1977**

**도메인:** 루프 메모리 최적화  
1977년 제임스 앤더슨(James Anderson), 잭 실버스틴(Jack Silverstein), 스티븐 리츠(Stephen Ritz), 랜달 존스(Randall Jones)는 *Psychological Review*에 양의 피드백 궤적을 단위 초입방체 ![](images/image143.png)의 벽 내부로 제한하는 범주형 기억의 비선형 순환 모델 **Brain-State-in-a-Box (BSB)** (No. 59\)122를 발표했다:  
![](images/image144.png)  
대칭 헵 결합 행렬 ![](images/image145.png)는 상태가 순수한 이산 기억 원형에 해당하는 초입방체의 꼭짓점에 안착할 때까지 주 고유벡터를 따라 투영을 증폭한다. 같은 해 아마리 슌이치(Shun'ichi Amari)는 측방 억제가 있는 연속 신경장에서 국소화된 흥분(작업 기억의 "범프(bumps)")에 대한 표준 수학 이론을 발표했고(No. 60\)124, 테우보 코호넨(Teuvo Kohonen)은 단행본 *"Associative Memory"* (No. 61)를 출간했으며, 아서 뎀프스터(Arthur Dempster), 낸 레어드(Nan Laird), 도널드 루빈(Donald Rubin)은 *JRSS-B*에서 옌센 변분 하계(Jensen variational bound)를 통해 잠재 변수를 가진 모델의 우도 최대화를 위한 **EM 알고리즘**을 정식화했는데(No. 62\), 이는 MoE와 변분 오토인코더 학습의 해석적 기반이다.

## **1978**

**도메인:** 메모리 루프 기초  
1978년 윌리엄 리틀(William Little)과 고든 쇼(Gordon Shaw)는 *Mathematical Biosciences*에 논문 *"Analytic Study of the Memory Storage Capacity of a Neural Network"* (No. 63\)127을 발표했다. 가소성 연결을 가진 확률적 신경망의 선형화 모델을 해석적으로 풀어낸 저자들은, 분산 신경 메모리의 정보 용량이 뉴런의 수 ![](images/image114.png)가 아니라 **시냅스의 수** ![](images/image146.png)에 비례하여 증가함을 엄밀히 보였다127. 현대 공학에서 단일 토큰을 처리하는 데에는 소수의 활성 뉴런 부분집합만으로 충분함에도 불구하고, 세계 지식을 저장하기 위해 희소 MoE 아키텍처에서 전체 가중치 매개변수 수를 수천억 및 수조 개까지 확장해야 하는 이유를 설명하는 것이 바로 이 법칙이다.  
같은 해 기드온 슈바르츠(Gideon Schwarz)는 *Annals of Statistics*에서 모수 모델의 차원을 선택하기 위한 베이즈 정보 기준 **BIC**를 도입했고(No. 64), 스티븐 그로스버그(Stephen Grossberg)는 작업 기억에서 시퀀스의 계층적 청킹(chunking) 이론을 제시했으며(No. 65\)109, 후쿠시마 구니히코(Kunihiko Fukushima)는 심층 비지도 자기 학습을 위한 평균제곱형 시냅스 규칙을 개선했다(No. 66\)129.

## **1979**

**도메인:** 인코더 기초  
1979년 10월 후쿠시마 구니히코(Kunihiko Fukushima)는 일본 학술지 *Transactions of the IECE of Japan* (vol. J62-A, No. 10, pp. 658–665)에 입력 패턴의 공간적 이동에 불변인 최초의 심층 합성곱 신경망인 **Neocognitron** 아키텍처에 관한 첫 논문을 발표했다(No. 67\)7. 허블(Hubel)과 위젤(Wiesel)의 발견에서 영감을 받아 후쿠시마는 네트워크를 두 가지 유형의 층 쌍이 다단계로 번갈아 나타나는 구조로 구성했다. 하나는 한 평면의 모든 뉴런이 *완전히 동일한 공유 가중치*(weight sharing)를 가지며 2차원 장의 모든 지점에서 국소 특징을 추출(ReLU 정류기를 동반한 2D 합성곱 연산)하는 ![](images/image74.png)**\-세포** 평면이고, 다른 하나는 해상도를 줄이면서 ![](images/image74.png)\-세포의 국소 이웃 응답을 집계(공간 풀링 연산)하여 세부 요소들의 상호 기하학 구조를 잃지 않으면서 층에서 층으로 허용 가능한 이동 오차가 매끄럽게 누적되도록 하는 ![](images/image147.png)**\-세포** 평면이다87. 같은 해 레온 쿠퍼(Leon Cooper), F. 리버만(F. Liberman), 에르키 오야(Erkki Oja)는 *Biological Cybernetics*에 시각 피질에서 뉴런 선택성 형성에 관한 시냅스 모델을 발표했다(No. 68).

## **1980**

**도메인:** 인코더 최적화  
1980년 4월 후쿠시마 구니히코(Kunihiko Fukushima)의 고전적인 영문 논문 *"Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position"* (No. 69\)86이 *Biological Cybernetics* (vol. 36, pp. 193–202)에 게재되면서 합성곱-풀링(convolution–pooling) 계층 구조가 전 세계 학계에 널리 알려졌다. 국소 창 ![](images/image150.png) 내의 제곱평균제곱근 활성도 ![](images/image149.png)에 의한 나눗셈적 억제를 받는 층 ![](images/image19.png)의 특징 평면 ![](images/image2.png) 내 위치 ![](images/image148.png)에 있는 ![](images/image74.png)\-세포의 응답은 다음 방정식으로 주어졌다:  
![](images/image151.png)  
이로써 가중치 공유를 갖춘 다채널 2D 합성곱, 정류 ![](images/image152.png), 국소 제곱평균제곱근 정규화 및 공간 풀링이라는 심층 시각 네트워크의 전체 구조적 위상이 완전히 구축되었으며, 국소 자기 조직화 규칙이 전역 경사 하강법으로 대체되기를 기다리고 있었다87. 같은 해 스티븐 그로스버그(Stephen Grossberg)는 *Psychological Review*에 공명 인지 부호에 관한 종합 논문을 발표했고(No. 70), 발터 바우어(Walter Baur)와 폴커 슈트라센(Volker Strassen)은 유명한 대수 복잡도 정리(Baur–Strassen Theorem, No. 71)를 증명했는데, 산술 회로에서 다변수 유리 함수의 기울기를 계산하는 데에는 함수 자체를 계산하는 데 필요한 연산 수의 최대 5배 이하의 연산만이 필요하다는 것이다114.

## **1981**

**도메인:** 메모리 루프 최적화  
1981년 제프리 힌턴(Geoffrey Hinton)과 제임스 앤더슨(James Anderson)은 강령적인 공저 단행본 *"Parallel Models of Associative Memory"* (No. 72\)140을 출간하여, 기호적 국소주의 노드("하나의 개념 — 하나의 세포")에서 조밀한 **분산 벡터 표현**(distributed representations)으로의 전환을 정당화했다. 여기서 각 개념은 다수 요소들의 활성 패턴으로 부호화되어 미시 특징의 유사성에 따른 자동 일반화를 제공한다. 같은 해 제임스 맥클렐랜드(James McClelland)와 데이비드 루멜하트(David Rumelhart)는 *Psychological Review*에서 양방향 층간 피드백을 갖춘 글자 및 단어 지각의 **상호작용 활성화 모델(interactive activation model)** (No. 73)을 제시했고, 앤드류 바토(Andrew Barto), 리처드 서튼(Richard Sutton), 피터 브라우어(Peter Brouwer)는 *Biological Cybernetics*에 **연상 탐색 네트워크(associative search network)** (No. 74) 모델을 발표하여, 행동의 확률적 생성과 스칼라 강화 신호로부터의 학습을 결합함으로써 강화학습 경사 기법들의 직접적인 선구자가 되었다.
## **1982**

**도메인:** 루프 메모리 인코더 기초  
1982년 4월 존 홉필드(John Hopfield)는 *PNAS*에 유명한 논문 *"Neural Networks and Physical Systems with Emergent Collective Computational Abilities"* (No. 75\)124를 발표했다. 대칭 가중치 행렬 ![](images/image154.png) (![](images/image155.png))을 가진 이진 순환 신경망 ![](images/image153.png)에 명시적인 물리적 **리아푸노프 에너지 함수(Lyapunov energy function)**를 부여함으로써:  
![](images/image156.png)  
홉필드는 비동기 임계값 업데이트 ![](images/image158.png) 하에서 에너지의 단조 비증가(![](images/image157.png))와 국소 최솟값 — 즉 내용 주소 지정 메모리 어트랙터로의 수렴을 증명했다(고전적 이진 버전의 용량은 약 ![](images/image159.png)개의 비상관 패턴인 반면, 2016–2020년의 현대적 지수 홉필드 네트워크는 지수적 용량을 가지며 트랜스포머의 소프트맥스 어텐션과 동등하다142).  
같은 1982년 폴 워보스(Paul Werbos)는 IFIP 학술대회에서 역전파를 인공신경망에 직접 적용하는 방법을 처음으로 명시적으로 발표했으며(No. 76\)7; 테우보 코호넨(Teuvo Kohonen)은 위상학적 **자기조직화 특징 지도(self-organizing feature maps, SOM)**를 개발했고(No. 77); 에르키 오야(Erkki Oja)는 데이터 공분산 행렬의 주 고유벡터를 추출하는 국소 정규화 가소성 규칙 ![](images/image160.png) (**오야 규칙(Oja's rule)**, No. 78)을 유도했으며(신경망 PCA); 비넨스톡(Bienenstock), 쿠퍼(Cooper), 먼로(Munro)는 이동 임계값을 가진 비선형 시냅스 수정 규칙인 **BCM**을 제안했고(No. 79); 데이비드 마(David Marr)의 기념비적 저서 *"Vision"* (No. 80)이 사후에 출간되었다.

## **1983**

**도메인:** 최적화 루프  
1983년 유리 예브게니예비치 네스테로프(Yurii Evgenievich Nesterov)는 *Doklady Akademii Nauk SSSR* (*Soviet Mathematics Doklady*, 27(2), 372–376)에 수렴 속도 ![](images/image161.png)를 갖는 매끄러운 볼록 함수 최소화 최적 방법인 **네스테로프 가속 경사법(Nesterov accelerated gradient method, NAG)** (No. 81\)143을 발표했다:  
![](images/image162.png)  
선행 관성 지점 ![](images/image163.png)에서 기울기를 계산하는 방식은 손실 지형의 급격한 회전 구간에서 궤적 보정을 제공했으며, 현대의 SGD 변형들과 NAdam 및 Muon의 직교화된 모멘텀에서 표준이 되었다. *Science* 5월호에서 스콧 커크패트릭(Scott Kirkpatrick), 찰스 겔랫(Charles Gelatt), 마리오 베키(Mario Vecchi)는 메트로폴리스 전이 확률 ![](images/image164.png)을 사용하는 **시뮬레이티드 어닐링(Simulated Annealing)** 기법 기반의 확률적 전역 최적화를 제시했고(No. 82\)144, 앤드루 바토(Andrew Barto), 리처드 서튼(Richard Sutton), 찰스 앤더슨(Charles Anderson)은 *IEEE TSMC*에 막대 균형 잡기(도립 진자) 과제를 다룬 신경망 **액터–크리틱(Actor–Critic)** 아키텍처를 발표했다(No. 83\)144.

## **1984**

**도메인:** 기초 루프 확산  
1984년 11월 레슬리 밸리언트(Leslie Valiant)는 *Communications of the ACM*에 논문 *"A Theory of the Learnable"* (No. 84\)146을 발표하여, 신뢰도 ![](images/image166.png)로 일반화 오차 ![](images/image165.png)를 달성하기 위한 표본 복잡도와 계산 복잡도를 형식화한 **PAC 학습(Probably Approximately Correct learning, PAC Learning)**의 엄밀한 계산-통계적 토대를 놓았다. 같은 해 존 홉필드는 자신의 모델을 매끄러운 단조 시그모이드 ![](images/image167.png)와 연속 리아푸노프 범함수를 갖는 연속 동역학 회로로 일반화했고(No. 85), 스튜어트 게만(Stuart Geman)과 도널드 게만(Donald Geman) 형제는 *IEEE TPAMI*에 잡음이 섞인 영상의 베이지안 복원을 위한 깁스 분포 ![](images/image168.png) 기반 마르코프 랜덤 필드 상의 **깁스 샘플링(Gibbs Sampling)**을 도입했으며(No. 86), 테우보 코호넨은 확장된 단행본 *"Self-Organization and Associative Memory"* (No. 87)을 출간했다.

## **1985**

**도메인:** 기초 메모리 확산  
1985년 데이비드 애클리(David Ackley), 제프리 힌턴(Geoffrey Hinton), 테렌스 세이노스키(Terrence Sejnowski)는 *Cognitive Science*에 **볼츠만 머신(Boltzmann machines)**의 학습 알고리즘(No. 88\)146을 발표했다 — 이는 *은닉 변수(hidden variables)* ![](images/image169.png)를 가지며 주변화 ![](images/image171.png)를 통해 가시 벡터 ![](images/image170.png)의 분포를 모델링하는 확률적 에너지 기반 네트워크이다. 대칭 가중치 ![](images/image172.png)에 대한 쿨백-라이블러 발산(Kullback–Leibler divergence)의 기울기는 두 열역학적 체제에서의 쌍별 상관관계 차이로 환원되었다:  
![](images/image173.png)  
긴 MCMC 어닐링으로 인해 완전 연결 볼츠만 머신의 크기가 제한되긴 했으나, 이는 생성 네트워크에서 심층 분산 표현 학습을 이론적으로 엄밀하게 입증한 최초의 사례였다150. 같은 1985년 파리의 *Cognitiva 85* 학술대회에서 얀 르쿤(Yann LeCun)이(No. 89\), 그리고 MIT 보고서 *"Learning-Logic"*에서 데이비드 파커(David Parker)가(No. 90\) 다층 네트워크를 위한 기울기 역전파 기법을 각각 독립적으로 발표했으며, 데이비드 러멜하트(David Rumelhart)와 데이비드 지프서(David Zipser)는 경쟁적 특징 군집화를 체계화했다(No. 91).

## **1986**

**도메인:** 기초 루프 최적화  
1986년 10월 데이비드 러멜하트, 제프리 힌턴, 로널드 윌리엄스(Ronald Williams)는 *Nature*에 유명한 논문 *"Learning Representations by Back-Propagating Errors"* (No. 92)를 발표했으며, 동시에 PDP 그룹의 두 권짜리 기념비적 저작 *"Parallel Distributed Processing"* (MIT Press, No. 93\)7이 출간되었다. 저자들은 매끄러운 활성화 함수 ![](images/image174.png)를 가지고 민감도 벡터의 재귀적 전파를 통해 학습되는 다층 퍼셉트론(MLP)이:  
![](images/image175.png)  
중간 계층에 비자명한 의미론적 표현을 구축하고 비선형적으로 분리 가능한 술어를 해결함을 보였다151. 같은 PDP 판본에서 폴 스몰렌스키(Paul Smolensky)는 계층 내 연결이 없는 이분 에너지 네트워크인 **하모니움(Harmonium)**을 도입했는데, 이는 정확한 1단계 조건부 추론 ![](images/image176.png)이 가능한 **제한된 볼츠만 머신(restricted Boltzmann machine, RBM)**과 수학적으로 동등하다(No. 94). 또한 마이클 조던(Michael Jordan)은 출력에서 문맥 상태 벡터 ![](images/image177.png)로 되먹임이 이루어지는 순환 신경망(**조던 RNN(Jordan RNN)**, No. 95)을 제안했으며, 테렌스 세이노스키와 찰스 로젠버그(Charles Rosenberg)는 영어 텍스트의 음소 전사 합성기 **NETtalk** (No. 96)을 시연했다.

## **1987**

**도메인:** STT 루프 인코더  
1987년 알렉산더 와이벨(Alexander Waibel), 하나자와 토시유키(Toshiyuki Hanazawa), 제프리 힌턴, 시카노 키요히로(Kiyohiro Shikano), 케빈 랭(Kevin Lang)은 음성 음소 인식을 위한 **시간 지연 신경망(Time-Delay Neural Network, TDNN)** (No. 97\)87을 개발했다 — 이는 가중치를 공유하며 음향 포먼트의 시간 이동에 불변이고 역전파로 학습 가능한 최초의 시간축 1차원 합성곱 신경망이었다. 같은 해 제프리 힌턴과 데이비드 플라우트(David Plaut)는 논문 *"Using Fast Weights to Deblur Old Memories"* (No. 98\)45를 발표하여, 각 연결에 느린 장기 가중치와 빠르게 감쇠하는 문맥 가중치(**고속 가중치(Fast Weights)**)의 쌍을 부여했는데, 이는 현대의 선형 어텐션 계층과 테스트 시간 학습(TTT 및 Titans)의 직접적인 개념적 원천이 되었다. 이와 나란히 데이나 밸라드(Dana Ballard)는 AAAI 학술대회에서 **오토인코더 스택(stack of autoencoders)**을 이용한 심층 계층 구조의 모듈식 계층별 사전학습을 제안했고(No. 99), 게일 카펜터(Gail Carpenter)와 스티븐 그로스버그(Stephen Grossberg)는 적응 공명 아키텍처 **ART 1**을 형식화했으며(No. 100\)110, 페르난도 피네다(Fernando Pineda)는 *Physical Review Letters*에 순환 어트랙터의 고정점 ![](images/image178.png)에 대한 연속 기울기 역전파(**순환 역전파(Recurrent Backpropagation)**, No. 101\)를 유도했는데, 이는 평형 네트워크 DEQ의 해석적 전신이다.

## **1988**

**도메인:** 인코더 최적화 루프  
1988년 웨이 장(Wei Zhang)과 공저자들은 역전파 방법으로 직접 학습되는 문자 인식용 최초의 **2차원 이동 불변 합성곱 신경망(Shift-Invariant 2D CNN)** (No. 102\)20을 발표했다. 데이비드 브룸헤드(David Broomhead)와 데이비드 로우(David Lowe)는 *Complex Systems*에 **방사 기저 함수 네트워크(RBF Networks)** ![](images/image179.png) (No. 103)를 도입했다. 학습 이론에서는 리처드 서튼이 *Machine Learning* 저널에 에피소드 종료 전에 벨만 잔차 ![](images/image181.png)에 의해 예측기의 매개변수를 업데이트하는 **시간차 학습 TD(![](images/image180.png))** (No. 104\)152에 관한 기초 연구를 발표했다. 동시에 에르베 부를라르(Hervé Bourlard)와 이브 캄프(Yves Kamp)는 차원 ![](images/image182.png)의 좁은 병목을 가진 선형 오토인코더가 SVD의 주 특이 부분공간으로의 직교 투영기를 학습함을 증명했고(No. 105), 바트 코스코(Bart Kosko)는 양방향 이종연상 메모리 **BAM** (No. 106)을 도입했다.

## **1989**

**도메인:** 인코더 기초 최적화 루프  
1989년 얀 르쿤, 베른하르트 보저(Bernhard Boser), 존 덴커(John Denker), 도니 헨더슨(Donnie Henderson), 리처드 하워드(Richard Howard), 웨인 허바드(Wayne Hubbard), 로렌스 재켈(Lawrence Jackel)은 *Neural Computation*에 논문 *"Backpropagation Applied to Handwritten Zip Code Recognition"* (No. 107\)87을 발표하여, 공유된 5×5 필터와 서브샘플링(stride 2\)을 갖춘 심층 합성곱 신경망을 필기체 USPS 우편번호의 정규화된 픽셀에 직접 학습시켜 가중치의 공간적 공유를 통한 일반화 성능의 비약적 향상을 입증했다. 같은 해 조지 사이벤코(George Cybenko)(No. 108\)와 이와 독립적으로 쿠르트 호르니크(Kurt Hornik), 맥스웰 스틴치콤(Maxwell Stinchcombe), 핼버트 화이트(Halbert White)(No. 109\)가 비다항 활성화 함수를 가진 2층 퍼셉트론으로 콤팩트 집합 위의 연속 함수를 근사할 수 있다는 **보편 근사 정리(universal approximation theorem)**를 증명했다. 또한 이 해에는 로널드 윌리엄스와 데이비드 지프서의 순환 신경망용 온라인 학습 알고리즘 **RTRL** (No. 110), 크리스토퍼 왓킨스(Christopher Watkins)의 학위논문에서의 **Q-러닝(Q-learning)** 창안(No. 111), 동 류(Dong Liu)와 호르헤 노세달(Jorge Nocedal)의 제한 메모리 방법 **L-BFGS** (No. 112\)153, 그리고 존 브리들(John Bridle)에 의한 **소프트맥스(Softmax)** 함수의 확률론적 해석(No. 113)이 발표되었다.

## **1990**

**도메인:** 루프 최적화 기초  
1990년 제프리 엘만(Jeffrey Elman)은 *Cognitive Science*에 논문 *"Finding Structure in Time"* (No. 114\)154를 발표하여 **단순 순환 신경망(Simple RNN / Elman Network)** ![](images/image183.png)을 시퀀스 모델링의 기본 도구로 자리매김하게 했으며, 다음 단어 예측 시 은닉 공간에 구문적-의미론적 군집이 자발적으로 출현함을 보여주었다. 폴 워보스는 *Proceedings of the IEEE*에서 그래프의 단계별 펼침을 통한 **시간에 따른 역전파(backpropagation through time, BPTT)**의 일반적 정식화를 확립했다(No. 115). NIPS 학술대회에서 얀 르쿤, 존 덴커, 사라 솔라(Sara Solla)는 헤시안의 대각 성분 ![](images/image184.png)에 기반한 2차 희소 가중치 가지치기 방법인 **OBD(Optimal Brain Damage)** (No. 116\)를 발표했는데, 이는 현대 LLM 압축 알고리즘의 직접적 전신이다. 이와 나란히 위르겐 슈미트후버(Jürgen Schmidhuber)는 **적대적 인공 호기심(adversarial artificial curiosity)** 내에서 두 신경망 간의 미니맥스 게임을 제안했고(No. 117\)7, 라르스 한센(Lars Hansen)과 피터 살라몬(Peter Salamon)은 **신경망 앙상블(neural-network ensembles)**에서의 오차 분산 감소를 이론적으로 정당화했다(No. 118).

## **1991**

**도메인:** MoE 루프 어텐션/LLM 기초  
1991년에는 2024–2027년 플래그십 모델들의 아키텍처를 결정짓는 세 가지 핵심 메커니즘이 정립되었다. 로버트 제이콥스(Robert Jacobs), 마이클 조던, 스티븐 나울란(Steven Nowlan), 제프리 힌턴은 *Neural Computation*에 논문 *"Adaptive Mixtures of Local Experts"* (**최초의 MoE**, No. 119\)156를 발표했다. 제곱 오차의 평균화를 게이팅 네트워크 ![](images/image185.png)가 지배하는 가우시안 혼합의 로그 가능도 최대화로 대체함으로써:  
![](images/image186.png)  
저자들은 해당 예제에 대해 가장 큰 사후 책임도를 갖는 전문가가 주로 기울기를 전달받기 때문에, 입력 공간의 서로 다른 영역에서 전문가 ![](images/image187.png)들의 경쟁적 전문화가 이루어짐을 달성했다.  
같은 1991년 6월 제프 호크라이터(Sepp Hochreiter)는 위르겐 슈미트후버의 지도 아래 디플롬 학위논문(No. 120\)7을 방어하며, 야코비안들의 곱 ![](images/image188.png)을 통해 심층 및 순환 신경망에서의 **기울기 소실 및 폭발(vanishing and exploding of gradients)**에 대한 최초의 엄밀한 분석을 제시했다. 그리고 1991년 봄 슈미트후버는 **고속 가중치 프로그래머(Fast Weight Programmers)** 아키텍처(No. 121; 학술지 게재 1992년\)7를 제안했는데, 여기서 느린 네트워크가 고속 가중치 행렬 ![](images/image189.png)의 가산적 덮어쓰기와 판독 ![](images/image190.png)을 위한 키(key) 및 값(value) 벡터를 동적으로 생성하며, 이 구조는 정규화되지 않은 선형 자기 어텐션과 수학적으로 동형이다22. 이 해는 마크 크레이머(Mark Kramer)의 5층 비선형 오토인코더(No. 122\)와 헤르츠(Hertz), 크로(Krogh), 파머(Palmer)의 신경망 통계역학 고전 교과서(No. 123)로 마무리되었다.

## **1992**

**도메인:** 최적화 루프 기초  
1992년 로널드 윌리엄스는 *Machine Learning*에 분산 감소를 위해 기준선 ![](images/image191.png)을 뺀 **REINFORCE** 정책 기울기 추정량(No. 124)을 발표했다:  
![](images/image192.png)  
이는 PPO 및 GRPO 기법에 의한 추론 언어 모델 최적화의 직접적인 토대가 되었다53. 동시에 위르겐 슈미트후버는 *Neural Computation*에 **신경 히스토리 압축기(neural history compressor)** (No. 125\)22를 도입했는데, 이는 예측 불가능한("놀라운") 토큰만을 상위 계층으로 전달하는 RNN의 계층적 자기지도 사전학습을 수행한 뒤, 깊은 교사 네트워크를 소형 학생 네트워크로 압축("증류")하는 방식이다7. 보리스 폴략(Boris Polyak)과 아나톨리 유디츠키(Anatoli Juditsky)는 **SGD 가중치 궤적 평균화(averaging the SGD weight trajectory)** ![](images/image193.png)의 점근적 최적성을 증명했고(No. 126\) — 이는 DINO, JEPA, 확산 모델의 EMA 타겟의 이론적 기반이며; 안데르스 크로(Anders Krogh)와 존 헤르츠(John Hertz)는 가중치 감쇠(**Weight Decay**, No. 127)에 의한 정규화를 정당화했으며; 보저, 귀용(Guyon), 바프니크(Vapnik)는 COLT에서 초평면 마진과 커널 트릭을 결합했다(No. 128).

## **1993**

**도메인:** 인코더 기초 최적화  
1993년 제인 브롬리(Jane Bromley), 이자벨 귀용(Isabelle Guyon), 얀 르쿤과 공저자들은 NIPS에서 **샴 신경망(Siamese Networks)** (No. 129)을 발표했다: 가중치를 공유하는 두 개의 동일한 합성곱 타워가 입력 쌍을 코사인 유사도의 공통 계량 공간으로 사상하며, 이는 모든 현대 대조 인코더(CLIP, SigLIP, 밀집 검색)의 근간이 되는 패러다임이다. COLT 학술대회에서 제프리 힌턴과 드류 반 캠프(Drew van Camp)는 변분 자유 에너지 ![](images/image194.png)의 최소화를 통한 가중치의 최소 서술 길이 원리(**신경망에서의 변분 베이지안 추론(variational Bayesian inference in neural networks)**, No. 130)를 정식화하여 ELBO 범함수를 선취했다. 같은 해 앤드루 배런(Andrew Barron)은 유계 푸리에 스펙트럼 노름을 가진 함수에 대해 2층 신경망의 근사율 ![](images/image195.png)이 공간의 차원 ![](images/image104.png)과 무관함을 증명했고(No. 131), 바박 하시비(Babak Hassibi)와 데이비드 스토크(David Stork)는 헤시안 가지치기를 완전 비대각 **OBS(Optimal Brain Surgeon)** (No. 132\)로 일반화했는데, 이는 현대 LLM 가중치 양자화기(GPTQ)의 수학적 토대이다.

## **1994**

**도메인:** 루프 MoE 최적화  
1994년 요슈아 벤지오(Yoshua Bengio), 파트리스 시마르(Patrice Simard), 파올로 프라스코니(Paolo Frasconi)는 *IEEE Transactions on Neural Networks*에 엄밀한 정리 *"Learning Long-Term Dependencies with Gradient Descent is Difficult"* (No. 133)를 발표하여 비선형 동역학 시스템의 근본적 충돌을 증명했다: 쌍곡 어트랙터에 비트를 잡음에 강건하게 저장하려면 야코비안 고유값 ![](images/image196.png)이 필요하며, 이는 필연적으로 시간에 따른 오차 기울기의 지수적 감쇠를 유발한다. 같은 해 마이클 조던과 로버트 제이콥스는 전문가 혼합을 빠른 EM 학습이 가능한 트리 구조의 **계층적 전문가 혼합(hierarchical mixture of experts, HME)** (No. 134)으로 일반화했고, 바락 펄머터(Barak Pearlmutter)는 2차 도함수 행렬을 저장하지 않고 ![](images/image198.png) 연산 만에 정확한 헤시안-벡터 곱셈을 수행하는 미분 연산자 ![](images/image197.png)를 유도했으며(No. 135), 사이먼 헤이킨(Simon Haykin)의 기초 강좌 *"Neural Networks: A Comprehensive Foundation"* 초판(No. 136)이 출간되었다.

## **1995**

**도메인:** 기초 확산 인코더  
1995년 5월 제프리 힌턴, 피터 다얀(Peter Dayan), 브렌던 프레이(Brendan Frey), 래드포드 닐(Radford Neal)은 *Science*에 **헬름홀츠 머신(Helmholtz machine)** 아키텍처와 2단계 **Wake–Sleep** 알고리즘(No. 137)을 발표하여, 유향 생성 모델 ![](images/image199.png)을 빠른 인식 추론 네트워크 ![](images/image200.png)와 쌍으로 결합했으며 — 이는 변분 오토인코더의 직접적인 구조적 전신이다. 앤서니 벨(Anthony Bell)과 테렌스 세이노스키는 비선형 출력의 엔트로피를 최대화하는 블라인드 신호 분리 알고리즘 **InfoMax ICA** (No. 138)를 개발했고; 코리나 코르테스(Corinna Cortes)와 블라디미르 바프니크는 소프트 마진 분류기 **서포트 벡터 네트워크(Support-Vector Networks)** (No. 139\)149를 도입했으며; 얀 르쿤과 요슈아 벤지오는 음성 및 영상을 위한 1D/2D 합성곱 아키텍처를 체계화했고(No. 140); 크리스토퍼 비숍(Christopher Bishop)은 손실 함수와 정규화의 베이지안 및 확률론적 해석을 확립한 고전 단행본 *"Neural Networks for Pattern Recognition"* (Oxford University Press, No. 141\)88을 출간했다.

## **1996**

**도메인:** 인코더 기초 루프  
1996년 6월 브루노 올스하우젠(Bruno Olshausen)과 데이비드 필드(David Field)는 *Nature* 저널(*"Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images"*, No. 142)에서 과완전 사전과 ![](images/image137.png)\-희소성 페널티 ![](images/image201.png)를 사용하여 자연 영상의 제곱 복원 오차를 최소화하면 국소화된 방향성 가버 웨이블릿이 자발적으로 형성됨을 보였으며 — 이는 희소 코딩과 현대 LLM 해석 가능성을 위한 희소 오토인코더(SAE) 모두의 수학적 기반이다. 같은 해 래드포드 닐은 단행본 *"Bayesian Learning for Neural Networks"* (No. 143\)에서 무한 너비(![](images/image202.png))로 무작위 초기화된 신경망이 **가우시안 프로세스(NNGP)**로 수렴함을 증명했고, 크리스토프 골러(Christoph Goller)와 안드레아스 퀴흘러(Andreas Küchler)는 비순환 그래프 및 구문 트리를 통한 역전파를 도입했으며(No. 144), 브라이언 리플리(Brian Ripley)의 저서 *"Pattern Recognition and Neural Networks"* (No. 145)가 출간되었다.

## **1997**

**도메인:** 루프 메모리 최적화  
1997년 11월 제프 호크라이터와 위르겐 슈미트후버는 *Neural Computation*에 **장단기 메모리(Long Short-Term Memory, LSTM)** 아키텍처(No. 146\)7를 발표했다. 기울기 소실을 극복하기 위해 저자들은 수축하는 비선형 상태 변환을 시간에 따른 단위 야코비안을 갖는 선형 **상수 오차 캐러셀(Constant Error Carousel, CEC)** ![](images/image203.png)로 대체하고, 곱셈적 입력 게이트(![](images/image204.png))와 출력 게이트(![](images/image205.png))로 쓰기와 읽기를 보호했다:  
![](images/image206.png)  
같은 1997년 마이크 슈스터(Mike Schuster)와 쿨딥 팔리왈(Kuldip Paliwal)은 *IEEE TSP*에 순방향 및 역방향 시간 펼침을 결합하여 완전한 문맥 인코딩을 수행하는 **양방향 순환 신경망(bidirectional recurrent networks, BiRNN)** (No. 147)을 발표했고; 호크라이터와 슈미트후버는 일반화 성능 향상을 위해 헤시안 곡률이 낮은 **평탄한 최솟값(Flat Minima)**을 찾는 기준을 도입했으며(No. 148); 요아브 프로인트(Yoav Freund)와 로버트 샤피어(Robert Schapire)는 가중 부스팅 알고리즘 **AdaBoost** (No. 149)를 발표했다.

## **1998**

**도메인:** 인코더 최적화 기초  
1998년 11월 얀 르쿤, 레온 보투(Léon Bottou), 요슈아 벤지오, 패트릭 해프너(Patrick Haffner)는 *Proceedings of the IEEE*에 기념비적 논문 *"Gradient-Based Learning Applied to Document Recognition"* (No. 150)을 발표하여, 기준이 되는 7층 합성곱 신경망 **LeNet-5** (MNIST 데이터셋 오차율 0.8%)와 사전 분할 없이 다중 문자 문서를 읽기 위해 전역적으로 학습 가능한 **그래프 트랜스포머 네트워크(graph transformer networks, GTN)**를 정립했으며, 여기에 활성화 스케일링과 초기화에 관한 실용적 지침서 *"Efficient BackProp"* (No. 151)을 보완했다. 동시에 아마리 슌이치(Shun'ichi Amari)는 *Neural Computation*에 피셔 정보 행렬 ![](images/image208.png)의 리만 계량에서의 **자연 경사(Natural Gradient)** ![](images/image207.png) (No. 152\)159를 유도했는데 — 이는 2차 알고리즘 K-FAC, Shampoo, SOAP 및 PPO의 신뢰 영역의 매개변수화 불변 토대이다160. 같은 해 리처드 서튼과 앤드루 바토의 강화학습 고전 단행본(No. 153\)152과 블라디미르 바프니크의 *"Statistical Learning Theory"* (No. 154\)99가 출간되었다.

## **1999**

**도메인:** 루프 메모리 기초  
초기화 마커가 없는 연속 스트림에서 1997년 초기 LSTM의 선형 메모리 셀 ![](images/image209.png)은 끝없이 포화되었다. 펠릭스 거스(Felix Gers), 위르겐 슈미트후버, 프레드 커민스(Fred Cummins)는 ICANN 1999 학술대회에서(No. 155\)155 셀이 오래된 상태를 동적으로 지울 수 있게 하는 곱셈적 **망각 게이트(Forget Gate)** ![](images/image210.png)를 도입하여 이 문제를 해결했다. 놀랍게도, 2024–2025년 선형 DeltaNet에서 **Gated DeltaNet** 및 **KDA**로의 전환은 행렬 메모리 앞에 입력 의존적 감쇠 인자 ![](images/image211.png)를 도입하는 정확히 동일한 수학적 아이디어를 재현한 것이다24. 같은 해 대니얼 리(Daniel Lee)와 세바스찬 승(Sebastian Seung)은 *Nature*에 **비음수 행렬 분해(non-negative matrix factorization, NMF)** (No. 156)를 발표하여 ![](images/image212.png)일 때 특징 간의 상호 차감을 금지하면 해석 가능한 가산적 성분이 추출됨을 보였으며(이 원리는 2025년 DeepSeek **mHC** 아키텍처의 비음수 투영 ![](images/image213.png)으로 이어졌다2), 닝 첸(Ning Qian)은 경사 하강법에서의 모멘텀에 대한 정확한 스펙트럼 분석을 제시했다(No. 157).

## **2000**

**도메인:** 루프 메모리 기초  
2000년 거스, 슈미트후버, 커민스는 *Neural Computation*에 **망각 게이트가 있는 LSTM**의 완전판 논문을 게재했으며(No. 158\), 시간 간격의 정밀한 계수를 위해 셀 상태 ![](images/image214.png)에서 게이트로 직접 연결되는 **핍홀 연결(Peephole Connections)**을 추가했다(No. 159):  
![](images/image215.png)  
NIPS 2000 학술대회에서 샤를 뒤가(Charles Dugas), 요슈아 벤지오와 공저자들은 로지스틱 시그모이드의 부정적분이자 현대 SSM(Mamba-1/2/3)과 델타 네트워크에서 이산화 단계 ![](images/image217.png)의 표준 매개변수화 함수로 쓰이는 매끄러운 강양수 활성화 함수 **Softplus** ![](images/image216.png) (No. 160\)161을 도입했다24. 동시에 *Science* 저널에는 데이터 다양체의 비선형 펼침을 위한 기하학적 알고리즘인 테넨바움(Tenenbaum) 등의 **Isomap** (No. 161\)과 로웨이스(Roweis) 및 사울(Saul)의 **LLE** (No. 162)가 실렸다.

## **2001**

**도메인:** 루프 인코더 기초  
2001년 헤르베르트 예거(Herbert Jaeger)는 **에코 상태 네트워크(Echo State Networks, ESN)**에 관한 보고서(No. 163)에서 리저버 컴퓨팅 개념을 제시했다: 스펙트럼 반지름 ![](images/image218.png)을 갖는 크고 고정된 순환 리저버가 입력 이력을 고차원 상태 ![](images/image219.png)로 비선형 투영하며, 그 위에서 BPTT 없이 선형 회귀만으로 출력 판독 행렬만 학습된다. ICML 2001 학술대회에서 존 래퍼티(John Lafferty), 앤드루 맥칼럼(Andrew McCallum), 페르난도 페레이라(Fernando Pereira)는 전체 출력 시퀀스의 확률 ![](images/image220.png)을 전역적으로 정규화하여 국소 정규화 마르코프 모델의 레이블 편향을 제거한 **조건부 무작위장(Conditional Random Fields, CRF)** (No. 164)을 도입했다. 같은 해 해스티(Hastie), 팁시라니(Tibshirani), 프리드먼(Friedman)의 기념비적 통계학 단행본 *"The Elements of Statistical Learning"* 초판(No. 165)이 출간되었다.
## **2002**

**도메인:** Diffusion Foundations Loops  
2002년 제프리 힌턴(Geoffrey Hinton)은 *Neural Computation*에 **대조 발산(contrastive divergence, ![](images/image2.png)\-step Contrastive Divergence, CD\-![](images/image2.png))** 알고리즘(No. 166\)142을 발표하여 에너지 기반 모델(energy-based model)과 RBM의 학습을 획기적으로 가속화했다. 마르코프 연쇄가 평형 모델링 밀도에 수렴할 때까지 길게 기다리는 대신, 실제 데이터 벡터에서 출발해 단 ![](images/image221.png)번의 깁스 샘플링(Gibbs sampling) 단계만으로 기울기의 음의 단계(negative phase)를 근사한 것이다. 볼프강 마스(Wolfgang Maass), 토마스 나치슐레거(Thomas Natschläger), 헨리 마크람(Henry Markram)은 저수지 네트워크(reservoir network)의 스파이킹 아날로그인 **액체 상태 머신(liquid state machines, LSM)**(No. 167)을 제시했고, 마이클 콜린스(Michael Collins)는 EMNLP에서 퍼셉트론과 노비코프(Novikoff) 정리를 비터비 디코딩(Viterbi decoding)을 사용하는 구조적 시퀀스 예측 과제로 일반화했으며(No. 168), 로난 콜로베르(Ronan Collobert), 사미 벤지오(Samy Bengio), 조니 마리에토즈(Johnny Mariéthoz)는 현대 PyTorch의 시조가 된 오픈 모듈형 C++ 라이브러리 **Torch**(No. 169)를 공개했다.

## **2003**

**도메인:** Foundations Attention/LLM Encoder  
2003년 요슈아 벤지오(Yoshua Bengio), 레장 뒤샤름(Réjean Ducharme), 파스칼 뱅상(Pascal Vincent), 크리스티안 조뱅(Christian Jauvin)은 *JMLR*에 논문 *"A Neural Probabilistic Language Model"*(No. 170)을 발표하여, ![](images/image53.png)\-gram의 이산적 빈도 카운트를 학습 가능한 **밀집 단어 임베딩(dense word embeddings)** 행렬 ![](images/image222.png)와 선행 토큰들의 연결 윈도우 ![](images/image223.png) 위에 놓인 매끄러운 퍼셉트론으로 대체했다:  
![](images/image224.png)  
임베딩과 은닉층의 공동 학습은 말뭉치에 문자 그대로 등장한 적이 없는 의미적으로 가까운 단어 조합에도 확률 질량을 전이시켰으며, 이는 현대 LLM으로 이어지는 직접적인 길을 열었다. 같은 해 파트리스 시마르(Patrice Simard), 데이브 슈타인크라우스(Dave Steinkraus), 존 플랫(John Platt)은 ICDAR에서 데이터의 탄성 왜곡(elastic distortion)을 도입하고 단순한 합성곱 관행을 표준화했으며(MNIST 오류율 0.4%, No. 171), 데이비드 맥케이(David MacKay)는 기본 저작 *"Information Theory, Inference, and Learning Algorithms"*(No. 172)를 출간했다.

## **2004**

**도메인:** Optimization Foundations  
2004년 오경수(Kyoung-Su Oh)와 정기철(Keechul Jung)은 *Pattern Recognition*에 논문 *"GPU Implementation of Neural Networks"*(No. 173)을 발표하여, 최초로 완전 연결 신경망의 행렬 곱셈을 그래픽 카드(ATI Radeon 9700 Pro)의 픽셀 셰이더 파이프라인으로 재구성해 중앙 처리 장치 대비 **20× 속도 향상**을 달성했다7. ICML 2004 학회에서 앤드류 응(Andrew Ng)은 지수적으로 많은 잡음 특징(noise features)이 존재할 때 ![](images/image137.png)\-정규화의 표본 복잡도(sample complexity)가 오직 로그 스케일 ![](images/image225.png)로만 증가하는 반면, ![](images/image226.png)\-페널티를 사용하는 회전 불변(rotationally invariant) 기법에서는 선형 ![](images/image227.png)으로 증가함을 엄밀히 증명했다(No. 174). NIPS에서는 막스 웰링(Max Welling), 미할 로젠-즈비(Michal Rosen-Zvi), 제프리 힌턴이 RBM 아키텍처를 지수족(exponential family)의 연속 분포로 확장했다(**Exponential Family Harmoniums**, No. 175\)162.

## **2005**

**도메인:** Diffusion STT Encoder Foundations  
2005년 아포 휘베리넨(Aapo Hyvärinen)은 *JMLR*에 **스코어 매칭(Score Matching)** 기법(No. 176\)161을 발표했다. 이 기법은 데이터 벡터 ![](images/image230.png)에 대한 로그 밀도 기울기의 불일치를 최소화함으로써(부분 적분을 통해 미지의 ![](images/image231.png)을 제거) 분배 함수(partition function) ![](images/image229.png)를 계산하지 않고도 정규화되지 않은 에너지 기반 밀도 ![](images/image228.png)를 학습할 수 있게 했다:  
![](images/image232.png)  
같은 해 알렉스 그레이브스(Alex Graves)와 위르겐 슈미트후버(Jürgen Schmidhuber)는 음성의 음소 분류를 위해 게이트 LSTM에 시간 축 양방향 전개(**BiLSTM**)와 게이트 전반을 관통하는 완전 역전파를 결합했다(No. 177). 수미트 초프라(Sumit Chopra), 라이아 하드셀(Raia Hadsell), 얀 르쿤(Yann LeCun)은 CVPR에서 메트릭 손실 함수 **Contrastive Loss**(No. 178)를 도입했고, 마르코 고리(Marco Gori), 가브리엘레 몬파르디니(Gabriele Monfardini), 프랑코 스카르셀리(Franco Scarselli)는 **그래프 신경망(graph neural networks, GNN)**의 최초 정식화를 제안했으며(No. 179), 프레데리크 모랭(Frederic Morin)과 요슈아 벤지오는 단어들의 이진 트리 위에 구축한 **계층적 Softmax(hierarchical Softmax)**를 통해 언어 모델 출력층의 연산을 ![](images/image233.png)에서 ![](images/image234.png)로 가속화했다(No. 180).

## **2006**

**도메인:** STT Foundations Encoder  
ICML 2006 학회에서 알렉스 그레이브스, 산티아고 페르난데스(Santiago Fernández), 파우스티노 고메즈(Faustino Gomez), 위르겐 슈미트후버는 **CTC(Connectionist Temporal Classification)** 메커니즘(No. 181)을 발표하여 음성 및 필기체 인식을 프레임 단위 음소 레이블링의 필요성으로부터 해방시켰다. 알파벳에 빈 기호 ![](images/image235.png) (blank)를 확장하고 반복과 blank를 축소하는 연산자 ![](images/image236.png)를 도입함으로써, CTC는 ![](images/image238.png) 시간 복잡도의 순방향–역방향 동적 계획법으로 길이 ![](images/image6.png)의 모든 허용 가능한 정렬 경로에 대해 합산하여 목표 전사(target transcription) ![](images/image237.png)의 정확한 확률을 계산한다:  
![](images/image239.png)  
동시에 제프리 힌턴, 사이먼 오신데로(Simon Osindero), 이화이 테(Yee-Whye Teh)는 RBM 스택으로부터의 **심층 신뢰망(Deep Belief Nets)** 층별 사전 학습을 발표했고(No. 182\)142, 힌턴과 루슬란 살라후트디노프(Ruslan Salakhutdinov)는 *Science* 저널에서 역전파 미세 조정을 동반한 심층 오토인코더의 비선형 데이터 압축을 입증하여(No. 183) 심층 신경망을 과학계의 관심 중심으로 되돌려 놓았다. 이 해는 얀 르쿤과 공저자들의 에너지 기반 모델에 관한 기초 서베이 논문(No. 184\)과 크리스토퍼 비숍(Christopher Bishop)의 고전 교과서 *"Pattern Recognition and Machine Learning"*(No. 185\)164으로 마무리되었다.

## **2007**

**도메인:** Foundations Optimization Encoder  
2007년 요슈아 벤지오, 파스칼 람블랭(Pascal Lamblin), 단 포포비치(Dan Popovici), 위고 라로셸(Hugo Larochelle)은 NIPS에서(*"Greedy Layer-Wise Training of Deep Networks"*, No. 186\)163 결정론적 오토인코더의 탐욕적 층별 사전 학습(greedy layer-wise pretraining)이 확률적 RBM만큼이나 성공적으로 심층 신경망을 초기화함을 보였다. 같은 학회에서 레옹 보투(Léon Bottou)와 올리비에 부스케(Olivier Bousquet)는 논문 *"The Tradeoffs of Large Scale Learning"*(No. 187)을 발표해, 대규모 표본 환경의 고정된 연산 시간 예산 하에서 단순한 1차 확률적 경사 하강법(SGD)이 무거운 2차 최적화 기법들보다 기대 일반화 위험(expected generalization risk)을 점근적으로 더 효율적으로 최소화함을 증명했다. 안드리 므니흐(Andriy Mnih)와 제프리 힌턴은 **Log-Bilinear Language Model**(No. 188)을 도입했고, 루슬란 살라후트디노프, 안드리 므니흐, 제프리 힌턴은 Netflix Prize에서 행렬 분해 스타일의 추천 필터링에 RBM을 적용했다(No. 189).

## **2008**

**도메인:** Encoder Diffusion Attention/LLM  
ICML 2008 학회에서 파스칼 뱅상, 위고 라로셸, 요슈아 벤지오, 피에르-앙투안 망자골(Pierre-Antoine Manzagol)은 **잡음 제거 오토인코더(Denoising Autoencoders, DAE)**(No. 190\)161를 발표했다. 입력 벡터는 성분의 무작위 0 치환(마스킹) 또는 가우시안 잡음 ![](images/image240.png)에 의해 의도적으로 훼손되며, 신경망은 잡음이 섞인 점을 깨끗한 데이터의 다양체(manifold) ![](images/image241.png) 위로 다시 투영하도록 학습된다165. 항등 복원을 잡음 제거로 대체한 이 단순한 발상은 마스크드 언어 모델링(BERT, LLaDA)과 확산 스코어 매칭(diffusion score matching) 양쪽을 잇는 직접적인 개념적 다리가 되었다. 같은 ICML에서 로난 콜로베르와 제이슨 웨스턴(Jason Weston)은 Wikipedia로 사전 학습된 단어 임베딩을 갖춘 단일 합성곱 아키텍처를 학습시켜 수작업 특징 공학 없이 6가지 NLP 과제를 공동으로 해결했고(No. 191), 라우런스 판 데르 마턴(Laurens van der Maaten)과 제프리 힌턴은 *JMLR*에 다양체 시각화 알고리즘 **t-SNE**(No. 192)를 발표했다.

## **2009**

**도메인:** Encoder Optimization Foundations  
2009년에는 현대 딥러닝의 스케일링을 준비한 세 가지 사건이 동시에 일어났다. 자 덩(Jia Deng), 페이페이 리(Fei-Fei Li)와 공저자들은 CVPR에서 계층적 말뭉치 **ImageNet**(1,400만 장 이상의 레이블된 이미지, No. 193\)167을 발표했다. 라자트 라이나(Rajat Raina), 아난드 마드하반(Anand Madhavan), 앤드류 응은 ICML에서 **CUDA GPU**의 프로그래밍 가능한 코어를 이용해 1억 개 파라미터 규모의 심층 신경망을 학습시켜 멀티코어 CPU 대비 **70× 속도 향상**을 달성했다(No. 194). 또한 요슈아 벤지오, 제롬 루라두르(Jérôme Louradour), 로난 콜로베르, 제이슨 웨스턴은 학습 예제의 난이도와 길이를 점진적으로 높여가는 **커리큘럼 학습(Curriculum Learning)**(No. 195\)을 정식화했는데, 이는 모든 현대 LLM과 비디오 생성기에서 긴 문맥과 고해상도를 위한 점진적 학습의 필수 단계가 되었다59. 같은 해 살라후트디노프와 힌턴은 양방향 층간 연결을 갖는 **심층 볼츠만 머신(deep Boltzmann machines, DBM)**을 고안했고(No. 196), 프랑코 스카르셀리 등은 *IEEE TNN*에서 **GNN** 그래프 네트워크의 수학적 수렴성을 확립했다(No. 197).

## **2010**

**도메인:** Foundations Optimization Loops  
2010년에는 층별 사전 학습 없이 심층 순전파 신경망을 처음부터 학습시키는 데 가로막혀 있던 주요 장애물들이 제거되었다. 사비에 글로로(Xavier Glorot)와 요슈아 벤지오는 AISTATS 학회(No. 198\)에서 순전파 시 신호의 분산과 역전파 시 기울기의 분산을 동시에 보존하기 위해 층 가중치를 **Glorot (Xavier Initialization)** 분산으로 초기화해야 함을 보였다:  
![](images/image242.png)  
ICML 2010 학회에서 비노드 나이르(Vinod Nair)와 제프리 힌턴은 논문 *"Rectified Linear Units Improve Restricted Boltzmann Machines"*(No. 199)을 발표해, 양의 반직선에서 도함수가 1인 구간별 선형 활성화 함수 **ReLU** ![](images/image243.png)를 폭넓게 실용화했다. 같은 해 토마시 미콜로프(Tomáš Mikolov)와 공저자들은 Interspeech에서 음성 인식을 위한 **순환 신경망 언어 모델(RNNLM)**(No. 200)을 발표했고, 미하엘 구트만(Michael Gutmann)과 아포 휘베리넨은 **잡음 대조 추정(noise-contrastive estimation, NCE)**(No. 201)을 도출했으며, 제임스 마텐스(James Martens)는 2차 최적화 기법인 **Hessian-Free** 방법으로 사전 학습 없이 심층 신경망을 학습시켰고(No. 202), 제임스 베르그스트라(James Bergstra)와 벤지오 연구 그룹의 기호 텐서 GPU 자동 미분 컴파일러 **Theano**(No. 203)가 등장했다.

## **2011**

**도메인:** Optimization Diffusion Foundations STT  
2011년 존 두치(John Duchi), 엘라드 하잔(Elad Hazan), 요람 싱어(Yoram Singer)는 *JMLR*에 각 좌표의 보폭을 과거 기울기 제곱의 누적합의 제곱근 ![](images/image244.png)으로 정규화하는 적응형 최적화 기법 **AdaGrad**(No. 204\)168를 발표했으며, 이는 심층 신경망을 위한 적응형 최적화 방법론 전체 계보의 시발점이 되었다.  
2011년 여름 파스칼 뱅상은 *Neural Computation*에 기초 이론 논문 *"A Connection Between Score Matching and Denoising Autoencoders"*(**Denoising Score Matching, DSM**, No. 205\)161를 발표했다. 뱅상은 가우시안 잡음 ![](images/image245.png)을 억제하도록 오토인코더를 학습시키는 것이 *야코비안의 2차 도함수를 계산하지 않고도* 파르젠 평활 밀도(Parzen-smoothed density) ![](images/image246.png)의 스코어 함수를 추정하는 것과 동치임을 엄밀히 증명했다166:  
![](images/image247.png)  
![](images/image248.png)임을 고려하면, 이 공식은 모든 연속 확산 모델(NCSN, DDPM, Score SDE)의 직접적인 수학적 핵심이다142. 같은 해 글로로, 보르드(Bordes), 벤지오는 심층 ReLU 신경망의 희소성을 정당화했고(No. 206), 막스 웰링과 이화이 테는 **SGLD**에서 확률적 기울기를 랑주뱅 동역학(Langevin dynamics)과 결합했으며(No. 207), 프랑크 자이데(Frank Seide), 강 리(Gang Li), 둥 위(Dong Yu)는 **CD-DNN-HMM** 하이브리드로 산업용 대화체 음성 인식에서 돌파구를 열었고(No. 208), 콜로베르 등은 *JMLR*에 종합 논문 *"Natural Language Processing (Almost) from Scratch"*(No. 209)를 발표했다.

## **2012**

**도메인:** Encoder STT Optimization Loops  
2012년 12월 알렉스 크리제프스키(Alex Krizhevsky), 일리야 수츠케버(Ilya Sutskever), 제프리 힌턴은 NIPS에서 8개 층의 합성곱 신경망 **AlexNet**(No. 210\)96을 발표하여 ImageNet ILSVRC-2012의 Top-5 오류율을 26.2%에서 **15.3%**(Top-1 정확도 63.3%)로 낮추었다. AlexNet의 성공은 6,000만 개의 파라미터, ![](images/image249.png) 대비 수렴을 6× 가속한 **ReLU** 비선형성, 특징 공적응(feature co-adaptation)을 억제하기 위한 뉴런의 확률적 탈락 기법인 **Dropout**(Hinton et al., 2012, No. 212\), 그리고 2대의 NVIDIA GTX 580 그래픽 카드에서의 모델 병렬 학습을 결합한 결과였다167.  
같은 시기인 2012년 11월, 알렉스 그레이브스는 **RNN-Transducer (RNN-T)** 아키텍처(No. 211)를 발표했다. 이는 음향 인코더 ![](images/image250.png)와 자기회귀 텍스트 예측 네트워크 ![](images/image251.png)를 2차원 격자 ![](images/image253.png) 위에서의 주변화(marginalization)를 수행하는 결합 **Joiner** 네트워크 ![](images/image252.png)로 통합함으로써 CTC 출력의 조건부 독립 가정을 제거했으며, 현대의 TDT에 이르기까지 모든 스트리밍 음성 인식 시스템의 표준이 되었다170. 같은 해 힌턴의 이동 제곱평균제곱근 보폭 스케일링 **RMSProp**과 매튜 자일러(Matthew Zeiler)의 무차원 기법 **Adadelta**(No. 213), 제프 딘(Jeff Dean) 등의 분산 클러스터 프레임워크 **DistBelief**(No. 214), 단 치레샨(Dan Cireşan)·우엘리 마이어(Ueli Meier)·위르겐 슈미트후버의 교통 표지판 인식에서 최초의 초인적 정확도를 기록한 GPU-CNN 앙상블(No. 215\)155, 그리고 베르그스트라와 벤지오의 무작위 하이퍼파라미터 탐색 효율성 증명(No. 216)이 등장했다.

## **2013**

**도메인:** Encoder Diffusion Foundations Optimization  
2013년 12월 디데릭 킹마(Diederik Kingma)와 막스 웰링은 가능도의 변분 하한(**ELBO**)을 최대화하는 **변분 오토인코더(Variational Autoencoder, VAE)**(*"Auto-Encoding Variational Bayes"*, No. 217; 독립적으로 다닐로 레젠데(Danilo Rezende), 샤키르 모하메드(Shakir Mohamed), 단 비어스트라(Daan Wierstra), No. 218)를 발표했다:  
![](images/image254.png)  
저자들이 도입한 **재매개변수화 트릭(reparameterization trick)** ![](images/image255.png)은 무작위성을 외부 잡음으로 옮겨 일반적인 역전파만으로 임의의 심층 확률적 인코더를 학습할 수 있게 했으며, 바로 이 압축된 VAE 공간이 오늘날 이미지, 비디오, 장문 음성 생성용 모든 플래그십 모델의 잠재 기저(latent substrate)를 이룬다74.  
이와 병행하여 Google의 토마시 미콜로프와 공저자들은 대조 학습 아키텍처 **Word2Vec**(Skip-Gram 및 부정 샘플링을 적용한 CBOW, No. 219)을 발표하여 선형적 의미 구조를 지닌 단어 벡터 표현의 학습을 수십억 단어 규모의 말뭉치로 확장했다. 민 린(Min Lin), 창 천(Qiang Chen), 수이청 얀(Shuicheng Yan)은 **Network in Network**에서 점별 1×1 합성곱과 전역 평균 풀링(global average pooling)을 도입했고(No. 220), 이언 굿펠로우(Ian Goodfellow) 등은 **Maxout** 활성화 함수를 제안했으며(No. 221), 볼로디미르 므니흐(Volodymyr Mnih)와 DeepMind 팀은 Atari 게임에서 합성곱 신경망을 Q-러닝 및 경험 버퍼와 결합한 **DQN**을 선보였고(No. 222), 앤드류 색스(Andrew Saxe), 제임스 맥클렐랜드(James McClelland), 수리야 강굴리(Surya Ganguli)는 심층 신경망의 **직교 초기화(orthogonal initialization)** 하에서 야코비안의 특이값이 보존됨을 증명했으며(No. 223\)175, 리 존슨(Rie Johnson)과 통 장(Tong Zhang)은 기울기 분산 감소 기법 **SVRG**(No. 224)를 도입했다.

## **2014**

**도메인:** Attention/LLM Loops Diffusion Encoder Optimization  
2014년에는 미분 가능한 소프트 어텐션, 생성적 적대 신경망, 그리고 현대 딥러닝의 주력 최적화 기법이 탄생했다. 입력 구문을 단일 고정 LSTM 벡터로 압축했던 일리야 수츠케버, 오리올 비냘스(Oriol Vinyals), 쿠옥 레(Quoc Le)의 **Seq2Seq** 모델(No. 225)에 이어, 드미트리 바다나우(Dzmitry Bahdanau), 조경현(Kyunghyun Cho), 요슈아 벤지오(*"Neural Machine Translation by Jointly Learning to Align and Translate"*, No. 226\)는 고정 벡터의 정보 병목을 제거하여 디코더가 매 단계 ![](images/image256.png)마다 인코더의 모든 은닉 상태 ![](images/image257.png)에 동적으로 가중치를 부여할 수 있도록 했다(**가법 어텐션(additive attention)**):  
![](images/image258.png)  
같은 해 조경현 등은 게이트 순환 셀을 두 개의 게이트로 단순화한 **GRU**(![](images/image259.png), No. 227)를 제시했고, 알렉스 그레이브스, 그렉 웨인(Greg Wayne), 이보 다니헬카(Ivo Danihelka)는 **뉴럴 튜링 머신(Neural Turing Machine, NTM)**(No. 228)에서 신경망에 미분 가능한 외부 행렬 메모리를 장착했다. NIPS 2014에서 이언 굿펠로우와 공저자들은 생성자와 판별자의 미니맥스 게임인 **GAN**(![](images/image260.png), No. 229)을 정식화했으며, 12월에는 디데릭 킹마와 지미 바(Jimmy Ba)가 기울기의 1차 및 2차 모멘트의 지수 이동 추정치와 영 편향(zero bias) 보정을 결합한 **Adam** 최적화 기법(No. 230)을 발표했다. 컴퓨터 비전과 임베딩 분야에서는 시모니안(Simonyan)과 지서만(Zisserman)의 좁은 3×3 커널 캐스케이드인 **VGG**(No. 231\)176, 세게디(Szegedy) 등의 다중 스케일 **GoogLeNet / Inception** 블록(No. 232), 페닝턴(Pennington) 등의 단어 동시 출현 행렬 분해 **GloVe**(No. 233), **적대적 섭동(adversarial perturbations, FGSM)**의 선형적 본질에 관한 굿펠로우 등의 연구(No. 234\), 그리고 양칭 자(Yangqing Jia)의 **Caffe** 라이브러리(No. 235)가 등장했다.

## **2015**

**도메인:** Foundations Diffusion Encoder Optimization STT  
2015년에는 신경망 깊이 열화(depth degradation)의 장벽이 극복되었고, 동시에 열역학적 확산이 정식화되었다. 루페시 스리바스타바(Rupesh Srivastava), 클라우스 그레프(Klaus Greff), 위르겐 슈미트후버의 게이트 고속도로 구조인 **Highway Networks**(![](images/image261.png), No. 236\)7를 발전시켜, 카이밍 허(Kaiming He), 샹위 장(Xiangyu Zhang), 사오칭 런(Shaoqing Ren), 젠 순(Jian Sun)은 **ResNet-152**(No. 237; ReLU용 **Kaiming Init** 초기화 ![](images/image262.png)와 함께, No. 238\)61에서 신호 전달을 순수 항등 덧셈으로 단순화했다:  
![](images/image263.png)  
야코비안의 가산 항 ![](images/image264.png)는 수백 개 층을 관통해도 소실되지 않는 기울기 흐름을 보장했으며, 앙상블 오류율 3.57%로 ILSVRC-2015 우승을 이끌었다34.  
같은 해 세르게이 이오페(Sergey Ioffe)와 크리스티안 세게디는 **배치 정규화(Batch Normalization)**(No. 239\)178를 도입했고, 올라프 로네베르거(Olaf Ronneberger), 필리프 피셔(Philipp Fischer), 토마스 브록스(Thomas Brox)는 공간 특징 맵의 스킵 전달(skip-passing)을 갖춘 대칭형 합성곱 인코더–디코더 아키텍처 **U-Net**(No. 240\)179을 창안했으며, 야샤 솔-딕스타인(Jascha Sohl-Dickstein), 에릭 와이스(Eric Weiss), 니루 마헤스와라나탄(Niru Maheswaranathan), 수리야 강굴리는 ICML 2015에 선구적 논문 *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"*(No. 241)을 발표하여 확산 잡음 추가의 순방향 마르코프 연쇄 ![](images/image265.png)와 생성적 복원의 학습 가능한 역방향 연쇄 ![](images/image266.png)를 도입했다. 이 해에는 또한 힌턴, 비냘스, 딘의 온도 기반 **지식 증류(knowledge distillation)**(No. 242), 마텐스와 그로세(Grosse)의 피셔 근사 **K-FAC**(No. 243), 루옹(Luong)의 스칼라 어텐션(No. 244), 찬(Chan) 등의 종단간 음성 아키텍처 **LAS**(No. 245\) 및 아모데이(Amodei) 등의 **DeepSpeech 2**(No. 246), 센리히(Sennrich) 등의 서브워드 분할 **BPE**(No. 247\), 그리고 **TensorFlow** 프레임워크의 오픈 소스 공개(No. 248)가 더해졌다.

## **2016**

**도메인:** TTS Loops Foundations Optimization Encoder  
2016년에는 토큰별 정규화, 적응형 순환 루프, 자기회귀 오디오 합성의 메커니즘들이 형태를 갖추었다. 지미 바, 제이미 키로스(Jamie Kiros), 제프리 힌턴은 배치 크기와 무관하게 각 개별 토큰의 특징 벡터를 정규화하는 **층 정규화(Layer Normalization, LayerNorm)**(No. 249)를 제안했고, 카이밍 허 등은 정규화를 잔차 분기 내부로 옮기면(**Pre-LN ResNet**: ![](images/image267.png), No. 250\) 1000개 이상의 층 깊이에서도 순수 항등 간선(identity trunk)이 보존됨을 증명했다61. 알렉스 그레이브스는 시그모이드 정지 게이트(ponder cost)의 제어 하에 신경망이 각 토큰에 대해 가변적이고 학습 가능한 횟수의 내부 반복을 수행하도록 하는 **적응형 연산 시간(Adaptive Computation Time, ACT)** 메커니즘(No. 251\)41을 도입했으며, 이는 Universal Transformer, Ouro, Huginn의 적응형 깊이의 직접적인 토대가 되었다41. 댄 헨드릭스(Dan Hendrycks)와 케빈 김펠(Kevin Gimpel)은 매끄러운 확률적 비선형 함수 **GELU** ![](images/image268.png)(No. 252)를 제안했다.  
음성 합성 분야에서는 아론 판 덴 오르트(Aäron van den Oord)와 DeepMind 팀이 지수적으로 증가하는 팽창률(dilation) ![](images/image269.png)과 게이트 비선형성 ![](images/image270.png)을 갖춘 인과적 팽창 1D 합성곱 스택인 **WaveNet**(No. 253\)을 발표해 최초로 파형 합성을 자연스러운 목소리에 가깝게 끌어올렸다. 같은 해 로랑 딘(Laurent Dinh), 야샤 솔-딕스타인, 사미 벤지오는 가역 정규화 흐름(invertible normalizing flows) **RealNVP**(No. 254)를 만들었고, 에릭 장(Eric Jang) 등은 미분 가능한 범주형 완화 기법인 **Gumbel-Softmax**(No. 255\)54를 도출했으며, 토마스 키프(Thomas Kipf)와 막스 웰링은 스펙트럼 기반 **그래프 합성곱 신경망(GCN)**(No. 256)을 정식화했고, 가오 황(Gao Huang) 등은 **DenseNet**(No. 257\)180을 발표했으며, 일리야 로쉴로프(Ilya Loshchilov)와 프랑크 후터(Frank Hutter)는 코사인 학습률 스케줄 **SGDR / Cosine Annealing**(No. 258)을 도입했고, 굿펠로우·벤지오·쿠르빌(Courville)의 고전 교과서 *"Deep Learning"*(MIT Press, No. 259\)8이 출간되었다.

## **2017**

**도메인:** Attention/LLM MoE TTS Encoder Optimization  
2017년 6월 아시시 바스와니(Ashish Vaswani), 노암 샤지어(Noam Shazeer), 니키 파르마르(Niki Parmar), 야코프 우슈코라이트(Jakob Uszkoreit), 리온 존스(Llion Jones), 에이단 고메즈(Aidan Gomez), 우카시 카이저(Łukasz Kaiser), 일리야 폴로수힌(Illia Polosukhin)은 논문 *"Attention Is All You Need"*(No. 260\)182을 발표하여, 순환 연쇄와 합성곱을 스케일드 닷 프로덕트 멀티헤드 자기 어텐션(**Multi-Head Attention, MHA**) 기반의 **Transformer** 아키텍처로 대체했다:  
![](images/image271.png)  
인자 ![](images/image272.png)는 softmax 이전 로짓의 분산을 안정화하고, 시퀀스의 임의의 두 위치 간 신호 경로 길이는 ![](images/image59.png)으로 단축되며, 학습 시 모든 ![](images/image6.png)개 토큰에 걸친 완전 병렬 처리는 이차 복잡도 ![](images/image273.png)를 대가로 GPU 텐서 곱셈에 이상적으로 매핑된다.  
같은 해인 2017년에는 현대의 멀티모달 및 희소 시스템의 모습을 형성한 다섯 편의 연구가 추가로 등장했다. 노암 샤지어와 공저자들은 ICLR에서 **Sparsely-Gated Mixture-of-Experts**(No. 261\)184를 발표하여 보조 전문가 부하 균형 페널티를 동반한 희소 라우팅 ![](images/image274.png)을 통해 언어 모델을 1,370억 개 파라미터 규모로 확장했다. 아론 판 덴 오르트, 오리올 비냘스, 코라이 카부크추오글루(Koray Kavukcuoglu)는 **VQ-VAE**(No. 262)를 창안하여 Straight-Through Estimator를 이용한 종단간 기울기 추정과 함께 잠재 공간을 이산 코드북으로 벡터 양자화하는 기법을 도입했으며, 이는 현대의 모든 신경망 오디오 코덱의 기본 메커니즘이 되었다. 위쉬안 왕(Yuxuan Wang) 등(**Tacotron**, No. 263\)과 조나단 션(Jonathan Shen) 등(**Tacotron 2**, No. 264\)은 "텍스트 ![](images/image275.png) 멜 스펙트로그램 ![](images/image275.png) 신경망 보코더"로 이어지는 종단간 음성 합성을 구축했다. 최적화 분야에서는 일리야 로쉴로프와 프랑크 후터가 **AdamW**(![](images/image276.png), No. 265)에서 가중치 감쇠(weight decay)를 적응형 2차 모멘트로부터 분리했고, 존 슐만(John Schulman) 등은 클리핑된 대리 정책 경사(clipped surrogate policy gradient) 기법 **PPO**(No. 266\)158를 만들었으며, 마르틴 아르조프스키(Martin Arjovsky), 수미트 친탈라(Soumith Chintala), 레옹 보투는 바서슈타인(Wasserstein) 메트릭을 적용한 **WGAN**(No. 267)으로 적대적 신경망을 안정화했다. 아키텍처 무기고에는 하워드(Howard) 등의 깊이별 분리 합성곱(depthwise-separable convolutions) **MobileNets**(No. 268), 후(Hu) 등의 채널 어텐션 **SENet**(No. 269), 라마찬드란(Ramachandran) 등의 활성화 함수 **Swish / SiLU** ![](images/image277.png)(No. 270\), 그리고 벨리치코비치(Veličković) 등의 그래프 어텐션 **GAT**(No. 271)가 추가되었다.
## **2018**

**도메인:** Encoder Attention/LLM Loops TTS Optimization  
2018년, 대규모 레이블 없는 말뭉치에 대한 트랜스포머 사전학습은 상호 보완적인 두 갈래로 나뉘었다. 매슈 피터스(Matthew Peters) 등의 **ELMo**(No. 272)가 제시한 문맥 기반 BiLSTM 표현에 이어, OpenAI의 알렉 래드퍼드(Alec Radford)와 공저자들은 자기회귀 인과 디코더 **GPT-1**(No. 273)을 발표했고, Google의 제이컵 데블린(Jacob Devlin), 밍웨이 창(Ming-Wei Chang), 켄턴 리(Kenton Lee), 크리스티나 투타노바(Kristina Toutanova)는 양쪽 문맥 전체로부터 무작위로 마스킹된 15%의 토큰을 복원하도록 학습된 심층 양방향 인코더 **BERT**(No. 274\)186(**마스크드 언어 모델링(Masked Language Modeling, MLM)**)를 개발했다.  
같은 시기에 모스타파 데가니(Mostafa Dehghani)와 공저자들은 깊이 방향 가중치 공유와 토큰별 ACT 중단(halting)을 적용한 최초의 루프형 트랜스포머 **Universal Transformer**(No. 275\)187를 소개하여, 가변 깊이에서의 계산 보편성을 증명하고 현대 Huginn 및 Ouro 모델의 직접적인 토대를 마련했다. 리키 첸(Ricky Chen), 율리아 루바노바(Yulia Rubanova), 제시 베텐코트(Jesse Bettencourt), 데이비드 듀브노(David Duvenaud)는 **Neural ODE**에서 잔차 네트워크의 연속 극한 ![](images/image278.png)으로 이행하며, 깊이 대비 ![](images/image59.png) 메모리에서 수반 방정식(adjoint-equation) 방법으로 학습을 수행했다(No. 276\)190. 같은 해 아론 반 덴 오르드(Aäron van den Oord), 야저 리(Yazhe Li), 오리올 비냘스(Oriol Vinyals)는 **CPC** 내에서 대조 범함수 **InfoNCE**를 정식화했고(No. 277\)191, 킹마(Kingma)와 다리왈(Dhariwal)은 가역 생성기 **Glow**(No. 278)를 개발했으며, 이는 라이언 프렝거(Ryan Prenger) 등에 의해 빠른 플로우 기반 음성 보코더 **WaveGlow**(No. 279)로 응용되었다. 유신 우(Yuxin Wu)와 카이밍 허(Kaiming He)는 **GroupNorm**(No. 280)을 도입했고, 최적화 분야에서는 샤지어(Shazeer)와 스턴(Stern)의 저랭크 **Adafactor**(No. 281\)192 및 굽타(Gupta), 코렌(Koren), 싱어(Singer)의 행렬 곡률 전처리기 **Shampoo**(No. 282\)160가 등장했다. 아서 자코(Arthur Jacot) 등은 **신경 탄젠트 커널(neural tangent kernel, NTK)** 영역을 기술했으며(No. 283), 타쿠 쿠도(Taku Kudo)와 존 리처드슨(John Richardson)은 **SentencePiece** 토크나이저를 공개했다(No. 284\)73.

## **2019**

**도메인:** Attention/LLM Loops TTS Diffusion Optimization  
2019년에는 현대 LLM 디코더와 그 분산 학습 인프라의 공학적 골격이 갖추어졌다. 알렉 래드퍼드(Alec Radford)와 공저자들은 **GPT-2**(1.5B 파라미터, No. 285\)1에서 **Pre-LN** 구조와 언어 연속 생성을 통한 제로샷(zero-shot) 과제 수행을 정립했다. 비아오 장(Biao Zhang)과 리코 센리히(Rico Sennrich)는 LayerNorm의 평균 중심화를 제거하고 제곱평균제곱근(root-mean-square) 진폭에 의한 스케일 불변 정규화만 남긴 **RMSNorm**(No. 286\)28을 제시했다:  
![](images/image279.png)  
이는 GPU에서의 정규화 속도를 높였고 2023–2026년 사실상 모든 오픈 아키텍처의 표준이 되었다196. 11월에는 노암 샤지어(Noam Shazeer)가 **Multi-Query Attention (MQA)**(No. 287\)49를 발표하며, KV 캐시를 읽을 때 HBM 메모리 대역폭으로 인해 발생하는 자기회귀 디코딩의 병목을 지적하고 모든 쿼리 헤드에 대해 공유 투영 ![](images/image39.png)을 제안했다.  
루프형 및 장문맥 모델 분야에서는 샤오지에 바이(Shaojie Bai), 지코 콜터(Zico Kolter), 블라들렌 콜툰(Vladlen Koltun)이 수치적 근 풀이기로 루프의 고정점 ![](images/image178.png)을 찾고 음함수 정리를 통해 ![](images/image59.png) 메모리에서 해석적으로 미분하는 **Deep Equilibrium Models (DEQ)**(No. 288)를 개발했다. 전중 란(Zhenzhong Lan) 등은 **ALBERT**(No. 289\)189에서 층 간 가중치의 종단 간 공유를 적용했고, 콜린 래펠(Colin Raffel) 등은 **T5**(No. 290\)72에 테이블 형태의 상대 어텐션 편향(relative attention bias)을 도입했으며, 즈항 다이(Zihang Dai) 등은 **Transformer-XL**(No. 291\)190에서 세그먼트 순환과 상대 위치를 결합했다. 음성 합성에서는 이 런(Yi Ren) 등이 명시적 음소 지속시간 조절기(**Length Regulator**, No. 292)를 갖춘 비자기회귀 트랜스포머 **FastSpeech**를 개발하여 안정성 손실 없이 멜 스펙트로그램 생성을 두 자릿수 배수만큼 가속했다. 양 송(Yang Song)과 스테파노 에르몬(Stefano Ermon)은 **NCSN**(No. 293)에서 다중 스케일 노이즈 격자 위에서의 스코어 기반 생성 모델링을 부활시켰다. 그해 말에는 탄(Tan)과 레(Le)의 CNN 복합 스케일링 기법 **EfficientNet**(No. 294\)178, 슈나이더(Schneider) 등의 자기지도 오디오 인코더 **wav2vec**(No. 295), NVIDIA의 층 내 텐서 병렬화 **Megatron-LM**(No. 296\)198, Microsoft DeepSpeed의 옵티마이저 상태 및 가중치 샤딩 기법 **ZeRO**(No. 297\)73, 그리고 애덤 파스케(Adam Paszke) 등의 **PyTorch** 기준 논문(No. 298)이 한 해를 마무리했다.

## **2020**

**도메인:** Attention/LLM Diffusion Encoder STT TTS Loops/SSM  
2020년에는 언어 모델, 확산 기반 생성, 컴퓨터 비전, 음성 기술이 한꺼번에 변혁을 맞았다. 제러드 카플란(Jared Kaplan)과 공저자들은 파라미터 수, 데이터, FLOPs 예산의 함수로서 언어 모델 손실의 멱법칙 **스케일링 법칙(scaling laws)** ![](images/image280.png)(No. 299\)4을 확립했고, 톰 브라운(Tom Brown)과 OpenAI 팀은 이를 창발적 인컨텍스트 학습(in-context learning)을 갖춘 1,750억 파라미터의 **GPT-3**(No. 300)로 구현했다. 노암 샤지어(Noam Shazeer)는 현대 LLM에서 기존의 2층 MLP를 대체한 게이트 기반 완전연결 블록 계열 **SwiGLU** ![](images/image281.png)(No. 301\)199를 도입했고, 앙겔로스 카타로풀로스(Angelos Katharopoulos) 등은 **Linear Attention**(No. 302\)25에서 양수 특징 커널 ![](images/image282.png)을 통해 어텐션을 분해하여 선형 트랜스포머와 복잡도 ![](images/image284.png)의 행렬 메모리 ![](images/image283.png)를 갖는 RNN 사이의 쌍대성을 보였다.  
생성 모델 분야에서는 조너선 호(Jonathan Ho), 아제이 제인(Ajay Jain), 피터 아빌(Pieter Abbeel)이 역 마르코프 체인의 변분 학습을 추가된 가우시안 노이즈 ![](images/image285.png) 예측으로 환원한 **DDPM**(No. 303\)37을 발표했고, 지아밍 송(Jiaming Song), 천린 멍(Chenlin Meng), 스테파노 에르몬(Stefano Ermon)은 **DDIM**(No. 304\)5의 결정론적 비마르코프 가속 샘플링 궤적을 구축했으며, 양 송(Yang Song) 등은 확산과 스코어 추정을 연속 확률 미분방정식(**Score SDE**)과 결정론적 **Probability Flow ODE**(No. 305\)5로 통합했다. 컴퓨터 비전에서는 알렉세이 도소비츠키(Alexey Dosovitskiy), 루카스 바이어(Lucas Beyer) 등이 합성곱 없이 이미지를 16×16 패치로 분할한 순수 패치 트랜스포머 **ViT**(ViT-H/14 기준 ImageNet Top-1 88.55%, No. 306\)73를 발표했으며, 이와 함께 대조 자기지도 학습의 돌파구인 **SimCLR**(No. 311\)202, **MoCo**(No. 312\), 그리고 부정 샘플이 필요 없는 **BYOL**(No. 313)이 등장했다.  
오디오 처리에서는 현대 음성 스택의 세 가지 핵심 구성 요소가 나타났다: 안몰 굴라티(Anmol Gulati) 등의 합성곱-트랜스포머 하이브리드 **Conformer**(Macaron-FFN \+ MHSA \+ DepthwiseConv 구조로 LibriSpeech test-clean / test-other에서 **1.9% / 3.9% WER** 달성, No. 307\)203, 알렉세이 바예프스키(Alexei Baevski) 등의 자기지도 양자화 원시 파형 인코더 **wav2vec 2.0**(No. 308\)191, 그리고 공정일(Jungil Kong) 등의 다주기 생성적 적대 보코더 **HiFi-GAN**(No. 309\)206이다. 마지막으로, 앨버트 구(Albert Gu), 트리 다오(Tri Dao)와 공저자들은 연속 신호 이력의 직교 다항식 투영 연산자인 **HiPPO**(No. 310\)62(S4와 Mamba의 이론적 토대)를 도출했고, 패트릭 루이스(Patrick Lewis) 등은 **RAG** 아키텍처(No. 314)를 고안했으며, 드미트리 레피킨(Dmitry Lepikhin) 등은 **GShard** 시스템에서 MoE를 6,000억(600B) 파라미터까지 확장했다(No. 315\)27.

## **2021**

**도메인:** Attention/LLM MoE Encoder Loops/SSM TTS Diffusion Optimization  
2021년에는 상대 위치 인코딩, 저랭크 적응, 구조화 상태 공간, 잠재 확산의 표준들이 정립되었다. 젠린 수(Jianlin Su)와 공저자들은 **RoFormer**(No. 316\)72에서 기하급수적 주파수 스펙트럼 ![](images/image286.png)을 갖는 복소평면 직교 회전 행렬을 쿼리 및 키 좌표 쌍에 곱하는 **회전 위치 임베딩(rotary position embedding, RoPE)**을 도입했다:  
![](images/image287.png)  
오피르 프레스(Ofir Press) 등은 선형 어텐션 위치 페널티인 **ALiBi**(No. 317)를 제안했고, 윌리엄 페더스(William Fedus), 배럿 조프(Barret Zoph), 노암 샤지어(Noam Shazeer)는 1조 6천억(1.6-trillion) 파라미터의 **Switch Transformer**(No. 318)에서 MoE를 **Top-1** 라우팅으로 단순화했으며, 에드워드 후(Edward Hu) 등은 사전학습된 행렬 ![](images/image288.png)을 동결하고 랭크 ![](images/image290.png)의 저랭크 업데이트 ![](images/image289.png)만 추론 지연 없이 학습하는 **LoRA** 기법(No. 319\)210을 개발했다.  
멀티모달 및 시각 인코더 중에서는 알렉 래드퍼드(Alec Radford) 등이 **CLIP**(No. 320\)212에서 4억(400M) 쌍의 데이터로 이미지와 텍스트 공간을 정렬했고, 카이밍 허(Kaiming He) 등은 비대칭 마스킹 패치 오토인코더 **MAE**(패치의 75% 마스킹, No. 321)를 만들었으며, 마틸드 카롱(Mathilde Caron) 등은 레이블 없는 비전 트랜스포머 자기증류 기법 **DINO**(No. 322\)213을 발견했고, 제 리우(Ze Liu) 등은 **Swin Transformer**(No. 323)에서 계층적 이동 윈도우를 도입했다. 긴 시퀀스 모델링에서는 앨버트 구(Albert Gu), 카란 고엘(Karan Goel), 크리스토퍼 레(Christopher Ré)가 **S4 (Structured State Spaces)**(No. 324\)62를 발표했다: HiPPO 행렬을 정규 행렬과 저랭크 행렬의 합(**NPLR**: ![](images/image291.png))으로 분해함으로써 길이 ![](images/image10.png)의 합성곱 커널 계산을 ![](images/image292.png) 시간의 코시 커널(Cauchy kernel)과 FFT로 축소하여, Long Range Arena에서 길이 16,384의 Path-X 과제를 최초로 해결했다(평균 점수 86.09)216. 이와 병행하여 이마놀 슐라그(Imanol Schlag), 이리에 카즈키(Kazuki Irie), 위르겐 슈미트후버(Jürgen Schmidhuber)는 ICML 2021에서 선형 트랜스포머에 덮어쓰기 델타 규칙을 도입했고(**Fast Weight Programmers**, No. 325\)157, 이는 DeltaNet의 직접적인 이론적 원천이 되었다.  
음성 및 생성 영역에서는 김재현(Jaehyeon Kim), 공정일(Jungil Kong), 손주희(Juhee Son)가 변분 추론, 정규화 플로우(normalizing flows), 적대적 파형 합성을 결합한 **VITS**(No. 326\)217를 발표했고, 닐 제기도르(Neil Zeghidour) 등은 **잔차 벡터 양자화(residual vector quantization, RVQ)**를 적용한 최초의 종단 간 신경망 오디오 코덱 **SoundStream**(No. 327\)47을 개발했다. 웨이닝 쉬(Wei-Ning Hsu) 등은 마스크드 음성 인코더 **HuBERT**(No. 328\)191를 제시했고, 프라풀라 다리왈(Prafulla Dhariwal)과 알렉스 니콜(Alex Nichol)은 **ADM**(No. 329\)219에서 이미지 품질 면에서 확산 모델이 GAN보다 우수함을 입증했으며, 제이컵 오스틴(Jacob Austin) 등은 흡수 토큰 \[MASK\]을 사용하는 이산 확산 모델 **D3PM**(No. 330\)35을 정식화했다. 그리고 12월에는 로빈 롬바흐(Robin Rombach), 안드레아스 블라트만(Andreas Blattmann), 도미니크 로렌츠(Dominik Lorenz), 패트릭 에세르(Patrick Esser), 비외른 오머(Björn Ommer)가 텍스트 교차 어텐션(cross-attention)을 갖춘 지각 오토인코더(perceptual autoencoder)의 압축 공간으로 확산을 옮긴 **Latent Diffusion Models (LDM / Stable Diffusion)**(No. 331\)179를 선보였다.

## **2022**

**도메인:** Attention/LLM Optimization Diffusion STT TTS  
2022년에는 하드웨어 인지 메모리 알고리즘, 연산 최적 스케일링 법칙, 직선 ODE 플로우가 거대 모델의 경제성을 바꾸어 놓았다. 트리 다오(Tri Dao), 다니엘 푸(Daniel Fu), 스테파노 에르몬(Stefano Ermon), 아트리 루드라(Atri Rudra), 크리스토퍼 레(Christopher Ré)는 **FlashAttention**(No. 332\)199을 발표했다: 행렬 ![](images/image293.png)을 고속 온칩 GPU 메모리 **SRAM** 내의 블록으로 분할하고 (밀라코프와 기멜셰인, No. 333에서 유래한) **online softmax**로 정확한 블록별 재스케일링을 적용함으로써:  
![](images/image294.png)  
저자들은 행렬 ![](images/image295.png)을 전역 HBM 메모리에 기록하지 않고도 수학적으로 정확한 어텐션을 계산해 메모리 소비를 ![](images/image296.png)로 줄였다223. 조던 호프만(Jordan Hoffmann) 등은 **Chinchilla**(No. 334\)224에서 고정된 FLOPs 예산 하에서 최적의 학습 체제는 파라미터 수와 학습 토큰 수의 비례적 확장을 요구함(![](images/image297.png))을 보였고, 그레그 양(Greg Yang), 에드워드 후(Edward Hu) 등은 작은 모델에서 거대 실행으로 하이퍼파라미터를 제로샷 전이할 수 있는 ![](images/image298.png)**P** 매개변수화를 도출했다(No. 335).  
생성 모델링에서는 조너선 호(Jonathan Ho)와 팀 살리만스(Tim Salimans)가 **classifier-free guidance (CFG)**(No. 336)를 도입했고, 테로 카라스(Tero Karras) 등은 **EDM**(No. 337\)37에서 노이즈 전처리와 2차 샘플러를 체계화했으며, 2022년 가을에는 싱차오 리우(Xingchao Liu), 청위에 공(Chengyue Gong), 창 리우(Qiang Liu)(**Rectified Flow**, No. 338), 야론 리프만(Yaron Lipman), 리키 첸(Ricky Chen) 등(**Flow Matching**, No. 339\), 마이클 알베르고(Michael Albergo)와 에릭 반덴-에인덴(Eric Vanden-Eijnden)(**Stochastic Interpolants**, No. 340\)이 선형 보간 ![](images/image299.png)을 따라 직선 ODE 속도 벡터장 ![](images/image71.png)을 학습하는 방식으로 생성을 전환하고 궤적 직선화 절차 **Reflow**5를 제시했다. 12월에는 윌리엄 피블스(William Peebles)와 사이닝 시에(Saining Xie)가 잠재 확산의 U-Net을 적응형 정규화 **adaLN-Zero**를 갖춘 확장 가능한 트랜스포머인 **Diffusion Transformer (DiT)**로 대체했다(ImageNet 256×256에서 FID 2.27, No. 341\)219. 오디오 및 사후 학습(post-training) 분야에서는 680,000시간의 약하게 레이블링된 데이터로 학습된 다국어 ASR 트랜스포머 **Whisper**(알렉 래드퍼드 등, No. 342\)229, 알렉상드르 데포세(Alexandre Défossez) 등의 오픈 24 kHz RVQ 코덱 **EnCodec**(No. 343\)231, 롱 오우양(Long Ouyang) 등의 3단계 인간 선호도 정렬 **InstructGPT (RLHF)**(No. 344), 제이슨 웨이(Jason Wei) 등의 **Chain-of-Thought** 추론 프롬프팅(No. 345\), 그리고 팀 데트머스(Tim Dettmers) 등의 블록 단위 양자화 8-bit 옵티마이저(No. 346\)169가 등장했다.

## **2023**

**도메인:** Attention/LLM MoE Loops/SSM Encoder Video STT TTS STS Optimization  
2023년에는 오픈 LLM 생태계에 효율적 디코딩의 표준이 자리 잡았고, 선형-순환 모델이 언어 과제에서 최초로 트랜스포머에 도전했다. 조슈아 에인슬리(Joshua Ainslie) 등은 ![](images/image13.png)개의 쿼리 헤드 사이에서 ![](images/image14.png)개 그룹의 키와 값을 공유하는 **Grouped-Query Attention (GQA)**(No. 347\)39를 도입했으며(투브롱 등의 **Llama 2 70B**에 채택, No. 348194), 우석 권(Woosuk Kwon) 등은 **vLLM** 엔진의 페이징 메커니즘 **PagedAttention**(No. 349\)232으로 KV 캐시 GPU 메모리 단편화를 제거했다. 트리 다오(Tri Dao)는 **FlashAttention-2**(No. 350\)198에서 워프 수준 병렬성을 최적화했고, 하오 리우(Hao Liu), 마테이 자하리아(Matei Zaharia), 피터 아빌(Pieter Abbeel)은 백만 토큰 문맥을 위해 가속기 링에 걸쳐 분산된 어텐션인 **Ring Attention**(No. 351\)132을 개발했다. Mistral AI 팀은 오픈 희소 전문가 혼합 모델 **Mixtral 8x7B**(Top-2 of 8, No. 352\)234를 공개했고, 라파엘 라파일로프(Rafael Rafailov) 등은 보상 모델 없는 정책 정렬의 닫힌 형태인 **Direct Preference Optimization (DPO)**(No. 353\)158를 도출했다:  
![](images/image300.png)  
같은 시기에 상수 추론 메모리 ![](images/image59.png)를 갖는 준이차(subquadratic) 아키텍처의 공세가 펼쳐졌다: 보 펑(Bo Peng) 등의 **RWKV-4**(No. 354\)236, 유타오 순(Yutao Sun) 등의 다중 스케일 보존 네트워크 **RetNet**(No. 355\)49, 그리고 12월 앨버트 구(Albert Gu)와 트리 다오(Tri Dao)의 **Mamba (S6)**(No. 356\)25가 그것이다. 상태 공간 파라미터 ![](images/image58.png)를 현재 입력 토큰의 함수(**Selective SSM**)로 만들고 SRAM에서 하드웨어 인지 병렬 결합 스캔(parallel associative scan)을 구현함으로써, Mamba는 선형 복잡도 ![](images/image296.png)에서 문맥의 내용 의존적 필터링 문제를 해결했다.  
비전, 텍스트 확산, 음성 분야에서는 아스란(Assran), 르쿤(LeCun) 등의 비생성적 잠재 이미지 예측기 **I-JEPA**(No. 357), 자이(Zhai) 등의 소프트맥스 없는 쌍별 시그모이드 대조 인코더 **SigLIP**(No. 358\)212, 오콰브(Oquab) 등의 시각 파운데이션 모델 **DINOv2**(No. 359\)176, 블라트만(Blattmann) 등의 비디오 생성기 **Stable Video Diffusion**(No. 360), 루(Lou), 멍(Meng), 에르몬(Ermon)의 확률비 추정 기반 이산 확산 모델 **SEDD**(No. 361\)57, 왕(Wang) 등의 3초 샘플 기반 제로샷 음성 합성용 최초 코덱 언어 모델 **VALL-E**(No. 362\)218, 쿠마르(Kumar) 등의 개선된 오디오 코덱 **DAC**(No. 363\)55, 장(Zhang) 등의 대화형 음성 모델 **SpeechGPT**(No. 364\)240, 레케시(Rekesh) 등의 80-ms 프레임으로 2.8× 가속된 인코더 **FastConformer**(No. 365\)171, 쉬(Xu), 마줌다르(Majumdar), 긴즈버그(Ginsburg)의 빈 프레임을 건너뛰는 트랜스듀서 **Token-and-Duration Transducer (TDT)**(No. 366\)79, 데트머스(Dettmers) 등의 4-bit 적응 기법 **QLoRA**(No. 367), 펑(Peng) 등의 RoPE 윈도우 확장 **YaRN**(No. 368\)30, 그리고 사이먼 프린스(Simon Prince)의 교과서 *"Understanding Deep Learning"*(MIT Press, No. 369\)8이 등장했다.

## **2024**

**도메인:** Attention/LLM MoE Loops/SSM Diffusion Video Encoder STT TTS STS Optimization

### **잠재 어텐션 MLA, 페널티 없는 MoE 균형화 및 양자화 사전학습**

2024년, DeepSeek-AI 연구소의 일련의 연구들은 어텐션과 전문가 라우팅의 아키텍처를 재검토했다. **DeepSeekMoE**(arXiv:2401.06066, No. 370\)29에서는 전문가들을 세분화된 특화 서브네트워크로 나누고, 항상 활성화되는 고립된 *공유 전문가(shared experts)*와 결합했다. 5월에는 **DeepSeek-V2**(arXiv:2405.04434, 전체 236B / 활성 파라미터 21B, No. 371\)50가 **Multi-Head Latent Attention (MLA)** 메커니즘을 도입했다:  
![](images/image301.png)  
추론 시 압축 해제 행렬 ![](images/image302.png)를 쿼리 및 출력 투영에 흡수함으로써, 128-헤드 MHA의 32,768개 요소 대신 층당 ![](images/image304.png)개 요소를 가진 압축 벡터 ![](images/image303.png)만 메모리에 저장하게 되어(층당 KV 캐시 98.24% 감소, 밀집 모델인 DeepSeek 67B 대비 전체 V2 모델 수준에서 93.3% 감소)50 큰 절감을 이루었다. 12월에는 **DeepSeek-V3**(arXiv:2412.19437, 전체 671B / 활성 파라미터 37B, 14.8T 토큰, No. 372\)29가 Top\-![](images/image306.png) 선택에서의 동적 편향 ![](images/image305.png)을 통한 **보조 손실 없는 전문가 부하 균형화(auxiliary-loss-free expert load balancing)**(왕 등의 Loss-Free Balancing 발전, No. 37327), 계단식 **Multi-Token Prediction (MTP)** 모듈(앞서 4월 Meta의 파비안 글뢰클레(Fabian Gloeckle) 등이 동기를 부여함, arXiv:2404.19737, No. 37464), 통신 중첩 파이프라인 **DualPipe**, 그리고 예비 연구 실행 및 절제 실험을 제외하고 시간당 \$2의 가정 단가 기준 약 \$5.576M에 해당하는 278.8만 H800 GPU-시간의 **FP8** 정밀도 안정 학습을 결합했다(MMLU 88.5%, MATH-500 90.2%)29. 앞선 2월에는 즈훙 샤오(Zhihong Shao) 등이 **DeepSeekMath**(arXiv:2402.03300, No. 375\)53에서 크리틱 없는(critic-free) 강화학습 알고리즘 **GRPO**를 발표했다. 이와 병행하여 슈밍 마(Shuming Ma) 등은 **BitNet b1.58**(arXiv:2402.17764, No. 376\)51에서 삼진 가중치 ![](images/image307.png)의 실현 가능성을 입증했고, 오픈 밀집 트랜스포머 계열은 **Llama 3.1 405B**(No. 377\)246와 **Qwen2.5**(No. 378\)247가 주도했다.

### **SSM 쌍대성, Gated DeltaNet, TTT 및 2세대 옵티마이저**

순환 시퀀스 모델의 축에서는 트리 다오(Tri Dao)와 앨버트 구(Albert Gu)가 **Mamba-2**(arXiv:2405.21060, No. 379\)32에서 스칼라 전이 ![](images/image308.png)를 갖는 선택적 SSM과 준분리가능(semiseparable) 선형 어텐션 ![](images/image309.png) 사이의 엄밀한 구조적 쌍대성(**SSD**)을 증명하여 SSM 학습을 Tensor Core의 행렬 블록 위로 옮겼다. 막시밀리안 벡(Maximilian Beck)과 제프 호흐라이터(Sepp Hochreiter)는 **xLSTM**(arXiv:2405.04517, No. 380\)183에서 지수 게이트와 공분산 행렬 메모리를 갖춘 LSTM인 **mLSTM**을 확장했고, 송린 양(Songlin Yang) 등은 청크별 하우스홀더 WY 표현(**DeltaNet**, No. 381248)을 통해 델타 규칙을 갖는 선형 트랜스포머를 병렬화한 데 이어 12월에는 얀 카우츠(Jan Kautz), 알리 하타미자데(Ali Hatamizadeh)와 함께 **Gated DeltaNet**(arXiv:2412.06464, No. 382\)157에서 델타 규칙을 Mamba-2의 적응형 감쇠와 결합했다:  
![](images/image310.png)  
같은 해 보 펑(Bo Peng) 등의 행렬-순환 **RWKV-5/6 (Eagle & Finch)**(No. 383\)249, 오페르 리버(Opher Lieber) 등의 Mamba–Transformer–MoE 하이브리드 **Jamba**(No. 384\)184, 데파 주(Defa Zhu) 등의 다중 레인 잔차 스트림 **Hyper-Connections (HC)**(arXiv:2409.19606, No. 385\)61, 그리고 은닉 상태 자체를 테스트 문맥에서 학습되는 2층 퍼셉트론으로 바꾼 유 순(Yu Sun), 카란 달랄(Karan Dalal) 등의 **Test-Time Training (TTT-Linear / TTT-MLP)** 층(arXiv:2407.04620, No. 386\)44이 등장했다. 하드웨어 및 수치 최적화 분야에서는 Hopper H100 칩을 위한 비동기 **FlashAttention-3**(FP16에서 740 TFLOPs/s, No. 387\)252, 니킬 비아스(Nikhil Vyas), 샴 카카데(Sham Kakade) 등의 전처리기 **SOAP**(arXiv:2409.11321, Shampoo 행렬의 고유기저에서 AdamW를 실행하여 대용량 배치 학습 시간을 35% 이상 단축, No. 388\)168, 그리고 켈러 조던(Keller Jordan)의 직교화 행렬 모멘텀 **Muon**(No. 389\)65이 발표되었다.

### **멀티모달 DiT, 비디오 VAE, REPA 및 Moshi의 전이중 대화**

이미지 및 비디오 생성에서는 **Stable Diffusion 3**(arXiv:2403.03206, No. 390\)174의 패트릭 에세르(Patrick Esser) 등과 **FLUX.1**(12B 파라미터, No. 391\)174의 Black Forest Labs 팀이 Rectified Flow를 결합한 이중 스트림 **MMDiT** 아키텍처를 확립했다. 합성곱 비디오 모델은 인과 3D-VAE(4×8×8 압축) 위의 시공간 3D-DiT로 대체되었다: 주오이 양(Zhuoyi Yang) 등의 **CogVideoX**(No. 392\)255, **Mochi 1**(No. 393\)254, 웨이졔 콩(Weijie Kong) 등이 MLLM 프롬프트 인코딩과 3D-RoPE를 적용한 130억 파라미터의 **HunyuanVideo**(arXiv:2412.03603, No. 394\)256, 그리고 1:192 Video-VAE 압축을 적용한 Lightricks의 초고속 **LTX-Video**(arXiv:2501.00103, No. 395\)258가 그 주인공이다. 시현 유(Sihyun Yu) 등은 잠재 패치를 DINOv2 특징과 정렬하여 확산 트랜스포머의 수렴을 **17.5×** 이상 가속했고(**REPA**, arXiv:2410.06940, ImageNet 256×256에서 FID 1.42, No. 396\)36, 수밤 사후(Subham Sahoo) 등은 **MDLM**(arXiv:2406.07524, No. 397\)222에서 마스크드 텍스트 확산의 연속 극한을 도출했으며, 아드리앵 바르드(Adrien Bardes) 등은 비디오 특징 예측 인코더 **V-JEPA**(arXiv:2404.08471, No. 398\)60를 발표했고, 벤저민 워너(Benjamin Warner) 등은 **ModernBERT**(arXiv:2412.13663, 1:2 비율의 전역 어텐션과 슬라이딩 윈도우 어텐션 교차, RoPE, GeGLU, unpadding, No. 399\)186에서 양방향 텍스트 및 코드 인코더를 8,192 토큰 윈도우로 업그레이드했다.  
음성 상호작용에서는 Kyutai 연구소의 알렉상드르 데포세(Alexandre Défossez) 등이 이론적 지연 시간 **160 ms**(실제 200 ms, 인간 발화의 평균 휴지 ~230 ms 대비)를 달성한 최초의 오픈 전이중(full-duplex) 음성 LLM **Moshi**와 스트리밍 신경망 코덱 **Mimi**(arXiv:2410.00037, No. 400\)26를 공개했다. Mimi 코덱은 WavLM 의미론을 첫 번째 코드북에 증류하여 24 kHz 파형을 **12.5 Hz**(80 ms 스텝) 속도로 각 2,048개 항목을 가진 8개의 RVQ 코드북(**1.1 kbit/s**)으로 압축하며, 7B Temporal Transformer와 소형 Depth Transformer로 구성된 계층 구조가 대화를 턴(turn)으로 나누지 않고 텍스트 "내적 독백"(Inner Monologue)과 두 개의 오디오 스트림을 병렬로 예측한다26. 2024년 스택에는 비자기회귀 인코더 **SenseVoice**(Whisper-Large보다 15× 빠름)와 합성기 **CosyVoice**(FunAudioLLM, No. 401\)263, 스트리밍 방식의 **F5-TTS**(No. 402\)264, 2단계 캐스케이드 방식의 **Fish-Speech**(No. 403\)265, 그리고 크리스토퍼와 휴 비숍(Christopher and Hugh Bishop)의 *"Deep Learning: Foundations and Concepts"*(Springer, No. 404\)266 및 세바스찬 라슈카(Sebastian Raschka)의 *"Build a Large Language Model (From Scratch)"*(Manning, No. 405\)267 같은 새로운 기초 교과서들이 더해졌다.
## **2025**

**도메인:** 어텐션/LLM MoE 루프/SSM 디퓨전 비디오 인코더 STT TTS STS 최적화

### **검증 가능한 추론 RL, 희소 어텐션, mHC 및 조 단위 파라미터 Muon 모델**

2025년 1월 발표된 **DeepSeek-R1**(arXiv:2501.12948, 2025년 9월 *Nature* 저널 게재, No. 406\)50은 **DeepSeek-R1-Zero** 실험에서 초기 SFT 단계 없이 검증 가능한 규칙 기반의 **GRPO** 강화학습을 순수하게 스케일링하는 것만으로도 긴 자기 검증(self-verification) 및 성찰(reflection) 사슬이 자발적으로 형성되어 AIME 2024 정확도가 15.6%에서 71.0%로 상승함을 보였으며, 전체 다단계 **DeepSeek-R1**은 **AIME 2024에서 Pass@1 79.8%**와 **MATH-500에서 97.3%**를 달성하고 1.5B–70B 밀집(dense) 모델로의 성공적인 추론 증류(distillation)를 이루어냈다269. 2월에는 Jingyang Yuan 등이 어텐션을 압축(compressed), 선택적(selective), 로컬 윈도우(local-window) 분기로 분할하여 디코딩 속도를 최대 11.6×까지 가속화한 **Native Sparse Attention (NSA)**(arXiv:2502.11089, ACL 2025 Best Paper, No. 407\)50를 발표했다76. 12월에는 고속(lightning) 인덱서와 ![](images/image311.png) 복잡도의 top\-![](images/image2.png) 토큰 선택을 갖춘 **DeepSeek Sparse Attention (DSA)** 메커니즘을 MLA에 내장한 **DeepSeek-V3.2**(arXiv:2512.02556, No. 408\)10(저자 보고에 따르면 고예산 V3.2-Speciale 변형은 IMO 2025 및 IOI 2025에서 금메달 수준 결과를 보임)10와, 잔차 스트림(residual stream)의 레인 혼합(lane-mixing) 행렬을 Sinkhorn–Knopp 알고리즘을 통해 이중 확률 행렬(doubly stochastic matrices)의 Birkhoff 다면체(Birkhoff polytope) 위로 투영하여(![](images/image55.png) 보장 및 ![](images/image312.png)에서 단 6.7%의 시간 오버헤드) 안정화한 Zhenda Xie, Shengding Hu 등의 **Manifold-Constrained Hyper-Connections (mHC)** 연구(arXiv:2512.24880, No. 409\)2가 등장했다2.  
이와 병행하여 Moonshot AI 팀은 행렬 옵티마이저 **Muon**의 확장성(arXiv:2502.16982, No. 410\)65을 입증했으며, 7월에는 **MuonClip** 조합(Newton–Schulz 반복 \+ 어텐션 최대 로짓 제약 **QK-Clip**)을 사용해 15.5조 개 토큰으로 단 한 번의 손실 스파이크(loss spike)도 없이 조 단위 파라미터의 에이전트 플래그십 **Kimi K2**(arXiv:2507.20534, 총 1.04T / 활성 파라미터 32.6B, 384개 전문가 중 8개 \+ 공유 전문가 1개, No. 411\)를 학습시켰고66, 10월에는 채널별 델타 감쇠(per-channel delta decay) **KDA**를 적용한 하이브리드 아키텍처 **Kimi Linear**(arXiv:2510.26692, 1M 컨텍스트에서 최대 6× 디코딩 가속, No. 412\)로 이를 보완했다278. 오픈 프론티어는 제어 가능한 추론(controllable-reasoning) 제품군 **Qwen3**(36T 토큰 학습, 최대 235B-A22B, arXiv:2505.09388, No. 413\)247, 네이티브 멀티모달 초기 융합(early-fusion) 모델 **Llama 4 Scout**(109B-A17B, 1,000만 토큰 컨텍스트) 및 **Llama 4 Maverick**(400B-A17B, No. 414\)280, 에이전트 모델 **GLM-4.5**(355B-A32B, arXiv:2508.06471, No. 415\)282, 그리고 NVFP4 형식의 Mamba-2 \+ GQA \+ MoE 하이브리드인 **NVIDIA Nemotron 3 Nano**(31.6B-A3.2B, 1M 컨텍스트, arXiv:2512.20848, No. 416\)13에 의해 확장되었다.

### **순환 깊이(Recurrent depth), 추론 시점 메모리, 디퓨전 LLM 및 MoE 비디오**

2025년 2월, Jonas Geiping, Tom Goldstein 등은 **Huginn-0125** 모델(3.5B 파라미터, 800B 토큰, arXiv:2502.05171, No. 417\)3에서 깊이 방향의 잠재 추론(latent reasoning)을 확장했다. 샌드위치 구조 ![](images/image313.png)는 무작위 초기화 ![](images/image314.png)와 입력 ![](images/image315.png)의 재주입(re-injection)을 통해 4개 레이어 코어를 최대 ![](images/image316.png)회 반복 실행하지만(실효 132개 레이어), 후속 프로빙 연구(Lu et al., arXiv:2507.02199)는 중간 은닉 반복 상태를 텍스트로 직접 해석하는 것의 모호성과 4T 토큰으로 학습된 모델들에 비해 상대적으로 적은 사실적 기억 보유량(MMLU 31.4%)을 지적했다187. 10월에는 Rui-Jie Zhu 등(ByteDance)이 7.7T 토큰으로 적응형 조기 종료(adaptive exit)를 갖춘 완전 루프(fully looped) 모델 **Ouro-1.4B 및 Ouro-2.6B**(arXiv:2510.25741, No. 418\)77를 학습시켰으며, 여기서 2.6B 모델은 ![](images/image317.png)에서 MATH-500 90.8%에 도달해 다단계 지식 결합(multi-step composition of knowledge) 덕분에 최대 12B 밀집 모델과 대등한 성능을 보였고, 한편 Boheng Wu 등은 **Parallel Loop Transformer (PLT)**(arXiv:2510.24824, No. 419\)33에서 파이프라인 스케줄링 **Cross-Loop Parallelism**을 통해 루프의 순차적 지연 페널티를 제거했다. 같은 시기 Ali Behrouz 등은 추론 시점에 모멘텀이 포함된 그래디언트로 업데이트되는 장기 신경 메모리(long-term neural memory) **Titans**(arXiv:2501.00663, No. 420\)288를 개발했고, Tianyuan Zhang 등은 **LaCT**(arXiv:2505.23884, No. 421\)289에서 청크 단위 고속 가중치(fast-weight) 학습을 1M 토큰까지 확장했으며, Maximilian Beck과 Sepp Hochreiter는 **xLSTM 7B**(arXiv:2503.13427, No. 422\)183를, Bo Peng 등은 동적 저랭크(low-rank) 상태 진화를 갖춘 **RWKV-7 "Goose"**(arXiv:2503.14456, No. 423\)236를 공개했다.  
이산 텍스트 디퓨전(discrete text diffusion) 분야에서는 가중 ![](images/image318.png) ELBO 손실 함수로 처음부터 학습한 Shen Nie 등의 **LLaDA-8B**(및 MoE 변형 7B-A1B, arXiv:2502.09992, No. 424\)35, H100에서 **1,109 tokens/s**의 병렬 생성 속도를 보이는 Inception Labs의 상용 제품군 **Mercury Coder**(arXiv:2506.17298, No. 425\)58, 그리고 Jiacheng Ye 등의 **Dream 7B**(arXiv:2508.15487, No. 426\)294가 등장했다. 비디오 생성 분야에서는 Alibaba 팀이 Apache 2.0 라이선스로 **Wan 2.1**(arXiv:2503.20314, No. 427\)과 **Wan 2.2**(No. 428\) 모델을 오픈소스로 공개했는데, 이는 **2-전문가 시간적 MoE 디노이저(two-expert temporal MoE denoiser)**를 적용한 최초의 비디오 디퓨전 아키텍처다(총 27B / 활성 14B 파라미터로, 스텝당 비용 증가 없이 SNR 임계값에 따라 거친 구조 전문가와 미세 디테일 전문가 간을 전환하며, 단일 RTX 4090용 4×16×16 VAE 압축을 적용한 소형 **TI2V-5B** 모델도 포함됨\)172. 또한 **HunyuanVideo 1.5**(8.3B 파라미터, 스텝 증류 모드에서 RTX 4090 기준 렌더링 75초, arXiv:2511.18870, No. 429\)297, 인컨텍스트(in-context) 편집기이자 320억 파라미터 생성기인 **FLUX.1 Kontext / FLUX.2**(Mistral-3 24B \+ 128채널 VAE, No. 430\)174, 다국어 인코더 **SigLIP 2**(arXiv:2502.14786, ViT-g/16 기준 ImageNet 제로샷 85.0%, No. 431\)239, 로봇 계획 기능을 갖춘 비디오 월드 모델 **V-JEPA 2**(arXiv:2506.09985, No. 432\)59, 그리고 장기간 학습 중에도 밀집 세그멘테이션 맵을 보존하기 위해 **Gram Anchoring** 메커니즘을 도입한 70억 파라미터 시각 인코더 **DINOv3**(arXiv:2508.10104, ADE20k 55.9 mIoU, No. 433\)301도 출시되었다.  
오디오 스택에서는 Alibaba가 옴니모달 모델 **Qwen2.5-Omni**(arXiv:2503.20215, No. 434\)와 **Qwen3-Omni**(arXiv:2509.17765, 텍스트 MMLU 성능 저하 없이 **Thinker–Talker MoE** 아키텍처 \+ 2,000만 시간 오디오로 학습된 12.5 Hz **AuT** 인코더 \+ 즉각적 인과 디코더 Code2Wav, No. 435\)303을 발표했다. 이와 함께 1,300억 파라미터의 **Step-Audio**(arXiv:2502.11946, No. 436\)306, 스트리밍 모델 **LLaMA-Omni2**(arXiv:2505.02625, No. 437\)308, FSQ 양자화를 적용한 음성 합성기 **CosyVoice 3**(arXiv:2505.17589, No. 438\)46, 로컬 오픈 모델 **Kokoro-82M**, **Orpheus-3B** 및 **Chatterbox**311, 연속 ![](images/image319.png)\-VAE 기반 90분 대화 생성기 **Microsoft VibeVoice**(arXiv:2508.19205, No. 439\)173, Kyutai의 연속 오디오 LM(arXiv:2509.06926, No. 440\)315, 오디오 LLM **Mistral Voxtral**(arXiv:2507.13264, No. 441\)316, 초고속 **NVIDIA Canary-1B-v2 및 Parakeet-TDT-0.6B-v3**(arXiv:2509.14128, 3,332.7 RTFx, No. 442\)229, 그리고 **GigaAM-v3**317이 등장했다.

## **2026**

**도메인:** 어텐션/LLM MoE 루프/SSM 디퓨전 비디오 인코더 STT TTS STS 최적화

### **초희소(Ultra-sparse) 플래그십, 깊이 방향 어텐션(AttnRes) 및 전역 KV-캐시 절감**

2026년 11월까지 오픈 아키텍처들은(132개 모델을 다룬 Sebastian Raschka의 *LLM Architecture Gallery* 및 그의 단행본 *"Build a Reasoning Model (From Scratch)"*, 2026년 6월, No. 445에서 체계화됨\)1 토큰당 3–6% 수준의 초희소 가중치 활성화와 하이브리드 어텐션 압축으로 이동했다. **DeepSeek V4 Pro** 모델(2026년 8월 0813 릴리스, MIT 라이선스)은 MoE를 **총 1.6조 파라미터, 토큰당 약 49B 활성 파라미터(약 3.06%)** 및 1M 토큰 윈도우 규모로 확장했으며(Muon 옵티마이저로 32T 초과 토큰 학습): **Compressed Sparse Attention (CSA)**과 **Heavily Compressed Attention (HCA)**의 결합으로 1M 컨텍스트에서 연산량을 V3.2 수준의 27% FLOPs로, KV-캐시 메모리를 10%로 절감했다(공개 리뷰 및 릴리스 자료에 따르면 LiveCodeBench 93–94%, GPQA Diamond 90% 초과, DeepSWE 62.7점을 기록함)31.  
시각-에이전트 모델 **Kimi K2.5**(arXiv:2602.02276)에 이어 Moonshot AI 팀은 잔차 스트림의 균일 누적을 이전 레이어들에 대한 깊이 축(depth axis) 방향의 학습 가능한 블록 소프트맥스 어텐션으로 대체하는 **Attention Residuals (AttnRes)** 기법(arXiv:2603.15031)을 공개했으며, 2026년 7월에는 당시 최대 규모인 2.8조 파라미터 플래그십 **Kimi K3**(arXiv:2607.24653, 활성 파라미터 104B — 라우팅 전문가 896개 중 16개 \+ 공유 전문가 2개, 1M 윈도우, 네이티브 MXFP4 체크포인트, No. 443\)4를 오픈소스로 공개했다. Kimi K3는 선형 **KDA** 레이어(밀집 Tensor Core 행렬 커널의 BF16 동적 범위 내에 들어오도록 하한이 제한된 시그모이드 로그 감쇠 적용)와 **위치 인코딩이 전혀 없는(NoPE) 전역 Gated MLA 레이어**를 3:1로 교차 배치하며, 업-프로젝션(up-projection) 전에 RMSNorm 레이어를 둔 **Normalized LatentMoE**를 사용한다4. 희소 어텐션을 갖춘 대형 MoE 계보는 **GLM-5**(arXiv:2602.15763, 744B-A40B, MLA \+ DSA \+ 비동기 에이전트 RL APRIL, SWE-bench Verified 77.8% 및 AA Index v4.0 50.4점)321, **Tencent Hy4**(770B-A49B, 레이어 간 IndexCache 및 4-레인 하이퍼 커넥션 iHC를 갖춘 Gated MLA \+ DSA)1 및 **Meta Muse Spark Open**(816B-A42B)1으로 이어졌다.  
소형 로컬 시스템 분야에서는 **Google Gemma 4**(arXiv:2607.02770, Apache 2.0, 크기 E2B, E4B, 12B Unified, 26B-A4B MoE 및 31B Dense)가 세 가지 아키텍처 메커니즘을 동시에 도입했다: 소형 모델에서의 레이어별 임베딩 테이블인 **Per-Layer Embeddings (PLE)**, 12B Unified에서 원시 40-ms 오디오 청크와 이미지 패치를 디코더에 직접 투영하는 완전 **인코더 프리 투영(Encoder-Free)**, 그리고 전역 어텐션 레이어(로컬 대 전역 비율 5:1)에서 부분 회전 ![](images/image67.png)**\-RoPE (![](images/image321.png))**와 함께 **키를 값으로 재사용(![](images/image320.png))**함으로써 전역 KV 캐시를 **37.5%** 절감한 것이다73. 수학 및 과학 벤치마크에서 높은 점수를 기록했음에도(Thinking 모드의 31B 기준 AIME 2026 89.2%, GPQA Diamond 84.3%), 독립 아카이브 Artificial Analysis v5.0.1은 31B 모델이 복잡한 다단계 에이전트 시나리오에서는 대형 조 단위 파라미터 시스템에 뒤처진다고 지적했다324.

### **3:1 하이브리드(Qwen 3.8, Nemotron 3/3.5), Mamba-3, FlashAttention-4 및 루프 디퓨전 모델**

선형 행렬 메모리와 희소 전체 어텐션(sparse full attention)의 하이브리드화는 **Alibaba Qwen 3.8-27B**(2026년 8월, Apache 2.0, 64개 레이어의 밀집 VLM 아키텍처: **Gated DeltaNet** 3개 레이어와 **Gated Attention** 1개 레이어로 구성된 16개 블록, 비공개/플래그십 2.4T-A95B Qwen 3.8-Max와 병행)에서 자리를 잡았다11. 48개의 Gated DeltaNet 레이어는 48개 값 헤드(value heads)의 고정 상태 행렬 ![](images/image322.png)을 저장하여 임의의 시퀀스 길이에서도 **BF16 기준 72.0 MiB**(**FP32 기준 144.0 MiB / 151.0 MB**)의 일정한 메모리를 점유하는 반면, 16개의 Gated Attention 레이어는 균일한 64레이어 트랜스포머보다 4배 적은 KV-캐시 메모리를 필요로 한다30. **NVIDIA Nemotron 3 Super**(120B-A12B, arXiv:2604.12374), **Nemotron 3 Ultra**(550B-A55B, 108개 레이어, arXiv:2606.15007) 및 **Nemotron 3.5 Super & Lightning**(arXiv:2610.38095) 제품군에서는 Mamba-2 \+ GQA 하이브리드가 **LatentMoE**(![](images/image323.png)) 및 최대 1M 토큰 컨텍스트에서의 투기적 디코딩(speculative decoding)을 위한 재귀적 MTP 드래프터(drafter)와 결합된다27.  
핵심 SSM 및 어텐션 커널 자체도 근본적인 업데이트를 거쳤다. Aakash Lahoti, Tri Dao, Albert Gu 등은 **Mamba-3**(arXiv:2603.15569, ICLR 2026\)32을 발표했다: 2차 정확도의 **지수-사다리꼴 이산화(exponential-trapezoidal discretization)** ![](images/image324.png)로의 전환은 외부 1D 합성곱의 필요성을 없앴고, (입력 의존적 **RoPE** 회전과 동치인) **복소수 값 상태 전이(complex-valued state transitions)**는 패리티(Parity)를 100% 정확도로 추적할 수 있게 했으며, 랭크 ![](images/image11.png)의 **MIMO 정식화(MIMO formulation)**는 지연 시간 증가 없이 디코딩의 산술 강도(arithmetic intensity)를 4× 높여 상태 ![](images/image325.png)을 기존의 ![](images/image326.png)에 정합시켰다329. Ali Hatamizadeh, Yejin Choi 및 Jan Kautz는 **Gated DeltaNet-2**(arXiv:2605.22791)에서 소거(erase) 게이트와 쓰기(write) 게이트를 분리했으며248, Tri Dao의 연구실은 **NVIDIA Blackwell (B200/GB200)** 가속기의 비대칭 스케일링을 위한 **FlashAttention-4**(arXiv:2603.05451)를 공개했다: FMA 유닛 상에서의 지수 함수 다항식 에뮬레이션과 ![](images/image327.png)에서의 **온라인 소프트맥스 재스케일링 조건부 생략(conditional skipping of the online-softmax rescaling)**이 1,600 TFLOPs/s(이론 최대치의 71%)를 달성했으며, Python **CuTe-DSL**로 커널을 작성함으로써 C++ 템플릿 대비 컴파일 시간을 20–30배 단축했다223. 루프와 디퓨전의 교차점에서는 Sanghyun Lee 등이 마스크드 디퓨전 LM의 초기-중간 레이어를 루프 처리해 **학습 FLOPs를 최대 3.34× 절감**하는 **Looped Diffusion Language Models (LoopMDM)**(arXiv:2605.26106, NeurIPS 2026)을 개발했으며188(이는 **Looped UDLMs**, arXiv:2610.3006656에서 더욱 발전됨), 또한 7B 코더 모델 **LoopCoder-v2 (PLT-7B)**의 포화(saturation) 연구(arXiv:2606.18023)38, **Hyperloop Transformers**(arXiv:2604.21254)334, **LoopFold**(arXiv:2610.35556)194 및 오픈 루프 MoE 모델 **Inkling 2 Mini**(Thinking Machines Lab, 26.4B-A3.4B, 중간 레이어 3회 통과 \+ AttnRes)197도 공개되었다.

### **동기식 오디오-비디오 합성 LTX-2.5 및 도구 연동 전이중(Full-duplex) 음성 에이전트**

생성형 비디오 분야에서는 Lightricks가 **LTX-2**(arXiv:2601.03233, 3D-RoPE를 적용한 14B 비디오 스트림과 1D-RoPE를 적용한 5B 오디오 스트림이 시간 축 양방향 교차 어텐션으로 연결된 비대칭 2-스트림 DiT)335를 발표했고, 2026년 8월에는 220억 파라미터의 **LTX-2.5**(Gemma 4 12B 텍스트 인코더, 단일 패스로 최대 4K 및 최장 20초 길이의 동기화된 비디오와 24 kHz 스테레오 사운드 동시 생성, 다중 샷 장면 연속성 및 IC-LoRA 제어)258를 출시했으며, 한편 이미지 생성에서는 Wang 등의 디커플드 트랜스포머 **DDT-XL/2**(CVPR 2026, arXiv:2504.05741)가 ImageNet 256×256에서 FID를 **1.26**까지 낮췄다219. 전이중(full-duplex) 음성 분야에서는 NVIDIA 팀이 **PersonaPlex 7B**(arXiv:2602.06053, Moshi \+ Mimi 아키텍처 위에 역할과 음성 샘플의 하이브리드 프롬프트를 컨텍스트에 고정: 자연스러움 DMOS **3.90 ± 0.15** 및 음성 복제 유사도 SSIM **0.57**)68와 **NemotronLabs VoiceChat**(arXiv:2609.21967, 네이티브 Tool Calling, 보조 RNN-T 전사(transcription), 100% 끼어들기(interruption) 처리 및 청자 추임새/끼어들기 후 93% 발화 지속률을 갖춘 최초의 오픈 Full-Duplex STS 모델)69을 발표했다. 스트리밍 음성 스택은 **Qwen3-TTS**(arXiv:2601.15621, 16-코드북 MTP 및 약 **97–100 ms**의 첫 패킷 지연 시간을 갖춘 인과적 12.5 Hz 분기) 및 **Qwen-Audio-3.0-TTS**(arXiv:2607.23938)54, **Qwen3.5-Omni**(arXiv:2604.15804, ARIA 정렬)342, **Fish Audio S2-Pro**(arXiv:2603.08823, TTFA ~100 ms, RTF 0.195) 및 **Drama 3**(arXiv:2610.18010)158, 두 개의 노트북 CPU 코어에서 실시간보다 6× 빠르게 동작하는 **Kyutai Pocket TTS**(100M 파라미터, MIT)344, 스트리밍 모델 **Mistral Voxtral Realtime**(arXiv:2602.11298, 480 ms 지연 시간)345, **GigaAM Multilingual**(arXiv:2607.10371, Interspeech 2026\)346, 그리고 2-분기 **Nemotron 3.5 Transcribe**(TDT \+ Sortformer 화자 분리 모델(diarizer))348로 완성되었다.

## **2027**

**도메인:** 어텐션/LLM 루프/SSM 디퓨전 비디오 최적화  
2026년 11월까지 동계·춘계 학회 **WACV 2027**, **AAAI / IAAI 2027**, **WSDM 2027**, **DATE 2027**의 채택 논문들과 OpenReview에 공개된 37,028편의 **ICLR 2027** 투고 논문 피어 리뷰 코퍼스를 통해 확정된 **2027**년 연구 의제는 생성 패러다임들의 이론적 통합과 하이브리드 및 루프 네트워크의 미세한 수치-위상(numerical-phase) 병리 현상 제거에 초점을 맞추고 있다15. WACV 2027에 채택된 Amandeep Kumar, Nithin Nair 및 Vishal Patel의 논문 *"Scale-wise VAR is Secretly Discrete Diffusion"*(No. 444\)17에서는 시각 자기회귀 다음 스케일 예측 모델(VAR)이 다중 스케일 잠재 공간에서의 스케일별 이산 마스크드 디퓨전과 기능적으로 동치임이 엄밀하게 증명된다. WACV 2027 및 AAAI/IAAI 2027 학회 논문집에는 장기 세그멘테이션을 위한 비디오 마스크드 트랜스포머 **LVMT**(Norouzi et al.)16, 원스텝 플로우 기법(arXiv:2608.09579), 디퓨전 디코더 **PixCell**(arXiv:2611.01141), 구조적 어텐션 편향(structural attention biases, arXiv:2611.04657) 및 유계 권위 검색(bounded authoritative retrieval)의 산업용 아키텍처(arXiv:2611.20398)19도 발표되었다.  
ICLR 2027 피어 리뷰 코퍼스에서는 세 가지 근본적인 차세대 메커니즘이 식별되었다. 첫째, 청크 단위 KV-캐시 압축에 대한 분석(*"Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression"*)은 DeepSeek-V4 계열 모델에서 위상 특화 헤드(phase-specialized heads)의 출현으로 인해 압축 윈도우 경계에 대한 토큰 위치의 위상에 따라 사실 검색 정확도가 최대 **40%포인트**까지 변동함을 보였다15. 둘째, 어텐션 역전파 패스(backward pass)의 수치 안정성에 관한 연구(OpenReview:LJvGaCWmFh)는 **BF16 FlashAttention-3** 학습에서의 후기 그래디언트 폭발(late gradient explosions)이 BF16 반올림으로 인해 소프트맥스 행 그래디언트 합의 정확한 보존 법칙이 위배되기 때문에 발생함을 규명하고(쿼리 그래디언트 오차 중앙값 219%), 스텝당 단 4.7%의 비용만으로 오차를 **0.34% / 0.37%**(FP32 수준)까지 낮추는 역전파 커널 보정 기법을 제안했다352. 셋째, 중간부가 좁아지는 **가변 폭("모래시계") 트랜스포머(Variable-Width ("Hourglass") Transformers)**, 중첩형 **Matryoshka Language Model Suites**(크기별 모델 제품군의 학습 연산량 36% 절감), 그리고 Ouro 및 Huginn에서 추론 시 루프 횟수를 절반으로 줄이면 GSM8K 정확도는 89% 유지되지만 후기에 형성되는 거부 벡터(refusal vector)가 파괴되어 유해 요청에 대한 취약성이 5.3–9.9배 증가한다는 발견에 대응하여 모든 재귀 깊이에서 루프 모델의 안전성을 정렬하는 **SafeBridge** 기법이 제안되었다15.
## **부록 A. 아키텍처, 벤치마크, 통계 및 리포지토리 요약표**

### **표 A.1. 아키텍처 및 메커니즘의 전체 연대순 매트릭스 (1958–2027, 1년 단위)**

| 연도 | 도메인 / 태그 | 핵심 아키텍처 / 알고리즘 | 핵심 수학적 메커니즘 | 주요 이정표, 저자 및 참고문헌 번호 |
| :---- | :---- | :---- | :---- | :---- |
| **1958** | 기초 | Perceptron Mark I | 초평면 ![](images/image328.png), 오차 수정 | Rosenblatt (No. 1), von Neumann (No. 2\) |
| **1959** | 인코더 기초 | Pandemonium; TD 체커; V1 수용장 | 병렬 선택 ![](images/image82.png); 위치 평가의 시간차 | Hubel & Wiesel (No. 3), Selfridge (No. 4), Samuel (No. 5\) |
| **1960** | 기초 최적화 | ADALINE / LMS 규칙; 켤레 기울기법 | 델타 규칙 ![](images/image329.png); 연속 수반 ODE | Widrow & Hoff (No. 6), Kelley (No. 7\)7 |
| **1961** | 루프 메모리 | Die Lernmatrix; 니모닉 방정식 | 행렬 이종연상 메모리 ![](images/image89.png) | Steinbuch (No. 8\)91, Caianiello (No. 9\) |
| **1962** | 기초 인코더 | 퍼셉트론 수렴 정리; MADALINE | 오차 한계 ![](images/image330.png); 대뇌 피질의 단순 세포 및 복합 세포 | Novikoff (No. 10\)93, Hubel & Wiesel (No. 14\) |
| **1963** | 기초 최적화 | 일반화 초상 (선형 SVM) | 최대 마진 초평면 ![](images/image331.png) | Vapnik & Lerner (No. 15\)98 |
| **1964** | 최적화 기초 | Polyak 모멘텀 방법; 퍼텐셜 함수 | 헤비볼(Heavy-ball) ![](images/image332.png); 커널 트릭; 전진 모드 자동미분 | Polyak (No. 18\)101, Aizerman et al. (No. 19), Wengert (No. 20\) |
| **1965** | 기초 | 최초의 심층 MLP; Cover의 정리 | Kolmogorov–Gabor 다항식의 계층별 선택; 이분할(dichotomy) 개수 ![](images/image333.png) | Ivakhnenko & Lapa (No. 21\)7, Cover (No. 22\) |
| **1966** | 최적화 기초 | 학습에서의 평균 위험 최소화 | 확률적 근사 ![](images/image121.png) | Tsypkin (No. 25\)106, Braverman (No. 26\) |
| **1967** | 기초 최적화 | 종단간 다층 SGD; Sinkhorn–Knopp | 5층 네트워크에서의 경사 하강법; 이중 확률 행렬의 투영 | Amari (No. 28\)21, Sinkhorn & Knopp (No. 30\)61 |
| **1968** | 기초 루프 | GMDH; Outstar 네트워크; VC 이론 | 깊이의 검증 정규화; STM/LTM 가소성 방정식 | Ivakhnenko (No. 31), Grossberg (No. 32), Vapnik (No. 33\) |
| **1969** | 기초 인코더 | 퍼셉트론의 한계; 아날로그 ReLU | 단층에서의 XOR 분리 불가능성; 다층 정류기 ![](images/image334.png) | Minsky & Papert (No. 34), Bryson & Ho (No. 35), Fukushima (No. 36\)85 |
| **1970** | 기초 최적화 | 역방향 모드 자동 미분; BFGS | 그래프 상의 정확한 연쇄 법칙 ![](images/image335.png); 준뉴턴(quasi-Newton) | Linnainmaa (No. 37\)113, BFGS (No. 38\) |
| **1971** | 기초 메모리 | 8층 GMDH 네트워크; 원시피질(Archicortex) 이론 | 심층 다항식 네트워크; 해마의 희소 연상 메모리 | Ivakhnenko (No. 40\)115, Marr (No. 41\) |
| **1972** | 루프 메모리 | Amari–Hopfield 네트워크; Wilson–Cowan 집단 모델 | 순환 끌개 ![](images/image336.png); E–I 극한 주기(limit cycles) | Amari (No. 42\)115, Kohonen (No. 43), Wilson & Cowan (No. 46\)120 |
| **1973** | 인코더 루프 | V1 피질의 자기 조직화; 션팅(Shunting) 네트워크 | 가중치의 ![](images/image137.png)\-정규화를 동반한 경쟁적 헵 규칙; 나눗셈 대비(divisive contrast) | von der Malsburg (No. 47\)123, Grossberg (No. 48\) |
| **1974** | 기초 루프 | 신경망을 위한 역전파; 뇌의 스핀 모델 | 도함수의 동적 피드백; 온도를 포함한 Ising 분포 | Werbos (No. 50\)123, Little (No. 51\)127 |
| **1975** | 인코더 메모리 | Cognitron; CMAC; SK 스핀 글래스 | 계층의 나눗셈 억제; 국소 해시 코딩; SK 해밀토니안 | Fukushima (No. 52\)122, Albus (No. 53), SK (No. 54\) |
| **1976** | 최적화 루프 | 출판된 역방향 AD (BIT); ART의 선구 모델 | 메모리 트레이드오프를 수반한 Taylor 전개; 안정성–가소성 딜레마 | Linnainmaa (No. 56\)23, Grossberg (No. 57\) |
| **1977** | 루프 최적화 | Brain-State-in-a-Box (BSB); EM 알고리즘 | 초입방체 ![](images/image337.png) 내의 끌개; 잠재 변수 우도의 하한 | Anderson et al. (No. 59\)122, Dempster et al. (No. 62\) |
| **1978** | 메모리 기초 | 시냅스 메모리 용량; BIC 기준 | 시냅스 수에 따른 메모리 용량 ![](images/image146.png)의 스케일링 | Little & Shaw (No. 63\)127, Schwarz (No. 64\) |
| **1979** | 인코더 | Neocognitron (원 논문 출판) | ![](images/image74.png)\-세포(합성곱)와 ![](images/image147.png)\-세포(풀링)의 공유 평면 캐스케이드 | Fukushima (No. 67\)86 |
| **1980** | 인코더 최적화 | Neocognitron (국제판); Baur–Strassen 한계 | 캐스케이드 ![](images/image338.png)를 통한 이동 불변성; 기울기 복잡도 추정 ![](images/image339.png) | Fukushima (No. 69\)129, Baur & Strassen (No. 71\) |
| **1981** | 메모리 루프 | 분산 표현; 연상 RL | 특징의 상호작용적 활성화; 강화에 의한 탐색 기울기 | Hinton & Anderson (No. 72), Barto et al. (No. 74\) |
| **1982** | 루프 인코더 | Hopfield 네트워크; Kohonen 맵 (SOM); Oja의 규칙 | Lyapunov 함수 ![](images/image340.png); 위상학적 학습; 신경 PCA | Hopfield (No. 75), Werbos (No. 76), Kohonen (No. 77), Oja (No. 78\) |
| **1983** | 최적화 루프 | Nesterov 가속 방법; 담금질 기법(Simulated annealing) | 선행 탐색 지점에서의 최적 하강 ![](images/image161.png); Actor–Critic RL | Nesterov (No. 81\)143, Kirkpatrick (No. 82), Barto (No. 83\) |
| **1984** | 기초 확산 | PAC 학습; 연속 Hopfield; Gibbs 샘플러 | 다항식 학습 가능성 ![](images/image341.png); MRF 필드에서의 MCMC 완화 | Valiant (No. 84\)147, Hopfield (No. 85), Geman (No. 86\) |
| **1985** | 기초 확산 | Boltzmann 머신; 역전파의 독립적 유도 | 위상 상관 차이의 기울기 ![](images/image342.png) | Ackley, Hinton & Sejnowski (No. 88\)150, LeCun (No. 89\) |
| **1986** | 기초 루프 | MLP \+ 역전파; RBM (Harmonium); Jordan RNN | 은닉 표현의 연쇄 기울기 ![](images/image343.png); 순환 없는 이분 에너지 | Rumelhart, Hinton & Williams (No. 92), Smolensky (No. 94), Jordan (No. 95\) |
| **1987** | STT 루프 | TDNN; Fast Weights; 오토인코더 스택 | 음성을 위한 시간 축 1D 합성곱; 가소적 문맥 가중치 증분 | Waibel (No. 97), Hinton & Plaut (No. 98), Ballard (No. 99), Pineda (No. 101\) |
| **1988** | 인코더 최적화 | 역전파를 적용한 2D CNN; RBF 네트워크; TD(![](images/image180.png)) 학습 | 오차 주도 학습을 이용한 2차원 합성곱; Bellman 잔차의 부트스트래핑 | Zhang (No. 102\)20, Broomhead (No. 103), Sutton (No. 104\) |
| **1989** | 인코더 기초 | LeCun 합성곱 네트워크 (USPS); 근사 정리 | 스트라이드가 있는 2D 커널을 통과하는 종단간 역전파; ![](images/image344.png)에서의 MLP 조밀성; Q-learning | LeCun et al. (No. 107), Cybenko (No. 108), Hornik (No. 109), Watkins (No. 111\) |
| **1990** | 루프 최적화 | Elman 네트워크 (Simple RNN); BPTT; Optimal Brain Damage | 은닉 문맥 ![](images/image345.png); 헤시안 대각 성분에 의한 가지치기 | Elman (No. 114), Werbos (No. 115), LeCun et al. (No. 116), Schmidhuber (No. 117\) |
| **1991** | MoE 루프 어텐션 | Mixture of Experts; 기울기 소실; Fast Weights | 게이팅 네트워크 ![](images/image346.png); ![](images/image347.png) 분석; 선형 셀프 어텐션 | Jacobs et al. (No. 119), Hochreiter (No. 120), Schmidhuber (No. 121\)22 |
| **1992** | 최적화 루프 | REINFORCE; 신경 이력 압축기; Polyak 평균화 | 정책 경사 ![](images/image348.png); RNN 증류; SGD의 궤적 평균화 | Williams (No. 124), Schmidhuber (No. 125), Polyak & Juditsky (No. 126\) |
| **1993** | 인코더 기초 | 샴 네트워크(Siamese networks); 변분 MDL; Barron 한계 | 가중치를 공유하는 메트릭 타워; 가중치의 자유 에너지; OBS 가지치기 | Bromley & LeCun (No. 129), Hinton & van Camp (No. 130), Barron (No. 131\) |
| **1994** | 루프 MoE | 장기 의존성 정리; 계층적 MoE | RNN에서의 안정적 저장과 기울기의 양립 불가능성; ![](images/image198.png)에서의 연산자 ![](images/image349.png) | Bengio et al. (No. 133), Jordan & Jacobs (No. 134), Pearlmutter (No. 135\) |
| **1995** | 기초 확산 | Helmholtz 머신 (Wake–Sleep); 소프트 마진 SVM | 생성기/추론 네트워크 쌍 ![](images/image350.png); 상호 정보량 최대화 | Hinton et al. (No. 137), Cortes & Vapnik (No. 139), Bishop (No. 141\) |
| **1996** | 인코더 기초 | V1의 희소 코딩; 무한 너비의 가우시안 극한 | 과완비 사전을 이용한 ![](images/image137.png)\-복원; ![](images/image202.png)의 NNGP로의 수렴 | Olshausen & Field (No. 142), Neal (No. 143), Goller & Küchler (No. 144\) |
| **1997** | 루프 메모리 | LSTM; 양방향 RNN (BiRNN); 평탄한 극소점 | 가산 셀 ![](images/image203.png) (CEC); 시간의 순방향 및 역방향 분기 | Hochreiter & Schmidhuber (No. 146), Schuster & Paliwal (No. 147\) |
| **1998** | 인코더 최적화 | LeNet-5; Amari 자연 경사 | Conv–Pool–FC 캐스케이드 \+ 그래프 트랜스포머 네트워크; Fisher 계량 ![](images/image351.png) | LeCun et al. (No. 150), Amari (No. 152), Sutton & Barto (No. 153\) |
| **1999** | 루프 기초 | LSTM 망각 게이트; 비음수 행렬 분해 NMF | 승산 리셋 ![](images/image352.png); 가산 특징 ![](images/image212.png) | Gers, Schmidhuber & Cummins (No. 155\)155, Lee & Seung (No. 156\) |
| **2000** | 루프 기초 | Peephole LSTM; Softplus; 다양체 학습 (Isomap/LLE) | 셀 ![](images/image214.png)과 게이트의 결합; 매끄러운 활성화 함수 ![](images/image353.png) | Gers et al. (No. 158, 159), Dugas et al. (No. 160), Tenenbaum (No. 161\) |
| **2001** | 루프 인코더 | Echo State Networks (ESN); 조건부 무작위장 (CRF) | 소실 저장소(Fading reservoir) ![](images/image354.png); 경로의 전역 정규화 ![](images/image355.png) | Jaeger (No. 163), Lafferty et al. (No. 164), Hastie et al. (No. 165\) |
| **2002** | 확산 기초 | 대조 발산 (CD\-![](images/image2.png)); 구조적 퍼셉트론 | 데이터로부터 RBM 기울기의 1단계 MCMC 추정; Torch 라이브러리 | Hinton (No. 166), Collins (No. 168), Collobert et al. (No. 169\) |
| **2003** | 기초 어텐션/LLM | 신경 확률 언어 모델 (NPLM) | 학습 가능한 밀집 단어 임베딩 ![](images/image356.png); CNN을 위한 탄성 왜곡 | Bengio et al. (No. 170), Simard et al. (No. 171), MacKay (No. 172\) |
| **2004** | 최적화 기초 | 신경망의 최초 GPU 가속; ![](images/image137.png) 대 ![](images/image226.png) 이론 | GPU 셰이더 내 행렬 연산 (20×); 로그 복잡도 ![](images/image137.png) | Oh & Jung (No. 173), Ng (No. 174), Welling et al. (No. 175\) |
| **2005** | 확산 STT 기초 | 스코어 매칭(Score Matching); 음성용 BiLSTM; 그래프 신경망 (GNN) | 분배 함수 ![](images/image229.png) 없이 ![](images/image357.png) 추정; 계층적 Softmax | Hyvärinen (No. 176\)163, Graves (No. 177), Gori et al. (No. 179\) |
| **2006** | STT 기초 | CTC; 심층 신뢰 신경망 (DBN) 및 오토인코더 | 블랭크 기호 ![](images/image235.png)를 포함한 정렬의 합산; RBM의 계층별 스택 | Graves et al. (No. 181), Hinton et al. (No. 182, 183), Bishop (No. 185\) |
| **2007** | 기초 최적화 | 빅데이터에서의 SGD 점근적 성질; 오토인코더 스택 | 계산 시간 제한 하에서의 1차 SGD의 최적성 | Bengio et al. (No. 186), Bottou & Bousquet (No. 187), Mnih (No. 188\) |
| **2008** | 인코더 확산 | 잡음 제거 오토인코더 (DAE); 통합 CNN-NLP | 잡음이 있는 ![](images/image358.png)로부터 깨끗한 ![](images/image241.png) 복원; 다중 작업 임베딩; t-SNE | Vincent et al. (No. 190), Collobert & Weston (No. 191), t-SNE (No. 192\) |
| **2009** | 인코더 최적화 | ImageNet; CUDA 기반 딥러닝; 커리큘럼 학습 | 1,400만 이미지 및 CUDA로의 확장 (70×); 난이도 스케줄 | Deng et al. (No. 193), Raina, Madhavan & Ng (No. 194), Bengio (No. 195\) |
| **2010** | 기초 최적화 | Xavier 초기화; 심층 신경망의 ReLU; RNNLM; NCE | 분산 보존 ![](images/image359.png); 구간별 선형성 ![](images/image152.png); Theano | Glorot & Bengio (No. 198), Nair & Hinton (No. 199), Mikolov (No. 200\) |
| **2011** | 최적화 확산 | AdaGrad; 잡음 제거 스코어 매칭 (DSM); CD-DNN-HMM | 좌표별 스케일링 ![](images/image360.png); DAE와 ![](images/image361.png)의 동치성 | Duchi et al. (No. 204), Vincent (No. 205\)166, Seide et al. (No. 208\) |
| **2012** | 인코더 STT | AlexNet; RNN-Transducer (RNN-T); Dropout; RMSProp | ReLU와 Dropout을 갖춘 심층 GPU CNN; 온라인 ASR을 위한 결합 Joiner 격자 ![](images/image253.png) | Krizhevsky et al. (No. 210\)167, Graves (No. 211), Hinton (No. 212\) |
| **2013** | 인코더 확산 | 변분 오토인코더 (VAE); Word2Vec; NiN; DQN | ELBO 하한 \+ 재매개변수화 ![](images/image362.png); 대조 Skip-Gram | Kingma & Welling (No. 217), Mikolov (No. 219), Lin (No. 220), Mnih (No. 222\) |
| **2014** | 어텐션 확산 | Seq2Seq \+ Bahdanau Attention; GRU; GAN; Adam 옵티마이저 | 문맥의 소프트 정렬 ![](images/image363.png); 미니맥스 ![](images/image364.png); 적응적 모멘트 | Sutskever (No. 225), Bahdanau (No. 226), Cho (No. 227), GAN (No. 229), Adam (No. 230\) |
| **2015** | 기초 확산 | ResNet \+ Kaiming Init; BatchNorm; U-Net; Diffusion | 항등 지름길 연결 ![](images/image365.png); 스킵 인코더-디코더; 마르코프 연쇄의 역전 | He et al. (No. 237), Ioffe (No. 239), U-Net (No. 240), Sohl-Dickstein (No. 241\) |
| **2016** | TTS 루프 기초 | LayerNorm; Pre-LN ResNet; ACT; GELU; WaveNet | 토큰 특징에 대한 정규화; 학습 가능한 루프 중단 게이트; 팽창 합성곱 | Ba (No. 249), He (No. 250), Graves (No. 251), GELU (No. 252), WaveNet (No. 253\) |
| **2017** | 어텐션/LLM MoE TTS | 표준 Transformer; Sparse MoE; VQ-VAE; AdamW; PPO | ![](images/image366.png); Top\-![](images/image306.png) 라우팅; 이산 코드북; 분리된 가중치 감쇠 | Vaswani (No. 260), Shazeer (No. 261), VQ-VAE (No. 262), AdamW (No. 265), PPO (No. 266\) |
| **2018** | 인코더 LLM 루프 | BERT; GPT-1; Universal Transformer; Neural ODE; InfoNCE; Shampoo | 양방향 MLM 대 인과적 AR; ACT를 적용한 트랜스포머 루프; 연속 깊이 | Devlin (No. 274), Radford (No. 273), Dehghani (No. 275), Chen (No. 276), Shampoo (No. 282\) |
| **2019** | 어텐션/LLM 루프 TTS | GPT-2; RMSNorm; MQA; DEQ; FastSpeech; NCSN; ZeRO/Megatron | 이동(shift) 없는 정규화; 단일 KV 헤드; 암묵적 고정점 ![](images/image178.png); 길이 조절기 | Radford (No. 285), RMSNorm (No. 286), MQA (No. 287), DEQ (No. 288), FastSpeech (No. 292\) |
| **2020** | LLM 확산 STT | GPT-3 & 스케일링 법칙; SwiGLU; Linear Attn; DDPM/SDE; ViT; Conformer | 게이트 FFN; 커널 ![](images/image367.png); 노이즈 손실 ![](images/image368.png); 16×16 패치; Conv+Attn 하이브리드 | Brown (No. 300), SwiGLU (No. 301), DDPM (No. 303), ViT (No. 306), Conformer (No. 307\) |
| **2021** | LLM 루프/SSM TTS | RoPE; ALiBi; Switch MoE; LoRA; CLIP; S4; VITS; SoundStream; LDM | 복소 회전 ![](images/image369.png); 랭크 ![](images/image371.png)의 어댑터 ![](images/image370.png); NPLR SSM; RVQ 오디오 코덱; VAE 내의 확산 | RoPE (No. 316), LoRA (No. 319), CLIP (No. 320), S4 (No. 324), SoundStream (No. 327), LDM (No. 331\) |
| **2022** | LLM 확산 STT | FlashAttention; Chinchilla; DiT; Flow Matching / Rectified Flow; Whisper | 온라인 softmax를 이용한 SRAM 내 타일링; ![](images/image372.png); adaLN-Zero 트랜스포머; 직선 ODE ![](images/image373.png) | Dao (No. 332), Chinchilla (No. 334), Rectified Flow (No. 338), DiT (No. 341), Whisper (No. 342\) |
| **2023** | LLM 루프/SSM STS | GQA; vLLM; Mixtral 8x7B; Mamba (S6); RWKV/RetNet; SigLIP; VALL-E; TDT; DPO | 그룹화된 KV; 입력 의존적 ![](images/image58.png); 시그모이드 손실; 지속 시간 기반 프레임 건너뛰기 | GQA (No. 347), Mamba (No. 356), SigLIP (No. 358), VALL-E (No. 362), TDT (No. 366), DPO (No. 353\) |
| **2024** | LLM MoE 루프 STS | DeepSeek-V2/V3 (MLA, Aux-Free MoE, MTP); Mamba-2; xLSTM; GDN; MMDiT; Moshi | MLA의 저랭크 KV 캐시; 편향 기반 균형화 ![](images/image374.png); 델타 규칙 ![](images/image20.png); 전이중 160 ms (Mimi) | DeepSeek (No. 371, 372), Mamba-2 (No. 379), GDN (No. 382), HunyuanVideo (No. 394), Moshi (No. 400\) |
| **2025** | LLM 루프 확산 비디오 | DeepSeek-R1 & V3.2 (DSA) & mHC; Kimi K2 (MuonClip) & KDA; Huginn/Ouro/PLT; LLaDA/Mercury; Wan 2.2 | 검증 가능한 GRPO; Birkhoff 다면체 위로의 Sinkhorn 투영; 잠재 루프; dLLM; MoE 비디오 | R1 (No. 406), V3.2 (No. 408), mHC (No. 409), K2 (No. 411), Huginn (No. 417), Ouro (No. 418), LLaDA (No. 424\) |
| **2026** | LLM 하이브리드 비디오 STS | DeepSeek V4 Pro; Kimi K3 (AttnRes); Gemma 4; Qwen 3.8; Nemotron 3/3.5; Mamba-3; FA-4; LTX-2.5; PersonaPlex | CSA+HCA (10% KV); 깊이 방향 어텐션; ![](images/image320.png) \+ ![](images/image67.png)\-RoPE; 3:1 GDN 하이브리드; 복소 MIMO SSM; 오디오-비디오 DiT | K3 (No. 443\)4, Gemma 4156, Qwen 3.830, Mamba-332, LTX-2.5297 |
| **2027** | LLM 확산 최적화 | Scale-wise VAR \= dLLM; DeepSeek-V4 KV의 위상 분석; 정확한 BF16 FA-bwd; Hourglass LM; SafeBridge | VAR과 마스크 확산의 동형사상; softmax 기울기 보존 법칙; 루프 전반의 안전성 | Kumar et al. (WACV'27, No. 444\)17, OpenReview ICLR'2715 |

2024–2026년 공개 언어 아키텍처에서 나타난 두 가지 결정적인 시스템적 전환은 GPU 메모리 관리의 차원에 놓여 있다. 즉, 문맥 상태의 급진적 압축(저랭크 MLA 캐시와, 어텐션 계층의 75%를 길이에 무관한 Gated DeltaNet 또는 KDA의 상수 행렬 메모리로 대체함을 통해 이루어짐)과, 총 0.7–2.8조 개 파라미터의 지식 용량 중 각 토큰당 네트워크의 3.1–10.0%만 활성화되는 초희소 가중치 활성화로의 전환이다4.  
![](images/image375.png)  
제시된 메모리 용량을 비교해 보면 장문 맥락 에이전트 추론의 실용적 경제성을 설명할 수 있다. 균일한 전체 어텐션(full-attention) 모델에서는 KV 캐시의 선형적 증가가 모델 가중치 자체의 크기를 빠르게 초과하여, 단지 대화 이력을 저장하기 위해서만 추론을 여러 노드에 분산해야 한다196. 반면, 3:1 하이브리드 아키텍처는 네트워크 계층의 75%에서 메모리 증가를 완전히 동결시키며(문맥 길이가 32K 토큰이든 1M 토큰이든 무관하게 BF16 기준 72 MiB로 유지), 3–5%의 활성 전문가와 결합하여 동일한 품질에서 다단계 궤적을 한 자릿수 더 저렴한 비용으로 서빙할 수 있게 한다30.
### **표 A.2. 오픈 플래그십 LLM 및 하이브리드의 아키텍처 사양과 벤치마크 (2024–2026)**

*출처 표기 참고 (2026년 11월 25일 기준):* 지표는 개발사의 공식 기술 보고서 및 모델 카드에 따라 기재되었으며, 독립적인 측정값이나 리뷰(Epoch AI, Artificial Analysis, 기술 다이제스트)가 있는 경우 해당 셀에 출처를 명시했습니다31. 대시(—)는 원출처에 비교 가능한 지표 발표가 없음을 의미합니다.

| 모델 (출시, 라이선스) | 전체 / 활성 가중치 | 어텐션 / SSM 및 전문가 아키텍처 | 컨텍스트 윈도우 | MMLU-Pro (%) | GPQA Diamond (%) | AIME 24 / 25 / 26 (%) | LiveCodeBench (%) | SWE-bench Verified (%) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeepSeek-V3 / 0324** (2024년 12월, MIT)29 | 671B / 37B (5.5%) | 61개 레이어: MLA \+ Aux-Loss-Free MoE (8/256 \+ 1 공유) \+ MTP | 128K | 75.9 (0324에서 81.2\) | 59.1 (0324에서 68.4\) | 39.2 ('24; 0324에서 59.4\) | 46.9 (v6, 0324\) | 38.8 (Agentic, 0324\) |
| **DeepSeek-R1 / 0528** (2025년 1월/5월, MIT)268 | 671B / 37B (5.5%) | V3 기반 \+ 다단계 검증 가능 RL (GRPO) | 128K | 84.0 | 71.5 (0528에서 81.0\) | 79.8 ('24) / 70\.0$\rightarrow$87.5 ('25) | 63\.5$\rightarrow$73.3 (v6) | 49.2 |
| **Llama 4 Maverick** (2025년 4월, Llama 4\)280 | 400B / 17B (4.3%) | 밀집(dense) 레이어와 MoE 레이어 교차 (1/128 \+ 1 공유), 조기 융합(early fusion) | 1M (Scout의 경우 10M) | — | 67.0 (Epoch AI) | — | — | — |
| **Qwen3-235B-A22B** (2025년 5월/7월, Apache 2.0)247 | 235B / 22B (9.4%) | 94개 레이어: GQA (64Q / 4KV) \+ MoE (8/128), Think/Non-Think 모드 | 128K–262K (1M DCA) | 77.3 (non-think) | 62.9 (non-think) | 85.7 ('24) / 81.5 ('25, think) | 70.7 (v5, think) | 34.4 (non-think) |
| **Kimi K2 Instruct** (2025년 7월, Mod. MIT)66 | 1.04T / 32.6B (3.1%) | 61개 레이어: MLA (64 헤드) \+ MoE (8/384 \+ 1 공유), MuonClip으로 학습 | 128K | 81.1 | 75.1 | 69.6 ('24) / 49.5 ('25) | 53.7 (v6, non-think) | 65.8 (71.6 multi) |
| **GLM-4.5** (2025년 7월, MIT)282 | 355B / 32B (9.0%) | Deep MoE \+ GQA \+ MTP, Thinking / Non-Thinking 하이브리드 | 128K | 84.6 | 79.1 | 91.0 (AIME'24) | 72.9 | 64.2 |
| **DeepSeek-V3.2** (2025년 12월, MIT)10 | 671B / 37B (5.5%) | MLA \+ **DeepSeek Sparse Attention (DSA)** \+ 통합 에이전트형 GRPO | 128K | \~85.0 | 82.4 | 94.17 (AIME'26) | — | 70.2 (Multilingual) |
| **Nemotron 3 Nano** (2025년 12월, OpenMDW)184 | 31.6B / 3.2B (10.1%) | Mamba-2 \+ GQA 하이브리드 \+ 세분화된 MoE (6/128), NVFP4 | 1M (RULER 86.3) | 78.3 | 73.0 (도구 사용 75.0) | 89.1 ('25) / 99.2 (도구 사용) | 68.3 (v6) | 38.8 (OpenHands) |
| **GLM-5 / GLM-5.1** (2026년 2월/4월, MIT)321 | 744B / 40B (5.4%) | 80개 레이어: MLA \+ **DSA** \+ 256개 전문가 \+ Muon \+ 비동기 RL APRIL | 200K–1M | — | — | 95.4 / 95.3 (AIME'26) | — | 77.8 |
| **Qwen3.5-397B-A17B** (2026년 봄, Apache 2.0)353 | 397B / 17B (4.3%) | 3:1 하이브리드 (75% **Gated DeltaNet** \+ 25% GQA) \+ Sparse MoE | 256K | — | 88.4 (다이제스트) | 91.3 (AIME'26) | 83.6 (v6) | — |
| **Gemma 4 31B Dense** (2026년 4월/7월, Apache 2.0)324 | 30.7B / 30.7B (100%) | 60개 레이어: 5:1 SWA/Global, ![](images/image320.png) **\+ ![](images/image67.png)\-RoPE** (KV 37.5% 절감), MTP | 256K | 85.2 | 84.3 (Epoch 최소 75.8) | 89.2 (AIME'26) | 80.0 (v6) | — |
| **Gemma 4 26B-A4B** (2026년 4월/7월, Apache 2.0)324 | 25.2B / 3.8B (15.1%) | 30개 레이어: 5:1 SWA/Global (![](images/image320.png), ![](images/image67.png)\-RoPE) \+ MoE (8/128 \+ 1 공유) | 256K | 82.6 | 82.3 | 88.3 (AIME'26) | 77.1 (v6) | — |
| **Nemotron 3 Ultra** (2026년 6월, OpenMDW)326 | 550B / 55B (10.0%) | 108개 레이어: Mamba-2 \+ GQA (64Q/2KV) \+ **LatentMoE** (22/512) \+ 2 MTP | 1M | — | — (AA Index 56.4) | — | — | — |
| **Kimi K3** (2026년 7월, Kimi K3 Lic.)4 | 2.8T / 104B (3.7%) | 3:1 하이브리드 (**KDA** \+ Gated MLA NoPE) \+ **AttnRes** \+ Stable LatentMoE (16/896) | 1M | — | — | — | — | 81.2 (FrontierSWE) |
| **DeepSeek V4 Pro** (2026년 8월, MIT)31 | 1.6T / \~49B (3.1%) | **CSA \+ HCA** 하이브리드 (1M에서 V3.2 대비 FLOPs 27% 및 KV 10%) \+ Muon (\>32T 토큰) | 1M | — | \>90.0 (출시 리뷰) | — | 93–94 (출시 리뷰) | 62.7 (DeepSWE) |
| **Qwen3.8-27B** (2026년 8월, Apache 2.0)30 | 27B / 27B (100%, VLM) | 64개 레이어: **48 Gated DeltaNet** (48V/16QK) \+ **16 Gated Attn** (24Q/4KV) \+ MTP | 262K (1M YaRN) | — | — (AA v4.3.2: 33.7) | — | — | 42.2 (DeepSWE 1.1) |
| **Tencent Hy4** (2026년 8월, Open)1 | 770B / 49B (6.4%) | 78개 레이어: Gated MLA \+ **DSA (IndexCache)** \+ 4-레인 **iHC** \+ MoE (8/256 \+ 1\) | — | — | — | — | — | — |
| **Nemotron 3.5 Super** (2026년 10월, OpenMDW)327 | 120B / 12B (10.0%) | Mamba-2 \+ GQA 하이브리드 \+ LatentMoE (512 전문가) \+ 재귀적 MTP 드래프터(drafter) | 1M | — | — | — | — | 86\.9$\rightarrow$92.1 (Pro V2 \+ RL) |

2025년 세대와 2026년 세대 간의 지능 밀도(intelligence density) 역학은 고난도 과학 및 올림피아드 과제(GPQA Diamond 및 AIME 2026\)를 순환 깊이(recurrent-depth) 모델의 파라미터 효율성과 비교할 때 특히 분명하게 드러납니다10.  
![](images/image376.png)  
제시된 데이터는 중요한 규칙성을 보여줍니다. 즉, 순차적 연역 추론 과제(AIME, MATH-500)에서 결정적인 요인은 고유 파라미터의 단순한 개수가 아니라 *순차적 비선형 변환의 유효 깊이(effective depth of sequential nonlinear transformations)*이며, 이는 인컨텍스트 추론 모드(3.8B 활성 파라미터를 가진 Gemma 4 26B-A4B의 Thinking 모드는 AIME 2026을 88.3%까지 끌어올리는 반면, 비추론형 Gemma 3 27B는 20.8%임)를 통해 명시적으로 달성되거나, Ouro-2.6B에서 공유 레이어 스택에 대한 ![](images/image317.png)번의 순환 패스(recurrent passes)를 통해 은닉 상태 내부에서 암묵적으로 달성됩니다286.

### **표 A.3. 순환 깊이(루프형) 및 디퓨전 언어 모델 (2025–2026)**

| 모델 / 아키텍처 | 패러다임 및 깊이 토폴로지 | 고유 파라미터 / 학습 토큰 | 주요 실험 지표 및 속도 향상 |
| :---- | :---- | :---- | :---- |
| **Huginn-0125** (arXiv:2502.05171)3 | 입력 ![](images/image315.png)의 연결(concat) 주입과 ![](images/image314.png), ![](images/image316.png) (![](images/image377.png))가 적용된 샌드위치 루프 ![](images/image313.png) | 3.5B / 800B 토큰 (4,096 MI250X) | 루프 수가 증가함에 따라 ![](images/image378.png): ARC-Easy 49.07%![](images/image275.png)69.91%, HellaSwag 43.46%![](images/image275.png)65.21%, GSM8K CoT ![](images/image275.png)42.08%; MT-Bench (5.86) 성능 저하 없이 4개 슬롯에 걸친 제로샷 KV 공유284 |
| **Ouro-1.4B & Ouro-2.6B** (arXiv:2510.25741)286 | 학습 가능한 조기 종료 게이트(ACT gate)를 갖춘 풀스택 루프 (![](images/image317.png)) | 1.4B 및 2.6B / 7.7T 토큰 | **Ouro-1.4B**: MMLU 67.3%, GSM8K 78.9%, MATH-500 82.4%; **Ouro-2.6B**: MMLU 74.6%, MMLU-Pro 55.7%, BBH 80.5%, MATH-500 **90.8%** (최대 12B 규모의 밀집 모델과 대등)286 |
| **PLT & LoopCoder-v2 7B** (arXiv:2510.24824, 2606.18023)33 | Cross-Loop Parallelism (CLP) 파이프라인 \+ 첫 번째 루프의 공유 KV \+ Gated SWA (![](images/image379.png)) | 1.7B 활성 / 7B 밀집 (코드 및 텍스트 18T 토큰) | 순차적 지연 페널티 해소 (![](images/image380.png)에서 오버헤드 +96%![](images/image275.png)\~4%); 2 루프에서 정확도 \+5.0 pp, CLP 위상 이동으로 인해 ![](images/image381.png)에서 포화 진단33 |
| **Inkling 2 Mini** (Thinking Machines, 2026년 11월\)197 | 24개 레이어 ![](images/image382.png)회 적용 샌드위치 \+ AttnRes \+ MoE (8/128) | 전체 26.4B / 고유 활성 3.4B (활성화 5.4B) | 컨텍스트 1,048,576 토큰, Apache 2.0, 블록당 로컬 SWA (1024) 5개 \+ 글로벌 GQA 1개, KV 캐시 192 KiB/토큰197 |
| **LLaDA-8B / LLaDA-MoE** (arXiv:2502.09992)35 | 양방향 마스크드 디퓨전 트랜스포머 (MDM, 가중 ![](images/image318.png) ELBO) | 8B 밀집; 7B-A1B MoE | 동일 FLOPs에서 LLaMA-3 8B와 동등한 성능; Instruct (블록 언마스킹): GSM8K **78.6%**, MATH **42.2%**, CMMLU 69.9%; 역전 저주(reversal curse) 극복57 |
| **Dream 7B** (arXiv:2508.15487)57 | 자기회귀 가중치로 초기화된 이산 디퓨전 LLM | 7B 밀집 | MATH **51.2%**, HumanEval **54.3%**, 강력한 계획 수립 및 양방향 인필링(bidirectional infilling)57 |
| **Mercury Coder Mini / Small** (arXiv:2506.17298)58 | 병렬 토큰 생성을 지원하는 상용 디퓨전 코드 LLM | 비공개 규모 (수조 토큰) | 표준 NVIDIA H100 처리량: Artificial Analysis 측정 기준 **1,109 tok/s** (Mini) 및 **737 tok/s** (Small) (AR 모델 대비 최대 10× 빠름)58 |
| **LoopMDM & Looped UDLM** (arXiv:2605.26106, 2610.30066)56 | 이산 디퓨전 디노이저 내부의 초기-중간 레이어에 대한 선택적 루프 | 125M–170M (NeurIPS 2026\) | FineWeb-Edu에서 **3.34× 더 적은 학습 FLOPs**로 동일한 검증 NLL 도달; GSM8K에서 \+8.5 pp; 적응형 조기 종료로 루프 최대 34.8% 절감56 |

### **표 A.4. 이미지 및 비디오용 시각 인코더와 생성 모델 (2012–2026)**

| 모델 (연도) | 유형 및 핵심 메커니즘 | 규모 / 잠재 압축 | 검증된 품질 및 속도 지표 |
| :---- | :---- | :---- | :---- |
| **AlexNet** (2012) ![](images/image275.png) **ResNet-152** (2015) ![](images/image275.png) **ViT-H/14** (2020)167 | 2D CNN (ReLU+Dropout)에서 잔차 네트워크(residual networks) 및 패치 트랜스포머로의 진화 | 60M ![](images/image275.png) 60M ![](images/image275.png) 632M | ImageNet-1K Top-1 정확도: **63.3%** (AlexNet) ![](images/image275.png) **78.3%** (ResNet-152, 앙상블 Top-5 오류 3.57%) ![](images/image275.png) **88.55%** (ViT-H/14 JFT)177 |
| **SigLIP 2** (2025년 2월, arXiv:2502.14786)300 | 다국어 ViT (109개 언어): Sigmoid 손실 \+ LocCa 디코더 \+ SILC/TIPS \+ NaFlex | 86M (B), 303M (L), 400M (So400m), 1B (g) | ImageNet-1K 제로샷 Top-1: **84.3%** (So400m/16 @ 512px) 및 **85.0%** (ViT-g/16 @ 384px); COCO T2I R@1: B/16 기준 53.2%300 |
| **V-JEPA 2** (2025년 6월, arXiv:2506.09985)59 | 픽셀과 텍스트 없이 비디오 특징을 자기지도 예측 \+ V-JEPA 2-AC | VideoMix22M으로 학습 (384×384 최대 64프레임) | Something-Something v2: **77.3%** Top-1; PerceptionTest: **84.0%**; Epic-Kitchens-100 행동 예측: **39.7 R@5** (상대적 +44%)59 |
| **DINOv3** (2025년 8월, arXiv:2508.10104)301 | 1.7B 이미지 대상 자기 증류(self-distillation) \+ 밀집 패치 맵의 **Gram Anchoring** | 21.6M (ViT-S/16)에서 **7B** (ViT-7B/16)까지 | 동결된 특징의 선형 프로빙: ImageNet-1K **88.0%**, ADE20k 분할 **55.9 mIoU** (DINOv2-g/14는 49.5)301 |
| **ADM** ![](images/image275.png) **LDM-4** ![](images/image275.png) **DiT-XL/2** ![](images/image275.png) **SiT-XL/2 \+ REPA** ![](images/image275.png) **DDT-XL/2**36 | ImageNet 256×256 생성의 진화: 픽셀 U-Net ![](images/image275.png) VAE U-Net ![](images/image275.png) DiT ![](images/image275.png) DINOv2와의 정렬 ![](images/image275.png) 분리형 DiT (decoupled DiT) | 554M / 400M / 675M / 675M / 675M | ImageNet 256×256에서의 FID-50K (CFG 적용, 낮을수록 우수): **4.59** (ADM) ![](images/image275.png) **3.60** (LDM-4) ![](images/image275.png) **2.27** (DiT-XL/2) ![](images/image275.png) **2.06** (SiT-XL/2) ![](images/image275.png) **1.42** (+REPA, 수렴 속도 17.5× 향상) ![](images/image275.png) **1.26** (DDT-XL/2, 2025–2026)36 |
| **FLUX.1** (2024) ![](images/image275.png) **FLUX.2** (2025년 11월, BFL)174 | 잠재 공간 정류 흐름(Latent Rectified Flow) \+ MMDiT; 2번째 버전에서는 VLM Mistral-3 24B \+ 128채널 VAE | 12B (FLUX.1) ![](images/image275.png) 32B (FLUX.2 \[dev\]) | 스텝 수 제어 및 정밀한 타이포그래피를 지원하는 최대 4 MP 통합 생성 및 다중 이미지 편집299 |
| **HunyuanVideo** (2024년 12월\) & **1.5** (2025년 11월\)257 | Dual-to-Single Stream DiT \+ MLLM 텍스트 인코더 \+ Causal 3D-VAE \+ 3D-RoPE | 13B (v1.0, 4×8×8 압축) / **8.3B** (v1.5) | v1.0: 블라인드 테스트에서 모션 품질 66.5% (VRAM 60–80 GB); v1.5: **단일 RTX 4090에서 ~75초** 렌더링 (스텝 증류)297 |
| **Wan 2.1** (2025년 2월\) & **Wan 2.2** (2025년 7월, Apache 2.0)172 | Flow-Matching DiT; 2.2에서는 **SNR 기반 2-전문가 시간적 MoE** 및 압축된 VAE 적용 | **27B-A14B MoE** (4×8×8) 및 **TI2V-5B** (4×16×16) | 오픈 모델 중 미적 품질(Wan-Bench 2.0에서 85.3) 및 VBVR(CogVideoX-1.5의 0.273 대비 0.371) 선두; 5B 모델은 단일 RTX 4090에서 720p@24fps 렌더링172 |
| **LTX-Video** ![](images/image275.png) **LTX-2** ![](images/image275.png) **LTX-2.5** (2026년 8월, Lightricks)259 | 초고압축 Video-VAE (1:192) ![](images/image275.png) 1D/3D-RoPE 교차 어텐션을 갖춘 **비대칭 투스트림(two-stream) 오디오-비디오 DiT** | 2B/13B ![](images/image275.png) 19B (14B V \+ 5B A) ![](images/image275.png) **22B** (+Gemma 4 12B) | 단일 패스로 최대 4K 비디오(Fast 모드에서 최대 20초) 및 24 kHz 스테레오 사운드(대화, 폴리 음향, 립싱크) 동시 생성; FP8 기준 12–24 GB VRAM에서 실행297 |

2026년에 이르러 시각 및 음성 영역 모두에서 생성 모델은 두 가지 근본적인 물리적 한계에 근접했습니다. 즉, 잠재 오토인코더 자체의 재구성 정확도 한계(ImageNet 256×256에서 표준 SD-VAE 기준 rFID \= 1.20)와 실제 인간 대화에서 발화 턴 사이의 자연스러운 휴지기 평균 시간(교차 언어 측정 기준 230 ms)입니다70.  
![](images/image383.png)  
디노이저가 SD-VAE 자체의 1.20에 맞먹는 FID 1.26 임계값에 도달했다는 사실은, 2025년 하반기–2026년 연구 초점이 디퓨전 트랜스포머 자체를 수정하는 것에서 오토인코더의 잠재 공간을 재설계하는 방향—REPA-E를 활용한 VAE의 엔드투엔드 튜닝부터 **FLUX.2-VAE**의 128채널 공간 및 **Wan2.2-VAE**의 고압축 비디오 공간에 이르기까지—으로 이동한 이유를 설명해 줍니다36. 한편 음성 스택에서는 **12.5 Hz**의 초저 프레임 레이트(Mimi, Qwen3-Omni 및 Qwen3-TTS의 80 ms 스텝)로의 전환을 통해 첫 번째 오디오 패킷의 생성을 자기회귀 디코더의 1~2 스텝 안에 맞출 수 있게 되었고, 이에 따라 인터럽션이 포함된 실시간 음성 소통이 타이밍 면에서 사람 간의 대화와 구별되지 않을 수준에 이르렀습니다48.

### **표 A.5. 음성 스택 요약 특성 및 지표: STT (ASR), TTS 및 풀 듀플렉스(Full-Duplex) STS (2020–2026)**

| 시스템 (개발사, 연도) | 분류 및 아키텍처 | 토큰 레이트 / 코덱 | 검증된 정확도, 속도 및 지연 시간 지표 |
| :---- | :---- | :---- | :---- |
| **Conformer** (Google, 2020\)203 | STT Macaron FFN \+ MHSA \+ DepthwiseConv \+ RNN-T 하이브리드 | 25 Hz (4× 서브샘플링) | LibriSpeech test-clean / test-other WER: **2.1% / 4.3%** (LM 미사용), **1.9% / 3.9%** (LM 사용); 10M 버전: 2.7% / 6.3%203 |
| **Whisper Large-v3** (OpenAI, 2022–2023)229 | STT 1.55B 인코더-디코더 트랜스포머 (32+32 레이어, 128-빈 멜) | 50 Hz 인코더 (30초 윈도우) | LibriSpeech test-clean **1.86–2.01% WER**, test-other **4.2–5.0% WER**; FLEURS 99개 언어 평균 ~10.6% WER; 속도 ~145.5 RTFx229 |
| **SenseVoice-Small** (Alibaba, 2024\)263 | STT 비자기회귀(Non-autoregressive) ASR 인코더 \+ 감정(SER) \+ 이벤트 | NAR 엔드투엔드 | Whisper-Large보다 **15× 이상 빠르고** Whisper-Small보다 **5× 빠르며**, 감정 및 음향 이벤트 인식 지원263 |
| **Parakeet-TDT-0.6B-v3 & Canary-1B-v2** (NVIDIA, 2025년 9월\)193 | STT FastConformer (8× 스트라이드) \+ **TDT** (0–4 프레임 스킵) / AED | **12.5 Hz** (80 ms 프레임) | **Parakeet-TDT-0.6B-v3**: 평균 WER 6.32%, 속도 **3,332.7 RTFx** (LLM-ASR 대비 54× 빠름); **Canary-1B-v2**: 25개 언어, 영어 WER 7.15%, 749 RTFx229 |
| **Voxtral / Voxtral Realtime** (Mistral, 2025–2026)316 | STT 네이티브 오디오 LLM (3B/24B, 32K 컨텍스트 \= 40분 \+ 함수 호출) | 스트리밍 인코딩 | Apache 2.0; **Voxtral Realtime**은 **480 ms** 지연 시간에서 오프라인 Whisper와 대등하며, 960 ms에서는 베이스라인들을 능가함316 |
| **GigaAM-v3 & Multilingual** (Sber, 2025–2026)317 | STT Conformer SSL (그래프 밸런싱을 적용한 200만 시간 분량 HuBERT 방식) | 25 Hz (40 ms 스텝) | 저자원 중앙아시아 언어 및 자발적 전화 통화 말뭉치에서 Whisper Large-v3 및 Omnilingual-1B를 능가함317 |
| **Nemotron 3.5 Transcribe** (NVIDIA, 2026년 10월\)348 | STT 병렬 전문가 인코더 (0.6B TDT \+ 동결된 Sortformer) \+ LLM | 30초 청크 (375 프레임, 12.5 Hz) | 65K 토큰 이상에서 축어적(verbatim) 전사 및 서식 지정 전사 동시 수행, 단어 타임스탬프 및 엔드투엔드 화자 분리 (BF16/FP8/NVFP4)348 |
| **CosyVoice 3** (Alibaba, 2025년 5월\)46 | TTS 음성 토큰 AR-LLM \+ Flow-Matching 생성기 \+ DiffRO RL | **25 Hz** 단일 스트림 **FSQ** (MinMo) | CV3-Eval "실환경(in-the-wild)" 참조 벤치마크 선두, 양방향(bi\-streaming) 스트리밍 및 교차 언어 음성 복제46 |
| **Qwen3-TTS** (Alibaba, 2026년 1월\)341 | TTS 듀얼 트랙 LLM (0.6B/1.7B, 500만 시간) \+ 16-코드북 **MTP** | **12.5 Hz** (16 RVQ) 또는 **25 Hz** (DiT) | 인과적(causal) 12.5 Hz 경로에서 첫 오디오 패킷 **~97–100 ms**; CosyVoice 3 대비 ZH$\rightarrow$KO 오류 66% 감소 (WER 14.4 대비 4.82); 10분 이상의 안정적인 발화63 |
| **Kyutai Pocket TTS** (2026년 1월, MIT)315 | 잠재 노이징(latent noising)을 적용한 연속 오디오 LM TTS (1억 파라미터) | GPU 없이 24 kHz 출력 | **2개 CPU 코어(MacBook Air M4)에서 실시간보다 ~6× 빠르게** 실행, 첫 청크 지연 시간 ~200 ms, 음성 복제, 6개 언어344 |
| **Fish Audio S2-Pro** (2026년 3월\)158 | TTS 순차적 Dual-AR (코드북에 대한 Fast AR) \+ GRPO \+ SGLang | 10-코드북 RVQ (DAC 기반) | 80개 이상 언어, **TTFA ~100 ms**, H200에서 **RTF 0.195** (\>3000 tok/s), EmergentTTS-Eval 승률 81.88% (준언어적 표현 91.61%)55 |
| **Moshi \+ Mimi** (Kyutai, 2024년 10월\)26 | STS 풀 듀플렉스 RQ-Transformer (7B Helium \+ Depth Tr.) \+ Inner Monologue | **Mimi: 12.5 Hz**, 8 RVQ, **1.1 kbit/s** | 최초의 오픈 풀 듀플렉스 STS: 이론상 **160 ms** / 실제 **200 ms** 지연 시간; 스트리밍 TTS WER 4.7%, ASR WER 5.7%26 |
| **Qwen3-Omni & 3.5-Omni** (Alibaba, 2025–2026)303 | STS 옴니모달 **Thinker–Talker MoE** \+ **AuT** 인코더 \+ 인과적 Code2Wav | **12.5 Hz** RVQ \+ MTP (3.5에서는 ARIA) | 오디오 대화 지연 시간 **234 ms** (오디오+비디오 547 ms), 텍스트 MMLU (81.69%) 하락 없이 36개 오디오 벤치마크 중 32개에서 오픈 SOTA 달성304 |
| **NVIDIA PersonaPlex 7B** (2026년 1월\)68 | 고정된 하이브리드 프롬프트(텍스트+음성)를 갖춘 STS 풀 듀플렉스 (Moshi \+ Mimi 기반) | **12.5 Hz** Mimi (2,048 프레임 윈도우) | Full-Duplex-Bench 자연스러움 DMOS **3.90 ± 0.15** (Gemini 3.72, Moshi 3.11 대비), 복제 음성 유사도 SSIM **0.57**68 |
| **NemotronLabs VoiceChat** (NVIDIA, 2026년 9월\)69 | STS 풀 듀플렉스 디코더 \+ 스트리밍 인코더 \+ 보조 RNN-T 분기 \+ **도구 호출(Tool Calling)** | 스트리밍 병렬 출력 | Full-Duplex-Bench 1.0: **100% 인터럽션 처리**, 응답 품질 4.33/5; FDB 1.5: 추임새(interjections) 후 **93% 발화 복귀**; FDB 3.0: **도구 선택 F1 82.5%**69 |
### **표 A.6. 신경망 아키텍처 및 커널의 주요 오픈 리포지토리 레지스트리 (오픈소스 생태계)**

| 도메인 | 리포지토리 (GitHub / 조직) | 라이선스 | 구현된 메커니즘 및 엔지니어링 가치 |
| :---- | :---- | :---- | :---- |
| **LLM 아키텍처 카탈로그** | rasbt/llm-architecture-gallery197 | Apache-2.0 | 132개의 최신 LLM 아키텍처를 위한 models.yml 메타데이터, 다이어그램 및 메모리 계산기 (2026년 11월 업데이트\) |
| **어텐션 커널 (Hopper / Blackwell)** | Dao-AILab/flash-attention223 | BSD-3 | Python CuTe-DSL로 구현된 FlashAttention-1/2/3 및 **FlashAttention-4** (조건부 온라인 소프트맥스, 비동기 B200 파이프라인) |
| **잠재 및 희소 어텐션 \+ MoE** | deepseek-ai/DeepSeek-V3, DeepSeek-V3.2-Exp, FlashMLA, DeepEP, DeepGEMM50 | MIT | MLA, DeepSeek Sparse Attention (DSA), FP8 GEMM 및 서버 간 전문가 라우팅의 참조 구현 |
| **Birkhoff 다양체 상의 하이퍼 커넥션** | tokenbender/mHC-manifold-constrained-hyper-connections384 | MIT | Sinkhorn–Knopp 투영을 적용한 DeepSeek **mHC** (arXiv:2512.24880) 연구 구현 |
| **선형 어텐션 및 델타 네트워크** | fla-org/flash-linear-attention9 | MIT | **Gated DeltaNet**, **GDN-2**, **Kimi Delta Attention (KDA)**, GLA, RetNet, RWKV-7 및 **AttnRes**를 위한 고속 Triton / TileLang 커널 |
| **상태 공간 모델 (SSM)** | state-spaces/mamba (s4)207 | Apache-2.0 | **S4**, **S4D**, **Mamba-1**, **Mamba-2 (SSD)** 및 **Mamba-3 (MIMO \+ Complex RoPE)**를 위한 공식 CUDA 스캐너 및 블록 |
| **행렬 LSTM 및 동적 RNN** | NX-AI/xlstm, mlstm\_kernels; BlinkDL/RWKV-LM175 | Apache-2.0 | **mLSTM / xLSTM 7B**를 위한 Triton/CUDA 커널 및 **RWKV-5/6/7 ("Goose")**의 동적 상태 진화 |
| **순환 깊이 및 루프형 LM** | seal-rg/recurrent-pretraining (Huginn); rkstgr/LoopLM (Ouro)42 | Apache-2.0 | **Huginn-0125**의 순환 깊이 사전학습 및 루프형 **Ouro** 모델에서의 적응형 조기 종료 |
| **추론 시 고속 가중치 학습** | a1600012888/LaCT; nikhilvyas/SOAP192 | MIT | 순수 PyTorch로 구현된 대형 청크 테스트 시간 학습 **LaCT** 및 2차 전처리기 **SOAP** |
| **확산 LLM 및 최신 인코더** | ML-GSAI/LLaDA; AnswerDotAI/ModernBERT; google-research/big\_vision186 | MIT / Apache-2.0 | 마스크드 텍스트 확산 모델 **LLaDA-8B / MoE**, 장문 컨텍스트 인코더 **ModernBERT** 및 **SigLIP 2** |
| **이미지 및 오디오-비디오 DiT 생성** | CompVis/latent-diffusion, black-forest-labs/flux, Wan-Video/Wan2.2, Tencent-Hunyuan/HunyuanVideo-1.5, Lightricks/LTX-2296 | Apache-2.0 / 상용 | 최초의 LDM부터 MoE 비디오 생성기 **Wan 2.2** 및 동기식 오디오-비디오 **LTX-2 / LTX-2.5**에 이르는 전체 스택 |
| **음성 및 전이중 스택** | kyutai-labs/moshi, kyutai-labs/pocket-tts, NVIDIA/personaplex, NVIDIA/NeMo, QwenLM/Qwen3-Omni, QwenLM/Qwen3-TTS, FunAudioLLM/CosyVoice, fishaudio/fish-speech, salute-developers/GigaAM26 | MIT / Apache-2.0 | **Mimi** 코덱, 전이중(full-duplex) **Moshi** 및 **PersonaPlex**, **FastConformer / TDT** 디코더, 옴니 모델 **Qwen3-Omni** 및 CPU 합성 **Pocket TTS** |
## **부록 B. 모든 핵심 메커니즘의 참조 프로그램 목록**

아래에는 1958–2027년 장에서 다룬 열 개 영역 모두의 핵심 수학적 메커니즘을 구현한 열두 개의 독립 실행형 Python (torch) 모듈이 제시되어 있습니다.

### **목록 B.1. 퍼셉트론(1958)과 역방향 모드 자동 미분 엔진(1970–1986)**

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RosenblattPerceptron:
    """1958–1962: Novikoff의 수렴 한계 (R/gamma)^2를 갖는 Rosenblatt의 선형 퍼셉트론."""
    def __init__(self, dim: int, lr: float = 1.0):
        self.w = torch.zeros(dim)
        self.b = torch.zeros(1)
        self.lr = lr

    def fit_step(self, x: torch.Tensor, y: float) -> bool:
        margin = y * (torch.dot(self.w, x) + self.b)
        if margin <= 0.0:
            self.w = self.w + self.lr * y * x
            self.b = self.b + self.lr * y
            return True
        return False

class ScalarNode:
    """1970, 1976, 1986: 역방향 모드 자동 미분 (Linnainmaa / Rumelhart et al.)."""
    def __init__(self, val: float, parents: tuple = ()):
        self.val = float(val)
        self.grad = 0.0
        self._parents = parents

    def __add__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val + other.val, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other: "ScalarNode") -> "ScalarNode":
        return ScalarNode(self.val * other.val, ((self, other.val), (other, self.val)))

    def tanh(self) -> "ScalarNode":
        t = math.tanh(self.val)
        return ScalarNode(t, ((self, 1.0 - t * t),))

    def backward(self) -> None:
        topo, visited = [], set()

        def build(node: "ScalarNode") -> None:
            if node not in visited:
                visited.add(node)
                for parent, _ in node._parents:
                    build(parent)
                topo.append(node)

        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            for parent, local_deriv in node._parents:
                parent.grad += node.grad * local_deriv
```

### **목록 B.2. Transformer++의 기본 블록: RMSNorm(2019), SwiGLU(2020) 및 Conformer 블록(2020)**

```python
class RMSNorm(nn.Module):
    """2019: 평균 중심화 없는 제곱평균제곱근 계층 정규화 (Zhang & Sennrich)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight

class SwiGLUFFN(nn.Module):
    """2020: 게이트 완전 연결 서브네트워크 SwiGLU (Shazeer)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class ConformerConvModule(nn.Module):
    """2020: Conformer / FastConformer의 합성곱 모듈 (Pointwise GLU -> Depthwise Conv1d -> SiLU)."""
    def __init__(self, d_model: int, kernel_size: int = 15):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                            padding=kernel_size // 2, groups=d_model)
        self.gn = nn.GroupNorm(1, d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw_in(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        h = self.pw_out(F.silu(self.gn(self.dw(h)))).transpose(1, 2)
        return x + h
```

### **목록 B.3. 게이트 메모리의 진화: 망각 게이트가 있는 LSTM(1997–2000) 대 xLSTM의 mLSTM(2024–2025)**

```python
class ForgetGateLSTMCell(nn.Module):
    """1997–2000: 상수 오차 회전목마(CEC)와 망각 게이트를 갖춘 고전적 LSTM 셀."""
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.proj = nn.Linear(d_in + d_hid, 4 * d_hid)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        i, f, o, g = self.proj(torch.cat([x_t, h_prev], dim=-1)).chunk(4, dim=-1)
        c_t = torch.sigmoid(f) * c_prev + torch.sigmoid(i) * torch.tanh(g)
        h_t = torch.sigmoid(o) * torch.tanh(c_t)
        return h_t, c_t

class MatrixLSTMCell(nn.Module):
    """2024–2025: 행렬 메모리 C_t와 게이트의 소프트 캐핑(soft-capping)을 갖춘 xLSTM 7B의 mLSTM 셀."""
    def __init__(self, d_model: int, d_head: int = 64, softcap: float = 15.0):
        super().__init__()
        self.scale = d_head ** -0.5
        self.softcap = softcap
        self.wq = nn.Linear(d_model, d_head, bias=False)
        self.wk = nn.Linear(d_model, d_head, bias=False)
        self.wv = nn.Linear(d_model, d_head, bias=False)
        self.gates = nn.Linear(d_model, 2)
        self.wo = nn.Linear(d_model, d_head, bias=False)

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return self.softcap * torch.tanh(x / self.softcap)

    def step(self, x_t: torch.Tensor, C_prev: torch.Tensor, n_prev: torch.Tensor, m_prev: torch.Tensor):
        q = self.wq(x_t).unsqueeze(-1)
        k = (self.wk(x_t) * self.scale).unsqueeze(-1)
        v = self.wv(x_t).unsqueeze(-1)
        raw_i, raw_f = self._cap(self.gates(x_t)).chunk(2, dim=-1)
        log_f = -F.softplus(-raw_f).unsqueeze(-1)
        log_i = raw_i.unsqueeze(-1)

        m_t = torch.maximum(log_f + m_prev, log_i)
        i_t = torch.exp(log_i - m_t)
        f_t = torch.exp(log_f + m_prev - m_t)

        C_t = f_t * C_prev + i_t * (v @ k.transpose(-1, -2))
        n_t = f_t * n_prev + i_t * k
        denom = torch.clamp((n_t.transpose(-1, -2) @ q).abs(), min=1.0)
        h_tilde = (C_t @ q) / denom
        h_t = torch.sigmoid(self.wo(x_t)) * h_tilde.squeeze(-1)
        return h_t, C_t, n_t, m_t
```

### **목록 B.4. 행렬 옵티마이저: Newton–Schulz 반복과 QK-Clip을 사용하는 Muon(2024–2026) 및 SOAP(2024–2025)**

```python
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """2024–2026: Muon 옵티마이저에서 모멘텀 행렬의 5단계 다항식 직교화."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X

@torch.no_grad()
def apply_qk_clip(wq: torch.Tensor, wk: torch.Tensor, max_attn_logit: float, tau: float = 100.0) -> None:
    """2025: Kimi K2의 QK-Clip 어텐션-로짓 안정화 기법 (MuonClip)."""
    if max_attn_logit > tau:
        scale = (tau / max_attn_logit) ** 0.5
        wq.mul_(scale)
        wk.mul_(scale)

class MinimalSOAPStep:
    """2024–2025: SOAP 옵티마이저 스텝 — Shampoo 전처리기(preconditioner)의 고유 기저에서 Adam 실행."""
    def __init__(self, shape: tuple[int, int], lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, precond_freq: int = 10):
        m, n = shape
        self.lr, self.b1, self.b2, self.freq = lr, beta1, beta2, precond_freq
        self.step_idx = 0
        self.L, self.R = torch.zeros(m, m), torch.zeros(n, n)
        self.QL, self.QR = torch.eye(m), torch.eye(n)
        self.exp_avg, self.exp_avg_sq = torch.zeros(m, n), torch.zeros(m, n)

    @torch.no_grad()
    def step(self, W: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        self.step_idx += 1
        self.L.lerp_(G @ G.T, 1.0 - self.b2)
        self.R.lerp_(G.T @ G, 1.0 - self.b2)

        G_rot = self.QL.T @ G @ self.QR
        self.exp_avg.lerp_(G_rot, 1.0 - self.b1)
        self.exp_avg_sq.lerp_(G_rot.pow(2), 1.0 - self.b2)

        step_rot = self.exp_avg / (self.exp_avg_sq.sqrt() + 1e-8)
        W.sub_(self.lr * (self.QL @ step_rot @ self.QR.T))

        if self.step_idx % self.freq == 0:
            _, QL_new = torch.linalg.eigh(self.L + 1e-6 * torch.eye(self.L.size(0), device=G.device))
            _, QR_new = torch.linalg.eigh(self.R + 1e-6 * torch.eye(self.R.size(0), device=G.device))
            self.exp_avg = QL_new.T @ self.QL @ self.exp_avg @ self.QR.T @ QR_new
            self.QL, self.QR = QL_new, QR_new
        return W
```

### **목록 B.5. 현대적 어텐션 스택: p-RoPE(2021/2026), FlashAttention-4 온라인 소프트맥스(2022–2026), MLA(2024) 및 DSA(2025)**

```python
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, p_ratio: float = 0.25) -> torch.Tensor:
    """2021, 2026: 부분 회전 위치 임베딩 p-RoPE (RoFormer / Gemma 4 / Qwen 3.8)."""
    rot_dim = int(x.size(-1) * p_ratio) // 2 * 2
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, x_pass], dim=-1)

def flash_attention_v4_tiled(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                             block_size: int = 64, tau: float = 0.25) -> torch.Tensor:
    """2022–2026: 조건부 재스케일링 건너뛰기를 적용한 블록 단위 온라인 소프트맥스 (FlashAttention-4)."""
    B, H, T, D = Q.shape
    scale = D ** -0.5
    O = torch.zeros_like(Q)
    m = torch.full((B, H, T, 1), -float("inf"), device=Q.device, dtype=Q.dtype)
    ell = torch.zeros((B, H, T, 1), device=Q.device, dtype=Q.dtype)

    for j in range(0, T, block_size):
        Kj = K[:, :, j:j + block_size]
        Vj = V[:, :, j:j + block_size]
        Sj = torch.matmul(Q, Kj.transpose(-1, -2)) * scale

        mj_cand = torch.maximum(m, Sj.amax(dim=-1, keepdim=True))
        need_rescale = (mj_cand - m) > tau
        mj = torch.where(need_rescale, mj_cand, m)
        alpha = torch.where(need_rescale, torch.exp(m - mj), torch.ones_like(m))

        Pj = torch.exp(Sj - mj)
        ell = alpha * ell + Pj.sum(dim=-1, keepdim=True)
        O = alpha * O + torch.matmul(Pj, Vj)
        m = mj
    return O / ell

class MultiHeadLatentAttentionDSA(nn.Module):
    """2024–2026: 경량 top-k DSA 인덱서(DeepSeek-V3.2)를 결합한 압축 MLA 캐시(DeepSeek-V2/V3)."""
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_head: int = 64,
                 d_latent_kv: int = 128, top_k_tokens: int = 64):
        super().__init__()
        self.n_heads, self.d_head, self.top_k = n_heads, d_head, top_k_tokens
        self.wq = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.w_dkv = nn.Linear(d_model, d_latent_kv, bias=False)
        self.w_uk = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.w_uv = nn.Linear(d_latent_kv, n_heads * d_head, bias=False)
        self.idx_q = nn.Linear(d_model, 32, bias=False)
        self.idx_k = nn.Linear(d_latent_kv, 32, bias=False)
        self.wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        c_kv = self.w_dkv(h)
        q = self.wq(h).view(B, T, self.n_heads, self.d_head)

        k_sel = min(self.top_k, T)
        idx_scores = torch.matmul(self.idx_q(h), self.idx_k(c_kv).transpose(-1, -2))
        causal = torch.triu(torch.full((T, T), -float("inf"), device=h.device), diagonal=1)
        _, top_indices = torch.topk(idx_scores + causal, k=k_sel, dim=-1)

        c_selected = c_kv.unsqueeze(1).expand(B, T, T, -1).gather(
            2, top_indices.unsqueeze(-1).expand(-1, -1, -1, c_kv.size(-1))
        )
        k = self.w_uk(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)
        v = self.w_uv(c_selected).view(B, T, k_sel, self.n_heads, self.d_head)

        attn_logits = torch.einsum("bthd,btkhd->bthk", q, k) * (self.d_head ** -0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)
        out = torch.einsum("bthk,btkhd->bthd", attn_weights, v).reshape(B, T, -1)
        return self.wo(out)
```

### **목록 B.6. 페널티 없는 손실 균형 조정을 갖춘 희소 Normalized LatentMoE(2024–2026)**

```python
class NormalizedLatentMoE(nn.Module):
    """2024–2026: Aux-Loss-Free MoE (DeepSeek-V3)와 Normalized LatentMoE (Nemotron 3 / Kimi K3)의 결합."""
    def __init__(self, d_model: int = 512, d_latent: int = 192, n_routed: int = 16,
                 top_k: int = 4, d_expert: int = 256, bias_lr: float = 1e-3):
        super().__init__()
        self.top_k, self.bias_lr = top_k, bias_lr
        self.down_proj = nn.Linear(d_model, d_latent, bias=False)
        self.up_proj = nn.Linear(d_latent, d_model, bias=False)
        self.post_agg_norm = RMSNorm(d_latent)

        self.router = nn.Linear(d_model, n_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_routed))

        self.shared_expert = SwiGLUFFN(d_model, 2 * d_expert)
        self.experts = nn.ModuleList([SwiGLUFFN(d_latent, d_expert) for _ in range(n_routed)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        z_flat = self.down_proj(x_flat)

        scores = torch.sigmoid(self.router(x_flat))
        _, top_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        weights = torch.gather(scores, 1, top_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=len(self.experts)).float()
                self.expert_bias.add_(self.bias_lr * torch.sign(counts.mean() - counts))

        agg_latent = torch.zeros_like(z_flat)
        for i, expert in enumerate(self.experts):
            tok_ids, slot_ids = torch.where(top_idx == i)
            if tok_ids.numel() > 0:
                agg_latent.index_add_(0, tok_ids, expert(z_flat[tok_ids]) * weights[tok_ids, slot_ids, None])

        routed_out = self.up_proj(self.post_agg_norm(agg_latent))
        return (routed_out + self.shared_expert(x_flat)).view(B, T, D)
```

### **목록 B.7. 선형 델타 네트워크 및 SSM: Gated DeltaNet / KDA(2024–2026) 및 Mamba-3 MIMO RoPE-SSM(2026)**

```python
class KimiDeltaAttentionLayer(nn.Module):
    """2024–2026: 유계(bounded) 채널별 감쇠를 갖는 Gated DeltaNet / Kimi Delta Attention (KDA)."""
    def __init__(self, d_model: int = 256, d_k: int = 64, d_v: int = 64, g_min: float = -4.0):
        super().__init__()
        self.d_k, self.d_v, self.g_min = d_k, d_v, g_min
        self.wq = nn.Linear(d_model, d_k, bias=False)
        self.wk = nn.Linear(d_model, d_k, bias=False)
        self.wv = nn.Linear(d_model, d_v, bias=False)
        self.w_beta = nn.Linear(d_model, 1)
        self.w_decay = nn.Linear(d_model, d_k)
        self.w_gate = nn.Linear(d_model, d_v)
        self.wo = nn.Linear(d_v, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = F.normalize(self.wq(x), dim=-1)
        k = F.normalize(self.wk(x), dim=-1)
        v = self.wv(x)
        beta = torch.sigmoid(self.w_beta(x)).unsqueeze(-1)
        alpha = torch.exp(self.g_min * torch.sigmoid(self.w_decay(x)))

        S = torch.zeros(B, self.d_v, self.d_k, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            S_pred = S * alpha[:, t].unsqueeze(1)
            k_t = k[:, t].unsqueeze(-1)
            v_t = v[:, t].unsqueeze(-1)
            residual = v_t - torch.matmul(S_pred, k_t)
            S = S_pred + beta[:, t] * torch.matmul(residual, k_t.transpose(-1, -2))
            y_t = torch.matmul(S, q[:, t].unsqueeze(-1)).squeeze(-1)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1) * F.silu(self.w_gate(x))
        return self.wo(y), S

class Mamba3MIMOCell(nn.Module):
    """2026: Mamba-3 핵심 구조 — 사다리꼴 이산화, 상태 내 RoPE 회전 및 MIMO 랭크 R."""
    def __init__(self, d_model: int = 256, state_dim: int = 64, mimo_rank: int = 4):
        super().__init__()
        self.N, self.R = state_dim, mimo_rank
        self.w_x = nn.Linear(d_model, d_model * mimo_rank, bias=False)
        self.w_bc = nn.Linear(d_model, 2 * state_dim * mimo_rank)
        self.w_dt_lam = nn.Linear(d_model, 2)
        self.w_theta = nn.Linear(d_model, state_dim // 2)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _rotate(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[..., ::2], v[..., 1::2]
        return torch.stack([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1).flatten(-2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        H = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        prev_u_proj = torch.zeros(B, D, self.N, device=u.device, dtype=u.dtype)
        outs = []

        for t in range(T):
            ut = u[:, t]
            dt_raw, lam_raw = self.w_dt_lam(ut).chunk(2, dim=-1)
            dt = F.softplus(dt_raw).unsqueeze(-1)
            lam = torch.sigmoid(lam_raw).unsqueeze(-1)
            alpha = torch.exp(-dt)

            theta = self.w_theta(ut)
            cos, sin = torch.cos(theta).unsqueeze(1), torch.sin(theta).unsqueeze(1)

            x_r = self.w_x(ut).view(B, D, self.R)
            b_r, c_r = self.w_bc(ut).chunk(2, dim=-1)
            b_r = b_r.view(B, self.R, self.N)
            c_r = c_r.view(B, self.N, self.R)

            cur_u_proj = dt * torch.matmul(x_r, b_r)
            H_rot = self._rotate(H, cos, sin)
            H = alpha * H_rot + (1.0 - lam) * alpha * prev_u_proj + lam * cur_u_proj
            prev_u_proj = cur_u_proj

            yt = torch.matmul(H, c_r).mean(dim=-1)
            outs.append(yt)
        return self.wo(torch.stack(outs, dim=1))
```
### **리스팅 B.8. 깊이 토폴로지: mHC 하이퍼 연결(2025–2026), Attention Residuals(2026) 및 테스트 타임 트레이닝(Test-Time Training, 2024–2025)**

```python
def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """1967 / 2025: 이중 확률 행렬의 Birkhoff polytope 위로의 행렬 사영 (mHC)."""
    P = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    for _ in range(iters):
        P = P / (P.sum(dim=-1, keepdim=True) + eps)
        P = P / (P.sum(dim=-2, keepdim=True) + eps)
    return P

class ManifoldHyperConnectionBlock(nn.Module):
    """2025–2026: 다양체 제약 하이퍼 연결(Manifold-Constrained Hyper-Connections) 계층 (DeepSeek mHC, arXiv:2512.24880)."""
    def __init__(self, d_model: int, n_streams: int = 4):
        super().__init__()
        self.h_res_logits = nn.Parameter(torch.eye(n_streams) * 2.0)
        self.h_pre_logits = nn.Parameter(torch.zeros(n_streams))
        self.h_post_logits = nn.Parameter(torch.zeros(n_streams))
        self.norm = RMSNorm(d_model)
        self.sublayer = SwiGLUFFN(d_model, 2 * d_model)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        H_res = sinkhorn_knopp_birkhoff(self.h_res_logits)
        h_pre = F.softmax(self.h_pre_logits, dim=0)
        h_post = F.softplus(self.h_post_logits)

        layer_in = torch.einsum("n,btnd->btd", h_pre, streams)
        layer_out = self.sublayer(self.norm(layer_in))
        mixed = torch.einsum("mn,btnd->btmd", H_res, streams)
        return mixed + torch.einsum("m,btd->btmd", h_post, layer_out)

class AttentionResidualAggregator(nn.Module):
    """2026: Attention Residuals (AttnRes, Kimi K3, arXiv:2603.15031) — 깊이(depth) 축을 따라 수행되는 어텐션."""
    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Parameter(torch.randn(d_model) * 0.02)
        self.k_norm = RMSNorm(d_model)

    def forward(self, block_history: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(block_history, dim=2)
        keys = self.k_norm(stacked)
        scores = torch.einsum("d,btmd->btm", self.q_proj, keys) * (stacked.size(-1) ** -0.5)
        weights = F.softmax(scores, dim=-1)
        return torch.einsum("btm,btmd->btd", weights, stacked)

class LargeChunkTTTLayer(nn.Module):
    """2024–2025: 추론 시 청크 단위(chunkwise) 고속 가중치(fast-weight) 학습 (TTT / Titans / LaCT)."""
    def __init__(self, d_model: int = 256, inner_lr: float = 0.1):
        super().__init__()
        self.inner_lr = inner_lr
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.w_fast_init = nn.Parameter(torch.eye(d_model) * 0.1)

    def forward(self, x: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
        B, T, D = x.shape
        W_fast = self.w_fast_init.unsqueeze(0).expand(B, D, D).clone()
        outs = []
        for s in range(0, T, chunk_size):
            xc = x[:, s:s + chunk_size]
            qc, kc, vc = self.wq(xc), F.normalize(self.wk(xc), dim=-1), self.wv(xc)
            outs.append(torch.matmul(qc, W_fast.transpose(-1, -2)))
            err = torch.matmul(kc, W_fast.transpose(-1, -2)) - vc
            grad_w = torch.matmul(err.transpose(-1, -2), kc) / xc.size(1)
            W_fast = W_fast - self.inner_lr * grad_w
        return torch.cat(outs, dim=1)
```

### **리스팅 B.9. 순환 깊이(루프) 신경망: ACT가 적용된 Looped Transformer(2025) 및 PLT 파이프라인(2025–2026)**

```python
class LoopedTransformerACT(nn.Module):
    """2025–2026: 순환 깊이(recurrent depth), 입력 주입(input injection), ACT 게이트를 갖춘 모델 (Huginn / Ouro)."""
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 4,
                 core_layers: int = 2, max_loops: int = 4):
        super().__init__()
        self.max_loops = max_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.inject_proj = nn.Linear(2 * d_model, d_model)
        self.core = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(core_layers)
        ])
        self.exit_gate = nn.Linear(d_model, 1)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, n_loops: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        R = n_loops or self.max_loops
        e = self.emb(idx)
        s = e
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)

        remaining_prob = torch.ones(B, T, 1, device=idx.device)
        weighted_state = torch.zeros_like(e)
        halt_probs = []

        for r in range(R):
            h = self.inject_proj(torch.cat([s, e], dim=-1))
            for layer in self.core:
                h = layer(h, src_mask=causal_mask, is_causal=True)
            s = h
            p_r = torch.sigmoid(self.exit_gate(s)) if r < R - 1 else torch.ones_like(remaining_prob)
            step_weight = remaining_prob * p_r
            weighted_state = weighted_state + step_weight * s
            remaining_prob = remaining_prob * (1.0 - p_r)
            halt_probs.append(step_weight)

        return self.head(self.norm(weighted_state)), torch.cat(halt_probs, dim=-1)

class ParallelLoopCoreSimulator(nn.Module):
    """2025–2026: 교차 루프 병렬화(Cross-Loop Parallelism) 파이프라인 (PLT, Wu et al.): R회 루프에 대해 토큰당 1 패스."""
    def __init__(self, d_model: int = 256, n_loops: int = 3):
        super().__init__()
        self.R = n_loops
        self.shared_block = nn.Sequential(RMSNorm(d_model), SwiGLUFFN(d_model, 2 * d_model))

    def decode_pipeline(self, token_embs: torch.Tensor) -> torch.Tensor:
        B, T, _ = token_embs.shape
        states = [[None for _ in range(self.R + 1)] for _ in range(T)]
        for t in range(T):
            states[t][0] = token_embs[:, t]

        for s in range(T + self.R - 1):
            active_coords = [
                (s - r, r) for r in range(self.R) if 0 <= (s - r) < T and states[s - r][r] is not None
            ]
            if active_coords:
                batch_in = torch.stack([states[tok][lp] for tok, lp in active_coords], dim=1)
                batch_out = batch_in + self.shared_block(batch_in)
                for idx, (tok, lp) in enumerate(active_coords):
                    states[tok][lp + 1] = batch_out[:, idx]

        return torch.stack([states[t][self.R] for t in range(T)], dim=1)
```

### **리스팅 B.10. REPA를 적용한 연속 Rectified Flow(2022–2026) 및 이산 마스크 확산 LLaDA(2025)**

```python
def rectified_flow_repa_loss(dit_step_fn, proj_mlp: nn.Module, x_0: torch.Tensor,
                             dino_clean_feats: torch.Tensor, repa_weight: float = 0.5) -> torch.Tensor:
    """2022–2026: 결합 Flow Matching + REPA 손실 (은닉층과 DINOv2/v3의 정렬)."""
    B = x_0.size(0)
    t = torch.sigmoid(torch.randn(B, device=x_0.device))
    t_view = t.view(B, *([1] * (x_0.ndim - 1)))

    noise = torch.randn_like(x_0)
    x_t = (1.0 - t_view) * x_0 + t_view * noise
    v_pred, mid_hidden = dit_step_fn(x_t, t)

    fm_loss = F.mse_loss(v_pred, noise - x_0)
    aligned = F.normalize(proj_mlp(mid_hidden), dim=-1)
    target = F.normalize(dino_clean_feats.detach(), dim=-1)
    repa_loss = -(aligned * target).sum(dim=-1).mean()
    return fm_loss + repa_weight * repa_loss

def llada_masked_diffusion_loss(bidir_transformer: nn.Module, clean_ids: torch.Tensor,
                                mask_token_id: int, eps: float = 1e-3) -> torch.Tensor:
    """2024–2026: 이산 마스크 확산(discrete masked diffusion)의 엄격한 1/t 가중 ELBO 손실 (MDLM / LLaDA)."""
    B, L = clean_ids.shape
    t = eps + (1.0 - eps) * torch.rand(B, 1, device=clean_ids.device)
    mask = torch.rand(B, L, device=clean_ids.device) < t
    noisy_ids = torch.where(mask, mask_token_id, clean_ids)

    logits = bidir_transformer(noisy_ids)
    tok_nll = F.cross_entropy(logits.transpose(1, 2), clean_ids, reduction="none")
    weighted_nll = (tok_nll * mask.float()) / t
    return weighted_nll.sum(dim=-1).mean() / L
```

### **리스팅 B.11. 추론 및 크리틱 없는(critic-free) 정렬을 위한 학습: DPO(2023) 및 GRPO(2024–2026)**

```python
def dpo_preference_loss(policy_w_logp: torch.Tensor, policy_l_logp: torch.Tensor,
                        ref_w_logp: torch.Tensor, ref_l_logp: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """2023: 직접 선호도 최적화(Direct Preference Optimization), DPO (Rafailov et al.)."""
    logits = (policy_w_logp - ref_w_logp) - (policy_l_logp - ref_l_logp)
    return -F.logsigmoid(beta * logits).mean()

def grpo_policy_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                     rewards: torch.Tensor, resp_mask: torch.Tensor,
                     clip_eps: float = 0.2, kl_beta: float = 0.04) -> torch.Tensor:
    """2024–2026: 그룹 상대 정책 최적화(Group Relative Policy Optimization) (DeepSeekMath / DeepSeek-R1 / Qwen3 / GLM-5)."""
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, keepdim=True) + 1e-6
    advantages = ((rewards - mean_r) / std_r).unsqueeze(-1)

    ratio = torch.exp(logp_new - logp_old.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

    log_ratio_ref = logp_ref.detach() - logp_new
    kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_tok_obj = torch.minimum(surr1, surr2) - kl_beta * kl_per_tok
    return -(per_tok_obj * resp_mask).sum() / (resp_mask.sum() + 1e-6)
```

### **리스팅 B.12. 전체 음성 스택: CTC(2006), RVQ 및 FSQ(2021–2025), TDT(2023), 그리고 Moshi / PersonaPlex의 전이중(Full-Duplex) 스텝(2024–2026)**

```python
def ctc_forward_log_likelihood(log_probs: torch.Tensor, targets: list[int], blank: int = 0) -> torch.Tensor:
    """2006: 로그 공간에서의 CTC 정확한 동적 계획법 전방(forward) 알고리즘 (Graves et al.)."""
    ext = [blank]
    for y in targets:
        ext.extend([y, blank])
    L_ext, T_steps = len(ext), log_probs.size(0)
    alpha = log_probs.new_full((T_steps, L_ext), -float("inf"))
    alpha[0, 0] = log_probs[0, ext[0]]
    if L_ext > 1:
        alpha[0, 1] = log_probs[0, ext[1]]

    for t in range(1, T_steps):
        for s in range(L_ext):
            prev = [alpha[t - 1, s]]
            if s >= 1:
                prev.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                prev.append(alpha[t - 1, s - 2])
            alpha[t, s] = torch.logsumexp(torch.stack(prev), dim=0) + log_probs[t, ext[s]]

    end_terms = [alpha[-1, -1]] + ([alpha[-1, -2]] if L_ext > 1 else [])
    return torch.logsumexp(torch.stack(end_terms), dim=0)

class ResidualVQTokenizer(nn.Module):
    """2021–2026: 오디오의 잔차 벡터 양자화(Residual vector quantization), RVQ (SoundStream / EnCodec / Mimi / Qwen3-TTS)."""
    def __init__(self, d_latent: int = 128, n_codebooks: int = 8, codebook_size: int = 2048):
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, d_latent) for _ in range(n_codebooks)])

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, z_q_total, codes_all, commit_loss = z, torch.zeros_like(z), [], z.new_zeros(())
        for cb in self.codebooks:
            dist = residual.pow(2).sum(-1, keepdim=True) - 2 * (residual @ cb.weight.t()) + cb.weight.pow(2).sum(-1)
            idx = dist.argmin(dim=-1)
            q = cb(idx)
            commit_loss = commit_loss + F.mse_loss(residual, q.detach()) + 0.25 * F.mse_loss(residual.detach(), q)
            z_q_total = z_q_total + (residual + (q - residual).detach())
            residual = residual - q.detach()
            codes_all.append(idx)
        return z_q_total, torch.stack(codes_all, dim=-1), commit_loss

class FiniteScalarQuantizer(nn.Module):
    """2023–2025: 스트레이트 스루 그래디언트(straight-through gradient)를 사용하는 코드북 없는 스칼라 양자화 FSQ (CosyVoice 3)."""
    def __init__(self, d_in: int = 256, levels: list[int] = [8, 5, 5, 5]):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))
        self.proj_down = nn.Linear(d_in, len(levels))
        self.proj_up = nn.Linear(len(levels), d_in)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half_w = (self.levels - 1.0) * 0.5
        z = torch.tanh(self.proj_down(h)) * half_w
        z_q = z + (torch.round(z) - z).detach()
        bases = torch.cumprod(torch.cat([torch.ones(1, device=h.device), self.levels[:-1]]), dim=0)
        indices = ((torch.round(z) + half_w) * bases).long().sum(dim=-1)
        return self.proj_up(z_q), indices

@torch.no_grad()
def tdt_frame_skipping_greedy_decode(enc_frames: torch.Tensor, pred_step_fn, joiner_fn,
                                     blank_id: int = 0, durations: tuple = (0, 1, 2, 3, 4)) -> list[int]:
    """2023–2026: 프레임 스키핑(frame skipping)을 적용한 Token-and-Duration Transducer 디코딩 (Parakeet-TDT)."""
    T_frames = enc_frames.size(0)
    t, pred_state, transcript, last_tok = 0, None, [], blank_id
    while t < T_frames:
        pred_vec, cand_state = pred_step_fn(last_tok, pred_state)
        tok_logits, dur_logits = joiner_fn(enc_frames[t], pred_vec)
        tok = int(tok_logits.argmax().item())
        skip = durations[int(dur_logits.argmax().item())]
        if tok != blank_id:
            transcript.append(tok)
            last_tok, pred_state = tok, cand_state
            t += max(1, skip) if skip > 0 else 1
        else:
            t += max(1, skip)
    return transcript

class FullDuplexRQStep(nn.Module):
    """2024–2026: 전이중(full-duplex) Moshi / PersonaPlex 모델의 단일 80ms 스텝(12.5 Hz)."""
    def __init__(self, d_temporal: int = 512, d_depth: int = 256, n_cb: int = 8,
                 text_vocab: int = 4096, audio_vocab: int = 2048):
        super().__init__()
        self.n_cb = n_cb
        self.user_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.agent_embs = nn.ModuleList([nn.Embedding(audio_vocab, d_temporal) for _ in range(n_cb)])
        self.text_emb = nn.Embedding(text_vocab, d_temporal)

        self.temporal_cell = nn.GRUCell(d_temporal, d_temporal)
        self.inner_monologue_head = nn.Linear(d_temporal, text_vocab)
        self.to_depth = nn.Linear(d_temporal, d_depth)
        self.depth_cell = nn.GRUCell(d_depth, d_depth)
        self.cb_emb_depth = nn.ModuleList([nn.Embedding(audio_vocab, d_depth) for _ in range(n_cb)])
        self.cb_heads = nn.ModuleList([nn.Linear(d_depth, audio_vocab) for _ in range(n_cb)])

    def step_80ms(self, user_codes_t: torch.Tensor, prev_agent_codes: torch.Tensor,
                  prev_text_tok: torch.Tensor, h_temporal: torch.Tensor):
        u_sum = sum(emb(user_codes_t[:, q]) for q, emb in enumerate(self.user_embs))
        a_sum = sum(emb(prev_agent_codes[:, q]) for q, emb in enumerate(self.agent_embs))
        h_temporal = self.temporal_cell(u_sum + a_sum + self.text_emb(prev_text_tok), h_temporal)
        agent_text_tok = self.inner_monologue_head(h_temporal).argmax(dim=-1)

        h_d = self.to_depth(h_temporal)
        d_in = self.cb_emb_depth[0](agent_text_tok % self.cb_heads[0].out_features)
        agent_codes_out = []
        for q in range(self.n_cb):
            h_d = self.depth_cell(d_in, h_d)
            code_q = self.cb_heads[q](h_d).argmax(dim=-1)
            agent_codes_out.append(code_q)
            d_in = self.cb_emb_depth[q](code_q)

        return agent_text_tok, torch.stack(agent_codes_out, dim=-1), h_temporal
```
## **부록 C. 모노그래프의 내용 중 basalt가 이미 지원하는 항목**

이 부록은 모노그래프가 이정표로 다루는 모델 유형과 메커니즘(대부분 2012–2027년, 그리고 basalt가 기반으로 삼는 기초 요소들)을 2026-11-27 기준 basalt의 main 브랜치에 매핑한다. 각 행은 등록된 `model_type`, 허용되는 플래그 또는 라우팅된 엔드포인트가 실제 가중치로 해당 기능에 도달할 때만 *지원됨(supported)*으로 분류된다. 독립 실행형 코어, 거부되거나 실험 전용인 플래그, 그리고 시드된 스켈레톤 위에 최선 노력(best-effort) 방식으로 가중치를 로드하는 모듈은 *부분 지원(partial)*으로 간주한다. basalt의 README가 코드나 CHANGELOG와 일치하지 않는 경우, 코드와 CHANGELOG가 우선한다.

`https://github.com/goodmai/mlx-swift-lm/...`로 연결되는 링크는 대부분의 아키텍처 정의를 담고 있는 고정된 포크 리비전 `8e76c2f`(`Package.swift`)를 가리킨다.

모노그래프의 문제집을 위한 이 행들의 체크리스트는 이슈 [#816](https://github.com/goodmai/basalt/issues/816)에서 추적된다.

### 기초 (Basis)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt 내 상태 | basalt 내 위치 |
|---|---|---|---|
| 하드웨어 머신으로서의 Perceptron Mark I | 1958; B.1 | 범위 외 (out of scope) | 물리적 장치이다. 선형 유닛 자체는 `MLXNN.Linear`이다. |
| 역방향 모드 자동 미분(reverse-mode autodiff)과 역전파 | 1970–1986; B.1 | 지원됨 (supported) | 어댑터 트레이너의 MLX `valueAndGrad`: [`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift), [`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift), [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift) |
| 합성곱 신경망 (LeNet, AlexNet, VGG, Inception) | 1989–2014 | 부분 지원 (partial) | 합성곱은 인코더와 디코더 내부에만 나타난다: [`DeepSeekOCRSAM.swift`](../../Sources/BasaltInference/DeepSeekOCRSAM.swift)의 SAM neck 및 [`CausalConv3d.swift`](../../Sources/BasaltInference/Video/CausalConv3d.swift). 이미지 분류 엔드포인트는 없다. |
| 잔차 연결(Residual connections)과 Pre-LN 분기 (ResNet, Pre-LN ResNet, GPT-2) | 2015–2019 | 지원됨 (supported) | 포크의 모든 디코더 블록, 예: [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) 및 [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) |
| LSTM 및 GRU | 1997, 2014; B.3 | 부분 지원 (partial) | 지수 게이팅(exponential gating)을 사용하는 LSTM 셀인 sLSTM만 `xlstm`의 선택적 블록으로 존재한다([`XLSTMOps.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMOps.swift), [#864](https://github.com/goodmai/basalt/pull/864)). 이는 합성(synthetic) 구현으로, 공개 체크포인트 레이아웃이 없으며 작은 픽스처에서 CPU 레퍼런스에 대해서만 테스트되었다. 고전적 LSTM이나 GRU는 없다. |
| 가법(Bahdanau) 어텐션이 있는 Seq2Seq | 2014 | 부분 지원 (partial) | 인코더→디코더 패턴은 오디오 인코더 → LLM (Nemotron 3.5 Transcribe, [`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)) 및 DiT 스캐폴드 내의 텍스트 교차 어텐션(cross-attention)으로만 존재한다. 가법 스코어링(additive scoring)은 없다. |
| 멀티헤드 어텐션이 있는 Transformer 및 디코더 전용 인과적 LM (GPT-1…3) | 2017–2020 | 지원됨 (supported) | 모든 포크 모델의 MLX fused SDPA. basalt의 fused 경로는 [`FusedTransformerKernels.swift`](../../Sources/BasaltInference/FusedTransformerKernels.swift)에 있다. OpenAI 및 Anthropic API를 통해 `basalt serve`로 제공된다([commands](../commands.md)). |
| 양방향 인코더 BERT 및 마스크드 LM | 2018 | 부분 지원 (partial) | BERT 계열 인코더가 `/v1/embeddings` 및 `/v1/rerank`를 제공한다([`Bert.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXEmbedders/Models/Bert.swift), [#178](https://github.com/goodmai/basalt/issues/178)). MLM 헤드와 MLM 학습은 없다. |
| ModernBERT | 2024 | 미지원 (not yet) | MLXEmbedders는 Bert, NomicBert, Qwen3, Gemma3, LFM2Bidirectional을 포함하며 ModernBERT는 없다. |
| 스케일링 법칙(Scaling laws), Chinchilla, μP | 2020–2022 | 범위 외 (out of scope) | 이들은 사전학습(pretraining) 연산량 배분을 다루며, basalt는 사전학습을 수행하지 않는다. |

### 어텐션과 위치 인코딩 (Attention/LLM)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt 내 상태 | basalt 내 위치 |
|---|---|---|---|
| MQA 및 GQA | 2019, 2023 | 지원됨 (supported) | 모든 포크 어텐션의 공유 KV 헤드. Qwen3.8-27B는 4개의 KV 헤드를 사용한다. Gemma 4 12B 전역 레이어는 `num_global_key_value_heads = 1`을 사용한다. KV 크기 산정은 [models](../models.md)에 있다. |
| FlashAttention: 온라인 소프트맥스(online softmax)를 사용한 타일드 어텐션 | 2022; B.5 | 지원됨 (supported) | Fused Metal SDPA (`MLXFast.scaledDotProductAttention`). 비융합(unfused) 프리필 청크는 [`PrefillAttentionScratch.swift`](../../Sources/BasaltInference/PrefillAttentionScratch.swift)에 의해 상한이 제한된다([#762](https://github.com/goodmai/basalt/issues/762)). |
| FlashAttention-2/3/4 커널 | 2023–2026; B.5 | 범위 외 (out of scope) | Ampere, Hopper 및 Blackwell용 CUDA 커널(warp specialisation, TMA, FMA 에뮬레이션 exp). Apple GPU에서는 MLX Metal SDPA가 이 역할을 수행한다. |
| RoPE | 2021 | 지원됨 (supported) | 서비스되는 모든 LLM 계열, 예: [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift) |
| YaRN 컨텍스트 확장 | 2023 | 지원됨 (supported) | Qwen 3.5/3.6/3.8용 `--rope-yarn`([`RopeYarnStage.swift`](../../Sources/BasaltInference/RopeYarnStage.swift), [#729](https://github.com/goodmai/basalt/issues/729)) |
| ALiBi | 2021 | 미지원 (not yet) | 근거가 발견되지 않았다. |
| 상대 위치 편향(Relative position bias) (T5) | 2019 | 부분 지원 (partial) | Inkling 2는 [`Inkling2Attention.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Attention.swift)에서 학습된 상대 편향(`d_rel` 16, `rel_extent` 1024)을 더한다. T5 스타일의 버킷화된(bucketed) 편향은 없다. |
| 슬라이딩 윈도우를 사용한 로컬/글로벌 인터리브 (ModernBERT 1:2, Gemma 4 5:1) | 2024–2026 | 지원됨 (supported) | Gemma 4는 5:1 비율로 1024-토큰 윈도우를 사용한다. 배치 디코드는 [`BatchRotatingKVCache.swift`](../../Sources/BasaltInference/BatchRotatingKVCache.swift)를 거친다([#255](https://github.com/goodmai/basalt/issues/255)). |
| p-RoPE 부분 회전(partial rotation) | 2026; B.5 | 지원됨 (supported) | Gemma 4 전역 레이어의 `partial_rotary_factor` 0.25([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift)). p-RoPE에서는 YaRN이 거부된다([#729](https://github.com/goodmai/basalt/issues/729)). |
| 값(value)으로 재사용되는 키, K = V (Gemma 4) | 2026 | 지원됨 (supported) | 포크는 `attention_k_eq_v`를 읽는다. `--experimental-kv-shared-row`는 헤드당 하나의 640-값 행을 저장하며, 이는 전역 KV의 0.625×이다([`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), [#645](https://github.com/goodmai/basalt/issues/645)). |
| NoPE 레이어 (Kimi K3 전역 레이어) | 2026 | 지원됨 (supported) | Flint의 `no_rope_layer_indices`([`FlintConfiguration.swift`](../../Sources/BasaltInference/Models/Flint/FlintConfiguration.swift)). Ripple-65B는 부분 RoPE와 함께 NoPE를 사용한다([#520](https://github.com/goodmai/basalt/issues/520)). |
| 게이티드 어텐션 출력 (Qwen 3.8 Gated Attention) | 2026 | 지원됨 (supported) | 설정 `attn_output_gate`에 의해 구동되는 [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)의 `sigmoidMultiply(merged, gate)`. |
| MLA, 멀티헤드 잠재 어텐션(multi-head latent attention) | 2024; B.5 | 지원됨 (supported) | deepseek_v2/v3([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift))는 헤드별로 압축 해제된 캐시를 유지한다([models](../models.md)). bailing_hybrid는 흡수된(absorbed) 잠재 캐시를 유지한다([`BailingHybridMLAAbsorption.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridMLAAbsorption.swift), [#672](https://github.com/goodmai/basalt/issues/672)). |
| Gated MLA (Kimi K3, Tencent Hy4) | 2026 | 부분 지원 (partial) | 출력 및 값 게이트와 NoPE를 갖춘 `GatedMLAAttention`([`GatedMLAAttention.swift`](../../Sources/BasaltInference/Attention/GatedMLAAttention.swift), [#864](https://github.com/goodmai/basalt/pull/864))은 작은 픽스처에서 CPU 레퍼런스와 일치하지만, 이를 사용하는 모델 유형은 없다. bailing_hybrid의 MLA 역시 NoPE 및 출력 게이트 옵션을 받지만, 아직 실제 가중치 실행은 없다([#672](https://github.com/goodmai/basalt/issues/672)). Kimi K3 또는 Tencent Hy4 체크포인트는 실행된 바 없다. |
| Native Sparse Attention (NSA) | 2025 | 부분 지원 (partial) | `--nsa-window`와 함께 사용하는 `--attention-backend nsa`([`KVCacheOptions.swift`](../../Sources/BasaltCLI/KVCacheOptions.swift), [`SageMXKVCache+NSA.swift`](../../Sources/BasaltInference/Attention/SageMXKVCache+NSA.swift), [#864](https://github.com/goodmai/basalt/pull/864))는 세 가지 분기의 실험적 근사를 실행한다: 평균 풀링 압축, [`BlockSparseRoutingMetal.swift`](../../Sources/BasaltInference/Attention/BlockSparseRoutingMetal.swift)를 통한 top-k 블록, 그리고 슬라이딩 윈도우이며, 학습된 게이트 대신 고정 게이트로 혼합된다. 아직 실제 모델 속도나 퍼플렉시티 표는 없다. |
| 라이트닝 인덱서(lightning indexer)가 있는 DeepSeek Sparse Attention (DSA) | 2025; B.5 | 부분 지원 (partial) | 라이트닝 인덱서와 그 top-k 희소 어텐션은 작은 픽스처에서 CPU 레퍼런스와 일치하는 Metal 커널을 가지고 있으며([`DSALightningIndexer.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexer.swift), [`DSALightningIndexerMetal.swift`](../../Sources/BasaltInference/Attention/DSALightningIndexerMetal.swift), [#864](https://github.com/goodmai/basalt/pull/864)), bailing_hybrid는 `dsa_*` 설정 키를 통해 인덱서를 수용한다. 40B 이하의 공개 체크포인트 중 학습된 인덱서 가중치를 보유한 것은 없으며, `--attention-backend dsa`는 노출되어 있지 않다. |
| CSA + HCA 압축 어텐션 (DeepSeek V4) | 2026 | 미지원 (not yet) | 근거가 발견되지 않았다. |
| 인코더 없는 멀티모달 프로젝션 (Gemma 4 12B Unified) | 2026 | 부분 지원 (partial) | `gemma4_unified`가 등록되어 있으며, 이미지 패치가 디코더로 직접 전달된다([`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)의 `Gemma4UnifiedVisionEmbedder`). basalt는 오디오를 원시 40 ms 청크가 아니라 전사(transcription)를 통해 전달한다([`PipelineRunner.swift`](../../Sources/BasaltServer/REST/PipelineRunner.swift)). |
| 레이어별 임베딩(Per-Layer Embeddings, PLE, Gemma 4 E2B/E4B) | 2026 | 지원됨 (supported) | [`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift) 및 [`Gemma3nText.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma3nText.swift)의 레이어별 입력. gemma-4-e2b 및 e4b는 [models](../models.md)에 등재되어 있다. |

### 전문가 혼합 및 라우팅 (MoE)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt 내 상태 | basalt 내 위치 |
|---|---|---|---|
| top-k 라우팅을 사용하는 희소 게이티드(sparsely-gated) MoE (Jacobs MoE, Shazeer, Switch top-1, Mixtral top-2) | 1991, 2017, 2021, 2023 | 지원됨 (supported) | qwen3_moe, `mixtral` 및 Gemma 4 26B-A4B의 SwitchGLU 라우팅(골든, [`GoldenLogitsTests.swift`](../../Tests/BasaltTests/GoldenLogitsTests.swift)). fused 라우터는 [`FusedMoERouterKernel.swift`](../../Sources/BasaltInference/FusedMoERouterKernel.swift)이다. Mixtral은 basalt의 검증 목록(verified table)에 없으므로 serve 기능은 꺼진 상태로 유지된다([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). |
| 세분화된 라우티드 전문가(routed experts) + 공유 전문가(shared experts) (DeepSeekMoE) | 2024 | 지원됨 (supported) | deepseek_v3. Flint는 512개의 라우티드 전문가(top-10)와 1개의 공유 전문가를 가진다([#518](https://github.com/goodmai/basalt/issues/518)). Gemma 4는 공유 MLP를 가진다. |
| 부하 분산(Load balancing): 보조 손실(auxiliary loss) 및 손실 없는 편향(loss-free bias) (DeepSeek-V3) | 2017, 2024; B.6 | 부분 지원 (partial) | 추론 시 학습된 `e_score_correction_bias`를 적용한다([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)). basalt는 라우터를 학습하지 않는다. |
| LatentMoE (Nemotron 3/3.5; Kimi K3의 정규화 변형) | 2026; B.6 | 지원됨 (supported) | `fc1/fc2_latent_proj`를 갖춘 `NemotronLatentMoEMixer`([`NemotronLightningModel.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningModel.swift), [#521](https://github.com/goodmai/basalt/issues/521)). 업-프로젝션(up-projection) 전에 RMSNorm이 있는 변형에 대해서는 근거가 발견되지 않았다. |
| 초희소(Ultra-sparse) MoE 추론, 가중치의 3–6% 활성화 | 2025–2026 | 지원됨 (supported) | SSD 전문가 스트리밍, `--expert-streaming`([`ExpertStreamingLoader.swift`](../../Sources/BasaltInference/ExpertStreamingLoader.swift), [#225](https://github.com/goodmai/basalt/issues/225), [#477](https://github.com/goodmai/basalt/issues/477), [#478](https://github.com/goodmai/basalt/issues/478)). KV 공간이 부족하면 전문가가 자동으로 스트리밍된다([#793](https://github.com/goodmai/basalt/issues/793)). |
| 장치 간 전문가 병렬화(Expert parallelism) (GShard) | 2020 | 부분 지원 (partial) | [`ZeroBubbleAndExpertParallel.swift`](../../Sources/BasaltInference/Distributed/ZeroBubbleAndExpertParallel.swift)([#568](https://github.com/goodmai/basalt/issues/568))는 `Distributed/` 외부에서 참조되지 않는다. |

### 상태 공간 모델, 선형 어텐션 및 델타 규칙 (Loops/SSM)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt 내 상태 | basalt 내 위치 |
|---|---|---|---|
| 선형 어텐션 (Katharopoulos) | 2020 | 부분 지원 (partial) | 게이티드 델타 계열 후손(Gated DeltaNet, KDA)을 통해서만 존재한다. 커널 특징 맵(kernel-feature-map) 선형 어텐션은 없다. |
| S4 및 HiPPO | 2020–2021 | 미지원 (not yet) | 근거가 발견되지 않았다. |
| 선택적(Selective) SSM, Mamba | 2023 | 지원됨 (supported) | `jamba` 모델 유형은 `dt_proj`와 `A_log`를 가진 Mamba 믹서를 포함한다([`Jamba.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Jamba.swift)). basalt의 검증 목록에는 없다. |
| Mamba-2 및 SSD 쌍대성(duality) | 2024 | 지원됨 (supported) | nemotron_h(골든 픽스처), falcon_h1, mamba2([`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift), [`Mamba2.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Mamba2.swift)) |
| 델타 규칙에서 Gated DeltaNet까지 (Fast Weight Programmers, DeltaNet, GDN) | 1991, 2021, 2024; B.7 | 지원됨 (supported) | qwen3_5/3.6/3.8 하이브리드에서 게이티드 형태로만 존재한다(Qwen3.8-27B는 골든 테스트됨). Metal 고속 경로는 [`GatedDeltaFastPath.swift`](../../Sources/BasaltInference/Kernels/GatedDeltaFastPath.swift)이다. |
| Kimi Delta Attention (KDA) | 2025; B.7 | 지원됨 (supported) | 채널별 KDA Metal 커널을 갖춘 bailing_hybrid(Ling-3.0)([`BailingHybridKDAKernel.swift`](../../Sources/BasaltInference/Models/BailingHybrid/BailingHybridKDAKernel.swift), [#672](https://github.com/goodmai/basalt/issues/672)). `kimi_linear` 모델 유형 자체는 등록되어 있지 않다. 실제 가중치에서 `rapid-mlx/Ling-3.0-tiny-MLX-4bit`는 산문에서 1.09 bits/byte, 코드에서 0.15를 달성한다([#672](https://github.com/goodmai/basalt/issues/672), [#871](https://github.com/goodmai/basalt/pull/871)); 남은 P3 항목(passkey, TTFT, 릴리스 처리량)은 열려 있다. |
| 2세대 SSM 및 델타 코어: Mamba-3 (MIMO, 복소 전이) 및 Gated DeltaNet-2 | 2026; B.7 | 부분 지원 (partial) | `mamba3`([`Mamba3Model.swift`](../../Sources/BasaltInference/Models/Mamba3/Mamba3Model.swift), [#867](https://github.com/goodmai/basalt/pull/867))는 (안전한 `.bin` → safetensors 변환 후) 모든 텐서를 검증하면서 실제 `state-spaces/mamba3-mimo-187m` 가중치를 로드하며, float32에서 단계별(stepped) 디코드가 청크(chunked) 패스와 일치한다([#871](https://github.com/goodmai/basalt/pull/871)). Llama-3.1 토크나이저를 사용하여 산문에서 1.42 bits/byte, 코드에서 1.17을 달성한다([#847](https://github.com/goodmai/basalt/issues/847)); 이를 사용하려면 여전히 수동 `.bin` 변환과 `model_type` 주입이 필요하다. `gdn2`([`GatedDeltaNet2Model.swift`](../../Sources/BasaltInference/Models/GatedDeltaNet2/GatedDeltaNet2Model.swift), [#867](https://github.com/goodmai/basalt/pull/867))는 작은 픽스처에서만 실행되며, 체크포인트가 존재하지 않는다. |
| 기타 순환형(recurrent) LM: RWKV-4…7, RetNet, xLSTM/mLSTM | 2023–2025; B.3 | 부분 지원 (partial) | `rwkv7`([`RWKV7Model.swift`](../../Sources/BasaltInference/Models/RWKV7/RWKV7Model.swift), [#840](https://github.com/goodmai/basalt/pull/840))는 실제 가중치에서 실행된다: `fla-hub/rwkv7-2.9B-world`는 RWKV World 토크나이저를 사용하여 산문에서 1.02 bits/byte를 달성한다([#871](https://github.com/goodmai/basalt/pull/871)). `xlstm`([`XLSTMModel.swift`](../../Sources/BasaltInference/Models/XLSTM/XLSTMModel.swift), [#864](https://github.com/goodmai/basalt/pull/864))는 실제 가중치에서 실행된다: `NX-AI/xLSTM-7b`는 `force_bos_token_insert`를 준수한 후 산문에서 약 1.01 bits/byte를 달성한다([#871](https://github.com/goodmai/basalt/pull/871)). 해당 sLSTM 블록은 합성 구현이며 체크포인트가 없다. RetNet은 지원되지 않는다. |
| 선형 어텐션과 전체 어텐션(full attention)의 3:1 하이브리드 (Qwen 3.5/3.8) | 2026 | 지원됨 (supported) | Qwen3.8-27B는 48개의 GDN 레이어와 16개의 게이티드 어텐션 레이어를 가지며 골든 테스트되었다. 순환 상태 스냅샷(Recurrent-state snapshots)은 프롬프트 캐시 재사용을 가능하게 한다([`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#79](https://github.com/goodmai/basalt/issues/79)). |
| Mamba-2, GQA 및 MoE의 하이브리드 (Jamba, Nemotron 3/3.5) | 2024–2026 | 지원됨 (supported) | nemotron_h 및 Nemotron-3.5-Lightning([#521](https://github.com/goodmai/basalt/issues/521)) |
| 테스트 시점 학습(Test-time training) 레이어: TTT, Titans, LaCT | 2024–2025; B.8 | 부분 지원 (partial) | `ttt`(Linear 및 MLP), `titans`(MAC, MAG, MAL) 및 `lact`([`TTTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TTTModel.swift), [`TitansModel.swift`](../../Sources/BasaltInference/Models/FastWeights/TitansModel.swift), [`LaCTModel.swift`](../../Sources/BasaltInference/Models/FastWeights/LaCTModel.swift), [#867](https://github.com/goodmai/basalt/pull/867))는 추론 시 레이어 내부에서 고속 가중치(fast weights)를 업데이트한다. 작은 픽스처에서 스칼라 CPU 레퍼런스와 일치하며, 업스트림 체크포인트 레이아웃은 매핑되거나 실행되지 않았다. |

### 깊이 토폴로지 (Loops)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt 내 상태 | basalt 내 위치 |
|---|---|---|---|
| Hyper-Connections (HC), Birkhoff 다면체 위의 mHC, iHC | 2024–2026; B.8 | 부분 지원 (partial) | Birkhoff 다면체로의 Metal Sinkhorn–Knopp 투영([`HyperConnectionSinkhornKernel.swift`](../../Sources/BasaltInference/Kernels/HyperConnectionSinkhornKernel.swift))을 갖춘 `mhc`, `ihc` 및 `hyper_connection`([`HyperConnectionModel.swift`](../../Sources/BasaltInference/Models/HyperConnection/HyperConnectionModel.swift), [#864](https://github.com/goodmai/basalt/pull/864)). 작은 픽스처에서만 테스트되었으며, 40B 이하의 공개 체크포인트 중 mHC 또는 iHC를 사용하는 것은 없다. |
| Attention Residuals (AttnRes), 깊이 방향 어텐션 | 2026; B.8 | 지원됨 (supported) | Inkling 2는 6-레이어 잔차 블록에 대해 어텐션을 수행하며([`Inkling2Layers.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Layers.swift)의 `depthAttention`), mlx-lm과의 동등성(parity)을 갖춘다([#755](https://github.com/goodmai/basalt/issues/755)). |
| 루프형 공유 가중치 깊이 (Universal Transformer부터 루프형 LM까지) | 2018–2026; B.9 | 지원됨 (supported) | Inkling 2 루프 드라이버는 레이어 6–17을 3회 실행하여 총 48회의 레이어 방문을 수행한다([`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [#650](https://github.com/goodmai/basalt/issues/650)). |
| Huginn-0125, Ouro 및 Parallel Loop Transformer (교차 루프 병렬성) | 2025; B.9 | 지원됨 (supported) | Huginn-0125(`huginn_raven`, [`HuginnModel.swift`](../../Sources/BasaltInference/Models/Huginn/HuginnModel.swift), [#838](https://github.com/goodmai/basalt/pull/838)), Ouro(`ouro`, [`OuroModel.swift`](../../Sources/BasaltInference/Models/Ouro/OuroModel.swift), [#832](https://github.com/goodmai/basalt/pull/832)) 및 LoopCoder-V2(`iquestpltcoder`, [`PLTModel.swift`](../../Sources/BasaltInference/Models/PLT/PLTModel.swift), [#869](https://github.com/goodmai/basalt/pull/869))는 실제 가중치에서 실행된다; LoopCoder-V2는 1회 루프에서 15.5인 반면 2회 루프에서 코드 퍼플렉시티 1.93을 달성한다. PLT의 공유 loop-0 KV와 게이티드 슬라이딩 윈도우가 구현되어 있다. 교차 루프 병렬성(Cross-loop parallelism)은 디코드 스텝의 모든 루프를 하나의 배치 패스로 실행한다([#875](https://github.com/goodmai/basalt/pull/875)): LoopCoder-V2는 동일한 퍼플렉시티에서 순차 실행 시 26.0 tok/s인 반면 2회 루프로 46.7 tok/s로 디코딩한다. |
| 적응형 중단(ACT) 및 조기 종료(early-exit) 게이트 (Ouro) | 2016, 2025; B.9 | 지원됨 (supported) | `--experimental-loop-exit <threshold>`([`LoopExit.swift`](../../Sources/BasaltInference/Models/LoopExit.swift), [#820](https://github.com/goodmai/basalt/issues/820)): Ouro는 학습된 종료 게이트를 사용한다; Inkling 2와 Huginn은 패스 간 잔차의 상대 변화에 기반한 학습 없는(training-free) 종료를 사용한다. Huginn-0125에서 임계값 0.1은 +1.9% 퍼플렉시티에서 2.3× 디코드 속도를 제공한다([#849](https://github.com/goodmai/basalt/pull/849)). |
| Hourglass 가변 너비 트랜스포머, Matryoshka 스위트, 루프 깊이 전반의 SafeBridge 안전성 | 2027 | 미지원 (not yet) | 근거가 발견되지 않았다. 거부 방향(refusal-direction) 도구는 존재하지만(`steer_search`, [research tools](../research-tools.md)), 루프 깊이별로 동작하지는 않는다. |
### 정규화 및 활성화 함수 (Basis)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| 제곱 ReLU를 포함한 ReLU | 2010–2012 | 지원됨 | [`NemotronH.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/NemotronH.swift)의 `relu2` MLP |
| GELU/GeGLU, Swish/SiLU 및 SwiGLU | 2016, 2017, 2020; B.2 | 지원됨 | Gemma MLP는 GeGLU를 사용하고 Qwen MLP는 SwiGLU를 사용함 ([`Gemma4Text.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Gemma4Text.swift), [`Qwen35.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35.swift)). |
| LayerNorm 및 RMSNorm | 2016, 2019; B.2 | 지원됨 | 비전 타워와 BERT 인코더의 LayerNorm. 서빙되는 모든 디코더 패밀리의 RMSNorm. |

### 옵티마이저 및 학습 (Optimisation)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| Adam 및 AdamW | 2014, 2017 | 지원됨 | Adam은 증류(distillation), 코퍼스 및 온폴리시(on-policy) LoRA 트레이너를 구동함 ([`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift)). AdamW는 LeJEPA 및 decision-bank 트레이너를 구동함 ([`MLXInferenceEngine+LeJEPATrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LeJEPATrain.swift)). |
| 기타 옵티마이저: AdaGrad, RMSProp, Adafactor, Shampoo/SOAP, 8비트 옵티마이저 | 2011–2024; B.4 | 부분 지원 | `--optimizer soap` ([`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [#853](https://github.com/goodmai/basalt/pull/853))는 LoRA 어댑터를 학습하며 Gemma 4 12B에서 실행됨 (20스텝에서 held-out NLL 5.954 → 3.010). AdaGrad, RMSProp 및 Adafactor는 [MLXOptimizers](https://github.com/ml-explore/mlx-swift/blob/0.33.0/Source/MLXOptimizers/Optimizers.swift)에 포함되어 있으나 basalt는 이를 생성하지 않음. 독립형 Shampoo 또는 8비트 상태에 대한 근거는 찾을 수 없음. |
| Muon 및 MuonClip (Newton–Schulz, QK-Clip) | 2024–2025; B.4 | 지원됨 | `--optimizer muon`은 어댑터 트레이너에서 Newton–Schulz가 적용된 Matched-RMS Muon을 실행함 ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [#840](https://github.com/goodmai/basalt/pull/840), [#853](https://github.com/goodmai/basalt/pull/853)) (Gemma 4 12B, 20스텝에서 held-out NLL 5.954 → 3.530). `--optimizer muonclip`은 QK-norm(또는 비-QK-norm 모델의 경우 밀집 `q_proj`/`k_proj`)의 동결을 해제하고 스텝별 QK-Clip을 적용하며 ([`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`QKClipController+AdapterSupport.swift`](../../Sources/BasaltInference/Training/QKClipController+AdapterSupport.swift), [#998](https://github.com/goodmai/basalt/issues/998)), 스텝별 클리핑 전 `maxLogit` 곡선을 `adapter_provenance.json`에 기록함. `mlx-community/gemma-4-e2b-it-4bit`(16스텝, `lr=1e-3`)에서 `--optimizer muonclip --qk-clip-tau 11.3`은 매 스텝 로짓을 τ로 클리핑하면서 held-out NLL을 5.799 → 1.973으로 낮춤 (동결 해제된 QK-norm 기준, 비클리핑 1.719 및 LoRA 전용 Muon 2.326 대비; 클리핑 전 `maxLogit`: 스텝 0 `20.25` → 스텝 3–15 `11.47–12.24`, 비클리핑 최고치 `22.63` 대비). |
| LoRA | 2021 | 지원됨 | `--adapter name=dir` ([#179](https://github.com/goodmai/basalt/issues/179)), `models distill`, MCP `train_experts`, 그리고 융합 내보내기(fused export)를 포함한 PEFT 가져오기 ([#675](https://github.com/goodmai/basalt/issues/675)) |
| QLoRA: 양자화된 베이스 모델 위에서의 LoRA | 2023 | 지원됨 | 4-bit, mxfp4 및 nvfp4 베이스 모델 위에서 어댑터 학습 및 서빙 지원 ([#746](https://github.com/goodmai/basalt/issues/746), [#675](https://github.com/goodmai/basalt/issues/675)). |
| 지식 증류 및 밀집 모델로의 추론 증류 (R1) | 2015, 2025 | 지원됨 | API 교사 모델로부터의 `basalt models distill`, 시퀀스 수준 KD 및 `--on-policy` 역방향 KL 지원 ([commands](../commands.md), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)) |
| PPO 기반 RLHF (InstructGPT) | 2017, 2022 | 미지원 | 근거를 찾을 수 없음. |
| DPO | 2023; B.11 | 지원됨 | `basalt models train --dpo-pairs`는 오프라인 DPO로 LoRA를 학습함 ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [#840](https://github.com/goodmai/basalt/pull/840)). Gemma 4 12B에서 4스텝 만에 선호도 마진(preference margin)이 0에서 4.74로 증가함. DPO 형태 손실은 MCP `train_experts`를 통해서도 실행됨 ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO | 2024; B.11 | 부분 지원 | `basalt models train --grpo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [#840](https://github.com/goodmai/basalt/pull/840))는 그룹 상대적 PPO 클리핑 업데이트를 적용하며 소형 픽스처에서 검증됨. Gemma 4 12B 실행에서는 모든 산술 롤아웃(rollout)을 해결하여 모든 그룹의 이점(advantage)이 0이 되었고 업데이트가 적용되지 않았음 ([#822](https://github.com/goodmai/basalt/issues/822)). |
| 검증 가능한 보상 기반 RL (DeepSeek-R1-Zero) | 2025 | 부분 지원 | `train_experts`는 검증기(verifier)가 수락한 답변만 유지하여 LoRA를 학습하고, held-out KL 또는 PPL이 퇴행하면 롤백함 ([`MLXInferenceEngine+LabTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabTrain.swift), [research tools](../research-tools.md#self-training-train_experts)). 검증 가능한 보상에 대한 정책 경사 업데이트는 `--grpo`를 통해 존재하나 아직 실제 가중치를 변경한 적은 없음 (GRPO 참조). |
| 사고의 연쇄(Chain-of-thought), 사고(thinking) 모드 및 테스트 타임 컴퓨트 | 2022, 2025 | 지원됨 | `--reasoning-effort`, 사고 예산(thinking budgets) ([`ThinkingSplitter.swift`](../../Sources/BasaltInference/ThinkingSplitter.swift)) 및 `--experimental-adaptive-thinking-budget` ([#41](https://github.com/goodmai/basalt/issues/41)) |
| 데이터, 텐서 및 파이프라인 병렬 학습 (ZeRO, Megatron, DDP) | 2019 | 부분 지원 | [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) 및 [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564))는 `Distributed/` 외부에서 참조되지 않음. |
| FP8 사전 학습 및 DualPipe (DeepSeek-V3) | 2024 | 범위 외 | Apple GPU는 FP8 연산을 지원하지 않으며, DualPipe는 다중 노드 사전 학습 통신 방식임. |
| 보정된 BF16 FlashAttention 역전파 패스 (ICLR 2027 투고작) | 2027 | 미지원 | 근거를 찾을 수 없음. basalt는 MLX SDPA를 통해 어댑터를 학습함. |

### 양자화 및 압축

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| NF4 가중치 (QLoRA 유래) | 2023 | 지원됨 | `models convert --quantize nf4:32`, 실험적 기능 ([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [#357](https://github.com/goodmai/basalt/issues/357)) |
| 삼진(Ternary) 가중치, BitNet b1.58 | 2024 | 지원됨 | `bitnet_b1_58`이 등록되어 있음 ([`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)). 삼진 Bonsai 2 27B는 7.4 GB에서 실행됨 ([`PrismHadamard.swift`](../../Sources/BasaltInference/PrismHadamard.swift), [models](../models.md)). |
| FP8 및 MXFP8 | 2024 | 부분 지원 | ModelOpt FP8 레이어는 아핀(affine) 8비트로 가져오며, 채널별(per-channel) FP8은 거부됨 ([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)). LoRA는 mxfp8 베이스 위에서 실행됨 ([#675](https://github.com/goodmai/basalt/issues/675)). FP8 연산은 없음. |
| MXFP4 (Kimi K3 네이티브) | 2026 | 지원됨 | `mxfp4` 및 `macaq:mxfp4` 타겟 ([`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift)) |
| NVFP4 (Nemotron 3 Nano) | 2025 | 지원됨 | `models convert --to nvfp4` 및 무손실 ModelOpt 가져오기 ([#677](https://github.com/goodmai/basalt/issues/677)) |
| 양자화 인식 학습(QAT) 및 저정밀도 학습 | 2024 | 부분 지원 | STE 가상 양자화(fake-quant) 코어인 [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) ([#616](https://github.com/goodmai/basalt/issues/616))가 존재하지만 CLI는 QAT 변환을 거부함 ([CHANGELOG 0.13.0](../../CHANGELOG.md)). Gemma 4 QAT와 같은 기존 QAT 체크포인트는 정상 실행됨. |
| 2차 중요도(saliency) 기반 가지치기 (OBD, OBS) | 1990, 1993 | 부분 지원 | OBR 보상 코어 [`OBRAndSharedBasisMoE.swift`](../../Sources/BasaltInference/Quantization/OBRAndSharedBasisMoE.swift) ([#552](https://github.com/goodmai/basalt/issues/552))에는 `QuantizationTarget` 케이스가 없음. |

### KV 캐시 및 긴 컨텍스트

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| KV 캐시 양자화 및 정확 영역(exact zones) (전역 KV 절약) | 2024–2026 | 지원됨 | `--kv-zones`와 함께 `--kv-bits 4\|8\|auto\|k8v4` 지원 ([`ZonedKVCache.swift`](../../Sources/BasaltInference/ZonedKVCache.swift), [commands](../commands.md)). `turbo*`, `polar4` 및 `kvarn`은 실험적 기능임. |
| 페이징된 KV 메모리 (vLLM PagedAttention) | 2023 | 부분 지원 | 프리픽스 트리(prefix-tree) KV 공유 ([`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift)) 및 배치 처리된 KV (`--batch-slots`, [`BatchKVCache.swift`](../../Sources/BasaltInference/BatchKVCache.swift)). 블록 페이징(block-paged) 할당기는 없음. |
| 장치 간 Ring Attention | 2023 | 미지원 | 근거를 찾을 수 없음. |
| 청크 단위 KV 압축의 위상 민감도 (ICLR 2027 투고작) | 2027 | 부분 지원 | 그룹별 구역 지정 KV 및 다중 깊이 패스키(passkey) 실행이 존재함 (`--kv-zones`). 압축 청크 경계에 대해 토큰 위상을 분석하는 기능은 없음. |

### 투기적, 다중 토큰 및 확산 디코딩

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| 투기적 디코딩(Speculative decoding): 초안 생성(draft) 및 검증(verify) | 2023–2026 | 지원됨 | `--speculative-lookup`을 사용한 프롬프트 조회 ([`PromptLookupTokenIterator.swift`](../../Sources/BasaltInference/PromptLookupTokenIterator.swift), [#239](https://github.com/goodmai/basalt/issues/239), [#265](https://github.com/goodmai/basalt/issues/265)) 및 `--speculative-recycling` |
| 재귀적 MTP 드래프터를 포함한 다중 토큰 예측(MTP) 헤드 (Nemotron 3.5) | 2024, 2026 | 지원됨 | `--mtp` ([`MTPSidecar.swift`](../../Sources/BasaltInference/MTPSidecar.swift))는 Qwen 3.5/3.8 MTP ([`Qwen35MTP.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/Qwen35MTP.swift)), Nemotron 드래프터 ([`NemotronLightningMTP.swift`](../../Sources/BasaltInference/Models/NemotronLightning/NemotronLightningMTP.swift)) 및 Inkling 2 DSpark ([#728](https://github.com/goodmai/basalt/issues/728))를 다룸. 포크(fork)의 Gemma 4 드래프터 ([`Gemma4Assistant.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4Assistant.swift))는 연결되어 있지 않음. |
| 마스크드 이산 확산(Masked discrete diffusion) LM (D3PM, SEDD, MDLM, LLaDA, Dream, Mercury) | 2021–2025; B.10 | 지원됨 | LLaDA-8B (`llada`, [`LLaDAModel.swift`](../../Sources/BasaltInference/Models/LLaDA/LLaDAModel.swift))는 융합 이중 블록(dual-block) 어텐션 커널([#840](https://github.com/goodmai/basalt/pull/840))과 함께 Fast-dLLM 러너([`FastDLLMRunner.swift`](../../Sources/BasaltInference/DiffusionLLM/FastDLLMRunner.swift), [#832](https://github.com/goodmai/basalt/pull/832), [#833](https://github.com/goodmai/basalt/pull/833))를 통해 `--experimental-dllm` 하에서 실제 가중치로 실행됨. Dream과 Mercury는 지원되지 않음. 포크의 `nemotron_labs_diffusion`은 자기회귀 경로로만 구동됨. |
| 루프 확산 LM (LoopMDM, Looped UDLM) 및 이산 확산으로서의 스케일별 VAR (WACV 2027) | 2026–2027 | 미지원 | 근거를 찾을 수 없음. |

### 비전 인코더 및 멀티모달리티 (Encoder)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| ViT | 2020 | 지원됨 | 실제 모델 테스트([`VisionRealModelTests.swift`](../../Tests/BasaltTests/VisionRealModelTests.swift))가 포함된 VLM 타워 ([`Qwen3VL.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Qwen3VL.swift), [`Gemma4.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Gemma4.swift)) |
| 대조(Contrastive) 이미지–텍스트 인코더: CLIP, SigLIP, SigLIP 2 | 2021, 2023, 2025 | 부분 지원 | DeepSeek-OCR 내부의 CLIP-L([`DeepSeekOCR.swift`](../../Sources/BasaltInference/DeepSeekOCR.swift)) 및 PaliGemma와 Idefics3 내부의 SigLIP([`Paligemma.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXVLM/Models/Paligemma.swift))처럼 타워 형태로만 존재함. 이미지–텍스트 임베딩 또는 제로샷 엔드포인트가 없으며 대조 학습도 지원하지 않음. |
| MAE 및 DINO / DINOv2 / DINOv3 | 2021–2025 | 미지원 | 근거를 찾을 수 없음. |
| JEPA 패밀리: I-JEPA, V-JEPA 2, LeJEPA | 2023–2026 | 부분 지원 | `basalt models train-jepa`는 다중 뷰(multi-view) 텍스트에서 LeJEPA LoRA 및 프로젝터를 학습함 ([`LeJEPALoss.swift`](../../Sources/BasaltInference/LeJEPALoss.swift), [commands](../commands.md)). 이미지 또는 비디오 JEPA는 없음. |
| 멀티모달/3D RoPE를 갖춘 네이티브 멀티모달 LLM (Llama 4 조기 융합, Qwen-VL M-RoPE, Kimi K2.5) | 2024–2026 | 지원됨 | MLXVLM 패밀리 gemma4, qwen3_5, qwen3_vl, mistral3 및 muse_glimmer. Qwen3.8 `mrope_section`은 포크에서 처리됨. OCR은 DeepSeek-OCR-2 및 PaddleOCR-VL에서 실행됨. 비디오는 [`Fractional3DMultimodalRoPE.swift`](../../Sources/BasaltInference/Video/Fractional3DMultimodalRoPE.swift)를 사용함. |

### 음성 및 전이중(full-duplex) 오디오 (STT / TTS / STS)

| 메커니즘 / 모델 유형 | 장 (연도) | basalt에서의 상태 | basalt 내 위치 |
|---|---|---|---|
| CTC | 2006; B.12 | 부분 지원 | 엔드포인트가 없는 CTC 강제 정렬(forced-alignment) 코어 ([`SpeechEnhancementAndAligner.swift`](../../Sources/BasaltInference/Speech/SpeechEnhancementAndAligner.swift) 내 `Qwen3CTCAlignerCore`) |
| RNN-Transducer 및 TDT | 2012, 2023; B.12 | 미지원 | Nemotron 3.5 Transcribe는 트랜스듀서(transducer) 헤드가 아니라 자체 LLM으로 디코딩함. |
| Conformer 인코더 및 화자 분리(diarisation)를 갖춘 오디오 LLM (Conformer, SALM / Voxtral, Nemotron 3.5 Transcribe) | 2020, 2025–2026; B.2 | 지원됨 | Nemotron 3.5 Transcribe는 `/v1/audio/transcriptions` 뒤에서 Conformer 인코더([`NemotronTranscribeEncoder.swift`](../../Sources/BasaltInference/NemotronTranscribeEncoder.swift)), Sortformer 화자 분리기([`NemotronTranscribeDiarizer.swift`](../../Sources/BasaltInference/NemotronTranscribeDiarizer.swift)) 및 Nemotron-H LLM을 결합함 ([#230](https://github.com/goodmai/basalt/issues/230)). 실제 모델 테스트([`NemotronTranscribeTests.swift`](../../Tests/BasaltTests/NemotronTranscribeTests.swift))가 있음. |
| Whisper 및 고속 ASR (Parakeet-TDT, Canary, SenseVoice, GigaAM, Voxtral Realtime) | 2022–2026 | 지원됨 | `/v1/audio/transcriptions`는 `SpeechRecognitionModel`을 통해 Whisper(`whisper`, [`Speech/Whisper`](../../Sources/BasaltInference/Speech/Whisper/), [#838](https://github.com/goodmai/basalt/pull/838))와 Parakeet-TDT([`Speech/Parakeet`](../../Sources/BasaltInference/Speech/Parakeet/), [#839](https://github.com/goodmai/basalt/pull/839))를 라우팅하며, [#818](https://github.com/goodmai/basalt/issues/818)에서 실제 가중치로 측정됨. mlx-community Whisper 저장소에는 여전히 `tokenizer.json`이 필요함 ([#851](https://github.com/goodmai/basalt/issues/851)). Canary, SenseVoice, GigaAM 및 Voxtral Realtime은 지원되지 않음. |
| 자기지도 학습 음성 인코더 (wav2vec 2.0, HuBERT, WavLM) | 2019–2021 | 미지원 | 근거를 찾을 수 없음. |
| 자기회귀 및 플로우 기반 파형 모델 (WaveNet, RealNVP, Glow, WaveGlow) | 2016–2018 | 미지원 | 근거를 찾을 수 없음. |
| GAN으로 학습된 보코더 또는 코덱 디코더 (HiFi-GAN, DAC) | 2020, 2023 | 지원됨 | ZONOS3-Mini는 DAC 스타일 디코더로 디코딩함 ([`Zonos3MiniCodec.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniCodec.swift), [`Zonos3MiniTests.swift`](../../Tests/BasaltTests/Zonos3MiniTests.swift)). 다른 TTS 백엔드의 iSTFTNet 및 Vocos 모듈은 스캐폴드(scaffold)임. |
| 지속 시간 예측기(duration predictor)를 갖춘 비자기회귀 TTS (FastSpeech, VITS, Kokoro) | 2019, 2021, 2025 | 부분 지원 | Kokoro-82M 모듈([`KokoroMLXSynthesizer.swift`](../../Sources/BasaltInference/TTS/KokoroMLXSynthesizer.swift))은 시드된 스켈레톤([`TTSAudioConditioning.swift`](../../Sources/BasaltInference/TTS/TTSAudioConditioning.swift))과 키 및 형상이 일치하는 가중치만 로드함. 패리티(parity) 테스트는 찾을 수 없음. |
| RVQ 신경망 코덱 (SoundStream, EnCodec, Mimi) 및 Mimi 기반 Pocket TTS | 2021–2026; B.12 | 부분 지원 | Mimi 및 SNAC 스타일 코덱 모듈은 무작위 `.tiny` 초기화에서 시작함 ([`StreamingAudioCodecs.swift`](../../Sources/BasaltInference/Speech/StreamingAudioCodecs.swift)). `PocketTTSSynthesizer`는 무작위 임베딩을 통해 문자를 코드로 매핑하는 플레이스홀더임 ([`SopranoAndPocketSynthesizers.swift`](../../Sources/BasaltInference/Speech/SopranoAndPocketSynthesizers.swift)). |
| FSQ 코드북 (CosyVoice 3) | 2025; B.12 | 지원됨 | ZONOS3-Mini는 32개 코드북 FSQ 멀티헤드 DAC를 사용함 ([#525](https://github.com/goodmai/basalt/issues/525), [#527](https://github.com/goodmai/basalt/issues/527)). |
| 코덱 언어 모델 TTS (VALL-E, Fish-Speech, Qwen3-TTS) | 2023–2026 | 지원됨 | ZONOS3-Mini는 RTF 0.23–0.26으로 코덱 토큰 위에서 1.6B Llama 백본을 실행함 ([`Zonos3MiniLM.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniLM.swift), [#527](https://github.com/goodmai/basalt/issues/527)). Qwen3-TTS 모듈([`Qwen3TTSSynthesizer.swift`](../../Sources/BasaltInference/TTS/Qwen3TTSSynthesizer.swift))은 스캐폴드임. |
| 플로우 매칭(Flow-matching) TTS (F5-TTS, CosyVoice 3) | 2024–2025 | 부분 지원 | [`CosyVoice3Modules.swift`](../../Sources/BasaltInference/TTS/CosyVoice3Modules.swift)는 최선 노력(best-effort) 방식으로 가중치를 로드하는 시드된 스캐폴드임. |
| 전이중(Full-duplex) 음성 LM (Mimi를 사용하는 Moshi) | 2024; B.12 | 부분 지원 | LFM2.5-Audio 전이중 세션 러너는 가중치를 로드하지 않음 ([`LFM25AudioSessionRunner.swift`](../../Sources/BasaltInference/Speech/LFM25AudioSessionRunner.swift)). Mac 앱의 핸즈프리 음성은 SpeechAnalyzer, LLM 및 TTS의 캐스케이드(cascade)로 구성됨 ([#604](https://github.com/goodmai/basalt/issues/604)). |
| 페르소나 프롬프트 기반 전이중, 도구 호출을 지원하는 전이중, 및 Omni Thinker–Talker (PersonaPlex, NemotronLabs VoiceChat, Qwen-Omni) | 2025–2026; B.12 | 미지원 | 근거를 찾을 수 없음. |
### 이미지 및 비디오 생성 (Diffusion / Video)

이미지 및 비디오 백엔드가 라우팅되어 있습니다([`RESTServer.swift`](../../Sources/BasaltServer/REST/RESTServer.swift)의 `/v1/images/*`, `/v1/videos/*`). 각 백엔드는 시드된(seeded) 스켈레톤을 생성하고 키(key)와 형상(shape)이 일치하는 safetensors만 복사합니다([`ImageRunnerCore.swift`](../../Sources/BasaltInference/Image/ImageRunnerCore.swift), [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)). 이미지 텍스트 조건화(text conditioning)는 Fourier 해시 임베더(hash embedder)입니다([`SharedTextEncoderBridge.swift`](../../Sources/BasaltInference/Image/SharedTextEncoderBridge.swift)). 실제 체크포인트 동등성(parity) 테스트는 발견되지 않았으므로, 이 메커니즘들은 부분 지원(partial)으로 평가됩니다.

| 메커니즘 / 모델 유형 | 챕터 (연도) | basalt 지원 상태 | basalt 내 위치 |
|---|---|---|---|
| VAE | 2013 | 부분 지원 | 이미지 및 비디오 스캐폴드 내 VAE 디코더 ([`Causal3DVAE.swift`](../../Sources/BasaltInference/Video/Causal3DVAE.swift)) |
| GAN | 2014 | 부분 지원 | ZONOS3 DAC와 같은 GAN으로 학습된 디코더의 추론 전용 지원. 적대적 학습(adversarial training) 없음. |
| DDPM, DDIM, Score SDE 및 EDM | 2015–2022 | 미지원 | ε-prediction 또는 DDIM 샘플러가 발견되지 않음. 샘플러들은 속도장(velocity field)을 적분함. |
| Classifier-free guidance | 2022 | 지원됨 | ZONOS3는 CFG 1.5를 사용함([`Zonos3MiniSampling.swift`](../../Sources/BasaltInference/TTS/Zonos3MiniSampling.swift), [#527](https://github.com/goodmai/basalt/issues/527)). 이미지 및 비디오 스캐폴드 역시 guidance scale을 인자로 받음. |
| DiT 및 adaLN-Zero를 사용한 잠재 확산 (LDM, DiT) | 2021–2022 | 부분 지원 | [`ImageDiTModules.swift`](../../Sources/BasaltInference/Image/ImageDiTModules.swift) 및 [`PixelDiTModules.swift`](../../Sources/BasaltInference/Image/PixelDiTModules.swift) (스캐폴드) |
| Rectified flow 및 flow matching | 2022; B.10 | 부분 지원 | [`S3DiTSynthesizer.swift`](../../Sources/BasaltInference/Image/S3DiTSynthesizer.swift) 및 [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) 내 속도장(velocity-field) 샘플러 (스캐폴드) |
| MMDiT 이중 스트림 및 단일 스트림 블록, 그리고 인컨텍스트 편집 (SD3, FLUX.1, FLUX.1 Kontext / FLUX.2) | 2024–2025 | 부분 지원 | [`FluxKleinSynthesizer.swift`](../../Sources/BasaltInference/Image/FluxKleinSynthesizer.swift) 내 `dualBlocks` 및 `singleBlocks`. 참조 이미지 편집은 `/v1/images/edits`를 통해 처리됨([`ReferenceImageKVCache.swift`](../../Sources/BasaltInference/Image/ReferenceImageKVCache.swift), [#605](https://github.com/goodmai/basalt/issues/605)) (스캐폴드). |
| REPA 및 분리된 DDT (decoupled DDT) | 2024–2026; B.10 | 미지원 | 둘 다 DINOv2 특징(feature)과의 학습 시점 정렬(alignment) 기법임. 구현 근거가 발견되지 않음. |
| Wan 2.2의 SNR 전환 기반 2-전문가 디노이저를 포함한 인과적 3D VAE 기반 비디오 DiT (CogVideoX, HunyuanVideo, LTX-Video, Wan) | 2024–2025 | 부분 지원 | `serve --video-model` 및 `/v1/videos/generations` ([`PhasedVideoRunnerActor.swift`](../../Sources/BasaltInference/Video/PhasedVideoRunnerActor.swift), [#608](https://github.com/goodmai/basalt/issues/608)–[#611](https://github.com/goodmai/basalt/issues/611)). 비디오 DiT는 SNR 전환 없이 일반 전문가(4개 전문가, top-2)로 토큰을 라우팅함([`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift)). |
| 오디오–비디오 이중 스트림 DiT (LTX-2, LTX-2.5) | 2026 | 부분 지원 | [`AudioVisualVideoDiTModels.swift`](../../Sources/BasaltInference/Video/AudioVisualVideoDiTModels.swift) 내 오디오 입력 스트림. `ltx_2_5_av` 디렉터리는 [`VideoDiTCheckpointCompat.swift`](../../Sources/BasaltInference/Video/VideoDiTCheckpointCompat.swift)에서 감지됨(스캐폴드). |

### 토큰화 및 임베딩

| 메커니즘 / 모델 유형 | 챕터 (연도) | basalt 지원 상태 | basalt 내 위치 |
|---|---|---|---|
| BPE 및 SentencePiece/Unigram 토크나이저 | 2015, 2018 | 지원됨 | swift-transformers 토크나이저가 모든 모델을 지원함([CHANGELOG 0.10.0](../../CHANGELOG.md)). |
| 대조 텍스트 임베딩 및 검색 (InfoNCE/CPC, RAG) | 2018, 2020 | 부분 지원 | `/v1/embeddings` 및 `/v1/rerank` ([#178](https://github.com/goodmai/basalt/issues/178)), 그리고 LANTERN 시맨틱 캐시([#625](https://github.com/goodmai/basalt/issues/625)). 검색 인덱스나 RAG 파이프라인은 발견되지 않음. |

### 주요 모델 패밀리 (Tables A.2–A.3)

| 메커니즘 / 모델 유형 | 챕터 (연도) | basalt 지원 상태 | basalt 내 위치 |
|---|---|---|---|
| 이미 제공 중인 패밀리: Qwen3 및 Qwen 3.5/3.8, Gemma 4, Nemotron 3/3.5, GLM-4.5, Inkling 2 Mini | 2025–2026 | 지원됨 | [`ModelCapabilities.swift`](../../Sources/BasaltInference/ModelCapabilities.swift)의 검증된 항목들. 골든 테스트는 Gemma 4 26B-A4B, Qwen3.8-27B 및 nemotron_h를 다룸. `glm4_moe`는 포크에서 가져온 것으로 미검증 상태임. Inkling 2는 mlx-lm과 동등성(parity)을 가짐([#755](https://github.com/goodmai/basalt/issues/755)). |
| DeepSeek-V3 / R1 | 2024–2025 | 지원됨 | `deepseek_v3` ([`DeepseekV3.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/Models/DeepseekV3.swift)), basalt에서는 미검증. 671B 규모이므로 대부분의 Mac 용량을 초과함. |
| Kimi K2 | 2025 | 부분 지원 | DeepSeek-V3 레이아웃은 로드되지만 `kimi_k2` 모델 타입이 매핑되어 있지 않음. 도구 호출(tool-call) 파서만 존재함([`ToolCallFormat.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLMCommon/Tool/ToolCallFormat.swift)). |
| Llama 4 Scout / Maverick | 2025 | 미지원 | 포크 팩토리([`LLMModelFactory.swift`](https://github.com/goodmai/mlx-swift-lm/blob/8e76c2fb9322f9bccc2724fc7c4eebb19fe28f8a/Libraries/MLXLLM/LLMModelFactory.swift))에 `llama4` 모델 타입이 없음. |
| 희소 어텐션(sparse-attention) 프런티어 모델: DeepSeek-V3.2, GLM-5, DeepSeek V4 Pro, Kimi K3, Tencent Hy4 | 2025–2026 | 미지원 | 이 패밀리들에 대한 모델 타입이 없음. DSA, Gated MLA 및 iHC는 소형 픽스처(tiny-fixture) 메커니즘으로만 존재하며([#864](https://github.com/goodmai/basalt/pull/864)), CSA/HCA는 없음. KDA와 AttnRes는 별도로 존재함(bailing_hybrid, Inkling 2). |

### 적응형 런타임, 바이너리 아티팩트 및 Wave 12–17 아키텍처 (`BSL-101..402`)

| 메커니즘 / 모델 유형 | 챕터 (연도) | basalt 지원 상태 | basalt 내 위치 |
|---|---|---|---|
| 적응형 런타임, 선언적 토폴로지 및 `.bslt` RFC-001 (`BSL-101..402`) | 2026–2027 | 지원됨 | `BSL-101` ([`TensorTopologyScanner.swift`](../../Sources/BasaltCore/Topology/TensorTopologyScanner.swift), [`ArchitectureIntrospector.swift`](../../Sources/BasaltCore/Topology/ArchitectureIntrospector.swift), `BSL-401` 이종(exotic) IR), `BSL-103` ([`UMACapacityPlanner.swift`](../../Sources/BasaltCore/UMA/UMACapacityPlanner.swift), [`MemoryGovernor.swift`](../../Sources/BasaltInference/UMA/MemoryGovernor.swift)), `BSL-201` ([`DynamicGraphAssembler.swift`](../../Sources/BasaltInference/DynamicGraph/DynamicGraphAssembler.swift), [`LazyWeightStore.swift`](../../Sources/BasaltInference/DynamicGraph/LazyWeightStore.swift)), `BSL-202` ([`AdaptiveKVScheduler.swift`](../../Sources/BasaltInference/UMA/AdaptiveKVScheduler.swift)), `BSL-301`/`BSL-302` (`basalt explain`, `basalt lock`, [`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift)), 그리고 `BSL-303` (`.bslt` [RFC-001](../rfc/RFC-001.md) 16 KiB 정렬 컨테이너: [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Qwen4 하이브리드 (`qwen4`, `qwen4_exp`: GDN + QSA, MACaQ, MTP, PLE) | 2026 | 지원됨 | [`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4ExpModel.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpModel.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), [`Qwen4ExpMTP.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ExpMTP.swift), 그리고 MACaQ 동등성(parity)을 갖춘 융합 Metal 커널([`Qwen4Primitives+Fused.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Primitives+Fused.swift))([#1205](https://github.com/goodmai/basalt/issues/1205), [#1231](https://github.com/goodmai/basalt/pull/1231), [#1232](https://github.com/goodmai/basalt/pull/1232)). |
| Gemma 4 패밀리 (`gemma4`, `gemma4_unified`, QAT / MACaQ / PLE, MedGemma 2, CellGemma) | 2026 | 지원됨 | `Gemma4Text` / `Gemma4` (5:1 슬라이딩 윈도우 + 전역 p-RoPE 0.25, `K=V` [`KEqVRowKVCache.swift`](../../Sources/BasaltInference/KV/KEqVRowKVCache.swift), PLE, 골든 검증 완료된 `gemma-4-26B-A4B-it-qat-4bit`, PV-MACaQ 3.2 bpw) 및 [`MedGemma2Profile.swift`](../../Sources/BasaltCore/MedGemma/MedGemma2Profile.swift), [`CellGemmaProfile.swift`](../../Sources/BasaltCore/CellGemma/CellGemmaProfile.swift) ([#645](https://github.com/goodmai/basalt/issues/645), [#1235](https://github.com/goodmai/basalt/pull/1235)). |
| Inkling 2 P1–P3 (`inkling2`, `inkling2_loop`, AttnRes + DSpark + loop exit) | 2026 | 지원됨 | P1–P3 동등성(parity)을 완료한 [`Inkling2Model.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Model.swift), [`Inkling2Checkpoint.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2Checkpoint.swift), [`Inkling2DSpark.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2DSpark.swift), [`Inkling2WindowKVCache.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2WindowKVCache.swift), 및 [`Inkling2LoopExit.swift`](../../Sources/BasaltInference/Models/Inkling2/Inkling2LoopExit.swift) ([#650](https://github.com/goodmai/basalt/issues/650), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| GigaChat4 및 DeepSeek-V1 (`gigachat4`, `deepseek`) | 2026 | 지원됨 | [`GigaChat4Model.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4Model.swift), [`GigaChat4Configuration.swift`](../../Sources/BasaltCore/Models/GigaChat4Configuration.swift), [`GigaChat4AttentionAndMoE.swift`](../../Sources/BasaltInference/Models/GigaChat4/GigaChat4AttentionAndMoE.swift) ([#894](https://github.com/goodmai/basalt/issues/894)) 및 `DeepSeek-MoE v1` (`deepseek`, [#896](https://github.com/goodmai/basalt/issues/896), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Granite Docling V2 및 DeepSeek-VL2 + Unlimited-SVG | 2026 | 지원됨 | [`GraniteDoclingModel.swift`](../../Sources/BasaltInference/Models/GraniteDocling/GraniteDoclingModel.swift) (`granite_docling_v2`, [`OCRRecipe.swift`](../../Sources/BasaltCore/OCR/OCRRecipe.swift)) 및 유계(bounded) Unlimited-SVG 검증을 갖춘 [`DeepseekVLV2Model.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2Model.swift) ([`DeepseekVLV2DeepEncoder.swift`](../../Sources/BasaltInference/Models/DeepseekVLV2/DeepseekVLV2DeepEncoder.swift) 내 `SVGStreamSanityHarness` / `SVGStreamValidator`, [#1235](https://github.com/goodmai/basalt/pull/1235)). |

### Wave 12–13 및 `v0.18.0` 실제 가중치 완료 항목 (2026–2027)

| 메커니즘 / 모델 유형 | 챕터 (연도) | basalt 지원 상태 | basalt 내 위치 |
|---|---|---|---|
| `Ideogram-4.6-dev` 및 `Kandinsky-ImageSR-2.0` (`ideogram_4_6`, `kandinsky_sr2`) | 2026 | 지원됨 | Qwen3-VL 텍스트 인코더 및 Flux2 VAE 동등성(parity)을 갖춘 `Ideogram46Model` / `Ideogram46Synthesizer` ([`Ideogram46Model.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Model.swift), [`Ideogram46Synthesizer.swift`](../../Sources/BasaltInference/Models/Ideogram46/Ideogram46Synthesizer.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1275](https://github.com/goodmai/basalt/pull/1275), [#1289](https://github.com/goodmai/basalt/pull/1289)) 및 diffusers와 통합 체크포인트(unified-checkpoint) VAE 라우팅을 갖춘 `KandinskyImageSR2Model` / `KandinskyImageSR2Loader` ([`KandinskyImageSR2Model.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Model.swift), [`KandinskyImageSR2Loader.swift`](../../Sources/BasaltInference/Models/KandinskySR2/KandinskyImageSR2Loader.swift), [#1259](https://github.com/goodmai/basalt/issues/1259), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1285](https://github.com/goodmai/basalt/pull/1285)). |
| `LTX-2.5` (48L AV-DiT + 3D VAE) 및 `Magenta-RT3` (`ltx_2_5_av`, `magenta_realtime_3`) | 2026 | 지원됨 | 실제 가중치 48계층 `LTX25RealTransformer` + `LTX25RealVideoVAE` ([`LTX25RealTransformer.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealTransformer.swift), [`LTX25RealVideoVAE.swift`](../../Sources/BasaltInference/Video/LTX25/LTX25RealVideoVAE.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)) 및 `Magenta-Realtime-3` 스트리밍 오디오 생성 ([`MagentaRealtime3Blocks.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Blocks.swift), [`MagentaRealtime3Checkpoint.swift`](../../Sources/BasaltInference/Models/MagentaRealtime3/MagentaRealtime3Checkpoint.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1272](https://github.com/goodmai/basalt/pull/1272), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `Mirage` 및 `Theta-3B` (`mirage`, `theta`) | 2026 | 지원됨 | `.cact` 토크나이저, 비전 `level_memory`/레터박스(letterbox)/밀집(dense) pre-norm, 그리고 `HadamardMLP` 동등성(parity)을 갖춘 `Mirage` 실제 가중치 로더 ([`MirageDecoder.swift`](../../Sources/BasaltInference/Models/Mirage/MirageDecoder.swift), [`MirageCheckpoint.swift`](../../Sources/BasaltInference/Models/Mirage/MirageCheckpoint.swift), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1288](https://github.com/goodmai/basalt/pull/1288)), 및 `Theta-3B` 실제 태스크 동등성(parity) ([`ThetaModel.swift`](../../Sources/BasaltInference/Models/Theta/ThetaModel.swift), [`ThetaAutoEncoder.swift`](../../Sources/BasaltInference/Models/Theta/ThetaAutoEncoder.swift), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| 비전 세그멘테이션, 3D 포즈 및 뇌과학 파운데이션 모델 (`SAM3`, `SAM3DBody`, `UniversalBrain`) | 2026 | 지원됨 | OIHW 컨볼루션 전치(transposition)가 적용된 `facebook/sam3` ([`SAM3MaskDecoder.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3MaskDecoder.swift), [`SAM3Loader.swift`](../../Sources/BasaltInference/Models/SAM3/SAM3Loader.swift)), `sam-3d-body-dinov3` ([`SAM3DBodyConfiguration.swift`](../../Sources/BasaltCore/Models/SAM3DBodyConfiguration.swift)), 및 `universal-brain-base` ([`UniversalBrainBaseModel.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseModel.swift), [`UniversalBrainBaseLoader.swift`](../../Sources/BasaltInference/Models/UniversalBrain/UniversalBrainBaseLoader.swift)) 실제 가중치 완료 항목 ([#1260](https://github.com/goodmai/basalt/issues/1260), [#1271](https://github.com/goodmai/basalt/pull/1271), [#1274](https://github.com/goodmai/basalt/pull/1274), [#1279](https://github.com/goodmai/basalt/pull/1279), [#1289](https://github.com/goodmai/basalt/pull/1289)). |
| `PHOTON` 계층적 잠재 자기회귀 LM (`photon`) | 2026 | 지원됨 | Qwen3 업사이클링용 선택적 QK-Norm을 갖춘 계층적 U-Net 레벨, `L=1` `recGen`, 희소 캐시 왕복(round-trip), 및 브리지 초기화 ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)). |
| `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)`, `MACaQ` 융합 Metal 플립(flip) 커널, 및 `TS Solver v3 95%` | 2026 | 지원됨 | `Qwen4-35B-A3B` PromptCache 재사용 및 `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287)); `MACaQ` 융합 Metal 플립 커널, 스케일 불변(scale-invariant) 수용, E2M1 동점(ties), 3D MoE GGUF 역변환(untransform), 및 W4A4/W4A8 폴백(fallback) ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)); 그리고 **TS Solver v3 95%** (7개 버킷 95.00% 숙달도 `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |

**총계 (Waves 12–17 및 `v0.18.0` 기준 업데이트, 2026-12-11): 132개 항목 — 지원됨(supported) 69, 부분 지원(partial) 41, 미지원(not yet) 18, 범위 외(out of scope) 4.**
## **참고문헌**

참고문헌에는 **개별 번호가 매겨진 445개의 1차 문헌**(1958–2027년 기간의 학술 논문, 기초 단행본 및 오픈 리포지토리)이 연대순으로 수록되어 있습니다:

> 1. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408.82  
> 2. von Neumann, J. (1958). *The Computer and the Brain*. Yale University Press.  
> 3. Hubel, D. H., & Wiesel, T. N. (1959). Receptive fields of single neurones in the cat's striate cortex. *The Journal of Physiology*, 148(3), 574–591.86  
> 4. Selfridge, O. G. (1959). Pandemonium: A paradigm for learning. *Proceedings of the Symposium on Mechanisation of Thought Processes*, HMSO, 511–529.87  
> 5. Samuel, A. L. (1959). Some studies in machine learning using the game of checkers. *IBM Journal of Research and Development*, 3(3), 210–229.  
> 6. Widrow, B., & Hoff, M. E. (1960). Adaptive switching circuits (ADALINE & LMS). *IRE WESCON Convention Record*, Part 4, 96–104.88  
> 7. Kelley, H. J. (1960). Gradient theory of optimal flight paths. *ARS Journal*, 30(10), 947–954.7  
> 8. Steinbuch, K. (1961). Die Lernmatrix. *Kybernetik*, 1(1), 36–45.91  
> 9. Caianiello, E. R. (1961). Outline of a theory of thought-processes and thinking machines. *Journal of Theoretical Biology*, 1(2), 204–235.  
> 10. Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, 12, 615–622.92  
> 11. Rosenblatt, F. (1962). *Principles of Neurodynamics: Perceptrons and the Theory of Brain Mechanisms*. Spartan Books.  
> 12. Widrow, B. (1962). Generalization and information storage in networks of adaline "neurons" (MADALINE). *Self-Organizing Systems*, Spartan Books, 435–461.  
> 13. Block, H. D. (1962). The perceptron: A model for brain functioning. I. *Reviews of Modern Physics*, 34(1), 123–135.94  
> 14. Hubel, D. H., & Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology*, 160(1), 106–154.96  
> 15. Vapnik, V. N., & Lerner, A. Y. (1963). Pattern recognition using generalized portraits. *Avtomatika i Telemekhanika*, 24(6), 774–780.98  
> 16. Steinbuch, K., & Piske, U. A. W. (1963). Learning matrices and their applications. *IEEE Transactions on Electronic Computers*, EC-12(6), 846–862.  
> 17. Dreyfus, S. E. (1962/1963). Variational problems with inequality constraints. *Journal of Mathematical Analysis and Applications*, 4(2), 297–308.7  
> 18. Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods (Heavy-Ball Momentum). *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.100  
> 19. Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964). Theoretical foundations of the potential function method in pattern recognition learning. *Automation and Remote Control*, 25, 821–837.20  
> 20. Wengert, R. E. (1964). A simple automatic derivative evaluation program. *Communications of the ACM*, 7(8), 463–464.  
> 21. Ivakhnenko, A. G., & Lapa, V. G. (1965). *Cybernetic Predicting Devices* (Кибернетические предсказывающие устройства). Наукова думка.7  
> 22. Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3), 326–334.  
> 23. Nilsson, N. J. (1965). *Learning Machines: Foundations of Trainable Pattern-Classifying Systems*. McGraw-Hill.88  
> 24. Ho, Y.-C., & Kashyap, R. L. (1965). An algorithm for linear inequalities and its applications. *IEEE Transactions on Electronic Computers*, EC-14(5), 683–688.  
> 25. Tsypkin, Y. Z. (1966). Adaptation, training and self-organization in automatic systems. *Avtomatika i Telemekhanika*, 27(1), 23–61.106  
> 26. Braverman, E. M. (1966). The method of potential functions in the problem of training machines to recognize patterns without a teacher. *Avtomatika i Telemekhanika*, 27(10), 100–121.103  
> 27. Fogel, L. J., Owens, A. J., & Walsh, M. J. (1966). *Artificial Intelligence through Simulated Evolution*. John Wiley & Sons.  
> 28. Amari, S.-I. (1967). A theory of adaptive pattern classifiers. *IEEE Transactions on Electronic Computers*, EC-16(3), 299–307.21  
> 29. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.  
> 30. Sinkhorn, R., & Knopp, P. (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics*, 21(2), 343–348.61  
> 31. Ivakhnenko, A. G. (1968). The group method of data handling — a rival of the method of stochastic approximation. *Soviet Automatic Control*, 13(3), 43–55.104  
> 32. Grossberg, S. (1968). Some nonlinear networks capable of learning a spatial pattern of arbitrary complexity. *PNAS*, 59(2), 368–372.109  
> 33. Vapnik, V. N., & Chervonenkis, A. Y. (1968). On the uniform convergence of relative frequencies of events to their probabilities. *Doklady Akademii Nauk SSSR*, 181(4), 781–783.  
> 34. Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.82  
> 35. Bryson, A. E., & Ho, Y.-C. (1969). *Applied Optimal Control: Optimization, Estimation, and Control*. Blaisdell Publishing.7  
> 36. Fukushima, K. (1969). Visual feature extraction by a multilayered network of analog threshold elements. *IEEE Transactions on Systems Science and Cybernetics*, 5(4), 322–333.85  
> 37. Linnainmaa, S. (1970). *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors*. Master's Thesis, University of Helsinki.113  
> 38. Goldfarb, D. (1970). A family of variable-metric methods derived by variational means (BFGS). *Mathematics of Computation*, 24(109), 23–26.  
> 39. Ivakhnenko, A. G. (1970). Heuristic self-organization in problems of engineering cybernetics. *Automatica*, 6(2), 207–219.115  
> 40. Ivakhnenko, A. G. (1971). Polynomial theory of complex systems. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-1(4), 364–378.115  
> 41. Marr, D. (1971). Simple memory: A theory for archicortex. *Philosophical Transactions of the Royal Society of London B*, 262(841), 23–81.7  
> 42. Amari, S.-I. (1972). Learning patterns and pattern sequences by self-organizing nets of threshold elements. *IEEE Transactions on Computers*, C-21(11), 1197–1206.115  
> 43. Kohonen, T. (1972). Correlation matrix memories. *IEEE Transactions on Computers*, C-21(4), 353–359.118  
> 44. Anderson, J. A. (1972). A simple neural network generating an interactive memory. *Mathematical Biosciences*, 14(3–4), 197–220.  
> 45. Nakano, K. (1972). Associatron — A model of associative memory. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-2(3), 380–388.7  
> 46. Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.119  
> 47. von der Malsburg, C. (1973). Self-organization of orientation sensitive cells in the striate cortex. *Kybernetik*, 14(2), 85–100.123  
> 48. Grossberg, S. (1973). Contour enhancement, short term memory, and constancies in reverberating neural networks. *Studies in Applied Mathematics*, 52(3), 213–257.109  
> 49. Wilson, H. R., & Cowan, J. D. (1973). A mathematical theory of the functional dynamics of cortical and thalamic nervous tissue. *Kybernetik*, 13(2), 55–80.125  
> 50. Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. PhD Thesis, Harvard University.123  
> 51. Little, W. A. (1974). The existence of persistent states in the brain. *Mathematical Biosciences*, 19(1–2), 101–120.127  
> 52. Fukushima, K. (1975). Cognitron: A self-organizing multilayered neural network. *Biological Cybernetics*, 20(3–4), 121–136.86  
> 53. Albus, J. S. (1975). A new approach to manipulator control: The cerebellar model articulation controller (CMAC). *Transactions of the ASME, Journal of Dynamic Systems, Measurement, and Control*, 97(3), 220–227.130  
> 54. Sherrington, D., & Kirkpatrick, S. (1975). Solvable model of a spin-glass. *Physical Review Letters*, 35(26), 1792–1796.  
> 55. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.  
> 56. Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160.23  
> 57. Grossberg, S. (1976). Adaptive pattern classification and universal recoding: I & II. *Biological Cybernetics*, 23, 121–134 & 187–202.89  
> 58. Willshaw, D. J., & von der Malsburg, C. (1976). How patterned neural connections can be set up by self-organization. *Proceedings of the Royal Society of London B*, 194(1117), 431–445.  
> 59. Anderson, J. A., Silverstein, J. W., Ritz, S. A., & Jones, R. S. (1977). Distinctive features, categorical perception, and probability learning: Some applications of a neural model (BSB). *Psychological Review*, 84(5), 413–451.122  
> 60. Amari, S.-I. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. *Biological Cybernetics*, 27(2), 77–87.124  
> 61. Kohonen, T. (1977). *Associative Memory: A System-Theoretical Approach*. Springer-Verlag.  
> 62. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS: Series B*, 39(1), 1–38.  
> 63. Little, W. A., & Shaw, G. L. (1978). Analytic study of the memory storage capacity of a neural network. *Mathematical Biosciences*, 39(3–4), 281–290.127  
> 64. Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.  
> 65. Grossberg, S. (1978). A theory of human memory: Self-organization and performance of sensory-motor codes, maps, and plans. *Progress in Theoretical Biology*, 5, 233–374.  
> 66. Fukushima, K. (1979). Improved Cognitron with r.m.s.-type synapses. *Biological Cybernetics*, 32, 97–108.129  
> 67. Fukushima, K. (1979). Neural network model for a mechanism of pattern recognition unaffected by shift in position — Neocognitron (in Japanese). *Transactions of the IECE of Japan*, J62-A(10), 658–665.86  
> 68. Cooper, L. N., Liberman, F., & Oja, E. (1979). A theory for the acquisition and loss of neuron specificity in visual cortex. *Biological Cybernetics*, 33(1), 9–28.  
> 69. Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202.129  
> 70. Grossberg, S. (1980). How does a brain build a cognitive code? *Psychological Review*, 87(1), 1–51.  
> 71. Baur, W., & Strassen, V. (1983/1980). The complexity of partial derivatives. *Theoretical Computer Science*, 22(3), 317–330.114  
> 72. Hinton, G. E., & Anderson, J. A. (Eds.). (1981). *Parallel Models of Associative Memory*. Lawrence Erlbaum Associates.  
> 73. McClelland, J. L., & Rumelhart, D. E. (1981). An interactive activation model of context effects in letter perception: Part 1\. *Psychological Review*, 88(5), 375–407.  
> 74. Barto, A. G., Sutton, R. S., & Brouwer, P. S. (1981). Associative search network: A reinforcement learning associative memory. *Biological Cybernetics*, 40(3), 201–211.  
> 75. Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 2554–2558.124  
> 76. Werbos, P. J. (1982). Applications of advances in nonlinear sensitivity analysis. *System Modeling and Optimization (IFIP)*, Springer, 762–770.7  
> 77. Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics*, 43(1), 59–69.  
> 78. Oja, E. (1982). Simplified neuron model as a principal component analyzer. *Journal of Mathematical Biology*, 15(3), 267–273.  
> 79. Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity: Orientation specificity and binocular interaction in visual cortex. *Journal of Neuroscience*, 2(1), 32–48.  
> 80. Marr, D. (1982). *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information*. W. H. Freeman.  
> 81. Nesterov, Y. E. (1983). A method for solving the convex programming problem with convergence rate ![](images/image384.png). *Doklady Akademii Nauk SSSR*, 269(3), 543–547 (*Soviet Math. Dokl.*, 27(2), 372–376).143  
> 82. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671–680.144  
> 83. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE TSMC*, SMC-13(5), 834–846.  
> 84. Valiant, L. G. (1984). A theory of the learnable. *Communications of the ACM*, 27(11), 1134–1142.147  
> 85. Hopfield, J. J. (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *PNAS*, 81(10), 3088–3092.  
> 86. Geman, S., & Geman, D. (1984). Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images. *IEEE TPAMI*, 6(6), 721–741.  
> 87. Kohonen, T. (1984). *Self-Organization and Associative Memory*. Springer-Verlag.  
> 88. Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.149  
> 89. LeCun, Y. (1985). Une procédure d'apprentissage pour réseau à seuil asymétrique. *Proceedings of Cognitiva 85*, 599–604.  
> 90. Parker, D. B. (1985). *Learning-Logic*. Technical Report TR-47, Center for Computational Research in Economics and Management Science, MIT.  
> 91. Rumelhart, D. E., & Zipser, D. (1985). Feature discovery by competitive learning. *Cognitive Science*, 9(1), 75–112.  
> 92. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.115  
> 93. Rumelhart, D. E., McClelland, J. L., & the PDP Research Group. (1986). *Parallel Distributed Processing: Explorations in the Microstructure of Cognition* (Vols. 1 & 2). MIT Press.150  
> 94. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Vol. 1, pp. 194–281). MIT Press.  
> 95. Jordan, M. I. (1986). *Attractor dynamics and parallelism in a connectionist sequential machine*. Proceedings of the 8th Annual Conference of the Cognitive Science Society, 531–546.  
> 96. Sejnowski, T. J., & Rosenberg, C. R. (1987/1986). Parallel networks that learn to pronounce English text (NETtalk). *Complex Systems*, 1(1), 145–168.  
> 97. Waibel, A., Hanazawa, T., Hinton, G., Shikano, K., & Lang, K. J. (1989/1987). Phoneme recognition using time-delay neural networks (TDNN). *IEEE TASSP*, 37(3), 328–339 (ATR TR-I-0006, 1987).87  
> 98. Hinton, G. E., & Plaut, D. C. (1987). Using fast weights to deblur old memories. *Proceedings of the 9th Annual Conference of the Cognitive Science Society*, 177–186.45  
> 99. Ballard, D. H. (1987). Modular learning in neural networks. *Proceedings of AAAI-87*, 279–284.  
> 100. Carpenter, G. A., & Grossberg, S. (1987). A massively parallel architecture for a self-organizing neural pattern recognition machine (ART 1). *Computer Vision, Graphics, and Image Processing*, 37(1), 54–115.  
> 101. Pineda, F. J. (1987). Generalization of back-propagation to recurrent neural networks. *Physical Review Letters*, 59(19), 2229–2232.  
> 102. Zhang, W., Tanida, J., Itoh, K., & Ichioka, Y. (1988). Shift-invariant pattern recognition neural network and its optical architecture. *Proceedings of Annual Conference of the Japan Society of Applied Physics*, 2147–2151.20  
> 103. Broomhead, D. S., & Lowe, D. (1988). Multivariable functional interpolation and adaptive networks (RBF). *Complex Systems*, 2, 321–355.  
> 104. Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. *Machine Learning*, 3(1), 9–44.  
> 105. Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular value decomposition. *Biological Cybernetics*, 59(4–5), 291–294.  
> 106. Kosko, B. (1988). Bidirectional associative memories. *IEEE TSMC*, 18(1), 49–60.  
> 107. LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). Backpropagation applied to handwritten zip code recognition. *Neural Computation*, 1(4), 541–551.96  
> 108. Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals, and Systems*, 2(4), 303–314.  
> 109. Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.  
> 110. Williams, R. J., & Zipser, D. (1989). A learning algorithm for continually running fully recurrent neural networks (RTRL). *Neural Computation*, 1(2), 270–280.  
> 111. Watkins, C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD Thesis, King's College, University of Cambridge.  
> 112. Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528.153  
> 113. Bridle, J. S. (1990/1989). Probabilistic interpretation of feedforward classification network outputs, with relationships to statistical pattern recognition (Softmax). *Neurocomputing*, Springer, 227–236.  
> 114. Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.154  
> 115. Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560.  
> 116. LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal brain damage. *NeurIPS*, 2, 598–605.  
> 117. Schmidhuber, J. (1990). Making the world differentiable: On using self-supervised fully recurrent neural networks for dynamic reinforcement learning and planning in non-stationary environments. Technical Report FKI-126-90, TU Munich.7  
> 118. Hansen, L. K., & Salamon, P. (1990). Neural network ensembles. *IEEE TPAMI*, 12(10), 993–1001.  
> 119. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.156  
> 120. Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma Thesis, Institut für Informatik, Technische Universität München.7  
> 121. Schmidhuber, J. (1992/1991). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139 (TR FKI-147-91, March 1991).22  
> 122. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE Journal*, 37(2), 233–243.  
> 123. Hertz, J., Krogh, A., & Palmer, R. G. (1991). *Introduction to the Theory of Neural Computation*. Addison-Wesley.  
> 124. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning (REINFORCE). *Machine Learning*, 8(3–4), 229–256.  
> 125. Schmidhuber, J. (1992). Learning complex, extended sequences using the principle of history compression. *Neural Computation*, 4(2), 234–242.22  
> 126. Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.  
> 127. Krogh, A., & Hertz, J. A. (1992). A simple weight decay can improve generalization. *NeurIPS*, 4, 950–957.  
> 128. Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of COLT*, 144–152.  
> 129. Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *NeurIPS*, 6, 737–744.  
> 130. Hinton, G. E., & van Camp, D. (1993). Keeping the neural networks simple by minimizing the description length of the weights. *Proceedings of COLT*, 5–13.  
> 131. Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Transactions on Information Theory*, 39(3), 930–945.  
> 132. Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. *NeurIPS*, 5, 164–171.  
> 133. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.  
> 134. Jordan, M. I., & Jacobs, R. A. (1994). Hierarchical mixtures of experts and the EM algorithm. *Neural Computation*, 6(2), 181–214.  
> 135. Pearlmutter, B. A. (1994). Fast exact multiplication by the Hessian. *Neural Computation*, 6(1), 147–160.  
> 136. Haykin, S. (1994). *Neural Networks: A Comprehensive Foundation*. Macmillan / Prentice Hall.  
> 137. Hinton, G. E., Dayan, P., Frey, B. J., & Neal, R. M. (1995). The "wake-sleep" algorithm for unsupervised neural networks. *Science*, 268(5214), 1158–1161.  
> 138. Bell, A. J., & Sejnowski, T. J. (1995). An information-maximization approach to blind separation and blind deconvolution. *Neural Computation*, 7(6), 1129–1159.  
> 139. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.149  
> 140. LeCun, Y., & Bengio, Y. (1995). Convolutional networks for images, speech, and time series. In *The Handbook of Brain Theory and Neural Networks* (pp. 255–258). MIT Press.  
> 141. Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.88  
> 142. Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive field properties by learning a sparse code for natural images. *Nature*, 381(6583), 607–609.  
> 143. Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Lecture Notes in Statistics, Vol. 118, Springer.  
> 144. Goller, C., & Küchler, A. (1996). Learning task-dependent distributed representations by backpropagation through structure. *Proceedings of IEEE ICNN*, 1, 347–352.  
> 145. Ripley, B. D. (1996). *Pattern Recognition and Neural Networks*. Cambridge University Press.  
> 146. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.155  
> 147. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.  
> 148. Hochreiter, S., & Schmidhuber, J. (1997). Flat minima. *Neural Computation*, 9(1), 1–42.  
> 149. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting (AdaBoost). *Journal of Computer and System Sciences*, 55(1), 119–139.  
> 150. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition (LeNet-5). *Proceedings of the IEEE*, 86(11), 2278–2324.  
> 151. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade* (pp. 9–50). Springer.  
> 152. Amari, S.-I. (1998). Natural gradient works efficiently in learning. *Neural Computation*, 10(2), 251–276.159  
> 153. Sutton, R. S., & Barto, A. G. (1998/2018). *Reinforcement Learning: An Introduction*. MIT Press.152  
> 154. Vapnik, V. N. (1998). *Statistical Learning Theory*. John Wiley & Sons.99  
> 155. Gers, F. A., Schmidhuber, J., & Cummins, F. (1999). Learning to forget: Continual prediction with LSTM. *Proceedings of ICANN*, 2, 850–855.155  
> 156. Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature*, 401(6755), 788–791.  
> 157. Qian, N. (1999). On the momentum term in gradient descent learning algorithms. *Neural Networks*, 12(1), 145–151.  
> 158. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471.  
> 159. Gers, F. A., & Schmidhuber, J. (2000). Recurrent nets that time and count (Peephole LSTM). *Proceedings of IEEE IJCNN*, 3, 189–194.  
> 160. Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2000). Incorporating second-order functional knowledge for better option pricing (Softplus). *NeurIPS*, 13, 472–478.  
> 161. Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for nonlinear dimensionality reduction (Isomap). *Science*, 290(5500), 2319–2323.  
> 162. Roweis, S. T., & Saul, L. K. (2000). Nonlinear dimensionality reduction by locally linear embedding (LLE). *Science*, 290(5500), 2323–2326.  
> 163. Jaeger, H. (2001). *The "echo state" approach to analysing and training recurrent neural networks*. GMD Report 148, German National Research Center for Information Technology.  
> 164. Lafferty, J., McCallum, A., & Pereira, F. C. N. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *ICML*, 282–289.  
> 165. Hastie, T., Tibshirani, R., & Friedman, J. (2001). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.  
> 166. Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.142  
> 167. Maass, W., Natschläger, T., & Markram, H. (2002). Real-time computing without stable states: A new framework for neural computation based on perturbations (LSM). *Neural Computation*, 14(11), 2531–2560.  
> 168. Collins, M. (2002). Discriminative training methods for hidden Markov models: Theory and experiments with perceptron algorithms. *EMNLP*, 1–8.  
> 169. Collobert, R., Bengio, S., & Mariéthoz, J. (2002). *Torch: A modular machine learning software library*. Technical Report IDIAP-RR 02-46.  
> 170. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A neural probabilistic language model. *Journal of Machine Learning Research*, 3, 1137–1155.  
> 171. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for convolutional neural networks applied to visual document analysis. *ICDAR*, 958–963.  
> 172. MacKay, D. J. C. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press.  
> 173. Oh, K.-S., & Jung, K. (2004). GPU implementation of neural networks. *Pattern Recognition*, 37(6), 1311–1314.  
> 174. Ng, A. Y. (2004). Feature selection, ![](images/image137.png) vs. ![](images/image226.png) regularization, and rotational invariance. *ICML*, 78\.  
> 175. Welling, M., Rosen-Zvi, M., & Hinton, G. E. (2004). Exponential family harmoniums with an application to information retrieval. *NeurIPS*, 17, 1481–1488.163  
> 176. Hyvärinen, A. (2005). Estimation of non-normalized statistical models by score matching. *Journal of Machine Learning Research*, 6, 695–709.163  
> 177. Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks*, 18(5–6), 602–610.  
> 178. Chopra, S., Hadsell, R., & LeCun, Y. (2005). Learning a similarity metric discriminatively, with application to face verification. *CVPR*, 1, 539–546.  
> 179. Gori, M., Monfardini, G., & Scarselli, F. (2005). A new model for learning in graph domains. *IEEE IJCNN*, 2, 729–734.  
> 180. Morin, F., & Bengio, Y. (2005). Hierarchical probabilistic neural network language model. *AISTATS*, 246–252.  
> 181. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks (CTC). *ICML*, 369–376.  
> 182. Hinton, G. E., Osindero, S., & Teh, Y.-W. (2006). A fast learning algorithm for deep belief nets. *Neural Computation*, 18(7), 1527–1554.142  
> 183. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.  
> 184. LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. J. (2006). A tutorial on energy-based learning. *Predicting Structured Data*, MIT Press, 1–59.  
> 185. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.164  
> 186. Bengio, Y., Lamblin, P., Popovici, D., & Larochelle, H. (2007). Greedy layer-wise training of deep networks. *NeurIPS*, 19, 153–160.163  
> 187. Bottou, L., & Bousquet, O. (2007). The tradeoffs of large scale learning. *NeurIPS*, 20, 161–168.  
> 188. Mnih, A., & Hinton, G. (2007). Three new graphical models for statistical language modelling. *ICML*, 641–648.  
> 189. Salakhutdinov, R., Mnih, A., & Hinton, G. (2007). Restricted Boltzmann machines for collaborative filtering. *ICML*, 791–798.  
> 190. Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust features with denoising autoencoders. *ICML*, 1096–1103.161  
> 191. Collobert, R., & Weston, J. (2008). A unified architecture for natural language processing: Deep neural networks with multitask learning. *ICML*, 160–167.  
> 192. van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.  
> 193. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*, 248–255.  
> 194. Raina, R., Madhavan, A., & Ng, A. Y. (2009). Large-scale deep unsupervised learning using graphics processors. *ICML*, 873–880.  
> 195. Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *ICML*, 41–48.  
> 196. Salakhutdinov, R., & Hinton, G. E. (2009). Deep Boltzmann machines. *AISTATS*, 448–455.  
> 197. Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., & Monfardini, G. (2009). The graph neural network model. *IEEE Transactions on Neural Networks*, 20(1), 61–80.  
> 198. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks (Xavier Init). *AISTATS*, 249–256.  
> 199. Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines (ReLU). *ICML*, 807–814.  
> 200. Mikolov, T., Karafiát, M., Burget, L., Černocký, J., & Khudanpur, S. (2010). Recurrent neural network based language model. *Interspeech*, 1045–1048.  
> 201. Gutmann, M., & Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models (NCE). *AISTATS*, 297–304.  
> 202. Martens, J. (2010). Deep learning via Hessian-free optimization. *ICML*, 735–742.  
> 203. Bergstra, J., Breuleux, O., Bastien, F., Lamblin, P., Pascanu, R., Desjardins, G., Turian, J., Warde-Farley, D., & Bengio, Y. (2010). Theano: A CPU and GPU math compiler in Python. *SciPy*, 3–10.  
> 204. Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic optimization (AdaGrad). *Journal of Machine Learning Research*, 12, 2121–2159.168  
> 205. Vincent, P. (2011). A connection between score matching and denoising autoencoders (DSM). *Neural Computation*, 23(7), 1661–1674.161  
> 206. Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep sparse rectifier neural networks. *AISTATS*, 315–323.  
> 207. Welling, M., & Teh, Y. W. (2011). Bayesian learning via stochastic gradient Langevin dynamics (SGLD). *ICML*, 681–688.  
> 208. Seide, F., Li, G., & Yu, D. (2011). Conversational speech transcription using context-dependent deep neural networks. *Interspeech*, 437–440.  
> 209. Collobert, R., Weston, J., Bottou, L., Karlen, M., Kavukcuoglu, K., & Kuksa, P. (2011). Natural language processing (almost) from scratch. *JMLR*, 12, 2493–2537.  
> 210. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks (AlexNet). *NeurIPS*, 25, 1097–1105.96  
> 211. Graves, A. (2012). Sequence transduction with recurrent neural networks (RNN-T). *arXiv preprint arXiv:1211.3711*.  
> 212. Hinton, G. E., Srivastava, N., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. R. (2012). Improving neural networks by preventing co-adaptation of feature detectors (Dropout). *arXiv:1207.0580* (*JMLR* 2014).  
> 213. Zeiler, M. D. (2012). ADADELTA: An adaptive learning rate method. *arXiv preprint arXiv:1212.5701*.  
> 214. Dean, J., Corrado, G., Monga, R., Chen, K., Devin, M., Mao, M., ... & Ng, A. Y. (2012). Large scale distributed deep networks (DistBelief). *NeurIPS*, 25, 1223–1231.  
> 215. Cireşan, D., Meier, U., & Schmidhuber, J. (2012). Multi-column deep neural networks for image classification. *CVPR*, 3642–3649.155  
> 216. Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.  
> 217. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational Bayes (VAE). *arXiv preprint arXiv:1312.6114* (ICLR 2014).  
> 218. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014/2013). Stochastic backpropagation and approximate inference in deep generative models. *ICML*, 1278–1286.  
> 219. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). Distributed representations of words and phrases and their compositionality (Word2Vec). *NeurIPS*, 26, 3111–3119.  
> 220. Lin, M., Chen, Q., & Yan, S. (2013). Network in network. *arXiv preprint arXiv:1312.4400*.  
> 221. Goodfellow, I. J., Warde-Farley, D., Mirza, M., Courville, A., & Bengio, Y. (2013). Maxout networks. *ICML*, 1319–1327.  
> 222. Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013/2015). Playing Atari with deep reinforcement learning (DQN). *arXiv:1312.5602* (*Nature* 2015).  
> 223. Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. *arXiv:1312.6120* (ICLR 2014).  
> 224. Johnson, R., & Zhang, T. (2013). Accelerating stochastic gradient descent using predictive variance reduction (SVRG). *NeurIPS*, 26, 315–323.  
> 225. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*, 27, 3104–3112.  
> 226. Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural machine translation by jointly learning to align and translate. *arXiv preprint arXiv:1409.0473* (ICLR 2015).  
> 227. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation (GRU). *EMNLP*, 1724–1734.  
> 228. Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. *arXiv preprint arXiv:1410.5401*.  
> 229. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets (GAN). *NeurIPS*, 27, 2672–2680.  
> 230. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980* (ICLR 2015).  
> 231. Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition (VGG). *arXiv preprint arXiv:1409.1556*.176  
> 232. Szegedy, C., Liu, W., Jia, Y., Sermanet, P., Reed, S., Anguelov, D., ... & Rabinovich, A. (2015/2014). Going deeper with convolutions (GoogLeNet). *CVPR*, 1–9 (arXiv:1409.4842).  
> 233. Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *EMNLP*, 1532–1543.  
> 234. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572* (ICLR 2015).  
> 235. Jia, Y., Shelhamer, E., Donahue, J., Karayev, S., Long, J., Girshick, R., Guadarrama, S., & Darrell, T. (2014). Caffe: Convolutional architecture for fast feature embedding. *ACM Multimedia*, 675–678.  
> 236. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. *arXiv preprint arXiv:1505.00387*.  
> 237. He, K., Zhang, X., Ren, S., & Sun, J. (2016/2015). Deep residual learning for image recognition (ResNet). *CVPR*, 770–778 (arXiv:1512.03385).61  
> 238. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification (Kaiming Init). *ICCV*, 1026–1034.  
> 239. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*, 448–456.178  
> 240. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, Springer, 234–241.179  
> 241. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML*, 2256–2265.  
> 242. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*.  
> 243. Martens, J., & Grosse, R. (2015). Optimizing neural networks with Kronecker-factored approximate curvature (K-FAC). *ICML*, 2408–2417.  
> 244. Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP*, 1412–1421.  
> 245. Chan, W., Jaitly, N., Le, Q., & Vinyals, O. (2016/2015). Listen, attend and spell (LAS). *ICASSP*, 4960–4964 (arXiv:1508.01211).  
> 246. Amodei, D., Ananthanarayanan, S., Anubhai, R., Bai, J., Battenberg, E., Case, C., ... & Zhu, Z. (2016/2015). Deep Speech 2: End-to-end speech recognition in English and Mandarin. *ICML*, 173–182 (arXiv:1512.02595).  
> 247. Sennrich, R., Haddow, B., & Birch, A. (2016/2015). Neural machine translation of rare words with subword units (BPE). *ACL*, 1715–1725 (arXiv:1508.07909).  
> 248. Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... & Zheng, X. (2016/2015). TensorFlow: A system for large-scale machine learning. *OSDI*, 265–283 (github.com/tensorflow/tensorflow).  
> 249. Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. *arXiv preprint arXiv:1607.06450*.  
> 250. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks (Pre-LN ResNet). *ECCV*, 630–645.61  
> 251. Graves, A. (2016). Adaptive computation time for recurrent neural networks (ACT). *arXiv preprint arXiv:1603.08983*.41  
> 252. Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv preprint arXiv:1606.08415*.  
> 253. van den Oord, A., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016). WaveNet: A generative model for raw audio. *arXiv:1609.03499*.  
> 254. Dinh, L., Sohl-Dickstein, J., & Bengio, S. (2016). Density estimation using Real NVP. *arXiv preprint arXiv:1605.08803* (ICLR 2017).  
> 255. Jang, E., Gu, S., & Poole, B. (2016). Categorical reparameterization with Gumbel-Softmax. *arXiv preprint arXiv:1611.01144* (ICLR 2017).54  
> 256. Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks (GCN). *arXiv preprint arXiv:1609.02907* (ICLR 2017).  
> 257. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017/2016). Densely connected convolutional networks (DenseNet). *CVPR*, 4700–4708 (arXiv:1608.06993).180  
> 258. Loshchilov, I., & Hutter, F. (2016). SGDR: Stochastic gradient descent with warm restarts (Cosine Annealing). *arXiv:1608.03983* (ICLR 2017).  
> 259. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.8  
> 260. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS*, 30, 5998–6008.182  
> 261. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR* (arXiv:1701.06538).184  
> 262. van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017). Neural discrete representation learning (VQ-VAE). *NeurIPS*, 30, 6306–6315.  
> 263. Wang, Y., Skerry-Ryan, R., Stanton, D., Wu, Y., Weiss, R. J., Jaitly, N., ... & Saurous, R. A. (2017). Tacotron: Towards end-to-end speech synthesis. *Interspeech*, 4006–4010.  
> 264. Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z., ... & Wu, Y. (2018/2017). Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions (Tacotron 2). *ICASSP*, 4779–4783 (arXiv:1712.05884).  
> 265. Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization (AdamW). *arXiv preprint arXiv:1711.05101* (ICLR 2019).  
> 266. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms (PPO). *arXiv preprint arXiv:1707.06347*.158  
> 267. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein generative adversarial networks (WGAN). *ICML*, 214–223.  
> 268. Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. *arXiv:1704.04861*.  
> 269. Hu, J., Shen, L., & Sun, G. (2018/2017). Squeeze-and-excitation networks (SENet). *CVPR*, 7132–7141 (arXiv:1709.01507).  
> 270. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions (Swish). *arXiv preprint arXiv:1710.05941*.  
> 271. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2017). Graph attention networks (GAT). *arXiv:1710.10903* (ICLR 2018).  
> 272. Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep contextualized word representations (ELMo). *NAACL-HLT*, 2227–2237.  
> 273. Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving language understanding by generative pre-training (GPT-1). *OpenAI Technical Report*.  
> 274. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019/2018). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186 (arXiv:1810.04805).186  
> 275. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). Universal transformers. *arXiv preprint arXiv:1807.03819* (ICLR 2019).41  
> 276. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. *NeurIPS*, 31, 6571–6583.  
> 277. van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding (CPC / InfoNCE). *arXiv preprint arXiv:1807.03748*.191  
> 278. Kingma, D. P., & Dhariwal, P. (2018). Glow: Generative flow with invertible 1x1 convolutions. *NeurIPS*, 31, 10215–10224.  
> 279. Prenger, R., Valle, R., & Catanzaro, B. (2019/2018). WaveGlow: A flow-based generative network for speech synthesis. *ICASSP*, 3617–3621 (arXiv:1811.00002).  
> 280. Wu, Y., & He, K. (2018). Group normalization. *ECCV*, 3–19.  
> 281. Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. *ICML*, 4596–4604.192  
> 282. Gupta, V., Koren, T., & Singer, Y. (2018). Shampoo: Preconditioned stochastic tensor optimization. *ICML*, 1842–1850.160  
> 283. Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *NeurIPS*, 31, 8571–8580.  
> 284. Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *EMNLP Demo*, 66–71 (github.com/google/sentencepiece).193  
> 285. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners (GPT-2). *OpenAI Blog*, 1(8), 9\.194  
> 286. Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization (RMSNorm). *NeurIPS*, 32, 12360–12371.73  
> 287. Shazeer, N. (2019). Fast transformer decoding: One write-head is all you need (MQA). *arXiv preprint arXiv:1911.02150*.156  
> 288. Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models (DEQ). *NeurIPS*, 32, 690–701.  
> 289. Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2019). ALBERT: A lite BERT for self-supervised learning of language representations. *arXiv:1909.11942* (ICLR 2020).189  
> 290. Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020/2019). Exploring the limits of transfer learning with a unified text-to-text transformer (T5). *JMLR*, 21(140), 1–67 (arXiv:1910.10683).72  
> 291. Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). Transformer-XL: Attentive language models beyond a fixed-length context. *ACL*, 2978–2988.190  
> 292. Ren, Y., Ruan, Y., Tan, X., Qin, T., Zhao, S., Zhao, Z., & Liu, T.-Y. (2019). FastSpeech: Fast, robust and controllable text to speech. *NeurIPS*, 32, 3171–3180.  
> 293. Song, Y., & Ermon, S. (2019). Generative modeling by estimating gradients of the data distribution (NCSN). *NeurIPS*, 32, 11895–11907.  
> 294. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.178  
> 295. Schneider, S., Baevski, A., Collobert, R., & Auli, M. (2019). wav2vec: Unsupervised pre-training for speech recognition. *Interspeech*, 3465–3469.  
> 296. Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019). Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv:1909.08053* (github.com/NVIDIA/Megatron-LM).198  
> 297. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020/2019). ZeRO: Memory optimizations toward training trillion parameter models. *SC20* (arXiv:1910.02054, github.com/microsoft/DeepSpeed).73  
> 298. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 32, 8024–8035 (github.com/pytorch/pytorch).  
> 299. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.4  
> 300. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., ... & Amodei, D. (2020). Language models are few-shot learners (GPT-3). *NeurIPS*, 33, 1877–1901.  
> 301. Shazeer, N. (2020). GLU variants improve transformer (SwiGLU / GeGLU). *arXiv preprint arXiv:2002.05202*.199  
> 302. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*, 5156–5165.25  
> 303. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models (DDPM). *NeurIPS*, 33, 6840–6851.37  
> 304. Song, J., Meng, C., & Ermon, S. (2020). Denoising diffusion implicit models (DDIM). *arXiv preprint arXiv:2010.02502* (ICLR 2021).5  
> 305. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations (Score SDE). *arXiv:2011.13456* (ICLR 2021).37  
> 306. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2020). An image is worth 16x16 words: Transformers for image recognition at scale (ViT). *arXiv:2010.11929* (ICLR 2021).73  
> 307. Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., ... & Pang, R. (2020). Conformer: Convolution-augmented transformer for speech recognition. *Interspeech*, 5036–5040 (arXiv:2005.08100).203  
> 308. Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*, 33, 12449–12460.191  
> 309. Kong, J., Kim, J., & Bae, J. (2020). HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis. *NeurIPS*, 33, 17022–17033.206  
> 310. Gu, A., Dao, T., Ermon, S., Rudra, A., & Ré, C. (2020). HiPPO: Recurrent memory with optimal polynomial projections. *NeurIPS*, 33, 1474–1487 (arXiv:2008.07669).207  
> 311. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations (SimCLR). *ICML*, 1597–1607.202  
> 312. He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). Momentum contrast for unsupervised visual representation learning (MoCo). *CVPR*, 9729–9738.  
> 313. Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P., Buchatskaya, E., ... & Valko, M. (2020). Bootstrap your own latent — A new approach to self-supervised learning (BYOL). *NeurIPS*, 33, 21271–21284.  
> 314. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks (RAG). *NeurIPS*, 33, 9459–9474.  
> 315. Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., ... & Chen, Z. (2020). GShard: Scaling giant models with conditional computation and automatic sharding. *arXiv:2006.16668* (ICLR 2021).27  
> 316. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding (RoPE). *arXiv:2104.09864* (*Neurocomputing*, 568, 2024).190  
> 317. Press, O., Smith, N. A., & Lewis, M. (2021). Train short, test long: Attention with linear biases enables input length extrapolation (ALiBi). *arXiv:2108.12409* (ICLR 2022).  
> 318. Fedus, W., Zoph, B., & Shazeer, N. (2021/2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39 (arXiv:2101.03961).  
> 319. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685* (ICLR 2022, github.com/microsoft/LoRA).210  
> 320. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*, 8748–8763 (github.com/openai/CLIP).212  
> 321. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022/2021). Masked autoencoders are scalable vision learners (MAE). *CVPR*, 16000–16009 (arXiv:2111.06377).  
> 322. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers (DINO). *ICCV*, 9650–9660.214  
> 323. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV*, 10012–10022.  
> 324. Gu, A., Goel, K., & Ré, C. (2021). Efficiently modeling long sequences with structured state spaces (S4). *arXiv:2111.00396* (ICLR 2022, github.com/state-spaces/s4).62  
> 325. Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*, 9355–9366 (arXiv:2102.11174).157  
> 326. Kim, J., Kong, J., & Son, J. (2021). Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS). *ICML*, 5530–5540 (arXiv:2106.06103).217  
> 327. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2021). SoundStream: An end-to-end neural audio codec. *IEEE/ACM TASLP*, 30, 495–507 (arXiv:2107.03312).47  
> 328. Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., & Mohamed, A. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM TASLP*, 29, 3451–3460.191  
> 329. Dhariwal, P., & Nichol, A. (2021). Diffusion models beat GANs on image synthesis (ADM). *NeurIPS*, 34, 8780–8794.219  
> 330. Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & van den Berg, R. (2021). Structured denoising diffusion models in discrete state-spaces (D3PM). *NeurIPS*, 34, 17981–17993.35  
> 331. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022/2021). High-resolution image synthesis with latent diffusion models (LDM / Stable Diffusion). *CVPR*, 10684–10695 (arXiv:2112.10752, github.com/CompVis/latent-diffusion).179  
> 332. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS*, 35, 16344–16359 (github.com/Dao-AILab/flash-attention).199  
> 333. Milakov, M., & Gimelshein, N. (2018/2022). Online normalizer calculation for softmax. *arXiv preprint arXiv:1805.02867*.  
> 334. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). Training compute-optimal large language models (Chinchilla). *NeurIPS*, 35, 30016–30030 (arXiv:2203.15556).  
> 335. Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., ... & Chen, J. (2022). Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer (![](images/image298.png)P). *NeurIPS*, 35, 17084–17097.  
> 336. Ho, J., & Salimans, T. (2022). Classifier-free diffusion guidance (CFG). *NeurIPS 2021 Workshop on Deep Generative Models* (arXiv:2207.12598).  
> 337. Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models (EDM). *NeurIPS*, 35, 26565–26577 (arXiv:2206.00364).37  
> 338. Liu, X., Gong, C., & Liu, Q. (2022). Flow straight and fast: Learning to generate and transfer data with rectified flow. *arXiv:2209.03003* (ICLR 2023).5  
> 339. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2022). Flow matching for generative modeling. *arXiv:2210.02747* (ICLR 2023).37  
> 340. Albergo, M. S., & Vanden-Eijnden, E. (2022). Building normalizing flows with stochastic interpolants. *arXiv:2209.15571* (ICLR 2023).78  
> 341. Peebles, W., & Xie, S. (2023/2022). Scalable diffusion models with transformers (DiT). *ICCV*, 4195–4205 (arXiv:2212.09748).219  
> 342. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023/2022). Robust speech recognition via large-scale weak supervision (Whisper). *ICML*, 28492–28518 (arXiv:2212.04356, github.com/openai/whisper).229  
> 343. Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2022). High fidelity neural audio compression (EnCodec). *arXiv:2210.13438* (*TMLR* 2023, github.com/facebookresearch/encodec).231  
> 344. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). Training language models to follow instructions with human feedback (InstructGPT). *NeurIPS*, 35, 27730–27744.  
> 345. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS*, 35, 24824–24837.  
> 346. Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit optimizers via block-wise quantization (bitsandbytes). *ICLR* (openreview.net/forum?id=shpkpVXzo3h).169  
> 347. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP*, 4895–4901 (arXiv:2305.13245).39  
> 348. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., ... & Scialom, T. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*.194  
> 349. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention (vLLM). *SOSP*, 611–626 (github.com/vllm-project/vllm).232  
> 350. Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning. *arXiv:2307.08691* (ICLR 2024).198  
> 351. Liu, H., Zaharia, M., & Abbeel, P. (2023). Ring Attention with blockwise transformers for near-infinite context. *arXiv:2310.01889* (ICLR 2024).132  
> 352. Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., ... & Sayed, W. E. (2024/2023). Mixtral of experts. *arXiv:2401.04088* (open weights Dec 2023).234  
> 353. Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model (DPO). *NeurIPS*, 36, 53728–53741 (arXiv:2305.18290).158  
> 354. Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., ... & Zhu, R.-J. (2023). RWKV: Reinventing RNNs for the transformer era. *Findings of EMNLP*, 14048–14077 (arXiv:2305.13048, github.com/BlinkDL/RWKV-LM).175  
> 355. Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, J., & Wei, F. (2023). Retentive network: A successor to transformer for large language models (RetNet). *arXiv:2307.08621*.49  
> 356. Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752* (COLM 2024, github.com/state-spaces/mamba).25  
> 357. Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-supervised learning from images with a joint-embedding predictive architecture (I-JEPA). *CVPR*, 15619–15629 (arXiv:2301.08243).  
> 358. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). *ICCV*, 11975–11986 (arXiv:2303.15343).212  
> 359. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2023). DINOv2: Learning robust visual features without supervision. *arXiv:2304.07193* (*TMLR* 2024, github.com/facebookresearch/dinov2).176  
> 360. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D., ... & Rombach, R. (2023). Stable Video Diffusion: Scaling latent video diffusion models to large datasets. *arXiv:2311.15127*.  
> 361. Lou, A., Meng, C., & Ermon, S. (2023). Discrete diffusion modeling by estimating the ratios of the data distribution (SEDD). *arXiv:2310.16834* (ICML 2024 Best Paper).56  
> 362. Wang, C., Chen, S., Wu, Y., Zhang, Z., Zhou, L., Liu, S., ... & Wei, F. (2023). Neural codec language models are zero-shot text to speech synthesizers (VALL-E). *arXiv:2301.02111*.218  
> 363. Kumar, R., Seetharaman, P., Luebs, A., Kumar, I., & Kumar, K. (2023). High-fidelity audio compression with improved RVQGAN (DAC). *NeurIPS*, 36 (arXiv:2306.06546).55  
> 364. Zhang, D., Li, S., Zhang, X., Zhan, J., Wang, P., Zhou, Y., & Qiu, X. (2023). SpeechGPT: Empowering large language models with intrinsic cross-modal conversational abilities. *Findings of EMNLP*, 15757–15773 (arXiv:2305.11000).240  
> 365. Rekesh, D., Koluguri, N. R., Kriman, S., Majumdar, S., Noroozi, V., Huang, H., ... & Ginsburg, B. (2023). Fast Conformer with linearly scalable attention for efficient speech recognition. *IEEE ASRU*, 1–8 (arXiv:2305.05084).81  
> 366. Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S., & Ginsburg, B. (2023). Efficient sequence transduction by jointly predicting tokens and durations (TDT). *ICML*, 38464–38484 (arXiv:2304.06795, github.com/NVIDIA/NeMo).79  
> 367. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*, 36, 10088–10115.  
> 368. Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). YaRN: Efficient context window extension of large language models. *arXiv:2309.00071* (ICLR 2024).30  
> 369. Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press (udlbook.github.io/udlbook).8  
> 370. Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., ... & Liang, W. (2024). DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. *ACL* (arXiv:2401.06066).29  
> 371. DeepSeek-AI. (2024). DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model (MLA). *arXiv:2405.04434*.51  
> 372. DeepSeek-AI, Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., ... & Liang, W. (2024). DeepSeek-V3 Technical Report. *arXiv:2412.19437* (github.com/deepseek-ai/DeepSeek-V3).29  
> 373. Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). Auxiliary-loss-free load balancing strategy for mixture-of-experts. *arXiv:2408.15664*.27  
> 374. Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., & Synnaeve, G. (2024). Better & faster large language models via multi-token prediction (MTP). *ICML* (arXiv:2404.19737).13  
> 375. Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., ... & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). *arXiv:2402.03300*.53  
> 376. Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). The era of 1-bit LLMs: All large language models are in 1.58 bits (BitNet b1.58). *arXiv:2402.17764*.51  
> 377. Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., ... & Meta Llama Team. (2024). The Llama 3 herd of models. *arXiv:2407.21783*.246  
> 378. Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., ... & Qwen Team. (2024). Qwen2.5 technical report. *arXiv:2412.15115*.247  
> 379. Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality (Mamba-2). *ICML* (arXiv:2405.21060).184  
> 380. Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). xLSTM: Extended long short-term memory. *NeurIPS* (arXiv:2405.04517, github.com/NX-AI/xlstm).183  
> 381. Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length (DeltaNet). *NeurIPS* (arXiv:2406.06484, github.com/fla-org/flash-linear-attention).9  
> 382. Yang, S., Kautz, J., & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with delta rule. *arXiv:2412.06464* (ICLR 2025).157  
> 383. Peng, B., Goldstein, D., Anthony, Q., Albalak, A., Alcaide, E., Biderman, S., ... & Zhu, R.-J. (2024). Eagle and Finch: RWKV with matrix-valued states and dynamic recurrence (RWKV-5/6). *COLM* (arXiv:2404.05892).236  
> 384. Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y. (2024). Jamba: A hybrid Transformer-Mamba language model. *arXiv:2403.19887*.184  
> 385. Zhu, D., Huang, H., Huang, Z., Zeng, Y., Mao, Y., Wu, B., Min, Q., & Zhou, X. (2024). Hyper-Connections. *arXiv:2409.19606* (ICLR 2025).61  
> 386. Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., & Guestrin, C. (2024). Learning to (learn at test time): RNNs with expressive hidden states (TTT). *arXiv:2407.04620* (ICML 2025).44  
> 387. Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *NeurIPS* (arXiv:2407.08608).198  
> 388. Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., & Kakade, S. (2024). SOAP: Improving and stabilizing Shampoo using Adam. *arXiv:2409.11321* (ICLR 2025, github.com/nikhilvyas/SOAP).192  
> 389. Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., & Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks (github.com/KellerJordan/Muon).65  
> 390. Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., ... & Rombach, R. (2024). Scaling rectified flow transformers for high-resolution image synthesis (Stable Diffusion 3 / MMDiT). *ICML* (arXiv:2403.03206).174  
> 391. Black Forest Labs. (2024). FLUX.1: 12B Rectified Flow Transformer (github.com/black-forest-labs/flux).254  
> 392. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., ... & Tang, J. (2024). CogVideoX: Text-to-video diffusion models with an expert transformer. *arXiv:2408.06072* (ICLR 2025).255  
> 393. Genmo Team. (2024). Mochi 1: Asymmetric Diffusion Transformer for Video Generation (github.com/genmoai/mochi).254  
> 394. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., ... & Zhong, Z. (2024). HunyuanVideo: A systematic framework for large video generative models. *arXiv:2412.03603* (github.com/Tencent-Hunyuan/HunyuanVideo).256  
> 395. HaCohen, Y., Chiprut, N., Brazowski, B., Shalem, D., Moshe, D., Richardson, E., ... & Lightricks Team. (2024). LTX-Video: Realtime video latent diffusion. *arXiv:2501.00103* (github.com/Lightricks/LTX-Video).258  
> 396. Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2024). Representation alignment for generation: Training diffusion transformers is easier than you think (REPA). *arXiv:2410.06940* (ICLR 2025).36  
> 397. Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). Simple and effective masked diffusion language models (MDLM). *NeurIPS* (arXiv:2406.07524).56  
> 398. Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). Revisiting feature prediction for learning visual representations from video (V-JEPA). *TMLR* (arXiv:2404.08471).60  
> 399. Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., ... & Poli, I. (2024). Smarter, better, faster, longer: A modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference (ModernBERT). *arXiv:2412.13663* (github.com/AnswerDotAI/ModernBERT).186  
> 400. Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024). Moshi: A speech-text foundation model for real-time dialogue (and Mimi codec). *arXiv:2410.00037* (github.com/kyutai-labs/moshi).26  
> 401. An, K., Chen, Q., Deng, C., Du, Z., Gao, C., Gao, Z., ... & FunAudioLLM Team. (2024). FunAudioLLM: Voice understanding and generation foundation models for natural interaction between humans and LLMs (SenseVoice & CosyVoice). *arXiv:2407.04051* (github.com/FunAudioLLM).407  
> 402. Chen, Y., Niu, Z., Ma, Z., Deng, K., Wang, C., Zhao, J., Yu, K., & Chen, X. (2024). F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching. *arXiv:2410.06885*.264  
> 403. Liao, S., Wang, Y., Li, T., Cheng, Y., Zhang, R., Zhou, R., & Xing, Y. (2024). Fish-Speech: Leveraging large language models for advanced multilingual text-to-speech synthesis. *arXiv:2411.01156* (github.com/fishaudio/fish-speech).265  
> 404. Bishop, C. M., & Bishop, H. (2024). *Deep Learning: Foundations and Concepts*. Springer Nature (bishopbook.com).8  
> 405. Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning Publications.196  
> 406. DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., ... & Liang, W. (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv:2501.12948* (*Nature*, Sept 2025).50  
> 407. Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y. X., Wang, L., Xiao, Z., Wang, Y., Ruan, C., Zhang, M., Liang, W., & Zeng, W. (2025). Native Sparse Attention: Hardware-aligned and natively trainable sparse attention (NSA). *ACL* (Best Paper), 23078–23097 (arXiv:2502.11089).50  
> 408. DeepSeek-AI. (2025). DeepSeek-V3.2: Pushing the frontier of open large language models (DeepSeek Sparse Attention, DSA). *arXiv:2512.02556* (github.com/deepseek-ai/DeepSeek-V3.2-Exp).10  
> 409. Xie, Z., Hu, S., Wang, Y., Yuan, J., Wang, L., & Liang, W. (2025/2026). Manifold-Constrained Hyper-Connections (mHC). *arXiv:2512.24880* (github.com/tokenbender/mHC-manifold-constrained-hyper-connections).61  
> 410. Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., ... & Moonshot AI. (2025). Muon is scalable for LLM training (Moonlight). *arXiv:2502.16982*.65  
> 411. Kimi Team, Bai, Y., Du, Y., ... & Moonshot AI. (2025). Kimi K2: Open agentic intelligence (MuonClip). *arXiv:2507.20534* (github.com/MoonshotAI/Kimi-K2).66  
> 412. Kimi Team, Moonshot AI. (2025). Kimi Linear: An expressive, efficient attention architecture (Kimi Delta Attention, KDA). *arXiv:2510.26692*.24  
> 413. Yang, A., ... & Qwen Team. (2025). Qwen3 technical report. *arXiv:2505.09388* (github.com/QwenLM/Qwen3).247  
> 414. Meta AI. (2025). The Llama 4 herd: Scout & Maverick natively multimodal MoE models (ai.meta.com/blog/llama-4-multimodal-intelligence, huggingface.co/meta-llama).280  
> 415. GLM-4.5 Team, Zhipu AI. (2025). GLM-4.5: Agentic, reasoning, and coding open-weight MoE models. *arXiv:2508.06471* (github.com/zai-org).282  
> 416. NVIDIA, Blakeman, A., et al. (2025). Nemotron 3 Nano: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. *arXiv:2512.20848*.184  
> 417. Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). Scaling up test-time compute with latent reasoning: A recurrent depth approach (Huginn-0125). *arXiv:2502.05171* (github.com/seal-rg/recurrent-pretraining).3  
> 418. Zhu, R.-J., Wang, Z., Hua, K., ... & ByteDance. (2025). Scaling latent reasoning via looped language models (Ouro-1.4B / 2.6B). *arXiv:2510.25741* (github.com/rkstgr/LoopLM).42  
> 419. Wu, B., Chen, M., Luo, X., ... & ByteDance Seed. (2025). Parallel Loop Transformer for efficient test-time computation scaling (PLT). *arXiv:2510.24824*.287  
> 420. Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to memorize at test time. *arXiv:2501.00663*.288  
> 421. Zhang, T., Bi, S., Hong, Y., Zhang, K., Luan, F., Yang, S., Sunkavalli, K., Freeman, W. T., & Tan, H. (2025/2026). Test-time training done right (LaCT). *arXiv:2505.23884* (ICLR 2026, github.com/a1600012888/LaCT).45  
> 422. Beck, M., Pöppel, K., Lippe, P., Kurle, R., Blies, P. M., Klambauer, G., Böck, S., & Hochreiter, S. (2025). xLSTM 7B: A recurrent LLM for fast and efficient inference. *arXiv:2503.13427* (github.com/NX-AI/xlstm-jax).183  
> 423. Peng, B., ... & RWKV Community. (2025). RWKV-7 "Goose" with expressive dynamic state evolution. *arXiv:2503.14456*.249  
> 424. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., & Li, C. (2025). Large language diffusion models (LLaDA). *arXiv:2502.09992* (github.com/ML-GSAI/LLaDA).35  
> 425. Khanna, S., Kharbanda, S., Li, S., Varma, H., Wang, E., Birnbaum, S., Luo, Z., Miraoui, Y., Palrecha, A., Ermon, S., Grover, A., & Kuleshov, V. (2025). Mercury: Ultra-fast language models based on diffusion. *arXiv:2506.17298*.58  
> 426. Ye, J., Xie, Z., Zheng, L., Gao, J., Wu, Z., Jiang, X., Li, Z., & Kong, L. (2025). Dream 7B: Diffusion large language models. *arXiv:2508.15487*.294  
> 427. Team Wan, Wang, A., Ai, B., Wen, B., ... & Alibaba Cloud. (2025). Wan: Open and advanced large-scale video generative models (Wan 2.1). *arXiv:2503.20314*.421  
> 428. Wan Team, Alibaba Cloud. (2025). Wan 2.2: Mixture-of-Experts video diffusion models & TI2V-5B (wan.video/blog/wan2.2, huggingface.co/Wan-AI).172  
> 429. Wu, B., ... & Tencent Hunyuan Foundation Model Team. (2025). HunyuanVideo 1.5 technical report. *arXiv:2511.18870* (github.com/Tencent-Hunyuan/HunyuanVideo-1.5).298  
> 430. Black Forest Labs. (2025). FLUX.1 Kontext & FLUX.2: Frontier visual intelligence (bfl.ai/blog/flux-2).174  
> 431. Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., ... & Zhai, X. (2025). SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv:2502.14786* (github.com/google-research/big\_vision).212  
> 432. Assran, M., ... & Ballas, N., Rabbat, M. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. *arXiv:2506.09985*.59  
> 433. Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., ... & Meta AI. (2025). DINOv3. *arXiv:2508.10104*.371  
> 434. Xu, J., Guo, Z., He, J., Hu, H., ... & Lin, J. (2025). Qwen2.5-Omni technical report. *arXiv:2503.20215* (github.com/QwenLM/Qwen2.5-Omni).305  
> 435. Xu, J., Guo, Z., Hu, H., Chu, Y., ... & Lin, J. (2025). Qwen3-Omni technical report. *arXiv:2509.17765* (github.com/QwenLM/Qwen3-Omni).303  
> 436. Huang, A., ... & StepFun. (2025). Step-Audio: Unified understanding and generation in intelligent speech interaction. *arXiv:2502.11946*.306  
> 437. Fang, Q., Zhou, Y., Guo, S., Zhang, S., & Feng, Y. (2025). LLaMA-Omni2: LLM-based real-time spoken chatbot with autoregressive streaming speech synthesis. *ACL* (arXiv:2505.02625, github.com/ictnlp/LLaMA-Omni2).308  
> 438. Du, Z., Gao, C., ... & Ye, J. (2025). CosyVoice 3: Towards in-the-wild speech generation via scaling-up and post-training. *arXiv:2505.17589*.310  
> 439. Microsoft VibeVoice Team. (2025). VibeVoice: Continuous speech tokenizers and long-form dialogue synthesis. *arXiv:2508.19205* (github.com/microsoft/VibeVoice).173  
> 440. Kyutai Labs. (2025/2026). Continuous audio language models & Pocket TTS. *arXiv:2509.06926* (github.com/kyutai-labs/pocket-tts).315  
> 441. Mistral AI. (2025/2026). Voxtral (arXiv:2507.13264) & Voxtral Realtime (arXiv:2602.11298).316  
> 442. NVIDIA NeMo Speech Team. (2025/2026). Canary-1B-v2 & Parakeet-TDT-0.6B-v3 (arXiv:2509.14128), PersonaPlex (arXiv:2602.06053, Roy et al., github.com/NVIDIA/personaplex), NemotronLabs VoiceChat (arXiv:2609.21967, Balam et al.) & Nemotron 3.5 Transcribe; Kuzmenko, A., et al. (2026). GigaAM Multilingual (*Interspeech 2026*, arXiv:2607.10371, github.com/salute-developers/GigaAM); Hu, H., et al. (2026). Qwen3-TTS (arXiv:2601.15621) & Qwen-Audio-3.0-TTS (arXiv:2607.23938); Liao, S., et al. (2026). Fish Audio S2 (arXiv:2603.08823) & Drama 3 (arXiv:2610.18010).54  
> 443. Kimi Team (2026). Kimi K2.5 (arXiv:2602.02276), Attention Residuals (arXiv:2603.15031) & Kimi K3: Open frontier intelligence (arXiv:2607.24653); GLM-5 Team (2026). GLM-5 (arXiv:2602.15763); Gemma Team (2026). Gemma 4 (arXiv:2607.02770); NVIDIA (2026). Nemotron 3 Super (arXiv:2604.12374), Ultra (arXiv:2606.15007) & Nemotron 3.5 (arXiv:2610.38095); Alibaba Qwen (2026). Qwen3.5-Omni (arXiv:2604.15804) & Qwen3.8-27B; DeepSeek-AI (2026). DeepSeek V4 Pro; Lahoti, A., Dao, T., Gu, A., et al. (2026). Mamba-3 (arXiv:2603.15569); Hatamizadeh, A., Choi, Y., & Kautz, J. (2026). Gated DeltaNet-2 (arXiv:2605.22791); Dao-AILab (2026). FlashAttention-4 (arXiv:2603.05451); Lee, S., et al. (2026). Looped Diffusion LMs (arXiv:2605.26106, NeurIPS 2026); HaCohen, Y., et al. (2026). LTX-2 (arXiv:2601.03233) & LTX-2.5; Wang, Z., et al. (2026). DDT (CVPR 2026, arXiv:2504.05741).4  
> 444. Kumar, A., Nair, N. G., & Patel, V. M. (2027). Scale-wise VAR is secretly discrete diffusion (*WACV 2027*); Norouzi, N., et al. (2027). LVMT: Video Mask Transformer (*WACV 2027*); Fu, Y., & Gabriel, N. (2027). Bounded retrieval control-logic LLM (*AAAI/IAAI 2027*, arXiv:2611.20398); OpenReview ICLR 2027 Corpus (Periodic Weak Spots in Chunked KV-Cache Compression, Variable-Width Transformers, Matryoshka Language Model Suites, SafeBridge: Aligning Safety Across Recurrent Depths, OpenReview:LJvGaCWmFh BF16 FlashAttention-3 backward conservation).15  
> 445. Raschka, S. (2026). *Build a Reasoning Model (From Scratch)* (Manning, ISBN 978-1-63343-467-7) & *LLM Architecture Gallery* (github.com/rasbt/llm-architecture-gallery); Schmidhuber, J. (2022/2025). Annotated history of modern AI and deep learning (arXiv:2212.11279); Канал «Скрытый слой» (2026). *Обучил 6 нейросетей из разных эпох на «Анне Карениной». От перцептрона до трансформера*.116
#### **참고 문헌**

> 1. LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/llm-architecture-gallery/](https://sebastianraschka.com/llm-architecture-gallery/)  
> 2. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/html/2512.24880v2](https://arxiv.org/html/2512.24880v2)  
> 3. 1 Scaling by Thinking in Continuous Space \- arXiv, [https\://arxiv.org/html/2502.05171v1](https://arxiv.org/html/2502.05171v1)  
> 4. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/pdf/2607.24653](https://arxiv.org/pdf/2607.24653)  
> 5. Rectified Flow \- UT Austin Computer Science, [https\://www\.cs.utexas.edu/\~lqiang/rectflow/html/intro.html](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html)  
> 6. Inside the LLM Architecture Gallery \| Sebastian Raschka, PhD, [https\://sebastianraschka.com/blog/2026/llm-architecture-gallery.html](https://sebastianraschka.com/blog/2026/llm-architecture-gallery.html)  
> 7. Annotated history of modern AI and deep neural networks, [https\://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf](https://shuyuej.com/resources/Annotated-History-of-Modern-AI-and-Deep-Learning.pdf)  
> 8. machinelearning/docs/02\_-\_resources.md at main \- GitHub, [https\://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02\_-\_resources.md](https://github.com/diegoandresalvarez/machinelearning/blob/main/docs/02_-_resources.md)  
> 9. GitHub \- fla-org/flash-linear-attention: Efficient implementations for, [https\://github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)  
> 10. Paper page \- DeepSeek-V3.2: Pushing the Frontier of Open Large, [https\://huggingface.co/papers/2512.02556](https://huggingface.co/papers/2512.02556)  
> 11. Qwen3.8 27B (eager) — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/qwen-3-8-27b-eager](https://inferencex.semianalysis.com/model/qwen-3-8-27b-eager)  
> 12. Qwen 3.8 27B Release: A Deep Dive \- Kie.ai, [https\://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model](https://kie.ai/blog/qwen-3-8-27b-27b-dense-multimodal-local-model)  
> 13. NVIDIA Nemotron 3: Efficient and Open Intelligence, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf)  
> 14. Kimi K3: Moonshot's 2.8T Flagship, Open Weights, 1M Context \- Morph, [https\://www\.morphllm.com/kimi-k3](https://www.morphllm.com/kimi-k3)  
> 15. Paper Digest: ICLR 2027 Top-Rated Submissions & Review Score, [https\://www\.paperdigest.org/2026/11/iclr-2027-papers-highlights/](https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/)  
> 16. Publications \- Daan de Geus, [https\://daandegeus.com/publications/](https://daandegeus.com/publications/)  
> 17. Nithin Gopalakrishnan Nair, [https\://nithin-gk.github.io/](https://nithin-gk.github.io/)  
> 18. Computer Science \- arXiv, [https\://arxiv.org/list/cs/new?skip=500](https://arxiv.org/list/cs/new?skip=500)  
> 19. Computer Science \- arXiv, [https\://www\.arxiv.org/list/cs/new?skip=875\&show=1000](https://www.arxiv.org/list/cs/new?skip=875&show=1000)  
> 20. Annotated History of Modern AI and Deep Learning, [https\://people.idsia.ch/\~juergen/deep-learning-history.html](https://people.idsia.ch/~juergen/deep-learning-history.html)  
> 21. Optimization Methods for Large-Scale Machine Learning, [https\://epubs.siam.org/doi/10.1137/16M1080173](https://epubs.siam.org/doi/10.1137/16M1080173)  
> 22. Who Invented Deep Learning?, [https\://people.idsia.ch/\~juergen/who-invented-deep-learning.html](https://people.idsia.ch/~juergen/who-invented-deep-learning.html)  
> 23. Taylor expansion of the accumulated rounding error, [https\://papers.baulab.info/papers/also/Linnainmaa-1976.pdf](https://papers.baulab.info/papers/also/Linnainmaa-1976.pdf)  
> 24. Inside Kimi K3 Technical Report \| Towards AI, [https\://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report](https://towardsai.com/p/machine-learning/inside-kimi-k3-technical-report)  
> 25. Kalman Delta Networks: Uncertainty-aware Associative Memory, [https\://arxiv.org/pdf/2609.07816](https://arxiv.org/pdf/2609.07816)  
> 26. GitHub \- kyutai-labs/moshi: Moshi is a speech-text foundation model, [https\://github.com/kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)  
> 27. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/html/2604.12374v1](https://arxiv.org/html/2604.12374v1)  
> 28. Kimi K3: Open Frontier Intelligence \- arXiv, [https\://arxiv.org/html/2607.24653v2](https://arxiv.org/html/2607.24653v2)  
> 29. DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)  
> 30. Qwen/Qwen3.8-27B \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)  
> 31. [https\://www\.eigent.ai/blog/deepseek-v4-pro](https://www.eigent.ai/blog/deepseek-v4-pro)  
> 32. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/pdf/2603.15569](https://arxiv.org/pdf/2603.15569)  
> 33. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/pdf/2510.24824](https://arxiv.org/pdf/2510.24824)  
> 34. Attention Residuals \- arXiv, [https\://arxiv.org/pdf/2603.15031](https://arxiv.org/pdf/2603.15031)  
> 35. LLaDA \- Large Language Diffusion Models, [https\://ml-gsai.github.io/LLaDA-demo/](https://ml-gsai.github.io/LLaDA-demo/)  
> 36. Representation Alignment for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2410.06940](https://www.alphaxiv.org/abs/2410.06940)  
> 37. Rectified Diffusion: Straightness Is Not Your Need in Rectified Flow, [https\://arxiv.org/html/2410.07303v1](https://arxiv.org/html/2410.07303v1)  
> 38. LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation, [https\://arxiv.org/html/2606.18023v1](https://arxiv.org/html/2606.18023v1)  
> 39. GQA: Training Generalized Multi-Query Transformer Models ... \- arXiv, [https\://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)  
> 40. MAMBA-3: IMPROVED SEQUENCE MODELING USING STATE, [https\://openreview.net/pdf?id=HwCvaJOiCj](https://openreview.net/pdf?id=HwCvaJOiCj)  
> 41. Depth-adaptive Inference of Looped Language Models via ... \- arXiv, [https\://arxiv.org/pdf/2608.09444](https://arxiv.org/pdf/2608.09444)  
> 42. rkstgr/LoopLM: Implementation of "Scaling Latent Reasoning via, [https\://github.com/rkstgr/LoopLM](https://github.com/rkstgr/LoopLM)  
> 43. Running Fewer Loops Removes Refusal Behaviour in Recurrent, [https\://www\.researchgate.net/publication/415749610\_Running\_Fewer\_Loops\_Removes\_Refusal\_Behaviour\_in\_Recurrent-Depth\_Language\_Models](https://www.researchgate.net/publication/415749610_Running_Fewer_Loops_Removes_Refusal_Behaviour_in_Recurrent-Depth_Language_Models)  
> 44. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://icml.cc/virtual/2025/poster/43617](https://icml.cc/virtual/2025/poster/43617)  
> 45. TEST-TIME TRAINING DONE RIGHT \- ICLR Proceedings, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/ffbfff81fb78e4bb558273b91e12e318-Paper-Conference.pdf)  
> 46. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/html/2505.17589v1](https://arxiv.org/html/2505.17589v1)  
> 47. SoundStream: An End-to-End Neural Audio Codec \- arXiv, [https\://arxiv.org/abs/2107.03312](https://arxiv.org/abs/2107.03312)  
> 48. Full-Duplex Speech-to-Speech AI Explained: Audio Tokens and, [https\://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech](https://safeguard.sh/resources/blog/full-duplex-speech-to-speech-ai-models-explained-audio-tokens-neural-codecs-why-they-sound-human-and-how-to-label-synthetic-speech)  
> 49. A Survey of Techniques to Extend the Context Length in Large, [https\://arxiv.org/html/2402.02244v2](https://arxiv.org/html/2402.02244v2)  
> 50. Chinese AI Labs: The Complete Guide to DeepSeek, Qwen, Kimi, [https\://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/](https://blog.prompt20.com/posts/chinese-ai-labs-complete-guide/)  
> 51. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)  
> 52. [unknown\_url](http://docs.google.com/unknown_url)  
> 53. Boosting Long-Context Efficiency with DeepSeek Sparse Attention, [https\://aarnphm.xyz/thoughts/papers/DeepSeek\_V3\_2.pdf](https://aarnphm.xyz/thoughts/papers/DeepSeek_V3_2.pdf)  
> 54. Qwen-Audio-3.0-TTS: Freely Controllable and Highly Robust ... \- arXiv, [https\://arxiv.org/pdf/2607.23938](https://arxiv.org/pdf/2607.23938)  
> 55. Fish Audio S2 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2603.08823](https://www.alphaxiv.org/abs/2603.08823)  
> 56. Looped Uniform Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2610.30066](https://arxiv.org/pdf/2610.30066)  
> 57. Diffusion Language Models: LLaDA, Masked Discrete Diffusion, [https\://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/](https://iotdigitaltwinplm.com/diffusion-language-models-llada-masked-discrete-diffusion-vs-autoregressive-parallel-decoding-2026/)  
> 58. arXiv:2506.17298v1 \[cs.CL\] 17 Jun 2025, [https\://arxiv.org/pdf/2506.17298](https://arxiv.org/pdf/2506.17298)  
> 59. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/html/2506.09985v1](https://arxiv.org/html/2506.09985v1)  
> 60. Revisiting Feature Prediction for Learning Visual Representations, [https\://arxiv.org/abs/2404.08471](https://arxiv.org/abs/2404.08471)  
> 61. mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/pdf/2512.24880](https://arxiv.org/pdf/2512.24880)  
> 62. EFFICIENTLY MODELING LONG SEQUENCES WITH, [https\://openreview.net/pdf?id=uYLFoz1vlAC](https://openreview.net/pdf?id=uYLFoz1vlAC)  
> 63. (PDF) Qwen3-TTS Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/400002843\_Qwen3-TTS\_Technical\_Report](https://www.researchgate.net/publication/400002843_Qwen3-TTS_Technical_Report)  
> 64. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/pdf/2404.19737](https://arxiv.org/pdf/2404.19737)  
> 65. Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/pdf/2502.16982](https://arxiv.org/pdf/2502.16982)  
> 66. Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/html/2507.20534?ref=nextomoro.com](https://arxiv.org/html/2507.20534?ref=nextomoro.com)  
> 67. \[2603.15031\] Attention Residuals \- arXiv, [https\://arxiv.org/abs/2603.15031](https://arxiv.org/abs/2603.15031)  
> 68. personaplex: voice and role control for full duplex conversational, [https\://www\.rivista.ai/wp-content/uploads/2026/01/personaplex\_preprint.pdf](https://www.rivista.ai/wp-content/uploads/2026/01/personaplex_preprint.pdf)  
> 69. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/pdf/2609.21967](https://arxiv.org/pdf/2609.21967)  
> 70. Moshi: a speech-text foundation model for real-time dialogue, [https\://www\.researchgate.net/publication/384563750\_Moshi\_a\_speech-text\_foundation\_model\_for\_real-time\_dialogue](https://www.researchgate.net/publication/384563750_Moshi_a_speech-text_foundation_model_for_real-time_dialogue)  
> 71. Qwen2.5-Omni Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2503.20215](https://www.alphaxiv.org/abs/2503.20215)  
> 72. roformer: enhanced transformer with rotary position embedding, [https\://zhanggroup.org/teaching/literature/Su\_2022\_RoFormer.pdf](https://zhanggroup.org/teaching/literature/Su_2022_RoFormer.pdf)  
> 73. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/pdf/2607.02770](https://arxiv.org/pdf/2607.02770)  
> 74. HunyuanVideo: A Systematic Framework For Large Video ... \- arXiv, [https\://arxiv.org/html/2412.03603v1](https://arxiv.org/html/2412.03603v1)  
> 75. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf](https://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-02/deepseek-v3-2-pushing-the-frontier-of-open-large.pdf)  
> 76. Optimizing Native Sparse Attention with Latent Attention and Local, [https\://arxiv.org/html/2511.00819v1](https://arxiv.org/html/2511.00819v1)  
> 77. Scaling Latent Reasoning via Looped Language Models, [https\://www\.farez.ai/papers/looped-language-models/](https://www.farez.ai/papers/looped-language-models/)  
> 78. Improving the Training of Rectified Flows \- arXiv, [https\://arxiv.org/html/2405.20320v1](https://arxiv.org/html/2405.20320v1)  
> 79. Efficient Sequence Transduction by Jointly Predicting Tokens and, [https\://huggingface.co/papers/2304.06795](https://huggingface.co/papers/2304.06795)  
> 80. arXiv:2409.05601v1 \[eess.AS\] 9 Sep 2024, [https\://arxiv.org/pdf/2409.05601?](https://arxiv.org/pdf/2409.05601)  
> 81. Parakeet TDT vs. Whisper on Apple Silicon \- Lapis, [https\://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon](https://lapis.lvrpiz.com/en/blog/parakeet-vs-whisper-apple-silicon)  
> 82. The Perceptron Convergence Theorem \| by dilli\_hangrae \- Medium, [https\://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334](https://medium.com/@dillihangrae/the-perceptron-convergence-theorem-c71d0efbc334)  
> 83. Novikoff 's Proof for Perceptron Convergence \- Math Stack Exchange, [https\://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence](https://math.stackexchange.com/questions/2183227/novikoff-s-proof-for-perceptron-convergence)  
> 84. The Perceptron as a prototype for machine learning theory., [https\://archives.argmin.net/2021/11/04/perceptron/](https://archives.argmin.net/2021/11/04/perceptron/)  
> 85. Visual Feature Extraction by a Multilayered Network of Analog, [https\://www\.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3](https://www.semanticscholar.org/paper/Visual-Feature-Extraction-by-a-Multilayered-Network-Fukushima/30ed843e8e1f4893f5885bdc419e1df67b01dde3)  
> 86. Neocognitron \- Wikipedia, [https\://en.wikipedia.org/wiki/Neocognitron](https://en.wikipedia.org/wiki/Neocognitron)  
> 87. The neocognitron (October 1979–April 1980\) \- The History of AI, [https\://thehistoryofai.com/en/timeline/papers?milestone=neocognitron\&pdf=schmidhuber-2022-historia](https://thehistoryofai.com/en/timeline/papers?milestone=neocognitron&pdf=schmidhuber-2022-historia)  
> 88. Neural Networks for Pattern Recognition, [https\://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf](https://people.sabanciuniv.edu/berrin/cs512/lectures/Book-Bishop-Neural%20Networks%20for%20Pattern%20Recognition.pdf)  
> 89. 30 years of adaptive neural networks \- Information Systems Laboratory, [https\://www-isl.stanford.edu/\~widrow/papers/j199030years.pdf](https://www-isl.stanford.edu/~widrow/papers/j199030years.pdf)  
> 90. UNIVERSITÉ DU QUÉBEC À RIMOUSKI \- UQAR, [https\://semaphore.uqar.ca/id/eprint/3305/1/Samira\_Mohammadi\_mars2025.pdf](https://semaphore.uqar.ca/id/eprint/3305/1/Samira_Mohammadi_mars2025.pdf)  
> 91. Neural Nets \| Quarterly Reviews of Biophysics \| Cambridge Core, [https\://www\.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC](https://www.cambridge.org/core/journals/quarterly-reviews-of-biophysics/article/neural-nets/28E212CF4A4133332FD563BAE6DBAFEC)  
> 92. On Convergence proofs for perceptrons, [https\://cs.uwaterloo.ca/\~y328yu/classics/novikoff.pdf](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf)  
> 93. Exploration 2.4: Perceptron Convergence Theorem and Proof, [https\://web.engr.oregonstate.edu/\~huanlian/teaching/ML/2024fall/unit2/convergence.html](https://web.engr.oregonstate.edu/~huanlian/teaching/ML/2024fall/unit2/convergence.html)  
> 94. The Perceptron Mistake Bound, [https\://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf](https://svivek.com/teaching/machine-learning/lectures/slides/perceptron/perceptron-mistake-bound.pdf)  
> 95. Perceptrons, [https\://academicweb.nd.edu/\~dchiang/teaching/tonn/2024/chapter2.pdf](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter2.pdf)  
> 96. GitHub \- ishandutta2007/Awesome-Neocognitron, [https\://github.com/ishandutta2007/Awesome-Neocognitron](https://github.com/ishandutta2007/Awesome-Neocognitron)  
> 97. Early History of Support Vector Machines \- ResearchGate, [https\://www\.researchgate.net/publication/297645312\_Early\_History\_of\_Support\_Vector\_Machines](https://www.researchgate.net/publication/297645312_Early_History_of_Support_Vector_Machines)  
> 98. Master's Thesis \- LUTPub, [https\://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo\_lunttila\_jenni.pdf?sequence=1\&isAllowed=y](https://lutpub.lut.fi/bitstream/handle/10024/163995/diplomityo_lunttila_jenni.pdf?sequence=1&isAllowed=y)  
> 99. Support Vector Method for Novelty Detection, [http\://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf](http://papers.neurips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf)  
> 100. by James Martens A thesis submitted in conformity with ... \- toronto.edu, [https\://www\.cs.toronto.edu/\~jmartens/docs/thesis\_phd\_martens.pdf](https://www.cs.toronto.edu/~jmartens/docs/thesis_phd_martens.pdf)  
> 101. Optimization of Fast Deep Learning Models for Audio Analysis and, [https\://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf](https://ai.honu.io/misc/Deep%20learning%20networks%20for%20audio%20analysis%20and%20synthesis.pdf)  
> 102. Deep Learning Architectures \- A Mathematical Approach \[1, [https\://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html](https://dokumen.pub/deep-learning-architectures-a-mathematical-approach-1nbsped-9783030367206-9783030367213.html)  
> 103. On pattern classification algorithms introduction and survey \- SciSpace, [https\://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf](https://scispace.com/pdf/on-pattern-classification-algorithms-introduction-and-survey-1zxhwc4y39.pdf)  
> 104. Deep learning in neural networks: An overview, [https\://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/DeepLearningInNeuralNetworksOverview.JSchmidhuber2015.pdf)  
> 105. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/pdf/2108.11336](https://arxiv.org/pdf/2108.11336)  
> 106. A Historical Perspective of Adaptive Control and Learning \- arXiv, [https\://arxiv.org/html/2108.11336v2](https://arxiv.org/html/2108.11336v2)  
> 107. A Theory of Pattern Recognition \- J-Stage, [https\://www\.jstage.jst.go.jp/article/sicejl1962/7/3/7\_3\_180/\_article/-char/en](https://www.jstage.jst.go.jp/article/sicejl1962/7/3/7_3_180/_article/-char/en)  
> 108. Residual Networks, Neural Differential Equations and Transformers, [https\://hal.science/tel-04955468v1/file/Manuscript\_HAL.pdf](https://hal.science/tel-04955468v1/file/Manuscript_HAL.pdf)  
> 109. SELF-ORGANIZING NEURAL NETWORKS FOR STABLE, [https\://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf](https://sites.bu.edu/steveg/files/2016/06/Gro1993SelfOrganNN.pdf)  
> 110. Neural Network Models for Pattern Recognition and Associative, [https\://papers.baulab.info/papers/also/Carpenter-1991.pdf](https://papers.baulab.info/papers/also/Carpenter-1991.pdf)  
> 111. Visual Feature Extraction by a Multilayered Network of Analog, [https\://colab.ws/articles/10.1109%2FTSSC.1969.300225](https://colab.ws/articles/10.1109%2FTSSC.1969.300225)  
> 112. Neural network (machine learning) \- Wikipedia, [https\://en.wikipedia.org/wiki/Neural\_network\_(machine\_learning)](https://en.wikipedia.org/wiki/Neural_network_\(machine_learning\))  
> 113. Seppo Linnainmaa \- Wikipedia, la enciclopedia libre, [https\://es.wikipedia.org/wiki/Seppo\_Linnainmaa](https://es.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 114. Taylor expansion of the accumulated rounding error, [https\://www\.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782](https://www.semanticscholar.org/paper/Taylor-expansion-of-the-accumulated-rounding-error-Linnainmaa/f49101078fb25f714a9813259ece149581017782)  
> 115. History of artificial neural networks \- Wikipedia, [https\://en.wikipedia.org/wiki/History\_of\_artificial\_neural\_networks](https://en.wikipedia.org/wiki/History_of_artificial_neural_networks)  
> 116. Modern Artificial Intelligence in the 1970s \- Bryant McGill \- Substack, [https\://bryantmcgill.substack.com/p/modern-artificial-intelligence-in](https://bryantmcgill.substack.com/p/modern-artificial-intelligence-in)  
> 117. devoted to the Group Method of Data Handling \- GMDH, [http\://www\.gmdh.net/articles/rus/list.pdf](http://www.gmdh.net/articles/rus/list.pdf)  
> 118. Deep Learning in Neural Networks: An Overview Technical Report, [https\://arxiv.org/html/1404.7828v4](https://arxiv.org/html/1404.7828v4)  
> 119. excitatory and inhibitory interactions in localized populations, [https\://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf](https://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf)  
> 120. Excitatory and inhibitory interactions in localized populations of, [https\://www\.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1](https://www.semanticscholar.org/paper/Excitatory-and-inhibitory-interactions-in-localized-Wilson-Cowan/ebe6859ace06f9fde4edcb46e1c1612c7dd026e1)  
> 121. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/](https://pmc.ncbi.nlm.nih.gov/articles/PMC1484078/)  
> 122. Perceptron PDF \| PDF \| Red neuronal artificial \- Scribd, [https\://es.scribd.com/document/96839153/Perceptron-pdf](https://es.scribd.com/document/96839153/Perceptron-pdf)  
> 123. Eine Einführung \- Literaturverzeichnis \- Neuronale Netze, [https\://www\.neuronalesnetz.de/literaturverzeichnis.html](https://www.neuronalesnetz.de/literaturverzeichnis.html)  
> 124. Excitatory and Inhibitory Interactions in Localized Populations of, [https\://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0](https://scispace.com/papers/excitatory-and-inhibitory-interactions-in-localized-4861zp0jf0)  
> 125. Hugh R. Wilson \| alphaXiv, [https\://www\.alphaxiv.org/@hugh-r-wilson](https://www.alphaxiv.org/@hugh-r-wilson)  
> 126. Spiking Neuron Models \- Laboratory of Computational Neuroscience, [https\://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf](https://lcnwww.epfl.ch/gerstner/PUBLICATIONS/SpikingNeuronM-extracts.pdf)  
> 127. Analytic study of the memory storage capacity of a neural network, [https\://www\.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e](https://www.semanticscholar.org/paper/Analytic-study-of-the-memory-storage-capacity-of-a-Little-Shaw/55df761c57a71bc14ac36323d3ba49062d48243e)  
> 128. Demystifying Deep Learning \[1 ed.\] 9781394205608 \- dokumen.pub, [https\://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html](https://dokumen.pub/demystifying-deep-learning-1nbsped-9781394205608.html)  
> 129. Neocognitron: A self-organizing neural network model for a, [https\://www\.rctn.org/bruno/public/papers/Fukushima1980.pdf](https://www.rctn.org/bruno/public/papers/Fukushima1980.pdf)  
> 130. 过程神经元网络的若干理论问题, [http\://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file\_1562050542944.pdf](http://devp-service.oss-cn-beijing.aliyuncs.com/c1bef5bc349340ef8ae8faa19e39d47e/file_1562050542944.pdf)  
> 131. Seppo Linnainmaa \- Wikipedia, [https\://en.wikipedia.org/wiki/Seppo\_Linnainmaa](https://en.wikipedia.org/wiki/Seppo_Linnainmaa)  
> 132. Ring Attention with Blockwise Transformers for Near-Infinite Context., [https\://arxiv.org/pdf/2310.01889](https://arxiv.org/pdf/2310.01889)  
> 133. artificial general intelligence systems challenges \- ResearchGate, [https\://www\.researchgate.net/publication/370818366\_ARTIFICIAL\_GENERAL\_INTELLIGENCE\_SYSTEMS\_CHALLENGES](https://www.researchgate.net/publication/370818366_ARTIFICIAL_GENERAL_INTELLIGENCE_SYSTEMS_CHALLENGES)  
> 134. Neural Networks and Statistical Learning \[2nd ed. 2019\] 978-1-4471, [https\://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html](https://dokumen.pub/neural-networks-and-statistical-learning-2nd-ed-2019-978-1-4471-7451-6-978-1-4471-7452-3.html)  
> 135. International Joint Conference on Neural Networks ... \- Gwern.net, [https\://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf](https://gwern.net/doc/ai/nn/1990-caudill-internationaljointconferenceonneuralnetworks1990-v1.pdf)  
> 136. The eigenvalues of a deterministic neural net \- ScienceDirect \- DOI, [https\://doi.org/10.1016/0025-5564(81)90003-1](https://doi.org/10.1016/0025-5564\(81\)90003-1)  
> 137. Active Filtering: A Predictive Function of Recurrent Circuits of, [https\://www\.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true](https://www.annualreviews.org/content/journals/10.1146/annurev-vision-101922-041523?crawler=true)  
> 138. Neocognitron \- Scholarpedia, [http\://www\.scholarpedia.org/article/Neocognitron](http://www.scholarpedia.org/article/Neocognitron)  
> 139. a self organizing neural network model for a mechanism of pattern, [https\://pubmed.ncbi.nlm.nih.gov/7370364/](https://pubmed.ncbi.nlm.nih.gov/7370364/)  
> 140. Neural associative memories and sparse coding \- MIT, [https\://www\.mit.edu/\~9.54/fall14/Classes/class07/Palm.pdf](https://www.mit.edu/~9.54/fall14/Classes/class07/Palm.pdf)  
> 141. Lagrangian Density Space-Time Deep Neural Network Topology, [https\://arxiv.org/pdf/2207.12209](https://arxiv.org/pdf/2207.12209)  
> 142. A Connection Between Score Matching and Denoising Autoencoders, [https\://portal.mardi4nfdi.de/wiki/A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://portal.mardi4nfdi.de/wiki/A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 143. 「量子(68)アニーリングの基礎」の参考文献の参考文献 \- Qiita, [https\://qiita.com/kaizen\_nagoya/items/2b2fe08b5824c6c3c68d](https://qiita.com/kaizen_nagoya/items/2b2fe08b5824c6c3c68d)  
> 144. Untitled \- IIIA-CSIC, [https\://www\.iiia.csic.es/\~raquel.ros/publications/2024\_CCIA\_Sanz\_Proceedings.pdf](https://www.iiia.csic.es/~raquel.ros/publications/2024_CCIA_Sanz_Proceedings.pdf)  
> 145. Proceedings of Abstracts – ICRAMCS 2026 \- Sciencesconf.org, [https\://icramcs2026.sciencesconf.org/data/Proceedings\_Abstracts\_ICRAMCS\_2026.pdf](https://icramcs2026.sciencesconf.org/data/Proceedings_Abstracts_ICRAMCS_2026.pdf)  
> 146. \[PDF\] Learning Disjunction of Conjunctions \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad](https://www.semanticscholar.org/paper/Learning-Disjunction-of-Conjunctions-Valiant/6bee88f11407225011db66795bf0d74f9bedffad)  
> 147. Connectionist Learning Procedures \- University of Toronto, [https\://www\.cs.toronto.edu/\~hinton/absps/clp.pdf](https://www.cs.toronto.edu/~hinton/absps/clp.pdf)  
> 148. The Lagrangian Brain:A Constraint Mechanics of Mind and Machine, [https\://arxiv.org/html/2611.10737v1](https://arxiv.org/html/2611.10737v1)  
> 149. Important papers in the history of artificial intelligence \- GitHub, [https\://github.com/beamlab-hsph/journalclub](https://github.com/beamlab-hsph/journalclub)  
> 150. Scaling Relationships in Back-Propagation Learning \- Wolfram, [https\://content.wolfram.com/sites/13/2018/02/01-2-7.pdf](https://content.wolfram.com/sites/13/2018/02/01-2-7.pdf)  
> 151. DOCUMENT RESUME TM 011 451 Hinton, Geoffrey E ... \- ERIC, [https\://files.eric.ed.gov/fulltext/ED294889.pdf](https://files.eric.ed.gov/fulltext/ED294889.pdf)  
> 152. A Technical Review of Quantum Computing Use-Cases for Finance, [https\://www\.preprints.org/manuscript/202511.1802](https://www.preprints.org/manuscript/202511.1802)  
> 153. Numerical methods for large-scale minimization \- ECMWF, [https\://www\.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization\_0.pdf](https://www.ecmwf.int/sites/default/files/elibrary/1991/74609-numerical-methods-large-scale-minimization_0.pdf)  
> 154. Systematic Generalization in Connectionist Models \- Róbert Csordás, [https\://robertcsordas.github.io/data/thesis.pdf](https://robertcsordas.github.io/data/thesis.pdf)  
> 155. Understanding Artificial Neural Networks \| PDF \| Deep Learning, [https\://www\.scribd.com/document/817384772/Neural-network-machine-learning](https://www.scribd.com/document/817384772/Neural-network-machine-learning)  
> 156. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v2](https://arxiv.org/html/2607.02770v2)  
> 157. Allocating Recurrent Compute in Looped Language Models, [https\://www\.researchgate.net/publication/412820914\_Allocating\_Recurrent\_Compute\_in\_Looped\_Language\_Models](https://www.researchgate.net/publication/412820914_Allocating_Recurrent_Compute_in_Looped_Language_Models)  
> 158. Fish Audio S2 Technical Report \- arXiv, [https\://arxiv.org/html/2603.08823v1](https://arxiv.org/html/2603.08823v1)  
> 159. Optimization Methods for Large-Scale Machine Learning \- arXiv, [https\://arxiv.org/pdf/1606.04838v1.pdf?source=post\_page---------------------------](https://arxiv.org/pdf/1606.04838v1.pdf?source=post_page---------------------------)  
> 160. \[PDF\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702](https://www.semanticscholar.org/paper/8c21832fb5a2294281d4190ec53e8bbc3bb74702)  
> 161. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.researchgate.net/publication/51050318\_A\_Connection\_Between\_Score\_Matching\_and\_Denoising\_Autoencoders](https://www.researchgate.net/publication/51050318_A_Connection_Between_Score_Matching_and_Denoising_Autoencoders)  
> 162. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0](https://www.semanticscholar.org/paper/A-Connection-Between-Score-Matching-and-Denoising-Vincent/872bae24c109f7c30e052ac218b17a8b028d08a0)  
> 163. A Connection Between Score Matching and Denoising Autoencoders, [https\://www\.iro.umontreal.ca/\~vincentp/Publications/smdae\_techreport.pdf](https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf)  
> 164. \[N\] New book by Bishop: Deep Learning Foundations and Concepts, [https\://www\.reddit.com/r/MachineLearning/comments/18pp37w/n\_new\_book\_by\_bishop\_deep\_learning\_foundations/](https://www.reddit.com/r/MachineLearning/comments/18pp37w/n_new_book_by_bishop_deep_learning_foundations/)  
> 165. A connection between Score Matching and Denoising Autoencoders, [https\://citeseerx.ist.psu.edu/document?repid=rep1\&type=pdf\&doi=00832729e722d619a8508190ee538ba0dd245946](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=00832729e722d619a8508190ee538ba0dd245946)  
> 166. Score Matching and Denoising Autoencoders: A Connection, [https\://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/](https://hunterheidenreich.com/notes/machine-learning/generative-models/score-matching-denoising-autoencoders/)  
> 167. ImageNet Classification with Deep Convolutional Neural Networks, [https\://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd](https://medium.com/@alriffaud/imagenet-classification-with-deep-convolutional-neural-networks-a-detailed-analysis-of-krizhevsky-d41d6fe418fd)  
> 168. SOAP: Improving and Stabilizing Shampoo using Adam \- arXiv, [https\://arxiv.org/html/2409.11321v1](https://arxiv.org/html/2409.11321v1)  
> 169. SOAP: Improving and Stabilizing Shampoo using Adam, [https\://www\.researchgate.net/publication/384085944\_SOAP\_Improving\_and\_Stabilizing\_Shampoo\_using\_Adam](https://www.researchgate.net/publication/384085944_SOAP_Improving_and_Stabilizing_Shampoo_using_Adam)  
> 170. Label-Looping: Highly Efficient Decoding for Transducers \- arXiv, [https\://arxiv.org/html/2406.06220v1](https://arxiv.org/html/2406.06220v1)  
> 171. FastConformer, explained \| Quran Lab, [https\://fastconformer.com/](https://fastconformer.com/)  
> 172. Wan2.2 \- Wan AI: Leading AI Video Generation Model, [https\://wan.video/blog/wan2.2](https://wan.video/blog/wan2.2)  
> 173. VibeVoice Technical Report \- arXiv, [https\://arxiv.org/html/2508.19205v1](https://arxiv.org/html/2508.19205v1)  
> 174. FLUX.2 latent-space representation comparison \- Black Forest Labs, [https\://bfl.ai/research/representation-comparison](https://bfl.ai/research/representation-comparison)  
> 175. RWKV (pronounced RwaKuv) is an RNN with great LLM ... \- GitHub, [https\://github.com/blinkdl/rwkv-lm](https://github.com/blinkdl/rwkv-lm)  
> 176. Comparative Analysis of ImageNet Pre-Trained Deep Learning, [https\://arxiv.org/pdf/2402.07595](https://arxiv.org/pdf/2402.07595)  
> 177. Daily Papers \- Hugging Face, [https\://huggingface.co/papers?q=32-layer%20ResNet](https://huggingface.co/papers?q=32-layer+ResNet)  
> 178. High-Performance Large-Scale Image Recognition Without ... \- arXiv, [https\://arxiv.org/pdf/2102.06171](https://arxiv.org/pdf/2102.06171)  
> 179. High-Resolution Image Synthesis With Latent Diffusion Models, [https\://openaccess.thecvf.com/content/CVPR2022/papers/Rombach\_High-Resolution\_Image\_Synthesis\_With\_Latent\_Diffusion\_Models\_CVPR\_2022\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf)  
> 180. Model Zoo — FiftyOne Docs, [https\://docs.voxel51.com/model\_zoo/](https://docs.voxel51.com/model_zoo/)  
> 181. Foundations of Deep Learning \- Penn State, [https\://www\.cse.psu.edu/\~mzm616/courses/cse580/slides/cse580\_syllabus\_spring2025.pdf](https://www.cse.psu.edu/~mzm616/courses/cse580/slides/cse580_syllabus_spring2025.pdf)  
> 182. TRANSFORMERS AS IN-CONTEXT SAMPLERS \- OpenReview, [https\://openreview.net/pdf?id=Ga6UG3NWAE](https://openreview.net/pdf?id=Ga6UG3NWAE)  
> 183. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/html/2503.13427v1](https://arxiv.org/html/2503.13427v1)  
> 184. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)  
> 185. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/html/2610.18010v1](https://arxiv.org/html/2610.18010v1)  
> 186. arXiv:2412.13663v2 \[cs.CL\] 19 Dec 2024, [https\://arxiv.org/pdf/2412.13663](https://arxiv.org/pdf/2412.13663)  
> 187. Research Library \| RecurrentDepth.org, [https\://recurrentdepth.org/research](https://recurrentdepth.org/research)  
> 188. Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/pdf/2605.26106](https://arxiv.org/pdf/2605.26106)  
> 189. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/html/2510.24824v1](https://arxiv.org/html/2510.24824v1)  
> 190. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4](https://www.semanticscholar.org/paper/RoFormer%3A-Enhanced-Transformer-with-Rotary-Position-Su-Ahmed/66c10bf1f11bc1b2d92204d8f8391d087f6de1c4)  
> 191. Recent Advances in Speech Language Models: A Survey, [https\://aclanthology.org/2025.acl-long.682.pdf](https://aclanthology.org/2025.acl-long.682.pdf)  
> 192. Soap: Improving and stabilizing shampoo using adam. \- arXiv, [https\://arxiv.org/pdf/2409.11321](https://arxiv.org/pdf/2409.11321)  
> 193. nvidia/canary-1b-v2 · Hugging Face, [https\://huggingface.co/nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)  
> 194. LoopFold: Parallelizing Recurrent Depth in Looped Transformers, [https\://arxiv.org/html/2610.35556v1](https://arxiv.org/html/2610.35556v1)  
> 195. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \| alphaXiv, [https\://www\.alphaxiv.org/abs/2503.13427](https://www.alphaxiv.org/abs/2503.13427)  
> 196. LLM Architecture in 2026: What You Need to Know with Sebastian, [https\://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875](https://podcasts.apple.com/ie/podcast/llm-architecture-in-2026-what-you-need-to-know-with/id1610318868?i=1000761022875)  
> 197. rasbt/llm-architecture-gallery \- GitHub, [https\://github.com/rasbt/llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery)  
> 198. A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long, [https\://www\.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314](https://www.semanticscholar.org/paper/Smarter%2C-Better%2C-Faster%2C-Longer%3A-A-Modern-Encoder-Warner-Chaffin/8dc5a5f57b5a4564536badf3ca98e5680f313314)  
> 199. TabiBERT:A Large-Scale ModernBERT Foundation Model and A, [https\://arxiv.org/html/2512.23065v2](https://arxiv.org/html/2512.23065v2)  
> 200. Kimi K2 Explained: Agentic Architecture & MCP Integration \- Cirra AI, [https\://cirra.ai/articles/kimi-k2-agentic-llm-mcp](https://cirra.ai/articles/kimi-k2-agentic-llm-mcp)  
> 201. when diffusion recommenders stop sampling: preserving generative di, [https\://arxiv.org/pdf/2610.36954](https://arxiv.org/pdf/2610.36954)  
> 202. arXiv:2003.10580v4 \[cs.LG\] 1 Mar 2021, [https\://arxiv.org/pdf/2003.10580](https://arxiv.org/pdf/2003.10580)  
> 203. Convolution-augmented Transformer for Speech Recognition \- arXiv, [https\://arxiv.org/abs/2005.08100](https://arxiv.org/abs/2005.08100)  
> 204. Convolution-augmented Transformer for Speech Recognition \- GptGet, [https\://gptget.net/papers/2005.08100?lang=en](https://gptget.net/papers/2005.08100?lang=en)  
> 205. Audio Representation Learning and Downstream Task Modeling, [https\://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf](https://openreview.net/pdf/257c18c46a6e177d783e176a6cf6e792b72e58ff.pdf)  
> 206. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with ... \- arXiv, [https\://arxiv.org/pdf/2505.02625](https://arxiv.org/pdf/2505.02625)  
> 207. raminmh/l-state-spaces: Sequence Modeling with Structured State, [https\://github.com/raminmh/l-state-spaces](https://github.com/raminmh/l-state-spaces)  
> 208. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)  
> 209. RoFormer: Enhanced Transformer with Rotary Position Embedding, [https\://www\.researchgate.net/publication/351019664\_RoFormer\_Enhanced\_Transformer\_with\_Rotary\_Position\_Embedding](https://www.researchgate.net/publication/351019664_RoFormer_Enhanced_Transformer_with_Rotary_Position_Embedding)  
> 210. LoRA: Low-Rank Adaptation of Large Language Models \- arXiv, [https\://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)  
> 211. ON MULTI-TOKEN PREDICTION FOR EFFICIENT LLM INFERENCE, [https\://openreview.net/pdf?id=gKInyC9nlQ](https://openreview.net/pdf?id=gKInyC9nlQ)  
> 212. SigLIP 2: Enhanced Multilingual Encoders \| PDF \- Scribd, [https\://www\.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features](https://www.scribd.com/document/863972086/SigLIP-2-Multilingual-Vision-Language-Encoders-with-Improved-Semantic-Understanding-Localization-and-Dense-Features)  
> 213. DINOv3 Guide: Train Meta's Self-Supervised Vision Model \- Roboflow, [https\://roboflow.com/blog/train-dinov3](https://roboflow.com/blog/train-dinov3)  
> 214. PABLO GOMEZ ARENILLAS \| Procesado Avanzado de Señales y, [https\://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/](https://blogs.upm.es/pasd/perfil/8133a865-9acc-4a76-b68b-626327ac6919/)  
> 215. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://arxiv.org/abs/2111.00396](https://arxiv.org/abs/2111.00396)  
> 216. Efficiently Modeling Long Sequences with Structured State Spaces, [https\://research.rudrite.com/s4](https://research.rudrite.com/s4)  
> 217. Conditional Variational Autoencoder with Adversarial Learning for, [https\://arxiv.org/abs/2106.06103](https://arxiv.org/abs/2106.06103)  
> 218. Qwen3-TTS Technical Report \- Scilit, [https\://www\.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee](https://www.scilit.com/publications/4846dcfdba06efd8bf7fa6a37d5d61ee)  
> 219. Decoupled Diffusion Transformer for Enhanced Image Generation, [https\://www\.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363](https://www.studocu.vn/vn/document/truong-dai-hoc-an-giang/assessment-in-education/ddt-decoupled-diffusion-transformer-for-enhanced-image-generation/167900363)  
> 220. High-Resolution Image Synthesis with Latent Diffusion Models \- arXiv, [https\://arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)  
> 221. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://research.rudrite.com/latent-diffusion](https://research.rudrite.com/latent-diffusion)  
> 222. Language Models Can Control Their Own Attention \- arXiv, [https\://arxiv.org/html/2609.02737v1](https://arxiv.org/html/2609.02737v1)  
> 223. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design ... \- arXiv, [https\://arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)  
> 224. LEARNING TO COPY, LEARNING TO DEPEND \- OpenReview, [https\://openreview.net/pdf?id=wTZ679dxjO](https://openreview.net/pdf?id=wTZ679dxjO)  
> 225. Elucidating the Design Space of Diffusion-Based Generative Models, [https\://arxiv.org/abs/2206.00364](https://arxiv.org/abs/2206.00364)  
> 226. Learning to Generate and Transfer Data with Rectified Flow \- arXiv, [https\://arxiv.org/abs/2209.03003](https://arxiv.org/abs/2209.03003)  
> 227. Representation Entanglement for Generation: Training Diffusion, [https\://www\.alphaxiv.org/abs/2507.01467](https://www.alphaxiv.org/abs/2507.01467)  
> 228. A U-Shaped Transformer for Efficient End-to-End Pixel Diffusion \- arXiv, [https\://arxiv.org/html/2606.27760v1](https://arxiv.org/html/2606.27760v1)  
> 229. Canary-1B-v2 & Parakeet-TDT-0.6B-v3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2509.14128](https://www.alphaxiv.org/abs/2509.14128)  
> 230. WHISPER LARGE V3 Speech Recognition Model \- Local AI Master, [https\://localaimaster.com/models/whisper-large-v3](https://localaimaster.com/models/whisper-large-v3)  
> 231. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/html/2404.19737](https://arxiv.org/html/2404.19737)  
> 232. Hybrid Latent Attention for Looped Language Models \- ResearchGate, [https\://www\.researchgate.net/publication/415321441\_Hybrid\_Latent\_Attention\_for\_Looped\_Language\_Models](https://www.researchgate.net/publication/415321441_Hybrid_Latent_Attention_for_Looped_Language_Models)  
> 233. Ring Attention with Blockwise Transformers for Near-Infinite Context, [https\://arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889)  
> 234. Moshi: a speech-text foundation model for real-time dialogue, [https\://research.rudrite.com/moshi](https://research.rudrite.com/moshi)  
> 235. Direct Preference Optimization: Your Language Model is Secretly a, [https\://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)  
> 236. EmbeddingRWKV: State-Centric Retrieval with Reusable States, [https\://arxiv.org/html/2601.07861v1](https://arxiv.org/html/2601.07861v1)  
> 237. BRIDGING TRANSFORMERS AND RWKV: TOWARDS EFFICIENT, [https\://openreview.net/pdf?id=kmNqnwA4aV](https://openreview.net/pdf?id=kmNqnwA4aV)  
> 238. paperwave/mamba-3: Mamba SSM architecture \- GitHub, [https\://github.com/paperwave/mamba-3](https://github.com/paperwave/mamba-3)  
> 239. SigLIP 2: Multilingual Vision-Language Encoders with Improved, [https\://arxiv.org/pdf/2502.14786?](https://arxiv.org/pdf/2502.14786)  
> 240. LLaMA-Omni: Seamless Speech Interaction with Large Language, [https\://www\.researchgate.net/publication/383918535\_LLaMA-Omni\_Seamless\_Speech\_Interaction\_with\_Large\_Language\_Models](https://www.researchgate.net/publication/383918535_LLaMA-Omni_Seamless_Speech_Interaction_with_Large_Language_Models)  
> 241. Deep Learning – Foundations and Concepts (Chris Bishop), [https\://news.ycombinator.com/item?id=38605453](https://news.ycombinator.com/item?id=38605453)  
> 242. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://www\.researchgate.net/publication/389091440\_Native\_Sparse\_Attention\_Hardware-Aligned\_and\_Natively\_Trainable\_Sparse\_Attention](https://www.researchgate.net/publication/389091440_Native_Sparse_Attention_Hardware-Aligned_and_Natively_Trainable_Sparse_Attention)  
> 243. \[2412.19437\] DeepSeek-V3 Technical Report \- arXiv, [https\://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)  
> 244. DeepSeek-V3 Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.19437](https://www.alphaxiv.org/abs/2412.19437)  
> 245. Better & Faster Large Language Models via Multi-token Prediction, [https\://arxiv.org/abs/2404.19737](https://arxiv.org/abs/2404.19737)  
> 246. Hyperloop Transformers \- arXiv, [https\://arxiv.org/html/2604.21254v1](https://arxiv.org/html/2604.21254v1)  
> 247. Qwen3 Technical Report \- arXiv, [https\://arxiv.org/html/2505.09388v1](https://arxiv.org/html/2505.09388v1)  
> 248. 1 Introduction \- arXiv, [https\://arxiv.org/html/2610.00232v1](https://arxiv.org/html/2610.00232v1)  
> 249. RWKV Language Model, [https\://wiki.rwkv.com/](https://wiki.rwkv.com/)  
> 250. \[2409.19606\] Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2409.19606](https://arxiv.org/abs/2409.19606)  
> 251. Learning to (Learn at Test Time): RNNs with Expressive Hidden States, [https\://arxiv.org/abs/2407.04620](https://arxiv.org/abs/2407.04620)  
> 252. (PDF) FlashAttention-3: Fast and Accurate Attention with Asynchrony, [https\://www\.researchgate.net/publication/382178162\_FlashAttention-3\_Fast\_and\_Accurate\_Attention\_with\_Asynchrony\_and\_Low-precision](https://www.researchgate.net/publication/382178162_FlashAttention-3_Fast_and_Accurate_Attention_with_Asynchrony_and_Low-precision)  
> 253. Scaling Rectified Flow Transformers for High-Resolution Image, [https\://arxiv.org/abs/2403.03206](https://arxiv.org/abs/2403.03206)  
> 254. 视频与世界模型· 一个产品经理的观察笔记, [https\://www\.yukipeng.com/research/video-model-survey-reader.html](https://www.yukipeng.com/research/video-model-survey-reader.html)  
> 255. \[2408.06072\] CogVideoX: Text-to-Video Diffusion Models with An, [https\://arxiv.org/abs/2408.06072](https://arxiv.org/abs/2408.06072)  
> 256. A Systematic Framework For Large Video Generative Models \- arXiv, [https\://arxiv.org/abs/2412.03603](https://arxiv.org/abs/2412.03603)  
> 257. HunyuanVideo: A Systematic Framework For Large Video ... \- GitHub, [https\://github.com/Tencent-Hunyuan/HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo)  
> 258. GitHub \- Lightricks/LTX-Video: Official repository for LTX-Video, [https\://github.com/Lightricks/ltx-video](https://github.com/Lightricks/ltx-video)  
> 259. LTX-Video : Realtime Video Latent Diffusion \| LTX Research, [https\://ltx.io/publications/ltx-video-realtime-video-latent-diffusion](https://ltx.io/publications/ltx-video-realtime-video-latent-diffusion)  
> 260. Training Diffusion Transformers Is Easier Than You Think, [https\://www\.researchgate.net/publication/384770224\_Representation\_Alignment\_for\_Generation\_Training\_Diffusion\_Transformers\_Is\_Easier\_Than\_You\_Think](https://www.researchgate.net/publication/384770224_Representation_Alignment_for_Generation_Training_Diffusion_Transformers_Is_Easier_Than_You_Think)  
> 261. Looped Diffusion Language Models (NeurIPS 2026\) \- scime atlas, [https\://atlas.scime.ai/paper/95446/looped-diffusion-language-models](https://atlas.scime.ai/paper/95446/looped-diffusion-language-models)  
> 262. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://arxiv.org/abs/2412.13663](https://arxiv.org/abs/2412.13663)  
> 263. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/html/2407.04051v1](https://arxiv.org/html/2407.04051v1)  
> 264. VoiceAssistant-Eval: Benchmarking AI Assistants ... \- OpenReview, [https\://openreview.net/attachment?id=PLWFoRWVci\&name=pdf](https://openreview.net/attachment?id=PLWFoRWVci&name=pdf)  
> 265. Fish-Speech: Leveraging Large Language Models for Advanced, [https\://www\.researchgate.net/publication/385529582\_Fish-Speech\_Leveraging\_Large\_Language\_Models\_for\_Advanced\_Multilingual\_Text-to-Speech\_Synthesis](https://www.researchgate.net/publication/385529582_Fish-Speech_Leveraging_Large_Language_Models_for_Advanced_Multilingual_Text-to-Speech_Synthesis)  
> 266. Ready to Read Deep Learning Foundations and Concepts \- Scribd, [https\://www\.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts](https://www.scribd.com/document/1077973245/Ready-to-Read-Deep-Learning-Foundations-and-Concepts)  
> 267. Machine Learning and Data Science Experts to Follow \- Engatica, [https\://engatica.com/blog/machine-learning-experts-to-follow/](https://engatica.com/blog/machine-learning-experts-to-follow/)  
> 268. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via, [https\://www\.beri.net/learning/deepseek-r1-paper](https://www.beri.net/learning/deepseek-r1-paper)  
> 269. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs ... \- arXiv, [https\://arxiv.org/html/2501.12948v1](https://arxiv.org/html/2501.12948v1)  
> 270. DeepSeek R1 Just Got Eyes with Fireworks Document Inlining, [https\://fireworks.ai/blog/deepseek-r1-got-eyes](https://fireworks.ai/blog/deepseek-r1-got-eyes)  
> 271. AI-Knowledge/sources/frontier-reasoning/md/deepseek-r1 ... \- GitHub, [https\://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md](https://github.com/frederictriquet/AI-Knowledge/blob/master/sources/frontier-reasoning/md/deepseek-r1.md)  
> 272. Hardware-Aligned and Natively Trainable Sparse Attention, [https\://aclanthology.org/2025.acl-long.1126.pdf](https://aclanthology.org/2025.acl-long.1126.pdf)  
> 273. Foreign Sparse Attention: Effective Distillation into ... \- OpenReview, [https\://openreview.net/pdf?id=SUupmv3fn4](https://openreview.net/pdf?id=SUupmv3fn4)  
> 274. DeepSeek-V3.2: Pushing the Frontier of Open Large Language, [https\://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556)  
> 275. deepseek-ai/DeepSeek-V3.2 \- Hugging Face, [https\://huggingface.co/deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)  
> 276. \[2502.16982\] Muon is Scalable for LLM Training \- arXiv, [https\://arxiv.org/abs/2502.16982](https://arxiv.org/abs/2502.16982)  
> 277. Kimi K2 is the large language model series developed by Moonshot, [https\://github.com/moonshotai/kimi-k2](https://github.com/moonshotai/kimi-k2)  
> 278. Kimi Linear: An Attention Architecture That Outperforms Full Attention, [https\://www\.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis](https://www.developersdigest.tech/blog/kimi-linear-attention-architecture-hn-analysis)  
> 279. Qwen3 · LLM Wiki, [https\://vivarium.sh/wiki/wiki/Qwen3.html](https://vivarium.sh/wiki/wiki/Qwen3.html)  
> 280. The Llama 4 herd: The beginning of a new era of natively ... \- Meta AI, [https\://ai.meta.com/blog/llama-4-multimodal-intelligence/](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)  
> 281. Llama 4 Scout / Maverick — Base / pretrained models \- AI Potluck, [https\://www\.aipotluck.org/product/llama](https://www.aipotluck.org/product/llama)  
> 282. GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models, [https\://arxiv.org/html/2508.06471v1](https://arxiv.org/html/2508.06471v1)  
> 283. Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2512.20848](https://arxiv.org/abs/2512.20848)  
> 284. Report 02 · Scaling up Test-Time Compute with Latent Reasoning, [https\://github.com/asimfish/awesome\_loop\_transformer/blob/main/reports/en/02\_recurrent\_depth\_huginn.md](https://github.com/asimfish/awesome_loop_transformer/blob/main/reports/en/02_recurrent_depth_huginn.md)  
> 285. What Is a Looped Transformer? Complete Guide to Recurrent Depth, [https\://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide](https://tosea.ai/blog/looped-transformer-recurrent-depth-astra-guide)  
> 286. Looped Language Models: Ouro, [https\://ouro-llm.github.io/](https://ouro-llm.github.io/)  
> 287. Parallel Loop Transformer for Efficient Test-Time Computation Scaling, [https\://arxiv.org/abs/2510.24824](https://arxiv.org/abs/2510.24824)  
> 288. Titans: Learning to Memorize at Test Time \- arXiv, [https\://arxiv.org/html/2501.00663v1](https://arxiv.org/html/2501.00663v1)  
> 289. \[2505.23884\] Test-Time Training Done Right \- arXiv, [https\://arxiv.org/abs/2505.23884](https://arxiv.org/abs/2505.23884)  
> 290. Test-Time Training Done Right \- OpenReview, [https\://openreview.net/forum?id=Tb9qAxT3xv](https://openreview.net/forum?id=Tb9qAxT3xv)  
> 291. xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference \- arXiv, [https\://arxiv.org/abs/2503.13427](https://arxiv.org/abs/2503.13427)  
> 292. GitHub \- ML-GSAI/LLaDA: Official PyTorch implementation for, [https\://github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)  
> 293. (PDF) Mercury: Ultra-Fast Language Models Based on Diffusion, [https\://www\.researchgate.net/publication/392941742\_Mercury\_Ultra-Fast\_Language\_Models\_Based\_on\_Diffusion](https://www.researchgate.net/publication/392941742_Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion)  
> 294. \[2508.15487\] Dream 7B: Diffusion Large Language Models \- arXiv, [https\://arxiv.org/abs/2508.15487](https://arxiv.org/abs/2508.15487)  
> 295. Alibaba's Wan 2.2 Video Models Adopt a New Architecture To Sort, [https\://www\.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs](https://www.deeplearning.ai/the-batch/alibabas-wan-2-2-video-models-adopt-a-new-architecture-to-sort-noisy-from-less-noisy-inputs)  
> 296. Wan2.2: Alibaba's Open‑Source Breakthrough in AI Video Generation, [https\://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/](https://rits.shanghai.nyu.edu/ai/wan2-2-alibabas-open%E2%80%91source-breakthrough-in-ai-video-generation/)  
> 297. Best Video Generation AI Models in 2026 \| Pinggy Blog, [https\://pinggy.io/blog/best\_video\_generation\_ai\_models/](https://pinggy.io/blog/best_video_generation_ai_models/)  
> 298. Paper page \- HunyuanVideo 1.5 Technical Report \- Hugging Face, [https\://huggingface.co/papers/2511.18870](https://huggingface.co/papers/2511.18870)  
> 299. FLUX.2: Frontier Visual Intelligence \| Black Forest Labs, [https\://bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2)  
> 300. SigLIP 2 Explained: ImageNet Zero-Shot Accuracy & Benchmarks, [https\://biff.ai/releases-under-the-radar-siglip-2/](https://biff.ai/releases-under-the-radar-siglip-2/)  
> 301. DINOv3 \- alphaXiv, [https\://www\.alphaxiv.org/abs/2508.10104](https://www.alphaxiv.org/abs/2508.10104)  
> 302. \[2508.10104\] DINOv3 \- arXiv, [https\://arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104)  
> 303. Qwen3-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2509.17765v1](https://arxiv.org/html/2509.17765v1)  
> 304. Qwen3-Omni Technical Report \| alphaXiv, [https\://www\.alphaxiv.org/abs/2509.17765](https://www.alphaxiv.org/abs/2509.17765)  
> 305. \[2503.20215\] Qwen2.5-Omni Technical Report \- arXiv, [https\://arxiv.org/abs/2503.20215](https://arxiv.org/abs/2503.20215)  
> 306. Step-Audio: Unified Understanding and Generation in Intelligent, [https\://arxiv.org/html/2502.11946v2](https://arxiv.org/html/2502.11946v2)  
> 307. VoiceAssistant-Eval: Benchmarking AI Assistants across Listening, [https\://arxiv.org/html/2509.22651v1](https://arxiv.org/html/2509.22651v1)  
> 308. \[2505.02625\] LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://arxiv.org/abs/2505.02625](https://arxiv.org/abs/2505.02625)  
> 309. LLaMA-Omni2: LLM-based Real-time Spoken Chatbot with, [https\://www\.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis](https://www.chapterpal.com/s/m3i8y4lz/llama-omni2-llm-based-real-time-spoken-chatbot-with-autoregressive-streaming-speech-synthesis)  
> 310. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://arxiv.org/abs/2505.17589](https://arxiv.org/abs/2505.17589)  
> 311. GitHub \- ai4s-research/awesome-text-to-speech: A curated list of the, [https\://github.com/ai4s-research/awesome-text-to-speech](https://github.com/ai4s-research/awesome-text-to-speech)  
> 312. Open-source text to speech compared (2026) \- Bland AI, [https\://www\.bland.ai/blog/open-source-tts-compared](https://www.bland.ai/blog/open-source-tts-compared)  
> 313. 10 Best Open Source TTS Models in 2026 (License-Checked), [https\://www\.cekura.ai/blogs/open-source-tts](https://www.cekura.ai/blogs/open-source-tts)  
> 314. \[2508.19205\] VibeVoice Technical Report \- arXiv, [https\://arxiv.org/abs/2508.19205](https://arxiv.org/abs/2508.19205)  
> 315. Continuous Audio Language Models \- arXiv, [https\://arxiv.org/html/2509.06926v3](https://arxiv.org/html/2509.06926v3)  
> 316. Voxtral \- arXiv, [https\://arxiv.org/html/2507.13264v1](https://arxiv.org/html/2507.13264v1)  
> 317. GitHub \- salute-developers/GigaAM: Foundational Model for Speech, [https\://github.com/salute-developers/GigaAM](https://github.com/salute-developers/GigaAM)  
> 318. DeepSeek V4 Pro Hardware Requirements: RAM, VRAM & GPU, [https\://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements](https://shop.zimaspace.com/pages/deepseek-v4-pro-hardware-requirements)  
> 319. deepseek-v4-pro-0813-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555](https://gist.github.com/sing1ee/4a9df17182e25b176416b6c99cf76555)  
> 320. \[2602.02276\] Kimi K2.5: Visual Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)  
> 321. GLM-5: from Vibe Coding to Agentic Engineering \- arXiv, [https\://arxiv.org/pdf/2602.15763](https://arxiv.org/pdf/2602.15763)  
> 322. GLM-5 / GLM-5.1 — Architecture, Evals & Inference Performance, [https\://inferencex.semianalysis.com/model/glm-5-1](https://inferencex.semianalysis.com/model/glm-5-1)  
> 323. GLM-5: Zhipu AI's Agentic Engineering Breakthrough \- LLM Stats, [https\://llm-stats.com/blog/research/glm-5-launch](https://llm-stats.com/blog/research/glm-5-launch)  
> 324. google/gemma-4-31B · Hugging Face, [https\://huggingface.co/google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)  
> 325. Gemma 4 — Base / pretrained models — Open Source AI Map, [https\://www\.aipotluck.org/product/gemma](https://www.aipotluck.org/product/gemma)  
> 326. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)  
> 327. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/html/2610.38095v1](https://arxiv.org/html/2610.38095v1)  
> 328. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/abs/2603.15569](https://arxiv.org/abs/2603.15569)  
> 329. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://arxiv.org/html/2603.15569v1](https://arxiv.org/html/2603.15569v1)  
> 330. Mamba-3: Improved Sequence Modeling using State Space Principles, [https\://www\.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng](https://www.wispaper.ai/en/blog/mamba-3-improved-sequence-modeling-using-state-space-principles-20260320/eng)  
> 331. Allocating Recurrent Compute in Looped Language Models \- arXiv, [https\://arxiv.org/html/2608.18230v1](https://arxiv.org/html/2608.18230v1)  
> 332. (PDF) FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, [https\://www\.researchgate.net/publication/401599856\_FlashAttention-4\_Algorithm\_and\_Kernel\_Pipelining\_Co-Design\_for\_Asymmetric\_Hardware\_Scaling](https://www.researchgate.net/publication/401599856_FlashAttention-4_Algorithm_and_Kernel_Pipelining_Co-Design_for_Asymmetric_Hardware_Scaling)  
> 333. \[2605.26106\] Looped Diffusion Language Models \- arXiv, [https\://arxiv.org/abs/2605.26106](https://arxiv.org/abs/2605.26106)  
> 334. Hyperloop Transformers \- arXiv, [https\://arxiv.org/pdf/2604.21254](https://arxiv.org/pdf/2604.21254)  
> 335. LTX-2: Efficient Joint Audio-Visual Foundation Model \- arXiv, [https\://arxiv.org/html/2601.03233v1](https://arxiv.org/html/2601.03233v1)  
> 336. (PDF) LTX-2: Efficient Joint Audio-Visual Foundation Model, [https\://www\.researchgate.net/publication/399522516\_LTX-2\_Efficient\_Joint\_Audio-Visual\_Foundation\_Model](https://www.researchgate.net/publication/399522516_LTX-2_Efficient_Joint_Audio-Visual_Foundation_Model)  
> 337. LTX 2.5: video con IA y sonido, hasta 4K \- Morphic, [https\://morphic.com/es/resources/models/ltx-2-5](https://morphic.com/es/resources/models/ltx-2-5)  
> 338. DDT: Decoupled Diffusion Transformer \| CVF Open Access, [https\://openaccess.thecvf.com/content/CVPR2026/papers/Wang\_DDT\_Decoupled\_Diffusion\_Transformer\_CVPR\_2026\_paper.pdf](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_DDT_Decoupled_Diffusion_Transformer_CVPR_2026_paper.pdf)  
> 339. GitHub \- NVIDIA/personaplex, [https\://github.com/NVIDIA/personaplex](https://github.com/NVIDIA/personaplex)  
> 340. NemotronLabs VoiceChat: An Open Full-duplex Speech-to ... \- arXiv, [https\://arxiv.org/abs/2609.21967](https://arxiv.org/abs/2609.21967)  
> 341. Qwen3-TTS Technical Report \- alphaXiv, [https\://www\.alphaxiv.org/abs/2601.15621](https://www.alphaxiv.org/abs/2601.15621)  
> 342. Qwen3.5-Omni Technical Report \- arXiv, [https\://arxiv.org/html/2604.15804v2](https://arxiv.org/html/2604.15804v2)  
> 343. Fish Audio Drama 3 Technical Report \- arXiv, [https\://arxiv.org/pdf/2610.18010](https://arxiv.org/pdf/2610.18010)  
> 344. kyutai/pocket-tts \- Hugging Face, [https\://huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)  
> 345. Voxtral Realtime \- arXiv, [https\://arxiv.org/pdf/2602.11298](https://arxiv.org/pdf/2602.11298)  
> 346. \[2607.10371\] GigaAM Multilingual: Foundation Model for ... \- arXiv, [https\://arxiv.org/abs/2607.10371](https://arxiv.org/abs/2607.10371)  
> 347. GigaAM Multilingual \- arXiv, [https\://arxiv.org/pdf/2607.10371](https://arxiv.org/pdf/2607.10371)  
> 348. Nemotron 3.5 Transcribe Technical Report \- Research at NVIDIA, [https\://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf)  
> 349. Exploiting Biases in Attention for Transformers \- arXiv, [https\://arxiv.org/html/2611.04657](https://arxiv.org/html/2611.04657)  
> 350. You Only Flow Once: Calibrated and Real-Time Radar Pose ... \- arXiv, [https\://arxiv.org/abs/2608.09579](https://arxiv.org/abs/2608.09579)  
> 351. GESTALT: Fast, Generalizable Histopathology Image Synthesis from, [https\://arxiv.org/abs/2611.01141](https://arxiv.org/abs/2611.01141)  
> 352. WHY FLASHATTENTION GRADIENTS BLOW UP LATE IN TRAINING, [https\://openreview.net/pdf?id=LJvGaCWmFh](https://openreview.net/pdf?id=LJvGaCWmFh)  
> 353. Qwen 3.5 to 3.8: Alibaba Open-Weights Guide (2026) \- Codersera, [https\://codersera.com/blog/qwen-3-5-complete-guide-2026/](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)  
> 354. DeepSeek-V3: The 671B MoE Model You Can Run Locally in 2026, [https\://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4](https://dev.to/rams901/deepseek-v3-the-671b-moe-model-you-can-run-locally-in-2026-30o4)  
> 355. DeepSeek R1: Reasoning Model Benchmarks & How to Use, [https\://deepseekai.guide/models/deepseek-r1/](https://deepseekai.guide/models/deepseek-r1/)  
> 356. meta-llama/Llama-4-Maverick-17B-128E-Instruct \- Hugging Face, [https\://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)  
> 357. Qwen/Qwen3-235B-A22B-Instruct-2507 \- Hugging Face, [https\://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507)  
> 358. GLM-4.5 by Z.ai — Specs, Benchmarks, Pricing \| AI/TLDR, [https\://ai-tldr.dev/models/glm-4-5/](https://ai-tldr.dev/models/glm-4-5/)  
> 359. DeepSeek V3.2 Explained: How Data, RL, and Sparse Attention, [https\://kili-technology.com/blog/data-story-deepseek-v3-2](https://kili-technology.com/blog/data-story-deepseek-v3-2)  
> 360. nvidia / nemotron-3-nano-30b-a3b, [https\://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-30b-a3b)  
> 361. Gemma 4 Technical Report \- arXiv, [https\://arxiv.org/html/2607.02770v1](https://arxiv.org/html/2607.02770v1)  
> 362. AI Models database \- Epoch AI, [https\://epoch.ai/data/all\_ai\_models.csv](https://epoch.ai/data/all_ai_models.csv)  
> 363. qwen3-8-27b-2026-en.md \- GitHub Gist, [https\://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad](https://gist.github.com/sing1ee/4864458ec409d10d7accaa5c3a0e31ad)  
> 364. (PDF) What RL on Expert-Built Tasks Teaches Nemotron 3.5 Super, [https\://www\.researchgate.net/publication/418027056\_What\_RL\_on\_Expert-Built\_Tasks\_Teaches\_Nemotron\_35\_Super](https://www.researchgate.net/publication/418027056_What_RL_on_Expert-Built_Tasks_Teaches_Nemotron_35_Super)  
> 365. 2-3x parameter efficiency achieved by Looped Language Models, [https\://note.com/ainest/n/na07f61d4b3f9?hl=en](https://note.com/ainest/n/na07f61d4b3f9?hl=en)  
> 366. Large Language Diffusion Models \- arXiv, [https\://arxiv.org/html/2502.09992v3](https://arxiv.org/html/2502.09992v3)  
> 367. Continuous-Space Diffusion and Flow Language Models: A Survey, [https\://www\.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download\_pub](https://www.preprints.org/frontend/manuscript/08712a3d1efdbe2664ab275bca8a4f0a/download_pub)  
> 368. \[2502.14786\] SigLIP 2: Multilingual Vision-Language Encoders with, [https\://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786)  
> 369. SigLIP 2 review: pricing and verdict (2026) \- ReviewRamble, [https\://www\.reviewramble.com/models/siglip-2](https://www.reviewramble.com/models/siglip-2)  
> 370. V-JEPA 2: Self-Supervised Video Models Enable Understanding, [https\://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985)  
> 371. Paper page \- DINOv3 \- Hugging Face, [https\://huggingface.co/papers/2508.10104](https://huggingface.co/papers/2508.10104)  
> 372. HunyuanVideo: A Systematic Framework For Large Video ... \- alphaXiv, [https\://www\.alphaxiv.org/abs/2412.03603](https://www.alphaxiv.org/abs/2412.03603)  
> 373. Wan 2.2, HunyuanVideo & LTX-2.3 GPU VRAM Requirements, [https\://www\.spheron.network/blog/ai-video-generation-gpu-guide/](https://www.spheron.network/blog/ai-video-generation-gpu-guide/)  
> 374. A Very Big Video Reasoning Suite \- arXiv, [https\://arxiv.org/html/2602.20159v1](https://arxiv.org/html/2602.20159v1)  
> 375. whisper-large-v3.md \- transcribe.cpp \- GitHub, [https\://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/whisper-large-v3.md)  
> 376. Multi-Emotion Modeling for Instruction-Following TTS \- arXiv, [https\://arxiv.org/html/2608.30325v1](https://arxiv.org/html/2608.30325v1)  
> 377. Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/html/2601.15621v1](https://arxiv.org/html/2601.15621v1)  
> 378. Fish Speech \- Fish Audio, [https\://speech.fish.audio/](https://speech.fish.audio/)  
> 379. (PDF) Qwen3-Omni Technical Report \- ResearchGate, [https\://www\.researchgate.net/publication/395725723\_Qwen3-Omni\_Technical\_Report](https://www.researchgate.net/publication/395725723_Qwen3-Omni_Technical_Report)  
> 380. PersonaPlex: Voice and Role Control for Full Duplex Conversational, [https\://www\.alphaxiv.org/abs/2602.06053](https://www.alphaxiv.org/abs/2602.06053)  
> 381. DeepSeek-V3.2-Exp/DeepSeek\_V3\_2.pdf at main ... \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek\_V3\_2.pdf](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)  
> 382. TILELANG: BRIDGE PROGRAMMABILITY AND PERFORMANCE IN, [https\://proceedings.iclr.cc/paper\_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/76fb92288bf90360c527efb0d1c2aba6-Paper-Conference.pdf)  
> 383. DeepSeek-V3/README.md at main \- GitHub, [https\://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README.md)  
> 384. mHC-manifold-constrained-hyper-connections \- GitHub, [https\://github.com/tokenbender/mHC-manifold-constrained-hyper-connections](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections)  
> 385. Releases · fla-org/flash-linear-attention \- GitHub, [https\://github.com/fla-org/flash-linear-attention/releases](https://github.com/fla-org/flash-linear-attention/releases)  
> 386. Mamba-3 public release · state-spaces/mamba3-mimo-187m at, [https\://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e](https://huggingface.co/state-spaces/mamba3-mimo-187m/commit/8fd6e9eb7b795f2e15d7f6353251d0137980c43e)  
> 387. tomg-group-umd/huginn-0125 \- Hugging Face, [https\://huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125)  
> 388. a1600012888/LaCT: Code release for paper "Test-Time ... \- GitHub, [https\://github.com/a1600012888/LaCT](https://github.com/a1600012888/LaCT)  
> 389. Paper page \- SigLIP 2: Multilingual Vision-Language Encoders with, [https\://huggingface.co/papers/2502.14786](https://huggingface.co/papers/2502.14786)  
> 390. Revealing Massive Activations in Diffusion Transformers \- arXiv, [https\://arxiv.org/html/2605.13974v2](https://arxiv.org/html/2605.13974v2)  
> 391. High-Resolution Image Synthesis with Latent Diffusion Models, [https\://github.com/compvis/latent-diffusion](https://github.com/compvis/latent-diffusion)  
> 392. Qwen3-TTS is an open-source series of TTS models ... \- GitHub, [https\://github.com/QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)  
> 393. Steering intonational tunes in text-to-speech synthesis \- arXiv, [https\://arxiv.org/html/2610.27403v1](https://arxiv.org/html/2610.27403v1)  
> 394. Qwen3-omni is a natively end-to-end, omni-modal LLM ... \- GitHub, [https\://github.com/QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)  
> 395. (PDF) Step size self-adaptation for SGD \- ResearchGate, [https\://www\.researchgate.net/publication/350699516\_Step\_size\_self-adaptation\_for\_SGD](https://www.researchgate.net/publication/350699516_Step_size_self-adaptation_for_SGD)  
> 396. Pascal Vincent \- DBLP, [https\://dblp.org/pid/43/861](https://dblp.org/pid/43/861)  
> 397. A Systematic Framework For Large Video Generative Models, [https\://www\.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models](https://www.chapterpal.com/s/3p2aksnp/hunyuanvideo-a-systematic-framework-for-large-video-generative-models)  
> 398. A Survey of Linear Attention: Algorithm, Theory, Application, and, [https\://www\.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177032877.70562626)  
> 399. Titans: Learning to Memorize at Test Time \- NeurIPS 2026, [https\://neurips.cc/virtual/2025/poster/119639](https://neurips.cc/virtual/2025/poster/119639)  
> 400. \[2409.11321\] SOAP: Improving and Stabilizing Shampoo using Adam, [https\://arxiv.org/abs/2409.11321](https://arxiv.org/abs/2409.11321)  
> 401. SOAP: Improving and Stabilizing Shampoo using Adam for, [https\://openreview.net/forum?id=IDxZhXrpNf](https://openreview.net/forum?id=IDxZhXrpNf)  
> 402. tencent/HunyuanVideo-I2V \- Byte Goose AI, [https\://bytegoose.com/models/518](https://bytegoose.com/models/518)  
> 403. LTX-2: Efficient Joint Audio-Visual Foundation Model \| alphaXiv, [https\://www\.alphaxiv.org/abs/2601.03233](https://www.alphaxiv.org/abs/2601.03233)  
> 404. \[PDF\] Large Language Diffusion Models \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4](https://www.semanticscholar.org/paper/Large-Language-Diffusion-Models-Nie-Zhu/0d11a9674b68216b92e08cf7617a93fbd3fb91f4)  
> 405. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for, [https\://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/](https://portkey.ai/blog/smarter-better-faster-longer-a-modern-bidirectional-encoder-for-fast-memory-efficient-and-long-context-finetuning-and-inference-summary-2/)  
> 406. STT Kyutai Operator \- LOPs, [https\://docs.dotsimulate.com/operators/pipelines/stt\_kyutai/](https://docs.dotsimulate.com/operators/pipelines/stt_kyutai/)  
> 407. FunAudioLLM: Voice Understanding and Generation Foundation, [https\://arxiv.org/abs/2407.04051](https://arxiv.org/abs/2407.04051)  
> 408. Voice Understanding and Generation Foundation Models for Natural, [https\://huggingface.co/papers/2407.04051](https://huggingface.co/papers/2407.04051)  
> 409. NeurIPS Poster Jailbreak-AudioBench: In-Depth Evaluation and, [https\://neurips.cc/virtual/2025/poster/121592](https://neurips.cc/virtual/2025/poster/121592)  
> 410. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling, [https\://www\.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528](https://www.semanticscholar.org/paper/CosyVoice-3%3A-Towards-In-the-wild-Speech-Generation-Du-Gao/138a2de840af1726ec5daa51c43e44825b51f528)  
> 411. Zhengyan Zhang \- Google 学术搜索, [https\://scholar.google.com/citations?user=GJ0K8HEAAAAJ\&hl=zh-CN](https://scholar.google.com/citations?user=GJ0K8HEAAAAJ&hl=zh-CN)  
> 412. \[2512.24880\] mHC: Manifold-Constrained Hyper-Connections \- arXiv, [https\://arxiv.org/abs/2512.24880](https://arxiv.org/abs/2512.24880)  
> 413. \[2507.20534\] Kimi K2: Open Agentic Intelligence \- arXiv, [https\://arxiv.org/abs/2507.20534](https://arxiv.org/abs/2507.20534)  
> 414. (PDF) Kimi Linear: An Expressive, Efficient Attention Architecture, [https\://www\.researchgate.net/publication/397088634\_Kimi\_Linear\_An\_Expressive\_Efficient\_Attention\_Architecture](https://www.researchgate.net/publication/397088634_Kimi_Linear_An_Expressive_Efficient_Attention_Architecture)  
> 415. Qwen3 is the large language model series developed by ... \- GitHub, [https\://github.com/qwenLM/qwen3](https://github.com/qwenLM/qwen3)  
> 416. Paper page \- Scaling Latent Reasoning via Looped Language Models, [https\://huggingface.co/papers/2510.25741](https://huggingface.co/papers/2510.25741)  
> 417. Bohong Wu \- Google Scholar, [https\://scholar.google.com/citations?user=iVx8sqAAAAAJ\&hl=en](https://scholar.google.com/citations?user=iVx8sqAAAAAJ&hl=en)  
> 418. RWKV-7 ”Goose” with Expressive Dynamic State Evolution \- arXiv, [https\://arxiv.org/html/2503.14456v2](https://arxiv.org/html/2503.14456v2)  
> 419. \[2502.09992\] Large Language Diffusion Models \- arXiv, [https\://arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992)  
> 420. Revision History for Mercury: Ultra-Fast Language Models, [https\://openreview.net/revisions?id=9pvOtC5Cuj](https://openreview.net/revisions?id=9pvOtC5Cuj)  
> 421. Wan-AI/Wan2.2-TI2V-5B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)  
> 422. Wan: Open and Advanced Large-Scale Video Generative Models, [https\://arxiv.org/abs/2503.20314](https://arxiv.org/abs/2503.20314)  
> 423. Wan-AI/Wan2.2-T2V-A14B \- Hugging Face, [https\://huggingface.co/Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B)  
> 424. \[2511.18870\] HunyuanVideo 1.5 Technical Report \- arXiv, [https\://arxiv.org/abs/2511.18870](https://arxiv.org/abs/2511.18870)  
> 425. Revision History for DINOv3 \- OpenReview, [https\://openreview.net/revisions?id=3osoGC7A6B](https://openreview.net/revisions?id=3osoGC7A6B)  
> 426. Paper page \- Qwen2.5-Omni Technical Report \- Hugging Face, [https\://huggingface.co/papers/2503.20215](https://huggingface.co/papers/2503.20215)  
> 427. \[PDF\] Qwen3-Omni Technical Report \- Semantic Scholar, [https\://www\.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef](https://www.semanticscholar.org/paper/Qwen3-Omni-Technical-Report-Xu-Guo/edfa18a4dd07afe54d18bab5c0dd3e24596ef9ef)  
> 428. Paper page \- LLaMA-Omni2: LLM-based Real-time Spoken Chatbot, [https\://huggingface.co/papers/2505.02625](https://huggingface.co/papers/2505.02625)  
> 429. Qingkai Fang \- Google Scholar, [https\://scholar.google.com/citations?user=n2lRntoAAAAJ\&hl=en](https://scholar.google.com/citations?user=n2lRntoAAAAJ&hl=en)  
> 430. \[2601.15621\] Qwen3-TTS Technical Report \- arXiv, [https\://arxiv.org/abs/2601.15621](https://arxiv.org/abs/2601.15621)  
> 431. KIT's Submission to Cross-Lingual Voice Cloning in IWSLT 2026, [https\://arxiv.org/pdf/2606.07240](https://arxiv.org/pdf/2606.07240)  
> 432. \[2509.14128\] Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and, [https\://arxiv.org/abs/2509.14128](https://arxiv.org/abs/2509.14128)  
> 433. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2606.15007](https://arxiv.org/abs/2606.15007)  
> 434. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba, [https\://arxiv.org/abs/2604.12374](https://arxiv.org/abs/2604.12374)  
> 435. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of ... \- arXiv, [https\://arxiv.org/abs/2610.38095](https://arxiv.org/abs/2610.38095)  
> 436. Build a Reasoning Model (from Scratch) von Sebastian Raschka, [https\://www\.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch](https://www.lehmanns.de/shop/technik/86731182-9781633434677-build-a-reasoning-model-from-scratch)  
> 437. The Basics of AI Essentials \- YouTube, [https\://www\.youtube.com/watch?v=KqkIMU-0aSU](https://www.youtube.com/watch?v=KqkIMU-0aSU)
