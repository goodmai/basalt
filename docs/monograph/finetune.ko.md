# **대규모 신경망 미세 조정(Fine-Tuning) 방법론의 연대기적 진화(2018–2027): 분류 체계, 수학적 메커니즘, 벤치마크 및 프로토콜**

**저자:** Aleksei Boklag · **라이선스:** 본문 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 코드 목록 MIT · 게시처: [basalt](https://github.com/goodmai/basalt), 2026년 12월 3일 · 제2부([모노그래프 1](evo.en.md)의 후속편) · 연습 문제집: 이슈 [#1075](https://github.com/goodmai/basalt/issues/1075) · AI의 도움을 받아 러시아어 원본에서 번역되었으며, [러시아어 버전](finetune.ru.md)이 정본입니다. · 언어: [Русский](finetune.ru.md) · **English** · [Français](finetune.fr.md) · [Español](finetune.es.md) · [中文](finetune.zh.md) · [العربية](finetune.ar.md) · [日本語](finetune.ja.md) · [Bahasa Indonesia](finetune.id.md) · [Kiswahili](finetune.sw.md)

## **서론**

2018년부터 2027년까지 대규모 신경망 미세 조정(fine-tuning)의 진화는 모든 모델 파라미터를 갱신하는 자원 집약적 방식에서 저차원 부분 공간(low-dimensional subspace), 하드웨어 네이티브 4비트 행렬, 그리고 확률적 추론 정책에 대한 정밀 적응으로의 지속적인 전환을 보여준다. 이러한 과정의 핵심 동인은 가속기 VRAM 용량 및 메모리 대역폭의 증가 속도를 앞지른 기반 아키텍처 규모의 기하급수적 성장이었다—GPT-1의 1억 2,000만(120M) 파라미터와 GPT-2의 15억(1.5B) 파라미터에서 GPT-3의 1,750억(175B), 그리고 GPT-4급 모델의 추정치 1조 7,600억(1.76T) 파라미터로 확대되었다(Wang et al., 2025의 서베이 기준). 파라미터 효율적 미세 조정(Parameter-Efficient Fine-Tuning, PEFT) 방법론은 전체 파라미터의 0.01–1% 미만만 학습하면서도 언어, 확산(diffusion), 멀티모달 모델을 특화 작업에 적응시킬 수 있게 했으며, VRAM 요구량을 3–16× 줄이면서 전체 미세 조정(Full Fine-Tuning, FFT)과 동등하거나 이를 능가하는 성능을 빈번히 달성했다.  
단일 분석 보고서 내에서 1,000편이 넘는 개별 논문을 직접 서지학적으로 열거하는 것은 비현실적이므로, 본 연구의 경험적 토대는 2018–2026년의 수천 편 연구를 포괄하는 계량서지학적 단면, 동료 심사 메타 서베이, 그리고 1차 문헌의 종합 위에 구축되었다(2026년 말 기준이며, 검증된 산업적 추세를 2027년까지 외삽함). 언어 모델링 분야의 연간 총 과학 논문 출판량은 2020년 3,050편에서 2025년 96,922편으로 증가했다. LLM 적응과 사실적 정확성(2021–2025)에 관한 한 체계적 문헌 고찰은 IEEE Xplore, arXiv, ACM DL, ScienceDirect, SpringerLink 전반에서 818편의 1차 논문을 색인화했으며, 에너지 효율적 소형 언어 모델(2021–2026)에 대한 계량서지 분석은 2021년 3편에서 2024년 256편, 2025년 735편으로 급증했음을 기록했다. 기초가 된 LoRA 논문(Hu et al., 2021)은 2026년까지 Semantic Scholar에서 26,600회 이상의 인용을 축적했고, QLoRA 논문(Dettmers et al., 2023)은 약 6,500회의 인용을 기록했다(저자들 스스로도 단일 경험적 연구 주기 내에서 1,000개 이상의 모델을 학습시켰다). *Nature Machine Intelligence*(Ding et al., 2023; 1,387회 인용), *arXiv:2403.14608*(Han et al., 2024; 837회 인용), *Artificial Intelligence Review*(Wang et al., 2025; 100개 이상의 방법론), *IEEE TPAMI*(Xu et al., 2026), *TACL*(2026), *Findings of EMNLP*(Ploner & Akbik, 2026)에 실린 주요 분류학적 서베이들은 LoRA 계열의 변형들이 현대 PEFT 방법론 혁신 전체의 약 70%를 차지함을 확인해 준다.  
미세 조정의 전체 역사는 세 차례의 기술적 물결로 나뉜다. 첫 번째 물결(2018–2022)은 파라미터 폭발 문제를 해결하며, 계층별 동결 해제(layer-wise unfreezing)와 플러그인 병목 어댑터(bottleneck adapter)에서 추론 지연 시간이 없는 선형 재매개변수화(LoRA) 및 RLHF/PPO를 통한 인간 선호 정렬(alignment)로 발전했다. 두 번째 물결(2023–2024)은 4비트 양자화(QLoRA), 적응형 랭크 할당(AdaLoRA), 가중치의 크기와 방향 분해(DoRA), 스펙트럼 초기화(PiSSA, OLoRA), 그래디언트 투영(GaLore), 그리고 보상 모델이나 크리틱(critic) 모델의 제거(DPO, ORPO, SimPO, GRPO)를 통해 VRAM 장벽과 전체 미세 조정 대비 최적화 격차를 극복했다. 세 번째 물결(2025–2027)은 무게 중심을 단순 지도 미세 조정(SFT)에서 추론을 위한 검증 가능한 보상 기반 강화 학습(RLVR: DeepSeek-R1, DAPO), 하드웨어 네이티브 4비트 학습(NVFP4, MXFP4), 마이크로 어댑터의 동적 결합(MoE-LoRA, LoRA Soups), KV-캐시 압축 공동 설계(co-design), 그리고 가중치 갱신과 자동화된 프롬프트 진화(DSPy + GEPA)를 결합하는 엄격한 경제적 필터링으로 이동시켰다.

## **미세 조정 접근법의 분류**

2023–2026년의 메타 서베이에서 PEFT의 고전적 3분류(가산적 방법, 선택적 방법, 재매개변수화 방법)는 7개의 기능적 범주로 확장되었으며, 여기에는 그래디언트 메모리 최적화, 양자화 인식 학습(quantization-aware training), 정책 정렬(policy alignment), 그리고 어댑터 결합이 추가로 포함된다.

| 접근법 범주 | 핵심 메커니즘 | 대표 기법 | 학습 가능한 파라미터 비율 | 추론 지연 시간 | 주요 트레이드오프 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **1. 전체 미세 조정 및 그래디언트 투영** | 모든 가중치 $W \in \mathbb{R}^{d \times k}$를 직접 갱신하거나 그래디언트 및 옵티마이저 상태의 저랭크 투영을 통해 갱신 | ULMFiT (2018), GaLore (2024), Q-GaLore (2024), GRASS (2026) | 100% (풀 랭크 갱신) | 없음 | 저랭크 상한선 없는 최대 표현력을 제공하나, 파국적 망각(catastrophic forgetting) 위험이 더 높음 |
| **2. 가산적 방법(모듈 및 소프트 프롬프트)** | 기반 모델을 동결한 상태에서 새로운 순차/병렬 계층("병목") 또는 학습 가능한 연속 접두사(prefix)를 삽입 | Houlsby / Pfeiffer Adapters (2019), Prefix-Tuning (2021), Prompt Tuning (2021), MAM / UniPELT (2022), (IA)³ (2022) | 0.02–6.0% | 20–60% 속도 저하 ((IA)³ 제외) | 모듈성이 높으나, 추론 지연 시간이 증가하고 접두사가 컨텍스트 창을 소비함 |
| **3. 선택적 및 희소 방법** | 기존 가중치의 좁은 부분 집합만 동결 해제하거나 공간 또는 웨이블릿(wavelet) 도메인에서 희소 마스크를 학습 | Diff Pruning (2020), BitFit (2021), FishMask (2021), SHiRA (2024), WaveFT (2026) | 0.01–0.5% | 없음 (가산 후) | 풀 랭크 갱신 형성(WaveFT)이 가능하나, 희소 그래디언트는 하드웨어 벡터화가 더 어려움 |
| **4. 재매개변수화 (LoRA 계열)** | 가중치 갱신 $\Delta W$를 저랭크 행렬들의 곱, 노름(norm) 분해 또는 스펙트럼 기저로 근사 | LoRA (2021), AdaLoRA (2023), VeRA (2023), rsLoRA (2023), DoRA (2024), PiSSA (2024), LoRA+ (2024), HiRA (2025), LR-LoRA (2026) | 0.01–1.5% | 없음 ($W_0 + \Delta W$ 병합 후) | 품질과 속도의 최적 균형; 학습률과 모듈 선택(all-linear)에 높은 민감도를 보임 |
| **5. 양자화 인식 미세 조정 (Q-PEFT / FP4 QAT)** | 기반 모델을 2–4비트로 저장하고 즉석 역양자화(NF4) 또는 네이티브 4비트 행렬 곱셈(NVFP4/MXFP4)을 수행 | QLoRA (2023), LoftQ (2023), QA-LoRA (2023), QDoRA (2024), QPiSSA (2024), IR-QLoRA (2024), QATFactory / NVFP4 (2025–2026) | 0.1–1.5% (또는 QAT에서는 100%) | 없음 (네이티브 FP4 또는 QA-LoRA 사용 시) | 최대 75–79%의 VRAM 절감 효과를 제공하나, 고전적 QLoRA에서는 16비트 어댑터를 4비트 기반 모델에 직접 병합하면 정확도가 손실됨 |
| **6. 선호 정렬 및 RL 사후 학습** | 쌍대 선호(pairwise preferences), 이진 피드백 또는 결정론적 검증기(RLVR)를 통한 정책 최적화 | RLHF/PPO (2022), DPO (2023), GRPO (2024), ORPO (2024), SimPO (2024), RLOO (2024), DAPO (2025), GDPO (2026) | 전체 모델 또는 LoRA ($r = 1$까지 가능) | 없음 | RL은 SFT(암기 경향이 있음)보다 복잡한 추론에 대해 더 잘 일반화되지만, 엔트로피 제어가 필요함 |
| **7. 결합, 병합 및 프롬프트 진화** | 가중치 공간에서의 독립 어댑터 결합(병합), 토큰별 라우팅(MoE-LoRA) 또는 진화적 지시문 컴파일 | TIES-Merging (2023), DARE (2023), LoRA Soups / CAT (2024), HydraLoRA (2024), MoLoRA (2025), DSPy + GEPA (2025–2026) | 0% (병합 / GEPA) 또는 소형 라우터 | 없음에서 최소 수준 | 작업 간 충돌("시소 효과")을 완화하며 소규모 데이터셋에서는 종종 가중치 학습을 대체함 |

이 분류의 실용적 중요성은 신경망 학습의 세 가지 시스템적 병목, 즉 옵티마이저 상태의 메모리 점유량, 역전파 중 기반 가중치와 활성화 값(activation)의 메모리, 그리고 서빙 지연 시간에 의해 결정된다. 2019–2021년 초기 연구에서는 학습 가능한 파라미터 수의 감소가 곧 비례적인 GPU 메모리 절감과 동일시되는 경우가 많았다. 그러나 Lialin et al.(2023)의 대규모 실증 감사와 Zhang et al.(2023)의 활성화 분석은 이 관계가 비선형적임을 보여주었다. 기반 네트워크 가중치의 99.5%가 동결되더라도 어댑터를 통과하는 역전파는 여전히 중간 활성화 값을 저장해야 하며, 동결된 65B 파라미터 기반 모델 자체만 해도 16비트 형식으로 약 130 GB를 차지한다. 먼저 옵티마이저 상태, 다음으로 기반 가중치 저장, 이어서 활성화 값, 마지막으로 추론 품질이라는 이러한 병목들을 순차적으로 제거해 나간 과정이 이 분야 발전의 연대기적 논리 전체를 지배했다.

## **2018–2019: 범용 전이 학습과 최초의 가산적 어댑터**

### **2018: ULMFiT와 안정적인 언어 모델 미세 조정의 탄생**

2018년 이전에는 자연어 처리(NLP)에서의 전이 학습이 주로 네트워크 첫 번째 계층의 정적 단어 임베딩을 전이하는 데 국한되었다. **ULMFiT**(*Universal Language Model Fine-Tuning*, Howard & Ruder, ACL 2018)는 사전 학습된 언어 모델을 파국적 망각 없이 목표 작업에 대해 종단간(end-to-end)으로 안정적으로 미세 조정할 수 있음을 입증했다. 저자들은 3단계 프로토콜(일반 도메인 사전 학습 → 도메인 텍스트 언어 모델 미세 조정 → 분류기 미세 조정)을 정립하고, 이후 표준 실무가 된 세 가지 알고리즘 기법을 도입했다:

> 1. **차별적 미세 조정(Discriminative Fine-Tuning).** 하위 계층은 일반적인 언어학적 특징을 포착하는 반면 상위 계층은 도메인 의미를 인코딩하므로, 파라미터 $\theta$를 기하급수적으로 감소하는 학습률을 가진 계층들 $\{\theta^1, \dots, \theta^L\}$로 분할한다:
>
> $$\theta_t^l = \theta_{t-1}^l - \eta^l \cdot \nabla_{\theta^l} J(\theta), \qquad \eta^{l-1} = \frac{\eta^l}{2.6}$$
>
> 경험적으로 조정된 제수 2.6은 하위 계층의 기초 표현이 훼손되는 것을 방지한다.  
> 2. **기울어진 삼각형 학습률(Slanted Triangular Learning Rates, STLR).** 학습률 $\eta_t$는 먼저 전체 반복의 일정 비율 $\text{cut\_frac}$(일반적으로 총 스텝 $T$의 0.1) 동안 선형적으로 상승한 뒤, 최소 대 최대 비율 $\text{ratio}$(일반적으로 32)에 따라 완만하게 감소한다:
>
> $$\text{cut} = \lfloor T \cdot \text{cut\_frac} \rfloor, \quad p = \begin{cases} t / \text{cut}, & \text{if } t < \text{cut} \\ 1 - \dfrac{t - \text{cut}}{\text{cut} \cdot (\text{cut\_frac}^{-1} - 1)}, & \text{otherwise} \end{cases}, \quad \eta_t = \eta_{\max} \cdot \frac{1 + p \cdot (\text{ratio} - 1)}{\text{ratio}}$$
>
> 이 스케줄은 현대의 웜업 후 감쇠(warmup-plus-decay) 학습률 스케줄의 표준을 확립했다.  
> 3. **점진적 동결 해제(Gradual Unfreezing).** 분류 단계에서는 마지막 계층만 동결 해제한 상태로 학습을 시작하며, 이후 매 에포크마다 하위 계층을 하나씩 추가로 동결 해제한다.

6개의 텍스트 분류 벤치마크 전반에서 ULMFiT는 오류율을 18–24% 감소시켰으며(AG News에서의 23.7% 포함), 단 100개의 레이블이 지정된 예시만으로도 100× 더 큰 데이터셋에서 처음부터 학습한 것과 동등한 품질을 달성했다.

### **2019: Houlsby 가산적 어댑터(병목 어댑터)**

산업계가 트랜스포머(BERT, GPT-2)로 전환함에 따라, 전체 미세 조정은 작업마다 수 기가바이트에 달하는 별도의 가중치 체크포인트를 생성한다는 문제가 드러났다. 2019년 Neil Houlsby와 공저자들(ICML 2019)은 트랜스포머 아키텍처를 위한 최초의 체계적 PEFT 방법론인 **Adapter Tuning**(Houlsby adapters, *AdapterH*)을 발표했다.  
원래의 모든 네트워크 가중치는 동결되며, 자기 어텐션(self-attention)과 FFN 하위 계층 뒤에 병목(bottleneck) 아키텍처와 잔차 연결(residual connection)을 갖춘 소형 모듈이 삽입된다:  

$$h_{\text{out}} = h + f(h W_{\text{down}}) W_{\text{up}}$$

여기서 행렬 $W_{\text{down}} \in \mathbb{R}^{d \times r}$은 은닉 표현 $h \in \mathbb{R}^d$를 차원 $r \ll d$로 압축하고, $f(\cdot)$는 비선형 활성화 함수이며, $W_{\text{up}} \in \mathbb{R}^{r \times d}$는 차원을 복원한다. 어댑터 가중치의 0에 가까운 초기화는 시작 시점에 해당 블록이 거의 항등 사상(identity mapping)처럼 동작하도록 보장한다. 파라미터의 0.1–6%만 학습하면서도 Houlsby 어댑터는 전체 미세 조정과 대등한 성능을 보였다. 더 간결한 변형인 **AdapterP**(Pfeiffer et al., 2020/2021)는 FFN과 LayerNorm 뒤에만 단일 어댑터를 유지했다. 그러나 후속 비교 분석에서는 이 계열의 두 가지 심각한 단점이 드러났다. 모델 규모가 커질수록 AdapterP는 AdapterH에 최대 15%포인트까지 뒤처졌으며, 계층의 순차적 삽입은 추론 지연 시간을 20–60% 증가시켰다.

## **2020: 희소 적응과 낮은 내재 차원 가설**

2020년에는 기존 가중치에 대한 선택적 희소 갱신과 적응 공간 압축에 대한 이론적 정당화라는 두 가지 새로운 방향이 부상했다. **Diff Pruning**(Guo et al., ACL 2020/2021)에서는 갱신된 가중치를 $\theta = \theta_0 + \delta$로 표기하며, 확률적 마스크를 통해 델타 벡터 $\delta$에 $L_0$ 노름에 대한 미분 가능한 근사를 부과한다:

$$\min_{\delta} \; \mathcal{L}(\theta_0 + \delta) + \lambda \|\delta\|_0$$

학습 후 수정되는 파라미터는 약 0.5%에 불과하지만, 학습 자체에는 조밀한 마스크와 전체 차원의 그래디언트(기반 파라미터 수의 최대 200%)를 저장해야 했기 때문에 실용적 채택에는 한계가 있었다. 같은 해 Zhao et al.(EMNLP 2020)은 동결된 언어 모델 위에서 이진 마스크를 학습하여 경쟁력 있는 성능을 입증했다.  
그해의 핵심 이론적 돌파구는 Aghajanyan et al.의 **"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning"**(2020 / ACL 2021)이었다. Fastfood 변환을 통해 전체 가중치 공간 $\mathbb{R}^D$로 투영되는 소형 벡터 $\theta^d \in \mathbb{R}^d$를 최적화함으로써($\theta^D = \theta_0^D + P(\theta^d)$—Intrinsic SAID 방식), 저자들은 내재 차원 $d_{90}$(전체 미세 조정 품질의 90%에 도달하는 데 필요한 최소 자유도)을 측정했다. RoBERTa-base(1억 2,500만 파라미터)의 경우 $d_{90}$은 단 896개 파라미터에 불과했으며(이후 LoRA의 0.3M 대비), 모델의 사전 학습 규모가 클수록 다운스트림 작업에서의 내재 차원은 오히려 더 *낮아진다*는 사실이 밝혀졌다. 이 법칙은 2021년의 개념적 돌파구로 곧바로 이어지는 길을 열었다.

## **2021: LoRA 혁명, 선택적 미세 조정, 그리고 소프트 프롬프트**

### **LoRA (Low-Rank Adaptation, Hu et al.)**

2021년 6월 Microsoft Research의 연구진은 파라미터 효율적 미세 조정의 기준 표준이 된 **LoRA**(ICLR 2022)를 발표했다. 낮은 내재 차원 가설을 트랜스포머의 각 선형 행렬 $W_0 \in \mathbb{R}^{d \times k}$의 *증분* $\Delta W$로 확장하여, LoRA는 $W_0$를 동결하고 갱신량을 $r \ll \min(d, k)$인 두 저랭크 행렬 $B \in \mathbb{R}^{d \times r}$와 $A \in \mathbb{R}^{r \times k}$의 곱으로 표현한다:

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x$$

여기서 $\alpha$는 $r$이 변할 때 갱신 크기를 안정화하는 스케일링 하이퍼파라미터다(종종 16/32로 고정하거나 랭크에 비례하여 $\alpha = 2r$로 설정).  
초기화는 기반 모델과 동일한 상태에서 학습이 시작되도록 설계된다. $A$는 무작위 가우시안 노이즈(또는 Hugging Face PEFT 라이브러리의 Kaiming 균등 분포)로 채워지고 $B$는 엄격히 0으로 채워져, 스텝 0에서 $\Delta W = BA = 0$이 된다. 핵심 공학적 장점은 변환의 선형성이었다. 학습이 끝나면 어댑터는 수학적으로 기반 가중치에 접혀 합쳐진다:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

이를 통해 **추론 오버헤드 0(zero inference overhead)**을 달성하며, 모델은 원본 네트워크와 완전히 동일한 지연 시간으로 실행된다. 최적화 동역학 관점에서 어댑터 행렬에 대한 그래디언트는 다음 형태를 취한다:

$$\nabla_A \mathcal{L} = \frac{\alpha}{r} B^\top (\nabla_W \mathcal{L}), \qquad \nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_W \mathcal{L}) A^\top$$

작은 학습률 $\eta$에 대해 반복당 유효 행렬 변화는 $\Delta W_{t+1} - \Delta W_t \approx -\eta \left(\frac{\alpha}{r}\right)^2 (B_t B_t^\top \nabla_W \mathcal{L} + \nabla_W \mathcal{L} A_t^\top A_t)$로 근사되며, 이는 LoRA가 수학적으로 전체 기반 계층 그래디언트의 암묵적 압축기로 작동함을 의미한다.  
GPT-3 175B에서 LoRA($W_q, W_v$ 투영에 $r = 4$ 적용)를 적용하자 학습 가능한 파라미터가 10,000× 감소했고(470만 개, 기반 모델의 약 0.003–0.01%), 학습 VRAM은 3× 줄었으며(1.2 TB에서 350 GB로), 체크포인트 크기는 350 GB에서 35 MB로 축소되었고(35 TB 대신 354 GB에 100개의 특화 어댑터를 저장 가능), 학습 속도는 약 25% 빨라졌다(V100에서의 처리량이 32.5 tokens/s에서 43.1 tokens/s로 상승). 동시에 MNLI-matched에서 LoRA는 전체 미세 조정의 89.5% 대비 91.7%를 기록했다.

### **2021년의 병행 방향: BitFit, Prefix/Prompt Tuning, Compacter, 그리고 FishMask**

같은 해 가중치의 행렬 분해 없이 적응을 달성하는 대안적 PEFT 갈래들도 등장했다. **BitFit**(Ben-Zaken et al., 2021 / ACL 2022)은 편향(bias) 벡터만 동결 해제해도—파라미터의 약 0.05–0.1%—경쟁력 있는 NLU 결과를 얻을 수 있음을 보였다. **Prefix-Tuning**(Li & Liang, 2021)은 각 어텐션 계층의 키와 값 앞에 학습 가능한 연속 접두사 벡터 $P_K, P_V \in \mathbb{R}^{l_p \times d}$를 붙여—$\text{Attn}(Q, [P_K; K], [P_V; V])$—학습 중 수렴을 안정화하기 위해 보조 MLP 네트워크를 사용했다. **Prompt Tuning**(Lester et al., 2021)은 이 아이디어를 네트워크 입력단에만 배치하는 "소프트 토큰(soft tokens)"(파라미터의 ~0.1%)으로 단순화하여 10B 파라미터 이상에서는 전체 미세 조정과의 격차가 사라짐을 보였으며, **P-Tuning**(Liu et al.)은 LSTM 인코더를 이용한 유연한 프롬프트 배치를 추가했다. 마지막으로 **Compacter**(Karimi Mahabadi et al., 2021)는 초복소 크로네커 곱(hypercomplex Kronecker product)을 통해 어댑터를 파라미터의 0.05–0.07%까지 압축했고, **FishMask**(Sung et al., 2021)는 대각 피셔 정보 행렬(diagonal Fisher information matrix) 근사를 사용하여 가장 중요한 0.01–0.5%의 가중치를 선택적으로 학습시켰다.

## **2022: PEFT의 통합, 활성화 스케일링, 그리고 RLHF의 탄생**

### **PEFT에 대한 통합적 관점, (IA)³, DyLoRA, 그리고 텐서 곱**

2022년 **Towards a Unified View of Parameter-Efficient Transfer Learning**(He et al., ICLR 2022)은 어댑터, Prefix-Tuning, LoRA를 $h \leftarrow h + s \cdot \Delta h$를 통해 은닉 상태를 수정하는 하나의 공통 수학적 정식화로 통합했다. 이는 FFN의 스케일링된 병렬 어댑터와 어텐션의 접두사를 결합한 **MAM Adapter**(파라미터 0.5%) 및 LoRA, 접두사, 어댑터의 게이트 결합을 사용하는 **UniPELT**(Mao et al., ACL 2022; 파라미터 1.0%)와 같은 하이브리드 아키텍처로 이어졌으나, 이후 독립적인 테스트에서는 자원 제약 환경에서의 높은 하이퍼파라미터 민감도가 드러났다.  
이와 동시에 세 가지 주요 대안적 매개변수화 메커니즘이 등장했다. **(IA)³**(*Infused Adapter by Inhibiting and Amplifying Inner Activations*, Liu et al., NeurIPS 2022)는 행렬 어댑터를 학습된 세 벡터 $l_k, l_v, l_{\text{ff}}$를 통한 원소별(element-wise) 활성화 재스케일링으로 대체했다:

$$\text{Attn}(Q, l_k \odot K, l_v \odot V), \qquad \text{FFN}(x) = (l_{\text{ff}} \odot \gamma(x W_1)) W_2$$

단 0.02%의 파라미터만 사용하면서도 (IA)³는 퓨샷(few-shot) PEFT가 인컨텍스트 학습(in-context learning)보다 정확도 면에서 우수하며 추론 비용도 훨씬 저렴함을 입증했다. **DyLoRA**(Valipour et al., 2022)는 확률적 랭크 절단(Nested Dropout과 유사)을 도입하여 재실행 없이 단일 $(A, B)$ 쌍을 랭크 범위 $b \in [1, r_{\max}]$ 전체에 걸쳐 동시에 학습시켰다. 추가적인 대수적 표현력은 **LoHa**(저랭크 인자들의 아다마르 곱)와 **KronA**(크로네커 곱, 파라미터 0.07%)에서 나왔다.

### **InstructGPT와 RLHF/PPO의 부상**

2022년에는 미세 조정의 목적 자체에 근본적인 전환이 일어났다. OpenAI의 **InstructGPT** 연구(Ouyang et al., 2022)는 지도 미세 조정(SFT)만으로는 복잡한 사용자 의도를 따르기에 불충분함을 입증하며, 3단계 **RLHF**(*Reinforcement Learning from Human Feedback*) 파이프라인을 정립했다:

> 1. **지도 미세 조정(SFT):** 전문가 시연 데이터에 대해 학습하여 기반 정책 $\pi_{\text{SFT}}$를 획득한다.  
> 2. **보상 모델(Reward Model) 학습:** 브래들리-테리(Bradley–Terry) 모델 아래 인간이 순위를 매긴 응답 쌍 $(y_w \succ y_l \mid x)$에 대해 $r_\phi(x, y)$를 학습한다:
>
> $$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \right]$$
>  
> 3. **PPO(PPO-ptx)를 통한 정책 최적화:** $\pi_{\text{ref}} = \pi_{\text{SFT}}$로부터의 이탈을 억제하는 KL 페널티(보상 해킹 방지)와 사전 학습 그래디언트의 혼합을 더해 예측 보상을 최대화한다:
>
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Big[ r_\phi(x, y) - \beta \, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big] \Big] + \gamma \, \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}} \big[ \log \pi_\theta(x) \big]$$

그 효과는 극적이었다. 인간 평가자들은 175B 기반 GPT-3보다 정렬된 1.3B InstructGPT 모델의 출력을 선호했다. 그러나 네 개의 거대한 모델(정책 모델, 참조 모델, 보상 모델, 크리틱 모델)을 동시에 메모리에 유지해야 하는 요구사항과 PPO의 불안정성은 2023–2025년에 일련의 단순화 물결을 촉발했다.
## **2023년: 양자화(QLoRA), 적응형 랭크(AdaLoRA), 긴 컨텍스트, DPO 및 어댑터 병합**

오픈 LLaMA 가중치 공개에 이어, 2023년에는 적응형 랭크 예산 할당, 4비트 단일 GPU 학습, 컨텍스트 확장, 크리틱 없는(critic-free) 선호도 정렬, 그리고 어댑터 병합이라는 다섯 가지 전선에서 동시에 돌파구가 마련되었다.

### **AdaLoRA: 적응형 랭크 예산 할당 (Zhang et al., ICLR 2023)**

표준 LoRA는 각 모듈이 적응(adaptation)에 기여하는 정도가 크게 다름에도 불구하고 모든 레이어와 행렬 $(W_q, W_k, W_v, W_o, \text{MLP})$에 동일한 고정 랭크 $r$을 할당한다. **AdaLoRA**(Zhang et al., 2023)는 매 스텝 비용이 큰 정확한 특잇값 분해(SVD)를 수행하지 않으면서도 SVD를 모방하는 형태로 업데이트를 매개변수화한다:

$$W = W_0 + \Delta W = W_0 + P \Lambda Q$$

여기서 $P \in \mathbb{R}^{d_1 \times r}$와 $Q \in \mathbb{R}^{r \times d_2}$는 각각 좌·우 특잇벡터를 나타내고, $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_r)$는 특잇값들의 대각 행렬이다. 직교성은 손실 함수의 페널티 항을 통해 강제된다:

$$\mathcal{R}(P, Q) = \|P^\top P - I\|_F^2 + \|Q Q^\top - I\|_F^2$$

각 삼중항 $(P_{*, i}, \lambda_i, Q_{i, *})$의 중요도는 가중치-그래디언트 곱 $I(\theta) = |\theta \cdot \nabla_\theta \mathcal{L}|$를 통해 점수가 매겨진다. 확률적 잡음(stochastic noise)을 억제하기 위해 지수 평활 민감도 $\bar{I}^{(t)}$와 불확실성 추정치 $U^{(t)}$가 도입된다:

$$\bar{I}^{(t)}(\theta) = \beta_1 \bar{I}^{(t-1)}(\theta) + (1 - \beta_1) I^{(t)}(\theta), \qquad U^{(t)}(\theta) = \beta_2 U^{(t-1)}(\theta) + (1 - \beta_2) \big| I^{(t)}(\theta) - \bar{I}^{(t)}(\theta) \big|$$

그 결과 얻어진 원소 점수 $s(\theta) = \bar{I}^{(t)}(\theta) \cdot U^{(t)}(\theta)$는 삼중항 단위로 집계된다. 더 높은 초기 랭크 $r_{\text{init}}$에서 시작하여, 전역 스케줄러는 "중복된(redundant)" 레이어에서 가장 중요도가 낮은 $\lambda_i$를 점진적으로 0으로 만들고, 그 예산을 핵심 FFN 블록과 상위 어텐션 레이어에 재할당한다. DeBERTaV3-base(GLUE)에서 AdaLoRA(1.27M 파라미터)는 평균 89.46%에 도달해 LoRA(1.33M)의 88.50% 및 전체 미세 조정(full fine-tuning)의 88.25%를 앞섰으며, 0.1% 미만의 파라미터 예산으로 SQuAD 2.0에서 +1.2% F1을 달성했다.

### **QLoRA: 미세 조정의 4비트 대중화 (Dettmers et al., NeurIPS 2023)**

LoRA가 옵티마이저 상태 메모리를 크게 줄이긴 했으나, 기본 모델 자체를 BF16으로 로드하는 것이 여전히 주요 장벽으로 남아 있었다. **QLoRA**(Dettmers et al., 2023년 5월)는 65B 모델 미세 조정에 필요한 VRAM을 780 GB 이상에서 48 GB 미만으로 낮추어, 16비트 학습 품질의 저하 없이 단일 GPU 학습을 가능하게 했다. QLoRA는 세 가지 혁신에 기반한다:

> 1. **4비트 NormalFloat (NF4).** 정규 분포 가중치 $\mathcal{N}(0, \sigma^2)$에 대해 정보 이론적으로 최적인 4비트 데이터 타입이다. 균일한 INT4와 달리, NF4의 16개 양자화 수준은 표준 정규 분포의 분위수(음수 수준 7개, 정확한 0, 그리고 $[-1, 1]$로 정규화된 양수 수준 8개)로부터 구축되어 0 부근에 해상도를 집중시킨다:
>
> $$q_i = \frac{1}{2}\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right)$$
>
> 계산된 16개 NF4 수준: [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0910, 0.0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0].  
> 2. **이중 양자화 (Double Quantization, DQ).** 블록 크기 64의 블록 단위 양자화에서 FP32 스케일링 상수 $c_2^{\text{FP32}}$는 파라미터당 $32 / 64 = 0.500$비트를 소모한다. 이 스케일링 상수 자체를 2차 상수 $c_1^{\text{FP32}}$와 함께 256개 블록 단위의 8비트 FP8로 재양자화하면 오버헤드가 파라미터당 $8/64 + 32/(64 \cdot 256) \approx 0.127$비트로 줄어들며, 이는 파라미터당 0.373비트, 즉 65B 모델 기준 약 3.03 GB의 순 절감 효과를 낸다.  
> 3. **페이징된 옵티마이저 (Paged Optimizers).** CUDA Unified Memory를 사용하여 활성화 스파이크(긴 시퀀스에서의 그래디언트 체크포인팅) 발생 시 AdamW 옵티마이저 상태를 시스템 RAM으로 자동 페이징 아웃하고, 옵티마이저 스텝 시 다시 VRAM으로 복귀시킨다.

순전파 및 역전파 과정에서 가중치는 NF4에서 연산 데이터 타입인 BF16으로 즉석에서 역양자화(dequantize)되며, 가중치 그래디언트는 오직 16비트 어댑터 $L_1, L_2$에 대해서만 계산된다:

$$Y^{\text{BF16}} = X^{\text{BF16}} \, \text{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{FP8}},\, W^{\text{NF4}}\right) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}}$$

LLaMA 7B–65B(Alpaca 및 FLAN v2)의 5-shot MMLU 평균에서 NF4+DQ를 적용한 QLoRA는 53.1%를 기록해 BF16(53.0%) 및 FP4(52.2%)를 상회했으며, 미세 조정된 **Guanaco 65B** 모델은 단일 GPU에서 24시간 만에 Vicuna 벤치마크에서 ChatGPT 품질의 99.3%에 도달했다.  
기존 QLoRA의 중대한 한계로는 16비트 어댑터를 4비트 기본 모델에 직접 병합할 때 발생하는 정확도 손실(병합을 위해 BF16 기본 모델을 다시 로드해야 함)과, 초기 양자화 오차 $W - q_N(W)$로 인한 2비트 모드에서의 발산 문제가 남아 있었다. 2023년 말, 이를 겨냥한 두 가지 해법이 등장했다. **LoftQ**(Li et al., 2023년 10월 / ICLR 2024)는 학습 전에 잔차 양자화와 SVD 어댑터 초기화를 반복적으로 번갈아 수행한다:

$$Q_t = q_N\!\left(W - A_{t-1} B_{t-1}^\top\right), \qquad (A_t, B_t) = \text{SVD}_r(W - Q_t)$$

DeBERTaV3-base의 2비트 NF2 모드에서 LoftQ는 MNLI에서 +8 pp 이상 향상된 성능(87.3–88.0% vs. QLoRA 76.5–79.9%)을 보였고, QLoRA가 발산하던 CoLA에서도 안정적으로 수렴했다(59.1–60.5). 한편 **QA-LoRA**(Xu et al., 2023 / ICLR 2024)는 어댑터 차원을 양자화 그룹에 정렬시켜 FP16으로 되돌아가지 않고도 양자화된 공간에서 직접 가중치 병합을 가능하게 했다.

### **2023년의 기타 주요 혁신: 활성화, 압축, 긴 컨텍스트, DPO 및 병합**

QLoRA와 AdaLoRA와 병행하여, 연구자들은 다른 다섯 가지 구조적 병목 현상을 해결했다. **LoRA-FA (Frozen-A)**(Zhang et al., 2023년 8월)는 *활성화(activation)* 메모리 문제를 다루었다. 무작위로 초기화된 행렬 $A$를 동결하고 $B$만 학습하면 역전파 과정에서 16비트 형식 기준 $8 b s r L$ 바이트를 차지하는 압축 투영 $XA \in \mathbb{R}^{b \times s \times r}$만 저장하면 되므로($\nabla_B \mathcal{L} = (XA)^\top \nabla_Y \mathcal{L}$), LLaMA2-7B의 피크 VRAM을 55.6 GB에서 42.3 GB로 줄였다(최대 1.4× 절감). **VeRA**(Kopiczko et al., 2023년 10월 / ICLR 2024)는 모든 레이어에 걸쳐 공유되는 무작위 행렬 $A$와 $B$(단일 시드로부터 재구성)를 동결하고 두 개의 대각 스케일링 벡터 $d$와 $b$만 학습 가능하게 두었다:

$$h = W_0 x + \Lambda_b B \Lambda_d A x$$

이를 통해 파라미터 수를 $2 L_{\text{tuned}} d_{\text{model}} r$에서 $L_{\text{tuned}}(d_{\text{model}} + r)$로 줄이고 어댑터 파일 크기를 10–100×(수백 킬로바이트 수준) 축소했다. **rsLoRA**(Kalajdzievski, 2023년 11월)는 $\alpha / r$ 인자를 랭크 안정화 승수 $\alpha / \sqrt{r}$로 대체하여 고랭크($r \ge 64$)에서의 그래디언트 소실 문제를 제거했다:

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} (B A) x$$

이로써 어댑터 용량을 효과적으로 상향 확장할 수 있게 되었다.  
컨텍스트 창 확장 문제는 **LongLoRA**(Chen et al., 2023년 9월 / ICLR 2024)가 해결에 나섰다. 이차 시간 $O(n^2)$ 학습 복잡도를 우회하기 위해, 이 방법은 **이동 희소 어텐션(shifted sparse attention, $\text{S}^2\text{-Attn}$)**을 도입했다. 즉, 헤드를 절반으로 나누고 두 번째 절반의 토큰을 그룹 크기의 절반만큼 이동시킨 뒤 그룹 내부에서 국소적으로 어텐션을 계산함으로써(Swin Transformer와 유사) 종단 간(end-to-end) 정보 흐름을 유지한다. 추론 시에는 모델이 표준 전체 어텐션으로 복귀한다(FlashAttention-2와 호환). 특히 저자들은 임베딩(<2% 파라미터)과 정규화 레이어(≤0.004%)의 동결을 해제해야 할 필요성을 밝혀냈다. 65,536 토큰에서 어텐션이 차지하는 FLOPs 비중은 72.2%에서 39.4%로 감소했고, 단일 8×A100 노드에서 LLaMA2-7B의 컨텍스트가 100,000 토큰까지 확장되었다(PG-19 퍼플렉시티 2.48–2.50 vs. 바닐라 LoRA 2.98–3.73).  
정렬(alignment) 분야에서는 **DPO**(*Direct Preference Optimization*, Rafailov et al., 2023년 5월)가 보상 모델과 PPO 루프를 모두 제거함으로써 패러다임 전환을 일으켰다. KL 정규화된 보상 최대화로부터 최적 정책에 대한 닫힌 형식(closed-form) 표현식이 도출된다:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

이를 Bradley–Terry 모델에 대입하면 분배 함수 $Z(x)$가 소거되며, 선호/비선호 쌍 $(y_w, y_l)$에 대한 직접적인 분류 손실 함수가 도출된다:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

집계된 산업계 재현 결과에 따르면, DPO는 약 10× 더 낮은 연산 비용으로 MT-Bench에서 PPO 품질의 0.3점 이내에 근접한다.  
마지막으로, 잡음 간섭이나 부호 충돌 없이 독립적으로 학습된 모델과 어댑터를 병합하기 위해 **TIES-Merging**(Yadav et al., NeurIPS 2023)과 **DARE**(Yu et al., 2023)가 도입되었다. 태스크 벡터 $\tau_t = \theta_t - \theta_{\text{init}}$에 대해 동작하는 TIES-Merging은 세 단계를 거친다: (1) **Trim**—상위 $k\%$만 남기고 크기가 가장 작은 파라미터들을 0으로 만들어 $\hat{\tau}_t$를 얻는 단계; (2) **Elect Sign**—총 크기에 따라 지배적인 부호 $\gamma_m^p = \text{sgn}\!\left(\sum_{t=1}^n \hat{\tau}_t^p\right)$를 선택하는 단계; (3) **Disjoint Merge**—선택된 부호와 일치하는 0이 아닌 $\hat{\tau}_t^p$ 값들만 평균하여 최종 가중치 $\theta_m = \theta_{\text{init}} + \lambda \tau_m$를 구하는 단계이다. **DARE**(*Drop And REscale*)는 먼저 델타 가중치의 일정 비율 $p$를 무작위로 드롭하고 나머지를 $\frac{1}{1-p}$로 재스케일링하여 기댓값을 보존하면서 충돌을 완화한다(**DARE-TIES** 하이브리드는 MergeKit과 PEFT에서 표준이 되었다).

## **2024년: 가중치 분해(DoRA), 스펙트럼 초기화(PiSSA/OLoRA), 그래디언트 투영(GaLore) 및 크리틱 없는 RL**

2024년에는 PEFT와 전체 미세 조정 간의 학습 역학 격차를 해소하고, 수학적 근거에 기반한 초기화를 통해 수렴을 가속하며, 소비자용 GPU에서 풀 랭크(full-rank) 최적화를 가능하게 하고, 비대한 크리틱 모델을 제거하는 것이 핵심 과제가 되었다.

### **DoRA: 크기와 방향으로의 가중치 분해 (Liu et al., ICML 2024 Oral)**

**DoRA**(*Weight-Decomposed Low-Rank Adaptation*, ICML 2024 Oral—채택률 1.5%)에서 NVIDIA Research는 LoRA와 전체 미세 조정 역학 간 괴리의 근본 원인을 규명했다. 가중치 행렬 $W \in \mathbb{R}^{d \times k}$를 크기(magnitude) 벡터 $m \in \mathbb{R}^{1 \times k}$와 방향(directional) 성분 $V \in \mathbb{R}^{d \times k}$로 분해했을 때, 전체 미세 조정에서는 크기와 방향 업데이트가 **음의 상관관계**를 보이는 반면(네트워크가 노름을 급격히 바꾸지 않고도 방향을 미세하게 회전시킬 수 있음), 기존 LoRA에서는 이 둘이 **양의 상관관계**로 묶여 있어 세밀한 튜닝 정확도를 제약한다는 점을 입증했다.  
DoRA는 이 두 자유도를 명시적으로 분리한다:

$$W' = m \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c} = m \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

여기서 $\|\cdot\|_c$는 열(column) 단위 $L_2$ 벡터 노름이며, $m$은 $\|W_0\|_c$로 초기화되어 직접 학습되고(파라미터 약 0.01%만 추가), LoRA는 오직 방향 변화만을 담당한다. 분모 노름을 거치는 역전파 그래프로 인해 메모리가 과부하되는 것을 피하기 위해, $C = \|V'\|_c$는 정확도 손실이 거의 없는 수준에서 그래디언트 그래프에서 분리(gradient detachment)된다. 학습 후에는 $W'$가 단일 행렬로 접혀 들어가 추론 지연 시간이 전혀 발생하지 않는다.  
8개의 상식 추론(commonsense reasoning) 벤치마크 전반에서 DoRA는 LLaMA 패밀리 전체에 걸쳐 LoRA를 능가했다: LLaMA-7B에서 +3.7 pp(78.4% vs. 74.7%), LLaMA-13B에서 +1.0 pp(81.5% vs. 80.5%), LLaMA2-7B에서 +2.1 pp(79.7% vs. 77.6%), LLaMA3-8B에서 +4.4 pp(85.2% vs. 80.8%)를 기록했다. 이러한 이득은 초저랭크(ultra-low rank)에서 특히 두드러져, $r = 4$에서 DoRA는 61.89%의 정확도를 유지해 LoRA의 39.49%를 앞질렀고, $r = 8$에서는 77.96% vs. 40.74%에 도달했다. DoRA를 4비트 기본 모델 양자화와 결합한(**QDoRA**) 방식은 제약된 하드웨어 환경에서 QLoRA를 능가할 수 있게 했다.

### **LoRA+: 학습률 비대칭성 (Hayou et al., ICML 2024)**

무한 너비 이론($\mu\text{P}$, Tensor Programs; Hayou et al., 2024년 2월) 하에서 LoRA를 분석한 결과, $A \in \mathbb{R}^{r \times n}$와 $B \in \mathbb{R}^{n \times r}$의 전치된 형상으로 인해 단일 학습률 $\eta_A = \eta_B$는 넓은 네트워크에서 차선의 특징 학습(feature-learning) 역학을 초래함이 밝혀졌다. $n \to \infty$일 때 $\Theta(1)$의 특징 업데이트를 유지하려면 비대칭적 스케일링이 필요하다:

$$\eta_A = \Theta(n^{-1}), \qquad \eta_B = \Theta(1) \implies \eta_B = \lambda \eta_A, \quad \lambda \gg 1$$

실제 적용에서는 고정 승수 $\lambda > 1$(일반적인 LLM 구성에서 약 16)을 선택하면 추가 메모리나 연산 비용 없이 수렴 속도를 최대 2× 가속하고 정확도를 1–2% 향상시킨다.

### **스펙트럼 초기화 및 대안 기저: PiSSA, OLoRA, EVA, IR-QLoRA 및 FourierFT**

2024년에는 여러 논문들이 동시에 $(A, B)$의 무작위 초기화를 기본 행렬이나 활성화의 구조적 분해로 대체하면 수렴이 극적으로 가속화됨을 보였다. **PiSSA**(*Principal Singular Values and Singular Vectors Adaptation*, Meng et al., NeurIPS 2024)는 $W = U \Sigma V^\top$에 대한 고속 SVD를 수행하여 상위 $r$개의 특잇값 성분을 학습 가능한 행렬 $B$와 $A$에 배치하고 나머지 "꼬리(tail)"를 동결된 잔차 $W^{\text{res}}$에 둔다:

$$W = W^{\text{pri}} + W^{\text{res}}, \qquad B = U_{[:, :r]} \Sigma_{[:r, :r]}^{1/2}, \quad A = \Sigma_{[:r, :r]}^{1/2} V_{[:, :r]}^\top, \quad W^{\text{res}} = W - B A$$

이 방식은 첫 스텝부터 기본 가중치의 주방향(principal directions)을 적응시킨다. 4비트 **QPiSSA** 변형에서는 NF4로 양자화되는 대상이 바로 잔차 $W^{\text{res}}$가 되어 양자화 오차를 평균 19–20%(LLaMA-3-70B key 투영에서는 최대 49%) 줄이며, LLaMA-3-70B GSM8K 정확도를 81.73%(QLoRA)에서 86.05%로 끌어올린다. 이와 밀접한 관련이 있는 **OLoRA**(Büyükakyüz, 2024년 6월)는 SVD를 빠른 세장형(thin) QR 분해 $W = QR$($B = Q_{[:, :r]}$, $A = R_{[:r, :]}$, $W_{\text{res}} = W - sBA$)로 대체하여 최소한의 일회성 초기화 비용으로 그래디언트 조건화(conditioning)를 개선한다.  
2024년 양자화 인식 적응 분야에서는 LoftQ 및 QA-LoRA와 더불어 **IR-QLoRA**(Qin et al., 2024)가 두드러졌는데, 저랭크 어댑터와 함께 엔트로피 및 가중치 분포 통계를 보존함으로써 4비트 양자화 하에서의 정보 손실을 최소화했다. 데이터 의존적 초기화는 **EVA**(Paischer et al., 2024—설명된 분산에 따른 랭크 할당을 동반한 입력 활성화 SVD)와 **CorDA**(Yang et al., 2024—가속 적응 모드 IPM 및 지식 보존 모드 KPM)에 의해 발전되었다. 행렬 곱을 넘어 **FourierFT**(Gao et al., ICML 2024—희소 2D-DFT 계수를 학습하여 LLaMA2-7B에서 33.5M 대신 0.064M 파라미터로 LoRA를 능가)와 **RED**(*Representation Editing*—은닉 벡터의 직접 스케일링 및 이동 $h_2 = l_{\text{scaling}} \odot h_1 + l_{\text{bias}}$)가 비행렬(non-matrix) 기반의 새로운 길을 열었다.

### **GaLore와 Q-GaLore: 그래디언트 투영을 통한 풀 랭크 학습 (Zhao et al., ICML 2024)**

**GaLore**(*Gradient Low-Rank Projection*, Zhao et al., 2024년 3월)는 저랭크 근사를 가중치에서 *그래디언트*로 옮겨, 학습 중 그래디언트 행렬 $G_t = -\nabla_W \phi_t(W_t) \in \mathbb{R}^{m \times n}$ ($m \le n$)가 저랭크가 됨을 보였다. $T$ 스텝마다 그래디언트의 SVD를 통해 직교 투영자 $P_t = U_{[:, :r]} \in \mathbb{R}^{m \times r}$를 계산하고, Adam 모멘트 $(M_t, V_t)$를 콤팩트한 $\mathbb{R}^{r \times n}$ 공간에 유지한 뒤, 결과 스텝을 다시 전체 가중치 공간으로 역투영한다:

$$R_t = P_t^\top G_t, \qquad N_t = \text{AdamUpdate}(R_t), \qquad W_{t+1} = W_t + \eta \alpha \, P_t N_t$$

부분공간 $P_t$가 주기적으로 전환되기 때문에 $W$에 대한 누적 업데이트는 풀 랭크로 유지된다. 가중치와 옵티마이저 상태의 총 메모리는 LoRA의 $(mn + 3mr + 3nr)$ 대비 $(mn + mr + 2nr)$이다. 8비트 Adam 및 레이어별 가중치 업데이트와 결합된 **8-bit GaLore**는 C4 데이터셋에서 LLaMA-7B 사전 학습 VRAM을 58 GB에서 22.0 GB로 줄여(총 메모리 −63.3%, 옵티마이저 메모리 −82.5%), 단일 소비자용 RTX 4090(24 GB)에서 풀 랭크 7B 학습을 수행하며 20B 토큰 기준 약 14.6–15의 검증 퍼플렉시티를 달성했다. 그 양자화 후속작인 **Q-GaLore**(INT4 투영 및 레이어별 랭크 적응)는 단일 RTX 4060 Ti(16 GB)에서 LLaMA-7B를 처음부터(from scratch) 학습시켰다.

### **크리틱 없는 RL과 참조 모델 없는 정렬: GRPO, RLOO, ORPO, SimPO 및 KTO**

2024년에는 비용이 큰 PPO-RLHF 방식으로부터의 구조적 탈피가 두 방향으로 전개되었다. 온라인 RL에서는 **DeepSeekMath**(Shao et al., 2024년 2월)가 **GRPO**(*Group Relative Policy Optimization*)를 도입해 크리틱 모델을 완전히 제거하고 GPU 메모리를 약 40% 절감했다. 각 프롬프트 $q$에 대해 이전 정책 $\pi_{\theta_{\text{old}}}$로부터 보상 $\{r_1, \dots, r_G\}$를 갖는 $G$개의 출력 그룹 $\{o_1, \dots, o_G\}$을 샘플링하며, 응답 $o_i$ 내 모든 토큰의 어드밴티지(advantage)는 그룹 내 표준화로 정의된다:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

GRPO 목적 함수는 PPO의 클리핑된 대리(surrogate) 목적 함수와 샘플링된 토큰에 대한 비음수(nonnegative) 비편향 KL-발산 추정기를 결합한다:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$

여기서 $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$이고 $\mathbb{D}_{\text{KL}} \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$이다. 이와 관련된 **RLOO**(*REINFORCE Leave-One-Out*, Ahmadian et al., 2024)는 나머지 $G-1$개의 그룹 롤아웃에 대한 leave-one-out 베이스라인을 통해 어드밴티지를 추정한다: $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \neq i} r_j$.  
오프라인 정렬에서는 세 가지 새로운 방법이 참조 모델 $\pi_{\text{ref}}$를 저장할 필요성을 없애고 DPO의 길이 편향(length bias)을 완화했다. **ORPO**(Hong et al., EMNLP 2024)는 오즈비(odds ratio) $\text{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$를 통해 SFT와 정렬을 하나의 단일 손실 함수로 융합했다:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left( \log \frac{\text{odds}_\theta(y_w \mid x)}{\text{odds}_\theta(y_l \mid x)} \right)$$

Mistral-ORPO-$\beta$(7B)는 단일 단계만으로 AlpacaEval 2.0에서 12.20%, MT-Bench에서 7.32를 기록했다. **SimPO**(Meng et al., NeurIPS 2024)는 목표 마진 $\gamma > 0$을 갖는 *길이 정규화(length-normalized)* 로그 확률로 암묵적 보상을 정의했다:

$$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
  
Gemma-2-9B-it에서 단 한 번의 SimPO 반복만으로 더 간결한 응답을 생성하면서도 AlpacaEval 2.0의 길이 제어 승률(length-controlled win rate)이 51.1%에서 74.6%로 상승했다. 이와 병행하여 **KTO**(Ethayarajh et al., 2024)는 쌍을 이루지 않은 이진 신호("좋음" / "나쁨")로 학습하기 위해 카너먼-트버스키(Kahneman–Tversky) 전망 이론을 적용했다.

### **스킬 조합: LoRA Soups (CAT)와 MoE-LoRA**

멀티태스크 학습에서의 "시소 효과(seesaw effect)"를 극복하기 위해 2024년에는 모듈형 어댑터 조합이 전면에 부상했다. **LoRA Soups**(Prabhakar et al., 2024년 10월)는 레이어별 학습 가능한 연결 방식인 **CAT**($\Delta W^{(\ell)} = \sum_{i=1}^M \alpha_i^{(\ell)} B_i^{(\ell)} A_i^{(\ell)}$)를 도입했는데, 어댑터를 동결한 상태에서 보정 슬라이스(학습 세트의 5%)에 대해 1 에폭 동안 계수 $\alpha_i^{(\ell)}$를 적합시킴으로써 교차 간섭 $B_i A_j$를 제거한다. 저자들은 실험이 두 스킬의 이진 조합에 국한되었으며 세 가지 프롬프트 형식 강건성 테스트에서는 기존의 데이터 혼합(DATA-MIX)이 여전히 병합 방법들을 앞섰다는 한계를 언급했다. 동적(dynamic) 계열에서는 **MoELoRA**와 **HydraLoRA**(Tian et al., 2024)가 공유 압축 행렬 $A$에 학습 가능한 라우터로 전환되는 다수의 특화된 확장 행렬 $B_i$를 짝지었다.
## **2025년: RLVR 추론(DeepSeek-R1, DAPO), "LoRA Without Regret" 및 프롬프트 진화(GEPA)의 시대**

2025년에는 (주로 학습 데이터셋의 패턴을 암기하는) 모방 기반 SFT에서 추론 능력의 일반화를 이끌어 내는 검증 가능한 보상 기반 강화학습(**RLVR**)으로의 전환이 공고해졌습니다.

### **DeepSeek-R1과 DAPO: 대규모 RL 파인튜닝의 안정화**

2025년 1월에 공개된 **DeepSeek-R1**(arXiv:2501.12948)은 수식 검증, 코드 단위 테스트, 형식 스키마 검증 등 결정론적 검증기(deterministic verifier)와 함께 GRPO를 적용하면 AIME 올림피아드 수학 정확도가 15.6%에서 71.0%로 향상되며, 모델이 중간 결론을 스스로 검증하고 수정하는 능력을 유도한다는 것을 입증했습니다.  
Qwen2.5-32B에 대한 오픈 재현 실험에서 단순 GRPO는 AIME 2024에서 30점의 한계에 부딪힌 반면, DeepSeek-R1-Zero-Qwen-32B는 47점을 기록했습니다. 2025년 3월 ByteDance Seed와 칭화대학교는 **DAPO**(*Decoupled Clip and Dynamic sAmpling Policy Optimization*, Yu et al., 2025)를 발표하며 네 가지 실패 원인을 규명하고 정확한 해결책을 제시했습니다:

> 1. **비대칭 클리핑(Clip-Higher).** 대칭적인 $\varepsilon = 0.2$ 조건에서는 확률이 0.9인 고신뢰도 토큰이 1.08까지 상승할 수 있어 상한에 결코 도달하지 않는 반면, 확률이 0.01인 희귀 탐색 토큰은 0.012에서 잘려 엔트로피 붕괴를 유발합니다. 경계를 $\varepsilon_{\text{low}} = 0.2$와 $\varepsilon_{\text{high}} = 0.28$로 분리하면 생성 엔트로피가 0.4 부근으로 유지되어 탐색의 다양성이 보존됩니다.  
> 2. **동적 샘플링(Dynamic Sampling).** 한 그룹 내 $G$개의 응답이 모두 정답이거나 모두 오답이면 보상 분산이 0($\hat{A}_{i,t} = 0$)이 되어 그래디언트가 소실됩니다. DAPO는 모든 그룹이 비퇴화(non-degeneracy) 조건을 만족할 때까지 배치를 재샘플링합니다:
>
> $$0 < \Big| \{ o_i \mid \texttt{is\_equivalent}(a, o_i) \} \Big| < G$$
>  
> 3. **토큰 수준 손실(Token-Level Loss).** GRPO처럼 각 응답 내부에서 먼저 손실을 평균($\frac{1}{|o_i|}$)한 뒤 그룹 전체로 평균($\frac{1}{G}$)하면, 긴 추론 체인에서 토큰 가중치가 희석되고 오답의 길이가 불필요하게 길어지는 현상을 조장합니다. DAPO는 그룹 내 모든 토큰에 대해 손실을 균일하게 평균하고 KL 페널티를 비활성화합니다:
>
> $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\!\Big( \rho_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\hat{A}_{i,t} \Big) \right]$$
>  
> 4. **소프트 초과 길이 보상 셰이핑(Soft Overlong Reward Shaping).** 길이 상한 $L_{\max}$에서 생성을 강제 절단하고 보상 $-1$을 부여하면 그래디언트 노이즈가 유입됩니다. 이를 완화하기 위해 선형 완충 구간 $L_{\text{cache}}$가 도입됩니다(실험에서는 $L_{\max} = 20\,480$, $L_{\text{cache}} = 4\,096$ 사용):
>
> $$R_{\text{length}}(y) = \begin{cases} 0, & |y| \le L_{\max} - L_{\text{cache}} \\ \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\ -1, & |y| > L_{\max} \end{cases}$$

이 메커니즘들을 순차적으로 활성화하자 Qwen2.5-32B의 AIME 2024 점수가 30점에서 50점으로 상승했으며(DeepSeek-R1-Zero-Qwen-32B의 47점을 절반의 학습 스텝 만에 능가), 다만 분석가들은 원래의 제거 실험(ablation)이 시드 간 분산 추정 없이 단일 벤치마크와 단일 베이스 모델만을 다루었다고 지적합니다. 그럼에도 불구하고 2026년까지 Hugging Face TRL의 `GRPOTrainer`에서 `loss_type="dapo"`가 기본값으로 자리 잡았습니다.

### **"LoRA Without Regret" (Schulman & Thinking Machines Lab, 2025년 9월)**

2024년 "LoRA Learns Less and Forgets Less"(Biderman et al.) 논문은 수학과 코딩 영역에서 LoRA가 전체 파인튜닝(FFT, 10–100배 더 높은 랭크의 섭동을 유발함)에 비해 뒤처진다고 보고했습니다. 그러나 2025년 9월 John Schulman과 Thinking Machines Lab의 **"LoRA Without Regret"**은 포스트 트레이닝 시대에 맞춰 이러한 기존의 통념을 수정했습니다. 수학 벤치마크(MATH, GSM8K)에서 GRPO를 적용한 결과, 심지어 **랭크 $r = 1$ LoRA**조차 전체 파인튜닝과 대등한 성능을 달성했습니다. 독립적인 재현 실험(Orchestra Research 블로그, 2025년 말–2026년 1월)에서도 랭크-1 LoRA는 스텝 50 만에 100%의 형식 준수율과 함께 56% 정확도에 도달한 뒤 52% 부근에서 안정화된 반면, 전체 파인튜닝은 높은 학습률에서 0%로 붕괴하고 낮은 학습률에서도 최고 43.8%에서 33.3%로 성능이 하락했습니다. 핵심 실용 비결은 어텐션 레이어만 적응시키던 방식에서 벗어나 높은 학습률과 함께 **모든 선형 레이어**(`target_modules="all-linear"`, MLP 포함)로 적용 대상을 확장한 것이었습니다. NVIDIA NeMo 엔지니어링 사례 연구에 따르면, 2025년 12월 Mind Lab 팀은 64개의 H800 GPU에서 LoRA 기반 GRPO를 1조(1T) 파라미터 모델까지 확장했습니다.

### **고랭크 어댑터, 시스템 공동 설계 및 프롬프트 진화(GEPA)**

2025년에는 세 가지 추가적인 기술 흐름이 구체화되었습니다. 첫째, 파라미터 비대화 없이 저랭크의 한계를 극복하는 방법들입니다. **HiRA**(Huang et al., ICLR 2025)는 원소별 아다마르 곱(Hadamard product)을 사용해 고랭크 업데이트를 생성하여 LLaMA2-7B에서 DoRA(79.69%) 및 LoRA(77.61%) 대비 81.42%를 기록했고, **RoRA**(2025)는 랭크 $r = 128$까지 그래디언트를 안정화해 LLaMA3-8B를 87.3%까지 끌어올렸으며 가지치기된 Sheared-LLaMA-1.3B에서 LoRA를 +5.7 pp 앞섰습니다. 또한 **ElaLoRA**(Chang et al., 2025)는 가지치기와 동적 랭크 확장을 결합했고, **LoRAM**(NeurIPS 2025 Spotlight)은 PiSSA의 고비용 SVD를 결정론적 이산 사인 변환(DST) 기저로 대체했습니다.  
둘째, 시스템 및 알고리즘 최적화입니다. **LoRAFusion**(2025년 9월)은 LoRA를 위한 파이프라인 병렬화와 커널 융합을 최적화했고, **QRPO**(NeurIPS 2025)는 절대 보상 기반 학습을 해석적 분배 함수 $Z_q(x) = \beta(\exp(1/\beta) - 1)$를 사용하는 오프라인 회귀로 재정식화했으며, **LoRA on the Go (LoGo)**(2025년 11월)는 활성화 노름과 엔트로피를 통해 추가 학습 없이 실시간으로 동적 $\text{top-}k$ 어댑터 선택을 가능하게 했습니다. 셋째, 비파라미터적 적응 분야의 돌파구입니다. **GEPA**(*Genetic-Pareto Reflective Prompt Evolution*, Agrawal et al., 2025 / ICLR 2026)는 실패 추적에 대한 자연어 성찰과 파레토 후보 선택을 결합하여, 다중 홉 태스크(HotpotQA, HoVer, PUPA)에서 최대 35배 적은 롤아웃만으로 GRPO를 6–19 pp(최대 20%) 능가했습니다.

## **2026–2027년: 네이티브 FP4(NVFP4/MXFP4), KV-캐시 공동 설계, 경제성 필터링 및 로컬 파인튜닝**

2026년 말에서 2027년으로 접어들면서, 파인튜닝은 수 표현 포맷, 어텐션 커널, KV-캐시 관리, 프롬프트 컴파일이 함께 설계되는 수직 통합형 하드웨어–소프트웨어 스택으로 성숙했습니다.

### **네이티브 4비트 포맷: NVFP4 vs. MXFP4 및 배포 정렬형 QAT/QAD**

2025–2027년의 결정적인 하드웨어 전환은 QLoRA의 소프트웨어 역양자화(NF4 → BF16)를 NVIDIA Blackwell(B200/B300), NVIDIA Rubin(제조사 사양 기준 NVFP4 학습 최대 35 PFLOPS 및 추론 최대 50 PFLOPS, 대역폭 최대 22 TB/s로 명시되고 초기 물량에 대한 업계 추정치는 ~20 TB/s인 288 GB HBM4 탑재; 2026년 하반기 하이퍼스케일러 출하 시작, 2027년 광범위한 클라우드 임대 제공), 그리고 AMD Instinct MI355X / MI455X(432 GB HBM4)에서의 **네이티브 W4A4 연산**으로 대체한 것이었습니다.  
두 산업 표준 포맷 모두 개별 원소를 4비트 E2M1(부호 1비트, 지수 2비트, 가수 1비트—정확히 16개 수준 $V_{\text{E2M1}} = \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$)로 인코딩하며, 블록 단위 스케일링 세분도에서 차이를 보입니다:

> * **NVFP4 (NVIDIA):** 가중치 16개당 8비트 E4M3 스케일 1개와 전역 FP32 스케일을 사용하는 2단계 방식으로, $Q_{\text{NVFP4}}(W) \to (C_{\text{E2M1}}, s_{\text{E4M3}}^{(16)}, s_{\text{FP32}})$ 형태이며 가중치당 유효 비트 수는 4 + 8/16 = 4.50비트입니다. 제조사 벤치마크(B300 기반 NVIDIA Transformer Engine, 5B 모델 형상)에 따르면 NVFP4는 BF16 대비 전체 학습 스텝 속도를 2.03배(순수 GEMM 곱셈은 3.55배) 향상시킵니다.  
> * **MXFP4 (Open Compute Project / AMD / OpenAI):** 가중치 32개 블록당 단일 단계의 2의 거듭제곱 E8M0 스케일($\hat{W}_i = 2^{p_b} \cdot C_i$)을 사용하며, 가중치당 4 + 8/32 = 4.25비트입니다. MXFP4는 OpenAI의 오픈 MoE 모델 gpt-oss-120b(총 117B, 활성 5.1B)의 전문가를 80 GB VRAM에 적재할 수 있도록 양자화하는 데 사용된 포맷입니다. AMD의 MLPerf Training v6.1 제출(MI355X, ALTO 레시피 및 FlyDSL 커널)에서는 동결된 베이스 가중치를 로드 시점에 한 번 MXFP4로 양자화하는 한편 LoRA 분기는 **GEMM 커널 에필로그** 내부에서 직접 실행하여 중간 HBM 쓰기를 제거하고, Llama 3.1 8B 학습 속도를 1.19배(86.84분에서 72.94분으로) 높였습니다.

4비트 가중치와 활성화를 배포할 때 발생하는 정확도 저하를 메우기 위해 2026년에 **배포 정렬형 QAT/QAD/QARL**(**QATFactory** 프레임워크, 2026)이 등장했습니다. 대상 NVFP4/MXFP4/`Q4_K` 연산을 에뮬레이션함으로써 네이티브 FP4 텐서 코어가 없는 H100에서도 양자화 인식 증류(QAD)와 강화학습(QARL)이 가능해졌으며, vLLM, SGLang, llama.cpp로의 직접 내보내기도 지원됩니다. Qwen3.5-9B에서 QAD는 평균 정확도를 NVFP4 기준 65.4%(최고 PTQ)에서 68.9%로, MXFP4 기준 56.4%에서 66.0%로 끌어올렸으며, NVFP4 QARL은 BF16 RL 후 PTQ를 적용한 방식 대비 +2.7 pp의 정확도 향상과 1.23배의 속도 향상을 달성했습니다(다만 저자들은 랭크-16 LoRA가 메모리를 2.9배 절감함에도 불구하고 전체 파라미터 QAD와의 격차를 완전히 좁히지는 못한다고 언급했습니다). 양자화 오차를 줄이는 측면에서는 **FlipQuant**(2026)가 NVFP4와 BF16 간의 퍼플렉시티 격차를 42.5% 해소하여 FourOverSix의 13.3%를 크게 상회했습니다.

### **표현력이 강화된 PEFT의 새로운 물결과 2026년 학계의 논쟁**

2026년의 연구들은 저랭크 제약 자체를 적극적으로 재검토했습니다. **WaveFT**와 **SHiRA**(ICLR 2026)는 업데이트의 웨이블릿 도메인($\Delta W = \mathcal{W}^{-1}(C)$)에서 $p$개의 무작위 좌표로 이루어진 희소 집합을 학습하며, 다음과 같은 증명된 점근적 보조정리에 기반합니다: $c_n \to \infty$일 때 $p = n(\ln n + c_n)$개의 0이 아닌 원소를 갖는 무작위 희소 $n \times n$ 행렬은 1에 수렴하는 확률로 **풀 랭크(full rank)**를 가지며, 가산(addition) 후 추론 지연 시간은 0입니다. **LR-LoRA**(2026)는 이동된 싱크(shifted-sinc) 기저 위의 학습 가능한 비선형성 $\phi(BA)$를 곱 $BA$에 직접 적용하여(스텝당 오버헤드는 0.5–1.0%에 불과하며 병합 후 추론 시에는 0%), LLaMA3-8B (170k)에서 ElaLoRA(87.05%), AdaLoRA(85.88%), LoRA(85.24%)를 앞서는 88.22%를 달성했습니다. *Findings of EMNLP 2026* 서베이(Ploner & Akbik)는 가변 랭크 기법들을 네 가지 범주(성장, 가지치기, 재할당, 사전 할당)로 통합했고, **GDPO**(2026년 1월)는 안정적인 다목적 RL을 위해 이질적 보상의 분리 정규화를 도입했습니다.  
이러한 복잡성 경쟁에 대한 중요한 균형추 역할을 한 것이 2026년 5월의 비평 논문 **"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning"**이었습니다. 저자들은 LoRA가 학습률에 극도로 민감하다는 점을 입증하며, 신중한 하이퍼파라미터 튜닝만 거치면 기본 LoRA가 대부분의 최신 변형들과 동등하거나 이를 능가함을 보였습니다. IJSRT(2026) 리뷰 역시 벤치마크 표준화가 논문 출판 속도를 따라가지 못하고 있다고 지적했습니다. 2027년을 향한 냉철한 실무적 결론은 명확합니다. 잘 튜닝된 all-linear LoRA/DoRA가 여전히 기준선이며, 특수 변형 기법들은 검증 성능의 정체(plateau)가 경험적으로 확인된 경우에만 투입해야 합니다.

### **초장문 컨텍스트, KV-캐시 공동 설계 및 경제성 필터링(2026–2027)**

100K–1M 토큰 컨텍스트 환경에서는 활성화 메모리와 KV-캐시가 지배적인 제약 조건이 되었습니다. 업계 보고에 따르면, FP8 RL을 포함한 Unsloth의 2026년 3월 릴리스는 단일 H100(80 GB)에서 Qwen3-8B의 110K 컨텍스트 GRPO 학습과 단일 B200(192 GB)에서 gpt-oss의 최대 380K 토큰 QLoRA 학습을 가능하게 했습니다. PEFT와 KV-캐시 압축(KVzip, ChunkKV, DynSplit-KV)의 교차점에서는 하이브리드 아키텍처가 등장했습니다. **PatchKV**(2026)는 프리필 단계에서 MLP 가중치에 해석적 문맥 패치를 적용해 공격적인 KV-캐시 압축으로 인한 손실을 보완하며(SCBench에서 최대 170K 토큰까지 검증됨), **Multi-LoRA Shared-A KV Caching**(2026)은 서로 다른 어댑터를 사용하는 멀티 에이전트 시스템이 공유 압축 행렬 $A$를 통해 단일 KV 캐시를 공유할 수 있게 하며, SGLang(2026년 1분기 로드맵) 및 FastLibra 같은 엔진은 (MoE 레이어를 포함한) LoRA 어댑터 스와핑과 KV-캐시 블록 관리를 통합했습니다.  
이와 병행하여 PEFT 활용 사례는 가혹한 경제성 필터링을 거쳤습니다. 업계는 LoRA를 통해 새로운 사실을 가중치에 주입하는 방식에서 대체로 벗어나 RAG와 에이전트 도구를 선호하게 되었습니다(48건의 반사실적 편집 실험에서 즉시 재색인 기능을 갖춘 RAG는 95.8%, 도구를 사용하는 에이전트는 91.7%의 정확도를 기록했습니다). 그럼에도 2026년의 두 독립적인 데이터셋은 프롬프트 진화와 가중치 파인튜닝 사이의 정확한 경계를 획정합니다:

> * **소형 모델(Qwen3 0.6B–4B) 기반의 좁은 태스크:** 17개 태스크에 대한 통제 벤치마크(OpenReview, 2026)에서 인컨텍스트 학습(ICL)은 25–50개 예시에서 포화되는 반면, 약 50개 이상의 레이블된 예시가 주어지면 병합된 LoRA가 정확도와 총소유비용($C_{\text{total}}(Q) = C_{\text{setup}} + Q \cdot c_{\text{query}}$) 모두에서 ICL과 (사고의 사슬을 쓰지 않는) GEPA를 모두 능가하며 텍스트 편집 및 PII 마스킹에서 최대 +66.6 pp의 향상을 거두었습니다. 마찬가지로 폐쇄형 분류기에 대한 Highlighter.ai(2025)의 업계 연구에서도 파인튜닝된 Qwen2.5-7B가 88% 정확도에 도달해 프롬프팅만 적용한 프런티어 모델의 31%를 앞섰습니다.  
> * **다단계 에이전트 태스크 및 중간 규모 트래픽:** 업계 추정치(LLM-Stats, 2026)에 따르면 제공업체의 프리픽스 캐싱 도입으로 맞춤형 파인튜닝의 손익분기점 임계치가 일일 10,000건에서 50,000–100,000건 요청으로 상향 이동했습니다. 그 결과 2026–2027년의 표준은 하이브리드 **BetterTogether** 캐스케이드로 자리 잡았습니다: 선언적 DSPy 시그니처 → GEPA/MIPROv2 프롬프트 진화(또는 선형 성찰 NPO) → 프리픽스 캐싱 → 소형 모델(3B–14B)로의 증류/SFT → RLVR(GRPO/DAPO) → 업데이트된 가중치 위에서의 프롬프트 재최적화(+2–5 pp 추가 향상; 한편 이산-연속 결합 최적화 방식인 **MetaTuner 2026**은 단계별 BetterTogether보다 추가로 10–17% 더 우수한 성능을 보임). NVIDIA NeMo 사례 연구도 이러한 경제성을 입증합니다: CodeRabbit(2026년 8월)은 랭크-8 LoRA SFT + GRPO로 코드 리뷰 라우터를 3시간 미만, \$100 이하 비용으로 학습시켜(추론 비용을 절반으로 줄이면서 일치율을 75.8%에서 80.7%로 상승), Atlassian(2026년 11월)은 Nemotron 3 Nano 4B를 파인튜닝(1×H200에서 5시간 동안 SFT+DPO 수행)해 모더레이션 F1 점수를 0.66에서 0.81로 높이고 지연 시간을 740 ms에서 350 ms로 단축했습니다.

### **온디바이스 및 연합(Federated) PEFT**

2026년 외장 소비자용 GPU의 가파른 소매가 급등(2026년 10월 하드웨어 리뷰에 따르면 권장소비자가격 \$1,999인 RTX 5090이 미국에서 \$4,300부터 판매됨)은 로컬 파인튜닝이 **통합 메모리(unified-memory)** 시스템으로 이동하는 흐름을 가속화했습니다: M5 Ultra 기반 Apple Mac Studio(1.2 TB/s 대역폭의 최대 512 GB), NVIDIA DGX Spark, 그리고 Ryzen AI Max+ 395 미니 PC(각각 273 및 256 GB/s 대역폭의 128 GB). **Apple MLX**(`mlx_lm.lora`)는 4비트 체크포인트에 대한 LoRA, DoRA 및 자동 QLoRA를 네이티브로 지원하여 데이터를 외부 클라우드로 전송하지 않고도 개인화된 어댑터를 로컬에서 학습할 수 있게 합니다. 분산 및 임상 환경에서는 이러한 흐름이 연합 PEFT 프로토콜인 **Per-FedLoRA**(태스크 간 이질성 하에서의 계층적 표현 분리)와 **FedMed-LoRA**(프라이버시 보존형 의료 적응을 위한 이중 LoRA 분기)로 보완됩니다.
## **부록 A: 요약 벤치마크 표**

아래는 주요 학술 논문 및 재현 비교(2021–2026)에서 수집한 검증된 실증 수치입니다. 대시("—")는 원본 표 프로토콜에 해당 지표가 없음을 나타냅니다.

### **표 A1. 자연어 이해(GLUE): DeBERTaV3-base 및 RoBERTa-base**

*출처: DeBERTaV3-base에서의 AdaLoRA / IncreLoRA / PRILoRA / PiSSA 프로토콜(3–5회 실행 평균); RoBERTa-base에서의 GaLore 대 LoRA 비교. CoLA는 Matthews 상관계수를, STS-B는 Pearson/Spearman 상관계수를 보고하며, 그 외 모든 태스크는 정확도(%)를 보고합니다.*

| 기반 모델 | 기법 | 파라미터 / 메모리 | MNLI | SST-2 | CoLA | QQP | QNLI | RTE | MRPC | STS-B | 평균 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **DeBERTaV3-base** | 전체 미세조정 | 184M | 89.90 | 95.63 | 69.19 | 92.40 | 94.03 | 83.75 | 89.46 | 91.60 | **88.25** |
| **DeBERTaV3-base** | HAdapter (Houlsby) | 1.22M | 90.13 | 95.53 | 68.64 | 91.91 | 94.11 | 84.48 | 89.95 | 91.48 | **88.28** |
| **DeBERTaV3-base** | PAdapter (Pfeiffer) | 1.18M | 90.33 | 95.61 | 68.77 | 92.04 | 94.29 | 85.20 | 89.46 | 91.54 | **88.41** |
| **DeBERTaV3-base** | LoRA ($r = 8$) | 1.33M | 90.65 | 94.95 | 69.82 | 91.99 | 93.87 | 85.20 | 89.95 | 91.60 | **88.50** |
| **DeBERTaV3-base** | AdaLoRA | 1.27M | 90.76 | 96.10 | 71.45 | 92.23 | 94.55 | 88.09 | 90.69 | 91.84 | **89.46** |
| **DeBERTaV3-base** | IncreLoRA | 1.33M | 90.93 | 96.21 | 71.82 | 92.25 | 94.45 | 88.21 | 91.01 | 91.93 | **89.61** |
| **DeBERTaV3-base** | PiSSA | 유사 수준 | — | — | — | — | — | — | — | — | **89.83** |
| **DeBERTaV3-base** | PRILoRA | 1.33M | 90.75 | 96.21 | 72.79 | 92.45 | 94.44 | 89.05 | 92.49 | 91.92 | **90.01** |
| **RoBERTa-base** | 전체 미세조정 | 747M (메모리) | 87.18 | 94.57 | 62.24 | 92.28 | 92.33 | 79.42 | 91.30 | 90.92 | **86.28** |
| **RoBERTa-base** | LoRA ($r = 4$) | 257M (메모리) | 86.82 | 92.89 | 61.38 | 91.29 | 92.18 | 78.70 | 91.07 | 90.57 | **85.61** |
| **RoBERTa-base** | GaLore ($r = 4$) | 253M (메모리) | 87.00 | 94.04 | 60.35 | 91.06 | 92.24 | 79.42 | 92.25 | 90.73 | **85.89** |
| **RoBERTa-base** | LoRA ($r = 8$) | 264M (메모리) | 86.94 | 93.46 | 61.83 | 91.22 | 92.25 | 79.06 | 91.90 | 90.80 | **85.93** |
| **RoBERTa-base** | GaLore ($r = 8$) | 257M (메모리) | 87.17 | 94.38 | 60.06 | 91.11 | 92.20 | 79.78 | 92.01 | 90.82 | **85.94** |

### **표 A2. GPT-3 175B 규모, QLoRA(4-bit) 및 극단적 2-bit 양자화(LoftQ)**

*출처: GPT-3 175B; QLoRA 5-shot MMLU(Alpaca 및 FLAN v2에서의 LLaMA 7B–65B 평균); DeBERTaV3-base에서의 2-bit NF2 LoftQ 대 QLoRA.*

| 실험 및 모델 | 기법 | 학습 가능 파라미터 / 비트 폭 | 주요 지표 1 | 주요 지표 2 | 주요 지표 3 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **GPT-3 175B** (WikiSQL / MNLI-m) | 전체 미세조정 | 175B (100%) | WikiSQL: 73.8% | MNLI-m: 89.5% | VRAM: 1.2 TB |
| **GPT-3 175B** (WikiSQL / MNLI-m) | BitFit | 14.2M | WikiSQL: 71.3% | MNLI-m: — | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | PreEmbed / PreLayer | 3.2M / 20.2M | WikiSQL: 63.1% / 70.1% | MNLI-m: 88.6% / 89.5% | — |
| **GPT-3 175B** (WikiSQL / MNLI-m) | AdapterH (Houlsby) | 40.1M | WikiSQL: 73.2% | MNLI-m: 91.5% | +추론 지연 시간 |
| **GPT-3 175B** (WikiSQL / MNLI-m) | **LoRA** | **4.7M (0.003%)** | **WikiSQL: 73.4%** | **MNLI-m: 91.7%** | **VRAM: 350 GB (35 MB 체크포인트)** |
| **LLaMA 7B–65B** (평균 MMLU) | LoRA (BF16 기반) | 16-bit 기반 | 5-shot MMLU: 53.0% | 65B VRAM: >780 GB (FFT) | — |
| **LLaMA 7B–65B** (평균 MMLU) | QLoRA (FP4 기반) | 4-bit FP4 | 5-shot MMLU: 52.2% | — | — |
| **LLaMA 7B–65B** (평균 MMLU) | **QLoRA (NF4 + DQ)** | **가중치당 4.127 bits** | **5-shot MMLU: 53.1%** | **65B VRAM: <48 GB** | **Guanaco 65B: ChatGPT의 99.3%** |
| **DeBERTaV3-base** (2-bit NF2) | 전체 미세조정 | 16-bit (100%) | MNLI-m/mm: 90.5/90.6 | CoLA: 69.2 | SQuAD F1: 92.8 |
| **DeBERTaV3-base** (2-bit NF2) | QLoRA ($r = 16 / r = 32$) | 2-bit NF2 | MNLI-m: 76.5 / 79.9 | CoLA: 발산 (N.A.) | SQuAD F1: 77.6 / 80.2 |
| **DeBERTaV3-base** (2-bit NF2) | **LoftQ ($r = 16 / r = 32$)** | **2-bit NF2 + SVD** | **MNLI-m: 87.3 / 88.0** | **CoLA: 59.1 / 60.5** | **SQuAD F1: 91.2 / 91.6** |

### **표 A3. LLaMA 계열에서의 상식 추론 벤치마크(8개 데이터셋)**

*출처: DoRA, RoRA의 통합 170K 상식 추론 프로토콜 및 SeMi-LoRA(IJCAI 2026)의 확장 LLaMA2-7B 비교.*

| 모델 | 기법 | 파라미터 | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | 평균 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **ChatGPT** (기준) | — | — | 73.1 | 85.4 | 68.5 | 78.5 | 66.1 | 89.8 | 79.9 | 74.8 | **77.0** |
| **LLaMA-7B** | Prefix | 0.11% | 64.3 | 76.8 | 73.9 | 42.1 | 72.1 | 72.9 | 54.0 | 60.6 | **64.6** |
| **LLaMA-7B** | Series Adapter | 0.99% | 63.0 | 79.2 | 76.3 | 67.9 | 75.7 | 74.5 | 57.1 | 72.4 | **70.8** |
| **LLaMA-7B** | Parallel Adapter | 3.54% | 67.9 | 76.4 | 78.8 | 69.8 | 78.9 | 73.7 | 57.3 | 75.2 | **72.2** |
| **LLaMA-7B** | LoRA | 0.83% | 68.9 | 80.7 | 77.4 | 78.1 | 78.8 | 77.8 | 61.3 | 74.8 | **74.7** |
| **LLaMA-7B** | DoRA | 0.84% | 69.7 | 83.4 | 78.6 | 87.2 | 81.0 | 81.9 | 66.2 | 79.2 | **78.4** |
| **LLaMA-7B** | RoRA | 0.83% | 70.8 | 82.3 | 86.9 | 87.7 | 82.8 | 82.9 | 78.6 | 78.6 | **81.3** |
| **LLaMA-13B** | LoRA | 0.67% | 72.1 | 83.5 | 80.5 | 90.5 | 83.7 | 82.8 | 68.3 | 82.4 | **80.5** |
| **LLaMA-13B** | DoRA | 0.68% | 72.4 | 84.9 | 81.5 | 92.4 | 84.2 | 84.2 | 69.6 | 82.8 | **81.5** |
| **LLaMA-13B** | RoRA | 0.67% | 72.8 | 86.3 | 82.1 | 95.2 | 86.3 | 88.4 | 77.3 | 87.6 | **84.5** |
| **LLaMA2-7B** | VeRA ($r = 1024$) | 1M | 59.0 | 78.0 | 76.7 | 48.5 | 76.9 | 77.1 | 59.6 | 72.8 | **68.6** |
| **LLaMA2-7B** | LoRA ($r = 32$) | 56M (0.83%) | 69.8 | 79.9 | 79.5 | 83.6 | 82.6 | 79.8 | 64.7 | 81.0 | **77.6** |
| **LLaMA2-7B** | MELoRA (32×8) | 56M | 71.9 | 83.0 | 76.1 | 88.4 | 82.7 | 84.5 | 70.5 | 79.2 | **79.5** |
| **LLaMA2-7B** | SeMi-LoRA (8×4) | 14M | 67.8 | 81.2 | 77.8 | 86.6 | 84.1 | 86.1 | 71.8 | 81.2 | **79.6** |
| **LLaMA2-7B** | DoRA ($r = 32$) | 57M (0.84%) | 71.8 | 83.7 | 76.0 | 89.1 | 82.6 | 83.7 | 68.2 | 82.4 | **79.7** |
| **LLaMA2-7B** | HiRA ($r = 32$) | 56M | 71.2 | 83.4 | 79.5 | 88.1 | 84.0 | 86.7 | 73.8 | 84.6 | **81.4** |
| **LLaMA2-7B** | RoRA | 0.84% | 75.4 | 87.3 | 79.5 | 92.7 | 86.1 | 87.4 | 71.7 | 85.3 | **83.2** |
| **LLaMA3-8B** | LoRA | 0.70% | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | **80.8** |
| **LLaMA3-8B** | DoRA | 0.71% | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | **85.2** |
| **LLaMA3-8B** | RoRA | 0.71% | 76.6 | 91.7 | 82.2 | 97.4 | 87.6 | 92.5 | 82.3 | 87.8 | **87.3** |

### **표 A4. 2024–2026 벤치마크: 수학(GSM8K / AIME 2024), 비선형 어댑터(LR-LoRA) 및 네이티브 4-bit(NVFP4 / MXFP4)**

*출처: PiSSA / QPiSSA; LR-LoRA; DAPO; QATFactory (NVFP4 / MXFP4).*

| 범주 및 모델 | 비교 기법 | 주요 결과 (정확도, %) |
| :---- | :---- | :---- |
| **수학 GSM8K (LLaMA-3-70B, 4-bit)** | QLoRA 대 **QPiSSA** | QLoRA: **81.73%** → QPiSSA: **86.05%** (+4.32 pp, 양자화 오차 −20%) |
| **수학 GSM8K (Gemma-7B, BF16)** | LoRA 대 **PiSSA** | LoRA: **74.53%** → PiSSA: **77.78%** (+3.25 pp) |
| **수학 GSM8K (LLaMA-2-7B, 4-bit PiSSA 비교)** | QLoRA 대 LoftQ 대 **PiSSA** | QLoRA: **39.80%**, LoftQ: **40.71%**, PiSSA: **49.13%** |
| **올림피아드 수학 AIME 2024 (Qwen2.5-32B)** | 단순 GRPO 대 **DAPO** 대 R1-Zero | GRPO: **30%**, +Filter: **36%**, +Clip-Higher: **38%**, +SoftLen: **41%**, +TokenLoss: **42%**, **전체 DAPO: 50%** (DeepSeek-R1-Zero 기준: **47%**) |
| **랭크 학습 (LLaMA3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **77.14 / 81.65**, LoRA: **83.09 / 85.24**, AdaLoRA: **83.50 / 85.88**, ElaLoRA: **84.55 / 87.05**, **LR-LoRA: 85.99 / 88.22** |
| **랭크 학습 (Phi-3-8B, 15K / 170K)** | VeRA / LoRA / AdaLoRA / ElaLoRA / **LR-LoRA** | VeRA: **78.63 / 81.40**, LoRA: **80.34 / 84.96**, AdaLoRA: **81.45 / 85.35**, ElaLoRA: **82.55 / 86.20**, **LR-LoRA: 83.90 / 87.30** |
| **네이티브 4-bit NVFP4 (Qwen3.5-9B, 평균 벤치마크)** | 최고 성능 PTQ 대 **QAD (QATFactory)** | PTQ NVFP4: **65.4%** → QAD NVFP4: **68.9%** (+3.5 pp) |
| **네이티브 4-bit MXFP4 (Qwen3.5-9B, 평균 벤치마크)** | 최고 성능 PTQ 대 **QAD (QATFactory)** | PTQ MXFP4: **56.4%** → QAD MXFP4: **66.0%** (+9.6 pp) |

### **표 A5. 메모리 사용량(VRAM) 및 연산 효율**

*출처: 정적 VRAM 계산(가중치 + 그래디언트 + 혼합 정밀도 AdamW 상태); LLaMA-7B GaLore; LongLoRA; B300에서의 NVIDIA Transformer Engine 벤더 벤치마크; AMD MLPerf Training v6.1 제출 결과(MI355X).*

| 구성 및 규모 | 기법 | 메모리 (VRAM) | 속도 / 가속비 | 비고 |
| :---- | :---- | :---- | :---- | :---- |
| **7B 모델** (정적 메모리, 활성화 제외) | 전체 FT / LoRA / QLoRA (NF4+DQ) | **112.0 / 14.7 / 4.3 GB** | — | 활성화 포함 시 QLoRA 8B는 10–12 GB (RTX 3090/4090)에 수용 가능 |
| **70B 모델** (정적 메모리, 활성화 제외) | 전체 FT / LoRA / QLoRA (NF4+DQ) | **1120.0 / 146.7 / 42.8 GB** | — | 1× A100/H100 80 GB 또는 1× 48 GB (65B)에 수용 가능 |
| **LLaMA-7B 사전학습 C4** (배치 256 토큰) | BF16 AdamW / 8-bit Adam / *8-bit GaLore* | **58.0 / 46.5 / 22.0 GB** | 1× RTX 4090에서 풀 랭크 | 전체 VRAM −63.3% 및 옵티마이저 상태 −82.5% |
| **LLaMA2-7B 장문 컨텍스트** (32K–65K 토큰) | 기본 LoRA / **LongLoRA ($\text{S}^2\text{-Attn}$)** | 25.6–69.8 GB (FFT OOM 대비) | 시간: 5.2–52.4시간 (39.8–92.5시간 대비) | 65K에서 어텐션 FLOPs 비중이 72.2%에서 39.4%로 감소 |
| **NVIDIA B300 (5B GEMM)**, Transformer Engine | BF16 / FP8 (지연) / **NVFP4** | 가중치당 4.50 bits (NVFP4) | **1.00× / 1.61× / 2.03×** (스텝) | 순수 NVFP4 GEMM은 **3.55×** 도달 (벤더 데이터) |
| **AMD MI355X (Llama 3.1 8B)**, MLPerf v6.1 | v6.0 베이스라인 / **MXFP4 + FlyDSL LoRA 에필로그** | 가중치당 4.25 bits (MXFP4) | **86.84 → 72.94분 (1.19×)** | 동결된 가중치는 한 번만 양자화; 어댑터는 GEMM에 융합 |

```mermaid
flowchart LR
    W1["웨이브 1 (2018–2022): 파라미터 압축 및 RLHF — ULMFiT, AdapterH, Diff Pruning, LoRA, (IA)3, PPO"]
    W2["웨이브 2 (2023–2024): VRAM 장벽, 스펙트럼 및 DPO/GRPO — QLoRA NF4, AdaLoRA, DoRA, LoRA+, PiSSA, GaLore, DPO, GRPO, SimPO"]
    W3["웨이브 3 (2025–2027): RLVR, 네이티브 FP4 및 공동 설계 — DeepSeek-R1, DAPO, r=1 all-linear, NVFP4/MXFP4, QAD, PatchKV, GEPA, MLX"]
    W1 --> W2 --> W3
```
## **부록 B: 파인튜닝 프로토콜의 Python 리스팅**

아래에는 PyTorch 기반의 순수 행렬 연산부터 최신 2025–2026 프로덕션 스택(Hugging Face PEFT, TRL, DSPy 및 Apple MLX)에 이르기까지 핵심 알고리즘 프로토콜을 재현 가능하게 구현한 코드가 수록되어 있습니다.

### **리스팅 B1. PyTorch에서의 LoRA, rsLoRA, PiSSA, OLoRA, DoRA 및 AdaLoRA의 수학적 핵심 구현**

이 모듈은 DoRA의 노름(norm) 그래디언트 분리(`detach()`), PiSSA 스펙트럼 / OLoRA QR 초기화, 그리고 AdaLoRA 직교성 정규화를 포함하여 2021–2024년 장에서 다룬 핵심 수식을 재현합니다.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRADoRALinear(nn.Module):
    """LoRA, rsLoRA, PiSSA/OLoRA 초기화 및 DoRA(분리된 노름 적용)의 통합 구현."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        use_rslora: bool = True,
        use_dora: bool = False,
        init_mode: str = "kaiming",  # "kaiming" | "pissa" | "olora"
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.use_dora = use_dora
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r

        W0 = base_layer.weight.detach().clone().float()
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )

        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))

        if init_mode == "pissa":
            # PiSSA: 주 특이 성분(principal singular components)은 (B, A)로, 나머지는 W_res로 분리
            U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
            sqrt_S = torch.sqrt(S[:r])
            B_init = U[:, :r] * sqrt_S.unsqueeze(0)
            A_init = sqrt_S.unsqueeze(1) * Vh[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        elif init_mode == "olora":
            # OLoRA: 축소 QR 분해(reduced QR factorization)
            Q, R = torch.linalg.qr(W0, mode="reduced")
            B_init = Q[:, :r]
            A_init = R[:r, :]
            self.lora_B.data.copy_(B_init)
            self.lora_A.data.copy_(A_init)
            W_res = W0 - self.scaling * (B_init @ A_init)
            self.register_buffer("W0", W_res)
        else:
            # 고전적 LoRA 초기화(시작 시 항등 매핑)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
            self.register_buffer("W0", W0)

        if self.use_dora:
            with torch.no_grad():
                W_eff = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
                self.magnitude = nn.Parameter(W_eff.norm(p=2, dim=1, keepdim=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        if not self.use_dora:
            base_out = F.linear(x, self.W0.to(x.dtype), bias)
            lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            return base_out + self.scaling * lora_out

        # DoRA: W' = m * (W0 + s*BA) / ||W0 + s*BA||_c (분모 그래디언트 분리 적용)
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        norm_detached = V_prime.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)
        W_dora = self.magnitude * (V_prime / norm_detached)
        return F.linear(x, W_dora.to(x.dtype), bias)

    @torch.no_grad()
    def merge_weight(self) -> torch.Tensor:
        """추론 지연 시간(latency)을 없애기 위해 어댑터를 단일 행렬로 병합합니다."""
        V_prime = self.W0 + self.scaling * (self.lora_B @ self.lora_A)
        if self.use_dora:
            return self.magnitude * (V_prime / V_prime.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8))
        return V_prime


class AdaLoRALinear(nn.Module):
    """AdaLoRA SVD 매개변수화: 직교성 정규화가 적용된 Delta W = P @ diag(Lambda) @ Q."""

    def __init__(self, base_layer: nn.Linear, init_r: int = 12, alpha: float = 16.0):
        super().__init__()
        d_out, d_in = base_layer.out_features, base_layer.in_features
        self.register_buffer("W0", base_layer.weight.detach().clone())
        self.register_buffer(
            "bias",
            base_layer.bias.detach().clone() if base_layer.bias is not None else None,
        )
        self.init_r = init_r
        self.alpha = alpha

        self.P = nn.Parameter(torch.randn(d_out, init_r) * 0.02)
        self.Lambda = nn.Parameter(torch.zeros(init_r))
        self.Q = nn.Parameter(torch.randn(init_r, d_in) * 0.02)
        self.register_buffer("rank_mask", torch.ones(init_r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        active_r = self.rank_mask.sum().clamp(min=1.0)
        eff_lambda = self.Lambda * self.rank_mask
        delta_W = (self.P * eff_lambda.unsqueeze(0)) @ self.Q
        W = self.W0 + (self.alpha / active_r) * delta_W
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, W.to(x.dtype), bias)

    def orthogonality_loss(self) -> torch.Tensor:
        eye = torch.eye(self.init_r, device=self.P.device, dtype=self.P.dtype)
        loss_P = torch.norm(self.P.T @ self.P - eye, p="fro") ** 2
        loss_Q = torch.norm(self.Q @ self.Q.T - eye, p="fro") ** 2
        return loss_P + loss_Q
```

### **리스팅 B2. Hugging Face PEFT에서의 QDoRA / rsLoRA / LoRA+ 및 AdaLoRA 프로덕션 프로토콜**

현행 표준(`all-linear` + 이중 양자화가 적용된 4-bit NF4 + DoRA/rsLoRA + 비대칭 LoRA+ 옵티마이저, 그리고 필수 `update_and_allocate` 호출이 포함된 AdaLoRA 설정)의 구현입니다.

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.optimizers import create_loraplus_optimizer
import bitsandbytes as bnb

MODEL_ID = "Qwen/Qwen3-8B"

# 1. QLoRA 설정 (NF4 + 이중 양자화(Double Quantization) + BF16 연산)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

# 2. 모든 선형 레이어에 대한 QDoRA + rsLoRA 설정 ("LoRA Without Regret" 레시피)
# BF16 기반 모델에서는 더 빠른 수렴을 위해 init_lora_weights="pissa_niter_4"를 추가할 수 있습니다
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True,
    use_rslora=True,
)
peft_model = get_peft_model(model, peft_config)
peft_model.print_trainable_parameters()

# 3. 페이지드 8-bit AdamW를 사용한 LoRA+ 옵티마이저 (eta_B = 16 * eta_A)
optimizer = create_loraplus_optimizer(
    model=peft_model,
    optimizer_cls=bnb.optim.PagedAdamW8bit,
    lr=1e-4,
    loraplus_lr_ratio=16.0,
)

# --- 대안 분기: 동적 랭크 예산 재할당을 적용한 AdaLoRA ---
# adalora_config = AdaLoraConfig(
#     init_r=12,
#     target_r=8,
#     tinit=200,
#     tfinal=1000,
#     deltaT=10,
#     beta1=0.85,
#     beta2=0.85,
#     orth_reg_weight=0.5,
#     total_step=2000,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
# )
# 학습 루프에서 optimizer.step() 이후 반드시 다음을 호출해야 합니다:
# peft_model.update_and_allocate(global_step)
```

### **리스팅 B3. GaLore 저랭크 그래디언트 투영 프로토콜 (PyTorch)**

GaLore 알고리즘의 레이어별 구현: 그래디언트 SVD를 통한 직교 투영기 $P_t$의 주기적 업데이트 및 압축 공간 $\mathbb{R}^{r \times n}$에서의 Adam 모멘트 $(M_t, V_t)$ 업데이트.

```python
import torch


class GaLoreAdamStep:
    """가중치 행렬 W (m <= n)를 위한 최소한의 레이어별 GaLore 옵티마이저."""

    def __init__(
        self,
        weight: torch.nn.Parameter,
        rank: int = 128,
        update_proj_gap: int = 200,
        lr: float = 1e-4,
        alpha: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.weight = weight
        self.rank = rank
        self.T = update_proj_gap
        self.lr = lr
        self.alpha = alpha
        self.beta1, self.beta2 = betas
        self.eps = eps

        self.step_idx = 0
        self.P = None
        self.M = None
        self.V = None

    @torch.no_grad()
    def step(self):
        G = self.weight.grad
        if G is None:
            return
        m, n = G.shape
        transpose = m > n
        if transpose:
            G = G.T  # m <= n 형태로 정규화

        # 1. 그래디언트 SVD를 통한 주기적 부분 공간(subspace) 업데이트
        if self.step_idx % self.T == 0 or self.P is None:
            U, _, _ = torch.linalg.svd(G.float(), full_matrices=False)
            self.P = U[:, : self.rank].to(G.dtype)

        # 2. 그래디언트를 압축 공간 R_t = P^T @ G_t로 투영
        R = self.P.T @ G

        if self.M is None:
            self.M = torch.zeros_like(R)
            self.V = torch.zeros_like(R)

        # 3. 압축 공간에서 Adam 스텝 수행 (옵티마이저 상태 VRAM 절약)
        self.step_idx += 1
        self.M.mul_(self.beta1).add_(R, alpha=1.0 - self.beta1)
        self.V.mul_(self.beta2).addcmul_(R, R, value=1.0 - self.beta2)

        m_hat = self.M / (1.0 - self.beta1 ** self.step_idx)
        v_hat = self.V / (1.0 - self.beta2 ** self.step_idx)
        N_low_rank = m_hat / (v_hat.sqrt() + self.eps)

        # 4. 전체 가중치 공간으로 역투영(back-project)하고 W 업데이트
        update = self.alpha * (self.P @ N_low_rank)
        if transpose:
            update = update.T
        self.weight.data.sub_(update, alpha=self.lr)
```

### **리스팅 B4. LoRA를 활용한 GRPO / DAPO 기반 RLVR 추론 파인튜닝 (Hugging Face TRL)**

최신 2025–2026 사후 학습(post-training) 프로토콜: 토큰 수준 `dapo` 손실, 비대칭 Clip-Higher 클리핑, 그리고 모든 선형 레이어에 걸친 저랭크 어댑터를 결합한 검증 가능한 보상(verifiable rewards) 기반 크리틱 없는(critic-free) 강화학습.

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer


def format_reward_func(completions, **kwargs):
    """<think>...</think><answer>...</answer> 추론 구조 검증기."""
    pattern = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>$", re.DOTALL)
    rewards = []
    for comp in completions:
        text = comp[0]["content"] if isinstance(comp, list) else comp
        rewards.append(0.5 if pattern.match(text.strip()) else 0.0)
    return rewards


def correctness_reward_func(completions, answer, **kwargs):
    """최종 정답에 대한 결정론적 검증기 (RLVR)."""
    rewards = []
    for comp, gold in zip(completions, answer):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        pred = match.group(1).strip() if match else ""
        rewards.append(1.0 if pred == str(gold).strip() else 0.0)
    return rewards


dataset = load_dataset("trl-lib/DeepMath-103K", split="train[:5000]")

peft_config = LoraConfig(
    r=8,  # 순수 RLVR에서는 작은 랭크(r=1..16)도 효과적입니다
    lora_alpha=16,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

grpo_args = GRPOConfig(
    output_dir="./qwen3-8b-dapo-lora",
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_generations=8,          # 그룹 크기 G
    max_completion_length=2048,
    loss_type="dapo",           # DAPO 토큰 수준 손실
    epsilon=0.2,                # 하한 클리핑 경계
    epsilon_high=0.28,          # 엔트로피 붕괴(entropy collapse)를 방지하기 위한 Clip-Higher
    beta=0.0,                   # DAPO 방식의 참조 모델 KL 제거
    bf16=True,
    use_vllm=True,              # vLLM을 통한 가속화된 그룹 롤아웃(group rollout) 생성
    vllm_mode="colocate",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-8B",
    reward_funcs=[format_reward_func, correctness_reward_func],
    args=grpo_args,
    train_dataset=dataset,
    peft_config=peft_config,
)
trainer.train()
```

### **리스팅 B5. 어댑터 합성: DARE + TIES-Merging 프로토콜 (PyTorch + PEFT)**

확률적 DARE 드롭을 포함한 3단계 부호 충돌 해결 알고리즘(Trim → Elect Sign → Disjoint Merge)의 구현과 `add_weighted_adapter`의 프로덕션 호출 예시입니다.

```python
import torch


@torch.no_grad()
def dare_ties_merge_deltas(
    task_deltas: list[torch.Tensor],
    weights: list[float],
    density: float = 0.2,         # 유지할 파라미터 비율 k% (Trim)
    dare_drop_rate: float = 0.0,  # 0보다 크면 DARE 드롭 및 재스케일링(rescale) 적용
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """델타 행렬 리스트 Delta W_i = B_i @ A_i에 대한 DARE + TIES-Merging 구현."""
    processed = []
    for delta, w in zip(task_deltas, weights):
        t = delta.clone().float()

        # 선택적 DARE 단계: 비율 p를 무작위로 드롭하고 1/(1-p)로 재스케일링
        if dare_drop_rate > 0.0:
            keep_mask = torch.bernoulli(torch.full_like(t, 1.0 - dare_drop_rate))
            t = (t * keep_mask) / (1.0 - dare_drop_rate)

        # 1단계 (Trim): 크기 기준 상위 k%만 유지하고 나머지는 0으로 설정
        flat_abs = t.abs().view(-1)
        k = max(1, int(flat_abs.numel() * density))
        threshold = torch.topk(flat_abs, k, largest=True).values[-1]
        t_trimmed = torch.where(t.abs() >= threshold, t, torch.zeros_like(t))
        processed.append(w * t_trimmed)

    stacked = torch.stack(processed, dim=0)  # (N, d_out, d_in)

    # 2단계 (Elect Sign): 총 진폭 합을 기준으로 지배적인 부호 선출
    elected_sign = torch.sign(stacked.sum(dim=0))

    # 3단계 (Disjoint Merge): 선출된 부호와 일치하는 0이 아닌 항목만 평균 계산
    aligned_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    aligned_sum = (stacked * aligned_mask).sum(dim=0)
    aligned_count = aligned_mask.sum(dim=0).clamp(min=1)

    return scaling_lambda * (aligned_sum / aligned_count)


# --- Hugging Face PEFT에서의 프로덕션 호출 ---
# model.add_weighted_adapter(
#     adapters=["sql_expert", "security_guard", "api_router"],
#     weights=[0.8, 1.0, 0.7],
#     adapter_name="composed_agent",
#     combination_type="dare_ties_svd",
#     density=0.3,
#     svd_rank=32,
# )
# model.set_adapter("composed_agent")
```

### **리스팅 B6. 하이브리드 2026–2027 스택: 프롬프트 진화(`dspy.GEPA`) 및 로컬 파인튜닝(`mlx_lm.lora`)**

마지막 프로토콜은 2026–2027년의 이중 루프(two-loop) 표준을 반영합니다. 먼저 파레토 반영(Pareto reflection)을 활용한 비모수적(non-parametric) 지시문 컴파일을 수행하고, 프라이빗 로컬 적응이 필요한 경우에는 Apple Silicon (MLX)에서 4-bit DoRA를 실행합니다.

```python
# 파트 1. DSPy + GEPA를 통한 프롬프트 컴파일 (가중치 파인튜닝 여부를 결정하기 전 단계)
import dspy


class StrictSchemaExtraction(dspy.Signature):
    """스키마에 엄격히 따라 문서에서 구조화된 엔티티를 추출합니다."""
    document: str = dspy.InputField()
    entities_json: str = dspy.OutputField()


def exact_json_metric(example, pred, trace=None):
    return float(pred.entities_json.strip() == example.entities_json.strip())


lm = dspy.LM("openai/gpt-5.4-nano")
dspy.configure(lm=lm)

program = dspy.ChainOfThought(StrictSchemaExtraction)
optimizer = dspy.GEPA(metric=exact_json_metric, auto="medium")
compiled_program = optimizer.compile(program, trainset=trainset)
compiled_program.save("extractor_gepa_v1.json")

# 파트 2. Apple Silicon (MLX)에서의 기밀 로컬 QDoRA 파인튜닝
# 클라우드로 데이터를 전송하지 않고 로컬에서 실행됩니다 (4-bit 기반 모델 -> 자동 QDoRA):
#
# python -m mlx_lm.lora \
#     --model mlx-community/Ministral-8B-Instruct-2410-4bit \
#     --train \
#     --fine-tune-type dora \
#     --data ./local_private_jsonl \
#     --iters 600 \
#     --batch-size 4 \
#     --learning-rate 1e-4 \
#     --num-layers 16 \
#     --adapter-path ./adapters/private_dora
```
## **부록 C: `basalt`의 파인튜닝 기법 지원 매트릭스**

이 부록은 본 모노그래프에서 다룬 파인튜닝 메커니즘과 프로토콜(2018–2027)을 2026년 12월 3일 기준 `basalt`(`main`, `v0.14.0+`)의 현황에 대응시킨다. 상태 "**지원됨**"은 해당 메커니즘이 실제 가중치를 사용하는 등록된 CLI 명령어, 플래그, REST 라우트, `QuantizationTarget` 타깃 또는 MCP 도구를 통해 접근 가능할 때만 부여된다. CLI/트레이너에 연결되지 않은 내부 스캐폴딩, 부분적 커버리지 또는 보류된 실험적 플래그는 "**부분 지원**"으로 표시된다.

두 번째 모노그래프의 문제집을 위한 이 행들의 체크리스트는 이슈 [#1075](https://github.com/goodmai/basalt/issues/1075)에서 추적된다(첫 번째 모노그래프의 문제집 [#816](https://github.com/goodmai/basalt/issues/816)과 함께).

### 1. 고전적 전이 학습, 선택적 기법 및 PEFT 재매개변수화 (2018–2026)

| 기법 / 메커니즘 | 장 (연도) | `basalt` 내 상태 | `basalt` 내 위치 (심볼, 파일, 이슈) |
|---|---|---|---|
| ULMFiT (차별적 LR, STLR, 점진적 동결 해제) | 2018 | 아직 미지원 | `basalt` 트레이너는 계층별 스케줄을 적용한 전체 모델이 아니라 PEFT 어댑터나 희소 어휘 행을 학습시킨다. |
| 가산 어댑터 (AdapterH / AdapterP, MAM, UniPELT) | 2019, 2022 | 아직 미지원 | 순차 및 병렬 병목 어댑터는 구현되어 있지 않다(대신 지연 시간 없는 추론 어댑터를 사용한다). |
| 선택적 및 희소 적응 (Diff Pruning, BitFit, FishMask, SHiRA, WaveFT) | 2020–2026 | 부분 지원 | 개별 임베딩 및 `lm_head` 행의 희소 파인튜닝은 구현되어 있다([`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift), [`SparseTokenRowAdapter.swift`](../../Sources/BasaltInference/Training/SparseTokenRowAdapter.swift), [#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). Diff Pruning / FishMask 마스크와 WaveFT 웨이블릿은 없다. |
| Prefix-Tuning, Prompt Tuning, P-Tuning 및 (IA)³ | 2021–2022 | 아직 미지원 | 학습 가능한 연속 프리픽스와 활성화 스케일링 벡터 $l_k, l_v, l_{\text{ff}}$는 구현되어 있지 않다. |
| LoRA 및 rsLoRA (+ *"LoRA Without Regret"* 레시피) | 2021, 2023, 2025; B1, B2 | 지원됨 | `--adapter` ([#179](https://github.com/goodmai/basalt/issues/179)), `--lora-alpha` 및 `--rslora` ([`AdapterScalePolicy.swift`](../../Sources/BasaltCore/AdapterScalePolicy.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [#1132](https://github.com/goodmai/basalt/issues/1132)), `basalt models train --dataset` ([`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)), `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift)), `basalt compose train` ([`ComposeCommand+Train.swift`](../../Sources/BasaltCLI/ComposeCommand+Train.swift)), MCP `train_experts` / `adapter_apply`, `use_rslora`를 포함한 PEFT 가져오기 ([`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)), 그리고 변환 시 병합 ([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| DoRA (크기 및 방향 분해) | 2024; B1, B2, B6 | 지원됨 | 완전한 학습, 서빙 및 변환/병합 동등성 (`--adapter-method dora`, `1e-8` 하한을 갖는 FP32 `DoRALinear` / `QDoRALinear`, 제로 역양자화 대수적 노름, NVFP4 `globalScale` 보존, 그리고 [`MLXInferenceEngine+LabGate.swift`](../../Sources/BasaltInference/MLXInferenceEngine+LabGate.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift), [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift), [`ConvertModelSheet+Adapter.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet+Adapter.swift)의 `restorable(_:)`, [#1075](https://github.com/goodmai/basalt/issues/1075), [#1132](https://github.com/goodmai/basalt/issues/1132)). |
| AdaLoRA (SVD 삼중항 및 동적 랭크 예산) | 2023; B1, B2 | 지원됨 | 모든 트레이너에 연결된 전체 AdaLoRA 학습 스케줄 (Zhang et al.에 따른 평활 중요도 및 불확실성 $\bar{I}^{(t)} \cdot U^{(t)}$, 활성 랭크 스케일링 $s \cdot r_{\text{init}} / r_{\text{active}}$, 설정 가능한 `orthRegWeight`, `tinit`/`tfinal`/`deltaT`) ([`AdaLoRAAndQuantizedLR.swift`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift), [`AdaLoRALinear.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALinear.swift), [`AdaLoRALoopSupport.swift`](../../Sources/BasaltInference/Adapters/AdaLoRALoopSupport.swift), [`AdaLoRATrainingOptions.swift`](../../Sources/BasaltCLI/AdaLoRATrainingOptions.swift)) 및 [`PEFTLoRAReader+AdaLoRA.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader+AdaLoRA.swift)와 [`LoRAUpdate+PEFT.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+PEFT.swift)의 PEFT `ADALORA` 가져오기(`lora_E`, `ranknum`, `rank_pattern`, `alpha_pattern`) ([#617](https://github.com/goodmai/basalt/issues/617), [#1133](https://github.com/goodmai/basalt/issues/1133)). |
| Compacter (PHM) 및 OFT (직교 적응) | 2021–2024 | 지원됨 | `--adapter-method phm \| oft`를 통해 완전 지원됨 ([`PHMLinear.swift`](../../Sources/BasaltInference/Adapters/PHMLinear.swift), [`OFTLinear.swift`](../../Sources/BasaltInference/Adapters/OFTLinear.swift), [`AdapterTrainingOptions.swift`](../../Sources/BasaltCLI/AdapterTrainingOptions.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift)). |
| 스펙트럼 및 QR 초기화 (PiSSA, OLoRA, EVA, CorDA, LoRAM) | 2024–2025; B1 | 지원됨 | `--adapter-init` 및 `--spectral-export compensated \| svd-compressed \| residual-base`를 통한 LoRA 및 DoRA용 무작위 SVD(`pissa`, `--svd-niter`), 직교 QR(`olora`), 활성화 SVD + 랭크 재분배(`eva`, `--eva-samples`, `--eva-redistribute-ranks`), 맥락 지향 CorDA($d_{\text{in}} > 4096$에 대한 저랭크 Woodbury 및 `--corda-protected-prompts`를 포함한 `corda-ipm`, `corda-kpm`), 그리고 DST-II(`loram`, `--loram-energy-select`) ([`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift), [`SpectralInitMath.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath.swift), [`SpectralInitMath+DataDriven.swift`](../../Sources/BasaltInference/Adapters/SpectralInitMath+DataDriven.swift), [`ActivationCalibrationCollector.swift`](../../Sources/BasaltInference/Adapters/ActivationCalibrationCollector.swift), [`SpectralDoRALinear.swift`](../../Sources/BasaltInference/Adapters/SpectralDoRALinear.swift), [`SpectralLoRAAdapter+Export.swift`](../../Sources/BasaltInference/Adapters/SpectralLoRAAdapter+Export.swift), [#1133](https://github.com/goodmai/basalt/issues/1133)). 서빙 및 `basalt models convert` 중 `--assume-residual-base`와 `quant_aligned_init` 지원. |
| 대안적 저랭크 및 비선형 기저 (VeRA, FourierFT, HiRA, RoRA, LR-LoRA, RED) | 2023–2026 | 아직 미지원 | 동결된 무작위 기저(VeRA), 2D-DFT(FourierFT), Hadamard 곱(HiRA) 및 비선형 LR-LoRA는 구현되어 있지 않다. |
| LoRA+ (비대칭 스텝 $\eta_B = \lambda \eta_A$) | 2024; B2 | 지원됨 | CLI/MCP/Compose v2 전반에 완전히 연결됨(`--lora-plus-ratio`, `loraPlusRatio`, `lora_plus_ratio`, [`LoRAPlusMath`](../../Sources/BasaltCore/SpectralVeRAConfig.swift), [`TrainingOptimizerFactory.swift`](../../Sources/BasaltInference/Training/TrainingOptimizerFactory.swift)). [`AdapterCheckpoint+OptimizerState.swift`](../../Sources/BasaltInference/AdapterCheckpoint+OptimizerState.swift)의 AdamW, Muon, MuonClip 및 SOAP 전반에 걸친 완전한 체크포인트/재개 기능과 [`QuantizedLRPolicy`](../../Sources/BasaltCore/AdaLoRAAndQuantizedLR.swift) 가드 포함 ([#1132](https://github.com/goodmai/basalt/issues/1132)). |
| GaLore 및 Q-GaLore (저랭크 그래디언트 투영) | 2024; B3 | 아직 미지원 | 리스팅 B3 스타일의 SVD 그래디언트 투영 $P_t^\top G_t$와 압축된 Adam 모멘트는 구현되어 있지 않다. |
| 행렬 어댑터 옵티마이저: Muon, MuonClip 및 SOAP | 2024–2025 | 지원됨 | `--optimizer muon \| muonclip \| soap` ([`MatchedRMSMuonOptimizer.swift`](../../Sources/BasaltInference/Training/MatchedRMSMuonOptimizer.swift), [`QKClipController.swift`](../../Sources/BasaltInference/Training/QKClipController.swift), [`SOAPOptimizer.swift`](../../Sources/BasaltInference/Training/SOAPOptimizer.swift), [`OptimizerTrainingOptions.swift`](../../Sources/BasaltCLI/OptimizerTrainingOptions.swift), [#846](https://github.com/goodmai/basalt/pull/846), [#853](https://github.com/goodmai/basalt/pull/853), [#998](https://github.com/goodmai/basalt/issues/998) / PR [#1003](https://github.com/goodmai/basalt/pull/1003)). |

### 2. 양자화 인식 파인튜닝, 네이티브 FP4 및 품질 감사 (2023–2026)

| 기법 / 메커니즘 | 장 (연도) | `basalt` 내 상태 | `basalt` 내 위치 (심볼, 파일, 이슈) |
|---|---|---|---|
| QLoRA / NF4 (양자화된 베이스 위 어댑터 및 4비트 NormalFloat) | 2023; B2 | 지원됨 | 어댑터는 4비트, `mxfp4`, `nvfp4` 베이스 위에서 학습 및 실행되며([#675](https://github.com/goodmai/basalt/issues/675), [#746](https://github.com/goodmai/basalt/issues/746)), 네이티브 `nf4:32\|64\|128` 커널([`NF4Linear.swift`](../../Sources/BasaltInference/NF4Linear.swift), [`NF4Metal.swift`](../../Sources/BasaltInference/NF4Metal.swift), [#357](https://github.com/goodmai/basalt/issues/357), [#874](https://github.com/goodmai/basalt/pull/874)), `--quantized-base-bits`(`QuantizedLRPolicy`)를 사용한다. 어댑터 병합은 밀집 디코딩을 통해 이루어진다([`UniversalModelConverter+Adapter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+Adapter.swift)). |
| LoftQ, QA-LoRA, QPiSSA, IR-QLoRA | 2023–2024 | 지원됨 | `--quant-recipe loftq \| qpissa \| ir-qlora` 및 `--adapter-init loftq \| qpissa \| ir-qlora`를 통한 스트리밍 잔차 초기화([`QuantAlignedConverter.swift`](../../Sources/BasaltInference/Quantization/QuantAlignedConverter.swift), [`QuantAlignedInitializers.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers.swift), [`QuantAlignedInitializers+IR.swift`](../../Sources/BasaltInference/Adapters/QuantAlignedInitializers+IR.swift), [`RandomizedSVD.swift`](../../Sources/BasaltInference/Quantization/RandomizedSVD.swift)), 그룹별 제로 역양자화 QA-LoRA 병합(`--adapter-method qalora`, [`QALoRALinear.swift`](../../Sources/BasaltInference/Adapters/QALoRALinear.swift), [`LoRAUpdate+ZeroDequant.swift`](../../Sources/BasaltInference/Quantization/LoRAUpdate+ZeroDequant.swift)), IR-QLoRA의 IRC([`IRQLoRALinear.swift`](../../Sources/BasaltInference/Adapters/IRQLoRALinear.swift)), 그리고 [`PEFTLoRAReader.swift`](../../Sources/BasaltInference/Adapters/PEFTLoRAReader.swift)에서 `--initial-adapter` 및 `quant_aligned_init`를 통한 잔차 어댑터 로딩 ([#1131](https://github.com/goodmai/basalt/issues/1131)). |
| PV-Tuning (양자화 후 코드 및 스케일 최적화) | 2024 | 지원됨 | [`ModelsConvertCommand.swift`](../../Sources/BasaltCLI/ModelsConvertCommand.swift), [`PVTuner.swift`](../../Sources/BasaltInference/PVTuner.swift) 및 [`PVTuner+Steps.swift`](../../Sources/BasaltInference/PVTuner+Steps.swift)의 `--pv-tune`, `--pv-preset fast\|balanced\|thorough`, `--pv-teacher` ([#410](https://github.com/goodmai/basalt/issues/410)). |
| MACaQ (블록별 Hadamard 변환 + Flip-Refinement) | 2025–2026 | 지원됨 | `--to macaq:affine:<b:g> \| macaq-lv:4:<g> \| macaq:mxfp4 \| macaq:moe:<bpw>`, `--experimental-macaq` 및 `--experimental-macaq-refine` 타깃 ([`ModelsConvertCommand+MACaQ.swift`](../../Sources/BasaltCLI/ModelsConvertCommand+MACaQ.swift), [`MACaQRefiner.swift`](../../Sources/BasaltInference/MACaQ/MACaQRefiner.swift), [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift), [#535](https://github.com/goodmai/basalt/issues/535)). |
| QAT / QAD / QARL (STE 가짜 양자화 및 배포 정렬 학습) | 2024–2026 | 부분 지원 | STE 에뮬레이터 [`QATFakeQuantizer.swift`](../../Sources/BasaltInference/Quantization/QATFakeQuantizer.swift) (`fakeQuantize`, `qatStep`, [#616](https://github.com/goodmai/basalt/issues/616)) 및 사전 학습된 QAT 체크포인트(예: Gemma 4 QAT) 서빙은 작동하지만, 변환 중 `--qat-refine`은 현재 거부된다([`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift)의 `unwiredOptions`, [#616](https://github.com/goodmai/basalt/issues/616)). |
| 네이티브 4비트: NVFP4 및 MXFP4 | 2025–2026 | 지원됨 | [`QuantizationTarget.swift`](../../Sources/BasaltCore/QuantizationTarget.swift), [`UniversalSourceReader.swift`](../../Sources/BasaltInference/Quantization/UniversalSourceReader.swift), [`UniversalModelConverter.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter.swift), REST `/v1/models/convert*`, [`ConvertModelSheet.swift`](../../Sources/BasaltApp/Library/ConvertModelSheet.swift) 전반에 걸친 `nvfp4` 및 `mxfp4`의 완전 통합, 무손실 NVIDIA ModelOpt NVFP4 가져오기([`ModelOptImporter.swift`](../../Sources/BasaltInference/Quantization/ModelOptImporter.swift), [#677](https://github.com/goodmai/basalt/issues/677)), 그리고 `nvfp4`/`mxfp4` 위 LoRA ([#675](https://github.com/goodmai/basalt/issues/675)). Blackwell/MI355X에서의 하드웨어 W4A4 학습은 Apple Silicon 범위를 벗어난다. |
| e-means (코드북 및 임베딩을 위한 EMA 미니배치 k-means) | 2026 | 부분 지원 | 핵심 알고리즘은 `basalt emeans` ([`EMeansCommand.swift`](../../Sources/BasaltCLI/EMeansCommand.swift), [`EMeansClustering.swift`](../../Sources/BasaltInference/EMeansClustering.swift), [#836](https://github.com/goodmai/basalt/issues/836)) 및 [`OnlineSphericalEMeansBank.swift`](../../Sources/BasaltSolverMLX/OnlineSphericalEMeansBank.swift) ([#1045](https://github.com/goodmai/basalt/pull/1045))에 구현되어 있으며, MACaQ 통합([#929](https://github.com/goodmai/basalt/issues/929)), LeJEPA 연계([#930](https://github.com/goodmai/basalt/issues/930)) 및 클러스터 헤드([#937](https://github.com/goodmai/basalt/issues/937))는 진행 중이다. |
| Quality Suite (BF16 기준 대비 KL 발산, top-1 및 PPL) | 2026 | 지원됨 | `basalt models quality <pack> --reference <file>` ([`ModelsQualityCommand.swift`](../../Sources/BasaltCLI/ModelsQualityCommand.swift), [`MLXInferenceEngine+Quality.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Quality.swift), [#958](https://github.com/goodmai/basalt/issues/958), [#969](https://github.com/goodmai/basalt/pull/969)). |

### 3. 선호도 정렬, 증류 및 RL 사후 학습 (2022–2026)

| 기법 / 메커니즘 | 장 (연도) | `basalt` 내 상태 | `basalt` 내 위치 (심볼, 파일, 이슈) |
|---|---|---|---|
| PPO 기반 RLHF (보상 모델 + PPO-ptx 크리틱) | 2022 | 지원됨 | 경량 공유 백본 트레이너(`RewardHeadTrainer`, `PPOTrainer`, [`PPOTrainer.swift`](../../Sources/BasaltInference/Training/PPOTrainer.swift)): 동결된 최종 은닉 추출기, Bradley–Terry `reward_head`, GAE를 포함한 클리핑된 대리 목적함수 + `value_head` 크리틱, Schulman KL 클램프 `[-20, 20]`, 그리고 `ppo-ptx` NLL 앵커 (`--ppo`, `--ppo-reward-pairs`, `--ppo-reward-head`, `--ppo-ptx-dataset`, [#1135](https://github.com/goodmai/basalt/issues/1135)). |
| DPO 및 ADPO | 2023 | 지원됨 | 엔트로피 붕괴 가드(`--max-sharpening-tax`, `--min-entropy`)를 포함한 `basalt models train --dpo-pairs`를 통한 오프라인 DPO ([`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift), [`ModelsTrainCommand.swift`](../../Sources/BasaltCLI/ModelsTrainCommand.swift), [`DPOGRPOConfig.swift`](../../Sources/BasaltCore/DPOGRPOConfig.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#840](https://github.com/goodmai/basalt/pull/840)), 그리고 MCP `train_experts`를 통한 세그먼트화된 ADPO + EMA ([`ADPOTrainer.swift`](../../Sources/BasaltInference/ADPOTrainer.swift)). |
| GRPO / DAPO 및 RLVR | 2024–2025; B4 | 지원됨 | `basalt models train --grpo` / `--dapo` ([`GRPOTrainer.swift`](../../Sources/BasaltInference/Training/GRPOTrainer.swift), [`GRPOTrainer+RLVR.swift`](../../Sources/BasaltInference/Training/GRPOTrainer+RLVR.swift), [`RLVRAdvantage.swift`](../../Sources/BasaltCore/RLVRAdvantage.swift), [`RLVRVerifiers.swift`](../../Sources/BasaltCore/RLVRVerifiers.swift), [`RLVREnvVerifiers.swift`](../../Sources/BasaltCLI/RLVREnvVerifiers.swift), [`GRPOTrainingOptions.swift`](../../Sources/BasaltCLI/GRPOTrainingOptions.swift), [#822](https://github.com/goodmai/basalt/issues/822), [#1091](https://github.com/goodmai/basalt/pull/1091), [#1134](https://github.com/goodmai/basalt/issues/1134))는 Clip-Higher, `DynamicPromptPool`, 토큰 수준 `loss_type="dapo"`, 과장(overlong) 셰이핑 및 결정론적 검증기(`arithmetic`, `math`, `chess`, `draughts100`, `rubik`, 오프라인 `@sha256:` `code`)를 구현한다. |
| ORPO, SimPO, KTO, RLOO 및 GDPO | 2024–2026 | 지원됨 | [`OfflineDPOTrainer.swift`](../../Sources/BasaltInference/Training/OfflineDPOTrainer.swift)의 참조 없는 손실(`ORPO`, `SimPO`) 및 비쌍형 `KTO` ([#1092](https://github.com/goodmai/basalt/pull/1092), `--kto-z0-ema-decay`, `--entropy-check-every`, 2단계 SFT→SimPO `beta=2.0`, [#1135](https://github.com/goodmai/basalt/issues/1135)). [`RLVRAdvantageMath`](../../Sources/BasaltCore/RLVRAdvantage.swift)의 `RLOO` 및 다중 채널 `GDPO` 정규화 어드밴티지 (`--grpo-advantage rloo\|gdpo`, [#1134](https://github.com/goodmai/basalt/issues/1134)). |
| 지식 및 추론 증류 (Sequence KD 및 On-Policy Reverse KL) | 2025 | 지원됨 | `/v1/score`를 통해 `--include-reasoning`, `--filter verify`, `--on-policy`를 지원하는 `basalt models distill` ([`ModelsDistillCommand.swift`](../../Sources/BasaltCLI/ModelsDistillCommand.swift), [`MLXInferenceEngine+DistillTrain.swift`](../../Sources/BasaltInference/MLXInferenceEngine+DistillTrain.swift), [#393](https://github.com/goodmai/basalt/issues/393), [#394](https://github.com/goodmai/basalt/issues/394)). |
### 4. 합성, 가중치 수술, KV 공동 설계 및 프롬프트 진화 (2023–2027)

| 기법 / 메커니즘 | 장 (연도) | `basalt` 지원 상태 | `basalt` 내 위치 (심볼, 파일, 이슈) |
|---|---|---|---|
| DARE + TIES-Merging, LoRA Soups (CAT) 및 MoE-LoRA | 2023–2025; B5 | 지원됨 | `basalt models compose`(`block-stack`, `task-arithmetic`, `ties`, `dare-linear`, `dare-ties`, `cat`, `--moe-shared-a`/`--moe-dataset`를 포함한 `moe`), `--adapter-method moe-lora` 학습/서빙 및 `--moe-fuse-mean` 변환, REST `POST /v1/models/compose`, MCP `adapter_compose` 및 `train_experts`; [`SuperAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/SuperAdapterComposer.swift), [`AdapterMergeComposer.swift`](../../Sources/BasaltInference/Adapters/AdapterMergeComposer.swift), [`CATAdapterTrainer.swift`](../../Sources/BasaltInference/Adapters/CATAdapterTrainer.swift), [`MoELoRALinear.swift`](../../Sources/BasaltInference/Adapters/MoELoRALinear.swift), [`MoELoRAAdapter.swift`](../../Sources/BasaltInference/Adapters/MoELoRAAdapter.swift), [`UniversalAdapterComposer.swift`](../../Sources/BasaltInference/Adapters/UniversalAdapterComposer.swift) ([#1136](https://github.com/goodmai/basalt/issues/1136)). |
| Self-Rewriting (그래디언트 없는 가중치 자가 편집) | 2026 | 지원됨 | 실험적 v1/v2 엔진(`basalt selfedit --experimental-self-rewrite`, MCP `selfedit_start`/`selfedit_status`, [`SelfEditCommand.swift`](../../Sources/BasaltCLI/SelfEditCommand.swift), [`MCPServer+SelfEdit.swift`](../../Sources/BasaltServer/MCP/MCPServer+SelfEdit.swift), [`SelfRewriteSession.swift`](../../Sources/BasaltInference/SelfRewrite/SelfRewriteSession.swift), `--accept-edit`; [#676](https://github.com/goodmai/basalt/issues/676), [#770](https://github.com/goodmai/basalt/issues/770)); Protocol 2, Session-8 피연산자, 컨텍스트 압축 및 WSC/DKE 브리지는 [#1070](https://github.com/goodmai/basalt/issues/1070)–[#1074](https://github.com/goodmai/basalt/issues/1074)에서 추적 중. |
| Audit / Heal Vocab (미학습 토큰 행 치유) | 2026 | 지원됨 | `basalt models audit-vocab`([`ModelsCommand+AuditVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+AuditVocab.swift)), `basalt models heal-vocab`([`ModelsCommand+HealVocab.swift`](../../Sources/BasaltCLI/ModelsCommand+HealVocab.swift)) 및 [`SparseTokenRowTrainer.swift`](../../Sources/BasaltInference/Training/SparseTokenRowTrainer.swift) ([#981](https://github.com/goodmai/basalt/issues/981), [#984](https://github.com/goodmai/basalt/pull/984)). |
| BasaltWSC & BasaltDKE (가중치 공간 컴파일러 `.bwst` 및 `.bwse` 편집) | 2026 | 미지원 | 아키텍처 에픽 [#1029](https://github.com/goodmai/basalt/issues/1029) ([#1030](https://github.com/goodmai/basalt/issues/1030)–[#1038](https://github.com/goodmai/basalt/issues/1038)) 및 통합 [#1074](https://github.com/goodmai/basalt/issues/1074); `Sources/`에 아직 코드 없음. |
| KV-캐시 공동 설계: LongLoRA ($\text{S}^2\text{-Attn}$), PatchKV, Multi-LoRA Shared-A KV | 2023–2026 | 미지원 | [`PromptCacheTree.swift`](../../Sources/BasaltInference/PromptCacheTree.swift), [`CacheBlend.swift`](../../Sources/BasaltInference/CacheBlend.swift) 및 격리된 어댑터 네임스페이스([`MLXInferenceEngine+Adapters.swift`](../../Sources/BasaltInference/MLXInferenceEngine+Adapters.swift))는 지원되지만, PatchKV 해석적 가중치 패치 또는 다중 LoRA 간 공유 KV는 지원되지 않음. |
| 프롬프트 진화 및 BetterTogether 캐스케이드 (DSPy + GEPA, `Harness²`, `evolve`) | 2025–2027; B6 | 부분 지원 | 네이티브 `dspy.GEPA` 파레토 옵티마이저는 내장되어 있지 않으며, 로컬 옵티마이저 [`HarnessCommand.swift`](../../Sources/BasaltCLI/HarnessCommand.swift) (`Sources/BasaltHarness/`, [#90](https://github.com/goodmai/basalt/issues/90))와 외부 `sb-ai-lab/evolution` 루프를 위한 엔진 훅([#975](https://github.com/goodmai/basalt/issues/975)–[#979](https://github.com/goodmai/basalt/issues/979), PR [#984](https://github.com/goodmai/basalt/pull/984)/[#986](https://github.com/goodmai/basalt/pull/986))이 구현됨. |
| 로컬 및 연합 파인튜닝 (Apple MLX, DiLoCo / ZeRO-2 / Per-FedLoRA) | 2024–2027; B6 | 부분 지원 | Apple Silicon MLX에서 양자화된 베이스 모델 위의 로컬 어댑터 학습은 `basalt` 및 `mlx_lm.lora`에서 완전히 지원됨; [`ZeRO2AdapterTrainer.swift`](../../Sources/BasaltInference/Distributed/ZeRO2AdapterTrainer.swift) 및 [`DiLoCoTrainer.swift`](../../Sources/BasaltInference/Distributed/DiLoCoTrainer.swift) ([#564](https://github.com/goodmai/basalt/issues/564))는 CLI/서버에 연결되어 있지 않으며, Per-FedLoRA / FedMed-LoRA는 구현되지 않음. |

### 5. Wave 12–17 및 `v0.18.0` 양자화 파레토, MACaQ, 업사이클링, 아티팩트 출처 증명 및 실제 가중치 패리티 (2026–2027)

| 기법 / 메커니즘 | 장 (연도) | `basalt` 지원 상태 | `basalt` 내 위치 (심볼, 파일, 이슈) |
|---|---|---|---|
| Apple Silicon 양자화 파레토 및 이상치 캘리브레이션 (Waves 12–17) | 2026; #1214 | 지원됨 | [`QuantizationParetoCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationParetoCore.swift) (`QuantizationParetoAnalyzer`, `vm_stat` 기반 Zero-Swap Watchdog), [`QuantizationPolicyCore.swift`](../../Sources/BasaltCore/Quantization/QuantizationPolicyCore.swift) (`QuantizationPolicyEngine`), [`OutlierCalibrationPass.swift`](../../Sources/BasaltInference/Quantization/OutlierCalibrationPass.swift), [apple-silicon-quantization-pareto-2026.md](../research/apple-silicon-quantization-pareto-2026.md) 및 [`quant_pareto_runner.swift`](../../scripts/quant_pareto_runner.swift) ([#1214](https://github.com/goodmai/basalt/issues/1214), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `.bslt` RFC-001 컨테이너 및 락파일 출처 증명 (`BSL-301`..`BSL-303`) | 2026; RFC-001 | 지원됨 | 16 KiB 정렬 `.bslt` 아티팩트 패키징 및 제로 카피 mmap (`--container bslt`, [`BSLTFormat.swift`](../../Sources/BasaltCore/Artifact/BSLTFormat.swift), [`BSLTContainerIO.swift`](../../Sources/BasaltInference/Artifact/BSLTContainerIO.swift), [`UniversalModelConverter+BSLT.swift`](../../Sources/BasaltInference/Quantization/UniversalModelConverter+BSLT.swift), [RFC-001](../rfc/RFC-001.md)) 및 `basalt lock` / `basalt explain` ([`BasaltLockfile.swift`](../../Sources/BasaltCore/RuntimePlan/BasaltLockfile.swift), [`ExecutionPlanManifest.swift`](../../Sources/BasaltCore/RuntimePlan/ExecutionPlanManifest.swift), [#1225](https://github.com/goodmai/basalt/issues/1225), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| Wave 12–17 모델 및 양자화 패리티 (`Qwen4` MACaQ/MTP/PLE, `Gemma 4`, `Inkling 2`, `GigaChat4`, `Granite Docling V2`, `Unlimited-SVG`) | 2026 | 지원됨 | `Qwen4` MACaQ + 융합 Metal 프리미티브 ([`Qwen4Model.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4Model.swift), [`Qwen4MoePLE.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4MoePLE.swift), `#1205`, `#1232`), `Gemma 4` (`CellGemmaQuantizationGuard`, `MedGemma2RuntimeAdapter`, PV-MACaQ 3.2 bpw), `Inkling 2` P1–P3 (`#650`), `GigaChat4` (`#894`), `GraniteDocling` V2 (`granite_docling_v2`) 및 `DeepSeek-VL2` + `Unlimited-SVG` (`SVGStreamSanityHarness`, `#1235`, `#1239`). |
| 적응형 런타임 및 동적 토폴로지 계획 (`BSL-101..402`) | 2026–2027 | 지원됨 | 양자화/적용된 UMA 예산을 강제하는 `BSL-101` (`TensorTopologyScanner`, `ArchitectureIntrospector`, `BSL-401` 이종 IR), `BSL-103` (`UMACapacityPlanner`, `MemoryGovernor`), `BSL-201` (`DynamicGraphAssembler`, `LazyWeightStore`) 및 `BSL-202` (`AdaptiveKVScheduler`) ([#1217](https://github.com/goodmai/basalt/issues/1217), [#1235](https://github.com/goodmai/basalt/pull/1235), [#1239](https://github.com/goodmai/basalt/pull/1239)). |
| `MACaQ` 융합 Metal 플립 커널 및 3D MoE / W4A4–W4A8 실제 가중치 양자화 (`v0.18.0`) | 2026 | 지원됨 | 융합 Metal 플립 커널, 스케일 불변 수락, E2M1 타이 브레이킹, 3D MoE MACaQ GGUF 역변환, `screenMXFP4`, DiT BF16 `preScale` 및 W4A4/W4A8 폴백 ([`MACaQFlipKernel.swift`](../../Sources/BasaltInference/MACaQ/MACaQFlipKernel.swift), [`MACaQMath.swift`](../../Sources/BasaltInference/MACaQ/MACaQMath.swift), [#1281](https://github.com/goodmai/basalt/pull/1281), [#1282](https://github.com/goodmai/basalt/pull/1282)). |
| `PHOTON` Qwen3 QK-Norm 업사이클링 및 `TS Solver v3 95%` 검증 가능한 숙달 (`v0.18.0`) | 2026 | 지원됨 | `L=1` `recGen`, 희소 캐시 왕복, U-Net 레이어 순서 및 브리지 초기화를 갖춘 Qwen3에서 `PHOTON`으로의 선택적 QK-Norm 업사이클링 ([`PHOTONModel.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONModel.swift), [`PHOTONLevelCache.swift`](../../Sources/BasaltInference/Models/PHOTON/PHOTONLevelCache.swift), [#1273](https://github.com/goodmai/basalt/pull/1273), [#1280](https://github.com/goodmai/basalt/pull/1280)) 및 **TS Solver v3 95%** (95.00% 7-버킷 숙달 `ckpt-95`, [`SolverCommand.swift`](../../Sources/BasaltCLI/SolverCommand.swift), [#1063](https://github.com/goodmai/basalt/issues/1063)–[#1067](https://github.com/goodmai/basalt/issues/1067), [#1278](https://github.com/goodmai/basalt/pull/1278)). |
| `v0.18.0` 실제 가중치 멀티모달 클로저 및 `Qwen4-35B-A3B` PromptCache + `Model X-Ray (Glass-Box)` | 2026 | 지원됨 | `Ideogram-4.6-dev`, `LTX-2.5` (48L DiT + 3D VAE), `Mirage`, `Kandinsky-ImageSR-2.0`, `Magenta-RT3`, `SAM3`, `SAM3DBody`, `UniversalBrain` 및 `Theta-3B`에 대한 실제 가중치 클로저와 `Qwen4-35B-A3B` PromptCache 재사용 및 `Model X-Ray (Glass-Box)` (`xray` / `glassbox`) `ForwardProbe` ([`Qwen4ForwardProbe.swift`](../../Sources/BasaltInference/Models/Qwen4/Qwen4ForwardProbe.swift), [`HybridPrefixSnapshot.swift`](../../Sources/BasaltInference/HybridPrefixSnapshot.swift), [#1254](https://github.com/goodmai/basalt/issues/1254), [#1258](https://github.com/goodmai/basalt/issues/1258), [#1260](https://github.com/goodmai/basalt/issues/1260), [#1284](https://github.com/goodmai/basalt/issues/1284), [#1287](https://github.com/goodmai/basalt/pull/1287), [#1289](https://github.com/goodmai/basalt/pull/1289)). |

**총계 (Waves 12–17 및 `v0.18.0` 기준 업데이트, 2026-12-11): 40개 항목 — 28개 지원됨, 5개 부분 지원, 7개 미지원.**
## **참고문헌**

참고문헌 색인은 본 단행본의 본문이 바탕으로 삼은 **141개의 일차 자료**(2018–2027년 학술 논문, 체계적 서베이, 기술 보고서 및 공개 저장소)를 포함합니다:

> 1. 대규모 언어 모델의 파라미터 효율적 미세 조정: 서베이 — [https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa](https://www.semanticscholar.org/paper/Parameter-efficient-fine-tuning-in-large-language-a-Wang-Chen/d5c4c77fa4504873e7dad8f9e640b81a7161d5aa)  
> 2. (PDF) 파운데이션 모델을 위한 파라미터 효율적 미세 조정 — [https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models](https://www.researchgate.net/publication/388353705_Parameter-Efficient_Fine-Tuning_for_Foundation_Models)  
> 3. Lora: 대규모 언어 모델의 저랭크 적응 - arXiv — [https://arxiv.org/pdf/2106.09685](https://arxiv.org/pdf/2106.09685)  
> 4. QLoRA: 양자화된 LLM의 효율적 미세 조정 - arXiv — [https://arxiv.org/html/2305.14314v1](https://arxiv.org/html/2305.14314v1)  
> 5. 통계적 언어 모델링에서 대규모 언어 모델까지 — [https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub](https://www.preprints.org/frontend/manuscript/6c58c59eaabde03070fc0b3b73fb607e/download_pub)  
> 6. 외부 데이터 소스로 대규모 언어 모델 증강하기 — [https://www.mdpi.com/2673-9585/6/3/13](https://www.mdpi.com/2673-9585/6/3/13)  
> 7. 소형 언어 모델의 지속 가능성과 에너지 효율성 — [https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML](https://www.aimspress.com/article/doi/10.3934/aci.2026009?viewType=HTML)  
> 8. LoRA: 대규모 언어 모델의 저랭크 적응 — [https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092](https://www.semanticscholar.org/paper/LoRA%3A-Low-Rank-Adaptation-of-Large-Language-Models-Hu-Shen/a8ca46b171467ceb2d7652fbfb67fe701ad86092)  
> 9. (PDF) QLoRA: 양자화된 LLM의 효율적 미세 조정 - ResearchGate — [https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs](https://www.researchgate.net/publication/370981726_QLoRA_Efficient_Finetuning_of_Quantized_LLMs)  
> 10. LoRA+: 대형 모델의 효율적 저랭크 적응 — [https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e](https://www.semanticscholar.org/paper/LoRA%2B%3A-Efficient-Low-Rank-Adaptation-of-Large-Hayou-Ghosh/241eefc1bb11e693e0fef6977a65a0a822fb8f5e)  
> 11. 대규모 언어 모델을 위한 메모리 효율적 미세 조정 서베이 — [https://aclanthology.org/2026.tacl-1.43.pdf](https://aclanthology.org/2026.tacl-1.43.pdf)  
> 12. 대형 모델을 위한 파라미터 효율적 미세 조정 - 库阅学术 — [https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608](https://kuluer.com/paper/doi/10.48550/arxiv.2403.14608)  
> 13. 교육을 위한 대규모 언어 모델 미세 조정 연구 — [https://icj-e.org/index.php/ojs/article/view/375](https://icj-e.org/index.php/ojs/article/view/375)  
> 14. (PDF) PEFT 탐구: 방법론, 수식 및 응용 — [https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA](https://www.researchgate.net/publication/408442226_PEFT_unlocked_methodologies_formulas_and_applications_in_efficient_LLM_adaptation_with_a_specific_focus_on_LoRA)  
> 15. 랭크 예산 할당 LoRA 변형에 관한 종합 서베이 — [https://aclanthology.org/2026.findings-emnlp.2430.pdf](https://aclanthology.org/2026.findings-emnlp.2430.pdf)  
> 16. QATFactory: 배포 정렬형 다목적 프레임워크 ... - arXiv — [https://arxiv.org/pdf/2609.39223](https://arxiv.org/pdf/2609.39223)  
> 17. 2026년에 미세 조정이 프롬프트 엔지니어링보다 나은가? - LLM Stats — [https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026](https://llm-stats.com/blog/research/fine-tuning-vs-prompt-engineering-2026)  
> 18. GRPO와 DAPO: 보상 분산이 학습 신호를 제어한다 — [https://diffio.ai/blog/grpo-dapo/](https://diffio.ai/blog/grpo-dapo/)  
> 19. LoRA Soups: 모듈형 스킬 조합 - Emergent Mind — [https://www.emergentmind.com/topics/lora-soups](https://www.emergentmind.com/topics/lora-soups)  
> 20. 확장을 위한 축소: 파라미터 효율적 미세 조정 가이드 — [https://www.alphaxiv.org/abs/2303.15647](https://www.alphaxiv.org/abs/2303.15647)  
> 21. PEFT: LLM을 위한 파라미터 효율적 미세 조정 기법 — [https://huggingface.co/blog/samuellimabraz/peft-methods](https://huggingface.co/blog/samuellimabraz/peft-methods)  
> 22. LoRA-FA: 대규모 ...을 위한 메모리 효율적 저랭크 적응 - arXiv — [https://arxiv.org/html/2308.03303v1](https://arxiv.org/html/2308.03303v1)  
> 23. 텍스트 분류를 위한 범용 언어 모델 미세 조정 — [https://aclanthology.org/P18-1031/](https://aclanthology.org/P18-1031/)  
> 24. ULMFiT: 텍스트 분류를 위한 범용 언어 모델 미세 조정 — [https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf](https://www.ijamst.latticescipub.com/wp-content/uploads/papers/v4i6/E304904061024.pdf)  
> 25. ULMFiT: 범용 언어 모델 미세 조정 | PDF - Scribd — [https://www.scribd.com/document/463287643/1801-06146](https://www.scribd.com/document/463287643/1801-06146)  
> 26. (PDF) 텍스트 분류를 위한 범용 언어 모델 미세 조정 — [https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification](https://www.researchgate.net/publication/334116365_Universal_Language_Model_Fine-tuning_for_Text_Classification)  
> 27. VeRA: 벡터 기반 무작위 행렬 적응 - arXiv — [https://arxiv.org/pdf/2310.11454](https://arxiv.org/pdf/2310.11454)  
> 28. NLP를 위한 파라미터 효율적 전이 학습 — [https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf](https://proceedings.mlr.press/v97/houlsby19a/houlsby19a.pdf)  
> 29. SeMi-LoRA: 분리를 통한 저랭크 적응 향상 ... - IJCAI — [https://ijcai.org/proceedings/2026/671](https://ijcai.org/proceedings/2026/671)  
> 30. 표현을 통한 미세 조정의 파라미터 효율성 향상 — [https://research.monash.edu/files/775801175/775800129-oa.pdf](https://research.monash.edu/files/775801175/775800129-oa.pdf)  
> 31. arXiv:2402.15179v3 [cs.LG] 2024년 6월 2일 — [https://arxiv.org/pdf/2402.15179](https://arxiv.org/pdf/2402.15179)  
> 32. 과제 관련 특징 강화를 적용한 저랭크 적응 — [https://openreview.net/pdf?id=nqiFYh5VOV](https://openreview.net/pdf?id=nqiFYh5VOV)  
> 33. 파운데이션 모델을 위한 파라미터 효율적 미세 조정 - GitHub — [https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md](https://github.com/THUDM/Awesome-Parameter-Efficient-Fine-Tuning-for-Foundation-Models/blob/main/README.md)  
> 34. 파라미터 효율적 미세 조정을 위한 희소성 탐색 — [https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf](https://openreview.net/pdf/42192f55682f2bb63496ee2dde448ee782ab8995.pdf)  
> 35. LoRA: 대규모 언어 모델의 저랭크 적응 - arXiv — [https://arxiv.org/html/2106.09685v2](https://arxiv.org/html/2106.09685v2)  
> 36. LoRA 변형에 관한 통합 연구: 분류 체계, 리뷰, 코드베이스 — [https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation](https://www.researchgate.net/publication/400340640_A_Unified_Study_of_LoRA_Variants_Taxonomy_Review_Codebase_and_Empirical_Evaluation)  
> 37. LoRA: 대규모 언어 모델의 저랭크 적응 - alphaXiv — [https://www.alphaxiv.org/abs/2106.09685](https://www.alphaxiv.org/abs/2106.09685)  
> 38. LoRA & QLoRA: 저예산 LLM 미세 조정: 가이드 | Tensoria — [https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide](https://tensoria.fr/en/blog/lora-qlora-fine-tuning-guide)  
> 39. AdaLoRA: 파라미터 효율적 미세 조정을 위한 적응형 예산 할당 — [https://arxiv.org/html/2303.10512v2](https://arxiv.org/html/2303.10512v2)  
> 40. 저자원 음성 합성을 위한 파라미터 효율적 미세 조정 — [https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf](https://www.isca-archive.org/interspeech_2025/kwon25_interspeech.pdf)  
> 41. LoRA - Hugging Face — [https://huggingface.co/docs/peft/main/en/package_reference/lora](https://huggingface.co/docs/peft/main/en/package_reference/lora)  
> 42. AltLoRA: 저랭크에서의 더 나은 그래디언트 근사를 향하여 — [https://openreview.net/pdf?id=9YNJ03jYsU](https://openreview.net/pdf?id=9YNJ03jYsU)  
> 43. 두 개의 작은 행렬을 학습시켜 거대 모델 조정하기 - Govind Waghmare — [https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf](https://www.govindwaghmare.me/papers/pdf/lora-low-rank-adaptation.pdf)  
> 44. LoRA: LLM을 위한 효율적 적응 | PDF - Scribd — [https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685](https://www.scribd.com/document/640655468/LORA-LOW-RANK-ADAPTATION-OF-LARGE-LANGUAGE-MODELS-2106-09685)  
> 45. 경량 대규모 언어 모델의 파라미터 효율적 미세 조정 기법 — [https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions](https://www.ijsrtjournal.com/article/parameter-efficient-fine-tuning-technique-in-lightweight-large-language-models-a-comprehensive-review-of-architectures-techniques-applications-challenges-and-future-directions)  
> 46. 최적 양자화를 사용한 LoRA 기반 파라미터 효율적 미세 조정 — [https://openreview.net/pdf?id=v4Bl6tfaaO](https://openreview.net/pdf?id=v4Bl6tfaaO)  
> 47. Trans-LoRA: 데이터 없는 전이 가능 파라미터 효율적 적응을 향하여 — [https://neurips.cc/virtual/2024/poster/94447](https://neurips.cc/virtual/2024/poster/94447)  
> 48. 최적 ...을 사용한 LoRA 기반 파라미터 효율적 미세 조정 — [https://openreview.net/pdf?id=nYyCgHzStF](https://openreview.net/pdf?id=nYyCgHzStF)  
> 49. 1 서론 - arXiv — [https://arxiv.org/html/2610.37206v1](https://arxiv.org/html/2610.37206v1)  
> 50. 사후 학습: RLHF, DPO, 그리고 프론티어를 구축하는 요소 — [https://blog.prompt20.com/posts/post-training-rlhf-dpo/](https://blog.prompt20.com/posts/post-training-rlhf-dpo/)  
> 51. 언어 모델의 정렬 방법: 머신러닝 ... — [https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf](https://icml.cc/media/icml-2025/Slides/40005_OUy4ZIT.pdf)  
> 52. 언어 모델의 정렬 방법 | PDF - Scribd — [https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models](https://www.scribd.com/document/1078086760/Alignment-Methods-for-Language-Models)  
> 53. (PDF) Bayesian-LoRA: LoRA 기반 파라미터 효율적 미세 조정 — [https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates](https://www.researchgate.net/publication/381580163_Bayesian-LoRA_LoRA_based_Parameter_Efficient_Fine-Tuning_using_Optimal_Quantization_levels_and_Rank_Values_trough_Differentiable_Bayesian_Gates)  
> 54. 적응형 저랭크 적응에 대한 베이지안 해석 — [https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf](https://publications.idiap.ch/attachments/papers/2025/Chen_ICASSP_2025.pdf)  
> 55. ElaLoRA: 효율적인 ...을 위한 탄력적·학습 가능 저랭크 적응 — [https://arxiv.org/html/2504.00254](https://arxiv.org/html/2504.00254)  
> 56. 파라미터 ...을 위한 QLoRA와 AdaLoRA의 비교 평가 — [https://journals.adbascientific.com/aiapp/article/download/111/108/1416](https://journals.adbascientific.com/aiapp/article/download/111/108/1416)  
> 57. AdaLoRA - Hugging Face — [https://huggingface.co/docs/peft/package_reference/adalora](https://huggingface.co/docs/peft/package_reference/adalora)  
> 58. PRILoRA: 가지치기 및 랭크 증가형 저랭크 적응 — [https://aclanthology.org/2024.findings-eacl.18.pdf](https://aclanthology.org/2024.findings-eacl.18.pdf)  
> 59. arXiv:2401.11316v1 [cs.CL] 2024년 1월 20일 — [https://arxiv.org/pdf/2401.11316](https://arxiv.org/pdf/2401.11316)  
> 60. QLoRA: 양자화된 LLM의 효율적 미세 조정 - alphaXiv — [https://www.alphaxiv.org/abs/2305.14314](https://www.alphaxiv.org/abs/2305.14314)  
> 61. 대규모 언어 모델을 위한 LoRA 미세 조정 인식 양자화 — [https://arxiv.org/html/2310.08659v1](https://arxiv.org/html/2310.08659v1)  
> 62. RA-LoRA: ...을 위한 랭크 적응형 파라미터 효율적 미세 조정 — [https://aclanthology.org/2024.findings-acl.933.pdf](https://aclanthology.org/2024.findings-acl.933.pdf)  
> 63. ...을 위한 랭크 비민감 LoRA 기반 양자화 오차 보상 — [https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145](https://ojs.aaai.org/index.php/AAAI/article/view/33990/36145)  
> 64. LoRA-FA: 대규모 언어 ...을 위한 메모리 효율적 저랭크 적응 — [https://openreview.net/forum?id=RbKThNNFxr](https://openreview.net/forum?id=RbKThNNFxr)  
> 65. 저랭크 적응에서 크기의 우선성 - arXiv — [https://arxiv.org/html/2507.06558v2](https://arxiv.org/html/2507.06558v2)  
> 66. 파라미터 효율적 미세 조정의 범주론적 아틀라스 - arXiv — [https://arxiv.org/html/2610.12728v1](https://arxiv.org/html/2610.12728v1)  
> 67. LongLoRA: 장문맥 대규모 언어 모델의 효율적 미세 조정 — [https://arxiv.org/pdf/2309.12307](https://arxiv.org/pdf/2309.12307)  
> 68. LongLoRA: 장문맥 대규모 언어 모델의 효율적 미세 조정 — [https://www.alphaxiv.org/abs/2309.12307](https://www.alphaxiv.org/abs/2309.12307)  
> 69. GitHub - sarvechqadir/LongLora — [https://github.com/sarvechqadir/LongLora](https://github.com/sarvechqadir/LongLora)  
> 70. TIES-MERGING: 모델 병합 시 간섭 해결 - NIPS — [https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2023/file/1644c9af28ab7916874f6fd6228a9bcf-Paper-Conference.pdf)  
> 71. TIES-Merging: 모델 병합 시 간섭 해결 — [https://www.alphaxiv.org/abs/2306.01708](https://www.alphaxiv.org/abs/2306.01708)  
> 72. LoRA & QLoRA로 미세 조정하기 - 기초부터 배우는 AI 엔지니어링 — [https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora](https://aiengineeringfromscratch.com/learn/llm-engineering/fine-tuning-lora)  
> 73. Arcee의 MergeKit: 대규모 언어 모델 병합을 위한 툴킷 — [https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models](https://www.researchgate.net/publication/386189130_Arcee's_MergeKit_A_Toolkit_for_Merging_Large_Language_Models)  
> 74. LoRA - PEFT - Hugging Face — [https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora](https://huggingface.co/docs/peft/v0.12.0/en/package_reference/lora)  
> 75. TIES-Merging: 강건한 모델 통합 - Emergent Mind — [https://www.emergentmind.com/topics/ties-merging](https://www.emergentmind.com/topics/ties-merging)  
> 76. DoRA: 가중치 분해 저랭크 적응 - arXiv — [https://arxiv.org/pdf/2402.09353](https://arxiv.org/pdf/2402.09353)  
> 77. DoRA 소개: 미세 조정을 위한 고성능 LoRA 대안 — [https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)  
> 78. DoRA: 가중치 분해 저랭크 적응 — [https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf](https://self-supervised.cs.jhu.edu/fa2024/files/presentations/11-5-Adaptation-Guan-Bafna.pdf)  
> 79. DoRA: 가중치 분해 저랭크 적응 [빠른 리뷰] — [https://liner.com/review/dora-weightdecomposed-lowrank-adaptation](https://liner.com/review/dora-weightdecomposed-lowrank-adaptation)  
> 80. DoRA가 LORA를 능가하다: 가중치 분해의 새로운 지평 — [https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c](https://medium.com/@az.tayyebi/dora-surpasses-lora-a-new-frontier-in-weight-decomposed-low-rank-adaptation-c0602a3c060c)  
> 81. DoRA: 가중치 분해 저랭크 적응 - GitHub — [https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bn/liu24bn.pdf)  
> 82. 미세 조정과 저랭크 적응: 모델 변경에 관한 독본 — [https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/](https://www.secsig.org/research-library/artificial-intelligence/fine-tuning-and-lora/)  
> 83. RoRA: 랭크 적응의 신뢰성 최적화를 통한 LLM 효율적 미세 조정 — [https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation](https://www.researchgate.net/publication/387862957_RoRA_Efficient_Fine-Tuning_of_LLM_with_Reliability_Optimization_for_Rank_Adaptation)  
> 84. DoRA: 가중치 분해 저랭크 적응 - Shih-Yang Liu — [https://nbasyl.github.io/DoRA-project-page/](https://nbasyl.github.io/DoRA-project-page/)  
> 85. LoRA+: 대형 모델의 효율적 저랭크 적응 | alphaXiv — [https://www.alphaxiv.org/abs/2402.12354](https://www.alphaxiv.org/abs/2402.12354)  
> 86. LoRA+: 대형 모델의 효율적 저랭크 적응 - OpenReview — [https://openreview.net/pdf?id=NEv8YqBROO](https://openreview.net/pdf?id=NEv8YqBROO)  
> 87. GitHub - nikhilgsh/loraplus — [https://github.com/nikhil-ghosh-berkeley/loraplus](https://github.com/nikhil-ghosh-berkeley/loraplus)  
> 88. PiSSA: 주 특잇값 및 특이벡터 적응 — [https://github.com/GraphPKU/PiSSA](https://github.com/GraphPKU/PiSSA)  
> 89. 저랭크 적응에서의 직교정규 정규화 — [https://openreview.net/pdf?id=qE5RqmebGG](https://openreview.net/pdf?id=qE5RqmebGG)  
> 90. OLoRA: 대규모 언어 모델의 직교정규 저랭크 적응 — [https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models](https://www.researchgate.net/publication/381158048_OLoRA_Orthonormal_Low-Rank_Adaptation_of_Large_Language_Models)  
> 91. SALTQ: ...을 위한 현저성 할당 저비트 학습 가능성 — [https://openreview.net/pdf?id=2lYGsmAKvN](https://openreview.net/pdf?id=2lYGsmAKvN)  
> 92. LoRA · Hugging Face - Hugging Face 문서 — [https://hugging-face.cn/docs/peft/developer_guides/lora](https://hugging-face.cn/docs/peft/developer_guides/lora)  
> 93. 사전 학습 보존을 위해 LoRA 초기화 공간을 극한으로 밀어붙이기 — [https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569](https://ojs.aaai.org/index.php/AAAI/article/view/40608/44569)  
> 94. Aochuan Chen - Google Scholar — [https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en](https://scholar.google.com/citations?user=7pY-Ie8AAAAJ&hl=en)  
> 95. 파라미터 효율적 미세 조정을 위한 세분화 저랭크 적응 — [https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning](https://www.researchgate.net/publication/411800287_GraLoRA_Granular_Low-Rank_Adaptation_for_Parameter-Efficient_Fine-Tuning)  
> 96. 메모리 효율적 LLM 학습 - GALORE - OpenReview — [https://openreview.net/pdf?id=AzqPyO22zt](https://openreview.net/pdf?id=AzqPyO22zt)  
> 97. 그래디언트 저랭크 투영을 통한 메모리 효율적 LLM 학습 — [https://arxiv.org/html/2403.03507](https://arxiv.org/html/2403.03507)  
> 98. 메모리 효율적 LLM 학습을 위한 적응형 그래디언트 랭크와 모멘트 — [https://openreview.net/pdf?id=LvNROciCne](https://openreview.net/pdf?id=LvNROciCne)  
> 99. Daily Papers - Hugging Face — [https://huggingface.co/papers?q=RL-tuned%20LoRA](https://huggingface.co/papers?q=RL-tuned%20LoRA)  
> 100. Chenyu Zhu - 홈페이지 — [https://zcy233035.github.io/](https://zcy233035.github.io/)  
> 101. GRPO가 실제로 모델을 업데이트하는 방식 - DEV Community — [https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0](https://dev.to/tisha/how-grpo-actually-updates-a-model-1hf0)  
> 102. GRPO 트레이너 - Hugging Face — [https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer](https://huggingface.co/docs/trl/v0.25.0/en/grpo_trainer)  
> 103. 인간 피드백 기반 강화 학습 - arXiv — [https://arxiv.org/html/2504.12501v12](https://arxiv.org/html/2504.12501v12)  
> 104. 점별 회귀와 정확한 분배 함수를 활용한 정렬 — [https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf](https://papers.nips.cc/paper_files/paper/2025/file/94840c41497ead6a84f493f029eba7fa-Paper-Conference.pdf)  
> 105. SimPO: 참조 모델 없는 단순 선호도 최적화 — [https://openreview.net/forum?id=3Tzcot1LKb](https://openreview.net/forum?id=3Tzcot1LKb)  
> 106. 참조 모델 없는 보상을 활용한 단순 선호도 최적화 - NIPS — [https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html](https://papers.nips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract-Conference.html)  
> 107. ORPO(승산비 선호도 최적화)란 무엇인가? - Innoline — [https://innoline.ai/en/glossary/orpo/](https://innoline.ai/en/glossary/orpo/)  
> 108. LoRA 전문가 혼합을 위한 하이브리드 라우팅 — [https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344](https://ojs.aaai.org/index.php/AAAI/article/download/40383/44344)  
> 109. LoRA Soups: 실용적 스킬 조합 과제를 위한 LoRA 병합 — [https://www.alphaxiv.org/abs/2410.13025](https://www.alphaxiv.org/abs/2410.13025)  
> 110. LORA: 효율적이고 효과적인 저랭크 적응 — [https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/7b434657e8b8c3bfbf1d61d6e0026f90-Paper-Conference.pdf)  
> 111. LRAgent: 다중 LoRA LLM 에이전트를 위한 효율적 KV 캐시 공유 — [https://arxiv.org/html/2602.01053v2](https://arxiv.org/html/2602.01053v2)  
> 112. 2026년 LLM 미세 조정: LoRA, QLoRA, DPO, GRPO - Future AGI — [https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/](https://futureagi.com/blog/fine-tuning-llms-unlocking-peak-performance/)  
> 113. DAPO: 대규모 오픈소스 LLM 강화 학습 시스템 — [https://arxiv.org/pdf/2503.14476](https://arxiv.org/pdf/2503.14476)  
> 114. SeedLoRA: 효율적 LLM 미세 조정을 위한 융합 접근법 — [https://icml.cc/virtual/2025/poster/46328](https://icml.cc/virtual/2025/poster/46328)  
> 115. Lora Qlora 레시피 (A등급) - Claude Skill - Skills Directory — [https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes](https://www.skillsdirectory.com/skills/thedixitjain-lora-qlora-recipes)  
> 116. 확장 초록 - CS 224R 심층 강화 학습 — [https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf](https://cs224r.stanford.edu/projects/pdfs/Mark%20William%20Gernitis%20submission_416285813/Final_Report_3.pdf)  
> 117. GRPO 미세 ...에서 저랭크 어댑터와 정책 안정성의 연결 — [https://www.merl.com/publications/docs/TR2026-092.pdf](https://www.merl.com/publications/docs/TR2026-092.pdf)  
> 118. 한 물리학도가 단지 에이전트에게 프롬프트를 입력해 최첨단 RL 연구를 재현한 방법 — [https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926](https://medium.com/@amberljc/how-i-reproduced-cutting-edge-lora-research-from-thinking-machines-lab-by-just-prompting-the-agent-cbbe04c7d926)  
> 119. NeMo - chrislabs.ai — [https://www.chrislabs.ai/nvidia-software/nemo](https://www.chrislabs.ai/nvidia-software/nemo)  
> 120. arXiv:2504.00254v1 [cs.LG] 2025년 3월 31일 — [https://arxiv.org/pdf/2504.00254?](https://arxiv.org/pdf/2504.00254?)  
> 121. 저랭크 적응에서 크기의 우선성 - OpenReview — [https://openreview.net/forum?id=s4LnWgjacg](https://openreview.net/forum?id=s4LnWgjacg)  
> 122. (PDF) LoRAFusion: LLM을 위한 효율적 LoRA 미세 조정 — [https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs](https://www.researchgate.net/publication/396093963_LoRAFusion_Efficient_LoRA_Fine-Tuning_for_LLMs)  
> 123. 단순 프롬프트 최적화: 복잡한 ...의 필요성 재고하기 - arXiv — [https://arxiv.org/html/2608.27266v1](https://arxiv.org/html/2608.27266v1)  
> 124. GEPA: 에이전트형 AI를 위한 판도를 바꾸는 DSPy 옵티마이저 — [https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/](https://shashikantjagtap.net/gepa-the-game-changing-dspy-optimizer-for-agentic-ai/)  
> 125. 미세 조정과 프롬프트 최적화: 함께 쓸 때 더 효과적인 두 단계 — [https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together](https://www.researchgate.net/publication/386199911_Fine-Tuning_and_Prompt_Optimization_Two_Great_Steps_that_Work_Better_Together)  
> 126. NVFP4가 AI 학습과 추론을 가속화하는 3가지 방법 — [https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/](https://developer.nvidia.com/blog/3-ways-nvfp4-accelerates-ai-training-and-inference/)  
> 127. 2027년 LLM용 최고의 GPU | 추론, 미세 조정, 학습 — [https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/](https://hostkey.com/blog/231-how-to-choose-a-gpu-for-llms-in-2027-inference-fine-tuning-and-training/)  
> 128. AMD MLPerf Training v6.1 결과 심층 기술 분석 — [https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html)  
> 129. 학습 가능 랭크를 활용한 파라미터 효율적 미세 조정 - arXiv — [https://arxiv.org/html/2606.04325v1](https://arxiv.org/html/2606.04325v1)  
> 130. Shih-Yang Liu | alphaXiv — [https://www.alphaxiv.org/@shih-yang-liu](https://www.alphaxiv.org/@shih-yang-liu)  
> 131. 양자화, LoRA 및 서빙: 2025년 LLM 배포 가이드 — [https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/](https://datacouch.io/blog/quantization-lora-serving-efficient-llm-deployment-guide/)  
> 132. 장기 수평선 AI 에이전트를 위한 문맥 압축: 생애주기 — [https://www.preprints.org/manuscript/202607.0924](https://www.preprints.org/manuscript/202607.0924)  
> 133. ChunkKV: 효율적인 ...을 위한 의미 보존 KV 캐시 압축 — [https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference](https://www.researchgate.net/publication/411791924_ChunkKV_Semantic-Preserving_KV_Cache_Compression_for_Efficient_Long-Context_LLM_Inference)  
> 134. PatchKV: KV 캐시의 가중치 공간 보상 - arXiv — [https://arxiv.org/html/2609.39329](https://arxiv.org/html/2609.39329)  
> 135. LLM(대규모 언어 모델) 면접 질문 Top 20: [2026] — [https://www.techinterview.net/questions/large-language-models-interview-questions](https://www.techinterview.net/questions/large-language-models-interview-questions)  
> 136. 미세 조정이 프롬프팅을 앞서는 시점은? 정확도 및 ... — [https://openreview.net/pdf?id=DONjzNvUq2](https://openreview.net/pdf?id=DONjzNvUq2)  
> 137. 2026년 Apple MLX: Mac용 로컬 AI 개발자 가이드 — [https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)  
> 138. MacBook에서 나만의 LLM 학습시키기: MLX 미세 조정 가이드 — [https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a](https://medium.com/@dummahajan/train-your-own-llm-on-macbook-a-15-minute-guide-with-mlx-6c6ed9ad036a)  
> 139. 파라미터 효율적 LoRA 기법에 기반한 대규모 언어 모델의 효율적 미세 조정 — [https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques](https://www.researchgate.net/publication/400517693_Efficient_Fine-tuning_of_Large_Language_Models_Based_on_Parameter-efficient_LoRA_Techniques)  
> 140. 파라미터 ...을 위한 헵 규칙 기반 양방향 랭크 적응 — [https://aclanthology.org/2026.findings-acl.954.pdf](https://aclanthology.org/2026.findings-acl.954.pdf)  
> 141. arXiv:2308.12043v1 [cs.CL] 2023년 8월 23일 — [https://arxiv.org/pdf/2308.12043](https://arxiv.org/pdf/2308.12043)
