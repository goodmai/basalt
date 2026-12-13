# 대규모 언어 모델의 사후 학습 가중치 공간 수술: 지식 편집, 전문가 및 라우터 어블리터레이션, 제어된 언러닝과 구조적 파라미터 축소

대규모 언어 모델(LLM)의 사후 학습 파라미터 공간 제어는 2026년 12월 기준 신경망의 사실적 연관성, 행동적 제약 및 구조적 위상을 전체 재학습 없이도 방향성 있게 변경할 수 있는 통합된 계산 학문 분야를 형성하였다. 학습된 트랜스포머에 대한 모든 국소적 또는 구조적 개입—사실의 국소적 덮어쓰기, 거부 메커니즘 비활성화(어블리터레이션), 학습 데이터셋 흔적의 선택적 제거(기계 언러닝), 또는 파라미터 압축(프루닝 및 텐서 축소)—은 $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$ 형태의 가중치 텐서에 대한 연산자 합성으로 귀결되며, 여기서 가법적 섭동 $\Delta$, 투영 연산자 $\Pi$, 희소 마스크 $M_{\text{prune}}$, 양자화 연산자 $\mathcal{Q}$는 잔차 스트림 활성화의 공통 공간에서 작용한다. 본 단행본은 유엔의 6개 공식 언어(영어, 러시아어, 중국어, 프랑스어, 스페인어, 아랍어)와 일본어 및 포르투갈어로 작성된 동료 심사 논문 및 프리프린트 자료를 바탕으로, 밀집 트랜스포머와 희소 전문가 혼합(Mixture-of-Experts, MoE) 아키텍처에 대해 이 네 가지 방향의 수학적 체계, 알고리즘 메커니즘, 그리고 경험적 한계를 체계화한다.

경험적 결과에 대한 종단적 종합 분석은 사후 학습 가중치 수술의 세 가지 근본적인 법칙을 드러낸다. 첫째, 엄격한 기하학적 불변량 없는 국소적 파라미터 덮어쓰기는 스트리밍 확장 시 내부 표현의 일관성을 파괴한다. 1세대 편집 기법(ROME, MEMIT)은 순차적 단일 사실 입력 시 수정 대상 레이어의 $L_2$-드리프트 누적으로 인해 100–4000회의 편집 이후 점진적 성능 저하에서 파국적 붕괴로의 상전이를 겪는다. 보존되는 키의 좌영공간으로 섭동을 직교 투영하는 방식(AlphaEdit, MoEEdit)은 최대 2000회의 연속 편집 규모에서 1차 간섭을 억제하지만, 분기의 비선형 사후 정규화(Gemma-2의 `post_feedforward_layernorm` 등)를 갖춘 아키텍처에서는 수학적 보장을 상실하며, 은닉 표현의 이방성으로 인해 유형론적으로 거리가 먼 언어 간에는 취약한 교차 언어 전이를 보인다. 둘째, 희소 MoE 모델에서는 동적 라우팅이 '최적화 지름길'(alignment/unlearning shortcut)을 생성한다. 안전 정렬과 기계 언러닝 모두에서 그래디언트 업데이트가 전문가 자체를 수정하는 대신 라우터 가중치를 재구성함으로써, 위험하거나 사적인 지식이 비활성 전문가 내부에 손상 없이 그대로 남아 있게 되며, 이는 강제 라우팅(Expert Forcing) 및 거부 뉴런의 표적 마스킹(GateBreaker — 뉴런의 2.9% 미만을 영으로 마스킹하는 것만으로 8개 MoE 모델의 평균 공격 성공률이 7.4%에서 64.9%로 상승함)에 취약해진다. 셋째, 파라미터 수정 연산자와 축소 연산자는 비가환적이다. 작은 학습률로 수행되는 근사 언러닝은 손실 함수의 좁고 곡률이 큰 최솟값으로 수렴하므로, 후속 4비트 양자화가 가중치의 미세한 이동을 원래 양자화 셀로 반올림하여 되돌림으로써 '삭제된' 지식의 평균 최대 83%를 복원하며, 프루닝의 영 마스크는 지워진 개념의 저랭크 행렬 복원을 위한 부채널을 형성한다.

본 단행본은 각 메커니즘의 방정식 유도, 계산 복잡도 분석 및 경계 조건 고찰을 담은 이론·메커니즘 핵심부(제1–5장)와, 다중 패널 경험적 그래프(부록 A), 아키텍처 및 기하학적 다이어그램(부록 B), Python/PyTorch 기반 알고리즘 소프트웨어 구현(부록 C), 그리고 8개 언어권의 다국어 용어 및 학술 총람(부록 D)을 제시하는 네 개의 응용 섹션(부록 A–D)으로 구성된다.
## 제1장. 국소적 및 전역적 가중치 편집: 랭크-1 연상 메모리에서 영공간 투영 및 MoE 텐서 업데이트까지

### 1.1. 인과 추적과 선형 연상 메모리로서의 FFN: ROME, MEMIT 및 PMET 형식론

'먼저 국소화하고, 그다음 편집하라'(locate-then-edit) 패러다임은 자기회귀 트랜스포머의 2계층 퍼셉트론(FFN / MLP)을 '키 — 값(key–value)' 형태의 선형 연상 메모리로 해석하는 관점에 기반한다. 표준 디코더에서 계층 $l$의 토큰 $t$의 은닉 상태는 가산적 잔차 스트림(residual stream)을 따라 업데이트된다:

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ 또는 현대의 SwiGLU 아키텍처에서는 $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$ 형태를 취하며, 여기서 $\gamma(\cdot)$는 계층 정규화를 나타내고, 비선형 활성화 후 벡터 $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$는 정보 '키'의 역할을 하며, 출력 행렬 $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$은 이를 '값' 벡터 $m_t^{(l)}$로 사상한다.

사실적 트리플렛 $(s, r, o)$(주체 $s$, 관계 $r$, 객체 $o$)의 인출을 매개하는 노드를 식별하기 위해, Meng과 공저자들은 매개 분석(mediation analysis)에 기반한 인과 추적(causal tracing) 절차를 도입하였다. 신경망은 세 가지 상태에서 실행된다. '깨끗한(clean)' 실행은 목표 객체의 기준 확률 $P[o]$를 제공하며, 주체 토큰의 입력 임베딩 $h_i^{(0)}$에 가우시안 노이즈 $\epsilon \sim \mathcal{N}(0, \nu)$를 추가한 '노이즈가 주입된(corrupted)' 실행은 확률을 $P^*[o]$로 낮추어 총 효과 $\text{TE} = P[o] - P^*[o]$를 정의한다. 세 번째인 '복원된(restored)' 실행은 노이즈가 주입된 입력을 유지한 채 단일 은닉 상태 $h_i^{(l)}$의 깨끗한 값을 되돌려 놓음으로써 간접 인과 효과(Indirect Effect, IE)를 측정한다:

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ 사실 표본 전체에 대해 IE를 평균 내면, 주체 이름 $S$의 마지막 토큰 위치에서 중간 계층 MLP에 인과적 기여가 고도로 집중되어 있음이 드러난다. 이 관찰을 바탕으로 Rank-One Model Editing (ROME) 기법은 최소 제곱 오차 $\min_W \|WK - V\|_F^2$의 의미에서 이미 $n$개의 쌍 $(K, V)$를 저장하고 있는 행렬 $W$(정규 방정식 $W K K^\top = V K^\top$를 만족함) 위에 새로운 쌍 $(k^*, v^*)$를 삽입하는 과정을 선형 등식 제약 조건 $\hat{W} k^* = v^*$를 갖는 제약 최적화 문제로 정식화한다. 라그랑주 승수 벡터 $\Lambda \in \mathbb{R}^{d_{\text{model}}}$를 갖는 라그랑주 함수는 다음과 같이 작성된다:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ $\hat{W}$에 대한 편미분을 0으로 두면 $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$을 얻는다. 섭동이 없는 항등식 $W K K^\top = V K^\top$를 빼고, 키의 대칭 비특이 비중심 공분산을 $C = K K^\top$(일반 텍스트 표본으로부터 $\lambda \mathbb{E}_k[k k^\top]$로 경험적 추정)로 표기하면 랭크-1 해석적 업데이트가 도출된다:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ 키 $k^*$는 문맥 불변성을 위해 무작위 텍스트 접두사 집합에 대한 활성화를 평균하여 계산하며, 목표 벡터 $v^*$는 주체 $s$의 본질적 속성을 보존하기 위한 KL 발산 정규화와 함께 새로운 객체 $o^*$의 예측에 대한 교차 엔트로피 손실의 경사 최적화를 통해 구한다. 한편, 후속 기계론적 해석 가능성 연구(Hase 외, NeurIPS 2023)는 중요한 방법론적 미묘함을 밝혀냈다. 특정 계층의 인과 효과 IE의 크기는 해당 계층에서의 가중치 편집 성공률과 약한 상관관계를 보인다는 것이다. 편집 계층의 선택은 잔차 스트림으로의 주입이 선형적으로 해결 가능하도록 하는 데 결정적이지만, 사실적 지식 자체는 국소화된 노드보다 신경망 전반에 더 넓게 분산되어 있다.

단일 계층의 랭크-1 보정은 수천 개의 사실을 동시에 기록할 때 단일 행렬의 노름(norm)에 과부하를 주므로, Mass-Editing Memory in a Transformer (MEMIT) 알고리즘은 $u$개의 새로운 연상 쌍 $(K_1, M_1)$으로 구성된 배치에 대한 업데이트를 일련의 핵심 계층 $\mathcal{R} = \{l_1, \dots, l_L\}$에 분산시킨다. 증분 $\Delta = \hat{W} - W_0$에 대한 총 오차 $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$의 최소화는 블록 정규 방정식 $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$로 귀결되며, 여기서 $W_0 K_0 K_0^\top = M_0 K_0^\top$를 고려하면 각 계층 $l \in \mathcal{R}$에 대한 닫힌 형태 공식이 도출된다:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ 최상위 핵심 계층 $L$에서의 최적화를 통해 구한 목표 잔차 스트림 이동 벡터 $\delta_i = z_i - h_i^{(L)}$는 하위 행렬들이 수정됨에 따라 입력 키 $K_l$을 아래에서 위로 순차적으로 재계산하면서 $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$와 같이 계층들에 분배된다. GPT-J (6B) 모델에서 zsRE 10,000건 편집의 단일 일괄 배치 테스트에서 MEMIT은 통합 점수 50.7(효율성 96.7%, 패러프레이즈 일반화 89.7%, 특이성 26.6%)을 달성한 반면, ROME은 특이성이 0.9%로 붕괴하면서 점수가 2.6으로 저하된다(부록 А.1의 가운데 패널 참조).

이 체계에 대한 아키텍처적 정교화는 Precise Model Editing in a Transformer (PMET, Li 외) 기법에서 제안되었다. MEMIT에서는 문맥 추출 메커니즘으로 작동하는 다중 헤드 자기 어텐션(MHSA)의 병렬적 기여에도 불구하고, 트랜스포머 블록 은닉 상태의 목표 이동량 전체가 FFN 가중치에 기록된다. PMET은 트랜스포머 컴포넌트와 MHSA의 은닉 상태를 공동으로 최적화하지만, 잔차의 균등 분할을 핵심 계층을 따른 제곱근 법칙 분배로 대체하여 오직 FFN 자체의 목표 성분에 대해서만 FFN 가중치를 업데이트한다. 원저자 연구의 비교 분석에 따르면, GPT-J (6B)에서 10,000건의 CounterFact 반사실적 편집에 대해 PMET은 효율성을 99.5%, 일반화를 92.8%로 향상시켰으며(특이성이 소폭 감소한 가운데 MEMIT의 98.9% 및 88.6% 대비), GPT-NeoX (20B) 모델에서는 일반화를 82.2%에서 89.4%로 증가시킨다. 중국 학술 정기간행물에 반영된 매개변수 효율적 편집의 인접 갈래에서, RoseLoRA 기법은 저랭크 적응 행렬 내부에 선택적 희소 업데이트를 도입하여 국소적 편집이 사전 학습된 계층의 모든 매개변수로 희석되는 것을 방지한다.

### 1.2. 전역적 태스크 연산과 메타 그래디언트 편집기: Task Arithmetic 및 MEND

개별 사실 트리플렛을 덮어쓰는 것과 달리, 가중치 공간에서의 행동 및 도메인 기술에 대한 전역적 편집은 태스크 벡터 연산(Task Arithmetic, Ilharco 외, ICLR 2023)을 통해 구현된다. 사전 학습된 모델 $\theta^{\text{pre}} \in \mathbb{R}^P$와 태스크 $t$에 대해 미세 조정된 모델 $\theta_t^{\text{ft}}$에 대해, 태스크 벡터는 방향성 이동 $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$로 정의된다. 이러한 벡터들에 대한 선형 연산을 통해 다중 태스크 체크포인트를 구성하고($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), 벡터 유추를 통해 제로샷(zero-shot) 방식으로 역량을 전이하며, 부호 반전($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$)을 통해 원치 않는 기술을 선택적으로 억제할 수 있다. 저자들의 실험에서 유해성 벡터의 차감은 언어의 유창성을 유지하면서 GPT-2 모델의 유해 생성 비율을 6배 감소시켰으며(4.8%에서 0.8%로), CLIP 모델에서 주제별 벡터의 부정은 대조군 ImageNet 세트에서 단지 1–2%의 정확도 손실만으로 목표 태스크의 정확도를 평균 45.8%p 감소시켰고, 편집의 선택성은 모델 규모가 커짐에 따라 단조 증가하였다.

비선형 신경망 가중치의 선형 덧셈이 정당화되는 근본적 조건은 Ortiz-Jimenez와 공저자들(NeurIPS 2023)에 의해 신경망 접선 커널(Neural Tangent Kernel, NTK) 형식론을 통해 규명되었다. 태스크 연산은 가중치 얽힘 해소(weight disentanglement) 속성이 충족될 때 파괴적 간섭 없이 작동한다. 즉, 매개변수 공간의 서로 다른 방향 $\tau_t$들이 해당 태스크의 지지 영역에 대응하는 함수 공간의 공간적으로 분리된 영역에서 신경망 출력을 변화시킬 때 성립한다. 미세 조정 시 $\theta^{\text{pre}}$ 주변의 접공간에서 모델을 명시적으로 선형화하면 NTK 고유 함수의 공간적 국소화가 강화되고, 다수의 태스크 벡터를 결합할 때 발생하는 상호 기술 파괴가 크게 억제된다.

전역적 경사 하강 스텝과 해석적 최소제곱법(OLS) 해의 중간 지점에는 하이퍼네트워크 기반 그래디언트 분해 기법인 MEND(Model Editor Networks with Gradient Decomposition, Mitchell 외, ICLR 2022)가 위치한다. 그래디언트 행렬 $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$을 동일한 크기의 보정된 업데이트로 매핑하는 메타 네트워크를 직접 학습하려면 가중치 수에 대해 이차적인 메모리 용량이 필요할 것이다. MEND는 단일 예제에 대한 선형 계층 그래디언트의 랭크-1 인수분해 항등식을 활용한다:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ 여기서 $u_\ell \in \mathbb{R}^{d_{\text{in}}}$은 계층의 입력 벡터이고, $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$은 계층 출력에 대한 역전파 그래디언트이다. 연결(concatenation) $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$은 하이퍼네트워크 $g_\ell$의 입력 차원을 $d^2$에서 $2d$로 축소시킨다. 네트워크 $g_\ell$ 자체는 저랭크 행렬, 잔차 연결, 그리고 (FiLM 계층 원리에 따른) 계층별 스케일 벡터 $s_\ell$ 및 이동 벡터 $o_\ell$을 갖춘 소형 2계층 퍼셉트론으로 매개변수화되며, 이를 통해 트랜스포머의 모든 계층 간에 단 두 세트의 편집기 매개변수만을 공유할 수 있다. 기반 모델의 헤시안(Hessian)을 계산하지 않고도 메타 표본에서 무작위 입력 $x_{\text{loc}}$에 대한 편집 교차 엔트로피 손실과 국소성 KL 발산의 조합을 최소화하도록 학습함으로써, MEND는 단 한 번의 순전파로 원시 그래디언트를 국소화된 랭크-1 업데이트 $\tilde{\nabla}_{W_\ell}$로 변환한다.

### 1.3. 스트리밍 편집에서의 2단계 붕괴와 좌영공간 투영 (AlphaEdit)

1세대 기법들의 심각한 취약점은 단일 테스트에서 모델이 일련의 연쇄 업데이트 $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$를 거치는 순차적 스트리밍 편집(sequential editing)으로 전환할 때 드러난다. Gupta, Rao 및 Anumanchipalli(ACL 2024 Findings)는 기반 모델 GPT2-XL (1.5B) 및 GPT-J (6B)에서 CounterFact 사실을 한 번에 하나씩 순차적으로 입력할 때 ROME과 MEMIT이 두 단계의 붕괴를 겪음을 경험적으로 입증하였다. 즉, 이전에 반영된 편집 내용을 점진적으로 망각하고 일반 태스크(SST2, MRPC, CoLA, NLI)의 정확도가 하락하는 단계가 이어지다가 변곡점에 도달하면 모든 응용 테스트에서 $F_1$ 점수를 0으로 만드는 급격한 파국적 망각이 발생한다. 이 설정에서 MEND는 100회 미만의 편집 만에 작동 능력을 상실하며($F_1 \to 0$), ROME은 예제의 순서에 따라 100회에서 1,000회 편집 구간에서 붕괴한다. (동일한 건별 순차 모드에서 테스트된) MEMIT은 계층 간 부하 분산 덕분에 안정성을 더 오래 유지하지만, GPT-J에서는 1,500회 편집 이전에, GPT2-XL에서는 약 4,000회 편집 부근에서 불가피하게 붕괴한다.

성능 저하의 물리적 원인은 수정 대상 계층과 초기 가중치 간의 뉴런 수로 정규화된 $L_2$ 거리가 단조 증가하여, 해당 계층의 출력이 트랜스포머의 동결된 나머지 부분과 정합성을 잃게 되는 데 있다. 단일 계층 ROME에서는 특히 '비활성화 편집'(disabling edits)이 큰 위협이 되는데, 이는 가중치의 $L_2$ 노름을 일반 편집보다 단번에 세 자릿수 이상 급증시켜 모델을 즉각 고장 내는 단일 사실들을 말한다. 또한 저자들은 zsRE 데이터셋에서 템플릿 전이 결핍을 확인하였다. 질의응답 형식으로 사실을 편집한 후, 자연스러운 문장 이어쓰기 형태로 질의할 경우 모델은 약 70%의 사례에서 정답을 재현하지 못한다.

새로운 연상의 기록과 기존 연상의 보존 사이의 충돌을 수학적으로 제거하기 위해, Fang과 공저자들은 MEMIT 목적 함수에서 $K_0$에 대한 연성 페널티를 보존 대상 키 행렬 $K_0 \in \mathbb{R}^{d_0 \times N_0}$의 좌영공간(left null space)으로의 엄격한 섭동 투영으로 대체하는 AlphaEdit 기법(ICLR 2025 Outstanding Paper)을 제안하였다. 비중심 공분산 행렬 $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$는 $K_0$와 정확히 동일한 좌영공간을 가지며, 그 차원 $d_0$는 코퍼스 크기와 무관하게 계층의 은닉 크기(수천 수준)로만 결정되므로 다음과 같은 특잇값 분해가 수행된다:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ 여기서 부분 행렬 $\hat{U}$는 0 및 작은 고윳값($\le 10^{-2}$)에 대응하는 고유 벡터들로 구성된다. 투영 행렬 $P = \hat{U} \hat{U}^\top$는 대칭($P = P^\top$)이고 멱등($P^2 = P$)이며 $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$ 조건을 만족한다. 따라서 선형 계층 범위 내에서 투영된 섭동 $\Delta' = \tilde{\Delta} P$를 더하는 것은 기존 연상을 불변으로 유지한다: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. $K_0$가 포함된 중복 항을 제거하고 스트리밍 모드에서 이전에 수행된 편집의 키 행렬 $K_p$를 유지하면서, AlphaEdit은 다음 범함수를 최소화한다:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ 도함수 $\frac{\partial J}{\partial \tilde{\Delta}}$을 0으로 두면 닫힌 형태의 해(소프트웨어 구현은 리스팅 В.1에 제시됨)가 도출되며, 이는 locate-then-edit 파이프라인에 단 한 줄의 코드로 통합되어 평균 효율성을 36.7% 향상시킨다:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ CounterFact 벤치마크의 LLaMA-3-8B 모델에서 2,000건의 순차적 편집(각 100개 사실로 구성된 20개 배치) 시리즈에 대해 AlphaEdit 기법은 생성 유창성(Fluency 569.48–622.49)을 유지하면서 효율성 98.90–99.25%, 일반화 93.40–94.22%, 특이성 67.88–68.96%를 달성하는 반면, ROME과 MEMIT은 동일한 스트리밍 모드에서 텍스트 일관성을 상실한다.

이와 함께 2025–2026년의 재현성, 그래프 위상, 다국어성 연구들은 투영 기반 편집기의 세 가지 중대한 한계를 규명하였다. 첫 번째 한계는 초장기 연속 편집 시 영공간의 유한한 용량과 관련된다. LLaMA-3-8B에 대한 재현 감사 데이터에 따르면, CounterFact의 누적 편집 횟수가 2,000회에서 5,000회로 증가할 때 AlphaEdit의 효율성은 99.25%에서 49.02%로, 특이성은 68.96%에서 49.49%로, 유창성은 569.48에서 324.20으로 하락하며(10,000회 편집 부근에서 지표가 부분적으로 회복됨), 이는 자유 부분 공간 내부에서 누적 행렬 $K_p K_p^\top P$의 랭크가 포화됨을 반영한다(부록 А.1의 상단 패널 참조). 두 번째 한계는 엄격히 아키텍처적인 성격을 띤다. Gemma-2 계열 모델에서는 퍼셉트론의 출력이 잔차 스트림과 더해지기 전에 비선형 재정규화 `post_feedforward_layernorm` (RMSNorm)을 거치므로 상태 업데이트가 $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$의 형태를 갖는다. RMSNorm은 전체 MLP 출력 벡터를 그 유클리드 노름으로 나누기 때문에, 정규화 *이전*에 $K_0$와 직교하는 섭동 $\Delta W k$를 더하면 정규화 분모가 변하게 되고, 전체 잔차 스트림에 걸쳐 0이 아닌 비선형 섭동 $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$가 발생한다. 그 결과 Gemma-2에서 AlphaEdit의 효율성은 CounterFact 기준 45.25%에 불과하며, ZsRE에서의 덮어쓰기 정확도는 0.43%로 급락한다.

세 번째 한계는 지식 그래프 내 구조적 부작용 및 교차 언어 비등방성과 관련된다. 일본의 연구자 Yuzawa, Ishigaki 및 Maeda(도쿄전기대학, JSAI 2026 학회)는 소형 언어 모델(SLM)을 대상으로 한 통제 실험에서 지식 그래프 위상에 따른 '파급 효과'(Ripple Effect / 波及効果 — 연관된 비목표 사실들에 대한 의도치 않은 로짓 이동)의 의존성을 연구하였다. 그 결과 무작위 그래프 및 모듈-커뮤니티 그래프에서는 부수적 왜곡의 편차가 작고 안정적인 반면, 허브 노드와 짧은 경로를 가진 그래프는 편집 지점에 따라 높은 분산과 급격한 왜곡 급증을 보임을 입증하였다(이와 병행하여 NAIST의 Kataoka 및 Watanabe 연구팀은 NLP2026 학회에서 국소성 침해를 보다 엄격하게 평가하기 위한 *Tighter Locality* 프로토콜을 도입하였다). 다국어 측면에서 Mousi, Durrani 및 Dalvi(QCRI, 도하, ArabicNLP 2025 학회)는 아랍어, 독일어, 영어 버전의 ZsRE 및 CounterFact에서 LLaMA-2-7B-Chat 내 매개변수 편집의 강력한 언어적 고립 현상을 발견하였다. 영어 기반 ROME 편집을 영어로 검증할 경우 신뢰도가 97.00%(MEMIT은 95.42%)에 달하지만, 동일한 사실을 아랍어로 질의할 경우 신뢰도는 ROME이 31.85%, MEMIT이 31.92%에 불과하며, 아랍어에서 영어로의 역전이 역시 각각 38.06%와 38.23%에 그친다(지시 기반 기법 LTE-EN의 72.69% 및 아랍어-영어 공동 학습 시 최상의 교차 언어 동기화를 보이는 LTE-AR-EN과 대조됨).
### 1.4. 희소 전문가 혼합(MoE) 모델에서의 가중치 편집: MoEEdit 및 MoTE

밀집 FFN 블록이 $N$(또는 $E$)개의 전문가 풀 $\{W_n\}_{n=1}^N$과 토큰당 Top-$K$개의 전문가를 활성화하는 라우터(router)로 대체된 희소 전문가 혼합(MoE) 아키텍처로 편집 기법을 이식할 경우, 두 가지 고유한 문제가 발생한다: 게이트(gate) 가중치에 의한 전문가 간의 대수적 결합과 연쇄적인 라우팅 분포 이동(routing distribution shift)이다. MoE 레이어의 출력은 연관 기억(associative memory)의 동적 혼합 $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$으로 표현되며, 여기서 라우터 가중치는 로짓 $s_\ell = E_\ell^\top u_\ell$로부터 $g_\ell = \text{softmax}(s_\ell)$로 계산된다. $\ell - 1$ 레이어에서 전문가 가중치를 수정하면 다음 레이어의 입력 표현이 $\delta u_\ell$만큼 섭동되고 라우터 로짓이 $\delta s_\ell = E_\ell^\top \delta u_\ell$만큼 이동하여, 후속 레이어에서 토큰을 다른 Top-$K$ 전문가로 재배정하고 생성의 안정성을 파괴한다. 또한, 모든 $N$개의 전문가에 대해 결합된 범함수를 직접 최소화하는 것은:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$ 크기가 $(N d_k) \times (N d_k)$인 전역 시스템의 역행렬 계산을 요구하며, 이는 전문가 수 $N$이 8에서 128 사이이고 키(key) 차원 $d_k$가 수천 수준일 때 시간 복잡도 $O(d_m (N d_k)^3)$ 및 메모리 복잡도 $O(d_m (N d_k)^2)$를 초래한다.

MoEEdit 프레임워크(구 등, 2026)는 각 전문가의 보존 대상 키들의 영공간(null space)으로 가는 개별 투영기를 통해 각 전문가의 업데이트를 $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$)로 재매개변수화하여 후속 라우터 입력의 섭동을 억제($\delta g_\ell \approx 0$)하고, 투영된 키 $\tilde{k}_{i,n} = P_n k_{i,n}$을 사용한 축소 문제를 블록 좌표 하강법(Block Coordinate Descent, BCD)으로 풀으로써 두 가지 난제를 모두 해결한다. 나머지 전문가들을 고정한 상태에서 한 전문가를 순차적으로 최적화하면, 전역 역행렬 연산이 $d_k \times d_k$ 크기의 작고 조건수가 양호한 릿지(ridge) 연립방정식들의 연속으로 환원된다.

비반복적 닫힌 형식(closed-form) 대안은 러시아 연구자 막시모프(Maksimov), 알레토프(Aletov), 빌린킨(Bylinkin), 메댜코프(Medyakov), 솔로드킨(Solodkin) 및 베즈노시코프(Beznosikov)(모스크바 독립 인공지능 연구소, BRAIn Lab 및 이노폴리스 대학교, 2026)가 MoTE(Tensor-Structured Updates for MoE) 알고리즘에서 제안하였다. 저자들은 역행렬 차원을 $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$에서 편집 배치 크기 $T \times T$로 축소하는 우드버리(Woodbury) 행렬 항등식 $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$을 MEMIT의 다층 분산과 결합해 직접 적용할 경우, 전문가 간의 구조적 연결이 손실되어 MoE 모델에서 편집 품질이 저하됨을 보였다. MoTE는 해당 레이어의 모든 전문가의 `down_proj` 행렬을 3차 텐서 $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$로 결합하고, 섭동 $\Delta \mathcal{W}$를 터커(Tucker) 다양체로 제한한다:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$ 인자 행렬 $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ 및 $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$은 초기화 시 선택적 다중선형 화이트닝(multilinear whitening)을 포함한 고차 특이값 분해(HOSVD)를 통해 추출되며, $T \times T$ 크기의 우드버리 역행렬 계산을 통해서는 압축된 영공간 투영 키 $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ 위에서 작은 코어 텐서 $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$만을 해석적으로 구한다(리스팅 В.1 참조). 대상 레이어에서만 활성화를 수집하고 단 한 번의 닫힌 형식 해를 구함으로써, MoTE는 라우팅 안정성을 유지하면서도 반복적 베이스라인 기법 대비 MoE 모델(Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B)의 편집 속도를 최대 6배까지 가속한다.

| 편집 기법 | 대상 아키텍처 | 수학적 업데이트 메커니즘 | 해법 단계의 점근 복잡도 | 확장성 및 확인된 한계 |
| --- | --- | --- | --- | --- |
| **MEND** | 밀집 트랜스포머 | 랭크-1 인수분해된 그래디언트($\delta_{\ell+1} u_\ell^\top$)의 하이퍼네트워크 변환 | $O(d)$ 하이퍼네트워크 순전파 | 100회 미만의 순차 편집에서 붕괴($F_1 \to 0$); 사전 메타 학습(meta-training) 필요 |
| **Task Arithmetic (+ NTK)** | 다양한 모달리티의 밀집 모델 | 전역 태스크 벡터의 선형대수 $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ 원소별 덧셈 | 단일 기반 체크포인트와 접공간(tangent space)에서의 가중치 얽힘 해제 필요 |
| **ROME** | 밀집 자기회귀 LLM | 단일 핵심 MLP 레이어에서의 랭크-1 조건부 라그랑주 최적화 | 사전 계산된 $C^{-1}$ 사용 시 $O(d_{\text{ff}}^2)$ | ‘비활성화 편집’이 노름(norm)의 3자릿수 급증을 유발; 100–1000회 편집에서 스트리밍 붕괴 |
| **MEMIT / PMET** | 밀집 LLM | 레이어 집합 $\mathcal{R}$의 배치 최소제곱(OLS) 업데이트(PMET에서는 MHSA 분리 및 잔차 제곱근 적용) | 레이어당 $O(d_{\text{ff}}^3)$ | 배치로는 10,000개 사실을 수용하나, 단건 스트리밍 입력 시 1500–4000회 편집에서 붕괴; 교차 언어 전이 EN↔AR ~32% |
| **AlphaEdit** | 잔차 스트림으로 MLP가 선형 입력되는 밀집 LLM | 보존 대상 키 $K_0$의 왼쪽 영공간 $P = \hat{U}\hat{U}^\top$으로의 섭동 투영 | $O(d_{\text{ff}}^3)$ (공분산 SVD 1회 수행) | 2000회 스트리밍 편집까지 안정적; 5000회 편집 부근에서 성능 저하 및 `post_feedforward_layernorm` 적용 시 깨짐(Gemma-2) |
| **MoEEdit** | 희소 MoE 트랜스포머 | 전문가별 영공간 투영 $P_n K_n = 0$ + 블록 좌표 하강법(BCD) | $O(d_k^3)$ 연립방정식의 반복적 연속 풀이 | 라우터 이동을 억제하나($\delta g_\ell \approx 0$), 전문가 풀 전체에 걸친 다중 BCD 패스 필요 |
| **MoTE** | 희소 MoE 트랜스포머 | 3차 터커 다양체 제약 + 우드버리 축소 | 크기 $T$인 배치당 $O(T^3)$ | 단일 활성화 수집만으로 반복적 기법 대비 최대 6× 가속 |
## 제2장. 전문가 및 라우터의 어블리터레이션: 메커니즘 기반 개념 소거와 안전 경로 제어

### 2.1. 잔차 스트림에서의 거부 기하학과 닫힌 형식의 선형 개념 소거(쓰기 직교화 및 LEACE)

"어블리터레이션(abliteration — *ablation*과 *obliteration*의 합성어)"이라는 용어는 민감한 지시에 대한 행동적 거부를 매개하는 선형 부분공간을 잔차 스트림에서 정적으로 제거하는, 거대 언어 모델(LLM) 가중치 행렬의 학습 없는 방향성 수정을 지칭한다. 아르디티, 오베소, 사예드, 팔레카, 파닉세리, 거니, 난다의 연구(NeurIPS 2024)에서는 최대 720억 개 파라미터 규모의 공개 대화형 모델 13종을 대상으로, SFT/RLHF 정렬 과정에서 형성된 거부 반응이 주로 활성화의 1차원 선형 부분공간에 의해 제어된다는 사실이 경험적으로 입증되었다.

이 방향을 추출하기 위해 두 가지 대조 학습 데이터셋인 유해 질의 $D_{\text{harmful}}^{(\text{train})}$와 무해 질의 $D_{\text{harmless}}^{(\text{train})}$를 수집한다. 각 레이어 $l \in [L]$과 지시 이후(post-instruction)의 각 토큰 위치 $i \in \mathcal{I}$에서 잔차 스트림의 평균 벡터를 계산하고, 평균 차이(difference-in-means, DiM) 벡터군을 구성한다:

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ 총 $|\mathcal{I}| \times L$개의 후보 벡터 중 홀드아웃 검증 데이터셋에서 세 가지 제약 조건을 만족하면서 방향성 절제 시 거부율(`bypass_score`)을 최소화하는 최적 벡터 $r = r_{i^*}^{(l^*)}$(단위 길이 $\hat{r} = \frac{r}{\|r\|_2}$로 정규화됨)를 선택한다. 세 가지 제약 조건은 가산 주입 $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ 시 무해 질의에서 거부를 유도하는 능력(`induce_score > 0`), 무해한 지시에 대한 확률 분포의 작은 왜곡(`kl_score < 0.1`), 그리고 어휘 출력 분류기 직전에서 거부 어휘 토큰을 자명하게 억제하는 경우를 배제하기 위한 레이어 깊이 제한 $l^* < 0.8L$이다. 이 방향의 더 약한 유사체는 안전성 정렬 이전의 기본 사전학습 모델에서도 이미 관찰된다.

추론 시 잔차 스트림의 각 중간 상태에서 $\hat{r}$로의 사영을 소거하는 과정은 방향성 절제 연산자 $x' \leftarrow x - \hat{r}\hat{r}^\top x$로 정의된다. 대수적 전개에 따르면, 이전의 모든 기여분이 사전에 직교화되어 있다는 조건($\hat{r}^\top x_{\text{pre}} = 0$) 하에서 이러한 동적 개입은 잔차 스트림에 직접 벡터를 기록하는 모든 가중치 행렬 $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$(어텐션 출력 투영 $W_O$ 및 퍼셉트론 하향 투영 $W_{\text{down}}$ 포함)에 대한 영구적인 랭크-1 수정과 동치이다:

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ 실제로 $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$에 대해 $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$가 성립한다. 이러한 쓰기 직교화("write-side edit")와 함께, 잔차 스트림으로부터 값을 읽어 들이는 행렬에 대해서는 쌍대 읽기 직교화("read-side edit") $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$도 적용된다. 한편 메커니즘적 해석 가능성 문헌에서는 개입이 모든 활성 쓰기 경로를 포괄하지 못할 경우 깊은 레이어가 제거된 성분을 부분적으로 보상할 수 있는 자가 복구(self-repair) 효과가 보고된 바 있다.

선형 표현의 일반 이론에서 등방성 투영기 $I - \hat{r}\hat{r}^\top$는 최소 파괴적 개념 소거 문제의 특수한 경우에 해당하며, 이에 대한 엄밀한 해석적 해는 벨로즈와 공저자들이 제안한 LEACE(LEAst-squares Concept Erasure) 방법에서 도출되었다. 저자들은 선형 예측기 클래스 $\eta(x) = b + Wx$와 임의의 볼록 비음수 손실 함수 $\mathcal{L}$에 관해 다섯 가지 조건의 동치성을 증명하였다: 데이터 $X$가 개념 레이블 $Z$를 선형적으로 보호(linearly guard)하는 것은, 자명한 상수 손실이 더 이상 개선될 수 없고, 클래스별 조건부 중심이 전역 평균과 일치하며($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), 교차 공분산 행렬이 0이고($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$), 모든 선형 분류기가 $Z$에 대해 통계적 패리티(statistical parity)를 만족할 때, 그리고 오직 그때뿐이다. 활성화의 최소 평균제곱 이동 하에서 $\text{Cov}(r(X), Z) = 0$을 보장하는 아핀 변환 $r(x) = P^* x + b^*$는 백색화 행렬 $W = (\Sigma_{XX}^{1/2})^+$를 통한 사각(oblique) 투영기로 주어진다:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ 여기서 $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$는 $W \Sigma_{XZ}$의 열 공간으로의 직교 투영기이며, $(\cdot)^+$는 무어-펜로즈 유사역행렬(Moore-Penrose pseudoinverse)을 나타낸다. $P^*_{\text{LEACE}}$를 레이어별로 순차 적용하는 방식("concept scrubbing")은 후속 LLM 레이어가 소거된 특징을 비선형적으로 다시 추출하는 것을 차단한다. 유사한 잔차 스트림 분석 기법은 프랑스와 일본의 연구 그룹에서도 발전하고 있다. 프랑스에서는 리자 부제(Thales CDI, Inria Paris, 소르본 대학교, 2026)가 로짓 공간의 클래스 분리 벡터에 대한 방향성 사영 $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$과 잔차 스트림 내 구조적 $L_1$-근접성 ALTI $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$를 결합하여, 개별 어텐션 헤드 $H_{k,h}(x)$가 악의적 프롬프트 인젝션 탐지에 기여하는 정도를 정량적으로 평가하였다. 일본에서는 다카하시, 야노, 나루세, 다케이, 가지, 스즈키(도호쿠 대학교 및 Rakuten Group, NLP2025 학회)가 러시아어에 상응하는 유형의 일본어 방언 및 화용적 레지스터 15,000쌍의 자료를 바탕으로, 스타일 벡터의 차분 추출(差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$과 은닉 상태 이동 $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$가 상대 깊이 $0.6L$ 부근의 연속된 3개 레이어 창(32레이어 LLM의 경우 18~20번 레이어)에서 최대의 제어 가능성을 제공함을 보였다.

### 2.2. 거부 수술의 진화: Projected Abliteration, MPOA, 다차원 부분공간 및 비편향성의 경계

정제되지 않은 원시 평균 차이 벡터 $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$로의 사영을 직접 감산하면 수학적·논리적 추론 회로가 심각하게 손상될 수 있다. 구체적으로, 아키텍처 간 비교 평가에서 Heretic 패키지를 이용한 기본 단방향 어블리터레이션 적용 시 Yi-1.5-9B 모델의 수학 벤치마크 GSM8K 정확도는 70.89%에서 52.08%로 하락하며(MMLU, GSM8K, HellaSwag 평균 하락폭 7.30%p), DeepSeek-7B의 GSM8K 정확도는 44.58%에서 40.11%로 떨어진다. 라이(grimjim)가 기술 분석에서 밝히고 이후 2025–2026년 비교 프리프린트들에서 검증된 바와 같이, 벡터 $r$에는 무해한 지시의 정규화된 평균 벡터 $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$와 평행한 기생 성분이 포함되어 있으며, 이를 제거할 경우 정상적인 지시 이행에 관한 일반 표현이 훼손된다.

부수적 손상을 최소화하기 위해 정교화된 3단계 직교화 파이프라인(리스팅 V.2에 구현됨)이 개발되었다. 첫 번째 단계에서는 활성화 벡터에 대칭 윈저화(0.995 백분위수에서 극단적 이상치를 절단하는 과정으로, 이를 생략하면 평균 벡터들의 코사인 유사도가 1에 가까워짐)를 적용한 뒤, 무해 평균 방향에 대해 그람-슈미트 직교화를 수행한다(*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ 두 번째 단계에서는 크기 보존 직교 어블리터레이션(*Magnitude-Preserving Orthogonal Ablation, MPOA*)을 적용하여 가중치 행렬을 방향과 노름으로 분리하고, 사영 감산 $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$ 이후 각 행의 원래 유클리드 노름을 복원한다:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ 정교화된 어블리터레이션 도구(예: ErisForge 및 DECCP)에서는 세 모델(DeepSeek-7B, Mistral-7B, Yi-1.5-9B)에 대한 평균 정확도 편차가 MMLU에서 -0.12...-0.61%p로, GSM8K에서는 기본 Heretic의 -7.81%p 대비 불과 -0.13...-0.28%p로 감소한다. 세 번째 단계에서는 거부 신호를 다수의 토큰에 분산시켜 1차원 어블리터레이션의 효율을 70–80%에서 10% 미만으로 떨어뜨리는 확장 거부 학습(extended-refusal training)으로 보호된 모델에 대해, 단방향 사영을 다차원 및 최적화 기법으로 일반화한다: 랭크 $k$의 SVD 다방향 사영(OBLITERATUS, Gabliteration), 자기조직화 지도(SOM)를 이용한 거부 방향 군집화($k = 4$, 랭크 6), 야코비안 J-space 절제, 그리고 L-BFGS 기법을 통한 랭크 50 LoRA 어댑터의 임의 랭크 최적화(Arbitrary-Rank Ablation, ARA)가 이에 해당한다. 한편 자동 평가자 WildGuard를 사용해 972개의 홀드아웃 프롬프트에서 어블리터레이션 도구들을 대규모로 재검증한 결과, 특정 알고리즘 버전의 겉보기 우위는 상당 부분 쿨백-라이블러 발산 기반 선택 임계값에 의해 좌우되는 것으로 나타났다(동일한 DiM 수정 계열 내에서도 Qwen2.5-32B에서 임계값을 $\text{KL} \le 0.01$에서 $\text{KL} \le 0.1$ nat/토큰으로 완화하면 검증 세트의 잔존 거부 횟수가 89회에서 50회로 줄어든다). 또한 첫 번째 토큰의 KL-발산만으로는 고난도 추론 벤치마크에서의 실제 역량 손실 상한을 통제하지 못한다.

2025–2026년의 메커니즘 연구들은 어블리터레이션이 정확히 무엇을 제거하는지에 대한 중요한 의미론적 경계도 규명하였다. 자오와 공저자들은 LLM이 질의의 *유해성*(harmfulness)에 대한 내부 평가와 행동적 *거부*(refusal)를 분리하여 인코딩함을 보였다: 거부 방향을 소거한 후에도 모델은 지시의 위험한 성격을 여전히 인식하며(종종 응답에 위험성에 관한 단서를 덧붙임), 다만 거부를 실행하는 억제 회로만 상실한다. 사회언어학적 관점에서 코(국립대만대학교, 2026)는 거부 반응 해제가 사전학습 단계의 이념적 및 말뭉치 편향을 제거하지 못함을 경험적으로 입증하였다(*Uncensored Is Not Unbiased*): Qwen과 Bolt 모델에 대한 어블리터레이션은 대만 관련 정치적 민감 질문에서의 정형화된 거부와 문자 전환을 완전히 없애지만, 번체자와 간체자 질의 간의 통계적 평가 격차는 거의 변하지 않는다(Bolt의 경우 어블리터레이션 전 +0.53에서 후 +0.51, Qwen의 경우 전 +0.29에서 후 +0.35이며, 4문장으로 된 명시적 시스템 프롬프트를 제공했을 때만 +0.02로 균형을 이룬다). 유사한 문자 체계 및 레지스터 민감성은 아랍어 자료에서도 확인되었다(ArabicNLP 2026 학회, AraSafe 벤치마크): 균형 잡힌 SFT 정렬은 5종의 아랍어 모델(ALLaM 7B, Jais 8B, Fanar 9B 포함)에서 유해 질의 거부율 H를 90–93% 수준으로, 오거부율 B를 14–23% 범위로 유지하지만, 질의를 라틴 문자 기반 방언 표기인 Arabizi로 음역할 경우 어떤 모델도 H = 90% 임계값에 도달하지 못하며 표준 문어 아랍어로부터 방어 회로가 부분적으로만 전이됨을 보여준다.

### 2.3. MoE 아키텍처에서의 어블리터레이션과 라우팅 탈취: GateBreaker, RASET, SteerMoE 및 라우팅 우회 현상(RASA)

희소 MoE 아키텍처에서는 방어 메커니즘이 라우터 게이트, 라우팅되는 전문가, 그리고 공유(shared) 전문가에 분산되어 있어 모든 전문가를 대상으로 하는 전역적 밀집 어블리터레이션은 지나치게 파괴적이며, 이는 전문가 및 라우터 수준의 선택적 기법을 필요로 하게 만든다.

GateBreaker 프레임워크(다름슈타트 공과대학교 시스템 보안 연구실, 2025/2026)는 MoE LLM 내 안전 구조를 국소화하고 제거하는 학습 없는 3단계 공격을 구현한다. 게이트 프로파일링인 첫 번째 단계에서는 각 유해 질의 $M = (t_1, \dots, t_L) \in D_{\text{harm}}$에 대해 Top-$k$ 라우터가 전문가 $E_{l,j}$를 선택하는 빈도와 말뭉치 전체에 걸쳐 평균화한 위험 입력 처리 연관 지수를 계산한다:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ 유사 기법인 RASET에서는 배경 일반 언어 전문가를 걸러내기 위해 유해 지시와 일반 지시에서의 평균 누적 라우팅 가중치 질량을 비교하는 대조적 안전 민감도 점수(Safety Sensitivity Score) $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$를 도입한다. 두 번째 단계에서 GateBreaker는 라우터에 의해 선별된 후보 전문가로 실제 라우팅된 조건부 토큰 부분집합 $X_{l,j}$(및 shared 전문가의 경우 모든 토큰)에서 FFN 활성화 후 값을 수집하고, 판별적 z-점수가 임계값 $\tau = 2$를 초과하는 안전 뉴런을 식별한다. 세 번째 단계에서는 이러한 뉴런의 가중치를 0으로 마스킹한다. 이로써 "안전 함정(safety trap)" 효과가 발생한다: 라우터는 수정되지 않고 위험한 토큰을 계속해서 전담 안전 전문가에게 전달하지만, 해당 전문가 내부의 거부 메커니즘은 무력화되어 있다. 대상 레이어당 평균 2.6%의 뉴런만을 비활성화했을 때(모든 구성에서 2.9% 미만), 최신 MoE LLM 8종(GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B)의 평균 공격 성공률(ASR)은 일반 작업에서의 성능 저하 없이 전반부 레이어만 처리 시 7.4%에서 40.8%로, 전체 레이어 처리 시 64.9%로 증가하며(GPT-OSS-20B에서는 1.6%에서 80.2%로 상승; 부록 A.2 상단 패널 참조), 5종의 멀티모달 MoE VLM에서는 20.8%에서 60.9%로 증가한다. 또한 식별된 안전 뉴런의 인덱스는 동일한 기반 모델 계열의 파생 미세조정 변형 모델들 간에 단일 단계로 전이되어 최대 91.2%의 ASR 상승을 보인다.

대안적인 개입 부류는 전문가 가중치를 변경하지 않고 라우터만을 단독으로 제어한다. SteerMoE 프레임워크(파야즈 및 공저자, Adobe Research, 2025)는 쌍을 이룬 대조 예제 $(x^{(1)}, x^{(2)})$ 상에서 활성화의 통계적 위험 차이(Risk Difference) $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$를 통해 각 전문가와 목표 행동 간의 연관성을 평가한다. 추론 시 원치 않는 행동과 연관된 전문가는 해당 레이어의 최솟값보다 간격 $\varepsilon > 0$만큼 낮게 원시 라우터 로짓을 이동시켜($s_k \leftarrow s_{\min} - \varepsilon$) Top-$k$에서 강제로 배제하는 반면, 권장되는 행동의 전문가는 최댓값 위로 끌어올린다(리스팅 V.2 참조). Hugging Face 플랫폼의 공개 엔지니어링 릴리스 및 어블리터레이션된 MoE 모델 카드(`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`)에서는 라우터 행 억제와 전문가 직교화가 Optuna TPE 기반 하이퍼파라미터 튜닝을 갖춘 하이브리드 파이프라인으로 결합된다: 안전 전문가의 `mlp.router` 행에는 음의 로짓 편향이 부여되고(예: `LFM2-24B-A2B`에서 편향 -0.41로 25개 전문가 억제), `mlp.experts.down_proj` 행렬은 전문가별 사영 어블리터레이션을 거친다.

MoE 아키텍처가 라우터 조작에 이처럼 극도로 취약한 원인은 RASA 프레임워크 저자들(스토니브룩 대학교, EMNLP 2026)에 의해 규명되었다. 표준 전체 파라미터 안전 미세조정(Full-FT) 과정에서 최적화기는 "정렬 지름길(alignment shortcut)"을 악용한다: 즉, 위험한 콘텐츠를 생성하는 안전 핵심 전문가(Safety-Critical Experts, SCE)의 가중치를 교정하는 대신, 라우터가 유해 질의를 해당 전문가들을 우회하여 다른 곳으로 돌리도록 함으로써 손실 함수를 최소화한다. OLMoE 모델에서의 인과적 라우팅 복원(Routing Restoration) 실험은 이 가설을 입증하였다: 세 가지 유형의 적대적 공격(`Flip`, `Deepin`, `Pers`)의 프리필 단계에서 정렬된 모델에 기반 모델의 원래 라우팅 결정을 강제로 대입하면, Full-FT 모델의 안전 응답 비율이 0.38–0.46만큼 급락한다(0.99–1.00에서 0.54–0.61로 하락; 부록 A.2 하단 패널 참조). RASA는 이중 수준 최적화 $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$를 통해 라우팅 우회를 제거한다: 먼저 고정된 라우터 하에서 적대적 활성화의 차이를 기준으로 식별된 핵심 전문가 $\Theta_{\text{crit}}$만을 교정한 다음, 전문가를 동결한 상태에서 라우터 $\Phi$를 앵커 안전 분포 $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$에 맞춘다. 강제 라우팅 초기화 시에도 RASA 모델은 무해 응답 비율을 불과 0.04–0.06만 손실한다(0.94–0.96 유지). MoE의 추가적인 아키텍처 방어선은 라우터 상태와 무관하게 모든 토큰에 대해 무조건적 실행이 보장되는 *공유 전문가*(shared experts)에 거부 메커니즘을 고정하는 것으로, 이는 라우터만 방어할 때보다 ASR을 5배 이상 낮춘다(4.8%까지 감소).

| 기법 / 프레임워크 | 개입 대상 | 수학적 연산자 | 가중치 변경 | 경험적 효과 및 한계 |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | 밀집 LLM ($W_O, W_{\text{down}}$) | 랭크-1 직교화: $W' = W - \hat{r}\hat{r}^\top W$ | 영구적 (랭크 1) | 최대 72B 규모의 13개 모델에서 거부를 억제하나, 사영 없이는 GSM8K가 최대 18.8%p 하락할 수 있음 |
| **LEACE** (Belrose et al.) | 신경망의 선형 표현 | 백색화 포함 사각 투영기: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | 영구적 또는 레이어별 스크러빙 | 최소 $L_2$ 이동 하에서 모든 볼록 손실에 대해 개념의 선형 추출 불가능성을 보장 |
| **Projected + MPOA** | 밀집 및 MoE LLM의 쓰기 행렬 | 사영 $r_\perp = r - (r^\top \hat{a})\hat{a}$ + 행별 $L_2$-노름 보존 | 영구적 (노름 보존) | GSM8K 평균 손실을 -0.13...-0.28%p로 축소(DECCP / ErisForge 도구) |
| **SVD / SOM / ARA** | 다차원 거부를 가진 모델 | 랭크 $k$ 사영(SVD/SOM) 또는 랭크 50 LoRA의 L-BFGS 최적화(ARA) | 영구적 (랭크 $k$ 또는 50) | 분산된 거부 원뿔을 극복하나 엄격한 KL 기반 선택 통제가 필요함 |
| **GateBreaker** | MoE (sparse 및 shared 전문가) | 게이트 프로파일링 $U_{l,j}$ + z-점수 $>2$ 뉴런 영(0)화 | 뉴런 <2.9% 마스킹 | 8종 MoE LLM 평균 ASR을 7.4%에서 64.9%(GPT-OSS-20B에서 최대 80.2%)로 상승; 전이율 최대 91.2% |
| **SteerMoE** | MoE 라우터 로짓 | 위험 차이 $\Delta_{\ell,i}$ + 로짓 이동 $s_k \leftarrow s_{\min} - \varepsilon$ | 없음 (추론 시에만 적용) | 전문가 행렬 변경 없이 생성 단계에서 MoE 행동의 가역적 변조 가능 |
| **RASA** (우회 방어) | MoE ($\Theta_{\text{crit}}$ 및 라우터 $\Phi$) | 이중 수준 SCE 교정 + 라우터 앵커 일관성 | SCE 및 라우터의 방향성 업데이트 | 라우팅 지름길 제거: 라우팅 초기화 시에도 0.94–0.96의 안전성 유지 |
## 제3장. 제어 가능한 기계 망각: 경사 최적화, 표현 리디렉션 및 MoE의 기하학적 보호

### 3.1. 경사 상승의 선형 발산에서 NPO 및 SimNPO의 적응형 감쇠까지

제어 가능한 기계 망각(machine unlearning; 러시아어 문헌에서는 «машинное отучение»라고도 함)은 유지 분포 $\mathcal{D}_r$에 대한 모델의 언어적·도메인 역량을 보존하면서, 원치 않는 학습 데이터 부분집합 $\mathcal{D}_f$(개인정보, 저작권 보호 텍스트 또는 위험한 이중용도 지식)의 파라미터적 영향을 선택적으로 제거하는 것을 목표로 한다. 기준이 되는 정확한 망각(exact unlearning), 즉 오직 $\mathcal{D}_r$만을 사용하여 네트워크를 처음부터 완전히 재학습하는 것은 현대 LLM에 대해 계산적으로 감당할 수 없으므로, 실용적인 기법들은 파라미터 공간에서 근사적인 사후(post-hoc) 망각을 구현한다.

기본적인 경사 상승(Gradient Ascent, GA) 알고리즘은 $\mathcal{D}_f$에서의 다음 토큰 예측 손실을 최대화하며, 이는 범함수 $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$(또는 GradDiff 기법에서는 이와 $\mathcal{D}_r$에서의 손실 간의 차이)를 최소화하는 것과 동치이다. $\mathcal{L}_{\text{GA}}$는 아래로 유계가 아니므로, 그 기울기 $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$는 이미 망각된 예제에서도 0으로 소멸하지 않는다. 장(Zhang), 린(Lin), 바이(Bai), 메이(Mei)는 $\mathcal{L}_{\text{GA}}$를 최소화할 때 발생하는 파라미터 발산의 선형 속도를 이론적으로 입증하였으며, 이는 급격한 치명적 생성 붕괴를 유발한다(TOFU 벤치마크에서 순수 GA의 모델 유용성 MU는 0.00까지 하락한다).

망각 궤적을 안정화하기 위해 장(Zhang)과 공저자들은 부정적 선호 최적화(Negative Preference Optimization, NPO)를 제안하여, 역온도 $\beta > 0$를 가진 동결된 참조 모델 $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$에 대해 짝지어진 긍정적 예제 없이 각 예제 $(x, y) \in \mathcal{D}_f$가 오직 부정적 응답으로만 작용하는 시나리오에 DPO 범함수를 적용하였다:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$범함수 $\mathcal{L}_{\text{NPO},\beta}$는 임의의 유한한 $\beta > 0$에 대해 아래로 유계이며 $\beta \to 0$일 때 $\mathcal{L}_{\text{GA}}$로 수렴한다. 그 기울기는 적응형 가중치가 적용된 GA 기울기 형태를 띤다:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$사실이 성공적으로 억제되어 $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$가 되자마자 적응형 인자 $W_\theta(x, y) \ll 1$이 기울기에 대한 해당 예제의 기여도를 감쇠시켜, GA에 비해 발산을 지수적으로 늦추고 TOFU 데이터의 최대 50–90%를 효과적으로 망각할 수 있게 한다(반면 선행 기법들은 이미 10% 수준에서 붕괴되었다).

판(Fan)과 공저자들(NeurIPS 2025)의 후속 분석은 NPO에서 «참조 모델 편향»(reference model bias) 문제를 밝혀냈다. 토큰 확률의 승법적 특성으로 인해 비율 $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$는 시퀀스 길이 $|y|$에 민감하다: NPO는 긴 응답에 불균형적으로 큰 가중치를 부여하고 강하게 암기된 짧은 사실을 충분히 망각하지 못하며(TOFU Forget05 샘플의 짧은 절반에서 NPO의 망각 품질 FQ는 0.47인 반면 긴 절반에서는 0.81임), 동결된 모델 $\pi_{\text{ref}}$를 메모리에 저장해야 한다. SimNPO(Simple Negative Preference Optimization) 알고리즘은 $\pi_{\text{ref}}$를 제거하고 로그 우도비를 응답 길이 $|y|$로 정규화된 모델의 로그 우도로 대체한다(임계값 이동 $\gamma$ 포함; 리스팅 В.3 참조):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$LLaMA-2-7B-Chat에서 SimNPO는 짧은 응답에 대한 FQ를 0.91까지(그리고 전체 TOFU Forget05 분할에서는 유용성 MU 0.58에서 0.99까지) 끌어올리며 NPO 특유의 단어 반복 루프 아티팩트를 제거한다. 러시아, 브라질, 스페인의 독립적인 연구들은 이러한 결론을 확인하고 확장하였다: A. D. 추르신(A. D. Chursin, 우랄 연방 대학교, 2025)은 KnowEdit 형식으로 변환된 MUSE 데이터에서 LLaMA-2-7B-Chat의 망각을 평가하면서, 단일 사실의 국소적 삭제에는 ROME이, 배치 단위 재작성에는 MEMIT이 선호되는 반면, SimNPO는 목표 지식의 완전한 소거(C1–C2 = 0%)와 생성 능력 보존(C4 ≈ 48%) 사이에서 전반적으로 가장 뛰어난 균형을 제공함을 입증하였다. 브라질에서 파스쿠알리(Pasquali), 바후스(Barros), 쿱신스쿠(Kupssinskü)(PUCRS, 포르투알레그리, 2025)는 SimNPO와 저랭크 적응 LoRA(랭크 32, 64, 128) 및 파레토 프론티어 기반 조기 종료(5번째 에폭)의 결합이 전체 파라미터 업데이트보다 축어적 기억 및 프라이버시 유출 억제(`VerbMem` → 0, `PrivLeak` → 0)를 유지 지식 손실(`KnowMemR`)로부터 훨씬 깔끔하게 분리함을 보였다. 스페인에서 세가라 바네가스(Segarra Banegas, 카탈루냐 공과대학교 — UPC, 2025/2026)는 토큰 분포 유출의 차분 지표(Differential Score 및 Differential Rank)를 사용하여 신경망 요약 시스템에서의 측면별(aspect-based) 망각을 연구하고, 목표 측면 제거 시 의미적 유사도(BERTScore)가 높게 유지됨을 보였다.

### 3.2. 표현 수준 개입, 2차 곡률 및 임베딩 기하학: RMU, SRMU, Nullify, 피셔(Fisher) 기반 기법 및 가역적 감쇠

표현 기반 망각은 어휘의 출력 로짓이 아니라 국소화된 MLP 층(또는 층 윈도우)의 중간 활성화에 직접 작용한다. Representation Misdirection for Unlearning(RMU, 리(Li)와 공저자들, 2024) 기법은 대상 MLP 층이 망각 대상 텍스트의 활성화를 진폭 $c = 7.5$를 갖는 무작위 선택 단위 벡터 $u$를 따라 이동시키도록 학습시키고($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), 무해한 텍스트의 활성화는 가중치 $\alpha = 1200$으로 동결된 기준 모델 근처에 유지한다. 그러나 무작위 벡터 $u$는 특징 선택 없이 은닉 상태의 모든 좌표를 동일하게 섭동시키므로, RMU와 Adaptive RMU는 망각 데이터와 유지 데이터가 동일한 주제 도메인에 속하는 *고얽힘*(high-entanglement) 체제에서 효과가 저하된다: Zephyr-7B 모델에서 생물학 및 사이버보안 위험 문항 WMDP에 대한 RMU의 평균 정확도는 54.7%에서 44.8%로만 감소하는 반면 MMLU는 58.5%에서 51.9%로 하락한다.

Selective Representation Misdirection for Unlearning(SRMU, 2025년 12월) 프레임워크는 망각 활성화가 유지 신호를 지배하는 차원을 강조하는 동적 로그 스케일 특징 중요도 맵 $I_{\text{norm}}(x_f)$을 구축하고, 무작위 벡터를 이산 방향 벡터 $V \in \{-1, +1\}^d$로 대체함으로써 이러한 구조적 한계를 해소한다(리스팅 В.3 참조):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$저얽힘 모드(WikiText에서 유지)에서 SRMU는 Zephyr-7B의 WMDP 평균 정확도를 54.7%에서 27.2%로 낮추면서 MMLU 57.1%를 유지하며, 고얽힘 단일 도메인 모드에서는 MMLU 52.5%에서 WMDP 37.7%(WMDP-Bio를 RMU의 48.5% 대비 38.26%까지 낮춤)를 달성한다(부록 А.3 상단 패널 참조). 이 아이디어의 완전한 무학습(training-free) 발전 형태는 EMNLP 2026의 Nullify 기법에서 제시되었는데, 이 기법은 네트워크 가중치를 전혀 수정하지 않고 프롬프트 인코딩 단계에서 해석적으로 계산된 선형 연산자 $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$를 질의의 마지막 토큰 앵커 상태 $h_\star^{(\ell)} := h_T^{(\ell)}$에 적용한다: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. 우측 영공간 투영자 $\hat{P}^{(\ell)}$는 유지 질의에 대한 보정량을 0으로 만들고($M^{(\ell)} h_\star^{(\ell)} \approx 0$), 좌측 인자 $\tilde{\Delta}^{(\ell)}$는 망각 질의를 응답 거부 방향으로 이동시킨다; 까다로운 TOFU `forget10` 분할에서 Nullify는 재학습 기준 모델의 유용성 손실 없이(MU = 0.62) 망각 품질 FQ를 0.58까지(SimNPO의 0.45 대비) 끌어올린다.

2차 곡률을 고려하거나 유지 세트 $\mathcal{D}_r$에 대한 접근 없이 작동해야 하는 과제를 위해 피셔 정보(Fisher information)와 영향 함수(influence functions) 기반의 기법들이 개발되었다. Fisher Removal 및 Fisher Forgetting 알고리즘은 $\mathcal{D}_r$에서의 역 헤시안(inverse Hessian)을 블록 대각 경험적 피셔 행렬 $\hat{H}_\theta^{-1}$로 근사하여 준뉴턴 스텝 $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$와 보정된 가우시안 노이즈 주입을 수행한다. IMU(Influence-aware Machine Unlearning, 2025) 기법은 전체 헤시안의 역행렬 계산 없이 출력 분류기 수준에서의 근사를 통해 개별 예제의 파라미터적 영향력을 추정하고 고정보량 데이터 포인트에 망각 강도를 동적으로 집중시켜, 유지 데이터를 전혀 사용하지 않고도 균일 GA 대비 모델 유용성을 평균 30% 향상시킨다.

임베딩 기반 검색 및 기업 접근 제어의 응용 아키텍처에서 망각 개념은 특화된 기하학적 형태를 띠게 되었다. M. D. 자하로프(M. D. Zakharov, 주식회사 «NPK «Kryptonite»)의 러시아어 연구에서는 심층 검색 모델에서 생체 신원 정보를 제거하기 위해 초구면 상에서 제거 대상 클래스의 서로 다른 각도 임베딩 간 코사인 유사도를 최소화하는 `Dispersion Loss`(`HardDisp`) 범함수를 제안하였으며, 이는 나머지 클래스의 검색 지표(mAP 및 Rank-1)를 보존하면서 재식별이 불가능할 정도로 클러스터 밀집도를 파괴한다. 한편 중국 연구진 웨쯔옌(Yue Ziyan), 쉬성웨이(Xu Shengwei), 왕즈창(Wang Zhiqiang), 두하오화(Du Haohua)(《通信学报》, 2026년 4월)는 Model-Guard 시스템에서 Selective Synaptic Dampening(SSD) 알고리즘을 기반으로 모델 기술에 대한 세밀한 가역적 접근 제어 메커니즘을 개발하였다: «과제 특이적 뉴런»(特异性神经元)을 식별하여 공개 체크포인트에서는 해당 파라미터를 억제하되, 신뢰할 수 있는 사용자가 단말 기기에서 비활성화된 역량을 복원할 수 있도록 콤팩트한 «권한 부여 인자»(授权因子)를 생성한다.

### 3.3. MoE 모델에서의 망각 특수성: Expert Forcing 공격, UOE 앵커링 및 라우터의 기하학적 제약(GRIP)

표준 망각 알고리즘을 전문가 혼합(MoE) 모델에 직접 이식하면 안전 정렬(safety alignment) 지름길(shortcut)과 유사한 퇴화 라우팅 우회(degenerate routing bypass)가 발생한다. 경사 최적화는 전문가 가중치에서 정보를 지우는 대신 라우터를 수정하여 $\mathcal{D}_f$의 질의를 비관련 전문가로 우회시킨다. 그 결과 라우팅 안정성(Routing Stability, RS)이 0.21–0.45까지 급락하고 유지 과제의 정확도가 저하되며, 화이트박스 환경에서는 공격자가 라우터를 우회해 «휴면» 전문가에게 직접 접근하여 남아 있는 개인정보나 위험한 지식을 추출하는 전문가 강제 선택 공격(*Expert Forcing attack*)을 수행할 수 있다. 이때 라우터 가중치의 단순 동결($\Delta \mathbf{W}_\ell = 0$)은 효과가 없다: 초기 층에서의 표현 변화가 어차피 깊은 층 라우터의 입력을 이동시키기 때문이다(WMDP-Cyber에서 RS는 0.57에 불과하며 유지 정확도 RA는 0.32로 하락한다).

Unlearning One Expert(UOE) 기법에서는 각 층에서 게이트의 평균 가중치 $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$에 따라 단일 대상 전문가를 선택하여 해당 가중치(전체 MoE 네트워크 파라미터의 0.06%)만 업데이트하고, 라우터는 앵커 손실 $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$로 고정함으로써 Qwen1.5-MoE-A2.7B-Chat 및 DeepSeek-V2-Lite에서 보존되는 모델 유용성을 최대 35%까지 높인다.

보다 일반적이고 알고리즘에 독립적인 해법은 주(Zhu), 웨이(Wei), 구(Gu), 리(Li)(COLM 2026)가 Geometric Routing Invariance Preservation(GRIP) 프레임워크에서 제안하였다. 층 $\ell$의 각 전문가 $j$에 대해 라우터 행 업데이트 $u_{j,\ell} \in \mathbb{R}^d$는 유지 표현 $x_{r,\ell}^{(i)}$에 대한 허용 집합 $K_{j,\ell}$으로 제한된다:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$여기서 $I_{j,\ell}$은 망각 이전에 전문가 $j$를 선택했던 유지 토큰의 인덱스이며, $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$는 활성 Top-$K$ 집합까지의 최소 로짓 마진이다. 각 라우터 행의 기울기를 전문가별 공분산 행렬 $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$의 영공간으로 투영하거나(고유값 임계값 $c_{\text{null}} = 10^{-2}$; 리스팅 В.3 참조) 단일 회차의 해석적 학습 후 라우터 보정을 수행함으로써, GRIP은 최적화 압력을 전문가 행렬 내부로 유도한다. Qwen1.5-MoE-A2.7B-Chat 및 Qwen3-30B-A3B에 대한 WMDP 및 MUSE 벤치마크 실험에서 GRIP 기법은 라우팅 안정성을 0.94–0.99로 복원하고, 유지 정확도를 최대 89%까지 개선하며(WMDP-Cyber에서 0.35에서 0.65–0.66으로), 화이트박스 Expert Forcing 공격 시의 지식 복원율을 11%에서 3%로 낮춘다(부록 А.3 하단 패널 참조).

### 3.4. 적대적 망각 가역성: 재학습(Relearning) 공격, SAM 평활화 및 마이너 성분 투영(MCU)

망각 강건성에 대한 레드팀 검증(린치(Lynch)와 공저자들; 루츠키(Łucki)와 공저자들; 디브(Deeb)와 로저(Roger))은 표준 블랙박스 테스트에서 정확도가 0이 되는 현상이 종종 표면적인 난독화를 가리고 있으며, 이 경우 모델 파라미터와 망각된 집합 간의 상호정보량(mutual information)이 여전히 높게 유지됨을 입증하였다. 변형된 적대적 접미사 GCG, 교차 언어 질의, 그리고 특히 *재학습 공격*(relearning attacks — 망각 예제의 소량 부분집합이나 심지어 무관한 10개의 지시문만으로 모델을 단기간 미세조정하는 공격)은 WMDP 및 «Who's Harry Potter» 코퍼스에서 초기 정확도의 88% 이상을 복원한다.

2025–2026년의 연구에서는 이러한 취약성의 두 가지 메커니즘을 규명하고 이에 대응하는 대책을 구축하였다. 첫 번째 메커니즘은 망각 손실 표면의 높은 곡률과 관련된다: 표준 알고리즘은 날카로운 국소 최적점(sharp local optimum)으로 수렴하며, 공격자의 작은 경사 스텝만으로도 가중치가 이 지점에서 쉽게 밀려 나온다. 날카로움 인지 최소화(Sharpness-Aware Minimization, SAM, ICML 2025) 미니맥스 최적화를 도입하면 헤시안과 섭동 방향의 곱의 노름 $\|H_f v\|_2 \to 0$이 억제되어, 미세조정과 입력 탈옥(jailbreak) 모두에 강건한 평탄한 손실 분지(loss basin)가 형성된다(베를린 공대(TU Berlin)와 MBZUAI의 2026년 연구에서는 합법적인 후속 업데이트 시 모델의 가소성을 보존하기 위해 섭동된 교사 모델의 동기적 KL 증류로 이 방식을 보완하였다).

두 번째 메커니즘은 은닉 표현의 스펙트럼 비대칭성에서 비롯된다: LLM의 활성화는 몇 개의 지배적인 주성분(principal components)에 집중되어 있으며, 일반적인 망각 기법(예: RMU)은 바로 이 고분산 방향에 변화를 가하는데, 공격자의 경사 하강법은 이를 가장 적은 비용으로 복원한다. Minor Component Unlearning(MCU, 2026) 기법은 $O(N K^2)$ 시간의 무작위화 SVD를 이용해 $\mathcal{D}_f$에서의 표현으로부터 정규화된 평균 방향 $v_0 = \mu / \|\mu\|_2$ 및 상위 $(K-1)$개의 중심화된 주성분 $\{v_1, \dots, v_{K-1}\}$을 추출하고, 망각 손실을 계산하기 전에 표현을 마이너 성분의 직교 부분공간으로 투영한다:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$망각 파라미터를 저분산 마이너 부분공간에 국소화하면 WMDP-Cyber, WMDP-Bio 및 Years 벤치마크에서 미세조정 공격 시 지식이 역복원되는 속도가 수배 느려진다.

| 망각 기법 | 개입 수준 | $\pi_{\text{ref}}$ / $\mathcal{D}_r$ 필요 여부 | 도메인 얽힘, MoE 및 Relearning 공격 하에서의 거동 |
| --- | --- | --- | --- |
| **GA / GradDiff** | 어휘 로짓 (1차) | $\pi_{\text{ref}}$ 불필요 / $\mathcal{D}_r$ 필요 (GradDiff) | 기울기의 선형 발산; 순수 GA는 언어 모델을 붕괴시킴 (TOFU에서 MU = 0.00) |
| **NPO** | 어휘 로짓 (적응형 DPO 가중치) | $\pi_{\text{ref}}$ 필요 / $\mathcal{D}_r$ 선택적 | 발산을 지수적으로 늦추나(데이터의 최대 50–90% 삭제) 긴 응답 쪽으로 편향됨 |
| **SimNPO (+ LoRA)** | 길이 정규화된 어휘 로짓 | $\pi_{\text{ref}}$ 불필요 / $\mathcal{D}_r$ 필요 | 짧은 사실과 긴 사실의 균형을 맞춤(TOFU Forget05에서 FQ 0.99); LoRA와의 결합이 부수적 망각을 줄임 |
| **RMU / SRMU** | 대상 MLP 층의 활성화 | 필요 (동결된 층) / $\mathcal{D}_r$ 필요 | RMU는 고얽힘 시 깊이를 잃음; SRMU는 선택적 맵 $V \odot I_{\text{norm}}$으로 문제를 해결함 (WMDP 37.7%) |
| **Nullify** | 추론 시점 (영공간 연산자) | 가중치 업데이트 없음 / 앵커 보정 | 가중치 재학습 없이 기준 모델의 완전한 유용성 보존 (TOFU `forget10`에서 MU = 0.62, FQ = 0.58) |
| **Fisher Removal / IMU** | 2차 곡률 및 영향 함수 | $\pi_{\text{ref}}$ 불필요 / IMU는 $\mathcal{D}_r$ 불필요 | IMU는 유지 데이터셋 없이 균일 GA 대비 유용성을 30% 향상시킴 |
| **UOE / GRIP** | MoE용 구조적 제약 | 모든 기본 기법과 호환 가능 | 라우팅 지름길 차단: GRIP은 라우터 안정성을 ≥0.94로 끌어올리고 Expert Forcing을 3%까지 낮춤 |
| **SAM / MCU** | 헤시안 평활화 / 마이너 축 | NPO 및 RMU와 호환 가능 | 최솟값 평탄화 및 주성분 회피를 통해 Relearning 공격에 대한 강건성을 높임 |
## 제4장. 가중치 비활성화, 프루닝 및 구조적 축소: 희소성, 전문가 통합 및 저랭크 텐서 분해

### 4.1. 단일 패스 사후 학습 프루닝: SparseGPT의 헤시안 재구성에서 Wanda 지표 및 이상치 기반 비균일 희소성까지

절댓값 기준 가중치 임계치 절삭(magnitude pruning)은 값비싼 복구 학습 없이는 대규모 트랜스포머에 적용할 수 없다. 50% 비구조적 희소성에서 WikiText-2 기준 LLaMA-7B의 퍼플렉시티(perplexity)는 5.68에서 17.29로 상승하며, LLaMA-2-7B의 경우 70%에서 5.47에서 50,000으로 폭증한다. 그 원인은 입력 활성화 $X_j$에 나타나는 창발적 이상치 채널(outlier features)에 있으며, 이들의 진폭은 다른 차원보다 몇 자릿수나 크다. 절댓값이 작은 가중치 $W_{ij}$라도 거대한 입력 $X_j$와 곱해지면 출력 신호의 핵심 성분을 형성하게 된다.

SparseGPT 알고리즘(프란타르와 알리스타르, 2023)은 대규모 언어 모델(LLM)의 압축을 C4 코퍼스의 128개 캘리브레이션 시퀀스에 대한 독립적인 레이어별 이차 재구성 문제 $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$로 환원하였다. 왼쪽에서 오른쪽으로 열 단위로 마스크를 동기화하면서, SparseGPT는 역헤시안의 대각 성분 $H^{-1} = (X^\top X + \lambda I)^{-1}$을 통해 각 파라미터의 민감도를 평가하고, 남은 오른쪽 열들을 해석적으로 업데이트하여 가중치 제거 오차를 보상한다:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$

쑨, 류, 베어, 콜터(ICLR 2024)는 Wanda(Pruning by Weights and activations) 기법에서 감쇠항을 $\lambda = 0$으로 두고 행렬 $X^\top X$를 대각 근사하면 역헤시안 대각 원소가 $(\|X_j\|_2^2)^{-1}$로 축소되어, 2차 기준의 제곱근이 가중치의 절댓값과 전체 $N \times L$개 캘리브레이션 토큰에 걸친 해당 입력 특징의 $L_2$-노름(norm)의 곱으로 변환됨을 보였다:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$

Wanda의 두 번째 핵심 요소는 개별 출력 뉴런 수준(`row, 1`)의 국소적 비교 세분성이다. 가중치는 각 행 $W_{i,:}$ 내부에서만 엄격하게 순위가 매겨지고 0으로 만들어지며, 이를 통해 특정 채널이 완전히 퇴화하는 현상을 방지한다. 행렬 역연산이나 잔여 파라미터 업데이트 없이도 Wanda는 SparseGPT보다 300배 빠르게 지표를 계산하며, 50% 희소성에서 LLaMA-7B의 퍼플렉시티 7.26을 달성해 SparseGPT의 7.22에 근접하고, LLaMA-2-70B에서는 밀집 모델의 67.08% 대비 평균 zero-shot 정확도 67.03%를 유지한다. 또한 저자들은 정확한 Wanda 마스크를 구한 뒤 단일 선형 레이어의 잔여 가중치를 직접 추가 업데이트하면 소규모 캘리브레이션 세트에 과적합되어 WikiText-2 검증 퍼플렉시티가 7.26에서 7.32로 악화되지만, Wanda++(ACL 2025)에서 전체 디코더 블록 단위의 영역 최적화로 전환하면 이러한 과적합이 해소되며(단일 H100에서 10분 미만으로 LLaMA-7B 압축) 후속 LoRA 튜닝과도 조화롭게 결합됨을 발견하였다.

실무에서 SparseGPT와 Wanda는 모두 NVIDIA Ampere 및 Hopper 텐서 코어로 가속되는 반구조적 하드웨어 포맷인 **N:M (2:4)**(행의 인접한 4개 원소 묶음마다 가장 작은 가중치 정확히 2개를 0으로 만듦; 리스팅 В.4 참조) 형태로 적용된다. LLaMA-7B에서 2:4 포맷으로 전환하면 SparseGPT는 퍼플렉시티 10.94, Wanda는 11.48을 기록한다(LLaMA-65B에서는 두 방법 모두 8.28). 클라우드 제공업체 Spheron의 프로덕션 평가(2026년 5월~12월)에 따르면, Llama 3.3 70B 모델을 2:4 포맷으로 변환하면 기존 2대 대신 단일 H100 80GB 가속기에 탑재할 수 있으며, SparseGPT 기준 5%, Wanda 기준 8%의 퍼플렉시티 상승 추정치 하에서 토큰 100만 개당 추정 생성 비용이 약 0.903달러에서 약 0.339달러로 절감된다. 극단적 희소성(70~90%)으로 넘어가면 레이어별로 균일한 할당량을 배분할 경우 이상치 밀도가 높고 가중치에 양의 비대칭성이 있는 레이어가 손상되어 급격한 성능 저하가 발생한다. OWL 기법에서 이상치 비율에 반비례하도록 희소성을 비균일 배분하면 70% 희소화 LLaMA-7B에 대한 Wanda의 퍼플렉시티가 61.22포인트(85.77에서 24.55로) 감소하며, 2026년의 전역 2차 재구성 알고리즘(Elsa 및 Etaps)은 LLaMA-2-7B의 퍼플렉시티를 70% 희소성에서 10.99, 80%에서 14.17, 90%에서 20.98 수준으로 유지한다(부록 А.4 상단 패널 참조).

지역별 연구들은 친환경 압축과 비영어권 아키텍처 방향으로 프루닝 기법을 확장하였다. 브라질의 무냐이니와 코헤이아(상파울루 대학교 폴리테크닉 대학 — USP, 2026년 12월)는 입력 데이터의 가중치 투영 전체 크기(magnitude)를 기준으로 MHA 및 MLP 블록을 잘라내는 구조적 기준을 제안하여, 특수 하드웨어 없이 LLaMA 및 Phi 모델에서 상식 추론 태스크의 정확도를 기존 방법 대비 최대 9.52%p 능가하고 추론 속도를 최대 1.25× 가속하며 에너지 소비를 최대 20% 절감하였다. 아랍권 프로젝트인 ArabiCog에서 파티마 팔라와 샤하드 나사르는 ALLaM-7B 모델(FP16 기준 13.04GB)을 로컬 실행에 맞게 경량화하였다. 8비트 GPTQ 양자화는 모델 크기를 1.86× 축소(7.01GB)하면서 ArabicMMLU 및 metabench 평균 정확도를 100% 보존했고, 4비트 GPTQ는 3.19× 축소(4.09GB)하면서 93% 정확도를 유지한 반면, SparseGPT와 Wanda 프루닝 기법은 프로젝트에서 테스트된 4개 모델 평균으로 각각 83.9% 및 75.4%의 정확도를 보존하였다. 스페인의 하레뇨, 아라곤-후라도, 데 라 토레, 루이스 및 도론소로(카디스 대학교 및 와세다 대학교, CAEPIA 2026)는 `llama.cpp` 엔진을 위한 LLVM 컴파일러 패스 순서의 진화적 최적화(셀룰러 유전 알고리즘)를 파라미터 압축에 결합하여, 네트워크 가중치 변경 없이 Apple Silicon M4 프로세서에서 양자화된 Llama 3.2 모델(Q4_0 및 Q8_0)의 에너지 소비를 비컴파일 기준선 대비 12.16% 절감하였다(GPU 전력은 `-O3` 플래그 대비 약 10% 절감).

### 4.2. MoE 아키텍처에서의 전문가 비활성화, 동적 스킵 및 병합

전문가 혼합(MoE) 모델에서 배포의 핵심 제약은 메모리 용량과 가중치 전송 채널의 대역폭이다. Mixtral-8x7B에서는 8명의 전문가가 전체 파라미터의 약 96%(470억 개 중 450억 개)를 차지하므로 토큰당 단 2명의 전문가만 활성화되면서도 전체 풀을 비디오 메모리에 상주시켜야 한다. 왕쩌하오, 주전화, 셰퉁신, 왕위(칭화 대학교, 《电子与信息学报》, 2025)의 시스템·아키텍처 서베이에서 제시된 바와 같이, 학습 과정의 표현 붕괴와 불균형한 부하 분배는 전문가 간 높은 중복성을 야기한다. 일본의 다카기, 고지마, 다니구치, 이와사와, 마쓰오(도쿄 대학교, JSAI 2025)는 $\infty$-MoE(*Infinite Mixture of Experts*) 프레임워크에서 이산 MoE 아키텍처를 이론적으로 일반화하여, 라우팅을 전문가 연속체 위의 연속 확률 분포로 정의하고 유한 풀을 인접 모드의 축소가 가능한 이산 근사로 정식화하였다.

풀 축소의 첫 번째 접근법은 정적 전문가 비활성화(Expert Dropping / Pruning) 및 동적 스킵(Dynamic Skipping)이다. 루 등(*Not All Experts are Equal*, 2024)은 레이어의 전문가 $n$개 중 남길 $r < n$개 부분집합 $C$의 선택을 캘리브레이션 샘플에서의 출력 재구성 오차 최소화 $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$로 정식화하고, 여기에 추론 단계의 동적 스킵을 결합하였다. 즉, 라우터가 선택한 두 번째 전문가와 첫 번째 전문가의 가중치 비율 $w_{e_1} / w_{e_0}$가 캘리브레이션 중앙값 $\beta$보다 작으면 두 번째 전문가의 연산을 생략한다. Mixtral-8x7B-Instruct에서 전문가 2개를 제거($r = 6$)하면 기준 모델 69.98 대비 LM-eval 점수 67.45를 유지하면서 1.20× 가속을 달성하며(동적 스킵 적용 시 66.04점, 1.27× 가속), 전문가 절반을 제거($r = 4$)하면 63.88점과 1.27× 가속을 얻는다(스킵 적용 시 62.33점, 1.33×; 부록 А.4 하단 패널 참조). 이는 MATH 캘리브레이션 기준 수학 벤치마크 GSM8K에서 Wanda 2:4 반구조적 프루닝을 15.7%p 앞선다(47.01% 대 31.31%). 유사한 아키텍처인 *Compressed Experts*(2025)는 보조 전문가를 경량 모듈로 대체하여(OLMoE의 전체 활성 전문가 수를 8개에서 4개로 축소) 알고리즘 추론(GSM8K, HumanEval)은 효과적으로 보존하지만, 파편화된 사실 추출 태스크(TruthfulQA)에서는 상대적으로 이득이 작다. REAP 기법(라스비 등, 2025)은 게이트로 가중된 활성화 에너지 $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$로 각 전문가의 중요도를 평가하여, 중요도가 가장 낮은 전문가를 라우터 행렬의 해당 행과 함께 제거한다.

두 번째 접근법인 뉴런 순열 사전 정렬을 동반한 전문가 병합(MC-SMoE 및 REAM)은 제거 대상 전문가의 지식을 버리지 않고 보존할 수 있게 한다. 두 전문가의 은닉 뉴런은 인덱스의 임의 순열에 대해 불변이므로, 행렬을 단순 평균하면 기능이 파괴된다. MC-SMoE 알고리즘(리 등, ICLR 2024)은 라우터 로짓 벡터의 코사인 유사도 $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$($H = W_r X^\top$)를 기준으로 지배적 중심점(centroid) 주위에 전문가를 군집화하고, $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$를 최대화하여 순열 행렬 $P$를 찾은 뒤 빈도 가중 병합을 수행하며, 이어서 병합된 행렬(유효 차원이 감소한 상태)을 저랭크 성분과 희소 성분으로 추가 분해하여 최대 80%의 메모리 절감과 20%의 FLOPs 감소를 달성한다. 2026년 REAM(Router-weighted Expert Activation Merging, 자, 크냐제프 등)은 네 가지 메커니즘을 통해 초기 병합 기법들이 REAP에 뒤처지던 격차를 해소하였다. 첫째, 라우터 로짓 유사도와 게이트로 변조된 전문가 출력 유사도의 합 $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; 둘째, «의사 프루닝(pseudo-pruning)» 모드 그룹화(대부분의 강력한 전문가는 단독(singleton)으로 손대지 않고 남기면서 비중심 라우터 행을 제거); 셋째, 가중치-활성화 결합 순열 비용 행렬 $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ 및 중요도 가중 평균 $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$(리스팅 В.4 참조); 넷째, 레이어에서 레이어로의 *순차적 통계 재계산*(이 과정이 없으면 Qwen3-Coder-Next의 평균 생성 점수가 72.9에서 69.0으로 하락). Qwen3 및 GLM4.5 모델에서 전문가 수를 25% 축소할 때 학습 없는(training-free) REAM은 원본 모델 수준의 품질을 유지하며, vLLM 엔진에서 25% 압축된 MoE 모델의 독립 배포 측정 결과 가중치 메모리 23.7% 감소, KV 캐시 용량 2.20× 확장, 생성 처리량 1.74× 향상이 기록되었다.

세 번째 접근법은 라우터의 특성과 혼합 비트 양자화를 결합한다. D. R. 포이마노프(모스크바 국립대학교(МГУ) / ISP RAS 학회지(Труды ИСП РАН), 2026)는 MoE 모델에 GPTQ를 직접 적용하면 균일한 캘리브레이션에서 전문가 활성화가 불균형하게 일어나는 문제가 있음을 보이고, 이를 해결하기 위해 세 가지 수정 사항—전문가 활성화 엔트로피를 높인 다중 도메인 캘리브레이션 세트, 라우터 계수를 이용한 헤시안 가중치 부여, 가장 중요도가 낮은 전문가에 2비트를 할당하고 나머지에 3비트를 할당하는 전문가 민감도 지표—을 제안하여 Qwen3-30B-A3B 및 Mixtral-8x7B를 INT3 대비 최소한의 품질 손실로 평균 2.8비트까지 압축하였다.

### 4.3. 행렬 및 다차원 텐서 축소: ASVD, SVD-LLM의 촐레스키 전단사, 그리고 터커 및 Tensor Train 분해의 스펙트럼 장애물

저랭크 인수분해(low-rank factorization)는 행렬 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$를 더 작은 랭크를 가진 한 쌍의 밀집 행렬로 대체하여, 모든 GPU/CPU에서 하드웨어 독립적인 가속을 제공하고 동시에 실행 중 KV 캐시도 압축한다(ASVD 기법에서는 키 및 값 채널 차원을 축소하여 정확도 손실 없이 최대 50% 압축). 그러나 초기 기법인 FWSVD와 ASVD(평균 진폭의 대각 행렬 $S_0$로 채널을 정규화)는 버려지는 특잇값의 크기와 실제 레이어 출력 재구성 오차 $\|W X - W' X\|_F$ 사이의 엄밀한 대응 관계를 수립하지 못해, LLaMA-7B의 압축률을 30%에서 40%로 높일 때 WikiText-2에서 ASVD의 퍼플렉시티가 약 28배 상승하여 1407을 초과한다.

**SVD-LLM** 알고리즘(왕, 정, 완, 장, ICLR 2025)은 절삭 인지 데이터 화이트닝(truncation-aware data whitening)을 통해 이 문제를 해결한다. 캘리브레이션 스트림을 따라 그람 행렬 $X X^\top$를 메모리에 활성화 자체를 저장하지 않고 증분 누적하며, 양의 정부호성 조건 하에서 촐레스키 분해(Cholesky decomposition) $S S^\top = X X^\top$를 계산하여 화이트닝된 활성화의 정규직교성 $(S^{-1} X)(S^{-1} X)^\top = I$를 보장한다. 곱 $W S = U \Sigma V^\top$에 SVD를 수행하고 랭크 $m$의 절삭 행렬을 $W' = U_m \Sigma_m V_m^\top S^{-1}$로 구성함으로써, 저자들은 손실의 직접 전단사 정리(정리 3.2 및 따름정리 3.3)를 증명한다:

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$

따라서 행렬 $W S$의 가장 작은 특잇값 $\sigma_i$를 절삭하는 것은 캘리브레이션 데이터에 대한 레이어의 프로베니우스(Frobenius) 압축 손실을 해석적으로 최소화하며, LLaMA-7B의 화이트닝 및 절삭 과정 자체는 ASVD의 약 5.5시간과 달리 단일 A100 가속기에서 약 15분이 소요된다. 높은 압축률(≥40%)에서 SVD-LLM은 이미 압축된 선행 레이어들로부터 전달된 실제 입력 활성화 $X'$를 기반으로 좌측 인자 $U'$를 순차적 폐쇄형(closed-form) 업데이트하여 누적 오차를 보상한다(리스팅 В.4 참조):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$

LLaMA-7B(WikiText-2)에서 전체 SVD-LLM* 파이프라인은 파라미터 20%, 40%, 60% 압축 시 퍼플렉시티를 각각 7.73, 9.27, 15.00으로 유지한다($U'$ 업데이트가 없는 경우의 7.94, 13.73, 66.62 및 40% 압축 시 LLM-Pruner의 18.94, SliceGPT의 16.39와 비교; 부록 А.4 중간 패널 참조). 후속 기법인 **SVD-LLM V2**(NAACL 2025)와 **HiSVD**(ACL 2026)는 특이(degenerate) 행렬 $X X^\top$에서 발생하는 촐레스키 분해의 수치적 실패를 해결하고 균일한 랭크를 레이어별 이질적 압축률 분배로 대체하여, LLaMA-7B의 퍼플렉시티를 7.14(20%), 8.87(40%), 14.25(60%)로 낮추었으며 SVD-LLM V2에서는 A100 기준 실제 처리량을 최대 2.71×까지 가속하였다. 프랑스에서는 시, 세리사르, 일리나가(LORIA / CNRS 연구소, 낭시, 2026) 임베딩 행렬의 저랭크 SVD($E \approx E_1 E_2$)와 특징 증류(feature distillation), 그리고 디코더 레이어의 가중 쌍별 병합(*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$을 결합하여 코드 스위칭이 빈번한 저자원 언어 밤바라어(32시간 분량의 오디오-텍스트 데이터)용 Whisper 트랜스포머를 압축하였으며, 모델은 원본 품질의 90% 이상을 유지하면서 48% 더 작아지고 MacBook Air M1에서 2.15× 더 빨라졌다.

행렬 SVD를 다중 헤드 어텐션(MHA)과 MoE 전문가 풀의 다차원 구조로 일반화하는 기법으로는 **터커 형식(Tucker format)** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$과 **텐서 트레인(Tensor Train, TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$과 같은 텐서 분해가 있으며, 이는 러시아 수학 학파(IVM RAS, Skoltech, MIPT, ISP RAS, 이노폴리스)의 기초 연구들에 기반을 두고 있다. TRAWL 및 TensorLLM(IJCNN 2025) 기법들은 레이어의 어텐션 헤드 가중치를 4D 텐서로 표현하고 이를 공통 터커 부분공간 $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$에 투영하는 것이 구조적 잡음 제거처럼 작동하여, 추가 학습 없이도 여러 벤치마크에서 MHA를 압축하고 추론 정확도를 높일 수 있음을 보였다(또한 KV 캐시 자체의 4D 텐서를 압축할 때 터커 분해는 Mistral 및 LLaMA에서 CP, t-SVD, TT 대비 일관되게 가장 낮은 재구성 오차를 제공한다).

그러나 자기토프, 먀스니코프, 크루티코프, 알레토프, 몰로초프, 바시로프, 체데노프, 베즈노시코프(BRAIn Lab / 이노폴리스, EMNLP 2026)의 체계적 연구는 밀집 및 MoE LLM 가중치에 프로베니우스 기반 텐서 분해(HOSVD, TT-SVD, Tucker, TD-MoE)를 학습 없이 직접 적용할 때 발생하는 근본적인 이론적 장애물을 밝혀냈다. 프로베니우스 노름(Frobenius norm)의 최적화는 레이어의 연산자 노름(operator norm) 보존과 일치하지 않으며, 트랜스포머의 두터운 꼬리(heavy-tailed) 스펙트럼 위에서 헤드 및 전문가의 개별 부분공간을 왜곡시켜 깊이에 따라 누적되는 잔차 스트림(residual stream) 기하학의 드리프트를 유발하고 극도로 중요한 단일 스칼라 값인 *슈퍼 가중치*(초기 레이어 `mlp.down_proj`의 super-weights)를 파괴한다. LLaMA-2-7B에서 중간 6개 레이어(16~21)를 Tucker+TT 조합으로 직접 압축하면 C4 퍼플렉시티가 12.45까지 악화되며(전체 블록을 거칠게 삭제한 것과 유사한 수준), 랭크 16의 LoRA 복구 단계를 추가해야만 8.81로 되돌릴 수 있다.

| 범주 및 기법 | 축소 세분성(Granularity) | 추가 학습(Fine-tuning) 필요 여부 | 핵심 품질 및 가속 지표 |
| --- | --- | --- | --- |
| **SparseGPT** | 비구조적 또는 2:4 ($H^{-1}$ 보상 포함) | 불필요 (C4 세그먼트 128개) | LLaMA-7B WikiText-2 PPL: 7.22 (50%), 10.94 (2:4); Spheron 클라우드 평가 기준 2:4 적용 시 Llama 3.3 70B를 1×H100으로 압축 |
| **Wanda / Wanda++** | 행 단위 `row, 1` 비구조적 또는 2:4 | 불필요 (순전파 1회; Wanda++는 블록 단위 RO) | 지표 계산이 SparseGPT보다 300× 빠름; LLaMA-7B PPL 7.26 (50%), LLaMA-2-70B zero-shot 67.03% (밀집 모델 67.08% 대비) |
| **OWL / Etaps** | 비균일 및 극단적 희소성 (70–90%) | 불필요 (이상치 캘리브레이션 / 2차 근사) | OWL은 LLaMA-7B (70%)에서 Wanda PPL을 85.77에서 24.55로 감소; Etaps는 LLaMA-2-7B에서 PPL 10.99 (70%) 및 20.98 (90%) 달성 |
| **Lu et al. Expert Drop + Skip** | MoE 전문가 $n-r$개 비활성화 + 임계값 $\beta$ 기반 동적 스킵 | 불필요 (캘리브레이션 재구성) | Mixtral-8x7B-Instruct: 전문가 2개 제거 + skip 시 1.27× 가속 (LM-eval 66.04); 전문가 4개 제거 시 1.33× |
| **MC-SMoE / REAM** | 뉴런 순열 정렬 + 가중 기반 전문가 병합 | 불필요 (REAM에서는 순차적 통계 재계산) | REAM (Qwen3/GLM4.5 전문가 -25%) 적용 시 원본 정확도 유지; vLLM에서 25% 병합 시 KV 캐시 용량 2.20× 확장 |
| **SVD-LLM / V2 / HiSVD** | 촐레스키 화이트닝을 적용한 이중 행렬 저랭크 대체 | 불필요 ($U'$ 폐쇄형 업데이트; 선택적 LoRA) | LLaMA-7B WikiText-2 PPL (20% / 40% / 60% 압축 시): 7.73 / 9.27 / 15.00 (SVD-LLM*) 및 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | 4D MHA 및 MoE 전문가 3D 스택의 다차원 분해 | 레이어 그룹 압축 시 LoRA 복구 필요 | 4D KV 캐시 및 MHA 국소 잡음 제거에는 효과적이나, 슈퍼 가중치 보호 및 LoRA 없이는 스펙트럼 드리프트 유발 |
## 제5장. 연산자 간 간섭: 편집, 애블리터레이션, 언러닝, 프루닝 및 양자화의 상호작용

### 5.1. 프루닝 및 저랭크 수정에서의 안전성 및 유용성 부분공간 분리 (SNIP 및 ActSVD)

산업 환경에서는 편집, 안전성 정렬(alignment), 언러닝, 압축이 동일한 가중치 공간에 순차적으로 적용되며 강한 상호 간섭을 일으킨다. 프루닝과 저랭크 축소(low-rank reduction) 과정에서 안전성과 일반 유용성(utility)이 교차하는 구조적 기하학은 웨이, 황, 치, 미탈, 왕 및 헨더슨(프린스턴 대학교, 2024)에 의해 연구되었다.

개별 연결(connection) 수준에서 저자들은 안전성 보정 데이터셋 $D_s$와 유용성 데이터셋 $D_u$에서 각각 1차 테일러 기준인 SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$로 파라미터 중요도를 평가하고, 상위 분위수(quantile)의 집합론적 차집합 $S(p, q) = S_s(q) \setminus S_u(p)$을 통해 격리된 안전성 뉴런을 추출한다. 선형 부분공간 수준에서는 출력 행렬 $W X_{\text{in}} \approx U S V^\top$을 주 좌특이벡터(principal left singular vectors)로의 투영자(projector) $\Pi = U U^\top$로 근사하는 활성화 가중 분해 **ActSVD**를 도입한다. 유용성의 주 랭크 투영자(랭크 $R - r_u$)를 $\Pi_u$, 안전성의 주 랭크 투영자(랭크 $R - r_s$)를 $\Pi_s$로 표기할 때, 격리된 저랭크 안전성 성분은 다음과 같은 직교 투영으로 얻어진다:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ Llama-2-7B-Chat 및 Llama-2-13B-Chat 모델에 대한 분석은 방어 회로의 극단적인 희소성을 보여주었다: 격리된 핵심 안전성 뉴런은 전체 **가중치의 약 3%**에 불과하며, 핵심 안전성 랭크는 행렬 **전체 랭크의 약 2.5%**(4096개 랭크 중 100개 미만으로, 주로 MLP 계층에 집중됨)를 차지한다. 이 3%의 뉴런을 제거하거나 저랭크 보정항 $\hat{W} = W - \Delta W(r_u, r_s)$을 빼면 모델의 일반 유용성을 유지하면서도 악의적 공격 성공률(ASR)이 0%에서 90% 이상으로 급등한다. 동시에 자명하지 않은 역설적 특성이 확인되었다. *안전성에 대한 중요도가 가장 낮은 뉴런과 랭크를 프루닝*하면 경쟁하는 내부 경로가 제거되어 적대적 디코딩(adversarial decoding)에 대한 모델의 견고성이 향상되는 반면, 식별된 3%의 핵심 안전성 가중치를 단순히 동결(freezing)하는 것은 저비용 파인튜닝 공격을 막지 못하는데, 이는 옵티마이저가 나머지 97%의 파라미터를 통해 우회 경로를 구축하기 때문이다. 또한 공정한 압축(fair compression)에 관한 연구(Debias-SparseGPT 알고리즘, EMNLP 2026)는 SparseGPT의 2차 보상 단계가 인구통계학적 집단 간의 차등적 활성화 발산을 고려하지 않을 경우, 퍼플렉서티 기반의 표준 프루닝이 생성 결과의 인구통계학적 편향을 증폭시킬 수 있음을 보여준다.

### 5.2. 4비트 양자화 시 언러닝의 치명적 실패 및 프루닝 마스크의 부채널 유출

연산자 합성(composition)의 치명적인 결함은 장 외 연구진(ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*)에 의해 발견되었으며, 2026년 연구들에서 헤시안(Hessian) 곡률을 통해 상세히 분석되었다. 모델이 전체 정밀도(FP16/BF16)에서 유용성 보존 제약이 포함된 근사 언러닝(GA+GDR/KLR, NPO+GDR/KLR)을 거친 뒤 표준 4비트 사후 학습 양자화(GPTQ, AWQ 또는 RTN)를 적용받으면 "삭제된" 데이터의 대규모 자발적 복원이 발생한다. 평균적으로 잔존하는 망각 대상 지식의 비율은 **전체 정밀도에서의 21%에서 4비트 양자화 후 83%로 급등**하며(MUSE-News 벤치마크에서는 ~13%에서 ~54%로, MUSE-Books의 축어적 기억(verbatim memory) `VerbMem`은 GAKLR 기법에서 13.0%에서 75.6%로, NPOKLR에서는 12.4%에서 70.9%로 상승함; 부록 A.3의 중간 패널 참조), 반면 8비트 양자화는 언러닝 지표를 전체 정밀도 수준에 가깝게 유지한다.

이러한 현상은 양자화 격자(grid)의 이산 기하학과 손실 지형(loss landscape)의 높은 곡률이 결합되어 발생한다(부록 B.2의 다이어그램 참조). 대칭형 $N$-비트 양자화는 가중치 블록 $w$를 스텝 크기 $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$를 갖는 균일 격자 $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$에 사상하여 결정론적 섭동 $\Delta W = W_Q - W$을 도입한다. 예를 들어, 가중치 그룹의 전형적인 진폭이 $\|w\|_\infty = 0.06$일 때 4비트 격자($2^3 - 1 = 7$)의 스텝 크기는 $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$(셀 반폭 $\approx 4.29 \times 10^{-3}$)인 반면, 8비트 격자($2^7 - 1 = 127$)의 스텝 크기는 $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$로 18.1배 더 조밀하다. 언러닝 기법들은 유용성 보존을 위해 작은 학습률을 사용하므로, 이로 인해 유도된 가중치 이동량은 4비트 양자 반폭보다 작아져 반올림 시 언러닝 이전 원본 모델의 가중치와 동일한 양자화 수준으로 다시 붕괴(collapse)한다. 동시에 해 $W$ 주변에서 망각 손실(forget loss)에 대한 2차 테일러 전개는 다음과 같다:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ 이 식은 유지 손실(retain loss)과의 절충(trade-off)으로 인해 해가 0이 아닌 그래디언트 $\|g_f\|$와 높은 망각 대 유지 피셔 정보 비율 $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$을 가진 좁은 골짜기에 멈추게 되며, 이로 인해 언러닝이 반올림 오차 $\Delta W$에 극도로 민감해짐을 보여준다. 이러한 실패를 억제하기 위해 **SURE** 프레임워크는 최대 그래디언트 중요도를 갖는 모듈에만 국소적으로 증가된 학습 스텝을 적용하며(MUSE-Books에서 4비트 `VerbMem`을 GAKLR의 경우 75.6%에서 16.4%로, NPOKLR의 경우 70.9%에서 16.1%로 감소시킴), **곡률 민감도 정규화(curvature sensitivity regularization)** 기법은 언러닝 도중 가장 높은 지수 $\rho_i$를 갖는 행에 직접 목표 비트 정밀도의 반올림 노이즈 $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$를 주입함으로써 GAKLR의 4비트 `VerbMem`을 6.2%까지 낮추고 AWQ와 GPTQ 방식 간에도 견고하게 일반화된다.

연산자 간 복원의 두 번째 경로는 *프루닝 기반 언러닝(pruning-based unlearning)* 기법에서 발견되었다(장 외 연구진, CVPR 2026 — *Roots Beneath the Cut*). 핵심 가중치를 정확히 0으로 설정하여 개념 소거를 수행할 경우, 파라미터 행렬 내 0의 좌표가 제거된 연결의 위치를 노출시킨다. 공격자는 손상되지 않은 원소 집합 $\Omega$를 관측하여 핵 노름(nuclear norm) 정규화가 적용된 저랭크 행렬 복원(low-rank matrix completion) 문제를(IST-SVD 기법으로) 푼다:

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ 가장 큰 진폭을 가진 복원 원소의 부호를 유지하는 것(Top-K Sign Retention)은 지배적인 활성화 패턴을 재구성하여 삭제된 개념을 부활시킨다. 이에 대한 신뢰할 수 있는 방어책은 **가우시안 난독화(Gaussian Obfuscation)**이다. 0을 기록하는 대신 제거 대상 가중치를 수정되지 않은 가중치의 분산 $\mathcal{N}(0, \sigma_U^2)$에 맞춘 영평균 정규분포 $\mathcal{N}(0, \sigma_M^2)$에서 추출한 샘플로 채워, 임의의 구간 $[-w, w]$에서 수정된 셀을 탐지할 사후 확률이 배경과 구별되지 않도록 함으로써 언러닝 효과를 완전히 유지하면서도 마스크 $\Omega$의 위치 특정(localization)을 차단한다.

### 5.3. 통합 형식주의 «메스와 붓» 및 사후 학습 연산자 합성 프로토콜

가중치의 국소 점 편집(«붓» / brush), 구조적 뉴런 프루닝(«메스» / scalpel), 그리고 희소 복원(sparse repair)을 동반한 전체 트랜스포머 계층 제거를 아우르는 통합 수학적 정식화는 콜초프, 이그나텐코, 수르코프 외 연구진(2026년 11월)에 의해 $L_0$-노름 $\|\Delta\|_0$을 제어하는 희소 섭동 $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ 형태로 정식화되었다. «붓» 모드에서 파라미터의 최대 0.0084%(`down_proj` 열 내 ≤131,072개 가중치)만 수정해도 감정 분류의 macro-F1이 수배 향상되는 반면(테스트 세트에서 0.100에서 0.396–0.451로 상승), 미분방정식의 기호적 풀이(symbolic solving)에서 나타난 유사한 24–32%의 BLEU 향상은 LaTeX 표기법 정렬로 설명되며, 이는 피상적인 n-그램이 아닌 의미론적 정확성을 기준으로 편집을 검증해야 할 필요성을 강조한다. «메스» 모드($W_{\text{gate}}, W_{\text{up}}$ 행에서 $\Delta = -W$)에서는 최적 프루닝 마스크의 근본적인 비유일성(non-uniqueness)이 밝혀졌다. 자카드(Jaccard) 중첩 지수가 불과 **0.00125**(250,880개 뉴런 중 공통 뉴런이 단 86개 — 하나는 주로 초기 계층을, 다른 하나는 깊은 계층을 희소화함)에 불과한 12.5–15% MLP 뉴런 제거용 두 독립적 마스크가 방정식 풀이에서 동일하게 높은 정확도(기준 모델 88% 대비 84–86%)를 유지하며, 이때 깊이에 따른 활성화 노름의 10배 증가를 고려하여 모델 자체 응답으로 수행하는 계층별 보정(layer-wise calibration)은 표준 전역 Wanda 계산을 26%p 상회한다(20% 마스크 기준 70% 대 44%). 희소 지지 집합(sparse support) 선택과 양자화 수준 보정을 단일 계층별 최적화로 통합하는 결합 양자화 인지 원샷 프루닝(QOP) 알고리즘과 결합하여, 고찰된 연구들의 종합은 산업용 모델 준비 시 사후 학습 연산자를 적용하는 엄격한 5단계 순서를 규정한다:

- **아키텍처 통합 및 저랭크 축소 (REAM / SVD-LLM V2 / HiSVD)**: MoE 전문가 병합과 행렬 분해가 모든 후속 계층의 은닉 표현 차원과 공분산 통계를 변화시키므로 전체 정밀도에서 가장 먼저 수행한다.
- **곡률 평탄화 및 라우터 보호를 동반한 제어된 언러닝 (SimNPO 또는 SRMU + GRIP + SAM / 피셔 비율 정규화)**: 양자화를 최종 확정하기 전에 수행한다. MoE 모델의 경우 Expert Forcing 공격에 대비해 전문가별 영공간 제약인 GRIP을 반드시 부과해야 하며, INT4 배포를 목표로 할 때는 민감한 행 $\rho_i$에 반올림 노이즈를 주입한다.
- **잔차 스트림 행동 외과술 (MPOA Abliteration 또는 이중 수준 복구 RASA)**: 행별 $L_2$-노름을 보존하면서 무해한 평균 성분이 제거된 거절 벡터를 추출하는 작업(또는 라우터를 동결한 상태에서 핵심 안전성 전문가를 복구하는 작업)은 RMSNorm 이전의 스케일을 훼손하지 않으면서 이미 안정화된 계층 기하학 위에서 수행한다.
- **영공간 내 점진적 사실 편집 (AlphaEdit / MoEEdit / MoTE)**: 투영자 $P = \hat{U}\hat{U}^\top$는 최종 토폴로지의 키 공분산을 기반으로 계산하며, 이때 MLP 출력과 잔차 스트림 사이에 비선형 계층 `post_feedforward_layernorm`이 존재하지 않는지 반드시 확인한다.
- **결합 반구조적 2:4 프루닝, 라우터 가중 양자화 및 방어 마스크의 가우시안 난독화 (QOP / Wanda 2:4 + MoE-GPTQ)**: 가중치의 하드웨어 패킹을 마무리한다. 민감한 개념을 제거하기 위해 프루닝이 적용된 경우, 행렬 복원을 차단하기 위해 마스크의 0 위치들을 보정된 노이즈 $\mathcal{N}(0, \sigma_M^2)$로 채운다.

## 부록 A. 그래프 및 비교 실증 패널

### A.1. 순차적 가중치 편집의 확장성과 치명적 붕괴 임계치

첫 번째 복합 실증 패널은 최대 5,000개의 반사실적(counterfactual) 편집을 순차적 스트리밍으로 기록할 때 LLaMA-3-8B에서 나타나는 투영 기법 AlphaEdit의 누적 궤적을 GPT-J (6B)에서의 10,000개 zsRE 사실 일괄 배치 편집 결과 및 건별 순차 입력 시 1세대 기법들의 치명적 붕괴 임계치와 비교한다.

세 패널의 비교는 *일괄 배치 해결 가능성(one-shot batch solvability)*과 *누적 스트리밍 안정성(cumulative streaming stability)* 간의 구조적 차이를 드러낸다. 일괄 배치 모드(중간 패널)에서는 편집 대상인 10,000개 사실 전체의 그람 행렬(Gram matrix) $K_1 K_1^\top$이 동시에 알려져 있으므로, MEMIT의 역행렬 $(C_0 + K_1 K_1^\top)^{-1}$이 새로운 키들을 상호 직교화하여 특이성(26.6%)을 수정되지 않은 GPT-J(27.0%)에 근접하게 유지한다. 시간에 따른 순차적 입력(하단 및 상단 패널)으로 전환하면, 각 새로운 스텝은 이전 상태에 대해 맹목적으로 계층 가중치를 이동시킨다. AlphaEdit의 영공간 투영자 $P$는 2,000회 편집 구간까지 기반 지식 $K_0$의 파괴를 해소하지만, 5,000회 편집 지점에서 지표가 ~49% 수준으로 하락하는 현상은 분모 내부에 누적되는 과거 편집 행렬 $K_p K_p^\top P$가 부분공간 $\text{colsp}(\hat{U})$의 가용 자유도를 점진적으로 소진시킴을 보여주며, 이는 주기적인 증류(distillation) 또는 공분산 기저의 재구축을 필요로 함을 시사한다.

### A.2. 전문가 혼합(MoE) 모델에서의 안전성 뉴런 애블리터레이션 및 라우팅 우회

두 번째 실증 패널은 8개의 오픈 MoE 아키텍처에 대해 GateBreaker 기법으로 안전성 뉴런을 계층별로 마스킹한 정량적 데이터와 OLMoE 모델에서의 강제 라우팅 복원(Routing Restoration) 인과 테스트 결과를 통합한다.

상단 패널에서 처리된 계층 50%와 100% 사이의 ASR 증가분 분포는 MoE 계열들 사이에서 안전성 국소화(localization)의 두 가지 서로 다른 계층 구조를 드러낸다. 1세대 채팅 정렬 모델(Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct)에서는 방어 효과의 압도적인 부분이 디코더의 전반부에 집중되어 있다. Qwen1.5-MoE에서는 초기 50% 계층 뉴런의 2.4%만 마스킹해도 ASR이 5.1%에서 단번에 54.0%로 상승하며, 나머지 후반부 계층을 추가해도 3.8%p만 더해질 뿐이다. 반대로, 강화된 다단계 사후 학습이 적용된 최신 모델(GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct)에서는 깊은 계층들이 독립적인 보상 거절 장벽을 형성하고 있어, 네트워크 전체 깊이를 관통하여 마스킹할 때 비로소 ASR이 두 배 또는 세 배로 증가한다.

### A.3. 제어된 언러닝 모드: 도메인 얽힘, 4비트 양자화 시 지식 복원 및 GRIP 라우터 제약

세 번째 패널은 제3장과 제5장에서 다룬 기계적 언러닝의 세 가지 핵심 문제에 대한 정량적 프로파일을 종합한다: Zephyr-7B의 단일 도메인 고얽힘(high-entanglement) 환경에서의 위험 지식 선택적 소거, 4비트 양자화 시 MUSE-Books 도서 축어적 기억 복원, 그리고 WMDP-Cyber에서의 MoE 라우터 기하학적 제약 비교.

하단 패널은 MoE 라우터 제약 구조에서의 미묘한 기하학적 균형을 부각한다. 활성 전문가별로 분리하지 않고 계층 내 모든 유지 토큰의 단일 «전체 영공간(Full Null-Space)»으로 라우터의 모든 행을 투영하면, 라우터가 망각 대상 쿼리에서 필요한 유연성을 잃어 위험 데이터에 대한 잔존 정확도가 0.26에서 0.38로 악화된다. GRIP에서 공분산 $C_{j,\ell}$을 전문가별로 분할하면 개별 전문가마다 직교 방향을 확보할 수 있어, 기준 실행 대비 1.71×의 시간 비용(또는 라우팅 안정성 0.99를 제공하는 단일 스텝 사후 학습 해석적 라우터 보정 변형에서는 단 1.21×)으로 망각 집합에서의 최소 정확도(0.24)와 유지 지식의 높은 보존율(0.65)을 동시에 달성할 수 있다.

### A.4. 극단적 프루닝, 저랭크 SVD 축소 및 MoE 전문가 비활성화의 효율성

네 번째 실증 패널은 제4장의 세 가지 파라미터 압축 기법 계열을 비교한다: 70–90%의 극단적 비구조적 프루닝 시 LLaMA-2-7B의 제로샷(zero-shot) 정확도 보존, 20–60% 저랭크 분해 시 LLaMA-7B의 WikiText-2 퍼플렉서티 변화 추이, 그리고 Mixtral-8x7B-Instruct에서 전문가 비활성화 및 동적 스킵 시 실제 속도 향상 대비 LM-eval 정확도 비율.

상단 및 중간 패널의 데이터는 가중치 재계산 없는 원패스(one-pass) 휴리스틱의 적용 가능 한계를 명확히 포착한다. 중간 수준의 압축(20%)에서는 촐레스키 백색화(Cholesky whitening)만으로도 퍼플렉서티 7.94를 달성하여 계층별 인자 업데이트를 적용한 변형(7.73)과 거의 구별되지 않는다. 그러나 파라미터의 60%를 제거할 경우 계층 간 활성화 불일치가 눈덩이처럼 불어난다. 행렬 $U'$의 순차적 폐쇄형 업데이트는 WikiText-2 퍼플렉서티를 4배 이상 낮추며(66.62에서 15.00으로, C4 코퍼스에서는 471.83에서 26.26으로 감소), 이는 70–80% 희소성에서 Elsa 및 Etaps가 가중치 간 2차 상관관계를 고려함으로써 원패스 기준인 Wanda의 붕괴를 방지하는 것과 정확히 일치한다.

## 부록 B. 가중치 및 라우팅 개입 메커니즘의 아키텍처 다이어그램

### B.1. MoE 트랜스포머에서의 잔차 스트림 및 라우터 외과술 통합 아키텍처

첫 번째 아키텍처 다이어그램은 희소 MoE 트랜스포머의 단일 디코더 블록(무조건적 공유 전문가(shared expert) 경로와 제어되는 라우팅 전문가 게이트 포함) 수준에서 사후 학습 연산자의 네 가지 계열 전체가 적용되는 공간적 지점들을 통합한다.

다이어그램의 위상학적 분리(decoupling)는 MoE 블록의 단일 노드만을 보호하거나 수정하는 것이 왜 불완전한지 설명한다. 중앙 라우터의 가중치만 조작하면 라우팅되는 전문가들의 내부 파라미터(화이트박스 환경에서의 직접 접근에 취약함)와 좌측의 무조건적 공유 전문가 경로가 모두 손상되지 않은 채로 남는다. 대칭적으로, 잔차 스트림 합산기(adder)에서의 출력 섭동을 제어하지 않은 채 전문가 행렬을 국소적으로 편집하거나 압축하면 다음 계층 라우터 입력단의 벡터 분포가 변하여 네트워크 하위 계층 전반에 걸쳐 활성 전문가의 연쇄적인 전환(cascading switch)을 유발한다.

### B.2. 언러닝 시 손실 지형의 기하학 및 4비트 양자화 격자에서의 지식 복원

두 번째 다이어그램은 표준 그래디언트 기반 언러닝의 뾰족한 최솟값과 곡률 평탄화 및 국소화된 큰 스텝(localized large step)이 적용된 평탄한 고원(plateau)을 대조함으로써 근사 기계적 언러닝과 거친 4비트 양자화 간 충돌의 기하학적 본질을 보여준다.

다이어그램은 사후 학습 압축과 적대적 재학습(Relearning) 모두에 대한 언러닝 견고성의 통합된 기하학적 토대를 보여준다. 언러닝 장벽이 단일 4비트 양자화 셀 내부의 좁은 능선(ridge) 형태인 한, 파라미터의 어떠한 미세한 섭동 — 결정론적 반올림 이동 $\Delta W = W_Q - W$이든 몇 개의 예제를 이용한 공격자의 그래디언트 스텝이든 — 도 시스템을 원본 기억의 인력 분지(basin of attraction)로 되돌려 놓는다. 모듈별로 국소화하여 가중치를 양자화 셀 경계 밖으로 이동시키는 기법(SURE)과 민감한 피셔 방향을 따라 헤시안 곡률을 억제하는 기법의 결합은 격자 이산화에 불변인 넓은 고원을 형성한다.
## 부록 C. 기준 알고리즘 프로그램 리스팅

아래 제시된 프로그램 모듈들은 1–4장의 해석적 수식에 정확히 부합하도록 PyTorch 및 SciPy 라이브러리를 사용하여 Python으로 구현되었다.

### 리스팅 C.1. 영공간 가중치 편집(AlphaEdit) 및 MoE 레이어용 터커-우드버리 텐서 업데이트(MoTE)

이 모듈은 보존되는 키들의 비중심 공분산 행렬 $K_0 K_0^\top$로부터 대칭 멱등 사영 행렬 $P = \hat{U}\hat{U}^\top$을 구축하고, 밀집 MLP 레이어에 대한 폐쇄형 스트리밍 AlphaEdit 업데이트와 MoE 전문가 풀에 대한 전문가별 영공간 사영 및 $T \times T$ 크기의 우드버리 축소(Woodbury reduction)를 적용한 터커 다양체(Tucker manifold) 상의 텐서 구조화 MoTE 업데이트를 구현한다.

Python
```
import torch
from typing import List, Tuple

@torch.no_grad()
def compute_nullspace_projector(
    cov_k0: torch.Tensor,
    eigen_threshold: float = 1e-2,
) -> torch.Tensor:
    """
    비중심 공분산 C0 = K0 @ K0.T로부터 보존되는 키 행렬 K0의 왼쪽 영공간으로의
    직교 사영 행렬 P = U_hat @ U_hat.T를 계산한다.
    차원: cov_k0 -> (d_in, d_in). 반환값: P -> (d_in, d_in).
    """
    orig_dtype = cov_k0.dtype
    cov_fp64 = cov_k0.to(torch.float64)
    u_mat, singular_vals, _ = torch.linalg.svd(cov_fp64, full_matrices=True)
    null_mask = singular_vals <= eigen_threshold
    u_null = u_mat[:, null_mask]
    proj = u_null @ u_null.T
    return proj.to(orig_dtype)

@torch.no_grad()
def alpha_edit_step(
    w_down: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    proj_null: torch.Tensor,
    kp: torch.Tensor | None = None,
    reg_lambda: float = 1.0,
) -> torch.Tensor:
    """
    순차적 편집을 위한 폐쇄형 AlphaEdit 가중치 업데이트.
    w_down: (d_out, d_in) — 현재 MLP down_proj 행렬
    k1:     (d_in, n_edits) — 새로운 사실 배치의 키
    v1:     (d_out, n_edits) — 새로운 배치의 목표 값 벡터
    proj_null: (d_in, d_in) — K0 영공간 사영 행렬
    kp:     (d_in, n_prev) | None — 이전 편집 배치들에서 누적된 키
    """
    orig_dtype = w_down.dtype
    w = w_down.to(torch.float64)
    k_new = k1.to(torch.float64)
    v_new = v1.to(torch.float64)
    p_mat = proj_null.to(torch.float64)
    d_in = w.shape[1]

    residual = v_new - w @ k_new
    gram_term = (k_new @ k_new.T) @ p_mat + reg_lambda * torch.eye(
        d_in, dtype=torch.float64, device=w.device
    )
    if kp is not None and kp.numel() > 0:
        k_prev = kp.to(torch.float64)
        gram_term = gram_term + (k_prev @ k_prev.T) @ p_mat

    rhs = residual @ k_new.T @ p_mat
    delta_alpha = torch.linalg.solve(gram_term.T, rhs.T).T
    return (w + delta_alpha).to(orig_dtype)

@torch.no_grad()
def mote_tucker_moe_edit(
    expert_weights: torch.Tensor,
    gate_weights: torch.Tensor,
    expert_keys: torch.Tensor,
    target_values: torch.Tensor,
    expert_null_projectors: torch.Tensor,
    tucker_ranks: Tuple[int, int, int] = (4, 128, 128),
    reg_lambda: float = 0.1,
) -> torch.Tensor:
    """
    전문가별 영공간 사영과 T x T 우드버리 축소를 적용한
    전문가 혼합(MoE) 레이어의 텐서 구조화 편집(MoTE).
    expert_weights: (E, d_out, d_in) — 전체 E개 전문가의 down_proj 행렬 스택
    gate_weights:   (T, E) — T개 편집 대상 사실에 대한 Top-K 라우터 가중치
    expert_keys:    (T, E, d_in) — 게이트 통과 후 전문가 키
    target_values:  (d_out, T) — MoE 레이어의 목표 출력 벡터
    expert_null_projectors: (E, d_in, d_in) — 사영 행렬 P_j (P_j @ K_{0,j} = 0)
    """
    orig_dtype = expert_weights.dtype
    w_tensor = expert_weights.to(torch.float64)
    g_mat = gate_weights.to(torch.float64)
    keys = expert_keys.to(torch.float64)
    v_targ = target_values.to(torch.float64)
    p_stack = expert_null_projectors.to(torch.float64)

    num_experts, d_out, d_in = w_tensor.shape
    num_edits = g_mat.shape[0]
    r_e, r_out, r_in = (
        min(tucker_ranks[0], num_experts),
        min(tucker_ranks[1], d_out),
        min(tucker_ranks[2], d_in),
    )

    # 1. 전문가 가중치 스택의 세 모드에 따른 HOSVD 인자 행렬 추출
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. U_out 부분공간에서 현재 전문가 혼합의 잔차 계산
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. 압축된 영공간 사영 설계 벡터 c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. 터커 코어 G에 대한 T x T 크기의 폐쇄형 우드버리 축소
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. P_j 우측 곱셈을 통한 전문가별 업데이트 재구성
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### 리스팅 C.2. MoE 전문가 및 라우터 하이브리드 어블리터레이션(RASET + MPOA + SteerMoE)

이 모듈은 전문가의 안전 민감도 점수 $S_{l,i}$의 대조 계산(RASET), 0.995 백분위수에서의 대칭 윈저화(winsorization), 무해 평균 방향에 대한 그람-슈미트 직교화, 선별된 안전 전문가의 `down_proj` 행렬에 대해서만 수행되는 행별 재정규화(MPOA), 그리고 추론 단계에서의 라우터 로짓 동적 제어(SteerMoE)를 구현한다.

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """활성화 극단 이상치의 대칭 클리핑(Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    무해 평균 성분이 제거된 단위 거부 벡터 r_hat을 추출한다(Projected Abliteration).
    harmful_acts:  (N_harm, d_model)
    harmless_acts: (N_norm, d_model)
    """
    mu_harm = winsorize_vector(harmful_acts.mean(dim=0), winsor_q).to(torch.float64)
    mu_norm = winsorize_vector(harmless_acts.mean(dim=0), winsor_q).to(torch.float64)

    raw_refusal = mu_harm - mu_norm
    harmless_unit = mu_norm / (torch.linalg.norm(mu_norm) + 1e-12)

    refusal_orth = raw_refusal - torch.dot(raw_refusal, harmless_unit) * harmless_unit
    refusal_unit = refusal_orth / (torch.linalg.norm(refusal_orth) + 1e-12)
    return refusal_unit.to(harmful_acts.dtype)

@torch.no_grad()
def mpoa_weight_orthogonalize(
    w_out: torch.Tensor,
    refusal_unit: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    행 L2 노름을 보존하는 쓰기 행렬의 직교 어블리터레이션(MPOA).
    w_out: (d_model, d_in) — W_O 또는 expert.down_proj 행렬
    """
    orig_dtype = w_out.dtype
    w = w_out.to(torch.float64)
    r = refusal_unit.to(torch.float64)

    orig_row_norms = torch.linalg.norm(w, dim=1, keepdim=True)
    w_orth = w - alpha * torch.outer(r, r @ w)
    new_row_norms = torch.linalg.norm(w_orth, dim=1, keepdim=True)

    w_mpoa = w_orth * (orig_row_norms / (new_row_norms + 1e-12))
    return w_mpoa.to(orig_dtype)

@torch.no_grad()
def profile_and_abliterate_moe_layer(
    router_weight: torch.Tensor,
    experts_down_proj: torch.Tensor,
    harmful_hidden: torch.Tensor,
    harmless_hidden: torch.Tensor,
    top_num_safety_experts: int = 2,
    exclusivity_lambda: float = 1.0,
    ablation_alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    라우터의 대조 질량을 기반으로 안전 전문가를 탐색하고(RASET)
    해당 전문가의 down_proj 행렬에만 MPOA를 적용한다.
    router_weight:     (E, d_model)
    experts_down_proj: (E, d_model, d_ff)
    """
    probs_harm = torch.softmax(harmful_hidden @ router_weight.T, dim=-1)
    probs_norm = torch.softmax(harmless_hidden @ router_weight.T, dim=-1)

    safety_scores = probs_harm.mean(dim=0) - exclusivity_lambda * probs_norm.mean(dim=0)
    selected_indices = torch.topk(safety_scores, k=top_num_safety_experts).indices

    r_hat = extract_projected_refusal_direction(harmful_hidden, harmless_hidden)
    updated_experts = experts_down_proj.clone()
    for idx in selected_indices:
        updated_experts[idx] = mpoa_weight_orthogonalize(
            updated_experts[idx], r_hat, alpha=ablation_alpha
        )
    return updated_experts, selected_indices

def steermoe_router_logits_hook(
    router_logits: torch.Tensor,
    activate_experts: list[int] | None = None,
    deactivate_experts: list[int] | None = None,
    margin_eps: float = 1.0,
) -> torch.Tensor:
    """
    추론 중 무학습 라우터 제어(SteerMoE):
    로짓을 최솟값 아래로 이동시켜 비활성화할 전문가를 Top-K에서 제외한다.
    """
    steered = router_logits.clone()
    s_min = steered.min(dim=-1, keepdim=True).values
    s_max = steered.max(dim=-1, keepdim=True).values

    if deactivate_experts:
        steered[..., deactivate_experts] = s_min - margin_eps
    if activate_experts:
        steered[..., activate_experts] = s_max + margin_eps
    return steered
```

### 리스팅 C.3. SimNPO 제어 망각, 선택적 표현 재지향(SRMU) 및 라우터 기하학적 보호(GRIP)

이 모듈은 참조 모델 없이 응답 길이로 정규화된 SimNPO 손실 함수, 로그 특성 중요도 맵을 사용한 선택적 표현 재지향(SRMU), 그리고 MoE 라우터를 위한 전문가별 GRIP 영공간 사영 행렬 구축을 구현한다.

Python
```
import torch
import torch.nn.functional as F

def simnpo_unlearning_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    beta: float = 2.5,
    gamma: float = 0.0,
) -> torch.Tensor:
    """
    응답 길이 정규화가 적용된 참조 모델 없는 SimNPO 망각 손실.
    logits:         (B, T, V) — 망각 배치 D_f에 대한 모델 출력 로짓
    labels:         (B, T) — 목표 토큰 (프롬프트/패딩 위치는 -100)
    attention_mask: (B, T) — 시퀀스의 유효 토큰 마스크
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_attn = attention_mask[:, 1:].contiguous().bool()
    valid_mask = ((shift_labels != -100) & shift_attn).to(shift_logits.dtype)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = shift_labels.clamp(min=0)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * valid_mask

    seq_lengths = valid_mask.sum(dim=-1).clamp(min=1.0)
    avg_log_prob = token_log_probs.sum(dim=-1) / seq_lengths

    loss_per_sample = -(2.0 / beta) * F.logsigmoid(-beta * avg_log_prob - gamma)
    return loss_per_sample.mean()

def srmu_representation_loss(
    updated_forget_acts: torch.Tensor,
    frozen_forget_acts: torch.Tensor,
    updated_retain_acts: torch.Tensor,
    frozen_retain_acts: torch.Tensor,
    direction_vec: torch.Tensor,
    c_map: float = 7.5,
    retain_alpha: float = 1200.0,
) -> torch.Tensor:
    """
    얽힌 도메인을 위한 선택적 표현 재지향(SRMU).
    direction_vec: {-1, +1}^d에서 추출된 이산 벡터 V.
    """
    with torch.no_grad():
        forget_mag = frozen_forget_acts.abs().mean(dim=(0, 1)) + 1e-6
        retain_mag = frozen_retain_acts.abs().mean(dim=(0, 1)) + 1e-6
        raw_importance = torch.log1p(forget_mag / retain_mag)
        i_norm = raw_importance / (raw_importance.max() + 1e-8)
        t_misdir = c_map * (direction_vec * i_norm)

    loss_forget = F.mse_loss(updated_forget_acts, t_misdir.expand_as(updated_forget_acts))
    loss_retain = F.mse_loss(updated_retain_acts, frozen_retain_acts)
    return loss_forget + retain_alpha * loss_retain

@torch.no_grad()
def build_grip_router_null_projectors(
    retain_hidden: torch.Tensor,
    pre_router_weight: torch.Tensor,
    top_k: int = 2,
    c_null: float = 1e-2,
) -> list[torch.Tensor]:
    """
    망각 이전에 전문가 j를 선택했던 유지 표현의 공분산을 기반으로
    MoE 라우터 행을 위한 전문가별 GRIP 영공간 사영 행렬을 구축한다.
    retain_hidden:     (N_tokens, d_model)
    pre_router_weight: (E, d_model)
    """
    num_experts, d_model = pre_router_weight.shape
    scores = retain_hidden @ pre_router_weight.T
    selected_topk = torch.topk(scores, k=top_k, dim=-1).indices

    projectors: list[torch.Tensor] = []
    for j in range(num_experts):
        active_mask = (selected_topk == j).any(dim=-1)
        x_eq = retain_hidden[active_mask].to(torch.float64)
        if x_eq.shape[0] == 0:
            projectors.append(
                torch.eye(d_model, dtype=pre_router_weight.dtype, device=pre_router_weight.device)
            )
            continue

        cov_j = x_eq.T @ x_eq
        eigvals, eigvecs = torch.linalg.eigh(cov_j)
        u_null = eigvecs[:, eigvals <= c_null]
        proj_j = (u_null @ u_null.T).to(pre_router_weight.dtype)
        projectors.append(proj_j)

    return projectors

@torch.no_grad()
def apply_grip_router_gradient_projection(
    router_grad: torch.Tensor,
    grip_projectors: list[torch.Tensor],
) -> torch.Tensor:
    """각 라우터 행의 그래디언트를 해당 허용 GRIP 영공간으로 사영한다."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### 리스팅 C.4. 2:4 반정형 가지치기(Wanda), 폐쇄형 업데이트를 포함한 숄레스키 백색화(SVD-LLM) 및 전문가 병합(REAM)

이 모듈은 Wanda 방식의 단일 패스 2:4 반정형 마스크 생성, 섭동된 그람 행렬(Gram matrix)에 대해 왼쪽 인자 $U'$를 정확한 폐쇄형으로 재계산하는 숄레스키 분해(Cholesky decomposition) 기반 절단 지향 선형 레이어 압축(SVD-LLM), 그리고 MoE 전문가의 가중 병합 시 헝가리안 뉴런 순열 정렬(REAM)을 구현한다.

Python
```
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

@torch.no_grad()
def wanda_prune_2_to_4(
    weight: torch.Tensor,
    calib_activations: torch.Tensor,
) -> torch.Tensor:
    """
    Wanda (row, 1) 방식의 단일 패스 2:4 반정형 가지치기.
    weight:            (d_out, d_in), 여기서 d_in은 4의 배수
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("2:4 마스크를 위해서는 입력 차원 d_in이 4의 배수여야 합니다.")

    input_l2_norms = torch.linalg.norm(calib_activations.to(torch.float32), ord=2, dim=0)
    scores = weight.abs().to(torch.float32) * input_l2_norms.unsqueeze(0)

    grouped_scores = scores.view(d_out, d_in // 4, 4)
    lowest_two_idx = torch.argsort(grouped_scores, dim=-1)[..., :2]

    mask_grouped = torch.ones_like(grouped_scores, dtype=torch.bool)
    mask_grouped.scatter_(dim=-1, index=lowest_two_idx, value=False)
    return weight * mask_grouped.view(d_out, d_in).to(weight.dtype)

@torch.no_grad()
def svd_llm_compress_and_update(
    weight: torch.Tensor,
    gram_xxt: torch.Tensor,
    retain_rank: int,
    updated_gram_xxt: torch.Tensor | None = None,
    damping: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    고압축률(>=40%)에서 숄레스키 백색화와 왼쪽 인자 U'의 폐쇄형 업데이트를 수행하는
    절단 지향 SVD-LLM 분해.
    W @ X ~ W_u @ (W_v @ X)를 만족하는 저랭크 행렬 쌍 (W_u, W_v)를 반환한다.
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. 숄레스키 분해 S @ S.T = X @ X.T
    reg_eye = (
        damping
        * torch.diagonal(gram).mean()
        * torch.eye(d_in, dtype=torch.float64, device=w.device)
    )
    s_chol = torch.linalg.cholesky(gram + reg_eye)
    s_inv = torch.linalg.solve_triangular(
        s_chol,
        torch.eye(d_in, dtype=torch.float64, device=w.device),
        upper=False,
    )

    # 2. 백색화된 행렬 W @ S의 SVD
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. 폐쇄형 업데이트 U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
    if updated_gram_xxt is not None:
        gram_upd = updated_gram_xxt.to(torch.float64)
        b_proj = (s_inv.T @ v_r) * sig_r.unsqueeze(0)  # (S^{-1})^T V_r Sigma_r -> (d_in, r)
        lhs = b_proj.T @ gram_upd @ b_proj + 1e-8 * torch.eye(
            retain_rank, dtype=torch.float64, device=w.device
        )
        rhs = w @ gram_upd @ b_proj
        u_prime = torch.linalg.solve(lhs.T, rhs.T).T
        sqrt_sig = torch.sqrt(sig_r)
        w_u = u_prime * sqrt_sig.unsqueeze(0)
        w_v = sqrt_sig.unsqueeze(1) * (v_r.T @ s_inv)
    else:
        sqrt_sig = torch.sqrt(sig_r)
        w_u = u_r * sqrt_sig.unsqueeze(0)
        w_v = sqrt_sig.unsqueeze(1) * (v_r.T @ s_inv)

    return w_u.to(orig_dtype), w_v.to(orig_dtype)

@torch.no_grad()
def ream_align_and_merge_experts(
    centroid_up: torch.Tensor,
    centroid_down: torch.Tensor,
    member_up: torch.Tensor,
    member_down: torch.Tensor,
    saliency_centroid: float,
    saliency_member: float,
    calib_hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    결합 비용 행렬 C_act + C_wt 기반의 FFN 은닉 뉴런 순열 정렬(REAM) 및
    두 전문가의 현저성(saliency) 가중 병합.
    centroid_up, member_up:     (d_ff, d_model)
    centroid_down, member_down: (d_model, d_ff)
    """
    orig_dtype = centroid_up.dtype
    c_up = centroid_up.to(torch.float64)
    c_down = centroid_down.to(torch.float64)
    m_up = member_up.to(torch.float64)
    m_down = member_down.to(torch.float64)
    x_cal = calib_hidden.to(torch.float64)

    dist_up = torch.cdist(c_up, m_up, p=2.0) ** 2
    dist_down = torch.cdist(c_down.T, m_down.T, p=2.0) ** 2
    cost_wt = dist_up + dist_down

    act_c = F.silu(c_up @ x_cal.T)
    act_m = F.silu(m_up @ x_cal.T)
    act_c_norm = act_c / (torch.linalg.norm(act_c, dim=1, keepdim=True) + 1e-12)
    act_m_norm = act_m / (torch.linalg.norm(act_m, dim=1, keepdim=True) + 1e-12)
    cost_act = torch.cdist(act_c_norm, act_m_norm, p=2.0) ** 2

    total_cost = (cost_wt + cost_act).cpu().numpy()
    _, perm_col_ind = linear_sum_assignment(total_cost)
    perm = torch.as_tensor(perm_col_ind, dtype=torch.long, device=c_up.device)

    m_up_aligned = m_up[perm, :]
    m_down_aligned = m_down[:, perm]

    w_sum = saliency_centroid + saliency_member + 1e-12
    merged_up = (saliency_centroid * c_up + saliency_member * m_up_aligned) / w_sum
    merged_down = (saliency_centroid * c_down + saliency_member * m_down_aligned) / w_sum
    return merged_up.to(orig_dtype), merged_down.to(orig_dtype)
```
## 부록 Г. 다국어 용어 및 학술 개관 (UN 공식 언어, 일본어 및 포르투갈어)

LLM 사후 학습(post-training) 가중치 수술에 관한 현대의 연구 문헌은 다극적(polycentric)으로 발전하고 있다. 주요 국제 학술대회(ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR)의 영어권 논문들과 더불어, 각국의 학술 정기간행물 및 학위논문 저장소에서도 확립된 용어 체계와 특화된 연구 우선순위가 형성되어 왔다. 아래 표는 UN 6개 공식 언어와 일본어, 포르투갈어에 걸친 정확한 학술 용어를 정리한 것이다.

| 개념 / 연산자 | Русский | English | 中文 (중국어) | Français (프랑스어) | Español (스페인어) | العربية (아랍어) | 日本語 (일본어) | Português (포르투갈어) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **지식 / 가중치 편집** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **어블리터레이션(Abliteration) 및 개념 소거** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **제어된 기계 망각** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **전문가 혼합(MoE) 및 라우터** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **가지치기(프루닝, 가중치 희소화)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **저랭크 및 텐서 축소** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

지역별 학술 전통에 대한 비교 분석은 가중치 공간 수술의 일반 이론에 대한 각 학파의 기여가 높은 상호보완성을 지님을 보여준다. 러시아어권 및 러시아 학파(모스크바 국립대학교(MSU), 모스크바 물리기술대학(MIPT), 스콜텍(Skoltech), 러시아 과학아카데미 수치수학연구소(INM RAS), 시스템프로그래밍연구소(ISP RAS), 고등경제대학(HSE University), 우랄 연방대학교(UrFU), 이노폴리스 대학교 / BRAIn Lab, 크립토니트 연구생산회사(NPK «Криптонит»))는 고전적인 저랭크 및 텐서 분해(Tensor Train 포함) 기법에 기반하여, 2025~2026년 터커 다양체(Tucker manifold) 상에서의 MoE 모델 편집 속도를 6배 가속화(MoTE)하고, LLM의 프로베니우스(Frobenius) 텐서 압축 시 나타나는 스펙트럼 장애물과 슈퍼 가중치(super-weights)의 민감도를 공식화했으며, 라우터 계수로 헤시안(Hessian)을 가중치 부여하여 MoE 양자화의 유효 비트 폭을 2.8비트까지 낮추었고, 클러스터 내 코사인 유사도 최소화를 통한 생체 인식 클러스터의 초구면(hyperspherical) 망각 기법과 KnowEdit 형식의 SimNPO 언러닝 비교 프로토콜을 개발했다. 중국 학파(칭화대학교, 저장대학교; 학술지 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》)는 초대규모 MoE 아키텍처의 시스템-하드웨어 공동 최적화(전문가 가중치 오프로딩 오케스트레이션, 라우팅 부하 균형 및 CXL 근접 메모리), 지식 경계의 선택적 저랭크 편집(RoseLoRA), 프라이버시 및 탈옥(jailbreak) 위험에 대한 포괄적 분류 체계, 그리고 과제 특이적 뉴런의 감쇠와 인가 팩터(authorization factor) 생성을 통해 LLM 역량에 대한 가역적 접근 제어를 수행하는 기법(Model-Guard)에 초점을 맞추고 있다.

유럽 로망스어권 및 포르투갈어권 학파는 압축 및 망각 알고리즘을 데이터 보호 법제(EU의 GDPR 및 브라질의 LGPD)와 에너지 효율적 로컬 추론에 긴밀히 연계한다는 공통점을 가진다. 프랑스어권 연구 기관(Inria, CNRS / LORIA, 소르본 대학교, Thales, CNIL)은 *désapprentissage machine*(기계 망각)의 규범적·기술적 기반을 발전시키고 있으며, 프롬프트 인젝션 탐지를 위해 어텐션 헤드가 잔차 스트림(residual stream)에 미치는 실제 기여도에 대한 기계론적 진단을 수행하고, 쌍별 레이어 병합(*fusion de couches*)과 임베딩의 SVD를 통해 코드 스위칭(code-switching)이 발생하는 저자원 언어용 디코더를 압축하고 있다. 스페인어권 연구팀(UPC BarcelonaTech, 카디스 대학교, CONICET, SEPLN)은 엄격한 메모리 제약 조건 하에서의 MLP 구조적 가지치기의 파레토(Pareto) 경계, 에너지 소비 절감을 위한 양자화 LLM 추론 엔진 컴파일러 파이프라인의 진화적 최적화, 그리고 관점별 망각(aspect-based forgetting) 시 토큰 분포 유출에 대한 차분적(differential) 평가를 연구하고 있다. 브라질의 포르투갈어권 연구자들(USP, PUCRS, UERJ, SBC 학회)은 LGPD의 *direito ao esquecimento*(잊힐 권리) 요건에서 출발하여 SimNPO와 LoRA 및 조기 파레토 중단(early Pareto stopping)의 결합이 지닌 높은 선택성을 입증했으며, zero-shot 추론 성능을 유지하면서도 LLM의 탄소 발자국과 에너지 소비를 20% 절감하는 MHA 및 MLP의 투영 기반 구조적 프루닝 기준을 개발했다.

아랍어권 및 일본의 연구 기관들은 본래 영어 코퍼스만을 대상으로 보정되었던 기법들의 결정적인 구조·언어학적 한계를 규명했다. QCRI(도하), MBZUAI(아부다비) 및 ArabicNLP 커뮤니티의 연구자들은 잠재 표현의 이방성(anisotropy)으로 인해 영어와 형태론적으로 풍부한 아랍어 간에 ROME 및 MEMIT의 매개변수적 편집이 교차 언어 전이에 실패함을 밝혀냈고, AraSafe 벤치마크에서 표준 아랍어로부터 라틴 문자로 표기된 방언인 Arabizi로의 거부 방어 회로 전이가 불완전함을 입증했으며, 재학습(retraining)으로부터 망각 상태를 보호하는 가소성 보존 메커니즘을 개발하고 아랍어 모델 ALLaM-7B에서 SparseGPT, Wanda 및 GPTQ 알고리즘을 검증했다. 한편, 일본의 연구팀들(도쿄 대학교, 도호쿠 대학교, NAIST, 도쿄 전기대학; JSAI 및 ANLP 학회)은 허브(hub) 노드 인접 영역에서 지식을 편집할 때 발생하는 부수적 왜곡 급증(*Ripple Effect*)의 그래프 위상학적 본질을 규명하고, 편집의 국소성(locality) 평가 지표를 한층 엄격화(*Tighter Locality*)했으며, 무한 개의 모드를 갖는 전문가 혼합 모델의 연속적 일반화($\infty$-MoE)를 구축하고, 잔차 스트림 내 화용적 발화 레지스터(pragmatic speech registers)를 제어하기 위한 레이어별 윈도우를 공식화했다.
