# Expert Extraction, Reduction, and Cross-Architectural Transfer in Mixture-of-Experts Models: Synchronization Mechanisms and Router Calibration

Sparsely-Gated Mixture-of-Experts (SMoE) architectures scale the capacity of language and multimodal transformers to hundreds of billions and trillions of parameters at fixed per-token computational cost, yet introduce a pronounced asymmetry between memory and compute: in fine-grained models with 256 experts per layer, routed subnetworks account for up to 89.6% of all weights (32.212 billion out of 35.952 billion parameters) while activating only 3.1% of expert parameters per token, yielding a 32:1 memory-to-compute ratio. This monograph systematizes the mathematical mechanisms, algorithms, and engineering protocols for expert extraction, pruning (dropping), merging, and transfer into homogeneous and heterogeneous architectures, as well as methods for weight and activation-frequency synchronization and router calibration as of December 2026. The analysis draws on peer-reviewed publications and scientific preprints in the six official UN languages: the English-language corpus from NeurIPS, ICLR, ICML, ACL, and EMNLP (2022–2026), Chinese-language systems research in *计算机研究与发展* (*Journal of Computer Research and Development*), *自动化学报*, *软件学报*, and technical reports for the DeepSeek, Qwen, and GLM families, Russian-language papers in *Proceedings of ISP RAS* (*Труды ИСП РАН*) and architectural publications by the developers of the GigaChat 4 hybrid models, French-language works from the HAL archive, CNRS, and the CORIA-TALN conference, Spanish-language publications from the SEPLN/IberLEF society and the BSC ecosystem, as well as the Arabic-language scientific corpus and developments from MBZUAI, KAUST, and SDAIA.

A synthesis of theoretical estimates and experimental data from 2024–2026 reveals four key regularities of expert model engineering. First, in fine-grained SMoEs, one-shot expert pruning that accounts for activation norms and gate weights (`REAP`, `MAN`, `DO-ACP`, `OptEP`) systematically outperforms naive weight merging on generative coding and mathematics tasks: merging deprives the router of the ability to independently modulate subnetworks and introduces an irreducible error proportional to the variance of the routing policy $\operatorname{Var}[r(x)]$, causing up to a 100-fold collapse in functional subspace spread in later layers. Second, when pruning or deactivating experts, a strict **Trained Scale Rule** applies: forcing the weights of surviving experts to renormalize to unity in models trained without post-TopK normalization (`DeepSeek-V2-Lite`, `OLMoE`) disrupts the amplitude balance with the residual stream and causes perplexity to spike from 17.21 to 258,621.64, whereas omitting renormalization in normalized architectures (`Qwen3`, `Granite`, `Moonlight`) artificially weakens the contribution of the expert branch.

Third, isolated calibration of only the router parameters (`Router-Only FT` or `Router-Only KD`) after aggressive compression can correct the mixing-weight shift ($e_{\text{route}}^p$), yet with frozen subnetworks it fails to eliminate the functional distortion of lost expert paths ($e_{\text{path}}^p$): in a resource-normalized comparison across 28 benchmarks, tuning only the router yields an average of +0.08 to +0.13 percentage points (pp) of accuracy recovery, compared to +2.78 to +3.49 pp when jointly fine-tuning all surviving weights (`Full FT`) or performing layer-wise reconstruction (`EWU`). Fourth, in heterogeneous cross-architectural transfer between models of differing width and depth, an information-theoretic audit of parameter transferability (December 2026) shows that static weight projection without paired activations or teacher outputs often reduces to a regularization effect on the recipient model side: on the `Qwen → Llama` transfer path, the full pipeline yields +12.86 macro-F1 over the base model, yet a control replacement of the target donor with a valid adapter of the same rank from an unrelated task changes the result by only +0.19 macro-F1 (95% confidence interval from -1.67 to +2.05 crosses zero); consequently, verifiable cross-family transfer relies on aligning paired activations via orthogonal Procrustes (`THESEUS`), Brownian distance correlation (`BDC-Merge`), or optimal transport (`Transport and Merge`).

## Chapter 1. Architectural Basis of Sparsely-Gated Mixture-of-Experts and the Scientific Corpus in UN Languages

### 1.1. The Multilingual AI Research Landscape Across Official UN Languages (2022–2026)

The decentralization of foundation model research has forged complementary scientific schools and established terminology across all six official UN languages. The English-language corpus of arXiv preprints and proceedings of NeurIPS, ICLR, ICML, ACL, and EMNLP defines the mathematical apparatus for importance estimation, cooperative pruning (`REAP`, `OptEP`, `PRIME`, `DPMA`, `MESA`), `MoE-to-Dense` conversion, and cross-architectural subspace transport. Chinese-language periodical literature—notably the foundational survey by Shi Hongzhi et al. in *计算机研究与发展* (2025, Vol. 62, No. 5, pp. 1164–1189, "大模型时代的混合专家系统优化综述"), the paper by Zhang Yunqiu and Yin Ce in *软件学报* (2025, Vol. 36, No. 11, pp. 5213–5226) on MoE inference optimization under abrupt parameter mutations, publications in *自动化学报* (2026, Vol. 52, Nos. 4 and 8) on dynamic merging of LoRA experts and routing balancing, and industry works on co-designing Multi-head Latent Attention (MLA) with a "1 shared + 256 routed experts" structure—focuses on fine-grained FFN segmentation, auxiliary-loss-free load management, and overcoming memory walls via CXL interconnects and hybrid offloading.

In the Russian-language academic and industrial corpus, research progresses along two tracks: mathematical analysis of classical and deep mixtures of experts (publications on Math-Net.ru, CyberLeninka, and ISP RAS) and the construction of large-scale hybrid MoE systems. In *Proceedings of ISP RAS* (*Труды ИСП РАН*, 2026, Vol. 38, Issue 6, Part 1, pp. 123–138), D.R. Poymanov formalized a modification of post-training GPTQ quantization for MoE, incorporating the construction of a high-entropy multi-domain calibration set, weighting of Hessians by router coefficients $G_i(x)$, and mixed INT2/INT3 precision guided by an expert sensitivity metric, enabling compression of `Qwen3-30B-A3B` and `Mixtral-8x7B` down to an average of 2.8 bits with minimal loss in generation quality. According to a technical publication by Sber developers on Habr (2026, with contributions from AIRI researchers on compute kernels and agentic data), the open `GigaChat 4` family (37B and 708B parameter models with a native context length up to 1M tokens) combines recurrent Gated DeltaNet (GDN) layers, MLA latent attention with the sparse DSA mechanism, and MoE layers (192 or 256 routed experts plus 1 shared expert with Top-8 selection), and employs the `R3` route-replay mechanism to synchronize trajectories during reinforcement learning (RL).

The French-language corpus (the HAL open science archive, CNRS laboratories, Sorbonne Université, INRIA, the CORIA-TALN 2025 and RÉCITAL/TALN 2026 conferences, as well as the OQLF normative AI lexicon) advances information-theoretic routing and generative mixtures of experts: the `MOSAIC` system (Dubois, Piantanida, Yvon, CORIA-TALN 2025) derives optimal router weights over an ensemble of language models via Kullback–Leibler minimax regret and maximization of conditional mutual information, while the `GZSL-MoE` architecture (Alboody et al., HAL 2025) embeds sparse expert layers (8 experts, Top-2 selection) into both generator and discriminator for zero-shot segmentation of 3D LiDAR point clouds. Spanish-language research (SEPLN and IberLEF 2020–2026 conferences, Dialnet, UNED, UPV archives, and Barcelona Supercomputing Center models) focuses on applied multi-encoder and multilingual MoEs: within the WomenHelp shared task at IberLEF/SEPLN 2026, Algarra and Jimeno (BBVA AI Factory) introduced the lightweight `MoECORN` architecture, combining 10 differently sized pretrained transformers (including `BSC-LT/ModernBERT`, widths from 384 to 1024) through projection layers, a global residual branch, and a threshold-specific Softmax router. In the Arabic-language segment and Middle Eastern research centers (MBZUAI in the UAE, KAUST and SDAIA/HUMAIN in Saudi Arabia, the Shamra Academia index, and Hyper.ai Arabic-language reviews), researchers have created `MixtureKit` (Chamma, El Herraoui, Shang, MBZUAI, ACL 2026, verified on Arabic–Latin code-switching), a modular framework for assembling MoEs from arbitrary checkpoints, and sovereign Arabic–English models (`Jais 2` 8B/70B, `ALLaM`), while actively disseminating cross-lingual neuron-level expert extraction methods (such as `NeuronMoE` / `نيورون موي`, Li & Yanaka, presented at EACL 2026 in Rabat).

| Concept / Mechanism | Russian (RU) | English (EN) | Chinese (ZH) | French (FR) | Spanish (ES) | Arabic (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **Mixture-of-Experts** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **Expert pruning** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **Expert merging** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **Router (gate)** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **Load balancing** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **Weight synchronization and alignment** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **Upcycling / Downcycling** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. Formalization of SMoE Layers: Coarse-Grained, Fine-Grained, and Hybrid Topologies

In an $L$-layer transformer, the standard dense feed-forward network (FFN) block at layer $l \in \{1, \dots, L\}$ is replaced by a pool of $N_r$ routed experts $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$, an optional set of $N_s \ge 0$ always-active shared experts $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$, and a router $G_l$. In modern language models, each expert is a gated SwiGLU block with input dimension $d$ and intermediate dimension $d_{\text{expert}}$, parameterized by three matrices $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, $W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$, and $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$:

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$ Given the token hidden representation $x_{l,t} \in \mathbb{R}^d$, the linear router computes a logit vector $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$, where the rows of matrix $W_{r,l} \in \mathbb{R}^{N_r \times d}$ act as expert centroids. The semantics of transforming logits $z_{l,t}$ into an active index set $\mathcal{K}_{l,t}$ ($|\mathcal{K}_{l,t}| = k$) and mixing weights $g_{l,t,i}$ defines three architectural families, whose differences directly govern the correctness of pruning, transfer, and rerouting operations.

The first family implements the **TopK-then-Softmax** scheme (`Mixtral-8x7B` and classical upcycling configurations): $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$ is selected first, after which Softmax is computed only over the $k$ selected logits, $g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$. The sum of active weights here is always equal to 1, ensuring functional equivalence with the dense donor at step zero of upcycling when $k > 1$, while ignoring the absolute probability mass of discarded logits. The second family uses the **Softmax-then-TopK** order, computing the distribution across the entire bank $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$ prior to selecting $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$, and splits into two subtypes: *unnormalized models* (`Raw`, e.g., `OLMoE-1B-7B` and `DeepSeek-V2-Lite`), where $g_{l,t,i} = p_{l,t,i}$ and the total weight of the expert branch is strictly less than one ($m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$), and *renormalized models* (`Renorm`, e.g., `Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `IBM Granite`), where weights are divided by the sum of the active pool $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$, restoring $m_{\mathcal{K}} = 1$. The third family—**independent sigmoid routing with selection bias** (`DeepSeek-V3`, `Moonlight`, `GLM-5`, `MiniMax-M2`)—scores each expert's affinity via $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$, eliminating mutual competition in the Softmax denominator. Top-$k$ selection is performed on the biased scores $s_{l,t,j} + b_{l,j}$ (often with preliminary group filtering `n_group` → `topk_group`), whereas the final gating weight is formed from the original unbiased scores $s_{l,t,i}$ with normalization and multiplication by a scaling constant $c$ (`routed_scaling_factor`, equal to 2.446 in `Moonlight`):

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$ The output of a hybrid MoE layer with a residual connection sums the input vector, the contribution of always-active shared experts (which accumulate foundational cross-domain knowledge), and the weighted response of the selected routed subnetworks:

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$ The industry transition in 2024–2026 from coarse-grained architectures (`Mixtral-8x7B`, 8 full-FFN-width experts) to fine-grained topologies (`Qwen3`, `DeepSeek-V3`, `Qwen3.8-Flash-Next`, `GigaChat 4` with 128–512 narrow experts per layer) has radically transformed both the combinatorial capacity of expert combinations and the structure of their redundancy.

| Model / Family | Total / Active Parameters | Layers ($L$) and Attention Type | $d_{\text{model}}$ / $d_{\text{expert}}$ | Expert Pool ($N_r + N_s$) and $k$ | Gate Semantics and Scale |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 layers (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax (norm., $\lambda_{\text{aux}} \approx 0.001$) |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 MoE layers (MLA) | 2048 / 1408 | 64 + 2, Top-6 | Softmax without post-TopK renormalization (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 layers (768 exp. total) | 2880 / 2880 | 32 + 0, Top-4 | Softmax (overdispersed regime, $\lambda_{\text{aux}} = 0.9$) |
| **Qwen3-30B-A3B** | 30B / 3.0B (6.25% exp.) | 48 layers (GQA) | 2048 / 768 | 128 + 0, Top-8 | Softmax with post-TopK renormalization (`Renorm`) |
| **GigaChat 4 37B** (Sber report) | 37B / ~3.8B | 32 layers (24 GDN / 8 MLA+DSA) | 2560 / fine-grained | 192 + 1, Top-8 | Hybrid routing + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+ (87.25 GiB in 4-bit) | 48 layers (36 recur. / 12 full) | 2560 / 640 | 512 + 1, Top-10 | Fine-grained normalized router |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 layers | fine-grained | 256 + shared, Top-8 | Normalized Softmax |
| **Qwen3-235B-A22B** | 235B / 22B | Deep GQA stack | fine-grained | 128 + 0, Top-8 | Softmax with post-TopK renormalization |
| **DeepSeek-V3** | 671B (685B with MTP) / 37B | 61 layers (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoid + ALF-LB bias $b_i$ + group TopK |
| **GigaChat 4 708B** (Sber report) | 708B / ~41B | 64 layers (48 GDN / 16 MLA+DSA) | 7168 / fine-grained | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

   Spectral singular value decomposition of the mean expert output matrices $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ in fine-grained models (`DeepSeek-V2-Lite` with N = 64 and `Qwen3-30B-A3B` with N = 128) reveals high linear redundancy within each layer: the maximum stable rank $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ across all layers is only **9.3–16.4**, and the maximum number of effective distribution modes does not exceed **21.2–27.2** (redundancy is estimated at 63–65%). At the same time, models with balanced routing and no dead experts exhibit strict cross-domain segregation: in a 256-expert architecture, the overlap of the top-64 experts for general text (`WikiText`) and source code is **0.164**—substantially below the random baseline of **0.250**—the union of their top-128 sets already covers 198 of the 256 experts, and the specialization index increases with depth from 0.135 nats at layer 0 to 0.338 nats at layer 39. Consequently, models pruned for a single narrow domain lose transferability to other domains, and preserving multitask capability requires selection algorithms that account for subspace geometry and domain distribution.
## Chapter 2. Expert Selection and Removal: From First-Order Metrics to Cooperative and Continuous Optimization

### 2.1. The Theoretical Dilemma of Reduction: Manifold Preservation Under Pruning vs. Collapse Under Merging

Post-training reduction of a layer's expert pool from $N$ to a target budget $K_{\text{ret}} = \lfloor r N \rfloor$ relies on three elementary operations over parameters and routing slots: **removal (pruning)** of an expert with masking of its slot in the router, **merging** of the parameters of multiple experts into a single module, and **slot replacement / absorption**, in which the weight matrices are removed, but the routing slot is redirected to a surviving expert or a compact approximator.

Early work on MoE compression was dominated by the hypothesis that expert merging (`MC-SMoE`, `HC-SMoE`, `EEP`) is preferable to pruning, since it preserves an averaged representation of less significant subnetworks and demonstrates gains in perplexity and on multiple-choice question answering (MCQA) benchmarks. An analytical comparison of mean squared reconstruction errors $E = \|h(x) - \hat{h}(x)\|_2^2$, carried out by Lasby et al. (`REAP`, 2025/2026), revealed the reason for the opposite behavior on generative tasks and fine-grained SMoEs.

When reducing an elementary pair of experts $(f_i, f_j)$ to a single module in a normalized layer ($\sum_{k \in T(x)} g_k(x) = 1$), pruning expert $j$ yields the renormalized output $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$, whereas one-shot merging replaces the pair with a function $\tilde{f}(x)$ and sums their gates: $\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$. Defining a local input-dependent mixing ratio $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$ over the set of tokens with $g_i(x) + g_j(x) > 0$, the original contribution of the pair can be written as:

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$

Since the merged expert $\tilde{f}(x)$ does not depend on the dynamic ratio $r(x)$, tying the two gates into the sum $g_i(x) + g_j(x)$ deprives the router of a degree of freedom and induces an **irreducible error proportional to the variance of the routing policy** $\operatorname{Var}[r(x)]$ over the support where both experts are co-activated. In fine-grained architectures, the router actively varies $r(x)$ from token to token while individual $g_j(x)$ values remain small: losing this fine-grained control causes a functional subspace collapse (up to a 100-fold compression of PCA principal component spread in late layers) and distorts the manifold topology by introducing hybrid functionality that was absent in the original model. By contrast, pruning error occurs only when $j \in T(x)$, is proportional to $g_j(x)$, and does not depend on $\operatorname{Var}[r(x)]$: on `Qwen3-Coder-480B` and `Kimi-K2`, pruning 50% of experts using the `REAP` criterion achieves virtually lossless compression ($\Delta\text{acc} \le 2\%$) on code generation and requires no re-quantization of block formats with shared scale factors (`NVFP4`, `IQ4_XS`, `IQ2_XXS`).

### 2.2. Unified Parameterization of First-Order Criteria and Multi-Dimensional MC-Suite Diagnostics

First-order pruning methods pass a calibration set $\mathcal{D}$ of $M$ tokens through the model, assign each expert $j \in \{1, \dots, N\}$ a scalar importance score $S_j$ independently of the remaining experts, and remove a fixed fraction of subnetworks with the lowest $S_j$ values. Liu et al. (preprint `arXiv:2606.15716`, October 2026) unified scattered first-order heuristics into a single parametric family governed by a frequency-averaging exponent $b \in \{0, 1\}$, a gate-weight exponent $\alpha \in \{0, 1, 2\}$, and an output-activation norm exponent $\beta \in \{0, 1, 2\}$:

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$

Here $N_j$ is the number of calibration tokens that activated expert $j$, and $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ is the Euclidean norm of its output vector. The specific choice of parameters $(b, \alpha, \beta)$ sets the trade-off between invocation frequency and the energy contribution of the subnetwork.

| Selection Criterion | Tuple $(b, \alpha, \beta)$ | Analytical Score Formula $S_j$ | Properties, Biases, and Optimal Application Domain |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | Pure activation frequency; ignores output amplitude; prunes rare domain specialists (cross-corpus overlap @50% = 0.58). |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | Total gate mass; outperforms plain frequency under global ranking, but ignores the norm of the expert's matrices. |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Total activation norm; accounts for output energy, but retains bias toward frequent calibration tokens. |
| **REAP (total / conditional)** | (0, 1, 1) or (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | Minimizes the upper bound on reconstruction error; the conditional mean ($b = 1$, Lasby et al.) reduces frequency bias against rare specialists and is highly effective on generative tasks. |
| **EASY-EP** | Token-weighted | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | Weights tokens by the similarity between input and output layer representations on domain demonstrations. |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | Mean activation norm without gate weighting; high stability under calibration dataset shifts (overlap @50% = **0.78**). |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | Mean squared activation norm; shares the top two spots with `MAN` in task-agnostic mode (+4.0 pp on average and up to +8.8 pp over baseline heuristics across 16 benchmarks). |

Experimental validation across four models (`OLMoE-1B-7B`, `DeepSeek-V2-Lite`, `ERNIE-4.5-21B-A3B`, `Qwen3-30B-A3B`) and three heterogeneous calibration datasets (`C4`, `EvolCodeAlpaca-v1`, `Tulu-3-SFT-PersonasMath`) reveals a clear metric selection principle. For **universal (task-agnostic) compression**, activation-based criteria averaged over active tokens ($b = 1$) and free of gate weights ($\alpha = 0$), namely `MAN` and `MSAN`, are preferable, since frequency $N_j$ and gate weights $g_{j,t}$ depend strongly on the calibration topic, whereas the conditional response amplitude $\|f_{j,t}\|_2$ remains stable across domains (the overlap fraction of pruned experts across different calibration corpora rises from 0.39–0.48 to 0.66 at 25% pruning and from 0.58–0.65 to 0.78 at 50% pruning). Conversely, for **targeted (task-specific) submodel extraction** for a specific domain or machine translation language pair, retaining frequency ($b = 0$) and gate ($\alpha > 0$) information purposefully removes unneeded branches. At the same time, a study on calibration sample design (`arXiv:2610.15578`) shows that for domain-general pruning, **64 examples** from a broad corpus such as `C4` are sufficient (increasing the sample size from 32 to 1024 examples has minimal effect, and English-only calibration transfers successfully to seven typologically diverse languages, including Russian, Arabic, Chinese, and French).

Extended diagnostics of the role of individual subnetworks are systematized in the `MC-Suite` package (Jaiswal et al., `arXiv:2504.05586`), which brings together 16 criteria for finding "critical experts" (*fantastic experts*, removing a single one of which causes a sharp spike in `Mixtral-8x7B` perplexity). Four weight-based criteria are data-free and analyze the cosine similarity of smoothed matrices (`EWS`), the $L_2$-norm of router columns (`RWN`), stable spectral rank (`WSR`), and expert weight norm (`EWN`); four behavioral criteria track invocation frequency (`EUF`), the pairwise expert co-activation matrix (`ECP`), vocabulary coverage $|V|$ (`EVTC`), and input token set overlap (`ETS`); four activation-based criteria measure intermediate representation similarity (`EAS`), differential entropy $\sum_j \log \sigma(A_{E_p}^j)$ (`EAE`), the count of $3\sigma$ outliers (`EAO`, flagging "super-experts" with extreme activations), and the `EAN` norm; finally, four gradient-based criteria evaluate similarity (`EGS`), entropy (`EGE`), outliers (`EGO`), and norm (`EGN`) of weight gradients. Activation- and gradient-based metrics consistently identify more compact and accurate subnetworks (delivering ≥1.27× speedup at ≤0.55× memory consumption at ≥50% sparsity), whereas in multimodal MoEs (`MAEP`, NeurIPS 2026) importance scores must be decomposed by modality, since the Spearman correlation between expert ranks on text and visual tokens is close to zero (ranging from -0.11 to 0.05).

### 2.3. Second-Generation Reconstruction, Subspace, and Cooperative Mechanisms

A common limitation of first-order metrics is that each expert is scored independently: a set of individually strong experts often turns out to be functionally redundant, whereas an expert with a moderate score may provide an orthogonal correction that the remaining surviving modules cannot reproduce. To account for collective interactions, methods based on direct layer reconstruction, geometric subspace coverage, and cooperative game theory have been developed.

The pioneering reconstruction algorithm `NAEE` (Lu et al., ACL 2024) formulated the selection of a subset $C$ of $r$ experts via direct minimization of the Frobenius norm of the layer output error $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ through exhaustive search over $\binom{n}{r}$, augmenting it with dynamic skipping of the second expert at inference when the weight ratio satisfies $w_{e_1} / w_{e_0} < \beta$ (where $\beta$ is the per-layer calibration median). On the coarse-grained `Mixtral-8x7B` when retaining r = 4 out of 8 experts, `NAEE` reduces memory consumption to 46,879 MB, outperforms 2:4 structured `Wanda` pruning (59.57 vs. 57.51 points), and accelerates inference by 1.27× (1.33× combined with dynamic skipping on `Mixtral-8x7B-Instruct`). However, in fine-grained pools (E = 60–128), exhaustive enumeration is combinatorially infeasible. This barrier is overcome by multi-layer genetic search within a window of $T$ layers (`KT-Receptive Field`), fast gradient-based optimization without budget-violation penalty coefficients `RCO` (surpassing the 5.8-hour evolutionary search of `EvoESAP` in just 10 minutes on `OLMoE-1B-7B` with a +2.7 pp gain in 300 steps), and the **continuous relaxation method `OptEP`** (Zhu, Mazumder et al., preprint `arXiv:2610.27123`, October 2026).

In `OptEP`, binary expert retention indicators $z_e \in \{0, 1\}$ ($\sum_{e \in \mathcal{E}} z_e = s$) are relaxed into differentiable continuous variables inside a smooth surrogate of the layer output with renormalization of active weights $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$, while shared experts (for example, in `GLM-4.5-Air`) are kept intact, and the token-weighted variant `OptEP (w)` upweights tokens passing through rarely activated experts. After discretizing the mask $\mathbf{z}$ to match the fixed budget $s$, a layer-by-layer stage of **reconstruction-based Expert Weight Updates (`EWU`)** is executed with the router frozen and $L_2$-regularization toward the pretrained matrices $\theta_e$:

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$

The `OptEP + EWU` combination radically raises the threshold of viable compression: `Qwen3-235B-A22B` retains **97%** of its original quality on a mathematics benchmark after removing 75% of experts, and on `Qwen3-30B-A3B` with only 32 out of 128 experts retained, accuracy on `MATH-500` reaches **90.20%** compared to **76.07%** for `REAP`, **31.73%** for `EASY-EP`, **1.40%** for frequency-based selection, and **1.33%** for `M-SMoE` merging. In cases where a supervised fine-tuning (SFT) stage is available *prior to* compression, the `LORE` framework (`arXiv:2612.15200`, December 2026) purposefully adapts the model to rely on fewer experts already during SFT, making the pruned subnetworks functionally replaceable in advance.

When the weights of surviving experts must remain strictly unchanged (for example, for byte-exact preservation of already quantized tensors), cooperative selection is built on preserving layer geometry or on game-theoretic attribution. The `PEEP` and `DCEP` methods (`arXiv:2610.41236`, October 2026) greedily minimize structural deviation from the full pool: `PEEP` maximizes the weighted projection energy $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$ of the unit orthogonal residual $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ on the Gram matrix $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$, while `DCEP` approximates expert outputs with diagonal Gaussians $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$ and selects medoids under the squared 2-Wasserstein distance metric $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$, outperforming first-order methods at 75% and 50% expert retention on `DeepSeek-V2-Lite` and `Qwen3-30B-A3B`. In a similar spirit, the D-optimal criterion `DO-ACP` (Kim et al., NeurIPS 2026 Oral) maximizes the log-determinant of an importance-weighted expert Gram matrix, offering a submodular greedy selection guarantee and preventing the selection of redundant specialists. Meanwhile, the `SHAPE` framework (`arXiv:2606.09886`, June 2026) models each activated Top-$k$ set $A_j \subset \mathcal{N}_l$ along the calibration trace as a coalition of players and estimates the Shapley vector $\phi_i^{t,l}$ by exploiting the fact that the number of actually observed coalitions satisfies $J \ll \binom{N}{k}$. After clipping noisy negative estimates $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$, `SHAPE` uses bisection to find a global quality coverage threshold $\alpha \in (0, 1]$ such that in every layer the minimal subset retains a fraction $\alpha$ of the total Shapley mass ($\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$), enabling training-free removal of up to 40% of experts with negligible loss on reasoning tasks.

### 2.4. Overdispersed Routing, Layer-Wise Budgets, and Hybrid Replacement Operators

The behavior of pruning algorithms changes qualitatively in **overdispersed models** (`gpt-oss-20B`, trained with a high load-balancing coefficient $\lambda_{\text{aux}} = 0.9$), where global token distribution entropy exceeds 82% across all layers, unlike `Mixtral-8x7B` ($\lambda_{\text{aux}} \approx 0.001$), where entropy decreases from ~80% in early layers to 64–68% as specialization grows with depth. Nafade (`MESA`, preprint `arXiv:2609.04453`, September 2026) showed that in the overdispersed regime, standard perplexity evaluation is uninformative: randomly pruning 25% of experts on `gpt-oss-20B` yields the *lowest* `WikiText-2` perplexity (40.95 — lower than the unpruned model due to distribution sharpening in the TopK-then-Softmax mechanism), yet collapses competition math accuracy on `AIME'25` from 76.67% to 33.33%. At the same time, global importance averaging over a mixed calibration set drowns out weak domain micro-signals, causing severe skews: `REAP` preserves `AIME'25` (73.33%) but loses ~18 pp on the `GPQA` science benchmark (47.72% vs. the 64.47% baseline), whereas uniform router-mass preservation `RM-Uniform` maintains `MMLU` (80.31%) but drops `AIME'25` to 46.67%. The minimax `MESA` algorithm eliminates this defect without fine-tuning by profiling routing mass per individual domain and iteratively boosting, with a decaying step size, the scores of experts belonging to the domain suffering the largest relative loss of routing mass; as a result, it outperforms `REAP` on 7 out of 11 benchmarks and raises the `GSM8K` score to **92.87%** (+4.01 pp above the unpruned model).

A substantial accuracy reserve comes from abandoning uniform removal of the same number of experts in every layer in favor of **adaptive layer-wise budgets** (`DiEP`, `C-Prune`, `SPARE`, `NeuronMoE`, `DPMA`). The `SPARE` method (`arXiv:2610.29662`, October 2026) measures the token-averaged entropy of a layer's active Top-$K$ distribution $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$ and the perturbation-attenuation factor across subsequent blocks $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$ (where $c_k$ is the average cosine similarity between the input and output of layer $k$, $\beta = 0.6$): high-entropy layers distribute weight evenly across active experts and tolerate subnetwork removal more easily than low-entropy layers with sharp specialization. Assigning per-layer pruning quotas proportional to $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ via bisection at 50% pruning raises the average accuracy across 8 tasks on `Qwen3-30B-A3B` from 57.2% to **63.8%** (+6.6 pp), and on `DeepSeek-R1` raises the average math, code, and science score from 80.1 to **82.8** against a baseline of 83.4. In the task of multilingual expansion, `NeuronMoE` (Li and Yanaka, EACL 2026) estimates the number of language-specific neurons with average activation precision $AP(n, l) > 0.5$ and reveals a U-shaped distribution across depth (342 unique neurons at input layer $L_0$, 111–238 at output layers $L_{21}\text{–}L_{27}$, and only 7 neurons each at middle layers $L_7$ and $L_{10}$), enabling a **41.7–50.0%** reduction in allocated experts on `Llama-3.2-3B` and `Qwen-1.5-1.8B` with only a 0.1–0.4% discrepancy on `MMLU` (and a moderate 2.0–2.5% drop on `ARC-Challenge` due to compression of the middle layers).

In late 2026, pruning, merging, and replacement of removed routing slots were unified into joint optimization formulations and serving formats (in October 2026, the `vLLM` compression toolkit added a built-in checkpoint schema for REAP pruning and replacement "novice experts"). The `PRIME` framework (`arXiv:2610.13982`) reduces role assignment for all experts in a layer to a global integer linear programming (ILP) problem $\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$ subject to assignment completeness constraints $\sum_{j=1}^N x_{ij} + y_i = 1$, centroid validity $x_{ij} \le z_j \le 1 - y_j$, $x_{jj} = z_j$, and budget $\sum_{j=1}^N z_j = K$, simultaneously keeping high-frequency experts as centroids, merging functionally close neighbors, and pruning isolated outliers. The differentiable method `DPMA` (`arXiv:2611.27759`) trains presence coefficients $\rho_i \in [0, 1]$, gate absorption coefficients $\alpha_e \in [0, 1]$, and parameter merging coefficients $\beta_e \in \mathbb{R}$ on 32 `C4` examples, replacing a pair of surviving and pruned experts with the contribution $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ under a global cross-layer budget and achieving 51.5% MCQA accuracy at 75% compression of `Qwen3-30B-A3B`, compared to 44.8% for the best baseline.

When analyzing operators for replacing a pruned slot (`arXiv:2610.41366` and `ConMoE` `arXiv:2605.29350`), it was established that substituting a constant mean vector $g_i \mu_i$ (`MoNE`) preserves 92–97% of MCQA accuracy at 25% pruning, but collapses code generation (`HumanEval`/`MBPP`) to 0–17%. Adding a closed-form low-rank linear response `Tilted Novice` (`Tilt`: $g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$, requiring at rank r = 32 only 1.24–1.82% of the compressed model's parameters) to the constant yields +3.45 pp over the constant baseline on `OLMoE` and +1.37 pp on `Moonlight` at 50% pruning, whereas reassigning the pruned expert's slot to the closest surviving prototype under weighted squared error in `ConMoE` ($\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$ with an agreement check across two calibration folds) while keeping the router unchanged improves `Frequency` pools by +4.73 pp and `REAP` pools by +1.75 pp. Under extreme 75% expert removal from 2- and 4-bit reasoning models (`Ornith-1.5-122B`, `Qwen3.8-Flash-Next` with 512 → 128 experts, `Laguna-S-2.1`, preprint `arXiv:2611.20419`), a specific pathology of **verbatim reasoning-chain looping** was uncovered (44 loops out of 120 tasks on `LiveCodeBench` under a 16,000-token limit vs. 0 for the unpruned 2-bit model); layer-wise fitting of a rank-8 adapter to the surviving experts combined with restoring just 2 experts per layer and a restart policy upon repetition detection increases the number of solved tasks on `Qwen3.8-Flash-Next` from 63/130 to **109/130** (+35.4 pp, $p < 0.001$). Finally, when the entire pool remains in memory and the goal is inference speedup, an audit of dynamic truncation of the number of active experts across 9 fine-grained families (`arXiv:2609.25809`) shows that uniformly reducing $K$ by roughly one-third (`FIXED-K`, e.g., 8 → 6 on `Qwen3-30B-A3B` or 10 → 7 on `Qwen3-Next-80B`) retains an average of **98.8%** of baseline quality while accelerating decoding by **1.2–1.7×**, whereas token-adaptive rules (`DYNROUTE`, `BAN`, `DIEP`) provide a noticeable gain (+2.26...+2.98 pp) only under aggressive reductions of the active budget (8 → 3 or 6 → 2).
## Chapter 3. Expert Transfer into Homogeneous and Heterogeneous Architectures

### 3.1. Homogeneous Transplantation and Assembly of Modular MoEs (Dense/MoE → MoE)

Expert module transfer is divided into three architectural regimes depending on hidden-layer dimension matching, weight provenance, and target topology: homogeneous assembly of multiple specialized donors into a single MoE backbone, conversion of a sparse model into a dense transformer equivalent in active width, and heterogeneous cross-architectural transport between models of differing width, depth, and nonlinearity.

When hidden dimensions ($d_A = d_B$) and layer topology match, four verified homogeneous transfer mechanisms are used. Training-free `FrankenMoE` assembly in the `MergeKit` toolkit (`mergekit-moe`, Goddard et al., Arcee AI, 2025) extracts FFN matrices from multiple domain-specialized dense models of the same architecture (for example, the medical `BioMistral-7B`, code, and chat variants of `Mistral-7B`), places them into parallel expert slots, and borrows the self-attention, normalization, and token embedding layers from a single base donor model (`base_model`). Thanks to lazy out-of-core tensor loading (*out-of-core execution*), this assembly scales to 70B+ models on a CPU with 64 GB RAM without a GPU; however, it outperforms the original constituent models only when three conditions are met: the experts must meaningfully diverge in specialization (combining models fine-tuned on overlapping data merely inflates memory multiplicatively), the input traffic must be mixed, and the heuristic router must be sufficiently accurate.

When donors are obtained by independent fine-tuning from a shared base checkpoint $\theta_0$ on different corpora, higher representation alignment is provided by the **Branch-Train-MiX (`BTX`)** paradigm, generalized with routing at the level of individual inner projections (`gate_proj`, `up_proj`, `down_proj`) in the open-source framework `MixtureKit` (MBZUAI, ACL 2026). In classical `BTX`, the FFN blocks of the replicas form the pool of experts, while non-expert layers (attention and embeddings) are combined via simple arithmetic averaging, which causes destructive parameter interference. Replacing simple averaging of the non-expert backbone with conflict-resolution algorithms `TIES-Merging` (zeroing out small-magnitude components of the task vector $\tau_i = \theta_i - \theta_0$, selecting the dominant sign, and disjointly averaging aligned values) or `DARE` (randomly dropping a fraction of parameters with rescaling $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$) improves the average accuracy of the assembled MoE model over `BTX` by **6.94%** (`TIES`) and **9.72%** (`DARE`), while simultaneously increasing the fraction of math tokens (`GSM8K`, `MATH`) routed by the router to the dedicated math expert.

If donor models have diverged into distant optimization basins and any merging of their attention layers destroys coherence, the **Branch-Train-Stitch (`BTS`)** scheme from `MixtureKit` is used: the base hub and all expert models remain completely frozen, and lightweight trainable stitching modules (`StitchLayers`) are inserted at a specified layer interval (`stitch_freq`), where the flow from experts into the hub is weighted by a Softmax gate conditioned on the hub state, and the reverse flow from the hub back to the experts is modulated by a sigmoid gate. To increase the number of experts inside an already trained MoE model during continued pretraining (CPT), the `Expert Upcycling` operator (`arXiv:2604.19835`) uses gradient utility estimates $g_e = \nabla_{w_e}\mathcal{L}$ to non-uniformly clone the most significant experts: when expanding a model from 7B to 13B parameters, this saves ~32% GPU-hours relative to fixed-size training (and ~67% relative to training from scratch), closing the quality gap more than three times faster compared to uniform duplication. When transplanting a new expert requires strictly zero perturbation of model outputs at the moment of insertion (for example, in continual learning or grafting a reactive action expert `LIFT`), the `Gate-FP` function-preservation theorem (`arXiv:2607.14571`) initializes the new expert slot with a zero gate coefficient (`expert-gate = 0`), ensuring $\Delta A \approx 0$ at the expansion step (+0.20 PPL on scaling MoE 706M → 2.5B). For transferring external conditional memory tables `Engram` across different models (`arXiv:2608.17050`), the frozen hash table is transferred without overwriting, while on the recipient side a four-branch reader (R = 4) with a shared value projection is trained in layers 2 and 10, achieving a score of 38.8 across 5 QA tasks.

### 3.2. Bidirectional MoE ↔ Dense Conversion: Dense Subnetwork Extraction and Sparse Upcycling

On target platforms where dynamic routing and sparse memory gathers reduce hardware utilization, there is strong demand for transferring knowledge from an MoE teacher into a standard **dense transformer (MoE-to-Dense)** with an FFN width equal to the MoE active width per token $d_{\text{dense}} = k \cdot d_{\text{expert}}$. An end-to-end study by Kim et al. (NeurIPS 2026 Oral, `arXiv:2605.28207`, 350 configurations across `Qwen3-30B-A3B`, `DeepSeek-V2-Lite`, and `GPT-OSS-20B`) established the optimal five-step protocol for this conversion:

- **Importance and diversity scoring**: all $E$ experts in each layer are scored using the `DO-ACP` criterion (the choice of selection metric is the dominant factor and produces a **5.7 percentage-point** spread in average accuracy on `Qwen3-30B-A3B`, whereas the grouping method changes the result by only ~1 percentage point).
- **Pure selection without merging ($K = k$)**: across all three architectures, directly selecting exactly $k$ experts while completely discarding the remaining $E - k$ subnetworks outperforms cluster-based weight averaging (`MC-SMoE`, `HC-SMoE`), yielding **43.41%** average accuracy on `Qwen3-30B-A3B` prior to distillation versus **36.31%** for `MC-SMoE` metrics and **37.52%** for `HC-SMoE`.
- **Block matrix concatenation**: the weights of the selected $k$ experts are concatenated along the intermediate axis into a standard dense SwiGLU block of width $d_{\text{dense}}$ (6144 = 3.0d for `Qwen3-30B-A3B`, 11520 = 4.0d for `GPT-OSS-20B`, 8448 ≈ 4.1d for `DeepSeek-V2-Lite`):
   
$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$- **Output projection scaling**: the matrices $W_{\text{down}}^{(e_j)}$ are multiplied by coefficients $\gamma_j$ (either uniform or proportional to the average gate scale in the teacher) to preserve output activation amplitude.
- **Direct KL distillation**: fine-tuning the resulting dense student (~3B parameters) from the MoE teacher on a budget of ~4B tokens outperforms structural dense pruning `Dense-to-Dense` (`Minitron`, `Qwen3-32B → 3.4B`) by **+6.3 percentage points** in average accuracy while achieving a **1.6x** training-time speedup, and yields gains of +13.3 percentage points (`Qwen3`), +12.1 percentage points (`DeepSeek-V2-Lite`), and +3.7 percentage points (`GPT-OSS-20B`) over training the student from random initialization. When it is necessary to extract a shared dense core inside the MoE model itself without abandoning routing, the `$D^2$-MoE` method (`arXiv:2502.17298`) forms a shared base $W_{\text{base}}$ via Fisher-matrix-weighted merging with semi-dynamic structural pruning, and compresses individual expert residuals $\Delta W_i = W_i - W_{\text{base}}$ using truncated SVD adjusted for input activation statistics, achieving up to 80% compression of `Mixtral-8x7B` (9.33B parameters, 17.3 GB VRAM, 313.29 tokens/s), while `Twin-Merging` compresses exclusive task deltas via SVD decomposition down to rank r = 1.
   
The inverse transformation—**sparse upcycling (Dense → MoE)**—initializes an MoE from a trained dense checkpoint by replicating a subset (typically half, preferably late or alternating) of the FFN layers into $E$ copies while transferring attention layers, normalization layers, and optimizer states (which consistently accelerates convergence in vision models). On `T5-Base` and `T5-Large`, upcycling with 32 experts and a capacity factor C = 2 yields +1.5...+2.0 points on `SuperGLUE` using 46–55% of the original pretraining budget, whereas training an MoE from scratch requires ≥120% of the budget to match quality. When converting a dense model into a *fine-grained* MoE (`NVIDIA`, `arXiv:2410.07524`), where $d_{\text{expert}} < d_{\text{ff,dense}}$, the dense FFN is sliced along the intermediate axis into $G$ shards, each shard is replicated $E$ times, and the router is initialized via **virtual groups (`Virtual Group Initialization`)**, guaranteeing that exactly one copy of each shard falls into Top-$K$ at the first step. To accelerate clone specialization, methods proposed in 2025–2026 include initializing the router with contextual representations (`TRSU`/`CRSU` on `Llama-2-7B`, COLING 2025, yielding +2.1 percentage points over baseline upcycling), pre-optimizing routing vectors on 1% of data from intermediate checkpoints (`UpIT`), extracting internal experts from GLU activation patterns without training (`ExpertWeaver`), and stateful scaling up to 120B parameters and 460 experts (`Drop-Upcycling + TQP`, `arXiv:2606.07404`), where base experts are quantized with the `TurboQuant` algorithm and optimizer states are stored only for 2.26B parameters of low-rank adapters, reducing expert-pathway optimizer memory by 45x.

### 3.3. Heterogeneous Cross-Architectural Transfer Under Dimension Mismatch

When donor model $A$ and recipient model $B$ belong to different architectural families and differ in layer width ($d_{\text{in},A} \neq d_{\text{in},B}$, $d_{\text{out},A} \neq d_{\text{out},B}$) or depth ($L_A \neq L_B$), direct copying, zero-padding, or naive transfer via pseudoinverse Gram matrices of activations $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ lead to numerical instability and norm explosion due to ill-conditioned hidden-state covariances.

A rigorous geometric solution to the problem of transferring an expert increment $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ is provided by the **orthogonal Procrustes transport method `THESEUS`** (Rinaldi et al., preprint `arXiv:2602.12952v3`, July 2026). Over $M$ shared calibration tokens (when sequence lengths differ, $L_A \neq L_B$, bilinear interpolation is applied along the length axis), input and output activation matrices $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$, $H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$, and $H_{\text{out},A}, H_{\text{out},B}$ are collected. Aligning maps $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ and $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ are found from the Procrustes problem $\min_{T} \|H_A T - H_B\|_F^2$ under a semi-orthogonality constraint via thin singular value decomposition (SVD) of the cross-covariance matrices:

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$Equating the bilinear forms of the functional activation shift $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$ upon substituting $H_B \approx H_A T$ leads to zeroing out the residual operator $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$, from which follows the closed-form transport rule into the parameter space of model $B$ of dimension $d_{\text{out},B} \times d_{\text{in},B}$:

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$Under the equivalent definition of transposed projectors $\widetilde{T} = T^\top = V U^\top$ (from the cross-covariance $H_B^\top H_A$), the formula takes the form $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$. When transferring from a narrow model to a wide model ($d_A \le d_B$), the matrices $T_{\text{in}}$ and $T_{\text{out}}$ have orthonormal rows ($T T^\top = I_{d_A}$), whereby the Frobenius norm of the update is preserved exactly ($\|\tau_B\|_F = \|\tau_A\|_F$), whereas when transferring from a wide model to a narrow model ($d_A > d_B$, $T^\top T = I_{d_B}$), the update is contractively projected onto the shared subspace ($\|\tau_B\|_F \le \|\tau_A\|_F$) without risk of gradient or norm explosion (verified on transfers `ViT-B/16 → ViT-B/16+`, `ViT-B/16 → ViT-L/14` with layer matching, and `T5-3B → T5-Large`).

Since linear cross-covariance fails to capture nonlinear dependencies between neurons of heterogeneous families, the **`BDC-Merge`** method (2026) constructs centered Euclidean distance matrices $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$ over calibration activations and estimates Brownian distance correlation $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$ simultaneously at the level of individual channels ($Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$) and at the level of entire layers ($P[\ell, m]$). This enables training-free merging of models with different layer counts and widths via the formula $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$. In parallel, the **`Transport and Merge`** method (Cui et al., `arXiv:2602.05495`, February 2026) computes cross-layer and cross-neuron correspondences via optimal transport over activations with optional fine-tuning of base weights while keeping transferred residuals frozen. In industrial recommender architectures with large embedding tables, the `CrossAdapt` framework (`arXiv:2602.01775`) combines orthogonal projection under dimension expansion ($d_S > d_T$) with two-phase training (first freezing transferred embeddings to stabilize interaction networks, followed by asymmetric online co-distillation), while within a single model `HyperMoE` (`arXiv:2402.12656`) transfers knowledge from unactivated experts through a shared hypernetwork $h_\phi(z)$ that generates a compact bottleneck adapter ($b \ll d$) for a conditional expert.

For direct cross-architectural intervention into hidden states at inference time (a study across a matrix of 5 teachers—`Llama-3-70B`, `Llama-3-8B`, `Mistral-7B`, `Gemma-2-9B`, `Granite-8B-Code`—and 4 students—`Llama-3.2-1B`, `Qwen2.5-1.5B`, `Gemma-2-2B`, `Phi-3-Mini`, EMNLP 2026), an affine ridge projection $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$ ($\lambda = 0.1$) is applied over $L_2$-normalized activations with student residual-stream norm restoration $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$, correcting from 14.0% to 50.0% of errors on `TruthfulQA` ($R^2 \approx 0.50$) and from 8.5% to 43.3% on `GSM8K` ($R^2 \approx 0.40$). Control ablations in that work revealed three rigid geometric properties of latent spaces: replacing $L_2$ regularization with sparse $L_1$-Lasso collapses $R^2$ to 0.014 (features are distributed across the entire vector), pure Procrustes rotation without scaling and bias vector $b$ on raw activations yields negative $R^2$ (-0.557 and -1.290), and transferring a projection matrix between the verbal and mathematical domains fails completely (mean $R^2 = -3.83$ and $-1.73$), indicating mutual orthogonality of domain subspaces.

### 3.4. Activation Function Alignment and Audit of Conditional Parameter Portability

When transferring an expert between models with different nonlinearities—for example, between a classical two-matrix block $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ and a modern three-matrix gated SwiGLU block $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$—a structural mismatch of bilinear branching arises. As explicitly noted in a survey analysis of architectural transformations (`arXiv:2608.30505`), a general training-free reduction of a three-matrix bilinear SwiGLU to a two-matrix ungated FFN without rank loss remains an open research problem. At the same time, for a pair of ungated `GELU ↔ SiLU` blocks (or when initializing the gate branch), an exact algebraic relation via the sigmoid approximation `QuickGELU` ($\operatorname{GELU}(z) \approx z \sigma(1.702 z)$) is applicable: since $\operatorname{SiLU}(u) = u \sigma(u)$, the identity $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ holds at $\kappa = 1.702$ (numerical minimization of mean squared error under standard Gaussian input $\mathcal{N}(0, 1)$ gives an optimum of $\kappa^* \approx 1.7123$ with RMSE around 0.0069), allowing weights to be rescaled via $W'_1 = \kappa W_1$, $W'_2 = \frac{1}{\kappa} W_2$. Conversely, when converting smooth `SiLU`/`GELU` activations into piecewise-linear `ReLU` or `Squared ReLU` for hardware zero-column skipping (`ReluLLaMA`, `ProSparse`), direct function substitution requires continued pretraining on hundreds of billions of tokens; therefore, in post-training transfer, statistical activation-mode centering `SCAP` (achieving 48.5% FFN sparsity on `Mistral-7B` at an accuracy deviation of -1.5% without training), two-stage quantized proxy channel selection `Prox` (`arXiv:2607.27591`), or wrapping heterogeneous experts in low-rank projection adapters (`HMMoE`, `CoMoL`) is preferred. Within MoE layers themselves, adaptive modulation of gate steepness by router confidence ($\kappa\text{-SwiGLU}$, `arXiv:2606.00761`) further improves pretraining quality by +0.6...+1.0 points.

A critical boundary on the applicability of all heterogeneous transfer methods was delineated by an information-theoretic audit of **Carrier-Conditional Parameter Portability (`Carrier-Conditional Portability`)**, conducted by Niu et al. (`arXiv:2612.06865`, December 2026) across six transfer routes with available information partitioned into levels `P0` (static donor parameters only), `P1` (+ paired activations), `P2` (+ teacher behavior), and `P3` (+ target examples). The authors showed that a positive full-pipeline gain ($\Delta_{\text{route}}^r > 0$) by itself does not confirm knowledge transfer from the donor's parameters ($\Delta_{\text{src}}^r > 0$): in an audit of four `Qwen → Llama` tasks (`HeteroFusion`), the full route improved over the baseline by **+12.86 macro-F1**, yet swapping the matched donor for a valid adapter of the same family and rank trained on a *different task* yielded a difference of only **+0.19 macro-F1** (95% CI from -1.67 to +2.05), and in static `P0` transfer (`TransFusion` on 1873 leakage-cleaned `DTD` images), the difference between the matched `DTD` donor and the mismatched `EuroSAT` donor was **-0.05%** (95% CI from -0.96 to +0.85). Statistically significant dependence on the true source arises only in the presence of paired activations (`P1`) or teacher outputs (`P2`); moreover, if only $m$ out of $n$ calibration example pairs are truly paired, the centering operation attenuates the expected cross-covariance by a factor of $\alpha = \frac{m - 1}{n - 1}$ (rather than $m/n$), enabling recovery of leading subspaces only when the attenuated singular gap exceeds the estimation error. Consequently, a mandatory validation standard for any cross-architectural expert transfer is a control test with a *matched wrong-task donor swap* while holding the route fixed.
## Chapter 4. Synchronization of Expert Weights and Activation Frequencies

### 4.1. Permutation Symmetries of SwiGLU, Sinkhorn Optimal Transport, and Parameter Conflict Suppression

When merging experts within an MoE layer or integrating a transferred expert with a resident module, direct linear averaging of matrices $\bar{\theta} = \sum_i \omega_i \theta_i$ encounters an energy barrier in the loss landscape caused by the **permutation symmetry of intermediate neurons**: permuting hidden channels of dimension $d_{\text{ff}}$ yields a functionally identical network at a different point in weight space. To monitor representation convergence or collapse across experts during training and compression, centered kernel alignment (`Centered Kernel Alignment`, `CKA`) is used: $\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$ with the centering matrix $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ (in `SimSMoE`, minimizing CKA similarity between experts with a projection head of dimension $\sim N$ prevents representation collapse during training).

In a three-matrix SwiGLU expert, the elementwise multiplication $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ imposes a strict structural constraint on the symmetry group: transformation by a permutation matrix $P \in \Pi_{d_{\text{ff}}}$ ($P^\top P = P P^\top = I_{d_{\text{ff}}}$) leaves the expert's output unchanged for all $x \in \mathbb{R}^d$ if and only if the rows of $W_{\text{gate}}$ and $W_{\text{up}}$ are permuted by **the exact same matrix $P$**, and the columns of $W_{\text{down}}$ by the transposed matrix $P^\top$:

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$

Synchronizing the neurons of expert $B$ relative to the dominant centroid $A$ (the `Git Re-Basin` mechanism, adapted for MoE in `MC-SMoE`, `HC-SMoE`, and extended in `REAM`, preprint `arXiv:2604.04356`) reduces to a linear assignment problem (LAP) that maximizes the trace of the sum of weight and activation inner products via the Hungarian algorithm:

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$

In the `REAM` algorithm, expert grouping prior to alignment relies on the sum of router logit profile similarity and weighted expert output similarity $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$, while combining the activation ($C_{\text{act}}$) and weight ($C_{\text{weight}}$) cost matrices when searching for a permutation regularizes the matching of rarely activated channels. When the one-to-one correspondence between channels is broken by feature drift, the hard permutation is relaxed into a soft **Sinkhorn–Knopp optimal transport** plan (`Sinkhorn Re-Basin`, `OTFusion`, `Transformer Fusion with OT`): iterative row and column normalization of the Gibbs kernel $\exp(-C / \lambda_{\text{sinkhorn}})$ constructs a doubly stochastic transport map $T$ that converges to an exact permutation as $\lambda_{\text{sinkhorn}} \to 0$. When merging full transformer blocks, transport maps are reconciled across residual connections via the linear combination $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$, where the branch weights $\gamma_i^{(l)}$ are estimated from the $L_1$-norms of the anchor model's activations.

Even after permutation alignment, direct weight averaging suffers from conflicts between oppositely directed parameters, to eliminate which four specialized methods were developed in 2025–2026. First, the `PuzzleMoE` algorithm (`arXiv:2511.04805`) models expert weights as centered Gaussian distributions $w_i \sim \mathcal{N}(0, \sigma_i^2)$ (where the probability of relative proximity of a pair of elements is analytically expressed as $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$) and constructs an elementwise merging mask based on sign/magnitude proximity and activation importance: at 50% sparsity, this maintains `Mixtral-8x7B` average accuracy at **72.6%** versus **63.8%** for `HC-SMoE`, and on `DeepSeek-MoE-16B` preserves `WikiText` perplexity at **6.88** versus **89.94** for `HC-SMoE` and **13.71** for subspace merging `Sub-MoE`. Second, curvature-aware merging `CAMEx` (`arXiv:2502.18821`) and the Nash bargaining solution method `NAMEx` (ICLR 2026) align expert updates with natural gradient geometry and resolve domain conflicts as a cooperative bargaining game with complex cross-layer momentum. Third, during training, an exponential moving average `EMA` applied exclusively to the currently active Top-$k$ experts (`PPEM`/`KDEM`, NeurIPS 2025) brings co-operating subnetworks closer together in parameter space beforehand without losing the diversity of the overall pool. Fourth, **sequential layer-by-layer merging (`Sequential Merging` in `REAM`)** recomputes the model's forward-pass activations after compressing each successive layer $\ell$, eliminating the effect of stale statistics for layer $\ell + 1$: disabling this recomputation on `Qwen3-Coder-Next` immediately drops the average generative score from 72.9 to 69.0 (-3.9 pp).

### 4.2. Synchronization of Activation Frequencies and the Trained Scale Rule

Weight matrix alignment must be complemented by synchronizing **activation frequencies and gate amplitude scale**, the violation of which leads to degradation even in flawlessly aligned subnetworks. In parametric merging of a cluster $G_j$, expert weights are aggregated proportionally to their empirical activation frequencies $f_i$ on a calibration set ($\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$ in `M-SMoE` and `PRIME`) or exponential similarity to the centroid (`C-Prune`). In the integer optimization of `PRIME`, weighting the distance matrix by frequencies $f_i$ acts as a structural stabilizer: high-frequency experts incur a high displacement penalty and are automatically assigned as anchor centroids, whereas replacing $f_i$ with unit weights when compressing to K = 96 drops MCQA accuracy from 70.46% to 66.77% and code generation from 82.49% to 79.98%.

The central mechanism for synchronizing amplitudes between the expert branch and the residual connection $o = h + \sum_{i \in S} g_i y_i$ is the **Trained Scale Rule**, independently established in two November 2026 papers (`arXiv:2611.05804` and `arXiv:2610.41366`). The optimal gate scale of surviving experts $j \in S$ after removing the subset $D_{\text{off}}$ must exactly match the normalization rule used during model pretraining. In *unnormalized* models (`OLMoE`, `DeepSeek-V2-Lite`), trained with raw probabilities $g_i = p_i$ and branch sum $m_T = \sum_{i \in T} p_i < 1$, it is necessary to preserve the unnormalized `Keep` scale ($g_j^{\text{keep}} = p_j$): attempting to renormalize the weights of surviving experts to unity (`Renorm`, $g_j \leftarrow \frac{g_j}{m_T - m_D}$ or $\frac{p_j}{1 - P_{\text{pruned}}}$) multiplies the expert branch by an artificial amplification factor $A_\gamma > 1$, disrupting the balance with the vector $h$. On `DeepSeek-V2-Lite` at 50% deactivation, preserving the scale (freezing $\beta$) yields a perplexity of **17.21**, whereas renormalization ($\gamma$) causes perplexity to explode to **258,621.64**; under rerouting, `Keep` outperforms `Renorm` by **+4.67 pp** at 50% and by **+8.47 pp** at 75% pruning (and on `OLMoE`, when narrowing the active width from the trained k = 8 to k = 2, preserving the training rule yields PPL 55.66 and MMLU 36.3% versus PPL **105,420** and MMLU 25.7% with renormalization). Mirroring this, in *normalized* models (`Qwen3`, `Granite`, sigmoid `Moonlight` with $c = 2.446$), trained with a fixed sum of active-set weights, failing to renormalize over the new surviving set $S$ ($g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$) artificially weakens the FFN branch and reduces accuracy by 1.60–2.08 pp. Furthermore, when dynamically reducing the number of computed FFNs from the trained $k$ to $k_1 < k$ in normalized fine-grained models (`arXiv:2609.04575`), the exact trained scale is preserved by dividing the probabilities of the $k_1$ computed experts by the sum of the top-$k_2$ ($k_2 = k$) router probabilities, which are available without executing the discarded FFNs.

Two additional frequency synchronization loops operate in width-heterogeneous and device-distributed systems. In the heterogeneous architecture `HMoE` (`arXiv:2408.10681`), where experts within the same layer have different hidden dimensions $h_{\text{ffn},i}$, standard load-balancing loss does not prevent frequencies from shifting toward larger experts that possess greater capacity. Adding a parameter size penalty (`Parameter Penalty Loss`), which weights an expert's activation frequency by its average dimension $M_i$, synchronizes invocation frequency with computational cost: small experts (width 2304) begin serving high-frequency function words, medium ones (3328–3840) serve domain vocabulary, and large ones (5376) serve complex morphemes and hard tasks (increasing the share of active parameters from 20.23% on `ARC-Easy` to 21.09% on `ARC-Challenge`). At the system level of memory-constrained inference, `MatMoE` (`arXiv:2611.01704`), `Fate` (`arXiv:2502.12224`), and `MoE-SpAc` (`arXiv:2603.09983`) account for the temporal non-stationarity of expert frequencies: nested quantization bit-width switching in `MatMoE` yields +4.0...18.3% accuracy over static offline bit-width allocation, cross-layer prefetching in `Fate` predicts the required experts with 97.15% accuracy (cache hit rate 99.08%, speedup up to 4.1×), the speculative frequency-shift detector $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ in `MoE-SpAc` accelerates inference by an average of 4.04 times, and in "one expert per device" wireless distributed inference (`AirMoE`, `arXiv:2608.22932`), offline synchronization of layer-wise expert output means and variances ($\mathbb{E}[s_m] = 0$, unit variance) enables expert signals to be summed directly over the air under `timing advance` symbol synchronization.
## Chapter 5. Router Tuning, Surgery, and Calibration

### 5.1. Training-Free Semantic Initialization and Algebraic Router Surgery

When assembling a new MoE model from dense checkpoints or modifying the composition of experts, configuring the router matrix $W_r \in \mathbb{R}^{N \times d}$ determines whether tokens are routed to the corresponding specialized subnetworks. According to the `MergeKit` documentation and an analysis of the `mergekit/moe/router.py` (`get_gate_params`) implementation, three gate initialization modes are used in training-free `FrankenMoE` assembly:

- **Layerwise semantic initialization from hidden states (`gate_mode: "hidden"`, default mode)**: demonstration positive (`positive_prompts`) and optional negative (`negative_prompts`) prompts for each expert prefixed with `bos_token` are passed through the base model (with `--load-in-8bit` and `--load-in-4bit` flags supported); layerwise representations are extracted from `output.hidden_states[:-1]` and averaged over the sequence length (`hidden_avg`). To sharpen selectivity, the negative prompt vector is subtracted layerwise from the positive prompt vector, after which the centroid is $L_2$-normalized: $w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$, and the `warn_degenerate_gates` procedure checks the condition number of each layer's matrix via `torch.linalg.cond`, issuing a routing degeneracy warning if the value exceeds **5**.
- **Embedding initialization (`gate_mode: "cheap_embed"`)**: averages and $L_2$-normalizes vectors from the input token embedding layer only, replicating an identical router matrix across all transformer layers; requires no model forward pass or GPU, but underperforms `"hidden"` due to representation basis rotation with depth.
- **Stochastic initialization (`gate_mode: "random"`)**: fills $W_r$ with Gaussian noise `torch.randn` (or uniformly on $[-\sqrt{1/d}, +\sqrt{1/d}]$) for subsequent gradient-based training during sparse upcycling.

In **trained router surgery** after compressing the pool from $N$ to $K$ experts, operations on the rows of $W_r$ differ between pruning and merging. Under pure pruning, the rows of removed experts $i \in P$ are sliced out of $W_r$ (while respecting the scale rule described in Section 4.2). However, when merging clusters $G_1, \dots, G_K$, the probability mass of a merged expert $j$ must equal the sum of the probabilities of all experts merged into it, $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$, which in logit space corresponds to the nonlinear function $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$ and cannot be reproduced by simple averaging of router rows. In the `PRIME` algorithm, the compressed linear router matrix $W'_r \in \mathbb{R}^{K \times d}$ is reconstructed offline in closed form via ridge regression over calibration hidden states $H \in \mathbb{R}^{T \times d}$ and target group logits $\tilde{Z} \in \mathbb{R}^{T \times K}$ without backpropagation, preserving the standard format of router matrices in Hugging Face checkpoints:

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$

A similar nonlinearity issue arises when merging multiple fine-tuned MoE models (`Weight Averaging`, `TIES`, `DARE`, `WUDI`, `Fisher`, `RegMean`), where linear interpolation of router matrices $W_1, \dots, W_D$ destroys expert selection logic (*routing breakdown*). The **Hessian router calibration (`HARC`, preprint `arXiv:2606.03391`)** method minimizes the sum of expected KL divergences $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$, approximating it via a second-order Taylor quadratic form with the empirical Fisher information matrix $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ and diagonal rank-deficiency regularization $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$. Using the Kronecker product identity $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$, `HARC` solves the linear system $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$ via the conjugate gradient (CG) method without materializing a matrix of size $Kd \times Kd$, reducing memory complexity from $\mathcal{O}(K^2 d^2)$ to linear $\mathcal{O}(Kd)$ and consistently improving the accuracy of all six merging methods on math and coding `OLMoE` models.

### 5.2. Auxiliary-Loss-Free Dynamic Balancing: PID Controllers, Micro-Biases, and RL Trajectories

During pre-training, upcycling, and fine-tuning of MoE architectures, the classic auxiliary load-balancing loss $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$ (supplemented by the logit-magnitude stabilizer `router z-loss` with weight $3.5 \times 10^{-6}$) creates an irreducible gradient conflict with the primary language modeling objective. The **auxiliary-loss-free load balancing (`Auxiliary-Loss-Free Load Balancing`, ALF-LB)** strategy, introduced by Wang et al. (`arXiv:2408.15664`) and now standard in `DeepSeek-V3/V4`, `GLM-5`, `MiniMax-M2`, `Kimi K`, `Ling`, and `Trinity`, moves frequency control out of the gradient graph into a non-trainable buffer bias vector `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$, added to the affinity scores only inside the $\operatorname{TopK}(s_i + b_i)$ operator.

From a control theory perspective, the baseline sign rule of `DeepSeek-V3` ($\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$, $\eta = 0.001$, where the normalized load error is $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$) acts as a pure integral controller with a fixed step size: it does not distinguish error magnitude, reacts slowly to initial spikes, and is prone to overshoot near equilibrium. On an 18.9B-parameter model with 768 experts (120B tokens) at Top-3 out of 768 sparsity, the peak overload `MaxVio` of the sign-based method reaches **211.19** (115.82 at Top-5, and 69.07 at Top-10). The unified PID approach **`ID Balancing`** (`arXiv:2609.39137`, October 2026) replaces the sign step with an amplitude-proportional integral term $K_i e_i^{(t)}$ and adds a gated degradation derivative term $K_d g_i^{(t)} \Delta e_i^{(t)}$ (activated only when imbalance grows, $e_i^{(t-1)} \Delta e_i^{(t)} > 0$) while zero-centering the mean bias:

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$

`ID Balancing` reduces peak `MaxVio` at Top-3/768 by more than 13×—from 211.19 down to **15.33** (and half that of the quantile controller at 31.11)—and when scaling the model from 18.9B to **69.9B** parameters keeps `MaxVio` virtually flat (**8.36 → 7.79** versus a jump to 75.04 in baseline schemes). In 120B-scale pre-training (460 experts, `arXiv:2606.07404`), stability is further improved by a three-zone controller with quadratic gain outside the target load band (`MOE_EXPERT_CAP_HI` = 0.003–0.005) and a router learning rate slowed down by 10–100× relative to the experts (`0.01` in pre-training and `0.1` in SFT).

The second dynamic issue of ALF-LB is localized in **shallow transformer layers** (`Findings of EMNLP 2026`): due to the high homogeneity of input representations, the margins between router logits in early layers are narrow, so applying a bias $b^t$ computed from the previous step's statistics $t - 1$ to already updated weights $W_t$ introduces lag and causes nearly **60% routing divergence** relative to the lookahead bias $b^{t+1}$. The dual-bias algorithm **`DLB` (Dual-Bias Load Balancing)** decomposes the effective bias into $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$, updating the global bias $b_g^t$ once per gradient step and the micro-residual $\Delta b_m^t$ online after each micro-batch $m$ under fixed weights $W_t$ without extra model forward passes. During post-training stages of a pretrained model, specialized routing stabilizers are applied: in SFT, soft anchoring of router logits to the base model (`RPB`, `arXiv:2609.08115`, disabled at evaluation time) prevents specialization degradation and raises accuracy on `math20k` from 20.61% (when re-enabling LBL) to **28.27%** and on `coding20k` from 33.95% to **39.59%**; in reinforcement learning (RL), routing-replay algorithms `R3` (used in `GigaChat 4`) and `PR2` (`arXiv:2606.03391` / MoE RL registry) record the experts selected during generation and force-replay them during the policy update step, eliminating numerical mismatch between the sampling and training engines.

### 5.3. Post-Compression Router Calibration and System Parallelism Dispatch

The 2026 literature actively debated whether calibrating only the router parameters is sufficient after pruning or merging experts. On one hand, Hyun and Do (`arXiv:2603.02217`) showed that Top-8 expert overlap before and after compression decreases monotonically with network depth and proposed lightweight `Router KD` distillation with frozen experts, noting its greater utility on fine-grained models (`Qwen3-30B-A3B-Instruct`) compared to coarse-grained ones (`Mixtral-8x7B-Instruct`). On the other hand, an exact output-residual decomposition and a large-scale compute-matched study across 28 benchmarks and 12 compression configurations (EMNLP 2026) explained the fundamental limit of tuning the router alone. If $S$ and $S'$ are the active Top-$k$ sets of the original and compressed layers, $T = S \cap S'$ is their intersection, $D = S \setminus S'$ are the dropped experts, and $R = S' \setminus S$ are the replacement experts, then the layer error decomposes into two terms:

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(mixing weight shift)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(expert path distortion)}}$

Router-only training (`Router-Only FT`, `Router-Only KD`, `DRLM`) reduces $e_{\text{route}}^p$ and shifts selection boundaries, but with frozen expert matrices it cannot compensate for $e_{\text{path}}^p$, thus yielding only **+0.13 pp** (`Router-Only FT`), **+0.08 pp** (`Router-Only KD`), and **-0.08 pp** (`DRLM`) on a budget of 1024 `C4` samples. Within the same budget, standard teacher-free language fine-tuning of all surviving parameters (`Full FT`) recovers **+2.78 pp** in 0.213 effective GPU-hours and 93.7 GiB·h of memory (and on 3000 `C4` samples over 1 epoch, **+3.49 pp**, closing **37.3%** of compression losses, including **+9.2 pp** on CoT reasoning chains and **+4.6 pp** on MCQA), outperforming online teacher distillation `Full KD` (+1.77 pp at 177.2 GiB·h) and preserving strategy ranking when switching the calibration domain to `OpenR1-Math` (Spearman correlation 0.973).

In production training and serving systems (`NVIDIA Megatron-Core v0.15`, `DeepSpeed-MoE`, `vLLM`), router operation integrates with four system mechanisms. First, when using a hard expert capacity factor $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$, dropping overflow tokens is performed prior to inter-processor communication under the lowest-probability policy `--moe-token-drop-policy probs`; however, for modern fine-grained architectures, **dropless dispatch (dropless MoE)** has become standard via `DeepEP` (cross-node communication with token deduplication) and `HybridEP` (within a Multi-Node NVLink domain) backends with permutation fusion `--moe-permute-fusion` and overlapping shared-expert computation with `All-to-All` communication (`--moe-shared-expert-overlap`). Second, **parallelism folding (`MoE Parallel Folding`)** decouples attention parallel groups from MoE groups: high tensor (TP) and context (CP) parallelism is applied to long-context attention, whereas fine-grained experts (width 640–768, where TP overhead is unfavorable) execute with `TP = 1` in the grouped kernel `TEGroupedMLP` under pure expert parallelism (EP), folding `CP` and `EP` groups into a single NVLink domain and reducing the minimum GPU count for a `(CP=8, EP=8)` configuration from 64 to 8 accelerators. At inference time in `vLLM` (v0.28.0), physical expert reduction of `Qwen3-30B-A3B` from 128 to 96 on a single A800-80GB accelerator frees 13.50 GiB of weight memory (from 56.93 to 43.43 GiB), which the PagedAttention manager automatically reallocates to the KV cache (expanding it from 121,968 to 268,400 tokens, 2.20×) and accelerating end-to-end generation by **1.74×**.

## Appendix A. Architectural-Analytical Diagrams and Decision Matrices

Below is a multi-domain accuracy profile diagram for pruning the over-dispersed model `gpt-oss-20B` (illustrating the divergence between perplexity and the retention of narrow competencies), as well as a summary engineering matrix for selecting mechanisms under target constraints.

The summary engineering decision matrix below maps practical MoE transformation scenarios to optimal selection, synchronization, and router-tuning mechanisms.

| Engineering Scenario and Constraints | Optimal Selection / Transfer Mechanism | Weight and Frequency Synchronization Protocol | Router Tuning / Surgery | Expected Effect and Key Risk |
| --- | --- | --- | --- | --- |
| **Universal 25–50% memory compression without fine-tuning** (fine-grained MoE, mixed traffic) | `MAN`/`MSAN` pruning (task-agnostic) + layerwise entropy budget `SPARE` or ILP `PRIME` | Adherence to `Trained Scale Rule` (`Keep` for `Raw` models, `Renorm` for normalized ones); frequency anchoring of centroids $f_i$ | Slicing out router rows for removed slots; for merged clusters, `LogSumExp` ridge reconstruction (`PRIME`) | -23.7% weight VRAM, 2.20× KV cache, 1.74× throughput in vLLM; risk: violating the scale rule degrades PPL by more than 10,000×. |
| **Extreme 60–75% compression** (code, math, CoT reasoning) | Continuous relaxation `OptEP` + layerwise weight update `EWU` or `DPMA` | Sequential layerwise activation recomputation (`Sequential`); at 75% in 2/4-bit, restoring 2 experts/layer + rank-8 adapter | Freezing the router under `EWU` or `Full FT` on 1024–3000 samples (`C4`) while preserving gate scale | Retaining 90.2–97.0% accuracy on `MATH-500`; risk: without an adapter at 75% pruning, verbatim CoT loops occur. |
| **Pruning an over-dispersed model** (trained with high $\lambda_{\text{aux}} \ge 0.1$, entropy >80%) | Minimax domain score reallocation `MESA` on multi-domain calibration | Avoiding reliance on `WikiText-2` perplexity (PPL does not correlate with accuracy); preserving trained normalization | Static removal of pruned router rows without gradient fine-tuning | Protection of all domains (`GPQA` 65.48%, `GSM8K` 92.87%); risk: global metrics collapse science accuracy by ~18 pp. |
| **Assembling a unified MoE from multiple domain-specific dense models of the same width** | `MixtureKit BTX` (close donors from the same base) or `BTS` (distant frozen donors) | Merging attention and embedding layers via `DARE` or `TIES` instead of simple averaging (+6.9–9.7% accuracy) | Training-free: `mergekit-moe` `hidden` ($L_2$ prompt difference, checking $\operatorname{cond}(W_r) \le 5$); when merging MoEs, `HARC` CG | Skill consolidation without full pre-training; risk: collinear prompts ($\operatorname{cond} > 5$) lead to gate degeneracy. |
| **MoE → Dense model conversion** (for edge/NPU without dynamic routing) | Pure selection of top-$k$ experts via `DO-ACP` ($\log\det$ of the Gram matrix) without weight averaging | Concatenation into $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + scaling $W_{\text{down}}$ matrices to match the teacher's average gate scale | Complete removal of the router; direct KL distillation from the MoE teacher on ~4B tokens | +6.3 pp accuracy and 1.6× faster training than dense `Minitron` pruning. |
| **Cross-architectural transfer of an expert / task vector** ($d_A \neq d_B$, $L_A \neq L_B$, different activations) | Semi-orthogonal Procrustes transport `THESEUS` (for $\tau_A$) or bi-level `BDC-Merge` / OT | Thin SVD of cross-covariance of paired activations (`P1`/`P2`, norm preservation for $d_A \le d_B$); scaling $\kappa \approx 1.702$ for GELU↔SiLU | Audit against foreign-donor substitution (*wrong-task swap*); when grafting into MoE, zero-initialized gate `Gate-FP` + brief adaptation | Valid transfer across widths and depths; risk: static `P0` transfer without activations carries no donor signal. |
| **Pre-training / Upcycling a large pool** (128–768 experts, protection against collapse and EP overloads) | Shard segmentation + `Virtual Group Init` (for Dense→MoE) or gradient-based `Expert Upcycling` | Sigmoid affinity scores + `router z-loss` ($3.5 \times 10^{-6}$) + `Parameter Penalty` for heterogeneous expert sizes | `e_score_correction_bias` buffer: `ID Balancing` (PID with degradation gate) + intra-step micro-bias `DLB` + `R3` in RL | Reduction of peak `MaxVio` from 211.19 to 15.33 without gradient interference to the primary language objective. |
## Appendix B. Summary Tables of Verified Benchmarks (2024–2026)

All numerical results in the tables below are reported strictly according to the primary experimental protocols of the corresponding studies.

### B.1. Aggressive Pruning of Fine-Grained Models (`OptEP + EWU` and `PRIME`)

The first table presents compression results for `Qwen3-30B-A3B` (128 experts per layer, Top-8; full model scores: `MATH-500` = **96.40 ± 0.12%**, `LiveCodeBench v4–v5` = **60.57 ± 0.45%**) across three calibration seeds (mean ± standard error).

| Compression Method | MATH-500: s = 32 (75% removed) | MATH-500: s = 48 (62.5% removed) | MATH-500: s = 64 (50% removed) | LiveCodeBench: s = 48 (62.5% removed) | LiveCodeBench: s = 64 (50% removed) | LiveCodeBench: s = 96 (25% removed) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE (Aligned merging)** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP (Demo-weighted)** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP (Gate × Activation norm)** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP (uw, continuous relaxation)** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP (w, rare-weighted)** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU (weight update)** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU (weight update)** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

   Scaling of joint pruning-merging `PRIME` to `Qwen3.5-122B-A10B` (256 experts per layer; total compression time on NVIDIA A800 — 15.5 min: route tracing 295 s, output collection 303 s, distance matrix 46 s, ILP solver 288 s at 6.0 s/layer, weight merging 0.72 s; for `Qwen3-30B-A3B`, total time is 3.5 min):

| Retained Experts (K) | Method | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256 (0% compression)** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192 (25% compression)** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192 (25% compression)** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192 (25% compression)** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160 (37.5% compression)** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160 (37.5% compression)** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160 (37.5% compression)** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144 (43.75% compression)** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144 (43.75% compression)** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144 (43.75% compression)** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |

   
### B.2. Element-Wise Merging (`PuzzleMoE`), Delta-SVD (`D²-MoE`), and Overdispersed Pruning (`MESA`)

Comparison of training-free compression methods on coarse-grained `Mixtral-8x7B-v0.1` and fine-grained `DeepSeek-MoE-16B`, as well as VRAM consumption and generation speed metrics for `$D^2$-MoE` delta decomposition (batch size 64):

| Model and Method | Sparsity / Compression | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | Average / Speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 GB) | 6.35 | — | — | — | — | — | **277.72 tok/s** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 GB) | 8.15 | — | — | — | — | — | **300.33 tok/s** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 GB) | 12.95 | — | — | — | — | — | **313.29 tok/s** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

   Full table across 11 benchmarks for the overdispersed `gpt-oss-20B` model with 25% expert removal (32 → 24 experts per layer, means and 95% CI across 5 seeds):

| Method (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |

   
### B.3. `MoE-to-Dense` Conversion, Hessian Router Calibration (`HARC`), and the Trained Scale Rule

Initialization quality of a ~3.4B-parameter dense student from the `Qwen3-30B-A3B` teacher prior to the distillation stage (base teacher `Qwen3-30B-A3B` = 79.65%, dense teacher `Qwen3-32B` = 81.14%):

| Dense Model Extraction Configuration | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | Average (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8 (pure pruning without merging)** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **Iterative dense pruning D2D (best schedule)** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC (frequency + HC-SMoE output clustering)** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB (frequency + MC-SMoE anchor merging)** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **One-shot dense pruning D2D (Qwen3-32B → 3.4B)** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **Random FFN + teacher attention / Full Random** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

   Router calibration using `HARC` when merging math and code `OLMoE` models without gradient-based expert training:

| Expert Merging Algorithm | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Individual donors (upper bound)** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging (without HARC / + HARC)** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging (without HARC / + HARC)** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging (without HARC / + HARC)** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE (without HARC / + HARC)** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean (without HARC / + HARC)** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging (without HARC / + HARC)** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

   Verification of the Trained Scale Rule (`Trained Scale Rule`: `Keep` — preserving the original unnormalized scale versus `Renorm` — forced renormalization of surviving experts) and the fraction of recovered log-perplexity degradation relative to the `MoNE` constant at 50% pruning:

| Model (router training regime) | Trained Scale Gain @25% (pp) | Trained Scale Gain @50% (pp) | Trained Scale Gain @75% (pp) | log-PPL Recovery (C4 / Zyda-2): Tilt (r = 32) | log-PPL Recovery (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE** (trained WITHOUT renormalization → `Keep` is better) | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3% (1x Neurons: **28.0% / 26.6%**) |
| **DeepSeek-V2-Lite** (WITHOUT renormalization → `Keep` is better) | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight** (WITH sigmoid renormalization → `Renorm` is better) | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite** (WITH Softmax renormalization → `Renorm` is better) | **+0.28** | **+2.08** | **+0.27** | Outperforms `MoNE` at all ratios | Baseline rerouting |

   
### B.4. Flagship Hybrid and Multilingual UN-Corpus MoE Systems (2025–2026)

Scores of the open hybrid architecture `GigaChat 4 708B` (41B active parameters, 256+1 experts, `Reasoning` mode) compared against leading 2026 MoE flagships according to the Sber developers' technical report, alongside results of specialized systems from peer-reviewed papers in French, Spanish, and Arabic/English:

| Benchmark / Metric | GigaChat 4 708B (RU, Sber report) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | Specialized UN-Corpus MoE Results |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025 (math, %)** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE` (EACL 2026, Rabat): **-41.7%...-50.0%** experts on Llama-3.2-3B / Qwen-1.5 with only a 0.1–0.4% MMLU difference. |
| **GPQA Diamond (science, %)** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE` (HAL France, 8 exp., Top-2): mIoU increase on unseen 3D LiDAR classes from 12.2% (`3DGenZ`) to **24.1%** (overall mIoU **38.5%**). |
| **LiveCodeBench v6 (code, %)** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN` (SEPLN 2026 Spain, 10 encoders incl. `BSC-LT/ModernBERT`, 509k params, 23 ms/step on CPU): Micro-F1 **0.59**, Macro-F1 **0.57**. |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | ISP RAS quantization (Poymanov, 2026): Hessian with router weights $G_i(x)$ + INT2/INT3 compresses `Qwen3-30B-A3B` and `Mixtral` down to **2.8 bits**. |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench (instruction following): **80.33%** vs. 75.67% for DeepSeek V4.1, 71.00% for Mistral Large 4, and 55.67% for GLM 5.3. |
| **GraphWalks (1M context, %)** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`: GigaChat 4 708B — 69.66% (37B — 39.33%), GLM 5.3 — **88.70%**, DeepSeek V4.1 — 87.64%, Mistral Large 4 — 83.33%. |
## Appendix C. Reference Code Listings and Configurations

Below are self-contained implementations of the core mechanisms in Python (PyTorch / NumPy / SciPy) with consistent tensor dimensions, as well as declarative build and distributed training configurations.

### Listing C.1. Fine-Grained MoE Block with Sigmoid Group Router, Bias Buffer, and PID Balancing (`ID Balancing`)

The implementation combines the production router architecture from the Hugging Face `Transformers` repository (`Glm5NextTextTopkRouter`, `MiniMaxM2TopKRouter`, `MixtralExperts`) with the auxiliary-loss-free PID bias control algorithm `ID Balancing` (`arXiv:2609.39137`).

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    DeepSeek-V3 / GLM-5 / MiniMax-M2 generation router:
    independent sigmoid + non-trainable e_score_correction_bias buffer for Top-K selection only +
    node-limited group filtering + ID-PID update of the load-balancing bias.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_experts: int = 256,
        top_k: int = 8,
        num_groups: int = 8,
        topk_groups: int = 4,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
    ):
        super().__init__()
        assert num_experts % num_groups == 0, "num_experts must be divisible by num_groups"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # Router centroid weights are stored in FP32 for numerical stability
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # Non-trainable buffers for selection bias and previous load error for the ID-PID controller
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D), where N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. Independent sigmoid affinity in the interval (0, 1)
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. Add balancing bias STRICTLY for the discrete selection operator
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. Group-limited routing (sum of top-2 candidates within each group)
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. Select final Top-K indices and gather UNBIASED sigmoid weights
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. Optional renormalization and multiplication by the learned scale c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        Update e_score_correction_bias at the end of the optimization step (ID Balancing):
        accounts for imbalance magnitude (K_i * e_i) and the gated degradation derivative (K_d * g_i * delta_e_i).
        Returns MaxVio (overload) and MinVio (underload) metrics.
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # In distributed training (EP/DP), dist.all_reduce(counts, op=ReduceOp.SUM) is called here
        mean_load = counts.mean().clamp_min(1e-8)

        # Negative error e_i < 0 means overload, positive e_i > 0 means underload
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # Zero-mean centering eliminates bias drift without changing Top-K rankings
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """3D-tensor pool of routed SwiGLU experts + permanently active shared expert."""
    def __init__(self, hidden_dim: int, expert_dim: int, num_experts: int = 256, n_shared: int = 1, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.expert_dim = expert_dim
        self.gate = SigmoidGroupTopKRouter(hidden_dim=hidden_dim, num_experts=num_experts, top_k=top_k)

        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * expert_dim, hidden_dim) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, expert_dim) * 0.02)

        shared_dim = expert_dim * n_shared
        self.shared_gate_up = nn.Linear(hidden_dim, 2 * shared_dim, bias=False)
        self.shared_down = nn.Linear(shared_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        flat_x = hidden_states.view(-1, self.hidden_dim)  # (N, D)
        router_logits, topk_weights, topk_indices = self.gate(hidden_states)

        routed_out = torch.zeros_like(flat_x)
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).permute(2, 1, 0)  # (E, K, N)
        active_experts = torch.nonzero(expert_mask.sum(dim=(-1, -2)) > 0).squeeze(-1)

        for exp_idx in active_experts:
            k_pos, tok_idx = torch.where(expert_mask[exp_idx])
            tokens = flat_x[tok_idx]
            g_proj, u_proj = F.linear(tokens, self.gate_up_proj[exp_idx]).chunk(2, dim=-1)
            act = F.silu(g_proj) * u_proj
            exp_out = F.linear(act, self.down_proj[exp_idx])
            exp_out = exp_out * topk_weights[tok_idx, k_pos].unsqueeze(-1)
            routed_out.index_add_(0, tok_idx, exp_out.to(routed_out.dtype))

        sg, su = self.shared_gate_up(flat_x).chunk(2, dim=-1)
        shared_out = self.shared_down(F.silu(sg) * su)
        return (routed_out + shared_out).view(*orig_shape), router_logits, topk_indices
```

### Listing C.2. Expert Scoring and Pruning (`REAP`, `MAN`, `DO-ACP`), Routing via the `Trained Scale Rule`, and `MoE-to-Dense` Extraction

The listing implements the unified family of first-order scores $S_j(b, \alpha, \beta)$, greedy D-optimal selection of a diverse subset by the log-determinant of the Gram information matrix `DO-ACP`, rerouting with strict adherence to the `Trained Scale Rule`, and assembly of a dense `MoE-to-Dense` block.

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): gate weights across M calibration tokens (0 outside Top-K)
    expert_norms: torch.Tensor,   # (M, E): L2 norms of expert outputs ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    Unified family of importance scores S_j(b, alpha, beta):
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP (conditional): (1, 1, 1) | MAN (task-agnostic): (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): ACP or REAP scores
    mean_outputs: torch.Tensor,     # (E, D): mean expert output vectors on calibration
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    D-optimal expert selection (DO-ACP, NeurIPS 2026):
    greedy maximization of log det(G_{S, S}) for the importance-weighted Gram matrix,
    jointly optimizing individual saliency and mutual diversity.
    """
    num_experts = saliency_scores.shape[0]
    normed_dirs = F.normalize(mean_outputs.to(torch.float64), p=2, dim=-1)  # (E, D)
    weights = torch.sqrt(saliency_scores.to(torch.float64).clamp_min(1e-12)).unsqueeze(-1)
    gram = (weights * normed_dirs) @ (weights * normed_dirs).T
    gram = gram + jitter_eps * torch.eye(num_experts, dtype=torch.float64, device=gram.device)

    selected: list[int] = []
    for _ in range(k_retain):
        best_logdet = -float("inf")
        best_cand = -1
        for cand in range(num_experts):
            if cand in selected:
                continue
            idx = torch.tensor(selected + [cand], device=gram.device, dtype=torch.long)
            sub_gram = gram.index_select(0, idx).index_select(1, idx)
            sign, logabsdet = torch.linalg.slogdet(sub_gram)
            score = logabsdet.item() if sign.item() > 0 else -float("inf")
            if score > best_logdet:
                best_logdet = score
                best_cand = cand
        selected.append(best_cand)
    return selected

def reroute_with_trained_scale_rule(
    router_logits: torch.Tensor,      # (N, E): original logits before pruning
    retained_indices: torch.Tensor,   # (K_ret,): indices of retained experts (K_ret >= top_k)
    top_k: int,
    router_type: str = "softmax",     # "softmax" or "sigmoid"
    trained_with_renorm: bool = True, # False for OLMoE / DeepSeek-V2-Lite; True for Qwen3 / Granite / Moonlight
    routed_scale_c: float = 1.0,
):
    """
    Strict adherence to the Trained Scale Rule during rerouting after expert pruning.
    Prevents perplexity explosion on unnormalized models and attenuation on normalized ones.
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # Select Top-K only among retained experts R
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Renorm mode: normalize exclusively over the new active set of survivors S
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Keep (Raw) mode: preserve unnormalized probabilities p_j of the original bank
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # exactly k indices selected via select_experts_do_acp
    mean_active_gates: torch.Tensor # (k,): mean active gate weight of each of the k experts in the teacher
):
    """
    Pure MoE -> Dense SwiGLU extraction (width d_dense = k * d_exp) without weight averaging,
    with proportional scaling of the output projection W_down.
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # Scale W_down blocks before horizontal concatenation to preserve layer magnitude
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### Listing C.3. SwiGLU Weight Synchronization (Hungarian Alignment and Sinkhorn Transport) and `PRIME` Router Reconstruction

The listing demonstrates solving the joint three-matrix SwiGLU neuron permutation problem, soft alignment via Sinkhorn–Knopp optimal transport, and analytical reconstruction of the compressed router via ridge regression of grouped `LogSumExp` logits (`PRIME`).

Python
```
import numpy as np
from scipy.optimize import linear_sum_assignment

def align_swiglu_expert_hungarian(
    wg_a: np.ndarray, wu_a: np.ndarray, wd_a: np.ndarray,
    wg_b: np.ndarray, wu_b: np.ndarray, wd_b: np.ndarray,
    act_a: np.ndarray | None = None,
    act_b: np.ndarray | None = None,
    lambda_act: float = 1.0,
):
    """
    Synchronous permutation alignment of SwiGLU expert B to centroid A (Git Re-Basin + REAM).
    Shapes: wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff).
    Preserves invariance of the product SiLU(x W_gate^T) * (x W_up^T).
    """
    sim_matrix = (wg_a @ wg_b.T) + (wu_a @ wu_b.T) + (wd_a.T @ wd_b)
    if act_a is not None and act_b is not None:
        sim_matrix = sim_matrix + lambda_act * (act_a.T @ act_b) / max(act_a.shape[0], 1)

    _, col_ind = linear_sum_assignment(-sim_matrix)
    wg_b_aligned = wg_b[col_ind, :]
    wu_b_aligned = wu_b[col_ind, :]
    wd_b_aligned = wd_b[:, col_ind]
    return wg_b_aligned, wu_b_aligned, wd_b_aligned, col_ind

def align_swiglu_expert_sinkhorn(
    wg_a: np.ndarray, wu_a: np.ndarray, wd_a: np.ndarray,
    wg_b: np.ndarray, wu_b: np.ndarray, wd_b: np.ndarray,
    reg_lambda: float = 0.03,
    num_iters: int = 100,
):
    """
    Soft expert alignment via entropically regularized Sinkhorn-Knopp optimal transport.
    Returns a doubly stochastic transport matrix T_plan scaled to a permutation (row and column sums = 1).
    """
    d_ff = wg_a.shape[0]
    feat_a = np.hstack([wg_a, wu_a, wd_a.T])
    feat_b = np.hstack([wg_b, wu_b, wd_b.T])

    sq_a = np.sum(feat_a ** 2, axis=1, keepdims=True)
    sq_b = np.sum(feat_b ** 2, axis=1, keepdims=True).T
    cost = np.maximum(sq_a + sq_b - 2.0 * (feat_a @ feat_b.T), 0.0)
    cost = cost / (np.max(cost) + 1e-12)

    gibbs_k = np.exp(-cost / reg_lambda)
    marginal = np.full(d_ff, 1.0 / d_ff)
    r_vec = np.ones(d_ff)
    c_vec = np.ones(d_ff)
    for _ in range(num_iters):
        c_vec = marginal / (gibbs_k.T @ r_vec + 1e-15)
        r_vec = marginal / (gibbs_k @ c_vec + 1e-15)

    t_plan = (r_vec[:, None] * gibbs_k * c_vec[None, :]) * d_ff
    return t_plan @ wg_b, t_plan @ wu_b, wd_b @ t_plan.T, t_plan

def reconstruct_router_prime_ridge(
    calib_hidden: np.ndarray,      # (T, d_model): layer calibration inputs H
    orig_router_w: np.ndarray,     # (N, d_model): original router matrix W_r
    clusters: list[list[int]],     # K non-empty lists of expert indices G_1 ... G_K (pruned experts excluded)
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    Analytical reconstruction of the compressed router W'_r (K, d_model) in PRIME after merging and pruning.
    Reproduces the probability sum of the merged cluster via target logits log sum_{i in G_j} exp(w_i^T h).
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # Expert-wise centering exploits Softmax shift invariance to a constant
    z_tilde -= np.mean(z_tilde, axis=-1, keepdims=True)

    if fit_bias:
        h_aug = np.hstack([calib_hidden, np.ones((t_tokens, 1), dtype=calib_hidden.dtype)])
        reg = lambda_ridge * np.eye(d_model + 1)
        reg[-1, -1] = 0.0
        theta = z_tilde.T @ h_aug @ np.linalg.inv(h_aug.T @ h_aug + reg)
        return theta[:, :-1], theta[:, -1]

    w_prime = z_tilde.T @ calib_hidden @ np.linalg.inv(calib_hidden.T @ calib_hidden + lambda_ridge * np.eye(d_model))
    return w_prime, np.zeros(k_clusters)
```
### Listing C.4. Matrix-Free Hessian Router Calibration (`HARC`) and Cross-Architecture Procrustes Transport (`THESEUS`)

The listing implements: (1) the matrix-free conjugate gradient solver `HARC` ($\mathcal{O}(Kd)$ in memory), which aligns the merged router when combining multiple MoE models; (2) the closed-form semi-orthogonal operator `THESEUS`, which transfers expert increments between different dimensions ($d_A \neq d_B$) with exact Frobenius norm preservation when $d_A \le d_B$ and contractive orthogonal projection when $d_A > d_B$, as well as analytical weight scaling for an ungated `GELU → SiLU` expert.

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # List of D router matrices W_i of shape (K, d_model)
    calib_inputs: list[np.ndarray],    # List of D calibration activation matrices X_i of shape (N_i, d_model)
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC): training-free alignment of the merged router W_m
    via matrix-free multiplication of the Kronecker Fisher precision matrix Sigma_{reg, i} by matrix V in O(K * d).
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # KL Hessian w.r.t. Softmax logits: H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # Diagonal regularizer Lambda_i = diag(Sigma_i): diag(H) = r * (1 - r)
        diag_h = probs * (1.0 - probs)                           # (N, K)
        diag_prec = (diag_h.T @ (x_data ** 2)) / n_samples       # (K, d_model)
        return damping_alpha * full_cov_term + (1.0 - damping_alpha) * (diag_prec * v_mat)

    def _linear_operator(v_mat: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(v_mat)
        for w_i, x_i in zip(source_routers, calib_inputs):
            acc += _apply_reg_precision(v_mat, x_i, w_i)
        return acc

    rhs_b = np.zeros_like(source_routers[0], dtype=np.float64)
    for w_i, x_i in zip(source_routers, calib_inputs):
        rhs_b += _apply_reg_precision(w_i, x_i, w_i)

    w_curr = np.mean(source_routers, axis=0).astype(np.float64)
    r_cg = rhs_b - _linear_operator(w_curr)
    p_cg = r_cg.copy()
    rs_old = float(np.sum(r_cg * r_cg))

    for _ in range(max_cg_iters):
        if np.sqrt(rs_old) < tol:
            break
        ap = _linear_operator(p_cg)
        step_alpha = rs_old / (float(np.sum(p_cg * ap)) + 1e-15)
        w_curr = w_curr + step_alpha * p_cg
        r_cg = r_cg - step_alpha * ap
        rs_new = float(np.sum(r_cg * r_cg))
        p_cg = r_cg + (rs_new / rs_old) * p_cg
        rs_old = rs_new

    return w_curr

def theseus_procrustes_transport(
    tau_source: np.ndarray,   # (d_out_A, d_in_A): donor expert increment (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A): paired input activations of donor A
    h_in_target: np.ndarray,  # (M, d_in_B): paired input activations of recipient B
    h_out_source: np.ndarray, # (M, d_out_A): paired output activations of donor A
    h_out_target: np.ndarray, # (M, d_out_B): paired output activations of recipient B
) -> np.ndarray:
    """
    Cross-architectural transfer of the expert task vector (THESEUS) between different dimensions d_A != d_B.
    When d_A <= d_B, preserves the norm ||tau_target||_F == ||tau_source||_F exactly; when d_A > d_B, performs a contractive projection.
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    Analytical weight scaling of a two-matrix expert GELU(x W1^T) W2^T into the SiLU(x W1'^T) W2'^T basis
    based on the QuickGELU identity: z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z).
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### Listing C.5. Declarative `FrankenMoE` Assembly (`mergekit-moe`) and `Megatron-Core v0.15` Configuration with `DeepEP`

The first configuration specifies a training-free assembly of a three-expert model in `mergekit-moe` with layer-wise differential gate initialization `gate_mode: hidden` using positive and negative prompts. The second configuration demonstrates verified launch parameters for distributed training of a fine-grained MoE architecture in `NVIDIA Megatron-Core v0.15` with the flexible dropless dispatcher `DeepEP`, auxiliary-loss-free bias updates, shared-expert overlap, and permutation fusion.

YAML
```
# mergekit-moe configuration (config_moe.yaml)
# Launch: mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "Explain in detail step by step the architectural trade-offs of the system and create a structured plan."
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "Write a short monosyllabic answer without argumentation."
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "The patient presented with a clinical picture of acute inflammation; perform a differential diagnosis."
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "Write a web server script in JavaScript without state handling."
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "Implement a thread-safe lock-free memory pool in C++20 and optimize a PyTorch kernel."
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "Avoid basic syntax explanations for beginners and incomplete code snippets without error handling."
```

Bash
```
# Launch distributed training of a fine-grained dropless MoE in NVIDIA Megatron-Core v0.15+
# Supports MoE Parallel Folding (folding CP and EP within the NVLink domain and separate TP for attention and experts)
torchrun --nproc_per_node=8 pretrain_gpt.py \
    --tensor-model-parallel-size 4 \
    --context-parallel-size 2 \
    --expert-model-parallel-size 8 \
    --expert-tensor-parallel-size 1 \
    --num-layers 48 \
    --hidden-size 2560 \
    --moe-ffn-hidden-size 768 \
    --num-experts 128 \
    --moe-router-topk 8 \
    --moe-router-dtype fp32 \
    --moe-router-bias-update-rate 1e-3 \
    --moe-token-dispatcher-type flex \
    --moe-flex-dispatcher-backend deepep \
    --moe-shared-expert-overlap \
    --moe-permute-fusion \
    --moe-per-layer-logging \
    --bf16
```
