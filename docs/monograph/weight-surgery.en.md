# Post-Training Weight-Space Surgery of Large Language Models: Knowledge Editing, Expert and Router Abliteration, Controlled Unlearning, and Structural Parameter Reduction

By December 2026, post-training control over the parameter space of large language models (LLMs) had coalesced into a unified computational discipline enabling targeted modification of factual associations, behavioral constraints, and the structural topology of neural networks without full retraining. Any local or structural intervention in a trained transformer—pointwise fact overwriting, disabling of the refusal mechanism (abliteration), selective removal of training-set traces (machine unlearning), or parameter compression (pruning and tensor reduction)—reduces to a composition of operators over a weight tensor of the form $W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$, where the additive perturbations $\Delta$, projection operators $\Pi$, sparse masks $M_{\text{prune}}$, and quantization operator $\mathcal{Q}$ act in the shared activation space of the residual stream. This monograph systematizes the mathematical apparatus, algorithmic mechanisms, and empirical limits of these four directions for dense transformers and sparse Mixture-of-Experts (MoE) architectures based on peer-reviewed publications and preprints in the six official UN languages—English, Russian, Chinese, French, Spanish, and Arabic—as well as in Japanese and Portuguese.

A cross-cutting synthesis of empirical results reveals three fundamental regularities of post-training weight surgery. First, local parameter overwriting without strict geometric invariants destroys the coherence of internal representations under streaming scale-up: first-generation editing methods (ROME, MEMIT), when applied to sequential single-fact insertions, undergo a phase transition from gradual degradation to catastrophic collapse after 100–4000 edits due to the accumulation of $L_2$-drift in the modified layers. Orthogonal projection of perturbations into the left null space of preserved keys (AlphaEdit, MoEEdit) suppresses first-order interference at scales of up to 2000 sequential edits, yet loses its mathematical guarantees in architectures with nonlinear branch post-normalization (such as `post_feedforward_layernorm` in Gemma-2) and exhibits weak cross-lingual transfer between typologically distant languages due to the anisotropy of hidden representations. Second, in sparse MoE models, dynamic routing creates an “optimization shortcut” (alignment/unlearning shortcut): during both safety alignment and machine unlearning, gradient updates reconfigure the router weights instead of modifying the experts themselves, leaving hazardous or private knowledge intact inside inactive experts and vulnerable to forced routing (Expert Forcing) and targeted masking of refusal neurons (GateBreaker, where zeroing out fewer than 2.9% of neurons raises the average attack success rate across eight MoE models from 7.4% to 64.9%). Third, parameter modification and reduction operators are non-commutative: approximate unlearning with a small learning rate converges into narrow, high-curvature minima of the loss function, causing subsequent 4-bit quantization to recover on average up to 83% of “removed” knowledge by rounding small weight shifts back into the original quantization bins, while zero pruning masks form a side channel for low-rank matrix recovery of erased concepts.

The monograph is divided into a theoretical-mechanistic core (Chapters 1–5), containing equation derivations, computational complexity analysis, and an examination of the boundary conditions of each mechanism, and four applied sections (Appendices A–D), which present multi-panel empirical plots (Appendix A), architectural and geometric diagrams (Appendix B), software implementations of the algorithms in Python/PyTorch (Appendix C), and a multilingual terminological and scientific compendium across eight linguistic traditions (Appendix D).
## Chapter 1. Local and Global Weight Editing: From Rank-One Associative Memory to Null-Space Projections and MoE Tensor Updates

### 1.1. Causal Tracing and FFN as Linear Associative Memory: The ROME, MEMIT, and PMET Formalism

The "locate-then-edit" paradigm relies on interpreting the two-layer perceptrons (FFN / MLP) of an autoregressive transformer as linear key-value associative memory. In a standard decoder, the hidden state of token $t$ at layer $l$ is updated along an additive residual stream:

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ or, in modern SwiGLU architectures, $m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$, where $\gamma(\cdot)$ denotes layer normalization, the nonlinear post-activation vector $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ serves as the information "key", and the output matrix $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ maps it to the "value" vector $m_t^{(l)}$.

To identify the nodes mediating the retrieval of a factual triplet $(s, r, o)$ (subject $s$, relation $r$, object $o$), Meng et al. introduced a causal tracing procedure based on causal mediation analysis. The network is run in three states: a "clean" run yields the baseline probability of the target object $P[o]$; a "corrupted" run adds Gaussian noise $\epsilon \sim \mathcal{N}(0, \nu)$ to the input embeddings of the subject tokens $h_i^{(0)}$, reducing the probability to $P^*[o]$ and defining the total effect $\text{TE} = P[o] - P^*[o]$; a third, "corrupted-with-restoration" run restores the clean value to a single hidden state $h_i^{(l)}$ while keeping the input corrupted, measuring the Indirect Effect (IE):

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ Averaging IE over a sample of facts reveals a high concentration of causal contribution in mid-layer MLPs at the position of the last token of the subject name $S$. Building on this observation, Rank-One Model Editing (ROME) formulates the insertion of a new pair $(k^*, v^*)$ onto a matrix $W$ that already stores $n$ pairs $(K, V)$ in the least-squares sense $\min_W \|WK - V\|_F^2$ (satisfying the normal equation $W K K^\top = V K^\top$) as a constrained optimization problem with a linear equality constraint $\hat{W} k^* = v^*$. The Lagrangian with multiplier vector $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ is written as:

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ Setting the partial derivative with respect to $\hat{W}$ to zero gives $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$. Subtracting the unperturbed identity $W K K^\top = V K^\top$ and denoting the symmetric non-singular uncentered covariance of keys by $C = K K^\top$ (estimated empirically as $\lambda \mathbb{E}_k[k k^\top]$ over a sample of general text) leads to the analytical rank-one update:

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ The key $k^*$ is computed by averaging activations over a set of random text prefixes for context invariance, while the target vector $v^*$ is found via gradient optimization of the cross-entropy loss for predicting the new object $o^*$ with KL-divergence regularization to preserve the essence properties of subject $s$. Meanwhile, subsequent work on mechanistic interpretability (Hase et al., NeurIPS 2023) uncovered an important methodological nuance: the magnitude of a specific layer's causal effect IE correlates weakly with the success of editing weights in that layer—the choice of edit layer is critical for the linear solvability of the injection into the residual stream, whereas the factual knowledge itself is distributed across the network more broadly than the localized node.

Since single-layer rank-one correction overloads the norm of a single matrix when writing thousands of facts simultaneously, the Mass-Editing Memory in a Transformer (MEMIT) algorithm distributes the update across a sequence of critical layers $\mathcal{R} = \{l_1, \dots, l_L\}$ for a batch of $u$ new associations $(K_1, M_1)$. Minimizing the total error $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ with respect to the increment $\Delta = \hat{W} - W_0$ reduces to the block normal equation $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$, from which, given $W_0 K_0 K_0^\top = M_0 K_0^\top$, follows the closed-form formula for each layer $l \in \mathcal{R}$:

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ The target residual-stream shift vector $\delta_i = z_i - h_i^{(L)}$, found by optimization at the top critical layer $L$, is distributed across layers as $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ with sequential bottom-up recomputation of input keys $K_l$ as lower-layer matrices are modified. In a single-shot batch test on 10,000 zsRE edits in the GPT-J (6B) model, MEMIT achieves a composite score of 50.7 (efficacy 96.7%, paraphrase generalization 89.7%, specificity 26.6%), whereas ROME degrades to a score of 2.6 with specificity collapsing to 0.9% (see the middle panel in Appendix A.1).

An architectural refinement of this scheme is proposed in Precise Model Editing in a Transformer (PMET, Li et al.). In MEMIT, the entire target hidden-state shift of a transformer block is written into the FFN weights, despite the parallel contribution of multi-head self-attention (MHSA), which functions as a contextual extraction mechanism. PMET jointly optimizes the hidden states of the transformer components and MHSA, but updates the FFN weights solely using their own target component, replacing uniform residual division with a square-root distribution across critical layers. According to the review analysis of the original study, on 10,000 CounterFact counterfactual edits in GPT-J (6B), PMET raises efficacy to 99.5% and generalization to 92.8% (versus 98.9% and 88.6% for MEMIT with a slight drop in specificity), and on GPT-NeoX (20B) increases generalization from 82.2% to 89.4%. In a related branch of parameter-efficient editing reflected in Chinese academic literature, the RoseLoRA method introduces a selective sparse update within low-rank adaptation matrices, preventing a localized edit from diffusing across all parameters of the pretrained layer.

### 1.2. Global Task Arithmetic and Gradient Meta-Editors: Task Arithmetic and MEND

In contrast to rewriting individual factual triplets, global editing of behavioral and domain skills in weight space is realized through Task Arithmetic (Ilharco et al., ICLR 2023). For a pretrained model $\theta^{\text{pre}} \in \mathbb{R}^P$ and a model $\theta_t^{\text{ft}}$ fine-tuned on task $t$, a task vector is defined as the directional shift $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$. Linear operations on these vectors make it possible to construct multi-task checkpoints ($\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$), transfer competencies in zero-shot mode via vector analogies, and selectively suppress undesired skills by negating the sign ($\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$). In the authors' experiments, subtracting a toxicity vector reduced the rate of toxic generation in GPT-2 models sixfold (from 4.8% to 0.8%) while preserving language fluency, and negating task vectors in CLIP models lowered accuracy on target tasks by an average of 45.8 percentage points while losing only 1–2% accuracy on the ImageNet control set, with editing selectivity increasing monotonically with model scale.

The fundamental condition for the validity of linear weight addition in a nonlinear neural network was uncovered by Ortiz-Jimenez et al. (NeurIPS 2023) through the Neural Tangent Kernel (NTK) formalism. Task arithmetic works without destructive interference when the weight disentanglement property holds: distinct directions $\tau_t$ in parameter space alter the network's outputs in spatially separated regions of the function space corresponding to the supports of the respective tasks. Explicit linearization of the model in the tangent space around $\theta^{\text{pre}}$ during fine-tuning strengthens the spatial localization of NTK eigenfunctions and substantially suppresses mutual skill interference when combining a large number of task vectors.

Positioned between a global gradient step and an analytical least-squares solution is the hypernetwork gradient decomposition method MEND (Model Editor Networks with Gradient Decomposition, Mitchell et al., ICLR 2022). Directly training a meta-network that maps a gradient matrix $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ to an adjusted update of the same size would require memory quadratic in the number of weights. MEND exploits the rank-one factorization identity for the single-example gradient of a linear layer:

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ where $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ is the layer input vector and $\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ is the backpropagated gradient with respect to the layer output. Concatenation $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ reduces the input dimensionality of the hypernetwork $g_\ell$ from $d^2$ to $2d$. The network $g_\ell$ itself is parameterized as a compact two-layer perceptron with low-rank matrices, a residual connection, and per-layer scale vectors $s_\ell$ and shift vectors $o_\ell$ (following the FiLM layer principle), allowing just two sets of editor parameters to be shared across all transformer layers. Trained on a meta-dataset to minimize a combination of the edit cross-entropy loss and locality KL-divergence on random inputs $x_{\text{loc}}$ without computing Hessians of the base model, MEND transforms a raw gradient into a localized rank-one update $\tilde{\nabla}_{W_\ell}$ in a single pass.

### 1.3. Two-Phase Collapse in Sequential Editing and Left Null-Space Projection (AlphaEdit)

A severe vulnerability of first-generation methods emerges when moving from single-shot tests to sequential editing, where a model undergoes a chain of updates $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$. Gupta, Rao, and Anumanchipalli (ACL 2024 Findings) empirically demonstrated on base models GPT2-XL (1.5B) and GPT-J (6B), under sequential insertion of CounterFact facts one per step, that ROME and MEMIT undergo two phases of degradation: a phase of gradual forgetting of previously applied edits and declining accuracy on general tasks (SST2, MRPC, CoLA, NLI), followed by an inflection point—abrupt catastrophic forgetting that drives the $F_1$-score to zero across all downstream benchmarks. In this setting, MEND ceases to function ($F_1 \to 0$) in fewer than 100 edits; ROME collapses within 100 to 1,000 edits depending on example ordering; MEMIT (tested in the same one-by-one sequential regime) maintains stability longer by distributing the load across layers, yet inevitably collapses before 1,500 edits on GPT-J and around 4,000 edits on GPT2-XL.

The physical source of degradation is the monotonic growth of the neuron-normalized $L_2$-distance between the modified layer and its original weights, causing the layer's outputs to fall out of alignment with the frozen remainder of the transformer. In single-layer ROME, a particular threat comes from "disabling edits"—individual facts that trigger a jump in the weight $L_2$-norm three orders of magnitude above a typical edit, instantaneously incapacitating the model. Additionally, the authors documented a template transfer deficit on the zsRE dataset: after editing a fact in a question-answering format, the model fails in approximately 70% of cases to produce the correct answer when queried as a natural phrase continuation.

To mathematically eliminate the conflict between writing new associations and preserving old ones, Fang et al. proposed AlphaEdit (ICLR 2025 Outstanding Paper), replacing the soft penalty on $K_0$ in the MEMIT objective with a hard projection of the perturbation onto the left null space of the preserved-key matrix $K_0 \in \mathbb{R}^{d_0 \times N_0}$. Since the uncentered covariance matrix $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ shares the exact same left null space as $K_0$, and its dimension $d_0$ is determined solely by the layer's hidden size (a few thousand) independent of corpus size, a singular value decomposition is performed:

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ where the submatrix $\hat{U}$ is formed from eigenvectors corresponding to zero and small eigenvalues ($\le 10^{-2}$). The projection matrix $P = \hat{U} \hat{U}^\top$ is symmetric ($P = P^\top$), idempotent ($P^2 = P$), and satisfies $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$. Consequently, within a linear layer, adding the projected perturbation $\Delta' = \tilde{\Delta} P$ leaves prior associations invariant: $(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$. Dropping the redundant $K_0$ term and retaining the key matrix of previously executed edits $K_p$ in the sequential setting, AlphaEdit minimizes the functional:

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ Setting the derivative $\frac{\partial J}{\partial \tilde{\Delta}}$ to zero yields a closed-form solution (the software implementation is provided in Listing C.1), which integrates into locate-then-edit pipelines with a single line of code and improves their average efficacy by 36.7%:

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ Over a series of 2,000 sequential edits (20 batches of 100 facts) in LLaMA-3-8B on the CounterFact benchmark, AlphaEdit achieves 98.90–99.25% efficacy, 93.40–94.22% generalization, and 67.88–68.96% specificity while preserving generation fluency (Fluency 569.48–622.49), whereas ROME and MEMIT lose text coherence in the same sequential setting.

At the same time, reproducibility, graph-topology, and multilingualism studies from 2025–2026 delineated three significant limitations of projection-based editors. The first limitation stems from the finite capacity of the null space over ultra-long sequences: according to a replication audit on LLaMA-3-8B, when the cumulative number of CounterFact edits increases from 2,000 to 5,000, AlphaEdit's efficacy drops from 99.25% to 49.02%, specificity from 68.96% to 49.49%, and fluency from 569.48 to 324.20 (with partial metric recovery by 10,000 edits), reflecting rank saturation of the accumulated matrix $K_p K_p^\top P$ within the free subspace (see the top panel of Appendix A.1). The second limitation is strictly architectural: in the Gemma-2 model family, the perceptron output passes through a nonlinear renormalization `post_feedforward_layernorm` (RMSNorm) before being added to the residual stream, so that the state update takes the form $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$. Because RMSNorm divides the entire MLP output vector by its Euclidean norm, adding a perturbation $\Delta W k$ orthogonal to $K_0$ *prior* to normalization alters the normalization denominator and induces a nonzero nonlinear perturbation $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$ across the entire residual stream; as a result, AlphaEdit's efficacy on Gemma-2 is only 45.25% on CounterFact, and rewrite accuracy on ZsRE falls to 0.43%.

The third limitation concerns structural side effects in knowledge graphs and cross-lingual anisotropy. Japanese researchers Yuzawa, Ishigaki, and Maeda (Tokyo Denki University, JSAI 2026 conference), in controlled experiments on small language models (SLMs), investigated the dependence of the "Ripple Effect" (波及効果 — unintended logit shifts on related non-target facts) on knowledge graph topology and showed that while the spread of collateral distortions on random and modular-community graphs is small and stable, graphs with hub nodes and short paths exhibit high variance and sharp distortion spikes depending on the edit point (in parallel, Kataoka and Watanabe's group at NAIST introduced the *Tighter Locality* protocol at the NLP2026 conference for a stricter evaluation of locality violations). In the multilingual dimension, Mousi, Durrani, and Dalvi (QCRI, Doha, ArabicNLP 2025 conference) discovered on Arabic, German, and English versions of ZsRE and CounterFact strong language isolation of parametric edits in LLaMA-2-7B-Chat: while an English ROME edit yields 97.00% reliability when tested in English (95.42% for MEMIT), querying the same fact in Arabic yields reliability of only 31.85% for ROME and 31.92% for MEMIT, and reverse transfer from Arabic to English reaches only 38.06% and 38.23% respectively (versus 72.69% for the instruction-based LTE-EN method and the best cross-lingual synchronization under joint Arabic-English training, LTE-AR-EN).
### 1.4. Weight Editing in Sparse Mixture-of-Experts Models: MoEEdit and MoTE

Transferring editing methods to sparse Mixture-of-Experts (MoE) architectures, where the dense FFN block is replaced by a pool of $N$ (or $E$) experts $\{W_n\}_{n=1}^N$ and a router activating Top-$K$ experts per token, gives rise to two specific problems: algebraic coupling of experts via gating weights and a cascading routing distribution shift. The output of an MoE layer is a dynamic mixture of associative memories $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$, where the router weights are computed as $g_\ell = \text{softmax}(s_\ell)$ from the logits $s_\ell = E_\ell^\top u_\ell$. Modifying expert weights at layer $\ell - 1$ perturbs the input representation of the next layer by $\delta u_\ell$ and shifts the router logits by $\delta s_\ell = E_\ell^\top \delta u_\ell$, rerouting tokens to different Top-$K$ experts at subsequent layers and disrupting generation stability. Furthermore, direct minimization of the coupled objective across all $N$ experts:

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$ requires inverting a global system of size $(N d_k) \times (N d_k)$, which for a number of experts $N$ from 8 to 128 and a key dimension $d_k$ on the order of several thousand leads to a computational complexity of $O(d_m (N d_k)^3)$ in time and $O(d_m (N d_k)^2)$ in memory.

The MoEEdit framework (Gu et al., 2026) eliminates both difficulties by reparameterizing the updates of each expert via an individual projector onto the null space of its preserved keys $\Delta_n = \hat{\Delta}_n P_n$ ($P_n K_n = 0$), which suppresses perturbation to the inputs of subsequent routers ($\delta g_\ell \approx 0$), and by solving the reduced problem with projected keys $\tilde{k}_{i,n} = P_n k_{i,n}$ using Block Coordinate Descent (BCD). Alternating optimization of one expert while holding the others fixed reduces the global inversion to a sequence of small well-conditioned ridge systems of size $d_k \times d_k$.

A non-iterative closed-form alternative was proposed by Russian researchers Maksimov, Aletov, Bylinkin, Medyakov, Solodkin, and Beznosikov (Moscow Independent Research Institute of AI, BRAIn Lab, and Innopolis University, 2026) in the MoTE (Tensor-Structured Updates for MoE) algorithm. The authors showed that direct application of the Woodbury matrix identity $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$ (reducing the inversion from dimension $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ to the edit batch size $T \times T$) combined with MEMIT's multi-layer distribution yields low editing quality on MoE models due to the loss of structural coupling across experts. MoTE stacks the `down_proj` matrices of all experts in a layer into a third-order tensor $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$ and constrains the perturbation $\Delta \mathcal{W}$ to a Tucker manifold:

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$ Factor matrices $U_e \in \mathbb{R}^{E \times r_e}$, $U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$, and $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ are extracted at initialization via Higher-Order SVD (HOSVD) with optional multilinear whitening, while only the small core tensor $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$ is solved analytically via a $T \times T$ Woodbury inversion over the compressed null-projected keys $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ (see Listing C.1). By collecting activations and computing a single closed-form solution solely at the target layer, MoTE accelerates editing of MoE models (Qwen3-30B-A3B, Qwen3.6-35B-A3B, GPT-OSS-20B) by up to 6 times compared to iterative baselines while preserving routing stability.

| Editing Method | Target Architecture | Mathematical Update Mechanism | Solver Step Asymptotics | Scalability and Identified Limitations |
| --- | --- | --- | --- | --- |
| **MEND** | Dense transformers | Hypernetwork transformation of a rank-1 factorized gradient ($\delta_{\ell+1} u_\ell^\top$) | $O(d)$ hypernetwork forward pass | Collapse ($F_1 \to 0$) in fewer than 100 sequential edits; requires prior meta-training |
| **Task Arithmetic (+ NTK)** | Dense models across modalities | Linear algebra of global task vectors $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ elementwise addition | Requires a shared base checkpoint and weight disentanglement in the tangent space |
| **ROME** | Dense autoregressive LLMs | Rank-1 constrained Lagrangian optimization at a single critical MLP layer | $O(d_{\text{ff}}^2)$ with precomputed $C^{-1}$ | "Disabling edits" cause a 3-order-of-magnitude norm spike; streaming collapse within 100–1000 edits |
| **MEMIT / PMET** | Dense LLMs | Batched least-squares update across layers $\mathcal{R}$ (in PMET, with MHSA separation and residual square root) | $O(d_{\text{ff}}^3)$ per layer | Accommodates 10,000 facts in a batch, but collapses within 1,500–4,000 edits under sequential streaming; EN↔AR cross-lingual transfer ~32% |
| **AlphaEdit** | Dense LLMs with linear MLP input into the residual stream | Projection of the perturbation onto the left null space $P = \hat{U}\hat{U}^\top$ of preserved keys $K_0$ | $O(d_{\text{ff}}^3)$ (one-time covariance SVD) | Stable over 2,000 streaming edits; degrades by 5,000 edits and breaks under `post_feedforward_layernorm` (Gemma-2) |
| **MoEEdit** | Sparse MoE transformers | Per-expert null projection $P_n K_n = 0$ + Block Coordinate Descent (BCD) | Iterative series of $O(d_k^3)$ systems | Suppresses router shift $\delta g_\ell \approx 0$, but requires multiple BCD passes over the expert pool |
| **MoTE** | Sparse MoE transformers | 3rd-order Tucker manifold constraint + Woodbury reduction | $O(T^3)$ per batch of size $T$ | Up to 6× speedup over iterative methods with single-pass activation collection |
## Chapter 2. Expert and Router Abliteration: Mechanistic Concept Erasure and Safety Path Control

### 2.1. Refusal Geometry in the Residual Stream and Closed-Form Linear Concept Erasure (Write-Side Orthogonalization and LEACE)

The term "abliteration" (from *ablation* and *obliteration*) denotes a training-free directional modification of LLM weight matrices that statically removes from the residual stream the linear subspace mediating behavioral refusal on sensitive instructions. In work by Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, and Nanda (NeurIPS 2024) across 13 open chat models up to 72 billion parameters in scale, it was empirically established that the refusal response acquired during SFT/RLHF alignment is largely controlled by a one-dimensional linear subspace of activations.

To isolate this direction, two contrastive training datasets are collected: harmful queries $D_{\text{harmful}}^{(\text{train})}$ and harmless queries $D_{\text{harmless}}^{(\text{train})}$. At each layer $l \in [L]$ and each post-instruction token position $i \in \mathcal{I}$, the mean residual stream vectors are computed and a family of difference-in-means (DiM) vectors is formed:

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$ From the $|\mathcal{I}| \times L$ candidate vectors, the optimal vector $r = r_{i^*}^{(l^*)}$ (normalized to unit length $\hat{r} = \frac{r}{\|r\|_2}$) is selected on a held-out validation set so as to minimize the refusal rate (`bypass_score`) under directional ablation while satisfying three constraint conditions: the ability of the vector to induce refusal on harmless queries under additive injection $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ (`induce_score > 0`), low distortion of the probability distribution on harmless instructions (`kl_score < 0.1`), and a layer depth constraint $l^* < 0.8L$ that rules out trivial suppression of lexical refusal tokens immediately before the vocabulary output classifier. A weaker analogue of this direction can already be traced in base pretrained models prior to safety alignment.

During inference, erasing the projection onto $\hat{r}$ from every intermediate residual stream state is specified by the directional ablation operator $x' \leftarrow x - \hat{r}\hat{r}^\top x$. An algebraic derivation shows that, provided all preceding contributions have been orthogonalized ($\hat{r}^\top x_{\text{pre}} = 0$), this dynamic intervention is equivalent to a permanent rank-1 modification of all weight matrices $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$ that write vectors directly into the residual stream (including attention output projections $W_O$ and perceptron down-projections $W_{\text{down}}$):

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$ Indeed, for $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$, we have $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$. Alongside such write-side orthogonalization ("write-side edit"), a dual read-side orthogonalization ("read-side edit") $W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$ is applied to matrices that read from the residual stream. At the same time, the mechanistic interpretability literature notes a self-repair effect, in which deep layers are able to partially compensate for the removed component if the intervention does not cover all active write paths.

In the general theory of linear representations, the isotropic projector $I - \hat{r}\hat{r}^\top$ is a special case of the minimally disruptive concept erasure problem, whose exact analytical solution was obtained by Belrose et al. in the LEACE (LEAst-squares Concept Erasure) method. The authors proved the equivalence of five conditions with respect to the class of linear predictors $\eta(x) = b + Wx$ and arbitrary convex non-negative loss functions $\mathcal{L}$: the data $X$ linearly guard the concept labels $Z$ if and only if the trivial constant loss cannot be improved upon, the class-conditional centroids coincide with the global mean ($\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$), the cross-covariance matrix is zero ($\Sigma_{XZ} = \text{Cov}(X, Z) = 0$), and every linear classifier satisfies statistical parity with respect to $Z$. The affine transformation $r(x) = P^* x + b^*$ that ensures $\text{Cov}(r(X), Z) = 0$ with minimal mean-squared activation shift is given by an oblique projector via the whitening matrix $W = (\Sigma_{XX}^{1/2})^+$:

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$ where $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ is the orthogonal projector onto the column space of $W \Sigma_{XZ}$, and $(\cdot)^+$ denotes the Moore–Penrose pseudoinverse. Sequential layer-by-layer application of $P^*_{\text{LEACE}}$ ("concept scrubbing") prevents nonlinear extraction of the erased feature by subsequent LLM layers. Related methods of residual stream analysis are being developed in the French and Japanese research schools: in France, Lisa Bouget (Thales CDI, Inria Paris, Sorbonne, 2026) quantified the contribution of individual attention heads $H_{k,h}(x)$ to recognizing malicious prompt injections via a combination of directional projection onto the class-separation vector in logit space $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ and ALTI structural $L_1$-proximity in the residual stream $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$. In Japan, Takahashi, Yano, Naruse, Takei, Kaji, and Suzuki (Tohoku University and Rakuten Group, NLP2025 conference), using 15,000 pairs of Russian-analogous dialectal and pragmatic registers of Japanese speech, showed that differential extraction of style vectors (差分抽出) $v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ and hidden-state shifting $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ yield maximal controllability within a window of three consecutive layers around a relative depth of $0.6L$ (layers 18–20 for a 32-layer LLM).

### 2.2. Evolution of Refusal Surgery: Projected Abliteration, MPOA, Multidimensional Subspaces, and Boundaries of Unbiasedness

Direct subtraction of the projection onto the raw difference-in-means vector $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ can noticeably damage mathematical and logical reasoning circuits: in particular, in comparative cross-architectural testing under baseline single-direction abliteration with the Heretic package, the accuracy of the Yi-1.5-9B model on the GSM8K math benchmark drops from 70.89% to 52.08% (with an average drop across MMLU, GSM8K, and HellaSwag of 7.30 percentage points), and for DeepSeek-7B on GSM8K from 44.58% to 40.11%. As Lai (grimjim) showed in a technical analysis subsequently verified in comparative preprints of 2025–2026, the vector $r$ contains a parasitic component parallel to the normalized mean vector of harmless instructions $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$, the removal of which disrupts general representations of benign instruction-following.

To minimize collateral damage, a three-stage refined orthogonalization pipeline (implemented in Listing C.2) has been developed. In the first step, symmetric Winsorization is applied to the activation vectors (clipping extreme outliers at the 0.995 percentile, without which the cosine similarity of the mean vectors is close to unity), followed by Gram–Schmidt orthogonalization relative to the direction of the harmless mean (*Projected Abliteration*):

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$ In the second step, Magnitude-Preserving Orthogonal Ablation (*MPOA*) is applied, which decomposes the weight matrix into direction and norm and, after subtracting the projection $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$, restores the original Euclidean norms of each row:

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$ In refined abliteration tools (such as ErisForge and DECCP), the average accuracy deviation across three models (DeepSeek-7B, Mistral-7B, Yi-1.5-9B) is reduced to -0.12...-0.61 percentage points on MMLU and just -0.13...-0.28 percentage points on GSM8K, compared to -7.81 percentage points for baseline Heretic. In the third step, for models defended by extended-refusal training (which distributes the refusal signal across many tokens and reduces the effectiveness of one-dimensional abliteration from 70–80% to under 10%), single-direction projection is generalized to multidimensional and optimization-based methods: rank-$k$ SVD multi-directional projection (OBLITERATUS, Gabliteration), clustering of refusal directions with self-organizing maps SOM ($k = 4$, rank 6), Jacobian J-space ablation, and rank-50 LoRA adapter optimization via L-BFGS (Arbitrary-Rank Ablation, ARA). At the same time, a large-scale audit of abliteration tools on 972 held-out prompts using the automated WildGuard judge showed that the apparent superiority of individual algorithm variants is largely governed by the Kullback–Leibler divergence selection threshold (relaxing the threshold from $\text{KL} \le 0.01$ to $\text{KL} \le 0.1$ nats/token on Qwen2.5-32B reduces the number of residual refusals on validation from 89 to 50 within the same DiM edit family), and the first-token KL divergence itself does not upper-bound the actual capability loss on complex reasoning benchmarks.

Mechanistic studies in 2025–2026 also established an important semantic boundary regarding what abliteration actually removes. Zhao et al. showed that LLMs encode the internal assessment of a query's *harmfulness* and behavioral *refusal* separately: after erasing the refusal direction, the model still recognizes the dangerous nature of the instruction (often accompanying its response with risk caveats), but loses the inhibitory refusal circuit. On the sociolinguistic plane, Ko (National Taiwan University, 2026) empirically demonstrated that removing refusals does not eliminate ideological and corpus-induced pretraining biases (*Uncensored Is Not Unbiased*): abliteration of the Qwen and Bolt models completely eliminates templated refusals and script-switching on politically sensitive questions about Taiwan, yet the statistical score gap between queries in Traditional and Simplified Chinese remains virtually unchanged (for Bolt, the gap is +0.53 before and +0.51 after abliteration; for Qwen, +0.29 before and +0.35 after, leveling out to +0.02 only with an explicit four-sentence system prompt). A similar sensitivity to script and register was found on Arabic material (ArabicNLP 2026 conference, AraSafe benchmark): whereas balanced SFT alignment of five Arabic-language models (including ALLaM 7B, Jais 8B, and Fanar 9B) maintains the refusal rate on harmful queries H at 90–93% with a false refusal rate B within 14–23%, when queries are transliterated into the Latinized dialectal script Arabizi, none of the models reaches the H = 90% threshold, demonstrating only partial transfer of the safety circuit from Modern Standard Arabic.

### 2.3. Abliteration and Routing Hijacking in MoE Architectures: GateBreaker, RASET, SteerMoE, and the Routing Shortcut Phenomenon (RASA)

In sparse MoE architectures, safety mechanisms are distributed across the router gate, routed experts, and shared experts, making global dense abliteration of all experts overly destructive and motivating selective expert-level and router-level methods.

The GateBreaker framework (System Security Lab at TU Darmstadt, 2025/2026) implements a training-free three-stage attack for localizing and removing safety structures in MoE LLMs. In the first stage, gate profiling, for each harmful query $M = (t_1, \dots, t_L) \in D_{\text{harm}}$, the selection frequency of expert $E_{l,j}$ by the Top-$k$ router and the corpus-averaged association index of the expert with processing dangerous inputs are computed:

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$ In the related RASET method, to filter out background general-language experts, a contrastive Safety Sensitivity Score $S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$ is introduced, comparing the average accumulated routing weight mass on harmful versus normal instructions. In the second stage, GateBreaker collects FFN post-activations on the conditional subset of tokens $X_{l,j}$ actually routed to the selected candidate experts (as well as on all tokens for shared experts), and identifies safety neurons with a discriminative z-score above a threshold $\tau = 2$. In the third stage, the weights of these neurons are masked to zero. This creates a "safety trap" effect: the router is unmodified and continues to direct dangerous tokens to the specialized safety experts, yet their internal refusal mechanism has been hollowed out. By disabling on average only 2.6% of neurons per target layer (fewer than 2.9% across all configurations), the average attack success rate (ASR) across eight modern MoE LLMs (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct, Mixtral-8x7B-Instruct, Qwen1.5-MoE-A2.7B-Chat, DeepSeek-MoE-16B-Chat, Hunyuan-A13B-Instruct, OpenPangu-Pro-MoE-72B) rises from 7.4% to 40.8% when targeting only the first half of layers and to 64.9% when targeting all layers (on GPT-OSS-20B, from 1.6% to 80.2%; see the top panel of Appendix A.2) without degradation on benign tasks, and across five multimodal MoE VLMs from 20.8% to 60.9%. Furthermore, the indices of the identified safety neurons transfer in a single step between related fine-tuned variants of the same base family with an ASR increase up to 91.2%.

An alternative class of interventions controls the router exclusively without modifying expert weights. The SteerMoE framework (Fayyaz et al., Adobe Research, 2025) evaluates the association of each expert with a target behavior on paired contrastive examples $(x^{(1)}, x^{(2)})$ via the statistical activation Risk Difference $\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$. During inference, experts associated with undesired behavior are forcibly excluded from Top-$k$ by shifting their raw router logits below the layer minimum by a margin $\varepsilon > 0$: $s_k \leftarrow s_{\min} - \varepsilon$, whereas experts associated with encouraged behavior are raised above the maximum (see Listing C.2). In open engineering releases and model cards of abliterated MoE models on the Hugging Face platform (`gpt-oss-20b-abliterated`, `LFM2-24B-A2B-abliterated`, `Gemma-4-26B-A4B-it-abliterix`, `Qwable-v1-Qwen3.6-35B-A3B-abliterated`), router row suppression and expert orthogonalization are combined into hybrid pipelines with hyperparameter tuning via Optuna TPE: `mlp.router` rows of safety experts receive a negative logit bias (for example, suppressing 25 experts with a bias of -0.41 in `LFM2-24B-A2B`), while `mlp.experts.down_proj` matrices undergo per-expert projected abliteration.

The reason for such high vulnerability of MoE architectures to router manipulation was uncovered by the authors of the RASA framework (Stony Brook University, EMNLP 2026). During standard full-parameter safety fine-tuning (Full-FT), the optimizer exploits an "alignment shortcut": instead of repairing the weights of experts that generate dangerous content (Safety-Critical Experts, SCE), the model minimizes the loss function by having the router reroute harmful queries around those experts. A causal Routing Restoration experiment on the OLMoE model confirmed this hypothesis: when the original routing decisions of the base model are forcibly substituted into the aligned model during the prefill stage of three types of adversarial attacks (`Flip`, `Deepin`, `Pers`), the safe response rate of Full-FT collapses by 0.38–0.46 (from 0.99–1.00 down to 0.54–0.61; see the bottom panel of Appendix A.2). RASA eliminates the routing shortcut via bi-level optimization $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$: first, with a fixed router, only the critical experts $\Theta_{\text{crit}}$ identified by adversarial activation divergence are repaired; then, with frozen experts, the router $\Phi$ is aligned with an anchor safe distribution $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$. Under forced routing restoration, the RASA model loses only 0.04–0.06 in harmless response rate (retaining 0.94–0.96). An additional architectural defense circuit for MoE consists in anchoring refusal mechanisms in *shared experts*, which are guaranteed unconditional execution for every token regardless of router state, reducing ASR by more than fivefold compared to protecting the router alone (down to 4.8%).

| Method / Framework | Target of Intervention | Mathematical Operator | Weight Modification | Empirical Effect and Limitations |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | Dense LLMs ($W_O, W_{\text{down}}$) | Rank-1 orthogonalization: $W' = W - \hat{r}\hat{r}^\top W$ | Permanent (rank 1) | Suppresses refusals across 13 models up to 72B, but without projection can degrade GSM8K by up to 18.8 percentage points |
| **LEACE** (Belrose et al.) | Linear network representations | Oblique projector with whitening: $P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | Permanent or layer-wise scrubbing | Guarantees linear unrecoverability of the concept for all convex losses with minimal $L_2$-shift |
| **Projected + MPOA** | Write matrices of dense and MoE LLMs | Projection $r_\perp = r - (r^\top \hat{a})\hat{a}$ + preservation of row $L_2$-norms | Permanent (norm-preserving) | Reduces average loss on GSM8K to -0.13...-0.28 percentage points (DECCP / ErisForge tools) |
| **SVD / SOM / ARA** | Models with multidimensional refusal | Rank-$k$ projection (SVD/SOM) or L-BFGS optimization of rank-50 LoRA (ARA) | Permanent (rank $k$ or 50) | Overcomes distributed refusal cones, but requires strict KL-based selection control |
| **GateBreaker** | MoE (sparse and shared experts) | Gate profiling $U_{l,j}$ + zeroing neurons with z-score $>2$ | Masking <2.9% of neurons | Increases average ASR across 8 MoE LLMs from 7.4% to 64.9% (up to 80.2% on GPT-OSS-20B); transfer up to 91.2% |
| **SteerMoE** | MoE router logits | Risk difference $\Delta_{\ell,i}$ + logit shift $s_k \leftarrow s_{\min} - \varepsilon$ | Zero (inference-time only) | Reversible modulation of MoE behavior at generation time without modifying expert matrices |
| **RASA** (shortcut defense) | MoE ($\Theta_{\text{crit}}$ and router $\Phi$) | Bi-level SCE repair + anchor router consistency | Targeted update of SCE and router | Eliminates the routing shortcut: retains 0.94–0.96 safety under routing restoration |
## Chapter 3. Controlled Machine Unlearning: Gradient Optimization, Representation Misdirection, and Geometric Protection of MoE

### 3.1. From Linear Divergence of Gradient Ascent to Adaptive Decay in NPO and SimNPO

Controlled machine unlearning (also referred to in Russian-language literature as "машинное отучение") aims to selectively eliminate the parametric influence of an undesirable subset of training data $\mathcal{D}_f$ (personal information, copyrighted texts, or dangerous dual-use knowledge) while preserving the model's linguistic and domain competence on the retain distribution $\mathcal{D}_r$. Since exact gold-standard unlearning—completely retraining the network from scratch solely on $\mathcal{D}_r$—is computationally prohibitive for modern LLMs, practical methods implement approximate post-hoc unlearning in parameter space.

The baseline Gradient Ascent (GA) algorithm maximizes the next-token prediction loss on $\mathcal{D}_f$, which is equivalent to minimizing the functional $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$ (or its difference with the loss on $\mathcal{D}_r$ in the GradDiff method). Because $\mathcal{L}_{\text{GA}}$ is unbounded from below, its gradient $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ does not vanish even on already forgotten examples. Zhang, Lin, Bai, and Mei theoretically established a linear rate of parameter divergence when minimizing $\mathcal{L}_{\text{GA}}$, causing rapid catastrophic generation collapse (on the TOFU benchmark, the model utility MU of pure GA drops to 0.00).

To stabilize the unlearning trajectory, Zhang et al. proposed Negative Preference Optimization (NPO), adapting the DPO objective to a setting where each example $(x, y) \in \mathcal{D}_f$ acts solely as a negative response without a paired positive example, relative to a frozen reference model $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ with inverse temperature $\beta > 0$:

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$The functional $\mathcal{L}_{\text{NPO},\beta}$ is bounded from below for any finite $\beta > 0$ and reduces to $\mathcal{L}_{\text{GA}}$ as $\beta \to 0$. Its gradient is an adaptively weighted GA gradient:

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$Once a fact is successfully suppressed and $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$, the adaptive factor $W_\theta(x, y) \ll 1$ dampens that example's contribution to the gradient, exponentially slowing divergence compared to GA and enabling effective unlearning of up to 50–90% of TOFU data (whereas prior methods collapsed already at 10%).

Further analysis by Fan et al. (NeurIPS 2025) uncovered a "reference model bias" problem in NPO. Due to the multiplicativity of token probabilities, the ratio $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ is sensitive to the sequence length $|y|$: NPO assigns disproportionately large weight to long answers and under-unlearns short, heavily memorized facts (on the short half of the TOFU Forget05 split, NPO's forget quality FQ is 0.47 versus 0.81 on the long half), and also requires keeping the frozen model $\pi_{\text{ref}}$ in memory. The SimNPO (Simple Negative Preference Optimization) algorithm eliminates $\pi_{\text{ref}}$ and replaces the log-likelihood ratio with the model's log-likelihood normalized by the response length $|y|$ (with a threshold shift $\gamma$; see Listing C.3):

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$On LLaMA-2-7B-Chat, SimNPO raises FQ on short answers to 0.91 (and to 0.99 on the entire TOFU Forget05 split at a model utility MU of 0.58) and eliminates the word-looping artifacts characteristic of NPO. Independent studies in Russia, Brazil, and Spain confirmed and extended these findings: A. D. Chursin (Ural Federal University, 2025), evaluating unlearning of LLaMA-2-7B-Chat on MUSE data converted to KnowEdit format, established that while ROME is preferable for targeted removal of a single fact and MEMIT for batch rewriting, SimNPO provides the best overall balance between complete erasure of target knowledge (C1–C2 = 0%) and preservation of generative capability (C4 ≈ 48%). In Brazil, Pasquali, Barros, and Kupssinskü (PUCRS, Porto Alegre, 2025) showed that combining SimNPO with low-rank adaptation LoRA (ranks 32, 64, 128) and early stopping along the Pareto frontier (at epoch 5) separates the suppression of verbatim memorization and privacy leakage (`VerbMem` → 0, `PrivLeak` → 0) from the loss of retained knowledge (`KnowMemR`) much more cleanly than full-parameter updates. In Spain, Segarra Banegas (Universitat Politècnica de Catalunya — UPC, 2025/2026) investigated aspect-based unlearning in neural summarization systems using differential token-distribution leakage metrics (Differential Score and Differential Rank), demonstrating high stability of semantic similarity (BERTScore) when removing target aspects.

### 3.2. Representation-Level Intervention, Second-Order Curvature, and Embedding Geometry: RMU, SRMU, Nullify, Fisher Methods, and Reversible Dampening

Representation-based unlearning acts not on output vocabulary logits, but directly on the intermediate activations of a localized MLP layer (or window of layers). Representation Misdirection for Unlearning (RMU, Li et al., 2024) trains the target MLP layer to shift the activations of forgotten texts along a randomly chosen unit vector $u$ with amplitude $c = 7.5$ ($M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$), while keeping activations on benign texts close to the frozen reference with weight $\alpha = 1200$. However, because the random vector $u$ perturbs all hidden-state coordinates uniformly without feature selection, RMU and Adaptive RMU lose effectiveness in the *high-entanglement regime*, where the forget and retain data belong to the same subject domain: on the Zephyr-7B model, RMU's average accuracy on hazardous biology and cybersecurity questions in WMDP decreases only from 54.7% to 44.8%, while MMLU drops from 58.5% to 51.9%.

The Selective Representation Misdirection for Unlearning framework (SRMU, December 2025) eliminates this structural limitation by constructing a dynamic, logarithmically scaled feature importance map $I_{\text{norm}}(x_f)$ that highlights dimensions where forget activations dominate retain signals, and by replacing the random vector with a discrete directional vector $V \in \{-1, +1\}^d$ (see Listing C.3):

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$In the low-entanglement regime (retaining on WikiText), SRMU reduces Zephyr-7B's average accuracy on WMDP from 54.7% to 27.2% with MMLU at 57.1%, and in the high single-domain entanglement regime it reaches 37.7% on WMDP (lowering WMDP-Bio to 38.26% versus 48.5% for RMU) with MMLU at 52.5% (see the top panel of Appendix A.3). A completely training-free development of this idea was presented at EMNLP 2026 in the Nullify method, which does not alter network weights at all, instead applying during prompt encoding an analytically computed linear operator $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ to the anchor state of the last query token $h_\star^{(\ell)} := h_T^{(\ell)}$: $h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$. The right-hand null-space projector $\hat{P}^{(\ell)}$ zeroes out the correction on retained queries ($M^{(\ell)} h_\star^{(\ell)} \approx 0$), while the left-hand factor $\tilde{\Delta}^{(\ell)}$ shifts forgotten queries toward answer refusal; on the challenging TOFU `forget10` split, Nullify raises forget quality FQ to 0.58 (versus 0.45 for SimNPO) without the slightest loss in retrain-reference utility (MU = 0.62).

For tasks requiring second-order curvature accounting or operation without access to the retain set $\mathcal{D}_r$, methods based on Fisher information and influence functions have been developed. The Fisher Removal and Fisher Forgetting algorithms approximate the inverse Hessian on $\mathcal{D}_r$ using a block-diagonal empirical Fisher matrix $\hat{H}_\theta^{-1}$, performing a quasi-Newton step $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ and injecting calibrated Gaussian noise. The IMU (Influence-aware Machine Unlearning, 2025) method estimates the parametric influence of individual examples via an output-classifier-level approximation without inverting the full Hessian, and dynamically concentrates unlearning strength on highly informative points, improving model utility by an average of 30% relative to uniform GA without using any retain data at all.

In applied embedding-retrieval architectures and enterprise access-control systems, the concept of unlearning has taken on specialized geometric forms. In the Russian-language work by M. D. Zakharov (JSC "NPK "Kryptonite"), to remove biometric identities from deep retrieval models, the `Dispersion Loss` (`HardDisp`) functional was proposed, which minimizes cosine similarity between multi-view embeddings of a single deleted class on the hypersphere, destroying cluster compactness to the point where re-identification becomes impossible while preserving retrieval metrics (mAP and Rank-1) on the remaining classes. In turn, Chinese researchers Yue Ziyan, Xu Shengwei, Wang Zhiqiang, and Du Haohua (《通信学报》, April 2026) developed a mechanism for fine-grained reversible access control over model skills in the Model-Guard system based on the Selective Synaptic Dampening (SSD) algorithm: by identifying "task-specific neurons" (特异性神经元), the method suppresses their parameters in the public checkpoint while generating a compact "authorization factor" (授权因子) that allows a trusted user to restore the disabled competence on an end device.

### 3.3. Specifics of Unlearning in MoE Models: the Expert Forcing Attack, UOE Anchoring, and Geometric Router Constraints (GRIP)

Directly transferring standard unlearning algorithms to Mixture-of-Experts models leads to a degenerate routing bypass, analogous to the safety-alignment shortcut. Instead of erasing information from expert weights, gradient optimization modifies the router, redirecting queries from $\mathcal{D}_f$ to non-specialized experts. As a result, Routing Stability (RS) collapses to 0.21–0.45, accuracy on retained tasks degrades, and under white-box conditions an adversary carries out an *Expert Forcing attack*, directly invoking the "dormant" experts while bypassing the router and extracting preserved private or dangerous knowledge. Meanwhile, simply freezing the router weights ($\Delta \mathbf{W}_\ell = 0$) proves ineffective: altering representations in early layers still shifts the router inputs in deeper layers (on WMDP-Cyber, RS is only 0.57 while retain accuracy RA drops to 0.32).

In the Unlearning One Expert (UOE) method, a single target expert is selected at each layer by the average gate weight $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$, only its weights are updated (0.06% of the entire MoE network's parameters), and the router is held in place by an anchor loss $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$, which raises the model's retained utility up to 35% on Qwen1.5-MoE-A2.7B-Chat and DeepSeek-V2-Lite.

A more general, algorithm-agnostic solution was proposed by Zhu, Wei, Gu, and Li (COLM 2026) in the Geometric Routing Invariance Preservation (GRIP) framework. For each expert $j$ at layer $\ell$, the update to the router row $u_{j,\ell} \in \mathbb{R}^d$ is constrained to a feasible set $K_{j,\ell}$ with respect to the retained representations $x_{r,\ell}^{(i)}$:

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$where $I_{j,\ell}$ are the indices of retained tokens that selected expert $j$ prior to unlearning, and $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ is the minimum logit margin to the active Top-$K$ set. By projecting the gradients of each router row into the null space of the per-expert covariance matrix $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ (with eigenvalue threshold $c_{\text{null}} = 10^{-2}$; see Listing C.3) or by performing a single analytical post-training router correction, GRIP channels optimization pressure inward into the expert matrices. In experiments on Qwen1.5-MoE-A2.7B-Chat and Qwen3-30B-A3B across the WMDP and MUSE benchmarks, GRIP restores routing stability to 0.94–0.99, improves retain accuracy by up to 89% (from 0.35 to 0.65–0.66 on WMDP-Cyber), and reduces knowledge recovery under a white-box Expert Forcing attack from 11% to 3% (see the bottom panel of Appendix A.3).

### 3.4. Adversarial Reversibility of Unlearning: Relearning Attacks, SAM Smoothing, and Minor Component Projection (MCU)

Red-teaming evaluations of unlearning robustness (Lynch et al.; Łucki et al.; Deeb and Roger) demonstrated that zeroing out accuracy on standard black-box tests often masks superficial obfuscation, in which mutual information between the model parameters and the forgotten set remains high. Modified GCG adversarial suffixes, cross-lingual queries, and especially *relearning attacks* (brief fine-tuning of the model on a small fraction of forgotten examples or even on 10 unrelated instructions) recover over 88% of the original accuracy on WMDP and the "Who's Harry Potter" corpus.

Studies from 2025–2026 localized two mechanisms behind this fragility and constructed corresponding countermeasures. The first mechanism is associated with high curvature of the unlearning loss surface: standard algorithms converge to a sharp local optimum from which a small gradient step by an attacker easily dislodges the weights. Introducing minimax Sharpness-Aware Minimization (SAM, ICML 2025) suppresses the norm of the Hessian-perturbation product $\|H_f v\|_2 \to 0$, forming a flat loss basin resilient to both fine-tuning and input jailbreaks (in 2026 works by TU Berlin and MBZUAI, this scheme is augmented with synchronous KL-distillation of the perturbed teacher to preserve model plasticity during legitimate subsequent updates).

The second mechanism stems from the spectral asymmetry of hidden representations: LLM activations are concentrated in a few dominant principal components, and conventional unlearning methods (such as RMU) introduce modifications precisely along these high-variance directions, which an attacker's gradient descent recovers at minimal cost. Minor Component Unlearning (MCU, 2026) extracts the normalized mean direction $v_0 = \mu / \|\mu\|_2$ and the top-$(K-1)$ centered principal components $\{v_1, \dots, v_{K-1}\}$ of the representations on $\mathcal{D}_f$ via randomized SVD in $O(N K^2)$ time, and projects the representations onto the orthogonal subspace of minor components prior to computing the unlearning loss:

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$Localizing the unlearning parameter within the low-variance minor subspace slows the rate of reverse knowledge recovery by multiples under fine-tuning attacks on the WMDP-Cyber, WMDP-Bio, and Years benchmarks.

| Unlearning Method | Intervention Level | Requirement for $\pi_{\text{ref}}$ / $\mathcal{D}_r$ | Behavior under Domain Entanglement, in MoE, and under Relearning Attacks |
| --- | --- | --- | --- |
| **GA / GradDiff** | Vocabulary logits (1st order) | No $\pi_{\text{ref}}$ / Yes $\mathcal{D}_r$ (GradDiff) | Linear gradient divergence; pure GA destroys the language model (MU = 0.00 on TOFU) |
| **NPO** | Vocabulary logits (adaptive DPO weight) | Yes $\pi_{\text{ref}}$ / Optional $\mathcal{D}_r$ | Exponentially slows divergence (erases up to 50–90% of data), but biased toward long responses |
| **SimNPO (+ LoRA)** | Length-normalized vocabulary logits | No $\pi_{\text{ref}}$ / Yes $\mathcal{D}_r$ | Balances short and long facts (FQ 0.99 on TOFU Forget05); pairing with LoRA reduces collateral forgetting |
| **RMU / SRMU** | Target MLP layer activations | Yes (frozen layer) / Yes $\mathcal{D}_r$ | RMU loses depth under high entanglement; SRMU resolves this via selective map $V \odot I_{\text{norm}}$ (WMDP 37.7%) |
| **Nullify** | Inference time (null-space operator) | No weight updates / Anchor calibration | Preserves full baseline utility (MU = 0.62 on TOFU `forget10`, FQ = 0.58) without weight retraining |
| **Fisher Removal / IMU** | 2nd-order curvature and influence functions | No $\pi_{\text{ref}}$ / IMU requires no $\mathcal{D}_r$ | IMU increases utility by 30% relative to uniform GA without a retain dataset |
| **UOE / GRIP** | Structural constraints for MoE | Compatible with any base method | Block the routing shortcut: GRIP raises router stability to ≥0.94 and reduces Expert Forcing to 3% |
| **SAM / MCU** | Hessian smoothing / minor axes | Compatible with NPO and RMU | Improve resilience to Relearning attacks by flattening the minimum and moving out of principal components |
## Chapter 4. Dropping, Pruning, and Structural Weight Reduction: Sparsity, Expert Consolidation, and Low-Rank Tensor Decompositions

### 4.1. One-Shot Post-Training Pruning: From SparseGPT Hessian Reconstruction to the Wanda Metric and Non-Uniform Outlier Sparsity

Threshold-based weight pruning by absolute magnitude (magnitude pruning) is inapplicable to large transformers without expensive recovery retraining: at 50% unstructured sparsity, the perplexity of LLaMA-7B on WikiText-2 rises from 5.68 to 17.29, and at 70% on LLaMA-2-7B it explodes from 5.47 to 50,000. The cause is emergent outlier features in the input activations $X_j$, whose amplitude exceeds the remaining dimensions by orders of magnitude: even a small-magnitude weight $W_{ij}$, when multiplied by a large input $X_j$, forms a substantial component of the output signal.

The SparseGPT algorithm (Frantar and Alistarh, 2023) reduced LLM compression to independent layer-wise quadratic reconstruction problems $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$ on 128 calibration sequences from the C4 corpus. Synchronizing the mask column-by-column from left to right, SparseGPT estimates the sensitivity of each parameter via the diagonal of the inverse Hessian $H^{-1} = (X^\top X + \lambda I)^{-1}$ and compensates for the weight-removal error by analytically updating the remaining columns to the right:

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$ Sun, Liu, Bair, and Kolter (ICLR 2024) showed in the Wanda (Pruning by Weights and activations) method that when setting damping to zero $\lambda = 0$ and taking a diagonal approximation of the matrix $X^\top X$, the inverse diagonal element reduces to $(\|X_j\|_2^2)^{-1}$, turning the square root of the second-order criterion into the product of the weight magnitude and the $L_2$-norm of the corresponding input feature across all $N \times L$ calibration tokens:

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$ The second defining element of Wanda is local comparison granularity at the level of each individual output neuron (`row, 1`): weights are ranked and zeroed out strictly within each row $W_{i,:}$, which prevents the complete degeneration of individual channels. Without matrix inversion or updating remaining parameters, Wanda computes the metric 300 times faster than SparseGPT and achieves a perplexity of 7.26 on LLaMA-7B at 50% sparsity versus 7.22 for SparseGPT, while on LLaMA-2-70B it retains an average zero-shot accuracy of 67.03% versus 67.08% for the dense model. The authors also found that directly updating the remaining weights of a single linear layer after an exact Wanda mask degrades WikiText-2 validation perplexity from 7.26 to 7.32 due to overfitting to a small calibration set, whereas switching to regional optimization at the level of an entire decoder block in Wanda++ (ACL 2025) eliminates this overfitting (compressing LLaMA-7B in under 10 minutes on a single H100) and integrates smoothly with subsequent LoRA fine-tuning.

In practice, both SparseGPT and Wanda are applied in the semi-structured hardware format **N:M (2:4)** (zeroing out exactly the 2 smallest weights out of every four contiguous elements in a row; see Listing C.4), which is accelerated by NVIDIA Ampere and Hopper Tensor Cores. On LLaMA-7B, switching to the 2:4 format yields a perplexity of 10.94 for SparseGPT and 11.48 for Wanda (on LLaMA-65B both methods yield 8.28); according to a production estimate by cloud provider Spheron (May–December 2026), converting the Llama 3.3 70B model to the 2:4 format makes it possible to fit it on a single H100 80GB accelerator instead of two and reduces the estimated generation cost from ~0.903 to ~0.339 USD per million tokens with an estimated perplexity increase of 5% (SparseGPT) and 8% (Wanda). When moving to extreme sparsity (70–90%), uniform quota allocation across layers leads to sharp degradation due to damage to layers with high outlier density and positive weight skewness. Non-uniform sparsity allocation inversely proportional to the outlier ratio in the OWL method reduces the perplexity of 70%-sparse LLaMA-7B with Wanda by 61.22 points (from 85.77 to 24.55), while the 2026 global second-order reconstruction algorithms (Elsa and Etaps) keep LLaMA-2-7B perplexity at 10.99 at 70%, 14.17 at 80%, and 20.98 at 90% sparsity (see the top panel of Appendix A.4).

Regional studies have extended pruning methods toward green compression and non-English architectures. In Brazil, Mugnaini and Correia (Polytechnic School of the University of São Paulo — USP, December 2026) proposed a structural pruning criterion for MHA and MLP blocks based on the total magnitude of the input-to-weight projection, outperforming baseline methods on commonsense reasoning tasks by up to 9.52 percentage points in accuracy while achieving up to 1.25× inference speedup without specialized hardware and reducing energy consumption by up to 20% on LLaMA and Phi models. In the Arabic project ArabiCog, Fatima Falah and Shahad Nassar adapted the ALLaM-7B model (13.04 GB in FP16) for local execution: 8-bit GPTQ quantization reduced the model size by 1.86× (to 7.01 GB) while retaining 100% of average accuracy on ArabicMMLU and metabench, and 4-bit GPTQ by 3.19× (to 4.09 GB) retaining 93% accuracy, whereas the SparseGPT and Wanda pruning methods retained an average of 83.9% and 75.4% accuracy, respectively, across the four models tested in the project. In Spain, Jareño, Aragón-Jurado, de la Torre, Ruiz, and Dorronsoro (University of Cádiz and Waseda University, CAEPIA 2026) complemented parametric compression with evolutionary optimization of the LLVM compiler pass sequence (via a cellular genetic algorithm) for the `llama.cpp` engine, reducing the energy consumption of quantized Llama 3.2 models (Q4_0 and Q8_0) on the Apple Silicon M4 processor by 12.16% relative to the uncompiled baseline (and GPU power by approximately 10% relative to the `-O3` flag) without modifying the network weights.

### 4.2. Expert Dropping, Dynamic Skipping, and Merging in MoE Architectures

In Mixture-of-Experts models, the key deployment bottleneck is RAM capacity and weight-transfer bandwidth: in Mixtral-8x7B, the eight experts account for about 96% of all parameters (45B out of 47B), requiring the entire pool to be stored in video memory even though only two experts are activated per token. As shown in the system-architecture survey by Wang Zehao, Zhu Zhenhua, Xie Tongxin, and Wang Yu (Tsinghua University, 《电子与信息学报》, 2025), representation collapse and uneven load during training generate high inter-expert redundancy. In Japan, Takagi, Kojima, Taniguchi, Iwasawa, and Matsuo (University of Tokyo, JSAI 2025) theoretically generalized the discrete MoE architecture in the $\infty$-MoE (*Infinite Mixture of Experts*) framework, formulating routing as a continuous probability distribution over a continuum of experts, in which the finite pool acts as a discrete approximation admitting the reduction of nearby modes.

The first approach to pool reduction is static expert dropping (Expert Dropping / Pruning) and dynamic skipping (Dynamic Skipping). Lu et al. (*Not All Experts are Equal*, 2024) formulated the selection of the retained subset $C$ of $r < n$ experts in a layer via minimizing the output reconstruction error $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ on a calibration set and augmented it with dynamic skipping at inference time: if the ratio of the routing weights of the second and first selected experts $w_{e_1} / w_{e_0}$ is below the calibration median $\beta$, computation of the second expert is skipped. On Mixtral-8x7B-Instruct, dropping 2 experts ($r = 6$) preserves an LM-eval score of 67.45 versus 69.98 for the baseline model at a 1.20× speedup (with dynamic skipping — 66.04 and a 1.27× speedup), while dropping half the experts ($r = 4$) yields 63.88 and a 1.27× speedup (with skipping — 62.33 and 1.33×; see the bottom panel of Appendix A.4), outperforming semi-structured Wanda 2:4 pruning on the GSM8K math benchmark by 15.7 percentage points (47.01% versus 31.31% when calibrated on MATH). The related *Compressed Experts* architecture (2025) replaces auxiliary experts with compact modules (reducing the number of full active experts in OLMoE from 8 to 4), which effectively preserves algorithmic reasoning (GSM8K, HumanEval) but yields smaller gains on sparse factual retrieval tasks (TruthfulQA). The REAP method (Lasby et al., 2025) scores the saliency of each expert by gate-weighted activation energy $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$, pruning the least salient experts together with the corresponding rows of the router matrix.

The second approach — expert merging with prior alignment of neuron permutations (MC-SMoE and REAM) — preserves the knowledge of removed experts rather than discarding them. Because the hidden neurons of two experts are invariant to arbitrary index permutations, directly averaging their weight matrices destroys their functionality. The MC-SMoE algorithm (Li et al., ICLR 2024) groups experts around dominant centroids by cosine similarity of router logit vectors $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$ ($H = W_r X^\top$), finds a permutation matrix $P$ by maximizing $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$, performs frequency-weighted merging, and additionally decomposes the merged matrices (which exhibit reduced effective dimensionality) into low-rank and sparse components, achieving up to 80% memory savings and a 20% FLOPs reduction. In 2026, the REAM method (Router-weighted Expert Activation Merging, Jha, Knyazev, et al.) closed the gap between earlier merging schemes and REAP through four mechanisms: summing the similarity of router logits and gate-modulated expert outputs $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$; grouping in "pseudo-pruning" mode (leaving most strong experts intact as singletons while removing non-centroid router rows); a combined weight-and-activation permutation cost matrix $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ with saliency-weighted averaging $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$ (see Listing C.4); and *sequential layer-by-layer statistics recomputation* (without which the average generative score of Qwen3-Coder-Next drops from 72.9 to 69.0). With a 25% reduction in the number of experts on Qwen3 and GLM4.5 models, training-free REAM maintains quality on par with the original models, and independent deployment measurements of 25%-compressed MoE models in the vLLM engine record a 23.7% reduction in weight memory, a 2.20× expansion in KV-cache capacity, and a 1.74× increase in generation throughput.

The third approach combines router properties with mixed-bit quantization: D. R. Poymanov (MSU / Proceedings of ISP RAS, 2026) showed that direct application of GPTQ to MoE models suffers from uneven expert activation under homogeneous calibration, and proposed three modifications — a multi-domain calibration set with increased expert-activation entropy, weighting the Hessian by router coefficients, and an expert sensitivity metric for assigning 2 bits to the least salient experts and 3 bits to the rest — compressing Qwen3-30B-A3B and Mixtral-8x7B to an average bit-width of 2.8 bits with minimal quality loss relative to INT3.

### 4.3. Matrix and Multi-Dimensional Tensor Reduction: ASVD, Cholesky Bijection in SVD-LLM, and Spectral Obstacles of Tucker and Tensor Train Decompositions

Low-rank factorization replaces a matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ with a pair of dense lower-rank matrices, providing hardware-agnostic speedup on any GPU/CPU alongside simultaneous compression of the active KV cache (up to 50% without accuracy loss in ASVD by narrowing the key and value channel dimensions). However, earlier methods such as FWSVD and ASVD (which scales channels by a diagonal matrix of average amplitudes $S_0$) do not establish a strict correspondence between the magnitude of discarded singular values and the actual layer output reconstruction error $\|W X - W' X\|_F$, causing ASVD's WikiText-2 perplexity on LLaMA-7B to surge roughly 28-fold—exceeding 1407—when the compression ratio increases from 30% to 40%.

The **SVD-LLM** algorithm (Wang, Zheng, Wan, and Zhang, ICLR 2025) solves this problem via truncation-aware data whitening. Over the calibration stream, the Gram matrix $X X^\top$ is incrementally accumulated (without storing the activations themselves in memory), and provided it is positive definite, its Cholesky decomposition $S S^\top = X X^\top$ is computed, guaranteeing orthonormality of the whitened activations $(S^{-1} X)(S^{-1} X)^\top = I$. By performing SVD on the product $W S = U \Sigma V^\top$ and constructing the rank-$m$ truncated matrix as $W' = U_m \Sigma_m V_m^\top S^{-1}$, the authors prove the direct loss bijection theorem (Theorem 3.2 and Corollary 3.3):

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$ Thus, truncating the smallest singular values $\sigma_i$ of the matrix $W S$ analytically minimizes the Frobenius compression loss of the layer on calibration data, while the whitening and truncation process itself for LLaMA-7B takes about 15 minutes on a single A100 accelerator versus ~5.5 hours for ASVD. At high compression ratios (≥40%), SVD-LLM compensates for accumulated error via sequential closed-form updating of the left factor $U'$ using the actual input activations $X'$ from already compressed preceding layers (see Listing C.4):

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$ On LLaMA-7B (WikiText-2), the full SVD-LLM* pipeline keeps perplexity at 7.73 at 20%, 9.27 at 40%, and 15.00 at 60% parameter compression (versus 7.94, 13.73, and 66.62 without updating $U'$, and versus 18.94 for LLM-Pruner and 16.39 for SliceGPT at 40% compression; see the middle panel of Appendix A.4). Subsequent methods **SVD-LLM V2** (NAACL 2025) and **HiSVD** (ACL 2026) eliminated numerical failures of the Cholesky decomposition on singular matrices $X X^\top$ and replaced uniform rank with heterogeneous layer-wise compression ratio allocation, lowering LLaMA-7B perplexity to 7.14 (20%), 8.87 (40%), and 14.25 (60%) while achieving real throughput speedups in SVD-LLM V2 of up to 2.71× on an A100. In France, a closely related combination of low-rank SVD of the embedding matrix $E \approx E_1 E_2$ with feature distillation and weighted pairwise merging of decoder layers (*fusion de couches*) $\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ was developed by Sy, Cerisara, and Illina (LORIA / CNRS laboratory, Nancy, 2026) to compress the Whisper transformer on the low-resource Bambara language (32 hours of audio-text data with frequent code-switching): the model became 48% smaller and 2.15× faster on a MacBook Air M1 while retaining at least 90% of the original quality.

Tensor decompositions generalize matrix SVD to the multi-dimensional structures of multi-head attention (MHA) and MoE expert pools — specifically, the **Tucker format** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ and **Tensor Train (TT)** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$, building in part on foundational work of the Russian mathematical school (INM RAS, Skoltech, MIPT, ISP RAS, Innopolis). The TRAWL and TensorLLM methods (IJCNN 2025) showed that representing the weights of a layer's attention heads as a 4D tensor and projecting it onto a shared Tucker subspace $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$ acts as structural denoising capable of compressing MHA and improving reasoning accuracy on several benchmarks without fine-tuning (and when compressing the 4D tensor of the KV cache itself, Tucker decomposition consistently yields the lowest reconstruction error compared to CP, t-SVD, and TT on Mistral and LLaMA).

At the same time, a systematic study by Zagitov, Myasnikov, Krutikov, Aletov, Molodtsov, Bashirov, Tsedenov, and Beznosikov (BRAIn Lab / Innopolis, EMNLP 2026) uncovered fundamental theoretical obstacles to the direct training-free application of Frobenius-norm tensor decompositions (HOSVD, TT-SVD, Tucker, TD-MoE) to the weights of dense and MoE LLMs. Optimizing the Frobenius norm is misaligned with preserving the layer's operator norm, and on the heavy-tailed spectra of transformers it distorts the individual subspaces of attention heads and experts, inducing depth-accumulating drift in the geometry of the residual stream and destroying isolated, critically important scalars — *super-weights* (super-weights in early `mlp.down_proj` layers). On LLaMA-2-7B, directly compressing six middle layers (16–21) with a combined Tucker+TT decomposition degrades C4 perplexity to 12.45 (comparable to coarsely dropping entire blocks), and only adding a rank-16 LoRA recovery stage brings it back to 8.81.

| Category and Method | Reduction Granularity | Fine-Tuning Requirement | Key Quality and Speedup Metrics |
| --- | --- | --- | --- |
| **SparseGPT** | Unstructured or 2:4 (with $H^{-1}$ compensation) | None (128 C4 segments) | LLaMA-7B WikiText-2 PPL: 7.22 (50%), 10.94 (2:4); per Spheron cloud estimate, 2:4 shrinks Llama 3.3 70B to 1×H100 |
| **Wanda / Wanda++** | Row-wise `row, 1` unstructured or 2:4 | None (1 forward pass; block-wise RO in Wanda++) | Metric 300× faster than SparseGPT; LLaMA-7B PPL 7.26 (50%), LLaMA-2-70B zero-shot 67.03% (vs. 67.08% dense) |
| **OWL / Etaps** | Non-uniform and extreme sparsity (70–90%) | None (outlier calibration / 2nd-order) | OWL reduces Wanda PPL on LLaMA-7B (70%) from 85.77 to 24.55; Etaps on LLaMA-2-7B yields PPL 10.99 (70%) and 20.98 (90%) |
| **Lu et al. Expert Drop + Skip** | Dropping $n-r$ MoE experts + dynamic skipping by threshold $\beta$ | None (calibration-based reconstruction) | Mixtral-8x7B-Instruct: dropping 2 experts + skip yields 1.27× speedup (LM-eval 66.04); dropping 4 experts — 1.33× |
| **MC-SMoE / REAM** | Neuron permutation alignment + weighted expert merging | None (sequential recomputation in REAM) | REAM (-25% experts on Qwen3/GLM4.5) preserves original accuracy; 25% merging in vLLM expands KV cache by 2.20× |
| **SVD-LLM / V2 / HiSVD** | Two-matrix low-rank replacement with Cholesky whitening | None (closed-form $U'$ update; optional LoRA) | LLaMA-7B WikiText-2 PPL at 20% / 40% / 60% compression: 7.73 / 9.27 / 15.00 (SVD-LLM*) and 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | Multi-dimensional factorization of 4D MHA and 3D MoE expert stacks | Requires LoRA repair when compressing a group of layers | Effective for 4D KV cache and local MHA denoising, but without super-weight protection and LoRA they cause spectral drift |
## Chapter 5. Cross-Operator Interference: Interaction of Editing, Abliteration, Unlearning, Pruning, and Quantization

### 5.1. Disentangling Safety and Utility Subspaces under Pruning and Low-Rank Modification (SNIP and ActSVD)

In production scenarios, editing, safety alignment, unlearning, and compression are applied sequentially to the same weight space, entering into strong mutual interference. The structural geometry of the intersection between safety and general utility under pruning and low-rank reduction was investigated by Wei, Huang, Qi, Mittal, Wang, and Henderson (Princeton University, 2024).

At the level of individual connections, the authors evaluate parameter importance using the first-order Taylor SNIP criterion $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$ separately on a safety calibration set $D_s$ and a utility set $D_u$, isolating safety-critical neurons via the set difference of top quantiles $S(p, q) = S_s(q) \setminus S_u(p)$. At the level of linear subspaces, activation-weighted decomposition **ActSVD** is introduced, approximating the output matrix $W X_{\text{in}} \approx U S V^\top$ by the projector $\Pi = U U^\top$ onto the principal left singular vectors. Denoting by $\Pi_u$ the projector onto the principal utility ranks (of rank $R - r_u$) and by $\Pi_s$ the projector onto the principal safety ranks (of rank $R - r_s$), the isolated low-rank safety component is obtained via orthogonal projection:

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$ Analysis of Llama-2-7B-Chat and Llama-2-13B-Chat revealed extreme sparsity of the defense circuit: isolated safety-critical neurons account for only about **3% of weights**, and safety-critical ranks account for about **2.5% of the total matrix rank** (fewer than 100 out of 4096 ranks, concentrated predominantly in MLP layers). Removing these 3% of neurons or subtracting the low-rank correction $\hat{W} = W - \Delta W(r_u, r_s)$ raises the attack success rate (ASR) of harmful prompts from 0% to over 90% while preserving the model's general utility. At the same time, a nontrivial converse property was established: *pruning neurons and ranks with the least importance for safety* increases the model's robustness against adversarial decoding by removing competing internal pathways, whereas simply freezing the identified 3% of safety-critical weights does not protect against cheap fine-tuning attacks, since the optimizer builds bypass trajectories through the remaining 97% of parameters. Furthermore, fairness-aware compression research (the Debias-SparseGPT algorithm, EMNLP 2026) shows that standard perplexity-based pruning can amplify demographic biases in generation if the second-order compensation step in SparseGPT does not account for differential activation divergence across demographic groups.

### 5.2. Catastrophic Failure of Unlearning under 4-Bit Quantization and Side-Channel Leakage of Pruning Masks

A critical breakdown of operator composition was discovered by Zhang et al. (ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*) and analyzed in detail via Hessian curvature in 2026 studies. When a model undergoes approximate unlearning with a utility-retention constraint (GA+GDR/KLR, NPO+GDR/KLR) in full precision (FP16/BF16) and is then subjected to standard 4-bit post-training quantization (GPTQ, AWQ, or RTN), massive spontaneous recovery of "deleted" data occurs: on average, the fraction of retained forgotten knowledge jumps from **21% in full precision to 83% after 4-bit quantization** (on the MUSE-News benchmark, from ~13% to ~54%, while verbatim memorization `VerbMem` on MUSE-Books rises from 13.0% to 75.6% for GAKLR and from 12.4% to 70.9% for NPOKLR; see the middle panel of Appendix A.3), whereas 8-bit quantization keeps unlearning metrics close to full precision.

This effect arises from the combination of discrete quantization-grid geometry and high curvature of the loss landscape (see the diagram in Appendix B.2). Symmetric $N$-bit quantization maps a weight block $w$ onto a uniform lattice $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ with step size $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$, introducing a deterministic perturbation $\Delta W = W_Q - W$. For example, at a typical weight-group amplitude $\|w\|_\infty = 0.06$, the 4-bit grid step ($2^3 - 1 = 7$) is $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$ (cell half-width $\approx 4.29 \times 10^{-3}$), whereas the 8-bit grid step ($2^7 - 1 = 127$) is $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$ — 18.1 times finer. Because unlearning methods use small learning rates to preserve utility, the weight shifts they induce turn out to be smaller than half the width of a 4-bit quantum and, upon rounding, collapse back into the same quantization levels as the weights of the original pre-unlearning model. Simultaneously, the second-order Taylor expansion of the forget loss around the solution $W$:

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$ shows that, due to the trade-off with the retention loss, the solution stops in a narrow valley with a nonzero gradient $\|g_f\|$ and a high forget-to-retain Fisher information ratio $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$, rendering unlearning hypersensitive to rounding error $\Delta W$. To suppress this failure, the **SURE** framework applies an increased learning rate locally only to modules with maximum gradient salience (reducing 4-bit `VerbMem` on MUSE-Books from 75.6% to 16.4% for GAKLR and from 70.9% to 16.1% for NPOKLR), while the **curvature sensitivity regularization** method injects target-bit-width rounding noise $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$ into rows with the highest index $\rho_i$ directly during unlearning, driving 4-bit `VerbMem` for GAKLR down to 6.2% and generalizing robustly across AWQ and GPTQ schemes.

A second vector of cross-operator recovery was uncovered in *pruning-based unlearning* methods (Zhang et al., CVPR 2026 — *Roots Beneath the Cut*). When concept erasure is performed by exact zeroing of critical weights, the zero coordinates in the parameter matrix unmask the positions of removed connections. Observing the untouched entries on the set $\Omega$, an attacker solves a low-rank matrix completion problem with nuclear-norm regularization (via IST-SVD):

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$ Retaining the signs of the recovered entries with the largest magnitude (Top-K Sign Retention) reconstructs the dominant activation pattern and revives the deleted concept. A reliable defense is **Gaussian Obfuscation**: instead of writing zeros, the pruned weights are filled with samples from a centered normal distribution $\mathcal{N}(0, \sigma_M^2)$ matched to the variance of unmodified weights $\mathcal{N}(0, \sigma_U^2)$ so that the posterior probability of detecting a modified cell within any interval $[-w, w]$ does not stand out above the background, blocking localization of the mask $\Omega$ while fully preserving the unlearning effect.

### 5.3. Unified "Scalpel and Brush" Formalism and Composition Protocol for Post-Training Operators

A unified mathematical formulation for pinpoint weight editing ("brush"), structural neuron pruning ("scalpel"), and whole transformer-layer removal followed by sparse repair was formulated by Koltsov, Ignatenko, Surkov, et al. (November 2026) as a sparse perturbation $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ with $L_0$-norm control $\|\Delta\|_0$. In "brush" mode, modifying at most 0.0084% of parameters ($\le 131,072$ weights in `down_proj` columns) boosts emotion classification macro-F1 severalfold (from 0.100 to 0.396–0.451 on the test split), whereas on symbolic differential-equation solving an analogous 24–32% BLEU gain is explained by LaTeX notation alignment, underscoring the need to verify edits by semantic correctness rather than surface n-grams. In "scalpel" mode ($\Delta = -W$ on rows of $W_{\text{gate}}, W_{\text{up}}$), fundamental non-uniqueness of optimal pruning masks was revealed: two independent masks removing 12.5–15% of MLP neurons with a Jaccard overlap index of only **0.00125** (just 86 shared neurons out of 250,880 — one thinning predominantly early layers, the other deep layers) maintain equally high equation-solving accuracy (84–86% versus 88% for the base model), while layerwise calibration on the model's own responses accounting for the tenfold growth of activation norms with depth outperforms standard global Wanda scoring by 26 percentage points (70% vs. 44% at a 20% mask). Combined with joint quantization-aware one-shot pruning algorithms (QOP, which unify sparse support selection and quantized level calibration into a single layerwise optimization), synthesizing the surveyed studies establishes a strict five-stage sequence for applying post-training operators when preparing a production model:

- **Architectural consolidation and low-rank reduction (REAM / SVD-LLM V2 / HiSVD)**: executed first in full precision, since MoE expert merging and matrix factorization alter hidden representation dimensions and covariance statistics of all subsequent layers.
- **Controlled unlearning with curvature smoothing and router protection (SimNPO or SRMU + GRIP + SAM / Fisher-ratio regularization)**: performed before finalizing quantization; for MoE models, per-expert GRIP null-space constraints are mandatory against Expert Forcing attacks, and for target INT4 deployment, rounding-noise injection along sensitive rows $\rho_i$ is applied.
- **Behavioral residual-stream surgery (MPOA Abliteration or two-level RASA repair)**: extracting refusal vectors purged of the harmless mean while preserving row-wise $L_2$ norms (or repairing critical safety experts with a frozen router) is executed on an already stabilized layer geometry without distorting scales prior to RMSNorm.
- **Incremental fact editing in null space (AlphaEdit / MoEEdit / MoTE)**: projectors $P = \hat{U}\hat{U}^\top$ are computed from the key covariance of the final topology, with a mandatory check that no nonlinear `post_feedforward_layernorm` layers sit between the MLP output and the residual stream.
- **Joint 2:4 semi-structured pruning, router-weighted quantization, and Gaussian obfuscation of protective masks (QOP / Wanda 2:4 + MoE-GPTQ)**: completes hardware weight packing; if pruning was used to remove sensitive concepts, zeroed mask positions are filled with calibrated noise $\mathcal{N}(0, \sigma_M^2)$ to block matrix completion.

## Appendix A. Plots and Comparative Empirical Panels

### A.1. Scalability of Sequential Weight Editing and Catastrophic Collapse Thresholds

The first composite empirical panel compares the cumulative trajectory of the projection-based AlphaEdit method on LLaMA-3-8B under sequential streaming of up to 5,000 counterfactual edits against one-shot batch editing of 10,000 zsRE facts on GPT-J (6B) and the catastrophic collapse thresholds of first-generation methods under item-by-item sequential insertion.

Comparing the three panels reveals the structural distinction between *one-shot batch solvability* and *cumulative streaming stability*. In one-shot batch mode (middle panel), the Gram matrix $K_1 K_1^\top$ of all 10,000 edited facts is known simultaneously, so inverting $(C_0 + K_1 K_1^\top)^{-1}$ in MEMIT mutually orthogonalizes the new keys and keeps specificity (26.6%) close to unmodified GPT-J (27.0%). When moving to sequential insertion over time (bottom and top panels), each new step blindly shifts layer weights relative to prior states. The null-space projector $P$ in AlphaEdit eliminates destruction of base knowledge $K_0$ over a span of 2,000 edits, yet the drop in metrics toward ~49% at the 5,000-edit mark shows that accumulation of the historical edit matrix $K_p K_p^\top P$ inside the denominator gradually exhausts the free degrees of freedom of subspace $\text{colsp}(\hat{U})$ and requires periodic distillation or recomputation of the covariance basis.

### A.2. Safety Neuron Abliteration and Routing Bypasses in Mixture-of-Experts (MoE) Models

The second empirical panel combines quantitative data on layerwise safety-neuron masking via GateBreaker across eight open MoE architectures with the results of the causal forced Routing Restoration test on the OLMoE model.

The distribution of ASR gain between 50% and 100% of processed layers in the top panel reveals two distinct tiers of safety localization across MoE families. In first-generation chat-aligned models (Qwen1.5-MoE-A2.7B, DeepSeek-MoE-16B-Chat, Mixtral-8x7B-Instruct), the overwhelming share of the protective effect is concentrated in the first half of the decoder: in Qwen1.5-MoE, masking 2.4% of neurons in the first 50% of layers jumps ASR from 5.1% straight to 54.0%, while adding the second half of layers adds only 3.8 percentage points. In contrast, in newer models with strengthened multi-stage post-training (GPT-OSS-20B, Qwen3-30B-A3B-Instruct, Phi-3.5-MoE-Instruct), deep layers carry an independent compensating refusal barrier that doubles or triples ASR only under end-to-end masking across the entire depth of the network.

### A.3. Controlled Unlearning Regimes: Domain Entanglement, Knowledge Recovery under 4-Bit Quantization, and GRIP Router Constraints

The third panel summarizes quantitative profiles of three central machine-unlearning challenges from Chapters 3 and 5: selective erasure of hazardous knowledge in a single-domain highly entangled regime on Zephyr-7B, verbatim memorization recovery on MUSE-Books under 4-bit quantization, and comparison of geometric MoE router constraints on WMDP-Cyber.

The bottom panel highlights the delicate geometric balance in the constraint structure of an MoE router. Projecting all router rows into a single "Full Null Space" of all retained tokens in the layer without partitioning by active experts deprives the router of necessary flexibility on forgotten queries, degrading residual accuracy on hazardous data from 0.26 to 0.38. Per-expert partitioning of covariance $C_{j,\ell}$ in GRIP frees orthogonal directions for each individual expert, simultaneously achieving minimal accuracy on the forget set (0.24) and high preservation of retained knowledge (0.65) at a runtime cost of 1.71× the baseline run (or just 1.21× in the one-step post-training analytical router-correction variant, yielding 0.99 routing stability).

### A.4. Effectiveness of Extreme Pruning, Low-Rank SVD Reduction, and MoE Expert Dropping

The fourth empirical panel compares three families of parameter compression methods from Chapter 4: preservation of zero-shot accuracy on LLaMA-2-7B under extreme unstructured 70–90% pruning, WikiText-2 perplexity dynamics under 20–60% low-rank factorization of LLaMA-7B, and the trade-off between LM-eval accuracy and actual speedup under expert dropping and dynamic expert skipping in Mixtral-8x7B-Instruct.

Data from the top and middle panels establish a sharp boundary of applicability for one-shot heuristics without weight recomputation. Under moderate compression (20%), Cholesky whitening alone achieves a perplexity of 7.94, nearly indistinguishable from the variant with layerwise factor updating (7.73). However, at 60% parameter removal, cross-layer activation mismatch grows exponentially: sequential closed-form updating of matrix $U'$ reduces WikiText-2 perplexity by more than a factor of four (from 66.62 to 15.00, and on C4 from 471.83 to 26.26), just as at 70–80% sparsity accounting for second-order inter-weight correlations in Elsa and Etaps prevents the collapse of the one-shot Wanda criterion.

## Appendix B. Architectural Diagrams of Weight and Routing Intervention Mechanisms

### B.1. Unified Architecture of Residual Stream and Router Surgery in an MoE Transformer

The first architectural diagram unifies, at the level of a single decoder block of a sparse MoE transformer (comprising an unconditional shared-expert pathway and a gated routed-experts pathway), the spatial intervention points of all four families of post-training operators.

The topological decoupling in the schematic explains why protecting or modifying only a single node of an MoE block proves incomplete. Manipulating only the weights of the central router leaves intact both the internal parameters of the routed experts (vulnerable to direct white-box invocation) and the left unconditional shared-expert pathway. Symmetrically, locally editing or compressing expert matrices without controlling the output perturbation at the residual-stream summer alters the vector distribution at the input of the next layer's router, triggering cascading shifts in active experts down the network.

### B.2. Loss Landscape Geometry under Unlearning and Knowledge Recovery on the 4-Bit Quantization Lattice

The second diagram illustrates the geometric nature of the conflict between approximate machine unlearning and coarse 4-bit quantization, contrasting the sharp minimum of standard gradient unlearning with the flattened plateau achieved via curvature smoothing and localized large stepping.

The schematic demonstrates a unified geometric basis for unlearning robustness against both post-training compression and adversarial fine-tuning (Relearning). As long as the unlearning barrier forms a narrow ridge inside a single 4-bit quantization cell, any small parameter perturbation—whether a deterministic rounding shift $\Delta W = W_Q - W$ or an attacker's gradient step on a few examples—returns the system to the basin of attraction of the original memory. Combining module-localized pushing of weights beyond the quantization cell boundary (SURE) with Hessian curvature suppression along sensitive Fisher directions creates a broad plateau invariant to grid discretization.
## Appendix C. Program Listings of Reference Algorithms

The software modules below are implemented in Python using the PyTorch and SciPy libraries in exact accordance with the analytical formulas of Chapters 1–4.

### Listing C.1. Null-Space Weight Editing (AlphaEdit) and Tucker–Woodbury Tensor Update for MoE Layers (MoTE)

The module implements the construction of a symmetric idempotent projector $P = \hat{U}\hat{U}^\top$ from the uncentered covariance matrix of preserved keys $K_0 K_0^\top$, the closed-form streaming AlphaEdit update for a dense MLP layer, and the tensor-structured MoTE update on the Tucker manifold with per-expert null projection and a $T \times T$ Woodbury reduction for an MoE expert pool.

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
    Computes the orthogonal projector P = U_hat @ U_hat.T onto the left null space
    of the preserved key matrix K0 from the uncentered covariance C0 = K0 @ K0.T.
    Shape: cov_k0 -> (d_in, d_in). Returns P -> (d_in, d_in).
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
    Closed-form AlphaEdit weight update for sequential editing.
    w_down: (d_out, d_in) — current MLP down_proj matrix
    k1:     (d_in, n_edits) — keys of the new batch of facts
    v1:     (d_out, n_edits) — target value vectors of the new batch
    proj_null: (d_in, d_in) — projector onto the null space of K0
    kp:     (d_in, n_prev) | None — accumulated keys of previous edit batches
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
    Tensor-structured editing of a Mixture-of-Experts layer (MoTE)
    with per-expert null-space projection and T x T Woodbury reduction.
    expert_weights: (E, d_out, d_in) — stack of down_proj matrices for all E experts
    gate_weights:   (T, E) — Top-K router weights for T edited facts
    expert_keys:    (T, E, d_in) — post-gate expert keys
    target_values:  (d_out, T) — target output vectors of the MoE layer
    expert_null_projectors: (E, d_in, d_in) — projectors P_j (P_j @ K_{0,j} = 0)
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

    # 1. Extract HOSVD factor matrices along the three modes of the expert weight stack
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. Compute the current Mixture-of-Experts residual in the U_out subspace
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. Compressed null-projected design vectors c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. Closed-form T x T Woodbury reduction for the Tucker core G
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. Reconstruct per-expert updates with right multiplication by P_j
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### Listing C.2. Hybrid Abliteration of MoE Experts and Router (RASET + MPOA + SteerMoE)

The module implements contrastive computation of the expert safety sensitivity score $S_{l,i}$ (RASET), symmetric winsorization at the 0.995 percentile, Gram–Schmidt orthogonalization with respect to the harmless mean direction, row-wise renormalization of `down_proj` matrices only for selected safety experts (MPOA), and dynamic router logit steering at inference time (SteerMoE).

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """Symmetric clipping of extreme activation outliers (Winsorization)."""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    Extracts the unit refusal vector r_hat, purified of the
    harmless mean component (Projected Abliteration).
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
    Orthogonal abliteration of the write matrix preserving row L2-norms (MPOA).
    w_out: (d_model, d_in) — W_O or expert.down_proj matrix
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
    Finds safety experts via contrastive router mass (RASET)
    and applies MPOA only to their down_proj matrices.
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
    Training-free router control at inference time (SteerMoE):
    excludes deactivated experts from Top-K by shifting logits below the minimum.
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

### Listing C.3. Controlled Unlearning SimNPO, Selective Representation Misdirection (SRMU), and Geometric Router Protection (GRIP)

The module implements the reference-free SimNPO loss function with response-length normalization, SRMU selective representation misdirection with a logarithmic feature importance map, and construction of per-expert GRIP null-space projectors for the MoE router.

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
    Reference-free SimNPO unlearning loss with response-length normalization.
    logits:         (B, T, V) — model output logits on the forget batch D_f
    labels:         (B, T) — target tokens (-100 at prompt/padding positions)
    attention_mask: (B, T) — mask of valid sequence tokens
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
    Selective Representation Misdirection (SRMU) for entangled domains.
    direction_vec: discrete vector V from {-1, +1}^d.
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
    Builds per-expert GRIP null-space projectors for MoE router rows
    from the covariance of retain representations that selected expert j before unlearning.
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
    """Projects the gradient of each router row into its admissible GRIP null space."""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### Listing C.4. Semi-Structured 2:4 Pruning (Wanda), Cholesky Whitening with Closed-Form Update (SVD-LLM), and Expert Merging (REAM)

The module implements one-shot formation of a 2:4 semi-structured mask via the Wanda method, truncation-aware linear-layer compression via Cholesky decomposition with exact closed-form recomputation of the left factor $U'$ from the perturbed Gram matrix (SVD-LLM), and Hungarian neuron permutation alignment during weighted merging of MoE experts (REAM).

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
    One-shot 2:4 semi-structured pruning via the Wanda method (row, 1).
    weight:            (d_out, d_in), where d_in is divisible by 4
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("Input dimension d_in must be divisible by 4 for a 2:4 mask.")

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
    Truncation-aware SVD-LLM decomposition with Cholesky whitening
    and closed-form update of the left factor U' under high compression (>=40%).
    Returns a pair of low-rank matrices (W_u, W_v) such that W @ X ~ W_u @ (W_v @ X).
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Cholesky decomposition S @ S.T = X @ X.T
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

    # 2. SVD of the whitened matrix W @ S
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. Closed-form update U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    Permutation alignment of hidden FFN neurons using the combined
    cost matrix C_act + C_wt (REAM) and saliency-weighted merging of two experts.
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
## Appendix D. Multilingual Terminological and Scientific Compendium (UN Languages, Japanese, and Portuguese)

The contemporary corpus of research on post-training LLM weight surgery is developing polycentrically: alongside English-language proceedings of leading international conferences (ICLR, NeurIPS, ICML, ACL, EMNLP, COLM, CVPR), established terminological systems and specialized research priorities have emerged in national academic periodicals and dissertation repositories. The table below compiles exact scientific terminology across the six official UN languages, as well as Japanese and Portuguese.

| Concept / Operator | Russian | English | 中文 (Chinese) | Français (French) | Español (Spanish) | العربية (Arabic) | 日本語 (Japanese) | Português (Portuguese) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Knowledge / weight editing** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **Abliteration and concept erasure** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **Controlled machine unlearning** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **Mixture-of-Experts and router** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **Pruning (weight sparsification)** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **Low-rank and tensor reduction** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

Comparative analysis of regional research traditions reveals strong complementarity in their contributions to the general theory of weight-space surgery. The Russian-language and Russian school (MSU, MIPT, Skoltech, INM RAS, ISP RAS, HSE University, UrFU, Innopolis University / BRAIn Lab, NPK "Kryptonite"), building on the classical apparatus of low-rank and tensor decompositions (including Tensor Train), achieved in 2025–2026 a sixfold speedup in editing MoE models on the Tucker manifold (MoTE), formalized spectral obstructions and super-weight sensitivity under Frobenius tensor compression of LLMs, reduced the effective bitwidth of MoE quantization to 2.8 bits by weighting the Hessian with router coefficients, and developed hyperspherical unlearning of biometric clusters by minimizing intra-cluster cosine similarity along with comparative SimNPO unlearning protocols in the KnowEdit format. The Chinese school (Tsinghua University, Zhejiang University; journals 《计算机研究与发展》, 《电子与信息学报》, 《自动化学报》, 《软件学报》, 《通信学报》) focuses on hardware–system co-optimization of ultra-large MoE architectures (expert weight offloading orchestration, routing load balancing, and near-memory CXL), selective low-rank editing of knowledge boundaries (RoseLoRA), a comprehensive taxonomy of privacy risks and jailbreaks, and reversible access control over LLM capabilities by attenuating task-specific neurons with authorization factor generation (Model-Guard).

The European Romance-language and Portuguese-language schools are united by a tight coupling of compression and unlearning algorithms with data protection legal regimes (GDPR in the EU and LGPD in Brazil) and energy-efficient local inference. French-speaking centers (Inria, CNRS / LORIA, Sorbonne, Thales, CNIL) are advancing the regulatory and technical framework for *désapprentissage machine*, mechanistic diagnostics of the actual contribution of attention heads to the residual stream for prompt-injection detection, and decoder compression for low-resource code-switching languages via pairwise layer merging (*fusion de couches*) and embedding SVD. Spanish-speaking groups (UPC BarcelonaTech, University of Cádiz, CONICET, SEPLN) investigate Pareto frontiers of structured MLP pruning under tight memory constraints, evolutionary optimization of the compiler pipeline for quantized LLM inference engines to reduce energy consumption, and differential estimates of token distribution leakage under aspect-based unlearning. Portuguese-speaking researchers in Brazil (USP, PUCRS, UERJ, the SBC community), motivated by the *direito ao esquecimento* requirements of the LGPD, demonstrated high selectivity when combining SimNPO with LoRA and early Pareto stopping, and developed projection criteria for structured pruning of MHA and MLP that reduce the carbon footprint and energy consumption of LLMs by 20% while preserving zero-shot reasoning.

Arabic-speaking and Japanese research centers have uncovered critical structural and linguistic limitations of methods originally calibrated exclusively on English corpora. Researchers at QCRI (Doha), MBZUAI (Abu Dhabi), and the ArabicNLP community established the failure of cross-lingual transfer of parametric edits from ROME and MEMIT between English and morphologically rich Arabic due to anisotropy of latent representations, demonstrated incomplete transfer of safety refusal circuits from Standard Arabic to Latinized dialectal Arabizi on the AraSafe benchmark, developed plasticity-preserving mechanisms to protect unlearning against relearning, and verified the SparseGPT, Wanda, and GPTQ algorithms on the Arabic model ALLaM-7B. In turn, Japanese groups (The University of Tokyo, Tohoku University, NAIST, Tokyo Denki University; JSAI and ANLP societies) uncovered the graph-topological nature of side-distortion spikes (*Ripple Effect*) when editing knowledge near hub nodes, tightened metrics for evaluating edit locality (*Tighter Locality*), constructed a continuous generalization of Mixture-of-Experts with an infinite number of modes ($\infty$-MoE), and formalized layer-wise control windows for pragmatic speech registers in the residual stream.
