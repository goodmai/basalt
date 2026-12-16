# 3D Visualization and Projections of Weight Spaces and Mixture-of-Experts (MoE) Architectures in Artificial Intelligence: A Multilingual Scientific Monograph (2000–2027)

This monograph systematizes mathematical methods, 3D reconstruction algorithms, low-dimensional projections, and software tools for visualizing neural network weight spaces and dynamic routing in Mixture-of-Experts (MoE) architectures over the period 2000–2027. The study synthesizes peer-reviewed publications, preprints, and academic archives across nine languages: the six official UN languages—English, Russian, Chinese, French, Spanish, and Arabic—as well as German, Korean, and Japanese. The analysis traces the evolution of the discipline from probabilistic input-space partitioning in hierarchical mixtures of experts and self-organizing weight maps of the early 2000s to global autoencoder-topological manifolds (`Globscope`), Heavy-Tailed Self-Regularization (HTSR) spectral theory, 3D quantization outlier migration surfaces (`SmoothQuant`), load balancing across 128–384 fine-grained experts (`DeepSeek-V3`, `Qwen3`, `Kimi K2`), and spatial 3D Gaussian splatting (`MoE-GS`, `3D-MoE`) of 2025–2027.

The central methodological finding of this monograph is that popular stochastic nonlinear projections (in particular `t-SNE-3D`) substantially distort inter-cluster geometry when analyzing compact expert weight banks: in a controlled numerical experiment on a synthetic ensemble of 64 specialized experts with heavy-tailed perturbations embedded from $\mathbb{R}^{512}$ into $\mathbb{R}^3$, the local neighborhood `Trustworthiness` metric of `t-SNE-3D` drops to 0.5574 versus 0.9812 for orthogonal principal component projection `PCA-3D`. Reliable diagnostics of modern neural networks require combining filter-wise normalization in 3D loss-landscape slices, topological data analysis via persistent homology ($H_0, H_1$), data-free spectral estimation of power-law tails ($\alpha \to 2$), and two-level token-routing tracing. Across the monograph's chapters, each of the six core visualization methods is paired with its mathematical apparatus, color analytical diagrams, and structural-color specifications for 3D surfaces and routing flows, while the appendices provide a consolidated nine-language terminological registry, complete reproducible Python listings (`PyTorch`, `Scikit-Learn`, `SciPy`, `Matplotlib`, `Plotly`) for generating color 3D plots for every method, and an engineering observability matrix.

Two source-criticism caveats apply when working with this monograph. First, as of December 2026, the 2027 horizon is represented by accepted papers and submitted manuscripts for first-half 2027 conferences (`ICLR 2027`, `AAAI 2027`) already indexed in open repositories. Second, the global AI literature exhibits clear linguistic specialization: algorithmic breakthroughs from research centers in China, Germany, France, the Republic of Korea, and Japan on 3D weight projections and MoE are published predominantly in English at `CVPR`, `ICLR`, `ICML`, `NeurIPS`, `ACL`, and `EMNLP`, whereas national language archives (`Math-Net.ru`, `CyberLeninka`, Chinese university journals, `HAL`, `Dialnet`, `ASJP`, `SpringerLink DE`, `KCI/DBpia`, `J-STAGE/IPSJ`) concentrate mathematical formalizations of weight stability, domain-specific applied diagnostics, and systems-engineering surveys.

## Chapter 1. Historiography and Cross-Linguistic Synthesis of Research on Weight Spaces and AI Experts (2000–2027)

The development of visual interpretation methods for weight spaces and modular expert architectures has passed through four historical stages, each changing the mathematical object under observation and the projection dimensionality.

During the **first stage (2000–2012)**, probabilistic Mixture of Experts (ME) and Hierarchical Mixture of Experts (HME) models prevailed, tracing back to R. Jacobs and M. Jordan (1991–1994) and synthesized in J. Friedman's monograph (2001) and the landmark twenty-year review by S. Yuksel, J. Wilson, and P. Gader (2012). A gating network performed soft probabilistic partitioning of the input space into nested regions of competence, inside which individual experts approximated local surfaces via linear models, support vector machines (SVMs), hidden Markov models (HMMs), or Dirichlet-process Gaussian processes trained via the EM algorithm or variational Bayesian inference. Visual analytics of this era relied on 2D maps of gate decision boundaries on nonlinear classification tasks and projections of competitive winner-neuron weight updates in self-organizing networks (`Redes Neuronales Autoorganizadas`), widely represented in the Spanish-language `Dialnet` archive. In parallel, G. Carlsson et al. (2008) uncovered the topology of an embedded Klein bottle in the space of natural image patches, establishing the mathematical foundation for subsequent topological study of convolutional network weights.

During the **second stage (2013–2020)**, the shift to deep neural networks moved focus from directly plotting parameter coordinates to the geometry of loss surfaces and the topology of spatial filter clouds. I. Goodfellow et al. introduced 1D and 2D linear interpolation between points in weight space, and in 2018 H. Li, Z. Xu, G. Taylor, C. Studer, and T. Goldstein introduced filter-wise normalization of random directions, eliminating scale distortions across layers and enabling visual correlation between the width of 3D minima and model generalization. In 2018–2020, R. Gabrielsson and G. Carlsson applied the topological data analysis algorithm `Mapper` to trained convolutional weights, discovering the emergence of primary circles $S^1$ and Klein bottle structures across layers 1 through 13. In 2019, S. Gigante, K. Moon, et al. developed the multislice diffusion visualization method `M-PHATE` for 3D tracking of hidden-unit training across epochs, while C. Martin and M. Mahoney formulated the Heavy-Tailed Self-Regularization (HTSR) spectral theory of weight matrices. Simultaneously, N. Shazeer et al. (2017) scaled conditional computation to Sparsely-Gated MoE layers, first in recurrent networks and subsequently in Transformers (`GShard`).

During the **third stage (2021–2024)**, scaling large language models (LLMs) beyond 6.7–100B parameters exposed a sharp geometric asymmetry between 3D surfaces of weights and activations. Using 3D profiling of linear-layer tensors, G. Xiao et al. (`SmoothQuant`, 2022–2023) and J. Lin et al. (`AWQ`, 2023) showed that systematic activation outliers exceed the median background by roughly 100× and concentrate in a fixed tiny fraction of channels (around 1% salient channels), whereas the 3D distributions of the weights themselves remain flat and uniform. In January 2024, the release of the open `Mixtral 8x7B` model (8 experts per layer, `top-2` routing, 46.7B total / 12.9B active parameters) cemented sparse MoE in the industrial stack. In the same month, D. Dai et al. introduced the `DeepSeekMoE` architecture, proposing fine-grained expert segmentation and permanently active shared experts, and in December 2024 `DeepSeek-V3` (671B total / 37B active parameters, 256 routed experts + 1 shared) adopted sigmoid routing with an auxiliary-loss-free load balancing strategy.

During the **fourth stage (2025–2027)**, research unified global multi-basin weight topology, ultra-fine-grained routing, and spatial 3D intelligence. According to the `Qwen3` technical report and 2025 model-card industry summaries, architectures such as `Qwen3-235B-A22B` (April 2025, 235B total / 22B active parameters, 128 experts, `top-8`), `Kimi K2` (July 2025, 1T total / 32B active parameters, 384 routed experts + 1 shared, `top-8`), and `gpt-oss-120b` (August 2025, 117B total / 5.1B active parameters, 128 experts, `top-4`) reduced the fraction of the routed expert pool activated per token to 2.08–6.25%; in parallel, academic comparative surveys noted the scaling of the multimodal MoE model `Grok-3` to approximately 2.7T parameters. To assemble and visually diagnose such systems, the `MixtureKit` package (`arXiv`, December 2025; `ACL 2026`) was created. At `CVPR 2026`, M. Mustak and K. Tricoche presented the `Globscope` framework for reconstructing the global loss landscape across multiple independent solutions via an autoencoder and topological merge tree, while an EPFL group (C. Yang, M. Salzmann, S. Süsstrunk, August 2026) demonstrated via multiplicative adaptation `mLoRA` that optimized neural field weights themselves serve as a semantically structured representation space for reconstructing and generating 2D `FFHQ` faces and 3D `ShapeNet` shapes. Simultaneously, MoE architectures entered 3D vision and robotics directly: `MoRE` (2025), test-time re-routing `R2-T2` (`ICML 2025`), dynamic Gaussian splatting `MoE-GS` (`ICLR 2026`), spatial reasoning `3D-MoE` (`EMNLP 2026`), vision-language-action models `DREAM` (February 2026), and topological/graph class-incremental MoE systems in `ICLR 2027` and `AAAI 2027` publications.

Quantitative scaling dynamics require an important systems clarification: reducing the fraction of active parameters per token does not mean a model with 12.9B active parameters (`Mixtral 8x7B`) is equivalent in deployment to a 13B dense model. The entire expert bank (46.7B–1000B parameters) must remain resident in cluster VRAM simultaneously, and for small or domain-skewed batches, uneven routing causes individual GPU overloads and `All-to-All` collective communication latencies capable of erasing sparse arithmetic gains. Nevertheless, combinatorially, moving from choosing 2 out of 8 experts ($\binom{8}{2} = 28$ combinations) to choosing 8 out of 256 routed experts in `DeepSeek-V3` creates $\binom{256}{8} = 409\,663\,695\,276\,000$ (roughly 410 trillion) possible expert ensembles in each of the 58 MoE layers, making visual observability of the router a mandatory safeguard against model collapse.

Comparative analysis across the nine linguistic research corpora reveals that national research schools formed complementary approaches to this problem. In the **Russian-language** literature (`Math-Net.ru`, `CyberLeninka`, `eLIBRARY`), an early body of work covered multimodule neural systems organized on the principle of "committees of experts," cluster weight tuning, and 3D spatial visualization of convolutional networks (including storing per-pixel filter weight coefficients), alongside analysis of large weight variance and solution non-uniqueness under random initialization. In 2024–2026 publications, emphasis shifted to mode connectivity on loss surfaces, frame-by-frame visualization of attention weights in applied diagnostics, and architectural integration of Multi-Head Latent Attention (`MLA`) with Mixture-of-Experts. The **Chinese-language** corpus (`北京工业大学学报`, `软件学报`, `数据分析与知识发现`) stands out for its reliance on algebraic topology and endogenous interpretability (`内生可解释性`): a May 2026 paper in the Journal of Beijing University of Technology converts layer weight matrices into weighted graphs and computes persistent homology (`持续同调`) to quantify the topological complexity of the loss landscape (`损失景观`) and reasoning chains, while a 2025 publication proposes a game-theoretic multi-agent method for diagnosing abrupt parameter mutations in large MoE models (`混合专家架构`), validated on medical physics and materials science data.

In the **French-language** open archive `HAL` and French parliamentary reports (`Sénat`, `Assemblée nationale`), researchers developed criteria for joint optimization of topology and weights $C(\text{topologie}, \text{poids}, d)$ in convolutional networks, stochastic weight averaging (SWA), linear mode connectivity for Mixture-of-Experts architectures (`connectivité de modes linéaire des architectures de mélange d'experts`, October 2025), the Linear Representation Hypothesis (`LRH`, `hal-05649380`), STDP synaptic plasticity in bio-hybrid networks (`CNRIUT 2025`), and strategic assessments of synaptic weight scaling in `mélange d'experts`. The **Spanish-language** segment (`Dialnet`) traces evolution from visualizing winner-neuron weight updates in self-organizing networks (`RNA`), Bayesian perceptron regularization, and FPGA visualization multiplexers to low-dimensional slices of loss surfaces (`cortes de baja dimensión de las superficies de la función de pérdida`) and mode connectivity analysis in `mezcla de expertos`. The **Arabic-language** corpus bridges mathematical formalizations of weighted connections (`الأوزان`) and aggregation functions (`دالة التجميع`) on the `ASJP CERIST` academic platform with mechanistic interpretability research via "sparse circuits" (`الدوائر المتفرقة`): forcing the vast majority of language-model weights to zero during training isolates compact computational subgraphs, though authors explicitly note that the method remains limited to models substantially smaller than frontier dense LLMs.

Three research traditions outside UN languages close critical engineering and algorithmic niches. **German-language** publications (`SpringerLink`, `TU München`, `DLR`, `HAW Hamburg`, `Fraunhofer IAIS`) advance visualization of strongly regularized and locally quadratic loss landscapes (`Verlustlandschaft`), formalization of the full weight vector (`Gewichtevektor`), spatio-temporal graph Mixture-of-Experts (`STGT-MMoE`), and systems design of large MoE models under the national `LEAM` program. **Korean-language** works (`KCI`, `DBpia`) focus on weight initialization methods for multilayer networks, tracking attention-weight dynamics (`어텐션 가중치 변화 추적`) across dataset splits, projecting feature weights into image space, and visualizing hydrodynamic velocity and pressure fields in `PINN` networks, while internationally (`ICLR 2026`) a Korean team (Y.-H. Jin, H. Moon, et al.) developed the spatio-temporal `MoE-GS` architecture for 3D scenes. The **Japanese-language** corpus (`IPSJ`, `JSAI`, `J-STAGE`, `NII`, `MIRU`, `JST CRDS`) includes an algorithm for visualizing the loss function relative to the true theoretical optimum (rather than a local found solution), analysis of escaping sharp minima in `損失地形` via stochastic fluctuations, robustness checks of weight matrices under evolutionary `CMA-ES` optimization, layer-wise visualization via `LRP` and `Grad-CAM`, AR visualization of network structures, sub-quadratic sparse routing, and robustness methods for Mixture-of-Experts (`混合エキスパートモデルの頑健化`, `MIRU 2024`).

## Chapter 2. Methods of 3D Reconstruction and Topological Projection of Weight Spaces

Because the trainable parameter vector of a modern deep network $\theta \in \mathbb{R}^D$ spans tens of millions to trillions of coordinates, 3D visualization is constructed as a projection operator $\Pi: \mathbb{R}^D \to \mathbb{R}^3$ preserving a target geometric invariant: the loss-function relief, the homological connectivity of a filter cloud, or the spectral tail of correlation matrices.

### 2.1. Method 1: Filter-Normalized 3D Loss Landscape Slices and Global Autoencoder Manifolds (Filter-Normalized Surfaces & Globscope)

The baseline 3D reconstruction of a loss landscape displays objective values over a 2D plane centered at a found minimizer $\theta^* \in \mathbb{R}^D$, spanned by two direction vectors $\delta, \eta \in \mathbb{R}^D$:

$$
f(\alpha, \beta) = \mathcal{L}(\theta^* + \alpha \delta + \beta \eta), \quad (\alpha, \beta) \in [-1, 1]^2
$$

At a standard grid resolution of 100 × 100, 10,000 loss evaluations define the vertical $Z$-coordinate of the 3D relief. Using unnormalized Gaussian vectors directly distorts surface geometry due to scale differences across layers and filters: the same absolute parameter displacement can be negligible for a large-scale kernel and destructive for a small-weight layer. Filter-Wise Normalization (H. Li et al., 2018) eliminates this defect by scaling the Euclidean (or Frobenius) norm of each filter $(i, j)$ of random direction $d$ to match the norm of the corresponding filter in the reference model $\theta^*$:

$$
\delta_{i,j} = \frac{d_{i,j}}{\|d_{i,j}\|_F + \varepsilon} \|\theta^*_{i,j}\|_F
$$

Numerical verification on 32 × 64 matrices confirms that filter-wise calibration holds the norm ratio between direction and weight at 1.0000 with standard deviation 9.15 × 10⁻¹³. Beyond orthogonalized random vectors, the literature employs principal curvature directions of the Hessian (eigenvectors of $\nabla^2 \mathcal{L}(\theta^*)$), principal components (PCA) of the training trajectory, and—proposed in `IPSJ` proceedings—anchoring the projection to the true theoretical task optimum. Observational and experimental studies show that wider, flatter minima on such 3D surfaces consistently correlate with superior generalization and tolerance to weight pruning.

A major limitation of local 3D slices (including interactive single-model systems of the `FuNNScope` class) is that they depict the neighborhood of only a single basin and fail to reveal global topology across multiple independently trained solutions. This limitation is overcome by the `Globscope` framework presented at `CVPR 2026` (M. Mustak and K. Tricoche). In `Globscope`, model snapshots from successive training epochs are flattened into 1D parameter vectors and fed into a three-hidden-layer neural autoencoder (AE) with progressively decreasing widths. The autoencoder simultaneously learns a smooth low-dimensional nonlinear latent manifold and retains the ability to reconstruct full model weights from any point in latent space. Next, topological data analysis constructs a **Merge Tree** over this latent subspace, capturing critical points of the relief—isolated local minima and the saddle points connecting them. This makes it possible to visualize in one global coordinate system both nonlinear low-loss paths between distinct solutions (`mode connectivity`) and neuron permutation symmetries during basin alignment (`re-basin`). A related approach to global weight structure was proposed by the EPFL group (August 2026): using multiplicative low-rank adaptation `mLoRA` for neural fields and measuring weight cosine similarity alongside the linear mode-connectivity barrier under the Chamfer metric on 3D `ShapeNet` objects, the authors showed that a properly constrained weight space forms a semantically connected manifold suitable for generating 3D shapes via latent diffusion models.

The practical value of moving from single-basin slices to autoencoder manifolds with merge trees is especially high when merging specialized checkpoints into a unified MoE model (`model merging`): the presence or absence of a tall saddle barrier between domain models directly dictates whether their weights can be combined via linear averaging or require separate branch routing through a gating network.

### 2.2. Method 2: Topological Data Analysis (TDA), Density Filtration, Mapper Graphs, and Persistent Homology

Unlike loss landscapes, topological data analysis (TDA) studies the shape of the trained weight cloud $X = \{w_1, \dots, w_M\} \subset \mathbb{R}^d$ directly, without evaluating the error functional on a grid. In the methodology of R. Gabrielsson and G. Carlsson (2018–2020), all 64 first-layer 3 × 3 spatial filters are extracted from 100 independently trained convolutional neural networks, forming a cloud of 6,400 points in $\mathbb{R}^9$ that are mean-centered and unit-normalized. To suppress peripheral noise, local density filtration $\rho(k, p, X)$ is applied using the distance $d_k(x)$ to the $k$-th nearest neighbor:

$$
\rho_k(x) = \frac{1}{d_k(x)}, \quad X(k, p) = \left\{x \in X \;\middle|\; \rho_k(x) \ge Q_{1-p}(\rho_k)\right\}
$$

With parameters $k = 200$ and selection fraction $p = 0.3$, a dense core of 1,920 points is extracted from the 6,400 vectors. The topological modeling algorithm `Mapper(resolution, gain)` is then applied to this core: the first and second PCA components serve as two lens functions, their range is covered by overlapping rectangular bins with `resolution = 30` and `gain = 3` (setting adjacent-interval overlap to $1 - 1/\text{gain} = 66.7\%$), and points inside each bin are clustered under variance-normalized Euclidean distance. The resulting clusters become nodes of the simplicial `Mapper` graph, joined by an edge whenever they share at least one weight vector.

Analysis of `Mapper` graphs and 1D persistent homology $H_1$ revealed a consistent law of weight self-organization across depths 1 to 13 in convolutional layers (including `VGG19` on `ImageNet`): trained spatial filters concentrate along a primary circle of oriented gradients $S^1$ and two weaker secondary circles, each intersecting the primary circle twice without intersecting the other secondary circle. Together, these cycles approximate the two-dimensional Klein bottle manifold $\mathcal{K}$, analytically embedded into the space of quadratic functions on the square $[-1, 1] \times [-1, 1]$:

$$
\mathcal{F}_{\mathcal{K}}(\theta_1, \theta_2)(x, y) = \sin(\theta_2)\bigl(\cos(\theta_1)x + \sin(\theta_1)y\bigr) + \cos(\theta_2)\Bigl(2\bigl(\cos(\theta_1)x + \sin(\theta_1)y\bigr)^2 - 1\Bigr)
$$

Restricting this map to the slice $\theta_2 = \pi/2$ defines the idealized primary circle $\mathcal{F}_{S^1}(\theta)(x, y) = \cos(\theta)x + \sin(\theta)y$. Monitoring 60 networks of configuration `C(64, 32, 64)` over batch iterations 100 through 1500 uncovers non-monotonic weight topology evolution.

The temporary dissolution of the first layer's primary circle around iteration 500 prior to its reassembly with internal secondary structures by iteration 1500 (alongside delayed crystallization of the circle in the second layer by iteration 1000) indicates that gradient descent restructures early linear edge detectors while aligning them with deeper features. The lifetime ("persistence") of the dominant 1D homology class $H_1$ acts as an indicator of weight "topological simplicity" and correlates positively with test classification accuracy. Building on this result, topological convolutional networks (`TCNN`, `JMLR`, Vol. 24) parameterize filters and cross-channel locality directly on discretized $S^1$ and $\mathcal{K}$ manifolds, accelerating training on noisy and small datasets. In 2026, Chinese literature (`北京工业大学学报`) extended the topological method from CNN spatial kernels to arbitrary layers of large models by constructing weighted graphs directly from each layer's weight matrices and computing their persistent homology to evaluate generalization.

### 2.3. Method 3: Spectral Geometry of Weight Matrices and Heavy-Tailed Self-Regularization Theory (RMT / WeightWatcher)

To audit pretrained models spanning tens or hundreds of billions of parameters without access to training or test datasets, C. Martin and M. Mahoney (`WeightWatcher`, 2019–2023) developed a spectral weight-matrix visualization method grounded in Random Matrix Theory (RMT). For a layer weight matrix $W \in \mathbb{R}^{N \times M}$ ($N \ge M$) with aspect ratio $Q = N / M \ge 1$, the correlation matrix $X = \frac{1}{N} W^T W$ is computed and the empirical spectral density (ESD) of its eigenvalues $\rho_N(\lambda)$ is plotted in linear and log-log coordinates.

If the entries of $W$ are independent Gaussian noise with variance $\sigma^2$, then in the asymptotic limit the Marchenko–Pastur (MP) law confines the entire spectrum inside a finite bulk between bounds $\lambda_-$ and $\lambda_+$:

$$
\rho_{MP}(\lambda) = \frac{Q}{2\pi \sigma^2 \lambda}\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}, \quad \lambda_{\pm} = \sigma^2\left(1 \pm \frac{1}{\sqrt{Q}}\right)^2
$$

For a Gaussian matrix of size 1024 × 512 ($Q = 2.0, \sigma^2 = 1$), the theoretical spectrum is bounded by [0.0858, 2.9142], matching the empirical range [0.0873, 2.8884] in numerical experiments. During SGD training of deep networks (where all "5+1 phases of regular training" can be reproduced on a small network simply by varying batch size), the Gaussian structure breaks down: strong weight correlations push eigenvalues out of the bulk (`RANDOM-LIKE` $\to$ `BLEEDING-...` / spiked covariance model) and drive the spectrum into the **Heavy-Tailed Self-Regularization (HTSR)** regime, where tail density obeys a power law $\rho(\lambda) \sim \lambda^{-\alpha}$ with exponent $\alpha = 1 + \mu/2$.

Comparing the log-log slope exponent $\alpha$ distinguishes four physical states of a trained layer. In the weak heavy-tail regime ($\alpha > 3$, corresponding to $\mu > 4$), the spectrum retains the classical Marchenko–Pastur bulk with edge fluctuations of order $\lambda_+ \sim M^{-2/3}$, indicating insufficient correlation extraction. In the moderate heavy-tail regime ($2 < \alpha < 3$, or $2 < \mu < 4$), the sharp bulk edge vanishes and a scale-free power-law profile emerges—precisely the behavior observed in well-trained production Transformers and convolutional networks (`GPT-2`, `AlexNet`, `Inception`), as well as in latent semantic analysis ($\alpha \approx 2.2$) and biophysical models of self-organized criticality in spiking neurons. As the exponent approaches the critical point $\alpha \to 2$ from above, the volume-preservation condition $|\det X| = 1$ holds, maximally concentrating generalizing SVD components in the spectral tail. Conversely, a drop into the ultra-heavy-tail regime ($\alpha < 2$, or $0 < \mu < 2$) pushes the weight matrix into a metastable `spin-glass` state, signaling layer overfitting.

Applied to MoE architectures, plotting layer-wise distributions of exponents $\alpha_e$ across all experts in a layer yields a fast, data-free degradation indicator: when the main group of experts lies in $2 < \alpha_e < 3$ while individual experts remain in the Gaussian bulk $\alpha_e > 3.5$ or fall below $\alpha_e < 2.0$, this identifies under-trained ("dead") experts and experts overfitted to a narrow token subset, respectively.

### Live `BasaltMac` Captures on `Qwen4-35B-A3B` (Methods 1–3)

Captured live on Apple M4 Pro (24 GB) via `BasaltMac` `ObservatoryRootView` (`POST /v1/xray/{loss-landscape,tda-mapper,rmt-spectrum}`) on [`goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX`](https://huggingface.co/goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX):

| Method 1: 3D Loss Landscape (`47.5 ms`, `11×11`, `saddleBarrier = 0.0000`) | Method 2: TDA Mapper & $H_0/H_1$ (`9.6 ms`, `28` nodes, `60` edges, `Cyclic Score = 1.000`) |
| :---: | :---: |
| ![Qwen4-35B 3D Loss Landscape spin](images/weight-viz-3d/qwen4-loss-landscape-3d.gif) | ![Qwen4-35B TDA Mapper and H0/H1 persistence barcodes](images/weight-viz-3d/qwen4-tda-mapper.png) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/weight-viz-3d/qwen4-rmt-spectrum-dark.png">
    <img src="images/weight-viz-3d/qwen4-rmt-spectrum-light.png" alt="Method 3: RMT / HTSR eigenvalue spectrum on Qwen4-35B-A3B (meanAlpha = 2.0028, Zero-Data RMT Audit)" width="78%">
  </picture>
  <br>
  <sub><b>Method 3 (Zero-Data RMT Audit, 34.5 ms):</b> 12 layers analyzed on Qwen4-35B-A3B, yielding <code>meanAlpha = 2.0028</code> right at the critical HTSR boundary (3 <code>healthy_htsr</code> layers at α=2.01–2.54, 9 <code>spin_glass</code> layers).</sub>
</p>

## Chapter 3. Nonlinear Projections of Training Dynamics and 3D Tensor Quantization Geometry

When a diagnostic task requires tracking the joint evolution of hidden units across all layers over training epochs, evaluating geometric divergence of expert subnetworks, or preparing Transformer weights and activations for low-bit deployment, static slices are complemented by multislice diffusion geometry and 3D tensor channel profiling.

### 3.1. Method 4: Multiscale Diffusion Projections (M-PHATE) and Metric Comparison of 3D Embeddings (PCA, RandProj, t-SNE)

Directly combining weight vectors from different hidden layers into a single point cloud is invalid because weight matrices of different layers have different shapes, and bias shifts plus arbitrary rescaling by a subsequent layer alter parameter coordinates without changing the computed function. The **Multislice PHATE** (`M-PHATE`, S. Gigante, K. Moon, et al., `NeurIPS 2019`) algorithm maps all $m$ hidden units of a network at each epoch $\tau \in \{1, \dots, n\}$ into a unified functional response space on a fixed probe sample $Y = \{Y_1, \dots, Y_p\}$ (requiring no labeled validation targets) with mandatory per-unit $z$-normalization within each epoch:

$$
\mathbf{T}(\tau, i, k) = \frac{F_i^{(\tau)}(Y_k) - \frac{1}{p}\sum_{\ell=1}^p F_i^{(\tau)}(Y_\ell)}{\sqrt{\operatorname{Var}_\ell\bigl(F_i^{(\tau)}(Y_\ell)\bigr)}}
$$

On the resulting trajectory tensor $\mathbf{T} \in \mathbb{R}^{n \times m \times p}$, a multislice diffusion operator $P = D^{-1}W$ is constructed, coupling an adaptive intraslice Gaussian kernel (capturing community structure across neurons of different layers at epoch $\tau$) with a fixed interslice kernel $\exp\bigl(-\|\mathbf{T}(\tau, i) - \mathbf{T}(\upsilon, i)\|_2^2 / \varepsilon^2\bigr)$ (linking the same neuron $i$ across epochs $\tau$ and $\upsilon$). The optimal diffusion step $t$ is automatically found as the knee point of the von Neumann entropy of $P^t$, after which metric multidimensional scaling (MDS) is applied to the informational potential distance $\Phi_t(i, j) = \|\log P^t(i) - \log P^t(j)\|_2$ to obtain 3D coordinates. Color-coding `M-PHATE` 3D trajectories by epoch (1–300), hidden layer index, and most active class vividly exposes catastrophic forgetting across task switches and shows that total within-epoch projection variance (hidden-unit heterogeneity under $L_1/L_2$ regularization and dropout) statistically separates generalizing from memorizing networks more accurately than standard `ISOMAP` and `t-SNE` projections.

In projection diagnostics for modern MoE systems, it is crucial to separate visualization of high-volume token streams from visualization of the expert weight bank itself. On large samples of FFN input representations in multimodal MoE models (November 2025), nonlinear `t-SNE` effectively reveals a stable cross-layer gap between text and visual tokens: subsequent angular analysis shows that visual tokens are oriented nearly orthogonally to FFN weights (angles approaching 90°), passing through the expert layer with minimal update compared to text tokens. Conversely, when directly projecting weight vectors of a compact single-layer expert pool into 3D (where the point count equals the number of experts $E$, e.g., $E = 64$ in fine-grained MoE), local stochastic optimization in `t-SNE` loses stability. In a controlled numerical test on a synthetic ensemble of 64 experts in $\mathbb{R}^{512}$ (4 specialization domains with Student-$t$ perturbations $df = 2.5$ modeling heavy-tailed trained weights), comparing three 3D embedding operators on `Trustworthiness`, `Continuity` ($k = 10$), and normalized Kruskal `Stress-1` demonstrates a decisive advantage for linear `PCA-3D`.

The degradation of `t-SNE-3D` (Trustworthiness 0.5574, Continuity 0.5149 at `perplexity = 12`) in this regime arises because heavy power-law perturbations in $\mathbb{R}^{512}$ produce uneven intra-cluster outliers that the 3D Student-$t$ output kernel in `t-SNE` artificially pushes apart, tearing true domain neighborhoods; even an untrained Gaussian random projection `RandProj-3D` under the Johnson–Lindenstrauss lemma preserves local fidelity substantially better (0.7993), while `PCA-3D` preserves both local neighbors (0.9812) and the global inter-domain distance hierarchy (Stress-1 = 0.2630).

### 3.2. Method 5: 3D "Token × Channel × Magnitude" Amplitude Surfaces and Quantization Outlier Migration (SmoothQuant, AWQ, FP8)

In compressing LLMs and MoE architectures from 16-bit down to 8-bit or 4-bit, 3D surface visualization of linear layers played a decisive role—plotting token index (or output channel) and input channel index $j \in \{1, \dots, C_{\text{in}}\}$ on the horizontal axes, and absolute tensor magnitude along the vertical $Z$-axis and color scale. Constructing paired 3D surfaces of input activations $\mathbf{X} \in \mathbb{R}^{T \times C_{\text{in}}}$ and weight matrix $\mathbf{W} \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$ (G. Xiao et al., `SmoothQuant`, 2022–2023) visually explained why naive 8-bit quantization of both weights and activations (`W8A8`) destroys accuracy in models above 6.7B parameters. The 3D weight landscape $\lvert\mathbf{W}\rvert$ is flat and uniform, allowing weight-only quantization down to INT8 or 3–4 bits in `GPTQ` (second-order Hessian column-wise error compensation) and `AWQ` with virtually no quality loss. By contrast, the 3D activation surface $\lvert\mathbf{X}\rvert$ is sliced by narrow vertical outlier ridges roughly 100× taller than surrounding magnitudes and rigidly localized in a tiny subset of fixed input channels (~1% salient channels per `AWQ` analysis) across every sequence token. Because these ridges persist along the token axis, per-token activation quantization barely reduces rounding error compared to per-tensor quantization, while per-channel activation quantization is incompatible with hardware integer matrix-multiplication kernels (INT8 GEMM).

`SmoothQuant` eliminates this asymmetry by offline-migrating part of the outlier amplitude from the 3D activation surface onto the flat 3D weight surface via a mathematically equivalent channel-wise scaling vector $\mathbf{s} \in \mathbb{R}^{C_{\text{in}}}$:

$$
\mathbf{Y} = \mathbf{X}\mathbf{W}^T = \bigl(\mathbf{X}\operatorname{diag}(\mathbf{s})^{-1}\bigr)\bigl(\mathbf{W}\operatorname{diag}(\mathbf{s})\bigr)^T = \hat{\mathbf{X}}\hat{\mathbf{W}}^T, \quad s_j = \frac{\max(\lvert\mathbf{X}_{:,j}\rvert)^\alpha}{\max(\lvert\mathbf{W}_{j,:}\rvert)^{1-\alpha}}
$$

The migration strength parameter $\alpha \in [0, 1]$ balances peak heights between the two 3D reliefs: $\alpha = 0.5$ serves as the standard optimum for `OPT-175B` and `BLOOM-176B`, whereas $\alpha = 0.75$ is used for `GLM-130B` with sharper outliers. The structural-color specification of the four paired 3D surfaces before and after smoothing (programmatically generated by Listing B.5) is summarized below.

| Tensor 3D Surface | Coordinate Axes $(X, Y, Z)$ | 3D Relief Geometry | Amplitude Color Encoding | Impact on Low-Bit Inference (`W8A8` / `FP8`) |
| --- | --- | --- | --- | --- |
| **1. Raw Activations** $\lvert\mathbf{X}\rvert$ *(pre-migration)* | Input channel $j \times$ Token $t \times$ Magnitude $\lvert X_{t,j}\rvert$ | Low plateau sliced by narrow stationary "walls" $\sim 100\times$ tall across all tokens in $\sim 1\%$ fixed channels | Saturated blue background for normal channels; bright red/magenta ridges on stationary outliers | Outliers stretch the quantization step size, zeroing out effective bits of normal channels. |
| **2. Raw Weights** $\lvert\mathbf{W}\rvert$ *(pre-migration)* | Input channel $j \times$ Output channel $k \times$ Magnitude $\lvert W_{k,j}\rvert$ | Uniform low-amplitude ripple without isolated channel spikes | Homogeneous cool blue-cyan palette across the entire matrix | Easily withstands INT8/INT4 `weight-only` compression, but does not accelerate FP16 activation arithmetic. |
| **3. Smoothed Activations** $\lvert\hat{\mathbf{X}}\rvert$ *(post-`SmoothQuant`)* | Input channel $j \times$ Token $t \times$ Magnitude $\lvert X_{t,j} / s_j\rvert$ | Dividing by $s_j$ compresses 100× red ridges into moderate peaks below the lossless 8-bit ceiling | Calm blue-teal and emerald-green relief free of extreme red outliers | Enables fast static per-tensor INT8 and calibrated FP8 quantization in `vLLM` and `TensorRT-LLM`. |
| **4. Scaled Weights** $\lvert\hat{\mathbf{W}}\rvert$ *(post-`SmoothQuant`)* | Input channel $j \times$ Output channel $k \times$ Magnitude $\lvert W_{k,j} \cdot s_j\rvert$ | Moderate compensating ridges of controlled height grow at the exact same input channels $j$ | Blue plateau with neat teal-orange ridges of moderate amplitude in migration channels | Static weights easily absorb the transferred range without model accuracy degradation. |

Aligning the two 3D landscapes preserves FP16 accuracy at the scale of `OPT-175B`, `MT-NLG 530B`, `Llama-1/2/3`, `Falcon`, `Mistral`, and sparse MoE `Mixtral 8x7B`, delivering up to 1.51× inference speedup in `PyTorch` and up to 1.96× memory savings on `NVIDIA A100/H100` and `AMD Instinct MI300X` accelerators (whereas mixed-precision outlier isolation in `LLM.int8()` typically runs slower than baseline FP16 due to exception-routing overhead).

### Live `BasaltMac` Dynamics on `Qwen4-35B-A3B` (Methods 4–5)

| Method 4: `PCA-3D` Epoch Trajectory (`7.8 ms`, `T=0.845, C=0.877, Stress-1=0.597`) | Method 5: `SmoothQuant / MACaQ` `α = 0.0 ↔ 1.0` Sweep (`10.54×` peak reduction @ `α=0.50`) |
| :---: | :---: |
| ![Qwen4-35B PCA-3D epoch trajectory](images/weight-viz-3d/qwen4-trajectory-pca3d.gif) | ![Qwen4-35B SmoothQuant alpha sweep across 3 prompts](images/weight-viz-3d/qwen4-smoothquant-alpha-sweep.gif) |

<sub>Note: On the same Qwen4-35B-A3B weights, `t-SNE-3D` dropped to `Trustworthiness = 0.605, Continuity = 0.649, Stress-1 = 6.568` (flagged automatically by the faithfulness guard), confirming this monograph's central methodological finding on a live 35B MoE model. Across 3 diverse prompts (`POST /v1/xray/outliers`, `1009.7 ms`), Layer 15 exhibited peak activation outliers (`excessKurtosis = 303.46`, `crestFactor = 84.10`) while Layer 3 showed strong attention sinks (`0.635`).</sub>

## Chapter 4. Visualizing Routing, Specialization, and Spatial 3D Intelligence in Mixture-of-Experts (MoE) Models

In sparse Mixture-of-Experts Transformers, the dense feed-forward network (FFN) block is replaced by a bank of $E$ parallel expert subnetworks $\{f_e\}_{e=1}^E$ (augmented in modern architectures with $K_s$ permanently active shared experts) and a router activating only a small subset of experts for each input token. The router forms the model's control plane: it determines which parameters receive gradient signal, whether functional specialization emerges or expert collapse occurs, and how network traffic is distributed across cluster GPU nodes.

### 4.1. Method 6: Diagnostics of Routing Streams, Auxiliary-Loss-Free Load Balancing, and Dynamic 3D Expert Mixing

In the classical `Token-Choice` scheme (used in `Mixtral 8x7B` and `Qwen3`), the router computes expert scores independently for each token hidden state $\mathbf{h}_t \in \mathbb{R}^d$ (unlike `Expert-Choice`, where each expert selects a fixed number of tokens, making load predictable at the cost of unequal numbers of experts per token). In `DeepSeek-V3` (58 MoE layers out of 61, each with 1 shared expert and $N_r = 256$ routed experts at $K_r = 8$ active per token), traditional `softmax` across all experts is replaced by sigmoid affinity scores against expert centroid vectors $s_{i,t} = \sigma(\mathbf{h}_t^T \mathbf{u}_i)$, and the conflict between language modeling quality and forced load equalization is resolved by **Auxiliary-Loss-Free Load Balancing**:

$$
y_t = \mathbf{h}_t + f_{\text{shared}}(\mathbf{h}_t) + \sum_{i \in \mathcal{S}_t} g_{i,t} f_i(\mathbf{h}_t), \quad \mathcal{S}_t = \operatorname{TopK}\bigl(\{s_{i,t} + b_i\}_{i=1}^{N_r},\; K_r\bigr), \quad g_{i,t} = \frac{s_{i,t}}{\sum_{j \in \mathcal{S}_t} s_{j,t}}
$$

The key design property of this scheme is that the balancing bias $b_i$ participates only in $\operatorname{TopK}$ index selection, never enters the normalized gating weights $g_{i,t}$, and is never updated by gradient descent. Instead of a large loss penalty (whose gradient would distort model weights), the bias $b_i$ is adjusted after each training step by a thermostat rule: decreased by step $\gamma = 0.001$ for overloaded experts and increased by $\gamma$ for underloaded experts (zeroing $\gamma = 0$ over the final 500B training tokens). At the same time, despite the name "auxiliary-loss-free," the `DeepSeek-V3` authors explicitly retain a weak complementary sequence-wise balance term $\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i$ with a tiny coefficient $\eta_1 = 0.0001$ (alongside node-limited routing capping dispatch to at most 4 cluster nodes per token), preventing skew within individual sequences and eliminating token dropping (`token drop = 0%`) during both training and inference.

Modern visual analytics of MoE systems integrates four diagnostic levels spanning text, latent manifolds, cluster networking, and 3D physical scenes. At the first level, the `MixtureKit` framework (A. Shamma, O. El Herraoui, G. Chan, `arXiv` 2025 / `ACL 2026`), unifying `Traditional MoE`, `Branch-Train-MiX` (`BTX`), and `Branch-Train-Stitch` (`BTS`) composition, implements an interactive `Streamlit` app for two-tier visualization: per-token color highlighting by selected expert (vividly demonstrating expert separation across scripts and contextual word senses) and layer-wise expert utilization matrices for early collapse detection. At the second level, studies on geometric routing coherence (`ERMoE`, `Selective Sinkhorn Routing`, `ERC loss`, 2025–2026) show that even globally uniform expert load can coexist with local instability on the hidden-state manifold: when two experts have close scores, a small perturbation of $\mathbf{h}_t$ triggers high-frequency route switching across semantically equivalent prompt paraphrases. 3D projection of the hidden-state cloud and centroids $\mathbf{u}_i$—augmented in 2026 visual diffusion MoE Transformers with decision-boundary calibration—diagnoses the transition from routing collapse to "selective deadlock."

At the third, systems-engineering level, metrics of the distributed `All-to-All` data pipeline are visualized (local vs. remote dispatch counts, expert-order buffer packing, inter-node exchange over non-blocking `InfiniBand` fabric, grouped `GEMM` execution, and inverse permutation): replica load heatmaps and token-drop rates expose hot experts and straggler nodes under production query-distribution shifts. Finally, at the fourth level, in 2025–2027 spatial intelligence models, expert routing acquires a direct 3D visual manifestation in scene coordinates $(x, y, z, t)$: in dynamic Gaussian splatting `MoE-GS` (`ICLR 2026`), an adaptive router blends specialized dynamic expert representations for each spatial region and timestep; in `3D-MoE` (`EMNLP 2026`), `MoRE` (2025), `R2-T2` (`ICML 2025`), and `DREAM` (2026), conditional parameter activation is visualized during 3D reasoning and real-time robotic manipulation; and in `ICLR 2027` and `AAAI 2027` papers, topological routing extends to class-incremental learning on graphs. The full structural-color scheme of the three-module MoE visual diagnostics (implemented programmatically in Listing B.6) is systematized below.

| MoE Visual Diagnostics Module | Displayed Objects & Link Topology | End-to-End Color Encoding | Normal vs. Pathological Visual Signature |
| --- | --- | --- | --- |
| **1. Control-Plane Loop** *(`DeepSeek-V3` Control Plane)* | Token vector $\mathbf{h}_t$ branches into a permanently active shared expert and a sigmoid router with a non-gradient thermostat bias feedback loop $b_i$ to the routed expert pool | Shared expert — neutral dark gray; active selected experts — saturated blue, teal, warm orange, magenta; inactive experts — pale gray dashed | **Normal:** dynamic $b_i \pm \gamma$ adjustment keeps all branches active with zero token drop (`drop = 0%`). **Pathology:** breaking feedback shuts down $>90\%$ of the pool. |
| **2. Two-Tier Token & Layer Tracing** *(`MixtureKit`, `ACL 2026`)* | Top tier: text ribbon with individual highlighting of each token and expert index. Bottom tier: `Layer l × Expert i` matrix of normalized load $f_i^{(l)}$ | Tokens inherit the categorical color of their primary expert; layer matrix uses a diverging scale centered on $f_i = 1.0$ (blue-green balance $\to$ bright red overload) | **Healthy specialization:** stable color separation by language/script and mosaic coverage of the layer map. **Expert collapse:** a single bright red vertical stripe against empty gray columns. |
| **3. Spatio-Temporal 3D Scene** *(`MoE-GS`, `ICLR 2026` / `3D-MoE`)* | 3D cloud of 3D Gaussian ellipsoids or voxel regions $(x, y, z, t)$ weighted by an adaptive router according to local motion type | Saturated blue — static 3D background expert; teal — smooth deformation expert; warm orange / magenta — fast rotational and articulated dynamics expert | **Normal:** smooth spatial transitions of expert weights along moving 3D object boundaries. **Pathology:** high-frequency flickering of assignments across neighboring 3D Gaussians. |

### Live 6-Domain MoE Routing Dynamics on `Qwen4-35B-A3B` (Method 6)

Captured live via `GET /v1/telemetry/frontier` across 6 sequential domain prompts (`40` layers × `256` experts, `SIEVE + RoutePrior + PSR` expert streaming with `97.98%` hit rate vs `95.38%` LRU):

<p align="center">
  <img src="images/weight-viz-3d/qwen4-moe-routing-domains.gif" alt="Live Qwen4-35B-A3B 256-expert MoE routing delta heatmaps across 6 prompt domains" width="78%">
  <br>
  <sub><b>Method 6 (Live MoE Specialization):</b> Per-prompt delta routing across L0–L7 shifts top activated experts cleanly between Metal/GPU (<code>116, 204, 36</code>), Russian Math (<code>35, 100, 43</code>), Rust Code (<code>25, 126, 116</code>), Japanese (<code>116, 8, 100</code>), PostgreSQL (<code>96, 116, 36</code>), and Creative Haiku (<code>116, 100, 8</code>).</sub>
</p>

## Appendix A. Summary Multilingual Bibliographic and Terminological Registry (9 Languages, 2000–2027)

The table below consolidates authentic scientific terminology, domain repositories, and key research outcomes across the six official UN languages plus German, Korean, and Japanese for 2000–2027.

| Language & Corpus Status | Authentic Terminology (Weights / Loss Landscape / Mixture of Experts / Visualization) | Key Scientific Databases, Journals & Institutions | Chronological Coverage & Representative Corpus Outcomes |
| --- | --- | --- | --- |
| **English** *(UN language)* | `Weight Space` / `Loss Landscape` / `Mixture-of-Experts (MoE)` / `3D Projection & Routing Visualization` | `IEEE TNNLS`, `JMLR`, `NeurIPS`, `ICML`, `ICLR`, `CVPR`, `ACL`, `EMNLP`, `arXiv` | **2000–2027:** Twenty-year ME/HME survey (`Yuksel et al., 2012`); filter-normalized 3D slices (`Li et al., 2018`); TDA `Mapper` & `TCNN` (`Gabrielsson & Carlsson, 2018–2020`, `JMLR` Vol. 24); `M-PHATE` (`2019`); RMT `WeightWatcher` (`2019–2023`); `SmoothQuant` (`2022–2023`); `Mixtral 8x7B`, `DeepSeekMoE`, `DeepSeek-V3` (`2024`); `Qwen3`, `Kimi K2` (`2025`); `MixtureKit` (`ACL 2026`), `Globscope` (`CVPR 2026`), `mLoRA` (`2026`), `3D-MoE` (`EMNLP 2026`); `ICLR 2027` & `AAAI 2027` papers. |
| **Russian** *(UN language)* | `Пространство весов` / `Ландшафт потерь (связность мод)` / `Смесь экспертов (комитеты экспертов)` / `Трехмерная визуализация` | `Math-Net.ru`, `CyberLeninka`, `eLIBRARY`, university bulletins and analytical portals | **2000–2026:** Multimodule neural systems based on expert committees and cluster weight adjustment; 3D visualization of convolutional filters and weight dispersion under random initialization; state-image generation algorithms and frame-by-frame attention-weight analysis; mode connectivity geometry and `MLA` + `MoE` integration (including comparative analysis of `Grok-3`). |
| **Chinese** *(UN language)* | `权重空间 (权重可视化)` / `损失景观` / `混合专家模型 (专家集群, 路由分配器)` / `持续同调与拓扑评估` | `北京工业大学学报` (J. BJUT), `软件学报` (Journal of Software), `数据分析与知识发现`, `DeepSeek` and `Qwen` teams | **2017–2026:** Constructing weighted graphs from layer weight matrices and computing persistent homology to assess topological complexity of loss landscapes and reasoning chains (`2026`); endogenous conceptual interpretability (`软件学报`); multi-agent diagnostics of parameter jumps in MoE architectures (`2025`); development of fine-grained `DeepSeekMoE`, `DeepSeek-V3`, and `Qwen3` systems. |
| **French** *(UN language)* | `Poids synaptiques` / `Paysage de perte` / `Mélange d'experts` / `Visualisation et connectivité de modes` | Open archive `HAL` (`hal.science`, `Inria`), `Sénat` and `Assemblée nationale` tech reports, `Mistral AI` | **2009–2026:** Optimization of $C(\text{topologie}, \text{poids}, d)$ functionals in convolutional segmentation; stochastic weight averaging (SWA) and linear mode connectivity of Mixture-of-Experts (`2025`); Linear Representation Hypothesis (`hal-05649380`); FPGA weight implementation and biomimetic STDP plasticity (`CNRIUT 2025`); public audit of `mélange d'experts` and synaptic weights. |
| **Spanish** *(UN language)* | `Espacio de pesos` / `Paisaje de pérdida` / `Mezcla de expertos` / `Cortes de baja dimensión y visualización` | `Dialnet` (University of La Rioja), Spanish and Latin American academic repositories | **2000–2026:** Visualizing winner-neuron weight updates in self-organizing networks (`RNA`); Bayesian weight-vector regularization, FPGA visualization multiplexers, and axial slices; low-dimensional slices of loss surfaces and linear mode connectivity analysis in `mezcla de expertos` architectures. |
| **Arabic** *(UN language)* | `الأوزان` (weights) / `دالة الخسارة` (loss function) / `مزيج الخبراء` (mixture of experts) / `تصور الأوزان والدوائر المتفرقة` | `ASJP` (`CERIST`) journal platform, AI interpretability research publications | **2005–2026:** Algebraic formalization of weighted links, aggregation functions, and learning rates in applied modeling and financial auditing (`ASJP`); mechanistic visualization via forced weight zeroing during training to isolate interpretable "sparse circuits" and organizational analysis of `مزيج الخبراء`. |
| **German** *(ext. corpus)* | `Gewichte (Gewichtevektor)` / `Verlustlandschaft` / `Mixture-of-Experts-Architektur` / `Visualisierung` | `SpringerLink`, `Fraunhofer IAIS`, `DLR`, `TU München`, `HAW Hamburg`, `HS Furtwangen` | **2001–2026:** Formalization of weight vectors and early Mixture-of-Experts architectures (`TUM`, `DLR`); visualization of strongly regularized and locally quadratic loss landscapes (`Verlustlandschaft`); graph spatio-temporal Mixture-of-Experts `STGT-MMoE` (`HAW Hamburg`); national large-scale MoE systems design in the `LEAM` study (`Fraunhofer IAIS`). |
| **Korean** *(ext. corpus)* | `가중치 (어텐션 가중치)` / `손실 지형` / `전문가 혼합 모델` / `시각화 (유동 시각화)` | `KCI` (Korea Citation Index), `DBpia`, Korean research groups at `ICLR 2026` | **2018–2026:** Multilayer weight initialization and hybrid weight optimization of foundation models; tracking attention-weight trajectories across data splits (`KCI`); projecting feature weights onto images and visualizing velocity-pressure fields in `PINN`; dynamic 3D Gaussian splatting with Mixture-of-Experts `MoE-GS` (`ICLR 2026`). |
| **Japanese** *(ext. corpus)* | `重み (重み行列)` / `損失地形 (損失関数)` / `混合エキスパート (ルーティング)` / `可視化` | `J-STAGE`, `CiNii`, `IPSJ` (`情報処理学会`), `JSAI` (`人工知能学会`), `NII`, `MIRU`, `JST CRDS` | **2015–2026:** Loss visualization relative to the true theoretical optimum (`IPSJ`); dynamics of escaping sharp minima in `損失地形` and PCA projections; weight-matrix optimization via `CMA-ES`, layer-wise `LRP`, `Grad-CAM`, and AR network visualization; sub-quadratic sparse routing, MoE robustness (`MIRU 2024`), and `JST CRDS 2026` strategic review. |

## Appendix B. Reproducible Program Listings (Python / PyTorch) for All Six Visualization Methods

The six modules below use the standard scientific Python stack (`PyTorch`, `NumPy`, `SciPy`, `Scikit-Learn`, `NetworkX`, `Matplotlib`, `Plotly`) to generate colored 3D surfaces, topological graphs, spectral profiles, and routing maps for every method in Chapters 2–4.

### B.1. Listing for Method 1: Filter-Normalized 3D Loss Landscape and Latent Merge Tree (PyTorch + Plotly 3D)

This module performs filter-wise normalization of orthogonalized directions in weight space, evaluates the 3D loss surface with contour projection, and extracts a topological `Merge Tree` of sublevel sets on a learned latent manifold of model snapshots following `Globscope`.

```python
import copy
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from scipy.spatial.distance import pdist, squareform

def get_filter_normalized_directions(model: nn.Module, seed: int = 42):
    """
    Generates two random directions in weight space and applies Filter-Wise
    Normalization by the Frobenius norm of each output filter/neuron of the reference model.
    """
    torch.manual_seed(seed)
    dir_delta, dir_eta = [], []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        w = param.detach().clone()
        d1 = torch.randn_like(w)
        d2 = torch.randn_like(w)

        if w.ndim >= 2:
            for idx in range(w.shape[0]):
                w_norm = torch.norm(w[idx])
                d1[idx] = d1[idx] * (w_norm / (torch.norm(d1[idx]) + 1e-10))
                proj = torch.sum(d2[idx] * d1[idx]) / (torch.sum(d1[idx] * d1[idx]) + 1e-10)
                d2_orth = d2[idx] - proj * d1[idx]
                d2[idx] = d2_orth * (w_norm / (torch.norm(d2_orth) + 1e-10))
        else:
            w_norm = torch.norm(w)
            d1 = d1 * (w_norm / (torch.norm(d1) + 1e-10))
            d2 = d2 * (w_norm / (torch.norm(d2) + 1e-10))

        dir_delta.append(d1)
        dir_eta.append(d2)

    return dir_delta, dir_eta

@torch.no_grad()
def compute_3d_loss_surface(
    model: nn.Module,
    criterion: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    grid_steps: int = 51,
    span: float = 1.0,
):
    """Computes the 3D loss surface f(alpha, beta) = L(theta* + alpha*delta + beta*eta)."""
    base_model = copy.deepcopy(model).eval()
    base_weights = [p.detach().clone() for p in base_model.parameters() if p.requires_grad]
    dir_delta, dir_eta = get_filter_normalized_directions(base_model)

    alphas = np.linspace(-span, span, grid_steps)
    betas = np.linspace(-span, span, grid_steps)
    loss_grid = np.zeros((grid_steps, grid_steps), dtype=np.float64)

    trainable_params = [p for p in base_model.parameters() if p.requires_grad]
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for p, w0, d1, d2 in zip(trainable_params, base_weights, dir_delta, dir_eta):
                p.copy_(w0 + float(a) * d1 + float(b) * d2)
            outputs = base_model(inputs)
            loss_grid[j, i] = criterion(outputs, targets).item()

    return alphas, betas, loss_grid

def extract_sublevel_merge_tree(latent_coords: np.ndarray, losses: np.ndarray, k_neighbors: int = 6):
    """
    Constructs a topological sublevel-set Merge Tree of losses on a learned latent
    manifold of weight snapshots (Globscope concept).
    Returns indices of local minima, merge saddles, and tree edges.
    """
    n_pts = len(losses)
    dist_mat = squareform(pdist(latent_coords))
    knn_adj = {
        i: np.argsort(dist_mat[i])[1 : k_neighbors + 1].tolist() for i in range(n_pts)
    }

    order = np.argsort(losses)
    parent = {}
    comp_rep = {}
    minima, saddles, tree_edges = [], [], []

    def find_root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    active = set()
    for idx in order:
        parent[idx] = idx
        comp_rep[idx] = idx
        active_nbrs = [nb for nb in knn_adj[idx] if nb in active]
        roots = sorted({find_root(nb) for nb in active_nbrs}, key=lambda r: losses[comp_rep[r]])

        if not roots:
            minima.append(idx)
        elif len(roots) == 1:
            r = roots[0]
            parent[idx] = r
            tree_edges.append((comp_rep[r], idx))
        else:
            saddles.append(idx)
            primary_root = roots[0]
            for r in roots:
                tree_edges.append((comp_rep[r], idx))
                parent[r] = primary_root
            parent[idx] = primary_root
            comp_rep[primary_root] = idx
        active.add(idx)

    return minima, saddles, tree_edges

def render_colored_3d_loss_landscape(alphas, betas, loss_grid, output_html="loss_landscape_3d.html"):
    """Renders an interactive colored 3D surface with contour projection onto the XY plane."""
    fig = go.Figure(
        data=[
            go.Surface(
                x=alphas,
                y=betas,
                z=loss_grid,
                colorscale="Plasma",
                contours_z=dict(show=True, usecolormap=True, project_z=True),
                colorbar=dict(title="Loss L(θ)"),
            )
        ]
    )
    fig.update_layout(
        title="Filter-Normalized 3D Loss Landscape",
        scene=dict(
            xaxis_title="Direction α (normalized)",
            yaxis_title="Direction β (normalized)",
            zaxis_title="Loss L",
        ),
        template="plotly_white",
        width=850,
        height=650,
    )
    fig.write_html(output_html)
    return fig
```

### B.2. Listing for Method 2: k-NN Density Filtration and Topological Mapper Graph for Convolutional Filter Weights

This listing implements the Gabrielsson–Carlsson protocol: centering and unit-normalizing spatial filters, local density filtration $\rho(k, p, X)$, covering the image of two PCA lenses with configurable resolution and `gain`, and plotting a colored `Mapper` graph shaded by filter orientation angle on the primary circle $S^1$.

```python
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

def knn_density_filtration(weights_cloud: np.ndarray, k: int = 200, p: float = 0.30):
    """
    Mean-centers and unit-normalizes spatial filter vectors (e.g., 3x3 -> R^9),
    then selects the densest fraction p by reciprocal distance to the k-th neighbor.
    """
    centered = weights_cloud - weights_cloud.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-10
    X_norm = centered / norms

    k_eff = min(k + 1, len(X_norm))
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(X_norm)
    distances, _ = nbrs.kneighbors(X_norm)
    dk = distances[:, -1]
    density = 1.0 / (dk + 1e-10)

    n_keep = max(10, int(np.floor(p * len(X_norm))))
    core_indices = np.argsort(density)[-n_keep:]
    return X_norm[core_indices], density[core_indices]

def build_weight_mapper_graph(
    X_core: np.ndarray,
    resolution: int = 20,
    gain: float = 3.0,
    cluster_dist_threshold: float = 0.85,
):
    """
    Constructs a topological Mapper(resolution, gain) graph with two PCA lenses
    and coordinate-variance-normalized Euclidean metric.
    """
    var_scale = np.sqrt(np.var(X_core, axis=0, keepdims=True) + 1e-10)
    X_var_norm = X_core / var_scale

    lenses = PCA(n_components=2, random_state=42).fit_transform(X_var_norm)
    overlap = 1.0 - (1.0 / gain)

    mins, maxs = lenses.min(axis=0), lenses.max(axis=0)
    spans = maxs - mins + 1e-10
    step = spans / (resolution - (resolution - 1) * overlap)
    stride = step * (1.0 - overlap)

    G = nx.Graph()
    node_members = {}
    node_id = 0

    for ix in range(resolution):
        x_low = mins[0] + ix * stride[0]
        x_high = x_low + step[0]
        for iy in range(resolution):
            y_low = mins[1] + iy * stride[1]
            y_high = y_low + step[1]

            mask = (
                (lenses[:, 0] >= x_low)
                & (lenses[:, 0] <= x_high)
                & (lenses[:, 1] >= y_low)
                & (lenses[:, 1] <= y_high)
            )
            pts_idx = np.where(mask)[0]
            if len(pts_idx) == 0:
                continue

            if len(pts_idx) == 1:
                labels = np.array([0])
            else:
                clustering = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=cluster_dist_threshold,
                    linkage="single",
                )
                labels = clustering.fit_predict(X_var_norm[pts_idx])

            for cid in np.unique(labels):
                members = set(pts_idx[labels == cid].tolist())
                mean_filter = X_core[list(members)].mean(axis=0)
                gx = np.sum(mean_filter.reshape(3, 3) * np.array([[-1, 0, 1]] * 3))
                gy = np.sum(mean_filter.reshape(3, 3) * np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]))
                angle = float(np.arctan2(gy, gx))

                G.add_node(node_id, size=len(members), angle=angle, mean_filter=mean_filter)
                node_members[node_id] = members
                node_id += 1

    nodes = list(G.nodes())
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if node_members[nodes[i]].intersection(node_members[nodes[j]]):
                G.add_edge(nodes[i], nodes[j])

    return G

def plot_colored_mapper_graph(G: nx.Graph, output_png="tda_mapper_weights.png"):
    """Plots a colored topological Mapper graph shaded by filter phase angle."""
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=160)
    pos = nx.kamada_kawai_layout(G)
    angles = [G.nodes[n]["angle"] for n in G.nodes()]
    sizes = [40 + 6 * G.nodes[n]["size"] for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, alpha=0.35, edge_color="#575B5F", width=1.1, ax=ax)
    nodes_artist = nx.draw_networkx_nodes(
        G,
        pos,
        node_color=angles,
        node_size=sizes,
        cmap="hsv",
        vmin=-np.pi,
        vmax=np.pi,
        edgecolors="#111111",
        linewidths=0.6,
        ax=ax,
    )
    cbar = plt.colorbar(nodes_artist, ax=ax, shrink=0.82)
    cbar.set_label("Spatial filter orientation angle θ₁ (rad)")
    ax.set_title("Topological Mapper Graph of Weight Cloud (Primary Circle S¹ & Cycles)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_png)
    plt.close(fig)
```

### B.3. Listing for Method 3: Spectral Weight-Matrix Diagnostics, Marchenko–Pastur Bounds, and Heavy-Tail Exponent α Estimation

This module computes the empirical spectral density (ESD) of the correlation matrix $X = \frac{1}{N}W^T W$, overlays the analytical Marchenko–Pastur bulk, and estimates the power-law tail exponent $\alpha$ alongside HTSR self-regularization phase classification.

```python
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt

def analyze_layer_esd_and_htsr(weight_matrix: np.ndarray, tail_quantile: float = 0.80):
    """
    Computes the spectrum of weight correlation matrix X = (1/N) W^T W,
    Marchenko-Pastur law bounds, and power-law tail exponent alpha estimate.
    """
    W = np.asarray(weight_matrix, dtype=np.float64)
    if W.shape[0] < W.shape[1]:
        W = W.T
    N, M = W.shape
    Q = N / M

    sigma_sq = float(np.var(W) * N)
    X_corr = (W.T @ W) / N
    evals = np.clip(la.eigvalsh(X_corr), 1e-12, None)

    lambda_minus = sigma_sq * (1.0 - 1.0 / np.sqrt(Q)) ** 2
    lambda_plus = sigma_sq * (1.0 + 1.0 / np.sqrt(Q)) ** 2

    xmin = float(np.quantile(evals, tail_quantile))
    tail = evals[evals >= xmin]
    alpha_hat = 1.0 + len(tail) / (np.sum(np.log(tail / xmin)) + 1e-12)
    log_det_x = float(np.sum(np.log(evals)))

    if alpha_hat < 2.0:
        phase = "Spin-Glass / Overfitting (α < 2)"
    elif 2.0 <= alpha_hat <= 3.0:
        phase = "Moderate Heavy Tail HTSR (2 ≤ α ≤ 3)"
    else:
        phase = "Weak Tail / Random MP Bulk (α > 3)"

    return {
        "evals": evals,
        "Q": Q,
        "sigma_sq": sigma_sq,
        "lambda_minus": lambda_minus,
        "lambda_plus": lambda_plus,
        "xmin": xmin,
        "alpha": float(alpha_hat),
        "log_det_X": log_det_x,
        "phase": phase,
    }

def plot_esd_htsr_diagnostics(report: dict, output_png="rmt_weightwatcher_esd.png"):
    """Plots a two-panel colored ESD chart in linear and Log-Log scales."""
    evals = report["evals"]
    Q, s2 = report["Q"], report["sigma_sq"]
    l_min, l_max = report["lambda_minus"], report["lambda_plus"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7.5), dpi=160)

    ax1.hist(evals, bins=50, density=True, color="#1A73E8", alpha=0.65, label="Empirical ESD")
    lam_grid = np.linspace(max(l_min, 1e-6), l_max, 300)
    mp_pdf = (Q / (2.0 * np.pi * s2 * lam_grid)) * np.sqrt(
        np.maximum(0.0, (l_max - lam_grid) * (lam_grid - l_min))
    )
    ax1.plot(lam_grid, mp_pdf, color="#D93025", lw=2.2, label=f"Marchenko-Pastur Bulk [λ+={l_max:.3f}]")
    ax1.axvline(l_max, color="#D93025", ls="--", lw=1.2)
    ax1.set_xlabel("Eigenvalues λ")
    ax1.set_ylabel("Density ρ(λ)")
    ax1.set_title(f"Spectral Weight Diagnostics: {report['phase']}")
    ax1.legend(frameon=False)

    hist_vals, bin_edges = np.histogram(
        evals, bins=np.logspace(np.log10(evals.min()), np.log10(evals.max()), 40), density=True
    )
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    valid = hist_vals > 0
    ax2.scatter(np.log10(centers[valid]), np.log10(hist_vals[valid]), color="#12B5CB", s=32, label="Log-Log ESD")

    tail_x = np.linspace(report["xmin"], evals.max(), 100)
    c_scale = np.interp(np.log10(report["xmin"]), np.log10(centers[valid]), np.log10(hist_vals[valid]))
    pl_line = c_scale - report["alpha"] * (np.log10(tail_x) - np.log10(report["xmin"]))
    ax2.plot(np.log10(tail_x), pl_line, color="#F538A0", lw=2.3, label=f"Power-law tail α = {report['alpha']:.2f}")
    ax2.set_xlabel("log₁₀(λ)")
    ax2.set_ylabel("log₁₀ ρ(λ)")
    ax2.legend(frameon=False)

    plt.tight_layout()
    plt.savefig(output_png)
    plt.close(fig)
```

### B.4. Listing for Method 4: Multiscale 3D Projection of Network Evolution (M-PHATE) and Trustworthiness, Continuity, Stress-1 Metrics

This module computes a `Multislice PHATE` 3D embedding over a tensor of epoch-wise hidden-unit responses with automatic diffusion-time selection via von Neumann entropy, and evaluates 3D projection geometry fidelity metrics (`Trustworthiness`, `Continuity`, `Stress-1`).

```python
import numpy as np
from sklearn.manifold import MDS, trustworthiness
from sklearn.metrics import pairwise_distances

def compute_multislice_phate_3d(
    activation_trace: np.ndarray,
    interslice_sigma: float = 1.25,
    intraslice_knn: int = 5,
    max_t: int = 30,
):
    """
    Implements 3D Multislice PHATE (M-PHATE) projection on an activation/representation
    tensor of shape (n_epochs, n_units, n_probe_samples).
    """
    n_epochs, n_units, _ = activation_trace.shape

    mean = activation_trace.mean(axis=2, keepdims=True)
    std = activation_trace.std(axis=2, keepdims=True) + 1e-10
    T_norm = (activation_trace - mean) / std

    total_nodes = n_epochs * n_units
    W = np.zeros((total_nodes, total_nodes), dtype=np.float64)

    for tau in range(n_epochs):
        sl = slice(tau * n_units, (tau + 1) * n_units)
        D_intra = pairwise_distances(T_norm[tau])
        sorted_d = np.sort(D_intra, axis=1)
        bw = sorted_d[:, min(intraslice_knn, n_units - 1)] + 1e-10
        K_intra = 0.5 * (
            np.exp(-((D_intra / bw[:, None]) ** 2)) + np.exp(-((D_intra / bw[None, :]) ** 2))
        )
        W[sl, sl] = K_intra

    for unit in range(n_units):
        idx = np.arange(n_epochs) * n_units + unit
        D_inter = pairwise_distances(T_norm[:, unit, :])
        K_inter = np.exp(-(D_inter ** 2) / (interslice_sigma ** 2))
        W[np.ix_(idx, idx)] += K_inter

    P = W / (W.sum(axis=1, keepdims=True) + 1e-12)
    eigvals = np.clip(np.abs(np.linalg.eigvals(P)), 1e-12, 1.0)

    entropies = []
    for t in range(1, max_t + 1):
        p_t = eigvals ** t
        p_t = p_t / np.sum(p_t)
        entropies.append(-np.sum(p_t * np.log(p_t + 1e-12)))
    entropies = np.array(entropies)

    t_vals = np.arange(1, max_t + 1, dtype=np.float64)
    line_vec = np.array([t_vals[-1] - t_vals[0], entropies[-1] - entropies[0]])
    line_vec /= np.linalg.norm(line_vec) + 1e-12
    pts = np.stack([t_vals - t_vals[0], entropies - entropies[0]], axis=1)
    proj = np.outer(pts @ line_vec, line_vec)
    t_opt = int(np.argmax(np.linalg.norm(pts - proj, axis=1)) + 1)

    P_t = np.linalg.matrix_power(P, t_opt)
    log_P_t = np.log(np.clip(P_t, 1e-12, None))
    potential_dist = pairwise_distances(log_P_t, metric="euclidean")

    coords_3d = MDS(
        n_components=3, dissimilarity="precomputed", random_state=42, normalized_stress="auto"
    ).fit_transform(potential_dist)

    return coords_3d.reshape(n_epochs, n_units, 3), t_opt

def evaluate_3d_projection_fidelity(X_high: np.ndarray, X_low_3d: np.ndarray, k: int = 10):
    """Computes Trustworthiness, Continuity, and normalized Kruskal Stress-1."""
    tw = float(trustworthiness(X_high, X_low_3d, n_neighbors=k))
    D_high = pairwise_distances(X_high)
    D_low = pairwise_distances(X_low_3d)

    D_h_norm = D_high / (np.linalg.norm(D_high) + 1e-12)
    D_l_norm = D_low / (np.linalg.norm(D_low) + 1e-12)
    stress_1 = float(np.sqrt(np.sum((D_h_norm - D_l_norm) ** 2) / np.sum(D_h_norm ** 2)))

    n = X_high.shape[0]
    ranks_h = np.argsort(np.argsort(D_high, axis=1), axis=1)
    ranks_l = np.argsort(np.argsort(D_low, axis=1), axis=1)
    cont_penalty = 0.0
    for i in range(n):
        true_knn = np.where((ranks_h[i] > 0) & (ranks_h[i] <= k))[0]
        for j in true_knn:
            if ranks_l[i, j] > k:
                cont_penalty += ranks_l[i, j] - k
    norm_c = 2.0 / (n * k * (2 * n - 3 * k - 1))
    continuity = float(1.0 - norm_c * cont_penalty)

    return {"trustworthiness": tw, "continuity": continuity, "stress_1": stress_1}
```

### B.5. Listing for Method 5: Constructing "Token × Channel" 3D Outlier Surfaces and Equivalent SmoothQuant Scale Migration

This module calibrates the per-channel smoothing vector $\mathbf{s}$, verifies mathematical equivalence of the linear operator prior to quantization, and renders four colored 3D amplitude surfaces of activations and weights before and after outlier migration.

```python
import numpy as np
import torch
import matplotlib.pyplot as plt

def apply_smoothquant_migration(
    activations: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.50,
    eps: float = 1e-6,
):
    """
    Migrates outlier dynamic range from activations X [T, C_in]
    onto weight matrix W [C_out, C_in] via SmoothQuant with exponent alpha.
    """
    act_max = activations.abs().amax(dim=0).clamp(min=eps)
    w_max = weight.abs().amax(dim=0).clamp(min=eps)

    scales = (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=eps)
    smoothed_act = activations / scales.unsqueeze(0)
    smoothed_weight = weight * scales.unsqueeze(0)

    ref_out = activations @ weight.T
    new_out = smoothed_act @ smoothed_weight.T
    max_diff = float((ref_out - new_out).abs().max().item())

    return smoothed_act, smoothed_weight, scales, max_diff

def plot_3d_quantization_outlier_surfaces(
    X_raw: np.ndarray,
    W_raw: np.ndarray,
    X_smooth: np.ndarray,
    W_smooth: np.ndarray,
    output_png="smoothquant_3d_surfaces.png",
):
    """Plots 4 paired colored 3D surfaces of activation and weight amplitudes."""
    fig = plt.figure(figsize=(11, 8.5), dpi=160)
    panels = [
        (np.abs(X_raw), "1. Raw Activations |X| (outlier ridges)", "coolwarm", 1),
        (np.abs(X_smooth), "2. Smoothed Activations |X̂| (SmoothQuant)", "viridis", 2),
        (np.abs(W_raw), "3. Raw Weights |W| (flat relief)", "viridis", 3),
        (np.abs(W_smooth), "4. Scaled Weights |Ŵ| (absorbed scale)", "coolwarm", 4),
    ]

    z_cap = float(np.max(np.abs(X_raw)))
    for mat, title, cmap_name, pos in panels:
        ax = fig.add_subplot(2, 2, pos, projection="3d")
        rows, cols = mat.shape
        ch_grid, row_grid = np.meshgrid(np.arange(cols), np.arange(rows))
        ax.plot_surface(
            ch_grid,
            row_grid,
            mat,
            cmap=cmap_name,
            linewidth=0,
            antialiased=True,
            alpha=0.92,
        )
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlabel("Input channel j")
        ax.set_ylabel("Token / Out channel")
        ax.set_zlabel("Magnitude")
        ax.set_zlim(0, z_cap * (1.0 if pos == 1 else 0.35))

    plt.tight_layout()
    plt.savefig(output_png)
    plt.close(fig)
```

### B.6. Listing for Method 6: Simulation and Visualization of MoE Routing (Sigmoid Affinity, DeepSeek-V3 Thermostat Balancing, Layer Heatmaps, and 3D Expert Weight Projection)

This module implements a sparse MoE layer with one shared expert, sigmoid centroid scoring, and gradient-free thermostat bias updates $b_i$ (alongside the complementary sequence-wise balance term $\mathcal{L}_{\text{Bal}}$), generates `MixtureKit`-style colored HTML token routing markup, and builds a composite panel pairing a layer load heatmap with a `PCA-3D` projection of expert weight space.

```python
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

class AuxiliaryLossFreeMoELayer(nn.Module):
    """
    Sparse MoE layer with 1 shared expert, N_r routed experts,
    sigmoid affinity, and gradient-free thermostat bias balancing (DeepSeek-V3).
    """

    def __init__(self, hidden_dim: int = 128, expert_dim: int = 64, n_routed: int = 16, top_k: int = 2):
        super().__init__()
        self.n_routed = n_routed
        self.top_k = top_k
        self.centroids = nn.Parameter(torch.randn(n_routed, hidden_dim) * 0.05)
        self.register_buffer("routing_bias", torch.zeros(n_routed))

        self.shared_expert = nn.Sequential(
            nn.Linear(hidden_dim, expert_dim), nn.SiLU(), nn.Linear(expert_dim, hidden_dim)
        )
        self.routed_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, expert_dim), nn.SiLU(), nn.Linear(expert_dim, hidden_dim)
                )
                for _ in range(n_routed)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, seq_balance_alpha: float = 0.0001):
        affinities = torch.sigmoid(hidden_states @ self.centroids.T)
        biased_scores = affinities + self.routing_bias.unsqueeze(0)

        _, topk_indices = torch.topk(biased_scores, k=self.top_k, dim=-1)
        selected_affinities = torch.gather(affinities, dim=-1, index=topk_indices)
        gate_weights = selected_affinities / (selected_affinities.sum(dim=-1, keepdim=True) + 1e-10)

        # Weak sequence-wise complementary balance term L_Bal (alpha = 0.0001)
        n_tok = hidden_states.shape[0]
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.n_routed).float()
        f_i = (self.n_routed / float(self.top_k * n_tok)) * counts
        norm_aff = affinities / (affinities.sum(dim=-1, keepdim=True) + 1e-10)
        p_i = norm_aff.mean(dim=0)
        comp_balance_loss = seq_balance_alpha * torch.sum(f_i * p_i)

        out = hidden_states + self.shared_expert(hidden_states)
        for slot in range(self.top_k):
            exp_ids = topk_indices[:, slot]
            weights = gate_weights[:, slot].unsqueeze(-1)
            for eid in torch.unique(exp_ids):
                mask = exp_ids == eid
                out[mask] = out[mask] + weights[mask] * self.routed_experts[int(eid)](hidden_states[mask])

        return out, topk_indices.detach(), gate_weights.detach(), comp_balance_loss

    @torch.no_grad()
    def update_thermostat_bias(self, topk_indices: torch.Tensor, gamma: float = 0.001):
        """Updates biases b_i outside the gradient graph based on empirical expert load."""
        n_tokens = topk_indices.shape[0]
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.n_routed).float()
        fair_share = (n_tokens * self.top_k) / float(self.n_routed)
        overload = counts > fair_share
        underload = counts < fair_share
        self.routing_bias[overload] -= gamma
        self.routing_bias[underload] += gamma
        return (counts / (fair_share + 1e-10)).cpu().numpy()

def export_mixturekit_colored_tokens_html(tokens: list, primary_experts: np.ndarray, palette=None):
    """Generates MixtureKit-style colored HTML token routing markup."""
    if palette is None:
        palette = ["#1A73E8", "#12B5CB", "#FA903E", "#F538A0", "#81C995", "#C58AF9", "#FCC934", "#D93025"]
    spans = []
    for tok, eid in zip(tokens, primary_experts):
        color = palette[int(eid) % len(palette)]
        spans.append(
            f'<span style="background:{color}26; border-bottom:3px solid {color}; '
            f'padding:2px 5px; margin:2px; border-radius:3px; font-family:monospace;" '
            f'title="Expert {int(eid)}">{tok}<sub>E{int(eid)}</sub></span>'
        )
    return '<div style="line-height:2.2;">' + " ".join(spans) + "</div>"

def plot_moe_routing_and_3d_expert_weights(
    layer_loads: np.ndarray,
    moe_layer: AuxiliaryLossFreeMoELayer,
    domain_ids: np.ndarray,
    output_png="moe_routing_and_3d_weights.png",
):
    """
    Plots a composite colored panel: left — per-layer expert load heatmap
    (collapse diagnostics), right — 3D PCA projection of routed expert weights.
    """
    fig = plt.figure(figsize=(11.5, 5.2), dpi=160)

    ax1 = fig.add_subplot(1, 2, 1)
    im = ax1.imshow(layer_loads, aspect="auto", cmap="RdYlBu_r", vmin=0.0, vmax=2.0)
    cbar = plt.colorbar(im, ax=ax1)
    cbar.set_label("Normalized expert load f_i (1.0 = ideal)")
    ax1.set_xlabel("Routed expert index")
    ax1.set_ylabel("Transformer layer index")
    ax1.set_title("MoE Load Heatmap (Collapse Diagnostics)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    flat_weights = []
    for exp in moe_layer.routed_experts:
        vec = torch.cat([p.detach().flatten().cpu() for p in exp.parameters()]).numpy()
        flat_weights.append(vec)
    W_mat = np.stack(flat_weights, axis=0)
    coords_3d = PCA(n_components=3, random_state=42).fit_transform(W_mat)

    ax2.scatter(
        coords_3d[:, 0],
        coords_3d[:, 1],
        coords_3d[:, 2],
        c=domain_ids,
        cmap="tab10",
        s=75,
        edgecolors="#111111",
        depthshade=True,
    )
    for idx, (x, y, z) in enumerate(coords_3d):
        ax2.text(x, y, z, f" E{idx}", fontsize=7.5)
    ax2.set_title("3D PCA Projection of Expert Weight Space")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")

    plt.tight_layout()
    plt.savefig(output_png)
    plt.close(fig)
```

## Appendix C. Engineering Matrix of Visualization Method Selection, Complexity, and System Observability Metrics

To choose the optimal visual diagnostics method in research and production pipelines, spatial operators, asymptotic complexity, color schemes, and target failure indicators (SLOs) are consolidated below.

| Visualization Method | Space Operator & Dimensionality | Computational Complexity | Color Encoding Standard | Diagnosed Pathologies & Operational Metrics (SLO) |
| --- | --- | --- | --- | --- |
| **Method 1.** Filter-Normalized 3D Loss Landscape & `Globscope` | $\mathbb{R}^D \to \mathbb{R}^2 \times \mathbb{R}_+$ (local grid $G \times G$) or AE manifold $\mathcal{M} \subset \mathbb{R}^3$ + `Merge Tree` | $\mathcal{O}(G^2 \cdot C_{\text{fwd}})$ for grid (10,000 forward passes at 100 × 100); $\mathcal{O}(E_{\text{snap}} \cdot D)$ for training AE on epoch snapshots | Continuous loss-height scale (deep blue in minimum valleys to red on saddle barriers) | Sharp poor-generalization minima, high energy barriers during model merging, broken `re-basin` permutation symmetries. |
| **Method 2.** Topological Weight Analysis (`TDA Mapper` / $H_1$ Homology) | Filter cloud $X \subset \mathbb{R}^d \to X(k,p) \to$ simplicial `Mapper` graph / $H_0, H_1$ barcodes | $\mathcal{O}(M^2 d)$ or $\mathcal{O}(M \log M)$ with $k$-d tree for $k$-NN density filtration + local bin clustering | Cyclic scale of filter orientation phase angle $\theta_1 \in [-\pi, \pi]$ or $H_1$ cycle lifetime | Fragmentation of the primary circle $S^1$ and secondary Klein-bottle cycles, loss of topological weight simplicity and test accuracy drop. |
| **Method 3.** RMT Spectral Diagnostics (`WeightWatcher` / HTSR) | Layer matrix $W \in \mathbb{R}^{N \times M} \to$ spectrum $X = \frac{1}{N}W^T W$ in $(\log_{10}\lambda, \log_{10}\rho(\lambda))$ axes | $\mathcal{O}(N M^2)$ per-layer eigendecomposition (**requires no data** and no forward passes) | Discrete phase scale by exponent $\alpha$: blue/green ($2 \le \alpha \le 3$), gray ($\alpha > 3$), red ($\alpha < 2$) | Spin-glass overfitting ($\alpha < 2$), undertrained noise inside Marchenko–Pastur bulk [0.0858, 2.9142] at $Q=2$, deviation from $\lvert\det X\rvert = 1$. |
| **Method 4.** Multiscale `M-PHATE` & 3D Expert Weight Projections | Trajectory tensor $\mathbf{T} \in \mathbb{R}^{n \times m \times p} \to \mathbb{R}^3$ or expert pool $\mathbb{R}^{E \times D_e} \to \mathbb{R}^3$ (`PCA-3D`) | $\mathcal{O}((nm)^2 p + (nm)^3)$ for full spectral `M-PHATE`; $\mathcal{O}(E^2 D_e)$ for exact `PCA-3D` of expert bank | Gradient by epoch $\tau$; categorical color by layer, active class, or expert specialization domain | Catastrophic forgetting on task switches, low inter-neuron heterogeneity (noise memorization), orthogonality of visual tokens ($\to$ 90°), neighborhood tearing in `t-SNE` at small $E$. |
| **Method 5.** 3D Outlier Surfaces & `SmoothQuant` Migration | Paired surfaces $(\text{Token}, \text{Channel}, \lvert\mathbf{X}\rvert)$ and $(\text{Out. channel}, \text{Channel}, \lvert\mathbf{W}\rvert)$ pre/post scaling $\mathbf{s}$ | $\mathcal{O}(T C_{\text{in}} + C_{\text{out}} C_{\text{in}})$ to calibrate vector $\mathbf{s}$ and render 4 surfaces | Blue-teal plateau on normal channels vs. bright red outlier ridges ($\sim 100\times$) in $\sim 1\%$ channels (`coolwarm` / `viridis`) | Stationary activation outlier ridges breaking `W8A8`; tuning migration strength $\alpha \in [0.5, 0.75]$ for lossless `INT8` / `FP8` quantization. |
| **Method 6.** MoE Routing Tracing (`MixtureKit`, `DeepSeek-V3`, `MoE-GS`) | Token stream $T \times L \times K_r$, load matrices $L \times N_r$, and 3D Gaussian clouds $(x, y, z, t) \to \mathcal{S}_t$ | $\mathcal{O}(T L N_r)$ for router scores + $\mathcal{O}(N_r)$ per gradient-free bias $b_i$ update step | Categorical palette of expert indices on tokens and 3D scenes; diverging scale around $f_i = 1.0$ on layer map | Expert collapse, selective deadlock, local router boundary instability, rising `token-drop rate`, `All-to-All` network skew, and straggler nodes. |

## Appendix D. Implementation Matrix in `basalt` and `BasaltMac` (Static & Dynamic Analysis, [#1429](https://github.com/goodmai/basalt/issues/1429))

The table below maps all six visualization methods of this monograph to existing and planned `basalt` modules, `Model X-Ray (Glass-Box)` / `xray (glassbox)` REST endpoints in `BasaltServer`, and native views in `BasaltMac` (`BasaltApp` + `BasaltAppCore`), tracked in [issue #1429](https://github.com/goodmai/basalt/issues/1429). In accordance with `basalt`'s decoupled architecture, `BasaltMac` acts strictly as a REST/SSE client without directly importing `BasaltInference` or touching MLX tensors.

| Monograph Method | Analysis Mode | Existing Anchors in `basalt` | Proposed APIs (`BasaltServer`) & UI (`BasaltMac`, [#1429](https://github.com/goodmai/basalt/issues/1429)) | Status |
| --- | --- | --- | --- | --- |
| **Method 1.** Filter-Normalized 3D Loss Landscapes & `Globscope` (`Merge Tree`) | **Static** (post-training audit & checkpoint merging) | `TinyModel.make(_:)` (`Tests/BasaltTests/Fixtures/TinyModels.swift`), merging & permutation-alignment modules (`Monograph 4`) | `POST /v1/xray/loss-landscape` + interactive Metal/SceneKit 3D surface viewer with `Plasma` contours and merge-tree overlay to inspect saddle barriers before MoE merging | Planned ([#1429](https://github.com/goodmai/basalt/issues/1429)) |
| **Method 2.** Topological Data Analysis (`TDA Mapper` / $H_0, H_1$ Barcodes) | **Static** (filter/weight cloud structure) | `TensorTopologyScanner` (`BSL-101`), `XrayController` (`Sources/BasaltServer/REST/XrayController.swift`) | `POST /v1/xray/tda-mapper` + phase-colored `Mapper` graph (`hsv`, $\theta_1 \in [-\pi, \pi]$) and Swift Charts $H_0 / H_1$ persistent homology barcodes in `BasaltMac` | Planned ([#1429](https://github.com/goodmai/basalt/issues/1429)) |
| **Method 3.** RMT Spectral Geometry (`WeightWatcher` / HTSR, $\alpha$, Marchenko–Pastur) | **Static** (**data-free** weight-matrix audit) | `GET /v1/xray/inspect` (`XrayController`), `BasaltCore` | `POST /v1/xray/rmt-spectrum` + dual-panel linear and log-log ESD charts in Swift Charts, phase badges ($\alpha > 3$, $2 \le \alpha \le 3$, $\alpha < 2$), and layer-wise MoE per-expert $\alpha_e$ strip | Planned ([#1429](https://github.com/goodmai/basalt/issues/1429)) |
| **Method 4.** Multiscale `M-PHATE` & `PCA-3D` vs `t-SNE` Metric Guard | **Dynamic** (checkpoint evolution & expert embeddings) | `POST /v1/xray/depth` (`XrayController`), `Trace` / `ForwardProbe` | `POST /v1/xray/trajectory-3d` + `M-PHATE` epoch scrubber and automatic faithfulness guard (`Trustworthiness`, `Continuity`, `Stress-1`) warning against `t-SNE` distortion on compact expert pools | Planned ([#1429](https://github.com/goodmai/basalt/issues/1429)) |
| **Method 5.** 3D Outlier Surfaces & `SmoothQuant` / `AWQ` / `FP8` / `MACaQ` Migration | **Static** (quantization & activation calibration) | `POST /v1/xray/outliers` (`OutlierProfileRequest`), `QuantizationTarget` (`MACaQ`, `MXFP4`, `NVFP4`), `/v1/models/convert*`, `ConvertModelSheet` (`Sources/BasaltApp/Library/ConvertModelSheet.swift`) | Extend `/v1/xray/outliers` with paired `Token × Channel` ($\lvert\mathbf{X}\rvert$) and `OutChannel × InChannel` ($\lvert\mathbf{W}\rvert$) pre/post-smoothing surfaces + 4-panel 3D outlier migration previewer in `ConvertModelSheet` | Partial (`outliers` + `ConvertModelSheet`) / Expanded in [#1429](https://github.com/goodmai/basalt/issues/1429) |
| **Method 6.** Live MoE Routing Tracing, Thermostat Bias $b_i$ & `MoE-GS` / `3D-MoE` | **Dynamic** (live inference stream & 3D scenes) | `GET /api/v1/stats`, `GET /v1/telemetry/frontier` (`FrontierTelemetryResponse`), `ExpertTelemetry` (`Sources/BasaltCore/ExpertTelemetry.swift`), `ResidentExpertRoutingTap` (`Sources/BasaltInference/ResidentExpertRouting.swift`), `MonitorView` (`Sources/BasaltApp/Monitor/MonitorView.swift`), `InspectorView` | Live `MixtureKit`-style token expert ribbon in `InspectorView`, diverging $f_i = 1.0$ `Layer × Expert` heatmap in `MonitorView`, cache/`All-to-All` skew telemetry, and optional `(x, y, z, t)` 3D viewport for `MoE-GS` / `3D-MoE` | Partial (`ExpertTelemetry` + `ResidentExpertRoutingTap`) / GUI in [#1429](https://github.com/goodmai/basalt/issues/1429) |
