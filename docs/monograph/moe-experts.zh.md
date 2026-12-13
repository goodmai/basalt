# Mixture-of-Experts 模型中专家的提取、约简与跨架构迁移：同步机制与路由器校准

稀疏门控混合专家（Sparsely-Gated Mixture-of-Experts, SMoE）架构能够在每个 token 计算开销保持固定的前提下，将语言模型与多模态 Transformer 的容量扩展至数千亿乃至万亿级参数，但同时也带来了显著的访存与计算不对称性：在每层包含 256 个专家的细粒度模型中，路由子网络占据了高达 89.6% 的总权重（359.52 亿参数中的 322.12 亿参数），而每个 token 仅激活 3.1% 的专家参数，从而形成 32:1 的访存计算比。本专著系统梳理了截至 2026 年 12 月，在同构与异构架构中进行专家提取、剪枝（删除）、合并与迁移的数学机制、算法及工程协议，以及权重同步、激活频率同步和路由器（门控网络）校准方法。本分析基于联合国六种正式工作语言的同行评审论文与学术预印本：NeurIPS、ICLR、ICML、ACL 和 EMNLP（2022–2026 年）的英文文献库；《计算机研究与发展》（*Journal of Computer Research and Development*）、《自动化学报》、《软件学报》上的中文系统研究以及 DeepSeek、Qwen 和 GLM 系列的技术报告；《ИСП РАН 汇刊》（*Труды ИСП РАН*）上的俄文论文及 GigaChat 4 混合模型开发团队的架构文献；HAL 开放档案库、CNRS 及 CORIA-TALN 会议的法文文献；SEPLN/IberLEF 学会与 BSC 生态系统的西班牙文出版物；以及阿拉伯语学术文献与 MBZUAI、KAUST 和 SDAIA 等研究中心的成果。

综合 2024–2026 年间的理论评估与实验数据，可以归纳出专家模型工程中的四项核心规律。第一，在细粒度 SMoE 中，结合激活范数与门控权重的一步式专家剪枝（`REAP`、`MAN`、`DO-ACP`、`OptEP`）在编程与数学等生成式任务上系统性地优于朴素权重合并：合并操作剥夺了路由器独立调制子网络的能力，并引入了与路由策略方差 $\operatorname{Var}[r(x)]$ 成正比的不可消除误差，导致深层（后期层）功能子空间分布离散度出现高达 100 倍的坍缩。第二，在删除或停用专家时，存在一条严格的**已训练尺度规则**（*Trained Scale Rule*）：在未经 TopK 后重归一化训练的模型（`DeepSeek-V2-Lite`、`OLMoE`）中强制将存活专家的权重重归一化至总和为 1，会破坏其与残差流（residual stream）之间的幅值平衡，导致困惑度（perplexity）从 17.21 飙升至 258 621.64；而在已归一化架构（`Qwen3`、`Granite`、`Moonlight`）中若放弃重归一化，则会人为削弱专家分支的贡献。

第三，在激进压缩之后，仅对路由器参数进行孤立校准（`Router-Only FT` 或 `Router-Only KD`）虽然能够修正混合权重偏移（$e_{\text{route}}^p$），但在子网络参数冻结的情况下无法消除丢失专家路径所带来的功能畸变（$e_{\text{path}}^p$）：在涵盖 28 个基准测试的等资源对比实验中，仅微调路由器平均仅带来 +0.08...+0.13 个百分点（п.п.）的准确率恢复，而联合微调所有存活权重（`Full FT`）或进行逐层重建（`EWU`）则可实现 +2.78...+3.49 个百分点的提升。第四，在宽度与深度不同的模型之间进行异构跨架构迁移时，信息论视角下的参数可迁移性审计（2026 年 12 月）表明，不借助成对激活或教师模型输出的静态权重投影，往往退化为接收端模型侧的正则化效应：在 `Qwen → Llama` 迁移路径上，完整方案相对基线模型取得了 +12.86 的宏平均 F1 提升，但对照组中将目标供体替换为来自无关任务的同秩有效适配器后，结果仅变化 +0.19 宏平均 F1（95% 置信区间为 -1.67 至 +2.05，跨越零点）；因此，可验证的跨家族迁移依赖于基于正交 Procrustes 的成对激活对齐（`THESEUS`）、布朗距离相关性（`BDC-Merge`）或最优传输（`Transport and Merge`）。

## 第一章 稀疏混合专家的架构基础与联合国多语种文献库

### 1.1. 联合国正式工作语言中的多语种人工智能研究版图（2022–2026）

基础模型研究的去中心化在联合国全部六种正式工作语言中催生了互补的学术流派与成熟术语体系。以 arXiv 预印本以及 NeurIPS、ICLR、ICML、ACL 和 EMNLP 会议论文集为主体的英文文献确立了重要性评估、协同剪枝（`REAP`、`OptEP`、`PRIME`、`DPMA`、`MESA`）、`MoE-to-Dense` 转换以及跨架构子空间传输的数学基础。中文学术期刊文献——尤其是《计算机研究与发展》（2025 年，第 62 卷，第 5 期，第 1164–1189 页，《大模型时代的混合专家系统优化综述》）中 Shi Hongzhi 等人的综述、《软件学报》（2025 年，第 36 卷，第 11 期，第 5213–5226 页）中 Zhang Yunqiu 与 Yin Ce 关于参数突变下 MoE 推理优化的研究、《自动化学报》（2026 年，第 52 卷，第 4 期与第 8 期）关于 LoRA 专家动态合并与路由负载均衡的论文，以及围绕 Multi-head Latent Attention (MLA) 与“1 个共享专家 + 256 个路由专家”结构协同设计的行业成果——则聚焦于细粒度 FFN 切分、无辅助损失（auxiliary-loss-free）负载均衡，以及通过 CXL 互联与混合卸载突破显存瓶颈。

在俄文学术与工业界文献中，研究沿着两个方向推进：一是对经典及深度混合专家的数学分析（发表于 Math-Net.ru、CyberLeninka 与 ИСП РАН 平台），二是大规模混合 MoE 系统的工程构建。在《ИСП РАН 汇刊》（*Труды ИСП РАН*，2026 年，第 38 卷，第 6 辑，第 1 部分，第 123–138 页）中，D. R. Poymanov 形式化了面向 MoE 的 GPTQ 训练后量化改进方案，内容包括构建高熵多域校准集、利用路由器系数 $G_i(x)$ 对 Hessian 矩阵加权，以及基于专家敏感度指标的 INT2/INT3 混合精度分配，从而在生成质量损失极小的情况下将 `Qwen3-30B-A3B` 与 `Mixtral-8x7B` 压缩至平均 2.8 bit。根据 Sber 开发团队发表于 Habr 的技术报告（2026 年，AIRI 研究人员参与了计算内核与智能体数据研发），开源系列 `GigaChat 4`（包含 370 亿与 7080 亿参数模型，原生上下文长度最高达 100 万 token）融合了 Gated DeltaNet (GDN) 循环层、结合稀疏机制 DSA 的潜在注意力 MLA 以及 MoE 层（192 或 256 个路由专家加 1 个共享专家，采用 Top-8 选择），并在强化学习（RL）中采用路由回放机制 `R3` 以实现轨迹同步。

法文文献库（HAL 开放科学档案库、CNRS 实验室、Sorbonne Université、INRIA、CORIA-TALN 2025 与 RÉCITAL/TALN 2026 会议，以及 OQLF 人工智能规范词典）着重发展信息论路由与生成式混合专家：`MOSAIC` 系统（Dubois, Piantanida, Yvon, CORIA-TALN 2025）通过极小化极大 Kullback–Leibler 遗憾值与最大化条件互信息，在语言模型集成上推导出最优路由器权重；而 `GZSL-MoE` 架构（Alboody et al., HAL 2025）则将稀疏专家层（8 个专家，Top-2 选择）嵌入生成器与判别器中，用于 3D LiDAR 点云的零样本分割。西班牙文研究（SEPLN 与 IberLEF 2020–2026 会议、Dialnet、UNED、UPV 档案库以及 Barcelona Supercomputing Center 模型）聚焦于应用导向的多编码器与多语言 MoE：在 IberLEF/SEPLN 2026 的 WomenHelp 竞赛中，Algarra 与 Gimeno（BBVA AI Factory）提出了轻量级架构 `MoECORN`，通过投影层、全局残差分支以及特定阈值的 Softmax 路由器，将 10 个不同规模的预训练 Transformer（包括 `BSC-LT/ModernBERT`，宽度从 384 到 1024）整合在一起。在阿拉伯语研究领域及中东科研中心（阿联酋 MBZUAI 大学、沙特阿拉伯 KAUST 与 SDAIA/HUMAIN、Shamra Academia 学术索引及 Hyper.ai 阿拉伯语技术综述），研究者构建了可从任意检查点组装 MoE 的模块化框架 `MixtureKit`（Chamma, El Herraoui, Shang, MBZUAI, ACL 2026，已在阿拉伯语-拉丁字母语码转换任务中验证）和主权级阿英双语模型（`Jais 2` 8B/70B、`ALLaM`），同时也积极引入跨语言神经元级专家提取方法（例如在拉巴特 EACL 2026 上发表的 `NeuronMoE` / `نيورون موي`，Li & Yanaka）。

| 概念 / 机制 | 俄语 (RU) | 英语 (EN) | 中文 (ZH) | 法语 (FR) | 西班牙语 (ES) | 阿拉伯语 (AR) |
| --- | --- | --- | --- | --- | --- | --- |
| **混合专家** | Разреженная смесь экспертов | Sparsely-Gated Mixture-of-Experts (SMoE) | 稀疏混合专家模型 | Mélange d'experts parcimonieux | Mezcla de expertos dispersa | خليط الخبراء المتفرق / مزيج الخبراء |
| **专家剪枝（删除）** | Прунинг / отсечение экспертов | Expert pruning / dropping | 专家剪枝 | Élagage d'experts | Poda de expertos | تقليم الخبراء |
| **专家合并** | Слияние / объединение экспертов | Expert merging / fusion | 专家合并 / 参数融合 | Fusion d'experts | Fusión de expertos | دمج النماذج / الخبراء |
| **路由器（门控）** | Маршрутизатор / роутер / шлюзовая функция | Router / gating network | 路由网络 / 门控网络 | Routeur / mécanisme de porte | Mecanismo de enrutamiento | آلية التوجيه / الموجّه |
| **负载均衡** | Балансировка нагрузки экспертов | Load balancing (AL-LB / ALF-LB) | 路由负载均衡 | Équilibrage de charge | Equilibrio de carga | موازنة الحمل وتوجيه الرموز |
| **权重对齐与同步** | Выравнивание и синхронизация весов | Weight alignment / permutation matching | 权重对齐 / 神经元对齐 | Alignement des poids | Alineación de pesos | مواءمة الأوزان والمعلمات |
| **升级改造 / 稠密化压缩** | Модернизация плотной модели в MoE / сжатие в плотную | Sparse upcycling / MoE-to-Dense downcycling | 稠密升级改造 / 稠密化蒸馏 | Conversion dense-vers-MoE | Conversión denso a MoE | تحويل النماذج الكثيفة إلى مزيج خبراء |

   
### 1.2. SMoE 层的形式化定义：粗粒度、细粒度与混合拓扑

在具有 $L$ 层的 Transformer 中，第 $l \in \{1, \dots, L\}$ 层的标准稠密前馈网络（FFN）块被替换为由 $N_r$ 个路由专家 $\{E_{l,i}^{(r)}\}_{i=1}^{N_r}$ 组成的专家池、可选的 $N_s \ge 0$ 个常驻激活共享专家 $\{E_{l,m}^{(s)}\}_{m=1}^{N_s}$ 以及路由器 $G_l$。在现代语言模型中，每个专家均为一个输入维度为 $d$、中间维度为 $d_{\text{expert}}$ 的门控 SwiGLU 块，由三个矩阵 $W_{\text{gate}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$、$W_{\text{up}}^{(i)} \in \mathbb{R}^{d_{\text{expert}} \times d}$ 和 $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times d_{\text{expert}}}$ 参数化：

$E_{l,i}(x) = \left( \operatorname{SiLU}\!\left(x W_{\text{gate}}^{(i)\top}\right) \odot \left(x W_{\text{up}}^{(i)\top}\right) \right) W_{\text{down}}^{(i)\top}, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$根据 token 的隐状态表示 $x_{l,t} \in \mathbb{R}^d$，线性路由器计算 logits 向量 $z_{l,t} = W_{r,l} x_{l,t} \in \mathbb{R}^{N_r}$，其中矩阵 $W_{r,l} \in \mathbb{R}^{N_r \times d}$ 的各行充当专家质心。将 logits $z_{l,t}$ 转化为激活索引集合 $\mathcal{K}_{l,t}$（$|\mathcal{K}_{l,t}| = k$）及混合权重 $g_{l,t,i}$ 的语义构成了三大架构家族，它们之间的差异直接决定了删除、迁移与重路由操作的正确性。

第一类家族采用 **TopK-then-Softmax（先 TopK 后 Softmax）** 机制（`Mixtral-8x7B` 及经典的稀疏升级改造配置）：首先选取 $\mathcal{K}_{l,t} = \operatorname{TopK}(z_{l,t}, k)$，随后仅在选中的 $k$ 个 logits 上计算 Softmax，$g_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j \in \mathcal{K}_{l,t}} \exp(z_{l,t,j})}$。在此模式下，激活权重之和恒等于 1，这保证了当 $k > 1$ 时在升级改造（upcycling）的第零步与稠密供体模型功能完全一致，但忽略了被丢弃 logits 的绝对概率质量。第二类家族采用 **Softmax-then-TopK（先 Softmax 后 TopK）** 顺序，在筛选 $\mathcal{K}_{l,t} = \operatorname{TopK}(p_{l,t}, k)$ 之前先在整个专家库上计算分布 $p_{l,t,i} = \frac{\exp(z_{l,t,i})}{\sum_{j=1}^{N_r} \exp(z_{l,t,j})}$，该家族进一步细分为两个子类型：*未重归一化模型*（`Raw`，如 `OLMoE-1B-7B` 和 `DeepSeek-V2-Lite`），其 $g_{l,t,i} = p_{l,t,i}$ 且专家分支总权重严格小于 1（$m_{\mathcal{K}} = \sum_{i \in \mathcal{K}_{l,t}} p_{l,t,i} < 1$）；以及*重归一化模型*（`Renorm`，如 `Qwen3-30B-A3B`、`Qwen3-235B-A22B`、`IBM Granite`），其权重除以激活池之和 $g_{l,t,i} = \frac{p_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} p_{l,t,j}}$，从而恢复 $m_{\mathcal{K}} = 1$。第三类家族为**带选择偏置的独立 Sigmoid 路由**（`DeepSeek-V3`、`Moonlight`、`GLM-5`、`MiniMax-M2`），通过 $s_{l,t,i} = \sigma(z_{l,t,i}) \in (0, 1)$ 评估每个专家的亲和度，消除了 Softmax 分母中的相互竞争。Top-$k$ 的选取基于带偏置的分数 $s_{l,t,j} + b_{l,j}$（通常还伴有预分组筛选 `n_group` → `topk_group`），而最终门控权重则由原始无偏分数 $s_{l,t,i}$ 经归一化并乘以缩放常数 $c$（即 `routed_scaling_factor`，在 `Moonlight` 中等于 2.446）构成：

$\mathcal{K}_{l,t} = \operatorname{TopK}\!\left(\{s_{l,t,j} + b_{l,j}\}_{j=1}^{N_r},\; k\right), \qquad g_{l,t,i} = c \cdot \frac{s_{l,t,i}}{\sum_{j \in \mathcal{K}_{l,t}} s_{l,t,j} + \varepsilon}, \quad i \in \mathcal{K}_{l,t}$带有残差连接的混合 MoE 层输出将输入向量、常驻激活共享专家（负责累积基础跨领域知识）的贡献，以及所选路由子网络的加权响应相加：

$h'_{l,t} = x_{l,t} + \sum_{m=1}^{N_s} E_{l,m}^{(s)}(x_{l,t}) + \sum_{i \in \mathcal{K}_{l,t}} g_{l,t,i} \, E_{l,i}^{(r)}(x_{l,t})$2024–2026 年间，工业界从粗粒度架构（`Mixtral-8x7B`，每层 8 个完整 FFN 宽度的专家）向细粒度拓扑（`Qwen3`、`DeepSeek-V3`、`Qwen3.8-Flash-Next`、`GigaChat 4`，每层 128–512 个窄专家）的演进，从根本上改变了专家组合的组合容量及其冗余结构。

| 模型 / 系列 | 总参数 / 激活参数 | 层数 ($L$) 与注意力类型 | $d_{\text{model}}$ / $d_{\text{expert}}$ | 专家池 ($N_r + N_s$) 与 $k$ | 门控语义与缩放 |
| --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B-v0.1 / Instruct** | 47B / ~13B | 32 层 (GQA) | 4096 / 14336 | 8 + 0, Top-2 | TopK-then-Softmax（归一化，$\lambda_{\text{aux}} \approx 0.001$） |
| **DeepSeek-V2-Lite** | 16B / ~2.4B | 26 个 MoE 层 (MLA) | 2048 / 1408 | 64 + 2, Top-6 | 无 TopK 后重归一化的 Softmax (`Raw`) |
| **GPT-OSS-20B** | 20B / ~3.6B | 24 层（共 768 个专家） | 2880 / 2880 | 32 + 0, Top-4 | Softmax（过离散模式，$\lambda_{\text{aux}} = 0.9$） |
| **Qwen3-30B-A3B** | 30B / 3.0B（6.25% 专家） | 48 层 (GQA) | 2048 / 768 | 128 + 0, Top-8 | 带 TopK 后重归一化的 Softmax (`Renorm`) |
| **GigaChat 4 37B**（Sber 报告） | 37B / ~3.8B | 32 层 (24 GDN / 8 MLA+DSA) | 2560 / 细粒度 | 192 + 1, Top-8 | 混合路由 + `R3` RL-replay |
| **Qwen3.8-Flash-Next** | ~80B+（4-bit 下为 87.25 GiB） | 48 层 (36 循环层 / 12 full) | 2560 / 640 | 512 + 1, Top-10 | 细粒度归一化路由器 |
| **Qwen3.5-122B-A10B** | 122B / 10B | 48 层 | 细粒度 | 256 + 共享专家, Top-8 | 归一化 Softmax |
| **Qwen3-235B-A22B** | 235B / 22B | 深层 GQA 堆叠 | 细粒度 | 128 + 0, Top-8 | 带 TopK 后重归一化的 Softmax |
| **DeepSeek-V3** | 671B（含 MTP 为 685B）/ 37B | 61 层 (MLA + MTP) | 7168 / 2048 | 256 + 1, Top-8 | Sigmoid + ALF-LB 偏置 $b_i$ + 分组 TopK |
| **GigaChat 4 708B**（Sber 报告） | 708B / ~41B | 64 层 (48 GDN / 16 MLA+DSA) | 7168 / 细粒度 | 256 + 1, Top-8 | GatedNorm, ProRes, logit softcap, `R3` replay |

   对细粒度模型（N = 64 的 `DeepSeek-V2-Lite` 与 N = 128 的 `Qwen3-30B-A3B`）中专家平均输出矩阵 $W^{(l)} = [\mu_1^{(l)}, \dots, \mu_N^{(l)}]^\top \in \mathbb{R}^{N \times d}$ 进行的谱奇异值分解表明，每一层内部均存在高度的线性冗余：所有层的最大稳定秩 $r_{\text{stable}} = \|W^{(l)}\|_F^2 / \|W^{(l)}\|_2^2$ 仅为 **9.3–16.4**，而分布的有效模态数上限也不超过 **21.2–27.2**（冗余度估计为 63–65%）。与此同时，在路由均衡且无死专家的模型中，可以观察到严格的跨域隔离现象：在 256 专家架构中，通用文本（`WikiText`）与程序代码各自 Top-64 专家的重叠率仅为 **0.164**——显著低于随机基线水平 **0.250**，两者 Top-128 专家集合的并集已覆盖 256 个专家中的 198 个，且特化指数随网络深度增加而上升，从第 0 层的 0.135 nat 增长至第 39 层的 0.338 nat。因此，针对单一窄领域裁剪的模型会丧失向其他领域的迁移能力，而要维持多任务通用性，就必须采用兼顾子空间几何结构与领域分布的选择算法。
## 第 2 章 专家筛选与移除：从一阶指标到协同与连续优化

### 2.1. 缩减的理论困境：剪枝保留流形与合并导致坍缩的对立

层专家池从 $N$ 个训练后缩减至目标预算 $K_{\text{ret}} = \lfloor r N \rfloor$，依赖于对参数和路由槽位执行的三种基本操作：**移除（剪枝）**专家并在路由器中掩码其槽位、将多个专家的参数**合并（merging）**为单一模块，以及**槽位替换或吸收（slot replacement / absorption）**——即移除权重矩阵，但将路由槽位重定向到保留下来的专家或紧凑近似器。

早期的 MoE 压缩研究普遍认为，专家合并（`MC-SMoE`、`HC-SMoE`、`EEP`）优于剪枝，因为它保留了次要子网络的平均表示，并在困惑度和多项选择测试（MCQA）上表现出增益。Lasby 等人（`REAP`，2025/2026）对均方重构误差 $E = \|h(x) - \hat{h}(x)\|_2^2$ 进行了解析对比，揭示了在生成任务和细粒度 SMoE 上出现相反表现的原因。

在归一化层（$\sum_{k \in T(x)} g_k(x) = 1$）中将一对专家 $(f_i, f_j)$ 基本缩减为单个模块时，移除专家 $j$ 会得到重归一化输出 $\bar{h}(x) = \sum_{k \neq j} \frac{g_k(x)}{1 - g_j(x)} f_k(x)$，而单步合并则用函数 $\tilde{f}(x)$ 替换该专家对并对其门控权重求和：$\tilde{h}(x) = (g_i(x) + g_j(x))\tilde{f}(x) + \sum_{k \neq i,j} g_k(x) f_k(x)$。若在满足 $g_i(x) + g_j(x) > 0$ 的 token 集合上定义局部输入相关混合系数 $r(x) := \frac{g_i(x)}{g_i(x) + g_j(x)} \in [0, 1]$，则该专家对的原始贡献可写作：

$g_i(x) f_i(x) + g_j(x) f_j(x) = \big(g_i(x) + g_j(x)\big) \Big[ r(x) f_i(x) + \big(1 - r(x)\big) f_j(x) \Big]$由于合并后的专家 $\tilde{f}(x)$ 不依赖于动态比率 $r(x)$，将两个门控捆绑为和 $g_i(x) + g_j(x)$ 剥夺了路由器的这一自由度，从而在两个专家共同激活的支撑集上产生了**与路由策略方差 $\operatorname{Var}[r(x)]$ 成正比的不可消除误差**。在细粒度架构中，路由器会在较小的个体门控值 $g_j(x)$ 下逐 token 动态调整 $r(x)$：失去这种精细控制会导致子空间功能坍缩（深层中 PCA 主成分方差收缩高达 100 倍），并因引入原模型中不存在的混合功能而扭曲流形拓扑。相比之下，剪枝误差仅在 $j \in T(x)$ 时产生，与 $g_j(x)$ 成正比且与 $\operatorname{Var}[r(x)]$ 无关：在 `Qwen3-Coder-480B` 和 `Kimi-K2` 上，按 `REAP` 准则移除 50% 的专家可在代码生成上实现近乎无损的压缩（$\Delta\text{acc} \le 2\%$），且无需对具有共享缩放因子的块量化格式（`NVFP4`、`IQ4_XS`、`IQ2_XXS`）进行重新量化。

### 2.2. 一阶准则的统一参数化与 MC-Suite 多维诊断

一阶剪枝方法将包含 $M$ 个 token 的校准集 $\mathcal{D}$ 输入模型，相互独立地为每个专家 $j \in \{1, \dots, N\}$ 分配标量重要性评分 $S_j$，并移除 $S_j$ 值最小的固定比例子网络。Liu 等人（预印本 `arXiv:2606.15716`，2026 年 10 月）将分散的一阶启发式方法统一为一个参数化族，由频率平均指数 $b \in \{0, 1\}$、门控权重指数 $\alpha \in \{0, 1, 2\}$ 以及输出激活范数指数 $\beta \in \{0, 1, 2\}$ 控制：

$S_j(b, \alpha, \beta) := \frac{1}{N_j^b} \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}^{\alpha} \, \|f_{j,t}\|_2^{\beta}, \qquad N_j = \sum_{t=1}^{M} \mathbf{1}[j \in \mathcal{K}_t]$其中 $N_j$ 为激活专家 $j$ 的校准 token 数量，而 $\|f_{j,t}\|_2 = \|E_j(x_t)\|_2$ 为其输出向量的欧几里得范数。具体参数 $(b, \alpha, \beta)$ 的选择决定了调用频率与子网络能量贡献之间的权衡。

| 选择准则 | 三元组 $(b, \alpha, \beta)$ | 评分 $S_j$ 的解析公式 | 性质、偏差及最佳适用场景 |
| --- | --- | --- | --- |
| **Frequency (EUF)** | (0, 0, 0) | $N_j = \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t]$ | 纯激活频率；忽略输出幅度；会裁掉罕见的领域专家（@50% 跨语料库重合度 = 0.58）。 |
| **SEER-MoE** | (0, 1, 0) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t}$ | 累计门控质量；在全局排序中优于简单频率，但未考虑专家矩阵的范数。 |
| **EAN** | (0, 0, 1) | $\sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | 累计激活范数；考虑了输出能量，但仍存在偏向高频校准 token 的偏差。 |
| **REAP（累计 / 条件）** | (0, 1, 1) 或 (1, 1, 1) | $\frac{1}{N_j^b} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, g_{j,t} |f_{j,t}|_2$ | 最小化重构误差上界；条件均值（$b = 1$，Lasby 等人）降低了对罕见专家的频率偏差，在生成任务上非常有效。 |
| **EASY-EP** | 按 token 加权 | $\sum_{t=1}^M w_{\text{tok}}(x_t) \mathbf{1}[j \in \mathcal{K}_t] g_{j,t} |f_{j,t}|_2$ | 根据领域示例上层输入与输出表示的相似度对 token 进行加权。 |
| **MAN** | (1, 0, 1) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2$ | 不含门控权重的平均激活范数；对校准数据集切换具有极高鲁棒性（@50% 重合度 = **0.78**）。 |
| **MSAN** | (1, 0, 2) | $\frac{1}{N_j} \sum_{t=1}^M \mathbf{1}[j \in \mathcal{K}_t] \, |f_{j,t}|_2^2$ | 平均激活范数平方；在任务无关（task-agnostic）模式下与 `MAN` 并列前两名（在 16 个基准测试上平均超过基线启发式方法 +4.0 个百分点，最高达 +8.8 个百分点）。 |

在四个模型（`OLMoE-1B-7B`、`DeepSeek-V2-Lite`、`ERNIE-4.5-21B-A3B`、`Qwen3-30B-A3B`）和三个异构校准集（`C4`、`EvolCodeAlpaca-v1`、`Tulu-3-SFT-PersonasMath`）上的实验验证揭示了清晰的指标选择原则。对于**通用（task-agnostic）压缩**，应优先选择按激活 token 平均（$b = 1$）且不依赖门控权重（$\alpha = 0$）的激活准则 `MAN` 和 `MSAN`，因为频率 $N_j$ 和权重 $g_{j,t}$ 高度依赖校准集的主题分布，而条件响应幅度 $\|f_{j,t}\|_2$ 在不同领域间保持稳定（不同校准语料之间被裁减专家的重合比例在 25% 剪枝时从 0.39–0.48 提升至 0.66，在 50% 剪枝时从 0.58–0.65 提升至 0.78）。相反，对于面向特定领域或机器翻译语言对的**目标（task-specific）子模型提取**，保留频率（$b = 0$）和门控（$\alpha > 0$）信息可以有针对性地移除未被调用的分支。同时，关于校准样本设计的研究（`arXiv:2610.15578`）表明，对于通用领域剪枝，从 `C4` 等宽泛语料库中选取 **64 个样本**即已足够（将样本量从 32 增加到 1024 带来的提升微乎其微，且仅用英文进行校准即可成功迁移至包括俄语、阿拉伯语、中文和法语在内的七种类型学各异的语言）。

`MC-Suite` 工具包（Jaiswal 等人，`arXiv:2504.05586`）对单个子网络角色的扩展诊断进行了系统化整理，汇总了用于定位“关键专家”（*fantastic experts*，单独移除其中一个就会导致 `Mixtral-8x7B` 困惑度急剧飙升）的 16 项准则。四项权重准则无需数据，分别分析平滑矩阵的余弦相似度（`EWS`）、路由器列的 $L_2$ 范数（`RWN`）、稳定谱秩（`WSR`）以及专家权重范数（`EWN`）；四项行为准则追踪调用频率（`EUF`）、专家成对协同激活矩阵（`ECP`）、词表 $|V|$ 覆盖度（`EVTC`）以及输入 token 集合交集（`ETS`）；四项激活准则度量中间表示相似度（`EAS`）、微分熵 $\sum_j \log \sigma(A_{E_p}^j)$（`EAE`）、$3\sigma$ 异常值数量（`EAO`，用于标记具有极端激活值的“超级专家”）以及 `EAN` 范数；最后，四项梯度准则评估权重梯度的相似度（`EGS`）、熵（`EGE`）、异常值（`EGO`）和范数（`EGN`）。激活类与梯度类指标能够稳定识别出更紧凑且更精确的子网络（在 ≥50% 稀疏度下实现 ≥1.27× 加速，同时内存占用 ≤0.55×），而在多模态 MoE（`MAEP`，NeurIPS 2026）中，必须按模态分解重要性评分，因为专家在文本 token 与视觉 token 上的排名斯皮尔曼相关系数接近于零（从 -0.11 到 0.05）。

### 2.3. 第二代重构、子空间与协同机制

一阶指标的共同局限在于对每个专家进行独立评估：一组各自表现强劲的专家在功能上往往存在冗余，而评分中等的专家可能提供其余保留模块无法复现的正交修正。为刻画专家间的集体交互，研究者提出了直接层重构、子空间几何覆盖以及合作博弈论方法。

开创性的重构算法 `NAEE`（Lu 等人，ACL 2024）通过穷举搜索 $\binom{n}{r}$ 直接最小化层输出误差的 Frobenius 范数 $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ 来构建包含 $r$ 个专家的子集 $C$ 筛选问题，并结合推理期权重比满足 $w_{e_1} / w_{e_0} < \beta$（其中 $\beta$ 为校准集上的逐层中位数）时动态跳过第二个专家的机制。在粗粒度的 `Mixtral-8x7B` 上保留 8 个专家中的 r = 4 个时，`NAEE` 将显存占用降至 46 879 MB，超越 2:4 结构化稀疏方法 `Wanda`（59.57 分对比 57.51 分），并将推理速度提升 1.27 倍（在 `Mixtral-8x7B-Instruct` 上结合动态跳过可达 1.33×）。然而，在细粒度专家池（E = 60–128）中，穷举搜索在组合上不可行。打破这一障碍的方法包括：在 $T$ 层窗口内进行多层遗传搜索（`KT-Receptive Field`）、无需预算违规惩罚系数的快速梯度优化 `RCO`（在 `OLMoE-1B-7B` 上仅用 10 分钟、300 步即以 +2.7 个百分点的优势超越耗时 5.8 小时的进化搜索 `EvoESAP`），以及**连续松弛方法 `OptEP`**（Zhu、Mazumder 等人，预印本 `arXiv:2610.27123`，2026 年 10 月）。

在 `OptEP` 中，专家保留的二值指示变量 $z_e \in \{0, 1\}$（$\sum_{e \in \mathcal{E}} z_e = s$）在带有活跃权重重归一化 $\pi_e(x; \mathbf{z}) = \frac{z_e a_e(x)}{\sum_{j \in T_K(a(x) \odot \mathbf{z})} z_j a_j(x)}$ 的平滑层输出代理模型中被松弛为可微连续变量；同时保持共享专家（例如 `GLM-4.5-Air` 中的共享专家）完整不变，而按 token 加权版本 `OptEP (w)` 会提高经过罕见激活专家的 token 权重。在固定预算 $s$ 下对掩码 $\mathbf{z}$ 进行离散化之后，在冻结路由器的情况下逐层执行**保留专家的重构权重更新（`EWU`，Expert Weight Updates）**，并相对于预训练矩阵 $\theta_e$ 施加 $L_2$ 正则化：

$\min_{\mathbf{\Theta}'} \; \frac{1}{2M} \sum_{m=1}^{M} \frac{1}{T_m} \sum_{n=1}^{T_m} \left\| y\!\left(x_n^{(m)}\right) - \hat{y}^{(K)}\!\left(x_n^{(m)};\, \mathbf{z}, \mathbf{\Theta}'\right) \right\|_2^{\alpha} + \lambda \sum_{e:\, z_e = 1} \|\theta'_e - \theta_e\|_F^2$将 `OptEP + EWU` 结合大幅提高了可容忍的压缩阈值：`Qwen3-235B-A22B` 在移除 75% 专家后仍能在数学基准上保留 **97%** 的原始性能；在 `Qwen3-30B-A3B` 上将 128 个专家仅保留 32 个时，`MATH-500` 准确率达到 **90.20%**，远超 `REAP` 的 **76.07%**、`EASY-EP` 的 **31.73%**、频率筛选的 **1.40%** 以及 `M-SMoE` 合并的 **1.33%**。在压缩*之前*可执行监督微调（SFT）的场景下，`LORE` 框架（`arXiv:2612.15200`，2026 年 12 月）在 SFT 阶段就有针对性地引导模型依赖更少数量的专家，使待裁减的子网络提前变得在功能上可被替代。

当必须严格保持保留专家的权重不变时（例如为了按字节原样保留已量化的张量），协同筛选则基于保持层几何结构或博弈论归因来构建。`PEEP` 与 `DCEP` 方法（`arXiv:2610.41236`，2026 年 10 月）贪心地最小化相对于完整专家池的结构偏差：`PEEP` 在格拉姆矩阵 $C^{(l)} = (W^{(l)})^\top \operatorname{diag}(w^{(l)}) W^{(l)}$ 上最大化单位正交残差 $q_j \propto (I - Q Q^\top)\mu_j^{(l)}$ 的加权投影能量 $\Delta_{\text{PEEP}}(j) = q_j^\top C^{(l)} q_j$，而 `DCEP` 将专家输出近似为对角高斯分布 $\mathcal{N}(\mu_i^{(l)}, \operatorname{diag}(\sigma_i^{(l)})^2)$，并在平方 2-Wasserstein 距离度量 $d_{i,j}^{(l)} = \|\mu_i^{(l)} - \mu_j^{(l)}\|_2^2 + \|\sigma_i^{(l)} - \sigma_j^{(l)}\|_2^2$ 下选取中心点（medoids），在 `DeepSeek-V2-Lite` 和 `Qwen3-30B-A3B` 上保留 75% 和 50% 专家时优于一阶方法。思路相近的 D-最优准则 `DO-ACP`（Kim 等人，NeurIPS 2026 Oral）最大化按重要性加权的专家格拉姆矩阵的对数行列式，具备贪心选择的子模保证，并可避免选入相互重复的专家。另一方面，`SHAPE` 框架（`arXiv:2606.09886`，2026 年 6 月）将校准轨迹上每个被激活的 Top-$k$ 集合 $A_j \subset \mathcal{N}_l$ 建模为博弈玩家联盟，利用实际观测到的联盟数 $J \ll \binom{N}{k}$ 的特性来估计 Shapley 向量 $\phi_i^{t,l}$。在剔除含噪负估计 $\phi_i^{t,l} \leftarrow \max(\phi_i^{t,l}, 0)$ 后，`SHAPE` 通过二分法求取全局质量覆盖阈值 $\alpha \in (0, 1]$，使每一层的最小子集保留总 Shapley 质量的 $\alpha$ 比例（$\sum_{i \in S_{t,l}^*} \phi_i^{t,l} \ge \alpha T_{t,l}$），从而无需微调即可移除高达 40% 的专家且在推理任务上的精度损失可忽略不计。

### 2.4. 过离散路由、逐层预算与混合替换算子

在**过离散模型**（`gpt-oss-20B`，采用高负载均衡系数 $\lambda_{\text{aux}} = 0.9$ 训练）中，剪枝算法的行为发生质的变化：这类模型在所有层中的 token 分布全局熵均超过 82%，而 `Mixtral-8x7B`（$\lambda_{\text{aux}} \approx 0.001$）的熵则随着深度增加、专业化程度提高，从浅层的约 80% 下降至 64–68%。Nafade（`MESA`，预印本 `arXiv:2609.04453`，2026 年 9 月）指出，在过离散状态下，常规的困惑度评估不具备信息量：在 `gpt-oss-20B` 上随机移除 25% 的专家反而会给出*最低*的 `WikiText-2` 困惑度（40.95——由于先 TopK 后 Softmax 机制使分布更加尖锐，甚至低于未剪枝模型），但却使奥赛数学 `AIME'25` 准确率从 76.67% 暴跌至 33.33%。与此同时，跨混合校准集的全局重要性平均会淹没微弱的领域微信号，引发严重失衡：`REAP` 保住了 `AIME'25`（73.33%），却在科学基准 `GPQA` 上损失了约 18 个百分点（47.72% 对比基线 64.47%）；而均匀保留路由器质量的 `RM-Uniform` 稳住了 `MMLU`（80.31%），却使 `AIME'25` 跌至 46.67%。极小极大算法 `MESA` 无需微调即可消除这一缺陷：它按各个领域分别剖析路由质量，并以衰减步长迭代提升路由质量相对损失最大领域的专家评分，从而在 11 个基准中的 7 个上超越 `REAP`，并将 `GSM8K` 成绩提升至 **92.87%**（比未剪枝模型高 +4.01 个百分点）。

放弃在每一层移除相同数量专家的均匀策略，转而采用**自适应逐层预算**（`DiEP`、`C-Prune`、`SPARE`、`NeuronMoE`、`DPMA`），能够带来可观的精度保留空间。`SPARE` 方法（`arXiv:2610.29662`，2026 年 10 月）度量层内活跃 Top-$K$ 分布的逐 token 平均熵 $\bar{H}_l = \mathbb{E}_x[-\sum_{j \in T_l(x)} g_{l,j}(x) \log g_{l,j}(x)]$，以及扰动经后续模块传播的衰减因子 $\varphi_{\text{stab}}^{(l)} = \exp(-\beta \sum_{k=l+1}^{L-1}(1 - c_k))$（其中 $c_k$ 为第 $k$ 层输入与输出的平均余弦相似度，$\beta = 0.6$）：高熵层将权重更均匀地分配给活跃专家，比具有高度尖锐专业化的低熵层更能承受子网络的移除。在 50% 剪枝率下，通过二分法按比例 $W_l = R_l^{2.0} \varphi_{\text{stab}}^{(l)}$ 分配逐层移除配额，将 `Qwen3-30B-A3B` 在 8 项任务上的平均准确率从 57.2% 提升至 **63.8%**（+6.6 个百分点），并在 `DeepSeek-R1` 上将数学、代码与科学综合均分从 80.1 提高到 **82.8**（基线水平为 83.4）。在多语言扩展任务中，`NeuronMoE` 方法（Li 与 Yanaka，EACL 2026）统计平均激活精度 $AP(n, l) > 0.5$ 的语言特异性神经元数量，发现其沿深度呈 U 形分布（输入层 $L_0$ 有 342 个独有神经元，输出层 $L_{21}\text{–}L_{27}$ 有 111–238 个，而中间层 $L_7$ 和 $L_{10}$ 各自仅有 7 个），这使得在 `Llama-3.2-3B` 和 `Qwen-1.5-1.8B` 上需要分配的专家数量减少了 **41.7–50.0%**，而 `MMLU` 差距仅为 0.1–0.4%（由于中间层被压缩，`ARC-Challenge` 上出现 2.0–2.5% 的温和下降）。

2026 年底，剪枝、合并以及对已移除路由槽位的替换被统一纳入联合优化框架与服务格式中（2026 年 10 月，`vLLM` 压缩工具集新增了对 REAP 剪枝及替换用“新手专家（novice experts）”的原生检查点方案）。`PRIME` 框架（`arXiv:2610.13982`）将层内所有专家的角色选择归约为全局整数线性规划（ILP）问题：$\min \sum_{i,j=1}^N f_i D_{ij} x_{ij} + \lambda \sum_{i=1}^N f_i y_i$，约束条件包括分配完备性 $\sum_{j=1}^N x_{ij} + y_i = 1$、中心点合法性 $x_{ij} \le z_j \le 1 - y_j$、$x_{jj} = z_j$ 以及预算约束 $\sum_{j=1}^N z_j = K$，从而同时将高频专家保留为中心点、合并功能相近的邻近专家并裁去孤立的异常专家。可微方法 `DPMA`（`arXiv:2611.27759`）仅在 32 条 `C4` 样本上训练存在系数 $\rho_i \in [0, 1]$、门控吸收系数 $\alpha_e \in [0, 1]$ 与参数融合系数 $\beta_e \in \mathbb{R}$，在全局跨层预算下用 $(G_r(x) + \alpha_e G_e(x)) E_r(x; \theta_r + \beta_e(\theta_e - \theta_r))$ 的贡献替代保留专家与被移除专家这对组合，在 `Qwen3-30B-A3B` 75% 压缩率下实现了 51.5% 的 MCQA 准确率，而最佳基线方法仅为 44.8%。

对被移除槽位的替换算子进行分析（`arXiv:2610.41366` 及 `ConMoE` `arXiv:2605.29350`）发现，用常均值向量 $g_i \mu_i$（`MoNE`）进行替换在 25% 剪枝率下能保留 92–97% 的 MCQA 准确率，但会使代码生成（`HumanEval`/`MBPP`）崩溃至 0–17%。在常数项基础上加入闭式低秩线性响应 `Tilted Novice`（`Tilt`：$g_i[\mu_i + U_i \operatorname{clip}(V_i(x - \bar{x}_i))]$，在秩 r = 32 时仅需压缩后模型参数的 1.24–1.82%），在 50% 剪枝率下相比常数替换在 `OLMoE` 上提升 +3.45 个百分点、在 `Moonlight` 上提升 +1.37 个百分点；而在路由器保持不变的情况下，通过 `ConMoE` 将被移除专家的槽位重映射到按加权均方误差最接近的保留原型（$\pi_l^{\text{func}}(e) \in \arg\min_{p \in C_l} \mathbb{E}[g_{l,e}(h)^2 \|E_{l,e}(h) - E_{l,p}(h)\|_2^2]$，并在两个校准折上验证一致性），使 `Frequency` 专家池提升 +4.73 个百分点，使 `REAP` 专家池提升 +1.75 个百分点。在对 2 比特和 4 比特推理模型（`Ornith-1.5-122B`、由 512 减至 128 个专家的 `Qwen3.8-Flash-Next`、`Laguna-S-2.1`，预印本 `arXiv:2611.20419`）进行极端的 75% 专家移除时，研究者发现了一种特有的病理现象——**推理链逐字死循环**（在 1.6 万个 token 上限下的 120 道 `LiveCodeBench` 题目中出现 44 次死循环，而未剪枝的 2 比特模型为 0 次）；对保留专家逐层拟合秩为 8 的适配器，并结合每层仅恢复 2 个专家以及检测到重复即重启的策略，可将 `Qwen3.8-Flash-Next` 的解题数从 63/130 提高到 **109/130**（+35.4 个百分点，$p < 0.001$）。最后，当整个专家池仍保留在显存中、目标仅为加速推理时，对 9 个细粒度模型家族动态截断活跃专家数量的审计（`arXiv:2609.25809`）表明，将 $K$ 均匀缩减约三分之一（`FIXED-K`，例如 `Qwen3-30B-A3B` 上从 8 → 6，或 `Qwen3-Next-80B` 上从 10 → 7）平均可保留 **98.8%** 的基线质量，同时实现 **1.2–1.7 倍** 的解码加速；而按 token 自适应的规则（`DYNROUTE`、`BAN`、`DIEP`）仅在激进削减活跃预算（8 → 3 或 6 → 2）时才显现出明显收益（+2.26...+2.98 个百分点）。
## 第3章 同构与异构架构中的专家迁移

### 3.1. 同构移植与模块化 MoE 组装（Dense/MoE → MoE）

根据隐藏层维度的一致性、权重来源及目标拓扑结构，专家模块的迁移可分为三种架构模式：将多个专用供体同构组装为统一的 MoE 框架、将稀疏模型转换为具有等效激活宽度的稠密 Transformer，以及在不同宽度、深度与非线性的模型之间进行的异构跨架构传输。

当隐藏层维度（$d_A = d_B$）与层拓扑结构一致时，可采用四种经过验证的同构迁移机制。`MergeKit` 工具包中的免训练组装方法 `FrankenMoE`（`mergekit-moe`，Goddard 等人，Arcee AI，2025）从多个具有相同架构的领域专用稠密模型（例如医疗模型 `BioMistral-7B` 以及 `Mistral-7B` 的代码与对话变体）中提取 FFN 矩阵，将其放入并行专家槽位，同时从单一基础供体模型（`base_model`）中借用自注意力层、归一化层和词元嵌入层。借助核外张量延迟加载（*out-of-core execution*），这种组装无需 GPU 即可在配备 64 GB 内存的 CPU 上扩展至 70B+ 规模的模型；然而，只有满足以下三个条件时，它才能超越原始组成模型：专家必须在专业分工上存在实质性差异（合并在重叠数据上微调的模型只会成倍膨胀内存开销）、输入流量必须是混合类型的，且启发式路由器必须具备足够的精度。

当各供体是在不同语料库上从同一基础检查点 $\theta_0$ 独立微调得到时，**Branch-Train-MiX (`BTX`)** 范式能够提供更高的表征一致性；开源框架 `MixtureKit`（MBZUAI，ACL 2026）进一步将其推广至在独立内部投影（`gate_proj`、`up_proj`、`down_proj`）层级进行路由。在经典 `BTX` 中，各副本的 FFN 块构成专家池，而非专家层（注意力层和嵌入层）则通过简单算术平均合并，这会引发参数间的破坏性干扰。将非专家骨架的简单平均替换为冲突抑制算法 `TIES-Merging`（将任务向量 $\tau_i = \theta_i - \theta_0$ 中绝对值较小的分量置零，选择主导符号并对符号一致的值进行不相交平均）或 `DARE`（随机丢弃一定比例的参数并进行缩放 $\tilde{\tau}_i = \tau_i / (1 - p_{\text{drop}})$），可使组装后的 MoE 模型平均准确率相比 `BTX` 分别提升 **6.94%**（`TIES`）和 **9.72%**（`DARE`），同时提高路由器将数学词元（`GSM8K`、`MATH`）分发至专用数学专家的比例。

如果供体模型已偏离至相距较远的优化吸引域，任何对其注意力层的合并都会破坏连贯性，则可采用 `MixtureKit` 中的 **Branch-Train-Stitch (`BTS`)** 方案：基础枢纽与所有专家模型均保持完全冻结，并在每隔指定层数（`stitch_freq`）处插入轻量级可训练缝合模块（`StitchLayers`），其中从专家流向枢纽的信息流通过基于枢纽状态的 Softmax 门控进行加权，而从枢纽流回专家的反向信息流则由 Sigmoid 门控进行调制。而在继续预训练（CPT）过程中若要在已训练的 MoE 模型内部增加专家数量，`Expert Upcycling` 算子（`arXiv:2604.19835`）利用梯度效用估计 $g_e = \nabla_{w_e}\mathcal{L}$ 对最重要的专家进行非均匀克隆：在将模型从 7B 扩展至 13B 参数时，相比固定规模训练可节省约 32% 的 GPU 小时（相比从零训练可节省约 67%），并将弥补质量差距的速度提高至均匀复制的三倍以上。如果在移植新专家时要求模型在插入瞬间具有严格零输出扰动（例如在持续学习或嫁接反应式动作专家 `LIFT` 时），函数保持定理 `Gate-FP`（`arXiv:2607.14571`）以零门控系数（`expert-gate = 0`）初始化新专家槽位，确保在扩展步骤上 $\Delta A \approx 0$（在 MoE 706M → 2.5B 扩展中 PPL 变化 +0.20）。对于在不同模型之间迁移外部条件记忆表 `Engram`（`arXiv:2608.17050`），冻结的哈希表会直接迁移而不进行覆写，同时在受体侧的第 2 层和第 10 层训练具有共享值投影的四分支读取器（R = 4），在 5 项 QA 任务上达到 38.8 分。

### 3.2. MoE ↔ Dense 双向转换：稠密子网提取与稀疏升级改造

在动态路由和稀疏内存收集会降低硬件利用率的目标平台上，需要将知识从 MoE 教师模型迁移到标准的**稠密 Transformer（MoE-to-Dense）**，其 FFN 宽度等于 MoE 在每个词元上的激活宽度 $d_{\text{dense}} = k \cdot d_{\text{expert}}$。Kim 等人的端到端研究（NeurIPS 2026 Oral，`arXiv:2605.28207`，在 `Qwen3-30B-A3B`、`DeepSeek-V2-Lite` 和 `GPT-OSS-20B` 上测试了 350 种配置）确定了此类转换的最优五步协议：

- **重要性与多样性评估**：使用 `DO-ACP` 准则对每层的全部 $E$ 个专家进行评估（选择指标的选取是主导因素，在 `Qwen3-30B-A3B` 上会带来 **5.7 个百分点**的平均准确率波动，而分组方法仅使结果改变约 1 个百分点）。
- **无合并的纯筛选（$K = k$）**：在全部三种架构中，直接筛选恰好 $k$ 个专家并完全丢弃其余 $E - k$ 个子网的策略优于聚类权重平均（`MC-SMoE`、`HC-SMoE`），在蒸馏前于 `Qwen3-30B-A3B` 上取得了 **43.41%** 的平均准确率，而 `MC-SMoE` 指标为 **36.31%**，`HC-SMoE` 为 **37.52%**。
- **矩阵分块拼接**：将选定 $k$ 个专家的权重沿中间维度拼接为宽度为 $d_{\text{dense}}$ 的标准稠密 SwiGLU 块（`Qwen3-30B-A3B` 为 6144 = 3.0d，`GPT-OSS-20B` 为 11520 = 4.0d，`DeepSeek-V2-Lite` 为 8448 ≈ 4.1d）：

$W_{\text{gate}}^{\text{dense}} = \begin{bmatrix} W_{\text{gate}}^{(e_1)} \\ \vdots \\ W_{\text{gate}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{(k d_{\text{expert}}) \times d}, \quad W_{\text{up}}^{\text{dense}} = \begin{bmatrix} W_{\text{up}}^{(e_1)} \\ \vdots \\ W_{\text{up}}^{(e_k)} \end{bmatrix}, \quad W_{\text{down}}^{\text{dense}} = \begin{bmatrix} \gamma_1 W_{\text{down}}^{(e_1)}, \dots, \gamma_k W_{\text{down}}^{(e_k)} \end{bmatrix} \in \mathbb{R}^{d \times (k d_{\text{expert}})}$

- **输出投影缩放**：将矩阵 $W_{\text{down}}^{(e_j)}$ 乘以系数 $\gamma_j$（取均匀值或与教师模型中的平均门控尺度成正比），以保持输出激活值的幅值。
- **前向 KL 蒸馏**：使用 MoE 教师模型在约 40 亿词元的预算下对所得稠密学生模型（约 3B 参数）进行微调，其平均准确率领先 `Dense-to-Dense` 结构化稠密剪枝（`Minitron`、`Qwen3-32B → 3.4B`）**+6.3 个百分点**，同时训练时间加快 **1.6 倍**，且相比随机初始化训练学生模型分别在 `Qwen3`、`DeepSeek-V2-Lite` 和 `GPT-OSS-20B` 上带来 +13.3 个百分点、+12.1 个百分点和 +3.7 个百分点的提升。而如果需要在保留路由机制的前提下于 MoE 模型内部提取共享稠密核心，`$D^2$-MoE` 方法（`arXiv:2502.17298`）通过基于 Fisher 矩阵的加权合并及半动态结构化剪枝构建共享基座 $W_{\text{base}}$，并结合输入激活统计修正的截断 SVD 对各专家的个体残差 $\Delta W_i = W_i - W_{\text{base}}$ 进行压缩，在 `Mixtral-8x7B` 上实现了高达 80% 的压缩率（9.33B 参数，17.3 GB 显存，313.29 tokens/s）；此外，`Twin-Merging` 方法则通过 SVD 分解将任务专属增量压缩至最低秩 r = 1。

逆向转换——**稀疏升级改造（Dense → MoE）**——通过将部分（通常为一半，优先选择靠后的层或交替层）FFN 层复制为 $E$ 个副本，同时迁移注意力层、归一化层及优化器状态（这在视觉模型中能稳定加速收敛），从而从已训练的稠密检查点初始化 MoE。在 `T5-Base` 和 `T5-Large` 上，采用 32 个专家且容量因子 C = 2 的升级改造仅需原始预训练预算的 46–55% 即可在 `SuperGLUE` 上取得 +1.5...+2.0 分的提升，而从零训练的 MoE 则需要 ≥120% 的预算才能达到同等质量。在将稠密模型转换为*细粒度* MoE（`NVIDIA`，`arXiv:2410.07524`）时，由于 $d_{\text{expert}} < d_{\text{ff,dense}}$，需沿中间维度将稠密 FFN 切分为 $G$ 个分片，将每个分片复制 $E$ 次，并采用**虚拟分组初始化（`Virtual Group Initialization`）**方法初始化路由器，以确保在第一步中每个分片恰好有一个副本进入 Top-$K$。为加速克隆专家的专业化分化，2025–2026 年间提出了多种方法：使用上下文表征初始化路由器（在 `Llama-2-7B` 上应用的 `TRSU`/`CRSU`，COLING 2025，相比基础升级改造提升 +2.1 个百分点）、利用中间检查点在 1% 数据上预优化路由向量（`UpIT`）、基于 GLU 激活模式免训练提取内部专家（`ExpertWeaver`），以及带状态保留的大规模扩展至 120B 参数和 460 个专家（`Drop-Upcycling + TQP`，`arXiv:2606.07404`），其中基础专家通过 `TurboQuant` 算法进行量化，优化器状态仅针对 2.26B 参数的低秩适配器保存，从而将专家通路的优化器内存占用缩减至原来的 1/45。

### 3.3. 维度不匹配下的异构跨架构迁移

当供体模型 $A$ 与受体模型 $B$ 属于不同的架构家族，且在层宽度（$d_{\text{in},A} \neq d_{\text{in},B}$，$d_{\text{out},A} \neq d_{\text{out},B}$）或深度（$L_A \neq L_B$）上存在差异时，直接复制、补零或通过激活值的伪逆 Gram 矩阵 $(H_{\text{in},B}^\top H_{\text{in},B})^\dagger$ 进行朴素迁移，会因隐藏状态协方差的病态条件数而导致数值不稳定与范数爆炸。

**Procrustes 正交传输方法 `THESEUS`**（Rinaldi 等人，预印本 `arXiv:2602.12952v3`，2026 年 7 月）为专家增量 $\tau_A = \theta_{\text{ft},A} - \theta_A \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{in},A}}$ 的迁移问题提供了严格的几何解。在 $M$ 个共享校准词元上（当序列长度不同即 $L_A \neq L_B$ 时，沿长度轴应用双线性插值），收集输入与输出激活矩阵 $H_{\text{in},A} \in \mathbb{R}^{M \times d_{\text{in},A}}$、$H_{\text{in},B} \in \mathbb{R}^{M \times d_{\text{in},B}}$ 以及 $H_{\text{out},A}, H_{\text{out},B}$。对齐映射 $T_{\text{in}} \in \mathbb{R}^{d_{\text{in},A} \times d_{\text{in},B}}$ 和 $T_{\text{out}} \in \mathbb{R}^{d_{\text{out},A} \times d_{\text{out},B}}$ 在半正交约束下，通过对交叉协方差矩阵进行精简奇异值分解（SVD）求解 Procrustes 问题 $\min_{T} \|H_A T - H_B\|_F^2$ 得到：

$C_{\text{in}} = H_{\text{in},A}^\top H_{\text{in},B} = U_{\text{in}} \Sigma_{\text{in}} V_{\text{in}}^\top \implies T_{\text{in}} = U_{\text{in}} V_{\text{in}}^\top, \qquad C_{\text{out}} = H_{\text{out},A}^\top H_{\text{out},B} = U_{\text{out}} \Sigma_{\text{out}} V_{\text{out}}^\top \implies T_{\text{out}} = U_{\text{out}} V_{\text{out}}^\top$

在代入 $H_B \approx H_A T$ 后，令激活值函数偏移的双线性形式相等，即 $\min_{\tau_B} \|H_{\text{in},A} \tau_A^\top H_{\text{out},A}^\top - H_{\text{in},B} \tau_B^\top H_{\text{out},B}^\top\|_F^2$，可使残差算子 $E := \tau_A^\top - T_{\text{in}} \tau_B^\top T_{\text{out}}^\top = 0$ 归零，由此推导出传输至维度为 $d_{\text{out},B} \times d_{\text{in},B}$ 的模型 $B$ 参数空间的闭式规则：

$\tau_B = T_{\text{out}}^\top \, \tau_A \, T_{\text{in}}, \qquad \theta_B^{\text{new}} = \theta_B + \alpha \tau_B$

在等价地定义转置投影算子 $\widetilde{T} = T^\top = V U^\top$（源自交叉协方差 $H_B^\top H_A$）时，该公式写为 $\tau_B = \widetilde{T}_{\text{out}} \tau_A \widetilde{T}_{\text{in}}^\top$。从窄模型迁移至宽模型（$d_A \le d_B$）时，矩阵 $T_{\text{in}}$ 和 $T_{\text{out}}$ 具有标准正交行（$T T^\top = I_{d_A}$），从而使更新量的 Frobenius 范数得到精确保持（$\|\tau_B\|_F = \|\tau_A\|_F$）；而从宽模型迁移至窄模型（$d_A > d_B$，$T^\top T = I_{d_B}$）时，更新量会被压缩投影到公共子空间上（$\|\tau_B\|_F \le \|\tau_A\|_F$），不存在梯度或范数爆炸的风险（已在带层匹配的 `ViT-B/16 → ViT-B/16+`、`ViT-B/16 → ViT-L/14` 以及 `T5-3B → T5-Large` 迁移中得到验证）。

由于线性交叉协方差无法捕捉异构家族神经元之间的非线性依赖关系，**`BDC-Merge`** 方法（2026）基于校准激活构建中心化欧氏距离矩阵 $(B_Z)_{ab} = (D_Z)_{ab} - \bar{D}_{a\cdot} - \bar{D}_{\cdot b} + \bar{D}_{\cdot\cdot}$，并同时在单个通道层级（$Q_{\text{in}}^{\ell m}, Q_{\text{out}}^{\ell m}$）和整层层级（$P[\ell, m]$）评估布朗距离相关性 $\operatorname{BDCorr}(Z_1, Z_2) = \frac{\operatorname{tr}(B_{Z_1} B_{Z_2})}{\sqrt{\operatorname{tr}(B_{Z_1}^2)\operatorname{tr}(B_{Z_2}^2)}} \in [0, 1]$。这使得无需训练即可按公式 $W_{A,\text{fused}}^\ell = W_A^\ell + \alpha M_\ell \odot \left(\sum_{m=1}^M P[\ell, m] Q_{\text{out}}^{\ell m} W_B^m (Q_{\text{in}}^{\ell m})^\top - W_A^\ell\right)$ 合并具有不同层数和层宽度的模型。与此同时，**`Transport and Merge`** 方法（Cui 等人，`arXiv:2602.05495`，2026 年 2 月）通过对激活值执行最优传输来计算跨层与跨神经元对应关系，并可在冻结已迁移残差的同时对基础权重进行可选微调。在带有大规模嵌入表的工业级推荐架构中，`CrossAdapt` 框架（`arXiv:2602.01775`）将维度扩展时的正交投影（$d_S > d_T$）与两阶段训练（先冻结已迁移嵌入以稳定交互网络，再进行非对称在线协同蒸馏）相结合；而在单一模型内部，`HyperMoE`（`arXiv:2402.12656`）通过共享超网络 $h_\phi(z)$ 生成条件专家的紧凑瓶颈适配器（$b \ll d$），从而迁移来自未激活专家的知识。

为了在推理阶段直接对隐藏状态进行跨架构干预（一项涵盖 5 个教师模型 `Llama-3-70B`、`Llama-3-8B`、`Mistral-7B`、`Gemma-2-9B`、`Granite-8B-Code` 与 4 个学生模型 `Llama-3.2-1B`、`Qwen2.5-1.5B`、`Gemma-2-2B`、`Phi-3-Mini` 矩阵的研究，EMNLP 2026），研究者对 $L_2$ 归一化后的激活值应用仿射岭回归投影 $\min_W \|H_S - H_T W\|_F^2 + \lambda \|W\|_F^2$（$\lambda = 0.1$）并恢复学生模型残差流的范数 $h_{\text{final}} = (1 - \alpha) h_S + \alpha (\hat{h}_S \cdot \|h_S\|_2)$，从而在 `TruthfulQA` 上修正了 14.0% 至 50.0% 的错误（$R^2 \approx 0.50$），并在 `GSM8K` 上修正了 8.5% 至 43.3% 的错误（$R^2 \approx 0.40$）。该研究中的对照消融实验揭示了潜空间的三个刚性几何性质：将 $L_2$ 正则化替换为稀疏 $L_1$-Lasso 会使 $R^2$ 骤降至 0.014（特征分布于整个向量中）；对原始激活值仅使用无缩放且无偏置向量 $b$ 的纯 Procrustes 旋转会产生负的 $R^2$（-0.557 与 -1.290）；而将投影矩阵在语言领域与数学领域之间迁移则完全失效（平均 $R^2 = -3.83$ 与 $-1.73$），这表明不同领域的子空间彼此正交。

### 3.4. 激活函数对齐与条件参数可迁移性审计

当在具有不同非线性激活函数的模型之间迁移专家时——例如在经典双矩阵块 $\operatorname{FFN}_{\text{GELU}}(x) = \operatorname{GELU}(x W_1^\top) W_2^\top$ 与现代三矩阵门控 SwiGLU 块 $\operatorname{FFN}_{\text{SwiGLU}}(x) = (\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)) W_{\text{down}}^\top$ 之间——会出现双线性分支的结构性不匹配。正如架构转换综述分析（`arXiv:2608.30505`）中所明确指出的，在不损失秩的前提下将三矩阵双线性 SwiGLU 免训练地通用归约为双矩阵非门控 FFN，仍是一个尚未解决的科学难题。尽管如此，对于一对非门控块 `GELU ↔ SiLU`（或在初始化门控分支时），仍可通过 Sigmoid 近似 `QuickGELU`（$\operatorname{GELU}(z) \approx z \sigma(1.702 z)$）建立精确的代数联系：由于 $\operatorname{SiLU}(u) = u \sigma(u)$，当 $\kappa = 1.702$ 时恒等式 $z \sigma(\kappa z) \equiv \frac{1}{\kappa} \operatorname{SiLU}(\kappa z)$ 成立（在标准高斯输入 $\mathcal{N}(0, 1)$ 上对均方误差进行数值最小化可得最优值 $\kappa^* \approx 1.7123$，RMSE 约为 0.0069），从而允许通过缩放 $W'_1 = \kappa W_1$、$W'_2 = \frac{1}{\kappa} W_2$ 来重新计算权重。而在为了实现硬件级零列跳过而将平滑激活 `SiLU`/`GELU` 转换为分段线性 `ReLU` 或 `Squared ReLU`（`ReluLLaMA`、`ProSparse`）时，直接替换函数需要在数千亿词元上进行继续预训练；因此，在后训练迁移中更推荐采用激活众数统计中心化方法 `SCAP`（无需训练即可在 `Mistral-7B` 上达到 48.5% 的 FFN 稀疏度，准确率偏差仅为 -1.5%）、两阶段量化代理通道筛选 `Prox`（`arXiv:2607.27591`），或将异构专家包装进低秩投影适配器（`HMMoE`、`CoMoL`）。在 MoE 层内部，利用路由器置信度自适应调制门控陡峭度（$\kappa\text{-SwiGLU}$，`arXiv:2606.00761`）还可将预训练质量额外提升 +0.6...+1.0 分。

Niu 等人（`arXiv:2612.06865`，2026 年 12 月）在六条迁移路径上开展了一项信息论审计——**载体条件参数可迁移性（`Carrier-Conditional Portability`）**，将可用信息划分为 `P0`（仅静态供体参数）、`P1`（+ 配对激活值）、`P2`（+ 教师行为）和 `P3`（+ 目标样本）四个层级，从而划定了所有异构迁移方法的适用边界。作者证明，完整流水线取得正向增益（$\Delta_{\text{route}}^r > 0$）本身并不足以证实知识确实从供体参数中迁移而来（$\Delta_{\text{src}}^r > 0$）：在对四项 `Qwen → Llama` 任务（`HeteroFusion`）的审计中，完整路径使基线提升了 **+12.86 宏 F1**，然而将正确供体替换为同一家族、同一秩但在*另一任务*上训练的有效适配器后，两者差异仅为 **+0.19 宏 F1**（95% 置信区间为 -1.67 至 +2.05）；而在静态 `P0` 迁移（在 1873 张去泄漏的 `DTD` 图像上评估 `TransFusion`）中，正确供体 `DTD` 与无关供体 `EuroSAT` 之间的差异仅为 **-0.05%**（95% 置信区间为 -0.96 至 +0.85）。对正确来源的统计显著依赖仅在具备配对激活值（`P1`）或教师输出（`P2`）时才会出现；此外，若在 $n$ 对校准样本中仅有 $m$ 对是真正配对的，中心化操作会将交叉协方差的数学期望衰减 $\alpha = \frac{m - 1}{n - 1}$ 倍（而非 $m/n$），仅当衰减后的奇异值间隙超过估计误差时才能恢复主导子空间。因此，在固定路径下进行错误任务供体替换的对照测试（*matched wrong-task donor swap*）是验证任何跨架构专家迁移的强制性标准。
## 第 4 章 专家权重与激活频率同步

### 4.1. SwiGLU 置换对称性、Sinkhorn 最优传输与参数冲突抑制

在 MoE 层内部合并专家或将迁移专家与常驻模块集成时，直接对矩阵进行线性平均 $\bar{\theta} = \sum_i \omega_i \theta_i$ 会遭遇由**中间神经元置换对称性**引起的损失景观能量壁垒：对维度为 $d_{\text{ff}}$ 的隐藏通道进行置换，会在权重空间的不同位置产生功能完全等价的网络。为了监控训练和压缩过程中专家表征的趋近或坍缩，通常采用中心核对齐（`Centered Kernel Alignment`，`CKA`）：$\operatorname{CKA}(K, L) = \frac{\operatorname{tr}(K H L H)}{\sqrt{\operatorname{tr}(K H K H)\operatorname{tr}(L H L H)}}$，其中中心化矩阵为 $H_n = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$（在 `SimSMoE` 中，利用维度为 $\sim N$ 的投影头最小化专家间的 CKA 相似度，可在训练阶段防止表征坍缩）。

在三矩阵 SwiGLU 专家中，逐元素乘法 $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ 对对称群施加了严格的结构约束：置换矩阵 $P \in \Pi_{d_{\text{ff}}}$（$P^\top P = P P^\top = I_{d_{\text{ff}}}$）的变换对所有 $x \in \mathbb{R}^d$ 保持专家输出不变，当且仅当矩阵 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 的行由**同一个矩阵 $P$** 进行置换，而矩阵 $W_{\text{down}}$ 的列由其转置矩阵 $P^\top$ 进行置换：

$\widetilde{W}_{\text{gate}}^{(B)} = P W_{\text{gate}}^{(B)}, \qquad \widetilde{W}_{\text{up}}^{(B)} = P W_{\text{up}}^{(B)}, \qquad \widetilde{W}_{\text{down}}^{(B)} = W_{\text{down}}^{(B)} P^\top \implies E_{\widetilde{B}}(x) \equiv E_B(x)$专家 $B$ 的神经元相对于主导质心 $A$ 的同步（即 `Git Re-Basin` 机制，在 `MC-SMoE`、`HC-SMoE` 中针对 MoE 进行了适配，并在 `REAM` 预印本 `arXiv:2604.04356` 中得到扩展）归结为一个线性指派问题（LAP），通过匈牙利算法最大化权重内积与激活内积之和的迹：

$P^\star = \arg\max_{P \in \Pi_{d_{\text{ff}}}} \operatorname{tr}\!\Big( P^\top \big[ W_{\text{gate}}^{(A)} W_{\text{gate}}^{(B)\top} + W_{\text{up}}^{(A)} W_{\text{up}}^{(B)\top} + W_{\text{down}}^{(A)\top} W_{\text{down}}^{(B)} + \lambda_{\text{act}} C_{\text{act}}(A, B) \big] \Big)$在 `REAM` 算法中，对齐前的专家分组基于路由器 logits 分布相似度与专家加权输出相似度之和 $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$，而在搜索置换时结合激活代价矩阵（$C_{\text{act}}$）与权重代价矩阵（$C_{\text{weight}}$）可以对罕见激活通道的匹配起到正则化作用。当特征漂移破坏通道间的一一对应关系时，硬置换被松弛为 **Sinkhorn–Knopp 最优传输**软计划（`Sinkhorn Re-Basin`、`OTFusion`、`Transformer Fusion with OT`）：通过对 Gibbs 核 $\exp(-C / \lambda_{\text{sinkhorn}})$ 的行和列进行迭代归一化，构建双随机传输映射 $T$，当 $\lambda_{\text{sinkhorn}} \to 0$ 时该映射收敛至精确置换。在合并完整 Transformer 块时，残差连接上的传输映射通过线性组合 $T_{\text{out}}^{(l)} = (1 - \operatorname{diag}(\gamma^{(l)})) T_{\text{incoming}} + T_{\text{residual}}^{(l)} \operatorname{diag}(\gamma^{(l)})$ 进行协调，其中分支权重 $\gamma_i^{(l)}$ 根据锚定模型激活的 $L_1$ 范数进行估计。

即使在完成置换对齐之后，直接对权重求平均仍会受到方向相反的参数冲突的影响；为此，2025–2026 年间提出了四种专门的解决方法。第一，`PuzzleMoE` 算法（`arXiv:2511.04805`）将专家权重建模为零均值高斯分布 $w_i \sim \mathcal{N}(0, \sigma_i^2)$（其中一对元素的相对接近概率可解析地表示为 $\frac{2}{\pi}\arctan(\frac{1+\tau_{\text{sim}}}{1-\tau_{\text{sim}}}) - \frac{2}{\pi}\arctan(\frac{1-\tau_{\text{sim}}}{1+\tau_{\text{sim}}})$），并依据符号/幅值接近度与激活重要性构建逐元素合并掩码：在 50% 稀疏度下，该方法将 `Mixtral-8x7B` 的平均准确率维持在 **72.6%**（而 `HC-SMoE` 为 **63.8%**），并在 `DeepSeek-MoE-16B` 上将 `WikiText` 困惑度保持在 **6.88**（对比 `HC-SMoE` 的 **89.94** 和子空间合并 `Sub-MoE` 的 **13.71**）。第二，曲率感知合并方法 `CAMEx`（`arXiv:2502.18821`）与纳什讨价还价解方法 `NAMEx`（ICLR 2026）将专家更新与自然梯度几何对齐，并将域间冲突作为带有复数跨层动量的合作讨价还价博弈加以解决。第三，在训练阶段，仅对当前激活的 Top-$k$ 专家应用指数移动平均 `EMA`（`PPEM`/`KDEM`，NeurIPS 2025），可以在不损失整个专家池多样性的前提下，预先使协同工作的子网络在参数空间中相互靠拢。第四，**逐层顺序合并（`REAM` 中的 `Sequential Merging`）**在压缩每个当前层 $\ell$ 后重新计算模型激活的前向传播，从而消除第 $\ell + 1$ 层的统计信息陈旧效应：在 `Qwen3-Coder-Next` 上关闭该重算步骤会立即使平均生成得分从 72.9 降至 69.0（-3.9 个百分点）。

### 4.2. 激活频率同步与训练尺度规则（Trained Scale Rule）

权重矩阵的对齐必须辅以**激活频率与门控幅值尺度**的同步，违背这一点即便在完美对齐的子网络中也会导致性能退化。在对簇 $G_j$ 进行参数合并时，专家权重按照其在校准集上的经验激活频率 $f_i$ 加权聚合（`M-SMoE` 和 `PRIME` 中为 $\hat{\theta}_j = \sum_{i \in G_j} f_i \tilde{\theta}_i / \sum_{i \in G_j} f_i$），或按与质心的指数相似度聚合（`C-Prune`）。在 `PRIME` 的整数优化中，用频率 $f_i$ 对距离矩阵进行加权起到了结构稳定器的作用：高频专家会获得较高的偏移惩罚，从而被自动指定为锚定质心；而在压缩至 K = 96 时若将 $f_i$ 替换为单位权重，则会使 MCQA 准确率从 70.46% 跌至 66.77%，代码生成准确率从 82.49% 跌至 79.98%。

专家分支与残差连接 $o = h + \sum_{i \in S} g_i y_i$ 之间幅值同步的核心机制是**训练尺度规则（`Trained Scale Rule`）**，该规则在 2026 年 11 月的两篇论文（`arXiv:2611.05804` 和 `arXiv:2610.41366`）中得到了独立论证。在移除子集 $D_{\text{off}}$ 后，留存专家 $j \in S$ 的最优门控尺度必须严格匹配模型预训练时所采用的归一化规则。在以原始概率 $g_i = p_i$ 且分支和 $m_T = \sum_{i \in T} p_i < 1$ 进行训练的*未归一化*模型（`OLMoE`、`DeepSeek-V2-Lite`）中，必须保留未归一化尺度 `Keep`（$g_j^{\text{keep}} = p_j$）：试图将留存专家的权重重新归一化至 1（`Renorm`，$g_j \leftarrow \frac{g_j}{m_T - m_D}$ 或 $\frac{p_j}{1 - P_{\text{pruned}}}$）会给专家分支乘上一个大于 1 的人为增益系数 $A_\gamma > 1$，从而破坏与向量 $h$ 之间的平衡。在 `DeepSeek-V2-Lite` 上进行 50% 失活时，保持尺度（冻结 $\beta$）可得到 **17.21** 的困惑度，而重新归一化（$\gamma$）会导致困惑度爆炸至 **258 621.64**；在重路由情况下，`Keep` 在 50% 剪枝时领先 `Renorm` **+4.67 个百分点**，在 75% 剪枝时领先 **+8.47 个百分点**（而在 `OLMoE` 上将激活宽度从训练时的 k = 8 缩减至 k = 2 时，遵循训练规则可获得 PPL 55.66 与 MMLU 36.3%，而重新归一化则得到 PPL **105 420** 与 MMLU 25.7%）。相反，在以固定激活集合权重和进行训练的*已归一化*模型（`Qwen3`、`Granite` 以及带有 $c = 2.446$ 的 sigmoid `Moonlight`）中，若不对新的留存集合 $S$ 执行重新归一化（$g_j^{\text{renorm}} = c \frac{p_j}{\sum_{e \in S} p_e}$），则会人为削弱 FFN 分支并使准确率下降 1.60–2.08 个百分点。而在已归一化的细粒度模型中，当动态将待计算的 FFN 数量从训练时的 $k$ 缩减至 $k_1 < k$ 时（`arXiv:2609.04575`），通过将 $k_1$ 个待计算专家的概率除以无需运行被丢弃 FFN 即可获得的路由器前 $k_2$（$k_2 = k$）个概率之和，即可保留精确的训练尺度。

在宽度异构系统与跨设备分布式系统中，还有另外两条频率同步回路在发挥作用。在异构架构 `HMoE`（`arXiv:2408.10681`）中，同一层内的专家具有不同的隐藏维度 $h_{\text{ffn},i}$，标准的负载均衡损失无法阻止路由频率向容量更大的大型专家偏移。引入参数规模惩罚项（`Parameter Penalty Loss`），用专家的平均维度 $M_i$ 对其激活频率进行加权，可将调用频率与计算开销同步：小型专家（宽度 2304）开始处理高频功能词，中型专家（3328–3840）处理领域词汇，大型专家（5376）则处理复杂词素和困难任务（使激活参数比例从 `ARC-Easy` 上的 20.23% 提升至 `ARC-Challenge` 上的 21.09%）。在内存受限条件下的系统级推理中，`MatMoE`（`arXiv:2611.01704`）、`Fate`（`arXiv:2502.12224`）和 `MoE-SpAc`（`arXiv:2603.09983`）等研究考虑了专家频率随时间的非平稳性：`MatMoE` 的嵌套量化位宽切换相比静态离线位宽分配带来 +4.0...18.3% 的准确率提升；`Fate` 的跨层预取以 97.15% 的准确率预测所需专家（缓存 hit rate 达 99.08%，加速高达 4.1×）；`MoE-SpAc` 中的推测式频率偏移检测器 $\Delta_{i,t} = f_{i,t} - f_{i,t-1}$ 使推理平均加速 4.04 倍；而在“单设备单专家”的无线分布式推理（`AirMoE`，`arXiv:2608.22932`）中，对专家逐层输出的均值与方差进行离线同步（$\mathbb{E}[s_m] = 0$，单位方差），即可在 `timing advance` 符号同步条件下直接在无线信道空中完成专家信号的叠加。
## 第 5 章 路由器的调优、手术与校准

### 5.1. 免训练语义初始化与路由器代数手术

当从稠密检查点构建新的 MoE 模型或修改专家组成时，路由器矩阵 $W_r \in \mathbb{R}^{N \times d}$ 的配置决定了 token 是否能被路由到相应的专用子网络中。根据 `MergeKit` 文档以及对 `mergekit/moe/router.py`（`get_gate_params`）实现的分析，在免训练构建 `FrankenMoE` 时采用三种门控初始化模式：

- **基于隐藏状态的逐层语义初始化（`gate_mode: "hidden"`，默认模式）**：将每个专家的示例正向提示词（`positive_prompts`）和可选的负向提示词（`negative_prompts`）加上 `bos_token` 前缀后输入基座模型（支持 `--load-in-8bit` 和 `--load-in-4bit` 标志），从 `output.hidden_states[:-1]` 中提取逐层表示并沿序列长度取平均（`hidden_avg`）。为了增强选择性，在每一层中将正向提示词向量减去负向提示词向量，随后对质心进行 $L_2$ 范数归一化：$w_{r,l,i} = (\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}) / \|\bar{h}_l^{(+,i)} - \bar{h}_l^{(-,i)}\|_2$，同时 `warn_degenerate_gates` 过程会通过 `torch.linalg.cond` 检查每一层矩阵的条件数，当数值高于 **5** 时发出路由退化警告。
- **嵌入初始化（`gate_mode: "cheap_embed"`）**：仅对输入层 token 嵌入的向量取平均并做 $L_2$ 归一化，并将相同的路由器矩阵复制到 Transformer 的所有层；无需模型前向传播与 GPU，但因表示基随深度发生旋转而逊于 `"hidden"`。
- **随机初始化（`gate_mode: "random"`）**：用高斯噪声 `torch.randn`（或在 $[-\sqrt{1/d}, +\sqrt{1/d}]$ 上均匀分布）填充 $W_r$，用于稀疏升级（sparse upcycling）期间的后续梯度训练。

在将专家池从 $N$ 个压缩至 $K$ 个后对**已训练路由器进行手术**时，针对删除与合并的 $W_r$ 行操作有所不同。在纯剪枝情况下，被删除专家 $i \in P$ 对应的行会从矩阵 $W_r$ 中直接剔除（同时遵循第 4.2 节所述的尺度规则）。然而，当合并簇 $G_1, \dots, G_K$ 时，合并后专家 $j$ 的概率质量必须等于所有并入其中的专家概率之和 $q_j(h) = \sum_{i \in G_j} p_i^{\text{surv}}(h)$，这在 logit 空间中对应非线性函数 $\tilde{l}_j(h) = \log \sum_{i \in G_j} \exp(w_i^\top h)$，无法通过简单地对路由器行求平均来复现。在 `PRIME` 算法中，压缩后的线性路由器矩阵 $W'_r \in \mathbb{R}^{K \times d}$ 无需反向传播，而是通过对校准隐藏状态 $H \in \mathbb{R}^{T \times d}$ 和目标分组 logit $\tilde{Z} \in \mathbb{R}^{T \times K}$ 进行岭回归以闭式解离线重建，从而保留 Hugging Face 检查点中路由器矩阵的标准格式：

$W'_r = \arg\min_{W \in \mathbb{R}^{K \times d}} \|H W^\top - \tilde{Z}\|_F^2 + \lambda_r \|W\|_F^2 = \tilde{Z}^\top H \left(H^\top H + \lambda_r I_d\right)^{-1}$类似的非线性问题也出现在合并多个微调后的 MoE 模型时（`Weight Averaging`、`TIES`、`DARE`、`WUDI`、`Fisher`、`RegMean`），此时对路由器矩阵 $W_1, \dots, W_D$ 进行线性插值会破坏专家选择逻辑（*routing breakdown*）。**黑森路由器校准方法（`HARC`，预印本 `arXiv:2606.03391`）** 最小化期望 KL 散度之和 $\sum_{i=1}^D \mathbb{E}_{x \sim \mathcal{D}_i}[\operatorname{KL}(r_i(x) \parallel r_m(x; W_m))]$，采用带有经验费雪信息矩阵 $\Sigma_i = \mathbb{E}_{x \sim \mathcal{D}_i}[H_i \otimes (x x^\top)]$ 和秩亏对角正则化 $\Sigma_{\text{reg},i} = \alpha \Sigma_i + (1 - \alpha)\operatorname{diag}(\Sigma_i)$ 的二阶泰勒二次型对其进行近似。利用克罗内克积恒等式 $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(B X A^\top)$，`HARC` 使用共轭梯度法（CG）求解线性方程组 $\left(\sum_{i=1}^D \Sigma_{\text{reg},i}\right) w_m = \sum_{i=1}^D \Sigma_{\text{reg},i} w_i$，无需显式构建大小为 $Kd \times Kd$ 的矩阵，将内存复杂度从 $\mathcal{O}(K^2 d^2)$ 降至线性的 $\mathcal{O}(Kd)$，并在数学与代码类 `OLMoE` 模型上稳定提升了全部六种合并方法的准确率。

### 5.2. 无辅助损失的动态负载均衡：PID 控制器、微偏置与 RL 轨迹

在 MoE 架构的训练、升级与微调中，经典的负载均衡辅助损失 $\mathcal{L}_{\text{bal}} = \alpha N_r \sum_{i=1}^{N_r} f_i P_i$（辅以权重为 $3.5 \times 10^{-6}$ 的 logit 幅度稳定器 `router z-loss`）会与主语言建模任务产生不可消除的梯度冲突。由 Wang 等人（`arXiv:2408.15664`）提出并成为 `DeepSeek-V3/V4`、`GLM-5`、`MiniMax-M2`、`Kimi K`、`Ling` 与 `Trinity` 标准的**无辅助损失负载均衡（`Auxiliary-Loss-Free Load Balancing`, ALF-LB）**策略，将频率控制从梯度图中移出，转而放入仅在 $\operatorname{TopK}(s_i + b_i)$ 算子内部加到亲和度分数上的不可训练缓冲偏置向量 `e_score_correction_bias` $\mathbf{b} \in \mathbb{R}^{N_r}$ 中。

从自动控制理论的视角来看，`DeepSeek-V3` 的基础符号更新规则（$\mathbf{b}^{(t+1)} = \mathbf{b}^{(t)} + \eta \operatorname{sign}(\mathbf{e}^{(t)})$，$\eta = 0.001$，其中归一化负载误差 $e_i^{(t)} = \frac{\bar{n}^{(t)} - n_i^{(t)}}{\bar{n}^{(t)}}$）本质上是一个固定步长的纯积分控制器：它无法区分误差幅度，对初始异常波动响应缓慢，且在接近平衡点时容易出现超调。在拥有 768 个专家的 18.9B 参数模型（1200 亿个 token）上，当稀疏度为 Top-3/768 时，符号法的峰值过载指标 `MaxVio` 高达 **211.19**（Top-5 时为 115.82，Top-10 时为 69.07）。统一 PID 方法 **`ID Balancing`**（`arXiv:2609.39137`，2026 年 10 月）将符号步长替换为与误差幅度成正比的积分项 $K_i e_i^{(t)}$，并加入恶化门控微分项 $K_d g_i^{(t)} \Delta e_i^{(t)}$（仅在不平衡加剧即 $e_i^{(t-1)} \Delta e_i^{(t)} > 0$ 时激活），同时将平均偏置中心化为零：

$\Delta e_i^{(t)} = e_i^{(t)} - e_i^{(t-1)}, \quad g_i^{(t)} = \mathbb{1}\!\left[e_i^{(t-1)} \Delta e_i^{(t)} > 0\right], \quad \tilde{b}_i^{(t+1)} = b_i^{(t)} + K_i e_i^{(t)} + K_d g_i^{(t)} \Delta e_i^{(t)}, \quad b_i^{(t+1)} = \tilde{b}_i^{(t+1)} - \frac{1}{N_r}\sum_{j=1}^{N_r} \tilde{b}_j^{(t+1)}$`ID Balancing` 将 Top-3/768 下的峰值 `MaxVio` 降低了超过 13 倍——从 211.19 降至 **15.33**（仅为分位数控制器的 31.11 的一半）；当模型规模从 18.9B 扩展至 **69.9B** 参数时，该算法使 `MaxVio` 几乎保持平稳（**8.36 → 7.79**，而基准方案则跃升至 75.04）。在 120B 规模（460 个专家，`arXiv:2606.07404`）的预训练中，通过在目标负载带外引入带二次增益的三区域控制器（`MOE_EXPERT_CAP_HI` = 0.003–0.005）以及将路由器学习率设为专家学习率的 1/10 到 1/100（预训练为 `0.01`，SFT 为 `0.1`），可进一步提升稳定性。

ALF-LB 的第二个动态问题集中在 **Transformer 浅层**（`Findings of EMNLP 2026`）：由于浅层输入表示的高度同质性，早期层中路由器 logit 之间的间隔较窄，因此将基于上一步 $t - 1$ 统计量计算出的偏置 $b^t$ 应用于已更新的权重 $W_t$ 会产生滞后，导致与前瞻偏置 $b^{t+1}$ 相比出现近 **60% 的路由分歧**。双偏置算法 **`DLB`（Dual-Bias Load Balancing）** 将有效偏置分解为 $b_{\text{eff}}^{t,m} = b_g^t + \Delta b_m^t$，每梯度步更新一次全局偏置 $b_g^t$，而在权重 $W_t$ 固定时于每个微批次 $m$ 之后在线更新微残差 $\Delta b_m^t$，无需额外的模型前向传播。而在微调已训练完成的模型阶段，则采用专用的路由锁定器：在 SFT 阶段，将路由器 logit 软锚定至基座模型（`RPB`，`arXiv:2609.08115`，在评估阶段关闭）可防止专长退化，将 `math20k` 上的准确率从（重新开启 LBL 时的）20.61% 提升至 **28.27%**，并将 `coding20k` 上的准确率从 33.95% 提升至 **39.59%**；在强化学习（RL）阶段，路由重放算法 `R3`（应用于 `GigaChat 4`）与 `PR2`（`arXiv:2606.03391` / MoE RL 注册表）会记录生成阶段选中的专家，并在策略更新步强制重放这些专家，从而消除采样引擎与训练引擎之间的数值不同步。

### 5.3. 压缩后路由器校准与并行系统调度

在 2026 年的文献中，关于在删除或合并专家后仅校准路由器参数是否足够一直存在积极争论。一方面，Hyeon 和 Do（`arXiv:2603.02217`）指出压缩前后的 Top-8 专家重叠度随网络深度单调下降，并提出了冻结专家时的轻量级蒸馏方法 `Router KD`，同时指出该方法在细粒度模型（`Qwen3-30B-A3B-Instruct`）上相较粗粒度模型（`Mixtral-8x7B-Instruct`）具有更高的实用价值。另一方面，对输出残差的严格分解以及基于 28 个基准测试和 12 种压缩配置的资源归一化大规模研究（EMNLP 2026）揭示了仅微调路由器的根本局限。设 $S$ 和 $S'$ 分别为原始层与压缩层的激活 Top-$k$ 集合，$T = S \cap S'$ 为二者的交集，$D = S \setminus S'$ 为丢失的专家，$R = S' \setminus S$ 为替代专家，则层误差可分解为两项：

$y_{\text{orig}}(x) - y_{\text{pruned}}^{\text{common}}(x) = \underbrace{\sum_{i \in T} \left(\tilde{g}_i^{o,S}(x) - \tilde{g}_i^{p,S'}(x)\right) E_i(x)}_{e_{\text{route}}^p \;\text{(混合权重偏移)}} + \underbrace{\sum_{i \in D} \tilde{g}_i^{o,S}(x) E_i(x) - \sum_{j \in R} \tilde{g}_j^{p,S'}(x) E_j(x)}_{e_{\text{path}}^p \;\text{(专家路径畸变)}}$仅训练路由器（`Router-Only FT`、`Router-Only KD`、`DRLM`）能够减小 $e_{\text{route}}^p$ 并调整选择边界，但在专家矩阵冻结的情况下无法补偿 $e_{\text{path}}^p$，因此在 1024 条 `C4` 样本预算下仅带来 **+0.13 个百分点**（`Router-Only FT`）、**+0.08 个百分点**（`Router-Only KD`）和 **-0.08 个百分点**（`DRLM`）的收益。在相同预算下，对所有存活参数进行无教师的标准语言模型微调（`Full FT`）仅耗费 0.213 个有效 GPU 小时和 93.7 GiB·h 内存，即可恢复 **+2.78 个百分点**（而在 3000 条 `C4` 样本上训练 1 个 epoch 可恢复 **+3.49 个百分点**，挽回 **37.3%** 的压缩损失，其中包括在 CoT 推理链上的 **+9.2 个百分点**和在 MCQA 上的 **+4.6 个百分点**），优于带教师的在线蒸馏 `Full KD`（耗费 177.2 GiB·h，提升 +1.77 个百分点），且在将校准域切换至 `OpenR1-Math` 时仍保持策略排序一致性（斯皮尔曼相关系数 0.973）。

在生产级训练与推理服务系统（`NVIDIA Megatron-Core v0.15`、`DeepSpeed-MoE`、`vLLM`）中，路由器的运行与四种系统机制深度集成。首先，在使用刚性专家容量因子 $\text{capacity} = \frac{\text{num\_tokens\_per\_rank} \times \text{topk} \times \text{capacity\_factor}}{\text{num\_experts}}$ 时，溢出 token 的丢弃在跨处理器通信之前依据最小概率策略 `--moe-token-drop-policy probs` 执行；然而，对于现代细粒度架构而言，通过 `DeepEP`（带 token 去重的跨节点通信）与 `HybridEP`（Multi-Node NVLink 域内通信）后端实现的**无丢弃调度（dropless MoE）**已成为标准，同时配合排列融合 `--moe-permute-fusion` 以及共享专家计算与 `All-to-All` 通信的重叠（`--moe-shared-expert-overlap`）。其次，**并行折叠技术（`MoE Parallel Folding`）** 将注意力的并行组与 MoE 的并行组解耦：对长上下文注意力应用高张量并行（TP）和上下文并行（CP），而细粒度专家（宽度 640–768，在此宽度下 TP 开销得不偿失）则在纯专家并行（EP）下以 `TP = 1` 在分组核函数 `TEGroupedMLP` 中执行，将 `CP` 组和 `EP` 组折叠到同一 NVLink 域内，从而使 `(CP=8, EP=8)` 配置所需的最低 GPU 数量从 64 张降至 8 张。在 `vLLM`（v0.28.0）的推理阶段，在单张 A800-80GB 加速卡上将 `Qwen3-30B-A3B` 的专家数从 128 物理削减至 96 可释放 13.50 GiB 的权重显存（从 56.93 GiB 降至 43.43 GiB），PagedAttention 管理器会自动将该显存分配给 KV 缓存（将其容量从 121,968 个 token 扩展至 268,400 个 token，即 2.20×），并将端到端生成速度提升 **1.74 倍**。

## 附录 A. 架构分析图与决策矩阵

下文给出了过分散模型 `gpt-oss-20B` 在剪枝时的多领域准确率分布图（说明困惑度与窄领域能力保留之间的背离），以及面向目标约束条件的机制选择汇总工程矩阵。

下方的汇总工程决策矩阵将 MoE 变换的实际场景与最优的选择、同步及路由器调优机制进行了对照。

| 工程场景与约束条件 | 最优选择 / 迁移机制 | 权重与频率同步协议 | 路由器调优 / 手术 | 预期效果与关键风险 |
| --- | --- | --- | --- | --- |
| **无需微调的 25–50% 通用显存压缩**（细粒度 MoE、混合流量） | `MAN`/`MSAN` 剪枝（task-agnostic）+ `SPARE` 逐层熵预算或 `PRIME` ILP | 遵守 `Trained Scale Rule`（`Raw` 模型用 `Keep`，归一化模型用 `Renorm`）；质心频率锚定 $f_i$ | 剔除被删除槽位的路由器行；对合并簇采用 `LogSumExp` 岭回归重建（`PRIME`） | 权重 VRAM 减少 23.7%，KV 缓存 2.20×，vLLM 吞吐量 1.74×；风险：违反尺度规则会使 PPL 暴跌超过 10,000 倍。 |
| **60–75% 的极限压缩**（代码、数学、CoT 推理） | `OptEP` 连续松弛 + `EWU` 或 `DPMA` 逐层权重更新 | 顺序逐层激活重算（`Sequential`）；75% 压缩且 2/4-bit 量化时每层恢复 2 个专家 + rank-8 适配器 | `EWU` 期间冻结路由器，或在 1024–3000 条样本（`C4`）上执行保留门控尺度的 `Full FT` | 在 `MATH-500` 上保持 90.2–97.0% 的准确率；风险：75% 剪枝下若无适配器会出现 CoT 逐字循环。 |
| **过分散模型剪枝**（采用高 $\lambda_{\text{aux}} \ge 0.1$ 训练，熵 >80%） | 基于多领域校准集的最小最大领域重加权评估 `MESA` | 放弃以 `WikiText-2` 困惑度作为导向（PPL 与准确率不相关）；保留已学习的归一化 | 静态删除被裁剪的路由器行，不进行梯度微调 | 保护所有领域（`GPQA` 65.48%，`GSM8K` 92.87%）；风险：全局指标会使科学类任务暴跌约 18 个百分点。 |
| **将多个同宽度的领域稠密模型组装为单一 MoE** | `MixtureKit BTX`（源自同一基座的相近供体）或 `BTS`（远距离冻结供体） | 使用 `DARE` 或 `TIES` 代替简单平均来合并注意力层和嵌入层（准确率 +6.9–9.7%） | 免训练：`mergekit-moe` `hidden`（提示词 $L_2$ 差值，控制 $\operatorname{cond}(W_r) \le 5$）；MoE 合并时采用 `HARC` CG | 无需完整预训练即可整合技能；风险：共线提示词（$\operatorname{cond} > 5$）会导致门控退化。 |
| **MoE → 稠密模型转换**（面向无动态路由的 edge/NPU） | 基于 `DO-ACP`（Gram 矩阵 $\log\det$）纯选 Top-$k$ 专家，不进行权重平均 | 拼接为 $d_{\text{dense}} = k \cdot d_{\text{expert}}$ + 依据教师平均门控尺度缩放 $W_{\text{down}}$ 矩阵 | 完全移除路由器；在约 40 亿个 token 上由 MoE 教师进行直接 KL 蒸馏 | 比稠密剪枝 `Minitron` 准确率高 +6.3 个百分点且训练快 1.6×。 |
| **跨架构专家 / 任务向量迁移**（$d_A \neq d_B$，$L_A \neq L_B$，不同激活函数） | 半正交 Procrustes 传输 `THESEUS`（针对 $\tau_A$）或双层 `BDC-Merge` / OT | 成对激活交叉协方差的精简 SVD（`P1`/`P2`，$d_A \le d_B$ 时保持范数）；GELU↔SiLU 缩放因子 $\kappa \approx 1.702$ | 审计异源供体误替（*wrong-task swap*）；植入 MoE 时使用零门控 `Gate-FP` + 短程适应 | 实现跨宽度与跨深度的正确迁移；风险：不带激活信息的静态 `P0` 迁移无法携带供体信号。 |
| **大规模专家池的预训练 / 升级**（128–768 个专家，防范坍缩与 EP 过载） | 分片切分 + `Virtual Group Init`（针对 Dense→MoE）或梯度 `Expert Upcycling` | Sigmoid 亲和度分数 + `router z-loss`（$3.5 \times 10^{-6}$）+ 不同专家尺寸下的 `Parameter Penalty` | `e_score_correction_bias` 缓冲：`ID Balancing`（带恶化门控的 PID）+ 步内微偏置 `DLB` + RL 中的 `R3` | 在不产生主语言目标梯度干扰的情况下，将峰值 `MaxVio` 从 211.19 降至 15.33。 |
## 附录 B. 已验证基准测试汇总表（2024–2026）

下表中的所有数值结果均严格依据各相应研究的原始实验协议给出。

### B.1. 细粒度模型的激进剪枝（`OptEP + EWU` 与 `PRIME`）

第一张表展示了在三个校准随机种子下对 `Qwen3-30B-A3B`（每层 128 个专家，Top-8；完整模型指标：`MATH-500` = **96.40 ± 0.12%**，`LiveCodeBench v4–v5` = **60.57 ± 0.45%**）进行压缩的结果（平均值 ± 标准误）。

| 压缩方法 | MATH-500: s = 32（移除 75%） | MATH-500: s = 48（移除 62.5%） | MATH-500: s = 64（移除 50%） | LiveCodeBench: s = 48（移除 62.5%） | LiveCodeBench: s = 64（移除 50%） | LiveCodeBench: s = 96（移除 25%） |
| --- | --- | --- | --- | --- | --- | --- |
| **Random（随机）** | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **Frequency（按频次）** | 1.40 ± 0.12 | 19.27 ± 4.48 | 66.33 ± 7.80 | 0.00 ± 0.00 | 1.87 ± 0.43 | 61.44 ± 0.25 |
| **M-SMoE（对齐合并）** | 1.33 ± 0.29 | 1.00 ± 0.31 | 1.07 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 59.83 ± 0.90 |
| **EASY-EP（演示加权）** | 31.73 ± 4.68 | 93.73 ± 0.13 | 94.60 ± 0.40 | 17.54 ± 1.92 | 54.73 ± 0.97 | 61.07 ± 0.69 |
| **REAP（门控 × 激活范数）** | 76.07 ± 3.21 | 91.93 ± 0.58 | 94.73 ± 0.24 | 38.43 ± 1.68 | 52.49 ± 0.76 | 59.83 ± 1.06 |
| **OptEP（uw，连续松弛）** | 88.40 ± 0.50 | 93.40 ± 0.20 | 94.67 ± 0.29 | 50.50 ± 1.63 | 56.22 ± 0.82 | 60.57 ± 1.19 |
| **OptEP（w，按稀有度加权）** | 83.47 ± 1.44 | 93.53 ± 0.55 | 95.47 ± 0.35 | 48.88 ± 0.37 | 54.60 ± 1.96 | **61.44 ± 1.43** |
| **OptEP (uw) + EWU（权重更新）** | **90.20 ± 0.53** | 93.27 ± 0.58 | 95.33 ± 0.41 | 52.11 ± 1.86 | **57.71 ± 0.25** | 60.70 ± 0.33 |
| **OptEP (w) + EWU（权重更新）** | 87.40 ± 2.10 | **94.40 ± 0.12** | **96.13 ± 0.07** | **53.48 ± 0.69** | 56.59 ± 1.32 | 61.19 ± 0.75 |

将联合剪枝-合并方法 `PRIME` 扩展至 `Qwen3.5-122B-A10B` 模型（每层 256 个专家；在 NVIDIA A800 上的总压缩时间为 15.5 分钟：路由追踪 295 秒、输出收集 303 秒、距离矩阵 46 秒、ILP 求解器 288 秒（每层 6.0 秒）、权重合并 0.72 秒；对于 `Qwen3-30B-A3B`，总时间为 3.5 分钟）：

| 保留专家数 (K) | 方法 | BoolQ / MMLU / OBQA / RTE (%) | MC Avg (%) | LongBench (%) | HumanEval / MBPP (%) | Coding Avg (%) | GSM8K (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **256（0% 压缩）** | **Original** | 90.18 / 86.70 / 45.80 / 85.56 | **77.06** | **54.25** | 92.68 / 90.74 | **91.71** | **93.48** |
| **192（25% 压缩）** | HC-SMoE | 86.33 / 85.53 / 46.40 / 78.70 | 74.24 | **53.88** | 80.49 / 78.57 | 79.53 | **92.80** |
| **192（25% 压缩）** | REAP | 87.77 / 76.47 / 44.00 / 80.87 | 72.28 | 37.75 | 90.24 / 90.48 | 90.36 | 90.75 |
| **192（25% 压缩）** | **PRIME** | 88.78 / 84.50 / 46.40 / 84.84 | **76.13** | 53.38 | 92.07 / 89.42 | **90.75** | 92.34 |
| **160（37.5% 压缩）** | HC-SMoE | 74.25 / 75.89 / 43.80 / 71.48 | 66.36 | 46.50 | 39.63 / 71.43 | 55.53 | 88.93 |
| **160（37.5% 压缩）** | REAP | 82.91 / 66.49 / 40.00 / 79.06 | 67.12 | 35.38 | 85.37 / 82.28 | 83.83 | 88.40 |
| **160（37.5% 压缩）** | **PRIME** | 78.96 / 75.57 / 42.20 / 83.39 | **70.03** | **49.75** | 86.59 / 85.19 | **85.89** | **90.45** |
| **144（43.75% 压缩）** | HC-SMoE | 71.19 / 68.64 / 42.60 / 70.04 | 63.12 | 45.00 | 34.76 / 59.79 | 47.28 | **85.44** |
| **144（43.75% 压缩）** | REAP | 81.65 / 60.42 / 35.00 / 84.12 | 65.30 | 30.75 | 84.15 / 79.89 | 82.02 | 81.96 |
| **144（43.75% 压缩）** | **PRIME** | 69.79 / 71.85 / 41.00 / 85.56 | **67.05** | **46.63** | 82.93 / 83.07 | **83.00** | 85.06 |


### B.2. 逐元素合并（`PuzzleMoE`）、Delta-SVD（`D²-MoE`）与过离散剪枝（`MESA`）

无训练压缩方法在粗粒度模型 `Mixtral-8x7B-v0.1` 和细粒度模型 `DeepSeek-MoE-16B` 上的对比，以及 Delta 分解 `$D^2$-MoE` 的显存（VRAM）占用与生成速度指标（批大小为 64）：

| 模型与方法 | 稀疏度 / 压缩率 | WikiText-2 PPL (↓) | ARC-c (%) | ARC-e (%) | HellaSwag (%) | WinoGrande (%) | MMLU (%) | 均值 / 速度 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mixtral-8x7B: Vanilla** | 0% (47B) | 3.84 | 56.7 | 84.1 | 64.9 | 77.2 | 67.9 | **74.1%** |
| **Mixtral-8x7B: NAEE** | 25% / 50% | 5.01 / 6.49 | 52.0 / 48.1 | 82.0 / 78.5 | 61.9 / 57.8 | 75.1 / 73.0 | 58.1 / 47.3 | 70.6% / 66.4% |
| **Mixtral-8x7B: HC-SMoE** | 25% / 50% | 5.31 / 7.65 | 50.3 / 41.1 | 79.3 / 72.0 | 61.3 / 55.5 | 75.4 / 72.1 | 59.4 / 49.0 | 70.2% / 63.8% |
| **Mixtral-8x7B: Sub-MoE** | 25% / 50% | 5.16 / 6.97 | 49.0 / 45.0 | 80.0 / 75.0 | 62.0 / 57.0 | 75.0 / 72.0 | 59.0 / 48.0 | — |
| **Mixtral-8x7B: PuzzleMoE** | 25% / 50% | **4.10 / 4.36** | **55.3 / 53.8** | **83.2 / 82.4** | **64.2 / 63.3** | **75.5 / 75.8** | **66.8 / 65.7** | **73.2% / 72.6%** |
| **Mixtral-8x7B: D²-MoE** | 60% (18.68B, 34.8 GB) | 6.35 | — | — | — | — | — | **277.72 词元/秒** (481 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 70% (14.01B, 26.1 GB) | 8.15 | — | — | — | — | — | **300.33 词元/秒** (386 TFLOPs) |
| **Mixtral-8x7B: D²-MoE** | 80% (9.33B, 17.3 GB) | 12.95 | — | — | — | — | — | **313.29 词元/秒** (290 TFLOPs) |
| **DeepSeek-MoE-16B: Vanilla** | 0% (16B) | 6.51 | 44.6 | 75.9 | 58.1 | 70.1 | 37.8 | **62.6%** |
| **DeepSeek-MoE-16B: HC-SMoE** | 25% / 50% | 24.48 / 89.94 | 36.7 / 22.3 | 65.1 / 41.9 | 44.3 / 31.2 | 65.7 / 55.3 | 24.5 / 23.0 | 53.7% / 42.6% |
| **DeepSeek-MoE-16B: Sub-MoE** | 25% / 50% | 8.48 / 13.71 | 40.0 / 32.0 | 72.0 / 63.0 | 54.0 / 44.0 | 70.0 / 65.0 | 27.0 / 22.0 | — |
| **DeepSeek-MoE-16B: PuzzleMoE** | 25% / 50% | **6.68 / 6.88** | **44.0 / 43.0** | **75.7 / 75.2** | **57.2 / 56.3** | **70.6 / 70.3** | **37.2 / 36.9** | **62.4% / 62.1%** |

过离散模型 `gpt-oss-20B` 在移除 25% 专家（每层 32 → 24 个专家）时在 11 项基准测试上的完整结果表（5 个随机种子的均值与 95% 置信区间）：

| 方法 (r = 0.25) | AIME'25 | GSM8K | GPQA | ARC-C | ARC-E | OBQA | PIQA | MMLU | MMLU-Pro | WinoGr. | IFEval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Unpruned Baseline** | 76.67 ± 3.27 | 88.86 ± 0.38 | 64.47 ± 1.46 | 95.30 ± 0.27 | 98.32 ± 0.15 | 92.99 ± 0.45 | 83.34 ± 0.36 | 84.01 ± 0.10 | 72.51 ± 0.22 | 76.78 ± 1.04 | 91.67 ± 0.67 |
| **MESA (Minimax)** | 63.33 ± 6.06 | **92.87 ± 0.45** | **65.48 ± 4.2** | 92.66 ± 0.8 | 97.60 ± 0.3 | 90.38 ± 1.2 | **80.73 ± 1.5** | 79.51 ± 0.6 | **67.25 ± 0.9** | 69.59 ± 2.1 | 89.92 ± 1.1 |
| **REAP** | **73.33 ± 9.7** | 89.31 ± 1.8 | 47.72 ± 5.6 | 91.63 ± 1.0 | 95.03 ± 0.7 | **92.18 ± 1.0** | 74.90 ± 2.0 | 77.36 ± 0.8 | 64.27 ± 1.2 | **78.44 ± 2.4** | **90.88 ± 0.9** |
| **RM-Uniform** | 46.67 ± 8.5 | 83.24 ± 1.5 | 56.85 ± 5.1 | 94.36 ± 0.6 | 97.56 ± 0.4 | **92.18 ± 0.9** | 74.85 ± 1.8 | **80.31 ± 0.5** | 66.32 ± 0.8 | 69.27 ± 2.3 | 86.07 ± 1.4 |
| **EvoESAP** | 56.67 ± 8.0 | 78.32 ± 2.0 | 44.16 ± 4.5 | **94.96 ± 0.6** | **97.64 ± 0.3** | 89.18 ± 1.1 | 80.40 ± 1.5 | 80.15 ± 0.5 | 66.69 ± 0.9 | 65.88 ± 2.5 | 74.07 ± 1.3 |
| **Random Pruning** | 33.33 ± 7.2 | 78.54 ± 2.3 | 49.75 ± 4.8 | 90.01 ± 1.2 | 96.46 ± 0.5 | 86.97 ± 1.5 | 78.61 ± 1.6 | 74.76 ± 0.9 | 56.06 ± 1.3 | 72.91 ± 2.8 | 89.68 ± 1.2 |


### B.3. `MoE-to-Dense` 转换、路由器 Hessian 校准（`HARC`）与训练尺度法则

蒸馏阶段前，从教师模型 `Qwen3-30B-A3B` 提取并初始化的约 3.4B 参数稠密学生模型质量（基准教师模型 `Qwen3-30B-A3B` = 79.65%，稠密教师模型 `Qwen3-32B` = 81.14%）：

| 稠密模型提取配置 | WinoGrande (%) | HellaSwag (%) | ARC-E (%) | ARC-C (%) | MMLU (%) | 均值 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **DO-ACP, K = 8（无合并的纯剪枝）** | **57.0** | **41.1** | **57.4** | **29.9** | **31.7** | **43.41** |
| **迭代式稠密剪枝 D2D（最佳调度方案）** | 52.9 | 36.8 | 55.6 | 28.7 | 27.0 | 40.20 |
| **SF × OC（频次 + HC-SMoE 输出聚类）** | 53.1 | 33.1 | 49.3 | 24.7 | 27.3 | 37.52 |
| **SF × AB（频次 + MC-SMoE 锚点合并）** | 52.2 | 31.6 | 47.1 | 23.1 | 27.5 | 36.31 |
| **单步稠密剪枝 D2D（Qwen3-32B → 3.4B）** | 51.7 | 27.7 | 38.9 | 22.4 | 25.7 | 33.28 |
| **随机 FFN + 教师注意力 / 完全随机（Random）** | 53.4 / 51.2 | 28.0 / 25.3 | 34.7 / 28.9 | 22.2 / 22.4 | 25.2 / 23.0 | 32.70 / 30.15 |

在不对专家进行梯度训练的情况下合并数学与代码 `OLMoE` 模型时，使用 `HARC` 方法进行路由器校准的结果：

| 专家合并算法 | GSM8K (%) | MATH500 (%) | Math Avg (%) | HumanEval+ (%) | MBPP+ (%) | Code Avg (%) | Overall (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **独立供体模型（上限）** | 69.20 | 17.53 | 43.37 | 33.50 | 39.95 | 36.73 | 40.05 |
| **Weight Averaging（无 HARC / + HARC）** | 65.53 / 65.54 | 16.86 / 16.64 | 41.20 / 41.09 | 20.27 / 20.73 | 35.07 / 36.82 | 27.67 / **28.78** | 34.43 / **34.93** |
| **Fisher Merging（无 HARC / + HARC）** | 67.23 / 66.87 | **18.35** / 17.51 | 42.79 / 42.19 | 19.70 / 20.39 | 34.85 / 36.03 | 27.28 / **28.21** | 35.03 / **35.20** |
| **TIES-Merging（无 HARC / + HARC）** | 66.40 / 67.07 | 15.75 / 16.48 | 41.08 / **41.78** | 26.45 / 27.29 | 35.93 / 35.83 | 31.19 / **31.56** | 36.13 / **36.67** |
| **DARE（无 HARC / + HARC）** | 65.34 / 65.58 | 14.98 / 15.05 | 40.16 / **40.32** | 29.57 / **31.36** | 36.77 / 36.82 | 33.17 / **34.09** | 36.67 / **37.20** |
| **RegMean（无 HARC / + HARC）** | 70.48 / **70.76** | 16.80 / 17.41 | 43.64 / **44.09** | 24.47 / 25.11 | 36.81 / 37.04 | 30.64 / **31.08** | 37.14 / **37.58** |
| **WUDI-Merging（无 HARC / + HARC）** | 69.45 / 70.06 | 17.43 / 17.96 | 43.44 / **44.01** | 28.73 / 29.61 | 36.72 / **38.19** | 32.73 / **33.90** | 38.08 / **38.96** |

训练尺度法则（`Trained Scale Rule`：`Keep`——保留原始未归一化尺度，对比 `Renorm`——对存活专家强制重归一化）的验证，以及在 50% 剪枝率下相对于 `MoNE` 常数的对数困惑度（log-PPL）损失恢复比例：

| 模型（路由器训练模式） | 训练尺度增益 @25%（百分点） | 训练尺度增益 @50%（百分点） | 训练尺度增益 @75%（百分点） | log-PPL 恢复率 (C4 / Zyda-2): Tilt (r = 32) | log-PPL 恢复率 (C4 / Zyda-2): Reroute (Trained) |
| --- | --- | --- | --- | --- | --- |
| **OLMoE**（训练时未进行重归一化 → `Keep` 更优） | **+4.50** | **+3.39** | **+3.09** | 23.7% / 22.3% | 12.4% / 9.3%（神经元 1x：**28.0% / 26.6%**） |
| **DeepSeek-V2-Lite**（未重归一化 → `Keep` 更优） | **+0.79** | **+4.67** | **+8.47** | 13.9% / 14.1% | **29.8% / 27.2%** |
| **Moonlight**（带 Sigmoid 重归一化 → `Renorm` 更优） | -0.17 | **+1.68** | **+1.60** | **33.8% / 31.5%** | 18.1% / 15.2% |
| **Granite**（带 Softmax 重归一化 → `Renorm` 更优） | **+0.28** | **+2.08** | **+0.27** | 在所有比例下均优于 `MoNE` | 基线重路由 |


### B.4. 联合国语言语料旗舰级混合与多语言 MoE 系统（2025–2026）

根据 Sber 研发团队的技术报告，开源混合架构 `GigaChat 4 708B`（41B 激活参数，256+1 个专家，`Reasoning` 模式）与 2026 年领先 MoE 旗舰模型的指标对比，以及来自法语、西班牙语和阿拉伯语/英语同行评审论文中专用系统的结果：

| 基准测试 / 指标 | GigaChat 4 708B (RU, Sber 报告) | DeepSeek V4.1 Flash 1017 (ZH) | GLM 5.3 (ZH) | Mistral Large 4 1T-A52B (FR/EU) | 联合国语料专用 MoE 研究结果 |
| --- | --- | --- | --- | --- | --- |
| **AIME 2025（数学，%）** | 93.33 (Instant: 68.75) | **97.60** | 93.13 | 97.08 | `NeuronMoE`（EACL 2026，拉巴特）：在 Llama-3.2-3B / Qwen-1.5 上专家数量减少 **-41.7%...-50.0%**，而 MMLU 差异仅 0.1–0.4%。 |
| **GPQA Diamond（科学，%）** | 82.83 | **90.91** | 90.40 | 87.37 | `GZSL-MoE`（HAL 法国，8 个专家，Top-2）：在未见过的 3D LiDAR 类别上，mIoU 从 12.2%（`3DGenZ`）提升至 **24.1%**（总 mIoU 为 **38.5%**）。 |
| **LiveCodeBench v6（代码，%）** | 88.82 | **90.14** | 82.67 | 84.64 | `MoECORN`（SEPLN 2026 西班牙，10 个编码器，含 `BSC-LT/ModernBERT`，50.9 万参数，CPU 上 23 毫秒/步）：Micro-F1 **0.59**，Macro-F1 **0.57**。 |
| **SWE-bench Verified (%)** | 80.89 | 79.40 | **86.67** | 79.60 | 俄罗斯科学院系统编程研究所（ИСП РАН）量化方法（Poymanov，2026）：结合路由器权重 $G_i(x)$ 的 Hessian 矩阵与 INT2/INT3 量化可将 `Qwen3-30B-A3B` 和 `Mixtral` 压缩至 **2.8 bit**。 |
| **Function Calling FCLv4 (%)** | **79.55** (37B: 72.00) | 72.18 | 68.29 | 70.68 | `GigaChat 4` IFBench（指令遵循）：**80.33%**，对比 DeepSeek V4.1 的 75.67%、Mistral Large 4 的 71.00% 以及 GLM 5.3 的 55.67%。 |
| **GraphWalks（1M 上下文，%）** | 74.92 | **79.09** | 78.35 | 78.45 | `Terminal-Bench 2.1`：GigaChat 4 708B 为 69.66%（37B 为 39.33%），GLM 5.3 为 **88.70%**，DeepSeek V4.1 为 87.64%，Mistral Large 4 为 83.33%。 |
## 附录 C. 参考代码清单与配置

下文提供了基于 Python 语言（PyTorch / NumPy / SciPy）实现的核心机制（自包含且张量维度一致），以及构建与分布式训练的声明式配置。

### 代码清单 C.1. 具有 Sigmoid 分组路由器、偏置缓冲区和 PID 均衡（`ID Balancing`）的细粒度 MoE 模块

该实现将 Hugging Face `Transformers` 仓库中的工业级路由器架构（`Glm5NextTextTopkRouter`、`MiniMaxM2TopKRouter`、`MixtralExperts`）与无惩罚项的 PID 偏置控制算法 `ID Balancing`（`arXiv:2609.39137`）相结合。

Python
```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SigmoidGroupTopKRouter(nn.Module):
    """
    DeepSeek-V3 / GLM-5 / MiniMax-M2 一代路由器：
    独立 Sigmoid + 仅用于 Top-K 选择的不可训练缓冲区 e_score_correction_bias +
    节点分组过滤 + 用于均衡偏置的 ID-PID 更新。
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
        assert num_experts % num_groups == 0, "num_experts 必须能被 num_groups 整除"
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_groups = num_groups
        self.topk_groups = topk_groups
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

        # 路由器质心权重以 FP32 存储，以保证数值稳定性
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=hidden_dim ** -0.5)

        # 用于 ID-PID 控制器的选择偏置与上一轮负载误差的不可训练缓冲区
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("prev_load_error", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        # hidden_states: (B, S, D) -> (N, D)，其中 N = B * S
        flat_x = hidden_states.reshape(-1, self.hidden_dim).to(torch.float32)
        router_logits = F.linear(flat_x, self.weight)  # (N, E)

        # 1. 区间 (0, 1) 内的独立 Sigmoid 亲和度
        scores = torch.sigmoid(router_logits)  # (N, E)

        # 2. 严格仅针对离散选择算子添加均衡偏置
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)  # (N, E)

        # 3. 按组受限的路由（每组内 Top-2 候选者之和）
        experts_per_group = self.num_experts // self.num_groups
        grouped = scores_for_choice.view(-1, self.num_groups, experts_per_group)
        group_scores = grouped.topk(k=min(2, experts_per_group), dim=-1).values.sum(dim=-1)  # (N, G)
        top_group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False).indices

        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, top_group_idx, True)
        score_mask = group_mask.unsqueeze(-1).expand(-1, self.num_groups, experts_per_group).reshape(-1, self.num_experts)
        masked_choice_scores = scores_for_choice.masked_fill(~score_mask, float("-inf"))

        # 4. 选择最终 Top-K 索引并收集无偏置的 Sigmoid 权重
        topk_indices = torch.topk(masked_choice_scores, k=self.top_k, dim=-1, sorted=False).indices  # (N, K)
        topk_weights = scores.gather(1, topk_indices)  # (N, K)

        # 5. 可选的重新归一化并乘以学得的缩放因子 c
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        return router_logits, topk_weights, topk_indices

    @torch.no_grad()
    def step_id_pid_bias(self, topk_indices: torch.Tensor, k_i: float = 0.015, k_d: float = 0.010):
        """
        在优化步骤结束时更新 e_score_correction_bias（ID Balancing）：
        同时考虑失衡幅度（K_i * e_i）以及恶化门控导数（K_d * g_i * delta_e_i）。
        返回 MaxVio（过载）和 MinVio（欠载）指标。
        """
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.float32)
        # 在分布式训练（EP/DP）中，此处需调用 dist.all_reduce(counts, op=ReduceOp.SUM)
        mean_load = counts.mean().clamp_min(1e-8)

        # 负误差 e_i < 0 表示过载，正误差 e_i > 0 表示欠载
        err = (mean_load - counts) / mean_load
        delta_err = err - self.prev_load_error
        worsening_gate = ((self.prev_load_error * delta_err) > 0.0).to(torch.float32)

        updated_bias = self.e_score_correction_bias + k_i * err + k_d * worsening_gate * delta_err
        # 零均值中心化可在不改变 Top-K 排序的情况下消除偏置漂移
        self.e_score_correction_bias.copy_(updated_bias - updated_bias.mean())
        self.prev_load_error.copy_(err)

        max_vio = ((counts - mean_load) / mean_load).max().item()
        min_vio = ((mean_load - counts) / mean_load).max().item()
        return max_vio, min_vio

class FineGrainedSwiGLUMoEBlock(nn.Module):
    """由 3D 张量构成的路由 SwiGLU 专家池 + 常驻激活的共享专家。"""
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

### 代码清单 C.2. 专家筛选与剪枝（`REAP`、`MAN`、`DO-ACP`）、遵循 `Trained Scale Rule` 的重路由以及 `MoE-to-Dense` 提取

该代码清单实现了一阶评分的统一族 $S_j(b, \alpha, \beta)$、基于 Gram 信息矩阵对数行列式的贪心 D-最优多样性子集选择 `DO-ACP`、严格遵循 `Trained Scale Rule` 的重路由，以及 `MoE-to-Dense` 稠密模块的构建。

Python
```
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_first_order_scores(
    gate_weights: torch.Tensor,   # (M, E): M 个校准 token 上的门控权重（Top-K 之外为 0）
    expert_norms: torch.Tensor,   # (M, E): 专家输出的 L2 范数 ||E_j(x_t)||_2
    b: int = 1,
    alpha: int = 1,
    beta: int = 1,
) -> torch.Tensor:
    """
    重要性评分的统一族 S_j(b, alpha, beta)：
      - Frequency: (0, 0, 0) | SEER: (0, 1, 0) | EAN: (0, 0, 1)
      - REAP（条件型）: (1, 1, 1) | MAN（任务无关型）: (1, 0, 1) | MSAN: (1, 0, 2)
    """
    active_mask = (gate_weights > 0).to(torch.float32)  # (M, E)
    n_routed = active_mask.sum(dim=0).clamp_min(1.0)    # (E,)
    terms = active_mask * (gate_weights.clamp_min(0.0) ** alpha) * (expert_norms.clamp_min(0.0) ** beta)
    raw_sum = terms.sum(dim=0)
    return raw_sum / (n_routed ** b)

@torch.no_grad()
def select_experts_do_acp(
    saliency_scores: torch.Tensor,  # (E,): ACP 或 REAP 评分
    mean_outputs: torch.Tensor,     # (E, D): 校准期间专家的平均输出向量
    k_retain: int,
    jitter_eps: float = 1e-6,
) -> list[int]:
    """
    D-最优专家选择（DO-ACP, NeurIPS 2026）：
    贪心最大化重要性加权 Gram 矩阵的 log det(G_{S, S})，
    联合优化个体显著性与相互多样性。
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
    router_logits: torch.Tensor,      # (N, E): 裁剪前的原始 logits
    retained_indices: torch.Tensor,   # (K_ret,): 保留专家的索引（K_ret >= top_k）
    top_k: int,
    router_type: str = "softmax",     # "softmax" 或 "sigmoid"
    trained_with_renorm: bool = True, # OLMoE / DeepSeek-V2-Lite 为 False；Qwen3 / Granite / Moonlight 为 True
    routed_scale_c: float = 1.0,
):
    """
    在专家剪枝后的重路由过程中严格遵循 Trained Scale Rule。
    防止非归一化模型发生困惑度爆炸，以及归一化模型发生信号衰减。
    """
    if router_type == "softmax":
        full_scores = F.softmax(router_logits.float(), dim=-1)
    else:
        full_scores = torch.sigmoid(router_logits.float())

    # 仅在保留专家集合 R 中选择 Top-K
    surv_scores = full_scores.index_select(dim=-1, index=retained_indices)  # (N, K_ret)
    top_vals, local_idx = torch.topk(surv_scores, k=top_k, dim=-1)          # (N, top_k)
    global_idx = retained_indices[local_idx]

    if trained_with_renorm:
        # Renorm 模式：仅在新的激活保留专家集合 S 上进行归一化
        gates = routed_scale_c * (top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20))
    else:
        # Keep (Raw) 模式：保留原始专家库中的未归一化概率 p_j
        gates = top_vals

    return gates, global_idx

@torch.no_grad()
def extract_moe_to_dense_ffn(
    w_gate_all: torch.Tensor,       # (E, d_exp, D)
    w_up_all: torch.Tensor,         # (E, d_exp, D)
    w_down_all: torch.Tensor,       # (E, D, d_exp)
    selected_experts: list[int],    # 恰好为通过 select_experts_do_acp 选出的 k 个索引
    mean_active_gates: torch.Tensor # (k,): 教师模型中 k 个专家各自的平均激活门控权重
):
    """
    无权重平均的纯 MoE -> Dense SwiGLU 提取（宽度 d_dense = k * d_exp），
    并对输出投影 W_down 进行成比例缩放。
    """
    idx = torch.tensor(selected_experts, dtype=torch.long, device=w_gate_all.device)
    dense_w_gate = w_gate_all.index_select(0, idx).reshape(-1, w_gate_all.shape[-1]).contiguous()
    dense_w_up = w_up_all.index_select(0, idx).reshape(-1, w_up_all.shape[-1]).contiguous()

    # 在水平拼接前对 W_down 分块进行缩放，以保持该层的幅度
    scaled_downs = [
        mean_active_gates[pos] * w_down_all[exp_id]
        for pos, exp_id in enumerate(selected_experts)
    ]
    dense_w_down = torch.cat(scaled_downs, dim=-1).contiguous()  # (D, k * d_exp)
    return dense_w_gate, dense_w_up, dense_w_down
```

### 代码清单 C.3. SwiGLU 权重同步（匈牙利算法对齐与 Sinkhorn 传输）及 `PRIME` 路由器重建

该代码清单展示了 SwiGLU 神经元联合三矩阵置换问题的求解、基于 Sinkhorn–Knopp 最优传输的软对齐，以及通过分组 `LogSumExp` logits 的岭回归对压缩路由器进行的解析重建（`PRIME`）。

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
    将 SwiGLU 专家 B 同步置换对齐到质心 A（Git Re-Basin + REAM）。
    形状：wg, wu -> (d_ff, d_model); wd -> (d_model, d_ff); act -> (M, d_ff)。
    保持乘积 SiLU(x W_gate^T) * (x W_up^T) 的不变性。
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
    通过熵正则化 Sinkhorn–Knopp 最优传输实现专家软对齐。
    返回置换尺度的双随机传输矩阵 T_plan（行和与列和均为 1）。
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
    calib_hidden: np.ndarray,      # (T, d_model): 该层的校准输入 H
    orig_router_w: np.ndarray,     # (N, d_model): 原始路由器矩阵 W_r
    clusters: list[list[int]],     # K 个非空的专家索引列表 G_1 ... G_K（已剔除被删除的专家）
    lambda_ridge: float = 1e-3,
    fit_bias: bool = True,
):
    """
    在 PRIME 中完成合并与剪枝后，对压缩路由器 W'_r (K, d_model) 进行解析重建。
    通过目标 logits log sum_{i in G_j} exp(w_i^T h) 复现合并簇的概率之和。
    """
    t_tokens, d_model = calib_hidden.shape
    k_clusters = len(clusters)
    orig_logits = calib_hidden @ orig_router_w.T  # (T, N)

    z_tilde = np.zeros((t_tokens, k_clusters), dtype=np.float64)
    for j, group in enumerate(clusters):
        g_logits = orig_logits[:, group]
        m_max = np.max(g_logits, axis=-1, keepdims=True)
        z_tilde[:, j] = m_max[:, 0] + np.log(np.sum(np.exp(g_logits - m_max), axis=-1))

    # 按专家维度中心化，利用 Softmax 对常数平移的不变性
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
### 代码清单 В.4. 无矩阵 Hessian 路由器校准（`HARC`）与跨架构 Procrustes 传输（`THESEUS`）

本代码清单实现了以下内容：(1) 无矩阵共轭梯度求解器 `HARC`（内存复杂度为 $\mathcal{O}(Kd)$），用于在合并多个 MoE 模型时对齐融合后的路由器；(2) 闭式半正交算子 `THESEUS`，用于在不同维度（$d_A \neq d_B$）之间迁移专家增量，在 $d_A \le d_B$ 时精确保持 Frobenius 范数，在 $d_A > d_B$ 时执行压缩正交投影；以及无门控专家权重从 `GELU → SiLU` 的解析缩放。

Python
```
import numpy as np

def harc_calibrate_merged_router(
    source_routers: list[np.ndarray],  # 包含 D 个形状为 (K, d_model) 的路由器矩阵 W_i 的列表
    calib_inputs: list[np.ndarray],    # 包含 D 个形状为 (N_i, d_model) 的校准激活矩阵 X_i 的列表
    damping_alpha: float = 0.90,
    max_cg_iters: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """
    Hessian-Aware Router Calibration (HARC)：免训练对齐融合路由器 W_m，
    通过复杂度为 O(K * d) 的 Kronecker Fisher 精度矩阵 Sigma_{reg, i} 与矩阵 V 的无矩阵乘法实现。
    """
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _apply_reg_precision(v_mat: np.ndarray, x_data: np.ndarray, w_src: np.ndarray) -> np.ndarray:
        n_samples = x_data.shape[0]
        probs = _softmax(x_data @ w_src.T)                       # (N, K)
        vx = x_data @ v_mat.T                                    # (N, K)
        # 基于 Softmax logits 的 KL 散度 Hessian：H(r) u = (diag(r) - r r^T) u = r * (u - <r, u>)
        dot_rv = np.sum(probs * vx, axis=-1, keepdims=True)      # (N, 1)
        h_vx = probs * (vx - dot_rv)                             # (N, K)
        full_cov_term = (h_vx.T @ x_data) / n_samples            # (K, d_model)

        # 对角正则化项 Lambda_i = diag(Sigma_i)：diag(H) = r * (1 - r)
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
    tau_source: np.ndarray,   # (d_out_A, d_in_A)：供体专家的增量 (theta_ft_A - theta_base_A)
    h_in_source: np.ndarray,  # (M, d_in_A)：供体 A 的成对输入激活
    h_in_target: np.ndarray,  # (M, d_in_B)：受体 B 的成对输入激活
    h_out_source: np.ndarray, # (M, d_out_A)：供体 A 的成对输出激活
    h_out_target: np.ndarray, # (M, d_out_B)：受体 B 的成对输出激活
) -> np.ndarray:
    """
    在不同维度 d_A != d_B 之间进行跨架构专家任务向量迁移 (THESEUS)。
    当 d_A <= d_B 时精确保持范数 ||tau_target||_F == ||tau_source||_F；当 d_A > d_B 时进行压缩投影。
    """
    u_in, _, vt_in = np.linalg.svd(h_in_source.T @ h_in_target, full_matrices=False)
    t_in = u_in @ vt_in   # (d_in_A, d_in_B)

    u_out, _, vt_out = np.linalg.svd(h_out_source.T @ h_out_target, full_matrices=False)
    t_out = u_out @ vt_out # (d_out_A, d_out_B)

    tau_target = t_out.T @ tau_source @ t_in  # (d_out_B, d_in_B)
    return tau_target

def convert_gelu_ffn_to_silu_analytic(w1_gelu: np.ndarray, w2_gelu: np.ndarray, kappa: float = 1.7123):
    """
    基于 QuickGELU 恒等式 z * sigmoid(kappa * z) == (1 / kappa) * SiLU(kappa * z)，
    将双矩阵专家 GELU(x W1^T) W2^T 的权重解析缩放至 SiLU(x W1'^T) W2'^T 基。
    """
    w1_silu = kappa * w1_gelu
    w2_silu = (1.0 / kappa) * w2_gelu
    return w1_silu, w2_silu
```

### 代码清单 В.5. `FrankenMoE`（`mergekit-moe`）的声明式构建及配合 `DeepEP` 的 `Megatron-Core v0.15` 配置

第一个配置定义了在 `mergekit-moe` 中免训练构建三专家模型，并基于正例与负例提示词采用逐层差分门控初始化 `gate_mode: hidden`。第二个配置展示了在 `NVIDIA Megatron-Core v0.15` 中启动细粒度 MoE 架构分布式训练的经过验证的参数，包含灵活的无丢弃（dropless）调度器 `DeepEP`、无辅助损失的偏置更新、共享专家重叠以及置换融合（permute fusion）。

YAML
```
# mergekit-moe 配置 (config_moe.yaml)
# 运行：mergekit-moe config_moe.yaml ./merged_moe_out --copy-tokenizer --load-in-8bit
base_model: NousResearch/Hermes-2-Pro-Mistral-7B
gate_mode: hidden
dtype: bfloat16
experts_per_token: 2
experts:
  - source_model: NousResearch/Hermes-2-Pro-Mistral-7B
    positive_prompts:
      - "请逐步详细解释系统的架构权衡，并制定结构化计划。"
      - "Explain the underlying mechanism clearly and follow all formatting instructions."
    negative_prompts:
      - "请写出没有论证的简短只言片语回答。"
  - source_model: BioMistral/BioMistral-7B-DARE
    positive_prompts:
      - "患者因急性炎症临床表现入院；请进行鉴别诊断。"
      - "Analyze the pharmacokinetics, clinical trial endpoints, and molecular pathway interactions."
    negative_prompts:
      - "请编写一个不含状态处理的 JavaScript Web 服务器脚本。"
  - source_model: codellama/CodeLlama-7b-Instruct-hf
    positive_prompts:
      - "请用 C++20 实现线程安全的无锁内存池，并优化 PyTorch 内核。"
      - "Implement a production-ready distributed algorithm in Python with strict type annotations and unit tests."
    negative_prompts:
      - "避免面向初学者的基础语法解释以及没有错误处理的不完整代码片段。"
```

Bash
```
# 在 NVIDIA Megatron-Core v0.15+ 中启动细粒度 dropless MoE 的分布式训练
# 支持 MoE Parallel Folding（在 NVLink 域内折叠 CP 和 EP，并为注意力和专家使用独立的 TP）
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
