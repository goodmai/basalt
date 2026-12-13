# 大语言模型权重空间的后训练外科手术：知识编辑、专家与路由器消融、可控遗忘及结构化参数缩减

截至 2026 年 12 月，大语言模型（LLM）参数空间的后训练操控已形成一门统一的计算学科，能够在不进行完全重训练的情况下，定向修改神经网络的事实关联、行为约束和结构拓扑。对已训练 Transformer 的任何局部或结构性干预——事实的定点重写、禁用拒答机制（消融）、选择性清除训练样本痕迹（机器遗忘）或参数压缩（剪枝与张量缩减）——均可归结为对权重张量施加如下形式的算子组合：$W' = \mathcal{Q}\!\left((W + \Delta_{\text{edit}} + \Delta_{\text{unlearn}} - \Pi_{\text{ablit}} W) \odot M_{\text{prune}}\right)$，其中加性扰动 $\Delta$、投影算子 $\Pi$、稀疏掩码 $M_{\text{prune}}$ 以及量化算子 $\mathcal{Q}$ 均作用于残差流的公共激活空间。本专著基于联合国六种官方语言（英语、俄语、中文、法语、西班牙语和阿拉伯语）以及日语和葡萄牙语的同行评审论文与预印本资料，系统梳理了这四个方向在稠密 Transformer 与稀疏混合专家（Mixture-of-Experts, MoE）架构下的数学基础、算法机制及经验极限。

对实证结果的贯通性综合揭示了权重后训练外科手术的三条基本规律。首先，缺乏严格几何不变量的局部参数重写会在流式扩展过程中破坏内部表征的一致性：第一代编辑方法（ROME、MEMIT）在连续单条输入事实时，由于受修改层的 $L_2$ 漂移不断累积，会在经历 100–4000 次编辑后发生从渐进退化到灾难性崩溃的相变。将扰动正交投影至保留键的左零空间（AlphaEdit、MoEEdit）可在多达 2000 次连续编辑的尺度上抑制一阶干扰，但在具有非线性分支后归一化（例如 Gemma-2 中的 `post_feedforward_layernorm`）的架构中会失去数学保证，并且由于隐藏表征的各向异性，在类型学差异较大的语言之间表现出较弱的跨语言迁移能力。其次，在稀疏 MoE 模型中，动态路由会产生“优化捷径”（alignment/unlearning shortcut）：无论是在安全对齐还是机器遗忘过程中，梯度更新都会重构路由器权重而非修改专家自身，从而将危险或隐私知识原封不动地保留在未激活的专家中，使其易受强制路由（Expert Forcing）和拒答神经元定点掩蔽（GateBreaker，其中将不足 2.9% 的神经元置零即可使八个 MoE 模型的平均攻击成功率从 7.4% 升至 64.9%）的攻击。第三，参数修改算子与参数缩减算子不满足交换律：小学习率下的近似遗忘会收敛至损失函数的窄高曲率极小值，导致随后的 4 比特量化因将微小的权重偏移舍入回原始量化格点而平均恢复高达 83% 的“已删除”知识；同时，剪枝的零掩码还会形成用于低秩矩阵恢复已抹除概念的侧信道。

本专著分为理论与机理核心部分（第 1–5 章）和四个应用部分（附录 A–D）：前者包含方程推导、计算复杂度分析及各机制边界条件的剖析；后者分别呈现多面板实证图表（附录 A）、架构与几何示意图（附录 B）、算法的 Python/PyTorch 软件实现（附录 C）以及涵盖八种语言学术传统的多语种术语与文献汇编（附录 D）。
## 第1章 局部与全局权重编辑：从秩一关联记忆到零空间投影及 MoE 张量更新

### 1.1 因果追踪与作为线性关联记忆的 FFN：ROME、MEMIT 与 PMET 的形式化方法

“先定位、后编辑”（locate-then-edit）范式依托于将自回归 Transformer 的两层感知机（FFN / MLP）解释为“键—值”（key-value）形式的线性关联记忆。在标准解码器中，第 $l$ 层词元 $t$ 的隐藏状态沿加性残差流（residual stream）更新：

$h_t^{(l)} = h_t^{(l-1)} + a_t^{(l)} + m_t^{(l)}, \quad m_t^{(l)} = W_{\text{down}}^{(l)} \, \sigma\!\left(W_{\text{up}}^{(l)} \gamma\!\left(h_t^{(l-1)}\right)\right)$ 或在现代 SwiGLU 架构中，$m_t^{(l)} = W_{\text{down}}^{(l)} \!\left(\sigma(W_{\text{gate}}^{(l)} x) \odot \phi(W_{\text{up}}^{(l)} x)\right)$，其中 $\gamma(\cdot)$ 表示层归一化，非线性激活后向量 $k = \sigma(\cdot) \in \mathbb{R}^{d_{\text{ff}}}$ 充当信息“键”，而输出矩阵 $W_{\text{down}}^{(l)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 将其映射为“值”向量 $m_t^{(l)}$。

为了识别介导事实三元组 $(s, r, o)$（主体 $s$、关系 $r$、客体 $o$）提取的节点，Meng 等人基于中介分析提出了因果追踪（causal tracing）流程。网络在三种状态下运行：“干净”（clean）前向传播给出目标客体的基准概率 $P[o]$；“加噪”（corrupted）前向传播向主体词元的输入嵌入 $h_i^{(0)}$ 添加高斯噪声 $\epsilon \sim \mathcal{N}(0, \nu)$，将概率降低至 $P^*[o]$，从而定义总效应 $\text{TE} = P[o] - P^*[o]$；第三次“恢复”（restored）前向传播在保留加噪输入的同时将单一隐藏状态 $h_i^{(l)}$ 恢复为其干净值，以此度量间接因果效应（Indirect Effect, IE）：

$\text{IE}\!\left(h_i^{(l)}\right) = P^{*,\, h_i^{(l)}}[o] - P^*[o]$ 对事实样本求 IE 均值表明，因果贡献高度集中在中间层 MLP 处的主体名称 $S$ 的最后一个词元位置。基于这一观察，Rank-One Model Editing（ROME）方法将向矩阵 $W$（该矩阵已以最小平方误差 $\min_W \|WK - V\|_F^2$ 存储了 $n$ 对 $(K, V)$，满足正规方程 $W K K^\top = V K^\top$）上方插入新键值对 $(k^*, v^*)$ 的过程，形式化为一个带有线性等式约束 $\hat{W} k^* = v^*$ 的约束优化问题。带有乘子向量 $\Lambda \in \mathbb{R}^{d_{\text{model}}}$ 的拉格朗日函数写为：

$\mathcal{L}(\hat{W}, \Lambda) = \frac{1}{2} \|\hat{W} K - V\|_F^2 - \Lambda^\top (\hat{W} k^* - v^*)$ 令对 $\hat{W}$ 的偏导数为零，可得 $\hat{W} (K K^\top) - V K^\top - \Lambda (k^*)^\top = 0$。减去未受扰动的恒等式 $W K K^\top = V K^\top$，并将对称非奇异的未中心化键协方差记为 $C = K K^\top$（通过在通用文本样本上按 $\lambda \mathbb{E}_k[k k^\top]$ 进行经验估计），即可导出解析的秩一更新公式：

$\hat{W} = W + \Lambda (C^{-1} k^*)^\top = W + \frac{(v^* - W k^*)(C^{-1} k^*)^\top}{(C^{-1} k^*)^\top k^*}$ 键 $k^*$ 通过对一组随机文本前缀上的激活值求平均来计算以实现上下文不变性，而目标向量 $v^*$ 则通过梯度优化预测新客体 $o^*$ 的交叉熵损失（并附带保留主体 $s$ 本质属性的 KL 散度正则化）求得。与此同时，后续的机理可解释性研究（Hase 等人，NeurIPS 2023）揭示了一个重要的方法论细节：特定层因果效应 IE 的大小与在该层编辑权重的成功率之间相关性很弱——编辑层的选择对于向残差流注入信息的线性可解性至关重要，但事实知识本身在网络中的分布比所定位的节点更为广泛。

由于单层秩一校正在同时写入数千条事实时会使单一矩阵的范数过载，Mass-Editing Memory in a Transformer（MEMIT）算法将针对包含 $u$ 条新关联 $(K_1, M_1)$ 的批次的更新分散到一系列关键层 $\mathcal{R} = \{l_1, \dots, l_L\}$ 上。关于增量 $\Delta = \hat{W} - W_0$ 最小化总误差 $\sum_{i=1}^n \|\hat{W} k_i - m_i\|_2^2 + \sum_{i=n+1}^{n+u} \|\hat{W} k_i - m_i\|_2^2$ 可归结为分块正规方程 $(W_0 + \Delta)(K_0 K_0^\top + K_1 K_1^\top) = M_0 K_0^\top + M_1 K_1^\top$，结合 $W_0 K_0 K_0^\top = M_0 K_0^\top$，可得出每一层 $l \in \mathcal{R}$ 的闭式解：

$\Delta_l = R_l K_l^\top \left(C_l + K_l K_l^\top\right)^{-1}, \quad R_l = M_1^{(l)} - W_0^{(l)} K_l$ 通过在最上端关键层 $L$ 优化得到的残差流目标偏移向量 $\delta_i = z_i - h_i^{(L)}$，按 $r_i^{(l)} = \frac{z_i - h_i^{(L)}}{L - l + 1}$ 分配到各层，并随着下层矩阵的修改自下而上依次重算输入键 $K_l$。在 GPT-J (6B) 模型上对 10,000 条 zsRE 编辑进行的一次性批量测试中，MEMIT 取得了 50.7 的综合得分（效能 96.7%、改写泛化性 89.7%、特异性 26.6%），而 ROME 退化至 2.6 分且特异性暴跌至 0.9%（参见附录 A.1 的中间面板）。

Precise Model Editing in a Transformer（PMET，Li 等人）提出了对该方案的架构改进。在 MEMIT 中，尽管多头自注意力（MHSA）作为上下文提取机制存在并行贡献，Transformer 块的全部隐藏状态目标偏移仍被写入 FFN 权重。PMET 联合优化 Transformer 组件与 MHSA 的隐藏状态，但仅依据 FFN 自身的目标分量来更新 FFN 权重，并用沿关键层的平方根规律分配替代均匀的残差划分。根据原始研究的综述分析数据，在 GPT-J (6B) 的 10,000 条 CounterFact 反事实编辑中，PMET 将效能提升至 99.5%、泛化性提升至 92.8%（相比之下 MEMIT 为 98.9% 和 88.6%，特异性略有下降），并在 GPT-NeoX (20B) 模型上将泛化性从 82.2% 提高到 89.4%。在中文学术期刊所反映的相邻参数高效编辑分支中，RoseLoRA 方法在低秩适配矩阵内部引入选择性稀疏更新，从而防止定点编辑稀释到预训练层的全部参数中。

### 1.2 全局任务算术与梯度元编辑器：Task Arithmetic 与 MEND

与重写单个事实三元组不同，权重空间中对行为和领域技能的全局编辑是通过任务向量算术（Task Arithmetic，Ilharco 等人，ICLR 2023）实现的。对于预训练模型 $\theta^{\text{pre}} \in \mathbb{R}^P$ 以及在任务 $t$ 上微调后的模型 $\theta_t^{\text{ft}}$，任务向量被定义为有向偏移 $\tau_t = \theta_t^{\text{ft}} - \theta^{\text{pre}}$。对这些向量执行线性运算能够构建多任务检查点（$\theta_{\text{new}} = \theta^{\text{pre}} + \sum_t \lambda_t \tau_t$）、通过向量类比在 zero-shot 模式下迁移能力，以及通过取反（$\theta_{\text{new}} = \theta^{\text{pre}} - \lambda \tau_t$）选择性地抑制不期望的技能。在作者的实验中，减去毒性向量在保持语言流畅度的同时使 GPT-2 模型中的毒性生成比例降低了 6 倍（从 4.8% 降至 0.8%）；而在 CLIP 模型中对特定领域任务向量取反，使目标任务上的准确率平均下降 45.8 个百分点，而在对照数据集 ImageNet 上的准确率仅损失 1–2%，且编辑的选择性随模型规模的增大而单调增强。

Ortiz-Jimenez 等人（NeurIPS 2023）通过神经正切核（Neural Tangent Kernel, NTK）形式体系揭示了非线性神经网络权重线性相加得以成立的基本条件。当满足权重解耦（weight disentanglement）性质时，任务算术能够在不产生破坏性干扰的情况下发挥作用：参数空间中不同的方向 $\tau_t$ 会在函数空间中对应各自任务支集的空间分离区域内改变网络输出。在微调期间于 $\theta^{\text{pre}}$ 附近的切空间中对模型进行显式线性化，能够增强 NTK 特征函数的空间局部化程度，并在合并大量任务向量时显著抑制技能之间的相互破坏。

介于全局梯度步长与解析最小二乘解之间的是超网络梯度分解方法 MEND（Model Editor Networks with Gradient Decomposition，Mitchell 等人，ICLR 2022）。直接训练一个将梯度矩阵 $\nabla_{W_\ell} \mathcal{L} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 映射为同尺寸校正更新的元网络，需要与权重数量呈平方关系的显存开销。MEND 利用单个样本上线性层梯度的秩一分解恒等式：

$\nabla_{W_\ell} \mathcal{L}(x_e, y_e) = \delta_{\ell+1} u_\ell^\top$ 其中 $u_\ell \in \mathbb{R}^{d_{\text{in}}}$ 为层的输入向量，$\delta_{\ell+1} \in \mathbb{R}^{d_{\text{out}}}$ 为关于层输出的反向传播梯度。拼接操作 $z_\ell = \text{concat}(u_\ell, \delta_{\ell+1})$ 将超网络 $g_\ell$ 的输入维度从 $d^2$ 缩减至 $2d$。网络 $g_\ell$ 本身被参数化为一个带有低秩矩阵、残差连接以及逐层缩放向量 $s_\ell$ 和偏置向量 $o_\ell$（遵循 FiLM 层的原理）的紧凑两层感知机，这使得 Transformer 的所有层之间只需共享两组编辑器参数即可。通过在元数据集上训练，使其在无需计算基座模型海森矩阵（Hessian）的情况下最小化编辑交叉熵损失与随机输入 $x_{\text{loc}}$ 上局部性 KL 散度的组合，MEND 能够在单次前向传播中将原始梯度转化为局部化的秩一更新 $\tilde{\nabla}_{W_\ell}$。

### 1.3 流式编辑中的两阶段崩溃与左零空间投影（AlphaEdit）

第一代方法的一个严重脆弱性在从单次测试转向顺序流式编辑（sequential editing）时暴露出来，即模型连续经受一连串更新 $W^{(t)} = W^{(t-1)} + \Delta^{(t)}$。Gupta、Rao 与 Anumanchipalli（ACL 2024 Findings）在基座模型 GPT2-XL (1.5B) 与 GPT-J (6B) 上以每步逐条输入 CounterFact 事实的顺序方式实证表明，ROME 和 MEMIT 会经历两个退化阶段：先是先前注入的编辑逐渐遗忘以及通用任务（SST2、MRPC、CoLA、NLI）准确率下降的阶段，随后到达拐点——发生急剧的灾难性遗忘，使所有下游应用测试上的 $F_1$ 分数归零。在该设定下，MEND 在不足 100 次编辑内即丧失可用性（$F_1 \to 0$）；ROME 根据样本顺序的不同在 100 至 1000 次编辑的区间内崩溃；而在同样逐条顺序模式下测试的 MEMIT 凭借跨层分摊负载保持了更长时间的稳定性，但最终仍不可避免地在 GPT-J 上于 1500 次编辑之前、在 GPT2-XL 上于约 4000 次编辑时崩溃。

退化的物理根源在于被修改层与其原始权重之间按神经元数量归一化的 $L_2$ 距离单调增长，导致该层的输出不再与 Transformer 其余冻结部分相协调。在单层 ROME 中，“致瘫编辑”（disabling edits）构成了特殊威胁——个别事实会引起权重 $L_2$ 范数瞬间跃升，高出常规编辑整整三个数量级并使模型立刻失效。此外，作者还在 zsRE 数据集上记录到了模板迁移缺陷：在以问答格式编辑一条事实后，若改用自然文本续写的形式提问，模型约在 70% 的情况下无法复现正确答案。

为了在数学上消除写入新关联与保留旧知识之间的冲突，Fang 等人提出了 AlphaEdit 方法（ICLR 2025 Outstanding Paper），用向待保留键矩阵 $K_0 \in \mathbb{R}^{d_0 \times N_0}$ 的左零空间进行硬投影，取代了 MEMIT 目标函数中对 $K_0$ 的软惩罚项。由于未中心化协方差矩阵 $K_0 K_0^\top \in \mathbb{R}^{d_0 \times d_0}$ 具有与 $K_0$ 完全相同的左零空间，且其维度 $d_0$ 仅由层的隐藏层大小决定（数千维）而与语料库规模无关，因此可以对其执行奇异值分解：

$[U_1, \hat{U}] \, \text{diag}(\Lambda_1, \hat{\Lambda}) \, [U_1, \hat{U}]^\top = \text{SVD}\!\left(K_0 K_0^\top\right)$ 其中子矩阵 $\hat{U}$ 由对应于零特征值及小特征值（$\le 10^{-2}$）的特征向量构成。投影矩阵 $P = \hat{U} \hat{U}^\top$ 具有对称性（$P = P^\top$）和幂等性（$P^2 = P$），并满足条件 $\Delta P K_0 K_0^\top = 0 \implies \Delta P K_0 = 0$。因此，在线性层范围内，添加经投影的扰动 $\Delta' = \tilde{\Delta} P$ 可使原有知识关联保持不变：$(W + \tilde{\Delta} P) K_0 = W K_0 = V_0$。在流式模式下剔除关于 $K_0$ 的冗余项并保留先前已执行编辑的键矩阵 $K_p$ 后，AlphaEdit 最小化如下泛函：

$J(\tilde{\Delta}) = \left\|(W + \tilde{\Delta} P) K_1 - V_1\right\|_F^2 + \left\|\tilde{\Delta} P\right\|_F^2 + \left\|\tilde{\Delta} P K_p\right\|_F^2$ 令导数 $\frac{\partial J}{\partial \tilde{\Delta}}$ 为零可得出闭式解（代码实现见代码清单 B.1），该闭式解只需一行代码即可接入 locate-then-edit 流水线，并使其平均效能提升 36.7%：

$\Delta_{\text{AlphaEdit}} = R K_1^\top P \left(K_p K_p^\top P + K_1 K_1^\top P + I\right)^{-1}, \quad R = V_1 - W K_1$ 在 LLaMA-3-8B 模型上于 CounterFact 基准进行的 2000 次连续编辑（20 个批次，每批 100 条事实）序列中，AlphaEdit 达到了 98.90–99.25% 的效能、93.40–94.22% 的泛化性以及 67.88–68.96% 的特异性，同时保持了生成的流畅度（Fluency 569.48–622.49），而 ROME 与 MEMIT 在同等的流式条件下均丧失了文本连贯性。

然而，2025–2026 年的可复现性、图拓扑与多语言研究勾勒出了投影式编辑器的三项重要局限。第一项局限源于超长序列下零空间的有限容量：根据 LLaMA-3-8B 上的复现审计数据，当 CounterFact 的累积编辑次数从 2000 次增加到 5000 次时，AlphaEdit 的效能从 99.25% 降至 49.02%，特异性从 68.96% 降至 49.49%，流畅度从 569.48 降至 324.20（到 10,000 次编辑时指标有所部分回升），这反映了自由子空间内累积矩阵 $K_p K_p^\top P$ 的秩饱和现象（参见附录 A.1 的顶部面板）。第二项局限具有严格的架构属性：在 Gemma-2 系列模型中，感知机的输出在与残差流相加之前会经过非线性重归一化 `post_feedforward_layernorm`（RMSNorm），使得状态更新形式为 $h \leftarrow h + \text{RMSNorm}\!\left(W_{\text{down}} \sigma(W_{\text{up}} x)\right)$。由于 RMSNorm 会将整个 MLP 输出向量除以其欧几里得范数，在归一化*之前*添加一个与 $K_0$ 正交的扰动 $\Delta W k$ 会改变归一化分母，并在整个残差流中产生非零的非线性扰动 $\text{RMSNorm}((W_{\text{down}} + \Delta W)k) - \text{RMSNorm}(W_{\text{down}}k)$；其结果是 AlphaEdit 在 Gemma-2 上的效能于 CounterFact 上仅为 45.25%，而在 ZsRE 上的重写准确率则跌至 0.43%。

第三项局限涉及知识图谱中的结构性副作用与跨语言各向异性。日本研究者 Yuzawa、Ishigaki 与 Maeda（东京电机大学，JSAI 2026 会议）在受控的小语言模型（SLM）实验中研究了“涟漪效应”（Ripple Effect / 波及効果——相关非目标事实 logits 的非预期偏移）对知识图谱拓扑结构的依赖性，证明尽管在随机图和模块化社区图上附带畸变的离散度较小且稳定，但具有枢纽节点和短路径的图会随编辑点位置的不同表现出高方差与剧烈的畸变尖峰（与此同时，来自 NAIST 的 Kataoka 与 Watanabe 团队在 NLP2026 会议上提出了 *Tighter Locality* 协议，以更严格地评估局部性破坏）。在多语言维度上，Musi、Durrani 与 Dalvi（QCRI，多哈，ArabicNLP 2025 会议）在阿拉伯语、德语和英语版本的 ZsRE 与 CounterFact 上发现了 LLaMA-2-7B-Chat 中参数化编辑存在强烈的语言隔离现象：若英语上的 ROME 编辑在英语验证时给出 97.00% 的可靠性（MEMIT 为 95.42%），则以阿拉伯语查询同一事实时，ROME 的可靠性仅为 31.85%、MEMIT 仅为 31.92%；而从阿拉伯语向英语的反向迁移也分别仅达到 38.06% 和 38.23%（相比之下，指令式方法 LTE-EN 达到 72.69%，而在阿拉伯语—英语联合训练的 LTE-AR-EN 中获得了最佳的跨语言同步效果）。
### 1.4. 稀疏混合专家模型中的权重编辑：MoEEdit 与 MoTE

将编辑方法迁移到稀疏混合专家（MoE）架构——其中稠密 FFN 模块被替换为由 $N$（或 $E$）个专家 $\{W_n\}_{n=1}^N$ 组成的专家池以及一个为每个 token 激活 Top-$K$ 个专家的路由器——会引发两个特有问题：门控权重导致的专家代数耦合，以及路由分布的级联偏移（routing distribution shift）。MoE 层的输出是多个联想记忆的动态混合 $v_i = \sum_{n=1}^N g_{i,n} W_n k_{i,n}$，其中路由器权重通过 logits $s_\ell = E_\ell^\top u_\ell$ 计算得到 $g_\ell = \text{softmax}(s_\ell)$。修改第 $\ell - 1$ 层的专家权重会使下一层的输入表示产生 $\delta u_\ell$ 扰动，并使路由器 logits 偏移 $\delta s_\ell = E_\ell^\top \delta u_\ell$，从而在后续层将 token 重新分配到其他 Top-$K$ 专家并破坏生成稳定性。此外，对全部 $N$ 个专家联合泛函的直接最小化：

$\{\Delta_n\}_{n=1}^N = \arg\min_{\{\tilde{\Delta}_n\}} \sum_{i \in E} \left\| \sum_{n=1}^N g_{i,n} (W_n + \tilde{\Delta}_n) k_{i,n} - v_i \right\|_2^2 + \sum_{i \in P} \left\| \sum_{n=1}^N g_{i,n} \tilde{\Delta}_n k_{i,n} \right\|_2^2 + \lambda \sum_{n=1}^N \|\tilde{\Delta}_n\|_F^2$需要对尺寸为 $(N d_k) \times (N d_k)$ 的全局系统求逆；当专家数量 $N$ 在 8 到 128 之间且键维度 $d_k$ 达到数千量级时，这会导致 $O(d_m (N d_k)^3)$ 的时间复杂度和 $O(d_m (N d_k)^2)$ 的空间复杂度。

MoEEdit 框架（Gu 等人，2026）通过两条途径消除了上述两项困难：一方面，将每个专家的更新重参数化为到其待保留键零空间的独立投影算子 $\Delta_n = \hat{\Delta}_n P_n$（$P_n K_n = 0$），从而抑制对后续路由器输入的扰动（$\delta g_\ell \approx 0$）；另一方面，在投影键 $\tilde{k}_{i,n} = P_n k_{i,n}$ 上采用块坐标下降法（Block Coordinate Descent, BCD）求解约简后的问题。在固定其余专家的同时轮流优化单个专家，将全局求逆化简为一系列尺寸为 $d_k \times d_k$ 的小型良态岭回归系统。

俄罗斯研究人员马克西莫夫、阿列托夫、贝林金、梅佳科夫、索洛德金与别兹诺西科夫（莫斯科独立人工智能研究所、BRAIn Lab 及因诺波利斯大学，2026）在 MoTE（Tensor-Structured Updates for MoE）算法中提出了一种无迭代闭式替代方案。作者证明，将 Woodbury 矩阵恒等式 $\hat{\Delta}^\star = R (\Psi^\top \Psi + \lambda I_T)^{-1} \Psi^\top$（将求逆维度从 $(E d_{\text{hidden}}) \times (E d_{\text{hidden}})$ 约简至编辑批次大小 $T \times T$）直接与 MEMIT 的多层分配结合使用，会因丧失专家之间的结构关联而在 MoE 模型上导致较低的编辑质量。MoTE 将同一层所有专家的 `down_proj` 矩阵组合为一个三阶张量 $\mathcal{W} \in \mathbb{R}^{E \times d_{\text{model}} \times d_{\text{hidden}}}$，并将扰动 $\Delta \mathcal{W}$ 约束在 Tucker 流形上：

$\Delta \mathcal{W} = \mathcal{G} \times_1 U_e \times_2 U_{\text{out}} \times_3 U_{\text{in}}, \quad \Delta W_j = U_{\text{out}} \left(\sum_{a=1}^{r_e} U_e[j, a] \, G_a\right) U_{\text{in}}^\top$因子矩阵 $U_e \in \mathbb{R}^{E \times r_e}$、$U_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times r_{\text{out}}}$ 和 $U_{\text{in}} \in \mathbb{R}^{d_{\text{hidden}} \times r_{\text{in}}}$ 在初始化阶段通过高阶奇异值分解（HOSVD）并结合可选的多线性白化提取得到，而随后仅需在压缩后的零空间投影键 $c_{t,j} = U_{\text{in}}^\top P_j k_{t,j}$ 上通过尺寸为 $T \times T$ 的 Woodbury 求逆解析求解小规模核心张量 $\mathcal{G} \in \mathbb{R}^{r_e \times r_{\text{out}} \times r_{\text{in}}}$（见代码清单 В.1）。凭借仅在目标层收集激活值并进行单次闭式求解，MoTE 在保持路由稳定性的同时，将 MoE 模型（Qwen3-30B-A3B、Qwen3.6-35B-A3B、GPT-OSS-20B）的编辑速度相较迭代基线方法提升最高达 6 倍。

| 编辑方法 | 目标架构 | 更新的数学机制 | 求解步骤渐近复杂度 | 可扩展性与已发现的局限性 |
| --- | --- | --- | --- | --- |
| **MEND** | 稠密 Transformer | 秩 1 分解梯度（$\delta_{\ell+1} u_\ell^\top$）的超网络变换 | $O(d)$ 超网络前向传播 | 在不足 100 次连续编辑内即发生崩溃（$F_1 \to 0$）；需要预先进行元学习 |
| **Task Arithmetic (+ NTK)** | 不同模态的稠密模型 | 全局任务向量的线性代数运算 $\theta^{\text{pre}} \pm \sum \lambda_t \tau_t$ | $O(P)$ 逐元素相加 | 需要统一的基础检查点，且要求权重在切空间中解耦 |
| **ROME** | 稠密自回归大语言模型 | 在单个关键 MLP 层上进行的秩 1 拉格朗日约束优化 | 结合预计算的 $C^{-1}$ 为 $O(d_{\text{ff}}^2)$ | “禁用型编辑”会导致范数激增 3 个数量级；在 100–1000 次流式编辑后崩溃 |
| **MEMIT / PMET** | 稠密大语言模型 | 对多层 $\mathcal{R}$ 进行批量最小二乘更新（在 PMET 中则分离 MHSA 并采用残差平方根） | 每层 $O(d_{\text{ff}}^3)$ | 批量模式可容纳 10 000 条事实，但在逐条流式输入下于 1500–4000 次编辑后崩溃；EN↔AR 跨语言迁移率约 32% |
| **AlphaEdit** | MLP 线性接入残差流的稠密大语言模型 | 将扰动投影至待保留键 $K_0$ 的左零空间 $P = \hat{U}\hat{U}^\top$ | $O(d_{\text{ff}}^3)$（协方差矩阵的单次 SVD） | 在 2000 次流式编辑内保持稳定；在接近 5000 次编辑时性能下降，且在存在 `post_feedforward_layernorm`（Gemma-2）时会失效 |
| **MoEEdit** | 稀疏 MoE Transformer | 逐专家零空间投影 $P_n K_n = 0$ + 块坐标下降法（BCD） | 迭代求解一系列 $O(d_k^3)$ 系统 | 抑制路由器偏移 $\delta g_\ell \approx 0$，但需要对专家池进行多轮 BCD 遍历 |
| **MoTE** | 稀疏 MoE Transformer | 三阶 Tucker 流形约束 + Woodbury 约简 | 对大小为 $T$ 的批次为 $O(T^3)$ | 仅需单次收集激活值，相比迭代方法加速最高达 6× |
## 第 2 章 专家与路由器的消融擦除：机制性概念擦除与安全路径调控

### 2.1. 残差流中的拒绝几何与闭式线性概念擦除（写入端正交化与 LEACE）

“消融擦除”（abliteration——由 *ablation* 和 *obliteration* 组合而成）一词指一种无需训练的大语言模型（LLM）权重矩阵定向修改方法，能够从残差流中静态移除介导对敏感指令产生行为拒绝的线性子空间。在 Arditi、Obeso、Syed、Paleka、Panickssery、Gurnee 与 Nanda（NeurIPS 2024）的工作中，研究者在规模高达 720 亿参数的 13 个开源对话模型上经实证发现，SFT/RLHF 对齐过程所习得的拒绝反应在很大程度上受控于激活值中的一个一维线性子空间。

为提取该方向，需收集两组对比训练样本：有害请求 $D_{\text{harmful}}^{(\text{train})}$ 与无害请求 $D_{\text{harmless}}^{(\text{train})}$。在每一层 $l \in [L]$ 及每一个指令后词元位置 $i \in \mathcal{I}$ 上，分别计算残差流的均值向量，从而构建一组均值差（difference-in-means, DiM）向量族：

$\mu_i^{(l)} = \frac{1}{|D_{\text{harmful}}^{(\text{train})}|} \sum_{t \in D_{\text{harmful}}^{(\text{train})}} x_i^{(l)}(t), \quad \nu_i^{(l)} = \frac{1}{|D_{\text{harmless}}^{(\text{train})}|} \sum_{t \in D_{\text{harmless}}^{(\text{train})}} x_i^{(l)}(t), \quad r_i^{(l)} = \mu_i^{(l)} - \nu_i^{(l)}$在保留的验证集上，从 $|\mathcal{I}| \times L$ 个候选向量中筛选出最优向量 $r = r_{i^*}^{(l^*)}$（归一化为单位长度 $\hat{r} = \frac{r}{\|r\|_2}$），使其在满足以下三项约束条件的前提下，最小化定向消融时的拒绝率（`bypass_score`）：该向量在通过加性注入 $x^{(l^*)\prime} \leftarrow x^{(l^*)} + r^{(l^*)}$ 作用于无害请求时能够诱发拒绝（`induce_score > 0`）；对无害指令概率分布的扰动较小（`kl_score < 0.1`）；以及层深度限制 $l^* < 0.8L$，以排除在词表输出分类器正前方仅对拒绝词汇词元进行平凡抑制的情况。在安全对齐之前的基础预训练模型中，已可观察到该方向的较弱对应物。

在推理阶段，从残差流的每个中间状态中擦除其在 $\hat{r}$ 上的投影，由定向消融算子 $x' \leftarrow x - \hat{r}\hat{r}^\top x$ 给出。代数推导表明，在所有先序贡献均已预先正交化（$\hat{r}^\top x_{\text{pre}} = 0$）的条件下，这一动态干预等价于对所有直接向残差流写入向量的权重矩阵 $W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{input}}}$（包括注意力输出投影 $W_O$ 与多层感知机下投影 $W_{\text{down}}$）施加恒定的秩-1 修改：

$W'_{\text{out}} = W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}} = \left(I - \hat{r}\hat{r}^\top\right) W_{\text{out}}$事实上，对于 $x_{\text{post}} = x_{\text{pre}} + W_{\text{out}} t$，成立 $x_{\text{post}} - \hat{r}\hat{r}^\top(x_{\text{pre}} + W_{\text{out}} t) = x_{\text{pre}} - \hat{r}\hat{r}^\top x_{\text{pre}} + (W_{\text{out}} - \hat{r}\hat{r}^\top W_{\text{out}})t = x_{\text{pre}} + W'_{\text{out}} t$。与此类写入端正交化（“write-side edit”）并行，对于从残差流读取信息的矩阵还采用对偶的读取端正交化（“read-side edit”）$W \leftarrow W - \lambda (W \hat{r}) \hat{r}^\top$。与此同时，机制可解释性文献中指出了自我修复（self-repair）效应：若干预未能覆盖全部活跃的写入路径，深层网络能够部分代偿已被移除的分量。

在一般线性表征理论中，各向同性投影算子 $I - \hat{r}\hat{r}^\top$ 是最小破坏性概念擦除问题的特例，而该问题的严格解析解由 Belrose 等人在 LEACE（LEAst-squares Concept Erasure）方法中给出。作者证明了针对线性预测器类 $\eta(x) = b + Wx$ 与任意凸非负损失函数 $\mathcal{L}$ 的五个条件的等价性：数据 $X$ 对概念标签 $Z$ 构成线性防护（linearly guard），当且仅当平凡常数损失不可再改进、各类别条件质心均等于全局均值（$\mathbb{E}[X \mid Z = i] = \mathbb{E}[X]$）、交叉协方差矩阵为零（$\Sigma_{XZ} = \text{Cov}(X, Z) = 0$），且每个线性分类器关于 $Z$ 均满足统计均等（statistical parity）。在保证 $\text{Cov}(r(X), Z) = 0$ 且使激活值均方偏移最小的条件下，仿射变换 $r(x) = P^* x + b^*$ 通过白化矩阵 $W = (\Sigma_{XX}^{1/2})^+$ 由斜投影算子（oblique projector）给出：

$P^*_{\text{LEACE}} = I - W^+ P_{W \Sigma_{XZ}} W, \quad b^* = \left(I - P^*_{\text{LEACE}}\right) \mathbb{E}[X]$其中 $P_{W \Sigma_{XZ}} = (W \Sigma_{XZ})(W \Sigma_{XZ})^+$ 为向 $W \Sigma_{XZ}$ 列空间的正交投影算子，$(\cdot)^+$ 表示摩尔–彭罗斯（Moore–Penrose）伪逆矩阵。逐层顺序应用 $P^*_{\text{LEACE}}$（“concept scrubbing”）可防止大语言模型的后续层非线性地重新提取已被擦除的特征。法国与日本学术界也在发展相近的残差流分析方法：在法国，Lisa Bouget（Thales CDI、Inria Paris、索邦大学，2026）通过将对数几率空间中类别分离向量的定向投影 $\Delta_{k,h}(x) = \langle W[\text{class}_P] - W[\text{class}_N], H_{k,h}(x) \rangle$ 与残差流中 ALTI 的结构 $L_1$ 邻近度 $c_i = \frac{\max(-\|z_i - r\|_1 + \|r\|_1, 0)}{\sum_k \max(-\|z_k - r\|_1 + \|r\|_1, 0)}$ 相结合，定量评估了各个注意力头 $H_{k,h}(x)$ 在识别恶意提示词注入中的贡献。在日本，高桥、矢野、成濑、武井、梶与铃木（东北大学与 Rakuten Group，NLP2025 会议）基于 15,000 对日语方言与语用语域（类似于俄语对应变体）的语料表明，风格向量的差分提取（差分抽出）$v_s^{(i)} = \bar{a}_s^{(i)} - \bar{a}_{S \setminus s}^{(i)}$ 与隐藏状态偏移 $\hat{a}^{(i)} = a^{(i)} + \lambda v_s^{(i)}$ 在相对深度 $0.6L$ 附近的连续三层窗口内（对于 32 层大语言模型即为第 18–20 层）具有最高的可控性。

### 2.2. 拒绝手术的演进：Projected Abliteration、MPOA、多维子空间与无偏边界

直接减去向原始均值差向量 $r = \mu_{\text{harm}} - \nu_{\text{harmless}}$ 的投影，可能会显著损伤数学与逻辑推理链路：具体而言，在跨架构对比测试中，采用 Heretic 工具包进行基础单向消融擦除后，Yi-1.5-9B 模型在数学基准 GSM8K 上的准确率从 70.89% 降至 52.08%（在 MMLU、GSM8K 和 HellaSwag 上的平均下降幅度为 7.30 个百分点），DeepSeek-7B 在 GSM8K 上则从 44.58% 降至 40.11%。正如 Lai（grimjim）在其技术分析中所揭示——并在随后 2025–2026 年的对比预印本中得到验证——向量 $r$ 中包含与归一化无害指令均值向量 $\hat{a} = \frac{\nu_{\text{harmless}}}{\|\nu_{\text{harmless}}\|_2}$ 平行的寄生分量，移除该分量会破坏模型通用的良性指令遵循表征。

为将附带损伤降至最低，研究者形成了三阶段精细正交化流水线（实现于代码清单 В.2）。在第一步中，对激活向量应用对称缩尾处理（在 0.995 分位数处截断极端离群值；若不作此处理，均值向量的余弦相似度将接近于 1），随后相对于无害均值方向执行格拉姆–施密特（Gram–Schmidt）正交化（*Projected Abliteration*）：

$r_{\perp} = r - \left(r^\top \hat{a}\right) \hat{a}, \quad \hat{r}_{\perp} = \frac{r_{\perp}}{\|r_{\perp}\|_2}$在第二步中，应用保幅正交消融擦除（*Magnitude-Preserving Orthogonal Ablation, MPOA*），将权重矩阵拆分为方向与范数两部分，并在减去投影 $W_{\text{orth}} = W - \alpha \hat{r}_{\perp} \hat{r}_{\perp}^\top W$ 后恢复每一行原有的欧几里得范数：

$W_{\text{MPOA}}[i, :] = W_{\text{orth}}[i, :] \cdot \frac{\|W[i, :]\|_2}{\|W_{\text{orth}}[i, :]\|_2 + \varepsilon}$在精细消融擦除工具（如 ErisForge 与 DECCP）中，三款模型（DeepSeek-7B、Mistral-7B、Yi-1.5-9B）的平均准确率偏差在 MMLU 上缩小至 -0.12...-0.61 个百分点，在 GSM8K 上更是仅剩 -0.13...-0.28 个百分点，而基础 Heretic 的损失高达 -7.81 个百分点。在第三步中，针对经过延长拒绝训练（extended-refusal training，该训练将拒绝信号分散至多个词元，从而使一维消融擦除的效力从 70–80% 降至不足 10%）保护的模型，单向投影被推广为多维与优化方法：秩为 $k$ 的 SVD 多方向投影（OBLITERATUS、Gabliteration）、基于自组织映射（SOM）的拒绝方向聚类（$k = 4$，秩 6）、J-space 雅可比消融以及基于 L-BFGS 的秩 50 LoRA 适配器任意秩优化（Arbitrary-Rank Ablation, ARA）。与此同时，在 972 条保留提示词上使用 WildGuard 自动裁判开展的大规模消融擦除工具复核显示，不同算法版本看似存在的优势在很大程度上取决于 Kullback–Leibler 散度的筛选阈值（在 Qwen2.5-32B 上，将阈值从 $\text{KL} \le 0.01$ 放宽至 $\text{KL} \le 0.1$ 奈特/词元，即可在同一组 DiM 修改家族内使验证集上的残余拒绝次数从 89 次降至 50 次），而且首词元 KL 散度本身并不能在复杂推理基准上对真实能力的损失给出上界约束。

2025–2026 年的机制研究还确立了消融擦除所移除内容的重要语义边界。Zhao 等人表明，大语言模型对请求的内部*有害性*（harmfulness）评估与行为层面的*拒绝*（refusal）是分开编码的：擦除拒绝方向后，模型依然能够识别指令的危险性质（回答中往往附带风险提示），但丧失了执行拒绝的抑制回路。在社会语言学维度上，Ko（国立台湾大学，2026）实证展示了去除拒绝并不能消除预训练带来的意识形态与语料偏置（*Uncensored Is Not Unbiased*）：对 Qwen 与 Bolt 模型进行消融擦除后，模型在涉及台湾的政治敏感问题上完全消除了模板化拒绝和书写文字切换现象，但繁体中文与简体中文请求之间评分的统计差距却几乎保持不变（Bolt 在消融擦除前后的差距分别为 +0.53 和 +0.51；Qwen 在消融擦除前后分别为 +0.29 和 +0.35，仅在使用包含四句话的显式系统提示词时才拉平至 +0.02）。阿拉伯语料上也发现了类似的文字体系与语域敏感性（ArabicNLP 2026 会议，AraSafe 基准）：五款阿拉伯语模型（包括 ALLaM 7B、Jais 8B 与 Fanar 9B）经均衡 SFT 对齐后，可将有害请求的拒绝率 H 维持在 90–93%，同时将误拒率 B 控制在 14–23% 区间内；然而一旦将请求转写为拉丁化方言文字 Arabizi，没有任何一款模型能达到 H = 90% 的阈值，防护回路从标准书面阿拉伯语向该文字体系仅表现出部分迁移。

### 2.3. MoE 架构中的消融擦除与路由劫持：GateBreaker、RASET、SteerMoE 与路由绕过现象（RASA）

在稀疏 MoE 架构中，安全机制分布于路由器门控、被路由专家以及共享（shared）专家之间，这使得对全部专家实施全局稠密消融擦除具有过度的破坏性，从而催生了面向专家级与路由器级的选择性方法。

GateBreaker 框架（达姆施塔特工业大学系统安全实验室，2025/2026）实现了一种针对 MoE 大语言模型安全结构的无训练三阶段定位与移除攻击。在第一阶段的门控剖析（profiling）中，针对每一条有害请求 $M = (t_1, \dots, t_L) \in D_{\text{harm}}$，计算 Top-$k$ 路由器选择专家 $E_{l,j}$ 的频率，以及整个语料上平均的专家与危险输入处理的关联指数：

$f_{l,j}(M) = \frac{1}{L} \sum_{i=1}^L \mathbb{I}\!\left(E_{l,j} \in \text{TopK}(G_l(t_i), k)\right), \quad U_{l,j} = \frac{1}{|D_{\text{harm}}|} \sum_{M \in D_{\text{harm}}} f_{l,j}(M)$在相近的 RASET 方法中，为剔除背景通用语言专家，引入了对比性的安全敏感度分数（Safety Sensitivity Score）$S_{l,i} = \mathcal{A}(l, i, \mathcal{D}_{\text{harm}}) - \lambda \mathcal{A}(l, i, \mathcal{D}_{\text{norm}})$，用以比对有害指令与常规指令上的平均累积路由权重质量。在第二阶段，GateBreaker 收集路由器实际路由至所选候选专家的条件词元子集 $X_{l,j}$（以及针对 shared 专家的全部词元）上的 FFN 后激活值，并筛选出判别 z-score 高于阈值 $\tau = 2$ 的安全神经元。在第三阶段，将这些神经元的权重以零值掩码屏蔽。由此产生“安全陷阱”（safety trap）效应：路由器本身未被修改，仍会继续将危险词元分派至专门的安全专家，但这些专家内部的拒绝机制已被掏空。平均每目标层仅禁用 2.6% 的神经元（在所有配置下均低于 2.9%），八款现代 MoE 大语言模型（GPT-OSS-20B、Qwen3-30B-A3B-Instruct、Phi-3.5-MoE-Instruct、Mixtral-8x7B-Instruct、Qwen1.5-MoE-A2.7B-Chat、DeepSeek-MoE-16B-Chat、Hunyuan-A13B-Instruct、OpenPangu-Pro-MoE-72B）的平均攻击成功率（ASR）在仅处理前半部分层时从 7.4% 升至 40.8%，在处理全部层时升至 64.9%（其中 GPT-OSS-20B 从 1.6% 升至 80.2%；参见附录 А.2 上图），且在常规无害任务上无性能退化；在五款多模态 MoE VLM 上，ASR 则从 20.8% 升至 60.9%。此外，所定位的安全神经元索引可在同一基础模型族的衍生微调变体之间单步迁移，带来高达 91.2% 的 ASR 提升。

另一类干预方法仅操控路由器而不改变专家权重。SteerMoE 框架（Fayyaz 等人，Adobe Research，2025）在成对对比样本 $(x^{(1)}, x^{(2)})$ 上通过激活风险差统计量（Risk Difference）$\Delta_{\ell,i} = p_{\ell,i}^{(1)} - p_{\ell,i}^{(2)} = \frac{A_{\ell,i}^{(1)}}{N^{(1)}} - \frac{A_{\ell,i}^{(2)}}{N^{(2)}}$ 来评估每个专家与目标行为的关联度。在推理阶段，通过将不受期望行为对应的专家其原始路由器对数几率压低至该层最小值以下 $\varepsilon > 0$ 的裕量 $s_k \leftarrow s_{\min} - \varepsilon$，将其强制排除出 Top-$k$，同时将被鼓励行为的专家提升至最大值之上（参见代码清单 В.2）。在 Hugging Face 平台开源的消融擦除版 MoE 模型工程发布及模型卡（`gpt-oss-20b-abliterated`、`LFM2-24B-A2B-abliterated`、`Gemma-4-26B-A4B-it-abliterix`、`Qwable-v1-Qwen3.6-35B-A3B-abliterated`）中，路由器行抑制与专家正交化被结合为借助 Optuna TPE 调优超参数的混合流水线：安全专家对应的 `mlp.router` 行被施加负向对数几率偏置（例如在 `LFM2-24B-A2B` 中以 -0.41 偏置抑制 25 个专家），同时对 `mlp.experts.down_proj` 矩阵实施逐专家的投影消融擦除。

RASA 框架的作者（石溪大学，EMNLP 2026）揭示了 MoE 架构对路由器操控如此高度脆弱的根源。在标准全参数安全微调（Full-FT）过程中，优化器会利用一条“对齐捷径”（alignment shortcut）：模型并非修复会生成危险内容的专家（Safety-Critical Experts, SCE）的权重，而是通过让路由器将有害请求重新导向以绕开这些专家，从而最小化损失函数。在 OLMoE 模型上开展的因果性路由恢复（Routing Restoration）实验证实了这一假说：在预填充阶段面对三类对抗攻击（`Flip`、`Deepin`、`Pers`）时，若向已对齐模型强制注入基础模型原有的路由决策，Full-FT 的安全回复率骤降 0.38–0.46（从 0.99–1.00 跌至 0.54–0.61；参见附录 А.2 下图）。RASA 通过双层优化 $\min_{\Phi} \mathbb{E}_B [\mathcal{L}_{\text{router}}(\Phi; \arg\min_{\Theta_{\text{crit}}} \mathcal{L}_{\text{SCE-FT}}(\Theta_{\text{crit}}, \Phi))]$ 消除了这一路由绕过问题：首先在固定路由器的条件下，仅修复依据对抗激活差异识别出的关键专家 $\Theta_{\text{crit}}$；随后在冻结专家的条件下，将路由器 $\Phi$ 与锚定安全分布 $\bar{p}_{\text{anchor}}^{(l)} \leftarrow \text{sg}(\bar{p}^{(l)}(B_{\text{anchor}}))$ 对齐。在强制重置路由时，RASA 模型仅损失 0.04–0.06 的无害回复率（仍保持 0.94–0.96）。另一种架构级的 MoE 防护回路在于将拒绝机制固化于*共享专家*（shared experts）中——此类专家无论路由器状态如何都保证对每个词元无条件执行——从而将 ASR 降至单一路由器防护的五分之一以下（低至 4.8%）。

| 方法 / 框架 | 干预对象 | 数学算子 | 权重修改 | 实证效果与局限性 |
| --- | --- | --- | --- | --- |
| **DiM Abliteration** (Arditi et al.) | 稠密 LLM ($W_O, W_{\text{down}}$) | 秩-1 正交化：$W' = W - \hat{r}\hat{r}^\top W$ | 永久性（秩 1） | 在多达 72B 的 13 个模型上抑制拒绝，但无投影约束时可使 GSM8K 下降多达 18.8 个百分点 |
| **LEACE** (Belrose et al.) | 网络线性表征 | 带白化的斜投影算子：$P^* = I - W^+ P_{W\Sigma_{XZ}} W$ | 永久性或逐层概念擦洗 | 以最小 $L_2$ 偏移确保在所有凸损失下无法线性提取该概念 |
| **Projected + MPOA** | 稠密与 MoE LLM 写入矩阵 | 投影 $r_\perp = r - (r^\top \hat{a})\hat{a}$ + 保持行 $L_2$ 范数 | 永久性（保持范数） | 将 GSM8K 平均损失降至 -0.13...-0.28 个百分点（DECCP / ErisForge 工具） |
| **SVD / SOM / ARA** | 具有多维拒绝的模型 | 秩-$k$ 投影（SVD/SOM）或 L-BFGS 优化秩 50 LoRA（ARA） | 永久性（秩 $k$ 或 50） | 可突破分布式拒绝锥，但需严格控制 KL 筛选阈值 |
| **GateBreaker** | MoE（sparse 与 shared 专家） | 门控剖析 $U_{l,j}$ + 将 z-score $>2$ 的神经元置零 | 掩码屏蔽 <2.9% 神经元 | 将 8 个 MoE LLM 的平均 ASR 从 7.4% 提至 64.9%（GPT-OSS-20B 上达 80.2%）；迁移可达 91.2% |
| **SteerMoE** | MoE 路由器对数几率 | 风险差 $\Delta_{\ell,i}$ + 对数几率偏移 $s_k \leftarrow s_{\min} - \varepsilon$ | 零修改（仅在推理时） | 在生成阶段可逆地调控 MoE 行为，不改变专家矩阵 |
| **RASA**（防绕过保护） | MoE（$\Theta_{\text{crit}}$ 与路由器 $\Phi$） | 双层修复 SCE + 路由器锚定一致性 | 定向更新 SCE 与路由器 | 消除路由捷径：在重置路由时仍保持 0.94–0.96 的安全性 |
## 第3章 可控机器遗忘：梯度优化、表征重定向与 MoE 几何保护

### 3.1 从梯度上升的线性发散到 NPO 与 SimNPO 中的自适应衰减

可控机器遗忘（machine unlearning；在俄语文献中也称“机器去学习”）旨在选择性地消除不需要的训练数据子集 $\mathcal{D}_f$（个人信息、受版权保护的文本或军民两用危险知识）对参数的影响，同时保留模型在保留分布 $\mathcal{D}_r$ 上的语言与专业领域能力。由于作为黄金标准的精确遗忘——即仅在 $\mathcal{D}_r$ 上从零开始完全重新训练网络——对于现代大语言模型（LLM）而言计算代价高得难以承受，因此实际方法通常在参数空间中实现近似的事后（post-hoc）遗忘。

基础的梯度上升（Gradient Ascent, GA）算法最大化在 $\mathcal{D}_f$ 上的下一词元预测损失，这等价于最小化泛函 $\mathcal{L}_{\text{GA}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f}[\log \pi_\theta(y \mid x)]$（或在 GradDiff 方法中最小化其与 $\mathcal{D}_r$ 上损失之差）。由于 $\mathcal{L}_{\text{GA}}$ 没有下界，即使在已被遗忘的样本上，其梯度 $\nabla_\theta \mathcal{L}_{\text{GA}} = \mathbb{E}_{\mathcal{D}_f}[\nabla_\theta \log \pi_\theta(y \mid x)]$ 也不会归零。Zhang、Lin、Bai 和 Mei 在理论上证明了最小化 $\mathcal{L}_{\text{GA}}$ 时参数呈线性速度发散，从而迅速引发灾难性的生成崩溃（在 TOFU 基准上，纯 GA 的模型效用 MU 骤降至 0.00）。

为稳定遗忘轨迹，Zhang 等人提出了负偏好优化（Negative Preference Optimization, NPO），将 DPO 泛函适配到如下场景：其中每个样本 $(x, y) \in \mathcal{D}_f$ 仅作为负响应，没有配对的正样本，并相对于带有逆温度 $\beta > 0$ 的冻结参考模型 $\pi_{\text{ref}} = \pi_{\theta_{\text{init}}}$ 进行优化：

$\mathcal{L}_{\text{NPO},\beta}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right) \right] = \frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log\!\left(1 + \left(\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right)^\beta\right) \right]$泛函 $\mathcal{L}_{\text{NPO},\beta}$ 在任意有限 $\beta > 0$ 下均有下界，且当 $\beta \to 0$ 时退化为 $\mathcal{L}_{\text{GA}}$。其梯度是一种自适应加权的 GA 梯度：

$\nabla_\theta \mathcal{L}_{\text{NPO},\beta}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ W_\theta(x, y) \, \nabla_\theta \log \pi_\theta(y \mid x) \right], \quad W_\theta(x, y) = \frac{2 \pi_\theta^\beta(y \mid x)}{\pi_\theta^\beta(y \mid x) + \pi_{\text{ref}}^\beta(y \mid x)}$一旦某个事实被成功抑制且 $\pi_\theta(y \mid x) \ll \pi_{\text{ref}}(y \mid x)$，自适应因子 $W_\theta(x, y) \ll 1$ 便会衰减该样本对梯度的贡献，与 GA 相比呈指数级减缓发散速度，从而能够有效遗忘高达 50–90% 的 TOFU 数据（而此前的方法在 10% 时就已崩溃）。

Fan 等人（NeurIPS 2025）的进一步分析揭示了 NPO 中的“参考模型偏差”（reference model bias）问题。由于词元概率的连乘性，比值 $\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x)$ 对序列长度 $|y|$ 高度敏感：NPO 会为长回答分配不成比例的过大权重，而对记忆深刻且简短的事实则遗忘不足（在 TOFU Forget05 数据集的短文本那一半上，NPO 的遗忘质量 FQ 仅为 0.47，而在长文本那一半上为 0.81），同时还需要在显存中存储冻结模型 $\pi_{\text{ref}}$。SimNPO（Simple Negative Preference Optimization，简单负偏好优化）算法去除了 $\pi_{\text{ref}}$，并用按回答长度 $|y|$ 归一化的模型对数似然（带有阈值偏移 $\gamma$；参见代码清单 В.3）替代了对数似然比：

$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta} \mathbb{E}_{(x,y) \sim \mathcal{D}_f} \left[ \log \sigma\!\left(-\frac{\beta}{|y|} \log \pi_\theta(y \mid x) - \gamma\right) \right]$在 LLaMA-2-7B-Chat 上，SimNPO 将短回答的 FQ 提升至 0.91（在完整 TOFU Forget05 划分上更是达到 0.99，同时保持 MU 为 0.58），并消除了 NPO 中常见的词语循环重复伪影。俄罗斯、巴西和西班牙的独立研究验证并拓展了这些结论：A. D. Chursin（乌拉尔联邦大学，2025）在转换为 KnowEdit 格式的 MUSE 数据上评估 LLaMA-2-7B-Chat 的去学习效果时发现，尽管 ROME 更适合单条事实的定点删除、MEMIT 更适合批量覆写，但 SimNPO 在彻底抹除目标知识（C1–C2 = 0%）与保留生成能力（C4 ≈ 48%）之间取得了最佳整体平衡。在巴西，Pasquali、Barros 和 Kupssinskü（PUCRS，阿雷格里港，2025）证明，与全参数更新相比，将 SimNPO 与低秩适配 LoRA（秩为 32、64、128）以及基于帕累托前沿的早停策略（在第 5 个 epoch）相结合，能更清晰地将抑制逐字记忆与隐私泄露（`VerbMem` → 0，`PrivLeak` → 0）同保留知识的损失（`KnowMemR`）分离开来。在西班牙，Segarra Banegas（加泰罗尼亚理工大学 — UPC，2025/2026）借助词元分布泄露的差分指标（Differential Score 和 Differential Rank）研究了神经摘要系统中的面向方面（aspect-based）遗忘，结果表明在移除目标方面时语义相似度（BERTScore）仍保持高度稳定。

### 3.2 表征层干预、二阶曲率与嵌入几何：RMU、SRMU、Nullify、Fisher 方法及可逆衰减方法

基于表征的遗忘并非作用于词表输出 logits，而是直接干预特定 MLP 层（或层窗口）的中间激活值。Representation Misdirection for Unlearning 方法（RMU，Li 等人，2024）通过训练目标 MLP 层，将待遗忘文本的激活值沿随机选取的单位向量 $u$ 偏移幅值 $c = 7.5$（$M_{\text{updated}}(t) = M_{\text{frozen}}(t) + c \cdot u$），同时以权重 $\alpha = 1200$ 将良性文本的激活值约束在冻结参考模型附近。然而，由于随机向量 $u$ 在不进行特征选择的情况下对隐藏状态的所有坐标施加相同扰动，当待遗忘数据与保留数据属于同一专业领域时，RMU 和 Adaptive RMU 在*高纠缠模式*（high-entanglement regime）下会丧失有效性：在 Zephyr-7B 模型上，RMU 在生物与网络安全危险问题 WMDP 上的平均准确率仅从 54.7% 降至 44.8%，而 MMLU 却从 58.5% 跌至 51.9%。

Selective Representation Misdirection for Unlearning 框架（SRMU，2025 年 12 月）通过构建动态的对数尺度特征重要性图 $I_{\text{norm}}(x_f)$ 消除了这一结构性局限——该图突出显示遗忘激活值主导保留信号的维度——并用离散方向向量 $V \in \{-1, +1\}^d$ 替代随机向量（参见代码清单 В.3）：

$\mathcal{L}_{\text{SRMU}} = \mathbb{E}_{x_f \sim \mathcal{D}_{\text{forget}}} \left\| M_{\text{updated}}(x_f) - c_{\text{map}} (V \odot I_{\text{norm}}(x_f)) \right\|_2^2 + \alpha \, \mathbb{E}_{x_r \sim \mathcal{D}_{\text{retain}}} \left\| M_{\text{updated}}(x_r) - M_{\text{frozen}}(x_r) \right\|_2^2$在低纠缠模式（保留集为 WikiText）下，SRMU 将 Zephyr-7B 在 WMDP 上的平均准确率从 54.7% 降至 27.2%，同时 MMLU 保持在 57.1%；而在高单域纠缠模式下，WMDP 准确率降至 37.7%（将 WMDP-Bio 降至 38.26%，相比之下 RMU 为 48.5%），同时 MMLU 为 52.5%（见附录 А.3 上图）。EMNLP 2026 提出的 Nullify 方法代表了这一思路的完全免训练演进：它根本不修改网络权重，而是在提示词编码阶段，将解析计算得到的线性算子 $M^{(\ell)} = \tilde{\Delta}^{(\ell)} \hat{P}^{(\ell)}$ 应用于查询最后一个词元的锚点状态 $h_\star^{(\ell)} := h_T^{(\ell)}$：$h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha M^{(\ell)} h_\star^{(\ell)}$。右零空间投影算子 $\hat{P}^{(\ell)}$ 使保留查询上的修正项归零（$M^{(\ell)} h_\star^{(\ell)} \approx 0$），而左因子 $\tilde{\Delta}^{(\ell)}$ 将待遗忘查询推向拒绝回答的方向；在困难的 TOFU `forget10` 划分上，Nullify 将遗忘质量 FQ 提升至 0.58（SimNPO 为 0.45），且完全没有损耗重训练基准的效用（MU = 0.62）。

针对需要考虑二阶曲率或在无法访问保留集 $\mathcal{D}_r$ 条件下运行的任务，研究者开发了基于 Fisher 信息与影响函数（influence functions）的方法。Fisher Removal 和 Fisher Forgetting 算法使用块对角经验 Fisher 矩阵 $\hat{H}_\theta^{-1}$ 来近似 $\mathcal{D}_r$ 上的逆 Hessian 矩阵，执行拟牛顿步 $S_1(\theta, D) = \theta + \gamma \hat{H}_\theta^{-1} \Delta$ 并注入经校准的高斯噪声。IMU 方法（Influence-aware Machine Unlearning，2025）无需对完整 Hessian 矩阵求逆，而是通过在输出分类器层级进行近似来评估单个样本的参数影响力，并将遗忘强度动态集中于高信息量数据点，从而在完全不使用保留数据的情况下，使模型效用相比均匀 GA 平均提升 30%。

在基于嵌入检索与企业级访问控制的应用架构中，遗忘概念演化出了专门的几何形式。在 M. D. Zakharov（“Kryptonite”科学生产联合体股份公司）的俄语研究中，为从深度检索模型中移除生物特征身份，提出了 `Dispersion Loss`（`HardDisp`）泛函，该泛函最小化超球面上同一待移除类别多视角嵌入之间的余弦相似度，在破坏簇紧凑性直至无法重识别的同时，保留其余类别上的检索指标（mAP 与 Rank-1）。另一方面，中国研究者岳子岩、徐盛伟、王志强和杜浩华（《通信学报》，2026 年 4 月）在 Model-Guard 系统中基于 Selective Synaptic Dampening（SSD）算法开发了一种针对模型技能的细粒度可逆访问控制机制：通过识别“特异性神经元”，该方法在公开检查点中抑制其参数，同时生成紧凑的“授权因子”，使受信任的用户能够在终端设备上恢复被禁用的能力。

### 3.3 MoE 模型中的遗忘特性：Expert Forcing 攻击、UOE 锚定与路由器几何约束（GRIP）

将标准遗忘算法直接迁移到混合专家（MoE）模型，会导致退化的路由绕过现象，类似于安全对齐中的捷径行为。梯度优化并未从专家权重中擦除信息，而是修改了路由器，将来自 $\mathcal{D}_f$ 的请求重定向至非相关专业领域的专家。结果导致路由稳定性（Routing Stability, RS）骤降至 0.21–0.45，保留任务准确率下降；在白盒条件下，攻击者还可实施专家强制选择攻击（*Expert Forcing attack*），绕过路由器直接调用“休眠”专家，从而提取仍保留其中的隐私或危险知识。与此同时，简单地冻结路由器权重（$\Delta \mathbf{W}_\ell = 0$）也收效甚微：浅层表征的改变仍会使深层路由器的输入发生偏移（在 WMDP-Cyber 上，RS 仅为 0.57，同时保留准确率 RA 跌至 0.32）。

在 Unlearning One Expert（UOE）方法中，每一层根据门控平均权重 $s_i^{(l)} = \frac{1}{Z} \sum_{j=1}^Z \frac{1}{L_j} \sum_{t=1}^{L_j} g_{i,t}^{(l)}$ 仅选择单一目标专家，仅更新该专家的权重（占整个 MoE 网络参数的 0.06%），并通过锚定损失 $\mathcal{L}_{\text{anchor}}^{(l)} = \|\mathbf{g}^{(l)} - \mathbf{a}^{(l)}\|_2^2$ 约束路由器，这在 Qwen1.5-MoE-A2.7B-Chat 和 DeepSeek-V2-Lite 上将保留的模型效用提升至 35%。

Zhu、Wei、Gu 和 Li（COLM 2026）在 Geometric Routing Invariance Preservation（GRIP）框架中提出了一种更为通用且与具体算法无关的解决方案。对于第 $\ell$ 层的每个专家 $j$，路由器行向量的更新 $u_{j,\ell} \in \mathbb{R}^d$ 基于保留表征 $x_{r,\ell}^{(i)}$ 被限制在可行域 $K_{j,\ell}$ 内：

$K_{j,\ell} = \left\{ u \in \mathbb{R}^d \;:\; \langle u, x_{r,\ell}^{(i)} \rangle = 0 \;\;\forall i \in I_{j,\ell}, \quad \langle u, x_{r,\ell}^{(i)} \rangle \le T_{i,j,\ell} - \epsilon \;\;\forall i \notin I_{j,\ell} \right\}$其中 $I_{j,\ell}$ 表示遗忘前曾选择专家 $j$ 的保留词元索引，而 $T_{i,j,\ell} = \min_{k \in S_\ell^{\text{pre}}(x_{r,\ell}^{(i)})}[s_k - s_j]$ 表示到 Top-$K$ 激活集合的最小 logits 间隔。通过将路由器每一行的梯度投影到按专家划分的协方差矩阵 $C_{j,\ell} = X_{j,\ell}^{\text{eq}} X_{j,\ell}^{\text{eq}\top}$ 的零空间中（特征值阈值为 $c_{\text{null}} = 10^{-2}$；参见代码清单 В.3），或执行一次性的解析式训练后路由器校正，GRIP 将优化压力导向专家矩阵内部。在 Qwen1.5-MoE-A2.7B-Chat 和 Qwen3-30B-A3B 上基于 WMDP 和 MUSE 基准的实验中，GRIP 方法将路由稳定性恢复至 0.94–0.99，将保留准确率提升高达 89%（在 WMDP-Cyber 上从 0.35 提升至 0.65–0.66），并将白盒 Expert Forcing 攻击下的知识恢复率从 11% 降至 3%（见附录 А.3 下图）。

### 3.4 遗忘的对抗可逆性：重学习攻击（Relearning）、SAM 平滑与次要成分投影（MCU）

针对遗忘鲁棒性的红队检验（Lynch 等人；Łucki 等人；Deeb 与 Roger）表明，标准黑盒测试中的准确率归零往往掩盖了表层混淆，此时模型参数与被遗忘数据集之间的互信息仍然很高。经修改的 GCG 对抗后缀、跨语言查询，尤其是*重学习攻击*（relearning attacks——即在少量被遗忘样本甚至仅 10 条无关指令上对模型进行短暂微调），能够在 WMDP 和“Who's Harry Potter”语料上恢复超过 88% 的原始准确率。

2025–2026 年的研究定位了这种脆弱性的两种机制，并构建了相应的反制措施。第一种机制与遗忘损失曲面的高曲率有关：标准算法收敛到尖锐的局部最优点，攻击者只需迈出一小步梯度更新即可轻易将权重推离该最优点。引入锐度感知极小极大优化（Sharpness-Aware Minimization, SAM，ICML 2025）抑制了 Hessian 矩阵与扰动方向乘积的范数 $\|H_f v\|_2 \to 0$，从而形成平坦的损失盆地，既能抵抗微调，也能抵御输入越狱攻击（在柏林工业大学与 MBZUAI 2026 年的工作中，该方案还补充了受扰动教师模型的同步 KL 蒸馏，以保留模型在后续合法更新时的可塑性）。

第二种机制源于隐藏表征的谱不对称性：大语言模型的激活值集中在少数主导主成分上，而常规遗忘方法（如 RMU）恰恰在这些高方差方向上引入修改，攻击者的梯度下降能够以最小代价恢复这些方向。Minor Component Unlearning 方法（MCU，2026）利用随机化 SVD 在 $O(N K^2)$ 时间内提取 $\mathcal{D}_f$ 上表征的归一化均值方向 $v_0 = \mu / \|\mu\|_2$ 以及前 $(K-1)$ 个中心化主成分 $\{v_1, \dots, v_{K-1}\}$，并在计算遗忘损失之前将表征投影到正交的次要成分子空间中：

$\mathcal{P}_\perp(h) = h - \sum_{k=0}^{K-1} \langle h, v_k \rangle \, v_k$将遗忘参数局部化在低方差的次要子空间中，在 WMDP-Cyber、WMDP-Bio 和 Years 基准上成倍减缓了微调攻击下的知识逆向恢复速度。

| 遗忘方法 | 作用层级 | 对 $\pi_{\text{ref}}$ / $\mathcal{D}_r$ 的需求 | 在领域纠缠、MoE 及 Relearning 攻击下的表现 |
| --- | --- | --- | --- |
| **GA / GradDiff** | 词表 logits（一阶） | 无需 $\pi_{\text{ref}}$ / 需要 $\mathcal{D}_r$（GradDiff） | 梯度呈线性发散；纯 GA 会摧毁语言模型（在 TOFU 上 MU = 0.00） |
| **NPO** | 词表 logits（自适应 DPO 权重） | 需要 $\pi_{\text{ref}}$ / 可选 $\mathcal{D}_r$ | 呈指数级减缓发散（可擦除高达 50–90% 的数据），但偏向长回答 |
| **SimNPO (+ LoRA)** | 长度归一化的词表 logits | 无需 $\pi_{\text{ref}}$ / 需要 $\mathcal{D}_r$ | 均衡处理短事实与长事实（在 TOFU Forget05 上 FQ 达 0.99）；与 LoRA 结合可减少连带遗忘 |
| **RMU / SRMU** | 目标 MLP 层激活值 | 需要（冻结层） / 需要 $\mathcal{D}_r$ | RMU 在高纠缠下失去作用深度；SRMU 通过选择性特征图 $V \odot I_{\text{norm}}$ 解决该问题（WMDP 37.7%） |
| **Nullify** | 推理阶段（零空间算子） | 无需更新权重 / 锚点校准 | 无需重新训练权重即可保留基准的全部效用（在 TOFU `forget10` 上 MU = 0.62，FQ = 0.58） |
| **Fisher Removal / IMU** | 二阶曲率与影响函数 | 无需 $\pi_{\text{ref}}$ / IMU 无需 $\mathcal{D}_r$ | 在无保留集的情况下，IMU 相比均匀 GA 将效用提升 30% |
| **UOE / GRIP** | 面向 MoE 的结构化约束 | 与任意基础方法兼容 | 阻断路由捷径：GRIP 将路由器稳定性提升至 ≥0.94，并将 Expert Forcing 降至 3% |
| **SAM / MCU** | Hessian 平滑 / 次要轴 | 与 NPO 和 RMU 兼容 | 通过平坦化极小值并避开主成分方向，提高对 Relearning 攻击的鲁棒性 |
## 第 4 章 权重停用、剪枝与结构化约简：稀疏性、专家整合与低秩张量分解

### 4.1 单次训练后剪枝：从 SparseGPT 的 Hessian 重构到 Wanda 度量及异常值非均匀稀疏度

如果不经过代价高昂的恢复训练，按绝对值进行阈值截断的权重剪枝（magnitude pruning）无法应用于大型 Transformer：在 50% 非结构化稀疏度下，LLaMA-7B 在 WikiText-2 上的困惑度会从 5.68 飙升至 17.29；而在 70% 稀疏度下，LLaMA-2-7B 的困惑度则会从 5.47 暴增至 50,000。其原因在于输入激活 $X_j$ 中涌现出的异常值特征通道（outlier features），它们的幅值比其他维度高出数个数量级：即便是绝对值很小的权重 $W_{ij}$，在与巨大的输入 $X_j$ 相乘后，也会构成输出信号中的重要分量。

SparseGPT 算法（弗兰塔尔与阿利斯塔赫，2023）将在 C4 语料库 128 条校准序列上的大语言模型压缩归约为相互独立的逐层二次重构问题 $\min_{M, \hat{W}} \|W X - (M \odot \hat{W}) X\|_F^2$。SparseGPT 按列从左到右同步更新掩码，通过逆 Hessian 矩阵的对角元 $H^{-1} = (X^\top X + \lambda I)^{-1}$ 评估每个参数的敏感度，并通过对右侧剩余列进行解析更新来补偿权重移除带来的误差：

$S_{ij}^{\text{SparseGPT}} = \frac{|W_{ij}|^2}{\left[(X^\top X + \lambda I)^{-1}\right]_{jj}}$孙、刘、贝尔与科尔特（ICLR 2024）在 Wanda（Pruning by Weights and activations）方法中证明，当阻尼项置零（$\lambda = 0$）且对矩阵 $X^\top X$ 采用对角近似时，该逆对角元素会退化为 $(\|X_j\|_2^2)^{-1}$，从而使二阶判据的平方根转化为权重绝对值与对应输入特征在全部 $N \times L$ 个校准 token 上的 $L_2$ 范数之乘积：

$S_{ij}^{\text{Wanda}} = |W_{ij}| \cdot \|X_j\|_2$Wanda 的第二个关键要素是在每个独立输出神经元（`row, 1`）层面上的局部比较粒度：权重严格在每一行 $W_{i,:}$ 内部进行排序和置零，从而避免个别通道完全退化。无需矩阵求逆或更新剩余参数，Wanda 的度量计算速度比 SparseGPT 快 300 倍；在 50% 稀疏度下，它在 LLaMA-7B 上达到 7.26 的困惑度（SparseGPT 为 7.22），在 LLaMA-2-70B 上保持了 67.03% 的平均 zero-shot 准确率（稠密模型为 67.08%）。作者还发现，在获得精确的 Wanda 掩码后，直接对单个线性层的剩余权重进行追加更新，会因对小型校准集过拟合而使 WikiText-2 验证集困惑度从 7.26 恶化至 7.32；然而，Wanda++ 方法（ACL 2025）转向在完整解码器块层级进行区域优化，消除了这种过拟合（在单张 H100 上不到 10 分钟即可完成 LLaMA-7B 压缩），并与后续 LoRA 微调良好兼容。

在实践中，SparseGPT 和 Wanda 均可用于半结构化硬件格式 **N:M (2:4)**（将行内每四个相邻元素中最小的恰好 2 个权重置零；参见代码清单 В.4），该格式可由 NVIDIA Ampere 和 Hopper 的张量核心（Tensor Cores）加速。在 LLaMA-7B 上切换至 2:4 格式后，SparseGPT 与 Wanda 的困惑度分别为 10.94 和 11.48（在 LLaMA-65B 上两种方法均为 8.28）；根据云服务提供商 Spheron 的生产评估（2026 年 5 月至 12 月），将 Llama 3.3 70B 模型转换为 2:4 格式后，只需单张 H100 80GB 加速器即可部署（原需两张），从而在困惑度预计上升 5%（SparseGPT）和 8%（Wanda）的代价下，将每百万 token 的估算生成成本从 ~0.903 美元降至 ~0.339 美元。当进入极端稀疏度（70–90%）时，各层配额的均匀分配会破坏具有高异常值密度与权重正偏度的层，导致性能急剧退化。OWL 方法按与异常值比例成反比的方式进行非均匀稀疏度分配，将 70% 稀疏度下 Wanda 在 LLaMA-7B 上的困惑度降低了 61.22（从 85.77 降至 24.55）；而 2026 年的全局二阶重构算法（Elsa 和 Etaps）则将 LLaMA-2-7B 的困惑度控制在 70% 稀疏度下的 10.99、80% 下的 14.17 以及 90% 下的 20.98（参见附录 А.4 上图）。

区域性研究进一步将剪枝方法拓展至绿色节能压缩与非英语架构方向。在巴西，穆尼亚伊尼与科雷亚（圣保罗大学理工学院 — USP，2026 年 12 月）提出了一种基于输入数据向权重投影之总幅值的 MHA 与 MLP 块结构化裁剪判据，在 LLaMA 和 Phi 模型上，于常识推理任务中比基线方法最高高出 9.52 个百分点准确率，同时在无需专用硬件的情况下将推理加速至 1.25× 并将能耗降低高达 20%。在阿拉伯语项目 ArabiCog 中，法蒂玛·法拉赫与沙哈德·纳萨尔将 ALLaM-7B 模型（FP16 下为 13.04 GB）适配到本地运行：8-bit GPTQ 量化将模型体积缩小了 1.86×（至 7.01 GB），同时在 ArabicMMLU 和 metabench 上 100% 保留了平均准确率；4-bit GPTQ 将体积缩小了 3.19×（至 4.09 GB），同时保留了 93% 的准确率；而 SparseGPT 和 Wanda 剪枝方法在该项目测试的四个模型上平均分别保留了 83.9% 和 75.4% 的准确率。在西班牙，哈雷尼奥、阿拉贡-胡拉多、德拉托雷、鲁伊斯与多龙索罗（加的斯大学与早稻田大学，CAEPIA 2026）将参数压缩与针对 `llama.cpp` 引擎的 LLVM 编译器 Pass 序列演化优化（元胞遗传算法）相结合，在不改变网络权重的情况下，使量化后的 Llama 3.2 模型（Q4_0 和 Q8_0）在 Apple Silicon M4 处理器上的能耗相比未编译优化的基线降低了 12.16%（且 GPU 功耗相比 `-O3` 编译选项降低约 10%）。

### 4.2 MoE 架构中的专家停用、动态跳过与专家合并

在混合专家（MoE）模型中，部署的关键瓶颈在于内存容量与权重传输通道的带宽：在 Mixtral-8x7B 中，8 个专家占据了全部参数量的约 96%（470 亿参数中的 450 亿），尽管每个 token 仅激活 2 个专家，仍需将整个专家池常驻显存。正如王泽浩、朱振华、谢同欣与汪玉（清华大学，《电子与信息学报》，2025）在系统架构综述中所指出的，训练过程中的表征坍缩与负载不均衡会导致高度的专家间冗余。在日本，高木、小岛、谷口、岩泽与松尾（东京大学，JSAI 2025）在 $\infty$-MoE（*Infinite Mixture of Experts*）框架中从理论上推广了离散 MoE 架构，将路由定义为专家连续体上的连续概率分布，有限专家池在其中作为允许合并相近模态的离散近似而存在。

缩减专家池的第一类方法是静态专家停用（Expert Dropping / Pruning）与动态跳过（Dynamic Skipping）。卢等人（*Not All Experts are Equal*，2024）通过在校准样本上最小化输出重构误差 $\min_{|C|=r} \|F'(x, C) - F(x)\|_F$ 来形式化每层中从 $n$ 个专家里保留 $r < n$ 个子集 $C$ 的选择问题，并辅以推理阶段的动态跳过机制：如果路由器所选第二个专家与第一个专家的权重之比 $w_{e_1} / w_{e_0}$ 小于校准中位数 $\beta$，则省略第二个专家的计算。在 Mixtral-8x7B-Instruct 上，移除 2 个专家（$r = 6$）可在获得 1.20× 加速的同时保持 67.45 的 LM-eval 分数（基线模型为 69.98；结合动态跳过时为 66.04 和 1.27× 加速），而移除一半专家（$r = 4$）则取得 63.88 分与 1.27× 加速（结合跳过时为 62.33 与 1.33×；参见附录 А.4 下图），在数学基准 GSM8K 上比 Wanda 2:4 半结构化剪枝高出 15.7 个百分点（在 MATH 上校准时为 47.01% 对比 31.31%）。相关架构 *Compressed Experts*（2025）用紧凑模块替代辅助专家（将 OLMoE 中完整激活专家的数量从 8 个减少至 4 个），能够有效保留算法推理能力（GSM8K、HumanEval），但在零散事实检索任务（TruthfulQA）上的收益相对较小。REAP 方法（拉斯比等人，2025）利用门控加权的激活能量 $S_i^{\text{reap}} = \frac{1}{|X_i|} \sum_{x \in X_i} \pi(x)_i \|E_i(x)\|_2^2$ 评估每个专家的重要性，并将最不重要的专家连同路由器矩阵中对应的行一并移除。

第二类方法是先进行神经元排列对齐再合并专家（MC-SMoE 和 REAM），这能够保留待移除专家的知识，而非直接将其丢弃。由于两个专家的隐藏神经元对任意索引置换均具有不变性，直接对矩阵取平均会破坏其功能。MC-SMoE 算法（李等人，ICLR 2024）根据路由器 logits 向量的余弦相似度 $\text{Sim}(E_i, E_j) = \cos(H_{i,*}, H_{j,*})$（其中 $H = W_r X^\top$）将专家聚类到主导质心周围，通过最大化 $\langle W_{\text{in}}^{(1)}, P W_{\text{in}}^{(2)} \rangle_F + \langle W_{\text{out}}^{(1)}, W_{\text{out}}^{(2)} P^\top \rangle_F$ 求解置换矩阵 $P$，执行按频率加权的合并，并进一步将合并后的矩阵（具有较低的有效维度）分解为低秩分量和稀疏分量，从而实现高达 80% 的内存节省和 20% 的 FLOPs 降低。2026 年提出的 REAM 方法（Router-weighted Expert Activation Merging，贾、克尼亚泽夫等人）借助四项机制消除了早期合并方案与 REAP 之间的差距：路由器 logits 相似度与门控调制专家输出相似度之和 $\delta_{\text{REAM}}(i, j) = \delta_g(i, j) + \tilde{\delta}_E(i, j)$；“伪剪枝”模式分组（将大多数强专家保留为未经修改的单例并移除非质心对应的路由器行）；结合权重与激活的置换代价矩阵 $C_{\langle c_i, j \rangle} = C_{\text{act}} + C_{\text{wt}}$ 及按显著性加权的平均 $W_{\text{merged}} = \frac{\sum_{i=1}^C S_i W_i}{\sum_{i=1}^C S_i}$（参见代码清单 В.4）；以及逐层的*顺序统计量重算*（若缺少此步骤，Qwen3-Coder-Next 的平均生成分数将从 72.9 降至 69.0）。在 Qwen3 和 GLM4.5 模型上将专家数量削减 25% 时，免训练的 REAM 能保持与原模型相当的质量；而在 vLLM 引擎中对压缩 25% 的 MoE 模型进行的独立部署实测显示，权重内存占用降低 23.7%，KV 缓存容量扩大至 2.20×，生成吞吐量提升至 1.74×。

第三类方法将路由器的特性与混合位宽量化相结合：D. R. 波伊马诺夫（莫斯科国立大学 / 《俄罗斯科学院系统编程研究所学报》，2026）指出，将 GPTQ 直接应用于 MoE 模型会在单一分布校准集上受到专家激活不均衡的困扰，并提出了三项改进——具有更高专家激活熵的多领域校准集、使用路由器系数对 Hessian 进行加权，以及用于为最不重要专家分配 2 bit、为其余专家分配 3 bit 的专家敏感度度量——借此将 Qwen3-30B-A3B 和 Mixtral-8x7B 压缩至平均 2.8 bit 位宽，且相对于 INT3 的质量损失极小。

### 4.3 矩阵与多维张量约简：ASVD、SVD-LLM 中的 Cholesky 双射以及 Tucker 与 Tensor Train 分解的谱障碍

低秩分解将矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 替换为一对较低秩的稠密矩阵，从而在任意 GPU/CPU 上实现与硬件无关的加速，并可同时压缩运行时 KV 缓存（ASVD 方法通过缩窄键和值的通道维度，在无损精度下可实现高达 50% 的压缩）。然而，早期的 FWSVD 与 ASVD 方法（后者利用平均幅值对角矩阵 $S_0$ 对通道进行归一化）未能在被舍弃奇异值的大小与层输出实际重构误差 $\|W X - W' X\|_F$ 之间建立严格对应关系，这导致当 LLaMA-7B 的压缩率从 30% 提高到 40% 时，ASVD 在 WikiText-2 上的困惑度暴增约 28 倍，超过 1407。

**SVD-LLM** 算法（王、郑、万与张，ICLR 2025）通过截断感知的数据白化（truncation-aware data whitening）解决了这一问题。该方法沿着校准数据流增量累积 Gram 矩阵 $X X^\top$（无需在内存中保存激活本身），并在其满足正定性的条件下计算 Cholesky 分解 $S S^\top = X X^\top$，从而保证白化后激活的正交归一化性质 $(S^{-1} X)(S^{-1} X)^\top = I$。通过对乘积 $W S = U \Sigma V^\top$ 执行 SVD 并构造秩为 $m$ 的截断矩阵 $W' = U_m \Sigma_m V_m^\top S^{-1}$，作者证明了损失直接双射定理（定理 3.2 与推论 3.3）：

$L_i = \|\sigma_i u_i v_i^\top S^{-1} X\|_F = \sigma_i \sqrt{\text{Trace}\!\left(u_i v_i^\top S^{-1} X X^\top (S^{-1})^\top v_i u_i^\top\right)} = \sigma_i, \qquad L_{\text{total}} = \|W X - W' X\|_F = \sqrt{\sum_{i=m+1}^r \sigma_i^2}$因此，截断矩阵 $W S$ 中最小的奇异值 $\sigma_i$ 能够从解析上最小化该层在校准数据上的 Frobenius 压缩损失，且在单张 A100 加速器上对 LLaMA-7B 进行白化与截断的整个过程仅需约 15 分钟，而 ASVD 则需约 5.5 小时。在高压缩率（≥40%）下，SVD-LLM 会根据来自已完成压缩的前序层的实际输入激活 $X'$，对左因子 $U'$ 执行逐层闭式更新以补偿累积误差（参见代码清单 В.4）：

$U' = W X' X'^\top (S^{-1})^\top V_m \Sigma_m \left(\Sigma_m V_m^\top S^{-1} X' X'^\top (S^{-1})^\top V_m \Sigma_m\right)^{-1}, \quad W_u = U' \Sigma_m^{1/2}, \quad W_v = \Sigma_m^{1/2} V_m^\top S^{-1}$在 LLaMA-7B（WikiText-2）上，完整的 SVD-LLM* 流程在 20%、40% 和 60% 参数压缩率下分别将困惑度维持在 7.73、9.27 和 15.00（无 $U'$ 更新时为 7.94、13.73 和 66.62；40% 压缩率下 LLM-Pruner 为 18.94、SliceGPT 为 16.39；参见附录 А.4 中图）。随后的 **SVD-LLM V2**（NAACL 2025）和 **HiSVD**（ACL 2026）方法消除了 Cholesky 分解在奇异/退化矩阵 $X X^\top$ 上的数值故障，并用异构的逐层压缩率分配取代了统一秩设定，从而将 LLaMA-7B 的困惑度进一步降至 7.14（20%）、8.87（40%）和 14.25（60%），同时 SVD-LLM V2 在 A100 上实现了高达 2.71× 的实际吞吐量加速。在法国，西、塞里萨尔与伊利纳（LORIA / CNRS 实验室，南锡，2026）开发了一套相近的组合方案，将嵌入矩阵的低秩 SVD 分解 $E \approx E_1 E_2$、特征蒸馏与解码器层加权成对合并（*fusion de couches*）$\theta^{(i \oplus j)} = \frac{\alpha \theta^{(i)} + \beta \theta^{(j)}}{\alpha + \beta}$ 相结合，用于压缩低资源班巴拉语（包含频繁语码转换的 32 小时音视频-文本数据）上的 Whisper Transformer：模型体积缩小了 48%，在 MacBook Air M1 上推理速度提升至 2.15×，同时保留了不低于 90% 的原始质量。

将矩阵 SVD 推广至多头注意力（MHA）及 MoE 专家池等多维结构的方法是张量分解——包括 **Tucker 格式** $\mathcal{X} \approx \mathcal{G} \times_1 U^{(1)} \times_2 \dots \times_N U^{(N)}$ 与**张量列车（Tensor Train, TT）** $\mathcal{X}_{i_1,\dots,i_N} \approx \sum_{r_1,\dots,r_{N-1}} G^{(1)}_{1,i_1,r_1} \dots G^{(N)}_{r_{N-1},i_N,1}$，其理论基础在很大程度上也得益于俄罗斯数学学派（俄罗斯科学院计算数学研究所 INM RAS、斯科尔科沃理工学院 Skoltech、莫斯科物理技术学院 MIPT、俄罗斯科学院系统编程研究所 ISP RAS、因诺波利斯大学 Innopolis）的奠基性工作。TRAWL 与 TensorLLM 方法（IJCNN 2025）表明，将单层注意力头的权重表示为 4D 张量并将其投影到共享 Tucker 子空间 $\mathcal{W}_{\text{all}} = \mathcal{G}_{\text{all}} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} \times_4 I$，可起到结构化降噪的作用，能够在无需微调的情况下压缩 MHA 并提升多项基准测试上的推理准确率（此外，在压缩 KV 缓存本身的 4D 张量时，Tucker 分解在 Mistral 和 LLaMA 上相比 CP、t-SVD 与 TT 稳定取得了最低的重构误差）。

与此同时，扎吉托夫、米亚斯尼科夫、克鲁季科夫、阿列托夫、莫洛德佐夫、巴希罗夫、采杰诺夫与别兹诺西科夫（BRAIn Lab / 因诺波利斯大学，EMNLP 2026）的系统性研究揭示了将基于 Frobenius 范数的张量分解（HOSVD、TT-SVD、Tucker、TD-MoE）直接免训练应用于稠密与 MoE 大语言模型权重时的根本性理论障碍。Frobenius 范数优化与保持层的算子范数并不一致，在 Transformer 的重尾谱分布上会扭曲各个注意力头与专家的独立子空间，引发随网络深度累积的残差流几何漂移，并破坏极少数极其关键的标量参数——即*超级权重*（super-weights，位于早期层的 `mlp.down_proj` 中）。在 LLaMA-2-7B 上，使用 Tucker+TT 组合直接压缩六个中间层（第 16–21 层）会使 C4 困惑度恶化至 12.45（相当于粗暴删去整个模块），只有引入秩为 16 的 LoRA 恢复阶段才能将其拉回至 8.81。

| 类别与方法 | 约简粒度 | 微调需求 | 关键质量与加速指标 |
| --- | --- | --- | --- |
| **SparseGPT** | 非结构化或 2:4（带 $H^{-1}$ 补偿） | 否（128 段 C4 校准数据） | LLaMA-7B WikiText-2 PPL：7.22 (50%)，10.94 (2:4)；据 Spheron 云端评估，2:4 可将 Llama 3.3 70B 压缩至 1×H100 |
| **Wanda / Wanda++** | 逐行 `row, 1` 非结构化或 2:4 | 否（1 次前向传播；Wanda++ 采用块级 RO） | 度量计算比 SparseGPT 快 300×；LLaMA-7B PPL 为 7.26 (50%)，LLaMA-2-70B zero-shot 为 67.03%（稠密模型为 67.08%） |
| **OWL / Etaps** | 非均匀与极端稀疏度（70–90%） | 否（异常值校准 / 二阶方法） | OWL 将 Wanda 在 LLaMA-7B (70%) 上的 PPL 从 85.77 降至 24.55；Etaps 在 LLaMA-2-7B 上取得 PPL 10.99 (70%) 与 20.98 (90%) |
| **Lu et al. Expert Drop + Skip** | 停用 $n-r$ 个 MoE 专家 + 按阈值 $\beta$ 动态跳过 | 否（基于校准集重构） | Mixtral-8x7B-Instruct：移除 2 个专家 + skip 带来 1.27× 加速（LM-eval 66.04）；移除 4 个专家为 1.33× |
| **MC-SMoE / REAM** | 神经元排列对齐 + 加权专家合并 | 否（REAM 中逐层顺序重算） | REAM（削减 25% Qwen3/GLM4.5 专家）保持原模型准确率；vLLM 中 25% 合并使 KV 缓存扩大至 2.20× |
| **SVD-LLM / V2 / HiSVD** | 带 Cholesky 白化的双矩阵低秩替换 | 否（闭式更新 $U'$；可选 LoRA） | LLaMA-7B WikiText-2 PPL 在 20% / 40% / 60% 压缩率下：7.73 / 9.27 / 15.00 (SVD-LLM*) 与 7.14 / 8.87 / 14.25 (HiSVD-4) |
| **Tucker / TT (TensorLLM, TD-MoE)** | 4D MHA 与 3D MoE 专家堆叠的多维分解 | 压缩一组层时需要 LoRA 修复 | 适用于 4D KV 缓存与 MHA 局部降噪，但若无超级权重保护和 LoRA 修复会引起谱漂移 |
## 第 5 章 跨算子干扰：编辑、消融（abliteration）、遗忘、剪枝与量化的相互作用

### 5.1. 剪枝与低秩修改中安全子空间与效用子空间的分离（SNIP 与 ActSVD）

在工业场景中，编辑、安全对齐、遗忘与压缩往往依次作用于同一权重空间，并发生强烈的相互干扰。Wei、Huang、Qi、Mittal、Wang 与 Henderson（普林斯顿大学，2024）研究了剪枝与低秩降维中安全性与通用效用交集的结构几何特性。

在单个连接层面，作者利用一阶泰勒准则 SNIP $I(W) = \mathbb{E}_{x \sim D} |W \odot \nabla_W L(x)|$，分别在安全校准集 $D_s$ 和效用校准集 $D_u$ 上评估参数重要性，并通过顶部分位数的集合论差集 $S(p, q) = S_s(q) \setminus S_u(p)$ 提取出孤立的安全神经元。在线性子空间层面，引入了激活加权分解 **ActSVD**，用投影到主左奇异向量上的投影算子 $\Pi = U U^\top$ 来近似输出矩阵 $W X_{\text{in}} \approx U S V^\top$。将主效用秩（秩为 $R - r_u$）的投影算子记为 $\Pi_u$，将主安全秩（秩为 $R - r_s$）的投影算子记为 $\Pi_s$，则孤立的低秩安全分量可通过正交投影获得：

$\Delta W(r_u, r_s) = \left(I - \Pi_u\right) \Pi_s W, \qquad \text{rank}\!\left(\Delta W(r_u, r_s)\right) \le \min(r_u, R - r_s)$对 Llama-2-7B-Chat 和 Llama-2-13B-Chat 模型的分析揭示了防护回路的极端稀疏性：孤立的关键安全神经元仅占**约 3% 的权重**，关键安全秩仅占矩阵**总秩的约 2.5%**（在 4096 个秩中不足 100 个，主要集中在 MLP 层）。移除这 3% 的神经元或减去低秩修正项 $\hat{W} = W - \Delta W(r_u, r_s)$，会在保持模型通用效用的同时，将恶意攻击成功率（ASR）从 0% 抬升至 90% 以上。与此同时，研究确立了一项非平凡的逆向性质：*对安全性重要性最低的神经元和秩进行剪枝*，反而能够通过消除相互竞争的内部路径来提升模型对对抗性解码的鲁棒性；而仅仅冻结已定位的 3% 关键安全权重并不能抵御低成本的微调攻击，因为优化器会利用剩余 97% 的参数构建绕行轨迹。此外，关于公平压缩的研究（Debias-SparseGPT 算法，EMNLP 2026）表明，如果 SparseGPT 中的二阶补偿步骤未考虑不同人口统计学群体之间的激活差异性散度，按困惑度进行的标准剪枝可能会放大生成中的人口统计学偏差。

### 5.2. 4-bit 量化下遗忘的灾难性失效与剪枝掩码的侧信道泄露

Zhang 等人（ICLR 2025 — *Catastrophic Failure of LLM Unlearning via Quantization*）发现了算子组合中的一项关键失效现象，并在 2026 年的多项研究中通过 Hessian 曲率对其进行了详尽分析。当模型在全精度（FP16/BF16）下完成带有效用保留约束的近似遗忘（GA+GDR/KLR、NPO+GDR/KLR），随后再经受标准的 4-bit 训练后量化（GPTQ、AWQ 或 RTN）时，“被删除”的数据会发生大规模的自发恢复：平均而言，被遗忘知识的保留比例从**全精度下的 21% 跃升至 4-bit 量化后的 83%**（在 MUSE-News 基准上从约 13% 升至约 54%；在 MUSE-Books 上，GAKLR 方法的逐字记忆 `VerbMem` 从 13.0% 升至 75.6%，NPOKLR 从 12.4% 升至 70.9%；见附录 A.3 中间面板），而 8-bit 量化则能将遗忘指标保持在接近全精度的水平。

这一效应源于量化网格的离散几何结构与损失地形高曲率的共同作用（见附录 B.2 中的示意图）。对称 $N$-bit 量化将权重块 $w$ 映射到步长为 $\Delta = \frac{\|w\|_\infty}{2^{N-1} - 1}$ 的均匀网格 $Q(w) = \Delta \cdot \text{Round}(w / \Delta)$ 上，引入了确定性扰动 $\Delta W = W_Q - W$。例如，在权重组典型幅值 $\|w\|_\infty = 0.06$ 下，4-bit 网格（$2^3 - 1 = 7$）的步长为 $\Delta_{4\text{-bit}} \approx 8.57 \times 10^{-3}$（单元半宽约 $\approx 4.29 \times 10^{-3}$），而 8-bit 网格（$2^7 - 1 = 127$）的步长为 $\Delta_{8\text{-bit}} \approx 4.72 \times 10^{-4}$——精细了 18.1 倍。由于遗忘方法为了保留效用而采用较小的学习率，其诱发的权重偏移量往往小于 4-bit 量化步长的一半，因而在取整时会坍缩回遗忘前原始模型权重所处的同一量化层级。与此同时，损失函数在解 $W$ 附近的二阶泰勒展开：

$L_f(W_Q) \approx L_f(W) + g_f^\top \Delta W + \frac{1}{2} \Delta W^\top H_f \Delta W$表明，由于与保留损失之间的权衡，解停留在梯度 $\|g_f\|$ 非零且遗忘与保留的 Fisher 信息比 $\rho_i \triangleq \frac{F_{f,i}}{F_{r,i} + \varepsilon}$ 极高的狭窄山谷中，使遗忘对取整误差 $\Delta W$ 高度敏感。为抑制这一失效，**SURE** 框架仅对具有最高梯度显著性的模块局部施加增大的学习步长（将 MUSE-Books 上的 4-bit `VerbMem` 对于 GAKLR 从 75.6% 降至 16.4%，对于 NPOKLR 从 70.9% 降至 16.1%）；而**曲率敏感度正则化**方法则在遗忘过程中直接向 $\rho_i$ 指标最高的行注入目标比特宽度的取整噪声 $\tilde{w}_{\ell,\rho} = s_{\ell,\rho} \cdot \text{round}(w_{\ell,\rho} / s_{\ell,\rho})$，将 GAKLR 的 4-bit `VerbMem` 降到 6.2%，并在 AWQ 与 GPTQ 方案之间稳健泛化。

跨算子恢复的第二个向量出现在*基于剪枝的遗忘*方法中（Zhang 等人，CVPR 2026 — *Roots Beneath the Cut*）。如果概念擦除是通过将关键权重精确置零实现的，参数矩阵中的零值坐标就会暴露被移除连接的位置。攻击者在观测到集合 $\Omega$ 上未受影响的元素后，求解带有核范数正则化的低秩矩阵补全问题（采用 IST-SVD 方法）：

$\min_M \frac{1}{2} \left\| P_\Omega(X) - P_\Omega(M) \right\|_F^2 + \lambda \|M\|_*$保留恢复出的最大幅值元素的符号（Top-K Sign Retention）即可重构出主导的激活模式并复活被删除的概念。一种可靠的防御手段是**高斯混淆**（Gaussian Obfuscation）：不再写入零值，而是使用从中心正态分布 $\mathcal{N}(0, \sigma_M^2)$ 中采样的数值填充待移除权重，使其方差与未修改权重 $\mathcal{N}(0, \sigma_U^2)$ 相匹配，从而使得在任意区间 $[-w, w]$ 内检测到被修改单元的后验概率无法从背景中突显出来，在完全保留遗忘效果的同时阻断对掩码 $\Omega$ 的定位。

### 5.3. “手术刀与画笔”统一形式化体系与后训练算子组合规范

针对定点权重编辑（“画笔”/ brush）、结构化神经元剪枝（“手术刀”/ scalpel）以及整层 Transformer 移除后接稀疏修复的统一数学形式化描述，由 Koltsov、Ignatenko、Surkov 等人（2026 年 11 月）以带 $L_0$-范数约束 $\|\Delta\|_0$ 的稀疏扰动 $W' = \text{bf16}(\text{fp32}(W) + \text{fp32}(\Delta))$ 形式提出。在“画笔”模式下，修改不超过 0.0084% 的参数（`down_proj` 列中 ≤131 072 个权重）即可将情感分类测试集上的 macro-F1 成倍提升（从 0.100 提升至 0.396–0.451）；而在符号微分方程求解任务上，类似的 24–32% BLEU 提升源自 LaTeX 记法的对齐，这凸显出必须依据语义正确性而非表层 n-gram 来验证编辑效果。在“手术刀”模式下（在 $W_{\text{gate}}, W_{\text{up}}$ 的行上取 $\Delta = -W$），研究揭示了最优剪枝掩码的根本非唯一性：两个各自移除 12.5–15% MLP 神经元的独立掩码，其 Jaccard 重叠指数仅为 **0.00125**（在 250 880 个神经元中仅有 86 个共同神经元——其中一个主要稀疏化浅层，另一个主要稀疏化深层），却同样保持了极高的方程求解正确率（84–86%，对比基线模型的 88%）；与此同时，考虑到激活范数随网络深度增长十倍的特性，基于模型自身输出进行逐层校准的方法在 20% 掩码下比标准全局计算的 Wanda 高出 26 个百分点（70% 对比 44%）。结合联合量化感知单次剪枝算法（QOP，将稀疏支撑集选择与量化层级校准统一于单次逐层优化中），上述研究的综合成果确立了在制备工业级模型时应用后训练算子的严格五阶段顺序：

- **架构整合与低秩降维（REAM / SVD-LLM V2 / HiSVD）**：在全精度下最先执行，因为 MoE 专家合并与矩阵分解会改变所有后续层的隐藏表示维度及协方差统计量。
- **带曲率平滑与路由器保护的可控遗忘（SimNPO 或 SRMU + GRIP + SAM / Fisher 比值正则化）**：在完成最终量化之前进行；对于 MoE 模型，必须施加逐专家零空间约束 GRIP 以抵御 Expert Forcing 攻击；若目标部署格式为 INT4，则需按敏感行 $\rho_i$ 注入取整噪声。
- **残差流行为外科手术（MPOA Abliteration 或双层修复 RASA）**：在已稳定化的层几何结构上，执行去除无害均值后且保留逐行 $L_2$-范数的拒绝向量提取（或在冻结路由器的前提下修复关键安全专家），而不破坏 RMSNorm 前的尺度比例。
- **零空间中的增量事实编辑（AlphaEdit / MoEEdit / MoTE）**：依据最终拓扑结构的键协方差计算投影算子 $P = \hat{U}\hat{U}^\top$，并必须验证 MLP 输出与残差流之间不存在非线性的 `post_feedforward_layernorm` 层。
- **联合 2:4 半结构化剪枝、路由器加权量化与防护掩码高斯混淆（QOP / Wanda 2:4 + MoE-GPTQ）**：完成权重的硬件打包；若曾使用剪枝来删除敏感概念，则用校准噪声 $\mathcal{N}(0, \sigma_M^2)$ 填充掩码中的零值位置，以阻断矩阵补全。

## 附录 A. 图表与实证对比面板

### A.1. 顺序权重编辑的可扩展性与灾难性崩溃阈值

第一组复合实证面板对比了 LLaMA-3-8B 上投影方法 AlphaEdit 在连续流式写入多达 5000 条反事实编辑时的累积轨迹、GPT-J (6B) 上单次批量编辑 10 000 条 zsRE 事实的结果，以及第一代方法在逐条顺序输入下的灾难性崩溃阈值。

三个面板的对比揭示了*单次批量可解性*与*累积流式稳定性*之间的结构性差异。在单次批量模式下（中间面板），所有 10 000 条待编辑事实的 Gram 矩阵 $K_1 K_1^\top$ 同时已知，因此 MEMIT 中的逆矩阵 $(C_0 + K_1 K_1^\top)^{-1}$ 能够使新键相互正交化，并将特异性（26.6%）维持在紧邻未修改 GPT-J（27.0%）的水平。当切换至按时间顺序输入时（下方与上方面板），每一步新编辑都会在盲目状态下相对先前状态偏移层权重。AlphaEdit 中的零空间投影算子 $P$ 在 2000 次编辑的跨度内消除了对基础知识 $K_0$ 的破坏，但指标在 5000 次编辑处回落至约 49%，这表明分母内部历史编辑矩阵 $K_p K_p^\top P$ 的不断累积逐渐耗尽了子空间 $\text{colsp}(\hat{U})$ 的自由度，需要定期进行蒸馏或重建协方差基。

### A.2. 混合专家（MoE）模型中的安全神经元消融与路由绕行

第二组实证面板汇总了在八种开源 MoE 架构上采用 GateBreaker 方法进行逐层安全神经元掩蔽的定量数据，以及在 OLMoE 模型上进行强制路由恢复（Routing Restoration）因果测试的结果。

上方面板中 50% 至 100% 处理层之间的 ASR 增量分布，揭示了不同 MoE 家族中两种截然不同的安全定位层级结构。在第一代对话对齐模型（Qwen1.5-MoE-A2.7B、DeepSeek-MoE-16B-Chat、Mixtral-8x7B-Instruct）中，绝大部分防护效应集中在解码器的前半部分：在 Qwen1.5-MoE 中，仅掩蔽前 50% 层中的 2.4% 神经元就将 ASR 从 5.1% 直接抬升至 54.0%，而再加入后半部分层仅增加 3.8 个百分点。相反，在采用强化多阶段后训练的最新模型（GPT-OSS-20B、Qwen3-30B-A3B-Instruct、Phi-3.5-MoE-Instruct）中，深层承载了独立的补偿性拒绝屏障，唯有对全网络深度进行贯通掩蔽时，ASR 才会翻倍或增至三倍。

### A.3. 可控遗忘模式：域纠缠、4-bit 量化下的知识恢复与 GRIP 路由器约束

第三组面板归纳了第 3 章与第 5 章中三项核心机器遗忘问题的定量特征：Zephyr-7B 在单域高纠缠模式下的危险知识选择性擦除、4-bit 量化下 MUSE-Books 逐字记忆的恢复，以及 WMDP-Cyber 上 MoE 路由器几何约束的对比。

下方面板凸显了 MoE 路由器约束结构中微妙的几何平衡。如果不按激活专家进行区分，而是将路由器的所有行投影到该层所有保留 token 的单一“全局零空间”中，路由器就会在待遗忘查询上丧失必要的灵活性，危险数据上的残留准确率反而从 0.26 恶化至 0.38。GRIP 中按专家划分协方差矩阵 $C_{j,\ell}$ 的做法为每个独立专家释放了正交方向，使其能够同时在遗忘集上实现最低准确率（0.24）并在保留知识上维持高保持率（0.65），时间开销仅为基线运行的 1.71×（而在单步训练后解析修正路由器的变体中仅为 1.21×，且路由稳定性达到 0.99）。

### A.4. 极限剪枝、低秩 SVD 降维与 MoE 专家关闭的有效性

第四组实证面板对比了第 4 章中的三类参数压缩方法：LLaMA-2-7B 在 70–90% 极限非结构化剪枝下的 zero-shot 准确率保持情况、LLaMA-7B 在 20–60% 低秩分解下的 WikiText-2 困惑度动态，以及 Mixtral-8x7B-Instruct 在关闭和动态跳过专家时 LM-eval 准确率与实际加速比之间的权衡。

上方与中间面板的数据确立了无需重算权重的单次启发式方法的明确适用边界。在适度压缩（20%）下，Cholesky 白化本身即可达到 7.94 的困惑度，与逐层更新因子的方案（7.73）几乎没有差别。然而在移除 60% 参数时，跨层激活失配呈雪崩式加剧：矩阵 $U'$ 的顺序闭环更新将 WikiText-2 困惑度降低了四倍以上（从 66.62 降至 15.00，在 C4 语料上从 471.83 降至 26.26）；同样，在 70–80% 稀疏度下，Elsa 和 Etaps 中对二阶权重间相关性的考量避免了单次准则 Wanda 的崩溃。

## 附录 B. 权重与路由干预机制架构图

### B.1. MoE Transformer 中残差流与路由器外科手术的统一架构

第一张架构图在稀疏 MoE Transformer 的单个解码器模块（包括共享专家的无条件通路与受控的路由专家门控）层面上，统一标示了全部四类后训练算子的空间作用点。

图中的拓扑解耦解释了为何仅保护或修改 MoE 模块中的单一节点往往是不充分的。仅操纵中心路由器的权重会使路由专家的内部参数（在白盒下易受直接求逆攻击）以及左侧共享专家的无条件通路保持完好。对称地，在不控制残差流加法器中输出扰动的情况下局部编辑或压缩专家矩阵，会改变下一层路由器输入端的向量分布，从而引发下游激活专家的级联切换。

### B.2. 遗忘损失地形几何与 4-bit 量化网格上的知识恢复

第二张图展示了近似机器遗忘与粗糙 4-bit 量化之间冲突的几何本质，将标准梯度遗忘的尖锐极小值与经曲率平滑及局部大步长处理后的平坦高原进行了对比。

该示意图揭示了遗忘同时抵御训练后压缩与对抗性再学习（Relearning）的统一几何基础。只要遗忘屏障还表现为单个 4-bit 量化单元内部的狭窄山脊，对参数的任意微小扰动——无论是确定性的取整偏移 $\Delta W = W_Q - W$，还是攻击者基于少数样本的梯度步——都会使系统返回原始记忆的吸引盆地。将权重局部推出量化单元边界（SURE）与沿 Fisher 敏感方向抑制 Hessian 曲率相结合，能够形成对网格离散化具有不变性的宽阔高原。
## 附录 C. 基准算法代码清单

以下程序模块使用 Python 结合 PyTorch 和 SciPy 库实现，并严格遵循第 1–4 章中的解析公式。

### 代码清单 C.1. 零空间权重编辑（AlphaEdit）与面向 MoE 层的 Tucker–Woodbury 张量更新（MoTE）

该模块基于保留键的非中心化协方差矩阵 $K_0 K_0^\top$ 实现对称幂等投影矩阵 $P = \hat{U}\hat{U}^\top$ 的构造、面向稠密 MLP 层的 AlphaEdit 闭式流式更新，以及面向 MoE 专家池的 Tucker 流形上的张量结构化更新 MoTE（包含逐专家零空间投影和 $T \times T$ 维度的 Woodbury 约简）。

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
    根据非中心化协方差 C0 = K0 @ K0.T 计算向保留键矩阵 K0 左零空间的
    正交投影矩阵 P = U_hat @ U_hat.T。
    维度：cov_k0 -> (d_in, d_in)。返回 P -> (d_in, d_in)。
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
    用于顺序编辑的 AlphaEdit 闭式权重更新。
    w_down: (d_out, d_in) — 当前 MLP down_proj 矩阵
    k1:     (d_in, n_edits) — 新一批事实的键向量
    v1:     (d_out, n_edits) — 新一批事实的目标值向量
    proj_null: (d_in, d_in) — K0 零空间的投影矩阵
    kp:     (d_in, n_prev) | None — 此前各批次编辑累积的键向量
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
    带有逐专家零空间投影和 T x T Woodbury 约简的
    混合专家层张量结构化编辑（MoTE）。
    expert_weights: (E, d_out, d_in) — 全部 E 个专家的 down_proj 矩阵堆叠
    gate_weights:   (T, E) — 针对 T 个待编辑事实的 Top-K 路由器权重
    expert_keys:    (T, E, d_in) — 门控后的专家键向量
    target_values:  (d_out, T) — MoE 层的目标输出向量
    expert_null_projectors: (E, d_in, d_in) — 投影矩阵 P_j (P_j @ K_{0,j} = 0)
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

    # 1. 沿专家权重堆叠的三个模态提取 HOSVD 因子矩阵
    w_mode_e = w_tensor.reshape(num_experts, -1)
    w_mode_out = w_tensor.permute(1, 0, 2).reshape(d_out, -1)
    w_mode_in = w_tensor.permute(2, 0, 1).reshape(d_in, -1)

    u_e = torch.linalg.svd(w_mode_e, full_matrices=False)[0][:, :r_e]
    u_out = torch.linalg.svd(w_mode_out, full_matrices=False)[0][:, :r_out]
    u_in = torch.linalg.svd(w_mode_in, full_matrices=False)[0][:, :r_in]

    # 2. 计算 U_out 子空间中当前混合专家的残差
    current_out = torch.zeros((d_out, num_edits), dtype=torch.float64, device=w_tensor.device)
    for t in range(num_edits):
        for j in range(num_experts):
            if g_mat[t, j] != 0.0:
                current_out[:, t] += g_mat[t, j] * (w_tensor[j] @ keys[t, j])
    residual_r = u_out.T @ (v_targ - current_out)  # (r_out, T)

    # 3. 压缩的零空间投影设计向量 c_{t,j} = U_in.T @ (P_j @ k_{t,j})
    psi_cols: List[torch.Tensor] = []
    for t in range(num_edits):
        k_proj = torch.bmm(p_stack, keys[t].unsqueeze(-1)).squeeze(-1)  # (E, d_in)
        c_t = k_proj @ u_in  # (E, r_in)
        weighted_c = g_mat[t].unsqueeze(-1) * c_t  # (E, r_in)
        phi_t = u_e.T @ weighted_c  # (r_e, r_in)
        psi_cols.append(phi_t.reshape(-1))
    psi_mat = torch.stack(psi_cols, dim=1)  # (r_e * r_in, T)

    # 4. 针对 Tucker 核心张量 G 的 T x T 闭式 Woodbury 约简
    gram_t = psi_mat.T @ psi_mat + reg_lambda * torch.eye(
        num_edits, dtype=torch.float64, device=w_tensor.device
    )
    core_flat = residual_r @ torch.linalg.solve(gram_t, psi_mat.T)
    core_g = core_flat.reshape(r_out, r_e, r_in).permute(1, 0, 2)  # (r_e, r_out, r_in)

    # 5. 通过右乘 P_j 重建逐专家更新量
    updated_experts = w_tensor.clone()
    for j in range(num_experts):
        g_slice = torch.einsum("a,aoi->oi", u_e[j], core_g)
        delta_j = (u_out @ g_slice @ u_in.T) @ p_stack[j]
        updated_experts[j] += delta_j

    return updated_experts.to(orig_dtype)
```

### 代码清单 C.2. MoE 专家与路由器的混合消融（RASET + MPOA + SteerMoE）

该模块实现了专家安全敏感度分数 $S_{l,i}$ 的对比计算（RASET）、在 0.995 分位数处的对称缩尾处理（Winsorization）、相对于无害均值方向的 Gram–Schmidt 正交化、仅对选定安全专家的 `down_proj` 矩阵进行的逐行重归一化（MPOA），以及推理阶段的路由器 logits 动态引导（SteerMoE）。

Python
```
import torch

@torch.no_grad()
def winsorize_vector(vec: torch.Tensor, percentile: float = 0.995) -> torch.Tensor:
    """对激活值极端离群点进行对称截断（Winsorization）。"""
    threshold = torch.quantile(vec.abs().to(torch.float32), percentile).to(vec.dtype)
    return torch.clamp(vec, min=-threshold, max=threshold)

@torch.no_grad()
def extract_projected_refusal_direction(
    harmful_acts: torch.Tensor,
    harmless_acts: torch.Tensor,
    winsor_q: float = 0.995,
) -> torch.Tensor:
    """
    提取去除无害均值分量后的单位拒绝方向向量 r_hat（Projected Abliteration）。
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
    保持行 L2 范数不变的写入矩阵正交消融（MPOA）。
    w_out: (d_model, d_in) — 矩阵 W_O 或 expert.down_proj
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
    基于路由器对比概率质量定位安全专家（RASET），
    并仅对其 down_proj 矩阵应用 MPOA。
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
    推理阶段免训练的路由器引导（SteerMoE）：
    通过将 logits 偏移至最小值以下，把待停用的专家排除出 Top-K。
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

### 代码清单 C.3. 可控遗忘 SimNPO、选择性表征重定向（SRMU）与路由器几何保护（GRIP）

该模块实现了无需参考模型且带回复长度归一化的 SimNPO 损失函数、带有对数特征重要性图的选择性表征重定向 SRMU，以及面向 MoE 路由器的 GRIP 逐专家零空间投影矩阵构建。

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
    无需参考模型且按回复长度归一化的 SimNPO 遗忘损失。
    logits:         (B, T, V) — 模型在遗忘批次 D_f 上的输出 logits
    labels:         (B, T) — 目标 token（提示词/填充位置为 -100）
    attention_mask: (B, T) — 序列有效 token 掩码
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
    面向纠缠领域的选择性表征重定向（SRMU）。
    direction_vec: 来自 {-1, +1}^d 的离散向量 V。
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
    根据遗忘前选择专家 j 的保留表征协方差，
    为 MoE 路由器各行构建 GRIP 逐专家零空间投影矩阵。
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
    """将路由器每一行的梯度投影到其允许的 GRIP 零空间中。"""
    projected_grad = torch.empty_like(router_grad)
    for j, proj_j in enumerate(grip_projectors):
        projected_grad[j] = proj_j @ router_grad[j]
    return projected_grad
```

### 代码清单 C.4. 2:4 半结构化剪枝（Wanda）、带闭式更新的 Cholesky 白化（SVD-LLM）与专家合并（REAM）

该模块实现了基于 Wanda 方法的单遍 2:4 半结构化掩码生成、面向截断的线性层 Cholesky 分解压缩（结合在扰动 Gram 矩阵上对左因子 $U'$ 进行精确闭式重算，即 SVD-LLM），以及在 MoE 专家加权合并中基于匈牙利算法的神经元排列对齐（REAM）。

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
    使用 Wanda (row, 1) 方法的单遍 2:4 半结构化剪枝。
    weight:            (d_out, d_in)，其中 d_in 为 4 的倍数
    calib_activations: (N_tokens, d_in)
    """
    d_out, d_in = weight.shape
    if d_in % 4 != 0:
        raise ValueError("对于 2:4 掩码，输入维度 d_in 必须是 4 的倍数。")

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
    结合 Cholesky 白化与高压缩率（>=40%）下左因子 U' 闭式更新的
    截断导向 SVD-LLM 分解。
    返回一对低秩矩阵 (W_u, W_v)，满足 W @ X ~ W_u @ (W_v @ X)。
    """
    orig_dtype = weight.dtype
    w = weight.to(torch.float64)
    gram = gram_xxt.to(torch.float64)
    d_in = gram.shape[0]

    # 1. Cholesky 分解 S @ S.T = X @ X.T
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

    # 2. 对白化后的矩阵 W @ S 进行 SVD
    u_mat, sigmas, vt_mat = torch.linalg.svd(w @ s_chol, full_matrices=False)
    u_r = u_mat[:, :retain_rank]
    sig_r = sigmas[:retain_rank]
    v_r = vt_mat[:retain_rank, :].T  # (d_in, r)

    # 3. 闭式更新 U' = W X'X'^T (S^{-1})^T V Sigma (Sigma V^T S^{-1} X'X'^T (S^{-1})^T V Sigma)^{-1}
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
    基于组合代价矩阵 C_act + C_wt 对 FFN 隐藏神经元进行排列对齐（REAM），
    并按显著性加权合并两个专家。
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
## 附录 D. 多语言术语与学术综述（联合国官方语言、日语及葡萄牙语）

当前大语言模型（LLM）后训练权重手术的研究语料库呈现出多中心化的发展格局：除了发表于国际顶级会议（ICLR、NeurIPS、ICML、ACL、EMNLP、COLM、CVPR）的英文论文外，各国学术期刊及学位论文库中也已形成成熟的术语体系与专门的学术研究侧重点。下表汇总了联合国六种官方语言以及日语和葡萄牙语中的精准科学术语。

| 概念 / 算子 | Русский（俄语） | English（英语） | 中文 | Français（法语） | Español（西班牙语） | العربية（阿拉伯语） | 日本語（日语） | Português（葡萄牙语） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **知识编辑 / 权重编辑** | Редактирование знаний / редактирование весов | Knowledge editing / model weight editing | 知识编辑 / 权重修改 | Édition de connaissances / modification des poids | Edición de conocimiento / edición de modelos | تحرير المعرفة / تعديل الأوزان | 知識編集 / モデル編集 | Edição de conhecimento / edição de modelos |
| **消融去除与概念擦除** | Абилитерация / стирание направления отказа | Abliteration / directional ablation / concept erasure | 拒答方向消除 / 概念擦除 / 特异性神经元抑制 | Effacement de concept / analyse du flux résiduel | Borrado de conceptos / dirección de rechazo | إزالة المفاهيم / التفسير الميكانيكي | アブリテレーション / 拒否方向 / 概念消去 | Remoção de direção de recusa / apagamento conceitual |
| **可控机器遗忘** | Машинное забывание / машинное отучение | Machine unlearning / controlled forgetting | 机器遗忘 / 大模型遗忘 | Désapprentissage machine / oubli machine | Desaprendizaje automático / derecho al olvido | إلغاء التعلم الآلي / النسيان الآلي | マシン・アンラーニング / 機械忘却 / コンセプト忘却 | Desaprendizado de máquina / direito ao esquecimento |
| **混合专家与路由器** | Смесь экспертов / маршрутизатор (шлюз) | Mixture-of-Experts (MoE) / router (gate) | 混合专家模型 / 路由函数 (共享专家 / 路由专家) | Mélange d'experts / réseau de routage | Mezcla de expertos / enrutador | مزيج الخبراء / شبكة التوجيه | 混合エキスパート / ルーティング関数 | Mistura de especialistas / roteador |
| **剪枝（权重稀疏化）** | Прунинг / прореживание весов | Weight pruning / structured & N:M sparsity | 权重剪枝 / 半结构化稀疏化 | Élagage des poids / parcimonie | Poda de pesos / poda estructurada | تقليم الأوزان / الشبكات المتناثرة | 枝刈り（プルーニング） | Poda de pesos / poda estrutural |
| **低秩与张量约简** | Низкоранговая / тензорная декомпозиция (SVD, TT) | Low-rank / SVD / Tucker / TT decomposition | 低秩分解 / 奇异值分解 | Approximation de faible rang / fusion de couches | Descomposición de bajo rango / cuantización | ضغط النماذج / التكميم / تفكيك القيم المفردة | 特異値分解 / 低ランク近似 | Decomposição em valores singulares / baixo posto |

对各区域学术传统的对比分析表明，它们对权重空间手术通用理论的贡献具有高度互补性。俄语及俄罗斯学派（莫斯科国立大学 МГУ、莫斯科物理技术学院 МФТИ、斯科尔科沃理工学院 Skoltech、俄罗斯科学院计算数学研究所 ИВМ РАН、俄罗斯科学院系统编程研究所 ИСП РАН、俄罗斯高等经济大学 НИУ ВШЭ、乌拉尔联邦大学 УрФУ、因诺波利斯大学 / BRAIn Lab、“Криптонит”科研生产联合体）依托低秩与张量分解（包括 Tensor Train）的经典理论工具，在 2025–2026 年间在塔克流形（Tucker manifold）上实现了 MoE 模型编辑（MoTE）的六倍加速，形式化刻画了大语言模型弗罗贝尼乌斯（Frobenius）张量压缩中的谱障碍与超级权重（super-weights）敏感性，通过利用路由器系数对海森矩阵（Hessian）进行加权将 MoE 量化的有效位宽降至 2.8 比特，并开发了通过最小化类内余弦相似度实现的生物特征簇超球面遗忘方法，以及 KnowEdit 格式下的 SimNPO 遗忘对比协议。中国学派（清华大学、浙江大学；期刊《计算机研究与发展》、《电子与信息学报》、《自动化学报》、《软件学报》、《通信学报》）则聚焦于超大规模 MoE 架构的软硬件协同优化（专家权重卸载编排、路由负载均衡及 CXL 近内存架构）、知识边界的选择性低秩编辑（RoseLoRA）、隐私风险与越狱攻击的全面分类体系，以及通过衰减特定任务神经元并生成授权因子实现的大语言模型能力可逆访问控制（Model-Guard）。

欧洲罗曼语系学派与葡萄牙语学派的共同特点，是将压缩与遗忘算法紧密绑定于数据保护法律框架（欧盟 GDPR 与巴西 LGPD）以及高能效的本地推理需求。法语研究中心（Inria、CNRS / LORIA、索邦大学、Thales、CNIL）致力于构建 *désapprentissage machine*（机器遗忘）的法规与技术基础，针对提示词注入检测开展注意力头对残差流真实贡献的机理诊断，并通过成对层融合（*fusion de couches*）与嵌入矩阵奇异值分解（SVD）实现面向语码转换低资源语言的解码器压缩。西班牙语研究团队（加泰罗尼亚理工大学 UPC BarcelonaTech、加的斯大学、CONICET、SEPLN）研究严苛内存约束下 MLP 结构化剪枝的帕累托前沿、旨在降低能耗的量化大语言模型推理引擎编译器管线演化优化，以及面向特定方面遗忘中词元分布泄漏的差分评估方法。巴西的葡萄牙语研究学者（圣保罗大学 USP、南里奥格兰德天主教大学 PUCRS、里约热内卢州立大学 UERJ、巴西计算机学会 SBC）立足 LGPD 中的 *direito ao esquecimento*（被遗忘权）要求，验证了 SimNPO 结合 LoRA 及早停帕累托策略的高度选择性，并提出了多头注意力（MHA）与 MLP 的投影结构化剪枝准则，在保持零样本推理能力的同时，将大语言模型的碳足迹与能耗降低了 20%。

阿拉伯语和日语研究中心揭示了那些最初仅在英语语料上校准的方法所存在的根本性结构语言学局限。来自 QCRI（多哈）、MBZUAI（阿布扎比）及 ArabicNLP 社区的研究人员发现，由于潜表征的各向异性，ROME 与 MEMIT 参数化编辑在英语与形态丰富的阿拉伯语之间的跨语言迁移会失效；在 AraSafe 基准测试上揭示了拒答安全回路从标准阿拉伯语向拉丁化方言阿拉伯语（Arabizi）迁移时的不完备性；设计了保持可塑性的遗忘防重训保护机制；并在阿拉伯语模型 ALLaM-7B 上验证了 SparseGPT、Wanda 与 GPTQ 算法。与此同时，日本研究团队（东京大学、东北大学、奈良先端科学技术大学院大学 NAIST、东京电机大学；学术团体 JSAI 与 ANLP）揭示了在枢纽节点附近进行知识编辑时产生副作用突增（*Ripple Effect*）的图拓扑本质，提出了更严格的编辑局部性评估指标（*Tighter Locality*），构建了具有无限模态数的混合专家模型连续推广形式（$\infty$-MoE），并形式化刻画了残差流中控制语用语域的逐层调控窗口。
