# RankMixer: Scaling Up Ranking Models in Industrial Recommenders

> **Authors**: Jie Zhu, Zhifang Fan, Xiaoxie Zhu, Yuchen Jiang, Hangyu Wang, Xintian Han, Haoran Ding, Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng Chai, Zhe Chen, Yuchao Zheng, Qiwei Chen, Feng Zhang, Xun Zhou, Peng Xu, Xiao Yang, Di Wu, Zuotao Liu。前四位为共同贡献作者，Qiwei Chen 为通讯作者。
> **Affiliation**: ByteDance（字节跳动），根据主源码中的正式作者机构字段核实。
> **Venue**: arXiv preprint，2025；本版本未提供可核实的正式会议/期刊信息。源码中的 ACM 2018、占位 DOI 和会议名称是模板内容，不能视为发表信息。
> **Links**: [arXiv](https://arxiv.org/abs/2507.15551v3)。原文未提供代码仓库。
> **发表日期依据**: 首次提交 2025-07-21；本笔记阅读 v3，修订日期 2025-07-26。文件年月按首次提交时间命名。
> **正文来源**: `/data/workspace/arxiv_papers/src/2507.15551/scaling-law-for-dlrm.tex`，以及 `text/` 下 introduction、related_work、method、experiment、conclusion 五个文件和 `table/` 下两份实验表；均来自 v3 源码，无 PDF 正文降级。
> **图片来源**: [同版本 HTML](https://arxiv.org/html/2507.15551v3)，仅用于图号、图注和真实图片地址提取。Figure 1 使用 HTML 的 object/SVG 引用，Figure 2–4 使用实际 img 地址。
> **完整性**: 已完整读取全部有效正文、方法公式、主实验、消融、稀疏 MoE 实验、部署与线上实验；主文件没有附录。源码注释中的草稿、未启用实验及工程设定不作为论文结果。四幅图的链接均已获取，Figure 2–4 已视觉核对；Figure 1 的 SVG 文件类型与源码图注已核实。
> **重要口径提示**: 表中的 AUC 增益以原文百分号保留。论文未明确说明这些百分数究竟是相对 AUC 提升还是 AUC 百分点差，不能据此反推唯一的绝对 AUC。主表与 Figure 3 的数值亦存在不完全对应的情况，详见实验和局限章节。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：工业推荐排序希望像大模型一样通过扩大参数提升效果，但必须维持高 QPS 和毫秒级推理时延。传统特征交叉模块往往由异构小算子组成，在 GPU 上受到内存访问与调度开销限制，参数少也不等于运行便宜。

**Method（方法）**：RankMixer 将用户、候选物品、序列和交叉特征变成少量语义相关的 feature tokens（特征 token），交替执行无参数的 multi-head token mixing（多头 token 混合）与每个 token 独享参数的 FFN。区别于 DHEN/Wukong 的复杂交叉算子组合，它用统一、易并行的骨干替代人工组合；区别于 Transformer，它不计算跨异构特征的 attention 相似度。

**Results（效果）**：抖音工业数据上，107M 版本 Finish AUC 增益为 +0.64%，高于 HiFormer 的 +0.48% 和 Wukong 的 +0.29%，同时 FLOPs/Batch 分别为 233G、326G、442G。1.1B 稠密版本相对线上 15.8M 基线，MFU 从 4.47% 升至 44.57%，时延从 14.5ms 变为 14.3ms；抖音整体活跃天数和使用时长分别提升 0.2908% 和 1.0836%。

**进一步扩展**：以 per-token Sparse-MoE（稀疏专家混合）扩大容量，通过 ReLU 动态路由和 dense-training/sparse-inference（稠密训练、稀疏推理）减轻专家训练不足。注意，当前全量线上部署结果对应 1B 稠密模型，不能把它误认为 1/8 激活的 MoE 部署收益。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入是一次用户与候选内容的排序样本，而不是待生成的物品语义 ID。整体流程为：用户/候选/序列/交叉特征 → embedding 与序列兴趣建模 → 语义分组与维度对齐 → $T$ 个特征 token → $L$ 层 RankMixer → mean pooling（均值池化）→ 不同任务的预测头。

用户特征包括 user ID 等；候选特征包括 video ID、author ID；序列特征经过 DIN/相关序列模块得到兴趣表示 $e_s$；交叉特征表达用户与候选的关系。RankMixer 主要替换上层 dense feature-interaction（稠密特征交互）骨干，不是从头替代全部 embedding、序列模块和在线系统。

每层输入输出都是 $X_n\in\mathbb{R}^{T\times D}$。忽略 batch 维度时，原文公式为：

```math
S_{n-1}=\operatorname{LN}\bigl(\operatorname{TokenMixing}(X_{n-1})+X_{n-1}\bigr),
\qquad
X_n=\operatorname{LN}\bigl(\operatorname{PFFN}(S_{n-1})+S_{n-1}\bigr).
```

$n=1,\ldots,L$ 是层索引，$X_0$ 是输入 token 矩阵，$S_{n-1}$ 是混合后中间表示，$D$ 是 token 隐藏维度，LN 是 layer normalization（层归一化），PFFN 是 per-token FFN。这是残差相加后再归一化的结构，不应写成 pre-LN。

输出池化可写为以下等价形式，属于阅读者对文字描述的公式化：

```math
o_{\mathrm{output}}=\frac{1}{T}\sum_{t=1}^{T}X_L[t,:]\in\mathbb{R}^{D}.
```

$t$ 是 token 索引，$X_L[t,:]$ 是最后一层的第 $t$ 个 token。预测头的具体层数、任务权重和完整多任务输出结构原文未报告。

![Figure 1：RankMixer block，包含多头 token 混合、残差归一化与基于 SMoE 的 per-token FFN](https://arxiv.org/html/2507.15551v3/RankMixer_arch_v3.svg)

图 1 的 SVG 地址来自 HTML 的实际 object data 属性。它展示 block 结构；基本稠密版使用普通独立 FFN，扩展版将其替换为 SMoE。

### 2.2 Core Modules (核心模块详解)

**模块一：语义分组与 Feature Tokenization**

- **功能**：把数百个、维度不同的特征 embedding 转为较少的等宽 token，避免大量小矩阵运算，也避免单一大输入让强势特征覆盖其他信号。
- **输入**：按语义与领域知识分组排列后的拼接向量 $e_{\mathrm{input}}=[e_1;\cdots;e_N]$；$N$ 是特征组数，原文未给总维度。
- **输出**：$T$ 个 $D$ 维向量 $x_i$。
- **关键公式**：

```math
x_i=\operatorname{Proj}\left(e_{\mathrm{input}}[d(i-1):di]\right),\qquad i=1,\ldots,T.
```

$i$ 是 token 索引，$d$ 是投影前每个切片的固定长度，Proj 将该切片映射到隐藏维度 $D$。$d$ 与 $D$ 不必相同，$N$ 与 $T$ 也不是同一概念。投影网络层数、具体分组规则、尾部切片处理原文未报告，不能把注释中的两层 MLP 当成有效设定。

**直觉理解**：先把相关信息放在一起，再切成适合 GPU 并行的“大块”。它是推荐特征分组，不是文本分词，也不是生成式推荐的语义 ID 编码。

**模块二：Multi-head Token Mixing**

- **功能**：让不同 token 的部分通道交换位置，给后续独立 FFN 提供跨特征信息，不学习 Q/K/V 或 attention 权重。
- **输入**：$T$ 个 $D$ 维 token，组成 $X\in\mathbb{R}^{T\times D}$。
- **输出**：一般为 $H\times(TD/H)$；本文设 $H=T$，因此输出仍为 $T\times D$，可与原输入残差相加。
- **关键公式**：

```math
[x_t^{(1)}\Vert\cdots\Vert x_t^{(H)}]=\operatorname{SplitHead}(x_t),
\qquad
s^{(h)}=\operatorname{Concat}\bigl(x_1^{(h)},\ldots,x_T^{(h)}\bigr).
```

$t$ 是原 token 索引，$h$ 是 head 索引，$x_t^{(h)}\in\mathbb{R}^{D/H}$ 是第 $h$ 个通道块，$s^{(h)}\in\mathbb{R}^{TD/H}$ 是混合后的 token，$\Vert$ 表示拼接。均分要求 $D$ 可按 $H$ 分割，本文配置满足该条件。

**直觉理解**：假设有两个示意 token $x_1=[a,b]$、$x_2=[c,d]$，每个分两头，混合后就是 $[a,c]$ 与 $[b,d]$。这只是坐标重排；真正的非线性交互由接下来的 FFN 学习，不能说重排自身完成了可学习的乘性交叉。

**与 attention 的差别**：作者认为异构特征空间的内积相似度不易学好，计算 attention 又引入额外 FLOPs、显存和 IO。这里的 head 是直接切分通道，不是多头注意力中的独立可学习投影。该解释是论文设计动机及本场景实验证据，不是对所有推荐任务中 attention 的普遍否定。

**模块三：Per-token FFN**

- **功能**：每个 token 使用自己的参数学习不同子空间，减少共享变换带来的强势特征干扰。
- **输入**：混合与归一化后的 $s_t\in\mathbb{R}^{D}$。
- **输出**：$v_t\in\mathbb{R}^{D}$，之后进行残差相加和 LN。
- **关键公式**：

```math
v_t=\bigl[\operatorname{GELU}(s_tW_{t,1}+b_{t,1})\bigr]W_{t,2}+b_{t,2},
\qquad
W_{t,1}\in\mathbb{R}^{D\times kD},\quad W_{t,2}\in\mathbb{R}^{kD\times D}.
```

$W_{t,1},W_{t,2}$ 是第 $t$ 个 token 专属的两层权重，$b_{t,1}\in\mathbb{R}^{kD}$、$b_{t,2}\in\mathbb{R}^{D}$ 是偏置，$k$ 是 FFN 扩展比例，GELU 是非线性激活。不同层亦有不同参数，公式省略层索引。

**直觉理解**：不是让所有输入都经过同一位“专家”，而是让不同混合子空间拥有不同变换路径。由于 token mixing 已改变坐标组织，后续 FFN 对应的是混合后的子空间，不一定永久对应某一原始语义组。

**参数与计算的关系**：在固定 $T,D,k$ 时，共享 FFN 和独立 FFN 都要计算 $T$ 个 token，所以主要算术量相同；独立 FFN 的参数约为共享版的 $T$ 倍。所谓“参数增加但计算不变”仅对这一共享/独立比较成立，并不意味着扩大宽度、深度后 FLOPs 不增加，也不意味着内存成本不增加。

**与 MMoE 的差别**：MMoE 多个专家通常看同一个输入；PFFN 同时拆分输入与参数，每个 FFN 看不同 token。不要把这种固定 token 专属变换与多任务门控专家混为一谈。

**模块四：Sparse-MoE 与 ReLU 动态路由**

- **功能**：将每个 token 的普通 FFN 扩展成多专家集合，只激活部分专家提高参数容量与推理 ROI。
- **输入**：token $s_i$ 和其专属专家集合 $e_{i,j}$。
- **输出**：门控加权的专家输出 $v_i$，维度与原 token 保持一致。
- **关键公式**：

```math
G_{i,j}=\operatorname{ReLU}\bigl(h(s_i)_j\bigr),
\qquad
v_i=\sum_{j=1}^{N_e}G_{i,j}\,e_{i,j}(s_i).
```

$i$ 是 token 索引，$j$ 是专家索引，$N_e$ 是每个 token 的专家数，$h(s_i)_j$ 是 router 的第 $j$ 个输出，$G_{i,j}$ 是非负门控权重，$e_{i,j}$ 是该 token 的第 $j$ 个专家。原文门控公式省略了取第 $j$ 个分量的记号，这里补齐以免把向量误写成标量。

**直觉理解**：Top-k 强制所有 token 用相同数量的专家，ReLU 允许不同 token 激活不同数量的专家。它不做 softmax 归一化，门控和并不固定为 1；哪些 token 需要更多专家由训练学习，而不是显式给定“信息量分数”。

**DTSI-MoE**：同时训练 $h_{\mathrm{train}}$ 和 $h_{\mathrm{infer}}$ 两个 router，稀疏正则仅施加在推理 router 上；线上只用 $h_{\mathrm{infer}}$。直觉是训练时让专家获得更多更新，推理时控制激活预算。两个分支的具体联合损失、输出融合或对齐方式没有展开，不能自行补成蒸馏方案；“稠密训练”也不等于原文证明每一步所有专家都被激活。

### 2.3 Training Strategy (训练策略)

**Loss Function**：原文明确给出的目标是任务损失加门控稀疏正则：

```math
\mathcal{L}=\mathcal{L}_{\mathrm{task}}+\lambda\mathcal{L}_{\mathrm{reg}},
\qquad
\mathcal{L}_{\mathrm{reg}}=\sum_{i=1}^{N_t}\sum_{j=1}^{N_e}G_{i,j}.
```

$\mathcal{L}_{\mathrm{task}}$ 是排序任务损失，$N_t$ 是 token 数，即前文 $T$；$N_e$ 是每个 token 的专家数；$\lambda$ 是自适应稀疏惩罚系数；$G_{i,j}$ 是 ReLU 门控。原文没有给出 task loss 的具体表达式、任务权重、$\lambda$ 更新规则和 batch 归一化方式。

**直觉理解**：ReLU 已使门控非负，因此门控和相当于对门控强度的 $\ell_1$ 惩罚，鼓励路由稀疏；$\lambda$ 用来调控平均激活预算。它不是直接优化离散的非零专家个数，最终激活比例需要实测。

**训练技巧与系统**：采用数百张 GPU 的混合分布式训练，sparse embedding 部分异步更新，dense 部分同步更新；dense 使用 RMSProp，学习率 0.01；sparse 使用 Adagrad。优化器超参数在各模型间保持一致。完整调度、训练步数、数据增强、负采样、预训练、梯度裁剪和具体 GPU 型号原文未报告。输入来自真实在线日志，不应擅自描述为 sampled-softmax 或序列生成训练。

**Scaling 方向与成本**：可沿 token 数 $T$、隐藏宽度 $D$、层数 $L$、专家数 $E$ 扩展。忽略 embedding、投影、预测头、偏置和 LN，稠密 FFN 主体的近似成本为：

```math
\#\mathrm{Param}\approx 2kLTD^2,
\qquad
\mathrm{FLOPs}_{\mathrm{forward/sample}}\approx 4kLTD^2.
```

$k$ 是 FFN 扩展比例；FLOPs 按乘法和加法各记一次。上述是单样本前向近似量，不能直接与表 1 的 batch=512 训练 FLOPs 等同。MoE 的激活参数比例为 $s=\#\mathrm{ActivatedParam}/\#\mathrm{TotalParam}$，稀疏激活降低主要专家计算，但 router、调度、通信和内存开销不一定同比下降。

原文 100M 配置为 $(D,T,L)=(768,16,2)$，1B 配置为 $(1536,32,2)$。宽度加倍、token 加倍且层数不变，主体近似参数量增加 8 倍，属于按公式的阅读者计算；实际表中的 107M→1.1B 不严格等于 8 倍，$k$ 和其他参数组成没有完整公开，不能反推精确模型配置。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：抖音在线日志与用户反馈，超过 300 个数值、ID、交叉和序列特征，涉及数十亿用户 ID 与数亿视频 ID。原文称每天覆盖万亿级记录，实验使用两周数据；未给去重口径、最终训练样本数、训练/验证/测试切分和标签分布，不把“万亿级”当成公开可复现的数据集规模。

**评价指标**：Finish AUC/UAUC 衡量完整观看任务，Skip AUC/UAUC 衡量短时间划走任务，均越高越好；UAUC 是用户级 AUC，但用户加权与无效用户过滤方式未报告。作者称 0.0001 的 AUC 增加可视为可靠改善，但未提供相应统计检验细节。效率指标包括不含 sparse embedding 的 Dense-Param、batch=512 的训练 FLOPs、MFU 与线上时延。

**主要 Baselines**：DLRM-MLP、DCNv2、RDCN、MoE、AutoInt、DHEN、HiFormer、Wukong。虽然表题写约 100M，实际部分方法只有 19–48M，且 FLOPs 也不统一。相同数据和优化器有利于比较，但不能把整张表描述为严格等参数、等计算预算。

### 3.2 Main Results (主实验结果)

**表 1：离线效果与效率**

基线 DLRM-MLP 的绝对指标分别为 Finish AUC 0.8554、Finish UAUC 0.8270、Skip AUC 0.8124、Skip UAUC 0.7294，参数 8.7M，FLOPs/Batch 52G。下表的百分数全部为原文相对该基线报告的增益记号，并不代表绝对 AUC。

| 模型 | Finish AUC 增益 | Finish UAUC 增益 | Skip AUC 增益 | Skip UAUC 增益 | Dense 参数 | FLOPs/Batch |
|---|---:|---:|---:|---:|---:|---:|
| DLRM-MLP-100M | +0.15% | 未报告 | +0.15% | 未报告 | 95M | 185G |
| DCNv2 | +0.13% | +0.13% | +0.15% | +0.26% | 22M | 170G |
| RDCN | +0.09% | +0.12% | +0.10% | +0.22% | 22.6M | 172G |
| MoE | +0.09% | +0.12% | +0.08% | +0.21% | 47.6M | 158G |
| AutoInt | +0.10% | +0.14% | +0.12% | +0.23% | 19.2M | 307G |
| DHEN | +0.18% | +0.26% | +0.36% | +0.52% | 22M | 158G |
| HiFormer | +0.48% | 未报告 | 未报告 | 未报告 | 116M | 326G |
| Wukong | +0.29% | +0.29% | +0.49% | +0.65% | 122M | 442G |
| RankMixer-100M | **+0.64%** | **+0.72%** | **+0.86%** | **+1.33%** | 107M | 233G |
| RankMixer-1B | **+0.95%** | **+1.22%** | **+1.25%** | **+1.82%** | 1.1B | 2.1T |

在接近参数规模的方法中，100M RankMixer 的 Finish AUC 增益数值比 HiFormer 高 0.16 个百分数单位，比 Wukong 高 0.35 个百分数单位。由于原文提升定义不明确，这些不是已确认的绝对 AUC 百分点差，也不将“增益比值”冒充 AUC 的相对提升。

效率方面，RankMixer-100M 相对 HiFormer 的 FLOPs 降低约 28.5%，相对 Wukong 降低约 47.3%，均为阅读者按 `(baseline FLOPs - RankMixer FLOPs) / baseline FLOPs × 100%` 计算。它并不是所有方法中 FLOPs 最低的模型，而是在较大容量下取得较好的效果与计算折中。

1B 比 100M 四项增益都更高，但 FLOPs 从 233G 升至约 2.1T；这证明扩大容量有效，不代表“扩到 1B 无计算成本”。线上成本是否可控要看后面的硬件利用率与精度优化。

**Figure 2：Scaling 曲线**

![Figure 2：Finish AUC 增益与 dense 参数量、FLOPs 的关系，横轴为对数坐标](https://arxiv.org/html/2507.15551v3/img/scaling_law.png)

RankMixer 在参数横轴与 FLOPs 横轴上都保持较强效果；Wukong 的参数扩展效果尚可，但计算增长更快。作者称深度、宽度、token 数不同扩展路径在相同参数规模下效果接近，宽模型的大 GEMM 更有利于 MFU，因此最终采用两层较宽配置。

证据边界：图展示的是有限范围内的经验趋势，没有提供幂律拟合方程、指数、置信区间或完整路径消融。不能把“steep scaling law”解读为已经给出可外推至任意规模的严格定律。

**Figure 3：Sparse-MoE 的容量与激活比例**

![Figure 3：激活参数比例从 1 降至 1/8 时不同 RankMixer 变体的 AUC](https://arxiv.org/html/2507.15551v3/img/MoE.png)

横轴所谓 sparsity 实际是激活比例 $1,1/2,1/4,1/8$，越往右激活越少。DTSI+ReLU 曲线接近 1B dense 参考线；vanilla SMoE 随激活减少明显退化，加入 balance loss 能缓解但仍不如联合策略。

按图目测，1B dense 参考约 0.8645；1/8 激活的 DTSI+ReLU 约 0.8643，vanilla SMoE 约 0.8615，balance-loss 版本约 0.8620。这些只是图像近似读数，不是原文数值表。100M 参考线约 0.8614，与表 1 的基线及增益不形成唯一一致的换算，实验口径差异未说明，不能跨表反推结果。

正文报告吞吐提升约 50%，但未公开对应硬件、batch、延迟分位数和稀疏路由成本。10B 部署是后续扩展方向，不是已经完成的实验。

**Figure 4：Token 间路由预算的差异**

![Figure 4：两层模型不同 token 的专家激活比例随训练演化](https://arxiv.org/html/2507.15551v3/expert_balance.png)

不同 token 曲线收敛到不同激活水平，支持“路由预算不应固定为相同 Top-k”这一设计。图直接展示的是 token 层面的激活比例，不是每位专家的负载直方图，不能单凭此图确认所有专家都均衡训练或完全消除 dying experts。

**表 6：稠密 1B 线上部署成本**

| 指标 | OnlineBase-16M | RankMixer-1B |
|---|---:|---:|
| 参数量 | 15.8M | 1.1B |
| FLOPs | 107G | 2106G |
| FLOPs/Param，G/M | 6.8 | 1.9 |
| MFU | 4.47% | 44.57% |
| 推理精度 | FP32 | FP16 |
| 时延 | 14.5ms | 14.3ms |

论文给出的解释式为：

```math
\mathrm{Latency}\approx\frac{\#\mathrm{Param}\times\mathrm{FLOPs/Param}}{\mathrm{MFU}\times\mathrm{TheoreticalHardwareFLOPs}}.
```

分子是工作负载浮点运算量，分母是有效运算速率。参数增长约 70 倍，被 FLOPs/Param 降低约 3.6 倍、MFU 提升约 10 倍、FP16 对应的理论算力提升约 2 倍共同抵消。大的 GEMM、并行 per-token FFN 融合和减少 IO/调度开销，是作者描述的利用率来源。

该式是计算侧的解释模型，不是端到端生产时延的完整理论。实际还受 embedding 查询、batching、通信、排队与尾延迟影响。FP16 的 2 倍也是该论文硬件条件下的描述，不能推广为所有 GPU 的固定倍率。

表 6 的原文 Change 列写 FLOPs 增加 20.7 倍，但按显示值 $2106/107$ 计算约 19.68 倍，存在表内不一致；本笔记保留原始数值并标明差异。参数按显示值约 69.62 倍，MFU 约 9.97 倍，整体仍支持“显著扩参但观测时延基本持平”。

**表 4：八个月长期 A/B 观察，抖音与抖音极速版**

以下均是相对线上旧基线的业务提升；作者称结果具有统计显著性且截至 2025-07-24 仍未收敛，未公开置信区间及完整分流设计。

| 平台与人群 | 活跃天数 | 使用时长 | 点赞 | 完播 | 评论 |
|---|---:|---:|---:|---:|---:|
| 抖音整体 | +0.2908% | +1.0836% | +2.3852% | +1.9874% | +0.7886% |
| 抖音低活跃 | +1.7412% | +3.6434% | +8.1641% | +4.5393% | +2.9368% |
| 抖音中活跃 | +0.7081% | +1.5269% | +2.5823% | +2.5062% | +1.2266% |
| 抖音高活跃 | +0.1445% | +0.6259% | +1.8280% | +1.4939% | +0.4151% |
| 极速版整体 | +0.1968% | +0.9869% | +1.1318% | +2.0744% | +1.1338% |
| 极速版低活跃 | +0.5389% | +2.1831% | +4.4486% | +3.3958% | +0.9595% |
| 极速版中活跃 | +0.4235% | +1.9011% | +1.7491% | +2.6568% | +0.6782% |
| 极速版高活跃 | +0.0929% | +1.1356% | +1.8212% | +1.7683% | +2.3683% |

Active Days 是实验期间人均活跃天数，不是直接报告 DAU 增长。抖音低活跃用户多个指标相对提升更大，但由于各人群基数不同，不能直接推出其绝对贡献最大，也不能仅据此证明冷启动因果机制。

**表 5：广告场景**：AUC 增益 +0.73%，ADVV（Advertiser Value，广告主价值）+3.90%。这是第二个场景的泛化证据，不是 CTR +3.90%，也不是已经报告的所有广告收入指标。

### 3.3 Ablation Study (消融实验)

**表 2：RankMixer-100M 组件消融**

| 修改 | 原文 ΔAUC |
|---|---:|
| 去除残差连接 | -0.07% |
| 去除 multi-head token mixing | -0.50% |
| 去除 layer normalization | -0.05% |
| 将 per-token FFN 换成共享 FFN | -0.31% |

最明显的下降来自移除 token mixing，说明在独立 FFN 前交换跨 token 信息非常重要；独立参数 FFN 也有较大贡献。残差与归一化更偏向训练稳定性。以上是分别修改的结果，不能简单相加，也不能据此计算模块对总提升的百分比贡献。共享 FFN 消融还改变参数容量，缺少等参数控制，因此不能把全部下降都归因于“抑制特征支配”。

**表 3：Token 到 FFN 的路由方式**

| 替代策略 | 原文 ΔAUC | ΔParams | ΔFLOPs |
|---|---:|---:|---:|
| All-Concat-MLP | -0.18% | 0.0% | 0.0% |
| All-Share | -0.25% | 0.0% | 0.0% |
| Self-Attention | -0.03% | +16% | +71.8% |

All-Concat-MLP 先拼接所有 token 经大 MLP 再拆分；All-Share 让每个独立 FFN 看同一个完整输入；Self-Attention 用注意力交流 token。前两者表明保留输入子空间结构有价值；attention 版本效果略差且计算增加明显，这是本实验支持无参数混合的最直接对照。

MoE 的 Figure 3 另提供 vanilla、balance loss、DTSI+ReLU 的比较，但没有完整展开 DTSI 单独、ReLU 单独、不同专家数及训练预算控制的数值表，因此对两者各自贡献的归因仍有限。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**最重要的贡献是 hardware-aware scaling，而不只是换一个交叉算子。** 论文把模型质量、参数容量、FLOPs 和 MFU 放在同一工程目标下讨论。对工业排序而言，“参数更大但硬件更擅长计算”可能比“参数更少但全是小算子”更经济，线上时延与长期业务结果为这一思路提供了实际证据。

**固定混合与可学习变换分工明确。** Token mixing 负责便宜地组织信息，独立 FFN 负责学习非线性交互，避免为每次信息交换都计算 attention 权重。它保留 Transformer 式规则并行结构，却不照搬同质文本 token 的建模假设。

**独立参数是容量设计，不等于稀疏激活。** PFFN 在相同 token 运算数量下增加容量；SMoE 才进一步控制激活容量。区分这两层机制，有助于正确判断 FLOPs、内存与推理开销。

**训练与推理可以采用不同路由预算。** DTSI 提醒我们，稀疏推理省算力并不自动保证专家被训练充分。对超大参数模型，应同时关注推理 ROI 和专家梯度覆盖，而不是只看路由器负载均衡损失。

**有长期线上证据，但要尊重适用范围。** 抖音/极速版及广告收益说明统一骨干具有迁移潜力；当前实证主要是字节内部排序场景，不能据此保证在公开小数据集或其他硬件上同样获益。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确指出的局限**：普通 Sparse-MoE 的固定 Top-k 不适应不同 token 的需求，专家数增长导致部分专家训练不足和路由不均衡；提出 DTSI 与 ReLU 作为解决方案。论文没有独立 limitations 章节，以下是阅读者基于证据提出的分析，不是作者已经证实的结论。

- **复现信息不足**：数据不公开，缺少切分、任务损失、语义分组规则、完整模型配置、路由训练细节和硬件环境。可在开放数据上给出最小实现，并公开 $T,D,L,k,E$、训练步数和激活统计。
- **主表公平性有限**：参数与 FLOPs 没有统一，若要证明结构优越性，应分别补充等参数、等训练 FLOPs、等实测推理时延的比较，而不是只依赖一个混合预算表。
- **PFFN 的机制尚未被单独隔离**：共享 FFN 与独立 FFN 不等参数，建议通过加宽共享 FFN、缩窄独立 FFN等方式建立控制组，再观察长尾字段收益与表示多样性。
- **分组依赖领域知识**：固定语义分组可能影响 token mixing 的有效性。可比较随机分组、按字段分组、按语义分组和可学习分组，并测量重要字段是否被切片打断。
- **Scaling 不是完整定律**：建议提供参数/数据/训练计算三轴实验、拟合指数和置信区间，并验证更大规模是否持续改善；不能用有限曲线直接预测 10B 的 ROI。
- **MoE 仍有内存与系统代价**：1/8 激活不减少总参数存储，动态专家数也可能导致不规则调度。应报告峰值显存、路由/通信耗时、专家梯度覆盖、每专家负载、QPS 和 P99 时延，而不只报平均 AUC 与吞吐提升。
- **Dense training 的成本需纳入总账**：若为避免 under-training 增加训练专家计算，推理节省可能以更高训练成本换取。应分别报告训练成本、推理成本和整个更新周期的总 ROI。
- **收益来源尚未完全分离**：线上扩参、结构变化、FFN 融合与 FP16 同时发生。建议补充同精度对比、单项工程优化消融和相同服务预算下的效果，以隔离算法与系统贡献。
- **指标存在表内与跨图不一致**：FLOPs 倍率与显示值不符，Figure 3 AUC 与表 1 增益口径不明确。应提供绝对 AUC、明确百分数定义以及统一工作负载口径；当前笔记不擅自修正原始实验结论。
- **低活跃收益需要因果分析**：相对增幅高可能受基数影响。可分人群报告绝对提升、样本量和置信区间，并单独验证低频特征覆盖是否为主要机制。

**一句话结论**：RankMixer 的价值在于用适合 GPU 的统一特征交互骨干，把“更多参数”转化为“可负担的更强排序能力”；最可靠的证据是 1B 稠密模型的实际部署，Sparse-MoE 与更大规模则是有实验支持但细节尚不充分的进一步扩展路线。
