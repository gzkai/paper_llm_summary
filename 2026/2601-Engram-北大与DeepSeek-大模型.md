# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

> **Authors**: Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, Kezhao Huang, Xingkai Yu, Chengqi Deng, Shangyan Zhou, Chenggang Zhao, Zhewen Hao, Yukun Li, Han Zhang, Zhengyan Zhang, Yixuan Wei, M.Y Xu, Huishuai Zhang, Dongyan Zhao, Wenfeng Liang。前两位为共同第一作者；作者拼写采用主源码，abs 页面将 Yixuan Wei 写作 Yixu Wei。
> **Affiliation**: 北京大学（Peking University）与 DeepSeek-AI。第一作者 Xin Cheng 同时隶属两者。
> **Venue**: arXiv preprint；本版本未提供可核实的正式发表会议或期刊。
> **Links**: [arXiv v2](https://arxiv.org/abs/2601.07372v2) | [Code](https://github.com/deepseek-ai/Engram)
> **发表日期依据**: 首次提交 2026-01-12，因此文件归入 2026/2601；本笔记阅读最新版 v2，修订日期 2026-07-12。
> **正文来源**: `/data/workspace/arxiv_papers/src/2601.07372/extracted/main.tex` 及其引用的 `commands.tex`、`sections/*.tex`、`tabs/appendix_detailed_arch.tex`。源码下载自未指定版本的 src 入口，与当前 abs/HTML 的 v2 元数据和图注一致；未降级到论文 PDF。
> **图片来源**: https://arxiv.org/html/2601.07372 ，其中实际图片路径指向 `2601.07372v2/`。Figure 4 使用 img 的 src，其余主要图使用 object 的 data 属性；下文引用地址均经 HTTP 200 与图像类型核实。
> **完整性**: 已完整读取摘要、引言、方法、缩放实验、大规模预训练、长上下文、机制分析、消融、系统实验、相关工作、结论及全部文字/表格附录。附录 B 主要为训练曲线，图片链接已核实；未逐点数字化曲线，不将图中未列出的值写为精确数值。图片链接可用，SVG 的展示取决于 Markdown 阅读器支持。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：MoE 可以用稀疏专家增加容量，但依然让 Transformer 用多层神经计算去重建常见实体、固定短语等局部模式。作者认为，这些重复的静态模式更适合由便宜的查表完成，把计算深度留给上下文推理。

**Method（方法）**：Engram 把规范化后的后缀 N-gram 映射到多头哈希 embedding 表，再通过当前隐藏状态控制的门控，把查到的表示注入中间层。与直接在输入层平均融合 N-gram embedding 的 OverEncoding 相比，它更强调上下文适配、中间层注入及通信与计算重叠。

**Results（效果）**：在总参数同为 26.7B、每 token 激活参数同为 3.8B、训练同为 262B tokens 的比较中，Engram-27B 相比 MoE-27B 的 BBH 提升 5.0 个百分点、ARC-Challenge 提升 3.7 个百分点、HumanEval 提升 3.0 个百分点，验证 loss 从 1.634 降到 1.622。

**核心发现**：在考察的两个计算预算下，把约 20%–25% 的非激活稀疏参数预算分给记忆，比全给 MoE 更好；32k 长上下文的 Multi-Query NIAH 从 84.2 提升到 97.0。其机制解释是早层更快形成可用表示，但这不是“严格证明增加了真实网络层数”。

**一句话判断**：这篇工作的重点不是重新发明 N-gram，而是证明“条件计算 + 条件记忆”可以成为更有效的稀疏容量分工，并给出与硬件存储层级相容的实现路径。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入 token 序列 → 仅在记忆分支做 tokenizer 规范化 → 提取当前位置结尾的 2/3-gram → 多头确定性哈希查表 → 拼接记忆表示 → 隐藏状态驱动的门控 → 深度可分离因果卷积 → 加入残差流 → 标准 Attention 和 MoE → 下一个 token 预测。

![Figure 1：Engram 整体架构，确定性局部查表与动态门控结合](https://arxiv.org/html/2601.07372v2/engram_arch.svg)

**数据形式与默认大模型配置**：输入为 $X=(x_1,\ldots,x_T)$，第 $\ell$ 层隐藏表示为 $\mathbf H^{(\ell)}\in\mathbb R^{T\times d}$。主实验使用 30 层、$d=2560$、32 个 MLA attention heads，以及扩张率为 4 的 mHC 多分支残差结构。Engram 放在第 2 与第 15 层，最大 N-gram 阶数为 3，每个阶数使用 8 个哈希头，拼接记忆维度 $d_{\mathrm{mem}}=1280$。

**特别澄清**：Engram-27B 指整个模型约 27B 参数，其中 Engram 表仅为 5.7B 参数；Engram-40B 整体为 39.5B，其中记忆表为 18.5B。它不是一个 27B 参数的独立记忆模块。

**不是 RAG**：查到的是训练中学习的参数向量，不是外部文档，也没有语义近邻检索。地址由局部 token ID 决定，门控才由隐藏状态决定。所谓“静态”指推理时表内容与索引规则固定，不代表训练时 embedding 不更新。

### 2.2 Core Modules (核心模块详解)

**模块一：Tokenizer Compression（词表规范化）**

- **功能**：减少相同或近似文本形式占用重复记忆容量的问题。它只改变记忆索引，不替换主干原始 tokenizer，也不改标准输入 embedding 和输出头。
- **输入**：原始 token ID $x_t\in V$。
- **输出**：规范 ID $x'_t\in V'$，以及结束于位置 $t$ 的局部键 $g_{t,n}$。

```math
\mathcal P:V\to V',\qquad x'_t=\mathcal P(x_t),
\qquad g_{t,n}=(x'_{t-n+1},\ldots,x'_t).
```

$\mathcal P$ 是提前计算的满射；$V$ 与 $V'$ 分别为原词表和规范词表；$t$ 为序列位置；$n$ 为 N-gram 阶数。规则包含 NFKC、转小写等文本规范化，源码还展示空白和重音字符等合并案例。附录 C 的整体压缩率为 **23.43%**。

**直觉理解**：记忆分支不必为 `Apple` 与带空格的小写变体各存一份完全独立的表示。但是归并可能消除大小写或格式差异，需要主干保留原 token 信息并通过门控避免误用。

**模块二：Multi-Head Hashing（多头哈希稀疏检索）**

- **功能**：避免显式枚举规模为组合爆炸的全部 N-gram；通过多组不同哈希减少单一碰撞的影响。
- **输入**：局部键 $g_{t,n}$。
- **输出**：每头检索向量 $\mathbf e_{t,n,k}$，拼接成 $\mathbf e_t\in\mathbb R^{d_{\mathrm{mem}}}$。

```math
z_{t,n,k}=\phi_{n,k}(g_{t,n}),\qquad
\mathbf e_{t,n,k}=\mathbf E_{n,k}[z_{t,n,k}],
\qquad
\mathbf e_t=\mathop{\Vert}_{n=2}^{N}\mathop{\Vert}_{k=1}^{K}\mathbf e_{t,n,k}.
```

$\phi_{n,k}$ 为第 $n$ 阶、第 $k$ 头的确定性哈希，采用轻量 multiplicative-XOR 实现；$z_{t,n,k}$ 为表索引；$\mathbf E_{n,k}$ 为对应 embedding 表；表大小 $M_{n,k}$ 取质数；$\Vert$ 为拼接；$N$ 为最大阶数；$K$ 为每阶头数。

主实验 $N=3,K=8$，因此每个位置、每个 Engram 层访问 $(3-1)\times8=16$ 个表行。这是由配置推算的访问数量。原文给出整体拼接维度 1280，但未在正文逐项列出每头向量维度，不把推算值当作原文明示。

**直觉理解**：一个短语不需要一个独占槽位，它由多张表中的向量组合表示。单头撞车不意味着所有头同时撞车，但哈希碰撞没有被完全消除。

**复杂度边界**：这里的 $O(1)$ 是在固定 N-gram 阶数、头数和向量维度下，每 token 访问数量不随表总容量增长；不意味着零 FLOPs、零带宽，或相对于 $N,K,d_{\mathrm{mem}}$ 也恒定。

**模块三：Context-aware Gating（上下文门控）**

- **功能**：让局部查到的静态先验根据当前语境被采纳或抑制，缓解多义性与哈希噪声。
- **输入**：当前隐藏向量 $\mathbf h_t\in\mathbb R^d$ 与记忆向量 $\mathbf e_t$。
- **输出**：门控后的值向量 $\tilde{\mathbf v}_t\in\mathbb R^d$。

```math
\mathbf k_t=\mathbf W_K\mathbf e_t,\qquad
\mathbf v_t=\mathbf W_V\mathbf e_t,
\qquad
\alpha_t=\sigma\left(
\frac{\operatorname{RMSNorm}(\mathbf h_t)^\top
\operatorname{RMSNorm}(\mathbf k_t)}{\sqrt d}
\right),
\qquad
\tilde{\mathbf v}_t=\alpha_t\mathbf v_t.
```

$\mathbf W_K,\mathbf W_V$ 为可学习投影，分别产生 key 和 value；$\sigma$ 是 sigmoid；$\alpha_t\in(0,1)$ 是位置级标量门；RMSNorm 用于梯度稳定；$\sqrt d$ 为尺度归一化。按映射关系，两投影将记忆维度映射到隐藏维度。

**直觉理解**：哈希只负责“这个短语可能对应什么”；隐藏状态负责“在当前上下文里要不要采用”。它不是对所有记忆行做 attention，也没有通过 query 再选索引，而是控制已确定检索结果的注入强度。

**模块四：轻量因果卷积与残差注入**

- **功能**：补充局部组合和非线性，并在保留门控表示的同时扩展感受野。
- **输入**：整个序列门控值 $\tilde{\mathbf V}\in\mathbb R^{T\times d}$。
- **输出**：同形状残差增量 $\mathbf Y$。

```math
\mathbf Y=
\operatorname{SiLU}\left(
\operatorname{Conv1D}(\operatorname{RMSNorm}(\tilde{\mathbf V}))
\right)+\tilde{\mathbf V},
\qquad
\mathbf H^{(\ell)}\leftarrow\mathbf H^{(\ell)}+\mathbf Y.
```

Conv1D 为 depthwise causal convolution（逐通道因果卷积），核宽 $w=4$，膨胀率 $\delta$ 等于最大 N-gram 阶数，主实验为 3；SiLU 为激活函数；$\ell$ 为注入层。残差之后继续正常 Attention 与 MoE。

**直觉理解**：不是只把当前短语的 embedding 生硬加进去，而是再用很小的局部算子处理记忆序列。消融显示卷积有帮助，但不是收益最大的模块。

**模块五：多分支适配**

- **功能**：让 mHC 的不同残差分支对同一记忆形成不同采用程度，同时共享大表与 value 投影。
- **输入**：分支 $m$ 的状态 $\mathbf h_t^{(m)}$ 与共享 $\mathbf e_t$。
- **输出**：分支特异的注入向量 $\mathbf u_t^{(m)}$。

```math
\alpha_t^{(m)}=\sigma\left(
\frac{\operatorname{RMSNorm}(\mathbf h_t^{(m)})^\top
\operatorname{RMSNorm}(\mathbf W_K^{(m)}\mathbf e_t)}{\sqrt d}
\right),
\qquad
\mathbf u_t^{(m)}=\alpha_t^{(m)}\mathbf W_V\mathbf e_t.
```

$m\in\{1,\ldots,M\}$ 为分支编号，默认 $M=4$；各分支具有独立 key 投影 $\mathbf W_K^{(m)}$，共享 value 投影 $\mathbf W_V$ 和记忆表。注意 $M$ 在这里表示分支数，不同于其他章节中的表槽位数。

**直觉理解**：同一块记忆可被不同语义通道以不同力度使用，不需要把容量最大的表复制四份。一个 value 与四个 key 投影可以融合成一次 FP8 dense matmul。

**模块六：存储与计算解耦**

![Figure 2：训练时跨 GPU 表分片，推理时 CPU 预取与前层计算重叠](https://arxiv.org/html/2601.07372v2/Engram_system.svg)

训练时将大表跨 GPU 分片，用 All-to-All 在前向取激活行、反向分发梯度。推理时，因为索引只依赖已知 token，可以从 host DRAM 异步预取，再用前面 Transformer 层的计算掩盖 PCIe 传输。

这里存在真实的模型与系统权衡：越早注入越能省掉底层静态模式重建，但给预取留下的时间更短；越晚注入越容易隐藏通信，却可能错过最有价值的早层干预。因此“第 2 层”不是普适硬件常数。

作者还提出利用 Zipf 访问频率构建 HBM/DRAM/NVMe 多级缓存。**已测的是全表 host DRAM offload；完整三级缓存和 NVMe 长尾访问没有在本文中给出实测结果。**

### 2.3 Training Strategy (训练策略)

**Loss Function**：论文以自回归预训练和语言建模 loss 为主要优化/评价框架，但未单独列出 Engram 专属目标或新的损失公式。下面仅给出便于理解的标准 next-token 训练表达式，并非原文新增公式：

```math
\mathcal L_{\mathrm{LM}}(\theta)
=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
```

$\theta$ 为包括主干、记忆表和门控等在内的可学习参数；$T$ 为所统计的预测位置数；$x_{<t}$ 为历史 token。实际 padding/masking 和批次归约细节原文未逐项报告。原文没有报告用于 Engram 的独立对比损失、检索监督或负采样。

**直觉理解**：哪个 N-gram 表项值得存储什么信息，由下游语言建模梯度学出来；索引规则本身是确定性的，不靠可微语义检索来学习地址。

**训练配置（原文 Table 5 及主实验设置）**：

| 项目 | 配置 |
|---|---|
| 预训练数据 | 262B tokens，所有模型数据课程、顺序和预算相同 |
| 序列长度 / Batch size / Steps | 4096 / 1280 / 50,000 |
| Tokenizer | DeepSeek-V3；正文近似称 128k，附录精确词表大小 129,280 |
| 主干优化器 / 基础学习率 | Muon / $4\times10^{-4}$ |
| 学习率日程 / 常规权重衰减 | Step Decay / 0.1 |
| Engram embedding 优化器 | Adam |
| Engram embedding 学习率 / 权重衰减 | 基础学习率的 5 倍 / 0 |
| Engram 维度 / 哈希头 / 阶数 | 1280 / 8 / [2,3] |
| Engram 注入层 | [2,15] |
| 27B / 40B Engram vocab size | 2,262,400 / 7,239,680（采用附录字段名，不将其混同为原 tokenizer 词表） |
| MoE 路由 | 2 共享专家，top-6 激活；Loss Free 负载均衡 |

**初始化注意**：作者将卷积参数置零，并称其目的是在训练开始保留 identity mapping。单看正文写出的 $\mathbf Y=\operatorname{SiLU}(\operatorname{Conv1D}(\cdot))+\tilde{\mathbf V}$，卷积为零仍留下 $\tilde{\mathbf V}$；因此“整个 Engram 增量严格为零”不能由这条公式和卷积置零单独推出。是否还有投影或融合处初始化控制需核实实现，本笔记不补造细节。

**长上下文扩展**：预训练后统一用 YaRN 扩展到 32,768 tokens，训练 5,000 steps、30B 高质量长上下文 tokens。超参数 $s=10,\alpha=1,\beta=32,f=0.707$。这些 $\alpha,\beta$ 为 YaRN 配置，不是 Engram 门控标量。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集与规模**：主预训练语料为 262B tokens，未详细公开混合比例、全部来源、去重和污染检查方法。语言建模在 The Pile 测试集及与训练分布一致的 validation set 上评估。Few-NERD 用于命名实体末 token 的表示机制分析，而不是主要训练语料。

**评价指标**：language modeling loss 和 perplexity 越低越好；Acc. 是准确率，EM 是完全匹配率，F1 用于 DROP，Pass@1 用于代码生成，这些越高越好。下表任务分数按原文以百分数呈现，两个分数直接相减称“百分点”，不是相对百分比。

**主要基线与公平性**：Dense-4B、MoE-27B、Engram-27B、Engram-40B。MoE 与 Engram-27B 的总参数、激活参数、训练 token 预算与数据顺序对齐；Engram-40B 仅计算/数据预算对齐，总参数更多，不能当作 iso-parameter 结果。主干统一采用 MLA + mHC，不是标准单残差流 Transformer。

| 模型 | 总参数 | 每 token 激活参数（不含 token embedding） | 路由专家 | Engram 参数 |
|---|---:|---:|---:|---:|
| Dense-4B | 4.1B | 3.8B | 无 | 无 |
| MoE-27B | 26.7B | 3.8B | 72，top-6 | 无 |
| Engram-27B | 26.7B | 3.8B | 55，top-6 | 5.7B |
| Engram-40B | 39.5B | 3.8B | 55，top-6 | 18.5B |

所有稀疏模型另有 2 个共享专家。激活参数对齐是本文 iso-FLOPs 设计的重要基础，但不等同于系统训练 wall-clock、网络流量或内存成本完全相同。

### 3.2 Main Results (主实验结果)

**一、稀疏预算分配：为什么不是全投给 MoE？（Figure 3）**

```math
P_{\mathrm{sparse}}=P_{\mathrm{tot}}-P_{\mathrm{act}},
\qquad
P_{\mathrm{MoE}}^{(\mathrm{sparse})}=\rho P_{\mathrm{sparse}},
\qquad
P_{\mathrm{Engram}}=(1-\rho)P_{\mathrm{sparse}}.
```

$P_{\mathrm{tot}}$ 为总可训练参数，这一缩放章节明确排除 vocabulary embedding 和 LM head；$P_{\mathrm{act}}$ 为每 token 激活参数；$P_{\mathrm{sparse}}$ 是非激活容量预算；$\rho$ 是分给 MoE 的比例。因此 $\rho=1$ 为纯 MoE，$\rho$ 降低代表增加记忆、减少路由专家。

**直觉理解**：固定活跃计算和总容量，比较“额外专家”与“额外查表容量”谁更值得买。不能将这里的 20%–25% 直接解读为所有参数或每 token FLOPs 的比例。

![Figure 3：固定预算下的 U 型分配曲线，以及单独扩大记忆表的缩放趋势](https://arxiv.org/html/2601.07372v2/scaling_law.svg)

| 缩放设置 | 总参数 | 激活参数 | 训练计算预算 | 纯 MoE 专家总数 |
|---|---:|---:|---:|---:|
| 小预算 | 约 5.7B | 568M | $2\times10^{20}$ FLOPs | 106 |
| 大预算 | 约 9.9B | 993M | $6\times10^{20}$ FLOPs | 99 |

两个设置保持 $P_{\mathrm{tot}}/P_{\mathrm{act}}\approx10$。验证 loss 随 $\rho$ 呈 U 型，最佳位置在 $\rho\approx75\%$–$80\%$。9.9B 设置中，纯 MoE 的 1.7248 降至最优附近的 1.7109，绝对降幅 0.0139；按 $(1.7248-1.7109)/1.7248$ 计算，相对降幅约 **0.81%**（阅读者计算）。

即使 MoE 比例降至约 40%，混合模型仍可达到纯 MoE 的相近性能。反过来，把预算过多分给记忆会降低动态计算容量。因此记忆是补充，不是替代专家。

**单独扩表实验**：固定约 3B 总参数、568M 激活参数的 MoE 主干，训练 100B tokens，将记忆槽位从 $2.58\times10^5$ 扩到 $10^7$，最多额外增加约 13B 参数。Engram 比 OverEncoding 的直接平均融合获得更好的容量收益。论文称趋势为幂律/对数空间线性，但没有给出完整拟合公式、指数、置信区间或渐近饱和上界；“Infinite Memory”是放松容量预算的实验设定，并非无限存储的真实测量。

**二、同参数、同计算的主预训练结果（Table 1）**

| 指标 | Dense-4B | MoE-27B | Engram-27B | Engram-40B | 27B Engram 相比 MoE |
|---|---:|---:|---:|---:|---:|
| Pile loss ↓ | 2.091 | 1.960 | 1.950 | 1.942 | −0.010 |
| Validation loss ↓ | 1.768 | 1.634 | 1.622 | 1.610 | −0.012 |
| MMLU（5-shot） | 48.6 | 57.4 | 60.4 | 60.6 | +3.0 pp |
| MMLU-Redux（5-shot） | 50.7 | 60.6 | 64.0 | 64.5 | +3.4 pp |
| MMLU-Pro（5-shot） | 21.1 | 28.3 | 30.1 | 31.3 | +1.8 pp |
| CMMLU（5-shot） | 47.9 | 57.9 | 61.9 | 63.4 | +4.0 pp |
| C-Eval（5-shot） | 46.9 | 58.0 | 62.7 | 63.3 | +4.7 pp |
| AGIEval（0-shot） | 29.1 | 38.6 | 41.8 | 45.9 | +3.2 pp |
| ARC-Easy（25-shot） | 76.8 | 86.5 | 89.0 | 90.1 | +2.5 pp |
| ARC-Challenge（25-shot） | 59.3 | 70.1 | 73.8 | 76.4 | +3.7 pp |
| TriviaQA（5-shot） | 33.0 | 48.8 | 50.7 | 51.8 | +1.9 pp |
| TriviaQA-ZH（5-shot） | 62.8 | 74.8 | 76.3 | 77.9 | +1.5 pp |
| PopQA（15-shot） | 15.1 | 19.2 | 19.4 | 21.2 | +0.2 pp |
| CCPM（0-shot） | 72.2 | 79.6 | 87.1 | 87.7 | +7.5 pp |
| BBH（3-shot） | 42.8 | 50.9 | 55.9 | 57.5 | +5.0 pp |
| HellaSwag（0-shot） | 64.3 | 71.8 | 72.7 | 73.1 | +0.9 pp |
| PIQA（0-shot） | 63.8 | 71.9 | 73.5 | 76.5 | +1.6 pp |
| WinoGrande（5-shot） | 64.0 | 67.6 | 67.8 | 68.1 | +0.2 pp |
| DROP（1-shot） | 41.6 | 55.7 | 59.0 | 60.7 | +3.3 pp |
| RACE-Middle（5-shot） | 72.4 | 80.9 | 82.8 | 83.3 | +1.9 pp |
| RACE-High（5-shot） | 66.0 | 75.4 | 78.2 | 79.2 | +2.8 pp |
| C3（0-shot） | 57.7 | 60.1 | 63.6 | 61.8 | +3.5 pp |
| HumanEval（0-shot） | 26.8 | 37.8 | 40.8 | 38.4 | +3.0 pp |
| MBPP（3-shot） | 35.4 | 46.6 | 48.2 | 46.2 | +1.6 pp |
| CruxEval-i（0-shot） | 27.6 | 30.7 | 32.2 | 36.2 | +1.5 pp |
| CruxEval-o（0-shot） | 28.7 | 34.1 | 35.0 | 35.3 | +0.9 pp |
| GSM8K（8-shot） | 35.5 | 58.4 | 60.6 | 62.6 | +2.2 pp |
| MGSM（8-shot） | 27.0 | 46.8 | 49.4 | 52.4 | +2.6 pp |
| MATH（4-shot） | 15.2 | 28.3 | 30.7 | 30.6 | +2.4 pp |

所有差值由表中原始数值直接相减，pp 为百分点。相对百分比需另外除以基线，例如 BBH 的相对提升为 $(55.9-50.9)/50.9\approx9.82\%$，而不是“提升 5%”。

**关键解读**：Engram-27B 在 Table 1 所列任务上都优于 MoE-27B，增益既包含知识又包含推理、阅读与数学代码。但提升不均匀，PopQA、WinoGrande 仅 +0.2 pp，不能说所有知识任务都大幅改善。

**原文不一致提醒**：摘要和引言写“MMLU +3.4”，Table 1 的 MMLU 实际为 $60.4-57.4=3.0$ pp；+3.4 对应 MMLU-Redux。这里采用具体结果表及主实验讨论中的 **MMLU +3.0**。

**40B 并不逐任务单调更好**：它的 validation loss 更低，但 HumanEval 为 38.4，低于 27B 的 40.8；MBPP 为 46.2，甚至略低于 MoE 的 46.6；C3 和 MATH 也低于 Engram-27B。作者推测更多容量尚未充分训练，不能视为已排除评估噪声或容量分配问题的证明。

![Figure 8：附录 B 的最后 10k 预训练 benchmark 曲线，辅助查看训练过程而非仅最终点](https://arxiv.org/html/2601.07372v2/benchmark_curve.svg)

**三、32k 长上下文结果（Table 2）**

所有模型长上下文扩展阶段完全相同，差别是初始预训练 checkpoint。46k Engram 与 50k MoE 的预训练 loss 同为 1.63；50k 对 50k 对齐预训练计算；41k 对 50k 是仅 82% 预训练计算预算的早停对照。

| 指标 | MoE 50k | Engram 41k | Engram 46k（iso-loss） | Engram 50k（iso-compute） |
|---|---:|---:|---:|---:|
| 预训练 loss | 1.63 | 1.66 | 1.63 | 1.62 |
| LongPPL Book ↓ | 4.38 | 4.37 | 4.19 | 4.14 |
| LongPPL Paper ↓ | 2.91 | 2.92 | 2.84 | 2.82 |
| LongPPL Code ↓ | 2.49 | 2.50 | 2.45 | 2.44 |
| LongPPL L-CoT ↓ | 14.16 | 14.26 | 13.59 | 13.41 |
| NIAH Single ↑ | 100.0 | 99.6 | 97.6 | 99.3 |
| NIAH Multi-keys ↑ | 88.0 | 88.3 | 89.0 | 89.3 |
| NIAH Multi-values ↑ | 92.7 | 93.0 | 95.5 | 96.5 |
| NIAH Multi-queries ↑ | 84.2 | 89.5 | 97.0 | 97.0 |
| Variable Tracking ↑ | 77.0 | 83.2 | 87.2 | 89.0 |
| Common Words Extraction ↑ | 4.5 | 3.8 | 4.3 | 5.9 |
| Frequent Words Extraction ↑ | 73.0 | 99.6 | 98.6 | 99.3 |
| QA ↑ | 34.5 | 44.0 | 37.5 | 40.5 |

在 iso-loss 条件下，Multi-queries +12.8 pp、VT +10.2 pp；所有四类 LongPPL 均更低。这支持查表结构的收益并不完全来自较低基础预训练 loss。iso-compute 下 VT 为 +12.0 pp。

**避免过度概括**：原文部分叙述称“across the board”或长上下文表现单调提升，表中不完全如此。Single NIAH 的 MoE 100.0 高于全部 Engram；41k Engram 的 CWE 比 MoE 更差；QA 从 41k 的 44.0 降到 46k 的 37.5，再到 50k 的 40.5，并非随预训练进度单调提高。准确结论是关键复杂检索任务与 LongPPL 上有显著收益，而不是每个指标都更好。

“82% compute”仅指预训练 checkpoint 比例；各模型还接受相同 30B tokens 扩展训练，不能把它直接当作端到端总训练 FLOPs 减少 18%。

**四、有效深度的机制证据（Figure 4、Table 3）**

LogitLens 用最终 LM head 投影中间层状态，测其输出分布到最终输出分布的 KL divergence。Engram 在早层的 KL 更小，意味着更早接近最终预测表示；不等同于已经证明输出更正确。

```math
\operatorname{CKA}(K,L)=
\frac{\operatorname{HSIC}(K,L)}
{\sqrt{\operatorname{HSIC}(K,K)\operatorname{HSIC}(L,L)}},
\qquad K=XX^\top,\quad L=YY^\top,
\qquad
a_j=\frac{\sum_{i\in\mathcal I_j}S_{i,j}i}
{\sum_{i\in\mathcal I_j}S_{i,j}},
\quad \mathcal I_j=\operatorname{argtop5}_{i}S_{i,j}.
```

这里 $X,Y$ 为两组层级表示，$K,L$ 为线性核 Gram 矩阵，HSIC 为 Hilbert–Schmidt Independence Criterion；$S_{i,j}$ 是 MoE 第 $i$ 层与 Engram 第 $j$ 层的 CKA 相似度；$\mathcal I_j$ 取五个最相似 MoE 层；$a_j$ 为相似度加权的层号。

**直觉理解**：如果 Engram 第 5 层更像 MoE 第 12 层，说明形成类似实体表示所需的层级过程可能更早完成。作者在 Few-NERD 的实体末 token 上观察到这种对应，结合 LogitLens 提出“有效深度增加”的解释。

![Figure 4：LogitLens 与 CKA 层级对齐，展示早层表示加速形成的证据](https://arxiv.org/html/2601.07372v2/logitlens_and_cka.png)

Table 3 中 Diana, Princess of Wales 从低层的地名解释逐步到具体人物的案例，是引自 PatchScope 既有工作的示例，不是本论文直接对 Engram 做的因果编辑实验。CKA 对齐不是额外七层网络的严格功能等价证明，也不能独立确认全模型推理增益由实体查表唯一导致。

**五、CPU offload 推理效率（Table 4）**

| Dense 主干 | 原模型吞吐（tok/s） | 加 100B 参数 Engram、全表 CPU offload | 吞吐下降 |
|---|---:|---:|---:|
| 4B | 9,031.62 | 8,858.28 | 约 1.92% |
| 8B | 6,315.52 | 6,140.02 | 约 2.78% |

下降比例由 $(\mathrm{baseline}-\mathrm{offload})/\mathrm{baseline}$ 计算。硬件 NVIDIA H800，512 条序列，长度 Uniform(100,1024)，采用 nano-vLLM 推理原型，在第 2 层加入 100B 参数表，全部放 host DRAM。

**含义与边界**：该条件下，首层计算足以掩盖大部分 PCIe 传输，并且通信量取决于被访问行而非全表大小。但是系统实验用的是 **Dense-4B/8B**，不是 MoE-27B 的专家并行生产部署；也没有证明低 batch 单请求、32k 长上下文、不同 PCIe/CPU 拓扑或 NVMe offload 都低于 3% 开销。这张 100B 表用于系统容量/吞吐测试，不是一个已验证同等质量的 100B 记忆预训练模型。

### 3.3 Ablation Study (消融实验)

**结构消融设置（Figure 5）**：12 层、3B MoE 主干、约 0.56B 激活参数、100B tokens。纯 MoE validation loss 1.808；增加固定 1.6B Engram 表，在第 2 与第 6 层注入 2/3-gram，参考模型达到 1.768。这个设置额外增加参数，不是 Table 1 的 27B 同总参数对照。

![Figure 5：注入层深度与组件消融](https://arxiv.org/html/2601.07372v2/arch_ablation.svg)

| 对照 | 原文报告 | 解读 |
|---|---|---|
| MoE → 参考 Engram | 1.808 → 1.768，loss −0.040 | 增加记忆提高建模能力 |
| 全部预算放单层，扫描第 1–12 层 | 第 2 层最佳，1.770 | 太早上下文不够，太晚错过静态模式重建 |
| 同预算分成第 2 与第 6 层两个模块 | 1.768，略优于最佳单层 | 早期检索与更强上下文门控可互补 |
| 去掉分支特异融合 | 属于最大退化项之一 | 保留 mHC 主干，只改 Engram 融合，不是删除整个 mHC |
| 去掉上下文门控 | 属于最大退化项之一 | 静态表需要上下文消歧 |
| 去掉 tokenizer compression | 属于最大退化项之一 | 减少无效重复地址有价值 |
| 去掉 depthwise convolution | 仅轻微退化 | 卷积不是主贡献 |
| 在固定 1.6B 预算下分配 4-gram | 略次优 | 高阶键可能稀释更常见 2/3-gram 的容量 |

正文未逐项给出后三类主要组件的精确 loss；本笔记不从图中估读小数充当精确数值。主干/数据/容量变化较大的实验不能横向拿 loss 相减解释模块贡献。4-gram 在小预算下次优，不说明大表下高阶 N-gram 永远无益。

**推理时屏蔽 Engram（Figure 6）**：冻结主干并把记忆输出完全抑制，事实知识任务只保留原性能的 29%–44%，例如 TriviaQA 29%；阅读理解保留 81%–93%，例如 C3 93%。这是“相对于原性能的保留率”，不是原始任务准确率。

![Figure 6：推理时屏蔽记忆后的能力保留率](https://arxiv.org/html/2601.07372v2/sensitivity_analysis.svg)

这种差异支持知识回忆与上下文阅读的功能分工。但作者明确提醒，这是训练与推理不一致的 post-hoc 压力测试，不能把灾难性下降精确解释为“多少百分比知识只存在于表中”。

**门控案例（Figure 7）**：英文实体 Alexander the Great、the Milky Way，固定短语 By the way、Princess of Wales，以及中文四大发明、张仲景等结束位置出现较强 gate。因为使用后缀 N-gram，末 token 高激活对应刚完成的局部模式。

![Figure 7：跨语言实体及固定表达的门控激活示例](https://arxiv.org/html/2601.07372v2/visualization.svg)

作者从 2 个 Engram 层 × 4 个分支产生的 8 个 gate 中选取最具有语义模式相关性的可视化，并说明并非每个分支都可解释。因此该图是有选择的定性展示，不是所有分支行为的无偏统计。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**1. 将稀疏性从“算哪些专家”扩展到“查哪些记忆”**。新意主要在结构分工和受控预算比较，而非 N-gram/hash 本身。固定总参数下减少专家仍能更好，是比简单添加容量更有说服力的证据。

**2. 索引固定、融合动态的分离很实用**。地址不依赖隐藏状态，便于提前调度；是否采用信息依赖隐藏状态，保留上下文适配。这比把大表完全做成 hidden-state 路由，更容易服务于存储与计算解耦。

**3. 没有把“更早注入”与“系统更快”简单等同**。中间层给 DMA/PCIe 留出预取时间，层位置的选择兼顾建模与硬件，是论文值得迁移的算法系统协同思路。

**4. 长上下文比较考虑基础模型能力混杂因素**。用相同 pretraining loss 的 checkpoint 再进行统一扩展，比仅看相同步数更细致。不过单一标量 loss 不能保证所有基础能力完全一致，应称“降低混杂”，不称完全排除。

**5. 对推荐系统的迁移启发（阅读者推断）**：高基数、多哈希、Zipf 访问与冷热表分层在推荐系统已有成熟实践。可以尝试对用户行为序列的短期共现模式做确定性组合键记忆，再用序列状态门控。但 item ID 的语义规范化、时间漂移、反馈偏置及不同负采样目标与文本不相同，本文没有报告推荐实验，不能直接宣称会提高推荐效果。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确提到的边界**：小记忆预算下 4-gram 分配可能不如 2/3-gram；更高阶模式在更大预算下的价值尚未排除。40B 表的性能并非全面超过 27B，作者推测训练不足。推理屏蔽实验存在 train–inference mismatch；最早注入、精确门控与预取窗口有冲突；门控图使用有选择的可解释分支。

**阅读者推断：最优比例尚不是通用 scaling law**。U 型主要在两个 FLOPs 预算、约固定 10 倍总/激活参数比例及同类训练管线下观察。应继续扫不同数据量、语言配比、活跃参数规模、序列长度、mHC/普通残差结构，并报告拟合参数、重复种子和误差条，验证 20%–25% 记忆偏好是否稳定。

**阅读者推断：内存成本没有消失**。固定激活槽位降低每 token 计算与传输，但表存储、训练梯度/优化器状态、跨 GPU All-to-All、host 内存容量和缓存失效率仍有成本。应报告端到端训练时间、显存/主存占用、每 token 字节流量与单位成本质量曲线，而非只用参数/FLOPs 对齐。

**阅读者推断：规范化与哈希应做更细诊断**。将大小写、空白等归并可能损害代码标识符、专名和格式语义；多哈希仍有碰撞。可按键频率、语言、代码/自然文本分别统计碰撞率、gate 分布和误用案例，比较 frequency-aware hashing、字段化键、独立高频槽与长尾共享槽。

**阅读者推断：有效深度解释需要更强因果证据**。CKA 相似和 LogitLens 收敛支持表示更快形成，但不排除不同训练动态或分布适配。可以做激活替换、等质量浅层主干、知识编辑传播、对照式记忆关闭/训练期 dropout 等实验，区分静态知识检索、正则化和容量增加的贡献。

**阅读者推断：系统收益需验证服务场景**。尤其需要在低并发 decode、prefill/decode 分离、长序列、多卡 MoE EP、不同主存带宽以及 NVMe 层级上测 p50/p99 latency、吞吐与 cache hit rate。512 条短中长度序列的吞吐不足以证明所有线上请求近乎免费。

**阅读者推断：可维护的知识记忆还未被证明**。这是参数化 embedding 表，并非可直接写入事实的外部数据库；“查表”不等于无需重训即可可靠编辑。可研究新键/新领域增量训练、局部表更新的干扰范围及 stale memory 的检测。

**原文记录的具体疑点**：MMLU +3.4 与 Table 1 不一致；长上下文“全部最优/单调提升”的叙述强于表中证据；卷积零初始化与全模块 identity 的关系在正文不完整。复现时应优先采用具体表值与实现核实，不复制概括性宣传数字。

**最终判断**：在本文考察的预算和架构中，Engram 已给出“静态局部模式使用可训练查表、动态推理使用神经计算”这一分工的强实证。最值得跟进的是稀疏容量如何分配，以及确定性寻址如何服务于大表存储；尚待确认的是更广泛的最优比例、不同线上工作负载中的成本，以及能否稳定迁移到其他模型和任务。
