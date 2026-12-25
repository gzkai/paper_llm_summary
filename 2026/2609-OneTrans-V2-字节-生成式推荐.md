# OneTrans-V2: Unifying Retrieval, Pre-rank, and Fine-rank with One Transformer in Industrial Recommender

> **Authors**: Hannan Cao, Jun Guo, Haolei Pei, Zhaoqi Zhang, Yu-Hsuan Huang, Tianyu Wang, Ziyang Wang, Youchen Sun, Yue Xue, Yucheng Mao, Lintao Yan, Yufei Feng, Shaowei Liu, Rongkun Xing, Feiling Gong, Xiyu Chenli, Cong Xu, Mingge Zhang, Yunjia Zhu, Yajing Zhang, Pengfei Ren, Yue Lin。Shaowei Liu 为通讯作者。
> **Affiliation**: ByteDance Global E-Commerce Recommendation Foundation Team，字节跳动全球电商推荐基础团队；附录另区分 Foundation Team 和 Architecture Team。
> **Venue**: arXiv preprint；未核实正式会议或期刊发表信息。
> **Links**: [arXiv v2](https://arxiv.org/abs/2609.28589v2) | [PDF v2](https://arxiv.org/pdf/2609.28589v2)。原文及 abs 页面未提供项目代码链接。
> **发表日期依据**: 首次提交 2026-09-23，故文件名前缀使用 2609；本次阅读最新 v2，修订日期 2026-12-15。
> **正文来源**: `/data/workspace/arxiv_papers/src/2609.28589/main.tex`，以及 `sections/1_intro.tex` 至 `8_conclusion.tex`、`sections/appendix.tex`、`figures/fig_dig_inference.tex`。未使用 HTML 正文替代源码，也未下载论文 PDF 替代已完整源码。
> **图片来源**: `https://arxiv.org/html/2609.28589` 中实际提取的图片 URL 均指向 v2；Figure 1、2、8 有 img 图片链接，其余图多为内嵌矢量内容，采用经源码图注与归档图表核对的文字描述。
> **完整性**: 已读取摘要、引言、相关工作、背景、全部方法、部署、实验、分析、结论及附录；附录仅为作者列表。归档实验图的数值使用 pdfplumber 辅助核对。正文完整，无关键章节缺失；不将未提供独立 img URL 的图误报为全文缺失。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：工业推荐通常保留召回、粗排、精排三级漏斗，但三个模型重复编码同一用户历史，训练目标分离，业务召回还被进一步拆成多路专用模型。如何保留精排依赖的丰富候选特征，又消除这类重复计算和模型割裂，是本文的核心问题。

**Method（方法）**：OneTrans-V2 不是把整个漏斗替换成一次生成，而是把候选无关的用户行为上下文放进共享 Transformer，让各阶段在同一缓存上追加独立 token。DCGR 在 SID 前预测结构化决策前缀，通过在线 business offset 统一多目标召回；SNT 按用户时间窗口组织训练，共享不同曝光、请求和阶段的历史编码。

**Results（效果）**：在私有工业电商日志上，大模型相对已部署 OneTrans-GR 的 HR@1 提升 69.36%；整套三级系统线上 A/B 的人均 GMV 提升 9.74%，同硬件端到端 QPS 达到原系统 3.2 倍。SNT 的 4.4 倍是训练吞吐收益，不能与 3.2 倍线上 QPS 混为一谈。

**最值得记住的定位**：这是一条“保留漏斗、共享历史、联合学习”的路线，而非 OneRec 式取消在线排序阶段的路线；同一个模型也不意味着线上只有一次整体 forward。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

![Figure 1：取消漏斗的生成式路线与保留漏斗的共享 Transformer 路线](https://arxiv.org/html/2609.28589v2/fig1v2.png)

![Figure 2：共享用户行为上下文、阶段独立 token、DCGR 和模型内蒸馏](https://arxiv.org/html/2609.28589v2/fig2v6.png)

**输入到输出**：用户行为序列先进行因果编码并形成逐层 K/V 缓存；召回加入 CTX 和决策 token，生成三级 SID；粗排对数千候选用单 token 评分；精排对剩余数百候选用多个 token 和丰富特征评分。候选集合仍逐级收缩。

| 输入或表示 | 结构 | 共享边界 |
|---|---|---|
| 用户行为 $\mathcal S=(s_1,\ldots,s_L)$ | 按到达顺序排列的行为 token | 用户侧 Q/K/V 和 FFN 参数共享，跨阶段复用历史编码 |
| 召回特征 $\mathcal{NS}_r$ | 汇总为 CTX，随后为决策及 SID token | 召回专用、token-specific 参数 |
| 粗排特征 $\mathcal{NS}_p$ | $\mathcal{NS}_p\subset\mathcal{NS}_f$；每候选一个 token | 轻量特征及阶段专用参数 |
| 精排特征 $\mathcal{NS}_f$ | 每候选多个异构 token | 保留丰富候选及交叉特征 |
| SID | 三层，每层 codebook 大小 8192 | 多模态 embedding 的 RQ-KMeans 编码 |

原文未报告确切行为长度、hidden dimension、层数、精排 token 数及专家数量，因此不补猜架构尺寸。使用 mixed parameterization（混合参数化）意味着模型统一但并非所有 token 使用完全相同的参数。

### 2.2 Core Modules (核心模块详解)

**模块一：共享因果历史与 Stage Visibility Mask（阶段可见性掩码）**

- **功能**：把候选无关的长历史编码一次，同时保证阶段、曝光隔离以及训练时间因果性。
- **输入**：共享序列 $\mathcal S_u$、各曝光的阶段 token、请求时间及对应 anchor。
- **输出**：可复用历史隐状态与各阶段候选隐状态；具体张量维度原文未报告。
- **掩码规则**：行为仅做因果 self-attention，不能读取阶段 token；曝光 token 只读请求当时可见的历史前缀，以及同曝光、同阶段中此前的 token；其他阶段和曝光一律不可见。
- **直觉理解**：把历史当作只读公共底座，各阶段在上面做自己的计算，不能把候选信息写回历史而破坏复用。

这里“前向隔离”不等于“训练隔离”：三个任务的梯度都可以更新共享用户编码器。与 UniR² 让排序 token 读取生成轨迹不同，本文跨阶段沟通主要发生在共享历史参数和蒸馏损失上，不直接消费另一阶段的中间 token。

**模块二：DCGR（Decision-Conditioned Generative Retrieval，决策条件生成式召回）**

- **功能**：将多业务目标转化成共同的决策空间，先预测互动结果形态，再条件生成商品 SID。
- **输入**：$\mathcal H=(\mathcal S,\texttt{CTX})$；训练时还使用日志决策标签和真实 SID。
- **输出**：决策前缀及三层 SID。多个商品可能共享同一 SID，因此返回该 SID 映射的所有商品，不把一个 SID 强行当作唯一商品。

| 决策维度 | 含义 | 预测位置与依赖 |
|---|---|---|
| $z_{oc}$ | purchase level，0 单、1 单、多单 | CTX 上独立预测；0 已表示未转化 |
| $z_{disc}$ | discovery level，相对近期历史的类目新颖度 | CTX 上独立预测；桶数及阈值未报告 |
| $z_{ad}$ | supply type，自然商品或广告商品 | CTX 上独立预测，二分类 |
| $z_{aov}$ | spending level，每订单价值区间 | 读取此前并行决策后预测；桶数及阈值未报告 |

三个并行决策的 embedding 相加为一个 $\texttt{DT}^{p}$；依赖决策用后续 $\texttt{DT}^{d}$。生成序列为：

```math
[\texttt{DT}^{p},\texttt{DT}^{d},\texttt{SID}_0,\texttt{SID}_1,\texttt{SID}_2].
```

- $\texttt{DT}^{p}$：三个并行决策的合成 token。
- $\texttt{DT}^{d}$：spending level 的依赖决策 token。
- $\texttt{SID}_\ell$：第 $\ell$ 层商品语义码，$\ell\in\{0,1,2\}$。
- **直觉理解**：决策有四个维度，但只占两个 token 位置，不需要四步依次生成。

核心联合分布为原文 Eq. 2–3：

```math
P(\mathbf z,\texttt{Item}\mid\mathcal H)
=P(\mathbf z\mid\mathcal H)P(\texttt{Item}\mid\mathcal H,\mathbf z),
```

```math
P(\mathbf z\mid\mathcal H)
=\prod_{j\in\{oc,disc,ad\}}P(z_j\mid\mathcal H)
\cdot P(z_{aov}\mid\mathcal H,\mathbf z^p),
\qquad
P(\texttt{Item}\mid\mathcal H,\mathbf z)
=\prod_{\ell=0}^{2}P(\texttt{SID}_\ell\mid\mathcal H,\mathbf z,\texttt{SID}_{<\ell}).
```

- $\mathbf z^p=(z_{oc},z_{disc},z_{ad})$，$\mathbf z=(\mathbf z^p,z_{aov})$。
- $j$ 表示并行决策维度；$\texttt{SID}_{<\ell}$ 表示此前已生成的码。
- $P$ 是模型预测的条件概率；Item 在这里由其 SID 序列表示。
- **直觉理解**：先回答“什么样的互动会发生”，再回答“这种互动更可能对应哪个商品”。前三个维度的乘积分解是一项建模假设，不代表现实中它们一定条件独立。

这是一种日志监督的非语言中间表示，可类比简短 CoT，但不是自由文本推理，也没有验证通用推理能力。决策是模型预测的互动结果，而非用户显式下达的指令。

**模块三：Business Steering（业务偏置调控）**

- **功能**：无需重训已有决策维度，通过在线偏置改变决策前缀优先级。
- **输入**：每个合法决策组合的概率、各业务维度偏置、控制强度 $\beta$。
- **输出**：带业务偏好的 beam-search 结果；输出再交给粗排。

原文 Eq. 4 的完整搜索得分为：

```math
\operatorname{score}(\mathbf z,\texttt{SID})
=\log P(\mathbf z\mid\mathcal H)+\beta\phi(\mathbf z)
+\sum_{\ell=0}^{2}\log P(\texttt{SID}_\ell\mid\mathcal H,\mathbf z,\texttt{SID}_{<\ell}),
\qquad
\phi(\mathbf z)=\sum_j\phi_j(z_j).
```

- $\phi_j(z_j)$：业务对维度 $j$ 的特定取值施加的偏好；$\phi$ 是各维偏好的总和。
- $\beta$：整体偏置强度，$\beta=0$ 恢复原始预测排序。
- score：前缀概率、业务偏置与商品条件概率共同组成的搜索分数。
- **直觉理解**：不是强制所有用户购买最高价商品，而是给高价值决策“加一点分”，仍让用户适配度和商品概率参与竞争。

对应的软调整分布以及 KL 正则解释为：

```math
q(\mathbf z)\propto P(\mathbf z\mid\mathcal H)e^{\beta\phi(\mathbf z)},
\qquad
q^*=\arg\max_q\left\{\mathbb E_q[\phi(\mathbf z)]
-\frac{1}{\beta}\mathrm{KL}\big(q\|P(\cdot\mid\mathcal H)\big)\right\},\quad\beta>0.
```

- $q$：调整后的决策分布；$\mathrm{KL}$：相对原始预测分布的偏离惩罚；$\mathbb E_q$：在 $q$ 下求期望。
- **直觉理解**：业务收益越高越好，但不能无代价地偏离日志学到的合理行为分布。这是解码分布调整的解释，不是论文实际进行了 RL 训练。

偏置只作用于决策概率项，不修改给定决策下的 SID 生成项。所有合法决策组合先被枚举评分，再携带分数进入共同 beam search；并非先挑一个最强决策后锁死商品搜索。

> **Figure 3**：缓存历史加 CTX 后评分所有决策组合，给目标决策加偏置，再在决策与 SID 的联合搜索树中剪枝。没有独立 img URL，按已读取 TikZ 图源码描述。

新增已有空间能表达的目标可在线调偏置；真正新增决策维度则需要新的标签、head 和相应训练，不能把“无须新增召回通道”误解为“所有新目标都无须重训”。

**模块四：轻量粗排、丰富精排与模型内蒸馏**

- **功能**：保留候选侧差异化计算，让更准确的精排指导便宜的粗排，减少前级错删。
- **输入**：粗排单 token、精排多个 token，共享历史与各自特征。
- **输出**：CTR、CVR 等预测及蒸馏监督；精排还有其他业务目标，原文重点展开 CTR/CVR。

蒸馏采用原文 Eq. 8：

```math
p_t^T=\sigma\left(\frac{o_t^T-\mu_t^T}{\tau}\right),\qquad
p_t^S=\sigma\left(\frac{o_t^S-\mu_t^S}{\tau}\right),
\qquad
\mathcal L_{kd}=-\sum_{t\in\mathcal T_p}
\left[p_t^T\log p_t^S+(1-p_t^T)\log(1-p_t^S)\right].
```

- $T/S$：精排 teacher、粗排 student；$o_t$：目标 $t$ 的 logit；$\mathcal T_p$：粗排目标集合。
- $\mu_t$：各自 logit 的移动均值；$\tau=0.5$：固定温度；$\sigma$：sigmoid。
- $p_t$：中心化、温度缩放后的概率。
- **直觉理解**：对齐相对评分而非单纯对齐绝对概率尺度；不是对候选集合做 softmax 的 listwise 蒸馏。

Teacher logit detach，使 KD 不直接反向调整 teacher 输出分支；但整体仍有共享参数，所以不意味着 teacher 在联合训练中绝对不受共享参数更新影响。无需另训 teacher 或离线反复打标。

**模块五：TransBlock 与稀疏 MoE**

- **功能**：在有限激活计算预算内扩大共享容量，同时控制注意力、缓存及优化稳定性。
- **输入/输出**：hidden states $X$，输出同结构的更新后 hidden states；具体维度未报告。

按原文 Algorithm 1，可概括为：

```math
\widetilde X=\operatorname{RMSNorm}(X),\quad
(Q,K,V,G)=\operatorname{split}(\widetilde XW^{QKVG}),
\quad
A=\operatorname{Attn}(\operatorname{RMSNorm}_{head}(Q),\operatorname{RMSNorm}_{head}(K),V;\mathcal M),
```

```math
X\leftarrow X+\gamma(A\odot\sigma(G))W^O,\qquad
X\leftarrow X+\gamma\operatorname{MoE}(\operatorname{RMSNorm}(X)),\qquad
\gamma=\frac{1}{\sqrt{2N}}.
```

- $W^{QKVG}$：融合投影；$Q/K/V$：query/key/value；$G$：门控 logits；$W^O$：输出投影。
- $\mathcal M$：阶段可见性 mask；$\odot$：逐元素乘法；$N$：block 数；$\gamma$：残差缩放。
- **直觉理解**：先归一化再注意力，门控决定每个 head 写回什么，再由少数激活专家提供非线性容量。

GQA 减少共享历史 K/V head 数，尤其节省跨候选、跨阶段和跨 beam 的缓存读取。阶段 query head 数可不同，但 K/V head 数及 head dimension 必须与缓存兼容。

MoE 使用细粒度 SwiGLU 专家，一个 shared expert 总是激活，另选固定数量的 routed experts。Sigmoid router 先独立评价每个专家，再对已选路由权重归一化并乘固定缩放系数；不是没有归一化，也不使用 softmax 先强制所有专家竞争。专家数、top-k 和中间维度原文未报告。

**模块六：$\mu$P 与 Depth-$\mu$P**

令基准宽度/深度为 $d_0/N_0$，目标为 $d/N$，$m_d=d/d_0$、$m_N=N/N_0$。原文 Table 1 的 hidden-weight 规则为：

```math
\operatorname{Var}(W)=\frac{1}{d},\qquad
\gamma=\frac{1}{\sqrt{2N}},\qquad
\eta_{hidden}=\frac{\eta_0}{m_d\sqrt{m_N}}.
```

- $W$：hidden 层权重；$\eta_0$：基准 Adam 学习率；$\eta_{hidden}$：放大后的 hidden 层学习率。
- **直觉理解**：变宽、变深会增加求和项和相关更新项，因此初始化、残差幅度、学习率要配套缩放。

这些是文中给出的 hidden-weight 规则，不能直接当作 embedding、输出 head 和全部参数的完整 $\mu$P 复现配置。

**模块七：SNT（Sequence-Native Training，序列原生训练）**

- **功能**：按用户窗口集中保存曝光，训练时让不同请求及三个阶段共享一次历史编码。
- **输入**：一条 append-only 行为序列，加各曝光的 request ID、timestamp、task ID、特征和标签。
- **输出**：每个曝光按自己的 anchor 读取合法前缀并产生任务损失。

原文 Eq. 10：

```math
\mathcal S_u^{(n+1)}=\mathcal S_u^{(n)}\Vert\Delta\mathcal S_u^{(n+1)}.
```

- $u$：用户；$n$：请求序号；$\Vert$：拼接；$\Delta\mathcal S$：两次请求之间新到达的行为。
- **直觉理解**：后面追加行为不会改变旧前缀的因果编码，所以一条长序列包含了多个请求各自需要的历史表示。

请求相对时间使用 timestamp RoPE，原文 Eq. 11 为：

```math
\big(R(t_e)\mathbf q_e^{time}\big)^\top\big(R(t_i)\mathbf k_i^{time}\big)
=(\mathbf q_e^{time})^\top R(t_i-t_e)\mathbf k_i^{time}.
```

- $t_e$：曝光请求时间；$t_i$：行为事件时间；$\mathbf q_e^{time}/\mathbf k_i^{time}$：时间通道上的 query/key；$R(t)$：旋转变换。
- **直觉理解**：同一条历史被多个请求读取时，用“距当前请求多久”表达时效，而不用重新给所有历史编码。

行为 self-attention 保持不变，历史 key 的旋转只取决于行为时间，故能复用；使用多个固定时间周期，具体周期原文未报告。实验窗口按日切断，避免跨评估日期；“lifelong”不表示每次无界地加载用户全部历史，也不等于训练缓存能跨任意参数更新永久复用。

> **Figure 4**：传统曝光样本各带一份历史；SNT 每用户窗口只保留一条历史，把多个曝光挂在请求对应边界上。

### 2.3 Training Strategy (训练策略)

**Loss Function**：召回对决策和三级 SID 做 teacher-forcing cross-entropy；粗排和精排做逐目标 BCE。

```math
\mathcal L_a=-\sum_{t\in\mathcal T_a}\left[y_a^t\log\widehat y_a^t+(1-y_a^t)\log(1-\widehat y_a^t)\right],\quad a\in\{p,f\},
```

```math
\mathcal L=\lambda_r\mathcal L_r+\lambda_p\mathcal L_p+\lambda_f\mathcal L_f+\lambda_{kd}\mathcal L_{kd},
\qquad
(\lambda_r,\lambda_p,\lambda_f,\lambda_{kd})=(0.1,1,1,1).
```

- $a=p/f$：粗排/精排；$\mathcal T_a$：阶段预测目标；$y_a^t$：二元标签；$\widehat y_a^t$：预测概率。
- $\mathcal L_r$：召回自回归 CE；$\mathcal L_p/\mathcal L_f$：粗排/精排 BCE；$\mathcal L_{kd}$：精排到粗排蒸馏；$\lambda$：各项权重。
- **直觉理解**：共享历史同时学习“生成正确商品”和“预测候选价值”，并让轻量排序吸收丰富排序的监督。

| 训练项 | 原文配置 |
|---|---|
| 稀疏 embedding | AdaGrad，learning rate 0.1，initial accumulator 1.0 |
| Dense 参数 | AdamW，$\beta_1=0$、$\beta_2=0.99999$、$\epsilon=10^{-5}$、weight decay 0.01 |
| KD 均值 | 跨 batch EMA，momentum 0.9999 |
| 数值与设备 | BF16，16 GPUs，每 GPU batch size 2048 |
| 梯度处理 | Dense 和 sparse 均做 global gradient-norm clipping，阈值未报告 |
| 数据组织 | 按用户日窗口分组，next-batch 在线式评估 |

$\beta_1=0$ 表示没有一阶动量；这里 AdamW 与 RMSProp 的关键差异包含二阶矩 bias correction 和 decoupled decay。Dense 基准 learning rate、schedule、训练总量、GPU 型号原文未报告；未报告额外预训练或数据增强。

**尚未部署的扩展：Classifier-free Guidance（CFG）**。作者提出训练时少量样本置空决策，再用同模型条件/无条件 SID 概率之差调控商品对决策的服从程度：

```math
\log P(\texttt{SID}_\ell\mid\mathcal H,\varnothing,\texttt{SID}_{<\ell})
+w\left[\log P(\texttt{SID}_\ell\mid\mathcal H,\mathbf z,\texttt{SID}_{<\ell})
-\log P(\texttt{SID}_\ell\mid\mathcal H,\varnothing,\texttt{SID}_{<\ell})\right].
```

- $\varnothing$：空决策；$w$：条件影响强度；$w=1$ 为普通条件生成，$w=0$ 忽略决策，$w>1$ 放大决策影响。
- **直觉理解**：$\beta$ 决定偏向什么决策，$w$ 决定商品多大程度遵从该决策。需要额外解码计算；未部署、无实验，不计入已验证收益。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：私有工业电商生产日志，曝光时保存特征快照，点击与订单按生产固定窗口累积；按时间流式训练及评估。具体用户数、商品数、样本数、评估天数、标签窗口未报告。数据窗口与 OneTrans 旧论文不同，绝对分数不能跨论文直接比较。

**评价指标**：HR@M 是真实商品的 SID 出现在 top-M SID 中的请求比例，主表 M=1/10；它是 SID-level 命中，不等价于严格唯一商品 top-M。排序报告 CTR/CVR AUC 和曝光加权的用户 UAUC，均越高越好。每日指标再按天 macro-average。排序 baseline 与模型使用相同曝光及标签，没有未曝光候选或 sampled negatives；召回采用 CE，未报告独立负采样方案。

**评估协议**：每个 mini-batch 先预测、再更新，避免在已训练过的样本上评分。线上 A/B 以用户 hash 随机分流，各组 50%；试验持续时间、置信区间、显著性检验未报告。

**Baselines**：OneTrans-GR 为已部署、无决策前缀的 SID-only 召回；OneTrans-Lite 是已部署粗排；OneTrans 是已部署精排。复现 UniPinRec 时将其轻量排序映射成粗排，因它采用近邻召回而不比较其 SID HR；UniSGR 映射到召回与精排，其任务 token 外部指定，不像 DCGR 由历史预测。

**计算口径**：GFLOPs 是线上一个请求所有候选的实际运算量，已包含基线本身的用户侧跨候选复用。旧三级系统为 $202+4+69=275$ GFLOPs，不是假设每候选都重新编码历史的弱基线。

### 3.2 Main Results (主实验结果)

**Table 2：召回与整套计算量**

| 模型 | HR@1 | HR@10 | GFLOPs/request |
|---|---:|---:|---:|
| OneTrans-GR，仅召回 | 0.0545 | 0.3112 | 202 |
| UniSGR，召回+精排 | 0.0483 | 0.2964 | 117 |
| OneTrans-V2 S，三级 | 0.0660 | 0.3441 | 239 |
| OneTrans-V2 L，三级 | **0.0923** | **0.4053** | 662 |
| 原三级系统合计 | 不适用 | 不适用 | 275 |

S 的 HR@1 相对 OneTrans-GR 提升 21.10%；L 提升 69.36%。读者按表计算，L 的 HR@10 提升约 30.24%；S 相对整个三级系统 GFLOPs 减少约 13.09%，L 的算量约 2.41 倍。计算使用 `(本方法-baseline)/baseline×100%`；不能把精度提升全归因于联合学习，因为 L 增加了容量和算量。

**Table 2：粗排**

| 模型 | CTR AUC | CTR UAUC | CVR AUC | CVR UAUC |
|---|---:|---:|---:|---:|
| OneTrans-Lite | 0.7965 | 0.7080 | 0.9102 | 0.7365 |
| UniPinRec | 0.8046 | 0.7212 | 0.9113 | 0.7506 |
| OneTrans-V2 S | 0.8053 | 0.7372 | 0.9128 | 0.7534 |
| OneTrans-V2 L | **0.8089** | **0.7409** | **0.9145** | **0.7596** |

L 相对部署粗排的 CTR UAUC +4.65%、CVR UAUC +3.14%。CTR UAUC 的绝对差为 0.0329，若指标写成百分数，则为 3.29 个百分点，不是“提升 4.65 个百分点”。S 已在更低整体预算下超过各粗排 baseline。

**Table 2：精排**

| 模型 | CTR AUC | CTR UAUC | CVR AUC | CVR UAUC |
|---|---:|---:|---:|---:|
| OneTrans | 0.8084 | 0.7393 | 0.9139 | 0.7428 |
| UniSGR | 0.7976 | 0.7209 | 0.9130 | 0.7328 |
| OneTrans-V2 S | 0.8171 | 0.7532 | 0.9163 | 0.7589 |
| OneTrans-V2 L | **0.8182** | **0.7564** | **0.9184** | **0.7682** |

L 相对 OneTrans 的 CTR UAUC +2.31%、CVR UAUC +3.42%；S 的 CVR UAUC +2.17%。对 UniSGR 的优势来自整体方案比较，不是精确证明它的每个设计都较差。

**三级系统线上 A/B**：L 替换三模型后，人均 GMV +9.74%，用户活跃天数 +0.25%；同硬件三级完成请求 QPS 3.2 倍。这是系统级结果，不能替换为召回通道归因 GMV。

**Figure 7 / Table 4：多业务召回覆盖**：对照保留主召回、探索召回和广告召回，实验统一为 DCGR。DCGR 相对各专用通道，主通道归因 GMV 约 1.5 倍，新类目/触达用户 2.2 倍，广告 GPM 2.1 倍。每次曝光按 serving log 的 retrieval-source 唯一归因。

主通道比较中曝光 +69.3%、点击 +74.6%、订单 +11.4%、GMV +48.0%，但千次曝光订单 -34.0%、GPM -13.0%。因此其 GMV 更高主要来自接管其他通道后扩大曝光，而不是每次曝光价值更高；绝不能将 +48.0% 当成系统总 GMV 增益。

探索新类目数为 4.81 对 2.15；DCGR 覆盖专用探索通道 76.0% 的商品，却只覆盖其 11.7% 的用户–类目对，说明主要改变了商品给谁看。每日用户–类目对 9.4 倍，独有触达用户转化 2.8 倍。广告方面，曝光 1.8 倍、每曝光订单 1.7 倍、CVR 2.6 倍、AOV 1.2 倍，尽管 CTR 约低三分之一，仍有更高 GPM。

**Table 5：同模型在线调偏置，限 DCGR 归因曝光**

| 干预 | CTR | Orders | AOV | GMV |
|---|---:|---:|---:|---:|
| 强制 $z_{oc}=0$ | +8.2% | -10.4% | +5.8% | -5.1% |
| 强制最高 $z_{aov}$ | -8.1% | -33.5% | +38.9% | -7.7% |
| 偏置弱 | +2.2% | +4.9% | +2.5% | +7.5% |
| 偏置中 | -0.9% | -3.0% | +13.9% | +10.4% |
| 偏置强 | -5.4% | -1.2% | +28.3% | +26.7% |

强制最高 AOV 还令该通道归因曝光下降 19.4%。这些是同一模型不同解码策略的局部实验，不与整套系统 +9.74% 相加。弱、中、强的实际 $\beta$ 未报告。

**Table 6：另一轮 A/B，人均全曝光系统口径**

| 偏置 | Clicks | Orders | AOV | GMV |
|---|---:|---:|---:|---:|
| 仅 purchase level | +8.8% | +2.4% | -2.9% | -0.6% |
| 再加 spending，弱 | +11.4% | -5.2% | +5.9% | +0.4% |
| 再加 spending，强 | +5.1% | -9.4% | +13.7% | +3.0% |

这才是偏置对全系统的证据：订单量与客单价可以互补，也存在 trade-off。局部通道 +26.7% 并不意味着全系统也提升 26.7%。

### 3.3 Ablation Study (消融实验)

**联合训练：Table 3 / Figure 5**。架构、参数预算、数据和目标相同；分开训练的粗排也收到分开训练的精排 KD，因此隔离了联合学习而非新增蒸馏。

| 设置，相对分别训练 | 召回 HR@1 | 粗排 CTR UAUC | 精排 CTR UAUC |
|---|---:|---:|---:|
| 只联合粗排与精排 | 不适用 | +0.17% | +0.21% |
| 三级联合，截断召回到共享上下文梯度 | +7.63% | +0.19% | +0.21% |
| 三级联合，允许召回梯度 | +15.44% | +0.28% | +0.31% |

只联合两排序任务时 CTR AUC 分别 +0.09%、+0.12%。三级共享上下文允许召回梯度后，召回 gains 近乎翻倍，说明生成任务也在塑造对排序有用的用户表示。该召回实验采用与 OneTrans-GR 相同的 backbone/预算，不能将 +15.44% 与主表 +69.36% 混为一谈。

**蒸馏：Figure 6**。移除 KD，粗排 CTR AUC -0.55%、UAUC -0.97%；精排变化不超过 0.04%。联合共享与 KD 相对分别训练，倒序率 -6.7%，top-10 重合覆盖 +31.4%、top-50 +13.5%。这些一致性指标只在粗排传给精排的候选上计算，未直接评估粗排已淘汰候选的反事实精排价值。

![Figure 8：决策维度的信息量与在线解码干预的区别](https://arxiv.org/html/2609.28589v2/decision_ablation.png)

**决策维度信息量：Figure 8(a)**。给单维度模型提供真实决策值进行 teacher forcing，$z_{oc}$ 各切片变化不超过 1%；$z_{disc}$ 的 click/cart/order/GMV/discovery HR@1 分别 +5.2/+2.3/+1.2/+0.9/+4.6%；$z_{ad}$ 的 click/cart/order/GMV/sponsored 分别 +20.5/+14.2/+10.5/+9.6/+11.8%。图中空白项未测，不能填 0。该实验测量正确决策携带多少信息，不能当作部署可达到的增益。

**决策能否控制生成：Figure 8(b)**。free-running beam search 下，强制 sponsored：广告 HR@1 +31.5%、GMV HR@1 +16.0%、click HR@1 -19.6%；强制多单：GMV HR@1 +12.8%、click -17.6%；强制探索：探索 HR@1 +3.1%。这表明 decoder 使用了前缀，但离线复现日志商品的 HR 与线上价值并不必然同向。

**前缀组织：Table 7**。将 order count 与 AOV 合为单 GMV token，使交易价值加权 HR@1 下降 9%；增加冗余购买指示变量不改变 HR@1。早期三二元决策链中，order 排在第一/第二/第三时，加权 HR@128 为 0.3287/0.3267/0.3252，order HR@128 为 0.4590/0.4548/0.4520。先生成的目标更占优，支持“独立维度相加、真正依赖才串联”；但该表不是当前四维配置的完整直接对照。

**结构：Figure 9**。以下均为精排 CTR 的单组件相对消融，不能累加：

| 设计对相应替代方案 | AUC | UAUC |
|---|---:|---:|
| Gated attention 对普通 attention | +0.08% | +0.15% |
| MoE 对 compute-matched dense FFN | +0.13% | +0.30% |
| 细粒度专家对同总参数较宽专家 | +0.01% | +0.04% |
| Shared expert 对无 shared expert | +0.02% | +0.07% |
| Sigmoid router 对 softmax router | +0.10% | +0.20% |

GQA 替换 full MHA 后精排质量基本不变。路由方式比进一步细化专家贡献更大；它们是独立单因素比较，不是 MoE 总收益的可加分解。

**稳定性：Figure 10–11 / Table 8**。三次重复实验中，RMSProp 的 CTR AUC/UAUC 标准差 0.085%/0.105%，Adam 降到 0.006%/0.012%；Adam 的 widening UAUC gain 约 +0.15%，AdamW 接近 +0.3%。无 QKNorm 的变宽 AUC/UAUC -0.04%/-0.01%，加 QKNorm 后 +0.09%/+0.16%；无 $\mu$P 的变宽 +0.03%/+0.07%，有 $\mu$P 后 +0.09%/+0.20%。加深无 Depth-$\mu$P +0.04%/+0.05%，有则 +0.08%/+0.11%。各实验参照窄模型不同，不能跨图相加。

**多模态与容量：Figure 12**。XS 的训练成本约为 L 的 1/46。XS 下 SimTier AUC/UAUC +0.07%/+0.10%，直接 embedding -0.05%/-0.10%；L 下 SimTier +0.08%/+0.14%，直接 embedding +0.21%/+0.33%。二者各自相对无多模态输入模型，不是串行叠加。作者推测小模型学不好多模态与可学习 item embedding 间的空间映射；这是解释假说，不是机制证明。

**训练与部署：Figure 13**。SNT 相对逐曝光编码在同硬件下训练 4.4 倍，序列特征存储减少 95%，非序列特征存储减半。召回两阶段 top-k 相对作者自己的单阶段实现 throughput 19.7 倍，单请求 beam latency 改善 2.3 倍；再一次性评分前缀，累计 27.6 倍 throughput，prefix latency 约降低 30%。它们不是相对已部署召回的 27.6 倍。

精排阶段无部署优化时只达旧精排 throughput 的 0.58 倍，kernel fusion 后 1.66 倍，FP8 后 2.16 倍；整套跨阶段共享历史另带来 1.53 倍级别收益，最终系统报告 3.2 倍 QPS。不同测量范围及四舍五入使这些数不能机械地精确连乘。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**共享边界划得合理**：不是勉强让轻量粗排与丰富精排使用同样特征和 token，而是只共享候选无关历史，保留各阶段预算和表征差异。前向读写边界与因果 mask 同时服务缓存复用、SNT 和联合训练。

**DCGR 提供可解释的多目标接口**：订单数量、订单价值、探索、广告供应分别对应日志可监督维度。偏置只改前缀概率、商品条件生成保持共享，既避免每个目标建立新通道，又不必把所有用户强制推到同一目标值。Table 5–6 直接展示了硬条件的风险和软调整的价值。

**有相对清楚的贡献隔离**：主表体现整体系统收益，联合训练对照匹配容量且保留 KD，结构消融匹配相应基线，通道覆盖与系统总 GMV 分开解释。因而可以分辨“联合学习有效”和“更大模型有效”不是同一项结论。

**规模改变最佳特征方案**：SimTier 与原始多模态 embedding 的优劣随容量反转，提醒在大模型场景重新评估人工特征，而不是沿用小模型时代的固定实践。

**算法和工程协同**：更多 FLOPs 不必导致更低 QPS，但必须有融合 kernel、合理缓存、top-k 实现及低精度 backbone 支撑。无优化时 0.58 倍吞吐尤其说明工程是主结果的重要组成部分。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确保留的工作**：CFG 尚未部署或评估；SNT 更长的周/月窗口留待后续；多模态容量解释仍是假说。不能把这些设想写成已验证能力。

**阅读者判断：复现与推广证据有限**。只有私有日志和一个工业部署，未提供公开 benchmark、代码、确切模型尺寸、专家配置及全部训练超参数。可补公开数据上的统一三级实验，并给出匹配参数、激活 FLOPs、GPU 内存及 latency 的多尺度比较。

**阅读者判断：线上统计透明度不足**。A/B 未报告持续时间、用户数量及置信区间，+9.74% 是作者报告值，不能据此独立判断统计显著性。建议报告多地区、多时间窗口结果及按用户聚类的置信区间。

**阅读者判断：决策预测误差与分布外 steering 风险**。Teacher forcing 使用真实结果，部署却依赖预测前缀；过强偏置可能选择训练支持不足的决策组合。应给出每个维度校准误差、joint-prefix 支持率、偏置强度扫描和用户分群安全约束，特别检查订单、CTR 与留存的代价。

**阅读者判断：并行独立假设可能遗漏相关性**。$z_{oc}$、$z_{disc}$、$z_{ad}$ 在用户条件下未必独立。可以比较联合轻量 head、低秩联合分布或部分依赖结构，验证更高信息量是否抵消额外 prefix 枚举和解码成本。

**阅读者判断：新增维度的枚举规模会增长**。当前少数离散维度可枚举，不代表随着业务维度增加仍然廉价。可测试候选前缀裁剪、分层 top-k 和受限联合搜索；同时检查稀有决策的召回覆盖。

**阅读者判断：跨阶段一致性不能直接证明减少了全部错删**。现有 inversion/top coverage 只覆盖粗排转发集合，对已被淘汰商品存在可见性限制。建议对更大候选池做反事实精排评分，报告 fine-rank oracle top-K 保留率和曝光选择偏差，而不只报告存活集合的一致性。

**阅读者判断：缓存成立有工程前提**。SNT 要求 append-only 到达顺序、严格 anchor 和可复用时间编码；迟到事件、回填、更改历史特征或窗口裁剪都可能影响这种一致性。应补迟到日志、特征修正和线上缓存失效策略的稳健性测试。

**最终结论**：本文最有价值的不是宣称生成式推荐取代所有排序，而是证明“保留工业漏斗，同时把长历史编码、容量、监督和业务召回统一起来”可以成为现实系统方案。阅读时应持续区分整体模型增益、同容量联合学习增益、召回通道归因收益和真实系统收益。
