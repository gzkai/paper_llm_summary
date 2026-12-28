# TokenFormer: Unify the Multi-Field and Sequential Recommendation Worlds

> **Authors**: Yifeng Zhou*, Yuehong Hu*, Zhixiang Feng*, Junwei Pan*, Kaihui Wu, Hanyong Li, Shangyu Zhang, Shudong Huang, Zhangbin Zhu, Chengguo Yin, Haijie Gu, Jie Jiang。前四位作者共同贡献。
> **Affiliation**: Tencent Inc.，腾讯，深圳。
> **Venue**: arXiv preprint，2026。源码中的 KDD/WWW-style Draft 和 2025 是模板元信息，不能据此认定录用会议或发表年份。
> **Links**: [arXiv v1](https://arxiv.org/abs/2604.13737v1)
> **发表日期依据**: arXiv 首次提交日期 2026-04-15；页面仅列出 v1。
> **正文来源**: `/data/workspace/arxiv_papers/src/2604.13737/unpacked/main.tex` 及其实际引用的 `0.abstract.tex`、`1.introduction.tex`、`related_work.tex`、`2.problem_setup.tex`、`6.unified_architecture.tex`、`8.experiments.tex`、`9.conclusion.tex`、`appendix.tex`、`7.discussion.tex`，并核对 `sections/macros.tex`。正文从 LaTeX 源码完整读取，没有以 HTML 正文替代，也未降级到论文 PDF。
> **图片来源**: https://arxiv.org/html/2604.13737 。实际图片路径包含 `2604.13737v1`，与源码及元数据版本一致；图号和图注已匹配。图2、图8、图9另做视觉核对。
> **完整性**: 已覆盖摘要、引言、相关工作、问题定义、方法、训练、全部主实验、结论、复杂度与 serving 优化附录、MI/谱诊断附录、附加讨论。HTML 图7无可引用的 `<img>`，使用正文给出的数值和文字描述；不影响正文完整性。原文存在 loss 定义、掩码层边界和 GFLOPs 数值口径等不一致，以下明确指出。
> **代码**: 已读取源码及 arXiv 元数据中未见作者提供的项目代码链接。

---

## 1. Quick Overview (快速概述)

**Problem (问题)**：传统推荐系统通常将静态多字段特征交互和动态用户行为序列分开建模。直接把两类 token 放进同一个 Transformer，虽然能增加标签相关信息，却可能使静态低信息特征的低维结构影响行为表征，形成 Sequential Collapse Propagation（SCP，序列坍塌传播）。

**Method (方法)**：TokenFormer 将静态字段、历史物品/动作和候选物品串成统一 token 流，通过同构 decoder-only 块处理；浅层用全因果注意力完成跨类型融合，深层用逐层缩小的滑窗并屏蔽静态字段，注意力输出再与输入投影生成的 sigmoid 门控做逐元素乘法。

**与相关工作的区别**：按照本文对相关工作的归纳，InterFormer、HyFormer、Kunlun 等仍采用交织组件、query 解码或每层双分支；TokenFormer 更强调单一流、共享交互算子和层间职责分工。门控和滑窗本身并非首次提出，主要贡献是把它们组织成针对统一推荐 SCP 问题的架构与诊断框架。

**Results (效果)**：KuaiRand-27K 上，User-Centric 设置的 TokenFormer-S Macro AUC 为 0.86043，相比 Transformer 0.85467 绝对增加 0.00576；New Impression Only 设置为 0.85161，相比该组最强基线 HyFormer 0.85063 增加 0.00098。微信视频号广告线上 A/B 测试报告 GMV 相对提升 4.03%；解耦 serving 的吞吐从 126 增至 695 QPS。

**一句话判断**：值得借鉴的是“浅层充分融合、深层限制反复混合、用输入依赖的乘法门控增强表征”，但有效秩提升不等于严格证明坍塌被消除，实验也不能支持所有场景下同时优于最强基线的效率。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入依次为静态多字段特征 $\mathcal F$、分隔符、历史行为 $\mathcal T$、分隔符和候选物品 $\mathcal V$。每个 token 被映射到共同的 $d$ 维空间，经过 $L$ 层 Unified Interaction Block（UIB，统一交互块），在指定监督位置接动作预测头。

![Figure 2：TokenFormer统一token流与UIB架构](https://arxiv.org/html/2604.13737v1/frameworkv1.png)

图2左侧展示浅层全因果掩码以及深层 Shrink & Discard，右侧展示归一化、Q/K/V/G 投影、RoPE、乘法门控与残差 FFN。图中 New Impression 的 BCE 标记与正文统一 softmax CE 公式不完全一致，不能直接视为已明确的实现。

**输入长度及维度**：设静态字段数为 $M$，历史行为步数为 $T$，候选 token 数为 $K$，分隔符数量为 $N_{\rm sep}$。

```math
S_L = \begin{cases}
M+T+K+N_{\rm sep}, & \text{不显式插入动作 token},\\
M+2T+K+N_{\rm sep}, & \text{物品与动作交替编码}.
\end{cases}
\qquad X^{(0)}\in\mathbb R^{S_L\times d}.
```

$S_L$ 是总 token 长度；$X^{(0)}$ 的每一行对应一个 token。动作感知情况下排列为 $[f_1,\ldots,f_M,\mathrm{sep},s_1,a_1,\ldots,s_T,a_T,\mathrm{sep},c_1,\ldots,c_K]$。$s_t$ 表示历史物品，$a_t$ 表示其动作，$c_k$ 表示候选物品。正文没有完整报告实际字段清单、历史截断长度、词表规模或每种行为 token 内部特征聚合细节。

**输出**：$X^{(L)}\in\mathbb R^{S_L\times d}$ 中被选中的行进入动作空间预测头。这里的统一建模服务于响应预测/排序；即使使用 NTP，也不能自动理解为生成语义 ID 或直接生成推荐物品列表。

**交互覆盖与方向**：论文按概念列出字段内、行为内、候选内、字段与行为、行为与候选、字段与候选六类关系。但实际掩码是因果的：后置行为和候选可以读取前缀字段，前置字段不能直接读取未来行为和候选。“覆盖关系类型”不等于任意方向都双向可见，多候选间可见性还需单独核实。

### 2.2 Core Modules (核心模块详解)

**模块一：类型感知位置分配与 RoPE**

**功能**：让静态字段不被强行赋予时间顺序，同时为行为与候选提供相对位置。

**输入/输出**：各 token 的类型和位置，输出 RoPE 所用位置索引；Q/K 旋转后形状不变。

```math
p_i=\begin{cases}
0, & x_i\in\mathcal F,\\
\operatorname{pos}(x_i), & x_i\in\mathcal T,\\
S_L+1, & x_i\in\mathcal V.
\end{cases}
\qquad
(R_mq)^\top(R_nk)=q^\top R_{n-m}k.
```

$p_i$ 是 token 的 RoPE 位置；$\operatorname{pos}$ 是行为的时间索引；$R_m,R_n$ 是相应位置的旋转矩阵；$q,k$ 为 query 和 key。所有静态字段位置相同，使字段间相对旋转为单位矩阵，位置项不会人为改变静态字段间打分。所有候选也使用相同目标位置。

**直觉理解**：对静态字段只比较语义，对历史行为额外考虑相对时间。模型不使用显式 type embedding，而用分隔符界定分段。注意：静态字段共享 RoPE 位置并不消除因果掩码带来的字段排列顺序影响；分隔符的具体位置赋值、物品/动作的精确时间索引口径未充分说明。

**模块二：Bottom-Full-Top-Sliding（BFTS，底层全局、顶层滑窗）**

**功能**：浅层建立跨类型信息融合，深层减少远距离混合和对静态字段的重复读取。

**输入/输出**：归一化后的层输入 $X^{(l)}$，输出同宽度注意力表示 $A^{(l)}$。单头注意力的 Q/K 维度为 $S_L\times d_k$；多头拼接和输出投影的完整实现细节未报告。

```math
A^{(l)}=\operatorname{Softmax}\left(
\frac{\mathcal R(Q,\Theta)\mathcal R(K,\Theta)^\top}{\sqrt{d_k}}
+\mathcal M^{(l)}\right)V.
```

$Q,K,V$ 分别是输入的 query、key、value 投影；$\mathcal R$ 为 RoPE；$\Theta$ 表示旋转参数；$d_k$ 是单头 key 维度；$\mathcal M^{(l)}$ 是加性可见性掩码。此处的 $K$ 是 key 矩阵，与候选数量 $K$ 含义不同。

```math
\mathcal M^{(l)}_{i,j}=\begin{cases}
0,& j\le i\ \text{且}\ i-j<\omega(l),\\
-\infty,&\text{其他情况},
\end{cases}
\qquad
\omega(l)=\begin{cases}
\infty,&l\le l_f,\\
w_l,&l>l_f.
\end{cases}
```

$i$ 为接收 token 的流索引，$j$ 为被读取 token 的流索引；$l_f$ 为全因果注意力层数，剩余 $l_s$ 层使用滑窗，总层数 $L=l_f+l_s$；$w_l$ 是滑窗宽度。深层宽度按层递减。窗口距离按流索引计算，不是静态字段共享的 RoPE 位置。

**Non-Sequence Token Discarding（静态 token 屏蔽）**：在进入深层阶段后，将行为/候选对最前面 $M$ 个字段 token 的注意力强制置为不可见。

```math
\mathcal M^{(l)}_{i,j}=-\infty,
\qquad i\in[M,S_L-1],\quad j\in[0,M-1].
```

**直觉理解**：先让后置 token 吸收用户画像，再要求后续层利用已融合的表示精炼兴趣，避免每层都直接回看静态字段。这不是完全丢掉静态信息，也不证明在实现中真的删除张量；正文明确描述的是屏蔽访问。

**实现边界待核实**：正文文字说“after layer $l_f$”，掩码式却写 $l\ge l_f$，与全注意力层式的 $l\le l_f$ 存在边界冲突。复现前应确定第几个块开始屏蔽，不能静默照抄。

**模块三：Non-Linear Interaction Representation（NLIR，非线性交互表示）**

**功能**：使用输入依赖、维度级别的非线性乘法调制注意力输出，增强显式交互并缓解低秩结构传播。

**输入**：$X^{(l)},A^{(l)}\in\mathbb R^{S_L\times d}$。**输出**：相同形状的门控交互结果和注意力残差状态。

```math
G^{(l)}=X^{(l)}W_g^{(l)},\qquad W_g^{(l)}\in\mathbb R^{d\times d},
```

```math
\widetilde I^{(l)}=\sigma(G^{(l)})\odot A^{(l)},
\qquad I^{(l)}=X^{(l)}+\widetilde I^{(l)}.
```

$W_g^{(l)}$ 为门控投影矩阵，$G^{(l)}$ 为门控 logits，$\sigma$ 为 sigmoid，$\odot$ 为逐元素乘法，$I^{(l)}$ 是注意力残差之后的状态。

**直觉理解**：注意力回答“从哪些 token 读信息”，门控回答“当前 token 应保留读取结果的哪些维度”。它不是单个标量权重，不是只对静态 token 使用，而是统一作用于层内 token 表示。门控依赖 $X^{(l)}$，因此不同 token 和不同样本可以采用不同维度的调制。

**证据边界**：维度依赖的非线性可能增加表达自由度，但上述式子本身不保证有效秩单调增大或数学秩永不下降；改善主要由本文实验证实。普通 softmax attention 整体也并非线性，论文所谓“linear attention output”主要指缺少 NLIR 的输出混合，不应与线性时间复杂度 attention 混同。

![Figure 5：门控前后行为表示有效秩对比](https://arxiv.org/html/2604.13737v1/figure/effective_rank_xgy_summary.png)

图5比较层输入、注意力输出及门控交互后的有效秩；它支持早期门控缓解维度退化，不等于所有层的坍塌都被完全消除。

**模块四：SwiGLU FFN 与残差更新**

**功能**：对融合后的状态执行非线性特征变换，并通过残差保留原状态。

```math
Z^{(l)}=\operatorname{RMSNorm}(I^{(l)}),
```

```math
H^{(l)}=\left[\operatorname{Swish}(Z^{(l)}W_1)
\odot(Z^{(l)}W_2)\right]W_3,
\qquad X^{(l+1)}=I^{(l)}+H^{(l)}.
```

$Z^{(l)}$ 是归一化状态，$W_1,W_2,W_3$ 是可学习矩阵，$H^{(l)}$ 为 FFN 输出；$\operatorname{Swish}(z)=z\sigma(z)$。若中间宽度为 $d_{\rm ff}$，形状兼容时 $W_1,W_2$ 为 $d\times d_{\rm ff}$、$W_3$ 为 $d_{\rm ff}\times d$，但实际 $d_{\rm ff}$ 未报告，此处只解释形状关系，不补造配置。为了避免原文重复使用 $\widetilde I$ 带来的歧义，笔记将归一化后的状态记为 $Z$。

### 2.3 Training Strategy (训练策略)

**监督位置决定训练范式**：User-Centric 对历史流使用密集自回归监督，New Impression Only 仅对当前曝光候选/末端决策位置计算 loss，历史行为只作为上下文。两种设置共享主干，但监督样本数和语义不同，不能跨组直接做公平 AUC 对比。

**Loss Function**：正文给出线性动作预测头及 softmax Cross-Entropy（CE，交叉熵）。为消除正文 $N/A$ 混用，以下统一将动作类别数记为 $A$。

```math
\ell_t=W_LX_t^{(L)}+b_L\in\mathbb R^A,
\qquad W_L\in\mathbb R^{A\times d},\quad b_L\in\mathbb R^A,
```

```math
\mathcal L_{\rm CE}=-\frac1{|\mathcal I_{\rm loss}|}
\sum_{t\in\mathcal I_{\rm loss}}
\log\frac{\exp(\ell_{t,c_t})}{\sum_{a=1}^{A}\exp(\ell_{t,a})}.
```

$\mathcal I_{\rm loss}$ 是被监督位置集合；$X_t^{(L)}$ 是最终位置表示；$\ell_t$ 是动作 logits；$c_t$ 为真实动作类别；$W_L,b_L$ 是预测头参数。优化对象是主干、门控、embedding 和预测头中的可学习参数。

**直觉理解**：只在选定位置上奖励正确动作的高预测概率。User-Centric 让历史上的更多步骤提供监督；New Impression Only 更贴近每次曝光候选的排序目标。

**重要复现疑点**：图2将 New Impression 标为 BCE，附录的动作标签又定义成多标签二分类向量，而上述 softmax CE 假定单一类别。正文没有解释从多标签动作到互斥类别的转换，也未提供两种设置各自的完整 loss 实现。因此不能断言实际线上/离线训练完全使用同一 softmax CE。

**梯度口径**：历史位置没有直接 loss，不代表历史上下文被 stop-gradient；候选 loss 仍可能经 attention 回传到历史表示与共享参数。正文“历史不贡献 loss gradients”的措辞不能当作明确的 detach 实现。

**训练技巧**：AdamW，初始学习率 0.001，使用 NTP 组织监督。batch size、训练轮数、weight decay、warmup、学习率衰减、dropout、负采样及完整数据增强方案均未报告。没有足够证据把它写成 item-vocabulary sampled softmax 或某种特定负采样方法。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：公开实验使用 KuaiRand-27K，约 27k 用户轨迹；作者给出训练/验证/测试为 19k/2k/5k 的划分。这三个近似数合计约 26k，与“27k”不是精确一致口径，不能补造剩余样本去向。具体用户划分清单、时间切分和去重/过滤步骤未报告。工业实验使用腾讯广告海量日志，描述为十亿级交互，但未公开精确用户数、字段数或训练样本数。

**评价指标**：离线 Macro AUC 越高越好。正文没有完整交代用于宏平均的动作清单和各动作 AUC 表；附录以点击、点赞、关注、评论、转发为动作举例，不能据此认定这就是实际全部任务。线上另报告相对 AUC、GMV 和 serving QPS。

**主要 Baselines**：User-Centric 使用 Transformer、HSTU、HSTU-Ultra；New Impression Only 使用 Transformer*、OneTrans、HyFormer。两组训练目标不同，参数量与 GFLOPs 也并未匹配，比较应以组内为主。

**模型规模（表2）**：

| 模型 | 深度 | 隐藏维度 | Attention heads |
|---|---:|---:|---:|
| TokenFormer-T | 4 | 64 | 4 |
| TokenFormer-S | 4 | 256 | 4 |
| TokenFormer-M | 6 | 256 | 4 |
| TokenFormer-L | 8 | 256 | 8 |

本文最好展示的 BFTS 配置是 2F2S，即两层全因果注意力接两层滑窗，窗口为 `[32,16]`。M/L 的完整窗口调度和全局层分配未详细报告。

### 3.2 Main Results (主实验结果)

**表1：KuaiRand-27K 主结果**

| 范式 | 模型 | Macro AUC | 相比组内Transformer的绝对ΔAUC | 参数 | GFLOPs |
|---|---|---:|---:|---:|---:|
| User-Centric | Transformer | 0.85467 | 0 | 3.41M | 3.7 |
| User-Centric | HSTU | 0.85694 | +0.00227 | 0.50M | 0.3 |
| User-Centric | HSTU-Ultra | 0.85762 | +0.00295 | 0.50M | 0.2 |
| User-Centric | TokenFormer-T | 0.85967 | +0.00500 | 0.48M | 0.8 |
| User-Centric | TokenFormer-S | 0.86043 | +0.00576 | 3.77M | 3.5 |
| User-Centric | TokenFormer-M | 0.86116 | +0.00649 | 5.64M | 5.3 |
| User-Centric | TokenFormer-L | 0.86282 | +0.00815 | 10.14M | 9.8 |
| New Impression Only | Transformer* | 0.84019 | 0 | 3.41M | 3.7 |
| New Impression Only | OneTrans | 0.84663 | +0.00644 | 3.91M | 0.1 |
| New Impression Only | HyFormer | 0.85063 | +0.01044 | 2.78M | 0.2 |
| New Impression Only | TokenFormer-S* | 0.85161 | +0.01142 | 3.77M | 3.5 |

原表的 AUC 增量用 ‰ 表示，数值是绝对 AUC 差乘 1000，而不是除以 baseline 的相对增幅。以下相对提升均为阅读者按 `(方法-baseline)/baseline×100%` 自行计算。

- TokenFormer-T 相比 HSTU-Ultra 增加 0.00205 AUC，即 0.205 个百分点、约 0.239% 相对提升；参数相近，但 GFLOPs 为其 4 倍，不能声称同时更省计算。
- TokenFormer-S 相比 Transformer 增加 0.00576，即 0.576 个百分点、约 0.674% 相对提升；两者参数量接近，表1计算量也接近，适合观察架构收益。
- TokenFormer-L 相比 HSTU-Ultra 增加 0.00520，即约 0.606% 相对提升，但参数量与计算量显著更大，这不是等预算比较。
- TokenFormer-S* 相比 HyFormer 增加 0.00098，即 0.098 个百分点、约 0.115% 相对提升；GFLOPs 为 3.5 对 0.2，约 17.5 倍。这一组是小幅精度收益换取较大计算量。

**MI 与维度鲁棒性分析（图1、3、4、5、9、10）**：

![Figure 3：不同KMeans聚类数下的标签互信息](https://arxiv.org/html/2604.13737v1/figure/kmeans_mean_per_action_mutual_information_mi_curves_zoomed_exp.png)

图3以 KMeans 将连续表示离散化，再测 cluster 与动作标签的 MI。序列加静态字段的朴素 Transformer 比 sequence-only 的判别信息更多；BFTS 和 NLIR 进一步改善，多数聚类粒度下组合方案较好。图中是 scaled MI，没有完整原始数值表，不能从图估读出精确百分比。

附录设 $K\in\{4,8,16,32,48,64,96\}$，另讨论逐维 KSG MI 求和和多随机种子聚合。动作权重默认正样本计数，但这种权重实际更偏重高频动作，与附录“避免高频动作压制稀有动作”的文字动机有张力。逐维 MI 之和也不等于联合表示与标签的真实互信息，可能重复计算冗余维度。

```math
I(C;Y^{(a)})=\sum_{c,y}p(c,y)\log\frac{p(c,y)}{p(c)p(y)}.
```

$C$ 是聚类编号随机变量，$Y^{(a)}$ 是动作 $a$ 的二值标签；$p(c,y)$ 为联合概率，$p(c),p(y)$ 为边缘概率。它衡量某种离散表示划分对标签有多少信息，不是无偏的“完整表示信息量”。

![Figure 9：跨层及块内不同阶段的有效秩轨迹](https://arxiv.org/html/2604.13737v1/figure/erank_trajectory_mean_std_all.png)

谱诊断先中心化表示矩阵，再 SVD；$d=256$，最多采样 10,000 个 item/candidate tokens。正文图注强调行为 token，附录采样定义又包含 candidate，分析人群口径应在复现时对齐。

```math
\bar X=X-\mathbf 1\mu^\top=U\Sigma V^\top,
\qquad p_k=\frac{s_k}{\sum_j s_j},
\qquad r_{\rm eff}=\exp\left(-\sum_kp_k\log p_k\right).
```

$\mu$ 是列均值，$s_k$ 为奇异值，$p_k$ 为归一化奇异值分布，$r_{\rm eff}$ 为熵有效秩。有效秩大表示更多奇异方向得到利用；它并非非零奇异值个数，也不是严格的数学秩。原文使用奇异值而非平方奇异值分布，因此不能直接当成精确的方差占比。

图9视觉上显示：统一 Transformer 的注意力输出有效秩低于 sequence-only；NLIR 在第一个注意力阶段改善尤其大；两种残差均显著影响有效秩轨迹。完整 TokenFormer 大部分后续阶段优于朴素统一 Transformer，但不是每个阶段都高于单独组件，也不是所有阶段都高于 sequence-only。因此“缓解 SCP”比“完全恢复且始终最大化维度”更准确。

图10展示归一化奇异值 $s_k/s_1$：门控方案谱尾相对更重，与有效秩观察互补。二者仍是相关性证据，不构成对静态字段引起坍塌这一因果链的严格证明。

**层间注意力与计算效率（图6、7、8）**：

![Figure 6：深层回看静态字段与BFTS局部精炼](https://arxiv.org/html/2604.13737v1/attn.png)

作者指出 vanilla Transformer 深层仍持续关注最前面的静态字段，感受野从中间阶段 40.0 扩大到后期 46.4；TokenFormer 浅层的平均感受野为 52.7，之后显式收窄。正文对 40.0 的阶段归属表述略有混用，不能据此补造每层完整感受野序列。

![Figure 8：BFTS顺序与窗口宽度的精度计算权衡](https://arxiv.org/html/2604.13737v1/figure/gflops_auc.png)

图8最佳配置为 2F2S、窗口 `[32,16]`，AUC=0.86043、GFLOPs=3.5275；4F 的 AUC 低 0.00085；2S2F 低 0.00618；统一 `[32,32]` 窗口低 0.00153。过早滑窗会阻止跨字段融合，过宽或过窄窗口均可能损害效果；并不能据此推出所有递减窗口都优于所有等宽窗口。

**GFLOPs 口径不一致**：正文说 2F2S 相比 4F 减少 201‰（若是相对减幅即 20.1%）；图8标 4F 相比最佳配置 `+201‰`，但散点坐标约 3.7 对 3.5275，只对应约 4.7% 的减幅。表1四舍五入后 3.7 对 3.5 对应约 5.4%。这几种说法无法相互验证，因此保留“上层滑窗降低部分计算量”的方向性结论，不采信精确 20.1% 的降幅。

**Scaling 分析**：T→S→M→L 的 AUC 持续增加，但作者称大于 L 后在公开数据上趋于饱和，工业海量数据上仍有收益。没有给出幂律拟合、指数、固定 token/compute 预算或工业完整曲线；更稳妥的理解是经验规模扩展观察，而非已验证定量 Scaling Law。

**工业结果**：

| 实验 | 基线/条件 | 原文结果 | 解释 |
|---|---|---|---|
| 工业AUC消融 | 增量训练的DLRM生产模型 | 全attention版本 −0.16%；BFTS版本 +0.14%；BFTS+NLIR +0.22% | 均为相对AUC变化，非百分点 |
| 微信视频号广告A/B | 2026年1月至2月；实验模型占5%线上流量 | GMV +4.03% | 实验模型先用两年历史数据从头训练，生产基线持续增量训练 |
| 解耦serving | 直接joint encoding 对解耦推理 | 126→695 QPS | 阅读者计算约5.52倍，原文写5.5倍 |

GMV 是业务指标，不能与 AUC 相对提升直接相加或换算。论文未提供线上置信区间、显著性、精确样本量、实验随机化细节、硬件及延迟分位数；A/B 的新模型训练配方也与生产基线不同，不能将全部 GMV 改善无条件归因于 BFTS 和 NLIR。

### 3.3 Ablation Study (消融实验)

> **Figure 7**：左侧为注意力感受野直方图，右侧为架构消融 AUC。HTML 无独立可引用图片链接，以下使用正文报告值。

| 消融或替换 | 参照 | 原文ΔAUC | 解读 |
|---|---|---:|---|
| 单独加NLIR | Vanilla Transformer | +0.00487 | 门控有独立收益 |
| 单独采用BFTS | Vanilla Transformer | +0.00491 | 分层范围有独立收益 |
| 全部四层滑窗4S | Vanilla Transformer，正文消融口径 | −0.03635 | 过早局部化破坏全局融合 |
| 4S | 最佳2F2S，图8口径 | −0.04211 | 两种降幅使用不同参照，不能混写 |
| 2S2F | 最佳2F2S，图8 | −0.00618 | 同样层数但顺序错误仍明显变差 |
| `[32,32]` | `[32,16]`，同为2F2S | −0.00153 | 适当收缩优于该等宽设置 |

正文独立 BFTS 相比 vanilla 增加 0.00491，而图8的 2F2S 相比 4F 只增加 0.00085，可能涉及不同门控配置，但原文没有完整消融配置矩阵，应分别按各自口径引用。

图8的 4S 相比最佳值低 0.04211，结合 0.86043 得到约 0.81832；正文相对 vanilla 的降幅 0.03635，与 0.85467−0.03635=0.81832 一致。这一处可以通过两个不同参照解释，并不是数字冲突。

综合来看，单独 NLIR 和 BFTS 的绝对收益接近，不能简单宣称其中一个远比另一个重要。表1 S 相比 vanilla 的总收益 0.00576 也不是两个独立收益相加，提示两者部分作用重叠。缺少固定预算、全配置、多种子误差的完整消融表，不能精确量化交互贡献。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**从“能融合”推进到“融合后表征是否健康”**：SCP 将统一推荐的风险具体化为静态字段低信息结构与行为表示的交互问题。联合检查任务 AUC、标签 MI、有效秩和注意力模式，比只看最终指标更有诊断价值。

**层间职责分工清晰**：浅层负责跨类型全局交互，深层负责局部行为精炼。对工业长序列系统，可将“何时停止反复读取静态字段”当成独立设计变量，而不是所有层机械重复相同 attention mask。

**门控容易迁移**：NLIR 在注意力输出上引入输入依赖的维度调制，既保留统一流，也不强制新增单独静态交互网络。其思路可在现有排序 Transformer 中做小规模对照，但有效性仍需实验确认。

**serving 优化值得单独关注**：附录将用户侧编码一次并压缩为 $N$ 个 summary tokens，随后与每个候选广告组合评分，减少重复用户计算。

```math
C_{\rm joint}=O\big(B(L_u+L_a)^2d\big),
\qquad
C_{\rm decoupled}=O\big(L_u^2d+B(N+L_a)^2d\big).
```

$B$ 为候选数，$L_u,L_a$ 分别为用户侧与广告侧 token 数，$N<L_u$ 为压缩后的用户 summary token 数，$d$ 为隐藏维度。直觉上，同一请求不必为每个广告重复编码完整用户历史。附录未交代 summary token 的完整构造及训练/推理对齐，因此不是可直接照抄的完整 serving 方案。

**复杂度结论要分层理解**：若总 token 长度为 $S$，总注意力成本约为 $O(l_fS^2d+\sum_{l>l_f}Sw_ld)$。上层滑窗在固定窗口下对长度线性，但保留全局浅层后，整个主干对长度仍含二次项，不能笼统写成端到端线性复杂度。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确报告的限制**：KuaiRand-27K 上模型超过 L 后出现收益饱和，作者归因为数据量不足与轻微过拟合。窗口宽度需调优，过宽引入噪声、过窄截断相关行为。作者没有提供系统化独立 limitations 章节。

**阅读者判断：SCP 更像可信经验假说，而非完整因果证明**。建议控制字段基数、频率偏斜和信息熵，固定模型/预算，仅改变静态 token 的秩或分布；同时测量序列 effective rank、任务 AUC 和 label MI，验证传播是否确由低信息字段造成。不要把高有效秩本身当作目标，因为纯噪声也能增加维度。

**阅读者判断：公平性与统计稳健性仍不足**。建议补充同参数、同GFLOPs、同训练数据量的 Pareto 曲线；尤其与 HSTU-Ultra 和 HyFormer 做匹配预算对照。补齐主 AUC 多种子均值/误差和线上置信区间，以验证 0.00098 等较小差值是否稳定。

**阅读者判断：关键实现口径需补齐**。优先澄清 CE/BCE、多动作标签、监督位置、是否梯度截断、全局层与 discard 边界、多候选间掩码、字段/分隔符顺序，以及 embedding 参数计数口径。补齐这些内容比直接扩大参数量更有助于可靠复现。

**阅读者判断：RoPE 和门控不具备文中某些强表述所暗示的普适保秩保证**。共享旋转确实是等距变换，但不同 token 使用不同旋转、后续 attention 混合及非线性仍会改变整体矩阵谱。建议比较 learned absolute position、无位置、标准 RoPE、type-aware RoPE 的独立消融，并实际检查长度外推，而不是仅凭正交性质宣布完全消除坍塌。

**阅读者判断：服务端统一与解耦之间的折中需要量化**。建议公开用户 summary token 数 $N$ 的精度/吞吐曲线、缓存更新机制、硬件、p50/p95/p99 延迟，并检查压缩后的候选交互是否牺牲原始长历史相关性。附录写出的复杂度差公式也不能严格由两式直接相减得到，可靠结论应以原始两式和真实测量为准。

**迁移建议**：先在现有统一排序主干中测试 NLIR 与 2F2S `[32,16]`，再独立消融静态字段屏蔽和 type-aware RoPE；同时监测预测指标与谱诊断。该配置是本文数据上的结果，不是所有序列长度和业务域的默认最优。本文只覆盖一个公开数据集和专有广告系统，跨域泛化仍待验证。

**最终评价**：TokenFormer 的最大价值在于提出统一推荐中的表征健康问题，并以分层 attention 和乘法门控给出可实验验证的解决方向。结果支持“在所测条件下缓解坍塌并提高精度”，但不支持“坍塌严格消失”“全模型线性复杂度”或“相对所有强基线都更快更准”等更强结论。
