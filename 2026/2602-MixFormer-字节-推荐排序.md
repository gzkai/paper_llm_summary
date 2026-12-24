# MixFormer: Co-Scaling Up Dense and Sequence in Industrial Recommenders

> **Authors**: Xu Huang, Hao Zhang, Zhifang Fan, Yunwen Huang, Zhuoxing Wei, Zheng Chai, Jinan Ni, Yuchao Zheng, Qiwei Chen
> **Affiliation**: ByteDance Inc.（字节跳动，中国上海、北京、杭州）
> **Venue**: KDD 2026（arXiv 页面明确标注 Accepted by KDD 2026；论文 DOI：10.1145/3770855.3818447）
> **Version**: 首次提交 2026-02-15；本笔记解读最新 v2，修订于 2026-07-02。
> **Links**: [arXiv](https://arxiv.org/abs/2602.14110) | [HTML v2](https://arxiv.org/html/2602.14110v2) | [PDF v2](https://arxiv.org/pdf/2602.14110v2)
> **Code**: 已读取的原文与摘要页面未提供公开代码链接。
> **阅读范围**: 已阅读全文与 10 页 PDF，重点对照 PDF 第 4—8 页的架构、表格和实验图。本笔记将原文事实、根据表格计算的结果、工程推断分别标注。

---

## 1. Quick Overview (快速概述)

- **Problem（问题）**：工业排序通常先用 sequence 模块压缩用户历史，再交给 dense feature-interaction 模块。两个模块的参数和计算独立，在有限算力下，一边扩容会挤占另一边预算；高阶 user-item-context 语义又很难逐层参与序列聚合。
- **Method（方法）**：MixFormer 把 RankMixer 风格的特征交互、query-conditioned cross-attention（查询条件化交叉注意力）和逐头融合放进同一个反复堆叠的 block。每层先更新 query，再用这个 query 读取历史行为，最后把聚合结果写回 query。
- **Results（效果）**：在两周、万亿级交互的抖音离线数据上，medium 版本在接近 STCA→RankMixer 的 dense 参数量下，四项 AUC/UAUC 指标均更好，GFLOPs/Batch 从 6,736 降到 3,503，降幅约 48.0%；UI-MixFormer 再降到 2,242，约降低 36.0%。
- **Online（在线）**：相对线上 STCA→RankMixer，抖音整体使用时长 +0.2799%，抖音极速版 +0.4105%；活跃天数分别 +0.0415%、+0.0252%。这些是论文报告的两周 A/B 相对变化，不等同于广告收入或 GMV 收益。
- **核心判断**：最值得借鉴的是“高阶 query 驱动逐层序列读取”及其 request-level 计算复用。它不是把所有历史 token 和特征 token 拼成一个全量 self-attention，也不是生成式 next-item 模型；名称中的 Transformer-style 不应理解为完整复用标准 decoder。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

![Figure 1：MixFormer 总体架构及三个核心模块](https://arxiv.org/html/2602.14110v2/framework_v2.svg)

**来源**：原文 §3.1—3.3、Figure 1，PDF 第 3—4 页。

整体路径：

~~~text
user / item / context features
  → feature-specific embedding → concat → split/project → N 个 feature heads
  → [Query Mixer → Cross Attention → Output Fusion] × L
  → task-specific networks → 多任务预测

行为历史 S
  → 每层独立的 action FFN → 按 head 分割 → K / V
  → 供该层 Cross Attention 读取
~~~

引入 batch 维度后，可按下列形状理解：

| 张量 | 形状 | 含义 |
|---|---|---|
| 非序列拼接向量 | B × D_ns | 所有非序列特征的 embedding 拼接 |
| 非序列 feature heads X | B × N × D | N 个特征头，每头 D 维 |
| 行为序列 S | B × T × D_s | T 个行为，行为由 ID、动作、时间和 side information 构成 |
| 每层 action latent H | B × T × ND | 原文式 (5) 的序列 latent 宽度 |
| 每头 K、V | B × T × D | 各 query head 的行为 memory |
| Query 与 block 输出 | B × N × D | 被逐层更新的紧凑状态 |

这里 N 是固定数量的非序列 feature heads，也直接作为 cross-attention heads；T 是行为数，L 是 block 层数。每个 feature head 不必严格对应一个自然 feature field，因为原文按拼接向量的连续区间切分。

**与既有架构的差别**：

| 方案 | 序列和 dense 的连接方式 | query 能否在深层持续利用历史 |
|---|---|---|
| STCA→RankMixer | 序列输出先压缩，再输入 dense backbone | 后续 dense 层不重新访问完整历史 |
| STCA⊕RankMixer | 两条独立参数支路，末端拼接 | 两支路的深层交互有限 |
| MixFormer | 每层特征交互→历史读取→融合 | 可以；下一层 query 已包含上一层读取结果 |

“统一参数化”是指融合后的 seq/non-seq 状态在共同 backbone 的 FFN 中继续变换，而不是要求所有 head、所有层、序列与 query 投影都共享同一组权重。

### 2.2 Core Modules (核心模块详解)

#### A. Feature Embedding and Splitting（特征嵌入与切分）

- **功能**：把异构非序列字段转换成固定数量、统一宽度的 heads，作为后续 backbone 的 query 状态。
- **输入**：M 个非序列字段，各 embedding 宽度为 d_m。
- **输出**：X ∈ R^(N×D)。
- **关键公式**，原文式 (1)—(2)：

$$
e_{ns}=[e_1;e_2;\cdots;e_M],\qquad D_{ns}=\sum_{m=1}^{M}d_m
$$

$$
x_j=W_j\,e_{ns}[d(j-1):dj],\qquad d=D_{ns}/N,\quad j=1,\ldots,N
$$

- e_m：第 m 个 feature 的 embedding。
- W_j ∈ R^(D×d)：第 j 个 head 的独立投影矩阵。
- D_ns：拼接后的总宽度；d 是切分宽度；D 是输出 head 宽度，二者不同。
- **直觉理解**：不是把所有字段压成一个 query，而是保留 N 个可以专门化的子空间，让不同方面的语义分别读取用户历史。
- **复现边界**：等分要求 D_ns 能被 N 整除；原文未说明不能整除时的 padding、投影或分组方案。

#### B. Query Mixer（查询混合器）

- **功能**：不使用非序列 heads 之间的相似度 attention，仍然完成跨 head 信息交换和非线性特征交互。
- **输入/输出**：X、P、Q 均为 N × D。
- **关键公式**，原文式 (3)—(4)：

$$
P=\operatorname{HeadMixing}(\operatorname{Norm}(X))+X
$$

$$
q_i=\operatorname{SwiGLUFFN}_i(\operatorname{Norm}(p_i))+p_i
$$

- Norm：原文采用 pre-RMSNorm（前置均方根归一化）。
- HeadMixing：把 X reshape 为 N × N × (D/N)，交换前两个维度，再恢复 N × D。
- SwiGLUFFN_i：第 i 个 head 的独立 feed-forward network（前馈网络），采用 SwiGLU 激活。
- +X、+p_i：残差连接。

以零基索引写出 HeadMixing 的精确重排语义：

$$
Y[i,j(D/N)+r]=X[j,i(D/N)+r]
$$

$$
i,j\in\{0,\ldots,N-1\},\quad r\in\{0,\ldots,D/N-1\}
$$

也就是：新 head i 从每个旧 head j 取其第 i 个 channel chunk。这个操作没有可训练权重，但可能产生内存重排或拷贝，不能把“无参数”写成“运行时间绝对为零”。

**形状伪代码**（工程解释，不是作者公开代码）：

~~~python
# x: [B, N, D]; 要求 D % N == 0
mixed = x.reshape(B, N, N, D // N)
mixed = mixed.transpose(1, 2).contiguous().reshape(B, N, D)
~~~

SwiGLU 的通用形式可辅助理解 FFN；原文未逐项给出中间宽度和 bias 配置：

$$
\operatorname{SwiGLUFFN}(x)=W_o\left[\operatorname{SiLU}(W_gx)\odot(W_vx)\right]
$$

- W_g、W_v：门控和内容投影；W_o：输出投影。
- SiLU：激活函数；⊙：逐元素相乘。
- **直觉理解**：HeadMixing 负责“通信”，per-head FFN 负责“计算”。其动机继承 RankMixer：异构推荐字段未必适合直接用点积决定交互权重，但这是该场景的经验设计，不是 self-attention 在所有推荐任务中无效的定理。

#### C. Cross Attention（交叉注意力）

- **功能**：用 Query Mixer 产生的高阶语义，按 head 对行为序列做条件化聚合。
- **输入**：Q ∈ R^(N×D)，行为序列 S。
- **输出**：Z ∈ R^(N×D)。
- **关键公式**，规范化转写自原文式 (5)—(8)：

$$
h_t^{(l)}=\operatorname{SwiGLUFFN}^{(l)}(\operatorname{Norm}(s_t))+s_t\in\mathbb{R}^{ND}
$$

$$
h_t^{(l,i)}=h_t^{(l)}[iD:(i+1)D],\quad
k_t^{(l,i)}=W_k^{(l,i)}h_t^{(l,i)},\quad
v_t^{(l,i)}=W_v^{(l,i)}h_t^{(l,i)}
$$

$$
\alpha_{i,t}=\frac{\exp(q_i^\top k_t^{(l,i)}/\sqrt D)}{\sum_{u=1}^{T}\exp(q_i^\top k_u^{(l,i)}/\sqrt D)}
$$

$$
z_i=\sum_{t=1}^{T}\alpha_{i,t}v_t^{(l,i)}+q_i
$$

- t：行为位置；l：block 层；i：head。
- s_t：单个历史 action 的表示。
- 每层 SwiGLUFFN^(l) 权重独立，不是所有层共用一份 action projection。
- W_k、W_v ∈ R^(D×D)：key/value 投影；原文式 (7) 的 value 下标有省略，本笔记按式 (8) 统一为 v_t^i。
- α_i,t：第 i 个 query 对第 t 个行为的权重；softmax 沿行为位置 t 归一化，实际需处理 padding mask。
- **直觉理解**：模型反复做“当前 query 认为哪些历史行为相关”。第一层由初始特征驱动，下一层的 query 已混入上次读取的历史信号，因而能继续调整读历史的方式。

**三个重要边界**：

1. 原文没有历史 token 之间的全量 self-attention；逐 action FFN 不等于序列 token 间的上下文建模。模型可以利用动作、时间等信息，但其显式的行为—行为交互能力不能类比完整序列 Transformer。
2. Figure 1 与式 (5) 是每层从 S 产生本层 memory；不应擅自解释为上一层历史 token 经过因果 self-attention 后再传到下一层。
3. 式 (5) 的残差要求 s_t 与 FFN 输出都在 ND 宽度；§3.2 只说明行为特征 concat，未清楚交代宽度对齐过程，复现时需确认输入投影和维度。

**复杂度，工程推导而非论文全模型公式**：cross-attention 的 score/聚合部分约 O(BNTD)，不存在全量 self-attention 的 O(BT²D)。但 action FFN 与 K/V 投影的成本仍随 T 增长，且可能很大；线性于 T 不代表长序列免费。

#### D. Output Fusion（输出融合）

- **功能**：进一步非线性融合非序列 query 与其读取到的行为摘要。
- **输入/输出**：Z、O ∈ R^(N×D)。
- **关键公式**，原文式 (9)：

$$
o_i=\operatorname{SwiGLUFFN}_i^{OF}(\operatorname{Norm}(z_i))+z_i
$$

- z_i：含有非序列残差和历史聚合结果的第 i 个 head。
- SwiGLUFFN_i^OF：Output Fusion 中第 i 个 head 的独立 FFN；上标 OF 是本笔记为区分 Query Mixer 的 FFN 所加，不意味着二者权重绑定。
- **直觉理解**：读取到的历史信息不是末端一次性 concat，而是进入共同状态，继续参与下一层 HeadMixing 和下一次行为读取。
- **统一参数化的准确含义**：Query Mixer 和 Output Fusion 的 FFN 处理的状态同时承载 seq/non-seq 信息；head 间仍使用独立 FFN，序列的 action FFN 也仍独立存在。

#### E. UI-MixFormer 与 Request Level Batching（用户—物品解耦和请求级批处理）

![Figure 2：UI-MixFormer，用户侧可请求内共享，物品侧逐候选执行](https://arxiv.org/html/2602.14110v2/framework_ug_v2.svg)

**来源**：原文 §3.4、Figure 2，PDF 第 5 页。

- **功能**：同一请求有 C 个 candidate items（候选物品）时，避免把不依赖 candidate 的用户侧运算执行 C 次。
- **输入**：用户侧非序列特征、候选物品侧特征、共享行为历史。
- **输出**：每个 candidate 的任务预测；用户侧中间结果在同一请求内共享。

首先将 heads 分成 N_U 个用户头和 N_G 个物品头：

$$
N_G=\left\lfloor\frac{D_{ns}^{G}N}{D_{ns}}\right\rfloor,\qquad N_U=N-N_G
$$

- D_ns^G：物品侧非序列特征总宽度；实践中 N_U:N_G 设为 1:1。

再屏蔽 HeadMixing 中“物品→用户”的信息流。按零基索引转写原文式 (10)—(11)：

$$
\mathcal{M}[i,j]=
\begin{cases}
0,&i<N_U\ \text{且}\ j\ge N_UD/N\\
1,&\text{其他情况}
\end{cases}
$$

$$
\operatorname{HeadMixing}_{decouple}(X)=\mathcal{M}\odot\operatorname{HeadMixing}(X)
$$

这里 M 的形状是 N × D，而不是标准 token attention 的 N × N 矩阵。HeadMixing 后，输出列的 chunk 对应源 head，所以该 mask 能去掉用户头中的物品来源。

**依赖关系**：

~~~text
用户头 ← 用户头 + 用户行为历史       [请求内可复用]
物品头 ← 用户头 + 本候选物品 + 历史   [逐候选执行]
用户头 ← 本候选物品                  [禁止]
~~~

它不是相互独立的双塔：仍保留 user→item 信息流和候选相关 cross-attention，因此属于“单向依赖的联合排序模型”，不自动具备 ANN 双塔检索所需的独立 item embedding。

**复用范围，工程解释**：用户侧 embedding/query/fusion、用户 query 对历史的 attention，以及不依赖 candidate 的序列 memory 投影，可在同请求候选间复用；物品 query 的历史 attention 仍逐候选计算。不能把“行为序列共享”误写成“所有 target attention 的结果共享”。

若 F_U 是请求内可复用部分，F_G 是候选相关部分，则有粗略成本模型：

$$
F_{naive}\approx C(F_U+F_G),\qquad
F_{RLB}\approx F_U+CF_G
$$

这是工程成本推导，不是论文实际 FLOPs 的精确拆分；kernel、共享 memory 和 batch 实现都会影响真实结果。

### 2.3 Training Strategy (训练策略)

**已披露的训练设置，原文 §4.1.4**：

| 项目 | 原文设置 |
|---|---|
| 训练环境 | 数百张 GPU，混合分布式训练 |
| sparse 参数 | 异步更新，Adagrad |
| dense 参数 | 同步更新，RMSProp，learning rate=0.01 |
| batch size | 1,500 |
| small | N=16、L=4、D=386（原文如此；下文说明矛盾） |
| medium | N=16、L=4、D=768 |
| 输出 | 多个 task-specific networks；主表展示 Finish、Skip |

**Loss Function**：论文没有明确给出多任务 loss 公式、任务权重、标签细节或负采样策略。因此不能断言它使用某个固定 BCE 组合，更不能说使用 pairwise/listwise LTR loss。

若仅为了实现二分类多任务，一个常见但**非论文已确认**的候选目标是：

$$
\mathcal{L}_{candidate}=\sum_{k=1}^{K}\lambda_k\left[-\frac{1}{B}\sum_{b=1}^{B}\left(y_{b,k}\log\hat p_{b,k}+(1-y_{b,k})\log(1-\hat p_{b,k})\right)\right]
$$

- K：任务数；λ_k：各任务权重；y_b,k：标签；p̂_b,k：预测概率。
- **直觉理解**：每个任务监督共同 backbone，让表示同时服务多个 engagement 目标。这只是可能的训练方式，不能替代作者未公开的训练 recipe。
- 未披露事项还包括 FFN 中间宽度、学习率调度细节、采样比、负样本构造、完整训练/验证切分和置信区间。

**复现时必须处理的原文不一致**：

1. small 写 D=386，然而 HeadMixing reshape 要求 D/N 为整数，386 不能被 16 整除。PDF 第 6 页也确实印为 386，不是 HTML 抽取错误。384 是一种合理猜测，但原文未确认，不能擅自更正为作者设定。
2. Table 1 标题写 L=512，而模型层数 L=4。结合 §4.4 和 Figure 4，应理解这里指序列长度 512，但符号发生混用。
3. Query Mixer 文字一处写 x_i∈R^d，与输入 X∈R^(N×D) 和其余公式不一致；实现应按实际 head 维度 D 核对。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

- **数据集**：抖音推荐系统的私有离线数据，覆盖连续两周，含万亿级 user-item interaction records、300+ 特征。没有提供精确用户数、物品数和可公开下载版本。
- **任务与指标**：正文概括为 CTR 二分类，但 Table 1 具体展示 Finish、Skip 两项任务。Accuracy 使用 AUC、UAUC（用户级 AUC）；效率使用 dense 参数量、GFLOPs/Batch 与 serving latency。不能将表中四项任务指标直接叫作“广告 CTR AUC”。
- **Baseline**：序列侧有 Target Attention（TA）、Stacked Target Cross Attention（STCA）；dense 侧有 DLRM、DCNv2、DHEN、Wukong、RankMixer；还比较 OneTrans 与 STCA⊕RankMixer。
- **可比性边界**：#Params 仅统计 dense 参数（含输入投影、task networks），不包括 sparse embedding 总参数；大部分 FLOPs 不开 RLB，UI-MixFormer 例外。

### 3.2 Main Results (主实验结果)

#### A. Table 1：离线 accuracy 与 FLOPs

**来源**：原文 Table 1、§4.2，PDF 第 6 页。

| Model | Finish AUC gain | Finish UAUC gain | Skip AUC gain | Skip UAUC gain | Dense Params(M) | GFLOPs/Batch |
|---|---:|---:|---:|---:|---:|---:|
| TA→DLRM | 0.8554（绝对值） | 0.8270（绝对值） | 0.8124（绝对值） | 0.7294（绝对值） | 9 | 52 |
| TA→DCNv2 | +0.13% | +0.13% | +0.15% | +0.26% | 22 | 170 |
| TA→DHEN | +0.18% | +0.26% | +0.36% | +0.52% | 22 | 158 |
| TA→Wukong | +0.29% | +0.29% | +0.49% | +0.65% | 122 | 442 |
| STCA→DCNv2 | +0.89% | +0.91% | +1.05% | +1.65% | 145 | 4,560 |
| TA→RankMixer | +0.95% | +1.22% | +1.25% | +1.82% | 1,118 | 2,180 |
| STCA→RankMixer | +1.12% | +1.40% | +1.43% | +2.14% | 1,255 | 6,736 |
| OneTrans | +1.05% | +1.31% | +1.30% | +1.95% | 316 | 23,371 |
| STCA⊕RankMixer | +1.11% | +1.38% | +1.42% | +2.11% | 1,255 | 6,736 |
| MixFormer-small | +1.01% | 未提供 | +1.18% | 未提供 | 282 | 733 |
| MixFormer-medium | +1.28% | +1.60% | +1.60% | +2.46% | 1,226 | 3,503 |
| UI-MixFormer-medium | +1.28% | +1.60% | +1.60% | +2.46% | 1,226 | 2,242 |

**数字口径必须保留**：除 TA→DLRM 外，表中都是相对于这个共同基线的 gain，不是相对于 STCA→RankMixer 的 gain。论文未在表旁给出 gain 的计算公式，不能直接将 +1.28% 解释为 AUC 绝对值增加 0.0128。

medium 对最强 STCA→RankMixer 的四列 gain 差值分别为 **0.16、0.20、0.17、0.32 个百分点（gain 列之差）**。这不等同于 AUC 本身的百分点差。

如果表采用常规相对增幅定义 A=A_0(1+g)，则 Finish AUC 的绝对差为：

$$
0.8554\times(0.0128-0.0112)=0.00136864
$$

这是**给定 gain 定义下的条件换算**，不是作者直接公布的两个绝对 AUC 值。

**由表计算的效率变化**：

| 对比 | FLOPs 变化 | 解读 |
|---|---:|---|
| medium vs STCA→RankMixer | 6,736→3,503，−48.0% | 接近 dense 参数规模下，架构本身更高效 |
| UI-medium vs medium | 3,503→2,242，−36.0% | 同架构引入 UI 解耦及 RLB 的工程收益 |
| UI-medium vs STCA→RankMixer | 6,736→2,242，−66.7% | 合并了架构和 RLB 优化，不能全归因于统一架构 |

**如何解读而不过度宣传**：

- medium 的四项指标都优于最强 baseline，同时 dense 参数量略低（1,226M vs 1,255M）。
- 改 stacked 为 parallel 本身几乎没有收益：如 Finish AUC gain 1.12% vs 1.11%。证据支持深层交互比末端连接方式更关键。
- small 不是所有指标压过所有大模型。它的 Skip AUC gain 1.18%，低于 TA→RankMixer 的 1.25%；价值主要是低 FLOPs 下的折中。
- UI 和原始 medium 四列结果在表格精度内一致，只能说“报告精度下无可见 accuracy 损失”，不能断言两者逐样本预测严格相同。
- 与 OneTrans 的效率差是该数据、该复现实验下的结果，不是所有实现下的普适排名。

#### B. Figure 4、Figure 5：co-scaling（协同扩容）证据

![Figure 4：固定序列长度 512，考察 FLOPs 与 AUC gain](https://arxiv.org/html/2602.14110v2/scaling_flops_auc.svg)

![Figure 5：序列长度从 512 增加到 10,000](https://arxiv.org/html/2602.14110v2/scaling_length_auc.svg)

**来源**：§4.4，PDF 第 7—8 页。

- **Dense scaling**：固定行为长度 512，比较 dense 规模扩张对应的 FLOPs—AUC 曲线。单独扩 RankMixer 的边际收益比单独扩 STCA 更好；1:1 FLOPs 的组合处在两者之间。MixFormer 的曲线在观测区间更高，作者表述为更高 intercept 与有竞争力的 slope。
- **Sequence scaling**：选择在 T=512 时 FLOPs 接近的起点配置，之后固定各配置的 dense 规模，把 T 扩到 512、2,048、8,192、10,000。STCA 比 TA+RankMixer 更能利用长历史，MixFormer 的长序列收益斜率与 STCA 接近、曲线更高。
- **关键公平性边界**：sequence scaling 只保证初始 T=512 时 FLOPs 接近，并不保证每个更长 T 的实际预算相同，因此不能写成“同 FLOPs 下扩到一万长度仍全面胜出”。
- **证据强度**：展示了经验扩容趋势和更好的 accuracy–compute frontier（效果—算力前沿）；没有拟合普适幂律、指数、数据—参数—算力联合最优规则，也没有完全二维搜索 dense×sequence 的最优分配。标题中的 co-scaling 更应读作“减轻分离结构的扩容冲突”，而不是数学上消灭所有资源取舍。

#### C. Figure 6：serving latency（服务延迟）

![Figure 6：不同候选数下的原始与 UI-MixFormer 延迟](https://arxiv.org/html/2602.14110v2/latency_speedup.svg)

**来源**：§4.5、Figure 6，PDF 第 8 页；下表数值为图中标注。

| Candidate size | MixFormer(ms) | UI-MixFormer(ms) | 图中 Speedup |
|---:|---:|---:|---:|
| 350 | 35.3 | 24.7 | 30.0% |
| 450 | 45.7 | 31.0 | 32.2% |
| 550 | 55.9 | 37.3 | 33.3% |
| 750 | 74.2 | 49.0 | 34.0% |

图中 Speedup 的计算实际对应延迟下降比例，例如 1−49.0/74.2≈34.0%，不是吞吐变为 1.34 倍。该图不提供 P95/P99、线上机器型号或端到端排序系统总延迟，不能直接映射成本机线上 SLA。

#### D. Table 2：线上 A/B

**来源**：§4.6、Table 2，PDF 第 7—8 页。对比线上超过 1B 参数的 STCA→RankMixer，观察周期两周。

| 整体人群指标 | 抖音 | 抖音极速版 |
|---|---:|---:|
| Active Day | +0.0415% | +0.0252% |
| Duration | +0.2799% | +0.4105% |
| Like | +0.1766% | +0.2125% |
| Finish | +0.3897% | +0.2924% |
| Comment | +0.7035% | +1.9097% |

Active Days 是实验期间平均每用户活跃天数，作者将其视作 DAU 增长的替代指标；不是直接报告 DAU 涨幅。Duration 是累计停留时长。

低活跃人群的 Active Day 涨幅更大：抖音 +0.2263%、抖音极速版 +0.2543%；极速版低活跃人群 Like +3.0565%、Duration +0.6044%。可据此观察到人群异质性，但不能证明收益由某一个模块直接导致。

作者称所有报告的在线提升统计显著且尚未收敛，但没有给出实验分流比例、样本量、标准误、置信区间、检验方法或更长期稳定结果。“仍在增加”是论文当时的报告，不构成未来持续增加的保证。

### 3.3 Ablation Study (消融实验)

![Figure 3：以 MixFormer-small 为基准的模块消融](https://arxiv.org/html/2602.14110v2/ablation.svg)

**来源**：§4.3、Figure 3，PDF 第 7 页。以下数字取自图中标注；横轴仅写 AUC Gain，图自身未明确标注百分比和具体任务，因此保留原图单位，不强行换成绝对 AUC 点数。

| 改动 | 图示 AUC Gain | 支持的解释 |
|---|---:|---|
| Query Mixer 去掉 HeadMixing | −0.03 | 跨 head 通信有价值 |
| HeadMixing 换 self-attention | +0.00 | 更贵的 self-attention 在此实验中没有可见收益 |
| Query Mixer 去掉 per-head FFN | −0.04 | 高阶 query 构造需要非线性变换 |
| Cross Attention 的 per-layer action FFN 改层间共享 | −0.03 | 不同深度需要不同 memory 表示 |
| Output Fusion 的 per-head FFN 改 head-shared FFN | −0.06 | 在这组消融中损失最大，支持保留 head-specific 融合 |
| Pre-RMSNorm 改 Post-LayerNorm | −0.01 | 当前 pre-RMSNorm 配置更好 |

**最有信息量的发现**：主张“异构 query 不一定要相似度 attention”有直接消融支持；同时，per-head FFN 的作用不能被 HeadMixing 的无参数特性掩盖。主要的可学习容量仍来自 FFN。

**归因限制**：

- per-layer FFN 改共享 FFN 同时改变参数量和层间特化能力，不能将效果下降唯一归因于“表示更有差异”。
- per-head FFN 改 shared FFN 也可能改变参数预算；论文称 FLOPs 不增加不代表参数预算严格匹配。
- Pre-RMSNorm→Post-LayerNorm 同时改变归一化类型与位置，不能区分二者单独贡献。
- 图中缺少误差条、重复运行方差和统计检验，+0.00 应读作报告精度内无可见提升。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

1. **将 dense interaction 与历史读取交替堆叠**：解决的不仅是序列摘要太窄，还包括高阶 user-item-context 语义无法参与深层聚合的问题。对已有 RankMixer 排序骨干尤其有参考价值。
2. **分清“通信”和“计算”**：HeadMixing 用低成本重排实现全头信息流，per-head FFN 承担非线性交互；把相似度 attention 留在 query→history 这个更合适的对齐位置。
3. **兼顾算法结构与 serving 依赖图**：UI-MixFormer 在保持 user→item 交互的同时，让用户侧结果不依赖 candidate。请求级计算复用是扩容能否落地的关键，不是附属优化。
4. **使用强工业基线**：STCA→RankMixer 已有超过 1B dense 参数，线上也作为生产基线，优于只对比小模型的证据设计。
5. **提供多维证据**：主表、模块消融、dense/sequence scaling、候选规模—延迟关系、两个生产 App 的 A/B 结果相互补充。

### 4.2 Limitations & Improvements (不足与改进方向)

#### 原文证据与结构局限

| 局限 | 为什么重要 | 可改进方向（本笔记建议） |
|---|---|---|
| 私有数据、无公开代码链接、训练 recipe 不完整 | 很难复现或外推至 SEA 广告 | 在既有数据链路内复用相同标签、采样和优化配置做控制实验 |
| small 宽度存在整除矛盾 | 无法直接按论文数字实现 HeadMixing | 与作者确认；实现添加 shape assertions，不把猜测当已确认 |
| 不含历史 token 全量 self-attention | 历史之间的顺序依赖不一定充分刻画 | 若该能力重要，比较轻量局部/层级序列编码；同时测成本 |
| UI 解耦禁止 item→user | 换来了复用，也可能限制某些表达能力 | 保留可共享用户状态，另设逐候选后段验证 accuracy–latency frontier |
| FLOPs 比较中 UI 单独启用 RLB | 算法收益与工程收益混合 | 统一各 baseline 的 RLB/kernel 条件后再比较 |
| scaling 不是严格资源联合最优分析 | 不能宣称普适 scaling law | 在同预算下网格扫描 N、D、L、T，报告 Pareto frontier |
| A/B 缺置信区间和长期数据 | 不利于估计稳定性和收益风险 | 观察更长窗口、分人群结果和显著性，避免只追单一 engagement |

#### 对 LTR / RankMixer 架构迭代的具体参考

**结论**：适合作为精排 backbone 的迭代方向，不宜未经实验直接替换召回双塔，也不能由 Feed engagement 收益推导广告 GMV 提升。

建议采取增量实验顺序，而非一开始照搬 1.2B dense 参数：

| 步骤 | 变更 | 主要验证项 |
|---|---|---|
| 1. 固定基线 | 保持既有标签、loss、采样、特征与训练配置 | 可重复的 AUC/GAUC、校准、梯度和效率基准 |
| 2. 高阶 query 读取 | 使用特征交互后的 heads 做 cross-attention，先加少量读取点 | 相对原始 query 的增益；attention entropy、有效序列长度、序列梯度 |
| 3. 逐层融合 | 比较仅末端读取、仅首层读取、若干层读取、每层读取 | 能否由深层 seq/non-seq 交互带来增益，避免只靠参数量 |
| 4. 核对 head 设计 | 消融 per-head/shared FFN、HeadMixing/attention | 参数匹配和 FLOPs 匹配下的效果；head 输出相似度与梯度 |
| 5. UI 解耦 | 拆分用户/物品特征，并屏蔽物品→用户依赖 | accuracy 损失、不同候选规模的 P50/P95/P99 与显存 |
| 6. Request batching | 在明确 request_id 与候选列表基础上共享用户侧计算 | 对齐朴素实现输出和梯度，再测吞吐、延迟、线上收益 |

以上均为工程建议，未读具体业务代码，不构成已验证的代码可行性结论。

**UI-MixFormer 最容易踩的实现问题**：

- “用户侧”必须按候选不变性划分。item-user cross features、候选相关 context 或预先混合的特征不能放到共享用户头。
- 归一化不能跨全部 user/item heads 引入候选依赖；仅在 HeadMixing 后乘 mask 不足以修复先前发生的泄漏。应明确 Norm 的轴，并测试同一请求换 candidate 时用户中间状态是否不变。
- 切换到 RLB 的训练实现时，用户侧 forward 只做一次，但共享路径的 backward 必须聚合所有候选梯度。detach 缓存、每请求 loss 权重变化都会改变训练语义。
- 用户 query 的 attention 结果可以复用；item-conditioned attention 不能直接复用，只能共享其不依赖 candidate 的 K/V memory。
- 请求内复用不等于跨请求永久缓存。用户特征、行为历史、时间特征和模型版本更新都会影响缓存有效性。
- 对 retrieval_engine 一类 ANN 链路，候选依赖 query 和保留的 user→item 交互不等于双塔可分解评分；不要把统一精排模型直接当独立向量检索模型。

---

**一句话记忆**：MixFormer = RankMixer 风格的异构特征交互 + 每层高阶 query 读取历史 + per-head 融合；UI-MixFormer 再用“禁止物品影响用户、保留用户影响物品”的单向依赖，实现同请求用户侧计算复用。
