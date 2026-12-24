# OneLive: Dynamically Unified Generative Framework for Live-Streaming Recommendation

> **Authors**: Shen Wang, Yusheng Huang, Ruochen Yang, Shuang Wen, Pengbo Xu, Jiangxia Cao, Yueyang Liu, Kuo Cai, Chengcheng Guo, Shiyao Wang, Xinchen Luo, Qiang Luo, Ruiming Tang, Shuang Yang, Zhaojie Liu, Guorui Zhou, Han Li, Kun Gai。
> **Affiliation**: 快手（Kuaishou Technology，北京）。Ruochen Yang 的工作在快手实习期间完成，文中注明其现所属机构为中国科学院信息工程研究所。前五位作者同等贡献，Jiangxia Cao 为通讯作者。
> **Venue**: arXiv preprint，2026；abs 页面注明 **Work in progress**，未报告已正式接收的会议或期刊。使用 acmart 模板不代表已发表。
> **Links**: [arXiv](https://arxiv.org/abs/2602.08612v1)。本论文正文及元数据未提供 OneLive 的开源代码链接。
> **发表日期依据**: arXiv 首次提交日期 2026-02-09；阅读版本为 v1。
> **正文来源**: 完整读取 `/data/workspace/arxiv_papers/src/2602.08612/sample-sigconf.tex`（1,069 行），从 `https://arxiv.org/src/2602.08612v1` 下载并安全解包；主文件没有外部正文 input/include/subfile，正文和附录均在其中。未使用 HTML 正文替代源码。
> **图片来源**: 同版本 [arXiv HTML](https://arxiv.org/html/2602.08612v1)，实际页面未跳转版本。已核对 Figure 2 和 Figure 6 的图片内容。Figure 3、4、5 的 HTML 未提供可提取的 img 链接，以下根据源码图注及正文作文字说明，不编造图片地址或曲线数值。
> **完整性**: 已覆盖摘要、引言、全部方法、训练、六张核心实验表、结论，以及附录 A Related Work、B Experiment Details、C Metrics Definitions。正文完整；部分图只有定性说明，未读出其精确曲线/分层数值。原文公式存在符号、下标和损失方向不严谨之处，以下明确区分原式与规范化解释。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：直播推荐的对象不是内容固定的商品或短视频，而是不断切换内容、随时可能下播的主播。静态 Semantic ID（语义 ID，SID）既难表达主播当前在做什么，也不能保证生成结果在请求时仍然有效；系统同时还要平衡点击、长观看、送礼等目标。

**Method（方法）**：OneLive 将实时多模态内容与用户协同信号对齐后，动态生成三层 SID；通过时间感知的 lazy decoder-only 模型生成候选主播，以 Sequential MTP 降低后两层 SID 的解码成本，用 QK Norm 稳定训练，再通过 Pantheon 奖励模型和 GRPO 对齐多目标偏好。相对 OneRec，它的重点不是另造一种通用生成模型，而是让生成式推荐适应直播的动态实体与生命周期。

**Results（效果）**：在快手近两个月的工业日志上，相对最强基线 OneRec，Click HR@128 从 0.6209 升至 0.7246，相对提升 16.70%；LongView HR@128 从 0.6347 升至 0.7388，相对提升 16.40%。三层主解码器加入 MTP 后单机 QPS 提升 31.8%，平均计算图延迟从 5.05 ms 降至 2.25 ms；在线快手和快手极速版点击量分别提升 1.73% 和 2.70%。

**阅读判断**：最值得借鉴的是“身份信息保持区分性、实时内容提供状态、协同反馈决定推荐价值”的动态表示设计，以及按 SID 层级分配计算量的思想。论文提供了有规模的工业实验，但动态索引一致性、硬候选约束、训练超参数、reward 可靠性等关键工程细节仍不足。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

OneLive 的数据流可拆成两条互相配合的路径。

**主播状态路径**：直播视听文本 → 30 秒窗口轻量 MLLM → 当前内容表示与历史平均内容表示 → 融合主播属性 → 通过实时用户交互进行双塔对齐 → IA Embedding → 三层 Res-Kmeans → 当前主播 SID $(q^0,q^1,q^2)$。

**个性化生成路径**：用户有效直播观看、送礼、短视频观看等多种历史序列 + 历史事件时间 + 当前请求时间 → context projector → 时间感知 decoder → 主解码器生成 $q^0$ → 两个轻量 decoder 依次生成 $q^1,q^2$ → beam search 候选主播。训练时，候选由 Pantheon 打分，并以 DPO/GRPO 更新生成策略。

![Figure 2：OneLive 总体架构，包括动态 IA Tokenizer、时间感知 Sequential MTP 和多目标强化学习](https://arxiv.org/html/2602.08612v1/model_v3.png)

图中的黑色路径包含仅训练使用的辅助预测，红色路径为训练和推理共用路径。它清楚表明 MTP **不是三层 SID 完全并行生成**，推理仍按主 decoder → lite decoder → lite decoder 顺序进行。

原文明确给出的形状：主播属性、内容表示、用户属性的相关输入记为 $\mathbb{R}^{d}$；历史上下文 $E\in\mathbb{R}^{|S|\times d}$；teacher forcing 的初始 decoder token 为 $[BOS],q^0,q^1$，隐藏状态为 $3\times d$。三层码本每层大小 8192，最终 SID 长度为 3。具体 embedding 维度、attention head 数、各类历史长度的正式部署配置未报告；$3\times500\gg3$ 是解释计算失衡的例子，不能当成所有实验的固定超参数。

“统一”主要指用生成模型取代多级个性化候选筛选/排序的核心建模路径，并不意味着所有环节都是一个可微网络。MLLM、双塔、离散量化、生成器和奖励模型仍是分工模块；全文没有给出贯穿所有模块的联合反向传播方案，也未完整披露线上是否还保留重排或业务规则。

### 2.2 Core Modules (核心模块详解)

**模块一：动态内容理解与实时协同后对齐**

**功能**：同时解决实时内容漂移和内容 embedding 区分性不足。仅看画面，两个相似主播可能得到几乎一样的表示；只看身份或历史热度，又会忽略正在发生的内容变化。

**输入**：当前 30 秒多模态片段表示 $x^{MLLM}_{30s}$、长期平均内容表示 $x^{MLLM}_{pooling}$、主播属性 $x^{AId}$、用户属性 $x^{UId}$，以及实时交互样本。表示维度在原文记为 $d$；具体 MLLM 名称、片段数据量和 pooling 历史范围未报告。

**输出**：对齐后的主播表示 $x^{IA}:=x^{Author}$，用于量化。该阶段的用户塔服务于协同对齐，不应与后续生成器的多序列 context projector 混为一谈。

**关键公式**：

```math
x^{MLLM}=\operatorname{MLP}(x^{MLLM}_{30s}\oplus x^{MLLM}_{pooling}),
\qquad
x^{Author}=\lambda x^{AId}+(1-\lambda)x^{MLLM},
\qquad
x^{User}=\operatorname{MLP}(x^{UId}).
```

$\oplus$ 表示拼接；MLP 将多源信息映射到可融合空间；$\lambda$ 是可训练的融合权重。原文没有进一步说明它是否随样本动态变化、是否经 sigmoid 限制，所以不能把它描述成已明确实现的用户条件门控。

原文仅给出损失名称：

```math
\mathcal{L}_{Alignment}:=\operatorname{In\text{-}Batch\text{-}Softmax}(x^{User},x^{Author}).
```

其直觉是提高同批用户与实际交互主播的匹配分数，并以批内其他主播提供负例。以下是帮助理解的常见展开，**不是论文额外报告的具体实现**：

```math
\mathcal{L}_{IB}
=-\frac{1}{B}\sum_{i=1}^{B}
\log\frac{\exp(s(u_i,a_i)/\tau)}{\sum_{j=1}^{B}\exp(s(u_i,a_j)/\tau)}.
```

$B$ 是 batch 大小，$u_i,a_i$ 是正交互用户/主播表示，$s$ 是匹配函数，$\tau$ 是温度；原文没有报告 $s$ 的精确实现、温度、batch 大小、多正例处理、热门度修正或假负例处理。

**直觉理解**：当前片段表示回答“主播现在在做什么”，pooling 回答“主播通常做什么”，身份属性回答“这是哪个主播”，实时协同监督回答“哪些用户会喜欢这个状态”。离线静态协同预训练不足以应对快速变化，所以作者将协同对齐放在实时数据流的后续阶段。

内容模型由大模型整理片段数据，再通过知识蒸馏微调轻量 MLLM。**30 秒是内容窗口设置，不等于全文已经证明了所有编码、索引和在线 serving 的总延迟都小于 30 秒**。

**模块二：Res-Kmeans 动态量化**

**功能**：将高维 IA Embedding 转为短离散 SID，使生成器可以在有限词表上输出直播实体。

**输入**：$x^{IA}$。**输出**：三个离散 token $q^0,q^1,q^2$，每层有 8192 个候选 code。

为避免原文 $T$ 与 $0\ldots T$ 索引混用，下面用三层配置规范化表达：

```math
x^0=x^{IA},\qquad
q^l=\arg\min_{k\in\{1,\ldots,8192\}}\|x^l-c_k^l\|_2,
\qquad
x^{l+1}=x^l-c_{q^l}^{l},\quad l=0,1,2.
```

$x^l$ 是第 $l$ 层待量化的残差；$c_k^l$ 是该层 K-means 码本中的第 $k$ 个质心；$q^l$ 是最近质心编号。第一层拟合主体表示，后两层拟合剩余误差。理论组合空间为 $8192^3$，但不代表这些组合都有效或都对应在线主播。

**直觉理解**：先编码较粗的共同特征，再用残差细化差异。身份信息与内容状态共同进入 IA 表示，因此 SID 可以随内容变化，但相似状态仍可能保持部分前缀稳定。该现象不是“每一级 token 都有固定人工语义”的证明。

作者选择 IA + Res-Kmeans + 大码本，依据是码本利用率和冲突率，而不是仅比较重构误差。表 1 的最终配置各单层 UR 均为 100%，SID 冲突率 0.66%，涉及冲突的主播占比 1.76%。**单层全部使用，不等于组合空间充分使用**：前两层组合利用率只有 4.50%。

工程上仍需 SID → 主播映射、动态更新、冲突处理和在播过滤。原文未披露码本重训周期、是否固定码本仅重编码、索引更新原子性，以及历史行为记录旧 SID 还是新 SID。这些是理解可部署性时必须保留的未知项。

**模块三：Lazy Decoder-Only 与多行为上下文**

**功能**：避免对长历史序列做昂贵的完整 Transformer 编码，把更多计算分配给短 SID 的生成。

**输入**：$S=\{S^{Eff},S^{Gift},S^{Video},\ldots\}$，即有效直播观看、送礼、短视频等历史。每条记录包含主播属性、IA 特征等。**输出**：用于生成的上下文 $E$ 和三个 token 的条件概率。

```math
x_i=\operatorname{Concat}(x_i^{AId},x_i^{IA},\ldots),\qquad
E=\operatorname{MLP}(x_0,x_1,\ldots)\in\mathbb{R}^{|S|\times d}.
```

这里沿用原文符号；原文将拼接后的 $x_i$ 也记为 $d$ 维，但没有给出各子向量维度及映射细节，不能进一步推断拼接前后维度完全相同。

每层 decoder 按 cross-attention、causal self-attention、FFN 的顺序处理。用中间变量避免原文重复赋值 $h^l$ 的歧义：

```math
\widetilde h^l=h^{l-1}+\operatorname{CrossAttn}(\operatorname{RMSNorm}(h^{l-1}),E,E),
\qquad
\bar h^l=\widetilde h^l+\operatorname{SelfAttn}(\operatorname{RMSNorm}(\widetilde h^l)),
\qquad
h^l=\bar h^l+\operatorname{FFN}(\operatorname{RMSNorm}(\bar h^l)).
```

$h^{l-1}$ 为上一层状态，$E$ 为历史 K/V，$L$ 为主 decoder 总层数。RMSNorm、残差连接和 FFN 都作用于短输出侧。

**直觉理解**：不是先把每条长历史都“深度读完”，而是在每个 SID 生成步骤按需读取历史。按结构粗略分析，历史 cross-attention 的交互项随输出长度与历史长度乘积增长，而不是长历史 self-attention 的平方项；这只是读者的结构分析，不是原文报告的端到端复杂度或实际加速比。

“Decoder-only”是作者术语：该 decoder 仍明确包含对历史上下文的 cross-attention，并非直接照搬标准 GPT 的纯 self-attention 架构。

**模块四：Time-Aware Gated Attention**

**功能**：让历史行为、请求时刻和生成侧的信息选择具有时间条件，减少已下播或不合时宜主播的无效生成。

**输入**：历史事件与当前请求的 Hour、Day、Week 特征，原始历史表示和 decoder 状态。**输出**：时间感知的历史上下文、BOS 锚点和门控注意力输出。

```math
x_{i,ta}=x_i+\operatorname{MLP}(x_i^{Hour}\oplus x_i^{Day}\oplus x_i^{Week}),
\qquad
x_{BOS,ta}=x_{BOS}+\operatorname{MLP}(x_q^{Hour}\oplus x_q^{Day}\oplus x_q^{Week}).
```

$i$ 指历史事件，$q$ 指当前请求；时间增强后的历史进一步投影为 $E_{ta}$，请求时间增强后的 BOS 作为生成锚点。原文没有报告各时间特征的离散化、时区及 relative-time 细节。

```math
g(X)=\sigma(XW_\theta),\qquad
O=\big[\operatorname{MultiHeadAttn}(XW_Q,X'W_K,X'W_V)\odot g(X)\big]W_O.
```

$X$ 为 decoder 查询侧表示；cross-attention 时 $X'$ 为历史上下文，self-attention 时 $X'=X$；$W_Q,W_K,W_V,W_O$ 是 attention 投影，$W_\theta\in\mathbb{R}^{d\times d}$ 是门控投影，$\sigma$ 为 sigmoid，$\odot$ 为逐元素相乘。实际时间感知模型使用增强后的上下文和 BOS。

**直觉理解**：时间特征告诉模型“这条行为和当前请求发生在什么时间”，门控则决定“注意力读出的各特征有多少应该通过”。严格按公式，它是在多头输出拼接后做**特征维度门控**，不应描述成直接对每个历史 token 的 softmax 权重加时间衰减函数。

仅加 gate 基本没有收益，加入时间特征后才明显改善；作者报告有效主播生成率提升 14.29%，但未提供原始有效率及细分统计。时间建模是软偏好，**不构成在播资格的数学硬保证**，生产仍需要可靠的在线候选约束。

**模块五：Sequential Multi-Token Prediction**

**功能**：降低 beam 扩展后第二、第三层 SID 的重复深解码成本，保留顺序条件依赖。

标准生成概率为：

```math
p(Q\mid E)
=p(q^0\mid BOS,E)\,
 p(q^1\mid BOS,q^0,E)\,
 p(q^2\mid BOS,q^0,q^1,E).
```

$Q=(q^0,q^1,q^2)$ 是一个主播 SID，$E$ 是上下文。普通方法每层都走完整 decoder，beam 展开后的计算成本较高。作者认为后两层主要负责残差细化，适合轻量计算。

**输入**：上一个 MTP 模块的隐藏状态和前一层 SID embedding。**输出**：主 decoder 生成第一层 SID，两个单层 decoder-lite 依次生成后两层。

下面是依据正文和 Figure 2 的结构化记法，不冒充原文无歧义的下标公式：

```math
z^{(k)}=\operatorname{MLP}\big(h^{(k-1)}\oplus\operatorname{Emb}(q^{k-1})\big),
\qquad
h^{(k)}=\operatorname{DecoderLite}_k(z^{(k)},E),\quad k=1,2.
```

$h^{(k-1)}$ 是前一模块状态，$q^{k-1}$ 是已生成或训练时提供的 token，$z^{(k)}$ 是融合输入，$\operatorname{DecoderLite}_k$ 是第 $k$ 个轻量模块。原文使用同时涉及位置 $i$ 与模块 $k$ 的记号，存在索引歧义，因此上式只解释连接关系。

各模块共享 SID embedding；lite decoder 与主 decoder 第一层共享参数，FFN 除外，以复用 $q^0$ 阶段产生的 KV cache。主模块在训练时还有对后续 token 的辅助预测，后续模块继续提供相应预测监督。

**直觉理解**：先花较多计算选粗粒度语义，再用较少计算补细节。它是“计算深度不对称的顺序解码”，不是并行独立预测，也不是一定要经主模型 verify 的标准 speculative decoding。

**模块六：QK Norm**

**功能**：缓解深模型长时间 bf16 训练中 QK logits 的尺度漂移、softmax 饱和与 loss spike。

**输入**：attention 的 $Q,K,V$。**输出**：尺度更稳定的 attention 结果。

```math
\operatorname{Attn}(Q,K,V)=
\operatorname{Softmax}\left(
\frac{\operatorname{RMSNorm}(Q)\operatorname{RMSNorm}(K)^\top}{\sqrt d}
\right)V.
```

$Q,K,V$ 分别是 query、key、value，$d$ 是原式中的缩放维度。具体是否按 head dimension 实现、归一化参数配置等未报告。RMSNorm 抑制的是尺度漂移，不宜把它等同于无可训练增益的严格单位向量余弦相似度。

> **Figure 3**：原文比较训练 loss 和最大 QK logits；未归一化时出现放大和 loss 突刺，加入 QK Norm 后训练更稳定。HTML 未提供该图可提取的 img 链接；这里不报告未核实的精确峰值。

**模块七：Pantheon 多目标 Reward 与偏好优化**

**功能**：让生成概率向高价值候选集中，而不只是模仿旧系统已经曝光、已经被用户选择的主播。

**输入**：用户、生成候选主播、多目标交互监督。**输出**：候选单一综合 reward、组内优势以及更新后的生成策略。

```math
r_i=\operatorname{Pantheon}(User,Author_i),\qquad
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}.
```

$r_i$ 是第 $i$ 个候选的综合评分，$A_i$ 为组内相对优势，组大小为 $G$。原文未说明奖励同值时的数值稳定项、$G$ 的固定配置，以及 reward 模型与生成器的更新频率。

Pantheon 是个性化多目标集成排序模型，而不是简单把 CTR、LVTR、GTR 乘固定手工系数后相加。需要注意，原文仍用加权任务损失描述 Pantheon 的训练；因此“个性化融合”不意味着整个训练过程完全没有任务权重，个性化主要来自已学习的排序评分。

### 2.3 Training Strategy (训练策略)

**阶段与目标**：大模型整理片段并蒸馏轻量 MLLM；实时双塔学习 IA Embedding；Res-Kmeans 构建离散码本；生成器用 teacher forcing 和 MTP 训练；少量请求执行偏好优化，与监督生成损失融合。全文未说明这些模块是否采用统一优化器同步端到端更新。

**标准 NTP 损失**：

```math
\mathcal{L}_{NTP}=-\sum_{i=0}^{2}\log p(q^i\mid BOS,q^{<i},E),
\qquad
p(q^i\mid BOS,q^{<i},E)=\operatorname{Softmax}(\operatorname{MLP}(h_i^L)).
```

$q^{<i}$ 是已有 SID 前缀，$h_i^L$ 为末层隐藏状态。训练时输入真实前缀；推理时输入模型生成前缀，因此 ACC 与 beam search 效果可能不同。

**MTP 损失**：

```math
\mathcal{L}_{MTP}=w_0\mathcal{L}_{MTP_{main}}
+w_1\mathcal{L}_{MTP_1}+w_2\mathcal{L}_{MTP_2}.
```

各模块损失对应其预测覆盖的 SID 位置；主模块监督更多位置，后续轻量模块监督相应后缀。$w_0,w_1,w_2$ 为权重，原文只说明后续模块权重比主模块小，未给出具体值。原文后缀概率式中的条件下标不够严谨，不据此臆造 attention mask 或训练位置实现。

**Reward 模型损失的符号提醒**：原文写的是

```math
\mathcal{L}_{Pantheon}^{XTR}
=y^{XTR}\log Score+(1-y^{XTR})\log(1-Score),
\qquad
\mathcal{L}_{Pantheon}=\sum_{XTR}w^{XTR}\mathcal{L}_{Pantheon}^{XTR}.
```

$XTR$ 包括 CTR、LVTR、GTR 等任务，$y^{XTR}$ 是相应标签。此式是 log-likelihood；若作为最小化损失通常应加负号。原文所有任务都写同一个 Score，未展开每个 task head 与集成分数的关系。应理解为训练目标的简化表述，不能据此认为它完整披露了 Pantheon 实现。

**DPO**：从组内选最高 reward 候选 $o_+$ 与最低 reward 候选 $o_-$，增大正例相对于参考策略的概率。规范的最小化 DPO 目标是：

```math
\mathcal{L}_{DPO}^{standard}
=-\log\sigma\left[\beta\left(
\log\frac{\pi_\theta(o_+\mid q)}{\pi_{ref}(o_+\mid q)}
-\log\frac{\pi_\theta(o_-\mid q)}{\pi_{ref}(o_-\mid q)}
\right)\right].
```

$\pi_\theta$ 为训练策略，$\pi_{ref}$ 为参考策略，$q$ 为用户请求，$\beta$ 为偏好强度。**原文写成 $-\sigma(\cdot)$，没有 $\log$**；上式用于解释标准 DPO，不能作为原文实现已确认的证据。

**GRPO**：使用整个候选组的相对优势。原文给出的 clipped surrogate 可整理为：

```math
J_{GRPO}=\frac1G\sum_{i=1}^{G}
\min\left(\rho_i A_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\right),
\qquad
\rho_i=\frac{\pi_\theta(o_i\mid q)}{\pi_{ref}(o_i\mid q)}.
```

$\rho_i$ 是策略概率比，$\epsilon$ 控制 clipping，$G$ 是候选数。$J_{GRPO}$ 应被最大化；若采用最小化损失则取 $\mathcal{L}_{GRPO}=-J_{GRPO}$。原文将正向 surrogate 标为 loss，并直接加进总损失，未说明符号 convention。原式未含 KL 项，也未给 token-level ratio 的细节；不能擅自添加为论文方法。

原文将候选生成模型称为 reference model，并说明它周期性同步训练策略参数；没有完整区分 rollout old policy 与固定 KL reference 的角色。采样具体采用 beam search 的图示，也没有披露采样温度等配置。

**总目标**：

```math
\mathcal{L}_{OneLive}=\mathcal{L}_{MTP}+w\mathcal{L}_{RL}.
```

$w$ 为 RL 权重；每个 pass 仅抽取 **1% query** 执行 RL，以控制开销和稳定性。原文报告 bf16 混合精度；未报告学习率、schedule、优化器、batch size、具体 loss 权重、训练总算力及训练轮数。QK Norm 用于长时间深模型训练稳定性，线上最终采用 **0.08B，约 8,000 万参数**的模型。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：快手私有工业日志，收集近两个月，涉及 4 亿用户、300 万主播、数十亿交互，覆盖 long-view 和 click。最后一天为测试，其余日期训练。所有离线与消融实验都来自此数据集，没有公开跨平台数据集。表 1 的量化分析另注明约 400 万主播 embedding，和训练数据的 300 万主播是不同统计描述，不能不加解释地合并。

**切分与预处理**：时间切分明确；具体长观看阈值、去重、采样率、序列截断、是否使用测试期实时反馈更新表示、曝光偏差校正等未报告。特别是动态内容表示必须按事件时间生成，不能用未来片段回填历史，否则会造成信息泄漏；这是读者提出的审计需求，不是已发现的泄漏事实。

**指标**：ACC@all 为训练多级 SID 平均命中准确率；HR@K 为真实目标出现在 Top-K 中的样本比例；MRR@K 衡量目标出现时的倒数排名；Reward 为在线 ranking model 对生成候选的平均 XTR 评分，属于预测价值，**不是实际点击率或因果收益**。全部这些指标越高越好，CR 越低越好。

原文 MRR 式未写未命中时的处理。通常未命中计零，实施细节未报告。SID 冲突时 HR 是否以最终主播命中而不是仅 code 命中统计也没有明确展开，应与其他方法公平比较时核查。

**Baselines**：SASRec、KuaiFormer、LightGCN 引用下的工业 GNN variant；生成方法 TIGER 和 OneRec。消融基线 OneRec 被适配为 Encoder-Decoder + 三层 512 MLLM code；结构消融强调类似参数量，但完整 baseline 超参数、统一调参预算和候选约束未披露。因此结果证明了该工业设定内的优势，不能直接推广为生成式推荐普遍优于判别式推荐。

### 3.2 Main Results (主实验结果)

**表 2：完整离线主结果**

| 模型 | LongView HR@64 | MRR@64 | HR@128 | MRR@128 | Click HR@64 | MRR@64 | HR@128 | MRR@128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 0.2525 | 0.0665 | 0.3047 | 0.0671 | 0.2394 | 0.0623 | 0.2924 | 0.0629 |
| KuaiFormer | 0.3181 | 0.0907 | 0.3762 | 0.0913 | 0.3145 | 0.0890 | 0.3750 | 0.0897 |
| GNN | 0.4720 | 0.1548 | 0.5465 | 0.1556 | 0.4565 | 0.1469 | 0.5319 | 0.1478 |
| TIGER | 0.2847 | 0.0795 | 0.3395 | 0.0801 | 0.2877 | 0.0785 | 0.3442 | 0.0791 |
| OneRec | 0.5967 | 0.2836 | 0.6347 | 0.2840 | 0.5802 | 0.2667 | 0.6209 | 0.2671 |
| **OneLive** | **0.6887** | **0.3213** | **0.7388** | **0.3218** | **0.6720** | **0.3046** | **0.7246** | **0.3052** |
| 相对 OneRec 提升，原文 | 15.42% | 13.29% | 16.40% | 13.31% | 15.82% | 14.21% | 16.70% | 14.26% |

相对提升计算为 $(OneLive-OneRec)/OneRec\times100\%$。Click HR@128 的绝对增量为 0.1037，若按百分率表达是 **10.37 个百分点**，而不是 16.70 个百分点。LongView HR@128 的绝对增量为 0.1041，即 10.41 个百分点。这两项是据表格自行计算。

OneLive 在全部八项指标上领先，HR 和 MRR 同时改善，说明不只是扩大候选覆盖，也提高了头部排序质量。TIGER 低于 GNN，作者在附录解释为直接用粗粒度/静态 SID 历史难适应动态直播，缺少丰富 side information；这说明“换成生成范式”本身并不足够。

**表 6：线上 A/B，所有数值为原文相对提升**

| 应用 | Exposure | CTR | Click Count | Watch Time | Follow |
|---|---:|---:|---:|---:|---:|
| 快手 | +1.32% | +0.41% | +1.73% | +0.58% | +1.36% |
| 快手极速版 | +1.96% | +0.72% | +2.70% | +0.41% | +2.07% |

最佳组合上线后连续观察近一个月。点击量增长同时来自曝光与 CTR 的提升，不能把全部点击增量归因于点击概率改善。论文结论称系统每天服务 4 亿用户，这是作者部署规模声明，不等于 A/B 实验组样本量。

线上有曝光、点击、观看和关注的正向结果，但没有报告实验分流比例、置信区间、显著性检验、绝对 baseline，以及付费/送礼指标的主 A/B 数值。作者称显著改善，读者仍无法从披露内容独立审计统计显著性。

**Figure 4：参数扩展**

> 原文报告模型变大时训练 loss 持续下降，但边际收益递减，最终上线 0.08B 版本。HTML 未提供该图可提取的 img 链接，本文不补写未核实的各模型规模与 loss 数字。

这属于参数扩展的定性证据，不是已经拟合可复用的 Scaling Law：原文没有报告指数、数据/计算的联合缩放、compute-optimal frontier 或参数扩大后的在线收益。

**Figure 5：分层在线实验**

> 附录比较低活跃、高活跃和核心付费用户，作者报告多数指标改善，少量指标轻微下降，低活跃用户收益最大；未在表格提供具体分层数值，HTML 无可提取 img 链接。

作者将低活跃收益与级联系统对长尾需求的忽略联系起来，但没有单独的因果实验验证该机制。因此只能作为合理解释，而不是证明已解决冷启动或长尾偏差。

**Figure 6：动态 SID 案例**

![Figure 6(a)：实际画面为带货与宠物互动状态切换，源码子图标题却为 Talent Show Author](https://arxiv.org/html/2602.08612v1/case_1_v2.png)

该图实际状态为“推广化妆品 → 推广零食 → 与猫互动 → 推广化妆品”，对应 SID 为 $(3424,3061,7964)$ → $(3424,3061,2462)$ → $(3424,4070,5146)$ → $(3424,3061,7964)$。同一主播第一层稳定，细层随内容变化，回到相似状态时 SID 可复现。

![Figure 6(b)：实际画面为聊天、唱歌、跳舞切换，源码子图标题却为 E-Commerce Author](https://arxiv.org/html/2602.08612v1/case_2_v2.png)

该图实际状态为“聊天 → 唱歌 → 跳舞 → 聊天”，对应 SID 为 $(2068,7981,5993)$ → $(2068,2676,4516)$ → $(2068,645,4557)$ → $(2068,7981,1648)$。回到聊天时前两层恢复，第三层不同，说明相似活动不保证细节 code 完全相同。

**图注校核提醒**：原文两个子图的 Talent Show / E-Commerce 标题与可见内容对调；以上按真实图片解释，不照抄错误类别。两个案例支持状态响应能力，但不足以证明所有主播都具有稳定身份前缀、量化层次固定可解释或没有 SID 抖动。

### 3.3 Ablation Study (消融实验)

**表 1：量化设置比较，原文约 400 万主播 embedding**

| 表示 | 量化 | 每层大小 | UR L0 | UR L1 | UR L2 | UR L0×L1 | CR SID | CR Author |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MLLM | Res-Kmeans | 512 | 100.00% | 99.61% | 97.66% | 53.83% | 28.10% | 63.83% |
| MLLM | Res-Kmeans | 8192 | 88.99% | 63.93% | 53.10% | 2.34% | 3.56% | 9.47% |
| IA | RQ-VAE | 512 | 100.00% | 100.00% | 100.00% | 74.41% | 15.76% | 39.76% |
| IA | RQ-VAE | 8192 | 100.00% | 100.00% | 100.00% | 1.16% | 8.54% | 22.78% |
| IA | Res-Kmeans | 512 | 100.00% | 100.00% | 100.00% | 93.98% | 9.72% | 23.03% |
| **IA** | **Res-Kmeans** | **8192** | **100.00%** | **100.00%** | **100.00%** | **4.50%** | **0.66%** | **1.76%** |

UR 是已使用 code 数除以可用 code 数；CR SID 是多主播共享的 SID 数除以已使用 SID 数；CR Author 是与他人共享 SID 的主播数除以主播总数。它们衡量不同对象，不能互相替代。

在相同 8192 Res-Kmeans 设置下，将 MLLM 换为 IA，主播冲突率由 9.47% 降至 1.76%，自行计算下降 7.71 个百分点，约 81.4% 相对降幅。IA 的单层利用率也更高。相同 IA 和 8192 设置下，Res-Kmeans 的 CR 明显低于 RQ-VAE，但论文没有完整披露两种量化器的等预算调参，故应保留比较边界。

**表 3：组件堆叠/替换，Click 数据**

| 变体 | ACC@all | HR@128 | HR 相对初始基线提升，原文 |
|---|---:|---:|---:|
| OneRec，3×512 MLLM | 0.613 | 0.621 | 基线 |
| + 3×8192 MLLM | 0.592 | 0.643 | +3.54% |
| + 3×512 IA | 0.616 | 0.640 | +3.06% |
| + 3×8192 IA | 0.608 | 0.684 | +10.14% |
| + Standard Dec-Only | 0.618 | 0.695 | +11.92% |
| + Lazy Dec-Only | 0.621 | 0.710 | +14.33% |
| + MTP | 0.619 | 0.708 | +14.01% |
| + Gated-Attn | 0.619 | 0.710 | +14.33% |
| + TA Gated-Attn | 0.630 | 0.717 | +15.46% |
| + Full OneLive | 0.641 | 0.725 | +16.75% |

这张表包含组内替换与跨组逐步堆叠，**不是每行都相对于上一行单独加一个组件**。尤其 MLLM/IA 和码本大小是替换选择；表中相对提升均对初始 0.621，不是相邻行的增益。

重要观察：

- **表示与码本共同贡献最大的一段提升**：IA + 8192 达到 HR 0.684，高于初始 0.621。仅大码本或仅 IA 的效果都更小，说明降低冲突与增加协同区分性相互补充。
- **训练 ACC 不是选型的唯一依据**：大码本 MLLM 的 ACC 从 0.613 降至 0.592，但 HR 升至 0.643；IA 大码本也存在 ACC 略降、HR 大升。词表任务难度、冲突率与推理有效性都影响最终效果。
- **Lazy 架构提升效果，MTP 换取效率**：Lazy 的 HR 为 0.710，MTP 为 0.708，轻微损失约 0.002 的绝对值，换来显著加速；不能说 MTP 自身提高了离线准确率。
- **时间信息比 gate 本身更关键**：普通 gate 为 0.710，Time-Aware gate 为 0.717。按表相邻行自行计算约 +0.986% 相对 HR，但这不等于原文有效主播率 +14.29% 那个不同指标。
- **Full 有额外收益，但归因不完全透明**：Full 为 0.725。作者另做 RL 表，但这里没有逐项明确 Full 相比 TA 包含哪些新增配置，不能将整段 0.008 的提升完全归因于某一个 RL 算法。

主表 Click HR@128 为 0.7246，这里为 0.725；初始 OneRec 为 0.6209 与 0.621。表 3 精度更低，因此 16.75% 与主表 16.70% 的差异主要应按表格精度理解，不当成两个明显不同的结论。

**表 4：Sequential MTP 的效率收益**

| 主 decoder 层数 | 方案 | QPS 相对提升 | 平均计算图延迟 ms | P99 ms |
|---:|---|---:|---:|---:|
| 6 | Lazy Dec-Only | 基线 | 6.82 | 13.34 |
| 6 | + MTP | +62.0% | 2.97 | 5.04 |
| 3 | Lazy Dec-Only | 基线 | 5.05 | 8.48 |
| 3 | + MTP | +31.8% | 2.25 | 3.62 |

三层配置平均延迟下降约 55.45%，六层下降约 56.45%，均由 $(原延迟-新延迟)/原延迟$ 自行计算，前者亦为正文报告值。原文报告 L20 GPU 的 MFU 为 22.78%，在线 ranking model 为 2.56%，但比较的系统工作负载不完全展开，不能仅按两者比值推出等比例端到端加速。

这里测的是**计算图执行延迟**，不是包括请求排队、内容编码、动态索引、网络与业务过滤的完整请求延迟。QPS 相对提升也不等于平均延迟降低百分比，它们受 batching、并发和资源调度共同影响。

**表 5：RL 影响，全部是 ranking model 的预测 Reward**

| Beam Top | 方案 | LVTR | CTR | WTR | GTR |
|---|---|---:|---:|---:|---:|
| 64 | OneLive | 0.03808 | 0.04883 | 0.00536 | 0.00127 |
| 64 | + DPO | 0.03680 | 0.04723 | 0.00513 | 0.00123 |
| 64 | + GRPO | **0.04070** | **0.05042** | **0.00549** | **0.00136** |
| 256 | OneLive | 0.03066 | 0.04092 | 0.00473 | 0.00113 |
| 256 | + DPO | 0.03131 | 0.04142 | 0.00468 | 0.00114 |
| 256 | + GRPO | **0.03405** | **0.04346** | **0.00494** | **0.00118** |

GRPO 在两种 Top-K 下四项 reward 均提高；DPO 在 Top64 四项下降，在 Top256 三项改善、WTR 略降，不能概括成“DPO 在大 beam 下所有目标均变好”。WTR 的全称原文未展开，不自行猜测。

Top64 下，GRPO 的 LVTR 相对提升约 6.88%，CTR 约 3.26%，GTR 约 7.09%；Top256 下 LVTR 约 11.06%，CTR 约 6.21%。这些是据表格自行计算，计算式为 $(GRPO-基础)/基础\times100\%$，不是线上实际率的提升。

作者认为 GRPO 利用整组反馈，比只选极端正负对的 DPO 更稳健。但未报告重复实验、reward 噪声控制或独立评估器；该解释仍需更充分消融验证。Top256 的平均 reward 低于 Top64 反映更深候选的分数分布，不能当成模型变差，也不能跨 Top-K 直接比较为同一评估条件。

**QK Norm 与动态组件的证据边界**：QK Norm 有训练曲线对比，但没有单独报告 HR/线上增益；30 秒窗口、静态属性门控、pooling 的独立收益、更新频率和在播硬约束也没有完整独立消融。现有组件表支持整体设计有效，不能精确识别每项设计的因果贡献。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**从“实体 ID”转向“实体状态 ID”**。直播主播身份相对稳定，但可推荐价值随时间变化。用实时内容、长期共性、身份和协同监督共同构建 SID，避免内容-only 表示过度合并相似主播；表 1 的冲突率和表 3 的 HR 为这点提供了较直接证据。这一思路也适用于库存、价格或场景持续变化的推荐实体。

**把 SID 层级与计算预算联系起来**。粗层生成使用深 decoder，残差细化用轻量 decoder；保留顺序依赖、共享部分参数和 KV cache，比不加区分地压缩整个模型更有针对性。效果仅轻微变化，QPS 与计算图延迟明显改善，是本文最清晰的精度/效率 trade-off。

**不仅加时间特征，也将时间条件注入生成锚点**。历史时刻和请求时刻分别进入 context 与 BOS，gate 再对读出的特征做选择；普通 gate 几乎无效而时间感知 gate 有收益，提示时间条件和结构要配合，而不是把所有实时信息丢进普通 feature concat。

**监督生成与偏好优化分工明确**。MTP 学习可生成、可识别的主播 SID，Pantheon/GRPO 将候选概率重新分配到多目标高价值区域。整组相对优势在所报告 reward 上优于极端样本对，且只对 1% 请求执行 RL 控制计算开销，是有实际价值的工业折中。

**结果不止离线分数**。私有大规模日志、多组件消融、推理性能、两款产品近一个月 A/B 共同构成证据链；作者没有只依赖一个公开小数据集的 HR 改进来论证部署价值。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的局限或取舍**：这是 work in progress；作者明确观察到模型扩大后收益递减，并因线上约束选择 0.08B；MTP 保持近似生成效果而不是全面提升准确率；部分用户分层指标存在轻微下降。原文没有独立、系统的 limitations 章节，下面主要是读者推断与可验证建议。

**1. 动态 SID 的一致性和稳定性仍是核心缺口。** 内容频繁切换会改变 SID，而历史记录、训练标签、reward 样本与在线索引可能处于不同版本。建议披露事件时间语义、码本与索引版本，以及 fixed-codebook 重编码/码本重训的分工；实验比较时间片快照、更新延迟、SID 抖动率、映射失效与 HR 的关系。可进一步尝试稳定 identity token + 动态 state token 的分解，但是否更好需要在同预算下验证。

**2. 时间感知不能替代硬生命周期约束。** Hour/Day/Week 主要提供周期性时间条件，不直接给出“这位主播当前在线”。建议引入在播候选 trie、生成过程的合法前缀 masking 或最终 eligibility filtering，分开报告合法 SID 率、在播主播率、过滤后 recall 与总请求 P99。可比较请求距历史事件时间、距开播时间等 relative-time 特征，检验是否比周期特征更适合生命周期建模。

**3. Reward 模型既训练又评估，存在评分器迎合风险。** 表 5 提高的是排序模型认可程度，不自动等价于用户真实收益。建议使用独立 reward evaluator、holdout 曝光反馈和逐算法 online A/B，并报告 propensity 校正或其他偏差控制；检查 GRPO 是否偏向高送礼/高热度主播而损害多样性、低付费用户或作者生态。

**4. 关键训练公式需要修订，复现参数缺失。** DPO 缺 log、GRPO 目标符号、Pantheon BCE 负号、MTP 下标和 reference/rollout 角色应明确。建议提供伪代码、token-level 概率与 mask、所有 loss 权重、优化器与学习率、候选数、同步周期、KL 配置及双塔负采样细节。这些问题降低可复现性，但不足以仅凭排版公式断言实际实现错误。

**5. 量化器与 baseline 公平性需要更透明的审计。** 码本更大减少冲突，也改变词表难度与计算成本；IA 引入额外协同训练。建议在同参数、同实时特征、同量化预算、同在线候选约束下比较 OneRec/判别式 baseline，并同时报告 HR、冲突率、有效率、算力和更新成本。还应分离“动态状态本身”和“更丰富 side information”的收益。

**6. 全链路成本尚未证明。** 生成器的计算图延迟很低，但 MLLM 内容更新、双塔实时对齐、量化、SID 映射和 reward 计算仍有成本。建议报告每千在线主播的更新吞吐、内容编码成本、索引更新耗时、单位请求 GPU 时间，以及完整请求平均/P99 延迟，避免仅凭 decoder 指标认定整条服务链一定更便宜。

**7. Scaling 和泛化证据较窄。** 一个私有平台的数据、定性的参数-loss 曲线和少量案例不足以得出通用 scaling 规律。建议增加训练数据量与计算量联合 scaling、其他直播平台或不同供给分布测试、新主播/突发热门/内容骤变切片，以及误差条和 A/B 置信区间。

**总体结论**：OneLive 的价值是把动态内容表征、协同区分性、时间条件和分层计算整合成可用的直播生成式推荐方案。论文在现有工业设定中给出了较强效果与效率证据，但最关键的后续工作不只是继续增大模型，而是补齐动态状态的一致性、严格在线资格约束、独立 reward 验证以及全链路成本评估。
