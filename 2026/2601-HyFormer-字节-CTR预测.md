# HyFormer: Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR Prediction

> **Authors**: Yunwen Huang, Shiyong Hong, Xijun Xiao, Jinqiu Jin, Xuanyuan Luo, Zhe Wang, Zheng Chai, Shikang Wu, Yuchao Zheng, Jingjian Lin。前四位作者为共同一作；Zheng Chai、Shikang Wu 为通讯作者。
> **Affiliation**: 字节跳动 ByteDance AML 与 ByteDance Search；第一作者属于 ByteDance AML。
> **Venue**: arXiv preprint, 2026。源码中的 ACM 会议名称、DOI 和 2025 年日期为模板占位信息，不能据此认定正式发表。
> **Links**: [arXiv v2](https://arxiv.org/abs/2601.12681v2) | [PDF v2](https://arxiv.org/pdf/2601.12681v2)。原文未提供公开代码仓库。
> **发表日期依据**: arXiv 首次提交 2026-01-19；阅读版本为 v2，修订于 2026-01-23。文件命名使用首次提交年月。
> **正文来源**: `/data/workspace/arxiv_papers/src/2601.12681/Hyformer.tex`，从 arXiv 源码归档获取；无外部正文 input/include/subfile 文件，无需降级 PDF。归档中的图片文件与 v2 HTML 中的文件对应。
> **图片来源**: https://arxiv.org/html/2601.12681 ，页面中的实际 object/data 属性指向 `2601.12681v2/*.svg`；以下链接均从页面提取并下载验证，不是猜测生成。
> **完整性**: 完整读取摘要、引言、相关工作、全部方法、训练与部署优化、四张实验表、Scaling 分析、线上实验和结论；原文无附录。图片链接可用；曲线解读依据正文与图注，不提供未能核实的逐点数值。原文对层间 token 选取等实现细节不充分，相关位置明确标注。

---

## 1. Quick Overview (快速概述)

**Problem (问题)**：工业 CTR 模型既要读取数千条用户行为，又要融合用户、候选、搜索 query、上下文和交叉特征。主流的 LONGER → RankMixer 流水线先压缩行为，再做特征交互；压缩时 query 信息偏窄，融合发生得偏晚，下一层序列读取也无法利用交互后产生的新语义。

**Method (方法)**：HyFormer 把“读取长序列”和“增强读取 query”放入同一个逐层交替的骨干。Global Tokens 先由非序列特征与序列池化摘要生成，再以 cross-attention 读取各自的行为序列；随后与非序列 tokens 一起做 RankMixer 风格的混合，得到语义更丰富的 query，继续下一轮读取。它不是让所有非序列 tokens 都直接关注长序列，而是用少量 query 控制成本。

**Results (效果)**：在抖音搜索 30 亿样本上，HyFormer 的 Query-level AUC 为 0.6489，高于生产基线 LONGER + RankMixer 的 0.6478，绝对增加 0.0011，相对增加约 0.170%。与表中最强的其他模型 MTGR/OneTrans（Full Transformer）相比，AUC 增加 0.0006，训练 FLOPs 从 21.9T 降至 3.9T。线上人均观看时长提高 0.293%，人均视频完播数提高 1.111%，搜索改写率降低 0.236%。

**核心理解**：值得关注的不是新的注意力算子，而是把特征交互的结果反馈到下一层序列读取的 query 中。不同序列先分别读取，再在少量摘要 tokens 上交换信息。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

任务输入为用户行为历史 $S$、用户及其他非序列描述 $u$、候选物品 $v$，输出为交互概率 $\hat y=f_\theta(S,u,v)$。这是 CTR/搜索排序模型，而非生成式召回模型；Global Tokens 是稠密向量，不是语义 ID。

整体数据流为：语义分组 tokenization → 初始 Query Generation → 分序列编码与 Query Decoding → Query Boosting → 重复多层 → 顶层 MLP 预测。

![Figure 1：HyFormer 整体架构，交替执行 Query Decoding 与 Query Boosting](https://arxiv.org/html/2601.12681v2/hyformerv3.svg)

实验实现包含 **13 个非序列 tokens + 3 个 Global Tokens**，每条行为序列对应 1 个 Global Token，总共 16 个 token 进入 Mixer。所有对比模型的 Mixer token 数对齐为 16。方法公式允许每条序列设置更多 query，但不能把一般形式误读成实验实际配置。

非序列特征依据语义分组，而非直接展平后均匀切分；每个 token 维度记为 $D$。论文没有完整报告模型层数、隐藏维度、注意力头数以及每层的具体配置。

### 2.2 Core Modules (核心模块详解)

**模块一：Query Generation，全局上下文初始化**

功能是让用于读取长序列的 query 同时知道候选、非序列上下文和行为的粗略摘要，而不再仅仅依赖 target 特征。

输入为 $M$ 个非序列向量 $F_i\in\mathbb R^{1\times D}$ 和行为序列表示 $Seq$；输出为 $N$ 个 query，$Q\in\mathbb R^{N\times D}$。

```math
\mathrm{GlobalInfo}=\mathrm{Concat}\big(F_1,\ldots,F_M,\mathrm{MeanPool}(Seq)\big),
\qquad
Q=\big[\mathrm{FFN}_1(\mathrm{GlobalInfo}),\ldots,\mathrm{FFN}_N(\mathrm{GlobalInfo})\big].
```

$F_i$ 表示非序列特征 token；$M$ 是其数量；$Seq$ 是序列 embedding；$\mathrm{MeanPool}$ 为均值池化；$\mathrm{Concat}$ 为拼接；$\mathrm{FFN}_i$ 是生成第 $i$ 个 query 的前馈网络；$N$ 是 query 数量；$D$ 是隐藏维度。多序列实验的初始 query 包含多个序列的池化上下文。

**直觉理解**：先告诉检索器“当前用户是谁、这次候选是什么、历史大致是什么”，再让它决定去长历史的哪些位置找证据。首次生成后，深层不再重新运行初始 query MLP，而是使用前层更新后的 query。

原文支持 feature selection 和可选 query compression，但没有报告具体选择规则和压缩算子。因此不能据此实现一个声称与原文完全一致的模块。

**模块二：Sequence Representation Encoding，生成各层 K/V**

功能是为每个行为序列生成分层 key/value 状态。论文支持三类容量与成本不同的编码器，并非三者同时运行。

```math
\begin{aligned}
\text{Full Transformer:}\quad&H_l=\mathrm{TransformerEnc}_l(S),\\
\text{LONGER-style:}\quad&H_l=\mathrm{CrossAttn}(S_{\mathrm{short}},S,S),\\
\text{Lightweight:}\quad&H_l=\mathrm{SwiGLU}_l(S),\\
&K_l=H_lW_l^K,\qquad V_l=H_lW_l^V.
\end{aligned}
```

$S$ 是行为序列表示；$l$ 是层号；$H_l$ 是该层编码结果；$S_{\mathrm{short}}$ 是长度 $L_H$ 的紧凑短序列；完整历史长度为 $L_S$，满足 $L_H\ll L_S$；$W_l^K,W_l^V$ 是可学习投影矩阵；$K_l,V_l$ 是该层解码使用的 key/value。具体形状取决于编码策略，不能一概认为所有策略的 K/V 都有 $L_S$ 个位置。

Full Transformer 的序列注意力复杂度为 $\mathcal O(L_S^2)$；LONGER 式短序列关注长序列为 $\mathcal O(L_HL_S)$。这些是固定隐藏维度时的序列长度相关注意力复杂度，不代表全模型 FLOPs。轻量方案使用 attention-free 的逐位置前馈变换。

**直觉理解**：给定同一套“少量 query + 逐层交互”的上层结构，K/V 端可按延迟预算选择更强或更轻的编码器。

**模块三：Query Decoding，用少量 query 读取序列**

输入为该序列对应的 $Q_l\in\mathbb R^{N\times D}$ 和该层 $K_l,V_l$；输出为序列感知 query $\widetilde Q_l$。

```math
\widetilde Q_l=\mathrm{CrossAttn}(Q_l,K_l,V_l).
```

$Q_l$ 是第 $l$ 层读取 query；$K_l,V_l$ 是同层序列状态；$\mathrm{CrossAttn}$ 在原文中表示标准多头 cross-attention。为帮助理解，以下是单个注意力头的标准展开，属于解释性表达而非原文另一个新模块：

```math
\mathrm{Attention}(Q,K,V)
=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
```

在展开式中，$Q,K$ 为投影后的 query/key，$V$ 为 value，$d_k$ 为该头的 key 维度；softmax 在 key 位置上归一化。多头结构再拼接各头输出并投影。

**直觉理解**：先从具体历史事件中读取证据，再去做抽象特征交互，避免把 Global Tokens 和序列 tokens 混为一个 KV 池时，query 主要关注自身而非行为历史。后者是作者提出的解释，原文没有 attention map 实验直接验证。

作者在介绍中使用“bidirectional”表述，但展示的 cross-attention 并未明确将交互结果写回每个历史 item 的 K/V。更稳妥的理解是：**序列摘要进入交互层，交互后的 query 再控制下一轮序列读取**，不是已证明存在完全对称的 token 级双向更新。

**模块四：Query Boosting，通道重排与逐 token FFN**

解码后的 $N$ 个 query 与 $M$ 个非序列 tokens 拼接，得到 $T=N+M$ 个 token。该模块把序列证据与异质特征充分混合，再增强下一层读取的 query。

```math
X=[\widetilde Q_l,F_1,\ldots,F_M]\in\mathbb R^{T\times D},
\qquad
q_t=[q_t^{(1)}\|\cdots\|q_t^{(T)}],
\quad q_t^{(h)}\in\mathbb R^{D/T}.
```

```math
\widetilde q_h=\mathrm{Concat}(q_1^{(h)},\ldots,q_T^{(h)})\in\mathbb R^D,
\qquad
\widehat X=[\widetilde q_1,\ldots,\widetilde q_T]\in\mathbb R^{T\times D}.
```

```math
X_{\mathrm{boost}}=X+\mathrm{PerToken\text{-}FFN}(\widehat X).
```

这里用 $X$ 替换原文在 Boosting 段落复用的 $Q$，避免把 $N$ 个解码 query 与 $T$ 个 Mixer tokens 混淆。$q_t$ 是输入第 $t$ 个 token；$h$ 是通道块索引；$\|$ 是通道拼接；$\widehat X$ 是重排后的 token 集合；PerToken-FFN 对各 token 分别变换；残差保留原始表示。按照公式，$D$ 需要能被 $T$ 等分，或实现中采用另行定义的对齐策略，后者原文未报告。

**直觉理解**：每个输出 token 从所有输入 token 中取一段通道拼起来，然后由自己的 FFN 组合信息。这是 RankMixer 风格的通道分块与重排，不宜简单描述成“标准 MLP-Mixer 的 token-axis MLP”，也没有 attention 的两两打分矩阵。

重排本身的成本与 $TD$ 成正比，FFN 成本另计；不能把“轻量 token mixing”解释为全模型对隐藏维度也线性。

**实现边界 [待确认]**：Boosting 公式输出 $T$ 个 tokens，但下一层 Decoding 定义为每条序列对应的少量 query。原文未完整说明如何从 Boosting 输出中选取对应 Global Token、非序列 tokens 是否逐层更新，以及是否重复拼接初始非序列特征。实验明确保持 13+3=16 的总 token 数，不能将公式机械实现为 token 数逐层增长。

**模块五：Multi-Sequence Modeling，先独立读取后摘要交互**

![Figure 2：不同序列独立进行 Query Decoding，再通过 query 级混合交换信息](https://arxiv.org/html/2601.12681v2/multi-seq.svg)

功能是避免将语义与特征空间不同的历史强行对齐并合并。每条序列使用自己的 query 和对应 K/V，分别解码；跨序列信息通过 Query Boosting 的 Global Tokens 交换。

**直觉理解**：长搜索点击历史、短搜索行为、短 Feed 行为分别由专门的读取接口负责，再交流摘要。该设计不要求原始不同序列中的每个事件直接互相 attention。

### 2.3 Training Strategy (训练策略)

**Loss Function**：标准二分类交叉熵，无额外对比学习、生成式 token loss 或论文定义的辅助目标。

```math
\mathcal L=-\frac{1}{|\mathcal D|}
\sum_{(S,u,v,y)\in\mathcal D}
\left[y\log\hat y+(1-y)\log(1-\hat y)\right],
\qquad \hat y=f_\theta(S,u,v).
```

$\mathcal D$ 是训练样本集合；$|\mathcal D|$ 是样本数；$y\in\{0,1\}$ 为真实交互标签；$\hat y$ 为预测概率；$\theta$ 是模型参数。所有样本项权重一致，原文未报告额外 loss 权重。

**直觉理解**：优化目标没有改变，主要收益来自表示与信息流组织，而非特殊损失设计。原文未报告负采样方案、正负比例、学习率、优化器类型、warm-up 或 learning-rate schedule；只说明各基线使用相同 batch size 和 optimizer settings，并进行相同超参数调优。

**GPU Pooling**：长序列中特征 ID 的独特值通常仅占总 tokens 约 25%。系统先对特征去重、以压缩 embedding table 存储，在 GPU 前向重建序列，反向把重复位置的梯度聚合回表，降低 Host-to-Device 传输与主机内存负担。这里的 pooling 是系统级压缩重建，不是 Query Generation 的 MeanPool。

**异步 AllReduce**：第 $k$ 步的梯度同步与第 $k+1$ 步前后向重叠，dense 参数更新存在一步延迟，sparse 参数本地梯度可立即更新。作者报告该时序差异没有降低收敛和效果，但未给出相应对照表。原文的 $W_k=W_{k-1}+g_{k-1}$ 为简化更新表达，缺少学习率、符号约定和优化器状态，不应照抄为实际梯度下降实现。

**离线与线上**：离线从冷启动训练，线上使用 checkpoint warm start。原文讨论 KV cache / M-Falcon 对 query 数敏感，但没有给出 HyFormer 的缓存命中率、具体缓存规则或端到端服务延迟实测。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：抖音搜索系统连续 70 天日志中的子集，30 亿样本，包含用户、搜索 query、文档、交叉及多种序列特征。非公开工业数据；原文未明确 train/validation/test 的时间切分、比例和去重规则。

**三条主要序列**：长期搜索点击历史最长 3000；经 Query Search 模块筛选的 top-50 搜索行为；经同模块筛选的 top-50 Feed 行为。Query Search 的具体算法未报告。

**评价指标**：Query-level AUC，先在每个搜索 query 内计算 AUC，再跨 query 平均，越高越好，不是直接将所有曝光混在一起的全局 AUC。原文未交代单类别 query 的处理。参数量为 dense 参数，不含完整 sparse embedding table；FLOPs 为 batch size 2048 下训练前向和反向合计，不是单样本在线推理 FLOPs。

**基线与公平性**：两阶段架构以 LONGER / Full Transformer 编码序列，再用 RankMixer / Full Transformer / Wukong 交互；统一架构采用作者实现的 MTGR/OneTrans 变体。所有模型 batch size 为 2048，Mixer token 数 16，共享 optimizer settings 和调参条件，使用 64 GPU 集群。MTGR 与 OneTrans 被合并报告，不能视为二者各自官方实现的独立复现结果；HyFormer 也不是与每个基线严格等参数、等 FLOPs。

### 3.2 Main Results (主实验结果)

**Table 1：全部主要对比。** 参数单位为百万 dense 参数；FLOPs 单位为 $10^{12}$，均对应训练 batch。

| 序列模型 / 统一模型 | 特征交互 | Query-level AUC | dense 参数（M） | 训练 FLOPs（T） |
|---|---|---:|---:|---:|
| LONGER | RankMixer | 0.6478 | 386 | 3.5 |
| LONGER | Full Transformer | 0.6472 | 416 | 6.2 |
| LONGER | Wukong | 0.6465 | 385 | 5.2 |
| Full Transformer | RankMixer | 0.6481 | 388 | 6.6 |
| Full Transformer | Full Transformer | 0.6474 | 418 | 9.3 |
| Full Transformer | Wukong | 0.6468 | 387 | 8.3 |
| MTGR/OneTrans（LONGER 变体） | 统一架构 | 0.6480 | 406 | 6.6 |
| MTGR/OneTrans（Full Transformer 变体） | 统一架构 | 0.6483 | 450 | 21.9 |
| **HyFormer** | **逐层混合** | **0.6489** | **418** | **3.9** |

以下为阅读者基于表中数值自行计算：相对 AUC 增益为 $(AUC_{\mathrm{new}}-AUC_{\mathrm{base}})/AUC_{\mathrm{base}}\times100\%$。

- 对生产基线 LONGER + RankMixer：绝对 +0.0011，即 +0.11 个百分点；相对 +0.170%。参数增加约 8.29%，训练 FLOPs 增加约 11.43%。所以不能说它对生产基线“计算更低”。
- 对最强两阶段模型 Full Transformer + RankMixer：绝对 +0.0008，相对 +0.123%；训练 FLOPs 减少约 40.91%，但 dense 参数增加约 7.73%。
- 对最强其他统一模型 MTGR/OneTrans（Full Transformer）：绝对 +0.0006，相对 +0.093%；训练 FLOPs 减少约 82.19%，参数减少约 7.11%。

同一种序列编码下，RankMixer 特征交互均优于 Full Transformer/Wukong；加强序列自注意力有益，但不能弥补晚融合的全部差距。HyFormer 的优势是精度与计算的较好折中，不是所有资源指标都无条件领先。

**Figure 3：参数与 FLOPs 扩展。**

![Figure 3(a)：参数规模与 AUC](https://arxiv.org/html/2601.12681v2/params0123.svg)

![Figure 3(b)：训练 FLOPs 与 AUC](https://arxiv.org/html/2601.12681v2/flops0123.svg)

作者研究约 200M 到 1B+ 参数范围，报告 HyFormer 在类似参数/FLOPs 下优于 LONGER + RankMixer，并随着扩展保持更明显收益。原文称其体现 power-law 趋势，但未给出拟合公式、指数、置信区间和逐点数据表。因此可以认定为实验范围内更好的扩展趋势，不能进一步声称证明了可外推的通用 Scaling Law。

**Table 3：序列侧信息与长度扩展。**

| 序列长度 | 架构 | sparse dim 64 的 AUC | sparse dim 224 的 AUC | 绝对 AUC 增益 | 相对增益（自行计算） |
|---|---|---:|---:|---:|---:|
| 1000 | BaseArch | 0.6478 | 0.6484 | +0.0006 | +0.0926% |
| 1000 | HyFormer | 0.6489 | 0.6497 | +0.0008 | +0.1233% |
| 3000 | BaseArch | 0.6486 | 0.6490 | +0.0004 | +0.0617% |
| 3000 | HyFormer | 0.6499 | 0.6507 | +0.0008 | +0.1231% |

64 维含 item ID、search query textnet classification、timestamp 三类信息；224 维进一步加入 search query ID、author ID、event ID、playtime，共七类。这里同时改变了维度与输入信息种类，不能将收益全归因于纯宽度扩展。

在 1000 长度下 HyFormer 比基线多获得 0.0002 的绝对 AUC 宽度/信息扩展收益；3000 下多获得 0.0004。原表的 +0.03%/+0.06% gap 来自相对增益的差，不是最终模型 AUC 差。最终 AUC 差分别为 0.0013 和 0.0017（224 维条件）。

**Table 4：线上 A/B。** 对比线上强 RankMixer 基线，系统场景为抖音搜索。

| 指标 | 方向 | 原文报告 Gain |
|---|---|---:|
| 人均观看时长 | 越高越好 | +0.293% |
| 人均视频完播数 | 越高越好 | +1.111% |
| 搜索 query 改写率 | 越低越好 | -0.236% |

```math
\mathrm{QueryChangeRate}=\frac{N_{\mathrm{reform}}}{N_{\mathrm{total}}}.
```

$N_{\mathrm{reform}}$ 是发生搜索改写的不同 user-query 对数量；$N_{\mathrm{total}}$ 是全部不同 user-query 对数量。作者将用户主动进一步限定 query 视为负向搜索体验信号。表中 Gain 按原文保留，未给出原始水平、A/B 时长、流量比例、样本量、置信区间或显著性检验，不能反推出改写率降低了 0.236 个百分点。

### 3.3 Ablation Study (消融实验)

**Table 2：全量结果。** 相对变化列为原表数据，相对 HyFormer 0.6489，不是百分点。

| 配置 | AUC | 相对变化（原文） | dense 参数（M） | FLOPs（T） |
|---|---:|---:|---:|---:|
| HyFormer | 0.6489 | 0 | 418 | 3.9 |
| Query 去掉序列池化 tokens | 0.6486 | -0.05% | 415 | 3.9 |
| Query 去掉非序列与序列池化信息 | 0.6484 | -0.08% | 414 | 3.8 |
| HyFormer w/o Global Tokens | 0.6484 | -0.08% | 414 | 3.8 |
| BaseArch w/ Global Tokens | 0.6480 | -0.14% | 505 | 3.6 |
| BaseArch w/o Global Tokens | 0.6478 | -0.17% | 387 | 3.5 |
| HyFormer + Merge Seq | 0.6485 | -0.06% | 397 | 3.9 |

**Query 的全局信息有用**：仅删除池化摘要损失 0.0003 AUC，进一步删除非序列全局上下文、回到 target-only query 损失 0.0005。即使 query 数没有大幅增加，初始化语义质量也会影响后续深层读取。

**只改 query 不够**：传统两阶段架构加入 Global Tokens 后仅从 0.6478 到 0.6480，绝对 +0.0002，且参数从 387M 增至 505M。HyFormer 完整模型达到 0.6489，支持“全局 query 与逐层交互结合”优于单独丰富 query。

**分序列建模有益**：合并序列后由 0.6489 降到 0.6485，绝对 -0.0004；FLOPs 同为 3.9T，但参数下降。因此其收益包含语义分离与不同配置容量的共同影响，并非严格完全等参数的因果隔离。

**解释上的边界**：表中名为“Query Boosting”的分组，没有给出一个严格保留其他部分、只删除 Mixer Boosting 的独立对照；“HyFormer w/o Global Tokens”具体实现也未完整展开。不能由该表精确分摊 Query Generation、Boosting 和层间耦合的全部独立贡献。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把 query 当成逐层演化的语义接口**：序列读取 query 不必固定为候选 embedding。它可以吸收全局上下文、其他序列摘要和上一层交互结果，改变下一轮检索方向。相关证据包括 query 上下文消融及传统架构加入 Global Tokens 收益偏小的对照。

**统一不意味着所有 tokens 一锅 attention**：少量 query 负责读取长序列，Mixer 负责异质特征交换，各自承担适合的计算模式。与强统一基线的 FLOPs 对比支持这种分工的价值。

**跨序列交互可延迟到摘要层，但跨层不必晚融合**：保留不同序列语义，在 query 级交换信息，再反复读取，可以同时避免原始序列强制对齐和一次性序列压缩的信息瓶颈。

**主干可复用现有组件**：方法允许不同序列编码器，并继承 RankMixer 风格交互，对已有 LONGER + RankMixer 工业系统有改造思路。离线和线上都报告收益，说明不只是在小型公开 benchmark 上展示结构。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的取舍**：Full Transformer、LONGER 和轻量 SwiGLU 编码分别对应容量与效率取舍；增加 query 会影响 KV cache/M-Falcon 服务效率；异步 AllReduce 带来 dense/sparse 更新时序不一致。作者没有独立的局限章节。

以下均为阅读者推断与建议，而非原文已验证结论：

- **可复现性不足**：补充层数、隐藏维度、head 数、逐层 Global/NS token 更新与路由、K/V 生成细节、数据切分及完整训练 recipe；公开可运行代码或在公开数据上复现。
- **更干净的结构消融**：在相同 dense 参数和 FLOPs 下分别测试固定 query、仅全局初始化、仅逐层 Boosting、完整交替；单独关闭 Mixer，区分结构耦合与容量增益。
- **服务成本证据不足**：报告 p50/p99 latency、吞吐、缓存占用、命中率与 query 数变化；训练 batch FLOPs 不足以证明在线效率优越。
- **Scaling 需分离变量**：固定侧信息种类只扩 embedding 宽度；固定宽度只加新字段；再单独扩深度、query 数和序列长度，报告拟合及不确定性，检验收益究竟来自哪里。
- **需要检验信息反馈机制**：可视化各层 query attention、控制跨序列池化和 Mixer 路径，确认下一轮读取是否真的转向更有价值的行为事件，而不是仅提高模型表达容量。
- **线上统计尚不充分**：增加多次重复、置信区间、A/B 时长、流量规模和用户分层结果。搜索改写率并非总能等价于体验差，需结合意图澄清场景做诊断。

**最终判断**：HyFormer 的最有价值设计，是让异质特征交互持续改善下一轮序列读取的 query。现有证据支持它在该抖音搜索数据与线上系统中的效果和扩展优势，但不足以推导所有业务都适用、已经建立通用幂律、或者服务延迟必然更低。
