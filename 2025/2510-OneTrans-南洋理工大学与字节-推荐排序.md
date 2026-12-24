# OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender

> **Authors**: Zhaoqi Zhang, Haolei Pei, Jun Guo, Tianyu Wang, Yufei Feng, Hui Sun, Shaowei Liu, Aixin Sun。前三位为共同第一作者，后两位为通讯作者。
> **Affiliation**: 第一作者同时隶属于南洋理工大学（Nanyang Technological University）与字节跳动（ByteDance）；其余作者来自字节跳动或南洋理工大学。
> **Venue**: 作者在 v3 首页及 arXiv Comments 中注明已被 The Web Conference 2026（WWW 2026）接收，camera-ready 版本尚待发布。本笔记基于 arXiv 预印本，不将模板中的占位会议信息视为正式出版元数据。
> **Links**: [arXiv](https://arxiv.org/abs/2510.26104) | [本文使用的 v3](https://arxiv.org/abs/2510.26104v3)。源码与摘要页未提供项目代码链接。
> **发表日期依据**: 首次提交为 2025-10-30，故文件归入 2025/2510；所读 v3 修订于 2026-02-02。
> **正文来源**: LaTeX 源码 `/data/workspace/arxiv_papers/src/2510.26104/main.tex`，下载自 `https://arxiv.org/src/2510.26104v3`。未降级到 PDF，也未使用 HTML 正文替代源码。
> **图片来源**: 同版本 [arXiv HTML](https://arxiv.org/html/2510.26104v3)。图片以 `<object data="…svg">` 而非 `<img src>` 提供，下文链接来自实际 object 属性，不是猜测文件名。Figure 2 的 SVG 下载成功；本地预览因缺少 SVG 渲染依赖未生成，不影响源码全文阅读。
> **完整性**: 已完整读取主源码，覆盖摘要、引言、相关工作、方法、全部五组实验和结论；无外部正文 input/include/subfile。源文件末尾的附录、额外表格和旧版实验为注释，不属于当前有效论文内容，未用作实验事实。正文完整；图片链接已提取，Markdown 查看器对外链 SVG 的支持可能不同。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：工业推荐精排通常先把行为序列压成向量，再与用户、候选商品、上下文特征做交互，形成 encode-then-interaction（先编码、后交互）的两段式架构。序列建模和特征交互分别扩容虽然有收益，但会引入信息压缩瓶颈与执行碎片化。

**Method（方法）**：OneTrans 把行为事件转为 S-tokens，把非序列特征转为 NS-tokens，统一放入一个因果 Transformer；S-tokens 共享参数，NS-tokens 使用 token-specific（位置专属）QKV 与 FFN。再通过逐层缩短 query 的金字塔结构、跨候选及跨请求 KV 缓存，把较大的网络变得可部署。

**Results（效果）**：在 291 亿曝光的工业数据上，91M 参数的 OneTrans_S 以接近 RankMixer+Transformer 的训练计算量，取得更好的 CTR/CVR 指标；330M 的 OneTrans_L 进一步提升。线上相对约 100M 的 RankMixer+Transformer，Feeds 人均 GMV 增加 5.6848%，端到端 p99 延迟降低 3.91%；Mall 人均 GMV 增加 3.6696%。

**阅读主线**：这不是通过生成商品 ID 做召回的生成式推荐论文，而是保留丰富特征的 DLRM 式候选排序论文。最重要的贡献是将模型的信息流设计和缓存条件一起考虑，而不是简单把原有模块换成更大的 Transformer。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入为用户多种历史行为序列、用户静态特征、候选商品特征与请求上下文。处理链路为：特征 embedding → S/NS tokenizer → 拼接统一 token 序列 → 多层 OneTrans Pyramid Block → 保留 NS 表征 → 任务预测头 → 候选商品 CTR/CVR 分数。

```math
\hat y_{u,i}=f(i\mid\mathcal{NS},\mathcal S;\Theta),
\qquad
\mathbf X^{(0)}=[\mathrm{S\!\!\!-tokens};\mathrm{NS\!\!\!-tokens}]
\in\mathbb R^{(L_S+L_{NS})\times d}.
```

$u$ 为用户，$i$ 为候选商品；$\mathcal S$ 为历史行为序列集合；$\mathcal{NS}$ 为用户、商品、上下文的非序列特征集合；$\Theta$ 为模型参数；$L_S$、$L_{NS}$ 分别为两类 token 数量；$d$ 为统一隐向量维度。S 序列可以包含用于分隔行为类型的可学习 `[SEP]`。

![Figure 1：传统先编码后交互与 OneTrans 统一建模的比较](https://arxiv.org/html/2510.26104v3/compare_all.svg)

![Figure 2：统一 token 输入、金字塔堆叠和混合参数化模块](https://arxiv.org/html/2510.26104v3/onetrans_all.svg)

Figure 2(a) 展示 S/NS 输入与逐层缩短的 token 序列；(b) 展示 RMSNorm、Mixed Causal Attention、Mixed FFN 的 pre-norm 残差块；(c) 展示 S 共享参数、NS 使用专属参数。

**重要的信息流边界**：论文引言使用了“bidirectional information exchange”的表述，但有效方法明确将 S 放在 NS 前，并使用标准因果 mask。因此历史 S 表征不能读取后面的候选商品 NS；NS 可以读取全部历史 S 及此前 NS。应理解为统一图中的多种交互，而不是每一对 S/NS token 都实现双向注意力。正是 S 不依赖候选商品这一约束，使其可跨候选缓存。

### 2.2 Core Modules (核心模块详解)

**模块一：非序列 Tokenization**

功能是将数百个异质特征变成固定数目的 $d$ 维 token。数值特征先分桶，类别特征使用 one-hot 等编码后嵌入；具体 embedding 维度、完整字段清单原文未报告。

Group-wise Tokenizer 按语义人工分组，每组使用独立 MLP：

```math
\mathrm{NS\!\!\!-tokens}
=[\mathrm{MLP}_1(\operatorname{concat}(\mathbf g_1)),\ldots,
\mathrm{MLP}_{L_{NS}}(\operatorname{concat}(\mathbf g_{L_{NS}}))].
```

$\mathbf g_j$ 是第 $j$ 组特征 embedding，$\mathrm{MLP}_j$ 是该组的多层感知机，concat 为向量拼接。输出形状为 $L_{NS}\times d$。

默认 Auto-Split 则一次投影所有字段，再切分：

```math
\mathrm{NS\!\!\!-tokens}
=\operatorname{split}\big(\mathrm{MLP}(\operatorname{concat}(\mathcal{NS})),L_{NS}\big).
```

此处 $\mathcal{NS}$ 表示完成嵌入后的非序列输入，split 将投影结果分为 $L_{NS}$ 个 $d$ 维 token。由输出形状可知投影最终输出宽度需为 $L_{NS}d$，但原文未给出 MLP 中间层配置。

**直觉理解**：Group-wise 把“哪些特征应该放在一起”的决定交给人工；Auto-Split 交给端到端学习，同时把多个小 kernel 合为一次大投影。注意 Auto-Split token 未必对应单一的用户/商品字段组，但各 token 槽位仍可有不同参数。

**模块二：多行为序列 Tokenization 与融合**

输入为 $n$ 类序列，每个事件 embedding 拼接商品 ID 与类别、价格等 side information。行为类型内部共享一个输入投影，不同类型可以使用不同投影：

```math
\mathcal S=\{\mathbf S_1,\ldots,\mathbf S_n\},\qquad
\mathbf S_i=[\mathbf e_{i1},\ldots,\mathbf e_{iL_i}],
```

```math
\widetilde{\mathbf S}_i
=[\mathrm{MLP}_i(\mathbf e_{i1}),\ldots,\mathrm{MLP}_i(\mathbf e_{iL_i})]
\in\mathbb R^{L_i\times d},
```

```math
\mathrm{S\!\!\!-tokens}=\operatorname{Merge}
(\widetilde{\mathbf S}_1,\ldots,\widetilde{\mathbf S}_n),
\qquad L_S=\sum_{i=1}^n L_i+L_{SEP}.
```

$i$ 为行为类型索引，$j$ 为事件索引；$L_i$ 为该类事件数；$\mathbf e_{ij}$ 为原始事件 embedding；$\mathrm{MLP}_i$ 将其变为 $d$ 维；$L_{SEP}$ 为分隔 token 数。行为类型编号 $i$ 与前述候选商品编号是不同语境下的符号。

两种 Merge 方式：

- Timestamp-aware：将不同类型事件按时间穿插融合，并带有序列类型指示，作为默认配置。
- Timestamp-agnostic：按购买 → 加购 → 点击等意图强弱拼接不同类型，之间插入 `[SEP]`；高意图事件位于前面，使后续低意图 token 能读取它们。

**直觉理解**：前者建模真实跨行为的时间依赖，后者在时间不可用时用业务意图顺序提供结构。原文未明确说明位置编码形式和类型指示的具体实现，不应擅自补为 RoPE 或某种 embedding。

**模块三：Mixed Causal Attention**

输入为 RMSNorm 后的 $L\times d$ token 表征，其中 $L=L_S+L_{NS}$。输出为每个 query 的上下文向量，多头注意力本体不变，只修改参数分配：

```math
(\mathbf q_i,\mathbf k_i,\mathbf v_i)
=(\mathbf W_i^Q\mathbf x_i,\mathbf W_i^K\mathbf x_i,\mathbf W_i^V\mathbf x_i),
```

```math
\mathbf W_i^\Psi=
\begin{cases}
\mathbf W_S^\Psi, & i\le L_S,\\
\mathbf W_{NS,i}^\Psi, & i>L_S,
\end{cases}
\qquad \Psi\in\{Q,K,V\}.
```

$\mathbf x_i\in\mathbb R^d$ 为 token 状态，$\mathbf q_i,\mathbf k_i,\mathbf v_i$ 为 query/key/value；$\mathbf W_S^\Psi$ 是所有 S 共用的投影；$\mathbf W_{NS,i}^\Psi$ 是特定 NS 槽位的独立投影。具体每头维度、注意力输出投影的参数化细节原文未完整展开。

**直觉理解**：历史事件虽有不同行为来源，经输入投影对齐后可共享序列建模权重；非序列 token 来源、统计与语义差异更大，独立参数提高区分能力。因果 mask 让 NS 聚合历史证据，同时让历史编码与候选商品解耦。

NS 间交互也具有方向性：后面的 NS 能读取前面的 NS，但反向不成立。因此 NS 排列和最终预测头读取哪些 token 可能影响表达能力；原文未给出对应消融或预测头的详细结构。

**模块四：Mixed FFN 与 Pre-Norm 残差块**

```math
\operatorname{MixedFFN}(\mathbf x_i)
=\mathbf W_i^2\,\phi(\mathbf W_i^1\mathbf x_i),
```

```math
\mathbf Z^{(n)}
=\operatorname{MixedMHA}(\operatorname{Norm}(\mathbf X^{(n-1)}))
+\mathbf X^{(n-1)},
```

```math
\mathbf X^{(n)}
=\operatorname{MixedFFN}(\operatorname{Norm}(\mathbf Z^{(n)}))
+\mathbf Z^{(n)}.
```

$\mathbf W_i^1$、$\mathbf W_i^2$ 是 FFN 的两层权重，遵循 S 共享、NS 专属的规则；$\phi$ 是激活函数，原文未指定种类；$n$ 为层号；Norm 为 RMSNorm；MixedMHA 为混合参数化多头注意力。上述是未显式写入缩短操作的块公式；金字塔版本仅保留 query 子集，残差相应取该子集。

**直觉理解**：RMSNorm 在注意力和 FFN 前对齐异质 token 的数值尺度，减少训练不稳定；FFN 进一步为不同 NS 槽位建立专门的非线性变换。不要把该公式自动改写为原文未报告的 SwiGLU。

**模块五：Pyramid Stack（金字塔堆叠）**

不是先把历史直接删掉再算注意力，而是在当前层让较少的尾部 token 发出 query，同时让它们读取当前层全部输入的 K/V：

```math
\mathcal Q=\{L-L'+1,\ldots,L\},\quad L'\le L,
\qquad \mathbf q_i=\mathbf W_i^Q\mathbf x_i\;(i\in\mathcal Q).
```

$L$ 是当前层输入长度，$L'$ 是保留的尾部 query 数，$\mathcal Q$ 为尾部位置集合。K/V 仍由当前层全部 $L$ 个 token 生成，注意力后仅保留 $L'$ 个输出，下层输入随之缩短。NS 始终位于尾部，最终层保留数与 NS 数匹配。

```math
\operatorname{AttentionCost}=O(LL'd).
```

$d$ 为隐宽；该式描述注意力交互项，不包含所有投影、FFN 等总计算。固定 FFN 宽度时，其计算随保留 token 数 $L'$ 线性增长。

**直觉理解**：当前层的长历史先被尾部状态吸收，下一层再以更紧凑的表征继续加工。这样省掉许多不需要传到高层的旧事件输出，避免“每层都把全部历史重新算一遍”。

默认调度为逐层线性缩短、按 32 的倍数取整，顶部设为 NS 数。正文描述 S 模型从 1190 到 12、L 模型从 1500 到 16，同时混用“sequential query tokens”与顶部 NS 数量的措辞；精确的逐层长度表和初始长度是否含 NS 没有明确给出，复现时需确认，不能据此声称存在某个确定的层长数组。

**模块六：跨候选与跨请求 KV 缓存**

一次请求中同一用户的历史 S 相同、候选 NS 不同，因此分两阶段：

- Stage I：每个请求仅执行一次 S 侧计算，缓存逐层 K/V 与注意力输出。
- Stage II：每个候选计算自身 NS，读取缓存的 S K/V，并执行自身 NS 注意力及专属 FFN。

候选相关的序列，例如 SIM 的 candidate-specific 历史，不能作为公共 S 复用；论文先通过 pooling 将其聚合为 NS 输入。

**跨候选成本的准确解释**：若有 $C$ 个候选，用户历史子图从重复执行 $C$ 次变为执行一次；整次排序仍有 $C$ 次候选特定计算。可概念性表示为：

```math
T_{\mathrm{naive}}\approx C(T_S+T_{NS}),
\qquad T_{\mathrm{cached}}\approx T_S+C T_{NS}.
```

这里 $T_S$、$T_{NS}$ 分别表示用户历史和候选特定工作的成本，式子为阅读者解释，不是原文公式。它澄清了引言中 $O(C)\rightarrow O(1)$ 仅针对可共享历史工作，而非整个排序过程。

跨请求时，作者假设行为序列 append-only（只追加）：新请求复用上一请求缓存，只计算新增行为。原文写序列侧由 $O(L)$ 降至 $O(\Delta L)$，$\Delta L$ 为新增事件数。这是对重算事件量的简化描述，不意味着长上下文注意力总 FLOPs 与旧长度完全无关。

**复现边界**：多行为重排序、迟到事件、滑动窗口删除、金字塔层长变化、模型更新均可能破坏缓存有效性。原文没有给出这类缓存失效策略、增量金字塔算法或跨请求训练时的反向传播细节。

### 2.3 Training Strategy (训练策略)

**任务定义**：

```math
\mathrm{CTR}_{u,i}=P(\mathrm{click}=1\mid\mathcal{NS},\mathcal S;\Theta),
```

```math
\mathrm{CVR}_{u,i}=P(\mathrm{conv}=1\mid\mathrm{click}=1,\mathcal{NS},\mathcal S;\Theta).
```

CTR 为曝光后的点击概率，CVR 为点击条件下的转化概率；$u,i,\mathcal{NS},\mathcal S,\Theta$ 含义同前。不要把 CVR 直接等同于曝光到订单的联合概率。

**Loss Function**：原文未报告具体损失函数、CTR/CVR 任务权重、loss reduction、CVR 样本选择或缺失标签处理方式。二元排序任务常见的 BCE 不能未经证据写成本论文已使用的目标。

**训练技巧与基础设施**：

| 项目 | 原文设置 |
|---|---|
| OneTrans_S | 6 层，$d=256$，4 个 attention heads，91M 稠密参数 |
| OneTrans_L | 8 层，$d=384$，330M 稠密参数；head 数未明确单独报告 |
| 非序列输入 | Auto-Split |
| 多行为融合 | Timestamp-aware |
| 稀疏 embedding 优化器 | Adagrad，正文写 $\beta_1=0.1,\beta_2=1.0$ |
| 稠密参数优化器 | RMSProp，lr=0.005，alpha=0.99999，momentum=0 |
| Weight decay | 不使用 |
| 梯度裁剪 | 稠密层阈值 90，稀疏层阈值 120 |
| 每 GPU 训练 batch | 2048 |
| 每 GPU 在线推理 batch | 100 |
| 硬件与并行 | 16 张 H100，data-parallel all-reduce |
| 系统优化 | FlashAttention-2、BF16/FP16 混合精度、activation recomputation（激活重计算）、低精度推理 |

**优化器描述疑点**：标准 Adagrad 不以 $\beta_1,\beta_2$ 作为通常配置项，论文此处可能是内部实现参数或描述错误；需要作者或代码确认，不能直接转为通用框架的 Adagrad 参数。

原文没有报告预训练、数据增强、负采样比例、学习率 schedule、FFN expansion ratio、dropout 或完整 embedding 表配置。参数规模不含 sparse embeddings。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集（Table 1）**：单个大规模工业排序日志数据，未公开数据集名称。

| 统计项 | 数值 |
|---|---:|
| 曝光样本 | 29.1B，即 291 亿 |
| 去重用户 | 27.9M，即 2790 万 |
| 去重商品 | 10.2M，即 1020 万 |
| 日均曝光 | 118.2M ± 14.3M |
| 日活用户 | 2.3M ± 0.3M |

数据按时间处理，特征在曝光时快照，点击、订单标签按生产窗口聚合，以降低未来信息泄漏。确切离线训练/验证日期、标签窗口长度和日志时间跨度没有报告；线上对照与实验模型都使用过去 1.5 年生产数据训练并部署，不应将其自动等同于 Table 1 的数据跨度。

**Next-batch evaluation**：每个 mini-batch 先以 eval mode 预测并记录结果，然后在同一 batch 上训练；日内汇总 AUC/UAUC，再跨天做宏平均。这是流式先测后训评估，而不是通常静态 train/test split。要复现必须还原这一评价过程。

**指标**：CTR/CVR 各报告 AUC 与 UAUC，越高越好；UAUC 为曝光数加权的用户级 AUC。用户仅有单一类别标签时如何处理，原文未明确；作者提醒 CVR UAUC 由于每用户样本少而较不稳定。效率中 Params 不含稀疏 embedding，TFLOPs 为 batch size 2048 下训练计算，不是线上单样本 FLOPs。

**主要 Baselines**：DCNv2+DIN 为历史生产基线；增强交互模块得到 Wukong/HiFormer/RankMixer+DIN；固定 RankMixer 后替换序列模块得到 StackDIN/LONGER/Transformer 组合。论文称各模型使用相同特征并控制计算预算，但主表各模型 TFLOPs 并不全部相同。最有说服力的近等预算比较是 OneTrans_S 与 RankMixer+Transformer，不能把 OneTrans_L 对小基线的全部收益归因于纯架构。

### 3.2 Main Results (主实验结果)

**离线效果（Table 2）**

DCNv2+DIN 的绝对基准为 CTR AUC 0.79623、CTR UAUC 0.71927、CVR AUC 0.90361、CVR UAUC 0.71955；10M 参数，0.06 TFLOPs。

下表复制原文相对基准报告的 `Δ%` 数值。原文没有明确给出离线 `+x%` 的计算公式，因此保留其口径，不擅自换算成绝对 AUC 或百分点；这与明确注明 relative deltas 的线上指标要分开。

| 模型 | CTR AUC Δ% | CTR UAUC Δ% | CVR AUC Δ% | CVR UAUC Δ% | 参数 M | 训练 TFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Wukong + DIN | +0.08 | +0.11 | +0.14 | +0.11 | 28 | 0.54 |
| HiFormer + DIN | +0.11 | +0.18 | +0.23 | -0.20 | 108 | 1.35 |
| RankMixer + DIN | +0.27 | +0.36 | +0.43 | +0.19 | 107 | 1.31 |
| RankMixer + StackDIN | +0.40 | +0.37 | +0.63 | -1.28 | 108 | 1.43 |
| RankMixer + LONGER | +0.49 | +0.59 | +0.47 | +0.44 | 109 | 1.87 |
| RankMixer + Transformer | +0.57 | +0.90 | +0.52 | +0.75 | 109 | 2.51 |
| OneTrans_S | +1.13 | +1.77 | +0.90 | +1.66 | 91 | 2.64 |
| OneTrans_L | **+1.53** | **+2.79** | **+1.14** | **+3.23** | 330 | 8.62 |

解读：

- OneTrans_S 对比 RankMixer+Transformer，参数少约 16.5%，训练计算多约 5.2%（阅读者按表计算）；四项效果指标均更好，支持统一架构优于单纯的后融合。
- 两者 CTR AUC 的报告增量分别为 +1.13 与 +0.57，差为 0.56 个“原文 Δ% 单位”，不是未经确认的 0.56 个绝对 AUC 百分点。CVR UAUC 的对应差为 0.91 个单位。
- OneTrans_L 四项指标最优，但从 S 到 L 同时增加宽度、深度和输入长度，不能把变化归因于唯一轴。
- RankMixer+StackDIN 的 CVR UAUC 为负，HiFormer+DIN 也为负；模块增强并不是所有任务和所有指标都单调改善。

**系统优化（Table 4）**

未优化 OneTrans_S：训练 runtime 407 ms、训练显存 53.13 GB；推理 p99 54.00 ms、推理显存 1.70 GB。

| 相对未优化 S 的优化项 | 训练时间变化 | 训练显存变化 | 推理 p99 变化 | 推理显存变化 |
|---|---:|---:|---:|---:|
| Pyramid stack | -28.7% | -42.6% | -8.4% | -6.9% |
| Cross-request KV caching | -30.2% | -58.4% | -29.6% | -52.9% |
| FlashAttention | -50.1% | -58.9% | -12.3% | -11.6% |
| Mixed precision with recomputation | -32.9% | -49.0% | -69.1% | -30.0% |

论文表述这些为针对未优化基线的消融，不能把表内百分比累加或连乘得到一个未经报告的组合收益。FlashAttention 训练收益强于推理收益；低精度项服务端收益最大。激活重计算本身仅用于训练，不能将该行推理加速归因于“推理时重计算”。

**最终部署效率（Table 5）**

| 指标 | DCNv2+DIN | OneTrans_L |
|---|---:|---:|
| 训练 TFLOPs | 0.06 | 8.62 |
| 稠密参数 M | 10 | 330 |
| MFU（原表数值） | 13.4 | 30.8 |
| 推理 p99 ms | 13.6 | 13.2 |
| 训练显存 GB | 20 | 32 |
| 推理显存 GB | 1.8 | 0.8 |

尽管 L 有 33 倍稠密参数、约 143.7 倍表中训练计算，模型推理 p99 仍略低于旧基线。上述倍率由阅读者按表计算，关键原因包括更高硬件利用率、历史计算复用与低精度执行，不能解读为 Transformer 总成本天然比 DLRM 小。MFU 通常表示 model FLOPs utilization，原表未明确单位，故保留原数值。推理显存的组件口径未完整交代，尤其不宜据此推断整个稀疏 embedding 服务占用。

**Scaling（Figure 3）**

![Figure 3(a)：长度、深度、宽度扩展的计算与 UAUC 权衡](https://arxiv.org/html/2510.26104v3/tradeoff_scaling_singlecol.svg)

![Figure 3(b)：OneTrans 与 RankMixer 基线的对数计算量扩展趋势](https://arxiv.org/html/2510.26104v3/scaling_law_singlecol_bw.svg)

正文给出的结论是：扩展历史长度收益最大；加深一般比加宽更有质量收益，但深度增加串行延迟，宽度更利于并行。联合增加深度和宽度后，OneTrans 的 ΔUAUC 对训练 FLOPs 的对数呈近线性趋势，斜率高于在 RankMixer 侧扩到 1B 的 RankMixer+Transformer。

论文未报告该趋势的数值拟合参数、置信区间、拟合优度或跨数据规模验证，因此更准确地说是“观测到近 log-linear 的扩展趋势”，不是已建立普适的计算最优 scaling law。图的精确点值不从源码注释中的旧版表格补齐。

**线上 A/B（Table 6）**

Control 为约 100M 的 RankMixer+Transformer，不使用序列 KV 缓存；treatment 为启用服务优化的 OneTrans_L。用户/账号级哈希随机分流，报告用户级指标和端到端每曝光 p99 延迟变化。

| 场景 | Click/u | Order/u | GMV/u | 端到端 p99 延迟 |
|---|---:|---:|---:|---:|
| Feeds | +7.737% ** | +4.351% * | +5.685% * | -3.91% |
| Mall | +5.143% ** | +2.577% ** | +3.670% * | -3.26% |

`*` 为 $p<0.05$，`**` 为 $p<0.01$。正文更精确的 Feeds order/u、GMV/u 为 +4.3510%、+5.6848%；Mall 为 +2.5772%、+3.6696%。Mall 包含 Feeds 及其他子场景，因此两行不是相互独立的数据集，不能相加。

这里 relative lift 的明确口径为：

```math
\operatorname{Lift}(m)=\frac{m_{\mathrm{treatment}}-m_{\mathrm{control}}}
{m_{\mathrm{control}}}\times100\%.
```

$m$ 为相应用户级指标或延迟；业务指标正数更好，延迟负数更好。论文另报用户 Active Days +0.7478%、冷启动商品 order/u +13.59%，但没有完整子组统计或冷启动定义。

作者称使用用户级分层 bootstrap 构建双侧 95% CI，但表中只给点估计与显著性星号，没有具体区间端点、实验时长、流量占比或用户样本数。线上验证的是更大模型、统一架构与服务优化的整体替换，不是纯架构等参数、等缓存条件的隔离实验。Table 5 模型 p99 与 Table 6 端到端 p99 口径不同，也不能直接等同。

### 3.3 Ablation Study (消融实验)

Table 3 均以 OneTrans_S 为参考，以下保持原文 `Δ%` 口径。

| 变体 | CTR AUC Δ% | CTR UAUC Δ% | CVR AUC Δ% | CVR UAUC Δ% | 参数 M | TFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Group-wise tokenizer | -0.10 | -0.30 | -0.12 | -0.10 | 78 | 2.35 |
| Timestamp-agnostic fusion | -0.09 | -0.22 | -0.20 | -0.21 | 91 | 2.64 |
| Agnostic fusion，无 SEP | -0.13 | -0.32 | -0.29 | -0.33 | 91 | 2.62 |
| 所有 token 全共享参数 | -0.15 | -0.29 | -0.14 | -0.29 | 24 | 2.64 |
| Full attention | +0.00 | +0.01 | -0.03 | +0.06 | 91 | 2.64 |
| 不使用 pyramid | -0.05 | +0.06 | -0.04 | -0.42 | 92 | 8.08 |

**输入侧**：默认 Auto-Split 与按时间融合都更好。Agnostic 基础上再去掉 SEP，四项分别进一步下降 0.04、0.10、0.09、0.12 个原文 Δ% 单位（阅读者做表内相减）。源码该段正文一处写成“timestamp-aware 下去 SEP”，与表格、方法及后续总结矛盾，本笔记以表格的 agnostic 变体为准。

**参数侧**：全共享参数使四项均下降，支持 NS 专属参数的价值；但该变体从 91M 降到 24M，混入容量差异。虽然 TFLOPs 相同，仍需等参数的共享模型或低秩适配对照，才能更严格隔离“异质参数化”的机制收益。

**注意力侧**：Full 与 causal 效果相近，说明可选择有利于缓存的因果形式，而不必为严格双向交互牺牲复用条件。表中两者报告 TFLOPs 同为 2.64，不能根据一般 FlashAttention 理论自行替换为减半数值。

**金字塔侧**：去掉 pyramid 的计算从 2.64 增至 8.08 TFLOPs，约 3.06 倍；采用 pyramid 相对完整序列方案省约 67.3% 表中 FLOPs（阅读者按 `(8.08-2.64)/8.08` 计算）。效果并未普遍提高，CVR UAUC 反而下降 0.42 个原文 Δ% 单位，表明持续保留所有旧 token 未必有益。作者另称等 TFLOPs 下 pyramid 可支持接近 1.75 倍长序列，但没有在主表详细展开该匹配实验。

**哪项贡献最大**：不能将不同机制和不同容量的消融简单排序。tokenizer、时间融合与参数分配在质量上均重要；pyramid 对计算削减最明显，KV 缓存对共享历史重复计算最关键，低精度对线上延迟的单项收益最大。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**模型设计服务于系统复用**：因果信息流保持历史与候选解耦，把可缓存性变成架构属性。对一请求多候选的工业排序，这比只关注单样本模型 FLOPs 更贴近真实成本。

**避免过早压缩历史**：让 NS 在统一堆叠中读取 token 级历史，并通过多层金字塔渐进汇聚，而不是在交互前先压成单个固定向量。OneTrans_S 的近等训练预算优势，是这一方向最有价值的证据。

**按同质性分配参数**：S 共享、NS 专属，不是将所有 token 机械套用 NLP 的完全共享权重。该思路可迁移到带有用户、商品、上下文等异质字段的其他排序模型，但需同时评估容量与服务成本。

**用结构换系统优化兼容性**：Full attention 没有明显质量优势，支持保留 causal mask；统一 Transformer 可以直接复用 FlashAttention、混合精度等成熟栈，而无须维护多个独立模块。

**同时提供离线、线上和效率证据**：论文不仅报告 AUC，还包括大规模用户级 A/B 与端到端延迟。不过真实工业有效性不等同于开源可复现性，二者应分别评价。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确指出的限制**：继续扩到明显大于 OneTrans_L 的规模仍受线上效率约束，需要进一步系统与模型协同优化。

**阅读者推断：严格双向建模与缓存存在张力**。引言的双向措辞比实际因果信息流更强。可验证改进是保留可缓存历史 encoder，再增加少量候选相关的轻量 refinement，并按等 p99/等吞吐比较收益，明确新增候选相关计算的成本。

**阅读者推断：金字塔增量缓存机制尚不充分**。尾部 query 集随历史长度变化，跨行为时间排序又可能改变旧位置。建议公开逐层缓存布局与失效条件，分别测试纯追加、滑窗删除、迟到事件和模型热更新下的正确性、命中率与尾延迟。

**阅读者推断：容量公平性仍需强化**。补充全共享但等参数规模的 Transformer、Group-wise 与 Auto-Split 等预算对照，以及同等 KV 缓存条件下的 RankMixer+Transformer。这样可区分 token 专属参数、统一架构、容量与工程优化各自的贡献。

**阅读者推断：训练细节限制复现**。需补充损失公式、任务权重、负采样与 CVR 标签处理、位置编码、FFN 激活与宽度、预测头、优化器参数解释以及缓存训练时的梯度传播规则。

**阅读者推断：Scaling 证据不足以外推普适规律**。建议报告拟合系数和不确定性，控制历史长度与数据量，测不同预算下 compute-optimal 深度/宽度/长度组合，并纳入在线 p99、吞吐和缓存显存，而不仅是训练 FLOPs。

**阅读者推断：公开泛化与统计信息仍不充分**。目前是一个非公开工业日志数据、两个有包含关系的线上场景。建议补充公开数据、业务域迁移、长尾/冷启动子组定义、多随机种子、CI 端点及实验时间，避免把单场景收益当成普遍结论。

**一句话结论**：OneTrans 最值得借鉴的不是“推荐也能用大 Transformer”，而是“统一 token 级建模、异质参数分配与候选无关缓存共同构成一个可扩展的工业排序骨干”；其近等预算离线结果和线上整体部署结果支持这一方向，但严格双向信息流、缓存边界及训练复现细节仍需要进一步澄清。
