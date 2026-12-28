# TokenFormer V2: Breaking the Resolution–Complexity Dilemma in Unified Recommendation

> **Authors**: Kaihui Wu*, Guoming Li*†, Liang Guo*, Yifeng Zhou*, Yuehong Hu*, Junwei Pan, Zhixiang Feng, Chengguo Yin, Wenqi Fan, Haijie Gu, Jie Jiang。前五位共同贡献；†表示腾讯犀牛鸟研究项目期间完成。
> **Affiliation**: 腾讯（Tencent Inc.）；香港理工大学。第一作者 Kaihui Wu 属于腾讯，Guoming Li 同时隶属腾讯与香港理工大学，Wenqi Fan 属于香港理工大学。
> **Venue**: arXiv preprint，2026；未从原文或元数据核实正式会议/期刊录用。
> **Links**: [arXiv v1](https://arxiv.org/abs/2611.19074v1)
> **发表日期依据**: arXiv 首次提交 2026-11-14；本次页面仅列出 v1。
> **正文来源**: `/data/workspace/arxiv_papers/src/2611.19074/unpacked/main.tex` 及其实际引用的摘要、引言、相关工作与 `Z.3.survey_multifield.tex`、模型概述、问题定义、分组布局、架构、复杂度、离线实验、工业部署、结论、附录及附录诊断/表格；核对 `sections/notation.tex`。优先读取 LaTeX 源码，未用 HTML 正文替代，未降级到论文 PDF。
> **图片来源**: https://arxiv.org/html/2611.19074 。页面图形不是 `<img>`，而是 `<object type="image/svg+xml">`；下文链接从真实 `data` 属性解析，路径含 v1，与源码和元数据一致。图1 SVG 已下载为 `/data/workspace/arxiv_papers/html/2611.19074_arch.svg`；未做像素级渲染核对，图示解释依据源码图注与正文。
> **完整性**: 已完整覆盖方法、公式、训练、主要实验、消融、工业结果及实际存在的附录。图片链接可用，但部分 Markdown 客户端可能无法直接显示 SVG，可打开原始链接；这不影响正文阅读完整性。
> **代码**: 已读取源码与 arXiv 元数据中未见作者提供的项目代码链接。

---

## 1. Quick Overview (快速概述)

**Problem (问题)**：长行为历史的统一推荐面临 resolution–complexity dilemma（分辨率与复杂度困境）：保留每个事件并做密集交互成本高，压缩成少量 query/summary 又使最终预测只能间接读取细节。本文希望让每个保留事件获得上下文建模，并始终保有到最终预测的直接访问路径。

**Method (方法)**：TokenFormer V2 将“保留多少事件表示”和“允许多少注意力交互”分开设计。事件在局部分组中与邻近行为、静态字段一起编码；组随深度合并，但不池化或丢弃事件；NS Fusion 与 Global Sync 用少量上下文 token 跨组通信，最终通过少量候选感知 readout queries 直接读取全部编码事件。

**Results (效果)**：TAAC 2026 上 AUC=0.8221、log loss=0.2261；相比最强预测基线 MixFormer（0.8211/0.2270），AUC 增加 0.10 个百分点，forward GFLOPs 为 3.86 对 19.75，即仅约 19.5%。线上微信视频号广告 A/B 测试报告 GMV 提升 2.33%，线上 AUC 改善 0.16%。

**与上一代的关键区别**：TokenFormer V1 主要用浅层全因果、深层缩窗及门控缓解统一表征问题，浅层仍有二次成本；V2 改为组内双向注意力、层间扩大局部范围、紧凑全局通信与最终全分辨率读取，不是简单加深 V1 或继续缩小滑窗。

**阅读判断**：最值得借鉴的是“稀疏交互不必等于压缩事件”。结果支持一个较好的精度/成本折中点，但并不支持固定分组数下无条件线性复杂度，也不意味着比所有轻量 query 架构更快。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

整体流程：多域历史与用户/候选/请求字段 → 四类 token 初始化 → 多层局部分组编码、字段融合、全局同步 → 少量 readout token 对全部 token 做 cross-attention（交叉注意力） → FFN 与任务预测头 → 转化概率。

![Figure 1：全分辨率行为流、分组层级及局部全局交互](https://arxiv.org/html/2611.19074v1/TokenFormer_v2_architecture_rev11.drawio.svg)

图1(a)展示行为流通过分层交互后仍可由最终 readout 直接读取；图1(b)展示 Local Group Attention、NS Fusion、Global Sync 与相邻组合并。合并扩大交互范围，不把多个行为平均或池化成一个 token。

四类矩阵均以每行一个 token 的形式表示：

| 符号 | token 类型 | 作用 | TAAC默认数量/形状 |
|---|---|---|---|
| $S$ | Behavior tokens（行为） | 每个保留事件的独立表示 | 最多1536；$n_S\times192$ |
| $N$ | Non-sequential / NS tokens（非序列） | 编码用户、候选与请求字段 | 64；$64\times192$ |
| $G$ | Group relay tokens（组中继） | 局部组与全局路径之间传递信息 | 32；$32\times192$ |
| $O$ | Readout tokens（读出） | 全局同步及最终候选感知查询 | 4；$4\times192$ |

TAAC 配置为宽度 $d=192$、3 层、分组数 $16\rightarrow8\rightarrow4$、GQA（grouped-query attention，分组查询注意力）6个 query heads、2个 key/value heads。行为域 A–D 截断长度分别为 256、256、512、512，总计1536。每域按“最新事件在前”排列后串联，各事件保留域 embedding 和域内位置。

**Full resolution 的边界**：它是对输入中“已保留事件”的逐 token 保留，不是对用户全生命周期无截断历史的保留。padding 可以移除，但原始布局位置必须保留；否则分组结构会改变。

### 2.2 Core Modules (核心模块详解)

**模块一：Cross-field Tokenization（跨字段 token 化）**

**功能**：把用户、候选、请求字段统一转为固定数量 NS tokens，使每个 NS token 都含全部字段的信息，而非一字段对应一 token。

**输入**：字段矩阵 $X\in\mathbb R^{f\times d}$。**输出**：$N^{(0)}\in\mathbb R^{n_N\times d}$。

```math
 e_r=\operatorname{Concat}_{j=1}^{f}(X_j[J_r])W_e,
 \qquad W_e\in\mathbb R^{(fd/n_N)\times d},
```

```math
 N^{(0)}=E+\operatorname{PFFN}(E).
```

$f$ 是进入该模块的字段 token 数，$n_N$ 是 NS token 数；$J_r$ 是第 $r$ 个等宽通道切片，要求 $n_N$ 整除 $d$；$E$ 堆叠所有 $e_r$；$W_e$ 是无 bias 的共享投影；PFFN 为每个 NS token 独立参数的前馈变换。

**直觉理解**：按通道切字段，每个 NS token 都拿到各字段的同一段通道，再融合成新的 $d$ 维表示。因此分给某个组的 NS 子集仍可能包含全部字段的信息。

**TAAC 的前置字段构造**：原始 71 个 categorical fields 先投影到32通道，经字段 mixer 后转置得到32个 token；低秩 DCN-V2 与 rank-4 FM 各贡献1个 token；dense fields 按原文规则经 MLP、聚合与 squeeze-and-excitation 生成其余 token，最终 $f=41$。41是前置模块输出数，不是原始字段数。候选字段另生成64维 query，通过零初始化投影为 $O^{(0)}$ 提供候选条件残差。

**模块二：Group-wise Token Layout 与 Local Group Attention**

**功能**：限制直接注意力范围，同时保留每个事件 token。

**分组公式**：

```math
 g_\ell(j)=1+\left\lfloor\frac{p_jb_\ell}{T}\right\rfloor.
```

$p_j\in\{0,\ldots,T-1\}$ 是事件在原始布局中的位置；$T$ 是最大历史长度；$b_\ell$ 是第 $\ell$ 层组数；$g_\ell(j)$ 为组编号。布局切成等长连续区间，padding 移除后仍用原来的 $p_j$，而非用有效事件数量重新压紧划组。

```math
 A_i=[S_i;N_i;G_i],\qquad \bar A_i=\operatorname{Local}(A_i).
```

$S_i$ 为第 $i$ 组事件；$N_i,G_i$ 为分配给该组的 NS 与 relay 子集；$[\cdot;\cdot]$ 沿 token 轴拼接；上横线表示组内更新。每个组分到 $n_N/b_\ell$ 个 NS 和 $n_G/b_\ell$ 个 relay；分组数须整除配置中的 $T,n_N,n_G$。

Local 为归一化、带注意力输出门控的 self-attention（自注意力）与残差 FFN。**组内是双向注意力**，同层各组共享局部注意力参数，不同层参数独立。没有有效事件的组不运行行为局部编码，其 NS/G 状态直接传入后续跨组更新。

**RoPE（旋转位置编码）**：仅对行为 query/key 使用域内位置 $r_j$；NS/G/O 不旋转。布局索引 $p_j$ 决定组，域内索引 $r_j$ 决定时间旋转，二者不能混用。组可能跨越域边界，但域 embedding 与域内位置仍区分来源。

**直觉理解**：每个事件先和邻近事件及字段上下文充分交互，预算不再花在所有事件两两直接打分上。历史在曝光前已发生，组内双向不等于读取曝光后的真实标签；复现仍应确保时间切分正确。

**模块三：Hierarchical Group Merging（层级分组合并）**

```math
 b_{\ell+1}=b_\ell/2.
```

该式是原文举例的逐层合并方案，不是所有配置必须如此。相邻两个组拼成一个更大组，所有 token 继续保留。默认16→8→4对应行为范围96→192→384个布局位置；加入NS/G后每组最大 token 数约为102→204→408。

**直觉理解**：深层扩大事件的直接交互邻域，但不是 shrinking-window。最后可仍有多个组，远程通信不必等到全历史合成一组才能发生。

**模块四：NS Fusion（非序列字段融合）**

**输入**：层输入 $N$ 和组内更新后的 $\bar N$，均为 $n_N\times d$。**输出**：同形状 $N^+$，重新分发至下一层各组。

```math
 U=\operatorname{TokenLinear}_{2n_N\rightarrow n_N}([N;\bar N]),
```

```math
 N^+=\operatorname{LN}_1\left(U+
 \operatorname{TM}(\operatorname{LN}_0(U))\right).
```

TokenLinear 是沿 token 轴、对各通道共享的 affine map（仿射映射）；LN为 LayerNorm；TM为 RankMixer 的无参数重排：$n_N\times d$ reshape 为 $n_N\times n_N\times(d/n_N)$，交换前两轴后 reshape 回去。$U$ 保留旧字段与新局部证据；$N^+$ 为融合输出。

**直觉理解**：各组观察到的行为证据写回字段表示，然后以共享上下文形式让其他组获得信息。注意有学习参数的 token-axis map 和无参数 TM 是两个不同算子，不能将整个 NS Fusion 说成无参数。

**模块五：Global Sync（全局同步）**

```math
 [G^+;O^+]=\operatorname{GlobalSync}([\bar G;O]).
```

**输入/输出**：$(n_G+n_O)\times d$，默认36×192。Global Sync 包含归一化、注意力输出门控、self-attention、FFN 和残差；relay 与 readout 相互可见。局部更新的 G 携带各组信息，$G^+$ 将全局上下文带回下一层，$O^+$ 累积预测所需状态。

**直觉理解**：无需让1536个事件全部两两打分，只用少量中继建立跨组通道。它仍是紧凑通信瓶颈，但不会替代 S 的逐事件表示。

**完整层更新**：

```math
 S^+=\bar S,\qquad
 N^+=\operatorname{NSFusion}(N,\bar N),\qquad
 [G^+;O^+]=\operatorname{GlobalSync}([\bar G;O]).
```

$S^+$ 保留局部编码细节，$N^+$ 共享字段证据，$G^+$ 承载全局状态，$O^+$ 积累候选查询。同层新全局信息回流到行为通常经过下一层 Local；最终 readout 也能直接读取全部行为。

**模块六：Full-Resolution Readout（全分辨率读出）**

```math
 Z=\operatorname{CrossAttn}\left(O^{(L)};
 [S^{(L)};N^{(L)};G^{(L)};O^{(L)}]\right),
```

```math
 \widehat y_k=\operatorname{Head}_k\left(
 \operatorname{vec}(\operatorname{FFN}(Z))\right).
```

$L$ 为层数；$O^{(L)}$ 为 query，全部最终 token 为 keys/values；$Z\in\mathbb R^{n_O\times d}$；vec 将读出矩阵展平；$k$ 为预测任务。cross-attention 有归一化、门控和 query 残差，RoPE 只作用于行为 keys，readout queries不旋转。输出 FFN 采用 token-specific 残差变换及 RMSNorm，随后预测头输出 logits 与二值概率。

**直觉理解**：全局通信可以压缩，但最终预测仍能针对候选在全部编码事件中挑证据，而不是只能读中继或少量历史summary。最终输出当然仍是紧凑表示，“full resolution”描述的是可访问的输入证据，不是最终输出维度无限增长。

**门控定义的可复现性**：原文多处写 attention-output gating，但未展开 V2 门控的完整数学形式、激活与投影实现；不能直接把 V1 的 sigmoid NLIR 式子当作本论文明确报告的 V2 实现。完整 FFN 中间宽度也未逐模块列出。

### 2.3 Training Strategy (训练策略)

**Loss Function**：原文明确说二值响应预测使用 binary cross-entropy（BCE，二元交叉熵），没有写完整聚合式。下面是该损失的标准展开，用来解释训练含义，不冒充原文编号公式：

```math
 \mathcal L_{\rm BCE}=-\frac1B\sum_{i=1}^{B}
 \left[y_i\log\widehat y_i+(1-y_i)\log(1-\widehat y_i)\right].
```

$B$ 为 batch 样本数，$y_i\in\{0,1\}$ 为转化标签，$\widehat y_i$ 为模型转化概率；优化 embedding、局部/全局交互、字段融合、读出及预测头参数。多任务时的权重及损失合并方式未报告，TAAC主任务是转化分类。没有使用 item-vocabulary next-item 生成损失的证据，也没有报告特定负采样。

**完整训练配方**：训练1个epoch，33.7k步，全局batch=1024，bf16；dense parameters用AdamW，$\beta=(0.9,0.98)$、weight decay=0.01，1000步warmup后cosine decay至峰值10%，dense梯度裁剪norm=1；embedding tables用Adagrad。V2 dense/embedding学习率分别为$2.8\times10^{-4}$/0.05；大于$10^6$的feature词表hash到$10^6$桶。原文未说明embedding学习率是否沿用同一调度。

**调参与checkpoint**：先在5%和15%训练子集分轮调dense/embedding学习率及结构超参数，再全量训练；每4k步测validation AUC，以最佳checkpoint评估test。单卡NVIDIA H20；full-attention Transformer用两卡但相同global batch，显存不够时做梯度累积。

**公平性条件**：所有baseline共享输入features、pipeline、64维embedding tables（623.5M参数）、共同预测head，dense参数约11M，保留各自原生架构。约11M仅指dense部分，不是总参数量；embedding占比非常大。各baseline的最佳学习率与宽深配置不同，附录有表6。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**TAAC 2026 数据**：47.1M曝光，34.8M训练曝光和12.3M更晚的测试曝光；训练最后30个文件约0.35M作validation。test用户未出现在training，兼有时间后移与用户不重叠约束。训练/测试正例率7.8%/8.2%。曝光含54个user categorical fields（其中18个多值）、17个candidate categorical fields、21个dense fields共2969个值；每事件含8–13个categorical side-information fields与timestamp，事件到曝光间隔映射为64个logarithmic time buckets。

**历史与分域**：默认A/B/C/D截断256/256/512/512；截断前test历史中位数436/261/292/1560，D域明显更长。dominant-domain覆盖约12%/7%/7%/75%，四项独立四舍五入不必精确合计100%。

**指标**：AUC越高越好；log loss、GFLOPs和推理延迟越低越好；training samples/s越高越好。离线AUC增量用pp（percentage points，百分点），例如0.001对应0.1pp。forward GFLOPs按每样本，training throughput按每H20 GPU；inference为batch摊销的微秒/样本，不是单请求端到端尾延迟。默认推理batch1024，标准Transformer为256。

**Baseline**：Transformer、TokenFormer、OneTrans、HyFormer、EST、Kunlun、MixFormer，分别代表完整流、query聚合、稀疏或层级方案。部分baseline比V2更省计算，评估应看Pareto折中，而不只看AUC排名。

### 3.2 Main Results (主实验结果)

**表2：默认1536事件、约11M dense参数**

| 模型 | Test AUC ↑ | Log loss ↓ | Forward GFLOPs | Train samples/s ↑ | Inference μs/sample ↓ |
|---|---:|---:|---:|---:|---:|
| Transformer | 0.8168 | 0.2288 | 32.59 | 161 | 2921 |
| TokenFormer | 0.8198 | 0.2281 | 28.52 | 333 | 1945 |
| OneTrans | 0.8192 | 0.2281 | 1.90 | 923 | 157 |
| HyFormer | 0.8204 | 0.2270 | 3.13 | 900 | 131 |
| EST | 0.8159 | 0.2290 | 2.75 | 779 | 271 |
| Kunlun | 0.8176 | 0.2288 | 2.05 | 929 | 171 |
| MixFormer | 0.8211 | 0.2270 | 19.75 | 537 | 727 |
| **TokenFormer V2** | **0.8221** | **0.2261** | 3.86 | 651 | 282 |

**相比最强预测baseline MixFormer**：绝对AUC增加0.0010，即0.10pp；相对AUC提升约0.122%，不是0.10%的同义写法。log loss相对下降约0.396%。GFLOPs降约80.46%，基线成本是V2的5.12倍；推理摊销时间改善2.58倍，训练吞吐提高约21.23%。这些是阅读者由表中数值计算，与作者“四舍五入到5.1倍、2.6倍、21%”一致。

**相比V1**：AUC增加0.0023，即0.23pp；成本28.52/3.86≈7.39倍，推理1945/282≈6.90倍。V2在本设置中不只是省计算，也提高预测精度。

**相比HyFormer**：AUC增加0.0017，即0.17pp，但forward成本增加约23.3%，training throughput更低，inference282对131微秒，约慢2.15倍。因此不能写“对所有baseline更快更准”。OneTrans和Kunlun也更省计算，本文优势是保留细粒度编码后的最优预测质量与可用成本。

![Figure 2：单epoch验证AUC学习曲线](https://arxiv.org/html/2611.19074v1/val_curves.svg)

**图2学习动态**：每4k步测一次；4k步V2相对TokenFormer、HyFormer、MixFormer领先0.20/0.27/0.25pp，并在已报告各checkpoint领先。它表明同一步数下学习效果更好；不同模型每步成本不同，不等于已证明所有训练时间点或等总compute下都更优。主实验未给多seed置信区间。

![Figure 3：384到3072满历史时的训练时间与峰值显存](https://arxiv.org/html/2611.19074v1/length_scaling.svg)

**图3长历史成本**：同一H20、batch256、满历史，事件384→3072即8倍，V2训练时间增5.3倍、显存增4.7倍，接近HyFormer的5.1/5.1倍。3072事件时V2比MixFormer训练快23%、少用40%显存；V1在可运行长度上训练时间为V2的6.6–6.9倍，最大长度超出96GB。这是有限范围实测，不是严格渐近指数或无条件线性证明。

**表3：加倍历史后重新训练**

| 模型 | 1536事件 AUC | GFLOPs | 3072事件 AUC | GFLOPs |
|---|---:|---:|---:|---:|
| TokenFormer | 0.8198 | 28.52 | 0.8201 | 68.94 |
| HyFormer | 0.8204 | 3.13 | 0.8204 | 6.22 |
| MixFormer | 0.8211 | 19.75 | 0.8210 | 39.50 |
| **TokenFormer V2** | **0.8221** | 3.86 | **0.8219** | 9.07 |

3072事件时V2仍领先MixFormer0.09pp、V1 0.18pp，成本分别低约4.36/7.60倍。但**V2自身加倍历史后AUC从0.8221下降到0.8219**；结果支持相对优势持续，不支持“历史越长精度越高”。默认1536的V2也超过其余模型在3072下的AUC。加长历史实验含必要梯度累积，不要与图3固定batch显存测量混用。

![Figure 4：主导域与缺失域用户分组收益](https://arxiv.org/html/2611.19074v1/group_gain.svg)

**图4用户覆盖鲁棒性**：D占约四分之三曝光；A–C主导用户相对MixFormer提高0.17–0.22pp，D主导提高0.08pp。存在inactive domain的用户提高0.24–0.27pp（对HyFormer）、0.24–0.30pp（对MixFormer）。A/B/D inactive占0.2%/0.5%/1.4%；C仅0.05%，未纳入该图的inactive比较。所有已报告分组收益为正，但稀有分组没有置信区间，不能推断对所有未报告人群都稳定改善。

![Figure 5：统一128维表示的probe信息与类间分离](https://arxiv.org/html/2611.19074v1/representation.svg)

**图5与表7：表示分析**：固定文件顺序选相同首200k test曝光；标准化128维pre-prediction表示，按用户hash划两半，一半训练L2正则logistic probe，一半评估。距离分析采样200k对单位归一化表示。

| 指标 | TokenFormer | HyFormer | MixFormer | TokenFormer V2 |
|---|---:|---:|---:|---:|
| Probe AUC ↑ | 0.8182 | 0.8181 | 0.8184 | **0.8204** |
| Probe MI下界估计，bits ↑ | 0.0798 | 0.0799 | 0.0797 | **0.0816** |
| Distance ratio ↑ | 1.68 | 1.68 | 1.50 | **1.70** |
| Centroid gap ↑ | 0.516 | 0.491 | 0.486 | **0.520** |
| Effective rank，结构描述 | 7.0 | 10.6 | 20.5 | 5.6 |

```math
 \widehat I_{\rm probe}=\widehat H_2(Y)-\widehat{\operatorname{CE}}_2(q).
```

$Y$为转化标签，$q$为held-out probe概率，$H_2$为标签binary entropy，$\operatorname{CE}_2$为以2为底的BCE，单位bits。总体层面该差是$ I(Y;Z)$的variational lower bound（变分下界）；有限样本估计不是精确真实MI，更不是证明编码保存了全部历史信息。

```math
 u_i=\frac{z_i}{\|z_i\|_2},\qquad
 D_{ab}=\mathbb E_{(i,j)\in\mathcal P_{ab}}\|u_i-u_j\|_2^2,
 \qquad R=\frac{D_{+-}}{(D_{++}+D_{--})/2}.
```

$z_i$为128维表示，$u_i$为单位向量，$\mathcal P_{ab}$为正负标签组合的采样对，$D_{+-}$为类间平均平方距离，$D_{++},D_{--}$为类内距离，$R$为等权类内标准化分离比。V2为0.663/((0.369+0.410)/2)≈1.70；MixFormer类间距离更大0.717，但类内分散也更大，ratio仅约1.50。因此单看绝对类间距离并不充分。

```math
 p_j=\frac{\sigma_j}{\sum_k\sigma_k},\qquad
 r_{\rm eff}=\exp\left(-\sum_jp_j\ln p_j\right).
```

$\sigma_j$为中心化表示矩阵的奇异值，不是平方奇异值；$p_j$为归一化奇异质量，$r_{\rm eff}$为熵有效秩。**V2有效秩最低但预测最好**，作者明确把rank作为谱集中程度描述，不定义为越大越好。与V1的中间行为坍塌诊断不同，这里测的是最终128维候选表示，不能把两种位置的rank直接混比。

**表5：工业历史日志、约1B dense参数**

| 模型 | 相对MixFormer的ΔAUC，pp | 参数 | 原表GFLOPs |
|---|---:|---:|---:|
| MixFormer-1B | 基线AUC=0.8004 | 1.01B | 15.3 |
| HyFormer-1B | −0.0962 | 1.07B | 15.8 |
| OneTrans-1B | −0.7792 | 1.04B | 121.0 |
| TokenFormer-1B | −0.0830 | 1.00B | 45.5 |
| TokenFormer V2-1B | +0.0572 | 1.00B | 70.2 |
| TokenFormer V2-1B*，简化输入 | +0.0712 | 1.00B | 23.1 |

表注将变化称作“relative changes (in pp)”但正文明确为AUC百分点，按绝对差解读：标准V2约0.800972，简化输入约0.801112。这两值是阅读者从baseline加差值换算，并非原表直接报告。

标准工业配置按近期与更旧历史分支编码，近期分支更深，通过NS Fusion/Global Sync连接，readout仍能读取全部保留事件。标准V2在同features、样本流、optimizer、hardware、参数规模下提高精度，但70.2GFLOPs高于MixFormer的15.3；不应沿用公开实验“更省计算”的结论到该配置。

带*版本移除来自DCN-V2等传统模型的辅助稀疏输入，成本70.2→23.1降67.1%，AUC额外增加0.0140pp；但features已经变化，不能用于纯backbone等输入对照。工业文字将70.2/23.1描述为forward-plus-backward cost，而TAAC表2明确为forward；原工业表头未逐行充分注明其它模型是否同一cost口径，跨表比较尤其应谨慎。即使按表内数字，23.1仍高于MixFormer15.3。

**线上A/B**：微信视频号广告pCVR排序；作者称两个bucket共享features、训练样本流、竞价策略、serving budget，仅backbone不同。报告GMV +2.33%、线上AUC +0.16%，并称GMV statistically significant。没有给出流量比例、实验时间/样本量、置信区间或p-value；线上AUC的0.16%未明确是相对变化还是百分点，因此不擅自换算。GMV不能与离线AUC百分点互相换算。

### 3.3 Ablation Study (消融实验)

**表4：各变体都重新全量训练**

| 变体 | Test AUC | 相对完整模型Δ，pp |
|---|---:|---:|
| 完整TokenFormer V2 | 0.8221 | 0 |
| 固定16组，不做hierarchical merging | 0.8219 | −0.02 |
| 组内去掉NS tokens | 0.8212 | −0.09 |
| 去掉NS Fusion | 0.8217 | −0.04 |
| 去掉Global Sync | 0.8209 | −0.12 |
| 去掉attention-output gating | 0.8218 | −0.03 |

最大下降来自Global Sync，其次是组内NS上下文，支持“局部事件需要字段感知且必须跨组连接”。Merging在该数据上收益仅0.02pp，比前两项小；门控0.03pp，不能照搬V1中门控是主要收益来源的排序。

缺少直接取消最终全分辨率readout或用summary替代S的独立消融，因此“保留所有事件”相对“同交互设计但压缩事件”的净收益还未被单独隔离。去模块还可能改变参数量/成本，原表未给全部变体的GFLOPs和统计误差。单项下降不能简单相加，也不足以证明任意数据上都有同样贡献顺序。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**设计变量拆分清楚**：事件表征数量、局部交互密度、全局通信宽度、最终readout可访问范围被分别控制。相比“省算力就必须丢token”，它给出更细致的统一推荐结构设计空间。

**字段上下文进入每个事件的编码**：NS不是最后才拼到summary后面，而是在local groups内影响behavior representation，再经fusion回流。这与纯query提取的差异在消融中有较强证据。

**双路径跨组通信**：NS Fusion传播字段感知证据，G/O同步历史全局状态。局部强交互不必等到最终层才交换远程信息，同时不把G当成S的替代品。

**实验规模与公平条件较明确**：TAAC使用47.1M曝光、用户不重叠后移test、共享embedding/head、近似匹配dense规模；工业既有固定日志1B模型对比，也有同预算在线A/B。比只给小数据单一AUC更接近实际部署问题。

**正确限制rank解释**：最终表征的effective rank不是越大越好。可访问标签信息、probe泛化与类别相对分离都比仅优化谱宽更直接。

**与V1的启示对照**：

| 维度 | TokenFormer V1 | TokenFormer V2 |
|---|---|---|
| 主要矛盾 | 静态与行为统一交互中的SCP | 全分辨率历史与密集交互成本 |
| 直接交互 | 浅层全因果、深层缩窗 | 组内双向、深层合并扩大邻域 |
| 静态信息 | 浅层融合后深层限制回看 | NS贯穿local groups并跨组fusion |
| 全局路径 | 浅层全局attention | 紧凑G/O Global Sync |
| 最终预测 | 选定位置动作预测 | O直接cross-attend全部编码token |
| 训练目标 | 原V1不同范式损失口径有待核实 | 本文明确BCE响应预测 |

该表基于两篇当前已读取源码的架构描述，不将不同数据集、规模或线上GMV结果直接当作可比较指标。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者承认的边界**：Full resolution限定为retained events；bounded group size是线性局部attention的条件。原文未设独立limitations章节，也未系统列出失败场景。固定历史加倍并未带来V2 AUC增长，属于实验事实而非作者明确归因的局限。

**阅读者判断一：复杂度必须连同组数调度理解**。

```math
 C_{\rm local}^{(\ell)}=O\left(d\sum_{i=1}^{b_\ell}
 [n_{S,i}^{(\ell)}+(n_N+n_G)/b_\ell]^2\right)
 \le O(dm_\ell N_{\rm tot}),
```

```math
 C_{\rm balanced}^{(\ell)}=O(dN_{\rm tot}^2/b_\ell).
```

$n_{S,i}^{(\ell)}$是组内有效事件数，$m_\ell$是包含上下文的最大组大小，$N_{\rm tot}=n_S+n_N+n_G$是总局部token数。只有$m_\ell$随历史长度保持有界时，上界对$N_{\rm tot}$线性；若固定16/8/4组不断延长历史，组大小会增长，仍含二次项。merge扩大局部范围也会提高单层成本。

NS Fusion额外$O(n_N^2d)$，Global Sync $O(d(n_G+n_O)^2)$，readout $O(dn_O(N_{\rm tot}+n_O))$；projections/FFN在固定宽度下对token数线性。建议公开随长度变化的组数和G/NS分配，验证同时保持局部跨度与通信带宽的扩展策略，而不是把有限区间实测5.3倍直接称为严格线性。

**阅读者判断二：全局紧凑通信仍可能形成信息瓶颈**。虽然最终readout能读每个事件，但远处事件之间在编码阶段主要通过NS/G传递，不能等同于完整dense attention的全部交互表达力。建议构造需要远距离事件组合或跨域联合证据的任务，改变relay数量与group schedule，并测试可学习/自适应分组与固定连续分组。

**阅读者判断三：应补足最关键的因果消融**。固定其他模块，对比最终readout读全部S、只读G、读池化S、随机稀疏S；再做等GFLOPs/等参数配置，以直接验证full-resolution access的净价值。对0.02–0.12pp消融需多seed或bootstrap区间，避免把微小差异视作确定贡献。

**阅读者判断四：统计与测量口径仍不完全**。线上作者宣称显著但未给检验细节；公开inference为batch摊销而非tail latency；工业GFLOPs的forward/backward口径需对齐。建议报告p50/p95/p99延迟、QPS、memory、相同batch/hardware的吞吐，以及在线置信区间和实验时长。不能从offine forward cost直接推出serving收益。

**阅读者判断五：更长历史不保证更好**。V2 1536→3072时AUC微降；可能涉及噪声、截断分布、组跨度或训练不足，但原文没有定因。建议独立改变每域预算、近期/旧历史分支深度、domain-dependent grouping，测长尾用户、稀有转化与不活跃域的精度/成本曲线。

**阅读者判断六：复现还需更多底层实现信息**。attention-output gate、各FFN宽度、空组kernel处理、variable-length batching、工业分支布局和线上读出配置未完全公开。623.5M embedding与11M dense的口径也说明dense规模匹配不等于训练存储/通信开销完全相等。

**可迁移实验起点**：在已有候选感知统一推荐中，保留behavior tokens，先测local groups+NS/G/O与最终全历史readout，再分别加入fusion、sync和merging；从本文16/8/4、64NS、32G、4O、192维开始仅是复现基线，业务最优配置须按实际历史长度和延迟预算重调。线上宜用同features、样本流和预算对照，避免与辅助特征简化收益混淆。

**总结**：V2不是靠把历史压得更小来省算力，而是保留事件、限制交互、压缩通信，再让候选直接读取全部编码证据。TAAC结果显示这能在高精度下明显优于较重baseline的成本；工业结果确认精度与业务收益，但不足以支持所有场景下同时达到最低成本与最优预测，也不证明所有细节信息被无损保留。
