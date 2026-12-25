# MixFormer: Co-Scaling Up Dense and Sequence in Industrial Recommenders

> **Authors**: Xu Huang, Hao Zhang, Zhifang Fan, Yunwen Huang, Zhuoxing Wei, Zheng Chai, Jinan Ni, Yuchao Zheng, Qiwei Chen。
> **Affiliation**: ByteDance Inc.（字节跳动，上海、北京、杭州）；前四位作者在源码中标记共同贡献。
> **Venue**: KDD 2026；arXiv v2 摘要页明确标注 Accepted by KDD 2026，源码提供会议与 ACM DOI 信息，但本笔记未另行核查正式论文集上线状态。
> **Links**: [arXiv v2](https://arxiv.org/abs/2602.14110v2) | [ACM DOI（源码提供）](https://doi.org/10.1145/3770855.3818447)。原文未提供 MixFormer 代码链接。
> **发表日期依据**: 文件名按 arXiv 首次提交日期 2026-02-15；阅读版本为 v2，修订日期 2026-07-02。源码列出的 KDD 会议日期为 2026-08-09 至 2026-08-13，不据此改用会议月份命名。
> **正文来源**: `https://arxiv.org/src/2602.14110v2`；缓存根目录 `/data/workspace/arxiv_papers/src/2602.14110v2/unpacked/`，主文件为 `samples/sample-sigconf.tex`，已完整读取其引用的 `sections/0-abstract.tex`、`1-intro.tex`、`2-related.tex`、`3-method.tex`、`4-experiments.tex`、`5-conclusion.tex`、`appendix.tex`。附录仅有 `\appendix`，没有额外正文。未发生正文 PDF 降级。
> **图片来源**: [同版本 arXiv HTML](https://arxiv.org/html/2602.14110v2)。页面通过 `<object data="…svg">` 而非 `<img src>` 嵌入图片；下文 URL 均从实际 data 属性解析并下载核实，没有猜测文件名。消融和时延的图内数字另从源码随附的图表 PDF 核对。
> **完整性**: 正文、主要实验、全部六幅图的图注及实际存在的附录均已覆盖，图片链接可用。Scaling 曲线没有逐点数值表，本笔记不把视觉估读值当精确结果。原文未报告完整 loss、数据划分和部分训练细节；这些是论文披露不足，而非正文获取失败。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：工业推荐通常先用序列模型压缩用户历史，再用特征交互模型处理用户、候选物品和上下文。两块各自扩容，会竞争同一计算预算：固定历史长度时，增加 dense 交互容量收益较好；延长历史时，序列模块又更占优势。

**Method（方法）**：MixFormer 把“特征交互形成 query → query 聚合历史 → 融合结果”反复放进同一个骨干，而不是只在末端连接两个独立模型。它使用无参数 HeadMixing 代替 query self-attention，并以 per-head FFN 保持异构特征的表达能力。

**Deployment（部署）**：UI-MixFormer 阻断候选物品信息进入用户侧 heads，但允许用户信息进入物品侧，因此用户表示和部分历史聚合能在同一请求的多个候选之间复用。

**Results（效果）**：抖音工业数据上，medium 模型在约 1.2B dense 参数下超过 STCA→RankMixer，FLOPs 从 6,736 降到 3,503 GFLOPs/batch；UI 版进一步降至 2,242。抖音及抖音极速版线上停留时长分别提升 0.2799% 和 0.4105%，参照部署中的 STCA→RankMixer。

**阅读定位**：这是多任务推荐排序/行为预测架构，不是生成物品 ID 的生成式召回。所谓 decoder-only 主要是结构类比，不意味着输出采用自回归生成。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入分两条：非序列侧为用户、物品、上下文特征，序列侧为按时间排序的历史行为。非序列 embedding 拼接后切成 $N$ 个 heads，每个 head 宽度为 $D$；历史行为作为 cross-attention 的信息源。

骨干重复 $L$ 次 Query Mixer、Cross Attention 和 Output Fusion。上一层已包含序列信息的输出会进入下一层 Query Mixer，因而下一层的 query 不再只是原始物品或用户 embedding。最终连接多个任务网络；具体任务头的结构和输出维度原文未详细报告。

![Figure 1：MixFormer 整体架构与三个核心模块](https://arxiv.org/html/2602.14110v2/framework_v2.svg)

Figure 1 对应源码 `framework_v2.pdf`。右侧展开显示：Query Mixer 交换 heads 内的子块，cross-attention 利用这些高阶 query 读取历史，Output Fusion 再独立变换各 head。

“统一参数化”应准确理解为：Query Mixer 和 Output Fusion 的 per-head FFN 同时处理非序列及聚合后的序列信息，消除了两个独立大骨干的硬边界。**并不是所有模块、层或 heads 共用一套权重**；各 head FFN、各层序列 FFN 仍有独立参数。

### 2.2 Core Modules (核心模块详解)

**模块一：Feature Embedding and Splitting（特征嵌入与切分）**

功能是把高维异构非序列特征转换为数量固定的 heads，避免“一字段一个 token”带来的 token 数量膨胀。

```math
\mathbf e_{\mathrm{ns}}=[\mathbf e_1;\ldots;\mathbf e_M]
\in\mathbb R^{D_{\mathrm{ns}}},\qquad
D_{\mathrm{ns}}=\sum_{m=1}^M d_m,
\qquad d=D_{\mathrm{ns}}/N.
```

```math
\mathbf x_j=\mathbf W_j\,
\mathbf e_{\mathrm{ns}}[d(j-1):dj],
\quad \mathbf W_j\in\mathbb R^{D\times d},
\quad j=1,\ldots,N.
```

$M$ 是非序列字段数，$\mathbf e_m$ 是第 $m$ 个字段的 embedding，$d_m$ 为其维度，分号表示拼接；$D_{\mathrm{ns}}$ 是拼接总宽度，$d$ 是切分块宽度；$N$ 是 heads 数，$D$ 是投影后的每 head 宽度，$\mathbf W_j$ 为第 $j$ 块独立投影矩阵。

输出可视为 $\mathbf X\in\mathbb R^{N\times D}$，或展平为 $ND$ 维向量。不同 heads 是拼接向量的连续切片，**不必一一对应人工语义字段**，也不能默认每个 head 都是独立兴趣类别。

历史输入为 $\mathbf S=[\mathbf s_1,\ldots,\mathbf s_T]$。$T$ 是历史长度；每个 $\mathbf s_t$ 由行为物品 ID、行为类型、时间戳及 side information 的 embedding 拼接形成。原文未完整交代原始行为 embedding 如何对齐到后文残差所需的 $ND$ 维。

直觉理解：先把大量字段装进固定数量的“信息槽”，后续计算规模主要由 $N,D,L$ 控制，而不是随字段数直接变成很长的 token 序列。

**模块二：Query Mixer（高阶 query 构造）**

功能是让不同非序列 heads 交换信息，构造用于读取行为历史的高阶 query。输入和输出均为 $N\times D$。

```math
\mathbf P=\operatorname{HeadMixing}
 (\operatorname{Norm}(\mathbf X))+\mathbf X,
\qquad
\mathbf q_i=\operatorname{SwiGLUFFN}_i
 (\operatorname{Norm}(\mathbf p_i))+\mathbf p_i.
```

$\mathbf p_i$ 是 $\mathbf P$ 的第 $i$ 个 head，$\mathbf q_i\in\mathbb R^D$ 为对应 query；$\operatorname{Norm}$ 是归一化，正文实现使用 pre-RMSNorm；$\operatorname{SwiGLUFFN}_i$ 是 head 专属的 SwiGLU 前馈网络，加法是残差连接。原文没有给出 FFN 中间扩张维度，不能补写为已报告配置。

HeadMixing 的实际操作是：将 $N\times D$ reshape 为 $N\times N\times(D/N)$，交换前两维，再还原为 $N\times D$。因此每个新 head 都接收来自多个旧 heads 的部分通道。这个重排本身没有可学习参数，也不计算成对注意力分数。

直觉理解：不是先学习“哪个字段和哪个字段相似”，而是直接交换子块，再让每个 head 的 FFN 学会如何组合收到的信息。作者认为这比异构字段间的内积相似度注意力更适合推荐，Figure 3 中换成 self-attention 没有产生可观察收益。

“零成本”是作者强调其无参数、低算术开销的表达；实际实现仍可能有 reshape、transpose 和内存搬运成本，不能理解成端到端毫无耗时。

**模块三：Cross Attention（特征条件化的历史聚合）**

功能是用高阶 query 查找与当前推荐判断有关的用户行为。输入为 $N$ 个 $D$ 维 queries 与长度为 $T$ 的历史序列，输出为 $N\times D$。

```math
\mathbf h_t^{(l)}=
\operatorname{SwiGLUFFN}^{(l)}(\operatorname{Norm}(\mathbf s_t))
+\mathbf s_t\in\mathbb R^{ND},
\qquad
\mathbf h_t^i=\mathbf h_t^{(l)}[iD:(i+1)D].
```

```math
\mathbf k_t^i=\mathbf W_k^i\mathbf h_t^i,
\qquad \mathbf v_t^i=\mathbf W_v^i\mathbf h_t^i,
\qquad \mathbf W_k^i,\mathbf W_v^i\in\mathbb R^{D\times D}.
```

为明确原文 softmax 的归一化维度，可等价展开为：

```math
\alpha_{it}=
\frac{\exp(\mathbf q_i^{\mathsf T}\mathbf k_t^i/\sqrt D)}
{\sum_{u=1}^T\exp(\mathbf q_i^{\mathsf T}\mathbf k_u^i/\sqrt D)},
\qquad
\mathbf z_i=\sum_{t=1}^T\alpha_{it}\mathbf v_t^i+\mathbf q_i.
```

$l$ 是骨干层编号；$\mathbf h_t^{(l)}$ 为该层行为变换，$\mathbf h_t^i$ 为第 $i$ 个 head 的 $D$ 维切片；$\mathbf k_t^i,\mathbf v_t^i$ 分别是 key 和 value；$\alpha_{it}$ 为第 $i$ 个 query 对行为 $t$ 的权重；$u$ 是归一化求和下标；$\sqrt D$ 缩放内积；$\mathbf z_i$ 是保留 query 残差的聚合表示。切片公式采用零基下标，与正文部分一基 head 编号写法不同，复现时需统一。

每层有独立序列 SwiGLU FFN，允许不同深度学习不同的行为变换；原文公式写的是对 $\mathbf s_t$ 进行该层独立变换，**未明确写成以 $\mathbf h_t^{(l-1)}$ 为输入递推更新历史序列**。后者不能作为确定的原文机制。

直觉理解：每个 query head 已有用户、物品、上下文的交互语义，因而“找哪段历史”不是只由候选物品 ID 决定。浅层读到的行为信息又能改变后续 query，使特征交互和历史检索持续相互影响。

阅读者复杂度分析：固定 $N,D,L$ 时，attention 聚合项随 $T$ 线性增长，约为 $O(NTD)$，不需要历史位置之间的全量 $T^2$ self-attention；但序列 FFN、K/V 投影也有不可忽略的随长度增长的成本。原文中关于单 query 注意力重排的效率推导被注释掉，不计为 v2 正式报告的方法。

**模块四：Output Fusion（输出融合）**

```math
\mathbf o_i=\operatorname{SwiGLUFFN}_i
(\operatorname{Norm}(\mathbf z_i))+\mathbf z_i.
```

$\mathbf z_i$ 已结合该 head 的非序列 query 与历史聚合结果；$\mathbf o_i\in\mathbb R^D$ 为 head 专属 FFN 融合后的表示，所有 $\mathbf o_i$ 构成下一层输入。这里的 FFN 与 Query Mixer 中 FFN 所属模块不同，不应因符号相同就认定共享权重。

直觉理解：不同信息槽适合不同非线性变换，独立 FFN 避免所有 heads 被强迫使用同一融合规则。消融中改成共享 FFN 的损失最大。

**模块五：UI-MixFormer（用户物品解耦与请求级复用）**

![Figure 2：用户侧可复用、物品侧逐候选计算的解耦架构](https://arxiv.org/html/2602.14110v2/framework_ug_v2.svg)

Figure 2 中绿色是同请求可共享的用户侧计算，红色是候选物品专属计算。非序列特征先按 user-side / item-side 拆分，分别产生 $N_U$、$N_G$ 个 heads，总数仍为 $N$：

```math
N_G=\left\lfloor\frac{D_{\mathrm{ns}}^G N}{D_{\mathrm{ns}}}\right\rfloor,
\qquad N_U=N-N_G.
```

$D_{\mathrm{ns}}^G$ 是物品侧 embedding 总宽度，$N_G$ 为物品侧 heads 数，$N_U$ 为用户侧 heads 数，$\lfloor\cdot\rfloor$ 表示向下取整。实际实验使用 $N_U:N_G=1:1$。

HeadMixing 若不加限制，会把物品信息混入用户表示，导致用户侧不能跨候选复用。作者对重排后的结果加固定 mask：

```math
\mathcal M[i,j]=
\begin{cases}
0,&i<N_U\ \text{且}\ j\ge N_U D/N,\\
1,&\text{其他情况},
\end{cases}
\qquad
\operatorname{HeadMixing}_{\mathrm{decouple}}(\cdot)=
\mathcal M\odot\operatorname{HeadMixing}(\cdot).
```

$\mathcal M\in\mathbb R^{N\times D}$，$i$ 是输出 head 下标，$j$ 是通道下标，$\odot$ 表示逐元素相乘。用户 heads 中来自物品侧的通道清零，而物品 heads 仍可接收用户信息，形成 **user→item 单向信息流**。

直觉理解：同一用户请求里数百个候选共享用户和历史，先算一次不依赖候选的部分，再为每个候选做剩余计算。它不是完全独立的双塔召回模型，因为物品側依然能和用户表示交互。

阅读者抽象：若 $C$ 为候选数，$F_U$、$F_I$ 分别为可共享和逐候选计算量，未共享约为 $C(F_U+F_I)$，共享后约为 $F_U+CF_I$。这不是原文给出的 FLOPs 公式，只用于解释候选越多、复用越有价值。上下文特征也必须按是否依赖候选正确归类，否则会破坏共享结果的语义一致性。

### 2.3 Training Strategy (训练策略)

**Loss Function**：原文未给出明确的总损失公式、任务权重、任务标签定义和 loss 类型。虽然作者将评估问题表述为二分类 CTR，表 1 实际报告 Finish、Skip 两个任务，不能未经核实就写成“两个 BCE 的加权和”。

**优化对象**：学习特征 embedding、各 head 投影、各层 FFN、K/V 投影及任务头；HeadMixing 和 UI 固定 mask 无可学习参数。该说明来自模块公式，不代表原文完整披露了训练目标。

**训练技巧**：数百张 GPU 的混合分布式训练；sparse 参数异步更新，dense 参数同步更新；dense 使用 RMSProp，学习率 0.01；sparse 使用 Adagrad；batch size 为 1,500。对比模型保持优化器超参数一致。

**配置**：small 为 $N=16,L=4,D=386$；medium 为 $N=16,L=4,D=768$，均按原文照录。small 的 $386$ 不能被 $16$ 整除，与 HeadMixing 的 $D/N$ reshape 要求存在表面冲突，可能是笔误或存在未披露的 padding/实际宽度，**[待确认]，不能擅自改成 384**。

原文未报告 learning rate schedule、训练轮次、预训练、数据增强、负采样、正负样本重加权、FFN 扩张比及完整硬件配置。历史含 timestamp，但没有足够信息判断是否另有位置编码或时间编码机制。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：抖音推荐系统连续两周的工业数据，包含 trillions 量级用户物品交互，每条样本超过 300 个特征。原文没有给出精确样本量、用户数、物品数、训练验证测试切分、截断与过滤规则；数据不是公开可直接复现的 benchmark。

**指标**：AUC 和 UAUC 越高越好。AUC 衡量整体排序区分度，UAUC 反映用户层面的排序表现；原文未具体说明 UAUC 的用户权重及过滤无正负样本用户的规则。效率报告 dense 参数量和 GFLOPs/batch；参数量不包含庞大的 sparse embedding。

**主要 Baselines**：TA→DLRM 是基础参照；堆叠类包含 TA/STCA 与 DCNv2、DHEN、Wukong、RankMixer 的组合；并行类包含 STCA⊕RankMixer 与 OneTrans。箭头表示序列表示输入交互模型，⊕表示两个独立分支输出拼接。

表 1 使用历史长度 512，表注写 $L=512$，与正文以 $L$ 表示层数的符号冲突，本笔记统一以 $T=512$ 表示历史长度。除 UI-MixFormer 外，各方法 FLOPs 不启用 request-level batching，因此 UI 版是“架构加复用”的部署结果，不能当作纯架构同条件 FLOPs 对比。

### 3.2 Main Results (主实验结果)

**Table 1：离线精度与效率**

以下完整保留主要表格。基准行为绝对 AUC/UAUC，其余精度列均为原文的百分比增益写法。

| 模型 | Finish AUC | Finish UAUC | Skip AUC | Skip UAUC | Dense 参数 M | GFLOPs/batch |
|---|---:|---:|---:|---:|---:|---:|
| TA→DLRM | 0.8554 | 0.8270 | 0.8124 | 0.7294 | 9 | 52 |
| TA→DCNv2 | +0.13% | +0.13% | +0.15% | +0.26% | 22 | 170 |
| TA→DHEN | +0.18% | +0.26% | +0.36% | +0.52% | 22 | 158 |
| TA→Wukong | +0.29% | +0.29% | +0.49% | +0.65% | 122 | 442 |
| STCA→DCNv2 | +0.89% | +0.91% | +1.05% | +1.65% | 145 | 4,560 |
| TA→RankMixer | +0.95% | +1.22% | +1.25% | +1.82% | 1,118 | 2,180 |
| STCA→RankMixer | +1.12% | +1.40% | +1.43% | +2.14% | 1,255 | 6,736 |
| OneTrans | +1.05% | +1.31% | +1.30% | +1.95% | 316 | 23,371 |
| STCA⊕RankMixer | +1.11% | +1.38% | +1.42% | +2.11% | 1,255 | 6,736 |
| MixFormer-small | +1.01% | 未报告 | +1.18% | 未报告 | 282 | 733 |
| MixFormer-medium | **+1.28%** | **+1.60%** | **+1.60%** | **+2.46%** | 1,226 | 3,503 |
| UI-MixFormer-medium | **+1.28%** | **+1.60%** | **+1.60%** | **+2.46%** | 1,226 | 2,242 |

**百分比口径提醒**：原文没有给出从绝对 AUC 到“+x%”的明确换算公式。因此不把这些值反算成精确绝对 AUC，也不将其自动解释成 AUC 百分点。medium 对最强 STCA→RankMixer 的四项报告增益分别多 0.16、0.20、0.17、0.32 个百分点，指的是**表内增益列的差**，不是绝对 AUC 的百分点变化。

medium 和最强 baseline 的 dense 参数接近，但精度更高、计算更少。按表值自行计算，$(6736-3503)/6736\times100\%=48.0\%$，即 medium 的 FLOPs 较 baseline 减少约 48.0%。UI 版相对普通 medium 减少 $(3503-2242)/3503\times100\%=36.0\%$；相对 baseline 总共减少约 66.7%，后一个结果包含启用请求级共享的因素。

small 在仅 282M dense 参数、733 GFLOPs 下已接近较大的组合模型，但 UAUC 因平台问题未报告，不应外推其用户层面排序效果。普通 medium 和 UI-medium 的四项精度在表格精度下完全一致，不足以证明两种架构逐样本或所有场景的输出严格等价。

**Figure 4：Dense scaling**

![Figure 4：固定历史长度 512 时，计算预算与 AUC 增益的关系](https://arxiv.org/html/2602.14110v2/scaling_flops_auc.svg)

作者比较固定 TA、扩展 RankMixer；固定 DCNv2、扩展 STCA；STCA 与 RankMixer 的 1:1 FLOPs 组合；以及 MixFormer。固定历史长度时，扩展非序列交互的边际收益高于只扩展序列模型。MixFormer 的曲线起点更高，斜率具有竞争力，在测试计算预算内整体领先。

这支持“统一骨干改善计算到效果的转换效率”，但作者没有提供拟合 scaling law 的指数、误差范围或外推验证，不能表述为已经证明普适幂律。

**Figure 5：Sequence scaling**

![Figure 5：历史长度从 512 扩展至 10,000 的收益](https://arxiv.org/html/2602.14110v2/scaling_length_auc.svg)

历史长度取 512、2,048、8,192、10,000。作者固定模型容量，并选择在长度 512 时 FLOPs 相近的配置。延长历史后，STCA 比以 dense 交互为主的 TA+RankMixer 获益更明显；MixFormer 保有类似 STCA 的序列扩展斜率。

关键结论是两类分离模型的优势方向不同，而 MixFormer 在两个扩展方向都保持较好表现。不过，这是两个一维扩展实验，并非完整枚举 $T$、模型容量、固定成本下的二维联合最优面；长度增加后各模型 FLOPs 也未必仍相等。

**Figure 6：线上服务时延**

![Figure 6：不同候选规模下普通和 UI-MixFormer 的时延及加速](https://arxiv.org/html/2602.14110v2/latency_speedup.svg)

图中候选数横轴覆盖约 400 至 650；标注的普通模型时延为 35.3、45.7、55.9、74.2 ms，UI 版为 24.7、31.0、37.3、49.0 ms，加速标注为 30.0%、32.2%、33.3%、34.0%。原文描述为超过 30% 的 serving speedup；图内最小标注为 30.0%，需保留这一边界。

图中百分比与 $(\text{普通时延}-\text{UI 时延})/\text{普通时延}$ 口径相符，即时延下降比例，不宜与吞吐量增加百分比混为一谈。原文未说明这些时延属于平均值、P95 还是 P99，也未给出线上硬件及测量方差。

**Table 2：两周线上 A/B**

参照为线上部署的超过 1B 参数的 STCA→RankMixer。以下总体提升均为原文报告百分比：

| App | Active Day | Duration | Like | Finish | Comment |
|---|---:|---:|---:|---:|---:|
| 抖音 | +0.0415% | +0.2799% | +0.1766% | +0.3897% | +0.7035% |
| 抖音极速版 | +0.0252% | +0.4105% | +0.2125% | +0.2924% | +1.9097% |

Active Days 为实验期间人均活跃天数，不等同于直接报告 DAU 增长；Duration 是应用内累计停留时长；Finish/Like/Comment 分别为完整播放、点赞、评论行为。

低活跃用户的收益尤其值得关注：抖音低活跃人群 Active Day +0.2263%、Comment +1.2483%；极速版低活跃人群 Active Day +0.2543%、Duration +0.6044%、Like +3.0565%、Finish +0.6157%、Comment +2.6452%。中高活跃分组也报告正收益，但用户活跃分组的具体阈值未披露。

作者称所有提升统计显著，且观察期内尚未收敛；原文未提供流量比例、样本量、置信区间、p-value 或显著性检验方案。“尚未收敛”是作者对当时两周实验的描述，不是未来收益持续增加的保证。

### 3.3 Ablation Study (消融实验)

![Figure 3：相对 MixFormer-small 的模块消融](https://arxiv.org/html/2602.14110v2/ablation.svg)

| 改动 | Figure 3 标注的 AUC Gain 差值 |
|---|---:|
| Query Mixer 去掉 HeadMixing | -0.03 |
| HeadMixing 替换为 Self-Attention | +0.00 |
| Query Mixer 去掉 per-head FFN | -0.04 |
| Cross Attention 的 per-layer FFN 改为各层共享 FFN | -0.03 |
| Output Fusion 的 per-head FFN 改为 heads 共享 FFN | -0.06 |
| pre-RMSNorm 改为 post-LayerNorm | -0.01 |

数值来自源码随附 `ablation.pdf` 的文字标签。图使用旧命名 TM（TokenMixing），正文写 HM（HeadMixing），对应的是同一重排模块。图横轴只写 AUC Gain，没有明确给出单位，故不自行将 -0.06 解释为绝对 AUC 减少 0.06 或相对下降 6%。

最大退化来自 Output Fusion 取消 head 专属 FFN，其次是 Query Mixer 取消 FFN。说明“让不同特征槽保有独立非线性变换”比单纯换一个 attention 模块更重要。去掉 HeadMixing 和层专属历史 FFN 都有损失，支持跨 head 交换和不同深度行为变换的价值。

self-attention 没有带来图中可见收益，支持在此设置使用廉价 HeadMixing，但没有证明所有异构推荐任务中的 self-attention 都无效。最后一项同时改变归一化位置和类型，不能将损失完全归因于 pre/post 位置本身。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把 query 建模视为序列建模的一部分。** 不再先独立压缩历史再交给交互模型，而是在每层用更高阶的特征 query 重新读历史。对推荐精排而言，这是比单纯延长历史更具有可迁移性的设计思路。

**统一不等于用标准 self-attention 替代一切。** HeadMixing 负责跨槽交流，per-head FFN 负责异构变换，cross-attention 负责与历史对齐。不同机制各司其职，消融和 FLOPs 都说明这是面向推荐负载的定制，而非机械搬运 LLM decoder。

**结构设计和服务复用一起考虑。** UI-MixFormer 不是事后缓存任意中间结果，而是通过单向 mask 明确保证用户表示不依赖候选，为请求级共享创造条件。它保留 item-side 对 user-side 的利用，避免完全双塔造成交互能力损失。

**实验覆盖效率与业务。** 约 1.2B dense 参数、最长 10,000 行为、两款 App A/B 及服务时延，给出了较完整的工业落地证据。最强 baseline 同样超过 1B 参数，收益不只是“模型更大”。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的局限**：原文没有独立 limitations 章节，也没有系统讨论架构失败情形。作者主要强调分离式模型的 co-scaling 取舍和原始统一模型无法直接充分复用用户侧计算；后者由 UI 变体处理。

**阅读者推断：Co-scaling 证据仍偏经验。** 当前是固定长度扩容量、固定容量延长历史的两组实验。可补充完整容量×长度二维网格，在固定训练 FLOPs 和固定线上 P99 时延约束下比较 Pareto frontier，并给出拟合参数和不确定性，检验“消除参数分配困境”能否推广到更大预算。

**阅读者推断：可复现性不足。** 工业数据不公开，loss、split、UAUC 聚合规则、FFN 宽度及小模型维度冲突都未充分披露。可提供公开数据上的可运行配置，并说明 $D=386$ 与 reshape 的兼容方式；否则复现中连 shape 都存在歧义。

**阅读者推断：顺序与时间建模能力需要单独验证。** 明确报告的是历史行为含 timestamp 和 query 对历史的加权聚合，没有历史 token 间的显式全 self-attention。可做打乱历史顺序、移除时间特征、长短期行为分组、热点漂移测试，判断效果来自长历史内容覆盖还是严格时序依赖。

**阅读者推断：解耦收益与限制需要更细拆解。** UI 版结果与原始版按表格精度一致，但单向 mask 限制了候选信息反向影响用户 heads。可比较 user/item head 比例、mask 范围及少量候选条件化用户分支，在不同候选数下联合评估精度、时延、显存和 P99。

**阅读者推断：公平比较可进一步加强。** UI 版单独启用 RLB，且各模型参数/FLOPs 不完全匹配。可以给 STCA、RankMixer 和 OneTrans 尽可能同等的请求级优化，并做同参数、同 FLOPs、同延迟三种对齐；避免把架构优势、共享优势和 kernel 优化优势混在一起。

**阅读者推断：统计证据应更透明。** 线上小幅活跃天数收益可能有业务价值，但缺少置信区间、随机化单位和长期保持性。建议报告长期留存、分用户人群指标、置信区间及资源成本，区分短期停留时长收益和可持续用户价值。

**一句话总结**：MixFormer 最值得借鉴的是“在同一层里让高阶 query、历史聚合和特征融合反复互相促进”，再通过 user→item 单向信息流把统一表达和请求级复用兼容起来；实验支持其在所测试工业场景的准确率与效率优势，但尚不足以证明普适 scaling law。
