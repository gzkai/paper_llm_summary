# Hiformer: Heterogeneous Feature Interactions Learning with Transformers for Recommender Systems

> **Authors**: Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong, Ed H. Chi
> **Affiliation**: Google DeepMind（谷歌 DeepMind）与 Google Inc（谷歌）；第一作者 Huan Gui 属于 Google DeepMind。
> **Venue**: arXiv preprint，2023。本次读取的 arXiv 页面未提供正式发表信息；源码中的 ACM 样式和占位 DOI 不作为发表依据。
> **Links**: [arXiv](https://arxiv.org/abs/2311.05884v1) | [PDF](https://arxiv.org/pdf/2311.05884v1)
> **发表日期依据**: arXiv 首次提交日期 2023-11-10；文件名采用 2311。元数据当前列出的版本为 v1。
> **正文来源**: `/data/workspace/arxiv_papers/src/2311.05884/0-ciformer.tex` 及其引用的 `1-introduction.tex`、`3-problem-definiton.tex`、`4-model.tex`、`5-experiment.tex`、`2-related.tex`、`6-conclusion.tex`、`7-appendix.tex`，来自 arXiv v1 源码归档。未降级到 PDF。
> **图片来源**: https://arxiv.org/html/2311.05884v1 。仅用 HTML 提取真实图片链接、图号与图注，不作为正文来源；Figure 4(c) 已额外视觉核对。
> **完整性**: 主文件与全部引用章节完整读取；附录文件只有 `\appendix` 声明，没有附录正文。图片链接可用。原文未提供公开代码链接、精确样本数及完整优化器配置；若干公式索引与效率数字存在不一致，详见后文，未默默沿用错误。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：本文研究推荐系统排序模型中的特征交互，不是用户历史序列建模，也不是生成式推荐。不同字段的 embedding 承载不同语义，例如 App ID 与国家交互时需要地区信息，与时间交互时需要使用时段信息；对所有字段共享 QKV 投影，可能限制模型选择和对齐这些信息的能力。

**Method（方法）**：作者先提出 HeteroAtt，为不同字段分配独立 QKV、输出投影和 FFN，再提出 Hiformer，将逐字段投影扩展为对全部字段拼接表示的 Composite projection（复合投影）。低秩分解控制大矩阵成本，最后一层只保留任务 token 输出，削去无用的字段输出计算。

**Results（效果）**：在 Google Play 私有 App 排序日志上，低秩单层 Hiformer 的 AUC 为 0.7875，优于 DCN-v2 的 0.7857 和三层 Transformer 的 0.7838；相对剪枝后单层 Transformer 的推理延迟为 1.52 倍，接近 DCN 的 1.46 倍。在线 10 天 A/B 测试中，Hiformer 相对单层 Transformer 的 engagement 指标提升 2.66%，DCN 提升 2.20%；这些不是 Hiformer 相对 DCN 提升 2.66%。

**一句话抓重点**：Hiformer 不只是“给字段各配一套 Transformer 参数”，还让注意力之前的 QKV 就融合全量字段，因此浅层也能具有较强的交互能力。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入 `(user, app, context)` 特征 → 类别 embedding 与数值特征归一化/压缩 → 加入可学习 task token → HeteroAtt 或 Hiformer 交互层 → 读取 task token → MLP 预测 engagement 概率。

![Figure 1：输入、预处理、特征交互与输出四阶段框架](https://arxiv.org/html/2311.05884v1/Framework.png)

Figure 1 展示四个模块。Task token 是模型参数，类似 CLS token，不是用户 ID；每个任务可以有自己的任务 embedding 和预测头。本文给出多任务扩展方式，但不能据此认定主实验报告了多任务收益。

预处理后，将所有 token 堆叠为 $\mathbf E\in\mathbb R^{L\times d}$；批量实现为 $B\times L\times d$。其中 $B$ 为批量大小，$d$ 为 embedding/model 维度，$L$ 是 token 总数。

```math
L = |\mathcal C| + n^{\mathcal D} + t.
```

$|\mathcal C|$ 是类别字段数，$n^{\mathcal D}$ 是数值特征压缩后的 token 数，$t$ 是任务 token 数。原文前后混用 $T$ 与 $t$，此处统一为 $t$。实验有 31 个类别特征、30 个数值标量，但未报告 $n^{\mathcal D}$，因此不能把 $L$ 直接写成 62。

**三种交互层的结构区别**：普通 Transformer 为所有字段共享投影；HeteroAtt 为每个字段独立投影；Hiformer 对全字段拼接向量做复合投影，再 reshape 为多个 QKV token。

![Figure 4(a)：普通 Transformer](https://arxiv.org/html/2311.05884v1/Fiformer2.png)

![Figure 4(b)：使用字段独立参数的 HeteroAtt](https://arxiv.org/html/2311.05884v1/Hiformer2.png)

![Figure 4(c)：全量字段拼接、低秩复合 QKV 与异构 FFN 的 Hiformer](https://arxiv.org/html/2311.05884v1/Ciformer2.png)

Figure 4 使用一个任务 token 和两个字段 token 示意。Figure 4(c) 显示 Q、K、V 均可从全量拼接输入获得，包含残差及 Add & Norm；不能将 Hiformer 的任务 query 理解成必然只来自原始 task embedding。

### 2.2 Core Modules (核心模块详解)

**模块一：类别 embedding 与数值特征压缩**

**功能**：将稀疏、高基数类别特征变成低维表示，并减少大量数值字段对 token 长度的影响。

**输入与输出**：类别字段 $i$ 的 one-hot 向量 $\mathbf x_i^{\mathcal C}\in\{0,1\}^{V_i}$，输出 $\mathbf e_i\in\mathbb R^d$；数值字段先归一化，再拼接为长度 $|\mathcal D|$ 的向量，经 MLP 输出 $n^{\mathcal D}d$ 维，最后切分成 $n^{\mathcal D}$ 个 $d$ 维 token。

```math
\mathbf e_i=\mathbf x_i^{\mathcal C}\mathbf W_i^{\mathcal C},
\qquad \mathbf W_i^{\mathcal C}\in\mathbb R^{V_i\times d}.
```

```math
\mathbf z_{\mathcal D}
=f_{\mathcal D}\!\left(\operatorname{concat}
\left(\operatorname{normalize}(\{x_i^{\mathcal D}\})\right)\right),
\qquad
\mathbf e_i^{\mathcal D}=\operatorname{split}_i(\mathbf z_{\mathcal D},d).
```

$V_i$ 是第 $i$ 个类别字段词表大小，$\mathbf W_i^{\mathcal C}$ 是该字段 embedding 表；$f_{\mathcal D}$ 为数值特征映射 MLP，`split` 按每块 $d$ 维切分。原文提出把数值特征变换至相近的分布以保证稳定，但未明确给出生产归一化实现。

**直觉理解**：类别 ID 查表，数值特征先“统一量纲”，再压缩成少量 token。这样为交互层减少输入长度，但压缩本身也引入表达能力与成本的权衡。

**模块二：HeteroAtt，字段独立的注意力参数化**

**功能**：不再让所有字段共享同一语义投影，为字段交互提供 feature awareness（字段感知）与语义对齐。

对第 $h$ 个头：

```math
\mathbf q_i^h=\mathbf e_i\mathbf Q_i^h,\qquad
\mathbf k_j^h=\mathbf e_j\mathbf K_j^h,\qquad
\mathbf v_j^h=\mathbf e_j\mathbf V_j^h.
```

```math
s_{ij}^h=
\frac{\mathbf e_i\mathbf Q_i^h(\mathbf e_j\mathbf K_j^h)^T}{\sqrt{d_k}},
\qquad
\alpha_{ij}^h=
\frac{\exp(s_{ij}^h)}{\sum_{m=1}^{L}\exp(s_{im}^h)}.
```

$h\in\{1,\ldots,H\}$ 为注意力头索引；$i$ 是接收信息的字段/任务槽位，$j$ 是发送信息的槽位；$\mathbf Q_i^h,\mathbf K_j^h\in\mathbb R^{d\times d_k}$，$\mathbf V_j^h\in\mathbb R^{d\times d_v}$。$d_k$ 与 $d_v$ 分别为每头 key/query 和 value 维度，$\alpha_{ij}^h$ 为沿 $j$ 归一化的权重。

重写注意力分数，可以看到字段对依赖的双线性交互：

```math
s_{ij}^h=
\frac{\mathbf e_i\mathbf M_{ij}^h\mathbf e_j^T}{\sqrt{d_k}},
\qquad
\mathbf M_{ij}^h=\mathbf Q_i^h(\mathbf K_j^h)^T.
```

$\mathbf M_{ij}^h\in\mathbb R^{d\times d}$ 是由字段独立 Q/K 因式分解得到的交互矩阵，其秩不超过 $d_k$。通常 $\mathbf M_{ij}^h\ne\mathbf M_{ji}^h$，因此交互可以不对称。

**重要边界**：并不是为每个 $(i,j)$ 都自由学习一个互不相关的满秩矩阵。共享的 $\mathbf Q_i^h$ 与 $\mathbf K_j^h$ 仍将不同字段对耦合；这是比共享 QK 更灵活、又比完全独立字段对参数更节制的表达。

聚合输出为：

```math
\mathbf o_i=
\operatorname{concat}_{h=1}^{H}
\left(\sum_{j=1}^{L}\alpha_{ij}^h\mathbf e_j\mathbf V_j^h\right)\mathbf O_i,
\qquad
\mathbf O_i\in\mathbb R^{Hd_v\times d}.
```

输出仍为 $d$ 维。原文该式在求和外写了 $\mathbf O_j$，但 $j$ 已是被求和掉的索引；这里按输出槽位统一为 $\mathbf O_i$，属于明确的索引修正。

随后使用字段独立 FFN：

```math
\operatorname{FFN}_i(\mathbf o_i)=
\operatorname{GELU}(\mathbf o_i\mathbf W_1^i+\mathbf b_1^i)
\mathbf W_2^i+\mathbf b_2^i.
```

$\mathbf W_1^i\in\mathbb R^{d\times d_f}$、$\mathbf W_2^i\in\mathbb R^{d_f\times d}$，偏置 $\mathbf b_1^i\in\mathbb R^{d_f}$、$\mathbf b_2^i\in\mathbb R^d$；$d_f$ 是 FFN 隐层维度，实验取 $4d$。GELU 为非线性激活。

**直觉理解**：App ID、国家、时间各自经过适合自身语义的投影，注意力再比较这些对齐后的表示，而不是对所有字段强制使用同一“翻译器”。原文认为参数数目随 $L$ 增大，而同维度下算子和理论 FLOPs 与普通注意力基本相同；这不等于实际运行延迟必然完全相同。

![Figure 2(a)：普通 Transformer 注意力模式](https://arxiv.org/html/2311.05884v1/AttentionPatternFiformer.png)

![Figure 2(b)：HeteroAtt 注意力模式](https://arxiv.org/html/2311.05884v1/AttentionPatternHiformer.png)

作者观察普通注意力较稀疏且对角线强，异构注意力较稠密。它支持设计直觉，但注意力稠密并不单独构成有效交互或因果解释的证明。

**模块三：Hiformer 的 Composite QKV projection**

**功能**：使注意力输入不再局限于单个字段投影，而是预先融合多个字段，形成复合表示。

将输入按固定字段顺序拼接：

```math
\mathbf e_{\mathrm{flat}}=
\operatorname{concat}(\mathbf e_1,\ldots,\mathbf e_L)
\in\mathbb R^{Ld}.
```

```math
[\hat{\mathbf q}_1^h,\ldots,\hat{\mathbf q}_L^h]
=\mathbf e_{\mathrm{flat}}\hat{\mathbf Q}^h,
\qquad \hat{\mathbf Q}^h\in\mathbb R^{Ld\times Ld_k},
```

```math
[\hat{\mathbf k}_1^h,\ldots,\hat{\mathbf k}_L^h]
=\mathbf e_{\mathrm{flat}}\hat{\mathbf K}^h,
\qquad \hat{\mathbf K}^h\in\mathbb R^{Ld\times Ld_k},
```

```math
[\hat{\mathbf v}_1^h,\ldots,\hat{\mathbf v}_L^h]
=\mathbf e_{\mathrm{flat}}\hat{\mathbf V}^h,
\qquad \hat{\mathbf V}^h\in\mathbb R^{Ld\times Ld_v}.
```

$\hat{\mathbf Q}^h,\hat{\mathbf K}^h,\hat{\mathbf V}^h$ 为复合投影矩阵，输出分别 reshape 为 $L\times d_k$、$L\times d_k$、$L\times d_v$。每个输出槽位可依赖全部输入字段。

把复合投影按输入和输出槽位分块，便于理解：

```math
\hat{\mathbf k}_j^h=
\sum_{l=1}^{L}\mathbf e_l\hat{\mathbf K}_{lj}^h,
\qquad \hat{\mathbf K}_{lj}^h\in\mathbb R^{d\times d_k}.
```

$l$ 是输入字段索引，$j$ 是复合输出槽位。HeteroAtt 对应只保留 $l=j$ 的块，即块对角结构；Hiformer 允许非对角块存在，因此同一个复合 key 可以综合 App、国家和时间等信息。

注意力与输出按一致索引写为：

```math
\hat\alpha_{ij}^h=
\frac{\exp(\hat{\mathbf q}_i^h(\hat{\mathbf k}_j^h)^T/\sqrt{d_k})}
{\sum_{l=1}^{L}\exp(\hat{\mathbf q}_i^h(\hat{\mathbf k}_l^h)^T/\sqrt{d_k})},
```

```math
\hat{\mathbf o}_i=
\operatorname{concat}_{h=1}^{H}
\left(\sum_{j=1}^{L}\hat\alpha_{ij}^h\hat{\mathbf v}_j^h\right)\mathbf O_i.
```

$\hat\alpha_{ij}^h$ 表示复合 query $i$ 对复合 key $j$ 的权重，$\hat{\mathbf o}_i\in\mathbb R^d$。原文复合注意力分子误写 $\hat{\mathbf k}_i$，输出又混用 $m,j,i$；以上是根据 softmax 定义、求和维度和架构图做的一致性修正，不是新增模块。

**直觉理解**：先把多个字段“调配”为复合 QKV，再让任务关注这些复合信息。复合投影本身是线性混合，非加性交互来自后续 QK 乘积、softmax 和 FFN；不能把线性拼接投影本身误称为非线性特征交叉。

**为什么单层也更强**：单层普通 Transformer/HeteroAtt 的原始任务 query 不依赖当前样本所有字段，字段之间尚未经过上一层交互；Hiformer 的任务 query 与 K/V 都可由全字段复合产生，一层中的注意力分数已可能包含多个字段共同作用。这是对方法结构的解释，不代表原文严格证明了某个固定的最高交互阶数。

**模块四：低秩分解**

**功能**：降低全量复合投影的参数与运算成本。

以 key 为例，统一原文混乱的下标：

```math
\hat{\mathbf K}^h\approx
\mathbf A_k^h(\mathbf B_k^h)^T,
\qquad
\mathbf A_k^h\in\mathbb R^{Ld\times r_k},
\quad
\mathbf B_k^h\in\mathbb R^{Ld_k\times r_k}.
```

```math
\mathbf e_{\mathrm{flat}}\hat{\mathbf K}^h
\approx
(\mathbf e_{\mathrm{flat}}\mathbf A_k^h)(\mathbf B_k^h)^T.
```

$r_k$ 是 Q/K 的秩超参数；value 使用 $r_v$，相应因子尺寸为 $Ld\times r_v$ 和 $Ld_v\times r_v$。原文 key 分解后错误写了 value 下标和 $r_v$，此处按实际矩阵维度修正。

每头 key 满矩阵成本约为 $L^2dd_k$，分解后为 $Lr_k(d+d_k)$。仅按该矩阵的参数/乘法数，低秩更省的条件为：

```math
r_k < \frac{Ldd_k}{d+d_k}.
```

该阈值是读者根据矩阵维度推导。原文给出的 $r_k<Ld_k/2$ 在 $d\ge d_k$ 时可视为保守充分条件；原文后续另一处写成 $r_k<d_k$，不应当作实验实际采用的条件。

![Figure 3：复合 value 投影的奇异值分布](https://arxiv.org/html/2311.05884v1/CiformerValueLow-rank.png)

作者以奇异值结构解释低秩压缩的可行性。原文没有充分交代是否先训练满矩阵再用 SVD 初始化，还是直接训练低秩因子；不能把某种具体压缩流水线当作已报告事实。

**直觉理解**：先通过一个低维瓶颈整合字段，再生成多个复合表示。节省成本，但也限制了多个投影可独立使用的信息容量。

**模块五：最后一层任务输出剪枝**

**功能**：预测只依赖任务 token，无须在最后一层计算随后不会使用的字段输出。

保留 $t$ 个任务输出 query，K/V 仍覆盖全部 $L$ 个槽位，注意力矩阵由 $L\times L$ 缩为 $t\times L$；仅为任务槽位执行输出投影与 FFN。中间层的字段输出仍被下一层需要，不能同样随意删除。

原文给出末层总复杂度：

```math
\mathcal O\!\left(L(r_k+r_v)d+Ltd+td^2\right).
```

当 $t,r_k,r_v,d$ 固定，末层对 $L$ 线性增长。若秩随 $L$ 增长，这一线性结论不能无条件成立。

**任务 query 的细节**：剪枝保留的是“任务输出槽位的 query”，并不要求其输入只来自任务 embedding。全量复合 Q 的低秩实现仍需读取 $\mathbf e_{\mathrm{flat}}$；相应成本约为 $Ldr_k+td_kr_k$，而非原文列出的单独 query 项 $\mathcal O(tr_k(d+d_k))$。原文末层总式含有线性 $L$ 项，仍可覆盖整体主导成本，但该 query 分项不宜直接照抄为实现依据。

**直觉理解**：不是删掉不重要的输入字段，也不是按阈值删模型权重，而是取消最后一层不参与最终预测的输出计算。若保留任务分支的数学计算和参数不变，可保持任务结果等价；训练端能否同样裁去对应分支，取决于是否存在辅助目标或额外耦合。

### 2.3 Training Strategy (训练策略)

**Loss Function**：二元 engagement 预测使用 Binary Cross Entropy（二元交叉熵）。

```math
\mathcal L=
-\frac1N\sum_{n=1}^{N}
\left[y_n\log p_n+(1-y_n)\log(1-p_n)\right].
```

$N$ 为训练样本数，$y_n\in\{0,1\}$ 为真实 engagement 标签，$p_n$ 为对应预测概率；交互层任务输出由 MLP tower 转成预测。优化对象包括 embedding 表、数值特征 MLP、任务 token、QKV/低秩因子、输出投影、FFN 与预测头。

**直觉理解**：预测发生的行为要接近 1，未发生的行为要接近 0；本文不是排序对比学习，也没有报告新的交互正则项或对比损失。

**训练配置**：TensorFlow 2 与 Model Garden，TPU 训练；使用最近 35 天滚动数据，每天从头训练，下一天评估。统一 embedding/model 维度 $d=128$，注意力头数 $H=4$，FFN 隐层 $d_f=512$；选择每头 $d_k=16$、$d_v=64$，即 $Hd_k=64$、$Hd_v=256$，没有强制使用标准的 $d/H=32$。

**未报告项**：学习率、优化器、学习率调度、训练 batch size、dropout、训练轮次、负采样/负例下采样策略、预训练和数据增强。在线实验先用一天数据调参，然后固定参数评估后续日期；离线推理 batch=1024 不是训练 batch size。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：Google Play 私有 App 排序日志；35 天训练，第 36 天评估。31 个类别字段、30 个数值标量，类别词表从数百到数百万。精确用户数、App 数、训练/测试样本数、标签比例及完整预处理均未公开，不应引用源码注释中的草稿数字补齐。

**评价指标**：AUC 越高越好，可解释为随机正样本得分超过随机负样本的概率；LogLoss 越低越好，表中报告相对单层 Transformer 的百分比变化，而非原始交叉熵值；Train QPS 越高越好；Serving Latency 越低越好，归一化基准为已剪枝的单层 Transformer。

延迟由离线推理模拟测量：20 个批次，每批 1024 条样本。没有报告绝对毫秒、P95/P99 延迟或线上服务硬件，因而只能讨论这个设定下的相对成本。作者称该规模下 0.001 级别 AUC 改善有统计意义，但表 1 未给各对比的标准差、置信区间及 p 值。

**Baselines**：AutoInt、多头注意力加 MLP；DLRM、FM 型交互加 MLP；DCN（文中明确指 DCN-v2）、cross network；普通 Transformer；Transformer+PE、增加每字段编码；HeteroAtt、字段独立的交互层；Hiformer、低秩复合投影加剪枝。

**公平性条件**：作者保持交互层之外的组件一致，并为其他模型调参；Transformer、HeteroAtt、Hiformer 只读任务 token，AutoInt 的读取方式不同。参数量差异很大，未提供充分的等参数/等 FLOPs 对照，不能把收益完全归因于“异构”这一单变量。

### 3.2 Main Results (主实验结果)

**Table 1：离线模型表现**

| 模型 | 层数 | 参数量（不含 embedding） | AUC ↑ | LogLoss 相对变化 % ↓ | 训练 QPS ↑ | 相对推理延迟 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| AutoInt | 1 | 12.39M | 0.7813 | -0.37096 | 5.45e6 | 2.28 |
| DLRM | 未适用 | 5.95M | 0.7819 | -0.47695 | 5.14e6 | 0.95 |
| DCN-v2 | 1 | 13.73M | 0.7857 | -0.79491 | 5.76e6 | 1.46 |
| Transformer | 1 | 0.74M | 0.7795 | 0 | 5.75e6 | 1.00 |
| Transformer | 2 | 0.84M | 0.7811 | -0.31797 | 4.12e6 | 3.03 |
| Transformer | 3 | 0.97M | 0.7838 | -0.45045 | 3.13e6 | 5.05 |
| Transformer+PE | 3 | 1.08M | 0.7833 | -0.39746 | 3.12e6 | 5.06 |
| HeteroAtt | 1 | 2.36M | 0.7796 | -0.05299 | 5.71e6 | 1.01 |
| HeteroAtt | 2 | 10.50M | 0.7856 | -0.82141 | 4.10e6 | 3.11 |
| Hiformer（低秩） | 1 | 16.68M | **0.7875** | **-0.87440** | 5.69e6 | 1.52 |

**字段编码并不足够**：三层 Transformer+PE 的 AUC 为 0.7833，未超过普通三层的 0.7838。这支持在此设定下“加字段偏置不如改变交互投影”的经验判断，不证明所有位置/字段编码都没有用。

**异构参数的收益主要在多层比较中明显**：HeteroAtt 两层 0.7856 对比普通两层 0.7811，AUC 绝对提高 0.0045，约为 0.45 个百分点；相对延迟 3.11 对比 3.03，只增加约 2.64%（读者计算）。但单层 HeteroAtt 只比单层 Transformer 高 0.0001，不能写成所有离线设置均大幅提升。

**Hiformer 的性能/成本折中**：相对最强非本文 AUC baseline DCN，AUC 绝对增加 0.0018，即 0.18 个百分点，相对提高约 0.229%；延迟约增加 4.11%。相对三层 Transformer，AUC 增加 0.0037，延迟减少约 69.90%；相对两层 HeteroAtt，AUC 增加 0.0019，延迟减少约 51.13%。以上百分比均为读者按表值计算。

不要把 LogLoss 的 -0.87440% 解释成“相对 DCN 下降 0.87440%”。它的基准是单层 Transformer；按两者归一化变化复算，Hiformer 相对 DCN 的 LogLoss 下降约 0.0801%。

**Table 3：在线 A/B**

| 模型 | 层数 | 相对单层 Transformer 的 engagement 提升 |
|---|---:|---:|
| Transformer | 1 | 0.00% |
| HeteroAtt | 1 | +1.27%* |
| HeteroAtt | 2 | +2.33%* |
| Hiformer | 1 | **+2.66%*** |
| DCN-v2 | 1 | +2.20%* |

对照与处理组各随机选择 1% 用户，收集 10 天 engagement。星号表示原文声明统计显著，但没有具体 p 值、检验方法或置信区间；这些标记主要支持相对对照的比较，不能自动证明 Hiformer 与 DCN 的差异显著。

Hiformer 和 DCN 的对照相对增幅差为 0.46 个百分点。若二者共享同一指标与基准，换算 Hiformer 相对 DCN 的比例收益约为 $(1.0266/1.0220-1)\times100\%=0.450\%$（读者计算）。Engagement 的具体定义、绝对基准值未公开，不能擅自解释为 CTR、安装率或时长。

作者报告模型已部署 Google Play 生产环境。在线表标题提及 serving latency，但实际只有 engagement 数据列；线上延迟数字原文未报告。

### 3.3 Ablation Study (消融实验)

**直接消融：Table 2 的低秩近似**

| Hiformer 版本 | 参数量（不含 embedding） | AUC | 相对延迟 |
|---|---:|---:|---:|
| 低秩 | 16.68M | 0.7875 | 1.52 |
| 无低秩 | 59.95M | 0.7882 | 3.35 |

按表值，低秩使参数减少约 72.18%，延迟减少约 54.63%，AUC 绝对下降 0.0007。作者将质量下降描述为不显著，但未报告置信区间。满矩阵 AUC 高于低秩版本，说明压缩不是“完全无损”，而是更好的成本折中。

**必须保留的原文不一致**：正文声称低秩节省 62.7% 推理延迟，但 $(3.35-1.52)/3.35\times100\%=54.63\%$；二者无法由表 2 对齐，62.7% 的实际基准 [待确认]。此处以表值复算，不把它包装成已核实结论。

**Figure 5：参数敏感性，不是逐模块删除消融**

![Figure 5(a)：HeteroAtt 的总 key/query 维度敏感性](https://arxiv.org/html/2311.05884v1/Hiformer-d_k.png)

![Figure 5(b)：HeteroAtt 的总 value 维度敏感性](https://arxiv.org/html/2311.05884v1/Hiformer-d_v.png)

![Figure 5(c)：Hiformer 的总 key/query 维度敏感性](https://arxiv.org/html/2311.05884v1/Ciformer-d_k.png)

![Figure 5(d)：Hiformer 的总 value 维度敏感性](https://arxiv.org/html/2311.05884v1/Ciformer-d_v.png)

HeteroAtt 的 $Hd_k$ 从 128 降至 64，作者报告没有质量下降且延迟降低约 3%；继续降低则质量下降。最终选择 $Hd_k=64$、$Hd_v=256$。增加 value 维度带来质量与延迟的明显权衡，收益逐渐饱和。Hiformer 降低 $Hd_k$ 对延迟影响较小，作者归因于低秩结构。

**另一处配置不一致**：Serving Efficiency 段落写 $r_k=128,r_v=1024$，Parameter Sensitivity 段落写 $r_k=256,r_v=1024$。可能对应不同实验设置，也可能是笔误，原文未解释，复现时必须明确各表/图实际秩。敏感性段落还将 value 趋势误写为 key 维度，并有“query dominates computation”与较大 value 秩的解释衔接不清，不宜把文字直接当性能剖析结果。

**未报告的消融**：没有系统拆分 Q/K/V 各自独立参数、字段独立 FFN、Composite-Q 与 Composite-K/V 的贡献；没有仅移除剪枝的直接延迟对照；没有足够的等参数共享 Transformer 比较。跨模型结果可以作为设计证据，但不应冒充严格的单变量消融。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把 Transformer 的适用问题定位到字段语义，而非简单堆深度**：对推荐排序而言，输入 token 是不同字段，不是同一词表中的自然语言 token。字段独立 QKV 为不同语义建立不同投影；两层 HeteroAtt 对普通两层 Transformer 的结果支持该设计。

**从“字段对齐”进一步到“复合信息生成”**：全量拼接投影打破逐字段投影的块对角限制，任务 query 和 K/V 在注意力前即可包含样本全局信息。与仅加字段 embedding 或普通 attention 相比，这是理解单层 Hiformer 增益的关键。

**表达能力与计算图裁剪一起设计**：用大投影增加容量，再通过低秩瓶颈与最后一层只读任务 token 控制成本。低秩单层 Hiformer 相对 DCN 延迟接近、AUC 更高，体现有用的工业折中，而不是在不受约束的情况下追求最高精度。

**同时报告训练吞吐、离线延迟和在线收益**：5.69e6 的训练 QPS 接近基准 5.75e6，在线有 10 天 A/B 与生产部署说明。不过归一化离线延迟不能替代完整线上尾延迟评估。

**与相邻路线的关系**：FFM 在 embedding lookup 层引入 field awareness，HeteroAtt 在投影层引入；DCN-v2 使用参数化 cross network，Hiformer 使用输入依赖的注意力权重；HGT 面向异构图节点类型，本文面向固定 schema 的推荐字段。这些是相似动机，不意味着结构等价。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的未来工作**：继续将 NLP/CV 中的 Transformer 改进迁移到推荐系统，并把新交互组件用于 neural architecture search（神经架构搜索）。结论没有系统列出局限清单。

以下为阅读者分析与建议，非原文已验证结论。

**泛化与复现证据有限**：仅有一个未公开的工业日志环境，没有公开数据集、样本规模、完整训练 recipe 和代码。本次源码公式索引及秩/延迟数字又存在不一致。改进应先补齐可复现配置，再在多个公开 CTR 数据集与不同业务、不同滚动窗口上检验收益。

**结构收益与参数规模混杂**：Hiformer 16.68M 对普通单层 Transformer 0.74M，容量并不相近。建议设置等参数共享 Transformer、更宽共享投影及等延迟基准，并分别移除字段独立 FFN、Composite-Q、Composite-K/V，才能更清楚回答哪个设计真正有效。

**固定字段槽位不等于通用序列建模**：全量拼接大矩阵要求固定 schema 与顺序；字段增删、跨业务迁移、可变长度历史不容易直接适配。可验证按语义分组共享投影、block-sparse（块稀疏）复合矩阵或低秩因子共享，评估其在字段扩张时的成本与效果。

**低秩瓶颈可能抹平少数强交互**：整体奇异值衰减不能保证长尾用户或稀有字段交互保留。建议绘制秩与 AUC/尾延迟/长尾分组指标的 Pareto 曲线，并比较 Q/K/V 分别设置秩的效果。

**可解释性需谨慎**：HeteroAtt 的权重至少对应原始字段对，Hiformer 的 K/V 已是全字段混合，复合槽位权重不再能直接解释成“某字段的重要性”。可结合字段遮蔽、反事实替换与归因稳定性测试，而非只展示注意力热图。

**系统层成本还需要补证**：实际速度受参数访存、kernel 实现、TPU/CPU/GPU、并发及批大小影响。应提供真实服务硬件、单请求与批推理延迟、P50/P95/P99、内存占用，以及剪枝前后逐算子 profiling。

**不要过度泛化对普通 Transformer 的否定**：共享 QKV 不表示 Transformer 在理论上完全无法识别字段或建模上下文；作者证明的是当前模型与训练设定下，引入字段独立与复合投影效果更好。严格结论应限于本文的特征排序场景。

**最值得复用的设计组合**：固定 schema 的字段 token 化、字段感知投影、低秩复合特征生成，以及任务输出驱动的末层裁剪。若落地，优先建立等参数/等延迟对照，并首先核对 Composite query 的全字段依赖，避免实现成与论文不同的仅 task-token query 模型。
