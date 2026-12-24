# TokenMixer-Large: Scaling Up Large Ranking Models in Industrial Recommenders

> **Authors**: Yuchen Jiang, Jie Zhu, Xintian Han, Hui Lu, Kunmin Bai, Mingyu Yang, Shikang Wu, Ruihao Zhang, Wenlin Zhao, Shipeng Bai, Sijin Zhou, Huizhi Yang, Tianyi Liu, Wenda Liu, Ziyan Gong, Haoran Ding, Zheng Chai, Deping Xie, Zhe Chen, Yuchao Zheng, Peng Xu。
> **Affiliation**: 字节跳动；第一作者属于 ByteDance AML。源码标注部分作者为共同贡献，Zhe Chen 与 Yuchao Zheng 为通讯作者。
> **Venue**: arXiv preprint，2026；公开页面未报告正式会议或期刊发表信息。源码中的注释模板会议信息不作为发表依据。
> **Links**: [arXiv v2](https://arxiv.org/abs/2602.06563v2)。正文及元数据未提供本文代码仓库链接。
> **发表日期依据**: 首次提交为 2026-02-06，当前阅读版本 v2 修订于 2026-02-10；文件按首次提交年月命名。
> **正文来源**: `arxiv_papers/src/2602.06563/unpacked/tokenmixer-large.tex`，及 `text/` 下 introduction、related_work、method、experiment、conclusion、appendix 六个文件，以及 `table/main_result_v2.tex`、`table/online_abtest.tex`。来源为 `https://arxiv.org/src/2602.06563v2`，未降级为 PDF 正文。
> **图片来源**: [同版本 HTML](https://arxiv.org/html/2602.06563v2)。PNG 链接来自实际 `img.src`；架构等图为 HTML 中 `object.data` 引用的真实 SVG，已核实资源可获取，非猜测地址。
> **完整性**: 已完整读取摘要、引言、相关工作、方法、全部实验表格、结论和附录，共九个正文/表格源码文件。关键图片链接可用。原文未完整报告任务损失、辅助损失公式、各规模配置及测试集切分，这些属于原文信息不足，不是阅读遗漏。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：这是一篇工业推荐精排 backbone 论文，不是生成式召回或语义 ID 论文。作者关注：如何让大量异构用户、商品、序列和交叉特征的交互模型，在扩大到数十亿参数时仍能稳定训练，并在小 batch 在线推理中保持经济性。

**Method（方法）**：在 RankMixer 的 TokenMixer 基础上，先用无参数的 token 重排交换信息，再做 per-token SwiGLU，随后将重排结果恢复到原始 token 布局，保证残差的维度和语义位置对齐。再结合 Pre-RMSNorm、跨层残差、辅助监督、小初始化和 Sparse Per-token MoE，实现更深、更大的模型与训练/推理统一稀疏化。

**Results（效果）**：电商主表中，501M TokenMixer-Large 的 CTCVR ΔAUC 为 +0.94%，RankMixer 567M 为 +0.84%，均相对于同一个 MLP baseline；4.6B 全激活模型与激活 2.3B 的 4.6B SP-MoE 均为 +1.14%。在线广告、电商、直播分别上线 7B、4B、2B 模型，相对不同规模的 RankMixer baseline，取得 ADSS +2.0%、订单 +1.66%、人均预览支付 GMV +2.98%、直播支付/收入 +1.4%。

**最值得记住的判断**：本文不是简单证明“参数更多效果更好”，而是说明扩大精排模型时，要一起解决残差语义对齐、深层优化、专家更新强度和硬件执行结构。不过，大规模线上收益同时包含架构升级与参数扩容，不能全部归因于某个新模块。

**数值口径提醒**：论文用百分号表示 ΔAUC/ΔUAUC，但未明确统一说明是原始 AUC 差乘 100、还是相对 AUC 提升。因此下文保留论文原始表示，不把 +0.94% 擅自换算成 0.0094 或 0.94 个百分点。没有原始 AUC 时，也不计算所谓相对 AUC 提升百分比。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

整体数据流为：原始特征及序列提取结果 → embedding → 按语义分组的独立 MLP 与 global token → 多层 TokenMixer-Large Block → token mean pooling → 各任务预测头。

输入语义特征包括用户 ID 与属性、候选商品/内容及作者特征、用户行为序列、用户与候选的交叉特征。序列可以先由 DIN、SIM、LONGER 等模块提取成向量；TokenMixer-Large 主要承担这些特征的后续交互，而非替代全部行为序列建模。

记 batch 大小为 $B$、token 数为 $T$、每个 token 维度为 $D$，输入张量为 $B\times T\times D$。源码常省略 batch，写作 $T\times D$。每个 Block 包含 Mixing、第一组 per-token 运算、Reverting、第二组 per-token 运算，以及 normalization 和残差。模型使用 Pre-Norm，FFN 可替换为 SP-MoE。

![Figure 1：TokenMixer-Large 整体架构](https://arxiv.org/html/2602.06563v2/tokenmixer-large-new3.svg)

图 1 的关键不是 attention，而是“重排并运算，再恢复布局并运算”的对称结构。最终对 $T$ 个输出 token 取均值得到 $D$ 维表示，各业务预测头的完整层数和输出维度原文未报告。

### 2.2 Core Modules (核心模块详解)

**模块一：Semantic Group-wise Tokenizer 与 Global Token**

功能是把维度不同、语义异构的 embedding 对齐成同维 token，同时保留不同语义组的专属参数。单个 embedding 的维度为 $d_i$；语义组向量的长度等于组内 embedding 维度之和。

```math
e_i=\operatorname{Embedding}(F_i,d_i)\in\mathbb R^{d_i},
\qquad
X_t=\operatorname{MLP}_t\left(\operatorname{concat}_{i\in G_t}e_i\right)\in\mathbb R^D.
```

$F_i$ 是第 $i$ 个原始特征，$e_i$ 是其 embedding，$G_t$ 是第 $t$ 个语义组，$\operatorname{MLP}_t$ 是组专属映射，$D$ 是统一输出维度。序列特征可使用前置序列模块的输出。

```math
X_G=\operatorname{MLP}_g\left(\operatorname{concat}(G_1,\ldots,G_{T-1})\right),
\qquad
X=\operatorname{stack}(X_G,X_1,\ldots,X_{T-1})\in\mathbb R^{T\times D}.
```

$X_G$ 为全局 token，$\operatorname{MLP}_g$ 读取所有语义组的拼接特征。这里统一为“$T-1$ 个语义组加 1 个 global token”的计数；源码最后一条拼接公式的下标写法与此有不一致，不照抄为多出一个 token。

直觉理解：不同类别特征先各自归纳，再进入统一交互网络。Global token 相当于一个由全部特征计算出的全局摘要，不是仅由一个可学习常量初始化的 BERT `[CLS]` token。原文未报告具体分组清单及每组 MLP 结构。

**模块二：Mixing & Reverting，修复残差语义对齐**

设 $H$ 是 mixing 的 head 数，要求 $D$ 可被 $H$ 整除。将每个 token 沿 channel 切成 $H$ 份，再把来自所有 token 的同一份拼接成一个 mixed token：

```math
x_t=[x_t^{(1)},\ldots,x_t^{(H)}],
\quad x_t^{(h)}\in\mathbb R^{D/H},
\qquad
z_h=[x_1^{(h)};\ldots;x_T^{(h)}]\in\mathbb R^{TD/H},
\qquad
Z=M(X)\in\mathbb R^{H\times(TD/H)}.
```

$x_t$ 是第 $t$ 个输入 token，$x_t^{(h)}$ 是其第 $h$ 个 channel 分片，$z_h$ 是第 $h$ 个混合 token，$M$ 是 split/transpose/concat 等组成的无参数重排。

Mixed token 数从 $T$ 变成 $H$，维度从 $D$ 变成 $TD/H$。第一组 per-token 网络在这个布局上计算；随后用逆重排 $R=M^{-1}$ 恢复到 $T\times D$，再使用第二组 per-token 网络。注意：恢复的是布局与各 channel 的归属，不是撤销此前学习到的非线性变换。

```math
X\xrightarrow{M}Z\in\mathbb R^{H\times(TD/H)}
\xrightarrow{\text{per-token network}}\widetilde Z
\xrightarrow{R}\widetilde X\in\mathbb R^{T\times D}
\xrightarrow{\text{per-token network}}F(X)\in\mathbb R^{T\times D}.
```

$\widetilde Z$ 是混合布局上经过网络的表示，$\widetilde X$ 是恢复布局的表示，$F$ 代表这一支路的学习变换。该式仅解释形状流转，不冒充原文完整的 Pre-Norm Block 实现。

为何比旧 TokenMixer 更合理？旧结构将重排后的表示与重排前表示直接相加，即使 $T=H$ 恰好使形状匹配，也未必使位置语义匹配。如果 $T\ne H$，原始 token 的残差传播还会受到形状变化限制。本文通过恢复布局使原始 token 语义沿网络保留，满足 Standard Residual、Original Token Residual 和 Token Semantic Alignment 三项要求。

直觉理解：原来可能把“用户 token 的第一个位置”与“所有特征的第一个 channel 分片”相加；现在先把后者整理回用户/商品等 token 的 channel 布局，再接回残差。每个 mixed token 包含来自所有原始 token 的一部分信息，不代表单个 mixed token 已经拥有全部原始 channel。

**模块三：Pertoken SwiGLU，参数隔离处理异构特征**

每个 token 使用专属 up、gate、down 投影，不像标准 Transformer 的 FFN 那样在全部 token 位置共享一套参数。采用行向量记法可写为：

```math
\operatorname{pSwiGLU}_t(x)
=\left[\operatorname{Swish}(xW^t_{\mathrm{gate}}+b^t_{\mathrm{gate}})
\odot(xW^t_{\mathrm{up}}+b^t_{\mathrm{up}})\right]W^t_{\mathrm{down}}+b^t_{\mathrm{down}},
\qquad
\operatorname{Swish}(a)=a\sigma(a).
```

$x$ 是当前布局某个 token 的输入，$t$ 表示 token 位置，$\odot$ 是逐元素乘法，$\sigma$ 是 sigmoid；三个 $W^t$ 与 $b^t$ 分别是对应 token 专属权重和偏置。原文随后在实际 RMSNorm 版本中去掉偏置，因此公式中的 $b$ 可取零。

在输入宽度为 $D$ 的分支，$W^t_{\mathrm{up}},W^t_{\mathrm{gate}}\in\mathbb R^{D\times nD}$，$W^t_{\mathrm{down}}\in\mathbb R^{nD\times D}$，$n$ 是隐藏维扩张系数；对应 bias 维度为 $nD,nD,D$。Mixed 分支应使用其实际宽度 $TD/H$，不能默认两段都是宽度 $D$。

直觉理解：用户、商品和不同混合位置分别拥有专门的变换能力，避免异构输入全部挤在同一 FFN 中。Gate 控制哪些隐藏特征通过，down 将扩张后的隐藏表示压回原宽度。

**模块四：Pre-RMSNorm、跨层残差与辅助监督**

```math
\operatorname{RMSNorm}(x)_i
=\gamma_i\frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\epsilon}}.
```

$x\in\mathbb R^d$ 是待归一化向量，$x_i$ 为其第 $i$ 个分量，$d$ 为维度，$\epsilon$ 保证数值稳定，$\gamma_i$ 为可学习缩放。RMSNorm 不减均值，较 LayerNorm 更轻量。

Pre-Norm 的一般残差形式是 $y=x+F(\operatorname{RMSNorm}(x))$，归一化在分支计算前，保留直接的 identity path。原文方法展开式仍有旧式 `Norm(F(x)+x)` 的 Post-Norm 写法，与最终实现描述不一致；这里以方法文字与附录明确选择的 Pre-Norm 为准，并保留这一复现提醒。

除标准残差外，作者通常每隔 2 或 3 层增加 inter-residual，使浅层信息更直接到达深层。原文不建议在最后一层加入这类额外跨层残差，以免低层信息干扰最终抽象。Auxiliary loss 使用较低层和较高层输出的 logits 组合形成额外训练信号，以缓解低层参数更新不足。

![Figure 2：跨层残差与辅助监督](https://arxiv.org/html/2602.06563v2/interRes.svg)

图 2 的六层例子显示：第 6 层送入 MainTower 计算 Main Loss；AuxLoss 1 汇合第 4、6 层的 AuxTower 1 输出，AuxLoss 2 则逐级汇合第 2、4、6 层的 AuxTower 2 输出。图中的加号说明辅助分支组合了多个深度的预测信息，不能把它简单理解成每个浅层独立做一次分类。这是示意结构，不代表所有规模都固定使用六层或这些辅助头。

直觉理解：标准残差保证每一步有直通路径，跨层残差进一步缩短深层梯度路线，辅助监督让浅层不仅等待最终任务梯度。论文未提供完整辅助损失函数、权重、stop-gradient 细节及预测头定义，不能直接据此复现其全部实现。

**模块五：Sparse Per-token MoE，训练和推理都只算被选专家**

设计思路为 First Enlarge, Then Sparse：先找到效果足够好的大规模 dense 架构，再沿 SwiGLU 的隐藏维把网络划分成多个较小专家，用稀疏激活降低成本。这里是架构与迭代策略，原文没有明确说明一定把训练完成的 dense checkpoint 切分后继续训练，也未报告权重迁移配方。

每个 token 拥有自己的专家池，而不是所有 token 竞争一个全局共享池。设每个 token 有 $E$ 个等宽专家，每个专家的 up/gate 隐藏宽度为 $nD/E$。其权重维度分别为 $D\times nD/E$、$D\times nD/E$、$nD/E\times D$。

```math
y_t=\sum_{j\in\mathcal S_t}g_{t,j}(x_t)\operatorname{Expert}_{t,j}(x_t),
\qquad
\sum_{j\in\mathcal S_t}g_{t,j}(x_t)=1.
```

$\mathcal S_t$ 是 router 为第 $t$ 个 token 选出的 top-$k$ 专家集合，$g_{t,j}$ 是已选专家上归一化的 softmax 权重，$\operatorname{Expert}_{t,j}$ 是该 token 的第 $j$ 个 SwiGLU 子专家。只计算被选专家，因此不同于旧 RankMixer 的 dense training、sparse serving。

加入 shared expert 和 Gate Value Scaling 后，整理为：

```math
y_t=\alpha\sum_{j\in\mathcal S_t^{\mathrm{routed}}}
 g_{t,j}(x_t)\operatorname{Expert}_{t,j}(x_t)
+\operatorname{SharedExpert}_t(x_t).
```

$\mathcal S_t^{\mathrm{routed}}$ 包含 $k-1$ 个被选路由专家，另有一个始终激活的 shared expert，合计 $k$ 个激活专家；$\alpha$ 为路由分支缩放常数。Shared expert 仍是 token 专属，并非跨所有 token 共享一个专家。

重要例子：附录电商 4.6B 模型为每 token 一个 shared expert 加三个 routed experts，每次激活 shared expert 和一个 routed expert，共激活四个专家中的两个，对应约 1:2 的激活参数比例。

直觉理解：语义 token 先限制自己可以访问哪个专家池，等于向 router 提供结构化先验；再在池内选择少量专家。Shared expert 提供稳定的基本能力，routed expert 提供输入相关的补充能力。作者认为低激活频率造成专家更新不足，用 $\alpha$ 放大选中时的贡献和梯度；1:2 最优 $\alpha=2$，1:4 最优 $\alpha=4$。这是有限设置下的经验结果，不是一般性定理。

![Figure 6：先扩大，再对 SwiGLU 隐藏维做细粒度稀疏化](https://arxiv.org/html/2602.06563v2/fisrt_enlarge_then_sparse.svg)

**模块六：Down-Matrix Small Initialization**

将 SwiGLU 最后一层 down projection 使用较小初始化，使训练初始阶段 $F(x)+x$ 接近 $x$，减少深层分支输出过大问题。附录给出的初始化形式为：

```math
W\sim\mathcal N\left(0,\frac{2s}{n_{\mathrm{in}}+n_{\mathrm{out}}}\right),
\qquad
(s_{\mathrm{up}},s_{\mathrm{gate}},s_{\mathrm{down}})=(1,1,0.01).
```

$W$ 为投影矩阵，$n_{\mathrm{in}},n_{\mathrm{out}}$ 为输入/输出单元数，$s$ 为初始化尺度。上式按附录的方差参数表达；正文又描述为 Xavier uniform 的标准差由 1 降到 0.01，表 14 也将其称作 Stddev Init Value。**因此能确认的是 down 使用小初始化，不能确认上述 0.01 在实际代码中究竟是方差尺度还是标准差倍率。**复现时必须核对实现，不能混用，两者对应不同实际标准差。

直觉理解：不要一开始就让每层残差分支大幅改写表示；先接近恒等映射，再逐步学习有用变换。只缩小 down 优于把 up/gate/down 全部缩小，后者会削弱整个隐藏变换能力。

### 2.3 Training Strategy (训练策略)

**Loss Function**：原文没有给出 CTR、CVR/CTCVR、多任务目标及辅助目标的完整数学定义，也没有报告任务权重。只能用下面的概念表达式归纳，而非声称这是作者给出的公式：

```math
\mathcal L_{\mathrm{conceptual}}
=\mathcal L_{\mathrm{task}}+\lambda_{\mathrm{aux}}\mathcal L_{\mathrm{aux}}.
```

$\mathcal L_{\mathrm{task}}$ 是业务任务监督，$\mathcal L_{\mathrm{aux}}$ 是低层/高层 logits 组合形成的辅助监督，$\lambda_{\mathrm{aux}}$ 是其未知权重；具体函数和系数原文未报告。不要擅自写成某个 BCE、蒸馏或 residual-logit loss。

训练信号来自真实曝光日志与反馈标签。原文提到数据采样，但没有报告采样比例、正负例组织、负采样分布和重要性修正，不可把生成式推荐的 sampled-softmax 或 in-batch negatives 套到本模型上。1:2 在线 SP-MoE 不需要额外 load-balancing loss；更高稀疏度下曾尝试 Switch Transformer 式均衡损失与 Z-loss，作者称有一些收益，未提供完整配置与数值。

优化器是 Adagrad，所有 baseline 的 dense 部分学习率 0.01，sparse embedding 部分学习率 0.05。Sparse 参数异步更新，dense 参数同步更新；此处“sparse 参数”指 embedding，而 SP-MoE 的稀疏激活是另一个概念。训练使用 BF16，原文未报告 learning-rate schedule、weight decay、gradient clipping、warmup、data augmentation 及 checkpoint 转换策略。

**训练/推理工程优化**：

| 优化 | 实现与论文报告的效果 | 解读边界 |
|---|---|---|
| MoEPermute | batch-first 转 expert-first，令每个专家输入连续 | 处理动态路由后的数据布局 |
| MoEGroupedFFN | GroupedSwiGLU/GroupedGemm 用单 kernel 计算多个专家 | 降低碎片化调度开销 |
| MoEUnpermute | 将激活专家输出按 gate 权重聚合回原布局 | 不计算未被选中的专家 |
| FP8 serving | E4M3 PTQ，训练 BF16；在线推理约 1.7× 加速，作者称无精度损失 | 非 FP8 训练，未完整披露校准与误差指标 |
| RMSNorm 与去 bias | 端到端吞吐 +8.4%，作者称效果保持 | 是两项改动组合的报告，不单独归因 RMSNorm |
| Token Parallel | 将 per-token 权重和计算按 token/head 分到多个设备 | 适配 Mixing/Reverting 的布局变化 |

表 1 中训练 MoEGroupedFFN 为 136.77ms、占 89.18%，MoEPermute 6.32ms、占 4.12%，MoEUnpermute 10.27ms、占 6.69%。Serving 对应为 7.43ms/98.35%、0.06ms/0.75%、0.07ms/0.90%。训练主要 compute-bound，在线小 batch 专家计算主要 memory-bound；原文未给这张算子表的完整设备与 batch 配置，不能当作通用延迟基准。

![Figure 3：MoE 算子与 FP8 数据流](https://arxiv.org/html/2602.06563v2/operators_workflow.svg)

Token Parallel 让 Block 输出保持 token-sharded，直接进入下一层，避免反复恢复 batch-sharded。$L$ 个 Block 的通信次数由 $4L$ 降为 $2L+1$，最后一次才恢复 batch 布局；$L$ 是 Block 层数。四路 Token Parallel、global batch 320 的线上条件下，吞吐比非并行 baseline 高 29.2%；再做计算通信重叠后，总提升为 96.6%。不是在 29.2% 基础上再增加 96.6%，也不能把不同试验中的 1.7×、8.4% 与 96.6% 直接相乘。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：全部为字节内部真实业务数据，未报告公开 benchmark。

| 场景 | 原文报告的数据规模 | 训练资源 |
|---|---|---|
| 抖音电商 | 500+ 特征、数亿独立用户；采样后每天约 4 亿条记录，采集覆盖两年 | 64 GPUs |
| 抖音广告 | 采样后每天约 3 亿条记录 | 256 GPUs |
| 抖音直播 | 采样后每天约 170 亿条记录 | 256 GPUs |

两年是电商数据的采集跨度，不代表每个模型一定完整训练两年数据。训练/验证/测试划分、时间泄漏控制、重复样本处理、标签延迟与具体 GPU 型号原文未报告。

**评价指标**：AUC 衡量正例排在负例前的能力，UAUC 为用户层面 AUC；均越高越好。原文没有给 UAUC 的具体用户过滤与权重口径。主表使用 CTCVR 的 ΔAUC，而一般设置提及 CTR/CVR，不应把这几个任务指标混为一谈。参数量只统计网络非 sparse embedding 参数，SP-MoE 同时区分总参数与激活参数；FLOPs/Batch 对应训练 batch 2048。MFU 表示实际模型 FLOPs 对硬件理论能力的利用率。

**主要 Baselines**：DLRM-MLP、DCNv2、AutoInt、HiFormer、DHEN、Wukong、Group Transformer、FAT、RankMixer。Group Transformer 是作者内部异构 token Transformer，使用 per-token Q/K/V/O；FAT 进一步引入正交基组合。作者说明优化器和学习率保持一致，但主表参数并非完全相同，且未披露全部搜索空间和配置，公平性只能在已报告条件下评价。

### 3.2 Main Results (主实验结果)

**表 2：电商效果与效率**

| 模型 | CTCVR ΔAUC，按论文口径 | 参数 | 训练 FLOPs/Batch |
|---|---:|---:|---:|
| DLRM-MLP | baseline | 499M | 125.1T |
| HiFormer | +0.44% | 570M | 28.8T |
| DCNv2 | +0.49% | 502M | 125.8T |
| DHEN | +0.63% | 415M | 103.4T |
| AutoInt | +0.75% | 549M | 138.6T |
| Wukong | +0.76% | 513M | 4.6T |
| Group Transformer | +0.81% | 550M | 4.5T |
| FAT | +0.82% | 551M | 4.59T |
| RankMixer | +0.84% | 567M | 4.6T |
| TokenMixer-Large 500M | +0.94% | 501M | 4.2T |
| TokenMixer-Large 4B | +1.14% | 4.6B | 29.8T |
| TokenMixer-Large 7B | +1.20% | 7.6B | 49.0T |
| TokenMixer-Large 4B SP-MoE | +1.14% | 总 4.6B，激活 2.3B | 15.1T |

同量级比较中，501M TokenMixer-Large 高于 567M RankMixer，且 FLOPs 更低。两者报告 ΔAUC 数字之差为 0.10，保留原表单位含义，不能据此得到相对原始 AUC 提升。根据原始 FLOPs 自行计算，4.2T 相比 4.6T 减少约 8.7%，参数 501M 相比 567M 减少约 11.6%。

4.6B SP-MoE 与 4.6B dense 的报告 ΔAUC 相同，但 FLOPs 从 29.8T 降为 15.1T，读者计算减少约 49.3%。这支持“1:2 稀疏几乎不损失效果”，但并不意味着总参数存储降为一半，也不证明端到端延迟必定减半。

7.6B dense 的 +1.20% 是该表最高效果，但它不属于 500M 等参数比较。表题虽然写约 500M 模型，实际包含 4.6B/7.6B 扩展版本。实验文字强调 +1.14%，也不是完整主表中的最大值，应以有效表格源码为准。

**表 3：与 RankMixer 的残差设计比较**

| 版本 | Standard Residual | Original Token Residual | Semantic Alignment | ΔAUC，相对 Group Transformer | 参数 / FLOPs |
|---|---|---|---|---:|---|
| Group Transformer | 有 | 有 | 有 | baseline | 500M / 4.5T |
| RankMixer w/o SR & OTR | 无 | 无 | 无 | -0.20% | 510M / 4.2T |
| RankMixer w/o OTR | 有 | 无 | 无 | -0.13% | 510M / 4.2T |
| RankMixer | 有 | 有 | 无 | +0.03% | 567M / 4.6T |
| TokenMixer-Large | 有 | 有 | 有 | +0.13% | 500M / 4.2T |

该表的 baseline 不同于表 2，不能直接混合 ΔAUC。它支持语义对齐的重要性，但各版本参数不完全一致，不能视为严格只改变 TSA 一个变量的实验。

**图 4、图 5：扩容与数据需求**

![Figure 4a：广告扩容到离线 15B](https://arxiv.org/html/2602.06563v2/img/15B_new.png)

![Figure 4b：电商扩容到离线 7B](https://arxiv.org/html/2602.06563v2/img/7B_new.png)

![Figure 4c：直播扩容到离线 4B](https://arxiv.org/html/2602.06563v2/img/4B_new.png)

![Figure 5：RankMixer 与 TokenMixer-Large 的参数/FLOPs 扩容曲线](https://arxiv.org/html/2602.06563v2/img/bestlines.png)

作者报告：扩大宽度 $D$、深度 $L$ 或 SwiGLU 扩张系数均有效，但单轴逐渐遇到瓶颈；超过 1B 后平衡扩大多个维度更合适。图 5 描述 TokenMixer-Large 的收益斜率优于 RankMixer。原文未给可复算的 scaling-law 拟合公式、幂指数、置信区间及完整配置，因此这是经验扩容趋势，而不是严格估计出的普适幂律。

| 场景 | 离线扩容规模 | 在线规模 | 在线 baseline |
|---|---:|---:|---|
| Feed Ads | 15B | 7B | RankMixer-1B |
| E-Commerce | 7B | 4B | RankMixer-150M |
| Live Streaming | 4B | 2B | RankMixer-500M |

**表 4：大模型需要更多训练数据**

| 参数规模变化/配置 | 数据天数 | 原表 ΔUAUC |
|---|---:|---:|
| 30M | baseline | baseline |
| 90M↑ | 14 天 | +0.94% |
| 500M↑ | 30 天 | +0.62% |
| 2.3B↑ | 30 天 | +0.41% |
| 2.3B↑，60d | 60 天 | +0.70% |

正文解释为 30M→90M 在 14 天样本下收敛，500M→约 2B 需要 60 天样本充分收敛。但表脚注写“每行以前一行为 baseline”，对最后一行而言会暗示比较同规模 2.3B 的 30 天配置；这与正文叙述存在歧义。因此记录 +0.41%/+0.70% 及原文解释，不擅自累加成跨规模累计提升，也不把数据天数写成实际训练墙钟天数。

**表 7：线上业务结果**

| 场景 | 模型指标 | 业务指标 |
|---|---|---|
| Feed Ads | ΔAUC +0.35% | ADSS +2.0% |
| E-Commerce | ΔAUC +0.51% | Order +1.66%，GMV +2.98% |
| Live Streaming | ΔUAUC +0.7% | Pay +1.4% |

电商正文进一步将 GMV 描述为人均预览支付 GMV，直播正文称收入增长，表格写 Pay。广告 ADSS 为 Advertiser Satisfaction Score；ADVV 也作为业务 KPI 提及，但表 7 未报告其数值。本文没有充分披露表 7 的 A/B 实验持续时间、流量比例、置信区间及显著性检验细节。

**表 8 的归属提醒**：论文还包含抖音/抖音极速版 Feed Recommendation 的在线表，但图注明确写收益由 **RankMixer-1B** 提供，不是 TokenMixer-Large。总体活跃天数 +0.2908%/+0.1968%、时长 +1.0836%/+0.9869% 等只能当作旧 RankMixer 的背景结果，不应加入本方法的效果汇总。表注称这些结果显著，也不能据此推断表 7 的所有指标均报告了同等检验。

### 3.3 Ablation Study (消融实验)

**表 5：4B Block 组件消融**

| 改动，相对完整模型 | ΔAUC |
|---|---:|
| 去掉 Global Token | -0.02% |
| 去掉 Mixing & Reverting | -0.27% |
| 去掉 Residual | -0.15% |
| 去掉 Internal Residual & AuxLoss | -0.04% |
| Pertoken SwiGLU → 共享 SwiGLU | -0.21% |
| Pertoken SwiGLU → Pertoken FFN | -0.10% |

最大退化来自移除 Mixing & Reverting，其次为取消 per-token 参数隔离。说明结构性语义对齐和异构参数化，比单独加一个 global token 的影响更大。跨层残差与 AuxLoss 是联合移除，不能拆分其独立贡献；同样不能把各消融损失相加当成总收益。

**表 6：SP-MoE 消融**

| 改动 | ΔAUC | 表中参数/FLOPs 变化 |
|---|---:|---:|
| 去掉 Shared Expert | -0.02% | 0% / 0% |
| 去掉 Gate Value Scaling | -0.03% | 0% / 0% |
| 去掉 Down-Matrix Small Init | -0.03% | 0% / 0% |
| SP-MoE → 标准 Sparse MoE | -0.10% | 0% / 0% |

在对齐总参数和激活参数条件下，标准 MoE 明显更差，支持 token 专属专家池的路由先验。表 6 的无参数/FLOPs 变化针对这些对照设置，不是说 shared expert 无须计算，也不是说整个 MoE routing 完全没有开销。

**表 9–11：纯模型、Normalization 与 Mixing Strategy**

| 附录实验 | 设置 | ΔAUC 或 DCN Gain |
|---|---|---:|
| 表 9：加前置 DCN | 150M / 500M / 700M | +0.09% / +0.04% / +0.00% |
| 表 10：Norm | Pre-Norm | baseline |
| 表 10：Norm | Post-Norm | 先 +0.01%，随后 NaN |
| 表 10：Norm | Sandwich-Norm | -0.03% |
| 表 11：Mixing | Vertical / Diagonal / Random | baseline / +0.00% / +0.00% |
| 表 11：Mixing | 只使用一半 raw tokens | -0.08% |

随着 backbone 变大，DCN 的增益消失，作者也描述 DHEN/LHUC 类碎片算子的收益可被大 backbone 吸收；只有 DCN 给出了这组具体量化证据。作者报告 Block MFU 可达 60%，不能直接写成全部端到端系统都达到 60%。

Post-Norm 的短暂更高效果没有转化成稳定可用模型。不同 mixing 切法效果相近，只要新 mixed token 接收来自全部原始 token 的信息；这支持重排方式的鲁棒性，不支持随意删除输入信息。

**表 12–14：Gate scaling 与 Small initialization**

| 稀疏配置 | α | 相对 4B dense 的 ΔAUC |
|---|---:|---:|
| 激活 2B / 总 4B，1:2 | 1 / 2 / 3 / 4 | -0.04% / -0.00% / -0.02% / -0.05% |
| 激活 1B / 总 4B，1:4 | 1 / 2 / 4 / 6 / 8 | -0.07% / -0.05% / -0.03% / -0.04% / -0.05% |

α 过大或过小都更差。1:2 最优 α=2 可以接近 dense；1:4 即使 α=4 仍有 -0.03% 退化。表 13 中，直接增大专家初始化方差代替 Gate Value Scaling 退化 -0.07%，不支持“只要把输出方差变大就行”的简单解释；但这一有限对照也不能证明作者的梯度更新解释是唯一机制。

| 表 14 配置，按原表 [up, gate, down] 值 | ΔAUC |
|---|---:|
| [1, 1, 1] | baseline |
| [1, 1, 0.01] | +0.03% |
| [1, 1, 0.1] | +0.02% |
| [0.01, 0.01, 0.01] | -0.10% |
| [0.01, 0.01, 1] | -0.01% |

只缩小 down 最好，全层缩小最差。具体初始化尺度定义存在前述源码不一致，应在复现前澄清。

![Figure 7a：1:2 SP-MoE 的负载分布](https://arxiv.org/html/2602.06563v2/img/loadBalance1-2-2.png)

![Figure 7b：1:8 SP-MoE 的负载分布](https://arxiv.org/html/2602.06563v2/img/loadBalance1-8-2.png)

作者认为 1:2 配置整体负载较均衡，不需要额外均衡损失；shared expert 总是激活，因此它比单个路由专家被调用更多是正常现象。1:8 时均衡变差，不能把“无须 load-balancing loss”推广到更高稀疏度。综合效果和 GEMM 占比，线上选择 ROI 最高的 1:2。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**最核心的架构启示是“残差不仅要 shape 相同，还要语义位置对应”。** 对 token 重排、分组、channel shuffle 一类网络，这个问题往往比是否使用 attention 更直接。Mixing/Reverting 的消融退化最大，支撑它不是纯工程布局技巧。

**异构特征可用专属参数，交互仍可保持规整计算。** Per-token SwiGLU/MoE 给不同语义位置专门容量，结合 grouped GEMM 保持 GPU 友好；表 5 的共享 SwiGLU 退化和表 6 的标准 MoE 退化分别提供了证据。

**深层训练稳定性与专家稀疏度需要一起设计。** Pre-Norm、长短残差、浅层辅助监督、down 小初始化和 gate scaling 共同限制初期不稳定，并改善稀疏专家更新。这些并非新发明的单项技术，贡献在于适配工业精排后形成可扩容组合。

**以 dense 效果为目标，再寻找稀疏 ROI。** 与直接增加专家数不同，本文先验证宽度/深度/隐藏扩張平衡扩容，再做细粒度稀疏。1:2 保持主表效果、FLOPs 约减半，是比仅报告更多总参数更有实际价值的证据。

**纯 backbone 和布局友好并行是系统性收益来源。** 小算子未必越多越好；当 backbone 足够强时，去除不再带来收益的前置模块，可以减少调度和访存瓶颈。Token Parallel 利用架构本身的布局变化，避免每层无谓恢复 batch-sharding，是可迁移的模型与系统协同设计。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确指出的限制**：1:4 有轻微效果损失，1:8 负载均衡变差，更高稀疏度下维持效果仍在探索。更稀疏会降低 GEMM 占比，端到端收益取决于模型规模与其他开销，并非激活比例越小 ROI 越高。大模型还需更多数据才能充分收敛。

**阅读者判断：复现信息不足。** 缺少完整任务 loss、辅助 loss、各规模 $T/H/D/L/n/E/k$ 配置、数据切分及初始化代码；源码中 Pre/Post-Norm 和初始化分布/尺度表述不一致。改进应提供精确 Block 伪代码、loss、配置表、参数/FLOPs 推导，以及 dense-to-sparse 是否迁移权重的明确说明。

**阅读者判断：规模收益与架构收益的归因不够完全。** 在线 baseline 分别是 RankMixer-1B/150M/500M，而新版达到 7B/4B/2B。更强的验证应同时做等总参数、等激活参数、等训练 FLOPs、等线上延迟预算比较；另做同架构规模扩容对照，区分架构与容量贡献。

**阅读者判断：Scaling Law 的定量证据较弱。** 作者给出了跨业务趋势，但缺少标准化拟合、误差条、完整计算预算和数据规模网格。建议联合扫描参数量、数据量和训练 compute，识别 compute-optimal 的配置；同时按业务统计线上模型更新延迟和成本，而不仅看离线 AUC。

**阅读者判断：稀疏专家设计可能限制跨组知识共享。** Token 专属专家池提供有效先验，却可能增加重复学习或限制跨语义泛化。可验证的方向是在固定总参数和激活预算下，比对“token 专属池”“全局池”“专属池加少量跨 token 共享专家”，重点观察冷启动、长尾特征和高稀疏度。

**阅读者判断：Gate Scaling 的机制尚未充分分离。** α 放大专家梯度，也改变前向分支尺度，并与 Adagrad、自适应状态、RMSNorm 和初始化互动。可加入只改反向梯度而保持前向输出不变的对照，以及不同优化器、expert 激活频率统计，检验“激活概率倒数补偿”是否足以解释收益。

**阅读者判断：工程收益应拆分并报告端到端预算。** 现有结果来自不同 batch 和优化组合，不能组合相乘。建议统一硬件、模型、流量条件，披露 P50/P99 延迟、吞吐、显存、通信量、功耗和量化误差；特别检查小 batch 与高稀疏度时的路由/permute 成本占比。

**最终结论**：这篇论文值得作为“工业精排模型如何扩容”的实践样本阅读。最可靠的可迁移要点是语义对齐残差、异构 per-token 参数化、深层稳定训练与硬件友好的稀疏执行；15B 离线/7B 在线和业务提升证明其在字节场景中的可用性，但不等于所有平台、数据规模和推理预算都能照搬获益。
