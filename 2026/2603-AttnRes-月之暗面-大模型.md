# Attention Residuals

> **Authors**: Kimi Team；Guangyu Chen、Yu Zhang、Jianlin Su 为共同贡献作者，其余作者为 Weixin Xu, Siyuan Pan, Yaoyu Wang, Yucheng Wang, Guanduo Chen, Bohong Yin, Yutian Chen, Junjie Yan, Ming Wei, Y. Zhang, Fanqing Meng, Chao Hong, Xiaotong Xie, Shaowei Liu, Enzhe Lu, Yunpeng Tai, Yanru Chen, Xin Men, Haiqing Guo, Y. Charles, Haoyu Lu, Lin Sui, Jinguo Zhu, Zaida Zhou, Weiran He, Weixiao Huang, Xinran Xu, Yuzhi Wang, Guokun Lai, Yulun Du, Yuxin Wu, Zhilin Yang, Xinyu Zhou。
> **Affiliation**: 月之暗面 Kimi 团队。主源码署名为 Kimi Team，代码位于 MoonshotAI 官方组织；未逐一披露作者个人机构。
> **Venue**: arXiv preprint / Technical Report，2026；本版本未提供已正式发表的会议或期刊信息。
> **Links**: [arXiv](https://arxiv.org/abs/2603.15031v1) | [Code](https://github.com/MoonshotAI/Attention-Residuals)
> **发表日期依据**: arXiv 首次提交于 2026-03-16，当前所读版本为 v1；文件年月按首次提交日期命名。
> **正文来源**: `/data/workspace/arxiv_papers/src/2603.15031/main.tex` 及其递归引用的 23 个 `.tex` 文件，包含全部正文、表格、图源和两个附录；源码成功获取，未降级到 PDF，未编译或执行源码。
> **图片来源**: https://arxiv.org/html/2603.15031 ，页面标识为 v1，但 HTML 转换不完整，标题为 Untitled Document，未提供论文 Figure 图片链接。因此只根据同版本源码的图注和绘图数据作文字描述，不虚构图片 URL。
> **完整性**: 已覆盖摘要、引言、动机、方法、训练与推理系统设计、全部主要实验、消融、分析、讨论、相关工作、结论、作者贡献和推理 I/O 附录；24 个引用文件无缺失。正文完整；原始图片链接不可用。部分超参数、评估细节和测时条件原文未独立报告，文中注明。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：标准 PreNorm Transformer 的残差连接不只负责传梯度，也负责把之前所有子层输出按固定权重 1 相加。随着深度增加，累积状态越来越大，较早的表示被混在一起，后面的层无法按当前 token 的需要重新选择历史表示，作者称之为 PreNorm dilution（PreNorm 稀释）。

**Method（方法）**：Attention Residuals（AttnRes）把“所有层一视同仁地累加”换成“对历史层输出做深度方向 softmax 注意力”。每层仅需一个可学习的伪查询向量，并用历史输出本身作为 key/value；Block AttnRes 进一步把历史层压缩成约 8 个块摘要，控制分布式训练和推理开销。相较 DenseFormer 的静态混合，它的权重依赖输入；相较 mHC 的多流递推，它直接访问历史层或块表示。

**Results（效果）**：在五个 194M–528M 激活参数的 MoE 规模上，Full 与 Block 均降低验证 loss；作者基于拟合曲线报告 Block 相当于 baseline 使用约 1.25 倍训练计算。在 48B 总参数、3B 激活参数的 Kimi Linear 上，使用 1.4T-token recipe 后，15 个下游任务中 14 项提高、1 项持平，GPQA-Diamond 从 36.9 到 44.4，HumanEval 从 59.1 到 62.2。作者报告优化后流水线训练开销低于 4%、典型推理延迟开销低于 2%，但没有给出覆盖所有硬件与负载的测时矩阵。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

整体流程是：token embedding → 保存历史层输出或历史块摘要 → 每个 attention / MLP 子层之前计算深度注意力 → 得到该子层输入 → 执行原有 KDA、MLA 或 MoE 变换 → 更新当前块部分和 → 最后聚合全部块表示。

原文把一个 self-attention 和一个 MLP 分别计作一个 **layer（子层）**，因此 $L$ 个子层对应 $L_b=L/2$ 个 Transformer blocks。不要把“Transformer block”与“AttnRes block”混为一谈：前者通常是 attention+MLP，后者是若干子层的残差聚合分组。

批输入为 $B\times T\times d$，其中 $B$ 是 batch size，$T$ 是序列长度，$d$ 是 hidden dimension。公式按单 token 展示，每个历史表示是 $d$ 维；注意力沿深度 source 轴计算，不在这里混合不同 token。它替换 residual merge，而不是替换序列方向的 KDA/MLA attention。

> **Figure 1：整体结构**。三个面板分别展示标准固定累加、Full 对全部历史层选择性聚合，以及 Block 对分块摘要聚合。Block 用块内求和换取历史状态与跨阶段通信从 $O(Ld)$ 降到 $O(Nd)$。HTML 未提供可用图片链接。

48B 主模型沿用 Kimi Linear：27 个 Transformer blocks，即 54 个子层；KDA 与 MLA 以 3:1 比例交错，后接 MoE。每个 token 路由到 256 个 routed experts 中的 8 个，另有 1 个 shared expert。AttnRes 每组包含 6 个子层，得到 9 个块，连同 embedding 共 10 个最终深度来源。论文没有在本文独立列出该大模型的全部 hidden/head 维度。

### 2.2 Core Modules (核心模块详解)

**模块 A：把残差看成深度信息聚合**

标准递推展开为：

```math
h_l=h_{l-1}+f_{l-1}(h_{l-1})
    =h_1+\sum_{i=1}^{l-1}f_i(h_i).
```

$h_l\in\mathbb R^d$ 是进入第 $l$ 个子层的状态，$h_1$ 是 embedding，$f_i$ 为第 $i$ 个子层的变换。所有历史贡献的系数都为 1。这里 $f_i$ 包含对应子层的常规归一化和 attention/MLP 运算，不表示额外添加一个新网络。

**直觉理解**：传统残差相当于每次都喝一杯“所有之前层输出混在一起的水”，不能单独取回某一层的成分。AttnRes 保存可重新访问的来源，让不同层选择不同配方。

标准残差的 identity path 有利于梯度传播，但不能据此断言 AttnRes 保留完全相同的单位梯度通路。AttnRes 的加权输出还包含权重对输入的导数；本文提供的是训练动态证据，而非任意深度下稳定性的完整定理。

**模块 B：Full Attention Residuals**

功能是对全部历史子层输出进行 token-specific 的选择。输入为 $l$ 个 $d$ 维来源；输出仍为 $h_l\in\mathbb R^d$。

```math
v_0=h_1,\qquad v_i=f_i(h_i)\quad(1\le i<l),
\qquad q_l=w_l\in\mathbb R^d,\qquad k_i=v_i.

s_{i\to l}=w_l^\top\operatorname{RMSNorm}(v_i),
\qquad
\alpha_{i\to l}=\frac{\exp(s_{i\to l})}
{\sum_{j=0}^{l-1}\exp(s_{j\to l})},
\qquad
h_l=\sum_{i=0}^{l-1}\alpha_{i\to l}v_i.
```

$w_l$ 是第 $l$ 层的可学习 pseudo-query（伪查询），不是从当前 hidden state 投影得到的动态 query。$v_i$ 同时作为 key 与 value，但 **仅 key 路径经过 RMSNorm，value 不归一化**。$s$ 是打分，$\alpha$ 非负且对来源求和为 1。原文公式没有额外的 $1/\sqrt d$ 因子，不应自行补上。

**直觉理解**：query 表示“这一层喜欢什么类型的历史信息”，每个历史来源是否符合偏好由它当前 token 的表示决定。因此 query 虽然是静态参数，注意力权重依然是 input-dependent。RMSNorm 防止某层仅因向量幅度大就获得高权重；softmax 让不同来源竞争有限的概率质量。

每层额外增加一个 $d$ 维 query 和一个 RMSNorm，参数相对整个模型很小。逐 token 全模型算术量为 $O(L^2d)$，历史状态为 $O(Ld)$；完整 batch 还需乘 $BT$。普通不重计算训练已保存这些输出，因此历史状态可能与反向激活重合，但 activation checkpointing 与 pipeline parallelism 下不能把额外存储/通信当作零。

**模块 C：Block Attention Residuals**

功能是保留长期深度访问，同时把历史层输出压缩为少量块摘要。将 $L$ 个子层分为 $N$ 个连续块，每块约 $S=L/N$ 个子层；最后一个块可以较短。

```math
b_0=h_1,\qquad
b_n=\sum_{j\in\mathcal B_n}f_j(h_j),
\qquad
b_n^r=\sum_{j\in\mathcal B_n\text{ 的前 }r\text{ 个子层}}f_j(h_j).
```

$\mathcal B_n$ 是第 $n$ 块子层索引集合，$b_n$ 是完成块的摘要，$b_n^r$ 是当前块前 $r$ 层的部分和。块摘要不是“进入该块的 hidden state 加所有输出”，而是该块内部子层输出的和；embedding 单独保存。

第 $n$ 块第 $r$ 个子层可访问：

```math
\mathcal V_{n,r}=\begin{cases}
\{b_0,b_1,\ldots,b_{n-1}\},&r=1,\\
\{b_0,b_1,\ldots,b_{n-1},b_n^{r-1}\},&r\ge2.
\end{cases}
\qquad
h_l=\sum_{v\in\mathcal V_{n,r}}
\frac{e^{w_l^\top\operatorname{RMSNorm}(v)}}
{\sum_{u\in\mathcal V_{n,r}}e^{w_l^\top\operatorname{RMSNorm}(u)}}v.
```

$u,v$ 遍历实际可用来源，$l$ 是当前子层的全局编号。第一层没有当前块部分和，不能人为加入一个零向量作为 softmax 来源。每完成一个子层就把 $f_l(h_l)$ 累加到当前块部分和；块完成后将其保存到历史列表。最终输出聚合全部完成块与 embedding。

**直觉理解**：历史文件夹只保留每个文件夹的摘要，当前文件夹用一个不断更新的草稿。这里“块内标准累加”只描述摘要更新，不代表块内子层完全不使用深度注意力；每个子层仍重新混合历史摘要和当前草稿。

历史状态/跨阶段来源数量降为约 $N$。按每个子层对约 $N$ 来源打分，整体注意力算术量应记作 $O(LNd)$；原文某处写成 $O(N^2)$，需把块大小视为常量才可这样简写。$N=L$ 恢复 Full；原文说 $N=1$ 接近标准残差，但由于 embedding 仍被独立 softmax 混合，不能理解成严格等价于单位权重求和。

> **Figure 2：Block 伪代码**。维护 `blocks`（包含 embedding 的历史块列表）和 `partial_block`，在 attention 与 MLP 前分别调用深度聚合，完成边界后开始新的部分和。该图是伪代码，不是无需处理初始化、末端聚合和边界索引的完整实现。

**模块 D：跨阶段缓存与两阶段推理**

流水线训练中，若每次转换阶段都重发全部历史块，就会出现冗余通信。设物理阶段数 $P$，每物理阶段虚拟阶段数 $V$，总 chunk 数 $C=PV$，平均每 chunk 产生 $N_p$ 个块表示：

```math
\mathrm{Comm}_{\rm naive}=\frac{C(C-1)}2N_pd,
\qquad
\mathrm{Comm}_{\rm cached}
=\frac{P(P-1)}2N_pd+(V-1)P^2N_pd.
```

这些是论文简化假设下的逐 token 通信元素数，不是字节；需乘数据精度和 token 数才能得到实际通信量。接收阶段缓存之前收到的块，后续虚拟阶段只传增量，峰值转换开销从 $O(C)$ 降到 $O(P)$。块边界不必与物理阶段边界对齐。

> **Figure 3：流水线通信**。示例为 4 个物理阶段、每阶段 2 个虚拟阶段；第二轮复用已收到块，消除 6 次冗余块传输。正文报告优化后开启 pipeline 的端到端训练开销低于 4%。

推理时，所有块内层的 $w_l$ 提前已知，可以批量读历史块。Phase 1 用 $Q\in\mathbb R^{S\times d}$ 对历史 $K,V\in\mathbb R^{n\times d}$ 并行计算；Phase 2 随子层执行顺序计算当前部分和的注意力，再用 online softmax 精确合并。

对两个来源集合 $A,B$，使用以下稳定统计表达，避免把归一化输出与未归一化分子混淆：

```math
m_A=\max_{i\in A}s_i,\quad
Z_A=\sum_{i\in A}e^{s_i-m_A},\quad
U_A=\sum_{i\in A}e^{s_i-m_A}v_i,
\qquad m=\max(m_A,m_B),

h=\frac{e^{m_A-m}U_A+e^{m_B-m}U_B}
{e^{m_A-m}Z_A+e^{m_B-m}Z_B}.
```

$m$ 是稳定计算的最大 logit，$Z$ 是指数和，$U$ 是未归一化加权分子。**直觉理解**：先批量算“旧档案”的贡献，再把“新草稿”加入同一个 softmax，结果与一次性对全部来源计算一致，不是对两个 attention 输出简单取平均。

长上下文 prefill 还需保存 $NTd$ 个元素。论文示例 128K token、8 块约 15GB，沿序列在 tensor parallel 设备分片后约 1.9GB/设备，再用 16K chunked prefill 降到低于 0.3GB/设备。这些是特定配置示例，不是仅给定 token 数与块数就能推出的普遍容量。

### 2.3 Training Strategy (训练策略)

**Loss Function**：AttnRes 改的是架构中的残差聚合，本文没有提出独立的 AttnRes 辅助 loss。作为语言模型预训练，可用下式解释常规 next-token objective，但这不是论文另外给出的新损失公式：

```math
\mathcal L_{\rm LM}(\theta)
=-\frac1M\sum_{t\in\mathcal I}\log p_\theta(x_{t+1}\mid x_{\le t}).
```

$\theta$ 包含 backbone、query 与 norm 参数，$\mathcal I$ 是参与 loss 的预测位置，$M=|\mathcal I|$。**直觉理解**：通过预测下一个 token 的梯度，同时学习“子层做什么”与“子层应该读取哪些历史信息”。MoE 辅助目标及其系数本文未重新列出，应按原 Kimi Linear recipe 核实；不能默认完全没有辅助项。

**初始化关键点**：所有 $w_l$ 初始化为零，使初始 logit 为零、来源权重均匀，避免训练波动。均匀权重得到的是平均，不是原来各系数为 1 的残差和；不能声称初始化完全保持 baseline 函数。

**小规模 scaling 训练**：8192-token context、cosine learning rate schedule，各规模组共享 baseline 选出的超参数。主表学习率与 batch size 见实验设置。

**48B 主模型**：Muon optimizer，WSD（Warmup–Stable–Decay）schedule，4096-token context，全局 batch 为 8M tokens。先训练 1T tokens，再约 400B 高质量 tokens mid-training；之后继续扩到 32K context。MLA 使用 NoPE，作者说明无须 YaRN 或 attention temperature rescaling。具体学习率数值、阶段细分比例、mid-training 数据配比、扩长额外 token 数本文未独立报告。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集与预处理**：训练数据沿用 Kimi Linear / Moonlight recipe；本文未列完整语料组成、过滤规则、验证集规模或拆分比例。小规模训练 token 数为 38.7B–119.0B，大模型 recipe 为约 1.4T，再进行 context extension。缺失这些细节会限制独立复现，不能编造一个公开训练数据集。

**模型配置**：下表为原文 scaling 主表（Table 2）的配置。激活参数不含 embedding；batch size 沿用原表口径，表注只说明 context 为 8192，未独立明确 batch 单位。

|激活参数|训练 tokens|Transformer blocks $L_b$|heads $H$|$d_{model}$|每 expert $d_{ff}$|学习率|batch size|
|---|---:|---:|---:|---:|---:|---:|---:|
|194M|38.7B|12|12|896|400|2.99e-3|192|
|241M|45.4B|13|13|960|432|2.80e-3|256|
|296M|62.1B|14|14|1024|464|2.50e-3|320|
|436M|87.9B|16|16|1168|528|2.20e-3|384|
|528M|119.0B|17|17|1264|560|2.02e-3|432|

**评价指标**：验证 loss 越低越好。下游采用原文报告的百分制任务分数，越高越好；不同 benchmark 并非同一种统计量，例如代码通常使用 pass@1。本文把详细 shot/prompt/评分协议交给 Kimi Linear 参考文献，未逐项列全，因此这里不凭 benchmark 名称猜 shot 数。

**Baselines 与公平性**：标准 PreNorm Kimi Linear 为主要对照，核心结构和训练 recipe 不变；另与 DenseFormer、mHC / mHC(-lite)、窗口化深度访问比较。消融固定相同超参数与计算预算；没有多随机种子误差条。mHC 与 mHC-lite 名称在主表/讨论中有混用，应保留原文写法，不视为完全相同的实现。

### 3.2 Main Results (主实验结果)

**Scaling：五个规模的实测 loss（Table 2）**

|激活参数|Baseline|Block AttnRes|Full AttnRes|mHC(-lite)|Block loss 减少|Full loss 减少|
|---|---:|---:|---:|---:|---:|---:|
|194M|1.931|1.909|**1.899**|1.906|0.022|0.032|
|241M|1.895|1.875|1.874|**1.869**|0.020|0.021|
|296M|1.829|1.809|**1.804**|1.807|0.020|0.025|
|436M|1.766|1.746|**1.737**|1.747|0.020|0.029|
|528M|1.719|1.693|**1.692**|1.694|0.026|0.027|

最后两列为阅读者计算的绝对 loss 减少。Full 比标准 residual 五项均好，但并非五项都优于 mHC(-lite)：241M 时 1.874 高于 1.869。Block 与 mHC 接近，也不是所有规模获胜。最大规模 Full–Block 仅差 0.001，相当于 Block 保留了 $(1.719-1.693)/(1.719-1.692)=96.3\%$ 的绝对 loss 改善；这是单点计算，不能推广为所有规模都保留 96.3%。

> **Figure 4：Scaling curves**。计算预算实际点约为 0.6916、1.0405、1.6937、3.3528、5.5974 PFLOP/s-days。Full/Block 曲线均低于 baseline，斜率相近。

作者展示的四舍五入拟合为：

```math
\mathcal L_{\rm base}=1.891C^{-0.057},\qquad
\mathcal L_{\rm block}=1.870C^{-0.058},\qquad
\mathcal L_{\rm full}=1.865C^{-0.057}.
```

$C$ 是 PFLOP/s-days 计算预算，$\mathcal L$ 是 validation loss。图源精确系数分别为 $(1.8908,0.0565)$、$(1.8699,0.0578)$、$(1.8645,0.0572)$。作者在约 5.6 预算处按拟合报告 Block 1.692、baseline 1.714，与实测主表的 1.693 / 1.719 不同，不能混用。

“1.25 倍计算优势”是达到相同拟合 loss 所需预算的比例，近似意味着 20% 预算节省，不是 loss 减少 25%，也不是实际端到端训练加速 25%。五个规模的指数接近，更像降低相同预算下的 loss，而非证明更强的 scaling exponent。

**48B 下游结果（Table 3）**

|任务|Baseline|Block AttnRes|绝对提升（百分点）|
|---|---:|---:|---:|
|MMLU|73.5|74.6|+1.1|
|MMLU-Pro|52.2|52.2|0.0|
|GPQA-Diamond|36.9|44.4|+7.5|
|BBH|76.3|78.0|+1.7|
|ARC-Challenge|64.6|65.7|+1.1|
|HellaSwag|83.2|83.4|+0.2|
|TriviaQA|69.9|71.8|+1.9|
|GSM8K|81.7|82.4|+0.7|
|MGSM|64.9|66.1|+1.2|
|Math / Minerva Math|53.5|57.1|+3.6|
|CMath|84.7|85.1|+0.4|
|HumanEval|59.1|62.2|+3.1|
|MBPP|72.0|73.9|+1.9|
|CMMLU|82.0|82.9|+0.9|
|C-Eval|79.6|82.5|+2.9|

表中变化是百分点，不是相对百分比。例如 GPQA 的相对提升为 $(44.4-36.9)/36.9\times100\%=20.3\%$，HumanEval 约 5.25%，均为阅读者计算。原文摘要“所有任务改善”应以表格为准解释为“均不退步”，因为 MMLU-Pro 持平。多步推理和代码任务提升较大，符合作者关于深度信息流有利于组合推理的假设，但尚不是该机制的因果证明。

**训练动态（Figure 5）**

图源 1T-token 阶段的最终 validation loss 为 baseline 1.1734、Block 1.1551，减少 0.0183；与小规模 scaling loss 不在同一设置下，不能直接横向比较。baseline 最后一个 Transformer block 的输出幅度为 12.15，Block 为 1.91；Block 呈分组周期性波动，不是所有层数值完全相等。梯度幅度也更均匀，但仍有层间差异。

> **Figure 5：动态证据**。三个面板分别为 loss 随训练步变化、输出幅度随深度变化、梯度幅度随深度变化。改善尤其在 decay 阶段扩大，支持“减少残差累积稀释”的解释；单组曲线不构成所有网络深度的稳定性保证。

**系统成本（Table 1、Figure 3 与附录）**

原表仅统计每 token、每子层的 residual mechanism I/O，排除 $f_l$ 内部 attention/MLP 运算。典型设定为 $L=128,N=8,S=16,m=4$。

|机制|每子层 total I/O|典型值|
|---|---|---:|
|标准 residual|$3d$|$3d$|
|mHC|$(8m+2)d+2m^2+4m$|约 $34d$|
|Full，两阶段调度|$(S+N)d$|$24d$|
|Block，两阶段调度|$(N/S+5)d$|$5.5d$|

Block 比标准 residual 的该局部 I/O 多约 83.3%，但比 mHC 少约 83.8%；二者都是阅读者计算，不代表整个模型的延迟变化。作者端到端推理开销低于 2% 不与这里冲突，因为 attention/MLP 占了大量总体工作，并且存在融合与重叠。附录解释 Full 的分组仅是调度优化，不进行来源压缩，因此它仍需要保存全部历史层。

### 3.3 Ablation Study (消融实验)

原文 Table 4 在 436M、16 个 Transformer blocks、16 heads 配置上进行，即按本文定义有 32 个子层。图注称“16-layer model”，容易与方法中的 $L$ 计数混淆。

|变体|验证 loss|相对对应默认设置|
|---|---:|---|
|PreNorm baseline|1.766|参考|
|DenseFormer|1.767|比 baseline 高 0.001|
|mHC|1.747|比 baseline 低 0.019|
|Full AttnRes|1.737|比 baseline 低 0.029|
|Full + input-dependent query|**1.731**|比 Full 低 0.006|
|Full + input-independent mixing|1.749|比 Full 高 0.012|
|Full + sigmoid|1.741|比 Full 高 0.004|
|Full 不使用 key RMSNorm|1.743|比 Full 高 0.006|
|SWA：embedding + 最近 8 层|1.764|比 baseline 仅低 0.002|
|Block，$S=4$|1.746|比 baseline 低 0.020|
|Block + 16-head 深度注意力|1.752|比 Block 高 0.006|
|Block 不使用 key RMSNorm|1.750|比 Block 高 0.004|

最重要的信号是：仅增加跨层连接不够，**内容相关混合比静态系数更重要**；只看最近 8 层几乎没有效果，说明远程历史访问有价值。Sigmoid 的独立门控不如 softmax 的来源竞争，但消融差值较小且无误差条，不宜把其机制解释当作已证明结论。

动态 query 获得最佳 loss，却需要每层 $d\times d$ 投影，并依赖当前 hidden state，破坏提前批量查询的系统优势。默认静态 pseudo-query 并非追求最高表达力，而是准确率、参数量和调度成本的折中。Multihead 的退化仅表明这组配置中未获益，不证明所有任务都应共享通道混合权重。

> **Figure 6：块大小扫描**。$S=1$ 是 Full，loss 1.737；$S=2,4,8,16,32$ 分别为 1.746、1.746、1.748、1.753、1.757。正文把 2/4/8 概括为“接近 1.746”，精确读数以图源为准。更粗块逐渐损失表达力，但 $S=32$ 仍不严格等于 baseline 的 1.766。

**补充分析：最优架构与学习到的连接**

Figure 7 固定约 $6.5\times10^{19}$ FLOPs、$2.3\times10^8$ 激活参数，扫描 25 个配置：$d_{model}/L_b\in\{15,30,45,60,75\}$，$H/L_b\in\{0.3,0.4,0.5,0.6,0.7\}$，并固定每 expert 扩展比约 0.45。AttnRes 每个单元都降低 loss，差值 0.019–0.063；baseline 最优在 $(60,0.3)$，loss 1.847，AttnRes 在 $(45,0.3)$，loss 1.802。固定预算下它更偏好深而窄，但更多顺序层可能增加延迟，不能直接变成部署建议。

Figure 8 按 token 平均显示 16 个 attention、16 个 MLP 的深度注意力：有局部依赖、embedding 长期保留与一些非局部跳连，Block 保留这些主要模式。例如 Full pre-attention 第 16 个 attention 层对 source 27 权重 0.596、source 1 为 0.145，展示局部与远程来源并存。平均图不能揭示每个 token 的具体选择，也不能直接证明特定语义功能。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把 residual 从“梯度高速路”重新看成“深度 mixer”**：这是最有价值的视角。序列方向、专家路由都已使用内容相关权重，深度方向仍长期使用固定求和；AttnRes 在不改 attention/MLP 主体的情况下填补这一缺口。

**表达力与系统设计协同**：静态 query 并不导致静态权重，却允许提前批处理；Block 用少量摘要保留长期访问；跨阶段缓存避免历史重复传输。这三个选择不是孤立技巧，而是共同使改进可用于大规模训练与部署。

**证据覆盖较完整**：包含 scaling、48B 下游、组件消融、训练动态、架构扫描与 I/O 推导。尤其 Full 和 Block 的差距随规模缩小，给“约 8 块即可实用”提供了比单一小模型更多的支持。

**统一理论视角（Table 5、Figure 9）**：用深度 mixing matrix 表示 $h_l=\sum_{i<l}M_{i\to l}v_i$。标准 residual 是全 1 因果三角矩阵；Highway 是门控乘积；mHC 的有效权重包含多流 transition 的乘积；AttnRes 用归一化 kernel 直接生成输入相关 mixing。作者将这些对应为时间方向 recurrence / linear attention 与 softmax attention 的深度类比。这是形式分析，不是说 AttnRes 消除了 Transformer 子层之间的顺序执行。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确讨论的局限**：Full 在重计算和 pipeline 下需要保留、传输全部历史层输出；Block 牺牲了块内逐层来源选择。动态 query 更强但贵；更深架构可能增加延迟。更细分块、更强且内存友好的深度 attention 是作者提出的未来方向。

**阅读者推断：复现与统计证据仍不足**。本文未独立列全 data mixture、validation 构成、shot/prompt、学习率与系统测时条件，也无重复种子/置信区间。可验证改进是公布完整配置，并在多种 seed、不同 GPU、batch、context 和 decode 长度下报告质量与端到端吞吐；尤其需要判断 0.001–0.006 loss 差值的统计可靠性。

**阅读者推断：架构泛化需再验证**。大模型证据集中于 Kimi Linear hybrid MoE，scaling 激活参数上限为 528M。应在 dense、标准 full-attention Transformer、不同 expert routing 和更大规模上重复对照，并测试继续训练既有 checkpoint 是否可平稳替换。零 query 初始平均与标准残差和不同，因此不能默认是无需再训练的 checkpoint 插件。

**阅读者推断：分块摘要仍有信息压缩**。完成块内所有子层对未来层共享同一个块权重；需要访问其中一个特定子层时可能不够精细。可测试非均匀块边界、少量关键层独立保存、块内多个摘要，并在相同历史存储预算下与 Full、Block、SWA 比较，避免只靠增大 cache 获益。

**阅读者推断：动态 query 是有价值的下一步**。可尝试低秩 query、按块共享 query 投影或少量条件修正，比较能否接近 1.731 的消融结果又保留可并行部分。这是研究建议，本文未验证。

**需要审慎理解的理论表述**：softmax 聚合是历史 value 的凸组合，因而其范数不超过同一组 value 的最大范数，但这不保证网络生成的全部 value 随深度有统一上界。类似地，原文关于 Full 的“rank-$L$”及 Block 的“rank 在 $N$ 到 $N+S$”讨论，需区分普通矩阵 rank、semiseparable rank 和有效来源自由度；不能直接当作已严格证明的通用秩界。论文所展示的是更灵活的深度 mixing 与训练动态改善。

**最值得带走的结论**：AttnRes 的价值不在“再加一个 attention”本身，而在让每个子层按 token 内容重选历史计算结果，并用分块、静态伪查询和精确两阶段调度把这件事变得可部署。对于迁移到生成式推荐等任务，深度 mixer 可以作为候选架构改造，但推荐指标、线上收益与推理开销均尚无本文证据，需要独立实验，不能由语言模型结果直接外推。
