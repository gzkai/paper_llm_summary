# OneRec-V2 Technical Report

> **Authors**: OneRec Team；Guorui Zhou, Hengrui Hu, Hongtao Cheng, Huanjie Wang, Jiaxin Deng, Jinghao Zhang, Kuo Cai, Lejian Ren, Lu Ren, Liao Yu, Pengfei Zheng, Qiang Luo, Qianqian Wang, Qigen Hu, Rui Huang, Ruiming Tang, Shiyao Wang, Shujie Yang, Tao Wu, Wuchao Li, Xinchen Luo, Xingmei Wang, Yi Su, Yunfan Wu, Zexuan Cheng, Zhanyu Liu, Zixing Zhang, Bin Zhang, Boxuan Wang, Chaoyi Ma, Chengru Song, Chenhui Wang, Chenglong Chu, Di Wang, Dongxue Meng, Dunju Zang, Fan Yang, Fangyu Zhang, Feng Jiang, Fuxing Zhang, Gang Wang, Guowang Zhang, Han Li, Honghui Bao, Hongyang Cao, Jiaming Huang, Jiapeng Chen, Jiaqiang Liu, Jinghui Jia, Kun Gai, Lantao Hu, Liang Zeng, Qiang Wang, Qidong Zhou, Rongzhou Zhang, Shengzhe Wang, Shihui He, Shuang Yang, Siyang Mao, Sui Huang, Tiantian He, Tingting Gao, Wei Yuan, Xiao Liang, Xiaoxiao Xu, Xugang Liu, Yan Wang, Yang Zhou, Yi Wang, Yiwu Liu, Yue Song, Yufei Zhang, Yunfeng Zhao, Zhixin Ling, Ziming Li。
> **Affiliation**: 快手（Kuaishou），OneRec Team；论文首页标注 © 2025 Kuaishou，未逐一给出作者机构对应关系。
> **Venue**: arXiv preprint / 技术报告，2025；获取的元数据未报告正式会议或期刊信息。
> **Links**: [arXiv](https://arxiv.org/abs/2508.20900) | [本次阅读版本 v4](https://arxiv.org/abs/2508.20900v4)。所读正文及 abs 页面未提供可核实的代码仓库链接。
> **发表日期依据**: 首次提交为 2025-08-28，故归档至 `2025/2508`；本次阅读 v4，修订日期 2025-10-28。
> **正文来源**: `/data/workspace/arxiv_papers/pdf/2508.20900v4.pdf`，共 28 页，通过 pdfplumber 提取。优先尝试 `/src/`、`/e-print/`，但下载在 1 MiB 处截断，续传遇到 HTTP 429，无法获得完整源码，故降级 PDF。
> **图片来源**: https://arxiv.org/html/2508.20900v4 ，仅用于提取图号、图注和真实图片链接，未作为正文来源。Figure 2、5、7 有可提取的 img 链接；其他关键图采用 PDF 图注及可确认内容作文字说明。
> **完整性**: 已完整读取 28 页，覆盖摘要、引言、方法、预训练实验、强化学习、线上实验、结论、参考文献和附录 A–D。PDF 公式的上下标及部分图内文字存在抽取错位，结合版面、正文定义核对；无缺失章节。图片链接可用性与正文完整性分开记录。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：工业生成式推荐中，用户历史可能有数百至数千个 token，但单个目标物品仅有三个 semantic ID（语义标识）。OneRec-V1 的 Encoder–Decoder 将大量算力用在不直接计算预测损失的上下文编码上；仅靠 reward model（奖励模型）进行 RL，又受到额外采样成本和代理奖励偏差的限制。

**Method（方法）**：OneRec-V2 将长上下文变成轻量处理、跨层共享的静态 K/V，只让短目标序列经过深层 Lazy Decoder；后训练则用按视频时长归一化的真实观看反馈构造正负样本，并通过 GBPO 稳定策略梯度。区别于直接把历史拼进标准 Decoder-only，这一设计仍保留 cross-attention，但去掉重型 encoder 和每层重复的 K/V 投影。

**Results（效果）**：1B 模型在原文表 2 中将每样本训练计算从 296.36 降到 18.89 GFLOPs，而平均 token loss 为 3.28 对 3.27；规模扩到 8B 后 loss 降到 3.19。对 OneRec-V1 的主要线上实验中，快手和极速版 App Stay Time 相对提升分别为 0.467% 和 0.741%。

**阅读重点**：本报告最值得借鉴的是“长历史轻处理，短决策重计算”的算力分配，以及从 ratio clipping 转向负样本梯度幅度控制。收益不代表没有生态代价：关闭缓存、全部请求 OneRec-V2 的额外实验中，冷启动视频曝光下降约 37%–45%。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

整体路径为：用户静态特征、短期行为和长期行为 → Context Processor（上下文处理器） → 共享 K/V → Lazy Decoder 的交叉注意力、因果自注意力和 FFN/MoE → 三个语义 ID → 目标物品推荐。

![Figure 2：OneRec-V2 整体架构和后训练偏好对齐流程](https://arxiv.org/html/2508.20900v4/v2-framework.png)

Figure 2 左侧为生成模型，右侧为真实曝光反馈和奖励模型参与的偏好对齐。最终 Section 4 的主要线上部署仅使用 User Feedback Signals，以降低系统复杂度，不应把图中的混合奖励框架当作线上最终配置。

> **Figure 4**：静态、短期和长期三路特征经线性映射或 embedding lookup 形成上下文；Context Processor 输出 K/V。每个 Lazy Decoder Block 依次执行无 K/V 投影的交叉注意力、因果自注意力和前馈网络。HTML 未提供该图的可提取 img 链接，因此不猜测图片 URL。

**输入与维度**：上下文长度记为 $T=N_s+T_{short}+T_{long}$；预训练架构对比约为 512，主要线上部署约为 3000。目标物品由 tokenizer 生成 $[s_1,s_2,s_3]$；teacher forcing 输入为 $[BOS,s_1,s_2]$，隐状态形状为 $3\times d_{model}$。它是在一个物品内部自回归生成三个 token，不是生成三件物品。

**为什么还叫 Decoder-only**：名称强调去除重型上下文 encoder，但其条件信息仍经独立 Context Processor 和 cross-attention 进入。它不是 GPT 式把上下文和目标一起逐层自注意力处理的标准 Decoder-only。

### 2.2 Core Modules (核心模块详解)

**模块一：按时间组织曝光，只对最新物品计算损失**

- **功能**：避免重复监督历史物品，以及按完整用户序列组织数据可能带来的跨用户时间泄漏。
- **输入**：按曝光时间到达的用户历史与当前曝光物品。
- **输出**：历史作为条件，当前目标的三个语义 token 作为监督。
- **关键规则**：损失只作用于最新曝光物品；历史 token 不重复参与 next-token prediction（下一 token 预测）。
- **直觉理解**：历史是“做这一次决策时已经知道的信息”，不是每次都要重新回答的训练题。

原文 Figure 3 对比了逐曝光重复监督、完整用户文档和 newest-impression-only 三种组织。需要区分：不直接对历史计算损失，不等于历史没有价值或对训练没有梯度影响。

**模块二：Context Processor 与跨层 K/V 共享**

- **功能**：将异构用户特征统一为可以直接供 cross-attention 读取的轻量上下文，而不是让所有历史位置通过深层 transformer。
- **输入**：静态特征、短期行为和长期行为；各原始特征维度及每一路完整结构原文未详细报告。
- **输出**：$L_{kv}$ 组 K/V，每组形状为 $T\times G_{kv}\times d_{head}$。
- **关键公式**（原文式 1–4，以下显式保留序列维度）：

```math
d_{context}=S_{kv}L_{kv}G_{kv}d_{head},
\qquad
Context=[C_0,\ldots,C_{S_{kv}L_{kv}-1}],
\quad C_j\in\mathbb{R}^{T\times G_{kv}d_{head}}.
```

```math
k^j=\operatorname{RMSNorm}_{k,j}(C_{jS_{kv}}),
\qquad
v^j=
\begin{cases}
\operatorname{RMSNorm}_{v,j}(C_{jS_{kv}+1}),&S_{kv}=2,\\
k^j,&S_{kv}=1.
\end{cases}
```

$S_{kv}$ 为 key/value 分离系数，1 表示共享表示，2 表示分别生成；$L_{kv}$ 为不同 K/V 组数；$G_{kv}$ 为 KV head 分组数；$d_{head}$ 为每个注意力头维度；$C_j$ 为上下文特征切片；$j$ 为 K/V 组索引；RMSNorm 为均方根归一化。

跨层复用关系为原文式 9：

```math
j(l)=\left\lfloor\frac{lL_{kv}}{N_{layer}}\right\rfloor,
\qquad l=0,\ldots,N_{layer}-1.
```

$N_{layer}$ 为 decoder 层数，$l$ 为零起始层号；相邻层共享对应组的 $k^{j(l)},v^{j(l)}$。正文大多数实验默认 $L_{kv}=1,S_{kv}=1$，即所有层使用同一组上下文，而且 K=V。

**直觉理解**：先把用户历史整理成一份“固定资料”，各层用不同 query 反复检索，不再在每层重新制作资料。跨层 K/V 相同不代表注意力权重或 query 相同，因此检索仍可随 decoder 深度改变。

**模块三：Lazy Decoder 与 GQA**

- **功能**：将深层计算集中到三个目标位置，通过反复读取历史来生成目标物品语义 ID。
- **输入**：$h^{(0)}=Embed([BOS,s_1,s_2])\in\mathbb{R}^{3\times d_{model}}$，以及共享上下文 K/V。
- **输出**：三个位置对应的语义 token 概率分布，经过位置专属 RMSNorm 和 Linear 投影得到 logits。
- **关键公式**（原文式 6–8）：

```math
h_{cross}^{(l)}=h^{(l-1)}+
\operatorname{CrossAttn}(\operatorname{RMSNorm}(h^{(l-1)}),k^{j(l)},v^{j(l)}),
```

```math
h_{self}^{(l)}=h_{cross}^{(l)}+
\operatorname{SelfAttn}(\operatorname{RMSNorm}(h_{cross}^{(l)})),
\qquad
h^{(l)}=h_{self}^{(l)}+
\operatorname{FFN}^{(l)}(\operatorname{RMSNorm}(h_{self}^{(l)})).
```

上式 $h^{(l)}$ 是第 $l$ 层状态，$h_{cross}^{(l)}$ 和 $h_{self}^{(l)}$ 是对应子模块后的中间状态；SelfAttn 使用 causal mask（因果掩码）。为便于阅读，层号与 $j(l)$ 的衔接应按零起始实现调整，不能混用一开始的块号和零开始的 K/V 组索引。

Cross-attention 仍有 query/output 投影，但没有每层 K/V 投影。Grouped Query Attention（分组查询注意力，GQA）中，query head 数 $H_q=d_{model}/d_{head}$，多个 query head 共享较少的 $G_{kv}$ 个 KV heads。

**直觉理解**：只有三处目标状态接受昂贵 FFN 和深层变换；长历史只被这些目标状态“查询”。这改变的是长历史的处理成本，不意味着读取历史完全免费，cross-attention 分数计算和访存仍随 $T$ 增加。

**模块四：稀疏 MoE 扩展**

- **功能**：在有限激活计算量下增加模型总容量。
- **输入/输出**：与 FFN 替换位置相同，保持 decoder 状态维度。
- **配置**：4B 总参数、每 token 约 0.5B 激活；53 个 routed experts、1 个 shared expert，top-3 路由，MoE intermediate size 为 1408。基座与 0.5B dense 相同，前两个 block 保留 dense FFN，之后替换为 MoE。
- **训练机制**：采用 DeepSeek-V3 的 auxiliary-loss-free load balancing（无辅助损失负载均衡）；本报告没有给出完整路由公式，不补造。
- **直觉理解**：每次只调用少量专家，但不同 token 可使用不同专家，从而提供更大的可用参数容量。

**模块五：Duration-Aware Reward Shaping（时长感知奖励塑形）**

- **功能**：消除直接用播放时长作为奖励时对长视频的偏好，并按用户自己的历史定义高质量正样本。
- **输入**：用户历史 $H_u=\{(d_k,p_k)\}_{k=1}^{N}$，$d_k$ 为视频总时长，$p_k$ 为实际播放时长；目标视频 $(d_i,p_i)$；显式负反馈 $neg_i$。
- **输出**：播放时长分位得分 $q_i$ 和离散 advantage（优势）$A_i\in\{-1,0,+1\}$。
- **关键公式**：

```math
\mathcal{F}(d)=\lfloor\log_\beta(d+\epsilon)\rfloor,
\qquad
P_{u,b}=\{p_j:(d_j,p_j)\in H_u,\mathcal{F}(d_j)=b\},
```

```math
b=\mathcal{F}(d_i),
\qquad
q_i=\frac{|\{p_j\in P_{u,b}:p_j\le p_i\}|}{|P_{u,b}|},
\qquad
A_i=\begin{cases}
+1,&q_i>\tau_B\text{ 且 }neg_i=0,\\
-1,&neg_i=1,\\
0,&\text{其他情况}.
\end{cases}
```

$\beta$ 为可配置对数底数，控制分桶粒度；$\epsilon$ 为数值稳定小常数，原文例子为 $10^{-6}$；$b$ 为时长桶编号；$P_{u,b}$ 为该用户同一时长桶的历史播放时长集合；$\tau_B$ 为当前 batch 的高分阈值，即按 $q_i$ 降序取最高约 25% 样本；$neg_i=1$ 表示“不喜欢”等明确负反馈。原文将其写为 descending order 下的“25% quantile (top quartile)”，应理解为最高四分之一，而非升序的第 25 百分位。严格大于阈值时，重复分数会令正样本比例小于精确 25%。

**直觉理解**：同样看了 8 秒，对 10 秒视频和 100 秒视频的意义不同；而不同用户的观看习惯也不同。因此拿“同一用户、相似总时长视频”作参照。不是所有未入选的曝光都当负样本，只有显式负反馈为负，其余不参与该 RL 信号。

> **Figure 8**：先按视频总时长分桶，再计算目标播放时长在对应用户历史桶内的经验分位。该图无可提取的 HTML img 链接。

原文直接使用离散 $A_i$，不做进一步 advantage normalization；作者认为强筛选后再归一化可能改变优化方向。空桶、低频用户、历史窗口、分位数并列值和 $\beta$ 最终配置原文未详细报告，是复现时必须补齐的工程问题。

### 2.3 Training Strategy (训练策略)

**预训练与流式 SFT**

生成损失为原文式 10：

```math
\mathcal{L}_{Gen}=-\frac{1}{3}\sum_{i=1}^{3}
\log p_\theta(s_i\mid BOS,s_{<i},Context).
```

$\theta$ 为模型参数；$s_{<i}$ 为目标物品先前语义 token；$Context$ 为用户条件信息。三个位置都监督，取平均。OneRec-V1 原本用三项求和，不能直接将它的历史 loss 数值与本文平均 loss 混比。本文架构对比统一按平均口径计算。

SFT 使用不断到达的曝光数据，继续优化同一 $\mathcal{L}_{Gen}$，追踪实时兴趣，并避免模型偏离预训练分布过远。tokenizer 沿用 OneRec-V1；本报告未完整描述码本规模、semantic ID 训练与碰撞处理，不能凭此报告独立重现 tokenizer。生成目标不采用传统“正物品对采样负物品”的 pairwise loss；用户反馈 RL 的负样本则来自明确不喜欢行为，二者必须区分。

**GBPO：Gradient-Bounded Policy Optimization（梯度有界策略优化）**

原文式 11–12 的核心如下，记 $\pi_{old}=\pi_{\theta_{old}}(o_i\mid u)$、$\pi_\theta=\pi_\theta(o_i\mid u)$：

```math
\mathcal{J}_{GBPO}(\theta)=
-\mathbb{E}_{u\sim P(U),\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{old}}}
\left[\frac{1}{G}\sum_{i=1}^{G}
\frac{\pi_\theta(o_i\mid u)}{\pi'_{old}(o_i\mid u)}A_i\right],
```

```math
\pi'_{old}=\begin{cases}
\max(\pi_{old},\operatorname{sg}(\pi_\theta)),&A_i\ge 0,\\
\max(\pi_{old},1-\operatorname{sg}(\pi_\theta)),&A_i<0.
\end{cases}
```

$u$ 为用户，$P(U)$ 为用户分布；$o_i$ 为采样输出，$G$ 为组内样本数；$\pi_{old}$ 为旧策略或曝光时生成概率；$\operatorname{sg}$ 为 stop-gradient；$A_i$ 是前述优势。这里保留论文负号，按最小化损失理解。修改后的分母在求梯度时视为常量。原文公式以采样输出记号表达，梯度分析又以具体 token 为单位；未完整报告 token 与 sequence 概率的工程聚合细节，不擅自假定使用三 token 联合概率还是逐 token ratio。

**为什么不是普通 PPO clipping**：传统推荐流水线产生的曝光无法取得真实 logging propensity（记录策略概率）。论文对这类样本设 $\pi_{old}=\operatorname{sg}(\pi_\theta)$，ratio 恒为 1；但恒为 1 不等于梯度安全。ECPO/GRPO 的该类 token 梯度按原文式 16 为：

```math
\nabla_\theta\mathcal{J}_i=-\frac{A_i}{\pi_\theta}\nabla_\theta\pi_\theta.
```

对负样本 $A_i=-1$，已经很小的概率仍被 $1/\pi_\theta$ 放大，可能过度压低。GBPO 将负样本分母至少设为 $1-\pi_\theta$，以 BCE 为参考限制该系数：

```math
\mathcal{L}_{BCE}(y,p_\theta)=
-[y\log p_\theta+(1-y)\log(1-p_\theta)],
\qquad
\nabla_\theta\mathcal{L}_{BCE}=
\begin{cases}
-\frac{1}{p_\theta}\nabla_\theta p_\theta,&y=1,\\
\frac{1}{1-p_\theta}\nabla_\theta p_\theta,&y=0.
\end{cases}
```

$y$ 为二元标签，$p_\theta$ 为预测概率。对负样本，GBPO 的乘子不大于 BCE 的 $1/(1-p_\theta)$；它避免在概率很小时使用 $1/p_\theta$ 的异常放大。不是声称所有参数的梯度有一个与网络无关的固定全局上界，也不是用 BCE 完全替换 RL。

**读者推导示例**：若流水线负样本当前 token 概率为 0.01，旧形式梯度系数为 100，而 GBPO 分母为 0.99、系数约为 1.01；二者仍要乘上 $\nabla_\theta\pi_\theta$。这个例子说明缩放差异，不是原文实验数据。

**直觉理解**：正样本概率低，值得大力提升；负样本概率已经很低，没有必要再用极大力度惩罚。GBPO 不靠 clipping 把所保留的非零优势样本梯度直接截成零，而是动态调整惩罚力度。“Full Sample Utilization”不包括奖励筛选时已设置 $A_i=0$ 的曝光。

OneRec 自己产生的曝光使用曝光时的生成概率作为旧策略概率；最终数据既可含传统流水线样本，也可含 OneRec 样本，后者包括当前实验模型的自生成数据，因此是混合来源训练，不是完全纯 on-policy。

**训练技巧与缺失配置**：表 5 报告不同规模学习率，从 0.1B 的 $5.00\times10^{-4}$ 到 8B 的 $5.59\times10^{-5}$；采用流式训练与固定跨组 global batch size。学习率完整调度、优化器、warmup、RL/SFT 混合权重、RL 步数、采样温度及 KL 项原文未完整报告，不拼造统一总损失。文中表 2–4 的 batch size=512 是 activations 统计口径，不等同于已公开实际 global batch size。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：架构和扩展实验使用快手 2025-08-10 至 2025-08-14 的曝光流数据，各组采样比例和 global batch size 一致。原文未公开曝光总量、用户/物品规模、完整数据预处理及独立验证/测试切分。没有公共推荐 benchmark 的 Recall/NDCG 表。

**离线指标**：三个语义 token 的平均 generation loss，越低越好；同时报告 GFLOPs、activations 和 KV size。GFLOPs 是模型计算量，不是 GPU 数量或 wall-clock 时间；activations 是元素计数，不直接等同于实测显存字节。

**线上指标**：App Stay Time 为应用停留总时长，LT7 为七日用户生命周期/留存相关指标；另有 Watch Time、Video View、Like、Follow、Comment、Collect、Forward。原文未给 LT7 完整数学口径及所有指标聚合细节。附录另列 Cold-Start Video View、Cluster Density，后者定义未充分展开，不能直接替代多样性指标。

**Baselines**：OneRec-V1 / Encoder–Decoder（encoder:decoder=1:1 或 1:2）、Naive Decoder-only；效率模块消融为不同 $L_{kv},S_{kv},G_{kv}$。RL 比较 Reward Model、User Feedback Signals、Hybrid，以及是否混入 OneRec 自生成曝光。

**公平性边界**：0.5B 与 1B 的 Naive Decoder-only 因计算资源限制没有运行收敛训练，只报告 FLOPs/activations 估计，不能将其视为已证实质量较差。奖励实验采用 0.5B、context=512，主要线上部署为 1B、context=3000，不能跨表直接相减归因。

### 3.2 Main Results (主实验结果)

**表 2：架构效率和收敛损失**

| 规模 | 架构 | GFLOPs | Activations | 平均 loss |
|---|---|---:|---:|---:|
| 0.1B | Enc:Dec=1:1 | 25.64 | 4.21B | 3.59 |
| 0.1B | Enc:Dec=1:2 | 17.72 | 2.92B | 3.55 |
| 0.1B | Naive Decoder-only | 63.78 | 7.52B | 3.54 |
| 0.1B | Lazy Decoder-only | 1.98 | 0.31B | 3.57 |
| 0.5B | Enc:Dec=1:1 | 142.73 | 10.79B | 3.35 |
| 0.5B | Enc:Dec=1:2 | 104.73 | 7.94B | 3.32 |
| 0.5B | Naive Decoder-only | 317.68 | 19.28B | 未训练 |
| 0.5B | Lazy Decoder-only | 9.55 | 0.77B | 3.33 |
| 1B | Enc:Dec=1:1 | 296.36 | 17.63B | 3.28 |
| 1B | Enc:Dec=1:2 | 204.21 | 12.20B | 3.26 |
| 1B | Naive Decoder-only | 634.83 | 31.53B | 未训练 |
| 1B | Lazy Decoder-only | 18.89 | 1.24B | 3.27 |

![Figure 5：不同架构在多个模型规模下的训练曲线](https://arxiv.org/html/2508.20900v4/arch_comparison_loss.png)

1B 时，对 1:1 Encoder–Decoder，计算量下降 **93.63%**，activations 下降 **92.97%**；对 1:2 架构分别下降 **90.75%** 和 **89.84%**。这些为读者按原表计算的相对减少量，公式为 `(baseline - Lazy) / baseline × 100%`。质量大体相当，不是所有设定下 loss 都最优，1:2 架构在三档规模的 loss 均略低于 Lazy。

摘要中的“94% 计算减少”与 1B 对 1:1 的结果吻合；“90% 实际训练资源减少”是作者系统层面声明，不能直接把 activations 降幅当作该声明的实测证明。

表 1 的上下文计算分析是近似估计：1B Encoder–Decoder 在 context=512 时目标计算占 2.34%，到 3000 时占 0.41%；Lazy 近似 18 GFLOPs，并写目标计算约 100%。附录 B 忽略了较小的 attention score 等项，还使用每次曝光 5 个物品的公共上下文摊销，因此这些近似式不表示 Lazy 成本严格与历史长度无关；实际表 2 为 18.89 GFLOPs。

**表 5：Dense 与 MoE 扩展**

| 模型 | d_model | 层数 | query heads | embed_dim | 学习率 | 收敛 loss |
|---|---:|---:|---:|---:|---:|---:|
| Dense 0.1B | 640 | 12 | 10 | 32 | 5.00e-4 | 3.57 |
| Dense 0.2B | 896 | 12 | 14 | 45 | 3.54e-4 | 3.46 |
| Dense 0.5B | 1408 | 14 | 11 | 70 | 2.24e-4 | 3.33 |
| Dense 1B | 1792 | 18 | 14 | 90 | 1.58e-4 | 3.27 |
| Dense 2B | 2304 | 22 | 18 | 115 | 1.12e-4 | 3.23 |
| Dense 4B | 2944 | 26 | 23 | 147 | 7.91e-5 | 3.20 |
| Dense 8B | 3584 | 34 | 28 | 179 | 5.59e-5 | 3.19 |
| MoE 4B，激活 0.5B | 1408 | 14 | 11 | 70 | 2.24e-4 | 3.22 |

embed_dim 为原表列名，不将其与 $d_{head}$ 混同。Dense 从 0.1B 到 8B 的绝对 loss 减少 0.38，4B 到 8B 只减少 0.01，边际收益明显递减。MoE 比 0.5B dense 低 0.11，比 2B dense 低 0.01，但略逊于 4B dense 的 3.20。报告说明计算要求约与 0.5B dense 相当，但未给这一 MoE 的完整线上延迟/吞吐对比。

![Figure 7：Dense 规模扩展及 4B、0.5B 激活 MoE 的训练动态](https://arxiv.org/html/2508.20900v4/scaling_comparison.png)

Figure 6 拟合的固定数据量 scaling law 为：

```math
\widehat{L}(N)=E'+\frac{A}{N^\alpha},
\qquad E'=3.13,\quad A=3660,\quad\alpha=0.489.
```

$N$ 为参数数量，使用原始参数计数而非“以 B 为单位”的数字；$E'$ 为固定训练数据下的拟合截距，$A$ 为尺度系数，$\alpha$ 为参数扩展指数。一般形式为 $\widehat{L}(N,D)=E+A/N^\alpha+B/D^\beta$，本文固定训练 token 量 $D$，将 $B/D^\beta$ 吸收到截距。这里一般 scaling law 中的 $\beta$ 与奖励分桶的对数底数 $\beta$ 无关。

**解读**：这是特定数据量下 loss 对参数量的经验拟合，不是联合拟合参数与数据的 compute-optimal law。原文没有拟合置信区间，也没有证明更低生成 loss 必然转化为更高线上 LT7。附录 C/Figure 12 补充 loss–训练预算曲线，不能仅凭最终最低 loss 判断同预算最优规模。

**表 6：是否使用 OneRec 自生成曝光，0.5B / context=512**

下表全部为相对 OneRec-V1 的百分比提升，负号表示退化。

| 场景 | 指标 | 无 OneRec 曝光 | 含 OneRec 曝光 |
|---|---|---:|---:|
| 快手 | App Stay Time | +0.165% | +0.227% |
| 快手 | Watch Time | +1.054% | +0.648% |
| 快手 | Video View | -0.901% | +0.716% |
| 快手 | Like | -0.186% | +2.897% |
| 快手 | Follow | +2.274% | +3.661% |
| 快手 | Comment | -4.982% | +6.392% |
| 快手 | Collect | -0.817% | +1.232% |
| 快手 | Forward | -2.162% | +3.426% |
| 极速版 | App Stay Time | +0.159% | +0.353% |
| 极速版 | Watch Time | +0.396% | +0.104% |
| 极速版 | Video View | -2.231% | +0.575% |
| 极速版 | Like | -0.534% | +4.956% |
| 极速版 | Follow | +1.809% | +4.800% |
| 极速版 | Comment | -4.860% | +5.067% |
| 极速版 | Collect | -0.377% | +2.701% |
| 极速版 | Forward | +0.775% | +5.783% |

两组训练样本总量基本一致，均采用 GBPO 和同样奖励规则。含自生成曝光后，评论、播放量等从负转正，支持训练分布与实际生成策略更匹配的重要性。不过 Watch Time 提升反而收窄，不能说所有指标都比“无自生成曝光”更好。论文提到 OneRec 当时服务总流量的 25%，从而获得足够真实反馈；该比例不等于主 A/B 实验中的全请求覆盖比例。

**表 7：奖励来源比较，0.5B / context=512**

| 场景 | 指标 | Reward Model | User Feedback | Hybrid |
|---|---|---:|---:|---:|
| 快手 | App Stay Time | +0.269% | +0.299% | +0.283% |
| 快手 | Watch Time | +0.537% | +0.610% | +0.118% |
| 快手 | Video View | +0.505% | +0.647% | +0.647% |
| 快手 | Like | +6.552% | +2.435% | +7.010% |
| 快手 | Follow | +7.265% | +2.007% | +8.458% |
| 快手 | Comment | +15.472% | +0.944% | +8.763% |
| 快手 | Collect | +1.856% | +1.401% | +9.739% |
| 快手 | Forward | +12.024% | +0.803% | +5.270% |
| 极速版 | App Stay Time | +0.163% | +0.213% | +0.207% |
| 极速版 | Watch Time | +0.503% | +0.172% | -0.398% |
| 极速版 | Video View | +0.457% | +0.056% | +0.083% |
| 极速版 | Like | +7.798% | +4.008% | +6.267% |
| 极速版 | Follow | +12.242% | +4.421% | +11.705% |
| 极速版 | Comment | +11.284% | +3.958% | +7.002% |
| 极速版 | Collect | +4.468% | +1.731% | +3.495% |
| 极速版 | Forward | +15.919% | +7.704% | +6.670% |

奖励模型更擅长拉升互动指标，真实观看反馈在两端都获得最高 App Stay Time 提升，Hybrid 部分平衡两者，但并非逐指标最优，也不是收益简单相加。尤其极速版 Hybrid Watch Time 为 -0.398%，需保留这一反例，不能笼统声称所有设定没有 seesaw。

Hybrid 的两种样本来源独立：reward model 使用模型 rollout 样本，真实反馈使用已经曝光的样本。原文没有完整给出混合采样和损失权重。表 6 与表 7 的对应 User Feedback 结果并不完全相同，原文未充分解释具体差异，不把它们视作同次实验复测或进行跨表直接归因。

**表 8：最终主要线上 A/B，1B / context=3000**

| 指标 | 快手 | 极速版 |
|---|---:|---:|
| App Stay Time | +0.467% | +0.741% |
| LT7 | +0.069% | +0.034% |
| Watch Time | +1.367% | +0.762% |
| Video View | +0.331% | +0.259% |
| Like | +3.924% | +5.393% |
| Follow | +4.730% | +5.627% |
| Comment | +5.394% | +5.013% |
| Collect | +2.112% | +3.202% |
| Forward | +3.183% | +7.958% |

baseline 为 OneRec-V1，全部数值是相对百分比变化，不是绝对百分点。主实验观察一周，实验组占 5% 流量；Appendix D 进一步说明在该组内，OneRec-V2 应用于 25% 的 degraded traffic，因此不应解读为该 5% 组每次请求都运行 V2。平台整体服务约 4 亿 DAU，这不等于参与实验的样本量。

推理使用 L20 GPU、beam size=512，报告延迟 36 ms、MFU=62%；未给完整延迟分位数、并发及硬件数量，不能把 36 ms 当作任何部署条件下的保证。最终仅使用 User Feedback Signals。表 8 全部列出指标为正，但对长期生态效应仍需结合附录。

**表 9 / Appendix D：关闭缓存，独立 1% 实验组全部请求 V2**

| 指标 | 快手 | 极速版 |
|---|---:|---:|
| App Stay Time | +0.405% | +0.958% |
| Watch Time | +0.513% | +2.456% |
| Video View | +0.938% | -1.121% |
| Like | +15.024% | +12.783% |
| Follow | +15.755% | +21.376% |
| Comment | +29.249% | +16.975% |
| Collect | +9.640% | +12.886% |
| Forward | +24.741% | +30.957% |
| Cold-Start Video View | -44.704% | -36.730% |
| Cluster Density | +11.692% | +7.933% |

**最重要的风险证据**：互动指标显著增长同时，冷启动内容曝光明显减少，cluster density 上升；作者将其视为重要生态挑战。正文概括互动增益“9.6%–29.2%”，但表 9 的极速版 Forward 为 **30.957%**，笔记以原表具体值为准，不沿用不覆盖所有数值的概括范围。表 8 与表 9 缓存和请求覆盖配置不同，不能据此宣称“关闭缓存带来多少增益”的因果结论。

### 3.3 Ablation Study (消融实验)

**表 3：K/V 共享，1B dense / 18 层**

| L_kv | S_kv | GFLOPs | Activations | loss |
|---:|---:|---:|---:|---:|
| 1 | 1 | 18.89 | 1.24B | 3.27 |
| 1 | 2 | 19.19 | 1.33B | 3.27 |
| 3 | 1 | 19.49 | 1.42B | 3.27 |
| 9 | 1 | 21.27 | 1.99B | 3.27 |
| 18 | 1 | 23.95 | 2.83B | 3.27 |

所有报告到两位小数的 loss 相同。最激进的跨层共享，相比每层独立 K/V，GFLOPs 下降 21.13%、activations 下降 56.18%，为读者计算。K=V 与分离 K/V 的对比也没有可见 loss 损失，说明该任务中复杂历史表征可能有较大压缩空间。但两位小数相同不证明模型完全等价，原文未给随机种子误差或线上模块消融。

**表 4：GQA，1B dense / 14 query heads**

| G_kv | GFLOPs | Activations | KV size | loss |
|---:|---:|---:|---:|---:|
| 14 | 18.89 | 1.24B | 94M | 3.27 |
| 7 | 18.74 | 1.19B | 47M | 3.28 |
| 2 | 18.64 | 1.16B | 13M | 3.28 |
| 1 | 18.62 | 1.15B | 7M | 3.27 |

从 14 组到 1 组，KV 元素量下降 92.55%，而 GFLOPs 只下降 1.43%，均为读者计算。GQA 主要优化存储和访存，不应把 KV 降幅当成全模型 FLOPs 降幅。Figure 11 给出相应训练曲线；PDF 中 a/b 子图标题与图注对应存在不一致，故以表 3、4 的明确参数定义为主，不依据子图字母单独归因。

**强化学习证据及缺口**：Figure 9 显示 GBPO 相比 ECPO/GRPO 的负样本梯度更稳定；表 6 检验自生成曝光混入，表 7 检验奖励来源。不过没有一张控制其他变量、单独“移除时长归一化”或“GBPO 替换为 PPO/ECPO”的完整线上指标消融表，因此不能量化奖励塑形和 GBPO 各自贡献了多少 App Stay Time。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**按决策位置分配算力，而不是照搬语言模型计算路径**：推荐历史长、目标短，且监督只作用于当前曝光物品；深层模型重点处理目标序列很符合任务结构。表 2 的大幅成本下降与相近 loss 是核心证据，不只是更换架构名字。

**共享不等于失去条件检索能力**：跨层 K/V 固定，但 query 随层演化。表 3 说明可以先压缩条件表示，再保留多层查询推理；这可以迁移到长上下文条件生成，不过迁移领域是否仍保真需重新实验。

**强化学习不只盯着 policy ratio 数值**：传统流水线样本 ratio=1 的例子揭示“ratio 看起来正常，但负样本仍可能有不合理梯度”。用 BCE 的正负梯度结构设计动态分母，比单纯调大/调小 clipping 区间更有解释性。

**真实曝光反馈与模型自生成样本形成闭环**：表 6 在样本数量基本不变下改善多项互动指标，支持“训练数据与上线策略匹配”具有价值，而非单纯多收数据。它不需要给每个反馈另跑 reward model，但仍需要曝光记录、反馈归因和概率存储。

**同时呈现业务收益和生态退化**：主 A/B、关闭缓存的全请求测试以及冷启动内容指标，使结论比只报告 loss 或短期互动更完整。附录的负向结果是判断真实部署风险的重要材料。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的局限**：当前观看反馈通过人工规则关联短期播放时长与长期价值，并未直接优化真正长期回报；冷启动视频曝光下降及 cluster density 上升也是明确的生态风险。模型扩展仍可继续，但本文最大 8B，不能把未来扩展当作已经验证。

**阅读者推断：真实反馈并不自动消除偏差**。它降低了对奖励模型漏洞的依赖，但观看时长仍是代理目标，并受位置、曝光选择、用户习惯和内容供给影响。传统流水线样本采用当前模型概率替代真实 logging propensity，不是严格的无偏 off-policy 校正。可验证方向是对有真实 propensity 的子集做估计偏差分析，并报告不同曝光来源占比下的收益与稳定性。

**阅读者推断：固定数据量 loss scaling 不等于线上价值 scaling**。建议同时扫参数量、训练 token 量与计算预算，报告置信区间及同预算曲线，再测量 loss、App Stay Time、LT7、冷启动曝光之间的关系。特别需要检验 4B/8B 相比 1B 的有限 loss 改善是否值得更高服务成本。

**阅读者推断：轻量 Context Processor 可能削弱显式历史间关系建模**。静态 K/V 仍能被目标多次查询，但没有重型 encoder 的逐层历史交互。可比较轻量时序卷积、局部 attention 或分层历史聚合是否以有限成本补足复杂兴趣演化，并分别评估长历史与新用户。

**阅读者推断：奖励桶和强筛选可能不适合低频用户**。同用户同桶历史不足时分位估计不稳定。可采用用户分布向人群分布的收缩估计、最小桶样本数、平滑经验 CDF，并与当前硬分位阈值比较；显式“dislike”稀疏也需要监控负样本覆盖，而不是把所有跳过视频都直接当负例。

**阅读者推断：生态约束应进入优化或解码过程**。建议加入冷启动保护、曝光覆盖、多样性或创作者供给约束，做有无缓存的同设定随机对照，并将观察周期延长到数周。优化时长和互动之外，需要确保内容供给与探索不会持续收缩。

**阅读者推断：统计与工程复现细节不足**。报告未充分公开数据规模、SFT/RL 配比、KL、概率聚合、采样参数、置信区间与实测吞吐配置；当前结果支持工业可行性，但不足以完全复现。可以优先补齐 token 概率定义、旧策略记录、动态分母 stop-gradient 实现和梯度诊断，而不是只实现论文表面公式。

**最终判断**：OneRec-V2 的主要贡献，是以几乎不变的生成损失显著重分配推荐模型算力，并借助真实反馈和更合理的负样本梯度控制改善线上指标。它证明了“大模型可以更高效地用于短目标推荐决策”，但尚未证明固定数据 loss scaling 能无代价转化为长期用户与内容生态价值。
