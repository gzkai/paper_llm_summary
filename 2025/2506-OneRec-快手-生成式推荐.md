# OneRec Technical Report

> **Authors**: OneRec Team；arXiv 列出的 65 位作者为 Guorui Zhou, Jiaxin Deng, Jinghao Zhang, Kuo Cai, Lejian Ren, Qiang Luo, Qianqian Wang, Qigen Hu, Rui Huang, Shiyao Wang, Weifeng Ding, Wuchao Li, Xinchen Luo, Xingmei Wang, Zexuan Cheng, Zixing Zhang, Bin Zhang, Boxuan Wang, Chaoyi Ma, Chengru Song, Chenhui Wang, Di Wang, Dongxue Meng, Fan Yang, Fangyu Zhang, Feng Jiang, Fuxing Zhang, Gang Wang, Guowang Zhang, Han Li, Hengrui Hu, Hezheng Lin, Hongtao Cheng, Hongyang Cao, Huanjie Wang, Jiaming Huang, Jiapeng Chen, Jiaqiang Liu, Jinghui Jia, Kun Gai, Lantao Hu, Liang Zeng, Liao Yu, Qiang Wang, Qidong Zhou, Shengzhe Wang, Shihui He, Shuang Yang, Shujie Yang, Sui Huang, Tao Wu, Tiantian He, Tingting Gao, Wei Yuan, Xiao Liang, Xiaoxiao Xu, Xugang Liu, Yan Wang, Yi Wang, Yiwu Liu, Yue Song, Yufei Zhang, Yunfan Wu, Yunfeng Zhao, Zhanyu Liu。
> **Affiliation**: 快手 OneRec 团队（公司）；依据正文对团队、系统和部署的描述。主文件使用团队署名，未给每位作者的独立机构脚注，不能据此认定所有作者的具体隶属关系。作者按名字字母序排列，并非贡献排序。
> **Venue**: arXiv preprint；本版本未提供可核实的正式会议或期刊发表信息。
> **Links**: [arXiv v4](https://arxiv.org/abs/2506.13695v4)。原文未提供本报告对应的代码仓库链接。
> **发表日期依据**: 首次提交 2025-06-16，因此文件使用 `2025/2506`；阅读版本为 v4，修订于 2025-09-16。
> **正文来源**: `/data/workspace/arxiv_papers/src/2506.13695/unpacked/main.tex`、`commands.tex` 及 `sections/` 下全部 15 个正文与附录文件。`src` 入口 HTTP 429 限流，改用同版本 `e-print` 成功下载源码；未以 HTML 代替正文，未编译源码。
> **图片来源**: [同版本 arXiv HTML](https://arxiv.org/html/2506.13695v4)，按实际 figure 的图注与 img src 匹配。部分图是内嵌绘图而没有可直接引用的 img URL，采用文字说明。
> **完整性**: 已完整读取摘要、引言、架构、训练、全部实验、结论以及作者贡献、线上细节、案例和符号附录，无正文缺失；关键图的真实链接已获取，并核对图 2、3、9。没有直接图片链接不等于正文缺失。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：传统推荐的召回、粗排、精排分别建模，计算和目标被切碎；在快手案例中，服务资源超过 50% 消耗于通信和存储，精排模型训练/推理 MFU 仅为 4.6%/11.2%。

**Method（方法）**：OneRec 将视频转成融合协同信号与多模态内容的三层语义 ID，以 encoder-decoder 直接生成候选视频，再通过 ECPO 强化学习对齐偏好、合法性和业务约束；相较单纯预测语义 ID 的生成式检索，重点是同时解决工业多目标、模型扩容、流式更新和服务效率。

**Results（效果）**：在快手/快手极速版，带 Reward Model Selection 的版本相对现有系统分别报告 App Stay Time +0.54%/+1.24%、LT7 +0.05%/+0.08%；训练/推理 MFU 提升至 23.7%/28.8%，报告 OPEX 为传统流水线的 10.6%。

**关键边界**：上述主要线上收益不是纯生成模型单独取得的；纯 OneRec 的 App Stay Time 仅为 +0.01%/+0.06%，部分互动指标仍下降。实验先改造缓存降级流量，扩展后覆盖主场景约 25% QPS，不是已替换全平台实时推荐。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

可以把 OneRec 理解成两条相互配合的链路：

```text
视频内容 + 协同行为 → 协同感知多模态表示 → RQ-Kmeans → 三层语义 ID
用户静态信息 + 多尺度历史 → Encoder → Decoder 逐 token 生成语义 ID
→ 映射为视频 → 可选 RM Selection → 推荐结果
生成视频 + 用户 → Reward System → ECPO 更新生成模型
```

![Figure 2：传统级联推荐与 OneRec 对比](https://arxiv.org/html/2506.13695v4/intro.png)

图 2 中，传统系统在逐级筛选候选时反复通信和存储；OneRec 将主要计算集中在生成模型，但奖励模型仍是训练及可选推理组件。因此“统一生成模型”不代表部署时只有一个网络，也不代表已经完全不使用稀疏特征和参数服务器。

**输入与维度**：用户静态特征压成 1 个 token，短期行为 20 个 token，正反馈行为 256 个 token，长期路径经过 QFormer 压成 128 个 token。Encoder 的最终输入长度为 $1+20+256+128=405$，隐状态为 $405\times d_{model}$。长期路径送入 QFormer 的特征序列长 2,000，原始终身历史可达 100,000 条。

**输出形式**：每个候选视频是 3 个语义 token。Decoder 为 point-wise（逐物品）生成，多个候选通过搜索获得，不是把一个推荐列表中的多个视频作为联合序列生成。这也是理解“端到端”边界的重要前提。

> **Figure 4**：Encoder 融合多尺度用户路径；Decoder 通过因果自注意力、对 Encoder 输出的 cross-attention 和 FFN/MoE 逐层生成语义 ID。HTML 中未提取到该图可直接引用的 img URL，此处按正文描述。

### 2.2 Core Modules (核心模块详解)

#### A. 协同感知多模态表示

**功能**：避免只按内容相似性分配 ID，让“用户通常一起消费的视频”与内容语义共同决定表示空间。

**输入**：标题、标签、ASR、OCR、封面和均匀抽取的 5 帧，经 miniCPM-V-8B 生成 $\mathbf M\in\mathbb R^{1280\times512}$。QFormer 用 4 个可学习 query、4 层压缩为 $\tilde{\mathbf M}\in\mathbb R^{4\times512}$。

**关键公式**：

```math
\mathbf Q^{(i+1)}=\operatorname{CrossAttn}(\mathbf Q^{(i)},\mathbf M,\mathbf M),
\qquad
\mathbf Q^{(i+1)}=\operatorname{FFN}(\operatorname{RMSNorm}(\mathbf Q^{(i+1)})).
```

$\mathbf Q^{(i)}$ 是第 $i$ 层 query，$\mathbf M$ 提供 key/value，CrossAttn 为交叉注意力，FFN 为前馈网络，RMSNorm 为均方根归一化；上述写法按原文顺序更新，$i=1,\ldots,4$。

**协同正样本来源**：把用户点击的目标视频与最近正反馈历史中协同最相似的视频配对；另通过 item-to-item 相似性（例如 Swing）构造物品对。对齐损失为：

```math
\mathcal L_{I2I}
=-\frac1{|\mathcal B|}\sum_{(i,j)\in\mathcal B}
\log\frac{\exp(\operatorname{sim}(\tilde{\mathbf M}_i,\tilde{\mathbf M}_j)/\tau)}
{\sum_{(i',j')\in\mathcal B}\exp(\operatorname{sim}(\tilde{\mathbf M}_i,\tilde{\mathbf M}_{j'})/\tau)}.
```

$\mathcal B$ 为协同相似视频对的一个 batch，$i,j$ 为正对，$j'$ 为批内其他候选，$\tau$ 为温度，sim 是相似度函数。分母提供批内对比负样本；原文没有另报这部分的外部负采样方案。

另以 LLaMA3 为 decoder 做 caption next-token prediction：

```math
\mathcal L_{caption\_gen}=-\sum_k\log P(t^{k+1}\mid t^1,\ldots,t^k).
```

$t^k$ 是第 $k$ 个 caption token，$P$ 是下一 token 的条件概率；原式省略了多模态条件，作用是保留内容理解、防止协同对齐偏离视频真实含义。两个 tokenizer 训练目标的合并权重、相似度具体实现和其训练超参数未报告。

**直觉理解**：只学内容可能把“画面有水果”的不同用途视频放在一起，只学协同可能把行为共现但语义不同的视频放在一起；双目标让表示兼顾消费关系和内容含义。

![Figure 3：协同多模态表示对齐与 RQ-Kmeans](https://arxiv.org/html/2506.13695v4/tokenizer.png)

#### B. RQ-Kmeans 语义 ID

**功能与输入输出**：把 $4\times512$ 的视频表示离散化，输出 $L_t=3$ 层由粗到细的中心索引 $s_i^1,s_i^2,s_i^3$；每层词表大小为 $N_t$。

```math
\mathcal R_i^{(1)}=\tilde{\mathbf M}_i,
\qquad \mathcal C^{(l)}=\operatorname{Kmeans}(\mathcal R^{(l)},N_t),
```

```math
s_i^l=\arg\min_k\|\mathcal R_i^{(l)}-\mathbf c_k^{(l)}\|_2,
\qquad
\mathcal R_i^{(l+1)}=\mathcal R_i^{(l)}-\mathbf c_{s_i^l}^{(l)}.
```

$\mathcal R_i^{(l)}$ 是物品 $i$ 在第 $l$ 层待编码的残差，$\mathcal C^{(l)}$ 是该层码本，$\mathbf c_k^{(l)}$ 是第 $k$ 个中心，$s_i^l$ 是最近中心索引，$\|\cdot\|_2$ 表示欧氏距离。每层用一个中心解释当前表示，再编码剩余误差。

**直觉理解**：第一层确定大致区域，后续层纠正前一层不能表达的细节。残差量化是由粗到细编码，但不是人为给每层指定“类目/子类目”。

词表固定而物品不断增长，因此避免对十亿级视频直接做 atomic ID softmax。另一方面，组合空间 $N_t^{L_t}$ 远大于真实视频数，存在没有对应物品的非法组合。原文未详细交代 ID 碰撞消解、一对多反查、码本更新和新视频在线落码流程。

附录图 17、18 用 $L_t=5$ 展示可视化案例；主体模型和实验的常用配置为 3 层，不能把案例配置误作部署配置。

#### C. 多尺度用户建模与终身历史压缩

**功能**：同时表达静态画像、短期上下文、较稳定正反馈和长期兴趣，避免把全部历史直接送入昂贵的全注意力。

| 路径 | 原文输入 | 输出形状 |
|---|---|---|
| 静态 | uid、年龄、性别等，各基础 embedding 64 维 | $1\times d_{model}$ |
| 短期 | 最近 20 次交互，视频、作者、标签、时间、播放时长、视频时长、互动标签 | $20\times d_{model}$ |
| 正反馈 | 256 条高参与行为，同类属性 | $256\times d_{model}$ |
| 终身 | 最多 100,000 条历史，分层聚类与聚合后以 2,000 长度输入 QFormer | $128\times d_{model}$ |

短期路径视频 embedding 为 $d_{model}$，作者 embedding 为 512，其他特征各 128。路径特征先拼接，再经过 Dense–LeakyReLU–Dense 映射。

**终身路径的两阶段处理**：分层 K-means 每轮簇数设置为 $\lfloor|D|^{1/3}\rfloor$，簇内条数不超过阈值 $M$ 时停止；以最接近中心的视频为代表。vid、aid、label 从代表视频继承，tag、时间和时长等按原文做均值聚合；具体特征数值化方式和阈值 $M$ 未给。

随后 128 个 query 对 $\mathbf v_l\in\mathbb R^{2000\times d_{model}}$ 做 2 层 QFormer：

```math
\mathbf h_l^{(i+1)}=\operatorname{CrossAttn}(\mathbf h_l^{(i)},\mathbf v_l,\mathbf v_l),
\qquad
\mathbf h_l^{(i+1)}=\operatorname{FFN}(\operatorname{RMSNorm}(\mathbf h_l^{(i+1)})).
```

$\mathbf h_l^{(0)}$ 为 $128\times d_{model}$ 的学习 query，$\mathbf v_l$ 为聚合后的长期特征，最终 $\mathbf h_l$ 是长期兴趣表示。原文对“聚类代表替换”和“2,000 长度构造”的衔接描述不够细，不能直接理解成严格生成 2,000 个聚类中心。

**Encoder 融合公式**：

```math
\mathbf z^{(1)}=[\mathbf h_u;\mathbf h_s;\mathbf h_p;\mathbf h_l]+\mathbf e_{pos},
```

```math
\mathbf z' = \mathbf z+\operatorname{SelfAttn}(\operatorname{RMSNorm}(\mathbf z)),
\qquad
\mathbf z_{next}=\mathbf z'+\operatorname{FFN}(\operatorname{RMSNorm}(\mathbf z')).
```

$[;]$ 表示沿序列轴拼接，$\mathbf h_u,\mathbf h_s,\mathbf h_p,\mathbf h_l$ 对应四条路径，$\mathbf e_{pos}\in\mathbb R^{405\times d_{model}}$ 是位置 embedding，$\mathbf z$ 是某层输入，$\mathbf z'$ 是注意力残差输出。堆叠 $L_{enc}$ 层得到 $\mathbf z_{enc}$，为后续 Decoder 提供条件。

**直觉理解**：压缩长期兴趣，将宝贵的模型计算用于融合不同时间尺度，而不是对每条历史视频都做全局二次复杂度注意力。

#### D. 自回归 Decoder 与 MoE

**输入与输出**：输入 BOS 和已生成的语义 token，条件为 $\mathbf z_{enc}$；每步输出下一层码本上的概率分布，3 步完成一个视频的语义 ID。

```math
P(s_m^1,s_m^2,s_m^3\mid u)
=\prod_{j=0}^{2}P(s_m^{j+1}\mid \mathrm{BOS},s_m^1,\ldots,s_m^j,u).
```

这是按原文 NTP 过程展开的概率分解；$m$ 是目标视频，$u$ 是用户条件，$j$ 是已生成 token 数。每层包含 causal self-attention、对 Encoder 的 cross-attention 以及 FFN/MoE。

```math
\operatorname{MoE}(\mathbf x)=\sum_{j=1}^{k}\operatorname{Gate}_j(\mathbf x)\operatorname{Expert}_j(\mathbf x).
```

$\mathbf x$ 为 token 隐状态，$k$ 为激活专家数，Gate 为路由权重，Expert 为被选中专家输出；路由从总专家集合中选择 top-$k$，不是每个 token 运行全部专家。使用 loss-free load balancing 避免额外平衡损失产生干扰梯度。

| 模型（表 1） | Encoder+Decoder 层数 | hidden | FFN/expert hidden | heads | 总/激活专家 | MoE 位置 |
|---|---:|---:|---:|---:|---:|---|
| 0.015B Dense | 4 | 128 | 256 | 4 | 不适用 | 不适用 |
| 0.121B Dense | 8 | 1,024 | 2,048 | 8 | 不适用 | 不适用 |
| 0.935B MoE | 8 | 1,024 | 2,048 | 8 | 24/2 | Decoder |
| 2.633B MoE | 24 | 1,024 | 2,048 | 8 | 24/4 | Encoder 与 Decoder |

Encoder/Decoder 层数相同。表 1 给出的 expert hidden 与正文所述通用 SwiGLU 计算规则不完全一致，复现应以作者配置进一步核实；不自行改写表内数值。模型名称也不等于原文已报告了所有稀疏表在内的总参数或每 token 激活参数。

#### E. P-Score：个性化多目标奖励

**功能**：把播放、点赞、评论等目标转为一个依赖用户的综合偏好分数，而非对预测值做固定权重相加。

**输入与输出**：以 SIM 为底座，多任务塔分别学习目标；各塔隐藏状态以及 user/item representation 送入 MLP，输出单个 $p$（P-Score）。原文未报告各塔和 MLP 的具体维度。

```math
\mathcal L_{P\text{-}Score}=\sum_{xtr\in S_o}w^{xtr}
\left[-y^{xtr}\log p-(1-y^{xtr})\log(1-p)\right].
```

$S_o$ 为 ctr、lvtr、ltr、vtr 等目标集合，$y^{xtr}$ 为目标标签，$w^{xtr}$ 为目标权重，$p$ 为共享综合分数。多任务塔另外使用其对应 BCE 辅助损失；完整合并权重未给。

**直觉理解**：任务塔先形成多方面兴趣证据，最终网络学习“对这个用户什么组合更好”。它仍需要目标权重，并不是完全免人工设计；“更可能实现 Pareto 优化”是作者的动机，不是理论保证。

![Figure 5：偏好、合法性与工业场景奖励系统](https://arxiv.org/html/2506.13695v4/reward_system.png)

#### F. ECPO：Early Clipped GRPO

**功能**：从模型自己生成的候选中学习，突破仅模仿旧系统曝光分布的限制。

**输入与输出**：旧策略为用户 $u$ 生成 $G$ 个视频 $o_i$，奖励模型给出 $r_i$；以组内归一化优势更新策略参数 $\theta$。

```math
A_i=\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}
{\operatorname{std}(r_1,\ldots,r_G)}.
```

```math
\pi'_{\theta_{old}}(o_i\mid u)
=\max\left(\frac{\operatorname{sg}(\pi_\theta(o_i\mid u))}{1+\epsilon+\delta},
\pi_{\theta_{old}}(o_i\mid u)\right),
\qquad
\rho_i=\frac{\pi_\theta(o_i\mid u)}{\pi'_{\theta_{old}}(o_i\mid u)}.
```

```math
\mathcal J_{ECPO}(\theta)=
\mathbb E_{u\sim P(U),\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}}
\left[\frac1G\sum_{i=1}^G
\min\left(\rho_iA_i,
\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\right)\right].
```

$P(U)$ 是用户分布，$\pi_\theta$ 为当前策略，$\pi_{\theta_{old}}$ 为采样策略，sg 表示 stop gradient，$\epsilon$ 为常规 clipping 参数，$\delta>0$ 为额外容忍量，OneRec 设 $\delta=0.1$，$\rho_i$ 为修改分母后的概率比。

**直觉理解**：普通 GRPO 对正优势已有上涨约束，但负优势与大概率比组合仍可能造成大梯度；ECPO 提前限制这种比率，保留惩罚方向同时减小不稳定更新。原文没有标准差为零时的处理，也没给 $\epsilon$ 的值。

原文去掉 KL loss，理由是 RL 与 SFT/RSFT 一起训练，由监督目标提供稳定性。不能把这种做法推广为所有推荐 RL 都不需要 KL。

> **Figure 6**：对正优势样本保持普通 GRPO 处理，对负优势的大策略比提前截断。未取得独立 img URL，以上解释来自公式与图注。

#### G. Format Reward 与 Specific Industrial Reward

**Format Reward**：语义 ID 合法性指生成序列能否映射到真实视频。RL 中负优势的 squeezing effect 会压缩部分合法 token 的概率，导致合法和非法组合难以区分。

```math
A_i^{format}=\begin{cases}
1,&o_i\in I_{legal},\\
0,&o_i\notin I_{legal}.
\end{cases}
```

$I_{legal}$ 为可映射视频的集合。随机抽取 $G$ 个候选中的 $K$ 个，合法样本正向强化，非法样本直接丢弃，不给负优势；用同一 ECPO 形式优化。$K$ 在此是 format 训练抽样数，不等于推理 Pass@K 中的候选数。

**直觉理解**：与其持续惩罚非法输出引发概率挤压，不如扩大合法输出的概率支持，并随机覆盖候选而不是只强化最高概率部分。

**Specific Industrial Reward（SIR）**：当搬运/剪辑类 viral content 的占比超过目标阈值 $f$ 时，降低该类视频的偏好奖励：

```math
r_i'=\begin{cases}
r_i,&o_i\notin I_{viral},\\
\alpha r_i,&o_i\in I_{viral},
\end{cases}\qquad 0<\alpha<1.
```

$I_{viral}$ 为目标抑制的视频集合，$\alpha$ 为奖励折减系数，$f$ 为比例目标。具体阈值和折减系数未报告。它是业务约束的 reward shaping 示例，不能等同于已解决所有冷启动、商业化和生态目标。

### 2.3 Training Strategy (训练策略)

**Loss Function**：生成预训练使用 next-token cross-entropy：

```math
\mathcal L_{NTP}=-\sum_{j=0}^{L_t-1}
\log P(s_m^{j+1}\mid [s_{BOS},s_m^1,\ldots,s_m^j]).
```

$m$ 为目标视频，$L_t=3$，$s_{BOS}$ 为起始 token，$s_m^j$ 为第 $j$ 层语义 ID，$P$ 为模型预测概率；用户条件由 Encoder 提供，原式省略。它不是显式 BPR/排序 pairwise loss；负候选隐式进入各层词表 softmax，生成模型未报告独立的负采样方案。

后训练联合进行 RSFT 和 RL；RSFT 仍优化 $\mathcal L_{NTP}$，偏好与格式部分最大化 ECPO 型目标。原文没有给出完整联合 loss 的权重公式，因此不能自行构造一个带确定系数的总目标。

**训练数据与流程**：

- 预训练来自工业曝光交互，每个样本 1 个目标视频、3 个预测 token；每天约 180 亿样本/540 亿 token。0.935B 约在 1,000 亿样本、3,000 亿 token 后收敛。此前约 100 亿样本提升最快，之后增益变缓而不是严格停止。
- RSFT（Reject Sampling Fine-Tuning）按播放时长过滤掉底部 50% 的曝光 session，使用实时流式数据；稀疏参数学习率降为 $10^{-4}$，稠密参数降为 $8\times10^{-5}$。完整预训练学习率计划、优化器及其他参数未报告。
- 从 RSFT 数据中随机选 1% 用户做 RL；外部推理服务每用户生成 512 个候选并请求奖励，再把样本返回训练任务；每 1,000 步通过 MQ 同步训练参数到推理服务。
- 算法设计属于当前策略持续采样，但工程中存在参数同步延迟；论文没有给这个延迟导致的偏差或稳定性分析。

![Figure 8：持续监督训练与解耦 RL 采样](https://arxiv.org/html/2506.13695v4/post_training.png)

**基础设施**：90 台服务器，每台 8 张旗舰 GPU，共 720 张；节点内 NVLink、节点间 400Gbps RDMA，另有 100Gbps TCP 用于数据和 embedding 预取，checkpoint 使用 NVMe/HDFS。GPU 参数服务器 SKAI 支持跨 GPU embedding 表、cache 和 prefetch，训练采用 data parallel、ZeRO-1、gradient accumulation、部分 BF16 及编译优化。原文未清楚指明训练 GPU 的具体型号，不能把其与 H100 的参照 MFU 混为同一个配置。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：快手、快手极速版工业流式数据，并补充本地生活场景。短视频主场景日活规模约 4 亿。没有公开标准 benchmark 的完整数据表、独立用户/物品数、训练验证测试切分、时间跨度和去重细节，不能从训练吞吐推断唯一交互数量。

**指标**：NTP loss 越低越好；P-Score 和 xtr 为已有模型预测/学习出来的偏好指标，不是真实离线点击率或 Recall/NDCG。lvtr 为长观看概率，vtr 为观看概率，ltr 为点赞概率，wtr 为关注概率，cmtr 为评论概率。线上另测 App Stay Time、Watch Time、Video View、LT7 和互动量。

**可比性**：P-Score/xtr 绝对数值会随流式时间窗变动，作者同时间窗比较并长窗口平均。因此不同表中的 0.0966、0.3375 等不能直接比较，更不能据此认定模型跨实验退化。论文称结果有统计把握，但没有完整置信区间、方差、显著性检验方法。

**Baselines**：现网多阶段系统；附录额外比较关闭缓存的实时级联系统；模块实验比较不加 RL、不加特征、VID 输入、RQ-VAE 等。缺少统一数据和计算预算下对 TIGER、其他生成式推荐的全面 head-to-head 对比。

**数字口径提醒**：表 12/13 图注称 absolute improvement，但实际报告的是时长/计数等指标的百分数变化，不能统一改写成百分点。表 6–9 某些 Relative Impr. 行与已展示数字不一致；下面优先展示实验组原始数值，独立计算处明确标注，避免照搬错误。

### 3.2 Main Results (主实验结果)

#### A. 线上主结果：RM Selection 是关键条件（表 12）

下表均为原文报告的相对现网增益符号，不将其转换为未提供基础值的百分点。

| 指标 | 快手纯 OneRec | 快手 + RM Selection | 极速版纯 OneRec | 极速版 + RM Selection |
|---|---:|---:|---:|---:|
| App Stay Time | +0.01% | +0.54% | +0.06% | +1.24% |
| Watch Time | +0.07% | +1.98% | +0.05% | +3.28% |
| Video View | +1.98% | +2.52% | +2.40% | +3.39% |
| Like | -2.00% | +2.43% | -2.64% | +1.49% |
| Follow | -2.88% | +3.24% | -2.75% | +2.28% |
| Comment | -1.56% | +5.27% | -2.23% | +3.20% |
| Collect | -0.61% | +2.93% | -1.76% | +1.91% |
| Forward | +0.27% | +5.90% | -1.86% | +3.48% |

作者用 5% 流量实验组观察一周，文中另报告带 RM 版本 LT7 +0.05%/+0.08%。论文说 0.1% App Stay Time 和 0.01% LT7 已是平台上有意义的增益，但这不是可替代检验报告的通用显著性阈值。

**解读**：纯生成模型在核心时长上接近整个旧系统，说明统一架构有潜力；不过“所有互动指标提高”只能描述带 RM Selection 的组。RM Selection 让主要互动指标由负转正，不能在总结时省略。

**缓存混杂因素（附录表 13）**：实验改造的是原来的缓存降级流量，收益同时可能来自推荐模型和更强实时性。作者增设 1% 关闭缓存的级联系统实验组：

| 指标 | 快手：对现网 | 快手：对关闭缓存 | 极速版：对现网 | 极速版：对关闭缓存 |
|---|---:|---:|---:|---:|
| App Stay Time | +0.54% | +0.20% | +1.24% | +0.55% |
| LT7 | +0.05% | +0.03% | +0.08% | +0.02% |
| Watch Time | +1.98% | +0.75% | +3.28% | +1.58% |
| Video View | +2.52% | +1.79% | +3.39% | +1.71% |
| Like | +2.43% | +0.88% | +1.49% | -1.71% |
| Collect | +2.93% | +0.73% | +1.91% | -1.03% |

**解读**：关闭缓存后基线更强，OneRec 的核心时长优势仍保留，但极速版点赞、收藏不再全胜。不能把对原现网的全指标改善推广为对任何实时基线的 Pareto 改善。

附录一句“5% 实验组中对 25% 的 degraded traffic 应用 OneRec”与摘要“最终覆盖总 QPS 25%”不是同一统计层级，局部改造比例的文字口径也不够清晰；不自行据此推算总实验曝光比例。可以确认的是它先替换缓存机制，之后主场景约覆盖 25% 流量，未全量部署。

#### B. 本地生活与系统效率

本地生活相对原基线报告 GMV +21.01%、订单量 +17.89%、买家数 +18.58%、新买家 +23.02%，并接管该业务 100% QPS。没有该场景完整样本量、实验周期和置信区间，属于迁移业务证据，不与短视频增益直接比较。

| 系统指标 | 传统系统 | OneRec | 解读 |
|---|---:|---:|---|
| 训练 MFU | 4.6% | 23.7% | 约 5.15 倍，按两值自行计算 |
| 推理 MFU | 11.2% | 28.8% | 约 2.57 倍，按两值自行计算 |
| OPEX | 100% 基准 | 10.6% | 约降低 89.4%，按比例自行计算 |
| 推荐模型 FLOPs | 1 倍基准 | 约 10 倍 | 增加有效计算，不是减少 FLOPs |

推理使用 NVIDIA L20，每服务器 4 GPU、2 CPU，UniPredict、TensorRT 与自定义 cross-attention/MoE 插件，加上 batching/MPS，吞吐改善约 5 倍。服务部署于 RDMA/RoCE 数据中心。

结论节出现推理 MFU 28.6%，摘要、引言和推理实验为 28.8%，本文采用后者并保留这个原文差异。OPEX 缺少成本拆分、严格的同流量/同延迟核算表以及 RM Selection 是否完整计入的说明，不能直接套用为其他公司的预计降本。

#### C. 参数与数据扩展（图 9）

![Figure 9：不同模型规模随训练样本数变化的 NTP loss](https://arxiv.org/html/2506.13695v4/Figures/loss_curve_comparison4.png)

0.015B、0.121B、0.935B、2.633B 依次得到更低 loss；前约 100 亿样本下降快，后续 1,000 亿级数据仍有缓慢收益。loss-free 专家负载均衡另报告 loss 降低 0.2。

**证据边界**：图展示稳定的规模收益，但没有拟合计算/数据/参数的幂律指数，也没有 compute-optimal 配比；因此应称“观察到一定范围的 scaling 趋势”，不是已建立普适推荐 Scaling Law。图中曲线有流式波动，不读取像素估计精确最终 loss。

#### D. 特征、码本与推理扩展（表 2–4）

| 对比 | 指标 | 基线 | 新设置 | 解读 |
|---|---|---:|---:|---|
| 仅 256 条正反馈 VID → 全特征 | lvtr | 0.4940 | 0.5500 | 表报 +11.34% |
| 同上 | wtr | 0.0190 | 0.0224 | 表报 +17.89% |
| 同上 | P-Score | 0.0749 | 0.0966 | 表报 +28.88% |
| 码本 8,192 → 32,768 | lvtr | 0.5118 | 0.5245 | 表报 +2.48% |
| 同上 | P-Score | 0.2516 | 0.2635 | 表报 +4.75% |

特征改造不仅是扩大输入维度，还增加静态、短期、长期和辅助属性，因此无法将 +28.88% 单独归因于 lifelong pathway。按展示值计算 P-Score 为约 +28.97%，与表中 +28.88% 略不同；可能涉及舍入或报告误差，本文保留原始值和作者百分比。一般自行计算公式为 $(新值-基线)/基线\times100\%$。

码本大小变化会改变 softmax 候选空间，NTP loss 不能直接跨词表比较，作者改用奖励指标，这是实验设计上值得借鉴的细节。

| 表 4 指标 | Pass@8 | Pass@64 | Pass@512 | Pass@1024 |
|---|---:|---:|---:|---:|
| lvtr | 0.3675 | 0.4927 | 0.5351 | 0.5443 |
| ltr | 0.0278 | 0.0346 | 0.0425 | 0.0452 |
| wtr | 0.0114 | 0.0138 | 0.0182 | 0.0197 |
| cmtr | 0.0350 | 0.0566 | 0.0809 | 0.0891 |
| P-Score | 0.0811 | 0.2051 | 0.3375 | 0.3859 |

Pass@K 在本文表示生成候选数量，不是代码生成 benchmark 的“至少一次成功率”。部署选 512。作者描述 512→1024 收益变小，但 P-Score 按展示值仍相对增加约 14.34%（自行计算），并非所有指标均只增长一点；其价值需要和翻倍候选开销一起评估。扩大候选也不是增加推理链条深度，更不证明模型具有 reasoning。

#### E. SID 输入代替 VID 稀疏 embedding（表 5）

在 2.633B 上，lvtr 从 0.4447→0.4467、vtr 0.8725→0.8726、ltr 保持 0.0336、wtr 0.0104→0.0105、cmtr 0.0565→0.0573，P-Score 0.0371→0.0378。作者表报 P-Score +1.74%，按展示值自行计算约 +1.89%，不将两者强行视为完全一致。

最重要的是接近或略超 VID 的效果，同时可以共享输入输出 embedding、移除庞大视频表、减少参数服务器通信。减少资源后可能支持更长历史，但论文没有给 SID 模式通信字节、显存、吞吐、序列扩展或线上增益的完整量化表。

### 3.3 Ablation Study (消融实验)

#### A. RL 的采样效率（表 6）

作者先使用单目标 vtr 奖励研究 RL 设置；这些不是最终多目标 P-Score 配置。线上数值仍是相对传统系统的报告增益。

| 推理候选数 | RL | 离线 vtr | Watch Time 增益 | App Stay Time 增益 | Video View 增益 |
|---|---|---:|---:|---:|---:|
| 32 | 无 | 0.1978 | +1.62% | -0.10% | -4.18% |
| 32 | 有 | 0.2138 | +3.17% | +0.39% | -9.87% |
| 128 | 无 | 0.2239 | +4.61% | +1.11% | -12.75% |
| 128 | 有 | 0.2387 | +5.22% | +1.49% | -15.06% |
| 512 | 无 | 0.2444 | +6.32% | +1.66% | -15.54% |
| 512 | 有 | 0.2494 | +5.88% | +1.75% | -13.88% |

小 K 时 RL 更能提高高概率候选质量；但 K=512 时 Watch Time 下降，优化观看时长还会损伤观看视频数量，不能写成 RL 对所有指标单调有效。

表 6 原文 Relative Impr. 的部分值无法由展示行重建，例如 Pass@128 Watch Time 的 +1.53% 与 +4.61%/+5.22% 不符。比较两组“相对同基线的增益”时，若要严格计算组间相对变化，应使用 $[(1+b)/(1+a)-1]\times100\%$，而不是把两个百分数直接相减；这里不复述存在问题的派生行。

#### B. 训练搜索空间、采样策略和策略刷新（表 7–9）

| 设置 | vtr | Watch Time 增益 | App Stay Time 增益 |
|---|---:|---:|---:|
| Group=0，无 RL（表 7） | 0.2198 | +4.61% | +1.11% |
| Group=128 | 0.2303 | +5.22% | +1.49% |
| Group=512 | 0.2350 | +5.73% | +1.82% |
| Group=2048 | 0.2352 | +5.84% | +1.78% |
| Top-k + Top-p（表 8） | 0.2131 | +4.45% | +1.16% |
| Beam Search | 0.2162 | +5.35% | +1.76% |
| 预训练策略采样（表 9） | 0.2262 | +5.35% | +1.51% |
| 当前策略采样 | 0.2389 | +6.19% | +1.56% |

表 7 的推理固定为 Pass@128，训练 Group=512 优于 128，而 2048 不再明显获益；作者经验建议训练 group 约为推理候选数 4 倍，但不是适用于所有模型的定律，也不能忽略生产外部服务生成 512 的另一设置。

Beam Search 比 Top-k+Top-p 更有效，作者归因于语义 ID 前缀树结构。当前策略采样使离线 vtr 明显增加，线上 App Stay Time 只从 +1.51%→+1.56%，作者认为奖励定义不佳导致轻微 reward hacking；“离线 reward 更高”不保证真实体验同比变好。

#### C. P-Score、格式与业务奖励

**P-Score（表 10）**：相对不使用该奖励，快手 Watch Time +0.21%、App Stay Time +0.26%、Video View +0.17%；极速版分别 +0.71%、+0.22%、+0.35%。比单一 vtr 更能兼顾时长与视频数量，但这里的基线不同于表 12，不能累加成总收益。

**格式奖励（图 12）**：引入 RL 后总体合法率降至 50% 以下。128 个候选中仅对最高概率 top-5 训练，可令被选子集快速达 100% 合法，却不能长期稳定提升总体合法率；随机选 5 个训练，最终总体合法率约 95%。线上另外报告 App Stay Time +0.13%、Watch Time +0.30%。

> **Figure 12**：随机格式强化比只强化 top-ranked 子集更能扩大合法候选覆盖。没有提取到独立 img URL，数值来自实验正文。

**SIR**：对特定 viral content 折减奖励，曝光降低 9.59%，Watch Time/App Stay Time 保持稳定；“稳定”没有给具体误差范围。说明奖励可作为一致的业务调控接口，但未证明硬约束始终满足。

#### D. Tokenizer 对比（表 11）

此为模块替代比较，不是证明全部推荐收益由 tokenizer 单独产生。

| 指标 | RQ-VAE | RQ-Kmeans |
|---|---:|---:|
| Reconstruction Loss ↓ | 0.0548 | 0.0410 |
| 第一层码本利用率 ↑ | 1.0000 | 1.0000 |
| 第二层码本利用率 ↑ | 0.9963 | 1.0000 |
| 第三层码本利用率 ↑ | 0.9958 | 1.0000 |
| 第一层 token entropy ↑ | 8.3892 | 8.9191 |
| 第二层 token entropy ↑ | 8.4805 | 8.7770 |
| 第三层 token entropy ↑ | 8.6037 | 8.7276 |

三层码本每层 8,192；重建损失相对降低 $(0.0548-0.0410)/0.0548\approx25.18\%$。熵分别增加约 6.31%、3.50%、1.44%。更好重建和分布均衡支持选择 RQ-Kmeans，但缺少同预算的线上替换实验，不能据此宣称推荐指标也提升 25.18%。

附录图 14–16 是协同、纯多模态、融合表示的检索案例，说明融合能减少内容表面相似和语义错配；属于定性证据，不是大规模泛化指标。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**最值得借鉴的是系统目标重构，而不是单个 Transformer 模块。** 语义 ID 将巨大 item space 转为固定词表，MoE 和用户历史压缩提高计算密度，Reward System 把多目标和业务约束集中到同一训练接口；这些设计共同使模型扩容与工业服务可行。

**tokenizer 同时考虑行为与内容。** 协同对齐避免纯内容近邻偏差，caption 目标保住内容语义；RQ-Kmeans 简洁且在重建、利用率、熵上均有对比证据。这条链路可迁移到其他十亿级物品生成系统，但必须另验证码本更新与碰撞。

**把 RL 看成提高采样效率的工具。** 表 6 的小 K 收益说明 RL 不只追求更高离线奖励，还可能减少高质量候选的搜索成本；这比笼统声称“RL 提升推荐”更有工程价值。

**合法性也是必须学习的目标。** 随机正向 format reward 对总体合法候选覆盖的改善，是推荐中区别于文本生成的重要经验；负优势的概率挤压需要单独监控。

**附录没有回避更强实时基线。** 关闭缓存对照区分了一部分实时性收益，纯生成与 RM Selection 分组也揭示了最终强效果的来源，值得在其他工业报告中保留类似对照。

### 4.2 Limitations & Improvements (不足与改进方向)

#### 作者指出的局限

- 推理 step scaling 尚不明显，缺乏强 reasoning 能力；增加候选数与增加推理步骤不是一回事。
- 主推荐模型尚未成为原生 LLM/VLM 多模态模型。tokenizer 已使用 miniCPM-V 和 LLaMA3，不等于推荐生成模型已完成这种融合。
- 奖励系统仍粗糙，当前策略采样的离线收益与线上收益不匹配，存在轻微 reward hacking。
- 主场景尚未覆盖全部流量，统一架构的更大规模部署仍在探索。

#### 阅读者推断与可验证改进

**1. 用更严格的线上因果拆解检验“生成式架构”的贡献。** 建议固定实时性、缓存、候选数量、RM Selection 和服务延迟，做“传统实时 / 生成 / 生成+RL / 生成+RL+RM”的 factorial 对照，报告多周置信区间与成本。这样才能区分生成、RL、筛选与取消缓存各自的效果。

**2. 分开评估训练奖励与最终评估器。** P-Score 同时参与训练和评价可能让指标自洽而不等于真实偏好改善。可加入独立 holdout reward model、真实长周期留存、满意度及反事实评估，监控 reward 越高但线上体验不增的区域。

**3. 从“规模趋势”升级为可预测扩容规则。** 固定数据窗与 tokenizer，在等 compute、等 active parameter 条件下测试 Dense/MoE，拟合 $N,D,C$ 与 loss/线上收益关系，并测 SID 输入后的通信和吞吐。没有这些数据，不能外推到更大参数时仍会保持同等收益。

**4. 给语义 ID 增加生命周期治理。** 测新物品落码、ID 冲突率、码本更新后的历史兼容性、长尾召回和冷启动；对照 constrained decoding、format reward 及混合方案，同时衡量总体合法率、长尾覆盖和时延。更高合法率也可能伴随过度集中，不能只优化单个合法性指标。

**5. 验证 point-wise 生成的列表局限。** 当前逐物品生成不直接建模列表内多样性、重复、创作者公平和连续消费收益。可比较 list-wise decoder 或轻量集合约束，明确将收益和额外延迟一起报告；这属于建议，不是原文已经实现的方案。

**6. 补齐复现和算账细节。** 特别需要联合 loss 系数、ECPO clipping 参数、旧策略同步偏差、标准差零值处理、expert 配置差异，以及含奖励服务/筛选的同 QPS/同 p99 延迟总成本。OPEX 10.6% 是该工业环境下的报告值，而不是通用部署保证。

**总体判断**：OneRec 有力说明生成式推荐可以在大型工业场景同时取得效果和系统效率收益，其最强实证是带 RM Selection 的部署组合。它还没有证明纯生成完全替代精排、推荐领域已有普适 scaling law，或任意业务奖励都能无冲突地优化。阅读时应将“统一的生成与训练接口”视为平台能力，将“最终线上效果”视为生成、奖励、候选筛选和实时服务共同作用的结果。
