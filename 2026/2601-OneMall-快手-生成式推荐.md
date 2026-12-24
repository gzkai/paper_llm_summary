# OneMall: One Architecture, More Scenarios — End-to-End Generative Recommender Family at Kuaishou E-Commerce

> **Authors**: Kun Zhang, Jingming Zhang, Wei Cheng, Yansong Cheng, Jiaqi Zhang, Hao Lu, Xu Zhang, Haixiang Gan, Jiangxia Cao, Tenglong Wang, Ximing Zhang, Boyang Xia, Kuo Cai, Shiyao Wang, Hongjian Dou, Jinkai Yu, Mingxing Wen, Qiang Luo, Dongxu Liang, Chenyi Lei, Jun Wang, Runan Liu, Zhaojie Liu, Ruiming Tang, Tingting Gao, Shaoguo Liu, Yuqing Ding, Hui Kong, Han Li, Guorui Zhou, Wenwu Ou, Kun Gai。
> **Affiliation**: Kuaishou Technology，快手，北京。前五位作者共同一作，Jiangxia Cao 为通讯作者。
> **Venue**: arXiv preprint；abs 标注 Work in progress，未确认正式发表会议或期刊。
> **Links**: [arXiv v2](https://arxiv.org/abs/2601.21770v2)。原文未提供项目代码链接。
> **发表日期依据**: 首次提交 2026-01-29；阅读版本 v2，修订于 2026-02-02。文件名按首次提交年月命名。
> **正文来源**: `/data/workspace/arxiv_papers/src/2601.21770/sample-sigconf.tex`，从 arXiv 未指定版本的 src 端点下载，对应当前 v2 内容。单文件主源码共 1001 行，无外部正文 input/include；另核对源码附带架构图与末尾案例图。
> **图片来源**: https://arxiv.org/html/2601.21770 ，页面实际资源路径为 `2601.21770v2/`；图片链接由 img 的 src 和 SVG object 的 data 属性提取。HTML 不用于替代正文阅读。
> **完整性**: 已完整读取摘要、引言、预备知识、全部方法与公式、六张实验表、结论及末尾无编号 tokenizer 案例图；原文没有独立文字附录。关键图片链接可用。原文若干公式与摘要口径存在不一致，已逐项注明，不按标准算法擅自修补为作者实现。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：电商推荐不只推荐商品卡，还要推荐挂商品的短视频与商品不断变化的直播间；它们分别关注购买意图、观看体验，以及动态商品集合。购买行为稀疏，单纯 next-item prediction（下一物品预测）的监督难以直接对齐商业收益，传统召回与排序又各自优化。

**Method（方法）**：OneMall 将流程拆成电商语义 Tokenizer、多行为 Transformer 生成器和排序模型奖励驱动的后训练。先将不同类型的推荐对象转为三级 Semantic ID（语义 ID，SID），再通过 Query-Former 压缩曝光、点击、购买历史，用 Cross-Attention 与稀疏 MoE 自回归生成 SID，最后通过 DPO/GRPO 将排序模型知识蒸馏给召回模型。

**与相关工作区别**：相对于 TIGER，它不只依赖 RQ-VAE 语义编码和 Encoder-Decoder 生成，而是加入面向电商的多模态业务对齐、ResKmeansFSQ、压缩后的多行为建模和排序奖励；相对于 OneRec，重点是从娱乐短视频适配到多种电商对象，而不是提出一套全新的基础生成范式。

**Results（效果）**：私有快手请求回放中，0.5B 总参数、约 0.1B 激活参数的 OneMall 在商品卡、短视频、直播 HR@50 上分别达到 34.3%、44.7%、65.9%，超过同参数标记的 TIGER 29.5%、35.1%、57.3%。线上表 3 的 GMV 相对增幅分别为 **14.71%、10.33%、4.90%**；作者称已部署，服务快手超过 4 亿日活用户，但这不等价于三个电商场景各有 4 亿用户。

**阅读提醒**：这里的“一架构，多场景”是共享设计范式和推荐器家族，不应理解为已经证明一个共享参数模型联合训练所有场景。作者仍将“多服务共享 backbone”列为未来方向；“端到端”指用奖励把召回和排序目标连接，并非线上删除排序阶段。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

整体链路为：物品图文/视频内容与业务 Item2Item 数据 → 电商 embedding → 三级 SID → 用户多行为序列压缩 → SID 条件自回归生成 → Beam Search 解码候选 → 排序模型提供商业奖励 → 生成器后训练。

![Figure 1：商品卡、短视频和直播对应不同商品组织方式](https://arxiv.org/html/2601.21770v2/onemall_itemcate.png)

商品卡通常对应单个商品；短视频通常挂接一个商品卡；直播间可以同时售卖多个商品，且集合会动态变化。这是场景差异化 Tokenizer 的直接动机。

![Figure 4：OneMall 的多行为压缩、Cross-Attention、因果 Self-Attention 与 Sparse MoE 主干](https://arxiv.org/html/2601.21770v2/onemall_backbone.svg)

图 4 中，曝光/点击/购买序列先由各自 Query-Former 压缩为历史表示；`<BOS>, SID1, SID2, SID3` 对应 decoder 输入，图示张量为 $[B,4,D]$，与压缩历史 $[B,S,D]$ 做交叉注意力。前三个位置预测下一个 SID，完整 SID 后的最后位置用于辅助物品对比学习。$B$ 是 batch size，$S$ 是融合后的历史 token 数，$D$ 是隐藏维度；训练时因果 mask 防止读取后续 SID。

注意：论文将该主干称为 Decoder-Only，但它仍包含外部历史压缩与 Cross-Attention，不能机械理解为只把全部用户历史拼进 GPT 式单条因果序列。

### 2.2 Core Modules (核心模块详解)

**模块一：业务关系对齐的多模态物品表示**

**功能**：同时保留通用语义和电商关系，避免仅按内容相似编码，忽略购买关联与观看兴趣。

**输入**：商品主图 $224\times224$ 与标题；短视频采样 6 张 $224\times224$ 图像，结合标题、OCR、ASR。视觉 encoder 使用 Swin-Transformer，文本主干为 Qwen2.5 1.5B。视觉部分冻结，训练 Projector 和 LLM；原文同时使用 ViT 泛称冻结视觉模块，未进一步说明实现差别。

**输出**：特殊 token `<EMB>` 最后隐藏状态，作为物品 embedding $\mathbf m$；该最终 embedding 的具体维度原文未报告。

**训练数据**：商品卡相似配对来自双塔 item embedding 近邻或 Swing，限制每个 item 出现不超过 40 次，获得 **7000 万**对；另从正向点击商品与其前 1–5 分钟内长观看视频构建 **1200 万**对，并过滤新闻、搞笑、舞蹈、影视、自拍等类别，对高频商品和同用户配对降采样。短视频集合可以包括娱乐和电商短视频。

**关键公式**：原文只说明使用 InfoNCE，没有展开数学形式。下面给出仅供解释的常见写法，不代表论文已公开的具体实现：

```math
\mathcal L_{\mathrm{InfoNCE}}
=-\frac1B\sum_{i=1}^{B}\log
\frac{\exp(\operatorname{sim}(\mathbf m_i,\mathbf m_i^+)/\tau)}
{\sum_{j=1}^{B}\exp(\operatorname{sim}(\mathbf m_i,\mathbf m_j^+)/\tau)}.
```

$B$ 为批大小，$\mathbf m_i$ 是锚点表示，$\mathbf m_i^+$ 是业务正对表示，$\operatorname{sim}$ 为相似度，$\tau$ 为温度。原文未报告相似度具体选择、温度、batch size、对称损失及 false-negative 处理。

**直觉理解**：不是重新教 LLM 通用概念，而是告诉它哪些商品在业务上可替代，以及哪些观看行为可以反映购买兴趣。时间邻近关系并非因果证据，仍可能夹杂噪声。

![Figure 3：业务对齐 embedding、ResKmeansFSQ 与直播商品 SID 特征](https://arxiv.org/html/2601.21770v2/onemall_tokenize.png)

**模块二：分场景 ResKmeansFSQ 语义编码**

**功能**：以三级 SID 表示推荐对象，前两层保留粗到细语义，最后一层降低多个 item 共用 SID 的碰撞。

**输入**：商品卡使用 LLM 商品 embedding；短视频拼接关联商品卡与视频 embedding；直播使用双塔召回的 item tower embedding，并将实时在售商品 SID 作为额外特征。直播 item tower 采用较低学习率，降低编码变动频率，但没有给出具体数值和更新周期。

**输出**：$\{c_1,c_2,c_3\}$ 三层离散编码，文中基础方案每层码本为 4096。碰撞仍可能存在，完整 SID 不保证唯一对应单个商品。

**关键公式**：以下是对原文残差 K-means 步骤的统一记号整理：

```math
\mathbf M^0=\mathbf M\in\mathbb R^{N\times d},\qquad
\mathbf C^\ell=\operatorname{Kmeans}(\mathbf M^{\ell-1},K),\qquad
\mathbf M^\ell=\mathbf M^{\ell-1}
-\operatorname{NearestRep}(\mathbf M^{\ell-1},\mathbf C^\ell).
```

```math
\mathbf m^0=\mathbf m,\qquad
c_\ell=\operatorname{NearestCode}(\mathbf m^{\ell-1},\mathbf C^\ell),\qquad
\mathbf m^\ell=\mathbf m^{\ell-1}-\mathbf C^\ell_{c_\ell},\quad\ell=1,2.
```

$N$ 为训练物品数量，$d$ 为 embedding 维度，$K$ 为每层聚类数，$\mathbf C^\ell\in\mathbb R^{K\times d}$ 为第 $\ell$ 层码本；NearestRep 返回最近中心向量，NearestCode 返回中心索引，$\mathbf m^\ell$ 为扣除已编码中心后的残差。原文推理公式第二层残差误写为减去 $\mathbf C^1_{c_2}$，按上下文应为 $\mathbf C^2_{c_2}$；这里明确作记号纠正，不视为真实代码实现。

最后一层使用 FSQ（Finite Scalar Quantization，有限标量量化）处理：

```math
\mathbf r=\mathbf m-\mathbf C^1_{c_1}-\mathbf C^2_{c_2},\qquad
c_3=\operatorname{FSQ}(\mathbf r).
```

$\mathbf r$ 是两级残差。原文称“binary 16-bit MLP”将其量化为 4096 个 code，但没有展开 FSQ 维度、levels、离散映射、训练损失。**16 位二进制的完整组合数是 65536，而 4096 对应 12 位，二者的关系原文不清楚**，不能自行给出确定实现。

**直觉理解**：先按大语义分组，再编码组内差异，最后用固定量化格点约束尾部编码。固定中心不能自动保证实际数据使用码的频率均匀；论文对“uniform distribution”的解释应理解为设计动机，实际效果主要由碰撞实验支持。

**模块三：多行为 Query-Former 压缩**

**功能**：将长度不同、语义不同的曝光/点击/购买历史压缩为少量连续表示，减少后续主干计算。

**输入与输出**：点击历史 $\mathbf H_{\mathrm{click}}\in\mathbb R^{H\times D}$，查询 token $\mathbf Q_{\mathrm{click}}\in\mathbb R^{M\times D}$，输出 $\mathbf F_{\mathrm{click}}\in\mathbb R^{M\times D}$。文中 $H=500,M=10,D=128$ 是解释性示例，不等同于实验最终配置；表 1 主干 Attention-Dim 为 1024。

```math
\mathbf F_{\mathrm{click}}
=\operatorname{QFormer}_{\mathrm{click}}
(\mathbf Q_{\mathrm{click}},\mathbf H_{\mathrm{click}},\mathbf H_{\mathrm{click}}).
```

$H$ 是该行为序列长度，$M$ 为压缩后 query token 数，$D$ 为维度。购买与曝光历史采用对应模块。

物品侧亦采用 Query-Former：

```math
\mathbf F_{\mathrm{item}}
=\operatorname{QFormer}_{\mathrm{item}}
(\mathbf Q_{\mathrm{item}},\mathbf I_{\mathrm{item}},\mathbf I_{\mathrm{item}}),\qquad
\mathbf f_{\mathrm{item}}
=\operatorname{MLP}(\operatorname{Flatten}(\mathbf F_{\mathrm{item}}))
\in\mathbb R^D.
```

$\mathbf I_{\mathrm{item}}$ 是物品特征序列，包含类目、价格、店铺等；$\mathbf Q_{\mathrm{item}}$ 是查询表示，$\mathbf F_{\mathrm{item}}$ 是压缩表示，Flatten 展平后通过 MLP 形成 $\mathbf f_{\mathrm{item}}$。物品特征 token 数原文未报告。

**直觉理解**：让少数 query 从较长历史中提取可重复使用的兴趣摘要，而不是让每个 decoder 层都处理完整行为序列。压缩并不免费，完整服务成本还包含预处理和缓存。

**模块四：Cross-Attention 与 Sparse MoE 自回归生成**

**功能**：每个 SID 位置根据已生成前缀和多行为历史继续预测下一层 SID，以稀疏专家扩展模型容量。

令 $\mathbf F$ 是曝光、点击、购买等压缩表示的拼接，$\mathbf S^{\ell-1}$ 表示上一层的四个 SID 位置，则原文主干可整理为：

```math
\widehat{\mathbf S}^{\ell}
=\operatorname{CrossAtt}^{\ell}
(\mathbf S^{\ell-1}\mathbf W_q^\ell,
 \mathbf F\mathbf W_k^\ell,
 \mathbf F\mathbf W_v^\ell),
\qquad
\overline{\mathbf S}^{\ell}
=\operatorname{CausalSelfAtt}(\widehat{\mathbf S}^{\ell}),
\qquad
\mathbf S^{\ell}
=\operatorname{SparseMoE}(\overline{\mathbf S}^{\ell})+\mathbf S^{\ell-1}.
```

$\ell$ 是 decoder 层号，$\mathbf W_q^\ell,\mathbf W_k^\ell,\mathbf W_v^\ell\in\mathbb R^{D\times D}$ 是查询/键/值投影；四个位置初始为 `<BOS>,s_1,s_2,s_3` 的 lookup embedding。CausalSelfAtt 使用因果 mask；MoE 是稀疏专家模块，作者采用 loss-free 专家负载均衡，但未公开详细路由与偏置更新规则。

**输出与推理**：三级 SID 的条件分布；线上通过 Beam Search 生成候选 SID 再映射 item，不使用辅助物品向量做 ANN 召回。原文未细述无效 SID 约束、碰撞时 item 选择、候选去重和最终线上 beam 宽度；RL 候选生成使用 768。

**直觉理解**：历史是外部记忆，SID 是需要逐步补全的短序列；MoE 让模型具备更多参数容量，但每个 token 只激活一部分专家。激活参数相近不代表端到端 FLOPs、延迟和通信成本完全相同。

### 2.3 Training Strategy (训练策略)

**预训练：NTP 与 item-specific 对比学习**

原文以 Softmax 简记 NTP 监督，标准交叉熵展开如下，仅用于解释其下一 token 目标：

```math
\mathcal L_{\mathrm{NTP}}
=-\sum_{t=1}^{3}\log\pi_\theta(s_t\mid\mathbf H,s_{<t}),
\qquad
\mathcal L_{\mathrm{contrastive}}
=\operatorname{InBatchContrastive}(\mathbf s_3^L,\mathbf f_{\mathrm{item}}).
```

$\pi_\theta$ 为生成模型，$\theta$ 是参数，$\mathbf H$ 为用户历史，$s_{<t}$ 为已给定 SID 前缀，$\mathbf s_3^L$ 是已读入完整目标 SID 后的最终位置表示，$\mathbf f_{\mathrm{item}}$ 是真实目标物品向量，$L$ 为最后一层。

**直觉理解**：NTP 学“生成哪个语义桶”，辅助任务让完整目标编码继续对齐类目、价格、店铺等细粒度 item 信息。负例来自 batch 内其他物品；原文未报告负例过滤、温度等细节。最后位置已读取目标完整 SID，所以作者报告超过 98% contrastive accuracy@1 **不是用户侧召回 HR@1**，也不能直接拿它证明无目标条件下的召回精度。

**后训练：以排序模型构建商业奖励**

![Figure 5：参考模型生成候选、排序模型计算奖励、策略模型联合优化](https://arxiv.org/html/2601.21770v2/onemall_rl.png)

排序模型可访问完整 user/item/cross features 和行为标签，输出比召回模型更细粒度的 CTR、CTCVR、EGPM 等预估值。

```math
r_i=\alpha\hat y_{\mathrm{ctr},i}
+\beta\hat y_{\mathrm{ctcvr},i}
+\gamma\hat y_{\mathrm{egpm},i}+\cdots,
\qquad
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}.
```

$r_i$ 是第 $i$ 个候选的融合奖励，$\hat y$ 为排序预估，CTR 表示点击率，CTCVR 表示曝光到点击再转化的联合概率；EGPM 的精确定义和单位原文未完整说明。$\alpha=1,\beta=30,\gamma=1$ 是实验人工权重，$A_i$ 为同组候选标准化 advantage（优势）。原文称其为 F1 scoring，但列出的数学式是线性加权和，不是通常的 F1 调和平均。

参考模型 $\pi_{\theta\mathrm{ref}}$ 定期从流式训练策略模型同步参数，针对模拟请求 $q$ 生成 $n$ 个候选 $o_i$，排序模型给奖励。抽取训练样本的 **2%** 跑该流程，候选 beam size 为 **768**。

**DPO：原文公式及问题**

```math
\mathcal L_{\mathrm{DPO}}
=-\sigma\left(
\lambda\log\frac{\pi_\theta(o_{\mathrm{pos}}\mid q)}
{\pi_{\theta\mathrm{ref}}(o_{\mathrm{pos}}\mid q)+\delta}
-\lambda\log\frac{\pi_\theta(o_{\mathrm{neg}}\mid q)}
{\pi_{\theta\mathrm{ref}}(o_{\mathrm{neg}}\mid q)+\delta}
\right).
```

$o_{\mathrm{pos}}$ 是最高奖励候选，$o_{\mathrm{neg}}$ 为低奖励候选，$\lambda$ 是系数（例示 0.1–0.5），$\delta$ 防止除零，$\sigma$ 按通常记号为 sigmoid。原文写成 **负 sigmoid 而不是标准 DPO 的负 log-sigmoid**；不能把标准算法公式直接替换进去并声称作者采用该实现。候选序列概率如何聚合也未说明。

**GRPO：原文公式及问题**

```math
\mathcal L_{\mathrm{GRPO}}
=-\sum_{i=1}^{m}
\min\left(
\operatorname{clip}\left(
\frac{\pi_\theta(o_i\mid q)}
{\pi_{\theta\mathrm{ref}}(o_i\mid q)+\delta},
1-\epsilon,1+\epsilon\right)A_i
\right).
```

$m$ 是从 $n$ 个候选中随机选取的数量，$\epsilon$ 为 clipping 阈值，$A_i$ 为优势。**原文 min 只给出一个表达式**，缺少标准 PPO/GRPO 中未裁剪与裁剪两项的比较；未明确 token-level/sequence-level 聚合、KL 约束、$m$ 与 $\epsilon$。因此这里保留原文并标注不完整，不据此给出可复现实现。

**联合目标**：

```math
\mathcal L
=\mathcal L_{\mathrm{NTP}}
+\mathcal L_{\mathrm{contrastive}}
+0.5\mathcal L_{\mathrm{RL}}.
```

$\mathcal L_{\mathrm{RL}}$ 对应 DPO 或 GRPO。作者发现 RL 权重过大会降低 SID accuracy，并影响有效候选比例，因此保留 NTP 防止生成分布偏离基本编码能力。实验段落仅突出 NTP 与 RL 的 1:0.5 比例，完整联合目标以上述方法部分为准。

**其他训练设置**：原文描述 one-epoch 样本训练、流式策略更新、周期性 reference 同步、视觉 encoder 冻结与直播 item tower 较低学习率；具体优化器、学习率日程、训练 batch、总 token 数、训练时长、硬件及同步周期未报告。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：快手商品卡、短视频与直播三个私有电商场景。Tokenizer 的 7000 万与 1200 万配对数已给出，但生成推荐器训练集的用户数、item 数、交互数、时间切分、冷启动划分和回放请求规模未报告。不能把 tokenizer 配对数量当作主模型训练规模。

**指标**：Acc-SID1/2/3 是三级下一 SID 的 Accuracy@1，越高越好。HR@50/100/500 是在线请求回放中实际观看 item 是否被召回到前 K，越高越好；不同 SID 层的 accuracy 是否用真实前缀条件、多个目标的请求级聚合方式，原文未详细解释。线上比较曝光、点击、订单与 GMV 相对增幅，点击增幅不等于 CTR 增幅，订单增幅不等于 CVR 增幅。

**Baselines**：SASRec-0.5B-A0.1B 被本文作为 ANN 召回基线，TIGER-0.5B-A0.1B 是 Encoder-Decoder + RQ-VAE 生成基线。作者称使用相同输入特征和相同参数标记；这显然是工业适配后的版本，不能等同于未经改造的原始 SASRec/TIGER。没有公开码本公平性、训练计算预算或具体实现细节。

**线上条件**：未报告 A/B 起止日期、样本量、流量比例、统计显著性、置信区间或明确线上对照系统组成。以下数值是作者报告结果，不能独立验证因果归因。

### 3.2 Main Results (主实验结果)

**表 1：短视频场景扩参**

| 参数 | 层数 | Attention / FFN 维度 | Heads | Experts | Acc-SID1 | Acc-SID2 | Acc-SID3 | HR@50 | HR@100 | HR@500 |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0.05B | 2 | 1024 / 4096 | 8 | 无 | 14.5% | 43.9% | 61.0% | 32.9% | 41.3% | 60.5% |
| 0.1B | 4 | 1024 / 4096 | 8 | 无 | 14.9% | 46.2% | 63.6% | 34.7% | 43.8% | 63.2% |
| 0.5B-A0.1B | 4 | 1024 / 4096 | 8 | 12/2 | 16.0% | 50.6% | 69.3% | 44.7% | 56.0% | 74.2% |
| 1.3B-A0.1B | 4 | 1024 / 4096 | 8 | 24/2 | 16.2% | 51.7% | 71.7% | 45.6% | 57.3% | 76.0% |

A0.1B 表示约 0.1B 激活参数；Expert 12/2、24/2 通常表示总专家/激活专家数量，但原文表格未显式定义该记号。

从 dense 0.1B 到 MoE 0.5B，HR@50 由 34.7% 到 44.7%，是 **+10.0 个百分点、相对 +28.82%**；到 1.3B 再增加 **0.9 个百分点、相对 +2.01%**。前一阶段同时变更架构与总容量，不是隔离变量的纯参数 scaling 实验。

![Figure 6：短视频模型容量扩大后的性能趋势](https://arxiv.org/html/2601.21770v2/scaling_log.svg)

该图与表 1 支持“所测范围内性能随容量提升”，但只有四个配置、没有拟合指数、训练算力或数据 scaling，因此不应称为已经建立严格 Scaling Law。线上部署版本采用 0.5B-A0.1B，而不是最大 1.3B。

**表 2：三个场景请求回放**

| 场景 | 方法 | HR@50 | HR@100 | HR@500 |
|---|---|---:|---:|---:|
| 商品卡 | SASRec | 23.2% | 30.4% | 45.1% |
| 商品卡 | TIGER | 29.5% | 37.1% | 53.7% |
| 商品卡 | OneMall | **34.3%** | **40.9%** | **59.3%** |
| 短视频 | SASRec | 30.2% | 41.9% | 66.3% |
| 短视频 | TIGER | 35.1% | 47.8% | 72.5% |
| 短视频 | OneMall | **44.7%** | **56.0%** | **74.2%** |
| 直播 | SASRec | 53.9% | 58.8% | 68.4% |
| 直播 | TIGER | 57.3% | 63.5% | 73.7% |
| 直播 | OneMall | **65.9%** | **69.1%** | **80.5%** |

以上均为 0.5B-A0.1B 标记。相对每个场景更强基线 TIGER 的增幅由阅读者计算：

| 场景 | HR@50 绝对 / 相对提升 | HR@100 绝对 / 相对提升 | HR@500 绝对 / 相对提升 |
|---|---|---|---|
| 商品卡 | +4.8 个百分点 / +16.27% | +3.8 个百分点 / +10.24% | +5.6 个百分点 / +10.43% |
| 短视频 | +9.6 个百分点 / +27.35% | +8.2 个百分点 / +17.15% | +1.7 个百分点 / +2.34% |
| 直播 | +8.6 个百分点 / +15.01% | +5.6 个百分点 / +8.82% | +6.8 个百分点 / +9.23% |

相对提升公式为 `(OneMall - TIGER) / TIGER × 100%`。短视频在小 K 收益特别明显、HR@500 收益较小，说明收益更偏向候选前部质量；这是结果模式的解释，不能据此独立识别具体模块贡献。不同场景的 item 池和任务难度未知，不能因直播 HR 高就判断直播模型更强。

**表 3：线上 A/B 相对变化**

| 场景 | Exposure | Click | Order | GMV |
|---|---:|---:|---:|---:|
| 商品卡 | +2.851% | +13.01% | +8.35% | **+14.71%** |
| 短视频 | +15.32% | +5.76% | +11.65% | **+10.33%** |
| 直播 | +2.78% | +2.53% | +4.47% | **+4.90%** |

这些是相对增幅，不是百分点。三个场景的 GMV 均改善，但曝光分配也发生变化，所以无法仅用本表区分“更多展示机会”和“每次展示更高商业效率”。

**重要版本口径问题**：获取到的 abs 页面摘要写“商品卡 +13.01% GMV、短视频 +15.32% Orders、直播 +2.78% Orders”，而源码摘要/正文与表 3 给出的 GMV 是 14.71%、10.33%、4.90%。abs 所列三数在表 3 实际分别属于商品卡 Click、短视频 Exposure、直播 Exposure。本文以可相互核对的**源码正文和表 3**为准，避免将摘要标签错误传播为实验结论。

### 3.3 Ablation Study (消融实验)

**表 4：奖励后训练对候选质量的影响**

| Beam Top | 策略 | CTR | CTCVR | GPM | Reward |
|---|---|---:|---:|---:|---:|
| 10 | Base | 7.816% | 0.243% | 0.0983 | 0.2493 |
| 10 | DPO | 7.834% | 0.254% | 0.0997 | 0.2543 |
| 10 | GRPO | **7.874%** | **0.266%** | **0.1020** | **0.2607** |
| 100 | Base | 4.369% | 0.106% | 0.0390 | 0.1147 |
| 100 | DPO | 4.396% | 0.110% | 0.0399 | 0.1169 |
| 100 | GRPO | **4.403%** | **0.112%** | **0.03998** | **0.1177** |
| 500 | Base | 2.188% | 0.038% | 0.0127 | 0.0463 |
| 500 | DPO | 2.210% | 0.039% | 0.0130 | 0.0470 |
| 500 | GRPO | **2.225%** | **0.041%** | **0.0132** | **0.0476** |

GRPO 在所有档位都优于 DPO 和 Base。阅读者计算，Top10 GRPO 相对 Base 的 CTCVR 提升 **9.47%**、Reward 提升 **4.57%**；相对 DPO 的 CTR 为 **+0.040 个百分点**、CTCVR 为 **+0.012 个百分点**，GPM 是 **+0.0023 绝对值、相对 +2.31%**。不要沿用正文把这些混写成含混的百分比。

Top100、Top500 的 GRPO 相对 Base Reward 分别提高约 **2.62%、2.81%**。不同 Top K 集合的平均质量下降不表示召回量增加“更差”，因为两者覆盖范围不同。

**证据边界**：该分析位于排序奖励驱动的模拟候选评估语境，原文未清楚说明表 4 CTR/CTCVR/GPM 是真实行为统计还是模型预估。不能把它当作独立线上 A/B；尤其不能用同一个 reward model 的分数上涨证明真实收益一定上涨。作者关于 GRPO 比 DPO 更充分利用组内反馈的解释合理，但没有隔离候选数与计算预算验证。

**表 5：Tokenizer 冲突与辅助任务，0.3B-A0.1B 配置**

| 变体 | Conflict | Exclusive | HR@50 | HR@100 | HR@500 |
|---|---:|---:|---:|---:|---:|
| ResKmeans | 36% | 86% | 33.9% | 43.0% | 62.6% |
| ResKmeansFSQ | 11% | 95% | 35.4% | 45.3% | 66.7% |
| +Aux Loss | 11% | 95% | +1.5% | +1.7% | +1.7% |

FSQ 将 Conflict 从 36% 降到 11%，降低 **25 个百分点、相对 69.44%**；Exclusive 从 86% 升到 95%。原文没有形式化两个比例的分母，不能简单视为互补概率。

FSQ 的 HR@50/100/500 增加 **1.5/2.3/4.1 个百分点**。辅助任务进一步改善命中率，而 Conflict/Exclusive 未改变，这支持它主要补充细粒度表示，并不直接修改固定 Tokenizer 编码。

**口径注意**：原表 Aux Loss 一行使用 `+1.5%/+1.7%/+1.7%`，没有严格区分相对百分比和百分点，故保留原写法，不据此伪造最终绝对 HR。该表模型规模不同于主实验，亦不能直接把其结果加到表 2。

**表 6：Query-Former 计算收益**

| 变体 | SeqLen | GFLOPs / sample | HR@50 | HR@100 | HR@500 |
|---|---:|---:|---:|---:|---:|
| QFormer | 160 | 9.2 | 44.7% | 56.0% | 74.2% |
| 无 QFormer | 1205 | 34.4 | +0.5% | +0.3% | +0.4% |

阅读者计算，压缩后序列 token 数减少 **86.72%**，计算量减少 **73.26%**，未压缩版本约需 **3.74 倍** GFLOPs。代价是小幅命中率下降。原表未压缩行增量的百分比口径同样不够严格，保留原数，不重构绝对值。GFLOPs 减少并不等于实测线上延迟提升 3.74 倍；服务还包括 beam、专家路由、缓存和排序。

**末尾无编号案例图**

![Tokenizer 案例：共享 SID 前缀形成语义层次，完整 SID 仍可能映射多个 item](https://arxiv.org/html/2601.21770v2/onemall_token_case2.png)

图中 `(0,*,*)` 对应女装，`(0,1220,*)` 进一步对应连衣裙，`(0,1220,378)` 对应黑色连衣裙；另一组由 `(158,*,*)` 灯笼细化到纸灯笼。完整三级 SID 下仍展示多个商品，直观说明编码是语义分组而非严格唯一物品 ID。该图只是案例，不能证明整个词表都形成同样清晰的可解释语义树。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**按业务对象设计语义空间，而非一刀切编码**：商品卡注重商业属性，视频结合商品和内容，直播结合动态双塔 embedding 与在售商品 SID。可迁移的原则是先判断“推荐对象到底是什么、会怎样变化”，再选择 Tokenizer 输入，而不是只替换一种量化器。

**长历史压缩是较扎实的工程收益点**：表 6 直接给出 34.4→9.2 GFLOPs 的成本变化与较小精度代价。对多行为工业推荐，单独编码再压缩成固定 query 集合，通常比无差别拼长历史更可控。

**用商业 reward 补充稀疏购买监督**：排序模型可提供多个候选的细粒度预估，从而将购买/价值目标注入召回。其价值在于目标对齐和 teacher distillation，不是证明推荐模型已经具备 LLM 式推理能力。

**辅助任务弥补 SID 分辨率不足**：将完整 SID 表示与类目、价格、店铺等 item 特征对齐，能在不直接修改离散码的情况下补充 item-specific 信息；表 5 中辅助损失不改变编码冲突率但提升 HR，与此机制一致。

**完整家族的离线与线上覆盖**：三个场景的所有报告 HR 指标和 GMV 均改善，为整套系统提供工业落地证据。但模块独立贡献、统计显著性与线上成本证据仍不完整。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确的后续方向**：进一步统一召回和排序能力、加入 text-based reasoning、探索多服务共享 backbone。它们是未来计划，不能写成本文已实现特性。作者还指出在线激活参数预算受限，RL 权重过高会损害 SID 预测与候选有效率。

**阅读者判断：复现信息明显不足**。FSQ 的 16-bit/4096 关系、DPO 缺 log、GRPO 单项 min、码冲突定义，以及数据切分与训练配置都未交代充分。改进应优先发布准确公式、伪代码、每层词表/量化 levels、候选有效性处理和运行预算，再讨论复现收益。

**阅读者判断：奖励模型存在代理偏差**。生成器可能利用排序模型的系统误差；线上标签又受历史曝光策略影响。可用独立留出 reward model、真实行为回放与线上实验交叉验证，并监测预估奖励上升而真实 GMV 不升的 reward hacking。对高不确定性或训练分布外候选，可增加保守奖励或校准机制。

**阅读者判断：商业目标并未被严格化为单一 GMV**。动机强调电商以 GMV 为中心，但实际奖励是 CTR、CTCVR、EGPM 等线性融合。应明确 EGPM 单位、价格与退款因素、收益约束和权重选择过程，并验证不同权重对 GMV、用户体验和长期留存的影响。

**阅读者判断：动态直播码仍有稳定性与新鲜度权衡**。降低 item tower 学习率能减缓编码变化，也可能降低快速响应能力。建议报告每小时 SID 变动率、商品更新到 embedding 生效的延迟、候选过期率及直播商品变化后的推荐收益。

**阅读者判断：尚非严格的统一单模型与 Scaling Law**。需要共享参数联合训练与分场景训练的对照、负迁移分析，以及固定数据/算力预算的 dense/MoE 比较。当前扩参实验不能外推到无限容量，也没有给出数据 scaling 或 compute-optimal 结论。

**阅读者判断：效果归因尚不足**。主表同时改变 Tokenizer、架构和 RL，缺少统一配置下完整因子消融；线上曝光量变化也可能贡献收益。可以增加相同曝光预算下的 GMV/千次展示、订单/千次展示、长尾覆盖、无效生成率与实际延迟，配合置信区间和跨时段稳定性分析。

**一句话总结**：OneMall 最值得借鉴的是“分场景业务语义编码 + 多行为压缩生成 + 排序奖励对齐”的系统组合；它提供了有价值的工业结果，但不是一个已经完全复现、严格共享参数或彻底替代线上排序的通用电商生成模型。
