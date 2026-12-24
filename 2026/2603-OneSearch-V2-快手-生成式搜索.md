# OneSearch-V2: The Latent Reasoning Enhanced Self-distillation Generative Search Framework

> **Authors**: Ben Chen, Siyuan Wang, Yufei Ma, Zihan Liang, Xuxin Zhang, Yue Lv, Ying Yang, Huangyu Dai, Lingtao Mao, Tong Zhao, Zhipeng Qian, Xinyu Sun, Zhixin Zhai, Yang Zhao, Bochao Liu, Jingshan Lv, Xiao Liang, Hui Kong, Jing Chen, Han Li, Chenyi Lei, Wenwu Ou, Kun Gai。前四位作者共同贡献；Ben Chen 与 Chenyi Lei 为通讯作者。
> **Affiliation**: Kuaishou Technology，快手，北京，中国。
> **Venue**: arXiv preprint；本次获取的元数据及源码未提供可核实的正式会议或期刊发表信息。
> **Links**: [arXiv](https://arxiv.org/abs/2603.24422) | [阅读版本 v2](https://arxiv.org/abs/2603.24422v2) | [Code](https://github.com/benchen4395/onesearch-family)
> **发表日期依据**: 首次提交 2026-03-25；阅读版本 v2 更新于 2026-05-14。文件名按首次提交年月命名。
> **正文来源**: arXiv v2 LaTeX 源码，主文件 `/data/workspace/arxiv_papers/src/2603.24422/onesearch.tex`；单文件正文，无外部 input/include/subfile 正文依赖。未编译或执行源码。
> **图片来源**: [同版本 HTML](https://arxiv.org/html/2603.24422v2)，仅用于图号、图注和真实图片 URL；正文未以 HTML 替代源码。
> **完整性**: 已完整读取摘要、引言、相关工作、方法、全部主实验、消融、结论、跨架构附录和提示词附录；关键图片链接可用。原文自身存在 TPMA 公式、奖励参数和部分实验描述的不一致，以下明确标记，不将其默默修正为已确认事实。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：电商生成式搜索既要匹配 query 的硬约束，又要根据用户历史进行个性化。OneSearch-V1 主要拟合交互日志，对宽泛、否定、知识型和长尾查询理解不够深；单独训练的奖励模型还可能放大历史分布偏差。

**Method（方法）**：先用 Qwen3-32B 将复杂意图压缩成可检索关键词，再让同一模型分别扮演“看到关键词的 teacher”和“看不到关键词的 student”，以逐 SID token 的 KL 自蒸馏将额外信息的收益内化到参数。之后用真实点击/订单、相关性及后验 CTR 构造组合奖励，并通过 TPMA-GRPO 做分位置信用分配。

**Difference（区别）**：这里的 latent reasoning 不是在线循环运行隐藏思维 token，也不是给模型增加新的推理头，而是训练时的信息不对称蒸馏。线上 student 不生成文字 CoT、不依赖实时 LLM 调用，仍直接生成商品 SID。

**Results（效果）**：快手商城内部数据上，相对 OneSearch-V1，最终 V2 的订单 HR@10 从 0.2046 提升到 0.2314，点击 HR@10 从 0.2231 提升到 0.2568；分别为读者计算的相对提升 13.10% 和 15.11%。线上表 9 报告商品 CTR +3.98%、买家量 +2.07%、订单量 +2.11%，均标记为 P<0.05。

**阅读判断**：最有价值的设计是“把 LLM 特权信息用于训练，而不是放进请求关键路径”。离线/线上证据支持系统有效，但不能据此直接认定模型学到了可解释的多步推理；TPMA 的印刷公式也还不足以独立可靠复现。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

![Figure 2：关键词生成、共享权重自蒸馏与行为反馈对齐的整体框架](https://arxiv.org/html/2603.24422v2/img/method.jpg)

Figure 2 分成三个部分：左侧离线/异步构造个性化关键词；上方共享权重的 teacher/student 输出 SID 分布；下方用位置奖励、商品奖励和 prefix gate 优化生成模型。

**数据流**：用户 query、用户身份及历史序列 → query/SID 与序列表示 → 生成模型 → 长度为 5 的商品 SID → 对应商品候选及排序。多个候选通过 beam search 生成，beam size 为 512；并不是生成 512 个自然语言答案。

**训练和服务的边界**：训练阶段 teacher 增加关键词，student 不增加；线上使用 student 的原始输入形式。关键词也可供 near-line RAG 方案使用，但最终“无需额外推理 token”的主张针对自蒸馏 student，而非实时调用 Qwen3-32B 的系统。

**SID 与表征**：论文继承 OneSearch 的 Keyword Hierarchical Quantization Encoding（KHQE，关键词层次量化编码），将商品多模态内容先压成关键文本信息，再做层次编码。图 2 将前 3 个 token 标为 RQ、后 2 个标为 OPQ，表达共享语义到独特细粒度信息的递进。词表大小、具体 embedding 维度、用户历史长度和完整 KHQE 算法未在本文给出，不应从图中自行补全。

**为什么先变成单模态关键词**：query 是文本，而商品可能有标题、多张图甚至视频。直接跨模态编码容易被互斥属性或无关细节干扰；统一成关键文本属性可以缩小 query/item 的语义差距。表 1 支持该选择，但不是所有电商多模态编码都必然劣于文本的普遍定理。

### 2.2 Core Modules (核心模块详解)

**模块一：Thought-Augmented Query Understanding（思维增强查询理解）**

- **功能**：把宽泛或隐含的需求转成可用于商品检索的具体主题，再根据个人历史筛选。
- **输入**：query；个性化阶段再加入用户画像、近期查询和点击序列。训练时还加入当前 session 已交互商品作为提示。
- **输出**：query-level keywords 或 personalized keywords；同时可以转成 keyword SIDs。自然语言关键词没有固定向量维度。
- **生成模型**：Qwen3-32B。不是线上主检索模型的参数规模。

![Figure 3：复杂查询类型、三步关键词生成及四类 CoT 训练任务](https://arxiv.org/html/2603.24422v2/cot.png)

Figure 3 展示问答、推荐、销量排行、知识、否定、替代品等复杂 query。流程是三步，而不是让小模型自由生成完整推理链：

1. **Query Analysis**：判定主要意图，识别粗到细类别，抽取显式属性，推荐满足需求的候选主题。非商品检索意图交给其他专用系统，停止后续抽词。
2. **Keyword Extraction**：主要从候选主题中抽取关键词，缺失时退回类别/属性；保持意图、类别和属性一致，合并同义词、删除营销与冗余信息，按商品热度排序。
3. **Preference Calibration**：按用户画像和历史过滤或补充关键词；训练时确保当前已交互目标相关词被保留或加入。

四类新增 SFT Stage 1 任务，由图 3 核实为：query → keywords；query SID → keyword SIDs；query + user profile + historical behavior → personalized keywords；query SID + user profile + historical behavior → personalized keyword SIDs。

**附录提示词中的约束**：query 分析不超过 300 words；一般抽词最多 8 个，每个最多 10 个汉字；个性化校准最多 5 个，每个最多 10 个汉字；关键词需各自可独立检索，输出逗号分隔。属性识别只保留 query 显式属性，不随意扩展。附录强调该 LLM 流程只用于复杂意图，其余头部 query 用 AC 自动机匹配关键词。

**直觉理解**：用户说“针织衫，不要高领”，重要监督不是让检索模型复述一段推理，而是保留“V 领/圆领”等符合否定约束的可检索主题。个性化阶段则在合法主题内缩小范围，而不是用用户偏好覆盖 query 的硬约束。

**部署方式**：关键词按不同 query 或 query/user pair 异步生成并缓存，服务于流式训练和 near-line 推断。不能把缓存命中情况下没有额外请求延迟，理解成全系统没有关键词生成成本。

**模块二：Reasoning-Internalized Self-Distillation（推理内化自蒸馏）**

- **功能**：将关键词带来的检索分布变化迁移到无关键词的 student。
- **输入**：teacher/student 共享 query、用户身份和历史输入；teacher 额外看到个性化关键词。
- **输出**：目标 SID 序列各位置的 logits；维度可写为“有效位置数 × SID 词表大小”，具体词表大小原文未报告。
- **参数关系**：完全共享同一组参数；teacher 本次 forward 停止梯度，而不是一个永久固定的外部 teacher。

```math
x^{(T)}=(\mathrm{uid},q,\mathrm{SID}_q,\mathrm{Seq}_q,
\mathrm{Seq}_{\mathrm{short}},\mathrm{Seq}_{\mathrm{long}}^{\mathrm{emb}},\mathbf{kw}),
\qquad x^{(S)}=x^{(T)}\setminus\{\mathbf{kw}\}.
```

$\mathrm{uid}$ 为用户身份，$q$ 为当前 query，$\mathrm{SID}_q$ 为 query 的 SID 表示，$\mathrm{Seq}_q$ 为历史 query 序列，$\mathrm{Seq}_{\mathrm{short}}$ 为短期行为序列，$\mathrm{Seq}_{\mathrm{long}}^{\mathrm{emb}}$ 为长期行为 embedding，$\mathbf{kw}$ 为个性化关键词。序列具体长度和 embedding 维度未报告。

在相同目标序列 $y=(y_1,\ldots,y_L)$ 的条件下，两条路径给出逐位置分布：

```math
P_t^{(T)}=\operatorname{softmax}(z_t^{(T)}/\tau),
\qquad P_t^{(S)}=\operatorname{softmax}(z_t^{(S)}/\tau),
\qquad
\mathcal L_{\mathrm{KL}}=
\frac{\tau^2}{|\mathcal V|}\sum_{t\in\mathcal V}
D_{\mathrm{KL}}\!\left(\operatorname{sg}[P_t^{(T)}]\;\middle\|\;P_t^{(S)}\right).
```

$z_t^{(T)}$、$z_t^{(S)}$ 为共享模型在 teacher/student 输入下第 $t$ 个 SID 位置的 logits；$\tau$ 为蒸馏温度；$\mathcal V=\{t:y_t\ne-100\}$ 是有效目标位置，不是 SID 词表；$\operatorname{sg}$ 表示停止梯度，显式写出源码描述的 detach 操作。KL 方向是 teacher 到 student 的 forward KL。

**直觉理解**：有额外关键词的视图提供“这些 SID code 应该更可能”的软标签；无关键词视图同时学习 ground-truth 和软标签。被迁移的是预测分布，不是逐句推理文本或显式 hidden-state 路径。teacher 使用 `torch.no_grad()`；student 更新共享参数后，下一步 teacher 也随共享参数改变。

**模块三：Consistency and Robustness（预测一致性和输入鲁棒性）**

无关键词 student 面临信息更少的输入，作者用两种正则减少其不稳定性。

```math
\mathcal L_{\mathrm{R\text{-}Drop}}=
\frac12\left[D_{\mathrm{KL}}(P_1\|P_2)+D_{\mathrm{KL}}(P_2\|P_1)\right],
\qquad P_k=\operatorname{softmax}(z_k^{(S)}),\ k\in\{1,2\}.
```

$z_1^{(S)}$ 和 $z_2^{(S)}$ 是相同 student 输入、独立 dropout mask 的两次预测，$P_1$、$P_2$ 是对应分布；KL 只计算有效 token。**直觉理解**：随机关闭不同神经元后，检索结果也应接近，不要依赖脆弱的单一路径。

```math
r_{\mathrm{adv}}=
\epsilon\frac{\nabla_e\mathcal L_{\mathrm{clean}}}
{\|\nabla_e\mathcal L_{\mathrm{clean}}\|_2},
\qquad
\mathcal L_{\mathrm{clean}}=
\mathcal L_{\mathrm{CE}}+\alpha_{\mathrm{KL}}\mathcal L_{\mathrm{KL}}
+\alpha_{\mathrm R}\mathcal L_{\mathrm{R\text{-}Drop}}.
```

$e$ 为共享 embedding 参数，$\epsilon$ 为扰动强度，$r_{\mathrm{adv}}$ 为沿损失上升方向的归一化扰动。以 $e+r_{\mathrm{adv}}$ 做额外 forward/backward，累积梯度后恢复 embedding。此处用 $\mathcal L_{\mathrm{clean}}$ 区分源码先后两次定义含义不同的 $\mathcal L_{\mathrm{base}}$，属于记号整理。

**直觉理解**：R-Drop 稳定输出空间，FGM 稳定输入 embedding 邻域；两者都增加训练计算，但不增加线上模型结构。

**模块四：Behavior Feedback Preference Alignment（行为反馈偏好对齐）**

- **功能**：同时优化 query-item 相关性、商业转化与 SID 的层次结构。
- **输入**：每个输入 $x_u$ 对应的 $G$ 个 rollout、用户已点击/购买商品 SID、相关性评分和后验 CTR。
- **输出**：商品级奖励、位置级 advantage 及更新生成模型的 RL loss。
- **负样本/采样**：RL 在同一 prompt 的生成候选组中比较；未明确报告单独的 SFT negative sampling 策略，也未给出 $G$ 的具体值。beam size 512 不应直接等同于 $G$。

相关性系统将 query-item 分成 0-Irrelevant、1-Mismatch、2-Related、3-Excellent 四档；后验 CTR 裁到 0 到 1。直接点击/订单奖励为：

```math
R_{\mathrm{C\&O}}(o_i)=
\begin{cases}
V_o,&o_i\in\mathcal S_{\mathrm{order}},\\
V_c,&o_i\in\mathcal S_{\mathrm{click}}\setminus\mathcal S_{\mathrm{order}},\\
0,&\text{其他},
\end{cases}
\qquad
R_{\mathrm{item}}(o_i)=R_{\mathrm{C\&O}}(o_i)+R_{\mathrm{CTR}}(o_i)+R_{\mathrm{FR}}(o_i).
```

$o_i$ 为生成的商品 SID，$\mathcal S_{\mathrm{order}}$、$\mathcal S_{\mathrm{click}}$ 为当前样本购买和点击目标集合，$V_o$、$V_c$ 为常数奖励。$R_{\mathrm{CTR}}$ 是后验转化信号。**[待确认]** 原文前面定义相关性奖励为 $R_{\mathrm{Rel}}$，合成公式却写 $R_{\mathrm{FR}}$，未另给 FR 定义，不能直接宣称两者已被作者严格等同。

**直觉理解**：真实行为反馈提供个性化，稠密 CTR 缓解纯订单奖励稀疏，相关性避免只追逐高点击商品。不过仍使用已有相关性系统和校准 CTR，因此“去掉独立 RM”不等于“全部奖励都无模型、无估计偏差”。

**模块五：Token-Position Marginal Advantage（TPMA，token 位置边际优势）**

标准 GRPO 将同一条 SID 的总奖励分配给每个位置，但粗粒度类别选错和末尾细粒度 code 选错，不应得到相同信用。TPMA 试图按位置归因，前缀越正确才越强化后续位置。

为忠实展示原文，下式保留其印刷记号，而不冒充一个已修正的可执行算法：

```math
R_{i,l}=\max_{s\in\mathcal T}\sum_{k=1}^{l}[o_i^k=s^k]\cdot\Delta R_{i,l},
\qquad
\Delta R_{i,l}=2[l<3]+[3\le l<L],
\qquad R_{i,0}=0.
```

$\mathcal T=\mathcal S_{\mathrm{click}}\cup\mathcal S_{\mathrm{order}}$；$l$ 是 SID 位置，$k$ 是前缀求和位置，$s$ 为目标 SID；$[\cdot]$ 是条件成立为 1 的指示函数。原文将 $\Delta R_{i,l}$ 称为边际贡献，但按字面它仅依赖 $l$，不依赖匹配结果，且求和中用的是 $\Delta R_{i,l}$ 而非 $\Delta R_{i,k}$。

```math
\hat A_{i,l}=
\frac{\Delta R_{i,l}-\operatorname{mean}_{j\in[G]}\Delta R_{j,l}}
{\operatorname{std}_{j\in[G]}\Delta R_{j,l}+\delta},
\qquad
g_{i,l}=[l=1]+[l\ge2]\frac{R_{i,l-1}}{l-1}.
```

$G$ 是 rollout 组大小，$\delta$ 为数值稳定常数，$\hat A_{i,l}$ 为同位置组内归一化 advantage，$g_{i,l}$ 是 prefix gate。作者希望正确前缀充分开放 gate，错误前缀抑制后续梯度。

**重要核对**：按上述字面 $\Delta R$，同一位置各 rollout 值相同，$\hat A_{i,l}$ 恒为 0；带权 $R_{i,l-1}$ 还可能使 $g_{i,l}>1$，与正文宣称 $g\in[0,1]$ 不符。图 2 的位置权重为 `(2,2,2,1,1)`，但 $L=5$ 时公式给出 `(2,2,1,1,0)`。此外逐位置相等的计数不等于连续正确前缀。这些问题使 TPMA 的结构监督与门控实现必须进一步核对代码/作者说明，不能只抄公式复现。

商品级和位置级信号组合为：

```math
\hat A_i^{\mathrm{item}}=
\frac{R_{\mathrm{item}}(o_i)-\operatorname{mean}_j R_{\mathrm{item}}(o_j)}
{\operatorname{std}_j R_{\mathrm{item}}(o_j)+\delta},
\qquad
\hat A_{i,l}^{\mathrm{final}}=\hat A_{i,l}+w_{\mathrm{item}}\hat A_i^{\mathrm{item}},
\qquad
\mathcal L_{\mathrm{TPMA}}=-\frac1G\sum_{i=1}^{G}\frac1L\sum_{l=1}^{L}
g_{i,l}\,r_{i,l}\,\hat A_{i,l}^{\mathrm{final}}.
```

$w_{\mathrm{item}}$ 为结构与商品价值的权衡系数，原文解释文字又称其为 $w_{\mathrm{seq}}$；$r_{i,l}=\pi_\theta(o_{i,l}\mid x_u,o_{i,<l})/\pi_{\theta_{\mathrm{old}}}(o_{i,l}\mid x_u,o_{i,<l})$ 是当前/旧策略的重要性比率，$\pi$ 为生成策略，$\theta$、$\theta_{\mathrm{old}}$ 为当前/采样时参数。

**直觉理解**：结构信号回答“在哪个层级生成对了”，商品信号回答“最终商品对用户多有价值”。原文刻意去掉 GRPO ratio clipping，并加入额外 SFT 保持稳定；但 prefix gate 只在关闭时压制梯度，本身不能保证所有非零 gate 的 importance ratio 有界。这是阅读者的数学审查，不是作者给出的结论。

### 2.3 Training Strategy (训练策略)

**多阶段训练，表 2 与实验正文**：

| 阶段 | 目标 | 主要任务与变化 |
|---|---|---|
| SFT Stage 1 | Semantic alignment | query/item ↔ SID、query/item → category、SID → category，增加四种 CoT 任务 |
| SFT Stage 2 | Co-occurrence synchronization | query ↔ item、query SID ↔ item SID，吸收日志共现关系 |
| SFT Stage 3 | User personalization | 在用户、query、短长期序列上预测目标 SID，使用关键词特权信息自蒸馏 |
| 偏好对齐 | 基础偏好拟合与多目标优化 | 先 listwise DPO，再 TPMA；RL 支持流式更新 |

**原文记号提示**：表 2 Stage 3 输出写成 $\mathrm{SID}_q$，但正文和任务目标明确是商品检索/商品 SID 预测，疑似表格记号问题；完整 DPO loss 与 listwise 构造未在本文展开。

**Loss Function**：

```math
\mathcal L_{\mathrm{SDFT}}=
\mathcal L_{\mathrm{CE}}+
\alpha_{\mathrm{KL}}\mathcal L_{\mathrm{KL}}+
\alpha_{\mathrm R}\mathcal L_{\mathrm{R\text{-}Drop}}+
\mathcal L_{\mathrm{adv}}.
```

$\mathcal L_{\mathrm{CE}}$ 是 student 对真实 SID 目标的监督；$\mathcal L_{\mathrm{KL}}$ 转移 teacher 软分布；$\mathcal L_{\mathrm{R\text{-}Drop}}$ 约束输出一致；$\mathcal L_{\mathrm{adv}}$ 是扰动输入上的 CE 与带权 KL，复用 $\alpha_{\mathrm{KL}}$。源码随后说明将普通 CE 替换为 focal loss，以缓解 SID 长尾类别不均衡，未给出其具体公式或多类别权重实现。

**直觉理解**：真实标签防止自蒸馏漂移，KL 利用关键词信息，正则迫使无关键词预测稳定；最终 RL 进一步对齐业务，而不是把所有监督简单塞进同一个未经区分的 loss。

**可核实超参数**：$\tau=1.0$，$\alpha_{\mathrm{KL}}=0.1$，$\alpha_{\mathrm R}=0.5$，FGM $\epsilon=0.6$，focal loss $\alpha=2$、$\gamma=3$。SFT/DPO/GRPO batch size 分别为 512/2048/256；beam size 为 512。训练 learning rate、schedule、epoch、硬件和总成本原文未报告。

**奖励常数不一致**：实现段按顺序写 $V_o=3,V_c=4$，却在方法段声称购买反映更强偏好。应保留原文数值并标记待核实，不自行交换为“购买 4、点击 3”。

**训练成本边界**：共享权重避免额外 teacher 参数副本，但 teacher forward、R-Drop 双 forward、FGM 额外 forward/backward、32B 关键词生成仍有计算和激活开销。因此“权重省一份”与“训练计算减半”不是同一件事；全文没有训练吞吐或成本表支持后者。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：快手商城搜索过去三个月的高可信交互对训练，最后一天日志测试。测试抽取 30,000 个有有效交互的 PV，含 30,000 个点击行为和 7,229 个订单行为。每个 PV 取 top 10 生成候选进行比较。表 1 编码对比另使用约 5M 在线点击 query-item 对，商品输入限制为标题和两张主图；跨架构附录说明各 backbone 使用同一 5M 样本集。不能直接断言全部生产训练仅有 5M 样本。

**评价指标**：HR@10 衡量 top 10 是否命中交互目标；MRR@10 衡量首个命中目标的倒数排名，均越大越好。原文未详细定义多目标订单/点击的聚合规则；报告为测试平均值，未给出重复次数或方差。有效 SID rate 衡量生成 SID 能成功映射有效商品的比例，不等于相关性、覆盖率或去重后的多样性。

**主要 baselines**：OneSearch-V1；追加 CoT 任务、direct CoT、RAG、自蒸馏及各正则；PARS、GRPO、TPMA；special-token、CODI-style、EMA teacher 和 joint teacher/student。主实验 backbone 为 BART-B，附录包括 GPT-2 和 Qwen3-0.6B。离线模型从相同原始预训练模型出发；线上以最新服务 V1 为基线，V2 使用相同训练数据。

**限制**：内部数据而非公开 benchmark；主对比强调 V1 上的升级，没有覆盖所有最新生成式检索系统。线上测试未报告流量比例、实验天数、绝对 CTR、置信区间或延迟分位数。不能把统计显著等同于所有方法之间差异均显著。

### 3.2 Main Results (主实验结果)

**表 1：编码方案**

| 方法 | 模型规模 | CUR | ICR | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| 单模态 bge-base | 109M | 4.54% | 96.88% | 0.2445 | 0.1013 |
| 单模态 Qwen3 | 0.6B | 5.11% | 97.56% | 0.2468 | 0.1025 |
| 多模态 uniecs | 200M | 4.54% | 94.62% | 0.2368 | 0.1007 |
| 多模态 bge-vl | 149M | 4.23% | 94.46% | 0.2364 | 0.1009 |
| 多模态 Qwen3-VL | 2B | 4.86% | 95.27% | 0.2389 | 0.1012 |
| 多模态 CLIP | 188M | 4.03% | 94.16% | 0.2358 | 0.1003 |
| KHQE：bge + keywords | 109M | 5.11% | 99.50% | **0.2542** | **0.1085** |

所有 embedding 后续使用统一 RQ-OPQ；KHQE 对最强直接编码 baseline Qwen3 的 Recall 和 MRR 相对提升为读者计算的约 3.00% 和 5.85%。CUR/ICR 是原文表头，本文未清楚展开定义，不自行赋予精确定义。这里的基线不包含完整 V2 训练，勿与表 5 的最终模型混比。

**表 5：BART-B 累积升级及最终 V2**

| 方法 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| OneSearch | 0.2046 | 0.0985 | 0.2231 | 0.0728 |
| 累积 + CoT tasks | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| 再 + self-distill | 0.2163 | 0.1017 | 0.2398 | 0.0757 |
| 再 + R-Drop | 0.2168 | 0.1045 | 0.2398 | 0.0760 |
| 再 + FGM | 0.2180 | 0.1047 | 0.2422 | 0.0766 |
| 再 + focal loss | 0.2214 | 0.1048 | 0.2471 | 0.0788 |
| SFT 后 + PARS | 0.2221 | 0.1067 | 0.2538 | 0.0809 |
| SFT 后 + GRPO | 0.2248 | 0.1106 | 0.2481 | 0.0798 |
| SFT 后 + TPMA | 0.2265 | 0.1136 | 0.2498 | 0.0815 |
| **OneSearch-V2** | **0.2314** | **0.1151** | **0.2568** | **0.0833** |

原文 `\+` 表示在前一个模型上累积增加，`+` 表示从 SFT 模型分别追加任务。PARS、GRPO、TPMA 三行不是互相逐级追加。最终 V2 结合 listwise DPO 与 TPMA，不能将其全部差额归因于 TPMA 单独作用。

| 最终 V2 对 V1，读者计算 | 绝对增量 | 百分点增量 | 相对增幅 |
|---|---:|---:|---:|
| Order HR@10 | 0.0268 | +2.68 | +13.10% |
| Order MRR@10 | 0.0166 | +1.66 | +16.85% |
| Click HR@10 | 0.0337 | +3.37 | +15.11% |
| Click MRR@10 | 0.0105 | +1.05 | +14.42% |

相对增幅按 `(V2 − V1) / V1 × 100%` 计算。相对最强的非最终模型，每列 baseline 不同：Order HR/Order MRR/Click MRR 的最强 baseline 为 TPMA，Click HR 为 PARS；相应相对增幅约 2.16%/1.32%/2.21%/1.18%（此处按 Order HR、Order MRR、Click MRR、Click HR 顺序列出）。V2 在四列均最优，但收益应区分“大幅优于 V1”和“较已有强升级进一步小幅提升”。

**Figure 4：有效 SID rate**

![Figure 4：各阶段的有效 SID rate](https://arxiv.org/html/2603.24422v2/img/sid_rate.png)

最终点击 SID rate 为 98.90%，订单为 99.15%。该结果支持生成格式和商品映射有效性，但图中并非每次升级都单调改善，例如 CoT tasks 与 R-Drop 的某些位置有下降。

**表 9：线上相对收益，基线为服务 OneSearch-V1**

| 方法 | Item CTR | PV CTR | PV CVR | Buyer volume | Order volume |
|---|---:|---:|---:|---:|---:|
| V2_RAG | +0.52% | +0.77% | +0.63% | +1.04% | +1.07% |
| V2_Reason | +2.59% | +1.42% | +2.21% | +1.50% | +1.57% |
| **V2** | **+3.98%** | +1.17% | **+2.90%** | **+2.07%** | **+2.11%** |

表中各数均标为 P<0.05。这里是相对百分比收益，不是 CTR 增加 3.98 个百分点。V2_RAG 在线变体的文字定义是增加 Stage 1 CoT 任务，不能仅因名字 RAG 就认定每个请求实时检索/调用 LLM。

最终 V2 并非每个指标都高于 Reason：PV CTR 从 +1.42% 变成 +1.17%，而商品 CTR、CVR、买家量、订单量更好。这反映多目标权衡，不应写成全指标严格单调升级。

**原文在线数值冲突**：引言将 +2.90% 写成 Buyer volume，并另写 GMV +3.45%；摘要及表 9 给 Buyer +2.07%，表 9 的 +2.90% 实际属于 PV CVR。笔记主结果以详细实验表 9 为准，GMV 仅记为引言中的未在主表验证数字，不作为可靠核心结果。

**表 10：人工搜索体验**

抽样 200 个 query、3,200 个 query-item 对，比较相同曝光位置。

| 版本 | Page Good Rate | Item Quality | Query-Item Relevance |
|---|---:|---:|---:|
| V2_Reason | +1.12% | +0.28% | +1.01% |
| V2_Full | +1.37% | +0.55% | +1.65% |

这些数值沿用原文 `%` 写法；原文未清楚说明是相对变化还是绝对百分点，也未披露标注一致性和置信区间，不擅自转换口径。

**Figure 5、6：分层收益与冷启动**

![Figure 5：按 PV 排序的头部、中部和尾部商品行业 CTR 收益](https://arxiv.org/html/2603.24422v2/img/industry_ctr_gains.png)

Figure 5 汇总多次 A/B 的行业收益，作者称绝大多数行业改善，服饰、鞋类、美妆、五金电器等宽泛意图较多的行业更明显。

![Figure 6：最近一次 A/B 的用户、query 与商品分层 CTR 相对收益](https://arxiv.org/html/2603.24422v2/img/ctr_freq.png)

| 分层维度 | 分组 | Item CTR 相对增益 |
|---|---|---:|
| 用户 | Low-U / Middle-U / High-U | +4.52% / +4.91% / +4.99% |
| Query | Head / Middle / Tail | +5.01% / +4.88% / +5.37% |
| 商品 | Hot / Warm / Cold | +4.81% / +5.69% / +6.16% |

Head query 定义为每日 PV>1000，Middle 为 100<PV<1000，Tail 为 PV<100，边界等号归属未说明。Cold 是上线 7 天内且无交互商品；Hot 是叶子类目销量 top 10%；用户档位结合搜索频率、点击/购买数量与消费金额，具体阈值未报告。

这些数据支持长尾 query 与冷商品受益较大，但 Low-U 并非用户分组里增益最大的。Figure 6 来自最近一次实验，Figure 5 跨多次实验，表 9 是主线上报告；这些绝对收益不应混成同一批样本的加权均值。

### 3.3 Ablation Study (消融实验)

**表 3、4：显式 CoT、输入关键词与新增任务不是一回事**

| 方法，表 3 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| baseline | 0.2046 | 0.0985 | 0.2231 | 0.0728 |
| + CoT tasks | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| + direct CoT | 0.0898 | 0.0189 | 0.1013 | 0.0146 |
| + RAG | **0.2139** | **0.1011** | **0.2327** | **0.0743** |

| 方法，表 4 | Head HR@10 | Head MRR@10 | Tail HR@10 | Tail MRR@10 |
|---|---:|---:|---:|---:|
| baseline | 0.2362 | 0.0817 | 0.1952 | 0.0733 |
| + CoT tasks | 0.2419 | 0.0829 | 0.1963 | 0.0734 |
| + direct CoT | 0.1116 | 0.0180 | 0.0809 | 0.0120 |
| + RAG | **0.2438** | **0.0845** | **0.1973** | **0.0779** |

先让小模型输出文本 CoT 再输出 SID，效果大幅下降；把关键词作为输入反而提升。说明对该模型和任务，文字推理与数字 SID 混合生成并不划算，但不能推广成“所有显式推理必然损害检索”。实验消融段有一处将输入层增强错写为 `+ direct CoT`，此处以方法解释和表格对应的 `+ RAG` 为准。

**表 6：独立正则与自蒸馏上的独立追加**

| 方法 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| Baseline | 0.2046 | 0.0985 | 0.2231 | 0.0728 |
| Baseline + R-Drop | 0.2124 | 0.1020 | 0.2292 | 0.0733 |
| Baseline + FGM | 0.2109 | 0.1011 | 0.2279 | 0.0732 |
| Baseline + Focal | 0.2074 | 0.1010 | 0.2237 | 0.0723 |
| Self-Distill | 0.2163 | 0.1017 | 0.2398 | 0.0757 |
| Self-Distill + R-Drop | 0.2168 | 0.1045 | 0.2398 | 0.0760 |
| Self-Distill + FGM | 0.2168 | 0.1050 | 0.2380 | 0.0757 |
| Self-Distill + Focal | 0.2161 | 0.1042 | 0.2385 | 0.0753 |

自蒸馏的完整路径对 V1 提升订单 HR 1.17 个百分点、点击 HR 1.67 个百分点，但它已包含前面的 CoT tasks；不能把全部增量纯粹归因于 KL。R-Drop 在蒸馏后仍稳定提高排序；FGM/Focal 单独加在蒸馏上可能损害点击 HR，Focal 也轻微降低订单 HR。表 5 全组合仍明显更好，说明效果有交互，不是每个模块都单调增益。

**表 7：无关键词 student 可以优于有关键词 baseline**

| 配置 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| Base (S) | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| Base (T) | 0.2139 | 0.1011 | 0.2327 | 0.0743 |
| Self-Distill (T) | 0.2155 | 0.1015 | 0.2397 | 0.0756 |
| Self-Distill (S) | **0.2163** | **0.1017** | **0.2398** | **0.0757** |

S/T 分别是无关键词/有关键词输入。自蒸馏 student 四列都高于 Base(T)，且略高于其自身 teacher 视图。这支持关键词带来的信息收益能转移到无关键词服务，而非必须在线检索关键词；作者关于 student 优于 teacher 的鲁棒性解释仍是推测，差异非常小，未给显著性。

**表 8、11：不同内化策略**

| 方法，表 8 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| Baseline | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| Special-token | 0.2092 | 0.0999 | 0.2335 | 0.0739 |
| Latent + CODI | 0.2105 | 0.0985 | 0.2269 | 0.0714 |
| EMA-mode | 0.2097 | 0.1009 | 0.2317 | 0.0746 |
| Joint-mode | 0.2156 | 0.1016 | 0.2348 | 0.0748 |
| **Self-mode** | **0.2163** | **0.1017** | **0.2398** | **0.0757** |

Self-mode 全列最优。表 11 进一步给 CODI + projection 的四列为 0.2092/0.0998/0.2270/0.0717，CODI + projection + KL 为 0.2084/0.1002/0.2230/0.0720，仍弱于 KL self-distill。作者认为逐 SID 位置的输出分布监督比单个蒸馏 token 的 L1 隐层对齐更直接，且混合目标可能冲突；这属于解释假说，未给梯度冲突或因果机制实验。

**附录表 12、13：跨 backbone 累积实验**

| Backbone / 方法 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| GPT-2 Baseline | 0.2088 | 0.0993 | 0.2270 | 0.0733 |
| + Self-distill | 0.2128 | 0.1011 | 0.2325 | 0.0734 |
| 再 + R-Drop | 0.2168 | 0.1012 | 0.2380 | 0.0755 |
| 再 + FGM | 0.2195 | 0.1030 | 0.2430 | 0.0775 |
| 再 + Focal | **0.2230** | **0.1050** | **0.2520** | **0.0802** |
| Qwen3-0.6B Baseline | 0.2195 | 0.1012 | 0.2503 | 0.0769 |
| + Self-distill | 0.2266 | 0.1060 | 0.2568 | 0.0794 |
| 再 + R-Drop | 0.2275 | 0.1070 | 0.2625 | 0.0800 |
| 再 + FGM | 0.2295 | 0.1082 | 0.2629 | 0.0809 |
| 再 + Focal | **0.2310** | **0.1089** | **0.2632** | **0.0815** |

这支持蒸馏与正则不局限于 encoder-decoder，但并未对 GPT-2/Qwen 复现完整 TPMA 线上系统，因此“全部创新跨架构验证”强于现有证据。

**附录表 14、15：跨架构 teacher/student 验证**

| Backbone / 配置 | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---:|---:|---:|---:|
| GPT-2 Base (S) | 0.2088 | 0.0993 | 0.2270 | 0.0733 |
| GPT-2 Base (T) | 0.2115 | **0.1098** | 0.2298 | 0.0732 |
| GPT-2 Self-Distill (T) | 0.2098 | 0.1002 | 0.2306 | 0.0729 |
| GPT-2 Self-Distill (S) | **0.2128** | 0.1011 | **0.2325** | **0.0734** |
| Qwen3 Base (S) | 0.2195 | 0.1012 | 0.2503 | 0.0769 |
| Qwen3 Base (T) | 0.2232 | 0.1035 | 0.2550 | 0.0785 |
| Qwen3 Self-Distill (T) | 0.2241 | 0.1042 | 0.2533 | 0.0780 |
| Qwen3 Self-Distill (S) | **0.2266** | **0.1060** | **0.2568** | **0.0794** |

**重要例外**：附录文字称两种 backbone 的 Self-Distill(S) 均全面优于 Base(T)，但 GPT-2 订单 MRR 0.1011 小于 Base(T) 的 0.1098。该表还将 student 的 0.1011 加粗，和最大值不符；以上按源码实际数值保留，是否存在表格录入错误待确认。

**业务干预探索**：3.18 活动中给新商家商品增加相关性奖励 $R_{\mathrm{rel}}^{\mathrm{new}}=R_{\mathrm{rel}}^{\mathrm{ori}}+1$，作者称排名提升。未给数值或流量对照；这验证了可配置目标的操作思路，不能作为“无损提高新商家流量”的定量证据。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**训练特权信息与请求路径解耦**：关键词只作为 teacher 的额外输入，无关键词 student 可以保留收益。对低延迟搜索来说，这是比直接加大在线推理 token 更容易落地的路线，也可迁移到冷启动属性、外部知识和更丰富用户上下文的训练辅助。

**针对 SID 输出空间做蒸馏**：不要求自然语言 CoT 与数字 code 混合生成，逐位置 KL 直接作用于目标输出分布。表 3 的 direct CoT 失败以及表 7 的无关键词 student 提升，分别给出设计动机和结果支撑。

**正则与信息不对称的配合**：R-Drop/FGM/focal 分别处理输出波动、输入扰动和长尾分布。表 6 暴露单独加模块可能退化，表 5 和跨架构附录给出组合收益，较“所有模块都有效”的简单叙述更有工程启发。

**不只看离线命中率**：论文同时报告商业 A/B、人工相关性、SID 有效率和冷商品/长尾 query 分层收益。虽然口径披露有限，仍比仅用单一 click benchmark 更接近部署关切。

**结构化信用分配值得进一步研究**：SID 层次不同，位置正确性与商品价值应分开衡量。TPMA 的思路可迁移到树状标签、分层商品码或其他结构化输出，但要先厘清实际公式与实现。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的方向**：继续设计 beyond-logs 训练以补长尾交互稀疏；统一商品、视频、直播等异构内容的 SID；面向 agentic search 构造低延迟、稳定的在线学习机制。

**阅读者审查：需要优先核实的复现问题**：TPMA 位置权重、真实边际匹配量、prefix reward 是否加权、gate 的归一化，以及最后一个 token 是否奖励；相关性 $R_{\mathrm{Rel}}/R_{\mathrm{FR}}$ 的对应；$V_o=3,V_c=4$ 的实际实现；Stage 3 目标 SID；GPT-2 订单 MRR 和引言在线业务数字。这些不是正文读取缺失，而是原文自身不一致。

**阅读者推断：推理内化的证据有限**：HR/MRR 提升可来自 soft-label smoothing、更多辅助语义监督或训练正则，未必证明多步推理机制。可增加等量非推理关键词、随机关键词、shuffled user profile、同目标非推理标签蒸馏等对照，并专门评估否定、替代品和组合约束的泛化。

**阅读者推断：训练特权信息可能含标签后见信息**：当前 session 交互商品被用于校准关键词，合法训练特权信息本身不构成线上泄漏，但评估 teacher/RAG 时必须明确是否只用请求前可见历史。建议做严格时间截断、训练/测试关键词生成分离，以及去掉 current-session label 注入的消融。原文未充分说明测试端这些字段的构建，不断言已发生泄漏。

**阅读者推断：真实点击也有曝光与流行度偏差**：取消独立 RM 不能自动消除日志偏差。关键词按热度排序、CTR 奖励和点击目标仍可能推动头部商品。建议加入曝光校正、随机探索流量、长尾覆盖/新颖性/多样性和用户跨周期指标，才能验证“缓解信息茧房”而不仅是短期 CTR 提升。

**阅读者推断：prefix gate 不能替代 ratio 的稳定性证明**：即便修正后 $g\in[0,1]$，当 $g>0$、$r$ 极大时仍可能产生过大更新。建议报告 ratio 分布、梯度范数、训练 KL、collapse 频率，并对比有/无 clipping、不同 gate、固定/加权 prefix match 的稳定性。

**阅读者推断：无额外服务延迟需要资源审计**：应补 P50/P95/P99 延迟、QPS、GPU 成本、缓存命中率、新 query 延迟、异步 32B 生成预算和更新时效。当前论文能支持“线上 student 不增加结构或 CoT token”，但缺少端到端资源表支持“整体系统零额外成本”。

**阅读者推断：组件归因尚未完全隔离**：最终 V2 相比 TPMA 单行还使用 listwise DPO 等组合。建议以相同训练 token/epoch/样本量控制，单独比较 DPO、TPMA、DPO→TPMA、标准 GRPO 和不同奖励构成，并给多随机种子方差与指标权衡。

**结论**：OneSearch-V2 最可靠的核心启发是“训练阶段利用关键词特权信息，用共享权重的逐 token 蒸馏换取无关键词服务收益”。其电商生成式搜索实证较完整，推理机制解释、TPMA 数学定义和系统成本披露仍需进一步验证；复现时宜先验证自蒸馏，再在明确奖励及门控定义后加入 RL。
