# UniVA: Unified Value Alignment for Generative Recommendation in Online Advertising at Tencent

> **Authors**: Xinxun Zhang, Yuling Xiong, Yangru Huang, Jiale Zhou, Zhengkai Guo, Zhennan Pang, Junbang Huo, Jingwen Wang, Xuyang Sun, Enming Zhang, Jiaguang Jin, Changping Wang, Yi Li, Jun Zhang, Xiao Yan, Jiawei Jiang, Jie Jiang。
> **Affiliation**: 武汉大学、腾讯、北京大学；第一作者 Xinxun Zhang 属于武汉大学。前四位作者共同一作，Jun Zhang、Jiawei Jiang、Jie Jiang 为通讯作者。
> **Venue**: arXiv preprint，2026。未核实正式会议或期刊；源码中的 ACM 2018、占位 DOI 和 Conference acronym 'XX' 属于模板字段，不作为发表信息。
> **Links**: [arXiv](https://arxiv.org/abs/2605.05803) | [阅读版本 v2](https://arxiv.org/abs/2605.05803v2)。原文未提供项目代码链接。
> **发表日期依据**: 首次提交 2026-05-07；本次阅读 v2，更新于 2026-07-29。文件名按首次提交年月命名。
> **正文来源**: `https://arxiv.org/src/2605.05803v2`；主源码 `/data/workspace/arxiv_papers/src/2605.05803/sample-sigconf-arxiv.tex`，参考文献 `sample-base.bib`。正文没有额外的 input/include 子文件，未降级到 PDF。
> **图片来源**: 同版本 [arXiv HTML](https://arxiv.org/html/2605.05803v2)，仅用于图号、图注、图片实际链接与对应关系。Figure 1、2、5、6 为 PNG，Figure 3、4、7 以 object 标签提供 SVG；链接均从页面提取，未猜测文件名。架构图已下载并核对。
> **完整性**: 已完整阅读摘要、引言、预备知识、全部方法与实验、结论及附录 A–G，包括相关工作、优化细节、CSID 分析、案例、局限、实施及指标细节。七张图的同版本资源链接均已提取；笔记嵌入最相关图片。工业数据绝对规模、部分超参数、显著性与时延等是原文未报告，不是正文读取缺失。

## 1. Quick Overview (快速概述)

**Problem**：生成式推荐按用户历史生成广告的 Semantic ID（SID，语义标识符），但“容易生成”不等于“商业价值高”。价值可能在三处丢失：语义分桶混合不同商业属性、前缀 beam search 过早剪掉低概率高价值广告、全局检索把 beam 容量浪费在当前请求不可投放的广告上。

**Method**：UniVA 把商业价值贯穿表示、学习和在线搜索：前两层保留语义 SID，最后一层换成商业 CSID；共享解码器同时预测 next-token logits 与 token 级行动价值；用 SL 和 eCPM-aware PPO 交替训练，在线将两头分数融合，再在请求级合法 trie 中搜索。

**Difference**：GPR 等方法已有商业信号，UniVA 不是首次“在生成式广告推荐中加入价值”，而是强调价值必须在候选产生之前就影响前缀选择，且表示、价值学习、可投放约束保持一致。PPO 得到的 action-value head 不仅用于训练，还同时服务于离线 MCTS 和在线 Generation-as-Ranking（GAR）。

**Results**：在腾讯工业数据上，完整模型相对 `GPR + SID Decoder` 的 HR@100 提升 **37.04%**；在微信视频号 20% 流量、2026-03-07 至 03-11 的线上测试中，相对生产基线 GMV 提升 **1.50%**。Amazon 两个公开集也有提升，但只采用语义 SID 和评分价值代理，并未验证完整广告 CSID 流程。

![Figure 1：商业价值在 SID 表示、前缀解码与请求无关检索三个阶段流失](https://arxiv.org/html/2605.05803v2/motivation.png)

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

![Figure 2：UniVA 总架构，包括商业 SID、双头解码器、SL–RL 训练和请求约束在线搜索](https://arxiv.org/html/2605.05803v2/model.png)

广告先经过离线 tokenizer：文本、图像、视频等语义信息生成粗到细的语义前缀，优化目标、ROI 目标、行业、bid 生成商业末 token。用户属性、自然内容行为、环境和历史广告交互输入 HSTU encoder，得到请求条件化表示；共享 SID decoder 对每个前缀输出生成分数和商业行动价值。离线通过 beam 与 MCTS 收集完整路径，经生产排序组件构建的模拟器取得终局 eCPM；在线不运行模拟器或 MCTS，而是在过滤后的 trie 上用双头融合分数做 beam search。

**数据与维度**：请求 $x=(u,c,\mathbf{x}_{1:T})$ 包含用户 $u$、请求上下文 $c$ 和长度 $T$ 的历史行为。广告 $i$ 映射为 $s_i=\Phi(i)=(s_i^1,\ldots,s_i^L)$，工业设置 $L=3$；主配置前两层语义词表各为 2048，末层商业词表预算 2048。输入序列长度 2048，decoder embedding 维度 256；encoder 输出的完整张量维度及全部输入字段 embedding 细节原文未报告。

正文将输入类型命名为 $U,O,E,I$：User、Organic、Environment、Item Token。总图使用了部分不同的符号标记，笔记以正文定义为准，不据图中的字母自行新增字段。

必须区分三种“价值”：商业属性是 tokenizer 输入；终局 eCPM 是模拟器反馈；$q_\phi$ 是当前请求与前缀条件下、选择某个 token 的预计下游回报。bid 并不直接等于 eCPM，CSID 也不是价值标签。

### 2.2 Core Modules (核心模块详解)

**模块一：Commercial SID Tokenization**

**功能与输入输出**：用语义属性 $x_i^s$ 形成上层 SID，用商业属性 $x_i^c=(x_i^o,x_i^r,x_i^{\mathrm{ind}},x_i^b)$ 形成末 token；四个商业字段分别为 optimization goal、ROI target、industry 和 bid。

```math
(s_i^1,\ldots,s_i^{L-1})=\Phi_{\mathrm{sem}}(x_i^s),\qquad
s_i^L=\Phi_{\mathrm{com}}(x_i^c).
```

这里 $\Phi_{\mathrm{sem}}$ 复用 GPR 的 RQ-KMeans+，$\Phi_{\mathrm{com}}$ 为商业离散化，$L$ 为 SID 长度。**直觉理解**：先把内容相近的广告放在共同语义分支，再在叶子层区分“商业条件相近、出价接近”的广告，而不是让末层继续只表达内容。

商业 tokenizer 分为属性压缩、组合键构建、组内等频 bid 分桶三步。原始属性笛卡尔积太稀疏，所以先保留高频值，再把长尾归并。

```math
x_i^{o'}=\phi_{\mathcal O}(x_i^o),\quad
x_i^{r'}=\phi_{\mathcal R}(x_i^r),\quad
x_i^{\mathrm{ind}'}=\phi_{\mathcal I}(x_i^{\mathrm{ind}}),\qquad
k_i=(x_i^{o'},x_i^{r'},x_i^{\mathrm{ind}'}).
```

$\phi_{\mathcal O},\phi_{\mathcal R},\phi_{\mathcal I}$ 分别是三类属性的压缩映射，带撇符号表示压缩后属性，$k_i$ 为组合键。优化目标尾部按 bid 分布相似性聚类；ROI 与行业尾部归入 fallback。原文实现保留覆盖 99% 样本的优化目标与 ROI，最终得到 25、8 类；行业取覆盖约 75% 样本的前 9 类，加 fallback 共 10 类。

组合键支持度低于 $m_{\min}=3$ 时并入保留的 fallback key。注意支持度阈值 $m_{\min}$ 与每键最小分桶数 $b_{\min}$ 是不同概念。

```math
\mathcal B_k=\{x_i^b\mid k_i=k\},\qquad
w_k=\frac{|\mathcal B_k|}{\sum_{k'\in\mathcal K}|\mathcal B_{k'}|},
\qquad
\{n_k^\star\}=\arg\max_{\{n_k\}}
\left[-\sum_{k\in\mathcal K}w_k\log\frac{w_k}{n_k}\right],
```

```math
\sum_{k\in\mathcal K}n_k\leq V,\qquad
b_{\min}\leq n_k\leq\min(b_{\max},|\mathcal B_k|),\qquad n_k\in\mathbb Z_{>0}.
```

$\mathcal K$ 是压缩并合并后的键集合；$\mathcal B_k$ 是键 $k$ 下的 bid 样本集合，实践中保留样本频次；$w_k$ 是其样本占比；$n_k$ 是给该键分配的 bid 桶数；$V=2048$ 是总商业词表预算，$b_{\min}=3,b_{\max}=25$ 是每键分桶界限。

**直觉理解**：组内等频分桶使每个 token 的经验概率约为 $w_k/n_k$，最大化全局 token 熵鼓励把更多分辨率给密集商业群体，而不是给每个键机械地分配同样数量的桶。它优化的是 token 使用平衡，不是直接优化 GMV。

```math
s_i^L=\psi\big(k_i,b_{k_i}(x_i^b)\big).
```

$b_k(\cdot)$ 按键 $k$ 的经验分位数返回桶索引，$\psi$ 将“键、桶”映射为全局商业 token。未见过的新键走 fallback，其分位数由合并后的 fallback bid 分布估计。商业 token ID 是类别编号，不具有数值大小顺序。

**广告桶解析**：CSID 仍是多对一，不是每个 token 路径唯一对应一条广告。

```math
\mathcal A(y)=\{i\mid\Phi(i)=y\},\quad
\mathcal A_x(y)=\mathcal A(y)\cap\mathcal I(x),\quad
\rho_x(y)=\arg\max_{i\in\mathcal A_x(y)}x_i^b.
```

$y$ 为完整路径，$\mathcal A(y)$ 为对应广告桶，$\mathcal I(x)$ 为本请求合法广告库存，$\rho_x$ 为 bid 优先解析器。线上和离线 reward simulation 使用同一规则。**直觉理解**：生成决定“找哪一桶”，然后从可投放桶内选 bid 最大的广告；因此“无额外 reranker”不意味着“没有任何叶子内选择规则”。bid 并列时的 tie-breaking 原文未报告。

![Figure 6：十条游戏广告保留相同语义前缀，四种 bid 被商业末 token 分开](https://arxiv.org/html/2605.05803v2/CSID.png)

Figure 6 中，原来十条广告全部位于 $[0,1071,307]$，bid range 为 0.09；CSID 保留 $[0,1071]$，用商业叶 token 91–94 分开四种 bid，每个新叶子的 bid range 为 0。这个案例说明的是桶内商业一致性，不是全量线上收益。

**模块二：可扩展共享解码器**

**功能与输入输出**：以 HSTU encoder 输出 $h=\mathrm{Enc}(U,O,E,I)$ 和已生成 SID 前缀为输入，产生当前位置隐状态 $z^{(l)}$。每个 block 先 cross-attention 注入请求信息，再 causal self-attention 建模 SID 依赖。

```math
\widetilde z_{1:l}^{(d)}=\mathrm{CrossAttn}(Q=z_{1:l}^{(d)},K=h,V=h),
\qquad
\widehat z_l^{(d)}=\mathrm{SelfAttn}
(Q=\widetilde z_l^{(d)},K=\widetilde z_{1:l}^{(d)},V=\widetilde z_{1:l}^{(d)}).
```

$l$ 是 SID 位置，$d$ 是 block 索引；$Q,K,V$ 是注意力 query、key、value。Cross-attention 对 encoder states 完全可见，SID self-attention 则只能看当前及之前的 token。

Sparse MoE（稀疏专家混合）提供条件化容量：

```math
g=\mathrm{Softmax}(W_r\widehat z),\quad
\mathcal M=\mathrm{TopK}(g,K_{\mathrm{exp}}),\quad
\bar g_m=\frac{g_m}{\sum_{j\in\mathcal M}g_j},\qquad
z^{\mathrm{next}}=E_0(\widehat z)+\sum_{m\in\mathcal M}\bar g_m E_m(\widehat z).
```

此式省略位置与 block 下标以便阅读；$W_r$ 为路由权重，$g$ 为专家概率，$\mathcal M$ 是激活专家集合，$K_{\mathrm{exp}}$ 是每 token 的 Top-K 专家数，$E_0$ 为始终激活的共享专家，$E_m$ 为路由专家。原文使用历史专家负载调整 routing bias 做动态负载均衡，但未完整报告其更新细节。

MoR-style（递归参数共享）增加有效深度：

```math
u_l^{(0)}=\ell_{\mathrm{in}}(e_l,h),\qquad
u_l^{(r)}=\ell_{\mathrm{mid}}(u_l^{(r-1)},h),\quad r=1,\ldots,R,
\qquad z^{(l)}=\ell_{\mathrm{out}}(u_l^{(R)}).
```

$e_l$ 为当前位置输入表示，$\ell_{\mathrm{in}},\ell_{\mathrm{mid}},\ell_{\mathrm{out}}$ 分别是输入、中间、输出变换，$R$ 为固定递归预算，$u_l^{(r)}$ 为第 $r$ 次递归状态。**直觉理解**：MoE 扩展“不同请求选不同专家”的容量，MoR 通过重复调用共享中间变换增加计算深度。本文是固定预算递归，不能直接等同于原始 MoR 工作中的动态自适应 token 深度机制。

**模块三：Generation-as-Ranking 双头**

**功能与输入输出**：共享隐状态输入生成头 $f_{\mathrm{gen}}$ 与行动价值头 $f_{\mathrm{value}}$；每一层各输出一个长度为 $|\mathcal S_l|$ 的向量，分别表示 token logits 与 token 行动价值。

```math
o_{\mathrm{gen}}^{(l)}=f_{\mathrm{gen}}(z^{(l)}),\qquad
o_{\mathrm{value}}^{(l)}=f_{\mathrm{value}}(z^{(l)}),
\quad \pi_\theta(\cdot\mid s_{<l},h)=\mathrm{Softmax}(o_{\mathrm{gen}}^{(l)}),
\quad q_\phi(s_{<l},a;x)=o_{\mathrm{value}}^{(l)}[a].
```

$\mathcal S_l$ 是第 $l$ 层词表，$s_{<l}$ 是已生成前缀，$a$ 是候选 token；$\theta$ 表示策略侧参数，$\phi$ 表示行动价值侧参数，两者共享 decoder trunk。$\pi_\theta$ 是生成策略，$q_\phi$ 是选择 $a$ 后的下游商业回报估计，不是完整广告路径的独立排序分数。

```math
\ell_{\mathrm{GAR}}^{(l)}[a]
=o_{\mathrm{gen}}^{(l)}[a]+\alpha_l q_\phi(s_{<l},a;x),\qquad \alpha_l\geq0.
```

$\ell_{\mathrm{GAR}}$ 是融合 logits，$\alpha_l$ 为在验证集选定、线上固定的层级校准系数。原文未报告其具体值。**直觉理解**：在早期前缀选择时，就允许“生成概率不最高、但预期回报更高”的 token 留在 beam 中；不能等广告完整生成后才考虑商业价值。

$\alpha_l=0$ 恢复的是经过 RL 训练的生成策略，不是未经价值优化的 SL baseline。$\alpha_l>0$ 才启用双头显式融合。将 logits 与归一化回报相加需要尺度校准，这是系数的关键作用。

**模块四：Value-Aware Constrained Serving**

**功能与输入输出**：基于当前请求筛出合法广告，构造只保留可投放完整路径的 trie；以 GAR logits 为排序依据，在合法动作上执行 beam search，输出 SID 路径，再做桶内 bid 解析。

全创意库存为 $\Omega$，每日随机抽样约 500 万条创意形成服务库 $\Omega'\subset\Omega$ 并重建全局 trie。请求依次执行用户定向过滤、广告预算/投放状态过滤、创意频控/重复曝光/内容合规过滤，得到 $\mathcal I(x)\subseteq\Omega'$。叶子桶空则删叶，内部节点无子节点则递归剪枝，得到 $\mathcal T_x$。

```math
\mathcal V(s_{<l};\mathcal T_x)
=\{a\in\mathcal S_l\mid(s_{<l},a)\in\mathcal P(\mathcal T_x)\},\qquad
m_x(a\mid s_{<l})=
\begin{cases}
0,&a\in\mathcal V(s_{<l};\mathcal T_x),\\
-\infty,&\text{otherwise}.
\end{cases}
```

$\mathcal P(\mathcal T_x)$ 为合法前缀集合，$\mathcal V$ 为当前节点合法下一 token 集，$m_x$ 是硬可行性 mask。**直觉理解**：trie 只回答“能不能投”，不回答“值不值钱”；价值排序来自双头，而不是 trie。

```math
\log\widetilde\pi_x^{(l)}(a\mid s_{<l},h)
=\log\mathrm{Softmax}(\ell_{\mathrm{GAR}}^{(l)}+m_x)[a],
\qquad
\mathrm{Score}_x(s_{\leq l})
=\sum_{t=1}^{l}\log\widetilde\pi_x^{(t)}(s_t\mid s_{<t},h).
```

$\widetilde\pi_x$ 为 mask 后融合策略，$\mathrm{Score}_x$ 为累积 log-probability；每步保留分数最高的 $B$ 个合法前缀。注意这里不是简单累加 raw eCPM：每个前缀上的融合 logits 经合法集合 softmax 后再累计对数概率，其归一化也会影响路径排序。

线上不运行 MCTS、不调用独立 learned value model、不执行全局生成后 reranking；但会计算共享 decoder 上的行动价值头，并执行确定性叶子解析。服务库随机抽样限制了可达库存，不能把 trie 的可行集理解为全广告库所有可投放广告。

### 2.3 Training Strategy (训练策略)

**监督学习**：固定 CSID 后，SL 用真实下一广告 SID 训练共享 trunk 和生成头。

```math
\mathcal L_{\mathrm{SL}}
=-\sum_{(x,s^\star)\in\mathcal D_{\mathrm{SL}}}
\sum_{l=1}^{L}\log\pi_\theta(s_l^\star\mid x,s_{<l}^\star).
```

$\mathcal D_{\mathrm{SL}}$ 为监督样本集，$s^\star$ 为目标 SID。**直觉理解**：保持用户相关性及稳定的合法 SID 生成，避免奖励优化把行为分布完全带偏。原文没有将传统 item negative sampling 作为核心训练机制；next-token 分类通过词表 softmax 竞争，其它候选在 RL 中由轨迹搜索获得。

**轨迹收集与奖励**：冻结一轮开始的 $\pi_{\mathrm{old}},q_{\mathrm{old}}$，取 beam 与 MCTS 路径的并集。

```math
\mathcal C(x)=\mathcal C_{\mathrm{beam}}(\pi_{\mathrm{old}})
\cup\mathcal C_{\mathrm{mcts}}(\pi_{\mathrm{old}},q_{\mathrm{old}})
=\{y^{(1)},\ldots,y^{(K_{\mathrm{traj}})}\},
\qquad R_{\mathrm{eCPM}}^{(k)}=g_{\mathrm{eCPM}}(h,\rho_x(y^{(k)})).
```

$K_{\mathrm{traj}}$ 为收集轨迹数；$g_{\mathrm{eCPM}}$ 使用近期生产快照及冻结的 pCTR、pCVR 组件评估已解析广告。原文没有完整披露针对全部计费目标的 eCPM 计算式，不能自行补成统一的 bid×CTR×CVR。

```math
\mu_R=\frac1{K_{\mathrm{traj}}}\sum_k R_{\mathrm{eCPM}}^{(k)},\qquad
\sigma_R=\sqrt{\frac1{K_{\mathrm{traj}}}\sum_k(R_{\mathrm{eCPM}}^{(k)}-\mu_R)^2},
\qquad \bar R^{(k)}=\frac{R_{\mathrm{eCPM}}^{(k)}-\mu_R}{\sigma_R+\epsilon_r},
\qquad r_l^{(k)}=0\ (l<L),\quad r_L^{(k)}=\bar R^{(k)}.
```

均值和标准差均在同一请求内部计算，$\epsilon_r>0$ 保证数值稳定，$r_l$ 为第 $l$ 步奖励。**直觉理解**：模型学习同一请求内候选的相对商业优劣，降低不同流量请求的 eCPM 尺度差异；$q$ 预测的训练尺度因而不是未经归一化的真实货币单位。

MCTS 使用 PUCT：

```math
a^\star=\arg\max_{a\in\mathcal V(n)}
\left[\bar Q(n,a)+c_{\mathrm{puct}}\pi_{\mathrm{old}}(a\mid x,s_n)
\frac{\sqrt{N(n)}}{1+N(n,a)}\right].
```

$n$ 为前缀节点，$s_n$ 为其 SID 前缀，$N(n),N(n,a)$ 为节点与边访问次数，$c_{\mathrm{puct}}>0$ 为探索系数，$\bar Q$ 为回传估值。未访问的边使用 $q_{\mathrm{old}}$ 初始化；访问后改为穿过该边的已完成轨迹的归一化终局奖励均值。**直觉理解**：生成概率提供搜索先验，价值估计引导去探索低概率但可能高收益的分支，模拟器回报再修正预测。MCTS 仅用于离线采样。

**PPO 与 action-value 回归**：为每个前缀，将新旧生成策略在合法动作集合上重新归一化，记为 $\pi_\vartheta^{\mathcal V}$，$\vartheta\in\{\theta,\mathrm{old}\}$。

```math
\pi_\vartheta^{\mathcal V}(a\mid x,s_{<l})=
\frac{\mathbb I[a\in\mathcal V_l]\pi_\vartheta(a\mid x,s_{<l})}
{\sum_{a'\in\mathcal V_l}\pi_\vartheta(a'\mid x,s_{<l})},\qquad
V_l^{\mathrm{old}}=\sum_{a\in\mathcal V_l}
\pi_{\mathrm{old}}^{\mathcal V}(a\mid x,s_{<l})q_{\mathrm{old}}(s_{<l},a;x).
```

$\mathcal V_l$ 为该请求和前缀的合法下一 token 集；$V_l^{\mathrm{old}}$ 是旧策略下的状态价值基线，终止后的 $V_{L+1}^{\mathrm{old}}=0$。这里直接对 action-value 按策略求期望，不需要另建 state-value 网络。

```math
\delta_l=r_l+\gamma V_{l+1}^{\mathrm{old}}-V_l^{\mathrm{old}},\qquad
\widehat A_l=\operatorname{sg}\left(\sum_{j=0}^{L-l}(\gamma\lambda)^j\delta_{l+j}\right),\qquad
\widehat G_l=\operatorname{sg}(\widehat A_l+V_l^{\mathrm{old}}),
\qquad \rho_l(\theta)=\frac{\pi_\theta^{\mathcal V}(a_l\mid x,s_{<l})}
{\pi_{\mathrm{old}}^{\mathcal V}(a_l\mid x,s_{<l})}.
```

$\delta_l$ 为时序差分残差，$\gamma$ 为折扣系数，$\lambda$ 为 GAE 参数，$\widehat A_l$ 为优势，$\widehat G_l$ 为固定回报目标；$\operatorname{sg}$ 停止目标梯度，$\rho_l(\theta)$ 为 importance ratio，不要与广告解析函数 $\rho_x(y)$ 混淆。

```math
\mathcal L_{\mathrm{PPO}}=-\mathbb E\left[\sum_{l=1}^L
\min\left(\rho_l\widehat A_l,
\operatorname{clip}(\rho_l,1-\epsilon,1+\epsilon)\widehat A_l\right)\right],
\qquad
\mathcal L_{\mathrm{RL}}=\mathcal L_{\mathrm{PPO}}
+\lambda_v\mathbb E[(q_\phi(s_{<l},a_l;x)-\widehat G_l)^2].
```

$\epsilon$ 为 PPO clipping 范围，$\lambda_v$ 为价值回归权重，期望对采集轨迹及相应 token 样本求取。PPO 更新共享 trunk 与 generation head；回归更新共享 trunk 与 action-value head。**直觉理解**：策略被终局商业反馈带向高回报路径，价值头则学习每个已选动作的回报，且训练完继续用于在线前缀排序。

**为什么不是 GRPO**：作者强调标准 GRPO 无显式 critic，不能直接提供 UniVA 所需的前缀 action-value。本文采用 PPO 加行动价值回归，是为了复用 $q$，不意味着理论上 GRPO 不能再加辅助价值头。线上 V2→V3 同时变更 PPO 学习与 GAR，因此实验不能单独证明 PPO 优于 GRPO。

**交替目标与训练技巧**：

```math
\mathcal L_{\mathrm{train}}=\mathbb I_{\mathrm{SL}}\mathcal L_{\mathrm{SL}}
+\mathbb I_{\mathrm{RL}}\mathcal L_{\mathrm{RL}}.
```

两个 indicator 表示当前是 SL 还是 RL batch；这不是每个 batch 都把两种损失加起来。更新后的 $q$ 再改善下一轮轨迹采集。报告的优化器是 Adam，学习率 0.001，batch size 16，输入长度 2048。SL/RL batch 比例、warm-up 时长、总步数、$\gamma,\lambda,\epsilon,\lambda_v$、MCTS 预算、轨迹数及层级 $\alpha_l$ 具体值原文未报告。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**公开数据**：Amazon Reviews 的 Industrial_and_Scientific 与 Office_Products，去除交互少于 5 的用户和物品，每用户序列截断至 10 条，按时间顺序以 8:1:1 分为 train/validation/test。

| 数据集 | 物品数 | 训练实例 | 验证实例 | 测试实例 |
| --- | ---: | ---: | ---: | ---: |
| Industrial | 3,685 | 36,259 | 4,532 | 4,533 |
| Office | 3,459 | 38,924 | 4,866 | 4,866 |

公开集不含 bid、ROI、行业、广告目标或 eCPM 模拟器；模型保留语义 SID，以 interaction-level rating 为用户满意度价值代理，rating 不参与 SID 构建。因此公开实验检验的是 decoder 的迁移性，不是商业 CSID 的效果。

**工业数据**：腾讯混合广告与自然内容流量，含 session 用户行为、文本元数据、封面/视频帧视觉表示和商业字段。去近重复、重平衡类别后按 80%/20% 划分训练测试。绝对样本数、用户数、工业数据时间窗口、验证集构造与严格时间切分细节原文未报告。691,317 是商业同质性分析的抽样广告数，约 500 万是线上 serving library 创意数，不能当作工业训练集规模。

**基线与公平性**：公开集覆盖 GRU4Rec、Caser、SASRec、HSTU、TIGER、LCRec、BIGRec、D³、S-DPO、MiniOneRec；工业主基线为 `GPR + vanilla SID Decoder`。工业表 2 同时改变 tokenizer、容量及 RL，虽报告参数与 FLOPs，却不是全体计算等价对照。公开 baseline 的完整调参预算、重复次数和统一参数量原文未详细报告。

**指标**：HR@K 为命中率，NDCG@K 为考虑名次的归一化折损累计增益，均越高越好。工业另用 GMV-weighted next-conversion set 评估商业价值：

```math
\mathrm{ValueHR@K}=\frac{\sum_{t=1}^T\mathrm{gmv}_{i_t}\mathbb I(i_t\in R_t^K)}
{\sum_{t=1}^T\mathrm{gmv}_{i_t}},\qquad
\mathrm{wNDCG@K}=\frac{\sum_{t=1}^T w_t\mathrm{NDCG}_t@K}{\sum_{t=1}^T w_t},
\quad w_t=\log_{10}(1+\mathrm{gmv}_{i_t}).
```

$T$ 为评估请求数，$i_t$ 为请求 $t$ 的真实转化物品，$R_t^K$ 为模型 Top-K 候选集，$\mathrm{gmv}_{i_t}$ 为其成交价值，$w_t$ 为对数 GMV 权重。ValueHR 衡量召回覆盖了多少真实成交价值，wNDCG 重视高价值转化的名次。训练奖励是预测 eCPM，离线价值指标是实际转化 GMV，二者不是同一标签口径。

线上 GMV 是归因到实验广告的成交总额；GMV(normal) 用相同归因但排除 ROI 广告，**不是**“普通归一化 GMV”的缩写。两指标先按分配的实验流量归一化，再计算相对 control 的 lift。

### 3.2 Main Results (主实验结果)

**公开集：表 1**

下表压缩保留 UniVA 与每个指标的最强 baseline。相对提升由阅读者按 `(UniVA-baseline)/baseline×100%` 计算，非百分点。

| 数据集 | 指标 | 最强 baseline | baseline | UniVA | 相对提升 |
| --- | --- | --- | ---: | ---: | ---: |
| Industrial | HR@3 | MiniOneRec | 0.1143 | 0.1160 | 1.49% |
| Industrial | NDCG@3 | MiniOneRec | 0.1011 | 0.1031 | 1.98% |
| Industrial | HR@5 | MiniOneRec | 0.1321 | 0.1359 | 2.88% |
| Industrial | NDCG@5 | MiniOneRec | 0.1084 | 0.1113 | 2.68% |
| Industrial | HR@10 | MiniOneRec | 0.1586 | 0.1632 | 2.90% |
| Industrial | NDCG@10 | MiniOneRec | 0.1167 | 0.1202 | 3.00% |
| Office | HR@3 | MiniOneRec | 0.1217 | 0.1319 | 8.38% |
| Office | NDCG@3 | MiniOneRec | 0.1088 | 0.1173 | 7.81% |
| Office | HR@5 | MiniOneRec | 0.1420 | 0.1496 | 5.35% |
| Office | NDCG@5 | MiniOneRec | 0.1172 | 0.1246 | 6.31% |
| Office | HR@10 | D³ / MiniOneRec | 0.1634 | 0.1689 | 3.37% |
| Office | NDCG@10 | S-DPO | 0.1255 | 0.1308 | 4.22% |

UniVA 在十二项指标上均最优，Office 低 K 增益更明显。Office NDCG@10 应与 S-DPO 比，而非固定与 MiniOneRec 比。原表中 Industrial 的 D³ NDCG@3=0.0991、NDCG@5=0.0989 存在随 K 增大略下降的现象；对单一正例、统一评估集合的常规 NDCG 口径而言值得核查，但原文未解释，笔记不擅自改值。

**工业主结果：表 2**

| 逐步配置 | SID decoder 参数 | 推理 FLOPs | 相对 Base 的 HR@100 提升 |
| --- | ---: | ---: | ---: |
| GPR + SID Decoder | 3M | 4.1G | 0.00% |
| + CSID | 3M | 4.1G | 5.78% |
| + Deeper Decoder | 7M | 7.1G | 6.10% |
| + MoR | 5M | 7.1G | 13.56% |
| + Sparse MoE | 60M | 8.5G | 18.40% |
| + eCPM-aware RL，含 GAR | 62M | 8.5G | 32.01% |
| UniVA Full | 80M | 23.2G | 37.04% |

参数和 FLOPs **仅包括 SID decoder，不包含 encoder**。表 2 没有给出 HR@100 的绝对值，因此不能将 37.04% 写成“提升 37.04 个百分点”，也不能根据表 3 不同设置的 3.23% 擅自反推出表 2 Full 的绝对 HR。

CSID 在不增加 decoder 参数/FLOPs 的情况下带来 5.78% 相对增益，属于较清楚的低成本贡献。RL+GAR 从 18.40% 提升到 32.01% 是两种配置相对共同 Base 的 lift 差，不是后者相对前者的直接提升。阅读者换算后，RL+GAR 相对上一配置约提升 **11.49%**，Full 相对 RL 配置约提升 **3.81%**；Full FLOPs 则从 8.5G 增至 23.2G，约为 **2.73 倍**。

Full 增益来自进一步扩容：递归预算 $R=2\to4$，有效层数 4→6，路由专家 16→64，激活专家 4→16；embedding=256，expert hidden=128 保持不变。不能把表 2 最后一行额外增益解释为“新增 trie”的独立效果。

**码本与 CSID：表 3**

表中数值为百分比值，例如 4.20 表示 HR=4.20%，不是相对 lift。

| SID 设置 | HR@1 | HR@10 | HR@32 | HR@50 | HR@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3×2048 semantic SID | 0.09% | 0.72% | 1.60% | 2.15% | 3.23% |
| 3×8192 semantic SID | 0.10% | 0.83% | 2.06% | 2.77% | 4.03% |
| 2×2048 SID + CSID | **0.14%** | **1.02%** | **2.17%** | **2.84%** | **4.20%** |
| 2×8192 SID + CSID | 0.09% | 0.92% | 1.98% | 2.63% | 3.84% |

2×2048+CSID 相对 3×2048 的五个 cutoff 提升分别为 55.56%、41.67%、35.63%、32.09%、30.03%。HR@100 从 3.23% 到 4.20%，绝对增加 **0.97 个百分点**，相对增加 **30.03%**。在 8192 语义词表下换成固定 2048 商业末层反而低于原三层语义 SID，说明商业划分不能脱离语义分辨率和监督密度谈“越细越好”。作者将其归因为码本不匹配与监督碎片化，这是实验解释，而非一般性定理。

**价值覆盖与桶质量：Figure 3、4、7**

![Figure 3：四种 SID 设计在 GMV 加权转化集上的 ValueHR 和 wNDCG](https://arxiv.org/html/2605.05803v2/fig_43_value.svg)

2×2048 SID+CSID 在 ValueHR@10/32/50 和 wNDCG@32/50 最好；K=100 时 ValueHR=0.0677、wNDCG=0.0554。语义-only 变体在最紧的部分 cutoff 仍略强，CSID 并非所有价值指标所有 K 都全面胜出。这组比较共享 UniVA 训练与解码机制，主要隔离 SID 设计差异，不能单独证明 RL 或 GAR 的贡献。图中其它完整曲线数值未在正文逐点列出，本笔记不凭视觉估计补数。

![Figure 4：完整 SID 路径内 bid 标准差和范围的 Mean、P75、P99 对比](https://arxiv.org/html/2605.05803v2/fig_441_csid_quality.svg)

加入 CSID 后，多数路径级 bid dispersion 统计约下降一个数量级，说明“同一完整路径”内的商业差异更小。商业一致性是表示质量证据，但不等同于“用户条件下 eCPM 最优”，因为 bid 只是商业价值的一部分。

![Figure 7：商业属性同质性，包括控制前两层语义前缀后的条件 R² 与类别叶子纯度](https://arxiv.org/html/2605.05803v2/commercial_attribute_homogeneity_en.svg)

在 691,317 条抽样广告上，末 token 对 effective bid 的条件 $R^2$ 从 57.6% 升至 99.2%，expected ROI 从 51.2% 升至 89.9%；CRM industry、product type 纯度保持较高，optimization goal、ROI goal、smart-bid type 更一致。这验证商业编码确实表达了目标商业属性，也需注意这些属性本就参与 tokenizer，不是完全独立的下游验证。

**线上：表 4**

| 在线版本 | 相对共同生产基线 GMV lift | GMV(normal) lift |
| --- | ---: | ---: |
| V0：SID + GRPO | +0.22% | +0.45% |
| V1：V0 + decoder scaling | +0.36% | +0.77% |
| V2：V1 + CSID | +1.03% | +1.17% |
| V3：UniVA，PPO action-value learning + GAR | **+1.50%** | **+1.42%** |

A/B 在微信视频号 20% 生产流量上运行 2026-03-07 至 03-11。V1→V2 的共同基线 lift 差为 GMV **0.67 个百分点**，V2→V3 为 **0.47 个百分点**；它们不是单个版本相对前一版本的直接百分比。V3 相对 V2 若按共同 control 换算，GMV 约增加 0.465%，这是阅读者计算，非原文单独 A/B 报告。

线上证据说明整套流程可带来业务收益，但原文未报告置信区间、p-value、随机化单元、各组流量细分、长期保留效果、广告收入或利润 uplift。**GMV +1.50% 不能替换成收入 +1.50%**。

### 3.3 Ablation Study (消融实验)

表 2 是逐步叠加配置，不是每个模块分别移除的完整 factorial 消融。CSID、decoder 深度、MoR、MoE、RL+GAR、Full 扩容逐行变化，因此可看互补增益，但存在多个因素耦合。

**容量与共享**：Deeper Decoder 由 2 层扩至 4 个独立层；MoR 在 4 个有效层下用递归共享，参数从 7M 降至 5M、FLOPs 保持 7.1G，HR 相对 Base 的提升从 6.10% 增至 13.56%。这是参数共享/计算分配的有趣结果，但原文没有系统给出多随机种子以验证稳健性。

**商业 tokenizer 策略：Figure 5**：Classify-then-Bin + equal-frequency 最均衡，token entropy $H_{\mathrm{tok}}=7.487$，实际词表 1939，接近预算 2048。Direct Binning 混合异质商业条件，Cluster-then-Bin 的稳定性与词表效率较差；equal-width 对长尾 bid 敏感。原文未明确熵值所用对数底，不能据数值写成明确“比特”。

**trie 约束单独比较**：共享相同 fused scorer、beam width=300，global beam 后过滤只剩 48 条合法 SID 路径，personalized trie search 返回 300 条；平均 bid 从 1.29 升至 11.44。阅读者计算，合法路径数是 6.25 倍，平均 bid 是约 8.87 倍。bid 单位、请求样本规模及分布原文未报告；这不是 eCPM 或 GMV 的 8.87 倍提升。

**缺失的独立消融**：没有完整报告“PPO 有/无 GAR”“GAR 有/无 MCTS”“GRPO+相同 action-value head”“各层 $\alpha_l$ 灵敏度”“随机服务库大小”“桶内最高 bid 与最高预测 eCPM 解析”对照。因此不能从联合提升分离每项设计的纯贡献。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把价值损失定位到候选形成前**：如果高价值广告早在前缀 search 被剪掉，后面的 reranker 无法补救。UniVA 在 tokenization 和 prefix scoring 两处提前引入商业区分，契合生成式广告推荐的结构性问题。

**同一个行动价值头贯穿离线和在线**：$q$ 既用于 PPO baseline 的期望、又用于 MCTS 未访问边初始化、还进入在线 GAR。价值头不是训完丢掉的 critic，避免另建在线排序模型；这一设计可迁移到其它短时域结构化生成任务。

**把硬约束与软价值清晰分开**：trie 决定可行性，GAR 决定优先级。beam 固定时，提前掩码让有限容量更有效，48→300 的合法路径比较提供了直接机制证据，而非仅讲模型能力。

**商业末层设计具有低成本可测试性**：不延长 SID、不增加 baseline decoder FLOPs 即获得 5.78% 相对 HR 增益；相比一开始大规模扩容，先检查桶内商业异质性、构建商业叶子是更容易验证的工程路径。

**主结果有工业闭环但不过度外推**：既有离线 HR/价值覆盖，也有真实线上 GMV。公开集则明确采用评分代理、不伪装成广告数据。这使读者能区分方法迁移性和商业落地证据。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者指出的局限**：依赖结构化商业属性和模拟 eCPM，reward model 噪声、拍卖分布迁移会弱化效果；CSID 离线固定，bid 与库存却动态变化，需增量 tokenization；当前目标主要是相关性与短期商业回报，未显式优化长期用户满意度、广告主公平与市场多样性；线上验证仅一个平台，公开集的评分代理不能复现完整商业设定。

**阅读者推断一：MCTS/beam 采样与标准 PPO 的策略一致性需补证**。PPO importance ratio 使用合法集合上的 $\pi_\theta/\pi_{\mathrm{old}}$，但轨迹来自 beam 和价值引导 MCTS，它们的选择分布通常不等于直接从 $\pi_{\mathrm{old}}$ 采样。原文未明确给出对搜索诱导采样偏差的校正。可比较纯 stochastic on-policy rollout、beam、MCTS 的同预算训练，或记录实际采样概率并分析 off-policy correction；这是方法核查点，不是已被证明的实现错误。

**阅读者推断二：回报归一化与在线融合可能受候选集漂移影响**。请求内均值/方差取决于采样轨迹集合，MCTS 又不断改变该集合；线上 $\alpha_l$ 固定，$q$ 与 raw logits 的尺度是否随分布变化仍需监控。建议报告不同流量组的 $q$ calibration、$\alpha_l$ 灵敏度和不同采样预算下的稳定性。

**阅读者推断三：CSID 的商业一致性可能牺牲动态适配**。bid 穿越分位数桶会改变叶 token；若频繁重建商业码本，历史 SID label 和模型输出空间可能失配。可测试固定 quantile 边界、小步移动边界、带版本码本或增量蒸馏，量化 bid 更新后的映射变化率、冷启动命中率和线上收益。

**阅读者推断四：桶内最高 bid 不必等于最高 eCPM**。同一 CSID 桶内的 CTR/CVR 仍可能不同。若把 $q$ 的终局回报完全绑定于最高 bid resolver，模型学到的是该解析规则下的价值，而非桶内最优可投放广告的价值。应在同样计算预算下比较最高 bid、最高 frozen eCPM 与轻量条件化 resolver。

**阅读者推断五：服务库抽样与可行性工程成本未充分量化**。每日随机 500 万创意可能遗漏稀有高价值广告；trie 构建、过滤和请求级剪枝的时延、内存以及最坏情况复杂度未报告。建议对比随机、价值分层及覆盖率约束抽样，并补 p50/p95/p99 latency、QPS、KV cache、trie 内存和候选覆盖。

**阅读者推断六：Full 扩容的效率需要公平对照**。最后约 3.81% 的相对 HR 增益对应约 2.73 倍 decoder FLOPs，且 encoder 未计入。应比较同 FLOPs 的 dense decoder、MoE、不同 beam budget 和 GAR 简化配置，以判断模型扩容与搜索预算谁更划算；少数点的容量趋势也不足以证明严格 scaling law。

**阅读者推断七：因果归因与长期商业指标仍不足**。线上 V3 同时换 PPO 和启用 GAR，无法分离两者作用；短期五天实验缺少显著性信息。建议同参数、同 reward、同采样与同 trie 的 2×2 PPO/GRPO×GAR 开关实验，加长期 holdout，并同时看广告收入、GMV、用户体验、预算消耗与广告主 ROI。

**一句话总结**：UniVA 的主要启发不是“给生成模型加一个价值 loss”，而是让价值影响候选的表示和前缀去留，再让请求约束在搜索中即时生效；现有结果支持这条工程路线，但独立模块贡献、搜索采样一致性、动态码本和服务效率仍需更完整验证。
