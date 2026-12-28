# UniVA: Unified Value Alignment for Generative Recommendation in Online Advertising at Tencent

> **Authors**: Xinxun Zhang, Yuling Xiong, Yangru Huang, Jiale Zhou, Zhengkai Guo, Zhennan Pang, Junbang Huo, Jingwen Wang, Xuyang Sun, Enming Zhang, Jiaguang Jin, Changping Wang, Yi Li, Jun Zhang, Xiao Yan, Jiawei Jiang, Jie Jiang。
> **Affiliation**: 武汉大学、腾讯、北京大学。第一作者 Xinxun Zhang 属武汉大学；前四位作者共同一作。
> **Venue**: arXiv preprint，2026；未核实正式发表会议或期刊。源码中的 2018 年 ACM 会议信息是模板占位，不能用作发表依据。
> **Links**: [arXiv v2](https://arxiv.org/abs/2605.05803v2) | [PDF v2](https://arxiv.org/pdf/2605.05803v2)。原文及 abs 页面未提供可确认的代码仓库链接。
> **发表日期依据**: 首次提交 2026-05-07；本笔记阅读最新 v2，修订日期 2026-07-29。文件命名依据首次提交年月。
> **正文来源**: 从 `https://arxiv.org/src/2605.05803` 获取的最新源码，主文件 `/data/workspace/arxiv_papers/src/2605.05803/extracted/sample-sigconf-arxiv.tex`。`00README.json` 指定其为主入口，无外部正文 input/include 文件；没有降级到 PDF。
> **图片来源**: `https://arxiv.org/html/2605.05803` 的 figure 元素；其实际图片 src 指向同版本 `2605.05803v2`。架构图已直接核对。Figure 3、4、7 未提取到可用 img src，采用源码图注及正文中报告的数据作文字说明。
> **完整性**: 已完整读取摘要、引言、方法、训练、全部主实验、结论及附录 A–F，包括优化细节、CSID 策略、案例、局限和实现细节。正文无已知缺失；部分图没有可直接引用的图片 URL，未猜测图片地址或补造图中数值。

---

## 1. Quick Overview (快速概述)

**Problem（问题）**：把广告召回改写成 SID 的 next-token generation（下一 token 生成）后，最容易生成的广告不一定最有商业价值。价值会在三个环节流失：语义 token 把不同出价的广告混在一起；beam search 在前缀阶段剪掉低概率但高价值的路径；请求不可投放的分支浪费有限 beam 容量。

**Method（方法）**：UniVA 在同一条生成链路中完成三层对齐：用商业属性和出价构造最后一层 CSID；用共享解码器的 generation head 与 action-value head 同时考虑相关性和未来商业回报；在线用个性化 trie 先约束合法路径，再在合法空间内做价值融合 beam search。其与 GPR 等工作的主要区别不是“首次考虑商业信号”，而是把价值区别、前缀学习和在线可行性贯通起来，并复用同一个动作价值头。

**Results（效果）**：腾讯视频号广告离线 HR@100 相对 GPR+SID Decoder 基线提升 37.04%；2026-03-07 至 03-11、20% 生产流量的 A/B 实验中，GMV 相对同期生产对照提升 1.50%。公开 Amazon Office 的 HR@3 从 0.1217 提升到 0.1319，读者计算相对提升 8.38%；但公开数据不使用 CSID，只以评分作为用户效用监督，不能据此证明商业价值对齐。

**一句话理解**：不要等广告生成完才算商业价值，而要让“商业差异可被 token 表达、未来价值可在前缀处估计、不可投放路径可在搜索前被排除”。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

输入请求为 $x=(u,c,\mathbf{x}_{1:T})$，分别表示用户、请求上下文和历史交互。广告包含文本/图片/视频语义信息，以及优化目标、ROI 目标、行业和 bid 等商业属性。

整体流程如下：

1. 离线广告编码：语义属性经 RQ-KMeans+ 构造前两层语义 SID，商业属性经压缩、组合分组及组内出价分桶构造最后一层 CSID，形成长度 3 的标识。
2. 请求表征：沿用 GPR 输入 schema 与 HSTU encoder，编码用户、自然内容行为、上下文及广告历史。
3. 共享 SID decoder：cross-attention 注入请求表征，causal self-attention 建模已生成 SID，MoE 与固定递归参数共享扩大有效容量。
4. 双头输出：生成头给出下一 token logits；动作价值头为该层每个 token 估计请求条件下的后续回报。
5. 离线训练：SL 与 RL batch 交替；beam 和 MCTS 收集完整路径，模拟器给出终局 eCPM，用 PPO 更新生成策略并回归动作价值。
6. 在线服务：generation/value logits 融合，个性化 trie 排除不可投放分支，约束 beam search 输出完整 SID，再从叶桶选出具体广告。

![Figure 2：UniVA 的 CSID 构造、双头解码、离线 SL/RL 和在线约束搜索](https://arxiv.org/html/2605.05803v2/model.png)

图 2 在训练区域分别画出 policy/value 分支是为了说明职责；正文明确二者共享 encoder/decoder 主干，不应理解成在线部署两个独立完整模型。MCTS 和 eCPM 模拟器仅用于离线。

**维度与规模**：decoder embedding dimension 为 256，输入序列长度配置为 2048；工业 SID 长度为 3，典型各层码本规模为 2048，商业 token 预算为 2048。双头在第 $l$ 层的输出均为 $|\mathcal S_l|$ 维向量；encoder 状态的完整张量形状、attention head 数等原文未报告。

### 2.2 Core Modules (核心模块详解)

**模块一：Commercial SID Tokenization（商业 SID 构造）**

功能是让广告在保留粗语义组织的同时，显式区分商业属性与出价；不是把 eCPM 奖励直接离散化成 SID。

输入为语义属性 $x_i^s$ 和商业属性 $x_i^c=(x_i^o,x_i^r,x_i^{\mathrm{ind}},x_i^b)$。输出为广告 $i$ 的长度 $L$ 的离散路径：

```math
(s_i^1,\ldots,s_i^{L-1})=\Phi_{\mathrm{sem}}(x_i^s),
\qquad s_i^L=\Phi_{\mathrm{com}}(x_i^c).
```

$\Phi_{\mathrm{sem}}$ 为 RQ-KMeans+ 语义映射，$\Phi_{\mathrm{com}}$ 为商业映射；工业配置 $L=3$。最后一层商业 token 替换原来的第三层语义 token，而非额外加长序列。

首先独立压缩优化目标、ROI 和行业：

```math
x_i^{o'}=\phi_{\mathcal O}(x_i^o),\qquad
x_i^{r'}=\phi_{\mathcal R}(x_i^r),\qquad
x_i^{\mathrm{ind}'}=\phi_{\mathcal I}(x_i^{\mathrm{ind}}),
\qquad
k_i=(x_i^{o'},x_i^{r'},x_i^{\mathrm{ind}'}).
```

$\phi_{\mathcal O},\phi_{\mathcal R},\phi_{\mathcal I}$ 是对应属性的压缩函数，$k_i$ 是组合 key。高频值保留，长尾值合并，避免原始属性笛卡尔积产生巨大稀疏词表。

| 属性或配置 | 原文实际设置 |
|---|---|
| 优化目标 | 保留覆盖 99% 样本的值，其余按 bid 分布聚类，最终 25 类 |
| ROI | 保留覆盖 99% 样本的值，其余 fallback，最终 8 类 |
| 行业 | 保留覆盖 75% 样本的前 9 个一级行业，其余 fallback，最终 10 类 |
| 组合 key 最低支持量 | $m_{\min}=3$，少于该量并入保留的 fallback key |
| 每个保留 key 的 bid 桶数 | $b_{\min}=3$，$b_{\max}=25$，同时不超过该 key 样本数 |
| 商业词表预算 | 2048；构造策略分析中实际得到 1939 个 token |

在每个 key 内对 bid 做 equal-frequency binning（等频分桶）。设 $\mathcal B_k$ 是 key $k$ 下的出价集合，$w_k$ 是其样本比例，$n_k$ 为分配给该 key 的桶数：

```math
w_k=\frac{|\mathcal B_k|}{\sum_{k'}|\mathcal B_{k'}|},
\qquad
\{n_k^\star\}=\arg\max_{\{n_k\}}
\left[-\sum_k w_k\log\frac{w_k}{n_k}\right],
\quad
\sum_k n_k\le V,
\quad
b_{\min}\le n_k\le\min(b_{\max},|\mathcal B_k|).
```

$V$ 是词表预算，$n_k$ 是正整数，$b_{\min},b_{\max}$ 是每个 key 的桶数上下限，与 key 的最低支持量 $m_{\min}$ 不同。等频条件下，一个 key-bin token 的概率约为 $w_k/n_k$，上式就是整个商业 token 分布的熵。

**直觉理解**：大流量商业组合应获得更多 bid 桶，低频组合不应消耗大量词表。忽略整数和上下界时，熵目标的连续最优解满足 $n_k\propto w_k$；这是读者推导，论文实际配置通过约束和网格搜索选择。

最后用全局索引函数将 key-bin pair 映射为商业 token：

```math
s_i^L=\psi\big(k_i,b_{k_i}(x_i^b)\big).
```

$b_k(\cdot)$ 给出该 key 内的经验分位数桶，$\psi$ 是全局编号函数；未见过的 key 映射到 fallback key，使用 pooled fallback bid 分布。token ID 是类别编号，不意味着编号越大商业价值越高。

![Figure 6：同一语义前缀下按商业信息拆分叶节点](https://arxiv.org/html/2605.05803v2/CSID.png)

图 6 中十条游戏广告原本共用 $[0,1071,307]$，包含四种 bid，桶内 bid range 为 0.09。CSID 保留 $[0,1071]$，用 91–94 四个商业叶 token 区分出价组，每个桶的 range 为 0。该案例证明表示上的商业分离，不等价于所有广告都能唯一标识。

**模块二：共享的可扩展 SID Decoder**

输入 HSTU encoder 状态 $h=\mathrm{Enc}(U,O,E,I)$ 与已生成 SID 前缀。$U,O,E,I$ 分别表示用户、自然内容行为、请求环境和历史广告 token 类型。

每个 decoder block 先 cross-attention，再 causal self-attention：

```math
\tilde z_{1:l}^{(d)}=\mathrm{CrossAttn}(Q=z_{1:l}^{(d)},K=h,V=h),
\qquad
\hat z_l^{(d)}=\mathrm{SelfAttn}
(Q=\tilde z_l^{(d)},K=\tilde z_{1:l}^{(d)},V=\tilde z_{1:l}^{(d)}).
```

$l$ 是 SID 位置，$d$ 是 block 索引；$z$ 是 decoder 表征，$Q,K,V$ 分别是查询、键和值。cross-attention 读取请求状态，self-attention 只看当前及此前 SID token。

Sparse MoE（稀疏专家混合）按 token 激活 Top-$K_{\mathrm{exp}}$ 路由专家，同时保留一个始终激活的共享专家：

```math
g=\mathrm{Softmax}(W_r\hat z),\qquad
\mathcal M=\mathrm{TopK}(g,K_{\mathrm{exp}}),\qquad
\bar g_m=\frac{g_m}{\sum_{j\in\mathcal M}g_j},
\qquad
z^{(d+1)}=E_0(\hat z)+\sum_{m\in\mathcal M}\bar g_m E_m(\hat z).
```

$W_r$ 是 router 参数，$\mathcal M$ 是选中专家集合，$E_0$ 为共享专家，$E_m$ 为路由专家。原文还描述利用历史专家负载统计调整路由偏置，减少负载失衡，但未给完整更新公式。

MoR-style recursion（递归参数共享）增加有效深度：

```math
u_l^{(0)}=\ell_{\mathrm{in}}(e_l,h),\qquad
u_l^{(r)}=\ell_{\mathrm{mid}}(u_l^{(r-1)},h),\qquad
z^{(l)}=\ell_{\mathrm{out}}(u_l^{(R)}).
```

$e_l$ 为位置 $l$ 输入，$R$ 是固定递归预算，$\ell_{\mathrm{mid}}$ 在各次递归共享参数；$z^{(l)}$ 是供双头使用的最终表征。这里并非完整复现动态深度 MoR，而是受其启发的固定预算共享递归。

**直觉理解**：MoE 增大不同广告场景的条件容量，递归共享增加推理深度而不为每层重新配置全部参数。但参数共享不表示计算量不增加。

**模块三：Generation-as-Ranking（生成即排序）双头**

功能是让商业价值在前缀还未被剪枝时介入，而不是生成完后再 rerank。

```math
o_{\mathrm{gen}}^{(l)}=f_{\mathrm{gen}}(z^{(l)}),\qquad
o_{\mathrm{value}}^{(l)}=f_{\mathrm{value}}(z^{(l)}),
\qquad
\pi_\theta(\cdot\mid s_{<l},h)=\mathrm{Softmax}(o_{\mathrm{gen}}^{(l)}),
\qquad
q_\phi(s_{<l},a;x)=o_{\mathrm{value}}^{(l)}[a].
```

$s_{<l}$ 是已生成前缀，$a\in\mathcal S_l$ 是候选 token；$f_{\mathrm{gen}}$ 和 $f_{\mathrm{value}}$ 为两个输出头，均输出该层词表大小的向量。$\theta,\phi$ 代表生成与价值参数，二者包含共享主干。$q_\phi$ 是请求条件下的前缀动作后续回报估计，不是静态 bid，也不是额外在线 eCPM 模型。

在线逐 token 融合：

```math
\ell_{\mathrm{GAR}}^{(l)}[a]
=o_{\mathrm{gen}}^{(l)}[a]+\alpha_l q_\phi(s_{<l},a;x).
```

$\alpha_l\ge0$ 是分层校准系数，验证集选择后在线固定。$\alpha_l=0$ 时退化为已接受 RL 训练的纯生成头，而不是未训练的 SL baseline。

**直觉理解**：生成头估计“这条扩展与用户和前缀是否匹配”，价值头估计“走这条扩展后可能得到多好的商业结果”。两者相加让低概率但有价值的 token 有机会存活。$q_\phi$ 训练基于归一化回报，因此融合依赖校准，不能解释成直接把货币单位 eCPM 加到 logits。

**模块四：Value-Aware Constrained Serving（价值感知约束服务）**

输入为当前请求、融合 logits 与库存/定向/广告/创意可投放条件。输出为合法 SID 路径及其具体广告。

系统每天从全量创意 $\Omega$ 随机抽取约 500 万创意作为服务库 $\Omega'$，构建全局 trie。请求到来后按性别、年龄、地区、预算耗尽、暂停投放、频控、重复曝光和合规等条件筛选，得到 $\mathcal I(x)\subseteq\Omega'$，再移除空叶及无子节点的内部节点，形成个性化 trie $\mathcal T_x$。

```math
\mathcal V(s_{<l};\mathcal T_x)
=\{a\in\mathcal S_l:(s_{<l},a)\in\mathcal P(\mathcal T_x)\},
\qquad
m_x(a\mid s_{<l})=
\begin{cases}
0,&a\in\mathcal V(s_{<l};\mathcal T_x),\\
-\infty,&\text{otherwise}.
\end{cases}
```

$\mathcal P(\mathcal T_x)$ 为合法前缀集合，$\mathcal V$ 为合法下一 token 集，$m_x$ 为硬可行性 mask。trie 本身不估计商业价值。

```math
\log\tilde\pi_x^{(l)}(a\mid s_{<l},h)
=\log\mathrm{Softmax}(\ell_{\mathrm{GAR}}^{(l)}+m_x)[a],
\qquad
\mathrm{Score}_x(s_{\le l})=
\sum_{t=1}^{l}\log\tilde\pi_x^{(t)}(s_t\mid s_{<t},h).
```

$\tilde\pi_x$ 是合法支持集上的融合分布；beam 按累计对数概率保留 Top-$B$ 前缀。这里是先 mask 再 softmax，而非全局 beam 完成后丢弃非法结果。累加的是融合分布 log-probability，不是最终原始 eCPM。

CSID 仍是 many-to-one，必须处理一个 SID 对应多广告：

```math
\mathcal A(y)=\{i:\Phi(i)=y\},\qquad
\mathcal A_x(y)=\mathcal A(y)\cap\mathcal I(x),\qquad
\rho_x(y)=\arg\max_{i\in\mathcal A_x(y)}x_i^b.
```

$y$ 为完整 SID，$\mathcal A(y)$ 为其广告桶，$\rho_x$ 是合法桶内最高 bid 的确定性 resolver。离线模拟奖励与在线服务使用同一规则。因此“无独立 learned reranker”不表示“没有叶级选择”，也不表示“SID 唯一指向一个广告”。

### 2.3 Training Strategy (训练策略)

**监督学习目标**：

```math
\mathcal L_{\mathrm{SL}}
=-\sum_{(x,s^\star)\in\mathcal D_{\mathrm{SL}}}
\sum_{l=1}^{L}\log\pi_\theta(s_l^\star\mid x,s_{<l}^\star).
```

$\mathcal D_{\mathrm{SL}}$ 是监督样本集合，$s^\star$ 为目标 SID。该损失更新共享主干和生成头，使模型维持合法、相关的 next-SID 生成。

**离线轨迹与奖励**：

```math
\mathcal C(x)=\mathcal C_{\mathrm{beam}}(\pi_{\mathrm{old}})
\cup\mathcal C_{\mathrm{mcts}}(\pi_{\mathrm{old}},q_{\mathrm{old}}),
\qquad
R_{\mathrm{eCPM}}^{(k)}=g_{\mathrm{eCPM}}(h,\rho_x(y^{(k)})),
\qquad
\bar R^{(k)}=\frac{R_{\mathrm{eCPM}}^{(k)}-\mu_R(x)}{\sigma_R(x)+\epsilon_r}.
```

$\pi_{\mathrm{old}},q_{\mathrm{old}}$ 是本轮收集开始时的冻结快照；$y^{(k)}$ 是第 $k$ 条完整轨迹，$g_{\mathrm{eCPM}}$ 是从近期生产 ranking stack 复制冻结 pCTR/pCVR 等组件构成的模拟器。$\mu_R,\sigma_R$ 是同一请求所收集轨迹的奖励均值和总体标准差，$\epsilon_r>0$ 稳定分母。原文未给具体 eCPM 组合公式，不应擅自写成某个通用 pCTR×bid 公式。

奖励只在终局出现：$r_l=0$（$l<L$），$r_L=\bar R$。训练优化的是同请求下相对商业回报；评分代理仅用于公开数据，商业属性本身不是奖励标签。

MCTS 用 PUCT 选边：

```math
a^\star=\arg\max_{a\in\mathcal V(n)}
\left[\bar Q(n,a)+c_{\mathrm{puct}}\pi_{\mathrm{old}}(a\mid x,s_n)
\frac{\sqrt{N(n)}}{1+N(n,a)}\right].
```

$n$ 是前缀节点，$s_n$ 是其前缀，$N(n),N(n,a)$ 是节点/边访问量，$c_{\mathrm{puct}}>0$ 是探索系数。未访问边以 $q_{\mathrm{old}}(s_n,a;x)$ 初始化 $\bar Q$；访问后用经过该边的完整轨迹归一化终局奖励的均值替换。beam 偏向高概率路径，MCTS 额外探索价值较好的前缀；两者仅用于离线。

**PPO baseline、优势和动作价值目标**：在合法 action 支持集上重归一化策略为 $\pi^\mathcal V$，用动作价值的行为策略期望得到 state baseline，而不是再训练单独的 $V$ 网络：

```math
V_l^{\mathrm{old}}=\sum_{a\in\mathcal V_l}
\pi_{\mathrm{old}}^{\mathcal V}(a\mid x,s_{<l})q_{\mathrm{old}}(s_{<l},a;x),
\qquad V_{L+1}^{\mathrm{old}}=0,
\qquad
\delta_l=r_l+\gamma V_{l+1}^{\mathrm{old}}-V_l^{\mathrm{old}},
\qquad
\widehat A_l=\operatorname{sg}\left[\sum_{j=0}^{L-l}(\gamma\lambda)^j\delta_{l+j}\right],
\qquad
\widehat G_l=\operatorname{sg}(\widehat A_l+V_l^{\mathrm{old}}).
```

$\gamma$ 为折扣系数，$\lambda$ 为 GAE 参数，$\delta_l$ 为 TD residual，$\operatorname{sg}$ 为 stop-gradient；$\widehat A_l$ 是优势，$\widehat G_l$ 为固定回归目标。动作价值头预测的是采样回报目标，不应直接宣称它是完美的最优动作价值 $Q^\star$。

```math
\rho_l(\theta)=\frac{\pi_\theta^{\mathcal V}(a_l\mid x,s_{<l})}
{\pi_{\mathrm{old}}^{\mathcal V}(a_l\mid x,s_{<l})},
\qquad
\mathcal L_{\mathrm{PPO}}=-\mathbb E\left[\sum_{l=1}^{L}
\min\left(\rho_l\widehat A_l,
\operatorname{clip}(\rho_l,1-\epsilon,1+\epsilon)\widehat A_l\right)\right],
\qquad
\mathcal L_{\mathrm{RL}}=\mathcal L_{\mathrm{PPO}}
+\lambda_v\mathbb E[(q_\phi(s_{<l},a_l;x)-\widehat G_l)^2],
\qquad
\mathcal L_{\mathrm{train}}=\mathbb I_{\mathrm{SL}}\mathcal L_{\mathrm{SL}}
+\mathbb I_{\mathrm{RL}}\mathcal L_{\mathrm{RL}}.
```

$a_l$ 为采样 token，$\rho_l$ 为新旧合法支持集策略概率比，$\epsilon$ 为 PPO clip 参数，$\lambda_v$ 为价值回归权重，$\mathbb I_{\mathrm{SL}},\mathbb I_{\mathrm{RL}}$ 为 batch 类型指示量。策略 loss 更新共享主干和生成头，价值 loss 更新共享主干和价值头。两个 batch 类型交替，不应写成完整独立的“SL 完毕后只做 RL”。

**为什么选择 PPO 而非 GRPO**：作者需要显式的前缀动作价值供 MCTS 和在线融合复用，而标准 critic-free GRPO 不直接产生它。这是系统设计动机；论文没有通过固定其他因素的实验单独证明 PPO 算法全面优于 GRPO。

**训练配置与未披露项**：Adam、learning rate 0.001、batch size 16、input length 2048。原文未报告完整 learning-rate schedule、训练步数、SL/RL batch 比例、$\gamma,\lambda,\epsilon,\lambda_v$、分层 $\alpha_l$ 取值、MCTS simulation budget 和 beam/MCTS 混合比例。CSID 在该离线训练过程中固定，没有端到端联合优化 tokenizer，也未报告具体负采样方案。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

| 数据集 | 预处理及规模 | 监督与用途 |
|---|---|---|
| Amazon Industrial_and_Scientific | 5-core；每用户历史最多 10；按用户时间排序后 8:1:1；3685 items；训练/验证/测试 36259/4532/4533 instances | 语义 SID；评分仅作为价值头的用户满意度代理 |
| Amazon Office_Products | 同上；3459 items；38924/4866/4866 instances | 同上，不构造商业 CSID |
| 腾讯工业广告数据 | 广告与自然内容混合、session 行为、多模态特征、商业属性；近重复去除、类别重平衡；80% 训练/20% 测试 | 完整 CSID、eCPM RL 和价值解码；总体用户/item/样本数与验证集切分原文未报告 |
| 线上视频号广告 | 2026-03-07 至 03-11，20% 生产流量 | 同期对照 A/B；GMV 与排除 ROI 广告后的 GMV(normal) |

公开集 baseline 包括 GRU4Rec、Caser、SASRec、HSTU、TIGER、LCRec、BIGRec、D³、S-DPO、MiniOneRec；工业 baseline 为 GPR+vanilla SID decoder。公开实验只证明评分效用指导的 decoder 可迁移，不是完整广告 pipeline 的复现。原文未提供全部 baseline 超参数、统一计算预算、随机种子和显著性统计，公平性可验证程度有限。

HR@K 和 NDCG@K 越高越好。工业 ValueHR@K 衡量被 Top-K 命中的转换 GMV 占总转换 GMV 的比例：

```math
\mathrm{ValueHR@K}=\frac{\sum_{t=1}^{T}\mathrm{gmv}_{i_t}\mathbb I(i_t\in R_t^K)}
{\sum_{t=1}^{T}\mathrm{gmv}_{i_t}},
\qquad
\mathrm{wNDCG@K}=\frac{\sum_{t=1}^{T}w_t\mathrm{NDCG}_t@K}{\sum_{t=1}^{T}w_t},
\quad w_t=\log_{10}(1+\mathrm{gmv}_{i_t}).
```

$T$ 为请求数，$i_t$ 为该请求真实转换 item，$R_t^K$ 为 Top-K 候选集合，$\mathrm{gmv}_{i_t}$ 为转换交易额。wNDCG 是按 log-GMV 对请求级 NDCG 加权，不是直接用原始 GMV 替换所有 rank gain。

在线 GMV 为归因到曝光广告的已完成交易额，GMV(normal) 排除 ROI ads，不是“归一化 GMV”的简称。两项均先按分配流量归一，再算相对同期生产对照的 lift。

### 3.2 Main Results (主实验结果)

**表 1：公开集与每个指标最强 baseline 比较**

以下相对提升均由读者按 $(\mathrm{UniVA}-\mathrm{baseline})/\mathrm{baseline}\times100\%$ 计算，数值为比例而非百分点。

| 数据集 | 指标 | 最强 baseline | baseline | UniVA | 相对提升 |
|---|---|---|---:|---:|---:|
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

全部 12 个指标领先；Industrial 提升偏小，Office 的较小 K 改善更明显。HR@3 从 0.1217 到 0.1319 等于增加 1.02 个百分点，不是增加 8.38 个百分点。

**表 2：工业逐步配置与成本**

| 累积配置 | SID decoder 参数 | 推理 FLOPs | 相对基础 HR@100 提升 |
|---|---:|---:|---:|
| GPR+SID Decoder | 3M | 4.1G | 0% |
| + CSID | 3M | 4.1G | 5.78% |
| + Deeper Decoder | 7M | 7.1G | 6.10% |
| + MoR | 5M | 7.1G | 13.56% |
| + Sparse MoE | 60M | 8.5G | 18.40% |
| + eCPM-aware RL / GAR | 62M | 8.5G | 32.01% |
| Full UniVA | 80M | 23.2G | 37.04% |

参数与 FLOPs 只覆盖 SID decoder，不含 encoder。37.04% 是相对基础 HR@100 的提升，表 2 没有基础绝对 HR，不能反推出其绝对命中率。与表 3 不应跨设定硬拼。

Full UniVA 并非仅增加一个损失项：从 62M 配置的 $R=2$、4 个有效层、16 路由专家/Top-4，扩大为 $R=4$、6 个有效层、64 专家/Top-16；embedding 256 和 expert hidden 128 不变。读者计算，23.2G 相当于基础 decoder 4.1G 的约 5.66 倍，因此“无单独 reranker”不等于端到端成本更低。原文未报告线上延迟、QPS 或完整系统资源消耗。

**表 3：语义码本和商业层配合**

| SID 配置 | HR@1（%） | HR@10（%） | HR@32（%） | HR@50（%） | HR@100（%） |
|---|---:|---:|---:|---:|---:|
| 3×2048 SID | 0.09 | 0.72 | 1.60 | 2.15 | 3.23 |
| 3×8192 SID | 0.10 | 0.83 | 2.06 | 2.77 | 4.03 |
| 2×2048 SID + CSID | 0.14 | 1.02 | 2.17 | 2.84 | 4.20 |
| 2×8192 SID + CSID | 0.09 | 0.92 | 1.98 | 2.63 | 3.84 |

这里 4.20 表示 HR@100=4.20%。2×2048+CSID 相对 3×2048 的 HR@100 从 3.23% 到 4.20%，为 +0.97 个百分点、+30.03% 相对提升。相对 3×8192，则为 +0.17 个百分点、读者计算 +4.22%。商业层固定为 2048 时，用 8192 的更细语义前缀反而使商业替换收益转负，说明 semantic/commercial vocabulary 应共同配置，不能只扩大语义码本。

**Figure 3、4、7：价值捕获与桶内一致性**

> **Figure 3**：在相同 UniVA 训练与解码框架下比较四种 SID。2×2048+CSID 在 ValueHR@10/32/50 与 wNDCG@32/50 最好；其 ValueHR@100=0.0677，wNDCG@100=0.0554。语义-only 在最严格的小 K 位置仍稍强，不能概括为 CSID 所有 cutoff 都最优。未提取到该图 img src，其他曲线精确数值不补造。

> **Figure 4**：完整 SID 路径的 bid standard deviation 和 range 在 Mean、P75、P99 上均下降，多数约一个数量级。正文未逐项列出柱状图精确数值，故不生成伪精确表格。

> **Figure 7**：在随机抽取的 691317 条广告上，控制相同两层语义前缀后，最终 token 对 effective bid 的条件 $R^2$ 从 57.6% 到 99.2%，expected ROI 从 51.2% 到 89.9%。分别是 +41.6 和 +38.7 个百分点；类别叶 purity 也等于或好于语义 SID。商业属性参与 token 构造，故高一致性证明编码生效，但不能代替独立交易效果评估。

**表 4：线上 A/B**

| 线上配置 | GMV 相对生产对照 lift | GMV(normal) 相对生产对照 lift |
|---|---:|---:|
| V0：语义 SID + GRPO | +0.22% | +0.45% |
| V1：V0 + decoder scaling | +0.36% | +0.77% |
| V2：V1 + CSID | +1.03% | +1.17% |
| V3：完整 UniVA | +1.50% | +1.42% |

所有行的对照均为同期生产 baseline，不是上一行。V2 与 V1 的 GMV lift 相差 0.67 个百分点，V3 与 V2 相差 0.47 个百分点；这些是对照归一的 lift 差值，不是直接的相邻版本相对增幅。V3 同时替换 GRPO 为 PPO-based action-value learning 并启用 GAR，因此无法把最终增益完全归给 PPO 或完全归给在线融合。原文未报告置信区间、p-value、分组样本量和更长周期结果。

### 3.3 Ablation Study (消融实验)

**逐步配置分析**：表 2 是 progressive configurations（累积增加组件），不是完整模型逐项移除的独立消融。CSID 以相同 decoder 参数/FLOPs 增加 5.78% 基础相对 HR，证据最直接；MoR 5M/7.1G 相比四个独立层的 7M/7.1G 达到更高 HR，说明共享递归在该设置下有效；RL/GAR 从基础相对 +18.40% 到 +32.01% 是最大的相邻阶段 lift 差，但它捆绑了训练与推理价值使用。

**在线合法性控制实验**：固定融合 scorer 和 beam width=300，先全局 beam 后过滤只剩 48 条合法 SID，个性化 trie beam 返回 300 条；平均 bid 从 1.29 到 11.44，读者计算约 8.87 倍。48/300=16% 是前一种方法在该实验中的合法结果保留比例，不能推广为所有线上请求的合法率。这个对照较清楚地隔离了提前约束的作用，但 bid 升高不直接等同于 GMV 或 eCPM 按相同比例提升。

**CSID 构造策略**：Classify-then-Bin + 等频分桶得到 $H_{\mathrm{tok}}=7.487$、词表 1939，兼顾熵和 2048 预算。Direct Binning 忽略商业上下文，Cluster-then-Bin 聚类较不稳定；等宽桶易受长尾出价影响。原文策略图主要评价熵和词表效率，不能据此断言所有策略的在线 GMV 排序。

![Figure 5：CSID 的总体策略和组内分桶策略比较](https://arxiv.org/html/2605.05803v2/CSID_Strategy.png)

**未隔离的因素**：未报告完整的固定容量 SL/PPO/GRPO 比较、$\alpha_l=0$ 与 $\alpha_l>0$ 消融、beam-only 与 beam+MCTS 同预算对照、去掉价值头的完整模型对照、服务库随机采样覆盖率实验，以及完整模型 leave-one-component-out 消融。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**价值提前进入决策点**：论文关注的不仅是 loss 是否包含 eCPM，而是高价值广告在早期前缀还能否存活。CSID 和 action-value head 分别解决“表示不可区分”和“前缀价值不可见”，比终局才 rerank 更贴近生成式召回的不可逆剪枝机制。

**一个价值头贯通三个阶段**：同一 $q_\phi$ 同时服务于 PPO baseline/回归、MCTS 探索和在线 GAR。被训练出的价值估计没有在上线时丢弃；这是可迁移到短离散序列决策任务的系统设计思路。

**把 relevance、value、feasibility 分开建模**：生成头负责 SID 兼容性与用户相关性，价值头负责请求条件商业回报，trie 负责硬合法性。个性化 trie 不需要学习广告规则，也不依赖模型输出后再碰运气过滤。

**承认 SID collision 并统一 resolver**：叶桶最高 bid 规则同时用于模拟奖励和在线广告解析，减少“训练评价的对象和实际投放对象不同”的结构性不一致。

**有工业业务结果且报告容量成本**：线上 1.50% GMV lift 支撑商业有效性；表 2 的参数/FLOPs、线上逐步版本和公开集迁移实验为理解系统效果提供了多个角度，但它们的证据边界不同。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确指出的局限**

- 依赖结构化商业属性和模拟器 eCPM；reward 噪声、竞价分布漂移要求定期重校准和训练。
- CSID 离线固定，而 bid、库存和广告策略不断变化；增量更新 token 分区可能破坏已学标识的稳定性。
- 评分代理不能完整替代广告商业标签；公开实验仅验证一般效用监督的可迁移性。
- 目标聚焦相关性与短期商业回报，未明确优化长期用户满意度、广告主公平性和市场多样性。
- 线上仅在单一广告平台验证，其他市场和拍卖机制的泛化仍待测试。

**阅读者推断与可验证改进，不是原文结论**

- **解耦 RL 与在线融合贡献**：固定 tokenizer、主干容量和轨迹预算，比较 SL、GRPO、PPO，再分别令 $\alpha_l=0$ 或启用 GAR；进一步控制 MCTS 开关。这样才能区分“更好的策略”“显式价值头”和“搜索覆盖”各自收益。
- **检查 MCTS 轨迹的行为分布偏差**：MCTS/beam 是搜索收集，而公式的 PPO ratio 使用 $\pi_{\mathrm{old}}$。原文未给搜索采样分布与行为策略偏离的修正细节，不能直接判断实现错误，但值得报告其估计偏差，并与 on-policy rollout、搜索数据 imitation 或重要性修正做同预算比较。
- **评估 action-value 的校准与迁移**：报告分层 token value 对真实后续回报的误差、排序相关性、$\alpha_l$ 敏感性，并验证训练时纯策略与线上融合策略的分布差异。价值头是在采样回报上训练的，在线融合又改变了后续策略，复用不自动保证一致校准。
- **优化动态 CSID 稳定性**：测试固定分区、滑动分位数分区和带版本映射的增量分区，测 token churn、bid 漂移后价值误差、冷启动广告覆盖率与在线收益；稳定 token 身份可能比每天追随 bid 更重要。
- **审视叶桶最高 bid 规则**：高 bid 未必有高 eCPM，因为 pCTR/pCVR 也影响价值。可在离线比较 bid-priority、轻量桶内价值排序与更细 CSID，但要同时度量额外线上成本以及奖励/服务解析的一致性。
- **补齐服务库覆盖和系统成本**：约 500 万创意是随机服务子库，而非全量保证；个性化 trie 只保证子库内合法，不保证覆盖所有可投放高价值广告。应报告覆盖、库外损失、trie 构建/过滤延迟、峰值内存、decoder+encoder 的端到端 p95/p99 延迟和 QPS。
- **加强线上统计与长期指标**：扩大跨周期实验并提供置信区间、广告主分层收益、用户体验、ROI 达标率及预算消耗分布。高平均 bid 和短期 GMV 增长不足以单独证明长期市场效用。

**最终判断**：UniVA 最有价值的不是“广告推荐也能加 RL”，而是将商业 token、前缀动作价值和合法搜索组织成一致的生成决策系统。迁移时应优先验证 CSID 与请求约束是否能以较低成本解决表示混合和 beam 浪费，再通过受控实验评估 PPO/GAR/MCTS；不应将 37.04% 离线相对 HR 提升全部归为单一价值模块，也不应把取消独立 reranker 理解为已证明更低端到端成本。
