# OneSearch: A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search

> **Authors**: Ben Chen, Xian Guo, Siyuan Wang, Zihan Liang, Yue Lv, Yufei Ma, Xinlong Xiao, Bowen Xue, Xuxin Zhang, Ying Yang, Huangyu Dai, Xing Xu, Tong Zhao, Mingcan Peng, Xiaoyang Zheng, Chao Wang, Qihang Zhao, Zhixin Zhai, Yang Zhao, Bochao Liu, Jingshan Lv, Xiao Liang, Yuqing Ding, Jing Chen, Chenyi Lei, Wenwu Ou, Han Li, Kun Gai。前四位作者共同一作，Ben Chen 与 Chenyi Lei 为通讯作者。
> **Affiliation**: 快手，Kuaishou Technology，北京，中国。
> **Venue**: arXiv preprint，2025；当前 abs 页面和源码未提供可核实的正式发表会议/期刊信息。
> **Links**: [arXiv](https://arxiv.org/abs/2509.03236) | [本次阅读版本 v5](https://arxiv.org/abs/2509.03236v5)。原文未提供代码仓库链接。
> **发表日期依据**: 首次提交 2025-09-03；本次阅读 v5，修订日期 2025-10-22。文件名采用首次提交年月 2509。
> **正文来源**: `/data/workspace/arxiv_papers/src/2509.03236/extracted/onesearch.tex`，来自 v5 源码归档；主文件正文完整读取，无额外 input/include 正文文件，无附录。初次下载遇到 HTTP 429 和 HTTP/2 传输错误，改用另一下载方式成功获得完整归档，未降级到 PDF。
> **图片来源**: [同版本 arXiv HTML](https://arxiv.org/html/2509.03236v5)。HTML 仅用于图号、图注、真实图片链接提取；Figure 4 与 Figure 8 已额外视觉核对。Figure 7 的 HTML figure 无 img 链接，采用源码和文字描述。
> **完整性**: 已覆盖摘要、引言、相关工作、全部方法与公式、训练策略、表 1–11、图 1–8 对应描述、全部实验和结论。没有正文缺失；部分实现参数原文未报告，偏好损失和若干数值存在原文内部不一致，详见 2.3 与 4.2，不以猜测补齐。

---

## 1. Quick Overview (快速概述)

**Problem**：传统电商搜索先召回、再预排序、最后精排，前序阶段漏掉的商品无法被后续模型救回，同时多阶段目标不一致、通信和存储开销大。生成式模型直接输出商品虽能简化链路，但电商搜索比推荐更强调品牌、材质、规格等属性必须与 query 匹配，纯语义 ID 容易抹平这些关键差异。

**Method**：OneSearch 将关键词增强的语义/协同向量编码成“3 层 RQ + 2 层残差 OPQ”的商品 SID，再联合输入行为构造的用户 ID、短期历史和 Q-Former 压缩的长期行为，通过三阶段 SFT 和混合偏好训练直接生成商品候选及其排序。区别于只把生成模型作为额外召回源，它尝试替代完整召回与排序链路；但最强线上版本仍使用额外 reward model 重排，不能与纯生成版本混为一谈。

**Results**：快手商城搜索约 10 亿 PV 的私有数据上，完整方案订单 HR@350 为 66.46%，高于 onlineMCA 的 51.74%，但订单 MRR@350 为 18.38%，仍低于 baseline 的 19.26%。纯生成优化版本线上 Item CTR 相对提升 1.45%，买家与订单提升不显著；加 RM 重排版本 Item CTR、买家、订单分别显著提升 1.67%、2.40%、3.22%。纯生成链路报告 OPEX 降低 75.40%，MFU 从 3.26% 提升到 27.32%，体现出系统效率价值。

**阅读主线**：这篇论文最值得关注的不是“用 Transformer 替代搜索”，而是如何在离散生成中同时保留强相关性与个性化，以及如何把传统精排知识逐步转移到生成模型里。

## 2. Detailed Methodology (详细方法解读)

### 2.1 Overall Architecture (整体架构)

![Figure 4：OneSearch 整体架构，包括语义协同对齐、关键词增强、RQ-OPQ 编码、多视角行为、生成主干与偏好训练](https://arxiv.org/html/2509.03236v5/method.png)

Figure 4 的 (a)–(c) 负责构建 query/item 表征和 SID；(d) 构建用户多视角行为特征；(e) 编码用户与 query 上下文并解码商品 SID；(f) 通过监督与偏好训练把候选生成和排序能力结合起来。

**输入到输出**：query 文本、query SID、行为构造的 uid、近期 query/item SID 序列、长期行为压缩向量和用户画像 → encoder → decoder 自回归生成 5-token 商品 SID → 映射回商品并形成候选列表。线上另有可选的 reward model selection。

```math
\mathcal I := \mathcal M(uid,q,SID_q,Seq_q,Seq_{short},Seq_{long}^{emb},\mathcal U).
```

$\mathcal M$ 是生成模型，$\mathcal I$ 是输出商品列表，$q$ 是当前 query，$SID_q$ 是其离散编码，$Seq_q$ 是近期查询，$Seq_{short}$ 是近期点击商品，$Seq_{long}^{emb}$ 是长期行为隐式向量，$\mathcal U$ 是平台用户画像。$uid$ 为短、长行为编码的拼接，长 10 tokens。原文将输入称为“四部分”，实际枚举了五部分，以上述公式为准。

采用 encoder-decoder 架构线上部署，以 BART-B 为基础；正文也列举 mT5、Qwen3 可作替代，但没有它们的实测对比。输入使用 BOS、EOS 和 SEP 组织；decoder 输出 SID。原文没有明确给出“逐商品独立 beam 生成”与“跨商品 session-wise 联合生成”的完整格式，不能仅凭输出列表就断定采用 session-wise 解码。

商品 SID 为 5 tokens，码本大小为 $(4096,1024,512\mid256,256)$。长期行为输出 $\mathbf Q\in\mathbb R^{N_M\times768}$；$N_M$ 未报告。embedding 模型输出维度、画像维度和编码器输入总长度未报告。beam size 为 512，但评估候选列表大小为 350，两者含义不同。

![Figure 1：生成式端到端搜索与传统多阶段搜索链路的对比](https://arxiv.org/html/2509.03236v5/comparison.png)

传统链路示意规模约为：召回面对 $10^9$ 候选，预排序面对 $10^4$，精排面对 $10^2$。这是引言中的系统量级描述，不是实验中精确公开的商品数。

### 2.2 Core Modules (核心模块详解)

**模块一：Aligned Collaborative and Semantic Representation，语义与协同对齐**

功能是让 query/item 向量既理解文本，又反映真实搜索共现关系，避免仅按表面描述相似度编码。输入包括 query 文本、商品标题、价格、关键词、OCR 文本，以及点击、加购、购买等统计特征；输出分别为 $e_q,e_i$，维度原文未报告。

用 ItemCF、Swing 等从真实日志采集高质量 query-query、item-item、query-item 对，再用 distilled BGE 表征；过滤余弦相似度不大于 0.6 的配对。hard relevance 样本另由 LLM 根据完整 query/item 上下文打分，再让 BGE 拟合。

```math
\mathcal L_{align}=
\lambda_1\mathcal L_{q2q}+\lambda_2\mathcal L_{i2i}
+\lambda_3\mathcal L_{q2i}+\lambda_4\mathcal L_{rank}
+\lambda_5\mathcal L_{rel}.
```

$\mathcal L_{q2q},\mathcal L_{i2i}$ 为协同相近配对的对比损失，$\mathcal L_{q2i}$ 为 query-item 对比损失，$\mathcal L_{rank}$ 为区分曝光、点击、下单行为等级的 margin loss，$\mathcal L_{rel}$ 为 LLM 相关性校正损失，$\lambda_1\ldots\lambda_5$ 为可调权重。各子损失具体公式、temperature、margin、负采样方式及权重值原文未报告。

直觉理解：把“文本像不像”“用户是否一起搜/点”“是否购买”“属性是否真正匹配”一起融入编码空间。并非单纯对标题做 embedding 后直接聚类。

**模块二：Core Keyword Enhancement，核心关键词增强**

功能是抵抗商家堆叠不相关关键词或矛盾属性的噪声，强化 query 和 item 的决定性属性。利用近一年点击 query-item 配对，按 PV 排序构建高频属性词库。商品侧用 Qwen-VL 提取对应词，query 侧用 Aho-Corasick 自动机实时匹配；词向量来自前述对齐模型。

表 1 的 18 类属性是：Entity、Modifier、Brand、Material、Style、Function、Location、Audience、Color、Marketing、Season、Pattern、Scene、Specifications、Price、Model、Anchor、Series。它们覆盖主体、品牌、材质、人群、规格、价格、主播等信息，不是只抽取品类名。

```math
e_q^o=\frac12\left(e_q+\frac1m\sum_{a=1}^{m}e_k^a\right),
\qquad
e_i^o=\frac12\left(e_i+\frac1n\sum_{b=1}^{n}e_k^b\right).
```

$e_q,e_i$ 是原 query/item 向量，$e_k$ 是相应核心关键词向量，$m,n$ 分别是 query/item 匹配词数，$e_q^o,e_i^o$ 是增强后的向量。输出维度与原 embedding 相同，具体数值未报告。直觉上给整体内容和核心属性平均向量各一半权重。零关键词时的处理、归一化位置、各词权重是否进一步调整，原文未报告。

**模块三：RQ-OPQ Hierarchical Quantization，层级语义与残差信息分工编码**

功能是同时保留共享的层级语义和同类商品之间的区别。输入为增强向量 $e_i^o$；前 3 层使用 RQ-Kmeans，最后残差用 2 层 OPQ，输出 5 个离散 tokens。

以下是根据原文流程给出的解释性记号，非原文单独列出的公式：

```math
z_0=e_i^o,\qquad
c_\ell=\operatorname*{argmin}_{c\in\mathcal C_\ell}\|z_{\ell-1}-c\|^2,
\qquad z_\ell=z_{\ell-1}-c_\ell,\quad \ell=1,2,3,
```
```math
SID_i=(a_1,a_2,a_3,b_1,b_2),\qquad
(b_1,b_2)=\operatorname{OPQ}_{256,256}(z_3).
```

$z_\ell$ 是第 $\ell$ 层剩余向量，$\mathcal C_\ell$ 是该层 RQ 码本，$c_\ell$ 是选中中心，$a_\ell$ 是其编号，$b_1,b_2$ 是 OPQ 残差编码。OPQ 的旋转矩阵、子空间维度和具体训练细节原文未报告。

直觉理解：RQ 负责“大家共有什么”，OPQ 负责“最后还差在哪里”。纯 RQ 容易丢掉关键细粒度属性，纯 OPQ 又缺少稳定的层级预测结构，因此两者分工比把全部表征都 OPQ 化更有效。

**只在第三层做 balanced K-means**：早期层强制簇均衡会破坏语义组织，造成层级聚类退化。先保持前两层自然聚类，再在第三层做均衡，能够增加不同商品独立编码的比例。

表 2 中选定配置 $(4096,1024,512)$ 的关键变化：

| 方案 | 第一层 CUR | 前两层联合 CUR | 全部 RQ 组合 CUR | ICR |
|---|---:|---:|---:|---:|
| 原始 RQ | 99.90% | 39.21% | 1.30% | 40.54% |
| + keywords | 100% | 48.95% | 1.64% | 43.32% |
| + 第三层均衡 | 100% | 48.95% | 7.03% | 68.08% |
| 全层均衡配置 | 99.93% | 41.45% | 0.51% | 33.47% |

CUR 是 codebook utilization rate（码本利用率），但表中同时统计单层和前缀组合利用率；ICR 是 independent coding rate（独立编码率）。原文没有给出两者完整分母公式，尤其不能把 7.03% 当成“每一层只有 7.03% 的 token 被使用”。关键词增强使前两层联合 CUR 从 39.21% 到 48.95%，增加 9.74 个百分点，读者计算相对增加 24.84%；ICR 从 40.54% 到 43.32%，相对增加 6.86%。

表 3 将残差 OPQ 加上后，ICR 达到 91.91%，但仍不等于每个商品拥有唯一 SID。碰撞消歧和无效 SID 的具体落地处理原文未详细说明。

![Figure 5：不同 RQ/OPQ 编码方案的对比，核心是保留 RQ 层级并仅对残差追加 OPQ](https://arxiv.org/html/2509.03236v5/ablation.png)

**模块四：Behavior-Constructed User ID，行为构造的用户标识**

功能是替代随机 hash 的用户 token。输入为短、长点击历史中的商品 SID，输出为两个 5-token 汇总编码的拼接，共 10 tokens。

将原文长序列公式中的下标混用统一后，可写为：

```math
SID_{short}=\left\lceil\sum_{a=1}^{m}w_aSID_{s_a}\right\rceil,
\qquad w_a=\frac{\exp(\sqrt a)}{\sum_{t=1}^{m}\exp(\sqrt t)},
```
```math
SID_{long}=\left\lceil\sum_{b=1}^{n}v_bSID_{l_b}\right\rceil,
\qquad v_b=\frac{\exp(\sqrt b)}{\sum_{t=1}^{n}\exp(\sqrt t)},
\qquad uid=[SID_{short};SID_{long}].
```

$s_a,l_b$ 分别是短、长点击序列中的商品，$m,n$ 是长度，$w_a,v_b$ 为归一化位置权重，$\lceil\cdot\rceil$ 表示向上取整。公式给较大下标更高权重，只有当较大下标对应更新行为时才可解释为偏重近期。原文长序列公式写成 $\mu_i SID_{l_i}$ 却用 $j$ 求和，是下标笔误；这里仅规范下标，没有改变计算结构。

直觉理解：用行为“轮廓”而非用户身份随机编号给模型一个个性化入口。冷启动用户以该 query 最常被点击的商品构造默认行为序列。

**重要复现疑点**：SID 是类别中心编号，编号值通常没有可加性的度量意义。直接对编号做加权平均可能依赖任意码本编号排列，也可能得到无明确语义的中间编号。论文给出了公式和消融收益，但未解释编号有序性、是否逐维计算和稳定性，应保留这一质疑，不能自行替换成 embedding pooling 再称为原方法。

**模块五：Explicit Short Behavior，显式近期行为**

输入为近期 query 与点击商品的 SID，将它们直接写入 encoder 的序列，与 uid、当前 query 拼接。输出为可供 self-attention 建模的短期上下文。最大滑动窗口为 5；是否 query 历史也采用完全相同长度限制原文未明确。

直觉理解：最近在找宿舍用品的用户与长期买文具的用户，当前短 query 所指的东西可能不同。近期历史保留细节和顺序，是行为消融中贡献最大的部分。

**模块六：Implicit Long Behavior，长期行为的分层聚合与 Q-Former 压缩**

输入为点击、下单、RSU（search relevant unit）三种长期序列，长度量级可达 $10^3$。先根据每个商品的前 3 层 RQ SID 查码本中心，再按行为类型和层级分别求和，最后送入 Q-Former。并未把全部长期商品逐一写进文本 prompt，也未在这里直接使用 OPQ 残差 token。

```math
Item_{sid}=\operatorname{RQ\text{-}Kmeans}(e_i^o),\qquad
Item_{emb}=\operatorname{Emb\_lookup}(Item_{sid}),
```
```math
\mathbf M_t=\left\{\sum_{j=1}^{n_t}c_{t,j}^{L_1},
\sum_{j=1}^{n_t}c_{t,j}^{L_2},
\sum_{j=1}^{n_t}c_{t,j}^{L_3}\right\},
\quad t\in\{click,order,RSU\},
```
```math
\mathbf Q=\operatorname{QFormer}(\mathbf M_{click},\mathbf M_{order},\mathbf M_{RSU}),
\qquad \mathbf Q\in\mathbb R^{N_M\times768}.
```

$n_t$ 是行为类型 $t$ 的商品数，$c_{t,j}^{L_\ell}$ 是该商品第 $\ell$ 层 RQ 中心向量，$\mathbf M_t$ 保留三个语义层级的聚合，$\mathbf Q$ 是压缩后的长期偏好表示，$N_M$ 是输出向量数，未报告。

直觉理解：先以“行为类型 × 粗细语义层级”压缩大历史，再用可学习 query 吸收长期兴趣，避免长期序列占满编码预算。代价是求和会丢失行为顺序与单商品差异；原文没有明确说明归一化、时间衰减及 Q-Former 层数等细节。

### 2.3 Training Strategy (训练策略)

**三阶段 SFT：先识字，再学关联，最后个性化**

| 阶段 | 输入与输出任务 | 目的 |
|---|---|---|
| Semantic Content Alignment | query/item 文本 ↔ SID；文本 → 类目；表 4 另列 SID → 类目 | 给新 SID tokens 接入预训练语义 |
| Co-occurrence Synchronization | query ↔ item，query SID ↔ item SID | 不带用户信息地学习语义与协同关联 |
| User Personalization Modeling | uid、query、query SID、短历史、长行为向量 → item SID | 训练与线上一致的个性化生成任务 |

SFT 的逐 token cross-entropy 完整公式原文未单列。其基本优化对象是对应监督目标序列的条件似然；不应凭空补充任务混合权重或特殊 loss。

滑动窗口把短序列逐步切成不同长度的上下文及下一商品目标，包含无历史、一个历史等样本，训练模型处理兴趣演变和新用户稀疏历史。

**六级真实反馈：奖励不是只看点击**

| 行为等级 | 信号 | 基础权重 $\lambda$ |
|---|---|---:|
| 1 | 搜索场景购买 | 2.0 |
| 2 | 推荐场景购买的同类商品 | 1.5 |
| 3 | 点击商品 | 1.0 |
| 4 | 曝光但未点击 | 0.5 |
| 5 | 同类未曝光商品 | 0.2 |
| 6 | 其他类别随机商品 | 0.0 |

这些等级也明确了偏好学习的负样本来源。第二阶段真实行为对齐，以前三级为正、后三级为负；第一阶段 RM 蒸馏则按生成候选重排位置变化选取一正多负，不是只从任意商品均匀负采样。

**自适应奖励公式**

```math
Cnt_T=\log\big((Cnt_{pos}+10)(Cnt_{clk}+10)(Cnt_{order}+10)\big),
```
```math
Ctr_i=\frac{\log(Cnt_{clk}+10)}{Cnt_T},\qquad
Cvr_i=\frac{\log(Cnt_{order}+10)}{\log(Cnt_{clk}+10)},
```
```math
r(q,i)=2\lambda\frac{Ctr_iCvr_i}{Ctr_i+Cvr_i},\qquad
rw_\Delta=\frac1{r(q,i_{pos})-r(q,i_{neg})}.
```

$Cnt_{pos}$ 按上下文为曝光计数，$Cnt_{clk}$ 为点击计数，$Cnt_{order}$ 为订单计数，$Cnt_T$ 为对数计数归一化项；$Ctr_i,Cvr_i$ 是作者自定义平滑代理指标，并不是通常的点击/曝光和购买/点击比例。$\lambda$ 是该行为等级权重，$r$ 是奖励，$i_{pos},i_{neg}$ 是正负商品，$rw_\Delta$ 为奖励差倒数。原文没有给出分母为零、负数时的处理以及 clipping/epsilon。

直觉理解：用加 10 和取 log 降低小样本极端比例的影响，再用 CTR/CVR 代理值的调和形式调节行为奖励。但这种启发式不等于统计意义上完成去偏；由历史 MCA 决定曝光带来的偏差仍可能存在。

原文声称较小 $rw_\Delta$ 有利于区分细微差异，但根据倒数公式，奖励差越小，$rw_\Delta$ 越大。公式与文字存在方向不一致，不能直接照文字解释实现。

**SIM 三塔 Reward Model**

基于 SIM 分别预测 CTR、CVR、CTCVR，各塔用 binary cross-entropy。最后融合相关性约束：

```math
Rscore=\eta_1CTR+\eta_2CVR+\eta_3CTCVR+10\eta_4S_{Rel}.
```

这里将原文同样命名为 $\lambda_i$ 的权重改记为 $\eta_i$，避免与行为等级权重混淆；实验中四个权重均为 1。$S_{Rel}$ 为离线计算的 query-item 相关性分数，$CTCVR$ 是点击且转化的联合任务预测。三项行为分数和相关性分数的校准范围原文未报告。

RM 的用户上下文特征较精排简化，使用 uid、query、行为序列与画像，目标是与 OneSearch 输入空间对齐；传统精排可用上千特征。推荐场景同类商品的购买标为 $(1,1,1)$，点击标为 $(1,0,0)$。原文也允许直接复用线上 MCA 精排模型生成排序监督，因为只蒸馏相对次序，不蒸馏绝对分数。

**Hybrid Ranking：先 RM 蒸馏，再真实反馈对齐**

第一阶段：从真实 query 出发让 OneSearch 生成候选，经 RM 重排；只选发生排序变化的样本。被点击或名次提升的作为 winner，后移和低位商品作为 losers，做 list-wise 偏好训练。

第二阶段：使用真实用户行为等级继续训练，尽可能流式更新，以减轻 RM 只学到传统系统经验造成的上限束缚。RM 监督定期执行，用于保持线上分布与学习精排知识；真实反馈更新承担持续偏好优化。

以下按原文转写其混合损失，**保留原文形式而不是擅自修正**：

```math
\mathcal L=-\mathbb E\left[
\log\sigma\left(
\log\sum_{i_l\in\mathcal I_l}
\exp\left(rw_\Delta\max(0,
\hat r_\theta(x_u,i_w)-\hat r_\theta(x_u,i_l)-\delta)\right)
\right)
+\alpha\log\pi_\theta(i_w\mid x_u)
\right],
```
```math
\hat r_\theta(x_u,i)=\beta\log\frac{\pi_\theta(i\mid x_u)}{\pi_{ref}(i\mid x_u)}.
```

$x_u$ 是完整用户-query 上下文，$i_w$ 为 winner，$\mathcal I_l$ 为 loser 集合，$\pi_\theta$ 为当前生成模型，$\pi_{ref}$ 为参考模型，$\hat r_\theta$ 是模型相对参考模型的隐式奖励，$\beta$ 是缩放系数，$\delta$ 是 margin，$\alpha$ 是正样本监督似然权重，$\sigma$ 是 sigmoid，$rw_\Delta$ 是上述奖励差倒数。$\alpha,\beta,\delta$ 数值和参考模型更新方式原文未报告。

直觉理解：作者希望同时扩大 winner 相对多个 losers 的偏好优势，以及保留生成 winner 的监督似然，避免偏好优化破坏基础相关性。

**损失复现警告**：假设 $rw_\Delta>0$，原式 hinge 为 $\max(0,\hat r_w-\hat r_l-\delta)$。当 winner 落后 loser 时 hinge 为零，偏好项可能没有区分梯度；而 winner 已超过 margin 后还会被推动扩大优势。它与通常惩罚“winner 尚未胜出”的 margin loss 方向不同，且先 log-sum-exp 再 log-sigmoid 的结构也非常规。源码确实如此，缺少代码无法判断是排版错误还是有意设计，因此不建议直接把这一公式作为可复现的标准 list-wise DPO 实现。

**训练配置与更新频率**

| 项目 | 原文设置 |
|---|---|
| 基础模型 | BART-B；线上总参数保密，正文称至少为 BART 的 100 倍，具体参照与结构细节未报告 |
| beam size | 512 |
| 短期最大滑动窗口 | 5 |
| SFT batch size | 512 |
| DPO batch size | 128 |
| 商品码本 | 3 层 RQ $(4096,1024,512)$ + 2 层 OPQ $(256,256)$ |
| 多阶段 SFT | 每周 |
| reward-guided 对齐 | 每天；图 4 标示使用 3-day data |
| 真实交互偏好对齐 | 尽量近实时 |

学习率、优化器、训练步数、epoch、warmup、任务配比、负样本个数与硬件型号原文未报告。作者另指出 RM 对齐通常每周亦可，除大促外增加其频率不带来明显收益。正文提到会比较 constrained/unconstrained beam search，但实验中未给出专门对比表或明确数值，不能声称已验证两者在 OneSearch 上等效。

## 3. Experiment Analysis (实验结果解读)

### 3.1 Experimental Setup (实验设置)

**数据集**：快手商城搜索真实交互日志，时间描述为 2025 年 5–8 月，实际采集 91 天，约 10 亿 PV；前 90 天训练，最后一天测试。所有离线和消融使用其中全部或部分数据。主评估分别取 30,000 个点击配对和 30,000 个订单配对。用户数、商品数、去重规则、是否跨用户分组、具体日期及抽样流程未报告。

**指标**：主实验使用 HR@350、MRR@350；编码方案快速验证使用 Recall/HR@10、MRR@10。HR/Recall 越高表示前 K 候选覆盖正例越好；MRR 越高表示正例平均位置更靠前。原文表 3 写 Recall@10，主实验和表 7 写 HR@K，并未给出严格的多正例口径，不能未经说明把二者定义完全等同。

**Baseline**：实际线上 onlineMCA 返回结果，而非用若干离线模型拼出的简化级联系统；另外比较只保留召回与预排序、去掉精排的 MCA。优点是 baseline 真实且强，限制是内部特征、模型体量和各阶段预算不公开，不能严格分离架构收益与规模/训练预算收益。

线上商城搜索 A/B 指标包括 Item CTR、PV CTR、PV CVR、Buyer 和 Order。表 8 报告相对变化，不是百分点；显著性以 $p<0.05$ 区分。实验流量规模、持续时间、置信区间、随机化方式和检验细节未报告。

### 3.2 Main Results (主实验结果)

**表 5：订单覆盖显著改善，但 MRR 没有超过精排 baseline**

| 方法 | 订单 HR@350 | 订单 MRR@350 | 点击 HR@350 | 点击 MRR@350 |
|---|---:|---:|---:|---:|
| OnlineMCA | 51.74% | 19.26% | 64.40% | 16.89% |
| MCA w/o ranking | 75.75% | 4.19% | 80.23% | 3.00% |
| 纯 OPQ (8/256) | 19.43% | 9.55% | 22.57% | 7.42% |
| RQ (1024-1024-1024) | 57.39% | 9.12% | 63.63% | 7.46% |
| RQ (2048-1024-512) | 58.29% | 10.79% | 65.39% | 8.86% |
| RQ (4096-1024-256) | 58.57% | 11.21% | 64.51% | 9.24% |
| RQ (4096-1024-512) | 59.58% | 14.29% | 62.49% | 11.82% |
| + keywords | 62.38% | 14.30% | 66.14% | 12.10% |
| + L3 balanced | 63.16% | 13.59% | 68.26% | 11.67% |
| + Adaptive RS（RQ 版本） | 64.33% | 16.11% | 68.94% | 13.80% |
| RQ-OPQ (2/256) | 65.05% | 15.33% | 68.88% | 12.90% |
| RQ-OPQ + Adaptive RS，即完整 OneSearch | 66.46% | 18.38% | 71.06% | 16.33% |

相对 OnlineMCA，完整 OneSearch 的订单 HR 增加 14.72 个百分点，读者计算相对增加 28.45%；点击 HR 增加 6.66 个百分点，相对增加 10.34%。订单 MRR 低 0.88 个百分点，点击 MRR 低 0.56 个百分点，因此应表述为“覆盖更强、排序质量接近但略低”，而不是四个指标全面领先。

去掉 MCA 精排后 HR 更高但 MRR 很低，说明覆盖候选与将意图商品排到前列是不同问题。OneSearch 的 HR 仍低于 MCA w/o ranking，但 MRR 大幅更高，证明不能只追求召回覆盖。

对于 RQ-OPQ，加 Adaptive RS 将订单 MRR 从 15.33% 提到 18.38%，增加 3.05 个百分点；点击 MRR 从 12.90% 到 16.33%，增加 3.43 个百分点。两者平均为 3.24 个百分点，不能写成相对提升 3.24%。它最明显的价值是排序能力，而非仅提升候选数量。

L3 balanced 并非所有指标都改善：相对 +keywords，订单 MRR 从 14.30% 到 13.59%，点击 MRR 从 12.10% 到 11.67%。因此“CUR/ICR 更高就一定排序更好”不成立；编码碰撞减少还需要偏好训练配合。

**表 3：编码方案对比**

| 方法 | 全部组合 CUR | ICR | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| OnlineMCA | 未给 | 未给 | 0.3440 | 0.1323 |
| RQ-VAE | 1.17% | 38.83% | 0.2171 | 0.0689 |
| RQ-Kmeans | 7.03% | 68.08% | 0.2844 | 0.1038 |
| RQ-OPQ | 未给 | 91.91% | 0.3369 | 0.1194 |

RQ-OPQ 明显优于其他生成编码，但此表的 Recall@10 与 MRR@10 仍低于 OnlineMCA。它与表 5 的完整奖励训练、K=350 设定不同，不能跨表直接比较 0.3369 和 71.06%。

**表 8：纯生成与 RM 重排必须区分**

| 方法 | Item CTR | PV CTR | PV CVR | Buyer | Order |
|---|---:|---:|---:|---:|---:|
| MCA w/o ranking | -9.97% | -20.33% | -11.55% | -28.78% | -39.14% |
| OneSearch¹ 纯生成 | -1.10%* | -2.06%* | +0.39%* | +1.27%* | -2.22%* |
| OneSearch¹ + RM | +1.40% | +3.05% | +1.94% | +1.92% | +1.59% |
| OneSearch² 纯生成 | +1.45% | +1.40% | -0.12%* | -0.58%* | -0.69%* |
| OneSearch² + RM | +1.67% | +3.14% | +1.78% | +2.40% | +3.22% |

全部为相对 onlineMCA 的百分比变化；带 * 对应原文灰色，$p>0.05$，尚不显著。其余按表注为 $p<0.05$。

OneSearch¹ 使用 RQ-Kmeans 且不含隐式长期行为；OneSearch² 包含全部优化。纯生成²在点击指标上显著获益，但购买和订单未显著改善。最强五项业务收益全部来自² + RM。摘要里的订单 +3.22% 不应归属于纯生成方案，效率结果也不能未经核实全部绑定到 RM 重排版本。

**Figure 7：效率收益与可比边界**

> **Figure 7**：源码图注为 onlineMCA 与 OneSearch 的 MFU 和 OPEX 对比。HTML 未提供 img 链接，正文报告 MFU 3.26% → 27.32%，OPEX 降至 baseline 的 24.60%，即降低 75.40%。

按这两个 MFU 数值，读者计算绝对增加 24.06 个百分点、相对增加约 738.04%，约为原值 8.38 倍；原文写“相对增加 700.38%”，与所列数值不一致。另称 27.32% 优于通常约 40% 的 LLM MFU，也不符合大小关系且跨推理/训练场景未控制条件。可靠结论是相对其自身 MCA baseline 有明显改善，而非优于所有 LLM 系统。

未公开端到端延迟 P50/P99、吞吐、显存、GPU 型号与完整成本构成，无法单凭 MFU 推断所有负载下都更快。纯生成节省通信与多模型资源是可信的方向性解释，具体成本结论仍限于作者系统。

**表 9：同位置人工评估**

随机选 200 个 query、3,200 个 query-item 配对，在相同曝光位置比较。相关性由专家按 Good（主体和关键词均匹配）、Fair（只主体匹配）、Bad（主体不匹配）评级。

| 版本 | Page Good Rate | Item Quality | Query-Item Relevance |
|---|---:|---:|---:|
| OneSearch¹ | +0.84% | +1.69% | +1.40% |
| OneSearch² | +1.03% | +2.12% | +1.87% |

原文将这些数值称为提升，但未清楚给出是相对百分比还是百分点，不能自行确定。商品质量覆盖假货、图文不符和价格异常等检查。比较同位置有助于减轻位置差异，但没有给出评审一致性或置信区间。

**表 10、Figure 8：多 query 热度与行业覆盖**

| Query 热度 | 日 PV 定义 | OneSearch² Item CTR 相对收益 |
|---|---|---:|
| Top | >1,000 | +1.25% |
| Middle | >100 且 <1,000 | +2.27% |
| Long-tail | <100 | +1.33% |

恰好等于 100 或 1,000 的边界原文未说明。所有热度组均获益，中频组最高，不能据此说收益主要来自长尾。

![Figure 8：Top 30 行业的线上 CTR 相对变化，28 个行业正向，两个行业负向但不显著](https://arxiv.org/html/2509.03236v5/top30_industry.png)

作者报告 28/30 行业正向，平均收益 2.49%，正向结果显著；两个负向行业不显著。图中数字商品等表现较高，但未以表格报告每个行业精确数值，不根据柱高编造小数，也不把行业平均 2.49% 当成整体流量加权 CTR 收益。

**表 11：冷启动**

| 对象 | Warm 相对 CTR 收益 | Cold 相对 CTR 收益 | Average |
|---|---:|---:|---:|
| Item | +2.34% | +3.31% | +2.52% |
| User | +1.11% | +2.50% | +2.41% |

Cold item 定义为近 7 天上架且无交互；cold user 定义为过去 90 天未使用快手。两类冷启动收益均高于 warm，符合内容语义编码与默认 query 行为可改善稀疏反馈场景的直觉。样本数量、该表具体部署变体及显著性未完整报告，不与表 8 的整体增益直接合并。

**部署情况**：按 v5 报告，详情页搜索覆盖全部流量，商城搜索 50%，首页电商搜索 20%；服务数百万用户、日千万量级 PV。属于论文写作时的状态，并非对当前部署的实时核验。

### 3.3 Ablation Study (消融实验)

**表 6：行为信息的贡献**

| 删除/替换项 | 订单 HR@350 变化 | 订单 MRR@350 变化 | 点击 HR@350 变化 | 点击 MRR@350 变化 |
|---|---:|---:|---:|---:|
| 用 hash 替换行为构造的 uid | -0.94 | -0.37 | -1.72 | -0.36 |
| 去掉显式短期行为 | -3.43 | -1.53 | -4.15 | -1.32 |
| 去掉隐式长期行为 | -2.26 | -1.01 | -3.00 | -1.05 |
| 去掉滑动窗口增强 | -1.95 | -0.81 | -1.80 | -0.70 |

原表写百分号，且以完整模型指标为基准列负变化。结合文中平均增益表述，这里按绝对百分点解读；原文未额外明确 relative delta，复现时仍需核实。不能将这些数直接当成相对百分比。

短期显式历史贡献最大，平均 HR 差为 3.79 个百分点、平均 MRR 差约 1.43 个百分点；长期行为次之，行为 uid 的贡献较小。既然 uid 本身也使用历史，单独移除长行为 Q-Former 通道不等于模型完全没有长期信息，这些不是严格互不重叠的信号通道。

**表 7：SID 更长不等于更好**

| 方案 | 订单 HR@10 | 订单 MRR@10 | 点击 HR@10 | 点击 MRR@10 |
|---|---:|---:|---:|---:|
| RQ-OPQ (2/256) 基准 | 28.42% | 14.15% | 33.69% | 11.94% |
| 残差 OPQ 改 4 tokens，变化 | -2.36 | -1.77 | -2.52 | -1.56 |
| 三层中心及残差各用 2-token OPQ，变化 | -10.20 | -5.57 | -11.77 | -3.84 |
| 三层中心及残差各用 4-token OPQ，变化 | -24.18 | -11.83 | -27.11 | -9.61 |

变化值同样按百分点解读，原表未明确相对/绝对定义。更长残差码增加生成难度与延迟；全部中心和残差都再 OPQ 化则使层级语义难以显式表达。结果支持“保留可预测的层级结构，适量补细节”，而不是最大化 SID 长度或码本容量。

**Figure 6：增量商品下的编码稳定性**

![Figure 6a：商品增量过程中的独立编码率 ICR](https://arxiv.org/html/2509.03236v5/icr.png)

![Figure 6b：SID ratio 随商品增量变化](https://arxiv.org/html/2509.03236v5/sid_ratio.png)

以 7 月 15 日商品池构建 tokenizer，再观察新增商品到 8 月 18 日促销后的变化。正文报告 RQ-Kmeans 的 CUR 降低 1.11%，RQ-OPQ 只降低 0.43%。不过图注、子图名与正文在 ICR、SID ratio、CUR 的称呼上不完全统一，且下降是百分点还是相对变化未明确。可得出残差 OPQ 对新商品更稳定的有限结论，不能夸大为永远不需更新码本。

## 4. Summary & Reflections (总结与思考)

### 4.1 Strengths (值得借鉴的地方)

**把搜索强相关性落实到 tokenization，而不是只在末端补一个相关性打分。** 关键词增强先减少冗余属性噪声，RQ 保存粗到细语义，残差 OPQ 保存同类商品差异，最终 RM 相关性项再加约束。这是表示、生成、偏好训练三层共同处理相关性，而非依赖单一 loss。

**层级结构与区分能力分工明确。** 纯 OPQ 主实验明显较差，全层均衡与全层 OPQ 消融也退化。工程上应联合优化“是否容易生成正确前缀”与“能否分清具体商品”，不能只看编码重建误差、唯一性或理论容量。

**行为预算按信息价值分配。** 最近行为显式输入保留细节，长行为按行为类型和语义层级压缩，再以 Q-Former 注入。短历史最大窗口 5，仍在消融中产生最大收益，说明有效上下文选择可能比盲目扩长更重要。

**偏好训练采用分阶段的教师与真实反馈。** 先用 RM/传统精排教相对次序，再用真实交互持续更新，兼顾启动稳定性与摆脱教师局限。增加 winner 的监督似然项也是值得迁移的设计思想，但该论文具体偏好公式不能未经澄清照搬。

**真实工业 baseline 与业务指标具有说服力。** 不用弱化的离线级联当 baseline，既看 HR/MRR，也看线上点击、购买、订单和效率。同时保留纯生成与 RM 重排两个版本，给出了从替代旧链路到继续追求业务最优的实际迁移路径。

### 4.2 Limitations & Improvements (不足与改进方向)

**作者明确提出的方向**

作者计划探索实时在线编码与统一编码/推理，缩小周期性 tokenization 与流式训练间的间隔；进一步研究更稳健的强化学习以及图片、视频等多模态商品信息。原文的“添加新关键词而不重构码本仍能生成商品 SID”只是探索性观察，没有给出大规模定量评估。

**阅读者分析：端到端的边界要分清**

纯生成²已改善点击且大幅简化系统，但显著订单 +3.22% 来自额外 RM selection。准确评价是“能以纯生成替代大部分传统链路，并以轻量/额外重排获取更强转化”，不是已经证明单个生成模型完全替代所有精排且在业务上全面优于原系统。可验证改进是把 RM 的转化与相关性排序更充分蒸馏到纯生成版本，并在相同资源预算下比较纯生成、RM 重排和 MCA。

**阅读者分析：公式与数值是最直接的复现风险**

偏好差倒数的文字解释与公式方向不一致；list-wise loss 的 hinge 方向导致落后 winner 可能无偏好梯度；行为 uid 对类别编号直接求平均缺乏几何依据。建议在实现前向作者核实原公式，并用微型 winner/loser 样例检查梯度方向、reward gap 为零时的行为及码本编号随机置换的不变性，不把自己修正后的模型称为原文复现。

原文另有 43.42% 与表 2 的 43.32% 不一致、扩容段落比较对象表述疑似笔误、MFU 相对提升计算错误，以及图 6 指标称呼不一致。笔记优先使用表格明确数值，并逐项标注疑点。

**阅读者分析：相关性和离散映射还缺少运行级信息**

ICR 91.91% 仍有碰撞；缺少同 SID 多商品映射、无约束 beam 无效 SID 比例、下架与禁售过滤、库存变动和 query 冷门属性匹配的细节。可以针对同品类但品牌/颜色/规格不同的困难 query，报告属性准确率、无效 SID 率、碰撞组大小、冷启动商品可达率，以及 P99 延迟，检验“独特属性更好保留”究竟来自残差表示还是外围过滤。

**阅读者分析：历史反馈偏差尚未解决**

训练和评估来自传统系统采集的日志；RM 还可能直接复用传统精排。加 10 与取 log 只处理计数极端，不自动消除曝光选择与位置偏差。可通过小流量随机探索或显式曝光倾向校正，检验真实偏好提升是否仍成立；对没有历史曝光的新商品尤其需要独立验证。

**阅读者分析：长期行为压缩可能丢失多兴趣与时序**

同层求和不保留单条行为顺序，也可能把多个互不相关兴趣混在一起。可以比较时间衰减、按当前 query 聚合、分兴趣 memory、保留 OPQ 细粒度残差等方案，同时固定编码预算，衡量多兴趣/跨类目搜索的收益，避免只靠扩模型获得提升。

**阅读者分析：规模与泛化证据有限**

只有快手私有数据，线上总参数和训练预算保密，无公开数据集验证，也没有同预算的其他生成式搜索模型对比。没有显式 scaling law 实验，因此“线上至少大于 BART 100 倍”不能作为规模效应结论。真实用户案例中的“银戒指→情侣戒指”说明潜在意图关联，但不足以独立证明具有更强通用推理能力。

**最终判断**：OneSearch 的重要性在于给出搜索场景下“层级语义 + 细粒度残差 + 多视角行为 + 偏好迁移”的工业组合方案，并展示了相对 MCA 的资源效率和覆盖优势。阅读时最应守住两条界线：纯生成与 RM 重排不是同一个结果设定；结构和实验可以借鉴，但偏好 loss、用户 SID 聚合及部分统计口径需要作者澄清后才能严谨复现。
