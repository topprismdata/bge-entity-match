# 论文草稿蓝图（Path A · 工业应用顶会方向）

> **目标投稿会议**：KDD Applied Data Science (ADS) Track / PVLDB Industrial Track / ACM SIGSPATIAL Industry Track
> **代码底座**：`TopoER` (`topprismdata/topo-er`，原 `bge-entity-match`)
> **状态**：初稿框架与学生实验执行手册（待学生补齐多城市大规模实验数据后定稿）

---

## Title（拟定英文标题）

**Geocoding-Free and Risk-Controlled Retail Entity Resolution for Imprecise Chinese Addresses via Canonical Address Graphs**

（备选偏 KDD ADS 风格：**Beyond Fragile Geocoding: Reliable Cross-System Retail Store Matching via Canonical Address Graphs and Conformal Risk Control**）

---

## Abstract（英文摘要草稿）

Cross-system Point-of-Interest (POI) and retail store entity resolution (ER) is a foundational data integration task for FMCG supply chains, omnichannel retail analytics, and local-life platforms. Existing geospatial ER pipelines predominantly rely on external geocoding APIs to project textual addresses into geographic coordinates for spatial blocking and distance-based matching. However, through an empirical audit of real-world Chinese retail networks spanning metropolitan districts and lower-tier counties/townships, we uncover three pervasive failure modes that severely degrade coordinate-centric pipelines: **(1) silent centroid fallback**, where imprecise township or road-only addresses collapse onto administrative centroids, causing both false spatial collisions and false rejections; **(2) dual-frontage commercial parcels**, where two systems record valid yet disjoint road names on opposite sides of the same mall or residential compound; and **(3) same-brand alias and sequence collisions**, where heterogeneous sub-brands and numbered branch names (e.g., *Branch 2* vs. *District Landmark Store*) confound general-purpose text encoders.

To address these challenges without incurring external geocoding noise or API costs, we present a **geocoding-free, risk-controlled retail ER framework** combining four synergistic components: (i) ontology-guided structured decomposition of store names and Chinese addresses with homophone tolerance; (ii) a **training-free Canonical Address Graph** that merges homophone, substring, and directional-road anchor variants and performs IDF-weighted 2-hop/4-hop sparse propagation to bridge dual-frontage and cross-district mislabeled records in milliseconds; (iii) **cascaded CrossEncoder reranking** coupled with **global 1-to-1 Hungarian assignment**, cutting neural reranking cost by over 4× while eliminating many-to-one collisions; and (iv) **Split Conformal Prediction** over a strictly independent random calibration set with hard runtime validity gates to provide finite-sample Type-I false-positive-rate guarantees among non-matches ($\text{FPR} \le \alpha$) for automated acceptance. Extensive experiments on [N] real-world Chinese retail matching datasets totaling [M] store pairs across urban and rural regions demonstrate that our system outperforms geocoding-based, neural, and zero-shot LLM baselines while reducing manual audit workload by over [X]% under strict statistical risk bounds.

---

## Section 1: Introduction（引言结构）

1. **业务背景**：快消品牌商（如伊利、太古、联合利华）与连锁零售系统（如家家悦、永辉）及地图 POI（高德/美团）之间存在海量跨系统门店主数据对齐需求，直接决定铺市率统计、陈列费用核销与动销归因。
2. **现有范式及其隐藏陷阱（反直觉核心洞察）**：
   - 传统方案（Geo-ER、高德/百度地理编码 + 距离阈值）假设坐标准确；
   - **实证揭露三大痛点（配 Figure 1 真实案例图）**：
     - *Silent Centroid Fallback（静默质心退化）*：乡镇地址（如“大辛店镇驻地”）退化到镇政府质心，导致同镇不同店距离 0m（假阳性），同店一边精确小区一边镇驻地距离 3km（假阴性）。
     - *Dual-Frontage Parcels（商业体双面临街）*：如“正阳路477号丰金广场” vs “政府大街609号”，纯道路字符串零交集。
     - *Same-Brand Heterogeneity & Sequence Collision（同品牌子品牌异构与序号碰撞）*：同一零售集团混用 `家家悦/SPAR/世伴/宝宝悦/好惠星`，且 `蓬莱2店/大辛2店`、`牟平水道/牟平水道2店` 极易发生多对一错配。
3. **本文方案与四大贡献（Contributions）**：
   - 贡献 1：系统刻画中国下沉零售跨系统实体对齐的三大长尾失效模式，并首次分层（城区 vs 乡镇）实证量化传统地理编码的精度崩塌。
   - 贡献 2：提出 **Zero-Training Canonical Address Graph**（规范地址图），融合三段式店名拆分、中文地址要素解析、拼音同音与 AOI 包含归并、IDF 多跳稀疏传播，在零地理编码依赖下破解双面临街与跨区标错。
   - 贡献 3：设计 **Cascaded Reranking + 1-to-1 Hungarian Assignment** 架构，在消费级硬件上实现 4× 提速并消除多对一冲突。
   - 贡献 4：将 **Split Conformal Prediction** 引入实体匹配放行门控，在独立随机校准集与硬校验门控下给出有限样本 Type-I 误接受率边界（$\text{FPR} \le \alpha$，同时明确区分 $\text{FDP}/\text{FDR}$），并开源脱敏基准与可配置 YAML 本体引擎。

---

## Section 2: Related Work & Differentiation（相关工作与防撞车对比）

> **审稿人防线**：主动正面对比 2024–2026 最接近的顶会工作，避免被质疑 Novelty 重合。

| 代表工作 | 顶会/年份 | 核心做法 | 与本文的本质差异 |
| :--- | :--- | :--- | :--- |
| **Geo-ER** (Balsebre et al.) | 2022 | 文本 + 经纬度 + 邻域 GAT | 依赖输入坐标；未解决中文乡镇模糊地址的质心退化问题 |
| **MGeo / ERNIE-GeoL** | KDD 2022 / arXiv 2023 | 地理上下文多模态预训练 | 面向高德/百度地图自有 GIS 底图；企业跨表场景无内部底图与坐标，我们可将其作为前端要素解析器集成 |
| **StructAM** | LREC-COLING 2024 | LM + GraphSAGE 地址结构图 | 需针对特定数据集端到端训练 GNN；本文面向冷启动新零售商，采用零训练地理作用域规范锚点图 + 1-to-1 全局分配 + 风险控制 |
| **Amazon Address Graph** | SIGSPATIAL / EMNLP 2024 | 历史派送弱监督构建地址图 | 依赖亿级历史物流妥投轨迹作为弱监督信号；本文解决**无历史轨迹、两表冷启动**的企业数据集成 |
| **ALER / AnyMatch** | 2024 / PVLDB 2025 | 主动学习采样 / 小模型微调 | 聚焦通用二分类 ER，未考虑地理双面临街、1-to-1 全局互斥与共形预测 Type-I FPR 风险保证 |

---

## Section 3: Problem Formulation & Empirical Failure Analysis（问题定义与实证分析）

1. **形式化定义**：给定品牌商门店集合 $Q$ 与零售系统主数据集合 $C$，求带拒识选项（$\varnothing$）的一对一映射 $\pi: Q \to C \cup \{\varnothing\}$，在满足自动放行门控的 Type-I 误接受率 $\mathbb{P}(\text{accept} \mid y=0) \le \alpha$（并同步报告经验 $\text{FDP}$）的约束下，最大化自动放行覆盖率 $|Q_{\text{auto}}|/|Q|$ 与配对级 F1。
2. **实证分析（需学生用大数据集补齐统计占比）**：
   - 统计数据集中 `城区 vs 乡镇` 比例、`双面临街` 占比、`跨区标错` 占比、`同品牌异名/序号店` 占比；
   - 给出 **Table 1 / Figure 2**：调用商业地理编码 API 在城区桶 vs 乡镇桶的真实定位误差分布（箱线图）与距离阈值误杀率。

---

## Section 4: Methodology（核心方法，4 个子节）

### 4.1 Ontology-Guided Structured Decomposition（本体引导的结构化拆解）
- **YAML 领域本体**：外置子品牌同义表、区划更名表（如撤市设区）、道路别名表，实现跨零售商零代码迁移。
- **门店名三段式解析（Meituan-style）**：拆为 `(Subbrand, Landmark, Sequence)`，并提出**纯区县序号绑定规则**（如 `蓬莱3店` 保留 `蓬莱3` 作为原子地标，防止退化为 `蓬莱` 导致同区假匹配）。
- **中文地址要素解析（MGeo GeoETA + 规则后处理）**：抽离 `{District, Town, Road, HouseNum, AOI}`，剔除相对方位噪声（`西南140米/对面/旁`）与道路前缀行政区残字；引入**无声调拼音等价判定**消除同音错字。

### 4.2 Geocoding-Free Canonical Address Graph（免地理编码规范地址图）
- **节点规范化合并（Canonical Anchor Merging）**：
  1. 同音归并（无声调拼音相同合并为同一节点）；
  2. AOI 包含归并（长 AOI 如 `力高阳光海岸` 自动挂载到规范父节点 `力高`）；
  3. 道路方向主干归一（`振兴中路` → `振兴路`）。
- **IDF 加权稀疏图构建与多跳传播**：
  - 节点权重 $w(u, a) = \gamma_{\text{type}(a)} \cdot \left(\log\frac{N+1}{\text{df}(a)+1} + 1\right)$，其中 $\gamma_{\text{AOI}} > \gamma_{\text{ROAD\_NUM}} > \gamma_{\text{ROAD}} > \gamma_{\text{TOWN}} \gg \gamma_{\text{DIST}}$；
  - 2-hop 直接锚点相似度 $S^{(2)} = \tilde{W}\tilde{W}^\top$；
  - 阻尼 4-hop 非区县邻域传播 $S^{(4)} = P^2$（屏蔽 `DIST` 节点防止区县级扩散），最终图结构相似度：
    $$S_{\text{graph}} = \text{clip}\big(0.85\, S^{(2)}_{QC} + 0.15 \min(1, 3\, S^{(4)}_{QC}), 0, 1\big)$$

### 4.3 Cascaded Reranking & Global 1-to-1 Assignment（级联精排与全局一对一分配）
- **软分治多路召回**：$\mathcal{P}(q) = \text{TopK}_{\text{same-dist}}(q) \cup \text{TopK}_{\text{global}}(q) \cup \text{TopK}_{\text{graph}}(q) \cup \text{TopK}_{\text{AOI}}(q)$（彻底防止跨区标错漏召回）。
- **级联精排（Cascaded Reranking）**：
  - 快速通道计算 $s_{\text{fast}}(q, c) = \min(1, 0.45 s_{\text{slot}} + 0.30 s_{\text{bge-full}} + 0.25 s_{\text{bge-addr}} + 0.12 s_{\text{graph}}) + \beta \mathbb{I}[\text{same\_dist}]$；
  - 仅对未通过高置信门控或 Top1–Top2 分差 $< \delta$ 的灰区样本（约 15%–20%），取 Top-6 候选送入 FP16 CrossEncoder 做尺度一致的残差融合：$s_{\text{final}} = 0.85 s_{\text{fast}} + 0.15 s_{\text{ce}}$。
- **带拒识虚拟列的匈牙利算法**：构造 $n_Q \times (n_C + n_Q)$ 收益矩阵，右侧 $n_Q$ 个虚拟列赋值为拒识阈值 $\tau_{\text{unmatch}}$（正值），用 `linear_sum_assignment(-Cost)` 全局求解最优一对一分配，同时保留 Query 端重复编码行。

### 4.4 Risk-Controlled Acceptance via Split Conformal Prediction（共形预测风险控制）
- 严格区分三个互不相交集合：
  1. **轻量元融合训练集**（可用 ALER 主动采样少量样本拟合 L2 逻辑回归特征权重）；
  2. **独立随机校准集 $\mathcal{D}_{\text{cal}}$**（保证与测试集满足可交换性 Exchangeability，且负样本数 $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$）；
  3. **独立测试集 $\mathcal{D}_{\text{test}}$**。
- 在 $\mathcal{D}_{\text{cal}}$ 的负样本上计算第 $\lceil (n_{\text{neg}}+1)(1-\alpha) \rceil$ 顺序统计量 $\hat{q}_{1-\alpha}$，满足有限样本保证：
  $$\mathbb{P}\big(\hat{p}(q, c) \ge \hat{q}_{1-\alpha} \mid y = 0\big) \le \alpha$$

---

## Section 5: 给学生的《大规模实验执行手册》（Student Experimental Protocol）

### 5.1 数据集扩容要求（发顶会硬门槛）
请学生收集并脱敏整理至少 **3–4 个真实多源零售数据集**（总规模建议 **3,000–10,000+ 门店对**）：

| 数据集代号 | 区域类型 | 覆盖场景 | 建议规模 | 重点验证目标 |
| :--- | :--- | :--- | :---: | :--- |
| **D1: Yantai-JJY** | 三线+下沉县域/乡镇 | 家家悦零售系统 vs 伊利（已验证） | 122 × 231（可扩展全山东家家悦 1,000+） | 乡镇模糊地址 + 序号店碰撞 |
| **D2: Tier1-Metro** | 一线高密度城区（如上海/广州/深圳） | 连锁商超/便利店 vs 品牌商/高德 | 1,500–3,000 对 | 商业体“双面临街”+ 同路段高密度碰撞 |
| **D3: Cross-Brand-FMCG** | 跨省多城市混合 | 另一零售系统（如永辉/大润发/太古乡镇） | 2,000–5,000 对 | 零样本跨城市/跨品牌迁移（仅换 YAML 本体） |

> **标注规范**：每条测试样本除标 `匹配(1)/不匹配(0)` 及 `Ground-Truth Candidate ID` 外，请额外打上 4 个属性标签以便做分层分析：`is_rural(乡镇)`、`is_dual_frontage(双面临街)`、`is_cross_district_err(跨区标错)`、`is_seq_store(序号店)`。

### 5.2 必须对比的 6 个 Baselines（Table 2 主实验表模板）
1. **BM25 / RapidFuzz**（经典词面基线）
2. **BGE-large-zh-v1.5 (Bi-encoder only)**（纯双塔向量基线）
3. **BGE + CrossEncoder (Full)**（传统两阶段精排基线）
4. **Geocoding + Distance Gate**（调用高德/百度地理编码 + 200m/500m/2km 阈值，**核心对照！**）
5. **MGeo / StructAM (LREC-COLING 2024)**（地理预训练模型 & 开源地址结构图基线）
6. **LLM Zero-Shot (Qwen-Max / GPT-4o)**（对比 Top-1 F1、推理延迟与单千条 API 成本）
7. **Ours (Full Pipeline)**（汇报 Precision、Recall、F1、1-to-1 Conflict Rate、End-to-End Latency）

### 5.3 必须完成的 3 组深度分析实验
1. **Table 3 · 消融实验（Ablation Study）**：依次移除 `Slot Parsing`、`Pinyin Homophone`、`Canonical Graph Merging`、`AddressGraph`、`Hungarian 1-to-1`、`Cascade Reranking`，汇报 F1 与耗时变化。
2. **Figure 3 · 分层失效对比图（杀手锏图表！）**：在 **城区 vs 乡镇** 和 **单面临街 vs 双面临街** 两个维度上，对比 `Geocoding + Distance` 与 `Ours` 的 F1 差距，直观呈现地理编码在乡镇与双面临街场景的精度崩塌。
3. **Figure 4 · Conformal 风险校准曲线**：在独立随机校准集（确保 $n_{\text{neg,cal}} \ge 100$）上测试 $\alpha \in \{0.01, 0.02, 0.05, 0.10\}$，绘制 `Target Risk α` vs `Empirical Type-I FPR on Test Set`、`Empirical FDP` 与 `Auto-Accept Coverage`，验证实际 Type-I FPR 严格落在对角线下方。

### 5.4 防拒稿红线清单（学生跑实验前必查）
- [ ] **严禁数据泄露**：校准集 $\mathcal{D}_{\text{cal}}$ 与测试集 $\mathcal{D}_{\text{test}}$ 必须严格物理隔离；
- [ ] **严禁把 AL 主动采样集直接当 Conformal 校准集**：AL 集只用于训练元融合器权重，Conformal 校准必须用独立随机采样集（或实现 Weighted Conformal Prediction）；
- [ ] **负样本量达标**：跑 $\alpha = 0.02$ 时，校准集负样本必须 $\ge 50$（建议 $\ge 100$）；
- [ ] **MGeo 对比**：至少在 1 个大数据集上对比 `规则解析` vs `--use-mgeo`（MGeo GeoETA），回应审稿人对跨省正则泛化性的质疑。
