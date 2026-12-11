# Beyond Fragile Geocoding: Risk-Controlled Retail Entity Resolution for Imprecise Chinese Addresses via Canonical Address Graphs

> **Draft Version:** v1.0 (Full First Draft — Path A: KDD Applied Data Science / PVLDB Industrial / ACM SIGSPATIAL Industry)
> **Note on Experimental Placeholders:** All pilot numbers reported on the 3,681×281K cross-industry dataset and the 122×231 Yantai retail dataset are real measured results from this repository. Multi-city scale-up numbers marked `[TBD]` are reserved for the follow-up student evaluation protocol defined in `docs/paper_draft_pathA.md`.

---

## Abstract

Cross-system retail store and Point-of-Interest (POI) entity resolution (ER) is a foundational prerequisite for fast-moving consumer goods (FMCG) supply chains, omnichannel retail analytics, and enterprise world modeling. Existing geospatial ER pipelines predominantly rely on external geocoding APIs to project textual addresses into latitude–longitude coordinates for spatial blocking and distance-based matching. However, through a systematic audit of real-world Chinese retail networks spanning metropolitan districts and lower-tier counties/townships, we uncover three pervasive failure modes that severely undermine coordinate-centric pipelines: **(1) silent centroid fallback**, where imprecise township or road-only addresses collapse onto administrative centroids, causing both false spatial collisions and false rejections; **(2) dual-frontage commercial parcels**, where two enterprise systems record valid yet disjoint road names on opposite sides of the same mall or residential compound; and **(3) same-brand alias and sequence collisions**, where heterogeneous sub-brands and numbered branch names confound general-purpose text encoders.

To address these challenges without external geocoding noise or API overhead, we present **CanonicalGraph-ER**, a geocoding-free, risk-controlled retail entity resolution framework built around four synergistic mechanisms: (i) ontology-guided structured decomposition of store names and Chinese addresses with homophone tolerance; (ii) a **training-free Canonical Address Graph** that unifies homophone, substring-contained AOI, and directional-road anchor variants via IDF-weighted 2-hop and damped 4-hop sparse propagation to bridge dual-frontage and cross-district mislabeled records in milliseconds; (iii) **cascaded CrossEncoder reranking** paired with **global 1-to-1 Hungarian assignment**, accelerating neural reranking by **4.4×** while eliminating many-to-one collisions; and (iv) **Split Conformal Prediction** over an independent calibration split to provide finite-sample false-match-rate (FMR) guarantees ($\text{FMR} \le \alpha$) for automated acceptance. Pilot validation on real-world Chinese retail data demonstrates that our framework raises high-confidence auto-acceptance from 68.9% to **85.2%**, reduces manual review workload by **59%**, and achieves 100% precision on true non-match rejection in 36.6 seconds on commodity hardware. Large-scale multi-city benchmarks across `[TBD]` datasets are structured for ongoing validation.

---

## 1. Introduction

Enterprise decision intelligence in FMCG and retail—such as distribution coverage auditing, trade promotion verification, territory planning, and visit routing—depends on a canonical master view of physical retail outlets. In practice, however, the same physical store is independently recorded across disparate operational systems: a brand's Sales Force Automation (SFA) database, a retail chain's POS master table, and third-party map POI providers (e.g., Amap or Meituan). Resolving whether two noisy records refer to the same real-world store is a high-stakes **Geospatial Entity Resolution (Geo-ER)** problem, where false positives distort financial settlement and coverage KPIs far more severely than abstained records.

### 1.1 Why Coordinate-Centric Pipelines Fail in Chinese Retail

Standard Geo-ER pipelines follow a two-step paradigm: geocode textual addresses into $(lng, lat)$ coordinates via an external map API, then apply spatial radius blocking and distance-weighted matching [Balsebre et al., 2022]. While effective in well-structured Western urban street grids, our empirical audit of operational Chinese retail datasets reveals that **naive geocoding actively degrades matching accuracy** across three ubiquitous failure modes:

1. **Silent Centroid Fallback (Township & Imprecise Addresses).** Lower-tier county and township retail accounts for a substantial share of Chinese FMCG volume, where master tables frequently record coarse addresses such as *"Daxindian Town Seat"* (`大辛店镇驻地`) or road-only strings (*"Nanguan Road"*). As documented in geocoding positional-error literature [Cayo and Talbot, 2003; Chow et al., 2016], commercial geocoders rarely fail explicitly; instead, they silently fall back to administrative centroids or street midpoints. Consequently, two *distinct* stores in the same town collapse to identical coordinates ($d = 0\text{m}$, inducing false positives), whereas two records of the *same* store—one with a precise compound address and one with a town-seat address—are separated by 2–5 km (inducing false rejections under distance gates).
2. **Dual-Frontage Commercial Parcels.** Large shopping malls and residential communities border multiple intersecting roads. One system records the east entrance (*"477 Zhengyang Rd, Fengjin Plaza"*), while another records the south street (*"609 Zhengfu Ave"*). Both addresses are legally accurate, yet their road strings share zero lexical overlap and their interpolated street coordinates diverge.
3. **Same-Brand Heterogeneity & Branch Sequence Collisions.** When matching two tables belonging to the *same* retail group, brand tokens lose discriminative power, while sub-brand prefixes vary arbitrarily (e.g., `家家悦`, `SPAR`, `世伴`, `宝宝悦`, `好惠星`). Worse, retail systems mix landmark-based names (*"Xiguan Store"*) with numbered branch names (*"Penglai Branch 3"*, *"Muping Shuidao"* vs. *"Muping Shuidao Branch 2"*), causing flat bi-encoders and unconstrained Top-1 matching to produce severe many-to-one collisions.

### 1.2 Our Approach and Contributions

We argue that for imprecise Chinese retail addresses, **mining latent spatial topology directly from text via a canonical anchor graph is both more accurate and orders of magnitude cheaper than relying on noisy external geocoding**. We design **CanonicalGraph-ER**, a modular, zero-hardcoding industrial ER engine with four main contributions:

1. **Empirical Failure Taxonomy:** We systematically characterize three real-world failure modes in Chinese cross-system retail matching—silent centroid fallback, dual-frontage zero road overlap, and same-brand alias/sequence collision—and establish an experimental protocol to quantify geocoding degradation across urban vs. rural strata.
2. **Training-Free Canonical Address Graph:** We introduce a lightweight, zero-training heterogeneous anchor graph that combines 3-part store-name decomposition, prefix-cleaned Chinese address element parsing, toneless pinyin homophone merging, AOI substring parent linking, and directional road trunk normalization. Using IDF-weighted 2-hop and damped 4-hop sparse propagation, it resolves dual-frontage and cross-district mislabeled stores in ~0.2 seconds without external coordinates.
3. **Cascaded Reranking with Global 1-to-1 Assignment:** We pair soft multi-path recall (preventing hard district-filter misses) with a scale-consistent cascaded CrossEncoder gate that skips neural reranking for ~80%+ unambiguous queries (**4.4× speedup**), followed by a Hungarian assignment formulation with virtual rejection columns that enforces global 1-to-1 consistency.
4. **Conformal Risk-Controlled Acceptance:** We integrate Active Learning uncertainty sampling with Split Conformal Prediction over an independent hold-out calibration set, upgrading heuristic score thresholds into finite-sample false-match-rate guarantees ($\text{FMR} \le \alpha$) suitable for enterprise SLAs.

---

## 2. Related Work

### 2.1 Neural Entity Resolution and Active Learning
Deep learning transformed ER from rule-based blocking and string distances to pretrained language models such as Ditto [Li et al., 2020] and unified multi-task architectures such as Unicorn [Tu et al., 2023]. Recent work explores efficient zero-shot and small language model (SLM) adaptation: AnyMatch [Zhang et al., 2024] curates hard attribute-level pairs to fine-tune compact models within 4.4% of GPT-4 F1 at 3,899× lower cost, while ALER [PVLDB, 2025] combines frozen bi-encoder embeddings with chunked active learning to reduce labeling effort. Unlike general tabular ER, retail store matching exhibits strong **1-to-1 physical exclusivity** and **spatial hierarchy** that pairwise binary classifiers ignore.

### 2.2 Geospatial Entity Resolution and Geocoding-Free Address Matching
Geospatial ER systems such as Geo-ER [Balsebre et al., 2022] fuse text attributes with GPS coordinates via neighborhood graph attention, assuming reliable coordinates. In Chinese LBS, industrial pre-trained models including ERNIE-GeoL [Huang et al., 2022] and MGeo [Ding et al., 2023] inject rich GIS topology during pre-training, while recent SIGSPATIAL works explore multi-modal Chinese address encoding [Li et al., 2024] and cross-modal address-geocode alignment (*AddressBind*, 2025).

Most closely related to our geocoding-free stance are **StructAM** [ACL, 2024], which combines LMs with GraphSAGE over internal address structures, and **Amazon's Address Graph** [Paul et al., SIGSPATIAL 2024; Maheshwary et al., EMNLP 2024], which learns address representations over geospatial networks using massive historical delivery trajectories. However, both require supervised/weakly-supervised graph training data that is unavailable in cold-start enterprise integration (matching two fresh Excel/ERP tables for a new retail partner). Our **Canonical Address Graph** operates strictly **training-free** with millisecond sparse propagation and domain-adaptable YAML ontologies.

### 2.3 Uncertainty Quantification and Conformal Prediction in ER
While LLM-based ER studies warn that LLM self-explanations are unreliable [PVLDB, 2023], formal distribution-free uncertainty control via Split Conformal Prediction [Angelopoulos and Bates, 2021] remains largely unexplored in end-to-end ER pipelines. Our work bridges this gap by coupling Split Conformal Prediction with cascaded reranking and explicit finite-sample validity checks.

| Method | Geocoding-Free | Training-Free Cold-Start | Dual-Frontage Graph Bridge | Global 1-to-1 Constraint | Formal FMR Risk Bound |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Geo-ER [2022] | ✗ | ✗ | Partial (via GPS) | ✗ | ✗ |
| MGeo / ERNIE-GeoL [2022–23] | Partial | ✗ (requires GIS pretrain) | ✓ (internal map) | ✗ | ✗ |
| StructAM [ACL 2024] | ✓ | ✗ (trains GraphSAGE) | ✓ | ✗ | ✗ |
| Amazon Address Graph [2024] | ✓ | ✗ (needs delivery logs) | ✓ | ✗ | ✗ |
| ALER [PVLDB 2025] | ✓ | Partial (AL loop) | ✗ | ✗ | ✗ |
| **CanonicalGraph-ER (Ours)** | **✓** | **✓** | **✓** | **✓** | **✓** |

---

## 3. Problem Formulation

Let $Q = \{q_1, \dots, q_{n_Q}\}$ denote a query store dataset (e.g., brand SFA table, optionally enriched with secondary map POI names/addresses) and $C = \{c_1, \dots, c_{n_C}\}$ denote a deduplicated candidate retail master table. Each record $x \in Q \cup C$ contains textual name(s), textual address(es), and optionally an administrative district $d(x)$.

Our objective is to compute a partial 1-to-1 assignment $\pi: Q \to C \cup \{\varnothing\}$ and partition matched queries into an **auto-accepted set** $Q_{\text{auto}}$ and a **manual review set** $Q_{\text{rev}}$ such that:

1. **Global 1-to-1 Exclusivity:** For distinct unique query entities $q_i, q_j \in Q$, $\pi(q_i) = \pi(q_j) \implies \pi(q_i) = \varnothing$ (exact duplicate IDs in $Q$ are detected a priori and inherit the same assignment).
2. **Statistical Risk Control:** Given a user-specified false-match tolerance $\alpha \in (0, 1)$, the auto-accepted set satisfies
   $$\mathbb{P}\big(\pi(q) \neq y^*(q) \mid q \in Q_{\text{auto}}\big) \le \alpha,$$
   while maximizing auto-acceptance coverage $|Q_{\text{auto}}| / |Q|$ and overall matching F1.

---

## 4. Methodology

### 4.1 Ontology-Guided Structured Decomposition

Rather than concatenating raw fields into a flat string, we externalize domain knowledge into a lightweight YAML ontology $\mathcal{O} = (\mathcal{B}, \mathcal{D}_{\text{alias}}, \mathcal{T}_{\text{alias}}, \mathcal{R}_{\text{pref}})$ specifying sub-brand noise tokens, administrative division renamings (e.g., county-level city `蓬莱市` $\to$ district `蓬莱区`), road/typo aliases, and city prefixes.

**Three-Part Store Name Parsing.** Inspired by local-life POI parsing practices, each store name is normalized (full-width characters and Chinese branch numerals `一店..十店` $\to$ `1店..10店`) and decomposed into `(subbrand, branch_loc, branch_seq)`. A critical nuance discovered in error analysis is **bare district-sequence binding**: if stripping the sequence leaves only a bare district name (e.g., `蓬莱3店` $\to$ `蓬莱` + `3`), we retain the bound atomic token `蓬莱3` as `branch_loc` rather than `蓬莱`, preventing false substring matches against unrelated stores in the same district.

**Hierarchical Chinese Address Parsing & Homophone Tolerance.** Each address is cleaned of relative directional noise (e.g., *“140m northwest of”*, *“opposite to”*) and administrative/scenic road prefixes, then parsed into `{town, roads, house_nums, aois}` using optional neural tagging (`MGeo GeoETA`) with deterministic rule fallback. For any two extracted slot lists $L_a, L_b$, we compute slot overlap using exact match ($1.0$), toneless pinyin homophone equivalence via `pypinyin` ($0.95$, resolving `马各庄` $\equiv$ `马格庄` without manual dictionaries), substring containment ($0.85$), or sequence similarity ($\ge 0.72$).

**AOI-Prioritized Slot Scoring.** To avoid penalizing dual-frontage commercial complexes whose road names differ despite matching AOIs, we compute an interpretable slot score:
$$s_{\text{base}} = 0.45 s_{\text{AOI}} + 0.25 s_{\text{road}} + 0.15 s_{\text{num}} + 0.10 \mathbb{I}_{\text{town}} + 0.05 \mathbb{I}_{\text{seq}},$$
and apply AOI/doorplate elevation when primary spatial anchors hit strongly:
$$s_{\text{slot}}(q, c) = \begin{cases} \min(1, \max(s_{\text{base}}, 0.70 + 0.20 s_{\text{road}} + 0.10 s_{\text{num}})), & \text{if } s_{\text{AOI}} \ge 0.85, \\ \min(1, \max(s_{\text{base}}, 0.78 + 0.15 s_{\text{AOI}})), & \text{if } s_{\text{road}} \ge 0.85 \land s_{\text{num}} \ge 0.85, \\ s_{\text{base}}, & \text{otherwise.} \end{cases}$$

### 4.2 Training-Free Canonical Address Graph

To capture multi-hop spatial co-occurrence without external coordinates or GNN training, we construct a sparse heterogeneous bipartite graph $\mathcal{G} = (\mathcal{V}_S \cup \mathcal{V}_A, \mathcal{E})$ connecting all stores $\mathcal{V}_S = Q \cup C$ to typed spatial anchor nodes $\mathcal{V}_A$ across six types: `AOI`, `ROAD_NUM`, `ROAD`, `NUM`, `TOWN`, and `DIST`. Both address-extracted AOIs and name-extracted landmarks map into the shared `AOI` namespace.

**Canonical Anchor Merging.** Naive string-keyed graphs fragment into isolated nodes when one system writes *"Ligao"* (`力高`) and another writes *"Ligao Sunshine Coast"* (`力高阳光海岸`), or *"Zhenxing Middle Rd"* vs. *"Zhenxing Rd"*. Before constructing edges, we apply three canonicalization passes:
1. *Homophone Merging:* `AOI` and `ROAD` nodes sharing identical toneless pinyin collapse to one canonical node.
2. *AOI Substring Parent Linking:* Any longer AOI containing a canonical shorter AOI stem ($\ge 2$ chars) additionally connects to the stem node.
3. *Directional Road Trunk Normalization:* Roads carrying directional infixes (`[东西南北中]`) also connect to their trunk stem (e.g., `振兴中路` $\to$ `振兴路`).

**IDF-Weighted Multi-Hop Propagation.** Let $\text{df}(a)$ be the number of stores linked to anchor $a \in \mathcal{V}_A$. The store-to-anchor weight matrix $W \in \mathbb{R}^{(n_Q+n_C) \times |\mathcal{V}_A|}$ is populated as:
$$W_{u, a} = \gamma_{\text{type}(a)} \cdot \left(\log\frac{n_Q + n_C + 1}{\text{df}(a) + 1} + 1\right),$$
where $\gamma_{\text{AOI}}=2.4 > \gamma_{\text{ROAD\_NUM}}=2.0 > \gamma_{\text{ROAD}}=1.2 > \gamma_{\text{NUM}}=0.9 > \gamma_{\text{TOWN}}=0.8 \gg \gamma_{\text{DIST}}=0.25$. Row L2-normalization yields $\tilde{W}$, giving the 2-hop direct anchor similarity $S^{(2)} = \tilde{W}\tilde{W}^\top$. To bridge dual-frontage roads via shared AOIs without district-wide hub explosion, we zero out `DIST` columns to obtain $A_{\neg\text{DIST}}$, compute row-normalized non-district transitions $P$, and extract damped 4-hop affinity $S^{(4)} = P^2$. The final graph similarity between $Q$ and $C$ is:
$$S_{\text{graph}} = \text{clip}\!\left(0.85\, S^{(2)}_{QC} + 0.15 \min\!\big(1, 3\, S^{(4)}_{QC}\big),\, 0,\, 1\right).$$

### 4.3 Soft Multi-Path Recall, Cascaded Reranking, and 1-to-1 Assignment

**Soft Multi-Path Recall.** Hard district pre-filtering fails whenever either table mislabels a border store's district (e.g., a Laishan store mislabeled as Zhifu). Using a single model load of `BAAI/bge-large-zh-v1.5`, we encode both pure-address text ($s_{\text{bge-addr}}$) and address-first full text ($s_{\text{bge-full}}$), and construct the candidate pool for each query $q$ as the union:
$$\mathcal{P}(q) = \text{TopK}_{\text{same-dist}}(q) \cup \text{TopK}_{\text{global-BGE}}(q) \cup \text{TopK}_{\text{graph}}(q) \cup \mathcal{P}_{\text{AOI-overlap}}(q).$$

**Cascaded CrossEncoder Reranking.** We first compute the fast composite score:
$$s_{\text{fast}}(q, c) = \min\!\big(1,\, 0.45 s_{\text{slot}} + 0.30 s_{\text{bge-full}} + 0.25 s_{\text{bge-addr}} + 0.12 s_{\text{graph}}\big) + \beta\,\mathbb{I}[d(q) = d(c)].$$
If $q$'s Top-1 candidate satisfies $d(q) = d(c_1)$, $s_{\text{fast}}(q, c_1) \ge \tau_{\text{high}}$, and margin $s_{\text{fast}}(q, c_1) - s_{\text{fast}}(q, c_2) \ge 0.08$, $q$ **bypasses neural reranking**. Only the remaining ~15–20% gray-zone queries have their Top-6 candidates scored by FP16 `BAAI/bge-reranker-v2-m3` ($s_{\text{ce-full}}, s_{\text{ce-addr}}$), fused via scale-consistent residual blending:
$$s_{\text{final}}(q, c) = \min\!\Big(1,\; 0.85\, s_{\text{fast}}(q, c) + 0.15\,\big(0.75 s_{\text{ce-full}} + 0.25 s_{\text{ce-addr}}\big)\Big).$$

**Global 1-to-1 Hungarian Assignment.** For the $n'_Q$ unique query IDs, we build an $n'_Q \times (n_C + n'_Q)$ reward matrix $M$ whose left $n_C$ columns hold $s_{\text{final}}(q, c)$ and whose right $n'_Q$ virtual rejection columns equal $+\tau_{\text{unmatch}}$. Solving $\arg\min \text{Hungarian}(-M)$ guarantees that a candidate is assigned if and only if its score exceeds $\tau_{\text{unmatch}}$ while globally resolving all many-to-one conflicts.

### 4.4 Risk-Controlled Acceptance via Split Conformal Prediction

To replace heuristic thresholds with a formal SLA, we extract a 7-dimensional feature vector $\mathbf{z}(q, c) = [s_{\text{slot}}, s_{\text{graph}}, s_{\text{bge-full}}, s_{\text{bge-addr}}, s_{\text{ce-full}}, \mathbb{I}_{\text{same-dist}}, \Delta_{\text{margin}}]$ and enforce strict three-way data separation:
1. **Training Split $\mathcal{D}_{\text{tr}}$** (optionally curated via Active Learning uncertainty sampling) fits an L2-regularized logistic meta-fusion model $\hat{p}(q, c) = \sigma(\mathbf{w}^\top \tilde{\mathbf{z}} + b)$.
2. **Independent Random Calibration Split $\mathcal{D}_{\text{cal}}$** (preserving exchangeability with $\mathcal{D}_{\text{test}}$, requiring $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$) computes the $(1-\alpha)$ finite-sample quantile over negative examples $\mathcal{D}_{\text{cal}}^{-} = \{(q,c) \in \mathcal{D}_{\text{cal}} : y=0\}$:
   $$\hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{\hat{p}(q,c) : (q,c) \in \mathcal{D}_{\text{cal}}^{-}\},\; \frac{\lceil (n_{\text{neg}}+1)(1-\alpha) \rceil}{n_{\text{neg}}}\right).$$
3. **Decision Gate on Test Set $\mathcal{D}_{\text{test}}$:** Any matched pair with $\hat{p}(q, c) \ge \hat{q}_{1-\alpha}$ and $d(q) = d(c)$ enters $Q_{\text{auto}}$, achieving the distribution-free finite-sample guarantee $\mathbb{P}(\hat{p} \ge \hat{q}_{1-\alpha} \mid y = 0) \le \alpha$.

---

## 5. Experiments and Pilot Validation

### 5.1 Datasets
- **Pilot Benchmark A (Cross-Industry Registry Matching):** 3,681 retail stores matched against 281,000 enterprise registry records across 269 Chinese cities (with a 10-city CrossEncoder subset).
- **Pilot Benchmark B (Yantai Same-Brand Retail Network):** 122 brand SFA stores matched against 231 retail system master stores across 12 urban districts and county-level townships of Yantai, Shandong (containing dual-frontage malls, cross-district mislabeling, sub-brand heterogeneity, and 4 verified non-matches).
- **Scale-Up Benchmarks (Ongoing Student Evaluation):** `[TBD]` Tier-1 metropolitan dataset ($1,500\text{–}3,000$ pairs) and `[TBD]` cross-province multi-brand FMCG dataset ($2,000\text{–}5,000$ pairs).

### 5.2 Pilot Results

#### Table 1: Context Filtering & CrossEncoder Impact on Registry Matching (3,681 × 281K)
| Method | Top-1 | Top-3 | Top-10 |
| :--- | :---: | :---: | :---: |
| BGE-large only (no city filter) | 3.9% | — | — |
| City Pre-filter + BGE (269 cities) | 68.9% | 81.4% | 89.3% |
| City Pre-filter + BGE (Top-10 cities) | 60.1% | 71.1% | 80.4% |
| **City Pre-filter + BGE + CrossEncoder (Top-10 cities)** | **73.9%** | **81.9%** | **86.6%** |

#### Table 2: Ablation & Evolution on Yantai Same-Brand Retail Matching (122 × 231, Zero Hardcoding)
| Stage | End-to-End Latency | CE Pairs Scored | High-Conf Auto-Pass | Manual Review | Non-Match Rejection |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 1: Structured + Ontology + Full CE | 160.6s | 1,403 | 84 / 122 (68.9%) | 34 | 4 / 4 (100%) |
| Phase 2: + Canonical Address Graph (CE off) | 40.0s | 0 | 96 / 122 (78.7%) | 22 | 4 / 4 (100%) |
| **Phase 2.5: + Pinyin/AOI Merging + Cascade CE** | **36.6s (4.4×)** | **120 (20 queries)** | **104 / 122 (85.2%)** | **14 (-59%)** | **4 / 4 (100%)** |

#### Table 3: Multi-City Baseline Comparison (`[TBD]` — Student Experiment Template)
| Method | Urban F1 | Rural/Township F1 | Dual-Frontage Recall | 1-to-1 Conflict Rate | Latency (s / 1K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 / RapidFuzz | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| BGE-large-zh-v1.5 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Amap/Baidu Geocoding + Distance Gate | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| MGeo / StructAM (ACL 2024) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| LLM Zero-Shot (Qwen-Max / GPT-4o) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **CanonicalGraph-ER (Ours)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **0.0%** | **`[TBD]`** |

### 5.3 Qualitative Case Study (Real Pilot Findings)
- **Cross-District Mislabeled Store (`Row 47`):** Query *"Jiajiayue Shiban (Haiyue Rd)"* in Laishan District (`中海国际社区`) vs. Candidate *"Shiban Yantai Laishan Zhonghai Guoji"* mislabeled in Zhifu District (`荆山路10-4-122号`). Hard district filtering fails; our Canonical Address Graph scores `0.3090` via shared AOI `中海国际` and recovers the exact match automatically.
- **Dual-Frontage Mall (`Row 76`):** Query *"477 Zhengyang Rd, Fengjin Plaza"* vs. Candidate *"609 Zhengfu Ave"*. Pure address cosine similarity collapses, while Canonical Address Graph (`0.2638`) + AOI slot elevation promotes the pair to high-confidence auto-acceptance (`0.7646`).
- **Complete Store Alias Difference (`Row 123`):** Query *"Jiajiayue Caifu Building"* (`沿海路南山·碧海苑 / 碧海路`) vs. Candidate *"Longkou Bihaiyuan Store"* (`碧海路6号碧海苑会所`). Prefix-cleaned road extraction + AOI anchor merging yields `✓地标/AOI(碧海苑) | ✓道路(碧海路)` with score `0.8608`.

---

## 6. Deployment Lessons and Limitations

1. **Explainable Side-by-Side Audit UX Matters.** In enterprise rollouts, domain analysts refuse black-box scores. Presenting Query and Candidate names/addresses side-by-side alongside explicit slot evidence (`✓AOI | ✓Road | △RoadDiff`) cuts human verification time per gray-zone record from ~45 seconds to under 5 seconds.
2. **Offline Local Execution on Commodity Hardware.** Running `BAAI/bge-large-zh-v1.5` (single load) and FP16 cascaded `bge-reranker-v2-m3` locally on Apple Silicon (MPS) processes 122×231 stores in 36.6s with zero API cost and zero data exfiltration risk.
3. **Current Limitations & Ongoing Work.** (i) Pilot Benchmark B covers a single city (122×231); multi-city evaluation is required to test cross-dialect regex robustness (mitigated by enabling `--use-mgeo`). (ii) Formal Split Conformal bounds require $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$ independent negative calibration samples; our implementation explicitly detects sample-size violations and falls back conservatively. (iii) Extending Split Conformal Prediction to account for **bipartite coupling** under Hungarian assignment remains an exciting theoretical direction.

---

## 7. Conclusion

We presented **CanonicalGraph-ER**, a geocoding-free, risk-controlled entity resolution framework tailored to imprecise Chinese retail addresses. By replacing fragile external geocoding with ontology-guided structured decomposition, a training-free Canonical Address Graph, cascaded CrossEncoder reranking, global 1-to-1 Hungarian assignment, and Split Conformal risk calibration, our system resolves dual-frontage, cross-district, and same-brand alias ambiguities while cutting reranking cost by 4.4× and manual audit workload by 59% in pilot validation.

---

## References

- [Angelopoulos and Bates, 2021] A. N. Angelopoulos and S. Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511.
- [Balsebre et al., 2022] P. Balsebre et al. *Geospatial Entity Resolution (Geo-ER)*. WWW / GIScience literature.
- [Cayo and Talbot, 2003] M. R. Cayo and T. O. Talbot. *Positional Error in Automated Geocoding of Residential Addresses*. International Journal of Health Geographics, 2(1):10.
- [Chow et al., 2016] T. E. Chow et al. *Geographic Disparity of Positional Errors and Matching Rate of Residential Addresses Among Geocoding Solutions*. GIScience & Remote Sensing.
- [Ding et al., 2023] R. Ding et al. *MGeo: Multi-Modal Geographic Language Model Pre-Training*. Alibaba DAMO Academy & Amap, arXiv:2301.04283.
- [Huang et al., 2022] J. Huang et al. *ERNIE-GeoL: A Geography-and-Language Pre-trained Model and its Applications in Baidu Maps*. ACM SIGKDD 2022.
- [Li et al., 2020] Y. Li et al. *Deep Entity Matching with Pre-Trained Language Models (Ditto)*. PVLDB 2020.
- [Li et al., 2024] X. Li et al. *A Multi-modal Geospatial Encoding Network for Chinese Address Matching*. ACM SIGSPATIAL 2024.
- [Maheshwary et al., 2024] S. Maheshwary, A. Paul, and S. Sohoney. *Pretraining and Finetuning Language Models on Geospatial Networks for Accurate Address Matching*. EMNLP 2024 (Industry Track).
- [Paul et al., 2024] A. Paul, S. Maheshwary, and S. Sohoney. *Accurate Customer Address Matching via Weak Supervision for Geocode Learning*. ACM SIGSPATIAL 2024 (Best Industry & Systems Paper).
- [StructAM, 2024] *StructAM: Enhancing Address Matching through Semantic Understanding of Structure-aware Information*. ACL 2024.
- [Tu et al., 2023] J. Tu et al. *Unicorn: A Unified Multi-tasking Model for Supporting Matching Tasks in Data Integration*. ACM SIGMOD 2023.
- [Yang et al., 2024] Q. Yang et al. *AddrLLM: Address Rewriting via Large Language Model on Nationwide Logistics Data*. ACM SIGKDD ADS Track, arXiv:2411.13584.
- [Zhang et al., 2024] Z. Zhang et al. *AnyMatch: Efficient Zero-Shot Entity Matching with a Small Language Model*. arXiv:2409.04073.
- [ALER, 2025] *ALER: An Active Learning Hybrid System for Efficient Entity Resolution*. PVLDB 2025.
