# TopoER: Beyond Fragile Geocoding — Risk-Controlled Retail Entity Resolution for Imprecise Chinese Addresses via Canonical Spatial Topology Graphs

> **Draft Version:** v2.1 (Post-Technical-Review Rigor Alignment — Target: KDD Applied Data Science / PVLDB Industrial / ACM SIGSPATIAL Industry)
> **Transparency Note:** All pilot metrics on Benchmark A (3,681 × 281K) and Benchmark B (122 × 231, audited ground truth) are real measured results reproduced by this repository. Pairwise metrics on Benchmark B follow strict 1-to-1 pair evaluation (117/118 = 99.15% P / 99.15% R / 99.15% F1). Multi-city scale-up entries marked `[TBD]` correspond to the student evaluation protocol in `docs/paper_draft_pathA.md`.

---

## Abstract

Cross-system retail store and Point-of-Interest (POI) entity resolution (ER) is a foundational prerequisite for fast-moving consumer goods (FMCG) supply chains, omnichannel retail analytics, and enterprise world modeling. Existing geospatial ER pipelines predominantly rely on external geocoding APIs to project textual addresses into latitude–longitude coordinates for spatial blocking and distance-based matching. However, through a systematic audit of real-world Chinese retail networks spanning metropolitan districts and lower-tier counties/townships, we uncover three pervasive failure modes that severely undermine coordinate-centric pipelines: **(1) silent centroid fallback**, where imprecise township or road-only addresses collapse onto administrative centroids, causing both false spatial collisions and false rejections; **(2) dual-frontage commercial parcels**, where two enterprise systems record valid yet disjoint road names on opposite sides of the same mall or residential compound; and **(3) same-brand alias and sequence collisions**, where heterogeneous sub-brands and numbered branch names confound general-purpose text encoders.

To address these challenges without forcing noisy addresses into fragile single-point coordinates, we present **TopoER**, a geocoding-free, risk-controlled retail entity resolution framework that treats each address as an uncertain spatial observation $a \mapsto \Omega(a)$ across five decoupled layers: (i) ontology-guided structured decomposition of store names and Chinese addresses with toneless pinyin homophone tolerance; (ii) a **training-free, geographically scoped Canonical Address Graph** that unifies homophone, substring-contained AOI, and directional-road anchor variants via IDF-weighted 2-hop and damped 4-hop sparse propagation, optionally enriched with offline OSM spatial compatibility priors and Qualitative Spatial Reasoning (QSR); (iii) **cascaded CrossEncoder reranking** paired with **global 1-to-1 Hungarian assignment** (as one pluggable constrained-inference solver), accelerating neural reranking by **4.4×** while eliminating many-to-one collisions; and (iv) **Split Conformal Prediction** over an independent random calibration set with hard runtime validity gates to certify distribution-free finite-sample Type-I false positive rate bounds among non-matches ($\text{FPR} \le \alpha$). In real-world pilot validation on Chinese retail data (122 × 231; 118 true matches, 4 true non-matches), **TopoER** achieves **99.15% pairwise F1** (99.15% precision, 99.15% recall, 0/104 auto-accept errors), raises high-confidence auto-acceptance from 68.9% to **85.2%**, and reduces manual audit workload by **59%** in 36.6 seconds on commodity hardware.

---

## 1. Introduction

Enterprise decision intelligence in FMCG and retail—such as distribution coverage auditing, trade promotion verification, territory planning, and visit routing—depends on a canonical master view of physical retail outlets. In practice, however, the same physical store is independently maintained across disparate operational systems: a brand's Sales Force Automation (SFA) database, a retail chain's POS master table, and third-party map POI providers (e.g., Amap or Meituan). Resolving whether two noisy records refer to the same real-world store is a high-stakes **Geospatial Entity Resolution (Geo-ER)** problem, where false positives distort financial settlement and coverage KPIs far more severely than abstained records.

### 1.1 Why Coordinate-Centric Pipelines Fail in Chinese Retail

Standard Geo-ER pipelines follow a two-step paradigm: geocode textual addresses into $(lng, lat)$ coordinates via an external map API, then apply spatial radius blocking and distance-weighted matching [Balsebre et al., 2022]. While effective in well-structured urban street grids with clean doorplates, our empirical audit of operational Chinese retail datasets reveals that **uncalibrated geocoding actively degrades matching accuracy** across three ubiquitous failure modes *(illustrated in Figure 1)*:

1. **Silent Centroid Fallback (Township & Imprecise Addresses).** Lower-tier county and township retail accounts for a large share of Chinese FMCG volume, where master tables frequently record coarse addresses such as *"Daxindian Town Seat"* (`大辛店镇驻地`) or road-only strings (*"Nanguan Road"*). As documented in geocoding positional-error studies [Cayo and Talbot, 2003; Chow et al., 2016], commercial geocoders rarely fail explicitly; instead, they silently fall back to administrative centroids or street midpoints. Consequently, two *distinct* stores in the same town collapse to identical coordinates ($d = 0\text{m}$, inducing false positives), whereas two records of the *same* store—one with a precise compound address and one with a town-seat address—are separated by 2–5 km (inducing false rejections under distance gates).
2. **Dual-Frontage Commercial Parcels.** Large shopping malls and residential communities border multiple intersecting roads. One system records the east entrance (*"477 Zhengyang Rd, Fengjin Plaza"* / `正阳路477号丰金广场`), while another records the south street (*"609 Zhengfu Ave"* / `政府大街609号`). Both addresses are legally accurate, yet their road strings share zero lexical overlap and their interpolated coordinates diverge.
3. **Same-Brand Heterogeneity & Branch Sequence Collisions.** When matching two tables belonging to the *same* retail group, brand tokens lose discriminative power, while sub-brand prefixes vary arbitrarily (e.g., `家家悦`, `SPAR`, `世伴`, `宝宝悦`, `好惠星`). Worse, retail systems mix landmark-based names (*"Xiguan Store"*) with numbered branch names (*"Penglai Branch 3"*, *"Muping Shuidao"* vs. *"Muping Shuidao Branch 2"*), causing flat bi-encoders and unconstrained Top-1 matching to produce many-to-one collisions.

### 1.2 Position on Geocoding: When Coordinates Help vs. Hurt

We do **not** claim that geographic coordinates are universally harmful. When both tables contain manually verified GPS coordinates (or geocoding responses explicitly certified at the `Doorplate/POI` precision level, strictly filtering out `Town/District/Road` fallbacks), spatial distance can serve as a useful soft feature. Our core thesis is that **in real-world Chinese retail integration where imprecise addresses are prevalent, relying on external geocoding as a mandatory prerequisite is fragile and unnecessary**: mining latent spatial topology directly from text via a canonical anchor graph achieves high accuracy at zero API cost and avoids silent centroid-fallback poisoning.

### 1.3 Contributions

1. **Empirical Failure Taxonomy:** We systematically characterize three real-world failure modes in Chinese cross-system retail matching—silent centroid fallback, dual-frontage zero road overlap, and same-brand alias/sequence collision—and establish a stratified evaluation protocol (urban vs. rural; single- vs. dual-frontage).
2. **Training-Free Scoped Canonical Address Graph:** We introduce a lightweight, zero-training heterogeneous anchor graph with explicit geographic scope isolation `(ntype, scope, val)`, combining 3-part store-name decomposition, prefix-cleaned Chinese address element parsing, toneless pinyin homophone merging, AOI substring parent linking, and directional road trunk normalization. Its sparse IDF-weighted 2-hop and damped 4-hop propagation bridges dual-frontage and cross-district mislabeled records in ~0.2 seconds at city scale.
3. **Cascaded Reranking with Global 1-to-1 Assignment:** We pair soft multi-path recall with a scale-consistent cascaded CrossEncoder gate that bypasses neural reranking for ~80%+ unambiguous queries (**4.4× speedup**), followed by a Hungarian assignment formulation with virtual rejection columns that eliminates many-to-one collisions.
4. **Statistical Risk Control via Split Conformal Prediction:** We pair Active Learning meta-fusion with Split Conformal Prediction over an independent random calibration set, providing explicit finite-sample false-positive-rate guarantees ($\text{FPR} \le \alpha$) and surfacing sample-size validity checks ($n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$).

---

## 2. Related Work

### 2.1 Neural Entity Resolution and Active Learning
Deep learning transformed ER from heuristic string matching to pretrained language models such as Ditto [Li et al., 2020] and unified multi-task frameworks such as Unicorn [Tu et al., 2023]. Recent work targets cost-efficient zero-shot and active adaptation: AnyMatch [Zhang et al., 2024a] curates hard attribute-level pairs to fine-tune compact language models within 4.4% of GPT-4 F1 at 3,899× lower cost, while ALER [PVLDB, 2025] pairs frozen bi-encoder embeddings with chunked active learning to reduce labeling effort. Unlike general tabular ER, retail store matching exhibits strict **1-to-1 physical exclusivity** and **spatial hierarchy** that pairwise classifiers ignore.

### 2.2 Geospatial ER and Geocoding-Free Address Matching
Geospatial ER systems such as **Geo-ER** [Balsebre et al., WWW 2022] fuse textual attributes with GPS coordinates via neighborhood graph attention, assuming reliable coordinates. In Chinese LBS, **ERNIE-GeoL** [Huang et al., KDD 2022] and **MGeo** [Ding et al., 2023] inject proprietary GIS topology during pre-training, while recent spatial works study multi-modal Chinese address encoding [Li et al., SIGSPATIAL 2024] and cross-modal address–geocode alignment (*AddressBind*, SIGSPATIAL 2025).

Most closely related to our geocoding-free design are **StructAM** [Zhang et al., LREC-COLING 2024], which combines pretrained LMs with GraphSAGE over internal address hierarchy graphs, and **Amazon's Address Graph** [Paul et al., SIGSPATIAL 2024; Maheshwary et al., EMNLP 2024], which learns address representations over geospatial networks using massive historical delivery trajectories. However, both require supervised or weakly-supervised graph training data that is unavailable in **cold-start enterprise integration** (aligning two fresh ERP/SFA tables for a new retail partner). Our Canonical Address Graph operates strictly **training-free** with domain-adaptable YAML ontologies.

### 2.3 Uncertainty Quantification and Conformal Prediction
Prior studies warn that post-hoc LLM self-explanations in ER are not reliably calibrated [PVLDB, 2023]. Distribution-free uncertainty control via Split Conformal Prediction [Angelopoulos and Bates, 2021], covariate-shift-aware Weighted Conformal Prediction [Tibshirani et al., NeurIPS 2019], and conformal selection for FDR control [Jin and Candès, JMLR 2023] offer rigorous statistical guarantees, yet remain under-explored in end-to-end geospatial ER pipelines.

| Method | Geocoding-Free | Training-Free Cold-Start | Dual-Frontage Graph Bridge | Global 1-to-1 Constraint | Formal Risk Control |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Geo-ER [WWW 2022] | ✗ | ✗ | Partial (via GPS) | ✗ | ✗ |
| ERNIE-GeoL / MGeo [2022–23] | Partial | ✗ (GIS pretrain) | ✓ (internal map) | ✗ | ✗ |
| StructAM [LREC-COLING 2024] | ✓ | ✗ (trains GraphSAGE) | ✓ | ✗ | ✗ |
| Amazon Address Graph [2024] | ✓ | ✗ (delivery logs) | ✓ | ✗ | ✗ |
| ALER [PVLDB 2025] | ✓ | Partial (AL loop) | ✗ | ✗ | ✗ |
| **TopoER (Ours)** | **✓** | **✓** | **✓** | **✓** | **✓ (Split Conformal)** |

---

## 3. Problem Formulation

### Notation Summary
| Symbol | Meaning |
| :--- | :--- |
| $Q, C$ | Query store set ($|Q| = n_Q$) and deduplicated candidate master set ($|C| = n_C$) |
| $n'_Q$ | Number of unique entity IDs in $Q$ (exact duplicate query IDs share assignments) |
| $\mathcal{O}$ | External YAML domain ontology (sub-brands, district/road aliases, region prefixes) |
| $\mathcal{G} = (\mathcal{V}_S \cup \mathcal{V}_A, \mathcal{E})$ | Heterogeneous store-to-anchor bipartite graph ($\mathcal{V}_S = Q \cup C$) |
| $W \in \mathbb{R}^{(n_Q+n_C)\times |\mathcal{V}_A|}$ | IDF- and type-weighted sparse incidence matrix |
| $\pi: Q \to C \cup \{\varnothing\}$ | Partial 1-to-1 assignment with abstention/rejection ($\varnothing$) |
| $\alpha \in (0, 1)$ | Target false-positive risk level for Split Conformal auto-acceptance |

### Formal Objective
Given $Q$ and $C$, we seek a partial 1-to-1 assignment $\pi: Q \to C \cup \{\varnothing\}$ and a partition of matched queries into an **auto-accepted set** $Q_{\text{auto}}$ and a **human review set** $Q_{\text{rev}}$ satisfying:

1. **Global 1-to-1 Exclusivity:** For any two distinct unique query entities $q_i, q_j \in Q$, $\pi(q_i) = \pi(q_j) \implies \pi(q_i) = \varnothing$.
2. **Type-I False-Accept Risk Control (FPR):** For any true non-match pair $(q, c)$ ($y = 0$) drawn exchangeably with the calibration set $\mathcal{D}_{\text{cal}}$,
   $$\mathbb{P}\big((q, c) \text{ is auto-accepted} \mid y = 0\big) \le \alpha,$$
   while maximizing auto-acceptance coverage $|Q_{\text{auto}}| / |Q|$ and overall F1. *(Note: When direct False Discovery Rate control $\mathbb{E}[\text{FDP}] \le \alpha$ is required, our conformal $p$-values plug directly into the Benjamini–Hochberg conformal selection procedure of Jin and Candès [2023].)*

---

## 4. Methodology

*(System overview illustrated in Figure 2; complete end-to-end procedure summarized in Algorithm 1.)*

### 4.1 Ontology-Guided Structured Decomposition

We externalize domain knowledge into a lightweight YAML ontology $\mathcal{O}$ specifying sub-brand noise tokens, administrative renamings (e.g., `蓬莱市` $\to$ `蓬莱区`), road/typo aliases, and regional prefixes.

**Three-Part Store Name Parsing.** Each store name is normalized (full-width characters and Chinese branch numerals `一店..十店` $\to$ `1店..10店`) and decomposed into `(subbrand, branch_loc, branch_seq)`. Crucially, we enforce **bare district-sequence binding**: if stripping `branch_seq` leaves only a bare district name (e.g., `蓬莱3店` $\to$ `蓬莱` + `3`), we keep the atomic token `蓬莱3` as `branch_loc` so it never spuriously matches unrelated stores in `蓬莱`.

**Prefix-Cleaned Chinese Address Parsing & Homophone Tolerance.** Relative directional noise (*“140m NW of”*, *“opposite to”*) and administrative/scenic prefixes before road names are stripped prior to extraction into `{town, roads, house_nums, aois}` (supporting optional `MGeo GeoETA` with deterministic rule fallback). Slot overlap between lists $L_a, L_b$ checks exact match ($1.0$), toneless pinyin homophone equivalence via `pypinyin` ($0.95$, resolving `马各庄` $\equiv$ `马格庄` without manual dictionaries), substring containment ($0.85$), and sequence similarity ($\ge 0.72$).

**AOI-Prioritized Slot Scoring.** To prevent penalizing dual-frontage parcels whose road names diverge despite identical AOIs, we compute:
$$s_{\text{base}} = 0.45 s_{\text{AOI}} + 0.25 s_{\text{road}} + 0.15 s_{\text{num}} + 0.10 \mathbb{I}_{\text{town}} + 0.05 \mathbb{I}_{\text{seq}},$$
$$s_{\text{slot}}(q, c) = \begin{cases} \min(1, \max(s_{\text{base}}, 0.70 + 0.20 s_{\text{road}} + 0.10 s_{\text{num}})), & \text{if } s_{\text{AOI}} \ge 0.85, \\ \min(1, \max(s_{\text{base}}, 0.78 + 0.15 s_{\text{AOI}})), & \text{if } s_{\text{road}} \ge 0.85 \land s_{\text{num}} \ge 0.85, \\ s_{\text{base}}, & \text{otherwise.} \end{cases}$$

### 4.2 Training-Free Geographically Scoped Canonical Address Graph

We model each address record as an uncertain spatial observation $a \mapsto \Omega(a)$ rather than a forced point coordinate $(x, y)$, and construct a sparse bipartite graph $\mathcal{G} = (\mathcal{V}_S \cup \mathcal{V}_A, \mathcal{E})$ linking all stores $\mathcal{V}_S = Q \cup C$ to six anchor types scoped by geographic region `(ntype, scope, val)`: `AOI`, `ROAD_NUM`, `ROAD`, `NUM`, `TOWN`, and `DIST`. Scoping ensures that homonymous roads or AOIs in different cities (e.g., `上海市::人民路` vs. `烟台市::人民路`) never collide, while intra-city district mislabeling can still be bridged within a shared city scope. Both address AOIs and name landmarks enter the shared scoped `AOI` namespace.

**Canonical Anchor Merging.** Before populating $W$, we resolve lexical fragmentation within each geographic scope:
1. *Homophone Merging:* `AOI` and `ROAD` nodes with identical toneless pinyin in the same scope collapse to a single canonical node.
2. *AOI Substring Parent Linking:* Any longer AOI (e.g., `力高阳光海岸`) containing a canonical shorter AOI stem ($\ge 2$ chars, e.g., `力高`) in the same scope additionally links to the stem node.
3. *Directional Road Trunk Normalization:* Directional road variants (e.g., `振兴中路`) also link to their trunk stem (`振兴路`) in the same scope.

**IDF-Weighted 2-Hop and Damped 4-Hop Propagation.** Let $N = n_Q + n_C$ and $\text{df}(a)$ be the degree of anchor $a \in \mathcal{V}_A$. The sparse incidence matrix $W \in \mathbb{R}^{N \times |\mathcal{V}_A|}$ has entries:
$$W_{u, a} = \gamma_{\text{type}(a)} \cdot \left(\log\frac{N + 1}{\text{df}(a) + 1} + 1\right),$$
with $(\gamma_{\text{AOI}}, \gamma_{\text{ROAD\_NUM}}, \gamma_{\text{ROAD}}, \gamma_{\text{NUM}}, \gamma_{\text{TOWN}}, \gamma_{\text{DIST}}) = (2.4, 2.0, 1.2, 0.9, 0.8, 0.25)$.
1. **2-Hop Direct Anchor Similarity:** Row L2-normalizing $W$ to $\tilde{W} = D_r^{-1/2} W$ yields $S^{(2)} = \tilde{W}\tilde{W}^\top \in [0, 1]^{N \times N}$.
2. **Damped 4-Hop Non-District Bridge:** To bridge dual-frontage roads via co-occurring AOIs without district-wide hub diffusion while **preserving** the IDF and node-type weights (which column normalization would cancel), we mask out `DIST` columns on the row-normalized matrix $\tilde{W}$ via $A_{\neg\text{DIST}} = \tilde{W} M_{\neg\text{DIST}}$, compute zero-diagonal co-occurrence $S_{\neg\text{DIST}} = A_{\neg\text{DIST}} A_{\neg\text{DIST}}^\top - \text{diag}(A_{\neg\text{DIST}} A_{\neg\text{DIST}}^\top)$, row-normalize $S_{\neg\text{DIST}}$ into transition matrix $P$, and compute $S^{(4)} = P^2$.
3. **Blended Graph Similarity:** Extracting the $Q \times C$ block gives:
   $$S_{\text{graph}} = \text{clip}\!\left(0.85\, S^{(2)}_{QC} + 0.15 \min\!\big(1, 3\, S^{(4)}_{QC}\big),\, 0,\, 1\right).$$

**Complexity & Scalability.** Constructing $W$ takes $O(\text{nnz}(W)) = O(N)$ time since each store connects to 4–10 anchors. Both $S^{(2)}_{QC}$ and $S^{(4)}_{QC}$ are maintained strictly as sparse SciPy CSR matrices (`self.S2_qc`, `self.S4_qc`, `self.sim_csr`) without materializing dense $n_Q \times n_C$ arrays, and OSM topology enrichment queries scoped inverted indices (`(scope, road) -> [c_idx]`, `(scope, aoi) -> [c_idx]`) rather than an all-pairs scan.

**Optional Offline OSM Spatial World Model (v2.0) & Qualitative Spatial Reasoning (QSR).** To supply **spatial compatibility evidence** (not identity equivalence) for dual-frontage and relative-direction descriptions (*"opposite to X"*, *"200m east of Y"*) without external geocoding, `build_osm_topology.py` (v2.0, ODbL 1.0) preserves real OSM object IDs (`node:<id>`, `way:<id>`), polygon footprints for closed AOI ways, and multi-instance homonymous landmarks (deduplicating only within 150m rather than collapsing city-wide by name). It extracts three pure-topological edge sets: (1) exact `Road`$\leftrightarrow$`Road` junctions sharing an OSM node, hub-damped by $1/\sqrt{\deg(r_1)\deg(r_2)}$; (2) **Street-Block Hyperedges** (`road_same_block`, inspired by *HGI* [Li et al., KDD 2023] and *HygMap* [IJCAI]) via `shapely.ops.polygonize` over closed urban blocks ($0.005\text{–}1.0\text{ km}^2$); and (3) **Directed Relative-Direction Edges** (`aoi_dir_edges`, 8-wind bearing + distance bucket + OSM entity IDs between nearby AOIs $<300\text{m}$), paired with a Qualitative Spatial Ontology (`OPPOSITE`, `CARDINAL`, `ADJACENT`). On Yantai OSM (`scope=烟台市`), v2.0 preserves **15,091 distinct AOI entities** across **759 homonymous landmark groups**, 3,045 roads, 100,785 valid blocks, and **74,436** topological prior edges.

### 4.3 Soft Multi-Path Recall, Cascaded Reranking, and 1-to-1 Assignment

Using a single model load of `BAAI/bge-large-zh-v1.5`, we compute pure-address cosine similarity ($s_{\text{bge-addr}}$) and address-first full similarity ($s_{\text{bge-full}}$). To prevent hard district-filter misses, each query's candidate pool is the union:
$$\mathcal{P}(q) = \text{TopK}_{\text{same-dist}}(q) \cup \text{TopK}_{\text{global-BGE}}(q) \cup \text{TopK}_{\text{graph}}(q) \cup \mathcal{P}_{\text{AOI-overlap}}(q).$$

We compute a fast zero-shot composite score:
$$s_{\text{fast}}(q, c) = \min\!\big(1,\, 0.45 s_{\text{slot}} + 0.30 s_{\text{bge-full}} + 0.25 s_{\text{bge-addr}} + 0.12 s_{\text{graph}}\big) + \beta\,\mathbb{I}[d(q) = d(c)].$$
In **cascade mode**, if $q$'s Top-1 candidate satisfies $d(q) = d(c_1)$, $s_{\text{fast}}(q, c_1) \ge \tau_{\text{high}}$, and margin $s_{\text{fast}}(q, c_1) - s_{\text{fast}}(q, c_2) \ge 0.08$, $q$ bypasses neural reranking. Only gray-zone queries have their Top-6 candidates scored by FP16 `BAAI/bge-reranker-v2-m3` via scale-consistent residual blending:
$$s_{\text{final}}(q, c) = \min\!\Big(1,\; 0.85\, s_{\text{fast}}(q, c) + 0.15\,\big(0.75 s_{\text{ce-full}} + 0.25 s_{\text{ce-addr}}\big)\Big).$$

Finally, for the $n'_Q$ unique query IDs, we construct an $n'_Q \times (n_C + n'_Q)$ matrix $M$ with $s_{\text{final}}(q, c)$ in the left $n_C$ columns and $+\tau_{\text{unmatch}}$ in the right $n'_Q$ virtual rejection columns, solving $\arg\min \text{Hungarian}(-M)$ in $O(n'^3_Q)$ (negligible for city/regional partitions) to obtain a globally conflict-free 1-to-1 assignment.

```text
Algorithm 1: TopoER End-to-End Pipeline
Input:  Query table Q, Candidate table C, YAML ontology O, risk level alpha (optional)
Output: 1-to-1 assignment pi, Auto-accepted set Q_auto, Review set Q_rev, Slot evidence E
1:  Deduplicate C by canonical ID; identify exact duplicate IDs in Q (unique count n'_Q)
2:  Parse all records in Q ∪ C via 3-part store-name & Chinese address parser with O
3:  Encode pure-address and address-first full texts via single-load BGE -> S_addr, S_full
4:  Build Canonical Address Graph G (homophone + AOI substring + road stem merge) -> S_graph
5:  For each q in Q:
6:      Build soft union candidate pool P(q) = SameDist ∪ GlobalBGE ∪ GraphTopK ∪ AOIOverlap
7:      Compute slot score s_slot(q,c), evidence E(q,c), and fast score s_fast(q,c)
8:      If cascade gate passes (same_dist & top1 >= tau_high & margin >= 0.08):
9:          s_final(q,c) <- s_fast(q,c)
10:     Else:
11:         Score Top-6 of P(q) with FP16 CrossEncoder -> residual blend into s_final(q,c)
12: Solve Hungarian(-M) with virtual rejection columns (+tau_unmatch) -> 1-to-1 assignment pi
13: If Conformal Calibrator available (calibrated on independent D_cal):
14:     Partition matched queries into Q_auto (p_cal >= q_hat_{1-alpha}) and Q_rev
15: Export side-by-side 4-sheet audit workbook with interpretable evidence E
```

### 4.4 Risk-Controlled Acceptance via Split Conformal Prediction

The heuristic weights in Section 4.3 serve only for **zero-shot cold start**. When labeled data becomes available, we extract the 7-dimensional feature vector $\mathbf{z}(q, c) = [s_{\text{slot}}, s_{\text{graph}}, s_{\text{bge-full}}, s_{\text{bge-addr}}, s_{\text{ce-full}}, \mathbb{I}_{\text{same-dist}}, \Delta_{\text{margin}}]$ and enforce strict three-way statistical separation:

1. **Meta-Fusion Training Set $\mathcal{D}_{\text{tr}}$:** Optionally selected via ALER-style uncertainty sampling to fit an L2-regularized logistic classifier $\hat{p}(q, c) = \sigma(\mathbf{w}^\top \tilde{\mathbf{z}} + b)$, automatically replacing manual weights.
2. **Independent Random Calibration Set $\mathcal{D}_{\text{cal}}$:** Drawn **independently and randomly** from the target distribution (never reusing actively sampled gray-zone pairs directly, which would violate exchangeability unless Weighted Conformal Prediction [Tibshirani et al., 2019] is applied). Requiring $n_{\text{neg}} = |\mathcal{D}_{\text{cal}}^{-}| \ge \lceil 1/\alpha \rceil - 1$, we compute:
   $$\hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{\hat{p}(q,c) : (q,c) \in \mathcal{D}_{\text{cal}}^{-}\},\; \frac{\lceil (n_{\text{neg}}+1)(1-\alpha) \rceil}{n_{\text{neg}}}\right).$$
3. **Theorem (Finite-Sample Type-I FPR Bound & Hard Runtime Gate).** *If test non-match pairs are exchangeable with $\mathcal{D}_{\text{cal}}^{-}$, the deployed scorer $\hat{p}$ is identical to the frozen model evaluated on $\mathcal{D}_{\text{cal}}^{-}$ (strictly trained on disjoint $\mathcal{D}_{\text{tr}}$), and $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$, then accepting pairs with strict inequality $\hat{p}(q,c) > \hat{q}_{1-\alpha}$ (unrounded, tie-safe) satisfies $\mathbb{P}(\hat{p}(q,c) > \hat{q}_{1-\alpha} \mid y = 0) \le \alpha$.* Our runtime gate (`validate_calibrator`) enforces all preconditions strictly: if $n_{\text{neg}} < \lceil 1/\alpha \rceil - 1$, thresholds are inverted, or $\mathcal{D}_{\text{cal}}$ is not an independent random split, the system **disables Conformal SLA mode** rather than silently substituting a heuristic fallback threshold. Furthermore, we explicitly distinguish **Type-I FPR** ($\text{FP}/(\text{FP}+\text{TN})$) from **False Discovery Rate / Proportion** ($\text{FDP} = \text{FP}/(\text{TP}+\text{FP})$); extending selective conformal FDR control [Jin and Candès, JMLR 2023] to globally coupled bipartite assignments remains an open research direction.

---

## 5. Experiments and Pilot Validation

### 5.1 Datasets
- **Pilot Benchmark A (Cross-Industry Registry Matching):** 3,681 retail stores matched against 281,000 enterprise registry records across 269 Chinese cities (with a 10-city CrossEncoder subset). This benchmark establishes the baseline value of geographic context filtering and neural reranking.
- **Pilot Benchmark B (Yantai Same-Brand Retail Network):** 122 brand SFA stores matched against 231 retail system master stores across 12 urban districts and county-level townships of Yantai, Shandong, with **100% full manual audit ground truth** (118 true matches, 4 true non-matches, including dual-frontage malls, cross-district mislabeling, and sub-brand heterogeneity).
- **Scale-Up Benchmarks (Ongoing Student Evaluation):** `[TBD]` Tier-1 metropolitan dataset ($1,500\text{–}3,000$ pairs) and `[TBD]` cross-province multi-brand FMCG dataset ($2,000\text{–}5,000$ pairs) with stratified tags (`is_rural`, `is_dual_frontage`, `is_cross_district_err`, `is_seq_store`).

### 5.2 Pilot Results

#### Table 1: Context Filtering & CrossEncoder Impact on Registry Matching (3,681 × 281K)
| Method | Top-1 | Top-3 | Top-10 |
| :--- | :---: | :---: | :---: |
| BGE-large only (no city filter) | 3.9% | — | — |
| City Pre-filter + BGE (269 cities) | 68.9% | 81.4% | 89.3% |
| City Pre-filter + BGE (Top-10 cities) | 60.1% | 71.1% | 80.4% |
| **City Pre-filter + BGE + CrossEncoder (Top-10 cities)** | **73.9%** | **81.9%** | **86.6%** |

While Benchmark A confirms that city pre-filtering and CrossEncoder reranking yield +13.9pp Top-1 gains on cross-industry registry matching, same-brand multi-system retail matching (Benchmark B) exposes the harder dual-frontage, cross-district, and sequence-collision failure modes addressed by **TopoER**.

#### Table 2: Evolution & Audited Accuracy on Yantai Same-Brand Retail Matching (122 × 231, Zero Hardcoding)
| Pipeline Stage | Latency | CE Pairs | High-Conf Auto-Pass | Review Queue | Audited P / R / F1 | Auto-Accept Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1: Structured + Ontology + Full CE | 160.6s | 1,403 | 84 / 122 (68.9%) | 34 | — | — |
| Phase 2: + Canonical Address Graph (CE off) | 40.0s | 0 | 96 / 122 (78.7%) | 22 | — | — |
| **Phase 2.5: + Pinyin/AOI Merge + Cascade CE** | **36.6s (4.4×)** | **120 (20 queries)** | **104 / 122 (85.2%)** | **14 (-59%)** | **99.15% / 99.15% / 99.15%** | **0.00% (0 / 104)** |

*Note on pairwise metric accounting and statistical power:* Among 118 true matches, **TopoER** matches 117 accurately and disagrees on 1 record (`Row 74`, where SFA name `渔港路店` conflicts with Amap POI name `龙口三店` at `振兴中路26号`). Under strict pairwise evaluation, both Precision and Recall are $117/118 = 99.15\%$ ($\text{F1} = 99.15\%$). Crucially, `Row 74` is routed to `Gray-Zone Review` rather than auto-accepted, yielding **0 / 104 (0.00%)** observed auto-accept errors (one-sided 95% exact binomial upper bound $= 2.84\%$; certifying $<2\%$ error at 95% confidence under zero observed errors requires $n \ge 149$ independent auto-accepted samples).

#### Table 2b: Unified-Ground-Truth Single-Module Ablation on Yantai Pilot (`scripts/run_ablation.py`, 122 × 231, CE Off)
| Ablation Arm | Precision | Recall | F1 | Non-Dup Collisions | Heuristic Auto-Accept | Auto-Accept Err | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| E0: Lexical SequenceMatcher (N:1) | 90.48% | 48.31% | 62.98% | 4 | 30 / 122 | 0 | Fails on address rewrites & aliases |
| E1: Dual-Channel BGE Only (N:1) | 71.19% | 71.19% | 71.19% | 24 | 43 / 122 | 1 | Severe same-brand collisions & 1 auto-error |
| E2: BGE + Structured Slot (N:1) | 97.48% | 98.31% | 97.89% | 2 | 93 / 122 | 0 | **+26.70 pp F1**, eliminates auto-accept error |
| E3: E2 + AddressGraph (no OSM, N:1) | 97.48% | 98.31% | 97.89% | 2 | 104 / 122 | 0 | **+11 zero-error auto-accepts (+9.0 pp)** without CE |
| E4: E3 + OSM/QSR v2.0 (N:1) | 97.48% | 98.31% | 97.89% | 2 | 105 / 122 | 0 | **0 broken rows**; +1 zero-error auto-accept |
| **E5: Full TopoER (1:1 Hungarian)** | **99.15%** | **99.15%** | **99.15%** | **0** | **105 / 122** | **0** | **+1.26 pp F1**, 0 non-dup collisions, 86.1% coverage |
| LOO (-Graph & -OSM, 1:1) | 99.15% | 99.15% | 99.15% | 0 | 93 / 122 | 0 | Removing spatial graph drops coverage by -9.8 pp |
| LOO (-OSM only, 1:1) | 99.15% | 99.15% | 99.15% | 0 | 104 / 122 | 0 | OSM adds +1 coverage here; F1 gain needs harder cities |

*Note:* Every arm in Table 2b is evaluated on the **identical unified audited ground truth** (118 true matches including the Row 74 conflict + 4 true non-matches) with CrossEncoder disabled. This cleanly separates **Ground Truth Accuracy** (`P/R/F1`) from **Selective Risk** (`Heuristic Auto-Accept` & `Auto-Accept Err`, labeled `HEURISTIC_ACCEPT` — not `CERTIFIED_ACCEPT` — in the absence of an independent calibration split). Notably, spatial topology (AddressGraph + OSM/QSR) raises zero-error auto-acceptance from 93 to 105 (+12 stores, reducing non-auto-accepted records from 29 to 17, i.e., **-41.4%** without any neural reranking), pointing directly to TopoER's unified cost-risk research formulation:
$$\min_{\pi, \theta} \; C_{\text{model}} + C_{\text{review}} + C_{\text{error}} \quad \text{s.t.} \quad R_{\text{selective}} \le \alpha,\; \pi \in \mathcal{F},$$
where structured spatial knowledge substitutes for expensive neural inference and manual review while respecting operational cardinality constraints $\mathcal{F}$.

#### Table 3: Multi-City Baseline Comparison (`[TBD]` — Student Evaluation Template)
| Method | Urban F1 | Rural/Township F1 | Dual-Frontage Recall | 1-to-1 Conflict Rate | Latency (s / 1K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 / RapidFuzz | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| BGE-large-zh-v1.5 | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Amap/Baidu Geocoding + Distance Gate | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| MGeo / StructAM [LREC-COLING 2024] | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| LLM Zero-Shot (Qwen-Max / GPT-4o) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **TopoER (Ours)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **0.0%** | **`[TBD]`** |

### 5.3 Qualitative Case Study
- **Cross-District Mislabeled Store (`Row 47`):** Query *"Jiajiayue Shiban (Haiyue Rd)"* in Laishan District (`中海国际社区`) vs. Candidate *"Shiban Yantai Laishan Zhonghai Guoji"* mislabeled as Zhifu District (`荆山路10-4-122号`). Hard district filtering fails; our Canonical Address Graph scores `0.3090` via shared AOI `中海国际` and recovers the exact match.
- **Dual-Frontage Mall (`Row 76`):** Query *"477 Zhengyang Rd, Fengjin Plaza"* vs. Candidate *"609 Zhengfu Ave"*. Pure road cosine similarity collapses, while Canonical Address Graph (`0.2638`) + AOI slot elevation promotes the pair to high-confidence auto-acceptance (`0.7646`).
- **Complete Alias Divergence (`Row 123`):** Query *"Jiajiayue Caifu Building"* (`沿海路南山·碧海苑 / 碧海路`) vs. Candidate *"Longkou Bihaiyuan Store"* (`碧海路6号碧海苑会所`). Prefix-cleaned road extraction + AOI anchor merging yields `✓AOI(碧海苑) | ✓Road(碧海路)` with score `0.8608`.

---

## 6. Deployment Lessons and Limitations

1. **Explainable Side-by-Side Audit UX.** Domain analysts reject black-box scores. Presenting Query and Candidate names/addresses side-by-side alongside explicit slot evidence (`✓AOI | ✓Road | △RoadDiff`) cuts human audit time per gray-zone record from ~45s to <5s.
2. **Offline Local Execution.** Running single-load `bge-large-zh-v1.5` and FP16 cascaded `bge-reranker-v2-m3` locally on Apple Silicon (MPS) finishes 122×231 matching in 36.6s with zero API cost and zero data exfiltration risk.
3. **Limitations & Future Work.** (i) Pilot Benchmark B covers one city (122×231); multi-city evaluation with `--use-mgeo` is needed to verify cross-dialect robustness. (ii) Formal Split Conformal guarantees require $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$ independent negative calibration samples; extending Conformal Prediction to account for **bipartite coupling** under Hungarian assignment is a promising theoretical extension.

---

## 7. Conclusion

We presented **TopoER**, a geocoding-free, risk-controlled entity resolution framework for imprecise Chinese retail addresses. By modeling addresses as uncertain spatial observations via ontology-guided structured decomposition, a training-free geographically scoped Canonical Address Graph, cascaded CrossEncoder reranking, global 1-to-1 Hungarian assignment, and hard-gated Split Conformal risk calibration, our system achieves 99.15% pairwise F1 and 0/104 auto-accept errors in pilot validation while cutting reranking cost by 4.4× and manual review workload by 59%.

---

## References

- [Angelopoulos and Bates, 2021] A. N. Angelopoulos and S. Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511, 2021.
- [Balsebre et al., 2022] P. Balsebre, D. Yao, G. Cong, and Z. Hai. *Geospatial Entity Resolution*. In Proceedings of the ACM Web Conference (WWW), 2022.
- [Cayo and Talbot, 2003] M. R. Cayo and T. O. Talbot. *Positional Error in Automated Geocoding of Residential Addresses*. International Journal of Health Geographics, 2(1):10, 2003.
- [Chow et al., 2016] T. E. Chow et al. *Geographic Disparity of Positional Errors and Matching Rate of Residential Addresses Among Geocoding Solutions*. GIScience & Remote Sensing, 2016.
- [Ding et al., 2023] R. Ding, B. Chen, P. Xie, F. Huang, X. Li, Q. Zhang, and Y. Xu. *MGeo: Multi-Modal Geographic Language Model Pre-Training*. arXiv:2301.04283, 2023.
- [Huang et al., 2022] J. Huang et al. *ERNIE-GeoL: A Geography-and-Language Pre-trained Model and its Applications in Baidu Maps*. In ACM SIGKDD, 2022.
- [Jin and Candès, 2023] Y. Jin and E. J. Candès. *Selection by Prediction with Conformal p-values*. Journal of Machine Learning Research (JMLR), 2023.
- [Li et al., 2020] Y. Li, J. Li, Y. Suhara, A. Doan, and W.-C. Tan. *Deep Entity Matching with Pre-Trained Language Models (Ditto)*. PVLDB, 2020.
- [Li et al., 2024] X. Li et al. *A Multi-modal Geospatial Encoding Network for Chinese Address Matching*. In ACM SIGSPATIAL, 2024.
- [Maheshwary et al., 2024] S. Maheshwary, A. Paul, and S. Sohoney. *Pretraining and Finetuning Language Models on Geospatial Networks for Accurate Address Matching*. In EMNLP (Industry Track), 2024.
- [Paul et al., 2024] A. Paul, S. Maheshwary, and S. Sohoney. *Accurate Customer Address Matching via Weak Supervision for Geocode Learning*. In ACM SIGSPATIAL (Best Industry & Systems Paper), 2024.
- [Tibshirani et al., 2019] R. J. Tibshirani, R. F. Barber, E. Candès, and A. Ramdas. *Conformal Prediction Under Covariate Shift*. In NeurIPS, 2019.
- [Tu et al., 2023] J. Tu, J. Fan, N. Tang, P. Wang, G. Li, X. Du, X. Jia, and S. Gao. *Unicorn: A Unified Multi-tasking Model for Supporting Matching Tasks in Data Integration*. In ACM SIGMOD, 2023.
- [Yang et al., 2024] Q. Yang, Z. Hong, D. Cao, H. Wang, Z. Xie, T. He, Y. Liu, Y. Yang, and D. Zhang. *AddrLLM: Address Rewriting via Large Language Model on Nationwide Logistics Data*. In ACM SIGKDD (ADS Track), arXiv:2411.13584, 2024.
- [Zhang et al., 2024a] Z. Zhang, P. Groth, I. Calixto, and S. Schelter. *AnyMatch: Efficient Zero-Shot Entity Matching with a Small Language Model*. arXiv:2409.04073, 2024.
- [Zhang et al., 2024b] Z. Zhang, P. Balsebre, S. Luo, Z. Hai, and J. Huang. *StructAM: Enhancing Address Matching through Semantic Understanding of Structure-aware Information*. In LREC-COLING, 2024.
- [ALER, 2025] *ALER: An Active Learning Hybrid System for Efficient Entity Resolution*. PVLDB, 2025.
