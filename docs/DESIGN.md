# TopoER — 架构设计文档 (DESIGN.md)

> **状态**：已定稿（v2.5 · Geocoding-Free Structured ER）
> **适用范围**：多源企业/零售门店实体对齐（品牌商 SFA、零售主数据、高德/美团 POI、工商注册库）

---

## 1. 设计哲学与核心取舍

### 1.1 为什么“同品牌跨系统门店匹配”必须以物理空间结构为锚点？
当两张表都属于同一零售集团（如家家悦、永辉、太古）时，品牌词失去区分度，且不同系统对分店命名高度异构（如 `财富大厦店` vs `龙口碧海苑店`、`西关店` vs `蓬莱3店`、`海越路店` vs `世伴烟台莱山区中海国际`）。真正稳定的唯一锚点是**物理地址与空间地标（AOI）**。

### 1.2 为什么坚持 Geocoding-Free（不推荐对模糊地址强行做地理编码）？
基于学术界实证（*Cayo & Talbot, IJHG*; *Chow et al., GIScience*; *Amazon SIGSPATIAL/EMNLP 2024*）与真实零售数据审计，对不精确地址（如“大辛店镇驻地”、“南关路”、“电厂东路”）调用外部地理编码 API 会触发三大系统性失真：
1. **静默质心退化（Silent Centroid Fallback）**：无法定位门牌时静默返回镇政府质心或道路中点，导致同镇不同店距离 0m（假阳性），同店一边精确小区一边镇驻地距离 3km（假阴性）。
2. **商业体“双面临街”（Dual-Frontage）**：同一商场/小区四面临街，两侧各写一条合法道路名，纯道路字符串与道路坐标均可能出现明显偏移。
3. **城乡精度剪刀差 + API 成本/限流**：下沉市场县域乡镇底图更新慢，插值漂移严重。

因此，本引擎采用 **Geocoding-Free 规范地址图 + 语义双塔 + 级联精排 + 共形风险控制** 作为核心架构。

---

## 2. 系统架构（5 阶段流水线）

```text
Raw Tables (Query Q, Candidate C) + YAML Domain Ontology (configs/ontology_*.yaml)
        │
        ▼
[Stage 1] Structured Decomposition (scripts/parse_entity.py)
  ├─ 3-Part Store Name Parser (Meituan-style): Subbrand + Landmark + Sequence
  │    └─ Bare district+seq binding (e.g. 蓬莱3店 -> '蓬莱3') prevents false intra-district hits
  └─ Hierarchical Chinese Address Parser (MGeo GeoETA optional + rule fallback)
       └─ {District, Town, Road (prefix-cleaned), HouseNum, AOI} + pypinyin homophone tolerance
        │
        ▼
[Stage 2] Dual-Channel BGE Encoding & Canonical Address Graph (scripts/address_graph.py)
  ├─ BGE-large-zh-v1.5: pure-address embeddings + address-first full embeddings (single model load)
  └─ Canonical Address Graph (training-free, ~0.2s):
       ├─ Node canonicalization: homophone merge + AOI substring parent linking + road trunk stem
       └─ IDF * NodeTypeWeight sparse propagation: 0.85 * S^(2) + 0.15 * S^(4) (DIST masked)
        │
        ▼
[Stage 3] Soft Pre-filter Multi-Path Recall & Fast Fusion
  └─ Pool(q) = SameDist-TopK ∪ Global-BGE-TopK ∪ Graph-TopK ∪ Global-AOI-Overlap
        │
        ▼
[Stage 4] Cascaded CrossEncoder Reranking & Hungarian 1-to-1 Assignment (scripts/match_structured.py)
  ├─ Fast Gate: ~80%+ unambiguous high-confidence queries bypass CrossEncoder
  ├─ Gray-Zone Residual Rerank: Top-6 candidates scored by FP16 bge-reranker-v2-m3 (~4x faster)
  └─ Hungarian Assignment with positive dummy reject columns (preserves exact duplicate Query IDs)
        │
        ▼
[Stage 5] Risk-Controlled Acceptance & Side-by-Side Audit Export (scripts/calibrate_fusion.py)
  ├─ Active Learning queue export (uncertainty + margin sampling)
  ├─ Split Conformal Prediction threshold (Type-I FPR <= alpha on strictly independent random calibration split, hard-gated)
  └─ 4-Sheet Side-by-Side Excel (Overview / Side-by-Side Detail / Review Queue / Reverse Coverage)
```

---

## 3. 核心模块说明

| 模块文件 | 职责 | 关键设计点 |
| :--- | :--- | :--- |
| `configs/ontology_*.yaml` | 领域本体配置 | 外置子品牌同义、区划更名、道路别名、错字与权重，零代码迁移 |
| `scripts/build_osm_topology.py` | 离线 OSM 拓扑先验抽取 | 从 `.osm.pbf` 抽取精确路口 `Road↔Road` 与临街 `AOI↔Road` 边，完全免疫 GCJ-02 偏移 |
| `scripts/parse_entity.py` | 门店名与地址结构化解析 | 三段式拆分、道路前缀净化、AOI 抽取、`pypinyin` 同音容错、槽位可解释证据 |
| `scripts/address_graph.py` | 免地理编码规范地址图 | 同音+包含归并、道路方向主干归一、IDF 稀疏矩阵 2-hop/4-hop 传播 + 可选度衰减 OSM 拓扑注入 |
| `scripts/match_structured.py` | 端到端结构化匹配主引擎 | 软分治召回、级联精排、匈牙利 1-to-1、并排对比 Excel 导出 |
| `scripts/calibrate_fusion.py` | 主动学习与共形置信校准 | 不确定性采样、5-fold OOF L2 逻辑回归、有限样本 Conformal 校验 |

---

## 4. 统计学与工程红线

1. **禁止硬区县过滤**：源表存在跨区标错（如莱山区标成芝罘区、福山区标成栖霞市），必须保留全局 BGE + AOI 锚点兜底召回。
2. **禁止盲目地理编码硬阈值**：若业务数据自带高精度人工采集 GPS，仅允许作为带粒度置信度的软特征，绝不对退化坐标设硬过滤。
3. **Conformal Calibration 严格隔离**：
   - 主动学习（AL）采样集仅用于拟合元融合权重；
   - Split Conformal 阈值 $\hat{q}_{1-\alpha}$ 必须在**独立随机留出校准集**上计算，且需满足 $n_{\text{neg}} \ge \lceil 1/\alpha \rceil - 1$；
   - 评估经验 Type-I 误接受率（Empirical FPR among non-matches）与误发现比例（FDP）必须在完全独立的测试集上进行，严禁数据泄露；且部署推理前必须通过 `validate_calibrator` 硬门控。
