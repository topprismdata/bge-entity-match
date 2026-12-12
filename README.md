<p align="center">
  <img src="https://raw.githubusercontent.com/topprismdata/.github/main/assets/brand/topprism-repo-header.png" alt="TopPrism dual-prism visual" width="100%" />
</p>

# TopoER

> **Language / 语言:** English primary · [中文 README](README_CN.md) · *Formerly `bge-entity-match`*

**TopoER (Topological Entity Resolution)** — a geocoding-free, risk-controlled business entity resolution engine for building canonical enterprise world models from noisy records.

`WORLD MODEL` · `REAL-DATA VALIDATED` · `GEOCODING-FREE` · `OPERATIONAL DATA` · `APACHE-2.0`

> **World-model question:** When two enterprise systems describe a store or company differently, are they referring to the same real-world entity — and how can we guarantee the reliability of automated matches?

Part of **TopPrism Business World Modeling**. This repository resolves noisy store names, imprecise addresses, and multi-source administrative context into canonical 1-to-1 entity matches with interpretable slot evidence and statistical risk control.

---

## Why this exists

Before an enterprise can optimize territories, opportunities, routes, or customer coverage, it needs to know what the underlying entities actually are.

The same real-world outlet often appears very differently across CRM, SFA, retail POS, and map POI systems:

```text
System A (Brand SFA):      烟台家家悦（福山5店）       | 松霞路160号富豪花园
System B (Retail Master):  宝宝悦福山富豪店            | 松霞路160号富豪银座2楼
System C (Map POI):        家家悦超市(富豪店)          | 福山区松霞路160号
```

Or even harder — **dual-frontage commercial complexes** and **imprecise township addresses**:

```text
System A:  烟台家家悦（丰金广场店）  | 正阳路477号丰金广场F1层
System B:  牟平丰金广场店           | 政府大街609号            (disjoint street names!)
```

If entity resolution is wrong, the downstream world model is wrong.

> **Entity resolution is therefore not a data-cleaning detail. It is a foundational layer of the Business World Model.**

---

## Why Geocoding-Free?

Many geospatial ER pipelines assume external geocoding APIs can turn text addresses into clean `(lng, lat)` coordinates. In real-world Chinese retail networks spanning both metropolitan districts and lower-tier counties/townships, naive geocoding frequently **degrades** matching accuracy due to three failure modes:

1. **Silent Centroid Fallback:** Imprecise township or road-only addresses (e.g., `大辛店镇驻地`, `南关路`) silently collapse onto administrative centroids, producing false 0m collisions between different stores in the same town and false 2–5km rejections against precise addresses.
2. **Dual-Frontage Commercial Parcels:** Malls and large residential compounds border multiple roads; two systems record valid yet disjoint road names on opposite sides of the same parcel.
3. **Same-Brand Alias & Sequence Collisions:** Retail groups mix sub-brands (`家家悦 / SPAR / 世伴 / 宝宝悦 / 好惠星`) and numbered branches (`蓬莱2店 / 大辛2店`, `水道店 / 水道2店`), confounding flat text embeddings.

Instead of relying on fragile geocoded coordinates, **v2.5** extracts spatial structure directly from text via **structured decomposition + a training-free Canonical Address Graph + cascaded reranking + 1-to-1 Hungarian assignment + Conformal risk calibration**.

---

## Architecture (v2.5)

```text
┌──────────────────────────────────────────────────────────────────────┐
│ RAW MULTI-SOURCE RECORDS + YAML DOMAIN ONTOLOGY                      │
│ names · secondary POI names · addresses · district/town · aliases    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ↓
┌──────────────────────────────────────────────────────────────────────┐
│ 1. STRUCTURED DECOMPOSITION (scripts/parse_entity.py)                │
│ • 3-part store name: Subbrand + Landmark + Sequence (Meituan-style)  │
│ • Chinese address elements: District / Town / Road / HouseNum / AOI  │
│ • Prefix cleanup + pypinyin homophone tolerance + optional MGeo      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ↓
┌──────────────────────────────────────────────────────────────────────┐
│ 2. DUAL-CHANNEL BGE + CANONICAL ADDRESS GRAPH (address_graph.py)     │
│ • BGE bi-encoder: pure-address + address-first full embeddings       │
│ • Training-free sparse graph (~0.2s): homophone & AOI substring      │
│   merging + road trunk normalization + IDF-weighted 2-hop/4-hop      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ↓
┌──────────────────────────────────────────────────────────────────────┐
│ 3. SOFT PRE-FILTER RECALL + CASCADED RERANKING (match_structured.py) │
│ • Soft union recall: SameDist ∪ Global-BGE ∪ Graph ∪ Global-AOI      │
│ • Fast gate (~80% auto-pass) + FP16 CrossEncoder on gray zone (~4×)  │
│ • Global 1-to-1 Hungarian assignment with reject dummy columns       │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ↓
┌──────────────────────────────────────────────────────────────────────┐
│ 4. RISK-CONTROLLED ACCEPTANCE & AUDIT EXPORT (calibrate_fusion.py)   │
│ • Active Learning uncertain-pair queue + Split Conformal threshold   │
│ • Side-by-side 4-sheet audit Excel with interpretable slot evidence  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Evidence

### Benchmark 1: Store-to-Enterprise Registry Matching (Cross-Industry)
Evaluated on **3,681 query stores** against **281K enterprise candidate records** across **269 cities** (with a 10-city CrossEncoder A/B subset):

| Method | Top-1 | Top-3 | Top-10 |
| :--- | :---: | :---: | :---: |
| BGE only (no city filter) | 3.9% | — | — |
| City filter + BGE (269 cities) | 68.9% | 81.4% | 89.3% |
| City filter + BGE (top-10-city subset) | 60.1% | 71.1% | 80.4% |
| **City filter + BGE + CrossEncoder (top-10-city subset)** | **73.9%** | **81.9%** | **86.6%** |

CrossEncoder reranking improved Top-1 accuracy by **+13.9pp** on average (up to +30.9pp in high-density cities like Chengdu).

### Benchmark 2: Same-Brand Multi-System Retail Matching (v2.5 Evolution)
Evaluated on real-world Yantai retail network data (**122 brand SFA stores × 231 retail system stores**, spanning urban districts and rural townships, zero hardcoding):

| Pipeline Stage | End-to-End Time | CrossEncoder Pairs | High-Confidence Auto-Pass | Gray-Zone Review | True Unmatched Caught |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 1 (Structured + Ontology + Full CE) | 160.6s | 1,403 | 84 / 122 (68.9%) | 34 | 4 / 4 |
| Phase 2 (+ Canonical Address Graph, CE off) | 40.0s | 0 | 96 / 122 (78.7%) | 22 | 4 / 4 |
| **Phase 2.5 (+ Pinyin/AOI Merging + Cascade CE)** | **36.6s (4.4× faster)** | **120 (20 gray queries)** | **104 / 122 (85.2%)** | **14 (-59%)** | **4 / 4 (100%)** |

Key edge cases resolved automatically with zero hardcoding: cross-district mislabeling (`芝罘区` vs `莱山区`, `栖霞市` vs `福山区`), dual-frontage malls (`正阳路477号` vs `政府大街609号`), homophone typos (`马各庄` vs `马格庄`), and completely different store aliases anchored by AOI (`财富大厦店` → `龙口碧海苑店`).

### What the evidence does not yet prove
- Benchmark 2 is a single-city pilot (122 × 231); multi-city, multi-brand large-scale validation (3,000–10,000+ pairs) is tracked in [docs/paper_draft_pathA.md](docs/paper_draft_pathA.md).
- Split Conformal Prediction requires strictly separated `--train-labeled` and independent random `--cal-labeled` splits with $n_{\text{neg,cal}} \ge \lceil 1/\alpha \rceil - 1$ negative examples for formal finite-sample Type-I FPR guarantees among non-matches ($\mathbb{P}(\text{accept} \mid y=0) \le \alpha$); `validate_calibrator` disables SLA mode if any precondition fails.

---

## Quick start

### Installation

```bash
pip install torch transformers sentence-transformers pandas numpy scipy openpyxl pyyaml pypinyin
```

Set offline mode if HuggingFace models (`BAAI/bge-large-zh-v1.5`, `BAAI/bge-reranker-v2-m3`) are already cached locally:

```bash
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

### 1. Structured Retail Store Match (Recommended v2.5 + Optional OSM Topology Prior)

```bash
# (Optional) Extract offline OSM road-intersection & AOI-bordering topology (100% GCJ-02 offset immune)
python3 scripts/build_osm_topology.py \
  --pbf shandong-latest.osm.pbf \
  --bbox 119.55,36.25,121.95,38.40 \
  --output configs/osm_yantai_topology.json

python3 scripts/match_structured.py \
  --query data.xlsx --q-sheet Sheet2 \
  --candidates data.xlsx --c-sheet Sheet1 \
  --q-id 门店编码 --q-name 门店名称 --q-name2 "门店名称（高德）" \
  --q-addr 地址 --q-addr2 "门店地址（高德）" --q-district 所在区县 --q-town 所在乡镇 \
  --c-id 门店编码-零售系统 --c-name 门店名称-零售系统 --c-addr 街道和房屋号-零售系统 --c-district 城市 \
  --ontology configs/ontology_jiajiayue.yaml \
  --osm-topology configs/osm_yantai_topology.json \
  --rerank-mode cascade \
  --output matched_side_by_side.xlsx
```

### 2. Active Learning & Split Conformal Calibration

```bash
# Step 1: Export top-N uncertain pairs for quick human labeling (1=match, 0=non-match)
python3 scripts/calibrate_fusion.py export-queue \
  --match-xlsx matched_side_by_side.xlsx --output al_queue.xlsx --n 20

# Step 2: Fit L2 meta-fusion weights on --train-labeled & calibrate on INDEPENDENT --cal-labeled,
#         binding the full PipelineManifest emitted alongside matched_side_by_side.xlsx
python3 scripts/calibrate_fusion.py fit \
  --train-labeled train_labeled.xlsx --cal-labeled random_cal_labeled.xlsx \
  --manifest matched_side_by_side.xlsx.manifest.json \
  --alpha 0.02 --output configs/calibrator.json

# Step 3: Run inference with fail-closed Conformal gate (CERTIFIED_ACCEPT vs HEURISTIC_ACCEPT)
python3 scripts/match_structured.py ... --solver one_to_one --calibrator configs/calibrator.json
```

### 3. Classic Modes (One-Shot / Cached / Experiment)

```bash
# One-shot flat or city-partitioned match
python3 scripts/match.py \
  --query stores.csv --candidates enterprises.xlsx \
  --q-id code --q-name store_name --q-addr store_addr \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --city city_name --topk 50 --output results.csv

# Cached candidate embeddings + CrossEncoder reranking
python3 scripts/cached_match.py encode --candidates enterprises.xlsx \
  --c-id credit_code --c-name company_name --c-addr reg_addr --cache-dir ./emb_cache
python3 scripts/cached_match.py match --query stores.csv --candidates enterprises.xlsx \
  --q-id store_id --q-name store_name --q-addr store_addr \
  --c-id credit_code --c-name company_name --c-addr reg_addr --c-city city \
  --cache-dir ./emb_cache --topk 50 --reranker BAAI/bge-reranker-v2-m3 --output results.csv
```

---

## Operating modes

| Mode | Script | Best For |
| :--- | :--- | :--- |
| **Structured Match (v2.5)** | `scripts/match_structured.py` | Same-brand / multi-system retail store matching, sparse candidate-edge fusion, pluggable `--solver` (`one_to_one`/`many_to_one`/`threshold`), risk-state separated Excel + `.manifest.json` |
| **Conformal Calibration** | `scripts/calibrate_fusion.py` | Active learning queue export + independent-split meta-fusion fitting + fail-closed `PipelineManifest` & Split Conformal Type-I FPR gates |
| **Controlled Ablation** | `scripts/run_ablation.py` | Unified-GT single-module ablation (`E0–E5` & leave-one-out) reporting P/R/F1, collisions, and selective risk |
| **Negative Controls (CI)** | `tests/test_negative_controls.py` | 21 structural, statistical, and mock-embedding E2E tests (`NC01–NC10`, `WP03–WP04`, `R2/R3` closures) |
| **Simple Match** | `scripts/match.py` | One-shot cross-table semantic matching |
| **Cached Match** | `scripts/cached_match.py` | Repeated queries against large static registries (100K+ candidates) |
| **Experiment / A-B Mode** | `scripts/experiment.py`, `scripts/experiment_cross.py` | Systematic Top-K / city-filter / CrossEncoder evaluation |

---

## Repository structure

```text
topo-er/
├── README.md                        # English overview (this file)
├── README_CN.md                     # Chinese overview
├── AGENTS.md                        # Developer & AI agent guardrails
├── SKILL.md                         # Agent skill specification & changelog
├── pyproject.toml                   # Package metadata & optional dependency groups (core / neural / osm / dev)
├── requirements.txt                 # Core lightweight runtime dependencies (used by CI)
├── DATA_LICENSE_ODbL.md             # Code (Apache-2.0) vs. OSM-derived data (ODbL 1.0) notice
├── configs/
│   ├── ontology_default.yaml        # Generic retail ontology template
│   ├── ontology_jiajiayue.yaml      # Example brand/region ontology (default_scope: 烟台市)
│   └── osm_yantai_topology.json     # Offline OSM v2.0 topology prior (ODbL 1.0, see DATA_LICENSE_ODbL.md)
├── tests/
│   └── test_negative_controls.py    # 21 structural, statistical & mock-E2E tests (NC01–NC10 + R2/R3)
├── docs/
│   ├── DESIGN.md                    # v2.5 geocoding-free architecture & statistical red lines
│   ├── paper_draft_pathA.md         # Industrial research paper blueprint & evaluation protocol
│   └── paper_v1_draft.md            # Full v2.1 research paper draft (v2.5.0-research-freeze aligned)
└── scripts/
    ├── build_osm_topology.py        # Offline OSM (.osm.pbf) v2.0 spatial topology extractor (real OSM IDs + polygons)
    ├── parse_entity.py              # 3-part store name & hierarchical Chinese address parser (+ optional MGeo)
    ├── address_graph.py             # Sparse CSR geographically scoped Canonical Address Graph (IDF 2-hop / 4-hop)
    ├── inference_solver.py          # Decoupled constrained inference backends (one_to_one / many_to_one / threshold)
    ├── match_structured.py          # v2.5 end-to-end structured matching & side-by-side Excel exporter
    ├── run_ablation.py              # Controlled single-module ablation harness (E0–E5 & leave-one-out)
    ├── calibrate_fusion.py          # Active learning sampler & Split Conformal Prediction calibrator
    ├── match.py                     # Classic one-shot BGE matcher
    ├── cached_match.py              # Cached-embedding BGE + CrossEncoder matcher
    ├── experiment.py                # Config-space experiment runner
    └── experiment_cross.py          # Per-city BGE vs CrossEncoder A/B evaluator
```

---

## Hardware, privacy & boundaries

- **Hardware:** Auto-detects `cuda → mps → cpu`. CrossEncoder runs in FP16 on MPS/CUDA (`batch_size=32`) to avoid memory swapping.
- **Privacy:** Raw customer tables, phone numbers, and contact names are never committed to this repository. Output workbooks are always written to new paths without overwriting source files.
- **Boundaries:** In enterprise entity resolution, **false positives are often more damaging than unmatched records**. Production deployments should always pair automated matching with abstention thresholds, interpretable evidence columns, and independent Conformal calibration sets.

---

## Where it fits at TopPrism

```text
CRM / SFA / POS / Map POI / Registry data
                  ↓
          TopoER (topprismdata/topo-er)
                  ↓
      Canonical entity identity (1-to-1 + SLA)
                  ↓
         Business World Model
                  ↓
market · territory · opportunity · visit · network
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
