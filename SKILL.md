---
name: bge-entity-match
description: |
  Use BGE bi-encoder semantic matching to match entities between datasets.
  Examples: match stores to enterprise records by name+address, deduplicate records,
  resolve entity references, find corresponding entries across databases.
  Triggers when user mentions: BGE matching, entity resolution, semantic search,
  fuzzy matching between datasets, name+address matching, enterprise deduplication,
  semantic similarity search, matching records by text similarity.
  Also triggers for: running matching experiments, optimizing matching configs,
  comparing matching strategies (TopK, city pre-filter, text cleaning),
  cached embedding matching, credit code verification, CrossEncoder reranking.
allowed-tools:
  - Bash
  - Read
  - Write
  - Glob
---

# TopoER (formerly BGE Entity Match)

Geocoding-free, risk-controlled topological entity resolution — structured parsing, canonical address graph, offline OSM 3-layer spatial topology, Qualitative Spatial Reasoning (QSR), cascaded CrossEncoder reranking, Hungarian 1-to-1 assignment, and Split Conformal Prediction.

## Core Idea

Given a **query dataset** (e.g., store list) and a **candidate dataset** (e.g., enterprise registry),
find the best matching candidate for each query using a three-stage pipeline.

```
Query text  ──┐                         ┌── CrossEncoder ──▶ Reranked Top-K
              ├──▶ BGE encode ──▶ Top-K ─┘
Candidate text ─┘
              ↑
       City pre-filter (optional)
```

## Three Stages

### Stage 1: City Pre-filter
Partition candidates by city. Only search within the query's city.
Reduces candidate pool by 10-50x, dramatically improves speed AND accuracy.

### Stage 2: BGE Coarse Ranking
`BAAI/bge-large-zh-v1.5` bi-encoder: mean pooling + L2 normalization → cosine similarity → Top-K.

### Stage 3: CrossEncoder Fine Reranking (Optional)
`BAAI/bge-reranker-v2-m3` cross-encoder: query+candidate paired encoding → cross-attention → rerank BGE's Top-K.
Most effective when BGE's Top-1 accuracy is low (e.g., large cities with many similar business names).

## Four Modes

### 1. Simple Match (`scripts/match.py`)
One-shot matching with fixed config.

```bash
python scripts/match.py \
  --query stores.csv \
  --candidates enterprises.xlsx \
  --q-id code --q-name store_name --q-addr store_addr \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --city city_name \
  --topk 50 \
  --output results.csv
```

### 2. Cached Match (`scripts/cached_match.py`)
Encode candidates once, match multiple queries against cached embeddings. Supports CrossEncoder reranking.

```bash
# Step 1: Encode and cache candidates (run once)
python scripts/cached_match.py encode \
  --candidates enterprises.xlsx \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --cache-dir ./emb_cache

# Step 2: Match + verify (BGE only)
python scripts/cached_match.py match \
  --query stores.csv \
  --q-id store_id --q-name store_name --q-addr store_addr \
  --q-gt credit_code \
  --candidates enterprises.xlsx \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --c-city 所属城市 \
  --cache-dir ./emb_cache \
  --topk 10 \
  --output results.csv

# Step 3: Match + CrossEncoder reranking
python scripts/cached_match.py match \
  --query stores.csv \
  --q-id store_id --q-name store_name --q-addr store_addr \
  --q-gt credit_code \
  --candidates enterprises.xlsx \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --c-city 所属城市 \
  --cache-dir ./emb_cache \
  --topk 50 \
  --reranker BAAI/bge-reranker-v2-m3 \
  --topk-rerank 50 \
  --output results.csv
```

### 3. Experiment Mode (`scripts/experiment.py`)
Systematically explore config space and measure accuracy. Supports `--reranker` for CrossEncoder comparison.

```bash
python scripts/experiment.py \
  --query stores.csv \
  --candidates enterprises.xlsx \
  --id-col code --name-col store_name --addr-col store_addr \
  --city-col city_name \
  --gt-id code \
  --name "XX品牌匹配实验" \
  --reranker BAAI/bge-reranker-v2-m3 \
  --output-dir ./exp_results
```

Outputs: `exp_id.json` (raw) + `exp_id_report.md` (readable summary).

**Tip**: When data is already split by city, only run city pre-filter mode (skip global).
Global mode wastes time and gives the same results on city-specific data.

### 4. CrossEncoder Comparison (`scripts/experiment_cross.py`)
City-partitioned A/B comparison: BGE-only vs BGE+CrossEncoder per city.

```bash
python scripts/experiment_cross.py \
  --query stores.csv \
  --candidates enterprises.xlsx \
  --q-id code --q-name store_name --q-addr store_addr \
  --q-gt credit_code \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --c-city city \
  --topk 50 \
  --max-cities 10 \
  --output-dir ./exp_results
```

## Column Configuration

**Never hardcode column names.** The skill reads them from user input or file inspection.

| Parameter | Meaning | Example |
|-----------|---------|---------|
| `--q-id` | Unique ID in query dataset | `store_id` |
| `--q-name` | Name field in query | `store_name` |
| `--q-addr` | Address field in query | `store_addr` |
| `--q-gt` | Ground-truth ID for verification | `credit_code` |
| `--c-id` | Unique ID in candidate dataset | `credit_code` |
| `--c-name` | Name field in candidates | `company_name` |
| `--c-addr` | Address field in candidates | `reg_addr` |
| `--c-city` | City column in candidates | `所属城市` |
| `--city-col` | City column (experiment.py) | `city` |
| `--gt-id` | Ground-truth ID for accuracy eval | `true_code` |
| `--reranker` | CrossEncoder model name | `BAAI/bge-reranker-v2-m3` |
| `--topk-rerank` | Candidates to rerank | `50` |

If `--gt-id` or `--q-gt` is provided, the script computes **Top-1/3/10 accuracy** automatically.

## Pre-filtering Strategy

**Always prefer pre-filtering over brute force.**

- **City pre-filter**: Split candidate pool by city. Only search within the query's city.
  → Reduces candidate pool by 10-50x, dramatically improves speed AND accuracy.
- **Custom pre-filter**: If you know another field (district, category, brand), use it.
- Fall back to brute force if no pre-filter field is available.

Rule: pre-filter cardinality should be 500–5,000 candidates per sub-pool for best results.

### City Extraction Pitfall

When extracting city from query addresses, **beware of province names in the candidate city column**.
Enterprise data (e.g., 天眼查) often contains province names like "贵州省", "河北省" with very few entries (1-16).
These are dirty data — matching against them yields 0% accuracy.

Fix: filter candidate cities to only include entries with >=20 candidates OR proper city names (ending in "市"),
plus the 4 municipalities (北京市, 上海市, 天津市, 重庆市). The `cached_match.py` script handles this automatically.

When extracting city from address, match **longest first** to prefer "贵阳市" over "贵州省".

## Text Building

The matching signal comes from how text is constructed:

```
query_text    = name_clean + " " + addr_clean
candidate_text = name_clean + " " + addr_clean
```

**Text cleaning** (applied to both query and candidate):
1. Strip brand/entity prefixes specific to the domain (e.g., "眼镜店", "眼镜城")
2. Normalize full-width digits: `０１２３` → `0123`
3. Collapse whitespace
4. Strip city prefix if present in address (reduces overfitting to city names)

If domain-specific terms appear frequently in your data, add domain rules to
`clean_text()` in `scripts/match.py` — follow the abstraction pattern, don't hardcode paths.

## Experiment Loop

Run experiments BEFORE tuning. Systematic exploration beats intuition:

```
Config matrix:
  TopK ∈ {10, 50, 100} × {city pre-filter: on/off} × {CrossEncoder: on/off}
  → 3-6 experiments per dataset

For each experiment:
  1. Run matching with that config
  2. Compute Top-1/3/10 if GT available
  3. Record to JSON

Read the report markdown → identify the winning config → apply it.
```

Key signals:
- **City pre-filter almost always helps** (reduces noise from same-name businesses in other cities)
- **CrossEncoder helps most when BGE Top-1 is low** (large cities, similar business names)
- **CrossEncoder is NOT effective without city pre-filtering** (candidate pool too large, correct answer already in Top-50)

## Optimization Levers

When accuracy is low, improve in this order:

1. **City pre-filter** — mandatory, reduces candidate pool 10-50x
2. **Text cleaning** — add domain stopwords, strip brand suffixes
3. **CrossEncoder reranking** — +14pp Top-1 on average, up to +31pp on hard cities
4. **TopK** — increase if candidate pool is very large (>5,000)
5. **Candidate pool size** — reduce if pool has many irrelevant entries
6. **Name+addr weighting** — if names are distinctive, addr noise hurts; try name-only query

## Model Selection

**BGE bi-encoder** (Stage 2):
- Default: `BAAI/bge-large-zh-v1.5` (1024-dim, MPS/CUDA)
- Speed-critical: `BAAI/bge-base-zh-v1.5` (768-dim, ~2x faster)

**CrossEncoder reranker** (Stage 3):
- Default: `BAAI/bge-reranker-v2-m3` (multilingual, max_length=512)
- Requires `sentence-transformers` package

Override with `--model <model_name>` for BGE, `--reranker <model_name>` for CrossEncoder.

## Performance Benchmarks

On Mac M-series (MPS), BGE-large-zh-v1.5:
- Encode 15K queries: ~3 min
- Encode 280K candidates: ~25 min (cache once, reuse)
- Match 15K queries against 280K cached candidates with city pre-filter: ~3 min
- CrossEncoder reranking (per city, ~3-5K candidates × ~400 queries): ~2-3 min
- **10-city experiment**: ~6 min BGE + ~22 min CrossEncoder = ~28 min total

### Accuracy Benchmarks (Real-world: 3,681 stores × 281K enterprises)

| Method | Top-1 | Top-3 | Top-10 |
|--------|-------|-------|--------|
| BGE only (no city filter) | 3.9% | — | — |
| City pre-filter + BGE (269 cities) | 68.9% | 81.4% | 89.3% |
| City pre-filter + BGE (Top-10 cities) | 60.1% | 71.1% | 80.4% |
| **City + BGE + CrossEncoder** (Top-10 cities) | **73.9%** | **81.9%** | **86.6%** |

CrossEncoder delivers +13.9pp Top-1 on average, with the biggest gains on hard cities:
- Chengdu: BGE 36.8% → +CE 67.7% (+31pp)
- Shanghai: BGE 45.9% → +CE 67.0% (+21pp)
- Suzhou: BGE 44.0% → +CE 61.6% (+18pp)

## References

This skill encapsulates patterns discovered through systematic experimentation:

- **BGE bi-encoder**: [HuggingFace: BAAI/bge-large-zh-v1.5](https://huggingface.co/BAAI/bge-large-zh-v1.5)
  Mean pooling + L2 normalization is the standard approach for sentence-level similarity.

- **CrossEncoder reranker**: [HuggingFace: BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
  Cross-attention between query-candidate pairs produces more accurate similarity scores than bi-encoder alone.

- **City pre-filter strategy**: Discovered empirically in QCC matching experiments (2026-04).
  Partitioning by city reduces 10-50x candidate pool and consistently improves Top-1 accuracy
  because businesses with identical names in different cities are common noise sources.

- **CrossEncoder is only effective after city pre-filtering**: On national data (281K candidates),
  CrossEncoder shows near-zero improvement because the correct answer is already ranked high
  by BGE. After city pre-filtering (3-5K candidates per city), CrossEncoder's cross-attention
  can effectively distinguish between similar candidates. Impact: +13.9pp Top-1 on 10-city experiment.

- **Province dirty data**: 天眼查 `所属城市` column contains province names (e.g., "贵州省", "河北省")
  with 1-16 entries. These produce 0% match accuracy. Always filter them out before matching.

- **Text cleaning for entity matching**: Brand names in franchise data (e.g., "XX眼镜")
  often don't appear in official registration names — stripping them from query text
  before encoding dramatically improves recall.

- **Candidate pool coverage ceiling**: When candidate data comes from a secondary source
  (e.g., Tianyancha), not all ground-truth entities are present. Matching accuracy
  is bounded by `n_candidates_in_pool / n_total_entities`. Measure this before optimizing.

## Environment Setup

Both scripts require:
- `HF_HUB_OFFLINE=1` (prevents HuggingFace network timeout)
- `TOKENIZERS_PARALLELISM=false` (prevents fork warning on MPS)
- Python 3.11+ with: `pip install torch transformers pandas numpy openpyxl sentence-transformers`

**Device: Currently designed for MacBook MPS (Apple Silicon).** BGE auto-detects `cuda → mps → cpu`, but MPS-specific optimizations (batch_size=32, `torch.mps.empty_cache()`) are hardcoded. To deploy on CUDA:
1. Change `batch_size=32` → `64` in `encode_texts()` calls
2. Replace `torch.mps.empty_cache()` → `torch.cuda.empty_cache()`
3. Sync model cache via rsync (both `bge-large-zh-v1.5` and `bge-reranker-v2-m3`)
4. CrossEncoder auto-detects CUDA, no change needed

## Output Format

`match.py` outputs:
```
query_id, matched_id, rank, similarity, cand_text
```

`cached_match.py` outputs:
```
query_id, query_name, city, matched_id, matched_name, rank, similarity, verified
```

`experiment.py` outputs a Markdown report with a comparison table:
```
| TopK | 分治 | 精排 | Top-1 | Top-3 | Top-10 |
|------|------|------|-------|-------|--------|
|  50  |  是  |  -   | 60.1% | 71.1% |  80.4% |
|  50  |  是  |  CE  | 73.9% | 81.9% |  86.6% |
```

`experiment_cross.py` outputs per-city breakdown with BGE vs BGE+CrossEncoder comparison.

### 5. Structured Store & Address Match (`scripts/match_structured.py`)
For same-brand / multi-system retail store matching where physical address + AOI landmark is the primary anchor:
- **3-part store name parsing** (Meituan-style: `Subbrand + Landmark + Sequence`)
- **Hierarchical Chinese address parsing** (MGeo GeoETA / JD-style: `District / Town / Road / HouseNum / AOI`, with optional `--use-mgeo`)
- **Configurable YAML Ontology** (`configs/ontology_default.yaml`, `configs/ontology_jiajiayue.yaml`)
- **Soft district recall** (same-district Top-K ∪ global Top-K) + dual-channel BGE/CrossEncoder + slot-level evidence + **Hungarian 1-to-1 assignment**
- **Side-by-side comparison Excel** output (`匹配总览`, `匹配明细`, `待复核与未匹配清单`, `候选反向覆盖视图`)

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 scripts/match_structured.py \
  --query data.xlsx --q-sheet Sheet2 \
  --candidates data.xlsx --c-sheet Sheet1 \
  --q-id 门店编码 --q-name 门店名称 --q-name2 "门店名称（高德）" \
  --q-addr 地址 --q-addr2 "门店地址（高德）" --q-district 所在区县 --q-town 所在乡镇 \
  --c-id 门店编码-零售系统 --c-name 门店名称-零售系统 --c-addr 街道和房屋号-零售系统 --c-district 城市 \
  --ontology configs/ontology_jiajiayue.yaml \
  --output matched_output.xlsx
```

## Key Principle

**Configuration over code.** When you encounter a new dataset:
1. Inspect columns → pick the right `--q-id`, `--q-name`, `--q-addr` etc.
2. Preprocess if needed: fix column names, extract city from addresses
3. Run `cached_match.py encode` to cache candidate embeddings
4. Run `cached_match.py match` with city pre-filter + credit code verification
5. If accuracy is unsatisfactory, add `--reranker` for CrossEncoder fine reranking
6. Or run `experiment_cross.py` to quantify CrossEncoder improvement per city

Do not write new Python code unless the data format is genuinely unsupported.

## Changelog

- **2026-12-12 (Phase 4 - Offline OSM 3-Layer Topology + QSR Spatial Ontology)**: Added `scripts/build_osm_topology.py` (exact road junctions + `polygonize` street-block hyperedges for parallel dual-frontage roads + 8-wind directed relative-direction edges, 100% GCJ-02 offset immune) and Qualitative Spatial Reasoning (`OPPOSITE / CARDINAL / ADJACENT` extraction, `EAST ⊥ WEST` conflict repulsion, and OSM composition bridging) in `parse_entity.py` & `address_graph.py`.
- **2026-12-11 (Phase 3 - Active Learning + Conformal Calibration)**: Added `scripts/calibrate_fusion.py` (`export-queue` + `fit` with 5-fold OOF L2 logistic meta-fusion and Split Conformal Prediction threshold $\hat{q}_{1-\alpha}$), integrated via `--calibrator` and `--export-al-queue` in `scripts/match_structured.py`.
- **2026-12-11 (Phase 2.5 - Pinyin + Canonical Graph + Cascade Reranking)**: Upgraded `parse_entity.py` (prefix cleanup + `pypinyin` homophone tolerance), `address_graph.py` (homophone & substring AOI/road canonical node merging), and `match_structured.py` (`--rerank-mode cascade` default: ~4x faster than full CrossEncoder while preserving gray-zone precision).
- **2026-12-11 (Phase 2 - Geocoding-Free Address Graph)**: Added `scripts/address_graph.py` and integrated into `scripts/match_structured.py`.
  Builds a sparse heterogeneous address graph (`Store <-> AOI / Road / Road+Num / Town / District`) with IDF-weighted 2-hop + damped 4-hop propagation (inspired by Amazon EMNLP 2024 & Baidu ERNIE-GeoL), avoiding centroid-fallback bias from geocoding fuzzy addresses.
- **2026-12-11 (Phase 1)**: Added Phase 1 Structured Entity Matching (`scripts/parse_entity.py`, `scripts/match_structured.py`, `configs/ontology_default.yaml`, `configs/ontology_jiajiayue.yaml`).
  Supports 3-part store name parsing, hierarchical Chinese address element parsing (with optional MGeo GeoETA), YAML domain ontology, soft district recall, dual-channel BGE+CrossEncoder+slot fusion, Hungarian 1-to-1 assignment, and side-by-side audit Excel export.
- **2026-04-12**: Added CrossEncoder reranking support.
  Updated `cached_match.py` with `--reranker` and `--topk-rerank` parameters.
  Updated `experiment.py` with `--reranker` for comparison experiments.
  Added `scripts/experiment_cross.py` for city-partitioned A/B comparison.
  Updated SKILL.md with three-stage pipeline documentation and benchmarks.
- **2026-04-12 (earlier)**: Fixed `match.py` `_match_by_city` and `_match_flat` variable scope bug (`q_texts` not passed).
  Added `cached_match.py` with embedding caching, city extraction, province filtering, credit code verification.
