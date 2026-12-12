<p align="center">
  <img src="https://raw.githubusercontent.com/topprismdata/.github/main/assets/brand/topprism-repo-header.png" alt="TopPrism dual-prism visual" width="100%" />
</p>

# TopoER（空间拓扑实体对齐引擎）

> **语言 / Language:** 中文为主 · [English README](README.md) · *原名 `bge-entity-match`*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![sentence-transformers](https://img.shields.io/badge/sentence--transformers-2.2%2B-FF6F00.svg)](https://www.sbert.net/)
[![HuggingFace BAAI/bge-large-zh-v1.5](https://img.shields.io/badge/%F0%9F%A4%97-bge--large--zh--v1.5-yellow.svg)](https://huggingface.co/BAAI/bge-large-zh-v1.5)
[![HuggingFace BAAI/bge-reranker-v2-m3](https://img.shields.io/badge/%F0%9F%A4%97-bge--reranker--v2--m3-yellow.svg)](https://huggingface.co/BAAI/bge-reranker-v2-m3)

**面向企业级商业世界模型的免地理编码（Geocoding-Free）、风险可控实体对齐引擎** — 可配置、无硬编码、实验驱动。

---

## 为什么做这件事？

在快消零售、供应链与商业世界模型构建中，同一家线下门店在品牌商 SFA、零售商主数据和高德/美团 POI 中往往呈现完全不同的表述：

```text
品牌商 SFA:    烟台家家悦（福山5店）       | 松霞路160号富豪花园
零售商主数据:  宝宝悦福山富豪店            | 松霞路160号富豪银座2楼
地图 POI:      家家悦超市(富豪店)          | 福山区松霞路160号
```

更棘手的是中国真实零售网络中普遍存在的**三大长尾难题**：
1. **静默质心退化（Silent Centroid Fallback）**：乡镇或无门牌地址（如 `大辛店镇驻地`、`南关路`）调用商业地理编码 API 会静默退化到镇政府质心或道路中点，导致同镇不同店距离 0m（假阳性），同店一边精确小区一边镇驻地距离 3km（假阴性）。
2. **商业体双面临街（Dual-Frontage）**：同一商场/小区四面临街，两系统各写一条合法马路（如 `正阳路477号丰金广场` vs `政府大街609号`），纯道路文本零交集。
3. **同品牌异名与序号碰撞**：同一集团混用多个子品牌（如 `家家悦 / SPAR / 世伴 / 宝宝悦 / 好惠星`）与序号店名（`蓬莱2店 / 大辛2店`、`水道店 / 水道2店`），普通向量模型极易多对一错配。

因此，**v2.5 坚持免地理编码（Geocoding-Free）路线**，通过 **结构化拆解 + YAML 本体 + 规范地址图 + 级联精排 + 匈牙利一对一 + 共形置信校准** 解决上述难题。

---

## 系统架构（v2.5）

```text
多源原始表 (Query / Candidate) + YAML 领域本体 (configs/ontology_*.yaml)
        │
        ▼
[1] 结构化拆解 (scripts/parse_entity.py)
    ├─ 门店名三段式拆分：子品牌 + 地标词 + 分店序号（纯区县序号绑定防同区误伤）
    └─ 中文地址多级解析：{区县, 乡镇, 净化道路, 门牌号, AOI} + pypinyin 同音容错 (+ 可选 MGeo)
        │
        ▼
[2] 双通道 BGE + 免地理编码规范地址图 (scripts/address_graph.py)
    ├─ BGE-large-zh-v1.5：纯地址向量 + 地址优先全文本向量（单次加载）
    └─ 规范地址图（零训练，~0.2s）：同音归并 + AOI 包含归并 + 道路主干归一 + IDF 2-hop/4-hop 传播
        │
        ▼
[3] 软分治多路召回 + 级联精排 + 匈牙利一对一 (scripts/match_structured.py)
    ├─ 软分治召回：同区县 Top-K ∪ 全局 BGE Top-K ∪ 图 Top-K ∪ 全局 AOI 重合（防跨区标错漏召回）
    ├─ 级联精排：~80% 高置信直接放行，仅对灰区行做 FP16 CrossEncoder 残差精排（提速 4.4×）
    └─ 匈牙利全局 1-to-1 分配（含虚拟拒识列，保留 Query 重复编码行）
        │
        ▼
[4] 风险可控放行 & 并排核对导出 (scripts/calibrate_fusion.py)
    ├─ 主动学习不确定性队列导出 + 独立划分 Split Conformal Prediction 硬门控（Type-I FPR <= alpha）
    └─ 4-Sheet 并排对比 Excel（总览 / 并排明细 / 待复核清单 / 候选反向覆盖，含槽位命中证据）
```

---

## 快速开始

### 环境安装

```bash
pip install torch transformers sentence-transformers pandas numpy scipy openpyxl pyyaml pypinyin
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

### 1. 结构化门店匹配（推荐 · v2.5 + 可选 OSM 物理拓扑先验）

```bash
# （可选）从开源 Geofabrik .osm.pbf 离线抽取城市路网交叉口与 AOI 临街拓扑（免疫 GCJ-02 坐标偏移）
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

### 2. 主动学习与 Split Conformal 置信校准

```bash
# 第一步：导出最具信息量的 20 条灰区样本供人工快速标注（1=匹配，0=不匹配）
python3 scripts/calibrate_fusion.py export-queue \
  --match-xlsx matched_side_by_side.xlsx --output al_queue.xlsx --n 20

# 第二步：在训练集拟合元融合权重，并在独立随机校准集上计算 Split Conformal 阈值，绑定完整 PipelineManifest
python3 scripts/calibrate_fusion.py fit \
  --train-labeled train_labeled.xlsx --cal-labeled random_cal_labeled.xlsx \
  --manifest matched_side_by_side.xlsx.manifest.json \
  --alpha 0.02 --output configs/calibrator.json

# 第三步：加载校准器运行推理（严格区分 CERTIFIED_ACCEPT 与 HEURISTIC_ACCEPT）
python3 scripts/match_structured.py ... --solver one_to_one --calibrator configs/calibrator.json
```

### 3. 经典模式（一次性 / 缓存 / 实验对比）

```bash
# 一次性匹配
python3 scripts/match.py \
  --query stores.csv --candidates enterprises.xlsx \
  --q-id code --q-name store_name --q-addr store_addr \
  --c-id credit_code --c-name company_name --c-addr reg_addr \
  --city city_name --topk 50 --output results.csv

# 缓存匹配 + CrossEncoder 精排（适合 10 万+ 静态候选库）
python3 scripts/cached_match.py encode \
  --candidates enterprises.xlsx \
  --c-id credit_code --c-name company_name --c-addr reg_addr --cache-dir ./emb_cache

python3 scripts/cached_match.py match \
  --query stores.csv --candidates enterprises.xlsx \
  --q-id store_id --q-name store_name --q-addr store_addr --q-gt credit_code \
  --c-id credit_code --c-name company_name --c-addr reg_addr --c-city city \
  --cache-dir ./emb_cache --topk 50 --reranker BAAI/bge-reranker-v2-m3 --output results.csv
```

---

## 五种运行模式

| 模式 | 入口脚本 | 适用场景 |
| :--- | :--- | :--- |
| **1. 结构化门店匹配（v2.5 推荐）** | `scripts/match_structured.py` | 稀疏候选边融合、可插拔 `--solver`（1:1 / N:1 / threshold）、风险状态分离导出与 `.manifest.json` 生成 |
| **2. 主动学习与共形校准** | `scripts/calibrate_fusion.py` | 自动筛选高困惑度样本、独立划分拟合元融合权重、完整 `PipelineManifest` 与 Type-I FPR 硬门控 |
| **2a. 控制变量单模块消融** | `scripts/run_ablation.py` | 统一人工真值下的 E0–E5 与 Leave-One-Out 消融（输出 P/R/F1、碰撞数、自动放行与选择性风险） |
| **2b. 负控与端到端测试（CI）** | `tests/test_negative_controls.py` | 21 项结构、统计与模拟 Embedding 端到端单元测试（`NC01–NC10` + `R2/R3` 全覆盖） |
| **3. 简单匹配** | `scripts/match.py` | 一次性双表语义匹配 |
| **4. 缓存匹配** | `scripts/cached_match.py` | 候选库庞大（10W+）且需反复查询的场景 |
| **5. 实验与 A/B 对比模式** | `scripts/experiment.py`, `scripts/experiment_cross.py` | 系统探索 Top-K / 城市分治 / CrossEncoder 增益 |

---

## 仓库目录结构

```text
topo-er/
├── README.md                        # 英文主文档
├── README_CN.md                     # 中文文档（本文件）
├── AGENTS.md                        # 项目级 AI Agent 与研发规范手册
├── SKILL.md                         # Agent Skill 说明与变更日志
├── pyproject.toml                   # 标准打包配置与分组依赖（core / neural / osm / dev）
├── requirements.txt                 # 核心轻量依赖清单（CI 单一事实源）
├── DATA_LICENSE_ODbL.md             # 代码（Apache-2.0）与 OSM 衍生数据（ODbL 1.0）许可分离声明
├── configs/
│   ├── ontology_default.yaml        # 通用零售本体默认配置
│   ├── ontology_jiajiayue.yaml      # 家家悦/烟台领域本体配置示例（default_scope: 烟台市）
│   └── osm_yantai_topology.json     # 烟台市离线 OSM v2.0 拓扑先验（ODbL 1.0，详见 DATA_LICENSE_ODbL.md）
├── tests/
│   └── test_negative_controls.py    # 21 项负控、结构与模拟 E2E 单元测试
├── docs/
│   ├── DESIGN.md                    # v2.5 免地理编码架构设计文档与统计红线
│   ├── paper_draft_pathA.md         # 顶会论文大纲与多城市实验执行手册
│   └── paper_v1_draft.md            # 完整英文论文初稿（v2.5.0-research-freeze 对齐版）
└── scripts/
    ├── build_osm_topology.py        # 离线 OSM (.osm.pbf) v2.0 空间拓扑抽取器（保留真实 OSM ID 与多边形轮廓）
    ├── parse_entity.py              # 三段式门店名 + 中文地址要素解析（含拼音同音与可选 MGeo）
    ├── address_graph.py             # 稀疏 CSR 地理作用域规范地址图（IDF 2-hop/4-hop + 倒排索引 OSM）
    ├── inference_solver.py          # 解耦约束推断求解器（one_to_one / many_to_one / threshold）
    ├── match_structured.py          # v2.5 端到端结构化匹配与并排对比 Excel 导出
    ├── run_ablation.py              # 控制变量单模块消融评估脚本（E0–E5 与 Leave-One-Out）
    ├── calibrate_fusion.py          # 主动学习队列导出 & Split Conformal 校准器
    ├── match.py                     # 经典一次性匹配
    ├── cached_match.py              # 候选向量缓存匹配
    ├── experiment.py                # 配置空间实验脚本
    └── experiment_cross.py          # 分城市 BGE vs CrossEncoder 对比脚本
```

---

## 性能基准与实测演进

### 基准 1：跨行业门店—企业注册库对齐（3,681 门店 × 281K 企业）

| 方法 | Top-1 | Top-3 | Top-10 |
| :--- | :---: | :---: | :---: |
| BGE only（无城市过滤） | 3.9% | — | — |
| 城市分治 + BGE（269 城市） | 68.9% | 81.4% | 89.3% |
| 城市分治 + BGE（Top-10 城市） | 60.1% | 71.1% | 80.4% |
| **城市分治 + BGE + CrossEncoder（Top-10 城市）** | **73.9%** | **81.9%** | **86.6%** |

> 在 Top-10 城市子集上，CrossEncoder 精排平均带来 **+13.9pp** Top-1 提升（成都 +30.9pp、上海 +21.1pp、苏州 +17.5pp）。

### 基准 2：同品牌跨系统零售门店对齐演进（烟台 122 × 231，零硬编码）

| 演进阶段 | 端到端耗时 | CrossEncoder 计算量 | 高置信自动放行 | 待人工复核 | 真未匹配精准拦截 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phase 1（结构化+本体+全量 CE） | 160.6s | 1,403 对 | 84 / 122 (68.9%) | 34 | 4 / 4 |
| Phase 2（+ 规范地址图，关 CE） | 40.0s | 0 对 | 96 / 122 (78.7%) | 22 | 4 / 4 |
| **Phase 2.5（+ 拼音/AOI归并 + 级联精排）** | **36.6s（提速 4.4×）** | **120 对（仅 20 灰区行）** | **104 / 122 (85.2%)** | **14（复核减 59%）** | **4 / 4（100%）** |

---

## 设备与部署说明

- 自动检测 `cuda → mps → cpu`；`match_structured.py` 在 MPS / CUDA 上已默认开启 CrossEncoder **FP16** 加速与单次模型加载。
- 若迁移旧版 `match.py` / `cached_match.py` 至 CUDA 服务器，可将 `encode_texts()` 的 `batch_size=32` 调大至 `64+`，并将 `torch.mps.empty_cache()` 替换为 `torch.cuda.empty_cache()`。

## 延伸阅读与参考文献

- 架构设计与统计红线：[docs/DESIGN.md](docs/DESIGN.md)
- AI Agent 协作手册：[AGENTS.md](AGENTS.md)
- 论文草稿与大规模实验协议：[docs/paper_draft_pathA.md](docs/paper_draft_pathA.md)
- 核心参考模型与论文：`BAAI/bge-large-zh-v1.5`、`BAAI/bge-reranker-v2-m3`、阿里 `MGeo (GeoETA)`、百度 `ERNIE-GeoL (KDD 2022)`、`StructAM (LREC-COLING 2024)`、Amazon `Address Graph (SIGSPATIAL/EMNLP 2024)`、`ALER (PVLDB 2025)`、Split Conformal Prediction、Jin & Candès (`JMLR 2023`)。
