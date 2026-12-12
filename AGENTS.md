# AGENTS.md — TopoER (topprismdata/topo-er) 开发与协作手册

本文件为 `topprismdata/topo-er`（原 `bge-entity-match`）仓库的项目级记忆与工程约束，所有承接本仓库开发、实验与数据匹配任务的 AI Agent 与研究者必须遵守。

---

## 1. 核心开发原则

1. **配置优先于代码（Configuration over Code）**：
   - 严禁在 Python 脚本中硬编码列名、文件路径或特定客户/城市名称。
   - 新零售品牌或新城市的子品牌前缀、区划更名、道路别名一律写入 `configs/ontology_<domain>.yaml`，通过 `--ontology` 传入。
2. **离线安全运行**：
   - 运行任何 BGE / CrossEncoder 脚本前，确保设置 `HF_HUB_OFFLINE=1` 和 `TOKENIZERS_PARALLELISM=false`（脚本内已做默认保护，命令行显式传入更稳妥）。
   - Mac Apple Silicon (MPS) 环境下，CrossEncoder 必须开启 `dtype=torch.float16` 与 `batch_size=16~32`，避免 FP32 触发内存 swap。
3. **Geocoding-Free 原则**：
   - 不推荐对非精确中文地址（乡镇驻地、缺门牌道路）强行调用外部地理编码 API 并施加距离硬阈值（会引入静默质心退化偏差）。
   - 优先使用 `scripts/match_structured.py`（结构化槽位 + 规范地址图 + 级联精排 + 匈牙利 1-to-1）。

---

## 2. 推荐运行方式

### 2.1 结构化零售门店匹配（v2.5.0-research-freeze 默认）
```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 scripts/match_structured.py \
  --query <query.xlsx> --q-sheet <Sheet> \
  --candidates <cand.xlsx> --c-sheet <Sheet> \
  --q-id <ID列> --q-name <名称列> [--q-name2 <高德名称列>] \
  --q-addr <地址列> [--q-addr2 <高德地址列>] [--q-district <区县列>] [--q-city <城市列>] [--q-town <乡镇列>] \
  --c-id <ID列> --c-name <名称列> --c-addr <地址列> [--c-district <区县列>] [--c-city <城市列>] \
  --ontology configs/ontology_default.yaml \
  --solver one_to_one \
  --rerank-mode cascade \
  --output <output.xlsx>
```
> 运行后会自动生成 `<output.xlsx>.manifest.json`（完整 `PipelineManifest`，供校准器强指纹绑定）。

### 2.2 主动学习与共形预测校准（严格独立划分 + Manifest 绑定）
```bash
# 导出高不确定性待标注队列（仅用于训练集标注，严禁充当校准集）
python3 scripts/calibrate_fusion.py export-queue --match-xlsx <output.xlsx> --output al_queue.xlsx --n 20

# 在 --train-labeled 拟合元融合器，并在独立随机 --cal-labeled 计算 Split Conformal 阈值（n_neg_cal >= ceil(1/alpha)-1）
python3 scripts/calibrate_fusion.py fit \
  --train-labeled <train_labeled.xlsx> \
  --cal-labeled <random_cal_labeled.xlsx> \
  --manifest <output.xlsx>.manifest.json \
  --alpha 0.02 --output configs/calibrator.json
```

### 2.3 测试与受控消融
```bash
# 运行全部 21 项负控与端到端单元测试（无需 torch/GPU）
python3 -W error -m compileall -q scripts tests && pytest -v tests/
```

---

## 3. 交付与实验硬性约束

- **输出排版规范**：人工核验 Excel 必须采用**并排对比布局**（Query 名称 / Candidate 名称紧邻，Query 地址 / Candidate 地址紧邻，紧跟 `结构化槽位命中证据` 与 `复核说明`），便于一眼人工抽查。
- **不覆盖原始数据**：输出文件必须另存为新文件名，严禁原地覆盖客户原始 Excel。
- **论文实验防泄露红线**：详见 [docs/paper_draft_pathA.md](docs/paper_draft_pathA.md) 第 5.4 节——严禁把主动学习采样集直接作为 Split Conformal 校准集，严禁将校准集混入测试集汇报指标。
- **隐私与脱敏**：严禁将包含真实客户手机号、联系人姓名、未脱敏原始门店明细表的文件提交至 GitHub 公共仓库。
