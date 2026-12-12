#!/usr/bin/env python3
"""
Active Learning Meta-Fusion & Split Conformal Prediction Calibrator (TopoER).

Statistical Integrity Guardrails (P0-01 / P0-02):
  1. Strict separation between model-training split (D_tr) and independent random
     calibration split (D_cal): the deployed model is IDENTICAL to the model scored on D_cal.
  2. Strict Type-I False-Positive Rate (FPR) guarantee among non-matches:
     requires n_neg_cal >= ceil(1 / alpha) - 1, uses strict '>' acceptance (tie-safe)
     without threshold rounding that could violate the finite-sample rank bound.
  3. Hard validity gate: if sample size is insufficient, thresholds are inverted, or
     calibration split is non-independent, `conformal_sla_enabled` is set to False and
     downstream inference MUST refuse Conformal SLA auto-acceptance.

Usage:
  # 1. Export top-N uncertain pairs for labeling
  python3 scripts/calibrate_fusion.py export-queue \
      --match-xlsx matched.xlsx --output al_queue.xlsx --n 20

  # 2. Fit meta-fusion model on --train-labeled and calibrate on INDEPENDENT --cal-labeled
  python3 scripts/calibrate_fusion.py fit \
      --train-labeled train_labeled.xlsx \
      --cal-labeled random_cal_labeled.xlsx \
      --alpha 0.02 \
      --output configs/calibrator.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd


FEATURE_VERSION = "v2.5"

REQUIRED_MANIFEST_KEYS = (
    "model",
    "reranker",
    "rerank_mode",
    "solver",
    "ontology_hash",
    "osm_scope",
    "osm_sha256",
    "topk_district",
    "topk_global",
    "unmatch_th",
    "feature_version",
)

FEATURE_COLS = [
    "槽位结构分",
    "图结构分",
    "BGE全文本分",
    "BGE纯地址分",
    "CE全文本分",
    "是否同区县_num",
    "Top1_Top2分差",
]


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def extract_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract feature matrix from match_structured output DataFrame."""
    X = np.zeros((len(df), len(FEATURE_COLS)), dtype=np.float64)
    for i, (_, r) in enumerate(df.iterrows()):
        X[i, 0] = _safe_float(r.get("槽位结构分", 0.0))
        X[i, 1] = _safe_float(r.get("图结构分", 0.0))
        X[i, 2] = _safe_float(r.get("BGE全文本分", r.get("综合匹配分", 0.0)))
        X[i, 3] = _safe_float(r.get("BGE纯地址分", r.get("综合匹配分", 0.0)))
        X[i, 4] = _safe_float(r.get("CE全文本分", 0.0))
        same_d = r.get("是否同区县_num", None)
        if same_d is None or str(same_d).strip() == "":
            qd = str(r.get("Query区县", "")).strip()
            cd = str(r.get("Candidate区县", "")).strip()
            X[i, 5] = 1.0 if (qd and cd and qd == cd) else 0.0
        else:
            X[i, 5] = _safe_float(same_d)
        X[i, 6] = _safe_float(r.get("Top1_Top2分差", 0.15))
    return X


def select_active_learning_queue(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """ALER-inspired uncertainty sampling for meta-fusion training (NOT for Conformal calibration)."""
    scored = df.copy()
    scores = scored["综合匹配分"].apply(lambda v: _safe_float(v, 0.5))
    margins = (
        scored["Top1_Top2分差"].apply(lambda v: _safe_float(v, 0.2))
        if "Top1_Top2分差" in scored.columns
        else pd.Series(0.2, index=scored.index)
    )
    boundary_unc = 1.0 - np.abs(scores - 0.65) * 2.5
    margin_unc = np.clip(0.20 - margins, 0.0, 0.20) * 3.0
    status_bonus = scored["匹配状态"].map({"中置信待复核": 0.6, "未匹配": 0.4, "高置信匹配": 0.0}).fillna(0.0)
    scored["_al_priority"] = boundary_unc + margin_unc + status_bonus

    n_unc = max(1, int(round(n * 0.8)))
    n_anc = max(0, n - n_unc)
    top_unc = scored.sort_values("_al_priority", ascending=False).head(n_unc)
    rem = scored.drop(index=top_unc.index)
    anchors = rem[rem["匹配状态"] == "高置信匹配"].head(n_anc) if n_anc > 0 else rem.head(0)

    queue = pd.concat([top_unc, anchors], axis=0).drop(columns=["_al_priority"])
    queue.insert(0, "人工判定(1匹配/0不匹配)", "")
    return queue


def export_al_queue(match_xlsx: str, out_xlsx: str, n: int = 20):
    df = pd.read_excel(match_xlsx, sheet_name="匹配明细")
    queue = select_active_learning_queue(df, n=n)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "主动学习待标注队列"
    ws.append(list(queue.columns))
    for _, row in queue.iterrows():
        ws.append([None if pd.isna(v) else v for v in row.tolist()])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    label_fill = PatternFill("solid", fgColor="FFF2CC")
    header_font = Font(name="PingFang SC", size=10, bold=True, color="FFFFFF")
    ws.freeze_panes = "D2"
    ws.row_dimensions[1].height = 26
    for c in range(1, ws.max_column + 1):
        cell = ws.cell(1, c)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 1).fill = label_fill
        ws.cell(r, 1).alignment = Alignment(horizontal="center", vertical="center")
    wb.save(out_xlsx)
    print(f"[AL] Exported {len(queue)} informative pairs to {out_xlsx}")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.5, lr: float = 0.2, steps: int = 1200) -> Tuple[np.ndarray, float]:
    """Dependency-free L2-regularized logistic regression via gradient descent."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    n_pos = max(1.0, float(y.sum()))
    n_neg = max(1.0, float(n - y.sum()))
    sw = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    for _ in range(steps):
        p = _sigmoid(X @ w + b)
        err = (p - y) * sw
        grad_w = (X.T @ err) / n + (l2 / n) * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, float(b)


def conformal_fpr_threshold(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.02,
    independent_cal_split: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Split Conformal Prediction for Type-I False-Positive Rate (FPR <= alpha) among non-matches.
    Accept rule: p_cal > q_hat (strict '>' for tie-safety; no rounding of q_hat).
    If finite-sample validity conditions fail, returns (None, stats) with conformal_sla_enabled=False.
    """
    neg_probs = np.sort(cal_probs[cal_y == 0])
    pos_probs = np.sort(cal_probs[cal_y == 1])
    n_neg = int(len(neg_probs))
    min_req_neg = int(math.ceil(1.0 / alpha)) - 1
    k = int(math.ceil((n_neg + 1) * (1.0 - alpha)))

    valid_bound = independent_cal_split and (n_neg >= min_req_neg) and (1 <= k <= n_neg)
    if not valid_bound:
        return None, {
            "conformal_sla_enabled": False,
            "independent_cal_split": independent_cal_split,
            "n_cal_total": int(len(cal_y)),
            "n_pos_cal": int(len(pos_probs)),
            "n_neg_cal": n_neg,
            "min_required_neg_for_alpha": min_req_neg,
            "alpha": alpha,
            "risk_metric": "Type-I FPR among non-matches: P(accept | y=0) <= alpha",
            "conformal_accept_th": None,
            "reject_th": None,
            "reason": (
                f"Cannot certify Split Conformal FPR <= {alpha}: "
                f"independent_cal_split={independent_cal_split}, "
                f"n_neg_cal={n_neg} < required {min_req_neg}."
            ),
        }

    # Exact unrounded order statistic (tie-safe when paired with strict '>' acceptance)
    q_hat = float(neg_probs[k - 1])
    raw_reject = max(0.20, min(0.50, float(pos_probs[0]) - 0.05)) if len(pos_probs) > 0 else 0.35
    reject_th = min(raw_reject, q_hat - 0.05)
    inverted = not (q_hat > reject_th)

    stats = {
        "conformal_sla_enabled": not inverted,
        "independent_cal_split": True,
        "n_cal_total": int(len(cal_y)),
        "n_pos_cal": int(len(pos_probs)),
        "n_neg_cal": n_neg,
        "min_required_neg_for_alpha": min_req_neg,
        "alpha": alpha,
        "risk_metric": "Type-I FPR among non-matches: P(accept | y=0) <= alpha",
        "accept_operator": ">",
        "max_neg_prob": float(neg_probs[-1]),
        "min_pos_prob": float(pos_probs[0]) if len(pos_probs) > 0 else None,
        "conformal_accept_th": None if inverted else q_hat,
        "reject_th": None if inverted else reject_th,
    }
    if inverted:
        stats["reason"] = f"Inverted thresholds detected (accept_th={q_hat} <= reject_th={reject_th}); SLA disabled."
    return (None if inverted else q_hat), stats


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_pair_keys(df: pd.DataFrame) -> Set[str]:
    """Build canonical pair identity keys to detect train/cal leakage even across renamed files."""
    keys: Set[str] = set()
    has_ids = ("Query编码" in df.columns) and ("Candidate编码" in df.columns)
    for idx, r in df.iterrows():
        if has_ids:
            qid = str(r.get("Query编码", "")).strip()
            cid = str(r.get("Candidate编码", "")).strip()
            if qid or cid:
                keys.add(f"id:{qid}||{cid}")
                continue
        sig = "|".join(
            str(r.get(c, "")).strip()
            for c in ("Query门店名称", "Candidate门店名称", "Query地址", "Candidate地址", "槽位结构分", "综合匹配分")
            if c in df.columns
        )
        keys.add(f"sig:{sig or idx}")
    return keys


def validate_calibrator(
    calibrator: Dict[str, Any],
    runtime_fingerprint: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Hard fail-closed runtime gate before allowing CERTIFIED_ACCEPT in inference (R2-03)."""
    if not isinstance(calibrator, dict):
        return False, "Calibrator payload is not a valid JSON object."
    if not calibrator.get("conformal_sla_enabled", False):
        return False, calibrator.get("calibration_stats", {}).get("reason", "conformal_sla_enabled is False.")
    stats = calibrator.get("calibration_stats", {})
    if not stats.get("independent_cal_split", False):
        return False, "Calibration set was not an independent random split."
    if int(stats.get("train_cal_overlap", 0)) > 0:
        return False, f"Data leakage detected: train_cal_overlap={stats.get('train_cal_overlap')} > 0."
    tr_hash = stats.get("train_file_sha256")
    cal_hash = stats.get("cal_file_sha256")
    if tr_hash and cal_hash and tr_hash == cal_hash:
        return False, "Data leakage detected: train_file_sha256 equals cal_file_sha256."
    if calibrator.get("feature_cols") and list(calibrator["feature_cols"]) != FEATURE_COLS:
        return False, "Feature contract mismatch between calibrator and runtime."
    alpha = float(calibrator.get("alpha", 0.02))
    min_req = int(math.ceil(1.0 / alpha)) - 1
    n_neg = int(stats.get("n_neg_cal", 0))
    if n_neg < min_req:
        return False, f"Insufficient negative calibration samples: n_neg_cal={n_neg} < {min_req} for alpha={alpha}."
    acc_th = calibrator.get("conformal_accept_th")
    rej_th = calibrator.get("reject_th")
    if acc_th is None or rej_th is None or not (float(acc_th) > float(rej_th)):
        return False, f"Invalid or inverted thresholds: accept_th={acc_th}, reject_th={rej_th}."
    if runtime_fingerprint is not None:
        cal_fp = calibrator.get("pipeline_fingerprint")
        if not isinstance(cal_fp, dict) or not cal_fp:
            return False, "Calibrator missing required pipeline_fingerprint binding."
        missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in cal_fp]
        if missing:
            return False, f"Calibrator pipeline_fingerprint missing required keys: {missing}."
        mismatches = []
        for k in REQUIRED_MANIFEST_KEYS:
            if k in runtime_fingerprint and cal_fp[k] != runtime_fingerprint[k]:
                mismatches.append(f"{k}: cal={cal_fp[k]!r} vs runtime={runtime_fingerprint[k]!r}")
        if mismatches:
            return False, "Pipeline fingerprint mismatch (" + "; ".join(mismatches) + ")."
    return True, "OK"


def _load_labeled(path: str, label_col: str) -> Tuple[np.ndarray, np.ndarray, Set[str]]:
    p = Path(path)
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    valid = df[df[label_col].notna() & (df[label_col].astype(str).str.strip() != "")].copy()
    return extract_feature_matrix(valid), valid[label_col].astype(int).values, _extract_pair_keys(valid)


def fit_and_save_calibrator(
    train_path: str,
    cal_path: str,
    out_json: str,
    alpha: float = 0.02,
    label_col: str = "人工判定(1匹配/0不匹配)",
    pipeline_fingerprint: Optional[Dict[str, Any]] = None,
):
    """
    Strictly separate model training (train_path) and Conformal calibration (cal_path).
    Standardization stats (mean, std) and logistic weights (w, b) are fit ONLY on train_path,
    then frozen and evaluated on the independent cal_path.
    Verifies file SHA-256 and pair-key disjointness (fail-closed on any leakage).
    """
    tr_hash = _sha256_file(train_path)
    cal_hash = _sha256_file(cal_path)
    same_file = (Path(train_path).resolve() == Path(cal_path).resolve()) or (tr_hash == cal_hash)

    X_tr, y_tr, tr_keys = _load_labeled(train_path, label_col)
    X_cal, y_cal, cal_keys = _load_labeled(cal_path, label_col)
    overlap_count = len(tr_keys & cal_keys)
    is_independent = (not same_file) and (overlap_count == 0)

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std < 1e-6] = 1.0

    X_tr_s = (X_tr - mean) / std
    X_cal_s = (X_cal - mean) / std

    w, b = fit_logistic_l2(X_tr_s, y_tr, l2=1.5)
    cal_probs = _sigmoid(X_cal_s @ w + b)
    accept_th, stats = conformal_fpr_threshold(
        cal_probs, y_cal, alpha=alpha, independent_cal_split=is_independent
    )
    stats["train_file_sha256"] = tr_hash
    stats["cal_file_sha256"] = cal_hash
    stats["train_cal_overlap"] = overlap_count
    if not is_independent:
        stats["reason"] = (
            f"Train/calibration split is NOT independent (same_file={same_file}, "
            f"train_cal_overlap={overlap_count}); Conformal SLA disabled."
        )

    payload = {
        "schema_version": "2.1",
        "conformal_sla_enabled": stats["conformal_sla_enabled"],
        "feature_cols": FEATURE_COLS,
        "pipeline_fingerprint": pipeline_fingerprint or {},
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
        "bias": b,
        "conformal_accept_th": accept_th,
        "reject_th": stats["reject_th"],
        "accept_operator": ">",
        "alpha": alpha,
        "calibration_stats": stats,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[Calibrator] Saved {out_json} | SLA enabled={payload['conformal_sla_enabled']}")
    print(f"  Stats: {json.dumps(stats, ensure_ascii=False)}")


def predict_calibrated_prob(calibrator: Dict[str, Any], feat_vec: np.ndarray) -> float:
    mean = np.array(calibrator["mean"], dtype=np.float64)
    std = np.array(calibrator["std"], dtype=np.float64)
    w = np.array(calibrator["weights"], dtype=np.float64)
    b = float(calibrator["bias"])
    xs = (feat_vec - mean) / std
    return float(_sigmoid(np.dot(xs, w) + b))


def main():
    ap = argparse.ArgumentParser(description="Active Learning & Split Conformal Prediction Calibrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-queue", help="Export top-N uncertain pairs for training-set labeling")
    p_exp.add_argument("--match-xlsx", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--n", type=int, default=20)

    p_fit = sub.add_parser("fit", help="Fit meta-fusion on --train-labeled and calibrate on --cal-labeled")
    p_fit.add_argument("--train-labeled", required=True, help="Labeled training split for meta-fusion weights")
    p_fit.add_argument("--cal-labeled", required=True, help="Independent random hold-out calibration split")
    p_fit.add_argument("--manifest", default=None, help="Path to *.manifest.json emitted by match_structured.py")
    p_fit.add_argument("--label-col", default="人工判定(1匹配/0不匹配)")
    p_fit.add_argument("--alpha", type=float, default=0.02, help="Target Type-I FPR bound among non-matches")
    p_fit.add_argument("--output", required=True)

    args = ap.parse_args()
    if args.cmd == "export-queue":
        export_al_queue(args.match_xlsx, args.output, n=args.n)
    elif args.cmd == "fit":
        fp = None
        if args.manifest and Path(args.manifest).exists():
            with open(args.manifest, "r", encoding="utf-8") as mf:
                fp = json.load(mf)
        fit_and_save_calibrator(
            args.train_labeled, args.cal_labeled, args.output,
            alpha=args.alpha, label_col=args.label_col, pipeline_fingerprint=fp,
        )


if __name__ == "__main__":
    main()
