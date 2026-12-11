#!/usr/bin/env python3
"""
Active Learning Meta-Fusion & Split Conformal Prediction Calibrator
(Phase 3 of bge-entity-match).

References:
  - ALER (PVLDB 2025-2026): Active Learning Hybrid System for Entity Resolution
    (frozen bi-encoder features + uncertainty/confused-pair sampling + lightweight classifier).
  - Split Conformal Prediction (Angelopoulos & Bates / ER uncertainty bounds):
    distribution-free finite-sample guarantee that auto-accepted matches satisfy
    False Match Rate <= alpha (e.g., alpha = 0.02 -> <= 2% error SLA).

Usage:
  # 1. Export top-N most informative gray-zone pairs for quick human labeling (1=match, 0=non-match)
  python3 scripts/calibrate_fusion.py export-queue \
      --match-xlsx matched.xlsx --output al_queue.xlsx --n 20

  # 2. Fit L2-regularized meta-fusion weights + Conformal Prediction threshold from labeled file
  python3 scripts/calibrate_fusion.py fit \
      --labeled al_queue_labeled.xlsx --alpha 0.02 --output configs/calibrator.json
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd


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
    """Extract standardized feature matrix from match_structured output DataFrame."""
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
    """
    ALER-inspired uncertainty + diversity sampling:
    Prioritize gray-zone pairs (score near decision boundary, small margin, cross-district,
    or road-mismatch) while keeping a few confident negatives/positives for calibration balance.
    """
    scored = df.copy()
    scores = scored["综合匹配分"].apply(lambda v: _safe_float(v, 0.5))
    margins = scored["Top1_Top2分差"].apply(lambda v: _safe_float(v, 0.2)) if "Top1_Top2分差" in scored.columns else pd.Series(0.2, index=scored.index)

    # Uncertainty highest around 0.65 (boundary between unmatched & high confidence)
    boundary_unc = 1.0 - np.abs(scores - 0.65) * 2.5
    margin_unc = np.clip(0.20 - margins, 0.0, 0.20) * 3.0
    status_bonus = scored["匹配状态"].map({"中置信待复核": 0.6, "未匹配": 0.4, "高置信匹配": 0.0}).fillna(0.0)
    scored["_al_priority"] = boundary_unc + margin_unc + status_bonus

    # Pick 80% highest uncertainty + 20% stratified high-confidence anchors for calibration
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


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, lr: float = 0.2, steps: int = 1200) -> Tuple[np.ndarray, float]:
    """Dependency-free L2-regularized logistic regression via gradient descent."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    # Class balance weights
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


def conformal_auto_accept_threshold(probs: np.ndarray, y_true: np.ndarray, alpha: float = 0.02) -> Tuple[float, Dict[str, Any]]:
    """
    Split Conformal Prediction for precision-controlled auto-acceptance:
    Using negative examples (y=0) in calibration set, compute the (1 - alpha) finite-sample
    quantile of predicted match probabilities so P(accept | non-match) <= alpha.
    """
    neg_probs = np.sort(probs[y_true == 0])
    n_neg = len(neg_probs)
    if n_neg == 0:
        # Fallback when calibration set has no negatives
        return 0.85, {"n_neg_cal": 0, "note": "No negative samples in calibration; using conservative 0.85"}

    k = int(math.ceil((n_neg + 1) * (1.0 - alpha)))
    min_req_neg = int(math.ceil(1.0 / alpha)) - 1
    valid_bound = n_neg >= min_req_neg
    if not valid_bound or k > n_neg:
        # Finite-sample conformal guarantee requires n_neg >= ceil(1/alpha) - 1.
        # Fall back to conservative midpoint between max negative and median positive.
        pos_med = float(np.median(probs[y_true == 1])) if (y_true == 1).any() else 0.90
        q_hat = min(0.95, max(0.75, 0.5 * (float(neg_probs[-1]) + pos_med)))
    else:
        q_hat = float(neg_probs[k - 1])

    # Reject threshold strictly below accept_th to avoid inverted decision bands
    pos_probs = np.sort(probs[y_true == 1])
    raw_reject = max(0.25, min(0.55, float(pos_probs[0]) - 0.05)) if len(pos_probs) > 0 else 0.40
    reject_th = min(raw_reject, round(q_hat - 0.10, 4))

    stats = {
        "n_cal_total": int(len(y_true)),
        "n_pos_cal": int(y_true.sum()),
        "n_neg_cal": int(n_neg),
        "min_required_neg_for_alpha": min_req_neg,
        "valid_finite_sample_bound": valid_bound,
        "alpha": alpha,
        "max_neg_prob": round(float(neg_probs[-1]), 4),
        "min_pos_prob": round(float(pos_probs[0]), 4) if len(pos_probs) > 0 else None,
        "conformal_accept_th": round(q_hat, 4),
        "reject_th": round(reject_th, 4),
    }
    if not valid_bound:
        stats["warning"] = (
            f"n_neg_cal={n_neg} < {min_req_neg} required for alpha={alpha}; "
            "using conservative fallback threshold. Collect an independent random calibration set "
            "with >= ceil(1/alpha)-1 negatives for formal Conformal SLA."
        )
    return round(q_hat, 4), stats


def fit_and_save_calibrator(labeled_path: str, out_json: str, alpha: float = 0.02, label_col: str = "人工判定(1匹配/0不匹配)"):
    p = Path(labeled_path)
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    valid = df[df[label_col].notna() & (df[label_col].astype(str).str.strip() != "")].copy()
    y = valid[label_col].astype(int).values
    X = extract_feature_matrix(valid)

    # Standardize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xs = (X - mean) / std

    # 5-fold out-of-fold probabilities for unbiased conformal calibration
    n = len(y)
    oof_probs = np.zeros(n, dtype=np.float64)
    n_folds = min(5, max(2, int(min(y.sum(), (1 - y).sum()))))
    idx = np.arange(n)
    for f in range(n_folds):
        val_mask = (idx % n_folds) == f
        tr_mask = ~val_mask
        w_f, b_f = fit_logistic_l2(Xs[tr_mask], y[tr_mask], l2=1.5)
        oof_probs[val_mask] = _sigmoid(Xs[val_mask] @ w_f + b_f)

    # Fit final model on all labeled pairs
    w_all, b_all = fit_logistic_l2(Xs, y, l2=1.5)
    accept_th, stats = conformal_auto_accept_threshold(oof_probs, y, alpha=alpha)

    payload = {
        "feature_cols": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w_all.tolist(),
        "bias": b_all,
        "conformal_accept_th": accept_th,
        "reject_th": stats["reject_th"],
        "alpha": alpha,
        "calibration_stats": stats,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[Calibrator] Saved {out_json}")
    print(f"  Stats: {json.dumps(stats, ensure_ascii=False)}")
    print("  Learned feature weights:")
    for col, wt in zip(FEATURE_COLS, w_all):
        print(f"    {col}: {wt:+.4f}")


def predict_calibrated_prob(calibrator: Dict[str, Any], feat_vec: np.ndarray) -> float:
    mean = np.array(calibrator["mean"], dtype=np.float64)
    std = np.array(calibrator["std"], dtype=np.float64)
    w = np.array(calibrator["weights"], dtype=np.float64)
    b = float(calibrator["bias"])
    xs = (feat_vec - mean) / std
    return float(_sigmoid(np.dot(xs, w) + b))


def main():
    ap = argparse.ArgumentParser(description="Active Learning & Conformal Prediction Calibrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-queue", help="Export top-N uncertain pairs for active labeling")
    p_exp.add_argument("--match-xlsx", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--n", type=int, default=20)

    p_fit = sub.add_parser("fit", help="Fit meta-fusion classifier + Conformal threshold")
    p_fit.add_argument("--labeled", required=True)
    p_fit.add_argument("--label-col", default="人工判定(1匹配/0不匹配)")
    p_fit.add_argument("--alpha", type=float, default=0.02, help="Target false-accept error bound (default 0.02)")
    p_fit.add_argument("--output", required=True)

    args = ap.parse_args()
    if args.cmd == "export-queue":
        export_al_queue(args.match_xlsx, args.output, n=args.n)
    elif args.cmd == "fit":
        fit_and_save_calibrator(args.labeled, args.output, alpha=args.alpha, label_col=args.label_col)


if __name__ == "__main__":
    main()
