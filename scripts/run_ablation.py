#!/usr/bin/env python3
"""
Controlled Single-Module Ablation Harness for TopoER (P1-08).

Evaluates progressive additions (E0 -> E5) AND leave-one-out removals on the SAME
frozen parsed entities, BGE embeddings, and audited ground-truth pairs:
  E0: Pure lexical similarity (SequenceMatcher on name+addr, greedy N:1)
  E1: Dual-channel BGE only (greedy N:1)
  E2: BGE + Structured Slot Alignment (greedy N:1)
  E3: BGE + Slot + Canonical Address Graph without OSM (greedy N:1)
  E4: BGE + Slot + Canonical Address Graph + OSM/QSR v2.0 (greedy N:1)
  E5: E4 + Hungarian 1-to-1 Constrained Inference (Full TopoER fast)
  LOO (-Graph): Full TopoER with AddressGraph & OSM disabled
  LOO (-OSM):   Full TopoER with OSM/QSR disabled (keeps AddressGraph)

Reports strict pairwise Precision / Recall / F1, Auto-Accept count, Auto-Accept errors,
1-to-1 collision count, and exact row-level flip audit (Fixed vs. Broken by OSM/Graph).
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import difflib
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from address_graph import AddressGraph
from inference_solver import solve_assignment
from match_structured import encode_bge, load_table, norm_id, parse_dataframe
from parse_entity import AddressParser, compute_slot_alignment, load_ontology, normalize_district


def evaluate_predictions(
    assigned: Dict[int, Optional[int]],
    fused_mat: np.ndarray,
    slot_mat: np.ndarray,
    q_parsed: List[dict],
    c_parsed: List[dict],
    gt_map: Dict[int, str],
    unmatch_th: float,
    high_th: float,
) -> Dict[str, object]:
    """Strict pairwise Ground-Truth Accuracy (P/R/F1) + Selective Risk (Heuristic Auto-Accept)."""
    tp = fp = fn = tn = 0
    auto_accept = auto_err = 0
    cand_counts: Dict[str, int] = {}
    pred_map: Dict[int, str] = {}

    for qi, qp in enumerate(q_parsed):
        qrow = qp["orig_row"]
        if qrow not in gt_map:
            continue
        gt_cid = gt_map[qrow]
        ci = assigned.get(qi)
        pred_cid = c_parsed[ci]["id"] if ci is not None else ""
        pred_map[qrow] = pred_cid

        if pred_cid:
            cand_counts[pred_cid] = cand_counts.get(pred_cid, 0) + 1

        if gt_cid == "":
            if pred_cid == "":
                tn += 1
            else:
                fp += 1
        else:
            if pred_cid == gt_cid:
                tp += 1
            elif pred_cid == "":
                fn += 1
            else:
                fp += 1
                fn += 1

        # Replicate heuristic auto-accept gate (same-district + high score + margin >= 0.08)
        if ci is not None:
            cp = c_parsed[ci]
            same_d = (qp["dist"] == cp["dist"]) or (not qp["dist"]) or (not cp["dist"])
            sc = float(fused_mat[qi, ci])
            sl = float(slot_mat[qi, ci])
            row = fused_mat[qi]
            order = np.argsort(-row)
            alt_ci = int(order[0]) if int(order[0]) != ci else (int(order[1]) if len(order) > 1 else ci)
            margin_ok = not (alt_ci != ci and float(row[alt_ci]) >= unmatch_th and (sc - float(row[alt_ci])) < 0.08)
            is_auto = same_d and margin_ok and (sc >= high_th or (sl >= 0.45 and sc >= unmatch_th + 0.12))
            if is_auto:
                auto_accept += 1
                if pred_cid != gt_cid:
                    auto_err += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    collisions = sum(v - 1 for v in cand_counts.values() if v > 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "collisions": collisions,
        "auto_accept": auto_accept,
        "auto_err": auto_err,
        "pred_map": pred_map,
    }


def main():
    ap = argparse.ArgumentParser(description="TopoER Controlled Single-Module Ablation Harness")
    ap.add_argument("--query", required=True)
    ap.add_argument("--q-sheet", default=None)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--c-sheet", default=None)
    ap.add_argument("--q-id", required=True)
    ap.add_argument("--q-name", required=True)
    ap.add_argument("--q-name2", default=None)
    ap.add_argument("--q-addr", required=True)
    ap.add_argument("--q-addr2", default=None)
    ap.add_argument("--q-district", default=None)
    ap.add_argument("--q-city", default=None)
    ap.add_argument("--q-town", default=None)
    ap.add_argument("--c-id", required=True)
    ap.add_argument("--c-name", required=True)
    ap.add_argument("--c-addr", required=True)
    ap.add_argument("--c-district", default=None)
    ap.add_argument("--c-city", default=None)
    ap.add_argument("--ontology", default=None)
    ap.add_argument("--osm-topology", default=None)
    ap.add_argument("--gt-xlsx", required=True, help="Audited Excel workbook with Query行号 & Candidate编码 columns")
    ap.add_argument("--gt-sheet", default="匹配明细")
    ap.add_argument("--gt-overrides", default="", help="Optional comma-separated audited overrides, e.g. '74:TRUE_CID'")
    ap.add_argument("--model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--unmatch-th", type=float, default=None)
    args = ap.parse_args()

    t0 = time.time()
    ontology = load_ontology(args.ontology)
    weights = ontology.get("weights", {})
    thresholds = ontology.get("thresholds", {})
    unmatch_th = float(args.unmatch_th if args.unmatch_th is not None else thresholds.get("unmatched", 0.62))
    high_th = float(thresholds.get("high_confidence", 0.76))

    q_df = load_table(args.query, args.q_sheet)
    c_df_raw = load_table(args.candidates, args.c_sheet)
    c_df_raw["_norm_id"] = c_df_raw[args.c_id].apply(norm_id)
    c_df = c_df_raw.drop_duplicates(subset=["_norm_id"], keep="first").reset_index(drop=True)

    # Load unified ground truth map: Query行号 -> GT Candidate编码 ("" for true non-match)
    gt_df = pd.read_excel(args.gt_xlsx, sheet_name=args.gt_sheet)
    gt_map: Dict[int, str] = {}
    for _, r in gt_df.iterrows():
        qrow = int(r["Query行号"])
        cid = norm_id(r.get("Candidate编码", ""))
        gt_map[qrow] = cid
    if args.gt_overrides.strip():
        for tok in args.gt_overrides.split(","):
            if ":" in tok:
                k_s, v_s = tok.split(":", 1)
                gt_map[int(k_s.strip())] = v_s.strip()

    known_districts = set()
    if args.q_district and args.q_district in q_df.columns:
        known_districts.update(normalize_district(v, ontology) for v in q_df[args.q_district].dropna().unique())
    if args.c_district and args.c_district in c_df.columns:
        known_districts.update(normalize_district(v, ontology) for v in c_df[args.c_district].dropna().unique())
    known_districts.discard("")
    known_dist_list = sorted(known_districts)
    strip_prefixes = list(ontology.get("region_prefixes", [])) + known_dist_list

    addr_parser = AddressParser(ontology, known_dist_list, use_mgeo=False)
    q_parsed = parse_dataframe(
        q_df, args.q_id, args.q_name, args.q_addr, args.q_district,
        ontology, addr_parser, known_dist_list,
        name2_col=args.q_name2, addr2_col=args.q_addr2, town_col=args.q_town, city_col=args.q_city,
    )
    c_parsed = parse_dataframe(
        c_df, args.c_id, args.c_name, args.c_addr, args.c_district,
        ontology, addr_parser, known_dist_list, city_col=args.c_city,
    )
    n_q, n_c = len(q_parsed), len(c_parsed)

    # Deduplicate exact duplicate query IDs consistently
    seen_q: Dict[str, int] = {}
    is_q_dup: List[bool] = []
    unique_q_idx: List[int] = []
    for qi, qp in enumerate(q_parsed):
        qid = qp["id"]
        if qid and qid in seen_q:
            is_q_dup.append(True)
        else:
            if qid:
                seen_q[qid] = qi
            is_q_dup.append(False)
            unique_q_idx.append(qi)

    def _expand_dups(assign: Dict[int, Optional[int]]) -> Dict[int, Optional[int]]:
        out = dict(assign)
        for qi in range(n_q):
            if is_q_dup[qi]:
                out[qi] = out[seen_q[q_parsed[qi]["id"]]]
        return out

    # Compute frozen feature matrices once
    print(f"[Ablation] Encoding BGE once for {n_q}x{n_c}...", file=sys.stderr)
    all_texts = (
        [p["full_txt"] for p in q_parsed]
        + [p["full_txt"] for p in c_parsed]
        + [p["pure_addr_txt"] for p in q_parsed]
        + [p["pure_addr_txt"] for p in c_parsed]
    )
    all_embs = encode_bge(all_texts, args.model)
    sim_full = np.dot(all_embs[:n_q], all_embs[n_q : n_q + n_c].T)
    sim_addr = np.dot(all_embs[n_q + n_c : 2 * n_q + n_c], all_embs[2 * n_q + n_c :].T)

    # E0 lexical matrix
    lex_mat = np.zeros((n_q, n_c), dtype=np.float64)
    for qi, qp in enumerate(q_parsed):
        qs = f"{qp['raw_name']} {qp['raw_addr']}"
        for ci, cp in enumerate(c_parsed):
            cs = f"{cp['raw_name']} {cp['raw_addr']}"
            lex_mat[qi, ci] = difflib.SequenceMatcher(None, qs, cs).ratio()

    # Slot matrix & same_dist matrix
    slot_mat = np.zeros((n_q, n_c), dtype=np.float64)
    same_dist_mat = np.zeros((n_q, n_c), dtype=np.float64)
    for qi in range(n_q):
        for ci in range(n_c):
            sl_s, _ = compute_slot_alignment(q_parsed[qi], c_parsed[ci])
            slot_mat[qi, ci] = sl_s
            if q_parsed[qi]["dist"] and q_parsed[qi]["dist"] == c_parsed[ci]["dist"]:
                same_dist_mat[qi, ci] = 1.0

    # Graphs: without OSM vs with OSM
    g_no_osm = AddressGraph(q_parsed, c_parsed, osm_topology_path=None, strip_prefixes=strip_prefixes)
    g_with_osm = AddressGraph(q_parsed, c_parsed, osm_topology_path=args.osm_topology, strip_prefixes=strip_prefixes)
    gsim_no_osm = g_no_osm.get_similarity_matrix()
    gsim_with_osm = g_with_osm.get_similarity_matrix()

    w_sl = float(weights.get("fast_slot", 0.45))
    w_bf = float(weights.get("fast_bge_full", 0.30))
    w_ba = float(weights.get("fast_bge_addr", 0.25))
    w_gr = float(weights.get("fast_graph", 0.12))
    w_db = float(weights.get("same_district_bonus", 0.02))

    bge_only = np.clip(0.55 * np.maximum(0.0, sim_full) + 0.45 * np.maximum(0.0, sim_addr), 0.0, 1.0)
    bge_slot = np.clip(w_sl * slot_mat + w_bf * np.maximum(0.0, sim_full) + w_ba * np.maximum(0.0, sim_addr), 0.0, 1.0) + w_db * same_dist_mat
    bge_slot_g = np.clip(w_sl * slot_mat + w_bf * np.maximum(0.0, sim_full) + w_ba * np.maximum(0.0, sim_addr) + w_gr * gsim_no_osm, 0.0, 1.0) + w_db * same_dist_mat
    bge_slot_gosm = np.clip(w_sl * slot_mat + w_bf * np.maximum(0.0, sim_full) + w_ba * np.maximum(0.0, sim_addr) + w_gr * gsim_with_osm, 0.0, 1.0) + w_db * same_dist_mat

    arms: List[Tuple[str, np.ndarray, float, str]] = [
        ("E0: Lexical SequenceMatcher (N:1)", lex_mat, 0.45, "many_to_one"),
        ("E1: Dual-Channel BGE Only (N:1)", bge_only, 0.72, "many_to_one"),
        ("E2: BGE + Structured Slot (N:1)", bge_slot, unmatch_th, "many_to_one"),
        ("E3: E2 + AddressGraph (no OSM, N:1)", bge_slot_g, unmatch_th, "many_to_one"),
        ("E4: E3 + OSM/QSR v2.0 (N:1)", bge_slot_gosm, unmatch_th, "many_to_one"),
        ("E5: Full TopoER (1:1 Hungarian)", bge_slot_gosm, unmatch_th, "one_to_one"),
        ("LOO (-Graph & -OSM, 1:1)", bge_slot, unmatch_th, "one_to_one"),
        ("LOO (-OSM only, 1:1)", bge_slot_g, unmatch_th, "one_to_one"),
    ]

    zero_slot = np.zeros_like(slot_mat)
    results = {}
    print("\n| Arm | TP | FP | FN | TN | Precision | Recall | F1 | Collisions | Auto-Accept | Auto-Err |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, mat, th, solver_mode in arms:
        assign = _expand_dups(solve_assignment(mat, unique_q_idx, th, mode=solver_mode))
        # Pure lexical (E0) and pure BGE (E1) must NOT use slot_mat in their auto-accept gate
        arm_slot = zero_slot if (name.startswith("E0:") or name.startswith("E1:")) else slot_mat
        ev = evaluate_predictions(assign, mat, arm_slot, q_parsed, c_parsed, gt_map, th, high_th)
        results[name] = ev
        print(
            f"| {name} | {ev['tp']} | {ev['fp']} | {ev['fn']} | {ev['tn']} | "
            f"{ev['precision']:.2%} | {ev['recall']:.2%} | {ev['f1']:.2%} | "
            f"{ev['collisions']} | {ev['auto_accept']} | {ev['auto_err']} |"
        )

    # Row-level flip audit: LOO (-OSM) vs E5 (Full TopoER + OSM/QSR)
    p_no_osm = results["LOO (-OSM only, 1:1)"]["pred_map"]
    p_full = results["E5: Full TopoER (1:1 Hungarian)"]["pred_map"]
    fixed_by_osm = []
    broken_by_osm = []
    for qrow, gt_cid in sorted(gt_map.items()):
        ok_before = (p_no_osm.get(qrow, "") == gt_cid)
        ok_after = (p_full.get(qrow, "") == gt_cid)
        if not ok_before and ok_after:
            fixed_by_osm.append(qrow)
        elif ok_before and not ok_after:
            broken_by_osm.append(qrow)

    print(
        f"\n[OSM Flip Audit] Fixed by OSM/QSR: {len(fixed_by_osm)} rows {fixed_by_osm} | "
        f"Broken by OSM/QSR: {len(broken_by_osm)} rows {broken_by_osm} | "
        f"Elapsed: {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
