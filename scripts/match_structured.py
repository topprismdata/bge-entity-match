#!/usr/bin/env python3
"""
Structured Entity Matching Pipeline (bge-entity-match Phase 1).

Pipeline:
  1. Configurable YAML ontology normalization (brand noise, subbrands, district/road aliases)
  2. Structured parsing: 3-part store name + hierarchical Chinese address elements (optional MGeo)
  3. Soft district pre-filter + BGE bi-encoder dual-channel recall (pure address + addr-first full)
  4. Optional CrossEncoder FP16 reranking + interpretable slot-level alignment fusion
  5. Hungarian 1-to-1 global optimal assignment (preserving exact duplicate query IDs)
  6. Side-by-side comparison Excel export for instant human audit

Example:
  HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python3 scripts/match_structured.py \
    --query /path/to/data.xlsx --q-sheet Sheet2 \
    --candidates /path/to/data.xlsx --c-sheet Sheet1 \
    --q-id 门店编码 --q-name 门店名称 --q-name2 "门店名称（高德）" \
    --q-addr 地址 --q-addr2 "门店地址（高德）" --q-district 所在区县 --q-town 所在乡镇 \
    --c-id 门店编码-零售系统 --c-name 门店名称-零售系统 --c-addr 街道和房屋号-零售系统 --c-district 城市 \
    --ontology configs/ontology_jiajiayue.yaml \
    --output /path/to/matched_output.xlsx
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from address_graph import AddressGraph
from calibrate_fusion import (
    FEATURE_VERSION,
    _sha256_file,
    export_al_queue,
    predict_calibrated_prob,
    validate_calibrator,
)
from inference_solver import solve_assignment
from parse_entity import (
    AddressParser,
    compute_slot_alignment,
    format_parsed_summary,
    load_ontology,
    normalize_common,
    normalize_district,
    parse_store_name,
)


def norm_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    try:
        if s.endswith(".0"):
            return str(int(float(s)))
    except Exception:
        pass
    return s


def load_table(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    return pd.read_excel(p, sheet_name=sheet if sheet else 0)


def encode_bge(
    texts: List[str],
    model_name: str = "BAAI/bge-large-zh-v1.5",
    batch_size: int = 32,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    device = (
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, max_length=256, padding=True, truncation=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = F.normalize((h * mask).sum(1) / mask.sum(1).clamp(min=1), p=2, dim=-1)
        embs.append(pooled.cpu().numpy())
    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(embs)


def style_sheet(ws, col_widths=None, status_col_idx=None, header_colors=None, freeze_cell="D2"):
    default_header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="PingFang SC", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="PingFang SC", size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    fill_high = PatternFill("solid", fgColor="E2EFDA")
    fill_mid = PatternFill("solid", fgColor="FFF2CC")
    fill_none = PatternFill("solid", fgColor="FCE4D6")
    fill_zebra = PatternFill("solid", fgColor="F9FAFB")

    ws.freeze_panes = freeze_cell
    ws.row_dimensions[1].height = 28

    for c in range(1, ws.max_column + 1):
        cell = ws.cell(1, c)
        color = header_colors.get(c) if header_colors else None
        cell.fill = PatternFill("solid", fgColor=color) if color else default_header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for r in range(2, ws.max_row + 1):
        ws.row_dimensions[r].height = 24
        status_val = ws.cell(r, status_col_idx).value if status_col_idx else None
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(r, c)
            cell.font = body_font
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if r % 2 == 1:
                cell.fill = fill_zebra
            if status_col_idx and c == status_col_idx:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if status_val == "高置信匹配":
                    cell.fill = fill_high
                elif status_val == "中置信待复核":
                    cell.fill = fill_mid
                elif status_val == "未匹配":
                    cell.fill = fill_none

    if col_widths:
        for idx, w in col_widths.items():
            ws.column_dimensions[get_column_letter(idx)].width = w


def parse_dataframe(
    df: pd.DataFrame,
    id_col: str,
    name_col: str,
    addr_col: str,
    dist_col: Optional[str],
    ontology: Dict[str, Any],
    addr_parser: AddressParser,
    known_districts: List[str],
    name2_col: Optional[str] = None,
    addr2_col: Optional[str] = None,
    town_col: Optional[str] = None,
    city_col: Optional[str] = None,
) -> List[Dict[str, Any]]:
    parsed_list = []
    for idx, row in df.iterrows():
        dist = normalize_district(row.get(dist_col, ""), ontology) if dist_col and dist_col in df.columns else ""
        city_val = normalize_common(row.get(city_col, ""), ontology) if city_col and city_col in df.columns else ""
        default_sc = str(ontology.get("default_scope", "") or "").strip()
        scope = city_val or default_sc or "DEFAULT_SCOPE"
        n1 = parse_store_name(row.get(name_col, ""), ontology, known_districts)
        n2 = parse_store_name(row.get(name2_col, ""), ontology, known_districts) if name2_col and name2_col in df.columns else {"subbrand": "", "branch_loc": "", "branch_seq": ""}
        a1 = addr_parser.parse(row.get(addr_col, ""))
        a2 = addr_parser.parse(row.get(addr2_col, "")) if addr2_col and addr2_col in df.columns else {"town": "", "roads": [], "house_nums": [], "aois": [], "clean_addr": ""}

        town_raw = normalize_common(row.get(town_col, ""), ontology) if town_col and town_col in df.columns else ""
        town = town_raw or a1["town"] or a2["town"]

        branch_locs = list(dict.fromkeys([x for x in [n1["branch_loc"], n2["branch_loc"]] if x]))
        branch_seqs = list(dict.fromkeys([x for x in [n1["branch_seq"], n2["branch_seq"]] if x]))
        roads = list(dict.fromkeys(a1["roads"] + a2["roads"]))
        house_nums = list(dict.fromkeys(a1["house_nums"] + a2["house_nums"]))
        aois = list(dict.fromkeys(a1["aois"] + a2["aois"]))
        spatial_rels = a1.get("spatial_rels", []) + a2.get("spatial_rels", [])

        # Pure address text & address-first full text for BGE / CrossEncoder
        addr_parts = [p for p in [dist, town, a1["clean_addr"], a2["clean_addr"]] if p]
        dedup_addr = list(dict.fromkeys(addr_parts))
        pure_addr_txt = " ".join(dedup_addr).strip()

        loc_hints = list(dict.fromkeys([f"{bl}{bs}" for bl in branch_locs for bs in (branch_seqs[:1] or [""])]))
        full_txt = f"地址:{pure_addr_txt} | 地标:{' '.join(loc_hints)}".strip()

        parsed_list.append({
            "orig_row": int(idx) + 2,
            "id": norm_id(row.get(id_col, "")),
            "raw_name": "" if pd.isna(row.get(name_col)) else str(row.get(name_col)),
            "raw_name2": "" if (not name2_col or name2_col not in df.columns or pd.isna(row.get(name2_col))) else str(row.get(name2_col)),
            "raw_addr": "" if pd.isna(row.get(addr_col)) else str(row.get(addr_col)),
            "raw_addr2": "" if (not addr2_col or addr2_col not in df.columns or pd.isna(row.get(addr2_col))) else str(row.get(addr2_col)),
            "dist": dist,
            "scope": scope,
            "town": town,
            "subbrand": n1["subbrand"] or n2["subbrand"],
            "branch_locs": branch_locs,
            "branch_seqs": branch_seqs,
            "roads": roads,
            "house_nums": house_nums,
            "aois": aois,
            "spatial_rels": spatial_rels,
            "pure_addr_txt": pure_addr_txt,
            "full_txt": full_txt,
        })
    return parsed_list


def run_pipeline(args):
    t0 = time.time()
    ontology = load_ontology(args.ontology)
    weights = ontology.get("weights", {})
    thresholds = ontology.get("thresholds", {})

    q_df = load_table(args.query, args.q_sheet)
    c_df_raw = load_table(args.candidates, args.c_sheet)

    # Deduplicate exact duplicate candidate IDs for 1-to-1 pool while preserving raw for reverse view
    c_df_raw["_norm_id"] = c_df_raw[args.c_id].apply(norm_id)
    c_df_raw["_orig_row"] = c_df_raw.index + 2
    c_df = c_df_raw.drop_duplicates(subset=["_norm_id"], keep="first").reset_index(drop=True)

    # Collect known districts from both tables
    known_districts = set()
    if args.q_district and args.q_district in q_df.columns:
        known_districts.update(normalize_district(v, ontology) for v in q_df[args.q_district].dropna().unique())
    if args.c_district and args.c_district in c_df.columns:
        known_districts.update(normalize_district(v, ontology) for v in c_df[args.c_district].dropna().unique())
    known_districts.discard("")
    known_dist_list = sorted(known_districts)

    addr_parser = AddressParser(ontology, known_dist_list, use_mgeo=args.use_mgeo)
    print(f"[1/5] Parsing entities: Query={len(q_df)}, Candidates={len(c_df)} (raw={len(c_df_raw)})", file=sys.stderr)

    q_parsed = parse_dataframe(
        q_df, args.q_id, args.q_name, args.q_addr, args.q_district,
        ontology, addr_parser, known_dist_list,
        name2_col=args.q_name2, addr2_col=args.q_addr2, town_col=args.q_town,
        city_col=args.q_city,
    )
    c_parsed = parse_dataframe(
        c_df, args.c_id, args.c_name, args.c_addr, args.c_district,
        ontology, addr_parser, known_dist_list,
        city_col=args.c_city,
    )

    # Stage 2: Dual-channel BGE bi-encoder (load model once)
    print(f"[2/5] Encoding dual-channel embeddings with {args.model}...", file=sys.stderr)
    all_texts = (
        [p["full_txt"] for p in q_parsed]
        + [p["full_txt"] for p in c_parsed]
        + [p["pure_addr_txt"] for p in q_parsed]
        + [p["pure_addr_txt"] for p in c_parsed]
    )
    all_embs = encode_bge(all_texts, args.model)
    n_q, n_c = len(q_parsed), len(c_parsed)
    q_full_embs = all_embs[:n_q]
    c_full_embs = all_embs[n_q : n_q + n_c]
    q_addr_embs = all_embs[n_q + n_c : 2 * n_q + n_c]
    c_addr_embs = all_embs[2 * n_q + n_c :]

    # Stage 2.5: Sparse Geocoding-Free Heterogeneous Address Graph (NO dense Q x C matrix!)
    addr_graph = None
    if not args.no_graph:
        t_g = time.time()
        strip_prefixes = list(ontology.get("region_prefixes", [])) + known_dist_list
        addr_graph = AddressGraph(
            q_parsed,
            c_parsed,
            osm_topology_path=args.osm_topology,
            strip_prefixes=strip_prefixes,
            allow_unscoped_osm=args.allow_unscoped_osm,
        )
        osm_hits = len(addr_graph.osm_evidence) if args.osm_topology else 0
        print(
            f"[2.5/5] Built sparse AddressGraph ({len(addr_graph.anchor_to_idx)} anchor nodes, "
            f"OSM scope={addr_graph.osm_scope or 'NONE'}, bridged pairs={osm_hits}, "
            f"ambiguity abstentions={addr_graph.osm_ambiguity_abstentions}) in {time.time() - t_g:.2f}s",
            file=sys.stderr,
        )

    # Stage 3: Soft multi-path recall -> Sparse Candidate Edge Set E subset of Q x C
    dist_to_cidx: Dict[str, List[int]] = {}
    for ci, cp in enumerate(c_parsed):
        dist_to_cidx.setdefault(cp["dist"], []).append(ci)

    # Inverted index over candidate AOI/branch_loc tokens for fast slot recall
    c_lm_list = [cp["aois"] + cp["branch_locs"] for cp in c_parsed]

    pair_meta = []
    bge_full_edges: Dict[tuple, float] = {}
    bge_addr_edges: Dict[tuple, float] = {}
    graph_edges: Dict[tuple, float] = {}

    for qi in range(n_q):
        # Compute 1 x n_c BGE scores for query qi on the fly (never materialize n_q x n_c dense matrix!)
        sf_row = np.dot(c_full_embs, q_full_embs[qi])
        sa_row = np.dot(c_addr_embs, q_addr_embs[qi])
        rec_row = 0.50 * sf_row + 0.35 * sa_row
        if addr_graph is not None:
            g_row = addr_graph.sim_csr.getrow(qi)
            for ci_idx, g_val in zip(g_row.indices, g_row.data):
                rec_row[int(ci_idx)] += 0.15 * float(g_val)
            for ci_idx, osm_v in addr_graph.osm_scores_by_q.get(qi, {}).items():
                rec_row[int(ci_idx)] += 0.15 * 0.45 * float(osm_v)

        q_dist = q_parsed[qi]["dist"]
        same_dist_list = dist_to_cidx.get(q_dist, [])
        same_dist_top = sorted(same_dist_list, key=lambda ci: -rec_row[ci])[: args.topk_district]
        global_top = np.argsort(-rec_row)[: args.topk_global].tolist()
        graph_top = addr_graph.topk_candidates(qi, k=8) if addr_graph is not None else []
        slot_top = []
        q_lms = set(q_parsed[qi]["aois"] + q_parsed[qi]["branch_locs"])
        if q_lms:
            for ci in range(n_c):
                if any(
                    (len(ql) >= 2 and len(cl) >= 2 and (ql in cl or cl in ql))
                    for ql in q_lms for cl in c_lm_list[ci]
                ):
                    slot_top.append(ci)
        cand_pool = sorted(set(same_dist_top) | set(global_top) | set(graph_top) | set(slot_top))
        same_dist_set = set(same_dist_list)
        for ci in cand_pool:
            bge_full_edges[(qi, ci)] = float(sf_row[ci])
            bge_addr_edges[(qi, ci)] = float(sa_row[ci])
            graph_edges[(qi, ci)] = addr_graph.pair_score(qi, ci) if addr_graph is not None else 0.0
            pair_meta.append((qi, ci, ci in same_dist_set))

    # Stage 3b: Sparse Edge-Level Slot Alignment & Fast Fusion (O(|E|))
    print(f"[3/5] Computing slot alignment & fast fusion over |E|={len(pair_meta)} sparse edges...", file=sys.stderr)
    slot_edges: Dict[tuple, float] = {}
    ev_map: Dict[tuple, str] = {}
    fast_edges: Dict[tuple, float] = {}
    fused_edges: Dict[int, Dict[int, float]] = {}

    w_f_sl = float(weights.get("fast_slot", 0.45))
    w_f_bf = float(weights.get("fast_bge_full", 0.30))
    w_f_ba = float(weights.get("fast_bge_addr", 0.25))
    w_f_gr = float(weights.get("fast_graph", 0.12))
    ce_res_alpha = float(weights.get("ce_residual_alpha", 0.15))
    ce_full_share = float(weights.get("ce_full_share", 0.75))
    ce_addr_share = float(weights.get("ce_addr_share", 0.25))
    w_db = float(weights.get("same_district_bonus", 0.02))
    high_th = float(thresholds.get("high_confidence", 0.76))

    pair_by_q: Dict[int, List[tuple]] = {}
    for qi, ci, same_dist in pair_meta:
        sl_s, ev = compute_slot_alignment(q_parsed[qi], c_parsed[ci])
        slot_edges[(qi, ci)] = sl_s
        ev_map[(qi, ci)] = ev
        g_s = graph_edges[(qi, ci)]
        base = w_f_sl * sl_s + w_f_bf * max(0.0, bge_full_edges[(qi, ci)]) + w_f_ba * max(0.0, bge_addr_edges[(qi, ci)])
        f_sc = base if args.no_graph else min(1.0, base + w_f_gr * g_s)
        if same_dist:
            f_sc += w_db
        fast_edges[(qi, ci)] = f_sc
        fused_edges.setdefault(qi, {})[ci] = f_sc
        pair_by_q.setdefault(qi, []).append((ci, same_dist, f_sc))

    # Stage 4: Cascaded / Full CrossEncoder Reranking over Sparse Edges
    rerank_mode = "off" if args.no_reranker else args.rerank_mode
    ce_full_edges: Dict[tuple, float] = {}
    ce_addr_edges: Dict[tuple, float] = {}
    reranked_q_set = set()

    if rerank_mode in ("cascade", "full"):
        rerank_pairs_full = []
        rerank_pairs_addr = []
        rerank_meta = []
        for qi in range(n_q):
            cands = sorted(pair_by_q.get(qi, []), key=lambda x: -x[2])
            if not cands:
                continue
            top1_ci, top1_same, top1_sc = cands[0]
            top2_sc = cands[1][2] if len(cands) > 1 else 0.0
            if rerank_mode == "cascade" and top1_same and top1_sc >= high_th and (top1_sc - top2_sc) >= 0.08:
                continue
            reranked_q_set.add(qi)
            limit = 6 if rerank_mode == "cascade" else len(cands)
            for ci, same_dist, _ in cands[:limit]:
                rerank_pairs_full.append((q_parsed[qi]["full_txt"], c_parsed[ci]["full_txt"]))
                rerank_pairs_addr.append((q_parsed[qi]["pure_addr_txt"], c_parsed[ci]["pure_addr_txt"]))
                rerank_meta.append((qi, ci, same_dist))

        if rerank_pairs_full:
            t_ce = time.time()
            print(
                f"[4/5] CrossEncoder ({rerank_mode}, {args.reranker}) scoring {len(rerank_pairs_full)} pairs "
                f"for {len(reranked_q_set)}/{n_q} gray-zone queries...",
                file=sys.stderr,
            )
            import torch
            from sentence_transformers import CrossEncoder

            device = (
                "cuda" if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
            reranker = CrossEncoder(
                args.reranker,
                max_length=192,
                device=device,
                model_kwargs={"dtype": torch.float16} if device in ("mps", "cuda") else {},
            )
            ce_f = np.array(reranker.predict(rerank_pairs_full, batch_size=32, show_progress_bar=False), dtype=np.float64)
            ce_a = np.array(reranker.predict(rerank_pairs_addr, batch_size=32, show_progress_bar=False), dtype=np.float64)
            print(f"[4/5] CrossEncoder done in {time.time() - t_ce:.1f}s", file=sys.stderr)
            for (qi, ci, same_dist), f_s, a_s in zip(rerank_meta, ce_f, ce_a):
                ce_full_edges[(qi, ci)] = float(f_s)
                ce_addr_edges[(qi, ci)] = float(a_s)
                ce_blend = ce_full_share * float(f_s) + ce_addr_share * float(a_s)
                sc = (1.0 - ce_res_alpha) * fast_edges[(qi, ci)] + ce_res_alpha * ce_blend
                fused_edges[qi][ci] = min(1.0, sc)
        else:
            print("[4/5] All queries passed fast high-confidence gate; CrossEncoder skipped.", file=sys.stderr)
    else:
        print("[4/5] CrossEncoder disabled (--no-reranker / --rerank-mode off).", file=sys.stderr)

    # Preserve exact duplicate query IDs so 1-to-1 doesn't force duplicate onto wrong candidate
    q_ids = [p["id"] for p in q_parsed]
    seen_q = {}
    is_q_dup = []
    unique_q_idx = []
    for qi, qid in enumerate(q_ids):
        if qid and qid in seen_q:
            is_q_dup.append(True)
        else:
            if qid:
                seen_q[qid] = qi
            is_q_dup.append(False)
            unique_q_idx.append(qi)

    unmatch_th = float(args.unmatch_th if args.unmatch_th is not None else thresholds.get("unmatched", 0.56))
    high_th = float(thresholds.get("high_confidence", 0.78))

    assigned = solve_assignment(fused_edges, unique_q_idx, unmatch_th, mode=args.solver)
    for qi in range(n_q):
        if is_q_dup[qi]:
            assigned[qi] = assigned[seen_q[q_ids[qi]]]

    # Build complete PipelineManifest for R3-01 strict fail-closed calibrator binding
    ont_hash = hashlib.sha256(json.dumps(ontology, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    osm_sha = _sha256_file(args.osm_topology) if (args.osm_topology and Path(args.osm_topology).exists()) else ""
    runtime_fp = {
        "model": args.model,
        "reranker": args.reranker if rerank_mode != "off" else "off",
        "rerank_mode": rerank_mode,
        "solver": args.solver,
        "ontology_hash": ont_hash,
        "osm_scope": addr_graph.osm_scope if addr_graph is not None else "",
        "osm_sha256": osm_sha,
        "topk_district": int(args.topk_district),
        "topk_global": int(args.topk_global),
        "unmatch_th": float(unmatch_th),
        "feature_version": FEATURE_VERSION,
    }

    # Optional calibrated meta-fusion & Split Conformal Prediction SLA thresholds
    calibrator = None
    if args.calibrator and Path(args.calibrator).exists():
        with open(args.calibrator, "r", encoding="utf-8") as f:
            raw_cal = json.load(f)
        is_valid_cal, cal_reason = validate_calibrator(raw_cal, runtime_fingerprint=runtime_fp)
        if is_valid_cal:
            calibrator = raw_cal
            print(
                f"[Calibrator] Loaded valid Split-Conformal calibrator {args.calibrator} "
                f"(alpha={calibrator.get('alpha')}, accept_th={calibrator.get('conformal_accept_th')}, "
                f"n_neg_cal={calibrator.get('calibration_stats', {}).get('n_neg_cal')})",
                file=sys.stderr,
            )
        else:
            print(
                f"[Calibrator REJECTED] {args.calibrator} failed statistical validity gate; "
                f"disabling CERTIFIED_ACCEPT and falling back to HEURISTIC_ACCEPT (no SLA). "
                f"Reason: {cal_reason}",
                file=sys.stderr,
            )

    # Stage 5: Build side-by-side output workbook (with explicit risk-state separation & N:1 safe reverse view)
    print(f"[5/5] Exporting side-by-side workbook to {args.output}...", file=sys.stderr)
    records = []
    for qi in range(n_q):
        qp = q_parsed[qi]
        ci = assigned[qi]
        q_cands = sorted(fused_edges.get(qi, {}).items(), key=lambda kv: -kv[1])
        best_ci = q_cands[0][0] if q_cands else None
        best_sc = q_cands[0][1] if q_cands else -1.0
        second_ci = q_cands[1][0] if len(q_cands) > 1 else best_ci
        second_sc = q_cands[1][1] if len(q_cands) > 1 else 0.0
        margin_val = max(0.0, float(best_sc - second_sc)) if (best_ci is not None and best_sc > 0) else 0.0

        if ci is None:
            cp_ref = c_parsed[best_ci] if best_ci is not None else None
            alt_str = f"{cp_ref['id']} {cp_ref['raw_name']} ({cp_ref['raw_addr']})" if (cp_ref is not None and best_sc > 0) else ""
            cal_prob = ""
            if calibrator is not None and best_ci is not None and best_sc > 0:
                same_ref = 1.0 if (qp["dist"] == cp_ref["dist"]) else 0.0
                fvec = np.array([
                    float(slot_edges.get((qi, best_ci), 0.0)),
                    float(graph_edges.get((qi, best_ci), 0.0)),
                    float(bge_full_edges.get((qi, best_ci), 0.0)),
                    float(bge_addr_edges.get((qi, best_ci), 0.0)),
                    float(ce_full_edges.get((qi, best_ci), 0.0)),
                    same_ref,
                    margin_val,
                ], dtype=np.float64)
                cal_prob = round(predict_calibrated_prob(calibrator, fvec), 4)
            records.append({
                "匹配状态": "未匹配",
                "风险决策状态": "REJECTED",
                "Query门店名称": qp["raw_name"],
                "Candidate门店名称": "",
                "Query辅助名称": qp["raw_name2"],
                "Query地址": qp["raw_addr"],
                "Candidate地址": "",
                "Query辅助地址": qp["raw_addr2"],
                "结构化槽位命中证据": "",
                "复核说明": "候选库中未找到高于阈值的匹配实体",
                "备选参考候选": alt_str,
                "Query区县": qp["dist"],
                "Candidate区县": "",
                "Query要素拆分": format_parsed_summary(qp),
                "Candidate要素拆分": "",
                "综合匹配分": round(float(best_sc), 4) if best_sc > 0 else "",
                "校准概率": cal_prob,
                "槽位结构分": round(float(slot_edges.get((qi, best_ci), 0.0)), 4) if best_ci is not None else "",
                "图结构分": round(float(graph_edges.get((qi, best_ci), 0.0)), 4) if (not args.no_graph and best_ci is not None) else "",
                "BGE全文本分": round(float(bge_full_edges.get((qi, best_ci), 0.0)), 4) if best_ci is not None else "",
                "BGE纯地址分": round(float(bge_addr_edges.get((qi, best_ci), 0.0)), 4) if best_ci is not None else "",
                "CE全文本分": round(float(ce_full_edges.get((qi, best_ci), 0.0)), 4) if (rerank_mode != "off" and best_ci is not None) else "",
                "Top1_Top2分差": round(margin_val, 4),
                "Query行号": qp["orig_row"],
                "Query编码": qp["id"],
                "Candidate行号": "",
                "Candidate编码": "",
            })
        else:
            cp = c_parsed[ci]
            sc = float(fused_edges[qi][ci])
            sl = float(slot_edges.get((qi, ci), 0.0))
            gr = float(graph_edges.get((qi, ci), 0.0))
            bf = float(bge_full_edges.get((qi, ci), 0.0))
            ba = float(bge_addr_edges.get((qi, ci), 0.0))
            cf = float(ce_full_edges.get((qi, ci), 0.0))
            same_d = (qp["dist"] == cp["dist"]) or (not qp["dist"]) or (not cp["dist"])
            ev = ev_map.get((qi, ci), "")
            if addr_graph is not None and (qi, ci) in addr_graph.osm_evidence:
                osm_ev = addr_graph.osm_evidence[(qi, ci)]
                ev = f"{ev} | ✓{osm_ev}" if ev else f"✓{osm_ev}"
            note_parts = []
            if is_q_dup[qi]:
                note_parts.append("[Query重复编码行]")
            if not same_d:
                note_parts.append(f"跨区县匹配({qp['dist']} vs {cp['dist']})")
            if "△道路不同" in ev:
                note_parts.append("临街道路写法不同，靠地标/AOI对齐")

            cal_prob = ""
            if calibrator is not None:
                fvec = np.array([sl, gr, bf, ba, cf, 1.0 if same_d else 0.0, margin_val], dtype=np.float64)
                p_cal = predict_calibrated_prob(calibrator, fvec)
                cal_prob = round(p_cal, 4)
                if p_cal > float(calibrator["conformal_accept_th"]) and same_d:
                    status = "高置信匹配"
                    risk_state = "CERTIFIED_ACCEPT"
                elif p_cal < float(calibrator.get("reject_th", 0.35)):
                    status = "未匹配"
                    risk_state = "REJECTED"
                    note_parts.append(f"Conformal校准概率({cal_prob})低于拒识阈值")
                else:
                    status = "中置信待复核"
                    risk_state = "REVIEW_REQUIRED"
            else:
                if same_d and (sc >= high_th or (sl >= 0.45 and sc >= unmatch_th + 0.12)):
                    status = "高置信匹配"
                    risk_state = "HEURISTIC_ACCEPT"
                else:
                    status = "中置信待复核"
                    risk_state = "REVIEW_REQUIRED"

            alt_ci = best_ci if best_ci != ci else second_ci
            alt_sc = fused_edges.get(qi, {}).get(alt_ci, -1.0) if alt_ci is not None else -1.0
            alt_str = ""
            if alt_ci is not None and alt_ci != ci and alt_sc >= unmatch_th and (sc - alt_sc) < 0.08:
                cp_alt = c_parsed[alt_ci]
                alt_str = f"{cp_alt['id']} {cp_alt['raw_name']} ({cp_alt['raw_addr']})"
                if status == "高置信匹配":
                    status = "中置信待复核"
                    risk_state = "REVIEW_REQUIRED"
                note_parts.append("存在相近备选候选，建议核对")

            records.append({
                "匹配状态": status,
                "风险决策状态": risk_state,
                "Query门店名称": qp["raw_name"],
                "Candidate门店名称": cp["raw_name"],
                "Query辅助名称": qp["raw_name2"],
                "Query地址": qp["raw_addr"],
                "Candidate地址": cp["raw_addr"],
                "Query辅助地址": qp["raw_addr2"],
                "结构化槽位命中证据": ev,
                "复核说明": "；".join(note_parts),
                "备选参考候选": alt_str,
                "Query区县": qp["dist"],
                "Candidate区县": cp["dist"],
                "Query要素拆分": format_parsed_summary(qp),
                "Candidate要素拆分": format_parsed_summary(cp),
                "综合匹配分": round(sc, 4),
                "校准概率": cal_prob,
                "槽位结构分": round(sl, 4),
                "图结构分": round(gr, 4) if not args.no_graph else "",
                "BGE全文本分": round(bf, 4),
                "BGE纯地址分": round(ba, 4),
                "CE全文本分": round(cf, 4) if rerank_mode != "off" else "",
                "Top1_Top2分差": round(margin_val, 4),
                "Query行号": qp["orig_row"],
                "Query编码": qp["id"],
                "Candidate行号": cp["orig_row"],
                "Candidate编码": cp["id"],
            })

    df_match = pd.DataFrame(records)
    df_review = df_match[(df_match["匹配状态"] != "高置信匹配") | (df_match["复核说明"] != "")].copy()

    # Reverse coverage view for candidates (R3-04: excludes REJECTED; separates confirmed vs review!)
    non_dup = df_match[(df_match["Candidate编码"] != "") & (~df_match["复核说明"].str.contains("Query重复编码行", na=False))]
    confirmed_m = non_dup[non_dup["风险决策状态"].isin(["CERTIFIED_ACCEPT", "HEURISTIC_ACCEPT"])]
    review_m = non_dup[non_dup["风险决策状态"] == "REVIEW_REQUIRED"]

    c_to_confirmed: Dict[str, List[dict]] = {}
    for _, mrow in confirmed_m.iterrows():
        c_to_confirmed.setdefault(str(mrow["Candidate编码"]), []).append(mrow.to_dict())
    c_to_review: Dict[str, List[dict]] = {}
    for _, mrow in review_m.iterrows():
        c_to_review.setdefault(str(mrow["Candidate编码"]), []).append(mrow.to_dict())

    rev_rows = []
    for _, row in c_df_raw.iterrows():
        cid = row["_norm_id"]
        conf_list = c_to_confirmed.get(cid, [])
        rev_list = c_to_review.get(cid, [])
        all_active = conf_list + rev_list
        if len(conf_list) == 1 and not rev_list:
            rev_status = conf_list[0]["风险决策状态"]
        elif len(conf_list) > 1:
            rev_status = f"多对一确认({len(conf_list)}条)"
        elif conf_list and rev_list:
            rev_status = f"确认({len(conf_list)})+待复核({len(rev_list)})"
        elif rev_list:
            rev_status = f"仅待复核({len(rev_list)}条)"
        else:
            rev_status = "未覆盖"
        rev_rows.append({
            "覆盖状态": rev_status,
            "确认覆盖Query数": len(conf_list),
            "待复核建议Query数": len(rev_list),
            "Candidate门店名称": "" if pd.isna(row.get(args.c_name)) else row.get(args.c_name),
            "对应Query门店名称": " ; ".join(str(m["Query门店名称"]) for m in all_active),
            "Candidate地址": "" if pd.isna(row.get(args.c_addr)) else row.get(args.c_addr),
            "对应Query地址": " ; ".join(str(m["Query地址"]) for m in all_active),
            "Candidate区县": normalize_district(row.get(args.c_district, ""), ontology) if args.c_district and args.c_district in c_df_raw.columns else "",
            "对应Query区县": " ; ".join(dict.fromkeys(str(m["Query区县"]) for m in all_active if m["Query区县"])),
            "结构化槽位命中证据": " ; ".join(str(m["结构化槽位命中证据"]) for m in all_active if m["结构化槽位命中证据"]),
            "Candidate行号": int(row["_orig_row"]),
            "Candidate编码": cid,
            "对应Query编码": " ; ".join(str(m["Query编码"]) for m in all_active),
        })
    df_rev = pd.DataFrame(rev_rows)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Auto-emit PipelineManifest sidecar for seamless `calibrate_fusion.py fit --manifest` binding
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(runtime_fp, mf, ensure_ascii=False, indent=2)
    if out_path.suffix.lower() == ".csv":
        df_match.to_csv(out_path, index=False, encoding="utf-8-sig")
    else:
        wb = openpyxl.Workbook()
        # 1. Summary
        ws_sum = wb.active
        ws_sum.title = "匹配总览"
        n_cert = int((df_match["风险决策状态"] == "CERTIFIED_ACCEPT").sum())
        n_heur = int((df_match["风险决策状态"] == "HEURISTIC_ACCEPT").sum())
        n_mid = int((df_match["风险决策状态"] == "REVIEW_REQUIRED").sum())
        n_none = int((df_match["风险决策状态"] == "REJECTED").sum())
        n_matched = n_cert + n_heur + n_mid
        sum_rows = [
            ("指标", "数值", "说明"),
            ("Query总行数", len(df_match), f"含重复编码行 {sum(is_q_dup)} 条"),
            ("Candidate总行数", len(c_df_raw), f"去重后独立实体 {len(c_df)} 条"),
            ("成功匹配行数", n_matched, f"匹配率 {n_matched / max(1, len(df_match)):.1%} | Solver={args.solver}"),
            ("  ├─ CERTIFIED_ACCEPT (统计认证放行)", n_cert, "通过独立校准 Split-Conformal 硬门控（含 Type-I FPR 统计边界）"),
            ("  ├─ HEURISTIC_ACCEPT (启发式高置信)", n_heur, "启发式高分，不含统计 SLA 保证；需独立校准集方可升级为 CERTIFIED_ACCEPT"),
            ("  └─ REVIEW_REQUIRED (人工待复核)", n_mid, "含跨区县、相近备选或分数偏低，详见待复核清单"),
            ("REJECTED (未匹配行数)", n_none, f"未达到匹配阈值 ({unmatch_th})"),
            ("运行耗时", f"{time.time() - t0:.1f}s", f"BGE={args.model}, Reranker={'OFF' if args.no_reranker else args.reranker}, |E|={len(pair_meta)}"),
        ]
        for r in sum_rows:
            ws_sum.append(list(r))
        style_sheet(ws_sum, col_widths={1: 24, 2: 20, 3: 64}, freeze_cell="A2")

        header_colors = {
            1: "1F4E78",
            2: "2E75B6", 3: "2E75B6", 4: "5B9BD5",
            5: "217346", 6: "217346", 7: "548235",
            8: "7030A0", 9: "833C0C", 10: "833C0C",
            11: "7F6000", 12: "7F6000",
            13: "3B6E8C", 14: "3B6E8C",
        }
        for c in range(15, len(df_match.columns) + 1):
            header_colors[c] = "595959"
        col_widths = {
            1: 14, 2: 25, 3: 23, 4: 25, 5: 34, 6: 34, 7: 32,
            8: 34, 9: 36, 10: 28, 11: 11, 12: 11, 13: 36, 14: 36,
            15: 12, 16: 12, 17: 12, 18: 12, 19: 10, 20: 16, 21: 10, 22: 14,
        }

        ws_m = wb.create_sheet("匹配明细")
        ws_m.append(list(df_match.columns))
        for _, row in df_match.iterrows():
            ws_m.append([None if pd.isna(v) else v for v in row.tolist()])
        style_sheet(ws_m, col_widths=col_widths, status_col_idx=1, header_colors=header_colors, freeze_cell="D2")

        ws_r = wb.create_sheet("待复核与未匹配清单")
        ws_r.append(list(df_review.columns))
        for _, row in df_review.iterrows():
            ws_r.append([None if pd.isna(v) else v for v in row.tolist()])
        style_sheet(ws_r, col_widths=col_widths, status_col_idx=1, header_colors=header_colors, freeze_cell="D2")

        rev_colors = {
            1: "1F4E78", 2: "2E75B6", 3: "2E75B6", 4: "217346", 5: "217346",
            6: "7F6000", 7: "7F6000", 8: "7030A0", 9: "595959", 10: "595959", 11: "595959",
        }
        rev_widths = {1: 14, 2: 24, 3: 26, 4: 34, 5: 34, 6: 11, 7: 11, 8: 34, 9: 10, 10: 14, 11: 16}
        ws_c = wb.create_sheet("候选反向覆盖视图")
        ws_c.append(list(df_rev.columns))
        for _, row in df_rev.iterrows():
            ws_c.append([None if pd.isna(v) else v for v in row.tolist()])
        style_sheet(ws_c, col_widths=rev_widths, status_col_idx=1, header_colors=rev_colors, freeze_cell="D2")

        wb.save(out_path)

    if args.export_al_queue and out_path.suffix.lower() != ".csv":
        export_al_queue(str(out_path), args.export_al_queue, n=args.al_n)

    print(
        f"[DONE] Saved {out_path} in {time.time() - t0:.1f}s | "
        f"高置信={int((df_match['匹配状态']=='高置信匹配').sum())}, "
        f"中置信待复核={int((df_match['匹配状态']=='中置信待复核').sum())}, "
        f"未匹配={int((df_match['匹配状态']=='未匹配').sum())}",
        file=sys.stderr,
    )


def main():
    ap = argparse.ArgumentParser(description="Structured BGE + CrossEncoder + Slot-Fusion Entity Matching")
    ap.add_argument("--query", required=True, help="Query CSV/Excel path")
    ap.add_argument("--q-sheet", default=None, help="Query Excel sheet name")
    ap.add_argument("--candidates", required=True, help="Candidates CSV/Excel path")
    ap.add_argument("--c-sheet", default=None, help="Candidates Excel sheet name")
    ap.add_argument("--q-id", required=True)
    ap.add_argument("--q-name", required=True)
    ap.add_argument("--q-name2", default=None, help="Optional secondary query name (e.g., Amap POI name)")
    ap.add_argument("--q-addr", required=True)
    ap.add_argument("--q-addr2", default=None, help="Optional secondary query address (e.g., Amap address)")
    ap.add_argument("--q-district", default=None)
    ap.add_argument("--q-city", default=None, help="Optional query city column for spatial scope isolation")
    ap.add_argument("--q-town", default=None)
    ap.add_argument("--c-id", required=True)
    ap.add_argument("--c-name", required=True)
    ap.add_argument("--c-addr", required=True)
    ap.add_argument("--c-district", default=None)
    ap.add_argument("--c-city", default=None, help="Optional candidate city column for spatial scope isolation")
    ap.add_argument("--ontology", default=None, help="Path to YAML ontology config")
    ap.add_argument("--model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank-mode", choices=["cascade", "full", "off"], default="cascade",
                    help="CrossEncoder mode: cascade (default, fast+accurate), full, or off")
    ap.add_argument("--no-reranker", action="store_true", help="Alias for --rerank-mode off")
    ap.add_argument("--no-graph", action="store_true", help="Disable geocoding-free AddressGraph")
    ap.add_argument("--osm-topology", default=None, help="Optional OSM topology JSON (from build_osm_topology.py)")
    ap.add_argument("--allow-unscoped-osm", action="store_true",
                    help="Explicitly authorize using a scoped OSM file on DEFAULT_SCOPE records")
    ap.add_argument("--use-mgeo", action="store_true", help="Enable ModelScope MGeo GeoETA if installed")
    ap.add_argument("--topk-district", type=int, default=10)
    ap.add_argument("--topk-global", type=int, default=10)
    ap.add_argument("--unmatch-th", type=float, default=None)
    ap.add_argument("--solver", choices=["one_to_one", "many_to_one", "threshold"], default="one_to_one",
                    help="Constrained inference backend: one_to_one (Hungarian), many_to_one (N:1), or threshold")
    ap.add_argument("--calibrator", default=None, help="Path to Conformal calibrator JSON (from calibrate_fusion.py)")
    ap.add_argument("--export-al-queue", default=None, help="Optional path to export top-N Active Learning queue .xlsx")
    ap.add_argument("--al-n", type=int, default=20, help="Number of pairs in Active Learning queue")
    ap.add_argument("--output", required=True, help="Output .xlsx or .csv path")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
