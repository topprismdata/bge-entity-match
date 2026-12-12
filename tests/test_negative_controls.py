#!/usr/bin/env python3
"""
TopoER Negative-Control & Structural Integrity Test Suite (NC01–NC10).

Lightweight (no torch / transformers required) so it runs in CI on every commit.
Directly guards against the structural failure modes identified in technical review:
  NC01: Cross-city homonymous road + house number must NOT collide in AddressGraph
  NC02: Cross-scope OSM topology bridge must NEVER fire across different geographic scopes
  NC03: Same mall / AOI with conflicting store sequence must be penalized vs exact match
  NC04: Bare district+sequence store names (e.g. 蓬莱2店 vs 蓬莱3店) must not collide on district stem
  NC05: QSR opposite direction & extreme distance-bucket mismatch penalize; QSR alone != identity
  NC06: High-degree arterial road intersection is degree-damped vs local street intersection
  NC07: True match absent (all candidates below unmatch_th) -> Hungarian routes to dummy (unmatched)
  NC08: Split-Conformal calibrator hard gate rejects insufficient negatives, inverted thresholds, or OOF leakage
  NC09: Two queries competing for one candidate -> Hungarian resolves global 1-to-1 conflict
  NC10: New city / default ontology / missing OSM file degrades gracefully without hardcoded Yantai rules
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy import sparse

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from address_graph import AddressGraph  # noqa: E402
from calibrate_fusion import (  # noqa: E402
    fit_logistic_l2,
    predict_calibrated_prob,
    validate_calibrator,
)
from inference_solver import solve_assignment  # noqa: E402
from parse_entity import (  # noqa: E402
    AddressParser,
    check_spatial_relation_conflict,
    compute_slot_alignment,
    extract_spatial_relations,
    load_ontology,
    parse_store_name,
)


def _make_entity(
    scope: str,
    dist: str = "",
    roads=None,
    house_nums=None,
    aois=None,
    branch_locs=None,
    branch_seqs=None,
    town: str = "",
    spatial_rels=None,
):
    return {
        "scope": scope,
        "dist": dist,
        "town": town,
        "roads": list(roads or []),
        "house_nums": list(house_nums or []),
        "aois": list(aois or []),
        "branch_locs": list(branch_locs or []),
        "branch_seqs": list(branch_seqs or []),
        "spatial_rels": list(spatial_rels or []),
    }


def test_nc01_cross_city_homonymous_road_no_collision():
    """NC01: 上海市::人民路100号 vs 烟台市::人民路100号 must have 0 graph similarity."""
    q = [_make_entity(scope="上海市", dist="黄浦区", roads=["人民路"], house_nums=["100"])]
    c = [_make_entity(scope="烟台市", dist="芝罘区", roads=["人民路"], house_nums=["100"])]
    g = AddressGraph(q, c)
    assert g.get_similarity_matrix()[0, 0] == 0.0


def test_nc02_cross_scope_osm_bridge_blocked(tmp_path):
    """NC02: OSM road/AOI topology must NEVER bridge entities from different geographic scopes."""
    topo = {
        "geographic_scope": "烟台市",
        "road_adj": {"迎春大街": ["观海路"], "观海路": ["迎春大街"]},
        "road_same_block": {},
        "aoi_roads": {"万达广场": ["迎春大街"]},
        "aoi_dir_edges": {},
    }
    topo_file = tmp_path / "mini_osm.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    # Different scopes -> blocked
    q_diff = [_make_entity(scope="上海市", roads=["迎春大街"])]
    c_diff = [_make_entity(scope="烟台市", roads=["观海路"])]
    g_diff = AddressGraph(q_diff, c_diff, osm_topology_path=str(topo_file))
    assert g_diff.get_similarity_matrix()[0, 0] == 0.0
    assert (0, 0) not in g_diff.osm_evidence

    # Same scope -> allowed
    q_same = [_make_entity(scope="烟台市", roads=["迎春大街"])]
    c_same = [_make_entity(scope="烟台市", roads=["观海路"])]
    g_same = AddressGraph(q_same, c_same, osm_topology_path=str(topo_file))
    assert g_same.get_similarity_matrix()[0, 0] > 0.0
    assert (0, 0) in g_same.osm_evidence


def test_nc03_same_mall_conflicting_store_sequence():
    """NC03: Same mall AOI with conflicting store sequence scores lower than exact sequence match."""
    q = _make_entity(scope="苏州市", aois=["万达广场"], branch_locs=["万达"], branch_seqs=["1"])
    c_exact = _make_entity(scope="苏州市", aois=["万达广场"], branch_locs=["万达"], branch_seqs=["1"])
    c_conflict = _make_entity(scope="苏州市", aois=["万达广场"], branch_locs=["万达"], branch_seqs=["2"])

    s_exact, _ = compute_slot_alignment(q, c_exact)
    s_conflict, _ = compute_slot_alignment(q, c_conflict)
    assert s_exact > s_conflict


def test_nc04_bare_district_sequence_no_district_collision():
    """NC04: Bare district+sequence store names (蓬莱2店 vs 蓬莱3店) keep district bound to seq."""
    ont = load_ontology()
    ont = dict(ont, brand_noise=list(ont.get("brand_noise", [])) + ["某某超市"])
    known_dists = ["蓬莱区"]
    p2 = parse_store_name("某某超市蓬莱2店", ont, known_dists)
    p3 = parse_store_name("某某超市蓬莱3店", ont, known_dists)
    assert p2["branch_loc"] == "蓬莱2"
    assert p3["branch_loc"] == "蓬莱3"
    assert p2["branch_loc"] != p3["branch_loc"]


def test_nc05_qsr_compatibility_conflicts_and_non_sufficiency():
    """NC05: Opposite cardinal directions & extreme distance mismatch penalize; QSR alone != identity."""
    ont = load_ontology()
    rel_e_mid = extract_spatial_relations("某某镇政府向东约200米", ont)
    rel_w_mid = extract_spatial_relations("某某镇政府向西约200米", ont)
    rel_e_near = extract_spatial_relations("某某镇政府向东50米", ont)
    rel_e_far = extract_spatial_relations("某某镇政府向东600米", ont)

    # Opposite direction -> negative penalty
    delta_opp, ev_opp = check_spatial_relation_conflict(rel_e_mid, rel_w_mid)
    assert delta_opp < 0
    assert "互斥方位" in ev_opp

    # Extreme distance mismatch (near vs far) -> negative penalty
    delta_dist, ev_dist = check_spatial_relation_conflict(rel_e_near, rel_e_far)
    assert delta_dist < 0
    assert "距离差异" in ev_dist

    # Same direction alone without road/AOI/num -> supporting evidence only, never high confidence
    q_only_qsr = _make_entity(scope="烟台市", spatial_rels=rel_e_mid)
    c_only_qsr = _make_entity(scope="烟台市", spatial_rels=rel_e_mid)
    slot_score, _ = compute_slot_alignment(q_only_qsr, c_only_qsr)
    assert slot_score <= 0.15


def test_nc06_high_degree_arterial_road_damping(tmp_path):
    """NC06: High-degree arterial road intersection gets strictly smaller OSM boost than local intersection."""
    topo = {
        "geographic_scope": "测试市",
        "road_adj": {
            "主干道A": [f"支路{i}" for i in range(1, 30)] + ["主干道B"],
            "主干道B": [f"次路{i}" for i in range(1, 30)] + ["主干道A"],
            "小巷甲": ["小巷乙"],
            "小巷乙": ["小巷甲"],
        },
        "road_same_block": {},
        "aoi_roads": {},
        "aoi_dir_edges": {},
    }
    topo_file = tmp_path / "deg_osm.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    q = [
        _make_entity(scope="测试市", roads=["主干道A"]),
        _make_entity(scope="测试市", roads=["小巷甲"]),
    ]
    c = [
        _make_entity(scope="测试市", roads=["主干道B"]),
        _make_entity(scope="测试市", roads=["小巷乙"]),
    ]
    g = AddressGraph(q, c, osm_topology_path=str(topo_file))
    sim_arterial = g.get_similarity_matrix()[0, 0]
    sim_local = g.get_similarity_matrix()[1, 1]
    assert sim_arterial < sim_local


def test_nc07_absent_true_match_routed_to_unmatched():
    """NC07: When all candidate scores are below unmatch_th, Hungarian assigns to dummy (None)."""
    unmatch_th = 0.62
    fused = np.array([[0.31, 0.45, 0.58]], dtype=np.float64)
    n_q, n_c = fused.shape
    cost_mat = np.full((n_q, n_c + n_q), unmatch_th, dtype=np.float64)
    cost_mat[:, :n_c] = fused
    r_ind, c_ind = linear_sum_assignment(-cost_mat)
    assert c_ind[0] >= n_c  # Routed to dummy column


def test_nc08_conformal_calibrator_hard_gates():
    """NC08: validate_calibrator rejects under-sampled, inverted, or non-independent calibrators."""
    # 1. Insufficient negatives (n_neg_cal=4 for alpha=0.02 requires >= 49)
    bad_small = {
        "conformal_sla_enabled": True,
        "alpha": 0.02,
        "conformal_accept_th": 0.90,
        "reject_th": 0.35,
        "calibration_stats": {
            "independent_cal_split": True,
            "n_neg_cal": 4,
            "accept_operator": ">",
        },
        "weights": [0.0] * 7,
        "mean": [0.0] * 7,
        "std": [1.0] * 7,
        "bias": 0.0,
    }
    ok, reason = validate_calibrator(bad_small)
    assert not ok
    assert "n_neg_cal" in reason

    # 2. Inverted thresholds (accept_th <= reject_th)
    bad_inv = {
        **bad_small,
        "conformal_accept_th": 0.1673,
        "reject_th": 0.55,
        "calibration_stats": {"independent_cal_split": True, "n_neg_cal": 60, "accept_operator": ">"},
    }
    ok, reason = validate_calibrator(bad_inv)
    assert not ok
    assert "inverted" in reason.lower()

    # 3. Non-independent OOF calibration
    bad_oof = {
        **bad_small,
        "calibration_stats": {"independent_cal_split": False, "n_neg_cal": 60, "accept_operator": ">"},
    }
    ok, reason = validate_calibrator(bad_oof)
    assert not ok
    assert "independent" in reason.lower()

    # 4. Valid independent split-conformal calibrator passes & respects strict '>' tie rule
    rng = np.random.default_rng(42)
    X_pos = rng.normal(loc=1.5, scale=0.5, size=(60, 7))
    X_neg = rng.normal(loc=-1.5, scale=0.5, size=(60, 7))
    X_tr = np.vstack([X_pos, X_neg])
    y_tr = np.array([1.0] * 60 + [0.0] * 60)
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    w, b = fit_logistic_l2((X_tr - mu) / sd, y_tr)
    valid_cal = {
        "conformal_sla_enabled": True,
        "alpha": 0.02,
        "conformal_accept_th": 0.85,
        "reject_th": 0.35,
        "calibration_stats": {
            "independent_cal_split": True,
            "n_neg_cal": 60,
            "accept_operator": ">",
        },
        "weights": w.tolist(),
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "bias": float(b),
    }
    ok, reason = validate_calibrator(valid_cal)
    assert ok, f"Unexpected validation error: {reason}"
    p_hi = predict_calibrated_prob(valid_cal, X_pos[0])
    p_lo = predict_calibrated_prob(valid_cal, X_neg[0])
    assert p_hi > 0.85 > p_lo


def test_nc09_hungarian_global_conflict_resolution():
    """NC09: Two queries competing for one candidate -> Hungarian maximizes global utility."""
    unmatch_th = 0.62
    # Q0 strongly prefers C0 (0.95) and poorly matches C1 (0.40)
    # Q1 slightly prefers C0 (0.82) but also matches C1 well (0.80)
    fused = np.array([
        [0.95, 0.40],
        [0.82, 0.80],
    ], dtype=np.float64)
    cost_mat = np.full((2, 4), unmatch_th, dtype=np.float64)
    cost_mat[:, :2] = fused
    r_ind, c_ind = linear_sum_assignment(-cost_mat)
    assign = {int(r): int(c) for r, c in zip(r_ind, c_ind)}
    assert assign[0] == 0
    assert assign[1] == 1


def test_nc10_new_city_graceful_degradation_no_hardcoding():
    """NC10: New city with default ontology and no OSM file parses cleanly without Yantai hardcoding."""
    ont = load_ontology()  # default ontology (empty region_prefixes)
    parser = AddressParser(ont, known_districts=["工业园区"], use_mgeo=False)
    parsed = parser.parse("江苏省苏州市工业园区星湖街328号创意产业园对面")
    assert "星湖街" in parsed["roads"]
    assert "328" in parsed["house_nums"]
    assert any(r["rel"] == "OPPOSITE" and "创意产业园" in r["ref"] for r in parsed["spatial_rels"])

    q = [dict(parsed, scope="苏州市", dist="工业园区", branch_locs=[], branch_seqs=[])]
    c = [dict(parsed, scope="苏州市", dist="工业园区", branch_locs=[], branch_seqs=[])]
    g = AddressGraph(q, c, osm_topology_path=None)
    assert g.get_similarity_matrix()[0, 0] > 0.8


def test_wp03_osm_v2_multi_instance_aoi_preservation(tmp_path):
    """WP03: OSM v2 5-tuple aoi_dir_edges preserves multiple homonymous landmark instances."""
    topo = {
        "schema_version": "2.0",
        "geographic_scope": "烟台市",
        "road_adj": {},
        "road_same_block": {},
        "aoi_roads": {},
        "aoi_dir_edges": {
            "实验小学": [
                ["金桥大厦", "E", "mid", "way:1001", "way:2001"],
                ["海韵花园", "W", "near", "way:9999", "way:8888"],
            ]
        },
    }
    topo_file = tmp_path / "osm_v2.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    q = [
        _make_entity(scope="烟台市", spatial_rels=[{"rel": "CARDINAL", "dir": "E", "dist": "mid", "ref": "实验小学"}]),
        _make_entity(scope="烟台市", spatial_rels=[{"rel": "CARDINAL", "dir": "W", "dist": "near", "ref": "实验小学"}]),
    ]
    c = [
        _make_entity(scope="烟台市", aois=["金桥大厦"]),
        _make_entity(scope="烟台市", aois=["海韵花园"]),
    ]
    g = AddressGraph(q, c, osm_topology_path=str(topo_file))
    assert g.pair_score(0, 0) > 0.0 and g.pair_score(0, 1) == 0.0
    assert g.pair_score(1, 1) > 0.0 and g.pair_score(1, 0) == 0.0


def test_wp04_sparse_address_graph_no_dense_init():
    """WP04: AddressGraph keeps S2_qc, S4_qc, and sim_csr strictly sparse CSR."""
    q = [_make_entity(scope="烟台市", roads=["迎春大街"], aois=["万达广场"])]
    c = [
        _make_entity(scope="烟台市", roads=["迎春大街"], aois=["万达广场"]),
        _make_entity(scope="烟台市", roads=["观海路"], aois=["银座商城"]),
    ]
    g = AddressGraph(q, c)
    assert sparse.isspmatrix_csr(g.S2_qc)
    assert sparse.isspmatrix_csr(g.S4_qc)
    assert sparse.isspmatrix_csr(g.sim_csr)
    dense = g.get_similarity_matrix()
    for ci in range(len(c)):
        assert abs(g.pair_score(0, ci) - float(dense[0, ci])) < 1e-12


def test_wp04_decoupled_inference_solvers():
    """WP04: solve_assignment supports one_to_one (1:1), many_to_one (N:1), and threshold."""
    fused = np.array([
        [0.95, 0.40],
        [0.88, 0.80],
        [0.30, 0.25],
    ], dtype=np.float64)
    u_idx = [0, 1, 2]
    a_1to1 = solve_assignment(fused, u_idx, unmatch_th=0.62, mode="one_to_one")
    assert a_1to1 == {0: 0, 1: 1, 2: None}

    a_nto1 = solve_assignment(fused, u_idx, unmatch_th=0.62, mode="many_to_one")
    assert a_nto1 == {0: 0, 1: 0, 2: None}

    a_th = solve_assignment(fused, u_idx, unmatch_th=0.62, mode="threshold")
    assert a_th == {0: 0, 1: 0, 2: None}


def test_r2_01_homonymous_ambiguity_abstention_and_road_disambiguation(tmp_path):
    """R2-01: Identical (ref_name, tgt_name, dir, dist) with 2 OSM ID pairs abstains unless disambiguated by road."""
    topo = {
        "schema_version": "2.0",
        "geographic_scope": "烟台市",
        "road_adj": {},
        "road_same_block": {},
        "aoi_roads": {},
        "multi_instance_aois": {
            "实验小学": [
                {"entity_id": "way:1001", "roads": ["滨海路"]},
                {"entity_id": "way:9999", "roads": ["机场路"]},
            ],
            "万达广场": [
                {"entity_id": "way:2001", "roads": ["滨海路"]},
                {"entity_id": "way:8888", "roads": ["机场路"]},
            ],
        },
        "aoi_dir_edges": {
            "实验小学": [
                ["万达广场", "E", "mid", "way:1001", "way:2001"],
                ["万达广场", "E", "mid", "way:9999", "way:8888"],
            ]
        },
    }
    topo_file = tmp_path / "osm_ambig.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    # Case A: No local road context -> MUST ABSTAIN (ambiguity unresolved)
    q_ambig = [_make_entity(scope="烟台市", spatial_rels=[{"rel": "CARDINAL", "dir": "E", "dist": "mid", "ref": "实验小学"}])]
    c_ambig = [_make_entity(scope="烟台市", aois=["万达广场"])]
    g_ambig = AddressGraph(q_ambig, c_ambig, osm_topology_path=str(topo_file))
    assert g_ambig.pair_score(0, 0) == 0.0
    assert g_ambig.osm_ambiguity_abstentions >= 1

    # Case B: Local road context ('滨海路') disambiguates to [way:1001->way:2001]
    q_dis = [_make_entity(scope="烟台市", roads=["滨海路"], spatial_rels=[{"rel": "CARDINAL", "dir": "E", "dist": "mid", "ref": "实验小学"}])]
    c_dis = [_make_entity(scope="烟台市", aois=["万达广场"])]
    g_dis = AddressGraph(q_dis, c_dis, osm_topology_path=str(topo_file))
    assert g_dis.pair_score(0, 0) > 0.0
    assert "way:1001->way:2001" in g_dis.osm_evidence.get((0, 0), "")


def test_r2_02_wrong_city_osm_scope_blocked(tmp_path):
    """R2-02: Wrong-city OSM (Qingdao stores + Yantai OSM) and unscoped stores MUST NOT inject Yantai OSM."""
    topo = {
        "schema_version": "2.0",
        "geographic_scope": "烟台市",
        "road_adj": {"人民路": ["中山路"], "中山路": ["人民路"]},
        "road_same_block": {},
        "aoi_roads": {},
        "aoi_dir_edges": {},
    }
    topo_file = tmp_path / "yantai_only.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    # Qingdao + Qingdao with Yantai OSM -> BLOCKED
    g_qd = AddressGraph(
        [_make_entity(scope="青岛市", roads=["人民路"])],
        [_make_entity(scope="青岛市", roads=["中山路"])],
        osm_topology_path=str(topo_file),
    )
    assert g_qd.pair_score(0, 0) == 0.0
    assert len(g_qd.osm_evidence) == 0

    # DEFAULT_SCOPE + DEFAULT_SCOPE with Yantai OSM (allow_unscoped_osm=False) -> BLOCKED
    g_def = AddressGraph(
        [_make_entity(scope="DEFAULT_SCOPE", roads=["人民路"])],
        [_make_entity(scope="DEFAULT_SCOPE", roads=["中山路"])],
        osm_topology_path=str(topo_file),
        allow_unscoped_osm=False,
    )
    assert g_def.pair_score(0, 0) == 0.0

    # Yantai + Yantai with Yantai OSM -> ALLOWED
    g_yt = AddressGraph(
        [_make_entity(scope="烟台市", roads=["人民路"])],
        [_make_entity(scope="烟台市", roads=["中山路"])],
        osm_topology_path=str(topo_file),
    )
    assert g_yt.pair_score(0, 0) > 0.0


def test_r2_03_calibrator_overlap_and_fingerprint_fail_closed(tmp_path):
    """R2-03: Identical train/cal files, pair overlap, or pipeline fingerprint mismatch fail closed."""
    import pandas as pd
    from calibrate_fusion import fit_and_save_calibrator

    rows = []
    for i in range(60):
        rows.append({
            "Query编码": f"Q{i}", "Candidate编码": f"C{i}",
            "槽位结构分": 0.9 if i < 10 else 0.1,
            "图结构分": 0.8 if i < 10 else 0.0,
            "BGE全文本分": 0.9 if i < 10 else 0.3,
            "BGE纯地址分": 0.9 if i < 10 else 0.3,
            "CE全文本分": 0.0, "是否同区县_num": 1.0, "Top1_Top2分差": 0.3,
            "人工判定(1匹配/0不匹配)": 1 if i < 10 else 0,
        })
    f_same = tmp_path / "same.csv"
    pd.DataFrame(rows).to_csv(f_same, index=False)
    out_bad = tmp_path / "cal_same.json"
    fit_and_save_calibrator(str(f_same), str(f_same), str(out_bad), alpha=0.02)
    cal_bad = json.loads(out_bad.read_text(encoding="utf-8"))
    assert cal_bad["conformal_sla_enabled"] is False
    ok, reason = validate_calibrator(cal_bad)
    assert not ok

    # Full PipelineManifest match vs mismatch rejection
    full_fp = {
        "model": "BAAI/bge-large-zh-v1.5",
        "reranker": "BAAI/bge-reranker-v2-m3",
        "rerank_mode": "cascade",
        "solver": "one_to_one",
        "ontology_hash": "abc123",
        "osm_scope": "烟台市",
        "osm_sha256": "deadbeef",
        "topk_district": 10,
        "topk_global": 10,
        "unmatch_th": 0.62,
        "feature_version": "v2.5",
    }
    valid_cal = {
        "conformal_sla_enabled": True,
        "alpha": 0.02,
        "conformal_accept_th": 0.85,
        "reject_th": 0.35,
        "pipeline_fingerprint": dict(full_fp),
        "calibration_stats": {"independent_cal_split": True, "n_neg_cal": 60, "train_cal_overlap": 0},
    }
    ok_match, _ = validate_calibrator(valid_cal, runtime_fingerprint=full_fp)
    assert ok_match
    ok_diff, reason_diff = validate_calibrator(valid_cal, runtime_fingerprint={**full_fp, "rerank_mode": "off"})
    assert not ok_diff
    assert "fingerprint" in reason_diff.lower()


def test_r2_04_sparse_inference_solver():
    """R2-04: solve_assignment works directly on sparse edge dicts without dense matrices."""
    edges = {
        0: {10: 0.95, 20: 0.40},
        1: {10: 0.88, 20: 0.80},
        2: {10: 0.30},
    }
    assert solve_assignment(edges, [0, 1, 2], unmatch_th=0.62, mode="one_to_one") == {0: 10, 1: 20, 2: None}
    assert solve_assignment(edges, [0, 1, 2], unmatch_th=0.62, mode="many_to_one") == {0: 10, 1: 10, 2: None}


def test_r2_05_e2e_many_to_one_export_and_risk_states(tmp_path, monkeypatch):
    """R2-05: Mock-embedding E2E pipeline under many_to_one exports 4-sheet Excel without ValueError."""
    import types
    import pandas as pd
    import match_structured as ms

    # Mock encode_bge to deterministic normalized vectors (zero torch/HF calls!)
    def _mock_encode(texts, model_name="mock", batch_size=32):
        vecs = np.zeros((len(texts), 4), dtype=np.float64)
        for i, t in enumerate(texts):
            if "星湖街" in t or "创意园" in t:
                vecs[i] = [1.0, 0.0, 0.0, 0.0]
            else:
                vecs[i] = [0.0, 1.0, 0.0, 0.0]
        return vecs

    monkeypatch.setattr(ms, "encode_bge", _mock_encode)

    q_csv = tmp_path / "q.csv"
    c_csv = tmp_path / "c.csv"
    out_xlsx = tmp_path / "out_m2o.xlsx"

    # Two distinct query codes pointing to the SAME physical store (N:1 many_to_one!)
    pd.DataFrame([
        {"qid": "SFA_001", "qname": "超市创意园店", "qaddr": "苏州市工业园区星湖街328号创意园", "qdist": "工业园区", "qcity": "苏州市"},
        {"qid": "SFA_002", "qname": "超市星湖街店", "qaddr": "苏州市工业园区星湖街328号创意园1楼", "qdist": "工业园区", "qcity": "苏州市"},
    ]).to_csv(q_csv, index=False)
    pd.DataFrame([
        {"cid": "POS_100", "cname": "创意园旗舰店", "caddr": "工业园区星湖街328号创意园", "cdist": "工业园区", "ccity": "苏州市"},
    ]).to_csv(c_csv, index=False)

    args = types.SimpleNamespace(
        query=str(q_csv), q_sheet=None, candidates=str(c_csv), c_sheet=None,
        q_id="qid", q_name="qname", q_name2=None, q_addr="qaddr", q_addr2=None,
        q_district="qdist", q_city="qcity", q_town=None,
        c_id="cid", c_name="cname", c_addr="caddr", c_district="cdist", c_city="ccity",
        ontology=None, model="mock-bge", reranker="mock-ce", rerank_mode="off",
        no_reranker=True, no_graph=False, osm_topology=None, allow_unscoped_osm=False,
        use_mgeo=False, topk_district=5, topk_global=5, unmatch_th=0.60,
        solver="many_to_one", calibrator=None, export_al_queue=None, al_n=10,
        output=str(out_xlsx),
    )
    ms.run_pipeline(args)

    assert out_xlsx.exists()
    df_m = pd.read_excel(out_xlsx, sheet_name="匹配明细")
    df_rev = pd.read_excel(out_xlsx, sheet_name="候选反向覆盖视图")
    assert len(df_m) == 2
    assert list(df_m["Candidate编码"]) == ["POS_100", "POS_100"]
    # Without a validated calibrator, risk state MUST be HEURISTIC_ACCEPT (never CERTIFIED_ACCEPT!)
    assert set(df_m["风险决策状态"]) == {"HEURISTIC_ACCEPT"}
    assert int(df_rev.loc[0, "确认覆盖Query数"]) == 2
    assert int(df_rev.loc[0, "待复核建议Query数"]) == 0
    assert "SFA_001" in str(df_rev.loc[0, "对应Query编码"]) and "SFA_002" in str(df_rev.loc[0, "对应Query编码"])
    # Verify PipelineManifest sidecar emitted with all required keys
    from calibrate_fusion import REQUIRED_MANIFEST_KEYS
    manifest_p = out_xlsx.with_suffix(".xlsx.manifest.json")
    assert manifest_p.exists()
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    for k in REQUIRED_MANIFEST_KEYS:
        assert k in manifest_data


def test_r3_01_partial_fingerprint_rejected_fail_closed():
    """R3-01: A partial pipeline_fingerprint missing required keys MUST fail closed."""
    partial_cal = {
        "conformal_sla_enabled": True,
        "alpha": 0.02,
        "conformal_accept_th": 0.85,
        "reject_th": 0.35,
        "pipeline_fingerprint": {"model": "BAAI/bge-large-zh-v1.5"},
        "calibration_stats": {"independent_cal_split": True, "n_neg_cal": 60, "train_cal_overlap": 0},
    }
    ok, reason = validate_calibrator(partial_cal, runtime_fingerprint={"model": "BAAI/bge-large-zh-v1.5"})
    assert not ok
    assert "missing required keys" in reason.lower()


def test_r3_02_conflicting_road_context_blocks_qsr(tmp_path):
    """R3-02: If src road matches instance A but tgt road conflicts with instance A, QSR must abstain."""
    topo = {
        "schema_version": "2.0",
        "geographic_scope": "烟台市",
        "road_adj": {},
        "road_same_block": {},
        "aoi_roads": {},
        "multi_instance_aois": {
            "实验小学": [
                {"entity_id": "way:1001", "roads": ["滨海路"]},
                {"entity_id": "way:9999", "roads": ["机场路"]},
            ],
            "万达广场": [
                {"entity_id": "way:2001", "roads": ["滨海路"]},
                {"entity_id": "way:8888", "roads": ["机场路"]},
            ],
        },
        "aoi_dir_edges": {
            "实验小学": [
                ["万达广场", "E", "mid", "way:1001", "way:2001"],
                ["万达广场", "E", "mid", "way:9999", "way:8888"],
            ]
        },
    }
    topo_file = tmp_path / "osm_conflict.json"
    topo_file.write_text(json.dumps(topo, ensure_ascii=False), encoding="utf-8")

    # Query is on 滨海路 (matches way:1001), Candidate is on 机场路 (conflicts with way:2001!) -> MUST ABSTAIN
    q = [_make_entity(scope="烟台市", roads=["滨海路"], spatial_rels=[{"rel": "CARDINAL", "dir": "E", "dist": "mid", "ref": "实验小学"}])]
    c = [_make_entity(scope="烟台市", roads=["机场路"], aois=["万达广场"])]
    g = AddressGraph(q, c, osm_topology_path=str(topo_file))
    assert g.pair_score(0, 0) == 0.0
    assert g.osm_ambiguity_abstentions >= 1


def test_r3_03_connected_component_hungarian_matches_dense_global():
    """R3-03: Connected-component sparse Hungarian produces exact same global optimum as dense Hungarian."""
    # Component 1: Q0, Q1 compete for C0, C1
    # Component 2: Q2 isolated on C2
    # Component 3: Q3 below threshold
    dense = np.array([
        [0.92, 0.70, 0.00, 0.00],
        [0.88, 0.85, 0.00, 0.00],
        [0.00, 0.00, 0.77, 0.00],
        [0.00, 0.00, 0.00, 0.40],
    ], dtype=np.float64)
    sparse_edges = {
        0: {0: 0.92, 1: 0.70},
        1: {0: 0.88, 1: 0.85},
        2: {2: 0.77},
        3: {3: 0.40},
    }
    res_dense = solve_assignment(dense, [0, 1, 2, 3], unmatch_th=0.62, mode="one_to_one")
    res_sparse = solve_assignment(sparse_edges, [0, 1, 2, 3], unmatch_th=0.62, mode="one_to_one")
    assert res_sparse == res_dense == {0: 0, 1: 1, 2: 2, 3: None}
