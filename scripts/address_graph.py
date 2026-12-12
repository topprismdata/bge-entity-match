#!/usr/bin/env python3
"""
Geocoding-Free Heterogeneous Address Graph (Phase 2 of bge-entity-match).

Inspired by:
  - Amazon (EMNLP 2024): "Pretraining and Finetuning Language Models on Geospatial Networks
    for Accurate Address Matching" — framing fuzzy/incomplete addresses as an address graph.
  - Baidu Maps (KDD 2022): ERNIE-GeoL heterogeneous spatial entity graph.
  - Geo-ER (2022): neighborhood graph aggregation robust to missing/imprecise coordinates.

Core idea (zero geocoding API, zero centroid-fallback bias):
  Build a heterogeneous bipartite/multi-partite graph connecting:
    Stores (Query & Candidate)  <-->  Spatial Anchor Nodes (AOI/Landmark, Road, HouseNum, Town, District)
  Edge weights use IDF (Inverse Document Frequency) * Node-Type Priority:
    - Rare AOIs (e.g., "中海国际", "碧海苑", "丰金广场") get high weight.
    - Generic districts/long arteries (e.g., "福山区", "长江路") get down-weighted automatically.
  2-hop + damped 4-hop sparse matrix propagation computes structural graph similarity between
  every (query_store, cand_store) pair in milliseconds, bridging dual-frontage roads via shared AOIs.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

try:
    from pypinyin import lazy_pinyin
    _HAS_PYPINYIN = True
except Exception:
    _HAS_PYPINYIN = False


def _to_py(s: str) -> str:
    if not _HAS_PYPINYIN or not s:
        return ""
    return "".join(lazy_pinyin(s)).lower()


NODE_TYPE_WEIGHT = {
    "AOI": 2.4,      # Malls, residential compounds, landmarks (strongest spatial anchor)
    "ROAD_NUM": 2.0, # Road + house number pair (e.g., 蒲湾街#127)
    "ROAD": 1.2,     # Street / road name
    "NUM": 0.9,      # Standalone house number
    "TOWN": 0.8,     # Township / sub-district
    "DIST": 0.25,    # District (low weight; soft structural prior only)
}


def _clean_aoi_node(val: str, strip_prefixes: Optional[List[str]] = None) -> str:
    """Strip leading road/house-number/region prefix (config-driven, zero hardcoded cities) and generic suffixes."""
    s = re.sub(r"^.*?(?:大街|大道|路|街)\d*(?:-\d+)?(?:号|#|附\d+号?)?", "", val).strip()
    s = s or val.strip()
    if strip_prefixes:
        for pref in sorted(strip_prefixes, key=len, reverse=True):
            if pref and s.startswith(pref) and len(s) - len(pref) >= 2:
                s = s[len(pref):].strip()
    s = re.sub(r"^(?:高新区|开发区)+", "", s).strip() or s
    s = re.sub(r"(?:社区|小区|广场|城市广场|商业广场|会所|驻地|镇|街道)$", "", s).strip()
    return s if len(s) >= 2 else val.strip()


def _road_stem(r: str) -> str:
    """Normalize directional road variant to trunk stem: 振兴中路 -> 振兴路."""
    m = re.match(r"^([\u4e00-\u9fff]{2,5})[东西南北中](路|街|大道|大街)$", r)
    if m:
        return m.group(1) + m.group(2)
    return ""


def _extract_anchor_nodes(
    parsed: Dict[str, Any],
    strip_prefixes: Optional[List[str]] = None,
) -> List[Tuple[str, str, str]]:
    """
    Extract spatially scoped anchor nodes: (ntype, geographic_scope, canonical_val).
    Scoping by city/region prevents cross-city false collisions such as
    ('ROAD', '上海市', '人民路') vs ('ROAD', '烟台市', '人民路').
    """
    nodes: List[Tuple[str, str, str]] = []
    seen = set()
    scope = (parsed.get("scope") or parsed.get("city") or "DEFAULT_SCOPE").strip()

    def add(ntype: str, val: str, node_scope: str = scope):
        v = (val or "").strip()
        if not v:
            return
        key = (ntype, node_scope, v)
        if key not in seen:
            seen.add(key)
            nodes.append(key)

    for a in parsed.get("aois", []):
        if len(a) >= 2:
            add("AOI", _clean_aoi_node(a, strip_prefixes))
    for b in parsed.get("branch_locs", []):
        if len(b) >= 2:
            add("AOI", _clean_aoi_node(b, strip_prefixes))

    roads = parsed.get("roads", [])
    nums = parsed.get("house_nums", [])
    for r in roads:
        r_clean = re.sub(r"^.*?(?:省|市|区|县|街道|镇)", "", r).strip() or r
        add("ROAD", r_clean)
        stem = _road_stem(r_clean)
        if stem and stem != r_clean:
            add("ROAD", stem)
        for n in nums[:2]:
            add("ROAD_NUM", f"{r_clean}#{n}")
    for n in nums:
        add("NUM", n)

    town = (parsed.get("town") or "").replace("街道", "").replace("镇", "").strip()
    if len(town) >= 2:
        add("TOWN", town)

    dist = (parsed.get("dist") or "").strip()
    if dist:
        add("DIST", dist)

    return nodes


def _canonicalize_graph_nodes(
    all_store_nodes: List[List[Tuple[str, str, str]]]
) -> List[List[Tuple[str, str, str]]]:
    """
    Merge homophone & substring-contained AOI/ROAD anchor nodes strictly WITHIN
    the same geographic_scope (never merging across different cities!).
    """
    py_canon: Dict[Tuple[str, str, str], str] = {}
    for nodes in all_store_nodes:
        for ntype, scope, val in nodes:
            if ntype in ("AOI", "ROAD") and len(val) >= 2:
                py = _to_py(val)
                if py and (ntype, scope, py) not in py_canon:
                    py_canon[(ntype, scope, py)] = val

    # Group unique AOI stems by scope
    scope_aois: Dict[str, List[str]] = {}
    for nodes in all_store_nodes:
        for ntype, scope, val in nodes:
            if ntype == "AOI" and len(val) >= 2:
                canon = py_canon.get(("AOI", scope, _to_py(val)), val)
                scope_aois.setdefault(scope, []).append(canon)

    aoi_parents: Dict[Tuple[str, str], List[str]] = {}
    for scope, vals in scope_aois.items():
        uniq = sorted(set(vals), key=len)
        for long_v in uniq:
            if len(long_v) <= 2:
                continue
            for short_v in uniq:
                if len(short_v) >= len(long_v):
                    break
                if len(short_v) >= 2 and short_v in long_v and not short_v.isdigit():
                    aoi_parents.setdefault((scope, long_v), []).append(short_v)

    merged: List[List[Tuple[str, str, str]]] = []
    for nodes in all_store_nodes:
        out: List[Tuple[str, str, str]] = []
        seen = set()
        for ntype, scope, val in nodes:
            if ntype in ("AOI", "ROAD") and len(val) >= 2:
                val = py_canon.get((ntype, scope, _to_py(val)), val)
            if (ntype, scope, val) not in seen:
                seen.add((ntype, scope, val))
                out.append((ntype, scope, val))
            if ntype == "AOI" and (scope, val) in aoi_parents:
                for p in aoi_parents[(scope, val)][:2]:
                    if ("AOI", scope, p) not in seen:
                        seen.add(("AOI", scope, p))
                        out.append(("AOI", scope, p))
        merged.append(out)
    return merged


class AddressGraph:
    """
    Sparse heterogeneous address graph with IDF-weighted 2-hop & 4-hop propagation,
    optionally enriched with offline OpenStreetMap (OSM) Road-Road & AOI-Road topology priors.
    """

    def __init__(
        self,
        q_parsed: List[Dict[str, Any]],
        c_parsed: List[Dict[str, Any]],
        osm_topology_path: Optional[str] = None,
        strip_prefixes: Optional[List[str]] = None,
        allow_unscoped_osm: bool = False,
    ):
        self.n_q = len(q_parsed)
        self.n_c = len(c_parsed)
        self.n_stores = self.n_q + self.n_c
        self.strip_prefixes = strip_prefixes or []
        self.allow_unscoped_osm = allow_unscoped_osm
        self.osm_scope: str = ""
        self.osm_schema_version: str = ""
        self.osm_ambiguity_abstentions: int = 0

        # 1. Extract & canonicalize spatially scoped anchor nodes (ntype, scope, val)
        raw_store_nodes: List[List[Tuple[str, str, str]]] = [
            _extract_anchor_nodes(p, self.strip_prefixes) for p in q_parsed
        ] + [
            _extract_anchor_nodes(p, self.strip_prefixes) for p in c_parsed
        ]
        all_store_nodes = _canonicalize_graph_nodes(raw_store_nodes)

        # 2. Compute document frequency & IDF for each scoped anchor node
        df = Counter()
        for nodes in all_store_nodes:
            for key in nodes:
                df[key] += 1

        self.anchor_to_idx: Dict[Tuple[str, str, str], int] = {
            k: i for i, k in enumerate(df.keys())
        }
        self.idx_to_anchor: List[Tuple[str, str, str]] = list(df.keys())
        n_anchors = len(self.anchor_to_idx)

        # 3. Build store-to-anchor sparse matrix W (n_stores x n_anchors)
        rows, cols, vals = [], [], []
        for si, nodes in enumerate(all_store_nodes):
            for key in nodes:
                ntype, _scope, _val = key
                ai = self.anchor_to_idx[key]
                idf = np.log((self.n_stores + 1.0) / (df[key] + 1.0)) + 1.0
                w = NODE_TYPE_WEIGHT.get(ntype, 1.0) * idf
                rows.append(si)
                cols.append(ai)
                vals.append(w)

        W = sparse.csr_matrix((vals, (rows, cols)), shape=(self.n_stores, n_anchors), dtype=np.float64)

        # L2-normalize each store row so similarity is bounded in [0, 1]
        row_norms = np.sqrt(np.asarray(W.power(2).sum(axis=1)).ravel())
        row_norms[row_norms == 0] = 1.0
        inv_norms = sparse.diags(1.0 / row_norms)
        self.W_norm = inv_norms @ W

        # 4. 2-hop store-to-store similarity: S2 = W_norm @ W_norm.T
        S2 = (self.W_norm @ self.W_norm.T).tocsr()

        # 5. Damped 4-hop propagation via non-district anchor co-occurrence
        #    Note: preserve IDF & NodeType weights by using row-normalized W_norm instead of
        #    column-normalizing W (which would cancel uniform per-column IDF*NodeType factors).
        non_dist_mask = np.array([0.0 if t == "DIST" else 1.0 for t, _, _ in self.idx_to_anchor], dtype=np.float64)
        A_nodist = self.W_norm @ sparse.diags(non_dist_mask)
        S_nodist = (A_nodist @ A_nodist.T).tocsr()
        S_nodist.setdiag(0.0)
        s_row = np.asarray(S_nodist.sum(axis=1)).ravel()
        s_row[s_row == 0] = 1.0
        P = sparse.diags(1.0 / s_row) @ S_nodist
        S4 = (P @ P).tocsr()

        # Extract Q x C sparse CSR blocks (NO dense O(n_q * n_c) materialization!)
        s2_qc = S2[: self.n_q, self.n_q :].tocsr()
        s4_qc = S4[: self.n_q, self.n_q :].tocsr()
        s4_scaled = s4_qc.copy()
        if s4_scaled.nnz > 0:
            s4_scaled.data = np.minimum(1.0, s4_scaled.data * 3.0)
        self.S2_qc = s2_qc
        self.S4_qc = s4_qc
        sim_csr = (0.85 * s2_qc + 0.15 * s4_scaled).tocsr()
        if sim_csr.nnz > 0:
            sim_csr.data = np.clip(sim_csr.data, 0.0, 1.0)
        self.sim_csr = sim_csr

        self.q_nodes = all_store_nodes[: self.n_q]
        self.c_nodes = all_store_nodes[self.n_q :]
        self.q_scopes = [(p.get("scope") or "").strip() or "DEFAULT_SCOPE" for p in q_parsed]
        self.c_scopes = [(p.get("scope") or "").strip() or "DEFAULT_SCOPE" for p in c_parsed]
        self.q_srels = [p.get("spatial_rels", []) for p in q_parsed]
        self.c_srels = [p.get("spatial_rels", []) for p in c_parsed]
        self.df = df
        self.osm_scores: Dict[Tuple[int, int], float] = {}
        self.osm_scores_by_q: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.osm_evidence: Dict[Tuple[int, int], str] = {}
        # Tri-state spatial evidence: SUPPORTED / UNKNOWN / CONFLICT
        self.osm_state: Dict[Tuple[int, int], str] = {}

        if osm_topology_path and Path(osm_topology_path).exists():
            self._inject_osm_topology(osm_topology_path)

    def _scope_allows_osm(self, scope: str, topo_scope: str) -> bool:
        """
        R2-02 Topology Scope Binding Contract:
          - Scoped OSM (e.g. '烟台市'):
              * scope == topo_scope -> ALLOW
              * scope == 'DEFAULT_SCOPE' -> ALLOW only if allow_unscoped_osm=True
              * any other scope (e.g. '青岛市') -> BLOCK
          - Unscoped OSM ('' or 'DEFAULT_SCOPE'):
              * ALLOW only if allow_unscoped_osm=True or scope == 'DEFAULT_SCOPE'
        """
        if topo_scope and topo_scope != "DEFAULT_SCOPE":
            if scope == topo_scope:
                return True
            if scope == "DEFAULT_SCOPE":
                return self.allow_unscoped_osm
            return False
        return self.allow_unscoped_osm or (scope == "DEFAULT_SCOPE")

    def _inject_osm_topology(self, topo_path: str):
        """
        Enrich sparse Q x C similarity with degree-damped OSM spatial topology priors using
        scoped inverted indices (avoids O(n_q * n_c) all-pairs scan):
          - Enforces R2-02 scope binding contract (Query scope == Candidate scope == OSM scope)
          - Uses R2-01 real OSM object IDs (ref_osm_id, tgt_osm_id) + local road context for
            homonymous AOI disambiguation, abstaining on unresolved multi-instance ambiguity
        """
        with open(topo_path, "r", encoding="utf-8") as f:
            topo = json.load(f)
        topo_scope = (topo.get("geographic_scope") or "").strip()
        self.osm_scope = topo_scope
        self.osm_schema_version = str(topo.get("schema_version", "1.0"))

        road_adj = {k: set(v) for k, v in topo.get("road_adj", {}).items()}
        road_same_block = {k: set(v) for k, v in topo.get("road_same_block", {}).items()}
        aoi_roads_raw = topo.get("aoi_roads", {})
        aoi_dir_raw = topo.get("aoi_dir_edges", {})
        multi_inst_raw = topo.get("multi_instance_aois", {})

        # Map entity_id -> set of bordering roads for local spatial disambiguation
        entity_id_roads: Dict[str, set] = {}
        for _nm, inst_list in multi_inst_raw.items():
            for inst in inst_list:
                eid = inst.get("entity_id", "")
                if eid:
                    entity_id_roads[eid] = set(inst.get("roads", []))

        # Build canonical ref_stem -> list of (tgt_stem, dir, dist_bin, ref_osm_id, tgt_osm_id)
        aoi_dir: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
        for ref_k, nbrs in aoi_dir_raw.items():
            ref_c = _clean_aoi_node(ref_k, self.strip_prefixes)
            items = [
                (
                    _clean_aoi_node(item[0], self.strip_prefixes),
                    item[1],
                    item[2],
                    item[3] if len(item) >= 5 else "",
                    item[4] if len(item) >= 5 else "",
                )
                for item in nbrs
                if len(item) >= 3
            ]
            aoi_dir.setdefault(ref_k, []).extend(items)
            if ref_c and len(ref_c) >= 2 and ref_c != ref_k:
                aoi_dir.setdefault(ref_c, []).extend(items)

        # Build canonical AOI stem -> bordering roads map & reverse road -> AOIs map
        aoi_roads: Dict[str, set] = {}
        road_to_aois: Dict[str, set] = defaultdict(set)
        for k, v in aoi_roads_raw.items():
            ck = _clean_aoi_node(k, self.strip_prefixes)
            if len(k) >= 2 and not re.search(r"[()（）]", k):
                aoi_roads.setdefault(k, set()).update(v)
                for r in v:
                    road_to_aois[r].add(k)
            if ck and len(ck) >= 2 and not re.search(r"[()（）]", ck) and ck not in ("店", "超市", "广场", "小区"):
                aoi_roads.setdefault(ck, set()).update(v)
                for r in v:
                    road_to_aois[r].add(ck)

        # Build scoped inverted indices over candidates (O(nnz_c))
        scope_road_to_c: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        scope_aoi_to_c: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        scope_to_c_with_srels: Dict[str, List[int]] = defaultdict(list)
        c_roads_by_idx: List[set] = []
        for ci in range(self.n_c):
            c_roads_set = set()
            c_scopes = set()
            for t, sc, v in self.c_nodes[ci]:
                c_scopes.add(sc)
                if t == "ROAD":
                    scope_road_to_c[(sc, v)].append(ci)
                    c_roads_set.add(v)
                elif t == "AOI":
                    scope_aoi_to_c[(sc, v)].append(ci)
            c_roads_by_idx.append(c_roads_set)
            if self.c_srels[ci]:
                c_scopes.add(self.c_scopes[ci])
                for sc in c_scopes:
                    scope_to_c_with_srels[sc].append(ci)

        # Helper to record best OSM score per (qi, ci)
        def _update_best(best_map: Dict[int, Tuple[float, str]], ci: int, sc_val: float, ev_str: str):
            prev = best_map.get(ci)
            if prev is None or sc_val > prev[0]:
                best_map[ci] = (sc_val, ev_str)

        # Helper for R2-01: resolve QSR edge list using real OSM entity IDs & local road context.
        # Abstains (returns None) if multiple distinct OSM entity pairs match identically without disambiguation!
        def _resolve_qsr_matches(
            sr: Dict[str, str],
            nbrs: List[Tuple[str, str, str, str, str]],
            src_roads: set,
            tgt_roads: set,
            tgt_filter_fn,
        ) -> Optional[Tuple[float, str]]:
            matched_edges = []
            for tgt_stem, d8, dbin, ref_eid, tgt_eid in nbrs:
                if len(tgt_stem) < 2 or not tgt_filter_fn(tgt_stem):
                    continue
                sc_val, rel_label = 0.0, ""
                if sr["rel"] == "CARDINAL" and sr["dir"] == d8:
                    req_dist = sr.get("dist", "unspecified")
                    if req_dist in ("unspecified", dbin):
                        sc_val, rel_label = 0.42, f"{d8}/{dbin}"
                elif sr["rel"] == "OPPOSITE" and dbin == "near":
                    sc_val, rel_label = 0.36, "对面"
                elif sr["rel"] == "ADJACENT" and dbin == "near":
                    sc_val, rel_label = 0.34, "相邻"
                if sc_val > 0.0:
                    matched_edges.append((sc_val, rel_label, tgt_stem, ref_eid, tgt_eid))

            if not matched_edges:
                return None

            # R3-02: Strict non-conflicting road disambiguation (works for both multi-instance & single-instance IDs)
            distinct_eid_pairs = {(m[3], m[4]) for m in matched_edges if m[3] or m[4]}
            if len(distinct_eid_pairs) > 1:
                disambiguated = []
                for m in matched_edges:
                    ref_r = entity_id_roads.get(m[3], set())
                    tgt_r = entity_id_roads.get(m[4], set())
                    src_ok = bool(src_roads and ref_r and (src_roads & ref_r))
                    tgt_ok = bool(tgt_roads and tgt_r and (tgt_roads & tgt_r))
                    src_conflict = bool(src_roads and ref_r and not (src_roads & ref_r))
                    tgt_conflict = bool(tgt_roads and tgt_r and not (tgt_roads & tgt_r))
                    if (src_ok or tgt_ok) and not (src_conflict or tgt_conflict):
                        disambiguated.append(m)
                dis_eids = {(m[3], m[4]) for m in disambiguated if m[3] or m[4]}
                if len(dis_eids) == 1:
                    matched_edges = disambiguated
                else:
                    self.osm_ambiguity_abstentions += 1
                    return None
            elif len(distinct_eid_pairs) == 1:
                # Even for a single entity pair, abstain if BOTH sides have known bordering roads and conflict
                m0 = matched_edges[0]
                ref_r = entity_id_roads.get(m0[3], set())
                tgt_r = entity_id_roads.get(m0[4], set())
                src_conflict = bool(src_roads and ref_r and not (src_roads & ref_r))
                tgt_conflict = bool(tgt_roads and tgt_r and not (tgt_roads & tgt_r))
                if src_conflict and tgt_conflict:
                    self.osm_ambiguity_abstentions += 1
                    return None

            best = max(matched_edges, key=lambda x: x[0])
            sc_val, rel_label, tgt_stem, ref_eid, tgt_eid = best
            id_tag = f"[{ref_eid}->{tgt_eid}]" if (ref_eid and tgt_eid) else ""
            ref_c = _clean_aoi_node(sr.get("ref", ""), self.strip_prefixes)
            return sc_val, f"OSM方位兼容({tgt_stem}在{ref_c}{rel_label}{id_tag})"

        for qi in range(self.n_q):
            q_roads = [(sc, v) for t, sc, v in self.q_nodes[qi] if t == "ROAD"]
            q_aois = [(sc, v) for t, sc, v in self.q_nodes[qi] if t == "AOI"]
            q_scopes = {sc for _, sc, _ in self.q_nodes[qi]} | {self.q_scopes[qi]}
            # R2-02: filter to scopes authorized for this OSM topology file
            valid_scopes = {sc for sc in q_scopes if self._scope_allows_osm(sc, topo_scope)}
            if not valid_scopes:
                continue
            if not q_roads and not q_aois and not self.q_srels[qi]:
                continue

            q_road_set = {v for sc, v in q_roads if sc in valid_scopes}
            best_for_q: Dict[int, Tuple[float, str]] = {}

            # 1. Road <-> Road intersection & same-block hyperedge (via inverted index)
            for sc, qr in q_roads:
                if sc not in valid_scopes:
                    continue
                adj_q = road_adj.get(qr)
                if adj_q:
                    deg_q = max(1, len(adj_q))
                    for cr in adj_q:
                        if cr == qr:
                            continue
                        c_hits = scope_road_to_c.get((sc, cr))
                        if c_hits:
                            deg_c = max(1, len(road_adj.get(cr, [1])))
                            score = min(0.45, max(0.12, 1.2 / np.sqrt(deg_q * deg_c)))
                            ev = f"OSM路口({qr}×{cr})"
                            for ci in c_hits:
                                _update_best(best_for_q, ci, score, ev)

                blk_q = road_same_block.get(qr)
                if blk_q:
                    deg_q = max(1, len(blk_q))
                    for cr in blk_q:
                        if cr == qr:
                            continue
                        c_hits = scope_road_to_c.get((sc, cr))
                        if c_hits:
                            deg_c = max(1, len(road_same_block.get(cr, [1])))
                            score = min(0.38, max(0.12, 1.0 / np.sqrt(deg_q * deg_c)))
                            ev = f"OSM同街区({qr}∥{cr})"
                            for ci in c_hits:
                                _update_best(best_for_q, ci, score, ev)

                # 2b. Candidate AOI borders Query Road
                for ca in road_to_aois.get(qr, ()):
                    c_hits = scope_aoi_to_c.get((sc, ca))
                    if c_hits:
                        ev = f"OSM临街({ca}↔{qr})"
                        for ci in c_hits:
                            _update_best(best_for_q, ci, 0.40, ev)

            # 2a. Query AOI borders Candidate Road
            for sc, qa in q_aois:
                if sc not in valid_scopes:
                    continue
                for cr in aoi_roads.get(qa, ()):
                    c_hits = scope_road_to_c.get((sc, cr))
                    if c_hits:
                        ev = f"OSM临街({qa}↔{cr})"
                        for ci in c_hits:
                            _update_best(best_for_q, ci, 0.40, ev)

            # 3. Qualitative Spatial Reasoning (QSR) compatibility via OSM directed edges (with entity IDs)
            if self.q_srels[qi]:
                for sr in self.q_srels[qi]:
                    ref_c = _clean_aoi_node(sr.get("ref", ""), self.strip_prefixes)
                    nbrs = aoi_dir.get(sr.get("ref", "")) or aoi_dir.get(ref_c)
                    if not nbrs:
                        continue
                    # Gather candidate indices matching any target stem in valid_scopes
                    cand_by_stem: Dict[str, List[int]] = {}
                    for tgt_stem, _d8, _dbin, _reid, _teid in nbrs:
                        if len(tgt_stem) < 2 or tgt_stem in cand_by_stem:
                            continue
                        hits = []
                        for sc in valid_scopes:
                            hits.extend(scope_aoi_to_c.get((sc, tgt_stem), ()))
                        if hits:
                            cand_by_stem[tgt_stem] = hits
                    for tgt_stem, c_hits in cand_by_stem.items():
                        for ci in c_hits:
                            res = _resolve_qsr_matches(
                                sr,
                                nbrs,
                                q_road_set,
                                c_roads_by_idx[ci],
                                lambda s, target=tgt_stem: s == target,
                            )
                            if res is not None:
                                _update_best(best_for_q, ci, res[0], res[1])

            # 3b. Reverse QSR: Candidate has spatial_rels pointing to Query AOIs
            if q_aois:
                q_aoi_vals = [v for sc, v in q_aois if sc in valid_scopes]
                if q_aoi_vals:
                    for sc in valid_scopes:
                        for ci in scope_to_c_with_srels.get(sc, ()):
                            for sr in self.c_srels[ci]:
                                ref_c = _clean_aoi_node(sr.get("ref", ""), self.strip_prefixes)
                                nbrs = aoi_dir.get(sr.get("ref", "")) or aoi_dir.get(ref_c)
                                if not nbrs:
                                    continue
                                res = _resolve_qsr_matches(
                                    sr,
                                    nbrs,
                                    c_roads_by_idx[ci],
                                    q_road_set,
                                    lambda s: any(s == qa or (len(s) >= 2 and s in qa) for qa in q_aoi_vals),
                                )
                                if res is not None:
                                    _update_best(best_for_q, ci, res[0], res[1])

            for ci, (best_osm, best_ev) in best_for_q.items():
                self.osm_scores[(qi, ci)] = best_osm
                self.osm_scores_by_q[qi][ci] = best_osm
                self.osm_evidence[(qi, ci)] = best_ev
                self.osm_state[(qi, ci)] = "SUPPORTED"

    def pair_score(self, qi: int, ci: int) -> float:
        """O(log nnz) sparse lookup for a single (qi, ci) pair without dense matrix materialization."""
        base = float(self.sim_csr[qi, ci])
        osm = self.osm_scores_by_q.get(qi, {}).get(ci, 0.0)
        return min(1.0, base + 0.45 * osm)

    def get_similarity_matrix(self) -> np.ndarray:
        """Materialize dense Q x C similarity matrix on demand (for small/medium city partitions)."""
        mat = self.sim_csr.toarray()
        for (qi, ci), osm in self.osm_scores.items():
            mat[qi, ci] = min(1.0, mat[qi, ci] + 0.45 * osm)
        return mat

    def topk_candidates(self, qi: int, k: int = 10) -> List[int]:
        """Sparse Top-K candidate retrieval directly from CSR row + OSM neighbor dict."""
        row = self.sim_csr.getrow(qi)
        scores: Dict[int, float] = {int(c): float(v) for c, v in zip(row.indices, row.data)}
        for ci, osm in self.osm_scores_by_q.get(qi, {}).items():
            scores[ci] = min(1.0, scores.get(ci, 0.0) + 0.45 * osm)
        filtered = [(ci, sc) for ci, sc in scores.items() if sc > 0.08]
        if not filtered:
            return []
        filtered.sort(key=lambda x: -x[1])
        return [ci for ci, _ in filtered[:k]]

    def shared_anchors(self, qi: int, ci: int, max_items: int = 3) -> str:
        """Return human-readable highest-IDF shared graph anchor nodes."""
        q_set = set(self.q_nodes[qi])
        c_set = set(self.c_nodes[ci])
        common = [k for k in (q_set & c_set) if k[0] != "DIST"]
        if not common:
            return ""
        common.sort(key=lambda k: (-NODE_TYPE_WEIGHT.get(k[0], 1.0), self.df[k]))
        return ", ".join(f"{t}:{v}" for t, _sc, v in common[:max_items])
