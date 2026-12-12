#!/usr/bin/env python3
"""
Structured Store Name & Chinese Address Parser (Phase 1 of bge-entity-match v2).

Design references:
  - Meituan POI practice: 3-part store name decomposition (Brand/Subbrand + Landmark + Sequence)
  - JD.com address patents & Alibaba MGeo (GeoETA): hierarchical Chinese address element parsing
    (District / Town / Road / House Number / AOI) + relative directional noise stripping
  - Configurable YAML Ontology: zero-hardcoding adaptation across retail chains & regions
"""
import difflib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:
    from pypinyin import lazy_pinyin
    _HAS_PYPINYIN = True
except Exception:
    _HAS_PYPINYIN = False


def to_pinyin(text: str) -> str:
    """Return toneless lowercase pinyin for CJK homophone tolerance."""
    if not _HAS_PYPINYIN or not text:
        return ""
    return "".join(lazy_pinyin(text)).lower()

DEFAULT_ONTOLOGY_PATH = Path(__file__).resolve().parent.parent / "configs" / "ontology_default.yaml"

CN_NUM_MAP = {
    "一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
}

GENERIC_ROADS = {"街道", "道路", "马路", "临街", "公路", "大道", "大街"}

AOI_SUFFIX_PATTERN = (
    r"([\u4e00-\u9fffA-Za-z0-9]{2,10}(?:"
    r"万达广场|万科广场|宝龙广场|宝龙城市广场|吾悦广场|丰金广场|保利广场|"
    r"购物中心|商业广场|商贸大厦|商住大厦|商务中心|商贸城|"
    r"广场|小区|花园|花苑|苑|社区|华府|新居|家园|山庄|府邸|蓝湾|海岸|"
    r"世家|新城|商城|商厦|大厦|国际|龙城|福园|现代城|艺境|铭仕城|"
    r"会所|百货大楼|驻地|村))"
)

# ── Qualitative Spatial Relation Ontology (QSR) ──────────────────
# Axioms: cardinal inverses for directional conflict detection (EAST ⊥ WEST, NORTH ⊥ SOUTH)
CARDINAL_CANON = {
    "正东": "E", "东侧": "E", "以东": "E", "往东": "E", "向东": "E", "东": "E",
    "正西": "W", "西侧": "W", "以西": "W", "往西": "W", "向西": "W", "西": "W",
    "正南": "S", "南侧": "S", "以南": "S", "往南": "S", "向南": "S", "南": "S",
    "正北": "N", "北侧": "N", "以北": "N", "往北": "N", "向北": "N", "北": "N",
    "东北侧": "NE", "东北": "NE", "西北侧": "NW", "西北": "NW",
    "东南侧": "SE", "东南": "SE", "西南侧": "SW", "西南": "SW",
}
OPPOSITE_DIR = {"E": "W", "W": "E", "N": "S", "S": "N", "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}


def _dist_bucket(meters: Optional[int]) -> str:
    if meters is None:
        return "near"
    if meters <= 100:
        return "near"
    if meters <= 350:
        return "mid"
    return "far"


def _strip_region_and_district_prefix(text: str, ontology: Dict[str, Any]) -> str:
    """Strip configured region_prefixes and generic Chinese admin prefixes without hardcoding any city."""
    s = text.strip()
    prefixes = sorted(ontology.get("region_prefixes", []), key=len, reverse=True)
    changed = True
    while changed and s:
        changed = False
        for p in prefixes:
            if p and s.startswith(p) and len(s) - len(p) >= 2:
                s = s[len(p):].strip()
                changed = True
        m = re.match(r"^[\u4e00-\u9fff]{2,3}(?:省|市|区|县)", s)
        if m and len(s) - m.end() >= 2:
            s = s[m.end():].strip()
            changed = True
    return s


def extract_spatial_relations(raw_addr: Any, ontology: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Qualitative Spatial Ontology Extractor:
    Turns relative Chinese address clauses into typed spatial triples:
      (rel_type, direction, dist_bin, ref_landmark)
    Examples:
      '西关海德大酒店对面'       -> {rel: 'OPPOSITE', dir: '',   dist: 'near',        ref: '西关海德大酒店'}
      '莱山镇政府驻地向东约200米' -> {rel: 'CARDINAL', dir: 'E',  dist: 'mid',         ref: '莱山镇政府驻地'}
      '国苑小区南门西60米'       -> {rel: 'CARDINAL', dir: 'W',  dist: 'near',        ref: '国苑小区南门'}
      '幸福五村幸芝里(海港医院西南)' -> {rel: 'CARDINAL', dir: 'SW', dist: 'unspecified', ref: '海港医院'}
    """
    t = normalize_common(raw_addr, ontology)
    if not t:
        return []
    triples: List[Dict[str, str]] = []
    seen = set()

    # 1. OPPOSITE (对面 / 正对面 / 斜对面)
    for m in re.finditer(r"([\u4e00-\u9fffA-Za-z0-9]{2,14}?)(?:正对面|斜对面|对面)", t):
        ref = _strip_region_and_district_prefix(m.group(1), ontology)
        if len(ref) >= 2 and ("OPPOSITE", ref) not in seen:
            seen.add(("OPPOSITE", ref))
            triples.append({"rel": "OPPOSITE", "dir": "", "dist": "near", "ref": ref})

    # 2. CARDINAL_OFFSET (e.g., 向东约200米, 西北侧140米, 往南100米, 西南)
    dir_pat = r"(东北侧|西北侧|东南侧|西南侧|正东|正西|正南|正北|东侧|西侧|南侧|北侧|以东|以西|以南|以北|往东|往西|往南|往北|向东|向西|向南|向北|东北|西北|东南|西南|东|西|南|北)"
    for m in re.finditer(
        r"([\u4e00-\u9fffA-Za-z0-9]{2,14}?)" + dir_pat + r"(?:方向)?(?:约)?(\d{1,4})?米?",
        t,
    ):
        ref_raw, dir_kw, dist_str = m.group(1), m.group(2), m.group(3)
        # Skip if dir_kw is part of a road/district name like 东路/南街/北关/东关 without distance
        if dist_str is None and len(dir_kw) == 1:
            continue
        ref = _strip_region_and_district_prefix(ref_raw, ontology)
        ref = re.sub(r"[()（）,，\s]+", "", ref)
        if len(ref) < 2:
            continue
        cdir = CARDINAL_CANON.get(dir_kw, "")
        dbin = _dist_bucket(int(dist_str)) if dist_str else "unspecified"
        key = ("CARDINAL", cdir, ref)
        if cdir and key not in seen:
            seen.add(key)
            triples.append({"rel": "CARDINAL", "dir": cdir, "dist": dbin, "ref": ref})

    # 3. ADJACENT (旁 / 旁边 / 紧邻 / 靠近)
    for m in re.finditer(r"([\u4e00-\u9fffA-Za-z0-9]{2,12}?)(?:旁边|旁|紧邻|附近)", t):
        ref = _strip_region_and_district_prefix(m.group(1), ontology)
        if len(ref) >= 2 and ("ADJACENT", ref) not in seen:
            seen.add(("ADJACENT", ref))
            triples.append({"rel": "ADJACENT", "dir": "", "dist": "near", "ref": ref})

    return triples


def check_spatial_relation_conflict(q_rels: List[Dict[str, str]], c_rels: List[Dict[str, str]]) -> Tuple[float, str]:
    """
    Qualitative Spatial Reasoning (QSR) compatibility check:
      - Same reference landmark & identical cardinal direction (with compatible distance bucket) -> +0.08
      - Same reference landmark & identical cardinal direction but extreme distance mismatch (near vs far) -> -0.05
      - Same reference landmark & opposite cardinal direction (e.g., EAST vs WEST) -> conflict penalty (-0.12)
      - Same reference landmark & matching OPPOSITE or ADJACENT -> +0.06
    Note: QSR compatibility is supporting spatial evidence, NEVER sufficient for entity identity equivalence.
    """
    if not q_rels or not c_rels:
        return 0.0, ""
    for qr in q_rels:
        for cr in c_rels:
            r1, r2 = qr.get("ref", ""), cr.get("ref", "")
            if not r1 or not r2:
                continue
            same_ref = (r1 == r2) or (len(r1) >= 3 and r1 in r2) or (len(r2) >= 3 and r2 in r1)
            if not same_ref:
                continue
            if qr["rel"] == "CARDINAL" and cr["rel"] == "CARDINAL":
                d1, d2 = qr["dir"], cr["dir"]
                b1, b2 = qr.get("dist", "unspecified"), cr.get("dist", "unspecified")
                if d1 == d2:
                    if {b1, b2} == {"near", "far"}:
                        return -0.05, f"△同向距离差异({r1}:{d1},{b1} vs {b2})"
                    return 0.08, f"✓同向方位兼容({r1}:{d1})"
                if OPPOSITE_DIR.get(d1) == d2:
                    return -0.12, f"✗互斥方位({r1}:{d1} vs {d2})"
            elif qr["rel"] == cr["rel"] and qr["rel"] in ("OPPOSITE", "ADJACENT"):
                return 0.06, f"✓同参照物兼容({r1}:{qr['rel']})"
    return 0.0, ""


def load_ontology(path: Optional[str] = None) -> Dict[str, Any]:
    """Load ontology YAML config with safe defaults."""
    cfg_path = Path(path) if path else DEFAULT_ONTOLOGY_PATH
    if not cfg_path.exists():
        return {
            "brand_noise": [],
            "subbrand_map": {},
            "district_alias": {},
            "typo_alias": {},
            "region_prefixes": [],
            "weights": {
                "ce_full": 0.38, "ce_addr": 0.22, "slot_score": 0.25,
                "bge_full": 0.08, "bge_addr": 0.07, "same_district_bonus": 0.02,
            },
            "thresholds": {"unmatched": 0.56, "high_confidence": 0.78},
        }
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def normalize_district(district: Any, ontology: Dict[str, Any]) -> str:
    if district is None or (isinstance(district, float) and district != district):
        return ""
    s = str(district).strip()
    alias = ontology.get("district_alias", {}) or {}
    return alias.get(s, s)


def normalize_common(text: Any, ontology: Dict[str, Any]) -> str:
    """Full-width normalization, Chinese branch numeral normalization, and ontology typo aliases."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    t = str(text).strip()
    if not t or t.lower() == "nan":
        return ""
    t = t.translate(str.maketrans("０１２３４５６７８９（）()＃", "0123456789(())#"))
    t = re.sub(
        r"([一二三四五六七八九十])(店|号|期)",
        lambda m: CN_NUM_MAP[m.group(1)] + m.group(2),
        t,
    )
    for src, dst in (ontology.get("typo_alias", {}) or {}).items():
        t = t.replace(src, dst)
    return t


def parse_store_name(
    raw_name: Any,
    ontology: Dict[str, Any],
    known_districts: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Meituan-style 3-part store name parser:
      raw_name -> {subbrand, branch_loc, branch_seq}
    """
    t = normalize_common(raw_name, ontology)
    if not t:
        return {"subbrand": "", "branch_loc": "", "branch_seq": ""}

    # 1. Detect canonical subbrand
    subbrand = ""
    for kw, canonical in (ontology.get("subbrand_map", {}) or {}).items():
        if kw in t:
            subbrand = canonical
            break

    # 2. Prefer parenthesized branch suffix when meaningful, e.g. 烟台家家悦(黄务隆中店)
    m = re.search(r"\(([^()]+)\)", t)
    core = m.group(1).strip() if (m and len(m.group(1).strip()) >= 2) else t

    # 3. Strip region prefixes and brand noise
    strip_terms = list(ontology.get("region_prefixes", []) or []) + list(
        ontology.get("brand_noise", []) or []
    )
    for term in sorted(strip_terms, key=len, reverse=True):
        if term:
            core = core.replace(term, "")
    core = re.sub(r"(分店|店)$", "", core)
    core = re.sub(r"[\s\.\-_·]+", "", core)

    # 4. Separate trailing branch sequence number (e.g. 牟平2 -> loc='牟平', seq='2')
    seq_m = re.search(r"(\d+)号?$", core)
    branch_seq = seq_m.group(1) if seq_m else ""
    loc = re.sub(r"\d+号?$", "", core).strip()

    # 5. Strip leading district prefix ONLY if >= 2 non-digit chars remain
    loc_nodist = loc
    dist_variants = set()
    if known_districts:
        for d in known_districts:
            if d:
                dist_variants.add(d)
                if len(d) >= 3 and d[-1] in ("区", "市", "县"):
                    dist_variants.add(d[:-1])
        dist_variants.update({"开发区", "高新区"})
        for d in sorted(dist_variants, key=len, reverse=True):
            if loc_nodist.startswith(d) and len(loc_nodist) - len(d) >= 2:
                loc_nodist = loc_nodist[len(d):]
                break

    # If the remaining loc is itself a bare district name (e.g. 蓬莱3店 -> loc='蓬莱', seq='3'),
    # keep the sequence attached (e.g. '蓬莱3') so it NEVER falsely matches other stores in 蓬莱!
    final_loc = loc_nodist if loc_nodist else loc
    if final_loc in dist_variants and branch_seq:
        final_loc = f"{final_loc}{branch_seq}"

    return {
        "subbrand": subbrand,
        "branch_loc": final_loc,
        "branch_seq": branch_seq,
    }


class AddressParser:
    """
    Hierarchical Chinese Address Parser.
    Supports optional MGeo GeoETA (damo/mgeo_geographic_elements_tagging_chinese_base)
    with deterministic regex/ontology fallback.
    """

    def __init__(self, ontology: Dict[str, Any], known_districts: Optional[List[str]] = None, use_mgeo: bool = False):
        self.ontology = ontology
        self.known_districts = known_districts or []
        self._mgeo_pipe = None
        if use_mgeo:
            try:
                from modelscope.pipelines import pipeline
                from modelscope.utils.constant import Tasks

                self._mgeo_pipe = pipeline(
                    task=Tasks.token_classification,
                    model="damo/mgeo_geographic_elements_tagging_chinese_base",
                )
            except Exception as e:
                print(f"[WARN] MGeo unavailable ({e}); falling back to rule-based parser.")

    def parse(self, raw_addr: Any) -> Dict[str, Any]:
        t = normalize_common(raw_addr, self.ontology)
        if not t:
            return {"town": "", "roads": [], "house_nums": [], "aois": [], "spatial_rels": [], "clean_addr": ""}

        # Extract Qualitative Spatial Relations BEFORE stripping directional clauses!
        spatial_rels = extract_spatial_relations(raw_addr, self.ontology)

        # Strip relative directional noise (e.g., 西北侧140米, 对面, 附近) for clean slot parsing
        t_clean = re.sub(
            r"(东|南|西|北|东北|西北|东南|西南|东侧|西侧|南侧|北侧|内|旁|旁边|对面|附近|以东|以西|以南|以北)\s*\d*米?",
            " ",
            t,
        )
        for pref in (self.ontology.get("region_prefixes", []) or []):
            t_clean = t_clean.replace(pref, "")

        town = ""
        roads: List[str] = []
        hnums: List[str] = []
        aois: List[str] = []

        # Optional MGeo GeoETA tagging
        if self._mgeo_pipe is not None:
            try:
                res = self._mgeo_pipe(input=t_clean)
                for item in res.get("output", []):
                    etype = item.get("type", "")
                    span = item.get("span", "").strip()
                    if not span:
                        continue
                    if etype == "town" and not town:
                        town = span.replace("办事处", "")
                    elif etype == "road":
                        roads.append(span)
                    elif etype == "roadno":
                        hnums.append(re.sub(r"[号#]", "", span))
                    elif etype in ("poi", "subpoi", "community"):
                        aois.append(span)
            except Exception:
                pass

        # Deterministic rule extraction (also supplements MGeo)
        if not town:
            town_m = re.findall(r"([\u4e00-\u9fff]{2,5}(?:街道办事处|街道|镇|乡))", t_clean)
            if town_m:
                town = town_m[0].replace("办事处", "")

        # Strip administrative / scenic prefixes before road regex to avoid swallowing prefixes
        # e.g. '省龙口市徐福街' -> '徐福街', '海黄金海岸碧海路' -> '碧海路'
        t_road_src = re.sub(
            r"(?:[\u4e00-\u9fff]{1,5}(?:省|市|区|县|街道办事处|街道|镇|乡)|旅游度假区|经济技术开发区|高新技术产业开发区|黄金海岸|东海|开发区|高新区)",
            " ",
            t_clean,
        )
        rule_roads = re.findall(
            r"([\u4e00-\u9fff0-9]{1,6}(?:中路|东路|西路|南路|北路|大街|大道|路|街|省道|国道|县道|线))",
            t_road_src,
        )
        for r in rule_roads:
            if r not in GENERIC_ROADS and len(r) >= 2 and r not in roads:
                roads.append(r)

        rule_nums = re.findall(r"(\d+(?:-\d+)?)\s*(?:号|#|附\d+号?)", t)
        if not rule_nums:
            rule_nums = re.findall(r"(?:路|街|大道)(\d+(?:-\d+)?)", t)
        for h in rule_nums:
            h_clean = re.sub(r"[号#]", "", h)
            if h_clean and h_clean not in hnums:
                hnums.append(h_clean)

        rule_aois = re.findall(AOI_SUFFIX_PATTERN, t_clean)
        dist_variants = set(self.known_districts) | {"开发区", "高新区"}
        for d in list(dist_variants):
            if len(d) >= 3 and d[-1] in ("区", "市", "县"):
                dist_variants.add(d[:-1])
        for a in rule_aois:
            for d in sorted(dist_variants, key=len, reverse=True):
                if a.startswith(d) and len(a) - len(d) >= 2:
                    a = a[len(d):]
                    break
            if len(a) >= 2 and a not in aois:
                aois.append(a)

        return {
            "town": town,
            "roads": list(dict.fromkeys(roads)),
            "house_nums": list(dict.fromkeys(hnums)),
            "aois": list(dict.fromkeys(aois)),
            "spatial_rels": spatial_rels,
            "clean_addr": re.sub(r"\s+", " ", t_clean).strip(),
        }


def _list_overlap(list_a: List[str], list_b: List[str]) -> Tuple[float, List[str]]:
    if not list_a or not list_b:
        return 0.0, []
    hits: List[str] = []
    best = 0.0
    for a in list_a:
        pa = to_pinyin(a) if len(a) >= 2 else ""
        for b in list_b:
            if a == b:
                best = 1.0
                hits.append(a)
            elif (len(a) >= 2 and a in b) or (len(b) >= 2 and b in a):
                best = max(best, 0.85)
                hits.append(a if len(a) <= len(b) else b)
            elif pa and len(b) >= 2 and pa == to_pinyin(b):
                best = max(best, 0.95)
                hits.append(f"{a}≈{b}(同音)")
            else:
                r = difflib.SequenceMatcher(None, a, b).ratio()
                if r >= 0.72:
                    best = max(best, r)
                    hits.append(f"{a}≈{b}")
    return best, list(dict.fromkeys(hits))


def compute_slot_alignment(q_parsed: Dict[str, Any], c_parsed: Dict[str, Any]) -> Tuple[float, str]:
    """
    Slot-level alignment score + human-readable evidence string.
    Priority: AOI/Landmark (0.45) > Road (0.25) > House Number (0.15) > Town (0.10) > Branch Seq (0.05).
    """
    evidences: List[str] = []

    q_landmarks = list(dict.fromkeys(q_parsed.get("aois", []) + q_parsed.get("branch_locs", [])))
    c_landmarks = list(dict.fromkeys(c_parsed.get("aois", []) + c_parsed.get("branch_locs", [])))
    aoi_s, aoi_hits = _list_overlap(q_landmarks, c_landmarks)
    if aoi_hits:
        evidences.append(f"✓地标/AOI({','.join(aoi_hits[:2])})")

    q_roads = q_parsed.get("roads", [])
    c_roads = c_parsed.get("roads", [])
    road_s, road_hits = _list_overlap(q_roads, c_roads)
    if road_hits:
        evidences.append(f"✓道路({','.join(road_hits[:2])})")
    elif q_roads and c_roads:
        evidences.append(f"△道路不同({q_roads[0]} vs {c_roads[0]})")

    num_s, num_hits = _list_overlap(q_parsed.get("house_nums", []), c_parsed.get("house_nums", []))
    if num_hits:
        evidences.append(f"✓门牌({','.join(num_hits[:2])}号)")

    town_hit = False
    t_q = (q_parsed.get("town") or "").replace("街道", "").replace("镇", "")
    t_c = (c_parsed.get("town") or "").replace("街道", "").replace("镇", "")
    if t_q and t_c and (t_q in t_c or t_c in t_q):
        town_hit = True
        evidences.append(f"✓乡镇({t_c})")

    seq_hit = False
    seq_conflict = False
    q_seqs = q_parsed.get("branch_seqs", [])
    c_seqs = c_parsed.get("branch_seqs", [])
    if q_seqs and c_seqs:
        common_seq = [s for s in c_seqs if s in q_seqs]
        if common_seq:
            seq_hit = True
            evidences.append(f"✓序号({common_seq[0]}店)")
        else:
            # Penalize explicit sequence conflict (e.g., 水道2店 vs 水道1店, 万达1店 vs 万达2店)
            seq_conflict = True
            aoi_s *= 0.75
            evidences.append(f"✗序号冲突({q_seqs[0]}店 vs {c_seqs[0]}店)")

    # Normalize slot score: AOI/landmark match is the primary spatial anchor
    # (prevents penalizing "dual-frontage" malls/compounds where road names differ)
    base = 0.45 * aoi_s + 0.25 * road_s + 0.15 * num_s + (0.10 if town_hit else 0.0) + (0.05 if seq_hit else 0.0)
    if aoi_s >= 0.85 and not seq_conflict:
        score = min(1.0, max(base, 0.70 + 0.20 * road_s + 0.10 * num_s))
    elif road_s >= 0.85 and num_s >= 0.85 and not seq_conflict:
        score = min(1.0, max(base, 0.78 + 0.15 * aoi_s))
    else:
        score = base
    if seq_conflict:
        score = max(0.0, score - 0.15)
    # Qualitative Spatial Relation consistency / conflict check (e.g. EAST vs WEST penalty)
    qsr_delta, qsr_ev = check_spatial_relation_conflict(
        q_parsed.get("spatial_rels", []), c_parsed.get("spatial_rels", [])
    )
    if qsr_ev:
        evidences.append(qsr_ev)
    score = max(0.0, min(1.0, score + qsr_delta))

    ev_str = " | ".join(evidences) if evidences else "无显式槽位命中"
    return round(score, 4), ev_str


def format_parsed_summary(p: Dict[str, Any]) -> str:
    locs = ",".join(p.get("branch_locs", [])[:2]) or "-"
    seqs = ",".join(p.get("branch_seqs", [])[:1])
    roads = ",".join(p.get("roads", [])[:2]) or "-"
    nums = ",".join(p.get("house_nums", [])[:2]) or "-"
    aois = ",".join(p.get("aois", [])[:2]) or "-"
    return f"地标:{locs}{seqs} | 路:{roads} | 门牌:{nums} | AOI:{aois}"
