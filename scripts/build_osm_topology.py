#!/usr/bin/env python3
"""
Extract Offline Spatial Topology Prior Graph from OpenStreetMap (.osm.pbf).

Geocoding-Free Design:
  Instead of projecting fuzzy store addresses to fragile point coordinates, this script
  extracts pure topological relationships directly from open-source OSM road networks
  and AOI polygons/POIs:
    1. road_intersections: Road_A <-> Road_B (exact shared OSM junction nodes)
    2. aoi_borders_road:   AOI -> [Road_1, Road_2, ...] (roads within radius_m of AOI)
  Because only internal OSM topology is extracted (never comparing OSM WGS-84 coordinates
  against Amap GCJ-02 coordinates), it is 100% immune to GCJ-02 coordinate offset!

Usage:
  python3 scripts/build_osm_topology.py \
    --pbf /path/to/shandong-latest.osm.pbf \
    --bbox 119.55,36.25,121.95,38.40 \
    --radius-m 150 \
    --output configs/osm_yantai_topology.json
"""
import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import osmium
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree


def clean_osm_road(name: str) -> str:
    if not name:
        return ""
    s = name.strip()
    # Keep primary Chinese name before semicolon/slash/English
    s = re.split(r"[;/（(]", s)[0].strip()
    return s


def clean_osm_aoi(name: str) -> str:
    if not name:
        return ""
    s = name.strip()
    s = re.split(r"[;/]", s)[0].strip()
    return s


class OSMTopologyExtractor(osmium.SimpleHandler):
    def __init__(self, bbox: Tuple[float, float, float, float]):
        super().__init__()
        self.min_lon, self.min_lat, self.max_lon, self.max_lat = bbox
        # node_id -> set of road names touching this node (exact intersections!)
        self.node_roads: Dict[int, Set[str]] = defaultdict(set)
        # List of (way_id, road_name, LineString) for spatial indexing
        self.road_geoms: List[Tuple[str, str, LineString]] = []
        # All highway lines (including unnamed connectors) for closed Street Block polygonization
        self.all_highway_lines: List[LineString] = []
        # List of (osm_entity_id, aoi_name, geometry_for_road_border, centroid_point)
        self.aoi_objs: List[Tuple[str, str, object, Point]] = []
        self.road_names: Set[str] = set()
        self.aoi_names: Set[str] = set()

    def _in_bbox(self, lon: float, lat: float) -> bool:
        return (self.min_lon <= lon <= self.max_lon) and (self.min_lat <= lat <= self.max_lat)

    def node(self, n):
        if not n.location.valid():
            return
        lon, lat = n.location.lon, n.location.lat
        if not self._in_bbox(lon, lat):
            return
        tags = n.tags
        name = tags.get("name") or tags.get("name:zh")
        if not name:
            return
        if any(k in tags for k in ("shop", "amenity", "landuse", "building", "place", "leisure", "tourism")):
            cname = clean_osm_aoi(name)
            if len(cname) >= 2:
                pt = Point(lon, lat)
                self.aoi_objs.append((f"node:{n.id}", cname, pt, pt))
                self.aoi_names.add(cname)

    def way(self, w):
        tags = w.tags
        is_highway = "highway" in tags
        name = tags.get("name") or tags.get("name:zh")
        if not name and not is_highway:
            return
        coords = []
        node_ids = []
        in_box = False
        for nd in w.nodes:
            if nd.location.valid():
                lon, lat = nd.location.lon, nd.location.lat
                if self._in_bbox(lon, lat):
                    in_box = True
                coords.append((lon, lat))
                node_ids.append(nd.ref)
        if not in_box or len(coords) < 2:
            return

        if is_highway:
            hw_type = tags.get("highway", "")
            # Exclude footpaths/steps/cycleways from urban block boundaries
            if hw_type not in ("footway", "path", "steps", "cycleway", "pedestrian", "corridor"):
                self.all_highway_lines.append(LineString(coords))
            if name:
                rname = clean_osm_road(name)
                if len(rname) >= 2:
                    self.road_names.add(rname)
                    for nid in node_ids:
                        self.node_roads[nid].add(rname)
                    self.road_geoms.append((f"way:{w.id}", rname, LineString(coords)))
        elif name and any(k in tags for k in ("landuse", "building", "shop", "amenity", "leisure", "place", "tourism")):
            cname = clean_osm_aoi(name)
            if len(cname) >= 2:
                xs = [c[0] for c in coords]
                ys = [c[1] for c in coords]
                centroid = Point(sum(xs) / len(xs), sum(ys) / len(ys))
                # Preserve actual polygon footprint for closed AOI ways (better frontage detection than centroid!)
                if len(coords) >= 4 and coords[0] == coords[-1]:
                    try:
                        geom = Polygon(coords)
                        if not geom.is_valid:
                            geom = centroid
                    except Exception:
                        geom = centroid
                else:
                    geom = LineString(coords)
                self.aoi_objs.append((f"way:{w.id}", cname, geom, centroid))
                self.aoi_names.add(cname)


def _bearing_to_8dir(dx_m: float, dy_m: float) -> str:
    """Convert relative meter offset (dx=East, dy=North) to 8-wind cardinal direction."""
    angle = (math.degrees(math.atan2(dy_m, dx_m)) + 360.0) % 360.0
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int(((angle + 22.5) % 360.0) // 45.0)
    return dirs[idx]


def build_topology(
    pbf_path: str,
    bbox: Tuple[float, float, float, float],
    radius_m: float = 150.0,
    scope: str = "DEFAULT_SCOPE",
) -> dict:
    t0 = time.time()
    handler = OSMTopologyExtractor(bbox)
    handler.apply_file(pbf_path, locations=True, idx="flex_mem")
    print(
        f"[OSM] Parsed {pbf_path} in {time.time() - t0:.1f}s | "
        f"unique roads={len(handler.road_names)}, road_ways={len(handler.road_geoms)}, "
        f"unique AOIs={len(handler.aoi_names)}, aoi_objs={len(handler.aoi_objs)}"
    )

    # 1. Exact Road <-> Road intersections via shared OSM junction nodes
    road_adj: Dict[str, Set[str]] = defaultdict(set)
    for nid, rset in handler.node_roads.items():
        if len(rset) >= 2:
            rlist = sorted(rset)
            for i in range(len(rlist)):
                for j in range(i + 1, len(rlist)):
                    road_adj[rlist[i]].add(rlist[j])
                    road_adj[rlist[j]].add(rlist[i])

    # 2. AOI -> bordering roads via Shapely STRtree
    #    Use tighter 45m buffer around real polygon footprints vs radius_m around point POIs.
    mid_lat = 0.5 * (bbox[1] + bbox[3])
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(mid_lat))
    deg_pt_buf = max(radius_m / 111320.0, radius_m / (km_per_deg_lon * 1000.0))
    deg_poly_buf = max(45.0 / 111320.0, 45.0 / (km_per_deg_lon * 1000.0))

    road_lines = [g for _, _, g in handler.road_geoms]
    road_line_names = [rn for _, rn, _ in handler.road_geoms]
    tree = STRtree(road_lines)

    # Deduplicate same-name AOI objects ONLY if within 150m of an already-kept instance
    # (prevents collapsing distinct homonymous schools/hotels/malls in different parts of the city!)
    distinct_aois: List[Tuple[str, str, object, Point]] = []
    kept_by_name: Dict[str, List[Point]] = defaultdict(list)
    for eid, aname, geom, pt in handler.aoi_objs:
        if len(aname) < 2 or re.search(r"[()（）]", aname):
            continue
        is_near_dup = False
        for prev_pt in kept_by_name[aname]:
            dx = (pt.x - prev_pt.x) * km_per_deg_lon * 1000.0
            dy = (pt.y - prev_pt.y) * km_per_deg_lat * 1000.0
            if math.hypot(dx, dy) < 150.0:
                is_near_dup = True
                break
        if not is_near_dup:
            kept_by_name[aname].append(pt)
            distinct_aois.append((eid, aname, geom, pt))

    aoi_roads: Dict[str, Set[str]] = defaultdict(set)
    entity_roads: Dict[str, List[str]] = {}
    for eid, aoi_name, geom, _ in distinct_aois:
        buf = geom.buffer(deg_poly_buf if isinstance(geom, Polygon) else deg_pt_buf)
        hit_idxs = tree.query(buf, predicate="intersects")
        r_hits = sorted({road_line_names[int(idx)] for idx in hit_idxs})
        if r_hits:
            entity_roads[eid] = r_hits
            aoi_roads[aoi_name].update(r_hits)

    # 3. Street Block Hyperedges (HGI KDD 2023 / HygMap IJCAI):
    #    Polygonize OSM road network into closed urban blocks (0.005 km^2 ~ 1.0 km^2).
    #    Two parallel roads bounding the same commercial/residential block share a hyperedge!
    t_blk = time.time()
    deg2_to_km2 = km_per_deg_lat * km_per_deg_lon
    block_buf_deg = 25.0 / 111320.0

    merged_net = unary_union(handler.all_highway_lines)
    raw_blocks = list(polygonize(merged_net))
    road_same_block: Dict[str, Set[str]] = defaultdict(set)
    n_valid_blocks = 0
    for poly in raw_blocks:
        area_km2 = poly.area * deg2_to_km2
        if not (0.005 <= area_km2 <= 1.0):
            continue
        n_valid_blocks += 1
        b_roads = set()
        for idx in tree.query(poly.buffer(block_buf_deg), predicate="intersects"):
            b_roads.add(road_line_names[int(idx)])
        if 2 <= len(b_roads) <= 12:
            blist = sorted(b_roads)
            for i in range(len(blist)):
                for j in range(i + 1, len(blist)):
                    # Only record same-block relation when not already direct 1-hop intersection
                    if blist[j] not in road_adj.get(blist[i], ()):
                        road_same_block[blist[i]].add(blist[j])
                        road_same_block[blist[j]].add(blist[i])

    # 4. Directed Relative-Direction Edges between nearby distinct OSM AOI instances (< 300m):
    #    Provides Qualitative Spatial Reasoning (QSR) spatial-compatibility evidence
    #    (NOT identity equivalence): narrows candidates when (Store_A, DIR, Ref) is
    #    spatially compatible with OSM(AOI_B, DIR, Ref).
    #    Preserves distinct OSM entity IDs for homonymous landmarks across the city!
    t_dir = time.time()
    aoi_pt_geoms = [pt for _, _, _, pt in distinct_aois]
    aoi_pt_names = [nm for _, nm, _, _ in distinct_aois]
    aoi_pt_ids = [eid for eid, _, _, _ in distinct_aois]
    aoi_tree = STRtree(aoi_pt_geoms)
    dir_buf_deg = 300.0 / 111320.0
    # ref_name -> [[target_aoi, dir, dist_bin, ref_osm_id, tgt_osm_id], ...]
    aoi_dir_edges: Dict[str, List[List[str]]] = defaultdict(list)
    n_dir_edges = 0
    for i, (ref_id, ref_name, _, ref_pt) in enumerate(distinct_aois):
        hits = aoi_tree.query(ref_pt.buffer(dir_buf_deg), predicate="intersects")
        cand_list = []
        for j in hits:
            j = int(j)
            if j == i:
                continue
            tgt_pt = aoi_pt_geoms[j]
            dx_m = (tgt_pt.x - ref_pt.x) * km_per_deg_lon * 1000.0
            dy_m = (tgt_pt.y - ref_pt.y) * km_per_deg_lat * 1000.0
            dist_m = math.hypot(dx_m, dy_m)
            if 5.0 <= dist_m <= 300.0:
                cand_list.append((dist_m, aoi_pt_names[j], aoi_pt_ids[j], _bearing_to_8dir(dx_m, dy_m)))
        cand_list.sort(key=lambda x: x[0])
        for dist_m, tgt_name, tgt_id, d8 in cand_list[:12]:
            dbin = "near" if dist_m <= 100.0 else "mid"
            aoi_dir_edges[ref_name].append([tgt_name, d8, dbin, ref_id, tgt_id])
            n_dir_edges += 1

    # Record multi-instance homonymous AOI registry for explicit spatial disambiguation
    multi_instance_aois = {
        nm: [
            {"entity_id": eid, "roads": entity_roads.get(eid, [])}
            for eid, aname, _, _ in distinct_aois
            if aname == nm
        ]
        for nm, pts in kept_by_name.items()
        if len(pts) > 1
    }

    road_adj_out = {k: sorted(v) for k, v in sorted(road_adj.items())}
    road_block_out = {k: sorted(v) for k, v in sorted(road_same_block.items()) if v}
    aoi_roads_out = {k: sorted(v) for k, v in sorted(aoi_roads.items()) if v}

    n_road_edges = sum(len(v) for v in road_adj_out.values()) // 2
    n_block_edges = sum(len(v) for v in road_block_out.values()) // 2
    n_aoi_edges = sum(len(v) for v in aoi_roads_out.values())
    print(
        f"[OSM] Topology v2 built in {time.time() - t0:.1f}s (blocks {time.time() - t_blk:.1f}s, "
        f"dir {time.time() - t_dir:.1f}s) | scope={scope}, distinct_aois={len(distinct_aois)} "
        f"(homonymous_groups={len(multi_instance_aois)}), valid_blocks={n_valid_blocks}, "
        f"road-road={n_road_edges}, same-block={n_block_edges}, aoi-road={n_aoi_edges}, aoi-dir={n_dir_edges}"
    )

    return {
        "schema_version": "2.0",
        "geographic_scope": scope,
        "license": "ODbL-1.0 (Map data © OpenStreetMap contributors)",
        "source_pbf": Path(pbf_path).name,
        "bbox": list(bbox),
        "radius_m": radius_m,
        "stats": {
            "unique_roads": len(handler.road_names),
            "unique_aois": len(handler.aoi_names),
            "distinct_aoi_entities": len(distinct_aois),
            "homonymous_aoi_groups": len(multi_instance_aois),
            "valid_blocks": n_valid_blocks,
            "road_road_edges": n_road_edges,
            "road_same_block_edges": n_block_edges,
            "aoi_road_edges": n_aoi_edges,
            "aoi_dir_edges": n_dir_edges,
        },
        "road_adj": road_adj_out,
        "road_same_block": road_block_out,
        "aoi_roads": aoi_roads_out,
        "aoi_dir_edges": dict(aoi_dir_edges),
        "multi_instance_aois": multi_instance_aois,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract OSM Road & AOI Spatial Topology Prior Graph (v2.0)")
    ap.add_argument("--pbf", required=True, help="Path to local .osm.pbf file")
    ap.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat (e.g. 119.55,36.25,121.95,38.40)")
    ap.add_argument("--radius-m", type=float, default=150.0, help="Point AOI-to-road proximity buffer in meters")
    ap.add_argument("--scope", default="DEFAULT_SCOPE", help="Geographic scope label (e.g., 烟台市)")
    ap.add_argument("--output", required=True, help="Output topology JSON path")
    args = ap.parse_args()

    bbox = tuple(float(x) for x in args.bbox.split(","))
    assert len(bbox) == 4, "bbox must be min_lon,min_lat,max_lon,max_lat"
    topo = build_topology(args.pbf, bbox, radius_m=args.radius_m, scope=args.scope)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(topo, f, ensure_ascii=False)
    print(f"[OSM] Saved topology JSON to {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
