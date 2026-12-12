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
from shapely.geometry import LineString, Point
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
        # List of (road_name, LineString) for spatial indexing
        self.road_geoms: List[Tuple[str, LineString]] = []
        # List of (aoi_name, Point) for AOI-to-road proximity
        self.aoi_points: List[Tuple[str, Point]] = []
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
                self.aoi_points.append((cname, Point(lon, lat)))
                self.aoi_names.add(cname)

    def way(self, w):
        tags = w.tags
        name = tags.get("name") or tags.get("name:zh")
        if not name:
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

        if "highway" in tags:
            rname = clean_osm_road(name)
            if len(rname) >= 2:
                self.road_names.add(rname)
                for nid in node_ids:
                    self.node_roads[nid].add(rname)
                self.road_geoms.append((rname, LineString(coords)))
        elif any(k in tags for k in ("landuse", "building", "shop", "amenity", "leisure", "place", "tourism")):
            cname = clean_osm_aoi(name)
            if len(cname) >= 2:
                # Centroid of polygon/way in WGS-84
                xs = [c[0] for c in coords]
                ys = [c[1] for c in coords]
                self.aoi_points.append((cname, Point(sum(xs) / len(xs), sum(ys) / len(ys))))
                self.aoi_names.add(cname)


def build_topology(pbf_path: str, bbox: Tuple[float, float, float, float], radius_m: float = 150.0) -> dict:
    t0 = time.time()
    handler = OSMTopologyExtractor(bbox)
    handler.apply_file(pbf_path, locations=True, idx="flex_mem")
    print(
        f"[OSM] Parsed {pbf_path} in {time.time() - t0:.1f}s | "
        f"unique roads={len(handler.road_names)}, road_ways={len(handler.road_geoms)}, "
        f"unique AOIs={len(handler.aoi_names)}, aoi_objs={len(handler.aoi_points)}"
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

    # 2. AOI -> bordering roads via Shapely STRtree (approximate degree radius at mid-lat)
    mid_lat = 0.5 * (bbox[1] + bbox[3])
    deg_lat = radius_m / 111320.0
    deg_lon = radius_m / (111320.0 * math.cos(math.radians(mid_lat)))
    deg_buf = max(deg_lat, deg_lon)

    road_lines = [g for _, g in handler.road_geoms]
    road_line_names = [rn for rn, _ in handler.road_geoms]
    tree = STRtree(road_lines)

    aoi_roads: Dict[str, Set[str]] = defaultdict(set)
    for aoi_name, pt in handler.aoi_points:
        buf = pt.buffer(deg_buf)
        hit_idxs = tree.query(buf, predicate="intersects")
        for idx in hit_idxs:
            aoi_roads[aoi_name].add(road_line_names[int(idx)])

    road_adj_out = {k: sorted(v) for k, v in sorted(road_adj.items())}
    aoi_roads_out = {k: sorted(v) for k, v in sorted(aoi_roads.items()) if v}

    n_road_edges = sum(len(v) for v in road_adj_out.values()) // 2
    n_aoi_edges = sum(len(v) for v in aoi_roads_out.values())
    print(f"[OSM] Topology built in {time.time() - t0:.1f}s | road-road edges={n_road_edges}, aoi-road edges={n_aoi_edges}")

    return {
        "bbox": list(bbox),
        "radius_m": radius_m,
        "stats": {
            "unique_roads": len(handler.road_names),
            "unique_aois": len(handler.aoi_names),
            "road_road_edges": n_road_edges,
            "aoi_road_edges": n_aoi_edges,
        },
        "road_adj": road_adj_out,
        "aoi_roads": aoi_roads_out,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract OSM Road & AOI Spatial Topology Prior Graph")
    ap.add_argument("--pbf", required=True, help="Path to local .osm.pbf file")
    ap.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat (e.g. 119.55,36.25,121.95,38.40)")
    ap.add_argument("--radius-m", type=float, default=150.0, help="AOI-to-road proximity buffer in meters")
    ap.add_argument("--output", required=True, help="Output topology JSON path")
    args = ap.parse_args()

    bbox = tuple(float(x) for x in args.bbox.split(","))
    assert len(bbox) == 4, "bbox must be min_lon,min_lat,max_lon,max_lat"
    topo = build_topology(args.pbf, bbox, radius_m=args.radius_m)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(topo, f, ensure_ascii=False)
    print(f"[OSM] Saved topology JSON to {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
