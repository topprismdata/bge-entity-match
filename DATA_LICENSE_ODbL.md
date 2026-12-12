# Data License & OpenStreetMap (ODbL) Attribution Notice

TopoER separates **source code licensing** from **geospatial derivative data licensing**:

## 1. Source Code — Apache License 2.0
All Python scripts (`scripts/`), YAML ontology templates (`configs/ontology_*.yaml`), tests (`tests/`), and documentation (`docs/`, `README*.md`) in this repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

## 2. OpenStreetMap-Derived Topology Files — ODbL 1.0
Pre-extracted spatial topology JSON files derived from OpenStreetMap (currently [`configs/osm_yantai_topology.json`](configs/osm_yantai_topology.json) and any future `configs/osm_*.json` files) are **Derivative Databases** built from OpenStreetMap map data.

- **Data Source**: OpenStreetMap (`https://www.openstreetmap.org/`), extracted from Geofabrik regional PBF dumps (`shandong-latest.osm.pbf`).
- **Attribution**: Map data © OpenStreetMap contributors (`https://www.openstreetmap.org/copyright`).
- **License**: These OSM-derived topology files are made available under the **Open Database License (ODbL) 1.0** (`https://opendatacommons.org/licenses/odbl/1-0/`).
- **Share-Alike & Redistribution**: If you publicly use or redistribute `configs/osm_*.json` or any derivative database built from it, you must retain OpenStreetMap attribution and comply with the ODbL 1.0 Share-Alike obligations for the data layer. Your own TopoER code and proprietary store tables remain unaffected by ODbL when used as a Collective Database.
