#!/usr/bin/env python3
"""Package raster-derived province boundary candidates for tiled map rendering.

This stage groups traced segments by province pair and clips them into the
existing 1024 px storage grid. It preserves every source segment and coordinate:
there is no simplification, snapping, gap closing, ID reassignment, or promotion
to authoritative adjacency.

Coordinates remain source PNG pixels (origin top-left, X right, Y down).
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from shapely.geometry import LineString, box
from shapely.geometry.base import BaseGeometry

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = ROOT / "output" / "topology"
BOUNDARIES = ROOT / "output" / "boundaries"
SOURCE_LINES = TOPOLOGY / "provisional_raster_boundary_lines.geojson"
SOURCE_SUMMARY = TOPOLOGY / "provisional_raster_boundary_lines_summary.json"
CANDIDATES = TOPOLOGY / "raster_contour_adjacency_candidates.csv"
REGISTRY = ROOT / "output" / "release" / "province_registry.csv"
WIDTH = 10000
HEIGHT = 10000
TILE_SIZE = 1024
GRID_COLUMNS = math.ceil(WIDTH / TILE_SIZE)
GRID_ROWS = math.ceil(HEIGHT / TILE_SIZE)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def line_parts(geometry: BaseGeometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        if len(geometry.coords) >= 2 and geometry.length > 0:
            yield geometry
    elif geometry.geom_type in ("MultiLineString", "GeometryCollection"):
        for part in geometry.geoms:
            yield from line_parts(part)


def tile_bounds(x: int, y: int):
    x0, y0 = x * TILE_SIZE, y * TILE_SIZE
    return [x0, y0, min(WIDTH, x0 + TILE_SIZE), min(HEIGHT, y0 + TILE_SIZE)]


def main():
    for path in (SOURCE_LINES, SOURCE_SUMMARY, CANDIDATES, REGISTRY):
        if not path.is_file():
            raise FileNotFoundError(path)

    source_summary = json.loads(SOURCE_SUMMARY.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_LINES.read_text(encoding="utf-8"))
    candidate_rows = read_csv(CANDIDATES)
    diagnostics_path = TOPOLOGY / "boundary_line_pair_diagnostics.csv"
    if not diagnostics_path.is_file():
        raise FileNotFoundError(diagnostics_path)
    diagnostic_rows = read_csv(diagnostics_path)
    diagnostics_by_pair = {}
    for row in diagnostic_rows:
        key = tuple(sorted((row["province_a"], row["province_b"])))
        if key in diagnostics_by_pair:
            raise ValueError(f"Duplicate line diagnostic pair: {key}")
        diagnostics_by_pair[key] = row
    registry_rows = read_csv(REGISTRY)
    province_ids = [row["province_id"] for row in registry_rows]
    if len(province_ids) != len(set(province_ids)):
        raise ValueError("Province registry contains duplicate IDs.")

    # Keep only cardinal candidates, matching the line-extraction stage.
    pair_meta = {}
    for row in candidate_rows:
        directions = set(filter(None, row["directions"].split(";")))
        if not ({"horizontal", "vertical"} & directions):
            continue
        component_pair = tuple(sorted((
            int(row["source_component_a"]),
            int(row["source_component_b"]),
        )))
        if component_pair in pair_meta:
            raise ValueError(f"Duplicate candidate pair: {component_pair}")
        pair_meta[component_pair] = {
            "province_a": row["province_a"],
            "province_b": row["province_b"],
            "min_contour_pixels": int(row["min_contour_pixels"]),
            "contact_evidence_count": int(row["contact_evidence_count"]),
            "directions": row["directions"],
        }
    candidate_pair_ids = {tuple(sorted((m["province_a"], m["province_b"]))) for m in pair_meta.values()}
    if set(diagnostics_by_pair) != candidate_pair_ids:
        raise ValueError("Line diagnostics do not cover the exact cardinal candidate pair set.")

    # Aggregate source LineStrings by the stable province-pair identity.
    segments_by_pair = defaultdict(list)
    source_feature_count = 0
    source_coordinate_count = 0
    for feature in source.get("features", []):
        source_feature_count += 1
        props = feature.get("properties", {})
        component_pair = tuple(sorted((
            int(props["sourceComponentA"]),
            int(props["sourceComponentB"]),
        )))
        if component_pair not in pair_meta:
            raise ValueError(f"Line feature references unknown candidate pair: {component_pair}")
        if feature.get("geometry", {}).get("type") != "LineString":
            raise ValueError("Expected LineString source feature.")
        coords = feature["geometry"].get("coordinates", [])
        if len(coords) < 2:
            raise ValueError("Boundary candidate contains fewer than two coordinates.")
        for x, y in coords:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Non-finite boundary coordinate.")
            if x < 0 or x > WIDTH or y < 0 or y > HEIGHT:
                raise ValueError(f"Boundary coordinate outside source image: {(x, y)}")
        source_coordinate_count += len(coords)
        segments_by_pair[component_pair].append(coords)

    if source_feature_count != source_summary.get("line_features"):
        raise ValueError("Source feature count does not match extraction summary.")

    pair_rows = []
    # Preserve a complete province index, including isolated provinces with no neighbors.
    neighbors = {province_id: set() for province_id in province_ids}
    tile_segments = defaultdict(lambda: defaultdict(list))
    tile_pair_props = {}
    total_clipped_segments = 0

    for component_pair in sorted(pair_meta):
        meta = pair_meta[component_pair]
        segments = segments_by_pair.get(component_pair, [])
        province_a, province_b = meta["province_a"], meta["province_b"]
        has_geometry = bool(segments)
        diagnostic = diagnostics_by_pair[tuple(sorted((province_a, province_b)))]
        pair_rows.append({
            "province_a": province_a,
            "province_b": province_b,
            "source_component_a": component_pair[0],
            "source_component_b": component_pair[1],
            "min_contour_pixels": meta["min_contour_pixels"],
            "contact_evidence_count": meta["contact_evidence_count"],
            "directions": meta["directions"],
            "source_line_segments": len(segments),
            "geometry_available": str(has_geometry).lower(),
            "status": (
                "provisional_geometry_available"
                if has_geometry else "candidate_without_line_geometry"
            ),
            "unique_midpoint_count": int(diagnostic["unique_midpoint_count"]),
            "isolated_midpoint_count": int(diagnostic["isolated_midpoint_count"]),
            "endpoint_midpoint_count": int(diagnostic["endpoint_midpoint_count"]),
            "branch_node_count": int(diagnostic["branch_node_count"]),
            "line_output_status": diagnostic["line_output_status"],
        })
        if province_a not in neighbors or province_b not in neighbors:
            raise ValueError(f"Candidate pair references an unknown province: {province_a}, {province_b}")
        neighbors[province_a].add(province_b)
        neighbors[province_b].add(province_a)
        if not has_geometry:
            continue

        props = {
            "province_a": province_a,
            "province_b": province_b,
            "source_component_a": component_pair[0],
            "source_component_b": component_pair[1],
            "min_contour_pixels": meta["min_contour_pixels"],
            "contact_evidence_count": meta["contact_evidence_count"],
            "directions": meta["directions"],
            "source_line_segments": len(segments),
            "geometry_role": "PROVISIONAL_PROVINCE_BOUNDARY_CANDIDATE",
            "review_status": "requires_visual_and_topology_review",
        }

        for coords in segments:
            line = LineString(coords)
            if line.is_empty or line.length == 0:
                continue
            minx, miny, maxx, maxy = line.bounds
            x0 = int(math.floor(minx / TILE_SIZE))
            x1 = int(math.floor(maxx / TILE_SIZE))
            y0 = int(math.floor(miny / TILE_SIZE))
            y1 = int(math.floor(maxy / TILE_SIZE))
            # Any individual segment lying on an internal tile seam belongs
            # to both adjacent tiles. Inspect segments, not only the whole
            # LineString bounds: a line may continue away from the seam.
            eps = 1e-9
            for (ax, ay), (bx, by) in zip(coords, coords[1:]):
                if abs(ax - bx) <= eps and ax > 0 and abs(ax / TILE_SIZE - round(ax / TILE_SIZE)) <= eps:
                    x0 = min(x0, int(round(ax / TILE_SIZE)) - 1)
                if abs(ay - by) <= eps and ay > 0 and abs(ay / TILE_SIZE - round(ay / TILE_SIZE)) <= eps:
                    y0 = min(y0, int(round(ay / TILE_SIZE)) - 1)
            x0 = max(0, min(GRID_COLUMNS - 1, x0))
            x1 = max(0, min(GRID_COLUMNS - 1, x1))
            y0 = max(0, min(GRID_ROWS - 1, y0))
            y1 = max(0, min(GRID_ROWS - 1, y1))
            for ty in range(y0, y1 + 1):
                for tx in range(x0, x1 + 1):
                    bounds = tile_bounds(tx, ty)
                    clipped = line.intersection(box(*bounds))
                    for part in line_parts(clipped):
                        tile_segments[(tx, ty)][component_pair].append(
                            [[float(x), float(y)] for x, y in part.coords]
                        )
                        tile_pair_props[(tx, ty, component_pair)] = props
                        total_clipped_segments += 1

    BOUNDARIES.mkdir(parents=True, exist_ok=True)
    tiles_manifest = []
    tile_feature_count = 0
    for (tx, ty), pair_map in sorted(tile_segments.items(), key=lambda item: (item[0][1], item[0][0])):
        bounds = tile_bounds(tx, ty)
        features = []
        for component_pair, lines in sorted(pair_map.items()):
            props = tile_pair_props[(tx, ty, component_pair)]
            features.append({
                "type": "Feature",
                "properties": {
                    **props,
                    "tile_id": f"{tx}_{ty}",
                    "tile_segment_count": len(lines),
                },
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": lines,
                },
            })
        relative_path = f"tiles/{ty}/{tx}.geojson"
        output_path = BOUNDARIES / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({
            "type": "FeatureCollection",
            "name": f"province_boundary_candidates_{tx}_{ty}",
            "properties": {
                "tile_id": f"{tx}_{ty}",
                "bounds": bounds,
                "coordinate_system": "source PNG pixels; origin top-left; x right; y down",
            },
            "features": features,
        }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tile_feature_count += len(features)
        tiles_manifest.append({
            "tile_id": f"{tx}_{ty}",
            "x": tx,
            "y": ty,
            "bounds": bounds,
            "path": relative_path,
            "pair_features": len(features),
            "line_segments": sum(len(f["geometry"]["coordinates"]) for f in features),
        })

    pair_fields = [
        "province_a", "province_b", "source_component_a", "source_component_b",
        "min_contour_pixels", "contact_evidence_count", "directions",
        "source_line_segments", "geometry_available", "status",
        "unique_midpoint_count", "isolated_midpoint_count", "endpoint_midpoint_count",
        "branch_node_count", "line_output_status",
    ]
    with (BOUNDARIES / "province_boundary_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=pair_fields)
        writer.writeheader()
        writer.writerows(pair_rows)

    neighbor_payload = {pid: sorted(values) for pid, values in sorted(neighbors.items())}
    (BOUNDARIES / "province_boundary_neighbors.json").write_text(
        json.dumps(neighbor_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    with_geometry = sum(1 for row in pair_rows if row["geometry_available"] == "true")
    without_geometry = len(pair_rows) - with_geometry
    manifest = {
        "schema_version": 1,
        "status": "passed",
        "geometry_role": "provisional province-to-province boundary candidates",
        "authority": "not_authoritative; do_not_use_as_gameplay_movement_rules",
        "source_commit": source_summary.get("source_commit"),
        "raw_contact_evidence_semantics": source_summary.get("raw_contact_evidence_semantics"),
        "line_output_status_counts": source_summary.get("line_output_status_counts"),
        "source_dimensions": [WIDTH, HEIGHT],
        "coordinate_system": "source PNG pixels; origin top-left; x right; y down",
        "tile_scheme": {
            "tile_size_pixels": TILE_SIZE,
            "columns": GRID_COLUMNS,
            "rows": GRID_ROWS,
            "bounds_order": ["min_x", "min_y", "max_x", "max_y"],
        },
        "candidate_pair_count": len(pair_rows),
        "pairs_with_geometry": with_geometry,
        "pairs_without_geometry": without_geometry,
        "source_line_feature_count": source_feature_count,
        "source_coordinate_count": source_coordinate_count,
        "tile_count": len(tiles_manifest),
        "tile_pair_feature_count": tile_feature_count,
        "clipped_line_segment_count": total_clipped_segments,
        "simplification_applied": False,
        "gap_closing_applied": False,
        "source_geometry_modified": False,
        "province_ids_modified": False,
        "files": {
            "pairs": "province_boundary_pairs.csv",
            "neighbors": "province_boundary_neighbors.json",
            "tiles": "tiles/{y}/{x}.geojson",
        },
        "tiles": tiles_manifest,
    }
    (BOUNDARIES / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "passed",
        "candidate_pair_count": len(pair_rows),
        "pairs_with_geometry": with_geometry,
        "pairs_without_geometry": without_geometry,
        "source_line_feature_count": source_feature_count,
        "source_coordinate_count": source_coordinate_count,
        "tile_count": len(tiles_manifest),
        "tile_pair_feature_count": tile_feature_count,
        "clipped_line_segment_count": total_clipped_segments,
        "simplification_applied": False,
        "gap_closing_applied": False,
        "source_geometry_modified": False,
        "province_ids_modified": False,
        "coordinate_system": manifest["coordinate_system"],
    }
    (BOUNDARIES / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
