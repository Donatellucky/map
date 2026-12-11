#!/usr/bin/env python3
"""Validate the tiled provisional boundary-line handoff package."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "boundaries"
REGISTRY = ROOT / "output" / "release" / "province_registry.csv"
WIDTH, HEIGHT, TILE_SIZE = 10000, 10000, 1024


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fail(message):
    raise SystemExit(f"Boundary package validation failed: {message}")


def main():
    manifest_path = OUT / "manifest.json"
    summary_path = OUT / "summary.json"
    pairs_path = OUT / "province_boundary_pairs.csv"
    neighbors_path = OUT / "province_boundary_neighbors.json"
    diagnostics_path = ROOT / "output" / "topology" / "boundary_line_pair_diagnostics.csv"
    for path in (manifest_path, summary_path, pairs_path, neighbors_path, diagnostics_path, REGISTRY):
        if not path.is_file():
            fail(f"missing {path.relative_to(ROOT)}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pairs = read_csv(pairs_path)
    diagnostics = read_csv(diagnostics_path)
    diagnostics_by_pair = {}
    for row in diagnostics:
        key = tuple(sorted((row["province_a"], row["province_b"])))
        if key in diagnostics_by_pair:
            fail(f"duplicate line diagnostic pair {key}")
        diagnostics_by_pair[key] = row
    neighbors = json.loads(neighbors_path.read_text(encoding="utf-8"))
    registry = read_csv(REGISTRY)
    province_ids = {row["province_id"] for row in registry}
    if len(province_ids) != len(registry):
        fail("province registry contains duplicate IDs")
    if set(neighbors) != province_ids:
        missing = sorted(province_ids - set(neighbors))
        extra = sorted(set(neighbors) - province_ids)
        fail(f"neighbor index does not cover the province registry; missing={missing[:10]}, extra={extra[:10]}")

    if manifest.get("status") != "passed" or summary.get("status") != "passed":
        fail("manifest or summary status is not passed")
    if manifest.get("authority") != "not_authoritative; do_not_use_as_gameplay_movement_rules":
        fail("authority policy missing")
    if manifest.get("source_geometry_modified") is not False:
        fail("source geometry modification policy violated")
    if manifest.get("province_ids_modified") is not False:
        fail("province ID modification policy violated")
    if manifest.get("simplification_applied") is not False:
        fail("unexpected line simplification")
    if manifest.get("gap_closing_applied") is not False:
        fail("unexpected gap closing")
    if manifest.get("source_dimensions") != [WIDTH, HEIGHT]:
        fail("source dimensions mismatch")
    if manifest.get("coordinate_system") != "source PNG pixels; origin top-left; x right; y down":
        fail("coordinate contract mismatch")
    if manifest.get("tile_scheme", {}).get("tile_size_pixels") != TILE_SIZE:
        fail("tile size mismatch")

    expected_pairs = manifest.get("candidate_pair_count")
    if expected_pairs != len(pairs):
        fail("candidate pair count mismatch")
    if summary.get("candidate_pair_count") != len(pairs):
        fail("summary pair count mismatch")

    seen_pairs = set()
    if len(diagnostics_by_pair) != len(pairs):
        fail("line diagnostic pair count does not match boundary pair registry")
    for row in pairs:
        a, b = row["province_a"], row["province_b"]
        key = tuple(sorted((a, b)))
        if a == b or key in seen_pairs:
            fail(f"invalid or duplicate province pair {key}")
        seen_pairs.add(key)
        if not (a.startswith("STF-") and b.startswith("STF-")):
            fail(f"unexpected province ID format {key}")
        if a not in province_ids or b not in province_ids:
            fail(f"pair references province absent from registry: {key}")
        if row["geometry_available"] not in ("true", "false"):
            fail(f"invalid geometry_available for {key}")
        if row["geometry_available"] == "true" and int(row["source_line_segments"]) < 1:
            fail(f"geometry flag without source segments for {key}")
        if row["geometry_available"] == "false" and int(row["source_line_segments"]) != 0:
            fail(f"missing geometry flag conflicts with source segments for {key}")
        diagnostic = diagnostics_by_pair.get(key)
        if diagnostic is None:
            fail(f"missing line trace diagnostic for {key}")
        for field in ("unique_midpoint_count", "isolated_midpoint_count", "endpoint_midpoint_count",
                      "branch_node_count", "line_output_status"):
            if row.get(field) != diagnostic.get(field):
                fail(f"line diagnostic mismatch for {key}: {field}")
        if (row["geometry_available"] == "true") != (diagnostic["line_output_status"] == "line_output"):
            fail(f"line output status conflicts with geometry availability for {key}")

    expected_neighbors = {pid: set() for pid in province_ids}
    for a, b in seen_pairs:
        if a not in expected_neighbors or b not in expected_neighbors:
            fail(f"neighbor index omits endpoint {a}/{b}")
        expected_neighbors[a].add(b)
        expected_neighbors[b].add(a)
    for pid, values in neighbors.items():
        if set(values) != expected_neighbors[pid]:
            fail(f"neighbor list mismatch for {pid}")

    tiles = manifest.get("tiles", [])
    if len(tiles) != manifest.get("tile_count"):
        fail("tile count mismatch")
    tile_ids = set()
    total_features = total_segments = 0
    seam_presence = set()
    for tile in tiles:
        tx, ty = int(tile["x"]), int(tile["y"])
        tile_id = f"{tx}_{ty}"
        if tile["tile_id"] != tile_id or tile_id in tile_ids:
            fail(f"invalid or duplicate tile ID {tile_id}")
        tile_ids.add(tile_id)
        bounds = tile["bounds"]
        x0, y0, x1, y1 = bounds
        if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
            fail(f"invalid tile bounds {tile_id}")
        path = OUT / tile["path"]
        if not path.is_file():
            fail(f"missing tile file {tile['path']}")
        collection = json.loads(path.read_text(encoding="utf-8"))
        if collection.get("properties", {}).get("tile_id") != tile_id:
            fail(f"tile metadata mismatch {tile_id}")
        if collection.get("properties", {}).get("bounds") != bounds:
            fail(f"tile bounds metadata mismatch {tile_id}")
        features = collection.get("features", [])
        if len(features) != tile["pair_features"]:
            fail(f"tile feature count mismatch {tile_id}")
        total_features += len(features)
        tile_segment_count = 0
        for feature in features:
            props = feature.get("properties", {})
            if props.get("tile_id") != tile_id:
                fail(f"feature tile ID mismatch {tile_id}")
            if props.get("geometry_role") != "PROVISIONAL_PROVINCE_BOUNDARY_CANDIDATE":
                fail(f"unexpected geometry role in {tile_id}")
            if props.get("review_status") != "requires_visual_and_topology_review":
                fail(f"review status missing in {tile_id}")
            geometry = feature.get("geometry", {})
            if geometry.get("type") != "MultiLineString":
                fail(f"unexpected geometry type in {tile_id}")
            for line in geometry.get("coordinates", []):
                for (ax, ay), (bx, by) in zip(line, line[1:]):
                    if abs(ax - bx) <= 1e-9 and 0 < ax < WIDTH and abs(ax / TILE_SIZE - round(ax / TILE_SIZE)) <= 1e-9:
                        seam_presence.add(("vertical", int(round(ax / TILE_SIZE)), tile_id))
                    if abs(ay - by) <= 1e-9 and 0 < ay < HEIGHT and abs(ay / TILE_SIZE - round(ay / TILE_SIZE)) <= 1e-9:
                        seam_presence.add(("horizontal", int(round(ay / TILE_SIZE)), tile_id))
                if len(line) < 2:
                    fail(f"degenerate line in {tile_id}")
                length = 0.0
                for index, (x, y) in enumerate(line):
                    if not (math.isfinite(x) and math.isfinite(y)):
                        fail(f"non-finite coordinate in {tile_id}")
                    if x < x0 - 1e-7 or x > x1 + 1e-7 or y < y0 - 1e-7 or y > y1 + 1e-7:
                        fail(f"coordinate outside tile bounds in {tile_id}: {(x, y)}")
                    if index:
                        px, py = line[index - 1]
                        length += math.hypot(x - px, y - py)
                if length <= 0:
                    fail(f"zero-length line in {tile_id}")
                tile_segment_count += 1
        if tile_segment_count != tile["line_segments"]:
            fail(f"tile line segment count mismatch {tile_id}")
        total_segments += tile_segment_count

    if total_features != manifest.get("tile_pair_feature_count"):
        fail("total tile pair feature count mismatch")
    if total_segments != manifest.get("clipped_line_segment_count"):
        fail("total clipped line segment count mismatch")
    for key in ("candidate_pair_count", "pairs_with_geometry", "pairs_without_geometry",
                "source_line_feature_count", "source_coordinate_count", "tile_count",
                "tile_pair_feature_count", "clipped_line_segment_count"):
        if summary.get(key) != manifest.get(key):
            fail(f"summary/manifest mismatch: {key}")
    if manifest.get("pairs_with_geometry", 0) + manifest.get("pairs_without_geometry", 0) != len(pairs):
        fail("pair geometry totals do not reconcile")
    if manifest.get("source_commit") != json.loads((ROOT / "output" / "topology" / "provisional_raster_boundary_lines_summary.json").read_text(encoding="utf-8")).get("source_commit"):
        fail("boundary package source commit differs from line extraction source commit")
    if len(diagnostics_by_pair) != manifest.get("candidate_pair_count"):
        fail("line diagnostics do not cover all boundary candidate pairs")
    tile_coords = {(int(tile["x"]), int(tile["y"])) for tile in tiles}
    for orientation, seam_index, tile_id in seam_presence:
        tx, ty = map(int, tile_id.split("_"))
        # The seam index identifies the grid line itself. Use it to
        # derive the two adjacent tile coordinates; the current tile ID
        # only supplies the coordinate along the seam.
        expected = (
            {(seam_index - 1, ty), (seam_index, ty)}
            if orientation == "vertical"
            else {(tx, seam_index - 1), (tx, seam_index)}
        )
        valid_expected = {(x, y) for x, y in expected
                          if 0 <= x < (WIDTH + TILE_SIZE - 1) // TILE_SIZE
                          and 0 <= y < (HEIGHT + TILE_SIZE - 1) // TILE_SIZE}
        if not valid_expected.issubset(tile_coords):
            fail(f"manifest omits tile required by seam line {orientation} {seam_index} near {tile_id}")
        for x, y in valid_expected:
            neighbor_path = OUT / "tiles" / str(y) / f"{x}.geojson"
            if not neighbor_path.is_file():
                fail(f"missing neighboring tile for seam line: {x}_{y}")

    print(json.dumps({
        "status": "passed",
        "candidate_pairs": len(pairs),
        "pairs_with_geometry": manifest["pairs_with_geometry"],
        "pairs_without_geometry": manifest["pairs_without_geometry"],
        "tiles": len(tiles),
        "tile_pair_features": total_features,
        "clipped_line_segments": total_segments,
        "checks": [
            "pair uniqueness", "neighbor symmetry", "line-diagnostic parity",
            "tile bounds", "geometry validity", "coordinate bounds", "provisional authority policy",
            "source geometry and province IDs unchanged",
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
