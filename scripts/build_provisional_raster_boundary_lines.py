#!/usr/bin/env python3
"""Extract reviewable raster-derived boundary line candidates.

The source province polygons and permanent IDs are read-only. For each
candidate province pair, this script finds contour runs separating their
4-connected raster regions, converts the run to midpoint samples, and traces
the resulting 8-neighbour pixel graph into LineString segments.

Output is explicitly provisional: junctions are split, diagonal-only pairs
are excluded, and no gameplay adjacency or geometry is changed.
Coordinates are source PNG pixels (x right, y down).
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("SOURCE_PNG", ROOT / "fauxlore_map_KONTUR.png"))
RELEASE = ROOT / "output" / "release"
TOPOLOGY = ROOT / "output" / "topology"
MAX_CONTOUR_RUN = 5
ROW_CHUNK = 512
MIN_SEGMENT_POINTS = 2

DIRECTIONS = [
    (0, 1, "horizontal"),
    (1, 0, "vertical"),
]


def slices_for(width: int, y0: int, y1: int, dy: int, dx: int, distance: int):
    delta_y, delta_x = dy * distance, dx * distance
    ay = slice(y0, y1)
    by = slice(y0 + delta_y, y1 + delta_y) if dy else slice(y0, y1)
    if dx >= 0:
        ax, bx = slice(0, width - delta_x), slice(delta_x, width)
    else:
        ax, bx = slice(-delta_x, width), slice(0, width + delta_x)
    return (ay, ax), (by, bx), (-delta_x if dx < 0 else 0)


def trace_segments(points: set[tuple[int, int]]):
    """Trace undirected 8-neighbour graph; split at every non-degree-2 node."""
    if not points:
        return [], 0
    neighbours = {}
    for x, y in points:
        adjacent = []
        for oy in (-2, 0, 2):
            for ox in (-2, 0, 2):
                if ox == 0 and oy == 0:
                    continue
                candidate = (x + ox, y + oy)
                if candidate in points:
                    adjacent.append(candidate)
        neighbours[(x, y)] = adjacent

    degrees = [len(values) for values in neighbours.values()]
    branch_nodes = sum(1 for degree in degrees if degree > 2)
    trace_stats = {
        "isolated_midpoints": sum(1 for degree in degrees if degree == 0),
        "endpoint_midpoints": sum(1 for degree in degrees if degree == 1),
        "branch_nodes": branch_nodes,
    }
    visited_edges = set()
    segments = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    def walk(start, nxt):
        path = [start, nxt]
        visited_edges.add(edge_key(start, nxt))
        previous, current = start, nxt
        while len(neighbours[current]) == 2:
            options = [node for node in neighbours[current] if node != previous]
            if not options:
                break
            following = options[0]
            key = edge_key(current, following)
            if key in visited_edges:
                break
            visited_edges.add(key)
            path.append(following)
            previous, current = current, following
        return path

    # Start paths at endpoints and junctions.
    for node, adjacent in neighbours.items():
        if len(adjacent) == 2:
            continue
        for nxt in adjacent:
            key = edge_key(node, nxt)
            if key not in visited_edges:
                segments.append(walk(node, nxt))

    # Remaining edges belong to closed degree-2 loops.
    for node, adjacent in neighbours.items():
        for nxt in adjacent:
            key = edge_key(node, nxt)
            if key not in visited_edges:
                segments.append(walk(node, nxt))

    output = []
    for path in segments:
        # Remove consecutive duplicates and convert doubled integer pixels.
        compact = [path[0]]
        for point in path[1:]:
            if point != compact[-1]:
                compact.append(point)
        if len(compact) >= MIN_SEGMENT_POINTS:
            output.append([[x / 2, y / 2] for x, y in compact])
    return output, trace_stats


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    candidate_path = TOPOLOGY / "raster_contour_adjacency_candidates.csv"
    registry_path = RELEASE / "province_registry.csv"
    for path in (candidate_path, registry_path):
        if not path.exists():
            raise FileNotFoundError(path)

    with registry_path.open("r", encoding="utf-8-sig", newline="") as stream:
        registry = list(csv.DictReader(stream))
    id_by_component = {int(row["source_component"]): row["province_id"] for row in registry}

    with candidate_path.open("r", encoding="utf-8-sig", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    candidate_meta = {}
    for row in candidates:
        directions = set(filter(None, row["directions"].split(";")))
        if not ({"horizontal", "vertical"} & directions):
            continue
        key = tuple(sorted((int(row["source_component_a"]), int(row["source_component_b"]))))
        candidate_meta[key] = {
            "province_a": row["province_a"],
            "province_b": row["province_b"],
            "min_contour_pixels": int(row["min_contour_pixels"]),
            "contact_evidence_count": int(row["contact_evidence_count"]),
        }

    rgba = np.asarray(Image.open(SOURCE).convert("RGBA"))
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].astype(np.uint16)
    luminance = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) // 1000
    contour = (alpha >= 16) & (luminance <= 220)
    height, width = contour.shape
    del rgba, alpha, rgb, luminance

    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels, count = ndimage.label(~contour, structure=cross)
    registered = np.zeros(count + 1, dtype=bool)
    registered[list(id_by_component)] = True

    points_by_pair = defaultdict(set)
    evidence_by_pair = defaultdict(int)
    min_run_by_pair = {}

    for dy, dx, _ in DIRECTIONS:
        max_rows = height if dy == 0 else height - (MAX_CONTOUR_RUN + 1)
        for y0 in range(0, max_rows, ROW_CHUNK):
            y1 = min(max_rows, y0 + ROW_CHUNK)
            for run in range(1, MAX_CONTOUR_RUN + 1):
                distance = run + 1
                a_slice, b_slice, x_start = slices_for(width, y0, y1, dy, dx, distance)
                a, b = labels[a_slice], labels[b_slice]
                valid = (a > 0) & (b > 0) & (a != b)
                for step in range(1, distance):
                    row_start, row_end = y0 + dy * step, y1 + dy * step
                    if dx > 0:
                        middle_x = slice(step, width - distance + step)
                    else:
                        middle_x = slice(0, width)
                    valid &= contour[(slice(row_start, row_end), middle_x)]
                if not np.any(valid):
                    continue

                yy, xx = np.nonzero(valid)
                left, right = a[valid], b[valid]
                keep = registered[left] & registered[right]
                if not np.any(keep):
                    continue
                yy, xx, left, right = yy[keep], xx[keep], left[keep], right[keep]
                pairs = np.column_stack((left, right))
                pairs.sort(axis=1)

                for ca, cb in np.unique(pairs, axis=0):
                    key = (int(ca), int(cb))
                    if key not in candidate_meta:
                        continue
                    mask = (pairs[:, 0] == ca) & (pairs[:, 1] == cb)
                    selected = np.flatnonzero(mask)
                    evidence_by_pair[key] += int(selected.size)
                    min_run_by_pair[key] = min(run, min_run_by_pair.get(key, run))
                    # Doubled coordinates preserve half-pixel midpoints exactly.
                    gx = xx[selected].astype(np.int64) + x_start
                    gy = yy[selected].astype(np.int64) + y0
                    mx = 2 * gx + dx * distance
                    my = 2 * gy + dy * distance
                    points_by_pair[key].update(zip(mx.tolist(), my.tolist()))

    features = []
    total_points = total_segments = total_branches = 0
    pairs_without_lines = []
    pair_diagnostics = []
    for key in sorted(candidate_meta):
        meta = candidate_meta[key]
        province_a, province_b = meta["province_a"], meta["province_b"]
        points = points_by_pair.get(key, set())
        if points:
            segments, trace_stats = trace_segments(points)
        else:
            segments, trace_stats = [], {"isolated_midpoints": 0, "endpoint_midpoints": 0, "branch_nodes": 0}
        branch_count = trace_stats["branch_nodes"]
        total_points += len(points)
        total_segments += len(segments)
        total_branches += branch_count
        if segments:
            line_status = "line_output"
        elif not points:
            line_status = "no_midpoint_evidence"
        elif trace_stats["isolated_midpoints"] == len(points):
            line_status = "isolated_midpoints_no_segment"
        else:
            line_status = "no_traceable_segment"
        pair_diagnostics.append({
            "province_a": province_a,
            "province_b": province_b,
            "source_component_a": key[0],
            "source_component_b": key[1],
            "min_contour_pixels": meta["min_contour_pixels"],
            "raw_contact_evidence_count": meta["contact_evidence_count"],
            "unique_midpoint_count": len(points),
            "isolated_midpoint_count": trace_stats["isolated_midpoints"],
            "endpoint_midpoint_count": trace_stats["endpoint_midpoints"],
            "branch_node_count": branch_count,
            "line_segment_count": len(segments),
            "line_output_status": line_status,
        })
        if not segments:
            pairs_without_lines.append(province_a + "|" + province_b)
            continue
        for segment_index, coordinates in enumerate(segments):
            features.append({
                "type": "Feature",
                "properties": {
                    "provinceA": province_a,
                    "provinceB": province_b,
                    "sourceComponentA": key[0],
                    "sourceComponentB": key[1],
                    "segmentIndex": segment_index,
                    "pointCount": len(coordinates),
                    "rasterEvidenceCount": evidence_by_pair[key],
                    "minimumContourRunPixels": min_run_by_pair[key],
                    "geometryRole": "PROVISIONAL_RASTER_BOUNDARY_LINE",
                    "reviewStatus": "requires_visual_and_topology_review",
                },
                "geometry": {"type": "LineString", "coordinates": coordinates},
            })

    TOPOLOGY.mkdir(parents=True, exist_ok=True)
    collection = {
        "type": "FeatureCollection",
        "name": "provisional_raster_boundary_lines",
        "crs": {"type": "name", "properties": {"name": "PIXEL:top-left-origin"}},
        "features": features,
    }
    (TOPOLOGY / "provisional_raster_boundary_lines.geojson").write_text(
        json.dumps(collection, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    with (TOPOLOGY / "boundary_line_pair_diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(pair_diagnostics[0]) if pair_diagnostics else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pair_diagnostics)
    source_commit = os.environ.get("GITHUB_SHA") or None
    summary = {
        "source_commit": source_commit,
        "raw_contact_evidence_semantics": "scan observations across directions and contour-run lengths; not independent samples and not a confidence score",
        "pairs_with_line_output_by_status": {
            status: sum(1 for row in pair_diagnostics if row["line_output_status"] == status)
            for status in sorted({row["line_output_status"] for row in pair_diagnostics})
        },
        "status": "passed",
        "source_dimensions": [width, height],
        "cardinal_candidate_pairs": len(candidate_meta),
        "pairs_with_line_output": len(candidate_meta) - len(pairs_without_lines),
        "pairs_without_line_output": len(pairs_without_lines),
        "pair_diagnostics_count": len(pair_diagnostics),
        "line_features": len(features),
        "contact_midpoint_pixels": total_points,
        "line_segments": total_segments,
        "branch_nodes": total_branches,
        "max_contour_run_pixels": MAX_CONTOUR_RUN,
        "trace_connectivity": "8-neighbour graph on doubled pixel coordinates; split at degree != 2",
        "coordinate_system": "source PNG pixels; origin top-left; x right; y down",
        "geometry_role": "provisional line candidates only; not authoritative national borders or gameplay adjacency",
        "policy": "No source geometry, permanent IDs, or existing adjacency outputs are modified.",
    }
    (TOPOLOGY / "provisional_raster_boundary_lines_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
