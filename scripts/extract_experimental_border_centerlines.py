#!/usr/bin/env python3
"""Experimental extraction of raster province-border centerlines.

This pilot processes a bounded set of high-evidence candidate pairs. It does
not alter province polygons, IDs, or the provisional adjacency graph.
Output coordinates are source PNG pixels (x right, y down).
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
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("SOURCE_PNG", ROOT / "fauxlore_map_KONTUR.png"))
TOPOLOGY = ROOT / "output" / "topology"
RELEASE = ROOT / "output" / "release"
MAX_PAIRS = int(os.environ.get("BOUNDARY_PILOT_MAX_PAIRS", "250"))
MAX_CONTOUR_RUN = 5
DILATION_RADIUS = MAX_CONTOUR_RUN + 2
PADDING = DILATION_RADIUS + 3
MAX_ROI_PIXELS = 2_000_000
NEIGHBORS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def trace_skeleton(skeleton: np.ndarray, offset_x: int, offset_y: int):
    """Trace 8-connected skeleton pixels into open chains and closed loops."""
    ys, xs = np.nonzero(skeleton)
    pixels = {(int(x), int(y)) for y, x in zip(ys, xs)}
    if not pixels:
        return [], {"pixels": 0, "endpoints": 0, "junctions": 0, "components": 0}

    adjacency = {}
    for x, y in pixels:
        adjacency[(x, y)] = [
            (x + dx, y + dy) for dy, dx in NEIGHBORS
            if (x + dx, y + dy) in pixels
        ]
    degree = {point: len(neighbors) for point, neighbors in adjacency.items()}
    keypoints = {point for point, value in degree.items() if value != 2}
    visited_edges = set()
    paths = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    def walk(start, nxt):
        path = [start, nxt]
        visited_edges.add(edge_key(start, nxt))
        previous, current = start, nxt
        while current not in keypoints:
            options = [p for p in adjacency[current] if p != previous]
            if not options:
                break
            following = options[0]
            edge = edge_key(current, following)
            if edge in visited_edges:
                break
            visited_edges.add(edge)
            path.append(following)
            previous, current = current, following
        return path

    for start in sorted(keypoints):
        for nxt in sorted(adjacency[start]):
            if edge_key(start, nxt) not in visited_edges:
                path = walk(start, nxt)
                if len(path) >= 2:
                    paths.append(path)

    # Any remaining edges belong to all-degree-two closed loops.
    for start in sorted(pixels):
        for nxt in sorted(adjacency[start]):
            if edge_key(start, nxt) in visited_edges:
                continue
            path = walk(start, nxt)
            if len(path) >= 3:
                paths.append(path)

    lines = []
    for path in paths:
        coords = [[float(x + offset_x) + 0.5, float(y + offset_y) + 0.5] for x, y in path]
        # Drop duplicate consecutive coordinates.
        compact = [coords[0]]
        for point in coords[1:]:
            if point != compact[-1]:
                compact.append(point)
        if len(compact) >= 2:
            lines.append(compact)

    structure = np.ones((3, 3), dtype=np.uint8)
    _, component_count = ndimage.label(skeleton, structure=structure)
    stats = {
        "pixels": int(len(pixels)),
        "endpoints": int(sum(value == 1 for value in degree.values())),
        "junctions": int(sum(value >= 3 for value in degree.values())),
        "components": int(component_count),
    }
    return lines, stats


def main():
    evidence_path = TOPOLOGY / "raster_boundary_contact_evidence.geojson"
    registry_path = RELEASE / "province_registry.csv"
    for path in (SOURCE, evidence_path, registry_path):
        if not path.exists():
            raise FileNotFoundError(path)

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    features = evidence.get("features", [])
    features.sort(
        key=lambda f: (-int(f["properties"].get("evidenceCount", 0)),
                       f["properties"]["provinceA"], f["properties"]["provinceB"])
    )
    selected = features[:MAX_PAIRS]

    with registry_path.open("r", encoding="utf-8-sig", newline="") as stream:
        registry = list(csv.DictReader(stream))
    component_ids = {int(row["source_component"]) for row in registry}

    rgba = np.asarray(Image.open(SOURCE).convert("RGBA"))
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].astype(np.uint16)
    luminance = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) // 1000
    contour = (alpha >= 16) & (luminance <= 220)
    height, width = contour.shape
    del rgba, alpha, rgb, luminance

    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels, _ = ndimage.label(~contour, structure=cross)
    dilation_structure = np.ones((3, 3), dtype=bool)

    output_features = []
    report_rows = []
    skipped = defaultdict(int)

    for feature in selected:
        props = feature["properties"]
        component_a = int(props["sourceComponentA"])
        component_b = int(props["sourceComponentB"])
        if component_a not in component_ids or component_b not in component_ids:
            skipped["component_not_in_registry"] += 1
            continue
        coords = np.asarray(feature["geometry"]["coordinates"], dtype=float)
        if coords.size == 0:
            skipped["no_evidence_points"] += 1
            continue

        min_x = max(0, int(np.floor(coords[:, 0].min())) - PADDING)
        max_x = min(width, int(np.ceil(coords[:, 0].max())) + PADDING + 1)
        min_y = max(0, int(np.floor(coords[:, 1].min())) - PADDING)
        max_y = min(height, int(np.ceil(coords[:, 1].max())) + PADDING + 1)
        roi_width, roi_height = max_x - min_x, max_y - min_y
        if roi_width <= 0 or roi_height <= 0:
            skipped["empty_roi"] += 1
            continue
        if roi_width * roi_height > MAX_ROI_PIXELS:
            skipped["roi_too_large"] += 1
            continue

        roi_labels = labels[min_y:max_y, min_x:max_x]
        roi_contour = contour[min_y:max_y, min_x:max_x]
        mask_a = roi_labels == component_a
        mask_b = roi_labels == component_b
        if not mask_a.any() or not mask_b.any():
            skipped["component_missing_from_roi"] += 1
            continue

        near_a = ndimage.binary_dilation(mask_a, structure=dilation_structure, iterations=DILATION_RADIUS)
        near_b = ndimage.binary_dilation(mask_b, structure=dilation_structure, iterations=DILATION_RADIUS)
        candidate_band = roi_contour & near_a & near_b
        if not candidate_band.any():
            skipped["empty_contact_band"] += 1
            continue

        skeleton = skeletonize(candidate_band)
        lines, graph_stats = trace_skeleton(skeleton, min_x, min_y)
        if not lines:
            skipped["empty_skeleton"] += 1
            continue

        line_lengths = [
            sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(line, line[1:]))
            for line in lines
        ]
        longest = max(line_lengths, default=0.0)
        total_length = sum(line_lengths)
        status = (
            "review_branching" if graph_stats["junctions"] else
            "review_fragmented" if graph_stats["components"] > 1 else
            "candidate_centerline"
        )
        output_features.append({
            "type": "Feature",
            "properties": {
                "provinceA": props["provinceA"],
                "provinceB": props["provinceB"],
                "sourceComponentA": component_a,
                "sourceComponentB": component_b,
                "evidenceCount": int(props.get("evidenceCount", 0)),
                "skeletonPixels": graph_stats["pixels"],
                "linePartCount": len(lines),
                "connectedComponents": graph_stats["components"],
                "endpointCount": graph_stats["endpoints"],
                "junctionCount": graph_stats["junctions"],
                "totalLengthPixels": round(total_length, 2),
                "longestPartPixels": round(longest, 2),
                "status": status,
                "geometryRole": "EXPERIMENTAL_RASTER_BORDER_CENTERLINE",
            },
            "geometry": {
                "type": "MultiLineString",
                "coordinates": lines,
            },
        })
        report_rows.append({
            "province_a": props["provinceA"],
            "province_b": props["provinceB"],
            "evidence_count": int(props.get("evidenceCount", 0)),
            "skeleton_pixels": graph_stats["pixels"],
            "line_parts": len(lines),
            "connected_components": graph_stats["components"],
            "endpoints": graph_stats["endpoints"],
            "junctions": graph_stats["junctions"],
            "total_length_px": round(total_length, 2),
            "longest_part_px": round(longest, 2),
            "status": status,
            "roi_pixels": roi_width * roi_height,
        })

    output = {
        "type": "FeatureCollection",
        "name": "experimental_raster_province_border_centerlines",
        "crs": {"type": "name", "properties": {"name": "PIXEL:top-left-origin"}},
        "features": output_features,
    }
    (TOPOLOGY / "experimental_border_centerlines.geojson").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    fields = [
        "province_a", "province_b", "evidence_count", "skeleton_pixels",
        "line_parts", "connected_components", "endpoints", "junctions",
        "total_length_px", "longest_part_px", "status", "roi_pixels",
    ]
    with (TOPOLOGY / "experimental_border_centerline_quality.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    summary = {
        "status": "passed",
        "mode": "bounded pilot; not a full release",
        "source_dimensions": [width, height],
        "candidate_pairs_available": len(features),
        "candidate_pairs_selected": len(selected),
        "pairs_with_centerline_output": len(output_features),
        "line_parts": sum(int(f["properties"]["linePartCount"]) for f in output_features),
        "pairs_flagged_for_branching": sum(f["properties"]["status"] == "review_branching" for f in output_features),
        "pairs_flagged_as_fragmented": sum(f["properties"]["status"] == "review_fragmented" for f in output_features),
        "skipped": dict(skipped),
        "max_pairs": MAX_PAIRS,
        "max_roi_pixels": MAX_ROI_PIXELS,
        "dilation_radius_pixels": DILATION_RADIUS,
        "geometry_role": "experimental centerline candidates only; not authoritative borders",
        "coordinate_system": "source PNG pixels; origin top-left; x right; y down",
        "policy": "No source geometry, IDs, or authoritative adjacency are modified.",
    }
    (TOPOLOGY / "experimental_border_centerline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
