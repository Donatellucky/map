#!/usr/bin/env python3
"""Export spatial evidence for raster-derived province boundary candidates.

This is a diagnostic stage only. It records sample points along the contour
runs separating candidate region pairs; it does not create authoritative
shared-boundary LineStrings and never changes source geometry or province IDs.
Coordinates remain source PNG pixels (x right, y down).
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
MAX_POINTS_PER_PAIR = 48

DIRECTIONS = [
    (0, 1, "horizontal"),
    (1, 0, "vertical"),
    (1, 1, "diagonal_down_right"),
    (1, -1, "diagonal_down_left"),
]


def slices_for(width: int, y0: int, y1: int, dy: int, dx: int, distance: int):
    delta_y = dy * distance
    delta_x = dx * distance
    ay = slice(y0, y1)
    by = slice(y0 + delta_y, y1 + delta_y) if dy else slice(y0, y1)
    if dx >= 0:
        ax, bx = slice(0, width - delta_x), slice(delta_x, width)
    else:
        ax, bx = slice(-delta_x, width), slice(0, width + delta_x)
    return (ay, ax), (by, bx), (-delta_x if dx < 0 else 0)


def main() -> None:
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
    candidate_pairs = {
        tuple(sorted((int(row["source_component_a"]), int(row["source_component_b"]))))
        for row in candidates
    }
    candidate_meta = {
        tuple(sorted((int(row["source_component_a"]), int(row["source_component_b"])))):
        (row["province_a"], row["province_b"])
        for row in candidates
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
    registry_mask = np.zeros(count + 1, dtype=bool)
    registry_mask[list(id_by_component)] = True

    samples = defaultdict(list)
    evidence_counts = defaultdict(int)
    min_run = {}

    for dy, dx, direction in DIRECTIONS:
        max_rows = height if dy == 0 else height - (MAX_CONTOUR_RUN + 1) * dy
        for y0 in range(0, max_rows, ROW_CHUNK):
            y1 = min(max_rows, y0 + ROW_CHUNK)
            for run in range(1, MAX_CONTOUR_RUN + 1):
                distance = run + 1
                a_slice, b_slice, x_start = slices_for(width, y0, y1, dy, dx, distance)
                a, b = labels[a_slice], labels[b_slice]
                valid = (a > 0) & (b > 0) & (a != b)
                for step in range(1, distance):
                    row_start = y0 + dy * step
                    row_end = y1 + dy * step
                    if dx > 0:
                        middle_x = slice(step, width - distance + step)
                    elif dx < 0:
                        middle_x = slice(distance - step, width - step)
                    else:
                        middle_x = slice(0, width)
                    valid &= contour[(slice(row_start, row_end), middle_x)]

                if not np.any(valid):
                    continue
                left, right = a[valid].astype(np.int64), b[valid].astype(np.int64)
                registered = registry_mask[left] & registry_mask[right]
                if not np.any(registered):
                    continue

                yy, xx = np.nonzero(valid)
                left_all, right_all = a[valid], b[valid]
                keep = registry_mask[left_all] & registry_mask[right_all]
                yy, xx = yy[keep], xx[keep]
                left_all, right_all = left_all[keep], right_all[keep]
                pairs = np.column_stack((left_all, right_all))
                pairs.sort(axis=1)
                unique_pairs = np.unique(pairs, axis=0)

                for comp_a, comp_b in unique_pairs:
                    key = (int(comp_a), int(comp_b))
                    if key not in candidate_pairs:
                        continue
                    mask = (pairs[:, 0] == comp_a) & (pairs[:, 1] == comp_b)
                    count_here = int(mask.sum())
                    seen_before = evidence_counts[key]
                    min_run[key] = min(run, min_run.get(key, run))
                    # Deterministic reservoir sampling keeps a spatially useful
                    # sample without retaining every raster contact in memory.
                    bucket = samples[key]
                    for offset, (py, px) in enumerate(zip(yy[mask], xx[mask])):
                        seen = seen_before + offset
                        point = (
                            round(x_start + int(px) + dx * distance / 2, 2),
                            round(y0 + int(py) + dy * distance / 2, 2),
                        )
                        slot = (
                            seen * 1103515245
                            + key[0] * 12345
                            + key[1] * 2654435761
                        ) % (seen + 1)
                        if seen < MAX_POINTS_PER_PAIR:
                            bucket.append(point)
                        elif slot < MAX_POINTS_PER_PAIR:
                            bucket[slot] = point
                    evidence_counts[key] = seen_before + count_here

    features = []
    for key in sorted(candidate_pairs):
        points = sorted(set(samples.get(key, ())))
        if not points:
            continue
        province_a, province_b = candidate_meta[key]
        features.append({
            "type": "Feature",
            "properties": {
                "provinceA": province_a,
                "provinceB": province_b,
                "sourceComponentA": key[0],
                "sourceComponentB": key[1],
                "evidenceCount": evidence_counts[key],
                "minimumContourRunPixels": min_run[key],
                "samplePointCount": len(points),
                "geometryRole": "RASTER_CONTACT_EVIDENCE_NOT_A_BORDER_LINE",
            },
            "geometry": {"type": "MultiPoint", "coordinates": points},
        })

    TOPOLOGY.mkdir(parents=True, exist_ok=True)
    output = {
        "type": "FeatureCollection",
        "name": "raster_boundary_contact_evidence",
        "crs": {"type": "name", "properties": {"name": "PIXEL:top-left-origin"}},
        "features": features,
    }
    (TOPOLOGY / "raster_boundary_contact_evidence.geojson").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    summary = {
        "status": "passed",
        "source_dimensions": [width, height],
        "candidate_pairs": len(candidate_pairs),
        "pairs_with_spatial_evidence": len(features),
        "total_sample_points": sum(feature["properties"]["samplePointCount"] for feature in features),
        "max_points_per_pair": MAX_POINTS_PER_PAIR,\n        "sampling": "deterministic reservoir sample per pair; bounded memory",
        "max_contour_run_pixels": MAX_CONTOUR_RUN,
        "geometry_role": "diagnostic contact samples only; not shared boundary LineStrings",
        "coordinate_system": "source PNG pixels; origin top-left; x right; y down",
        "policy": "No source geometry, IDs, or authoritative adjacency are modified.",
    }
    (TOPOLOGY / "raster_boundary_contact_evidence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
