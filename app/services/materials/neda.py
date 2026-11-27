"""Neda (根太) floor batten estimation and CAD rendering.

Calculates wood batten positions, counts, and lengths using Shapely polygon
clipping with 303 mm center-to-center pitch and border battens along room walls.
Ported from 3D-Estimate backend/api/estimate_pattern.py.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box as shapely_box
from shapely.ops import orient



# Colors matching UT-3D-Lidar-FE DrawingCanvas CAD styling
GROUP_STYLE: list[tuple[str, str]] = [
    ("#DBEAFE", "#2563EB"),  # B1: blue
    ("#FEF3C7", "#D97706"),  # B2: amber
    ("#DCFCE7", "#16A34A"),  # B3: green
    ("#FAE8FF", "#A21CAF"),  # B4: purple
    ("#CCFBF1", "#0F766E"),  # B5: teal
    ("#CFFAFE", "#0891B2"),  # B6: cyan
    ("#FCE7F3", "#DB2777"),  # B7: pink
    ("#ECFCCB", "#65A30D"),  # B8: lime
    ("#E0E7FF", "#4F46E5"),  # B9: indigo
    ("#F5F5F4", "#57534E"),  # B10: stone
]

BORDER_FILL = "#A0522D"
BORDER_EDGE = "#8B4513"
WOOD_FILL = "#D4A574"
WOOD_EDGE = "#B8895A"
WALL_COLOR = "#111827"
FLOOR_FILL = "#F3F4F6"
HEADER_COLOR = "#1E293B"
TEXT_COLOR = "#111827"
DIM_LINE_COLOR = "#6B7280"
EXT_LINE_COLOR = "#CBD5E1"
DIM_COLOR = "#2563EB"
SPACING_COLOR = "#0D9488"


def _fmt_num(val: float) -> str:
    """Format number cleanly (strip trailing .0)."""
    r = round(float(val), 1)
    return str(int(r)) if r == int(r) else f"{r:.1f}"


def _signed_area(ring: list[tuple[float, float]]) -> float:
    a = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def _cross_2d(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _segments_cross(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    eps = 1e-6
    d1 = _cross_2d(q1, q2, p1)
    d2 = _cross_2d(q1, q2, p2)
    d3 = _cross_2d(p1, p2, q1)
    d4 = _cross_2d(p1, p2, q2)
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _in_rect(p: tuple[float, float], r: tuple[float, float, float, float]) -> bool:
    return r[0] < p[0] < r[2] and r[1] < p[1] < r[3]


def _segment_hits_rect(
    p: tuple[float, float],
    q: tuple[float, float],
    r: tuple[float, float, float, float],
) -> bool:
    if _in_rect(p, r) or _in_rect(q, r):
        return True
    c = [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
    return any(_segments_cross(p, q, c[i], c[(i + 1) % 4]) for i in range(4))


def _point_in_polygon(pt: tuple[float, float], ring: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < ((xj - xi) * (y - yi)) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _dim_geometry(
    a: tuple[float, float],
    b: tuple[float, float],
    off: float,
    font: float,
    label: str,
) -> dict[str, Any]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = dy / length, -dx / length
    p1 = (a[0] + nx * off, a[1] + ny * off)
    p2 = (b[0] + nx * off, b[1] + ny * off)
    mid = ((p1[0] + p2[0]) / 2.0 + nx * font * 0.7, (p1[1] + p2[1]) / 2.0 + ny * font * 0.7)
    tw = len(label) * font * 0.58 + font * 0.4
    th = font * 1.15
    ux, uy = abs(dx / length), abs(dy / length)
    hw = (tw * ux + th * uy) / 2.0
    hh = (tw * uy + th * ux) / 2.0
    box = (mid[0] - hw, mid[1] - hh, mid[0] + hw, mid[1] + hh)
    return {"n": (nx, ny), "p1": p1, "p2": p2, "mid": mid, "box": box}


def _layout_dimensions(
    ring: list[tuple[float, float]],
    labels: list[str],
    font: float,
    base_off: float,
    levels: int = 4,
) -> list[dict[str, Any]]:
    positive = _signed_area(ring) > 0
    n = len(ring)
    edges = []
    for i in range(n):
        pt = ring[i]
        q = ring[(i + 1) % n]
        a, b = (pt, q) if positive else (q, pt)
        edges.append({"i": i, "a": a, "b": b, "len": math.hypot(q[0] - pt[0], q[1] - pt[1])})

    walls = [(e["a"], e["b"]) for e in edges]
    boxes: list[tuple[float, float, float, float]] = []
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    placed: list[dict[str, Any]] = []
    step = font * 2.2

    for e in sorted(edges, key=lambda x: x["len"], reverse=True):
        if e["len"] < 1.0:
            continue
        best = None
        for level in range(levels):
            off = base_off + level * step
            g = _dim_geometry(e["a"], e["b"], off, font, labels[e["i"]])
            pad = font * 0.15
            bx = g["box"]
            box = (bx[0] - pad, bx[1] - pad, bx[2] + pad, bx[3] + pad)
            label_hits = sum(1 for r in boxes if _rects_overlap(r, box))
            text_on_lines = sum(1 for p, q in lines if _segment_hits_rect(p, q, box))
            line_on_labels = sum(1 for r in boxes if _segment_hits_rect(g["p1"], g["p2"], r))
            line_crossings = sum(1 for p, q in lines if _segments_cross(g["p1"], g["p2"], p, q))
            ext = [(e["a"], g["p1"]), (e["b"], g["p2"]), (g["p1"], g["p2"])]
            through_room = sum(
                1 for p, q in ext if any(_segments_cross(p, q, w1, w2) for w1, w2 in walls)
            )
            text_on_walls = sum(
                1 for w1, w2 in walls if _segment_hits_rect(w1, w2, box)
            ) + (2 if _point_in_polygon(g["mid"], ring) else 0)
            score = (
                (label_hits + text_on_lines + text_on_walls) * 10
                + (line_on_labels + line_crossings) * 4
                + through_room * 6
                + level
            )
            text_free = (label_hits + text_on_lines + text_on_walls) == 0
            if best is None or score < best["score"]:
                best = {"score": score, "off": off, "g": g, "text_free": text_free}
            if score == level:
                break

        assert best is not None
        placed.append({
            "edge": e["i"],
            "a": e["a"],
            "b": e["b"],
            "off": best["off"],
            "label": labels[e["i"]],
            "show_text": best["text_free"],
            "g": best["g"],
        })
        if best["text_free"]:
            boxes.append(best["g"]["box"])
        lines.append((best["g"]["p1"], best["g"]["p2"]))

    placed.sort(key=lambda x: x["edge"])
    return placed


def _group_neda_segments(
    battens: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Group all batten segments by rounded length, mirroring UT-3D-Lidar-FE withGroups()."""
    items: list[dict[str, Any]] = []
    for batten in battens:
        for seg in batten.get("segments", []):
            rect = seg.get("rect")
            if rect and len(rect) == 4:
                w = float(rect[2]) - float(rect[0])
                h = float(rect[3]) - float(rect[1])
                hi = int(round(max(w, h)))
            else:
                hi = int(round(float(seg.get("length", 0.0))))
            if hi <= 0:
                continue
            items.append({"seg_id": id(seg), "hi": hi})

    by_key: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_key[it["hi"]].append(it)

    sorted_groups = sorted(by_key.values(), key=lambda lst: lst[0]["hi"], reverse=True)
    seg_style_map: dict[int, dict[str, Any]] = {}
    groups_summary: list[dict[str, Any]] = []

    for idx, lst in enumerate(sorted_groups):
        gid = f"B{idx + 1}"
        fill, stroke = GROUP_STYLE[idx % len(GROUP_STYLE)]
        hi = lst[0]["hi"]
        for it in lst:
            seg_style_map[it["seg_id"]] = {"id": gid, "fill": fill, "stroke": stroke}
        groups_summary.append({
            "id": gid,
            "dim": str(hi),
            "count": len(lst),
            "fill": fill,
            "stroke": stroke,
        })

    return seg_style_map, groups_summary


def format_dim(val: float | int | None) -> str:
    """Format dimension to 2 decimal places universally."""
    if val is None:
        return ""
    return f"{float(val):.2f}"


def _extract_2d_segments(
    geom: Any, orientation: str, batten_width_mm: float
) -> tuple[list[dict[str, Any]], float, int, float]:
    """Extract 2D polygon segments along orientation axis with bounds and centroids."""
    segments: list[dict[str, Any]] = []
    total_len = 0.0
    count = 0
    min_len = float("inf")

    polys: list[ShapelyPolygon] = []
    if geom.geom_type == "Polygon":
        polys = [geom]
    elif geom.geom_type == "MultiPolygon":
        polys = list(geom.geoms)
    elif geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type == "Polygon"]

    for poly in polys:
        bounds = poly.bounds
        if orientation == "vertical":
            length = bounds[3] - bounds[1]
        else:
            length = bounds[2] - bounds[0]

        if length > 1.0 and poly.area > 1.0:
            poly_oriented = orient(poly, sign=1.0)
            coords = list(poly_oriented.exterior.coords)
            vertices = [[float(x), float(y)] for x, y in coords[:-1]]
            cx = float(poly.centroid.x)
            cy = float(poly.centroid.y)
            segments.append({
                "rect": [float(b) for b in bounds],
                "length": float(length),
                "vertices": vertices,
                "centroid_mm": [cx, cy],
                "area": float(poly.area),
            })
            total_len += float(length)
            count += 1
            min_len = min(min_len, float(length))

    return segments, total_len, count, min_len


def _estimate_battens_single(
    pts: np.ndarray,
    orientation: str,
    batten_width_mm: float,
    batten_spacing_mm: float,
    waste_rate: float = 0.0,
) -> dict[str, Any]:
    """Run batten estimation for a single orientation."""
    min_x, min_z = pts.min(axis=0)
    max_x, max_z = pts.max(axis=0)

    room_poly = ShapelyPolygon(pts)
    if not room_poly.is_valid:
        room_poly = room_poly.buffer(0)
    room_area_m2 = round(room_poly.area / 1e6, 4)

    half_w = batten_width_mm / 2.0

    # Step 1: Create border battens by inward buffer
    inner_poly = room_poly.buffer(-batten_width_mm, join_style=2)
    if inner_poly is None or inner_poly.is_empty or not inner_poly.is_valid:
        inner_poly = ShapelyPolygon()

    border_battens: list[dict[str, Any]] = []
    border_total_length = 0.0
    border_count = 0

    n_pts = len(pts)
    for i in range(n_pts):
        p1 = pts[i]
        p2 = pts[(i + 1) % n_pts]
        edge_vec = p2 - p1
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len < 1.0:
            continue

        edge_dir = edge_vec / edge_len
        normal = np.array([-edge_dir[1], edge_dir[0]])
        ext = 0.1

        best_intersection = None
        for sign in [1, -1]:
            n = normal * sign
            corners_rect = [
                p1 - edge_dir * ext + n * ext,
                p2 + edge_dir * ext + n * ext,
                p2 + edge_dir * ext - n * (batten_width_mm + ext),
                p1 - edge_dir * ext - n * (batten_width_mm + ext),
            ]
            wall_rect_poly = ShapelyPolygon(corners_rect)
            if not wall_rect_poly.is_valid:
                wall_rect_poly = wall_rect_poly.buffer(0)

            inter = room_poly.intersection(wall_rect_poly)
            if best_intersection is None or (
                not inter.is_empty and inter.area > best_intersection.area
            ):
                best_intersection = inter

        intersection = best_intersection
        if intersection is not None and not intersection.is_empty and intersection.area > 1.0:
            segments, s_len, s_count, _ = _extract_2d_segments(
                intersection, orientation, batten_width_mm
            )
            if segments:
                # Deduct corner intersections on secondary axis to prevent double-counting
                is_secondary = (
                    (orientation == "vertical" and abs(edge_vec[0]) > abs(edge_vec[1]))
                    or (orientation == "horizontal" and abs(edge_vec[1]) > abs(edge_vec[0]))
                )
                if is_secondary:
                    corner_deduct = 2.0 * batten_width_mm
                    s_len = max(0.0, s_len - corner_deduct)
                    if len(segments) == 1:
                        segments[0]["length"] = max(0.0, float(segments[0].get("length", 0.0)) - corner_deduct)
                    else:
                        segments[0]["length"] = max(0.0, float(segments[0].get("length", 0.0)) - batten_width_mm)
                        segments[-1]["length"] = max(0.0, float(segments[-1].get("length", 0.0)) - batten_width_mm)

                if orientation == "vertical":
                    pos = float((p1[0] + p2[0]) / 2.0)
                else:
                    pos = float((p1[1] + p2[1]) / 2.0)

                border_battens.append({
                    "position": pos,
                    "segments": segments,
                    "is_border": True,
                    "wall_index": i,
                })
                border_total_length += s_len
                border_count += s_count

    # Step 2: Create inner battens clipped to inner_poly
    inner_battens: list[dict[str, Any]] = []
    inner_total_length = 0.0
    inner_count = 0

    if not inner_poly.is_empty:
        pitch = batten_spacing_mm

        if orientation == "vertical":
            first_center = min_x + half_w + pitch
            last_border_center = max_x - half_w

            x_center = first_center
            while x_center < last_border_center - 1.0:
                x_left = x_center - half_w
                batten_rect = shapely_box(
                    x_left, min_z - 50.0,
                    x_left + batten_width_mm, max_z + 50.0
                )
                intersection = inner_poly.intersection(batten_rect)
                if not intersection.is_empty and intersection.area > 1.0:
                    segments, s_len, s_count, _ = _extract_2d_segments(
                        intersection, "vertical", batten_width_mm
                    )
                    if segments:
                        inner_battens.append({
                            "position": float(x_left),
                            "segments": segments,
                            "is_border": False,
                        })
                        inner_total_length += s_len
                        inner_count += s_count
                x_center += pitch
        else:
            first_center = min_z + half_w + pitch
            last_border_center = max_z - half_w

            z_center = first_center
            while z_center < last_border_center - 1.0:
                z_top = z_center - half_w
                batten_rect = shapely_box(
                    min_x - 50.0, z_top,
                    max_x + 50.0, z_top + batten_width_mm
                )
                intersection = inner_poly.intersection(batten_rect)
                if not intersection.is_empty and intersection.area > 1.0:
                    segments, s_len, s_count, _ = _extract_2d_segments(
                        intersection, "horizontal", batten_width_mm
                    )
                    if segments:
                        inner_battens.append({
                            "position": float(z_top),
                            "segments": segments,
                            "is_border": False,
                        })
                        inner_total_length += s_len
                        inner_count += s_count
                z_center += pitch

    all_battens = border_battens + inner_battens
    total_length_mm = border_total_length + inner_total_length
    total_count = border_count + inner_count

    # Cut grouping by rounded 5 mm length
    all_segments: list[dict[str, Any]] = []
    for b in all_battens:
        all_segments.extend(b["segments"])

    group_counts: dict[int, int] = defaultdict(int)
    for s in all_segments:
        key = int(round(s["length"] / 5.0) * 5)
        group_counts[key] += 1

    sorted_keys = sorted(group_counts.keys(), reverse=True)
    key_to_id = {k: f"B{i + 1}" for i, k in enumerate(sorted_keys)}

    for b in all_battens:
        for s in b["segments"]:
            key = int(round(s["length"] / 5.0) * 5)
            s["piece_id"] = key_to_id[key]

    cut_groups = [
        {"id": key_to_id[k], "length": k, "count": group_counts[k]}
        for k in sorted_keys
    ]

    total_pieces = sum(grp["count"] for grp in cut_groups)

    return {
        "orientation": orientation,
        "pitch_mm": float(batten_spacing_mm),
        "border_width_mm": float(batten_width_mm),
        "border_count": border_count,
        "inner_count": inner_count,
        "total_battens": total_count,
        "total_pieces": total_pieces,
        "total_length_m": round((total_length_mm / 1000.0) * (1.0 + float(waste_rate)), 3),
        "total_area_m2": round((total_length_mm * batten_width_mm) / 1e6, 3),
        "room_area_m2": room_area_m2,
        "floor_area_m2": room_area_m2,
        "waste_rate": float(waste_rate),
        "cut_groups": cut_groups,
        "battens": all_battens,
    }


def estimate_neda(
    metrics_mm: dict[str, Any],
    *,
    joist_pitch_mm: float = 303.0,
    border_width_mm: float = 30.0,
    waste_rate: float = 0.0,
) -> dict[str, Any]:
    """Estimate Neda floor batten layout for room metrics.

    Tries vertical and horizontal orientations; selects candidate with lower
    total_length_m (tie-breaker: fewer pieces, then "vertical").
    """
    raw_pts = metrics_mm.get("finishable_vertices_mm") or metrics_mm.get("vertices_mm") or []
    pts = np.asarray(raw_pts, dtype=float)

    if len(pts) < 3:
        return {
            "orientation": "vertical",
            "pitch_mm": float(joist_pitch_mm),
            "border_width_mm": float(border_width_mm),
            "border_count": 0,
            "inner_count": 0,
            "total_battens": 0,
            "total_pieces": 0,
            "total_length_m": 0.0,
            "total_area_m2": 0.0,
            "room_area_m2": 0.0,
            "floor_area_m2": 0.0,
            "waste_rate": float(waste_rate),
            "cut_groups": [],
            "battens": [],
        }

    res_v = _estimate_battens_single(
        pts, "vertical", border_width_mm, joist_pitch_mm, waste_rate=waste_rate
    )
    res_h = _estimate_battens_single(
        pts, "horizontal", border_width_mm, joist_pitch_mm, waste_rate=waste_rate
    )

    candidates = [res_v, res_h]
    # Tie break: lower total_length_m, fewer total_battens, then "vertical"
    candidates.sort(
        key=lambda x: (
            x["total_length_m"],
            x["total_battens"],
            0 if x["orientation"] == "vertical" else 1,
        )
    )
    return candidates[0]


def _scale_bar_len(w: float) -> float:
    target = max(w / 4.0, 1.0)
    p = 10.0 ** math.floor(math.log10(target))
    candidates = [k * p for k in (1, 2, 5, 10) if k * p <= target]
    return candidates[-1] if candidates else p


def _draw_floor_plan(
    ax_plan: Any,
    corners_mm: np.ndarray,
    battens: list[dict[str, Any]],
    batten_width_mm: float,
    joist_pitch_mm: float,
    orientation: str,
    bb_width: float,
    bb_depth: float,
    *,
    title: str | None = None,
) -> None:
    """Draw floor polygon, grouped colored battens, CAD wall dimensions, and legend matching UT-3D-Lidar-FE."""
    import matplotlib.patches as patches
    from matplotlib.path import Path as MPath

    ax_plan.axis("off")

    ring: list[tuple[float, float]] = [(float(c[0]), float(c[1])) for c in corners_mm]
    min_x, min_z = corners_mm.min(axis=0)
    max_x, max_z = corners_mm.max(axis=0)
    b_w = max(float(max_x - min_x), 1.0)
    b_h = max(float(max_z - min_z), 1.0)
    size = max(b_w, b_h, 1.0)
    font_world = size / 55.0
    base_off = font_world * 2.7

    # 1. Floor polygon
    poly_pts = ring + [ring[0]]
    poly_path = MPath(poly_pts)
    ax_plan.add_patch(
        patches.PathPatch(
            poly_path,
            facecolor=FLOOR_FILL,
            edgecolor=WALL_COLOR,
            linewidth=2.0,
            zorder=1,
        )
    )

    # 2. Group segments by length (B1, B2, B3...) and draw with GROUP_STYLE colors
    seg_style_map, groups_summary = _group_neda_segments(battens)

    for batten in battens:
        for seg in batten.get("segments", []):
            poly_coords = seg.get("vertices", [])
            style_info = seg_style_map.get(id(seg))
            if style_info:
                fill_color = style_info["fill"]
                edge_color = style_info["stroke"]
                group_label = style_info["id"]
            else:
                fill_color = GROUP_STYLE[0][0]
                edge_color = GROUP_STYLE[0][1]
                group_label = str(seg.get("piece_id") or "B1")

            if len(poly_coords) >= 3:
                ax_plan.add_patch(
                    patches.Polygon(
                        poly_coords,
                        closed=True,
                        facecolor=fill_color,
                        edgecolor=edge_color,
                        linewidth=1.2,
                        zorder=3,
                        alpha=0.85,
                    )
                )

            rect = seg.get("rect")
            if rect and len(rect) == 4:
                pw = float(rect[2]) - float(rect[0])
                ph = float(rect[3]) - float(rect[1])
            else:
                pw = batten_width_mm
                ph = float(seg.get("length", 0.0))

            cx, cy = seg.get("centroid_mm", [0.0, 0.0])
            if max(pw, ph) > 40.0:
                rotate = ph > pw * 2.5
                ax_plan.text(
                    cx,
                    cy,
                    group_label,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    fontweight="bold",
                    color=TEXT_COLOR,
                    rotation=90 if rotate else 0,
                    zorder=8,
                )

    # 3. Room outline walls
    n_corners = len(ring)
    for i in range(n_corners):
        c1 = ring[i]
        c2 = ring[(i + 1) % n_corners]
        ax_plan.plot(
            [c1[0], c2[0]],
            [c1[1], c2[1]],
            color=WALL_COLOR,
            linewidth=2.0,
            solid_capstyle="round",
            zorder=5,
        )

    # 4. Architectural wall dimension lines (W0, W1, W2...) placed outside the room
    wall_labels = [
        f"W{i}: {_fmt_num(math.hypot(ring[(i + 1) % n_corners][0] - ring[i][0], ring[(i + 1) % n_corners][1] - ring[i][1]))}"
        for i in range(n_corners)
    ]
    dims = _layout_dimensions(ring, wall_labels, font_world, base_off)

    x0 = float(min_x) - base_off * 2.0
    y0 = float(min_z) - base_off * 2.0
    x1 = float(max_x) + base_off * 2.0
    y1 = float(max_z) + base_off * 2.0

    tick = font_world * 0.5
    for d in dims:
        a = d["a"]
        b = d["b"]
        g = d["g"]
        nx, ny = g["n"]
        p1, p2, mid = g["p1"], g["p2"], g["mid"]
        bx = g["box"]
        x0 = min(x0, bx[0] - font_world)
        y0 = min(y0, bx[1] - font_world)
        x1 = max(x1, bx[2] + font_world)
        y1 = max(y1, bx[3] + font_world)

        # Extension lines
        ax_plan.plot(
            [a[0], p1[0] + nx * tick],
            [a[1], p1[1] + ny * tick],
            color=EXT_LINE_COLOR,
            linewidth=0.8,
            zorder=4,
        )
        ax_plan.plot(
            [b[0], p2[0] + nx * tick],
            [b[1], p2[1] + ny * tick],
            color=EXT_LINE_COLOR,
            linewidth=0.8,
            zorder=4,
        )
        # Dimension line
        ax_plan.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            color=DIM_LINE_COLOR,
            linewidth=1.0,
            zorder=6,
        )

        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) or 1.0
        ux, uy = dx / length, dy / length
        for p in (p1, p2):
            ax_plan.plot(
                [p[0] - (ux + nx) * tick * 0.7, p[0] + (ux + nx) * tick * 0.7],
                [p[1] - (uy + ny) * tick * 0.7, p[1] + (uy + ny) * tick * 0.7],
                color=DIM_LINE_COLOR,
                linewidth=1.4,
                zorder=6,
            )

        if d["show_text"]:
            angle = math.degrees(math.atan2(-dy, dx))
            if angle > 90.0:
                angle -= 180.0
            elif angle < -90.0:
                angle += 180.0
            ax_plan.text(
                mid[0],
                mid[1],
                d["label"],
                ha="center",
                va="center",
                fontsize=9.0,
                color=TEXT_COLOR,
                rotation=angle,
                zorder=9,
            )

    # 5. Title (above) and Group Legend + Scale Bar (below)
    title_y = y0 - font_world * 0.6
    if title:
        ax_plan.text(
            x0 + font_world,
            title_y,
            title,
            ha="left",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color=TEXT_COLOR,
            zorder=9,
        )

    legend_y = y1 + font_world
    cell_w = font_world * 11.5
    row_h = font_world * 1.8
    cols = max(1, int(math.floor((x1 - x0 - font_world) / cell_w)))
    legend_rows = math.ceil(len(groups_summary) / cols) if groups_summary else 1
    legend_h = legend_rows * row_h + font_world * 2.8

    for idx, grp in enumerate(groups_summary):
        col_i = idx % cols
        row_i = idx // cols
        gx = x0 + font_world + col_i * cell_w
        gy = legend_y + row_i * row_h
        ax_plan.add_patch(
            patches.Rectangle(
                (gx, gy),
                font_world * 1.6,
                font_world * 1.1,
                facecolor=grp["fill"],
                edgecolor=grp["stroke"],
                linewidth=1.3,
                zorder=6,
            )
        )
        ax_plan.text(
            gx + font_world * 2.1,
            gy + font_world * 0.6,
            f"{grp['id']}  {grp['dim']}  ×{grp['count']}",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="semibold",
            color=TEXT_COLOR,
            zorder=8,
        )

    # Scale bar at bottom-right
    s_len = _scale_bar_len(b_w)
    sx = float(max_x) - s_len
    sy = legend_y + legend_rows * row_h + font_world * 0.3
    ax_plan.add_patch(
        patches.Rectangle((sx, sy), s_len / 2.0, font_world * 0.5, facecolor=TEXT_COLOR, edgecolor=TEXT_COLOR, linewidth=0.8, zorder=6)
    )
    ax_plan.add_patch(
        patches.Rectangle((sx + s_len / 2.0, sy), s_len / 2.0, font_world * 0.5, facecolor="white", edgecolor=TEXT_COLOR, linewidth=0.8, zorder=6)
    )
    ax_plan.text(sx, sy + font_world * 1.5, "0", ha="left", va="center", fontsize=8.5, color="#374151", zorder=8)
    s_label = f"{_fmt_num(s_len / 1000.0)} m" if s_len >= 1000 else f"{_fmt_num(s_len)} mm"
    ax_plan.text(sx + s_len, sy + font_world * 1.5, s_label, ha="right", va="center", fontsize=8.5, color="#374151", zorder=8)

    top_y = title_y - (font_world * 2.0 if title else font_world * 0.5)
    bottom_y = legend_y + legend_h

    ax_plan.set_aspect("equal")
    ax_plan.invert_yaxis()
    ax_plan.set_xlim(x0 - font_world * 0.5, x1 + font_world * 0.5)
    ax_plan.set_ylim(bottom_y, top_y)


def render_neda(
    metrics_mm: dict[str, Any],
    neda: dict[str, Any],
    output_path: str | Path,
    *,
    chart_only: bool = False,
    extra_outputs: list[str | Path] | None = None,
) -> None:
    """Render Neda layout diagram to PNG or PDF (full sheet or chart-only)."""
    raw_pts = metrics_mm.get("finishable_vertices_mm") or metrics_mm.get("vertices_mm") or []
    corners_mm = np.asarray(raw_pts, dtype=float)

    project_name = str(metrics_mm.get("project_name") or "UNTITLED")
    floor_area_m2 = float(metrics_mm.get("area_m2", 0.0) or 0.0)

    batten_width_mm = float(neda.get("border_width_mm", 30.0))
    joist_pitch_mm = float(neda.get("pitch_mm", 303.0))
    orientation = str(neda.get("orientation", "vertical"))
    battens = neda.get("battens") or []

    if len(corners_mm) >= 3:
        min_x, min_z = corners_mm.min(axis=0)
        max_x, max_z = corners_mm.max(axis=0)
        bb_width = max_x - min_x
        bb_depth = max_z - min_z
    else:
        bb_width = float(metrics_mm.get("bbox_width_mm", 0.0))
        bb_depth = float(metrics_mm.get("bbox_depth_mm", 0.0))

    from app.services.cad.fonts import configure_matplotlib_agg

    configure_matplotlib_agg()
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if chart_only:
        fig, ax_plan = plt.subplots(figsize=(14, 14), facecolor="white", dpi=120)
        try:
            if len(corners_mm) >= 3:
                _draw_floor_plan(
                    ax_plan,
                    corners_mm,
                    battens,
                    batten_width_mm,
                    joist_pitch_mm,
                    orientation,
                    bb_width,
                    bb_depth,
                    title=f"{project_name} — 根太",
                )
            else:
                ax_plan.text(0.5, 0.5, "No geometry available", ha="center", va="center")
                ax_plan.axis("off")

            fig.savefig(
                str(target_path),
                bbox_inches="tight",
                dpi=120,
                facecolor="white",
            )
            if extra_outputs:
                for extra_path in extra_outputs:
                    ep = Path(extra_path)
                    ep.parent.mkdir(parents=True, exist_ok=True)
                    fig.savefig(
                        str(ep),
                        bbox_inches="tight",
                        dpi=120,
                        facecolor="white",
                    )
        finally:
            plt.close(fig)
        return

    # Full technical sheet layout (Title, Plan, Info panel, Footer)
    fig = plt.figure(figsize=(22, 16), facecolor="white", dpi=120)
    try:
        gs = gridspec.GridSpec(
            3,
            2,
            figure=fig,
            height_ratios=[1, 14, 0.6],
            width_ratios=[2.8, 1],
            wspace=0.02,
            hspace=0.02,
            left=0.02,
            right=0.98,
            top=0.98,
            bottom=0.03,
        )

        # Row 0: Title Bar
        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis("off")
        ax_title.add_patch(
            patches.Rectangle(
                (0, 0),
                1,
                1,
                transform=ax_title.transAxes,
                facecolor="white",
                edgecolor=HEADER_COLOR,
                linewidth=1.5,
            )
        )
        title_main = (
            f"ESTIMATE PATTERN  ·  {orientation.upper()}  ·  {project_name.upper()}"
        )
        ax_title.text(
            0.5,
            0.62,
            title_main,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_title.transAxes,
        )
        title_sub = (
            f"Room: {bb_width:.2f} × {bb_depth:.2f} mm   |   "
            f"Batten Width: {batten_width_mm:.2f} mm   |   "
            f"Spacing: {joist_pitch_mm:.2f} mm   |   "
            f"Floor Area: {floor_area_m2:.2f} m²"
        )
        ax_title.text(
            0.5,
            0.20,
            title_sub,
            ha="center",
            va="center",
            fontsize=12,
            color="#475467",
            transform=ax_title.transAxes,
        )

        # Row 1, Col 0: Floor Plan
        ax_plan = fig.add_subplot(gs[1, 0])
        if len(corners_mm) >= 3:
            _draw_floor_plan(
                ax_plan,
                corners_mm,
                battens,
                batten_width_mm,
                joist_pitch_mm,
                orientation,
                bb_width,
                bb_depth,
            )
        else:
            ax_plan.text(0.5, 0.5, "No geometry available", ha="center", va="center")
            ax_plan.axis("off")

        # Row 1, Col 1: Right Info Panel
        ax_info = fig.add_subplot(gs[1, 1])
        ax_info.axis("off")
        ax_info.add_patch(
            patches.Rectangle(
                (0, 0),
                1,
                1,
                transform=ax_info.transAxes,
                facecolor="#FAFAFA",
                edgecolor=HEADER_COLOR,
                linewidth=1.5,
                zorder=0,
            )
        )

        ax_info.text(
            0.5,
            0.97,
            "ESTIMATION",
            ha="center",
            va="top",
            fontsize=18,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )
        ax_info.plot(
            [0.05, 0.95],
            [0.94, 0.94],
            color=HEADER_COLOR,
            linewidth=1.2,
            transform=ax_info.transAxes,
            clip_on=False,
        )

        params = [
            ("Orientation", orientation.upper()),
            ("Batten Width", f"{batten_width_mm:.2f} mm"),
            ("Spacing", f"{joist_pitch_mm:.2f} mm"),
            ("Room Width", f"{bb_width:.2f} mm"),
            ("Room Depth", f"{bb_depth:.2f} mm"),
        ]
        y_cursor = 0.90
        for label, value in params:
            ax_info.text(
                0.08,
                y_cursor,
                label,
                ha="left",
                va="center",
                fontsize=11,
                color="#475467",
                transform=ax_info.transAxes,
            )
            ax_info.text(
                0.92,
                y_cursor,
                value,
                ha="right",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=HEADER_COLOR,
                transform=ax_info.transAxes,
            )
            y_cursor -= 0.026

        y_cursor -= 0.006
        ax_info.plot(
            [0.05, 0.95],
            [y_cursor, y_cursor],
            color=HEADER_COLOR,
            linewidth=1.2,
            transform=ax_info.transAxes,
            clip_on=False,
        )
        y_cursor -= 0.015

        ax_info.text(
            0.5,
            y_cursor,
            "JAPANESE ESTIMATION (根太)",
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )
        y_cursor -= 0.035

        results = [
            ("Total Battens", f"{neda.get('total_battens', 0)} pcs", SPACING_COLOR),
            ("Border Battens", f"{neda.get('border_count', 0)} pcs", "#8B4513"),
            ("Inner Battens", f"{neda.get('inner_count', 0)} pcs", "#475467"),
            ("Total Length", f"{neda.get('total_length_m', 0.0):.2f} m", DIM_COLOR),
            ("Total Wood Area", f"{neda.get('total_area_m2', 0.0):.2f} m²", DIM_COLOR),
            ("Floor Area", f"{floor_area_m2:.2f} m²", "#475467"),
        ]
        for label, value, color in results:
            ax_info.text(
                0.08,
                y_cursor,
                label,
                ha="left",
                va="center",
                fontsize=11,
                color="#475467",
                transform=ax_info.transAxes,
            )
            ax_info.text(
                0.92,
                y_cursor,
                value,
                ha="right",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=color,
                transform=ax_info.transAxes,
            )
            y_cursor -= 0.030

        y_cursor -= 0.008
        ax_info.plot(
            [0.05, 0.95],
            [y_cursor, y_cursor],
            color=HEADER_COLOR,
            linewidth=1.2,
            transform=ax_info.transAxes,
            clip_on=False,
        )
        y_cursor -= 0.015

        ax_info.text(
            0.5,
            y_cursor,
            "PATTERN SPECIFICATION",
            ha="center",
            va="top",
            fontsize=14,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )
        y_cursor -= 0.035

        total_pieces = 0
        for grp in neda.get("cut_groups", []):
            label = f"{grp['id']}  —  {batten_width_mm:.2f} × {format_dim(grp['length'])} mm"
            qty = f"× {grp['count']} pcs"
            total_pieces += grp["count"]

            fs = 9 if len(label) > 28 else 11
            ax_info.text(
                0.08,
                y_cursor,
                label,
                ha="left",
                va="center",
                fontsize=fs,
                color="#475467",
                transform=ax_info.transAxes,
            )
            ax_info.text(
                0.92,
                y_cursor,
                qty,
                ha="right",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=SPACING_COLOR,
                transform=ax_info.transAxes,
            )
            y_cursor -= 0.028

        y_cursor += 0.008
        ax_info.plot(
            [0.08, 0.92],
            [y_cursor, y_cursor],
            color=HEADER_COLOR,
            linewidth=1.0,
            transform=ax_info.transAxes,
            clip_on=False,
        )
        y_cursor -= 0.022

        ax_info.text(
            0.08,
            y_cursor,
            "Total To Buy",
            ha="left",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )
        ax_info.text(
            0.92,
            y_cursor,
            f"{total_pieces} pcs",
            ha="right",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )

        # Detail View inset
        detail_y = 0.22
        ax_info.text(
            0.5,
            detail_y,
            "DETAIL VIEW",
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax_info.transAxes,
        )

        detail_ax = ax_info.inset_axes(
            [0.06, detail_y - 0.16, 0.88, 0.14],
            transform=ax_info.transAxes,
        )
        detail_ax.set_xlim(-0.5, 10.5)
        detail_ax.set_ylim(-0.8, 5.5)
        detail_ax.set_aspect("equal")
        detail_ax.axis("off")

        bw_s = 2.0
        sp_s = 4.0
        b1x = 0.5
        b2x = b1x + bw_s + sp_s
        b1_center = b1x + bw_s / 2.0
        b2_center = b2x + bw_s / 2.0

        detail_ax.add_patch(
            patches.Rectangle(
                (b1x, 0.5),
                bw_s,
                4.0,
                facecolor=WOOD_FILL,
                edgecolor=WOOD_EDGE,
                linewidth=1.5,
            )
        )
        detail_ax.add_patch(
            patches.Rectangle(
                (b2x, 0.5),
                bw_s,
                4.0,
                facecolor=WOOD_FILL_ALT,
                edgecolor=WOOD_EDGE,
                linewidth=1.5,
            )
        )

        detail_ax.plot(
            [b1_center, b1_center],
            [-0.3, 4.7],
            color=SPACING_COLOR,
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
        )
        detail_ax.plot(
            [b2_center, b2_center],
            [-0.3, 4.7],
            color=SPACING_COLOR,
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
        )

        detail_ax.annotate(
            "",
            xy=(b1_center, -0.1),
            xytext=(b2_center, -0.1),
            arrowprops=dict(arrowstyle="<->", color=SPACING_COLOR, linewidth=1.5),
        )
        detail_ax.text(
            (b1_center + b2_center) / 2.0,
            -0.6,
            f"{joist_pitch_mm:.2f} mm (C-C)",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=SPACING_COLOR,
        )
        detail_ax.annotate(
            "",
            xy=(b1x, 5.0),
            xytext=(b1x + bw_s, 5.0),
            arrowprops=dict(arrowstyle="<->", color=DIM_COLOR, linewidth=1.2),
        )
        detail_ax.text(
            b1x + bw_s / 2.0,
            5.3,
            f"{batten_width_mm:.2f} mm",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=DIM_COLOR,
        )

        ax_info.plot(
            [0.05, 0.95],
            [0.05, 0.05],
            color=HEADER_COLOR,
            linewidth=1.2,
            transform=ax_info.transAxes,
            clip_on=False,
        )
        notes = (
            "1. Battens are strictly clipped inside the layout bounds.\n"
            f"2. Batten width: {batten_width_mm:.2f} mm, Spacing (C-C): {joist_pitch_mm:.2f} mm.\n"
            f"3. Orientation: {orientation.upper()}."
        )
        ax_info.text(
            0.08,
            0.03,
            notes,
            ha="left",
            va="top",
            fontsize=9,
            color="#475467",
            linespacing=1.4,
            transform=ax_info.transAxes,
        )

        # Row 2: Footer Bar
        ax_footer = fig.add_subplot(gs[2, :])
        ax_footer.axis("off")
        ax_footer.add_patch(
            patches.Rectangle(
                (0, 0),
                1,
                1,
                transform=ax_footer.transAxes,
                facecolor="#F1F5F9",
                edgecolor=HEADER_COLOR,
                linewidth=1.0,
            )
        )
        footer_text = (
            f"DATE: {datetime.now().strftime('%d-%m-%Y')}   |   "
            f"SCALE: NTS   |   "
            f"PROJECT: {project_name.upper()}   |   "
            f"ORIENTATION: {orientation.upper()}"
        )
        ax_footer.text(
            0.5,
            0.5,
            footer_text,
            ha="center",
            va="center",
            fontsize=12,
            color=HEADER_COLOR,
            transform=ax_footer.transAxes,
        )

        fig.savefig(
            str(target_path),
            bbox_inches="tight",
            dpi=120,
            facecolor=fig.get_facecolor(),
        )
        if extra_outputs:
            for extra_path in extra_outputs:
                ep = Path(extra_path)
                ep.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(
                    str(ep),
                    bbox_inches="tight",
                    dpi=120,
                    facecolor=fig.get_facecolor(),
                )
    finally:
        plt.close(fig)
