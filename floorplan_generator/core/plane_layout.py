"""
Plane-based room layout refinement.

1. Fits 3D RANSAC planes for floor, ceiling and every outer wall of the
   top-down footprint polygon.
2. Computes room corners as the exact intersections of consecutive wall
   planes, and the room height as the floor-to-ceiling plane distance.
3. Detects door openings on each wall plane (recessed / see-through regions or
   a door leaf whose color differs from the wall), anchored to the floor.

All thresholds that depend on size are expressed relative to the measured
room height, so the logic works even when the reconstruction is not metric
(VGGT outputs are up-to-scale).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from floorplan_generator.core.hole_filler import (
    _fit_horizontal_ransac_plane,
    _fit_outer_wall_planes_3d,
)
from floorplan_generator.core.metrics import RoomMetrics
from floorplan_generator.core.topdown_projection import _rotate_points_2d


# ---------------------------------------------------------------------------
# Plane fitting
# ---------------------------------------------------------------------------

def fit_room_planes(pts: np.ndarray, vertices_world_m: List[List[float]]) -> Dict:
    z_low_p = float(np.percentile(pts[:, 2], 2))
    z_high_p = float(np.percentile(pts[:, 2], 98))
    room_h = max(z_high_p - z_low_p, 1e-6)

    n_floor, d_floor, floor_inl = _fit_horizontal_ransac_plane(
        pts, pts[:, 2] <= z_low_p + 0.22 * room_h, fallback_z=z_low_p,
        upward_normal=True, dist_thresh=max(0.01, 0.012 * room_h),
    )
    n_ceil, d_ceil, ceil_inl = _fit_horizontal_ransac_plane(
        pts, pts[:, 2] >= z_high_p - 0.18 * room_h, fallback_z=z_high_p,
        upward_normal=False, dist_thresh=max(0.012, 0.014 * room_h),
    )
    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    z_floor = -(n_floor[0] * cx + n_floor[1] * cy + d_floor) / (n_floor[2] if abs(n_floor[2]) > 1e-6 else 1.0)
    z_ceil = -(n_ceil[0] * cx + n_ceil[1] * cy + d_ceil) / (n_ceil[2] if abs(n_ceil[2]) > 1e-6 else -1.0)

    poly = np.asarray(vertices_world_m, dtype=np.float64)
    wall_planes = _fit_outer_wall_planes_3d(pts, poly, z_floor, z_ceil)
    return {
        "z_floor": float(z_floor),
        "z_ceil": float(z_ceil),
        "floor_normal": n_floor.tolist(),
        "ceil_normal": n_ceil.tolist(),
        "floor_inliers": int(np.count_nonzero(floor_inl)),
        "ceil_inliers": int(np.count_nonzero(ceil_inl)),
        "wall_planes": wall_planes,
    }


def _line_intersection(n1: np.ndarray, d1: float, n2: np.ndarray, d2: float) -> Optional[np.ndarray]:
    """Intersects two vertical planes n.x + d = 0 in the XY plane."""
    a = np.array([n1[:2], n2[:2]], dtype=np.float64)
    det = float(np.linalg.det(a))
    # |det| = |sin(angle between walls)|; reject nearly parallel walls (< ~20 deg)
    if abs(det) < 0.34:
        return None
    return np.linalg.solve(a, -np.array([d1, d2], dtype=np.float64))


def _polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _segments_intersect(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _is_simple_polygon(poly: np.ndarray) -> bool:
    m = len(poly)
    for i in range(m):
        a1, a2 = poly[i], poly[(i + 1) % m]
        for j in range(i + 1, m):
            if abs(i - j) <= 1 or (i == 0 and j == m - 1):
                continue
            if _segments_intersect(a1, a2, poly[j], poly[(j + 1) % m]):
                return False
    return True


def compute_plane_corners(wall_planes: List[Dict]) -> Tuple[np.ndarray, List[str]]:
    """
    corner k = intersection(plane k-1, plane k), so the edge corner k -> corner k+1
    lies on wall plane k (wall id W{k}).
    """
    m = len(wall_planes)
    lengths = [wp["seg_len"] for wp in wall_planes]
    max_shift = max(0.05, 0.25 * float(np.median(lengths)))

    corners, sources = [], []
    for k in range(m):
        prev, cur = wall_planes[k - 1], wall_planes[k]
        ref = 0.5 * (np.asarray(prev["p2"]) + np.asarray(cur["p1"]))
        x = _line_intersection(prev["normal_3d"], prev["d"], cur["normal_3d"], cur["d"])
        if x is None or float(np.linalg.norm(x - ref)) > max_shift:
            corners.append(ref)
            sources.append("footprint_fallback")
        else:
            corners.append(x)
            sources.append("plane_intersection")
    return np.asarray(corners, dtype=np.float64), sources


# ---------------------------------------------------------------------------
# Door detection
# ---------------------------------------------------------------------------

def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _close_1d(mask: np.ndarray, gap: int) -> np.ndarray:
    out = mask.copy()
    for s, e in _runs(~mask):
        if s > 0 and e < len(mask) and (e - s) <= gap:
            out[s:e] = True
    return out


def detect_openings(
    pts: np.ndarray,
    cols: np.ndarray,
    corners: np.ndarray,
    wall_planes: List[Dict],
    z_floor: float,
    z_ceil: float,
    is_cw: bool = False,
) -> List[Dict]:
    """
    Detects both doors (floor-anchored) and windows (elevated with sill below)
    along each wall edge `corners[k] -> corners[(k+1)%m]`.
    """
    room_h = max(z_ceil - z_floor, 1e-6)
    cell = room_h / 48.0
    tol = max(0.012, 0.022 * room_h)
    n_rows = 48
    m = min(len(corners), len(wall_planes))
    openings: List[Dict] = []

    z_rel = pts[:, 2] - z_floor
    in_height = (z_rel >= 0.0) & (z_rel < room_h)

    for k in range(m):
        wp = wall_planes[m - 1 - k] if is_cw else wall_planes[k]
        c1, c2 = corners[k], corners[(k + 1) % m]
        vec = c2 - c1
        length = float(np.linalg.norm(vec))
        if length < 0.25 * room_h:
            continue
        t = vec / length
        n = np.asarray(wp["normal_3d"], dtype=np.float64)
        d = float(wp["d"])

        signed = pts @ n + d
        s = (pts[:, :2] - c1) @ t
        band = in_height & (s >= 0.0) & (s < length) & (signed <= tol) & (signed >= -1.5 * room_h)
        if np.count_nonzero(band) < 200:
            continue

        b_signed = signed[band]
        b_cols = cols[band]
        on_plane = np.abs(b_signed) <= tol
        behind = b_signed < -tol

        mid = on_plane & (z_rel[band] > 0.25 * room_h) & (z_rel[band] < 0.95 * room_h)
        if np.count_nonzero(mid) < 50:
            continue
        wall_col = np.median(b_cols[mid], axis=0)
        color_diff = np.linalg.norm(b_cols - wall_col[None, :], axis=1) > 0.18
        glare_win = (float(wall_col.mean()) < 0.88) & (b_cols.mean(axis=1) > 0.94)

        n_cols = max(1, int(np.ceil(length / cell)))
        ci = np.clip((s[band] / cell).astype(int), 0, n_cols - 1)
        ri = np.clip((z_rel[band] / cell).astype(int), 0, n_rows - 1)
        flat = ri * n_cols + ci
        size = n_rows * n_cols

        evid = behind | (on_plane & (color_diff | glare_win))
        wall_ok = on_plane & ~(color_diff | glare_win)
        n_evid = np.bincount(flat, weights=evid.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_wall = np.bincount(flat, weights=wall_ok.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_behind = np.bincount(flat, weights=behind.astype(np.float64), minlength=size).reshape(n_rows, n_cols)

        observed = (n_evid + n_wall) > 0
        open_cell = observed & (n_evid >= np.maximum(2.0, n_wall))
        wall_cell = observed & ~open_cell

        claimed_cols = np.zeros(n_cols, dtype=bool)

        # 1. Door pass (anchored near floor)
        r0, r1 = int(0.05 * n_rows), int(0.70 * n_rows)
        body_obs = observed[r0:r1].sum(axis=0)
        body_open = open_cell[r0:r1].sum(axis=0)
        obs_frac = body_obs / float(r1 - r0)
        open_frac = np.where(body_obs > 0, body_open / np.maximum(body_obs, 1), 0.0)
        door_cols = _close_1d((obs_frac >= 0.35) & (open_frac >= 0.58), gap=2)

        for cs, ce in _runs(door_cols):
            width = (ce - cs) * cell
            if width < 0.20 * room_h or width > 0.70 * room_h:
                continue

            run_obs = observed[:, cs:ce].sum(axis=1)
            run_open = open_cell[:, cs:ce].sum(axis=1)
            row_ok = np.where(run_obs > 0, run_open / np.maximum(run_obs, 1), 0.0) >= 0.5

            bottom = next((r for r in range(n_rows) if row_ok[r]), None)
            if bottom is None or bottom * cell > 0.12 * room_h:
                continue
            top, misses = bottom, 0
            for r in range(bottom, n_rows):
                if row_ok[r]:
                    top, misses = r, 0
                else:
                    misses += 1
                    if misses > 2:
                        break
            height = (top + 1 - bottom) * cell
            if height < 0.55 * room_h or height > 0.97 * room_h:
                continue

            lintel_rows = wall_cell[top + 1:min(n_rows, top + 5), cs:ce]
            has_lintel = lintel_rows.size > 0 and float(lintel_rows.mean()) >= 0.5

            behind_pts = float(n_behind[bottom:top + 1, cs:ce].sum())
            evid_pts = float(n_evid[bottom:top + 1, cs:ce].sum())
            behind_ratio = behind_pts / max(evid_pts, 1.0)
            conf = float(np.mean(open_frac[cs:ce])) * min(1.0, float(np.mean(obs_frac[cs:ce])) / 0.6)
            if has_lintel:
                conf = min(1.0, conf + 0.1)

            claimed_cols[cs:ce] = True
            openings.append({
                "type": "door",
                "wall_index": k,
                "offset_m": float(cs * cell),
                "width_m": float(width),
                "height_m": float(height),
                "bottom_m": float(bottom * cell),
                "confidence": round(conf, 3),
                "has_lintel": bool(has_lintel),
                "evidence": "recess_or_open" if behind_ratio >= 0.5 else "door_leaf_color",
            })

        # 2. Window pass (elevated above floor with wall sill below)
        w0, w1 = int(0.24 * n_rows), int(0.84 * n_rows)
        win_obs = observed[w0:w1].sum(axis=0)
        win_open = open_cell[w0:w1].sum(axis=0)
        w_obs_frac = win_obs / float(max(w1 - w0, 1))
        w_open_frac = np.where(win_obs > 0, win_open / np.maximum(win_obs, 1), 0.0)
        win_cols = _close_1d((~claimed_cols) & (w_obs_frac >= 0.35) & (w_open_frac >= 0.55), gap=2)

        for cs, ce in _runs(win_cols):
            width = (ce - cs) * cell
            if width < 0.22 * room_h or width > 0.90 * room_h:
                continue

            run_obs = observed[:, cs:ce].sum(axis=1)
            run_open = open_cell[:, cs:ce].sum(axis=1)
            row_ok = np.where(run_obs > 0, run_open / np.maximum(run_obs, 1), 0.0) >= 0.5

            # Find longest elevated vertical run starting above w0*0.7
            min_bot_r = max(1, int(0.16 * n_rows))
            best_span = None
            cur_s = None
            for r in range(min_bot_r, n_rows):
                if row_ok[r] and cur_s is None:
                    cur_s = r
                elif (not row_ok[r]) and cur_s is not None:
                    if best_span is None or (r - cur_s) > (best_span[1] - best_span[0]):
                        best_span = (cur_s, r)
                    cur_s = None
            if cur_s is not None:
                if best_span is None or (n_rows - cur_s) > (best_span[1] - best_span[0]):
                    best_span = (cur_s, n_rows)

            if best_span is None:
                continue
            bottom, top_excl = best_span
            top = top_excl - 1
            height = (top + 1 - bottom) * cell
            if height < 0.22 * room_h or height > 0.72 * room_h:
                continue
            if (top + 1) * cell > 0.95 * room_h:
                continue

            sill_rows = wall_cell[max(0, bottom - 4):bottom, cs:ce]
            lintel_rows = wall_cell[top + 1:min(n_rows, top + 5), cs:ce]
            has_sill = sill_rows.size > 0 and float(sill_rows.mean()) >= 0.45
            has_lintel = lintel_rows.size > 0 and float(lintel_rows.mean()) >= 0.45
            if not has_sill:
                continue

            behind_pts = float(n_behind[bottom:top + 1, cs:ce].sum())
            evid_pts = float(n_evid[bottom:top + 1, cs:ce].sum())
            behind_ratio = behind_pts / max(evid_pts, 1.0)
            conf = float(np.mean(w_open_frac[cs:ce])) * min(1.0, float(np.mean(w_obs_frac[cs:ce])) / 0.6)
            if has_lintel:
                conf = min(1.0, conf + 0.1)

            openings.append({
                "type": "window",
                "wall_index": k,
                "offset_m": float(cs * cell),
                "width_m": float(width),
                "height_m": float(height),
                "bottom_m": float(bottom * cell),
                "confidence": round(conf, 3),
                "has_lintel": bool(has_lintel),
                "evidence": "recess_or_glass" if behind_ratio >= 0.4 else "window_pane",
            })

    openings.sort(key=lambda o: (o["wall_index"], o["offset_m"]))
    return openings


# Backward-compatible alias
detect_doors = detect_openings


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _metrics_dict(metrics: RoomMetrics) -> Dict:
    return {
        "height_mm": float(metrics.height_mm),
        "area_m2": float(metrics.area_m2),
        "perimeter_m": float(metrics.perimeter_m),
        "bbox_width_mm": float(metrics.bbox_dims[0]),
        "bbox_depth_mm": float(metrics.bbox_dims[1]),
        "shape_name": metrics.shape_name,
        "wall_count": int(metrics.wall_count),
        "vertices_mm": [[float(x), float(y)] for x, y in metrics.vertices],
        "walls": [
            {
                "id": w["id"],
                "direction": w["dir"],
                "length_mm": float(w["length_mm"]),
                "area_m2": float(w["area_m2"]),
            }
            for w in metrics.wall_metrics
        ],
    }

def refine_room_metrics_with_planes(ply_path: str, room_metrics: Dict) -> Tuple[Dict, Optional[List[List[float]]]]:
    """
    Returns (updated_room_metrics, refined_vertices_world_m).
    Falls back to the original metrics if the plane layout is not trustworthy.
    """
    topdown = (room_metrics.get("projection_cleaning") or {}).get("topdown") or {}
    verts_world = topdown.get("vertices_world_m")
    yaw_deg = float(topdown.get("yaw_alignment_deg", 0.0))
    if not verts_world or len(verts_world) < 3:
        return room_metrics, verts_world

    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty():
        return room_metrics, verts_world
    pts = np.asarray(pcd.points, dtype=np.float64)
    cols = (
        np.asarray(pcd.colors, dtype=np.float64)
        if pcd.has_colors()
        else np.full((len(pts), 3), 0.85, dtype=np.float64)
    )

    planes = fit_room_planes(pts, verts_world)
    wall_planes = planes["wall_planes"]
    if len(wall_planes) < 3:
        return room_metrics, verts_world

    z_floor, z_ceil = planes["z_floor"], planes["z_ceil"]
    ransac_height_mm = (z_ceil - z_floor) * 1000.0
    orig_height_mm = float(room_metrics.get("height_mm") or ransac_height_mm)
    height_ratio = ransac_height_mm / max(orig_height_mm, 1e-6)
    final_height_mm = ransac_height_mm if (0.75 <= height_ratio <= 1.25) else orig_height_mm

    # Keep the Manhattan-snapped top-down polygon intact (do NOT replace it with
    # unaligned RANSAC line intersections which can skew/distort the floorplan).
    new_metrics = dict(room_metrics)
    new_metrics["height_mm"] = float(final_height_mm)
    if new_metrics.get("walls") and orig_height_mm > 0 and final_height_mm != orig_height_mm:
        scale_h = final_height_mm / orig_height_mm
        new_metrics["walls"] = [
            {**w, "area_m2": float(w["area_m2"]) * scale_h}
            for w in new_metrics["walls"]
        ]

    # Align edge index k with orig_poly (same order as room_metrics["walls"])
    orig_poly = np.asarray(verts_world, dtype=np.float64)
    ox, oy = orig_poly[:, 0], orig_poly[:, 1]
    is_cw = 0.5 * float(np.sum(ox * np.roll(oy, -1) - np.roll(ox, -1) * oy)) < 0
    detected = detect_openings(pts, cols, orig_poly, wall_planes, z_floor, z_ceil, is_cw=is_cw)
    openings = []
    d_idx, w_idx = 0, 0
    for op in detected:
        if op["type"] == "window":
            oid = f"WIN{w_idx}"
            w_idx += 1
        else:
            oid = f"D{d_idx}"
            d_idx += 1
        openings.append({
            "id": oid,
            "type": op["type"],
            "wall_id": f"W{op['wall_index']}",
            "offset_mm": round(op["offset_m"] * 1000.0, 1),
            "width_mm": round(op["width_m"] * 1000.0, 1),
            "height_mm": round(op["height_m"] * 1000.0, 1),
            "bottom_mm": round(op["bottom_m"] * 1000.0, 1),
            "confidence": op["confidence"],
            "has_lintel": op["has_lintel"],
            "evidence": op["evidence"],
        })
    new_metrics["openings"] = openings
    new_metrics["door_count"] = d_idx
    new_metrics["window_count"] = w_idx

    new_metrics["plane_layout"] = {
        "applied": True,
        "z_floor_m": z_floor,
        "z_ceil_m": z_ceil,
        "ransac_height_mm": round(float(ransac_height_mm), 1),
        "floor_inliers": planes["floor_inliers"],
        "ceil_inliers": planes["ceil_inliers"],
        "wall_planes_fitted": len(wall_planes),
    }

    return new_metrics, verts_world
