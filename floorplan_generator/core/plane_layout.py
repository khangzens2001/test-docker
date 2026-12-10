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


def detect_doors(
    pts: np.ndarray,
    cols: np.ndarray,
    corners: np.ndarray,
    wall_planes: List[Dict],
    z_floor: float,
    z_ceil: float,
) -> List[Dict]:
    room_h = max(z_ceil - z_floor, 1e-6)
    cell = room_h / 48.0
    tol = max(0.012, 0.022 * room_h)
    n_rows = 48
    m = len(wall_planes)
    doors: List[Dict] = []

    z_rel = pts[:, 2] - z_floor
    in_height = (z_rel >= 0.0) & (z_rel < room_h)

    for k in range(m):
        wp = wall_planes[k]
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
        color_diff = np.linalg.norm(b_cols - wall_col[None, :], axis=1) > 0.20

        n_cols = max(1, int(np.ceil(length / cell)))
        ci = np.clip((s[band] / cell).astype(int), 0, n_cols - 1)
        ri = np.clip((z_rel[band] / cell).astype(int), 0, n_rows - 1)
        flat = ri * n_cols + ci
        size = n_rows * n_cols

        evid = behind | (on_plane & color_diff)
        wall_ok = on_plane & ~color_diff
        n_evid = np.bincount(flat, weights=evid.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_wall = np.bincount(flat, weights=wall_ok.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_behind = np.bincount(flat, weights=behind.astype(np.float64), minlength=size).reshape(n_rows, n_cols)

        observed = (n_evid + n_wall) > 0
        door_cell = observed & (n_evid >= np.maximum(2.0, n_wall))
        wall_cell = observed & ~door_cell

        r0, r1 = int(0.05 * n_rows), int(0.70 * n_rows)
        body_obs = observed[r0:r1].sum(axis=0)
        body_door = door_cell[r0:r1].sum(axis=0)
        obs_frac = body_obs / float(r1 - r0)
        door_frac = np.where(body_obs > 0, body_door / np.maximum(body_obs, 1), 0.0)
        col_mask = (obs_frac >= 0.35) & (door_frac >= 0.60)
        col_mask = _close_1d(col_mask, gap=2)

        for cs, ce in _runs(col_mask):
            width = (ce - cs) * cell
            if width < 0.20 * room_h or width > 0.60 * room_h:
                continue

            run_obs = observed[:, cs:ce].sum(axis=1)
            run_door = door_cell[:, cs:ce].sum(axis=1)
            row_frac = np.where(run_obs > 0, run_door / np.maximum(run_obs, 1), 0.0)
            row_ok = row_frac >= 0.5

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
            if height < 0.60 * room_h or height > 0.97 * room_h:
                continue

            lintel_rows = wall_cell[top + 1:min(n_rows, top + 5), cs:ce]
            has_lintel = lintel_rows.size > 0 and float(lintel_rows.mean()) >= 0.5

            behind_pts = float(n_behind[bottom:top + 1, cs:ce].sum())
            evid_pts = float(n_evid[bottom:top + 1, cs:ce].sum())
            behind_ratio = behind_pts / max(evid_pts, 1.0)
            conf = float(np.mean(door_frac[cs:ce])) * min(1.0, float(np.mean(obs_frac[cs:ce])) / 0.6)
            if has_lintel:
                conf = min(1.0, conf + 0.1)

            doors.append({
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
    return doors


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

    corners, corner_src = compute_plane_corners(wall_planes)
    orig_poly = np.asarray(verts_world, dtype=np.float64)
    area_ratio = _polygon_area(corners) / max(_polygon_area(orig_poly), 1e-9)
    if not (0.6 <= area_ratio <= 1.4) or not _is_simple_polygon(corners):
        room_metrics = dict(room_metrics)
        room_metrics["plane_layout"] = {
            "applied": False,
            "reason": "invalid_plane_polygon",
            "area_ratio": float(area_ratio),
        }
        return room_metrics, verts_world

    z_floor, z_ceil = planes["z_floor"], planes["z_ceil"]
    height_mm = (z_ceil - z_floor) * 1000.0

    # Same 2D frame as the top-down floorplan: rotate by yaw, shift to origin
    aligned_mm = _rotate_points_2d(corners * 1000.0, yaw_deg)
    min_xy = aligned_mm.min(axis=0)
    verts_mm = [[round(float(x), 1), round(float(y), 1)] for x, y in (aligned_mm - min_xy)]

    metrics = RoomMetrics(verts_mm, height_mm)
    new_metrics = dict(room_metrics)
    new_metrics["topdown_vertices_mm"] = room_metrics.get("vertices_mm")
    new_metrics["topdown_height_mm"] = room_metrics.get("height_mm")
    new_metrics.update(_metrics_dict(metrics))

    doors = detect_doors(pts, cols, corners, wall_planes, z_floor, z_ceil)
    openings = []
    for i, dr in enumerate(doors):
        openings.append({
            "id": f"D{i}",
            "type": dr["type"],
            "wall_id": f"W{dr['wall_index']}",
            "offset_mm": round(dr["offset_m"] * 1000.0, 1),
            "width_mm": round(dr["width_m"] * 1000.0, 1),
            "height_mm": round(dr["height_m"] * 1000.0, 1),
            "bottom_mm": round(dr["bottom_m"] * 1000.0, 1),
            "confidence": dr["confidence"],
            "has_lintel": dr["has_lintel"],
            "evidence": dr["evidence"],
        })
    new_metrics["openings"] = openings
    new_metrics["door_count"] = len(openings)

    new_metrics["layout_confidence"] = {
        "shape_model": "RANSAC_PLANE_INTERSECTION",
        "source": "ransac_plane_intersection",
        "vertices_count": len(verts_mm),
        "corners_from_planes": int(sum(1 for s in corner_src if s == "plane_intersection")),
        "corners_fallback": int(sum(1 for s in corner_src if s != "plane_intersection")),
        "area_ratio_vs_topdown": round(float(area_ratio), 4),
    }
    new_metrics["plane_layout"] = {
        "applied": True,
        "z_floor_m": z_floor,
        "z_ceil_m": z_ceil,
        "floor_inliers": planes["floor_inliers"],
        "ceil_inliers": planes["ceil_inliers"],
        "corners_world_m": corners.tolist(),
        "corner_sources": corner_src,
        "walls": [
            {
                "id": f"W{k}",
                "normal": [float(v) for v in wp["normal_3d"][:2]],
                "d": float(wp["d"]),
            }
            for k, wp in enumerate(wall_planes)
        ],
    }
    pc = dict(new_metrics.get("projection_cleaning") or {})
    td = dict(pc.get("topdown") or {})
    td["vertices_world_m_refined"] = corners.tolist()
    pc["topdown"] = td
    new_metrics["projection_cleaning"] = pc

    return new_metrics, corners.tolist()
