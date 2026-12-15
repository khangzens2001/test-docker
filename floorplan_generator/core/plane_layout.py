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


def _match_wall_plane(
    c1: np.ndarray,
    c2: np.ndarray,
    is_cw: bool,
    wall_planes: List[Dict],
) -> Tuple[np.ndarray, float]:
    """
    Returns (inward_normal_3d, d) for edge c1 -> c2.
    Matches a fitted RANSAC wall_plane only if it aligns closely in angle and
    position; otherwise derives the exact vertical plane from (c1, c2).
    """
    vec = c2 - c1
    length = float(np.linalg.norm(vec))
    t = vec / max(length, 1e-9)
    # In 2D: for CCW polygon, left normal (-ty, tx) points inward; for CW, right normal (ty, -tx) points inward.
    n2 = np.array([t[1], -t[0]], dtype=np.float64) if is_cw else np.array([-t[1], t[0]], dtype=np.float64)
    n_exact = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
    d_exact = -float(np.dot(n2, c1))

    mid = 0.5 * (c1 + c2)
    best_wp = None
    best_dist = 0.08
    for wp in wall_planes:
        wn = np.asarray(wp["normal_3d"], dtype=np.float64)
        wd = float(wp["d"])
        if float(np.dot(wn[:2], n2)) < 0.97:  # > ~14 deg mismatch
            continue
        dist = abs(float(np.dot(wn[:2], mid)) + wd)
        if dist < best_dist:
            best_dist = dist
            best_wp = (wn, wd)
    return best_wp if best_wp is not None else (n_exact, d_exact)


def _project_semantic_grid(
    sem_pts: Optional[np.ndarray],
    c1: np.ndarray,
    t: np.ndarray,
    length: float,
    n: np.ndarray,
    d: float,
    z_floor: float,
    room_h: float,
    cell: float,
    n_rows: int,
    n_cols: int,
) -> np.ndarray:
    """Projects 3D semantic points (door or window) onto wall k's (n_rows, n_cols) grid."""
    grid = np.zeros((n_rows, n_cols), dtype=np.float64)
    if sem_pts is None or len(sem_pts) == 0:
        return grid
    sem_tol = max(0.06, 0.06 * room_h)
    z_rel = sem_pts[:, 2] - z_floor
    signed = sem_pts @ n + d
    s = (sem_pts[:, :2] - c1) @ t
    mask = (
        (z_rel >= 0.0)
        & (z_rel < room_h)
        & (s >= 0.0)
        & (s < length)
        & (signed <= sem_tol)
        & (signed >= -0.25 * room_h)
    )
    if not np.any(mask):
        return grid
    ci = np.clip((s[mask] / cell).astype(int), 0, n_cols - 1)
    ri = np.clip((z_rel[mask] / cell).astype(int), 0, n_rows - 1)
    flat = ri * n_cols + ci
    return np.bincount(flat, minlength=n_rows * n_cols).reshape(n_rows, n_cols).astype(np.float64)


def detect_openings(
    pts: np.ndarray,
    cols: np.ndarray,
    corners: np.ndarray,
    wall_planes: List[Dict],
    z_floor: float,
    z_ceil: float,
    is_cw: bool = False,
    door_pts: Optional[np.ndarray] = None,
    window_pts: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Detects both doors (floor-anchored) and windows (elevated with sill below)
    along each wall edge `corners[k] -> corners[(k+1)%m]`.
    When `door_pts` / `window_pts` from 2D SegFormer segmentation are provided,
    uses semantic 3D votes to eliminate cabinet/glare false positives and catch
    same-color doors (e.g. frosted-glass bathroom doors).
    """
    has_semantic = (door_pts is not None) or (window_pts is not None)
    room_h = max(z_ceil - z_floor, 1e-6)
    cell = room_h / 48.0
    tol = max(0.010, 0.014 * room_h)
    n_rows = 48
    m = len(corners)
    if m < 3:
        return []
    openings: List[Dict] = []

    z_rel = pts[:, 2] - z_floor
    in_height = (z_rel >= 0.0) & (z_rel < room_h)

    # Pre-compute edge planes aligned 1-to-1 with corners[k] -> corners[(k+1)%m]
    edge_planes = [
        _match_wall_plane(corners[k], corners[(k + 1) % m], is_cw, wall_planes)
        for k in range(m)
    ]

    # Estimate global room wall color from mid-height on-plane points across all walls
    global_mid_cols = []
    for k in range(m):
        c1, c2 = corners[k], corners[(k + 1) % m]
        vec = c2 - c1
        length = float(np.linalg.norm(vec))
        if length < 0.25 * room_h:
            continue
        t = vec / length
        n, d = edge_planes[k]
        signed = pts @ n + d
        s = (pts[:, :2] - c1) @ t
        g_mask = (
            in_height
            & (s >= 0.0)
            & (s < length)
            & (np.abs(signed) <= tol)
            & (z_rel > 0.25 * room_h)
            & (z_rel < 0.95 * room_h)
        )
        if np.count_nonzero(g_mask) >= 20:
            global_mid_cols.append(cols[g_mask])
    room_wall_col = (
        np.median(np.vstack(global_mid_cols), axis=0)
        if global_mid_cols
        else np.array([0.82, 0.82, 0.82], dtype=np.float64)
    )

    for k in range(m):
        c1, c2 = corners[k], corners[(k + 1) % m]
        vec = c2 - c1
        length = float(np.linalg.norm(vec))
        if length < 0.25 * room_h:
            continue
        t = vec / length
        n, d = edge_planes[k]

        signed = pts @ n + d
        s = (pts[:, :2] - c1) @ t
        band = in_height & (s >= 0.0) & (s < length) & (signed <= tol) & (signed >= -1.2 * room_h)
        if np.count_nonzero(band) < 120:
            continue

        b_signed = signed[band]
        b_cols = cols[band]
        b_z = z_rel[band]
        on_plane = np.abs(b_signed) <= tol
        behind = b_signed < -tol

        mid = on_plane & (b_z > 0.25 * room_h) & (b_z < 0.95 * room_h)
        local_wall_col = np.median(b_cols[mid], axis=0) if np.count_nonzero(mid) >= 40 else room_wall_col
        # If local wall color is unusually dark/saturated compared to room walls, prefer room_wall_col
        # so a wall mostly covered by a dark door still contrasts against room walls.
        if float(np.linalg.norm(local_wall_col - room_wall_col)) > 0.16:
            wall_col = room_wall_col
        else:
            wall_col = local_wall_col

        lum = b_cols.mean(axis=1)
        wall_lum = float(wall_col.mean())
        door_tint = (np.linalg.norm(b_cols - wall_col[None, :], axis=1) > 0.11) & (lum < wall_lum - 0.05)
        color_diff = (np.linalg.norm(b_cols - wall_col[None, :], axis=1) > 0.15) | door_tint

        n_cols = max(1, int(np.ceil(length / cell)))
        ci = np.clip((s[band] / cell).astype(int), 0, n_cols - 1)
        ri = np.clip((b_z / cell).astype(int), 0, n_rows - 1)
        flat = ri * n_cols + ci
        size = n_rows * n_cols

        evid = behind | (on_plane & color_diff)
        wall_ok = on_plane & ~color_diff
        n_evid = np.bincount(flat, weights=evid.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_wall = np.bincount(flat, weights=wall_ok.astype(np.float64), minlength=size).reshape(n_rows, n_cols)
        n_behind = np.bincount(flat, weights=behind.astype(np.float64), minlength=size).reshape(n_rows, n_cols)

        # Back-wall detector: points 0.08..0.55*room_h behind the segment near ceiling height
        # indicate a cabinet/wardrobe placed in front of a real wall rather than a doorway.
        back_wall_pts = (b_signed < -0.08 * room_h) & (b_signed > -0.55 * room_h)
        n_back_wall = np.bincount(flat, weights=back_wall_pts.astype(np.float64), minlength=size).reshape(n_rows, n_cols)

        observed = (n_evid + n_wall) > 0
        open_cell = observed & (n_evid >= np.maximum(2.0, n_wall))
        wall_cell = observed & ~open_cell

        if has_semantic:
            n_sem_door = _project_semantic_grid(
                door_pts, c1, t, length, n, d, z_floor, room_h, cell, n_rows, n_cols
            )
            n_sem_win = _project_semantic_grid(
                window_pts, c1, t, length, n, d, z_floor, room_h, cell, n_rows, n_cols
            )
            door_obs_grid = observed | (n_sem_door > 0)
            door_sem_open = (n_sem_door > 0) | (observed & (n_behind >= np.maximum(2.0, n_wall)))
            win_obs_grid = observed | (n_sem_win > 0)
            win_open_grid = n_sem_win > 0
            # Pass 1: semantic + recessed doors (keeps SegFormer door bounds tight).
            # Pass 2: geometric/color fallback only on unclaimed columns.
            door_passes = [
                (door_obs_grid, door_sem_open, 0.28, 0.30, True),
                (observed, open_cell, 0.42, 0.42, False),
            ]
        else:
            n_sem_door = None
            n_sem_win = None
            win_obs_grid = observed
            win_open_grid = open_cell
            door_passes = [
                (observed, open_cell, 0.42, 0.42, False),
            ]

        claimed_cols = np.zeros(n_cols, dtype=bool)

        # 1. Door passes (anchored near floor)
        r0, r1 = int(0.05 * n_rows), int(0.75 * n_rows)
        for d_obs_grid, d_open_grid, min_door_open, min_row_open, is_sem_pass in door_passes:
            body_obs = d_obs_grid[r0:r1].sum(axis=0)
            body_open = d_open_grid[r0:r1].sum(axis=0)
            obs_frac = body_obs / float(max(r1 - r0, 1))
            open_frac = np.where(body_obs > 0, body_open / np.maximum(body_obs, 1), 0.0)
            door_cols = _close_1d((~claimed_cols) & (obs_frac >= 0.25) & (open_frac >= min_door_open), gap=2)

            for cs, ce in _runs(door_cols):
                if np.any(claimed_cols[cs:ce]):
                    continue
                width = (ce - cs) * cell
                if width < 0.18 * room_h or width > 0.78 * room_h:
                    continue

                run_obs = d_obs_grid[:, cs:ce].sum(axis=1)
                run_open = d_open_grid[:, cs:ce].sum(axis=1)
                row_ok = np.where(run_obs > 0, run_open / np.maximum(run_obs, 1), 0.0) >= min_row_open

                bottom = next((r for r in range(n_rows) if row_ok[r]), None)
                if bottom is None or bottom * cell > 0.22 * room_h:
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
                if height < 0.45 * room_h or height > 0.97 * room_h:
                    continue

                lintel_rows = wall_cell[top + 1:min(n_rows, top + 5), cs:ce]
                has_lintel = lintel_rows.size > 0 and float(lintel_rows.mean()) >= 0.45

                behind_pts = float(n_behind[bottom:top + 1, cs:ce].sum())
                evid_pts = float(n_evid[bottom:top + 1, cs:ce].sum())
                behind_ratio = behind_pts / max(evid_pts, 1.0)
                sem_door_hits = int((n_sem_door[bottom:top + 1, cs:ce] > 0).sum()) if n_sem_door is not None else 0

                # In the color fallback pass, don't steal elevated regions SegFormer tagged as windows.
                if (not is_sem_pass) and n_sem_win is not None and behind_ratio < 0.35 and bottom * cell > 0.12 * room_h:
                    if int((n_sem_win[bottom:top + 1, cs:ce] > 0).sum()) >= 5:
                        continue

                # Reject cabinets in front of a real wall or full-wall unframed color blocks
                top_back_wall = float((n_back_wall[int(0.85 * n_rows):, cs:ce] > 0).mean())
                if top_back_wall >= 0.35 and not has_lintel and sem_door_hits == 0:
                    continue
                if (not has_lintel) and sem_door_hits == 0 and (width >= 0.85 * length or height > 0.88 * room_h) and behind_ratio < 0.35:
                    continue

                conf = float(np.mean(open_frac[cs:ce])) * min(1.0, float(np.mean(obs_frac[cs:ce])) / 0.55)
                if has_lintel or sem_door_hits > 0:
                    conf = min(1.0, conf + 0.15)

                evidence = (
                    "segformer_door"
                    if sem_door_hits > 0
                    else ("recess_or_open" if behind_ratio >= 0.5 else "door_leaf_color")
                )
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
                    "evidence": evidence,
                })

        # 2. Window pass (elevated above floor with wall sill below)
        w0, w1 = int(0.24 * n_rows), int(0.84 * n_rows)
        win_obs = win_obs_grid[w0:w1].sum(axis=0)
        win_open = win_open_grid[w0:w1].sum(axis=0)
        w_obs_frac = win_obs / float(max(w1 - w0, 1))
        w_open_frac = np.where(win_obs > 0, win_open / np.maximum(win_obs, 1), 0.0)
        min_win_open = 0.22 if has_semantic else 0.55
        win_cols = _close_1d((~claimed_cols) & (w_obs_frac >= 0.30) & (w_open_frac >= min_win_open), gap=2)

        for cs, ce in _runs(win_cols):
            width = (ce - cs) * cell
            if width < 0.18 * room_h or width > 0.90 * room_h:
                continue

            run_obs = win_obs_grid[:, cs:ce].sum(axis=1)
            run_open = win_open_grid[:, cs:ce].sum(axis=1)
            row_ok = np.where(run_obs > 0, run_open / np.maximum(run_obs, 1), 0.0) >= (0.28 if has_semantic else 0.5)

            # Find longest elevated vertical run starting above w0*0.7
            min_bot_r = max(1, int(0.14 * n_rows))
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
            if height < 0.18 * room_h or height > 0.75 * room_h:
                continue
            if (top + 1) * cell > 0.96 * room_h:
                continue

            sill_rows = wall_cell[max(0, bottom - 4):bottom, cs:ce]
            lintel_rows = wall_cell[top + 1:min(n_rows, top + 5), cs:ce]
            has_sill = sill_rows.size > 0 and float(sill_rows.mean()) >= (0.35 if has_semantic else 0.45)
            has_lintel = lintel_rows.size > 0 and float(lintel_rows.mean()) >= 0.45
            if not has_sill:
                continue

            behind_pts = float(n_behind[bottom:top + 1, cs:ce].sum())
            evid_pts = float(n_evid[bottom:top + 1, cs:ce].sum())
            behind_ratio = behind_pts / max(evid_pts, 1.0)
            sem_win_hits = int((n_sem_win[bottom:top + 1, cs:ce] > 0).sum()) if n_sem_win is not None else 0
            if not has_semantic and ((not has_lintel) or behind_ratio < 0.28):
                continue

            conf = float(np.mean(w_open_frac[cs:ce])) * min(1.0, float(np.mean(w_obs_frac[cs:ce])) / 0.6)
            if has_lintel or sem_win_hits > 0:
                conf = min(1.0, conf + 0.15)

            evidence = (
                "segformer_window"
                if sem_win_hits > 0
                else ("recess_or_glass" if behind_ratio >= 0.4 else "window_pane")
            )
            openings.append({
                "type": "window",
                "wall_index": k,
                "offset_m": float(cs * cell),
                "width_m": float(width),
                "height_m": float(height),
                "bottom_m": float(bottom * cell),
                "confidence": round(conf, 3),
                "has_lintel": bool(has_lintel),
                "evidence": evidence,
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

def _edge_sem_fraction(
    sem_pts: Optional[np.ndarray],
    p1: np.ndarray,
    p2: np.ndarray,
    z_floor: float,
    z_ceil: float,
    tol: float = 0.12,
) -> Tuple[int, float]:
    """Returns (point_count, covered_length_fraction) of semantic points along segment p1->p2."""
    if sem_pts is None or len(sem_pts) == 0:
        return 0, 0.0
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    if length < 1e-4:
        return 0, 0.0
    t = vec / length
    n = np.array([-t[1], t[0]], dtype=np.float64)
    rel = sem_pts[:, :2] - p1
    s = rel @ t
    perp = np.abs(rel @ n)
    z = sem_pts[:, 2]
    mask = (z >= z_floor) & (z <= z_ceil) & (s >= -0.04) & (s <= length + 0.04) & (perp <= tol)
    cnt = int(np.count_nonzero(mask))
    if cnt == 0:
        return 0, 0.0
    n_bins = max(4, int(np.ceil(length / 0.08)))
    bi = np.clip((s[mask] / length * n_bins).astype(int), 0, n_bins - 1)
    cov = float(len(np.unique(bi))) / float(n_bins)
    return cnt, cov


def _heal_furniture_corner_notches(
    poly: np.ndarray,
    is_cw: bool,
    z_floor: float,
    z_ceil: float,
    furniture_pts: Optional[np.ndarray] = None,
    door_pts: Optional[np.ndarray] = None,
    window_pts: Optional[np.ndarray] = None,
    wall_pillar_pts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Detects concave corner indentations caused by wall-hugging cabinets/wardrobes
    (e.g. shoe cabinet in an entryway corner) and bridges them back to the outer
    corner intersection, while preserving real structural alcoves and doorways.
    """
    pts_list = [p.copy() for p in poly]
    changed = True
    while changed and len(pts_list) >= 6:
        changed = False
        m = len(pts_list)
        for i in range(m):
            p_prev = pts_list[(i - 1) % m]
            p_a = pts_list[i]
            p_b = pts_list[(i + 1) % m]
            p_c = pts_list[(i + 2) % m]
            p_next = pts_list[(i + 3) % m]

            e0 = p_a - p_prev
            e1 = p_b - p_a
            e2 = p_c - p_b
            e3 = p_next - p_c
            L0, L1, L2, L3 = (
                float(np.linalg.norm(e0)),
                float(np.linalg.norm(e1)),
                float(np.linalg.norm(e2)),
                float(np.linalg.norm(e3)),
            )
            if min(L0, L1, L2, L3) < 1e-4:
                continue
            u0, u1, u2, u3 = e0 / L0, e1 / L1, e2 / L2, e3 / L3

            # Orthogonal corner notch: e0 // e2, e1 // e3, e1 _|_ e2
            if np.dot(u0, u2) < 0.95 or np.dot(u1, u3) < 0.95 or abs(np.dot(u1, u2)) > 0.10:
                continue

            cross_a = float(u0[0] * u1[1] - u0[1] * u1[0])
            cross_b = float(u1[0] * u2[1] - u1[1] * u2[0])
            cross_c = float(u2[0] * u3[1] - u2[1] * u3[0])
            is_concave_b = (cross_b > 0.5) if is_cw else (cross_b < -0.5)
            is_convex_a = (cross_a < -0.5) if is_cw else (cross_a > 0.5)
            is_convex_c = (cross_c < -0.5) if is_cw else (cross_c > 0.5)
            if not (is_concave_b and is_convex_a and is_convex_c):
                continue

            min_len, max_len = min(L1, L2), max(L1, L2)
            if min_len > 0.75 or max_len > 1.80:
                continue

            f1_c, f1_cov = _edge_sem_fraction(furniture_pts, p_a, p_b, z_floor, z_ceil)
            f2_c, f2_cov = _edge_sem_fraction(furniture_pts, p_b, p_c, z_floor, z_ceil)
            wp1_c, wp1_cov = _edge_sem_fraction(wall_pillar_pts, p_a, p_b, z_floor, z_ceil)
            wp2_c, wp2_cov = _edge_sem_fraction(wall_pillar_pts, p_b, p_c, z_floor, z_ceil)

            # Never bridge an edge that is genuinely a door or window (not a misclassified cabinet door)
            d1_c, d1_cov = _edge_sem_fraction(door_pts, p_a, p_b, z_floor, z_ceil)
            d2_c, d2_cov = _edge_sem_fraction(door_pts, p_b, p_c, z_floor, z_ceil)
            w1_c, w1_cov = _edge_sem_fraction(window_pts, p_a, p_b, z_floor, z_ceil)
            w2_c, w2_cov = _edge_sem_fraction(window_pts, p_b, p_c, z_floor, z_ceil)
            if (d1_c >= 30 and d1_cov >= 0.45 and d1_c > f1_c) or (d2_c >= 30 and d2_cov >= 0.45 and d2_c > f2_c):
                continue
            if (w1_c >= 30 and w1_cov >= 0.45 and w1_c > f1_c) or (w2_c >= 30 and w2_cov >= 0.45 and w2_c > f2_c):
                continue

            f_total = f1_c + f2_c
            wp_total = wp1_c + wp2_c
            wp_dominant = (
                (wp_total >= 20)
                and (wp1_cov >= 0.25 or wp2_cov >= 0.25)
                and (wp_total >= 1.2 * max(f_total, 1))
            )
            if wp_dominant:
                continue

            has_sem_furn = ((f1_c >= 15 and f1_cov >= 0.25) or (f2_c >= 15 and f2_cov >= 0.25)) and (f_total > wp_total)
            is_shallow_strip = (min_len <= 0.22) and (max_len >= 2.5 * min_len) and (wp_total == 0 or f_total >= 0.5 * wp_total)
            if not (has_sem_furn or is_shallow_strip):
                continue

            p_corner = p_a + (p_c - p_b)
            # Replace p_a, p_b, p_c with p_corner
            remove_idx = {i, (i + 1) % m, (i + 2) % m}
            new_pts = []
            for idx in range(m):
                if idx == i:
                    new_pts.append(p_corner)
                elif idx not in remove_idx:
                    new_pts.append(pts_list[idx])
            pts_list = new_pts
            changed = True
            break

    return np.asarray(pts_list, dtype=np.float64)


def refine_room_metrics_with_planes(
    ply_path: str,
    room_metrics: Dict,
    door_pts: Optional[np.ndarray] = None,
    window_pts: Optional[np.ndarray] = None,
    furniture_pts: Optional[np.ndarray] = None,
    wall_pillar_pts: Optional[np.ndarray] = None,
) -> Tuple[Dict, Optional[List[List[float]]]]:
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

    healed_poly = _heal_furniture_corner_notches(
        orig_poly,
        is_cw=is_cw,
        z_floor=z_floor,
        z_ceil=z_ceil,
        furniture_pts=furniture_pts,
        door_pts=door_pts,
        window_pts=window_pts,
        wall_pillar_pts=wall_pillar_pts,
    )
    if len(healed_poly) != len(orig_poly):
        orig_poly = healed_poly
        verts_world = orig_poly.tolist()
        if isinstance(new_metrics.get("projection_cleaning"), dict):
            pc = dict(new_metrics["projection_cleaning"])
            if isinstance(pc.get("topdown"), dict):
                td = dict(pc["topdown"])
                td["vertices_world_m"] = verts_world
                td["vertices_count"] = len(verts_world)
                pc["topdown"] = td
            new_metrics["projection_cleaning"] = pc
        recomputed = RoomMetrics((orig_poly * 1000.0).tolist(), final_height_mm)
        new_metrics.update(_metrics_dict(recomputed))
        ox, oy = orig_poly[:, 0], orig_poly[:, 1]
        is_cw = 0.5 * float(np.sum(ox * np.roll(oy, -1) - np.roll(ox, -1) * oy)) < 0
    detected = detect_openings(
        pts,
        cols,
        orig_poly,
        wall_planes,
        z_floor,
        z_ceil,
        is_cw=is_cw,
        door_pts=door_pts,
        window_pts=window_pts,
    )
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
