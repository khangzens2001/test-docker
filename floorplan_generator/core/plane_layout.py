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

import math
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
        band = in_height & (s >= 0.0) & (s < length) & (signed <= tol) & (signed >= -2.0 * room_h)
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
            win_open_grid = (n_sem_win > 0) | (observed & (n_behind >= np.maximum(2.0, n_wall)))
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

                # Reject cabinets in front of a real wall or full-wall unframed color blocks,
                # but keep genuine open-doorway spill-outs (behind_ratio >= 0.65).
                top_back_wall = float((n_back_wall[int(0.85 * n_rows):, cs:ce] > 0).mean())
                if top_back_wall >= 0.35 and not has_lintel and sem_door_hits == 0 and behind_ratio < 0.65:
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


def detect_wall_reliefs(
    pts: np.ndarray,
    wall_planes: List[Dict],
    z_floor: float,
    z_ceil: float,
    existing_openings: Optional[List[Dict]] = None,
    grid_step_m: float = 0.03,
    depth_thresh_m: float = 0.06,
    max_relief_depth_m: float = 0.65,
    min_area_m2: float = 0.06,
) -> List[Dict]:
    """
    Detects architectural protrusions (pillars, beams, wall-mounted boxes)
    and recesses (wall niches, recessed door/window alcoves) on each wall plane.
    """
    from scipy.ndimage import label

    height_m = max(z_ceil - z_floor, 0.5)
    z_min = z_floor + 0.03
    z_max = z_ceil - 0.03
    if z_max <= z_min + 0.15:
        return []

    nz = max(4, int(np.ceil((z_max - z_min) / grid_step_m)))
    min_cells = max(6, int(min_area_m2 / (grid_step_m ** 2)))
    openings = existing_openings or []

    reliefs: List[Dict] = []
    for wall_idx, wp in enumerate(wall_planes):
        p1 = np.asarray(wp["p1"], dtype=np.float64)
        tangent = np.asarray(wp["tangent_2d"], dtype=np.float64)
        seg_len = float(wp["seg_len"])
        n_in = np.asarray(wp["normal_3d"], dtype=np.float64)[:2]
        if seg_len < 0.25:
            continue

        ns = max(4, int(np.ceil(seg_len / grid_step_m)))
        rel_xy = pts[:, :2] - p1
        s_coord = rel_xy @ tangent
        inward = rel_xy @ n_in
        z_coord = pts[:, 2]

        mask = (
            (s_coord >= 0.0)
            & (s_coord < seg_len)
            & (z_coord >= z_min)
            & (z_coord < z_max)
            & (inward >= -max_relief_depth_m)
            & (inward <= max_relief_depth_m)
        )
        if int(np.sum(mask)) < 40:
            continue

        s_sub = s_coord[mask]
        z_sub = z_coord[mask]
        d_sub = inward[mask]

        is_idx = np.clip(np.floor(s_sub / grid_step_m).astype(np.int32), 0, ns - 1)
        iz_idx = np.clip(np.floor((z_sub - z_min) / grid_step_m).astype(np.int32), 0, nz - 1)

        # Compute per-cell median signed inward distance
        flat_idx = iz_idx * ns + is_idx
        order = np.argsort(flat_idx)
        sorted_flat = flat_idx[order]
        sorted_d = d_sub[order]
        uniq_cells, split_starts, counts = np.unique(sorted_flat, return_index=True, return_counts=True)

        protrusion_grid = np.zeros((nz, ns), dtype=bool)
        recess_grid = np.zeros((nz, ns), dtype=bool)
        depth_grid = np.zeros((nz, ns), dtype=np.float32)

        for cell_id, start, cnt in zip(uniq_cells, split_starts, counts):
            if cnt < 3:
                continue
            med_d = float(np.median(sorted_d[start : start + cnt]))
            rz = int(cell_id // ns)
            rs = int(cell_id % ns)
            depth_grid[rz, rs] = med_d
            if med_d >= 0.07:
                protrusion_grid[rz, rs] = True
            elif med_d <= -0.07:
                recess_grid[rz, rs] = True

        # Mask out already-detected openings for BOTH protrusions and recesses
        # so open door leaves/frames are never drawn as boxes on top of doors.
        opening_mask = np.zeros((nz, ns), dtype=bool)
        for op in openings:
            if int(op.get("wall_index", -1)) != wall_idx:
                continue
            os0 = max(0, int(np.floor(float(op["offset_m"]) / grid_step_m)) - 1)
            os1 = min(ns, int(np.ceil((float(op["offset_m"]) + float(op["width_m"])) / grid_step_m)) + 1)
            oz0 = max(0, int(np.floor((float(op["bottom_m"]) - 0.03) / grid_step_m)) - 1)
            oz1 = min(nz, int(np.ceil((float(op["bottom_m"]) + float(op["height_m"]) - 0.03) / grid_step_m)) + 1)
            if os1 > os0 and oz1 > oz0:
                opening_mask[oz0:oz1, os0:os1] = True

        for r_type, grid in (("protrusion", protrusion_grid), ("recess", recess_grid)):
            clean_grid = grid & (~opening_mask)
            labeled, num_comp = label(clean_grid)
            for cid in range(1, num_comp + 1):
                comp = labeled == cid
                if int(np.sum(comp)) < min_cells:
                    continue
                zs, ss = np.where(comp)
                offset_m = float(ss.min()) * grid_step_m
                width_m = float(ss.max() - ss.min() + 1) * grid_step_m
                bottom_m = float(zs.min()) * grid_step_m + 0.03
                height_rel_m = float(zs.max() - zs.min() + 1) * grid_step_m
                if width_m < 0.15 or height_rel_m < 0.15:
                    continue
                # Reject huge furniture/opposite-wall blobs covering most of the wall
                if width_m > 0.55 * seg_len and height_rel_m > 0.55 * height_m:
                    continue
                # Wall-wide horizontal beams/ledges are captured in cross_section_pts
                if width_m >= 0.72 * seg_len:
                    continue
                med_depth_m = float(np.median(np.abs(depth_grid[comp])))
                reliefs.append({
                    "wall_index": wall_idx,
                    "type": r_type,
                    "offset_m": round(offset_m, 4),
                    "width_m": round(width_m, 4),
                    "height_m": round(height_rel_m, 4),
                    "bottom_m": round(bottom_m, 4),
                    "depth_m": round(med_depth_m, 4),
                })

    reliefs.sort(key=lambda r: (r["wall_index"], r["offset_m"]))
    return reliefs


def _rdp_2d(pts: List[List[float]], eps: float) -> List[List[float]]:
    if len(pts) <= 2:
        return pts
    x1, y1 = pts[0]
    x2, y2 = pts[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = math.hypot(dx, dy)
    max_d = -1.0
    idx = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if denom < 1e-6:
            d = math.hypot(px - x1, py - y1)
        else:
            d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom
        if d > max_d:
            max_d = d
            idx = i
    if max_d > eps:
        left = _rdp_2d(pts[: idx + 1], eps)
        right = _rdp_2d(pts[idx:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def detect_wall_cross_sections(
    pts: np.ndarray,
    wall_planes: List[Dict],
    z_floor: float,
    z_ceil: float,
    height_mm: float,
    existing_openings: Optional[List[Dict]] = None,
    band_step_m: float = 0.06,
    max_depth_m: float = 0.65,
) -> Dict[int, List[List[float]]]:
    """
    Extracts per-wall vertical cross-section profiles `[[z_mm, y_mm], ...]`
    from y=0 (floor) to y=height_mm (ceiling) to represent full-width wall
    protrusions (beams, ledges, slopes, z_mm > 0) and recesses (z_mm < 0).
    """
    room_h = max(z_ceil - z_floor, 0.5)
    openings = existing_openings or []
    sections: Dict[int, List[List[float]]] = {}

    n_bands = max(8, int(round(room_h / band_step_m)))
    band_edges = np.linspace(0.0, room_h, n_bands + 1)

    for wall_idx, wp in enumerate(wall_planes):
        p1 = np.asarray(wp["p1"], dtype=np.float64)
        tangent = np.asarray(wp["tangent_2d"], dtype=np.float64)
        seg_len = float(wp["seg_len"])
        n_in = np.asarray(wp["normal_3d"], dtype=np.float64)[:2]
        if seg_len < 0.35:
            continue

        margin_s = min(0.10, 0.15 * seg_len)
        usable_len = max(0.1, seg_len - 2.0 * margin_s)
        rel_xy = pts[:, :2] - p1
        s_coord = rel_xy @ tangent
        inward = rel_xy @ n_in
        y_rel = pts[:, 2] - z_floor

        mask = (
            (s_coord >= margin_s)
            & (s_coord <= seg_len - margin_s)
            & (y_rel >= 0.0)
            & (y_rel <= room_h)
            & (inward >= -max_depth_m)
            & (inward <= max_depth_m)
        )
        if int(np.sum(mask)) < 60:
            continue

        s_sub = s_coord[mask]
        y_sub = y_rel[mask]
        d_sub = inward[mask]

        # Exclude points inside openings on this wall
        wall_ops = [op for op in openings if int(op.get("wall_index", -1)) == wall_idx]
        if wall_ops:
            keep = np.ones(len(s_sub), dtype=bool)
            for op in wall_ops:
                s0 = float(op["offset_m"]) - 0.05
                s1 = float(op["offset_m"]) + float(op["width_m"]) + 0.05
                y0 = float(op["bottom_m"]) - 0.05
                y1 = float(op["bottom_m"]) + float(op["height_m"]) + 0.05
                in_op = (s_sub >= s0) & (s_sub <= s1) & (y_sub >= y0) & (y_sub <= y1)
                keep &= ~in_op
            s_sub = s_sub[keep]
            y_sub = y_sub[keep]
            d_sub = d_sub[keep]

        if len(s_sub) < 40:
            continue

        raw_profile: List[List[float]] = []
        has_feature = False
        n_s_bins = max(4, int(round(usable_len / 0.12)))

        for b in range(n_bands):
            yb0, yb1 = float(band_edges[b]), float(band_edges[b + 1])
            ym = 0.5 * (yb0 + yb1)
            ym_mm = round((ym / room_h) * height_mm, 1)
            b_mask = (y_sub >= yb0) & (y_sub < yb1)
            if int(np.sum(b_mask)) < 6:
                raw_profile.append([0.0, ym_mm])
                continue
            d_band = d_sub[b_mask]
            s_band = s_sub[b_mask]
            med_d = float(np.median(d_band))
            if abs(med_d) < 0.045:
                raw_profile.append([0.0, ym_mm])
                continue
            # Verify the protrusion/recess spans a substantial portion of the wall width
            same_side = np.abs(d_band - med_d) <= 0.07
            if int(np.sum(same_side)) < 5:
                raw_profile.append([0.0, ym_mm])
                continue
            s_bins = np.unique(np.clip(
                np.floor((s_band[same_side] - margin_s) / usable_len * n_s_bins).astype(int),
                0,
                n_s_bins - 1,
            ))
            coverage = len(s_bins) / float(n_s_bins)
            if coverage >= 0.45:
                z_mm = round(med_d * 1000.0, 1)
                raw_profile.append([z_mm, ym_mm])
                has_feature = True
            else:
                raw_profile.append([0.0, ym_mm])

        if not has_feature:
            continue

        # Anchor exact floor (y=0) and ceiling (y=height_mm)
        pts_prof = [[raw_profile[0][0], 0.0]] + raw_profile + [[raw_profile[-1][0], round(float(height_mm), 1)]]
        simplified = _rdp_2d(pts_prof, eps=28.0)
        # Snap near-zero vertices to 0.0 and clamp to [-650, 650]
        cleaned = [
            [
                0.0 if abs(p[0]) < 35.0 else round(max(-650.0, min(650.0, p[0])), 1),
                round(max(0.0, min(float(height_mm), p[1])), 1),
            ]
            for p in simplified
        ]
        if any(abs(p[0]) >= 35.0 for p in cleaned):
            sections[wall_idx] = cleaned

    return sections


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

            # Never bridge an edge that contains a door or window
            d1_c, d1_cov = _edge_sem_fraction(door_pts, p_a, p_b, z_floor, z_ceil)
            d2_c, d2_cov = _edge_sem_fraction(door_pts, p_b, p_c, z_floor, z_ceil)
            w1_c, w1_cov = _edge_sem_fraction(window_pts, p_a, p_b, z_floor, z_ceil)
            w2_c, w2_cov = _edge_sem_fraction(window_pts, p_b, p_c, z_floor, z_ceil)
            if (d1_c >= 10 and d1_cov >= 0.20) or (d2_c >= 10 and d2_cov >= 0.20):
                continue
            if (w1_c >= 10 and w1_cov >= 0.20) or (w2_c >= 10 and w2_cov >= 0.20):
                continue

            f1_c, f1_cov = _edge_sem_fraction(furniture_pts, p_a, p_b, z_floor, z_ceil)
            f2_c, f2_cov = _edge_sem_fraction(furniture_pts, p_b, p_c, z_floor, z_ceil)
            has_sem_furn = (f1_c >= 10 and f1_cov >= 0.25) or (f2_c >= 10 and f2_cov >= 0.25)
            is_shallow_strip = (min_len <= 0.22) and (max_len >= 2.5 * min_len)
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
    )
    if len(healed_poly) != len(orig_poly):
        from floorplan_generator.core.topdown_projection import (
            _rotate_points_2d,
            _snap_and_simplify_polygon,
        )

        orig_poly = healed_poly
        aligned_mm = _rotate_points_2d(orig_poly * 1000.0, yaw_deg)
        snapped_verts_mm, _ = _snap_and_simplify_polygon(aligned_mm, min_edge_mm=90.0)
        verts_world = orig_poly.tolist()
        if isinstance(new_metrics.get("projection_cleaning"), dict):
            pc = dict(new_metrics["projection_cleaning"])
            if isinstance(pc.get("topdown"), dict):
                td = dict(pc["topdown"])
                td["vertices_world_m"] = verts_world
                td["vertices_count"] = len(snapped_verts_mm)
                pc["topdown"] = td
            new_metrics["projection_cleaning"] = pc
        recomputed = RoomMetrics(snapped_verts_mm, final_height_mm)
        new_metrics.update(_metrics_dict(recomputed))
        ox, oy = orig_poly[:, 0], orig_poly[:, 1]
        is_cw = 0.5 * float(np.sum(ox * np.roll(oy, -1) - np.roll(ox, -1) * oy)) < 0
    else:
        # Ensure exported vertices_mm remain strictly rectilinear (horizontal/vertical)
        cur_verts = new_metrics.get("vertices_mm") or []
        if len(cur_verts) >= 4:
            non_ortho = any(
                abs(cur_verts[(i + 1) % len(cur_verts)][0] - cur_verts[i][0]) > 1.0
                and abs(cur_verts[(i + 1) % len(cur_verts)][1] - cur_verts[i][1]) > 1.0
                for i in range(len(cur_verts))
            )
            if non_ortho:
                from floorplan_generator.core.topdown_projection import _snap_and_simplify_polygon

                snapped_verts_mm, _ = _snap_and_simplify_polygon(
                    np.asarray(cur_verts, dtype=np.float64),
                    min_edge_mm=90.0,
                )
                recomputed = RoomMetrics(snapped_verts_mm, final_height_mm)
                new_metrics.update(_metrics_dict(recomputed))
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

    try:
        detected_reliefs = detect_wall_reliefs(
            pts,
            wall_planes,
            z_floor,
            z_ceil,
            existing_openings=detected,
        )
        wall_reliefs = []
        for r_idx, rel in enumerate(detected_reliefs):
            wall_reliefs.append({
                "id": f"REL{r_idx}",
                "type": rel["type"],
                "wall_id": f"W{rel['wall_index']}",
                "offset_mm": round(rel["offset_m"] * 1000.0, 1),
                "width_mm": round(rel["width_m"] * 1000.0, 1),
                "height_mm": round(rel["height_m"] * 1000.0, 1),
                "bottom_mm": round(rel["bottom_m"] * 1000.0, 1),
                "depth_mm": round(rel["depth_m"] * 1000.0, 1),
            })
        new_metrics["wall_reliefs"] = wall_reliefs
    except Exception as exc:
        print(f"Warning: detect_wall_reliefs failed: {exc}", flush=True)
        new_metrics["wall_reliefs"] = []

    try:
        wall_sections = detect_wall_cross_sections(
            pts,
            wall_planes,
            z_floor,
            z_ceil,
            height_mm=final_height_mm,
            existing_openings=detected,
        )
        if new_metrics.get("walls") and wall_sections:
            updated_walls = []
            for idx, w in enumerate(new_metrics["walls"]):
                sec = wall_sections.get(idx)
                if sec:
                    updated_walls.append({**w, "cross_section_pts": sec})
                else:
                    updated_walls.append(w)
            new_metrics["walls"] = updated_walls
    except Exception as exc:
        print(f"Warning: detect_wall_cross_sections failed: {exc}", flush=True)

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
