from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def _fit_horizontal_ransac_plane(
    pts: np.ndarray,
    z_band_mask: np.ndarray,
    fallback_z: float,
    upward_normal: bool = True,
    dist_thresh: float = 0.025,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Fits a 3D horizontal plane (normal ~ [0, 0, +-1]) using Open3D RANSAC.
    Returns (unit_normal, d, inlier_global_mask) for plane equation dot(n, x) + d = 0,
    where unit_normal points into the room (+Z for floor, -Z for ceiling).
    """
    sub_idx = np.flatnonzero(z_band_mask)
    target_nz = 1.0 if upward_normal else -1.0

    if len(sub_idx) >= 50:
        sub_pcd = o3d.geometry.PointCloud()
        sub_pcd.points = o3d.utility.Vector3dVector(pts[sub_idx])
        try:
            plane_model, inliers = sub_pcd.segment_plane(
                distance_threshold=dist_thresh,
                ransac_n=3,
                num_iterations=500,
            )
            a, b, c, d = [float(v) for v in plane_model]
            norm = float(np.linalg.norm([a, b, c]))
            if norm > 1e-8 and abs(c / norm) >= 0.85 and len(inliers) >= 30:
                n = np.array([a, b, c], dtype=np.float64) / norm
                d = d / norm
                if (upward_normal and n[2] < 0) or ((not upward_normal) and n[2] > 0):
                    n = -n
                    d = -d
                signed = pts @ n + d
                inlier_mask = np.abs(signed) <= dist_thresh
                return n, d, inlier_mask
        except Exception:
            pass

    n = np.array([0.0, 0.0, target_nz], dtype=np.float64)
    d = -target_nz * fallback_z
    inlier_mask = np.abs(pts @ n + d) <= dist_thresh
    return n, d, inlier_mask


def _polygon_ccw_and_inward_normals(poly: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ensures 2D polygon `poly` (M, 2) has counter-clockwise winding and returns
    (poly_ccw, inward_normals_2d) where each normal points INTO the room interior.
    """
    x = poly[:, 0]
    y = poly[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        poly = poly[::-1].copy()

    m = len(poly)
    inward = np.zeros((m, 2), dtype=np.float64)
    for i in range(m):
        p1 = poly[i]
        p2 = poly[(i + 1) % m]
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        if length < 1e-8:
            inward[i] = np.array([0.0, 1.0])
        else:
            t = vec / length
            inward[i] = np.array([-t[1], t[0]], dtype=np.float64)
    return poly, inward


def _fit_outer_wall_planes_3d(
    pts: np.ndarray,
    poly_2d: np.ndarray,
    z_floor: float,
    z_ceil: float,
) -> List[Dict]:
    """
    Refines each 2D outer wall edge of `poly_2d` into a vertical plane descriptor
    using Open3D RANSAC + 2D SVD on inliers.
    """
    poly_ccw, inward_2d = _polygon_ccw_and_inward_normals(poly_2d)
    m = len(poly_ccw)
    height_m = max(z_ceil - z_floor, 0.5)
    mid_z_mask = (pts[:, 2] >= z_floor + 0.12 * height_m) & (pts[:, 2] <= z_ceil - 0.10 * height_m)

    wall_planes: List[Dict] = []
    for i in range(m):
        p1 = poly_ccw[i]
        p2 = poly_ccw[(i + 1) % m]
        vec = p2 - p1
        seg_len = float(np.linalg.norm(vec))
        if seg_len < 0.12:
            continue

        tangent_2d = vec / seg_len
        n_in_2d = inward_2d[i]
        n_3d = np.array([n_in_2d[0], n_in_2d[1], 0.0], dtype=np.float64)
        d_poly = -float(np.dot(n_in_2d, p1))

        rel = pts[:, :2] - p1
        s_coord = rel @ tangent_2d
        inward_dist = rel @ n_in_2d

        band_mask = (
            mid_z_mask
            & (s_coord >= -0.05)
            & (s_coord <= seg_len + 0.05)
            & (inward_dist >= -0.08)
            & (inward_dist <= 0.18)
        )
        cand_idx = np.flatnonzero(band_mask)

        best_n = n_3d.copy()
        best_d = d_poly

        if len(cand_idx) >= 60:
            outer_anchor = float(np.percentile(inward_dist[cand_idx], 25))
            outer_sub = cand_idx[np.abs(inward_dist[cand_idx] - outer_anchor) <= 0.08]
            if len(outer_sub) >= 40:
                sub_pcd = o3d.geometry.PointCloud()
                sub_pcd.points = o3d.utility.Vector3dVector(pts[outer_sub])
                try:
                    plane_model, inliers = sub_pcd.segment_plane(
                        distance_threshold=0.022,
                        ransac_n=3,
                        num_iterations=400,
                    )
                    a, b, c, _ = [float(v) for v in plane_model]
                    xy_norm = float(np.linalg.norm([a, b]))
                    if xy_norm > 0.85 and abs(c) < 0.30 and len(inliers) >= 25:
                        inl_xy = pts[outer_sub][inliers, :2]
                        mean_xy = inl_xy.mean(axis=0)
                        _, _, vh_xy = np.linalg.svd(inl_xy - mean_xy, full_matrices=False)
                        n2 = vh_xy[-1]
                        n_fit = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
                        d_fit = -float(np.dot(n2, mean_xy))
                        if np.dot(n_fit[:2], n_in_2d) < 0:
                            n_fit = -n_fit
                            d_fit = -d_fit
                        best_n = n_fit
                        best_d = d_fit
                except Exception:
                    best_d = d_poly - outer_anchor
            else:
                best_d = d_poly - outer_anchor

        p1_fit = p1 - (float(np.dot(best_n[:2], p1)) + best_d) * best_n[:2]
        p2_fit = p2 - (float(np.dot(best_n[:2], p2)) + best_d) * best_n[:2]
        vec_fit = p2_fit - p1_fit
        seg_len_fit = float(np.linalg.norm(vec_fit))
        if seg_len_fit >= 0.10:
            p1, p2 = p1_fit, p2_fit
            tangent_2d = vec_fit / seg_len_fit
            seg_len = seg_len_fit

        wall_planes.append({
            "index": i,
            "p1": p1,
            "p2": p2,
            "tangent_2d": tangent_2d,
            "seg_len": seg_len,
            "normal_3d": best_n,
            "d": best_d,
        })

    return wall_planes


def _points_in_polygon_2d(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test for arbitrary 2D polygons."""
    x = xy[:, 0]
    y = xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    m = len(poly)
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        cond = (y1 > y) != (y2 > y)
        if not np.any(cond):
            continue
        x_int = (x2 - x1) * (y[cond] - y1) / ((y2 - y1) + 1e-12) + x1
        inside[cond] ^= (x[cond] < x_int)
    return inside


def _project_surface_colors(
    grid_coords: np.ndarray,
    obs_coords: np.ndarray,
    obs_cols: np.ndarray,
    fallback_col: np.ndarray,
    max_real_dist: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    """
    Projects real RGB colors from clean architectural observations onto the
    parametric shell grid. Occluded regions beyond `max_real_dist` smoothly
    receive the clean surface median color with subtle grain.
    """
    n_grid = len(grid_coords)
    out_cols = np.tile(fallback_col, (n_grid, 1))
    real_colored = 0
    if len(obs_coords) >= 5 and n_grid > 0:
        tree = cKDTree(obs_coords)
        dists, idxs = tree.query(grid_coords, k=1, workers=-1)
        near = dists <= max_real_dist
        if np.any(near):
            out_cols[near] = obs_cols[idxs[near]]
            real_colored = int(near.sum())
        far = ~near
        if np.any(far):
            out_cols[far] = np.clip(
                fallback_col[None, :] + rng.normal(0.0, 0.004, size=(int(far.sum()), 3)),
                0.0,
                1.0,
            )
    elif n_grid > 0:
        out_cols = np.clip(
            out_cols + rng.normal(0.0, 0.004, size=out_cols.shape),
            0.0,
            1.0,
        )
    return out_cols, real_colored


def _triangulate_mask_grid(mask_2d: np.ndarray, offset: int = 0) -> np.ndarray:
    """Triangulates a (ny, nx) boolean grid where True entries are indexed 0..K-1."""
    ny, nx = mask_2d.shape
    if ny < 2 or nx < 2:
        return np.empty((0, 3), dtype=np.uint32)
    vid = np.full((ny, nx), -1, dtype=np.int64)
    vid[mask_2d] = np.arange(int(mask_2d.sum()), dtype=np.int64) + offset
    v00 = vid[:-1, :-1]
    v01 = vid[:-1, 1:]
    v10 = vid[1:, :-1]
    v11 = vid[1:, 1:]
    valid = (v00 >= 0) & (v01 >= 0) & (v10 >= 0) & (v11 >= 0)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.uint32)
    t1 = np.column_stack([v00[valid], v01[valid], v11[valid]])
    t2 = np.column_stack([v00[valid], v11[valid], v10[valid]])
    return np.vstack([t1, t2]).astype(np.uint32)


def _triangulate_full_grid(ny: int, nx: int, offset: int = 0) -> np.ndarray:
    """Triangulates a full (ny, nx) regular grid."""
    if ny < 2 or nx < 2:
        return np.empty((0, 3), dtype=np.uint32)
    vid = (np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)) + offset
    v00 = vid[:-1, :-1].ravel()
    v01 = vid[:-1, 1:].ravel()
    v10 = vid[1:, :-1].ravel()
    v11 = vid[1:, 1:].ravel()
    t1 = np.column_stack([v00, v01, v11])
    t2 = np.column_stack([v00, v11, v10])
    return np.vstack([t1, t2]).astype(np.uint32)


def segment_and_flatten_3d_room(
    ply_path: str,
    vertices_world_m: Optional[List[List[float]]] = None,
    output_ply_path: Optional[str] = None,
    output_glb_path: Optional[str] = None,
    voxel_size: float = 0.012,
    floor_thresh_m: float = 0.045,
    ceil_thresh_m: float = 0.055,
    wall_thresh_m: float = 0.045,
    contact_rim_m: float = 0.085,
    seed: int = 42,
) -> dict:
    """
    Empty Room Engine (Cách 1: Parametric Room Shell + Texture Projection).

    1. Fits 3D RANSAC Floor & Ceiling planes and uses the Manhattan-snapped
       floorplan polygon `vertices_world_m` as the exact watertight outer shell
       so the 3D empty room matches the 2D Floorplan 100% corner-for-corner.
    2. Separates clean architectural observations (floor, ceiling, walls, flush doors)
       from protruding 3D objects & their contact shadows.
    3. Synthesizes a uniform, watertight 3D shell grid (zero holes) for Floor,
       Ceiling, and every Wall segment.
    4. Projects real RGB colors onto visible regions (preserving doors & real
       paint/tile colors) and fills occluded areas cleanly with each surface's
       real median RGB color.
    """
    target_path = output_ply_path or ply_path
    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty():
        return {"applied": False, "reason": "empty_point_cloud"}

    pts = np.asarray(pcd.points, dtype=np.float64)
    cols = (
        np.asarray(pcd.colors, dtype=np.float64)
        if pcd.has_colors()
        else np.full((len(pts), 3), 0.85, dtype=np.float64)
    )

    z_low_p = float(np.percentile(pts[:, 2], 2))
    z_high_p = float(np.percentile(pts[:, 2], 98))
    room_h = z_high_p - z_low_p
    if room_h < 0.40:
        return {"applied": False, "reason": "degenerate_room_height"}

    # 1. Fit horizontal floor & ceiling heights
    floor_band = pts[:, 2] <= (z_low_p + 0.22 * room_h)
    n_floor, d_floor_eq, _ = _fit_horizontal_ransac_plane(
        pts, floor_band, fallback_z=z_low_p, upward_normal=True, dist_thresh=0.025
    )
    ceil_band = pts[:, 2] >= (z_high_p - 0.18 * room_h)
    n_ceil, d_ceil_eq, _ = _fit_horizontal_ransac_plane(
        pts, ceil_band, fallback_z=z_high_p, upward_normal=False, dist_thresh=0.030
    )
    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    z_floor = -(n_floor[0] * cx + n_floor[1] * cy + d_floor_eq) / (n_floor[2] if abs(n_floor[2]) > 1e-6 else 1.0)
    z_ceil = -(n_ceil[0] * cx + n_ceil[1] * cy + d_ceil_eq) / (n_ceil[2] if abs(n_ceil[2]) > 1e-6 else -1.0)
    if z_ceil - z_floor < 0.40:
        z_floor, z_ceil = z_low_p, z_high_p

    # 2. Exact watertight outer polygon (matching 2D Floorplan 100%)
    if vertices_world_m and len(vertices_world_m) >= 3:
        poly_2d = np.asarray(vertices_world_m, dtype=np.float64)
    else:
        x0, y0 = np.percentile(pts[:, :2], 2, axis=0)
        x1, y1 = np.percentile(pts[:, :2], 98, axis=0)
        poly_2d = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    poly_ccw, inward_2d = _polygon_ccw_and_inward_normals(poly_2d)
    m_walls = len(poly_ccw)

    # Compute distance from every VGGT point to the parametric polygon walls
    n_pts = len(pts)
    min_wall_dist = np.full(n_pts, np.inf, dtype=np.float64)
    nearest_wall_id = np.zeros(n_pts, dtype=np.int32)
    wall_s_coord = np.zeros(n_pts, dtype=np.float64)
    wall_segs: List[Dict] = []

    for w_idx in range(m_walls):
        p1 = poly_ccw[w_idx]
        p2 = poly_ccw[(w_idx + 1) % m_walls]
        vec = p2 - p1
        seg_len = float(np.linalg.norm(vec))
        if seg_len < 0.08:
            continue
        t2d = vec / seg_len
        n2d = inward_2d[w_idx]

        rel = pts[:, :2] - p1
        s_along = rel @ t2d
        inward_d = rel @ n2d
        s_clamped = np.clip(s_along, 0.0, seg_len)
        proj_xy = p1[None, :] + s_clamped[:, None] * t2d[None, :]
        d_seg = np.linalg.norm(pts[:, :2] - proj_xy, axis=1)

        out_span = (s_along < 0.0) | (s_along > seg_len)
        # Allow recessed doorframes (-0.10..0.0m) as part of the wall surface
        eff_dist = np.where((inward_d >= -0.10) & (inward_d < 0.0) & (~out_span), 0.0, d_seg)

        better = eff_dist < min_wall_dist
        if np.any(better):
            min_wall_dist[better] = eff_dist[better]
            nearest_wall_id[better] = len(wall_segs)
            wall_s_coord[better] = s_clamped[better]

        wall_segs.append({
            "index": len(wall_segs),
            "p1": p1,
            "p2": p2,
            "tangent_2d": t2d,
            "seg_len": seg_len,
        })

    if not wall_segs:
        return {"applied": False, "reason": "no_wall_segments"}

    # 3. Separate clean shell observations from protruding 3D objects
    dist_floor = pts[:, 2] - z_floor
    dist_ceil = z_ceil - pts[:, 2]

    is_floor = np.abs(dist_floor) <= floor_thresh_m
    is_ceil = np.abs(dist_ceil) <= ceil_thresh_m
    is_wall = min_wall_dist <= wall_thresh_m
    is_shell = is_floor | is_ceil | is_wall
    core_obj_mask = ~is_shell

    base_floor_col = (
        np.median(cols[is_floor], axis=0)
        if np.any(is_floor)
        else np.array([0.76, 0.76, 0.76])
    )
    base_ceil_col = (
        np.median(cols[is_ceil], axis=0)
        if np.any(is_ceil)
        else np.array([0.90, 0.90, 0.90])
    )
    wall_only_init = is_wall & (~is_floor) & (~is_ceil)
    base_wall_col = (
        np.median(cols[wall_only_init], axis=0)
        if np.any(wall_only_init)
        else np.array([0.89, 0.88, 0.85])
    )

    # Exclude contact shadows under protruding 3D objects so furniture colors
    # don't bleed into the texture projection (while flush doors stay intact!)
    rng = np.random.default_rng(seed)
    rim_absorbed = 0
    if int(core_obj_mask.sum()) >= 20:
        low_core = pts[core_obj_mask & (dist_floor <= 0.35)]
        if len(low_core) >= 10:
            if len(low_core) > 25_000:
                low_core = low_core[rng.choice(len(low_core), 25_000, replace=False)]
            f_cand = np.flatnonzero(is_floor)
            if len(f_cand) > 0:
                d_xy, _ = cKDTree(low_core[:, :2]).query(pts[f_cand, :2], k=1, workers=-1)
                col_diff = np.linalg.norm(cols[f_cand] - base_floor_col[None, :], axis=1)
                hit_f = f_cand[(d_xy <= contact_rim_m) & ((dist_floor[f_cand] > 0.012) | (col_diff > 0.12))]
                is_floor[hit_f] = False
                rim_absorbed += int(len(hit_f))

        w_core_mask = core_obj_mask & (min_wall_dist <= 0.35)
        if int(w_core_mask.sum()) >= 10:
            for w_idx_c in range(len(wall_segs)):
                wc_sub = np.flatnonzero(w_core_mask & (nearest_wall_id == w_idx_c))
                w_cand = np.flatnonzero(is_wall & (~is_floor) & (~is_ceil) & (nearest_wall_id == w_idx_c))
                if len(wc_sub) < 5 or len(w_cand) == 0:
                    continue
                if len(wc_sub) > 15_000:
                    wc_sub = wc_sub[rng.choice(len(wc_sub), 15_000, replace=False)]
                core_sz = np.column_stack([wall_s_coord[wc_sub], pts[wc_sub, 2]])
                cand_sz = np.column_stack([wall_s_coord[w_cand], pts[w_cand, 2]])
                d_sz, _ = cKDTree(core_sz).query(cand_sz, k=1, workers=-1)
                col_diff_w = np.linalg.norm(cols[w_cand] - base_wall_col[None, :], axis=1)
                hit_w = w_cand[(d_sz <= contact_rim_m) & ((min_wall_dist[w_cand] > 0.012) | (col_diff_w > 0.12))]
                is_wall[hit_w] = False
                rim_absorbed += int(len(hit_w))

    # Recompute clean medians after shadow exclusion
    clean_floor_col = np.median(cols[is_floor], axis=0) if int(is_floor.sum()) >= 20 else base_floor_col
    clean_ceil_col = np.median(cols[is_ceil], axis=0) if int(is_ceil.sum()) >= 20 else base_ceil_col
    clean_wall_mask = is_wall & (~is_floor) & (~is_ceil)
    global_wall_col = np.median(cols[clean_wall_mask], axis=0) if int(clean_wall_mask.sum()) >= 20 else base_wall_col

    # 4. Generate watertight Parametric Room Shell grid + Texture Projection
    step = max(float(voxel_size), 0.012)
    shell_pts_list: List[np.ndarray] = []
    shell_cols_list: List[np.ndarray] = []
    shell_tris_list: List[np.ndarray] = []
    vert_offset = 0
    real_colored_total = 0

    # 4a. Floor & Ceiling watertight grids
    x_min, y_min = poly_ccw.min(axis=0)
    x_max, y_max = poly_ccw.max(axis=0)
    xs = np.arange(x_min, x_max + 0.5 * step, step, dtype=np.float64)
    ys = np.arange(y_min, y_max + 0.5 * step, step, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    cand_xy = np.column_stack([gx.ravel(), gy.ravel()])
    in_poly = _points_in_polygon_2d(cand_xy, poly_ccw)
    in_poly_2d = in_poly.reshape(gx.shape)
    in_xy = cand_xy[in_poly]

    if len(in_xy) > 0:
        floor_grid = np.column_stack([in_xy, np.full(len(in_xy), z_floor, dtype=np.float64)])
        f_cols, f_real = _project_surface_colors(
            in_xy,
            pts[is_floor, :2],
            cols[is_floor],
            clean_floor_col,
            max_real_dist=max(0.045, step * 3.0),
            rng=rng,
        )
        shell_pts_list.append(floor_grid)
        shell_cols_list.append(f_cols)
        if output_glb_path:
            shell_tris_list.append(_triangulate_mask_grid(in_poly_2d, vert_offset))
        vert_offset += len(floor_grid)
        real_colored_total += f_real

        ceil_grid = np.column_stack([in_xy, np.full(len(in_xy), z_ceil, dtype=np.float64)])
        c_cols, c_real = _project_surface_colors(
            in_xy,
            pts[is_ceil, :2],
            cols[is_ceil],
            clean_ceil_col,
            max_real_dist=max(0.05, step * 3.5),
            rng=rng,
        )
        shell_pts_list.append(ceil_grid)
        shell_cols_list.append(c_cols)
        if output_glb_path:
            shell_tris_list.append(_triangulate_mask_grid(in_poly_2d, vert_offset))
        vert_offset += len(ceil_grid)
        real_colored_total += c_real

    # 4b. Wall watertight grids (exact edges of Floorplan polygon)
    zs = np.arange(z_floor, z_ceil + 0.5 * step, step, dtype=np.float64)
    for w_idx, ws in enumerate(wall_segs):
        seg_len = ws["seg_len"]
        p1 = ws["p1"]
        t2d = ws["tangent_2d"]

        ss = np.arange(0.0, seg_len + 0.5 * step, step, dtype=np.float64)
        gs, gz = np.meshgrid(ss, zs)
        s_flat = gs.ravel()
        z_flat = gz.ravel()

        w_xy = p1[None, :] + s_flat[:, None] * t2d[None, :]
        w_grid = np.column_stack([w_xy, z_flat])
        w_sz = np.column_stack([s_flat, z_flat])

        wm = clean_wall_mask & (nearest_wall_id == w_idx)
        w_median = np.median(cols[wm], axis=0) if int(wm.sum()) >= 30 else global_wall_col
        obs_sz = np.column_stack([wall_s_coord[wm], pts[wm, 2]]) if np.any(wm) else np.empty((0, 2))
        obs_c = cols[wm] if np.any(wm) else np.empty((0, 3))

        w_cols, w_real = _project_surface_colors(
            w_sz,
            obs_sz,
            obs_c,
            w_median,
            max_real_dist=max(0.04, step * 2.5),
            rng=rng,
        )
        shell_pts_list.append(w_grid)
        shell_cols_list.append(w_cols)
        if output_glb_path:
            shell_tris_list.append(_triangulate_full_grid(gs.shape[0], gs.shape[1], vert_offset))
        vert_offset += len(w_grid)
        real_colored_total += w_real

    out_pts = np.vstack(shell_pts_list)
    out_cols = np.vstack(shell_cols_list)

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(out_pts)
    out_pcd.colors = o3d.utility.Vector3dVector(out_cols)
    o3d.io.write_point_cloud(target_path, out_pcd, write_ascii=False, compressed=False)

    glb_info = None
    if output_glb_path and shell_tris_list:
        from floorplan_generator.core.glb_exporter import write_glb

        out_tris = np.vstack([t for t in shell_tris_list if len(t) > 0])
        if len(out_tris) > 0:
            glb_info = write_glb(output_glb_path, out_pts, out_cols, out_tris)

    return {
        "applied": True,
        "mode": "parametric_room_shell_texture_projection",
        "z_floor_m": round(float(z_floor), 4),
        "z_ceil_m": round(float(z_ceil), 4),
        "grid_step_m": round(float(step), 4),
        "wall_segments": len(wall_segs),
        "contact_rim_absorbed": rim_absorbed,
        "real_colored_points": real_colored_total,
        "interpolated_points": int(len(out_pts) - real_colored_total),
        "total_points": int(len(out_pts)),
        "glb": glb_info,
    }


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Returns two orthonormal basis vectors (u, v) spanning the plane orthogonal to `normal`."""
    n = normal / (np.linalg.norm(normal) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(n, u)
    return u, v


def fill_enclosed_planar_holes_ply(
    ply_path: str,
    output_path: Optional[str] = None,
    max_planes: int = 5,
    plane_dist_thresh: float = 0.025,
    grid_size: float = 0.015,
    min_hole_area_m2: float = 0.005,
    max_hole_area_m2: float = 0.60,
    pillar_clearance_m: float = 0.06,
) -> Dict:
    """
    Fills ONLY strictly enclosed holes on dominant planar surfaces (e.g. glare holes
    on floors or walls) in a metric-aligned PLY file.

    - Uses `binary_fill_holes` so open doors and outer room boundaries are never filled.
    - Checks 3D clearance above/below the plane so pillars/fixtures near walls are never overwritten.
    """
    import cv2
    from scipy.ndimage import binary_fill_holes, label

    target_path = output_path or ply_path
    pcd = o3d.io.read_point_cloud(ply_path)
    all_pts = np.asarray(pcd.points)
    all_cols = np.asarray(pcd.colors)
    if len(all_pts) < 500:
        return {"applied": False, "reason": "too_few_points", "added_points": 0}

    has_colors = len(all_cols) == len(all_pts)
    if not has_colors:
        all_cols = np.full((len(all_pts), 3), 0.75, dtype=np.float64)

    remaining_pcd = o3d.geometry.PointCloud(pcd)
    added_pts_list: List[np.ndarray] = []
    added_cols_list: List[np.ndarray] = []

    min_cells = max(4, int(min_hole_area_m2 / (grid_size ** 2)))
    max_cells = int(max_hole_area_m2 / (grid_size ** 2))
    planes_checked = 0
    holes_filled = 0

    for _ in range(max_planes):
        if len(remaining_pcd.points) < 300:
            break

        try:
            plane_model, inliers = remaining_pcd.segment_plane(
                distance_threshold=plane_dist_thresh,
                ransac_n=3,
                num_iterations=800,
            )
        except Exception:
            break

        if len(inliers) < 300:
            break

        planes_checked += 1
        a, b, c, d = [float(v) for v in plane_model]
        norm_len = float(np.linalg.norm([a, b, c]))
        if norm_len < 1e-8:
            break
        normal = np.array([a, b, c], dtype=np.float64) / norm_len
        d_norm = d / norm_len

        plane_cloud = remaining_pcd.select_by_index(inliers)
        plane_pts = np.asarray(plane_cloud.points)
        plane_cols = np.asarray(plane_cloud.colors) if has_colors else np.full((len(plane_pts), 3), 0.75)
        remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)

        u_axis, v_axis = _plane_basis(normal)
        origin = plane_pts.mean(axis=0)
        rel = plane_pts - origin
        u_coords = rel @ u_axis
        v_coords = rel @ v_axis

        u_min, v_min = float(u_coords.min()), float(v_coords.min())
        iu = np.floor((u_coords - u_min) / grid_size).astype(np.int32)
        iv = np.floor((v_coords - v_min) / grid_size).astype(np.int32)

        grid_h, grid_w = int(iu.max()) + 1, int(iv.max()) + 1
        if grid_h < 5 or grid_w < 5 or grid_h * grid_w > 4_000_000:
            continue

        occ = np.zeros((grid_h, grid_w), dtype=bool)
        occ[iu, iv] = True

        kernel = np.ones((3, 3), dtype=np.uint8)
        occ_closed = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

        filled = binary_fill_holes(occ_closed)
        holes_mask = filled & (~occ_closed)
        if not np.any(holes_mask):
            continue

        rel_all = all_pts - origin
        signed_dist = rel_all @ normal
        obstacle_mask = np.abs(signed_dist) > pillar_clearance_m
        obs_pts = rel_all[obstacle_mask]
        obs_iu = np.floor(((obs_pts @ u_axis) - u_min) / grid_size).astype(np.int32)
        obs_iv = np.floor(((obs_pts @ v_axis) - v_min) / grid_size).astype(np.int32)
        valid_obs = (obs_iu >= 0) & (obs_iu < grid_h) & (obs_iv >= 0) & (obs_iv < grid_w)

        obs_grid = np.zeros((grid_h, grid_w), dtype=bool)
        obs_grid[obs_iu[valid_obs], obs_iv[valid_obs]] = True

        labeled, num_features = label(holes_mask)
        plane_tree = cKDTree(plane_pts)

        for comp_id in range(1, num_features + 1):
            comp_mask = labeled == comp_id
            area_cells = int(np.sum(comp_mask))
            if area_cells < min_cells or area_cells > max_cells:
                continue

            if float(np.mean(obs_grid[comp_mask])) > 0.20:
                continue

            fill_cells_mask = comp_mask & (~obs_grid)
            hu, hv = np.where(fill_cells_mask)
            if len(hu) == 0:
                continue

            u_vals = u_min + (hu + 0.5) * grid_size
            v_vals = v_min + (hv + 0.5) * grid_size
            pts_3d_new = origin + np.outer(u_vals, u_axis) + np.outer(v_vals, v_axis)
            dist_to_plane = pts_3d_new @ normal + d_norm
            pts_3d_new -= np.outer(dist_to_plane, normal)

            k_nn = min(5, len(plane_pts))
            _, nn_idx = plane_tree.query(pts_3d_new, k=k_nn)
            if k_nn == 1:
                cols_new = plane_cols[nn_idx]
            else:
                cols_new = np.median(plane_cols[nn_idx], axis=1)

            added_pts_list.append(pts_3d_new)
            added_cols_list.append(cols_new)
            holes_filled += 1

    if not added_pts_list:
        return {
            "applied": False,
            "planes_checked": planes_checked,
            "holes_filled": 0,
            "added_points": 0,
        }

    merged_pts = np.vstack([all_pts] + added_pts_list)
    merged_cols = np.vstack([all_cols] + added_cols_list)

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(merged_pts)
    out_pcd.colors = o3d.utility.Vector3dVector(np.clip(merged_cols, 0.0, 1.0))
    o3d.io.write_point_cloud(target_path, out_pcd, write_ascii=False, compressed=False)

    added_total = int(sum(len(p) for p in added_pts_list))
    return {
        "applied": True,
        "planes_checked": planes_checked,
        "holes_filled": holes_filled,
        "added_points": added_total,
        "total_points": int(len(merged_pts)),
    }
