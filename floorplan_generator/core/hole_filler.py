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
            # For CCW polygon, left-hand normal (-ty, tx) points inward
            inward[i] = np.array([-t[1], t[0]], dtype=np.float64)
    return poly, inward


def _fit_outer_wall_planes_3d(
    pts: np.ndarray,
    poly_2d: np.ndarray,
    z_floor: float,
    z_ceil: float,
) -> List[Dict]:
    """
    Refines each 2D outer wall edge of `poly_2d` into a true 3D vertical plane
    using Open3D RANSAC / outer-quantile anchoring so protruding wardrobes or
    shelves inside the room never pull the wall plane inward.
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
        n_in_2d = inward_2d[i]  # Points INTO the room
        n_3d = np.array([n_in_2d[0], n_in_2d[1], 0.0], dtype=np.float64)
        d_poly = -float(np.dot(n_in_2d, p1))

        rel = pts[:, :2] - p1
        s_coord = rel @ tangent_2d
        inward_dist = rel @ n_in_2d  # ~0 on outer wall, >0 inside room

        # Candidate wall points near this outer boundary edge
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
            # Anchor toward the outer side (25th percentile of inward_dist) so
            # protruding cabinets/shelves never shift the wall inward, while ignoring
            # stray points seen through open doors/windows behind the wall.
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
                    a, b, c, d_fit = [float(v) for v in plane_model]
                    # Project normal to horizontal XY so wall stays strictly vertical in Z-up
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

        # Project segment endpoints onto the fitted 3D RANSAC line so finite segment
        # clamping is 100% continuous with the infinite plane equation.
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
            "normal_3d": best_n,   # unit inward normal (nx, ny, 0)
            "d": best_d,           # dot(normal_3d, X) + d = inward signed distance from wall
        })

    return wall_planes


def segment_and_flatten_3d_room(
    ply_path: str,
    vertices_world_m: Optional[List[List[float]]] = None,
    output_ply_path: Optional[str] = None,
    voxel_size: float = 0.012,
    floor_thresh_m: float = 0.038,
    ceil_thresh_m: float = 0.055,
    wall_thresh_m: float = 0.045,
    contact_rim_m: float = 0.085,
    seed: int = 42,
) -> dict:
    """
    Pure 3D Geometric Multi-Plane RANSAC + DBSCAN Contact-Rim Segmentation & Flattening.
    Requires ZERO 2D neural models (no SegFormer / GroundingDINO / Diffusion).

    1. Fits 3D RANSAC Floor Plane, 3D RANSAC Ceiling Plane, and 3D RANSAC Outer Wall Planes.
    2. Classifies points within tight thresholds (~5.5-6.5cm) of the outer shell as
       structural (Floor, Ceiling, Walls, and flush/recessed Doors).
    3. Identifies all points protruding >6.5cm into the room interior as 3D objects
       (beds, wardrobes, fridges, tables, chairs, kitchen hoods, clothes, AC units),
       plus absorbs thin 5.5cm contact rims where furniture touches walls/floors.
    4. Orthogonally flattens every 3D object point onto the nearest true RANSAC
       shell plane and recolors it with that plane's real median RGB color.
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

    # 1. 3D RANSAC Floor & Ceiling Planes
    floor_band = pts[:, 2] <= (z_low_p + 0.22 * room_h)
    n_floor, d_floor_eq, _ = _fit_horizontal_ransac_plane(
        pts, floor_band, fallback_z=z_low_p, upward_normal=True, dist_thresh=0.025
    )
    dist_to_floor = pts @ n_floor + d_floor_eq  # ~0 on floor, >0 above floor

    ceil_band = pts[:, 2] >= (z_high_p - 0.18 * room_h)
    n_ceil, d_ceil_eq, _ = _fit_horizontal_ransac_plane(
        pts, ceil_band, fallback_z=z_high_p, upward_normal=False, dist_thresh=0.030
    )
    dist_to_ceil = pts @ n_ceil + d_ceil_eq  # ~0 on ceiling, >0 below ceiling

    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    z_floor_eff = -(n_floor[0] * cx + n_floor[1] * cy + d_floor_eq) / (n_floor[2] if abs(n_floor[2]) > 1e-6 else 1.0)
    z_ceil_eff = -(n_ceil[0] * cx + n_ceil[1] * cy + d_ceil_eq) / (n_ceil[2] if abs(n_ceil[2]) > 1e-6 else -1.0)

    # 2. 3D RANSAC Outer Wall Planes
    if vertices_world_m and len(vertices_world_m) >= 3:
        poly_2d = np.asarray(vertices_world_m, dtype=np.float64)
    else:
        x0, y0 = np.percentile(pts[:, :2], 2, axis=0)
        x1, y1 = np.percentile(pts[:, :2], 98, axis=0)
        poly_2d = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    wall_planes = _fit_outer_wall_planes_3d(pts, poly_2d, z_floor_eff, z_ceil_eff)
    if not wall_planes:
        return {"applied": False, "reason": "no_wall_planes_fitted"}

    # Compute distance & orthogonal projection of every 3D point onto each outer wall plane
    n_pts = len(pts)
    min_wall_dist = np.full(n_pts, np.inf, dtype=np.float64)
    proj_wall_xyz = pts.copy()
    nearest_wall_id = np.zeros(n_pts, dtype=np.int32)

    for w_idx, wp in enumerate(wall_planes):
        p1 = wp["p1"]
        t2d = wp["tangent_2d"]
        seg_len = wp["seg_len"]
        wn = wp["normal_3d"]
        wd = wp["d"]

        # Signed plane distance (0 on wall plane, >0 inside room, <0 slightly recessed e.g. doorframe)
        signed_plane = pts @ wn + wd
        # Clamp along segment length [0..seg_len] so finite walls in L-shaped rooms never slice across open passages
        s_along = (pts[:, :2] - p1) @ t2d
        s_clamped = np.clip(s_along, 0.0, seg_len)
        out_span = (s_along < 0.0) | (s_along > seg_len)

        plane_pt_xy = p1[None, :] + s_clamped[:, None] * t2d[None, :]

        cand_xyz = np.column_stack([
            plane_pt_xy[:, 0],
            plane_pt_xy[:, 1],
            np.clip(pts[:, 2], z_floor_eff, z_ceil_eff),
        ])
        d_seg = np.linalg.norm(pts[:, :2] - plane_pt_xy, axis=1)

        # Recessed doorframes (signed_plane in [-0.12, 0]) count as on-shell
        eff_dist = np.where((signed_plane >= -0.12) & (signed_plane < 0.0) & (~out_span), 0.0, d_seg)

        better = eff_dist < min_wall_dist
        if np.any(better):
            min_wall_dist[better] = eff_dist[better]
            proj_wall_xyz[better] = cand_xyz[better]
            nearest_wall_id[better] = w_idx

    # 3. Pure 3D Shell vs Interior Object Classification
    is_floor = np.abs(dist_to_floor) <= floor_thresh_m
    is_ceil = np.abs(dist_to_ceil) <= ceil_thresh_m
    is_wall = min_wall_dist <= wall_thresh_m

    is_shell = is_floor | is_ceil | is_wall
    core_obj_mask = ~is_shell

    # Estimate clean baseline shell colors BEFORE rim absorption so contact rims
    # with furniture color (e.g. brown wardrobe touching white wall at 2mm, or blue
    # bed/shoes touching grey floor at 2mm) can be cleanly absorbed & recolored.
    init_floor_mask = is_shell & is_floor
    base_floor_col = (
        np.median(cols[init_floor_mask], axis=0)
        if np.any(init_floor_mask)
        else np.array([0.76, 0.76, 0.76])
    )
    init_wall_mask = is_shell & is_wall & (~is_floor) & (~is_ceil)
    base_wall_col = (
        np.median(cols[init_wall_mask], axis=0)
        if np.any(init_wall_mask)
        else np.array([0.89, 0.88, 0.85])
    )

    # Absorb contact footprint where protruding 3D objects touch walls/floor/ceiling,
    # while leaving flat closed doors (which have NO protruding 3D body in front) 100% intact!
    core_pts = pts[core_obj_mask]
    rim_absorbed = 0
    if len(core_pts) >= 20:
        rng_sub = np.random.default_rng(seed)

        # (a) Floor contact shadow (2D XY footprint under low 3D objects)
        low_core = pts[core_obj_mask & (dist_to_floor <= 0.35)]
        if len(low_core) >= 10:
            if len(low_core) > 30_000:
                low_core = low_core[rng_sub.choice(len(low_core), 30_000, replace=False)]
            floor_cand = np.flatnonzero(is_shell & is_floor)
            if len(floor_cand) > 0:
                xy_tree = cKDTree(low_core[:, :2])
                d_xy, _ = xy_tree.query(pts[floor_cand, :2], k=1, workers=-1)
                col_diff_f = np.linalg.norm(cols[floor_cand] - base_floor_col[None, :], axis=1)
                hit_f = floor_cand[
                    (d_xy <= contact_rim_m)
                    & ((dist_to_floor[floor_cand] > 0.012) | (col_diff_f > 0.12))
                ]
                if len(hit_f) > 0:
                    is_shell[hit_f] = False
                    core_obj_mask[hit_f] = True
                    rim_absorbed += int(len(hit_f))

        # (b) Wall & Ceiling shadow footprint under wall-adjacent / ceiling-adjacent 3D objects
        wall_core_mask = core_obj_mask & (min_wall_dist <= 0.35)
        if int(wall_core_mask.sum()) >= 10:
            wall_core_proj = proj_wall_xyz[wall_core_mask]
            if len(wall_core_proj) > 35_000:
                wall_core_proj = wall_core_proj[rng_sub.choice(len(wall_core_proj), 35_000, replace=False)]
            w_cand = np.flatnonzero(is_shell & is_wall)
            if len(w_cand) > 0:
                w_tree = cKDTree(wall_core_proj)
                d_wproj, _ = w_tree.query(proj_wall_xyz[w_cand], k=1, workers=-1)
                col_diff_w = np.linalg.norm(cols[w_cand] - base_wall_col[None, :], axis=1)
                hit_w = w_cand[
                    (d_wproj <= contact_rim_m)
                    & ((min_wall_dist[w_cand] > 0.012) | (col_diff_w > 0.12))
                ]
                if len(hit_w) > 0:
                    is_shell[hit_w] = False
                    core_obj_mask[hit_w] = True
                    rim_absorbed += int(len(hit_w))

        ceil_core = pts[core_obj_mask & (dist_to_ceil <= 0.30)]
        if len(ceil_core) >= 10:
            if len(ceil_core) > 20_000:
                ceil_core = ceil_core[rng_sub.choice(len(ceil_core), 20_000, replace=False)]
            c_cand = np.flatnonzero(is_shell & is_ceil)
            if len(c_cand) > 0:
                c_tree = cKDTree(ceil_core[:, :2])
                d_cxy, _ = c_tree.query(pts[c_cand, :2], k=1, workers=-1)
                hit_c = c_cand[(d_cxy <= contact_rim_m) & (dist_to_ceil[c_cand] > 0.012)]
                if len(hit_c) > 0:
                    is_shell[hit_c] = False
                    core_obj_mask[hit_c] = True
                    rim_absorbed += int(len(hit_c))

    clean_pts = pts[is_shell]
    clean_cols = cols[is_shell]
    obj_pts = pts[core_obj_mask]

    if len(obj_pts) == 0 or len(clean_pts) < 50:
        return {
            "applied": True,
            "mode": "3d_ransac_shell_flatten",
            "flattened_points": 0,
            "total_points": len(pts),
        }

    # 4. Sample real architectural colors directly from clean 3D RANSAC shell inliers
    shell_floor_mask = is_floor[is_shell]
    floor_col = (
        np.median(clean_cols[shell_floor_mask], axis=0)
        if np.any(shell_floor_mask)
        else np.array([0.76, 0.76, 0.76])
    )

    shell_ceil_mask = is_ceil[is_shell]
    ceil_col = (
        np.median(clean_cols[shell_ceil_mask], axis=0)
        if np.any(shell_ceil_mask)
        else np.array([0.88, 0.88, 0.88])
    )

    shell_wall_only = is_wall[is_shell] & (~shell_floor_mask) & (~shell_ceil_mask)
    shell_wall_ids = nearest_wall_id[is_shell]
    global_wall_col = (
        np.median(clean_cols[shell_wall_only], axis=0)
        if np.any(shell_wall_only)
        else np.array([0.89, 0.88, 0.85])
    )

    wall_cols = np.zeros((len(wall_planes), 3), dtype=np.float64)
    for w_idx in range(len(wall_planes)):
        wm = shell_wall_only & (shell_wall_ids == w_idx)
        wall_cols[w_idx] = (
            np.median(clean_cols[wm], axis=0)
            if int(wm.sum()) >= 30
            else global_wall_col
        )

    # 5. Flatten every 3D object point onto the nearest RANSAC plane & recolor
    o_d_floor = np.maximum(0.0, dist_to_floor[core_obj_mask])
    o_d_ceil = np.maximum(0.0, dist_to_ceil[core_obj_mask])
    o_d_wall = min_wall_dist[core_obj_mask]
    o_proj_wall = proj_wall_xyz[core_obj_mask]
    o_wall_id = nearest_wall_id[core_obj_mask]

    to_floor = (o_d_floor <= o_d_wall) & (o_d_floor <= o_d_ceil)
    to_ceil = (~to_floor) & (o_d_ceil < o_d_wall)
    to_wall = (~to_floor) & (~to_ceil)

    flat_pts = obj_pts.copy()
    flat_cols = np.zeros((len(obj_pts), 3), dtype=np.float64)

    if np.any(to_floor):
        # Project orthogonally onto 3D RANSAC floor plane: p - (dot(n, p) + d) * n
        signed_f = obj_pts[to_floor] @ n_floor + d_floor_eq
        flat_pts[to_floor] = obj_pts[to_floor] - signed_f[:, None] * n_floor[None, :]
        flat_cols[to_floor] = floor_col

    if np.any(to_ceil):
        signed_c = obj_pts[to_ceil] @ n_ceil + d_ceil_eq
        flat_pts[to_ceil] = obj_pts[to_ceil] - signed_c[:, None] * n_ceil[None, :]
        flat_cols[to_ceil] = ceil_col

    if np.any(to_wall):
        flat_pts[to_wall] = o_proj_wall[to_wall]
        flat_cols[to_wall] = wall_cols[o_wall_id[to_wall]]

    rng = np.random.default_rng(seed)
    flat_cols = np.clip(
        flat_cols + rng.normal(0.0, 0.006, size=flat_cols.shape),
        0.0,
        1.0,
    )

    merged_pts = np.vstack([clean_pts, flat_pts])
    merged_cols = np.vstack([clean_cols, flat_cols])

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(merged_pts)
    out_pcd.colors = o3d.utility.Vector3dVector(merged_cols)
    if voxel_size > 0:
        out_pcd = out_pcd.voxel_down_sample(voxel_size)

    o3d.io.write_point_cloud(target_path, out_pcd, write_ascii=False, compressed=False)

    return {
        "applied": True,
        "mode": "3d_ransac_shell_flatten",
        "shell_points_kept": int(len(clean_pts)),
        "object_points_flattened": int(len(flat_pts)),
        "contact_rim_absorbed": rim_absorbed,
        "to_floor": int(to_floor.sum()),
        "to_wall": int(to_wall.sum()),
        "to_ceiling": int(to_ceil.sum()),
        "wall_planes_count": len(wall_planes),
        "total_points": int(len(out_pcd.points)),
    }
