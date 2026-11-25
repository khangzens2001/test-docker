"""Stateless fixture-completion and 3D interior obstacle extraction routines.

Implements Pillar 4 (Hollow-Perimeter Wall-Ring Rejection, Occlusion-Aware Z_2
Symmetry Plane Estimation, 1D Tank-Bowl Step Detection, and Unified Interior 3D
Obstacle Extraction with Dynamic Wall-Clearance & Physical 2-Part Toilet Gates).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon as ShapelyPolygon

VERTEX_DECIMALS = 3


def is_hollow_perimeter_wall_ring(
    cluster_xy: np.ndarray,
    room_poly: ShapelyPolygon | np.ndarray,
    *,
    l_ref: float | None = None,
) -> bool:
    """Return True if a 2D point cluster forms a hollow perimeter wall-ring shell
    rather than a compact interior fixture:

        Solidity_2D(C_j) = Area_occ(C_j) / Area(ConvexHull_2D(C_j)) < 0.30
        AND N_walls_touched(C_j) >= 3.

    All distances scale-equivariantly with L_char = sqrt(Area(room_poly)).
    """
    pts = np.asarray(cluster_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 6:
        return False
    pts2 = pts[:, :2]

    if isinstance(room_poly, ShapelyPolygon):
        poly = room_poly
    else:
        arr = np.asarray(room_poly, dtype=float)
        if arr.ndim != 2 or len(arr) < 3:
            return False
        poly = ShapelyPolygon(arr[:, :2])
    if poly.is_empty or poly.area <= 1e-6:
        return False

    a_room = float(poly.area)
    l_char = float(np.sqrt(a_room))
    l_scale = (
        float(l_ref)
        if (l_ref is not None and np.isfinite(l_ref) and float(l_ref) > 1e-4)
        else l_char
    )

    try:
        hull = ConvexHull(pts2)
        hull_area = float(hull.volume)  # In 2D, ConvexHull.volume is area
    except Exception:
        span = np.ptp(pts2, axis=0)
        hull_area = float(span[0] * span[1])
    if hull_area <= 1e-6:
        return False

    # Scale-equivariant 2D grid cell size for occupied area calculation
    cell_size = max(0.025 * l_scale, 1e-4)
    gx = np.floor(pts2[:, 0] / cell_size).astype(np.int64)
    gy = np.floor(pts2[:, 1] / cell_size).astype(np.int64)
    unique_cells = len(np.unique(np.column_stack([gx, gy]), axis=0))
    area_occ = min(float(unique_cells) * (cell_size ** 2), hull_area)
    solidity_2d = area_occ / hull_area

    ext_coords = np.asarray(poly.exterior.coords, dtype=float)[:, :2]
    wall_touch_tol = min(0.06 * l_char, 0.08 * l_scale)
    walls_touched = 0
    for k in range(len(ext_coords) - 1):
        sa = ext_coords[k]
        sb = ext_coords[k + 1]
        seg = sb - sa
        seg_len = float(np.hypot(seg[0], seg[1]))
        if seg_len <= 1e-5:
            continue
        t_hat = seg / seg_len
        rel = pts2 - sa[None, :]
        s_proj = np.clip(rel @ t_hat, 0.0, seg_len)
        proj = sa[None, :] + s_proj[:, None] * t_hat[None, :]
        dists = np.hypot(pts2[:, 0] - proj[:, 0], pts2[:, 1] - proj[:, 1])
        if int(np.count_nonzero(dists <= wall_touch_tol)) >= max(3, int(0.04 * len(pts2))):
            walls_touched += 1

    return bool(solidity_2d < 0.30 and walls_touched >= 3)


def _host_wall_local_axes(
    wall_point: np.ndarray,
    wall_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed local axes (t_parallel, n_inward, z_up) anchored on the host wall."""
    wp = np.asarray(wall_point, dtype=float).ravel()
    wp3 = np.array([wp[0], wp[1], wp[2] if len(wp) >= 3 else 0.0], dtype=float)
    wn = np.asarray(wall_normal, dtype=float).ravel()
    wn_xy = np.array([wn[0], wn[1], 0.0], dtype=float)
    n_norm = float(np.linalg.norm(wn_xy))
    if n_norm <= 1e-8:
        n_inward = np.array([0.0, 1.0, 0.0], dtype=float)
    else:
        n_inward = wn_xy / n_norm
    t_parallel = np.array([n_inward[1], -n_inward[0], 0.0], dtype=float)
    return wp3, t_parallel, n_inward


def estimate_occlusion_aware_z2_symmetry_plane(
    cluster_pts: np.ndarray,
    wall_point: np.ndarray,
    wall_normal: np.ndarray,
    carved_free_voxels: np.ndarray | dict | None = None,
    perp_wall_plane: dict | tuple | list | None = None,
    *,
    voxel_grid_carved: np.ndarray | dict | None = None,
) -> dict:
    """Estimate the bilateral Z_2 reflection symmetry plane Pi_sym orthogonal to the host wall
    under single-side camera occlusion.

    1. Projects top-rim points (z >= Quantile_0.75(z)) onto the 1D axis u parallel to the host wall,
       deduplicates on a 1cm voxel grid so initialization is invariant to view-angle sampling density,
       and sets u_init = 0.5 * (Quantile_0.03(u_vox) + Quantile_0.97(u_vox)).
    2. Optimizes u_sym in [u_init - 0.12*s_scale, u_init + 0.12*s_scale] minimizing:
         E_sym(u_sym) = sum rho_Huber(min_q ||R(p) - q||_2)
                      + lambda_free * sum 1(R(p) in V_free_carved)
                      + lambda_wall * sum max(0, -(n_perp . R(p) + d_perp))^2
    3. Reflects observed points across u_sym*, discarding any reflected point falling inside
       V_free_carved or behind a perpendicular wall, and returns the completed point cloud.
    """
    pts = np.asarray(cluster_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        return {
            "plane_normal": np.array([1.0, 0.0, 0.0], dtype=float),
            "plane_offset_s": 0.0,
            "completed_points": pts.copy() if pts.ndim == 2 else np.zeros((0, 3), dtype=float),
        }
    pts3 = pts[:, :3]
    wp3, t_parallel, n_inward = _host_wall_local_axes(wall_point, wall_normal)

    rel = pts3 - wp3[None, :]
    u = rel @ t_parallel
    v = rel @ n_inward
    z = pts3[:, 2]

    # Scale factor from fixture depth/height so s in {0.35, 1.0, 4.0} remains equivariant
    span_v = max(float(np.ptp(v)), 1e-3)
    span_z = max(float(np.ptp(z)), 1e-3)
    s_scale = max(span_v / 0.65, span_z / 0.70, 0.1)

    z_q75 = float(np.quantile(z, 0.75))
    rim_mask = z >= z_q75
    if int(np.count_nonzero(rim_mask)) < 4:
        rim_mask = np.ones(len(pts3), dtype=bool)

    rim_u = u[rim_mask]
    rim_v = v[rim_mask]
    rim_z = z[rim_mask]
    vox_step = max(0.01 * s_scale, 1e-4)
    vox_keys = np.column_stack([
        np.floor(rim_u / vox_step).astype(np.int64),
        np.floor(rim_v / vox_step).astype(np.int64),
        np.floor(rim_z / vox_step).astype(np.int64),
    ])
    _, uniq_idx = np.unique(vox_keys, axis=0, return_index=True)
    u_vox = rim_u[uniq_idx]
    if len(u_vox) >= 2:
        u_init = 0.5 * (float(np.quantile(u_vox, 0.03)) + float(np.quantile(u_vox, 0.97)))
    else:
        u_init = float(np.median(u))

    # Subsample up to 320 points for fast 1D grid + golden-section refinement
    if len(pts3) > 320:
        step_sub = max(1, len(pts3) // 320)
        u_eval = u[::step_sub]
        v_eval = v[::step_sub]
        z_eval = z[::step_sub]
    else:
        u_eval = u
        v_eval = v
        z_eval = z

    tree_obs = cKDTree(np.column_stack([u_eval, v_eval, z_eval]))
    huber_delta = 0.02 * s_scale
    lambda_free = 5.0 * (s_scale ** 2)
    lambda_wall = 50.0

    # Parse optional perpendicular wall planes into (n_3d, d_scalar) list
    perp_planes: list[tuple[np.ndarray, float]] = []
    if perp_wall_plane is not None:
        raw_list = perp_wall_plane if isinstance(perp_wall_plane, list) else [perp_wall_plane]
        for item in raw_list:
            if isinstance(item, dict):
                if "normal" in item and "d" in item:
                    n_p = np.asarray(item["normal"], dtype=float).ravel()[:3]
                    d_p = float(item["d"])
                    perp_planes.append((n_p, d_p))
                elif "point" in item and "normal" in item:
                    n_p = np.asarray(item["normal"], dtype=float).ravel()[:3]
                    p_p = np.asarray(item["point"], dtype=float).ravel()[:3]
                    perp_planes.append((n_p, -float(np.dot(n_p, p_p))))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                n_p = np.asarray(item[0], dtype=float).ravel()[:3]
                if np.ndim(item[1]) == 0:
                    d_p = float(item[1])
                else:
                    p_p = np.asarray(item[1], dtype=float).ravel()[:3]
                    d_p = -float(np.dot(n_p, p_p))
                perp_planes.append((n_p, d_p))

    # Parse optional carved free-space representation
    if voxel_grid_carved is None:
        voxel_grid_carved = carved_free_voxels
    free_tree = None
    free_radius = 0.03 * s_scale
    free_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    if voxel_grid_carved is not None:
        if isinstance(voxel_grid_carved, dict):
            if "points" in voxel_grid_carved and len(voxel_grid_carved["points"]) > 0:
                free_pts = np.asarray(voxel_grid_carved["points"], dtype=float)[:, :3]
                free_tree = cKDTree(free_pts)
                free_radius = float(voxel_grid_carved.get("voxel_size", 0.03 * s_scale))
            if "bbox_min" in voxel_grid_carved and "bbox_max" in voxel_grid_carved:
                free_boxes.append((
                    np.asarray(voxel_grid_carved["bbox_min"], dtype=float).ravel()[:3],
                    np.asarray(voxel_grid_carved["bbox_max"], dtype=float).ravel()[:3],
                ))
        elif isinstance(voxel_grid_carved, np.ndarray) and voxel_grid_carved.ndim == 2 and voxel_grid_carved.shape[1] >= 3 and len(voxel_grid_carved) > 0:
            free_tree = cKDTree(np.asarray(voxel_grid_carved[:, :3], dtype=float))

    def _in_carved_free_space(pts_cand: np.ndarray) -> np.ndarray:
        in_free = np.zeros(len(pts_cand), dtype=bool)
        if free_tree is not None:
            d_f, _ = free_tree.query(pts_cand, k=1)
            in_free |= d_f <= free_radius
        for bmin, bmax in free_boxes:
            in_free |= np.all((pts_cand >= bmin[None, :]) & (pts_cand <= bmax[None, :]), axis=1)
        return in_free

    def _behind_perp_wall(pts_cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        viol_mask = np.zeros(len(pts_cand), dtype=bool)
        pen_sq = np.zeros(len(pts_cand), dtype=float)
        for n_p, d_p in perp_planes:
            signed_d = pts_cand @ n_p + d_p
            pen = np.maximum(0.0, -signed_d)
            viol_mask |= signed_d < -1e-4
            pen_sq += pen ** 2
        return viol_mask, pen_sq

    def _eval_energy(u_cand: float) -> float:
        u_ref = 2.0 * u_cand - u_eval
        uvz_ref = np.column_stack([u_ref, v_eval, z_eval])
        dists, _ = tree_obs.query(uvz_ref, k=1)
        # One-sided Huber chamfer on upper rim or close mutual support
        abs_d = np.abs(dists)
        huber = np.where(
            abs_d <= huber_delta,
            0.5 * (abs_d ** 2),
            huber_delta * (abs_d - 0.5 * huber_delta),
        )
        # Weight rim points higher so single-sided bowl occlusion does not bias u_sym
        rim_eval = z_eval >= z_q75
        weights = np.where(rim_eval, 1.0, 0.15)
        e_chamfer = float(np.sum(weights * huber))

        pts_ref_3d = (
            wp3[None, :]
            + u_ref[:, None] * t_parallel[None, :]
            + v_eval[:, None] * n_inward[None, :]
            + np.column_stack([np.zeros_like(z_eval), np.zeros_like(z_eval), z_eval])
        )
        in_free = _in_carved_free_space(pts_ref_3d)
        _, wall_pen_sq = _behind_perp_wall(pts_ref_3d)
        # Subtle quadratic tie-breaker toward u_init when chamfer energy is flat
        reg_init = 0.05 * ((u_cand - u_init) ** 2)
        return (
            e_chamfer
            + lambda_free * float(np.count_nonzero(in_free))
            + lambda_wall * float(np.sum(wall_pen_sq))
            + reg_init
        )

    half_win = 0.12 * s_scale
    cands = np.linspace(u_init - half_win, u_init + half_win, 49)
    energies = np.array([_eval_energy(float(c)) for c in cands], dtype=float)
    best_idx = int(np.argmin(energies))
    u_best = float(cands[best_idx])

    # Local fine search around u_best
    step_c = (2.0 * half_win) / 48.0
    fine_cands = np.linspace(max(u_init - half_win, u_best - step_c), min(u_init + half_win, u_best + step_c), 17)
    fine_energies = np.array([_eval_energy(float(c)) for c in fine_cands], dtype=float)
    u_sym_opt = float(fine_cands[int(np.argmin(fine_energies))])

    # Reflect all observed points across u_sym_opt
    u_ref_all = 2.0 * u_sym_opt - u
    pts_ref_all = (
        wp3[None, :]
        + u_ref_all[:, None] * t_parallel[None, :]
        + v[:, None] * n_inward[None, :]
        + np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    )
    bad_free = _in_carved_free_space(pts_ref_all)
    bad_wall, _ = _behind_perp_wall(pts_ref_all)
    keep_ref = ~(bad_free | bad_wall)
    valid_ref = pts_ref_all[keep_ref]

    if len(valid_ref) > 0:
        tree_full = cKDTree(pts3)
        d_exist, _ = tree_full.query(valid_ref, k=1)
        novel_ref = valid_ref[d_exist > (0.005 * s_scale)]
        completed = np.vstack([pts3, novel_ref]) if len(novel_ref) > 0 else pts3.copy()
    else:
        completed = pts3.copy()

    return {
        "plane_normal": t_parallel.copy(),
        "plane_offset_s": float(u_sym_opt),
        "u_init": float(u_init),
        "completed_points": completed,
    }


def detect_fixture_tank_bowl_step_1d(
    completed_pts: np.ndarray,
    wall_point: np.ndarray,
    wall_normal: np.ndarray,
    u_sym: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Detect the tank-to-bowl step discontinuity along the wall-perpendicular axis v
    and extract the 6-parameter 2-part fixture cage:

        Theta_fix = (h_tank, d_tank, w_tank, l_bowl, w_bowl, h_bowl)

    using d_tank = argmin_{v in [0.15 D_j, 0.55 D_j]} d z_top(v) / dv.
    """
    pts = np.asarray(completed_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        return (0.76, 0.20, 0.38, 0.45, 0.36, 0.41)

    pts3 = pts[:, :3]
    wp3, t_parallel, n_inward = _host_wall_local_axes(wall_point, wall_normal)
    rel = pts3 - wp3[None, :]
    u = rel @ t_parallel
    v = rel @ n_inward
    z = pts3[:, 2]

    # Ensure v >= 0 is measured from the host wall surface
    v_min = max(0.0, float(np.quantile(v, 0.01)))
    v_pos = np.maximum(0.0, v - v_min)
    d_j = float(np.quantile(v_pos, 0.99))
    if d_j <= 1e-4:
        d_j = max(float(np.ptp(v)), 0.50)

    n_bins = 40
    v_grid = np.linspace(0.0, d_j, n_bins)
    win_half = max(0.045 * d_j, 1e-4)
    z_top = np.zeros(n_bins, dtype=float)
    for idx, vc in enumerate(v_grid):
        in_win = np.abs(v_pos - vc) <= win_half
        if int(np.count_nonzero(in_win)) >= 3:
            z_top[idx] = float(np.quantile(z[in_win], 0.95))
        elif idx > 0:
            z_top[idx] = z_top[idx - 1]
        else:
            z_top[idx] = float(np.quantile(z, 0.95))

    # Smooth 1D profile slightly before taking first derivative dz_top(v)/dv
    kernel_smooth = np.array([0.25, 0.50, 0.25], dtype=float)
    z_smooth = np.pad(z_top, (1, 1), mode="edge")
    z_smooth = np.convolve(z_smooth, kernel_smooth, mode="valid")
    dz_dv = np.gradient(z_smooth, v_grid)

    search_mask = (v_grid >= 0.15 * d_j) & (v_grid <= 0.55 * d_j)
    if np.any(search_mask):
        cand_indices = np.flatnonzero(search_mask)
        best_i = int(cand_indices[int(np.argmin(dz_dv[cand_indices]))])
        d_tank = float(v_grid[best_i])
    else:
        d_tank = 0.30 * d_j

    l_bowl = max(float(d_j - d_tank), 1e-3)

    if u_sym is None:
        sym_info = estimate_occlusion_aware_z2_symmetry_plane(pts3, wall_point, wall_normal)
        u_sym_val = float(sym_info["plane_offset_s"])
    else:
        u_sym_val = float(u_sym)

    tank_mask = v_pos <= d_tank
    bowl_mask = v_pos > d_tank
    if int(np.count_nonzero(tank_mask)) < 3:
        tank_mask = v_pos <= np.median(v_pos)
    if int(np.count_nonzero(bowl_mask)) < 3:
        bowl_mask = ~tank_mask

    h_tank = float(np.quantile(z[tank_mask], 0.96))
    h_bowl = float(np.quantile(z[bowl_mask], 0.96))

    def _symmetric_width(u_sub: np.ndarray) -> float:
        if len(u_sub) == 0:
            return 0.36
        pos_dev = u_sub - u_sym_val
        neg_dev = u_sym_val - u_sub
        half_pos = float(np.quantile(pos_dev, 0.97)) if len(pos_dev) > 0 else 0.0
        half_neg = float(np.quantile(neg_dev, 0.97)) if len(neg_dev) > 0 else 0.0
        half_abs = float(np.quantile(np.abs(u_sub - u_sym_val), 0.97))
        return max(2.0 * max(half_pos, half_neg, half_abs), 1e-3)

    w_tank = _symmetric_width(u[tank_mask])
    w_bowl = _symmetric_width(u[bowl_mask])

    return (
        float(h_tank),
        float(d_tank),
        float(w_tank),
        float(l_bowl),
        float(w_bowl),
        float(h_bowl),
    )


def _sever_occupancy_necks_2d(occ: np.ndarray) -> np.ndarray:
    """Sever thin wall-skirt bridges connected to thicker interior fixture cores
    using 2D morphological opening and Euclidean distance-transform neck severing."""
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    if num_lbl <= 1:
        return occ

    out_occ = np.zeros_like(occ)
    for lbl in range(1, num_lbl):
        comp_mask = lbl_map == lbl
        w_cells = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h_cells = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if max(w_cells, h_cells) < 10:
            out_occ[comp_mask] = 255
            continue

        edt = ndimage.distance_transform_edt(comp_mask)
        max_edt = float(np.max(edt))
        if max_edt < 2.2:
            out_occ[comp_mask] = 255
            continue

        neck_thresh = max(1.15, 0.38 * max_edt)
        core_seeds = edt > neck_thresh
        if int(np.count_nonzero(core_seeds)) < 4:
            out_occ[comp_mask] = 255
            continue

        dil_iters = max(1, int(np.ceil(neck_thresh)))
        struct3 = np.ones((3, 3), dtype=bool)
        reconstructed = ndimage.binary_dilation(core_seeds, structure=struct3, iterations=dil_iters) & comp_mask
        if int(np.count_nonzero(reconstructed)) >= 4:
            out_occ[reconstructed] = 255
        else:
            out_occ[comp_mask] = 255

    return out_occ


def _split_merged_wall_fixture_cluster(
    comp_xy: np.ndarray,
    comp_z: np.ndarray,
    comp_d_perp: np.ndarray,
    u_comp: np.ndarray,
    v_comp: np.ndarray,
    l_char: float,
    protrusion_perp: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split adjacent fixtures merged along the same wall at a 1D density/protrusion valley."""
    if len(comp_xy) < 80:
        return [(comp_xy, comp_z, comp_d_perp)]
    u_lo = float(np.percentile(u_comp, 2))
    u_hi = float(np.percentile(u_comp, 98))
    span_u = u_hi - u_lo
    if span_u < 0.38 * l_char or span_u < 1.35 * max(protrusion_perp, 1e-4):
        return [(comp_xy, comp_z, comp_d_perp)]

    n_bins = 12
    edges = np.linspace(u_lo, u_hi, n_bins + 1)
    scores = np.zeros(n_bins, dtype=float)
    for b in range(n_bins):
        in_b = (u_comp >= edges[b]) & (u_comp <= edges[b + 1] if b == n_bins - 1 else u_comp < edges[b + 1])
        cnt = int(np.count_nonzero(in_b))
        if cnt > 0:
            v_p90 = float(np.percentile(v_comp[in_b], 90))
            scores[b] = float(cnt) * max(v_p90, 0.02 * l_char)

    b_lo, b_hi = 3, 9  # [25%, 75%] of [u_lo, u_hi]
    b_min = b_lo + int(np.argmin(scores[b_lo:b_hi]))
    left_peak = float(np.max(scores[:b_min])) if b_min > 0 else 0.0
    right_peak = float(np.max(scores[b_min + 1 :])) if b_min + 1 < n_bins else 0.0
    valley_ok = min(left_peak, right_peak) > 0.0 and (
        scores[b_min] <= 0.55 * min(left_peak, right_peak) or span_u >= 0.56 * l_char
    )
    if not valley_ok:
        return [(comp_xy, comp_z, comp_d_perp)]

    if span_u >= 0.56 * l_char and scores[b_min] > 0.55 * min(left_peak, right_peak):
        b_lo_w, b_hi_w = 4, 8
        b_min = b_lo_w + int(np.argmin(scores[b_lo_w:b_hi_w]))

    u_split = 0.5 * float(edges[b_min] + edges[b_min + 1])
    left_m = u_comp <= u_split
    right_m = u_comp > u_split
    if int(np.count_nonzero(left_m)) < 30 or int(np.count_nonzero(right_m)) < 30:
        return [(comp_xy, comp_z, comp_d_perp)]
    span_l = float(np.percentile(u_comp[left_m], 98) - np.percentile(u_comp[left_m], 2))
    span_r = float(np.percentile(u_comp[right_m], 98) - np.percentile(u_comp[right_m], 2))
    if span_l < 0.14 * l_char or span_r < 0.14 * l_char:
        return [(comp_xy, comp_z, comp_d_perp)]
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for sub_m in (left_m, right_m):
        sub_xy, sub_z, sub_d = comp_xy[sub_m], comp_z[sub_m], comp_d_perp[sub_m]
        sub_u = u_comp[sub_m]
        sub_v = v_comp[sub_m]
        sub_span = float(np.percentile(sub_u, 98) - np.percentile(sub_u, 2))
        sub_prot = float(np.percentile(sub_v, 98))
        if sub_span >= 0.62 * l_char and sub_span >= 1.35 * max(sub_prot, 1e-4) and len(sub_xy) >= 120:
            parts.extend(
                _split_merged_wall_fixture_cluster(
                    sub_xy, sub_z, sub_d, sub_u, sub_v, l_char, sub_prot
                )
            )
        else:
            parts.append((sub_xy, sub_z, sub_d))
    return parts


def _is_tall_wall_flare_component(
    z_vals: np.ndarray,
    height_val: float,
    l_char: float,
    core_gh_ratio: float,
    core_dp_q98: float,
    core_z_p95: float,
) -> bool:
    """Distinguish a tall wall-flare residual strip from a compact interior fixture."""
    return float(np.percentile(z_vals, 95)) >= 0.44 * height_val and (
        core_gh_ratio >= 0.005
        or core_dp_q98 < 0.11 * l_char
        or core_z_p95 >= 0.46 * height_val
    )


def extract_interior_3d_obstacles(
    pts_leveled: np.ndarray,
    vertices: dict,
    walls: list,
    frame: dict | None,
    height_m: float,
    keepouts_canon: list[dict] | None = None,
    foreground_fixture_pts: np.ndarray | None = None,
    wall_sigma_m: float | None = None,
    ray_bundle: object | None = None,
) -> list[dict]:
    """Unified interior 3D fixture/obstacle extraction (toilets, sinks, cabinets, furniture)
    inside the room boundary polygon.

    1. Filters directly to points strictly inside room_poly (without aborting when exterior
       corridor clutter causes < 60% of raw points to lie in the bounding box) using dynamic
       wall-boundary clearance max(2.5 * sigma_wall_hat, 0.04 * L_char).
    2. Severs wall-skirt bridges via 2D morphological opening, distance-transform neck severing,
       and host-wall deep-core lateral tail trimming.
    3. Rejects elongated wall-hugging strips whose span along the host wall exceeds
       0.68 * L_host_wall while protruding < 0.28 * L_char from the wall.
    4. Only attaches a 2-part toilet parametric_cage (tank + bowl) when the cluster satisfies
       the physical step-height and bowl-width invariants:
           h_tank - h_bowl >= max(0.12 * h_tank, 3.0 * sigma_z_hat)
           and w_bowl <= min(0.55 * max_span, 0.48 * L_char).
    """
    if pts_leveled is None or len(pts_leveled) < 30 or not vertices or len(vertices) < 3:
        return []
    pts_arr = np.asarray(pts_leveled, dtype=float)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 3:
        return []
    if foreground_fixture_pts is not None:
        fg_arr = np.asarray(foreground_fixture_pts, dtype=float)
        if fg_arr.ndim == 2 and fg_arr.shape[1] >= 3 and len(fg_arr) > 0:
            pts_arr = np.vstack([pts_arr[:, :3], fg_arr[:, :3]])

    poly_coords = []
    for i in range(len(vertices)):
        key = f"v{i}"
        if key in vertices:
            poly_coords.append(vertices[key])
    if len(poly_coords) < 3:
        poly_coords = list(vertices.values())
    if len(poly_coords) < 3:
        return []

    try:
        room_poly = ShapelyPolygon(poly_coords)
        if not room_poly.is_valid:
            room_poly = room_poly.buffer(0)
        if room_poly.is_empty or room_poly.area <= 1e-4:
            return []
        a_room = max(float(room_poly.area), 1e-4)
        l_char = float(np.sqrt(a_room))
        height_val = max(float(height_m), 1e-3)
        l_erg = max(min(l_char, 0.78 * height_val), 1e-3)
        a_erg = l_erg * l_erg
        minx_r, miny_r, maxx_r, maxy_r = room_poly.bounds
        span_x_r = max(maxx_r - minx_r, 1e-4)
        span_y_r = max(maxy_r - miny_r, 1e-4)
        max_span = max(span_x_r, span_y_r)
        wall_buf = max(1e-4, 0.018 * l_erg)
        inset_poly = room_poly.buffer(-wall_buf)
        if inset_poly.is_empty:
            inset_poly = room_poly.buffer(-0.010 * min(span_x_r, span_y_r))
        if inset_poly.is_empty:
            return []
    except Exception:
        return []

    xy = pts_arr[:, :2].copy()
    z = pts_arr[:, 2].copy()
    frame_rot_2x2: np.ndarray | None = None
    frame_trans_xy: np.ndarray | None = None
    if frame is not None:
        try:
            rot = np.asarray(frame.get("rotation_2x2"), dtype=float)
            trans = np.asarray(frame.get("translation_xy"), dtype=float).reshape(2)
            if rot.shape == (2, 2) and np.all(np.isfinite(rot)) and np.all(np.isfinite(trans)):
                xy = (rot @ xy.T).T + trans
                frame_rot_2x2 = rot
                frame_trans_xy = trans
        except (TypeError, ValueError):
            pass

    z_min = 0.035 * height_val
    z_low_max = 0.52 * height_val
    z_high_min = 0.58 * height_val
    z_high_max = 0.92 * height_val

    minx, miny, maxx, maxy = room_poly.bounds
    res = max(0.025 * l_erg, 1e-4)
    nx = int(np.ceil((maxx - minx) / res)) + 2
    ny = int(np.ceil((maxy - miny) / res)) + 2
    if nx <= 2 or ny <= 2 or nx > 2400 or ny > 2400:
        return []

    # Keep leveled/framed full point cloud for upper wall-ramp verification before polygon filtering
    full_xy = xy
    full_z = z

    # Filter directly to points strictly inside room_poly (never abort when exterior corridor rays exist)
    in_box_mask = (
        (xy[:, 0] >= minx)
        & (xy[:, 0] <= maxx)
        & (xy[:, 1] >= miny)
        & (xy[:, 1] <= maxy)
    )
    if not np.any(in_box_mask):
        return []
    xy = xy[in_box_mask]
    z = z[in_box_mask]

    in_poly_mask = np.asarray(contains_xy(room_poly, xy[:, 0], xy[:, 1]), dtype=bool)
    if int(np.count_nonzero(in_poly_mask)) < 25:
        return []
    xy = xy[in_poly_mask]
    z = z[in_poly_mask]

    ext_coords = list(room_poly.exterior.coords)
    poly_segs = [
        (np.asarray(ext_coords[k], dtype=float)[:2], np.asarray(ext_coords[k + 1], dtype=float)[:2])
        for k in range(len(ext_coords) - 1)
    ]

    # Compute exact perpendicular distance to nearest room wall segment
    d_perp_all = np.full(len(xy), float("inf"), dtype=float)
    for sa, sb in poly_segs:
        seg = sb - sa
        seg_len = float(np.hypot(seg[0], seg[1]))
        if seg_len <= 1e-5:
            continue
        t_hat = seg / seg_len
        rel_seg = xy - sa[None, :]
        s_proj = np.clip(rel_seg @ t_hat, 0.0, seg_len)
        proj = sa[None, :] + s_proj[:, None] * t_hat[None, :]
        d_seg = np.hypot(xy[:, 0] - proj[:, 0], xy[:, 1] - proj[:, 1])
        d_perp_all = np.minimum(d_perp_all, d_seg)

    # Estimate wall boundary noise sigma_wall_hat and dynamic wall clearance
    if wall_sigma_m is not None and np.isfinite(wall_sigma_m) and float(wall_sigma_m) > 0.0:
        sigma_wall_hat = float(wall_sigma_m)
    else:
        near_wall_band = (d_perp_all > 0.0) & (d_perp_all <= 0.035 * l_erg)
        if int(np.count_nonzero(near_wall_band)) >= 20:
            nw_d = d_perp_all[near_wall_band]
            sigma_wall_hat = float(
                np.clip(1.4826 * np.median(np.abs(nw_d - np.median(nw_d))), 0.004 * l_erg, 0.016 * l_erg)
            )
        else:
            sigma_wall_hat = 0.010 * l_erg

    delta_clear = max(2.5 * sigma_wall_hat, 0.04 * l_erg)

    # Core interior occupancy uses points strictly inside room_poly with dynamic wall clearance delta_clear
    core_low_mask = (d_perp_all >= delta_clear) & (z >= z_min) & (z <= z_low_max)
    # Full interior lower band (beyond 0.004 * l_erg wall inset) for back-of-fixture recovery on surviving cores
    all_low_mask = (d_perp_all >= 0.004 * l_erg) & (z >= z_min) & (z <= z_low_max)
    high_mask = (d_perp_all >= 0.018 * l_erg) & (z >= z_high_min) & (z <= z_high_max)

    if int(np.count_nonzero(core_low_mask)) < 20:
        if int(np.count_nonzero(all_low_mask)) < 25:
            return []
        core_low_mask = (d_perp_all >= 0.018 * l_erg) & (z >= z_min) & (z <= z_low_max)
        if int(np.count_nonzero(core_low_mask)) < 20:
            return []

    low_xy = xy[core_low_mask]
    low_z = z[core_low_mask]
    low_d_perp = d_perp_all[core_low_mask]

    all_low_xy = xy[all_low_mask]
    all_low_z = z[all_low_mask]
    all_low_d_perp = d_perp_all[all_low_mask]

    gx_low = np.clip(((low_xy[:, 0] - minx) / res).astype(np.int32), 0, nx - 1)
    gy_low = np.clip(((low_xy[:, 1] - miny) / res).astype(np.int32), 0, ny - 1)
    grid_low = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(grid_low, (gy_low, gx_low), 1)

    grid_high = np.zeros((ny, nx), dtype=np.int32)
    if np.any(high_mask):
        high_xy = xy[high_mask]
        gx_hi = np.clip(((high_xy[:, 0] - minx) / res).astype(np.int32), 0, nx - 1)
        gy_hi = np.clip(((high_xy[:, 1] - miny) / res).astype(np.int32), 0, ny - 1)
        np.add.at(grid_high, (gy_hi, gx_hi), 1)

    # Interior cells where lower fixture band is dense and upper band is open (not a full-height wall)
    occ = ((grid_low >= 3) & (grid_high <= np.maximum(1, grid_low // 4))).astype(np.uint8) * 255

    # Mask to cells strictly inside the inset room polygon
    poly_mask = np.zeros((ny, nx), dtype=np.uint8)
    polys = [inset_poly] if inset_poly.geom_type == "Polygon" else list(getattr(inset_poly, "geoms", []))
    for p in polys:
        ext = np.asarray(p.exterior.coords, dtype=float)
        if len(ext) >= 3:
            px = np.round((ext[:, 0] - minx) / res).astype(np.int32)
            py = np.round((ext[:, 1] - miny) / res).astype(np.int32)
            cv2.fillPoly(poly_mask, [np.column_stack([px, py])], 255)
    occ = cv2.bitwise_and(occ, poly_mask)

    kernel = np.ones((3, 3), dtype=np.uint8)
    occ_closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, kernel)
    occ_opened = cv2.morphologyEx(occ_closed, cv2.MORPH_OPEN, kernel)
    if int(np.count_nonzero(occ_opened)) >= 4:
        occ = cv2.bitwise_and(cv2.dilate(occ_opened, kernel, iterations=1), occ_closed)
    else:
        occ = occ_closed

    # Sever residual wall-skirt necks via Euclidean distance-transform neck severing
    occ = _sever_occupancy_necks_2d(occ)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    obstacles: list[dict] = []
    room_centroid = np.array([float(room_poly.centroid.x), float(room_poly.centroid.y)], dtype=float)

    pending_components: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray,
            np.ndarray,
            float,
            list,
            float,
            tuple[float, float, float],
        ]
    ] = []
    for lbl in range(1, num_labels):
        cell_count = int(stats[lbl, cv2.CC_STAT_AREA])
        area_m2 = cell_count * (res * res)
        if area_m2 < 0.008 * a_erg or area_m2 > 0.45 * a_room:
            continue
        pt_sel = labels[gy_low, gx_low] == lbl
        if int(np.count_nonzero(pt_sel)) < 20:
            continue
        comp_xy = low_xy[pt_sel]
        comp_z = low_z[pt_sel]
        comp_d_perp = low_d_perp[pt_sel]

        # Reject hollow perimeter wall-ring artifacts (Solidity_2D < 0.30 & >= 3 walls)
        if is_hollow_perimeter_wall_ring(comp_xy, room_poly, l_ref=l_erg):
            continue

        # Capture core non-wall stats before wall-clearance expansion can pull in wall skirt points
        comp_cells_m = labels == lbl
        core_gl_sum = int(np.sum(grid_low[comp_cells_m]))
        core_gh_sum = int(np.sum(grid_high[comp_cells_m]))
        core_stats = (
            float(core_gh_sum) / float(max(1, core_gl_sum)),
            float(np.percentile(comp_d_perp, 98)),
            float(np.percentile(comp_z, 95)),
        )

        # Reject thin wall-skirt strips that lack genuine interior protrusion
        if float(np.max(comp_d_perp)) < max(0.08 * l_erg, delta_clear + 0.015 * l_erg):
            continue

        # Identify host wall (nearest wall segment) and any perpendicular wall
        best_wall_dist = float("inf")
        host_sa = None
        host_sb = None
        host_t_hat = np.array([1.0, 0.0], dtype=float)
        host_inward_2d = np.array([0.0, 1.0], dtype=float)
        host_wall_len = 0.0
        wall_planes_3d: list[tuple[np.ndarray, np.ndarray, float]] = []
        wall_candidates: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        for sa, sb in poly_segs:
            seg = sb - sa
            seg_len = float(np.hypot(seg[0], seg[1]))
            if seg_len <= 1e-5:
                continue
            t_hat = seg / seg_len
            n_cand = np.array([-t_hat[1], t_hat[0]], dtype=float)
            mid_w = 0.5 * (sa + sb)
            if float(np.dot(room_centroid - mid_w, n_cand)) < 0.0:
                n_cand = -n_cand
            n_3d = np.array([n_cand[0], n_cand[1], 0.0], dtype=float)
            d_plane = -float(np.dot(n_cand, sa))
            wall_planes_3d.append((sa, n_3d, d_plane))

            rel_c = comp_xy - sa[None, :]
            s_c = np.clip(rel_c @ t_hat, 0.0, seg_len)
            proj_c = sa[None, :] + s_c[:, None] * t_hat[None, :]
            d_c = float(np.percentile(np.hypot(comp_xy[:, 0] - proj_c[:, 0], comp_xy[:, 1] - proj_c[:, 1]), 10))
            u_cand = rel_c @ t_hat
            span_u_cand = float(np.percentile(u_cand, 98) - np.percentile(u_cand, 2))
            wall_candidates.append((d_c, sa, sb, t_hat, n_cand, seg_len, span_u_cand))
            if d_c < best_wall_dist:
                best_wall_dist = d_c
                host_sa = sa
                host_sb = sb
                host_t_hat = t_hat
                host_inward_2d = n_cand
                host_wall_len = seg_len

        if host_sa is not None:
            rel_host = comp_xy - host_sa[None, :]
            u_comp = rel_host @ host_t_hat
            v_comp = np.maximum(0.0, rel_host @ host_inward_2d)
            v_max = float(np.percentile(v_comp, 98))

            # Sever lateral wall-skirt tails using the deep interior core footprint
            if v_max >= 0.16 * l_erg:
                deep_mask = v_comp >= max(delta_clear + 0.025 * l_erg, 0.35 * v_max)
                if int(np.count_nonzero(deep_mask)) >= 10:
                    u_deep = u_comp[deep_mask]
                    u_core_lo = float(np.percentile(u_deep, 2))
                    u_core_hi = float(np.percentile(u_deep, 98))
                    w_core = max(u_core_hi - u_core_lo, 1e-4)
                    w_full = float(np.percentile(u_comp, 98) - np.percentile(u_comp, 2))
                    if w_full > max(w_core + 0.06 * l_erg, 1.20 * w_core):
                        trim_margin = 0.025 * l_erg
                        keep_core_u = (u_comp >= u_core_lo - trim_margin) & (u_comp <= u_core_hi + trim_margin)
                        if int(np.count_nonzero(keep_core_u)) >= 15:
                            comp_xy = comp_xy[keep_core_u]
                            comp_z = comp_z[keep_core_u]
                            comp_d_perp = comp_d_perp[keep_core_u]
                            u_comp = u_comp[keep_core_u]
                            v_comp = v_comp[keep_core_u]

            # Recover back-of-fixture points in [0.004 * l_erg, delta_clear] directly behind the core footprint
            if best_wall_dist <= max(delta_clear + 0.04 * l_erg, 0.12 * l_erg) and len(all_low_xy) > 0:
                u_lo_c = float(np.percentile(u_comp, 2))
                u_hi_c = float(np.percentile(u_comp, 98))
                v_hi_c = float(np.percentile(v_comp, 99))
                rel_all_h = all_low_xy - host_sa[None, :]
                u_all_h = rel_all_h @ host_t_hat
                v_all_h = rel_all_h @ host_inward_2d
                back_sel = (
                    (u_all_h >= u_lo_c - 0.008 * l_erg)
                    & (u_all_h <= u_hi_c + 0.008 * l_erg)
                    & (v_all_h >= 0.004 * l_erg)
                    & (v_all_h <= v_hi_c + 0.01 * l_erg)
                )
                if int(np.count_nonzero(back_sel)) > len(comp_xy):
                    comp_xy = all_low_xy[back_sel]
                    comp_z = all_low_z[back_sel]
                    comp_d_perp = all_low_d_perp[back_sel]
                    u_comp = u_all_h[back_sel]
                    v_comp = v_all_h[back_sel]
                    best_wall_dist = float(np.percentile(v_comp, 5))

            span_along_wall = float(np.percentile(u_comp, 98) - np.percentile(u_comp, 2))
            protrusion_perp = float(np.percentile(v_comp, 98))

            # Reject elongated wall-hugging strips whose span along the host wall exceeds
            # 0.68 * L_host_wall while protruding < 0.28 * l_erg from the wall, as well
            # as shallow wall-skirt strips / residual slabs.
            eff_wall_len_strip = (
                max(host_wall_len, 1.05 * l_erg)
                if (
                    len(poly_segs) >= 6
                    and protrusion_perp >= 0.16 * l_erg
                    and not _is_tall_wall_flare_component(comp_z, height_val, l_erg, *core_stats)
                )
                else host_wall_len
            )
            if eff_wall_len_strip > 1e-4 and span_along_wall > 0.68 * eff_wall_len_strip and protrusion_perp < 0.28 * l_erg:
                continue
            if protrusion_perp < 0.14 * l_erg and (
                span_along_wall > 1.85 * max(protrusion_perp, 1e-3)
                or protrusion_perp < 0.11 * l_erg
                or _is_tall_wall_flare_component(comp_z, height_val, l_erg, *core_stats)
            ):
                continue

            if protrusion_perp > 1.35 * max(span_along_wall, 1e-3) and protrusion_perp >= 0.55 * l_erg:
                near_long = []
                for sa_c, sb_c, t_c, n_c, len_c in [
                    (c[1], c[2], c[3], c[4], c[5]) for c in wall_candidates if c[0] <= max(delta_clear + 0.06 * l_erg, 0.16 * l_erg)
                ]:
                    u_c = (comp_xy - sa_c[None, :]) @ t_c
                    s_u_c = float(np.percentile(u_c, 98) - np.percentile(u_c, 2))
                    v_c = np.maximum(0.0, (comp_xy - sa_c[None, :]) @ n_c)
                    p_c = float(np.percentile(v_c, 98))
                    if s_u_c > 1.35 * max(span_along_wall, 1e-3):
                        near_long.append((s_u_c, sa_c, sb_c, t_c, n_c, len_c, u_c, v_c, p_c))
                if near_long:
                    near_long.sort(key=lambda item: -item[0])
                    span_along_wall, host_sa, host_sb, host_t_hat, host_inward_2d, host_wall_len, u_comp, v_comp, protrusion_perp = near_long[0]

            sub_clusters = _split_merged_wall_fixture_cluster(
                comp_xy, comp_z, comp_d_perp, u_comp, v_comp, l_erg, protrusion_perp
            )
            for sub_xy, sub_z, sub_d in sub_clusters:
                sub_u = (sub_xy - host_sa[None, :]) @ host_t_hat
                sub_v = np.maximum(0.0, (sub_xy - host_sa[None, :]) @ host_inward_2d)
                sub_prot = float(np.percentile(sub_v, 98))
                pending_components.append(
                    (
                        sub_xy,
                        sub_z,
                        sub_d,
                        host_sa,
                        host_t_hat,
                        host_inward_2d,
                        float(best_wall_dist),
                        wall_planes_3d,
                        sub_prot,
                        core_stats,
                    )
                )
        else:
            protrusion_perp = float(np.max(comp_d_perp))
            pending_components.append(
                (
                    comp_xy,
                    comp_z,
                    comp_d_perp,
                    None,
                    host_t_hat,
                    host_inward_2d,
                    float(best_wall_dist),
                    wall_planes_3d,
                    protrusion_perp,
                    core_stats,
                )
            )

    carved_free_voxels_arg: dict | None = None
    if ray_bundle is not None:
        rb_o_raw = getattr(ray_bundle, "origins_3d", None)
        rb_h_raw = getattr(ray_bundle, "hits_3d", None)
        rb_st_raw = getattr(ray_bundle, "statuses", None)
        if rb_o_raw is not None and rb_h_raw is not None and rb_st_raw is not None:
            rb_o = np.asarray(rb_o_raw, dtype=float)
            rb_h = np.asarray(rb_h_raw, dtype=float)
            rb_st = np.asarray(rb_st_raw, dtype=np.int32)
            if (
                rb_o.ndim == 2
                and rb_o.shape[1] >= 3
                and rb_h.shape == rb_o.shape
                and len(rb_st) == len(rb_o)
            ):
                m_rb = np.isin(rb_st, (5, 6, 9, 15))
                rb_sem_raw = getattr(ray_bundle, "semantic_class", None)
                if rb_sem_raw is not None:
                    rb_sem = np.asarray(rb_sem_raw, dtype=np.int32)
                    if len(rb_sem) == len(rb_o):
                        from app.services.layout_mdl import RAY_SEM_MIRROR_GLASS

                        m_rb &= rb_sem != RAY_SEM_MIRROR_GLASS
                if np.any(m_rb):
                    o_sel = rb_o[m_rb, :3].copy()
                    h_sel = rb_h[m_rb, :3].copy()
                    if frame_rot_2x2 is not None and frame_trans_xy is not None:
                        o_sel[:, :2] = (frame_rot_2x2 @ o_sel[:, :2].T).T + frame_trans_xy
                        h_sel[:, :2] = (frame_rot_2x2 @ h_sel[:, :2].T).T + frame_trans_xy
                    ray_vec = h_sel - o_sel
                    ray_len = np.linalg.norm(ray_vec, axis=1)
                    valid_ray = np.all(np.isfinite(ray_vec), axis=1) & (ray_len > 3.0 * sigma_wall_hat)
                    if np.any(valid_ray):
                        o_v = o_sel[valid_ray]
                        d_v = ray_vec[valid_ray]
                        free_samples = np.concatenate(
                            [o_v + alpha * d_v for alpha in (0.25, 0.50, 0.72, 0.88)],
                            axis=0,
                        )
                        in_f = (
                            (free_samples[:, 0] >= minx)
                            & (free_samples[:, 0] <= maxx)
                            & (free_samples[:, 1] >= miny)
                            & (free_samples[:, 1] <= maxy)
                            & (free_samples[:, 2] >= z_min)
                            & (free_samples[:, 2] <= z_low_max)
                        )
                        free_cand = free_samples[in_f]
                        if len(free_cand) > 0:
                            free_vox = max(0.03 * l_erg, 1e-3)
                            vox_k = np.floor(free_cand / free_vox).astype(np.int64)
                            _, uniq_idx = np.unique(vox_k, axis=0, return_index=True)
                            free_pts_3d = free_cand[uniq_idx]
                            if len(free_pts_3d) > 0:
                                carved_free_voxels_arg = {
                                    "points": free_pts_3d,
                                    "voxel_size": free_vox,
                                }

    for (
        comp_xy,
        comp_z,
        comp_d_perp,
        host_sa,
        host_t_hat,
        host_inward_2d,
        best_wall_dist,
        wall_planes_3d,
        protrusion_perp,
        core_stats,
    ) in pending_components:

        comp_pts_3d = np.column_stack([comp_xy, comp_z])
        sym_res = None
        cage_params = None
        if (
            host_sa is not None
            and best_wall_dist <= max(delta_clear + 0.04 * l_erg, 0.12 * l_erg)
            and float(np.max(comp_d_perp)) >= 0.12 * l_erg
        ):
            wp_3d = np.array([host_sa[0], host_sa[1], 0.0], dtype=float)
            wn_3d = np.array([host_inward_2d[0], host_inward_2d[1], 0.0], dtype=float)
            perp_walls = [
                {"normal": n_3d, "d": d_pl}
                for _, n_3d, d_pl in wall_planes_3d
                if abs(float(np.dot(n_3d[:2], host_inward_2d))) <= 0.35
            ]
            cand_sym_res = estimate_occlusion_aware_z2_symmetry_plane(
                comp_pts_3d,
                wall_point=wp_3d,
                wall_normal=wn_3d,
                carved_free_voxels=carved_free_voxels_arg,
                perp_wall_plane=perp_walls,
            )
            comp_completed = np.asarray(cand_sym_res["completed_points"], dtype=float)
            cand_cage = detect_fixture_tank_bowl_step_1d(
                comp_completed,
                wp_3d,
                wn_3d,
                u_sym=float(cand_sym_res["plane_offset_s"]),
            )
            h_tank, d_tank, w_tank, l_bowl, w_bowl, h_bowl = cand_cage

            # Estimate vertical top-surface noise sigma_z_hat on the upper lid of tank & bowl
            rel_comp = comp_completed[:, :2] - host_sa[None, :]
            v_cand = np.maximum(0.0, rel_comp @ host_inward_2d)
            z_cand = comp_completed[:, 2]
            v_min_c = max(0.0, float(np.quantile(v_cand, 0.01)))
            v_pos_c = np.maximum(0.0, v_cand - v_min_c)
            tank_m = v_pos_c <= d_tank
            bowl_m = v_pos_c > d_tank
            top_resids: list[np.ndarray] = []
            if int(np.count_nonzero(tank_m)) >= 6:
                zt = z_cand[tank_m]
                zt_top = zt[zt >= np.quantile(zt, 0.80)]
                if len(zt_top) >= 3:
                    top_resids.append(np.abs(zt_top - np.median(zt_top)))
            if int(np.count_nonzero(bowl_m)) >= 6:
                zb = z_cand[bowl_m]
                zb_top = zb[zb >= np.quantile(zb, 0.80)]
                if len(zb_top) >= 3:
                    top_resids.append(np.abs(zb_top - np.median(zb_top)))
            if top_resids:
                all_top_r = np.concatenate(top_resids)
                sigma_z_hat = float(np.clip(1.4826 * np.median(all_top_r), 0.004 * height_val, 0.015 * height_val))
            else:
                sigma_z_hat = 0.008 * height_val

            # Physical 2-part toilet invariants:
            #   h_tank - h_bowl >= max(0.12 * h_tank, 3.0 * sigma_z_hat)
            #   AND w_bowl <= min(0.55 * max_span, 0.48 * l_erg)
            step_height_ok = (h_tank - h_bowl) >= max(0.12 * h_tank, 3.0 * sigma_z_hat)
            bowl_width_ok = (
                w_bowl <= min(0.55 * max_span, 0.48 * l_erg)
                and w_tank <= min(0.55 * max_span, 0.48 * l_erg)
                and w_bowl <= 1.05 * max(d_tank + l_bowl, protrusion_perp)
            )
            if step_height_ok and bowl_width_ok:
                sym_res = cand_sym_res
                cage_params = cand_cage
                if len(comp_completed) >= len(comp_pts_3d):
                    comp_xy = comp_completed[:, :2]
                    comp_z = comp_completed[:, 2]

        bx0 = float(np.percentile(comp_xy[:, 0], 2))
        bx1 = float(np.percentile(comp_xy[:, 0], 98))
        by0 = float(np.percentile(comp_xy[:, 1], 2))
        by1 = float(np.percentile(comp_xy[:, 1], 98))
        snap_tol = max(delta_clear + 0.025 * l_erg, 0.065 * l_erg)
        wall_align_tol = 0.01 * l_erg
        wall_inset_eps = 0.004 * l_erg
        for sa, sb in poly_segs:
            if abs(float(sa[0]) - float(sb[0])) <= wall_align_tol:
                xw = 0.5 * (float(sa[0]) + float(sb[0]))
                ylo, yhi = min(float(sa[1]), float(sb[1])), max(float(sa[1]), float(sb[1]))
                if min(by1, yhi) > max(by0, ylo):
                    if 0.0 <= (bx0 - xw) <= snap_tol:
                        bx0 = float(xw + wall_inset_eps)
                    elif 0.0 <= (xw - bx1) <= snap_tol:
                        bx1 = float(xw - wall_inset_eps)
            elif abs(float(sa[1]) - float(sb[1])) <= wall_align_tol:
                yw = 0.5 * (float(sa[1]) + float(sb[1]))
                xlo, xhi = min(float(sa[0]), float(sb[0])), max(float(sa[0]), float(sb[0]))
                if min(bx1, xhi) > max(bx0, xlo):
                    if 0.0 <= (by0 - yw) <= snap_tol:
                        by0 = float(yw + wall_inset_eps)
                    elif 0.0 <= (yw - by1) <= snap_tol:
                        by1 = float(yw - wall_inset_eps)
        dx = bx1 - bx0
        dy = by1 - by0
        if max(dx, dy) < 0.08 * l_erg or min(dx, dy) < 0.05 * l_erg:
            continue
        if min(dx, dy) < 0.125 * l_erg and _is_tall_wall_flare_component(comp_z, height_val, l_erg, *core_stats):
            continue
        if len(poly_segs) >= 6 and len(comp_pts_3d) >= 16:
            reflex_tol = 0.04 * min(span_x_r, span_y_r)
            reflex_segs: list[tuple[np.ndarray, np.ndarray]] = []
            for sa, sb in poly_segs:
                sa_in = (minx_r + reflex_tol < float(sa[0]) < maxx_r - reflex_tol) and (
                    miny_r + reflex_tol < float(sa[1]) < maxy_r - reflex_tol
                )
                sb_in = (minx_r + reflex_tol < float(sb[0]) < maxx_r - reflex_tol) and (
                    miny_r + reflex_tol < float(sb[1]) < maxy_r - reflex_tol
                )
                if sa_in or sb_in:
                    reflex_segs.append((sa, sb))
            if reflex_segs:
                c_med = np.median(comp_xy, axis=0)
                best_ref_d = float("inf")
                best_ref_seg: tuple[np.ndarray, np.ndarray] | None = None
                for rsa, rsb in reflex_segs:
                    r_vec = rsb - rsa
                    r_len = float(np.hypot(r_vec[0], r_vec[1]))
                    if r_len <= 1e-5:
                        continue
                    r_that = r_vec / r_len
                    r_proj = float(np.clip(np.dot(c_med - rsa, r_that), 0.0, r_len))
                    d_r = float(np.hypot(*(c_med - (rsa + r_proj * r_that))))
                    if d_r < best_ref_d:
                        best_ref_d = d_r
                        best_ref_seg = (rsa, rsb)
                if (
                    best_ref_seg is not None
                    and best_ref_d <= max(delta_clear + 0.04 * l_erg, 0.12 * l_erg)
                    and protrusion_perp <= 0.45 * l_erg
                ):
                    z_p95_c = float(np.percentile(comp_z, 95.0))
                    z_med_c = float(np.median(comp_z))
                    if z_p95_c >= 0.45 * height_val:
                        rsa, rsb = best_ref_seg
                        r_vec = rsb - rsa
                        r_len = max(float(np.hypot(r_vec[0], r_vec[1])), 1e-6)
                        r_that = r_vec / r_len
                        r_nhat = np.array([-r_that[1], r_that[0]], dtype=float)
                        r_proj_med = float(np.clip(np.dot(c_med - rsa, r_that), 0.0, r_len))
                        n_inward = (
                            r_nhat
                            if float(np.dot(c_med - (rsa + r_proj_med * r_that), r_nhat)) >= 0.0
                            else -r_nhat
                        )
                        s_comp = (comp_xy - rsa[None, :]) @ r_that
                        u_comp = (comp_xy - rsa[None, :]) @ n_inward
                        u_comp_med = float(np.median(u_comp))
                        s_lo, s_hi = float(np.min(s_comp)), float(np.max(s_comp))
                        m_fu = (full_z >= max(0.48 * height_val, z_p95_c - 2.0 * sigma_wall_hat)) & (
                            full_z <= z_high_max
                        )
                        if np.any(m_fu):
                            rel_fu = full_xy[m_fu] - rsa[None, :]
                            s_fu = rel_fu @ r_that
                            u_fu = rel_fu @ n_inward
                            wall_ramp_band = max(0.10 * l_erg, 4.0 * sigma_wall_hat)
                            m_up_cont = (
                                (s_fu >= max(-0.04 * l_erg, s_lo - 0.04 * l_erg))
                                & (s_fu <= min(r_len + 0.04 * l_erg, s_hi + 0.04 * l_erg))
                                & (u_fu >= -wall_ramp_band)
                                & (u_fu <= u_comp_med + 2.5 * sigma_wall_hat)
                            )
                            if int(np.count_nonzero(m_up_cont)) >= 8:
                                u_lo_c = u_comp[comp_z <= z_med_c]
                                u_hi_c = u_comp[comp_z > z_med_c]
                                u_hi_fu = u_fu[m_up_cont & (u_fu >= -1.5 * sigma_wall_hat)]
                                u_hi_comb = (
                                    np.concatenate([u_hi_c, u_hi_fu])
                                    if (len(u_hi_c) > 0 and len(u_hi_fu) > 0)
                                    else (u_hi_fu if len(u_hi_fu) > 0 else u_hi_c)
                                )
                                if len(u_lo_c) >= 6 and len(u_hi_comb) >= 6:
                                    inward_slant = float(np.median(u_lo_c) - np.median(u_hi_comb))
                                    if inward_slant >= max(1.5 * sigma_wall_hat, 0.15 * max(u_comp_med, 0.0)):
                                        continue
        bz0_raw = float(np.percentile(comp_z, 5))
        bz0 = 0.0 if bz0_raw < 0.14 * height_val else round(bz0_raw, VERTEX_DECIMALS)
        bz1 = float(np.clip(np.percentile(comp_z, 95), 0.10 * height_val, z_low_max))
        if bz1 - bz0 < 0.06 * height_val:
            continue
        obs_id = f"obs_{len(obstacles)}"
        obs_entry: dict = {
            "id": obs_id,
            "category": "fixture" if bz0 == 0.0 else "obstacle",
            "bbox_min": [
                round(bx0, VERTEX_DECIMALS),
                round(by0, VERTEX_DECIMALS),
                round(bz0, VERTEX_DECIMALS),
            ],
            "bbox_max": [
                round(bx1, VERTEX_DECIMALS),
                round(by1, VERTEX_DECIMALS),
                round(bz1, VERTEX_DECIMALS),
            ],
            "height_meters": round(bz1 - bz0, VERTEX_DECIMALS),
            "polygon": [
                [round(bx0, VERTEX_DECIMALS), round(by0, VERTEX_DECIMALS)],
                [round(bx1, VERTEX_DECIMALS), round(by0, VERTEX_DECIMALS)],
                [round(bx1, VERTEX_DECIMALS), round(by1, VERTEX_DECIMALS)],
                [round(bx0, VERTEX_DECIMALS), round(by1, VERTEX_DECIMALS)],
            ],
        }
        if sym_res is not None and cage_params is not None and host_sa is not None:
            h_t = round(float(cage_params[0]), VERTEX_DECIMALS)
            d_t = round(float(cage_params[1]), VERTEX_DECIMALS)
            w_t = round(float(cage_params[2]), VERTEX_DECIMALS)
            l_b = round(float(cage_params[3]), VERTEX_DECIMALS)
            w_b = round(float(cage_params[4]), VERTEX_DECIMALS)
            h_b = round(float(cage_params[5]), VERTEX_DECIMALS)
            obs_entry["symmetry_plane_offset_s"] = round(float(sym_res["plane_offset_s"]), VERTEX_DECIMALS)
            obs_entry["parametric_cage"] = {
                "h_tank": h_t,
                "d_tank": d_t,
                "w_tank": w_t,
                "l_bowl": l_b,
                "w_bowl": w_b,
                "h_bowl": h_b,
                "tank": {"size_lwh": [d_t, w_t, h_t]},
                "bowl": {"size_lwh": [l_b, w_b, h_b]},
            }
            obs_entry["host_wall_point"] = [
                round(float(host_sa[0]), VERTEX_DECIMALS),
                round(float(host_sa[1]), VERTEX_DECIMALS),
                0.0,
            ]
            obs_entry["host_wall_normal"] = [
                round(float(host_inward_2d[0]), VERTEX_DECIMALS),
                round(float(host_inward_2d[1]), VERTEX_DECIMALS),
                0.0,
            ]
        obstacles.append(obs_entry)

    if keepouts_canon:
        for k in keepouts_canon:
            k_poly = np.asarray(k.get("polygon", []), dtype=float)
            if k_poly.ndim == 2 and len(k_poly) >= 3:
                kx0, ky0 = float(k_poly[:, 0].min()), float(k_poly[:, 1].min())
                kx1, ky1 = float(k_poly[:, 0].max()), float(k_poly[:, 1].max())
                kh = float(k.get("height_meters", min(0.48 * height_val, z_low_max)))
                already_covered = any(
                    abs(o["bbox_min"][0] - kx0) < 0.08 * l_erg and abs(o["bbox_min"][1] - ky0) < 0.08 * l_erg
                    for o in obstacles
                )
                if not already_covered and (kx1 - kx0) >= 0.06 * l_erg and (ky1 - ky0) >= 0.06 * l_erg:
                    obs_id = f"obs_{len(obstacles)}"
                    obstacles.append(
                        {
                            "id": obs_id,
                            "category": "builtin_keepout",
                            "bbox_min": [round(kx0, VERTEX_DECIMALS), round(ky0, VERTEX_DECIMALS), 0.0],
                            "bbox_max": [
                                round(kx1, VERTEX_DECIMALS),
                                round(ky1, VERTEX_DECIMALS),
                                round(kh, VERTEX_DECIMALS),
                            ],
                            "height_meters": round(kh, VERTEX_DECIMALS),
                            "polygon": np.round(k_poly[:, :2], VERTEX_DECIMALS).tolist(),
                        }
                    )

    return obstacles


_extract_interior_3d_obstacles = extract_interior_3d_obstacles
