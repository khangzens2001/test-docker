from typing import List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d


def fill_3d_structure_holes(
    ply_path: str,
    vertices_world_m: List[List[float]],
    height_mm: float,
    point_spacing_m: float = 0.018,
    seed: int = 42,
) -> dict:
    """
    Fills 3D holes on the floor and walls caused by removing furniture/clutter
    (beds, wardrobes, cabinets, appliances) using the extracted room polygon
    and real wall/floor colors, while preserving all existing wall, floor, and
    door points.
    """
    if not vertices_world_m or len(vertices_world_m) < 3 or height_mm <= 100:
        return {"applied": False, "reason": "invalid_polygon_or_height"}

    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty():
        return {"applied": False, "reason": "empty_point_cloud"}

    pts = np.asarray(pcd.points, dtype=np.float64)
    has_colors = pcd.has_colors()
    cols = (
        np.asarray(pcd.colors, dtype=np.float64)
        if has_colors
        else np.full((len(pts), 3), 0.85, dtype=np.float64)
    )

    rng = np.random.default_rng(seed)
    poly = np.asarray(vertices_world_m, dtype=np.float64)
    z_floor = float(np.percentile(pts[:, 2], 2))
    height_m = float(height_mm) / 1000.0
    z_ceil = z_floor + height_m

    # Estimate global real floor and wall colors from existing points
    floor_band = pts[:, 2] <= (z_floor + 0.16)
    global_floor_col = (
        np.median(cols[floor_band], axis=0)
        if np.any(floor_band)
        else np.array([0.78, 0.78, 0.78])
    )
    mid_wall_band = (pts[:, 2] >= (z_floor + 0.30)) & (pts[:, 2] <= (z_ceil - 0.15))
    global_wall_col = (
        np.median(cols[mid_wall_band], axis=0)
        if np.any(mid_wall_band)
        else np.array([0.90, 0.89, 0.86])
    )

    new_pts: List[np.ndarray] = []
    new_cols: List[np.ndarray] = []

    # 1. Fill missing floor points inside the room polygon
    occ_res = 0.035
    min_xy = poly.min(axis=0) - 0.10
    max_xy = poly.max(axis=0) + 0.10
    gw = max(8, int(np.ceil((max_xy[0] - min_xy[0]) / occ_res)))
    gh = max(8, int(np.ceil((max_xy[1] - min_xy[1]) / occ_res)))

    poly_px = np.round((poly - min_xy) / occ_res).astype(np.int32)
    poly_mask = np.zeros((gh, gw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_px], 255)

    floor_occ = np.zeros((gh, gw), dtype=np.uint8)
    if np.any(floor_band):
        fx = np.clip(
            np.floor((pts[floor_band, 0] - min_xy[0]) / occ_res).astype(np.int32),
            0,
            gw - 1,
        )
        fy = np.clip(
            np.floor((pts[floor_band, 1] - min_xy[1]) / occ_res).astype(np.int32),
            0,
            gh - 1,
        )
        floor_occ[fy, fx] = 255
        floor_occ = cv2.dilate(floor_occ, np.ones((3, 3), dtype=np.uint8), iterations=1)

    xs_f = np.arange(min_xy[0], max_xy[0], point_spacing_m)
    ys_f = np.arange(min_xy[1], max_xy[1], point_spacing_m)
    if len(xs_f) > 0 and len(ys_f) > 0:
        gxx, gyy = np.meshgrid(xs_f, ys_f)
        cand_x = gxx.ravel()
        cand_y = gyy.ravel()
        cix = np.clip(np.floor((cand_x - min_xy[0]) / occ_res).astype(np.int32), 0, gw - 1)
        ciy = np.clip(np.floor((cand_y - min_xy[1]) / occ_res).astype(np.int32), 0, gh - 1)
        need_floor = (poly_mask[ciy, cix] > 0) & (floor_occ[ciy, cix] == 0)
        n_f = int(need_floor.sum())
        if n_f > 0:
            f_pts = np.column_stack([
                cand_x[need_floor],
                cand_y[need_floor],
                np.full(n_f, z_floor, dtype=np.float64),
            ])
            f_cols = np.clip(
                global_floor_col[None, :] + rng.normal(0.0, 0.012, size=(n_f, 3)),
                0.0,
                1.0,
            )
            new_pts.append(f_pts)
            new_cols.append(f_cols)

    floor_added = sum(len(a) for a in new_pts)

    # 2. Fill missing wall points along each room wall segment (preserving doors)
    wall_occ_res = 0.04
    wall_added = 0
    n_verts = len(poly)
    for i in range(n_verts):
        p1 = poly[i]
        p2 = poly[(i + 1) % n_verts]
        vec = p2 - p1
        seg_len = float(np.linalg.norm(vec))
        if seg_len < 0.15:
            continue
        tangent = vec / seg_len
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

        # Project existing points onto wall local (s, perp, z)
        rel = pts[:, :2] - p1
        s_proj = rel @ tangent
        perp_proj = np.abs(rel @ normal)
        near_wall = (
            (perp_proj <= 0.16)
            & (s_proj >= -0.05)
            & (s_proj <= seg_len + 0.05)
            & (pts[:, 2] >= z_floor)
            & (pts[:, 2] <= z_ceil + 0.05)
        )

        # Local wall color from existing wall points on this segment
        local_mid = near_wall & mid_wall_band
        wall_col = (
            np.median(cols[local_mid], axis=0)
            if int(local_mid.sum()) >= 30
            else global_wall_col
        )

        sw = max(4, int(np.ceil(seg_len / wall_occ_res)))
        sh = max(4, int(np.ceil(height_m / wall_occ_res)))
        wall_occ = np.zeros((sh, sw), dtype=np.uint8)
        if np.any(near_wall):
            si = np.clip(
                np.floor(s_proj[near_wall] / wall_occ_res).astype(np.int32), 0, sw - 1
            )
            zi = np.clip(
                np.floor((pts[near_wall, 2] - z_floor) / wall_occ_res).astype(np.int32),
                0,
                sh - 1,
            )
            wall_occ[zi, si] = 255
            wall_occ = cv2.dilate(wall_occ, np.ones((3, 3), dtype=np.uint8), iterations=1)

        s_grid = np.arange(0.0, seg_len, point_spacing_m)
        z_grid = np.arange(z_floor, z_ceil, point_spacing_m)
        if len(s_grid) == 0 or len(z_grid) == 0:
            continue

        gss, gzz = np.meshgrid(s_grid, z_grid)
        cs = gss.ravel()
        cz = gzz.ravel()
        csi = np.clip(np.floor(cs / wall_occ_res).astype(np.int32), 0, sw - 1)
        czi = np.clip(np.floor((cz - z_floor) / wall_occ_res).astype(np.int32), 0, sh - 1)
        need_wall = wall_occ[czi, csi] == 0
        n_w = int(need_wall.sum())
        if n_w > 0:
            xy = p1[None, :] + cs[need_wall, None] * tangent[None, :]
            w_pts = np.column_stack([xy[:, 0], xy[:, 1], cz[need_wall]])
            w_cols = np.clip(
                wall_col[None, :] + rng.normal(0.0, 0.010, size=(n_w, 3)),
                0.0,
                1.0,
            )
            new_pts.append(w_pts)
            new_cols.append(w_cols)
            wall_added += n_w

    if not new_pts:
        return {"applied": True, "floor_added": 0, "wall_added": 0, "total_points": len(pts)}

    merged_pts = np.vstack([pts] + new_pts)
    merged_cols = np.vstack([cols] + new_cols)
    pcd.points = o3d.utility.Vector3dVector(merged_pts)
    pcd.colors = o3d.utility.Vector3dVector(merged_cols)
    o3d.io.write_point_cloud(ply_path, pcd, write_ascii=False, compressed=False)

    return {
        "applied": True,
        "floor_added": int(floor_added),
        "wall_added": int(wall_added),
        "total_points": int(len(merged_pts)),
    }
