from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def flatten_objects_onto_structure(
    struct_ply_path: str,
    obj_points: np.ndarray,
    output_ply_path: Optional[str] = None,
    voxel_size: float = 0.012,
    k_neighbors: int = 8,
    max_snap_dist_m: float = 1.8,
    seed: int = 42,
) -> dict:
    """
    Flattens ('ép dẹp') 3D object points (beds, wardrobes, cabinets, clutter)
    onto the nearest real structural surface (floor, ceiling, wall, or door)
    and recolors them using the local structural surface colors.

    - Horizontal surfaces (|nz| >= 0.7: floor/ceiling): keeps (x, y) and snaps z -> q.z
    - Vertical surfaces (|nz| < 0.7: walls/doors): projects orthogonally onto
      the local tangent plane (q, n)
    """
    target_path = output_ply_path or struct_ply_path
    pcd_struct = o3d.io.read_point_cloud(struct_ply_path)
    if pcd_struct.is_empty():
        return {"applied": False, "reason": "empty_structure_cloud"}

    if obj_points is None or len(obj_points) == 0:
        return {"applied": True, "flattened_points": 0, "total_points": len(pcd_struct.points)}

    s_pts = np.asarray(pcd_struct.points, dtype=np.float64)
    s_cols = (
        np.asarray(pcd_struct.colors, dtype=np.float64)
        if pcd_struct.has_colors()
        else np.full((len(s_pts), 3), 0.85, dtype=np.float64)
    )

    # Estimate local surface normals on the structural point cloud
    pcd_struct.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.14, max_nn=30)
    )
    s_norms = np.asarray(pcd_struct.normals, dtype=np.float64)

    z_floor = float(np.percentile(s_pts[:, 2], 1))
    z_ceil = float(np.percentile(s_pts[:, 2], 99))

    k = min(k_neighbors, len(s_pts))
    tree = cKDTree(s_pts)
    dists, idxs = tree.query(obj_points, k=k, workers=-1)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Discard far stray object outliers beyond max_snap_dist_m
    valid_mask = dists[:, 0] <= max_snap_dist_m
    if not np.any(valid_mask):
        return {"applied": True, "flattened_points": 0, "total_points": len(s_pts)}

    o_pts = obj_points[valid_mask]
    idxs = idxs[valid_mask]

    nearest_idx = idxs[:, 0]
    q = s_pts[nearest_idx]
    n = s_norms[nearest_idx]

    # Normalize normals defensively
    n_norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, np.maximum(n_norm, 1e-8))

    is_horizontal = np.abs(n[:, 2]) >= 0.70

    # Vertical projection for horizontal surfaces (floor / ceiling): keep (x, y), snap z -> q.z
    flat_pts = o_pts.copy()
    flat_pts[is_horizontal, 2] = q[is_horizontal, 2]

    # Orthogonal plane projection for vertical surfaces (walls / doors): p - dot(p - q, n) * n
    vert = ~is_horizontal
    if np.any(vert):
        diff_v = o_pts[vert] - q[vert]
        signed_dist = np.sum(diff_v * n[vert], axis=1, keepdims=True)
        flat_pts[vert] = o_pts[vert] - signed_dist * n[vert]

    # Clamp Z within room floor..ceiling bounds
    flat_pts[:, 2] = np.clip(flat_pts[:, 2], z_floor, z_ceil)

    # Recolor flattened points using mean color of k nearest real structural points
    rng = np.random.default_rng(seed)
    neighbor_cols = s_cols[idxs]  # (N, k, 3)
    flat_cols = np.clip(
        neighbor_cols.mean(axis=1) + rng.normal(0.0, 0.006, size=(len(flat_pts), 3)),
        0.0,
        1.0,
    )

    merged_pts = np.vstack([s_pts, flat_pts])
    merged_cols = np.vstack([s_cols, flat_cols])

    merged_pcd = o3d.geometry.PointCloud()
    merged_pcd.points = o3d.utility.Vector3dVector(merged_pts)
    merged_pcd.colors = o3d.utility.Vector3dVector(merged_cols)
    if voxel_size > 0:
        merged_pcd = merged_pcd.voxel_down_sample(voxel_size)

    o3d.io.write_point_cloud(target_path, merged_pcd, write_ascii=False, compressed=False)

    return {
        "applied": True,
        "mode": "flatten_onto_structure",
        "flattened_points": int(len(flat_pts)),
        "horizontal_flattened": int(is_horizontal.sum()),
        "vertical_flattened": int(vert.sum()),
        "total_points": int(len(merged_pcd.points)),
    }
