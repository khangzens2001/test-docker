from __future__ import annotations

from collections import deque
import logging
import os

import numpy as np
import open3d as o3d

from app.services.occupancy_layout import MAX_NGON_VERTICES

logger = logging.getLogger(__name__)

VISUAL_POINT_CLOUD_MAX = 1_000_000
VISUAL_STAT_NB_NEIGHBORS = 16
VISUAL_STAT_STD_RATIO = 2.8
ROOM_CROP_MARGIN_M = 0.15
CEILING_CUTAWAY_M = 0.20
VISUAL_CROP_MIN_REMAINING = 50
VISUAL_SOR_MIN_REMAINING = 50


_NATIVE_O3D_SAMPLE_UNIFORMLY = o3d.geometry.TriangleMesh.sample_points_uniformly


def _sample_mesh_points_deterministic(
    mesh: o3d.geometry.TriangleMesh,
    number_of_points: int,
    use_triangle_normal: bool = True,
    seed: int = 42,
) -> o3d.geometry.PointCloud:
    """Sample points uniformly by triangle area using stratified deterministic quotas and a local RNG."""
    if (
        not isinstance(mesh, o3d.geometry.TriangleMesh)
        or o3d.geometry.TriangleMesh.sample_points_uniformly is not _NATIVE_O3D_SAMPLE_UNIFORMLY
        or "sample_points_uniformly" in getattr(mesh, "__dict__", {})
    ):
        return mesh.sample_points_uniformly(
            number_of_points=int(number_of_points),
            use_triangle_normal=bool(use_triangle_normal),
        )
    pcd = o3d.geometry.PointCloud()
    n = int(number_of_points)
    if n <= 0 or len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return pcd
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot_area = float(np.sum(areas))
    rng = np.random.default_rng(int(seed))
    if not np.isfinite(tot_area) or tot_area <= 1e-18:
        probs = np.full(len(tris), 1.0 / float(len(tris)), dtype=np.float64)
    else:
        probs = areas / tot_area
    exact = float(n) * probs
    counts = np.floor(exact).astype(np.int64)
    rem = n - int(np.sum(counts))
    if rem > 0:
        frac = exact - counts
        f_sum = float(np.sum(frac))
        extra = rng.choice(len(tris), size=rem, replace=False, p=(frac / f_sum) if f_sum > 1e-12 else None)
        counts[extra] += 1
    tri_idx = np.repeat(np.arange(len(tris), dtype=np.int64), counts)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    i0, i1, i2 = tris[tri_idx, 0], tris[tri_idx, 1], tris[tri_idx, 2]
    pts = w0[:, None] * verts[i0] + w1[:, None] * verts[i1] + w2[:, None] * verts[i2]
    pcd.points = o3d.utility.Vector3dVector(pts)
    if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts):
        vc = np.asarray(mesh.vertex_colors, dtype=np.float64)
        cols = w0[:, None] * vc[i0] + w1[:, None] * vc[i1] + w2[:, None] * vc[i2]
        pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
    if use_triangle_normal:
        if not mesh.has_triangle_normals() or len(mesh.triangle_normals) != len(tris):
            mesh.compute_triangle_normals()
        tn = np.asarray(mesh.triangle_normals, dtype=np.float64)
        pcd.normals = o3d.utility.Vector3dVector(tn[tri_idx])
    elif mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(verts):
        vn = np.asarray(mesh.vertex_normals, dtype=np.float64)
        nrm = w0[:, None] * vn[i0] + w1[:, None] * vn[i1] + w2[:, None] * vn[i2]
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        pcd.normals = o3d.utility.Vector3dVector(nrm / np.maximum(nlen, 1e-12))
    return pcd


def sample_visual_cloud(
    mesh: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
    number_of_points: int | None = None,
) -> o3d.geometry.PointCloud:
    empty = o3d.geometry.PointCloud()
    if number_of_points is None:
        n = VISUAL_POINT_CLOUD_MAX
    else:
        try:
            n = int(number_of_points)
        except (TypeError, ValueError):
            return empty
    n = min(n, VISUAL_POINT_CLOUD_MAX)
    if n < 1:
        return empty
    if isinstance(mesh, o3d.geometry.PointCloud):
        if len(mesh.points) == 0 or not mesh.has_colors():
            return empty
        pts = np.asarray(mesh.points, dtype=float)
        cols = np.asarray(mesh.colors, dtype=float)
        has_nrms = mesh.has_normals() and len(mesh.normals) == len(pts)
        nrms = np.asarray(mesh.normals, dtype=float) if has_nrms else None
        if len(pts) > n:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pts), size=n, replace=False)
            pts = pts[idx]
            cols = cols[idx]
            if nrms is not None:
                nrms = nrms[idx]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(cols)
        if nrms is not None:
            pcd.normals = o3d.utility.Vector3dVector(nrms)
        return pcd
    if hasattr(mesh, "triangles") and len(mesh.triangles) == 0 and len(mesh.vertices) > 0:
        if not mesh.has_vertex_colors():
            return empty
        pts = np.asarray(mesh.vertices, dtype=float)
        cols = np.asarray(mesh.vertex_colors, dtype=float)
        has_nrms = mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(pts)
        nrms = np.asarray(mesh.vertex_normals, dtype=float) if has_nrms else None
        if len(pts) > n:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pts), size=n, replace=False)
            pts = pts[idx]
            cols = cols[idx]
            if nrms is not None:
                nrms = nrms[idx]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(cols)
        if nrms is not None:
            pcd.normals = o3d.utility.Vector3dVector(nrms)
        return pcd
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return empty
    try:
        if not mesh.has_triangle_normals():
            mesh.compute_triangle_normals()
        pcd = _sample_mesh_points_deterministic(mesh, n, use_triangle_normal=True, seed=42)
    except Exception:
        logger.exception("sample_visual_cloud failed")
        return empty
    if len(pcd.points) == 0 or not pcd.has_colors():
        return empty
    return pcd


from shapely import contains_xy
from shapely.geometry import Polygon

from app.services.plane_segmentation import (
    DEFAULT_HEIGHT_M,
    SUBSURFACE_MARGIN_M,
    align_rotation,
    is_usable_gravity,
    canonicalize_floorplan_se2,
    canonicalize_l_polygon_se2,
)


def apply_layout_frames(
    pcd: o3d.geometry.PointCloud,
    layout: dict,
    gravity: np.ndarray | None = None,
) -> o3d.geometry.PointCloud:
    work = o3d.geometry.PointCloud(pcd)
    if len(work.points) == 0:
        return work
    layout = layout if isinstance(layout, dict) else {}
    if gravity is not None and is_usable_gravity(gravity):
        g = np.asarray(gravity, dtype=float).reshape(3)
        nrm = float(np.linalg.norm(g))
        if nrm > 0.0 and abs(g[2]) > 0.9 * nrm:
            gv = layout.get("gravity_vector")
            if isinstance(gv, (list, tuple, np.ndarray)) and len(gv) == 3:
                gv_arr = np.asarray(gv, dtype=float).reshape(3)
                gv_nrm = float(np.linalg.norm(gv_arr))
                if gv_nrm > 0.0 and abs(gv_arr[1]) > 0.9 * gv_nrm:
                    g = gv_arr
                    nrm = gv_nrm
        if nrm > 0.0:
            work.rotate(align_rotation(g / nrm), center=(0.0, 0.0, 0.0))
    lf = layout.get("level_frame") if isinstance(layout.get("level_frame"), dict) else {}
    try:
        r_level = np.asarray(lf.get("rotation_3x3", np.eye(3)), dtype=float).reshape(3, 3)
        t_level = np.asarray(lf.get("translation", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    except (TypeError, ValueError):
        r_level = np.eye(3)
        t_level = np.zeros(3)
    pts = np.asarray(work.points, dtype=float)
    has_nrms = work.has_normals() and len(work.normals) == len(pts)
    nrms = (np.asarray(work.normals, dtype=np.float64).copy() @ r_level.T) if has_nrms else None
    pts = pts @ r_level.T + t_level
    ff = layout.get("floorplan_frame") if isinstance(layout.get("floorplan_frame"), dict) else None
    if ff is not None:
        try:
            r2 = np.asarray(ff.get("rotation_2x2", np.eye(2)), dtype=float).reshape(2, 2)
            t2 = np.asarray(ff.get("translation_xy", [0.0, 0.0]), dtype=float).reshape(2)
            det2 = float(np.linalg.det(r2))
            if det2 > 0:
                xy = (r2 @ pts[:, :2].T).T + t2
                pts = np.column_stack([xy, pts[:, 2]])
                if nrms is not None:
                    nrms = nrms.copy()
                    nrms[:, :2] = nrms[:, :2] @ r2.T
        except (TypeError, ValueError):
            pass
    colors = None
    if work.has_colors() and len(work.colors) == len(pts):
        colors = np.asarray(work.colors)
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts)
    if colors is not None:
        out.colors = o3d.utility.Vector3dVector(colors)
    if nrms is not None:
        nrm_len = np.linalg.norm(nrms, axis=1, keepdims=True)
        valid_n = nrm_len[:, 0] > 1e-12
        nrms[valid_n] = nrms[valid_n] / nrm_len[valid_n]
        out.normals = o3d.utility.Vector3dVector(nrms)
    return out


def layout_xy_polygon(layout: dict) -> np.ndarray:
    empty = np.zeros((0, 2), dtype=float)
    if not isinstance(layout, dict):
        return empty
    verts = layout.get("vertices")
    if not isinstance(verts, dict):
        return empty
    n = len(verts)
    if n < 4 or n > MAX_NGON_VERTICES:
        return empty
    rows = []
    for i in range(n):
        raw = verts.get(f"v{i}")
        if raw is None or len(raw) < 2:
            return empty
        try:
            rows.append([float(raw[0]), float(raw[1])])
        except (TypeError, ValueError):
            return empty
    return np.asarray(rows, dtype=float)


def layout_height_m(layout: dict) -> float:
    layout = layout if isinstance(layout, dict) else {}
    walls = layout.get("walls") if isinstance(layout.get("walls"), list) else []
    for w in walls:
        if not isinstance(w, dict):
            continue
        try:
            h = float(w.get("height_meters", 0.0))
        except (TypeError, ValueError):
            continue
        if np.isfinite(h) and h >= 0.10:
            return h
    room = layout.get("room") if isinstance(layout.get("room"), dict) else {}
    try:
        h = float(room.get("height_meters", 0.0))
    except (TypeError, ValueError):
        h = 0.0
    if np.isfinite(h) and h >= 0.10:
        return h
    return float(DEFAULT_HEIGHT_M)


def _compute_room_l_char(
    layout: dict | None,
    xy: np.ndarray | None = None,
    height_m: float | None = None,
) -> float:
    """Compute scale-equivariant characteristic room length L_char = sqrt(max(Area(P_room), 1e-4))."""
    if xy is None:
        xy = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2), dtype=float)
    if len(xy) >= 3:
        try:
            poly = Polygon(xy)
            if not poly.is_valid:
                poly = poly.buffer(0)
            area = float(abs(poly.area))
        except Exception:
            area = 0.5 * float(abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))))
        if area > 1e-6:
            return float(np.sqrt(max(area, 1e-4)))
    if isinstance(layout, dict):
        room = layout.get("room") if isinstance(layout.get("room"), dict) else {}
        try:
            w = float(room.get("width_m", 0.0))
            d = float(room.get("depth_m", 0.0))
            if w > 0.0 and d > 0.0:
                return float(np.sqrt(max(w * d, 1e-4)))
        except (TypeError, ValueError):
            pass
    h_val = float(height_m) if height_m is not None else float(layout_height_m(layout) if isinstance(layout, dict) else DEFAULT_HEIGHT_M)
    return max(h_val, 1e-2)


def _wall_outward_inward_normals_2d(
    a_w: np.ndarray,
    b_w: np.ndarray,
    xy: np.ndarray,
    poly: Polygon | None = None,
    L_char: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (t_w, n_out, n_in, l_w) in 2D for wall segment a_w -> b_w."""
    diff = np.asarray(b_w, dtype=float) - np.asarray(a_w, dtype=float)
    l_w = float(np.hypot(diff[0], diff[1]))
    if l_w <= 1e-6:
        return np.array([1.0, 0.0]), np.array([0.0, -1.0]), np.array([0.0, 1.0]), 0.0
    t_w = diff / l_w
    n_cand = np.array([t_w[1], -t_w[0]], dtype=float)
    mid = 0.5 * (np.asarray(a_w, dtype=float) + np.asarray(b_w, dtype=float))
    eps = max(1e-3 * float(L_char), 1e-4)
    p_plus = mid + eps * n_cand
    p_minus = mid - eps * n_cand
    if poly is not None and not poly.is_empty:
        try:
            in_plus = bool(contains_xy(poly, float(p_plus[0]), float(p_plus[1])))
            in_minus = bool(contains_xy(poly, float(p_minus[0]), float(p_minus[1])))
            if not in_plus and in_minus:
                n_out = n_cand
            elif in_plus and not in_minus:
                n_out = -n_cand
            else:
                signed_area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
                n_out = n_cand if signed_area2 >= 0.0 else -n_cand
        except Exception:
            signed_area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
            n_out = n_cand if signed_area2 >= 0.0 else -n_cand
    elif len(xy) >= 3:
        signed_area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
        n_out = n_cand if signed_area2 >= 0.0 else -n_cand
    else:
        n_out = n_cand
    return t_w, n_out, -n_out, l_w


def _assign_or_orient_room_normals(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None = None,
) -> o3d.geometry.PointCloud:
    """Ensure pcd has valid unit surface normals (analytic for structural planes, inward-oriented for fixtures)."""
    work = o3d.geometry.PointCloud(pcd)
    n_pts = len(work.points)
    if n_pts == 0:
        return work
    pts = np.asarray(work.points, dtype=float)
    xy = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2), dtype=float)
    H_room = float(layout_height_m(layout)) if isinstance(layout, dict) else float(DEFAULT_HEIGHT_M)
    L_char = _compute_room_l_char(layout, xy=xy, height_m=H_room)

    has_nrms = work.has_normals() and len(work.normals) == n_pts
    if not has_nrms and n_pts >= 10:
        try:
            work.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=max(0.08 * L_char, 0.04), max_nn=30
                )
            )
            if len(xy) >= 3:
                center = np.array([float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1])), 0.5 * H_room], dtype=float)
                work.orient_normals_towards_camera_location(center)
            has_nrms = work.has_normals() and len(work.normals) == n_pts
        except Exception:
            has_nrms = False

    if has_nrms:
        nrms = np.asarray(work.normals, dtype=float).copy()
    else:
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (n_pts, 1))

    # Enforce analytic normals on clear structural floor, ceiling, and wall bands (outside obstacle AABBs)
    is_obs = _compute_obstacle_mask_xyz(pts, layout, wall_inset_m=0.015 * L_char)
    wall_band_tol = 0.032 * L_char
    fl_mask = (~is_obs) & (np.abs(pts[:, 2]) <= wall_band_tol)
    if np.any(fl_mask):
        nrms[fl_mask] = np.array([0.0, 0.0, 1.0], dtype=float)
    cl_mask = (~is_obs) & (np.abs(pts[:, 2] - H_room) <= wall_band_tol)
    if np.any(cl_mask):
        nrms[cl_mask] = np.array([0.0, 0.0, -1.0], dtype=float)

    if len(xy) >= 4:
        try:
            poly = Polygon(xy)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:
            poly = None
        n_w = len(xy)
        for wi in range(n_w):
            t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
                xy[wi], xy[(wi + 1) % n_w], xy, poly=poly, L_char=L_char
            )
            if l_w <= 1e-6:
                continue
            rel = pts[:, :2] - xy[wi]
            s_val = rel @ t_w
            d_val = np.abs(rel @ n_in)
            w_m = (
                (~is_obs)
                & (s_val >= -0.02 * L_char)
                & (s_val <= l_w + 0.02 * L_char)
                & (d_val <= wall_band_tol)
                & (pts[:, 2] > wall_band_tol)
                & (pts[:, 2] < H_room - wall_band_tol)
            )
            if np.any(w_m):
                nrms[w_m] = np.array([n_in[0], n_in[1], 0.0], dtype=float)

    norms = np.linalg.norm(nrms, axis=1, keepdims=True)
    bad = (norms[:, 0] < 1e-6) | (~np.all(np.isfinite(nrms), axis=1))
    if np.any(bad):
        nrms[bad] = np.array([0.0, 0.0, 1.0], dtype=float)
        norms = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = nrms / np.maximum(norms, 1e-8)
    work.normals = o3d.utility.Vector3dVector(nrms)
    return work


def crop_to_layout_polygon(
    pcd: o3d.geometry.PointCloud,
    layout: dict,
    margin_m: float | None = None,
) -> o3d.geometry.PointCloud:
    work = o3d.geometry.PointCloud(pcd)
    if len(work.points) == 0:
        return work
    margin = ROOM_CROP_MARGIN_M if margin_m is None else float(margin_m)
    xy = layout_xy_polygon(layout)
    if len(xy) < 4:
        return work
    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        grown = poly.buffer(margin)
        if grown.is_empty:
            return work
    except Exception:
        return work
    pts = np.asarray(work.points, dtype=float)
    mask_xy = np.asarray(contains_xy(grown, pts[:, 0], pts[:, 1]), dtype=bool)
    height_m = layout_height_m(layout)
    z_min = -float(SUBSURFACE_MARGIN_M)
    z_max = float(height_m) + float(margin)
    mask = mask_xy & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
    n_keep = int(np.count_nonzero(mask))
    if len(pts) >= VISUAL_CROP_MIN_REMAINING and n_keep < VISUAL_CROP_MIN_REMAINING:
        return work
    kept = pts[mask]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(kept)
    if work.has_colors() and len(work.colors) == len(pts):
        out.colors = o3d.utility.Vector3dVector(np.asarray(work.colors)[mask])
    if work.has_normals() and len(work.normals) == len(pts):
        out.normals = o3d.utility.Vector3dVector(np.asarray(work.normals)[mask])
    return out


def remove_visual_outliers(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    work = o3d.geometry.PointCloud(pcd)
    if len(work.points) < VISUAL_SOR_MIN_REMAINING:
        return work
    try:
        cleaned, _ = work.remove_statistical_outlier(
            nb_neighbors=VISUAL_STAT_NB_NEIGHBORS,
            std_ratio=VISUAL_STAT_STD_RATIO,
        )
    except Exception:
        return work
    if len(cleaned.points) < VISUAL_SOR_MIN_REMAINING:
        return work
    return cleaned


def cut_ceiling(
    pcd: o3d.geometry.PointCloud,
    height_m: float,
    cutaway_m: float | None = None,
) -> o3d.geometry.PointCloud:
    empty = o3d.geometry.PointCloud()
    cutaway = CEILING_CUTAWAY_M if cutaway_m is None else float(cutaway_m)
    z_max = float(height_m) - float(cutaway)
    if not np.isfinite(z_max) or z_max < 0.10:
        return empty
    if len(pcd.points) == 0:
        return empty
    pts = np.asarray(pcd.points, dtype=float)
    if len(pts) >= 20:
        z_cloud_top = float(np.percentile(pts[:, 2], 99.5))
        if np.isfinite(z_cloud_top) and (z_cloud_top > cutaway + 0.30) and (z_cloud_top < float(height_m)):
            z_max = min(float(height_m), z_cloud_top) - float(cutaway)
    mask = pts[:, 2] <= z_max
    if not np.any(mask):
        return empty
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts[mask])
    if pcd.has_colors() and len(pcd.colors) == len(pts):
        out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[mask])
    if pcd.has_normals() and len(pcd.normals) == len(pts):
        out.normals = o3d.utility.Vector3dVector(np.asarray(pcd.normals)[mask])
    return out


def write_visual_ply(
    pcd: o3d.geometry.PointCloud, session_dir: str, filename: str
) -> None:
    if len(pcd.points) == 0:
        return
    os.makedirs(session_dir, exist_ok=True)
    stem, ext = os.path.splitext(filename)
    tmp = os.path.join(session_dir, f"{stem}.tmp{ext}")
    final = os.path.join(session_dir, filename)
    try:
        work = pcd
        n = len(work.points)
        if not (work.has_normals() and len(work.normals) == n):
            work = _assign_or_orient_room_normals(work, None)
        pts = np.asarray(work.points, dtype=np.float32)
        nrms = np.asarray(work.normals, dtype=np.float32) if (work.has_normals() and len(work.normals) == n) else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
        has_cols = work.has_colors() and len(work.colors) == n
        if has_cols:
            cols = np.clip(np.round(np.asarray(work.colors) * 255.0), 0, 255).astype(np.uint8)
            header = (
                "ply\n"
                "format binary_little_endian 1.0\n"
                f"element vertex {n}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property float nx\n"
                "property float ny\n"
                "property float nz\n"
                "property uchar red\n"
                "property uchar green\n"
                "property uchar blue\n"
                "end_header\n"
            ).encode("ascii")
            dt = np.dtype(
                [
                    ("x", "<f4"),
                    ("y", "<f4"),
                    ("z", "<f4"),
                    ("nx", "<f4"),
                    ("ny", "<f4"),
                    ("nz", "<f4"),
                    ("r", "u1"),
                    ("g", "u1"),
                    ("b", "u1"),
                ]
            )
            buf = np.empty(n, dtype=dt)
            buf["x"], buf["y"], buf["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            buf["nx"], buf["ny"], buf["nz"] = nrms[:, 0], nrms[:, 1], nrms[:, 2]
            buf["r"], buf["g"], buf["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
            with open(tmp, "wb") as f:
                f.write(header)
                f.write(buf.tobytes())
        else:
            ok = o3d.io.write_point_cloud(tmp, work, write_ascii=False)
            if not ok:
                return
        if not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
            return
        os.replace(tmp, final)
    except Exception:
        logger.exception("write_visual_ply failed for %s", filename)
    finally:
        if os.path.isfile(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _compute_obstacle_mask_xyz(pts: np.ndarray, layout: dict | None, wall_inset_m: float = 0.025) -> np.ndarray:
    """Return boolean mask of points lying inside layout['obstacles'] AABBs, inset by wall_inset_m from walls."""
    n = len(pts)
    is_obs = np.zeros(n, dtype=bool)
    if n == 0 or not isinstance(layout, dict):
        return is_obs
    obstacles = layout.get("obstacles")
    if not isinstance(obstacles, list) or not obstacles:
        return is_obs
    xy_poly = layout_xy_polygon(layout)
    for obs in obstacles:
        if not isinstance(obs, dict):
            continue
        bmin = obs.get("bbox_min")
        bmax = obs.get("bbox_max")
        if (
            not isinstance(bmin, (list, tuple))
            or not isinstance(bmax, (list, tuple))
            or len(bmin) < 3
            or len(bmax) < 3
        ):
            continue
        try:
            ox0, oy0, oz0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
            ox1, oy1, oz1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
        except (TypeError, ValueError):
            continue
        in_box = (
            (pts[:, 0] >= ox0 - 0.005)
            & (pts[:, 0] <= ox1 + 0.005)
            & (pts[:, 1] >= oy0 - 0.005)
            & (pts[:, 1] <= oy1 + 0.005)
            & (pts[:, 2] >= oz0 - 0.01)
            & (pts[:, 2] <= oz1 + 0.02)
        )
        idx_box = np.flatnonzero(in_box)
        if len(idx_box) == 0:
            continue
        if len(xy_poly) >= 4 and wall_inset_m > 0.0:
            pts_box_xy = pts[idx_box, :2]
            near_wall = np.zeros(len(idx_box), dtype=bool)
            n_v = len(xy_poly)
            for wi in range(n_v):
                a_w = xy_poly[wi]
                b_w = xy_poly[(wi + 1) % n_v]
                seg = b_w - a_w
                seg_len = float(np.hypot(seg[0], seg[1]))
                if seg_len <= 1e-4:
                    continue
                t_hat = seg / seg_len
                n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)
                rel = pts_box_xy - a_w
                s_val = rel @ t_hat
                d_val = np.abs(rel @ n_hat)
                near_wall |= (s_val >= -0.02) & (s_val <= seg_len + 0.02) & (d_val < wall_inset_m)
            is_obs[idx_box[~near_wall]] = True
        else:
            is_obs[idx_box] = True
    return is_obs


def denoise_planar_surfaces(
    pcd: o3d.geometry.PointCloud, layout: dict | None = None
) -> o3d.geometry.PointCloud:
    """Apply smooth, continuous planar surface unbowing within wall_band = 0.032 * L_char of layout walls,
    floor, and ceiling while protecting interior obstacle AABBs and avoiding perimeter gap ripping."""
    work = o3d.geometry.PointCloud(pcd)
    n_pts = len(work.points)
    if n_pts < 120:
        return work
    try:
        pts = np.asarray(work.points, dtype=float).copy()
        xy_poly = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2))
        height_m = layout_height_m(layout) if isinstance(layout, dict) else float(DEFAULT_HEIGHT_M)
        L_char = _compute_room_l_char(layout, xy=xy_poly, height_m=height_m)
        has_normals = work.has_normals() and len(work.normals) == n_pts
        if not has_normals:
            try:
                work.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.085 * L_char, max_nn=48)
                )
                has_normals = work.has_normals() and len(work.normals) == n_pts
            except Exception:
                has_normals = False
        normals = np.asarray(work.normals, dtype=float) if has_normals else None
        is_obstacle = _compute_obstacle_mask_xyz(pts, layout, wall_inset_m=0.015 * L_char)

        def _plateau_cosine(abs_d: np.ndarray, d_core: float, d_max: float, alpha: float) -> np.ndarray:
            t = np.clip((abs_d - d_core) / max(d_max - d_core, 1e-6), 0.0, 1.0)
            return float(alpha) * (np.cos(0.5 * np.pi * t) ** 2)

        if len(xy_poly) >= 4:
            r_wall = max(0.048 * L_char, 0.025 * height_m)
            d_core = 0.75 * r_wall
            n_v = len(xy_poly)
            for idx in range(n_v):
                p0 = np.asarray(xy_poly[idx], dtype=float)
                p1 = np.asarray(xy_poly[(idx + 1) % n_v], dtype=float)
                seg = p1 - p0
                seg_len = float(np.hypot(seg[0], seg[1]))
                if seg_len < 0.08 * L_char:
                    continue
                t_hat = seg / seg_len
                n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)

                rel_xy = pts[:, :2] - p0
                along = rel_xy @ t_hat
                signed_d = rel_xy @ n_hat
                abs_d = np.abs(signed_d)

                in_span = (
                    (~is_obstacle)
                    & (along >= -0.012 * L_char)
                    & (along <= seg_len + 0.012 * L_char)
                    & (pts[:, 2] >= 0.014 * height_m)
                    & (pts[:, 2] <= height_m - 0.014 * height_m)
                )
                seg_mask = in_span & (abs_d <= r_wall)
                n_inner = int(np.count_nonzero(seg_mask))
                if n_inner < 30:
                    continue

                # Check broader probe band to avoid ripping a gap in a uniform non-wall volume
                probe_mask = in_span & (abs_d <= 3.3 * r_wall)
                d_probe = signed_d[probe_mask]
                q10_p, q90_p = np.percentile(d_probe, [10.0, 90.0])
                thickness_probe = float(q90_p - q10_p)
                n_outer = int(np.count_nonzero(in_span & (abs_d > r_wall) & (abs_d <= 2.0 * r_wall)))
                if thickness_probe > 1.8 * r_wall and n_outer >= int(0.50 * n_inner):
                    continue

                seg_idx = np.flatnonzero(seg_mask)
                s_vals = along[seg_idx]
                d_vals = signed_d[seg_idx]
                z_vals = pts[seg_idx, 2]
                q10, q90 = np.percentile(d_vals, [10.0, 90.0])
                thickness = float(q90 - q10)
                if thickness > 2.7 * r_wall:
                    continue

                order = np.argsort(s_vals)
                dd_adj = np.diff(d_vals[order])
                local_sigma = (
                    float(np.median(np.abs(dd_adj))) / (0.6745 * np.sqrt(2.0))
                    if len(dd_adj) > 0
                    else float(np.std(d_vals))
                )
                if local_sigma > 0.75 * r_wall:
                    continue

                szd = np.column_stack([s_vals, z_vals, d_vals])
                cov_szd = np.cov(szd, rowvar=False)
                eigvals = np.linalg.eigvalsh(cov_szd)
                is_planar_band = bool(eigvals[0] <= 0.15 * max(float(eigvals[2]), 1e-9))

                plane_d = 0.0
                w_snap = _plateau_cosine(np.abs(d_vals - plane_d), d_core=d_core, d_max=r_wall, alpha=0.88)
                if not is_planar_band and normals is not None:
                    n_seg = normals[seg_idx]
                    n_norm = np.linalg.norm(n_seg, axis=1)
                    n_dot = np.abs(n_seg[:, 0] * n_hat[0] + n_seg[:, 1] * n_hat[1])
                    w_snap = np.where((n_norm < 1e-3) | (n_dot >= 0.70), w_snap, 0.0)
                shift = ((d_vals - plane_d) * w_snap)[:, None] * n_hat[None, :]
                pts[seg_idx, :2] -= shift

            # Floor and ceiling planar snapping inside room XY footprint
            rx_min, ry_min = np.min(xy_poly, axis=0) - 0.03 * L_char
            rx_max, ry_max = np.max(xy_poly, axis=0) + 0.03 * L_char
            in_room_xy = (
                (~is_obstacle)
                & (pts[:, 0] >= rx_min)
                & (pts[:, 0] <= rx_max)
                & (pts[:, 1] >= ry_min)
                & (pts[:, 1] <= ry_max)
            )
            r_fl = max(0.032 * L_char, 0.025 * height_m)
            floor_mask = in_room_xy & (np.abs(pts[:, 2]) <= r_fl)
            if int(np.count_nonzero(floor_mask)) >= 30:
                f_idx = np.flatnonzero(floor_mask)
                z_f = pts[f_idx, 2]
                w_fl = _plateau_cosine(np.abs(z_f), d_core=0.70 * r_fl, d_max=r_fl, alpha=0.88)
                if normals is not None:
                    n_fl = normals[f_idx]
                    n_fl_norm = np.linalg.norm(n_fl, axis=1)
                    w_fl = np.where((n_fl_norm < 1e-3) | (np.abs(n_fl[:, 2]) >= 0.70), w_fl, 0.0)
                pts[f_idx, 2] = z_f * (1.0 - w_fl)

            ceil_mask = in_room_xy & (np.abs(pts[:, 2] - height_m) <= r_fl)
            if int(np.count_nonzero(ceil_mask)) >= 30:
                c_idx = np.flatnonzero(ceil_mask)
                dz_c = pts[c_idx, 2] - height_m
                w_cl = _plateau_cosine(np.abs(dz_c), d_core=0.70 * r_fl, d_max=r_fl, alpha=0.85)
                if normals is not None:
                    n_cl = normals[c_idx]
                    n_cl_norm = np.linalg.norm(n_cl, axis=1)
                    w_cl = np.where((n_cl_norm < 1e-3) | (np.abs(n_cl[:, 2]) >= 0.70), w_cl, 0.0)
                pts[c_idx, 2] -= dz_c * w_cl

        work.points = o3d.utility.Vector3dVector(pts)
    except Exception:
        return o3d.geometry.PointCloud(pcd)
    return work


_REGISTERED_DENOISED_FINGERPRINTS: deque[tuple] = deque(maxlen=16)


def _layout_fingerprint_sig(layout: dict | None) -> tuple:
    if not isinstance(layout, dict):
        return ()
    xy = layout_xy_polygon(layout)
    h = round(float(layout_height_m(layout)), 6)
    verts_sig = tuple(np.round(xy, 6).ravel().tolist()) if len(xy) > 0 else ()
    return (verts_sig, h)


def _cloud_layout_fingerprint(
    pcd: o3d.geometry.PointCloud | None, layout: dict | None
) -> tuple | None:
    if pcd is None or not hasattr(pcd, "points"):
        return None
    pts = np.asarray(pcd.points, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return None
    sample_idx = np.unique(np.linspace(0, n_pts - 1, min(16, n_pts), dtype=np.int64))
    pts_sample = tuple(np.round(pts[sample_idx], 6).ravel().tolist())
    pts_mean = tuple(np.round(np.mean(pts, axis=0), 6).tolist())
    return (n_pts, pts_sample, pts_mean, _layout_fingerprint_sig(layout))


def _mark_registered_denoised_cloud(
    pcd: o3d.geometry.PointCloud | None, layout: dict | None
) -> None:
    fp = _cloud_layout_fingerprint(pcd, layout)
    if fp is not None:
        _REGISTERED_DENOISED_FINGERPRINTS.append(fp)


def _is_registered_denoised_cloud(
    pcd: o3d.geometry.PointCloud | None, layout: dict | None
) -> bool:
    fp = _cloud_layout_fingerprint(pcd, layout)
    return fp is not None and fp in tuple(_REGISTERED_DENOISED_FINGERPRINTS)


def _extract_wall_segments_visual(
    layout: dict,
    xy_poly: np.ndarray,
    L_char: float,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Extract canonical 2D wall segments (wall_idx, a, b, t_w, n_in, l_w) from layout."""
    try:
        poly = Polygon(xy_poly)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            poly = None
    except Exception:
        poly = None

    min_len = 1e-6 * max(float(L_char), 1e-3)
    segments: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    verts_dict = layout.get("vertices") if isinstance(layout.get("vertices"), dict) else {}
    walls_list = layout.get("walls") if isinstance(layout.get("walls"), list) else []

    if verts_dict and walls_list:
        for idx, w in enumerate(walls_list):
            if not isinstance(w, dict):
                continue
            v_refs = w.get("joints") or w.get("vertices") or []
            if not isinstance(v_refs, (list, tuple)) or len(v_refs) < 2:
                continue
            p_a = verts_dict.get(v_refs[0])
            p_b = verts_dict.get(v_refs[1])
            if (
                not isinstance(p_a, (list, tuple, np.ndarray))
                or not isinstance(p_b, (list, tuple, np.ndarray))
                or len(p_a) < 2
                or len(p_b) < 2
            ):
                continue
            try:
                a_k = np.array([float(p_a[0]), float(p_a[1])], dtype=np.float64)
                b_k = np.array([float(p_b[0]), float(p_b[1])], dtype=np.float64)
            except (TypeError, ValueError):
                continue
            t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
                a_k, b_k, xy_poly, poly=poly, L_char=L_char
            )
            if not np.isfinite(l_w) or l_w <= min_len:
                continue
            w_raw = w.get("wall_index", w.get("wall_idx", idx))
            try:
                wall_idx = int(idx if w_raw is None else w_raw)
            except (TypeError, ValueError):
                wall_idx = idx
            segments.append((wall_idx, a_k, b_k, t_w, n_in, l_w))

    if not segments:
        n_v = len(xy_poly)
        for wi in range(n_v):
            a_k = np.asarray(xy_poly[wi], dtype=np.float64)
            b_k = np.asarray(xy_poly[(wi + 1) % n_v], dtype=np.float64)
            t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
                a_k, b_k, xy_poly, poly=poly, L_char=L_char
            )
            if np.isfinite(l_w) and l_w > min_len:
                segments.append((wi, a_k, b_k, t_w, n_in, l_w))
    return segments


def _compute_per_wall_capture_radii(
    segments: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    L_char: float,
    max_capture_ratio: float,
) -> tuple[list[float], float]:
    """Compute per-wall capture radii (clamped by codirectional/anti-parallel gaps) and min corridor gap."""
    r_base = float(np.clip(float(max_capture_ratio) * L_char, 0.07, 0.24))
    min_sep = 0.04 * L_char
    overlap_min = 1e-4 * L_char
    radii: list[float] = []
    min_anti_sep = np.inf
    for k, (_, a_k, _, t_k, n_in_k, len_k) in enumerate(segments):
        d_min = np.inf
        for j, (_, a_j, b_j, _, n_in_j, _) in enumerate(segments):
            if j == k:
                continue
            dot_n = float(np.dot(n_in_k, n_in_j))
            perp_sep = abs(float(np.dot(a_j - a_k, n_in_k)))
            if perp_sep <= min_sep:
                continue
            if dot_n > 0.85:
                d_min = min(d_min, perp_sep)
            elif dot_n < -0.85:
                s_j0 = float(np.dot(a_j - a_k, t_k))
                s_j1 = float(np.dot(b_j - a_k, t_k))
                overlap = min(len_k, max(s_j0, s_j1)) - max(0.0, min(s_j0, s_j1))
                if overlap > overlap_min:
                    d_min = min(d_min, perp_sep)
                    min_anti_sep = min(min_anti_sep, perp_sep)
        r_cap = min(r_base, 0.42 * float(d_min)) if np.isfinite(d_min) else r_base
        radii.append(max(0.0, float(r_cap)))
    return radii, min_anti_sep


def _parse_portals_by_wall(layout: dict) -> dict[int, list[tuple[float, float, float, float]]]:
    """Parse layout['portals'] with safe None coalescing and alias key support."""

    def _portal_float(p: dict, key: str, default: float) -> float:
        val = p.get(key)
        return float(default if val is None else val)

    portals_by_wall: dict[int, list[tuple[float, float, float, float]]] = {}
    for p in layout.get("portals") or []:
        if not isinstance(p, dict):
            continue
        w_raw = p.get("wall_index")
        if w_raw is None:
            w_raw = p.get("wall_idx")
        if w_raw is None:
            continue
        try:
            wi = int(w_raw)
            s0_raw = p.get("s0")
            s0 = float(s0_raw) if s0_raw is not None else _portal_float(p, "offset_along_wall_m", 0.0)
            s1_raw = p.get("s1")
            s1 = float(s1_raw) if s1_raw is not None else (s0 + _portal_float(p, "width_m", 0.9))
            z0_raw = p.get("z0")
            z0 = float(z0_raw) if z0_raw is not None else _portal_float(p, "sill_height_m", 0.0)
            z1_raw = p.get("z1")
            z1 = float(z1_raw) if z1_raw is not None else (z0 + _portal_float(p, "height_m", 2.1))
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(val) for val in (s0, s1, z0, z1)):
            continue
        if s1 <= s0 or z1 <= z0:
            continue
        portals_by_wall.setdefault(wi, []).append((s0, s1, z0, z1))
    return portals_by_wall


def _filter_discontinuous_recess_cells(
    valid_cell: np.ndarray,
    occupied_zero: np.ndarray,
    d_cell_grid: np.ndarray,
    jump_thresh: float,
    ramp_step_tol: float,
) -> np.ndarray:
    """Clear valid cells whose offset jumps discontinuously from occupied zero cells without a ramp."""
    n_z, n_s = valid_cell.shape
    reachable = occupied_zero | (valid_cell & (np.abs(d_cell_grid) <= jump_thresh))
    queue: deque[tuple[int, int]] = deque(
        (int(iz), int(is_)) for iz, is_ in zip(*np.where(reachable))
    )
    while queue:
        cz, cs = queue.popleft()
        cur_d = 0.0 if occupied_zero[cz, cs] else float(d_cell_grid[cz, cs])
        for dz_i in (-1, 0, 1):
            nz = cz + dz_i
            if not (0 <= nz < n_z):
                continue
            for ds_i in (-1, 0, 1):
                if dz_i == 0 and ds_i == 0:
                    continue
                ns = cs + ds_i
                if not (0 <= ns < n_s) or reachable[nz, ns] or not valid_cell[nz, ns]:
                    continue
                if abs(float(d_cell_grid[nz, ns]) - cur_d) <= ramp_step_tol:
                    reachable[nz, ns] = True
                    queue.append((nz, ns))
    return valid_cell & reachable


def register_cloud_wall_shells_to_layout(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None,
    max_capture_ratio: float = 0.14,
) -> o3d.geometry.PointCloud:
    """Register displaced/slanted unoccupied wall-shell sheets onto canonical layout walls pre-crop."""
    if pcd is None or not hasattr(pcd, "points") or len(pcd.points) < 80:
        return pcd
    xy_poly = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2), dtype=float)
    if len(xy_poly) < 4:
        return pcd

    height_m = float(layout_height_m(layout))
    L_char = max(float(_compute_room_l_char(layout, xy=xy_poly, height_m=height_m)), 1e-3)
    if not np.isfinite(height_m) or height_m <= 1e-3:
        return pcd

    segments = _extract_wall_segments_visual(layout, xy_poly, L_char)
    if not segments:
        return pcd

    from scipy.ndimage import convolve

    work = o3d.geometry.PointCloud(pcd)
    pts = np.asarray(work.points, dtype=np.float64).copy()
    n_pts = len(pts)
    finite_pts = np.all(np.isfinite(pts), axis=1)

    r_caps, min_anti = _compute_per_wall_capture_radii(segments, L_char, max_capture_ratio)

    has_normals = work.has_normals() and len(work.normals) == n_pts
    if not has_normals:
        try:
            from scipy.spatial import cKDTree

            pts_fin = pts[finite_pts]
            r_norm = max(0.085 * L_char, 0.045)
            if len(pts_fin) >= 8:
                sub = np.unique(np.linspace(0, len(pts_fin) - 1, min(2048, len(pts_fin)), dtype=np.int64))
                tree_n = cKDTree(pts_fin)
                k_nn = min(7, len(pts_fin))
                if k_nn >= 4:
                    dists_n, _ = tree_n.query(pts_fin[sub], k=k_nn)
                    d_k6 = float(np.median(dists_n[:, -1]))
                    if np.isfinite(d_k6) and d_k6 > 0.0:
                        r_norm = max(r_norm, min(2.2 * d_k6, 0.30))
                        if np.isfinite(min_anti):
                            r_norm = min(r_norm, max(0.75 * float(min_anti), 1.35 * d_k6, 0.045))
            work.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=float(r_norm), max_nn=48
                )
            )
            has_normals = work.has_normals() and len(work.normals) == n_pts
        except Exception:
            has_normals = False
    if not has_normals:
        return pcd

    nrms_raw = np.asarray(work.normals, dtype=np.float64)
    n_len = np.linalg.norm(nrms_raw, axis=1, keepdims=True)
    valid_n = finite_pts & np.all(np.isfinite(nrms_raw), axis=1) & (n_len[:, 0] > 1e-12)
    nrms_unit = np.zeros_like(nrms_raw)
    nrms_unit[valid_n] = nrms_raw[valid_n] / n_len[valid_n]

    is_obs = _compute_obstacle_mask_xyz(pts, layout, wall_inset_m=0.018 * L_char)
    portals_by_wall = _parse_portals_by_wall(layout)

    cell_s = float(np.clip(0.20 * L_char, 0.22, 0.50))
    cell_z = float(np.clip(0.18 * height_m, 0.25, 0.55))
    zero_tol = max(0.022 * L_char, 0.035)
    mad_max = min(0.022 * L_char, 0.030)
    jump_thresh = max(0.045 * L_char, 0.075)
    ramp_step_tol = max(0.032 * L_char, 0.050)
    inlier_tol = max(0.030 * L_char, 0.040)
    corner_taper_w = 0.04 * L_char
    p_pad = max(0.010 * L_char, 0.02)

    ax = np.arange(-2, 3, dtype=np.float64)
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    gauss_kernel = np.exp(-0.5 * (gx * gx + gy * gy))
    adj_kernel = np.ones((3, 3), dtype=np.float64)

    best_abs_d = np.full(n_pts, np.inf, dtype=np.float64)
    best_shift_xy = np.zeros((n_pts, 2), dtype=np.float64)

    for (wall_idx, a_k, _, t_k, n_in_k, len_k), r_cap_k in zip(segments, r_caps):
        if r_cap_k <= 1e-6:
            continue
        rel_xy = pts[:, :2] - a_k
        along = rel_xy @ t_k
        signed_d = rel_xy @ n_in_k
        nrm_abs_dot = np.abs(nrms_unit[:, 0] * n_in_k[0] + nrms_unit[:, 1] * n_in_k[1])

        in_portal = np.zeros(n_pts, dtype=bool)
        for s0, s1, z0, z1 in portals_by_wall.get(wall_idx, []):
            in_portal |= (
                (along >= s0 - p_pad)
                & (along <= s1 + p_pad)
                & (pts[:, 2] >= z0 - p_pad)
                & (pts[:, 2] <= z1 + p_pad)
            )

        cand_band = (
            finite_pts
            & valid_n
            & (~is_obs)
            & (~in_portal)
            & (nrm_abs_dot >= 0.70)
            & (along >= -0.02 * L_char)
            & (along <= len_k + 0.02 * L_char)
            & (pts[:, 2] >= 0.02 * height_m)
            & (pts[:, 2] <= 0.98 * height_m)
            & (signed_d >= -r_cap_k)
            & (signed_d <= 0.55 * r_cap_k)
        )
        idx_b = np.flatnonzero(cand_band)
        if len(idx_b) < 12:
            continue

        n_s = max(1, int(np.ceil(len_k / cell_s)))
        n_z = max(1, int(np.ceil(height_m / cell_z)))
        ds = len_k / float(n_s)
        dz = height_m / float(n_z)

        is_b = np.clip(np.floor(along[idx_b] / ds).astype(np.int64), 0, n_s - 1)
        iz_b = np.clip(np.floor(pts[idx_b, 2] / dz).astype(np.int64), 0, n_z - 1)
        flat_b = iz_b * n_s + is_b
        order_b = np.argsort(flat_b, kind="mergesort")
        flat_sorted = flat_b[order_b]
        idx_sorted = idx_b[order_b]
        uniq_cells, starts, counts = np.unique(
            flat_sorted, return_index=True, return_counts=True
        )

        d_cell_grid = np.zeros((n_z, n_s), dtype=np.float64)
        occupied_zero = np.zeros((n_z, n_s), dtype=bool)
        sparse_zero = np.zeros((n_z, n_s), dtype=bool)
        populated = np.zeros((n_z, n_s), dtype=bool)
        valid_cell = np.zeros((n_z, n_s), dtype=bool)

        for cid_flat, st, cnt in zip(uniq_cells, starts, counts):
            cnt_i = int(cnt)
            iz = int(cid_flat) // n_s
            is_ = int(cid_flat) % n_s
            d_vals = signed_d[idx_sorted[st : st + cnt_i]]
            n_zero_cell = int(np.count_nonzero(np.abs(d_vals) <= zero_tol))
            frac_zero_cell = float(n_zero_cell) / float(cnt_i)
            if cnt_i < 12:
                if cnt_i >= 4 and frac_zero_cell >= 0.35:
                    sparse_zero[iz, is_] = True
                continue
            populated[iz, is_] = True
            if frac_zero_cell >= 0.20 or n_zero_cell >= 25:
                occupied_zero[iz, is_] = True
                continue
            d_med = float(np.median(d_vals))
            local_mad = 1.4826 * float(np.median(np.abs(d_vals - d_med)))
            if local_mad <= mad_max and (-r_cap_k <= d_med <= 0.55 * r_cap_k):
                valid_cell[iz, is_] = True
                d_cell_grid[iz, is_] = d_med

        if not np.any(valid_cell):
            continue

        n_pop = int(np.count_nonzero(populated))
        n_zero = int(np.count_nonzero(occupied_zero))
        recess_cleared = np.zeros((n_z, n_s), dtype=bool)
        if (float(n_zero) / float(max(n_pop, 1))) >= 0.35 and np.any(
            valid_cell & (np.abs(d_cell_grid) > jump_thresh)
        ):
            valid_after = _filter_discontinuous_recess_cells(
                valid_cell, occupied_zero, d_cell_grid, jump_thresh, ramp_step_tol
            )
            recess_cleared = valid_cell & (~valid_after)
            valid_cell = valid_after
            if not np.any(valid_cell):
                continue

        num_s = convolve(
            np.where(valid_cell, d_cell_grid, 0.0), gauss_kernel, mode="constant", cval=0.0
        )
        den_s = convolve(valid_cell.astype(np.float64), gauss_kernel, mode="constant", cval=0.0)
        adj_valid = convolve(valid_cell.astype(np.float64), adj_kernel, mode="constant", cval=0.0)
        transition_cell = (
            (~valid_cell)
            & (~occupied_zero)
            & (~sparse_zero)
            & (~recess_cleared)
            & (adj_valid > 1e-12)
            & (den_s > 1e-12)
        )
        interp_cell = valid_cell | transition_cell
        d_smooth = np.where(
            interp_cell & (den_s > 1e-12), num_s / np.maximum(den_s, 1e-12), 0.0
        )

        in_cell = interp_cell[iz_b, is_b]
        idx_sub = idx_b[in_cell]
        if len(idx_sub) == 0:
            continue

        fs = along[idx_sub] / ds - 0.5
        s0 = np.clip(np.floor(fs).astype(np.int64), 0, n_s - 1)
        s1 = np.clip(s0 + 1, 0, n_s - 1)
        ws = np.clip(fs - s0, 0.0, 1.0)

        fz = pts[idx_sub, 2] / dz - 0.5
        z0 = np.clip(np.floor(fz).astype(np.int64), 0, n_z - 1)
        z1 = np.clip(z0 + 1, 0, n_z - 1)
        wz = np.clip(fz - z0, 0.0, 1.0)

        w00 = (1.0 - wz) * (1.0 - ws) * interp_cell[z0, s0]
        w01 = (1.0 - wz) * ws * interp_cell[z0, s1]
        w10 = wz * (1.0 - ws) * interp_cell[z1, s0]
        w11 = wz * ws * interp_cell[z1, s1]
        w_sum = w00 + w01 + w10 + w11
        has_w = w_sum > 1e-12
        if not np.any(has_w):
            continue

        d_hat = np.zeros(len(idx_sub), dtype=np.float64)
        d_hat[has_w] = (
            w00[has_w] * d_smooth[z0[has_w], s0[has_w]]
            + w01[has_w] * d_smooth[z0[has_w], s1[has_w]]
            + w10[has_w] * d_smooth[z1[has_w], s0[has_w]]
            + w11[has_w] * d_smooth[z1[has_w], s1[has_w]]
        ) / w_sum[has_w]

        d_sub = signed_d[idx_sub]
        inlier_m = (
            has_w
            & (np.abs(d_sub) > zero_tol)
            & (np.abs(d_hat) > 0.5 * zero_tol)
            & ((d_sub * d_hat) > 0.0)
            & (np.abs(d_sub - d_hat) <= inlier_tol)
        )
        if not np.any(inlier_m):
            continue

        idx_in = idx_sub[inlier_m]
        d_hat_in = d_hat[inlier_m]
        dist_end = np.minimum(along[idx_in], len_k - along[idx_in])
        w_taper = np.clip((dist_end + 0.5 * corner_taper_w) / max(corner_taper_w, 1e-6), 0.0, 1.0)
        delta_d = -0.94 * w_taper * d_hat_in

        abs_d_in = np.abs(signed_d[idx_in])
        better = abs_d_in < best_abs_d[idx_in]
        if np.any(better):
            idx_win = idx_in[better]
            best_abs_d[idx_win] = abs_d_in[better]
            best_shift_xy[idx_win] = delta_d[better, None] * n_in_k[None, :]

    moved = np.isfinite(best_abs_d)
    if np.any(moved):
        pts[moved, :2] += best_shift_xy[moved]
        work.points = o3d.utility.Vector3dVector(pts)
    return work


def _deduplicate_2d_surface(
    uv: np.ndarray,
    cols: np.ndarray,
    span_u: float,
    span_v: float,
    grid_step: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse multi-layer 2D surface points onto 1 representative point per grid_step cell."""
    if len(uv) == 0:
        return uv, cols
    us = np.arange(0.5 * grid_step, span_u, grid_step)
    vs = np.arange(0.5 * grid_step, span_v, grid_step)
    nu = max(2, len(us))
    nv = max(2, len(vs))
    iu = np.clip(np.floor(uv[:, 0] / grid_step).astype(np.int32), 0, nu - 1)
    iv = np.clip(np.floor(uv[:, 1] / grid_step).astype(np.int32), 0, nv - 1)
    cell_id = iv * nu + iu
    uniq_cells, inv = np.unique(cell_id, return_inverse=True)
    counts = np.bincount(inv).astype(float)
    u_mean = np.bincount(inv, weights=uv[:, 0]) / counts
    v_mean = np.bincount(inv, weights=uv[:, 1]) / counts
    sat_pt = np.ptp(cols, axis=1)
    lum_pt = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
    w_col = np.where(
        (sat_pt >= 0.12) | (lum_pt <= 0.32) | (lum_pt >= 0.86),
        4.5,
        1.0,
    )
    w_sum = np.maximum(np.bincount(inv, weights=w_col), 1e-6)
    c_dedup = np.column_stack(
        [np.bincount(inv, weights=cols[:, ch] * w_col) / w_sum for ch in range(3)]
    )
    iu_u = uniq_cells % nu
    iv_u = uniq_cells // nu
    u_ctr = (iu_u + 0.5) * grid_step
    v_ctr = (iv_u + 0.5) * grid_step
    u_dedup = (
        u_ctr
        + 0.05 * np.clip(u_mean - u_ctr, -0.5 * grid_step, 0.5 * grid_step)
        + rng.uniform(-0.23 * grid_step, 0.23 * grid_step, size=len(u_ctr))
    )
    v_dedup = (
        v_ctr
        + 0.05 * np.clip(v_mean - v_ctr, -0.5 * grid_step, 0.5 * grid_step)
        + rng.uniform(-0.23 * grid_step, 0.23 * grid_step, size=len(v_ctr))
    )
    u_dedup = np.clip(u_dedup, 0.0, span_u)
    v_dedup = np.clip(v_dedup, 0.0, span_v)
    return np.column_stack([u_dedup, v_dedup]), c_dedup


def _harmonize_and_inpaint_2d(
    uv: np.ndarray,
    cols: np.ndarray,
    span_u: float,
    span_v: float,
    grid_step: float,
    rng: np.random.Generator,
    is_wall: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harmonize multi-keyframe exposure seams on a 2D surface and inpaint holes without Voronoi edges."""
    from scipy.spatial import cKDTree

    out_c = cols.copy()
    lum = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
    sat = np.ptp(cols, axis=1)

    p_lo = max(float(np.percentile(lum, 22.0)), 0.24)
    p_hi = min(float(np.percentile(lum, 86.0)), 0.88)
    bg_m = (lum >= p_lo) & (lum <= max(p_hi, p_lo + 0.10)) & (sat < 0.12)
    if int(np.count_nonzero(bg_m)) < 30:
        bg_m = (lum > max(float(np.percentile(lum, 18.0)), 0.18)) & (sat < 0.22)
    if int(np.count_nonzero(bg_m)) < 30:
        bg_m = lum > float(np.percentile(lum, 12.0))

    bg_uv = uv[bg_m]
    bg_c = cols[bg_m]
    glob_med = np.median(bg_c, axis=0)
    glob_lum = float(0.299 * glob_med[0] + 0.587 * glob_med[1] + 0.114 * glob_med[2])
    glob_chroma = glob_med - glob_lum

    cell_sz = 0.08
    nu = max(3, int(np.ceil(span_u / cell_sz)))
    nv = max(3, int(np.ceil(span_v / cell_sz)))
    cu = np.clip((bg_uv[:, 0] / cell_sz).astype(int), 0, nu - 1)
    cv = np.clip((bg_uv[:, 1] / cell_sz).astype(int), 0, nv - 1)
    anchor_uv_list: list[list[float]] = []
    anchor_c_list: list[np.ndarray] = []
    for iu in range(nu):
        for iv in range(nv):
            m_cell = (cu == iu) & (cv == iv)
            if int(np.count_nonzero(m_cell)) >= 3:
                anchor_uv_list.append([(iu + 0.5) * cell_sz, (iv + 0.5) * cell_sz])
                cell_med = np.median(bg_c[m_cell], axis=0)
                cell_lum = float(0.299 * cell_med[0] + 0.587 * cell_med[1] + 0.114 * cell_med[2])
                cell_chroma = cell_med - cell_lum
                neutral_cell = (0.35 * cell_lum + 0.65 * glob_lum) + (0.18 * cell_chroma + 0.82 * glob_chroma)
                anchor_c_list.append(neutral_cell)
    if len(anchor_uv_list) >= 4:
        anchor_uv = np.asarray(anchor_uv_list, dtype=float)
        anchor_c = np.asarray(anchor_c_list, dtype=float)
    else:
        anchor_uv = bg_uv
        anchor_c = 0.40 * bg_c + 0.60 * glob_med

    tree_a = cKDTree(anchor_uv)
    k_a = min(36, len(anchor_uv))

    v_bins = np.linspace(0.0, span_v, 13)
    v_centers = 0.5 * (v_bins[:-1] + v_bins[1:])
    v_prof = np.zeros((12, 3), dtype=float)
    for bi in range(12):
        bm = (anchor_uv[:, 1] >= v_bins[bi]) & (anchor_uv[:, 1] <= v_bins[bi + 1])
        v_prof[bi] = (
            0.50 * np.median(anchor_c[bm], axis=0) + 0.50 * glob_med
            if int(np.count_nonzero(bm)) >= 2
            else glob_med
        )
    for _ in range(4):
        sm = v_prof.copy()
        sm[1:-1] = 0.25 * v_prof[:-2] + 0.50 * v_prof[1:-1] + 0.25 * v_prof[2:]
        sm[0] = 0.65 * v_prof[0] + 0.35 * v_prof[1]
        sm[-1] = 0.65 * v_prof[-1] + 0.35 * v_prof[-2]
        v_prof = sm

    def _eval_smooth_bg(query_uv: np.ndarray) -> np.ndarray:
        d_q, i_q = tree_a.query(query_uv, k=k_a)
        if k_a == 1:
            d_q, i_q = d_q[:, None], i_q[:, None]
        w_q = np.exp(-0.5 * (d_q / 0.42) ** 2)[..., None] + 1e-6
        loc_c = np.sum(anchor_c[i_q] * w_q, axis=1) / np.sum(w_q, axis=1)
        if is_wall:
            v_interp = np.column_stack(
                [np.interp(query_uv[:, 1], v_centers, v_prof[:, ch]) for ch in range(3)]
            )
            return 0.50 * loc_c + 0.50 * v_interp
        return 0.55 * loc_c + 0.45 * glob_med

    # Identify connected architectural features (doors, ventilation louvers, exhaust fans, mirrors, fixtures)
    # so they retain their true color, while small stains are suppressed into smooth_existing.
    is_structural_feature = np.zeros(len(uv), dtype=bool)
    salient_cand = (
        (sat >= 0.12)
        | (lum <= 0.35)
        | (lum >= 0.86)
    )
    if is_wall and int(np.count_nonzero(salient_cand)) >= 35:
        from scipy.ndimage import label as _nd_label

        c_step = max(float(grid_step) * 1.5, 0.012)
        ncu = max(2, int(np.ceil(span_u / c_step)))
        ncv = max(2, int(np.ceil(span_v / c_step)))
        ciu = np.clip((uv[:, 0] / c_step).astype(np.int32), 0, ncu - 1)
        civ = np.clip((uv[:, 1] / c_step).astype(np.int32), 0, ncv - 1)
        sal_grid = np.zeros((ncv, ncu), dtype=bool)
        sal_grid[civ[salient_cand], ciu[salient_cand]] = True
        lbl_grid, n_lbl = _nd_label(sal_grid, structure=np.ones((3, 3), dtype=int))
        if n_lbl > 0:
            pt_lbl = lbl_grid[civ, ciu] * salient_cand.astype(np.int32)
            lbl_counts = np.bincount(pt_lbl)
            keep_lbls = np.flatnonzero(lbl_counts >= 150)
            keep_lbls = keep_lbls[keep_lbls > 0]
            if len(keep_lbls) > 0:
                is_structural_feature = np.isin(pt_lbl, keep_lbls)

    smooth_existing = _eval_smooth_bg(uv)
    cols_work = cols.copy()

    high_wall_stain = is_wall & (uv[:, 1] > 0.70 * span_v) & (sat >= 0.05) & ~is_structural_feature
    is_artifact = ((sat >= 0.09) | (np.abs(lum - glob_lum) >= 0.09) | high_wall_stain) & ~is_structural_feature
    base_blend = np.where(is_structural_feature, 0.06, np.where(is_artifact, 0.96, 0.88))[:, None]

    gu, gv = np.meshgrid(
        np.arange(0.5 * grid_step, span_u, grid_step),
        np.arange(0.5 * grid_step, span_v, grid_step),
    )
    cand = np.column_stack([gu.ravel(), gv.ravel()])
    if len(cand) == 0:
        out_c = (1.0 - base_blend) * cols_work + base_blend * smooth_existing
        return np.clip(out_c, 0.0, 1.0), np.zeros((0, 2)), np.zeros((0, 3))

    tree_all = cKDTree(uv)
    d_nearest, _ = tree_all.query(cand, k=1)
    hole_m = d_nearest > (0.72 * grid_step)
    if not np.any(hole_m):
        out_c = (1.0 - base_blend) * cols_work + base_blend * smooth_existing
        return np.clip(out_c, 0.0, 1.0), np.zeros((0, 2)), np.zeros((0, 3))

    h_uv = cand[hole_m].copy()
    tree_h = cKDTree(h_uv)
    d_to_hole, _ = tree_h.query(uv, k=1)
    boundary_w = np.exp(-0.5 * (np.maximum(0.0, d_to_hole - grid_step) / 0.075) ** 2)[:, None]
    blend = np.where(
        is_structural_feature[:, None],
        base_blend,
        np.maximum(base_blend, 0.97 * boundary_w),
    )
    out_c = (1.0 - blend) * cols_work + blend * smooth_existing
    out_c += rng.normal(0.0, 0.0045, size=out_c.shape)

    h_c = _eval_smooth_bg(h_uv)
    if np.any(is_structural_feature):
        d_feat, idx_feat = tree_all.query(h_uv, k=min(8, len(uv)))
        if d_feat.ndim == 1:
            d_feat, idx_feat = d_feat[:, None], idx_feat[:, None]
        # Only bridge tiny internal pinholes (<= 2.4 * grid_step) surrounded by a structural feature;
        # never extrapolate feature colors radially into large open wall holes.
        near_feat = (d_feat <= max(2.4 * grid_step, 0.018)) & is_structural_feature[idx_feat]
        has_feat_nb = np.sum(near_feat, axis=1) >= 5
        if np.any(has_feat_nb):
            w_f = np.where(near_feat[has_feat_nb], 1.0 / np.maximum(d_feat[has_feat_nb], 1e-4), 0.0)[..., None]
            c_f = np.sum(cols_work[idx_feat[has_feat_nb]] * w_f, axis=1) / np.maximum(np.sum(w_f, axis=1), 1e-6)
            h_c[has_feat_nb] = 0.88 * c_f + 0.12 * h_c[has_feat_nb]
    h_c += rng.normal(0.0, 0.0045, size=h_c.shape)
    h_uv += rng.uniform(-0.24 * grid_step, 0.24 * grid_step, size=h_uv.shape)
    h_uv[:, 0] = np.clip(h_uv[:, 0], 0.0, span_u)
    h_uv[:, 1] = np.clip(h_uv[:, 1], 0.0, span_v)
    return np.clip(out_c, 0.0, 1.0), h_uv, np.clip(h_c, 0.0, 1.0)


def _detect_and_circularize_basins(
    pts: np.ndarray,
    cols: np.ndarray,
    w_r: float,
    d_r: float,
    rng: np.random.Generator | None = None,
    synthesize_bottom: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deprecated: procedural basin circularization removed per [S5-1].
    Preserves genuine sensor points unchanged."""
    return pts, cols, np.zeros(len(pts), dtype=bool)


def _proper_manhattan_rotations() -> list[np.ndarray]:
    """Return all 24 proper rotations in SO(3) formed by signed permutations of axes (det = +1)."""
    import itertools

    rotations = []
    for p in itertools.permutations(range(3)):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            R = np.zeros((3, 3), dtype=float)
            for i in range(3):
                R[i, p[i]] = signs[i]
            if np.isclose(np.linalg.det(R), 1.0):
                rotations.append(R)
    return rotations


def _proper_yaw_rotations() -> list[np.ndarray]:
    """Return 4 proper 90-degree yaw rotations in SO(2) preserving +Z."""
    return [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ]


def consolidate_inter_keyframe_surfels(
    pts: np.ndarray,
    cols: np.ndarray,
    frame_indices: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    intra_voxel_m: float = 0.006,
    surfel_radius_m: float = 0.020,
    sigma_s_m: float = 0.010,
) -> tuple[np.ndarray, np.ndarray]:
    """Consolidate multi-keyframe surfels via per-keyframe 6mm voxel downsampling and
    cross-keyframe normal-projected weighted consensus within a 20mm radius (Module 3.2).
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    cols_arr = np.asarray(cols, dtype=np.float64)
    if len(pts_arr) < 100 or frame_indices is None or len(frame_indices) != len(pts_arr):
        return pts_arr, cols_arr

    fidx_arr = np.asarray(frame_indices, dtype=np.int32)
    if len(np.unique(fidx_arr)) < 2:
        return pts_arr, cols_arr

    conf_arr = (
        np.asarray(conf, dtype=np.float64)
        if (conf is not None and len(conf) == len(pts_arr))
        else np.full(len(pts_arr), 1.35, dtype=np.float64)
    )

    # 1. Per-keyframe 6mm voxel downsampling
    p_min = np.min(pts_arr, axis=0)
    q_ijk = np.floor((pts_arr - p_min) / max(float(intra_voxel_m), 1e-3)).astype(np.int64)
    v_hash = (
        q_ijk[:, 0] * 73856093
        ^ q_ijk[:, 1] * 19349663
        ^ q_ijk[:, 2] * 83492791
    )
    order = np.lexsort((fidx_arr, v_hash))
    vh_s = v_hash[order]
    fv_s = fidx_arr[order]
    pt_s = pts_arr[order]
    cl_s = cols_arr[order]
    cf_s = conf_arr[order]

    change = np.empty(len(vh_s), dtype=bool)
    change[0] = True
    change[1:] = (vh_s[1:] != vh_s[:-1]) | (fv_s[1:] != fv_s[:-1])
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(vh_s))).astype(np.float64)

    pts_ds = np.add.reduceat(pt_s, starts, axis=0) / counts[:, None]
    cols_ds = np.add.reduceat(cl_s, starts, axis=0) / counts[:, None]
    conf_ds = np.add.reduceat(cf_s, starts) / counts
    fidx_ds = fv_s[starts]

    if len(pts_ds) < 100:
        return pts_ds, cols_ds

    # 2. Estimate surface normals via Open3D hybrid KDTree search
    pcd_tmp = o3d.geometry.PointCloud()
    pcd_tmp.points = o3d.utility.Vector3dVector(pts_ds)
    pcd_tmp.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.14, max_nn=24)
    )
    nrms_ds = np.asarray(pcd_tmp.normals, dtype=np.float64)
    if len(nrms_ds) != len(pts_ds):
        return pts_ds, cols_ds

    # 3. Cross-keyframe normal-projected consensus within surfel_radius_m (20mm)
    from scipy.spatial import cKDTree

    tree = cKDTree(pts_ds)
    k_nn = 8
    dists, idxs = tree.query(pts_ds, k=k_nn, distance_upper_bound=float(surfel_radius_m))
    w_self = np.square(np.maximum(conf_ds - 1.0, 0.05))
    w_sum = w_self.copy()
    dn_sum = np.zeros(len(pts_ds), dtype=np.float64)
    col_sum = cols_ds * w_self[:, None]

    inv_2sig2 = 1.0 / (2.0 * (max(float(sigma_s_m), 1e-3) ** 2))
    cos_25 = float(np.cos(np.radians(25.0)))

    for k_i in range(1, k_nn):
        valid = np.isfinite(dists[:, k_i]) & (idxs[:, k_i] < len(pts_ds))
        if not np.any(valid):
            continue
        src = np.flatnonzero(valid)
        dst = idxs[src, k_i]
        # Cross-keyframe neighbors whose surface normals agree within 25 deg
        cross_kf = fidx_ds[src] != fidx_ds[dst]
        src = src[cross_kf]
        dst = dst[cross_kf]
        if len(src) == 0:
            continue
        ndot = np.abs(np.sum(nrms_ds[src] * nrms_ds[dst], axis=1))
        ok_n = ndot >= cos_25
        src = src[ok_n]
        dst = dst[ok_n]
        if len(src) == 0:
            continue
        diff_vec = pts_ds[dst] - pts_ds[src]
        d2 = np.sum(diff_vec * diff_vec, axis=1)
        w_ij = np.square(np.maximum(conf_ds[dst] - 1.0, 0.05)) * np.exp(-d2 * inv_2sig2)
        proj_n = np.sum(nrms_ds[src] * diff_vec, axis=1)
        w_sum[src] += w_ij
        dn_sum[src] += w_ij * proj_n
        col_sum[src] += w_ij[:, None] * cols_ds[dst]

    delta_d = np.clip(dn_sum / np.maximum(w_sum, 1e-9), -0.015, 0.015)
    pts_out = pts_ds + delta_d[:, None] * nrms_ds
    cols_out = np.clip(col_sum / np.maximum(w_sum[:, None], 1e-9), 0.0, 1.0)
    return pts_out, cols_out


def get_metric_vggt_cloud(
    vggt_prior,
    layout: dict | None = None,
    gravity: np.ndarray | None = None,
    reference_points: np.ndarray | None = None,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """Transform VGGT prediction point cloud to metric real-world coordinates
    using calibrated Sim(3) registration without post-hoc stretching to floorplan.json.

    Returns:
        (pcd_room, pcd_vio):
            - pcd_room: aligned to room canonical coordinates (floor at z=0, walls along axes)
            - pcd_vio: aligned to VIO metric coordinate system
    """
    empty = o3d.geometry.PointCloud()
    if vggt_prior is None or not hasattr(vggt_prior, "points") or len(vggt_prior.points) == 0:
        return empty, empty

    pts_vggt = np.asarray(vggt_prior.points, dtype=float)
    if len(pts_vggt) == 0:
        return empty, empty

    # Colors
    cols = getattr(vggt_prior, "colors", None)
    if cols is not None and len(cols) == len(pts_vggt):
        cols_arr = np.asarray(cols, dtype=float)
        if cols_arr.max() > 1.0 or np.issubdtype(cols.dtype, np.integer):
            cols_arr = np.clip(cols_arr / 255.0, 0.0, 1.0)
    else:
        cols_arr = np.full((len(pts_vggt), 3), 0.85, dtype=float)

    # Synchronize frame_indices and confidence when filtering unconfident VGGT collapse points (Module 4.1)
    fidx_raw = getattr(vggt_prior, "frame_indices", None)
    fidx_arr = (
        np.asarray(fidx_raw, dtype=np.int32)
        if (fidx_raw is not None and len(fidx_raw) == len(pts_vggt))
        else None
    )
    conf = getattr(vggt_prior, "confidence", None)
    conf_arr = None
    vggt_conf_low = False
    if conf is not None and len(conf) == len(pts_vggt) and len(conf) > 0:
        conf_arr = np.asarray(conf, dtype=float)
        conf_mask = np.isfinite(conf_arr) & (conf_arr > 1.05)
        conf_ratio = float(np.mean(conf_mask))
        if conf_ratio < 0.50:
            vggt_conf_low = True
        if int(np.count_nonzero(conf_mask)) >= 50:
            pts_vggt = pts_vggt[conf_mask]
            cols_arr = cols_arr[conf_mask]
            conf_arr = conf_arr[conf_mask]
            if fidx_arr is not None:
                fidx_arr = fidx_arr[conf_mask]

    # 1. Determine calibrated Sim(3) registration parameters (s, R, t) for pcd_vio
    s_use, R_use, t_use = None, None, None
    if isinstance(layout, dict):
        diag_vggt = layout.get("diagnostics", {}).get("vggt_prior", {})
        if (
            diag_vggt.get("sim3_s") is not None
            and diag_vggt.get("sim3_R") is not None
            and diag_vggt.get("sim3_t") is not None
        ):
            try:
                s_use = float(diag_vggt["sim3_s"])
                R_use = np.asarray(diag_vggt["sim3_R"], dtype=float).reshape(3, 3)
                t_use = np.asarray(diag_vggt["sim3_t"], dtype=float).reshape(3)
                c_vggt_chk = getattr(vggt_prior, "C_vggt", None)
                t_vio_chk = getattr(vggt_prior, "t_vio", None)
                if c_vggt_chk is not None and t_vio_chk is not None and len(c_vggt_chk) >= 3 and len(t_vio_chk) >= 3:
                    from app.services.vggt_prior import estimate_sim3_camera_centers

                    sim3_chk = estimate_sim3_camera_centers(c_vggt_chk, t_vio_chk)
                    diag_rmse = float(diag_vggt.get("sim3_rmse") or 1.0)
                    if (
                        sim3_chk.ok
                        and sim3_chk.rmse is not None
                        and sim3_chk.rmse <= 0.020
                        and sim3_chk.s is not None
                        and (
                            abs(float(sim3_chk.s) - s_use) > 0.06
                            or float(np.linalg.norm(np.asarray(sim3_chk.t, dtype=float).reshape(3) - t_use)) > 0.02
                            or diag_rmse > float(sim3_chk.rmse) + 0.015
                        )
                    ):
                        s_use = float(sim3_chk.s)
                        R_use = np.asarray(sim3_chk.R, dtype=float).reshape(3, 3)
                        t_use = np.asarray(sim3_chk.t, dtype=float).reshape(3)
            except Exception:
                s_use, R_use, t_use = None, None, None

    if s_use is None or R_use is None or t_use is None:
        from app.services.vggt_prior import (
            RobustVggtPointcloudRegistrar,
            estimate_sim3_camera_centers,
        )
        c_vggt = getattr(vggt_prior, "C_vggt", None)
        t_vio = getattr(vggt_prior, "t_vio", None)
        if c_vggt is not None and t_vio is not None and len(c_vggt) >= 3 and len(t_vio) >= 3:
            sim3 = estimate_sim3_camera_centers(c_vggt, t_vio)
            init_R = (
                sim3.R
                if (sim3.R is not None and np.all(np.isfinite(sim3.R)))
                else getattr(vggt_prior, "R0", np.eye(3))
            )
            init_s = (
                sim3.s
                if (sim3.s is not None and np.isfinite(sim3.s))
                else None
            )
        else:
            sim3 = None
            init_R = getattr(vggt_prior, "R0", np.eye(3))
            init_s = None

        h_room = layout_height_m(layout) if layout else float(DEFAULT_HEIGHT_M)
        reg = RobustVggtPointcloudRegistrar()
        ref_pts = (
            np.asarray(reference_points, dtype=float)
            if reference_points is not None and len(reference_points)
            else np.zeros((0, 3))
        )
        ok_reg, s_reg, R_reg, t_reg, rmse_reg = reg.register(
            pts_vggt,
            ref_pts,
            initial_R=init_R,
            initial_s=init_s,
            height_m=h_room,
            camera_centers=t_vio,
            vggt_camera_centers=c_vggt,
        )
        use_pointcloud_reg = ok_reg and (
            not (sim3 and sim3.ok)
            or (rmse_reg is not None and sim3.rmse is not None and rmse_reg < sim3.rmse - 0.01)
        )
        if use_pointcloud_reg:
            s_use, R_use, t_use = s_reg, R_reg, t_reg
        elif sim3 and sim3.ok:
            s_use, R_use, t_use = sim3.s, sim3.R, sim3.t
        else:
            s_use, R_use, t_use = 1.0, np.eye(3), np.zeros(3)

    from app.services.vggt_prior import apply_sim3
    p_vio = apply_sim3(pts_vggt, s_use, R_use, t_use)

    pcd_vio = o3d.geometry.PointCloud()
    pcd_vio.points = o3d.utility.Vector3dVector(p_vio)
    pcd_vio.colors = o3d.utility.Vector3dVector(cols_arr)

    # 2. Produce pcd_room in canonical coordinates using clean rigid transformations
    from app.services.manhattan_alignment import (
        align_point_cloud_to_manhattan,
        clean_and_align_point_cloud,
        estimate_vggt_gravity_up,
        yaw_rotation_matrix,
    )
    from app.services.occupancy_layout import estimate_manhattan_angle_bbox_sharpness
    from shapely.vectorized import contains as contains_xy

    clean_ply = getattr(vggt_prior, "clean_ply_path", None)
    sess_dir = (
        os.path.dirname(os.path.dirname(clean_ply))
        if (clean_ply and os.path.basename(os.path.dirname(clean_ply)) == "vggt")
        else None
    )

    # When VGGT confidence collapsed across most frames on a 360-degree room scan (< 50% confident points),
    # do not use the collapsed VGGT cloud (or stale project_point_cloud_clean.ply) to overwrite the
    # full-room canonical visual cloud if a metric TSDF point cloud is available.
    if vggt_conf_low and isinstance(layout, dict) and ("level_frame" in layout or "floorplan_frame" in layout):
        tsdf_pcd = None
        if sess_dir:
            tsdf_ply = os.path.join(sess_dir, "reconstructed.ply")
            if os.path.isfile(tsdf_ply) and os.path.getsize(tsdf_ply) > 0:
                try:
                    cand_tsdf = o3d.io.read_point_cloud(tsdf_ply)
                    if len(cand_tsdf.points) >= 500:
                        tsdf_pcd = cand_tsdf
                except Exception:
                    tsdf_pcd = None
        if tsdf_pcd is None and reference_points is not None and len(reference_points) >= 500:
            tsdf_pcd = o3d.geometry.PointCloud()
            tsdf_pcd.points = o3d.utility.Vector3dVector(np.asarray(reference_points, dtype=float))
            tsdf_pcd.colors = o3d.utility.Vector3dVector(np.full((len(reference_points), 3), 0.80, dtype=float))
        if tsdf_pcd is not None:
            framed_tsdf = apply_layout_frames(tsdf_pcd, layout, gravity)
            cleaned_tsdf = remove_visual_outliers(framed_tsdf)
            _record_pre_inpaint_flatness(cleaned_tsdf, layout, is_raw=True)
            reg_tsdf = register_cloud_wall_shells_to_layout(cleaned_tsdf, layout)
            crop_tsdf = crop_to_layout_polygon(reg_tsdf, layout)
            pcd_room = denoise_planar_surfaces(crop_tsdf, layout=layout)
            if len(pcd_room.points) >= 500:
                _mark_registered_denoised_cloud(pcd_room, layout)
                return pcd_room, pcd_vio

    pcd_canon_vio = None
    if not vggt_conf_low and isinstance(layout, dict) and "level_frame" in layout and "floorplan_frame" in layout:
        try:
            pcd_canon_vio = apply_layout_frames(pcd_vio, layout, gravity)
            c_vggt_cv = getattr(vggt_prior, "C_vggt", None)
            t_vio_cv = getattr(vggt_prior, "t_vio", None)
            if (
                c_vggt_cv is not None
                and t_vio_cv is not None
                and len(c_vggt_cv) >= 3
                and len(t_vio_cv) >= 3
                and len(pcd_canon_vio.points) > 0
            ):
                from app.services.vggt_prior import estimate_sim3_camera_centers

                sim3_cv = estimate_sim3_camera_centers(c_vggt_cv, t_vio_cv)
                if sim3_cv.ok:
                    pts_cv_use = np.asarray(pcd_canon_vio.points, dtype=float).copy()
                    cols_cv_use = (
                        np.asarray(pcd_canon_vio.colors, dtype=float).copy()
                        if pcd_canon_vio.has_colors()
                        else cols_arr.copy()
                    )
                    if fidx_arr is not None and len(fidx_arr) == len(pts_cv_use):
                        pts_cv_use, cols_cv_use = consolidate_inter_keyframe_surfels(
                            pts_cv_use, cols_cv_use, fidx_arr, conf_arr
                        )
                    pcd_room_cv = o3d.geometry.PointCloud()
                    pcd_room_cv.points = o3d.utility.Vector3dVector(pts_cv_use)
                    pcd_room_cv.colors = o3d.utility.Vector3dVector(cols_cv_use)
                    if len(pcd_room_cv.points) > 650_000:
                        pcd_room_cv = pcd_room_cv.voxel_down_sample(voxel_size=0.002)
                    pcd_room_cv = remove_visual_outliers(pcd_room_cv)
                    _record_pre_inpaint_flatness(pcd_room_cv, layout, is_raw=True)
                    pcd_room_cv = register_cloud_wall_shells_to_layout(pcd_room_cv, layout)
                    pcd_room_cv = denoise_planar_surfaces(pcd_room_cv, layout=layout)
                    if len(pcd_room_cv.points) > 0:
                        _mark_registered_denoised_cloud(pcd_room_cv, layout)
                        return pcd_room_cv, pcd_vio
        except Exception:
            pcd_canon_vio = None

    imu_up = estimate_vggt_gravity_up(sess_dir) if sess_dir else None
    manhattan_pcd = None
    if not vggt_conf_low and clean_ply and os.path.isfile(clean_ply) and os.path.getsize(clean_ply) > 0:
        cand_pcd = o3d.io.read_point_cloud(clean_ply)
        if len(cand_pcd.points) >= 50:
            if imu_up is not None and len(cand_pcd.points) >= 200:
                pts_cand = np.asarray(cand_pcd.points, dtype=float)
                stale_tilt = False
                for axes_chk in ((0, 2), (1, 2)):
                    info_chk = estimate_manhattan_angle_bbox_sharpness(pts_cand[:, axes_chk])
                    if (
                        abs(float(info_chk.get("angle_deg", 0.0))) >= 2.0
                        and float(info_chk.get("bbox_area_improvement", 0.0)) >= 0.015
                    ):
                        stale_tilt = True
                        break
                if not stale_tilt:
                    manhattan_pcd = cand_pcd
            else:
                manhattan_pcd = cand_pcd

    if manhattan_pcd is None:
        work_cloud = o3d.geometry.PointCloud()
        work_cloud.points = o3d.utility.Vector3dVector(pts_vggt)
        work_cloud.colors = o3d.utility.Vector3dVector(cols_arr)

        if len(work_cloud.points) > 500_000:
            manhattan_pcd, _ = clean_and_align_point_cloud(
                work_cloud, voxel=0.003, stat_neighbors=16, stat_std=2.8, session_dir=sess_dir
            )
        elif len(work_cloud.points) > 50:
            cleaned_sor, _ = work_cloud.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.8)
            manhattan_pcd, _ = align_point_cloud_to_manhattan(cleaned_sor, session_dir=sess_dir)
        else:
            manhattan_pcd = work_cloud

    if len(manhattan_pcd.points) >= 50:
        pts_m = np.asarray(manhattan_pcd.points, dtype=float).copy()
        cols_m = (
            np.asarray(manhattan_pcd.colors, dtype=float).copy()
            if manhattan_pcd.has_colors() and len(manhattan_pcd.colors) == len(pts_m)
            else None
        )

        if imu_up is None and len(pts_m) >= 200:
            has_3d_tilt = False
            for axes_chk in ((0, 1), (0, 2), (1, 2)):
                info_chk = estimate_manhattan_angle_bbox_sharpness(pts_m[:, axes_chk])
                if (
                    abs(float(info_chk.get("angle_deg", 0.0))) >= 0.5
                    and float(info_chk.get("bbox_area_improvement", 0.0)) >= 0.01
                ):
                    has_3d_tilt = True
                    break
            if has_3d_tilt:
                c_3d = np.median(pts_m, axis=0)
                plane_axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

                def _level_box_order(order: tuple[str, str, str]) -> tuple[np.ndarray, float]:
                    p_cand = pts_m.copy()
                    for _ in range(3):
                        for pl in order:
                            a0, a1 = plane_axes[pl]
                            info_pl = estimate_manhattan_angle_bbox_sharpness(p_cand[:, (a0, a1)])
                            ang_pl = float(info_pl.get("angle_deg", 0.0))
                            impr_pl = float(info_pl.get("bbox_area_improvement", 0.0))
                            if abs(ang_pl) >= 0.2 and impr_pl >= 0.01:
                                rad_pl = np.radians(ang_pl)
                                co, si = float(np.cos(rad_pl)), float(np.sin(rad_pl))
                                R_pl = np.eye(3, dtype=float)
                                R_pl[a0, a0], R_pl[a0, a1] = co, -si
                                R_pl[a1, a0], R_pl[a1, a1] = si, co
                                p_cand = (p_cand - c_3d) @ R_pl.T + c_3d
                    sp_cand = np.percentile(p_cand, 98, axis=0) - np.percentile(p_cand, 2, axis=0)
                    vol_cand = float(np.prod(np.maximum(sp_cand, 1e-3)))
                    return p_cand, vol_cand

                p_o1, v_o1 = _level_box_order(("xz", "yz", "xy"))
                p_o2, v_o2 = _level_box_order(("xy", "xz", "yz"))
                pts_m = p_o1 if v_o1 <= v_o2 else p_o2

        metric_scale = float(s_use) if (s_use is not None and np.isfinite(s_use) and s_use > 0) else 1.0
        pts_m = pts_m * metric_scale
        xy_layout = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2))

        if len(xy_layout) >= 4:
            from shapely.geometry import box as shapely_box

            w_r = float(np.ptp(xy_layout[:, 0]))
            d_r = float(np.ptp(xy_layout[:, 1]))
            h_r = float(layout_height_m(layout))

            candidates = _proper_yaw_rotations() if imu_up is not None else _proper_manhattan_rotations()
            poly_raw = Polygon(xy_layout)
            poly_buffered = poly_raw.buffer(0.05)
            notch_poly = shapely_box(
                float(np.min(xy_layout[:, 0])),
                float(np.min(xy_layout[:, 1])),
                float(np.max(xy_layout[:, 0])),
                float(np.max(xy_layout[:, 1])),
            ).difference(poly_raw.buffer(0.025))
            has_notch = (not notch_poly.is_empty) and (float(notch_poly.area) > 0.02)

            sub_idx = np.linspace(0, len(pts_m) - 1, min(2000, len(pts_m)), dtype=int)
            pts_sub = pts_m[sub_idx]

            best_score = -1e9
            best_R = np.eye(3)

            for R_cand in candidates:
                P_cand = pts_sub @ R_cand.T
                p_min = np.percentile(P_cand, 2, axis=0)
                P_shifted = P_cand - p_min
                spans = np.percentile(P_shifted, 98, axis=0) - np.percentile(P_shifted, 2, axis=0)

                h_err = abs(spans[2] - h_r) / max(h_r, 1.0)
                w_err = abs(spans[0] - w_r) / max(w_r, 1.0)
                d_err = abs(spans[1] - d_r) / max(d_r, 1.0)

                try:
                    inside = contains_xy(poly_buffered, P_shifted[:, 0], P_shifted[:, 1])
                    containment = float(np.mean(inside))
                    notch_frac = (
                        float(np.mean(contains_xy(notch_poly, P_shifted[:, 0], P_shifted[:, 1])))
                        if has_notch
                        else 0.0
                    )
                except Exception:
                    containment = 0.5
                    notch_frac = 0.0

                score = (
                    containment * 2.0
                    - notch_frac * 8.0
                    - h_err
                    - 0.5 * (w_err + d_err)
                    - 0.001 * float(np.linalg.norm(R_cand - np.eye(3)))
                )
                if score > best_score:
                    best_score = score
                    best_R = R_cand

            pts_m = pts_m @ best_R.T

        # Shift to align origin: floor at z=0, min x, min y
        x_p02 = float(np.percentile(pts_m[:, 0], 2))
        y_p02 = float(np.percentile(pts_m[:, 1], 2))
        z_floor = float(np.percentile(pts_m[:, 2], 1.5))
        pts_m[:, 0] -= x_p02
        pts_m[:, 1] -= y_p02
        pts_m[:, 2] -= z_floor

        # Fine-tune residual yaw if walls slightly off-axis
        z_lo = float(np.percentile(pts_m[:, 2], 2))
        z_hi = float(np.percentile(pts_m[:, 2], 98))
        dz = z_hi - z_lo
        mid_mask = (pts_m[:, 2] >= z_lo + 0.15 * dz) & (pts_m[:, 2] <= z_lo + 0.85 * dz)
        slice_xy = pts_m[mid_mask, :2] if int(np.count_nonzero(mid_mask)) >= 200 else pts_m[:, :2]
        if len(slice_xy) >= 100:
            sharp_info = estimate_manhattan_angle_bbox_sharpness(slice_xy)
            residual_yaw = float(sharp_info.get("angle_deg", 0.0))
            impr = float(sharp_info.get("bbox_area_improvement", 0.0))
            if abs(residual_yaw) > 0.2 and impr >= 0.02:
                r_yaw = yaw_rotation_matrix(2, residual_yaw)
                c_xy = pts_m.mean(axis=0)
                pts_m = (pts_m - c_xy) @ r_yaw.T + c_xy
                pts_m[:, 0] -= float(np.percentile(pts_m[:, 0], 2))
                pts_m[:, 1] -= float(np.percentile(pts_m[:, 1], 2))
                pts_m[:, 2] -= float(np.percentile(pts_m[:, 2], 1.5))

        pcd_room = o3d.geometry.PointCloud()
        pcd_room.points = o3d.utility.Vector3dVector(pts_m)
        if cols_m is not None:
            pcd_room.colors = o3d.utility.Vector3dVector(cols_m)

        if len(pcd_room.points) > 50:
            pcd_room = remove_visual_outliers(pcd_room)
        _record_pre_inpaint_flatness(pcd_room, layout, is_raw=True)
        pcd_room = register_cloud_wall_shells_to_layout(pcd_room, layout)
        pcd_room = denoise_planar_surfaces(pcd_room, layout=layout)
        _mark_registered_denoised_cloud(pcd_room, layout)
    else:
        pcd_room = manhattan_pcd

    return pcd_room, pcd_vio


def synthesize_2part_parametric_fixture_surface(
    obs: dict,
    wall_plane: dict | None = None,
    grid_step_m: float = 0.015,
) -> o3d.geometry.PointCloud:
    """Pillar 3.1 (C12, R2-8, Spec §4.3.3): Synthesize a smooth 2-part parametric
    fixture surface (tank + bowl for toilet, vanity/backsplash + basin for sink)
    deformed to the 6 measured cage parameters (h_tank, d_tank, w_tank, l_bowl, w_bowl, h_bowl),
    flush with the host wall (dist(back, pi_k) = 0) and floor (z_base = 0), with
    analytic normals and baked cavity/contact ambient occlusion."""
    pcd_out = o3d.geometry.PointCloud()
    if not isinstance(obs, dict):
        return pcd_out

    bmin = obs.get("bbox_min", [0.0, 0.0, 0.0])
    bmax = obs.get("bbox_max", [0.40, 0.65, 0.78])
    bx0, by0, bz0 = float(bmin[0]), float(bmin[1]), max(0.0, float(bmin[2]))
    bx1, by1, bz1 = float(bmax[0]), float(bmax[1]), float(bmax[2])

    wp_raw = None
    wn_raw = None
    if isinstance(wall_plane, dict):
        wp_raw = wall_plane.get("point", wall_plane.get("wall_point"))
        wn_raw = wall_plane.get("normal", wall_plane.get("wall_normal"))
    if wp_raw is None:
        wp_raw = obs.get("host_wall_point", [0.5 * (bx0 + bx1), by0, 0.0])
    if wn_raw is None:
        wn_raw = obs.get("host_wall_normal", [0.0, 1.0, 0.0])

    wp_arr = np.asarray(wp_raw, dtype=float).ravel()
    wp_3d = np.array([wp_arr[0], wp_arr[1], 0.0], dtype=float)
    wn_arr = np.asarray(wn_raw, dtype=float).ravel()
    n_xy = float(np.hypot(wn_arr[0], wn_arr[1]))
    n_inward = (
        np.array([wn_arr[0] / n_xy, wn_arr[1] / n_xy, 0.0], dtype=float)
        if n_xy > 1e-8
        else np.array([0.0, 1.0, 0.0], dtype=float)
    )
    t_parallel = np.array([n_inward[1], -n_inward[0], 0.0], dtype=float)

    cage = obs.get("parametric_cage")
    if isinstance(cage, dict):
        h_tank = float(cage.get("h_tank", max(bz1, 0.75)))
        d_tank = float(cage.get("d_tank", 0.21))
        w_tank = float(cage.get("w_tank", max(0.36, min(bx1 - bx0, by1 - by0))))
        l_bowl = float(cage.get("l_bowl", 0.45))
        w_bowl = float(cage.get("w_bowl", 0.95 * w_tank))
        h_bowl = float(cage.get("h_bowl", 0.52 * h_tank))
    elif isinstance(cage, (list, tuple)) and len(cage) >= 6:
        h_tank, d_tank, w_tank, l_bowl, w_bowl, h_bowl = (float(x) for x in cage[:6])
    else:
        dx, dy = max(bx1 - bx0, 1e-3), max(by1 - by0, 1e-3)
        d_tot = float(abs(dx * n_inward[0]) + abs(dy * n_inward[1]))
        w_tot = float(abs(dx * t_parallel[0]) + abs(dy * t_parallel[1]))
        h_tank = max(bz1, 1e-3)
        d_tank = 0.32 * d_tot
        w_tank = w_tot
        l_bowl = 0.68 * d_tot
        w_bowl = 0.94 * w_tot
        h_bowl = 0.54 * h_tank

    if "symmetry_plane_offset_s" in obs:
        u_sym = float(obs["symmetry_plane_offset_s"])
        if "host_wall_point" in obs:
            obs_wp = np.asarray(obs["host_wall_point"], dtype=float).ravel()
            obs_wp_3d = np.array([obs_wp[0], obs_wp[1], 0.0], dtype=float)
            u_sym += float(np.dot(obs_wp_3d - wp_3d, t_parallel))
    else:
        center_3d = np.array([0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.0], dtype=float)
        u_sym = float(np.dot(center_3d - wp_3d, t_parallel))

    step = max(1e-4, float(grid_step_m))
    pts_list: list[np.ndarray] = []
    nrms_list: list[np.ndarray] = []

    def _uvz_to_xyz(u_arr: np.ndarray, v_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        return (
            wp_3d[None, :]
            + u_arr[:, None] * t_parallel[None, :]
            + v_arr[:, None] * n_inward[None, :]
            + np.column_stack([np.zeros_like(z_arr), np.zeros_like(z_arr), z_arr])
        )

    def _n_uvz_to_xyz(nu: np.ndarray, nv: np.ndarray, nz: np.ndarray) -> np.ndarray:
        n_3d = (
            nu[:, None] * t_parallel[None, :]
            + nv[:, None] * n_inward[None, :]
            + np.column_stack([np.zeros_like(nz), np.zeros_like(nz), nz])
        )
        norms = np.maximum(np.linalg.norm(n_3d, axis=1, keepdims=True), 1e-8)
        return n_3d / norms

    # Part 1: Tank block (v in [0, d_tank], u in [u_sym - w_tank/2, u_sym + w_tank/2], z in [0, h_tank])
    u_t = np.arange(-0.5 * w_tank, 0.5 * w_tank + 0.5 * step, step)
    v_t = np.arange(0.0, d_tank + 0.5 * step, step)
    z_t = np.arange(0.0, h_tank + 0.5 * step, step)
    if len(u_t) > 0 and len(v_t) > 0 and len(z_t) > 0:
        # Tank top lid (z = h_tank)
        gu, gv = np.meshgrid(u_t, v_t)
        u_top = u_sym + gu.ravel()
        v_top = gv.ravel()
        z_top = np.full_like(u_top, h_tank)
        pts_list.append(_uvz_to_xyz(u_top, v_top, z_top))
        nrms_list.append(_n_uvz_to_xyz(np.zeros_like(u_top), np.zeros_like(u_top), np.ones_like(u_top)))

        # Tank front face (v = d_tank, z in [h_bowl, h_tank])
        z_tf = np.arange(min(h_bowl, h_tank), h_tank + 0.5 * step, step)
        if len(z_tf) > 0:
            gu_f, gz_f = np.meshgrid(u_t, z_tf)
            u_ff = u_sym + gu_f.ravel()
            v_ff = np.full_like(u_ff, d_tank)
            z_ff = gz_f.ravel()
            pts_list.append(_uvz_to_xyz(u_ff, v_ff, z_ff))
            nrms_list.append(_n_uvz_to_xyz(np.zeros_like(u_ff), np.ones_like(u_ff), np.zeros_like(u_ff)))

        # Tank left and right side faces (u = u_sym +/- w_tank/2)
        gv_s, gz_s = np.meshgrid(v_t, z_t)
        for sign_u in (-1.0, 1.0):
            v_sf = gv_s.ravel()
            z_sf = gz_s.ravel()
            u_sf = np.full_like(v_sf, u_sym + sign_u * 0.5 * w_tank)
            pts_list.append(_uvz_to_xyz(u_sf, v_sf, z_sf))
            nrms_list.append(_n_uvz_to_xyz(np.full_like(u_sf, sign_u), np.zeros_like(u_sf), np.zeros_like(u_sf)))

    # Part 2: Bowl / Basin block (v in [d_tank, d_tank + l_bowl], rounded front contour, z in [0, h_bowl])
    v_b = np.arange(d_tank, d_tank + l_bowl + 0.5 * step, step)
    z_b = np.arange(0.0, h_bowl + 0.5 * step, step)
    if len(v_b) > 0 and len(z_b) > 0:
        # Bowl top rim / seat surface at z = h_bowl with semi-elliptical front taper
        u_b = np.arange(-0.5 * w_bowl, 0.5 * w_bowl + 0.5 * step, step)
        gu_b, gv_b = np.meshgrid(u_b, v_b)
        du_b = gu_b.ravel()
        vv_b = gv_b.ravel()
        rel_v = np.clip((vv_b - d_tank) / max(l_bowl, 1e-4), 0.0, 1.0)
        half_w_at_v = 0.5 * w_bowl * np.where(rel_v <= 0.45, 1.0, np.sqrt(np.maximum(0.0, 1.0 - ((rel_v - 0.45) / 0.55) ** 2)))
        inside_bowl = np.abs(du_b) <= half_w_at_v + 1e-4
        if np.any(inside_bowl):
            u_bt = u_sym + du_b[inside_bowl]
            v_bt = vv_b[inside_bowl]
            z_bt = np.full_like(u_bt, h_bowl)
            pts_list.append(_uvz_to_xyz(u_bt, v_bt, z_bt))
            nrms_list.append(_n_uvz_to_xyz(np.zeros_like(u_bt), np.zeros_like(u_bt), np.ones_like(u_bt)))

        # Bowl outer side and rounded front skirt (z in [0, h_bowl])
        theta = np.linspace(-0.5 * np.pi, 0.5 * np.pi, max(16, int(np.ceil(np.pi * max(w_bowl, l_bowl) / step))))
        gt, gz_skirt = np.meshgrid(theta, z_b)
        th_f = gt.ravel()
        z_sk = gz_skirt.ravel()
        u_sk = u_sym + 0.5 * w_bowl * np.sin(th_f)
        v_sk = d_tank + l_bowl * np.cos(th_f)
        nu_sk = np.sin(th_f)
        nv_sk = np.cos(th_f)
        pts_list.append(_uvz_to_xyz(u_sk, v_sk, z_sk))
        nrms_list.append(_n_uvz_to_xyz(nu_sk, nv_sk, np.zeros_like(z_sk)))

    if not pts_list:
        return pcd_out

    all_pts = np.vstack(pts_list)
    all_nrms = np.vstack(nrms_list)

    # Baked Analytic Cavity & Contact Ambient Occlusion (floor contact z=0, wall contact v=0, tank-bowl crease)
    rel_all = all_pts - wp_3d[None, :]
    v_all = np.maximum(0.0, rel_all @ n_inward)
    z_all = np.maximum(0.0, all_pts[:, 2])
    d_crease = np.hypot(v_all - d_tank, z_all - h_bowl)
    d_contact = np.minimum(np.minimum(z_all, v_all), d_crease)
    sigma_ao = max(0.08 * h_tank, 0.02)
    ao = 1.0 - 0.20 * np.exp(-(d_contact ** 2) / (2.0 * (sigma_ao ** 2)))
    base_porcelain = np.array([0.94, 0.94, 0.92], dtype=float)
    all_cols = np.clip(ao[:, None] * base_porcelain[None, :], 0.0, 1.0)

    pcd_out.points = o3d.utility.Vector3dVector(all_pts)
    pcd_out.normals = o3d.utility.Vector3dVector(all_nrms)
    pcd_out.colors = o3d.utility.Vector3dVector(all_cols)
    return pcd_out


def complete_amodal_walls_and_floor(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None,
    grid_step_m: float | None = None,
    *,
    remove_interior_clutter: bool = False,
    synthesize_unobserved_360: bool | None = None,
    _normals_already_oriented: bool = False,
    _shared_cache: dict | None = None,
) -> o3d.geometry.PointCloud:
    """Inpaint / complete occluded structural wall and floor surfaces behind interior obstacles,
    while preserving Z_2 symmetry-completed interior fixtures when remove_interior_clutter=False
    and removing only floating clutter."""
    do_synth_360 = (
        bool(remove_interior_clutter)
        if synthesize_unobserved_360 is None
        else bool(synthesize_unobserved_360)
    )
    work = o3d.geometry.PointCloud(pcd)
    if len(work.points) < 50 or not isinstance(layout, dict):
        return work
    already_oriented = bool(
        _normals_already_oriented and work.has_normals() and len(work.normals) == len(work.points)
    )
    obstacles = layout.get("obstacles")
    if not isinstance(obstacles, list):
        obstacles = []
    if not obstacles and not remove_interior_clutter and not do_synth_360:
        return work if already_oriented else _assign_or_orient_room_normals(work, layout)

    cache_key = (id(pcd), len(work.points), id(layout), grid_step_m, already_oriented)
    cached_state = (
        _shared_cache
        if (_shared_cache is not None and _shared_cache.get("cache_key") == cache_key)
        else None
    )

    if cached_state is not None:
        pts = cached_state["pts"]
        has_cols = cached_state["has_cols"]
        cols = cached_state["cols"]
        nrms = cached_state["nrms"]
        height_m = cached_state["height_m"]
        L_char = cached_state["L_char"]
        grid_step_m = cached_state["grid_step_m"]
        wall_band_tol = cached_state["wall_band_tol"]
        floor_band_tol = cached_state["floor_band_tol"]
        is_obs = cached_state["is_obs"]
        is_interior_clutter = cached_state["is_interior_clutter"]
        floor_color = cached_state["floor_color"]
        portals_by_wall = cached_state["portals_by_wall"]
        n_walls = cached_state["n_walls"]
        xy = cached_state["xy"]
        poly = cached_state["poly"]
        obs_records = cached_state["obs_records"]
        if not already_oriented:
            work.normals = o3d.utility.Vector3dVector(nrms)
    else:
        xy = layout_xy_polygon(layout)
        if len(xy) < 4:
            return work if already_oriented else _assign_or_orient_room_normals(work, layout)
        try:
            poly = Polygon(xy)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                return work if already_oriented else _assign_or_orient_room_normals(work, layout)
        except Exception:
            return work if already_oriented else _assign_or_orient_room_normals(work, layout)

        if not already_oriented:
            work = _assign_or_orient_room_normals(work, layout)
        pts = np.asarray(work.points, dtype=float)
        has_cols = work.has_colors() and len(work.colors) == len(pts)
        cols = np.asarray(work.colors, dtype=float) if has_cols else np.full((len(pts), 3), 0.85, dtype=float)
        nrms = (
            np.asarray(work.normals, dtype=float)
            if (work.has_normals() and len(work.normals) == len(pts))
            else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(pts), 1))
        )
        height_m = float(layout_height_m(layout))
        L_char = _compute_room_l_char(layout, xy=xy, height_m=height_m)
        xy_span = float(np.max(np.ptp(xy, axis=0))) if len(xy) >= 2 else height_m
        grid_step = max(0.008 * L_char, max(xy_span, height_m) / 160.0)
        grid_step_m = grid_step if grid_step_m is None else max(float(grid_step_m), 1e-4)
        wall_band_tol = 0.032 * L_char
        floor_band_tol = 0.025 * height_m

        is_obs = _compute_obstacle_mask_xyz(pts, layout, wall_inset_m=0.015 * L_char) & (pts[:, 2] > 0.018 * height_m)
        n_walls = len(xy)
        min_d_wall = np.full(len(pts), float("inf"), dtype=float)
        for wi in range(n_walls):
            a_w = xy[wi]
            b_w = xy[(wi + 1) % n_walls]
            diff_w = b_w - a_w
            l_w = float(np.hypot(diff_w[0], diff_w[1]))
            if l_w <= 1e-6:
                continue
            t_w = diff_w / l_w
            rel_xy = pts[:, :2] - a_w
            s_proj = np.clip(rel_xy @ t_w, 0.0, l_w)
            proj_pt = a_w[None, :] + s_proj[:, None] * t_w[None, :]
            d_seg = np.hypot(pts[:, 0] - proj_pt[:, 0], pts[:, 1] - proj_pt[:, 1])
            min_d_wall = np.minimum(min_d_wall, d_seg)
        is_interior_clutter = (
            (min_d_wall > 0.045 * L_char)
            & (pts[:, 2] > 0.028 * height_m)
            & (pts[:, 2] < height_m - 0.036 * height_m)
        )

        floor_mask = np.abs(pts[:, 2]) <= floor_band_tol
        floor_color = (
            np.median(cols[floor_mask], axis=0)
            if int(np.count_nonzero(floor_mask)) >= 10
            else np.median(cols, axis=0)
        )
        floor_pts_xy = pts[floor_mask, :2] if np.any(floor_mask) else np.zeros((0, 2))

        portals_by_wall: dict[int, list[tuple[float, float, float, float]]] = {}
        for p in layout.get("portals") or []:
            w_idx = p.get("wall_index")
            if w_idx is None or not (0 <= int(w_idx) < n_walls):
                continue
            wi = int(w_idx)
            a_w, b_w = xy[wi], xy[(wi + 1) % n_walls]
            d_w = b_w - a_w
            l_w = float(np.hypot(d_w[0], d_w[1]))
            if l_w <= 1e-6:
                continue
            s0 = float(p.get("offset_along_wall_m", 0.0))
            s1 = s0 + float(p.get("width_m", 0.9))
            z0 = float(p.get("sill_height_m", 0.0))
            z1 = z0 + float(p.get("height_m", 2.1))
            portals_by_wall.setdefault(wi, []).append((s0, s1, z0, z1))

        obs_records = []
        for obs in obstacles:
            if not isinstance(obs, dict):
                continue
            bmin = obs.get("bbox_min")
            bmax = obs.get("bbox_max")
            if (
                not isinstance(bmin, (list, tuple))
                or not isinstance(bmax, (list, tuple))
                or len(bmin) < 3
                or len(bmax) < 3
            ):
                continue
            try:
                ox0, oy0, oz0 = float(bmin[0]), float(bmin[1]), max(0.0, float(bmin[2]))
                ox1, oy1, oz1 = float(bmax[0]), float(bmax[1]), min(height_m, float(bmax[2]))
            except (TypeError, ValueError):
                continue
            if ox1 - ox0 < 0.025 * L_char or oy1 - oy0 < 0.025 * L_char:
                continue

            # 1. Complete floor surface under the obstacle footprint (z = 0.0)
            obs_f_pts = None
            obs_f_col = None
            obs_f_nrm = None
            xs = np.arange(ox0, ox1 + 0.5 * grid_step_m, grid_step_m)
            ys = np.arange(oy0, oy1 + 0.5 * grid_step_m, grid_step_m)
            if len(xs) > 0 and len(ys) > 0:
                gx, gy = np.meshgrid(xs, ys)
                cand_xy = np.column_stack([gx.ravel(), gy.ravel()])
                in_poly = np.asarray(contains_xy(poly, cand_xy[:, 0], cand_xy[:, 1]), dtype=bool)
                cand_xy = cand_xy[in_poly]
                if len(cand_xy) > 0:
                    if len(floor_pts_xy) > 0:
                        pad_f = 0.08 * L_char
                        near_f = (
                            (floor_pts_xy[:, 0] >= ox0 - pad_f)
                            & (floor_pts_xy[:, 0] <= ox1 + pad_f)
                            & (floor_pts_xy[:, 1] >= oy0 - pad_f)
                            & (floor_pts_xy[:, 1] <= oy1 + pad_f)
                        )
                        sub_f = floor_pts_xy[near_f]
                        if len(sub_f) > 0:
                            from scipy.spatial import cKDTree

                            tree_sub = cKDTree(sub_f)
                            dists, _ = tree_sub.query(cand_xy, k=1)
                            cand_xy = cand_xy[dists > (0.8 * grid_step_m)]
                    if len(cand_xy) > 0:
                        obs_f_pts = np.column_stack([cand_xy, np.zeros(len(cand_xy), dtype=float)])
                        obs_f_col = np.tile(floor_color, (len(obs_f_pts), 1))
                        obs_f_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(obs_f_pts), 1))

            # 2. Complete occluded wall surface behind the obstacle
            obs_corners = np.array([[ox0, oy0], [ox1, oy0], [ox1, oy1], [ox0, oy1]], dtype=float)
            host_wall_plane = None
            best_wall_d = float("inf")
            obs_w_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for wi in range(n_walls):
                a_w = xy[wi]
                b_w = xy[(wi + 1) % n_walls]
                t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
                    a_w, b_w, xy, poly=poly, L_char=L_char
                )
                if l_w < 0.08 * L_char:
                    continue
                rel_c = obs_corners - a_w
                s_c = rel_c @ t_w
                d_c = np.abs(rel_c @ n_in)
                s_lo = max(0.0, float(np.min(s_c)) - 0.016 * L_char)
                s_hi = min(l_w, float(np.max(s_c)) + 0.016 * L_char)
                min_dc = float(np.min(d_c))
                if s_hi <= s_lo or min_dc > 0.15 * L_char:
                    continue
                if min_dc < best_wall_d:
                    best_wall_d = min_dc
                    s_mid = 0.5 * (s_lo + s_hi)
                    host_wall_plane = {
                        "point": np.array([a_w[0] + s_mid * t_w[0], a_w[1] + s_mid * t_w[1], 0.0], dtype=float),
                        "normal": np.array([n_in[0], n_in[1], 0.0], dtype=float),
                    }

                # Estimate local wall color from nearby wall points (especially above obstacle)
                rel_all = pts[:, :2] - a_w
                s_all = rel_all @ t_w
                d_all = np.abs(rel_all @ n_in)
                wall_band = (
                    (~is_obs)
                    & (d_all <= wall_band_tol)
                    & (s_all >= max(0.0, s_lo - 0.14 * L_char))
                    & (s_all <= min(l_w, s_hi + 0.14 * L_char))
                    & (pts[:, 2] >= floor_band_tol)
                    & (pts[:, 2] <= height_m - floor_band_tol)
                )
                wall_color = (
                    np.median(cols[wall_band], axis=0)
                    if int(np.count_nonzero(wall_band)) >= 10
                    else np.median(cols, axis=0)
                )
                existing_wall_sz = (
                    np.column_stack([s_all[wall_band], pts[wall_band, 2]])
                    if np.any(wall_band)
                    else np.zeros((0, 2))
                )

                ss = np.arange(s_lo, s_hi + 0.5 * grid_step_m, grid_step_m)
                zs = np.arange(0.0, min(height_m, oz1 + 0.025 * height_m) + 0.5 * grid_step_m, grid_step_m)
                if len(ss) == 0 or len(zs) == 0:
                    continue
                gs, gz = np.meshgrid(ss, zs)
                cand_sz = np.column_stack([gs.ravel(), gz.ravel()])

                for ps0, ps1, pz0, pz1 in portals_by_wall.get(wi, []):
                    in_portal = (
                        (cand_sz[:, 0] >= ps0)
                        & (cand_sz[:, 0] <= ps1)
                        & (cand_sz[:, 1] >= pz0)
                        & (cand_sz[:, 1] <= pz1)
                    )
                    cand_sz = cand_sz[~in_portal]
                if len(cand_sz) == 0:
                    continue

                if len(existing_wall_sz) > 0:
                    from scipy.spatial import cKDTree

                    tree_w_exist = cKDTree(existing_wall_sz)
                    dists_w, _ = tree_w_exist.query(cand_sz, k=1)
                    cand_sz = cand_sz[dists_w > (0.8 * grid_step_m)]
                if len(cand_sz) == 0:
                    continue

                w_pts = np.column_stack(
                    [
                        a_w[0] + cand_sz[:, 0] * t_w[0],
                        a_w[1] + cand_sz[:, 0] * t_w[1],
                        cand_sz[:, 1],
                    ]
                )
                obs_w_chunks.append(
                    (
                        w_pts,
                        np.tile(wall_color, (len(w_pts), 1)),
                        np.tile(np.array([[n_in[0], n_in[1], 0.0]], dtype=float), (len(w_pts), 1)),
                    )
                )

            obs_records.append(
                (obs, obs_f_pts, obs_f_col, obs_f_nrm, obs_w_chunks, host_wall_plane)
            )

        if _shared_cache is not None:
            _shared_cache.clear()
            _shared_cache.update(
                {
                    "cache_key": cache_key,
                    "pts": pts,
                    "has_cols": has_cols,
                    "cols": cols,
                    "nrms": nrms,
                    "height_m": height_m,
                    "L_char": L_char,
                    "grid_step_m": grid_step_m,
                    "wall_band_tol": wall_band_tol,
                    "floor_band_tol": floor_band_tol,
                    "is_obs": is_obs,
                    "is_interior_clutter": is_interior_clutter,
                    "floor_color": floor_color,
                    "portals_by_wall": portals_by_wall,
                    "n_walls": n_walls,
                    "xy": xy,
                    "poly": poly,
                    "obs_records": obs_records,
                }
            )

    new_pts: list[np.ndarray] = []
    new_cols: list[np.ndarray] = []
    new_nrms: list[np.ndarray] = []
    obs_tree_exist = None
    if not remove_interior_clutter and any(
        "parametric_cage" in obs or obs.get("synthesize_parametric", False)
        for obs, *_ in obs_records
    ):
        obs_pts_exist = pts[is_obs]
        if len(obs_pts_exist) > 0:
            from scipy.spatial import cKDTree

            obs_tree_exist = cKDTree(obs_pts_exist)

    for obs, obs_f_pts, obs_f_col, obs_f_nrm, obs_w_chunks, host_wall_plane in obs_records:
        if obs_f_pts is not None:
            new_pts.append(obs_f_pts)
            new_cols.append(obs_f_col)
            new_nrms.append(obs_f_nrm)
        for w_pts, w_col, w_nrm in obs_w_chunks:
            new_pts.append(w_pts)
            new_cols.append(w_col)
            new_nrms.append(w_nrm)

        # 3. Synthesize 2-part parametric fixture surface for unobserved gaps when preserving fixtures
        if not remove_interior_clutter and ("parametric_cage" in obs or obs.get("synthesize_parametric", False)):
            pcd_fix = synthesize_2part_parametric_fixture_surface(
                obs, wall_plane=host_wall_plane, grid_step_m=max(grid_step_m, 0.010 * L_char)
            )
            if len(pcd_fix.points) > 0:
                fix_pts = np.asarray(pcd_fix.points, dtype=float)
                fix_cols = np.asarray(pcd_fix.colors, dtype=float)
                fix_nrms = np.asarray(pcd_fix.normals, dtype=float)
                if obs_tree_exist is not None:
                    d_fix, _ = obs_tree_exist.query(fix_pts, k=1)
                    keep_fix = d_fix > (0.8 * grid_step_m)
                    fix_pts = fix_pts[keep_fix]
                    fix_cols = fix_cols[keep_fix]
                    fix_nrms = fix_nrms[keep_fix]
                if len(fix_pts) > 0:
                    new_pts.append(fix_pts)
                    new_cols.append(fix_cols)
                    new_nrms.append(fix_nrms)

    if remove_interior_clutter:
        keep_shell = ~(is_obs | is_interior_clutter)
    else:
        keep_shell = (~is_interior_clutter) | is_obs
    base_pts = pts[keep_shell]
    base_cols = cols[keep_shell]
    base_nrms = nrms[keep_shell]

    if do_synth_360:
        from scipy.spatial import cKDTree

        # Complete any remaining un-scanned floor voids across the canonical polygon
        min_xy = np.min(xy, axis=0)
        max_xy = np.max(xy, axis=0)
        xs_f = np.arange(float(min_xy[0]), float(max_xy[0]) + 0.5 * grid_step_m, grid_step_m)
        ys_f = np.arange(float(min_xy[1]), float(max_xy[1]) + 0.5 * grid_step_m, grid_step_m)
        if len(xs_f) > 0 and len(ys_f) > 0:
            gx_f, gy_f = np.meshgrid(xs_f, ys_f)
            cand_f = np.column_stack([gx_f.ravel(), gy_f.ravel()])
            in_p = np.asarray(contains_xy(poly, cand_f[:, 0], cand_f[:, 1]), dtype=bool)
            cand_f = cand_f[in_p]
            if len(cand_f) > 0:
                cur_f = base_pts[np.abs(base_pts[:, 2]) <= floor_band_tol, :2]
                if len(cur_f) > 0:
                    d_f, _ = cKDTree(cur_f).query(cand_f, k=1)
                    cand_f = cand_f[d_f > (0.8 * grid_step_m)]
                if len(cand_f) > 0:
                    f_add = np.column_stack([cand_f, np.zeros(len(cand_f), dtype=float)])
                    new_pts.append(f_add)
                    new_cols.append(np.tile(floor_color, (len(f_add), 1)))
                    new_nrms.append(np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(f_add), 1)))

        # Complete any remaining un-scanned wall voids across each canonical wall segment
        for wi in range(n_walls):
            a_w = xy[wi]
            b_w = xy[(wi + 1) % n_walls]
            t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
                a_w, b_w, xy, poly=poly, L_char=L_char
            )
            if l_w < 0.08 * L_char:
                continue
            rel_b = base_pts[:, :2] - a_w
            s_b = rel_b @ t_w
            d_b = np.abs(rel_b @ n_in)
            w_mask = (
                (d_b <= wall_band_tol)
                & (s_b >= -0.012 * L_char)
                & (s_b <= l_w + 0.012 * L_char)
                & (base_pts[:, 2] >= 0.0)
                & (base_pts[:, 2] <= height_m)
            )
            w_col = (
                np.median(base_cols[w_mask], axis=0)
                if int(np.count_nonzero(w_mask)) >= 10
                else np.median(base_cols, axis=0) if len(base_cols) > 0 else floor_color
            )
            ss_w = np.arange(0.0, l_w + 0.5 * grid_step_m, grid_step_m)
            zs_w = np.arange(0.0, height_m + 0.5 * grid_step_m, grid_step_m)
            if len(ss_w) == 0 or len(zs_w) == 0:
                continue
            gs_w, gz_w = np.meshgrid(ss_w, zs_w)
            cand_w = np.column_stack([gs_w.ravel(), gz_w.ravel()])
            for ps0, ps1, pz0, pz1 in portals_by_wall.get(wi, []):
                in_port = (
                    (cand_w[:, 0] >= ps0)
                    & (cand_w[:, 0] <= ps1)
                    & (cand_w[:, 1] >= pz0)
                    & (cand_w[:, 1] <= pz1)
                )
                cand_w = cand_w[~in_port]
            if len(cand_w) == 0:
                continue
            if np.any(w_mask):
                exist_sz = np.column_stack([s_b[w_mask], base_pts[w_mask, 2]])
                d_w, _ = cKDTree(exist_sz).query(cand_w, k=1)
                cand_w = cand_w[d_w > (0.8 * grid_step_m)]
            if len(cand_w) == 0:
                continue
            w_add = np.column_stack(
                [
                    a_w[0] + cand_w[:, 0] * t_w[0],
                    a_w[1] + cand_w[:, 0] * t_w[1],
                    cand_w[:, 1],
                ]
            )
            new_pts.append(w_add)
            new_cols.append(np.tile(w_col, (len(w_add), 1)))
            new_nrms.append(np.tile(np.array([[n_in[0], n_in[1], 0.0]], dtype=float), (len(w_add), 1)))
    if new_pts:
        all_pts = np.vstack([base_pts, *new_pts]) if len(base_pts) > 0 else np.vstack(new_pts)
        all_cols = np.vstack([base_cols, *new_cols]) if len(base_cols) > 0 else np.vstack(new_cols)
        all_nrms = np.vstack([base_nrms, *new_nrms]) if len(base_nrms) > 0 else np.vstack(new_nrms)
    else:
        if np.all(keep_shell):
            return work
        all_pts = base_pts
        all_cols = base_cols
        all_nrms = base_nrms
    if len(all_pts) > VISUAL_POINT_CLOUD_MAX:
        all_pts = all_pts[:VISUAL_POINT_CLOUD_MAX]
        all_cols = all_cols[:VISUAL_POINT_CLOUD_MAX]
        all_nrms = all_nrms[:VISUAL_POINT_CLOUD_MAX]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(all_pts)
    if has_cols or len(new_cols) > 0:
        out.colors = o3d.utility.Vector3dVector(np.clip(all_cols, 0.0, 1.0))
    out.normals = o3d.utility.Vector3dVector(all_nrms)
    return out


def inpaint_small_structural_holes(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None = None,
    grid_step_m: float | None = None,
    max_hole_radius_m: float | None = None,
    *,
    _normals_already_oriented: bool = False,
) -> o3d.geometry.PointCloud:
    """Detect and fill small interior pits/holes (radius <= max_hole_radius_m) on structural walls and floor."""
    if pcd is None or len(pcd.points) < 50 or not isinstance(layout, dict):
        return o3d.geometry.PointCloud(pcd) if pcd is not None else o3d.geometry.PointCloud()

    xy = layout_xy_polygon(layout)
    height_m = float(layout_height_m(layout))
    L_char = _compute_room_l_char(layout, xy=xy, height_m=height_m)
    step = max(0.008 * L_char if grid_step_m is None else float(grid_step_m), 1e-4)
    max_r = max(step * 1.5, (0.115 * L_char) if max_hole_radius_m is None else float(max_hole_radius_m))
    max_hole_area = float(np.pi * (max_r ** 2) * 1.25)
    wall_band_tol = 0.032 * L_char

    if _normals_already_oriented and pcd.has_normals() and len(pcd.normals) == len(pcd.points):
        work = o3d.geometry.PointCloud(pcd)
    else:
        work = _assign_or_orient_room_normals(pcd, layout)
    if len(xy) < 4:
        return work
    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return work
    except Exception:
        return work

    from scipy import ndimage
    from scipy.spatial import cKDTree

    pts = np.asarray(work.points, dtype=float)
    has_cols = work.has_colors() and len(work.colors) == len(pts)
    cols = np.asarray(work.colors, dtype=float) if has_cols else np.full((len(pts), 3), 0.82, dtype=float)
    nrms = (
        np.asarray(work.normals, dtype=float)
        if (work.has_normals() and len(work.normals) == len(pts))
        else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(pts), 1))
    )
    n_walls = len(xy)

    portals_by_wall: dict[int, list[tuple[float, float, float, float]]] = {}
    for p in layout.get("portals") or []:
        if not isinstance(p, dict):
            continue
        w_idx = p.get("wall_index")
        if w_idx is None or not (0 <= int(w_idx) < n_walls):
            continue
        wi = int(w_idx)
        s0 = float(p.get("offset_along_wall_m", 0.0))
        s1 = s0 + float(p.get("width_m", 0.9))
        z0 = float(p.get("sill_height_m", 0.0))
        z1 = z0 + float(p.get("height_m", 2.1))
        portals_by_wall.setdefault(wi, []).append((s0, s1, z0, z1))

    new_pts: list[np.ndarray] = []
    new_cols: list[np.ndarray] = []
    new_nrms: list[np.ndarray] = []
    struct_close = np.ones((3, 3), dtype=bool)

    def _find_small_holes_2d(
        u_obs: np.ndarray,
        v_obs: np.ndarray,
        span_u: float,
        span_v: float,
    ) -> np.ndarray:
        nu = max(4, int(np.ceil(span_u / step)))
        nv = max(4, int(np.ceil(span_v / step)))
        iu = np.clip(np.floor(u_obs / step).astype(np.int32), 0, nu - 1)
        iv = np.clip(np.floor(v_obs / step).astype(np.int32), 0, nv - 1)
        occ = np.zeros((nv, nu), dtype=bool)
        occ[iv, iu] = True
        # Close 1-cell sampling/aliasing gaps before finding enclosed interior holes
        occ_closed = ndimage.binary_closing(occ, structure=struct_close)
        filled = ndimage.binary_fill_holes(occ_closed)
        hole_raw = filled & (~occ_closed)
        if not np.any(hole_raw):
            return np.zeros((0, 2), dtype=float)
        labels, n_comp = ndimage.label(hole_raw)
        if n_comp <= 0:
            return np.zeros((0, 2), dtype=float)
        counts = np.bincount(labels.ravel())
        max_cells = max(1, int(np.ceil(max_hole_area / (step * step))))
        valid_ids = np.flatnonzero(( np.arange(len(counts)) >= 1 ) & (counts <= max_cells))
        if len(valid_ids) == 0:
            return np.zeros((0, 2), dtype=float)
        hole_mask = np.isin(labels, valid_ids)
        # Dilate by 1 cell to recover rim cells eroded by occ_closed, excluding originally occupied cells
        hole_mask = ndimage.binary_dilation(hole_mask, structure=struct_close) & (~occ)
        iv_h, iu_h = np.nonzero(hole_mask)
        if len(iu_h) == 0:
            return np.zeros((0, 2), dtype=float)
        u_cand = np.clip((iu_h + 0.5) * step, 0.0, span_u)
        v_cand = np.clip((iv_h + 0.5) * step, 0.0, span_v)
        return np.column_stack([u_cand, v_cand])

    # 1. Inpaint small holes on each structural wall segment
    for wi in range(n_walls):
        a_w = np.asarray(xy[wi], dtype=float)
        b_w = np.asarray(xy[(wi + 1) % n_walls], dtype=float)
        t_w, _, n_in, l_w = _wall_outward_inward_normals_2d(
            a_w, b_w, xy, poly=poly, L_char=L_char
        )
        if l_w < 0.08 * L_char:
            continue
        rel = pts[:, :2] - a_w
        s_all = rel @ t_w
        d_perp = np.abs(rel @ n_in)
        wall_mask = (
            (d_perp <= wall_band_tol)
            & (s_all >= -0.012 * L_char)
            & (s_all <= l_w + 0.012 * L_char)
            & (pts[:, 2] >= -0.01 * height_m)
            & (pts[:, 2] <= height_m + 0.01 * height_m)
        )
        if int(np.count_nonzero(wall_mask)) < 40:
            continue
        s_obs = np.clip(s_all[wall_mask], 0.0, l_w)
        z_obs = np.clip(pts[wall_mask, 2], 0.0, height_m)
        c_obs = cols[wall_mask]
        cand_sz = _find_small_holes_2d(s_obs, z_obs, l_w, height_m)
        if len(cand_sz) == 0:
            continue
        for ps0, ps1, pz0, pz1 in portals_by_wall.get(wi, []):
            in_portal = (
                (cand_sz[:, 0] >= ps0)
                & (cand_sz[:, 0] <= ps1)
                & (cand_sz[:, 1] >= pz0)
                & (cand_sz[:, 1] <= pz1)
            )
            cand_sz = cand_sz[~in_portal]
        if len(cand_sz) == 0:
            continue
        obs_sz = np.column_stack([s_obs, z_obs])
        tree_w = cKDTree(obs_sz)
        k_use = min(4, len(obs_sz))
        dists, idxs = tree_w.query(cand_sz, k=k_use)
        if k_use == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        keep = (dists[:, 0] >= 0.55 * step) & (dists[:, 0] <= max_r + step)
        if not np.any(keep):
            continue
        cand_sz = cand_sz[keep]
        dists = dists[keep]
        idxs = idxs[keep]
        w_idw = 1.0 / np.maximum(dists, 1e-4)
        w_idw /= np.sum(w_idw, axis=1, keepdims=True)
        c_fill = np.sum(c_obs[idxs] * w_idw[:, :, None], axis=1)
        w_pts = np.column_stack([
            a_w[0] + cand_sz[:, 0] * t_w[0],
            a_w[1] + cand_sz[:, 0] * t_w[1],
            cand_sz[:, 1],
        ])
        new_pts.append(w_pts)
        new_cols.append(c_fill)
        new_nrms.append(np.tile(np.array([[n_in[0], n_in[1], 0.0]], dtype=float), (len(w_pts), 1)))

    # 2. Inpaint small holes on the floor plane (z = 0.0)
    floor_mask = np.abs(pts[:, 2]) <= wall_band_tol
    if int(np.count_nonzero(floor_mask)) >= 40:
        f_xy = pts[floor_mask, :2]
        f_cols = cols[floor_mask]
        x_min, y_min = np.min(xy, axis=0)
        x_max, y_max = np.max(xy, axis=0)
        span_x = float(x_max - x_min)
        span_y = float(y_max - y_min)
        if span_x >= 0.08 * L_char and span_y >= 0.08 * L_char:
            u_f = np.clip(f_xy[:, 0] - x_min, 0.0, span_x)
            v_f = np.clip(f_xy[:, 1] - y_min, 0.0, span_y)
            cand_uv = _find_small_holes_2d(u_f, v_f, span_x, span_y)
            if len(cand_uv) > 0:
                cand_xy = np.column_stack([cand_uv[:, 0] + x_min, cand_uv[:, 1] + y_min])
                in_poly = np.asarray(contains_xy(poly, cand_xy[:, 0], cand_xy[:, 1]), dtype=bool)
                cand_xy = cand_xy[in_poly]
                if len(cand_xy) > 0:
                    tree_f = cKDTree(f_xy)
                    k_f = min(4, len(f_xy))
                    dists_f, idxs_f = tree_f.query(cand_xy, k=k_f)
                    if k_f == 1:
                        dists_f = dists_f[:, None]
                        idxs_f = idxs_f[:, None]
                    keep_f = (dists_f[:, 0] >= 0.55 * step) & (dists_f[:, 0] <= max_r + step)
                    if np.any(keep_f):
                        cand_xy = cand_xy[keep_f]
                        dists_f = dists_f[keep_f]
                        idxs_f = idxs_f[keep_f]
                        w_f = 1.0 / np.maximum(dists_f, 1e-4)
                        w_f /= np.sum(w_f, axis=1, keepdims=True)
                        c_f_fill = np.sum(f_cols[idxs_f] * w_f[:, :, None], axis=1)
                        f_pts = np.column_stack([cand_xy, np.zeros(len(cand_xy), dtype=float)])
                        new_pts.append(f_pts)
                        new_cols.append(c_f_fill)
                        new_nrms.append(np.tile(np.array([[0.0, 0.0, 1.0]], dtype=float), (len(f_pts), 1)))

    if not new_pts:
        return work

    all_pts = np.vstack([pts, *new_pts])
    all_cols = np.vstack([cols, *new_cols])
    all_nrms = np.vstack([nrms, *new_nrms])
    if len(all_pts) > VISUAL_POINT_CLOUD_MAX:
        all_pts = all_pts[:VISUAL_POINT_CLOUD_MAX]
        all_cols = all_cols[:VISUAL_POINT_CLOUD_MAX]
        all_nrms = all_nrms[:VISUAL_POINT_CLOUD_MAX]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(all_pts)
    if has_cols:
        out.colors = o3d.utility.Vector3dVector(np.clip(all_cols, 0.0, 1.0))
    out.normals = o3d.utility.Vector3dVector(all_nrms)
    return out


def build_poisson_mesh_from_cloud(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None = None,
    depth: int = 8,
) -> o3d.geometry.TriangleMesh:
    """Build a watertight triangle mesh using Poisson Surface Reconstruction."""
    empty = o3d.geometry.TriangleMesh()
    if len(pcd.points) < 100:
        return empty

    # Voxel downsample to uniform density (~1.5cm)
    pcd_ds = pcd.voxel_down_sample(0.015)
    if len(pcd_ds.points) < 50:
        pcd_ds = o3d.geometry.PointCloud(pcd)

    # Estimate normals
    pcd_ds.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30)
    )

    # Orient normals towards room center if layout is known
    xy = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2))
    h = float(layout_height_m(layout)) if isinstance(layout, dict) else float(DEFAULT_HEIGHT_M)
    if len(xy) >= 4:
        center = np.array([float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1])), h / 2.0])
        pcd_ds.orient_normals_towards_camera_location(center)
    elif isinstance(layout, dict) and "room" in layout:
        w = float(layout.get("room", {}).get("width_m", 2.0))
        d = float(layout.get("room", {}).get("depth_m", 1.5))
        center = np.array([w / 2.0, d / 2.0, h / 2.0])
        pcd_ds.orient_normals_towards_camera_location(center)
    else:
        pcd_ds.orient_normals_consistent_tangent_plane(k=15)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_ds, depth=depth, n_threads=1
    )
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return empty

    # Structural-aware density trimming: protect layout wall/floor/ceiling planes from 5% density erosion
    densities = np.asarray(densities)
    if len(densities) == len(mesh.vertices):
        v_poisson = np.asarray(mesh.vertices, dtype=float)
        is_structural = np.zeros(len(v_poisson), dtype=bool)
        if len(xy) >= 4:
            rx_min, ry_min = np.min(xy, axis=0) - 0.045
            rx_max, ry_max = np.max(xy, axis=0) + 0.045
            in_xy = (
                (v_poisson[:, 0] >= rx_min)
                & (v_poisson[:, 0] <= rx_max)
                & (v_poisson[:, 1] >= ry_min)
                & (v_poisson[:, 1] <= ry_max)
            )
            is_structural |= in_xy & ((np.abs(v_poisson[:, 2]) <= 0.045) | (np.abs(v_poisson[:, 2] - h) <= 0.045))
            n_w = len(xy)
            z_ok = (v_poisson[:, 2] >= -0.045) & (v_poisson[:, 2] <= h + 0.045)
            for wi in range(n_w):
                p0 = np.asarray(xy[wi], dtype=float)
                p1 = np.asarray(xy[(wi + 1) % n_w], dtype=float)
                seg = p1 - p0
                seg_len = float(np.hypot(seg[0], seg[1]))
                if seg_len <= 1e-4:
                    continue
                t_hat = seg / seg_len
                n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)
                rel = v_poisson[:, :2] - p0
                s_val = rel @ t_hat
                d_val = np.abs(rel @ n_hat)
                is_structural |= z_ok & (s_val >= -0.03) & (s_val <= seg_len + 0.03) & (d_val <= 0.045)
        q_struct = float(np.quantile(densities, 0.005))
        q_non_struct = float(np.quantile(densities, 0.05))
        remove_mask = np.where(is_structural, densities < q_struct, densities < q_non_struct)
        mesh.remove_vertices_by_mask(remove_mask)

    # Crop to room bounding box with margin
    margin = float(ROOM_CROP_MARGIN_M)
    p_pts = np.asarray(pcd_ds.points)
    p_min = p_pts.min(axis=0) if len(p_pts) else np.zeros(3)
    p_max = p_pts.max(axis=0) if len(p_pts) else np.ones(3)
    min_x = min(float(xy[:, 0].min()), p_min[0]) if len(xy) >= 4 else p_min[0]
    max_x = max(float(xy[:, 0].max()), p_max[0]) if len(xy) >= 4 else p_max[0]
    min_y = min(float(xy[:, 1].min()), p_min[1]) if len(xy) >= 4 else p_min[1]
    max_y = max(float(xy[:, 1].max()), p_max[1]) if len(xy) >= 4 else p_max[1]
    min_b = np.array([min_x - margin, min_y - margin, -0.05])
    max_b = np.array([max_x + margin, max_y + margin, max(h, p_max[2]) + 0.05])
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_b, max_bound=max_b)
    mesh = mesh.crop(bbox)

    # Module 5.3: 3*sigma (0.03m) polygon clipping to remove Poisson interpolation bubbles in non-convex L-notches
    if len(xy) >= 4 and len(mesh.vertices) > 0:
        try:
            from shapely.vectorized import contains as _contains_mesh_xy

            poly_clip = Polygon(xy)
            if not poly_clip.is_valid:
                poly_clip = poly_clip.buffer(0)
            if not poly_clip.is_empty:
                v_arr = np.asarray(mesh.vertices)
                inside_poly = _contains_mesh_xy(poly_clip.buffer(0.03), v_arr[:, 0], v_arr[:, 1])
                if int(np.count_nonzero(inside_poly)) >= 50:
                    mesh.remove_vertices_by_mask(~inside_poly)
        except Exception:
            pass

    # Clean degenerate artifacts
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()

    # Post-crop structural planar snapping (within 0.035m, alpha=0.80, excluding obstacles & portals)
    # followed by Taubin smoothing (3 iterations) with obstacle vertex restoration (Spec B.2.3).
    if len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
        v_pre = np.asarray(mesh.vertices, dtype=float).copy()
        obs_mask = _compute_obstacle_mask_xyz(v_pre, layout, wall_inset_m=0.025)
        v_snap = v_pre.copy()
        if len(xy) >= 4 and len(v_snap) > 0:
            non_obs = ~obs_mask if len(obs_mask) == len(v_snap) else np.ones(len(v_snap), dtype=bool)
            n_w = len(xy)
            portals_by_wall: dict[int, list[tuple[float, float, float, float]]] = {}
            if isinstance(layout, dict):
                for p in layout.get("portals") or []:
                    if not isinstance(p, dict):
                        continue
                    w_idx = p.get("wall_index")
                    if w_idx is None or not (0 <= int(w_idx) < n_w):
                        continue
                    s0 = float(p.get("offset_along_wall_m", 0.0))
                    s1 = s0 + float(p.get("width_m", 0.9))
                    z0 = float(p.get("sill_height_m", 0.0))
                    z1 = z0 + float(p.get("height_m", 2.1))
                    portals_by_wall.setdefault(int(w_idx), []).append((s0, s1, z0, z1))
            for wi in range(n_w):
                p0 = np.asarray(xy[wi], dtype=float)
                p1 = np.asarray(xy[(wi + 1) % n_w], dtype=float)
                seg = p1 - p0
                seg_len = float(np.hypot(seg[0], seg[1]))
                if seg_len <= 1e-4:
                    continue
                t_hat = seg / seg_len
                n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)
                rel = v_snap[:, :2] - p0
                s_val = rel @ t_hat
                signed_d = rel @ n_hat
                in_portal = np.zeros(len(v_snap), dtype=bool)
                for s0, s1, z0, z1 in portals_by_wall.get(wi, []):
                    in_portal |= (
                        (s_val >= s0 - 0.02)
                        & (s_val <= s1 + 0.02)
                        & (v_snap[:, 2] >= z0 - 0.02)
                        & (v_snap[:, 2] <= z1 + 0.02)
                    )
                in_w = (
                    non_obs
                    & (~in_portal)
                    & (s_val >= -0.02)
                    & (s_val <= seg_len + 0.02)
                    & (v_snap[:, 2] >= 0.02)
                    & (v_snap[:, 2] <= h - 0.02)
                    & (np.abs(signed_d) <= 0.035)
                )
                if np.any(in_w):
                    abs_d_w = np.abs(signed_d[in_w])
                    t_w = np.clip((abs_d_w - 0.020) / max(0.035 - 0.020, 1e-6), 0.0, 1.0)
                    w_w = 0.80 * (np.cos(0.5 * np.pi * t_w) ** 2)
                    v_snap[in_w, :2] -= (w_w * signed_d[in_w])[:, None] * n_hat[None, :]
            in_fl = non_obs & (np.abs(v_snap[:, 2]) <= 0.035)
            if np.any(in_fl):
                abs_z_f = np.abs(v_snap[in_fl, 2])
                t_f = np.clip((abs_z_f - 0.020) / max(0.035 - 0.020, 1e-6), 0.0, 1.0)
                w_f = 0.80 * (np.cos(0.5 * np.pi * t_f) ** 2)
                v_snap[in_fl, 2] *= 1.0 - w_f
            in_cl = non_obs & (np.abs(v_snap[:, 2] - h) <= 0.035)
            if np.any(in_cl):
                dz_c = v_snap[in_cl, 2] - h
                t_c = np.clip((np.abs(dz_c) - 0.020) / max(0.035 - 0.020, 1e-6), 0.0, 1.0)
                w_c = 0.80 * (np.cos(0.5 * np.pi * t_c) ** 2)
                v_snap[in_cl, 2] -= w_c * dz_c
            mesh.vertices = o3d.utility.Vector3dVector(v_snap)
        try:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
        except Exception:
            pass
        v_post = np.asarray(mesh.vertices, dtype=float).copy()
        if len(v_post) == len(v_pre) and np.any(obs_mask):
            v_post[obs_mask] = v_pre[obs_mask]
            mesh.vertices = o3d.utility.Vector3dVector(v_post)

    # Ensure vertex normals are computed
    mesh.compute_vertex_normals()

    # If triangle count exceeds 150,000, simplify down to 120,000 to keep it lightweight (> 80,000)
    if len(mesh.triangles) > 150000:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=120000)
        mesh.compute_vertex_normals()

    return mesh


def _rectify_non_vggt_framed_cloud(
    pcd: o3d.geometry.PointCloud,
    layout: dict,
    margin_m: float | None = None,
) -> o3d.geometry.PointCloud:
    """Clean framed visual point cloud using a single pass of statistical outlier removal
    and layout polygon cropping. Does NOT duplicate crop/SOR passes or hallucinate fixtures."""
    work = o3d.geometry.PointCloud(pcd)
    if len(work.points) < 50 or not isinstance(layout, dict):
        return work
    cleaned = remove_visual_outliers(work)
    if margin_m is None:
        return crop_to_layout_polygon(cleaned, layout)
    return crop_to_layout_polygon(cleaned, layout, margin_m=float(margin_m))


def build_commercial_dollhouse_cloud(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None,
    wall_rim_thickness_m: float | None = None,
    *,
    _normals_already_oriented: bool = False,
) -> o3d.geometry.PointCloud:
    """Build commercial isometric cutaway dollhouse point cloud (Pillar 3.3).

    Features:
    - Scale-equivariant ceiling cut at z_cut = min(H_room - min(0.25, 0.12*H_room), 0.78*H_room)
    - 7 cm (0.032*H_room) exterior wall shell at d_perp = +w_rim along outward wall normal n_out
    - Wall-top rim cap closing d_perp in [0, w_rim] at z = z_cut with upward normal [0, 0, 1]
    - Boolean portal cutouts on inner & outer wall shells plus 4 orthogonal jamb return planes
    - Baked analytic cavity/contact ambient occlusion along room and fixture creases
    - Preserves and assigns unit surface normals (nx, ny, nz) for all points
    """
    if pcd is None or len(pcd.points) == 0:
        return o3d.geometry.PointCloud()

    height_m = float(layout_height_m(layout)) if isinstance(layout, dict) else float(DEFAULT_HEIGHT_M)
    if not np.isfinite(height_m) or height_m <= 0.2:
        height_m = float(DEFAULT_HEIGHT_M)

    z_cut = min(height_m - min(0.25, 0.12 * height_m), 0.78 * height_m)
    w_rim = float(wall_rim_thickness_m) if wall_rim_thickness_m is not None else (0.032 * height_m)
    w_rim = max(0.01, float(w_rim))

    xy = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2), dtype=np.float64)
    L_char = _compute_room_l_char(layout, xy=xy, height_m=height_m)

    base_pcd = pcd if _normals_already_oriented else _assign_or_orient_room_normals(pcd, layout)
    pts = np.asarray(base_pcd.points, dtype=np.float64)
    cols = (
        np.asarray(base_pcd.colors, dtype=np.float64).copy()
        if base_pcd.has_colors() and len(base_pcd.colors) == len(pts)
        else np.full((len(pts), 3), 0.82, dtype=np.float64)
    )
    nrms = (
        np.asarray(base_pcd.normals, dtype=np.float64).copy()
        if base_pcd.has_normals() and len(base_pcd.normals) == len(pts)
        else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(pts), 1))
    )

    keep_z = pts[:, 2] <= z_cut
    if not np.any(keep_z):
        keep_z = np.ones(len(pts), dtype=bool)
    pts = pts[keep_z].copy()
    cols = cols[keep_z].copy()
    nrms = nrms[keep_z].copy()

    if len(xy) < 3:
        out = o3d.geometry.PointCloud()
        out.points = o3d.utility.Vector3dVector(pts)
        out.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
        out.normals = o3d.utility.Vector3dVector(nrms)
        return out

    n_walls = len(xy)
    poly = Polygon(xy) if n_walls >= 3 else None
    raw_portals = (layout.get("portals") or []) if isinstance(layout, dict) else []
    portals: list[dict[str, float | int]] = []
    for p in raw_portals:
        if not isinstance(p, dict):
            continue
        w_raw = p.get("wall_index", p.get("wall_idx", None))
        if w_raw is None:
            continue
        try:
            w_idx_p = int(w_raw)
        except (TypeError, ValueError):
            continue
        if w_idx_p < 0 or w_idx_p >= n_walls:
            continue
        s0_p = float(p["s0"]) if "s0" in p else float(p.get("offset_along_wall_m", 0.0))
        s1_p = float(p["s1"]) if "s1" in p else (s0_p + float(p.get("width_m", 0.9)))
        z0_p = float(p["z0"]) if "z0" in p else float(p.get("sill_height_m", 0.0))
        z1_p = float(p["z1"]) if "z1" in p else (z0_p + float(p.get("height_m", 2.1)))
        portals.append({"wall_idx": w_idx_p, "s0": s0_p, "s1": s1_p, "z0": z0_p, "z1": z1_p})

    wall_band_tol = max(1e-4, 0.032 * L_char)

    # 1. Boolean portal cutouts on inner wall points
    if portals and len(pts) > 0:
        cut_mask = np.zeros(len(pts), dtype=bool)
        for p in portals:
            w_idx = int(p["wall_idx"])
            v0 = xy[w_idx]
            v1 = xy[(w_idx + 1) % n_walls]
            t_w, _, _, l_w = _wall_outward_inward_normals_2d(v0, v1, xy, poly=poly, L_char=L_char)
            if l_w <= 1e-4:
                continue
            s0 = float(p["s0"])
            s1 = float(p["s1"])
            z0 = float(p["z0"])
            z1 = float(p["z1"])
            rel = pts[:, :2] - v0[None, :]
            s_proj = rel @ t_w
            n_perp = np.array([-t_w[1], t_w[0]], dtype=np.float64)
            d_perp = np.abs(rel @ n_perp)
            in_portal = (
                (d_perp <= wall_band_tol * 1.25)
                & (s_proj >= s0)
                & (s_proj <= s1)
                & (pts[:, 2] >= z0)
                & (pts[:, 2] <= z1)
            )
            cut_mask |= in_portal
        if np.any(cut_mask):
            keep_inner = ~cut_mask
            pts = pts[keep_inner]
            cols = cols[keep_inner]
            nrms = nrms[keep_inner]

    # 2. Generate Exterior Wall Shell (d_perp = +w_rim), Wall-Top Rim Cap (z = z_cut), and Portal Jamb Returns
    rim_shade = np.array([235.0 / 255.0, 232.0 / 255.0, 226.0 / 255.0], dtype=np.float64)
    jamb_shade = np.array([225.0 / 255.0, 222.0 / 255.0, 216.0 / 255.0], dtype=np.float64)
    step_s = max(1e-4, 0.012 * L_char)
    step_z = max(1e-4, 0.014 * height_m)
    step_d = max(1e-4, w_rim / 5.0)

    # Adapt outer-wall shell / rim synthesis grid step proportionally to the input point cloud's average surface spacing
    perim_m = 0.0
    in_any_wall = np.zeros(len(pts), dtype=bool)
    for w_i in range(n_walls):
        va = xy[w_i]
        vb = xy[(w_i + 1) % n_walls]
        tw_i, _, _, lw_i = _wall_outward_inward_normals_2d(va, vb, xy, poly=poly, L_char=L_char)
        if lw_i <= 1e-4:
            continue
        perim_m += lw_i
        if len(pts) > 0:
            rel_i = pts[:, :2] - va[None, :]
            sp_i = rel_i @ tw_i
            np_i = np.array([-tw_i[1], tw_i[0]], dtype=np.float64)
            dp_i = np.abs(rel_i @ np_i)
            in_any_wall |= (dp_i <= wall_band_tol * 1.5) & (sp_i >= -0.02 * L_char) & (sp_i <= lw_i + 0.02 * L_char)
    n_wall_pts = int(np.count_nonzero(in_any_wall))
    poly_area = float(abs(poly.area)) if (poly is not None and not poly.is_empty) else float(L_char * L_char)
    total_room_area = max(perim_m * height_m + 2.0 * poly_area, 1e-4)
    wall_area_cut = max(perim_m * z_cut, 1e-4)
    s_global = float(np.sqrt(total_room_area / max(len(pcd.points), 1)))
    s_wall = float(np.sqrt(wall_area_cut / max(n_wall_pts, 1)))
    s_adapt = max(s_global, 1.35 * s_wall)
    step_s_shell = max(step_s, s_adapt)
    step_z_shell = max(step_z, s_adapt)
    step_d_shell = max(step_d, 0.5 * s_adapt)

    extra_pts_list: list[np.ndarray] = []
    extra_cols_list: list[np.ndarray] = []
    extra_nrms_list: list[np.ndarray] = []

    for w_idx in range(n_walls):
        v0 = xy[w_idx]
        v1 = xy[(w_idx + 1) % n_walls]
        t_w, n_out, n_in, l_w = _wall_outward_inward_normals_2d(v0, v1, xy, poly=poly, L_char=L_char)
        if l_w < 0.05 * L_char:
            continue

        wall_portals = [p for p in portals if int(p["wall_idx"]) == w_idx]

        # 2a. Exterior wall shell at d_perp = +w_rim along n_out for z in [0, z_cut]
        ns = max(2, int(np.ceil(l_w / step_s_shell)) + 1)
        nz = max(2, int(np.ceil(z_cut / step_z_shell)) + 1)
        s_vals = np.linspace(0.0, l_w, ns)
        z_vals = np.linspace(0.0, z_cut, nz)
        ss, zz = np.meshgrid(s_vals, z_vals, indexing="ij")
        ss_f = ss.ravel()
        zz_f = zz.ravel()

        if wall_portals:
            keep_ext = np.ones(len(ss_f), dtype=bool)
            for p in wall_portals:
                s0 = float(p["s0"])
                s1 = float(p["s1"])
                z0 = float(p["z0"])
                z1 = float(p["z1"])
                keep_ext &= ~((ss_f >= s0) & (ss_f <= s1) & (zz_f >= z0) & (zz_f <= z1))
            ss_f = ss_f[keep_ext]
            zz_f = zz_f[keep_ext]

        if len(ss_f) > 0:
            v0_ext = v0 + w_rim * n_out
            xy_ext = v0_ext[None, :] + ss_f[:, None] * t_w[None, :]
            pts_ext = np.column_stack([xy_ext, zz_f])
            cols_ext = np.tile(rim_shade, (len(pts_ext), 1))
            nrms_ext = np.tile(np.array([n_out[0], n_out[1], 0.0], dtype=np.float64), (len(pts_ext), 1))
            extra_pts_list.append(pts_ext)
            extra_cols_list.append(cols_ext)
            extra_nrms_list.append(nrms_ext)

        # 2b. Wall-top rim cap at z = z_cut spanning d_perp in [0, w_rim]
        nd_shell = max(2, int(np.ceil(w_rim / step_d_shell)) + 1)
        d_vals_shell = np.linspace(0.0, w_rim, nd_shell)
        ss_r, dd_r = np.meshgrid(s_vals, d_vals_shell, indexing="ij")
        ss_rf = ss_r.ravel()
        dd_rf = dd_r.ravel()

        if wall_portals:
            keep_rim = np.ones(len(ss_rf), dtype=bool)
            for p in wall_portals:
                s0 = float(p["s0"])
                s1 = float(p["s1"])
                z0 = float(p["z0"])
                z1 = float(p["z1"])
                if z0 <= z_cut <= z1:
                    keep_rim &= ~((ss_rf >= s0) & (ss_rf <= s1))
            ss_rf = ss_rf[keep_rim]
            dd_rf = dd_rf[keep_rim]

        if len(ss_rf) > 0:
            xy_rim = v0[None, :] + ss_rf[:, None] * t_w[None, :] + dd_rf[:, None] * n_out[None, :]
            pts_rim = np.column_stack([xy_rim, np.full(len(ss_rf), z_cut, dtype=np.float64)])
            cols_rim = np.tile(rim_shade, (len(pts_rim), 1))
            nrms_rim = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (len(pts_rim), 1))
            extra_pts_list.append(pts_rim)
            extra_cols_list.append(cols_rim)
            extra_nrms_list.append(nrms_rim)

        # 2c. Portal jamb return planes spanning d_perp in [0, w_rim]
        nd = max(2, int(np.ceil(w_rim / step_d)) + 1)
        d_vals = np.linspace(0.0, w_rim, nd)
        for p in wall_portals:
            s0 = float(np.clip(float(p["s0"]), 0.0, l_w))
            s1 = float(np.clip(float(p["s1"]), 0.0, l_w))
            if s1 <= s0 + 1e-3:
                continue
            z0 = float(max(0.0, float(p["z0"])))
            z1_raw = float(p["z1"])
            z1_cap = min(z1_raw, z_cut)
            if z1_cap <= z0 + 1e-3:
                continue

            nz_j = max(2, int(np.ceil((z1_cap - z0) / step_z)) + 1)
            z_j_vals = np.linspace(z0, z1_cap, nz_j)
            dd_j, zz_j = np.meshgrid(d_vals, z_j_vals, indexing="ij")
            dd_jf = dd_j.ravel()
            zz_jf = zz_j.ravel()

            # Left vertical jamb at s = s0 (normal +t_w pointing into portal opening)
            xy_jl = v0[None, :] + s0 * t_w[None, :] + dd_jf[:, None] * n_out[None, :]
            pts_jl = np.column_stack([xy_jl, zz_jf])
            nrm_jl = np.tile(np.array([t_w[0], t_w[1], 0.0], dtype=np.float64), (len(pts_jl), 1))
            extra_pts_list.append(pts_jl)
            extra_cols_list.append(np.tile(jamb_shade, (len(pts_jl), 1)))
            extra_nrms_list.append(nrm_jl)

            # Right vertical jamb at s = s1 (normal -t_w pointing into portal opening)
            xy_jr = v0[None, :] + s1 * t_w[None, :] + dd_jf[:, None] * n_out[None, :]
            pts_jr = np.column_stack([xy_jr, zz_jf])
            nrm_jr = np.tile(np.array([-t_w[0], -t_w[1], 0.0], dtype=np.float64), (len(pts_jr), 1))
            extra_pts_list.append(pts_jr)
            extra_cols_list.append(np.tile(jamb_shade, (len(pts_jr), 1)))
            extra_nrms_list.append(nrm_jr)

            # Horizontal sill / lintel jambs spanning s in [s0, s1], d_perp in [0, w_rim]
            ns_j = max(2, int(np.ceil((s1 - s0) / step_s)) + 1)
            s_j_vals = np.linspace(s0, s1, ns_j)
            ss_jh, dd_jh = np.meshgrid(s_j_vals, d_vals, indexing="ij")
            ss_jhf = ss_jh.ravel()
            dd_jhf = dd_jh.ravel()
            xy_jh = v0[None, :] + ss_jhf[:, None] * t_w[None, :] + dd_jhf[:, None] * n_out[None, :]

            if z0 > 0.01 * height_m:
                # Window sill jamb at z = z0 (normal +Z)
                pts_sill = np.column_stack([xy_jh, np.full(len(ss_jhf), z0, dtype=np.float64)])
                nrm_sill = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (len(pts_sill), 1))
                extra_pts_list.append(pts_sill)
                extra_cols_list.append(np.tile(jamb_shade, (len(pts_sill), 1)))
                extra_nrms_list.append(nrm_sill)

            if z1_raw <= z_cut:
                # Portal lintel/header jamb at z = z1_raw (normal -Z)
                pts_lintel = np.column_stack([xy_jh, np.full(len(ss_jhf), z1_raw, dtype=np.float64)])
                nrm_lintel = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float64), (len(pts_lintel), 1))
                extra_pts_list.append(pts_lintel)
                extra_cols_list.append(np.tile(jamb_shade, (len(pts_lintel), 1)))
                extra_nrms_list.append(nrm_lintel)

    # 3. Baked Analytic Cavity/Contact AO on interior points near floor-wall, wall-wall, and fixture creases
    if len(pts) > 0:
        sigma_ao = max(1e-3, 0.036 * height_m)
        eta_crease = 0.22
        d_floor = np.maximum(0.0, pts[:, 2])
        d_wall_min = np.full(len(pts), np.inf, dtype=np.float64)
        d_corner_min = np.full(len(pts), np.inf, dtype=np.float64)
        for w_idx in range(n_walls):
            v0 = xy[w_idx]
            v1 = xy[(w_idx + 1) % n_walls]
            t_w, _, _, l_w = _wall_outward_inward_normals_2d(v0, v1, xy, poly=poly, L_char=L_char)
            if l_w <= 1e-4:
                continue
            rel = pts[:, :2] - v0[None, :]
            s_proj = np.clip(rel @ t_w, 0.0, l_w)
            proj_xy = v0[None, :] + s_proj[:, None] * t_w[None, :]
            d_seg = np.linalg.norm(pts[:, :2] - proj_xy, axis=1)
            d_wall_min = np.minimum(d_wall_min, d_seg)
            d_corner = np.linalg.norm(pts[:, :2] - v0[None, :], axis=1)
            d_corner_min = np.minimum(d_corner_min, d_corner)

        # Crease distance: distance to floor-wall edge, vertical wall-wall corner edge, or obstacle base contact perimeter
        d_floor_wall = np.hypot(d_floor, d_wall_min)
        d_edge = np.minimum(d_floor_wall, d_corner_min)
        obstacles = (layout.get("obstacles") or []) if isinstance(layout, dict) else []
        for obs in obstacles:
            if not isinstance(obs, dict):
                continue
            bmin = obs.get("bbox_min")
            bmax = obs.get("bbox_max")
            if (
                not isinstance(bmin, (list, tuple))
                or not isinstance(bmax, (list, tuple))
                or len(bmin) < 3
                or len(bmax) < 3
            ):
                continue
            try:
                ox0, oy0, oz0 = float(bmin[0]), float(bmin[1]), max(0.0, float(bmin[2]))
                ox1, oy1, _ = float(bmax[0]), float(bmax[1]), float(bmax[2])
            except (TypeError, ValueError):
                continue
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            dx_out = np.maximum(0.0, np.maximum(ox0 - pts[:, 0], pts[:, 0] - ox1))
            dy_out = np.maximum(0.0, np.maximum(oy0 - pts[:, 1], pts[:, 1] - oy1))
            d_in_xy = np.minimum(
                np.minimum(pts[:, 0] - ox0, ox1 - pts[:, 0]),
                np.minimum(pts[:, 1] - oy0, oy1 - pts[:, 1]),
            )
            d_perim_xy = np.where((dx_out > 0.0) | (dy_out > 0.0), np.hypot(dx_out, dy_out), np.maximum(0.0, d_in_xy))
            d_obs_crease = np.hypot(d_perim_xy, pts[:, 2] - oz0)
            d_edge = np.minimum(d_edge, d_obs_crease)

        i_ao = 1.0 - eta_crease * np.exp(-(d_edge ** 2) / (2.0 * (sigma_ao ** 2)))
        cols = np.clip(cols * i_ao[:, None], 0.0, 1.0)

    if extra_pts_list:
        pts = np.vstack([pts] + extra_pts_list) if len(pts) > 0 else np.vstack(extra_pts_list)
        cols = np.vstack([cols] + extra_cols_list) if len(cols) > 0 else np.vstack(extra_cols_list)
        nrms = np.vstack([nrms] + extra_nrms_list) if len(nrms) > 0 else np.vstack(extra_nrms_list)

    n_len = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = np.where(n_len > 1e-6, nrms / np.maximum(n_len, 1e-6), np.array([[0.0, 0.0, 1.0]]))

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts)
    out.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
    out.normals = o3d.utility.Vector3dVector(nrms)
    return out


def fuse_complementary_vggt_and_tsdf_clouds(
    pcd_vggt: o3d.geometry.PointCloud,
    pcd_tsdf: o3d.geometry.PointCloud,
    layout: dict | None = None,
    d_min: float = 0.015,
    d_max: float = 0.035,
) -> o3d.geometry.PointCloud:
    """Complementary fusion of primary VGGT point cloud and dToF-anchored TSDF point cloud (Module 5.2).

    Retains 100% of VGGT points and supplements genuine sensor-backed TSDF points only in
    under-sampled gaps (d_NN >= d_min) with smooth C0 boundary blending in [d_min, d_max).
    """
    if pcd_vggt is None or len(pcd_vggt.points) < 100:
        return pcd_tsdf if pcd_tsdf is not None else o3d.geometry.PointCloud()
    if pcd_tsdf is None or len(pcd_tsdf.points) < 100:
        return pcd_vggt

    pts_v = np.asarray(pcd_vggt.points, dtype=np.float64)
    cols_v = (
        np.asarray(pcd_vggt.colors, dtype=np.float64)
        if pcd_vggt.has_colors() and len(pcd_vggt.colors) == len(pts_v)
        else np.full((len(pts_v), 3), 0.82, dtype=np.float64)
    )
    pts_t = np.asarray(pcd_tsdf.points, dtype=np.float64)
    cols_t = (
        np.asarray(pcd_tsdf.colors, dtype=np.float64)
        if pcd_tsdf.has_colors() and len(pcd_tsdf.colors) == len(pts_t)
        else np.full((len(pts_t), 3), 0.80, dtype=np.float64)
    )

    from scipy.spatial import cKDTree

    tree_v = cKDTree(pts_v)
    d_nn, idx_nn = tree_v.query(pts_t, k=1)

    # Harmonize TSDF RGB gain at the boundary band [0.008m, 0.035m]
    bnd_mask = (d_nn >= 0.008) & (d_nn <= float(d_max))
    if int(np.count_nonzero(bnd_mask)) >= 50:
        c_v_bnd = np.clip(cols_v[idx_nn[bnd_mask]], 0.05, 0.95)
        c_t_bnd = np.clip(cols_t[bnd_mask], 0.05, 0.95)
        gain_t = np.clip(np.median(c_v_bnd / c_t_bnd, axis=0), 0.82, 1.22)
        cols_t = np.clip(cols_t * gain_t[None, :], 0.0, 1.0)

    # Gate TSDF gap candidates to genuine structural wall/floor bands or supported regions
    xy = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2))
    h_m = float(layout_height_m(layout)) if isinstance(layout, dict) else float(DEFAULT_HEIGHT_M)
    struct_ok = (pts_t[:, 2] <= 0.04) | (pts_t[:, 2] >= h_m - 0.04) | (d_nn <= 0.14)
    mid_z_t = (pts_t[:, 2] > 0.04) & (pts_t[:, 2] < h_m - 0.04)
    exterior_blocked = np.zeros(len(pts_t), dtype=bool)
    wall_skin_blocked = np.zeros(len(pts_t), dtype=bool)
    if len(xy) >= 4:
        poly_xy = Polygon(xy)
        if poly_xy.is_valid:
            poly_buf = poly_xy.buffer(0.008)
            exterior_blocked = mid_z_t & (~contains_xy(poly_buf, pts_t[:, 0], pts_t[:, 1]))

        edges: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]] = []
        for i_w in range(len(xy)):
            a_w = xy[i_w]
            b_w = xy[(i_w + 1) % len(xy)]
            dw = b_w - a_w
            lw = float(np.hypot(dw[0], dw[1]))
            if lw <= 0.05:
                continue
            tw = dw / lw
            nw = np.array([-tw[1], tw[0]], dtype=np.float64)
            edges.append((a_w, lw, tw, nw))
            rel = pts_t[:, :2] - a_w
            s_proj = rel @ tw
            d_perp = np.abs(rel @ nw)
            struct_ok |= (s_proj >= -0.02) & (s_proj <= lw + 0.02) & (d_perp <= 0.065)

        if edges and np.any(mid_z_t):
            mid_idx_t = np.flatnonzero(mid_z_t & (~exterior_blocked))
            if len(mid_idx_t) > 0:
                pts_mid_t = pts_t[mid_idx_t]
                best_edge_idx = np.full(len(mid_idx_t), -1, dtype=np.int64)
                best_d_perp = np.full(len(mid_idx_t), 0.090 + 1e-9, dtype=np.float64)
                best_s_proj = np.zeros(len(mid_idx_t), dtype=np.float64)
                for e_idx, (a_w, lw, tw, nw) in enumerate(edges):
                    rel_t = pts_mid_t[:, :2] - a_w
                    s_t = rel_t @ tw
                    d_t = np.abs(rel_t @ nw)
                    m_e = (s_t >= -0.02) & (s_t <= lw + 0.02) & (d_t <= 0.090) & (d_t < best_d_perp)
                    if np.any(m_e):
                        best_edge_idx[m_e] = e_idx
                        best_d_perp[m_e] = d_t[m_e]
                        best_s_proj[m_e] = s_t[m_e]

                mid_v_mask = (pts_v[:, 2] > 0.04) & (pts_v[:, 2] < h_m - 0.04)
                pts_mid_v = pts_v[mid_v_mask]
                cell_sz = 0.035
                if len(pts_mid_v) > 0:
                    for e_idx, (a_w, lw, tw, nw) in enumerate(edges):
                        m_t_e = best_edge_idx == e_idx
                        if not np.any(m_t_e):
                            continue
                        rel_v = pts_mid_v[:, :2] - a_w
                        s_v = rel_v @ tw
                        d_v = np.abs(rel_v @ nw)
                        m_v_e = (s_v >= -0.02) & (s_v <= lw + 0.02) & (d_v <= 0.035)
                        if not np.any(m_v_e):
                            continue
                        sb_v = np.floor(s_v[m_v_e] / cell_sz).astype(np.int64)
                        zb_v = np.floor(pts_mid_v[m_v_e, 2] / cell_sz).astype(np.int64)
                        occ_cells = set(zip(sb_v.tolist(), zb_v.tolist()))
                        occ_nbr = {
                            (sb + ds, zb + dz)
                            for sb, zb in occ_cells
                            for ds in (-1, 0, 1)
                            for dz in (-1, 0, 1)
                        }
                        sb_t = np.floor(best_s_proj[m_t_e] / cell_sz).astype(np.int64)
                        zb_t = np.floor(pts_mid_t[m_t_e, 2] / cell_sz).astype(np.int64)
                        dp_t = best_d_perp[m_t_e]
                        blk_local = np.array(
                            [
                                ((sb, zb) in occ_cells) or (dp > 0.020 and (sb, zb) in occ_nbr)
                                for sb, zb, dp in zip(sb_t.tolist(), zb_t.tolist(), dp_t.tolist())
                            ],
                            dtype=bool,
                        )
                        wall_skin_blocked[mid_idx_t[m_t_e]] = blk_local

    keep_gap = (d_nn >= float(d_min)) & struct_ok & (~exterior_blocked) & (~wall_skin_blocked)
    if not np.any(keep_gap):
        return pcd_vggt

    gap_idx = np.flatnonzero(keep_gap)
    d_gap = d_nn[gap_idx]
    nn_v = pts_v[idx_nn[gap_idx]]
    q_gap = pts_t[gap_idx].copy()
    c_gap = cols_t[gap_idx].copy()

    # Smooth C0 transition in [d_min, d_max)
    in_trans = d_gap < float(d_max)
    if np.any(in_trans):
        alpha = np.clip((d_gap[in_trans] - float(d_min)) / max(float(d_max - d_min), 1e-4), 0.0, 1.0)
        q_gap[in_trans] = (1.0 - alpha[:, None]) * nn_v[in_trans] + alpha[:, None] * q_gap[in_trans]
        c_gap[in_trans] = (1.0 - alpha[:, None]) * cols_v[idx_nn[gap_idx[in_trans]]] + alpha[:, None] * c_gap[in_trans]

    # Downsample TSDF gap supplement to 5mm grid so density matches VGGT without bloating point count
    p_ds = o3d.geometry.PointCloud()
    p_ds.points = o3d.utility.Vector3dVector(q_gap)
    p_ds.colors = o3d.utility.Vector3dVector(c_gap)
    p_ds = p_ds.voxel_down_sample(0.005)
    if len(p_ds.points) == 0:
        return pcd_vggt

    fused_pts = np.vstack([pts_v, np.asarray(p_ds.points, dtype=np.float64)])
    fused_cols = np.vstack([cols_v, np.asarray(p_ds.colors, dtype=np.float64)])
    if len(fused_pts) > VISUAL_POINT_CLOUD_MAX:
        fused_pts = fused_pts[:VISUAL_POINT_CLOUD_MAX]
        fused_cols = fused_cols[:VISUAL_POINT_CLOUD_MAX]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(fused_pts)
    out.colors = o3d.utility.Vector3dVector(np.clip(fused_cols, 0.0, 1.0))
    return out


def _record_pre_inpaint_flatness(
    pcd: o3d.geometry.PointCloud,
    layout: dict | None,
    *,
    is_raw: bool = False,
) -> None:
    if not isinstance(layout, dict) or pcd is None or len(pcd.points) < 100:
        return
    try:
        from app.services.cad.quality import compute_plane_flatness_metrics

        fl = compute_plane_flatness_metrics(np.asarray(pcd.points, dtype=float), layout)
        if fl.get("evaluated_points", 0) <= 0:
            return
        fl_diag = layout.setdefault("diagnostics", {}).setdefault("plane_flatness", {})
        if is_raw:
            fl_diag["raw_within_3cm_ratio"] = fl["within_3cm_ratio"]
            fl_diag["raw_within_5cm_ratio"] = fl["within_5cm_ratio"]
            fl_diag["raw_median_plane_dist_m"] = fl["median_plane_dist_m"]
        else:
            for k, v in fl.items():
                fl_diag[k] = v
    except Exception:
        pass


def build_visual_clouds(
    mesh: o3d.geometry.TriangleMesh,
    layout: dict,
    gravity: np.ndarray | None,
    number_of_points: int | None = None,
    vggt_prior=None,
    precomputed_vggt_room: o3d.geometry.PointCloud | None = None,
    *,
    build_dollhouse: bool = True,
    inpaint_holes: bool = True,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    empty = o3d.geometry.PointCloud()
    if vggt_prior is not None and hasattr(vggt_prior, "prior"):
        vggt_prior = vggt_prior.prior
    has_tsdf_mesh = False
    if mesh is not None:
        if isinstance(mesh, o3d.geometry.PointCloud):
            has_tsdf_mesh = len(mesh.points) >= 500
        elif hasattr(mesh, "vertices"):
            has_tsdf_mesh = len(mesh.vertices) >= 500
    vggt_conf_ok = True
    if vggt_prior is not None:
        conf_v = getattr(vggt_prior, "confidence", None)
        if conf_v is not None and len(conf_v) > 0:
            vggt_conf_ok = float(np.mean(np.asarray(conf_v, dtype=float) > 1.05)) >= 0.50
    has_canon_frames = isinstance(layout, dict) and ("level_frame" in layout and "floorplan_frame" in layout)
    canon_crop_margin = 0.04 if has_canon_frames else float(ROOM_CROP_MARGIN_M)
    if (
        (
            precomputed_vggt_room is not None
            and len(precomputed_vggt_room.points) > 0
        )
        or (
            vggt_prior is not None
            and hasattr(vggt_prior, "points")
            and len(vggt_prior.points) >= 50
        )
    ) and (vggt_conf_ok or not has_tsdf_mesh):
        if precomputed_vggt_room is not None and len(precomputed_vggt_room.points) > 0:
            pcd_room = precomputed_vggt_room
        else:
            if mesh is None:
                ref_pts = None
            elif isinstance(mesh, o3d.geometry.PointCloud):
                ref_pts = np.asarray(mesh.points) if len(mesh.points) else None
            else:
                ref_pts = np.asarray(mesh.vertices) if len(mesh.vertices) else None
            pcd_room, _ = get_metric_vggt_cloud(
                vggt_prior, layout, gravity, reference_points=ref_pts
            )
        if len(pcd_room.points) > 0:
            already_reg_denoised = _is_registered_denoised_cloud(pcd_room, layout)
            cleaned = pcd_room
            if not already_reg_denoised:
                if len(cleaned.points) < 20_000:
                    cleaned = remove_visual_outliers(cleaned)
                diag_d = layout.get("diagnostics") if isinstance(layout, dict) else None
                fl_d = diag_d.get("plane_flatness") if isinstance(diag_d, dict) else None
                existing_raw_w5 = fl_d.get("raw_within_5cm_ratio") if isinstance(fl_d, dict) else None
                if existing_raw_w5 is None:
                    _record_pre_inpaint_flatness(cleaned, layout, is_raw=True)
                cleaned = register_cloud_wall_shells_to_layout(cleaned, layout)
                cleaned = denoise_planar_surfaces(cleaned, layout=layout)

            # Crop primary VGGT cloud BEFORE complementary fusion so exterior flyers never bleed
            cleaned = crop_to_layout_polygon(cleaned, layout, margin_m=canon_crop_margin)

            # Module 5.2: Complementary fusion with dToF-anchored TSDF cloud when canonical frames exist
            if has_tsdf_mesh and has_canon_frames:
                try:
                    sampled_t = sample_visual_cloud(mesh, number_of_points=220_000)
                    if len(sampled_t.points) >= 500:
                        framed_t = apply_layout_frames(sampled_t, layout, gravity)
                        cleaned_t = remove_visual_outliers(framed_t)
                        reg_t = register_cloud_wall_shells_to_layout(cleaned_t, layout)
                        denoised_t = denoise_planar_surfaces(reg_t, layout=layout)
                        cropped_t = crop_to_layout_polygon(denoised_t, layout, margin_m=canon_crop_margin)
                        diag_d = layout.get("diagnostics") if isinstance(layout, dict) else None
                        fl_d = diag_d.get("plane_flatness") if isinstance(diag_d, dict) else None
                        vggt_w5 = fl_d.get("raw_within_5cm_ratio") if isinstance(fl_d, dict) else None
                        post_reg_w5 = 0.0 if len(cleaned.points) < 100 else 1.0
                        if (
                            vggt_w5 is not None
                            and float(vggt_w5) < 0.25
                            and isinstance(layout, dict)
                            and len(cleaned.points) >= 100
                        ):
                            try:
                                from app.services.cad.quality import compute_plane_flatness_metrics

                                post_fl = compute_plane_flatness_metrics(
                                    np.asarray(cleaned.points, dtype=float), layout
                                )
                                if post_fl.get("evaluated_points", 0) > 0:
                                    post_reg_w5 = float(post_fl.get("within_5cm_ratio", 1.0))
                                else:
                                    post_reg_w5 = 0.0
                            except Exception:
                                post_reg_w5 = 1.0

                        fallback_to_tsdf = (
                            vggt_w5 is not None
                            and float(vggt_w5) < 0.25
                            and post_reg_w5 < 0.35
                            and len(cropped_t.points) >= 500
                        )
                        if fallback_to_tsdf:
                            _record_pre_inpaint_flatness(cleaned_t, layout, is_raw=True)
                            cleaned = cropped_t
                        else:
                            if vggt_w5 is None:
                                _record_pre_inpaint_flatness(cleaned_t, layout, is_raw=True)
                            cleaned = fuse_complementary_vggt_and_tsdf_clouds(
                                cleaned, cropped_t, layout=layout, d_min=0.015, d_max=0.035
                            )
                except Exception:
                    pass
            cropped = crop_to_layout_polygon(cleaned, layout, margin_m=canon_crop_margin)
            _record_pre_inpaint_flatness(cropped, layout, is_raw=False)
            if inpaint_holes:
                cropped = inpaint_small_structural_holes(cropped, layout=layout)
            cropped = _assign_or_orient_room_normals(cropped, layout)
            doll = (
                build_commercial_dollhouse_cloud(cropped, layout, _normals_already_oriented=True)
                if build_dollhouse
                else empty
            )
            return cropped, doll

    sample_n = number_of_points
    if sample_n is not None:
        try:
            if int(sample_n) >= 50_000:
                sample_n = min(VISUAL_POINT_CLOUD_MAX, int(sample_n) * 2)
        except (TypeError, ValueError):
            pass
    sampled = sample_visual_cloud(mesh, number_of_points=sample_n)
    if len(sampled.points) == 0:
        return empty, empty
    framed = apply_layout_frames(sampled, layout, gravity)
    _record_pre_inpaint_flatness(framed, layout, is_raw=True)
    reg_framed = register_cloud_wall_shells_to_layout(framed, layout)
    cropped = _rectify_non_vggt_framed_cloud(reg_framed, layout, margin_m=canon_crop_margin)
    cropped = denoise_planar_surfaces(cropped, layout=layout)
    _record_pre_inpaint_flatness(cropped, layout, is_raw=False)
    if inpaint_holes:
        cropped = inpaint_small_structural_holes(cropped, layout=layout)
    if number_of_points is not None:
        try:
            raw_target = int(number_of_points)
            target_n = min(raw_target, VISUAL_POINT_CLOUD_MAX) if raw_target < 100_000 else VISUAL_POINT_CLOUD_MAX
            if len(cropped.points) > target_n >= 1:
                rng = np.random.default_rng(42)
                keep_idx = rng.choice(len(cropped.points), size=target_n, replace=False)
                pts_c = np.asarray(cropped.points)[keep_idx]
                cols_c = np.asarray(cropped.colors)[keep_idx] if cropped.has_colors() else None
                nrms_c = (
                    np.asarray(cropped.normals)[keep_idx]
                    if cropped.has_normals() and len(cropped.normals) == len(cropped.points)
                    else None
                )
                cropped = o3d.geometry.PointCloud()
                cropped.points = o3d.utility.Vector3dVector(pts_c)
                if cols_c is not None:
                    cropped.colors = o3d.utility.Vector3dVector(cols_c)
                if nrms_c is not None:
                    cropped.normals = o3d.utility.Vector3dVector(nrms_c)
        except (TypeError, ValueError):
            pass
    cropped = _assign_or_orient_room_normals(cropped, layout)
    doll = (
        build_commercial_dollhouse_cloud(cropped, layout, _normals_already_oriented=True)
        if build_dollhouse
        else empty
    )
    return cropped, doll





