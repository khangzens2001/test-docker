import copy
import gc
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import open3d as o3d

from app.services.glb_export import write_triangle_mesh_glb

logger = logging.getLogger(__name__)

VOXEL_LENGTH = 0.02
SDF_TRUNC = 0.12
DEPTH_TRUNC = 25.0
RADIAL_GAMMA = 1.0
RADIAL_WEIGHT_TAU = 0.50
TSDF_RADIAL_WEIGHT_TAU = 0.35
QEM_TRIANGLE_LIMIT = 45000
HIGH_RES_QEM_TRIANGLE_LIMIT = 120000
POINT_CLOUD_SAMPLE_POINTS = 300000
ODOMETRY_RGB_MATCH_NS = 50_000_000
WHITEFLAT_RGB = (245, 245, 245)


def radial_confidence_weight(height: int, width: int, K: np.ndarray) -> np.ndarray:
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    r_max = 0.5 * np.sqrt(float(width) ** 2 + float(height) ** 2)
    r2 = (u - cx) ** 2 + (v - cy) ** 2
    weight = np.exp(-RADIAL_GAMMA * r2 / (r_max ** 2)).astype(np.float32)
    return weight


def apply_radial_gate(
    depth: np.ndarray, weight: np.ndarray, tau: float = RADIAL_WEIGHT_TAU
) -> np.ndarray:
    if weight.shape != depth.shape:
        raise ValueError("Radial gate shape mismatch.")
    out = np.asarray(depth, dtype=np.float32).copy()
    out[weight < float(tau)] = 0.0
    return out


def compute_depth_incidence_weight(
    depth: np.ndarray,
    K: np.ndarray,
    min_cos_theta: float = 0.18,
    max_rel_grad: float = 0.08,
) -> np.ndarray:
    """Compute per-pixel incidence-angle confidence weight in [0, 1] from depth surface normals.

    Pixels at extreme grazing angles (cos(theta_inc) < min_cos_theta) or across sharp depth
    discontinuity silhouettes (|grad(Z)| / Z > max_rel_grad) receive zero weight to prevent
    double-wall ghosting and flying-pixel sheets during TSDF integration.
    """
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        return np.ones_like(d, dtype=np.float32)
    fx = max(float(K[0, 0]), 1.0)
    fy = max(float(K[1, 1]), 1.0)
    valid = (d > 0.1) & np.isfinite(d)
    if not np.any(valid):
        return np.zeros_like(d, dtype=np.float32)

    d_safe = np.where(valid, d, 0.0)
    dz_dv, dz_du = np.gradient(d_safe)
    inv_z = np.where(valid, 1.0 / np.maximum(d_safe, 0.1), 0.0)

    # Normal-to-ray slope components in normalized camera coordinates
    sx = fx * dz_du * inv_z
    sy = fy * dz_dv * inv_z
    cos_inc = 1.0 / np.sqrt(1.0 + sx * sx + sy * sy)

    rel_grad = np.hypot(dz_du, dz_dv) * inv_z
    w_inc = np.clip((cos_inc - min_cos_theta) / max(1.0 - min_cos_theta, 1e-6), 0.0, 1.0)
    w_inc = np.where(
        (cos_inc >= min_cos_theta) & (rel_grad <= max_rel_grad) & valid,
        np.maximum(w_inc, 0.50),
        0.0,
    )
    # Preserve uniform synthetic depth maps (zero gradient everywhere) with unit weight
    if float(np.max( np.abs(dz_du) + np.abs(dz_dv) )) <= 1e-6:
        return np.where(valid, 1.0, 0.0).astype(np.float32)
    return w_inc.astype(np.float32)


def compute_pose_motion_factors(poses: list[np.ndarray]) -> list[float]:
    """Compute per-frame motion stability factor in (0, 1] from consecutive camera poses.

    Frames with high angular velocity (rotational jump > 0.08 rad between keyframes) or rapid
    translational jerk have a lower factor, tightening the peripheral/grazing gate during TSDF
    fusion to suppress motion-induced double-wall ghosting.
    """
    n = len(poses)
    if n <= 1:
        return [1.0] * n
    factors: list[float] = []
    for i in range(n):
        j = max(0, i - 1) if i > 0 else min(n - 1, 1)
        p_a = np.asarray(poses[j], dtype=float)
        p_b = np.asarray(poses[i], dtype=float)
        r_a = p_a[:3, :3]
        r_b = p_b[:3, :3]
        t_a = p_a[:3, 3]
        t_b = p_b[:3, 3]
        r_rel = r_a.T @ r_b
        tr_val = float(np.clip(0.5 * (np.trace(r_rel) - 1.0), -1.0, 1.0))
        rot_rad = float(np.arccos(tr_val))
        trans_m = float(np.linalg.norm(t_b - t_a))
        excess_rot = max(0.0, rot_rad - 0.08)
        excess_trans = max(0.0, trans_m - 0.25)
        f = float(np.exp(-1.5 * excess_rot - 1.0 * excess_trans))
        factors.append(float(np.clip(f, 0.35, 1.0)))
    return factors


def _mark_pgo_applied_in_metadata(session_dir: str) -> None:
    """Atomically marks `pgo_applied: True` in `pgo_metadata.json`, preserving existing keys."""
    import json

    meta_path = os.path.join(session_dir, "pgo_metadata.json")
    meta_tmp = meta_path + ".tmp"
    payload: dict = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                loaded = json.load(mf)
            if isinstance(loaded, dict):
                payload = dict(loaded)
        except Exception:
            payload = {}
    payload["pgo_applied"] = True
    try:
        with open(meta_tmp, "w", encoding="utf-8") as mf:
            json.dump(payload, mf)
        os.replace(meta_tmp, meta_path)
    except Exception:
        try:
            if os.path.isfile(meta_tmp):
                os.unlink(meta_tmp)
        except OSError:
            pass


def _decimate_if_needed(
    mesh: o3d.geometry.TriangleMesh, target_triangles: int = QEM_TRIANGLE_LIMIT
) -> o3d.geometry.TriangleMesh:
    if len(mesh.triangles) > int(target_triangles):
        mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=int(target_triangles)
        )
    return mesh


def _compute_layout_world_to_canon(
    layout: dict, gravity: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid transform (r_tot, t_tot) mapping world points into canonical layout frame."""
    from app.services.plane_segmentation import align_rotation, is_usable_gravity

    r_align = np.eye(3, dtype=float)
    grav_use = (
        gravity
        if (gravity is not None and is_usable_gravity(gravity))
        else layout.get("gravity_vector")
    )
    if grav_use is not None and is_usable_gravity(grav_use):
        g = np.asarray(grav_use, dtype=float).reshape(3)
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
            r_align = align_rotation(g / nrm)

    lf = layout.get("level_frame") if isinstance(layout.get("level_frame"), dict) else {}
    try:
        r_level = np.asarray(lf.get("rotation_3x3", np.eye(3)), dtype=float).reshape(3, 3)
        t_level = np.asarray(lf.get("translation", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    except (TypeError, ValueError):
        r_level = np.eye(3, dtype=float)
        t_level = np.zeros(3, dtype=float)

    r_fp = np.eye(3, dtype=float)
    t_fp = np.zeros(3, dtype=float)
    ff = layout.get("floorplan_frame") if isinstance(layout.get("floorplan_frame"), dict) else None
    if ff is not None:
        try:
            r2 = np.asarray(ff.get("rotation_2x2", np.eye(2)), dtype=float).reshape(2, 2)
            t2 = np.asarray(ff.get("translation_xy", [0.0, 0.0]), dtype=float).reshape(2)
            if float(np.linalg.det(r2)) > 0:
                r_fp[:2, :2] = r2
                t_fp[:2] = t2
        except (TypeError, ValueError):
            pass

    r_tot = r_fp @ r_level @ r_align
    t_tot = (r_fp @ t_level) + t_fp
    return r_tot, t_tot


def _resolve_layout_height(layout: dict | None, default_m: float = 2.4) -> float:
    """Resolve canonical room height in meters from layout metadata."""
    if not isinstance(layout, dict):
        return float(default_m)
    room_d = layout.get("room") if isinstance(layout.get("room"), dict) else {}
    walls = layout.get("walls")
    raw_h = (
        layout.get("height_m")
        or room_d.get("height_meters")
        or (
            walls[0].get("height_meters")
            if isinstance(walls, list) and walls and isinstance(walls[0], dict)
            else None
        )
        or default_m
    )
    try:
        h_val = float(raw_h)
        if np.isfinite(h_val) and h_val > 1e-6:
            return h_val
    except (TypeError, ValueError):
        pass
    return float(default_m)


def _characteristic_layout_length(
    layout: dict | None, pts_canon: np.ndarray | None = None
) -> float:
    """Return characteristic room length in meters from layout dimensions or canonical points."""
    span_x = 0.0
    span_y = 0.0
    h_l = 0.0
    if isinstance(layout, dict):
        verts_dict = layout.get("vertices")
        if isinstance(verts_dict, dict):
            v_rows = [
                [float(vc[0]), float(vc[1])]
                for vc in verts_dict.values()
                if isinstance(vc, (list, tuple, np.ndarray)) and len(vc) >= 2
            ]
            if len(v_rows) >= 3:
                span_xy = np.ptp(np.asarray(v_rows, dtype=np.float64), axis=0)
                span_x = float(span_xy[0])
                span_y = float(span_xy[1])
        h_l = _resolve_layout_height(layout, default_m=0.0)
    dims = [float(d) for d in (span_x, span_y, h_l) if np.isfinite(d) and d > 1e-6]
    if dims:
        return float(np.median(dims))
    if pts_canon is not None and len(pts_canon) >= 4:
        return max(float(np.median(np.ptp(pts_canon, axis=0))), 1e-3)
    return 2.0


def _resolve_sensor_gravity_rotation(
    poses: list[np.ndarray],
    cam_centers: np.ndarray,
    gravity: np.ndarray | None,
) -> np.ndarray:
    """Resolve world-to-level rotation purely from sensor gravity or camera-down + PCA."""
    from app.services.plane_segmentation import align_rotation, is_usable_gravity

    if gravity is not None and is_usable_gravity(gravity):
        g_vec = np.asarray(gravity, dtype=np.float64).reshape(3)
        g_nrm = float(np.linalg.norm(g_vec))
        if g_nrm > 1e-6:
            return align_rotation(g_vec / g_nrm)
    cam_down = np.mean([np.asarray(p, dtype=np.float64)[:3, 1] for p in poses], axis=0)
    c_cam = cam_centers - np.mean(cam_centers, axis=0)
    _, eigvecs_cam = np.linalg.eigh((c_cam.T @ c_cam) / float(max(len(c_cam), 1)))
    z_ax = eigvecs_cam[:, 0]
    if float(np.linalg.norm(cam_down)) > 1e-6 and float(np.dot(z_ax, cam_down)) < 0.0:
        z_ax = -z_ax
    return align_rotation(z_ax / max(float(np.linalg.norm(z_ax)), 1e-9))


def _estimate_horizontal_manhattan_frame(
    tn_g: np.ndarray, tri_areas: np.ndarray
) -> np.ndarray:
    """Estimate O(2)-equivariant 2x2 horizontal Manhattan rotation from triangle normals."""
    horiz = (np.abs(tn_g[:, 2]) <= 0.35) & (tri_areas > 1e-12)
    if int(np.count_nonzero(horiz)) < 16:
        return np.eye(2, dtype=np.float64)
    w_h = tri_areas[horiz]
    phi_h = np.arctan2(tn_g[horiz, 1], tn_g[horiz, 0])
    m4 = np.sum(w_h * np.exp(4j * phi_h))
    th0 = 0.25 * float(np.angle(m4)) if np.isfinite(m4) else 0.0
    best_th = th0
    best_score = -1.0
    for th in np.linspace(th0 - 0.09, th0 + 0.09, 41):
        ang = phi_h - float(th)
        score = float(np.sum(w_h * (np.cos(ang) ** 4 + np.sin(ang) ** 4)))
        if score > best_score:
            best_score = score
            best_th = float(th)
    c_th, s_th = float(np.cos(best_th)), float(np.sin(best_th))
    return np.array([[c_th, s_th], [-s_th, c_th]], dtype=np.float64)


def _pick_outermost_modal_peak(
    coords: np.ndarray,
    weights: np.ndarray,
    bin_w: float,
    sigma: float,
    side: str,
    min_peak_frac: float,
) -> float | None:
    """Pick the outermost Gaussian-smoothed area-weighted modal peak above threshold."""
    if len(coords) == 0:
        return None
    c_min = float(np.min(coords))
    c_max = float(np.max(coords))
    if not (np.isfinite(c_min) and np.isfinite(c_max)):
        return None
    if c_max - c_min <= 1e-6:
        return float(c_min)
    pad = max(3.0 * sigma, 2.0 * bin_w)
    lo_edge = c_min - pad
    hi_edge = c_max + pad
    n_bins = int(np.clip(np.ceil((hi_edge - lo_edge) / max(bin_w, 1e-6)), 3, 20000))
    edges = np.linspace(lo_edge, lo_edge + n_bins * bin_w, n_bins + 1)
    hist, _ = np.histogram(coords, bins=edges, weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sig_bins = max(sigma / max(bin_w, 1e-6), 0.5)
    rad = int(np.ceil(3.5 * sig_bins))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sig_bins) ** 2)
    ker /= np.sum(ker)
    smooth = np.convolve(hist, ker, mode="same")
    max_peak = float(np.max(smooth))
    if max_peak <= 1e-12:
        return None
    thresh = float(min_peak_frac) * max_peak
    is_peak = np.zeros(len(smooth), dtype=bool)
    if len(smooth) >= 3:
        is_peak[1:-1] = (
            (smooth[1:-1] >= smooth[:-2])
            & (smooth[1:-1] > smooth[2:])
            & (smooth[1:-1] >= thresh)
        )
    if len(smooth) >= 2:
        if smooth[0] > smooth[1] and smooth[0] >= thresh:
            is_peak[0] = True
        if smooth[-1] >= smooth[-2] and smooth[-1] >= thresh:
            is_peak[-1] = True
    peak_idxs = np.flatnonzero(is_peak)
    if len(peak_idxs) == 0:
        return float(centers[int(np.argmax(smooth))])
    return float(centers[int(peak_idxs[0] if side == "low" else peak_idxs[-1])])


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


def _points_in_polygon_2d(poly_buf, pts_xy: np.ndarray) -> np.ndarray:
    """Return boolean mask indicating whether 2D points lie inside a Shapely polygon."""
    if len(pts_xy) == 0:
        return np.zeros(0, dtype=bool)
    import shapely

    if hasattr(shapely, "contains_xy"):
        return np.asarray(shapely.contains_xy(poly_buf, pts_xy[:, 0], pts_xy[:, 1]), dtype=bool)
    from matplotlib.path import Path as MplPath

    geoms = list(poly_buf.geoms) if hasattr(poly_buf, "geoms") else [poly_buf]
    inside = np.zeros(len(pts_xy), dtype=bool)
    for g in geoms:
        if g.is_empty:
            continue
        ext_c = np.asarray(g.exterior.coords, dtype=np.float64)
        if len(ext_c) >= 3:
            inside |= MplPath(ext_c[:, :2]).contains_points(pts_xy[:, :2])
    return inside


def _build_layout_polygon_2d(layout: dict | None) -> tuple[object, np.ndarray, float]:
    """Build valid 2D canonical Shapely polygon, vertex array, and signed double area."""
    if not isinstance(layout, dict):
        return None, np.zeros((0, 2), dtype=np.float64), 0.0
    verts_dict = layout.get("vertices")
    walls_list = layout.get("walls")
    if not isinstance(verts_dict, dict) or not isinstance(walls_list, list):
        return None, np.zeros((0, 2), dtype=np.float64), 0.0

    ring_xy: list[list[float]] = []
    for w in walls_list:
        if not isinstance(w, dict):
            continue
        v_refs = w.get("joints") or w.get("vertices") or []
        if isinstance(v_refs, (list, tuple)) and len(v_refs) >= 1:
            vc = verts_dict.get(v_refs[0])
            if isinstance(vc, (list, tuple, np.ndarray)) and len(vc) >= 2:
                ring_xy.append([float(vc[0]), float(vc[1])])

    v_xy_list = [
        [float(vc[0]), float(vc[1])]
        for vc in verts_dict.values()
        if isinstance(vc, (list, tuple, np.ndarray)) and len(vc) >= 2
    ]
    v_xy_arr = np.asarray(v_xy_list, dtype=np.float64) if v_xy_list else np.zeros((0, 2), dtype=np.float64)

    signed_area2 = 0.0
    poly_c = None
    if len(ring_xy) >= 3:
        r_arr = np.asarray(ring_xy, dtype=np.float64)
        signed_area2 = float(
            np.sum(r_arr[:, 0] * np.roll(r_arr[:, 1], -1) - np.roll(r_arr[:, 0], -1) * r_arr[:, 1])
        )
        try:
            from shapely.geometry import Polygon as ShapelyPolygon

            poly_cand = ShapelyPolygon(ring_xy)
            if not poly_cand.is_valid:
                poly_cand = poly_cand.buffer(0)
            if poly_cand.is_valid and poly_cand.area > 1e-6:
                poly_c = poly_cand
        except Exception:
            poly_c = None
    return poly_c, v_xy_arr, signed_area2


def _extract_layout_canonical_segments(
    layout: dict | None, l_char: float
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None], object, np.ndarray]:
    """Extract canonical 2D wall segments (wall_idx, a, b, t_hat, n_in, len) with room-interior normals."""
    if not isinstance(layout, dict):
        return [], None, np.zeros((0, 2), dtype=np.float64)
    verts_dict = layout.get("vertices")
    walls_list = layout.get("walls")
    if not isinstance(verts_dict, dict) or not isinstance(walls_list, list) or not walls_list:
        return [], None, np.zeros((0, 2), dtype=np.float64)

    poly_c, v_xy_arr, signed_area2 = _build_layout_polygon_2d(layout)

    eps = max(1e-3 * max(float(l_char), 1e-3), 1e-4)
    min_seg_len = 1e-6 * max(float(l_char), 1e-3)
    segments: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None] = []
    for idx, w in enumerate(walls_list):
        if not isinstance(w, dict):
            segments.append(None)
            continue
        v_refs = w.get("joints") or w.get("vertices") or []
        if not isinstance(v_refs, (list, tuple)) or len(v_refs) < 2:
            segments.append(None)
            continue
        p_a = verts_dict.get(v_refs[0])
        p_b = verts_dict.get(v_refs[1])
        if (
            not isinstance(p_a, (list, tuple, np.ndarray))
            or not isinstance(p_b, (list, tuple, np.ndarray))
            or len(p_a) < 2
            or len(p_b) < 2
        ):
            segments.append(None)
            continue
        a_k = np.array([float(p_a[0]), float(p_a[1])], dtype=np.float64)
        b_k = np.array([float(p_b[0]), float(p_b[1])], dtype=np.float64)
        seg = b_k - a_k
        len_k = float(np.linalg.norm(seg))
        if not np.isfinite(len_k) or len_k <= min_seg_len:
            segments.append(None)
            continue
        t_k = seg / len_k
        n_cand = np.array([-t_k[1], t_k[0]], dtype=np.float64)
        n_in_k = n_cand if signed_area2 >= 0.0 else -n_cand
        if poly_c is not None:
            try:
                mid = 0.5 * (a_k + b_k)
                probes = np.array([mid + eps * n_cand, mid - eps * n_cand], dtype=np.float64)
                in_probes = _points_in_polygon_2d(poly_c, probes)
                if bool(in_probes[0]) and not bool(in_probes[1]):
                    n_in_k = n_cand
                elif bool(in_probes[1]) and not bool(in_probes[0]):
                    n_in_k = -n_cand
            except Exception:
                pass
        try:
            wall_idx = int(w.get("wall_index", idx))
        except (TypeError, ValueError):
            wall_idx = idx
        segments.append((wall_idx, a_k, b_k, t_k, n_in_k, len_k))
    return segments, poly_c, v_xy_arr


def _compute_parallel_wall_distances(
    segments: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None],
    l_char: float,
) -> tuple[list[float], float]:
    """Return per-wall nearest codirectional/anti-parallel wall gap and global min codirectional step."""
    min_sep = 0.04 * max(float(l_char), 1e-3)
    overlap_min = 1e-4 * max(float(l_char), 1e-3)
    n_w = len(segments)
    d_min_list = [np.inf] * n_w
    min_codir_step = np.inf

    for k, seg_k in enumerate(segments):
        if seg_k is None:
            continue
        _, a_k, _, t_k, n_in_k, len_k = seg_k
        for j, seg_j in enumerate(segments):
            if j == k or seg_j is None:
                continue
            _, a_j, b_j, _, n_in_j, _ = seg_j
            dot_n = float(np.dot(n_in_k, n_in_j))
            perp_sep = abs(float(np.dot(a_j - a_k, n_in_k)))
            if perp_sep <= min_sep:
                continue
            if dot_n > 0.85:
                d_min_list[k] = min(d_min_list[k], perp_sep)
                min_codir_step = min(min_codir_step, perp_sep)
            elif dot_n < -0.85:
                s_j0 = float(np.dot(a_j - a_k, t_k))
                s_j1 = float(np.dot(b_j - a_k, t_k))
                overlap = min(len_k, max(s_j0, s_j1)) - max(0.0, min(s_j0, s_j1))
                if overlap > overlap_min:
                    d_min_list[k] = min(d_min_list[k], perp_sep)
    return d_min_list, min_codir_step


def _compute_per_wall_safe_capture_radii(
    layout: dict,
    l_char: float,
    max_capture_ratio: float,
    min_m: float,
    max_m: float,
) -> list[float]:
    """Compute per-wall capture radii clamped by codirectional steps and narrow corridors."""
    segments, _, _ = _extract_layout_canonical_segments(layout, l_char)
    if not segments:
        return []
    r_base = float(np.clip(float(max_capture_ratio) * max(float(l_char), 1e-3), float(min_m), float(max_m)))
    d_min_list, _ = _compute_parallel_wall_distances(segments, l_char)
    radii: list[float] = []
    for seg_k, d_min_k in zip(segments, d_min_list):
        if seg_k is None:
            radii.append(0.0)
        elif np.isfinite(d_min_k):
            radii.append(max(0.0, min(r_base, 0.42 * float(d_min_k))))
        else:
            radii.append(max(0.0, r_base))
    return radii


def _build_layout_exclusion_masks(
    pts_c: np.ndarray,
    layout: dict,
    l_char: float,
) -> tuple[np.ndarray, dict[int, list[tuple[float, float, float, float]]]]:
    """Build obstacle AABB exclusion mask and portal span lookup in canonical layout coordinates."""
    is_obs = np.zeros(len(pts_c), dtype=bool)
    inset = 0.015 * l_char
    for obs in layout.get("obstacles", []) or []:
        if not isinstance(obs, dict):
            continue
        bmin = obs.get("bbox_min")
        bmax = obs.get("bbox_max")
        if (
            isinstance(bmin, (list, tuple, np.ndarray))
            and isinstance(bmax, (list, tuple, np.ndarray))
            and len(bmin) >= 3
            and len(bmax) >= 3
        ):
            is_obs |= (
                (pts_c[:, 0] >= float(bmin[0]) + inset)
                & (pts_c[:, 0] <= float(bmax[0]) - inset)
                & (pts_c[:, 1] >= float(bmin[1]) + inset)
                & (pts_c[:, 1] <= float(bmax[1]) - inset)
                & (pts_c[:, 2] >= float(bmin[2]) - 0.006 * l_char)
                & (pts_c[:, 2] <= float(bmax[2]) + 0.010 * l_char)
            )

    def _portal_float(p: dict, key: str, default: float) -> float:
        val = p.get(key)
        return float(default if val is None else val)

    portals_by_wall: dict[int, list[tuple[float, float, float, float]]] = {}
    for p in layout.get("portals", []) or []:
        if not isinstance(p, dict):
            continue
        w_idx = p.get("wall_index")
        if w_idx is None:
            w_idx = p.get("wall_idx")
        if w_idx is None:
            continue
        try:
            wi = int(w_idx)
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
        portals_by_wall.setdefault(wi, []).append((s0, s1, z0, z1))
    return is_obs, portals_by_wall


def _filter_discontinuous_recess_cells(
    valid_cell: np.ndarray,
    occupied_zero: np.ndarray,
    d_cell_grid: np.ndarray,
    jump_thresh: float,
    ramp_step_tol: float,
) -> np.ndarray:
    """Clear valid_cell entries whose offset jumps discontinuously without a continuous ramp."""
    from collections import deque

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


def reconcile_mesh_wall_bands_to_layout(
    mesh: o3d.geometry.TriangleMesh,
    layout: dict,
    gravity: np.ndarray | None,
    max_capture_ratio: float = 0.11,
) -> o3d.geometry.TriangleMesh:
    """Reconcile bowed/offset unoccupied wall-band sheets onto canonical layout walls pre-cull."""
    if (
        mesh is None
        or not isinstance(layout, dict)
        or len(mesh.vertices) == 0
        or len(mesh.triangles) == 0
    ):
        return mesh

    from scipy.ndimage import convolve

    work = copy.deepcopy(mesh)
    verts_w = np.asarray(work.vertices, dtype=np.float64)
    if not work.has_vertex_normals() or len(work.vertex_normals) != len(verts_w):
        work.compute_vertex_normals()
    norms_w = np.asarray(work.vertex_normals, dtype=np.float64)
    n_len = np.linalg.norm(norms_w, axis=1, keepdims=True)
    norms_w = np.where(n_len > 1e-12, norms_w / np.maximum(n_len, 1e-12), 0.0)

    r_tot, t_tot = _compute_layout_world_to_canon(layout, gravity)
    pts_c = (verts_w @ r_tot.T) + t_tot
    nrm_c = norms_w @ r_tot.T
    l_char = max(_characteristic_layout_length(layout, pts_c), 1e-3)
    h_lay = _resolve_layout_height(layout)

    segments, _, _ = _extract_layout_canonical_segments(layout, l_char)
    if not segments:
        return mesh
    r_caps = _compute_per_wall_safe_capture_radii(
        layout, l_char, max_capture_ratio, min_m=0.05, max_m=0.20
    )
    out_ratio = max(float(max_capture_ratio), min(0.14 * h_lay / max(l_char, 1e-3), 0.22))
    r_caps_out = _compute_per_wall_safe_capture_radii(
        layout,
        l_char,
        out_ratio,
        min_m=0.05,
        max_m=min(0.14 * h_lay, 0.38 * l_char),
    )
    is_obs, portals_by_wall = _build_layout_exclusion_masks(pts_c, layout, l_char)

    cell_m = float(np.clip(0.18 * l_char, 0.20, 0.45))
    zero_tol = max(0.022 * l_char, 0.035)
    mad_max = min(0.022 * l_char, 0.030)
    jump_thresh = max(0.045 * l_char, 0.075)
    ramp_step_tol = max(0.032 * l_char, 0.050)
    inlier_tol = max(0.030 * l_char, 0.040)
    corner_taper_w = 0.04 * l_char
    p_pad = max(0.010 * l_char, 0.02)
    smooth_kernel = np.array(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float64
    )

    n_pts = len(pts_c)
    best_abs_d = np.full(n_pts, np.inf, dtype=np.float64)
    best_shift_xy = np.zeros((n_pts, 2), dtype=np.float64)

    for seg_info, r_cap_k, r_out_raw in zip(segments, r_caps, r_caps_out):
        if seg_info is None or r_cap_k <= 1e-6:
            continue
        r_out_k = max(float(r_cap_k), float(r_out_raw))
        wall_idx, a_k, _, t_k, n_in_k, len_k = seg_info
        rel_xy = pts_c[:, :2] - a_k
        along = rel_xy @ t_k
        signed_d = rel_xy @ n_in_k
        nrm_dot = nrm_c[:, 0] * n_in_k[0] + nrm_c[:, 1] * n_in_k[1]

        in_portal = np.zeros(n_pts, dtype=bool)
        for s0, s1, z0, z1 in portals_by_wall.get(wall_idx, []):
            in_portal |= (
                (along >= s0 - p_pad)
                & (along <= s1 + p_pad)
                & (pts_c[:, 2] >= z0 - p_pad)
                & (pts_c[:, 2] <= z1 + p_pad)
            )

        cand_base = (
            (~is_obs)
            & (~in_portal)
            & (nrm_dot >= 0.72)
            & (along >= -0.02 * l_char)
            & (along <= len_k + 0.02 * l_char)
            & (pts_c[:, 2] >= -0.02 * h_lay)
            & (pts_c[:, 2] <= 1.02 * h_lay)
        )
        cand_band = cand_base & (signed_d >= -r_out_k) & (signed_d <= r_cap_k)
        idx_b = np.flatnonzero(cand_band)
        if len(idx_b) < 8:
            continue

        n_s = max(1, int(np.ceil(len_k / cell_m)))
        n_z = max(1, int(np.ceil(h_lay / cell_m)))
        ds = len_k / float(n_s)
        dz = h_lay / float(n_z)

        is_b = np.clip(np.floor(along[idx_b] / ds).astype(np.int64), 0, n_s - 1)
        iz_b = np.clip(np.floor(pts_c[idx_b, 2] / dz).astype(np.int64), 0, n_z - 1)
        flat_b = iz_b * n_s + is_b
        order_b = np.argsort(flat_b, kind="mergesort")
        flat_sorted = flat_b[order_b]
        idx_sorted = idx_b[order_b]
        uniq_cells, starts, counts = np.unique(
            flat_sorted, return_index=True, return_counts=True
        )

        d_cell_grid = np.zeros((n_z, n_s), dtype=np.float64)
        occupied_zero = np.zeros((n_z, n_s), dtype=bool)
        populated = np.zeros((n_z, n_s), dtype=bool)
        valid_cell = np.zeros((n_z, n_s), dtype=bool)

        for cid_flat, st, cnt in zip(uniq_cells, starts, counts):
            if int(cnt) < 8:
                continue
            iz = int(cid_flat) // n_s
            is_ = int(cid_flat) % n_s
            populated[iz, is_] = True
            d_vals = signed_d[idx_sorted[st : st + cnt]]
            if float(np.mean(np.abs(d_vals) <= zero_tol)) >= 0.20:
                occupied_zero[iz, is_] = True
                continue
            d_med = float(np.median(d_vals))
            local_mad = 1.4826 * float(np.median(np.abs(d_vals - d_med)))
            if local_mad <= mad_max and (-r_out_k <= d_med <= 0.60 * r_cap_k):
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

        num_s = convolve(np.where(valid_cell, d_cell_grid, 0.0), smooth_kernel, mode="constant", cval=0.0)
        den_s = convolve(valid_cell.astype(np.float64), smooth_kernel, mode="constant", cval=0.0)
        transition_cell = (~valid_cell) & (~recess_cleared) & (den_s > 1e-12)
        interp_cell = valid_cell | transition_cell
        d_smooth = np.where(interp_cell & (den_s > 1e-12), num_s / np.maximum(den_s, 1e-12), 0.0)

        in_cell = interp_cell[iz_b, is_b]
        idx_sub = idx_b[in_cell]
        if len(idx_sub) == 0:
            continue

        fs = along[idx_sub] / ds - 0.5
        s0 = np.clip(np.floor(fs).astype(np.int64), 0, n_s - 1)
        s1 = np.clip(s0 + 1, 0, n_s - 1)
        ws = np.clip(fs - s0, 0.0, 1.0)

        fz = pts_c[idx_sub, 2] / dz - 0.5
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

        diff_d = np.abs(signed_d[idx_sub] - d_hat)
        inlier_m = (
            has_w
            & (np.abs(signed_d[idx_sub]) > zero_tol)
            & (diff_d <= np.minimum(inlier_tol, 0.50 * np.abs(d_hat)))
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
        pts_reg = pts_c.copy()
        pts_reg[moved, :2] += best_shift_xy[moved]
        work.vertices = o3d.utility.Vector3dVector((pts_reg - t_tot) @ r_tot)
        work.compute_triangle_normals()
        work.compute_vertex_normals()
    return work


def _prune_tsdf_sensor_backfaces_and_envelope(
    mesh: o3d.geometry.TriangleMesh,
    poses: list[np.ndarray] | None,
    s5_world: np.ndarray | None,
    gravity: np.ndarray | None,
    layout: dict | None = None,
) -> o3d.geometry.TriangleMesh:
    """Cull TSDF outer back-skin and exterior noise strictly from sensor poses, normals, and s5."""
    if (
        mesh is None
        or poses is None
        or len(poses) < 8
        or len(mesh.triangles) < 200
        or len(mesh.vertices) == 0
    ):
        return mesh

    from scipy.spatial import cKDTree

    cam_centers = np.asarray(
        [np.asarray(p, dtype=np.float64)[:3, 3] for p in poses], dtype=np.float64
    )
    if not np.all(np.isfinite(cam_centers)):
        valid_p = np.all(np.isfinite(cam_centers), axis=1)
        if int(np.count_nonzero(valid_p)) < 8:
            return mesh
        cam_centers = cam_centers[valid_p]
        poses = [p for p, ok in zip(poses, valid_p) if ok]

    work = copy.deepcopy(mesh)

    # Stage A: Cull SDF_TRUNC Marching-Cubes outer back-skin & grazing hole-rim tunnels
    work.compute_triangle_normals()
    verts = np.asarray(work.vertices, dtype=np.float64)
    tris = np.asarray(work.triangles, dtype=np.int64)
    tn = np.asarray(work.triangle_normals, dtype=np.float64)
    tn = tn / np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-12)
    cent = np.mean(verts[tris], axis=1)

    k_sub = min(48, len(cam_centers))
    cam_sub = cam_centers[np.linspace(0, len(cam_centers) - 1, k_sub, dtype=np.int64)]
    kth = min(3, k_sub)
    n_tri = len(tris)
    drop_back = np.zeros(n_tri, dtype=bool)
    for start in range(0, n_tri, 16384):
        end = min(start + 16384, n_tri)
        diff = cam_sub[None, :, :] - cent[start:end, None, :]
        dist = np.linalg.norm(diff, axis=2, keepdims=True)
        u_to_cam = diff / np.maximum(dist, 1e-9)
        inc = np.sum(tn[start:end, None, :] * u_to_cam, axis=2)
        top3_inc = np.partition(inc, k_sub - kth, axis=1)[:, k_sub - kth]
        drop_back[start:end] = top3_inc < 0.18
    n_drop_back = int(np.count_nonzero(drop_back))
    if 0 < n_drop_back < int(0.65 * n_tri):
        work.remove_triangles_by_mask(drop_back)
        work.remove_unreferenced_vertices()

    if len(work.triangles) == 0 or len(work.vertices) == 0:
        return work

    if (
        isinstance(layout, dict)
        and len(layout.get("walls") or []) >= 4
        and isinstance(layout.get("vertices"), dict)
    ):
        v_xyz = np.asarray(work.vertices, dtype=np.float64)
        t_idx = np.asarray(work.triangles, dtype=np.int64)
        poly_c, v_xy_arr, _ = _build_layout_polygon_2d(layout)
        if len(v_xy_arr) >= 3 and len(t_idx) > 0:
            r_tot, t_tot = _compute_layout_world_to_canon(layout, gravity)
            pts_canon = (v_xyz @ r_tot.T) + t_tot
            l_char = max(_characteristic_layout_length(layout, pts_canon), 1e-3)
            h_lay = _resolve_layout_height(layout)
            pad_xy = float(np.clip(0.045 * l_char, 0.05, 0.12))
            segments, _, _ = _extract_layout_canonical_segments(layout, l_char)
            if segments:
                _, min_codir_step = _compute_parallel_wall_distances(segments, l_char)
                if np.isfinite(min_codir_step):
                    pad_xy = min(pad_xy, 0.45 * float(min_codir_step))
            pad_z = float(np.clip(0.030 * l_char, 0.04, 0.10))
            v_out_xy = None
            if poly_c is not None:
                try:
                    poly_buf = poly_c.buffer(pad_xy, join_style=2)
                    v_out_xy = ~_points_in_polygon_2d(poly_buf, pts_canon[:, :2])
                except Exception:
                    v_out_xy = None
            if v_out_xy is None:
                xy_min = np.min(v_xy_arr, axis=0)
                xy_max = np.max(v_xy_arr, axis=0)
                v_out_xy = (
                    (pts_canon[:, 0] < xy_min[0] - pad_xy)
                    | (pts_canon[:, 0] > xy_max[0] + pad_xy)
                    | (pts_canon[:, 1] < xy_min[1] - pad_xy)
                    | (pts_canon[:, 1] > xy_max[1] + pad_xy)
                )
            v_out_m = v_out_xy | (pts_canon[:, 2] < -pad_z) | (pts_canon[:, 2] > h_lay + pad_z)
            drop_env_m = np.any(v_out_m[t_idx], axis=1)
            n_drop_m = int(np.count_nonzero(drop_env_m))
            if 0 < n_drop_m < int(0.65 * len(t_idx)):
                work.remove_triangles_by_mask(drop_env_m)
                work.remove_unreferenced_vertices()
        return work

    # Stage B: Pure-sensor 3D orthogonal-junction structural envelope & wall-sheet rectification
    # (0% layout, 100% scale- and O(2)-equivariant)

    r_grav = _resolve_sensor_gravity_rotation(poses, cam_centers, gravity)
    work.compute_triangle_normals()
    work.compute_vertex_normals()
    verts = np.asarray(work.vertices, dtype=np.float64)
    tris = np.asarray(work.triangles, dtype=np.int64)
    tn_w = np.asarray(work.triangle_normals, dtype=np.float64)
    tn_w = tn_w / np.maximum(np.linalg.norm(tn_w, axis=1, keepdims=True), 1e-12)
    vn_w = np.asarray(work.vertex_normals, dtype=np.float64)
    vn_w = vn_w / np.maximum(np.linalg.norm(vn_w, axis=1, keepdims=True), 1e-12)
    v_tris = verts[tris]
    cent = np.mean(v_tris, axis=1)
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(v_tris[:, 1] - v_tris[:, 0], v_tris[:, 2] - v_tris[:, 0]), axis=1
    )

    cent_g = cent @ r_grav.T
    tn_g = tn_w @ r_grav.T
    z05, z95 = np.percentile(cent_g[:, 2], [5.0, 95.0])
    mid_prelim = (cent_g[:, 2] >= z05 + 0.10 * (z95 - z05)) & (
        cent_g[:, 2] <= z05 + 0.70 * (z95 - z05)
    )
    if int(np.count_nonzero(mid_prelim)) >= 64:
        r2_uv = _estimate_horizontal_manhattan_frame(tn_g[mid_prelim], tri_areas[mid_prelim])
    else:
        r2_uv = _estimate_horizontal_manhattan_frame(tn_g, tri_areas)

    r_tot_s = np.eye(3, dtype=np.float64)
    r_tot_s[:2, :2] = r2_uv
    r_sensor = r_tot_s @ r_grav

    verts_uvz = (verts @ r_sensor.T).copy()
    cent_uvz = cent @ r_sensor.T
    tn_uvz = tn_w @ r_sensor.T
    vn_uvz = vn_w @ r_sensor.T
    cam_uvz = cam_centers @ r_sensor.T
    s5_uvz = (
        np.asarray(s5_world, dtype=np.float64)[:, :3] @ r_sensor.T
        if s5_world is not None and len(s5_world) >= 64
        else None
    )

    L_diag = max(
        float(
            np.linalg.norm(
                np.percentile(cent_uvz[:, :2], 98.0, axis=0)
                - np.percentile(cent_uvz[:, :2], 2.0, axis=0)
            )
        ),
        1e-3,
    )
    bin_w = 0.003 * L_diag
    sigma = 0.005 * L_diag

    cam_z_med = float(np.median(cam_uvz[:, 2]))
    cam_z_min = float(np.min(cam_uvz[:, 2]))
    cam_z_max = float(np.max(cam_uvz[:, 2]))

    fl_mask = (tn_uvz[:, 2] >= 0.75) & (cent_uvz[:, 2] <= cam_z_med)
    z_lo = _pick_outermost_modal_peak(
        cent_uvz[fl_mask, 2], tri_areas[fl_mask], bin_w, sigma, "low", 0.55
    )
    if z_lo is None:
        z_lo = float(np.min(cent_uvz[:, 2]))
    z_lo = min(z_lo, cam_z_min)

    cl_mask = (tn_uvz[:, 2] <= -0.75) & (cent_uvz[:, 2] >= cam_z_med)
    z_hi = _pick_outermost_modal_peak(
        cent_uvz[cl_mask, 2], tri_areas[cl_mask], bin_w, sigma, "high", 0.55
    )
    if z_hi is None:
        z_hi = float(np.max(cent_uvz[:, 2]))
    z_hi = max(z_hi, cam_z_max)

    h_span = max(z_hi - z_lo, 1e-3)
    z_rel = (cent_uvz[:, 2] - z_lo) / h_span
    z_rel_v = (verts_uvz[:, 2] - z_lo) / h_span

    tol_s5 = 0.020 * L_diag
    s5_rel_z = ((s5_uvz[:, 2] - z_lo) / h_span) if s5_uvz is not None else None
    band_lo = (z_rel >= 0.06) & (z_rel <= 0.48)
    band_up = (z_rel > 0.48) & (z_rel <= 0.85)

    def _rectify_wall_side(ax: int, sign: float, side: str) -> float:
        dir_mask = (tn_uvz[:, ax] >= 0.72) if sign > 0.0 else (tn_uvz[:, ax] <= -0.72)
        m_lo = dir_mask & band_lo
        m_up = dir_mask & band_up
        p_lo = _pick_outermost_modal_peak(
            cent_uvz[m_lo, ax], tri_areas[m_lo], bin_w, sigma, side, 0.88
        )
        p_up = _pick_outermost_modal_peak(
            cent_uvz[m_up, ax], tri_areas[m_up], bin_w, sigma, side, 0.88
        )
        p_struct = p_lo
        if p_lo is not None and p_up is not None:
            gap = (p_lo - p_up) if side == "low" else (p_up - p_lo)
            if gap > 0.015 * L_diag:
                w_at_lo = dir_mask & (np.abs(cent_uvz[:, ax] - p_lo) <= tol_s5)
                a_lo_lo = float(np.sum(tri_areas[w_at_lo & band_lo]))
                a_up_lo = float(np.sum(tri_areas[w_at_lo & band_up]))
                if s5_uvz is not None and s5_rel_z is not None:
                    if a_lo_lo > 0.0 and a_up_lo <= 0.22 * a_lo_lo:
                        s5_midup = (s5_rel_z >= 0.45) & (s5_rel_z <= 0.85)
                        near_lo = np.abs(s5_uvz[:, ax] - p_lo) <= tol_s5
                        near_up = np.abs(s5_uvz[:, ax] - p_up) <= tol_s5
                        n_all_lo = int(np.count_nonzero(near_lo))
                        n_all_up = int(np.count_nonzero(near_up))
                        n_up_lo = int(np.count_nonzero(near_lo & s5_midup))
                        n_up_up = int(np.count_nonzero(near_up & s5_midup))
                        out_mask = (
                            (s5_uvz[:, ax] < (p_up - tol_s5))
                            if side == "low"
                            else (s5_uvz[:, ax] > (p_up + tol_s5))
                        )
                        n_out_up = int(np.count_nonzero(out_mask & s5_midup))
                        if (
                            n_all_lo > 0
                            and n_up_lo > 0
                            and n_all_up >= 0.63 * n_all_lo
                            and n_up_up >= 1.25 * n_up_lo
                            and n_out_up <= 0.45 * n_up_up
                        ):
                            p_struct = p_up
                else:
                    w_at_up = dir_mask & (np.abs(cent_uvz[:, ax] - p_up) <= tol_s5)
                    a_up_up = float(np.sum(tri_areas[w_at_up & band_up]))
                    if a_lo_lo > 0.0 and a_up_lo <= 0.15 * a_lo_lo and a_up_up >= 0.45 * a_lo_lo:
                        p_struct = p_up
        elif p_struct is None:
            p_struct = p_up
        if p_struct is None:
            p_struct = float(
                np.min(cent_uvz[:, ax]) if side == "low" else np.max(cent_uvz[:, ax])
            )
        p_modal = float(p_struct)
        cam_lim = float(
            np.min(cam_uvz[:, ax]) if side == "low" else np.max(cam_uvz[:, ax])
        )
        p_struct = min(p_struct, cam_lim) if side == "low" else max(p_struct, cam_lim)

        d_out = (
            (p_struct - verts_uvz[:, ax])
            if side == "low"
            else (verts_uvz[:, ax] - p_struct)
        )
        cand_v = (
            (z_rel_v >= 0.18)
            & (sign * vn_uvz[:, ax] >= 0.50)
            & (d_out > 0.0)
            & (d_out <= 0.12 * L_diag)
        )
        if np.any(cand_v):
            ext_out = fl_mask & (
                (cent_uvz[:, ax] < p_struct - 0.008 * L_diag)
                if side == "low"
                else (cent_uvz[:, ax] > p_struct + 0.008 * L_diag)
            )
            if int(np.count_nonzero(ext_out)) > 0:
                d_ext, _ = cKDTree(cent_uvz[ext_out, :2]).query(verts_uvz[cand_v, :2], k=1)
                clamp_idx = np.flatnonzero(cand_v)[d_ext > 0.025 * L_diag]
            else:
                clamp_idx = np.flatnonzero(cand_v)
            if len(clamp_idx) > 0:
                verts_uvz[clamp_idx, ax] = p_struct
        return float(p_struct), float(p_modal)

    u_lo, u_lo_modal = _rectify_wall_side(0, 1.0, "low")
    u_hi, u_hi_modal = _rectify_wall_side(0, -1.0, "high")
    v_lo, v_lo_modal = _rectify_wall_side(1, 1.0, "low")
    v_hi, v_hi_modal = _rectify_wall_side(1, -1.0, "high")

    ceil_clamp = (
        (vn_uvz[:, 2] <= -0.55)
        & (verts_uvz[:, 2] > z_hi)
        & ((verts_uvz[:, 2] - z_hi) <= 0.08 * L_diag)
    )
    if np.any(ceil_clamp):
        verts_uvz[ceil_clamp, 2] = z_hi

    work.vertices = o3d.utility.Vector3dVector(verts_uvz @ r_sensor)
    work.compute_triangle_normals()
    work.compute_vertex_normals()
    cent_uvz = np.mean(verts_uvz[tris], axis=1)

    def _expand_verified_protruding_wing(
        ax: int, sign: float, side: str, p_base: float, p_modal_ref: float
    ) -> float:
        dir_m = (tn_uvz[:, ax] >= 0.72) if sign > 0.0 else (tn_uvz[:, ax] <= -0.72)
        m_lo_w = dir_m & band_lo
        m_up_w = dir_m & band_up
        if not (np.any(m_lo_w) and np.any(m_up_w) and np.any(fl_mask) and np.any(cl_mask)):
            return p_base
        p_w_lo = _pick_outermost_modal_peak(cent_uvz[m_lo_w, ax], tri_areas[m_lo_w], bin_w, sigma, side, 0.12)
        p_w_up = _pick_outermost_modal_peak(cent_uvz[m_up_w, ax], tri_areas[m_up_w], bin_w, sigma, side, 0.12)
        if p_w_lo is None or p_w_up is None or abs(p_w_lo - p_w_up) > 0.020 * L_diag:
            return p_base
        p_cand = 0.5 * (p_w_lo + p_w_up)
        wing_len = (p_modal_ref - p_cand) if side == "low" else (p_cand - p_modal_ref)
        if wing_len <= 0.03 * L_diag:
            return p_base
        if (side == "low" and p_cand >= p_base) or (side == "high" and p_cand <= p_base):
            return p_base
        in_ext = (
            ((cent_uvz[:, ax] >= p_cand - tol_s5) & (cent_uvz[:, ax] <= p_modal_ref))
            if side == "low"
            else ((cent_uvz[:, ax] >= p_modal_ref) & (cent_uvz[:, ax] <= p_cand + tol_s5))
        )
        fl_ext_area = float(np.sum(tri_areas[fl_mask & in_ext]))
        cl_ext_area = float(np.sum(tri_areas[cl_mask & in_ext]))
        if fl_ext_area < 0.05 * float(np.sum(tri_areas[fl_mask])) or cl_ext_area < 0.05 * float(np.sum(tri_areas[cl_mask])):
            return p_base
        cam_entered = bool(
            np.any(cam_uvz[:, ax] < p_modal_ref - 0.03 * L_diag)
            if side == "low"
            else np.any(cam_uvz[:, ax] > p_modal_ref + 0.03 * L_diag)
        )
        s5_wing_ok = False
        if s5_uvz is not None and s5_rel_z is not None and len(s5_uvz) >= 20:
            s5_in_ext = (
                ((s5_uvz[:, ax] >= p_cand - tol_s5) & (s5_uvz[:, ax] <= p_modal_ref - tol_s5))
                if side == "low"
                else ((s5_uvz[:, ax] >= p_modal_ref + tol_s5) & (s5_uvz[:, ax] <= p_cand + tol_s5))
            )
            s5_mid_m = (s5_rel_z >= 0.25) & (s5_rel_z <= 0.85) & (np.abs(s5_uvz[:, ax] - p_cand) <= tol_s5)
            s5_fl_ext = s5_in_ext & (s5_rel_z <= 0.08)
            s5_cl_ext = s5_in_ext & (s5_rel_z >= 0.92)
            s5_wing_ok = (
                int(np.count_nonzero(s5_mid_m)) >= 8
                and int(np.count_nonzero(s5_fl_ext)) >= 4
                and int(np.count_nonzero(s5_cl_ext)) >= 4
            )
        elif s5_uvz is None:
            s5_wing_ok = True
        if not (cam_entered or s5_wing_ok):
            return p_base
        return float(min(p_base, p_cand) if side == "low" else max(p_base, p_cand))

    u_lo_env = _expand_verified_protruding_wing(0, 1.0, "low", u_lo, u_lo_modal)
    u_hi_env = _expand_verified_protruding_wing(0, -1.0, "high", u_hi, u_hi_modal)
    v_lo_env = _expand_verified_protruding_wing(1, 1.0, "low", v_lo, v_lo_modal)
    v_hi_env = _expand_verified_protruding_wing(1, -1.0, "high", v_hi, v_hi_modal)

    pad_uv = 0.016 * L_diag
    pad_z = 0.014 * L_diag
    v_out = (
        (verts_uvz[:, 0] < u_lo_env - pad_uv)
        | (verts_uvz[:, 0] > u_hi_env + pad_uv)
        | (verts_uvz[:, 1] < v_lo_env - pad_uv)
        | (verts_uvz[:, 1] > v_hi_env + pad_uv)
        | (verts_uvz[:, 2] < z_lo - pad_z)
        | (verts_uvz[:, 2] > z_hi + pad_z)
    )
    drop_env = np.any(v_out[tris], axis=1)

    if s5_uvz is not None and len(s5_uvz) >= 64:
        s5_pcd = o3d.geometry.PointCloud()
        s5_pcd.points = o3d.utility.Vector3dVector(np.vstack([s5_uvz, cam_uvz]))
        s5_ds = np.asarray(
            s5_pcd.voxel_down_sample(max(0.02 * L_diag, 1e-4)).points,
            dtype=np.float64,
        )
        if len(s5_ds) > 0:
            s5_xy_tree = cKDTree(s5_ds[:, :2])
            cam_xy_tree = cKDTree(cam_uvz[:, :2])
            d_s5_xy, _ = s5_xy_tree.query(cent_uvz[:, :2], k=1)
            d_cam_xy, _ = cam_xy_tree.query(cent_uvz[:, :2], k=1)
            drop_env |= (d_s5_xy > 0.070 * L_diag) & (d_cam_xy > 0.12 * L_diag)

    n_drop_env = int(np.count_nonzero(drop_env))
    if 0 < n_drop_env < int(0.65 * len(tris)):
        work.remove_triangles_by_mask(drop_env)
        work.remove_unreferenced_vertices()
    return work


def _compute_edge_smoothed_gate_normals(
    pts_world: np.ndarray,
    tris: np.ndarray,
    norms_world: np.ndarray,
) -> np.ndarray:
    """Smooth tiny Marching-Cubes vertex normals across non-macro-crease edges for gating."""
    norms_gate = norms_world / np.maximum(
        np.linalg.norm(norms_world, axis=1, keepdims=True), 1e-12
    )
    n_verts = len(pts_world)
    if len(tris) == 0:
        return norms_gate
    if n_verts < (1 << 31):
        e_a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]]).astype(np.uint64, copy=False)
        e_b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]]).astype(np.uint64, copy=False)
        keep = e_a != e_b
        e_a = e_a[keep]
        e_b = e_b[keep]
        lo = np.minimum(e_a, e_b)
        hi = np.maximum(e_a, e_b)
        packed = np.unique((lo << np.uint64(32)) | hi)
        u_e = (packed >> np.uint64(32)).astype(np.int64)
        v_e = (packed & np.uint64(0xFFFFFFFF)).astype(np.int64)
    else:
        all_edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        edges = np.unique(np.sort(all_edges, axis=1), axis=0)
        u_e = edges[:, 0]
        v_e = edges[:, 1]
        keep = u_e != v_e
        u_e = u_e[keep]
        v_e = v_e[keep]
    if len(u_e) == 0:
        return norms_gate

    v_t = pts_world[tris]
    tri_areas = 0.5 * np.linalg.norm(
        np.cross(v_t[:, 1] - v_t[:, 0], v_t[:, 2] - v_t[:, 0]), axis=1
    )
    vert_area = (
        np.bincount(tris[:, 0], weights=tri_areas, minlength=n_verts)
        + np.bincount(tris[:, 1], weights=tri_areas, minlength=n_verts)
        + np.bincount(tris[:, 2], weights=tri_areas, minlength=n_verts)
    )
    pos_area = vert_area[vert_area > 0.0]
    med_vert_area = float(np.median(pos_area)) if len(pos_area) > 0 else 0.0

    n_dot = np.abs(np.sum(norms_gate[u_e] * norms_gate[v_e], axis=1))
    macro_crease = (
        (n_dot < 0.25)
        & (vert_area[u_e] > 3.0 * med_vert_area)
        & (vert_area[v_e] > 3.0 * med_vert_area)
    )
    u_ok = u_e[~macro_crease]
    v_ok = v_e[~macro_crease]
    if len(u_ok) == 0:
        return norms_gate
    va_u = vert_area[u_ok]
    va_v = vert_area[v_ok]
    for _ in range(8):
        wn_v = va_v[:, None] * norms_gate[v_ok]
        wn_u = va_u[:, None] * norms_gate[u_ok]
        acc = vert_area[:, None] * norms_gate
        for c in range(3):
            acc[:, c] += np.bincount(u_ok, weights=wn_v[:, c], minlength=n_verts)
            acc[:, c] += np.bincount(v_ok, weights=wn_u[:, c], minlength=n_verts)
        norms_gate = acc / np.maximum(
            np.linalg.norm(acc, axis=1, keepdims=True), 1e-12
        )
    return norms_gate


def _prepare_layout_island_context(
    mesh: o3d.geometry.TriangleMesh,
    layout: dict | None,
    gravity: np.ndarray | None,
    verts: np.ndarray,
) -> dict | None:
    """Precompute canonical layout planes, buffered exterior polygon, and vertex normals."""
    if not isinstance(layout, dict) or not isinstance(layout.get("vertices"), dict) or not (layout.get("walls") or []):
        return None
    l_char = max(_characteristic_layout_length(layout), 1e-3)
    segments, poly_c, v_xy_arr = _extract_layout_canonical_segments(layout, l_char)
    valid_segs = [s for s in segments if s is not None]
    if not valid_segs:
        return None
    r_tot, t_tot = _compute_layout_world_to_canon(layout, gravity)
    h_lay = _resolve_layout_height(layout)
    r_supp = float(np.clip(0.045 * l_char, 0.05, 0.10))
    ext_tol = max(0.045 * l_char, 0.06)
    poly_ext = None
    if poly_c is not None:
        try:
            cand = poly_c.buffer(ext_tol, join_style=2)
            if cand.is_valid and not cand.is_empty:
                poly_ext = cand
        except Exception:
            poly_ext = None
    if mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(verts):
        v_norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    else:
        tmp_n = o3d.geometry.TriangleMesh(mesh.vertices, mesh.triangles)
        tmp_n.compute_vertex_normals()
        v_norms = np.asarray(tmp_n.vertex_normals, dtype=np.float64)
    return {
        "r_tot": r_tot,
        "t_tot": t_tot,
        "l_char": l_char,
        "h_lay": h_lay,
        "r_supp": r_supp,
        "ext_tol": ext_tol,
        "segments": valid_segs,
        "poly_ext": poly_ext,
        "v_xy_arr": v_xy_arr,
        "v_norms": v_norms,
    }


def _cluster_matches_canonical_layout(
    c_verts: np.ndarray,
    c_vert_idx: np.ndarray,
    ctx: dict,
) -> bool:
    """Return True if a disconnected cluster lies on canonical walls/ceiling inside buffered polygon."""
    r_tot = ctx["r_tot"]
    t_tot = ctx["t_tot"]
    l_char = ctx["l_char"]
    h_lay = ctx["h_lay"]
    r_supp = ctx["r_supp"]
    ext_tol = ctx["ext_tol"]

    c_verts_canon = (c_verts @ r_tot.T) + t_tot
    c_nrm_raw = ctx["v_norms"][c_vert_idx] @ r_tot.T
    cn_len = np.linalg.norm(c_nrm_raw, axis=1, keepdims=True)
    c_nrm_canon = np.where(cn_len > 1e-12, c_nrm_raw / np.maximum(cn_len, 1e-12), 0.0)

    poly_ext = ctx["poly_ext"]
    if poly_ext is not None:
        inside_ext = _points_in_polygon_2d(poly_ext, c_verts_canon[:, :2])
    elif len(ctx["v_xy_arr"]) >= 3:
        xy_min = np.min(ctx["v_xy_arr"], axis=0) - ext_tol
        xy_max = np.max(ctx["v_xy_arr"], axis=0) + ext_tol
        inside_ext = (
            (c_verts_canon[:, 0] >= xy_min[0])
            & (c_verts_canon[:, 0] <= xy_max[0])
            & (c_verts_canon[:, 1] >= xy_min[1])
            & (c_verts_canon[:, 1] <= xy_max[1])
        )
    else:
        inside_ext = np.ones(len(c_verts_canon), dtype=bool)
    outside_frac = float(np.mean(~inside_ext))
    if outside_frac > 0.12:
        return False

    supported = (np.abs(c_verts_canon[:, 2] - h_lay) <= r_supp) & (
        np.abs(c_nrm_canon[:, 2]) >= 0.65
    )
    z_ok = (c_verts_canon[:, 2] >= -0.03 * h_lay) & (c_verts_canon[:, 2] <= 1.03 * h_lay)
    s_pad = 0.03 * l_char
    for _, a_k, _, t_k, n_in_k, len_k in ctx["segments"]:
        rel_xy = c_verts_canon[:, :2] - a_k
        s_val = rel_xy @ t_k
        abs_d = np.abs(rel_xy @ n_in_k)
        cos_n = np.abs(c_nrm_canon[:, 0] * n_in_k[0] + c_nrm_canon[:, 1] * n_in_k[1])
        supported |= (
            z_ok
            & (abs_d <= r_supp)
            & (s_val >= -s_pad)
            & (s_val <= len_k + s_pad)
            & (cos_n >= 0.65)
        )
    return float(np.mean(supported)) >= 0.60


def _prune_disconnected_mesh_islands(
    mesh: o3d.geometry.TriangleMesh,
    min_area_ratio: float = 0.03,
    detached_area_ratio: float = 0.20,
    max_bridge_dist_m: float | None = None,
    max_median_dist_m: float | None = None,
    voxel_size: float = VOXEL_LENGTH,
    *,
    trajectory: np.ndarray | None = None,
    gravity: np.ndarray | None = None,
    layout: dict | None = None,
) -> o3d.geometry.TriangleMesh:
    """Remove disconnected floating TSDF mesh islands and detached mirror-ghost wall patches.

    Connected triangle clusters are evaluated relative to the primary room shell
    (largest surface-area cluster) with distance thresholds scaled by `voxel_size`:
    1. Tiny floating fragments (`area < min_area_ratio * main_area`) are pruned unless
       their vertices lie within `eff_bridge_dist_m` of the main shell with median
       distance `<= eff_tiny_med_dist_m`.
    2. Medium-sized detached islands (`area < detached_area_ratio * main_area`, such as
       virtual mirror-reflection walls floating behind a mirror plane) are pruned when
       they are spatially separated (`min_dist > eff_median_dist_m`) from the main room shell,
       unless preserved by floor-grounded unoccluded `trajectory` visitation.
    """
    if len(mesh.triangles) == 0 or len(mesh.vertices) == 0:
        return mesh

    from scipy.spatial import cKDTree

    v_len = max(float(voxel_size), 1e-3)
    eff_bridge_dist_m = float(max_bridge_dist_m) if max_bridge_dist_m is not None else max(0.06, 3.0 * v_len)
    eff_median_dist_m = float(max_median_dist_m) if max_median_dist_m is not None else max(0.15, 7.5 * v_len)
    eff_tiny_med_dist_m = max(0.12, 6.0 * v_len)

    tri_clusters, cluster_n_tris, cluster_area = mesh.cluster_connected_triangles()
    tri_clusters_arr = np.asarray(tri_clusters, dtype=np.int64)
    cluster_area_arr = np.asarray(cluster_area, dtype=np.float64)
    if len(cluster_area_arr) <= 1:
        return mesh

    main_cid = int(np.argmax(cluster_area_arr))
    main_area = float(cluster_area_arr[main_cid])
    if main_area <= 1e-9:
        return mesh

    tris = np.asarray(mesh.triangles)
    verts = np.asarray(mesh.vertices)
    order_c = np.argsort(tri_clusters_arr, kind="mergesort")
    sorted_cids = tri_clusters_arr[order_c]
    n_clusters = len(cluster_area_arr)
    all_cids = np.arange(n_clusters, dtype=sorted_cids.dtype)
    cid_starts = np.searchsorted(sorted_cids, all_cids, side="left")
    cid_ends = np.searchsorted(sorted_cids, all_cids, side="right")

    main_tris = tris[order_c[cid_starts[main_cid] : cid_ends[main_cid]]]
    main_vert_idx = np.unique(main_tris)
    if len(main_vert_idx) == 0:
        return mesh
    main_verts = verts[main_vert_idx]
    # When the main shell is represented by coarse triangles (e.g. box primitives),
    # sample barycentric surface points so Euclidean distance reflects true surface proximity.
    if len(main_verts) < 500 and len(main_tris) > 0:
        v0 = verts[main_tris[:, 0]]
        v1 = verts[main_tris[:, 1]]
        v2 = verts[main_tris[:, 2]]
        u_grid = np.linspace(0.0, 1.0, 11)
        bary = [
            (u, v, 1.0 - u - v)
            for u in u_grid
            for v in u_grid
            if u + v <= 1.0 + 1e-9
        ]
        sampled = [u * v0 + v * v1 + w * v2 for u, v, w in bary]
        main_surface_pts = np.vstack([main_verts, *sampled])
    else:
        main_surface_pts = main_verts
    main_tree = cKDTree(main_surface_pts)

    traj_tree = None
    traj_xy = None
    traj_is_3d = False
    r_horiz = np.eye(3, dtype=float)
    z_p05_main = 0.0
    H_main = 1.0
    R_standoff = 1.0
    main_mid_hv = np.empty((0, 3), dtype=float)
    if trajectory is not None:
        try:
            traj_arr = np.asarray(trajectory, dtype=float)
            if traj_arr.ndim == 2 and len(traj_arr) > 0 and traj_arr.shape[1] >= 2:
                traj_arr = traj_arr[np.all(np.isfinite(traj_arr), axis=1)]
                if len(traj_arr) > 0:
                    if gravity is not None:
                        from app.services.plane_segmentation import align_rotation, is_usable_gravity

                        if is_usable_gravity(gravity):
                            g_arr = np.asarray(gravity, dtype=float).reshape(3)
                            g_nrm = float(np.linalg.norm(g_arr))
                            if g_nrm > 0.0:
                                r_horiz = align_rotation(g_arr / g_nrm)
                    main_hv = main_verts @ r_horiz.T
                    main_surf_hv = main_surface_pts @ r_horiz.T
                    z_p05_main = float(np.percentile(main_hv[:, 2], 5.0))
                    z_p95_main = float(np.percentile(main_hv[:, 2], 95.0))
                    H_main = max(z_p95_main - z_p05_main, 0.5)
                    if traj_arr.shape[1] >= 3:
                        traj_is_3d = True
                        traj_hv = traj_arr[:, :3] @ r_horiz.T
                        traj_tree = cKDTree(traj_hv)
                        d_main_traj, _ = traj_tree.query(main_hv, k=1)
                        traj_xy = traj_hv[:, :2]
                    else:
                        traj_is_3d = False
                        traj_xy = traj_arr[:, :2]
                        traj_tree = cKDTree(traj_xy)
                        d_main_traj, _ = traj_tree.query(main_hv[:, :2], k=1)
                    R_standoff = max(float(np.percentile(d_main_traj, 75.0)), 0.50)
                    mid_mask = (
                        (main_surf_hv[:, 2] >= z_p05_main + 0.20 * H_main)
                        & (main_surf_hv[:, 2] <= z_p05_main + 0.80 * H_main)
                    )
                    main_mid_hv = main_surf_hv[mid_mask]
        except Exception:
            traj_tree = None

    layout_ctx = _prepare_layout_island_context(mesh, layout, gravity, verts)
    keep_cids = {main_cid}
    for cid in range(len(cluster_area_arr)):
        if cid == main_cid:
            continue
        area_ratio = float(cluster_area_arr[cid]) / main_area
        if area_ratio >= detached_area_ratio:
            keep_cids.add(cid)
            continue

        c_vert_idx = np.unique(tris[order_c[cid_starts[cid] : cid_ends[cid]]])
        if len(c_vert_idx) == 0:
            continue
        c_verts = verts[c_vert_idx]
        dists, _ = main_tree.query(c_verts, k=1)
        min_d = float(np.min(dists))
        med_d = float(np.median(dists))

        if area_ratio < min_area_ratio:
            if min_d <= eff_bridge_dist_m and med_d <= eff_tiny_med_dist_m:
                keep_cids.add(cid)
                continue
        else:
            if min_d <= eff_median_dist_m:
                keep_cids.add(cid)
                continue

        if area_ratio >= 0.02:
            if traj_tree is not None and traj_xy is not None:
                c_hv = c_verts @ r_horiz.T
                c_query = c_hv if traj_is_3d else c_hv[:, :2]
                d_c_traj, _ = traj_tree.query(c_query, k=1)
                min_d_traj = float(np.min(d_c_traj))
                frac_within = float(np.mean(d_c_traj <= 1.35 * R_standoff))
                z_p10_c = float(np.percentile(c_hv[:, 2], 10.0))
                floor_grounded = abs(z_p10_c - z_p05_main) <= 0.15 * H_main
                if min_d_traj <= R_standoff and frac_within >= 0.20 and floor_grounded:
                    c_centroid = np.mean(c_hv[:, :2], axis=0)
                    d2_t = np.linalg.norm(traj_xy - c_centroid[None, :], axis=1)
                    t_near = traj_xy[int(np.argmin(d2_t))]
                    u_seg = c_centroid - t_near
                    seg_len = float(np.linalg.norm(u_seg))
                    occluded = False
                    if seg_len > 0.05 and len(main_mid_hv) > 0:
                        u_hat = u_seg / seg_len
                        n_hat = np.array([-u_hat[1], u_hat[0]], dtype=float)
                        rel_m = main_mid_hv[:, :2] - t_near[None, :]
                        s_m = rel_m @ u_hat
                        lat_m = np.abs(rel_m @ n_hat)
                        in_seg = (
                            (s_m >= 0.05 * seg_len)
                            & (s_m <= 0.95 * seg_len)
                            & (lat_m <= max(0.15, 4.0 * v_len))
                        )
                        if np.count_nonzero(in_seg) >= 3:
                            z_hit = main_mid_hv[in_seg, 2]
                            if (float(np.max(z_hit) - np.min(z_hit)) >= 0.25 * H_main) or (
                                np.count_nonzero(in_seg) >= 8
                            ):
                                s_barrier = float(np.median(s_m[in_seg]))
                                s_traj = (traj_xy - t_near[None, :]) @ u_hat
                                if not np.any(s_traj > s_barrier + 0.05):
                                    occluded = True
                    if not occluded:
                        keep_cids.add(cid)
                        continue

        if area_ratio >= 0.004 and layout_ctx is not None:
            if _cluster_matches_canonical_layout(c_verts, c_vert_idx, layout_ctx):
                keep_cids.add(cid)

    if len(keep_cids) == len(cluster_area_arr):
        return mesh

    remove_mask = ~np.isin(tri_clusters_arr, list(keep_cids))
    if not np.any(remove_mask):
        return mesh

    pruned = copy.deepcopy(mesh)
    pruned.remove_triangles_by_mask(remove_mask.tolist())
    pruned.remove_unreferenced_vertices()
    return pruned


def _estimate_tsdf_scene_depth_stats(
    depths: list[np.ndarray] | None,
    sparse_tofs: list[np.ndarray] | None = None,
) -> tuple[float, float]:
    """Estimate scale-equivariant scene depth median and 98th percentile from finite frames."""
    samples: list[np.ndarray] = []
    for seq in (depths, sparse_tofs):
        if not seq:
            continue
        stride = max(1, len(seq) // 16)
        for arr in seq[::stride]:
            if arr is None or arr.size == 0:
                continue
            flat = np.asarray(arr, dtype=np.float64).ravel()
            step = max(1, len(flat) // 512)
            sub = flat[::step]
            m = np.isfinite(sub) & (sub > 1e-4)
            if np.any(m):
                samples.append(sub[m])
    if not samples:
        return 1.25, 3.50
    vals = np.concatenate(samples)
    z_med = max(float(np.median(vals)), 1e-4)
    z_p98 = max(float(np.percentile(vals, 98.0)), z_med)
    return z_med, z_p98


def create_tsdf_grid(
    poses: list[np.ndarray],
    depths: list[np.ndarray] | None = None,
    intrinsics: np.ndarray | None = None,
    bounds_min: np.ndarray | None = None,
    bounds_max: np.ndarray | None = None,
    padding: float | None = None,
    voxel_length: float | None = None,
    sdf_trunc: float | None = None,
    max_grid_res: int = 384,
    sparse_tofs: list[np.ndarray] | None = None,
) -> o3d.pipelines.integration.UniformTSDFVolume:
    """Create a strictly scale-homogeneous UniformTSDFVolume bounded by observed 3D geometry."""
    from app.services.depth_completion import Z_CANONICAL_GEOM_REF_M

    z_scene_med, z_scene_p98 = _estimate_tsdf_scene_depth_stats(depths, sparse_tofs)
    s_scene = max(z_scene_p98 / Z_CANONICAL_GEOM_REF_M, 1e-4)
    z_min_tsdf = 0.20 * s_scene
    depth_trunc_dyn = max(8.0 * z_scene_med, 5.0 * z_scene_p98)

    if bounds_min is not None and bounds_max is not None:
        raw_min = np.asarray(bounds_min, dtype=float)
        raw_max = np.asarray(bounds_max, dtype=float)
    else:
        sample_pts = []
        if (
            depths is not None
            and intrinsics is not None
            and len(depths) > 0
            and len(poses) == len(depths)
        ):
            fx = float(intrinsics[0, 0])
            fy = float(intrinsics[1, 1])
            cx = float(intrinsics[0, 2])
            cy = float(intrinsics[1, 2])
            stride = max(1, len(depths) // 20)
            for f_idx in range(0, len(depths), stride):
                d_img = depths[f_idx]
                if d_img is None or d_img.size == 0:
                    continue
                pose = poses[f_idx]
                R = pose[0:3, 0:3]
                t = pose[0:3, 3]
                h_d, w_d = d_img.shape[:2]
                step = max(8, min(h_d, w_d) // 16)
                rv, cv = np.mgrid[step // 2 : h_d : step, step // 2 : w_d : step]
                rv_f = rv.ravel()
                cv_f = cv.ravel()
                z_vals = d_img[rv_f, cv_f]
                valid = (z_vals > z_min_tsdf) & (z_vals < depth_trunc_dyn) & np.isfinite(z_vals)
                if np.any(valid):
                    z_v = z_vals[valid]
                    x_c = (cv_f[valid] - cx) * z_v / fx
                    y_c = (rv_f[valid] - cy) * z_v / fy
                    p_cam = np.column_stack([x_c, y_c, z_v])
                    p_world = (R @ p_cam.T).T + t
                    sample_pts.append(p_world)
                if (
                    sparse_tofs is not None
                    and f_idx < len(sparse_tofs)
                    and sparse_tofs[f_idx] is not None
                    and sparse_tofs[f_idx].shape == d_img.shape
                ):
                    st_img = sparse_tofs[f_idx]
                    rs, cs = np.nonzero((st_img > z_min_tsdf) & (st_img < depth_trunc_dyn) & np.isfinite(st_img))
                    if len(rs) > 0:
                        step_s = max(1, len(rs) // 64)
                        rs, cs = rs[::step_s], cs[::step_s]
                        zs = st_img[rs, cs].astype(float)
                        xs = (cs.astype(float) - cx) * zs / fx
                        ys = (rs.astype(float) - cy) * zs / fy
                        p_cam_s = np.column_stack([xs, ys, zs])
                        p_world_s = (R @ p_cam_s.T).T + t
                        sample_pts.append(p_world_s)

        all_t = np.array([p[0:3, 3] for p in poses], dtype=float) if poses else np.zeros((0, 3))
        if sample_pts:
            pts_cat = np.vstack(sample_pts)
            raw_min = np.percentile(pts_cat, 2.0, axis=0)
            raw_max = np.percentile(pts_cat, 98.0, axis=0)
            if len(all_t) > 0:
                raw_min = np.minimum(raw_min, all_t.min(axis=0))
                raw_max = np.maximum(raw_max, all_t.max(axis=0))
        elif len(all_t) > 0:
            all_fwd = np.array(
                [p[0:3, 3] + p[0:3, :3] @ np.array([0.0, 0.0, 1.8 * s_scene]) for p in poses],
                dtype=float,
            )
            pts_box = np.vstack([all_t, all_fwd])
            raw_min = pts_box.min(axis=0)
            raw_max = pts_box.max(axis=0)
        else:
            raw_min = np.array([-1.5, -1.5, -1.5]) * s_scene
            raw_max = np.array([1.5, 1.5, 1.5]) * s_scene

    eff_padding = float(padding) if padding is not None else (0.40 * s_scene)
    p_min = raw_min - eff_padding
    p_max = raw_max + eff_padding
    length = max(float(np.max(p_max - p_min)), 1e-3)
    center = 0.5 * (p_min + p_max)
    origin = center - 0.5 * length
    if voxel_length is not None:
        res = int(np.clip(round(length / max(float(voxel_length), 1e-6)), 64, max_grid_res))
    else:
        eff_vox = VOXEL_LENGTH * s_scene
        res = int(np.clip(round(length / max(eff_vox, 1e-6)), 64, max_grid_res))
    actual_voxel_length = length / float(max(res, 1))
    eff_sdf_trunc = (
        max(SDF_TRUNC * s_scene, 4.0 * actual_voxel_length)
        if sdf_trunc is None
        else max(float(sdf_trunc), 4.0 * actual_voxel_length)
    )
    return o3d.pipelines.integration.UniformTSDFVolume(
        length,
        res,
        eff_sdf_trunc,
        o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin,
    )


def _gate_bridged_silhouette_corridor(
    out: np.ndarray,
    r5: np.ndarray,
    c5: np.ndarray,
    z5: np.ndarray,
    *,
    z_plane: np.ndarray | None = None,
    z_plane_5: np.ndarray | None = None,
    patch_r: int,
    orig_depth: np.ndarray | None = None,
) -> np.ndarray:
    """Gate DepthOR occlusion-silhouette ramps using empirical SPAD pitch and projective-plane guard."""
    src = np.asarray(out, dtype=np.float32)
    res = src.copy()
    if res.ndim != 2 or len(r5) < 4 or len(c5) != len(r5) or len(z5) != len(r5):
        return res
    ref_d = (
        np.asarray(orig_depth, dtype=np.float32)
        if (orig_depth is not None and np.asarray(orig_depth).shape == src.shape)
        else src
    )

    h, w = res.shape
    r5_raw = np.asarray(r5, dtype=np.float64)
    c5_raw = np.asarray(c5, dtype=np.float64)
    z5_f = np.asarray(z5, dtype=np.float64)
    fin_5 = np.isfinite(r5_raw) & np.isfinite(c5_raw) & np.isfinite(z5_f) & (z5_f > 0.0)
    if int(np.count_nonzero(fin_5)) < 4:
        return res

    r5_i = r5_raw[fin_5].astype(np.int64)
    c5_i = c5_raw[fin_5].astype(np.int64)
    z5_f = z5_f[fin_5]
    valid_5 = (r5_i >= 0) & (r5_i < h) & (c5_i >= 0) & (c5_i < w)
    if int(np.count_nonzero(valid_5)) < 4:
        return res

    r5_i = r5_i[valid_5]
    c5_i = c5_i[valid_5]
    z5_f = z5_f[valid_5]
    r5_f = r5_i.astype(np.float64)
    c5_f = c5_i.astype(np.float64)

    dr_mat = r5_f[:, None] - r5_f[None, :]
    dc_mat = c5_f[:, None] - c5_f[None, :]
    d2 = dr_mat * dr_mat + dc_mat * dc_mat

    nn_dists: list[float] = []
    for i in range(len(r5_f)):
        pos_d2 = d2[i][d2[i] > 0.0]
        if pos_d2.size > 0:
            nn_dists.append(float(np.sqrt(np.min(pos_d2))))
    if not nn_dists:
        return res

    d_nn = float(np.median(nn_dists))
    max_r_occ = max(int(patch_r), int(0.11 * float(max(h, w))))
    r_occ = int(np.clip(np.ceil(0.85 * d_nn), int(patch_r), max_r_occ))
    fg_rad_sq = (max(14.0, 1.8 * d_nn)) ** 2
    col_rad_sq = (max(18.0, 2.2 * d_nn)) ** 2
    f_approx = 0.85 * float(max(h, w))

    protect_mask = np.zeros((h, w), dtype=bool)
    for k in range(len(r5_i)):
        rk = int(r5_i[k])
        ck = int(c5_i[k])
        zk = float(z5_f[k])
        r0_k = max(0, rk - 1)
        r1_k = min(h, rk + 2)
        c0_k = max(0, ck - 1)
        c1_k = min(w, ck + 2)
        box = src[r0_k:r1_k, c0_k:c1_k]
        box_ref = ref_d[r0_k:r1_k, c0_k:c1_k]
        protect_mask[r0_k:r1_k, c0_k:c1_k] |= (
            ((box > 0.0) & (np.abs(box - zk) <= 0.03 * zk))
            | ((box_ref > 0.0) & (np.abs(box_ref - zk) <= 0.03 * zk))
        )

    use_plane = z_plane is not None and z_plane_5 is not None
    if use_plane:
        z_plane_5_f = np.asarray(z_plane_5, dtype=np.float64)
        if len(z_plane_5_f) == len(fin_5) and not np.all(fin_5):
            z_plane_5_f = z_plane_5_f[fin_5]
        if len(z_plane_5_f) == len(valid_5) and not np.all(valid_5):
            z_plane_5_f = z_plane_5_f[valid_5]
        if len(z_plane_5_f) != len(z5_f):
            use_plane = False
        else:
            z_plane_j = z_plane[r5_i, c5_i].astype(np.float64)
            plane_fg_ok = (
                np.isfinite(z_plane_j)
                & ((z_plane_j - z5_f) >= np.maximum(0.055, 0.050 * z_plane_j))
            )

    dz_dr_src: np.ndarray | None = None
    dz_dc_src: np.ndarray | None = None
    dz_dr_ref: np.ndarray | None = None
    dz_dc_ref: np.ndarray | None = None

    for i in range(len(r5_i)):
        z_bg = float(z5_f[i])
        ri = int(r5_i[i])
        ci = int(c5_i[i])

        fg_cand = (d2[i] > 0.0) & (d2[i] <= fg_rad_sq) & ((z_bg - z5_f) >= max(0.08, 0.08 * z_bg))
        if use_plane:
            zp_i = float(z_plane_5_f[i])
            if not np.isfinite(zp_i) or abs(z_bg - zp_i) > 0.040 * z_bg:
                continue
            fg_cand &= plane_fg_ok

        if not np.any(fg_cand):
            continue

        cand_idx = np.flatnonzero(fg_cand)
        j_star = int(cand_idx[int(np.argmin(d2[i, cand_idx]))])
        rj = int(r5_i[j_star])
        cj = int(c5_i[j_star])
        z_fg = float(z5_f[j_star])

        pull_bg = z_bg - float(ref_d[ri, ci])
        pull_fg_abs = abs(float(ref_d[rj, cj]) - z_fg)
        if abs(pull_bg) < 0.012 * z_bg and pull_fg_abs < 0.012 * z_fg:
            prof_d = src
        elif (
            0.012 * z_bg <= pull_bg <= 0.080 * z_bg
            and float(ref_d[ri, ci]) > z_fg + 0.55 * (z_bg - z_fg)
            and pull_fg_abs < 0.040 * z_fg
        ):
            prof_d = ref_d
        else:
            continue

        dist_ij = float(np.sqrt(d2[i, j_star]))
        if dist_ij < 8.0:
            continue

        z_bar = 0.5 * (z_bg + z_fg)
        slope_3d = (z_bg - z_fg) / max(z_bar * (dist_ij / f_approx), 1e-6)
        if slope_3d < 2.10:
            continue

        u_r = float(r5_f[j_star] - r5_f[i]) / dist_ij
        u_c = float(c5_f[j_star] - c5_f[i]) / dist_ij

        # Collinear two-sided plateau verification along +/- u_ij:
        # Rejects steep oblique walls and concave 90-deg wall-wall / wall-floor junctions.
        dist_from_i = np.sqrt(np.maximum(d2[i], 1e-12))
        proj_from_i = (r5_f - r5_f[i]) * u_r + (c5_f - c5_f[i]) * u_c
        col_bg = (d2[i] > 0.0) & (d2[i] <= col_rad_sq) & (proj_from_i <= -0.75 * dist_from_i)
        has_bg_plateau = bool(np.any(col_bg & (np.abs(z5_f - z_bg) <= 0.045 * z_bg)))

        dist_from_j = np.sqrt(np.maximum(d2[j_star], 1e-12))
        proj_from_j = (r5_f - r5_f[j_star]) * u_r + (c5_f - c5_f[j_star]) * u_c
        col_fg = (d2[j_star] > 0.0) & (d2[j_star] <= col_rad_sq) & (proj_from_j >= 0.75 * dist_from_j)
        has_fg_plateau = bool(np.any(col_fg & (np.abs(z5_f - z_fg) <= 0.050 * z_fg)))

        if np.any(col_fg):
            if not has_fg_plateau:
                continue
        elif slope_3d < 3.0 or not (use_plane or has_bg_plateau):
            continue

        if not use_plane:
            if np.any(col_bg):
                if not has_bg_plateau:
                    continue
            elif slope_3d < 3.0 or not has_fg_plateau:
                continue

        lo_z = z_fg + max(0.03, 0.025 * z_fg)
        hi_z = z_bg - max(0.025, 0.020 * z_bg)
        if hi_z <= lo_z:
            continue

        # Confirm an un-localized smeared bridging ramp across the inter-anchor segment
        # (sharp RGB-localized steps are already gated locally by compute_depth_incidence_weight).
        step_z = z_bg - z_fg
        n_seg = int(np.ceil(dist_ij)) + 1
        t_seg = np.linspace(0.0, 1.0, n_seg)
        r_seg = np.clip(np.round(r5_f[i] + t_seg * (r5_f[j_star] - r5_f[i])).astype(np.int64), 0, h - 1)
        c_seg = np.clip(np.round(c5_f[i] + t_seg * (c5_f[j_star] - c5_f[i])).astype(np.int64), 0, w - 1)
        z_seg = prof_d[r_seg, c_seg].astype(np.float64)
        if np.any(z_seg <= 0.0):
            continue
        seg_diffs = -np.diff(z_seg)
        if float(np.max(np.abs(seg_diffs))) >= 0.22 * step_z:
            continue
        mid_frac = float(np.mean((z_seg > z_fg + 0.18 * step_z) & (z_seg < z_bg - 0.18 * step_z)))
        mono_frac = float(np.mean(seg_diffs >= -0.015 * step_z))
        if mid_frac < 0.45 or mono_frac < 0.80:
            continue

        # Bridging interpolants (linear-z, log-z bilateral, or projective 1/z) satisfy z(t) <= z_lin(t)
        # by AM-GM-HM, whereas a real grazing orthogonal return wall meeting a recessed wall at an
        # interior concave corner bows deeper than the linear chord z_lin and forms a local depth pocket.
        z_lin = float(z_seg[0]) - t_seg * (float(z_seg[0]) - float(z_seg[-1]))
        chord_dev = z_seg - z_lin
        if (
            float(np.sqrt(np.mean(chord_dev * chord_dev))) >= 0.13 * step_z
            or float(np.percentile(chord_dev, 90)) >= 0.16 * step_z
        ):
            continue
        if not use_plane and np.any(col_bg):
            col_bg_idx = np.flatnonzero(col_bg)
            s_bg_arr = (z5_f[col_bg_idx] - z_bg) / np.maximum(
                z_bg * (-proj_from_i[col_bg_idx]) / f_approx, 1e-6
            )
            if (
                float(np.median(s_bg_arr)) <= -0.12
                and float(np.max(z_seg)) >= float(z_seg[0]) + 0.003 * z_bg
            ):
                continue

        if prof_d is ref_d:
            if dz_dr_ref is None:
                dz_dr_ref, dz_dc_ref = np.gradient(ref_d)
            dz_dr_cur, dz_dc_cur = dz_dr_ref, dz_dc_ref
        else:
            if dz_dr_src is None:
                dz_dr_src, dz_dc_src = np.gradient(src)
            dz_dr_cur, dz_dc_cur = dz_dr_src, dz_dc_src

        r0 = max(0, ri - r_occ)
        r1 = min(h, ri + r_occ + 1)
        c0 = max(0, ci - r_occ)
        c1 = min(w, ci + r_occ + 1)

        rr, cc = np.ogrid[r0:r1, c0:c1]
        dr_pix = (rr - ri).astype(np.float64)
        dc_pix = (cc - ci).astype(np.float64)
        proj_ij = dr_pix * u_r + dc_pix * u_c
        in_corridor = (
            (proj_ij >= 0.0)
            & (proj_ij <= dist_ij)
            & ((dr_pix * dr_pix + dc_pix * dc_pix) <= float(r_occ * r_occ))
        )
        dir_ramp_grad = -(dz_dr_cur[r0:r1, c0:c1] * u_r + dz_dc_cur[r0:r1, c0:c1] * u_c)
        g_lin = max(float(z_seg[0]) - float(z_seg[-1]), 0.35 * step_z) / dist_ij

        prof_win = prof_d[r0:r1, c0:c1]
        out_win = res[r0:r1, c0:c1]
        prot_win = protect_mask[r0:r1, c0:c1]
        gate_win = (
            in_corridor
            & (~prot_win)
            & (out_win > 0.0)
            & (prof_win > lo_z)
            & (prof_win < hi_z)
            & (dir_ramp_grad >= 0.45 * g_lin)
            & (dir_ramp_grad <= 2.50 * g_lin)
        )
        if np.any(gate_win):
            out_win[gate_win] = 0.0

    return res


def _rectify_and_gate_depth_bridging_ns(
    depth: np.ndarray,
    sparse_tof: np.ndarray | None,
    sparse_status: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    **kwargs,
) -> np.ndarray:
    """Rectify or gate DepthOR smooth-bridged pixels before TSDF integration using direct status=5 dToF rays.

    At depth discontinuities (e.g. above/around mirrors or thin racks) or oblique viewing angles,
    monocular depth completion smoothly bridges foreground obstacles and background walls, pulling
    the dense depth map inward in front of direct status=5 time-of-flight measurements:
    1. Coherent status=5 wall patches where depth was pulled inward by 2-18 cm are locally anchored
       to the status=5 physical measurement.
    2. Steep interpolated bridging ramps between a foreground obstacle and a deeper status=5 ray
       are gated (set to 0.0) so TSDF does not integrate flying-pixel sheets in free space.
    """
    out = np.asarray(depth, dtype=np.float32).copy()
    if sparse_tof is None or out.ndim != 2 or sparse_tof.shape != out.shape:
        return out
    if sparse_status is not None and sparse_status.shape == out.shape:
        s5_mask = (sparse_status == 5) & np.isfinite(sparse_tof) & (sparse_tof > 0.0) & np.isfinite(out) & (out > 0.0)
    else:
        s5_mask = np.isfinite(sparse_tof) & (sparse_tof > 0.0) & np.isfinite(out) & (out > 0.0)
    r5, c5 = np.where(s5_mask)
    if len(r5) < 3:
        return out

    h, w = out.shape
    z5 = sparse_tof[r5, c5].astype(np.float32)
    med_z5 = max(float(np.median(z5)), 1e-4)
    z_min_r = 0.05 * med_z5
    z_max_r = 6.0 * med_z5
    d5 = out[r5, c5]
    pull = z5 - d5
    z_plane = None
    z_plane_5 = z5.copy()

    if len(z5) >= 8:
        eta5 = 1.0 / np.clip(z5, z_min_r, z_max_r)
        norm_scale = float(max(h, w))
        u5 = (c5.astype(np.float32) - 0.5 * float(w)) / norm_scale
        v5 = (r5.astype(np.float32) - 0.5 * float(h)) / norm_scale

        q25 = float(np.percentile(z5, 25))
        q75 = float(np.percentile(z5, 75))
        iqr_z5 = q75 - q25
        inlier_thr_p = max(0.22 * med_z5, 1.5 * iqr_z5)
        inlier_mask = np.abs(z5 - med_z5) <= inlier_thr_p
        n_inliers = int(np.count_nonzero(inlier_mask))

        if n_inliers >= 4:
            u_in = u5[inlier_mask]
            v_in = v5[inlier_mask]
            eta_in = eta5[inlier_mask]
            z_in = z5[inlier_mask]
            A_in = np.column_stack([u_in, v_in, np.ones(n_inliers, dtype=np.float32)])
            try:
                coeffs, _, _, _ = np.linalg.lstsq(A_in, eta_in, rcond=None)
                scale_huber_floor = 1e-4 / max(med_z5, 1e-4)
                for _ in range(2):
                    res = np.abs(A_in @ coeffs - eta_in)
                    scale_huber = max(float(1.4826 * np.median(res)), scale_huber_floor)
                    w_irls = np.clip(scale_huber / np.maximum(res, scale_huber), 0.1, 1.0)
                    W_half = np.sqrt(w_irls)[:, None]
                    coeffs, _, _, _ = np.linalg.lstsq(A_in * W_half, eta_in * W_half[:, 0], rcond=None)

                a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
                pred_eta_in = A_in @ coeffs
                pred_z_in = 1.0 / np.clip(pred_eta_in, 1.0 / z_max_r, 1.0 / z_min_r)
                inlier_rmse = float(np.sqrt(np.mean((z_in - pred_z_in) ** 2)))

                rmse_thr = 0.040 * med_z5
                if inlier_rmse <= rmse_thr:
                    u_coords = (np.arange(w, dtype=np.float32) - 0.5 * float(w)) / norm_scale
                    v_coords = (np.arange(h, dtype=np.float32) - 0.5 * float(h)) / norm_scale
                    u_grid, v_grid = np.meshgrid(u_coords, v_coords)
                    eta_plane = a * u_grid + b * v_grid + c
                    z_plane = (1.0 / np.clip(eta_plane, 1.0 / z_max_r, 1.0 / z_min_r)).astype(np.float32)
                    z_plane_5 = z_plane[r5, c5]

                    pad_r = int(0.10 * h)
                    pad_c = int(0.10 * w)
                    r_min, r_max = int(np.min(r5)), int(np.max(r5))
                    c_min, c_max = int(np.min(c5)), int(np.max(c5))
                    box_r0 = max(0, r_min - pad_r)
                    box_r1 = min(h, r_max + pad_r + 1)
                    box_c0 = max(0, c_min - pad_c)
                    box_c1 = min(w, c_max + pad_c + 1)

                    inside_box = np.zeros((h, w), dtype=bool)
                    inside_box[box_r0:box_r1, box_c0:box_c1] = True
                    outside_box = ~inside_box

                    rel_plane_rmse = float(inlier_rmse) / max(float(med_z5), 1e-4)
                    dof_plane = max(int(n_inliers) - 3, 1)
                    if dof_plane >= 8 and rel_plane_rmse < 1e-5:
                        flare_lo_coef = float(np.clip(0.0155 + 450.0 * rel_plane_rmse, 0.0155, 0.020))
                    else:
                        flare_lo_coef = 0.020
                    flare_lo_arr = flare_lo_coef * z_plane
                    flare_hi_arr = 0.23 * z_plane
                    flare_mask = outside_box & (out > z_plane + flare_lo_arr) & (out <= z_plane + flare_hi_arr)
                    out[flare_mask] = z_plane[flare_mask] + flare_lo_arr[flare_mask]
                    if n_inliers >= 0.65 * float(len(z5)):
                        extreme_flare_mask = outside_box & (out > z_plane + flare_hi_arr)
                        out[extreme_flare_mask] = 0.0
            except Exception as e:
                logger.debug(f"Projective plane peripheral gate skipped: {e}")

    patch_r = max(7, int(round(0.035 * max(h, w))))
    pull_min_thr = 0.012 * z_plane_5
    if not np.any(np.abs(pull) >= pull_min_thr):
        return _gate_bridged_silhouette_corridor(
            out,
            r5,
            c5,
            z5,
            z_plane=z_plane,
            z_plane_5=z_plane_5,
            patch_r=patch_r,
            orig_depth=depth,
        )

    d2 = (r5[:, None] - r5[None, :]) ** 2 + (c5[:, None] - c5[None, :]) ** 2
    rad_sq = (0.20 * float(max(h, w))) ** 2
    fg_rad_sq = (max(14.0, 0.105 * float(max(h, w)))) ** 2
    same_surf = (d2 > 0) & (d2 <= rad_sq) & (np.abs(z5[:, None] - z5[None, :]) <= 0.055 * d5[:, None])
    fg_nb = (d2 > 0) & (d2 <= fg_rad_sq) & (z5[None, :] < z5[:, None] - 0.045 * d5[:, None])
    coherent_bg = np.sum(same_surf, axis=1) >= 1
    has_fg_jump = np.any(fg_nb, axis=1)
    pull_pos_max = 0.133 * z_plane_5
    pull_neg_max = 0.240 * z_plane_5
    pull_max_thr = np.where(pull >= 0.0, pull_pos_max, pull_neg_max)
    bridged_pts = coherent_bg & (np.abs(pull) >= pull_min_thr) & (np.abs(pull) <= pull_max_thr)
    if not np.any(bridged_pts):
        return _gate_bridged_silhouette_corridor(
            out,
            r5,
            c5,
            z5,
            z_plane=z_plane,
            z_plane_5=z_plane_5,
            patch_r=patch_r,
            orig_depth=depth,
        )

    core_r = max(4.0, 0.55 * float(patch_r))
    for idx in np.flatnonzero(bridged_pts):
        ri = int(r5[idx])
        ci = int(c5[idx])
        z_target = float(z5[idx])
        d_center = float(d5[idx])
        r0 = max(0, ri - patch_r)
        r1 = min(h, ri + patch_r + 1)
        c0 = max(0, ci - patch_r)
        c1 = min(w, ci + patch_r + 1)
        sub = out[r0:r1, c0:c1]
        sub_orig = depth[r0:r1, c0:c1]
        is_neg_pull = float(pull[idx]) < 0.0
        sub_tol = (0.035 if is_neg_pull else 0.023) * d_center
        valid_orig = (sub_orig > z_min_r) & (np.abs(sub_orig - d_center) <= sub_tol)
        valid_sub = (sub > z_min_r) & (np.abs(sub_orig - d_center) <= sub_tol)
        if not np.any(valid_orig):
            continue
        std_thr = 0.020 * d_center
        if bool(has_fg_jump[idx]) and float(pull[idx]) > 0.0 and float(np.std(sub_orig[sub_orig > z_min_r])) > std_thr:
            # Steep bridging ramp across an occlusion boundary: gate the interpolated ramp pixels
            ramp_tol = 0.0165 * d_center
            ramp_mask = valid_sub & (sub < z_target - ramp_tol)
            sub[ramp_mask] = 0.0
            r_k0, r_k1 = max(0, ri - 1), min(h, ri + 2)
            c_k0, c_k1 = max(0, ci - 1), min(w, ci + 2)
            k_orig = depth[r_k0:r_k1, c_k0:c_k1]
            k_valid = np.abs(k_orig - d_center) <= sub_tol
            out[r_k0:r_k1, c_k0:c_k1][k_valid] = np.float32(z_target)
            out[ri, ci] = np.float32(z_target)
        elif not bool(has_fg_jump[idx]):
            if not np.any(valid_sub):
                continue
            # Smooth wall patch: anchor inner core to status=5 and feather border
            # both spatially and bilaterally in depth to avoid 1-pixel step cliffs.
            rr, cc = np.ogrid[r0:r1, c0:c1]
            dist = np.sqrt((rr - ri) ** 2 + (cc - ci) ** 2).astype(np.float32)
            taper_xy = np.clip((float(patch_r) - dist) / max(float(patch_r) - core_r, 1.0), 0.0, 1.0)
            w_xy = np.where(dist <= core_r, 1.0, 0.5 * (1.0 - np.cos(np.pi * taper_xy))).astype(np.float32)
            if is_neg_pull:
                tz_num = 0.055 * med_z5 - np.abs(sub_orig - d_center)
                tz_den = max(0.025 * med_z5, 1e-6)
            else:
                tz_num = 0.040 * med_z5 - np.abs(sub_orig - d_center)
                tz_den = max(0.020 * med_z5, 1e-6)
            taper_z = np.clip(tz_num / tz_den, 0.0, 1.0).astype(np.float32)
            w_z = 0.5 * (1.0 - np.cos(np.pi * taper_z))
            w_blend = w_xy * w_z
            valid_pos = (sub > z_min_r) & (w_blend > 1e-3)
            if np.any(valid_pos):
                if z_target >= d_center:
                    anchored = sub + w_blend * np.maximum(0.0, np.float32(z_target) - sub)
                    sub[valid_pos] = np.maximum(sub[valid_pos], anchored[valid_pos])
                else:
                    anchored = sub + w_blend * np.minimum(0.0, np.float32(z_target) - sub)
                    sub[valid_pos] = np.minimum(sub[valid_pos], anchored[valid_pos])
    return _gate_bridged_silhouette_corridor(
        out,
        r5,
        c5,
        z5,
        z_plane=z_plane,
        z_plane_5=z_plane_5,
        patch_r=patch_r,
        orig_depth=depth,
    )


def rectify_and_gate_depth_bridging(
    depth: np.ndarray,
    sparse_tof: np.ndarray | None,
    sparse_status: np.ndarray | None = None,
    *,
    rgb: np.ndarray | None = None,
    **kwargs,
) -> np.ndarray:
    return _rectify_and_gate_depth_bridging_ns(
        depth,
        sparse_tof,
        sparse_status=sparse_status,
        rgb=rgb,
        **kwargs,
    )


def _gate_unanchored_carving_against_multiview_surface(
    prepped_frames: list[tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]],
    poses: list[np.ndarray],
    intrinsics: np.ndarray,
    sparse_tofs: list[np.ndarray] | None,
    sparse_statuses: list[np.ndarray] | None,
    *,
    rad_weight: np.ndarray,
    motion_factors: list[float],
    voxel_length: float,
    sdf_trunc: float,
    gravity: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Suppress TSDF free-space carving by unanchored rays passing through established interior columns.

    Operates in a gravity-aligned Sim(3)-equivariant voxel frame strictly inside the 2D
    ConvexHull of physical status=5 returns (protecting 100% of outer walls and concave corners),
    requiring multi-sector surface consensus, local status=5 support, vertical column continuity,
    and zero upper status=5 free-space traversal behind the foreground face.
    """
    from scipy.spatial import ConvexHull

    n_frames = len(prepped_frames)
    depths_out = [fr[2] for fr in prepped_frames]
    if n_frames < 4 or sparse_tofs is None or len(poses) != n_frames:
        return depths_out

    s5_chunks = [fr[0] for fr in prepped_frames if fr[0] is not None and len(fr[0]) > 0]
    if sum(len(c) for c in s5_chunks) < 16:
        return depths_out

    height, width = depths_out[0].shape
    if height < 8 or width < 8:
        return depths_out

    g_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if gravity is not None:
        gv = np.asarray(gravity, dtype=np.float64).reshape(-1)
        if gv.size >= 3 and np.all(np.isfinite(gv[:3])) and float(np.linalg.norm(gv[:3])) > 1e-6:
            g_hat = -gv[:3] / float(np.linalg.norm(gv[:3]))

    ref_ax = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(g_hat[0])) < 0.85
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1 = np.cross(ref_ax, g_hat)
    e1 /= max(float(np.linalg.norm(e1)), 1e-9)
    e2 = np.cross(g_hat, e1)
    R_align = np.column_stack([e1, e2, g_hat])

    s5_all = np.vstack(s5_chunks) @ R_align
    s5_uv = s5_all[:, :2]
    z_ceil_est = float(np.percentile(s5_all[:, 2], 98.5))
    z_floor_est = float(np.percentile(s5_all[:, 2], 1.5))
    h_est = max(z_ceil_est - z_floor_est, 1e-3)
    r_uv = np.linalg.norm(s5_uv - np.median(s5_uv, axis=0), axis=1)
    s5_uv_clean = s5_uv[r_uv <= float(np.percentile(r_uv, 99.5))]
    if len(s5_uv_clean) < 12:
        return depths_out
    try:
        hull = ConvexHull(s5_uv_clean)
        hull_eq = hull.equations
        span_u = float(np.percentile(s5_uv_clean[:, 0], 99.0) - np.percentile(s5_uv_clean[:, 0], 1.0))
        span_v = float(np.percentile(s5_uv_clean[:, 1], 99.0) - np.percentile(s5_uv_clean[:, 1], 1.0))
        l_room_min = max(min(span_u, span_v), 1e-3)
    except Exception:
        return depths_out
    hull_inset = max(0.055 * l_room_min, 2.5 * float(sdf_trunc))

    fx = max(float(intrinsics[0, 0]), 1e-6)
    fy = max(float(intrinsics[1, 1]), 1e-6)
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    v_sz = max(2.5 * float(voxel_length), 1e-6)
    tau_occ = max(2.0 * float(sdf_trunc), 2.5 * v_sz)
    clear_margin = max(3.5 * float(sdf_trunc), 5.5 * v_sz)

    origin_ref = np.mean(np.array([np.asarray(p, dtype=np.float64)[:3, 3] for p in poses]), axis=0) @ R_align
    COORD_OFF = 262144
    COORD_MAX = 524287

    def _pack_aligned_view(pts_a: np.ndarray, vbins: np.ndarray) -> np.ndarray:
        ijk = np.clip(np.floor((pts_a - origin_ref[None, :]) / v_sz).astype(np.int64) + COORD_OFF, 0, COORD_MAX)
        vkey = (ijk[:, 0] << 38) | (ijk[:, 1] << 19) | ijk[:, 2]
        return (vkey << 5) | (np.asarray(vbins, dtype=np.int64) & 0x1F)

    def _pack_aligned_only(pts_a: np.ndarray) -> np.ndarray:
        ijk = np.clip(np.floor((pts_a - origin_ref[None, :]) / v_sz).astype(np.int64) + COORD_OFF, 0, COORD_MAX)
        return (ijk[:, 0] << 38) | (ijk[:, 1] << 19) | ijk[:, 2]

    def _vbins_aligned(dirs_a: np.ndarray) -> np.ndarray:
        dn = dirs_a / np.maximum(np.linalg.norm(dirs_a, axis=1, keepdims=True), 1e-9)
        sec = np.floor(((np.arctan2(dn[:, 1], dn[:, 0]) + np.pi) / (2.0 * np.pi)) * 24.0).astype(np.int64) % 24
        return np.where(np.abs(dn[:, 2]) > 0.92, np.int64(24), sec)

    stride = max(2, min(height, width) // 80)
    off_s = stride // 2
    ys_s = np.arange(off_s, height, stride, dtype=np.int64)
    xs_s = np.arange(off_s, width, stride, dtype=np.int64)
    vs_g, us_g = np.meshgrid(ys_s, xs_s, indexing="ij")
    rad_sub = rad_weight[off_s::stride, off_s::stride].astype(np.float64)
    ray_ux_sub = (us_g.astype(np.float64) - cx) / fx
    ray_vy_sub = (vs_g.astype(np.float64) - cy) / fy

    surf_kvb_chunks: list[np.ndarray] = []
    surf_w_chunks: list[np.ndarray] = []
    surf_anc_chunks: list[np.ndarray] = []
    surf_dx_chunks: list[np.ndarray] = []
    surf_dy_chunks: list[np.ndarray] = []
    free_kvb_chunks: list[np.ndarray] = []
    free_w_chunks: list[np.ndarray] = []
    frame_cache: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = []

    for i in range(n_frames):
        _, _, d_g, inc_g = prepped_frames[i]
        p_arr = np.asarray(poses[i], dtype=np.float64)
        R_ac = R_align.T @ p_arr[:3, :3]
        t_a = p_arr[:3, 3] @ R_align
        w_pitch = float(np.clip(1.0 - abs(float(R_ac[2, 2])) ** 2, 0.08, 1.0)) ** 2

        d_sub = d_g[off_s::stride, off_s::stride].astype(np.float64)
        inc_sub = inc_g[off_s::stride, off_s::stride].astype(np.float64)
        ok_sub = np.isfinite(d_sub) & (d_sub > 0.0) & (inc_sub > 0.0)

        tof_i = sparse_tofs[i] if i < len(sparse_tofs) else None
        st_i = sparse_statuses[i] if (sparse_statuses is not None and i < len(sparse_statuses)) else None
        r5 = np.empty(0, dtype=np.int64)
        c5 = np.empty(0, dtype=np.int64)
        z5 = np.empty(0, dtype=np.float64)
        if tof_i is not None and tof_i.shape == (height, width):
            m_s5 = np.isfinite(tof_i) & (tof_i > 0.0)
            if st_i is not None and np.any(st_i != 0):
                m_s5 &= st_i == 5
            r5, c5 = np.where(m_s5)
            if len(r5) > 0:
                z5 = tof_i[r5, c5].astype(np.float64)

        w_anc_sub = np.zeros(d_sub.shape, dtype=np.float64)
        if len(r5) >= 1 and np.any(ok_sub):
            r5_f = r5.astype(np.float64)
            c5_f = c5.astype(np.float64)
            if len(r5) >= 2:
                d2_55 = (r5_f[:, None] - r5_f[None, :]) ** 2 + (c5_f[:, None] - c5_f[None, :]) ** 2
                nn_5 = np.min(np.where(d2_55 > 0.0, d2_55, np.inf), axis=1)
                fin5 = np.isfinite(nn_5)
                d_nn_i = float(np.median(np.sqrt(nn_5[fin5]))) if np.any(fin5) else 0.14 * float(max(height, width))
            else:
                d_nn_i = 0.14 * float(max(height, width))
            d_nn_i = max(d_nn_i, 4.0)

            d_at_5 = d_g[r5, c5].astype(np.float64)
            ov_m = d_at_5 > 0.0
            if int(np.count_nonzero(ov_m)) >= 4:
                sig_log_i = float(np.clip(1.4826 * float(np.median(np.abs(np.log(d_at_5[ov_m] / z5[ov_m])))), 0.025, 0.12))
            else:
                sig_log_i = 0.045

            vs_ok = vs_g[ok_sub].astype(np.float64)
            us_ok = us_g[ok_sub].astype(np.float64)
            d2_pix = (vs_ok[:, None] - r5_f[None, :]) ** 2 + (us_ok[:, None] - c5_f[None, :]) ** 2
            nn_k = np.argmin(d2_pix, axis=1)
            d_px = np.sqrt(d2_pix[np.arange(len(nn_k)), nn_k])
            w_anc_sub[ok_sub] = np.exp(
                -0.5 * (d_px / (0.45 * d_nn_i)) ** 4
                - 0.5 * (np.log(np.maximum(d_sub[ok_sub], 1e-6) / np.maximum(z5[nn_k], 1e-6)) / (2.0 * sig_log_i)) ** 2
            )

        m_fac = float(motion_factors[i]) if i < len(motion_factors) else 1.0
        base_prec_sub = (inc_sub ** 2) * (rad_sub ** 2) * (m_fac ** 2) * w_pitch
        w_surf_sub = base_prec_sub * (0.20 + 0.80 * w_anc_sub)
        I_ray_sub = base_prec_sub * (0.06 + 0.94 * w_anc_sub)

        if np.any(ok_sub):
            z_ok = d_sub[ok_sub]
            pts_c = np.column_stack([ray_ux_sub[ok_sub] * z_ok, ray_vy_sub[ok_sub] * z_ok, z_ok])
            dirs_a_ok = pts_c @ R_ac.T
            pts_a = dirs_a_ok + t_a[None, :]
            signed_d = pts_a[:, :2] @ hull_eq[:, :2].T + hull_eq[:, 2][None, :]
            in_interior = (
                (np.max(signed_d, axis=1) <= -hull_inset)
                & (pts_a[:, 2] >= z_floor_est + 0.06 * h_est)
                & (pts_a[:, 2] <= z_ceil_est - 0.04 * h_est)
            )
            if np.any(in_interior):
                d_xy = dirs_a_ok[in_interior, :2]
                d_nrm = np.maximum(np.linalg.norm(d_xy, axis=1), 1e-6)
                kvb_i = _pack_aligned_view(pts_a[in_interior], _vbins_aligned(dirs_a_ok[in_interior]))
                u_kvb, inv_u = np.unique(kvb_i, return_inverse=True)
                w_max_i = np.zeros(len(u_kvb), dtype=np.float64)
                a_max_i = np.zeros(len(u_kvb), dtype=np.float64)
                dx_sum_i = np.zeros(len(u_kvb), dtype=np.float64)
                dy_sum_i = np.zeros(len(u_kvb), dtype=np.float64)
                np.maximum.at(w_max_i, inv_u, w_surf_sub[ok_sub][in_interior])
                np.maximum.at(a_max_i, inv_u, w_anc_sub[ok_sub][in_interior])
                np.add.at(dx_sum_i, inv_u, d_xy[:, 0] / d_nrm)
                np.add.at(dy_sum_i, inv_u, d_xy[:, 1] / d_nrm)
                surf_kvb_chunks.append(u_kvb)
                surf_w_chunks.append(w_max_i)
                surf_anc_chunks.append(a_max_i)
                surf_dx_chunks.append(dx_sum_i)
                surf_dy_chunks.append(dy_sum_i)

        if len(z5) > 0:
            dir5_c = np.column_stack(
                [(c5.astype(np.float64) - cx) / fx, (r5.astype(np.float64) - cy) / fy, np.ones(len(z5), dtype=np.float64)]
            )
            cos5_cam = np.clip(1.0 / np.maximum(np.linalg.norm(dir5_c, axis=1), 1e-6), 0.1, 1.0)
            max_carve_d = z5 - tau_occ
            valid_f5 = max_carve_d > (2.0 * v_sz)
            if np.any(valid_f5):
                t0_f = 2.0 * v_sz
                n_steps_5 = min(48, max(8, int(round(float(np.median(z5[valid_f5])) / v_sz))))
                t_steps = t0_f + np.linspace(0.0, 1.0, n_steps_5, dtype=np.float64)[None, :] * np.maximum(
                    max_carve_d[valid_f5, None] - t0_f, 0.0
                )
                dir5_a = dir5_c[valid_f5] @ R_ac.T
                pts_free = t_a[None, None, :] + t_steps[:, :, None] * dir5_a[:, None, :]
                w_free_pts = np.broadcast_to((w_pitch * (cos5_cam[valid_f5] ** 2))[:, None], t_steps.shape).ravel()
                kvb_f = _pack_aligned_view(pts_free.reshape(-1, 3), np.repeat(_vbins_aligned(dir5_a), n_steps_5))
                u_kf, inv_f = np.unique(kvb_f, return_inverse=True)
                wf_max = np.zeros(len(u_kf), dtype=np.float64)
                np.maximum.at(wf_max, inv_f, w_free_pts)
                free_kvb_chunks.append(u_kf)
                free_w_chunks.append(wf_max)

        frame_cache.append(
            (d_sub, w_anc_sub, I_ray_sub, R_ac, t_a, r5 if len(r5) > 0 else None, c5 if len(c5) > 0 else None)
        )

    if not surf_kvb_chunks:
        return depths_out

    all_s_kvb = np.concatenate(surf_kvb_chunks)
    all_s_w = np.concatenate(surf_w_chunks)
    all_s_anc = np.concatenate(surf_anc_chunks)
    all_s_dx = np.concatenate(surf_dx_chunks)
    all_s_dy = np.concatenate(surf_dy_chunks)
    u_s_kvb, inv_s = np.unique(all_s_kvb, return_inverse=True)
    w_s_vb = np.zeros(len(u_s_kvb), dtype=np.float64)
    a_s_vb = np.zeros(len(u_s_kvb), dtype=np.float64)
    dx_vb = np.zeros(len(u_s_kvb), dtype=np.float64)
    dy_vb = np.zeros(len(u_s_kvb), dtype=np.float64)
    np.maximum.at(w_s_vb, inv_s, all_s_w)
    np.maximum.at(a_s_vb, inv_s, all_s_anc)
    np.add.at(dx_vb, inv_s, all_s_dx)
    np.add.at(dy_vb, inv_s, all_s_dy)

    u_vkeys, inv_vk = np.unique(u_s_kvb >> 5, return_inverse=True)
    sum_vb = np.zeros(len(u_vkeys), dtype=np.float64)
    max_vb = np.zeros(len(u_vkeys), dtype=np.float64)
    max_anc_vk = np.zeros(len(u_vkeys), dtype=np.float64)
    cnt_vb = np.zeros(len(u_vkeys), dtype=np.int64)
    dx_vk = np.zeros(len(u_vkeys), dtype=np.float64)
    dy_vk = np.zeros(len(u_vkeys), dtype=np.float64)
    np.add.at(sum_vb, inv_vk, w_s_vb)
    np.maximum.at(max_vb, inv_vk, w_s_vb)
    np.maximum.at(max_anc_vk, inv_vk, a_s_vb)
    np.add.at(cnt_vb, inv_vk, 1)
    np.add.at(dx_vk, inv_vk, dx_vb)
    np.add.at(dy_vk, inv_vk, dy_vb)
    e_surf = sum_vb - max_vb

    pos_m = (cnt_vb >= 2) & (e_surf > 0.04) & (max_anc_vk >= 0.25)
    if not np.any(pos_m):
        return depths_out
    cand_vk = u_vkeys[pos_m]
    cand_score = e_surf[pos_m].copy()
    cdx = dx_vk[pos_m]
    cdy = dy_vk[pos_m]

    c_ix = (cand_vk >> 38) & 0x7FFFF
    c_iy = (cand_vk >> 19) & 0x7FFFF
    c_iz = cand_vk & 0x7FFFF

    # Self-calibrated height continuity bounded below by room height h_est so solitary low
    # fixtures in column-free rooms are not misclassified as full-height structural columns.
    iz_floor_v = int(np.floor((z_floor_est - origin_ref[2]) / v_sz)) + COORD_OFF
    iz_surf_top = int(np.percentile(c_iz, 98.0)) if len(c_iz) > 0 else int(np.max(c_iz))
    min_col_span_vox = max(1, int(round(0.42 * h_est / v_sz)))
    obs_span_vox = int(round(0.68 * max(iz_surf_top - iz_floor_v, 1)))
    iz_tall_req = iz_floor_v + max(obs_span_vox, min_col_span_vox)
    col_s = (c_ix << 19) | c_iy
    u_cs, inv_cs = np.unique(col_s, return_inverse=True)
    max_surf_iz = np.zeros(len(u_cs), dtype=np.int64)
    np.maximum.at(max_surf_iz, inv_cs, c_iz)
    reaches_top = np.zeros(len(cand_vk), dtype=bool)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            q_c = (np.clip(c_ix + ox, 0, COORD_MAX) << 19) | np.clip(c_iy + oy, 0, COORD_MAX)
            q_i = np.searchsorted(u_cs, q_c)
            q_ic = np.minimum(q_i, len(u_cs) - 1)
            reaches_top |= (q_i < len(u_cs)) & (u_cs[q_ic] == q_c) & (max_surf_iz[q_ic] >= iz_tall_req)
    cand_score[~reaches_top] = 0.0
    if not np.any(cand_score > 0.04):
        return depths_out

    if free_kvb_chunks:
        u_f_kvb, inv_fk = np.unique(np.concatenate(free_kvb_chunks), return_inverse=True)
        w_f_vb = np.zeros(len(u_f_kvb), dtype=np.float64)
        np.maximum.at(w_f_vb, inv_fk, np.concatenate(free_w_chunks))
        uf_vkeys, inv_fv = np.unique(u_f_kvb >> 5, return_inverse=True)
        e_free = np.zeros(len(uf_vkeys), dtype=np.float64)
        np.add.at(e_free, inv_fv, w_f_vb)

        pos_idx = np.searchsorted(uf_vkeys, cand_vk)
        pos_idx_c = np.minimum(pos_idx, len(uf_vkeys) - 1)
        hit_free = (pos_idx < len(uf_vkeys)) & (uf_vkeys[pos_idx_c] == cand_vk)
        cand_score[hit_free] -= 2.50 * e_free[pos_idx_c[hit_free]]

        iz_clim = int(np.floor((z_ceil_est - 0.08 * h_est - origin_ref[2]) / v_sz)) + COORD_OFF

        # Ray-interior +2.0-voxel 3x3 upper status=5 free-space cancellation (rejects finite-height fixtures)
        d_n = np.maximum(np.hypot(cdx, cdy), 1e-6)
        b_ix = np.clip(np.round(c_ix + 2.0 * (cdx / d_n)).astype(np.int64), 0, COORD_MAX)
        b_iy = np.clip(np.round(c_iy + 2.0 * (cdy / d_n)).astype(np.int64), 0, COORD_MAX)
        f_ix = (uf_vkeys >> 38) & 0x7FFFF
        f_iy = (uf_vkeys >> 19) & 0x7FFFF
        f_iz = uf_vkeys & 0x7FFFF
        valid_uf = (e_free >= 0.15) & (f_iz <= iz_clim)
        if np.any(valid_uf):
            u_cf, inv_cf = np.unique((f_ix[valid_uf] << 19) | f_iy[valid_uf], return_inverse=True)
            max_free_iz = np.zeros(len(u_cf), dtype=np.int64)
            np.maximum.at(max_free_iz, inv_cf, f_iz[valid_uf])
            has_free_above = np.zeros(len(cand_vk), dtype=bool)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    q_c = (np.clip(b_ix + ox, 0, COORD_MAX) << 19) | np.clip(b_iy + oy, 0, COORD_MAX)
                    q_i = np.searchsorted(u_cf, q_c)
                    q_ic = np.minimum(q_i, len(u_cf) - 1)
                    has_free_above |= (q_i < len(u_cf)) & (u_cf[q_ic] == q_c) & (max_free_iz[q_ic] >= c_iz + 2)
            cand_score[has_free_above] = 0.0

    surv_m = cand_score > 0.04
    if not np.any(surv_m):
        return depths_out
    surv_vk = cand_vk[surv_m]
    surv_sc = cand_score[surv_m]

    # Horizontal-only 5-cell cross dilation (zero vertical expansion across fixture lids)
    ix_s = (surv_vk >> 38) & 0x7FFFF
    iy_s = (surv_vk >> 19) & 0x7FFFF
    iz_s = surv_vk & 0x7FFFF
    dil_vks: list[np.ndarray] = []
    dil_scs: list[np.ndarray] = []
    for dx_o, dy_o in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        nx_c = np.clip(ix_s + dx_o, 0, COORD_MAX)
        ny_c = np.clip(iy_s + dy_o, 0, COORD_MAX)
        dil_vks.append((nx_c << 38) | (ny_c << 19) | iz_s)
        dil_scs.append(surv_sc)
    dil_vkeys, inv_d = np.unique(np.concatenate(dil_vks), return_inverse=True)
    dil_scores = np.zeros(len(dil_vkeys), dtype=np.float64)
    np.maximum.at(dil_scores, inv_d, np.concatenate(dil_scs))

    gated_out: list[np.ndarray] = []
    n_dil = len(dil_vkeys)
    ny_s, nx_s = (len(ys_s), len(xs_s))
    rmap = np.minimum(np.arange(height, dtype=np.int64) // stride, ny_s - 1)
    cmap = np.minimum(np.arange(width, dtype=np.int64) // stride, nx_s - 1)

    for i in range(n_frames):
        d_raw = depths_out[i]
        d_sub, w_anc_sub, I_ray_sub, R_ac, t_a, r5_i, c5_i = frame_cache[i]
        unanc_m = np.isfinite(d_sub) & (d_sub > clear_margin + 2.5 * v_sz) & (w_anc_sub < 0.25)
        if not np.any(unanc_m):
            gated_out.append(d_raw)
            continue

        d_u = d_sub[unanc_m]
        dir_u_a = np.column_stack([ray_ux_sub[unanc_m], ray_vy_sub[unanc_m], np.ones(len(d_u), dtype=np.float64)]) @ R_ac.T
        t0_u = 2.0 * v_sz
        t1_u = d_u - clear_margin
        m_steps = min(40, max(12, int(round(float(np.median(d_u)) / (1.5 * v_sz)))))
        ts_u = t0_u + np.linspace(0.0, 1.0, m_steps, dtype=np.float64)[None, :] * np.maximum(
            t1_u[:, None] - t0_u, 0.0
        )
        vks_u = _pack_aligned_only((t_a[None, None, :] + ts_u[:, :, None] * dir_u_a[:, None, :]).reshape(-1, 3))
        q_idx = np.searchsorted(dil_vkeys, vks_u)
        q_idx_c = np.minimum(q_idx, n_dil - 1)
        q_hit = (q_idx < n_dil) & (dil_vkeys[q_idx_c] == vks_u)
        sc_u = np.where(q_hit, dil_scores[q_idx_c], 0.0).reshape(len(d_u), m_steps)
        block_u = np.max(sc_u, axis=1) > (1.20 * I_ray_sub[unanc_m])
        if not np.any(block_u):
            gated_out.append(d_raw)
            continue

        block_sub = np.zeros((ny_s, nx_s), dtype=bool)
        rr_u, cc_u = np.nonzero(unanc_m)
        block_sub[rr_u[block_u], cc_u[block_u]] = True

        out_i = d_raw.copy()
        block_full = block_sub[rmap[:, None], cmap[None, :]].copy()
        if r5_i is not None and c5_i is not None and sparse_tofs[i] is not None:
            tof_i = sparse_tofs[i]
            for rk, ck in zip(r5_i, c5_i):
                zk = float(tof_i[rk, ck])
                r0_k, r1_k = max(0, int(rk) - 1), min(height, int(rk) + 2)
                c0_k, c1_k = max(0, int(ck) - 1), min(width, int(ck) + 2)
                box_d = out_i[r0_k:r1_k, c0_k:c1_k]
                prot = (box_d > 0.0) & (np.abs(box_d - zk) <= 0.04 * zk)
                block_full[r0_k:r1_k, c0_k:c1_k] &= ~prot

        out_i[block_full] = 0.0
        gated_out.append(out_i)

    return gated_out


class ReconstructionService:
    _last_trajectory: np.ndarray | None = None
    _last_layout: dict | None = None
    _last_gravity: np.ndarray | None = None
    _last_tsdf_poses: list[np.ndarray] | None = None
    _last_s5_world: np.ndarray | None = None

    def __init__(self) -> None:
        self._last_trajectory = None
        self._last_layout = None
        self._last_gravity = None
        self._last_tsdf_poses = None
        self._last_s5_world = None

    def integrate_tsdf(
        self,
        depths: list[np.ndarray],
        poses: list[np.ndarray],
        intrinsics: np.ndarray,
        colors: list[np.ndarray],
        bounds_min: np.ndarray | None = None,
        bounds_max: np.ndarray | None = None,
        max_grid_res: int = 384,
        sparse_tofs: list[np.ndarray] | None = None,
        sparse_statuses: list[np.ndarray] | None = None,
    ) -> o3d.geometry.TriangleMesh:
        if len(colors) != len(depths) or len(poses) != len(depths):
            raise ValueError("TSDF input lengths do not match.")
        if not depths:
            return o3d.geometry.TriangleMesh()

        self._last_trajectory = np.array(
            [np.asarray(p, dtype=float)[:3, 3] for p in poses], dtype=float
        )
        self._last_layout = None
        self._last_tsdf_poses = (
            [np.asarray(p, dtype=np.float64).copy() for p in poses]
            if len(poses) >= 8
            else None
        )
        self._last_s5_world = None

        height, width = depths[0].shape
        weight = radial_confidence_weight(height, width, intrinsics)
        motion_factors = compute_pose_motion_factors(poses)
        fx = float(intrinsics[0, 0])
        fy = float(intrinsics[1, 1])
        cx = float(intrinsics[0, 2])
        cy = float(intrinsics[1, 2])
        if not (0.0 <= cx < width) or not (0.0 <= cy < height):
            logger.warning("Principal point (cx, cy) is outside the depth map frame.")

        o3d_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width, height, fx, fy, cx, cy
        )

        z_scene_med, z_scene_p98 = _estimate_tsdf_scene_depth_stats(depths, sparse_tofs)
        depth_trunc_dyn = max(8.0 * z_scene_med, 5.0 * z_scene_p98)
        s5_world_chunks: list[np.ndarray] = []
        sup_world_chunks: list[np.ndarray] = []

        def _run_integrate(vol):
            n_frames = len(depths)
            for depth, color in zip(depths, colors):
                if depth.shape != (height, width):
                    raise ValueError("TSDF input shapes do not match.")
                if color.shape != (height, width, 3):
                    raise ValueError("TSDF input shapes do not match.")

            def _backproject_mask(
                m_pix: np.ndarray, tof_arr: np.ndarray, p_arr: np.ndarray
            ) -> np.ndarray | None:
                if not np.any(m_pix):
                    return None
                r_i, c_i = np.where(m_pix)
                z_i = tof_arr[r_i, c_i].astype(np.float64)
                pts_cam_i = np.column_stack(
                    [
                        (c_i.astype(np.float64) - cx) / max(fx, 1e-6) * z_i,
                        (r_i.astype(np.float64) - cy) / max(fy, 1e-6) * z_i,
                        z_i,
                    ]
                )
                return (pts_cam_i @ p_arr[:3, :3].T) + p_arr[:3, 3]

            def _prep_tsdf_frame(
                i: int,
            ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
                depth = depths[i]
                pose = poses[i]
                s5_world_i: np.ndarray | None = None
                sup_world_i: np.ndarray | None = None
                if sparse_tofs is not None and i < len(sparse_tofs) and sparse_tofs[i] is not None:
                    tof_i = sparse_tofs[i]
                    st_i = (
                        sparse_statuses[i]
                        if (sparse_statuses is not None and i < len(sparse_statuses))
                        else None
                    )
                    m_valid_t = np.isfinite(tof_i) & (tof_i > 0.0)
                    m_s5 = m_valid_t.copy()
                    m_sup = m_valid_t.copy()
                    if st_i is not None and np.any(st_i != 0):
                        m_s5 &= st_i == 5
                        m_sup &= st_i == 5
                    p_arr = np.asarray(pose, dtype=np.float64)
                    s5_world_i = _backproject_mask(m_s5, tof_i, p_arr)
                    sup_world_i = _backproject_mask(m_sup, tof_i, p_arr)
                    depth = rectify_and_gate_depth_bridging(
                        depth, tof_i, st_i
                    )
                m_fac = motion_factors[i] if i < len(motion_factors) else 1.0
                min_cos_i = 0.12 + 0.08 * (1.0 - m_fac)
                tau_i = TSDF_RADIAL_WEIGHT_TAU + 0.10 * (1.0 - m_fac)
                inc_weight = compute_depth_incidence_weight(
                    depth, intrinsics, min_cos_theta=min_cos_i
                )
                # Gate radial vignette with weight and grazing/silhouette with inc_weight > 0
                # (avoid multiplying three [0,1] factors against RADIAL_WEIGHT_TAU=0.50 which wipes out oblique walls)
                radial_eff = weight * (0.85 + 0.15 * float(m_fac))
                depth_gated = apply_radial_gate(depth, radial_eff, tau=tau_i)
                depth_gated = np.where(inc_weight > 0.0, depth_gated, 0.0).astype(np.float32)
                return s5_world_i, sup_world_i, depth_gated, inc_weight

            if n_frames >= 8:
                with ThreadPoolExecutor(max_workers=4) as _tsdf_pool:
                    prepped_frames = list(_tsdf_pool.map(_prep_tsdf_frame, range(n_frames)))
            else:
                prepped_frames = [_prep_tsdf_frame(i) for i in range(n_frames)]

            depths_for_vol = _gate_unanchored_carving_against_multiview_surface(
                prepped_frames,
                poses,
                intrinsics,
                sparse_tofs,
                sparse_statuses,
                rad_weight=weight,
                motion_factors=motion_factors,
                voxel_length=float(getattr(vol, "voxel_length", z_scene_med * VOXEL_LENGTH)),
                sdf_trunc=float(getattr(vol, "sdf_trunc", z_scene_med * SDF_TRUNC)),
                gravity=self._last_gravity,
            )

            for i, ((s5_chunk_i, sup_chunk_i, _, _), depth_gated, pose, color) in enumerate(
                zip(prepped_frames, depths_for_vol, poses, colors)
            ):
                if s5_chunk_i is not None:
                    s5_world_chunks.append(s5_chunk_i)
                if sup_chunk_i is not None:
                    sup_world_chunks.append(sup_chunk_i)
                color_img = o3d.geometry.Image(
                    np.ascontiguousarray(color, dtype=np.uint8)
                )
                depth_img = o3d.geometry.Image(
                    np.ascontiguousarray(depth_gated, dtype=np.float32)
                )
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    color_img,
                    depth_img,
                    depth_scale=1.0,
                    depth_trunc=depth_trunc_dyn,
                    convert_rgb_to_intensity=False,
                )
                R = pose[0:3, 0:3]
                t = pose[0:3, 3]
                pose_inv = np.eye(4)
                pose_inv[0:3, 0:3] = R.T
                pose_inv[0:3, 3] = -R.T @ t
                vol.integrate(rgbd, o3d_intrinsic, pose_inv)
                del color_img, depth_img, rgbd
            del prepped_frames
            m = vol.extract_triangle_mesh()
            vol.reset()
            return m

        volume = create_tsdf_grid(
            poses,
            depths=depths,
            intrinsics=intrinsics,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            max_grid_res=max_grid_res,
            sparse_tofs=sparse_tofs,
        )
        mesh = _run_integrate(volume)

        if len(mesh.triangles) > 0 and (s5_world_chunks or sup_world_chunks) and len(poses) >= 8:
            pts_s5_world = np.vstack(s5_world_chunks) if s5_world_chunks else np.vstack(sup_world_chunks)
            pts_sup_world = np.vstack(sup_world_chunks) if sup_world_chunks else pts_s5_world
            self._last_s5_world = np.asarray(pts_s5_world, dtype=np.float64).copy()
            if len(pts_sup_world) >= 64:
                from scipy.spatial import cKDTree
                from app.services.plane_segmentation import align_rotation, is_usable_gravity

                # Sensor-only gravity leveling (fallback to camera-down + PCA smallest-variance Z)
                r_grav = None
                if self._last_gravity is not None and is_usable_gravity(self._last_gravity):
                    g_vec = np.asarray(self._last_gravity, dtype=np.float64).reshape(3)
                    g_nrm = float(np.linalg.norm(g_vec))
                    if g_nrm > 1e-6:
                        r_grav = align_rotation(g_vec / g_nrm)
                if r_grav is None:
                    cam_pos = np.asarray([p[:3, 3] for p in poses], dtype=np.float64)
                    cam_down = np.mean([p[:3, 1] for p in poses], axis=0)
                    c_cam = cam_pos - np.mean(cam_pos, axis=0)
                    _, eigvecs_cam = np.linalg.eigh((c_cam.T @ c_cam) / float(max(len(c_cam), 1)))
                    z_ax = eigvecs_cam[:, 0]
                    if float(np.linalg.norm(cam_down)) > 1e-6 and float(np.dot(z_ax, cam_down)) < 0.0:
                        z_ax = -z_ax
                    r_grav = align_rotation(z_ax / max(float(np.linalg.norm(z_ax)), 1e-9))

                s5_grav = pts_sup_world @ r_grav.T
                c_xy = s5_grav[:, :2] - np.mean(s5_grav[:, :2], axis=0)
                eig_xy = np.linalg.eigvalsh((c_xy.T @ c_xy) / float(len(c_xy)))
                span_xy_diag = float(
                    np.linalg.norm(
                        np.percentile(s5_grav[:, :2], 98.0, axis=0)
                        - np.percentile(s5_grav[:, :2], 2.0, axis=0)
                    )
                )
                if eig_xy[1] > 1e-6 and (eig_xy[0] / eig_xy[1]) >= 0.12 and span_xy_diag > 1e-4:
                    # O(2)-equivariant minimal bounding area alignment over [0, pi/2)
                    xy_sample = s5_grav[:, :2]
                    if len(xy_sample) > 4096:
                        xy_sample = xy_sample[np.linspace(0, len(xy_sample) - 1, 4096, dtype=np.int64)]
                    thetas = np.linspace(0.0, 0.5 * np.pi, 90, endpoint=False)
                    best_area = float("inf")
                    theta_s5 = 0.0
                    for th in thetas:
                        ct, st = float(np.cos(th)), float(np.sin(th))
                        rx = xy_sample[:, 0] * ct + xy_sample[:, 1] * st
                        ry = -xy_sample[:, 0] * st + xy_sample[:, 1] * ct
                        ux_lo, ux_hi = np.percentile(rx, [2.0, 98.0])
                        vy_lo, vy_hi = np.percentile(ry, [2.0, 98.0])
                        area = float((ux_hi - ux_lo) * (vy_hi - vy_lo))
                        if area < best_area:
                            best_area = area
                            theta_s5 = float(th)
                    c_th, s_th = float(np.cos(theta_s5)), float(np.sin(theta_s5))
                    r2_s5 = np.array([[c_th, s_th], [-s_th, c_th]], dtype=np.float64)

                    s5_uv = s5_grav[:, :2] @ r2_s5.T
                    s5_uvz = np.column_stack([s5_uv, s5_grav[:, 2]])
                    p01_uv = np.percentile(s5_uv, 1.0, axis=0)
                    p99_uv = np.percentile(s5_uv, 99.0, axis=0)
                    p02_uv = np.percentile(s5_uv, 2.0, axis=0)
                    p98_uv = np.percentile(s5_uv, 98.0, axis=0)
                    p03_uv = np.percentile(s5_uv, 3.0, axis=0)
                    p97_uv = np.percentile(s5_uv, 97.0, axis=0)
                    p01_z, p02_z, p98_z, p99_z = np.percentile(s5_grav[:, 2], [1.0, 2.0, 98.0, 99.0])
                    L_s5 = max(float(np.linalg.norm(p98_uv - p02_uv)), 1e-3)

                    verts_world = np.asarray(mesh.vertices, dtype=np.float64)
                    tris = np.asarray(mesh.triangles, dtype=np.int64)
                    verts_grav = verts_world @ r_grav.T
                    verts_uvz = np.column_stack([verts_grav[:, :2] @ r2_s5.T, verts_grav[:, 2]])

                    s5_pcd = o3d.geometry.PointCloud()
                    s5_pcd.points = o3d.utility.Vector3dVector(s5_uvz)
                    s5_ds = np.asarray(
                        s5_pcd.voxel_down_sample(max(0.02 * L_s5, 1e-4)).points,
                        dtype=np.float64,
                    )
                    if len(s5_ds) > 0:
                        sup_tree = cKDTree(s5_ds)
                        out_z = (verts_uvz[:, 2] < (p01_z - 0.020 * L_s5)) | (
                            verts_uvz[:, 2] > (p99_z + 0.020 * L_s5)
                        )
                        out_uv = np.any(
                            (verts_uvz[:, :2] < (p01_uv - 0.022 * L_s5))
                            | (verts_uvz[:, :2] > (p99_uv + 0.022 * L_s5)),
                            axis=1,
                        )
                        tri_centroids = np.mean(verts_uvz[tris], axis=1)
                        c_dists, _ = sup_tree.query(tri_centroids, k=1)
                        in_interior_env = (
                            (tri_centroids[:, 0] >= p03_uv[0])
                            & (tri_centroids[:, 0] <= p97_uv[0])
                            & (tri_centroids[:, 1] >= p03_uv[1])
                            & (tri_centroids[:, 1] <= p97_uv[1])
                            & (tri_centroids[:, 2] >= p02_z)
                            & (tri_centroids[:, 2] <= p98_z)
                        )
                        drop_tri = np.any(out_z[tris] | out_uv[tris], axis=1) | (
                            (~in_interior_env) & (c_dists > 0.055 * L_s5)
                        )
                        n_drop = int(np.count_nonzero(drop_tri))
                        if 0 < n_drop < int(0.70 * len(tris)):
                            mesh.remove_triangles_by_mask(drop_tri)
                            mesh.remove_unreferenced_vertices()

        for i in range(len(depths)):
            depths[i] = None
            colors[i] = None
        gc.collect()
        return mesh

    def regularize_mesh_planar_surfaces(
        self,
        mesh: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
        layout: dict,
        gravity: np.ndarray | None,
        *,
        max_snap_dist_m: float | None = None,
        normal_cos_min: float = 0.55,
        snap_strength: float = 0.92,
        alpha: float | None = None,
        gate_normals_world: np.ndarray | None = None,
    ):
        """Planar-Guided Mesh Regularization / Soft Planar Snapping (Pillar 2.1).

        For vertices/points lying within `max_snap_dist_m` (default `0.025 * l_char`) of
        structural wall, floor, or ceiling planes and having surface normals compatible with
        the plane normal (`|n_v . n_p| >= normal_cos_min`), applies smooth bilateral
        plateau-cosine projection toward the architectural plane to eliminate depth-completion
        ripple while preserving interior fixture and perpendicular trim geometry.
        """
        if alpha is not None:
            snap_strength = float(alpha)
        if mesh is None or not isinstance(layout, dict):
            return mesh
        is_pcd = isinstance(mesh, o3d.geometry.PointCloud)
        pts_world = (
            np.asarray(mesh.points, dtype=float)
            if is_pcd
            else np.asarray(mesh.vertices, dtype=float)
        )
        if len(pts_world) == 0:
            return mesh

        verts_dict = layout.get("vertices")
        walls_list = layout.get("walls")
        if not isinstance(verts_dict, dict) or not isinstance(walls_list, list) or len(walls_list) == 0:
            return mesh

        work_mesh = copy.deepcopy(mesh)
        l_char_pre = max(_characteristic_layout_length(layout, pts_world), 1e-3)
        has_normals = False
        orig_had_normals = False
        if is_pcd:
            orig_had_normals = bool(work_mesh.has_normals() and len(work_mesh.normals) == len(pts_world))
            if not orig_had_normals:
                if len(pts_world) >= 12:
                    try:
                        work_mesh.estimate_normals(
                            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                                radius=0.035 * l_char_pre, max_nn=24
                            )
                        )
                    except Exception:
                        pass
            if work_mesh.has_normals() and len(work_mesh.normals) == len(pts_world):
                norms_world = np.asarray(work_mesh.normals, dtype=float)
                has_normals = True
            else:
                norms_world = np.zeros_like(pts_world)
        else:
            if len(work_mesh.triangles) > 0:
                if not work_mesh.has_vertex_normals() or len(work_mesh.vertex_normals) != len(pts_world):
                    work_mesh.compute_vertex_normals()
                norms_world = np.asarray(work_mesh.vertex_normals, dtype=float)
                has_normals = True
                orig_had_normals = True
            elif work_mesh.has_vertex_normals() and len(work_mesh.vertex_normals) == len(pts_world):
                norms_world = np.asarray(work_mesh.vertex_normals, dtype=float)
                has_normals = True
                orig_had_normals = True
            else:
                norms_world = np.zeros_like(pts_world)

        r_tot, t_tot = _compute_layout_world_to_canon(layout, gravity)
        pts_canon = (pts_world @ r_tot.T) + t_tot
        norms_canon = (norms_world @ r_tot.T) if has_normals else np.zeros_like(pts_canon)
        use_external_gate = False
        if gate_normals_world is not None and len(gate_normals_world) == len(pts_world):
            gn_arr = np.asarray(gate_normals_world, dtype=float)
            if (
                gn_arr.shape == pts_world.shape
                and bool(np.all(np.isfinite(gn_arr)))
                and bool(np.any(np.linalg.norm(gn_arr, axis=1) > 1e-12))
            ):
                norms_gate_canon = gn_arr @ r_tot.T
                has_normals = True
                use_external_gate = True
        if not use_external_gate:
            if not is_pcd and has_normals and len(work_mesh.triangles) >= 200:
                tris_gate = np.asarray(work_mesh.triangles, dtype=np.int64)
                norms_gate_canon = (
                    _compute_edge_smoothed_gate_normals(pts_world, tris_gate, norms_world) @ r_tot.T
                )
            else:
                norms_gate_canon = norms_canon

        L_char = max(_characteristic_layout_length(layout, pts_canon), 1e-3)
        height_m = float(walls_list[0].get("height_meters", 2.4))
        diag = layout.get("diagnostics") if isinstance(layout.get("diagnostics"), dict) else {}
        ceil_peak = diag.get("ceiling_peak_m")
        if isinstance(ceil_peak, (int, float)) and float(ceil_peak) > 0.1 * L_char:
            ceil_z_ref = float(ceil_peak)
        else:
            z_p985 = float(np.percentile(pts_canon[:, 2], 98.5)) if len(pts_canon) > 0 else height_m
            ceil_z_ref = z_p985 if abs(height_m - z_p985) > 0.018 * L_char else height_m
        v_xy_list = [
            [float(vc[0]), float(vc[1])]
            for vc in verts_dict.values()
            if isinstance(vc, (list, tuple)) and len(vc) >= 2
        ]
        if len(v_xy_list) >= 3:
            v_xy_arr = np.asarray(v_xy_list, dtype=float)
            xy_min = np.min(v_xy_arr, axis=0)
            xy_max = np.max(v_xy_arr, axis=0)
            rx_min, ry_min = xy_min - 0.022 * L_char
            rx_max, ry_max = xy_max + 0.022 * L_char
            in_room_xy = (
                (pts_canon[:, 0] >= rx_min)
                & (pts_canon[:, 0] <= rx_max)
                & (pts_canon[:, 1] >= ry_min)
                & (pts_canon[:, 1] <= ry_max)
            )
        else:
            in_room_xy = None
        d_max = 0.025 * L_char if max_snap_dist_m is None else max(float(max_snap_dist_m), 1e-5)
        d_core = 0.72 * d_max
        alpha_val = float(np.clip(snap_strength, 0.0, 1.0))

        def _plateau_cosine_weight(d_vals: np.ndarray) -> np.ndarray:
            t = np.clip((d_vals - d_core) / max(d_max - d_core, 1e-6), 0.0, 1.0)
            return alpha_val * (np.cos(0.5 * np.pi * t) ** 2)

        # Protect interior fixture vertices that lie inside detected 3D obstacle bounding boxes
        # and away from the immediate wall surface (> 0.012 * L_char from wall plane)
        is_interior_fixture = np.zeros(len(pts_canon), dtype=bool)
        for obs in layout.get("obstacles", []) or []:
            bmin = obs.get("bbox_min")
            bmax = obs.get("bbox_max")
            if isinstance(bmin, (list, tuple)) and isinstance(bmax, (list, tuple)) and len(bmin) >= 3 and len(bmax) >= 3:
                in_obs = (
                    (pts_canon[:, 0] >= float(bmin[0]) + 0.012 * L_char)
                    & (pts_canon[:, 0] <= float(bmax[0]) - 0.012 * L_char)
                    & (pts_canon[:, 1] >= float(bmin[1]) + 0.012 * L_char)
                    & (pts_canon[:, 1] <= float(bmax[1]) - 0.012 * L_char)
                    & (pts_canon[:, 2] >= float(bmin[2]) - 0.006 * L_char)
                    & (pts_canon[:, 2] <= float(bmax[2]) + 0.010 * L_char)
                )
                is_interior_fixture |= in_obs

        pts_reg = pts_canon.copy()
        n_pts = len(pts_reg)
        best_abs_d = np.full(n_pts, np.inf, dtype=float)
        best_signed_d = np.zeros(n_pts, dtype=float)
        best_plane_n = np.zeros((n_pts, 3), dtype=float)

        # 1. Assign every non-fixture vertex/point to its nearest structural boundary plane
        #    (walls, floor z=0, ceiling z=ceil_z_ref) so corner vertices never get overwritten.
        for w in walls_list:
            v_refs = w.get("joints") or w.get("vertices") or []
            if not isinstance(v_refs, list) or len(v_refs) < 2:
                continue
            p_a = verts_dict.get(v_refs[0])
            p_b = verts_dict.get(v_refs[1])
            if p_a is None or p_b is None or len(p_a) < 2 or len(p_b) < 2:
                continue
            a = np.array([float(p_a[0]), float(p_a[1])], dtype=float)
            b = np.array([float(p_b[0]), float(p_b[1])], dtype=float)
            seg = b - a
            seg_len = float(np.linalg.norm(seg))
            if seg_len <= 1e-5 * L_char:
                continue
            t_hat = seg / seg_len
            n_hat = np.array([-t_hat[1], t_hat[0]], dtype=float)

            rel_xy = pts_canon[:, :2] - a
            along = rel_xy @ t_hat
            signed_d = rel_xy @ n_hat
            abs_d = np.abs(signed_d)

            in_wall_band = (
                (~is_interior_fixture)
                & (along >= -0.012 * L_char)
                & (along <= seg_len + 0.012 * L_char)
                & (pts_canon[:, 2] >= -0.010 * L_char)
                & (pts_canon[:, 2] <= ceil_z_ref + 0.010 * L_char)
                & (abs_d <= d_max)
            )
            if has_normals:
                cos_n = np.abs(
                    norms_gate_canon[:, 0] * n_hat[0] + norms_gate_canon[:, 1] * n_hat[1]
                )
                in_wall_band &= cos_n >= float(normal_cos_min)

            closer = in_wall_band & (abs_d < best_abs_d)
            if np.any(closer):
                best_abs_d[closer] = abs_d[closer]
                best_signed_d[closer] = signed_d[closer]
                best_plane_n[closer, 0] = n_hat[0]
                best_plane_n[closer, 1] = n_hat[1]
                best_plane_n[closer, 2] = 0.0

        # 2. Evaluate floor (z = 0) and ceiling (z = ceil_z_ref) within room XY footprint
        if in_room_xy is None:
            in_room_xy = np.ones(n_pts, dtype=bool)

        floor_d = np.abs(pts_canon[:, 2])
        in_floor = (~is_interior_fixture) & in_room_xy & (floor_d <= d_max)
        if has_normals:
            in_floor &= np.abs(norms_gate_canon[:, 2]) >= float(normal_cos_min)
        closer_fl = in_floor & (floor_d < best_abs_d)
        if np.any(closer_fl):
            best_abs_d[closer_fl] = floor_d[closer_fl]
            best_signed_d[closer_fl] = pts_canon[closer_fl, 2]
            best_plane_n[closer_fl, 0] = 0.0
            best_plane_n[closer_fl, 1] = 0.0
            best_plane_n[closer_fl, 2] = 1.0

        ceil_signed = pts_canon[:, 2] - ceil_z_ref
        ceil_d = np.abs(ceil_signed)
        in_ceil = (~is_interior_fixture) & in_room_xy & (ceil_d <= d_max)
        if has_normals:
            in_ceil &= np.abs(norms_gate_canon[:, 2]) >= float(normal_cos_min)
        closer_cl = in_ceil & (ceil_d < best_abs_d)
        if np.any(closer_cl):
            best_abs_d[closer_cl] = ceil_d[closer_cl]
            best_signed_d[closer_cl] = ceil_signed[closer_cl]
            best_plane_n[closer_cl, 0] = 0.0
            best_plane_n[closer_cl, 1] = 0.0
            best_plane_n[closer_cl, 2] = 1.0

        snapped_mask = np.isfinite(best_abs_d) & (best_abs_d <= d_max)
        if np.any(snapped_mask):
            d_sub = best_abs_d[snapped_mask]
            w_snap = _plateau_cosine_weight(d_sub)
            pts_reg[snapped_mask] -= (w_snap * best_signed_d[snapped_mask])[:, None] * best_plane_n[snapped_mask]
            if is_pcd and orig_had_normals:
                n_sub = norms_canon[snapped_mask]
                pn_sub = best_plane_n[snapped_mask]
                sgn = np.where(np.sum(n_sub * pn_sub, axis=1) >= 0.0, 1.0, -1.0)
                target_n = sgn[:, None] * pn_sub
                w_n = np.where(d_sub <= 0.92 * d_max, alpha_val, w_snap)
                blended = (1.0 - w_n[:, None]) * n_sub + w_n[:, None] * target_n
                bnrm = np.linalg.norm(blended, axis=1, keepdims=True)
                norms_canon[snapped_mask] = blended / np.maximum(bnrm, 1e-8)

        pts_world_reg = (pts_reg - t_tot) @ r_tot
        if is_pcd:
            work_mesh.points = o3d.utility.Vector3dVector(pts_world_reg)
            if not orig_had_normals:
                work_mesh.normals = o3d.utility.Vector3dVector()
            else:
                work_mesh.normals = o3d.utility.Vector3dVector(norms_canon @ r_tot)
        else:
            work_mesh.vertices = o3d.utility.Vector3dVector(pts_world_reg)
            if len(work_mesh.triangles) > 0:
                work_mesh.compute_triangle_normals()
                work_mesh.compute_vertex_normals()
                if np.any(snapped_mask) and alpha_val > 0.0:
                    d_sub_m = best_abs_d[snapped_mask]
                    w_snap_m = _plateau_cosine_weight(d_sub_m)
                    w_n = np.clip(w_snap_m / max(alpha_val, 1e-6), 0.0, 1.0)
                    vn_world = np.asarray(work_mesh.vertex_normals, dtype=float).copy()
                    pn_world = best_plane_n[snapped_mask] @ r_tot
                    sgn_m = np.where(np.sum(vn_world[snapped_mask] * pn_world, axis=1) >= 0.0, 1.0, -1.0)
                    target_m = sgn_m[:, None] * pn_world
                    blended_m = (1.0 - w_n[:, None]) * vn_world[snapped_mask] + w_n[:, None] * target_m
                    mnrm = np.linalg.norm(blended_m, axis=1, keepdims=True)
                    vn_world[snapped_mask] = blended_m / np.maximum(mnrm, 1e-8)
                    work_mesh.vertex_normals = o3d.utility.Vector3dVector(vn_world)
        return work_mesh

    def smooth_and_heal_tsdf_mesh(
        self,
        mesh: o3d.geometry.TriangleMesh,
        layout: dict | None = None,
        gravity: np.ndarray | None = None,
    ) -> o3d.geometry.TriangleMesh:
        if mesh is None or len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            return mesh

        if layout is not None:
            self._last_layout = layout
        if gravity is not None:
            self._last_gravity = gravity
        work = copy.deepcopy(mesh)
        work = _decimate_if_needed(work, target_triangles=HIGH_RES_QEM_TRIANGLE_LIMIT)
        if len(work.vertices) == 0 or len(work.triangles) == 0:
            return work
        grav_use = gravity if gravity is not None else self._last_gravity
        if (
            isinstance(layout, dict)
            and self._last_tsdf_poses is not None
            and len(self._last_tsdf_poses) >= 8
        ):
            work = reconcile_mesh_wall_bands_to_layout(work, layout, grav_use)
        work = _prune_tsdf_sensor_backfaces_and_envelope(
            work,
            poses=self._last_tsdf_poses,
            s5_world=self._last_s5_world,
            gravity=grav_use,
            layout=layout if isinstance(layout, dict) else None,
        )
        if len(work.vertices) == 0 or len(work.triangles) == 0:
            return work

        l_char = _characteristic_layout_length(layout)
        v_before = np.asarray(work.vertices, dtype=float).copy()
        obs_mask = np.zeros(len(v_before), dtype=bool)
        if isinstance(layout, dict) and layout.get("obstacles"):
            r_tot, t_tot = _compute_layout_world_to_canon(layout, gravity)
            pts_canon = (v_before @ r_tot.T) + t_tot
            for obs in layout.get("obstacles", []) or []:
                if not isinstance(obs, dict):
                    continue
                bmin = obs.get("bbox_min")
                bmax = obs.get("bbox_max")
                if (
                    isinstance(bmin, (list, tuple))
                    and isinstance(bmax, (list, tuple))
                    and len(bmin) >= 3
                    and len(bmax) >= 3
                ):
                    in_obs = (
                        (pts_canon[:, 0] >= float(bmin[0]) + 0.012 * l_char)
                        & (pts_canon[:, 0] <= float(bmax[0]) - 0.012 * l_char)
                        & (pts_canon[:, 1] >= float(bmin[1]) + 0.012 * l_char)
                        & (pts_canon[:, 1] <= float(bmax[1]) - 0.012 * l_char)
                        & (pts_canon[:, 2] >= float(bmin[2]) - 0.006 * l_char)
                        & (pts_canon[:, 2] <= float(bmax[2]) + 0.010 * l_char)
                    )
                    obs_mask |= in_obs

        work = work.filter_smooth_taubin(number_of_iterations=3)
        if np.any(obs_mask):
            v_taubin = np.asarray(work.vertices, dtype=float).copy()
            v_taubin[obs_mask] = v_before[obs_mask]
            work.vertices = o3d.utility.Vector3dVector(v_taubin)

        if len(work.triangles) > 0:
            work.compute_vertex_normals()

        if isinstance(layout, dict):
            work = self.regularize_mesh_planar_surfaces(
                work,
                layout,
                gravity,
                max_snap_dist_m=0.025 * l_char,
                normal_cos_min=0.55,
                snap_strength=0.96,
            )
            work = _prune_disconnected_mesh_islands(
                work,
                trajectory=self._last_trajectory,
                gravity=gravity if gravity is not None else self._last_gravity,
                layout=layout if isinstance(layout, dict) else None,
            )
            if len(work.triangles) > 0 and not work.has_vertex_normals():
                work.compute_vertex_normals()
        return work

    def export_mesh_artifacts(
        self,
        mesh: o3d.geometry.TriangleMesh,
        session_dir: str,
        *,
        target_triangles: int = QEM_TRIANGLE_LIMIT,
        already_regularized: bool = False,
    ) -> None:
        glb_tmp = os.path.join(session_dir, "reconstructed.tmp.glb")
        ply_tmp = os.path.join(session_dir, "reconstructed.tmp.ply")
        glb_final = os.path.join(session_dir, "reconstructed.glb")
        ply_final = os.path.join(session_dir, "reconstructed.ply")
        try:
            if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
                raise ValueError("TSDF produced empty mesh.")
            eff_limit = target_triangles if target_triangles and target_triangles > 0 else QEM_TRIANGLE_LIMIT
            if already_regularized and mesh.has_vertex_normals() and len(mesh.triangles) <= eff_limit:
                export_mesh = mesh
            else:
                export_mesh = copy.deepcopy(mesh)
                if not export_mesh.has_vertex_normals():
                    export_mesh.compute_vertex_normals()
                export_mesh = _decimate_if_needed(export_mesh, target_triangles=target_triangles)
            l_char = _characteristic_layout_length(self._last_layout)
            snap_band_m = max(0.025 * l_char, 1e-5)
            if isinstance(self._last_layout, dict) and not already_regularized:
                export_mesh = self.regularize_mesh_planar_surfaces(
                    export_mesh,
                    self._last_layout,
                    self._last_gravity,
                    max_snap_dist_m=snap_band_m,
                    normal_cos_min=0.55,
                    snap_strength=0.96,
                )
            if not already_regularized:
                export_mesh = _prune_disconnected_mesh_islands(
                    export_mesh,
                    trajectory=self._last_trajectory,
                    gravity=self._last_gravity,
                    layout=self._last_layout if isinstance(self._last_layout, dict) else None,
                )
            if len(export_mesh.triangles) > 0 and not export_mesh.has_vertex_normals():
                export_mesh.compute_vertex_normals()
            if export_mesh.has_vertex_normals():
                vn = np.asarray(export_mesh.vertex_normals, dtype=np.float64).copy()
                vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
                bad_vn = (~np.isfinite(vn_len[:, 0])) | (vn_len[:, 0] < 1e-8)
                needs_vn_fix = bool(
                    np.any(bad_vn)
                    or (len(vn_len) > 0 and float(np.max(np.abs(vn_len[:, 0] - 1.0))) > 1e-4)
                )
                if needs_vn_fix:
                    if export_mesh is mesh:
                        export_mesh = copy.deepcopy(mesh)
                    if np.any(bad_vn):
                        export_mesh.compute_vertex_normals()
                        vn_fb = np.asarray(export_mesh.vertex_normals, dtype=np.float64)
                        vn[bad_vn] = vn_fb[bad_vn]
                        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
                        still_bad = (~np.isfinite(vn_len[:, 0])) | (vn_len[:, 0] < 1e-8)
                        if np.any(still_bad):
                            vn[still_bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                            vn_len[still_bad] = 1.0
                    export_mesh.vertex_normals = o3d.utility.Vector3dVector(vn / np.maximum(vn_len, 1e-12))
            ok_glb = write_triangle_mesh_glb(export_mesh, glb_tmp)
            if len(export_mesh.triangles) > 0 and (
                export_mesh is not mesh
                or not export_mesh.has_triangle_normals()
                or len(export_mesh.triangle_normals) != len(export_mesh.triangles)
            ):
                export_mesh.compute_triangle_normals()
            use_tri_n = len(export_mesh.triangles) > 0
            pcd = _sample_mesh_points_deterministic(
                export_mesh,
                POINT_CLOUD_SAMPLE_POINTS,
                use_triangle_normal=use_tri_n,
                seed=42,
            )
            if not pcd.has_colors():
                raise ValueError("TSDF produced empty mesh.")
            if isinstance(self._last_layout, dict):
                gate_nrm_pcd: np.ndarray | None = None
                if (
                    self._last_tsdf_poses is not None
                    and len(self._last_tsdf_poses) >= 8
                    and pcd.has_normals()
                    and len(pcd.points) >= 1000
                ):
                    from scipy.spatial import cKDTree

                    ds = pcd.voxel_down_sample(max(0.012 * l_char, 1e-4))
                    if len(ds.points) >= 4:
                        ds.estimate_normals(
                            o3d.geometry.KDTreeSearchParamHybrid(
                                radius=max(0.045 * l_char, 1e-3), max_nn=64
                            )
                        )
                        if ds.has_normals() and len(ds.normals) == len(ds.points):
                            _, nn_ds = cKDTree(np.asarray(ds.points, dtype=np.float64)).query(
                                np.asarray(pcd.points, dtype=np.float64), k=1
                            )
                            orig_n = np.asarray(pcd.normals, dtype=np.float64)
                            mn = np.asarray(ds.normals, dtype=np.float64)[nn_ds]
                            sgn = np.where(
                                np.sum(mn * orig_n, axis=1, keepdims=True) >= 0.0, 1.0, -1.0
                            )
                            mn_oriented = mn * sgn
                            mn_nrm = np.linalg.norm(mn_oriented, axis=1, keepdims=True)
                            gate_nrm_pcd = mn_oriented / np.maximum(mn_nrm, 1e-12)
                pcd = self.regularize_mesh_planar_surfaces(
                    pcd,
                    self._last_layout,
                    self._last_gravity,
                    max_snap_dist_m=snap_band_m,
                    normal_cos_min=0.55,
                    snap_strength=0.98,
                    gate_normals_world=gate_nrm_pcd,
                )
            if callable(getattr(pcd, "has_normals", None)) and pcd.has_normals():
                pn = np.asarray(pcd.normals, dtype=np.float64).copy()
                pn_len = np.linalg.norm(pn, axis=1, keepdims=True)
                bad_pn = (~np.isfinite(pn_len[:, 0])) | (pn_len[:, 0] < 1e-8)
                if np.any(bad_pn):
                    pcd_fb = _sample_mesh_points_deterministic(
                        export_mesh,
                        POINT_CLOUD_SAMPLE_POINTS,
                        use_triangle_normal=True,
                        seed=42,
                    )
                    pn_fb = np.asarray(pcd_fb.normals, dtype=np.float64)
                    pn[bad_pn] = pn_fb[bad_pn]
                    pn_len = np.linalg.norm(pn, axis=1, keepdims=True)
                    still_bad_pn = (~np.isfinite(pn_len[:, 0])) | (pn_len[:, 0] < 1e-8)
                    if np.any(still_bad_pn):
                        pn[still_bad_pn] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        pn_len[still_bad_pn] = 1.0
                pcd.normals = o3d.utility.Vector3dVector(pn / np.maximum(pn_len, 1e-12))
            ok_ply = o3d.io.write_point_cloud(ply_tmp, pcd, write_ascii=False)
            if (
                not ok_glb
                or not ok_ply
                or not os.path.isfile(glb_tmp)
                or not os.path.isfile(ply_tmp)
                or os.path.getsize(glb_tmp) == 0
                or os.path.getsize(ply_tmp) == 0
            ):
                raise ValueError("Failed to write mesh artifacts.")
            os.replace(glb_tmp, glb_final)
            os.replace(ply_tmp, ply_final)
            if os.path.isfile(os.path.join(session_dir, "processed_vio_raw.csv")):
                _mark_pgo_applied_in_metadata(session_dir)
        finally:
            for tmp in (glb_tmp, ply_tmp):
                try:
                    if os.path.isfile(tmp):
                        os.unlink(tmp)
                except OSError:
                    pass

    def segment_planes(
        self,
        mesh: o3d.geometry.TriangleMesh,
        gravity: np.ndarray | None,
        trajectory: np.ndarray | None = None,
        *,
        vggt_prior=None,
        session_dir: str | None = None,
        ray_bundle=None,
    ) -> tuple[dict, o3d.geometry.PointCloud]:
        from app.services.plane_segmentation import (
            MESH_SAMPLE_POINTS,
            empty_layout,
            is_usable_gravity,
            segment_point_cloud,
        )

        empty_pcd = o3d.geometry.PointCloud()
        if gravity is not None and not is_usable_gravity(gravity):
            return empty_layout(gravity), empty_pcd

        self._last_trajectory = trajectory if trajectory is not None else self._last_trajectory
        self._last_gravity = gravity
        self._last_layout = None

        if isinstance(mesh, o3d.geometry.PointCloud):
            pcd = mesh
        elif hasattr(mesh, "triangles") and len(mesh.triangles) == 0 and len(mesh.vertices) > 0:
            pcd = o3d.geometry.PointCloud()
            pcd.points = mesh.vertices
            if mesh.has_vertex_colors():
                pcd.colors = mesh.vertex_colors
            if mesh.has_vertex_normals():
                pcd.normals = mesh.vertex_normals
        else:
            if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
                return empty_layout(gravity), empty_pcd

            try:
                mesh_for_seg = _decimate_if_needed(mesh)
                mesh_for_seg = _prune_disconnected_mesh_islands(
                    mesh_for_seg,
                    trajectory=self._last_trajectory,
                    gravity=gravity,
                    layout=None,
                )
                if not mesh_for_seg.has_triangle_normals():
                    if mesh_for_seg is mesh:
                        mesh_for_seg = copy.deepcopy(mesh_for_seg)
                    mesh_for_seg.compute_triangle_normals()
                pcd = _sample_mesh_points_deterministic(
                    mesh_for_seg,
                    MESH_SAMPLE_POINTS,
                    use_triangle_normal=True,
                    seed=42,
                )
            except Exception:
                return empty_layout(gravity), empty_pcd

        if len(pcd.points) == 0:
            return empty_layout(gravity), empty_pcd

        res, out_pcd = segment_point_cloud(
            pcd,
            gravity,
            trajectory=self._last_trajectory,
            vggt_prior=vggt_prior,
            session_dir=session_dir,
            ray_bundle=ray_bundle,
        )
        self._last_layout = res
        return res, out_pcd


    def export_svg(self, layout: dict, output_path: str) -> None:
        from app.services.floorplan import export_svg as export_floorplan_svg

        export_floorplan_svg(layout, output_path)

    def export_dxf(self, layout: dict, output_path: str) -> None:
        from app.services.floorplan import export_dxf as export_floorplan_dxf

        export_floorplan_dxf(layout, output_path)

    def export_whiteflat_ply(self, pcd: o3d.geometry.PointCloud, session_dir: str) -> None:
        if len(pcd.points) == 0:
            return
        os.makedirs(session_dir, exist_ok=True)
        painted = o3d.geometry.PointCloud(pcd)
        painted.normals = o3d.utility.Vector3dVector()
        n = len(painted.points)
        rgb = np.tile(np.array(WHITEFLAT_RGB, dtype=float) / 255.0, (n, 1))
        painted.colors = o3d.utility.Vector3dVector(rgb)
        tmp = os.path.join(session_dir, "reconstructed_whiteflat.tmp.ply")
        final = os.path.join(session_dir, "reconstructed_whiteflat.ply")
        try:
            ok = o3d.io.write_point_cloud(tmp, painted, write_ascii=False)
            if not ok or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
                return
            os.replace(tmp, final)
        finally:
            if os.path.isfile(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def export_visual_artifacts(
        self,
        mesh: o3d.geometry.TriangleMesh,
        layout: dict,
        gravity: np.ndarray | None,
        session_dir: str,
        number_of_points: int | None = None,
        vggt_prior=None,
    ) -> None:
        from app.services.visual_cloud import (
            build_visual_clouds,
            build_commercial_dollhouse_cloud,
            write_visual_ply,
            get_metric_vggt_cloud,
            build_poisson_mesh_from_cloud,
            complete_amodal_walls_and_floor,
            inpaint_small_structural_holes,
            layout_xy_polygon,
        )

        try:
            if isinstance(mesh, o3d.geometry.TriangleMesh) and len(mesh.triangles) > 0:
                mesh = _prune_disconnected_mesh_islands(
                    mesh,
                    trajectory=self._last_trajectory,
                    gravity=gravity if gravity is not None else self._last_gravity,
                    layout=layout if isinstance(layout, dict) else None,
                )
            xy_poly = layout_xy_polygon(layout) if isinstance(layout, dict) else np.zeros((0, 2))
            skip_vggt = (
                isinstance(layout, dict)
                and isinstance(layout.get("diagnostics"), dict)
                and isinstance(layout["diagnostics"].get("vggt_prior"), dict)
                and layout["diagnostics"]["vggt_prior"].get("skip_reason") == "disabled_by_config"
            )
            if skip_vggt:
                for stale_name in ("reconstructed_vggt_dense.ply", "reconstructed_poisson.glb"):
                    stale_path = os.path.join(session_dir, stale_name)
                    if os.path.isfile(stale_path):
                        try:
                            os.unlink(stale_path)
                        except OSError:
                            pass
            if vggt_prior is not None and hasattr(vggt_prior, "prior"):
                vggt_prior = vggt_prior.prior
            if vggt_prior is None and not skip_vggt:
                try:
                    from app.services.vggt_prior import load_vggt_prior
                    res = load_vggt_prior(session_dir)
                    vggt_prior = res.prior
                except Exception:
                    vggt_prior = None

            if vggt_prior is not None and hasattr(vggt_prior, "points") and len(vggt_prior.points) >= 50:
                if mesh is None:
                    ref_pts = None
                elif isinstance(mesh, o3d.geometry.PointCloud):
                    ref_pts = np.asarray(mesh.points) if len(mesh.points) else None
                else:
                    ref_pts = np.asarray(mesh.vertices) if len(mesh.vertices) else None
                pcd_room, pcd_vio = get_metric_vggt_cloud(
                    vggt_prior, layout, gravity, reference_points=ref_pts
                )
                if len(pcd_room.points) > 0:
                    base_visual, _ = build_visual_clouds(
                        mesh,
                        layout,
                        gravity,
                        number_of_points=number_of_points,
                        vggt_prior=vggt_prior,
                        precomputed_vggt_room=pcd_room,
                        build_dollhouse=False,
                        inpaint_holes=False,
                    )
                    canonical_cloud = base_visual if len(base_visual.points) >= 100 else pcd_room
                    canonical_shell = inpaint_small_structural_holes(
                        complete_amodal_walls_and_floor(
                            canonical_cloud,
                            layout,
                            remove_interior_clutter=False,
                            synthesize_unobserved_360=False,
                        ),
                        layout=layout,
                    )
                    visual = inpaint_small_structural_holes(
                        complete_amodal_walls_and_floor(
                            canonical_cloud,
                            layout,
                            remove_interior_clutter=False,
                            synthesize_unobserved_360=True,
                        ),
                        layout=layout,
                    )
                    dollhouse = build_commercial_dollhouse_cloud(
                        visual, layout
                    )
                    # 1. Export dense point clouds (keep TSDF reconstructed.ply intact)
                    write_visual_ply(canonical_cloud, session_dir, "reconstructed_vggt_dense.ply")
                    write_visual_ply(canonical_shell, session_dir, "reconstructed_canonical.ply")
                    write_visual_ply(visual, session_dir, "reconstructed_visual.ply")
                    write_visual_ply(dollhouse, session_dir, "reconstructed_dollhouse.ply")

                    # 2. Build Poisson surface reconstruction mesh (saved as reconstructed_poisson.glb, keep TSDF reconstructed.glb intact)
                    poisson_mesh = build_poisson_mesh_from_cloud(canonical_cloud, layout=layout, depth=8)
                    if len(poisson_mesh.vertices) > 0 and len(poisson_mesh.triangles) > 0:
                        glb_poisson = os.path.join(session_dir, "reconstructed_poisson.glb")
                        write_triangle_mesh_glb(poisson_mesh, glb_poisson)
                        logger.info(
                            "Exported Poisson mesh (%d triangles) to reconstructed_poisson.glb for session %s",
                            len(poisson_mesh.triangles), session_dir,
                        )
                        glb_final = os.path.join(session_dir, "reconstructed.glb")
                        if not os.path.isfile(glb_final):
                            write_triangle_mesh_glb(poisson_mesh, glb_final)
                    ply_final = os.path.join(session_dir, "reconstructed.ply")
                    if not os.path.isfile(ply_final):
                        write_visual_ply(
                            canonical_cloud,
                            session_dir,
                            "reconstructed.ply",
                        )
                    return

            base_visual, _ = build_visual_clouds(
                mesh,
                layout,
                gravity,
                number_of_points=number_of_points,
                build_dollhouse=False,
                inpaint_holes=False,
            )

            _amodal_cache: dict = {}

            def _build_cloud_variant(remove_clutter: bool, synth_360: bool):
                return inpaint_small_structural_holes(
                    complete_amodal_walls_and_floor(
                        base_visual,
                        layout,
                        remove_interior_clutter=remove_clutter,
                        synthesize_unobserved_360=synth_360,
                        _normals_already_oriented=True,
                        _shared_cache=_amodal_cache,
                    ),
                    layout=layout,
                    _normals_already_oriented=True,
                )

            with ThreadPoolExecutor(max_workers=3) as _ply_pool:
                canonical_shell = _build_cloud_variant(False, False)
                _w_futs = [
                    _ply_pool.submit(write_visual_ply, canonical_shell, session_dir, "reconstructed_canonical.ply"),
                ]
                visual = _build_cloud_variant(False, True)
                _w_futs.append(
                    _ply_pool.submit(write_visual_ply, visual, session_dir, "reconstructed_visual.ply"),
                )
                dollhouse = build_commercial_dollhouse_cloud(
                    visual, layout
                )
                _w_futs.append(
                    _ply_pool.submit(write_visual_ply, dollhouse, session_dir, "reconstructed_dollhouse.ply")
                )
                for _wf in _w_futs:
                    _wf.result()
            ply_final = os.path.join(session_dir, "reconstructed.ply")
            if not os.path.isfile(ply_final):
                write_visual_ply(visual, session_dir, "reconstructed.ply")
        except Exception:
            logger.exception("export_visual_artifacts failed")

    export_canonical_visual_cloud = export_visual_artifacts

