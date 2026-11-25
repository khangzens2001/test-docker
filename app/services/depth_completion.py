import os
import hashlib
import logging
import threading
from typing import Literal, NamedTuple
import numpy as np
from scipy.stats import rankdata
from scipy.ndimage import binary_dilation as _binary_dilation, label as _cc_label
from scipy.optimize import least_squares
from scipy.spatial import KDTree, cKDTree
from PIL import Image
from app.core.config import resolve_model_weights_path, settings
from app.core.cuda_guard import cuda_guard
from app.core.security import verify_weight_integrity
from app.core.model_utils import create_onnx_session_from_bytes
from app.services.semantic_perception import (
    disambiguate_recessed_regions_4way,
    estimate_gravity_locked_mirror_plane,
)
from app.services.vio_core.numba_accelerated import (
    JIT_ENABLED,
    nb_bilateral_log_scale_grid,
)


try:
    import cv2
except ImportError:
    cv2 = None

logger = logging.getLogger(__name__)

_ray_cache = {}
_ray_lock = threading.Lock()


def _resize_image(arr: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    w_tar, h_tar = target_size
    if cv2 is not None:
        return cv2.resize(arr, (w_tar, h_tar), interpolation=cv2.INTER_LINEAR)
    img = Image.fromarray(arr)
    resized = img.resize((w_tar, h_tar), Image.Resampling.BILINEAR)
    return np.array(resized)


class _LetterboxGeometry(NamedTuple):
    h_scaled: int
    w_scaled: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    sx: float
    sy: float
    fx_s: float
    fy_s: float
    cx_s: float
    cy_s: float


def _compute_letterbox_geometry(
    h_orig: int,
    w_orig: int,
    K: np.ndarray,
    target_size: tuple[int, int] = (518, 518),
) -> _LetterboxGeometry:
    h_tar, w_tar = int(target_size[0]), int(target_size[1])
    scale = (
        float(h_tar) / float(max(h_orig, w_orig))
        if h_tar == w_tar
        else min(float(h_tar) / float(h_orig), float(w_tar) / float(w_orig))
    )
    w_scaled = min(w_tar, max(1, int(round(scale * w_orig))))
    h_scaled = min(h_tar, max(1, int(round(scale * h_orig))))
    pad_left = (w_tar - w_scaled) // 2
    pad_top = (h_tar - h_scaled) // 2
    pad_right = w_tar - w_scaled - pad_left
    pad_bottom = h_tar - h_scaled - pad_top
    sx = float(w_scaled) / float(w_orig)
    sy = float(h_scaled) / float(h_orig)
    fx_s = float(K[0, 0]) * sx
    fy_s = float(K[1, 1]) * sy
    cx_s = float(K[0, 2]) * sx + 0.5 * (sx - 1.0) + float(pad_left)
    cy_s = float(K[1, 2]) * sy + 0.5 * (sy - 1.0) + float(pad_top)
    return _LetterboxGeometry(
        h_scaled,
        w_scaled,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        sx,
        sy,
        fx_s,
        fy_s,
        cx_s,
        cy_s,
    )


PLANE_INLIER_M = 0.05
PLANE_BEHIND_M = 0.15
PLANE_MIN_INLIERS = 12
PLANE_MIN_AABB_DIAG_M = 0.50
PLANE_MIN_STANDOFF_M = 0.45
PLANE_MIN_AXIS_SPAN_M = 0.30
PLANE_DENOM_EPS = 1e-6
PLANE_GRAZING_FACTOR = 1e-3
RANSAC_MIN_SAMPLE_DIST_M = 0.05
INLIER_HULL_DILATE_PX = 24
GHOST_RANGE_FLOOR_M = 2.50
CONTINUITY_SOBEL_ABS_M = 0.08
CONTINUITY_SOBEL_REL = 0.06
INPAINT_Z_MIN_M = 0.02
INPAINT_Z_MAX_M = 25.00
TOF_MIN_VALID_M = 0.020
TOF_MAX_VALID_M = 25.00
Z_CANONICAL_GEOM_REF_M = 1.50
# RGB-D indoor training near-clipping plane (ScanNet / NYUv2 / ARKitScenes: 0.40 m)
ONNX_DOMAIN_Z_MIN_M = 0.40
# STMicroelectronics VL53L8CX Datasheet (DS14151 Rev 5, Table 3) max 8x8 multizone linear range (400 cm)
ONNX_DOMAIN_Z_MAX_M = 4.00


def _frame_z_med(arr: np.ndarray, status: np.ndarray | None = None, default: float = 1.50) -> float:
    valid = np.isfinite(arr) & (arr > 1e-4)
    if not np.any(valid):
        return float(default)
    if status is not None and status.shape == arr.shape:
        s5 = valid & (status == 5)
        if np.any(s5):
            return max(float(np.median(arr[s5])), 1e-4)
    return max(float(np.median(arr[valid])), 1e-4)


def _onnx_metric_channel_envelope(z_med: float) -> float:
    """Haar-metric log-space proximal scale gauge on (R_+, dz/z) projecting z_med onto
    the joint [0.40 m, 4.00 m] RGB-D training / VL53L8CX 8x8 linear sensor manifold."""
    z = max(float(z_med), 1e-4)
    z_proj = float(np.clip(z, ONNX_DOMAIN_Z_MIN_M, ONNX_DOMAIN_Z_MAX_M))
    return max(z / z_proj, 1e-4)


def _sensor_noise_scale(z_med: float) -> float:
    """Two-regime VL53L8CX dToF noise scale (DS14151 Rev 5 Table 3): constant TDC
    jitter floor across [0.40 m, 4.00 m] and proportional shot-noise scaling outside."""
    return _onnx_metric_channel_envelope(z_med)


def _geometric_depth_scale(z_med: float) -> float:
    """Strictly linear homogeneous C^inf Sim(3) 3D threshold scale z_med / 1.50."""
    return max(float(z_med) / Z_CANONICAL_GEOM_REF_M, 1e-4)


def _dynamic_depth_bounds(z_med: float) -> tuple[float, float]:
    zm = max(float(z_med), 1e-3)
    return 0.03 * zm, 6.0 * zm


def analytical_z_plane(
    n: np.ndarray, D: float, K: np.ndarray, height: int, width: int
) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64).reshape(3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    vx = ((np.arange(width, dtype=np.float64) - cx) / fx)[None, :]
    vy = ((np.arange(height, dtype=np.float64) - cy) / fy)[:, None]
    denom = n[0] * vx + n[1] * vy + n[2]
    eps = max(PLANE_DENOM_EPS, PLANE_GRAZING_FACTOR * float(np.linalg.norm(n)))
    out = np.full((height, width), np.nan, dtype=np.float64)
    ok = np.abs(denom) >= eps
    out[ok] = -float(D) / denom[ok]
    out[ok & (out <= 0.0)] = np.nan
    return out


HORIZ_CEIL_MIN_ETA_M = 0.50
HORIZ_FLOOR_MAX_ETA_M = -0.50
HORIZ_CEIL_MIN_INLIERS = 4
HORIZ_FLOOR_MIN_INLIERS = 6


def _ransac_single_gravity_plane(
    points_xyz: np.ndarray,
    g_cam: np.ndarray,
    z_max_ghost: float | None = None,
    min_inliers: int = PLANE_MIN_INLIERS,
    s_ref: float | None = None,
) -> dict | None:
    pts = np.asarray(points_xyz, dtype=np.float64)
    g = np.asarray(g_cam, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g))
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min_inliers or gn < 1e-12:
        return None
    g = g / gn
    n_pts = len(pts)
    z_med_pts = max(float(np.median(pts[:, 2])), 1e-3)
    s_ref_val = (
        max(float(s_ref), 1e-4)
        if s_ref is not None
        else _geometric_depth_scale(z_med_pts)
    )
    sample_dist_thr = RANSAC_MIN_SAMPLE_DIST_M * s_ref_val
    inlier_thr = PLANE_INLIER_M * _sensor_noise_scale(z_med_pts)
    standoff_thr = (
        PLANE_MIN_STANDOFF_M * max(float(s_ref), 1e-4)
        if s_ref is not None
        else PLANE_MIN_STANDOFF_M
    )
    axis_span_thr = PLANE_MIN_AXIS_SPAN_M * s_ref_val
    aabb_diag_thr = PLANE_MIN_AABB_DIAG_M * s_ref_val

    best = None
    best_z = np.inf
    rng = np.random.default_rng(42)
    if n_pts <= 64:
        i_idx, j_idx = np.triu_indices(n_pts, k=1)
    else:
        all_count = n_pts * (n_pts - 1) // 2
        n_samples = min(2000, all_count)
        i_idx = rng.integers(0, n_pts, size=n_samples)
        j_idx = (i_idx + rng.integers(1, n_pts, size=n_samples)) % n_pts

    if len(i_idx) == 0:
        return None
    pts_i = pts[i_idx]
    pts_j = pts[j_idx]
    v = pts_j - pts_i
    v_norm = np.linalg.norm(v, axis=1)
    mask_v = v_norm >= sample_dist_thr
    if not np.any(mask_v):
        return None

    v = v[mask_v]
    pts_i = pts_i[mask_v]

    nt = np.cross(g[None, :], v)
    nn = np.linalg.norm(nt, axis=1)
    mask_n = nn >= 1e-9
    if not np.any(mask_n):
        return None

    nt = nt[mask_n]
    nn = nn[mask_n]
    pts_i = pts_i[mask_n]

    N = nt / nn[:, None]
    D = -np.sum(N * pts_i, axis=1)

    R = np.abs(pts @ N.T + D)
    inlier_mask = R < inlier_thr
    inlier_counts = np.sum(inlier_mask, axis=0)

    candidate_indices = np.flatnonzero(inlier_counts >= min_inliers)
    if len(candidate_indices) == 0:
        return None
    z_order = np.argsort(pts[:, 2])
    z_sorted = pts[z_order, 2]
    m_sorted = inlier_mask[z_order][:, candidate_indices]
    cnt = np.sum(m_sorted, axis=0)
    cs = np.cumsum(m_sorted, axis=0)
    r_lo = (cnt + 1) // 2
    r_hi = (cnt // 2) + 1
    idx_lo = np.argmax(cs >= r_lo[None, :], axis=0)
    idx_hi = np.argmax(cs >= r_hi[None, :], axis=0)
    med_z_all = 0.5 * (z_sorted[idx_lo] + z_sorted[idx_hi])

    valid_med = med_z_all >= standoff_thr
    if z_max_ghost is not None:
        valid_med &= med_z_all <= float(z_max_ghost)
    valid_pos = np.flatnonzero(valid_med)
    if len(valid_pos) == 0:
        return None

    order = valid_pos[np.argsort(med_z_all[valid_pos], kind="stable")]
    for pos in order:
        c_idx = int(candidate_indices[pos])
        med_z = float(med_z_all[pos])
        inlier_index = np.flatnonzero(inlier_mask[:, c_idx])
        xyz_i = pts[inlier_index]
        dx = float(xyz_i[:, 0].max() - xyz_i[:, 0].min())
        dy = float(xyz_i[:, 1].max() - xyz_i[:, 1].min())
        dz = float(xyz_i[:, 2].max() - xyz_i[:, 2].min())
        if dx < axis_span_thr and dy < axis_span_thr:
            continue
        if (dx * dx + dy * dy + dz * dz) ** 0.5 < aabb_diag_thr:
            continue
        best = {
            "n": N[c_idx],
            "D": float(D[c_idx]),
            "inlier_index": inlier_index,
            "median_z": med_z,
            "kind": "wall",
        }
        break
    return best


def _ransac_horizontal_gravity_plane(
    points_xyz: np.ndarray,
    g_cam: np.ndarray,
    z_max_ghost: float | None = None,
    s_ref: float | None = None,
) -> dict | None:
    """Fit a horizontal ceiling or floor plane (n || g_cam) with Furniture Protection Gate."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    g = np.asarray(g_cam, dtype=np.float64).reshape(3)
    gn = float(np.linalg.norm(g))
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < HORIZ_CEIL_MIN_INLIERS or gn < 1e-12:
        return None
    g = g / gn
    z_med_pts = max(float(np.median(pts[:, 2])), 1e-3)
    s_ref_val = (
        max(float(s_ref), 1e-4)
        if s_ref is not None
        else _geometric_depth_scale(z_med_pts)
    )
    inlier_thr = PLANE_INLIER_M * _sensor_noise_scale(z_med_pts)
    standoff_thr = (
        PLANE_MIN_STANDOFF_M * max(float(s_ref), 1e-4)
        if s_ref is not None
        else PLANE_MIN_STANDOFF_M
    )
    ceil_eta_thr = HORIZ_CEIL_MIN_ETA_M * s_ref_val
    floor_eta_thr = HORIZ_FLOOR_MAX_ETA_M * s_ref_val
    span_thr = 0.25 * s_ref_val

    # Height relative to camera along upward vertical (-g_cam)
    eta = -(pts @ g)

    # Tangent basis perpendicular to g
    ref = np.array([1.0, 0.0, 0.0]) if abs(g[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(g, ref)
    t1 /= float(np.linalg.norm(t1))
    t2 = np.cross(g, t1)

    best = None
    best_count = 0

    for kind, cand_mask, min_inl in (
        ("ceiling", eta >= ceil_eta_thr, HORIZ_CEIL_MIN_INLIERS),
        ("floor", eta <= floor_eta_thr, HORIZ_FLOOR_MIN_INLIERS),
    ):
        cand_idx = np.flatnonzero(cand_mask)
        if len(cand_idx) < min_inl:
            continue
        eta_cand = eta[cand_idx]
        diffs = np.abs(eta_cand[:, None] - eta_cand[None, :]) < inlier_thr
        counts = np.sum(diffs, axis=1)
        max_i = int(np.argmax(counts))
        if counts[max_i] < min_inl:
            continue
        inl_local = np.flatnonzero(diffs[max_i])
        inlier_index = cand_idx[inl_local]
        xyz_i = pts[inlier_index]
        med_z = float(np.median(xyz_i[:, 2]))
        if med_z < standoff_thr:
            continue
        if z_max_ghost is not None and med_z > float(z_max_ghost):
            continue

        u1 = xyz_i @ t1
        u2 = xyz_i @ t2
        span_u = float(u1.max() - u1.min())
        span_v = float(u2.max() - u2.min())
        if max(span_u, span_v) < span_thr:
            continue

        eta_med = float(np.median(eta[inlier_index]))
        if kind == "ceiling":
            n_h = g.copy()
            d_h = float(eta_med)
        else:
            n_h = -g.copy()
            d_h = float(-eta_med)

        if len(inlier_index) > best_count:
            best_count = len(inlier_index)
            best = {
                "n": n_h,
                "D": d_h,
                "inlier_index": inlier_index,
                "median_z": med_z,
                "kind": kind,
                "eta_med": eta_med,
            }
    return best


def fit_multi_planes_gravity_constrained(
    points_xyz: np.ndarray,
    g_cam: np.ndarray,
    z_max_ghost: float | None = None,
    max_planes: int = 3,
    min_inliers: int = PLANE_MIN_INLIERS,
    s_ref: float | None = None,
) -> list[dict]:
    """Fit up to max_planes distinct gravity-constrained vertical & horizontal planes sequentially."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min(min_inliers, HORIZ_CEIL_MIN_INLIERS):
        return []
    planes: list[dict] = []
    rem_mask = np.ones(len(pts), dtype=bool)
    for _ in range(max_planes):
        rem_idx = np.flatnonzero(rem_mask)
        if len(rem_idx) < min_inliers:
            break
        cand = _ransac_single_gravity_plane(
            pts[rem_idx], g_cam, z_max_ghost=z_max_ghost, min_inliers=min_inliers, s_ref=s_ref
        )
        if cand is None:
            break
        n_c = np.asarray(cand["n"], dtype=np.float64)
        if any(abs(float(np.dot(n_c, np.asarray(p["n"], dtype=np.float64)))) >= 0.85 for p in planes):
            rem_mask[rem_idx[cand["inlier_index"]]] = False
            continue
        global_inliers = rem_idx[cand["inlier_index"]]
        planes.append({
            "n": n_c,
            "D": float(cand["D"]),
            "inlier_index": global_inliers,
            "median_z": float(cand["median_z"]),
            "kind": cand.get("kind", "wall"),
        })
        rem_mask[global_inliers] = False

    # Fit horizontal ceiling/floor planes on remaining points
    for _ in range(2):
        if len(planes) >= max_planes:
            break
        rem_idx = np.flatnonzero(rem_mask)
        if len(rem_idx) < HORIZ_CEIL_MIN_INLIERS:
            break
        h_cand = _ransac_horizontal_gravity_plane(
            pts[rem_idx], g_cam, z_max_ghost=z_max_ghost, s_ref=s_ref
        )
        if h_cand is None:
            break
        global_inliers = rem_idx[h_cand["inlier_index"]]
        planes.append({
            "n": np.asarray(h_cand["n"], dtype=np.float64),
            "D": float(h_cand["D"]),
            "inlier_index": global_inliers,
            "median_z": float(h_cand["median_z"]),
            "kind": h_cand["kind"],
        })
        rem_mask[global_inliers] = False

    return planes


def find_gravity_aligned_planes(
    sparse_tof: np.ndarray,
    K: np.ndarray,
    g_cam: np.ndarray | None,
    min_inliers: int = 8,
    *,
    z_max_ghost: float | None = None,
    max_planes: int = 2,
) -> tuple[dict | None, np.ndarray | None, dict | None, np.ndarray | None, str]:
    """Detect primary and secondary gravity-aligned planes (vertical walls & horizontal ceiling/floor)."""
    if g_cam is None:
        return None, None, None, None, "no_gravity"
    h, w = sparse_tof.shape
    z_med = _frame_z_med(sparse_tof)
    z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
    rows, cols = np.where(np.isfinite(sparse_tof) & (sparse_tof >= z_min_dyn) & (sparse_tof <= z_max_dyn))
    if len(rows) < min(min_inliers, HORIZ_CEIL_MIN_INLIERS):
        return None, None, None, None, "too_few_points"
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = sparse_tof[rows, cols].astype(np.float64)
    x = (cols - cx) / fx * z
    y = (rows - cy) / fy * z
    pts = np.column_stack([x, y, z])

    raw_planes = fit_multi_planes_gravity_constrained(
        pts, g_cam, z_max_ghost=z_max_ghost, max_planes=max_planes, min_inliers=min_inliers
    )
    if not raw_planes:
        return None, None, None, None, "no_plane_ghost_cap"

    zmaps: list[np.ndarray] = []
    hulls: list[np.ndarray] = []
    for p in raw_planes:
        inl = p["inlier_index"]
        uv = np.column_stack([cols[inl], rows[inl]])
        p["uv"] = uv
        hull_u8 = inlier_support_mask(h, w, uv, dilate_px=INLIER_HULL_DILATE_PX)
        p["raw_hull_u8"] = hull_u8
        hull = hull_u8 > 0
        zmap = analytical_z_plane(p["n"], p["D"], K, h, w)
        hulls.append(hull)
        zmaps.append(zmap)

    sep_tol = 0.013 * z_med
    for j, p in enumerate(raw_planes):
        hull_j = hulls[j].copy()
        z_j = zmaps[j]
        for k, z_k in enumerate(zmaps):
            if k == j:
                continue
            both_finite = np.isfinite(z_j) & np.isfinite(z_k)
            closer_other = both_finite & (z_k < z_j - sep_tol)
            hull_j[closer_other] = False
        p["hull_mask"] = hull_j

    prim = raw_planes[0]
    prim_uv = prim["uv"]
    sec = raw_planes[1] if len(raw_planes) > 1 else None
    sec_uv = sec["uv"] if sec is not None else None
    return prim, prim_uv, sec, sec_uv, "trusted_inpaint"



def _fast_disk_dilate(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    """Fast binary disk dilation using Euclidean distanceTransform for radius >= 8."""
    r = int(radius)
    if r <= 0 or cv2 is None or not np.any(mask_u8):
        return mask_u8
    if r < 8:
        k = 2 * r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(mask_u8, kernel)
    inv = (mask_u8 == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (dist <= float(r)).astype(np.uint8)


def inlier_support_mask(
    height: int, width: int, uv: np.ndarray, dilate_px: int = INLIER_HULL_DILATE_PX
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if uv is None:
        return mask
    pts = np.asarray(uv, dtype=np.int32).reshape(-1, 2)
    if len(pts) == 0:
        return mask
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    if cv2 is None or len(pts) < 3:
        mask[pts[:, 1], pts[:, 0]] = 1
        return mask

    # Local connected-component support mask instead of global convexHull across whole image ([S4-3])
    # 1. Rasterize inlier points
    pt_mask = np.zeros((height, width), dtype=np.uint8)
    pt_mask[pts[:, 1], pts[:, 0]] = 1

    # 2. Adaptive bounded cluster kernel: connects nearby points belonging to the same surface,
    # without bridging large gaps across doorways or separate rooms
    tree = cKDTree(pts)
    nn_dists, _ = tree.query(pts, k=2)
    d_med = float(np.median(nn_dists[:, 1])) if len(pts) > 1 else 10.0
    close_rad = min(max(int(dilate_px), int(round(1.1 * d_med))), 40)
    dil_cluster = _fast_disk_dilate(pt_mask, close_rad)

    # 3. Find connected components of inlier clusters
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(dil_cluster, connectivity=8)

    # 4. Fill convex hull per connected component locally (avoids bridging doorways/corridors)
    for lab in range(1, nlab):
        in_comp = labels[pts[:, 1], pts[:, 0]] == lab
        comp_pts = pts[in_comp]
        if len(comp_pts) >= 3:
            hull = cv2.convexHull(comp_pts)
            cv2.fillConvexPoly(mask, hull, 1)
        elif len(comp_pts) > 0:
            mask[comp_pts[:, 1], comp_pts[:, 0]] = 1

    # 5. Dilate final support mask by bounded dilate_px
    eff_dilate = min(int(dilate_px), 24)
    if eff_dilate > 0:
        mask = _fast_disk_dilate(mask, eff_dilate)

    return mask


def pregate_sparse_tof(
    sparse_tof: np.ndarray,
    K: np.ndarray,
    plane: dict | None,
    inlier_uv: np.ndarray | None,
    z_max_ghost: float | None = None,
    secondary_uv: np.ndarray | None = None,
    sparse_status: np.ndarray | None = None,
    g_cam: np.ndarray | None = None,
    out_disambig: list | None = None,
) -> tuple[np.ndarray, int]:
    out = np.array(sparse_tof, dtype=np.float32, copy=True)
    z_med = _frame_z_med(out, sparse_status)
    z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
    behind_thr = PLANE_BEHIND_M * _sensor_noise_scale(z_med)
    rows, cols = np.where(np.isfinite(out) & (out >= z_min_dyn) & (out <= z_max_dyn))
    if len(rows) == 0:
        return out, 0
    if plane is None:
        if z_max_ghost is None:
            return out, 0
        ghost_mask = out[rows, cols] > float(z_max_ghost)
        dropped_rows = rows[ghost_mask]
        dropped_cols = cols[ghost_mask]
        out[dropped_rows, dropped_cols] = 0.0
        return out, int(np.count_nonzero(ghost_mask))

    h, w = out.shape
    dilate_px = max(INLIER_HULL_DILATE_PX, int(round(0.20 * max(h, w))))
    in_hull = np.zeros(len(rows), dtype=bool)
    if inlier_uv is not None and len(inlier_uv) > 0:
        pts = np.asarray(inlier_uv, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        if cv2 is not None and len(pts) >= 3:
            hull_pts = cv2.convexHull(pts)
            hull_i32 = np.round(np.asarray(hull_pts, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, hull_i32, 1)
            cv2.polylines(poly_mask, [hull_i32], True, 1, thickness=1)
            if dilate_px <= 0:
                in_hull = poly_mask[rows, cols] > 0
            else:
                dt = cv2.distanceTransform(1 - poly_mask, cv2.DIST_L2, 3)
                in_hull = dt[rows, cols] <= float(dilate_px) + 0.5
        elif len(pts) > 0:
            query_pts = np.column_stack((cols, rows))
            dists = np.min(np.linalg.norm(query_pts[:, None, :] - pts[None, :, :], axis=2), axis=1)
            in_hull = dists <= dilate_px

    if secondary_uv is not None and len(secondary_uv) > 0 and np.any(in_hull):
        sec_pts = np.asarray(secondary_uv, dtype=np.float32).reshape(-1, 2)
        sec_pts[:, 0] = np.clip(sec_pts[:, 0], 0, w - 1)
        sec_pts[:, 1] = np.clip(sec_pts[:, 1], 0, h - 1)
        hull_idx = np.flatnonzero(in_hull)
        query_pts = np.column_stack((cols[hull_idx], rows[hull_idx])).astype(np.float32)
        if len(query_pts) * len(sec_pts) > 2000:
            sec_dists, _ = cKDTree(sec_pts).query(query_pts, k=1)
        else:
            sec_dists = np.min(np.linalg.norm(query_pts[:, None, :] - sec_pts[None, :, :], axis=2), axis=1)
        in_hull[hull_idx] = sec_dists > float(INLIER_HULL_DILATE_PX)

    if not np.any(in_hull):
        return out, 0

    valid_rows = rows[in_hull]
    valid_cols = cols[in_hull]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    n = np.asarray(plane["n"], dtype=float).reshape(3)
    D = float(plane["D"])
    A, B, C = n[0], n[1], n[2]

    denom = A * (valid_cols - cx) / fx + B * (valid_rows - cy) / fy + C
    eps = max(PLANE_DENOM_EPS, PLANE_GRAZING_FACTOR * float(np.linalg.norm(n)))
    valid_denom = np.abs(denom) >= eps

    zp = np.full(valid_rows.shape, np.nan, dtype=float)
    zp[valid_denom] = -D / denom[valid_denom]
    zp[valid_denom & (zp <= 0.0)] = np.nan

    is_finite = np.isfinite(zp)
    drop_mask = is_finite & (out[valid_rows, valid_cols] > zp + behind_thr)
    if np.any(drop_mask):
        disambig = disambiguate_recessed_regions_4way(
            out, out, sparse_status, K, g_cam=g_cam, wall_plane=plane
        )
        if out_disambig is not None:
            out_disambig.append(disambig)
        in_alcove = disambig.alcove_mask[valid_rows, valid_cols]
        in_portal_or_mirror = (
            disambig.portal_mask[valid_rows, valid_cols]
            | disambig.mirror_glass_mask[valid_rows, valid_cols]
        )
        # Preserve 100% of ALCOVE_L_WING rays even if < 3 status=5 points in frame
        drop_mask[in_alcove] = False
        if sparse_status is not None and sparse_status.shape == out.shape:
            st_valid = sparse_status[valid_rows, valid_cols]
            # Disable open-door rescue for OPEN_PORTAL and M_mirror_glass
            s5_cand = drop_mask & (st_valid == 5) & (~in_portal_or_mirror)
            if np.count_nonzero(s5_cand) >= 1:
                r_s5_all, c_s5_all = np.where(
                    np.isfinite(out)
                    & (out >= z_min_dyn)
                    & (out <= z_max_dyn)
                    & (sparse_status == 5)
                    & (~disambig.portal_mask)
                    & (~disambig.mirror_glass_mask)
                )
                if len(r_s5_all) >= 2:
                    z_s5_all = out[r_s5_all, c_s5_all]
                    r_c = valid_rows[s5_cand]
                    c_c = valid_cols[s5_cand]
                    z_c = out[r_c, c_c]
                    d2_s5 = (r_c[:, None] - r_s5_all[None, :]) ** 2 + (c_c[:, None] - c_s5_all[None, :]) ** 2
                    rad2 = (0.22 * float(max(h, w))) ** 2
                    coherent_nb = (d2_s5 > 0) & (d2_s5 <= rad2) & (np.abs(z_c[:, None] - z_s5_all[None, :]) <= 0.06 * z_c[:, None])
                    keep_s5 = np.sum(coherent_nb, axis=1) >= 1
                    cand_indices = np.flatnonzero(s5_cand)
                    drop_mask[cand_indices[keep_s5]] = False
    out[valid_rows[drop_mask], valid_cols[drop_mask]] = 0.0
    return out, int(np.count_nonzero(drop_mask))


def flatten_mirror_cavity_depth(
    dense_metric: np.ndarray,
    sparse_status: np.ndarray | None,
    plane: np.ndarray | dict,
    K: np.ndarray,
    inlier_hull_mask: np.ndarray | None = None,
    precomputed_zmap: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Flatten mirror/glass/multipath phantom cavities inside a supported wall plane without touching foreground objects."""
    out = np.array(dense_metric, dtype=np.float32, copy=True)
    if sparse_status is None or sparse_status.shape != out.shape:
        return out, 0
    st = np.asarray(sparse_status, dtype=np.int32)
    anom_pts = (st != 0) & (st != 5) & (st != 6) & (st != 9) & (st != 15)
    if not np.any(anom_pts):
        return out, 0
    if isinstance(plane, dict):
        n = np.asarray(plane["n"], dtype=np.float64).reshape(3)
        D = float(plane["D"])
    else:
        p_arr = np.asarray(plane, dtype=np.float64).reshape(4)
        n, D = p_arr[:3], float(p_arr[3])
    h, w = out.shape
    zmap = (
        precomputed_zmap
        if (precomputed_zmap is not None and precomputed_zmap.shape == (h, w))
        else analytical_z_plane(n, D, K, h, w)
    )
    z_med = _frame_z_med(out, sparse_status)
    z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
    inlier_thr = PLANE_INLIER_M * _sensor_noise_scale(z_med)
    valid = np.isfinite(zmap) & (zmap >= z_min_dyn) & (zmap <= z_max_dyn)
    if inlier_hull_mask is not None:
        valid &= np.asarray(inlier_hull_mask) > 0
    if not np.any(valid):
        return out, 0

    # Only flatten pixels that bulge BEHIND the wall plane and intersect the detected mirror/glass anomaly region ([S4-3])
    # (open doorways, corridors, and alcoves deeper than the wall without mirror anomalies are NOT flattened)
    cavity_cand = valid & ((out > zmap + inlier_thr) | (out <= 0.0))
    if not np.any(cavity_cand):
        return out, 0

    if cv2 is not None:
        rad = max(28, int(round(0.08 * max(h, w))))
        anom_region = _fast_disk_dilate(anom_pts.astype(np.uint8), rad) > 0
    else:
        anom_region = anom_pts

    cavity_mask = cavity_cand & anom_region
    count = int(np.count_nonzero(cavity_mask))
    if count > 0:
        out[cavity_mask] = zmap[cavity_mask].astype(np.float32)
    return out, count


def _filter_far_s6_s9_outliers(
    work: np.ndarray,
    st: np.ndarray,
    K: np.ndarray | None,
    g_cam: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Filter invalid ToF statuses and apply geometry-aware upward-ray & 2D-hull gate to status 6 & 9."""
    out = np.array(work, dtype=np.float32, copy=True)
    st_arr = np.asarray(st, dtype=np.int32)
    if not np.any(st_arr != 0):
        return out, 0
    h, w = out.shape
    z_med_f = _frame_z_med(out, st_arr)
    z_min_f, z_max_f = _dynamic_depth_bounds(z_med_f)
    valid_tof = np.isfinite(out) & (out >= z_min_f) & (out <= z_max_f)
    is_s5 = st_arr == 5
    is_s6 = st_arr == 6
    is_s9 = st_arr == 9
    is_s15 = st_arr == 15
    is_valid_st_all = is_s5 | is_s6 | is_s9 | is_s15
    n_s6 = int(np.count_nonzero(valid_tof & is_s6))
    is_allowed_st = is_valid_st_all if n_s6 >= 3 else (is_s5 | is_s9 | is_s15)
    bad_st = valid_tof & (~is_allowed_st)
    dropped = 0
    if np.any(bad_st):
        dropped += int(np.count_nonzero(bad_st))
        out[bad_st] = 0.0

    anom_mask = (st_arr != 0) & (~is_valid_st_all)
    n_anom = int(np.count_nonzero(anom_mask))
    valid_tof = np.isfinite(out) & (out >= z_min_f) & (out <= z_max_f)
    s5_mask = valid_tof & is_s5
    s15_mask = valid_tof & is_s15
    n_s15 = int(np.count_nonzero(s15_mask))
    if n_anom >= 4 and n_s15 >= PLANE_MIN_INLIERS:
        anom_rows, anom_cols = np.where(anom_mask)
        pad_r = max(12, int(0.15 * h))
        pad_c = max(12, int(0.15 * w))
        r0_a = max(0, int(np.min(anom_rows)) - pad_r)
        r1_a = min(h, int(np.max(anom_rows)) + pad_r + 1)
        c0_a = max(0, int(np.min(anom_cols)) - pad_c)
        c1_a = min(w, int(np.max(anom_cols)) + pad_c + 1)
        anom_region = np.zeros((h, w), dtype=bool)
        anom_region[r0_a:r1_a, c0_a:c1_a] = True

        s15_in_anom = s15_mask & anom_region
        if int(np.count_nonzero(s15_in_anom)) >= 4:
            z_s15 = float(np.median(out[s15_in_anom]))
            thr_s15 = 1.35 * z_s15
            s5_front = s5_mask & anom_region & (out <= thr_s15)
            n_s5_front = int(np.count_nonzero(s5_front))
            z_front = float(np.median(out[s5_front | s15_in_anom])) if n_s5_front > 0 else z_s15
            thr_m = 1.35 * z_front
            cand_m = (
                anom_region
                & np.isfinite(out)
                & (out >= z_min_f)
                & (out <= z_max_f)
                & is_valid_st_all
            )
            if np.any(cand_m):
                r_m, c_m = np.where(cand_m)
                if K is not None and g_cam is not None and float(np.linalg.norm(g_cam)) > 1e-9:
                    g_hat_m = np.asarray(g_cam, dtype=np.float64).reshape(3)
                    g_hat_m /= float(np.linalg.norm(g_hat_m))
                    fx, fy = float(K[0, 0]), float(K[1, 1])
                    cx, cy = float(K[0, 2]), float(K[1, 2])
                    rx_m = (c_m - cx) / fx
                    ry_m = (r_m - cy) / fy
                    rz_m = np.ones_like(rx_m, dtype=np.float64)
                    rn_m = np.sqrt(rx_m * rx_m + ry_m * ry_m + rz_m * rz_m)
                    p_up_m = -(rx_m * g_hat_m[0] + ry_m * g_hat_m[1] + rz_m * g_hat_m[2]) / rn_m
                else:
                    p_up_m = np.zeros(len(r_m), dtype=np.float64)
                drop_m = (p_up_m < 0.35) & (out[r_m, c_m] > thr_m)
                if np.any(drop_m):
                    dropped += int(np.count_nonzero(drop_m))
                    out[r_m[drop_m], c_m[drop_m]] = 0.0
                    valid_tof = np.isfinite(out) & (out >= z_min_f) & (out <= z_max_f)
                    s5_mask = valid_tof & (st_arr == 5)

    valid_tof = np.isfinite(out) & (out >= z_min_f) & (out <= z_max_f)
    s69_mask = valid_tof & np.isin(st_arr, [6, 9])
    if np.count_nonzero(s5_mask) < 4 or not np.any(s69_mask):
        return out, dropped

    r5_all, c5_all = np.where(s5_mask)
    z5_all = out[r5_all, c5_all]
    if len(r5_all) >= 3 and cv2 is not None:
        near_uv = np.column_stack([c5_all, r5_all]).astype(np.int32)
        s5_near_hull = inlier_support_mask(h, w, near_uv, dilate_px=18) > 0
    elif len(r5_all) > 0:
        if cv2 is not None:
            s5_near_hull = _fast_disk_dilate(s5_mask.astype(np.uint8), 24) > 0
        else:
            s5_near_hull = s5_mask.copy()
    else:
        s5_near_hull = np.zeros((h, w), dtype=bool)

    rows_69, cols_69 = np.where(s69_mask)
    if K is not None and g_cam is not None:
        g_vec = np.asarray(g_cam, dtype=np.float64).reshape(3)
        gn = float(np.linalg.norm(g_vec))
    else:
        gn = 0.0

    if K is not None and gn > 1e-9:
        g_hat = g_vec / gn
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        rx = (cols_69 - cx) / fx
        ry = (rows_69 - cy) / fy
        rz = np.ones_like(rx, dtype=np.float64)
        rnorm = np.sqrt(rx * rx + ry * ry + rz * rz)
        p_up = -(rx * g_hat[0] + ry * g_hat[1] + rz * g_hat[2]) / rnorm
    else:
        p_up = np.zeros(len(rows_69), dtype=np.float64)

    d_69 = out[rows_69, cols_69]
    st_69 = st_arr[rows_69, cols_69]
    is_upward = p_up >= 0.35
    in_near_hull = s5_near_hull[rows_69, cols_69]
    d2_69 = (rows_69[:, None] - r5_all[None, :]) ** 2 + (cols_69[:, None] - c5_all[None, :]) ** 2
    nn_69 = np.argmin(d2_69, axis=1)
    z5_local = z5_all[nn_69]
    local_multipath_thr = 1.5 * z5_local
    # Only reject non-upward status {6, 9} points that lie INSIDE the local s5 wall support hull
    # and spike far behind their local s5 neighbor surface (multipath), or isolated far status=6 spikes.
    drop_69 = (~is_upward) & (
        (in_near_hull & (d_69 > local_multipath_thr))
        | ((st_69 == 6) & (d_69 > 2.0 * z5_local))
    )
    if np.any(drop_69):
        dropped += int(np.count_nonzero(drop_69))
        out[rows_69[drop_69], cols_69[drop_69]] = 0.0

    return out, dropped


def _mask_unconstrained_border_and_grazing_depth(
    dense_metric: np.ndarray,
    sparse_work: np.ndarray,
    K: np.ndarray | None,
    supported_hull: np.ndarray | None = None,
) -> np.ndarray:
    """Zero unconstrained outer FoV border curl and extreme grazing-angle tails before TSDF integration."""
    out = np.array(dense_metric, dtype=np.float32, copy=True)
    if K is None or out.ndim != 2:
        return out
    h, w = out.shape
    margin_x = int(0.03 * w)
    margin_y = int(0.03 * h)
    if margin_x < 2 or margin_y < 2:
        return out

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:margin_y, :] = True
    border_mask[h - margin_y :, :] = True
    border_mask[:, :margin_x] = True
    border_mask[:, w - margin_x :] = True
    m6_x = max(margin_x, int(0.06 * w))
    m6_y = max(margin_y, int(0.06 * h))
    outer6_mask = np.zeros((h, w), dtype=bool)
    outer6_mask[:m6_y, :] = True
    outer6_mask[h - m6_y :, :] = True
    outer6_mask[:, :m6_x] = True
    outer6_mask[:, w - m6_x :] = True

    z_med = _frame_z_med(sparse_work, default=float("nan"))
    if not np.isfinite(z_med):
        z_med = _frame_z_med(out)
    z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
    tof_valid = np.isfinite(sparse_work) & (sparse_work >= z_min_dyn) & (sparse_work <= z_max_dyn)
    if cv2 is not None and np.any(tof_valid):
        has_tof_support = _fast_disk_dilate(tof_valid.astype(np.uint8), 12) > 0
    else:
        has_tof_support = tof_valid

    in_hull = np.asarray(supported_hull) > 0 if supported_hull is not None else np.zeros((h, w), dtype=bool)

    fx, fy = np.float32(K[0, 0]), np.float32(K[1, 1])
    z_safe = np.maximum(out.astype(np.float32, copy=False), np.float32(z_min_dyn))
    dz_du = np.gradient(z_safe, axis=1)
    dz_dv = np.gradient(z_safe, axis=0)
    inv_z = np.float32(1.0) / z_safe
    tx = (fx * inv_z) * dz_du
    ty = (fy * inv_z) * dz_dv
    slope_sq = tx * tx + ty * ty
    cos_local = np.float32(1.0) / np.sqrt(np.float32(1.0) + slope_sq)

    grazing_far = (cos_local < 0.15) & (out > 1.20 * z_med)
    wide_grazing = (cos_local < 0.28) & (out > 1.08 * z_med)
    border_curl = border_mask & (cos_local < 0.35) & (out > 1.00 * z_med)
    outer6_curl = outer6_mask & (cos_local < 0.42) & (out > 1.02 * z_med)
    drop_mask = (border_curl | outer6_curl | grazing_far | wide_grazing) & (~in_hull) & (~has_tof_support)
    out[drop_mask] = 0.0
    return out


def inpaint_planar_depth(
    dense_metric: np.ndarray,
    pre_huber_depth: np.ndarray,
    plane: np.ndarray,
    K: np.ndarray,
    inlier_hull_mask: np.ndarray | None = None,
    sparse_tof: np.ndarray | None = None,
    sparse_status: np.ndarray | None = None,
    g_cam: np.ndarray | None = None,
    precomputed_alcove_mask: np.ndarray | None = None,
    precomputed_zmap: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    out = np.array(dense_metric, dtype=np.float32, copy=True)
    plane = np.asarray(plane, dtype=np.float64).reshape(4)
    n, D = plane[:3], float(plane[3])
    h, w = out.shape
    zmap = (
        precomputed_zmap
        if (precomputed_zmap is not None and precomputed_zmap.shape == (h, w))
        else analytical_z_plane(n, D, K, h, w)
    )
    z_med = _frame_z_med(
        sparse_tof if sparse_tof is not None else out,
        sparse_status,
        default=float("nan"),
    )
    if not np.isfinite(z_med):
        z_med = _frame_z_med(out)
    z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
    s_noise = _sensor_noise_scale(z_med)
    inlier_thr = PLANE_INLIER_M * s_noise
    behind_thr = PLANE_BEHIND_M * s_noise
    sobel_abs_thr = CONTINUITY_SOBEL_ABS_M * s_noise
    valid = np.isfinite(zmap) & (zmap >= z_min_dyn) & (zmap <= z_max_dyn)
    if inlier_hull_mask is not None:
        valid &= np.asarray(inlier_hull_mask) > 0
    has_s5_info = (
        sparse_tof is not None
        and sparse_status is not None
        and sparse_tof.shape == out.shape
        and sparse_status.shape == out.shape
    )
    s5_valid = (
        (sparse_status == 5) & np.isfinite(sparse_tof) & (sparse_tof >= z_min_dyn) & (sparse_tof <= z_max_dyn)
        if has_s5_info
        else None
    )
    cand_raw = valid & ((out > zmap + behind_thr) | (out <= 0))
    painted = 0
    if cv2 is not None and int(np.count_nonzero(cand_raw)) >= 16:
        alcove_mask = np.zeros_like(valid, dtype=bool)
        if precomputed_alcove_mask is not None:
            alcove_mask = np.asarray(precomputed_alcove_mask, dtype=bool)
        elif sparse_tof is not None:
            disambig = disambiguate_recessed_regions_4way(
                out,
                sparse_tof,
                sparse_status,
                K,
                g_cam=g_cam,
                wall_plane=plane,
            )
            if disambig.coplanar_wall_mask is None or np.any(disambig.coplanar_wall_mask):
                alcove_mask = disambig.alcove_mask
        candidates = cand_raw & (~alcove_mask)
        if np.any(candidates):
            nlab, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), 4)
            sx = cv2.Sobel(pre_huber_depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
            sy = cv2.Sobel(pre_huber_depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8.0
            mag = np.hypot(sx, sy)
            k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            for lab in range(1, nlab):
                if stats[lab, cv2.CC_STAT_AREA] < 16:
                    continue
                x0 = max(0, int(stats[lab, cv2.CC_STAT_LEFT]) - 1)
                y0 = max(0, int(stats[lab, cv2.CC_STAT_TOP]) - 1)
                x1 = min(w, int(stats[lab, cv2.CC_STAT_LEFT] + stats[lab, cv2.CC_STAT_WIDTH]) + 1)
                y1 = min(h, int(stats[lab, cv2.CC_STAT_TOP] + stats[lab, cv2.CC_STAT_HEIGHT]) + 1)
                cc_roi = labels[y0:y1, x0:x1] == lab
                if np.any(cc_roi & alcove_mask[y0:y1, x0:x1]):
                    continue
                # Never overwrite a deeper background surface that is directly supported by status=5 dToF rays
                zmap_roi = zmap[y0:y1, x0:x1]
                if s5_valid is not None:
                    s5_deeper = cc_roi & s5_valid[y0:y1, x0:x1] & (sparse_tof[y0:y1, x0:x1] > zmap_roi + behind_thr)
                    if int(np.count_nonzero(s5_deeper)) >= 2:
                        continue
                dil_roi = cv2.dilate(cc_roi.astype(np.uint8), k1) > 0
                border_roi = dil_roi & ~cc_roi
                if np.any(border_roi):
                    zp = float(np.nanmedian(zmap_roi[cc_roi]))
                    thr = max(sobel_abs_thr, CONTINUITY_SOBEL_REL * zp)
                    if float(np.median(mag[y0:y1, x0:x1][border_roi])) > thr:
                        continue
                    # Gate by pre_huber_depth consistency: border pixels must be consistent with the wall plane ([S4-3])
                    pre_roi = pre_huber_depth[y0:y1, x0:x1]
                    v_b = border_roi & np.isfinite(pre_roi) & (pre_roi > z_min_dyn)
                    if np.any(v_b):
                        diff_b = np.abs(pre_roi[v_b] - zmap_roi[v_b])
                        tol_b = max(behind_thr, 0.08 * zp)
                        if float(np.median(diff_b)) > tol_b:
                            continue
                out[y0:y1, x0:x1][cc_roi] = zmap_roi[cc_roi].astype(np.float32)
                painted += int(np.count_nonzero(cc_roi))

    # Rectify DepthOR inward depth-bridging where DepthOR pulled the surface in front of
    # a status=5-supported wall plane across thin obstacle/mirror edges or oblique views
    if s5_valid is not None and cv2 is not None:
        s5_plane_inliers = valid & s5_valid & (np.abs(sparse_tof - zmap) <= inlier_thr)
        if int(np.count_nonzero(s5_plane_inliers)) >= 4:
            rad_s5 = max(32, int(round(0.11 * max(h, w))))
            s5_support_zone = _fast_disk_dilate(s5_plane_inliers.astype(np.uint8), rad_s5) > 0
            s5_fg = s5_valid & (sparse_tof < zmap - inlier_thr)
            if np.any(s5_fg):
                rad_fg = max(24, int(round(0.08 * max(h, w))))
                fg_zone = _fast_disk_dilate(s5_fg.astype(np.uint8), rad_fg) > 0
                s5_support_zone &= ~fg_zone
            bridged_inward = (
                valid
                & s5_support_zone
                & (out >= z_min_dyn)
                & ((zmap - out) >= 0.013 * z_med)
                & ((zmap - out) <= 0.12 * z_med)
            )
            n_bridged = int(np.count_nonzero(bridged_inward))
            if n_bridged > 0:
                out[bridged_inward] = zmap[bridged_inward].astype(np.float32)
                painted += n_bridged

    return out, painted



class DepthorModelManager:
    _instance = None
    _cpu_instance = None
    _lock = threading.Lock()

    @classmethod
    def _get_lock(cls):
        if cls._lock is None:
            cls._lock = threading.Lock()
        return cls._lock

    @classmethod
    def get_session(cls, model_path: str = None):
        if model_path is None:
            model_path = resolve_model_weights_path(settings.MODEL_WEIGHTS_PATH)
        else:
            model_path = resolve_model_weights_path(model_path)
        if cls._instance is None:
            with cls._get_lock():
                if cls._instance is None:
                    cls._instance = cls._init_session(model_path)
        return cls._instance

    @classmethod
    def get_cpu_session(cls, model_path: str = None):
        if model_path is None:
            model_path = resolve_model_weights_path(settings.MODEL_WEIGHTS_PATH)
        else:
            model_path = resolve_model_weights_path(model_path)
        if cls._cpu_instance is None:
            with cls._get_lock():
                if cls._cpu_instance is None:
                    if not os.path.exists(model_path):
                        return None
                    import onnxruntime as ort

                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = getattr(settings, "ONNX_INTRA_THREADS", 2)
                    sess_opts.inter_op_num_threads = getattr(settings, "ONNX_INTER_THREADS", 2)
                    sess_opts.use_deterministic_compute = True
                    cls._cpu_instance = ort.InferenceSession(
                        model_path, sess_opts, providers=["CPUExecutionProvider"]
                    )
        return cls._cpu_instance

    @classmethod
    def release(cls):
        with cls._get_lock():
            cls._instance = None
            cls._cpu_instance = None
        import gc
        gc.collect()

    @classmethod
    def _init_session(cls, model_path: str):
        model_path = resolve_model_weights_path(model_path)
        if not os.path.exists(model_path):
            allow_dummy = (
                bool(getattr(settings, "ALLOW_DUMMY_DEPTHOR_FALLBACK", False))
                or os.environ.get("ALLOW_DUMMY_DEPTHOR_FALLBACK", "").strip().lower() in {"1", "true", "yes"}
                or (
                    "PYTEST_CURRENT_TEST" in os.environ
                    and os.environ.get("STRICT_DEPTHOR_WEIGHTS", "0").strip() != "1"
                )
            )
            if allow_dummy:
                logger.warning("Weights not found at %s. Running in explicit dummy fallback mode.", model_path)
                return None
            raise FileNotFoundError(
                f"Missing DepthOR ONNX weights file for inference: {model_path}. "
                "Place weights/depthor.onnx in the repository root or set DEPTHOR_ONNX_PATH."
            )

        # Read model bytes into memory buffer and verify hash to prevent TOCTOU file swap race
        with open(model_path, "rb") as f:
            model_bytes = f.read()

        expected_sha = getattr(settings, "MODEL_WEIGHTS_SHA", None)
        if not verify_weight_integrity(model_bytes, expected_sha):
            raise ValueError(f"Weights integrity validation failed for weights at: {model_path}")

        session = create_onnx_session_from_bytes(model_bytes)
        if session is None:
            raise RuntimeError(
                f"Failed to initialize ONNX session for existing weights at: {model_path}"
            )
        return session



def filter_tof_anomalies(
    rel_depth: np.ndarray,
    sparse_tof: np.ndarray,
    mask: np.ndarray,
    spatial_radius_px: float | None = None,
    sparse_status: np.ndarray | None = None,
) -> np.ndarray:
    """Filter multipath outliers in sparse ToF depth using local rank correlation with rel_depth.
    Runs in O(N log N) using cKDTree with no 500-point bypass ([S4-2])."""
    filtered_mask = mask.copy()
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return filtered_mask

    points = np.column_stack([rows, cols])
    n_pts = len(points)
    K = min(8, n_pts - 1)
    if K <= 2:
        return filtered_mask

    tree = cKDTree(points)
    dists, nearest_indices = tree.query(points, k=K + 1)

    neighbor_coords = points[nearest_indices]
    p_rel_all = rel_depth[neighbor_coords[:, :, 0], neighbor_coords[:, :, 1]]
    p_tof_all = sparse_tof[neighbor_coords[:, :, 0], neighbor_coords[:, :, 1]]

    std_rel = np.std(p_rel_all, axis=1)
    std_tof = np.std(p_tof_all, axis=1)
    valid_std = (std_rel >= 1e-6) & (std_tof >= 1e-6)

    # Use scipy.stats.rankdata to compute exact ranks with ties handled properly
    ranks_rel = rankdata(p_rel_all, axis=1)
    ranks_tof = rankdata(p_tof_all, axis=1)

    r_rel_mean = np.mean(ranks_rel, axis=1, keepdims=True)
    r_tof_mean = np.mean(ranks_tof, axis=1, keepdims=True)
    rel_diff = ranks_rel - r_rel_mean
    tof_diff = ranks_tof - r_tof_mean

    num = np.sum(rel_diff * tof_diff, axis=1)
    den = np.sqrt(np.sum(rel_diff**2, axis=1) * np.sum(tof_diff**2, axis=1))
    corr = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)

    anomalies = valid_std & (corr < 0.3)

    med_tof_neighbors = np.median(p_tof_all[:, 1:], axis=1)
    signed_tof_diff = p_tof_all[:, 0] - med_tof_neighbors  # Chỉ dương khi nhảy lùi ra xa nền (multipath)
    sigma_surf = np.maximum(
        1.4826 * np.median(np.abs(p_tof_all[:, 1:] - med_tof_neighbors[:, None]), axis=1),
        0.015 * med_tof_neighbors,
    )
    coherent_s5 = np.zeros(len(rows), dtype=bool)
    if sparse_status is not None and sparse_status.shape == sparse_tof.shape:
        st_all = sparse_status[neighbor_coords[:, :, 0], neighbor_coords[:, :, 1]]
        is_center_s5 = st_all[:, 0] == 5
        nb_s5_consistent = (st_all[:, 1:] == 5) & (
            np.abs(p_tof_all[:, 1:] - p_tof_all[:, :1]) <= np.maximum(2.5 * sigma_surf[:, None], 0.05 * p_tof_all[:, :1])
        )
        coherent_s5 = is_center_s5 & (np.sum(nb_s5_consistent, axis=1) >= 2)

    ratio = np.divide(p_tof_all, p_rel_all, out=np.ones_like(p_tof_all), where=p_rel_all > 1e-4)
    med_ratio_neighbors = np.median(ratio[:, 1:], axis=1)
    center_ratio = ratio[:, 0]
    ratio_diff = center_ratio - med_ratio_neighbors
    is_spike = (
        (signed_tof_diff > np.maximum(4.0 * sigma_surf, 0.22 * med_tof_neighbors))
        & (ratio_diff > 0.35 * np.maximum(med_ratio_neighbors, 0.1))
        & (~coherent_s5)
    )
    anomalies = (anomalies | is_spike) & (~coherent_s5)
    # Bảo vệ tuyệt đối hạt giống tiền cảnh nhô lại gần camera (bồn cầu/lavabo: signed_tof_diff < 0)
    is_fg_fixture_seed = (signed_tof_diff <= 0.0) & (corr >= 0.35)
    anomalies = anomalies & (~is_fg_fixture_seed)

    if spatial_radius_px is not None:
        valid_neighbors = dists[:, 1:] <= float(spatial_radius_px)
        has_local_support = np.sum(valid_neighbors, axis=1) >= min(3, K)
        anomalies = anomalies & has_local_support

    filtered_mask[rows[anomalies], cols[anomalies]] = False
    return filtered_mask


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        return float(np.median(v)) if v.size > 0 else 1.0
    v = v[valid]
    w = w[valid]
    if len(v) == 1:
        return float(v[0])
    order = np.argsort(v)
    v_sorted = v[order]
    w_sorted = w[order]
    cum_w = np.cumsum(w_sorted)
    half_w = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, half_w, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    if idx < len(v_sorted) - 1 and abs(cum_w[idx] - half_w) <= 1e-9:
        return float(0.5 * (v_sorted[idx] + v_sorted[idx + 1]))
    return float(v_sorted[idx])


class _InputTensorBundle(dict):
    """Dict subclass exposing ONNX feed tensors via .items() while keeping s_norm and z_med metadata."""

    _FEED_KEYS = ("rgb", "tof_depth", "active_mask", "rays")

    def items(self):
        return [(k, super(_InputTensorBundle, self).__getitem__(k)) for k in self._FEED_KEYS if k in self]


class DepthCompletionService:
    _SHARED_REL_DEPTH_CACHE: dict[str, np.ndarray] = {}
    _SHARED_REL_DEPTH_CACHE_SIG: dict[str, bytes] = {}
    _SHARED_REL_CACHE_LOCK = threading.Lock()
    _ONNX_INFER_LOCK = threading.Lock()

    def __init__(self):
        self.last_fusion_info = {}
        self._rel_depth_cache: dict[str, np.ndarray] = {}
        self._rel_depth_cache_sig: dict[str, bytes] = {}
        self._keep_rel_depth_keys: set[str] = set()
        self._cache_lock = threading.Lock()
        self._tl_state = threading.local()
        self._last_anchored_kf: dict | None = None
        self._anchored_kfs: list[dict] = []
        self._last_semantic_kf: dict | None = None

    def _get_cache_lock(self) -> threading.Lock:
        lock = getattr(self, "_cache_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._cache_lock = lock
        return lock

    def _set_unanchored_fallback(self, flag: bool) -> None:
        tl = getattr(self, "_tl_state", None)
        if tl is None:
            tl = threading.local()
            self._tl_state = tl
        tl.unanchored_seed_fallback = bool(flag)

    def _get_unanchored_fallback(self) -> bool:
        tl = getattr(self, "_tl_state", None)
        if tl is None:
            return False
        return bool(getattr(tl, "unanchored_seed_fallback", False))

    def clear_cache(self, *, keep_rel_depth: bool = False) -> None:
        """Clear cached relative depth predictions and per-keyframe semantic state."""
        if not keep_rel_depth:
            if hasattr(self, "_rel_depth_cache"):
                self._rel_depth_cache.clear()
            if hasattr(self, "_rel_depth_cache_sig"):
                self._rel_depth_cache_sig.clear()
            self._keep_rel_depth_keys = set()
        else:
            self._keep_rel_depth_keys = set(getattr(self, "_rel_depth_cache", {}).keys())
        with self._get_cache_lock():
            self._last_anchored_kf = None
            if hasattr(self, "_anchored_kfs") and isinstance(self._anchored_kfs, list):
                self._anchored_kfs.clear()
            else:
                self._anchored_kfs = []
            self._last_semantic_kf = None
        self._set_unanchored_fallback(False)

    def construct_input_tensor(
        self,
        rgb_frame: np.ndarray,
        sparse_tof: np.ndarray,
        mask: np.ndarray,
        K: np.ndarray,
        target_size: tuple[int, int] = (518, 518),
        *,
        color_order: Literal["RGB", "BGR"] = "RGB",
        sparse_status: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        h_tar, w_tar = int(target_size[0]), int(target_size[1])
        h_orig, w_orig = sparse_tof.shape
        geom = _compute_letterbox_geometry(h_orig, w_orig, K, target_size=(h_tar, w_tar))

        if str(color_order).upper() == "BGR" and rgb_frame.ndim == 3 and rgb_frame.shape[2] == 3:
            rgb_in = np.ascontiguousarray(rgb_frame[..., ::-1])
        else:
            rgb_in = rgb_frame

        rgb_scaled = _resize_image(rgb_in, (geom.w_scaled, geom.h_scaled))
        if (geom.pad_top, geom.pad_bottom, geom.pad_left, geom.pad_right) != (0, 0, 0, 0):
            if cv2 is not None:
                rgb_padded = cv2.copyMakeBorder(
                    rgb_scaled,
                    geom.pad_top,
                    geom.pad_bottom,
                    geom.pad_left,
                    geom.pad_right,
                    cv2.BORDER_REPLICATE,
                )
            else:
                rgb_padded = np.pad(
                    rgb_scaled,
                    ((geom.pad_top, geom.pad_bottom), (geom.pad_left, geom.pad_right), (0, 0)),
                    mode="edge",
                )
        else:
            rgb_padded = rgb_scaled
        rgb_tensor = np.transpose(rgb_padded.astype(np.float32) / 255.0, (2, 0, 1))

        mask_tensor = np.zeros((1, h_tar, w_tar), dtype=np.float32)
        mask_tensor[
            0,
            geom.pad_top : geom.pad_top + geom.h_scaled,
            geom.pad_left : geom.pad_left + geom.w_scaled,
        ] = 1.0

        mask_arr = np.asarray(mask, dtype=bool)
        masked_tof = np.where(mask_arr, sparse_tof, 0.0)
        z_med_seed = _frame_z_med(masked_tof, sparse_status, default=float("nan"))
        if np.isfinite(z_med_seed):
            z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_seed)
            valid_tof = (
                mask_arr
                & np.isfinite(sparse_tof)
                & (sparse_tof >= z_min_dyn)
                & (sparse_tof <= z_max_dyn)
            )
        else:
            valid_tof = np.zeros(sparse_tof.shape, dtype=bool)
        rows, cols = np.where(valid_tof)
        tof_resized = np.zeros((h_tar, w_tar), dtype=np.float32)
        z_med_i = 1.50
        s_norm_i = 1.0
        if len(rows) > 0:
            raw_depths = sparse_tof[rows, cols].astype(np.float64)
            if (
                sparse_status is not None
                and sparse_status.shape == sparse_tof.shape
                and np.any(sparse_status[rows, cols] == 5)
            ):
                z_med_i = float(np.median(raw_depths[sparse_status[rows, cols] == 5]))
            else:
                z_med_i = float(np.median(raw_depths))
            z_med_i = max(z_med_i, 1e-4)
            s_norm_i = _onnx_metric_channel_envelope(z_med_i)
            depths = (raw_depths / s_norm_i).astype(np.float32)
            cols_tar = (
                np.clip(
                    np.rint((cols.astype(np.float64) + 0.5) * geom.sx - 0.5).astype(int),
                    0,
                    geom.w_scaled - 1,
                )
                + geom.pad_left
            )
            rows_tar = (
                np.clip(
                    np.rint((rows.astype(np.float64) + 0.5) * geom.sy - 0.5).astype(int),
                    0,
                    geom.h_scaled - 1,
                )
                + geom.pad_top
            )
            buf = np.full((h_tar, w_tar), np.inf, dtype=np.float32)
            np.minimum.at(buf, (rows_tar, cols_tar), depths)
            hit = np.isfinite(buf)
            tof_resized[hit] = buf[hit]

        tof_tensor = tof_resized[np.newaxis, :, :]

        cache_key = (
            h_tar,
            w_tar,
            round(geom.fx_s, 5),
            round(geom.fy_s, 5),
            round(geom.cx_s, 5),
            round(geom.cy_s, 5),
        )
        with _ray_lock:
            if cache_key in _ray_cache:
                ray_tensor = _ray_cache[cache_key]
            else:
                u, v = np.meshgrid(
                    np.arange(w_tar, dtype=np.float64),
                    np.arange(h_tar, dtype=np.float64),
                )
                rx_raw = (u - geom.cx_s) / max(geom.fx_s, 1e-6)
                ry_raw = (v - geom.cy_s) / max(geom.fy_s, 1e-6)
                d_norm = np.sqrt(rx_raw ** 2 + ry_raw ** 2 + 1.0)
                rx = rx_raw / d_norm
                ry = ry_raw / d_norm
                rz = 1.0 / d_norm
                ray_tensor = np.stack([rx, ry, rz], axis=0).astype(np.float32)
                ray_tensor.setflags(write=False)
                if len(_ray_cache) >= 32:
                    _ray_cache.pop(next(iter(_ray_cache)))
                _ray_cache[cache_key] = ray_tensor

        return _InputTensorBundle(
            rgb=rgb_tensor,
            tof_depth=tof_tensor,
            active_mask=mask_tensor,
            rays=ray_tensor,
            s_norm=float(s_norm_i),
            z_med=float(z_med_i),
        )

    def _fallback_smooth_tof(
        self, sparse_tof: np.ndarray, rgb: np.ndarray | None = None
    ) -> np.ndarray:
        """Deterministic smooth ToF interpolation fallback when ONNX inference is unavailable."""
        h, w = sparse_tof.shape[:2]
        z_med_fb = _frame_z_med(sparse_tof, default=float("nan"))
        if not np.isfinite(z_med_fb):
            with self._get_cache_lock():
                last_kf = getattr(self, "_last_anchored_kf", None)
                fallback_z = float(last_kf.get("z_med", 1.5)) if isinstance(last_kf, dict) else 1.5
            return np.full((h, w), fallback_z, dtype=np.float32)
        z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_fb)
        valid = np.isfinite(sparse_tof) & (sparse_tof >= z_min_dyn) & (sparse_tof <= z_max_dyn)
        if not np.any(valid):
            with self._get_cache_lock():
                last_kf = getattr(self, "_last_anchored_kf", None)
                fallback_z = float(last_kf.get("z_med", z_med_fb)) if isinstance(last_kf, dict) else z_med_fb
            return np.full((h, w), fallback_z, dtype=np.float32)
        vals = sparse_tof[valid].astype(np.float32)
        z_med = float(np.median(vals))
        z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med)
        if len(vals) == 1:
            return np.full((h, w), float(vals[0]), dtype=np.float32)
        try:
            from scipy.ndimage import distance_transform_edt, gaussian_filter

            _, idx = distance_transform_edt(~valid, return_indices=True)
            nearest = sparse_tof[idx[0], idx[1]].astype(np.float32)
            sigma = max(1.0, min(h, w) * 0.05)
            smoothed = gaussian_filter(nearest, sigma=sigma)
            return np.clip(smoothed, z_min_dyn, z_max_dyn).astype(np.float32)
        except Exception:
            return np.full((h, w), z_med, dtype=np.float32)

    def _propagate_vio_scale_from_neighbor_kf(
        self,
        rel_depth: np.ndarray,
        pose_c2w: np.ndarray | None = None,
        K: np.ndarray | None = None,
    ) -> tuple[float, float] | None:
        with self._get_cache_lock():
            anchored_kfs = list(getattr(self, "_anchored_kfs", None) or [])
            last_kf_raw = getattr(self, "_last_anchored_kf", None)
            if not anchored_kfs and isinstance(last_kf_raw, dict):
                anchored_kfs = [last_kf_raw]
            if not anchored_kfs:
                return None
            if pose_c2w is not None:
                try:
                    t_cur = np.asarray(pose_c2w, dtype=np.float64).reshape(4, 4)[:3, 3]
                    best_entry = None
                    best_dist = float("inf")
                    for cand_kf in anchored_kfs:
                        p_cand = cand_kf.get("pose_c2w")
                        if p_cand is None:
                            continue
                        d_cand = float(
                            np.linalg.norm(
                                t_cur - np.asarray(p_cand, dtype=np.float64).reshape(4, 4)[:3, 3]
                            )
                        )
                        if d_cand <= best_dist:
                            best_dist = d_cand
                            best_entry = cand_kf
                    last_kf = dict(best_entry if best_entry is not None else anchored_kfs[-1])
                except Exception:
                    last_kf = dict(anchored_kfs[-1])
            else:
                last_kf = dict(anchored_kfs[-1])
        prev_dense = last_kf.get("dense_metric")
        prev_s_hat = float(last_kf.get("s_hat", 1.0))
        prev_z_med = float(last_kf.get("z_med", 1.5))
        if prev_dense is None or prev_dense.shape != rel_depth.shape:
            return prev_s_hat, prev_z_med

        h, w = rel_depth.shape
        K_use = K if K is not None else last_kf.get("K")
        if K_use is None:
            f_def = float(max(h, w))
            K_use = np.array(
                [[f_def, 0.0, 0.5 * float(w - 1)], [0.0, f_def, 0.5 * float(h - 1)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            K_use = np.asarray(K_use, dtype=np.float64)

        T_j = last_kf.get("pose_c2w")
        if pose_c2w is not None and T_j is not None:
            try:
                T_i = np.asarray(pose_c2w, dtype=np.float64).reshape(4, 4)
                T_j_arr = np.asarray(T_j, dtype=np.float64).reshape(4, 4)
                T_i_from_j = np.linalg.inv(T_i) @ T_j_arr
            except Exception:
                T_i_from_j = np.eye(4, dtype=np.float64)
        else:
            T_i_from_j = np.eye(4, dtype=np.float64)

        step = max(1, min(h, w) // 24)
        vv, uu = np.mgrid[0:h:step, 0:w:step]
        z_j = prev_dense[vv, uu].astype(np.float64)
        z_min_j, z_max_j = _dynamic_depth_bounds(prev_z_med)
        valid_j = np.isfinite(z_j) & (z_j >= z_min_j) & (z_j <= z_max_j)
        if np.count_nonzero(valid_j) >= 4:
            u_v = uu[valid_j].astype(np.float64)
            v_v = vv[valid_j].astype(np.float64)
            z_v = z_j[valid_j]
            fx, fy = max(float(K_use[0, 0]), 1e-6), max(float(K_use[1, 1]), 1e-6)
            cx, cy = float(K_use[0, 2]), float(K_use[1, 2])
            x_j = (u_v - cx) / fx * z_v
            y_j = (v_v - cy) / fy * z_v
            pts_j = np.column_stack([x_j, y_j, z_v])
            R_ij = T_i_from_j[:3, :3]
            t_ij = T_i_from_j[:3, 3]
            pts_i = (pts_j @ R_ij.T) + t_ij[None, :]
            z_i = pts_i[:, 2]
            in_front = z_i > z_min_j
            if np.any(in_front):
                pts_i = pts_i[in_front]
                z_i = z_i[in_front]
                u_i = np.rint(fx * (pts_i[:, 0] / z_i) + cx).astype(int)
                v_i = np.rint(fy * (pts_i[:, 1] / z_i) + cy).astype(int)
                in_fov = (u_i >= 0) & (u_i < w) & (v_i >= 0) & (v_i < h)
                if np.count_nonzero(in_fov) >= 4:
                    u_i = u_i[in_fov]
                    v_i = v_i[in_fov]
                    z_i = z_i[in_fov]
                    rel_i = rel_depth[v_i, u_i].astype(np.float64)
                    ok_rel = np.isfinite(rel_i) & (rel_i > 1e-6)
                    if np.count_nonzero(ok_rel) >= 4:
                        s_prop = float(np.median(z_i[ok_rel] / rel_i[ok_rel]))
                        z_med_prop = float(np.median(z_i[ok_rel]))
                        return s_prop, z_med_prop

        delta_z = float(T_i_from_j[2, 3])
        valid_rel = rel_depth[np.isfinite(rel_depth) & (rel_depth > 1e-6)]
        if valid_rel.size > 0:
            z_med_prop = max(prev_z_med + delta_z, 0.05 * prev_z_med)
            s_prop = prev_s_hat * (z_med_prop / max(prev_z_med, 1e-6))
            return float(s_prop), float(z_med_prop)
        return prev_s_hat, prev_z_med

    def align_scale_shift(
        self,
        rel_depth: np.ndarray,
        sparse_tof: np.ndarray,
        mask: np.ndarray,
        sparse_status: np.ndarray | None = None,
        g_cam: np.ndarray | None = None,
        K: np.ndarray | None = None,
        *,
        is_metric_prior: bool = False,
        has_specular_anomaly: bool = False,
        pose_c2w: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
        mirror_glass_mask: np.ndarray | None = None,
        portal_recess_mask: np.ndarray | None = None,
        obj_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        self._set_unanchored_fallback(False)

        def _gate_room_depth(arr: np.ndarray, rel_src: np.ndarray, z_med_ref: float) -> np.ndarray:
            out_d = np.asarray(arr, dtype=np.float32).copy()
            z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_ref)
            invalid_d = (
                ~np.isfinite(rel_src)
                | (rel_src <= 0.0)
                | ~np.isfinite(out_d)
                | (out_d > z_max_dyn)
            )
            out_d = np.clip(out_d, z_min_dyn, z_max_dyn)
            out_d[invalid_d] = 0.0
            return out_d

        mask_arr = np.asarray(mask, dtype=bool)
        z_med_seed = _frame_z_med(
            np.where(mask_arr, sparse_tof, 0.0), sparse_status, default=float("nan")
        )

        def _fallback_low_seeds() -> np.ndarray:
            prop = self._propagate_vio_scale_from_neighbor_kf(rel_depth, pose_c2w=pose_c2w, K=K)
            if prop is not None:
                s_prop, z_med_prop = prop
                return _gate_room_depth(rel_depth * s_prop, rel_depth, z_med_prop)
            self._set_unanchored_fallback(True)
            valid_rel = rel_depth[np.isfinite(rel_depth) & (rel_depth > 0.0)]
            rel_med = float(np.median(valid_rel)) if valid_rel.size > 0 else 1.50
            if is_metric_prior:
                return _gate_room_depth(rel_depth, rel_depth, max(rel_med, 1e-3))
            if np.isfinite(z_med_seed) and z_med_seed > 0.0 and rel_med > 0.0:
                scale = float(z_med_seed) / rel_med
                return _gate_room_depth(rel_depth * scale, rel_depth, float(z_med_seed))
            scale = 1.50 / rel_med if rel_med > 0.0 else 1.0
            return _gate_room_depth(rel_depth * scale, rel_depth, 1.50)

        if np.isfinite(z_med_seed):
            z_min_seed, z_max_seed = _dynamic_depth_bounds(z_med_seed)
            valid_mask = (
                mask_arr
                & np.isfinite(sparse_tof)
                & (sparse_tof >= z_min_seed)
                & (sparse_tof <= z_max_seed)
                & np.isfinite(rel_depth)
                & (rel_depth > 1e-6)
            )
        else:
            valid_mask = np.zeros(sparse_tof.shape, dtype=bool)
        if not np.any(valid_mask):
            return _fallback_low_seeds()

        rows, cols = np.where(valid_mask)
        y = sparse_tof[rows, cols].astype(np.float64)
        x = rel_depth[rows, cols].astype(np.float64)

        in_corrupt_region = np.zeros(len(y), dtype=bool)
        if mirror_glass_mask is not None and mirror_glass_mask.shape == sparse_tof.shape:
            in_corrupt_region |= np.asarray(mirror_glass_mask, dtype=bool)[rows, cols]
        if portal_recess_mask is not None and portal_recess_mask.shape == sparse_tof.shape:
            in_corrupt_region |= np.asarray(portal_recess_mask, dtype=bool)[rows, cols]

        if K is not None:
            fx, fy = max(float(K[0, 0]), 1e-6), max(float(K[1, 1]), 1e-6)
            cx, cy = float(K[0, 2]), float(K[1, 2])
            rx = (cols.astype(np.float64) - cx) / fx
            ry = (rows.astype(np.float64) - cy) / fy
            cos_theta = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
        else:
            cos_theta = np.ones_like(y, dtype=np.float64)

        has_status = (
            sparse_status is not None
            and sparse_status.shape == sparse_tof.shape
            and np.any(sparse_status != 0)
        )
        if has_status:
            st = sparse_status[rows, cols]
            valid_st = np.isin(st, [5, 6, 9, 15])
            if not np.any(valid_st):
                return _fallback_low_seeds()

            clean_st = valid_st & (~in_corrupt_region)
            if not np.any(clean_st):
                clean_st = valid_st
            s5_sel = (st == 5) & (~in_corrupt_region)
            if not np.any(s5_sel) and not np.any(clean_st):
                s5_sel = st == 5
            n_s5 = int(np.count_nonzero(s5_sel))
            if n_s5 > 0:
                s0 = float(np.median(y[s5_sel] / np.maximum(x[s5_sel], 1e-6)))
                y_ref = y[s5_sel]
                x_ref = x[s5_sel]
            else:
                s0 = float(np.median(y[clean_st] / np.maximum(x[clean_st], 1e-6)))
                y_ref = y[clean_st]
                x_ref = x[clean_st]

            res_ref = y_ref - s0 * x_ref
            med_res_ref = float(np.median(res_ref))
            z_med_ref = max(float(np.median(y_ref)), 1e-3)
            sigma_surf = max(
                float(1.4826 * np.median(np.abs(res_ref - med_res_ref))),
                0.015 * z_med_ref,
            )
            lambda_wall = z_med_ref
            sigma_wall = max(
                float(1.4826 * np.median(np.abs(y_ref - lambda_wall))),
                0.015 * lambda_wall,
            )

            if obj_mask is not None and obj_mask.shape == sparse_tof.shape:
                in_obj = np.asarray(obj_mask, dtype=bool)[rows, cols]
            else:
                in_obj = y < (lambda_wall - 3.0 * sigma_wall)

            if rgb is not None and rgb.ndim == 3 and rgb.shape[:2] == sparse_tof.shape:
                v_hsv = np.max(rgb[rows, cols].astype(np.float32), axis=-1) / 255.0
                is_dark = v_hsv < 0.22
            else:
                is_dark = np.zeros(len(y), dtype=bool)

            in_fg_or_dark = in_obj | is_dark
            fg_lacks_s5 = int(np.count_nonzero(s5_sel & in_fg_or_dark)) < 2

            # Local correlation corr_i for foreground/dark seeds
            local_corr = np.ones(len(y), dtype=np.float64)
            if len(y) >= 4 and np.any(in_fg_or_dark):
                pts_rc = np.column_stack([rows, cols])
                k_nb = min(6, len(y) - 1)
                tree_rc = cKDTree(pts_rc)
                _, nb_idx = tree_rc.query(pts_rc, k=k_nb + 1)
                x_nb = x[nb_idx]
                y_nb = y[nb_idx]
                rx_nb = rankdata(x_nb, axis=1)
                ry_nb = rankdata(y_nb, axis=1)
                dx_r = rx_nb - np.mean(rx_nb, axis=1, keepdims=True)
                dy_r = ry_nb - np.mean(ry_nb, axis=1, keepdims=True)
                den_r = np.sqrt(np.sum(dx_r * dx_r, axis=1) * np.sum(dy_r * dy_r, axis=1))
                local_corr = np.divide(np.sum(dx_r * dy_r, axis=1), den_r, out=np.ones(len(y)), where=den_r > 1e-6)

            res_all = y - s0 * x
            if n_s5 >= 6:
                gamma = np.where(s5_sel, 1.0, 0.0)
                if fg_lacks_s5 and np.any(in_fg_or_dark):
                    fg_ok = in_fg_or_dark & (local_corr >= 0.45)
                    gamma = np.where(fg_ok & (st == 6), 0.60, gamma)
                    gamma = np.where(fg_ok & (st == 9), 0.45, gamma)
                if is_metric_prior and not has_specular_anomaly:
                    cons_m = np.abs(res_all) <= 2.0 * sigma_surf
                    w_s15_m = 0.15 if n_s5 >= 8 else 0.35
                    gamma = np.where(cons_m & (st == 6), np.maximum(gamma, 0.60), gamma)
                    gamma = np.where(cons_m & (st == 9), np.maximum(gamma, 0.45), gamma)
                    gamma = np.where(cons_m & (st == 15), np.maximum(gamma, w_s15_m), gamma)
            else:
                w_s15 = 0.15 if n_s5 >= 4 else 0.55
                gamma = np.where(
                    st == 5,
                    1.0,
                    np.where(
                        st == 6,
                        0.60,
                        np.where(st == 9, 0.45, np.where(st == 15, w_s15, 0.0)),
                    ),
                )

            # One-sided multipath sign gate: status in {6, 9, 15} jumping behind predicted surface
            non_s5 = np.isin(st, [6, 9, 15])
            if n_s5 >= 4:
                multipath_pos = non_s5 & (res_all > 2.0 * sigma_surf)
                gamma[multipath_pos] = 0.0

            # Zero anchor weight gamma = 0 for ALL statuses (including status == 5!) inside mirror_glass_mask | portal_recess_mask
            gamma[in_corrupt_region] = 0.0
        else:
            st = None
            clean_m = ~in_corrupt_region
            if not np.any(clean_m):
                clean_m = np.ones(len(y), dtype=bool)
            ratios_0 = y[clean_m] / np.maximum(x[clean_m], 1e-6)
            s0 = float(np.median(ratios_0))
            res_0 = y - s0 * x
            z_med_ref = max(float(np.median(y[clean_m])), 1e-3)
            sigma_surf = max(
                float(1.4826 * np.median(np.abs(res_0[clean_m] - np.median(res_0[clean_m])))),
                0.015 * z_med_ref,
            )
            gamma = np.where(np.abs(res_0) <= 3.5 * sigma_surf, 1.0, 0.0)
            gamma[in_corrupt_region] = 0.0
            if float(np.sum(gamma)) <= 0.0 and not np.any(in_corrupt_region):
                gamma = np.ones_like(y, dtype=np.float64)

        # Mirror & Specular virtual cavity rejection
        if len(y) >= 4 and s0 > 1e-6:
            pred_0 = s0 * x
            ratio_virtual = pred_0 / np.maximum(y, 0.02 * z_med_ref)
            is_virtual_cavity = (ratio_virtual >= 1.55) & (y <= 1.25 * z_med_ref)
            if np.any(is_virtual_cavity) and np.count_nonzero(~is_virtual_cavity) >= 2:
                gamma = np.where(is_virtual_cavity, 0.0, gamma)

        sum_gamma = float(np.sum(gamma))
        if sum_gamma < 2.0:
            prop = self._propagate_vio_scale_from_neighbor_kf(rel_depth, pose_c2w=pose_c2w, K=K)
            if prop is not None:
                s_prop, z_med_prop = prop
                return _gate_room_depth(rel_depth * s_prop, rel_depth, z_med_prop)
            if sum_gamma <= 0.0:
                return _fallback_low_seeds()

        weights = gamma * cos_theta
        ratios = y / np.maximum(x, 1e-6)
        active_m = gamma > 0.0
        if int(np.count_nonzero(active_m)) == 2 and (st is None or int(np.count_nonzero(st[active_m] == 5)) < 2):
            s_hat = float(np.median(y[active_m]) / max(float(np.median(x[active_m])), 1e-6))
        else:
            s_hat = _weighted_median(ratios, weights)
        c_hat = 0.0

        # Strict 1-DoF scale-only calibration when is_metric_prior=True; retain 2-DoF affine solver for legacy non-metric tests.
        if not is_metric_prior and int(np.count_nonzero(gamma >= 0.40)) >= 6:
            xv = x[gamma >= 0.40]
            yv = y[gamma >= 0.40]
            wv = weights[gamma >= 0.40]
            x_med = float(np.median(xv))
            x25, x75 = float(np.percentile(xv, 25)), float(np.percentile(xv, 75))
            y25, y75 = float(np.percentile(yv, 25)), float(np.percentile(yv, 75))
            y_iqr = float(y75 - y25)
            if x_med > 0.0 and (x75 - x25) > 0.15 * x_med and y_iqr >= 0.18 * z_med_ref:
                s_iqr = y_iqr / (x75 - x25)
                b_iqr = float(np.median(yv - s_iqr * xv))
                res_1dof = float(np.percentile(np.abs(yv - s_hat * xv), 75))
                res_2dof = float(np.percentile(np.abs(yv - (s_iqr * xv + b_iqr)), 75))
                if abs(b_iqr) > 0.05 * z_med_ref and res_2dof < 0.65 * res_1dof:
                    try:
                        lb = max(0.3 * s_iqr, 1e-4)
                        ub = 5.0 * max(s_iqr, 1e-4)
                        s_init = float(np.clip(s_iqr, lb, ub))
                        res_opt = least_squares(
                            lambda p: wv * ((p[0] * xv + p[1]) - yv),
                            x0=[s_init, b_iqr],
                            loss="huber",
                            f_scale=0.06 * z_med_ref,
                            bounds=([lb, -2.0 * z_med_ref], [ub, 2.0 * z_med_ref]),
                        )
                        s_hat = float(res_opt.x[0])
                        c_hat = float(res_opt.x[1])
                    except Exception:
                        s_hat = float(s_iqr)
                        c_hat = float(b_iqr)

        if is_metric_prior and c_hat == 0.0 and np.any(active_m) and not has_specular_anomaly:
            x_chk = x[active_m]
            y_chk = y[active_m]
            rel_err_med = float(np.median(np.abs(x_chk - y_chk) / np.maximum(y_chk, 1e-4)))
            w_prior = 14.0 / (1.0 + ((rel_err_med / 0.045) ** 4))
            sum_w = float(np.sum(weights[active_m]))
            s_hat = (w_prior * 1.0 + sum_w * float(s_hat)) / max(w_prior + sum_w, 1e-6)
        s_hat = max(float(s_hat), 1e-4)
        aligned = (float(s_hat) * rel_depth.astype(np.float64) + float(c_hat)).astype(np.float32)
        z_med_active = float(np.median(y[gamma > 0.0])) if np.any(gamma > 0.0) else z_med_ref
        gated = _gate_room_depth(aligned, rel_depth, z_med_active)

        if sum_gamma >= 2.0:
            kf_entry = {
                "s_hat": float(s_hat),
                "z_med": float(z_med_active),
                "pose_c2w": (
                    np.asarray(pose_c2w, dtype=np.float64).copy()
                    if pose_c2w is not None
                    else np.eye(4, dtype=np.float64)
                ),
                "K": np.asarray(K, dtype=np.float64).copy() if K is not None else None,
                "dense_metric": gated.copy(),
            }
            with self._get_cache_lock():
                self._last_anchored_kf = kf_entry
                if not hasattr(self, "_anchored_kfs") or not isinstance(self._anchored_kfs, list):
                    self._anchored_kfs = []
                if len(self._anchored_kfs) >= 256:
                    self._anchored_kfs.pop(0)
                self._anchored_kfs.append(kf_entry)
        return gated

    fit_affine_depth = align_scale_shift

    def remove_tof_anomalies(
        self,
        rel_depth: np.ndarray,
        sparse_tof: np.ndarray,
        mask: np.ndarray,
        spatial_radius_px: float | None = None,
        sparse_status: np.ndarray | None = None,
    ) -> np.ndarray:
        return filter_tof_anomalies(
            rel_depth,
            sparse_tof,
            mask,
            spatial_radius_px=spatial_radius_px,
            sparse_status=sparse_status,
        )

    filter_tof_anomalies = remove_tof_anomalies

    @staticmethod
    def _eval_coplanar_bilateral_log_scale_sub(
        *,
        ys: np.ndarray,
        xs: np.ndarray,
        dense_sub: np.ndarray,
        rel_sub: np.ndarray,
        rs: np.ndarray,
        cs: np.ndarray,
        d_mod: np.ndarray,
        d_tof: np.ndarray,
        rel_pts: np.ndarray,
        w_st: np.ndarray,
        log_ratio: np.ndarray,
        s5_anchor_mask: np.ndarray,
        s5_prior: float,
        w_prior: float,
        z_min_dyn: float,
        z_max_dyn: float,
        sigma_xy_max: float,
        rel_sig_src: float,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute edge-stopped coplanar bilateral log-scale correction on subgrid.

        Preserves fast Numba bilateral smoothing across multi-surface indoor scenes while:
        (1) relaxing log-depth bandwidth along verified single-plane oblique walls, and
        (2) shielding closed, unanchored foreground step-discontinuity islands from
            background global s5_prior pull.
        """
        _ = rel_sig_src
        z_lo = max(float(z_min_dyn), 1e-6)
        z_hi = max(float(z_max_dyn), z_lo + 1e-3)
        rel_med_v = max(float(np.median(rel_pts)), 1e-4)
        rel_lo_c = max(1e-4, 0.05 * rel_med_v)
        rel_hi_c = 6.0 * rel_med_v
        log_r_sub_f32 = np.log(np.clip(rel_sub, rel_lo_c, rel_hi_c)).astype(np.float32)
        log_r_pts_f32 = np.log(np.clip(rel_pts, rel_lo_c, rel_hi_c)).astype(np.float32)
        rs_f = rs.astype(np.float64)
        cs_f = cs.astype(np.float64)
        xi_sub = 1.0 / np.clip(dense_sub.astype(np.float64), z_lo, z_hi)
        xi_pts = 1.0 / np.clip(d_mod.astype(np.float64), z_lo, z_hi)

        use_oblique_plane = False
        coef_m: np.ndarray | None = None
        s5_idx = np.flatnonzero(s5_anchor_mask)
        if len(s5_idx) >= 6:
            r5 = rs_f[s5_idx]
            c5 = cs_f[s5_idx]
            xi5_t = 1.0 / np.clip(d_tof[s5_idx].astype(np.float64), z_lo, z_hi)
            lr5 = log_ratio[s5_idx].astype(np.float64)
            if float(1.4826 * np.median(np.abs(lr5 - np.median(lr5)))) <= 0.012:
                a_mat = np.column_stack([r5, c5, np.ones(len(r5), dtype=np.float64)])
                coef_t, _, _, _ = np.linalg.lstsq(a_mat, xi5_t, rcond=None)
                mad_t = float(1.4826 * np.median(np.abs(xi5_t - (a_mat @ coef_t)))) / max(
                    float(np.median(xi5_t)), 1e-6
                )
                span_t = float(np.percentile(xi5_t, 90.0) - np.percentile(xi5_t, 10.0)) / max(
                    float(np.median(xi5_t)), 1e-6
                )
                if mad_t <= 0.010 and span_t >= 0.45:
                    use_oblique_plane = True
                    coef_m, _, _, _ = np.linalg.lstsq(a_mat, xi_pts[s5_idx], rcond=None)

        fg_shield_mask: np.ndarray | None = None
        if abs(s5_prior) > 0.015 and xi_sub.shape[0] >= 4 and xi_sub.shape[1] >= 4:
            log_r_64 = log_r_sub_f32.astype(np.float64)
            edge_mask = np.zeros(xi_sub.shape, dtype=bool)
            ey = np.abs(log_r_64[1:, :] - log_r_64[:-1, :]) > 0.22
            edge_mask[1:, :] |= ey
            edge_mask[:-1, :] |= ey
            ex = np.abs(log_r_64[:, 1:] - log_r_64[:, :-1]) > 0.22
            edge_mask[:, 1:] |= ex
            edge_mask[:, :-1] |= ex
            if np.any(edge_mask):
                step_y = max(float(ys[1] - ys[0]), 1.0) if len(ys) >= 2 else 1.0
                step_x = max(float(xs[1] - xs[0]), 1.0) if len(xs) >= 2 else 1.0
                y0_f = float(ys[0]) if len(ys) > 0 else 0.0
                x0_f = float(xs[0]) if len(xs) > 0 else 0.0
                iy_q = np.clip(np.round((rs_f - y0_f) / step_y).astype(np.int64), 0, xi_sub.shape[0] - 1)
                ix_q = np.clip(np.round((cs_f - x0_f) / step_x).astype(np.int64), 0, xi_sub.shape[1] - 1)
                comps, n_c = _cc_label(~edge_mask)
                anc_grid = np.zeros(xi_sub.shape, dtype=bool)
                anc_grid[iy_q[w_st > 0.0], ix_q[w_st > 0.0]] = True
                cand_fg = np.zeros(xi_sub.shape, dtype=bool)
                for cid in range(1, n_c + 1):
                    c_mask = comps == cid
                    if np.any(anc_grid & c_mask) or int(np.count_nonzero(c_mask)) < 4:
                        continue
                    dil3 = _binary_dilation(c_mask, iterations=3)
                    ext_ring = dil3 & (~c_mask) & (~edge_mask)
                    if int(np.count_nonzero(ext_ring)) < 4:
                        continue
                    if float(np.mean(float(np.median(xi_sub[c_mask])) > 1.25 * xi_sub[ext_ring])) >= 0.80:
                        cand_fg |= c_mask
                if np.any(cand_fg):
                    fg_shield_mask = cand_fg

        if (not use_oblique_plane) and (fg_shield_mask is None) and JIT_ENABLED and len(rs) > 0:
            corr_sub = nb_bilateral_log_scale_grid(
                ys,
                xs,
                np.ascontiguousarray(log_r_sub_f32, dtype=np.float32),
                np.ascontiguousarray(rs, dtype=np.float32),
                np.ascontiguousarray(cs, dtype=np.float32),
                np.ascontiguousarray(log_r_pts_f32, dtype=np.float32),
                np.ascontiguousarray(w_st, dtype=np.float32),
                np.ascontiguousarray(log_ratio, dtype=np.float32),
                float(0.5 / (float(sigma_xy_max) ** 2)),
                float(0.5 / (0.12 ** 2)),
                float(w_prior * s5_prior),
                float(w_prior),
            )
            return corr_sub, None, None

        yy, xx = np.meshgrid(ys.astype(np.float64), xs.astype(np.float64), indexing="ij")
        dist2_px = (yy[:, :, None] - rs_f[None, None, :]) ** 2 + (xx[:, :, None] - cs_f[None, None, :]) ** 2
        d2_xy = dist2_px / (2.0 * (float(sigma_xy_max) ** 2))
        diff_d = log_r_sub_f32.astype(np.float64)[:, :, None] - log_r_pts_f32.astype(np.float64)[None, None, :]
        if use_oblique_plane and coef_m is not None:
            on_plane = np.abs(xi_sub - (coef_m[0] * yy + coef_m[1] * xx + coef_m[2])) <= 0.025 * np.maximum(
                xi_sub, 1e-6
            )
            sigma_d_eff: np.ndarray | float = np.where(on_plane[:, :, None], 0.55, 0.12)
        else:
            sigma_d_eff = 0.12
        weights = np.exp(-np.minimum(d2_xy + 0.5 * (diff_d / sigma_d_eff) ** 2, 30.0)) * w_st.astype(np.float64)[
            None, None, :
        ]
        w_sum = np.sum(weights, axis=2)
        prior_scale = np.ones(xi_sub.shape, dtype=np.float64)
        if fg_shield_mask is not None:
            prior_scale[fg_shield_mask & (w_sum < 0.05 * float(w_prior))] = 0.0
        num = (
            np.tensordot(weights, log_ratio.astype(np.float64), axes=([2], [0]))
            + float(w_prior) * float(s5_prior) * prior_scale
        )
        den = w_sum + float(w_prior)
        return (num / np.maximum(den, 1e-6)).astype(np.float32), yy.astype(np.float32), xx.astype(np.float32)

    @classmethod
    def _apply_bilateral_dtof_scale_field(
        cls,
        dense_metric: np.ndarray,
        *args,
        **kwargs,
    ) -> np.ndarray:
        """Apply a smooth edge-aware bilateral log-scale correction field anchored at
        trusted dToF SPAD points so spatially varying monocular scale drift (e.g. upper-wall
        over-prediction vs. foreground 3D fixtures) is locally rectified without flattening objects."""
        if len(args) == 2:
            sparse_tof = args[0]
            third_arg = args[1]
            sparse_status = kwargs.get("status_map", kwargs.get("sparse_status", None))
            if isinstance(third_arg, np.ndarray) and third_arg.dtype == bool:
                clean_mask = third_arg
                rel_depth = kwargs.get("rel_depth", dense_metric.copy())
            else:
                z_med_bi = _frame_z_med(sparse_tof, sparse_status, default=float("nan"))
                if np.isfinite(z_med_bi):
                    z_lo_bi, z_hi_bi = _dynamic_depth_bounds(z_med_bi)
                    def_mask = np.isfinite(sparse_tof) & (sparse_tof >= z_lo_bi) & (sparse_tof <= z_hi_bi)
                else:
                    def_mask = np.zeros(sparse_tof.shape[:2], dtype=bool)
                clean_mask = kwargs.get("clean_mask", def_mask)
                rel_depth = (
                    dense_metric.copy()
                    if (isinstance(third_arg, np.ndarray) and third_arg.ndim == 3)
                    else third_arg
                )
        elif len(args) >= 3:
            rel_depth = args[0]
            sparse_tof = args[1]
            clean_mask = args[2]
            sparse_status = (
                args[3]
                if len(args) >= 4
                else kwargs.get("sparse_status", kwargs.get("status_map", None))
            )
        else:
            rel_depth = kwargs.get("rel_depth", dense_metric.copy())
            sparse_tof = kwargs.get("sparse_tof", None)
            clean_mask = kwargs.get("clean_mask", None)
            sparse_status = kwargs.get("sparse_status", kwargs.get("status_map", None))
            if sparse_tof is not None and clean_mask is None:
                z_med_bi = _frame_z_med(sparse_tof, sparse_status, default=float("nan"))
                if np.isfinite(z_med_bi):
                    z_lo_bi, z_hi_bi = _dynamic_depth_bounds(z_med_bi)
                    clean_mask = (
                        np.isfinite(sparse_tof)
                        & (sparse_tof >= z_lo_bi)
                        & (sparse_tof <= z_hi_bi)
                    )
                else:
                    clean_mask = np.zeros(sparse_tof.shape[:2], dtype=bool)

        if (
            sparse_tof is None
            or clean_mask is None
            or dense_metric.ndim != 2
            or rel_depth.shape != dense_metric.shape
            or sparse_tof.shape != dense_metric.shape
            or clean_mask.shape != dense_metric.shape
        ):
            return dense_metric

        z_med_i = _frame_z_med(sparse_tof, sparse_status, default=float("nan"))
        if not np.isfinite(z_med_i):
            z_med_i = _frame_z_med(dense_metric)
        z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_i)
        valid = (
            np.asarray(clean_mask, dtype=bool)
            & np.isfinite(dense_metric)
            & (dense_metric >= z_min_dyn)
            & np.isfinite(sparse_tof)
            & (sparse_tof >= z_min_dyn)
            & (sparse_tof <= z_max_dyn)
        )
        mirror_glass_mask = kwargs.get("mirror_glass_mask", None)
        portal_recess_mask = kwargs.get("portal_recess_mask", None)
        corrupt_mask = np.zeros(dense_metric.shape, dtype=bool)
        if mirror_glass_mask is not None and mirror_glass_mask.shape == dense_metric.shape:
            corrupt_mask |= np.asarray(mirror_glass_mask, dtype=bool)
        if portal_recess_mask is not None and portal_recess_mask.shape == dense_metric.shape:
            corrupt_mask |= np.asarray(portal_recess_mask, dtype=bool)
        if np.any(corrupt_mask):
            valid = valid & (~corrupt_mask)

        rs, cs = np.where(valid)
        if len(rs) < 8:
            return dense_metric
        d_tof = sparse_tof[rs, cs].astype(np.float64)
        d_mod = np.maximum(dense_metric[rs, cs].astype(np.float64), z_min_dyn)
        raw_log_ratio = np.log(d_tof / d_mod).astype(np.float32)
        depth_ratio_pred_tof = (d_mod / np.maximum(d_tof, z_min_dyn)).astype(np.float32)

        obj_mask = kwargs.get("obj_mask", None)
        if (
            sparse_status is not None
            and sparse_status.shape == dense_metric.shape
            and np.any(sparse_status != 0)
        ):
            st_pts = sparse_status[rs, cs]
            s5_sel_all = st_pts == 5
            n_sync_s5 = int(np.count_nonzero(s5_sel_all))
            if n_sync_s5 > 0:
                y_ref = d_tof[s5_sel_all]
                d_mod_ref = d_mod[s5_sel_all]
            else:
                y_ref = d_tof
                d_mod_ref = d_mod
            lambda_wall = float(np.median(y_ref))
            sigma_wall = max(
                float(1.4826 * np.median(np.abs(y_ref - lambda_wall))),
                0.015 * lambda_wall,
            )
            res_ref = y_ref - d_mod_ref
            sigma_surf = max(
                float(1.4826 * np.median(np.abs(res_ref - np.median(res_ref)))),
                0.015 * lambda_wall,
            )
            if obj_mask is not None and obj_mask.shape == dense_metric.shape:
                in_obj_pts = np.asarray(obj_mask, dtype=bool)[rs, cs]
            else:
                in_obj_pts = d_tof < (lambda_wall - 3.0 * sigma_wall)
            fg_lacks_s5 = int(np.count_nonzero(s5_sel_all & in_obj_pts)) < 2

            if n_sync_s5 >= 6:
                w_st = np.where(s5_sel_all, 1.0, 0.0).astype(np.float32)
                if fg_lacks_s5 and np.any(in_obj_pts):
                    w_st = np.where(in_obj_pts & (st_pts == 6), 0.60, w_st).astype(np.float32)
                    w_st = np.where(in_obj_pts & (st_pts == 9), 0.45, w_st).astype(np.float32)
                if np.any(st_pts == 15):
                    r5_pts = rs[s5_sel_all]
                    c5_pts = cs[s5_sel_all]
                    in_s5_hull = np.zeros(len(rs), dtype=bool)
                    if cv2 is not None and len(r5_pts) >= 3:
                        hull_img = np.zeros(dense_metric.shape, dtype=np.uint8)
                        hull_xy = cv2.convexHull(
                            np.column_stack([c5_pts, r5_pts]).astype(np.int32)
                        )
                        cv2.fillConvexPoly(hull_img, hull_xy, 1)
                        in_s5_hull = hull_img[rs, cs] > 0
                    else:
                        in_s5_hull = (
                            (rs >= int(np.min(r5_pts)))
                            & (rs <= int(np.max(r5_pts)))
                            & (cs >= int(np.min(c5_pts)))
                            & (cs <= int(np.max(c5_pts)))
                        )
                    periph_s15_ok = (
                        (st_pts == 15)
                        & (~in_s5_hull)
                        & (np.abs(d_tof - d_mod) <= 2.0 * sigma_surf)
                    )
                    w_st = np.where(periph_s15_ok, 0.55, w_st).astype(np.float32)
                cons_s9_ok = (
                    (st_pts == 9)
                    & (np.abs(d_tof - d_mod) <= 2.0 * sigma_surf)
                    & (np.abs(raw_log_ratio) <= 0.22)
                )
                w_st = np.where(cons_s9_ok, np.maximum(w_st, 0.25), w_st).astype(np.float32)
            else:
                w_s15_bi = 0.15 if n_sync_s5 >= 4 else 0.65
                w_st = np.where(
                    st_pts == 5,
                    1.0,
                    np.where(
                        st_pts == 6,
                        0.60,
                        np.where(
                            st_pts == 15,
                            w_s15_bi,
                            np.where(st_pts == 9, 0.25, 0.0),
                        ),
                    ),
                ).astype(np.float32)

            # One-sided multipath sign gate & mirror disagreement suppression
            multipath_jump = np.isin(st_pts, [6, 9, 15]) & ((d_tof - d_mod) > 2.0 * sigma_surf)
            spec_disagree = np.isin(st_pts, [6, 9]) & (np.abs(raw_log_ratio) > 0.22)
            w_st = np.where(
                multipath_jump | spec_disagree | (depth_ratio_pred_tof >= 1.60),
                0.0,
                w_st,
            ).astype(np.float32)
            keep = w_st > 0.0
            rs = rs[keep]
            cs = cs[keep]
            d_tof = d_tof[keep]
            d_mod = d_mod[keep]
            w_st = w_st[keep]
            st_pts = st_pts[keep]
            raw_log_ratio = raw_log_ratio[keep]
        else:
            st_pts = None
            lambda_wall = float(np.median(d_tof))
            sigma_wall = max(
                float(1.4826 * np.median(np.abs(d_tof - lambda_wall))),
                0.015 * lambda_wall,
            )
            w_st = np.where(depth_ratio_pred_tof >= 1.65, 0.02, 1.0).astype(np.float32)

        if len(rs) < 8:
            return dense_metric
        log_ratio = np.clip(raw_log_ratio, -0.20, 0.20).astype(np.float32)
        if float(np.max(np.abs(log_ratio))) < 0.015 or float(np.sum(w_st)) < 1.0:
            return dense_metric

        h, w = dense_metric.shape
        step = 8 if (h >= 128 and w >= 128) else (4 if (h >= 64 and w >= 64) else 1)
        ys = np.arange(0, h, step, dtype=np.float32)
        xs = np.arange(0, w, step, dtype=np.float32)
        yy = xx = None
        rel_sub = rel_depth[::step, ::step]
        rel_med = max(float(np.median(rel_depth[rs, cs])), 1e-4)
        rel_min_clip = max(1e-4, 0.05 * rel_med)
        rel_max_clip = 6.0 * rel_med
        log_rel_sub = np.log(np.clip(rel_sub, rel_min_clip, rel_max_clip)).astype(np.float32)
        log_rel_pts = np.log(np.clip(rel_depth[rs, cs], rel_min_clip, rel_max_clip)).astype(np.float32)

        sigma_xy_fallback = 0.22 * float(max(h, w))
        if st_pts is not None:
            s5_anchor_mask = st_pts == 5
            n_s5 = int(np.count_nonzero(s5_anchor_mask))
        else:
            s5_anchor_mask = np.zeros(len(rs), dtype=bool)
            n_s5 = 0
        conf_w = w_st
        if n_s5 >= 4:
            shrink = float(n_s5) / float(n_s5 + 4.0)
            s5_prior = shrink * float(np.median(log_ratio[s5_anchor_mask]))
        else:
            s5_prior = float(np.sum(conf_w * log_ratio) / max(float(np.sum(conf_w)), 1.0)) * 0.5
        w_prior = 0.20

        dense_sub = dense_metric[::step, ::step]
        if st_pts is not None:
            rel_sig_src = float(sigma_surf / max(lambda_wall, 1e-4))
        else:
            rel_sig_src = float(sigma_wall / max(lambda_wall, 1e-4))

        corr_sub, yy, xx = cls._eval_coplanar_bilateral_log_scale_sub(
            ys=ys,
            xs=xs,
            dense_sub=dense_sub,
            rel_sub=rel_sub,
            rs=rs,
            cs=cs,
            d_mod=d_mod,
            d_tof=d_tof,
            rel_pts=rel_depth[rs, cs],
            w_st=w_st,
            log_ratio=log_ratio,
            s5_anchor_mask=s5_anchor_mask,
            s5_prior=s5_prior,
            w_prior=w_prior,
            z_min_dyn=float(z_min_dyn),
            z_max_dyn=float(z_max_dyn),
            sigma_xy_max=sigma_xy_fallback,
            rel_sig_src=rel_sig_src,
        )
        if step > 1:
            corr_full = _resize_image(corr_sub.astype(np.float32), (w, h))
        else:
            corr_full = corr_sub
        out = dense_metric * np.exp(np.clip(corr_full, -0.20, 0.20))

        # Local status=5 anti-bridging anchor pass (Pass 2, scale-equivariant with M_obj boundary break):
        if st_pts is not None:
            s5_sel = (st_pts == 5) & (w_st > 0.5)
            if int(np.count_nonzero(s5_sel)) >= 4:
                r5 = rs[s5_sel]
                c5 = cs[s5_sel]
                z5_tof = sparse_tof[r5, c5].astype(np.float32)
                z5_out = out[r5, c5].astype(np.float32)
                pull_def = z5_tof - z5_out
                abs_pull = np.abs(pull_def)
                if float(np.max(abs_pull)) >= 0.012 * z_med_i:
                    d2_55 = (r5[:, None] - r5[None, :]) ** 2 + (c5[:, None] - c5[None, :]) ** 2
                    rad5_sq = (0.20 * float(max(h, w))) ** 2
                    nb_ok = (
                        (d2_55 > 0)
                        & (d2_55 <= rad5_sq)
                        & (np.abs(z5_tof[:, None] - z5_tof[None, :]) <= 0.065 * z_med_i)
                    )
                    coherent_5 = np.sum(nb_ok, axis=1) >= 1
                    bridged_5 = (
                        coherent_5
                        & (abs_pull >= 0.010 * z_med_i)
                        & (abs_pull <= 0.15 * z_med_i)
                    )
                    if int(np.count_nonzero(bridged_5)) >= 2:
                        res_log_5 = np.where(
                            coherent_5,
                            np.clip(np.log(z5_tof / np.maximum(z5_out, z_min_dyn)), -0.18, 0.18),
                            0.0,
                        ).astype(np.float32)
                        w_5 = np.where(bridged_5, 4.0, np.where(coherent_5, 1.0, 0.5)).astype(np.float32)
                        sig_xy_loc = 0.085 * float(max(h, w))
                        sig_d_loc = 0.045
                        log_rel_5 = np.log(np.clip(rel_depth[r5, c5], rel_min_clip, rel_max_clip)).astype(np.float32)
                        if JIT_ENABLED and len(r5) > 0:
                            corr_5_sub = nb_bilateral_log_scale_grid(
                                ys,
                                xs,
                                np.ascontiguousarray(log_rel_sub, dtype=np.float32),
                                np.ascontiguousarray(r5, dtype=np.float32),
                                np.ascontiguousarray(c5, dtype=np.float32),
                                np.ascontiguousarray(log_rel_5, dtype=np.float32),
                                np.ascontiguousarray(w_5, dtype=np.float32),
                                np.ascontiguousarray(res_log_5, dtype=np.float32),
                                float(0.5 / (sig_xy_loc ** 2)),
                                float(0.5 / (sig_d_loc ** 2)),
                                0.0,
                                0.10,
                            )
                        else:
                            if yy is None:
                                yy, xx = np.meshgrid(ys, xs, indexing="ij")
                            d2_xy_5 = (
                                (yy[:, :, None] - r5[None, None, :].astype(np.float32)) ** 2
                                + (xx[:, :, None] - c5[None, None, :].astype(np.float32)) ** 2
                            ) / (2.0 * (sig_xy_loc ** 2))
                            d2_d_5 = ((log_rel_sub[:, :, None] - log_rel_5[None, None, :]) ** 2) / (2.0 * (sig_d_loc ** 2))
                            w_loc = np.exp(-np.clip(d2_xy_5 + d2_d_5, 0.0, 30.0)) * w_5[None, None, :]
                            corr_5_sub = np.sum(w_loc * res_log_5[None, None, :], axis=2) / (np.sum(w_loc, axis=2) + 0.10)
                        corr_5_full = (
                            _resize_image(corr_5_sub.astype(np.float32), (w, h))
                            if step > 1
                            else corr_5_sub
                        )
                        if obj_mask is not None and obj_mask.shape == dense_metric.shape:
                            corr_5_full = np.where(np.asarray(obj_mask, dtype=bool), 0.0, corr_5_full)
                        else:
                            fg_step_mask = (out < (lambda_wall - 3.0 * sigma_wall)) & (corr_5_full > 0.0)
                            corr_5_full = np.where(fg_step_mask, 0.0, corr_5_full)
                        out = out * np.exp(np.clip(corr_5_full, -0.18, 0.18))

        invalid = dense_metric <= 0.0
        out = np.clip(out, z_min_dyn, z_max_dyn).astype(dense_metric.dtype)
        out[invalid] = 0.0
        return out

    @staticmethod
    def _normalize_rgb_input(
        rgb: np.ndarray,
        color_order: Literal["RGB", "BGR"] = "RGB",
    ) -> np.ndarray:
        if str(color_order).upper() == "BGR" and rgb.ndim == 3 and rgb.shape[2] == 3:
            return np.ascontiguousarray(rgb[..., ::-1])
        return rgb

    @staticmethod
    def _prepare_stateless_work_and_planes(
        sparse_tof: np.ndarray,
        intrinsics: np.ndarray,
        h: int,
        w: int,
        *,
        g_cam: np.ndarray | None = None,
        z_max_ghost: float | None = None,
        sparse_status: np.ndarray | None = None,
    ) -> dict:
        """Run stateless outlier suppression, gravity-plane fitting, and pre-gate."""
        work = np.array(sparse_tof, dtype=np.float32, copy=True)
        status_dropped = 0
        has_status_grid = sparse_status is not None and sparse_status.shape == work.shape
        has_populated_status = has_status_grid and bool(np.any(sparse_status != 0))
        if has_populated_status:
            work, status_dropped = _filter_far_s6_s9_outliers(work, sparse_status, intrinsics, g_cam)
            z_med_init = _frame_z_med(work, sparse_status)
            z_min_init, z_max_init = _dynamic_depth_bounds(z_med_init)
            valid_w = np.isfinite(work) & (work >= z_min_init) & (work <= z_max_init)
            sync_s5 = valid_w & (sparse_status == 5)
            s15_mask = valid_w & (sparse_status == 15)
            if np.any(sync_s5) and np.any(s15_mask):
                r5, c5 = np.where(sync_s5)
                z5 = work[r5, c5]
                r15, c15 = np.where(s15_mask)
                z15 = work[r15, c15]
                d2 = (r15[:, None] - r5[None, :]) ** 2 + (c15[:, None] - c5[None, :]) ** 2
                nn_idx = np.argmin(d2, axis=1)
                min_dist_px = np.sqrt(d2[np.arange(len(r15)), nn_idx])
                z5_near = z5[nn_idx]
                local_radius_px = 0.25 * float(max(h, w))
                inconsistent_s15 = (min_dist_px <= local_radius_px) & (
                    np.abs(z15 - z5_near) > 0.15 * z5_near
                )
                if np.any(inconsistent_s15):
                    work[r15[inconsistent_s15], c15[inconsistent_s15]] = 0.0
        work_filtered = work.copy()

        z_med_work = _frame_z_med(work, sparse_status)
        z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_work)
        s_ref_work = _geometric_depth_scale(z_med_work)
        inlier_thr_work = PLANE_INLIER_M * _sensor_noise_scale(z_med_work)

        fusion_off = g_cam is None and z_max_ghost is None
        dropped = status_dropped
        trusted = None
        secondary = None
        uv = None
        secondary_uv = None
        pregate_disambig_list: list = []
        reason = "fusion_off"
        input_empty = not np.any(np.isfinite(work) & (work >= z_min_dyn) & (work <= z_max_dyn))
        if not fusion_off:
            try:
                rows, cols = np.where(np.isfinite(work) & (work >= z_min_dyn) & (work <= z_max_dyn))
                pts = None
                if g_cam is not None and len(rows) >= HORIZ_CEIL_MIN_INLIERS:
                    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
                    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
                    z = work[rows, cols].astype(np.float64)
                    x = (cols - cx) / fx * z
                    y = (rows - cy) / fy * z
                    pts = np.column_stack([x, y, z])
                    has_status = has_populated_status
                    st_rc = sparse_status[rows, cols] if has_status else None
                    # Prefer synchronous status==5 points (and consistent status==15 points) for plane fitting
                    if has_status:
                        s5_idx = np.flatnonzero(st_rc == 5)
                        s5_15_idx = np.flatnonzero((st_rc == 5) | (st_rc == 15))
                        fit_idx = s5_idx if len(s5_idx) >= PLANE_MIN_INLIERS else s5_15_idx
                        if len(fit_idx) >= PLANE_MIN_INLIERS:
                            s5_planes = fit_multi_planes_gravity_constrained(
                                pts[fit_idx], g_cam, z_max_ghost=z_max_ghost, max_planes=1, s_ref=s_ref_work
                            )
                            if s5_planes:
                                fit_s5 = s5_planes[0]
                                n_fit = np.asarray(fit_s5["n"], dtype=np.float64)
                                d_fit = float(fit_s5["D"])
                                inl_s5 = np.flatnonzero(
                                    np.abs(pts[s5_15_idx] @ n_fit + d_fit) < inlier_thr_work
                                )
                                inl_all = s5_15_idx[inl_s5]
                                trusted = {
                                    "n": n_fit,
                                    "D": d_fit,
                                    "inlier_index": inl_all,
                                    "median_z": float(np.median(pts[inl_all, 2])) if len(inl_all) > 0 else fit_s5["median_z"],
                                    "kind": fit_s5.get("kind", "wall"),
                                }
                        elif len(fit_idx) >= HORIZ_CEIL_MIN_INLIERS:
                            s5_planes = fit_multi_planes_gravity_constrained(
                                pts[fit_idx], g_cam, z_max_ghost=z_max_ghost, max_planes=2, s_ref=s_ref_work
                            )
                            if s5_planes:
                                p0 = dict(s5_planes[0])
                                p0["inlier_index"] = fit_idx[p0["inlier_index"]]
                                trusted = p0
                                if len(s5_planes) > 1:
                                    p1 = dict(s5_planes[1])
                                    p1["inlier_index"] = fit_idx[p1["inlier_index"]]
                                    secondary = p1
                                    sec_global_idx = secondary["inlier_index"]
                                    secondary_uv = np.column_stack([cols[sec_global_idx], rows[sec_global_idx]])
                    if trusted is None and not has_status:
                        multi_planes = fit_multi_planes_gravity_constrained(
                            pts, g_cam, z_max_ghost=z_max_ghost, max_planes=2, s_ref=s_ref_work
                        )
                        if multi_planes:
                            trusted = multi_planes[0]
                            if len(multi_planes) > 1:
                                secondary = multi_planes[1]
                                sec_global_idx = secondary["inlier_index"]
                                secondary_uv = np.column_stack([cols[sec_global_idx], rows[sec_global_idx]])
                    # Check for a secondary vertical wall or horizontal ceiling/floor plane
                    if trusted is not None and secondary is None:
                        if has_status:
                            rem_mask = (st_rc == 5).copy()
                        else:
                            rem_mask = np.ones(len(pts), dtype=bool)
                        rem_mask[trusted["inlier_index"]] = False
                        rem_idx = np.flatnonzero(rem_mask)
                        if len(rem_idx) >= HORIZ_CEIL_MIN_INLIERS:
                            sec_planes = fit_multi_planes_gravity_constrained(
                                pts[rem_idx], g_cam, z_max_ghost=z_max_ghost, max_planes=1, s_ref=s_ref_work
                            )
                            if sec_planes:
                                sec_fit = sec_planes[0]
                                cos_ang = abs(float(np.dot(trusted["n"], sec_fit["n"])))
                                if cos_ang < 0.85:  # distinct wall/ceiling orientation (> ~31 deg)
                                    sec_global_idx = rem_idx[sec_fit["inlier_index"]]
                                    secondary = {
                                        "n": sec_fit["n"],
                                        "D": sec_fit["D"],
                                        "inlier_index": sec_global_idx,
                                        "median_z": sec_fit["median_z"],
                                        "kind": sec_fit.get("kind", "wall"),
                                    }
                                    secondary_uv = np.column_stack([cols[sec_global_idx], rows[sec_global_idx]])
                if trusted is not None:
                    uv = np.column_stack(
                        [cols[trusted["inlier_index"]], rows[trusted["inlier_index"]]]
                    )
                    reason = "trusted_inpaint"
                elif g_cam is None:
                    reason = "no_gravity"
                else:
                    reason = "no_plane_ghost_cap"
                try:
                    work, pg_dropped = pregate_sparse_tof(
                        work,
                        intrinsics,
                        trusted,
                        uv,
                        z_max_ghost,
                        secondary_uv=secondary_uv,
                        sparse_status=sparse_status,
                        g_cam=g_cam,
                        out_disambig=pregate_disambig_list,
                    )
                except TypeError:
                    work, pg_dropped = pregate_sparse_tof(
                        work,
                        intrinsics,
                        trusted,
                        uv,
                        z_max_ghost,
                        secondary_uv=secondary_uv,
                        sparse_status=sparse_status,
                        g_cam=g_cam,
                    )
                dropped += int(pg_dropped)
            except Exception:
                logger.warning("planar pre-gate failed; using filtered sparse ToF", exc_info=True)
                work = work_filtered.copy()
                dropped = status_dropped
                trusted = None
                secondary = None
                uv = None
                secondary_uv = None
                reason = "pregate_failed"
            remain = np.any(np.isfinite(work) & (work >= z_min_dyn) & (work <= z_max_dyn))
            if (not remain) and (dropped > 0 or not input_empty):
                return {
                    "empty_after_pregate": True,
                    "dropped": int(dropped),
                }

        z_med_work = _frame_z_med(work, sparse_status)
        z_min_dyn, z_max_dyn = _dynamic_depth_bounds(z_med_work)
        inlier_thr_work = PLANE_INLIER_M * _sensor_noise_scale(z_med_work)
        mask = np.isfinite(work) & (work >= z_min_dyn) & (work <= z_max_dyn)
        if has_populated_status:
            is_s59 = (sparse_status == 5) | (sparse_status == 9)
            s59_m = mask & is_s59
            n_s59 = int(np.count_nonzero(s59_m))
            if n_s59 >= 4:
                onnx_mask = s59_m
            elif n_s59 > 0:
                onnx_mask = mask & (is_s59 | (sparse_status == 6))
            else:
                onnx_mask = mask & (is_s59 | (sparse_status == 6) | (sparse_status == 15))
        else:
            onnx_mask = mask
        onnx_work = np.where(onnx_mask, work, 0.0).astype(np.float32)

        return {
            "empty_after_pregate": False,
            "work": work,
            "work_filtered": work_filtered,
            "has_populated_status": has_populated_status,
            "z_med_work": z_med_work,
            "z_min_dyn": z_min_dyn,
            "z_max_dyn": z_max_dyn,
            "s_ref_work": s_ref_work,
            "inlier_thr_work": inlier_thr_work,
            "fusion_off": fusion_off,
            "dropped": int(dropped),
            "trusted": trusted,
            "secondary": secondary,
            "uv": uv,
            "secondary_uv": secondary_uv,
            "pregate_disambig_list": pregate_disambig_list,
            "reason": reason,
            "mask": mask,
            "onnx_mask": onnx_mask,
            "onnx_work": onnx_work,
        }

    def _get_or_infer_relative_depth(
        self,
        rgb: np.ndarray,
        work: np.ndarray,
        onnx_work: np.ndarray,
        onnx_mask: np.ndarray,
        intrinsics: np.ndarray,
        *,
        z_med_work: float,
        sparse_status: np.ndarray | None = None,
        rgb_path: str | None = None,
        allow_fallback: bool = True,
    ) -> tuple[np.ndarray | None, object | None, bool]:
        """Thread-safely lookup or infer DepthOR relative depth without touching anchor/semantic state."""
        h, w, _ = rgb.shape
        model_path = settings.MODEL_WEIGHTS_PATH
        session = DepthorModelManager.get_session(model_path)
        cache_key = rgb_path if rgb_path is not None else None
        svc_cls = type(self)
        shared_rel_cache_lock = getattr(svc_cls, "_SHARED_REL_CACHE_LOCK", None)
        if shared_rel_cache_lock is None:
            shared_rel_cache_lock = threading.Lock()
        shared_rel_depth_cache = getattr(svc_cls, "_SHARED_REL_DEPTH_CACHE", None)
        shared_rel_depth_cache_sig = getattr(svc_cls, "_SHARED_REL_DEPTH_CACHE_SIG", None)
        onnx_infer_lock = getattr(svc_cls, "_ONNX_INFER_LOCK", None)
        if onnx_infer_lock is None:
            onnx_infer_lock = threading.Lock()
        with shared_rel_cache_lock:
            rel_cache = getattr(self, "_rel_depth_cache", None)
            if rel_cache is None:
                rel_cache = {}
                self._rel_depth_cache = rel_cache
            sig_cache = getattr(self, "_rel_depth_cache_sig", None)
            if sig_cache is None:
                sig_cache = {}
                self._rel_depth_cache_sig = sig_cache

        tof_sig = None
        shared_sig = None
        if cache_key is not None:
            hasher = hashlib.sha1()
            hasher.update(np.array([h, w], dtype=np.int32).tobytes())
            hasher.update(np.round(np.asarray(intrinsics, dtype=np.float64), 4).tobytes())
            hasher.update(np.ascontiguousarray(rgb[::16, ::16]).tobytes())
            nz_r, nz_c = np.where(onnx_work > 0)
            if len(nz_r) > 0:
                hasher.update(nz_r.astype(np.int32).tobytes())
                hasher.update(nz_c.astype(np.int32).tobytes())
                hasher.update(np.round(onnx_work[nz_r, nz_c] * 1000.0).astype(np.int32).tobytes())
            tof_sig = hasher.digest()
            if session is not None:
                shared_sig = hashlib.sha1(tof_sig + f"|{id(session)}".encode("ascii")).digest()

        def _lookup_cached_rel_depth() -> np.ndarray | None:
            if cache_key is None:
                return None
            max_rel_cache = max(256, int(getattr(self, "_rel_cache_capacity", 256)))
            max_shared_cache = max(512, max_rel_cache)
            if cache_key in rel_cache and cache_key not in sig_cache:
                arr_hit = rel_cache.pop(cache_key)
                rel_cache[cache_key] = arr_hit
                return arr_hit.copy()
            if sig_cache.get(cache_key) == tof_sig and cache_key in rel_cache:
                arr_hit = rel_cache.pop(cache_key)
                rel_cache[cache_key] = arr_hit
                return arr_hit.copy()
            if cache_key in getattr(self, "_keep_rel_depth_keys", ()) and cache_key in rel_cache:
                arr_hit = rel_cache.pop(cache_key)
                rel_cache[cache_key] = arr_hit
                return arr_hit.copy()
            if (
                shared_sig is not None
                and shared_rel_depth_cache is not None
                and shared_rel_depth_cache_sig is not None
                and shared_rel_depth_cache_sig.get(cache_key) == shared_sig
                and cache_key in shared_rel_depth_cache
            ):
                cached_arr = shared_rel_depth_cache.pop(cache_key)
                shared_rel_depth_cache[cache_key] = cached_arr
                cached_copy = cached_arr.copy()
                if cache_key in rel_cache:
                    rel_cache.pop(cache_key, None)
                elif len(rel_cache) >= max_rel_cache:
                    oldest_key = next(iter(rel_cache))
                    rel_cache.pop(oldest_key, None)
                    sig_cache.pop(oldest_key, None)
                rel_cache[cache_key] = cached_copy.copy()
                sig_cache[cache_key] = tof_sig
                return cached_copy
            return None

        def _store_cached_rel_depth(arr: np.ndarray) -> None:
            if cache_key is None:
                return
            max_rel_cache = max(256, int(getattr(self, "_rel_cache_capacity", 256)))
            max_shared_cache = max(512, max_rel_cache)
            if cache_key in rel_cache:
                rel_cache.pop(cache_key, None)
            elif len(rel_cache) >= max_rel_cache:
                oldest_key = next(iter(rel_cache))
                rel_cache.pop(oldest_key, None)
                sig_cache.pop(oldest_key, None)
            rel_cache[cache_key] = arr.copy()
            if tof_sig is not None:
                sig_cache[cache_key] = tof_sig
            if (
                shared_sig is not None
                and shared_rel_depth_cache is not None
                and shared_rel_depth_cache_sig is not None
            ):
                if cache_key in shared_rel_depth_cache:
                    shared_rel_depth_cache.pop(cache_key, None)
                elif len(shared_rel_depth_cache) >= max_shared_cache:
                    oldest_shared = next(iter(shared_rel_depth_cache))
                    shared_rel_depth_cache.pop(oldest_shared, None)
                    shared_rel_depth_cache_sig.pop(oldest_shared, None)
                shared_rel_depth_cache[cache_key] = arr.copy()
                shared_rel_depth_cache_sig[cache_key] = shared_sig

        rel_depth = None
        if cache_key is not None:
            with shared_rel_cache_lock:
                rel_depth = _lookup_cached_rel_depth()

        is_fallback_rel = session is None
        if rel_depth is not None:
            return rel_depth, session, is_fallback_rel

        if session is None:
            if not allow_fallback:
                return None, None, True
            rel_depth = self._fallback_smooth_tof(work, rgb=rgb)
            return rel_depth, None, True

        geom = _compute_letterbox_geometry(h, w, intrinsics, target_size=(518, 518))
        tensors = self.construct_input_tensor(
            rgb,
            onnx_work,
            onnx_mask,
            intrinsics,
            target_size=(518, 518),
            sparse_status=sparse_status,
        )
        s_norm_i = float(tensors.get("s_norm", 1.0))
        z_med_i = float(tensors.get("z_med", z_med_work))
        input_feed = {
            "rgb": np.expand_dims(tensors["rgb"], axis=0),
            "tof_depth": np.expand_dims(tensors["tof_depth"], axis=0),
            "active_mask": np.expand_dims(tensors["active_mask"], axis=0),
            "rays": np.expand_dims(tensors["rays"], axis=0),
        }

        outputs = None
        with onnx_infer_lock:
            if cache_key is not None:
                with shared_rel_cache_lock:
                    rel_depth = _lookup_cached_rel_depth()
            if rel_depth is not None:
                return rel_depth, session, False
            try:
                with cuda_guard():
                    outputs = session.run(None, input_feed)
            except Exception as exc:
                if "AllocateRawInternal" in str(exc) or "memory" in str(exc).lower():
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        with cuda_guard():
                            outputs = session.run(None, input_feed)
                    except Exception:
                        cpu_sess = DepthorModelManager.get_cpu_session(model_path)
                        if cpu_sess is not None:
                            logger.info("ONNX CUDA arena allocation failed; running Depthor+ on CPUExecutionProvider.")
                            outputs = cpu_sess.run(None, input_feed)
                        else:
                            logger.warning("ONNX CUDA arena allocation failed; falling back to smooth ToF prior.")
                            outputs = None
                else:
                    logger.warning("ONNX inference failed (%s); falling back to smooth ToF prior.", exc)
                    outputs = None

            if outputs is not None:
                out_depth = np.squeeze(outputs[0])
                if out_depth.ndim == 3 and out_depth.shape[0] == 128:
                    bins = np.exp(np.linspace(np.log(0.1), np.log(8.0), 128)).reshape(128, 1, 1)
                    exp_logits = np.exp(out_depth - np.max(out_depth, axis=0, keepdims=True))
                    probs = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
                    rel_depth_518 = np.sum(probs * bins, axis=0)
                else:
                    rel_depth_518 = np.asarray(out_depth, dtype=np.float32).copy()
                if rel_depth_518.ndim == 2 and rel_depth_518.shape == (518, 518):
                    cropped = rel_depth_518[
                        geom.pad_top : geom.pad_top + geom.h_scaled,
                        geom.pad_left : geom.pad_left + geom.w_scaled,
                    ]
                else:
                    cropped = rel_depth_518
                rel_depth = _resize_image(cropped, (w, h)) * np.float32(s_norm_i)
                z_min_i, z_max_i = _dynamic_depth_bounds(z_med_i)
                rel_depth = np.clip(rel_depth, z_min_i, z_max_i).astype(np.float32)
                if cache_key is not None:
                    with shared_rel_cache_lock:
                        _store_cached_rel_depth(rel_depth)
                return rel_depth, session, False

        if not allow_fallback:
            return None, session, True
        rel_depth = self._fallback_smooth_tof(work, rgb=rgb)
        return rel_depth, session, True

    def warm_relative_depth_cache(
        self,
        rgb: np.ndarray,
        sparse_tof: np.ndarray,
        intrinsics: np.ndarray,
        *,
        g_cam: np.ndarray | None = None,
        z_max_ghost: float | None = None,
        sparse_status: np.ndarray | None = None,
        rgb_path: str | None = None,
        color_order: Literal["RGB", "BGR"] = "RGB",
        return_prep: bool = False,
    ) -> np.ndarray | None | tuple[np.ndarray | None, dict | None]:
        """Warm the DepthOR relative-depth cache without mutating stateful anchor or semantic fields."""
        if rgb_path is None and not return_prep:
            return None
        rgb_norm = self._normalize_rgb_input(rgb, color_order=color_order)
        h, w, _ = rgb_norm.shape
        prep = self._prepare_stateless_work_and_planes(
            sparse_tof,
            intrinsics,
            h,
            w,
            g_cam=g_cam,
            z_max_ghost=z_max_ghost,
            sparse_status=sparse_status,
        )
        if prep["empty_after_pregate"] or rgb_path is None:
            return (None, prep) if return_prep else None
        rel_depth, _, is_fallback_rel = self._get_or_infer_relative_depth(
            rgb_norm,
            prep["work"],
            prep["onnx_work"],
            prep["onnx_mask"],
            intrinsics,
            z_med_work=prep["z_med_work"],
            sparse_status=sparse_status,
            rgb_path=rgb_path,
            allow_fallback=False,
        )
        out_rel = None if (is_fallback_rel or rel_depth is None) else rel_depth
        return (out_rel, prep) if return_prep else out_rel

    def run_depthor_plus(
        self,
        rgb: np.ndarray,
        sparse_tof: np.ndarray,
        intrinsics: np.ndarray,
        *,
        g_cam: np.ndarray | None = None,
        z_max_ghost: float | None = None,
        sparse_status: np.ndarray | None = None,
        rgb_path: str | None = None,
        apply_bilateral_scale_field: bool = True,
        apply_planar_inpaint: bool = True,
        color_order: Literal["RGB", "BGR"] = "RGB",
        pose_c2w: np.ndarray | None = None,
        _precomputed_prep: dict | None = None,
    ) -> np.ndarray:
        rgb = self._normalize_rgb_input(rgb, color_order=color_order)
        h, w, _ = rgb.shape
        prep = (
            _precomputed_prep
            if isinstance(_precomputed_prep, dict)
            else self._prepare_stateless_work_and_planes(
                sparse_tof,
                intrinsics,
                h,
                w,
                g_cam=g_cam,
                z_max_ghost=z_max_ghost,
                sparse_status=sparse_status,
            )
        )
        if prep["empty_after_pregate"]:
            self.last_fusion_info = {
                "trusted_plane": False,
                "reason": "empty_mask",
                "n": None,
                "D": None,
                "inliers": 0,
                "median_z": None,
                "pre_gate_dropped": int(prep["dropped"]),
                "inpainted_pixels": 0,
                "z_max_ghost": z_max_ghost,
                "unanchored_seed_fallback": False,
                "mirror_glass_mask": None,
                "portal_recess_mask": None,
                "obj_mask": None,
            }
            return np.zeros((h, w), dtype=np.float32)

        work = prep["work"]
        work_filtered = prep["work_filtered"]
        has_populated_status = prep["has_populated_status"]
        z_med_work = prep["z_med_work"]
        z_min_dyn = prep["z_min_dyn"]
        z_max_dyn = prep["z_max_dyn"]
        s_ref_work = prep["s_ref_work"]
        inlier_thr_work = prep["inlier_thr_work"]
        fusion_off = prep["fusion_off"]
        dropped = prep["dropped"]
        trusted = prep["trusted"]
        secondary = prep["secondary"]
        uv = prep["uv"]
        secondary_uv = prep["secondary_uv"]
        pregate_disambig_list = prep["pregate_disambig_list"]
        reason = prep["reason"]
        mask = prep["mask"]
        onnx_mask = prep["onnx_mask"]
        onnx_work = prep["onnx_work"]
        inpainted = 0

        prim_hull_u8: np.ndarray | None = (
            trusted.get("raw_hull_u8") if isinstance(trusted, dict) else None
        )
        sec_hull_u8: np.ndarray | None = (
            secondary.get("raw_hull_u8") if isinstance(secondary, dict) else None
        )

        def _get_prim_hull_u8() -> np.ndarray | None:
            nonlocal prim_hull_u8
            if prim_hull_u8 is None and uv is not None:
                prim_hull_u8 = inlier_support_mask(h, w, uv, dilate_px=INLIER_HULL_DILATE_PX)
            return prim_hull_u8

        def _get_sec_hull_u8() -> np.ndarray | None:
            nonlocal sec_hull_u8
            if sec_hull_u8 is None and secondary_uv is not None:
                sec_hull_u8 = inlier_support_mask(h, w, secondary_uv, dilate_px=INLIER_HULL_DILATE_PX)
            return sec_hull_u8

        disambig_pre = pregate_disambig_list[-1] if pregate_disambig_list else None
        rel_depth, session, is_fallback_rel = self._get_or_infer_relative_depth(
            rgb,
            work,
            onnx_work,
            onnx_mask,
            intrinsics,
            z_med_work=z_med_work,
            sparse_status=sparse_status,
            rgb_path=rgb_path,
            allow_fallback=True,
        )

        try:
            clean_mask = self.remove_tof_anomalies(
                rel_depth, work, mask, sparse_status=sparse_status
            )
        except TypeError:
            clean_mask = self.remove_tof_anomalies(rel_depth, work, mask)

        mirror_glass_mask = None
        portal_recess_mask = None
        obj_mask = None
        sem_alcove_mask = None
        disambig_sem = None
        semantic_cache_hit = False
        with self._get_cache_lock():
            last_sem_kf = getattr(self, "_last_semantic_kf", None)
            last_sem_kf = dict(last_sem_kf) if isinstance(last_sem_kf, dict) else None
        if (
            pose_c2w is not None
            and isinstance(last_sem_kf, dict)
            and last_sem_kf.get("shape") == (h, w)
            and last_sem_kf.get("pose_c2w") is not None
            and np.any(clean_mask)
        ):
            try:
                T_curr = np.asarray(pose_c2w, dtype=np.float64).reshape(4, 4)
                T_prev = np.asarray(last_sem_kf["pose_c2w"], dtype=np.float64).reshape(4, 4)
                dt_m = float(np.linalg.norm(T_curr[:3, 3] - T_prev[:3, 3]))
                R_rel = T_prev[:3, :3].T @ T_curr[:3, :3]
                cos_rot = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
                drot_deg = float(np.rad2deg(np.arccos(cos_rot)))
                prev_z_med = float(last_sem_kf.get("z_med", z_med_work))
                if (
                    dt_m < (0.05 / Z_CANONICAL_GEOM_REF_M) * max(z_med_work, 1e-3)
                    and drot_deg < 3.0
                    and abs(z_med_work - prev_z_med) <= 0.15 * max(prev_z_med, 1e-3)
                ):
                    mirror_glass_mask = last_sem_kf.get("mirror_glass_mask")
                    portal_recess_mask = last_sem_kf.get("portal_recess_mask")
                    obj_mask = last_sem_kf.get("obj_mask")
                    sem_alcove_mask = last_sem_kf.get("alcove_mask")
                    semantic_cache_hit = True
            except Exception:
                semantic_cache_hit = False

        if not semantic_cache_hit and intrinsics is not None and not fusion_off:
            try:
                m_seed_sem = clean_mask if np.any(clean_mask) else mask
                if has_populated_status and np.any(m_seed_sem & (sparse_status == 5)):
                    m_s5_sem = m_seed_sem & (sparse_status == 5) & (rel_depth > 1e-6)
                else:
                    m_s5_sem = m_seed_sem & (rel_depth > 1e-6)
                wall_plane_sem = trusted
                if wall_plane_sem is None and int(np.count_nonzero(m_s5_sem)) >= 6:
                    r_sem, c_sem = np.where(m_s5_sem)
                    z_sem = work[r_sem, c_sem].astype(np.float64)
                    fx_s, fy_s = float(intrinsics[0, 0]), float(intrinsics[1, 1])
                    cx_s, cy_s = float(intrinsics[0, 2]), float(intrinsics[1, 2])
                    pts_sem = np.column_stack(
                        [(c_sem - cx_s) / fx_s * z_sem, (r_sem - cy_s) / fy_s * z_sem, z_sem]
                    )
                    g_sem = (
                        np.asarray(g_cam, dtype=np.float64)
                        if g_cam is not None
                        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    )
                    wall_plane_sem = _ransac_single_gravity_plane(
                        pts_sem, g_sem, z_max_ghost=z_max_ghost, min_inliers=6, s_ref=s_ref_work
                    )
                    if wall_plane_sem is None:
                        z_p35 = float(np.percentile(z_sem, 35.0))
                        inl_w = np.abs(z_sem - z_p35) <= 0.15 * max(z_p35, 1e-3)
                        z_wall = float(np.median(z_sem[inl_w])) if np.any(inl_w) else float(np.median(z_sem))
                        wall_plane_sem = {
                            "n": np.array([0.0, 0.0, -1.0], dtype=np.float64),
                            "D": float(z_wall),
                        }
                if wall_plane_sem is not None and np.any(m_s5_sem):
                    lam_sem = analytical_z_plane(
                        wall_plane_sem["n"], wall_plane_sem["D"], intrinsics, h, w
                    )
                    m_wall_s5 = (
                        m_s5_sem
                        & np.isfinite(lam_sem)
                        & (np.abs(work - lam_sem) <= 0.12 * np.maximum(lam_sem, 1e-3))
                    )
                    if np.any(m_wall_s5):
                        s0_sem = float(
                            np.median(work[m_wall_s5] / np.maximum(rel_depth[m_wall_s5], 1e-6))
                        )
                    else:
                        s0_sem = float(
                            np.median(work[m_s5_sem] / np.maximum(rel_depth[m_s5_sem], 1e-6))
                        )
                    d_init_sem = (s0_sem * rel_depth).astype(np.float32)
                    disambig_sem = disambiguate_recessed_regions_4way(
                        d_init_sem,
                        work_filtered,
                        sparse_status,
                        intrinsics,
                        g_cam=g_cam,
                        wall_plane=wall_plane_sem,
                    )
                    mirror_glass_mask = disambig_sem.mirror_glass_mask.copy()
                    # Strictly true_open_doorway (portal_mask) ONLY; keep 100% of structural_alcove unmasked!
                    portal_recess_mask = disambig_sem.true_open_doorway.copy()
                    if secondary is not None:
                        z_sec_sem = analytical_z_plane(secondary["n"], secondary["D"], intrinsics, h, w)
                        sec_consistent = np.isfinite(z_sec_sem) & (
                            np.abs(d_init_sem - z_sec_sem) <= 2.5 * inlier_thr_work
                        )
                        if secondary_uv is not None and len(secondary_uv) >= 3:
                            sec_consistent = sec_consistent | (_get_sec_hull_u8() > 0)
                        mirror_glass_mask &= ~sec_consistent
                        portal_recess_mask &= ~sec_consistent
                    if session is not None and not is_fallback_rel and np.any(portal_recess_mask):
                        lam_pos = np.maximum(lam_sem, 1e-3)
                        true_jump_sem = (
                            (d_init_sem > 1.35 * lam_pos)
                            | (
                                np.isfinite(work_filtered)
                                & (work_filtered > lam_sem + np.maximum(0.35 * lam_pos, 3.5 * inlier_thr_work))
                            )
                        )
                        portal_recess_mask &= true_jump_sem
                    obj_mask = disambig_sem.foreground_fixture
                    if wall_plane_sem is trusted:
                        sem_alcove_mask = (
                            disambig_sem.alcove_mask
                            if (disambig_sem.coplanar_wall_mask is None or np.any(disambig_sem.coplanar_wall_mask))
                            else np.zeros((h, w), dtype=bool)
                        )
                    if pose_c2w is not None and np.any(clean_mask):
                        with self._get_cache_lock():
                            self._last_semantic_kf = {
                                "pose_c2w": np.asarray(pose_c2w, dtype=np.float64).copy(),
                                "shape": (h, w),
                                "z_med": float(z_med_work),
                                "mirror_glass_mask": mirror_glass_mask.copy(),
                                "portal_recess_mask": portal_recess_mask.copy(),
                                "obj_mask": obj_mask.copy(),
                                "alcove_mask": sem_alcove_mask.copy() if sem_alcove_mask is not None else None,
                            }
            except Exception:
                logger.debug("Semantic perception mask computation skipped", exc_info=True)
        if disambig_sem is None and disambig_pre is not None:
            if mirror_glass_mask is None:
                mirror_glass_mask = disambig_pre.mirror_glass_mask.copy()
            elif np.any(disambig_pre.mirror_glass_mask):
                mirror_glass_mask = mirror_glass_mask | disambig_pre.mirror_glass_mask
            if portal_recess_mask is None:
                portal_recess_mask = disambig_pre.true_open_doorway.copy()
            elif np.any(disambig_pre.true_open_doorway):
                portal_recess_mask = portal_recess_mask | disambig_pre.true_open_doorway
            if secondary is not None:
                sec_consistent_pre = np.zeros((h, w), dtype=bool)
                if intrinsics is not None:
                    z_sec_pre = analytical_z_plane(secondary["n"], secondary["D"], intrinsics, h, w)
                    sec_consistent_pre |= (
                        np.isfinite(z_sec_pre)
                        & np.isfinite(work_filtered)
                        & (work_filtered > 0.0)
                        & (np.abs(work_filtered - z_sec_pre) <= 2.5 * inlier_thr_work)
                    )
                    if session is not None and not is_fallback_rel:
                        sec_consistent_pre |= (
                            np.isfinite(z_sec_pre)
                            & np.isfinite(rel_depth)
                            & (rel_depth > 0.0)
                            & (np.abs(rel_depth - z_sec_pre) <= 2.5 * inlier_thr_work)
                        )
                if secondary_uv is not None and len(secondary_uv) >= 3:
                    sec_h_u8 = _get_sec_hull_u8()
                    if sec_h_u8 is not None:
                        sec_consistent_pre |= sec_h_u8 > 0
                if mirror_glass_mask is not None and np.any(sec_consistent_pre):
                    mirror_glass_mask = mirror_glass_mask & (~sec_consistent_pre)
                if portal_recess_mask is not None and np.any(sec_consistent_pre):
                    portal_recess_mask = portal_recess_mask & (~sec_consistent_pre)

        has_specular_anomaly = False
        if mirror_glass_mask is not None and np.any(mirror_glass_mask):
            if has_populated_status and np.any(np.isin(sparse_status[mirror_glass_mask], [6, 9])):
                has_specular_anomaly = True
            else:
                valid_wf = (
                    np.isfinite(work_filtered)
                    & (work_filtered >= z_min_dyn)
                    & (work_filtered <= z_max_dyn)
                )
                mg_wf = work_filtered[mirror_glass_mask & valid_wf]
                if mg_wf.size >= 4 and float(np.median(mg_wf)) >= 1.85 * max(z_med_work, 1e-4):
                    surr_wf = work_filtered[valid_wf & (~mirror_glass_mask)]
                    if surr_wf.size >= 4:
                        surr_med = float(np.median(surr_wf))
                        surr_mad = float(1.4826 * np.median(np.abs(surr_wf - surr_med)))
                        if surr_mad <= 0.04 * max(surr_med, 1e-4):
                            has_specular_anomaly = True

        dense_metric = self.align_scale_shift(
            rel_depth,
            work,
            clean_mask,
            sparse_status=sparse_status,
            g_cam=g_cam,
            K=intrinsics,
            is_metric_prior=(session is not None and not is_fallback_rel),
            has_specular_anomaly=has_specular_anomaly,
            pose_c2w=pose_c2w,
            rgb=rgb,
            mirror_glass_mask=mirror_glass_mask,
            portal_recess_mask=portal_recess_mask,
            obj_mask=obj_mask,
        )
        unanchored_fallback = self._get_unanchored_fallback()
        if apply_bilateral_scale_field and not fusion_off:
            dense_metric = self._apply_bilateral_dtof_scale_field(
                dense_metric,
                rel_depth,
                work,
                clean_mask,
                sparse_status=sparse_status,
                mirror_glass_mask=mirror_glass_mask,
                portal_recess_mask=portal_recess_mask,
                obj_mask=obj_mask,
            )
        metric_depth = dense_metric.copy()
        combined_hull = None
        z_prim = None
        z_sec = None
        if apply_planar_inpaint and trusted is not None and session is not None and not is_fallback_rel:
            try:
                plane = np.array([*trusted["n"], trusted["D"]], dtype=np.float64)
                hull_mask = None
                z_prim = analytical_z_plane(trusted["n"], trusted["D"], intrinsics, h, w)
                if secondary is not None and secondary_uv is not None and uv is not None:
                    z_sec = analytical_z_plane(secondary["n"], secondary["D"], intrinsics, h, w)
                    prim_hull = _get_prim_hull_u8()
                    sec_hull = _get_sec_hull_u8()
                    hull_mask = (prim_hull > 0) & (sec_hull == 0)
                    both_fin = np.isfinite(z_prim) & np.isfinite(z_sec)
                    hull_mask[both_fin & (z_sec < z_prim - inlier_thr_work)] = False
                elif uv is not None:
                    hull_mask = _get_prim_hull_u8() > 0
                try:
                    dense_metric, inpainted = inpaint_planar_depth(
                        dense_metric,
                        metric_depth,
                        plane,
                        intrinsics,
                        inlier_hull_mask=hull_mask,
                        sparse_tof=work,
                        sparse_status=sparse_status,
                        g_cam=g_cam,
                        precomputed_alcove_mask=sem_alcove_mask,
                        precomputed_zmap=z_prim,
                    )
                except TypeError:
                    dense_metric, inpainted = inpaint_planar_depth(
                        dense_metric,
                        metric_depth,
                        plane,
                        intrinsics,
                        inlier_hull_mask=hull_mask,
                    )
                prim_support = None
                if uv is not None:
                    prim_support = hull_mask if hull_mask is not None else (_get_prim_hull_u8() > 0)
                    combined_hull = prim_support.copy()
                if sparse_status is not None and prim_support is not None:
                    try:
                        dense_metric, mirror_flat = flatten_mirror_cavity_depth(
                            dense_metric,
                            sparse_status,
                            plane,
                            intrinsics,
                            inlier_hull_mask=prim_support,
                            precomputed_zmap=z_prim,
                        )
                    except TypeError:
                        dense_metric, mirror_flat = flatten_mirror_cavity_depth(
                            dense_metric, sparse_status, plane, intrinsics, inlier_hull_mask=prim_support
                        )
                    inpainted += int(mirror_flat)
                    mg_post = mirror_glass_mask
                    if mg_post is None and np.any(np.isin(sparse_status[prim_support], [6, 9])):
                        disambig_post = disambiguate_recessed_regions_4way(
                            dense_metric, work_filtered, sparse_status, intrinsics, g_cam=g_cam, wall_plane=trusted
                        )
                        mg_post = disambig_post.mirror_glass_mask
                    cand_m = (prim_support & mg_post) if mg_post is not None else None
                    if cand_m is not None and np.any(cand_m) and (
                        np.any(np.isin(sparse_status[cand_m], [6, 9])) or has_specular_anomaly
                    ):
                        mirror_res = estimate_gravity_locked_mirror_plane(
                            dense_metric,
                            work_filtered,
                            sparse_status,
                            intrinsics,
                            g_cam=g_cam,
                            perp_plane=secondary,
                            mirror_mask=cand_m,
                        )
                        if mirror_res.detected:
                            dense_metric = mirror_res.flattened_depth
                if secondary is not None and secondary_uv is not None:
                    sec_plane = np.array([*secondary["n"], secondary["D"]], dtype=np.float64)
                    if z_sec is None:
                        z_sec = analytical_z_plane(secondary["n"], secondary["D"], intrinsics, h, w)
                    sec_hull_full = (_get_sec_hull_u8() > 0).copy()
                    if uv is not None:
                        prim_core = _get_prim_hull_u8() > 0
                        sec_hull_full = sec_hull_full & (~prim_core)
                    both_fin = np.isfinite(z_prim) & np.isfinite(z_sec)
                    sec_hull_full[both_fin & (z_prim < z_sec - inlier_thr_work)] = False
                    if combined_hull is not None:
                        combined_hull = combined_hull | sec_hull_full
                    else:
                        combined_hull = sec_hull_full.copy()
                    try:
                        dense_metric, inpainted_sec = inpaint_planar_depth(
                            dense_metric,
                            metric_depth,
                            sec_plane,
                            intrinsics,
                            inlier_hull_mask=sec_hull_full,
                            sparse_tof=work,
                            sparse_status=sparse_status,
                            g_cam=g_cam,
                            precomputed_zmap=z_sec,
                        )
                    except TypeError:
                        dense_metric, inpainted_sec = inpaint_planar_depth(
                            dense_metric,
                            metric_depth,
                            sec_plane,
                            intrinsics,
                            inlier_hull_mask=sec_hull_full,
                        )
                    inpainted += int(inpainted_sec)
                    if sparse_status is not None:
                        try:
                            dense_metric, mirror_sec = flatten_mirror_cavity_depth(
                                dense_metric,
                                sparse_status,
                                sec_plane,
                                intrinsics,
                                inlier_hull_mask=sec_hull_full,
                                precomputed_zmap=z_sec,
                            )
                        except TypeError:
                            dense_metric, mirror_sec = flatten_mirror_cavity_depth(
                                dense_metric, sparse_status, sec_plane, intrinsics, inlier_hull_mask=sec_hull_full
                            )
                        inpainted += int(mirror_sec)
            except Exception:
                logger.warning("planar inpaint failed; keeping aligned depth", exc_info=True)
                inpainted = 0
        if apply_planar_inpaint and session is not None and not is_fallback_rel and not fusion_off:
            if portal_recess_mask is not None and np.any(portal_recess_mask):
                has_deep_tof_portal = bool(
                    np.any(
                        portal_recess_mask
                        & np.isfinite(work)
                        & (work > 1.35 * max(z_med_work, 1e-4))
                    )
                )
                p_cols = np.any(portal_recess_mask, axis=0)
                first_p_row = int(np.min(np.where(portal_recess_mask)[0]))
                p_dm_vals = dense_metric[portal_recess_mask & (dense_metric > 0.0)]
                p_dm_med = float(np.median(p_dm_vals)) if p_dm_vals.size > 0 else 0.0
                has_lintel_above_portal = bool(
                    first_p_row > 0
                    and p_dm_med > 1e-4
                    and np.any(
                        (dense_metric[:first_p_row, p_cols] > 0.0)
                        & (dense_metric[:first_p_row, p_cols] < 0.78 * p_dm_med)
                    )
                )
                if has_deep_tof_portal or has_lintel_above_portal:
                    h_d, w_d = dense_metric.shape
                    s5_near_support = np.zeros((h_d, w_d), dtype=bool)
                    if np.any(clean_mask):
                        s5_sup = (
                            np.asarray(clean_mask, dtype=bool)
                            & (~portal_recess_mask)
                            & np.isfinite(work)
                            & (work >= z_min_dyn)
                            & (work <= z_max_dyn)
                            & np.isfinite(dense_metric)
                            & (dense_metric > 0.0)
                            & (np.abs(dense_metric - work) <= np.maximum(0.08 * work, 0.04 * z_med_work))
                        )
                        if has_populated_status and sparse_status is not None:
                            s5_sup &= sparse_status == 5
                        if np.any(s5_sup):
                            rad_s5 = max(2, int(round(0.025 * max(h_d, w_d))))
                            s5_near_support = _fast_disk_dilate(s5_sup.astype(np.uint8), rad_s5) > 0
                    portal_gate = portal_recess_mask & (~s5_near_support)
                    if combined_hull is not None:
                        portal_gate &= ~(np.asarray(combined_hull) > 0)
                    dense_metric[portal_gate] = 0.0
            dense_metric = _mask_unconstrained_border_and_grazing_depth(
                dense_metric, work, intrinsics, combined_hull
            )
        self.last_fusion_info = {
            "trusted_plane": trusted is not None,
            "reason": reason,
            "n": None if trusted is None else [float(x) for x in trusted["n"]],
            "D": None if trusted is None else float(trusted["D"]),
            "inliers": 0 if trusted is None else int(len(trusted["inlier_index"])),
            "median_z": None if trusted is None else float(trusted["median_z"]),
            "secondary_plane": secondary is not None,
            "secondary_n": None if secondary is None else [float(x) for x in secondary["n"]],
            "secondary_D": None if secondary is None else float(secondary["D"]),
            "secondary_inliers": 0 if secondary is None else int(len(secondary["inlier_index"])),
            "pre_gate_dropped": int(dropped),
            "inpainted_pixels": int(inpainted),
            "z_max_ghost": z_max_ghost,
            "semantic_cache_hit": bool(semantic_cache_hit),
            "unanchored_seed_fallback": bool(unanchored_fallback),
            "mirror_glass_mask": mirror_glass_mask.copy() if mirror_glass_mask is not None else None,
            "portal_recess_mask": portal_recess_mask.copy() if portal_recess_mask is not None else None,
            "obj_mask": obj_mask.copy() if obj_mask is not None else None,
        }
        return dense_metric

    def complete_session_depths(
        self,
        keyframes: list[dict],
        intrinsics: np.ndarray,
        *,
        g_world: np.ndarray | None = None,
        session_R_dc: np.ndarray | None = None,
        z_max_ghost: float | None = None,
        progress_callback=None,
        color_order: Literal["RGB", "BGR"] = "RGB",
    ) -> list[np.ndarray]:
        """Process all session keyframes with cached relative depth inference and fast metric alignment."""
        results = []
        for idx, kf in enumerate(keyframes):
            if progress_callback:
                progress_callback(idx, len(keyframes))
            rgb = kf.get("rgb")
            sparse_tof = kf.get("sparse_tof")
            if rgb is None or sparse_tof is None:
                continue
            sparse_status = kf.get("sparse_status")
            g_cam = kf.get("g_cam")
            pose_c2w = kf.get("pose_c2w") if kf.get("pose_c2w") is not None else kf.get("pose")
            rgb_path = kf.get("image_path") or kf.get("rgb_path") or kf.get("filename")
            try:
                dense = self.run_depthor_plus(
                    rgb,
                    sparse_tof,
                    intrinsics,
                    g_cam=g_cam,
                    z_max_ghost=z_max_ghost,
                    sparse_status=sparse_status,
                    rgb_path=rgb_path,
                    color_order=color_order,
                    pose_c2w=pose_c2w,
                )
            except TypeError:
                dense = self.run_depthor_plus(
                    rgb,
                    sparse_tof,
                    intrinsics,
                    g_cam=g_cam,
                    z_max_ghost=z_max_ghost,
                )
            results.append(dense)
        return results


_apply_bilateral_dtof_scale_field = DepthCompletionService._apply_bilateral_dtof_scale_field




