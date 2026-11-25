"""Pure stateless 3D Ray-Carving MDL/BIC layout & exact L-shape step math (Pillar 3)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from shapely.geometry import (
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)

from app.services.occupancy_layout import _is_partition_endcap_edge


def _sorted_axis_lookup(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (sorted_values, permutation_indices) for O(log N) 1D band queries."""
    perm = np.argsort(vals)
    return np.ascontiguousarray(vals[perm]), perm


def _cov_2x2_minor_normal(win_uv: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return (eval_min, eval_max, minor_eigenvector) of 2x2 sample covariance."""
    n_w = len(win_uv)
    x = win_uv[:, 0]
    y = win_uv[:, 1]
    ux = x - float(x.mean())
    vy = y - float(y.mean())
    inv = 1.0 / float(n_w - 1)
    a = float(np.dot(ux, ux)) * inv
    c = float(np.dot(vy, vy)) * inv
    b = float(np.dot(ux, vy)) * inv
    tr = a + c
    diff = a - c
    disc = math.hypot(diff, 2.0 * b)
    eval0 = 0.5 * (tr - disc)
    eval1 = 0.5 * (tr + disc)
    if disc <= 1e-15:
        vec = np.array([1.0, 0.0], dtype=float)
    elif a >= c:
        vec = np.array([-b, a - eval0], dtype=float)
    else:
        vec = np.array([c - eval0, -b], dtype=float)
    return eval0, eval1, vec


def _smooth_cos_ramp(x: np.ndarray | float, x0: float, x1: float) -> np.ndarray | float:
    """Smooth C^1 cosine transition from 0.0 at x <= x0 to 1.0 at x >= x1."""
    span = float(x1) - float(x0)
    if abs(span) <= 1e-12:
        if np.ndim(x) == 0:
            return 1.0 if float(x) >= float(x0) else 0.0
        return (np.asarray(x, dtype=np.float64) >= float(x0)).astype(np.float64)
    u = np.clip((np.asarray(x, dtype=np.float64) - float(x0)) / span, 0.0, 1.0)
    val = 0.5 * (1.0 - np.cos(np.pi * u))
    return float(val) if np.ndim(x) == 0 else val


def _signed_shoelace(ring_xy: np.ndarray) -> float:
    x = ring_xy[:, 0]
    y = ring_xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _proj_dilution(dp_val: float, sigma_p: float) -> float:
    """Euclidean PoU projection factor compensating horizontal support dilution across a tilted ramp."""
    w_slab = max(3.0 * float(sigma_p), 1e-12)
    return float(w_slab / np.hypot(w_slab, 0.35 * max(0.0, float(dp_val))))


def _irls_huber_1d_lidar(
    vals: np.ndarray,
    init_loc: float,
    delta: float = 0.015,
    max_iter: int = 50,
    weights: np.ndarray | None = None,
) -> float:
    """Estimate continuous 1D wall mode location using IRLS with a Huber loss."""
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return float(init_loc)
    if len(v) == 1:
        return float(v[0])
    if weights is not None:
        w_prior = np.maximum(np.asarray(weights, dtype=float), 0.0)
        if len(w_prior) != len(v) or float(np.sum(w_prior)) <= 1e-12:
            w_prior = np.ones(len(v), dtype=float)
    else:
        w_prior = np.ones(len(v), dtype=float)
    mu = float(init_loc)
    tol_conv = 1e-10 * max(float(delta), 1e-12)
    for _ in range(max_iter):
        r = np.abs(v - mu)
        w = w_prior * np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            break
        mu_new = float(np.sum(w * v) / w_sum)
        if abs(mu_new - mu) <= tol_conv:
            mu = mu_new
            break
        mu = mu_new
    return float(mu)


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute a replication- and scale-invariant weighted 1D quantile in [0, 1]."""
    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    q_clamped = float(np.clip(q, 0.0, 1.0))
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        return float(np.quantile(v, q_clamped)) if v.size > 0 else 0.0
    v = v[valid]
    w = w[valid]
    if len(v) == 1:
        return float(v[0])
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cum_w = np.cumsum(w_s)
    tot_w = float(cum_w[-1])
    if tot_w <= 0.0:
        return float(np.quantile(v_s, q_clamped))
    target_w = q_clamped * tot_w
    tol = 1e-9 * tot_w
    idx = int(np.searchsorted(cum_w, target_w - tol, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    if idx < len(v_s) - 1 and abs(float(cum_w[idx]) - target_w) <= tol:
        return float(0.5 * (v_s[idx] + v_s[idx + 1]))
    return float(v_s[idx])


def _weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute a replication- and scale-invariant weighted 1D median."""
    return _weighted_quantile_1d(values, weights, 0.5)


def _pou_cell_weights_3d(
    pts: np.ndarray,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    cell_xy: float,
    n_z_bins: int = 10,
) -> tuple[np.ndarray, float]:
    """Compute Partition-of-Unity 2D/3D cell weights so occupancy sums are invariant to point replication."""
    arr = np.asarray(pts, dtype=float)
    n_pts = len(arr)
    if n_pts == 0 or arr.ndim != 2 or arr.shape[1] < 2:
        return np.zeros(n_pts, dtype=float), 0.0
    gx0, gx1 = float(x_bounds[0]), float(x_bounds[1])
    gy0, gy1 = float(y_bounds[0]), float(y_bounds[1])
    span_gx = max(gx1 - gx0, 1e-6)
    span_gy = max(gy1 - gy0, 1e-6)
    c_xy = max(float(cell_xy), 1e-6)
    n_bx = max(8, int(round(span_gx / c_xy)))
    n_by = max(8, int(round(span_gy / c_xy)))
    dx_c = span_gx / float(n_bx)
    dy_c = span_gy / float(n_by)
    bx = np.clip(np.floor((arr[:, 0] - gx0) / max(dx_c, 1e-9)).astype(np.int64), 0, n_bx - 1)
    by = np.clip(np.floor((arr[:, 1] - gy0) / max(dy_c, 1e-9)).astype(np.int64), 0, n_by - 1)
    if arr.shape[1] >= 3 and n_pts > 1:
        z_lo = float(np.percentile(arr[:, 2], 1.0))
        z_hi = float(np.percentile(arr[:, 2], 99.0))
        z_sp = max(z_hi - z_lo, 1e-4)
        n_bz = max(1, int(n_z_bins))
        dz_c = z_sp / float(n_bz)
        bz = np.clip(np.floor((arr[:, 2] - z_lo) / max(dz_c, 1e-9)).astype(np.int64), 0, n_bz - 1)
    else:
        n_bz = 1
        bz = np.zeros(n_pts, dtype=np.int64)
    bidx = (bx * n_by + by) * n_bz + bz
    _, inv, counts = np.unique(bidx, return_inverse=True, return_counts=True)
    w = 1.0 / np.maximum(counts[inv].astype(float), 1.0)
    return w, float(len(counts))


def _eval_continuous_kde_1d(
    vals: np.ndarray,
    grid: np.ndarray,
    bandwidth: float = 0.005,
    window_scale: float = 0.05,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a continuous 1D mollified Parzen window KDE on `grid`, preserving physical support counts."""
    v = np.asarray(vals, dtype=float)
    g = np.asarray(grid, dtype=float)
    if len(v) == 0 or len(g) == 0:
        return np.zeros(len(g), dtype=float)
    origin = float(g[0])
    v_rel = v - origin
    g_rel = g - origin
    step_f = max(1e-6, 0.12 * float(bandwidth))
    pad = window_scale + 4.0 * bandwidth
    lo_f = -pad
    hi_f = float(g_rel[-1]) + pad
    n_f = max(16, int(np.ceil((hi_f - lo_f) / step_f)))
    edges_f = np.linspace(lo_f, hi_f, n_f + 1)
    ctrs_f = 0.5 * (edges_f[:-1] + edges_f[1:])
    w_arr = None
    if weights is not None:
        w_cand = np.asarray(weights, dtype=float)
        if len(w_cand) == len(v_rel):
            w_arr = w_cand
    cnts_f, _ = np.histogram(v_rel, bins=edges_f, weights=w_arr)
    n_box = max(1, int(round(window_scale / step_f)))
    kern_box = np.ones(n_box, dtype=float)
    r_k = max(2, int(np.ceil(3.5 * bandwidth / step_f)))
    kx = np.arange(-r_k, r_k + 1, dtype=float) * step_f
    kern_g = np.exp(-0.5 * (kx / max(bandwidth, 1e-6)) ** 2)
    kern_g /= np.maximum(np.sum(kern_g), 1e-9)
    kern = np.convolve(kern_box, kern_g, mode="full")
    kde_f = np.convolve(cnts_f.astype(float), kern, mode="same")
    return np.interp(g_rel, ctrs_f, kde_f)


RAY_SEM_UNKNOWN = 0
RAY_SEM_MIRROR_GLASS = 1
RAY_SEM_OPEN_PORTAL = 2
RAY_SEM_OBJECT = 3


@dataclass
class OrientedRayBundle:
    origins_3d: np.ndarray
    hits_3d: np.ndarray
    statuses: np.ndarray
    inc_cos: np.ndarray | None = None
    semantic_class: np.ndarray | None = None

    def transformed_3d(self, R_3x3: np.ndarray, t_3: np.ndarray | None = None) -> "OrientedRayBundle":
        R = np.asarray(R_3x3, dtype=np.float64)
        orig = np.asarray(self.origins_3d, dtype=np.float64) @ R.T
        hits = np.asarray(self.hits_3d, dtype=np.float64) @ R.T
        if t_3 is not None:
            t = np.asarray(t_3, dtype=np.float64).reshape(1, 3)
            orig = orig + t
            hits = hits + t
        return OrientedRayBundle(
            origins_3d=orig,
            hits_3d=hits,
            statuses=self.statuses.copy(),
            inc_cos=None if self.inc_cos is None else self.inc_cos.copy(),
            semantic_class=None if self.semantic_class is None else self.semantic_class.copy(),
        )

    def rotated_xy(self, R_2x2: np.ndarray, t_xy: np.ndarray | None = None) -> "OrientedRayBundle":
        R3 = np.eye(3, dtype=np.float64)
        R3[:2, :2] = np.asarray(R_2x2, dtype=np.float64)
        t3 = None if t_xy is None else np.array([float(t_xy[0]), float(t_xy[1]), 0.0], dtype=np.float64)
        return self.transformed_3d(R3, t3)

    def subsample(self, max_rays: int = 16000) -> "OrientedRayBundle":
        """Deterministically subsample rays (stratified across ray sequence) to at most `max_rays`."""
        n = len(self.origins_3d)
        if n <= max_rays or max_rays <= 0:
            return self
        idx = np.linspace(0, n - 1, int(max_rays), dtype=np.int64)
        return OrientedRayBundle(
            origins_3d=np.asarray(self.origins_3d, dtype=np.float64)[idx].copy(),
            hits_3d=np.asarray(self.hits_3d, dtype=np.float64)[idx].copy(),
            statuses=np.asarray(self.statuses)[idx].copy(),
            inc_cos=None if self.inc_cos is None else np.asarray(self.inc_cos, dtype=np.float64)[idx].copy(),
            semantic_class=None if self.semantic_class is None else np.asarray(self.semantic_class)[idx].copy(),
        )


def smooth_rational_carve_penalty(
    u: np.ndarray,
    *,
    u_noise: float = 1.5,
    u_mp: float = 5.0,
    u_cap: float = 3.5,
) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    delta = np.maximum(u_arr - float(u_noise), 0.0)
    denom_scale = max(float(u_mp) - float(u_noise), 1e-6)
    d2 = delta * delta
    return np.where(u_arr > float(u_noise), float(u_cap) * d2 / (d2 + denom_scale * denom_scale), 0.0)


def compute_scale_invariant_polygon_mdl_bic(
    pts_3d: np.ndarray,
    poly_xy: np.ndarray,
    *,
    height_m: float | None = None,
    free_space_violation_ratio: float | None = None,
    sigma_wall: float | None = None,
    box_limits: tuple[float, float, float, float] | None = None,
    ray_bundle: OrientedRayBundle | None = None,
    trajectory_xy: np.ndarray | None = None,
    z_split: float | None = None,
    wb_3d: np.ndarray | None = None,
    return_details: bool = False,
    _precomp: dict | None = None,
) -> float | tuple[float, dict]:
    """Evaluate the 4-term dimensionless scale-invariant MDL/BIC objective J_MDL(M_m) (Spec §4.2.4).

    All 2D coordinates (x, y) and polygon vertices are mapped into the canonical
    axis-decoupled dimensionless unit square (u, v) = ((x - px0) / L_x, (y - py0) / L_y),
    and vertical coordinates z into dimensionless height z_u = (z - z_floor) / H_eff,
    making J_MDL(M_m) strictly invariant (Delta J_MDL < 1e-6) under any isotropic or
    anisotropic diagonal scaling S = diag(s_x, s_y, s_z).
    """
    if poly_xy is None:
        return (1e9, {"valid": False, "accept_m6": False, "reason": "none_poly", "mdl_gain": -1e9}) if return_details else 1e9
    poly = np.asarray(poly_xy, dtype=float)
    if poly.ndim != 2 or poly.shape[1] < 2 or len(poly) < 4 or len(poly) % 2 != 0:
        return (1e9, {"valid": False, "accept_m6": False, "reason": "invalid_vertex_count", "mdl_gain": -1e9}) if return_details else 1e9
    poly = poly[:, :2].copy()
    if not np.all(np.isfinite(poly)):
        return (1e9, {"valid": False, "accept_m6": False, "reason": "nonfinite_poly", "mdl_gain": -1e9}) if return_details else 1e9
    if _signed_shoelace(poly) < 0.0:
        poly = poly[::-1].copy()

    base_key = (
        id(pts_3d) if pts_3d is not None else 0,
        len(pts_3d) if pts_3d is not None else 0,
        id(wb_3d) if wb_3d is not None else 0,
        len(wb_3d) if wb_3d is not None else 0,
        round(float(height_m), 9) if (height_m is not None and np.isfinite(height_m)) else None,
        round(float(z_split), 9) if (z_split is not None and np.isfinite(z_split)) else None,
    )
    base_cache = _precomp.setdefault("bases", {}).get(base_key) if _precomp is not None else None
    if base_cache is None:
        pts_arr = np.asarray(pts_3d, dtype=float) if pts_3d is not None else np.empty((0, 3), dtype=float)
        if (pts_arr.ndim != 2 or pts_arr.shape[1] < 2 or len(pts_arr) < 10) and wb_3d is not None:
            pts_arr = np.asarray(wb_3d, dtype=float)
        if pts_arr.ndim != 2 or pts_arr.shape[1] < 2 or len(pts_arr) < 10:
            return (1e9, {"valid": False, "accept_m6": False, "reason": "insufficient_points", "mdl_gain": -1e9}) if return_details else 1e9
        fin_mask = np.all(np.isfinite(pts_arr[:, : min(3, pts_arr.shape[1])]), axis=1)
        pts_arr = pts_arr[fin_mask]
        if len(pts_arr) < 10:
            return (1e9, {"valid": False, "accept_m6": False, "reason": "insufficient_finite_points", "mdl_gain": -1e9}) if return_details else 1e9

        has_3d = pts_arr.shape[1] >= 3
        z_floor = 0.0
        z_p99 = 1.0
        z_cloud_span = 1.0
        H_eff = max(float(height_m) if (height_m is not None and np.isfinite(height_m) and float(height_m) > 0.0) else 1.0, 1e-6)
        z_span_ref = H_eff
        pts_w_fin = np.asarray(wb_3d, dtype=float) if (wb_3d is not None and np.asarray(wb_3d).ndim == 2 and len(wb_3d) >= 20) else pts_arr
        if pts_w_fin.ndim == 2 and pts_w_fin.shape[1] >= 2:
            pts_w_fin = pts_w_fin[np.all(np.isfinite(pts_w_fin[:, : min(3, pts_w_fin.shape[1])]), axis=1)]
        if len(pts_w_fin) < 10:
            pts_w_fin = pts_arr

        z_split_cut = 0.0
        if has_3d:
            z_all = pts_arr[:, 2]
            z_floor = float(np.percentile(z_all, 1.0))
            z_p99 = float(np.percentile(z_all, 99.0))
            z_cloud_span = max(z_p99 - z_floor, 1e-6)
            if height_m is not None and np.isfinite(height_m) and float(height_m) > 0.0:
                H_eff = max(float(height_m) - max(0.0, z_floor), z_cloud_span, 1e-6)
            else:
                H_eff = z_cloud_span
            non_fc = z_all[(z_all >= z_floor + 0.04 * z_cloud_span) & (z_all <= z_p99 - 0.02 * z_cloud_span)]
            if len(non_fc) >= 20:
                z_span_ref = max(float(np.percentile(non_fc, 95.0) - np.percentile(non_fc, 5.0)), 0.70 * float(np.max(non_fc) - np.min(non_fc)), 1e-6)
            else:
                z_span_ref = max(float(np.percentile(z_all, 95.0) - np.percentile(z_all, 5.0)), 0.75 * z_cloud_span, 1e-6)
            z_split_cut = (
                float(z_split)
                if (z_split is not None and np.isfinite(z_split) and z_floor < float(z_split) < z_floor + 0.80 * z_cloud_span)
                else (z_floor + 0.48 * z_cloud_span)
            )
        base_cache = {
            "_pts_ref": pts_3d,
            "_wb_ref": wb_3d,
            "pts_arr": pts_arr,
            "has_3d": has_3d,
            "z_floor": z_floor,
            "z_p99": z_p99,
            "z_cloud_span": z_cloud_span,
            "H_eff": H_eff,
            "z_span_ref": z_span_ref,
            "pts_w_fin": pts_w_fin,
            "z_split_cut": z_split_cut,
            "boxes": {},
        }
        if _precomp is not None:
            _precomp.setdefault("bases", {})[base_key] = base_cache
            _precomp["base"] = base_cache
    else:
        pts_arr = base_cache["pts_arr"]
        has_3d = base_cache["has_3d"]
        z_floor = base_cache["z_floor"]
        z_p99 = base_cache["z_p99"]
        z_cloud_span = base_cache["z_cloud_span"]
        H_eff = base_cache["H_eff"]
        z_span_ref = base_cache["z_span_ref"]
        pts_w_fin = base_cache["pts_w_fin"]
        z_split_cut = base_cache["z_split_cut"]

    px0, px1 = float(poly[:, 0].min()), float(poly[:, 0].max())
    py0, py1 = float(poly[:, 1].min()), float(poly[:, 1].max())
    if box_limits is not None and len(box_limits) == 4:
        bx0, bx1, by0, by1 = [float(v) for v in box_limits]
        px0, px1 = min(px0, bx0), max(px1, bx1)
        py0, py1 = min(py0, by0), max(py1, by1)
    L_x = max(px1 - px0, 1e-6)
    L_y = max(py1 - py0, 1e-6)
    P_4 = max(2.0 * (L_x + L_y), 1e-6)

    has_upper_filter = has_3d and (z_cloud_span > 1e-4)

    # Canonical dimensionless coordinates (u, v) in [0, 1]^2
    poly_u = np.column_stack([(poly[:, 0] - px0) / L_x, (poly[:, 1] - py0) / L_y])
    if _signed_shoelace(poly_u) < 0.0:
        poly_u = poly_u[::-1].copy()
        poly = poly[::-1].copy()
    P_4_u = 4.0

    box_key = (round(px0, 12), round(px1, 12), round(py0, 12), round(py1, 12), has_upper_filter, wb_3d is None)
    box_cache = base_cache["boxes"].get(box_key) if _precomp is not None else None
    rect_edges = [
        (np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.0, np.array([0.0, 1.0])),
        (np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1.0, np.array([-1.0, 0.0])),
        (np.array([1.0, 1.0]), np.array([-1.0, 0.0]), 1.0, np.array([0.0, -1.0])),
        (np.array([0.0, 1.0]), np.array([0.0, -1.0]), 1.0, np.array([1.0, 0.0])),
    ]
    if box_cache is None:
        pts_w = pts_w_fin
        if has_upper_filter and pts_w.shape[1] >= 3:
            m_w_struct = (pts_w[:, 2] >= z_split_cut) & (pts_w[:, 2] <= z_p99 - 0.015 * z_cloud_span if wb_3d is None else np.ones(len(pts_w), dtype=bool))
            if int(np.count_nonzero(m_w_struct)) >= 40:
                pts_w = pts_w[m_w_struct]

        xy_u = np.column_stack([(pts_w[:, 0] - px0) / L_x, (pts_w[:, 1] - py0) / L_y])

        # Partition-of-Unity 2D/3D cell normalization (axis-decoupled 25x25x10 grid in [0, 1]^3)
        n_bx, n_by, n_bz = 25, 25, (10 if has_3d else 1)
        ix = np.clip((xy_u[:, 0] * float(n_bx)).astype(np.int32), 0, n_bx - 1)
        iy = np.clip((xy_u[:, 1] * float(n_by)).astype(np.int32), 0, n_by - 1)
        if has_3d:
            iz = np.clip((((pts_w[:, 2] - z_floor) / max(H_eff, 1e-9)) * float(n_bz)).astype(np.int32), 0, n_bz - 1)
        else:
            iz = np.zeros(len(pts_w), dtype=np.int32)
        cell_idx = (ix * n_by + iy) * n_bz + iz
        cell_counts = np.bincount(cell_idx, minlength=n_bx * n_by * n_bz)
        w_tilde = 1.0 / np.maximum(cell_counts[cell_idx].astype(float), 1.0)
        w_sum = max(float(np.sum(w_tilde)), 1e-12)

        # Distance to outer 4-wall unit square dM_4 for consistent wall noise & N_eff
        u_col = xy_u[:, 0]
        v_col = xy_u[:, 1]
        du0 = np.maximum(0.0, np.maximum(-u_col, u_col - 1.0))
        dv0 = np.maximum(0.0, np.maximum(-v_col, v_col - 1.0))
        d2_b = np.minimum(du0 * du0 + v_col * v_col, du0 * du0 + (v_col - 1.0) ** 2)
        d2_lr = np.minimum(u_col * u_col + dv0 * dv0, (u_col - 1.0) ** 2 + dv0 * dv0)
        dist_rect_sq = np.maximum(np.minimum(d2_b, d2_lr), 0.0)
        dist_rect = np.sqrt(dist_rect_sq)

        m_upper_band = (pts_w[:, 2] >= z_split_cut) if (has_upper_filter and pts_w.shape[1] >= 3 and int(np.count_nonzero(pts_w[:, 2] >= z_split_cut)) >= 30) else np.ones(len(pts_w), dtype=bool)
        xy_up_all = xy_u[m_upper_band]
        xy_arr_u = np.column_stack([(pts_arr[:, 0] - px0) / L_x, (pts_arr[:, 1] - py0) / L_y])
        if has_3d:
            m_3d_z = pts_arr[:, 2] >= (z_floor + 0.03 * z_cloud_span)
            xy_arr_3d_u = xy_arr_u[m_3d_z]
            z_arr_3d = pts_arr[m_3d_z, 2]
        else:
            xy_arr_3d_u = xy_arr_u
            z_arr_3d = np.empty(0, dtype=float)
        if has_3d and z_cloud_span > 1e-4:
            m_crown = pts_w[:, 2] >= (z_floor + 0.72 * z_cloud_span)
            has_crown = int(np.count_nonzero(m_crown)) >= 25
            w_crown_sum = max(float(np.sum(w_tilde[m_crown])), 1e-12) if has_crown else 1.0
            m_deep_crown = pts_w[:, 2] >= (z_floor + 0.65 * z_cloud_span)
        else:
            m_crown = np.zeros(len(pts_w), dtype=bool)
            has_crown = False
            w_crown_sum = 1.0
            m_deep_crown = np.ones(len(pts_w), dtype=bool)

        _inl_band_sq = 0.025 * 0.025
        _m_rect_inl = dist_rect_sq <= _inl_band_sq
        _rect_inl_d2 = dist_rect_sq[_m_rect_inl]
        _rect_inl_idx = np.flatnonzero(_m_rect_inl)
        _not_rect_inl = ~_m_rect_inl
        _non_rect_inl_idx = np.flatnonzero(_not_rect_inl)

        box_cache = {
            "pts_w": pts_w,
            "xy_u": xy_u,
            "u_xy": np.ascontiguousarray(xy_u[:, 0]),
            "v_xy": np.ascontiguousarray(xy_u[:, 1]),
            "w_tilde": w_tilde,
            "w_sum": w_sum,
            "dist_rect_sq": dist_rect_sq,
            "dist_rect": dist_rect,
            "rect_inl_d2": _rect_inl_d2,
            "rect_inl_idx": _rect_inl_idx,
            "not_rect_inl": _not_rect_inl,
            "non_rect_inl_idx": _non_rect_inl_idx,
            "m_upper_band": m_upper_band,
            "xy_up_all": xy_up_all,
            "u_up": np.ascontiguousarray(xy_up_all[:, 0]),
            "v_up": np.ascontiguousarray(xy_up_all[:, 1]),
            "xy_arr_u": xy_arr_u,
            "xy_arr_3d_u": xy_arr_3d_u,
            "u_3d": np.ascontiguousarray(xy_arr_3d_u[:, 0]),
            "v_3d": np.ascontiguousarray(xy_arr_3d_u[:, 1]),
            "z_arr_3d": z_arr_3d,
            "m_crown": m_crown,
            "has_crown": has_crown,
            "w_crown_sum": w_crown_sum,
            "m_deep_crown": m_deep_crown,
            "obs_len": {},
            "edge_d2": {},
            "axis_idx": {},
            "m4_eta_void": {},
        }
        if _precomp is not None:
            base_cache["boxes"][box_key] = box_cache
    else:
        pts_w = box_cache["pts_w"]
        xy_u = box_cache["xy_u"]
        w_tilde = box_cache["w_tilde"]
        w_sum = box_cache["w_sum"]
        dist_rect_sq = box_cache["dist_rect_sq"]
        dist_rect = box_cache["dist_rect"]
        m_upper_band = box_cache["m_upper_band"]
        xy_up_all = box_cache["xy_up_all"]
        xy_arr_u = box_cache["xy_arr_u"]
        xy_arr_3d_u = box_cache["xy_arr_3d_u"]
        z_arr_3d = box_cache["z_arr_3d"]
        m_crown = box_cache["m_crown"]
        has_crown = box_cache["has_crown"]
        w_crown_sum = box_cache["w_crown_sum"]
        m_deep_crown = box_cache["m_deep_crown"]
    u_xy = box_cache["u_xy"]
    v_xy = box_cache["v_xy"]
    u_up = box_cache["u_up"]
    v_up = box_cache["v_up"]
    u_3d = box_cache["u_3d"]
    v_3d = box_cache["v_3d"]

    m = len(poly_u)
    edges_a = np.zeros((m, 2), dtype=float)
    edges_b = np.zeros((m, 2), dtype=float)
    edges_u = np.zeros((m, 2), dtype=float)
    edges_n = np.zeros((m, 2), dtype=float)
    edges_len = np.zeros(m, dtype=float)
    for k in range(m):
        a = poly_u[k]
        b = poly_u[(k + 1) % m]
        d = b - a
        Lk = float(np.hypot(d[0], d[1]))
        edges_a[k] = a
        edges_b[k] = b
        edges_len[k] = Lk
        uk = (d / Lk) if Lk > 1e-9 else np.array([1.0, 0.0], dtype=float)
        edges_u[k] = uk
        edges_n[k] = np.array([-uk[1], uk[0]], dtype=float)

    is_ortho_poly = bool(
        np.all((np.abs(edges_u[:, 0]) >= 1.0 - 1e-9) | (np.abs(edges_u[:, 1]) >= 1.0 - 1e-9))
    )
    in_01_bounds = bool(
        is_ortho_poly
        and float(np.min(poly_u[:, 0])) >= -1e-6
        and float(np.max(poly_u[:, 0])) <= 1.0 + 1e-6
        and float(np.min(poly_u[:, 1])) >= -1e-6
        and float(np.max(poly_u[:, 1])) <= 1.0 + 1e-6
    )
    is_unit_box = bool(m == 4 and in_01_bounds and abs(_signed_shoelace(poly_u) - 1.0) <= 1e-6)

    # Distance from each point in W to boundary dM_m in dimensionless (u, v) space
    if is_unit_box:
        dist_sq_min = dist_rect_sq
    else:
        edge_d2_cache = box_cache["edge_d2"]
        dist_sq_min = np.full(len(xy_u), np.inf, dtype=float)
        for k in range(m):
            ak = edges_a[k]
            bk = edges_b[k]
            edge_key = (float(ak[0]), float(ak[1]), float(bk[0]), float(bk[1]))
            d2 = edge_d2_cache.get(edge_key)
            if d2 is None:
                uk = edges_u[k]
                Lk = edges_len[k]
                if abs(uk[0]) > 0.999999:
                    u_lo = float(min(ak[0], bk[0]))
                    u_hi = float(max(ak[0], bk[0]))
                    du = np.maximum(0.0, np.maximum(u_lo - u_xy, u_xy - u_hi))
                    dv = v_xy - float(ak[1])
                    d2 = du * du + dv * dv
                elif abs(uk[1]) > 0.999999:
                    v_lo = float(min(ak[1], bk[1]))
                    v_hi = float(max(ak[1], bk[1]))
                    du = u_xy - float(ak[0])
                    dv = np.maximum(0.0, np.maximum(v_lo - v_xy, v_xy - v_hi))
                    d2 = du * du + dv * dv
                else:
                    rel = xy_u - ak[None, :]
                    t_proj = np.clip(rel @ uk, 0.0, Lk)
                    diff = rel - t_proj[:, None] * uk[None, :]
                    d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
                if _precomp is not None and len(edge_d2_cache) < 2048:
                    edge_d2_cache[edge_key] = d2
            np.minimum(dist_sq_min, d2, out=dist_sq_min)
        np.maximum(dist_sq_min, 0.0, out=dist_sq_min)

    if sigma_wall is not None and np.isfinite(sigma_wall) and float(sigma_wall) > 0.0:
        sig_wall_u = float(sigma_wall) / float(np.sqrt(L_x * L_y))
    elif is_unit_box and "sig_wall_u_rect" in box_cache:
        sig_wall_u = box_cache["sig_wall_u_rect"]
    else:
        inlier_band = 0.025
        inl_band_sq = inlier_band * inlier_band
        if is_unit_box:
            near_d2 = box_cache["rect_inl_d2"].copy()
        else:
            rect_d2 = np.minimum(dist_sq_min[box_cache["rect_inl_idx"]], box_cache["rect_inl_d2"])
            extra_d2 = dist_sq_min[(dist_sq_min <= inl_band_sq) & box_cache["not_rect_inl"]]
            near_d2 = np.concatenate([rect_d2, extra_d2]) if len(extra_d2) > 0 else rect_d2.copy()
        n_near = len(near_d2)
        if n_near >= 10:
            mid = n_near >> 1
            if n_near & 1:
                med_near = math.sqrt(float(np.partition(near_d2, mid)[mid]))
            else:
                part_near = np.partition(near_d2, (mid - 1, mid))
                med_near = 0.5 * (math.sqrt(float(part_near[mid - 1])) + math.sqrt(float(part_near[mid])))
            sig_wall_u = float(1.4826 * med_near)
        else:
            sig_wall_u = 0.002 * P_4_u
        sig_wall_u = float(np.clip(sig_wall_u, 0.0004 * P_4_u, 0.015 * P_4_u))
        if is_unit_box:
            box_cache["sig_wall_u_rect"] = sig_wall_u

    l_corr_u = max(3.5 * sig_wall_u, 0.008 * P_4_u)
    band_obs = max(3.5 * sig_wall_u, 0.03)
    obs_key = (round(band_obs, 9), round(l_corr_u, 9))
    obs_len_sum = box_cache["obs_len"].get(obs_key)
    if obs_len_sum is None:
        obs_len_sum = 0.0
        for a4, u4, L4, n4 in rect_edges:
            rel4 = xy_u - a4[None, :]
            t4 = rel4 @ u4
            d4 = np.abs(rel4 @ n4)
            m4 = (d4 <= band_obs) & (t4 >= 0.0) & (t4 <= L4)
            if np.any(m4):
                n_b4 = max(4, int(round(L4 / max(l_corr_u, 1e-6))))
                bins4 = np.linspace(0.0, L4, n_b4 + 1)
                cnt4, _ = np.histogram(t4[m4], bins=bins4)
                obs_len_sum += float(np.count_nonzero(cnt4 > 0)) * (L4 / float(n_b4))
        if obs_len_sum <= 1e-6:
            obs_len_sum = P_4_u
        box_cache["obs_len"][obs_key] = obs_len_sum
    n_eff = float(np.clip(obs_len_sum / max(l_corr_u, 1e-9), 24.0, 160.0))

    # Term 1: Geman-McClure robust data loss
    gm_den = (sig_wall_u * sig_wall_u) + dist_sq_min
    np.maximum(gm_den, 1e-18, out=gm_den)
    loss_gm = float(np.dot(w_tilde, dist_sq_min / gm_den) / w_sum)

    # Classify edges into outer E(M_4) vs reflex step edges E(M_m) \ E(M_4)
    outer_indices: list[int] = []
    step_indices: list[int] = []
    is_endcap = np.zeros(m, dtype=bool)
    for k in range(m):
        is_endcap[k] = bool(_is_partition_endcap_edge(poly, k))
        mid = 0.5 * (edges_a[k] + edges_b[k])
        uk = edges_u[k]
        if abs(uk[0]) >= abs(uk[1]):
            on_outer = min(abs(mid[1] - 0.0), abs(mid[1] - 1.0)) <= 0.035
        else:
            on_outer = min(abs(mid[0] - 0.0), abs(mid[0] - 1.0)) <= 0.035
        if on_outer and not is_endcap[k]:
            outer_indices.append(k)
        else:
            step_indices.append(k)

    # Term 2: Free-space violation ratio eta_void(M_m)
    reject_reason = "ok"
    if free_space_violation_ratio is not None and np.isfinite(free_space_violation_ratio):
        eta_void = max(0.0, float(free_space_violation_ratio))
    else:
        buf_margin_u = max(3.5 * sig_wall_u, 0.035)
        in_bbox = (
            (u_xy >= -buf_margin_u)
            & (u_xy <= 1.0 + buf_margin_u)
            & (v_xy >= -buf_margin_u)
            & (v_xy <= 1.0 + buf_margin_u)
        )
        guar_in = None
        guar_out = None
        notch_box: tuple[float, float, float, float] | None = None
        poly_geom_u = None
        if is_unit_box:
            in_unit_01 = (u_xy >= 0.0) & (u_xy <= 1.0) & (v_xy >= 0.0) & (v_xy <= 1.0)
            guar_in = in_unit_01 | (dist_rect <= buf_margin_u - 1e-5)
            guar_out = np.zeros(len(xy_u), dtype=bool)
        else:
            poly_geom_u = ShapelyPolygon(poly_u)
            if not poly_geom_u.is_valid:
                poly_geom_u = poly_geom_u.buffer(0)
            if in_01_bounds and m == 6:
                eps_g = 1e-5
                in_unit_01 = (u_xy >= 0.0) & (u_xy <= 1.0) & (v_xy >= 0.0) & (v_xy <= 1.0)
                unit_corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                missing_c = [
                    c
                    for c in unit_corners
                    if float(np.min(np.hypot(poly_u[:, 0] - c[0], poly_u[:, 1] - c[1]))) > 1e-4
                ]
                interior_v = [
                    (float(p[0]), float(p[1]))
                    for p in poly_u
                    if 1e-4 < float(p[0]) < 1.0 - 1e-4 and 1e-4 < float(p[1]) < 1.0 - 1e-4
                ]
                if len(missing_c) == 1 and len(interior_v) == 1:
                    cx_c, cy_c = missing_c[0]
                    rx_v, ry_v = interior_v[0]
                    nx0, nx1 = min(cx_c, rx_v), max(cx_c, rx_v)
                    ny0, ny1 = min(cy_c, ry_v), max(cy_c, ry_v)
                    expected_area = 1.0 - (nx1 - nx0) * (ny1 - ny0)
                    if abs(poly_geom_u.area - expected_area) <= 1e-5:
                        notch_box = (nx0, nx1, ny0, ny1)
                        near_notch = (
                            (u_xy >= nx0 - buf_margin_u - eps_g)
                            & (u_xy <= nx1 + buf_margin_u + eps_g)
                            & (v_xy >= ny0 - buf_margin_u - eps_g)
                            & (v_xy <= ny1 + buf_margin_u + eps_g)
                        )
                        sx_n = 1.0 if cx_c == 0.0 else -1.0
                        sy_n = 1.0 if cy_c == 0.0 else -1.0
                        d_nx = sx_n * (rx_v - u_xy)
                        d_ny = sy_n * (ry_v - v_xy)
                        guar_out = in_unit_01 & (d_nx > buf_margin_u + 1e-7) & (d_ny > buf_margin_u + 1e-7)
                        guar_in = (
                            (in_unit_01 & ((d_nx < buf_margin_u - 1e-7) | (d_ny < buf_margin_u - 1e-7)))
                            | ((~in_unit_01) & (~near_notch) & (dist_rect <= buf_margin_u - 1e-5))
                        )
        need_chk = in_bbox if guar_in is None else (in_bbox & (~guar_in) & (~guar_out))
        outside_notch = np.zeros(len(xy_u), dtype=bool) if guar_out is None else (guar_out & in_bbox)
        if np.any(need_chk):
            if poly_geom_u is None:
                poly_geom_u = ShapelyPolygon(poly_u)
                if not poly_geom_u.is_valid:
                    poly_geom_u = poly_geom_u.buffer(0)
            poly_grown_u = poly_geom_u.buffer(buf_margin_u)
            try:
                import shapely as _shp_vec

                in_c = np.asarray(
                    _shp_vec.contains_xy(poly_grown_u, u_xy[need_chk], v_xy[need_chk]),
                    dtype=bool,
                )
            except Exception:
                in_c = np.array(
                    [poly_grown_u.contains(ShapelyPoint(float(px), float(py))) for px, py in xy_u[need_chk]],
                    dtype=bool,
                )
            outside_notch[need_chk] = ~in_c
        void_outside = float(np.sum(w_tilde[outside_notch]) / w_sum)
        if has_3d and m >= 6 and z_cloud_span > 1e-4:
            if has_crown:
                void_crown = float(np.sum(w_tilde[outside_notch & m_crown]) / w_crown_sum)
                void_outside = max(void_outside, void_crown)
        void_unmodeled_inner = 0.0
        if m == 4:
            deep_inner = in_bbox & (dist_rect > max(3.5 * sig_wall_u, 0.025))
            if has_3d and pts_w.shape[1] >= 3 and z_cloud_span > 1e-4:
                deep_inner &= m_deep_crown
            void_unmodeled_inner = float(np.sum(w_tilde[deep_inner]) / w_sum)
        traj_pen = 0.0
        if trajectory_xy is not None and len(trajectory_xy) > 0 and not is_unit_box:
            t_margin_u = 0.03
            tu_cache = box_cache.setdefault("tu_in", {})
            t_key = (id(trajectory_xy), len(trajectory_xy), t_margin_u)
            if t_key in tu_cache:
                tu_in = tu_cache[t_key]
            else:
                t_arr = np.asarray(trajectory_xy, dtype=float)
                if t_arr.ndim == 2 and t_arr.shape[1] >= 2:
                    tu = np.column_stack([(t_arr[:, 0] - px0) / L_x, (t_arr[:, 1] - py0) / L_y])
                    in_box_t = (
                        (tu[:, 0] >= t_margin_u)
                        & (tu[:, 0] <= 1.0 - t_margin_u)
                        & (tu[:, 1] >= t_margin_u)
                        & (tu[:, 1] <= 1.0 - t_margin_u)
                    )
                    tu_in = tu[in_box_t] if np.any(in_box_t) else None
                else:
                    tu_in = None
                if _precomp is not None:
                    tu_cache[t_key] = tu_in
                    box_cache.setdefault("_traj_refs", {})[id(trajectory_xy)] = trajectory_xy
            if tu_in is not None:
                n_out_t = 0
                if notch_box is not None:
                    nx0, nx1, ny0, ny1 = notch_box
                    eps_t = 1e-5
                    near_nt = (
                        (tu_in[:, 0] >= nx0 - t_margin_u - eps_t)
                        & (tu_in[:, 0] <= nx1 + t_margin_u + eps_t)
                        & (tu_in[:, 1] >= ny0 - t_margin_u - eps_t)
                        & (tu_in[:, 1] <= ny1 + t_margin_u + eps_t)
                    )
                    tu_chk = tu_in[near_nt]
                else:
                    tu_chk = tu_in
                if len(tu_chk) > 0:
                    if poly_geom_u is None:
                        poly_geom_u = ShapelyPolygon(poly_u)
                        if not poly_geom_u.is_valid:
                            poly_geom_u = poly_geom_u.buffer(0)
                    t_grown_u = poly_geom_u.buffer(t_margin_u)
                    try:
                        import shapely as _shp_vec

                        in_t = np.asarray(_shp_vec.contains_xy(t_grown_u, tu_chk[:, 0], tu_chk[:, 1]), dtype=bool)
                        n_out_t = int(np.count_nonzero(~in_t))
                    except Exception:
                        n_out_t = sum(
                            1
                            for r in tu_chk
                            if not (
                                t_grown_u.contains(ShapelyPoint(float(r[0]), float(r[1])))
                                or t_grown_u.touches(ShapelyPoint(float(r[0]), float(r[1])))
                            )
                        )
                if n_out_t > 0:
                    traj_pen = 0.25
                    reject_reason = "trajectory_in_excluded_notch"
        ray_pen = 0.0
        if (
            ray_bundle is not None
            and len(ray_bundle.hits_3d) > 0
            and not is_unit_box
            and m >= 6
        ):
            r_margin_u = 0.05
            rb_pts_cache = box_cache.setdefault("rb_pts_in", {})
            rb_cache_k = (
                id(ray_bundle.origins_3d),
                id(ray_bundle.hits_3d),
                id(ray_bundle.statuses),
                id(ray_bundle.semantic_class),
                len(ray_bundle.hits_3d),
            )
            if rb_cache_k in rb_pts_cache:
                ru_in = rb_pts_cache[rb_cache_k]
            else:
                rb_orig = np.asarray(ray_bundle.origins_3d, dtype=float)
                rb_hit = np.asarray(ray_bundle.hits_3d, dtype=float)
                rb_st = np.asarray(ray_bundle.statuses, dtype=np.int32)
                m_ok_r = rb_st == 5
                if ray_bundle.semantic_class is not None:
                    rb_sem = np.asarray(ray_bundle.semantic_class, dtype=np.int32)
                    m_ok_r &= ~np.isin(rb_sem, [RAY_SEM_MIRROR_GLASS, RAY_SEM_OPEN_PORTAL])
                if np.any(m_ok_r):
                    o_sel = rb_orig[m_ok_r, :2]
                    h_sel = rb_hit[m_ok_r, :2]
                    if len(o_sel) > 1024:
                        sub_r = np.linspace(0, len(o_sel) - 1, 1024, dtype=np.int64)
                        o_sel = o_sel[sub_r]
                        h_sel = h_sel[sub_r]
                    o_u = np.column_stack([(o_sel[:, 0] - px0) / L_x, (o_sel[:, 1] - py0) / L_y])
                    h_u = np.column_stack([(h_sel[:, 0] - px0) / L_x, (h_sel[:, 1] - py0) / L_y])
                    segs = [o_u + f_s * (h_u - o_u) for f_s in (0.35, 0.65)]
                    ru_all = np.vstack(segs)
                    in_box_r = (
                        (ru_all[:, 0] >= r_margin_u)
                        & (ru_all[:, 0] <= 1.0 - r_margin_u)
                        & (ru_all[:, 1] >= r_margin_u)
                        & (ru_all[:, 1] <= 1.0 - r_margin_u)
                    )
                    ru_in = ru_all[in_box_r] if np.any(in_box_r) else None
                else:
                    ru_in = None
                if _precomp is not None:
                    rb_pts_cache[rb_cache_k] = ru_in
                    box_cache.setdefault("_rb_refs", {})[rb_cache_k] = ray_bundle
            if ru_in is not None and len(ru_in) > 0:
                if notch_box is not None:
                    nx0, nx1, ny0, ny1 = notch_box
                    near_nr = (
                        (ru_in[:, 0] >= nx0 - r_margin_u - 1e-5)
                        & (ru_in[:, 0] <= nx1 + r_margin_u + 1e-5)
                        & (ru_in[:, 1] >= ny0 - r_margin_u - 1e-5)
                        & (ru_in[:, 1] <= ny1 + r_margin_u + 1e-5)
                    )
                    ru_chk = ru_in[near_nr]
                else:
                    ru_chk = ru_in
                if len(ru_chk) > 0:
                    if poly_geom_u is None:
                        poly_geom_u = ShapelyPolygon(poly_u)
                        if not poly_geom_u.is_valid:
                            poly_geom_u = poly_geom_u.buffer(0)
                    r_grown_u = poly_geom_u.buffer(r_margin_u)
                    try:
                        import shapely as _shp_vec

                        in_r = np.asarray(_shp_vec.contains_xy(r_grown_u, ru_chk[:, 0], ru_chk[:, 1]), dtype=bool)
                        n_out_r = int(np.count_nonzero(~in_r))
                    except Exception:
                        n_out_r = sum(
                            1
                            for r in ru_chk
                            if not r_grown_u.contains(ShapelyPoint(float(r[0]), float(r[1])))
                        )
                    frac_out_r = float(n_out_r) / float(max(len(ru_in), 1))
                    if n_out_r >= 8 and frac_out_r >= 0.035:
                        ray_pen = min(0.30, frac_out_r * 3.0)
                        if reject_reason == "ok" and ray_pen >= 0.08:
                            reject_reason = "rays_penetrate_excluded_notch"
        eta_void = void_outside + void_unmodeled_inner + traj_pen + ray_pen

    # Term 3: Hallucination penalty on step edges e in E(M_m) \ E(M_4)
    halluc_sum = 0.0
    step_coverages: list[tuple[float, float]] = []
    min_step_rho_height = 1.0
    min_step_rho_cov = 1.0
    cos_25 = float(np.cos(np.radians(25.0)))
    cos_30 = float(np.cos(np.radians(30.0)))
    cos_65 = float(np.cos(np.radians(65.0)))
    non_endcap_step_lens_u = [float(edges_len[idx]) for idx in step_indices if not is_endcap[idx] and edges_len[idx] > 1e-6]
    step_len_sum_u = max(float(sum(non_endcap_step_lens_u)), 1e-6)
    n_non_endcap_steps = max(len(non_endcap_step_lens_u), 1)
    mean_step_len_u = min(1.0, float(np.mean(non_endcap_step_lens_u))) if non_endcap_step_lens_u else 1.0
    s_feat_u = max(0.20, min(1.0, 1.95 * mean_step_len_u))
    edge_normals_u: dict[int, np.ndarray] = {}
    axis_idx_cache = box_cache["axis_idx"]

    def _get_ax(name: str, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = axis_idx_cache.get(name)
        if pair is None:
            pair = _sorted_axis_lookup(arr)
            axis_idx_cache[name] = pair
        return pair

    for k in step_indices:
        if is_endcap[k]:
            if ((k - 1) % m) not in step_indices or ((k - 1 + 2) % m) not in step_indices:
                halluc_sum += 1.0
                min_step_rho_cov = 0.0
                reject_reason = f"endcap_missing_flanking_step_{k}"
            continue
        ak = edges_a[k]
        uk = edges_u[k]
        nk = edges_n[k]
        Lk = edges_len[k]
        w_edge_k = (float(n_non_endcap_steps) * float(Lk) / step_len_sum_u) if non_endcap_step_lens_u else 1.0
        if Lk <= 1e-6:
            halluc_sum += w_edge_k
            min_step_rho_height = 0.0
            min_step_rho_cov = 0.0
            continue
        hw_k = max(3.5 * sig_wall_u, 0.05 * s_feat_u)
        ax_x_aligned = abs(uk[0]) >= 1.0 - 1e-12
        ax_y_aligned = (not ax_x_aligned) and (abs(uk[1]) >= 1.0 - 1e-12)
        p0_out = min(abs(ak[0]), abs(ak[0] - 1.0), abs(ak[1]), abs(ak[1] - 1.0)) <= 0.04
        bk = edges_b[k]
        p1_out = min(abs(bk[0]), abs(bk[0] - 1.0), abs(bk[1]), abs(bk[1] - 1.0)) <= 0.04
        inset_u = 0.05 * min(s_feat_u, Lk)
        t_lo = min(inset_u, 0.35 * Lk) if p0_out else 0.0
        t_hi = max(Lk - inset_u, 0.65 * Lk) if p1_out else Lk
        if ax_x_aligned or ax_y_aligned:
            if ax_x_aligned:
                ax_s, ax_perm = _get_ax("v_xy", v_xy)
                c_val = float(ak[1])
                orig_vals = v_xy
                t_orig = u_xy
                t_c0 = float(ak[0])
                t_sgn = float(uk[0])
                n_sgn = float(nk[1])
            else:
                ax_s, ax_perm = _get_ax("u_xy", u_xy)
                c_val = float(ak[0])
                orig_vals = u_xy
                t_orig = v_xy
                t_c0 = float(ak[1])
                t_sgn = float(uk[1])
                n_sgn = float(nk[0])
            i0 = int(np.searchsorted(ax_s, c_val - hw_k - 1e-12, side="left"))
            i1 = int(np.searchsorted(ax_s, c_val + hw_k + 1e-12, side="right"))
            cand = ax_perm[i0:i1]
            if len(cand) > 0:
                d_c = (orig_vals[cand] - c_val) * n_sgn
                m_c = np.abs(d_c) <= hw_k
                idx_d_k = cand[m_c]
                if len(idx_d_k) > 0:
                    d_d_k = d_c[m_c]
                    t_d_k = (t_orig[idx_d_k] - t_c0) * t_sgn
                    m_t_k = (t_d_k >= t_lo) & (t_d_k <= t_hi)
                    idx_k_all = idx_d_k[m_t_k]
                    m_k_sub = m_upper_band[idx_k_all]
                    idx_k_up = idx_k_all[m_k_sub]
                    t_k_up = t_d_k[m_t_k][m_k_sub]
                    d_k_up = d_d_k[m_t_k][m_k_sub]
                    n_pts_k = len(idx_k_up)
                else:
                    idx_k_all = np.empty(0, dtype=np.int64)
                    idx_k_up = np.empty(0, dtype=np.int64)
                    t_k_up = np.empty(0, dtype=float)
                    d_k_up = np.empty(0, dtype=float)
                    n_pts_k = 0
            else:
                idx_k_all = np.empty(0, dtype=np.int64)
                idx_k_up = np.empty(0, dtype=np.int64)
                t_k_up = np.empty(0, dtype=float)
                d_k_up = np.empty(0, dtype=float)
                n_pts_k = 0
        else:
            rel_k = xy_u - ak[None, :]
            d_signed_k = rel_k @ nk
            m_d_k = np.abs(d_signed_k) <= hw_k
            if np.any(m_d_k):
                idx_d_k = np.flatnonzero(m_d_k)
                t_d_k = rel_k[idx_d_k] @ uk
                m_t_k = (t_d_k >= t_lo) & (t_d_k <= t_hi)
                idx_k_all = idx_d_k[m_t_k]
                t_k_all = t_d_k[m_t_k]
                m_k_sub = m_upper_band[idx_k_all]
                idx_k_up = idx_k_all[m_k_sub]
                t_k_up = t_k_all[m_k_sub]
                d_k_up = d_signed_k[idx_k_up]
                n_pts_k = len(idx_k_up)
            else:
                idx_k_all = np.empty(0, dtype=np.int64)
                idx_k_up = np.empty(0, dtype=np.int64)
                t_k_up = np.empty(0, dtype=float)
                d_k_up = np.empty(0, dtype=float)
                n_pts_k = 0
        if n_pts_k < 5:
            rho_cov_k = 0.0
            rho_h_k = 0.0
            reject_reason = f"insufficient_step_support_edge_{k}"
        else:
            t_vals = np.clip(t_k_up, 0.0, Lk)
            n_bins_k = int(np.clip(round(Lk / max(l_corr_u, 1e-6)), 5, 20))
            bins_k = np.linspace(0.0, Lk, n_bins_k + 1)
            cnt_k, _ = np.histogram(t_vals, bins=bins_k)
            occ_bins = np.where(cnt_k > 0)[0]
            bin_span_k = (
                float(occ_bins[-1] - occ_bins[0] + 1) / float(n_bins_k) * Lk
                if len(occ_bins) >= 2 and float(np.count_nonzero(cnt_k > 0)) >= 0.50 * float(n_bins_k)
                else 0.0
            )
            t_p8, t_p10, t_p90, t_p92 = np.percentile(t_vals, [8.0, 10.0, 90.0, 92.0])
            t_span_90_10 = max(
                float(t_p90 - t_p10),
                bin_span_k,
            )
            if t_span_90_10 < (1.0 / 3.0) * Lk:
                rho_cov_k = float(np.clip(t_span_90_10 / max(Lk, 1e-6), 0.0, 0.30))
                reject_reason = f"insufficient_longitudinal_span_edge_{k}"
            else:
                f_bins = float(np.count_nonzero(cnt_k > 0)) / float(n_bins_k)
                f_span = float(np.clip((t_p92 - t_p8) / max(0.80 * Lk, 1e-6), 0.0, 1.0))
                rho_cov_k = float(np.clip(max(f_bins, f_span), 0.0, 1.0))

                # Dimensionless step-strip local surface normal alignment check along the step edge
                r_iso_u = 0.075 * s_feat_u
                r_long_u = max(r_iso_u, min(0.30 * Lk, 0.12 * s_feat_u))
                strip_n_u = min(r_iso_u, hw_k)
                d_med_u = float(np.median(d_k_up))
                neg_hw_u = hw_k
                if is_endcap[(k - 1) % m]:
                    neg_hw_u = min(neg_hw_u, 0.48 * float(edges_len[(k - 1) % m]))
                if is_endcap[(k + 1) % m]:
                    neg_hw_u = min(neg_hw_u, 0.48 * float(edges_len[(k + 1) % m]))
                flanks_endcap = bool(is_endcap[(k - 1) % m] or is_endcap[(k + 1) % m])
                t_w_lo = max(t_lo, min(1.05 * r_iso_u, 0.30 * Lk)) if Lk > 2.2 * r_iso_u else t_lo
                t_w_hi = min(t_hi, max(Lk - 1.05 * r_iso_u, 0.70 * Lk)) if Lk > 2.2 * r_iso_u else t_hi
                if t_w_hi <= t_w_lo:
                    t_w_lo, t_w_hi = t_lo, t_hi
                taus_u = np.linspace(t_w_lo, t_w_hi, max(5, int(np.ceil((t_w_hi - t_w_lo) / max(0.04 * min(s_feat_u, Lk), 1e-4)))))
                patch_normals: list[np.ndarray] = []
                n_aligned = 0
                if ax_x_aligned or ax_y_aligned:
                    if ax_x_aligned:
                        up_s, up_perm = _get_ax("v_up", v_up)
                        c_up = float(ak[1])
                        orig_up = v_up
                        t_up_orig = u_up
                        t_u0 = float(ak[0])
                        t_us = float(uk[0])
                        n_us = float(nk[1])
                    else:
                        up_s, up_perm = _get_ax("u_up", u_up)
                        c_up = float(ak[0])
                        orig_up = u_up
                        t_up_orig = v_up
                        t_u0 = float(ak[1])
                        t_us = float(uk[1])
                        n_us = float(nk[0])
                    shift_val = c_up + d_med_u * n_us
                    j0 = int(np.searchsorted(up_s, shift_val - strip_n_u - 1e-12, side="left"))
                    j1 = int(np.searchsorted(up_s, shift_val + strip_n_u + 1e-12, side="right"))
                    cand_up = up_perm[j0:j1]
                    if len(cand_up) > 0:
                        d_sup = (orig_up[cand_up] - c_up) * n_us
                        m_sup = np.abs(d_sup - d_med_u) <= strip_n_u
                        if flanks_endcap:
                            m_sup &= d_sup >= -neg_hw_u
                        sel_up = cand_up[m_sup]
                        t_strip_up = (t_up_orig[sel_up] - t_u0) * t_us
                        xy_strip_up = xy_up_all[sel_up]
                    else:
                        t_strip_up = np.empty(0, dtype=float)
                        xy_strip_up = np.empty((0, 2), dtype=float)
                else:
                    rel_up_all = xy_up_all - ak[None, :]
                    d_signed_up = rel_up_all @ nk
                    m_strip_up = np.abs(d_signed_up - d_med_u) <= strip_n_u
                    if flanks_endcap:
                        m_strip_up &= d_signed_up >= -neg_hw_u
                    t_strip_up = rel_up_all[m_strip_up] @ uk
                    xy_strip_up = xy_up_all[m_strip_up]
                if len(t_strip_up) >= 5:
                    ord_ts = np.argsort(t_strip_up)
                    t_s = t_strip_up[ord_ts]
                    xy_s = xy_strip_up[ord_ts]
                    for tau_u in taus_u:
                        tv = float(tau_u)
                        w0 = int(np.searchsorted(t_s, tv - r_long_u - 1e-12, side="left"))
                        w1 = int(np.searchsorted(t_s, tv + r_long_u + 1e-12, side="right"))
                        if (w1 - w0) < 5:
                            continue
                        t_win = t_s[w0:w1]
                        if (tv - t_win[0]) > r_long_u or (t_win[-1] - tv) > r_long_u:
                            win_uv = xy_s[w0:w1][np.abs(t_win - tv) <= r_long_u]
                        else:
                            win_uv = xy_s[w0:w1]
                        if len(win_uv) < 5:
                            continue
                        eval0, eval1, np_u = _cov_2x2_minor_normal(win_uv)
                        if eval1 <= 1e-9 or (eval0 / eval1) > 0.45:
                            continue
                        np_norm = float(math.hypot(float(np_u[0]), float(np_u[1])))
                        if np_norm <= 1e-9:
                            continue
                        np_u = np_u / np_norm
                        patch_normals.append(np_u)
                        if abs(float(np.dot(np_u, nk))) >= cos_30:
                            n_aligned += 1
                if not patch_normals:
                    if eta_void >= 0.04 or rho_cov_k < 0.72:
                        rho_cov_k = min(rho_cov_k, 0.25)
                        reject_reason = f"normal_misaligned_edge_{k}"
                else:
                    scatter_u = sum((np.outer(v_n, v_n) for v_n in patch_normals), np.zeros((2, 2), dtype=float)) / float(len(patch_normals))
                    _, s_vecs_u = np.linalg.eigh(scatter_u)
                    n_edge_u = s_vecs_u[:, 1]
                    n_edge_u = n_edge_u / max(float(np.linalg.norm(n_edge_u)), 1e-12)
                    if Lk < 0.22 and rho_cov_k >= 0.75 and eta_void < 0.05:
                        edge_normals_u[k] = nk
                    else:
                        edge_normals_u[k] = n_edge_u
                        if (float(n_aligned) / float(len(patch_normals))) < 0.45 or abs(float(np.dot(n_edge_u, nk))) < cos_25:
                            if len(patch_normals) >= 2 or eta_void >= 0.04 or rho_cov_k < 0.72:
                                rho_cov_k = min(rho_cov_k, 0.25)
                                reject_reason = f"normal_misaligned_edge_{k}"

            if has_3d:
                adj_step_lens = [
                    float(edges_len[j])
                    for j in ((k - 1) % m, (k + 1) % m)
                    if j in step_indices and not is_endcap[j]
                ]
                gap_u = (
                    adj_step_lens[0]
                    if adj_step_lens
                    else float(min(edges_len[(k - 1) % m], edges_len[(k + 1) % m]))
                )
                flare_hw_u = max(hw_k, min(0.10, 0.45 * gap_u)) if has_upper_filter else hw_k
                max_hw_3d = max(hw_k, flare_hw_u)
                if ax_x_aligned or ax_y_aligned:
                    if ax_x_aligned:
                        s_3d, p_3d = _get_ax("v_3d", v_3d)
                        c_3d = float(ak[1])
                        orig_3d = v_3d
                        t_3d_orig = u_3d
                        t_3d0 = float(ak[0])
                        t_3ds = float(uk[0])
                    else:
                        s_3d, p_3d = _get_ax("u_3d", u_3d)
                        c_3d = float(ak[0])
                        orig_3d = u_3d
                        t_3d_orig = v_3d
                        t_3d0 = float(ak[1])
                        t_3ds = float(uk[1])
                    k0 = int(np.searchsorted(s_3d, c_3d - max_hw_3d - 1e-12, side="left"))
                    k1 = int(np.searchsorted(s_3d, c_3d + max_hw_3d + 1e-12, side="right"))
                    cand_3d = p_3d[k0:k1]
                    if len(cand_3d) > 0:
                        d_c3 = np.abs(orig_3d[cand_3d] - c_3d)
                        m_c3 = d_c3 <= max_hw_3d
                        idx_d_3d = cand_3d[m_c3]
                        if len(idx_d_3d) > 0:
                            t_sub_3d = (t_3d_orig[idx_d_3d] - t_3d0) * t_3ds
                            m_t_3d = (t_sub_3d >= t_lo) & (t_sub_3d <= t_hi)
                            idx_t_3d = idx_d_3d[m_t_3d]
                            d_sub_3d = d_c3[m_c3][m_t_3d]
                            idx_k_3d = idx_t_3d[d_sub_3d <= hw_k]
                        else:
                            idx_t_3d = np.empty(0, dtype=np.int64)
                            d_sub_3d = np.empty(0, dtype=float)
                            idx_k_3d = np.empty(0, dtype=np.int64)
                    else:
                        idx_t_3d = np.empty(0, dtype=np.int64)
                        d_sub_3d = np.empty(0, dtype=float)
                        idx_k_3d = np.empty(0, dtype=np.int64)
                else:
                    rel_k_3d = xy_arr_3d_u - ak[None, :]
                    d_k_3d = np.abs(rel_k_3d @ nk)
                    idx_d_3d = np.flatnonzero(d_k_3d <= max_hw_3d)
                    if len(idx_d_3d) > 0:
                        t_sub_3d = rel_k_3d[idx_d_3d] @ uk
                        m_t_3d = (t_sub_3d >= t_lo) & (t_sub_3d <= t_hi)
                        idx_t_3d = idx_d_3d[m_t_3d]
                        d_sub_3d = d_k_3d[idx_t_3d]
                        idx_k_3d = idx_t_3d[d_sub_3d <= hw_k]
                    else:
                        idx_t_3d = np.empty(0, dtype=np.int64)
                        d_sub_3d = np.empty(0, dtype=float)
                        idx_k_3d = np.empty(0, dtype=np.int64)
                z_k = z_arr_3d[idx_k_3d] if len(idx_k_3d) >= 5 else (pts_w[idx_k_all, 2] if pts_w.shape[1] >= 3 else np.array([0.0, H_eff]))
                zq5, zq10, zq90, zq95 = np.percentile(z_k, [5.0, 10.0, 90.0, 95.0])
                dz_k = float(zq95 - zq5)
                rho_span_k = float(np.clip(dz_k / max(0.80 * z_span_ref, 1e-6), 0.0, 1.0))
                if has_upper_filter:
                    z90_k = float(zq90)
                    z10_k = float(zq10)
                    z_req_k = z_floor + 0.72 * max(z_cloud_span, 0.80 * H_eff)
                    if z90_k < z_req_k and eta_void < 0.04 and rho_cov_k >= 0.75:
                        idx_k_flare = idx_t_3d[d_sub_3d <= flare_hw_u]
                        if len(idx_k_flare) >= 5:
                            z_k_fl = z_arr_3d[idx_k_flare]
                            zq5_f, zq10_f, zq90_f, zq95_f = np.percentile(z_k_fl, [5.0, 10.0, 90.0, 95.0])
                            if float(zq90_f) >= z_req_k:
                                z_k = z_k_fl
                                z90_k = float(zq90_f)
                                z10_k = float(zq10_f)
                                dz_k = float(zq95_f - zq5_f)
                                rho_span_k = float(np.clip(dz_k / max(0.80 * z_span_ref, 1e-6), 0.0, 1.0))
                    if z90_k < z_req_k:
                        rho_crown_k = float(np.clip((z90_k - z_floor) / max(z_req_k - z_floor, 1e-6) * 0.60, 0.0, 0.60))
                        reject_reason = f"step_edge_below_ceiling_stratum_{k}"
                    else:
                        rho_crown_k = 1.0
                        if z10_k <= z_floor + 0.58 * z_cloud_span:
                            rho_span_k = max(rho_span_k, float(np.clip(dz_k / max(0.48 * z_span_ref, 1e-6), 0.0, 1.0)))
                    rho_h_k = min(rho_span_k, rho_crown_k)
                else:
                    rho_h_k = rho_span_k
            else:
                rho_h_k = 1.0
        min_step_rho_height = min(min_step_rho_height, rho_h_k)
        min_step_rho_cov = min(min_step_rho_cov, rho_cov_k)
        step_coverages.append((rho_cov_k, rho_h_k))
        halluc_sum += w_edge_k * (1.0 - (rho_cov_k * rho_h_k))

    if m >= 6 and edge_normals_u:
        for v_idx in range(m):
            u_prev = edges_u[(v_idx - 1) % m]
            u_cur = edges_u[v_idx]
            cross_v = float(u_prev[0] * u_cur[1] - u_prev[1] * u_cur[0])
            if cross_v < -0.5:
                e_a = (v_idx - 1) % m
                e_b = v_idx
                if not is_endcap[e_a] and not is_endcap[e_b] and e_a in edge_normals_u and e_b in edge_normals_u:
                    ortho_dot = abs(float(np.dot(edge_normals_u[e_a], edge_normals_u[e_b])))
                    if ortho_dot > cos_65:
                        min_step_rho_cov = min(min_step_rho_cov, 0.25)
                        reject_reason = f"reflex_corner_not_orthogonal_v_{v_idx}"

    lambda_void = 2.5
    lambda_halluc = 1.5
    kappa_bic = 1.0
    bic_term = 0.5 * kappa_bic * float(m - 4) * float(np.log(n_eff)) / n_eff

    guard_penalty = 0.0
    if m >= 6:
        if not step_indices:
            guard_penalty += 5.0
            reject_reason = "no_step_edges"
        if eta_void >= 0.08:
            guard_penalty += 5.0 * (1.0 + (eta_void - 0.08) / 0.08)
            if reject_reason == "ok":
                reject_reason = "eta_void_exceeded"
        if step_indices and min_step_rho_height <= 0.65:
            guard_penalty += 5.0 * (1.0 + (0.65 - min_step_rho_height) / 0.65)
            if reject_reason == "ok":
                reject_reason = "insufficient_step_height_coverage"
        if step_indices and min_step_rho_cov <= 0.45:
            guard_penalty += 5.0 * (1.0 + (0.45 - min_step_rho_cov) / 0.45)
            if reject_reason == "ok":
                reject_reason = "insufficient_step_lateral_coverage"

    j_mdl = float(loss_gm + lambda_void * eta_void + lambda_halluc * halluc_sum + bic_term + guard_penalty)
    if return_details:
        j_mdl_m4 = j_mdl
        if m >= 6:
            gm_m4_den = (sig_wall_u * sig_wall_u) + dist_rect_sq
            np.maximum(gm_m4_den, 1e-18, out=gm_m4_den)
            loss_gm_m4 = float(np.dot(w_tilde, dist_rect_sq / gm_m4_den) / w_sum)
            sigma_wall_shared = float(sig_wall_u * np.sqrt(L_x * L_y))
            traj_key = (
                (id(trajectory_xy), len(trajectory_xy))
                if trajectory_xy is not None
                else None
            )
            m4_buf_u = max(3.5 * sig_wall_u, 0.035)
            m4_cache_key = (round(m4_buf_u, 12), traj_key)
            eta_void_m4 = box_cache["m4_eta_void"].get(m4_cache_key)
            if eta_void_m4 is not None:
                j_mdl_m4_raw = float(loss_gm_m4 + lambda_void * eta_void_m4)
            else:
                rect_4_xy = np.array([[px0, py0], [px1, py0], [px1, py1], [px0, py1]], dtype=float)
                j_mdl_m4_raw = float(
                    compute_scale_invariant_polygon_mdl_bic(
                        pts_arr,
                        rect_4_xy,
                        height_m=height_m,
                        sigma_wall=sigma_wall_shared,
                        box_limits=(px0, px1, py0, py1),
                        ray_bundle=ray_bundle,
                        trajectory_xy=trajectory_xy,
                        z_split=z_split,
                        wb_3d=wb_3d,
                        return_details=False,
                        _precomp=_precomp,
                    )
                )
                if _precomp is not None:
                    box_cache["m4_eta_void"][m4_cache_key] = (j_mdl_m4_raw - loss_gm_m4) / lambda_void
            c_inlier = float(np.clip(1.5 * (1.0 - loss_gm_m4), 0.15, 1.0))
            j_mdl_m4 = float(j_mdl_m4_raw + max(0.0, loss_gm_m4 - loss_gm) * ((1.0 / c_inlier) - 1.0))
        mdl_gain = float(j_mdl_m4 - j_mdl) if m >= 6 else 0.0
        accept_m6 = bool(
            m >= 6
            and guard_penalty == 0.0
            and eta_void < 0.08
            and min_step_rho_height > 0.65
            and j_mdl < j_mdl_m4
        )
        if m >= 6 and not accept_m6 and reject_reason == "ok":
            reject_reason = "non_positive_mdl_gain"
        return j_mdl, {
            "valid": accept_m6 if m >= 6 else bool(guard_penalty == 0.0),
            "accept_m6": accept_m6,
            "reason": "ok" if (accept_m6 if m >= 6 else guard_penalty == 0.0) else reject_reason,
            "j_mdl": j_mdl,
            "j_mdl_m4": j_mdl_m4,
            "mdl_gain": mdl_gain,
            "loss_gm": loss_gm,
            "eta_void": eta_void,
            "halluc_sum": halluc_sum,
            "bic_term": bic_term,
            "n_eff": n_eff,
            "l_corr": l_corr_u * 0.25 * P_4,
            "sigma_wall": sig_wall_u * float(np.sqrt(L_x * L_y)),
            "min_step_rho_height": min_step_rho_height,
            "min_step_rho_cov": min_step_rho_cov,
            "step_coverages": step_coverages,
        }
    return j_mdl


def solve_exact_l_shape_step_vertex(
    pts_3d: np.ndarray,
    outer_bounds: tuple[float, float, float, float],
    missing_corner: str = "top_right",
    height_m: float | None = None,
    *,
    free_space_violation_ratio: float | None = None,
    dtof_s5: np.ndarray | None = None,
    ray_bundle: OrientedRayBundle | None = None,
    trajectory_xy: np.ndarray | None = None,
    z_split: float | None = None,
    mdl_pts: np.ndarray | None = None,
    mdl_wb_3d: np.ndarray | None = None,
    _precomp: dict | None = None,
) -> np.ndarray:
    """Search up to 3x3 = 9 deepest KDE candidate peaks along X and Y satisfying
    the symmetric 2-axis structural step lower bound:
        min(Delta_u, Delta_v) >= max(Delta_tail_95 + 3.5 * sigma_wall, 0.14 * min(L_x, L_y))
    and return the 6-vertex orthogonal L-shape polygon minimizing J_MDL(M_6(v_x, v_y))
    with exact 0.0 mm analytical closure (w_1 == w_3 + w_5, w_2 == w_4 + w_6)."""
    pts_arr = np.asarray(pts_3d, dtype=float)
    x0, x1, y0, y1 = [float(v) for v in outer_bounds]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    L_x = max(x1 - x0, 1e-6)
    L_y = max(y1 - y0, 1e-6)
    L_min = min(L_x, L_y)

    c_key = missing_corner.strip().lower()
    if c_key in ("bl", "bottom_left"):
        cname, cx, cy, sx, sy = "bl", x0, y0, +1.0, +1.0
    elif c_key in ("br", "bottom_right"):
        cname, cx, cy, sx, sy = "br", x1, y0, -1.0, +1.0
    elif c_key in ("tl", "top_left"):
        cname, cx, cy, sx, sy = "tl", x0, y1, +1.0, -1.0
    else:
        cname, cx, cy, sx, sy = "tr", x1, y1, -1.0, -1.0

    def _build_closed_l_poly(vx_val: float, vy_val: float) -> np.ndarray:
        vx_c = float(np.clip(vx_val, x0 + 0.05 * L_x, x1 - 0.05 * L_x))
        vy_c = float(np.clip(vy_val, y0 + 0.05 * L_y, y1 - 0.05 * L_y))
        if cname == "bl":
            return np.array(
                [[vx_c, y0], [x1, y0], [x1, y1], [x0, y1], [x0, vy_c], [vx_c, vy_c]],
                dtype=float,
            )
        if cname == "br":
            return np.array(
                [[x0, y0], [vx_c, y0], [vx_c, vy_c], [x1, vy_c], [x1, y1], [x0, y1]],
                dtype=float,
            )
        if cname == "tl":
            return np.array(
                [[x0, y0], [x1, y0], [x1, y1], [vx_c, y1], [vx_c, vy_c], [x0, vy_c]],
                dtype=float,
            )
        return np.array(
            [[x0, y0], [x1, y0], [x1, vy_c], [vx_c, vy_c], [vx_c, y1], [x0, y1]],
            dtype=float,
        )

    if pts_arr.ndim != 2 or pts_arr.shape[1] < 2 or len(pts_arr) == 0:
        return _build_closed_l_poly(cx + sx * 0.25 * L_x, cy + sy * 0.25 * L_y)

    wb_pool = pts_arr
    z_s5_lo, z_s5_sp = 0.0, 0.0
    if pts_arr.shape[1] >= 3 and len(pts_arr) > 1:
        z_all = pts_arr[:, 2]
        z_fl = float(np.percentile(z_all, 1.0))
        z_hi = float(np.percentile(z_all, 99.0))
        z_s5_lo = z_fl
        z_s5_sp = max(z_hi - z_fl, 1e-4)
        if (z_hi - z_fl) >= 0.15 * L_min and not (
            height_m is not None
            and np.isfinite(height_m)
            and float(height_m) > 0.0
            and (z_hi - z_fl) < 0.65 * float(height_m)
        ):
            m_up = z_all >= (z_fl + 0.48 * (z_hi - z_fl))
            if float(np.mean(m_up)) >= 0.05:
                wb_pool = pts_arr[m_up]

    # Partition-of-Unity 3D cell normalization over (25 x 25 x 10) normalized box cells
    # ensures invariance under arbitrary 1x -> 4x point replication and O(2)/scale transforms.
    n_bx, n_by, n_bz = 25, 25, 10
    n_cells_3d = n_bx * n_by * n_bz
    bx_p = np.clip(np.floor((wb_pool[:, 0] - x0) / max(L_x / float(n_bx), 1e-6)).astype(np.int32), 0, n_bx - 1)
    by_p = np.clip(np.floor((wb_pool[:, 1] - y0) / max(L_y / float(n_by), 1e-6)).astype(np.int32), 0, n_by - 1)
    if wb_pool.shape[1] >= 3 and len(wb_pool) > 1:
        z_p_lo = float(np.percentile(wb_pool[:, 2], 1.0))
        z_p_hi = float(np.percentile(wb_pool[:, 2], 99.0))
        z_p_sp = max(z_p_hi - z_p_lo, 1e-4)
        bz_p = np.clip(np.floor((wb_pool[:, 2] - z_p_lo) / max(z_p_sp / float(n_bz), 1e-6)).astype(np.int32), 0, n_bz - 1)
    else:
        z_p_lo, z_p_sp = 0.0, 1.0
        bz_p = np.zeros(len(wb_pool), dtype=np.int32)
    bidx_p = (bx_p * n_by + by_p) * n_bz + bz_p
    cell_cnt_p = np.bincount(bidx_p, minlength=n_cells_3d).astype(float)
    w_pool = 1.0 / np.maximum(cell_cnt_p[bidx_p], 1.0)
    w_pool_sum = max(float(np.sum(w_pool)), 1e-9)

    s5_pool = None
    w_s5_pool = None
    s5_cx = None
    s5_cy = None
    w_s5_sum = 0.0
    if dtof_s5 is not None and len(dtof_s5) > 0:
        s5_cand = np.asarray(dtof_s5, dtype=float)
        if s5_cand.ndim == 2 and s5_cand.shape[1] >= 3:
            m_s5_box = (
                (s5_cand[:, 0] >= x0 - 0.04 * L_x)
                & (s5_cand[:, 0] <= x1 + 0.04 * L_x)
                & (s5_cand[:, 1] >= y0 - 0.04 * L_y)
                & (s5_cand[:, 1] <= y1 + 0.04 * L_y)
            )
            if pts_arr.shape[1] >= 3 and z_s5_sp >= 0.10 * L_min:
                m_s5_box &= s5_cand[:, 2] >= (z_s5_lo + 0.30 * z_s5_sp)
            if s5_cand.shape[1] >= 6:
                r3_s5 = np.maximum(np.linalg.norm(s5_cand[:, 3:6], axis=1), 1e-6)
                m_s5_box &= np.abs(s5_cand[:, 5]) <= 0.30 * r3_s5
            if np.any(m_s5_box):
                s5_pool = s5_cand[m_s5_box]
                bx_s5 = np.clip(np.floor((s5_pool[:, 0] - x0) / max(L_x / float(n_bx), 1e-6)).astype(np.int32), 0, n_bx - 1)
                by_s5 = np.clip(np.floor((s5_pool[:, 1] - y0) / max(L_y / float(n_by), 1e-6)).astype(np.int32), 0, n_by - 1)
                _z_b_lo = z_s5_lo if z_s5_sp > 0.0 else z_p_lo
                _z_b_sp = z_s5_sp if z_s5_sp > 0.0 else z_p_sp
                bz_s5 = np.clip(np.floor((s5_pool[:, 2] - _z_b_lo) / max(_z_b_sp / float(n_bz), 1e-6)).astype(np.int32), 0, n_bz - 1)
                bidx_s5 = (bx_s5 * n_by + by_s5) * n_bz + bz_s5
                cell_cnt_s5 = np.bincount(bidx_s5, minlength=n_cells_3d).astype(float)
                w_s5_pool = 1.0 / np.maximum(cell_cnt_s5[bidx_s5], 1.0)
                w_s5_sum = float(np.sum(w_s5_pool))
                s5_cx = sx * (s5_pool[:, 0] - cx)
                s5_cy = sy * (s5_pool[:, 1] - cy)

    # Estimate outer wall tail 95% and sigma_MAD along X and Y independently
    near_cx = sx * (wb_pool[:, 0] - cx)
    near_cy = sy * (wb_pool[:, 1] - cy)
    m_tail_x = (near_cx >= -0.03 * L_x) & (near_cx <= 0.04 * L_x)
    if np.any(m_tail_x):
        rx = near_cx[m_tail_x]
        delta_tail_x = max(0.0, float(np.percentile(rx, 95.0)))
        sig_mad_x = float(np.clip(1.4826 * np.median(np.abs(rx - np.median(rx))), 0.001 * L_x, 0.015 * L_x))
    else:
        delta_tail_x = 0.01 * L_x
        sig_mad_x = 0.004 * L_x

    m_tail_y = (near_cy >= -0.03 * L_y) & (near_cy <= 0.04 * L_y)
    if np.any(m_tail_y):
        ry = near_cy[m_tail_y]
        delta_tail_y = max(0.0, float(np.percentile(ry, 95.0)))
        sig_mad_y = float(np.clip(1.4826 * np.median(np.abs(ry - np.median(ry))), 0.001 * L_y, 0.015 * L_y))
    else:
        delta_tail_y = 0.01 * L_y
        sig_mad_y = 0.004 * L_y

    def _top_k_peaks(grid_arr: np.ndarray, kde_arr: np.ndarray, min_sep: float, k_max: int = 3) -> list[float]:
        if len(kde_arr) == 0 or float(np.max(kde_arr)) <= 0.0:
            return [float(grid_arr[len(grid_arr) // 2])]
        max_k = float(np.max(kde_arr))
        raw_pks: list[tuple[float, float]] = []
        for idx in range(1, len(kde_arr) - 1):
            if kde_arr[idx] >= kde_arr[idx - 1] and kde_arr[idx] >= kde_arr[idx + 1] and kde_arr[idx] >= 0.12 * max_k:
                raw_pks.append((float(kde_arr[idx]), float(grid_arr[idx])))
        if not raw_pks:
            raw_pks.append((max_k, float(grid_arr[int(np.argmax(kde_arr))])))
        raw_pks.sort(key=lambda item: -item[0])
        chosen: list[float] = []
        for _val, coord in raw_pks:
            if all(abs(coord - prev) >= min_sep for prev in chosen):
                chosen.append(coord)
                if len(chosen) >= k_max:
                    break
        return chosen

    def _search_with_bounds(dx_min: float, dy_min: float) -> tuple[np.ndarray | None, float]:
        dx_max = 0.94 * L_x
        dy_max = 0.94 * L_y
        if dx_min >= dx_max or dy_min >= dy_max:
            return None, float("inf")
        m_sub_x = (
            (near_cy >= -0.02 * L_y)
            & (near_cy <= dy_max)
            & (near_cx >= dx_min)
            & (near_cx <= dx_max)
        )
        m_sub_y = (
            (near_cx >= -0.02 * L_x)
            & (near_cx <= dx_max)
            & (near_cy >= dy_min)
            & (near_cy <= dy_max)
        )
        if not np.any(m_sub_x) or not np.any(m_sub_y):
            return None, float("inf")
        sub_x = wb_pool[m_sub_x]
        sub_y = wb_pool[m_sub_y]
        w_sub_x = w_pool[m_sub_x]
        w_sub_y = w_pool[m_sub_y]

        bw_x = max(1e-5, 0.010 * L_x)
        win_x = max(1e-5, 0.030 * L_x)
        bw_y = max(1e-5, 0.010 * L_y)
        win_y = max(1e-5, 0.030 * L_y)
        gx_lo, gx_hi = min(cx + sx * dx_min, cx + sx * dx_max), max(cx + sx * dx_min, cx + sx * dx_max)
        gy_lo, gy_hi = min(cy + sy * dy_min, cy + sy * dy_max), max(cy + sy * dy_min, cy + sy * dy_max)
        gx = np.linspace(gx_lo, gx_hi, max(80, int(np.ceil((gx_hi - gx_lo) / bw_x)) + 1))
        gy = np.linspace(gy_lo, gy_hi, max(80, int(np.ceil((gy_hi - gy_lo) / bw_y)) + 1))

        kde_x = _eval_continuous_kde_1d(sub_x[:, 0], gx, bandwidth=bw_x, window_scale=win_x, weights=w_sub_x)
        kde_y = _eval_continuous_kde_1d(sub_y[:, 1], gy, bandwidth=bw_y, window_scale=win_y, weights=w_sub_y)
        if s5_pool is not None and w_s5_pool is not None and s5_cx is not None and s5_cy is not None and w_s5_sum > 0.0:
            m_s5_x = (
                (s5_cy >= -0.02 * L_y)
                & (s5_cy <= dy_max)
                & (s5_cx >= dx_min)
                & (s5_cx <= dx_max)
            )
            if float(np.sum(w_s5_pool[m_s5_x])) >= 0.02 * w_s5_sum:
                kde_s5_x = _eval_continuous_kde_1d(
                    s5_pool[m_s5_x, 0], gx, bandwidth=bw_x, window_scale=win_x, weights=w_s5_pool[m_s5_x]
                )
                max_kx = float(np.max(kde_x)) if len(kde_x) else 0.0
                max_s5_x = float(np.max(kde_s5_x)) if len(kde_s5_x) else 0.0
                if max_kx > 0.0 and max_s5_x > 0.0:
                    kde_x = kde_x + 0.35 * (max_kx / max_s5_x) * kde_s5_x
            m_s5_y = (
                (s5_cx >= -0.02 * L_x)
                & (s5_cx <= dx_max)
                & (s5_cy >= dy_min)
                & (s5_cy <= dy_max)
            )
            if float(np.sum(w_s5_pool[m_s5_y])) >= 0.02 * w_s5_sum:
                kde_s5_y = _eval_continuous_kde_1d(
                    s5_pool[m_s5_y, 1], gy, bandwidth=bw_y, window_scale=win_y, weights=w_s5_pool[m_s5_y]
                )
                max_ky = float(np.max(kde_y)) if len(kde_y) else 0.0
                max_s5_y = float(np.max(kde_s5_y)) if len(kde_s5_y) else 0.0
                if max_ky > 0.0 and max_s5_y > 0.0:
                    kde_y = kde_y + 0.35 * (max_ky / max_s5_y) * kde_s5_y

        top_vx = _top_k_peaks(gx, kde_x, 0.03 * L_x, k_max=3)
        top_vy = _top_k_peaks(gy, kde_y, 0.03 * L_y, k_max=3)

        if top_vx and top_vy:
            vx_lead = top_vx[0]
            vy_lead = top_vy[0]
            m_y_lat = (
                (near_cx >= -0.01 * L_x)
                & (near_cx <= max(0.5 * dx_min, abs(vx_lead - cx) - 0.015 * L_x))
                & (near_cy >= dy_min)
                & (near_cy <= dy_max)
            )
            if float(np.sum(w_pool[m_y_lat])) >= 0.01 * w_pool_sum:
                kde_y_lat = _eval_continuous_kde_1d(
                    wb_pool[m_y_lat, 1], gy, bandwidth=bw_y, window_scale=win_y, weights=w_pool[m_y_lat]
                )
                for pk_y in reversed(_top_k_peaks(gy, kde_y_lat, 0.025 * L_y, k_max=2)):
                    if all(abs(pk_y - prev) >= 0.02 * L_y for prev in top_vy):
                        top_vy.insert(0, pk_y)
            m_x_lat = (
                (near_cy >= -0.01 * L_y)
                & (near_cy <= max(0.5 * dy_min, abs(vy_lead - cy) - 0.015 * L_y))
                & (near_cx >= dx_min)
                & (near_cx <= dx_max)
            )
            if float(np.sum(w_pool[m_x_lat])) >= 0.01 * w_pool_sum:
                kde_x_lat = _eval_continuous_kde_1d(
                    wb_pool[m_x_lat, 0], gx, bandwidth=bw_x, window_scale=win_x, weights=w_pool[m_x_lat]
                )
                for pk_x in reversed(_top_k_peaks(gx, kde_x_lat, 0.025 * L_x, k_max=2)):
                    if all(abs(pk_x - prev) >= 0.02 * L_x for prev in top_vx):
                        top_vx.insert(0, pk_x)
            if s5_pool is not None and w_s5_pool is not None and s5_cx is not None and s5_cy is not None and w_s5_sum > 0.0:
                m_s5_y_lat = (
                    (s5_cx >= -0.01 * L_x)
                    & (s5_cx <= max(0.5 * dx_min, abs(vx_lead - cx) - 0.015 * L_x))
                    & (s5_cy >= dy_min)
                    & (s5_cy <= dy_max)
                )
                if float(np.sum(w_s5_pool[m_s5_y_lat])) >= 0.015 * w_s5_sum:
                    kde_s5_y_lat = _eval_continuous_kde_1d(
                        s5_pool[m_s5_y_lat, 1], gy, bandwidth=bw_y, window_scale=win_y, weights=w_s5_pool[m_s5_y_lat]
                    )
                    for pk_y in reversed(_top_k_peaks(gy, kde_s5_y_lat, 0.025 * L_y, k_max=2)):
                        if all(abs(pk_y - prev) >= 0.015 * L_y for prev in top_vy):
                            top_vy.insert(0, pk_y)
                m_s5_x_lat = (
                    (s5_cy >= -0.01 * L_y)
                    & (s5_cy <= max(0.5 * dy_min, abs(vy_lead - cy) - 0.015 * L_y))
                    & (s5_cx >= dx_min)
                    & (s5_cx <= dx_max)
                )
                if float(np.sum(w_s5_pool[m_s5_x_lat])) >= 0.015 * w_s5_sum:
                    kde_s5_x_lat = _eval_continuous_kde_1d(
                        s5_pool[m_s5_x_lat, 0], gx, bandwidth=bw_x, window_scale=win_x, weights=w_s5_pool[m_s5_x_lat]
                    )
                    for pk_x in reversed(_top_k_peaks(gx, kde_s5_x_lat, 0.025 * L_x, k_max=2)):
                        if all(abs(pk_x - prev) >= 0.015 * L_x for prev in top_vx):
                            top_vx.insert(0, pk_x)
            top_vx = top_vx[:5]
            top_vy = top_vy[:5]

        def _refine_step_axis(
            dim: int,
            coord_ref: float,
            other_span: float,
            L_self: float,
            L_other: float,
            d_other_min: float,
            wb_other: np.ndarray,
            s5_other: np.ndarray | None,
            prefer_s5_on_div: bool,
        ) -> tuple[float, bool]:
            m_seg = (
                (np.abs(wb_pool[:, dim] - coord_ref) <= 0.016 * L_self)
                & (wb_other >= 0.005 * L_other)
                & (wb_other <= max(0.5 * d_other_min, other_span - 0.015 * L_other))
            )
            w_wb = float(np.sum(w_pool[m_seg]))
            has_wb = w_wb >= 0.005 * w_pool_sum
            has_s5 = False
            m_s5_seg = None
            w_s5 = 0.0
            if s5_pool is not None and w_s5_pool is not None and s5_other is not None and w_s5_sum > 0.0:
                m_s5_seg = (
                    (np.abs(s5_pool[:, dim] - coord_ref) <= 0.028 * L_self)
                    & (s5_other >= 0.005 * L_other)
                    & (s5_other <= max(0.5 * d_other_min, other_span - 0.015 * L_other))
                )
                w_s5 = float(np.sum(w_s5_pool[m_s5_seg]))
                has_s5 = w_s5 >= 0.01 * w_s5_sum
            diverged = False
            if has_wb and has_s5:
                med_s5 = _weighted_median_1d(s5_pool[m_s5_seg, dim], w_s5_pool[m_s5_seg])
                med_wb = _weighted_median_1d(wb_pool[m_seg, dim], w_pool[m_seg])
                if w_s5 >= 0.015 * w_s5_sum and abs(med_s5 - med_wb) > 0.025 * L_self:
                    diverged = True
                    if prefer_s5_on_div:
                        return (
                            float(
                                _irls_huber_1d_lidar(
                                    s5_pool[m_s5_seg, dim], coord_ref, delta=0.008 * L_self, weights=w_s5_pool[m_s5_seg]
                                )
                            ),
                            True,
                        )
                    return (
                        float(
                            _irls_huber_1d_lidar(
                                wb_pool[m_seg, dim], coord_ref, delta=0.008 * L_self, weights=w_pool[m_seg]
                            )
                        ),
                        True,
                    )
                vals = np.concatenate([wb_pool[m_seg, dim], s5_pool[m_s5_seg, dim]])
                wts = np.concatenate([w_pool[m_seg], w_s5_pool[m_s5_seg] * (w_wb / max(w_s5, 1e-9))])
                return float(_irls_huber_1d_lidar(vals, coord_ref, delta=0.008 * L_self, weights=wts)), False
            if has_s5:
                return (
                    float(
                        _irls_huber_1d_lidar(
                            s5_pool[m_s5_seg, dim], coord_ref, delta=0.008 * L_self, weights=w_s5_pool[m_s5_seg]
                        )
                    ),
                    False,
                )
            if has_wb:
                return (
                    float(
                        _irls_huber_1d_lidar(
                            wb_pool[m_seg, dim], coord_ref, delta=0.008 * L_self, weights=w_pool[m_seg]
                        )
                    ),
                    False,
                )
            return coord_ref, False

        best_p = None
        best_m = float("inf")
        box_lim = (x0, x1, y0, y1)
        mdl_precomp: dict = _precomp if _precomp is not None else {}
        mdl_pts_eval = np.asarray(mdl_pts, dtype=float) if mdl_pts is not None else pts_arr
        if (
            mdl_pts is None
            and pts_arr.ndim == 2
            and pts_arr.shape[1] >= 3
            and height_m is not None
            and np.isfinite(height_m)
            and 0.0 < z_s5_sp < 0.65 * float(height_m)
        ):
            height_m_eval: float | None = float(z_s5_sp)
            z_split_eval: float | None = None
        else:
            height_m_eval = height_m
            z_split_eval = z_split
        dup_tol = 1e-5 * min(L_x, L_y)
        eval_dup_tol = 5e-4 * min(L_x, L_y)
        eval_seen_coords: list[tuple[float, float]] = []
        poly_scores = mdl_precomp.setdefault("poly_scores", {})
        mdl_precomp.setdefault("_refs", []).append((mdl_pts_eval, mdl_wb_3d, ray_bundle, trajectory_xy))
        h_eval_key = round(float(height_m_eval), 9) if (height_m_eval is not None and np.isfinite(height_m_eval)) else None
        z_eval_key = round(float(z_split_eval), 9) if (z_split_eval is not None and np.isfinite(z_split_eval)) else None
        fsv_eval_key = (
            round(float(free_space_violation_ratio), 9)
            if (free_space_violation_ratio is not None and np.isfinite(free_space_violation_ratio))
            else None
        )
        wb_id_key = id(mdl_wb_3d) if mdl_wb_3d is not None else 0
        wb_len_key = len(mdl_wb_3d) if mdl_wb_3d is not None else 0
        rb_id_key = id(ray_bundle) if ray_bundle is not None else 0
        traj_id_key = id(trajectory_xy) if trajectory_xy is not None else 0
        for vx_0 in top_vx:
            for vy_0 in top_vy:
                cand_coords: list[tuple[float, float]] = []
                seen_modes = set()
                mode_queue = [(False, False)]
                mq_idx = 0
                while mq_idx < len(mode_queue):
                    pref_x, pref_y = mode_queue[mq_idx]
                    mq_idx += 1
                    if (pref_x, pref_y) in seen_modes:
                        continue
                    seen_modes.add((pref_x, pref_y))
                    vx_ref, vy_ref = float(vx_0), float(vy_0)
                    div_x = False
                    div_y = False
                    for _ in range(2):
                        vx_ref, dx_f = _refine_step_axis(
                            0, vx_ref, abs(vy_ref - cy), L_x, L_y, dy_min, near_cy, s5_cy, pref_x
                        )
                        vy_ref, dy_f = _refine_step_axis(
                            1, vy_ref, abs(vx_ref - cx), L_y, L_x, dx_min, near_cx, s5_cx, pref_y
                        )
                        div_x = div_x or dx_f
                        div_y = div_y or dy_f
                    if (div_x or div_y) and (True, True) not in seen_modes and (True, True) not in mode_queue:
                        mode_queue.append((True, True))
                    if div_x and div_y:
                        for m_extra in ((True, False), (False, True)):
                            if m_extra not in seen_modes and m_extra not in mode_queue:
                                mode_queue.append(m_extra)
                    if all(abs(vx_ref - px) > dup_tol or abs(vy_ref - py) > dup_tol for px, py in cand_coords):
                        cand_coords.append((vx_ref, vy_ref))

                for vx_ref, vy_ref in cand_coords:
                    if abs(vx_ref - cx) < dx_min or abs(vy_ref - cy) < dy_min:
                        continue
                    if any(
                        abs(vx_ref - ex) <= eval_dup_tol and abs(vy_ref - ey) <= eval_dup_tol
                        for ex, ey in eval_seen_coords
                    ):
                        continue
                    eval_seen_coords.append((vx_ref, vy_ref))
                    cand_poly = _build_closed_l_poly(vx_ref, vy_ref)
                    poly_score_key = (
                        id(mdl_pts_eval),
                        len(mdl_pts_eval),
                        wb_id_key,
                        wb_len_key,
                        box_lim,
                        h_eval_key,
                        z_eval_key,
                        fsv_eval_key,
                        rb_id_key,
                        traj_id_key,
                        tuple(np.round(cand_poly.ravel(), 10).tolist()),
                    )
                    mdl_score = poly_scores.get(poly_score_key)
                    if mdl_score is None:
                        mdl_score = float(
                            compute_scale_invariant_polygon_mdl_bic(
                                mdl_pts_eval,
                                cand_poly,
                                height_m=height_m_eval,
                                free_space_violation_ratio=free_space_violation_ratio,
                                box_limits=box_lim,
                                ray_bundle=ray_bundle,
                                trajectory_xy=trajectory_xy,
                                z_split=z_split_eval,
                                wb_3d=mdl_wb_3d,
                                _precomp=mdl_precomp,
                            )
                        )
                        poly_scores[poly_score_key] = mdl_score
                    if mdl_score < best_m:
                        best_m = mdl_score
                        best_p = cand_poly
        if best_p is None and top_vx and top_vy:
            best_p = _build_closed_l_poly(top_vx[0], top_vy[0])
        return best_p, best_m

    # Strictly enforce the symmetric 2-axis structural step lower bound (height-bounded architectural scale L_arch):
    h_arch = (
        float(height_m)
        if (height_m is not None and np.isfinite(height_m) and float(height_m) > 1e-4)
        else (
            float(np.percentile(pts_arr[:, 2], 99.0) - np.percentile(pts_arr[:, 2], 1.0))
            if (pts_arr.ndim == 2 and pts_arr.shape[1] >= 3 and len(pts_arr) >= 10)
            else L_min
        )
    )
    L_arch = min(L_min, 0.85 * h_arch) if h_arch > 1e-4 else L_min
    dx_min_sym = max(delta_tail_x + 3.5 * sig_mad_x, 0.14 * L_arch)
    dy_min_sym = max(delta_tail_y + 3.5 * sig_mad_y, 0.14 * L_arch)
    best_poly, _best_mdl = _search_with_bounds(dx_min_sym, dy_min_sym)

    if best_poly is None:
        best_poly = _build_closed_l_poly(cx + sx * max(dx_min_sym, 0.25 * L_x), cy + sy * max(dy_min_sym, 0.25 * L_y))
    return best_poly


def validate_polygon_candidate_3d_mdl(
    poly_xy: np.ndarray,
    pts_3d: np.ndarray,
    wb_3d: np.ndarray,
    box_limits: tuple[float, float, float, float] | None = None,
    height_m: float = 2.4,
    z_split: float | None = None,
    trajectory_xy: np.ndarray | None = None,
    ray_bundle: OrientedRayBundle | None = None,
    _precomp: dict | None = None,
) -> tuple[bool, dict]:
    """Validate an orthogonal polygon candidate (N >= 6) by delegating directly to the
    4-term scale-invariant MDL/BIC objective compute_scale_invariant_polygon_mdl_bic."""
    if poly_xy is None:
        return False, {"reason": "none_poly", "mdl_gain": -1e9}
    poly = np.asarray(poly_xy, dtype=float)
    if poly.ndim != 2 or poly.shape[1] < 2 or len(poly) < 6 or len(poly) % 2 != 0:
        return False, {"reason": "invalid_vertex_count", "mdl_gain": -1e9}
    pts_eval = pts_3d if (pts_3d is not None and len(pts_3d) >= 10 and np.asarray(pts_3d).shape[1] >= 3) else wb_3d
    _j_mdl, info = compute_scale_invariant_polygon_mdl_bic(
        pts_eval,
        poly,
        height_m=height_m,
        box_limits=box_limits,
        ray_bundle=ray_bundle,
        trajectory_xy=trajectory_xy,
        z_split=z_split,
        wb_3d=wb_3d,
        return_details=True,
        _precomp=_precomp,
    )
    return bool(info.get("accept_m6", False)), info


def _solve_bayesian_4wall_side(
    wb_3d: np.ndarray,
    ax: int,
    sign: float,
    p_interior_bound: float,
    ortho_bounds: tuple[float, float],
    s_xy: float,
    dtof_s5: np.ndarray | None = None,
    *,
    ray_bundle: OrientedRayBundle | None = None,
    return_inner_drift_step: bool = False,
) -> float | tuple[float, float] | None:
    """Estimate a single Manhattan wall coordinate via Partition-of-Unity 2D (s_parallel, z)
    cell normalization (0.04 L_parallel,k x 0.04 H_k), bounded C^1 rational ray-carving penalty,
    and a 2-stage 1D first-wall potential solver U_k(d) with zero raw point-count thresholds."""
    s_xy = max(float(s_xy), 1e-4)
    o_lo, o_hi = float(ortho_bounds[0]), float(ortho_bounds[1])
    o_span = o_hi - o_lo
    s_ortho = max(0.5 * o_span, 1e-4)
    L_ortho = max(o_span, 1e-4)
    if o_span <= 1e-4 or len(wb_3d) == 0:
        return (None, 0.0) if return_inner_drift_step else None

    def _ret(val: float) -> float | tuple[float, float]:
        return (val, 0.0) if return_inner_drift_step else val

    z_wb_all = wb_3d[:, 2]
    z01 = float(np.percentile(z_wb_all, 1.0))
    z99 = float(np.percentile(z_wb_all, 99.0))
    z_sp = z99 - z01
    if z_sp <= 1e-4:
        return None
    if max(o_span / max(2.0 * s_xy, 1e-4), (2.0 * s_xy) / max(o_span, 1e-4)) <= 2.25:
        s_xy = min(s_xy, 0.90 * z_sp)

    pad_t = 0.03 * o_span
    t_lo_in, t_hi_in = o_lo + pad_t, o_hi - pad_t

    m_wb_o = (wb_3d[:, 1 - ax] >= o_lo - 0.06 * s_ortho) & (wb_3d[:, 1 - ax] <= o_hi + 0.06 * s_ortho)
    wb_sub = wb_3d[m_wb_o] if float(np.mean(m_wb_o)) >= 0.02 else wb_3d

    p_wb = sign * wb_sub[:, ax]
    p_p001 = float(np.percentile(p_wb, 0.1))
    p_p999 = float(np.percentile(p_wb, 99.9))
    p_lo_search = max(p_p001 - 0.06 * s_xy, p_interior_bound - 0.02 * s_xy)
    p_hi_search = p_p999 + 0.06 * s_xy
    if p_hi_search - p_lo_search < 0.05 * s_xy:
        return _ret(float(sign * np.percentile(p_wb, 99.0)))

    step = 0.005 * s_xy
    n_grid = max(12, int(round((p_hi_search - p_lo_search) / max(step, 1e-6))) + 1)
    grid = np.linspace(p_lo_search, p_hi_search, n_grid)

    m_ev = (
        (sign * wb_3d[:, ax] >= p_lo_search)
        & (sign * wb_3d[:, ax] <= p_hi_search)
        & (wb_3d[:, 1 - ax] >= t_lo_in)
        & (wb_3d[:, 1 - ax] <= t_hi_in)
        & (wb_3d[:, 2] >= z01)
        & (wb_3d[:, 2] <= z99)
    )
    if not np.any(m_ev):
        b_par_fb = np.clip(((wb_sub[:, 1 - ax] - o_lo) / max(0.04 * L_ortho, 1e-6)).astype(np.int32), 0, 24)
        b_z_fb = np.clip(((wb_sub[:, 2] - z01) / max(0.04 * z_sp, 1e-6)).astype(np.int32), 0, 24)
        b_idx_fb = b_par_fb * 25 + b_z_fb
        w_tilde_fb = 1.0 / np.maximum(np.bincount(b_idx_fb, minlength=625)[b_idx_fb].astype(float), 1.0)
        kde_fb = _eval_continuous_kde_1d(p_wb, grid, bandwidth=0.0125 * s_xy, window_scale=0.035 * s_xy, weights=w_tilde_fb)
        if len(kde_fb) and float(np.max(kde_fb)) > 0.0:
            return _ret(float(sign * float(grid[int(np.argmax(kde_fb))])))
        return _ret(float(sign * np.percentile(p_wb, 99.0)))

    ev = wb_3d[m_ev]
    p_ev = sign * ev[:, ax]
    t_ev = ev[:, 1 - ax]
    z_ev = ev[:, 2]
    zn_ev = (z_ev - z01) / z_sp

    # Partition-of-Unity 2D cell normalization on (Delta s_parallel x Delta z) = (0.04 L_parallel,k x 0.04 H_k)
    L_par_k = max(t_hi_in - t_lo_in, 1e-3)
    H_k = max(z_sp, 1e-3)
    delta_s_par = max(0.04 * L_par_k, 1e-6)
    delta_z_cell = max(0.04 * H_k, 1e-6)
    n_bins_par = 25
    n_bins_z = 25
    n_cells_2d = n_bins_par * n_bins_z
    b_par_ev = np.clip(((t_ev - t_lo_in) / delta_s_par).astype(np.int32), 0, n_bins_par - 1)
    b_z_ev = np.clip(((z_ev - z01) / delta_z_cell).astype(np.int32), 0, n_bins_z - 1)
    b_idx_ev = b_par_ev * n_bins_z + b_z_ev
    w_raw_ev = np.ones(len(p_ev), dtype=float)
    cell_w_sum_ev = np.bincount(b_idx_ev, weights=w_raw_ev, minlength=n_cells_2d)
    w_tilde_ev = w_raw_ev / np.maximum(cell_w_sum_ev[b_idx_ev], 1e-12)
    n_occ_cells_wall = max(float(np.count_nonzero(cell_w_sum_ev > 0)), 1.0)
    if n_occ_cells_wall / float(n_cells_2d) < 0.015:
        b_par_fb = np.clip(((wb_sub[:, 1 - ax] - o_lo) / max(0.04 * L_ortho, 1e-6)).astype(np.int32), 0, 24)
        b_z_fb = np.clip(((wb_sub[:, 2] - z01) / max(0.04 * z_sp, 1e-6)).astype(np.int32), 0, 24)
        b_idx_fb = b_par_fb * 25 + b_z_fb
        w_tilde_fb = 1.0 / np.maximum(np.bincount(b_idx_fb, minlength=625)[b_idx_fb].astype(float), 1.0)
        kde_fb = _eval_continuous_kde_1d(p_wb, grid, bandwidth=0.0125 * s_xy, window_scale=0.035 * s_xy, weights=w_tilde_fb)
        if len(kde_fb) and float(np.max(kde_fb)) > 0.0:
            return _ret(float(sign * float(grid[int(np.argmax(kde_fb))])))
        return _ret(float(sign * np.percentile(p_wb, 99.0)))

    kde = _eval_continuous_kde_1d(p_ev, grid, bandwidth=0.0125 * s_xy, window_scale=0.035 * s_xy, weights=w_tilde_ev)
    max_kde = float(np.max(kde)) if len(kde) else 0.0
    if max_kde <= 0.0:
        return _ret(float(sign * np.percentile(p_ev, 99.0)))

    m_up_ev = (zn_ev >= 0.38) & (zn_ev <= 0.72)
    f_up_ev = float(np.sum(w_tilde_ev[m_up_ev])) / n_occ_cells_wall
    if f_up_ev < 0.05:
        m_up_ev = zn_ev >= 0.45
        f_up_ev = float(np.sum(w_tilde_ev[m_up_ev])) / n_occ_cells_wall
    kde_up = (
        _eval_continuous_kde_1d(
            p_ev[m_up_ev],
            grid,
            bandwidth=0.010 * s_xy,
            window_scale=0.025 * s_xy,
            weights=w_tilde_ev[m_up_ev],
        )
        if f_up_ev >= 0.05 and np.any(m_up_ev)
        else None
    )
    max_kde_up = float(np.max(kde_up)) if (kde_up is not None and len(kde_up)) else 0.0

    cand_raw: list[tuple[float, float]] = []
    for i in range(1, len(kde) - 1):
        if kde[i] >= kde[i - 1] and kde[i] >= kde[i + 1] and kde[i] >= 0.12 * max_kde:
            cand_raw.append((float(grid[i]), float(kde[i]) / max_kde))
    if kde_up is not None and max_kde_up > 0.0:
        for i in range(1, len(kde_up) - 1):
            if (
                kde_up[i] >= kde_up[i - 1]
                and kde_up[i] >= kde_up[i + 1]
                and kde_up[i] >= 0.14 * max_kde_up
                and kde[i] >= 0.05 * max_kde
            ):
                cand_raw.append((float(grid[i]), 0.85 * float(kde_up[i]) / max_kde_up))

    lo_cands_kept: list[float] = []
    for _pass_idx, (_za, _zb) in enumerate(((0.10, 0.30), (0.12, 0.38))):
        m_lo_ev = (zn_ev >= _za) & (zn_ev <= _zb)
        if np.any(m_lo_ev) and float(np.sum(w_tilde_ev[m_lo_ev])) / n_occ_cells_wall >= 0.02:
            kde_lo = _eval_continuous_kde_1d(
                p_ev[m_lo_ev],
                grid,
                bandwidth=0.010 * s_xy,
                window_scale=0.025 * s_xy,
                weights=w_tilde_ev[m_lo_ev],
            )
            max_kde_lo = float(np.max(kde_lo)) if len(kde_lo) else 0.0
            if max_kde_lo > 0.0:
                for i in range(1, len(kde_lo) - 1):
                    if (
                        kde_lo[i] >= kde_lo[i - 1]
                        and kde_lo[i] >= kde_lo[i + 1]
                        and kde_lo[i] >= 0.18 * max_kde_lo
                    ):
                        pos_lo = float(grid[i])
                        if _pass_idx > 0 and any(
                            abs(pos_lo - lc) <= 1.8 * 0.024 * s_xy for lc in lo_cands_kept
                        ):
                            continue
                        m_pk_lo = m_lo_ev & (np.abs(p_ev - grid[i]) <= 0.028 * s_xy)
                        if (
                            np.any(m_pk_lo)
                            and float(np.sum(w_tilde_ev[m_pk_lo])) / n_occ_cells_wall >= 0.008
                            and (
                                float(np.percentile(t_ev[m_pk_lo], 92.0) - np.percentile(t_ev[m_pk_lo], 8.0))
                                / max(o_span, 1e-6)
                            )
                            >= 0.54
                        ):
                            cand_raw.append((pos_lo, 0.78 * float(kde_lo[i]) / max_kde_lo))
                            lo_cands_kept.append(pos_lo)

    s5_p, s5_t, s5_z, s5_horiz_mask = None, None, None, None
    if dtof_s5 is not None and len(dtof_s5) > 0:
        s5_side = dtof_s5
        if s5_side.shape[1] >= 6:
            r_xy_norm = np.linalg.norm(s5_side[:, 3:5], axis=1)
            r_xy_ref = max(float(np.median(r_xy_norm)), 1e-6)
            m_dir = (r_xy_norm >= 0.35 * r_xy_ref) & ((sign * s5_side[:, 3 + ax]) >= 0.72 * r_xy_norm)
            s5_side = s5_side[m_dir]
        m_s5_o = (
            (s5_side[:, 1 - ax] >= o_lo - 0.05 * L_ortho)
            & (s5_side[:, 1 - ax] <= o_hi + 0.05 * L_ortho)
            & ((sign * s5_side[:, ax]) >= p_interior_bound - 0.05 * s_xy)
        )
        s5_side = s5_side[m_s5_o]
        if len(s5_side) > 0:
            s5_p = sign * s5_side[:, ax]
            s5_t = s5_side[:, 1 - ax]
            s5_z = s5_side[:, 2]
            if s5_side.shape[1] >= 6:
                r3_norm = np.maximum(np.linalg.norm(s5_side[:, 3:6], axis=1), 1e-6)
                s5_horiz_mask = np.abs(s5_side[:, 5]) <= 0.22 * r3_norm
            else:
                s5_horiz_mask = np.ones(len(s5_side), dtype=bool)

    rb_p, rb_t, rb_z, rb_w, rb_d_obs = None, None, None, None, None
    if ray_bundle is not None and len(ray_bundle.hits_3d) > 0:
        rb_key = (
            id(ray_bundle.hits_3d),
            id(ray_bundle.origins_3d),
            id(ray_bundle.statuses),
            id(ray_bundle.inc_cos),
            id(ray_bundle.semantic_class),
        )
        rb_cached = getattr(ray_bundle, "_cached_arrays", None)
        if isinstance(rb_cached, tuple) and len(rb_cached) == 2 and rb_cached[0] == rb_key:
            rb_hits, rb_origs, rb_stat, rb_inc, rb_sem, d_vec, d_xy, d_obs_all = rb_cached[1]
        else:
            rb_hits = np.asarray(ray_bundle.hits_3d, dtype=float)
            rb_origs = np.asarray(ray_bundle.origins_3d, dtype=float)
            rb_stat = np.asarray(ray_bundle.statuses, dtype=np.int32)
            rb_inc = (
                np.asarray(ray_bundle.inc_cos, dtype=float)
                if ray_bundle.inc_cos is not None
                else np.ones(len(rb_hits), dtype=float)
            )
            rb_sem = (
                np.asarray(ray_bundle.semantic_class, dtype=np.int32)
                if ray_bundle.semantic_class is not None
                else None
            )
            if rb_hits.ndim == 2 and rb_hits.shape[1] >= 3 and len(rb_origs) == len(rb_hits):
                d_vec = rb_hits - rb_origs
                d_xy = np.linalg.norm(d_vec[:, :2], axis=1)
                d_obs_all = np.linalg.norm(d_vec, axis=1)
                try:
                    ray_bundle._cached_arrays = (
                        rb_key,
                        (rb_hits, rb_origs, rb_stat, rb_inc, rb_sem, d_vec, d_xy, d_obs_all),
                    )
                except Exception:
                    pass
            else:
                d_vec = None
                d_xy = None
                d_obs_all = None
        if d_vec is not None:
            m_rb = (
                np.isin(rb_stat, [5, 6, 9, 15])
                & (rb_hits[:, 1 - ax] >= o_lo - 0.05 * L_ortho)
                & (rb_hits[:, 1 - ax] <= o_hi + 0.05 * L_ortho)
                & (rb_hits[:, 2] >= z01 - 0.05 * z_sp)
                & (rb_hits[:, 2] <= z99 + 0.05 * z_sp)
                & ((sign * rb_hits[:, ax]) >= p_interior_bound - 0.05 * s_xy)
                & ((sign * rb_hits[:, ax]) <= p_hi_search)
                & ((d_xy < 1e-6) | ((sign * d_vec[:, ax]) >= 0.45 * d_xy))
            )
            if rb_sem is not None:
                m_rb &= (rb_sem != RAY_SEM_MIRROR_GLASS) & (rb_sem != RAY_SEM_OPEN_PORTAL)
            if np.any(m_rb):
                rb_p = sign * rb_hits[m_rb, ax]
                rb_t = rb_hits[m_rb, 1 - ax]
                rb_z = rb_hits[m_rb, 2]
                rb_d_obs = np.maximum(d_obs_all[m_rb], 0.15 * s_xy)
                st_sub = rb_stat[m_rb]
                st_w = np.where(st_sub == 5, 1.0, np.where(st_sub == 6, 0.75, 0.50))
                rb_w = st_w * np.clip(rb_inc[m_rb], 0.20, 1.0)
                if s5_p is None and dtof_s5 is None:
                    m_rb_s5 = st_sub == 5
                    if np.any(m_rb_s5):
                        s5_p = rb_p[m_rb_s5]
                        s5_t = rb_t[m_rb_s5]
                        s5_z = rb_z[m_rb_s5]
                        s5_horiz_mask = np.ones(len(s5_p), dtype=bool)

    w_tilde_s5 = None
    n_occ_s5_cells = 0.0
    f_s5_wall = 0.0
    if s5_p is not None and s5_t is not None and s5_z is not None and len(s5_p) > 0:
        b_par_s5 = np.clip(((s5_t - t_lo_in) / delta_s_par).astype(np.int32), 0, n_bins_par - 1)
        b_z_s5 = np.clip(((s5_z - z01) / delta_z_cell).astype(np.int32), 0, n_bins_z - 1)
        b_idx_s5 = b_par_s5 * n_bins_z + b_z_s5
        cell_w_sum_s5 = np.bincount(b_idx_s5, minlength=n_cells_2d).astype(float)
        w_tilde_s5 = 1.0 / np.maximum(cell_w_sum_s5[b_idx_s5], 1.0)
        n_occ_s5_cells = float(np.count_nonzero(cell_w_sum_s5 > 0))
        f_s5_wall = n_occ_s5_cells / max(n_occ_cells_wall, 1.0)
        if s5_horiz_mask is None:
            s5_horiz_mask = np.ones(len(s5_p), dtype=bool)
        zn_s5_all = (s5_z - z01) / z_sp
        m_s5_h_in = (
            (s5_t >= o_lo + 0.12 * o_span)
            & (s5_t <= o_hi - 0.12 * o_span)
            & (zn_s5_all >= 0.38)
            & (zn_s5_all <= 0.72)
            & s5_horiz_mask
        )
        if np.any(m_s5_h_in) and (float(np.sum(w_tilde_s5[m_s5_h_in])) / max(n_occ_cells_wall, 1.0)) >= 0.015:
            kde_s5_h = _eval_continuous_kde_1d(
                s5_p[m_s5_h_in],
                grid,
                bandwidth=0.010 * s_xy,
                window_scale=0.025 * s_xy,
                weights=w_tilde_s5[m_s5_h_in],
            )
            max_kde_s5 = float(np.max(kde_s5_h)) if len(kde_s5_h) else 0.0
            if max_kde_s5 > 0.0:
                for i in range(1, len(kde_s5_h) - 1):
                    if (
                        kde_s5_h[i] >= kde_s5_h[i - 1]
                        and kde_s5_h[i] >= kde_s5_h[i + 1]
                        and kde_s5_h[i] >= 0.20 * max_kde_s5
                    ):
                        cand_raw.append((float(grid[i]), 0.90 * float(kde_s5_h[i]) / max_kde_s5))

    if not cand_raw:
        cand_raw.append((float(grid[int(np.argmax(kde))]), 1.0))

    p_mode_kde = float(grid[int(np.argmax(kde))])
    inl_mad = p_ev[np.abs(p_ev - p_mode_kde) <= 0.020 * s_xy]
    sigma_mad_wall = (
        1.4826 * float(np.median(np.abs(inl_mad - float(np.median(inl_mad)))))
        if len(inl_mad) > 1
        else 0.008 * s_xy
    )
    sigma_mad_wall = float(np.clip(sigma_mad_wall, 0.002 * s_xy, 0.012 * s_xy))
    sigma_p = 0.024 * s_xy
    cand_sep = min(1.5 * sigma_p, 0.024 * s_xy)
    cand_raw.sort(key=lambda x: -x[1])
    cands_kept: list[float] = []
    for pos_c, _w_c in cand_raw:
        if all(abs(pos_c - existing) > cand_sep for existing in cands_kept):
            cands_kept.append(pos_c)
    cands = sorted(cands_kept)

    d_obs_ev = np.maximum(np.abs(p_ev - p_interior_bound), 0.15 * s_xy)
    sigma_r_ev = np.maximum(sigma_mad_wall, 0.012 * d_obs_ev)

    m_carve_ev = (zn_ev >= 0.35) & (zn_ev <= 0.85)
    if float(np.sum(w_tilde_ev[m_carve_ev])) / n_occ_cells_wall < 0.02:
        m_carve_ev = np.ones(len(p_ev), dtype=bool)
    ev_carve_p = p_ev[m_carve_ev]
    ev_carve_t = t_ev[m_carve_ev]
    ev_carve_z = z_ev[m_carve_ev]
    ev_carve_w = np.ones(len(ev_carve_p), dtype=float)
    ev_carve_d_obs = np.maximum(np.abs(ev_carve_p - p_interior_bound), 0.15 * s_xy)

    if rb_p is not None and rb_t is not None and rb_z is not None and rb_w is not None and rb_d_obs is not None:
        carve_p = np.concatenate([ev_carve_p, rb_p])
        carve_t = np.concatenate([ev_carve_t, rb_t])
        carve_z = np.concatenate([ev_carve_z, rb_z])
        carve_w_raw = np.concatenate([ev_carve_w, rb_w])
        carve_d_obs = np.concatenate([ev_carve_d_obs, rb_d_obs])
    elif s5_p is not None and s5_t is not None and s5_z is not None and len(s5_p) > 0:
        s5_d_obs = np.maximum(np.abs(s5_p - p_interior_bound), 0.15 * s_xy)
        carve_p = np.concatenate([ev_carve_p, s5_p])
        carve_t = np.concatenate([ev_carve_t, s5_t])
        carve_z = np.concatenate([ev_carve_z, s5_z])
        carve_w_raw = np.concatenate([ev_carve_w, np.ones(len(s5_p), dtype=float)])
        carve_d_obs = np.concatenate([ev_carve_d_obs, s5_d_obs])
    else:
        carve_p = ev_carve_p
        carve_t = ev_carve_t
        carve_z = ev_carve_z
        carve_w_raw = ev_carve_w
        carve_d_obs = ev_carve_d_obs

    b_par_c = np.clip(((carve_t - t_lo_in) / delta_s_par).astype(np.int32), 0, n_bins_par - 1)
    b_z_c = np.clip(((carve_z - z01) / delta_z_cell).astype(np.int32), 0, n_bins_z - 1)
    b_idx_c = b_par_c * n_bins_z + b_z_c
    cell_w_sum_c = np.bincount(b_idx_c, weights=carve_w_raw, minlength=n_cells_2d)
    w_tilde_carve = carve_w_raw / np.maximum(cell_w_sum_c[b_idx_c], 1e-12)
    sigma_r_carve = np.maximum(sigma_mad_wall, 0.012 * carve_d_obs)
    carve_thresh_p = carve_p - 1.5 * sigma_r_carve
    lambda_carve = 0.45

    def _eval_u_k_scalar(d_val: float) -> float:
        z_wall = (p_ev - d_val) / sigma_r_ev
        s_wall = float(np.sum(w_tilde_ev * np.exp(-0.5 * z_wall * z_wall)))
        if s5_p is not None and w_tilde_s5 is not None and len(s5_p) > 0:
            z_s5 = (s5_p - d_val) / sigma_p
            s_wall += 0.35 * float(np.sum(w_tilde_s5 * np.exp(-0.5 * z_s5 * z_s5)))
        m_cv = carve_thresh_p > d_val
        if np.any(m_cv):
            u_carve_arg = (carve_p[m_cv] - d_val) / sigma_r_carve[m_cv]
            c_pen = float(np.sum(w_tilde_carve[m_cv] * smooth_rational_carve_penalty(u_carve_arg)))
        else:
            c_pen = 0.0
        return s_wall - lambda_carve * c_pen

    n_t = 12
    te = np.linspace(t_lo_in, t_hi_in, n_t + 1)
    t_centers = 0.5 * (te[:-1] + te[1:])
    col_idx = np.argmin(np.abs(t_ev[:, None] - t_centers[None, :]), axis=1)
    row_idx = np.where(zn_ev < 0.35, 0, np.where(zn_ev < 0.65, 1, 2))
    cell_id = col_idx * 3 + row_idx

    n_cell_ref = max(float(len(p_ev)) / float(n_t * 3), 1e-6)
    tau_rel = 0.08
    cell_p = [p_ev[cell_id == cid] for cid in range(n_t * 3)]

    col_s5_outer: list[float | None] = [None] * n_t
    m_s5_col: list[np.ndarray | None] = [None] * n_t
    n_s5_col_ref = max(float(len(s5_p)) / float(n_t), 1e-6) if (s5_p is not None and len(s5_p) > 0) else 1.0
    if s5_p is not None and s5_t is not None and s5_z is not None and f_s5_wall >= 0.12:
        zn_s5 = np.clip((s5_z - z01) / z_sp, 0.0, 1.0)
        s5_col_arr = np.argmin(np.abs(s5_t[:, None] - t_centers[None, :]), axis=1)
        m_s5_valid = (s5_t >= t_lo_in) & (s5_t <= t_hi_in)
        for i in range(n_t):
            m_ci = m_s5_valid & (s5_col_arr == i)
            m_ci_up = m_ci & (zn_s5 >= 0.45)
            if not np.any(m_ci_up) or float(np.sum(w_tilde_s5[m_ci_up])) / max(n_occ_cells_wall, 1.0) < (0.08 / float(n_t)):
                continue
            c_out = float(np.median(s5_p[m_ci_up]))
            col_s5_outer[i] = c_out
            m_s5_col[i] = m_ci_up & (np.abs(s5_p - c_out) <= 2.0 * sigma_p)

    e_all = np.zeros((len(cands), n_t, 3), dtype=float)
    for idx_c, p_c in enumerate(cands):
        for i in range(n_t):
            p_target = p_c
            for j in range(3):
                pc_arr = cell_p[i * 3 + j]
                n_cell = len(pc_arr)
                if n_cell == 0:
                    continue
                res = pc_arr - p_target
                m_loc = np.abs(res) <= 2.0 * sigma_p
                if not np.any(m_loc):
                    continue
                r_loc = res[m_loc]
                sw = float(np.sum(np.exp(-0.5 * (r_loc / sigma_p) ** 2)))
                if sw / float(n_cell) >= 0.04:
                    inl_c = r_loc[np.abs(r_loc) <= 0.032 * s_xy]
                    mad = (
                        float(np.median(np.abs(inl_c - float(np.median(inl_c)))))
                        if len(inl_c) > 1
                        else 0.008 * s_xy
                    )
                    phi_flat = float(
                        np.exp(-0.5 * (max(0.0, mad - 0.012 * s_xy) / (0.010 * s_xy)) ** 2)
                    )
                    rho_cell = float(n_cell) / n_cell_ref
                    e_all[idx_c, i, j] = ((sw / n_cell_ref) / (rho_cell + tau_rel)) * phi_flat
            if m_s5_col[i] is not None and s5_p is not None and max(e_all[idx_c, i, 0], e_all[idx_c, i, 1]) >= 0.15:
                p_s5_c = s5_p[m_s5_col[i]]
                if len(p_s5_c) > 0:
                    sw_s5 = float(np.sum(np.exp(-0.5 * ((p_s5_c - p_target) / sigma_p) ** 2)))
                    rho_s5_c = float(len(p_s5_c)) / n_s5_col_ref
                    s5_score = (sw_s5 / n_s5_col_ref) / (rho_s5_c + 0.15)
                    e_all[idx_c, i, 2] = max(e_all[idx_c, i, 2], s5_score)

    ell = 0.5 * (e_all[:, :, 0] + e_all[:, :, 1])
    upp = e_all[:, :, 2].copy()
    n_cands = len(cands)
    for q in range(n_cands):
        for i in range(n_t):
            s5_out_i = col_s5_outer[i]
            if s5_out_i is not None and abs(cands[q] - s5_out_i) <= 1.5 * sigma_p:
                deeper_real_upper = False
                for p in range(q + 1, n_cands):
                    if upp[p, i] >= 0.22 and cands[p] <= s5_out_i + 1.5 * sigma_p:
                        deeper_real_upper = True
                        break
                if not deeper_real_upper:
                    upp[q, i] = max(upp[q, i], 0.45 * min(e_all[q, i, 0], e_all[q, i, 1]))
    e_all[:, :, 2] = upp

    wall_has_high = float(np.max(upp)) >= 0.20
    v_col = (
        np.cbrt(e_all[:, :, 0] * e_all[:, :, 1] * upp)
        if wall_has_high
        else np.sqrt(e_all[:, :, 0] * e_all[:, :, 1])
    )
    step_gain_mat = np.zeros((n_cands, n_cands), dtype=float)
    dp_min_baseboard = 0.012 * s_xy
    dp_max_baseboard = 0.032 * s_xy
    if wall_has_high:
        for q in range(n_cands):
            for p in range(q + 1, n_cands):
                dp_qp = cands[p] - cands[q]
                if dp_min_baseboard <= dp_qp <= dp_max_baseboard:
                    m_step = (ell[q] >= 0.25) & (upp[p] >= 0.25) & (upp[p] > upp[q])
                    if (
                        float(np.mean(m_step)) >= (1.0 / 3.0)
                        and float(np.ptp(np.where(m_step)[0])) >= (2.0 / 3.0) * float(n_t)
                        and float(np.mean(v_col[p])) >= 0.045
                    ):
                        step_gain_mat[q, p] = 1.0
                        v_step = np.cbrt(
                            np.maximum(e_all[p, :, 0], e_all[q, :, 0])
                            * np.maximum(e_all[p, :, 1], e_all[q, :, 1])
                            * upp[p]
                        )
                        v_col[p] = np.maximum(v_col[p], np.where(m_step, v_step, 0.0))

    c_bilat = np.sqrt(v_col[:, 0] * v_col[:, n_t - 1])
    psi_plumb = np.clip((np.sum(v_col, axis=1) / (np.sum(upp, axis=1) + 0.35)) / 0.63, 0.0, 1.0)

    def _span_ratio_if_supported(mask: np.ndarray, min_occ_frac: float = 0.01) -> float:
        if np.any(mask) and float(np.sum(w_tilde_ev[mask])) / n_occ_cells_wall >= min_occ_frac:
            return float(np.percentile(t_ev[mask], 92.0) - np.percentile(t_ev[mask], 8.0)) / max(o_span, 1e-6)
        return 0.0

    def _rss_monotone_step(arr: np.ndarray, ks: int) -> float:
        left = arr[:ks]
        right = arr[ks:]
        mu1 = float(np.mean(left))
        mu2 = float(np.mean(right))
        if mu1 > mu2:
            diff = arr - float(np.mean(arr))
            return float(np.dot(diff, diff))
        d1 = left - mu1
        d2 = right - mu2
        return float(np.dot(d1, d1) + np.dot(d2, d2))

    span_lo_c = np.zeros(n_cands, dtype=float)
    span_mid_c = np.zeros(n_cands, dtype=float)
    span_up_c = np.zeros(n_cands, dtype=float)
    f_top_c = np.zeros(n_cands, dtype=float)
    f_lo_c = np.zeros(n_cands, dtype=float)
    f_in_up_c = np.zeros(n_cands, dtype=float)
    f_s5_h_c = np.zeros(n_cands, dtype=float)
    zn_s5_arr = (s5_z - z01) / z_sp if (s5_z is not None and len(s5_z) > 0) else None
    for q in range(n_cands):
        m_qb = np.abs(p_ev - cands[q]) <= 1.5 * sigma_p
        m_ql = m_qb & (zn_ev < 0.35)
        m_qm = m_qb & (zn_ev >= 0.35) & (zn_ev < 0.68)
        m_qu = m_qb & (zn_ev >= 0.45)
        m_qt = m_qb & (zn_ev >= 0.68)
        f_lo_c[q] = float(np.sum(w_tilde_ev[m_ql])) / n_occ_cells_wall
        um_q = float(np.sum(w_tilde_ev[m_qm]))
        ut_q = float(np.sum(w_tilde_ev[m_qt]))
        f_top_c[q] = ut_q / max(um_q + ut_q, 1e-9)
        span_lo_c[q] = _span_ratio_if_supported(m_ql)
        span_mid_c[q] = _span_ratio_if_supported(m_qm)
        span_up_c[q] = _span_ratio_if_supported(m_qu)
        m_qu_in = m_qu & (t_ev >= o_lo + 0.18 * o_span) & (t_ev <= o_hi - 0.18 * o_span)
        f_in_up_c[q] = float(np.sum(w_tilde_ev[m_qu_in])) / n_occ_cells_wall
        if s5_p is not None and s5_t is not None and zn_s5_arr is not None and s5_horiz_mask is not None and w_tilde_s5 is not None and n_occ_s5_cells > 0.0:
            m_s5_q = (
                (np.abs(s5_p - cands[q]) <= 1.5 * sigma_p)
                & (s5_t >= o_lo + 0.12 * o_span)
                & (s5_t <= o_hi - 0.12 * o_span)
                & (zn_s5_arr >= 0.38)
                & (zn_s5_arr <= 0.72)
                & s5_horiz_mask
            )
            f_s5_h_c[q] = float(np.sum(w_tilde_s5[m_s5_q])) / n_occ_s5_cells
    max_f_in = float(np.max(f_in_up_c)) if n_cands > 0 else 0.0
    max_f_s5h = float(np.max(f_s5_h_c)) if n_cands > 0 else 0.0
    r_in_up_c = f_in_up_c / max(max_f_in, 1e-9)
    r_s5_h_c = f_s5_h_c / max(max_f_s5h, 1e-9)
    has_s5_support = bool(f_s5_wall >= 0.12 and (max_f_s5h * f_s5_wall) >= 0.045)

    valid_s5_cols = [i for i in range(n_t) if col_s5_outer[i] is not None and np.isfinite(col_s5_outer[i])]
    p_s5_shell = (
        float(np.median([col_s5_outer[i] for i in valid_s5_cols]))
        if float(len(valid_s5_cols)) >= (1.0 / 3.0) * float(n_t)
        else None
    )

    is_opaque_wall = np.zeros(n_cands, dtype=bool)
    for q in range(n_cands):
        if (
            (
                f_in_up_c[q] >= 0.015
                and r_in_up_c[q] >= (0.05 if has_s5_support else 0.15)
                and (
                    (span_mid_c[q] >= 0.48 and span_up_c[q] >= 0.48)
                    or (
                        has_s5_support
                        and r_s5_h_c[q] >= 0.52
                        and span_mid_c[q] >= 0.32
                        and span_up_c[q] >= 0.35
                        and f_top_c[q] <= 0.32
                        and float(np.mean(v_col[q])) >= 0.10
                    )
                    or (
                        not has_s5_support
                        and psi_plumb[q] >= 0.65
                        and int(np.sum((upp[q] >= 0.65) & (v_col[q] >= 0.45))) >= max(3, n_t // 3)
                    )
                )
            )
            or (
                not has_s5_support
                and c_bilat[q] >= 0.65
                and span_mid_c[q] >= 0.70
                and span_up_c[q] >= 0.70
                and psi_plumb[q] >= 0.65
            )
        ) and (not has_s5_support or r_s5_h_c[q] >= 0.25):
            is_opaque_wall[q] = True

    u_k_cands = np.array([_eval_u_k_scalar(cands[q]) / n_occ_cells_wall for q in range(n_cands)], dtype=float)

    def _is_continuous_z_flared_pair(q_idx: int, p_idx: int) -> bool:
        """Detect outer Z-tilted neural depth flare sloping monotonically outward from plumb inner wall q_idx."""
        dp_qp = cands[p_idx] - cands[q_idx]
        if dp_qp <= 0.5 * sigma_p or dp_qp > max(3.5 * sigma_p, 0.18 * z_sp):
            return False
        p_band_hi = (
            cands[p_idx] + 3.0 * sigma_p
            if (p_idx == n_cands - 1)
            else min(
                cands[p_idx] + 3.0 * sigma_p,
                max(cands[p_idx] + 1.5 * sigma_p, 0.5 * (cands[p_idx] + cands[p_idx + 1])),
            )
        )
        m_band_qp = (p_ev >= cands[q_idx] - 1.5 * sigma_p) & (p_ev <= p_band_hi)
        sp_lo_tc = span_lo_c[q_idx]
        sp_band_mid = _span_ratio_if_supported(m_band_qp & (zn_ev >= 0.35) & (zn_ev < 0.68))
        sp_band_up = _span_ratio_if_supported(m_band_qp & (zn_ev >= 0.45))
        is_shallow_tilt_chain = (
            psi_plumb[q_idx] >= 0.92
            and span_mid_c[q_idx] >= 0.75
            and span_up_c[q_idx] >= 0.75
        )
        is_steep_tilt_chain = (
            psi_plumb[q_idx] >= 0.88
            and sp_lo_tc >= 0.65
            and sp_band_mid >= 0.72
            and sp_band_up >= 0.72
        )
        is_full_wall_tilt_chain = bool(
            (is_shallow_tilt_chain or is_steep_tilt_chain)
            and f_lo_c[q_idx] >= 0.12
            and f_lo_c[p_idx] <= 0.70 * f_lo_c[q_idx]
            and f_top_c[p_idx] >= max(0.28, 2.0 * f_top_c[q_idx])
            and all(
                f_lo_c[m - 1] > f_lo_c[m] and f_top_c[m - 1] < f_top_c[m]
                for m in range(q_idx + 1, p_idx + 1)
            )
        )
        if f_lo_c[q_idx] < 0.012 or (
            f_lo_c[p_idx] > 0.35 * f_lo_c[q_idx] and not is_full_wall_tilt_chain
        ):
            return False
        if not is_full_wall_tilt_chain and any(
            (
                (
                    f_lo_c[m] >= 0.06
                    and f_lo_c[m] > 0.35 * f_lo_c[q_idx]
                    and psi_plumb[m] >= 0.70
                    and span_up_c[m] >= 0.50
                    and not (
                        (cands[m] - cands[q_idx]) <= 1.5 * sigma_p
                        and f_lo_c[m] < f_lo_c[q_idx]
                        and psi_plumb[m] < psi_plumb[q_idx]
                    )
                )
                or (
                    is_opaque_wall[m]
                    and r_s5_h_c[m] >= 0.85
                    and r_in_up_c[m] >= 0.70
                    and f_top_c[m] <= 0.25
                    and psi_plumb[m] >= 0.50
                )
            )
            for m in range(q_idx + 1, p_idx)
        ):
            return False
        if span_mid_c[q_idx] < 0.42 or span_up_c[q_idx] < 0.35:
            # A steep conical flare can shift completely out of cands[q_idx]'s mid/upper band;
            # accept only when lower-band span covers the wall and top mass drifted outward.
            m_q_lo = (np.abs(p_ev - cands[q_idx]) <= 1.5 * sigma_p) & (zn_ev < 0.40)
            proj_dil_qp = _proj_dilution(dp_qp, sigma_p)
            if not np.any(m_q_lo) or f_lo_c[q_idx] < 0.08 * proj_dil_qp or f_top_c[p_idx] < 0.20:
                return False
            sp_q_lo = float(np.percentile(t_ev[m_q_lo], 92.0) - np.percentile(t_ev[m_q_lo], 8.0)) / max(o_span, 1e-6)
            if sp_q_lo < 0.45:
                return False
        z_edges = (0.12, 0.26, 0.40, 0.54, 0.68, 0.82)
        n_strata = len(z_edges) - 1
        bp_arr = np.zeros(n_strata, dtype=float)
        z_mid = np.zeros(n_strata, dtype=float)
        st_spans = np.zeros(n_strata, dtype=float)
        for k_s in range(n_strata):
            z_a, z_b = z_edges[k_s], z_edges[k_s + 1]
            z_mid[k_s] = 0.5 * (z_a + z_b)
            m_st = m_band_qp & (zn_ev >= z_a) & (zn_ev < z_b)
            if not np.any(m_st):
                return False
            if float(np.sum(w_tilde_ev[m_st])) < 0.006 * n_occ_cells_wall:
                return False
            t_st = t_ev[m_st]
            st_sp = float(np.percentile(t_st, 92.0) - np.percentile(t_st, 8.0))
            min_sp_req = (0.24 if k_s in (0, n_strata - 1) else 0.35) * o_span
            if st_sp < min_sp_req:
                return False
            st_spans[k_s] = st_sp / max(o_span, 1e-6)
            bp_arr[k_s] = _weighted_median_1d(p_ev[m_st], w_tilde_ev[m_st])
        if float(np.median(st_spans)) < 0.55:
            return False
        for k_g in range(q_idx, p_idx):
            dp_gap = cands[k_g + 1] - cands[k_g]
            if dp_gap >= 2.5 * sigma_p:
                gap_lo = cands[k_g] + 1.0 * sigma_p
                gap_hi = cands[k_g + 1] - 1.0 * sigma_p
                if gap_hi > gap_lo:
                    m_gap = (
                        (p_ev > gap_lo)
                        & (p_ev < gap_hi)
                        & (zn_ev >= 0.04)
                        & (zn_ev <= 0.92)
                    )
                    if (
                        not np.any(m_gap)
                        or float(np.sum(w_tilde_ev[m_gap])) / n_occ_cells_wall < 0.005
                        or (
                            (gap_hi - gap_lo) >= 1.0 * sigma_p
                            and float(np.percentile(zn_ev[m_gap], 85.0) - np.percentile(zn_ev[m_gap], 15.0)) < 0.03
                        )
                    ):
                        return False
        if dp_qp >= 2.5 * sigma_p:
            int_lo = cands[q_idx] + 0.35 * dp_qp
            int_hi = cands[p_idx] - 1.0 * sigma_p
            if int_hi > int_lo:
                m_int = (
                    (p_ev > int_lo)
                    & (p_ev < int_hi)
                    & (zn_ev >= 0.04)
                    & (zn_ev <= 0.92)
                )
                if np.any(m_int):
                    w_int_tot = float(np.sum(w_tilde_ev[m_int]))
                    w_int_lomid = float(np.sum(w_tilde_ev[m_int & (zn_ev < 0.68)]))
                    if w_int_tot > 0.0 and (w_int_lomid / w_int_tot) < 0.15:
                        return False
        if not np.all(np.diff(bp_arr) >= -0.75 * sigma_p):
            return False
        if (bp_arr[-1] - bp_arr[0]) < 0.022 * z_sp:
            return False
        dz_m = z_mid - float(np.mean(z_mid))
        var_z_m = float(np.dot(dz_m, dz_m))
        if var_z_m <= 1e-12:
            return False
        slope_lin = float(np.dot(dz_m, bp_arr - float(np.mean(bp_arr)))) / var_z_m
        min_slope_lin = (0.040 * z_sp) if is_shallow_tilt_chain else (0.068 * z_sp)
        if slope_lin < min_slope_lin:
            return False
        intercept_lin = float(np.mean(bp_arr)) - slope_lin * float(np.mean(z_mid))
        res_lin = bp_arr - (slope_lin * z_mid + intercept_lin)
        mad_lin = 1.4826 * float(np.median(np.abs(res_lin - float(np.median(res_lin)))))
        rss_lin = float(np.dot(res_lin, res_lin))
        min_rss_step = min(_rss_monotone_step(bp_arr, ks) for ks in range(1, n_strata))
        is_plumb_lo_anchored = (
            f_lo_c[q_idx] >= 0.06
            and psi_plumb[q_idx] >= 0.70
            and span_mid_c[q_idx] >= 0.50
        )
        steep_unanchored = (not is_plumb_lo_anchored) and (
            (f_in_up_c[q_idx] < 0.012) or (span_mid_c[q_idx] < 0.42)
        )
        if steep_unanchored and (slope_lin < min_slope_lin or f_top_c[p_idx] < 0.20):
            return False
        mad_lim = (
            0.75 * sigma_p
            if is_full_wall_tilt_chain
            else (0.85 * sigma_p if steep_unanchored else 1.45 * sigma_p)
        )
        if mad_lin > mad_lim:
            return False
        rss_dom_lim = 0.55 if (is_full_wall_tilt_chain or steep_unanchored) else 0.68
        if rss_lin > rss_dom_lim * max(min_rss_step, (1e-6 * z_sp) ** 2):
            return False
        max_rs5_between = float(np.max(r_s5_h_c[q_idx + 1 : p_idx + 1])) if p_idx > q_idx else 0.0
        if (
            has_s5_support
            and q_idx > 0
            and f_lo_c[q_idx - 1] >= 0.12
            and f_lo_c[q_idx - 1] >= 0.90 * f_lo_c[q_idx]
            and psi_plumb[q_idx] >= 0.78
            and span_up_c[q_idx] >= 0.45
            and r_s5_h_c[q_idx] < 0.20
            and r_in_up_c[q_idx] < 0.20
            and r_in_up_c[p_idx] >= 0.65
            and max_rs5_between >= 0.80
            and max_rs5_between >= 1.25 * max(r_s5_h_c[q_idx], 1e-6)
        ):
            return False
        if has_s5_support and r_s5_h_c[p_idx] >= 0.85 and r_s5_h_c[p_idx] >= 1.25 * max(r_s5_h_c[q_idx], 1e-6):
            # When high-confidence dToF s5 itself flares smoothly outward with height alongside wb,
            # allow flare detection; otherwise preserve plumb outer s5 wall behind low foreground.
            allow_s5_flared = False
            outer_s5_verified_plumb = False
            if (
                s5_p is not None
                and s5_t is not None
                and zn_s5_arr is not None
                and w_tilde_s5 is not None
            ):
                m_s5_band = (
                    (s5_p >= cands[q_idx] - 1.5 * sigma_p)
                    & (s5_p <= p_band_hi)
                    & (s5_t >= o_lo + 0.12 * o_span)
                    & (s5_t <= o_hi - 0.12 * o_span)
                    & (zn_s5_arr >= 0.12)
                    & (zn_s5_arr <= 0.85)
                )
                m_s5_up = m_s5_band & (zn_s5_arr >= 0.46)
                s5_slope_up: float | None = None
                if np.any(m_s5_up) and float(np.sum(w_tilde_s5[m_s5_up])) >= 4.0:
                    z_cut_up = _weighted_median_1d(zn_s5_arr[m_s5_up], w_tilde_s5[m_s5_up])
                    m_up_lo = m_s5_up & (zn_s5_arr < z_cut_up)
                    m_up_hi = m_s5_up & (zn_s5_arr >= z_cut_up)
                    if np.any(m_up_lo) and np.any(m_up_hi):
                        dz_up = _weighted_median_1d(zn_s5_arr[m_up_hi], w_tilde_s5[m_up_hi]) - _weighted_median_1d(
                            zn_s5_arr[m_up_lo], w_tilde_s5[m_up_lo]
                        )
                        if dz_up >= 0.08:
                            dp_up = _weighted_median_1d(s5_p[m_up_hi], w_tilde_s5[m_up_hi]) - _weighted_median_1d(
                                s5_p[m_up_lo], w_tilde_s5[m_up_lo]
                            )
                            s5_slope_up = dp_up / dz_up
                            if abs(s5_slope_up) < 0.020 * z_sp:
                                outer_s5_verified_plumb = True
                if (
                    not outer_s5_verified_plumb
                    and np.any(m_s5_band)
                    and float(np.sum(w_tilde_s5[m_s5_band])) >= 4.0
                ):
                    m_s5_fb_lo = m_s5_band & (zn_s5_arr < 0.45)
                    m_s5_fb_hi = m_s5_band & (zn_s5_arr >= 0.45)
                    if np.any(m_s5_fb_lo) and np.any(m_s5_fb_hi):
                        dz_fb = _weighted_median_1d(zn_s5_arr[m_s5_fb_hi], w_tilde_s5[m_s5_fb_hi]) - _weighted_median_1d(
                            zn_s5_arr[m_s5_fb_lo], w_tilde_s5[m_s5_fb_lo]
                        )
                        if dz_fb >= 0.12:
                            dp_fb = _weighted_median_1d(s5_p[m_s5_fb_hi], w_tilde_s5[m_s5_fb_hi]) - _weighted_median_1d(
                                s5_p[m_s5_fb_lo], w_tilde_s5[m_s5_fb_lo]
                            )
                            if abs(dp_fb / dz_fb) < 0.020 * z_sp:
                                outer_s5_verified_plumb = True
                s5_z_cut = (
                    _weighted_median_1d(zn_s5_arr[m_s5_band], w_tilde_s5[m_s5_band])
                    if np.any(m_s5_band)
                    else 0.54
                )
                s5_lo_m = m_s5_band & (zn_s5_arr < s5_z_cut)
                s5_hi_m = m_s5_band & (zn_s5_arr >= s5_z_cut)
                if np.any(s5_lo_m) and np.any(s5_hi_m):
                    p_s5_lo = _weighted_median_1d(s5_p[s5_lo_m], w_tilde_s5[s5_lo_m])
                    p_s5_hi = _weighted_median_1d(s5_p[s5_hi_m], w_tilde_s5[s5_hi_m])
                    min_s5_flare = (0.0065 * z_sp) if is_full_wall_tilt_chain else (0.012 * z_sp)
                    if (p_s5_hi - p_s5_lo) >= min_s5_flare and (
                        s5_slope_up is None or s5_slope_up >= 0.024 * z_sp
                    ):
                        allow_s5_flared = True
            if not allow_s5_flared and (
                outer_s5_verified_plumb
                or not (
                    slope_lin >= 0.072 * z_sp
                    and f_lo_c[p_idx] <= 0.28 * f_lo_c[q_idx]
                    and f_lo_c[p_idx] < 0.045
                )
            ):
                return False
        return True

    for q in range(n_cands):
        m_q_lo_span = (np.abs(p_ev - cands[q]) <= 1.5 * sigma_p) & (zn_ev < 0.35)
        span_lo_q = _span_ratio_if_supported(m_q_lo_span, min_occ_frac=0.02)
        base_plumb_or_up = (
            (f_in_up_c[q] >= 0.012 and (not has_s5_support or r_s5_h_c[q] >= 0.25))
            or (
                f_lo_c[q] >= 0.06
                and psi_plumb[q] >= 0.70
                and (span_mid_c[q] >= 0.50 or r_s5_h_c[q] >= 0.12 or r_in_up_c[q] >= 0.10)
            )
        )
        has_full_z_flare_base = any(
            _is_continuous_z_flared_pair(q, p)
            and (
                base_plumb_or_up
                or (
                    span_lo_q >= 0.45
                    and f_lo_c[q] >= 0.10 * _proj_dilution(cands[p] - cands[q], sigma_p)
                )
            )
            for p in range(q + 1, n_cands)
        )
        if has_full_z_flare_base:
            is_opaque_wall[q] = True

    is_outer_flare_or_drift = np.zeros((n_cands, n_cands), dtype=bool)
    z_flared_mat = np.zeros((n_cands, n_cands), dtype=bool)
    p_supersedes_mat = np.zeros((n_cands, n_cands), dtype=bool)
    for q in range(n_cands):
        if not is_opaque_wall[q]:
            continue
        for p in range(q + 1, n_cands):
            if cands[p] <= cands[q] + 0.5 * sigma_p:
                continue
            if _is_continuous_z_flared_pair(q, p):
                z_flared_mat[q, p] = True
                is_outer_flare_or_drift[q, p] = True
                sp_lo_mp = span_lo_c[q]
                is_monotone_tilt_qp = (
                    psi_plumb[q] >= 0.88
                    and ((span_mid_c[q] >= 0.75 and span_up_c[q] >= 0.75) or sp_lo_mp >= 0.65)
                    and all(
                        f_lo_c[mk - 1] > f_lo_c[mk] and f_top_c[mk - 1] < f_top_c[mk]
                        for mk in range(q + 1, p + 1)
                    )
                )
                for m_idx in range(q + 1, p):
                    has_mid_ramp_m = False
                    if (
                        psi_plumb[m_idx] < 0.50
                        and sp_lo_mp >= 0.45
                        and (psi_plumb[q] < 0.50 or f_lo_c[m_idx] < f_lo_c[q])
                    ):
                        m_mid_gap = (
                            (p_ev > cands[q] + 0.5 * sigma_p)
                            & (p_ev < cands[p] - 0.5 * sigma_p)
                            & (np.abs(p_ev - cands[m_idx]) > 0.65 * sigma_p)
                            & (zn_ev >= 0.18)
                            & (zn_ev <= 0.72)
                        )
                        has_mid_ramp_m = ((cands[p] - cands[q]) < 2.5 * sigma_p) or (
                            np.any(m_mid_gap)
                            and float(np.sum(w_tilde_ev[m_mid_gap])) / n_occ_cells_wall >= 0.005
                        )
                    if (
                        is_monotone_tilt_qp
                        or f_lo_c[m_idx] <= 0.35 * f_lo_c[q]
                        or (
                            (cands[m_idx] - cands[q]) <= 1.5 * sigma_p
                            and f_lo_c[m_idx] < f_lo_c[q]
                            and psi_plumb[m_idx] < psi_plumb[q]
                        )
                        or has_mid_ramp_m
                    ) and not (
                        is_opaque_wall[m_idx]
                        and r_s5_h_c[m_idx] >= 0.80
                        and psi_plumb[m_idx] >= 0.65
                        and f_lo_c[m_idx] >= f_lo_c[q]
                    ):
                        z_flared_mat[q, m_idx] = True
                        is_outer_flare_or_drift[q, m_idx] = True
    for q in range(n_cands):
        if not is_opaque_wall[q]:
            continue
        for p in range(q + 1, n_cands):
            if cands[p] <= cands[q] + 0.5 * sigma_p:
                continue
            if z_flared_mat[q, p]:
                continue
            has_earlier_s5_peak = bool(
                has_s5_support
                and any(
                    is_opaque_wall[r]
                    and (
                        (r_s5_h_c[r] >= 0.88 and r_s5_h_c[p] < 0.91 * r_s5_h_c[r])
                        or (
                            span_mid_c[r] >= 0.45
                            and span_up_c[r] >= 0.45
                            and r_in_up_c[r] >= 0.55
                            and r_s5_h_c[r] >= 0.45
                            and r_s5_h_c[p] < 1.15 * r_s5_h_c[r]
                            and f_top_c[r] <= 0.25
                            and max(2.0 * sigma_p, 0.035 * s_xy) <= (cands[p] - cands[r]) <= 0.14 * s_xy
                            and span_mid_c[p] <= span_mid_c[r] + 0.08
                        )
                    )
                    for r in range(p)
                )
            )
            q_is_wider_plumb_wall = bool(
                psi_plumb[q] >= 0.92
                and f_lo_c[q] >= 0.095
                and f_lo_c[q] >= 1.08 * f_lo_c[p]
                and f_lo_c[p] < 0.165
                and (
                    (
                        span_mid_c[q] >= 0.68
                        and r_in_up_c[q] >= 0.50
                        and r_in_up_c[p] < 2.05 * max(r_in_up_c[q], 1e-6)
                        and span_up_c[q] <= span_up_c[p] + 0.02
                    )
                    or (
                        span_mid_c[q] >= 0.78
                        and span_up_c[q] >= 0.78
                        and (
                            span_up_c[q] > span_up_c[p]
                            or (span_up_c[q] >= span_up_c[p] - 0.06 and span_mid_c[q] >= span_mid_c[p] + 0.02)
                        )
                        and (
                            (
                                (cands[p] - cands[q]) <= 2.4 * sigma_p
                                and r_in_up_c[q] < 0.40
                                and r_in_up_c[p] < 0.78
                                and r_s5_h_c[p] < 0.96
                                and u_k_cands[p] < 0.05
                            )
                            or (
                                span_mid_c[p] < span_mid_c[q] - 0.20
                                and f_lo_c[q] >= 2.0 * max(f_lo_c[p], 1e-6)
                            )
                        )
                    )
                )
            )
            plumb_outer_supersedes = bool(
                not q_is_wider_plumb_wall and is_opaque_wall[p]
                and (
                    (
                        psi_plumb[p] >= 0.80
                        and f_lo_c[p] >= 0.08
                        and f_lo_c[p] >= 0.55 * f_lo_c[q]
                        and (
                            f_lo_c[p] >= f_lo_c[q]
                            or r_in_up_c[q] < 0.65
                            or r_in_up_c[p] >= 1.50 * max(r_in_up_c[q], 1e-6)
                        )
                        and r_in_up_c[p] >= 1.40 * max(r_in_up_c[q], 1e-6)
                        and span_mid_c[p] >= 0.65
                        and span_up_c[p] >= 0.68
                        and u_k_cands[p] >= u_k_cands[q] + 0.15
                    )
                    or (
                        p_s5_shell is not None
                        and has_s5_support
                        and abs(cands[p] - p_s5_shell) <= 1.75 * sigma_p
                        and (
                            cands[q] < p_s5_shell - 1.75 * sigma_p
                            or (
                                cands[q] < p_s5_shell - 1.25 * sigma_p
                                and (cands[p] - cands[q]) >= 2.2 * sigma_p
                                and u_k_cands[q] < -0.10
                                and u_k_cands[p] >= u_k_cands[q] + 0.30
                            )
                        )
                        and r_in_up_c[p] >= 1.60 * max(r_in_up_c[q], 1e-6)
                        and r_s5_h_c[p] >= 0.75
                        and span_mid_c[p] >= 0.65
                        and span_up_c[p] >= 0.68
                        and u_k_cands[p] >= u_k_cands[q] + 0.15
                    )
                )
            )
            is_s5_shell_wall = bool(
                not q_is_wider_plumb_wall and is_opaque_wall[p]
                and not has_earlier_s5_peak
                and p_s5_shell is not None
                and has_s5_support
                and (
                    abs(cands[p] - p_s5_shell) <= 1.75 * sigma_p
                    or (abs(cands[p] - p_s5_shell) <= 2.75 * sigma_p and span_up_c[p] >= span_up_c[q] + 0.20)
                )
                and cands[q] < p_s5_shell - 2.0 * sigma_p
                and r_s5_h_c[p] >= 0.92
                and r_s5_h_c[p] >= 1.65 * max(r_s5_h_c[q], 1e-6)
                and r_in_up_c[p] >= 0.85 * max(r_in_up_c[q], 1e-6)
                and span_mid_c[p] >= 0.50
                and span_up_c[p] >= 0.55
            )
            is_s5_occluded_back_wall = False
            if (
                not q_is_wider_plumb_wall
                and is_opaque_wall[p]
                and not has_earlier_s5_peak
                and s5_p is not None
                and w_tilde_s5 is not None
                and f_top_c[q] < 0.12
                and f_top_c[p] >= 0.40
                and int(np.sum((upp[q] < 0.25) & (upp[p] >= 0.55))) >= max(3, n_t // 3)
                and (
                    (
                        p_s5_shell is not None
                        and abs(cands[p] - p_s5_shell) <= 1.75 * sigma_p
                        and cands[q] < p_s5_shell - 1.75 * sigma_p
                    )
                    or (p_s5_shell is None and (cands[p] - cands[q]) >= 1.75 * sigma_p)
                )
            ):
                w_s5_p = float(np.sum(w_tilde_s5[np.abs(s5_p - cands[p]) <= 1.5 * sigma_p]))
                w_s5_q = float(np.sum(w_tilde_s5[np.abs(s5_p - cands[q]) <= 1.5 * sigma_p]))
                if w_s5_p >= 4.0 and w_s5_q <= 0.25 * w_s5_p:
                    is_s5_occluded_back_wall = True
            p_supersedes_q = bool(
                plumb_outer_supersedes
                or is_s5_shell_wall
                or is_s5_occluded_back_wall
                or (
                    not q_is_wider_plumb_wall and is_opaque_wall[p]
                    and not has_earlier_s5_peak
                    and (
                        f_top_c[p] <= 0.42
                        or (
                            not has_s5_support
                            and (cands[p] - cands[q]) <= 2.8 * sigma_p
                            and f_top_c[p] <= 0.65
                            and (abs(f_top_c[p] - f_top_c[q]) <= 0.05 or psi_plumb[p] >= 0.65)
                        )
                    )
                    and (
                        (
                            has_s5_support
                            and r_s5_h_c[p] >= 1.85 * max(r_s5_h_c[q], 1e-6)
                            and r_in_up_c[p] >= 1.80 * max(r_in_up_c[q], 1e-6)
                            and span_mid_c[p] >= span_mid_c[q] - 0.14
                            and f_top_c[p] <= max(0.38, f_top_c[q] + 0.12)
                        )
                        or (
                            span_mid_c[p] >= span_mid_c[q] + 0.02
                            and r_in_up_c[p] >= 1.50 * max(r_in_up_c[q], 1e-6)
                            and (not has_s5_support or r_s5_h_c[p] >= 0.80 * max(r_s5_h_c[q], 1e-6))
                            and f_top_c[p] <= min(0.42, f_top_c[q] + 0.18)
                            and not (
                                psi_plumb[q] >= 0.90
                                and f_lo_c[q] >= 0.08
                                and psi_plumb[p] < psi_plumb[q] - 0.15
                                and f_lo_c[p] < f_lo_c[q]
                                and f_top_c[p] < 0.05
                            )
                        )
                        or (
                            (cands[p] - cands[q]) <= 2.8 * sigma_p
                            and r_in_up_c[p] >= 2.50 * max(r_in_up_c[q], 1e-6)
                            and span_mid_c[p] >= span_mid_c[q] - 0.03
                            and span_up_c[p] >= span_up_c[q] - 0.02
                            and (not has_s5_support or r_s5_h_c[p] >= 0.55 * max(r_s5_h_c[q], 1e-6))
                            and f_top_c[p] <= 0.36
                            and not (
                                psi_plumb[q] >= 0.90
                                and f_lo_c[q] >= 0.08
                                and psi_plumb[p] < psi_plumb[q] - 0.15
                                and f_lo_c[p] < f_lo_c[q]
                                and f_top_c[p] < 0.05
                            )
                        )
                        or (
                            (cands[p] - cands[q]) <= 1.6 * sigma_p
                            and r_in_up_c[p] > r_in_up_c[q]
                            and span_mid_c[p] >= span_mid_c[q] - 0.05
                            and span_up_c[p] >= span_up_c[q] - 0.015
                            and (not has_s5_support or r_s5_h_c[p] >= 0.90 * max(r_s5_h_c[q], 1e-6))
                            and f_top_c[p] <= min(0.42, max(0.25, f_top_c[q] + 0.18))
                            and not (
                                psi_plumb[q] >= 0.90
                                and f_lo_c[q] >= 0.08
                                and psi_plumb[p] < psi_plumb[q] - 0.15
                                and f_lo_c[p] < f_lo_c[q]
                                and f_top_c[p] < 0.05
                            )
                            and not (
                                psi_plumb[q] >= 0.92
                                and f_lo_c[q] >= 0.10
                                and (
                                    (
                                        span_mid_c[q] >= 0.80
                                        and span_mid_c[q] > span_mid_c[p]
                                        and r_in_up_c[q] >= 0.65
                                    )
                                    or (
                                        (cands[p] - cands[q]) <= 1.25 * sigma_p
                                        and span_mid_c[q] >= 0.65
                                        and span_up_c[q] >= 0.55
                                        and r_in_up_c[q] >= 0.70
                                        and r_in_up_c[p] < 1.25 * r_in_up_c[q]
                                    )
                                )
                                and (not has_s5_support or r_s5_h_c[q] >= 0.70)
                            )
                        )
                        or (
                            not has_s5_support
                            and (cands[p] - cands[q]) <= 2.8 * sigma_p
                            and r_in_up_c[p] >= 0.85 * max(r_in_up_c[q], 1e-6)
                            and span_mid_c[p] >= max(0.48, span_mid_c[q] - 0.06)
                            and span_up_c[p] >= max(0.48, span_up_c[q] - 0.06)
                            and f_top_c[p] <= 0.52
                            and abs(f_top_c[p] - f_top_c[q]) <= 0.05
                        )
                        or (
                            not has_s5_support
                            and (cands[p] - cands[q]) <= 2.8 * sigma_p
                            and psi_plumb[p] >= 0.65
                            and (
                                int(
                                    np.sum(
                                        (ell[q] >= 0.25)
                                        & (upp[q] < 0.25)
                                        & (upp[p] >= 0.65)
                                        & (v_col[p] >= np.maximum(0.45, v_col[q] + 0.15))
                                    )
                                )
                                >= max(3, n_t // 3)
                                or (
                                    c_bilat[p] >= 0.65
                                    and c_bilat[q] <= 0.15
                                    and span_mid_c[p] >= 0.70
                                    and span_up_c[p] >= 0.70
                                )
                            )
                        )
                    )
                )
            )
            if p_supersedes_q:
                p_supersedes_mat[q, p] = True
            else:
                is_outer_flare_or_drift[q, p] = True
    for q in range(n_cands):
        if any(p_supersedes_mat[q, r] for r in range(q + 1, n_cands)):
            is_outer_flare_or_drift[q, :] = False
    is_outer_flare_or_drift |= z_flared_mat

    tau_occ = np.zeros((n_cands, n_cands), dtype=float)
    w_sep_mat = np.zeros((n_cands, n_cands), dtype=float)
    for q in range(n_cands):
        for p in range(q + 1, n_cands):
            dp_qp = cands[p] - cands[q]
            w_sep = 1.0 - float(np.exp(-0.5 * (dp_qp / sigma_p) ** 2))
            w_sep_mat[q, p] = w_sep
            if is_outer_flare_or_drift[q, p] and not any(p_supersedes_mat[r, p] for r in range(p)):
                tau_occ[q, p] = 0.0
                continue
            g_step = step_gain_mat[q, p]
            w_obs_q = ell[q] * (
                (1.0 - g_step) * np.maximum(0.0, 1.0 - upp[q])
                + g_step * np.where(upp[p] > upp[q], 1.0, np.maximum(0.0, 1.0 - upp[q]))
            )
            upp_eff = np.clip(upp[p] / (1.0 - 0.50 * g_step), 0.0, 1.0)
            den_v = float(np.sum(w_obs_q)) + 0.35
            num_v = float(np.sum(w_obs_q * upp_eff))
            tau_vert = float(psi_plumb[p]) * (num_v / den_v)
            tau_lat = float(c_bilat[p] * (1.0 - c_bilat[q]))
            tau_occ[q, p] = w_sep * (
                1.0 - (1.0 - np.clip(tau_vert, 0.0, 1.0)) * (1.0 - np.clip(tau_lat, 0.0, 1.0))
            )
            if p_supersedes_mat[q, p]:
                tau_occ[q, p] = max(tau_occ[q, p], 0.94 * w_sep, 0.90)

    t_unit = (np.arange(n_t, dtype=float) + 0.5) / float(n_t)
    cand_scores = np.zeros(n_cands, dtype=float)
    for p in range(n_cands):
        v_eff = v_col[p].copy()
        fl_targets = [r for r in range(p + 1, n_cands) if z_flared_mat[p, r]]
        if fl_targets:
            e_lo_p = e_all[p, :, 0]
            e_mid_eff = np.maximum(e_all[p, :, 1], np.max(e_all[fl_targets, :, 1], axis=0))
            e_up_eff = np.maximum(upp[p], np.max(upp[fl_targets], axis=0))
            v_fl = (
                np.cbrt(e_lo_p * e_mid_eff * e_up_eff)
                if wall_has_high
                else np.sqrt(e_lo_p * e_mid_eff)
            )
            v_eff = np.maximum(v_eff, v_fl)
        s_strand = 0.0
        p_anchored_s5 = (
            p_s5_shell is not None
            and abs(cands[p] - p_s5_shell) <= 1.75 * sigma_p
        ) or (
            any(
                col_s5_outer[i] is not None and abs(cands[p] - col_s5_outer[i]) <= 1.5 * sigma_p
                for i in valid_s5_cols
            )
        )
        for q in range(p):
            t_qp = tau_occ[q, p]
            v_eff = np.maximum(v_eff, t_qp * v_col[q])
            upp_p_eff = np.clip(upp[p] / (1.0 - 0.50 * step_gain_mat[q, p]), 0.0, 1.0)
            upp_p_norm = np.ones_like(upp_p_eff) if p_anchored_s5 else np.clip(upp_p_eff / 0.35, 0.0, 1.0)
            strand_q = w_sep_mat[q, p] * float(
                np.sum((1.0 - t_qp) * v_col[q] * np.maximum(0.0, 1.0 - upp_p_norm))
            )
            if strand_q > s_strand:
                s_strand = strand_q

        gamma_fg = float(np.max(tau_occ[p, p + 1 :])) if p + 1 < n_cands else 0.0
        v_true = (1.0 - gamma_fg) * v_eff
        v_sum = float(np.sum(v_true))
        if v_sum > 0.15:
            mu_t = float(np.sum(v_true * t_unit)) / v_sum
            sigma_lat = min(
                1.0, float(np.sqrt(12.0 * float(np.sum(v_true * (t_unit - mu_t) ** 2)) / v_sum))
            )
        else:
            sigma_lat = 0.0

        w_uk = 1.5 if (ray_bundle is not None or has_s5_support) else 0.45
        sc = (
            v_sum * (0.5 + 0.5 * sigma_lat)
            + 1.5 * (1.0 - gamma_fg) * float(c_bilat[p])
            - s_strand
            + w_uk * float(u_k_cands[p])
        )
        if np.any(is_opaque_wall) and not is_opaque_wall[p]:
            sc = sc * 0.02 - 3.0 if sc > 0.0 else sc - 5.0
        elif any(is_outer_flare_or_drift[q, p] for q in range(p)):
            sc = sc * 0.02 - 2.0 if sc > 0.0 else sc - 5.0
        cand_scores[p] = sc

    # Photon-stopping shell penalty
    if p_s5_shell is not None:
        max_cand_sc = float(np.max(cand_scores)) if len(cand_scores) > 0 else 0.0
        if max_cand_sc > 0.0:
            has_strong_inner = any(
                abs(cands[q] - p_s5_shell) <= 1.75 * sigma_p and cand_scores[q] >= 0.35 * max_cand_sc
                for q in range(n_cands)
            )
            if has_strong_inner:
                for p in range(n_cands):
                    if cands[p] > p_s5_shell + 1.75 * sigma_p:
                        has_s5_sup = False
                        if s5_p is not None and w_tilde_s5 is not None and n_occ_s5_cells > 0.0:
                            m_s5_near_p = np.abs(s5_p - cands[p]) <= 1.5 * sigma_p
                            if float(np.sum(w_tilde_s5[m_s5_near_p])) / n_occ_s5_cells >= 0.04:
                                has_s5_sup = True
                        if not has_s5_sup:
                            pen = float(np.exp(-0.5 * (((cands[p] - (p_s5_shell + 1.75 * sigma_p)) / (1.5 * sigma_p)) ** 2)))
                            if cand_scores[p] > 0.0:
                                cand_scores[p] *= pen
                            else:
                                cand_scores[p] -= (1.0 - pen) * 5.0

    best_idx = int(np.argmax(cand_scores)) if len(cand_scores) > 0 else 0
    p_win = cands[best_idx]

    has_close_fg = False
    max_v_best = float(np.max(v_col[best_idx])) if len(v_col) > 0 else 0.0
    unocc_cols = (
        np.where(v_col[best_idx] >= 0.25 * max_v_best)[0]
        if max_v_best > 1e-6
        else np.array([], dtype=int)
    )
    if len(unocc_cols) > 0:
        m_cols = np.isin(col_idx, unocc_cols)
        has_close_fg = any(
            dp_min_baseboard <= (p_win - cands[q]) <= dp_max_baseboard and tau_occ[q, best_idx] > 0.20
            for q in range(best_idx)
        )
        if has_close_fg and wall_has_high:
            m_cols = m_cols & (zn_ev >= 0.55)
        w_inl = min(0.032 * s_xy, 1.5 * sigma_p)
        p_hi_inl = p_win + w_inl
        if best_idx + 1 < n_cands and is_outer_flare_or_drift[best_idx, best_idx + 1]:
            p_hi_inl = min(p_hi_inl, 0.5 * (p_win + cands[best_idx + 1]))
        m_inl = m_cols & (p_ev >= p_win - w_inl) & (p_ev <= p_hi_inl)
        if np.any(m_inl) and float(np.sum(w_tilde_ev[m_inl])) / n_occ_cells_wall >= 0.01:
            p_win = _irls_huber_1d_lidar(
                p_ev[m_inl], p_win, delta=min(0.015 * s_xy, 0.65 * sigma_p), weights=w_tilde_ev[m_inl]
            )
    is_z_flared_base = bool(best_idx < n_cands and np.any(z_flared_mat[best_idx, best_idx + 1 :]))
    if is_z_flared_base and best_idx < n_cands and psi_plumb[best_idx] < 0.35 and len(unocc_cols) > 0:
        m_foot = (
            np.isin(col_idx, unocc_cols)
            & (zn_ev >= 0.03)
            & (zn_ev < 0.18)
            & (p_ev >= p_win - 2.5 * sigma_p)
            & (p_ev <= p_win + 1.0 * sigma_p)
        )
        if np.any(m_foot) and float(np.sum(w_tilde_ev[m_foot])) / n_occ_cells_wall >= 0.02:
            p_win = _irls_huber_1d_lidar(
                p_ev[m_foot],
                _weighted_median_1d(p_ev[m_foot], w_tilde_ev[m_foot]),
                delta=min(0.015 * s_xy, 0.65 * sigma_p),
                weights=w_tilde_ev[m_foot],
            )
    has_outer_flare = bool(best_idx + 1 < n_cands and is_outer_flare_or_drift[best_idx, best_idx + 1])
    s5_h_refined = False
    is_plumb_anchored_wall = bool(
        best_idx < n_cands
        and psi_plumb[best_idx] >= 0.90
        and f_lo_c[best_idx] >= 0.10
        and not any(p_supersedes_mat[q_idx, best_idx] for q_idx in range(best_idx))
    )
    has_inner_foreground_occlusion = bool(
        best_idx > 0
        and (
            bool(np.any(p_supersedes_mat[:best_idx, best_idx]))
            or (
                not is_plumb_anchored_wall
                and any((not is_opaque_wall[q_idx]) and f_lo_c[q_idx] >= 0.08 for q_idx in range(best_idx))
            )
        )
    )
    if (
        not is_z_flared_base
        and s5_p is not None
        and s5_t is not None
        and zn_s5_arr is not None
        and s5_horiz_mask is not None
        and w_tilde_s5 is not None
        and n_occ_s5_cells > 0.0
    ):
        m_s5_mid = (
            (s5_t >= o_lo + 0.12 * o_span)
            & (s5_t <= o_hi - 0.12 * o_span)
            & (zn_s5_arr >= 0.38)
            & (zn_s5_arr <= 0.72)
            & s5_horiz_mask
        )
        m_s5_band = m_s5_mid & (np.abs(s5_p - p_win) <= 2.4 * sigma_p)
        f_s5_h_band = float(np.sum(w_tilde_s5[m_s5_band])) / max(n_occ_cells_wall, 1e-6)
        if np.any(m_s5_band) and f_s5_h_band >= 0.06:
            p_s5_med = _weighted_median_1d(s5_p[m_s5_band], w_tilde_s5[m_s5_band])
            mad_s5 = 1.4826 * _weighted_median_1d(np.abs(s5_p[m_s5_band] - p_s5_med), w_tilde_s5[m_s5_band])
            m_s5_outer_tail = m_s5_mid & (s5_p > p_win + 2.2 * sigma_p)
            f_alcove_tail = float(np.sum(w_tilde_s5[m_s5_outer_tail])) / max(n_occ_cells_wall, 1e-6)
            if mad_s5 <= 2.2 * sigma_p and f_alcove_tail < 0.04 and abs(p_s5_med - p_win) <= 2.4 * sigma_p:
                p_s5_target = p_s5_med
                if (
                    p_s5_shell is not None
                    and best_idx < n_cands
                    and has_inner_foreground_occlusion
                    and 0.0 < (p_s5_shell - p_win) <= 1.25 * sigma_p
                ):
                    p_s5_target = max(p_s5_target, p_s5_shell)
                if not has_close_fg and f_s5_h_band >= 0.08 and p_win > p_s5_med + 0.85 * sigma_p:
                    p_win = p_s5_med if n_cands == 1 else (0.25 * p_win + 0.75 * p_s5_med)
                    s5_h_refined = True
                elif not is_plumb_anchored_wall and not (
                    psi_plumb[best_idx] >= 0.90 and f_lo_c[best_idx] >= 0.10 and p_s5_target <= p_win
                ):
                    if has_outer_flare:
                        p_s5_target = min(p_s5_target, 0.5 * (p_win + cands[best_idx + 1]))
                    p_win = 0.25 * p_win + 0.75 * p_s5_target
                    s5_h_refined = True
    if (
        not is_z_flared_base
        and not s5_h_refined
        and p_s5_shell is not None
        and s5_p is not None
        and w_tilde_s5 is not None
        and n_occ_s5_cells > 0.0
        and has_inner_foreground_occlusion
        and 0.0 < (float(p_s5_shell) - p_win) <= 1.25 * sigma_p
    ):
        f_s5_shell = float(np.sum(w_tilde_s5[np.abs(s5_p - float(p_s5_shell)) <= 0.8 * sigma_p])) / max(
            n_occ_s5_cells, 1e-6
        )
        if f_s5_shell >= 0.04:
            p_win = 0.25 * p_win + 0.75 * float(p_s5_shell)
            s5_h_refined = True
    if (
        not is_z_flared_base
        and not s5_h_refined
        and not is_plumb_anchored_wall
        and s5_p is not None
        and w_tilde_s5 is not None
        and n_occ_s5_cells > 0.0
    ):
        f_s5_wall = float(np.sum(w_tilde_s5[np.abs(s5_p - p_win) <= 2.2 * sigma_p])) / max(
            n_occ_cells_wall, 1e-6
        )
        if f_s5_wall >= 0.14:
            m_s5_loc = (np.abs(s5_p - p_win) <= 1.8 * sigma_p) & (s5_p <= p_win + 1.4 * sigma_p)
            if np.any(m_s5_loc):
                p_s5_loc = _weighted_median_1d(s5_p[m_s5_loc], w_tilde_s5[m_s5_loc])
                if abs(p_s5_loc - p_win) <= 1.2 * sigma_p:
                    p_win = 0.55 * p_win + 0.45 * p_s5_loc
    f_s5_win = 0.0
    has_s5_stream = (
        s5_p is not None
        and s5_t is not None
        and zn_s5_arr is not None
        and s5_horiz_mask is not None
        and w_tilde_s5 is not None
        and n_occ_s5_cells > 0.0
    )
    if has_s5_stream:
        m_s5_mid_win = (
            (s5_t >= o_lo + 0.12 * o_span)
            & (s5_t <= o_hi - 0.12 * o_span)
            & (zn_s5_arr >= 0.38)
            & (zn_s5_arr <= 0.72)
            & s5_horiz_mask
        )
        m_s5_win = m_s5_mid_win & (np.abs(s5_p - p_win) <= 1.5 * sigma_p)
        f_s5_win = float(np.sum(w_tilde_s5[m_s5_win])) / max(n_occ_cells_wall, 1e-6)
    has_s5_at_superseded_wall = bool(
        best_idx < n_cands
        and np.any(p_supersedes_mat[:best_idx, best_idx])
        and has_s5_stream
        and float(np.sum(w_tilde_s5[np.abs(s5_p - p_win) <= 1.5 * sigma_p])) >= 4.0
    )
    if f_s5_win < 0.04 and not has_s5_at_superseded_wall and (
        has_s5_stream
        or not (
            best_idx < n_cands
            and not is_z_flared_base
            and psi_plumb[best_idx] >= 0.90
            and f_lo_c[best_idx] >= 0.065
        )
    ):
        m_lo_band = (
            (zn_ev >= 0.08)
            & (zn_ev <= 0.40)
            & (p_ev >= p_win - 0.16 * s_xy)
            & (p_ev <= p_win - 0.030 * s_xy)
        )
        m_hi_win = (np.abs(p_ev - p_win) <= 1.5 * sigma_p) & (zn_ev >= 0.48)
        f_lo_band = float(np.sum(w_tilde_ev[m_lo_band])) / n_occ_cells_wall if np.any(m_lo_band) else 0.0
        f_lo_win = (
            float(np.sum(w_tilde_ev[(np.abs(p_ev - p_win) <= 1.5 * sigma_p) & (zn_ev < 0.35)]))
            / n_occ_cells_wall
        )
        if (
            np.any(m_lo_band)
            and f_lo_band >= 0.04
            and f_lo_win <= 0.50 * f_lo_band
            and (float(np.percentile(t_ev[m_lo_band], 92.0) - np.percentile(t_ev[m_lo_band], 8.0)) / max(o_span, 1e-6)) >= 0.52
        ):
            p_lo_med = _weighted_median_1d(p_ev[m_lo_band], w_tilde_ev[m_lo_band])
            f_top_win = float(np.sum(w_tilde_ev[m_hi_win & (zn_ev >= 0.68)])) / max(
                float(np.sum(w_tilde_ev[(np.abs(p_ev - p_win) <= 1.5 * sigma_p) & (zn_ev >= 0.35)])),
                1e-9,
            )
            if (p_win - p_lo_med) >= 0.040 * s_xy and f_top_win >= 0.32:
                p_win = _irls_huber_1d_lidar(
                    p_ev[m_lo_band],
                    p_lo_med,
                    delta=min(0.015 * s_xy, 0.65 * sigma_p),
                    weights=w_tilde_ev[m_lo_band],
                )
    return _ret(float(sign * p_win))


def _solve_bayesian_4wall_rectangle_bounds(
    wb: np.ndarray,
    traj_leveled: np.ndarray | None,
    s_xy: float,
    dtof_s5: np.ndarray | None = None,
    *,
    ray_bundle: OrientedRayBundle | None = None,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Symmetrically solve 4-wall Manhattan bounds via Jacobi passes with O(2)-symmetric
    bounded corridor scale decoupling (preserving caller s_xy on habitable aspect <= 9:4
    and decoupling per-axis scales in the corridor regime > 9:4)."""
    if wb.ndim != 2 or wb.shape[1] < 3 or len(wb) < 2:
        return None
    z_span = float(np.percentile(wb[:, 2], 99.0) - np.percentile(wb[:, 2], 1.0))
    if z_span <= 1e-4:
        return None

    def _p_bound(ax: int, sign: float) -> float:
        if traj_leveled is not None and len(traj_leveled) > 0:
            return float(np.max(sign * traj_leveled[:, ax]))
        return float(np.median(sign * wb[:, ax]))

    b0 = (float(np.percentile(wb[:, 0], 2.0)), float(np.percentile(wb[:, 0], 98.0)))
    b1 = (float(np.percentile(wb[:, 1], 2.0)), float(np.percentile(wb[:, 1], 98.0)))
    lx0 = max(float(b0[1] - b0[0]), 1e-4)
    ly0 = max(float(b1[1] - b1[0]), 1e-4)
    aspect = max(lx0 / ly0, ly0 / lx0)
    if aspect <= 2.25 and s_xy > 1e-4:
        sx = sy = max(float(s_xy), 1e-4)
    else:
        sx = max(0.5 * lx0 * float(np.clip(np.sqrt(ly0 / lx0), 2.0 / 3.0, 1.5)), 1e-4)
        sy = max(0.5 * ly0 * float(np.clip(np.sqrt(lx0 / ly0), 2.0 / 3.0, 1.5)), 1e-4)
    pb_x0, pb_x1 = _p_bound(0, -1.0), _p_bound(0, +1.0)
    pb_y0, pb_y1 = _p_bound(1, -1.0), _p_bound(1, +1.0)

    for _it in range(3):
        x0_n = _solve_bayesian_4wall_side(
            wb, 0, -1.0, pb_x0, b1, sx, dtof_s5=dtof_s5, ray_bundle=ray_bundle
        )
        x1_n = _solve_bayesian_4wall_side(
            wb, 0, +1.0, pb_x1, b1, sx, dtof_s5=dtof_s5, ray_bundle=ray_bundle
        )
        y0_n = _solve_bayesian_4wall_side(
            wb, 1, -1.0, pb_y0, b0, sy, dtof_s5=dtof_s5, ray_bundle=ray_bundle
        )
        y1_n = _solve_bayesian_4wall_side(
            wb, 1, +1.0, pb_y1, b0, sy, dtof_s5=dtof_s5, ray_bundle=ray_bundle
        )
        if x0_n is None or x1_n is None or y0_n is None or y1_n is None:
            return None
        if (x1_n - x0_n) <= 1e-4 or (y1_n - y0_n) <= 1e-4:
            return None
        max_d = max(
            abs(float(x0_n) - b0[0]),
            abs(float(x1_n) - b0[1]),
            abs(float(y0_n) - b1[0]),
            abs(float(y1_n) - b1[1]),
        )
        b0, b1 = (float(x0_n), float(x1_n)), (float(y0_n), float(y1_n))
        if max_d <= 1e-12:
            break
    return b0, b1


__all__ = [
    "OrientedRayBundle",
    "smooth_rational_carve_penalty",
    "_solve_bayesian_4wall_side",
    "_solve_bayesian_4wall_rectangle_bounds",
    "compute_scale_invariant_polygon_mdl_bic",
    "validate_polygon_candidate_3d_mdl",
    "solve_exact_l_shape_step_vertex",
]
