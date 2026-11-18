"""Scale-equivariant zero-external-weight multi-cue semantic perception engine (Pillar 1.5).

Implements:
1. 4-way recessed region disambiguator (`ALCOVE_L_WING`, `OPEN_PORTAL`, `WALL_NICHE`, `GLASS_WINDOW`)
   using strictly dimensionless ratios of `H_room` and signed Mahalanobis distance `z_Delta(u, v)`.
2. 3-tier gravity-locked mirror/glass plane estimator (`n_wall . g_cam = 0`) that filters out border
   pixels spilling onto adjacent perpendicular walls `pi_perp` (`|angle(n_loc, n_perp)| < 30 deg`)
   and flattens phantom mirror cavities (`z_Delta > +3.5`) onto `lambda_wall(u, v)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.ndimage import binary_erosion


def _fast_disk_dilate_bool(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Fast Euclidean disk dilation via distanceTransform for large radii."""
    r = int(radius_px)
    if r <= 0 or not np.any(mask):
        return mask.astype(bool, copy=True)
    if r < 8:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(mask.astype(np.uint8), kern) > 0
    inv = np.where(mask, np.uint8(0), np.uint8(1))
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    return dist <= float(r) + 0.5


@dataclass
class RecessedRegionClassification:
    category: str
    keep_in_structural_cloud: bool
    clamp_tsdf_to_wall: bool
    exclude_from_carve: bool
    portal_type: str | None
    z_delta: float
    sill_ratio: float
    top_ratio: float
    rho_height: float
    opening_width_ratio: float = 0.0


@dataclass
class DisambiguatedSceneRegions:
    alcove_mask: np.ndarray
    portal_mask: np.ndarray
    niche_mask: np.ndarray
    window_mask: np.ndarray
    mirror_glass_mask: np.ndarray
    lambda_wall: np.ndarray
    sigma_surf: np.ndarray
    z_delta: np.ndarray
    regions: list[RecessedRegionClassification] = field(default_factory=list)
    foreground_fixture_mask: np.ndarray | None = None
    coplanar_wall_mask: np.ndarray | None = None

    @property
    def true_open_doorway(self) -> np.ndarray:
        return self.portal_mask

    @property
    def structural_alcove(self) -> np.ndarray:
        return self.alcove_mask

    @property
    def mirror_glass(self) -> np.ndarray:
        return self.mirror_glass_mask

    @property
    def foreground_fixture(self) -> np.ndarray:
        if self.foreground_fixture_mask is not None:
            return self.foreground_fixture_mask
        return self.z_delta < -3.0


@dataclass
class MirrorPlaneResult:
    detected: bool
    normal_cam: np.ndarray
    d_cam: float
    tier: int
    flattened_depth: np.ndarray
    mirror_mask: np.ndarray
    lambda_wall: np.ndarray
    z_delta: np.ndarray
    plane_dict: dict


def classify_recessed_region_4way(
    *,
    recess_depth_m: float,
    opening_width_m: float,
    sill_height_m: float,
    top_height_m: float,
    room_height_m: float,
    sigma_surf_m: float,
    has_coplanar_lintel_header: bool,
    has_continuous_ceiling_slab: bool = False,
    has_interior_floor_hits: bool = False,
    has_closed_side_back_walls: bool = False,
) -> RecessedRegionClassification:
    """Classify a recessed wall region into 4 structural/semantic categories using dimensionless ratios.

    All gates depend exclusively on dimensionless ratios wrt `room_height_m` (H_room) and `sigma_surf_m`,
    guaranteeing exact scale invariance across s in [0.35, 4.00].
    """
    h_room = max(float(room_height_m), 1e-4)
    sigma = max(float(sigma_surf_m), 1e-5 * h_room)
    z_delta = float(recess_depth_m) / sigma
    sill_ratio = max(0.0, float(sill_height_m) / h_room)
    top_ratio = min(1.5, max(sill_ratio, float(top_height_m) / h_room))
    rho_height = max(0.0, top_ratio - sill_ratio)
    width_ratio = max(0.0, float(opening_width_m) / h_room)

    if z_delta <= 3.5:
        return RecessedRegionClassification(
            category="COPLANAR_WALL",
            keep_in_structural_cloud=True,
            clamp_tsdf_to_wall=False,
            exclude_from_carve=False,
            portal_type=None,
            z_delta=z_delta,
            sill_ratio=sill_ratio,
            top_ratio=top_ratio,
            rho_height=rho_height,
            opening_width_ratio=width_ratio,
        )

    touches_floor = sill_ratio <= 0.08

    # Branch 2A (ALCOVE_L_WING): touches floor, NO coplanar lintel header in [0.82*H, 0.96*H],
    # and has continuous ceiling slab or closed floor/back-wall status=5 support (rho_height > 0.60).
    if touches_floor and not has_coplanar_lintel_header:
        has_alcove_support = (
            has_continuous_ceiling_slab
            or has_interior_floor_hits
            or has_closed_side_back_walls
        )
        if has_alcove_support and rho_height > 0.60:
            return RecessedRegionClassification(
                category="ALCOVE_L_WING",
                keep_in_structural_cloud=True,
                clamp_tsdf_to_wall=False,
                exclude_from_carve=False,
                portal_type=None,
                z_delta=z_delta,
                sill_ratio=sill_ratio,
                top_ratio=top_ratio,
                rho_height=rho_height,
                opening_width_ratio=width_ratio,
            )

    # Branch 2B (OPEN_PORTAL): touches floor AND has coplanar lintel header in [0.82*H, 0.96*H]
    if touches_floor and (has_coplanar_lintel_header or not has_closed_side_back_walls):
        return RecessedRegionClassification(
            category="OPEN_PORTAL",
            keep_in_structural_cloud=False,
            clamp_tsdf_to_wall=True,
            exclude_from_carve=True,
            portal_type="door",
            z_delta=z_delta,
            sill_ratio=sill_ratio,
            top_ratio=top_ratio,
            rho_height=rho_height,
            opening_width_ratio=width_ratio,
        )

    # Branch 2C (WALL_NICHE): enclosed within wall (sill > 0.10*H and top < 0.92*H) with status=5 back wall
    if sill_ratio > 0.10 and top_ratio < 0.92 and has_closed_side_back_walls:
        return RecessedRegionClassification(
            category="WALL_NICHE",
            keep_in_structural_cloud=True,
            clamp_tsdf_to_wall=False,
            exclude_from_carve=False,
            portal_type=None,
            z_delta=z_delta,
            sill_ratio=sill_ratio,
            top_ratio=top_ratio,
            rho_height=rho_height,
            opening_width_ratio=width_ratio,
        )

    # Branch 2D (GLASS_WINDOW): elevated opening (sill > 0.12*H) lacking status=5 back wall
    if sill_ratio > 0.12 and not has_closed_side_back_walls:
        return RecessedRegionClassification(
            category="GLASS_WINDOW",
            keep_in_structural_cloud=False,
            clamp_tsdf_to_wall=True,
            exclude_from_carve=True,
            portal_type="window",
            z_delta=z_delta,
            sill_ratio=sill_ratio,
            top_ratio=top_ratio,
            rho_height=rho_height,
            opening_width_ratio=width_ratio,
        )

    if has_closed_side_back_walls:
        return RecessedRegionClassification(
            category="ALCOVE_L_WING" if touches_floor else "WALL_NICHE",
            keep_in_structural_cloud=True,
            clamp_tsdf_to_wall=False,
            exclude_from_carve=False,
            portal_type=None,
            z_delta=z_delta,
            sill_ratio=sill_ratio,
            top_ratio=top_ratio,
            rho_height=rho_height,
            opening_width_ratio=width_ratio,
        )

    return RecessedRegionClassification(
        category="OPEN_PORTAL" if touches_floor else "GLASS_WINDOW",
        keep_in_structural_cloud=False,
        clamp_tsdf_to_wall=True,
        exclude_from_carve=True,
        portal_type="door" if touches_floor else "window",
        z_delta=z_delta,
        sill_ratio=sill_ratio,
        top_ratio=top_ratio,
        rho_height=rho_height,
        opening_width_ratio=width_ratio,
    )


def _normalize_gravity(g_cam: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit gravity vector g_hat (pointing down in camera frame) and horizontal basis (e1, e2)."""
    if g_cam is None:
        g_hat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        g_arr = np.asarray(g_cam, dtype=np.float64).reshape(3)
        nrm = float(np.linalg.norm(g_arr))
        g_hat = g_arr / nrm if nrm > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(g_hat, ref))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, g_hat)) * g_hat
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(g_hat, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    return g_hat, e1, e2


def _parse_plane(plane: dict | np.ndarray | list | tuple | None) -> tuple[np.ndarray, float] | None:
    if plane is None:
        return None
    if isinstance(plane, dict):
        n_raw = plane.get("n") if "n" in plane else plane.get("normal_cam")
        d_raw = plane.get("D") if "D" in plane else plane.get("d_cam")
        if n_raw is None or d_raw is None:
            return None
        n = np.asarray(n_raw, dtype=np.float64).reshape(3)
        d = float(d_raw)
    else:
        arr = np.asarray(plane, dtype=np.float64).reshape(-1)
        if arr.size < 4:
            return None
        n = arr[:3]
        d = float(arr[3])
    nrm = float(np.linalg.norm(n))
    if nrm <= 1e-9 or not np.isfinite(d):
        return None
    return n / nrm, d / nrm


def _analytical_lambda_wall(
    n_wall: np.ndarray, d_wall: float, K: np.ndarray, h: int, w: int
) -> np.ndarray:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    vx = ((np.arange(w, dtype=np.float64) - cx) / max(fx, 1e-6))[None, :]
    vy = ((np.arange(h, dtype=np.float64) - cy) / max(fy, 1e-6))[:, None]
    denom = float(n_wall[0]) * vx + float(n_wall[1]) * vy + float(n_wall[2])
    out = np.full((h, w), np.nan, dtype=np.float32)
    valid = np.abs(denom) >= 0.05
    lam = -float(d_wall) / np.where(valid, denom, 1.0)
    valid &= lam > 0.0
    out[valid] = lam[valid].astype(np.float32)
    return out


def _grad1(arr: np.ndarray) -> np.ndarray:
    """Compute finite-difference gradient along axis=1 matching np.gradient."""
    g = np.empty_like(arr)
    g[:, 0] = arr[:, 1] - arr[:, 0]
    g[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    g[:, -1] = arr[:, -1] - arr[:, -2]
    return g


def _grad0(arr: np.ndarray) -> np.ndarray:
    """Compute finite-difference gradient along axis=0 matching np.gradient."""
    g = np.empty_like(arr)
    g[0, :] = arr[1, :] - arr[0, :]
    g[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    g[-1, :] = arr[-1, :] - arr[-2, :]
    return g


def _estimate_local_normals(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Compute per-pixel 3D surface normals in camera coordinates from a depth map."""
    h, w = depth.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    d = np.asarray(depth, dtype=np.float64)
    if h < 2 or w < 2:
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        x = (uu - cx) * d / max(fx, 1e-6)
        y = (vv - cy) * d / max(fy, 1e-6)
        dx_du = np.gradient(x, axis=1)
        dy_du = np.gradient(y, axis=1)
        dz_du = np.gradient(d, axis=1)
        dx_dv = np.gradient(x, axis=0)
        dy_dv = np.gradient(y, axis=0)
        dz_dv = np.gradient(d, axis=0)
        du_vec = np.stack([dx_du, dy_du, dz_du], axis=-1)
        dv_vec = np.stack([dx_dv, dy_dv, dz_dv], axis=-1)
        normals = np.cross(du_vec, dv_vec)
        nrm = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.where(nrm > 1e-12, normals / np.maximum(nrm, 1e-12), np.array([0.0, 0.0, 1.0]))
        flip = normals[..., 2] < 0.0
        normals[flip] = -normals[flip]
        return normals.astype(np.float32)

    ux = ((np.arange(w, dtype=np.float64) - cx) / max(fx, 1e-6))[None, :]
    vy = ((np.arange(h, dtype=np.float64) - cy) / max(fy, 1e-6))[:, None]

    dz_du = _grad1(d)
    dy_du = vy * dz_du
    dx_du = _grad1(ux * d)

    dz_dv = _grad0(d)
    dx_dv = ux * dz_dv
    dy_dv = _grad0(vy * d)

    nx = dy_du * dz_dv - dz_du * dy_dv
    ny = dz_du * dx_dv - dx_du * dz_dv
    nz = dx_du * dy_dv - dy_du * dx_dv

    nrm = np.sqrt(nx * nx + ny * ny + nz * nz)
    valid = nrm > 1e-12
    inv_nrm = np.where(valid, 1.0 / np.maximum(nrm, 1e-12), 0.0)
    sign = np.where(nz < 0.0, -1.0, 1.0)
    scale = sign * inv_nrm

    out = np.empty((h, w, 3), dtype=np.float32)
    out[..., 0] = np.where(valid, nx * scale, 0.0)
    out[..., 1] = np.where(valid, ny * scale, 0.0)
    out[..., 2] = np.where(valid, nz * scale, 1.0)
    return out


def disambiguate_recessed_regions_4way(
    dense_depth: np.ndarray,
    sparse_tof: np.ndarray | None,
    sparse_status: np.ndarray | None,
    K: np.ndarray,
    g_cam: np.ndarray | None = None,
    wall_plane: dict | np.ndarray | None = None,
    room_height_m: float | None = None,
    z_floor: float | None = None,
) -> DisambiguatedSceneRegions:
    """Image/point-cloud level 4-way disambiguator using dimensionless H_room & signed Mahalanobis z_Delta."""
    d_map = np.asarray(dense_depth, dtype=np.float32)
    h, w = d_map.shape
    empty_bool = np.zeros((h, w), dtype=bool)
    parsed = _parse_plane(wall_plane)
    if parsed is None:
        return DisambiguatedSceneRegions(
            alcove_mask=empty_bool.copy(),
            portal_mask=empty_bool.copy(),
            niche_mask=empty_bool.copy(),
            window_mask=empty_bool.copy(),
            mirror_glass_mask=empty_bool.copy(),
            lambda_wall=np.zeros((h, w), dtype=np.float32),
            sigma_surf=np.zeros((h, w), dtype=np.float32),
            z_delta=np.zeros((h, w), dtype=np.float32),
            regions=[],
        )

    n_wall, d_wall = parsed
    lambda_wall = _analytical_lambda_wall(n_wall, d_wall, K, h, w)
    valid_lam = np.isfinite(lambda_wall) & (lambda_wall > 0.0)
    if not np.any(valid_lam):
        return DisambiguatedSceneRegions(
            alcove_mask=empty_bool.copy(),
            portal_mask=empty_bool.copy(),
            niche_mask=empty_bool.copy(),
            window_mask=empty_bool.copy(),
            mirror_glass_mask=empty_bool.copy(),
            lambda_wall=lambda_wall,
            sigma_surf=np.zeros((h, w), dtype=np.float32),
            z_delta=np.zeros((h, w), dtype=np.float32),
            regions=[],
        )

    tof = np.asarray(sparse_tof, dtype=np.float32) if sparse_tof is not None else d_map
    st = (
        np.asarray(sparse_status, dtype=np.float32)
        if (sparse_status is not None and sparse_status.shape == (h, w))
        else None
    )

    # Estimate sigma_MAD(pi_wall) from inlier status=5 rays or coplanar pixels
    sigma_mad = 0.0
    if st is not None:
        s5_m = valid_lam & (st == 5) & np.isfinite(tof) & (tof > 0.0)
        if np.any(s5_m):
            res_s5 = np.abs(tof[s5_m] - lambda_wall[s5_m])
            inl_s5 = res_s5 <= 0.08 * lambda_wall[s5_m]
            if np.any(inl_s5):
                med_r = float(np.median(tof[s5_m][inl_s5] - lambda_wall[s5_m][inl_s5]))
                sigma_mad = float(1.4826 * np.median(np.abs((tof[s5_m][inl_s5] - lambda_wall[s5_m][inl_s5]) - med_r)))

    sigma_surf = np.where(
        valid_lam,
        np.maximum(sigma_mad, 0.015 * np.maximum(lambda_wall, 1e-4)),
        1.0,
    ).astype(np.float32)

    # Use effective depth: preserve deep sparse_tof rays (e.g. doorway/alcove) even when dense_depth bridged across the opening
    has_valid_d = np.isfinite(d_map) & (d_map > 0.0)
    has_valid_tof = np.isfinite(tof) & (tof > 0.0)
    eff_d = np.where(
        has_valid_d & has_valid_tof,
        np.where(tof > lambda_wall + 3.5 * sigma_surf, np.maximum(d_map, tof), d_map),
        np.where(has_valid_d, d_map, tof),
    )
    valid_d = valid_lam & np.isfinite(eff_d) & (eff_d > 0.0)
    z_delta = np.where(valid_d, (eff_d - lambda_wall) / np.maximum(sigma_surf, 1e-5), 0.0).astype(np.float32)
    foreground_fixture_mask = valid_d & (z_delta < -3.0)

    recessed_mask = valid_d & (z_delta > 3.5)
    coplanar_wall_mask = valid_d & (np.abs(z_delta) <= 2.0)

    alcove_mask = np.zeros((h, w), dtype=bool)
    portal_mask = np.zeros((h, w), dtype=bool)
    niche_mask = np.zeros((h, w), dtype=bool)
    window_mask = np.zeros((h, w), dtype=bool)
    mirror_glass_mask = np.zeros((h, w), dtype=bool)
    regions: list[RecessedRegionClassification] = []

    if not np.any(recessed_mask):
        return DisambiguatedSceneRegions(
            alcove_mask=alcove_mask,
            portal_mask=portal_mask,
            niche_mask=niche_mask,
            window_mask=window_mask,
            mirror_glass_mask=mirror_glass_mask,
            lambda_wall=lambda_wall,
            sigma_surf=sigma_surf,
            z_delta=z_delta,
            regions=regions,
            foreground_fixture_mask=foreground_fixture_mask,
            coplanar_wall_mask=coplanar_wall_mask,
        )

    coplanar_tof_mask = (
        valid_lam
        & has_valid_tof
        & (np.abs(tof - lambda_wall) <= 2.5 * sigma_surf)
    )

    g_hat, e1, _ = _normalize_gravity(g_cam)
    u_up = -g_hat  # Upward unit vector in camera frame

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    vx = ((np.arange(w, dtype=np.float32) - cx) / max(fx, 1e-6))[None, :]
    vy = ((np.arange(h, dtype=np.float32) - cy) / max(fy, 1e-6))[:, None]

    # 3D wall surface coordinates for vertical height & lateral width estimation (broadcasted without 2D meshgrid copies)
    z_up_wall = (vx * float(u_up[0]) + vy * float(u_up[1]) + float(u_up[2])) * lambda_wall

    # Horizontal tangent along wall
    t_wall = np.cross(u_up, n_wall)
    t_nrm = float(np.linalg.norm(t_wall))
    t_wall = t_wall / t_nrm if t_nrm > 1e-8 else e1
    lat_wall = (vx * float(t_wall[0]) + vy * float(t_wall[1]) + float(t_wall[2])) * lambda_wall

    if z_floor is not None:
        z_fl = float(z_floor)
        z_top_scene = float(np.percentile(z_up_wall[valid_lam][::8] if int(np.count_nonzero(valid_lam)) > 256 else z_up_wall[valid_lam], 98.0))
    else:
        valid_z = z_up_wall[valid_lam]
        valid_z_sub = valid_z[::8] if len(valid_z) > 256 else valid_z
        z_fl, z_top_scene = (float(x) for x in np.percentile(valid_z_sub, [2.0, 98.0]))
    h_room = (
        float(room_height_m)
        if (room_height_m is not None and room_height_m > 0.0)
        else max(z_top_scene - z_fl, 1e-3)
    )

    # Group recessed pixels/rays into connected regions (dilate sparse rays so SPAD zones group together)
    d_recessed = valid_lam & has_valid_d & ((d_map - lambda_wall) / np.maximum(sigma_surf, 1e-5) > 3.5)
    is_sparse_input = (
        int(np.count_nonzero(valid_d)) < int(0.15 * h * w)
        or int(np.count_nonzero(d_recessed)) < int(0.5 * int(np.count_nonzero(recessed_mask)))
    )
    if is_sparse_input and cv2 is not None:
        rad_k = max(5, int(round(0.08 * max(h, w))))
        grouped = _fast_disk_dilate_bool(recessed_mask, rad_k) & (~coplanar_tof_mask)
    else:
        grouped = recessed_mask

    if cv2 is not None:
        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(grouped.astype(np.uint8), connectivity=8)
    else:
        nlab, labels, stats = 2, grouped.astype(np.int32), None

    cop_px_tot = int(np.count_nonzero(coplanar_wall_mask))
    coplanar_lintel_src = coplanar_tof_mask if (is_sparse_input and np.any(coplanar_tof_mask)) else coplanar_wall_mask
    if (not is_sparse_input) and h >= 128 and w >= 128:
        cand_mask_s = valid_lam[::2, ::2] & (~grouped[::2, ::2]) & coplanar_lintel_src[::2, ::2]
        cand_lat = lat_wall[::2, ::2][cand_mask_s]
        cand_z = z_up_wall[::2, ::2][cand_mask_s]
    else:
        cand_mask_s = valid_lam & (~grouped) & coplanar_lintel_src
        cand_lat = lat_wall[cand_mask_s]
        cand_z = z_up_wall[cand_mask_s]
    if cand_lat.size > 0:
        cand_order = np.argsort(cand_lat)
        cand_lat_s = cand_lat[cand_order]
        cand_z_s = cand_z[cand_order]
    else:
        cand_lat_s = cand_lat
        cand_z_s = cand_z

    for lab in range(1, nlab):
        if stats is not None:
            if int(stats[lab, cv2.CC_STAT_AREA]) < 12:
                continue
            x0 = int(stats[lab, cv2.CC_STAT_LEFT])
            y0 = int(stats[lab, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[lab, cv2.CC_STAT_WIDTH])
            y1 = y0 + int(stats[lab, cv2.CC_STAT_HEIGHT])
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        lab_roi = labels[y0:y1, x0:x1] == lab
        reg_mask_roi = lab_roi & recessed_mask[y0:y1, x0:x1]
        if not np.any(reg_mask_roi):
            continue
        reg_fill_roi = (lab_roi & (~coplanar_tof_mask[y0:y1, x0:x1])) if is_sparse_input else reg_mask_roi
        # Keep mirror/glass gating tight on sparse inputs so empty dilated regions are not zeroed
        reg_mirror_roi = reg_mask_roi if is_sparse_input else reg_fill_roi

        z_reg = z_up_wall[y0:y1, x0:x1][reg_mask_roi]
        lat_reg = lat_wall[y0:y1, x0:x1][reg_mask_roi]
        z_q5, z_q10, z_q90, z_q95 = (float(q) for q in np.percentile(z_reg, [5.0, 10.0, 90.0, 95.0]))
        sill_h = max(0.0, z_q5 - z_fl)
        top_h = max(sill_h, z_q95 - z_fl)
        open_w = max(float(np.ptp(lat_reg)), 0.05 * h_room)
        lam_reg = lambda_wall[y0:y1, x0:x1][reg_mask_roi]
        sig_reg_arr = sigma_surf[y0:y1, x0:x1][reg_mask_roi]
        recess_d = float(np.median(eff_d[y0:y1, x0:x1][reg_mask_roi] - lam_reg))
        sigma_reg = float(np.median(sig_reg_arr))

        lat_p10, lat_p90 = (float(q) for q in np.percentile(lat_reg, [10.0, 90.0]))
        if lat_p90 > lat_p10 + 1e-4:
            lat_lo, lat_hi = lat_p10, lat_p90
        else:
            lat_lo, lat_hi = float(np.min(lat_reg)), float(np.max(lat_reg))

        # Check for coplanar lintel header strictly ABOVE the opening in [z_floor + 0.80*H, z_floor + 0.98*H]
        # and coplanar wall below sill (mirror / window / niche) using pre-extracted 1D candidates.
        z_reg_top = z_q90
        if cand_lat_s.size > 0:
            c_lo = int(np.searchsorted(cand_lat_s, lat_lo, side="left"))
            c_hi = int(np.searchsorted(cand_lat_s, lat_hi, side="right"))
            cz = cand_z_s[c_lo:c_hi]
            above_z = cz[cz > z_reg_top + 0.02 * h_room]
            has_lintel = bool(
                np.any((above_z >= z_fl + 0.80 * h_room) & (above_z <= z_fl + 0.98 * h_room))
                or (top_h < 0.85 * h_room and above_z.size > 0)
            )
            has_sill_wall_below = bool(np.any(cz < z_q10 - 0.03 * h_room))
        else:
            has_lintel = False
            has_sill_wall_below = False

        # Check status=5 vs status in {6, 9, 15} inside the recessed region
        if st is not None:
            st_reg = st[y0:y1, x0:x1][reg_mask_roi]
            tof_reg = tof[y0:y1, x0:x1][reg_mask_roi]
            s5_deeper_reg = (st_reg == 5) & np.isfinite(tof_reg) & (tof_reg > lam_reg + 3.5 * sig_reg_arr)
            n_s5_reg = int(np.count_nonzero(s5_deeper_reg))
            n_spec_reg = int(
                np.count_nonzero(
                    ((st_reg == 6) | (st_reg == 9))
                    & np.isfinite(tof_reg)
                    & (tof_reg > lam_reg + 3.5 * sig_reg_arr)
                )
            )
        else:
            st_reg = None
            tof_reg = eff_d[y0:y1, x0:x1][reg_mask_roi]
            s5_deeper_reg = None
            n_s5_reg = int(np.count_nonzero(reg_mask_roi))
            n_spec_reg = 0

        if has_sill_wall_below and sill_h <= 0.08 * h_room:
            sill_h = 0.15 * h_room
        elif not has_sill_wall_below and sill_h <= 0.22 * h_room:
            sill_h = 0.0

        # Detect localized high-jump specular/mirror patch inside a flat planar host wall surround
        # (even if bogus dToF rays report status=5, a localized patch with >= 4 dToF pts jumping
        #  to >= 1.85 * wall_depth enclosed above and below by flat MAD <= 0.04 * wall_depth is specular).
        lam_reg_med = max(float(np.median(lam_reg)), 1e-4)
        is_enclosed_specular_jump = False
        reg_px_tot = int(np.count_nonzero(reg_mask_roi))
        d_reg_roi = d_map[y0:y1, x0:x1][reg_mask_roi]
        if has_sill_wall_below and has_lintel and sigma_mad <= 0.04 * lam_reg_med and n_s5_reg >= 4:
            d_s5_chk = tof_reg[s5_deeper_reg] if s5_deeper_reg is not None else tof_reg
            s5_matches_dense = False
            if (not is_sparse_input) and s5_deeper_reg is not None and np.any(s5_deeper_reg):
                d_dense_s5 = d_reg_roi[s5_deeper_reg]
                if d_s5_chk.size >= 12 and d_dense_s5.size == d_s5_chk.size:
                    rel_diff_s5 = float(np.median(np.abs(d_dense_s5 - d_s5_chk) / np.maximum(d_s5_chk, 1e-4)))
                    s5_matches_dense = rel_diff_s5 <= 0.18
            if (
                d_s5_chk.size >= 4
                and float(np.median(d_s5_chk)) >= 1.85 * lam_reg_med
                and not s5_matches_dense
                and (is_sparse_input or reg_px_tot <= max(cop_px_tot, int(0.35 * h * w)))
            ):
                is_enclosed_specular_jump = True

        # Coherent status=5 back wall check
        has_closed_back = False
        if is_enclosed_specular_jump:
            has_closed_back = False
        elif n_s5_reg >= 2 and not has_lintel:
            d_s5_reg = tof_reg[s5_deeper_reg] if s5_deeper_reg is not None else tof_reg
            if float(np.std(d_s5_reg)) <= 0.12 * float(np.median(d_s5_reg)):
                has_closed_back = True
        elif n_s5_reg >= 2 and has_sill_wall_below:
            d_s5_reg = tof_reg[s5_deeper_reg] if s5_deeper_reg is not None else tof_reg
            if float(np.std(d_s5_reg)) <= 0.12 * float(np.median(d_s5_reg)):
                has_closed_back = True
        elif is_sparse_input and st is not None and n_s5_reg == 1 and n_spec_reg == 0 and not has_lintel and not has_sill_wall_below:
            has_closed_back = True

        # If dominated by status in {6, 9}, enclosed specular jump, or enclosed by coplanar wall with no status=5 back wall -> mirror/glass
        # Diffuse multi-wall safeguard: strong status=5 support agreeing with dense depth overrides isolated specular noise
        if not is_enclosed_specular_jump and n_s5_reg >= 4 and n_s5_reg > 2 * n_spec_reg:
            has_closed_back = True
        # Reject sparse/unaligned phantom triggers when enclosed opening is actually larger than host wall or s5 ToF isn't recessed
        s5_all_reg = (
            (st_reg == 5) & np.isfinite(tof_reg) & (tof_reg > 0.02 * lam_reg_med)
            if st_reg is not None
            else np.zeros_like(tof_reg, dtype=bool)
        )
        s5_non_recessed = bool(
            np.count_nonzero(s5_all_reg) >= 2
            and float(np.median(tof_reg[s5_all_reg])) <= float(np.median(lam_reg[s5_all_reg])) + 2.0 * float(np.median(sig_reg_arr[s5_all_reg]))
        )
        enclosed_opening_plausible = bool(
            has_sill_wall_below
            and has_lintel
            and not has_closed_back
            and not is_sparse_input
            and not s5_non_recessed
            and reg_px_tot <= max(cop_px_tot, int(0.35 * h * w))
            and sigma_mad <= 0.04 * lam_reg_med
        )
        is_mirror_phantom = (
            is_enclosed_specular_jump
            or (n_spec_reg > 0 and n_s5_reg == 0)
            or enclosed_opening_plausible
        )
        if is_mirror_phantom:
            mirror_glass_mask[y0:y1, x0:x1][reg_mirror_roi] = True

        has_ceil_slab = bool(top_h >= 0.82 * h_room and not has_lintel and has_closed_back)
        has_floor_hits = bool(sill_h <= 0.08 * h_room and has_closed_back)

        # If sparse rays in an alcove have only a few zones hit, check if there is no lintel and coherent s5
        if not has_lintel and not has_sill_wall_below and has_closed_back:
            sill_h = 0.0
            top_h = max(top_h, 0.90 * h_room)
            has_ceil_slab = True
            has_floor_hits = True

        cls_res = classify_recessed_region_4way(
            recess_depth_m=recess_d,
            opening_width_m=open_w,
            sill_height_m=sill_h,
            top_height_m=top_h,
            room_height_m=h_room,
            sigma_surf_m=sigma_reg,
            has_coplanar_lintel_header=has_lintel,
            has_continuous_ceiling_slab=has_ceil_slab,
            has_interior_floor_hits=has_floor_hits,
            has_closed_side_back_walls=has_closed_back,
        )
        regions.append(cls_res)
        if is_mirror_phantom and cls_res.category != "ALCOVE_L_WING":
            mirror_glass_mask[y0:y1, x0:x1][reg_mirror_roi] = True
        elif cls_res.category == "ALCOVE_L_WING":
            alcove_mask[y0:y1, x0:x1][reg_fill_roi] = True
        elif cls_res.category == "OPEN_PORTAL":
            portal_mask[y0:y1, x0:x1][reg_fill_roi] = True
        elif cls_res.category == "WALL_NICHE":
            niche_mask[y0:y1, x0:x1][reg_fill_roi] = True
        elif cls_res.category == "GLASS_WINDOW":
            window_mask[y0:y1, x0:x1][reg_fill_roi] = True
            if is_mirror_phantom:
                mirror_glass_mask[y0:y1, x0:x1][reg_mirror_roi] = True

    return DisambiguatedSceneRegions(
        alcove_mask=alcove_mask,
        portal_mask=portal_mask,
        niche_mask=niche_mask,
        window_mask=window_mask,
        mirror_glass_mask=mirror_glass_mask,
        lambda_wall=lambda_wall,
        sigma_surf=sigma_surf,
        z_delta=z_delta,
        regions=regions,
        foreground_fixture_mask=foreground_fixture_mask,
        coplanar_wall_mask=coplanar_wall_mask,
    )


def estimate_gravity_locked_mirror_plane(
    depth: np.ndarray,
    sparse_tof: np.ndarray | None,
    sparse_status: np.ndarray | None,
    K: np.ndarray,
    g_cam: np.ndarray | None = None,
    perp_plane: dict | np.ndarray | None = None,
    mirror_mask: np.ndarray | None = None,
) -> MirrorPlaneResult:
    """Estimate a gravity-locked host wall plane (n_wall . g_cam = 0) across 3 support tiers and
    clamp phantom mirror cavities (z_Delta > +3.5) onto lambda_wall(u, v).
    """
    d_in = np.asarray(depth, dtype=np.float32)
    out = d_in.copy()
    h, w = out.shape
    g_hat, e1, e2 = _normalize_gravity(g_cam)
    normals_loc = _estimate_local_normals(out, K)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    vx = (uu - cx) / max(fx, 1e-6)
    vy = (vv - cy) / max(fy, 1e-6)
    pts_3d = np.stack([vx * out, vy * out, out.astype(np.float64)], axis=-1)

    parsed_perp = _parse_plane(perp_plane)
    n_perp_horiz = None
    d_perp = None
    n_wall_from_perp = None
    if parsed_perp is not None:
        n_p, d_p = parsed_perp
        n_p_h = n_p - float(np.dot(n_p, g_hat)) * g_hat
        nrm_p = float(np.linalg.norm(n_p_h))
        if nrm_p > 1e-8:
            n_perp_horiz = n_p_h / nrm_p
            d_perp = d_p
            n_w = np.cross(g_hat, n_perp_horiz)
            n_w /= max(float(np.linalg.norm(n_w)), 1e-12)
            if n_w[2] < 0.0:
                n_w = -n_w
            n_wall_from_perp = n_w

    # Identify pixels belonging to the perpendicular wall pi_perp:
    # 1) |angle(n_loc, n_perp)| < 30 deg (cos > cos(30 deg) = 0.8660254), OR
    # 2) when n_wall_from_perp is known, local normal tilts significantly toward n_perp
    #    (|n_loc . n_perp| > sin(15 deg) and |angle(n_loc, n_wall)| > 20 deg).
    on_perp_wall = np.zeros((h, w), dtype=bool)
    if n_perp_horiz is not None:
        cos_perp = np.abs(
            normals_loc[..., 0] * float(n_perp_horiz[0])
            + normals_loc[..., 1] * float(n_perp_horiz[1])
            + normals_loc[..., 2] * float(n_perp_horiz[2])
        )
        cos_wall = np.abs(
            normals_loc[..., 0] * float(n_wall_from_perp[0])
            + normals_loc[..., 1] * float(n_wall_from_perp[1])
            + normals_loc[..., 2] * float(n_wall_from_perp[2])
        )
        # Also compute normalized slope in camera horizontal direction (fx * dz_du / z)
        dz_du = np.gradient(out.astype(np.float64), axis=1)
        dz_dv = np.gradient(out.astype(np.float64), axis=0)
        slope_x = fx * dz_du / np.maximum(out.astype(np.float64), 1e-3)
        slope_y = fy * dz_dv / np.maximum(out.astype(np.float64), 1e-3)
        n_slope_norm = np.sqrt(slope_x ** 2 + slope_y ** 2 + 1.0)
        n_slope_x = -slope_x / n_slope_norm
        n_slope_y = -slope_y / n_slope_norm
        n_slope_z = 1.0 / n_slope_norm
        cos_perp_slope = np.abs(
            n_slope_x * float(n_perp_horiz[0])
            + n_slope_y * float(n_perp_horiz[1])
            + n_slope_z * float(n_perp_horiz[2])
        )
        cos_30 = float(np.cos(np.radians(30.0)))
        on_perp_wall = (cos_perp > cos_30) | (cos_perp_slope > 0.50) | (cos_wall < float(np.cos(np.radians(25.0))))

    tof = np.asarray(sparse_tof, dtype=np.float32) if sparse_tof is not None else np.zeros((h, w), dtype=np.float32)
    st = (
        np.asarray(sparse_status, dtype=np.float32)
        if (sparse_status is not None and sparse_status.shape == (h, w))
        else np.zeros((h, w), dtype=np.float32)
    )

    s5_mask = (st == 5) & np.isfinite(tof) & (tof > 0.0) & (~on_perp_wall)
    r5, c5 = np.where(s5_mask)
    n_s5 = len(r5)

    # Candidate mirror mask detection if not explicitly provided
    if mirror_mask is not None:
        mm_bool = np.asarray(mirror_mask, dtype=bool)
        mm_core = binary_erosion(mm_bool, iterations=3) if np.any(mm_bool) else mm_bool
        cand_mirror = mm_core | (mm_bool & (~on_perp_wall))
    else:
        if n_s5 > 0:
            ref_z = float(np.median(tof[r5, c5]))
        else:
            host_valid = (out > 0.0) & np.isfinite(out) & (~on_perp_wall)
            ref_z = float(np.percentile(out[host_valid], 25.0)) if np.any(host_valid) else 1.50
        sigma_ref = max(0.015 * ref_z, 1e-4)
        cand_mirror = (out > ref_z + 3.5 * sigma_ref) & (~on_perp_wall)
        spec_rays = np.isin(st, [6, 9, 15]) & (tof > ref_z + 3.5 * sigma_ref) & (~on_perp_wall)
        cand_mirror |= spec_rays
        if np.any(cand_mirror):
            try:
                from scipy.ndimage import binary_fill_holes

                cand_mirror = binary_fill_holes(cand_mirror) & (~on_perp_wall)
            except Exception:
                pass

    # Extract border strip dM_border = (M_mirror (+) B_r2) \ (M_mirror (+) B_r1) and remove pi_perp pixels
    if cv2 is not None and np.any(cand_mirror):
        r1 = max(1, int(round(0.015 * max(h, w))))
        r2 = max(r1 + 3, int(round(0.065 * max(h, w))))
        d1 = _fast_disk_dilate_bool(cand_mirror, r1)
        d2 = _fast_disk_dilate_bool(cand_mirror, r2)
        border_mask = d2 & (~d1) & (~cand_mirror) & (~on_perp_wall) & (out > 0.0) & np.isfinite(out)
    else:
        border_mask = (~cand_mirror) & (~on_perp_wall) & (out > 0.0) & np.isfinite(out)

    # Evaluate horizontal spread of status=5 points for Tier 1 vs Tier 2
    tier = 0
    normal_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    normal_cam = normal_cam - float(np.dot(normal_cam, g_hat)) * g_hat
    normal_cam /= max(float(np.linalg.norm(normal_cam)), 1e-12)
    d_cam = -1.50

    pts_s5 = None
    horiz_spread_ok = False
    if n_s5 >= 1:
        z5 = tof[r5, c5].astype(np.float64)
        x5 = (c5.astype(np.float64) - cx) * z5 / max(fx, 1e-6)
        y5 = (r5.astype(np.float64) - cy) * z5 / max(fy, 1e-6)
        pts_s5 = np.column_stack([x5, y5, z5])
        if n_s5 >= 6:
            p_e1 = pts_s5 @ e1
            p_e2 = pts_s5 @ e2
            span_h = float(np.hypot(np.ptp(p_e1), np.ptp(p_e2)))
            if span_h >= 0.12 * float(np.median(z5)):
                horiz_spread_ok = True

    if n_s5 >= 6 and horiz_spread_ok:
        # Tier 1: 2-DoF gravity-locked RANSAC (alpha_wall, d_wall)
        tier = 1
        p2d = np.column_stack([pts_s5 @ e1, pts_s5 @ e2])
        med_z5 = float(np.median(pts_s5[:, 2]))
        inl_thr = 0.025 * max(med_z5, 1e-4)
        best_inl = None
        best_n2d = np.array([float(normal_cam @ e1), float(normal_cam @ e2)], dtype=np.float64)
        n_p = len(p2d)
        for i in range(n_p):
            for j in range(i + 1, n_p):
                diff = p2d[j] - p2d[i]
                dist_ij = float(np.hypot(diff[0], diff[1]))
                if dist_ij < 1e-4:
                    continue
                n2d = np.array([-diff[1], diff[0]], dtype=np.float64) / dist_ij
                d_cand = -float(n2d @ p2d[i])
                inl = np.flatnonzero(np.abs(p2d @ n2d + d_cand) <= inl_thr)
                if best_inl is None or len(inl) > len(best_inl):
                    best_inl = inl
                    best_n2d = n2d
        if best_inl is not None and len(best_inl) >= 3:
            sub = p2d[best_inl]
            c_sub = np.mean(sub, axis=0)
            _, _, vt = np.linalg.svd(sub - c_sub, full_matrices=False)
            best_n2d = vt[-1]
        n3d = best_n2d[0] * e1 + best_n2d[1] * e2
        n3d /= max(float(np.linalg.norm(n3d)), 1e-12)
        if n3d[2] < 0.0:
            n3d = -n3d
        normal_cam = n3d
        pts_used = pts_s5[best_inl] if (best_inl is not None and len(best_inl) >= 3) else pts_s5
        d_cam = -float(np.median(pts_used @ normal_cam))
    elif n_s5 >= 1:
        # Tier 2: 1-5 status=5 points + perpendicular wall orientation lock
        tier = 2
        if n_wall_from_perp is not None:
            normal_cam = n_wall_from_perp.copy()
        proj_vals = list(pts_s5 @ normal_cam)
        if np.any(border_mask):
            pts_border = pts_3d[border_mask]
            s5_med_proj = float(np.median(pts_s5 @ normal_cam))
            border_proj = pts_border @ normal_cam
            valid_b = np.abs(border_proj - s5_med_proj) <= 0.10 * abs(s5_med_proj)
            if np.any(valid_b):
                proj_vals.extend(border_proj[valid_b].tolist())
        d_cam = -float(np.median(np.asarray(proj_vals, dtype=np.float64)))
    else:
        # Tier 3: 0 status=5 points -> corner line intersection L_corner = dM_mirror_glass \cap pi_perp
        tier = 3
        if n_wall_from_perp is not None:
            normal_cam = n_wall_from_perp.copy()
        if np.any(border_mask):
            pts_border = pts_3d[border_mask]
            d_cam = -float(np.median(pts_border @ normal_cam))
        elif n_perp_horiz is not None and d_perp is not None and np.any(on_perp_wall):
            # Find vertical corner line where cand_mirror meets on_perp_wall
            if cv2 is not None:
                k_c = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                corner_strip = (cv2.dilate(on_perp_wall.astype(np.uint8), k_c) > 0) & (~on_perp_wall) & (out > 0.0)
            else:
                corner_strip = (~on_perp_wall) & (out > 0.0)
            if np.any(corner_strip):
                p_corner = np.median(pts_3d[corner_strip], axis=0)
                d_cam = -float(normal_cam @ p_corner)
            else:
                d_cam = -float(np.median(pts_3d[out > 0.0] @ normal_cam))

    # Enforce exact machine-precision orthogonality to g_cam
    normal_cam = normal_cam - float(np.dot(normal_cam, g_hat)) * g_hat
    normal_cam /= max(float(np.linalg.norm(normal_cam)), 1e-12)
    normal_f32 = normal_cam.astype(np.float32)
    if g_cam is not None:
        g_f32 = np.asarray(g_cam, dtype=np.float32).reshape(3)
        g_norm_sq = float(np.dot(g_f32, g_f32))
        if g_norm_sq > 1e-12:
            normal_f32 = normal_f32 - (float(np.dot(normal_f32, g_f32)) / g_norm_sq) * g_f32
            normal_f32 /= max(float(np.linalg.norm(normal_f32)), 1e-12)

    lambda_wall = _analytical_lambda_wall(normal_f32.astype(np.float64), d_cam, K, h, w)
    valid_lam_all = np.isfinite(lambda_wall) & (lambda_wall > 0.0)
    valid_lam = valid_lam_all & (
        (binary_erosion(cand_mirror, iterations=2) if np.any(cand_mirror) else cand_mirror)
        | (~on_perp_wall)
    )

    sigma_mad = 0.0
    if pts_s5 is not None and len(pts_s5) >= 2:
        res5 = np.abs(pts_s5 @ normal_cam + d_cam)
        sigma_mad = float(1.4826 * np.median(res5))
    sigma_surf = np.maximum(sigma_mad, 0.015 * np.maximum(lambda_wall, 1e-4)).astype(np.float32)

    z_delta_depth = np.where(
        valid_lam & (out > 0.0),
        (out - lambda_wall) / np.maximum(sigma_surf, 1e-5),
        0.0,
    ).astype(np.float32)
    z_delta_tof = np.where(
        valid_lam & (tof > 0.0),
        (tof - lambda_wall) / np.maximum(sigma_surf, 1e-5),
        0.0,
    ).astype(np.float32)
    z_delta = np.maximum(z_delta_depth, z_delta_tof)

    final_mirror_mask = valid_lam & (z_delta > 3.5)
    if mirror_mask is not None:
        final_mirror_mask &= np.asarray(mirror_mask, dtype=bool)

    detected = bool(np.any(final_mirror_mask))
    if detected:
        clamp_pixels = valid_lam & (z_delta_depth > 3.5)
        if mirror_mask is not None:
            clamp_pixels &= np.asarray(mirror_mask, dtype=bool)
        out[clamp_pixels] = lambda_wall[clamp_pixels]

    return MirrorPlaneResult(
        detected=detected,
        normal_cam=normal_f32,
        d_cam=float(d_cam),
        tier=tier if detected else 0,
        flattened_depth=out,
        mirror_mask=final_mirror_mask,
        lambda_wall=lambda_wall,
        z_delta=z_delta,
        plane_dict={"n": normal_f32.astype(np.float64), "D": float(d_cam)},
    )
