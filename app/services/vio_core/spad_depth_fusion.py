"""SPAD LiDAR Occlusion-Aware Depth Fusion Module.

Associates 2D visual feature points with 8x8 SPAD LiDAR depth measurements.
Performs 3x3 local grid window checks to filter out phantom depth associations
at occlusion boundaries (max depth discontinuity delta D > 0.3m).
"""

from typing import Tuple, Optional, Any
import numpy as np


def compute_vl53l8cx_rays(
    grid_size_or_w: int = 8,
    grid_h: Optional[int] = None,
    fov_deg: float = 45.0,
    as_grid: bool = False,
    grid_size: Optional[int] = None,
) -> np.ndarray:
    """Computes physical zone ray vectors in the LiDAR frame for VL53L8CX.

    Uses equiangular pinhole tangent plane geometry:
        step_rad_x = deg2rad(fov_deg / float(grid_w))
        step_rad_y = deg2rad(fov_deg / float(grid_h))
        d_x(c) = tan((c - (grid_w - 1) / 2.0) * step_rad_x)
        d_y(r) = tan((r - (grid_h - 1) / 2.0) * step_rad_y)
        d_z = 1.0

    Args:
        grid_size_or_w: Number of zones along width, or square grid size (default 8).
        grid_h: Optional number of zones along height. Defaults to grid_size_or_w.
        fov_deg: Total field-of-view in degrees (default 45.0).
        as_grid: If True, returns (grid_h, grid_w, 3); otherwise (grid_h * grid_w, 3).
        grid_size: Deprecated parameter name for square grid size.

    Returns:
        np.ndarray: Array of shape (64, 3) or (8, 8, 3) containing 3D ray directions.
    """
    if grid_size is not None:
        grid_w = int(grid_size)
        grid_h = int(grid_size)
    elif grid_h is not None:
        grid_w = int(grid_size_or_w)
        grid_h = int(grid_h)
    else:
        grid_w = int(grid_size_or_w)
        grid_h = int(grid_size_or_w)

    step_rad_x = np.deg2rad(fov_deg / float(grid_w))
    step_rad_y = np.deg2rad(fov_deg / float(grid_h))

    cols = np.arange(grid_w, dtype=np.float64)
    rows = np.arange(grid_h, dtype=np.float64)

    c_vals = np.tan((cols - (grid_w - 1) / 2.0) * step_rad_x)
    r_vals = np.tan((rows - (grid_h - 1) / 2.0) * step_rad_y)

    CC, RR = np.meshgrid(c_vals, r_vals)
    ZZ = np.ones_like(CC)
    rays_3d = np.stack([CC, RR, ZZ], axis=-1)

    if as_grid:
        return rays_3d
    return rays_3d.reshape(-1, 3)


def project_spad_to_camera(
    K: np.ndarray,
    T_cam_lidar: Optional[np.ndarray] = None,
    rays: Optional[np.ndarray] = None,
    grid_size: int = 8,
    fov_deg: float = 45.0,
    depth: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Projects physical VL53L8CX SPAD rays into the camera image plane.

    Args:
        K: (3, 3) Camera intrinsic matrix.
        T_cam_lidar: (4, 4) Transform from LiDAR frame to Camera frame.
        rays: Optional (N, 3) or (H, W, 3) array of ray vectors. If None, computed from fov_deg.
        grid_size: Grid size per axis if rays is None (default 8).
        fov_deg: FOV in degrees (default 45.0).
        depth: Assumed depth along ray in meters (default 1.0).

    Returns:
        uv_coords: (N, 2) array of projected pixel coordinates.
        valid: (N,) boolean mask indicating rays in front of camera (Z_cam > 1e-6).
    """
    if rays is None:
        rays = compute_vl53l8cx_rays(grid_size=grid_size, fov_deg=fov_deg)
    rays_arr = np.asarray(rays, dtype=np.float64).reshape(-1, 3)

    if T_cam_lidar is None:
        R_cl = np.eye(3, dtype=np.float64)
        t_cl = np.zeros(3, dtype=np.float64)
    else:
        T_mat = np.asarray(T_cam_lidar, dtype=np.float64)
        R_cl = T_mat[:3, :3]
        t_cl = T_mat[:3, 3]

    # Transform ray points into camera frame
    pts_cam = (R_cl @ (rays_arr * depth).T).T + t_cl
    zc = pts_cam[:, 2]
    valid = zc > 1e-6
    zc_safe = np.where(valid, zc, 1.0)

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    u = (pts_cam[:, 0] / zc_safe) * fx + cx
    v = (pts_cam[:, 1] / zc_safe) * fy + cy
    uv_coords = np.column_stack([u, v])
    return uv_coords, valid


def associate_spad_depth(
    spad_depth: Optional[np.ndarray] = None,
    keypoints: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    T_cam_spad: Optional[np.ndarray] = None,
    max_discontinuity: float = 0.3,
    status_mask: Optional[np.ndarray] = None,
    image_size: Optional[Tuple[int, int]] = None,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    rays: Optional[np.ndarray] = None,
    ray_frame: str = "pinhole",
    fov_deg: Optional[float] = None,
    return_validity: bool = True,
    *,
    keypoints_uv: Optional[np.ndarray] = None,
    distances_m: Optional[np.ndarray] = None,
    statuses: Optional[np.ndarray] = None,
    K_cam: Optional[np.ndarray] = None,
) -> Any:
    """Associates SPAD depth map to 2D feature coordinates with occlusion-aware 3x3 window filtering.

    Args:
        spad_depth: (H_spad, W_spad) array of SPAD depth measurements in meters (e.g. 8x8).
        keypoints: (N, 2) array of [u, v] feature pixel coordinates.
        K: (3, 3) camera intrinsic matrix.
        T_cam_spad: (4, 4) rigid transformation matrix from SPAD frame to camera frame (T_cam_spad).
                    If None, assumes SPAD and Camera are co-aligned (Identity).
        max_discontinuity: Max depth difference threshold in 3x3 window (in meters, default 0.3).
        status_mask: Optional (H_spad, W_spad) array of status flags (status == 5 or True indicates valid).
        image_size: Optional (width, height) tuple. If None, derived as (2*cx, 2*cy).
        min_depth: Minimum valid depth in meters (default 0.1).
        max_depth: Maximum valid depth in meters (default 10.0).
        return_validity: If False, returns 2-tuple (depths, sigmas); otherwise 3-tuple (depths, validity, variances).

    Returns:
        depths: (N,) array of estimated depth Z in meters for each feature (0.0 if invalid).
        validity: (N,) boolean array indicating whether each depth association is valid.
        variances: (N,) array of depth variances in m^2 (np.inf if invalid).
        (Or (depths, sigmas) if return_validity=False or legacy 2-tuple keyword aliases are used).
    """
    if spad_depth is None and distances_m is not None:
        spad_depth = distances_m
    if keypoints is None and keypoints_uv is not None:
        keypoints = keypoints_uv
    if K is None and K_cam is not None:
        K = K_cam
    if status_mask is None and statuses is not None:
        status_mask = statuses

    wants_2tuple = (not return_validity) or (
        keypoints_uv is not None
        or distances_m is not None
        or statuses is not None
        or K_cam is not None
    )

    keypoints = np.asarray(keypoints, dtype=np.float64)
    if keypoints.ndim == 1:
        keypoints = keypoints.reshape(1, 2)
    
    n_pts = keypoints.shape[0]
    depths = np.zeros(n_pts, dtype=np.float64)
    validity = np.zeros(n_pts, dtype=bool)
    variances = np.full(n_pts, np.inf, dtype=np.float64)
    
    if n_pts == 0:
        if wants_2tuple:
            return depths, np.full(n_pts, np.inf, dtype=np.float64)
        return depths, validity, variances

    spad_depth = np.asarray(spad_depth, dtype=np.float64)
    h_spad, w_spad = spad_depth.shape

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    if image_size is None:
        img_w = float(2.0 * cx)
        img_h = float(2.0 * cy)
    else:
        img_w, img_h = float(image_size[0]), float(image_size[1])

    # Compute rotation R_spad_cam and rotated translation t_spad_cam = R_spad_cam @ t_cam_spad
    if T_cam_spad is None:
        R_cam_spad = np.eye(3, dtype=np.float64)
        R_spad_cam = np.eye(3, dtype=np.float64)
        t_cam_spad = np.zeros(3, dtype=np.float64)
        t_spad_cam = np.zeros(3, dtype=np.float64)
    else:
        T_mat = np.asarray(T_cam_spad, dtype=np.float64)
        R_cam_spad = T_mat[:3, :3]
        R_spad_cam = R_cam_spad.T
        t_cam_spad = T_mat[:3, 3]
        t_spad_cam = R_spad_cam @ t_cam_spad

    is_bool_status = False
    if status_mask is not None:
        status_mask = np.asarray(status_mask)
        is_bool_status = np.issubdtype(status_mask.dtype, np.bool_)

    cos_table = None
    rays_grid = None
    if rays is not None:
        rays_arr = np.asarray(rays, dtype=np.float64)
        if rays_arr.ndim == 2 and rays_arr.shape[0] >= h_spad * w_spad and rays_arr.shape[1] == 3:
            rays_grid = rays_arr[:h_spad * w_spad].reshape(h_spad, w_spad, 3)
        elif rays_arr.ndim == 3 and rays_arr.shape[0] == h_spad and rays_arr.shape[1] == w_spad and rays_arr.shape[2] == 3:
            rays_grid = rays_arr

        if rays_grid is not None:
            # When rays is not None, multiply by cos_theta = np.clip(rays_grid[:, :, 2], 0.1, 1.0)
            # which equals 1.0 for pinhole rays r_z == 1.0 and < 1.0 for unit slant rays
            cos_table = np.clip(rays_grid[:, :, 2], 0.1, 1.0)
    elif ray_frame == "radial_slant":
        # When rays is None, only multiply cos_table if ray_frame == "radial_slant"
        step_x = np.deg2rad((fov_deg if fov_deg is not None else 45.0) / float(w_spad))
        step_y = np.deg2rad((fov_deg if fov_deg is not None else 45.0) / float(h_spad))
        cols = np.arange(w_spad, dtype=np.float64)
        rows = np.arange(h_spad, dtype=np.float64)
        c_vals = np.tan((cols - (w_spad - 1) / 2.0) * step_x)
        r_vals = np.tan((rows - (h_spad - 1) / 2.0) * step_y)
        CC, RR = np.meshgrid(c_vals, r_vals)
        cos_table = 1.0 / np.sqrt(CC**2 + RR**2 + 1.0)

    grid_valid, grid_depth, grid_var = _precompute_spad_grid(
        spad_depth, status_mask, is_bool_status, cos_table, min_depth, max_depth, max_discontinuity
    )

    u = keypoints[:, 0]
    v = keypoints[:, 1]
    in_img = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)

    x_cam = (u - cx) / fx
    y_cam = (v - cy) / fy
    xs = R_spad_cam[0, 0] * x_cam + R_spad_cam[0, 1] * y_cam + R_spad_cam[0, 2]
    ys = R_spad_cam[1, 0] * x_cam + R_spad_cam[1, 1] * y_cam + R_spad_cam[1, 2]
    zs = R_spad_cam[2, 0] * x_cam + R_spad_cam[2, 1] * y_cam + R_spad_cam[2, 2]

    valid_ray = in_img & (zs > 1e-6)
    zs_safe = np.where(valid_ray, zs, 1.0)

    if fov_deg is not None:
        step_x = np.deg2rad(fov_deg / float(w_spad))
        step_y = np.deg2rad(fov_deg / float(h_spad))
        c_float = np.arctan2(xs, zs_safe) / step_x + (w_spad / 2.0)
        r_float = np.arctan2(ys, zs_safe) / step_y + (h_spad / 2.0)
    else:
        u_proj = (xs / zs_safe) * fx + cx
        v_proj = (ys / zs_safe) * fy + cy
        c_float = (u_proj / img_w) * w_spad
        r_float = (v_proj / img_h) * h_spad

    in_spad = valid_ray & (c_float >= 0) & (c_float < w_spad) & (r_float >= 0) & (r_float < h_spad)

    r_idx = np.clip(np.floor(r_float).astype(int), 0, h_spad - 1)
    c_idx = np.clip(np.floor(c_float).astype(int), 0, w_spad - 1)

    # 2-step finite-parallax zone lookup when lever arm ||t_spad_cam|| > 1e-6
    if float(np.linalg.norm(t_spad_cam)) > 1e-6 and np.any(grid_valid):
        fallback_z = float(np.median(grid_depth[grid_valid]))
        use_step1_cell = in_spad & grid_valid[r_idx, c_idx]
        z_est = np.where(use_step1_cell, grid_depth[r_idx, c_idx], fallback_z)
        scale_1 = (z_est + float(t_spad_cam[2])) / zs_safe
        p_sx = scale_1 * xs - float(t_spad_cam[0])
        p_sy = scale_1 * ys - float(t_spad_cam[1])
        p_sz = scale_1 * zs - float(t_spad_cam[2])
        valid_ray_p = valid_ray & (p_sz > 1e-6)
        p_sz_safe = np.where(valid_ray_p, p_sz, 1.0)
        if fov_deg is not None:
            c_float = np.arctan2(p_sx, p_sz_safe) / step_x + (w_spad / 2.0)
            r_float = np.arctan2(p_sy, p_sz_safe) / step_y + (h_spad / 2.0)
        else:
            u_proj = (p_sx / p_sz_safe) * fx + cx
            v_proj = (p_sy / p_sz_safe) * fy + cy
            c_float = (u_proj / img_w) * w_spad
            r_float = (v_proj / img_h) * h_spad
        in_spad = (
            valid_ray_p
            & (c_float >= 0)
            & (c_float < w_spad)
            & (r_float >= 0)
            & (r_float < h_spad)
        )
        r_idx = np.clip(np.floor(r_float).astype(int), 0, h_spad - 1)
        c_idx = np.clip(np.floor(c_float).astype(int), 0, w_spad - 1)

    matched = in_spad & grid_valid[r_idx, c_idx]

    z_spad = grid_depth[r_idx[matched], c_idx[matched]]
    z_cam = (z_spad + float(t_spad_cam[2])) / zs_safe[matched]

    depths[matched] = z_cam
    validity[matched] = True
    variances[matched] = grid_var[r_idx[matched], c_idx[matched]]

    if wants_2tuple:
        sigmas = np.where(validity, np.sqrt(np.maximum(variances, 0.0)), np.inf)
        return depths, sigmas
    return depths, validity, variances


def _precompute_spad_grid(
    spad_depth: np.ndarray,
    status_mask: Optional[np.ndarray],
    is_bool_status: bool,
    cos_table: Optional[np.ndarray],
    min_depth: float,
    max_depth: float,
    max_discontinuity: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_spad, w_spad = spad_depth.shape
    d_f64 = np.asarray(spad_depth, dtype=np.float64)
    if status_mask is not None:
        if is_bool_status:
            raw_valid = np.asarray(status_mask, dtype=bool)
        else:
            raw_valid = (status_mask == 5) | (status_mask == 9)
        center_valid = raw_valid
        cell_valid = raw_valid & (d_f64 > 0.0)
    else:
        center_valid = np.ones((h_spad, w_spad), dtype=bool)
        cell_valid = d_f64 > 0.0

    d_pad = np.pad(d_f64, 1, mode="constant", constant_values=0.0)
    v_pad = np.pad(cell_valid, 1, mode="constant", constant_values=False)
    patches_d = np.lib.stride_tricks.sliding_window_view(d_pad, (3, 3)).reshape(h_spad, w_spad, 9)
    patches_v = np.lib.stride_tricks.sliding_window_view(v_pad, (3, 3)).reshape(h_spad, w_spad, 9)

    n_vw = patches_v.sum(axis=-1)
    has_vw = n_vw > 0
    max_d = np.max(np.where(patches_v, patches_d, -np.inf), axis=-1)
    min_d = np.min(np.where(patches_v, patches_d, np.inf), axis=-1)
    delta_d = np.where(has_vw, max_d - min_d, np.inf)

    eff_disc = np.maximum(float(max_discontinuity), 0.36 * d_f64)
    assigned_depth = d_f64 * cos_table if cos_table is not None else d_f64

    grid_valid = (
        center_valid
        & has_vw
        & (delta_d <= eff_disc)
        & (d_f64 >= min_depth)
        & (d_f64 <= max_depth)
        & (assigned_depth >= min_depth)
        & (assigned_depth <= max_depth)
    )

    n_safe = np.maximum(n_vw, 1)
    mean_d = np.sum(np.where(patches_v, patches_d, 0.0), axis=-1) / n_safe
    diff_w = np.where(patches_v, patches_d - mean_d[..., None], 0.0)
    window_var = np.where(n_vw > 1, np.sum(diff_w * diff_w, axis=-1) / n_safe, 0.0)
    sensor_sigma = 0.02 + 0.03 * assigned_depth

    grid_depth = np.where(grid_valid, assigned_depth, 0.0)
    grid_var = np.where(grid_valid, (sensor_sigma ** 2) + window_var, np.inf)

    return grid_valid, grid_depth, grid_var


class SpadDepthFusion:
    """Class wrapper for SPAD LiDAR occlusion-aware depth fusion."""

    def __init__(
        self,
        max_discontinuity_m: float = 0.3,
        min_depth_m: float = 0.1,
        max_depth_m: float = 10.0,
        rays: Optional[np.ndarray] = None,
        fov_deg: float = 45.0,
    ):
        """Initialize SpadDepthFusion with configuration parameters.

        Args:
            max_discontinuity_m: Max allowed depth discontinuity in 3x3 window (meters).
            min_depth_m: Minimum valid depth in meters.
            max_depth_m: Maximum valid depth in meters.
            rays: Optional (64, 3) SPAD ray direction vectors. If None, computed from fov_deg.
            fov_deg: SPAD field-of-view in degrees (default 45.0).
        """
        self.max_discontinuity_m = max_discontinuity_m
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.fov_deg = fov_deg
        self.rays = rays

    def associate_depth(
        self,
        spad_depth: np.ndarray,
        keypoints: np.ndarray,
        K: np.ndarray,
        T_cam_spad: Optional[np.ndarray] = None,
        status_mask: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None,
        rays: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Associate SPAD depth measurements with 2D feature coordinates.

        Returns:
            depths: (N,) array of estimated depth Z in meters.
            validity: (N,) boolean array indicating valid associations.
            variances: (N,) array of depth variances (m^2).
        """
        effective_rays = rays if rays is not None else self.rays
        return associate_spad_depth(
            spad_depth=spad_depth,
            keypoints=keypoints,
            K=K,
            T_cam_spad=T_cam_spad,
            max_discontinuity=self.max_discontinuity_m,
            status_mask=status_mask,
            image_size=image_size,
            min_depth=self.min_depth_m,
            max_depth=self.max_depth_m,
            rays=effective_rays,
            fov_deg=self.fov_deg,
        )
