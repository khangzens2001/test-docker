"""SPAD LiDAR Depth Constraint Builder for 23D SR-ESKF (Task 7B)."""

from typing import Tuple, Optional
import numpy as np
from app.services.vio_core.state import NominalState, StateIndex as I
from app.services.vio_core.math_utils import skew_symmetric
from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays


SPAD_FACTORY_SCALE_SIGMA: float = 0.025  # VL53L8CX datasheet factory scale 1-sigma (matches 0.02 + 0.03*d)
SPAD_SCALE_CORR_TIME_S: float = 1.0      # Continuous-time correlation horizon (seconds)
SPAD_SCALE_DT_MIN_S: float = 0.015       # Upper camera rate cap (~67 Hz)
SPAD_SCALE_DT_MAX_S: float = 0.10        # Lower rate cap (~10 Hz) to prevent variance collapse across pauses


def compute_adaptive_ray_noise(depth: float, alpha_deg: float = 1.0) -> float:
    """Compute adaptive ray noise model R_lidar(alpha, d) = sigma_range^2 + (d * tan(alpha))^2.

    Args:
        depth (float): SPAD depth measurement in meters.
        alpha_deg (float): Field of view per zone in degrees (default: 1.0).

    Returns:
        float: Calculated ray noise variance in m^2.
    """
    d = max(0.0, float(depth))
    alpha_rad = np.deg2rad(alpha_deg)
    sigma_range = 0.02 + 0.03 * d
    r_noise = (sigma_range ** 2) + ((d * np.tan(alpha_rad)) ** 2)
    return float(r_noise)


def build_point_to_point_constraint(
    state: NominalState,
    p_b: np.ndarray,
    p_ref_w: np.ndarray,
    z_meas: Optional[float] = None,
    s_L: float = 1.0,
    alpha_deg: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build point-to-point LiDAR constraint against anchored reference point in World frame.

    Measurement model: h(x) = ||p_w - p_ref_w|| where p_w = R_wb * (s_L * p_b) + p
    Residual: y = z_meas - h(x) (or -||p_w - p_ref_w|| if z_meas is None)
    Jacobians:
        H[0, I.POS] = (p_w - p_ref_w) / z_pred
        H[0, I.ORI] = -((p_w - p_ref_w) / z_pred).T @ (R_wb @ skew(s_L * p_b))
        H[0, I.SL]  = ((p_w - p_ref_w) / z_pred).T @ (R_wb @ p_b)
    """
    p_b_arr = np.asarray(p_b, dtype=np.float64).reshape(3)
    p_ref_arr = np.asarray(p_ref_w, dtype=np.float64).reshape(3)
    s_L_val = float(s_L)

    R_wb = np.asarray(state.R, dtype=np.float64)
    p_w_base = np.asarray(state.p, dtype=np.float64)

    p_w_meas = R_wb @ (s_L_val * p_b_arr) + p_w_base
    diff = p_w_meas - p_ref_arr
    z_pred = float(np.linalg.norm(diff))

    target = float(z_meas) if z_meas is not None else 0.0
    y = np.array([target - z_pred], dtype=np.float64)

    H = np.zeros((1, I.DIM), dtype=np.float64)
    if z_pred > 1e-9:
        u_w = diff / z_pred
        H[0, I.POS] = u_w
        H[0, I.ORI] = -(u_w @ (R_wb @ skew_symmetric(s_L_val * p_b_arr)))
        H[0, I.SL] = float(u_w @ (R_wb @ p_b_arr))
    else:
        H[0, I.POS] = np.zeros(3, dtype=np.float64)
        H[0, I.ORI] = np.zeros(3, dtype=np.float64)
        H[0, I.SL] = 0.0

    r_var = compute_adaptive_ray_noise(max(z_pred, float(np.linalg.norm(p_b_arr))), alpha_deg)
    R_cov = np.array([[r_var]], dtype=np.float64)
    return y, H, R_cov


def build_local_plane_constraint(
    state: NominalState,
    p_b: np.ndarray,
    n_w: np.ndarray,
    d_w: float,
    s_L: float = 1.0,
    alpha_deg: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build point-to-plane LiDAR constraint against anchored reference plane in World frame.

    Plane equation: n_w.T * p + d_w = 0, where ||n_w|| = 1.
    Measurement model: h(x) = n_w.T * (R_wb * (s_L * p_b) + p) + d_w
    Residual: y = 0.0 - h(x) = - (n_w.T * p_w + d_w)
    Jacobians:
        H[0, I.POS] = n_w
        H[0, I.ORI] = -n_w.T @ (R_wb @ skew(s_L * p_b))
        H[0, I.SL]  = n_w.T @ (R_wb @ p_b)
    """
    p_b_arr = np.asarray(p_b, dtype=np.float64).reshape(3)
    n_w_arr = np.asarray(n_w, dtype=np.float64).reshape(3)
    norm_n = np.linalg.norm(n_w_arr)
    if norm_n > 1e-9:
        n_w_arr = n_w_arr / norm_n

    R_wb = np.asarray(state.R, dtype=np.float64)
    p_w_base = np.asarray(state.p, dtype=np.float64)
    s_L_val = float(s_L)

    p_w_meas = R_wb @ (s_L_val * p_b_arr) + p_w_base
    z_pred = float(np.dot(n_w_arr, p_w_meas) + d_w)

    y = np.array([-z_pred], dtype=np.float64)

    H = np.zeros((1, I.DIM), dtype=np.float64)
    H[0, I.POS] = n_w_arr
    H[0, I.ORI] = -(n_w_arr @ (R_wb @ skew_symmetric(s_L_val * p_b_arr)))
    H[0, I.SL] = float(np.dot(n_w_arr, R_wb @ p_b_arr))

    r_var = compute_adaptive_ray_noise(float(np.linalg.norm(p_b_arr)), alpha_deg)
    R_cov = np.array([[r_var]], dtype=np.float64)
    return y, H, R_cov


def build_spad_lidar_constraint(
    p_spad: np.ndarray,
    d_spad: float,
    s_L: float = 1.0,
    alpha_deg: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build single SPAD LiDAR depth measurement constraint (body/sensor relative).

    Args:
        p_spad (np.ndarray): 3D predicted position vector in body/sensor frame (3,).
        d_spad (float): Measured SPAD depth in meters.
        s_L (float): LiDAR scale factor (default: 1.0).
        alpha_deg (float): FOV per zone in degrees (default: 1.0).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - y: Residual (1,) = d_spad - d_pred
            - H: Jacobian (1, 23) w.r.t 23D state error vector
            - R_cov: Covariance matrix (1, 1)
    """
    p = np.asarray(p_spad, dtype=np.float64)
    norm_p = float(np.linalg.norm(p))
    d_pred = float(s_L * norm_p)

    y = np.array([float(d_spad) - d_pred], dtype=np.float64)

    H = np.zeros((1, I.DIM), dtype=np.float64)
    if norm_p > 1e-9:
        H[0, I.POS] = s_L * (p / norm_p)
    else:
        H[0, I.POS] = np.zeros(3, dtype=np.float64)

    # Orientation derivative for distance ||p|| is zero vector (3,)
    H[0, I.ORI] = np.zeros(3, dtype=np.float64)

    # Scale factor derivative w.r.t s_L: norm_p
    H[0, I.SL] = norm_p

    r_var = compute_adaptive_ray_noise(d_spad, alpha_deg)
    R_cov = np.array([[r_var]], dtype=np.float64)

    return y, H, R_cov


def build_spad_scale_prior_constraint(
    state: NominalState,
    dt_cam: float,
    *,
    target_scale: float = 1.0,
    sigma_factory: float = SPAD_FACTORY_SCALE_SIGMA,
    tau_corr_s: float = SPAD_SCALE_CORR_TIME_S,
    dt_min_s: float = SPAD_SCALE_DT_MIN_S,
    dt_max_s: float = SPAD_SCALE_DT_MAX_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pause-clamped continuous-time factory scale prior constraint for SPAD LiDAR state.sl.

    Enforces an FPS-invariant information rate 1 / (sigma_factory^2 * tau_corr_s) per second
    within dt_cam in [dt_min_s, dt_max_s], preventing multi-second tracking pauses from
    collapsing measurement variance and kicking position via Cov(p, sl).

    Args:
        state (NominalState): Current 23D ESKF nominal state.
        dt_cam (float): Camera frame interval in seconds.
        target_scale (float): Factory nominal SPAD scale target (default: 1.0).
        sigma_factory (float): 1-sigma factory scale uncertainty over tau_corr_s.
        tau_corr_s (float): Continuous-time correlation horizon in seconds.
        dt_min_s (float): Lower bound clamp on camera frame interval in seconds.
        dt_max_s (float): Upper bound clamp on camera frame interval in seconds.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - y: Residual (1,) = target_scale - state.sl
            - H: Jacobian (1, 23) with H[0, I.SL] = 1.0
            - R_cov: Covariance matrix (1, 1)
    """
    dt_lo = max(float(dt_min_s), 1e-6)
    dt_hi = max(float(dt_max_s), dt_lo)
    dt_raw = float(dt_cam) if np.isfinite(dt_cam) and dt_cam > 0.0 else dt_lo
    dt_eff = min(max(dt_raw, dt_lo), dt_hi)

    sigma_frame = float(sigma_factory) * float(np.sqrt(max(float(tau_corr_s), 1e-9) / dt_eff))
    y = np.array([float(target_scale) - float(state.sl)], dtype=np.float64)
    H = np.zeros((1, I.DIM), dtype=np.float64)
    H[0, I.SL] = 1.0
    R_cov = np.array([[sigma_frame ** 2]], dtype=np.float64)
    return y, H, R_cov


class LidarConstraintBuilder:
    """Builder for incorporating 8x8 SPAD LiDAR depth measurements into the 23D SR-ESKF."""

    def __init__(
        self,
        T_lidar_camera: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        alpha_deg: float = 1.0,
    ) -> None:
        """Initialize LidarConstraintBuilder.

        Args:
            T_lidar_camera (Optional[np.ndarray]): 4x4 Extrinsic transform from SPAD LiDAR to Camera.
            K (Optional[np.ndarray]): 3x3 Camera intrinsic matrix.
            alpha_deg (float): FOV per zone in degrees (default: 1.0).
        """
        if T_lidar_camera is None:
            self.T_lidar_camera = np.eye(4, dtype=np.float64)
        else:
            self.T_lidar_camera = np.asarray(T_lidar_camera, dtype=np.float64)

        self.R_lc = self.T_lidar_camera[:3, :3]
        self.t_lc = self.T_lidar_camera[:3, 3]

        if K is None:
            self.K = np.eye(3, dtype=np.float64)
        else:
            self.K = np.asarray(K, dtype=np.float64)

        self.alpha_deg = float(alpha_deg)

    def zone_to_ray(self, zone_idx: int) -> np.ndarray:
        """Convert 8x8 SPAD grid zone index (0..63) to a unit ray direction vector in LiDAR frame.

        Args:
            zone_idx (int): Zone index from 0 to 63.

        Returns:
            np.ndarray: 3D unit direction ray vector (3,) pointing in +z direction.
        """
        row = zone_idx // 8
        col = zone_idx % 8
        fov_rad = np.deg2rad(self.alpha_deg)

        theta_x = (col - 3.5) * fov_rad
        theta_y = (row - 3.5) * fov_rad

        ray = np.array([np.tan(theta_x), np.tan(theta_y), 1.0], dtype=np.float64)
        norm_ray = np.linalg.norm(ray)
        if norm_ray > 1e-9:
            ray = ray / norm_ray
        return ray

    def build_measurement(
        self,
        state: NominalState,
        lidar_zones: np.ndarray,
        lidar_status: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build batch measurement innovation, Jacobian, and covariance for valid SPAD zones.

        Args:
            state (NominalState): Current 23D ESKF nominal state.
            lidar_zones (np.ndarray): Array of 64 SPAD depth readings.
            lidar_status (Optional[np.ndarray]): Array of 64 status codes (5 = valid).

        Returns:
            Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
                - innovations: (N,) depth residuals
                - H: (N, 23) stacked measurement Jacobians
                - R_cov: (N, N) measurement covariance matrix
                Or None if no valid zones are present.
        """
        zones = np.asarray(lidar_zones, dtype=np.float64).flatten()
        valid_mask = (zones >= 0.1) & (zones <= 8.0)

        if lidar_status is not None:
            status = np.asarray(lidar_status, dtype=int).flatten()
            valid_mask &= (status == 5)

        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) == 0:
            return None

        n_valid = len(valid_indices)
        innovations = np.zeros(n_valid, dtype=np.float64)
        H = np.zeros((n_valid, I.DIM), dtype=np.float64)
        R_cov = np.zeros((n_valid, n_valid), dtype=np.float64)

        for i, idx in enumerate(valid_indices):
            z_meas = float(zones[idx])
            ray_l = self.zone_to_ray(idx)
            p_l = ray_l * z_meas
            p_c = self.R_lc @ p_l + self.t_lc

            y_single, H_single, R_single = build_spad_lidar_constraint(
                p_spad=p_c,
                d_spad=z_meas,
                s_L=state.sl,
                alpha_deg=self.alpha_deg,
            )

            innovations[i] = y_single[0]
            H[i, :] = H_single[0, :]
            R_cov[i, i] = R_single[0, 0]

        return innovations, H, R_cov

    def build_point_to_point_constraint(
        self,
        state: NominalState,
        p_b: np.ndarray,
        p_ref_w: np.ndarray,
        z_meas: Optional[float] = None,
        s_L: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convenience method calling module-level build_point_to_point_constraint."""
        scale = s_L if s_L is not None else state.sl
        return build_point_to_point_constraint(
            state=state,
            p_b=p_b,
            p_ref_w=p_ref_w,
            z_meas=z_meas,
            s_L=scale,
            alpha_deg=self.alpha_deg,
        )

    def build_local_plane_constraint(
        self,
        state: NominalState,
        p_b: np.ndarray,
        n_w: np.ndarray,
        d_w: float,
        s_L: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convenience method calling module-level build_local_plane_constraint."""
        scale = s_L if s_L is not None else state.sl
        return build_local_plane_constraint(
            state=state,
            p_b=p_b,
            n_w=n_w,
            d_w=d_w,
            s_L=scale,
            alpha_deg=self.alpha_deg,
        )
