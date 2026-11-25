from contextlib import nullcontext
import json
import logging
import math
import os
import threading
import warnings
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

logger = logging.getLogger(__name__)

def normalize_quaternions_vectorized(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion(s) to unit length, keeping trajectory continuity.
    
    Safely falls back to identity [0, 0, 0, 1] on NaN, infinite, or degenerate inputs.
    Supports both 1D (4,) and 2D (N, 4) arrays.
    """
    q_arr = np.array(q, dtype=np.float64)
    original_ndim = q_arr.ndim
    
    if original_ndim == 1:
        q_arr = q_arr[np.newaxis, :]
        
    if q_arr.ndim != 2 or q_arr.shape[1] != 4:
        raise ValueError("Quaternion array must be shape (4,) or (N, 4).")
        
    # Guard: Replace NaNs/Infs with identity [0, 0, 0, 1]
    invalid_rows = np.any(~np.isfinite(q_arr), axis=1)
    q_arr[invalid_rows] = np.array([0.0, 0.0, 0.0, 1.0])
    
    norms = np.linalg.norm(q_arr, axis=1, keepdims=True)
    
    # Guard: Handle zero-norm rows using indexing instead of squeeze to prevent shape crashes when N=1
    zero_norm = (norms < 1e-8)[:, 0]
    q_arr[zero_norm] = np.array([0.0, 0.0, 0.0, 1.0])
    norms[zero_norm] = 1.0
    
    q_norm = q_arr / norms
    
    # Trajectory alignment: ensure continuity by preventing antipodal sign jumps
    if q_norm.shape[0] > 1:
        for i in range(1, q_norm.shape[0]):
            if np.dot(q_norm[i], q_norm[i-1]) < 0:
                q_norm[i] = -q_norm[i]
    else:
        # Standalone quaternion: keep qw >= 0
        if q_norm[0, 3] < 0:
            q_norm[0] = -q_norm[0]
            
    if original_ndim == 1:
        return q_norm[0]
    return q_norm

def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    """Wrapper calling the vectorized, trajectory-aware normalizer."""
    return normalize_quaternions_vectorized(q)

def parse_4x4_pose_matrix(flat_matrix: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Extract translation [tx, ty, tz] and normalized quaternion from 4x4 transform matrix.
    
    Assumes standard column-major array convention (ARCore/ARKit/OpenGL).
    Uses SVD-based projection to SO(3) to prevent Rotation.from_matrix from crashing.
    """
    T = flat_matrix.reshape((4, 4), order='F')  # Fix: column-major reshape to prevent coordinate swapping
    t = T[0:3, 3]
    R = T[0:3, 0:3]
    
    # Orthonormalize R using SVD
    U, S, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        Vt[-1, :] *= -1
        R_ortho = U @ Vt
        
    r_obj = Rotation.from_matrix(R_ortho)
    q = r_obj.as_quat()
    q = normalize_quaternion(q)
    return float(t[0]), float(t[1]), float(t[2]), q


def _is_schema2(data: dict) -> bool:
    return isinstance(data, dict) and "lidar_to_camera" in data


def _T_from_schema2(data: dict) -> tuple[np.ndarray, np.ndarray]:
    l2c = data["lidar_to_camera"]
    R_flat = np.asarray(l2c["rotation_row_major_3x3"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(l2c["translation_meters"], dtype=np.float64)
    T_lidar = np.eye(4)
    T_lidar[0:3, 0:3] = R_flat
    T_lidar[0:3, 3] = t
    T_imu = np.eye(4)
    T_imu[0:3, 0:3] = np.diag([1.0, -1.0, -1.0])
    return T_imu, T_lidar


def _rays_from_schema2(data: dict) -> list[list[float]] | None:
    rays_in = data.get("tof_rays_lidar")
    if not isinstance(rays_in, list) or len(rays_in) != 64:
        return None
    ordered = sorted(rays_in, key=lambda r: int(r["zone"]))
    out = []
    for item in ordered:
        v = np.array([float(item["x"]), float(item["y"]), float(item["z"])], dtype=np.float64)
        n = np.linalg.norm(v)
        if n < 1e-12:
            raise ValueError("tof_rays_lidar contains a zero vector")
        denom = abs(float(v[2])) if abs(float(v[2])) > 1e-6 else float(n)
        out.append((v / denom).tolist())
    return out


def load_extrinsics(calibration_path: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Load T_imu_camera and T_lidar_camera 4x4 matrices from calibration.json, raising explicit validation errors."""
    default_T_lidar = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.03],
        [0.0, 0.0, 0.0, 1.0]
    ])
    default_T_imu = np.array([
        [1.0,  0.0,  0.0,  0.0],
        [0.0, -1.0,  0.0,  0.05],
        [0.0,  0.0, -1.0, -0.01],
        [0.0,  0.0,  0.0,  1.0]
    ])

    if not calibration_path or not os.path.exists(calibration_path):
        # Return defaults when calibration file doesn't exist (expected developer setup)
        return default_T_imu, default_T_lidar

    try:
        with open(calibration_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if _is_schema2(data):
            return _T_from_schema2(data)

        def make_matrix(cfg_key):
            if cfg_key not in data:
                raise KeyError(f"Key '{cfg_key}' missing from calibration config.")
            cfg = data[cfg_key]
            if "quaternion_xyzw" not in cfg or "translation_m" not in cfg:
                raise ValueError(f"quaternion_xyzw or translation_m missing in key '{cfg_key}'.")
            q = np.array(cfg["quaternion_xyzw"])
            if len(q) != 4:
                raise ValueError(f"quaternion_xyzw must be of length 4, got {len(q)}")
            q = normalize_quaternion(q)
            t = np.array(cfg["translation_m"])
            if len(t) != 3:
                raise ValueError(f"translation_m must be of length 3, got {len(t)}")
            R = Rotation.from_quat(q).as_matrix()
            T = np.eye(4)
            T[0:3, 0:3] = R
            T[0:3, 3] = t
            return T
            
        T_imu = make_matrix("T_imu_camera")
        T_lidar = make_matrix("T_lidar_camera")
        return T_imu, T_lidar
    except Exception as exc:
        raise ValueError(f"Failed to parse calibration file at {calibration_path}: {exc}") from exc


T_GL_CV = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


VL53L8CX_VALID_STATUSES: tuple[int, ...] = (5, 9)


def _display_to_camera_sensor_rotation(rot_deg: int | float | str | None) -> np.ndarray:
    """Return 3x3 rotation R_disp_cam from Camera Sensor frame to Portrait Display frame.

    Matches compute_lidar_zone_mapping:
      - theta = 0 deg:   X_disp = +X_cam, Y_disp = +Y_cam
      - theta = 90 deg:  X_disp = -Y_cam, Y_disp = +X_cam
      - theta = 180 deg: X_disp = -X_cam, Y_disp = -Y_cam
      - theta = 270 deg: X_disp = +Y_cam, Y_disp = -X_cam
    """
    if rot_deg is None:
        return np.eye(3, dtype=np.float64)
    try:
        theta = int(round(float(rot_deg))) % 360
    except (ValueError, TypeError):
        return np.eye(3, dtype=np.float64)
    if theta == 90:
        return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if theta == 180:
        return np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if theta == 270:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64)


display_to_camera_sensor_rotation = _display_to_camera_sensor_rotation


def resolve_sensor_to_vio_rotation(
    rot_deg: int | float | str | None,
    img_w: int | None = None,
    img_h: int | None = None,
    R_wc_all: np.ndarray | None = None,
    g_world: np.ndarray | None = None,
    *,
    camera_frame_convention: str | None = None,
    pose_df: pd.DataFrame | None = None,
    already_sensor_frame: bool | None = None,
    pose_source: str | None = None,
) -> np.ndarray:
    """Deterministically resolve the 3x3 rotation R_dc from Camera Sensor frame to VIO Pose frame."""
    if camera_frame_convention == "sensor_opencv" or already_sensor_frame is True:
        return np.eye(3, dtype=np.float64)
    if pose_source == "server_vio":
        return np.eye(3, dtype=np.float64)
    if pose_df is not None and isinstance(pose_df, pd.DataFrame):
        if pose_df.attrs.get("camera_frame_convention") == "sensor_opencv":
            return np.eye(3, dtype=np.float64)
        if pose_df.attrs.get("pose_source") == "server_vio":
            return np.eye(3, dtype=np.float64)

    r_dc_cand = _display_to_camera_sensor_rotation(rot_deg)
    if np.allclose(r_dc_cand, np.eye(3)):
        return np.eye(3, dtype=np.float64)
    if img_w is not None and img_h is not None and int(img_w) <= int(img_h):
        return np.eye(3, dtype=np.float64)
    if R_wc_all is None:
        return r_dc_cand
    R_arr = np.asarray(R_wc_all, dtype=np.float64)
    if R_arr.ndim == 2 and R_arr.shape == (3, 3):
        R_arr = R_arr[None, :, :]
    if R_arr.ndim != 3 or R_arr.shape[0] == 0 or R_arr.shape[1:] != (3, 3):
        return r_dc_cand
    g_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if g_world is not None:
        g_in = np.asarray(g_world, dtype=np.float64).reshape(-1)
        if g_in.size >= 3 and np.all(np.isfinite(g_in[:3])) and float(np.linalg.norm(g_in[:3])) > 1e-6:
            g_vec = g_in[:3] / float(np.linalg.norm(g_in[:3]))
    g_cam = np.einsum("nij,i->nj", R_arr, g_vec)
    non_steep = np.abs(g_cam[:, 2]) < 0.85
    g_sub = g_cam[non_steep] if int(np.count_nonzero(non_steep)) >= 5 else g_cam
    med_x = float(np.median(np.abs(g_sub[:, 0])))
    med_y = float(np.median(np.abs(g_sub[:, 1])))
    if med_y > med_x and med_y >= 0.25:
        return r_dc_cand
    return np.eye(3, dtype=np.float64)


def chain_wahba_to_lidar_camera_extrinsics(
    T_lidar_raw: np.ndarray,
    R_phone_hub: np.ndarray | None,
    rot_deg: int | float | str | None = 90,
    extrinsics_calibrated: bool | None = None,
) -> np.ndarray:
    """Chain R_phone_hub (from Gyro Wahba) into T_lidar_camera for remapped camera-frame zones.

    Because remap_lidar_zones_to_camera_frame already maps the 8x8 VL53L8CX zones from the
    Hub/Display orientation into the Camera Sensor frame, an uncalibrated bootstrap rotation
    of diag(-1, -1, 1) double-flips the LiDAR rays by 180 degrees. When R_phone_hub is available,
    the residual physical tilt between Hub IMU and Phone Display is R_disp_hub = T_GL_CV[:3,:3].T @ R_phone_hub,
    which is mapped into the Camera Sensor frame via R_disp_cam.
    """
    T_out = np.asarray(T_lidar_raw, dtype=np.float64).copy()
    if T_out.shape != (4, 4):
        return np.eye(4, dtype=np.float64)
    R0 = T_out[:3, :3]
    is_inverted_bootstrap = (not bool(extrinsics_calibrated)) and (R0[0, 0] < -0.5) and (R0[1, 1] < -0.5)
    if R_phone_hub is not None:
        R_ph = np.asarray(R_phone_hub, dtype=np.float64)
        if R_ph.shape == (3, 3) and np.all(np.isfinite(R_ph)):
            R_disp_hub = T_GL_CV[:3, :3].T @ R_ph
            # Verify R_disp_hub is close to identity (valid physical mount tilt < 15 deg)
            trace_val = float(np.trace(R_disp_hub))
            if trace_val > 2.80:
                R_dc = _display_to_camera_sensor_rotation(rot_deg)
                R_cam_lidar = R_dc.T @ R_disp_hub @ R_dc
                T_out[:3, :3] = _svd_so3(R_cam_lidar)
                if is_inverted_bootstrap:
                    # Also rotate lever arm translation from display/bootstrap frame to camera sensor frame
                    T_out[:3, 3] = R_dc.T @ T_out[:3, 3]
                return T_out
    if is_inverted_bootstrap:
        R_dc = _display_to_camera_sensor_rotation(rot_deg)
        T_out[:3, :3] = np.eye(3, dtype=np.float64)
        T_out[:3, 3] = R_dc.T @ T_out[:3, 3]
    return T_out


def load_T_bc(session_dir: str) -> np.ndarray:
    ext_path = os.path.join(session_dir, "processed_extrinsics.json")
    manifest_path = os.path.join(session_dir, "manifest.json")
    meaning = ""
    T_raw = None
    rot_deg = None
    if os.path.isfile(ext_path):
        with open(ext_path, encoding="utf-8") as f:
            data = json.load(f)
        meaning = str(data.get("T_imu_camera_meaning") or "")
        arr = np.asarray(data.get("T_imu_camera"), dtype=np.float64)
        if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
            T_raw = arr
        if "camera_sensor_to_display_rotation_deg" in data:
            rot_deg = data.get("camera_sensor_to_display_rotation_deg")
    if rot_deg is None and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as mf:
                mdata = json.load(mf)
            _, _, raw_rot = _extract_raw_lidar_display_metadata(mdata)
            if raw_rot is not None:
                rot_deg = raw_rot
        except Exception:
            pass
    if T_raw is None:
        T_raw, _, meta = load_session_extrinsics(session_dir)
        meaning = str(meta.get("T_imu_camera_meaning") or meaning)
    schema13 = meaning == "phone_imu_android_device_screen_to_arcore_sensor_image"
    if schema13 and np.allclose(T_raw[:3, :3], T_GL_CV[:3, :3], atol=1e-3):
        T_out = T_raw.copy()
    elif schema13:
        T_out = (T_raw @ T_GL_CV).copy()
    else:
        T_out = T_raw.copy()
    if rot_deg is not None:
        R_dc = _display_to_camera_sensor_rotation(rot_deg)
        T_out[:3, :3] = T_out[:3, :3] @ R_dc
    return T_out



def load_camera_intrinsics(path: str) -> np.ndarray:
    """Load package §4.4 camera_matrix.csv as a 3x3 matrix. Fail-closed; no default K."""
    try:
        if not os.path.isfile(path):
            raise OSError("missing camera_matrix.csv")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            arr = np.loadtxt(path, delimiter=",", encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError("Invalid camera_matrix.csv.") from exc

    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError("Invalid camera_matrix.csv.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Invalid camera_matrix.csv.")
    if float(arr[0, 0]) <= 0.0 or float(arr[1, 1]) <= 0.0:
        raise ValueError("Invalid camera_matrix.csv.")
    return arr

def interpolate_vio_poses(vio_timestamps_ns: np.ndarray, translations: np.ndarray, quaternions: np.ndarray, target_timestamps_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate translations and SLERP interpolate quaternions of VIO poses at target timestamps.
    
    Timestamps are internally shifted to zero relative to the first timestamp to prevent
    float64 truncation errors during SLERP.
    """
    if len(target_timestamps_ns) == 0:
        return np.empty((0, 3)), np.empty((0, 4))
        
    sort_idx = np.argsort(vio_timestamps_ns)
    t_vio = vio_timestamps_ns[sort_idx]
    x_vio = translations[sort_idx]
    q_vio = quaternions[sort_idx]
    
    # Guard empty inputs
    if len(t_vio) == 0:
        raise ValueError("VIO dataset contains zero records.")
        
    # Guard: handle single VIO frame datasets or degenerate inputs
    if len(t_vio) < 2:
        x_interp = np.tile(x_vio[0], (len(target_timestamps_ns), 1))
        q_interp = np.tile(q_vio[0], (len(target_timestamps_ns), 1))
        return x_interp, q_interp

    # Deduplicate non-strictly increasing VIO timestamps
    if not np.all(np.diff(t_vio) > 0):
        t_vio, unique_indices = np.unique(t_vio, return_index=True)
        x_vio = x_vio[unique_indices]
        q_vio = q_vio[unique_indices]
        if len(t_vio) < 2:
            x_interp = np.tile(x_vio[0], (len(target_timestamps_ns), 1))
            q_interp = np.tile(q_vio[0], (len(target_timestamps_ns), 1))
            return x_interp, q_interp

    # Shift time origin to 0 to prevent float64 truncation precision loss
    t0 = t_vio[0]
    t_vio_shifted = (t_vio - t0).astype(np.float64)
    t_target_shifted = (target_timestamps_ns - t0).astype(np.float64)
    
    # Ensure targets are within boundaries to avoid extrapolation errors
    t_min, t_max = t_vio_shifted[0], t_vio_shifted[-1]
    t_target_clipped = np.clip(t_target_shifted, t_min, t_max)
    
    # Linear interpolation for translations
    x_interp = np.zeros((len(t_target_clipped), 3))
    for i in range(3):
        x_interp[:, i] = np.interp(t_target_clipped, t_vio_shifted, x_vio[:, i])
        
    # Align VIO quaternions before Slerp fitting to prevent spin artifacts
    q_vio_aligned = normalize_quaternions_vectorized(q_vio)

    # Standardize VIO rotations from OpenGL (+X, +Y, -Z) to OpenCV (+X, -Y, +Z)
    # This represents a 180-degree rotation around the X-axis: q_cv = q_gl * [1, 0, 0, 0]
    q_x_180 = np.array([1.0, 0.0, 0.0, 0.0])
    rot_gl = Rotation.from_quat(q_vio_aligned)
    rot_cv = rot_gl * Rotation.from_quat(q_x_180)
    
    # SLERP interpolation for rotations
    slerp = Slerp(t_vio_shifted, rot_cv)
    rot_interp = slerp(t_target_clipped)
    q_interp = rot_interp.as_quat()
    
    # Re-normalize and preserve temporal continuity (dot_product check)
    q_interp = normalize_quaternions_vectorized(q_interp)
    return x_interp, q_interp

def project_lidar_rays(pinhole: bool = False, fov_deg: float = 45.0) -> np.ndarray:
    """Compute 64 ray direction vectors for the 8x8 VL53L8CX ToF sensor.
    
    Adheres strictly to OpenCV conventions (X-right, Y-down, Z-forward) and utilizes
    physically accurate equiangular spacing for the VL53L8CX ToF sensor.
    When pinhole=True, rays are normalized to the pinhole image plane r_z = 1.0
    to match perpendicular Z-depth reported by the VL53L8CX sensor.
    """
    step_rad = np.deg2rad(fov_deg / 8.0)
    cols = np.arange(8, dtype=np.float64)
    rows = np.arange(8, dtype=np.float64)
    rx = np.tan((cols - 3.5) * step_rad)
    ry = np.tan((rows - 3.5) * step_rad)
    CC, RR = np.meshgrid(rx, ry)
    ZZ = np.ones_like(CC)
    rays = np.stack([CC, RR, ZZ], axis=-1).reshape(-1, 3)
    if pinhole:
        return rays
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def load_session_extrinsics(session_dir: str) -> tuple[np.ndarray, np.ndarray, dict]:
    schema2 = os.path.join(session_dir, "lidar_camera_extrinsics.json")
    calib = os.path.join(session_dir, "calibration.json")
    if os.path.isfile(schema2):
        T_imu, T_lidar = load_extrinsics(schema2)
        with open(schema2, encoding="utf-8") as f:
            data = json.load(f)
        rays = _rays_from_schema2(data)
        if rays is None:
            rays = project_lidar_rays(pinhole=True)
            ray_frame, source = "opencv_camera", "analytic_vl53l8cx"
        else:
            ray_frame, source = "lidar_optical", "tof_rays_lidar"
        meaning = "phone_imu_android_device_screen_to_arcore_sensor_image"
    elif os.path.isfile(calib):
        T_imu, T_lidar = load_extrinsics(calib)
        rays = project_lidar_rays(pinhole=True)
        ray_frame, source = "opencv_camera", "analytic_vl53l8cx"
        meaning = "calibration_json_T_imu_camera"
        data = {}
    else:
        T_imu, T_lidar = load_extrinsics(None)
        rays = project_lidar_rays(pinhole=True)
        ray_frame, source = "opencv_camera", "analytic_vl53l8cx"
        meaning = "default_T_imu_camera"
        data = {}
    return T_imu, T_lidar, {
        "T_imu_camera_meaning": meaning,
        "ray_frame": ray_frame,
        "source": source,
        "rays": rays,
        "extrinsics_source": data.get("source") or data.get("extrinsics_source"),
        "extrinsics_calibrated": data.get("extrinsics_calibrated"),
    }


TOF_Z_MIN_M = 0.05
TOF_Z_MAX_M = 8.0


def _extract_raw_lidar_display_metadata(
    manifest: dict | None,
) -> tuple[bool | None, bool | None, int | None]:
    """Internal helper to extract raw display metadata without applying fallback defaults."""
    if not isinstance(manifest, dict):
        return None, None, None

    streams_rgb = {}
    streams = manifest.get("streams")
    if isinstance(streams, dict) and isinstance(streams.get("rgb"), dict):
        streams_rgb = streams["rgb"]

    flip_h_val = manifest.get("lidar_heatmap_display_flip_h")
    if flip_h_val is None:
        flip_h_val = streams_rgb.get("lidar_heatmap_display_flip_h")
    flip_h = bool(flip_h_val) if flip_h_val is not None else None

    flip_v_val = manifest.get("lidar_heatmap_display_flip_v")
    if flip_v_val is None:
        flip_v_val = streams_rgb.get("lidar_heatmap_display_flip_v")
    flip_v = bool(flip_v_val) if flip_v_val is not None else None

    rot_deg_val = manifest.get("camera_sensor_to_display_rotation_deg")
    if rot_deg_val is None:
        rot_deg_val = streams_rgb.get("camera_sensor_to_display_rotation_deg")
    if rot_deg_val is not None:
        try:
            rot_deg = int(round(float(rot_deg_val)))
        except (ValueError, TypeError):
            rot_deg = None
    else:
        rot_deg = None

    return flip_h, flip_v, rot_deg


def extract_lidar_display_metadata(
    manifest: dict | None,
    default_flip_h: bool = False,
    default_flip_v: bool = False,
    default_rot_deg: int = 90,
) -> tuple[bool, bool, int]:
    """Extract LiDAR heatmap display flip and rotation metadata from manifest.json.
    
    Checks both root level and streams.rgb block:
      - lidar_heatmap_display_flip_h: bool (default: False)
      - lidar_heatmap_display_flip_v: bool (default: False)
      - camera_sensor_to_display_rotation_deg: int in {0, 90, 180, 270} (default: 90)
      
    Returns: (flip_h, flip_v, rot_deg)
    """
    raw_h, raw_v, raw_rot = _extract_raw_lidar_display_metadata(manifest)
    flip_h = default_flip_h if raw_h is None else raw_h
    flip_v = default_flip_v if raw_v is None else raw_v
    rot_deg = default_rot_deg if raw_rot is None else raw_rot
    return flip_h, flip_v, rot_deg


def compute_lidar_zone_mapping(
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float | str = 0,
) -> np.ndarray:
    """Compute an index mapping array of length 64 from camera ray index to raw sensor distance index.
    
    The user aligns the LiDAR heatmap on the mobile screen (Display Frame, 8x8 grid with
    r_disp, c_disp in [0..7]).
    
    1. Mapping between user display cell and raw sensor index d_raw:
       r_raw = 7 - r_disp if flip_v else r_disp
       c_raw = 7 - c_disp if flip_h else c_disp
       raw_index = r_raw * 8 + c_raw
       
    2. The mobile display is rotated by theta = rot_deg (clockwise) relative to the raw camera sensor.
       To transform a zone from Display Frame back to Camera Sensor Frame, we rotate by -theta:
       - theta = 0 deg:   r_cam = r_disp,     c_cam = c_disp
       - theta = 90 deg:  r_cam = 7 - c_disp, c_cam = r_disp
       - theta = 180 deg: r_cam = 7 - r_disp, c_cam = 7 - c_disp
       - theta = 270 deg: r_cam = c_disp,     c_cam = 7 - r_disp
       
    3. The distance assigned to ray (r_cam, c_cam) (index r_cam * 8 + c_cam) is d_raw[raw_index].
       Therefore, mapping[cam_index] = raw_index.
    """
    mapping = np.zeros(64, dtype=np.int64)
    try:
        theta = int(round(float(rot_deg))) % 360
    except (ValueError, TypeError):
        theta = 90
    if theta not in (0, 90, 180, 270):
        theta = int(round(theta / 90.0)) * 90 % 360

    for r_disp in range(8):
        for c_disp in range(8):
            r_raw = (7 - r_disp) if flip_v else r_disp
            c_raw = (7 - c_disp) if flip_h else c_disp
            raw_index = r_raw * 8 + c_raw

            if theta == 0:
                r_cam = r_disp
                c_cam = c_disp
            elif theta == 90:
                r_cam = 7 - c_disp
                c_cam = r_disp
            elif theta == 180:
                r_cam = 7 - r_disp
                c_cam = 7 - c_disp
            else:  # theta == 270
                r_cam = c_disp
                c_cam = 7 - r_disp

            cam_index = r_cam * 8 + c_cam
            mapping[cam_index] = raw_index

    return mapping


def remap_lidar_zones_to_camera_frame(
    distances_m: np.ndarray | list[float],
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float | str = 0,
) -> np.ndarray:
    """Remap 64 VL53L8CX LiDAR zone distances to match the camera sensor frame."""
    d = np.asarray(distances_m)
    if d.size < 64:
        return d
    try:
        theta = int(round(float(rot_deg))) % 360
    except (ValueError, TypeError):
        theta = 0
    if not flip_h and not flip_v and theta == 0:
        return d
    mapping = compute_lidar_zone_mapping(flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)
    orig_shape = d.shape
    flat = d.reshape(-1)
    aligned = np.copy(flat)
    aligned[:64] = flat[mapping]
    return aligned.reshape(orig_shape)


def _resolve_deskew_rotation(
    R_deskew: np.ndarray | None = None,
    omega_cam: np.ndarray | None = None,
    dt_s: float | None = None,
) -> np.ndarray | None:
    if R_deskew is not None:
        try:
            Rd = np.asarray(R_deskew, dtype=np.float64)
            if Rd.shape == (3, 3) and np.all(np.isfinite(Rd)):
                return Rd
        except (ValueError, TypeError):
            pass
    if omega_cam is not None and dt_s is not None:
        try:
            w_vec = np.asarray(omega_cam, dtype=np.float64).reshape(3)
            dt_val = float(dt_s)
            if np.all(np.isfinite(w_vec)) and np.isfinite(dt_val) and abs(dt_val) > 0.0:
                return Rotation.from_rotvec(w_vec * dt_val).as_matrix()
        except (ValueError, TypeError):
            pass
    return None


def probe_session_image_size(
    session_dir: str | None = None,
    rgb_path: str | None = None,
    K: np.ndarray | None = None,
    default_size: tuple[int, int] = (640, 480),
) -> tuple[int, int]:
    """Read (width, height) dynamically from RGB image header first, falling back to K (2*cx, 2*cy)."""
    cand_paths: list[str] = []
    if rgb_path and os.path.isfile(rgb_path):
        cand_paths.append(rgb_path)
    if session_dir and os.path.isdir(session_dir):
        rgb_dir = os.path.join(session_dir, "rgb")
        if os.path.isdir(rgb_dir):
            try:
                for fn in sorted(os.listdir(rgb_dir)):
                    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                        fp = os.path.join(rgb_dir, fn)
                        if os.path.isfile(fp):
                            cand_paths.append(fp)
                            break
            except Exception:
                pass
    for p in cand_paths:
        try:
            from PIL import Image

            with Image.open(p) as im:
                w, h = im.size
                if w > 16 and h > 16:
                    return int(w), int(h)
        except Exception:
            pass
    if K is None and session_dir and os.path.isdir(session_dir):
        k_csv = os.path.join(session_dir, "camera_matrix.csv")
        if os.path.isfile(k_csv):
            try:
                K = load_camera_intrinsics(k_csv)
            except Exception:
                K = None
    if K is not None:
        try:
            k_arr = np.asarray(K, dtype=np.float64)
            if k_arr.shape == (3, 3) and k_arr[0, 2] > 16 and k_arr[1, 2] > 16:
                return int(round(float(k_arr[0, 2]) * 2.0)), int(round(float(k_arr[1, 2]) * 2.0))
        except Exception:
            pass
    return int(default_size[0]), int(default_size[1])


def compute_lidar_rgb_deskew_rotation(
    t_lidar_ns: int | float | None,
    t_rgb_ns: int | float | None,
    pose_df: pd.DataFrame | None = None,
    session_R_dc: np.ndarray | None = None,
    max_dt_ns: int = 100_000_000,
    imu_df: pd.DataFrame | None = None,
    R_bc: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ΔR = R_WC(t_rgb)^T @ R_WC(t_lidar) mapping camera frame at t_lidar to t_rgb."""
    if t_lidar_ns is None or t_rgb_ns is None:
        return np.eye(3, dtype=np.float64)
    try:
        tl = float(t_lidar_ns)
        tr = float(t_rgb_ns)
        if not (np.isfinite(tl) and np.isfinite(tr)):
            return np.eye(3, dtype=np.float64)
        if max(abs(tl), abs(tr)) < 1e8 and max(abs(tl), abs(tr)) > 0.0 and abs(tl - tr) < 1e4:
            tl *= 1e9
            tr *= 1e9
        dt_ns = abs(tl - tr)
        if dt_ns == 0.0 or dt_ns > float(max_dt_ns):
            return np.eye(3, dtype=np.float64)

        if isinstance(pose_df, pd.DataFrame) and not pose_df.empty:
            ts_col = (
                "device_timestamp_ns"
                if "device_timestamp_ns" in pose_df.columns
                else ("timestamp" if "timestamp" in pose_df.columns else None)
            )
            if ts_col is not None and all(c in pose_df.columns for c in ("qx", "qy", "qz", "qw")):
                pose_key = (
                    id(pose_df),
                    len(pose_df),
                    ts_col,
                    tuple(pose_df.columns),
                    _safe_cache_num(pose_df[ts_col].iloc[0]),
                    _safe_cache_num(pose_df[ts_col].iloc[-1]),
                    _safe_cache_num(pose_df["qx"].iloc[0]),
                    _safe_cache_num(pose_df["qw"].iloc[-1]),
                    _safe_cache_num(pose_df[ts_col].iloc[len(pose_df) // 2]),
                )
                with _MULTIFRAME_CACHE_LOCK:
                    pose_hit = pose_key in _DESKEW_POSE_CACHE
                    cached_pose = _DESKEW_POSE_CACHE.get(pose_key)
                if not pose_hit:
                    ts = pd.to_numeric(pose_df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
                    quats = (
                        pose_df[["qx", "qy", "qz", "qw"]]
                        .apply(pd.to_numeric, errors="coerce")
                        .to_numpy(dtype=np.float64)
                    )
                    valid = np.isfinite(ts) & np.all(np.isfinite(quats), axis=1)
                    cached_pose = None
                    if int(np.count_nonzero(valid)) >= 2:
                        ts_v_raw = ts[valid]
                        dt_v = float(np.median(np.abs(np.diff(ts_v_raw)))) if len(ts_v_raw) >= 2 else 0.0
                        med_abs_ts = float(np.median(np.abs(ts_v_raw)))
                        q_v = quats[valid]
                        order = np.argsort(ts_v_raw)
                        ts_v_raw = ts_v_raw[order]
                        q_v = q_v[order]
                        norms = np.linalg.norm(q_v, axis=1, keepdims=True)
                        ok_n = norms.reshape(-1) > 1e-8
                        if int(np.count_nonzero(ok_n)) >= 2:
                            ts_v_raw = ts_v_raw[ok_n]
                            q_v = q_v[ok_n] / norms[ok_n]
                            cached_pose = (ts_v_raw, q_v, dt_v, med_abs_ts)
                    with _MULTIFRAME_CACHE_LOCK:
                        if len(_DESKEW_POSE_CACHE) >= 8:
                            _DESKEW_POSE_CACHE.clear()
                        _DESKEW_POSE_CACHE[pose_key] = cached_pose

                if cached_pose is not None:
                    ts_v_raw, q_v, dt_v, med_abs_ts = cached_pose
                    ts_v = (
                        ts_v_raw * 1e9
                        if (dt_v < 1e4 and med_abs_ts < 1e11 and max(abs(tl), abs(tr)) >= 1e8)
                        else ts_v_raw
                    )

                    t_min, t_max = min(tl, tr), max(tl, tr)
                    pose_covers = (ts_v[0] - float(max_dt_ns) <= t_min) and (t_max <= ts_v[-1] + float(max_dt_ns))
                    if pose_covers:
                        for idx in (int(np.searchsorted(ts_v, t_min)), int(np.searchsorted(ts_v, t_max))):
                            if 0 < idx < len(ts_v):
                                if (ts_v[idx] - ts_v[idx - 1]) > float(max_dt_ns) * 2.0:
                                    pose_covers = False
                                    break

                    if pose_covers:
                        def _interp_R_wd(t_query: float) -> np.ndarray:
                            if t_query <= ts_v[0]:
                                return Rotation.from_quat(q_v[0]).as_matrix()
                            if t_query >= ts_v[-1]:
                                return Rotation.from_quat(q_v[-1]).as_matrix()
                            idx = int(np.searchsorted(ts_v, t_query))
                            t0, t1 = float(ts_v[idx - 1]), float(ts_v[idx])
                            q0, q1 = q_v[idx - 1], q_v[idx].copy()
                            if float(np.dot(q0, q1)) < 0.0:
                                q1 = -q1
                            if t1 > t0:
                                slerp_pair = Slerp([0.0, t1 - t0], Rotation.from_quat([q0, q1]))
                                return slerp_pair([t_query - t0])[0].as_matrix()
                            return Rotation.from_quat(q0).as_matrix()

                        R_wd_rgb = _interp_R_wd(tr)
                        R_wd_lidar = _interp_R_wd(tl)
                        R_dc = (
                            np.asarray(session_R_dc, dtype=np.float64)
                            if session_R_dc is not None and np.asarray(session_R_dc).shape == (3, 3)
                            else np.eye(3, dtype=np.float64)
                        )
                        R_wc_rgb = R_wd_rgb @ R_dc
                        R_wc_lidar = R_wd_lidar @ R_dc
                        return (R_wc_rgb.T @ R_wc_lidar).astype(np.float64)

        if isinstance(imu_df, pd.DataFrame) and not imu_df.empty and all(c in imu_df.columns for c in ("gx", "gy", "gz")):
            imu_ts_col = next(
                (c for c in ("device_timestamp_ns", "timestamp_nanos", "timestamp") if c in imu_df.columns),
                None,
            )
            if imu_ts_col is not None:
                imu_key = (
                    id(imu_df),
                    len(imu_df),
                    imu_ts_col,
                    tuple(imu_df.columns),
                    _safe_cache_num(imu_df[imu_ts_col].iloc[0]),
                    _safe_cache_num(imu_df[imu_ts_col].iloc[-1]),
                    _safe_cache_num(imu_df["gx"].iloc[0]),
                    _safe_cache_num(imu_df["gz"].iloc[-1]),
                )
                with _MULTIFRAME_CACHE_LOCK:
                    imu_hit = imu_key in _DESKEW_IMU_CACHE
                    cached_imu = _DESKEW_IMU_CACHE.get(imu_key)
                if not imu_hit:
                    its = pd.to_numeric(imu_df[imu_ts_col], errors="coerce").to_numpy(dtype=np.float64)
                    gyr = imu_df[["gx", "gy", "gz"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                    ok = np.isfinite(its) & np.all(np.isfinite(gyr), axis=1)
                    cached_imu = None
                    if int(np.count_nonzero(ok)) >= 1:
                        its_v_raw = its[ok]
                        dt_imu = float(np.median(np.abs(np.diff(its_v_raw)))) if len(its_v_raw) >= 2 else 0.0
                        med_abs_its = float(np.median(np.abs(its_v_raw)))
                        gyr_v = gyr[ok]
                        order_imu = np.argsort(its_v_raw)
                        its_v_raw = its_v_raw[order_imu]
                        gyr_v = gyr_v[order_imu]
                        cached_imu = (its_v_raw, gyr_v, dt_imu, med_abs_its)
                    with _MULTIFRAME_CACHE_LOCK:
                        if len(_DESKEW_IMU_CACHE) >= 8:
                            _DESKEW_IMU_CACHE.clear()
                        _DESKEW_IMU_CACHE[imu_key] = cached_imu

                if cached_imu is not None:
                    its_v_raw, gyr_v, dt_imu, med_abs_its = cached_imu
                    its_v = (
                        its_v_raw * 1e9
                        if (dt_imu < 1e4 and med_abs_its < 1e11 and max(abs(tl), abs(tr)) >= 1e8)
                        else its_v_raw
                    )

                    R_b2c = (
                        np.asarray(R_bc, dtype=np.float64).T
                        if R_bc is not None and np.asarray(R_bc).shape == (3, 3)
                        else np.eye(3, dtype=np.float64)
                    )

                    t_min, t_max = min(tl, tr), max(tl, tr)
                    dt_total_s = (tl - tr) * 1e-9

                    in_nodes = its_v[(its_v > t_min) & (its_v < t_max)]
                    nodes = np.unique(np.concatenate([[t_min], in_nodes, [t_max]]))

                    if len(nodes) >= 2 and len(its_v) >= 2 and its_v[0] <= t_max and its_v[-1] >= t_min:
                        gyr_nodes = np.column_stack([np.interp(nodes, its_v, gyr_v[:, d]) for d in range(3)])
                        R_forward = np.eye(3, dtype=np.float64)
                        for k in range(len(nodes) - 1):
                            dt_step_s = (nodes[k + 1] - nodes[k]) * 1e-9
                            w_mid = 0.5 * (gyr_nodes[k] + gyr_nodes[k + 1])
                            w_cam = R_b2c @ w_mid
                            R_step = Rotation.from_rotvec(w_cam * dt_step_s).as_matrix()
                            R_forward = R_forward @ R_step
                        if tl >= tr:
                            return R_forward.astype(np.float64)
                        else:
                            return R_forward.T.astype(np.float64)
                    else:
                        in_win = (its_v >= t_min - 10_000_000) & (its_v <= t_max + 10_000_000)
                        w_body = np.mean(gyr_v[in_win], axis=0) if np.any(in_win) else gyr_v[int(np.argmin(np.abs(its_v - 0.5 * (tl + tr))))]
                        w_cam = R_b2c @ w_body
                        return Rotation.from_rotvec(w_cam * dt_total_s).as_matrix().astype(np.float64)

        return np.eye(3, dtype=np.float64)
    except Exception:
        return np.eye(3, dtype=np.float64)


def project_lidar_frame_to_sparse_tof(
    distances_m: np.ndarray,
    rays: np.ndarray,
    T_lidar_camera: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float | str = 0,
    R_deskew: np.ndarray | None = None,
    omega_cam: np.ndarray | None = None,
    dt_s: float | None = None,
) -> np.ndarray:
    try:
        h = int(height)
        w = int(width)
        if h <= 0 or w <= 0:
            return np.zeros((0, 0), dtype=np.float32)
    except (ValueError, TypeError):
        return np.zeros((0, 0), dtype=np.float32)

    try:
        d = np.asarray(distances_m, dtype=np.float64).reshape(-1)
        r = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        T = np.asarray(T_lidar_camera, dtype=np.float64)
        Kin = np.asarray(K, dtype=np.float64)
        if T.shape != (4, 4) or Kin.shape != (3, 3) or r.shape[1] != 3:
            return np.zeros((h, w), dtype=np.float32)
    except (ValueError, TypeError):
        return np.zeros((h, w), dtype=np.float32)

    n = min(d.shape[0], r.shape[0], 64)
    if n == 0:
        return np.zeros((h, w), dtype=np.float32)

    if d.shape[0] >= 64:
        d = remap_lidar_zones_to_camera_frame(
            d, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
        )

    R = T[:3, :3]
    t = T[:3, 3]
    fx, fy = float(Kin[0, 0]), float(Kin[1, 1])
    cx, cy = float(Kin[0, 2]), float(Kin[1, 2])
    valid = np.isfinite(d[:n]) & (d[:n] > 0.0)
    if not np.any(valid):
        return np.zeros((h, w), dtype=np.float32)
    pts = (d[:n, None] * r[:n]) @ R.T + t
    R_corr = _resolve_deskew_rotation(R_deskew=R_deskew, omega_cam=omega_cam, dt_s=dt_s)
    if R_corr is not None:
        pts = pts @ R_corr.T
    z = pts[:, 2]
    keep = valid & (z > TOF_Z_MIN_M) & (z < TOF_Z_MAX_M)
    if not np.any(keep):
        return np.zeros((h, w), dtype=np.float32)
    u = fx * pts[keep, 0] / z[keep] + cx
    v = fy * pts[keep, 1] / z[keep] + cy
    u_px = np.rint(u).astype(int)
    v_px = np.rint(v).astype(int)
    z_keep = z[keep]
    inb = (u_px >= 0) & (u_px < w) & (v_px >= 0) & (v_px < h)
    out = np.zeros((h, w), dtype=np.float32)
    for ui, vi, zi in zip(u_px[inb], v_px[inb], z_keep[inb]):
        prev = out[vi, ui]
        if prev == 0.0 or zi < prev:
            out[vi, ui] = np.float32(zi)
    return out


def project_lidar_frame_to_sparse_tof_with_status(
    distances_m: np.ndarray,
    statuses: np.ndarray,
    rays: np.ndarray,
    T_lidar_camera: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float | str = 0,
    R_deskew: np.ndarray | None = None,
    omega_cam: np.ndarray | None = None,
    dt_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 64-zone VL53L8CX distances and hardware status codes (5 vs 9) to image plane."""
    try:
        h = int(height)
        w = int(width)
        if h <= 0 or w <= 0:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)
    except (ValueError, TypeError):
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)

    try:
        d = np.asarray(distances_m, dtype=np.float64).reshape(-1)
        s = np.asarray(statuses, dtype=np.float64).reshape(-1)
        r = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        T = np.asarray(T_lidar_camera, dtype=np.float64)
        Kin = np.asarray(K, dtype=np.float64)
        if T.shape != (4, 4) or Kin.shape != (3, 3) or r.shape[1] != 3:
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.int32)
    except (ValueError, TypeError):
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.int32)

    n = min(d.shape[0], s.shape[0], r.shape[0], 64)
    if n == 0:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.int32)

    if d.shape[0] >= 64:
        d = remap_lidar_zones_to_camera_frame(d, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)
    if s.shape[0] >= 64:
        s = remap_lidar_zones_to_camera_frame(s, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)

    R = T[:3, :3]
    t = T[:3, 3]
    fx, fy = float(Kin[0, 0]), float(Kin[1, 1])
    cx, cy = float(Kin[0, 2]), float(Kin[1, 2])
    s_int = np.where(np.isfinite(s[:n]), np.rint(s[:n]).astype(np.int32), 0)
    valid = np.isfinite(d[:n]) & (d[:n] > 0.0) & np.isin(s_int, VL53L8CX_VALID_STATUSES)
    R_corr = _resolve_deskew_rotation(R_deskew=R_deskew, omega_cam=omega_cam, dt_s=dt_s)
    out = np.zeros((h, w), dtype=np.float32)
    out_status = np.zeros((h, w), dtype=np.int32)
    keep = np.zeros(n, dtype=bool)
    if np.any(valid):
        pts = (d[:n, None] * r[:n]) @ R.T + t
        if R_corr is not None:
            pts = pts @ R_corr.T
        z = pts[:, 2]
        keep = valid & (z > TOF_Z_MIN_M) & (z < TOF_Z_MAX_M)
        if np.any(keep):
            u = fx * pts[keep, 0] / z[keep] + cx
            v = fy * pts[keep, 1] / z[keep] + cy
            u_px = np.rint(u).astype(int)
            v_px = np.rint(v).astype(int)
            z_keep = z[keep]
            s_keep = s_int[keep]
            inb = (u_px >= 0) & (u_px < w) & (v_px >= 0) & (v_px < h)
            for ui, vi, zi, si in zip(u_px[inb], v_px[inb], z_keep[inb], s_keep[inb]):
                prev = out[vi, ui]
                if prev == 0.0 or zi < prev:
                    out[vi, ui] = np.float32(zi)
                    out_status[vi, ui] = int(si)

    # Project anomalous / dropout zones (status not in {5, 9} or masked distance) into out_status
    # using reference depth along their ray directions without modifying out (sparse_tof).
    anom_mask = ~keep
    if np.any(anom_mask):
        d_ref = float(np.median(d[:n][keep])) if np.any(keep) else 1.5
        d_anom = np.where(
            np.isfinite(d[:n]) & (d[:n] > TOF_Z_MIN_M) & (d[:n] < TOF_Z_MAX_M),
            d[:n],
            d_ref,
        )
        pts_anom = (d_anom[anom_mask, None] * r[:n][anom_mask]) @ R.T + t
        if R_corr is not None:
            pts_anom = pts_anom @ R_corr.T
        z_anom = pts_anom[:, 2]
        ok_z = z_anom > TOF_Z_MIN_M
        if np.any(ok_z):
            u_a = np.rint(fx * pts_anom[ok_z, 0] / z_anom[ok_z] + cx).astype(int)
            v_a = np.rint(fy * pts_anom[ok_z, 1] / z_anom[ok_z] + cy).astype(int)
            s_a = s_int[:n][anom_mask][ok_z]
            inb_a = (u_a >= 0) & (u_a < w) & (v_a >= 0) & (v_a < h)
            for ui, vi, si in zip(u_a[inb_a], v_a[inb_a], s_a[inb_a]):
                if out[vi, ui] == 0.0 and out_status[vi, ui] == 0:
                    out_status[vi, ui] = int(si) if int(si) != 0 else -1
    return out, out_status


LIDAR_RGB_MATCH_NS = 50_000_000
VL53L8CX_ACCUMULATED_STATUS = 15
MULTIFRAME_LIDAR_WINDOW_NS = 2_500_000_000
MULTIFRAME_LIDAR_MAX_BASELINE_M = 0.35
MULTIFRAME_LIDAR_MAX_ANGLE_DEG = 35.0
MULTIFRAME_LIDAR_MAX_PARALLAX_RATIO = 0.18
MULTIFRAME_LIDAR_GRID_CELL_PX = 36
MULTIFRAME_LIDAR_MIN_SPACING_PX = 28.0
MULTIFRAME_MAX_POSE_GAP_NS = 500_000_000

_MULTIFRAME_CACHE: dict[tuple, dict] = {}
_DESKEW_POSE_CACHE: dict[tuple, tuple | None] = {}
_DESKEW_IMU_CACHE: dict[tuple, tuple | None] = {}
_LIDAR_SYNC_CACHE: dict[tuple, dict] = {}
_MULTIFRAME_CACHE_LOCK = threading.Lock()


def _safe_cache_num(val: object) -> float | str:
    try:
        f = float(val)
        return f if np.isfinite(f) else "nan"
    except (ValueError, TypeError):
        return "nan"


def _get_multiframe_lidar_cache(
    lidar_df: pd.DataFrame,
    pose_df: pd.DataFrame,
    flip_h: bool,
    flip_v: bool,
    rot_deg: int | float | str,
    session_R_dc: np.ndarray | None,
) -> dict | None:
    """Build or retrieve cached 6-DoF interpolated poses and remapped zones for all LiDAR rows."""
    r_dc_arr = (
        np.asarray(session_R_dc, dtype=np.float64)
        if session_R_dc is not None and np.asarray(session_R_dc).shape == (3, 3)
        else np.eye(3, dtype=np.float64)
    )
    pose_ts_col = (
        "device_timestamp_ns"
        if "device_timestamp_ns" in pose_df.columns
        else ("timestamp" if "timestamp" in pose_df.columns else None)
    )
    lidar_ts_col = (
        "device_timestamp_ns"
        if "device_timestamp_ns" in lidar_df.columns
        else ("timestamp" if "timestamp" in lidar_df.columns else None)
    )
    if pose_ts_col is None or lidar_ts_col is None:
        return None
    req_pose_cols = ("x", "y", "z", "qx", "qy", "qz", "qw")
    if not all(c in pose_df.columns for c in req_pose_cols):
        return None
    dist_cols = [f"distance_{i}" for i in range(64)]
    if not all(c in lidar_df.columns for c in dist_cols):
        return None

    cache_key = (
        id(lidar_df),
        len(lidar_df),
        _safe_cache_num(lidar_df[lidar_ts_col].iloc[0]) if len(lidar_df) > 0 else 0.0,
        _safe_cache_num(lidar_df[lidar_ts_col].iloc[-1]) if len(lidar_df) > 0 else 0.0,
        _safe_cache_num(lidar_df["distance_0"].iloc[0]) if len(lidar_df) > 0 else 0.0,
        _safe_cache_num(lidar_df["distance_0"].iloc[-1]) if len(lidar_df) > 0 else 0.0,
        id(pose_df),
        len(pose_df),
        _safe_cache_num(pose_df[pose_ts_col].iloc[0]) if len(pose_df) > 0 else 0.0,
        _safe_cache_num(pose_df[pose_ts_col].iloc[-1]) if len(pose_df) > 0 else 0.0,
        _safe_cache_num(pose_df["x"].iloc[-1]) if len(pose_df) > 0 else 0.0,
        _safe_cache_num(pose_df["qw"].iloc[0]) if len(pose_df) > 0 else 0.0,
        bool(flip_h),
        bool(flip_v),
        str(rot_deg),
        r_dc_arr.tobytes(),
    )
    with _MULTIFRAME_CACHE_LOCK:
        cached = _MULTIFRAME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    p_ts = pd.to_numeric(pose_df[pose_ts_col], errors="coerce").to_numpy(dtype=np.float64)
    p_pos = (
        pose_df[["x", "y", "z"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    p_quat = (
        pose_df[["qx", "qy", "qz", "qw"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    valid_p = np.isfinite(p_ts) & np.all(np.isfinite(p_pos), axis=1) & np.all(np.isfinite(p_quat), axis=1)
    if int(np.count_nonzero(valid_p)) < 2:
        return None

    p_ts = p_ts[valid_p]
    p_pos = p_pos[valid_p]
    p_quat = p_quat[valid_p]
    q_norms = np.linalg.norm(p_quat, axis=1, keepdims=True)
    ok_q = q_norms.reshape(-1) > 1e-8
    if int(np.count_nonzero(ok_q)) < 2:
        return None
    p_ts = p_ts[ok_q]
    p_pos = p_pos[ok_q]
    p_quat = p_quat[ok_q] / q_norms[ok_q]

    l_ts_raw = pd.to_numeric(lidar_df[lidar_ts_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_l = np.isfinite(l_ts_raw) & (l_ts_raw > 0.0)
    if not np.any(finite_l):
        return None

    # Normalize seconds to nanoseconds if needed
    if float(np.median(np.abs(p_ts))) < 1e11 and float(np.median(np.abs(l_ts_raw[finite_l]))) >= 1e11:
        p_ts = p_ts * 1e9
    elif float(np.median(np.abs(l_ts_raw[finite_l]))) < 1e11 and float(np.median(np.abs(p_ts))) >= 1e11:
        l_ts_raw = l_ts_raw * 1e9

    order_p = np.argsort(p_ts)
    p_ts = p_ts[order_p]
    p_pos = p_pos[order_p]
    p_quat = p_quat[order_p]
    if not np.all(np.diff(p_ts) > 0):
        p_ts, uniq_idx = np.unique(p_ts, return_index=True)
        p_pos = p_pos[uniq_idx]
        p_quat = p_quat[uniq_idx]
        if len(p_ts) < 2:
            return None

    p_seg = np.concatenate([[0], np.cumsum(np.diff(p_ts) > float(MULTIFRAME_MAX_POSE_GAP_NS))]).astype(np.int32)
    p_quat = normalize_quaternions_vectorized(p_quat)
    t0 = float(p_ts[0])
    slerp = Slerp(p_ts - t0, Rotation.from_quat(p_quat))

    in_range = np.flatnonzero(finite_l & (l_ts_raw >= p_ts[0]) & (l_ts_raw <= p_ts[-1]))
    if len(in_range) == 0:
        return None

    l_ts_cand = l_ts_raw[in_range]
    idx_hi = np.clip(np.searchsorted(p_ts, l_ts_cand), 1, len(p_ts) - 1)
    idx_lo = idx_hi - 1
    dt_bracket = p_ts[idx_hi] - p_ts[idx_lo]
    dt_nearest = np.minimum( np.abs(l_ts_cand - p_ts[idx_lo]), np.abs( p_ts[idx_hi] - l_ts_cand ) )
    valid_interp = (dt_bracket <= float(MULTIFRAME_MAX_POSE_GAP_NS)) | (dt_nearest <= 60_000_000.0)
    if not np.any(valid_interp):
        return None

    in_range = in_range[valid_interp]
    l_ts_v = l_ts_cand[valid_interp]
    idx_lo_v = idx_lo[valid_interp]
    idx_hi_v = idx_hi[valid_interp]
    nearest_p_idx = np.where(
        np.abs(l_ts_v - p_ts[idx_lo_v]) <= np.abs(p_ts[idx_hi_v] - l_ts_v),
        idx_lo_v,
        idx_hi_v,
    )
    l_seg_v = p_seg[nearest_p_idx]

    l_pos_v = np.column_stack([np.interp(l_ts_v, p_ts, p_pos[:, j]) for j in range(3)])
    l_rot_v = slerp(l_ts_v - t0).as_matrix()
    if not np.allclose(r_dc_arr, np.eye(3)):
        l_rot_v = np.einsum("nij,jk->nik", l_rot_v, r_dc_arr)

    perm = remap_lidar_zones_to_camera_frame(
        np.arange(64), flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
    ).astype(int)
    d_mat = (
        lidar_df.iloc[in_range][dist_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)[:, perm]
    )
    stat_cols = [f"status_{i}" for i in range(64)]
    has_status_cols = all(c in lidar_df.columns for c in stat_cols)
    if has_status_cols:
        s_raw = (
            lidar_df.iloc[in_range][stat_cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float64)[:, perm]
        )
        s_mat = np.where(np.isfinite(s_raw), np.rint(s_raw).astype(np.int32), 0)
    else:
        s_mat = np.full(d_mat.shape, 5, dtype=np.int32)

    result = {
        "p_ts": p_ts,
        "p_pos": p_pos,
        "p_seg": p_seg,
        "slerp": slerp,
        "t0": t0,
        "r_dc": r_dc_arr,
        "l_ts": l_ts_v,
        "l_pos": l_pos_v,
        "l_rot": l_rot_v,
        "l_seg": l_seg_v,
        "d_mat": d_mat,
        "s_mat": s_mat,
        "has_status_cols": has_status_cols,
    }
    with _MULTIFRAME_CACHE_LOCK:
        if len(_MULTIFRAME_CACHE) >= 8:
            _MULTIFRAME_CACHE.clear()
        _MULTIFRAME_CACHE[cache_key] = result
    return result


def accumulate_multiframe_lidar_to_sparse_tof(
    lidar_df: pd.DataFrame | None,
    rays: np.ndarray | None,
    T_lidar_camera: np.ndarray | None,
    K: np.ndarray | None,
    height: int,
    width: int,
    *,
    frame: int | None = None,
    timestamp_ns: int | float | None = None,
    pose_df: pd.DataFrame | None = None,
    keyframe_pose: dict | None = None,
    frame_index: dict[int, int] | None = None,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float | str = 0,
    session_R_dc: np.ndarray | None = None,
    window_ns: int = MULTIFRAME_LIDAR_WINDOW_NS,
    max_baseline_m: float = MULTIFRAME_LIDAR_MAX_BASELINE_M,
    max_angle_deg: float = MULTIFRAME_LIDAR_MAX_ANGLE_DEG,
    max_parallax_ratio: float = MULTIFRAME_LIDAR_MAX_PARALLAX_RATIO,
    grid_cell_px: int = MULTIFRAME_LIDAR_GRID_CELL_PX,
    min_spacing_px: float = MULTIFRAME_LIDAR_MIN_SPACING_PX,
    accumulated_status_code: int = VL53L8CX_ACCUMULATED_STATUS,
    imu_df: pd.DataFrame | None = None,
    R_bc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Accumulate multiple nearby LiDAR packets across top, bottom, left, right, and center
    viewing angles onto a target RGB keyframe using full 6-DoF SE(3) reprojection, parallax
    and front-surface occlusion filtering, and anchor-preserving stratified grid sampling."""
    try:
        h = int(height)
        w = int(width)
        if h <= 0 or w <= 0:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)
    except (ValueError, TypeError):
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.int32)

    sparse_tof = np.zeros((h, w), dtype=np.float32)
    sparse_status: np.ndarray | None = None

    if (
        lidar_df is None
        or not isinstance(lidar_df, pd.DataFrame)
        or lidar_df.empty
        or rays is None
        or T_lidar_camera is None
        or K is None
    ):
        return sparse_tof, sparse_status

    try:
        r_arr = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        T_lc = np.asarray(T_lidar_camera, dtype=np.float64)
        Kin = np.asarray(K, dtype=np.float64)
        if T_lc.shape != (4, 4) or Kin.shape != (3, 3) or r_arr.shape[0] < 64 or r_arr.shape[1] != 3:
            return sparse_tof, sparse_status
    except (ValueError, TypeError):
        return sparse_tof, sparse_status

    sync_cache = _get_lidar_sync_cache(lidar_df)
    has_dist_cols = bool(sync_cache["has_dist_cols"]) if sync_cache is not None else False
    has_status_cols = bool(sync_cache["has_stat_cols"]) if sync_cache is not None else False

    # Step 1: Project synchronous LiDAR packet (zero-parallax anchor in central FoV)
    row_pos = _lookup_lidar_row_pos(
        lidar_df,
        frame,
        timestamp_ns,
        frame_index=frame_index,
        sync_cache=sync_cache,
    )
    if row_pos is None and frame_index is not None and len(frame_index) > 0:
        return sparse_tof, sparse_status
    if (
        row_pos is not None
        and has_dist_cols
        and sync_cache is not None
        and sync_cache["dist_mat"] is not None
    ):
        dists = sync_cache["dist_mat"][row_pos]
        dev_ts_arr = sync_cache["dev_ts_arr"]
        row_dev_ts = float(dev_ts_arr[row_pos]) if dev_ts_arr is not None else None
        if row_dev_ts is not None and not np.isfinite(row_dev_ts):
            row_dev_ts = None
        R_deskew = compute_lidar_rgb_deskew_rotation(
            row_dev_ts,
            timestamp_ns,
            pose_df=pose_df,
            session_R_dc=session_R_dc,
            imu_df=imu_df,
            R_bc=R_bc,
        )
        if has_status_cols and sync_cache["stat_mat"] is not None:
            stats = sync_cache["stat_mat"][row_pos]
            sparse_tof, sparse_status = project_lidar_frame_to_sparse_tof_with_status(
                dists,
                stats,
                r_arr,
                T_lc,
                Kin,
                h,
                w,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                R_deskew=R_deskew,
            )
        else:
            sparse_tof = project_lidar_frame_to_sparse_tof(
                dists,
                r_arr,
                T_lc,
                Kin,
                h,
                w,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                R_deskew=R_deskew,
            )

    # Step 2: Accumulate nearby multi-angle LiDAR packets (top, bottom, left, right, center)
    if pose_df is None or not isinstance(pose_df, pd.DataFrame) or pose_df.empty or int(window_ns) <= 0:
        return sparse_tof, sparse_status

    try:
        cache = _get_multiframe_lidar_cache(
            lidar_df=lidar_df,
            pose_df=pose_df,
            flip_h=flip_h,
            flip_v=flip_v,
            rot_deg=rot_deg,
            session_R_dc=session_R_dc,
        )
        if cache is None:
            return sparse_tof, sparse_status

        t_rgb = None
        if timestamp_ns is not None and np.isfinite(float(timestamp_ns)):
            t_rgb = float(timestamp_ns)
        elif keyframe_pose is not None and keyframe_pose.get("device_timestamp_ns") is not None:
            t_rgb = float(keyframe_pose["device_timestamp_ns"])
        elif frame is not None and "frame" in pose_df.columns:
            fr_s = pd.to_numeric(pose_df["frame"], errors="coerce").to_numpy(dtype=np.float64)
            hit_f = np.flatnonzero(np.isfinite(fr_s) & (np.rint(fr_s).astype(int) == int(frame)))
            if len(hit_f) > 0:
                ts_col = "device_timestamp_ns" if "device_timestamp_ns" in pose_df.columns else "timestamp"
                t_rgb = float(pd.to_numeric(pose_df[ts_col].iloc[hit_f[0]], errors="coerce"))
        if t_rgb is None or not np.isfinite(t_rgb):
            return sparse_tof, sparse_status

        p_ts = cache["p_ts"]
        p_seg = cache["p_seg"]
        if t_rgb < 1e11 and float(np.median(np.abs(p_ts))) >= 1e11:
            t_rgb *= 1e9

        nearest_kf_p_idx = int(np.argmin(np.abs(p_ts - t_rgb)))
        if abs(float(p_ts[nearest_kf_p_idx]) - t_rgb) > float(MULTIFRAME_MAX_POSE_GAP_NS):
            return sparse_tof, sparse_status
        kf_seg = int(p_seg[nearest_kf_p_idx])

        r_dc_arr = cache["r_dc"]
        if (
            keyframe_pose is not None
            and all(k_c in keyframe_pose for k_c in ("x", "y", "z", "qx", "qy", "qz", "qw"))
        ):
            p_kf = np.array(
                [float(keyframe_pose["x"]), float(keyframe_pose["y"]), float(keyframe_pose["z"])],
                dtype=np.float64,
            )
            q_kf = normalize_quaternion(
                np.array(
                    [
                        float(keyframe_pose["qx"]),
                        float(keyframe_pose["qy"]),
                        float(keyframe_pose["qz"]),
                        float(keyframe_pose["qw"]),
                    ],
                    dtype=np.float64,
                )
            )
            R_kf = Rotation.from_quat(q_kf).as_matrix() @ r_dc_arr
        else:
            if t_rgb < p_ts[0] or t_rgb > p_ts[-1]:
                return sparse_tof, sparse_status
            p_kf = np.array([float(np.interp(t_rgb, p_ts, cache["p_pos"][:, j])) for j in range(3)], dtype=np.float64)
            R_kf = cache["slerp"]([t_rgb - cache["t0"]])[0].as_matrix() @ r_dc_arr

        l_ts = cache["l_ts"]
        l_pos = cache["l_pos"]
        l_rot = cache["l_rot"]
        l_seg = cache["l_seg"]
        d_mat = cache["d_mat"]
        s_mat = cache["s_mat"]

        ys_sync, xs_sync = np.where(sparse_tof > 0.0)
        had_sync_points = len(ys_sync) > 0
        sync_row_ts = None
        if (
            had_sync_points
            and row_pos is not None
            and sync_cache is not None
            and sync_cache["dev_ts_arr"] is not None
        ):
            cand_sync_ts = float(sync_cache["dev_ts_arr"][row_pos])
            if np.isfinite(cand_sync_ts):
                sync_row_ts = cand_sync_ts
                if sync_row_ts < 1e11 and float(np.median(np.abs(p_ts))) >= 1e11:
                    sync_row_ts *= 1e9

        dt_ns_arr = np.abs(l_ts - t_rgb)
        dp_vec = l_pos - p_kf[None, :]
        dp_norm = np.linalg.norm(dp_vec, axis=1)
        not_sync = (np.abs(l_ts - sync_row_ts) > 1.0) if sync_row_ts is not None else np.ones(len(l_ts), dtype=bool)
        cand_mask = (
            (dt_ns_arr <= float(window_ns))
            & not_sync
            & (l_seg == kf_seg)
            & (dp_norm <= float(max_baseline_m))
        )
        cands = np.flatnonzero(cand_mask)
        if len(cands) == 0:
            return sparse_tof, sparse_status

        # Classify candidate packets into directional viewing sectors (center, top, bottom, left, right)
        # and interleave by proximity score so all four peripheral directions are balanced
        sector_lists: dict[str, list[tuple[float, int, np.ndarray, np.ndarray, float, float]]] = {
            "top": [],
            "bottom": [],
            "left": [],
            "right": [],
            "center": [],
        }
        cos_max_angle = float(np.cos(np.radians(float(max_angle_deg))))
        sin_center_cone = float(np.sin(np.radians(4.0)))

        if len(cands) > 0:
            cands_idx = np.asarray(cands, dtype=np.intp)
            R_rel_all = R_kf.T @ l_rot[cands_idx]
            traces = R_rel_all[:, 0, 0] + R_rel_all[:, 1, 1] + R_rel_all[:, 2, 2]
            cos_angs = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
            keep_mask = cos_angs >= cos_max_angle
            if np.any(keep_mask):
                c_kept = cands_idx[keep_mask]
                R_kept = R_rel_all[keep_mask]
                t_kept = dp_vec[c_kept] @ R_kf
                dt_s_arr = dt_ns_arr[c_kept].astype(np.float64) * 1e-9
                b_m_arr = dp_norm[c_kept].astype(np.float64)
                scores_arr = dt_s_arr + 2.0 * b_m_arr
                vx_arr = R_kept[:, 0, 2]
                vy_arr = R_kept[:, 1, 2]
                hypot_arr = np.hypot(vx_arr, vy_arr)
                c_list = c_kept.tolist()
                dt_list = dt_s_arr.tolist()
                bm_list = b_m_arr.tolist()
                sc_list = scores_arr.tolist()
                vx_list = vx_arr.tolist()
                vy_list = vy_arr.tolist()
                hyp_list = hypot_arr.tolist()
                for idx_k in range(len(c_list)):
                    vx = vx_list[idx_k]
                    vy = vy_list[idx_k]
                    if hyp_list[idx_k] < sin_center_cone:
                        sec = "center"
                    elif abs(vy) >= abs(vx):
                        sec = "top" if vy < 0.0 else "bottom"
                    else:
                        sec = "left" if vx < 0.0 else "right"
                    sector_lists[sec].append(
                        (
                            sc_list[idx_k],
                            c_list[idx_k],
                            R_kept[idx_k],
                            t_kept[idx_k],
                            dt_list[idx_k],
                            bm_list[idx_k],
                        )
                    )

        for sec_items in sector_lists.values():
            sec_items.sort(key=lambda item: item[0])

        ordered_cands: list[tuple[float, int, np.ndarray, np.ndarray, float, float]] = []
        max_sec_len = max((len(v) for v in sector_lists.values()), default=0)
        for round_i in range(max_sec_len):
            for sec_name in ("top", "bottom", "left", "right", "center"):
                if round_i < len(sector_lists[sec_name]):
                    ordered_cands.append(sector_lists[sec_name][round_i])

        if not ordered_cands:
            return sparse_tof, sparse_status

        R_cl = T_lc[:3, :3]
        t_cl = T_lc[:3, 3]
        fx, fy = float(Kin[0, 0]), float(Kin[1, 1])
        cx, cy = float(Kin[0, 2]), float(Kin[1, 2])
        r64 = r_arr[:64]

        existing_pts = (
            np.column_stack([xs_sync, ys_sync]).astype(np.float64)
            if had_sync_points
            else np.empty((0, 2), dtype=np.float64)
        )
        sync_zs = (
            sparse_tof[ys_sync, xs_sync].astype(np.float64)
            if had_sync_points
            else np.empty(0, dtype=np.float64)
        )
        min_sp = float(max(1.0, min_spacing_px))
        min_sp_sq = min_sp * min_sp
        sync_consist_sq = float(max(min_sp + 24.0, 55.0)) ** 2
        cell_px = max(8, int(grid_cell_px))
        cell_buckets: dict[tuple[int, int], list[tuple[float, int, int, float]]] = {}

        for score, ci, R_rel, t_rel, dt_s, b_m in ordered_cands:
            d_c = d_mat[ci]
            s_c = s_mat[ci]
            valid_z = np.isfinite(d_c) & (d_c > 0.0) & (s_c == 5)
            if not np.any(valid_z):
                continue
            pts_ci = (d_c[valid_z, None] * r64[valid_z]) @ R_cl.T + t_cl
            pts_kf = pts_ci @ R_rel.T + t_rel
            z_kf = pts_kf[:, 2]
            ok_z = (
                (z_kf > TOF_Z_MIN_M)
                & (z_kf < TOF_Z_MAX_M)
                & (b_m / np.maximum(z_kf, 0.10) <= float(max_parallax_ratio))
            )
            if not np.any(ok_z):
                continue
            pts_kf = pts_kf[ok_z]
            z_kf = z_kf[ok_z]
            u_px = np.rint(fx * pts_kf[:, 0] / z_kf + cx).astype(int)
            v_px = np.rint(fy * pts_kf[:, 1] / z_kf + cy).astype(int)
            inb = (u_px >= 0) & (u_px < w) & (v_px >= 0) & (v_px < h)
            if not np.any(inb):
                continue
            u_sel = u_px[inb]
            v_sel = v_px[inb]
            z_sel = z_kf[inb]
            if len(u_sel) > 0:
                z_f = z_sel.astype(np.float64, copy=False)
                if had_sync_points and existing_pts.shape[0] > 0:
                    u_f = u_sel.astype(np.float64, copy=False)
                    v_f = v_sel.astype(np.float64, copy=False)
                    dx = existing_pts[:, 0:1] - u_f[None, :]
                    dy = existing_pts[:, 1:2] - v_f[None, :]
                    d2_all = dx * dx + dy * dy
                    nn_idx = np.argmin(d2_all, axis=0)
                    d2_min = d2_all[nn_idx, np.arange(u_f.shape[0])]
                    keep_pt = d2_min >= min_sp_sq
                    consist_mask = keep_pt & (d2_min <= sync_consist_sq)
                    if np.any(consist_mask):
                        z_nn = sync_zs[nn_idx[consist_mask]].astype(np.float64, copy=False)
                        tol_z = np.maximum(0.08, 0.08 * z_nn)
                        keep_pt[consist_mask] = np.abs(z_f[consist_mask] - z_nn) <= tol_z
                    if np.any(keep_pt):
                        u_sel = u_sel[keep_pt]
                        v_sel = v_sel[keep_pt]
                        z_f = z_f[keep_pt]
                    else:
                        u_sel = u_sel[:0]
                if len(u_sel) > 0:
                    sc_f = float(score)
                    u_i_list = u_sel.astype(np.int64, copy=False).tolist()
                    v_i_list = v_sel.astype(np.int64, copy=False).tolist()
                    z_f_list = z_f.tolist()
                    for ui, vi, zi in zip(u_i_list, v_i_list, z_f_list):
                        key = (vi // cell_px, ui // cell_px)
                        bucket = cell_buckets.get(key)
                        if bucket is None:
                            cell_buckets[key] = [(zi, ui, vi, sc_f)]
                        else:
                            bucket.append((zi, ui, vi, sc_f))

        if not cell_buckets:
            return sparse_tof, sparse_status

        if sparse_status is None:
            sparse_status = np.zeros((h, w), dtype=np.int32)
            if had_sync_points:
                sparse_status[ys_sync, xs_sync] = 5

        accepted_list: list[tuple[float, float]] = [
            (float(x_p), float(y_p)) for x_p, y_p in existing_pts
        ]
        fill_status = int(accumulated_status_code)

        # Prioritize peripheral cells (top, bottom, left, right) and earliest/closest measurements
        sorted_cells = sorted(
            cell_buckets.items(),
            key=lambda kv: min(item[3] for item in kv[1]),
        )
        n_acc = len(accepted_list)
        max_acc = n_acc + len(sorted_cells)
        acc_x = np.empty(max_acc, dtype=np.float64)
        acc_y = np.empty(max_acc, dtype=np.float64)
        if n_acc > 0:
            acc_init = np.asarray(accepted_list, dtype=np.float64)
            acc_x[:n_acc] = acc_init[:, 0]
            acc_y[:n_acc] = acc_init[:, 1]

        for _, items in sorted_cells:
            if len(items) == 1:
                z_med, ui, vi, _ = items[0]
            else:
                z_min = min(item[0] for item in items)
                tol_occ = 0.06 if 0.05 * z_min < 0.06 else 0.05 * z_min
                front_items = [item for item in items if abs(item[0] - z_min) <= tol_occ]
                best_item = min(front_items, key=lambda item: item[3])
                front_zs = sorted(item[0] for item in front_items)
                nf = len(front_zs)
                mid = nf >> 1
                z_med = front_zs[mid] if (nf & 1) else 0.5 * (front_zs[mid - 1] + front_zs[mid])
                ui, vi = best_item[1], best_item[2]
            if sparse_tof[vi, ui] != 0.0:
                continue
            if n_acc > 0:
                dx = acc_x[:n_acc] - float(ui)
                dy = acc_y[:n_acc] - float(vi)
                if float(np.min(dx * dx + dy * dy)) < min_sp_sq:
                    continue
            sparse_tof[vi, ui] = np.float32(z_med)
            if sparse_status is not None:
                sparse_status[vi, ui] = fill_status
            acc_x[n_acc] = float(ui)
            acc_y[n_acc] = float(vi)
            n_acc += 1
            accepted_list.append((float(ui), float(vi)))
    except Exception:
        return sparse_tof, sparse_status

    return sparse_tof, sparse_status


def rematch_lidar_rgb_frames(
    lidar_df: pd.DataFrame | None,
    odo_df: pd.DataFrame | None = None,
    session_dir: str | None = None,
    match_ns: int = LIDAR_RGB_MATCH_NS,
) -> pd.DataFrame | None:
    """Re-match LiDAR rows to RGB frames (frame >= 0) using shifted device_timestamp_ns."""
    if lidar_df is None or not isinstance(lidar_df, pd.DataFrame) or lidar_df.empty:
        return lidar_df
    lid_ts_col = "device_timestamp_ns" if "device_timestamp_ns" in lidar_df.columns else (
        "timestamp" if "timestamp" in lidar_df.columns else None
    )
    if lid_ts_col is None:
        return lidar_df

    rgb_frames_list: list[int] = []
    rgb_ts_list: list[float] = []

    if odo_df is not None and isinstance(odo_df, pd.DataFrame) and not odo_df.empty and "frame" in odo_df.columns:
        ts_col = "timestamp" if "timestamp" in odo_df.columns else (
            "device_timestamp_ns" if "device_timestamp_ns" in odo_df.columns else None
        )
        if ts_col is not None:
            fr_arr = pd.to_numeric(odo_df["frame"], errors="coerce").to_numpy(dtype=np.float64)
            ts_arr = pd.to_numeric(odo_df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(fr_arr) & (fr_arr >= 0.0) & np.isfinite(ts_arr) & (ts_arr > 0.0)
            seen_frames: set[int] = set()
            for f_val, t_val in zip(fr_arr[valid_mask], ts_arr[valid_mask]):
                fi = int(round(float(f_val)))
                if fi not in seen_frames:
                    seen_frames.add(fi)
                    rgb_frames_list.append(fi)
                    rgb_ts_list.append(float(t_val))

    if not rgb_ts_list and session_dir and os.path.isdir(session_dir):
        for cand_name in ("processed_odometry.csv", "odometry.csv"):
            cand_path = os.path.join(session_dir, cand_name)
            if os.path.isfile(cand_path):
                try:
                    cdf = pd.read_csv(cand_path)
                    if "frame" in cdf.columns:
                        ts_col = "timestamp" if "timestamp" in cdf.columns else (
                            "device_timestamp_ns" if "device_timestamp_ns" in cdf.columns else None
                        )
                        if ts_col is not None:
                            fr_arr = pd.to_numeric(cdf["frame"], errors="coerce").to_numpy(dtype=np.float64)
                            ts_arr = pd.to_numeric(cdf[ts_col], errors="coerce").to_numpy(dtype=np.float64)
                            valid_mask = np.isfinite(fr_arr) & (fr_arr >= 0.0) & np.isfinite(ts_arr) & (ts_arr > 0.0)
                            seen_frames = set()
                            for f_val, t_val in zip(fr_arr[valid_mask], ts_arr[valid_mask]):
                                fi = int(round(float(f_val)))
                                if fi not in seen_frames:
                                    seen_frames.add(fi)
                                    rgb_frames_list.append(fi)
                                    rgb_ts_list.append(float(t_val))
                    if rgb_ts_list:
                        break
                except Exception:
                    pass

    if not rgb_ts_list:
        return lidar_df

    rgb_ts_arr = np.asarray(rgb_ts_list, dtype=np.float64)
    rgb_fr_arr = np.asarray(rgb_frames_list, dtype=np.int64)

    if session_dir and os.path.isdir(session_dir):
        rgb_dir = os.path.join(session_dir, "rgb")
        if os.path.isdir(rgb_dir):
            try:
                disk_frames: set[int] = set()
                for fn in os.listdir(rgb_dir):
                    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                        stem = os.path.splitext(fn)[0].replace("frame_", "")
                        if stem.isdigit():
                            val = int(stem)
                            if val < 100_000_000_000:
                                disk_frames.add(val)
                if disk_frames:
                    keep_disk = np.isin(rgb_fr_arr, list(disk_frames))
                    if np.any(keep_disk):
                        rgb_ts_arr = rgb_ts_arr[keep_disk]
                        rgb_fr_arr = rgb_fr_arr[keep_disk]
            except Exception:
                pass

    out = lidar_df.copy()
    lts = pd.to_numeric(out[lid_ts_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_lts = lts[np.isfinite(lts) & (lts > 0.0)]
    if len(finite_lts) > 0 and len(rgb_ts_arr) > 0:
        if float(np.median(rgb_ts_arr)) < 1e11 and float(np.median(finite_lts)) >= 1e11:
            rgb_ts_arr = rgb_ts_arr * 1e9

    order = np.argsort(rgb_ts_arr)
    rgb_ts_arr = rgb_ts_arr[order]
    rgb_fr_arr = rgb_fr_arr[order]

    new_mf = np.full(len(out), -1, dtype=np.int64)
    new_delta = np.zeros(len(out), dtype=np.int64)

    for i, t_val in enumerate(lts):
        if not np.isfinite(t_val) or t_val <= 0.0:
            continue
        j = int(np.searchsorted(rgb_ts_arr, t_val))
        best_ci = None
        best_dt = None
        for ci in (j - 1, j):
            if 0 <= ci < len(rgb_ts_arr):
                dt = abs(float(rgb_ts_arr[ci]) - float(t_val))
                if dt <= float(match_ns) and (best_dt is None or dt < best_dt):
                    best_dt = dt
                    best_ci = ci
        if best_ci is not None and best_dt is not None:
            new_mf[i] = int(rgb_fr_arr[best_ci])
            new_delta[i] = int(round(best_dt))

    out["matched_frame"] = new_mf
    out["match_delta_nanos"] = new_delta
    return out


def should_skip_tof_keyframe(has_lidar: bool, sparse_tof: np.ndarray) -> bool:
    if not has_lidar:
        return False
    return not bool(np.any(np.asarray(sparse_tof) > 0.0))


def _get_lidar_sync_cache(lidar_df: pd.DataFrame) -> dict | None:
    if lidar_df is None or not isinstance(lidar_df, pd.DataFrame) or lidar_df.empty:
        return None
    ts_k = "device_timestamp_ns" if "device_timestamp_ns" in lidar_df.columns else None
    cache_key = (
        id(lidar_df),
        len(lidar_df),
        tuple(lidar_df.columns),
        _safe_cache_num(lidar_df[ts_k].iloc[0]) if ts_k else "none",
        _safe_cache_num(lidar_df[ts_k].iloc[-1]) if ts_k else "none",
        _safe_cache_num(lidar_df["matched_frame"].iloc[0]) if "matched_frame" in lidar_df.columns else "none",
        _safe_cache_num(lidar_df["distance_0"].iloc[0]) if "distance_0" in lidar_df.columns else "none",
        _safe_cache_num(lidar_df["distance_63"].iloc[-1]) if "distance_63" in lidar_df.columns else "none",
    )
    with _MULTIFRAME_CACHE_LOCK:
        cached = _LIDAR_SYNC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    has_ts_col = ts_k is not None
    if has_ts_col:
        dev_ts_arr = np.ascontiguousarray(
            pd.to_numeric(lidar_df["device_timestamp_ns"], errors="coerce").to_numpy(dtype=np.float64)
        )
        finite = np.isfinite(dev_ts_arr) & (dev_ts_arr >= 0.0)
        if np.any(finite):
            has_finite_ts = bool(np.any(dev_ts_arr[finite] > 0.0))
            order = np.argsort(dev_ts_arr[finite])
            sorted_ts = np.ascontiguousarray(dev_ts_arr[finite][order])
            sorted_pos = np.ascontiguousarray(np.flatnonzero(finite)[order])
        else:
            has_finite_ts = False
            sorted_ts = np.zeros(0, dtype=np.float64)
            sorted_pos = np.zeros(0, dtype=np.intp)
    else:
        dev_ts_arr = None
        has_finite_ts = False
        sorted_ts = np.zeros(0, dtype=np.float64)
        sorted_pos = np.zeros(0, dtype=np.intp)

    col_set = set(lidar_df.columns)
    dist_cols = [f"distance_{i}" for i in range(64)]
    stat_cols = [f"status_{i}" for i in range(64)]
    has_dist_cols = all(c in col_set for c in dist_cols)
    has_stat_cols = all(c in col_set for c in stat_cols)

    dist_mat = None
    if has_dist_cols:
        try:
            dist_mat = np.ascontiguousarray(lidar_df[dist_cols].to_numpy(dtype=np.float64))
        except (TypeError, ValueError):
            dist_mat = np.ascontiguousarray(
                lidar_df[dist_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            )

    stat_mat = None
    if has_stat_cols:
        try:
            stat_mat = np.ascontiguousarray(lidar_df[stat_cols].to_numpy(dtype=np.float64))
        except (TypeError, ValueError):
            stat_mat = np.ascontiguousarray(
                lidar_df[stat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            )

    if "matched_frame" in col_set:
        mf_raw = pd.to_numeric(lidar_df["matched_frame"], errors="coerce").to_numpy(dtype=np.float64)
        mf_ok = np.isfinite(mf_raw) & (mf_raw >= 0.0)
        mf_arr = np.full(len(lidar_df), -1, dtype=np.int64)
        if np.any(mf_ok):
            mf_arr[mf_ok] = np.rint(mf_raw[mf_ok]).astype(np.int64)
    else:
        mf_arr = None

    if "match_delta_nanos" in col_set:
        md_arr = np.ascontiguousarray(
            np.abs(pd.to_numeric(lidar_df["match_delta_nanos"], errors="coerce").to_numpy(dtype=np.float64))
        )
    else:
        md_arr = None

    result = {
        "has_ts_col": has_ts_col,
        "has_finite_ts": has_finite_ts,
        "sorted_ts": sorted_ts,
        "sorted_pos": sorted_pos,
        "dev_ts_arr": dev_ts_arr,
        "has_dist_cols": has_dist_cols,
        "dist_mat": dist_mat,
        "has_stat_cols": has_stat_cols,
        "stat_mat": stat_mat,
        "mf_arr": mf_arr,
        "md_arr": md_arr,
    }
    with _MULTIFRAME_CACHE_LOCK:
        if len(_LIDAR_SYNC_CACHE) >= 8:
            _LIDAR_SYNC_CACHE.clear()
        _LIDAR_SYNC_CACHE[cache_key] = result
    return result


def _lookup_lidar_row_pos(
    lidar_df: pd.DataFrame | None,
    frame: int | None,
    timestamp_ns: int | None,
    frame_index: dict[int, int] | None = None,
    match_ns: int = LIDAR_RGB_MATCH_NS,
    sync_cache: dict | None = None,
) -> int | None:
    if lidar_df is None or not isinstance(lidar_df, pd.DataFrame) or lidar_df.empty:
        return None
    if sync_cache is None:
        sync_cache = _get_lidar_sync_cache(lidar_df)
    if sync_cache is None:
        return None

    has_finite_ts = bool(sync_cache["has_finite_ts"])
    sorted_ts = sync_cache["sorted_ts"]
    if timestamp_ns is not None and sync_cache["has_ts_col"] and len(sorted_ts) > 0:
        sorted_pos = sync_cache["sorted_pos"]
        ts_q = float(timestamp_ns)
        j = int(np.searchsorted(sorted_ts, ts_q))
        candidates = []
        if j < len(sorted_ts):
            candidates.append(j)
        if j > 0:
            candidates.append(j - 1)
        best = None
        best_dt = None
        for ci in candidates:
            dt = abs(float(sorted_ts[ci]) - ts_q)
            if dt <= float(match_ns) and (best_dt is None or dt < best_dt):
                best_dt = dt
                best = int(sorted_pos[ci])
        if best is not None:
            return best
        if frame is None:
            return None

    if has_finite_ts and timestamp_ns is not None:
        return None

    if frame is not None and int(frame) >= 0 and frame_index is not None:
        idx = frame_index.get(int(frame))
        if idx is not None:
            return int(idx)

    mf_arr = sync_cache["mf_arr"]
    if frame is not None and int(frame) >= 0 and mf_arr is not None:
        hits = np.flatnonzero(mf_arr == int(frame))
        if len(hits) > 0:
            md_arr = sync_cache["md_arr"]
            if md_arr is not None:
                d_sub = md_arr[hits]
                if np.any(np.isfinite(d_sub)):
                    return int(hits[int(np.nanargmin(d_sub))])
            return int(hits[0])
    return None


def lookup_lidar_row(
    lidar_df: pd.DataFrame | None,
    frame: int | None,
    timestamp_ns: int | None,
    frame_index: dict[int, int] | None = None,
    match_ns: int = LIDAR_RGB_MATCH_NS,
) -> pd.Series | None:
    pos = _lookup_lidar_row_pos(
        lidar_df,
        frame,
        timestamp_ns,
        frame_index=frame_index,
        match_ns=match_ns,
    )
    return lidar_df.iloc[pos] if pos is not None else None


_PROCESSED_LIDAR_CACHE: dict[tuple, dict] = {}
_PROCESSED_LIDAR_CACHE_LOCK = threading.Lock()
_MAX_PROCESSED_LIDAR_CACHE = 8


def _copy_lidar_pack(pack: dict) -> dict:
    return {
        "df": pack["df"],
        "T_lidar_camera": pack["T_lidar_camera"].copy() if pack["T_lidar_camera"] is not None else None,
        "rays": pack["rays"].copy() if pack["rays"] is not None else None,
        "frame_index": dict(pack["frame_index"]) if pack["frame_index"] is not None else None,
        "flip_h": bool(pack["flip_h"]),
        "flip_v": bool(pack["flip_v"]),
        "camera_sensor_to_display_rotation_deg": int(pack["camera_sensor_to_display_rotation_deg"]),
        "imu_df": pack["imu_df"],
    }


def load_processed_lidar_for_tof(session_dir: str) -> dict:
    empty = {
        "df": None,
        "T_lidar_camera": None,
        "rays": None,
        "frame_index": None,
        "flip_h": False,
        "flip_v": False,
        "camera_sensor_to_display_rotation_deg": 90,
        "imu_df": None,
    }
    csv_path = os.path.join(session_dir, "processed_lidar.csv")
    ext_path = os.path.join(session_dir, "processed_extrinsics.json")
    ray_path = os.path.join(session_dir, "processed_lidar_intrinsics.json")
    manifest_path = os.path.join(session_dir, "manifest.json")
    imu_cands = ("processed_phone.csv", "phone_imu.csv", "imu.csv")
    stat_paths = [csv_path, ext_path, ray_path, manifest_path] + [
        os.path.join(session_dir, c) for c in imu_cands
    ]
    sigs = []
    for sp in stat_paths:
        try:
            st = os.stat(sp)
            sigs.append((st.st_mtime_ns, st.st_size))
        except OSError:
            sigs.append(None)
    cache_key = (os.path.abspath(session_dir), tuple(sigs))
    with _PROCESSED_LIDAR_CACHE_LOCK:
        cached = _PROCESSED_LIDAR_CACHE.pop(cache_key, None)
        if cached is not None:
            _PROCESSED_LIDAR_CACHE[cache_key] = cached
            return _copy_lidar_pack(cached)
    try:
        if not (os.path.isfile(csv_path) and os.path.isfile(ext_path) and os.path.isfile(ray_path)):
            return empty
        df = pd.read_csv(csv_path)
        if df.empty:
            return empty
        with open(ext_path, encoding="utf-8") as f:
            ext = json.load(f)
        T = np.asarray(ext.get("T_lidar_camera"), dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            return empty
        with open(ray_path, encoding="utf-8") as f:
            intra = json.load(f)
        rays = np.asarray(intra.get("rays"), dtype=np.float64)
        if rays.shape != (64, 3) or not np.all(np.isfinite(rays)):
            return empty
        z_abs = np.abs(rays[:, 2:3])
        rays = np.where(z_abs > 1e-6, rays / np.maximum(z_abs, 1e-6), rays)
        frame_index: dict[int, int] = {}
        if "matched_frame" in df.columns:
            mf = pd.to_numeric(df["matched_frame"], errors="coerce")
            delta = (
                pd.to_numeric(df["match_delta_nanos"], errors="coerce").abs()
                if "match_delta_nanos" in df.columns
                else pd.Series(np.zeros(len(df)))
            )
            for iloc_i in range(len(df)):
                val = mf.iloc[iloc_i]
                if not np.isfinite(val) or float(val) < 0.0:
                    continue
                key = int(round(float(val)))
                if key not in frame_index:
                    frame_index[key] = iloc_i
                elif float(delta.iloc[iloc_i]) < float(delta.iloc[frame_index[key]]):
                    frame_index[key] = iloc_i

        raw_h = None
        raw_v = None
        raw_rot = None
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest_data = json.load(mf)
                raw_h, raw_v, raw_rot = _extract_raw_lidar_display_metadata(manifest_data)
            except Exception:
                pass

        if raw_h is not None:
            flip_h = raw_h
        else:
            fh = ext.get("lidar_heatmap_display_flip_h", ext.get("flip_h"))
            flip_h = bool(fh) if fh is not None else False

        if raw_v is not None:
            flip_v = raw_v
        else:
            fv = ext.get("lidar_heatmap_display_flip_v", ext.get("flip_v"))
            flip_v = bool(fv) if fv is not None else False

        if raw_rot is not None:
            rot_deg = raw_rot
        else:
            r_deg = ext.get("camera_sensor_to_display_rotation_deg", ext.get("rot_deg"))
            try:
                rot_deg = int(round(float(r_deg))) if r_deg is not None else 90
            except (ValueError, TypeError):
                rot_deg = 90

        imu_df = None
        for cand_imu in imu_cands:
            imu_p = os.path.join(session_dir, cand_imu)
            if os.path.isfile(imu_p):
                try:
                    idf = pd.read_csv(imu_p)
                    if not idf.empty:
                        imu_df = idf
                        break
                except Exception:
                    pass

        result = {
            "df": df,
            "T_lidar_camera": T,
            "rays": rays,
            "frame_index": frame_index,
            "flip_h": bool(flip_h),
            "flip_v": bool(flip_v),
            "camera_sensor_to_display_rotation_deg": int(rot_deg),
            "imu_df": imu_df,
        }
        with _PROCESSED_LIDAR_CACHE_LOCK:
            if len(_PROCESSED_LIDAR_CACHE) >= _MAX_PROCESSED_LIDAR_CACHE and cache_key not in _PROCESSED_LIDAR_CACHE:
                oldest = next(iter(_PROCESSED_LIDAR_CACHE))
                _PROCESSED_LIDAR_CACHE.pop(oldest, None)
            _PROCESSED_LIDAR_CACHE[cache_key] = _copy_lidar_pack(result)
        return result
    except Exception:
        return empty


EM_DWELL_FRAMES = 10
EM_DWELL_MAX_SPAN_M = 0.05
EM_DWELL_MAX_DURATION_S = 2.0
EM_DWELL_MIN_POINTS = 60
EM_TOF_STATUS_OK = frozenset({5, 9})
EM_TOF_RANGE_MIN_M = 0.20
EM_TOF_RANGE_MAX_M = 10.0
EM_MIN_PLANES = 3
EM_MAX_PLANES = 3
EM_MIN_INLIERS_PER_PLANE = 30
EM_MIN_TOF_INLIERS_PER_PLANE = 30
EM_MAX_NORMAL_DOT = 0.38
EM_MAX_COND = 100.0
EM_MAX_ITERS = 5
EM_HUBER_DELTA_M = 0.03
EM_GRAZING_COS_MIN = 0.15
EM_SIGMA0_M = 0.012
EM_SIGMA_SLOPE = 0.008
EM_TRUST_T_M = 0.05
EM_TRUST_R_DEG = 5.0
EM_MKF_MAX_RESIDUAL_RMS_M = 0.035
EM_MKF_MAX_REPROJ_PX = 8.0
EM_MKF_MIN_REL_IMPROVEMENT = 0.05
EM_RANSAC_DIST_M = 0.025
EM_DEPTH_SAMPLE_STRIDE = 4
EM_MIN_TOF_HITS = 40
EM_ASSIGN_MAX_RES_M = 0.15


def find_stationary_dwell(
    pose_df: pd.DataFrame,
    lidar_df: pd.DataFrame | None,
    frame_index: dict[int, int] | None = None,
    imu_df: pd.DataFrame | None = None,
) -> dict | None:
    if pose_df is None or pose_df.empty or lidar_df is None or getattr(lidar_df, "empty", True):
        return None
    if "device_timestamp_ns" not in pose_df.columns:
        return None
    if not all(c in pose_df.columns for c in ("x", "y", "z")):
        return None
    ts = pd.to_numeric(pose_df["device_timestamp_ns"], errors="coerce").to_numpy(dtype=np.float64)
    xyz = pose_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    n_rows = len(pose_df)
    if "is_frozen_interpolated" in pose_df.columns:
        frozen_mask = (
            pd.to_numeric(pose_df["is_frozen_interpolated"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int64)
            != 0
        )
    else:
        frozen_mask = np.zeros(n_rows, dtype=bool)
        if n_rows >= 3:
            step_dp = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            has_q = all(c in pose_df.columns for c in ("qx", "qy", "qz", "qw"))
            q_arr = (
                pose_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
                if has_q
                else None
            )
            ts_imu = None
            w_imu = None
            if imu_df is not None and not getattr(imu_df, "empty", True):
                t_c = (
                    "device_timestamp_ns"
                    if "device_timestamp_ns" in imu_df.columns
                    else ("timestamp_nanos" if "timestamp_nanos" in imu_df.columns else "timestamp")
                )
                gx_c = "gx" if "gx" in imu_df.columns else ("gyro_x" if "gyro_x" in imu_df.columns else None)
                gy_c = "gy" if "gy" in imu_df.columns else ("gyro_y" if "gyro_y" in imu_df.columns else None)
                gz_c = "gz" if "gz" in imu_df.columns else ("gyro_z" if "gyro_z" in imu_df.columns else None)
                if t_c in imu_df.columns and gx_c and gy_c and gz_c:
                    r_t = pd.to_numeric(imu_df[t_c], errors="coerce").to_numpy(dtype=np.float64)
                    ts_imu = r_t if (len(r_t) > 0 and r_t[0] > 1e12) else (r_t * 1e9)
                    w_imu = np.sqrt(
                        pd.to_numeric(imu_df[gx_c], errors="coerce").to_numpy(dtype=np.float64) ** 2
                        + pd.to_numeric(imu_df[gy_c], errors="coerce").to_numpy(dtype=np.float64) ** 2
                        + pd.to_numeric(imu_df[gz_c], errors="coerce").to_numpy(dtype=np.float64) ** 2
                    )
            idx_s = 1
            while idx_s < n_rows:
                if step_dp[idx_s - 1] >= 1e-7:
                    idx_s += 1
                    continue
                f_start = idx_s - 1
                f_end = idx_s
                while f_end + 1 < n_rows and step_dp[f_end] < 1e-7:
                    f_end += 1
                has_jump_after = (f_end + 1 < n_rows) and (step_dp[f_end] > 0.05)
                if not has_jump_after and q_arr is not None and (f_end + 1 < n_rows):
                    q0 = q_arr[f_end] / max(1e-12, float(np.linalg.norm(q_arr[f_end])))
                    q1 = q_arr[f_end + 1] / max(1e-12, float(np.linalg.norm(q_arr[f_end + 1])))
                    drot = float(np.degrees(2.0 * np.arccos(np.clip(abs(float(np.dot(q0, q1))), 0.0, 1.0))))
                    if drot > 5.0:
                        has_jump_after = True
                has_imu_rot = False
                if ts_imu is not None and w_imu is not None:
                    m_i = (ts_imu >= ts[f_start]) & (ts_imu <= ts[min(n_rows - 1, f_end + 1)])
                    if np.any(m_i) and float(np.max(w_imu[m_i])) > 0.08:
                        has_imu_rot = True
                if has_jump_after or has_imu_rot:
                    frozen_mask[f_start : f_end + 1] = True
                idx_s = f_end + 2

    matched_pose = []
    lidar_iloc = []
    has_frame_col = "frame" in pose_df.columns
    pose_frames = pose_df["frame"].to_numpy() if has_frame_col else None
    lidar_loc_map = {idx_val: pos for pos, idx_val in enumerate(lidar_df.index)}
    for i in range(n_rows):
        if not np.isfinite(ts[i]):
            continue
        frame = None
        if pose_frames is not None:
            try:
                frame = int(pose_frames[i])
            except (TypeError, ValueError):
                frame = None
        row = lookup_lidar_row(
            lidar_df, frame, int(ts[i]), frame_index=frame_index
        )
        if row is None:
            continue
        loc = lidar_loc_map.get(row.name)
        if loc is None:
            loc = lidar_df.index.get_loc(row.name)
            if not isinstance(loc, (int, np.integer)):
                loc = int(np.min(np.atleast_1d(loc)))
        matched_pose.append(i)
        lidar_iloc.append(int(loc))
    n = len(matched_pose)
    if n < EM_DWELL_FRAMES:
        return None
    status_cols = [f"status_{z}" for z in range(64) if f"status_{z}" in lidar_df.columns]
    if status_cols:
        status_mat = lidar_df[status_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid_counts_by_iloc = np.sum(np.isin(status_mat, list(EM_TOF_STATUS_OK)), axis=1).astype(np.int64)
    else:
        valid_counts_by_iloc = np.zeros(len(lidar_df), dtype=np.int64)
    lidar_iloc_arr = np.asarray(lidar_iloc, dtype=np.int64)
    best = None
    for start in range(0, n - EM_DWELL_FRAMES + 1):
        sl = slice(start, start + EM_DWELL_FRAMES)
        pidx = matched_pose[sl]
        if np.any(frozen_mask[pidx]):
            continue
        t0 = float(ts[pidx[0]])
        t1 = float(ts[pidx[-1]])
        if (t1 - t0) / 1e9 > EM_DWELL_MAX_DURATION_S + 1e-9:
            continue
        pts = xyz[pidx]
        span = float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
        if span >= EM_DWELL_MAX_SPAN_M:
            continue
        n_valid = int(np.sum(valid_counts_by_iloc[lidar_iloc_arr[sl]]))
        if n_valid < EM_DWELL_MIN_POINTS:
            continue
        cand = {
            "t0_ns": int(t0),
            "t1_ns": int(t1),
            "span_m": span,
            "n_lidar_rows": int(EM_DWELL_FRAMES),
            "lidar_iloc": [int(v) for v in lidar_iloc[sl]],
            "pose_iloc": [int(v) for v in pidx],
            "median_ns": int(np.median(ts[pidx])),
            "n_valid_zones": int(n_valid),
        }
        if best is None:
            best = cand
            continue
        if cand["n_valid_zones"] > best["n_valid_zones"]:
            best = cand
        elif cand["n_valid_zones"] == best["n_valid_zones"] and cand["span_m"] < best["span_m"]:
            best = cand
        elif (
            cand["n_valid_zones"] == best["n_valid_zones"]
            and abs(cand["span_m"] - best["span_m"]) < 1e-9
            and cand["t0_ns"] < best["t0_ns"]
        ):
            best = cand
    return best


def gather_dwell_tof_points(
    lidar_df: pd.DataFrame,
    lidar_iloc: list[int],
    rays: np.ndarray,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    xs, ds, rs = [], [], []
    for li in lidar_iloc:
        row = lidar_df.iloc[int(li)]
        dist = np.array([float(row.get(f"distance_{i}", np.nan)) for i in range(64)], dtype=np.float64)
        stat = np.array([float(row.get(f"status_{i}", np.nan)) for i in range(64)], dtype=np.float64)
        dist = remap_lidar_zones_to_camera_frame(dist, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)
        stat = remap_lidar_zones_to_camera_frame(stat, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)
        n = min(64, rays.shape[0])
        for j in range(n):
            st = stat[j]
            dj = dist[j]
            if not np.isfinite(st) or int(st) not in EM_TOF_STATUS_OK:
                continue
            if not np.isfinite(dj) or dj < EM_TOF_RANGE_MIN_M or dj > EM_TOF_RANGE_MAX_M:
                continue
            rz_abs = abs(float(rays[j, 2]))
            ray_pinhole = rays[j] / rz_abs if rz_abs > 1e-6 else rays[j]
            xs.append(dj * ray_pinhole)
            ds.append(dj)
            rs.append(rays[j])
    if not xs:
        return np.zeros((0, 3)), np.zeros((0,)), np.zeros((0, 3))
    return np.vstack(xs), np.asarray(ds, dtype=np.float64), np.vstack(rs)


def _solve_weighted_extrinsics_step(
    A: np.ndarray | None = None,
    b: np.ndarray | None = None,
    w: np.ndarray | None = None,
    *,
    H_tt: np.ndarray | None = None,
    g_t: np.ndarray | None = None,
    min_sv: float = 1e-3,
    rcond: float = 0.05,
) -> np.ndarray:
    """Solve translation step dt from normal equations H_tt = A^T W A with observability-aware truncated SVD.

    Singular components with S_i < max(min_sv, rcond * S_max) are zeroed out so unobservable directions
    parallel to planes do not drift.
    """
    if H_tt is None:
        if A is None or b is None:
            return np.zeros(3, dtype=np.float64)
        A_arr = np.asarray(A, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
        if len(A_arr) == 0 or len(b_arr) == 0:
            return np.zeros(3, dtype=np.float64)
        if w is None:
            w_arr = np.ones(len(b_arr), dtype=np.float64)
        else:
            w_arr = np.asarray(w, dtype=np.float64).reshape(-1)
        H_tt = A_arr.T @ (w_arr[:, None] * A_arr)
        g_t = A_arr.T @ (w_arr * b_arr)
    else:
        H_tt = np.asarray(H_tt, dtype=np.float64)
        if g_t is None:
            return np.zeros(H_tt.shape[1], dtype=np.float64)
        g_t = np.asarray(g_t, dtype=np.float64).reshape(-1)

    U, S, Vt = np.linalg.svd(H_tt)
    s_max = float(np.max(S)) if len(S) > 0 else 0.0
    cutoff = max(min_sv, rcond * s_max)

    S_inv = np.zeros_like(S)
    valid = S >= cutoff
    S_inv[valid] = 1.0 / S[valid]

    dt = Vt.T @ (S_inv * (U.T @ g_t))
    return dt


def o3d_model_to_nd(model: np.ndarray) -> tuple[np.ndarray, float]:
    arr = np.asarray(model, dtype=np.float64).reshape(-1)
    if len(arr) < 4:
        return np.zeros(3, dtype=np.float64), 0.0
    a, b, c, d_o3d = [float(v) for v in arr[:4]]
    n = np.array([a, b, c], dtype=np.float64)
    nrm = float(np.linalg.norm(n))
    if nrm < 1e-12:
        return n, 0.0
    n = n / nrm
    d = -float(d_o3d) / nrm
    if d < -1e-6:
        n = -n
        d = -d
    d = max(0.0, float(d))
    return n, float(d)


def planes_are_observable(planes: list[dict]) -> bool:
    if len(planes) < EM_MIN_PLANES:
        return False
    use = [p for p in planes if int(p.get("inlier_count", 0)) >= EM_MIN_INLIERS_PER_PLANE]
    if len(use) < EM_MIN_PLANES:
        return False
    use = use[:EM_MAX_PLANES]
    ortho = 0
    for i in range(len(use)):
        for j in range(i + 1, len(use)):
            dot = abs(float(np.dot(use[i]["n"], use[j]["n"])))
            if dot <= EM_MAX_NORMAL_DOT:
                ortho += 1
    if ortho < 2:
        return False
    N = np.stack([p["n"] for p in use])
    try:
        cond = float(np.linalg.cond(N))
        if not np.isfinite(cond) or cond >= EM_MAX_COND:
            return False
    except Exception:
        return False
    return True


def _has_diverse_plane_pair(
    planes: list[dict],
    counts: list[int] | None = None,
    *,
    min_count: int = EM_MIN_INLIERS_PER_PLANE,
    max_normal_dot: float = EM_MAX_NORMAL_DOT,
) -> bool:
    """Return True if at least two planes meeting min_count have |dot(n_i, n_j)| <= max_normal_dot."""
    if counts is None:
        counts = [int(p.get("inlier_count", 0)) for p in planes]
    normals: list[np.ndarray] = []
    for plane, count in zip(planes, counts):
        if int(count) < int(min_count):
            continue
        n = np.asarray(plane.get("n", []), dtype=np.float64)
        if n.shape != (3,) or not np.all(np.isfinite(n)):
            continue
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-12:
            continue
        normals.append(n / n_norm)
    if len(normals) < 2:
        return False
    dot_limit = float(max_normal_dot)
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            if abs(float(np.dot(normals[i], normals[j]))) <= dot_limit:
                return True
    return False


def planes_have_rotational_diversity(
    planes: list[dict], max_normal_dot: float = EM_MAX_NORMAL_DOT
) -> bool:
    """Return True if at least two well-supported planes constrain the 3-DoF rotational subspace."""
    return _has_diverse_plane_pair(
        planes,
        min_count=EM_MIN_INLIERS_PER_PLANE,
        max_normal_dot=max_normal_dot,
    )


def _deterministic_segment_plane(
    pts: np.ndarray,
    distance_threshold: float,
    num_iterations: int = 400,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 3-point RANSAC + SVD plane refinement (independent of OpenMP threads)."""
    pts = np.asarray(pts, dtype=np.float64)
    n_pts = len(pts)
    if n_pts < 3:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64), np.zeros(0, dtype=np.int64)
    if rng is None:
        rng = np.random.default_rng(42)

    idx0 = rng.integers(0, n_pts, size=num_iterations)
    idx1 = (idx0 + rng.integers(1, n_pts, size=num_iterations)) % n_pts
    idx2 = (idx0 + rng.integers(1, n_pts - 1, size=num_iterations)) % n_pts
    same12 = idx2 == idx1
    idx2[same12] = (idx2[same12] + 1) % n_pts

    p0 = pts[idx0]
    v1 = pts[idx1] - p0
    v2 = pts[idx2] - p0
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-9
    if not np.any(valid):
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64), np.zeros(0, dtype=np.int64)

    normals = normals[valid] / norms[valid, None]
    p0_valid = p0[valid]
    d_o3d = -np.sum(normals * p0_valid, axis=1)

    dists = np.abs(normals @ pts.T + d_o3d[:, None])
    inlier_mask = dists <= distance_threshold
    counts = np.sum(inlier_mask, axis=1)
    max_count = int(np.max(counts))
    if max_count < 3:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64), np.zeros(0, dtype=np.int64)

    # Break ties deterministically by lowest mean inlier distance
    inlier_dists_sum = np.sum(np.where(inlier_mask, dists, 0.0), axis=1)
    scores = counts.astype(np.float64) - (inlier_dists_sum / max(distance_threshold * n_pts, 1e-9))
    best_i = int(np.argmax(scores))
    best_inliers = np.flatnonzero(inlier_mask[best_i])

    # SVD least-squares refit on inliers (matching Open3D post-RANSAC refinement)
    inlier_pts = pts[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    n_fit = vt[-1]
    n_norm = float(np.linalg.norm(n_fit))
    if n_norm > 1e-12:
        n_fit = n_fit / n_norm
        d_fit = -float(np.dot(n_fit, centroid))
        refined_inliers = np.flatnonzero(np.abs(pts @ n_fit + d_fit) <= distance_threshold)
        if len(refined_inliers) >= len(best_inliers):
            best_inliers = refined_inliers
            model = np.array([n_fit[0], n_fit[1], n_fit[2], d_fit], dtype=np.float64)
        else:
            n_best = normals[best_i]
            model = np.array([n_best[0], n_best[1], n_best[2], float(d_o3d[best_i])], dtype=np.float64)
    else:
        n_best = normals[best_i]
        model = np.array([n_best[0], n_best[1], n_best[2], float(d_o3d[best_i])], dtype=np.float64)

    return model, best_inliers


def extract_camera_planes_from_dense_depth(
    dense: np.ndarray, K: np.ndarray
) -> list[dict]:
    z = np.asarray(dense, dtype=np.float64)
    if z.ndim != 2 or z.size == 0:
        return []
    h, w = z.shape
    Kin = np.asarray(K, dtype=np.float64)
    if Kin.shape != (3, 3):
        return []
    fx, fy = float(Kin[0, 0]), float(Kin[1, 1])
    cx, cy = float(Kin[0, 2]), float(Kin[1, 2])
    if fx <= 0 or fy <= 0:
        return []
    stride = EM_DEPTH_SAMPLE_STRIDE
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    zz = z[vs, us]
    keep = np.isfinite(zz) & (zz > 0.2) & (zz < 10.0)
    if not np.any(keep):
        return []
    us, vs, zz = us[keep].astype(float), vs[keep].astype(float), zz[keep]
    pts = np.column_stack([
        (us - cx) * zz / fx,
        (vs - cy) * zz / fy,
        zz,
    ])
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd = pcd.voxel_down_sample(0.02)
    work_pts = np.asarray(pcd.points, dtype=np.float64)
    if len(work_pts) > 1:
        order = np.lexsort((work_pts[:, 2], work_pts[:, 1], work_pts[:, 0]))
        work_pts = work_pts[order]
    rng = np.random.default_rng(42)
    planes = []
    for _ in range(EM_MAX_PLANES):
        if len(work_pts) < 50:
            break
        model, inliers = _deterministic_segment_plane(
            work_pts, distance_threshold=EM_RANSAC_DIST_M, num_iterations=400, rng=rng
        )
        if len(inliers) < EM_MIN_INLIERS_PER_PLANE:
            break
        n, d = o3d_model_to_nd(model)
        inlier_pts = work_pts[inliers].copy()
        planes.append(
            {"n": n, "d": d, "inliers": inlier_pts, "inlier_count": int(len(inliers))}
        )
        mask = np.ones(len(work_pts), dtype=bool)
        mask[inliers] = False
        work_pts = work_pts[mask]
    return planes


def _svd_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    R_o = U @ Vt
    if np.linalg.det(R_o) < 0:
        Vt[-1, :] *= -1
        R_o = U @ Vt
    return R_o


def _geodesic_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R = _svd_so3(R_a @ R_b.T)
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def _assign(X, ray_dirs, distances, planes, R, t):
    p = X @ R.T + t
    r_unit = ray_dirs / np.maximum(np.linalg.norm(ray_dirs, axis=1, keepdims=True), 1e-12)
    r_cam = r_unit @ R.T
    ns = np.stack([pl["n"] for pl in planes])
    ds = np.array([pl["d"] for pl in planes])
    res = p @ ns.T - ds
    idx = np.argmin(np.abs(res), axis=1)
    r = res[np.arange(len(X)), idx]
    n_asg = ns[idx]
    cosb = np.sum(n_asg * r_cam, axis=1)
    keep = (np.abs(cosb) >= EM_GRAZING_COS_MIN) & (np.abs(r) <= EM_ASSIGN_MAX_RES_M)
    sigma = (EM_SIGMA0_M + EM_SIGMA_SLOPE * distances) / np.sqrt(np.maximum(cosb ** 2, 0.05))
    w = 1.0 / (sigma ** 2)
    return idx, r, w, keep, n_asg


def _compute_reprojection_error_px(
    X: np.ndarray,
    n_arr: np.ndarray,
    d_arr: np.ndarray,
    w_arr: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray | None,
) -> float | None:
    if K is None or len(X) == 0:
        return None
    try:
        K_arr = np.asarray(K, dtype=np.float64)
        if K_arr.shape != (3, 3):
            return None
        fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
        cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
        p = X @ R.T + t
        r = np.sum(n_arr * p, axis=1) - d_arr
        p_perp = p - r[:, None] * n_arr
        valid = (p[:, 2] > 0.05) & (p_perp[:, 2] > 0.05) & np.isfinite(w_arr) & (w_arr > 0)
        if not np.any(valid):
            return None
        pv = p[valid]
        qv = p_perp[valid]
        wv = w_arr[valid]
        du = fx * (pv[:, 0] / pv[:, 2] - qv[:, 0] / qv[:, 2])
        dv = fy * (pv[:, 1] / pv[:, 2] - qv[:, 1] / qv[:, 2])
        err_sq = du ** 2 + dv ** 2
        return float(round(np.sqrt(np.average(err_sq, weights=wv)), 4))
    except Exception:
        return None


def _scaled_hessian_cond(J_geom: np.ndarray) -> float:
    """Return condition number of diagonally scaled normal matrix J^T J."""
    if J_geom.ndim != 2 or J_geom.shape[0] == 0 or J_geom.shape[1] == 0:
        return float("inf")
    M = J_geom.T @ J_geom
    diag_M = np.diag(M)
    if not np.all(np.isfinite(diag_M)) or float(np.min(diag_M)) <= 1e-12:
        return float("inf")
    d = np.sqrt(diag_M)
    D = np.diag(1.0 / d)
    M_scaled = D @ M @ D
    w_eigs = np.linalg.eigvalsh(M_scaled)
    lam_max = float(np.max(np.abs(w_eigs)))
    lam_min = float(np.min(np.abs(w_eigs)))
    return lam_max / max(lam_min, 1e-12)


def _huber_pseudo_residual(
    r: np.ndarray, delta: float = EM_HUBER_DELTA_M
) -> tuple[np.ndarray, np.ndarray]:
    """Return IRLS-equivalent Huber pseudo-residual and Jacobian scale factors."""
    abs_r = np.abs(r)
    e_r = np.where(
        abs_r <= delta,
        r,
        np.sign(r) * np.sqrt(np.maximum(0.0, 2.0 * delta * abs_r - delta**2)),
    )
    scale = np.where(
        abs_r <= delta,
        1.0,
        delta / np.maximum(np.abs(e_r), 1e-12),
    )
    return e_r, scale


def em_point_to_plane(X, ray_dirs, distances, planes, T0, K: np.ndarray | None = None) -> dict:
    T0 = np.asarray(T0, dtype=np.float64)
    R = _svd_so3(T0[:3, :3].copy())
    t = T0[:3, 3].copy()
    t0_init = T0[:3, 3].copy()
    base = {
        "T": T0.copy(),
        "accepted": False,
        "reason": None,
        "residual_rms": None,
        "residual_rms_T0": None,
        "cond_M": None,
        "cond_M_rot": None,
        "rotational_subspace_only": False,
        "iterations": 0,
        "inliers_per_plane": [int(p.get("inlier_count", 0)) for p in planes],
        "delta_t_m": 0.0,
        "delta_r_deg": 0.0,
    }
    if not planes_have_rotational_diversity(planes) or len(X) < EM_MIN_TOF_HITS:
        base["reason"] = "unobservable"
        return base
    idx0, r0, w0, keep0, _ = _assign(X, ray_dirs, distances, planes, R, t)
    if not np.any(keep0):
        base["reason"] = "no_inliers"
        return base
    rms_T0 = float(np.sqrt(np.average(r0[keep0] ** 2, weights=w0[keep0])))
    base["residual_rms_T0"] = rms_T0

    def pack(R, t):
        T = np.eye(4)
        T[:3, :3] = _svd_so3(R)
        T[:3, 3] = t
        return T

    ds = np.array([p["d"] for p in planes], dtype=np.float64)
    last_cond: float | None = None
    last_cond_rot: float | None = None
    trihedral_ok = planes_are_observable(planes)
    rotational_subspace_only = not trihedral_ok
    max_rot_pair_dot = max(EM_MAX_NORMAL_DOT, 0.85)
    reg_t_em = 1.0

    for it in range(EM_MAX_ITERS):
        idx, r, w, keep, n_asg = _assign(X, ray_dirs, distances, planes, R, t)
        if int(np.count_nonzero(keep)) < EM_MIN_TOF_HITS:
            base["reason"] = "too_few_tof"
            base["cond_M"] = last_cond
            base["cond_M_rot"] = last_cond_rot
            base["rotational_subspace_only"] = bool(rotational_subspace_only)
            base["T"] = T0.copy()
            base["iterations"] = it
            return base
        Xk, wk, nk = X[keep], w[keep], n_asg[keep]
        sqrt_wk = np.sqrt(wk)
        RX = Xk @ R.T
        d_asg = ds[idx[keep]]

        def _eval_6dof_geom_jac(R_cur: np.ndarray, t_cur: np.ndarray) -> np.ndarray:
            RX_cur = Xk @ R_cur.T
            p_cur = RX_cur + t_cur
            r_cur = np.sum(nk * p_cur, axis=1) - d_asg
            _, scale_cur = _huber_pseudo_residual(r_cur)
            w_scale = (sqrt_wk * scale_cur)[:, None]
            J_geom = np.zeros((len(Xk), 6), dtype=np.float64)
            J_geom[:, :3] = nk * w_scale
            J_geom[:, 3:] = np.cross(RX_cur, nk) * w_scale
            return J_geom

        J0_geom = _eval_6dof_geom_jac(R, t)

        if not rotational_subspace_only and trihedral_ok:
            last_cond = _scaled_hessian_cond(J0_geom)
            if np.isfinite(last_cond) and last_cond < EM_MAX_COND:
                def fun_6dof(x):
                    tau, omega = x[:3], x[3:]
                    Rd = Rotation.from_rotvec(omega).as_matrix() @ R
                    td = t + tau
                    p = Xk @ Rd.T + td
                    r_loc = np.sum(nk * p, axis=1) - d_asg
                    e_r, _ = _huber_pseudo_residual(r_loc)
                    res_data = e_r * sqrt_wk
                    res_reg = (td - t0_init) * np.sqrt(reg_t_em)
                    return np.concatenate([res_data, res_reg])

                def jac_6dof(x):
                    tau, omega = x[:3], x[3:]
                    Rd = Rotation.from_rotvec(omega).as_matrix() @ R
                    td = t + tau
                    J = np.zeros((len(Xk) + 3, 6), dtype=np.float64)
                    J[:len(Xk), :] = _eval_6dof_geom_jac(Rd, td)
                    J[len(Xk):, :3] = np.eye(3) * np.sqrt(reg_t_em)
                    return J

                sol = least_squares(
                    fun_6dof, np.zeros(6), jac=jac_6dof, loss="linear", max_nfev=40
                )
                tau = sol.x[:3]
                omega = sol.x[3:]
                R = Rotation.from_rotvec(omega).as_matrix() @ R
                t = t + tau
                base["iterations"] = it + 1
                if np.linalg.norm(tau) < 1e-3 and np.degrees(np.linalg.norm(omega)) < 0.05:
                    break
                continue

            # 6-DoF ill-conditioned: reset translation to prior and lock 3-DoF rotational subspace
            rotational_subspace_only = True
            if not np.allclose(t, t0_init, atol=0.0, rtol=0.0):
                t = t0_init.copy()
                idx, r, w, keep, n_asg = _assign(X, ray_dirs, distances, planes, R, t)
                if int(np.count_nonzero(keep)) < EM_MIN_TOF_HITS:
                    base["reason"] = "too_few_tof"
                    base["cond_M"] = last_cond
                    base["cond_M_rot"] = last_cond_rot
                    base["rotational_subspace_only"] = True
                    base["T"] = T0.copy()
                    base["iterations"] = it
                    return base
                Xk, wk, nk = X[keep], w[keep], n_asg[keep]
                sqrt_wk = np.sqrt(wk)
                RX = Xk @ R.T
                d_asg = ds[idx[keep]]
                J0_geom = _eval_6dof_geom_jac(R, t)
            else:
                t = t0_init.copy()

        # 3-DoF rotational subspace optimization (translation locked strictly to t0_init)
        t = t0_init.copy()
        active_counts = [int(np.sum((idx == i) & keep)) for i in range(len(planes))]
        if not _has_diverse_plane_pair(
            planes, active_counts, min_count=1, max_normal_dot=max_rot_pair_dot
        ):
            base["reason"] = "ill_conditioned"
            base["cond_M"] = last_cond
            base["cond_M_rot"] = last_cond_rot
            base["rotational_subspace_only"] = True
            base["iterations"] = it
            base["T"] = T0.copy()
            return base

        last_cond_rot = _scaled_hessian_cond(J0_geom[:, 3:6])
        if not np.isfinite(last_cond_rot) or last_cond_rot >= EM_MAX_COND:
            base["reason"] = "ill_conditioned"
            base["cond_M"] = last_cond
            base["cond_M_rot"] = last_cond_rot
            base["rotational_subspace_only"] = True
            base["iterations"] = it
            base["T"] = T0.copy()
            return base

        def fun_rot(omega):
            Rd = Rotation.from_rotvec(omega).as_matrix() @ R
            p = Xk @ Rd.T + t
            r_loc = np.sum(nk * p, axis=1) - d_asg
            e_r, _ = _huber_pseudo_residual(r_loc)
            return e_r * sqrt_wk

        def jac_rot(omega):
            Rd = Rotation.from_rotvec(omega).as_matrix() @ R
            p = Xk @ Rd.T + t
            r_loc = np.sum(nk * p, axis=1) - d_asg
            _, scale_cur = _huber_pseudo_residual(r_loc)
            return np.cross(Xk @ Rd.T, nk) * (sqrt_wk * scale_cur)[:, None]

        sol_rot = least_squares(
            fun_rot, np.zeros(3), jac=jac_rot, loss="linear", max_nfev=40
        )
        omega = sol_rot.x
        R = Rotation.from_rotvec(omega).as_matrix() @ R
        t = t0_init.copy()
        base["iterations"] = it + 1
        if np.degrees(np.linalg.norm(omega)) < 0.05:
            break

    T_star = pack(R, t)
    idx, r, w, keep, n_asg_star = _assign(X, ray_dirs, distances, planes, T_star[:3, :3], T_star[:3, 3])
    common_keep = keep & keep0
    eval_keep = common_keep if np.count_nonzero(common_keep) >= EM_MIN_TOF_HITS else (keep if np.any(keep) else keep0)
    rms_T0 = float(np.sqrt(np.average(r0[eval_keep] ** 2, weights=w0[eval_keep])))
    rms = float(np.sqrt(np.average(r[eval_keep] ** 2, weights=w[eval_keep])))
    dt = float(np.linalg.norm(T_star[:3, 3] - T0[:3, 3]))
    dr = _geodesic_deg(T_star[:3, :3], T0[:3, :3])
    counts = [int(np.sum((idx == i) & keep)) for i in range(len(planes))]
    reproj_T0 = _compute_reprojection_error_px(
        X[eval_keep], n_asg_star[eval_keep], ds[idx[eval_keep]], w0[eval_keep], _svd_so3(T0[:3, :3]), T0[:3, 3], K
    )
    reproj_Tstar = _compute_reprojection_error_px(
        X[eval_keep], n_asg_star[eval_keep], ds[idx[eval_keep]], w[eval_keep], T_star[:3, :3], T_star[:3, 3], K
    )
    base.update({
        "residual_rms": rms,
        "residual_rms_T0": rms_T0,
        "reprojection_error_px_T0": reproj_T0,
        "reprojection_error_px_Tstar": reproj_Tstar,
        "reprojection_residual_px": reproj_Tstar,
        "cond_M": last_cond,
        "cond_M_rot": last_cond_rot,
        "rotational_subspace_only": bool(rotational_subspace_only),
        "inliers_per_plane": counts,
        "delta_t_m": dt,
        "delta_r_deg": dr,
    })
    if rms >= rms_T0 or dt > EM_TRUST_T_M or dr > EM_TRUST_R_DEG:
        base["reason"] = "trust_or_residual"
        base["T"] = T0.copy()
        return base
    if rotational_subspace_only:
        if sum(counts) < EM_MIN_TOF_HITS or not _has_diverse_plane_pair(
            planes,
            counts,
            min_count=EM_MIN_TOF_INLIERS_PER_PLANE,
            max_normal_dot=max_rot_pair_dot,
        ):
            base["reason"] = "inliers"
            base["T"] = T0.copy()
            return base
    elif min(counts) < EM_MIN_TOF_INLIERS_PER_PLANE or sum(counts) < EM_MIN_TOF_HITS:
        base["reason"] = "inliers"
        base["T"] = T0.copy()
        return base
    base["accepted"] = True
    base["T"] = T_star
    base["reason"] = None
    return base


def _identity_T() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def _valid_T(T) -> bool:
    if T is None:
        return False
    try:
        arr = np.asarray(T, dtype=np.float64)
        return arr.shape == (4, 4) and bool(np.all(np.isfinite(arr)))
    except Exception:
        return False


def _json_sanitize(val):
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.floating, float)):
        return float(val) if np.isfinite(val) else None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, dict):
        return {k: _json_sanitize(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_sanitize(v) for v in val]
    return val


def _write_em_json(session_dir: str, payload: dict) -> None:
    path = os.path.join(session_dir, "em_calibration.json")
    serial = dict(payload)
    for key in ("T_lidar_camera", "T0"):
        if key in serial and isinstance(serial[key], np.ndarray):
            serial[key] = serial[key].tolist()
    clean_planes = []
    for p in serial.get("planes", []):
        cp = {
            "n": p["n"].tolist() if isinstance(p.get("n"), np.ndarray) else p.get("n"),
            "d": float(p["d"]) if p.get("d") is not None else None,
            "inlier_count": int(p.get("inlier_count", 0)),
        }
        clean_planes.append(cp)
    serial["planes"] = clean_planes
    if "residual_rms" in serial and "residual_rms_Tstar" in serial:
        del serial["residual_rms"]
    serial = _json_sanitize(serial)
    os.makedirs(session_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serial, f, indent=2)


def extract_planes_from_sparse_tof_points(p: np.ndarray) -> list[dict]:
    work_pts = np.asarray(p, dtype=np.float64)
    if len(work_pts) < EM_MIN_INLIERS_PER_PLANE:
        return []
    rng = np.random.default_rng(42)
    planes = []
    for _ in range(EM_MAX_PLANES):
        if len(work_pts) < EM_MIN_INLIERS_PER_PLANE:
            break
        model, inliers = _deterministic_segment_plane(
            work_pts, distance_threshold=EM_RANSAC_DIST_M, num_iterations=400, rng=rng
        )
        if len(inliers) < EM_MIN_INLIERS_PER_PLANE:
            break
        n, d = o3d_model_to_nd(model)
        inlier_pts = work_pts[inliers].copy()
        planes.append(
            {"n": n, "d": d, "inliers": inlier_pts, "inlier_count": int(len(inliers))}
        )
        mask = np.ones(len(work_pts), dtype=bool)
        mask[inliers] = False
        work_pts = work_pts[mask]
    return planes


def _persist_accepted_extrinsics(
    session_dir: str,
    result: dict,
    flip_h: bool,
    flip_v: bool,
    rot_deg: int | float,
    source_tag: str = "server_em_dwell",
) -> None:
    refined_path = os.path.join(session_dir, "refined_lidar_camera_extrinsics.json")
    refined_data = {
        "config_schema_version": 2,
        "source": source_tag,
        "lidar_to_camera": {
            "rotation_row_major_3x3": result["T_lidar_camera"][:3, :3].flatten().tolist(),
            "translation_meters": result["T_lidar_camera"][:3, 3].tolist(),
        },
        "metrics": {
            "residual_rms_meters": result["residual_rms_Tstar"],
            "reprojection_residual_px": result.get("reprojection_residual_px"),
            "inliers_per_plane": result["inliers_per_plane"],
            "total_points": int(result.get("total_points", sum(result.get("inliers_per_plane", [])))),
            "iterations": result["iterations"],
            "converged": True,
        },
    }
    os.makedirs(session_dir, exist_ok=True)
    with open(refined_path, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(refined_data), f, indent=2)

    processed_path = os.path.join(session_dir, "processed_extrinsics.json")
    proc_data = {}
    if os.path.isfile(processed_path):
        try:
            with open(processed_path, "r", encoding="utf-8") as f:
                proc_data = json.load(f)
        except Exception:
            proc_data = {}
    if not isinstance(proc_data, dict):
        proc_data = {}

    if "T_lidar_camera_initial" not in proc_data and "T_lidar_camera" in proc_data:
        proc_data["T_lidar_camera_initial"] = proc_data["T_lidar_camera"]
    if "extrinsics_calibrated_initial" not in proc_data and "extrinsics_calibrated" in proc_data:
        proc_data["extrinsics_calibrated_initial"] = proc_data["extrinsics_calibrated"]
    proc_data["T_lidar_camera"] = result["T_lidar_camera"].tolist()
    proc_data["extrinsics_calibrated"] = True
    proc_data["extrinsics_source"] = source_tag
    if "lidar_heatmap_display_flip_h" not in proc_data:
        proc_data["lidar_heatmap_display_flip_h"] = bool(flip_h)
    if "lidar_heatmap_display_flip_v" not in proc_data:
        proc_data["lidar_heatmap_display_flip_v"] = bool(flip_v)
    if "camera_sensor_to_display_rotation_deg" not in proc_data:
        try:
            proc_data["camera_sensor_to_display_rotation_deg"] = int(round(float(rot_deg))) % 360
        except (ValueError, TypeError):
            proc_data["camera_sensor_to_display_rotation_deg"] = 90

    with open(processed_path, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(proc_data), f, indent=2)


def extract_camera_planes_from_trihedral_depth(
    dense: np.ndarray, K: np.ndarray
) -> list[dict]:
    """Extract up to 3 mutually orthogonal (trihedral) camera planes from a dense depth map."""
    raw_planes = extract_camera_planes_from_dense_depth(dense, K)
    if len(raw_planes) <= 1:
        return raw_planes
    selected: list[dict] = [raw_planes[0]]
    selected_ids: set[int] = {id(raw_planes[0])}
    for cand in raw_planes[1:]:
        n_c = np.asarray(cand["n"], dtype=np.float64)
        if all(abs(float(np.dot(n_c, np.asarray(p["n"], dtype=np.float64)))) <= 0.65 for p in selected):
            selected.append(cand)
            selected_ids.add(id(cand))
        if len(selected) >= EM_MAX_PLANES:
            break
    if len(selected) < EM_MAX_PLANES:
        for cand in raw_planes:
            if id(cand) in selected_ids:
                continue
            n_c = np.asarray(cand["n"], dtype=np.float64)
            d_c = float(cand["d"])
            parallel_ok = True
            for p in selected:
                dot = float(np.dot(n_c, np.asarray(p["n"], dtype=np.float64)))
                if abs(dot) > 0.65:
                    if abs(d_c - math.copysign(1.0, dot) * float(p["d"])) < 0.06:
                        parallel_ok = False
                        break
            if parallel_ok:
                selected.append(cand)
                selected_ids.add(id(cand))
            if len(selected) >= EM_MAX_PLANES:
                break
    return selected


def _reset_depth_service_transient_kf_state(depth_service: object | None) -> None:
    """Clear transient per-keyframe anchor/semantic state on depth_service without touching _rel_depth_cache."""
    if depth_service is None:
        return
    lock_fn = getattr(depth_service, "_get_cache_lock", None)
    lock = lock_fn() if callable(lock_fn) else None
    ctx = lock if lock is not None else nullcontext()
    with ctx:
        if hasattr(depth_service, "_last_anchored_kf"):
            depth_service._last_anchored_kf = None
        if hasattr(depth_service, "_anchored_kfs"):
            if isinstance(depth_service._anchored_kfs, list):
                depth_service._anchored_kfs.clear()
            else:
                depth_service._anchored_kfs = []
        if hasattr(depth_service, "_last_semantic_kf"):
            depth_service._last_semantic_kf = None
    set_fb = getattr(depth_service, "_set_unanchored_fallback", None)
    if callable(set_fb):
        set_fb(False)


def _clear_depth_cache_on_accept(depth_service: object | None) -> None:
    """Clear pre-calibration DepthOR caches cleanly once refined extrinsics are accepted."""
    if depth_service is None:
        return
    clear_fn = getattr(depth_service, "clear_cache", None)
    if not callable(clear_fn):
        return
    try:
        clear_fn(keep_rel_depth=False)
    except TypeError:
        clear_fn()


def _run_unwarped_depth_for_calibration(
    depth_service: object,
    rgb_img: np.ndarray,
    sparse_tof: np.ndarray,
    K: np.ndarray,
    *,
    g_cam: np.ndarray | None = None,
    z_max_ghost: float | None = None,
    sparse_status: np.ndarray | None = None,
    rgb_path: str | None = None,
) -> np.ndarray | None:
    """Call depth_service.run_depthor_plus without bilateral warping, planar inpainting, or cache leakage."""
    call_variants = (
        {
            "g_cam": g_cam,
            "z_max_ghost": z_max_ghost,
            "sparse_status": sparse_status,
            "rgb_path": rgb_path,
            "apply_bilateral_scale_field": False,
            "apply_planar_inpaint": False,
        },
        {
            "g_cam": g_cam,
            "z_max_ghost": z_max_ghost,
            "sparse_status": sparse_status,
            "rgb_path": rgb_path,
            "apply_bilateral_scale_field": False,
        },
        {
            "g_cam": g_cam,
            "z_max_ghost": z_max_ghost,
            "sparse_status": sparse_status,
            "rgb_path": rgb_path,
        },
        {
            "g_cam": g_cam,
            "z_max_ghost": z_max_ghost,
            "rgb_path": rgb_path,
        },
    )
    for kw in call_variants:
        try:
            return depth_service.run_depthor_plus(rgb_img, sparse_tof, K, **kw)
        except TypeError:
            continue
    return depth_service.run_depthor_plus(rgb_img, sparse_tof, K)


def _format_mkf_fallback_diag(
    mkf: dict | None,
    *,
    mkf_observable_accepted: bool,
    kept_dwell_rot: bool = False,
) -> dict:
    """Format multi-keyframe fallback diagnostics, preserving candidate rejection telemetry."""
    if mkf is None:
        return {
            "attempted": True,
            "accepted": False,
            "reason": "insufficient_keyframes_or_points",
            "delta_r_deg": None,
            "delta_t_m": None,
            "candidate_delta_r_deg": None,
            "candidate_delta_t_m": None,
            "candidate_rms": None,
            "residual_rms_T0": None,
            "residual_rms_Tstar": None,
            "cond_M_geom": None,
            "cond_M_rot": None,
        }
    reason = "kept_dwell_rotational_subspace" if kept_dwell_rot else mkf.get("reason")
    if not kept_dwell_rot and not mkf_observable_accepted and reason is None:
        reason = "unobservable_geometry"
    cand_dr = mkf.get("candidate_delta_r_deg")
    cand_dt = mkf.get("candidate_delta_t_m")
    dr_val = cand_dr if (not mkf_observable_accepted and cand_dr is not None) else mkf.get("delta_r_deg")
    dt_val = cand_dt if (not mkf_observable_accepted and cand_dt is not None) else mkf.get("delta_t_m")
    return {
        "attempted": True,
        "accepted": bool(mkf_observable_accepted),
        "reason": reason,
        "delta_r_deg": dr_val,
        "delta_t_m": dt_val,
        "candidate_delta_r_deg": cand_dr if cand_dr is not None else mkf.get("delta_r_deg"),
        "candidate_delta_t_m": cand_dt if cand_dt is not None else mkf.get("delta_t_m"),
        "candidate_rms": mkf.get("candidate_rms"),
        "residual_rms_T0": mkf.get("residual_rms_T0"),
        "residual_rms_Tstar": mkf.get("residual_rms_Tstar"),
        "cond_M_geom": mkf.get("cond_M_geom"),
        "cond_M_rot": mkf.get("cond_M_rot"),
    }


def clamp_extrinsics_translation_ball(
    t_est: np.ndarray,
    t_nominal: np.ndarray,
    inlier_ratio: float = 1.0,
    max_radius_m: float = 0.005,
    min_inlier_ratio: float = 0.35,
) -> np.ndarray:
    """Clamp refined extrinsics translation to an L2 ball of radius max_radius_m around t_nominal,
    or reject completely (returning t_nominal) when inlier_ratio < min_inlier_ratio."""
    est_arr = np.asarray(t_est, dtype=np.float64)
    nom_arr = np.asarray(t_nominal, dtype=np.float64)
    is_mat = est_arr.shape == (4, 4) and nom_arr.shape == (4, 4)
    t_nom = (nom_arr[:3, 3] if is_mat else nom_arr.reshape(3)).copy()
    t_cur = (est_arr[:3, 3] if is_mat else est_arr.reshape(3)).copy()
    if not np.all(np.isfinite(est_arr)) or float(inlier_ratio) < float(min_inlier_ratio):
        return nom_arr.copy() if is_mat else t_nom
    diff = t_cur - t_nom
    dist = float(np.linalg.norm(diff))
    r_max = max(0.0, float(max_radius_m))
    if dist <= 1e-12:
        t_out = t_nom
    else:
        scale = min(1.0, r_max / dist)
        t_out = t_nom + scale * diff
    if is_mat:
        T_out = est_arr.copy()
        T_out[:3, 3] = t_out
        return T_out
    return t_out


class MultiKeyframePlaneCalibration:
    """Multi-keyframe Point-to-Plane + Wahba-prior extrinsic calibration for handheld scans."""

    def __init__(
        self,
        *,
        T0: np.ndarray,
        R_phone_hub: np.ndarray | None = None,
        rot_deg: int | float = 90,
        extrinsics_calibrated: bool | None = None,
        flip_h: bool = False,
        flip_v: bool = False,
    ) -> None:
        self.T0 = np.asarray(T0, dtype=np.float64).copy()
        self.R_phone_hub = R_phone_hub
        self.rot_deg = rot_deg
        self.extrinsics_calibrated = extrinsics_calibrated
        self.flip_h = bool(flip_h)
        self.flip_v = bool(flip_v)
        self.T_prior = chain_wahba_to_lidar_camera_extrinsics(
            self.T0,
            R_phone_hub,
            rot_deg=rot_deg,
            extrinsics_calibrated=extrinsics_calibrated,
        )
        self.t_init = self.T_prior[:3, 3]

    @staticmethod
    def _pose_matrix_from_dict(row: dict | pd.Series) -> np.ndarray | None:
        try:
            if not all(k in row for k in ("x", "y", "z", "qx", "qy", "qz", "qw")):
                return None
            xyz = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
            quat = np.array([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])], dtype=np.float64)
            if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(quat))):
                return None
            nrm = float(np.linalg.norm(quat))
            if nrm < 1e-8:
                return None
            quat /= nrm
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rotation.from_quat(quat).as_matrix()
            T[:3, 3] = xyz
            return T
        except Exception:
            return None

    def refine(
        self,
        *,
        keyframes: list[dict],
        lidar_df: pd.DataFrame,
        frame_index: dict[int, int] | None,
        rays: np.ndarray,
        K: np.ndarray,
        depth_service: object | None = None,
        pose_df: pd.DataFrame | None = None,
        g_world: np.ndarray | None = None,
        z_max_ghost: float | None = None,
        session_R_dc: np.ndarray | None = None,
    ) -> dict | None:
        if len(keyframes) < 5 or lidar_df is None or len(lidar_df) < 10:
            return None

        rays_arr = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
        z_abs_mkf = np.abs(rays_arr[:, 2:3])
        rays_arr = np.where(z_abs_mkf > 1e-6, rays_arr / np.maximum(z_abs_mkf, 1e-6), rays_arr)
        step = max(1, len(keyframes) // 12)
        sampled_kfs = keyframes[::step][:12]

        # Build a pose lookup table for multi-frame local window accumulation
        pose_records: list[tuple[int, np.ndarray, int | None]] = []
        source_rows = []
        if pose_df is not None and isinstance(pose_df, pd.DataFrame) and not pose_df.empty:
            for _, prow in pose_df.iterrows():
                source_rows.append(prow)
        else:
            source_rows = list(keyframes)
        for prow in source_rows:
            ts_val = prow.get("device_timestamp_ns")
            if ts_val is None or not np.isfinite(float(ts_val)):
                continue
            T_wc = self._pose_matrix_from_dict(prow)
            if T_wc is None:
                continue
            frm = prow.get("frame")
            frm_int = int(frm) if frm is not None and np.isfinite(float(frm)) else None
            pose_records.append((int(float(ts_val)), T_wc, frm_int))
        pose_records.sort(key=lambda item: item[0])
        pose_ts_arr = np.array([item[0] for item in pose_records], dtype=np.int64) if pose_records else np.zeros(0, dtype=np.int64)

        R_wc_all_mkf = np.array([item[1][:3, :3] for item in pose_records], dtype=np.float64) if pose_records else None
        first_rgb_p = next(
            (kf.get("_rgb_path") or kf.get("rgb_path") for kf in sampled_kfs if (kf.get("_rgb_path") or kf.get("rgb_path"))),
            None,
        )
        w_est, h_est = probe_session_image_size(rgb_path=first_rgb_p, K=K)
        if session_R_dc is not None:
            session_R_dc = np.asarray(session_R_dc, dtype=np.float64)
        else:
            session_R_dc = resolve_sensor_to_vio_rotation(
                self.rot_deg, img_w=w_est, img_h=h_est, R_wc_all=R_wc_all_mkf, g_world=g_world
            )
        if not np.allclose(session_R_dc, np.eye(3)):
            for idx_rec in range(len(pose_records)):
                ts_r, T_r, frm_r = pose_records[idx_rec]
                T_r_new = T_r.copy()
                T_r_new[:3, :3] = T_r[:3, :3] @ session_R_dc
                pose_records[idx_rec] = (ts_r, T_r_new, frm_r)

        all_X = []
        all_n = []
        all_d = []
        all_w = []
        all_planes = []
        total_candidates = 0
        total_inliers = 0

        R_prior = _svd_so3(self.T_prior[:3, :3].copy())
        t_prior = self.T_prior[:3, 3].copy()

        try:
            for kf in sampled_kfs:
                rgb_path = kf.get("_rgb_path") or kf.get("rgb_path")
                rgb_img = cv2.imread(rgb_path) if (rgb_path and cv2 is not None) else None
                if rgb_img is not None:
                    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

                row = lookup_lidar_row(
                    lidar_df, kf.get("frame"), kf.get("device_timestamp_ns"), frame_index=frame_index
                )
                if row is None:
                    continue
                li = lidar_df.index.get_loc(row.name)
                if not isinstance(li, (int, np.integer)):
                    li = int(np.min(np.atleast_1d(li)))
                X_k, dist_k, rdir_k = gather_dwell_tof_points(
                    lidar_df, [int(li)], rays_arr, flip_h=self.flip_h, flip_v=self.flip_v, rot_deg=self.rot_deg
                )
                if len(X_k) < 12:
                    continue

                T_wc_k = self._pose_matrix_from_dict(kf)
                if T_wc_k is not None and not np.allclose(session_R_dc, np.eye(3)):
                    T_wc_k = T_wc_k.copy()
                    T_wc_k[:3, :3] = T_wc_k[:3, :3] @ session_R_dc
                window_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
                    (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), X_k, dist_k, rdir_k)
                ]

                # Gather nearby frames within +/- 800 ms using relative camera pose T_{c_k c_m}
                kf_ts = kf.get("device_timestamp_ns")
                if T_wc_k is not None and kf_ts is not None and len(pose_ts_arr) > 1:
                    T_ck_w = np.linalg.inv(T_wc_k)
                    dt_ns = np.abs(pose_ts_arr - int(float(kf_ts)))
                    near_idx = np.flatnonzero((dt_ns > 20_000_000) & (dt_ns <= 800_000_000))
                    if len(near_idx) > 6:
                        sel = np.linspace(0, len(near_idx) - 1, 6, dtype=int)
                        near_idx = near_idx[sel]
                    used_li = {int(li)}
                    for ni in near_idx:
                        ts_m, T_wc_m, frm_m = pose_records[int(ni)]
                        row_m = lookup_lidar_row(lidar_df, frm_m, ts_m, frame_index=frame_index)
                        if row_m is None:
                            continue
                        li_m = lidar_df.index.get_loc(row_m.name)
                        if not isinstance(li_m, (int, np.integer)):
                            li_m = int(np.min(np.atleast_1d(li_m)))
                        if int(li_m) in used_li:
                            continue
                        used_li.add(int(li_m))
                        X_m, dist_m, rdir_m = gather_dwell_tof_points(
                            lidar_df, [int(li_m)], rays_arr, flip_h=self.flip_h, flip_v=self.flip_v, rot_deg=self.rot_deg
                        )
                        if len(X_m) < 12:
                            continue
                        T_ck_cm = T_ck_w @ T_wc_m
                        R_ck_cm = T_ck_cm[:3, :3]
                        t_ck_cm = T_ck_cm[:3, 3]
                        if float(np.linalg.norm(t_ck_cm)) <= 0.50:
                            window_frames.append((R_ck_cm, t_ck_cm, X_m, dist_m, rdir_m))

                planes_k = []
                if rgb_img is not None and depth_service is not None and hasattr(depth_service, "run_depthor_plus"):
                    try:
                        h, w = rgb_img.shape[:2]
                        dists_raw = np.array([float(row.get(f"distance_{i}", np.nan)) for i in range(64)], dtype=np.float64)
                        sparse_status = None
                        if all(f"status_{i}" in row.index for i in range(64)):
                            stats_raw = np.array([float(row.get(f"status_{i}", 0.0)) for i in range(64)], dtype=np.float64)
                            sparse_tof, sparse_status = project_lidar_frame_to_sparse_tof_with_status(
                                dists_raw, stats_raw, rays_arr, self.T_prior, K, h, w,
                                flip_h=self.flip_h, flip_v=self.flip_v, rot_deg=self.rot_deg
                            )
                        else:
                            sparse_tof = project_lidar_frame_to_sparse_tof(
                                dists_raw, rays_arr, self.T_prior, K, h, w,
                                flip_h=self.flip_h, flip_v=self.flip_v, rot_deg=self.rot_deg
                            )
                        g_cam = None
                        if g_world is not None and all(k in kf for k in ("qx", "qy", "qz", "qw")):
                            R_wc = Rotation.from_quat([kf["qx"], kf["qy"], kf["qz"], kf["qw"]]).as_matrix() @ session_R_dc
                            g_cam = R_wc.T @ np.asarray(g_world, dtype=float)
                        _reset_depth_service_transient_kf_state(depth_service)
                        dense = _run_unwarped_depth_for_calibration(
                            depth_service,
                            rgb_img,
                            sparse_tof,
                            K,
                            g_cam=g_cam,
                            z_max_ghost=z_max_ghost,
                            sparse_status=sparse_status,
                            rgb_path=None,
                        )
                        if dense is not None:
                            planes_k = extract_camera_planes_from_trihedral_depth(dense, K)
                    except Exception:
                        planes_k = []

                if not planes_k:
                    # Extract planes from the multi-frame accumulated dToF cloud in keyframe c_k
                    pts_ck_list = []
                    for R_rel, t_rel, X_m, _, _ in window_frames:
                        p_cm = X_m @ R_prior.T + t_prior
                        p_ck = p_cm @ R_rel.T + t_rel
                        pts_ck_list.append(p_ck)
                    p_cam_window = np.vstack(pts_ck_list)
                    planes_k = extract_planes_from_sparse_tof_points(p_cam_window)
                if not planes_k:
                    continue

                for pl in planes_k:
                    all_planes.append(pl)

                # Pull planes (n_k, d_k) in c_k back to each frame c_m in window_frames:
                # n'_{k,m} = R_{c_k c_m}^T n_k, d'_{k,m} = d_k - n_k^T t_{c_k c_m}
                for R_rel, t_rel, X_m, dist_m, rdir_m in window_frames:
                    planes_m = []
                    for pl in planes_k:
                        n_k = np.asarray(pl["n"], dtype=np.float64)
                        d_k = float(pl["d"])
                        n_m = R_rel.T @ n_k
                        d_m = d_k - float(np.dot(n_k, t_rel))
                        if d_m < 0.0:
                            n_m = -n_m
                            d_m = -d_m
                        if d_m > 0.10:
                            planes_m.append({"n": n_m, "d": d_m, "inlier_count": pl.get("inlier_count", 0)})
                    if not planes_m:
                        continue
                    idx_m, r_m, w_m, keep_m, n_asg_m = _assign(
                        X_m, rdir_m, dist_m, planes_m, R_prior, t_prior
                    )
                    total_candidates += int(len(X_m))
                    total_inliers += int(np.count_nonzero(keep_m))
                    if np.count_nonzero(keep_m) < 8:
                        continue
                    ds_m = np.array([p["d"] for p in planes_m], dtype=np.float64)
                    all_X.append(X_m[keep_m])
                    all_n.append(n_asg_m[keep_m])
                    all_d.append(ds_m[idx_m[keep_m]])
                    all_w.append(w_m[keep_m])
        finally:
            _reset_depth_service_transient_kf_state(depth_service)

        if not all_X:
            return None

        X_pool = np.vstack(all_X)
        n_pool = np.vstack(all_n)
        d_pool = np.concatenate(all_d)
        w_pool = np.concatenate(all_w)
        if len(X_pool) < EM_MIN_TOF_HITS:
            return None

        p0 = X_pool @ R_prior.T + t_prior
        r0 = np.sum(n_pool * p0, axis=1) - d_pool
        rms_prior = float(np.sqrt(np.average(r0 ** 2, weights=w_pool)))

        # Evaluate 6-DoF and 3-DoF rotational subspace conditioning before solving so
        # rotation-only pools optimize solely over so(3) with zero translation drift.
        reg_t = 1.0 / (0.025 ** 2)
        reg_r = 1.0 / (np.radians(2.0) ** 2)
        RX = X_pool @ R_prior.T
        _, scale0_mkf = _huber_pseudo_residual(r0)
        J0_geom_mkf = np.hstack([n_pool, np.cross(RX, n_pool)]) * (np.sqrt(w_pool) * scale0_mkf)[:, None]
        cond_M_geom = _scaled_hessian_cond(J0_geom_mkf)
        cond_M_rot = _scaled_hessian_cond(J0_geom_mkf[:, 3:6])
        mkf_full_6dof_obs = bool(np.isfinite(cond_M_geom) and cond_M_geom < EM_MAX_COND)
        mkf_rot_obs = bool((not mkf_full_6dof_obs) and np.isfinite(cond_M_rot) and cond_M_rot < EM_MAX_COND)
        obs_ok = bool(mkf_full_6dof_obs or mkf_rot_obs)

        def _huber_data_residual(R_mat: np.ndarray, t_vec: np.ndarray) -> np.ndarray:
            p = X_pool @ R_mat.T + t_vec
            r = np.sum(n_pool * p, axis=1) - d_pool
            e_r, _ = _huber_pseudo_residual(r)
            return e_r * np.sqrt(w_pool)

        def fun_reg(x):
            tau_v, omega_v = x[:3], x[3:]
            Rd = Rotation.from_rotvec(omega_v).as_matrix() @ R_prior
            td = t_prior + tau_v
            res_data = _huber_data_residual(Rd, td)
            res_prior = np.concatenate([tau_v * np.sqrt(reg_t), omega_v * np.sqrt(reg_r)])
            return np.concatenate([res_data, res_prior])

        def fun_rot_reg(omega_v):
            Rd = Rotation.from_rotvec(omega_v).as_matrix() @ R_prior
            res_data = _huber_data_residual(Rd, t_prior)
            res_prior = omega_v * np.sqrt(reg_r)
            return np.concatenate([res_data, res_prior])

        # Reference baseline for total drift relative to T0 (accounting for inverted 180-deg bootstrap if uncalibrated)
        R0_raw = self.T0[:3, :3]
        is_inv_boot = (not bool(self.extrinsics_calibrated)) and (R0_raw[0, 0] < -0.5) and (R0_raw[1, 1] < -0.5)
        if is_inv_boot:
            R_dc_ref = _display_to_camera_sensor_rotation(self.rot_deg)
            R_ref_t0 = R_prior
            t_ref_t0 = R_dc_ref.T @ self.T0[:3, 3]
        else:
            R_ref_t0 = _svd_so3(self.T0[:3, :3])
            t_ref_t0 = self.T0[:3, 3]
        dt_prior_t0 = float(np.linalg.norm(t_prior - t_ref_t0))

        inlier_ratio = float(total_inliers) / float(max(total_candidates, 1))
        sol_rot2 = None
        phase2_ran = False
        if mkf_rot_obs:
            sol = least_squares(fun_rot_reg, np.zeros(3), loss="linear", max_nfev=35)
            tau = np.zeros(3, dtype=np.float64)
            omega = sol.x
            R_cand = _svd_so3(Rotation.from_rotvec(omega).as_matrix() @ R_prior)
            t_cand = t_prior.copy()
            translation_clamped = False
            dt_raw = 0.0
            dt_total_raw = dt_prior_t0
            dt = 0.0
            dt_total_cand = dt_prior_t0
            dr = float(np.degrees(np.linalg.norm(omega)))
            dr_total_cand = _geodesic_deg(R_cand, R_ref_t0)
            trust_ok = (
                (dt_prior_t0 <= EM_TRUST_T_M)
                and (dr <= EM_TRUST_R_DEG)
                and (dr_total_cand <= EM_TRUST_R_DEG)
            )
        else:
            sol = least_squares(fun_reg, np.zeros(6), loss="linear", max_nfev=35)
            tau_raw = sol.x[:3]
            omega_raw = sol.x[3:]
            R_cand = _svd_so3(Rotation.from_rotvec(omega_raw).as_matrix() @ R_prior)
            t_cand_raw = t_prior + tau_raw
            dt_raw = float(np.linalg.norm(tau_raw))
            dr = float(np.degrees(np.linalg.norm(omega_raw)))
            dt_total_raw = float(np.linalg.norm(t_cand_raw - t_ref_t0))
            dr_total_cand = _geodesic_deg(R_cand, R_ref_t0)

            T_cand = np.eye(4, dtype=np.float64)
            T_cand[:3, :3] = R_cand
            T_cand[:3, 3] = t_cand_raw
            T_clamped = clamp_extrinsics_translation_ball(
                T_cand,
                self.T_prior,
                inlier_ratio=inlier_ratio,
                max_radius_m=0.005,
                min_inlier_ratio=0.35,
            )
            R_cand = T_clamped[:3, :3]
            t_cand = T_clamped[:3, 3]
            translation_clamped = bool(inlier_ratio >= 0.35 and dt_raw > 0.005 + 1e-12)
            dt = float(np.linalg.norm(t_cand - t_prior))
            dt_total_cand = float(np.linalg.norm(t_cand - t_ref_t0))

            if (
                mkf_full_6dof_obs
                and np.isfinite(cond_M_rot)
                and cond_M_rot < EM_MAX_COND
                and inlier_ratio >= 0.35
                and dt_prior_t0 <= EM_TRUST_T_M
                and translation_clamped
            ):
                def fun_rot_clamped(omega_v):
                    Rd = Rotation.from_rotvec(omega_v).as_matrix() @ R_prior
                    res_data = _huber_data_residual(Rd, t_cand)
                    res_prior = omega_v * np.sqrt(reg_r)
                    return np.concatenate([res_data, res_prior])

                omega_init = (
                    omega_raw
                    if (dt_raw <= EM_TRUST_T_M and dr <= 2.0 * EM_TRUST_R_DEG)
                    else np.zeros(3, dtype=np.float64)
                )
                sol_rot2 = least_squares(fun_rot_clamped, omega_init, loss="linear", max_nfev=35)
                phase2_ran = True
                omega = sol_rot2.x
                R_cand = _svd_so3(Rotation.from_rotvec(omega).as_matrix() @ R_prior)
                dr = float(np.degrees(np.linalg.norm(omega)))
                dr_total_cand = _geodesic_deg(R_cand, R_ref_t0)
                trust_ok = (
                    (dt_total_cand <= EM_TRUST_T_M)
                    and (dr <= EM_TRUST_R_DEG)
                    and (dr_total_cand <= EM_TRUST_R_DEG)
                )
            else:
                trust_ok = (
                    (dt_raw <= EM_TRUST_T_M)
                    and (dr <= EM_TRUST_R_DEG)
                    and (dt_total_raw <= EM_TRUST_T_M)
                    and (dr_total_cand <= EM_TRUST_R_DEG)
                )

        p_cand = X_pool @ R_cand.T + t_cand
        r_cand = np.sum(n_pool * p_cand, axis=1) - d_pool
        rms_cand = float(np.sqrt(np.average(r_cand ** 2, weights=w_pool)))
        reproj_px_cand = _compute_reprojection_error_px(
            X_pool, n_pool, d_pool, w_pool, R_cand, t_cand, K
        )
        candidate_dr_deg = float(dr_total_cand if dr_total_cand > 0 else dr)
        candidate_dt_m = float(0.0 if mkf_rot_obs else (dt_total_cand if phase2_ran else dt_total_raw))

        reproj_ok = (
            reproj_px_cand is None
            or not np.isfinite(float(reproj_px_cand))
            or float(reproj_px_cand) <= EM_MKF_MAX_REPROJ_PX
        )
        residual_ok = bool(
            np.isfinite(rms_cand)
            and rms_cand <= EM_MKF_MAX_RESIDUAL_RMS_M
            and reproj_ok
        )
        min_rel_needed = (
            EM_MKF_MIN_REL_IMPROVEMENT
            if (bool(self.extrinsics_calibrated) and candidate_dr_deg > 0.5)
            else 0.0
        )
        improved = bool(
            rms_cand < rms_prior - 1e-6
            and rms_cand <= rms_prior * (1.0 - min_rel_needed) + 1e-9
        )

        if trust_ok and obs_ok and inlier_ratio >= 0.35 and residual_ok and improved:
            R_star = R_cand
            t_star = t_cand
            rms_star = rms_cand
            dt_total = dt_total_cand
            dr_total = dr_total_cand
            accepted = True
            reason = None
        else:
            R_star = R_prior
            t_star = t_prior
            rms_star = rms_prior
            dt = 0.0
            dr = 0.0
            dt_total = 0.0
            dr_total = 0.0
            accepted = False
            if not trust_ok:
                reason = "trust_region_exceeded"
            elif not obs_ok:
                reason = "ill_conditioned"
            elif inlier_ratio < 0.35:
                reason = "low_inlier_ratio"
            elif not residual_ok:
                reason = "residual_too_high"
            else:
                reason = "no_improvement"

        total_nfev = int(getattr(sol, "nfev", 1)) + (
            int(getattr(sol_rot2, "nfev", 0)) if sol_rot2 is not None else 0
        )

        T_star = np.eye(4, dtype=np.float64)
        T_star[:3, :3] = R_star
        T_star[:3, 3] = t_star

        # Report total delta and RMS improvement relative to the input T0 as well as T_prior
        p_t0 = X_pool @ R_ref_t0.T + t_ref_t0
        r_t0 = np.sum(n_pool * p_t0, axis=1) - d_pool
        rms_t0_raw = float(np.sqrt(np.average(r_t0 ** 2, weights=w_pool)))
        rms_T0_report = rms_t0_raw
        reproj_px_t0 = _compute_reprojection_error_px(
            X_pool, n_pool, d_pool, w_pool, R_ref_t0, t_ref_t0, K
        )
        reproj_px_star = (
            reproj_px_cand
            if accepted
            else _compute_reprojection_error_px(
                X_pool, n_pool, d_pool, w_pool, R_star, t_star, K
            )
        )

        J_geom = np.hstack([n_pool, np.cross(RX, n_pool)]) * np.sqrt(w_pool)[:, None]
        M = J_geom.T @ J_geom + np.diag([reg_t, reg_t, reg_t, reg_r, reg_r, reg_r])
        d_diag = np.sqrt(np.maximum(np.diag(M), 1e-12))
        D = np.diag(1.0 / d_diag)
        eigs = np.linalg.eigvalsh(D @ M @ D)
        cond_M = float(np.max(np.abs(eigs)) / max(float(np.min(np.abs(eigs))), 1e-12))

        return {
            "T_lidar_camera": T_star,
            "T_refined": T_star.copy(),
            "accepted": accepted,
            "reason": reason,
            "plane_source": "multi_keyframe_em",
            "T0": self.T_prior,
            "dwell": {
                "t0_ns": int(sampled_kfs[0].get("device_timestamp_ns", 0)),
                "t1_ns": int(sampled_kfs[-1].get("device_timestamp_ns", 0)),
                "n_lidar_rows": len(sampled_kfs),
                "span_m": 0.0,
                "total_candidates": int(total_candidates),
                "total_inliers": int(total_inliers),
                "inlier_ratio": float(inlier_ratio),
                "translation_clamped": bool(translation_clamped and accepted),
            },
            "planes": all_planes[:6],
            "inliers_per_plane": [int(p.get("inlier_count", 0)) for p in all_planes[:6]],
            "total_points": int(max(len(X_pool), sum(int(p.get("inlier_count", 0)) for p in all_planes[:6]))),
            "iterations": total_nfev,
            "cond_M": cond_M,
            "cond_M_geom": cond_M_geom,
            "cond_M_rot": cond_M_rot,
            "rotational_subspace_only": bool(mkf_rot_obs),
            "residual_rms_T0": rms_T0_report,
            "residual_rms_Tstar": rms_star,
            "residual_rms": rms_star,
            "reprojection_error_px_T0": reproj_px_t0,
            "reprojection_error_px_Tstar": reproj_px_star,
            "reprojection_residual_px": reproj_px_star,
            "delta_t_m": 0.0 if mkf_rot_obs else (dt_total if dt_total > 0 else dt),
            "delta_r_deg": dr_total if dr_total > 0 else dr,
            "candidate_delta_r_deg": candidate_dr_deg,
            "candidate_delta_t_m": candidate_dt_m,
            "candidate_rms": float(rms_cand),
        }


def _refine_multi_keyframe_extrinsics(
    *,
    T0: np.ndarray,
    keyframes: list[dict],
    lidar_df: pd.DataFrame,
    frame_index: dict[int, int] | None,
    rays: np.ndarray,
    K: np.ndarray,
    depth_service: object,
    flip_h: bool,
    flip_v: bool,
    rot_deg: int | float,
    session_dir: str,
    g_world: np.ndarray | None = None,
    z_max_ghost: float | None = None,
    pose_df: pd.DataFrame | None = None,
    session_R_dc: np.ndarray | None = None,
) -> dict | None:
    """Multi-keyframe Point-to-Plane + Wahba-prior extrinsic calibration for handheld scans."""
    if len(keyframes) < 5 or lidar_df is None or len(lidar_df) < 10:
        return None

    proc_path = os.path.join(session_dir, "processed_extrinsics.json")
    R_phone_hub = None
    ext_cal = None
    if os.path.isfile(proc_path):
        try:
            with open(proc_path, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            if pdata.get("R_phone_hub") is not None:
                R_phone_hub = np.asarray(pdata["R_phone_hub"], dtype=np.float64)
            ext_cal = pdata.get("extrinsics_calibrated_initial", pdata.get("extrinsics_calibrated"))
        except Exception:
            pass

    calibrator = MultiKeyframePlaneCalibration(
        T0=T0,
        R_phone_hub=R_phone_hub,
        rot_deg=rot_deg,
        extrinsics_calibrated=ext_cal,
        flip_h=flip_h,
        flip_v=flip_v,
    )
    return calibrator.refine(
        keyframes=keyframes,
        lidar_df=lidar_df,
        frame_index=frame_index,
        rays=rays,
        K=K,
        depth_service=depth_service,
        pose_df=pose_df,
        g_world=g_world,
        z_max_ghost=z_max_ghost,
        session_R_dc=session_R_dc,
    )


def refine_lidar_camera_extrinsics_em(
    *,
    T0: np.ndarray | None = None,
    T_init: np.ndarray | None = None,
    pose_df: pd.DataFrame | None = None,
    keyframes: list[dict] | None = None,
    lidar_pack: dict | None = None,
    lidar_df: pd.DataFrame | None = None,
    K: np.ndarray | None = None,
    depth_service: object | None = None,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: int | float = 0,
    session_dir: str = "",
    g_world: np.ndarray | None = None,
    z_max_ghost: float | None = None,
    session_R_dc: np.ndarray | None = None,
) -> dict:
    if T0 is None and T_init is not None:
        T0 = T_init
    if lidar_pack is None and lidar_df is not None:
        lidar_pack = {"df": lidar_df}
    if keyframes is None:
        keyframes = []
    if pose_df is None:
        pose_df = pd.DataFrame()
    if K is None:
        K = np.eye(3, dtype=np.float64)

    if _valid_T(T0) and session_dir and os.path.isdir(session_dir):
        proc_ext_p = os.path.join(session_dir, "processed_extrinsics.json")
        if os.path.isfile(proc_ext_p):
            try:
                with open(proc_ext_p, "r", encoding="utf-8") as f:
                    pe_data = json.load(f)
                t_init = pe_data.get("T_lidar_camera_initial")
                t_cur = pe_data.get("T_lidar_camera")
                if _valid_T(t_init) and _valid_T(t_cur) and np.allclose(T0, t_cur, atol=1e-6):
                    T0 = np.asarray(t_init, dtype=np.float64)
            except Exception:
                pass
    T_fallback = T0 if _valid_T(T0) else _identity_T()
    result = {
        "T_lidar_camera": np.asarray(T_fallback, dtype=np.float64).copy(),
        "T_refined": np.asarray(T_fallback, dtype=np.float64).copy(),
        "accepted": False,
        "reason": "no_dwell",
        "plane_source": None,
        "T0": np.asarray(T_fallback, dtype=np.float64).copy(),
        "dwell": {"t0_ns": None, "t1_ns": None, "n_lidar_rows": 0, "span_m": None},
        "planes": [],
        "inliers_per_plane": [],
        "iterations": 0,
        "cond_M": None,
        "cond_M_rot": None,
        "rotational_subspace_only": False,
        "residual_rms_T0": None,
        "residual_rms_Tstar": None,
        "residual_rms": None,
        "delta_t_m": None,
        "delta_r_deg": None,
    }

    def _mkf_is_geometrically_observable(mkf_res: dict | None) -> bool:
        if mkf_res is None or not mkf_res.get("accepted"):
            return False
        cond_g = mkf_res.get("cond_M_geom")
        if cond_g is None:
            return True
        try:
            if np.isfinite(float(cond_g)) and float(cond_g) < EM_MAX_COND:
                return True
        except (TypeError, ValueError):
            return False
        if bool(mkf_res.get("rotational_subspace_only")):
            cond_r = mkf_res.get("cond_M_rot")
            if cond_r is None:
                return True
            try:
                return bool(np.isfinite(float(cond_r)) and float(cond_r) < EM_MAX_COND)
            except (TypeError, ValueError):
                return False
        return False

    try:
        if not _valid_T(T0):
            result["reason"] = "invalid_T0"
            _write_em_json(session_dir, result)
            return result

        lidar_df = lidar_pack.get("df") if isinstance(lidar_pack, dict) else None
        frame_index = lidar_pack.get("frame_index") if isinstance(lidar_pack, dict) else None
        rays = lidar_pack.get("rays") if isinstance(lidar_pack, dict) else None
        if rays is None:
            rays = np.asarray(project_lidar_rays(pinhole=True), dtype=np.float64)
        else:
            rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
            z_abs = np.abs(rays[:, 2:3])
            rays = np.where(z_abs > 1e-6, rays / np.maximum(z_abs, 1e-6), rays)

        dwell = find_stationary_dwell(pose_df, lidar_df, frame_index=frame_index)
        if dwell is None:
            mkf = _refine_multi_keyframe_extrinsics(
                T0=np.asarray(T0, dtype=np.float64),
                keyframes=keyframes,
                lidar_df=lidar_df,
                frame_index=frame_index,
                rays=rays,
                K=K,
                depth_service=depth_service,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                session_dir=session_dir,
                g_world=g_world,
                z_max_ghost=z_max_ghost,
                pose_df=pose_df,
                session_R_dc=session_R_dc,
            )
            if _mkf_is_geometrically_observable(mkf):
                result.update(mkf)
                result["rotational_subspace_only"] = bool(mkf.get("rotational_subspace_only", False))
                result["cond_M_rot"] = mkf.get("cond_M_rot")
                result["T_refined"] = result["T_lidar_camera"]
                _persist_accepted_extrinsics(
                    session_dir,
                    result,
                    flip_h,
                    flip_v,
                    rot_deg,
                    source_tag=str(result.get("plane_source") or "multi_keyframe_em"),
                )
                _clear_depth_cache_on_accept(depth_service)
                _write_em_json(session_dir, result)
                return result
            result["reason"] = "no_dwell"
            result["mkf_fallback"] = _format_mkf_fallback_diag(mkf, mkf_observable_accepted=False)
            _write_em_json(session_dir, result)
            return result

        result["dwell"] = {
            "t0_ns": dwell.get("t0_ns"),
            "t1_ns": dwell.get("t1_ns"),
            "n_lidar_rows": dwell.get("n_lidar_rows", 0),
            "span_m": dwell.get("span_m"),
        }

        X, distances, ray_dirs = gather_dwell_tof_points(
            lidar_df,
            dwell.get("lidar_iloc", []),
            rays,
            flip_h=flip_h,
            flip_v=flip_v,
            rot_deg=rot_deg,
        )
        if len(X) == 0:
            result["reason"] = "dwell_tof_empty"
            _write_em_json(session_dir, result)
            return result

        if len(X) < EM_MIN_TOF_HITS:
            result["reason"] = "too_few_tof"
            _write_em_json(session_dir, result)
            return result

        best_kf = None
        min_dt = None
        median_ns = dwell.get("median_ns")
        if median_ns is not None:
            for kf in keyframes:
                rgb_path = kf.get("_rgb_path") or kf.get("rgb_path")
                ts = kf.get("device_timestamp_ns")
                if not rgb_path or ts is None:
                    continue
                try:
                    dt = abs(float(ts) - float(median_ns))
                except (ValueError, TypeError):
                    continue
                if min_dt is None or dt < min_dt:
                    min_dt = dt
                    best_kf = kf

        if best_kf is None:
            result["reason"] = "no_dwell_rgb"
            _write_em_json(session_dir, result)
            return result

        rgb_path = best_kf.get("_rgb_path") or best_kf.get("rgb_path")
        rgb_img = cv2.imread(rgb_path) if (cv2 is not None and rgb_path) else None
        if rgb_img is None:
            result["reason"] = "no_dwell_rgb"
            _write_em_json(session_dir, result)
            return result
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

        h, w = rgb_img.shape[:2]
        sparse_tof = np.zeros((h, w), dtype=np.float32)
        sparse_status = None
        row = lookup_lidar_row(
            lidar_df,
            best_kf.get("frame"),
            best_kf.get("device_timestamp_ns"),
            frame_index=frame_index,
        )
        if row is not None and rays is not None:
            dists = np.array([float(row.get(f"distance_{i}", np.nan)) for i in range(64)], dtype=np.float64)
            if all(f"status_{i}" in row.index for i in range(64)):
                stats = np.array([float(row.get(f"status_{i}", 0.0)) for i in range(64)], dtype=np.float64)
                sparse_tof, sparse_status = project_lidar_frame_to_sparse_tof_with_status(
                    dists,
                    stats,
                    rays,
                    T0,
                    K,
                    h,
                    w,
                    flip_h=flip_h,
                    flip_v=flip_v,
                    rot_deg=rot_deg,
                )
            else:
                sparse_tof = project_lidar_frame_to_sparse_tof(
                    dists,
                    rays,
                    T0,
                    K,
                    h,
                    w,
                    flip_h=flip_h,
                    flip_v=flip_v,
                    rot_deg=rot_deg,
                )

        planes = []
        plane_source = None
        if depth_service is not None and hasattr(depth_service, "run_depthor_plus"):
            try:
                g_cam = None
                if g_world is not None and all(k in best_kf for k in ("qx", "qy", "qz", "qw")):
                    R_wc_all_em = None
                    if pose_df is not None and all(c in pose_df.columns for c in ("qx", "qy", "qz", "qw")) and len(pose_df) > 0:
                        try:
                            R_wc_all_em = Rotation.from_quat(
                                pose_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
                            ).as_matrix()
                        except Exception:
                            R_wc_all_em = None
                    if session_R_dc is not None:
                        R_dc_em = np.asarray(session_R_dc, dtype=np.float64)
                    else:
                        R_dc_em = resolve_sensor_to_vio_rotation(
                            rot_deg, img_w=w, img_h=h, R_wc_all=R_wc_all_em, g_world=g_world
                        )
                    R_dw = (
                        Rotation.from_quat(
                            [best_kf["qx"], best_kf["qy"], best_kf["qz"], best_kf["qw"]]
                        ).as_matrix()
                        @ R_dc_em
                    )
                    g_cam = R_dw.T @ np.asarray(g_world, dtype=float)
                dense = _run_unwarped_depth_for_calibration(
                    depth_service,
                    rgb_img,
                    sparse_tof,
                    K,
                    g_cam=g_cam,
                    z_max_ghost=z_max_ghost,
                    sparse_status=sparse_status,
                    rgb_path=None,
                )
                if dense is not None:
                    dense_planes = extract_camera_planes_from_dense_depth(dense, K)
                    if planes_are_observable(dense_planes) or (
                        not planes_are_observable(planes)
                        and planes_have_rotational_diversity(dense_planes)
                    ):
                        planes = dense_planes
                        plane_source = "dense_dwell"
            except Exception:
                pass

        dwell_trihedral = planes_are_observable(planes)
        if not dwell_trihedral and not planes_have_rotational_diversity(planes):
            mkf = _refine_multi_keyframe_extrinsics(
                T0=np.asarray(T0, dtype=np.float64),
                keyframes=keyframes,
                lidar_df=lidar_df,
                frame_index=frame_index,
                rays=rays,
                K=K,
                depth_service=depth_service,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                session_dir=session_dir,
                g_world=g_world,
                z_max_ghost=z_max_ghost,
                pose_df=pose_df,
                session_R_dc=session_R_dc,
            )
            if _mkf_is_geometrically_observable(mkf):
                result.update(mkf)
                result["rotational_subspace_only"] = bool(mkf.get("rotational_subspace_only", False))
                result["cond_M_rot"] = mkf.get("cond_M_rot")
                result["T_refined"] = result["T_lidar_camera"]
                _persist_accepted_extrinsics(
                    session_dir,
                    result,
                    flip_h,
                    flip_v,
                    rot_deg,
                    source_tag=str(result.get("plane_source") or "multi_keyframe_em"),
                )
                _clear_depth_cache_on_accept(depth_service)
                _write_em_json(session_dir, result)
                return result
            result["reason"] = "unobservable"
            result["T_refined"] = result["T_lidar_camera"]
            result["mkf_fallback"] = _format_mkf_fallback_diag(mkf, mkf_observable_accepted=False)
            _write_em_json(session_dir, result)
            return result

        result["planes"] = planes
        em_out = em_point_to_plane(X, ray_dirs, distances, planes, T0, K=K)

        inliers_list = list(em_out.get("inliers_per_plane") or [])
        n_total_dwell = max(len(distances), 1)
        dwell_inlier_ratio = min(1.0, float(sum(inliers_list)) / float(n_total_dwell))
        result["dwell_inlier_ratio"] = round(dwell_inlier_ratio, 4)

        em_accepted = bool(em_out.get("accepted", False))
        em_rot_subspace = bool(
            em_out.get(
                "rotational_subspace_only",
                bool(em_accepted and not dwell_trihedral),
            )
        )
        T_em_out = np.asarray(em_out.get("T", T_fallback), dtype=np.float64).copy()
        if em_accepted:
            if dwell_inlier_ratio < 0.35:
                em_accepted = False
                em_reason = "low_inlier_ratio"
                T_em_out = T_fallback.copy()
            else:
                em_reason = em_out.get("reason")
                t_prior_vec = np.asarray(T0, dtype=np.float64)[:3, 3]
                T_em_out[:3, 3] = clamp_extrinsics_translation_ball(
                    T_em_out[:3, 3],
                    t_prior_vec,
                    inlier_ratio=dwell_inlier_ratio,
                    max_radius_m=0.005,
                    min_inlier_ratio=0.35,
                )
        else:
            em_reason = em_out.get("reason")
            T_em_out = T_fallback.copy()

        result["accepted"] = em_accepted
        result["reason"] = em_reason
        result["plane_source"] = plane_source
        result["inliers_per_plane"] = inliers_list
        result["iterations"] = int(em_out.get("iterations", 0))
        result["cond_M"] = em_out.get("cond_M")
        result["cond_M_rot"] = em_out.get("cond_M_rot")
        result["rotational_subspace_only"] = em_rot_subspace
        result["residual_rms_T0"] = em_out.get("residual_rms_T0")
        result["residual_rms_Tstar"] = em_out.get("residual_rms")
        result["residual_rms"] = em_out.get("residual_rms")
        result["reprojection_error_px_T0"] = em_out.get("reprojection_error_px_T0")
        result["reprojection_error_px_Tstar"] = em_out.get("reprojection_error_px_Tstar")
        result["reprojection_residual_px"] = em_out.get("reprojection_residual_px")
        result["delta_t_m"] = (
            float(np.linalg.norm(T_em_out[:3, 3] - np.asarray(T0, dtype=np.float64)[:3, 3]))
            if em_accepted
            else em_out.get("delta_t_m")
        )
        result["delta_r_deg"] = em_out.get("delta_r_deg")
        result["T_lidar_camera"] = T_em_out
        result["T_refined"] = result["T_lidar_camera"]

        dwell_full_6dof = bool(result["accepted"] and dwell_trihedral and not em_rot_subspace)
        if not dwell_full_6dof:
            mkf = _refine_multi_keyframe_extrinsics(
                T0=np.asarray(T0, dtype=np.float64),
                keyframes=keyframes,
                lidar_df=lidar_df,
                frame_index=frame_index,
                rays=rays,
                K=K,
                depth_service=depth_service,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                session_dir=session_dir,
                g_world=g_world,
                z_max_ghost=z_max_ghost,
                pose_df=pose_df,
                session_R_dc=session_R_dc,
            )
            mkf_accepted = _mkf_is_geometrically_observable(mkf)
            mkf_full_6dof = bool(mkf_accepted and not mkf.get("rotational_subspace_only", False))
            if mkf_full_6dof or (mkf_accepted and not result["accepted"]):
                result.update(mkf)
                result["rotational_subspace_only"] = bool(mkf.get("rotational_subspace_only", False))
                result["cond_M_rot"] = mkf.get("cond_M_rot")
                result["T_refined"] = result["T_lidar_camera"]
            else:
                result["mkf_fallback"] = _format_mkf_fallback_diag(
                    mkf,
                    mkf_observable_accepted=mkf_accepted,
                    kept_dwell_rot=bool(mkf_accepted and result["accepted"]),
                )

        if result["accepted"]:
            src_tag = (
                "multi_keyframe_em"
                if result.get("plane_source") == "multi_keyframe_em"
                else "server_em_dwell"
            )
            _persist_accepted_extrinsics(
                session_dir,
                result,
                flip_h,
                flip_v,
                rot_deg,
                source_tag=src_tag,
            )
            _clear_depth_cache_on_accept(depth_service)
        elif session_dir and os.path.isdir(session_dir):
            stale_ref = os.path.join(session_dir, "refined_lidar_camera_extrinsics.json")
            if os.path.isfile(stale_ref):
                try:
                    os.remove(stale_ref)
                except OSError:
                    pass
            proc_p = os.path.join(session_dir, "processed_extrinsics.json")
            if os.path.isfile(proc_p):
                try:
                    with open(proc_p, "r", encoding="utf-8") as f:
                        p_doc = json.load(f)
                    if isinstance(p_doc, dict) and "T_lidar_camera_initial" in p_doc:
                        p_doc["T_lidar_camera"] = p_doc["T_lidar_camera_initial"]
                        if "extrinsics_calibrated_initial" in p_doc:
                            p_doc["extrinsics_calibrated"] = p_doc["extrinsics_calibrated_initial"]
                        with open(proc_p, "w", encoding="utf-8") as f:
                            json.dump(_json_sanitize(p_doc), f, indent=2)
                except Exception:
                    pass

    except Exception:
        result["reason"] = "exception"
        result["accepted"] = False
        result["T_lidar_camera"] = np.asarray(T_fallback, dtype=np.float64).copy()
        result["T_refined"] = result["T_lidar_camera"]

    try:
        _write_em_json(session_dir, result)
    except Exception:
        pass
    result["T_refined"] = result["T_lidar_camera"]
    return result


def refine_extrinsics_from_session(
    session_dir: str,
    *,
    depth_service: object | None = None,
    prefer_server_vio: bool = False,
    rot_deg: int | float | None = None,
) -> dict:
    """High-level entry point to refine and persist LiDAR-Camera extrinsics for a session directory."""
    lidar_pack = load_processed_lidar_for_tof(session_dir)
    T0 = lidar_pack.get("T_lidar_camera")
    flip_h = bool(lidar_pack.get("flip_h", False))
    flip_v = bool(lidar_pack.get("flip_v", False))
    if rot_deg is None:
        rot_deg = int(lidar_pack.get("camera_sensor_to_display_rotation_deg", 90))

    cam_csv = os.path.join(session_dir, "camera_matrix.csv")
    K = load_camera_intrinsics(cam_csv) if os.path.isfile(cam_csv) else np.eye(3, dtype=np.float64)

    pose_df = pd.DataFrame()
    pose_candidates = (
        ["processed_vio.csv", "processed_odometry.csv", "odometry.csv"]
        if prefer_server_vio
        else ["processed_odometry.csv", "processed_vio.csv", "odometry.csv"]
    )
    chosen_file = None
    for fname in pose_candidates:
        fpath = os.path.join(session_dir, fname)
        if os.path.isfile(fpath):
            try:
                df = pd.read_csv(fpath)
                if not df.empty:
                    if "timestamp" in df.columns and "device_timestamp_ns" not in df.columns:
                        ts_num = pd.to_numeric(df["timestamp"], errors="coerce").to_numpy(dtype=np.float64)
                        finite_ts = ts_num[np.isfinite(ts_num) & (ts_num > 0.0)]
                        scale_ts = 1e9 if (len(finite_ts) > 0 and float(np.median(finite_ts)) < 1e11) else 1.0
                        df["device_timestamp_ns"] = np.rint(ts_num * scale_ts).astype(np.int64)
                    pose_df = df
                    chosen_file = fname
                    break
            except Exception:
                continue

    if chosen_file == "processed_vio.csv":
        g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        pose_df.attrs["pose_source"] = "server_vio"
        pose_df.attrs["camera_frame_convention"] = "sensor_opencv"
    else:
        g_world = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        pose_df.attrs["pose_source"] = "arcore_odometry"
        pose_df.attrs["camera_frame_convention"] = "sensor_opencv"
        if not pose_df.empty and all(c in pose_df.columns for c in ("qx", "qy", "qz", "qw")):
            q_gl = normalize_quaternions_vectorized(
                pose_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
            )
            q_x_180 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            q_cv = (Rotation.from_quat(q_gl) * Rotation.from_quat(q_x_180)).as_quat()
            if rot_deg is not None and int(round(float(rot_deg))) % 360 != 0:
                R_dc = _display_to_camera_sensor_rotation(rot_deg)
                q_sensor = (Rotation.from_quat(q_cv) * Rotation.from_matrix(R_dc)).as_quat()
            else:
                q_sensor = q_cv
            q_norm = normalize_quaternions_vectorized(q_sensor)
            pose_df["qx"] = q_norm[:, 0]
            pose_df["qy"] = q_norm[:, 1]
            pose_df["qz"] = q_norm[:, 2]
            pose_df["qw"] = q_norm[:, 3]

    keyframes: list[dict] = []
    if not pose_df.empty:
        kf_source_df = pose_df
        if "frame" in pose_df.columns:
            fr_num = pd.to_numeric(pose_df["frame"], errors="coerce")
            nonneg = pose_df[fr_num >= 0]
            if not nonneg.empty:
                kf_source_df = nonneg
        step = max(1, len(kf_source_df) // 60)
        rgb_dir = os.path.join(session_dir, "rgb")
        for _, row in kf_source_df.iloc[::step].iterrows():
            item = row.to_dict()
            frm = item.get("frame")
            if frm is not None and np.isfinite(float(frm)) and float(frm) >= 0.0:
                fidx = int(round(float(frm)))
                for pat in (f"frame_{fidx:06d}.jpg", f"frame_{fidx}.jpg", f"{fidx:06d}.jpg"):
                    cand = os.path.join(rgb_dir, pat)
                    if os.path.isfile(cand):
                        item["_rgb_path"] = cand
                        break
            keyframes.append(item)

    return refine_lidar_camera_extrinsics_em(
        T0=T0,
        pose_df=pose_df,
        keyframes=keyframes,
        lidar_pack=lidar_pack,
        K=K,
        depth_service=depth_service,
        flip_h=flip_h,
        flip_v=flip_v,
        rot_deg=rot_deg,
        session_dir=session_dir,
        g_world=g_world,
    )


def _detect_mirror_specular_outliers(
    pred_depth_or_pts: np.ndarray,
    ref_tof_or_pts: np.ndarray,
    statuses: np.ndarray | None = None,
    *,
    ratio_thresh: float = 1.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect mirror/specular reflection outliers where neural depth/points see a virtual image
    at ~2x distance while dToF reports specular scatter (status in {9, 255} or invalid) or glass range.

    Returns (outlier_mask, confidence_weights) with shape matching the flattened input samples.
    """
    pred_arr = np.asarray(pred_depth_or_pts, dtype=np.float64)
    ref_arr = np.asarray(ref_tof_or_pts, dtype=np.float64)
    is_3d_points = (
        pred_arr.ndim == 2
        and pred_arr.shape[1] == 3
        and ref_arr.ndim == 2
        and ref_arr.shape[1] == 3
    )
    if is_3d_points:
        n = min(len(pred_arr), len(ref_arr))
        if n == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
        # Translation- and rotation-invariant per-point pairwise distance scale:
        # For each point i, compute its median distance to the other points in pred and ref.
        p_sub = pred_arr[:n]
        r_sub = ref_arr[:n]
        if n >= 4:
            diff_p = np.linalg.norm(p_sub[:, None, :] - p_sub[None, :, :], axis=-1)
            diff_r = np.linalg.norm(r_sub[:, None, :] - r_sub[None, :, :], axis=-1)
            d_pred = np.median(diff_p, axis=1)
            d_ref = np.median(diff_r, axis=1)
        else:
            d_pred = np.linalg.norm(p_sub - np.mean(p_sub, axis=0), axis=1)
            d_ref = np.linalg.norm(r_sub - np.mean(r_sub, axis=0), axis=1)
    else:
        d_pred = pred_arr.reshape(-1)
        d_ref = ref_arr.reshape(-1)
        n = min(len(d_pred), len(d_ref))
        d_pred = d_pred[:n]
        d_ref = d_ref[:n]

    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)

    weights = np.ones(n, dtype=np.float64)
    specular_status = np.zeros(n, dtype=bool)
    if statuses is not None:
        st = np.asarray(statuses).reshape(-1)[:n]
        specular_status = (st == 9) | (st == 255) | (st < 0)
        if np.any(st != 0):
            weights = np.where(
                st == 5,
                1.0,
                np.where(
                    st == 15,
                    0.60,
                    np.where(st == 9, 0.12, 0.0),
                ),
            )

    valid = np.isfinite(d_pred) & np.isfinite(d_ref) & (d_pred > 1e-3) & (d_ref > 1e-3)
    if not np.any(valid):
        return specular_status, weights

    trusted = valid & (weights >= 0.50)
    if np.count_nonzero(trusted) >= 3:
        med_scale = float(np.median(d_ref[trusted] / d_pred[trusted]))
    else:
        med_scale = float(np.median(d_ref[valid] / d_pred[valid]))
    med_scale = max(med_scale, 1e-6)

    scaled_pred = d_pred * med_scale
    depth_ratio = scaled_pred / np.maximum(d_ref, 0.05)

    # Virtual mirror reflection: neural depth predicts virtual object behind mirror (~1.45x..2.5x dToF)
    # or dToF reports specular scatter (status 9/255) with strong geometric disagreement.
    is_virtual_cavity = valid & (
        (depth_ratio >= ratio_thresh)
        | (specular_status & ((depth_ratio >= 1.22) | (depth_ratio <= 0.72)))
    )
    weights = np.where(
        is_virtual_cavity,
        np.where(specular_status | (depth_ratio >= 1.65), 0.0, 0.05),
        weights,
    )
    return is_virtual_cavity, weights


def _robust_sim3_umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
    statuses: np.ndarray | None = None,
    *,
    max_iters: int = 8,
    huber_delta: float = 0.08,
    scale_bounds: tuple[float, float] = (0.25, 4.0),
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Weighted Sim(3) Umeyama alignment with IRLS Huber reweighting and mirror/specular outlier rejection.

    Returns (s, R, t, final_weights) or None if degenerate.
    """
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.ndim != 2 or dst_arr.ndim != 2 or src_arr.shape[1] != 3 or dst_arr.shape[1] != 3:
        return None
    n = min(len(src_arr), len(dst_arr))
    if n < 3:
        return None
    src_arr = src_arr[:n]
    dst_arr = dst_arr[:n]
    if not (np.all(np.isfinite(src_arr)) and np.all(np.isfinite(dst_arr))):
        return None

    _, w_mirror = _detect_mirror_specular_outliers(src_arr, dst_arr, statuses=statuses)
    if weights is not None:
        w_init = np.asarray(weights, dtype=np.float64).reshape(-1)[:n]
        w = np.clip(w_init, 0.0, 1e6) * w_mirror
    else:
        w = w_mirror.copy()

    if np.count_nonzero(w > 1e-3) < 3:
        w = np.ones(n, dtype=np.float64)

    s_cur = 1.0
    R_cur = np.eye(3, dtype=np.float64)
    t_cur = np.zeros(3, dtype=np.float64)

    for _ in range(max(1, int(max_iters))):
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return None
        w_norm = w / w_sum
        mu_src = np.sum(w_norm[:, None] * src_arr, axis=0)
        mu_dst = np.sum(w_norm[:, None] * dst_arr, axis=0)
        src_c = src_arr - mu_src
        dst_c = dst_arr - mu_dst
        var_src = float(np.sum(w_norm * np.sum(src_c ** 2, axis=1)))
        if var_src < 1e-18:
            return None
        cov = (dst_c * w_norm[:, None]).T @ src_c
        U, sing, Vt = np.linalg.svd(cov)
        D = np.eye(3, dtype=np.float64)
        if float(np.linalg.det(U) * np.linalg.det(Vt)) < 0.0:
            D[2, 2] = -1.0
        R_cur = U @ D @ Vt
        s_raw = float(np.trace(np.diag(sing) @ D) / var_src)
        s_cur = float(np.clip(s_raw, scale_bounds[0], scale_bounds[1]))
        t_cur = mu_dst - s_cur * (R_cur @ mu_src)

        aligned = (s_cur * (src_arr @ R_cur.T)) + t_cur
        res = np.linalg.norm(dst_arr - aligned, axis=1)
        med_r = float(np.median(res))
        mad_r = max(float(np.median(np.abs(res - med_r))) * 1.4826, huber_delta)
        w_huber = np.where(res <= mad_r, 1.0, mad_r / np.maximum(res, 1e-9))
        # Strongly suppress virtual mirror outliers (> 2.5x robust scale)
        w_huber = np.where(res > 2.8 * mad_r, 0.02 * w_huber, w_huber)
        w_next = w_mirror * w_huber
        if weights is not None:
            w_next = w_next * np.clip(np.asarray(weights, dtype=np.float64).reshape(-1)[:n], 0.0, 1e6)
        if np.count_nonzero(w_next > 1e-3) < 3:
            break
        w = w_next

    return s_cur, R_cur, t_cur, w


def _irls_huber_1d_gauge(vals: np.ndarray, init_val: float, delta: float = 0.02, n_iter: int = 6) -> float:
    if len(vals) == 0:
        return float(init_val)
    loc = float(init_val)
    for _ in range(n_iter):
        abs_r = np.abs(vals - loc)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            break
        loc = float(np.sum(w * vals) / w_sum)
    return loc


def compute_single_frame_tof_plumbness(
    cam_rel_pts_grav_per_frame: list[np.ndarray],
) -> dict[str, float | int | bool | None]:
    """Estimate translation-invariant wall plumbness tilt from single-frame status=5 patches.

    Each element of ``cam_rel_pts_grav_per_frame`` must be an ``(N, 3)`` array in the
    camera-origin-centered gravity-aligned frame (``p_hit_grav - p_cam_grav``), making the
    single-frame plane fit algebraically invariant to VIO world translation ``p_wc``.
    """
    tilts: list[float] = []
    for raw_pts in cam_rel_pts_grav_per_frame:
        pts_arr = np.asarray(raw_pts, dtype=np.float64)
        if pts_arr.ndim != 2 or pts_arr.shape[1] < 3:
            continue
        pts = pts_arr[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 36:
            continue

        mu0 = np.mean(pts, axis=0)
        _, s_vals0, vt0 = np.linalg.svd(pts - mu0, full_matrices=False)
        if len(s_vals0) < 2 or float(s_vals0[1]) <= 1e-3:
            continue

        n0 = vt0[-1].copy()
        proj0 = pts @ n0
        res0 = proj0 - float(np.median(proj0))
        mad0 = 1.4826 * float(np.median(np.abs(res0)))
        inl_thr = max(0.025, min(0.060, 3.0 * mad0))
        pts_in = pts[np.abs(res0) <= inl_thr]
        if len(pts_in) < 36:
            continue

        mu = np.mean(pts_in, axis=0)
        _, s_vals, vt = np.linalg.svd(pts_in - mu, full_matrices=False)
        if len(s_vals) < 2 or float(s_vals[1]) <= 1e-3:
            continue

        n = vt[-1].copy()
        if float(np.dot(mu, n)) < 0.0:
            n = -n
        perp_dist = float(np.dot(mu, n))
        if not (0.35 <= perp_dist <= 3.80):
            continue

        rms = float(np.sqrt(np.mean(((pts_in - mu) @ n) ** 2)))
        if rms > max(0.015, 0.009 * perp_dist):
            continue
        if abs(float(n[2])) > 0.25:
            continue

        tilt_deg = float(np.degrees(np.arctan2(-float(n[2]), float(np.hypot(n[0], n[1])))))
        tilts.append(tilt_deg)

    if len(tilts) < 3:
        return {
            "valid": False,
            "wall_frame_count": int(len(tilts)),
            "median_outward_tilt_deg": None,
            "iqr_outward_tilt_deg": None,
        }

    arr = np.asarray(tilts, dtype=np.float64)
    med = float(np.median(arr))
    iqr = float(np.percentile(arr, 75.0) - np.percentile(arr, 25.0))
    return {
        "valid": True,
        "wall_frame_count": int(len(tilts)),
        "median_outward_tilt_deg": round(med, 4),
        "iqr_outward_tilt_deg": round(iqr, 4),
    }


def compute_gravity_aligned_dtof_gauge(
    session_dir: str | None,
    gravity: np.ndarray | None = None,
    level_frame: dict | None = None,
) -> dict:
    """Compute direct physical vertical clearance H and horizontal axial wall spans from
    gravity-aligned VL53L8CX dToF status == 5 rays.
    """
    out = {
        "valid": False,
        "height_m": None,
        "z_floor_m": None,
        "z_ceiling_m": None,
        "floor_hit_count": 0,
        "ceiling_hit_count": 0,
        "axial_bounds": {},
        "axial_spans": {},
        "single_frame_plumbness": {
            "valid": False,
            "wall_frame_count": 0,
            "median_outward_tilt_deg": None,
            "iqr_outward_tilt_deg": None,
        },
    }
    if not session_dir or not os.path.isdir(session_dir):
        return out

    proc_lidar_path = os.path.join(session_dir, "processed_lidar.csv")
    raw_lidar_path = os.path.join(session_dir, "lidar.csv")
    lidar_path = proc_lidar_path if os.path.isfile(proc_lidar_path) else raw_lidar_path
    if not os.path.isfile(lidar_path):
        return out

    vio_path = os.path.join(session_dir, "processed_vio.csv")
    use_vio = os.path.isfile(vio_path)
    if not use_vio:
        vio_path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(vio_path):
        return out

    try:
        tof_pack = load_processed_lidar_for_tof(session_dir)
    except Exception:
        tof_pack = {}

    try:
        from app.services.plane_segmentation import align_rotation, is_usable_gravity

        lidar_df = (
            tof_pack.get("df")
            if isinstance(tof_pack, dict) and tof_pack.get("df") is not None
            else pd.read_csv(lidar_path)
        )
        vio_df = pd.read_csv(vio_path)
        if lidar_df.empty or vio_df.empty:
            return out

        raw_df = None
        if (
            "distance_0" not in lidar_df.columns
            and "d0" not in lidar_df.columns
            and os.path.isfile(raw_lidar_path)
            and lidar_path != raw_lidar_path
        ):
            try:
                cand_raw = pd.read_csv(raw_lidar_path)
                if len(cand_raw) == len(lidar_df):
                    raw_df = cand_raw
            except Exception:
                raw_df = None

        ext_data = None
        ext_grav = None
        for ename in (
            "refined_lidar_camera_extrinsics.json",
            "processed_extrinsics.json",
            "lidar_camera_extrinsics.json",
        ):
            ep = os.path.join(session_dir, ename)
            if os.path.isfile(ep):
                with open(ep, encoding="utf-8") as f:
                    cand_ext = json.load(f)
                if ext_grav is None and "gravity_vector" in cand_ext:
                    ext_grav = cand_ext["gravity_vector"]
                if ext_data is None and ("T_lidar_camera" in cand_ext or "lidar_to_camera" in cand_ext):
                    ext_data = cand_ext

        flip_h = bool(tof_pack.get("flip_h", False)) if isinstance(tof_pack, dict) else False
        flip_v = bool(tof_pack.get("flip_v", False)) if isinstance(tof_pack, dict) else False

        if (
            isinstance(tof_pack, dict)
            and tof_pack.get("T_lidar_camera") is not None
            and tof_pack.get("rays") is not None
        ):
            T_lc = np.asarray(tof_pack["T_lidar_camera"], dtype=float)
            R_cl = T_lc[:3, :3]
            t_cl = T_lc[:3, 3]
            rays = np.asarray(tof_pack["rays"], dtype=float)
        else:
            if ext_data is None:
                return out
            if "T_lidar_camera" in ext_data:
                T_lc = np.asarray(ext_data["T_lidar_camera"], dtype=float)
                R_cl = T_lc[:3, :3]
                t_cl = T_lc[:3, 3]
            elif "lidar_to_camera" in ext_data:
                R_cl = np.array(ext_data["lidar_to_camera"]["rotation_row_major_3x3"], dtype=float).reshape(3, 3)
                t_cl = np.array(ext_data["lidar_to_camera"]["translation_meters"], dtype=float)
                if ext_data.get("source") == "bootstrap" and R_cl[0, 0] < -0.5 and R_cl[1, 1] < -0.5:
                    R_cl = np.eye(3, dtype=float)
            else:
                return out

            ray_path = os.path.join(session_dir, "processed_lidar_intrinsics.json")
            if os.path.isfile(ray_path):
                with open(ray_path, encoding="utf-8") as f:
                    ray_data = json.load(f)
                    rays = np.asarray(ray_data.get("rays", []), dtype=float)
            elif "tof_rays_lidar" in ext_data:
                rays = np.zeros((64, 3))
                for r in ext_data["tof_rays_lidar"]:
                    rays[int(r["zone"])] = [float(r["x"]), float(r["y"]), float(r["z"])]
            else:
                from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays

                rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)

        if rays is None or rays.shape != (64, 3):
            from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays

            rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)

        rot_deg = int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90)) if isinstance(tof_pack, dict) else 90
        manifest_path = os.path.join(session_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    m_rot = json.load(f).get("display_rotation_degrees")
                if m_rot is not None:
                    rot_deg = int(m_rot)
            except Exception:
                rot_deg = 90

        grav = None
        if gravity is not None and is_usable_gravity(gravity):
            grav = np.asarray(gravity, dtype=float).reshape(3)
        elif ext_grav is not None:
            grav = np.asarray(ext_grav, dtype=float).reshape(3)
        elif ext_data is not None and "gravity_vector" in ext_data:
            grav = np.asarray(ext_data["gravity_vector"], dtype=float).reshape(3)
        if grav is None:
            grav = np.array([0.0, 0.0, -9.80665], dtype=float)

        r_align = align_rotation(grav / np.linalg.norm(grav))
        R_level = np.eye(3, dtype=float)
        t_level = np.zeros(3, dtype=float)
        if isinstance(level_frame, dict):
            if "rotation_3x3" in level_frame:
                R_level = np.asarray(level_frame["rotation_3x3"], dtype=float).reshape(3, 3)
            if "translation" in level_frame:
                t_level = np.asarray(level_frame["translation"], dtype=float).reshape(3)

        if use_vio:
            vio_ts = vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            if "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            elif "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64)
            else:
                return out
        else:
            vio_ts = vio_df["timestamp"].to_numpy(dtype=np.float64)
            if len(vio_ts) and float(np.nanmedian(np.abs(vio_ts))) > 1e11:
                vio_ts = vio_ts / 1e9
            if "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64) / 1e9
            elif "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64) / 1e9
            else:
                return out

        src_df = raw_df if raw_df is not None else lidar_df
        if "distance_0" in src_df.columns:
            d_cols = [f"distance_{i}" for i in range(64)]
            s_cols = [f"status_{i}" for i in range(64)]
            scale_d = 1.0
        else:
            d_cols = [f"d{i}" for i in range(64)]
            s_cols = [f"s{i}" for i in range(64)]
            scale_d = 0.001

        d_arr = src_df[d_cols].to_numpy(dtype=float) * scale_d
        s_arr = src_df[s_cols].to_numpy(dtype=int)
        vio_pos = vio_df[["x", "y", "z"]].to_numpy(dtype=float)
        vio_quat = vio_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)
        R_wc_all = Rotation.from_quat(vio_quat).as_matrix()
        img_w, img_h = probe_session_image_size(session_dir=session_dir, default_size=(640, 480))
        pose_src = "server_vio" if use_vio else None
        session_R_dc = resolve_sensor_to_vio_rotation(
            rot_deg, img_w, img_h, R_wc_all, grav, pose_source=pose_src
        )

        floor_s5: list[np.ndarray] = []
        ceil_s5: list[np.ndarray] = []
        floor_all: list[np.ndarray] = []
        ceil_all: list[np.ndarray] = []
        plumb_frames: list[np.ndarray] = []
        ax_hits: dict[str, list[np.ndarray]] = {"x_lo": [], "x_hi": [], "y_lo": [], "y_hi": []}

        rays_pinhole = rays / np.maximum(np.abs(rays[:, 2:3]), 1e-6)
        rays_unit = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
        step = max(1, len(lidar_df) // 1500)
        for i in range(0, len(lidar_df), step):
            t = lidar_ts[i]
            if t < vio_ts[0] or t > vio_ts[-1]:
                continue
            idx = int(np.searchsorted(vio_ts, t))
            if idx >= len(vio_ts):
                idx = len(vio_ts) - 1
            p_wc = vio_pos[idx]
            R_wc = R_wc_all[idx] @ session_R_dc
            d = remap_lidar_zones_to_camera_frame(d_arr[i], rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)
            s = remap_lidar_zones_to_camera_frame(s_arr[i], rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)

            valid = np.isin(s, [5, 9]) & (d > 0.15) & (d < 8.0)
            if not np.any(valid):
                continue

            pts_lidar = rays_pinhole[valid] * d[valid, None]
            pts_cam = (R_cl @ pts_lidar.T).T + t_cl
            pts_world = (R_wc @ pts_cam.T).T + p_wc
            pts_grav = (r_align @ pts_world.T).T
            cam_grav = r_align @ p_wc
            rel_grav = pts_grav - cam_grav

            ray_cam = (R_cl @ rays_unit[valid].T).T
            ray_world = (R_wc @ ray_cam.T).T
            ray_grav = (r_align @ ray_world.T).T
            st_valid = s[valid]
            is_s5 = st_valid == 5

            is_s5_wall_range = is_s5 & (d[valid] >= 0.35) & (d[valid] <= 4.00)
            if int(np.count_nonzero(is_s5_wall_range)) >= 36:
                plumb_frames.append(rel_grav[is_s5_wall_range])

            down_strict = is_s5 & (ray_grav[:, 2] <= -0.70) & (rel_grav[:, 2] <= -0.35)
            up_strict = is_s5 & (ray_grav[:, 2] >= 0.70) & (rel_grav[:, 2] >= 0.25)
            if np.any(down_strict):
                floor_s5.append(pts_grav[down_strict, 2])
            if np.any(up_strict):
                ceil_s5.append(pts_grav[up_strict, 2])

            down_fallback = (ray_grav[:, 2] <= -0.70) & (rel_grav[:, 2] <= -0.35)
            up_fallback = (ray_grav[:, 2] >= 0.65) & (rel_grav[:, 2] >= 0.25)
            if np.any(down_fallback):
                floor_all.append(pts_grav[down_fallback, 2])
            if np.any(up_fallback):
                ceil_all.append(pts_grav[up_fallback, 2])

            # Horizontal axial gauge from near-level views (|opt_z| <= 0.40) using status == 5 rays
            R_lvl = R_level @ r_align @ R_wc
            if abs(float(R_lvl[2, 2])) <= 0.40 and np.any(is_s5):
                pts_lvl = (R_level @ pts_grav[is_s5].T).T + t_level
                ray_lvl = (R_level @ ray_grav[is_s5].T).T
                if np.any(ray_lvl[:, 0] <= -0.80):
                    ax_hits["x_lo"].append(pts_lvl[ray_lvl[:, 0] <= -0.80, 0])
                if np.any(ray_lvl[:, 0] >= 0.80):
                    ax_hits["x_hi"].append(pts_lvl[ray_lvl[:, 0] >= 0.80, 0])
                if np.any(ray_lvl[:, 1] <= -0.80):
                    ax_hits["y_lo"].append(pts_lvl[ray_lvl[:, 1] <= -0.80, 1])
                if np.any(ray_lvl[:, 1] >= 0.80):
                    ax_hits["y_hi"].append(pts_lvl[ray_lvl[:, 1] >= 0.80, 1])

        f_s5 = np.concatenate(floor_s5) if floor_s5 else np.zeros(0, dtype=float)
        c_s5 = np.concatenate(ceil_s5) if ceil_s5 else np.zeros(0, dtype=float)
        f_fb = np.concatenate(floor_all) if floor_all else np.zeros(0, dtype=float)
        c_fb = np.concatenate(ceil_all) if ceil_all else np.zeros(0, dtype=float)

        if len(f_s5) >= 30 and len(c_s5) >= 30:
            z_fl_init = float(np.percentile(f_s5, 15.0))
            fl_win = f_s5[np.abs(f_s5 - z_fl_init) <= 0.08]
            z_fl = _irls_huber_1d_gauge(fl_win, z_fl_init, delta=0.02) if len(fl_win) >= 10 else z_fl_init

            z_c_init = float(np.percentile(c_s5, 85.0))
            c_win = c_s5[np.abs(c_s5 - z_c_init) <= 0.08]
            z_c = _irls_huber_1d_gauge(c_win, z_c_init, delta=0.02) if len(c_win) >= 10 else z_c_init
            out["floor_hit_count"] = int(len(f_s5))
            out["ceiling_hit_count"] = int(len(c_s5))
        elif len(f_fb) >= 50 and len(c_fb) >= 50:
            z_fl_init = float(np.percentile(f_fb, 15.0))
            fl_win = f_fb[np.abs(f_fb - z_fl_init) <= 0.08]
            z_fl = _irls_huber_1d_gauge(fl_win, z_fl_init, delta=0.02) if len(fl_win) >= 10 else z_fl_init

            z_c_init = float(np.percentile(c_fb, 85.0))
            c_win = c_fb[np.abs(c_fb - z_c_init) <= 0.08]
            z_c = _irls_huber_1d_gauge(c_win, z_c_init, delta=0.02) if len(c_win) >= 10 else z_c_init
            out["floor_hit_count"] = int(len(f_fb))
            out["ceiling_hit_count"] = int(len(c_fb))
        else:
            z_fl, z_c = None, None

        if z_fl is not None and z_c is not None:
            h_val = float(z_c - z_fl)
            if 1.80 < h_val <= 6.0:
                out["valid"] = True
                out["height_m"] = float(round(h_val, 4))
                out["z_floor_m"] = float(round(z_fl, 4))
                out["z_ceiling_m"] = float(round(z_c, 4))

        for ax_name, lo_key, hi_key in (("x", "x_lo", "x_hi"), ("y", "y_lo", "y_hi")):
            lo_arr = np.concatenate(ax_hits[lo_key]) if ax_hits[lo_key] else np.zeros(0, dtype=float)
            hi_arr = np.concatenate(ax_hits[hi_key]) if ax_hits[hi_key] else np.zeros(0, dtype=float)
            if len(lo_arr) >= 20 and len(hi_arr) >= 20:
                v_lo_init = float(np.percentile(lo_arr, 15.0))
                w_lo = lo_arr[np.abs(lo_arr - v_lo_init) <= 0.08]
                v_lo = _irls_huber_1d_gauge(w_lo, v_lo_init, delta=0.02) if len(w_lo) >= 8 else v_lo_init

                v_hi_init = float(np.percentile(hi_arr, 85.0))
                w_hi = hi_arr[np.abs(hi_arr - v_hi_init) <= 0.08]
                v_hi = _irls_huber_1d_gauge(w_hi, v_hi_init, delta=0.02) if len(w_hi) >= 8 else v_hi_init
                if v_hi > v_lo + 0.50:
                    out["axial_bounds"][ax_name] = (float(round(v_lo, 4)), float(round(v_hi, 4)))
                    out["axial_spans"][ax_name] = float(round(v_hi - v_lo, 4))

        out["single_frame_plumbness"] = compute_single_frame_tof_plumbness(plumb_frames)
        return out
    except Exception as exc:
        logger.warning("Failed to compute gravity-aligned dToF gauge: %s", exc)
        return out




