"""Server-side Multi-Sensor VIO Facade & Event-Driven Time Synchronizer (Task 11).

Wires all 10 VIO core components:
1. math_utils
2. state
3. imu_preintegration
4. eskf
5. visual_frontend
6. spad_depth_fusion
7. triangulation
8. lidar_constraints
9. hub_imu_fusion
10. rts_smoother
11. loop_closure
12. pose_graph_optimizer
"""

from __future__ import annotations
import collections
import copy
import gc
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

def _cv_threads_from_env() -> int:
    """cv2.setNumThreads value from VIO_CV_THREADS (default os.cpu_count(); bad values fall back)."""
    raw = os.environ.get("VIO_CV_THREADS", "").strip()
    default = os.cpu_count() or 2
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


try:
    import cv2
    cv2.setNumThreads(_cv_threads_from_env())
except ImportError:
    cv2 = None

# Wire all 10 VIO core components
from app.services.vio_core import numba_accelerated as _nba
from app.services.vio_core.math_utils import rot_to_quat, quat_to_rot, so3_exp, so3_log, skew_symmetric, umeyama_alignment
from app.services.vio_core.state import NominalState, StateIndex
from app.services.vio_core.imu_preintegration import ImuPreintegration
from app.services.vio_core.eskf import SRESKF
from app.services.vio_core.visual_frontend import VisualFrontend
from app.services.vio_core.spad_depth_fusion import associate_spad_depth, compute_vl53l8cx_rays
from app.services.vio_core.triangulation import point_3d_to_inverse_depth, compute_parallax_angle
from app.services.vio_core.lidar_constraints import (
    build_spad_lidar_constraint,
    build_spad_scale_prior_constraint,
)
from app.services.vio_core.hub_imu_fusion import build_hub_imu_constraint
from app.services.vio_core.rts_smoother import ManifoldRtsSmoother, _copy_state, resolve_rts_device, compute_process_noise_q
from app.services.calibration import (
    remap_lidar_zones_to_camera_frame,
    load_T_bc,
    load_camera_intrinsics,
    load_session_extrinsics,
    extract_lidar_display_metadata,
    chain_wahba_to_lidar_camera_extrinsics,
)
from app.services.alignment import estimate_R_phone_hub
from app.services.vio_core.visual_update import (
    LandmarkTrackMap,
    STATUS_CANDIDATE,
    STATUS_ACTIVE,
    ORIGIN_SPAD,
    camera_pose_from_body,
    relative_camera_rotation,
    build_visual_measurement,
)
from app.services.vio_core.loop_closure import LoopDetector
from app.services.vio_core.pose_graph_optimizer import PoseGraphOptimizer, apply_pgo_se3_interpolation
from app.services.vio_core.frontend_pipeline import FrontendFrame, FrontendPipeline, FrontendTimeout, decode_gray

PUBLISH_WALL_S = float(os.environ.get("VIO_WALL_CLOCK_BUDGET_S", "450.0"))

logger = logging.getLogger(__name__)


def apply_handheld_lever_arm_compensation(
    R_seq: np.ndarray,
    t_seq: np.ndarray,
    l_arm_cam: Optional[np.ndarray] = None,
    drift_xy_scale: float = 0.12,
    drift_z_scale: float = 0.08,
) -> np.ndarray:
    """Compensate camera optical center displacement for handheld wrist/body lever arm
    during stationary 360-degree pitch/yaw sweeps when ARCore odometry is runaway."""
    t_arr = np.asarray(t_seq, dtype=np.float64).copy()
    if len(t_arr) == 0:
        return t_arr
    t_damped = t_arr.copy()
    t_damped[:, :2] = t_arr[0, :2] + float(drift_xy_scale) * (t_arr[:, :2] - t_arr[0, :2])
    t_damped[:, 2] = t_arr[0, 2] + float(drift_z_scale) * (t_arr[:, 2] - t_arr[0, 2])
    R_arr = np.asarray(R_seq, dtype=np.float64)
    if R_arr.ndim != 3 or len(R_arr) != len(t_arr) or len(t_arr) < 2:
        return t_damped
    # In sensor_opencv camera frame (+X down along grip, +Y right, +Z forward along optical axis),
    # the camera/LiDAR optical center sits ~8cm above the wrist pivot (-X) and ~10cm forward (+Z).
    lever = (
        np.asarray(l_arm_cam, dtype=np.float64).reshape(3)
        if l_arm_cam is not None
        else np.array([-0.08, 0.0, 0.10], dtype=np.float64)
    )
    disp = np.einsum("nij,j->ni", R_arr - R_arr[0], lever)
    if len(disp) >= 5:
        k = 5
        pad = k // 2
        disp_pad = np.pad(disp, ((pad, pad), (0, 0)), mode="edge")
        kernel = np.ones(k, dtype=np.float64) / float(k)
        for ax in range(3):
            disp[:, ax] = np.convolve(disp_pad[:, ax], kernel, mode="valid")
    return t_damped + disp


class SensorType(Enum):
    PHONE_IMU = "phone_imu"
    HUB_IMU = "hub_imu"
    CAMERA_FRAME = "camera_frame"
    SPAD_LIDAR = "spad_lidar"


@dataclass(slots=True)
class SensorEvent:
    timestamp: float  # In seconds
    sensor_type: SensorType
    data: Dict[str, Any]

    def __lt__(self, other: "SensorEvent") -> bool:
        s_ok = np.isfinite(self.timestamp)
        o_ok = np.isfinite(other.timestamp)
        if not s_ok and not o_ok:
            return False
        if not s_ok:
            return False
        if not o_ok:
            return True
        if self.timestamp != other.timestamp:
            return self.timestamp < other.timestamp
        # Priority fallback for tie-breaking: PHONE_IMU -> HUB_IMU -> SPAD_LIDAR -> CAMERA_FRAME
        order = {
            SensorType.PHONE_IMU: 0,
            SensorType.HUB_IMU: 1,
            SensorType.SPAD_LIDAR: 2,
            SensorType.CAMERA_FRAME: 3,
        }
        return order[self.sensor_type] < order[other.sensor_type]


class EventDrivenTimeSynchronizer:
    """Enqueues multi-sensor events: Phone IMU (>= 200 Hz), Hub IMU (50-100 Hz), Camera frames (30 fps), SPAD LiDAR (8x8).
    Sorts events chronologically by timestamp and triggers callbacks in exact timestamp order.
    """

    def __init__(self) -> None:
        self._events: List[SensorEvent] = []

    def enqueue_phone_imu(self, timestamp: float, accel: np.ndarray, gyro: np.ndarray) -> None:
        ts_sec = float(timestamp / 1e9 if timestamp > 1e6 else timestamp)
        self._events.append(SensorEvent(
            timestamp=ts_sec,
            sensor_type=SensorType.PHONE_IMU,
            data={"accel": np.asarray(accel, dtype=np.float64), "gyro": np.asarray(gyro, dtype=np.float64)}
        ))

    def enqueue_hub_imu(self, timestamp: float, accel: np.ndarray, gyro: np.ndarray) -> None:
        ts_sec = float(timestamp / 1e9 if timestamp > 1e6 else timestamp)
        self._events.append(SensorEvent(
            timestamp=ts_sec,
            sensor_type=SensorType.HUB_IMU,
            data={"accel": np.asarray(accel, dtype=np.float64), "gyro": np.asarray(gyro, dtype=np.float64)}
        ))

    def enqueue_camera_frame(self, timestamp: float, frame_id: int, image: Optional[np.ndarray] = None, image_path: Optional[str] = None) -> None:
        ts_sec = float(timestamp / 1e9 if timestamp > 1e6 else timestamp)
        dev_ts_ns = int(round(timestamp)) if timestamp > 1e6 else int(round(timestamp * 1e9))
        self._events.append(SensorEvent(
            timestamp=ts_sec,
            sensor_type=SensorType.CAMERA_FRAME,
            data={"frame_id": frame_id, "image": image, "image_path": image_path, "device_timestamp_ns": dev_ts_ns}
        ))

    def enqueue_spad_lidar(self, timestamp: float, depth_map: np.ndarray, status_mask: Optional[np.ndarray] = None) -> None:
        ts_sec = float(timestamp / 1e9 if timestamp > 1e6 else timestamp)
        clean_depth = np.asarray(depth_map, dtype=np.float64).copy()
        if status_mask is not None:
            sm = np.asarray(status_mask)
            if sm.shape == clean_depth.shape:
                if np.issubdtype(sm.dtype, np.bool_):
                    valid_mask = sm
                else:
                    valid_mask = (sm == 5) | (sm == 9)
                clean_depth[~valid_mask] = np.nan
        self._events.append(SensorEvent(
            timestamp=ts_sec,
            sensor_type=SensorType.SPAD_LIDAR,
            data={"depth_map": clean_depth, "status_mask": status_mask}
        ))

    def add_phone_imu_df(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        ts_col = "device_timestamp_ns" if "device_timestamp_ns" in df.columns else ("timestamp_nanos" if "timestamp_nanos" in df.columns else "timestamp")
        ax_col = "ax" if "ax" in df.columns else "acc_x"
        ay_col = "ay" if "ay" in df.columns else "acc_y"
        az_col = "az" if "az" in df.columns else "acc_z"
        gx_col = "gx" if "gx" in df.columns else "gyro_x"
        gy_col = "gy" if "gy" in df.columns else "gyro_y"
        gz_col = "gz" if "gz" in df.columns else "gyro_z"

        ts_vals = df[ts_col].to_numpy(dtype=np.float64)
        acc_vals = df[[ax_col, ay_col, az_col]].to_numpy(dtype=np.float64)
        gyr_vals = df[[gx_col, gy_col, gz_col]].to_numpy(dtype=np.float64)

        for i in range(len(ts_vals)):
            if not np.isfinite(ts_vals[i]):
                continue
            self.enqueue_phone_imu(ts_vals[i], acc_vals[i], gyr_vals[i])

    def add_hub_imu_df(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        ts_candidates = [
            "device_timestamp_ns",
            "timestamp_nanos",
            "mobile_receive_timestamp_nanos",
            "timestamp",
            "imu_mcu_timestamp_ns",
        ]
        ts_col = next((c for c in ts_candidates if c in df.columns), None)
        if ts_col is None:
            return
        ax_col = "ax" if "ax" in df.columns else "acc_x"
        ay_col = "ay" if "ay" in df.columns else "acc_y"
        az_col = "az" if "az" in df.columns else "acc_z"
        gx_col = "gx" if "gx" in df.columns else "gyro_x"
        gy_col = "gy" if "gy" in df.columns else "gyro_y"
        gz_col = "gz" if "gz" in df.columns else "gyro_z"

        ts_vals = df[ts_col].to_numpy(dtype=np.float64)
        acc_vals = df[[ax_col, ay_col, az_col]].to_numpy(dtype=np.float64)
        gyr_vals = df[[gx_col, gy_col, gz_col]].to_numpy(dtype=np.float64)

        for i in range(len(ts_vals)):
            if not np.isfinite(ts_vals[i]):
                continue
            self.enqueue_hub_imu(ts_vals[i], acc_vals[i], gyr_vals[i])

    def add_spad_lidar_df(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        ts_col = None
        for candidate in ["device_timestamp_ns", "timestamp_nanos", "lidar_android_timestamp_nanos", "mobile_receive_timestamp_nanos", "timestamp"]:
            if candidate in df.columns:
                ts_col = candidate
                break
        if ts_col is None:
            return
        grid_col = "depth_grid" if "depth_grid" in df.columns else ("spad_depth" if "spad_depth" in df.columns else None)
        has_dist_0 = "distance_0" in df.columns or "d0" in df.columns
        has_status_0 = "status_0" in df.columns or "s0" in df.columns

        ts_series = df[ts_col]
        if ts_series.isna().any() and "mobile_receive_timestamp_nanos" in df.columns:
            ts_series = ts_series.fillna(df["mobile_receive_timestamp_nanos"])
        ts_vals = ts_series.to_numpy(dtype=np.float64)
        n = len(ts_vals)

        if grid_col is not None:
            grids = df[grid_col].tolist()
        elif has_dist_0:
            prefix = "distance_" if "distance_0" in df.columns else "d"
            dist_cols = [f"{prefix}{i}" for i in range(64)]
            raw_depth = df[dist_cols].to_numpy(dtype=np.float64)
            if np.nanmedian(raw_depth) > 20.0 or np.nanmax(raw_depth) > 50.0:
                raw_depth = raw_depth / 1000.0
            grids = raw_depth.reshape(-1, 8, 8)
        else:
            return

        statuses = None
        if has_status_0:
            s_prefix = "status_" if "status_0" in df.columns else "s"
            status_cols = [f"{s_prefix}{i}" for i in range(64)]
            statuses = df[status_cols].to_numpy(dtype=np.float64).reshape(-1, 8, 8)
        elif "status_mask" in df.columns:
            statuses = df["status_mask"].tolist()
        elif "status_grid" in df.columns:
            statuses = df["status_grid"].tolist()

        for i in range(n):
            if not np.isfinite(ts_vals[i]):
                continue
            grid = grids[i]
            if isinstance(grid, (list, np.ndarray)):
                grid = np.asarray(grid, dtype=np.float64)
                if grid.shape == (64,):
                    grid = grid.reshape(8, 8)

            status = statuses[i] if statuses is not None else None
            if status is not None and isinstance(status, (list, np.ndarray)):
                status = np.asarray(status, dtype=np.float64)
                if status.shape == (64,):
                    status = status.reshape(8, 8)

            self.enqueue_spad_lidar(ts_vals[i], grid, status_mask=status)

    def get_sorted_events(self) -> List[SensorEvent]:
        return sorted(self._events)

    def process_events(self, callbacks: Dict[SensorType, Callable[[SensorEvent], None]]) -> None:
        sorted_events = self.get_sorted_events()
        for evt in sorted_events:
            cb = callbacks.get(evt.sensor_type)
            if cb is not None:
                cb(evt)


def _nearest_odo_idx(odo_times: np.ndarray, t: float) -> int:
    """Return index of element in sorted 1D array `odo_times` closest to `t`."""
    n = len(odo_times)
    if n <= 1:
        return 0
    idx = int(np.searchsorted(odo_times, t))
    if idx <= 0:
        return 0
    if idx >= n:
        return n - 1
    if abs(odo_times[idx] - t) < abs(t - odo_times[idx - 1]):
        return idx
    return idx - 1


def compute_body_coupled_odo_velocity(
    dp_odo: np.ndarray,
    dt_o: float,
    R_odo_prev: Optional[np.ndarray],
    R_vio_curr: np.ndarray,
    R_bc: np.ndarray,
    R_base: Optional[np.ndarray] = None,
    R_vio_odo_fallback: Optional[np.ndarray] = None,
    g_vio: np.ndarray = np.array([0.0, 0.0, -9.81], dtype=np.float64),
    *,
    gyro_omega: Optional[np.ndarray] = None,
    r_wrist: np.ndarray = np.array([0.0, -0.02, 0.08], dtype=float),
    sigma_v_imu: float = 0.015,
    translational_speed_prior: Optional[float] = None,
    a_dyn_rms: float = 0.0,
    return_trust_weight: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """Transform ARCore world displacement dp_odo into VIO world velocity by aligning
    the horizontal optical-axis heading around gravity g_vio:
        R_vio_odo(k) = exp(psi_k [g_vio]_x) @ R_base
    This is invariant to display rotation R_dc (0/90/180/270 deg), preserves gravity
    alignment, eliminates lateral velocity rotation when ARCore yaw freezes, and bounds
    wrist lever-arm horizontal velocity when ||gyro_omega||_2 > 0.25 rad/s."""
    dp_odo_arr = np.asarray(dp_odo, dtype=np.float64)
    dt_safe = max(float(dt_o), 1e-3)
    if R_odo_prev is None:
        if R_vio_odo_fallback is not None:
            v_raw = (R_vio_odo_fallback @ dp_odo_arr) / dt_safe
        else:
            v_raw = dp_odo_arr / dt_safe
    else:
        R_odo_mat = (
            Rotation.from_quat(R_odo_prev).as_matrix()
            if R_odo_prev.shape == (4,)
            else np.asarray(R_odo_prev, dtype=np.float64)
        )
        if R_base is None:
            # Direct body-frame fallback when R_base is not passed
            dp_local = R_odo_mat.T @ dp_odo_arr
            v_raw = (R_vio_curr @ (R_bc @ dp_local)) / dt_safe
        else:
            # Optical axis in ARCore OpenGL camera frame is [0, 0, -1]; in OpenCV camera frame is [0, 0, +1]
            v_odo_mapped = R_base @ (R_odo_mat @ np.array([0.0, 0.0, -1.0], dtype=np.float64))
            v_vio_opt = (R_vio_curr @ R_bc) @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

            g_unit = g_vio / max(float(np.linalg.norm(g_vio)), 1e-9)
            h_odo = v_odo_mapped - np.dot(v_odo_mapped, g_unit) * g_unit
            h_vio = v_vio_opt - np.dot(v_vio_opt, g_unit) * g_unit
            n_odo = float(np.linalg.norm(h_odo))
            n_vio = float(np.linalg.norm(h_vio))
            if n_odo < 0.15 or n_vio < 0.15:
                fb = R_vio_odo_fallback if R_vio_odo_fallback is not None else R_base
                v_raw = (fb @ dp_odo_arr) / dt_safe
            else:
                h_odo /= n_odo
                h_vio /= n_vio
                sin_psi = float(np.dot(np.cross(h_odo, h_vio), g_unit))
                cos_psi = float(np.clip(np.dot(h_odo, h_vio), -1.0, 1.0))
                psi_k = np.arctan2(sin_psi, cos_psi)
                R_yaw_k = so3_exp(g_unit * psi_k)
                R_vio_odo_k = R_yaw_k @ R_base
                v_raw = (R_vio_odo_k @ dp_odo_arr) / dt_safe

    v_clean = np.asarray(v_raw, dtype=np.float64).copy()
    w_trust = 1.0
    if gyro_omega is not None:
        omega_arr = np.asarray(gyro_omega, dtype=np.float64).reshape(3)
        omega_norm = float(np.linalg.norm(omega_arr))
        if omega_norm > 0.25:
            r_w = np.asarray(r_wrist, dtype=np.float64).reshape(3)
            v_trans_allow = (
                max(float(translational_speed_prior), 0.0)
                if (translational_speed_prior is not None and float(a_dyn_rms) > 0.25)
                else 0.0
            )
            v_max = v_trans_allow + float(np.linalg.norm(np.cross(omega_arr, r_w))) + 2.0 * float(sigma_v_imu)
            v_xy_raw = float(np.linalg.norm(v_clean[:2]))
            if v_xy_raw > v_max and v_xy_raw > 1e-9:
                scale = v_max / v_xy_raw
                v_clean[:2] *= scale
                w_trust = float(np.clip(scale, 0.15, 1.0))

    if return_trust_weight:
        return v_clean, float(w_trust)
    return v_clean


def compute_odo_trust_covariance_scale(w_trust: float, w_curr: float = 0.0) -> float:
    """Return R_v variance inflation factor: inflate only on high-rate wrist-whip / spin."""
    if float(w_trust) < 0.35 and float(w_curr) >= 1.05:
        return 1.0 / (max(float(w_trust), 0.15) ** 2)
    return 1.0


class ServerSideVioEstimator:
    """Server-side Multi-Sensor VIO Estimator Facade.

    Orchestrates SR-ESKF forward propagation, multi-sensor updates (Phone IMU, Hub IMU, SPAD LiDAR, Camera),
    backward RTS smoothing, visual loop closure detection, and SE(3) pose graph optimization.
    """

    def __init__(self) -> None:
        try:
            resolve_rts_device()
        except Exception:
            pass

    def process_session(
        self,
        phone_imu_df: pd.DataFrame,
        hub_imu_df: Optional[pd.DataFrame] = None,
        spad_lidar_df: Optional[pd.DataFrame] = None,
        rgb_images: Optional[List[Union[np.ndarray, str]]] = None,
        frame_timestamps: Optional[List[float]] = None,
        intrinsics: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        T_bc: Optional[np.ndarray] = None,
        T_lidar_camera: Optional[np.ndarray] = None,
        flip_h: bool = False,
        flip_v: bool = False,
        rot_deg: float = 0.0,
        frame_ids: Optional[List[int]] = None,
        R_phone_hub: Optional[np.ndarray] = None,
        max_wall_time_s: Optional[float] = 90.0,
        rays: Optional[np.ndarray] = None,
        ray_frame: str = "lidar_optical",
        span_odo: Optional[float] = None,
        odometry_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Process complete multi-sensor session stream.

        Returns:
            Dict containing status, trajectory, and ate_rmse metric.
        """
        with _nba.single_thread_openblas():
            return self._process_session_impl(
                phone_imu_df=phone_imu_df,
                hub_imu_df=hub_imu_df,
                spad_lidar_df=spad_lidar_df,
                rgb_images=rgb_images,
                frame_timestamps=frame_timestamps,
                intrinsics=intrinsics,
                dist_coeffs=dist_coeffs,
                T_bc=T_bc,
                T_lidar_camera=T_lidar_camera,
                flip_h=flip_h,
                flip_v=flip_v,
                rot_deg=rot_deg,
                frame_ids=frame_ids,
                R_phone_hub=R_phone_hub,
                max_wall_time_s=max_wall_time_s,
                rays=rays,
                ray_frame=ray_frame,
                span_odo=span_odo,
                odometry_df=odometry_df,
            )

    def _process_session_impl(
        self,
        phone_imu_df: pd.DataFrame,
        hub_imu_df: Optional[pd.DataFrame] = None,
        spad_lidar_df: Optional[pd.DataFrame] = None,
        rgb_images: Optional[List[Union[np.ndarray, str]]] = None,
        frame_timestamps: Optional[List[float]] = None,
        intrinsics: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        T_bc: Optional[np.ndarray] = None,
        T_lidar_camera: Optional[np.ndarray] = None,
        flip_h: bool = False,
        flip_v: bool = False,
        rot_deg: float = 0.0,
        frame_ids: Optional[List[int]] = None,
        R_phone_hub: Optional[np.ndarray] = None,
        max_wall_time_s: Optional[float] = 90.0,
        rays: Optional[np.ndarray] = None,
        ray_frame: str = "lidar_optical",
        span_odo: Optional[float] = None,
        odometry_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if T_bc is None:
            T_bc = np.eye(4)

        # Pre-parse odometry speeds, positions and rotations if odometry_df is given
        odo_times = None
        odo_pos = None
        odo_rots = None
        odo_frozen = None
        if odometry_df is not None and not odometry_df.empty:
            odo_work = odometry_df
            if (
                "is_frozen_interpolated" not in odo_work.columns
                and {"x", "y", "z", "qx", "qy", "qz", "qw"}.issubset(odo_work.columns)
                and len(odo_work) >= 2
            ):
                try:
                    from app.pipeline.runner import select_best_tracking_island
                    odo_cand = odo_work.copy()
                    if rot_deg is not None:
                        odo_cand.attrs["camera_sensor_to_display_rotation_deg"] = int(round(float(rot_deg)))
                    cleaned_odo = select_best_tracking_island(
                        odo_cand, imu_df=phone_imu_df, pose_convention="opengl"
                    )
                    if len(cleaned_odo) >= max(2, int(0.8 * len(odo_work))):
                        odo_work = cleaned_odo
                except Exception:
                    pass
            t_col = "timestamp" if "timestamp" in odo_work.columns else "device_timestamp_ns"
            if t_col in odo_work.columns and {"x", "y", "z"}.issubset(odo_work.columns):
                raw_ts = odo_work[t_col].to_numpy(dtype=float)
                odo_times = raw_ts / 1e9 if (len(raw_ts) > 0 and raw_ts[0] > 1e11) else raw_ts
                odo_pos = odo_work[["x", "y", "z"]].to_numpy(dtype=float)
                if {"qx", "qy", "qz", "qw"}.issubset(odo_work.columns):
                    qs = odo_work[["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)
                    odo_rots = Rotation.from_quat(qs).as_matrix()
                if "is_frozen_interpolated" in odo_work.columns:
                    odo_frozen = (
                        pd.to_numeric(odo_work["is_frozen_interpolated"], errors="coerce")
                        .fillna(0)
                        .to_numpy(dtype=np.int64)
                    )

        span_xy_odo = None
        odo_horiz = None
        if odo_pos is not None and len(odo_pos) > 0:
            use_xz_horiz = (
                odo_pos.shape[1] >= 3
                and odo_rots is not None
                and float(np.ptp(odo_pos[:, 2])) > 0.05
            )
            odo_horiz = odo_pos[:, [0, 2]] if use_xz_horiz else odo_pos[:, :2]
            finite_odo = np.all(np.isfinite(odo_horiz), axis=1)
            if np.any(finite_odo):
                span_xy_odo = float(np.max(np.ptp(odo_horiz[finite_odo], axis=0)))

        # Compute observed SPAD LiDAR 90th-percentile and median depth envelope (pure sensor statistic)
        spad_depth_p90: Optional[float] = None
        spad_depth_med: Optional[float] = None
        if spad_lidar_df is not None and not spad_lidar_df.empty:
            valid_vals = []
            d_cols = [
                c
                for c in spad_lidar_df.columns
                if c.startswith("distance_")
                or (c.startswith("d") and c[1:].isdigit())
                or c.isdigit()
            ]
            if d_cols:
                try:
                    vals = spad_lidar_df[d_cols].to_numpy(dtype=float)
                    s_cols = []
                    for c in d_cols:
                        if c.startswith("distance_"):
                            s_cols.append(f"status_{c[len('distance_'):]}")
                        elif c.startswith("d") and c[1:].isdigit():
                            s_cols.append(f"s{c[1:]}")
                        elif c.isdigit():
                            s_cols.append(f"status_{c}" if f"status_{c}" in spad_lidar_df.columns else f"s{c}")
                    if len(s_cols) == len(d_cols) and all(sc in spad_lidar_df.columns for sc in s_cols):
                        s_vals = spad_lidar_df[s_cols].to_numpy(dtype=float)
                        status_ok = (s_vals == 5) | (s_vals == 9)
                    else:
                        status_ok = np.ones_like(vals, dtype=bool)
                    valid_vals.append(vals[status_ok & (vals > 0.05) & np.isfinite(vals)].ravel())
                except (ValueError, TypeError) as exc:
                    logger.warning("spad_depth_p90: skipping non-numeric SPAD columns %s: %s", d_cols, exc)
            if "depth_grid" in spad_lidar_df.columns:
                for g in spad_lidar_df["depth_grid"].dropna():
                    arr = np.asarray(g, dtype=float).ravel()
                    valid_vals.append(arr[(arr > 0.05) & np.isfinite(arr)])
            if valid_vals:
                all_valid = np.concatenate(valid_vals)
                if len(all_valid) > 0:
                    d_p90 = float(np.percentile(all_valid, 90))
                    d_med = float(np.median(all_valid))
                    if d_p90 > 50.0:
                        d_p90 = d_p90 / 1000.0
                        d_med = d_med / 1000.0
                    spad_depth_p90 = d_p90
                    spad_depth_med = d_med

        if span_xy_odo is not None and np.isfinite(span_xy_odo) and span_xy_odo > 0:
            r_bound = max(1.25 * float(span_xy_odo), 0.60)
            if spad_depth_p90 is not None and spad_depth_p90 > 0:
                r_bound = min(r_bound, 0.85 * float(spad_depth_p90))
        else:
            r_bound = (0.65 * float(spad_depth_p90)) if (spad_depth_p90 is not None and spad_depth_p90 > 0) else 2.50
        z_bound = min(0.55 * float(spad_depth_p90), 1.20) if (spad_depth_p90 is not None and spad_depth_p90 > 0) else 1.20

        sync = EventDrivenTimeSynchronizer()

        # Enqueue Phone IMU
        if phone_imu_df is not None and not phone_imu_df.empty:
            sync.add_phone_imu_df(phone_imu_df)

        # Enqueue Hub IMU
        if hub_imu_df is not None and not hub_imu_df.empty:
            sync.add_hub_imu_df(hub_imu_df)

        # Enqueue SPAD LiDAR
        if spad_lidar_df is not None and not spad_lidar_df.empty:
            sync.add_spad_lidar_df(spad_lidar_df)

        # Enqueue Camera Frames
        if rgb_images:
            for idx, img in enumerate(rgb_images):
                ts = frame_timestamps[idx] if (frame_timestamps and idx < len(frame_timestamps)) else (idx * 0.03333333333333333)
                fid = frame_ids[idx] if (frame_ids and idx < len(frame_ids)) else idx
                if isinstance(img, str):
                    sync.enqueue_camera_frame(timestamp=ts, frame_id=fid, image_path=img)
                else:
                    sync.enqueue_camera_frame(timestamp=ts, frame_id=fid, image=img)

        sorted_events = sync.get_sorted_events()
        sync._events.clear()
        if not sorted_events:
            return {
                "status": "error",
                "message": "No sensor events to process",
                "trajectory": [],
                "ate_rmse": 0.0,
                "gravity": [0.0, 0.0, 0.0],
            }

        # Initialize 10 Core VIO Components
        if cv2 is not None:
            cv2.setRNGSeed(42)
        np.random.seed(42)
        eskf = SRESKF()
        preint = ImuPreintegration(
            ba=eskf.state.ba,
            bg=eskf.state.bg,
            noise_params={"sigma_a": 0.01, "sigma_g": 0.001, "sigma_ba": 1e-4, "sigma_bg": 1e-5}
        )

        K = intrinsics if intrinsics is not None else np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        frontend = VisualFrontend(intrinsics=K, dist_coeffs=dist_coeffs)
        track_map = LandmarkTrackMap(K=K)
        smoother = ManifoldRtsSmoother()
        adaptive_spatial_dist_m = (
            max(1.5, 0.75 * float(spad_depth_med))
            if (spad_depth_med is not None and spad_depth_med > 0)
            else 1.5
        )
        loop_detector = LoopDetector(
            min_kf_diff=35,
            max_spatial_dist_m=adaptive_spatial_dist_m,
            max_angle_diff_deg=45.0,
        )
        pgo = PoseGraphOptimizer()
        orb_detector = cv2.ORB_create(nfeatures=250, scaleFactor=1.2, nlevels=8) if cv2 is not None else None

        # Forward filtering structures
        forward_states: List[NominalState] = []
        S_P_list: List[np.ndarray] = []
        F_list: List[np.ndarray] = []
        Q_list: List[np.ndarray] = []
        pred_states: List[NominalState] = []
        timestamps: List[float] = []
        camera_snapshots: List[Dict[str, Any]] = []
        active_counts: List[int] = []
        spad_active_counts: List[int] = []
        all_spad_active_ids: set[int] = set()
        frames_with_accepted_visual: int = 0

        pgo_node_ids: List[int] = []
        pgo_nodes_meta: List[Dict[str, Any]] = []
        online_loop_edges: List[Dict[str, Any]] = []
        last_node_R_wc: Optional[np.ndarray] = None
        last_node_p_wc: Optional[np.ndarray] = None
        last_node_P_zz: float = 0.0
        frames_since_last_node: int = 0
        last_phone_imu_time: Optional[float] = None
        last_cam_event_time: Optional[float] = None
        latest_spad_depth: Optional[np.ndarray] = None
        latest_spad_status: Optional[np.ndarray] = None
        latest_spad_time: Optional[float] = None
        latest_phone_gyro: Optional[np.ndarray] = None
        first_camera_seen = False
        first_camera_time = frame_timestamps[0] if (frame_timestamps and len(frame_timestamps) > 0) else float("inf")

        if rays is not None:
            rays_arr = np.asarray(rays, dtype=np.float64)
            if rays_arr.ndim == 2 and rays_arr.shape[1] == 3:
                rz_abs = np.abs(rays_arr[:, 2:3])
                rays_for_spad = np.where(rz_abs > 1e-6, rays_arr / np.maximum(rz_abs, 1e-6), rays_arr)
            else:
                rays_for_spad = rays_arr
        else:
            raw_r = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)
            rz_abs = np.abs(raw_r[:, 2:3])
            rays_for_spad = np.where(rz_abs > 1e-6, raw_r / np.maximum(rz_abs, 1e-6), raw_r)

        # Check raw accel scale and perform initial attitude alignment to gravity
        scale_accel = False
        sigma_a0 = 0.10
        if phone_imu_df is not None and not phone_imu_df.empty:
            ax_col = "ax" if "ax" in phone_imu_df.columns else "acc_x"
            ay_col = "ay" if "ay" in phone_imu_df.columns else "acc_y"
            az_col = "az" if "az" in phone_imu_df.columns else "acc_z"
            acc_norm = np.median(np.linalg.norm(phone_imu_df[[ax_col, ay_col, az_col]].to_numpy(), axis=1))
            if acc_norm < 2.0:
                scale_accel = True

            gx_col = "gx" if "gx" in phone_imu_df.columns else "gyro_x"
            gy_col = "gy" if "gy" in phone_imu_df.columns else "gyro_y"
            gz_col = "gz" if "gz" in phone_imu_df.columns else "gyro_z"
            acc_raw = phone_imu_df[[ax_col, ay_col, az_col]].to_numpy(dtype=float)
            gyr_raw = (
                phone_imu_df[[gx_col, gy_col, gz_col]].to_numpy(dtype=float)
                if {gx_col, gy_col, gz_col}.issubset(phone_imu_df.columns)
                else np.zeros_like(acc_raw)
            )
            if scale_accel:
                acc_raw = acc_raw * 9.80665

            # Find 50-sample window with lowest gyro energy in first 200 samples
            best_w = 0
            best_energy = float("inf")
            search_limit = min(200, len(phone_imu_df) - 50)
            if search_limit > 0 and len(gyr_raw) >= 50:
                for w_start in range(0, max(1, search_limit), 10):
                    gyr_seg = gyr_raw[w_start : w_start + 50]
                    energy = float(np.mean(np.sum(gyr_seg ** 2, axis=1)))
                    if energy < best_energy:
                        best_energy = energy
                        best_w = w_start
                best_acc_win = acc_raw[best_w : best_w + 50]
                sigma_a0 = float(max(np.std(np.linalg.norm(best_acc_win, axis=1) - 9.80665), 0.08))
                # Only treat window as stationary bias calibration if RMS gyro <= 0.04 rad/s
                if best_energy <= (0.04 ** 2):
                    a_init = np.mean(acc_raw[best_w : best_w + 50], axis=0)
                    bg_init = np.mean(gyr_raw[best_w : best_w + 50], axis=0)
                else:
                    n_init = min(25, len(acc_raw))
                    a_init = np.mean(acc_raw[:n_init], axis=0) if n_init > 0 else np.array([0.0, 0.0, 9.80665])
                    bg_init = np.zeros(3, dtype=float)
            else:
                n_init = min(50, len(acc_raw))
                if len(acc_raw) >= 50:
                    best_acc_win = acc_raw[:50]
                    sigma_a0 = float(max(np.std(np.linalg.norm(best_acc_win, axis=1) - 9.80665), 0.08))
                else:
                    sigma_a0 = 0.10
                a_init = np.mean(acc_raw[:n_init], axis=0) if n_init > 0 else np.array([0.0, 0.0, 9.80665])
                bg_init = np.mean(gyr_raw[:n_init], axis=0) if (n_init > 0 and float(np.mean(np.sum(gyr_raw[:n_init] ** 2, axis=1))) <= (0.04 ** 2)) else np.zeros(3, dtype=float)

            eskf.state.bg = bg_init.copy()
            preint.bg = bg_init.copy()

            norm_a = float(np.linalg.norm(a_init))
            if norm_a > 1.0:
                u = a_init / norm_a
                target = np.array([0.0, 0.0, 1.0])
                v_cross = np.cross(u, target)
                s_sin = float(np.linalg.norm(v_cross))
                c_cos = float(np.dot(u, target))
                if s_sin < 1e-6:
                    R_init = np.eye(3) if c_cos > 0 else np.diag([1.0, -1.0, -1.0])
                else:
                    k = v_cross / s_sin
                    K_mat = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
                    R_init = np.eye(3) + s_sin * K_mat + (1.0 - c_cos) * (K_mat @ K_mat)
                eskf.state.R = R_init.copy()
                eskf.state.g = np.array([0.0, 0.0, -norm_a])

        # Frontend producer: gyro-predicted KLT initial flow (design §3.1–3.2). Frames and gyro
        # samples are taken from the very event list the loop consumes, so both sides agree.
        cam_frames = [
            FrontendFrame(
                frame_id=int(e.data["frame_id"]),
                timestamp=float(e.timestamp),
                image=e.data.get("image") if e.data.get("image") is not None else e.data.get("image_path"),
            )
            for e in sorted_events
            if e.sensor_type == SensorType.CAMERA_FRAME
        ]
        imu_events = [e for e in sorted_events if e.sensor_type == SensorType.PHONE_IMU]
        gyro_t = np.array([e.timestamp for e in imu_events], dtype=np.float64)
        gyro_w = np.array([e.data["gyro"] for e in imu_events], dtype=np.float64).reshape(-1, 3)
        del imu_events

        R_vio_odo = None
        R_base: Optional[np.ndarray] = None
        z_odo_hp_arr = None
        if odo_rots is not None and len(odo_rots) > 0:
            # Full 3D coordinate mapping from ARCore world to VIO world:
            # 1. Base mapping R0 maps ARCore UP [0, 1, 0] -> VIO nominal UP [0, 0, 1],
            #    and ARCore forward [0, 0, -1] -> VIO forward [0, 1, 0], [1, 0, 0] -> [1, 0, 0].
            R0 = np.array([
                [1.0,  0.0,  0.0],
                [0.0,  0.0, -1.0],
                [0.0,  1.0,  0.0],
            ], dtype=float)

            # 2. Gravity vector alignment for Pitch/Roll
            g_vec = eskf.state.g if hasattr(eskf.state, "g") else np.array([0.0, 0.0, -9.80665])
            norm_g = float(np.linalg.norm(g_vec))
            g_vio = -g_vec / norm_g if norm_g > 1e-4 else np.array([0.0, 0.0, 1.0])

            v_cross = np.cross(np.array([0.0, 0.0, 1.0]), g_vio)
            s_cross = float(np.linalg.norm(v_cross))
            c_dot = float(np.dot(np.array([0.0, 0.0, 1.0]), g_vio))
            if s_cross > 1e-6:
                k_axis = v_cross / s_cross
                theta_tilt = np.arctan2(s_cross, c_dot)
                R_tilt = so3_exp(k_axis * theta_tilt)
            else:
                R_tilt = np.eye(3, dtype=float)
            R_base = R_tilt @ R0

            # 3. Multi-frame horizontal yaw alignment across up to 120 initial samples
            ref_samples: List[Tuple[float, int]] = []
            if cam_frames and odo_times is not None and len(odo_times) > 0:
                for k in range(min(120, len(cam_frames))):
                    t_k = float(cam_frames[k].timestamp)
                    idx_o = _nearest_odo_idx(odo_times, t_k)
                    if idx_o < len(odo_rots) and abs(float(odo_times[idx_o]) - t_k) <= 0.05:
                        ref_samples.append((t_k, idx_o))
            if not ref_samples:
                if odo_times is not None and len(odo_times) > 0:
                    ref_samples = [
                        (float(odo_times[k]), k)
                        for k in range(min(120, len(odo_rots), len(odo_times)))
                    ]
                else:
                    ref_samples = [(0.0, 0)]

            R_wb_k = eskf.state.R.copy()
            g_idx = 1
            sin_sum_strong = 0.0
            cos_sum_strong = 0.0
            n_strong = 0
            sin_sum_weak = 0.0
            cos_sum_weak = 0.0
            n_weak = 0

            for t_k, idx_o in ref_samples:
                while g_idx < len(gyro_t) and gyro_t[g_idx] <= t_k:
                    dt_g = float(gyro_t[g_idx] - gyro_t[g_idx - 1])
                    if 0.0 < dt_g <= 0.5:
                        R_wb_k = R_wb_k @ so3_exp((gyro_w[g_idx] - eskf.state.bg) * dt_g)
                    g_idx += 1
                R_wc_k = R_wb_k @ T_bc[:3, :3]
                v_odo_opt = odo_rots[idx_o] @ np.array([0.0, 0.0, -1.0])
                v_vio_opt = R_wc_k @ np.array([0.0, 0.0, 1.0])

                h_odo = v_odo_opt - float(np.dot(v_odo_opt, [0.0, 1.0, 0.0])) * np.array([0.0, 1.0, 0.0])
                h_mapped = R_base @ h_odo
                h_vio = v_vio_opt - float(np.dot(v_vio_opt, g_vio)) * g_vio
                norm_mapped = float(np.linalg.norm(h_mapped))
                norm_vio = float(np.linalg.norm(h_vio))

                if norm_mapped > 1e-4 and norm_vio > 1e-4:
                    u_mapped = h_mapped / norm_mapped
                    u_vio = h_vio / norm_vio
                    w_k = norm_mapped * norm_vio
                    s_k = float(np.dot(np.cross(u_mapped, u_vio), g_vio))
                    c_k = float(np.dot(u_mapped, u_vio))
                    sin_sum_weak += w_k * s_k
                    cos_sum_weak += w_k * c_k
                    n_weak += 1
                    if norm_mapped >= 0.25 and norm_vio >= 0.25:
                        sin_sum_strong += w_k * s_k
                        cos_sum_strong += w_k * c_k
                        n_strong += 1
                        if n_strong >= 15:
                            break

            if n_strong > 0 and (abs(sin_sum_strong) > 1e-12 or abs(cos_sum_strong) > 1e-12):
                psi = float(np.arctan2(sin_sum_strong, cos_sum_strong))
                R_vio_odo = so3_exp(g_vio * psi) @ R_base
            elif n_weak > 0 and (abs(sin_sum_weak) > 1e-12 or abs(cos_sum_weak) > 1e-12):
                psi = float(np.arctan2(sin_sum_weak, cos_sum_weak))
                R_vio_odo = so3_exp(g_vio * psi) @ R_base
            else:
                R_vio_odo = R_base

            z_odo_hp_arr = None
            if odo_pos is not None and odo_times is not None and len(odo_pos) > 2:
                u_up_odo = R_vio_odo[2, :]
                z_odo_raw = odo_pos @ u_up_odo
                tau_z = 4.0

                def _filtfilt_exp(sig: np.ndarray) -> np.ndarray:
                    out = np.zeros_like(sig, dtype=np.float64)
                    cur = float(sig[0])
                    for k_o in range(len(sig)):
                        if k_o > 0:
                            dt_lp = max(0.0, float(odo_times[k_o] - odo_times[k_o - 1]))
                            alpha_lp = dt_lp / (tau_z + dt_lp)
                            cur = (1.0 - alpha_lp) * cur + alpha_lp * float(sig[k_o])
                        out[k_o] = cur
                    cur = float(out[-1])
                    for k_o in range(len(sig) - 1, -1, -1):
                        if k_o < len(sig) - 1:
                            dt_lp = max(0.0, float(odo_times[k_o + 1] - odo_times[k_o]))
                            alpha_lp = dt_lp / (tau_z + dt_lp)
                            cur = (1.0 - alpha_lp) * cur + alpha_lp * float(out[k_o])
                        out[k_o] = cur
                    return out

                z_odo_hp_arr = np.clip(z_odo_raw - _filtfilt_exp(z_odo_raw), -0.35, 0.35)
        parallel_frontend = os.environ.get("VIO_PARALLEL_FRONTEND", "1").strip() != "0"
        is_standard_frontend = (
            getattr(frontend.process_frame, "__qualname__", "") == "VisualFrontend.process_frame"
            and getattr(frontend.process_frame, "__module__", "") == "app.services.vio_core.visual_frontend"
        )
        use_process = (
            os.environ.get("VIO_FRONTEND_PROCESS", "1").strip() != "0"
            and parallel_frontend
            and is_standard_frontend
        )
        pipeline = FrontendPipeline(
            cam_frames,
            gyro_t,
            gyro_w,
            eskf.state.bg.copy(),
            T_bc,
            frontend,
            threaded=parallel_frontend,
            use_process=use_process,
        )

        timings: Dict[str, float] = {
            "frontend": 0.0, "frontend_wait": 0.0, "dlt": 0.0, "eskf_update": 0.0,
            "imu": 0.0, "rts": 0.0, "pgo": 0.0, "total": 0.0,
        }

        def _timeout_result() -> Dict[str, Any]:
            g_out = [0.0, 0.0, 0.0]
            if hasattr(eskf.state, "g"):
                g_out = np.asarray(eskf.state.g, dtype=float).reshape(3).tolist()
            timings["frontend"] = pipeline.compute_time_s
            timings["total"] = time.monotonic() - t_proc_start
            return {
                "status": "timeout",
                "message": "wall_clock_exceeded",
                "trajectory": [],
                "ate_rmse": 0.0,
                "gravity": g_out,
                "_gate_stats": {},
                "_timings": dict(timings),
            }

        t_proc_start = time.monotonic()
        initial_floor_distance: Optional[float] = None
        initial_floor_p_wc_z: Optional[float] = None
        ref_p_wb_z: float = 0.0
        R_C_floor = None
        R_C_floor_pinhole = None
        imu_dv_world = np.zeros(3, dtype=np.float64)
        imu_adyn_sq_sum = 0.0
        imu_adyn_count = 0
        recent_adyn_sq: collections.deque[float] = collections.deque(maxlen=50)
        v_eskf_prev_cam = eskf.state.v.copy()
        prev_v_odo_w: Optional[np.ndarray] = None
        e_dv = 0.0
        sigma_kin = max(0.10, 2.0 * sigma_a0 * 0.033)
        n_flow = 0
        q_kin = 1.0
        last_fres_gray: Optional[np.ndarray] = None
        eye3 = np.eye(3, dtype=np.float64)
        eye_dim = np.eye(StateIndex.DIM, dtype=np.float64)
        H_pv0 = np.zeros((6, StateIndex.DIM), dtype=np.float64)
        H_pv0[:3, StateIndex.POS] = eye3
        H_pv0[3:, StateIndex.VEL] = eye3
        R_pv0 = np.diag([4e-4, 4e-4, 4e-4, 2.5e-5, 2.5e-5, 2.5e-5])
        y_pv0 = np.empty(6, dtype=np.float64)
        H_vel3 = np.zeros((3, StateIndex.DIM), dtype=np.float64)
        H_vel3[:, StateIndex.VEL] = eye3
        R_v_env = (0.05 ** 2) * eye3
        y_vel3 = np.empty(3, dtype=np.float64)
        H_z_env = np.zeros((1, StateIndex.DIM), dtype=np.float64)
        H_z_env[0, 2] = 1.0
        R_z_env = np.array([[0.05 ** 2]], dtype=np.float64)
        y_z_env = np.empty(1, dtype=np.float64)
        R_flow_soft = (0.08 ** 2) * eye3
        q_vel_pv0 = ((2.5 * 0.005) ** 2) * eye3
        q_vel_zupt = ((2.5 * 0.01) ** 2) * eye3
        q_vel_pivot = (0.02 ** 2) * eye3
        pipeline.start()
        try:
            for event in sorted_events:
                ts = event.timestamp

                if event.sensor_type == SensorType.PHONE_IMU:
                    accel = event.data["accel"].copy()
                    gyro = event.data["gyro"].copy()
                    if scale_accel:
                        accel *= 9.80665

                    if last_phone_imu_time is not None:
                        dt = ts - last_phone_imu_time
                        if dt > 0.0:
                            t_imu0 = time.perf_counter()
                            preint.integrate(accel, gyro, dt)
                            F_k = eskf.predict_imu(preint)
                            timings["imu"] += time.perf_counter() - t_imu0
                            F_list.append(F_k.copy())
                            pred_states.append(_copy_state(eskf.state))
                            q_scale_step = 5.0 if getattr(preint, "is_inflated", False) else 1.0
                            Q_list.append(
                                compute_process_noise_q(
                                    dt,
                                    q_scale=q_scale_step,
                                    Q_sqrt=getattr(eskf, "Q_sqrt", None),
                                )
                            )
                            preint.reset(eskf.state.ba, eskf.state.bg, keep_last_sample=True)

                            a_dyn_w = eskf.state.R @ (accel - eskf.state.ba) + eskf.state.g
                            a_dyn_sq = float(np.dot(a_dyn_w, a_dyn_w))
                            imu_dv_world = imu_dv_world + a_dyn_w * dt
                            imu_adyn_sq_sum += a_dyn_sq
                            imu_adyn_count += 1
                            recent_adyn_sq.append(a_dyn_sq)

                            # Pre-camera stabilization and stationary ZUPT
                            if not first_camera_seen and ts < first_camera_time:
                                y_pv0[:3] = -eskf.state.p
                                y_pv0[3:] = -eskf.state.v
                                eskf.update_measurement(y_pv0, H_pv0, R_pv0, chi2_mult=1e6)
                                eskf.update_zupt(sigma_vel=0.005)
                                if Q_list:
                                    Q_list[-1][StateIndex.VEL, StateIndex.VEL] += q_vel_pv0
                                imu_dv_world[:] = 0.0
                                imu_adyn_sq_sum = 0.0
                                imu_adyn_count = 0
                                v_eskf_prev_cam = eskf.state.v.copy()
                            else:
                                # In-flight ZUPT and gravity-tilt lock during camera tracking
                                dw = gyro - eskf.state.bg
                                w_mag = math.sqrt(float(dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2]))
                                if hasattr(eskf.state, "g"):
                                    g_s = eskf.state.g
                                    g_mag = math.sqrt(float(g_s[0] * g_s[0] + g_s[1] * g_s[1] + g_s[2] * g_s[2]))
                                else:
                                    g_mag = 9.80665
                                a_mag = math.sqrt(float(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]))
                                a_dyn = abs(a_mag - g_mag)
                                a_dyn_norm = math.sqrt(a_dyn_sq)
                                if a_dyn < 0.35 and w_mag < 0.25 and hasattr(eskf, "update_gravity_tilt"):
                                    eskf.update_gravity_tilt(accel, sigma_acc=0.25)
                                if w_mag < 0.03 and a_dyn < 0.15:
                                    eskf.update_zupt(sigma_vel=0.01)
                                    if Q_list:
                                        Q_list[-1][StateIndex.VEL, StateIndex.VEL] += q_vel_zupt
                                else:
                                    cam_frozen = (last_cam_event_time is not None) and ((ts - last_cam_event_time) > 0.25)
                                    if cam_frozen and a_dyn_norm < 0.50 and w_mag < 2.5:
                                        n_recent = len(recent_adyn_sq)
                                        rms_adyn = math.sqrt(sum(recent_adyn_sq) / n_recent) if n_recent >= 10 else a_dyn_norm
                                        if rms_adyn < 0.40:
                                            sigma_pivot = max(0.05, w_mag * 0.15) * math.sqrt(max(0.05, dt) / max(dt, 1e-4))
                                            eskf.update_zupt(sigma_vel=sigma_pivot, chi2_mult=1e6)
                                            imu_dv_world *= 0.5
                                            if len(Q_list) > 0:
                                                Q_list[-1][StateIndex.VEL, StateIndex.VEL] += q_vel_pivot

                            dvx = float(v_eskf_prev_cam[0] + imu_dv_world[0])
                            dvy = float(v_eskf_prev_cam[1] + imu_dv_world[1])
                            v_h_max = max(2.5, math.hypot(dvx, dvy) + 0.45)
                            cur_v_h = math.hypot(float(eskf.state.v[0]), float(eskf.state.v[1]))
                            if cur_v_h > v_h_max or abs(float(eskf.state.v[2])) > 1.0:
                                v_target = eskf.state.v.copy()
                                if cur_v_h > v_h_max and cur_v_h > 1e-6:
                                    v_target[:2] *= (v_h_max / cur_v_h)
                                if v_target[2] < -1.0:
                                    v_target[2] = -1.0
                                elif v_target[2] > 1.0:
                                    v_target[2] = 1.0
                                np.subtract(v_target, eskf.state.v, out=y_vel3)
                                eskf.update_measurement(y_vel3, H_vel3, R_v_env, chi2_mult=1e6)
                            if abs(float(eskf.state.p[2])) > z_bound:
                                z_p = float(eskf.state.p[2])
                                z_target = -z_bound if z_p < -z_bound else (z_bound if z_p > z_bound else z_p)
                                y_z_env[0] = z_target - z_p
                                eskf.update_measurement(y_z_env, H_z_env, R_z_env, chi2_mult=1e6)
                        else:
                            F_list.append(eye_dim.copy())
                            pred_states.append(_copy_state(eskf.state))
                            Q_list.append(
                                compute_process_noise_q(
                                    1e-4,
                                    q_scale=1.0,
                                    Q_sqrt=getattr(eskf, "Q_sqrt", None),
                                )
                            )

                    last_phone_imu_time = ts
                    latest_phone_gyro = gyro.copy()

                    forward_states.append(_copy_state(eskf.state))
                    S_P_list.append(eskf.S_P.copy())
                    timestamps.append(ts)

                elif event.sensor_type == SensorType.HUB_IMU:
                    omega_hub = event.data["gyro"]
                    if latest_phone_gyro is not None and R_phone_hub is not None and last_phone_imu_time is not None:
                        dt_sync = abs(ts - last_phone_imu_time)
                        w_norm = float(np.linalg.norm(latest_phone_gyro))
                        if dt_sync <= 0.025 and 0.05 <= w_norm < 2.5:
                            y, H, R_cov = build_hub_imu_constraint(
                                eskf.state, omega_hub, latest_phone_gyro, R_phone_hub=R_phone_hub
                            )
                            # Inflate measurement noise to account for dynamic rotation and timestamp skew
                            sigma_motion = 0.05 * w_norm + 3.0 * dt_sync
                            R_eff = R_cov + (sigma_motion ** 2) * np.eye(3, dtype=np.float64)
                            eskf.update_measurement(y, H, R_eff)
                            if len(forward_states) > 0:
                                forward_states[-1] = _copy_state(eskf.state)
                                S_P_list[-1] = eskf.S_P.copy()

                elif event.sensor_type == SensorType.SPAD_LIDAR:
                    latest_spad_depth = event.data["depth_map"]
                    latest_spad_status = event.data.get("status_mask")
                    latest_spad_time = float(ts)

                elif event.sensor_type == SensorType.CAMERA_FRAME:
                    first_camera_seen = True
                    last_cam_event_time = ts
                    if max_wall_time_s is not None and (time.monotonic() - t_proc_start) > max_wall_time_s:
                        logger.warning(
                            "VIO processing aborted: wall clock budget of %s s exceeded during camera frame processing",
                            max_wall_time_s,
                        )
                        return _timeout_result()

                    frame_id = event.data["frame_id"]
                    get_timeout = None
                    if max_wall_time_s is not None:
                        get_timeout = max(0.1, max_wall_time_s - (time.monotonic() - t_proc_start))
                    t_fe0 = time.perf_counter()
                    try:
                        fres = pipeline.get(frame_id, timeout=get_timeout)
                    except FrontendTimeout:
                        logger.warning(
                            "VIO processing aborted: frontend result for frame %s not ready within wall clock budget",
                            frame_id,
                        )
                        return _timeout_result()
                    timings["frontend_wait"] += time.perf_counter() - t_fe0

                    if not fres.skipped:
                        R_wc_now, p_wc_now = camera_pose_from_body(eskf.state, T_bc)
                        R_prev_curr = fres.R_prev_curr
                        matched_pts_prev = fres.matched_pts_prev
                        matched_pts_curr = fres.matched_pts_curr
                        new_uv = fres.new_pts
                        w_img, h_img = fres.image_size

                        dt_cam = max(0.015, ts - camera_snapshots[-1]["timestamp"]) if camera_snapshots else 0.033
                        dt_win = max(dt_cam, 0.033)
                        rms_roll = math.sqrt(sum(recent_adyn_sq) / len(recent_adyn_sq)) if recent_adyn_sq else 0.0
                        rms_inter = (
                            math.sqrt(imu_adyn_sq_sum / imu_adyn_count)
                            if imu_adyn_count > 0
                            else rms_roll
                        )
                        if not recent_adyn_sq:
                            rms_roll = rms_inter
                        a_dyn_rms = min(rms_inter, rms_roll)
                        tilde_a = a_dyn_rms / sigma_a0

                        # 1. Propagate KLT tracks, initialize SPAD/DLT landmarks, and run visual update
                        track_map.sync_klt(matched_pts_prev, matched_pts_curr, new_uv, image_size=(w_img, h_img))
                        T_cam_spad_eff = None
                        has_grid_remap = bool(flip_h or flip_v or (rot_deg != 0))
                        if T_lidar_camera is not None:
                            if has_grid_remap:
                                T_cam_spad_eff = chain_wahba_to_lidar_camera_extrinsics(
                                    T_lidar_camera, R_phone_hub, rot_deg=rot_deg
                                )
                            else:
                                T_cam_spad_eff = T_lidar_camera
                        spad_is_fresh = bool(
                            latest_spad_depth is not None
                            and latest_spad_time is not None
                            and abs(float(ts) - float(latest_spad_time)) <= 0.075
                        )
                        if spad_is_fresh:
                            depth_to_assoc = latest_spad_depth
                            status_to_assoc = latest_spad_status
                            if has_grid_remap:
                                depth_to_assoc = remap_lidar_zones_to_camera_frame(
                                    latest_spad_depth, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                )
                                if status_to_assoc is not None:
                                    status_to_assoc = remap_lidar_zones_to_camera_frame(
                                        status_to_assoc, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                    )
                            candidate_tracks = [t for t in track_map.tracks_by_id.values() if t.status == STATUS_CANDIDATE]
                            if candidate_tracks:
                                cand_uvs = np.array([t.uv for t in candidate_tracks], dtype=np.float64)
                                depths, validity, variances = associate_spad_depth(
                                    depth_to_assoc,
                                    cand_uvs,
                                    K,
                                    T_cam_spad=T_cam_spad_eff,
                                    status_mask=status_to_assoc,
                                    image_size=(w_img, h_img),
                                    max_depth=10.0,
                                    rays=rays_for_spad,
                                    ray_frame=ray_frame,
                                    fov_deg=45.0,
                                )
                                track_map.ingest_spad(
                                    depths,
                                    validity,
                                    variances,
                                    R_wc_now,
                                    p_wc_now,
                                    s_L=eskf.state.sl,
                                    K=K,
                                )

                        t_dlt0 = time.perf_counter()
                        track_map.try_promote_dlt(R_wc_now, p_wc_now, K)
                        timings["dlt"] += time.perf_counter() - t_dlt0

                        floor_updated_this_frame = False
                        if spad_is_fresh and hasattr(eskf, "update_floor_distance"):
                            d_grid = np.asarray(latest_spad_depth, dtype=np.float64)
                            if bool(flip_h or flip_v or (rot_deg != 0)):
                                d_grid = remap_lidar_zones_to_camera_frame(
                                    d_grid, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                )
                            if d_grid.ndim == 2:
                                hg, wg = d_grid.shape
                                if R_C_floor is None or R_C_floor.shape != (hg * wg, 3):
                                    rays_l = compute_vl53l8cx_rays(grid_size=wg, fov_deg=45.0)
                                    has_remap_floor = bool(flip_h or flip_v or (rot_deg != 0))
                                    if not has_remap_floor and T_lidar_camera is not None:
                                        R_cl = T_lidar_camera[:3, :3]
                                    elif T_cam_spad_eff is not None:
                                        R_cl = T_cam_spad_eff[:3, :3]
                                    else:
                                        R_cl = np.eye(3, dtype=np.float64)
                                    rays_c = (R_cl @ rays_l.T).T
                                    R_C_floor_pinhole = rays_c
                                    norms = np.linalg.norm(rays_c, axis=1, keepdims=True)
                                    R_C_floor = rays_c / np.maximum(norms, 1e-6)

                                rw_z = R_C_floor @ R_wc_now[2, :]
                                rw_z_pinhole = (
                                    R_C_floor_pinhole @ R_wc_now[2, :]
                                    if R_C_floor_pinhole is not None
                                    else rw_z
                                )
                                d_flat = d_grid.ravel()
                                valid_m = (d_flat >= 0.80) & (d_flat <= 2.50) & (rw_z < -0.75)
                                if np.any(valid_m):
                                    pz = d_flat[valid_m] * np.abs(rw_z_pinhole[valid_m])
                                    pz_m = (pz >= 0.85) & (pz <= 2.20)
                                    if np.count_nonzero(pz_m) >= 12:
                                        pz_valid = pz[pz_m]
                                        med_pz = float(np.median(pz_valid))
                                        sigma_pz = float(1.4826 * np.median(np.abs(pz_valid - med_pz)))
                                        is_flat_floor = (
                                            (sigma_pz / max(med_pz, 1e-3)) <= 0.05
                                            and med_pz > 3.0 * sigma_pz
                                        )
                                        if is_flat_floor and initial_floor_distance is None:
                                            initial_floor_distance = med_pz
                                            initial_floor_p_wc_z = float(p_wc_now[2])
                                        if (
                                            is_flat_floor
                                            and initial_floor_distance is not None
                                            and initial_floor_p_wc_z is not None
                                            and abs(med_pz - initial_floor_distance) <= 0.25
                                        ):
                                            lever_z = float(p_wc_now[2]) - float(eskf.state.p[2])
                                            target_p_wc_z = initial_floor_p_wc_z + (med_pz - initial_floor_distance)
                                            r_z = abs(target_p_wc_z - float(p_wc_now[2]))
                                            target_p_wb_z = target_p_wc_z - lever_z
                                            P_zz = float(np.dot(eskf.S_P[2, :], eskf.S_P[2, :]))
                                            sigma_z_pred = float(
                                                np.sqrt(
                                                    max(
                                                        1e-6,
                                                        P_zz + (sigma_pz ** 2) + ((0.5 * a_dyn_rms * (dt_win ** 2)) ** 2),
                                                    )
                                                )
                                            )
                                            sigma_z_eff = float(
                                                max(sigma_pz, 0.02)
                                                * np.sqrt(
                                                    1.0
                                                    + ((r_z / sigma_z_pred) ** 2)
                                                    + ((r_z / max(sigma_z_pred, 0.06)) ** 4)
                                                )
                                            )
                                            if sigma_z_eff <= 1.0:
                                                eskf.update_floor_distance(target_p_wb_z, sigma_z=sigma_z_eff)

                        cur_active = [t for t in track_map.tracks_by_id.values() if t.status == STATUS_ACTIVE]
                        active_counts.append(len(cur_active))
                        cur_spad_active = [t for t in cur_active if t.origin == ORIGIN_SPAD]
                        spad_active_counts.append(len(cur_spad_active))
                        all_spad_active_ids.update(t.track_id for t in cur_spad_active)
                        o_spad = float(np.clip(len(cur_spad_active) / 8.0, 0.0, 1.0))

                        t_upd0 = time.perf_counter()
                        tracks = track_map.select_for_update((w_img, h_img))
                        meas = build_visual_measurement(
                            eskf.state, tracks, K, T_bc, eskf.P, image_size=(w_img, h_img)
                        )
                        if meas is not None:
                            y, H, R_cov = meas
                            try:
                                if eskf.update_visual(y, H, R_cov):
                                    frames_with_accepted_visual += 1
                            except (np.linalg.LinAlgError, ValueError) as exc:
                                logger.debug("Visual update failed with numerical exception: %s", exc)
                        if len(cur_spad_active) >= 4:
                            y_sl, H_sl, R_sl = build_spad_scale_prior_constraint(
                                eskf.state, dt_cam=dt_cam
                            )
                            eskf.update_measurement(y_sl, H_sl, R_sl, chi2_mult=100.0)
                        timings["eskf_update"] += time.perf_counter() - t_upd0

                        # 2. Velocity damping / ZUPT check using derotated optical flow + odometry
                        du_med = None
                        w_curr = float(np.linalg.norm(latest_phone_gyro - eskf.state.bg)) if latest_phone_gyro is not None else 1.0
                        n_flow = (
                            len(matched_pts_prev)
                            if (R_prev_curr is not None and len(matched_pts_prev) == len(matched_pts_curr))
                            else 0
                        )
                        med_flow_res = 0.0
                        if n_flow >= 1:
                            p_norm = (matched_pts_prev - np.array([K[0, 2], K[1, 2]])) / np.array([K[0, 0], K[1, 1]])
                            p_norm_hom = np.hstack([p_norm, np.ones((len(p_norm), 1))])
                            p_derot = (R_prev_curr @ p_norm_hom.T).T
                            u_derot = np.column_stack([
                                K[0, 0] * p_derot[:, 0] / p_derot[:, 2] + K[0, 2],
                                K[1, 1] * p_derot[:, 1] / p_derot[:, 2] + K[1, 2],
                            ])
                            du_trans = matched_pts_curr - u_derot
                            flow_res = np.linalg.norm(du_trans, axis=1)
                            med_flow_res = float(np.median(flow_res))
                            if n_flow >= 10:
                                du_med = np.median(du_trans, axis=0)

                        f_px = 0.5 * float(K[0, 0] + K[1, 1])
                        sigma_flow_px = max(1.2, w_curr * dt_cam * f_px * 0.15)
                        tilde_f = med_flow_res / sigma_flow_px

                        q_motion = 1.0
                        w_trust = 1.0
                        s_odo = float("inf")
                        is_odo_froz = True
                        v_odo_w = None
                        e_dv = 0.0
                        sigma_v_base = 0.10
                        sigma_kin = max(0.10, 2.0 * sigma_a0 * dt_win)
                        if odo_times is not None and len(odo_times) > 1:
                            idx_odo = np.clip(np.searchsorted(odo_times, ts), 1, len(odo_times) - 1)
                            dt_o = max(1e-3, odo_times[idx_odo] - odo_times[idx_odo - 1])
                            dp_odo = odo_pos[idx_odo] - odo_pos[idx_odo - 1]
                            r_odo_prev = (
                                odo_rots[idx_odo - 1]
                                if (odo_rots is not None and len(odo_rots) >= idx_odo)
                                else None
                            )
                            v_odo_world, w_trust = compute_body_coupled_odo_velocity(
                                dp_odo,
                                dt_o,
                                r_odo_prev,
                                eskf.state.R,
                                T_bc[:3, :3],
                                R_base=R_base,
                                R_vio_odo_fallback=R_vio_odo,
                                gyro_omega=(latest_phone_gyro - eskf.state.bg) if latest_phone_gyro is not None else None,
                                r_wrist=np.array([0.0, 0.0, 0.08], dtype=float),
                                sigma_v_imu=0.015,
                                translational_speed_prior=(
                                    float(np.linalg.norm(eskf.state.v[:2]))
                                    if (float(a_dyn_rms) > 0.55 and w_curr < 0.65 and tilde_f > 5.0)
                                    else None
                                ),
                                a_dyn_rms=float(a_dyn_rms),
                                return_trust_weight=True,
                            )
                            v_odo_w = v_odo_world
                            dp_odo_w = v_odo_world * dt_o
                            s_odo = float(np.linalg.norm(dp_odo_w) / max(dt_o, 0.005))
                            is_odo_froz = bool(
                                odo_frozen is not None
                                and 0 <= idx_odo < len(odo_frozen)
                                and odo_frozen[idx_odo] != 0
                            )
                            if s_odo > 2.5 or dt_o < 0.005 or float(np.linalg.norm(dp_odo_w)) > 0.50:
                                q_motion = 0.0
                            elif is_odo_froz and s_odo < 1e-4:
                                q_motion = 0.0
                            else:
                                q_motion = float(np.clip(1.0 - max(0.0, s_odo - 1.2), 0.0, 1.0))
                                if is_odo_froz:
                                    q_motion *= 0.25
                            dv_odo_w = (v_odo_w - prev_v_odo_w) if prev_v_odo_w is not None else np.zeros(3, dtype=np.float64)
                            prev_v_odo_w = v_odo_w.copy()
                            v_imu_prop = v_eskf_prev_cam + imu_dv_world
                            e_dv = float(max(np.linalg.norm(dv_odo_w - imu_dv_world), np.linalg.norm(v_odo_w - v_imu_prop)))
                            sigma_v_base = max(0.05, 0.10 / max(q_motion, 0.1))
                            sigma_kin = max(sigma_v_base, 2.0 * sigma_a0 * dt_win)

                        is_stationary = bool(
                            (tilde_a <= 3.0 and (n_flow < 8 or tilde_f <= 1.25))
                            or (not is_odo_froz and s_odo < 0.05 and w_curr < 0.05)
                        )
                        if is_stationary:
                            sigma_v0 = 0.02
                            r_lever = max(float(np.linalg.norm(T_bc[:3, 3])), 0.04)
                            flow_term = ((tilde_f * sigma_v0) ** 2) if n_flow > 0 else 0.0
                            sigma_rot_zupt = float(
                                np.sqrt(
                                    (sigma_v0 ** 2)
                                    + ((w_curr * r_lever) ** 2)
                                    + ((a_dyn_rms * dt_win) ** 2)
                                    + flow_term
                                )
                            )
                            eskf.update_zupt(sigma_vel=sigma_rot_zupt, chi2_mult=100.0)
                            if Q_list:
                                Q_list[-1][StateIndex.VEL, StateIndex.VEL] += ((2.5 * sigma_rot_zupt) ** 2) * np.eye(3)
                        elif v_odo_w is not None and not is_odo_froz and q_motion > 0.0:
                            inv_w_trust_sq = compute_odo_trust_covariance_scale(w_trust, w_curr)
                            if R_vio_odo is not None:
                                # Loosely-coupled ESKF velocity update with kinematic consistency covariance
                                # Vertical axis Z is anchored by IMU gravity & dToF floor distance; shrink unobservable
                                # ARCore vertical velocity drift toward zero when inconsistent with IMU kinematics.
                                e_dv_z = abs(float(v_odo_w[2] - v_imu_prop[2]))
                                y_v = (v_odo_w - eskf.state.v).astype(np.float64)
                                H_v = np.zeros((3, StateIndex.DIM), dtype=np.float64)
                                H_v[:, StateIndex.VEL] = np.eye(3)
                                sigma_v = float(
                                    sigma_v_base
                                    * np.sqrt(1.0 + ((e_dv / sigma_kin) ** 2) + (12.0 / (n_flow + 1.0)))
                                )
                                sigma_vz = float(
                                    sigma_v
                                    * np.sqrt(
                                        1.0
                                        + ((float(v_odo_w[2]) / 0.15) ** 2)
                                        + ((e_dv_z / max(sigma_kin, 0.05)) ** 2)
                                    )
                                )
                                R_v = np.diag(
                                    [
                                        (sigma_v ** 2) * inv_w_trust_sq,
                                        (sigma_v ** 2) * inv_w_trust_sq,
                                        (sigma_vz ** 2) * inv_w_trust_sq,
                                    ]
                                ).astype(np.float64)
                                eskf.update_measurement(y_v, H_v, R_v, chi2_mult=3.0)
                            else:
                                v_norm = float(np.linalg.norm(eskf.state.v))
                                if v_norm > 1e-4 and s_odo > 1e-4:
                                    alpha_v = 0.5 * q_motion
                                    target_speed = (1.0 - alpha_v) * v_norm + alpha_v * min(s_odo, 2.0)
                                    v_target_odo = (eskf.state.v / v_norm) * target_speed
                                    H_v = np.zeros((3, StateIndex.DIM), dtype=np.float64)
                                    H_v[:, StateIndex.VEL] = np.eye(3)
                                    R_v_soft = (0.08 ** 2) * inv_w_trust_sq * np.eye(3, dtype=np.float64)
                                    eskf.update_measurement(v_target_odo - eskf.state.v, H_v, R_v_soft, chi2_mult=1e6)
                        elif odo_times is None and du_med is not None and len(camera_snapshots) > 0:
                            # Anchor 3D translational velocity from derotated optical flow + SPAD LiDAR depth
                            dt_cam = max(0.015, ts - camera_snapshots[-1]["timestamp"])
                            z_med = float(spad_depth_p90) if (spad_depth_p90 is not None and spad_depth_p90 > 0.2) else 1.5
                            if spad_is_fresh:
                                d_arr = np.asarray(latest_spad_depth, dtype=np.float64).ravel()
                                d_val = d_arr[(d_arr >= 0.20) & (d_arr <= 5.0) & np.isfinite(d_arr)]
                                if d_val.size >= 4:
                                    z_med = float(np.median(d_val))
                            vc_x = -float(du_med[0]) / max(float(K[0, 0]), 1.0) * z_med / dt_cam
                            vc_y = -float(du_med[1]) / max(float(K[1, 1]), 1.0) * z_med / dt_cam
                            v_flow_w = R_wc_now @ np.array([vc_x, vc_y, 0.0], dtype=np.float64)
                            s_flow = float(np.linalg.norm(v_flow_w))
                            if s_flow > 0.35 and s_flow > 1e-6:
                                v_flow_w *= (0.35 / s_flow)
                            v_target_flow = np.array(
                                [
                                    0.35 * float(eskf.state.v[0]) + 0.65 * float(v_flow_w[0]),
                                    0.35 * float(eskf.state.v[1]) + 0.65 * float(v_flow_w[1]),
                                    float(
                                        np.clip(
                                            0.35 * float(eskf.state.v[2]) + 0.65 * float(v_flow_w[2]),
                                            -0.50,
                                            0.50,
                                        )
                                    ),
                                ],
                                dtype=np.float64,
                            )
                            np.subtract(v_target_flow, eskf.state.v, out=y_vel3)
                            eskf.update_measurement(
                                y_vel3, H_vel3, R_flow_soft, chi2_mult=1e6
                            )

                        # Keyframe / PGO Node selection & Loop Candidate detection
                        P_zz_now = float(np.dot(eskf.S_P[2, :], eskf.S_P[2, :]))
                        q_kin = float(
                            (1.0 / (1.0 + ((e_dv / max(sigma_kin, 1e-6)) ** 2)))
                            * min(1.0, float(n_flow) / 12.0)
                        )
                        snap_idx = len(camera_snapshots)
                        is_first_camera = (len(pgo_node_ids) == 0)
                        is_node = False
                        if is_first_camera:
                            is_node = True
                        else:
                            delta_p = float(np.linalg.norm(p_wc_now - last_node_p_wc))
                            R_rel = last_node_R_wc.T @ R_wc_now
                            angle_diff = float(np.linalg.norm(so3_log(R_rel)))
                            delta_theta_deg = float(np.rad2deg(angle_diff))
                            frames_since_last_node += 1
                            if delta_p >= 0.08 or delta_theta_deg >= 8.0 or frames_since_last_node >= 12:
                                is_node = True

                        if is_node:
                            node_id = len(pgo_node_ids)
                            pgo.add_node(node_id, R_wc_now, p_wc_now)
                            pgo_node_ids.append(node_id)
                            pgo_nodes_meta.append({
                                "node_id": node_id,
                                "timestamp": ts,
                                "frame_id": frame_id,
                                "snap_idx": snap_idx,
                                "P_zz": P_zz_now,
                                "o_node": float(o_spad),
                                "q_kin": float(q_kin),
                            })
                            last_node_R_wc = R_wc_now.copy()
                            last_node_p_wc = p_wc_now.copy()
                            last_node_P_zz = P_zz_now
                            frames_since_last_node = 0

                            p_c, uv = track_map.camera_points_for_loop(R_wc_now, p_wc_now, eskf.state.sl)
                            pts_2d = uv.reshape(-1, 2) if len(uv) > 0 else np.empty((0, 2), dtype=float)
                            descriptors = None
                            is_real_orb = False
                            node_gray = fres.gray
                            if node_gray is None:
                                img_src = event.data.get("image") if event.data.get("image") is not None else event.data.get("image_path")
                                node_gray = decode_gray(img_src)
                            if cv2 is not None and isinstance(node_gray, np.ndarray) and node_gray.size > 0:
                                h_g, w_g = node_gray.shape[:2]
                                border = 16
                                orb = orb_detector if orb_detector is not None else cv2.ORB_create()

                                # Extract ORB descriptors on KLT 3D landmarks and augment with dense ORB + SPAD 3D points
                                klt_descs = None
                                klt_2d = np.empty((0, 2), dtype=float)
                                klt_3d = np.empty((0, 3), dtype=float)
                                if len(p_c) >= 8:
                                    valid_m = (
                                        (pts_2d[:, 0] >= border)
                                        & (pts_2d[:, 0] < w_g - border)
                                        & (pts_2d[:, 1] >= border)
                                        & (pts_2d[:, 1] < h_g - border)
                                    )
                                    if np.count_nonzero(valid_m) >= 8:
                                        sub_pts_2d = pts_2d[valid_m]
                                        sub_p_c = p_c[valid_m]
                                        try:
                                            cv_kps = [
                                                cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=31)
                                                for pt in sub_pts_2d
                                            ]
                                            kps_out, descs_out = orb.compute(node_gray, cv_kps)
                                            if descs_out is not None and len(descs_out) >= 8:
                                                out_coords = np.array([[k.pt[0], k.pt[1]] for k in kps_out])
                                                dxy = sub_pts_2d[:, None, :] - out_coords[None, :, :]
                                                d2 = dxy[..., 0] * dxy[..., 0] + dxy[..., 1] * dxy[..., 1]
                                                matched_sub = np.argmin(d2, axis=0)
                                                klt_descs = descs_out
                                                klt_2d = sub_pts_2d[matched_sub]
                                                klt_3d = sub_p_c[matched_sub]
                                                is_real_orb = True
                                        except Exception:
                                            klt_descs = None

                                try:
                                    cv_kps_all, descs_all = orb.detectAndCompute(node_gray, None)
                                    if descs_all is not None and len(descs_all) >= 12:
                                        det_2d = np.array([[k.pt[0], k.pt[1]] for k in cv_kps_all], dtype=float)
                                        det_3d = np.zeros((len(det_2d), 3), dtype=np.float64)
                                        if klt_descs is not None and len(klt_2d) > 0:
                                            pts_2d = np.vstack([klt_2d, det_2d])
                                            p_c = np.vstack([klt_3d, det_3d])
                                            descriptors = np.vstack([klt_descs, descs_all])
                                        else:
                                            pts_2d = det_2d
                                            p_c = det_3d
                                            descriptors = descs_all
                                        is_real_orb = True
                                    elif klt_descs is not None:
                                        pts_2d = klt_2d
                                        p_c = klt_3d
                                        descriptors = klt_descs
                                except Exception:
                                    if klt_descs is not None:
                                        pts_2d = klt_2d
                                        p_c = klt_3d
                                        descriptors = klt_descs
                            del node_gray

                            # Associate SPAD LiDAR depth for any keypoint lacking 3D depth
                            if is_real_orb and spad_is_fresh and len(pts_2d) >= 12:
                                depth_grid = np.asarray(latest_spad_depth, dtype=np.float64)
                                has_remap_kf = bool(flip_h or flip_v or (rot_deg != 0))
                                if has_remap_kf:
                                    depth_grid = remap_lidar_zones_to_camera_frame(
                                        depth_grid, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                    )
                                if depth_grid.ndim == 2:
                                    hg_s, wg_s = depth_grid.shape
                                    T_cl_curr = (
                                        T_cam_spad_eff
                                        if (has_remap_kf and T_cam_spad_eff is not None)
                                        else (T_lidar_camera if T_lidar_camera is not None else T_cam_spad_eff)
                                    )
                                    R_lc_eff = (
                                        T_cl_curr[:3, :3].T
                                        if T_cl_curr is not None
                                        else np.eye(3, dtype=np.float64)
                                    )
                                    xc = (pts_2d[:, 0] - K[0, 2]) / K[0, 0]
                                    yc = (pts_2d[:, 1] - K[1, 2]) / K[1, 1]
                                    rays_c = np.column_stack([xc, yc, np.ones_like(xc)])
                                    rays_l = (R_lc_eff @ rays_c.T).T
                                    step_rad_x = np.deg2rad(45.0 / float(wg_s))
                                    step_rad_y = np.deg2rad(45.0 / float(hg_s))
                                    zl_safe = np.where(rays_l[:, 2] > 1e-6, rays_l[:, 2], 1.0)
                                    gx_fl = np.arctan2(rays_l[:, 0], zl_safe) / step_rad_x + (float(wg_s) / 2.0)
                                    gy_fl = np.arctan2(rays_l[:, 1], zl_safe) / step_rad_y + (float(hg_s) / 2.0)
                                    in_cone = (
                                        (rays_l[:, 2] > 1e-6)
                                        & (gx_fl >= 0)
                                        & (gx_fl < wg_s)
                                        & (gy_fl >= 0)
                                        & (gy_fl < hg_s)
                                    )
                                    gx = np.clip(np.floor(gx_fl).astype(int), 0, wg_s - 1)
                                    gy = np.clip(np.floor(gy_fl).astype(int), 0, hg_s - 1)
                                    depth_vals = depth_grid[gy, gx]
                                    if p_c is None or len(p_c) != len(pts_2d):
                                        p_c = np.zeros((len(pts_2d), 3), dtype=np.float64)
                                    need_z = p_c[:, 2] <= 0.05
                                    val_m = (
                                        need_z
                                        & in_cone
                                        & (depth_vals >= 0.20)
                                        & (depth_vals <= 4.0)
                                        & np.isfinite(depth_vals)
                                    )
                                    if np.count_nonzero(val_m) >= 8:
                                        zv = depth_vals[val_m]
                                        uv_val = pts_2d[val_m]
                                        p_c[val_m, 2] = zv
                                        p_c[val_m, 0] = (uv_val[:, 0] - K[0, 2]) * zv / K[0, 0]
                                        p_c[val_m, 1] = (uv_val[:, 1] - K[1, 2]) * zv / K[1, 1]
                                    has_valid_z = p_c[:, 2] > 0.05
                                    if (
                                        descriptors is not None
                                        and len(descriptors) == len(pts_2d)
                                        and np.count_nonzero(has_valid_z) >= 8
                                    ):
                                        pts_2d = pts_2d[has_valid_z]
                                        p_c = p_c[has_valid_z]
                                        descriptors = descriptors[has_valid_z]

                            if not is_real_orb and len(pts_2d) > 0:
                                num_pts = len(pts_2d)
                                descriptors = np.zeros((num_pts, 32), dtype=np.uint8)
                                for idx_pt, pt in enumerate(pts_2d):
                                    seed = int(abs(pt[0] * 1000 + pt[1] * 10 + node_id * 37) % 255)
                                    descriptors[idx_pt, :] = np.uint8((np.arange(32) + seed) % 256)

                            if descriptors is not None and len(descriptors) > 0:
                                view_dir_now = R_wc_now[:, 2].copy()
                                loop_detector.add_keyframe(
                                    node_id,
                                    descriptors,
                                    p_c,
                                    K,
                                    kps_2d=pts_2d,
                                    position_w=p_wc_now,
                                    view_dir_w=view_dir_now,
                                )

                                # Loop detection check ONLY when real ORB descriptors were extracted
                                if is_real_orb and node_id >= loop_detector.min_kf_diff:
                                    match = loop_detector.detect_loop(
                                        node_id,
                                        descriptors,
                                        pts_2d,
                                        K,
                                        query_position_w=p_wc_now,
                                        query_view_dir_w=view_dir_now,
                                    )
                                    if match is not None:
                                        past_node_id, query_node_id, R_loop, t_loop, inliers = match
                                        if past_node_id in pgo.nodes and query_node_id in pgo.nodes:
                                            R_i, p_i = pgo.nodes[past_node_id]
                                            R_j, p_j = pgo.nodes[query_node_id]
                                            R_rel = R_i.T @ R_j
                                            t_rel = R_i.T @ (p_j - p_i)
                                            t_err = float(np.linalg.norm(t_loop - t_rel))
                                            cos_ang = float(np.clip((np.trace(R_rel.T @ R_loop) - 1.0) / 2.0, -1.0, 1.0))
                                            ang_deg = float(np.degrees(np.arccos(cos_ang)))
                                            loop_rot_deg = float(np.degrees(np.linalg.norm(so3_log(R_loop))))
                                            # Gravity-up vector consistency between camera i and camera j (immune to yaw drift)
                                            u_i = R_i[2, :]
                                            u_j_in_i = R_loop @ R_j[2, :]
                                            cos_grav = float(np.clip(np.dot(u_i, u_j_in_i), -1.0, 1.0))
                                            grav_ang_deg = float(np.degrees(np.arccos(cos_grav)))

                                            d_odo_loop = None
                                            ang_deg_odo = None
                                            is_unit_t = (abs(float(np.linalg.norm(t_loop)) - 1.0) < 1e-3)
                                            if odo_times is not None and len(odo_times) > 1:
                                                t_past = pgo_nodes_meta[past_node_id]["timestamp"]
                                                t_query = pgo_nodes_meta[query_node_id]["timestamp"]
                                                idx_p = _nearest_odo_idx(odo_times, t_past)
                                                idx_q = _nearest_odo_idx(odo_times, t_query)
                                                d_odo_loop = float(np.linalg.norm(odo_pos[idx_q] - odo_pos[idx_p]))

                                                if odo_rots is not None and len(odo_rots) > max(idx_p, idx_q):
                                                    R_rel_odo = odo_rots[idx_p].T @ odo_rots[idx_q]
                                                    T_cv_gl = np.diag([1.0, -1.0, -1.0])
                                                    R_loop_gl = T_cv_gl @ R_loop @ T_cv_gl
                                                    cos_ang_odo = float(np.clip((np.trace(R_rel_odo.T @ R_loop_gl) - 1.0) / 2.0, -1.0, 1.0))
                                                    ang_deg_odo = float(np.degrees(np.arccos(cos_ang_odo)))

                                                # If t_loop was unit norm from 2D Essential matrix, scale by ARCore distance
                                                if is_unit_t:
                                                    t_loop = t_loop * d_odo_loop

                                            t_norm = float(np.linalg.norm(t_loop))
                                            match_info = getattr(loop_detector, "last_match_info", {}) or {}
                                            used_pnp = bool(match_info.get("used_pnp", not is_unit_t))
                                            inlier_ratio = float(match_info.get("inlier_ratio", 0.0))
                                            spread_ok = bool(match_info.get("spread_ok", False))
                                            pnp_frustum_max = float(match_info.get("frustum_baseline_max", 0.80))
                                            loop_t_norm_max = max(
                                                float(r_bound),
                                                (float(span_odo) * 1.2) if (span_odo is not None and np.isfinite(span_odo)) else float(r_bound),
                                                pnp_frustum_max if used_pnp else 0.0,
                                            )
                                            eff_ang_deg = min(ang_deg, ang_deg_odo) if ang_deg_odo is not None else ang_deg
                                            MIN_PNP_POINTS = 4
                                            is_strong_pnp = (
                                                not is_unit_t
                                                and used_pnp
                                                and spread_ok
                                                and inliers >= 7 * MIN_PNP_POINTS
                                                and inlier_ratio >= 0.35
                                                and t_norm <= pnp_frustum_max
                                                and grav_ang_deg <= 12.0
                                            )
                                            if is_strong_pnp:
                                                eff_ang_deg = min(eff_ang_deg, loop_rot_deg)
                                            logger.info("LOOP CANDIDATE: %d -> %d, inliers=%d, t_norm=%.3f, max=%.3f, t_err=%.3f, ang_deg=%.2f, eff_ang=%.2f", past_node_id, query_node_id, inliers, t_norm, loop_t_norm_max, t_err, ang_deg, eff_ang_deg)
                                            # Physical room bound: adaptively bounded by scan odometry scale
                                            # Strict angular consistency: reject any match with eff_ang_deg > 35.0 deg to prevent false matches across opposite/orthogonal walls
                                            if t_norm <= loop_t_norm_max and eff_ang_deg <= 35.0:
                                                kf_diff = abs(query_node_id - past_node_id)
                                                max_allowed_t_err = min(0.8, 0.4 + 0.015 * kf_diff)

                                                if d_odo_loop is not None:
                                                    odo_diff = abs(d_odo_loop - t_norm)
                                                    logger.info("LOOP ODO DEBUG: %d -> %d, inliers=%d, ang=%.2f, d_odo=%.3f, t_norm=%.3f, diff=%.3f", past_node_id, query_node_id, inliers, eff_ang_deg, d_odo_loop, t_norm, odo_diff)
                                                    is_valid_loop = (
                                                        not is_unit_t
                                                        and (
                                                            is_strong_pnp
                                                            or (d_odo_loop <= 0.45 and inliers >= 15 and odo_diff <= 0.25)
                                                            or (d_odo_loop <= 0.35 and inliers >= 12 and odo_diff <= 0.20)
                                                            or (d_odo_loop <= 0.50 and inliers >= 20 and odo_diff <= 0.25)
                                                        )
                                                    )
                                                else:
                                                    is_consistent = (t_err <= max_allowed_t_err)
                                                    is_strong = (inliers >= 20 and t_norm <= 0.45)
                                                    is_valid_loop = not is_unit_t and (is_consistent or is_strong or is_strong_pnp)

                                                if is_valid_loop:
                                                    info_w = min(20.0, max(5.0, float(inliers) / 2.0))
                                                    info_t = min(50.0, max(10.0, float(inliers)))
                                                    Omega_loop = np.diag([info_t, info_t, info_t, info_w, info_w, info_w])
                                                    online_loop_edges.append({
                                                        "i": int(past_node_id),
                                                        "j": int(query_node_id),
                                                        "R_loop": R_loop.copy(),
                                                        "t_loop": t_loop.copy(),
                                                        "inliers": int(inliers),
                                                        "eff_ang_deg": float(eff_ang_deg),
                                                        "t_norm": float(t_norm),
                                                        "information": Omega_loop,
                                                    })

                        imu_dv_world[:] = 0.0
                        imu_adyn_sq_sum = 0.0
                        imu_adyn_count = 0
                        v_eskf_prev_cam = eskf.state.v.copy()
                        if len(forward_states) > 0:
                            forward_states[-1] = _copy_state(eskf.state)
                            S_P_list[-1] = eskf.S_P.copy()

                        camera_snapshots.append({
                            "timestamp": ts,
                            "frame_id": frame_id,
                            "image_path": event.data.get("image_path"),
                            "device_timestamp_ns": event.data.get("device_timestamp_ns", int(round(ts * 1e9))),
                            "T_wb": (eskf.state.R.copy(), eskf.state.p.copy()),
                            "state_idx": max(0, len(forward_states) - 1),
                            "spad_depth": latest_spad_depth.copy() if spad_is_fresh else None,
                            "P_zz": float(np.dot(eskf.S_P[2, :], eskf.S_P[2, :])),
                            "q_kin": float(q_kin),
                        })

                        last_fres_gray = fres.gray
                        fres.gray = None
                        del fres
        finally:
            pipeline.stop()
        timings["frontend"] = pipeline.compute_time_s
        del pipeline, cam_frames

        # Ensure last camera frame is added as a PGO node if not already
        if camera_snapshots and pgo_nodes_meta:
            last_snap_idx = len(camera_snapshots) - 1
            if pgo_nodes_meta[-1]["snap_idx"] != last_snap_idx:
                last_snap = camera_snapshots[last_snap_idx]
                R_wb_last, p_wb_last = last_snap["T_wb"]
                T_wb_last = np.eye(4)
                T_wb_last[:3, :3] = R_wb_last
                T_wb_last[:3, 3] = p_wb_last
                T_wc_last = T_wb_last @ T_bc
                R_wc_last = T_wc_last[:3, :3]
                p_wc_last = T_wc_last[:3, 3]
                P_zz_last = float(last_snap.get("P_zz", float(np.dot(eskf.S_P[2, :], eskf.S_P[2, :]))))
                q_kin_last = float(last_snap.get("q_kin", q_kin))

                node_id = len(pgo_node_ids)
                pgo.add_node(node_id, R_wc_last, p_wc_last)
                pgo_node_ids.append(node_id)
                pgo_nodes_meta.append({
                    "node_id": node_id,
                    "timestamp": last_snap["timestamp"],
                    "frame_id": last_snap["frame_id"],
                    "snap_idx": last_snap_idx,
                    "P_zz": P_zz_last,
                    "o_node": float(o_spad),
                    "q_kin": float(q_kin_last),
                })

                # Register last node in loop_detector for loop closure
                if node_id not in loop_detector.db:
                    try:
                        last_gray = last_fres_gray
                        if last_gray is None:
                            last_img_src = last_snap.get("image") or last_snap.get("image_path")
                            if last_img_src is None and rgb_images:
                                last_img_src = rgb_images[-1]
                            last_gray = decode_gray(last_img_src)
                        if last_gray is not None and last_gray.size > 0:
                            orb = orb_detector if orb_detector is not None else cv2.ORB_create()
                            cv_kps, descs_out = orb.detectAndCompute(last_gray, None)
                            if descs_out is not None and len(descs_out) >= 12:
                                pts_2d_l = np.array([[k.pt[0], k.pt[1]] for k in cv_kps], dtype=float)
                                p_c_last = np.empty((0, 3), dtype=float)
                                last_spad_grid = last_snap.get("spad_depth")
                                if last_spad_grid is not None:
                                    depth_grid = np.asarray(last_spad_grid, dtype=np.float64)
                                    if bool(flip_h or flip_v or (rot_deg != 0)):
                                        depth_grid = remap_lidar_zones_to_camera_frame(
                                            depth_grid, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                        )
                                    if depth_grid.ndim == 2:
                                        hg_s, wg_s = depth_grid.shape
                                        has_remap_l = bool(flip_h or flip_v or (rot_deg != 0))
                                        T_cl_curr = T_cam_spad_eff if (has_remap_l and T_cam_spad_eff is not None) else (T_lidar_camera if T_lidar_camera is not None else T_cam_spad_eff)
                                        R_lc_eff = T_cl_curr[:3, :3].T if T_cl_curr is not None else np.eye(3, dtype=np.float64)
                                        xc = (pts_2d_l[:, 0] - K[0, 2]) / K[0, 0]
                                        yc = (pts_2d_l[:, 1] - K[1, 2]) / K[1, 1]
                                        rays_c = np.column_stack([xc, yc, np.ones_like(xc)])
                                        rays_l = (R_lc_eff @ rays_c.T).T
                                        step_rad_x = np.deg2rad(45.0 / float(wg_s))
                                        step_rad_y = np.deg2rad(45.0 / float(hg_s))
                                        zl_safe = np.where(rays_l[:, 2] > 1e-6, rays_l[:, 2], 1.0)
                                        gx_fl = np.arctan2(rays_l[:, 0], zl_safe) / step_rad_x + (float(wg_s) / 2.0)
                                        gy_fl = np.arctan2(rays_l[:, 1], zl_safe) / step_rad_y + (float(hg_s) / 2.0)
                                        in_cone = (rays_l[:, 2] > 1e-6) & (gx_fl >= 0) & (gx_fl < wg_s) & (gy_fl >= 0) & (gy_fl < hg_s)
                                        gx = np.clip(np.floor(gx_fl).astype(int), 0, wg_s - 1)
                                        gy = np.clip(np.floor(gy_fl).astype(int), 0, hg_s - 1)
                                        depth_vals = depth_grid[gy, gx]
                                        val_m = in_cone & (depth_vals >= 0.20) & (depth_vals <= 4.0) & np.isfinite(depth_vals)
                                        if np.count_nonzero(val_m) >= 8:
                                            zv = depth_vals[val_m]
                                            uv_val = pts_2d_l[val_m]
                                            p_c_last = np.zeros((len(uv_val), 3), dtype=np.float64)
                                            p_c_last[:, 2] = zv
                                            p_c_last[:, 0] = (uv_val[:, 0] - K[0, 2]) * zv / K[0, 0]
                                            p_c_last[:, 1] = (uv_val[:, 1] - K[1, 2]) * zv / K[1, 1]
                                            descs_out = descs_out[val_m]
                                            pts_2d_l = uv_val
                                loop_detector.add_keyframe(
                                    node_id,
                                    descs_out,
                                    p_c_last,
                                    K,
                                    kps_2d=pts_2d_l,
                                    position_w=p_wc_last,
                                    view_dir_w=R_wc_last[:, 2].copy(),
                                )
                    except Exception:
                        pass
        last_fres_gray = None

        del sorted_events
        gc.collect()

        # Backward RTS Smoothing (executed BEFORE PGO node/edge construction & loop pairing)
        t_rts0 = time.perf_counter()
        if len(forward_states) > 1:
            smoothed_states, _ = smoother.smooth_trajectory(
                forward_states,
                S_P_list,
                F_list,
                Q_list=Q_list,
                pred_states=pred_states,
                compute_covariances=False,
                in_place=True,
            )
        else:
            smoothed_states = forward_states
        timings["rts"] = time.perf_counter() - t_rts0

        if camera_snapshots and smoothed_states:
            for snap in camera_snapshots:
                s_idx = snap.get("state_idx")
                if s_idx is not None and 0 <= s_idx < len(smoothed_states):
                    st = smoothed_states[s_idx]
                    snap["T_wb"] = (st.R.copy(), st.p.copy())

        del forward_states, S_P_list, F_list, pred_states, Q_list
        gc.collect()

        R_filter = np.empty((0, 3, 3), dtype=np.float64)
        t_filter = np.empty((0, 3), dtype=np.float64)
        camera_times = np.empty(0, dtype=np.float64)
        pgo = PoseGraphOptimizer()
        if camera_snapshots:
            n_snaps = len(camera_snapshots)
            R_filter = np.zeros((n_snaps, 3, 3), dtype=np.float64)
            t_filter = np.zeros((n_snaps, 3), dtype=np.float64)
            camera_times = np.array([snap["timestamp"] for snap in camera_snapshots], dtype=np.float64)

            for idx, snap in enumerate(camera_snapshots):
                R_s, p_s = snap["T_wb"]
                T_wb = np.eye(4)
                T_wb[:3, :3] = R_s
                T_wb[:3, 3] = p_s
                T_wc = T_wb @ T_bc
                R_filter[idx] = T_wc[:3, :3]
                t_filter[idx] = T_wc[:3, 3]
                t_filter[idx, 2] = float(np.clip(t_filter[idx, 2], -z_bound, z_bound))

            # Construct PGO nodes and sequential odometry edges AFTER RTS smoothing
            if pgo_nodes_meta:
                for idx_m, meta in enumerate(pgo_nodes_meta):
                    nid = int(meta["node_id"])
                    s_idx = int(meta["snap_idx"])
                    R_curr = R_filter[s_idx].copy()
                    p_curr = t_filter[s_idx].copy()
                    pgo.add_node(nid, R_curr, p_curr)
                    if idx_m > 0:
                        prev_meta = pgo_nodes_meta[idx_m - 1]
                        prev_nid = int(prev_meta["node_id"])
                        prev_s_idx = int(prev_meta["snap_idx"])
                        R_prev = R_filter[prev_s_idx]
                        p_prev = t_filter[prev_s_idx]
                        R_rel_meas = R_prev.T @ R_curr
                        t_rel_meas = R_prev.T @ (p_curr - p_prev)
                        o_node_m = float(meta.get("o_node", o_spad))
                        q_kin_m = float(meta.get("q_kin", 1.0))
                        P_zz_prev = float(prev_meta.get("P_zz", 0.0))
                        P_zz_curr = float(meta.get("P_zz", 0.0))
                        dz_ref = float(p_curr[2] - p_prev[2])
                        sigma_dz = float(max(3.0 * np.sqrt(max(0.0, P_zz_prev + P_zz_curr)), 0.08))
                        t_prev = float(prev_meta["timestamp"])
                        t_curr = float(meta["timestamp"])
                        dt_seg = max(1e-3, t_curr - t_prev)
                        if odo_times is not None and len(odo_times) > 1:
                            idx_p = _nearest_odo_idx(odo_times, t_prev)
                            idx_c = _nearest_odo_idx(odo_times, t_curr)
                            dp_raw = odo_pos[idx_c] - odo_pos[idx_p]
                            dp_raw_w = (R_vio_odo @ dp_raw) if R_vio_odo is not None else dp_raw
                            d_raw_norm = float(np.linalg.norm(dp_raw_w))
                            s_seg = float(d_raw_norm / max(dt_seg, 0.005))
                            seg_has_froz = bool(
                                odo_frozen is not None
                                and np.any(
                                    odo_frozen[min(idx_p, idx_c) : max(idx_p, idx_c) + 1] != 0
                                )
                            )
                            if s_seg > 2.5 or dt_seg < 0.005 or d_raw_norm > 0.50:
                                q_seg = 0.0
                            elif seg_has_froz and d_raw_norm < 1e-4:
                                q_seg = 0.0
                            else:
                                q_seg = float(np.clip(1.0 - max(0.0, s_seg - 1.2), 0.0, 1.0))
                                if seg_has_froz:
                                    q_seg *= 0.35

                            w_odo = float(np.clip(0.80 - 0.20 * o_node_m, 0.35, 0.85)) * q_seg * q_kin_m
                            if w_odo > 0.0:
                                if R_vio_odo is not None:
                                    dp_w_odo = R_vio_odo @ dp_raw
                                    t_rel_odo = R_prev.T @ dp_w_odo
                                    t_rel_meas = (1.0 - w_odo) * t_rel_meas + w_odo * t_rel_odo
                                else:
                                    d_odo = float(np.linalg.norm(dp_raw))
                                    meas_norm = float(np.linalg.norm(t_rel_meas))
                                    if meas_norm > 1e-4 and d_odo > 1e-4:
                                        d_eff = (1.0 - w_odo) * meas_norm + w_odo * d_odo
                                        t_rel_meas = (t_rel_meas / meas_norm) * d_eff
                            meas_norm = float(np.linalg.norm(t_rel_meas))
                            max_step = min(0.35, max(1.2 * d_raw_norm, 0.10 * dt_seg)) if q_seg > 0.0 else 0.15
                            if meas_norm > max_step and meas_norm > 1e-4:
                                t_rel_meas = t_rel_meas * (max_step / meas_norm)
                            dp_w = R_prev @ t_rel_meas
                            dp_w[2] = float(np.clip(dp_w[2], dz_ref - sigma_dz, dz_ref + sigma_dz))
                            t_rel_meas = R_prev.T @ dp_w
                        else:
                            meas_norm = float(np.linalg.norm(t_rel_meas))
                            max_step = min(0.20, max(0.05, 0.30 * dt_seg))
                            if meas_norm > max_step and meas_norm > 1e-4:
                                t_rel_meas = t_rel_meas * (max_step / meas_norm)
                            dp_w = R_prev @ t_rel_meas
                            dp_w[2] = float(np.clip(dp_w[2], dz_ref - sigma_dz, dz_ref + sigma_dz))
                            t_rel_meas = R_prev.T @ dp_w

                        info_trans = min(50.0, 10.0 + 40.0 * o_node_m) * max(0.20, q_kin_m)
                        info_rot = 10.0
                        pgo.add_odometry_edge(
                            prev_nid,
                            nid,
                            R_rel_meas,
                            t_rel_meas,
                            information=np.diag([info_trans, info_trans, info_trans, info_rot, info_rot, info_rot]),
                        )

                for le in online_loop_edges:
                    past_node_id = le["i"]
                    query_node_id = le["j"]
                    if past_node_id in pgo.nodes and query_node_id in pgo.nodes:
                        R_i, p_i = pgo.nodes[past_node_id]
                        _, p_j = pgo.nodes[query_node_id]
                        P_zz_i = float(pgo_nodes_meta[past_node_id].get("P_zz", 0.0)) if past_node_id < len(pgo_nodes_meta) else 0.0
                        P_zz_j = float(pgo_nodes_meta[query_node_id].get("P_zz", 0.0)) if query_node_id < len(pgo_nodes_meta) else 0.0
                        dz_ref_loop = float(p_j[2] - p_i[2])
                        sigma_dz_loop = float(max(3.0 * np.sqrt(max(0.0, P_zz_i + P_zz_j)), 0.08))
                        t_loop = le["t_loop"].copy()
                        dp_w_loop = R_i @ t_loop
                        dp_w_loop[2] = float(np.clip(dp_w_loop[2], dz_ref_loop - sigma_dz_loop, dz_ref_loop + sigma_dz_loop))
                        t_loop = R_i.T @ dp_w_loop
                        logger.info(
                            "LOOP EDGE ADDED: %d -> %d, inliers=%d, ang_deg=%.2f, t_norm=%.3f",
                            past_node_id,
                            query_node_id,
                            le["inliers"],
                            le["eff_ang_deg"],
                            le["t_norm"],
                        )
                        pgo.add_loop_edge(
                            past_node_id,
                            query_node_id,
                            le["R_loop"],
                            t_loop,
                            information=le["information"],
                        )

            if 0 in pgo.nodes:
                pgo.prior_pose_0 = (pgo.nodes[0][0].copy(), pgo.nodes[0][1].copy())

        # Check start-to-end direct loop pairing if zero parallax at start/end prevented open-loop detection
        if len(pgo_nodes_meta) >= 10:
            t_start = pgo_nodes_meta[0]["timestamp"]
            t_end = pgo_nodes_meta[-1]["timestamp"]
            start_end_loop_count = 0
            for (i, j, *_) in pgo.edges:
                if abs(j - i) > 1:
                    ti = pgo_nodes_meta[i]["timestamp"] if i < len(pgo_nodes_meta) else t_start
                    tj = pgo_nodes_meta[j]["timestamp"] if j < len(pgo_nodes_meta) else t_end
                    if (ti <= t_start + 15.0 and tj >= t_end - 10.0) or (tj <= t_start + 15.0 and ti >= t_end - 10.0):
                        start_end_loop_count += 1

            if start_end_loop_count < 2:
                early_nodes = [m for m in pgo_nodes_meta if m["timestamp"] <= t_start + 20.0 or m["node_id"] <= 20]
                late_nodes = [m for m in pgo_nodes_meta if m["timestamp"] >= t_end - 15.0 or m["node_id"] >= len(pgo_nodes_meta) - 15]
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                orb_se = orb_detector if orb_detector is not None else cv2.ORB_create(nfeatures=250, scaleFactor=1.2, nlevels=8)
                se_matches = []
                node_features_cache: dict[int, tuple[Any, Any, Any]] = {}

                def _get_node_features(meta_node):
                    nid = meta_node["node_id"]
                    if nid in node_features_cache:
                        return node_features_cache[nid]

                    desc = None
                    kps2d = None
                    kps3d = None
                    cached_feat = loop_detector.get_cached_features(nid)
                    if isinstance(cached_feat, dict):
                        desc = cached_feat.get("descriptors")
                        kps2d = cached_feat.get("kps_2d")
                        kps3d = cached_feat.get("kps_3d")
                    elif isinstance(cached_feat, tuple) and len(cached_feat) == 3:
                        desc, kps2d, kps3d = cached_feat
                    if desc is not None and kps2d is not None and kps3d is not None and len(kps3d) == len(desc) and np.count_nonzero(kps3d[:, 2] > 0.05) >= 8:
                        node_features_cache[nid] = (desc, kps2d, kps3d)
                        return desc, kps2d, kps3d

                    s_idx = meta_node.get("snap_idx", 0)
                    img_src = None
                    if s_idx < len(camera_snapshots):
                        snap = camera_snapshots[s_idx]
                        img_src = snap.get("image_path") or snap.get("image")
                    if img_src is None and rgb_images and s_idx < len(rgb_images):
                        img_src = rgb_images[s_idx]

                    if (desc is None or kps2d is None) and img_src is not None:
                        gray = decode_gray(img_src)
                        if gray is not None and gray.size > 0:
                            cv_kps, desc_out = orb_se.detectAndCompute(gray, None)
                            if desc_out is not None and len(desc_out) >= 15:
                                kps2d = np.array([[k.pt[0], k.pt[1]] for k in cv_kps], dtype=float)
                                desc = desc_out

                    # Associate SPAD LiDAR depth
                    if desc is not None and kps2d is not None:
                        spad_src = None
                        if camera_snapshots:
                            for offset in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8]:
                                o_idx = s_idx + offset
                                if 0 <= o_idx < len(camera_snapshots) and camera_snapshots[o_idx].get("spad_depth") is not None:
                                    cand_spad = np.asarray(camera_snapshots[o_idx]["spad_depth"], dtype=np.float64)
                                    val_cnt = np.count_nonzero((cand_spad >= 0.20) & (cand_spad <= 4.0) & np.isfinite(cand_spad))
                                    if val_cnt >= 10:
                                        spad_src = cand_spad
                                        break
                        if spad_src is not None and spad_src.ndim == 2:
                            has_remap_se = bool(flip_h or flip_v or (rot_deg != 0))
                            if has_remap_se:
                                spad_src = remap_lidar_zones_to_camera_frame(
                                    spad_src, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg
                                )
                            hg_s, wg_s = spad_src.shape
                            T_cl_curr = T_cam_spad_eff if (has_remap_se and T_cam_spad_eff is not None) else (T_lidar_camera if T_lidar_camera is not None else T_cam_spad_eff)
                            R_lc_eff = T_cl_curr[:3, :3].T if T_cl_curr is not None else np.eye(3, dtype=np.float64)
                            xc = (kps2d[:, 0] - K[0, 2]) / K[0, 0]
                            yc = (kps2d[:, 1] - K[1, 2]) / K[1, 1]
                            rays_c = np.column_stack([xc, yc, np.ones_like(xc)])
                            rays_l = (R_lc_eff @ rays_c.T).T
                            step_rad_x = np.deg2rad(45.0 / float(wg_s))
                            step_rad_y = np.deg2rad(45.0 / float(hg_s))
                            zl_safe = np.where(rays_l[:, 2] > 1e-6, rays_l[:, 2], 1.0)
                            gx_fl = np.arctan2(rays_l[:, 0], zl_safe) / step_rad_x + (float(wg_s) / 2.0)
                            gy_fl = np.arctan2(rays_l[:, 1], zl_safe) / step_rad_y + (float(hg_s) / 2.0)
                            in_cone = (rays_l[:, 2] > 1e-6) & (gx_fl >= 0) & (gx_fl < wg_s) & (gy_fl >= 0) & (gy_fl < hg_s)
                            gx = np.clip(np.floor(gx_fl).astype(int), 0, wg_s - 1)
                            gy = np.clip(np.floor(gy_fl).astype(int), 0, hg_s - 1)
                            dvals = spad_src[gy, gx]
                            val_m = in_cone & (dvals >= 0.20) & (dvals <= 4.0) & np.isfinite(dvals)
                            if np.count_nonzero(val_m) >= 8:
                                kps3d = np.zeros((len(kps2d), 3), dtype=np.float64)
                                zv = dvals[val_m]
                                uv_val = kps2d[val_m]
                                kps3d[val_m, 2] = zv
                                kps3d[val_m, 0] = (uv_val[:, 0] - K[0, 2]) * zv / K[0, 0]
                                kps3d[val_m, 1] = (uv_val[:, 1] - K[1, 2]) * zv / K[1, 1]

                    if kps3d is None:
                        kps3d = np.empty((0, 3), dtype=float)

                    node_features_cache[nid] = (desc, kps2d, kps3d)
                    return desc, kps2d, kps3d

                early_step = max(1, len(early_nodes) // 15)
                sub_early = list(early_nodes[::early_step])
                sub_late = [m for m in late_nodes if m["timestamp"] >= t_end - 4.0 or m["node_id"] >= len(pgo_nodes_meta) - 8]
                if not sub_late:
                    sub_late = list(late_nodes[-8:])
                if early_nodes and early_nodes[0] not in sub_early:
                    sub_early.insert(0, early_nodes[0])
                if late_nodes and late_nodes[-1] not in sub_late:
                    sub_late.append(late_nodes[-1])

                tan_half_fov_se = float(
                    max(
                        K[0, 2] / max(K[0, 0], 1e-6),
                        K[1, 2] / max(K[1, 1], 1e-6),
                        0.45,
                    )
                )

                for e_m in sub_early:
                    e_id = e_m["node_id"]
                    e_desc, e_2d, e_3d = _get_node_features(e_m)
                    if e_desc is None or len(e_desc) < 20:
                        continue
                    for l_m in sub_late:
                        l_id = l_m["node_id"]
                        if e_id in pgo.nodes and l_id in pgo.nodes:
                            R_e_node, p_e_node = pgo.nodes[e_id]
                            R_l_node, p_l_node = pgo.nodes[l_id]
                            if float(np.linalg.norm(p_l_node - p_e_node)) > loop_detector.max_spatial_dist_m:
                                continue
                            v_e = R_e_node[:, 2]
                            v_l = R_l_node[:, 2]
                            cos_v = float(np.clip(np.dot(v_e, v_l), -1.0, 1.0))
                            if float(np.degrees(np.arccos(cos_v))) > loop_detector.max_angle_diff_deg:
                                continue
                        ip = None
                        iq = None
                        if odo_times is not None and len(odo_times) > 1:
                            te = e_m["timestamp"]
                            tl = l_m["timestamp"]
                            ip = _nearest_odo_idx(odo_times, te)
                            iq = _nearest_odo_idx(odo_times, tl)

                        l_desc, l_2d, l_3d = _get_node_features(l_m)
                        if l_desc is None or len(l_desc) < 20:
                            continue
                        try:
                            knn = matcher.knnMatch(e_desc, l_desc, k=2)
                            raw_good = [m for m, n in knn if len((m, n)) == 2 and m.distance < 0.75 * n.distance]
                            by_train_se: dict[int, Any] = {}
                            for m in raw_good:
                                if m.trainIdx not in by_train_se or m.distance < by_train_se[m.trainIdx].distance:
                                    by_train_se[m.trainIdx] = m
                            good = list(by_train_se.values())
                            if len(good) < 20:
                                continue

                            # 1. Direct metric 3D-2D PnP RANSAC (e -> l or l -> e)
                            matched_fwd = False
                            if e_3d is not None and len(e_3d) > 0 and np.count_nonzero(e_3d[:, 2] > 0.05) >= 20:
                                val_3d = [m for m in good if m.queryIdx < len(e_3d) and e_3d[m.queryIdx, 2] > 0.05 and m.trainIdx < len(l_2d)]
                                if len(val_3d) >= 20:
                                    obj_pts = np.array([e_3d[m.queryIdx] for m in val_3d], dtype=np.float64)
                                    img_pts = np.array([l_2d[m.trainIdx] for m in val_3d], dtype=np.float64)
                                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                                        obj_pts, img_pts, K.astype(np.float64), None, reprojectionError=3.5, iterationsCount=100
                                    )
                                    if success and inliers is not None and len(inliers) >= 32:
                                        inl = len(inliers)
                                        inlier_ratio = float(inl / max(len(val_3d), 1))
                                        R_ji, _ = cv2.Rodrigues(rvec)
                                        t_ji = tvec.reshape(3, 1)
                                        R_loop_cand = R_ji.T
                                        t_loop_cand = (-R_ji.T @ t_ji).reshape(3)

                                        z_med_se = float(np.median(obj_pts[inliers.ravel(), 2]))
                                        frustum_baseline_max = float(
                                            max(0.50, 2.0 * z_med_se * tan_half_fov_se * (2.0 / 3.0))
                                        )
                                        ang_pnp = float(np.degrees(np.linalg.norm(so3_log(R_loop_cand))))
                                        if e_id in pgo.nodes and l_id in pgo.nodes:
                                            R_e_node = pgo.nodes[e_id][0]
                                            R_l_node = pgo.nodes[l_id][0]
                                            R_rel_rts = R_e_node.T @ R_l_node
                                            cos_rts = float(np.clip((np.trace(R_rel_rts.T @ R_loop_cand) - 1.0) / 2.0, -1.0, 1.0))
                                            ang_rts = float(np.degrees(np.arccos(cos_rts)))
                                            u_e = R_e_node[2, :]
                                            u_l_in_e = R_loop_cand @ R_l_node[2, :]
                                            grav_ang = float(np.degrees(np.arccos(float(np.clip(np.dot(u_e, u_l_in_e), -1.0, 1.0)))))
                                            ang_check = min(ang_pnp, ang_rts)
                                        else:
                                            grav_ang = ang_pnp
                                            ang_check = ang_pnp
                                        if odo_rots is not None and ip is not None and iq is not None and len(odo_rots) > max(ip, iq):
                                            R_rel_odo = odo_rots[ip].T @ odo_rots[iq]
                                            T_cv_gl = np.diag([1.0, -1.0, -1.0])
                                            R_loop_gl = T_cv_gl @ R_loop_cand @ T_cv_gl
                                            cos_a = float(np.clip((np.trace(R_rel_odo.T @ R_loop_gl) - 1.0) / 2.0, -1.0, 1.0))
                                            ang_check = min(ang_check, float(np.degrees(np.arccos(cos_a))))

                                        t_norm_check = float(np.linalg.norm(t_loop_cand))
                                        if (
                                            inlier_ratio >= 0.35
                                            and grav_ang <= 12.0
                                            and ang_check <= 35.0
                                            and t_norm_check <= frustum_baseline_max
                                        ):
                                            se_matches.append((e_id, l_id, R_loop_cand, t_loop_cand, inl, True, ang_check, t_norm_check))
                                            matched_fwd = True

                            if not matched_fwd and l_3d is not None and len(l_3d) > 0 and np.count_nonzero(l_3d[:, 2] > 0.05) >= 20:
                                val_3d_rev = [m for m in good if m.trainIdx < len(l_3d) and l_3d[m.trainIdx, 2] > 0.05 and m.queryIdx < len(e_2d)]
                                if len(val_3d_rev) >= 20:
                                    obj_pts = np.array([l_3d[m.trainIdx] for m in val_3d_rev], dtype=np.float64)
                                    img_pts = np.array([e_2d[m.queryIdx] for m in val_3d_rev], dtype=np.float64)
                                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                                        obj_pts, img_pts, K.astype(np.float64), None, reprojectionError=3.5, iterationsCount=100
                                    )
                                    if success and inliers is not None and len(inliers) >= 32:
                                        inl = len(inliers)
                                        inlier_ratio = float(inl / max(len(val_3d_rev), 1))
                                        R_el_rot, _ = cv2.Rodrigues(rvec)
                                        t_el_vec = tvec.reshape(3, 1)
                                        R_loop_cand = R_el_rot
                                        t_loop_cand = t_el_vec.reshape(3)

                                        z_med_se = float(np.median(obj_pts[inliers.ravel(), 2]))
                                        frustum_baseline_max = float(
                                            max(0.50, 2.0 * z_med_se * tan_half_fov_se * (2.0 / 3.0))
                                        )
                                        ang_pnp = float(np.degrees(np.linalg.norm(so3_log(R_loop_cand))))
                                        if e_id in pgo.nodes and l_id in pgo.nodes:
                                            R_e_node = pgo.nodes[e_id][0]
                                            R_l_node = pgo.nodes[l_id][0]
                                            R_rel_rts = R_e_node.T @ R_l_node
                                            cos_rts = float(np.clip((np.trace(R_rel_rts.T @ R_loop_cand) - 1.0) / 2.0, -1.0, 1.0))
                                            ang_rts = float(np.degrees(np.arccos(cos_rts)))
                                            u_e = R_e_node[2, :]
                                            u_l_in_e = R_loop_cand @ R_l_node[2, :]
                                            grav_ang = float(np.degrees(np.arccos(float(np.clip(np.dot(u_e, u_l_in_e), -1.0, 1.0)))))
                                            ang_check = min(ang_pnp, ang_rts)
                                        else:
                                            grav_ang = ang_pnp
                                            ang_check = ang_pnp
                                        if odo_rots is not None and ip is not None and iq is not None and len(odo_rots) > max(ip, iq):
                                            R_rel_odo = odo_rots[ip].T @ odo_rots[iq]
                                            T_cv_gl = np.diag([1.0, -1.0, -1.0])
                                            R_loop_gl = T_cv_gl @ R_loop_cand @ T_cv_gl
                                            cos_a = float(np.clip((np.trace(R_rel_odo.T @ R_loop_gl) - 1.0) / 2.0, -1.0, 1.0))
                                            ang_check = min(ang_check, float(np.degrees(np.arccos(cos_a))))

                                        t_norm_check = float(np.linalg.norm(t_loop_cand))
                                        if (
                                            inlier_ratio >= 0.35
                                            and grav_ang <= 12.0
                                            and ang_check <= 35.0
                                            and t_norm_check <= frustum_baseline_max
                                        ):
                                            se_matches.append((e_id, l_id, R_loop_cand, t_loop_cand, inl, True, ang_check, t_norm_check))
                        except Exception:
                            pass

                if se_matches:
                    se_matches.sort(key=lambda m: (-m[4], m[7]))
                    existing_edges = set((e[0], e[1]) for e in pgo.edges) | set((e[1], e[0]) for e in pgo.edges)
                    added_e = set()
                    added_l = set()
                    loop_edges_added = 0
                    for (e_id, l_id, R_loop, t_loop_out, inl, is_metric_pnp, ang_check, t_norm_check) in se_matches:
                        if (e_id, l_id) in existing_edges or e_id in added_e or l_id in added_l:
                            continue
                        t_loop = t_loop_out.copy()
                        if e_id in pgo.nodes and l_id in pgo.nodes:
                            R_e_se, p_e_se = pgo.nodes[e_id]
                            _, p_l_se = pgo.nodes[l_id]
                            P_zz_e = float(pgo_nodes_meta[e_id].get("P_zz", 0.0)) if e_id < len(pgo_nodes_meta) else 0.0
                            P_zz_l = float(pgo_nodes_meta[l_id].get("P_zz", 0.0)) if l_id < len(pgo_nodes_meta) else 0.0
                            dz_ref_se = float(p_l_se[2] - p_e_se[2])
                            sigma_dz_se = float(max(3.0 * np.sqrt(max(0.0, P_zz_e + P_zz_l)), 0.08))
                            dp_w_se = R_e_se @ t_loop
                            dp_w_se[2] = float(np.clip(dp_w_se[2], dz_ref_se - sigma_dz_se, dz_ref_se + sigma_dz_se))
                            t_loop = R_e_se.T @ dp_w_se
                        info_w = min(40.0, max(20.0, float(inl) * 0.4))
                        info_t = min(80.0, max(40.0, float(inl) * 0.8))
                        Omega_loop = np.diag([info_t, info_t, info_t, info_w, info_w, info_w])
                        logger.info("DIRECT START-END LOOP EDGE ADDED: %d -> %d, inliers=%d, ang=%.2f, metric_pnp=%s, t_norm=%.3f", e_id, l_id, inl, ang_check, is_metric_pnp, float(np.linalg.norm(t_loop)))
                        pgo.add_loop_edge(e_id, l_id, R_loop, t_loop, information=Omega_loop)
                        added_e.add(e_id)
                        added_l.add(l_id)
                        loop_edges_added += 1
                        if loop_edges_added >= 2:
                            break

        # Construct trajectory dict output
        trajectory = []
        if camera_snapshots:
            # Pose Graph Optimization (only if there are loop closure edges)
            t_pgo0 = time.perf_counter()
            has_loop_edges = any(abs(j - i) > 1 for (i, j, *_) in pgo.edges)
            logger.info("PGO: has_loop_edges=%s, total_edges=%d, total_nodes=%d", has_loop_edges, len(pgo.edges), len(pgo.nodes))
            if has_loop_edges and len(pgo.nodes) > 1:
                pgo.optimize(max_iterations=30)

            # Apply PGO SE(3) spline interpolation onto all camera rows
            if has_loop_edges and len(pgo.nodes) > 1 and pgo_nodes_meta:
                node_times = np.array([m["timestamp"] for m in pgo_nodes_meta], dtype=np.float64)
                R_opt = np.array([pgo.nodes[m["node_id"]][0] for m in pgo_nodes_meta], dtype=np.float64)
                t_opt = np.array([pgo.nodes[m["node_id"]][1] for m in pgo_nodes_meta], dtype=np.float64)
                span_t_opt = float(np.max(np.ptp(t_opt, axis=0)))
                span_t_filter = float(np.max(np.ptp(t_filter, axis=0)))
                logger.info("PGO OPT DONE: span_t_opt=%.3f, span_t_filter=%.3f, finite_opt=%s", span_t_opt, span_t_filter, bool(np.all(np.isfinite(t_opt))))

                is_collapsed = False
                if not np.all(np.isfinite(t_opt)):
                    is_collapsed = True
                elif span_odo is not None and span_odo > 0.05:
                    if (span_t_opt < 0.15 * span_odo and span_t_opt < 0.5) or span_t_opt > 5.0 * span_odo:
                        is_collapsed = True
                elif span_t_filter > 0.5 and span_t_opt < 0.05:
                    is_collapsed = True

                if is_collapsed:
                    logger.warning(
                        "PGO degenerate trajectory span (opt=%.3f, filter=%.3f, odo=%s), rejecting PGO optimization",
                        span_t_opt,
                        span_t_filter,
                        span_odo,
                    )
                    R_final, t_final = R_filter, t_filter
                else:
                    R_final, t_final = apply_pgo_se3_interpolation(
                        camera_times, R_filter, t_filter, node_times, R_opt, t_opt
                    )
                span_t_final = float(np.max(np.ptp(t_final, axis=0)))
                logger.info("PGO INTERP DONE: span_t_final=%.3f, finite_final=%s", span_t_final, bool(np.all(np.isfinite(t_final))))
            else:
                R_final, t_final = R_filter, t_filter
            timings["pgo"] = time.perf_counter() - t_pgo0

            if not np.all(np.isfinite(R_final)) or not np.all(np.isfinite(t_final)):
                logger.warning("PGO NaN detected, reverting to R_filter, t_filter")
                R_final, t_final = R_filter, t_filter

            t_final[:, 2] = np.clip(t_final[:, 2], -z_bound, z_bound)

            for idx, snap in enumerate(camera_snapshots):
                R_wc = R_final[idx]
                p_wc = t_final[idx]
                q_wc = rot_to_quat(R_wc)
                is_froz_val = 0
                if odo_times is not None and odo_frozen is not None and len(odo_times) > 0:
                    oidx_f = _nearest_odo_idx(odo_times, float(snap["timestamp"]))
                    if 0 <= oidx_f < len(odo_frozen):
                        is_froz_val = int(odo_frozen[oidx_f])
                trajectory.append({
                    "timestamp": float(snap["timestamp"]),
                    "device_timestamp_ns": int(snap.get("device_timestamp_ns", round(snap["timestamp"] * 1e9))),
                    "frame": int(snap["frame_id"]),
                    "x": float(p_wc[0]),
                    "y": float(p_wc[1]),
                    "z": float(p_wc[2]),
                    "qx": float(q_wc[0]),
                    "qy": float(q_wc[1]),
                    "qz": float(q_wc[2]),
                    "qw": float(q_wc[3]),
                    "is_frozen_interpolated": is_froz_val,
                })
        else:
            for t, s in zip(timestamps, smoothed_states):
                q = s.q
                trajectory.append({
                    "timestamp": float(t),
                    "device_timestamp_ns": int(round(t * 1e9)),
                    "x": float(s.p[0]),
                    "y": float(s.p[1]),
                    "z": float(s.p[2]),
                    "qx": float(q[0]),
                    "qy": float(q[1]),
                    "qz": float(q[2]),
                    "qw": float(q[3]),
                })

        # Compute ATE RMSE metric
        if trajectory and odo_times is not None and len(odo_times) > 1 and odo_pos is not None:
            traj_times = np.array([item["timestamp"] for item in trajectory], dtype=np.float64)
            traj_pos = np.array([[item["x"], item["y"], item["z"]] for item in trajectory], dtype=np.float64)

            ref_pos_vio = np.zeros_like(traj_pos)
            for idx, tt in enumerate(traj_times):
                oidx = _nearest_odo_idx(odo_times, tt)
                raw_p = odo_pos[oidx]
                ref_pos_vio[idx] = (R_vio_odo @ raw_p) if R_vio_odo is not None else raw_p

            _, ate_rmse, _ = umeyama_alignment(ref_pos_vio, traj_pos)
        else:
            ate_rmse = 0.0

        if smoothed_states:
            g_out = np.asarray(smoothed_states[-1].g, dtype=float).reshape(3).tolist()
        elif hasattr(eskf.state, "g"):
            g_out = np.asarray(eskf.state.g, dtype=float).reshape(3).tolist()
        else:
            g_out = [0.0, 0.0, 0.0]

        n_cam = len(camera_snapshots)
        median_active = float(np.median(active_counts)) if active_counts else 0.0
        frac_ge_15 = float(np.mean(np.array(active_counts) >= 15)) if active_counts else 0.0
        unique_spad = int(len(all_spad_active_ids))
        median_spad = float(np.median(spad_active_counts)) if spad_active_counts else 0.0
        visual_accept_frac = float(frames_with_accepted_visual / n_cam) if n_cam > 0 else 0.0

        gate_stats = {
            "median_active": median_active,
            "frac_ge_15": frac_ge_15,
            "unique_spad": unique_spad,
            "median_spad": median_spad,
            "visual_accept_frac": visual_accept_frac,
            "sl_final": float(eskf.state.sl),
        }

        timings["total"] = time.monotonic() - t_proc_start

        return {
            "status": "success",
            "trajectory": trajectory,
            "ate_rmse": ate_rmse,
            "gravity": g_out,
            "_gate_stats": gate_stats,
            "_snapshots": camera_snapshots,
            "_timings": dict(timings),
        }


def process_session_vio(
    phone_imu_df: pd.DataFrame,
    hub_imu_df: Optional[pd.DataFrame] = None,
    spad_lidar_df: Optional[pd.DataFrame] = None,
    rgb_images: Optional[List[Union[np.ndarray, str]]] = None,
    frame_timestamps: Optional[List[float]] = None,
    intrinsics: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    T_bc: Optional[np.ndarray] = None,
    T_lidar_camera: Optional[np.ndarray] = None,
    flip_h: bool = False,
    flip_v: bool = False,
    rot_deg: float = 0.0,
    frame_ids: Optional[List[int]] = None,
    R_phone_hub: Optional[np.ndarray] = None,
    max_wall_time_s: Optional[float] = 90.0,
    rays: Optional[np.ndarray] = None,
    ray_frame: str = "lidar_optical",
    span_odo: Optional[float] = None,
    odometry_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Convenience function to run server-side VIO on a session."""
    estimator = ServerSideVioEstimator()
    return estimator.process_session(
        phone_imu_df=phone_imu_df,
        hub_imu_df=hub_imu_df,
        spad_lidar_df=spad_lidar_df,
        rgb_images=rgb_images,
        frame_timestamps=frame_timestamps,
        intrinsics=intrinsics,
        dist_coeffs=dist_coeffs,
        T_bc=T_bc,
        T_lidar_camera=T_lidar_camera,
        flip_h=flip_h,
        flip_v=flip_v,
        rot_deg=rot_deg,
        frame_ids=frame_ids,
        R_phone_hub=R_phone_hub,
        max_wall_time_s=max_wall_time_s,
        rays=rays,
        ray_frame=ray_frame,
        span_odo=span_odo,
        odometry_df=odometry_df,
    )


class VioEstimator:
    """Legacy VIO Estimator wrapper maintained for backward compatibility."""

    def __init__(self) -> None:
        self.R_bc = np.eye(3)
        self.t_bc = np.zeros(3)
        self._facade = ServerSideVioEstimator()

    def run_tracking(
        self,
        rgb_paths: List[str],
        phone_imu_df: pd.DataFrame,
        hub_imu_df: Optional[pd.DataFrame] = None,
        lidar_df: Optional[pd.DataFrame] = None,
        intrinsics: Optional[np.ndarray] = None,
        extrinsics: Optional[np.ndarray] = None,
        clock_sync: Optional[Tuple[float, float]] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        R_phone_hub: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        if phone_imu_df.empty:
            return pd.DataFrame(columns=["device_timestamp_ns", "x", "y", "z", "qx", "qy", "qz", "qw", "tracked_features", "tracking_ratio"])

        res = self._facade.process_session(
            phone_imu_df=phone_imu_df,
            hub_imu_df=hub_imu_df,
            spad_lidar_df=lidar_df,
            rgb_images=rgb_paths,
            intrinsics=intrinsics,
            dist_coeffs=dist_coeffs,
            R_phone_hub=R_phone_hub,
        )

        traj = res.get("trajectory", [])
        if not traj:
            return pd.DataFrame(columns=["device_timestamp_ns", "x", "y", "z", "qx", "qy", "qz", "qw", "tracked_features", "tracking_ratio"])

        rows = []
        for item in traj:
            row = {
                "device_timestamp_ns": int(item.get("device_timestamp_ns", round(item["timestamp"] * 1e9))),
                "x": item["x"],
                "y": item["y"],
                "z": item["z"],
                "qx": item["qx"],
                "qy": item["qy"],
                "qz": item["qz"],
                "qw": item["qw"],
                "tracked_features": 80,
                "tracking_ratio": 1.0,
            }
            if "frame" in item:
                row["frame"] = int(item["frame"])
            rows.append(row)

        df = pd.DataFrame(rows)
        g_raw = res.get("gravity")
        try:
            g_arr = np.asarray(g_raw, dtype=float).reshape(3)
        except (TypeError, ValueError):
            g_arr = None
        if (
            g_arr is not None
            and np.all(np.isfinite(g_arr))
            and float(np.linalg.norm(g_arr)) >= 1e-6
        ):
            df["grav_x"] = float(g_arr[0])
            df["grav_y"] = float(g_arr[1])
            df["grav_z"] = float(g_arr[2])
        return df

    def select_keyframes(self, poses_df: pd.DataFrame) -> List[Dict[str, Any]]:
        if poses_df.empty:
            return []

        keyframes = []
        last_pos = None
        last_quat = None

        timestamps = poses_df["device_timestamp_ns"].to_numpy()
        positions = poses_df[["x", "y", "z"]].to_numpy()
        quats = poses_df[["qx", "qy", "qz", "qw"]].to_numpy()
        has_frame = "frame" in poses_df.columns
        frames = (
            pd.to_numeric(poses_df["frame"], errors="coerce").to_numpy(dtype=np.float64)
            if has_frame
            else None
        )
        has_nonneg_frame = bool(frames is not None and np.any(np.isfinite(frames) & (frames >= 0.0)))
        frozen_mask = (
            pd.to_numeric(poses_df["is_frozen_interpolated"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int64)
            != 0
            if "is_frozen_interpolated" in poses_df.columns
            else np.zeros(len(poses_df), dtype=bool)
        )

        for i in range(len(poses_df)):
            if frozen_mask[i]:
                continue
            if has_nonneg_frame and (not np.isfinite(frames[i]) or frames[i] < 0.0):
                continue
            pos = positions[i]
            quat = quats[i]
            norm_q = np.linalg.norm(quat)
            if norm_q > 1e-6:
                quat = quat / norm_q
            else:
                quat = np.array([0.0, 0.0, 0.0, 1.0])

            if last_pos is None:
                kf = {
                    "device_timestamp_ns": int(timestamps[i]),
                    "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
                    "qx": float(quat[0]), "qy": float(quat[1]), "qz": float(quat[2]), "qw": float(quat[3]),
                    "tracked_features": 80,
                    "tracking_ratio": 1.0,
                }
                if has_frame and np.isfinite(frames[i]):
                    kf["frame"] = int(round(float(frames[i])))
                keyframes.append(kf)
                last_pos = pos
                last_quat = quat
                continue

            dist = np.linalg.norm(pos - last_pos)
            cos_half_angle = np.clip(np.abs(np.dot(quat, last_quat)), 0.0, 1.0)
            angle_deg = np.degrees(2.0 * np.arccos(cos_half_angle))

            if dist >= 0.15 or angle_deg >= 15.0:
                kf = {
                    "device_timestamp_ns": int(timestamps[i]),
                    "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
                    "qx": float(quat[0]), "qy": float(quat[1]), "qz": float(quat[2]), "qw": float(quat[3]),
                    "tracked_features": 80,
                    "tracking_ratio": 1.0,
                }
                if has_frame and np.isfinite(frames[i]):
                    kf["frame"] = int(round(float(frames[i])))
                keyframes.append(kf)
                last_pos = pos
                last_quat = quat

        return keyframes


def _extract_lidar_matched_timestamps(session_dir: str) -> dict[int, int]:
    """Read lidar CSV and extract a map of matched_frame -> device_timestamp_ns.

    Prefers processed_lidar.csv over lidar.csv. Filters for matched_frame >= 0.
    If multiple rows have the same matched_frame, selects the row with smallest
    abs(match_delta_nanos) if present, else the first occurrence.
    """
    lidar_path = os.path.join(session_dir, "processed_lidar.csv")
    if not os.path.isfile(lidar_path):
        lidar_path = os.path.join(session_dir, "lidar.csv")
    if not os.path.isfile(lidar_path):
        return {}

    try:
        df = pd.read_csv(lidar_path)
    except Exception:
        return {}

    ts_col = None
    for cand in (
        "device_timestamp_ns",
        "timestamp",
        "lidar_android_timestamp_nanos",
        "mobile_receive_timestamp_nanos",
        "device_timestamp_nanos",
    ):
        if cand in df.columns:
            ts_col = cand
            break

    if "matched_frame" not in df.columns or ts_col is None:
        return {}

    valid_df = df.dropna(subset=["matched_frame", ts_col]).copy()
    valid_df["matched_frame"] = pd.to_numeric(valid_df["matched_frame"], errors="coerce")
    valid_df[ts_col] = pd.to_numeric(valid_df[ts_col], errors="coerce")
    valid_df = valid_df.dropna(subset=["matched_frame", ts_col])
    valid_df = valid_df[valid_df["matched_frame"] >= 0]
    if valid_df.empty:
        return {}

    if "match_delta_nanos" in valid_df.columns:
        valid_df["_abs_delta"] = pd.to_numeric(
            valid_df["match_delta_nanos"], errors="coerce"
        ).abs()
        valid_df = valid_df.sort_values("_abs_delta", kind="stable", na_position="last")

    matched = valid_df.drop_duplicates(subset=["matched_frame"], keep="first")
    return {
        int(round(float(row["matched_frame"]))): int(round(float(row[ts_col])))
        for _, row in matched.iterrows()
    }


def _extract_odometry_frame_timestamps(session_dir: str) -> dict[int, int]:
    """Read odometry CSV and extract a map of frame (>= 0) -> device_timestamp_ns."""
    out: dict[int, int] = {}
    for cand_name in ("odometry.csv", "processed_odometry.csv"):
        odo_path = os.path.join(session_dir, cand_name)
        if not os.path.isfile(odo_path):
            continue
        try:
            df = pd.read_csv(odo_path)
        except Exception:
            continue
        if "frame" not in df.columns:
            continue
        ts_col = None
        for cand in ("device_timestamp_ns", "timestamp_nanos", "timestamp"):
            if cand in df.columns:
                ts_col = cand
                break
        if ts_col is None:
            continue
        valid_df = df.dropna(subset=["frame", ts_col]).copy()
        valid_df["frame"] = pd.to_numeric(valid_df["frame"], errors="coerce")
        valid_df[ts_col] = pd.to_numeric(valid_df[ts_col], errors="coerce")
        valid_df = valid_df.dropna(subset=["frame", ts_col])
        valid_df = valid_df[valid_df["frame"] >= 0]
        if valid_df.empty:
            continue
        matched = valid_df.drop_duplicates(subset=["frame"], keep="first")
        ts_arr = pd.to_numeric(matched[ts_col], errors="coerce").to_numpy(dtype=np.float64)
        dt_odo = float(np.nanmedian(np.abs(np.diff(ts_arr)))) if len(ts_arr) >= 2 else 0.0
        is_nanos = dt_odo >= 1e5 or float(np.nanmedian(np.abs(ts_arr))) >= 1e11
        for _, row in matched.iterrows():
            f_idx = int(round(float(row["frame"])))
            raw_t = float(row[ts_col])
            ts_ns = int(round(raw_t)) if is_nanos else int(round(raw_t * 1e9))
            out[f_idx] = ts_ns
    return out


def list_session_rgb_frames(session_dir: str) -> list[tuple[int, int, str]]:
    """List and pair RGB frames with device timestamps.

    For six-digit filenames ({NNNNNN}.jpg) or frame_{N}.jpg where N < 1e11:
      Pairs with lidar device_timestamp_ns via matched_frame, falling back to odometry. Drops frames without a match.
    For timestamp filenames frame_{timestamp_ns}.jpg where timestamp_ns >= 1e11:
      device_timestamp_ns = timestamp_ns, and frame is the sequential index after sorting.

    Returns:
      List of (frame, device_timestamp_ns, path) sorted by device_timestamp_ns.
    """
    rgb_dir = os.path.join(session_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        return []

    lidar_map: dict[int, int] | None = None
    odo_map: dict[int, int] | None = None
    candidates: list[tuple[int | None, int, str]] = []

    for fname in sorted(os.listdir(rgb_dir)):
        m_frame = re.match(r"^frame_(\d+)\.(?:jpg|jpeg)$", fname, re.IGNORECASE)
        m_digits = re.match(r"^(\d+)\.(?:jpg|jpeg)$", fname, re.IGNORECASE)

        target_val: int | None = None
        is_timestamp_named = False

        if m_frame:
            val = int(m_frame.group(1))
            if val >= 100_000_000_000:
                is_timestamp_named = True
                device_ts = val
                frame_id = None
            else:
                target_val = val
        elif m_digits:
            val = int(m_digits.group(1))
            if val >= 100_000_000_000:
                is_timestamp_named = True
                device_ts = val
                frame_id = None
            else:
                target_val = val
        else:
            continue

        if not is_timestamp_named:
            if odo_map is None:
                odo_map = _extract_odometry_frame_timestamps(session_dir)
            if target_val in odo_map:
                device_ts = odo_map[target_val]
                frame_id = target_val
            else:
                if lidar_map is None:
                    lidar_map = _extract_lidar_matched_timestamps(session_dir)
                if target_val not in lidar_map:
                    continue
                device_ts = lidar_map[target_val]
                frame_id = target_val

        filepath = os.path.join(rgb_dir, fname)
        candidates.append((frame_id, device_ts, filepath))

    # Sort strictly by device_timestamp_ns ascending (break ties by path)
    candidates.sort(key=lambda item: (item[1], item[2]))

    results: list[tuple[int, int, str]] = []
    for idx, (frame_id, ts, path) in enumerate(candidates):
        assigned_frame = idx if frame_id is None else frame_id
        results.append((int(assigned_frame), int(ts), path))

    return results


TRAJECTORY_SPAN_RATIO = 2.0
TRAJECTORY_SPAN_ABS_M = 1.0
TRAJECTORY_SPAN_MIN_ODO_POSES = 30


def _aabb_span_xyz(xyz: np.ndarray) -> float:
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return 0.0
    finite = np.all(np.isfinite(pts[:, :3]), axis=1)
    if not np.any(finite):
        return 0.0
    sl = pts[finite, :3]
    spans = np.max(sl, axis=0) - np.min(sl, axis=0)
    return float(np.max(spans))


def _aabb_span_decoupled(xyz: np.ndarray) -> tuple[float, float]:
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return 0.0, 0.0
    finite = np.all(np.isfinite(pts[:, :3]), axis=1)
    if not np.any(finite):
        return 0.0, 0.0
    sl = pts[finite, :3]
    spans = np.max(sl, axis=0) - np.min(sl, axis=0)
    span_xy = float(np.max(spans[:2]))
    span_z = float(spans[2])
    return span_xy, span_z


def _odometry_aabb_span(session_dir: str) -> tuple[float | None, int]:
    path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(path):
        path = os.path.join(session_dir, "processed_odometry.csv")
    if not os.path.isfile(path):
        return None, 0
    try:
        df = pd.read_csv(path)
    except Exception:
        return None, 0
    if not {"x", "y", "z"}.issubset(df.columns):
        return None, 0
    try:
        xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    except (ValueError, TypeError):
        return None, 0
    finite = np.all(np.isfinite(xyz), axis=1)
    n = int(np.count_nonzero(finite))
    if n < TRAJECTORY_SPAN_MIN_ODO_POSES:
        return None, n
    return _aabb_span_xyz(xyz[finite]), n


def _odometry_aabb_span_decoupled(session_dir: str) -> tuple[float | None, float | None, int]:
    path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(path):
        path = os.path.join(session_dir, "processed_odometry.csv")
    if not os.path.isfile(path):
        return None, None, 0
    try:
        df = pd.read_csv(path)
    except Exception:
        return None, None, 0
    if not {"x", "y", "z"}.issubset(df.columns):
        return None, None, 0
    try:
        xyz = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    except (ValueError, TypeError):
        return None, None, 0
    finite = np.all(np.isfinite(xyz), axis=1)
    n = int(np.count_nonzero(finite))
    if n < TRAJECTORY_SPAN_MIN_ODO_POSES:
        return None, None, n
    sl = xyz[finite, :3]
    spans = np.max(sl, axis=0) - np.min(sl, axis=0)
    has_quat = {"qx", "qy", "qz", "qw"}.issubset(df.columns)
    has_grav = {"grav_x", "grav_y", "grav_z"}.issubset(df.columns)
    if has_quat and not has_grav and float(spans[2]) > 0.05:
        span_xy = float(max(spans[0], spans[2]))
        span_z = float(spans[1])
    else:
        span_xy, span_z = _aabb_span_decoupled(sl)
    return span_xy, span_z, n


def evaluate_trajectory_sanity(
    trajectory_or_df: list[dict] | pd.DataFrame,
    *,
    spad_depth_p90: float | None = None,
    max_speed_mps: float = 2.5,
) -> dict[str, Any]:
    """Evaluate ecological and physical sanity of a 3D trajectory against dToF range bounds."""
    if isinstance(trajectory_or_df, pd.DataFrame):
        if trajectory_or_df.empty or not {"x", "y", "z"}.issubset(trajectory_or_df.columns):
            return {
                "sane": False,
                "is_runaway": False,
                "span_xy_m": 0.0,
                "span_z_m": 0.0,
                "span_xyz_m": 0.0,
                "p99_speed_mps": 0.0,
                "jump_ratio": 0.0,
                "reason": "empty_trajectory",
            }
        xyz = trajectory_or_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if "timestamp" in trajectory_or_df.columns:
            ts = trajectory_or_df["timestamp"].to_numpy(dtype=np.float64)
        elif "device_timestamp_ns" in trajectory_or_df.columns:
            ts = trajectory_or_df["device_timestamp_ns"].to_numpy(dtype=np.float64) / 1e9
        else:
            ts = np.arange(len(xyz), dtype=np.float64) * 0.0333333
    elif isinstance(trajectory_or_df, list) and len(trajectory_or_df) > 0:
        xyz = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in trajectory_or_df], dtype=np.float64)
        ts = np.array(
            [float(r.get("timestamp", float(r.get("device_timestamp_ns", 0.0)) / 1e9)) for r in trajectory_or_df],
            dtype=np.float64,
        )
    else:
        return {
            "sane": False,
            "is_runaway": False,
            "span_xy_m": 0.0,
            "span_z_m": 0.0,
            "span_xyz_m": 0.0,
            "p99_speed_mps": 0.0,
            "jump_ratio": 0.0,
            "reason": "empty_trajectory",
        }

    if not np.all(np.isfinite(xyz)):
        return {
            "sane": False,
            "is_runaway": True,
            "span_xy_m": 0.0,
            "span_z_m": 0.0,
            "span_xyz_m": 0.0,
            "p99_speed_mps": 0.0,
            "jump_ratio": 1.0,
            "reason": "non_finite_poses",
        }

    span_xyz = _aabb_span_xyz(xyz)
    span_xy, span_z = _aabb_span_decoupled(xyz)

    p99_speed = 0.0
    jump_ratio = 0.0
    if len(xyz) >= 2:
        dt = np.diff(ts)
        dp = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        speeds = dp / np.maximum(dt, 1e-3)
        p99_speed = float(np.percentile(speeds, 99))
        jumps = (dt > 0.1) & (np.round(dp, 2) > 0.20)
        jump_ratio = float(np.count_nonzero(jumps)) / float(len(dp))

    max_xy = max(2.2 * float(spad_depth_p90), 3.5) if (spad_depth_p90 is not None and spad_depth_p90 > 0) else 12.0
    is_runaway = bool(span_xy > max_xy or span_z > 2.50 or p99_speed > max_speed_mps)
    sane = bool((not is_runaway) and (jump_ratio <= 0.01) and (len(xyz) >= 2))
    reason = None
    if is_runaway:
        reason = "runaway_span_or_speed"
    elif jump_ratio > 0.01:
        reason = "jump_dt"

    return {
        "sane": sane,
        "is_runaway": is_runaway,
        "span_xy_m": float(span_xy),
        "span_z_m": float(span_z),
        "span_xyz_m": float(span_xyz),
        "p99_speed_mps": float(p99_speed),
        "jump_ratio": float(jump_ratio),
        "reason": reason,
    }


def _make_default_gates() -> dict[str, Any]:
    return {
        "trajectory_rows": {"ok": False, "n": 0},
        "median_active_tracks": {"ok": False, "value": 0.0, "frac_ge_15": 0.0},
        "spad_landmarks": {"ok": False, "unique": 0, "median_per_frame": 0.0},
        "speed_p99_mps": {"ok": False, "value": 0.0},
        "dtheta_p99_deg": {"ok": False, "value": 0.0},
        "jump_dt": {"ok": False},
        "gravity": {"ok": False, "norm": 0.0},
        "finite_poses": {"ok": False},
        "visual_accept_frames": {"ok": False, "frac": 0.0},
        "trajectory_span": {
            "ok": False,
            "span_xyz_m": 0.0,
            "span_odo_m": 0.0,
            "span_ratio": None,
            "skipped": False,
        },
    }


def _write_vio_diagnostics(
    session_dir: str,
    published: bool,
    reason: Optional[str],
    gates: dict[str, Any],
    timings: Optional[dict[str, Any]] = None,
) -> None:
    session_id = os.path.basename(os.path.abspath(session_dir))
    diag = {
        "session_id": session_id,
        "published_server_vio": bool(published),
        "fail_open_reason": reason,
        "gates": gates,
        "timings": dict(timings) if timings else {},
    }
    diag_path = os.path.join(session_dir, "vio_diagnostics.json")
    try:
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2)
    except Exception:
        pass


def publish_session_vio(session_dir: str) -> bool:
    """Run server-side VIO on a session and publish processed_vio.csv if quality gates pass.

    Returns:
        True iff processed_vio.csv was written and passed all ecological quality gates.
        False otherwise (fail-open mode).
    """
    t_start = time.monotonic()
    vio_csv_path = os.path.join(session_dir, "processed_vio.csv")

    def _unlink_csv() -> None:
        if os.path.isfile(vio_csv_path):
            try:
                os.remove(vio_csv_path)
            except OSError:
                pass

    # 1. Fast pre-flight check (Leave pre-existing CSV untouched if preflight fails)
    # Check phone IMU: >= 300 rows
    imu_path = os.path.join(session_dir, "processed_phone_imu.csv")
    if not os.path.isfile(imu_path):
        imu_path = os.path.join(session_dir, "phone_imu.csv")
    if not os.path.isfile(imu_path):
        _write_vio_diagnostics(session_dir, False, "preflight_missing_imu", _make_default_gates())
        return False

    try:
        with open(imu_path, "r", encoding="utf-8") as f:
            n_lines = sum(1 for line in f if line.strip())
        imu_rows = max(0, n_lines - 1)
    except Exception:
        _write_vio_diagnostics(session_dir, False, "preflight_corrupt_imu", _make_default_gates())
        return False

    if imu_rows < 300:
        _write_vio_diagnostics(session_dir, False, "preflight_insufficient_imu", _make_default_gates())
        return False

    # Check RGB directory: >= 30 files
    rgb_dir = os.path.join(session_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        _write_vio_diagnostics(session_dir, False, "preflight_missing_rgb", _make_default_gates())
        return False

    rgb_files = [f for f in os.listdir(rgb_dir) if not f.startswith(".")]
    if len(rgb_files) < 30:
        _write_vio_diagnostics(session_dir, False, "preflight_insufficient_rgb", _make_default_gates())
        return False

    # Check camera matrix: exists and loadable
    cam_matrix_path = os.path.join(session_dir, "camera_matrix.csv")
    if not os.path.isfile(cam_matrix_path):
        _write_vio_diagnostics(session_dir, False, "preflight_missing_camera_matrix", _make_default_gates())
        return False

    try:
        K = load_camera_intrinsics(cam_matrix_path)
    except Exception:
        _write_vio_diagnostics(session_dir, False, "preflight_invalid_intrinsics", _make_default_gates())
        return False

    # Resolve RGB frames: >= 30 resolved frames with timestamps
    rgb_frames = list_session_rgb_frames(session_dir)
    if len(rgb_frames) < 30:
        _write_vio_diagnostics(session_dir, False, "rgb_timestamps_unresolved", _make_default_gates())
        return False

    # Preflight passed! Any subsequent failure must unlink processed_vio.csv.
    try:
        phone_imu_df = pd.read_csv(imu_path)

        ext_path = os.path.join(session_dir, "processed_extrinsics.json")
        ext_data = {}
        if os.path.isfile(ext_path):
            try:
                with open(ext_path, "r", encoding="utf-8") as f:
                    ext_data = json.load(f)
            except Exception:
                pass

        manifest_path = os.path.join(session_dir, "manifest.json")
        manifest_data = {}
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception:
                pass

        man_flip_h, man_flip_v, man_rot_deg = extract_lidar_display_metadata(
            manifest_data, default_flip_h=False, default_flip_v=False, default_rot_deg=0
        )
        flip_h = bool(ext_data.get("lidar_heatmap_display_flip_h", ext_data.get("flip_h", man_flip_h)))
        flip_v = bool(ext_data.get("lidar_heatmap_display_flip_v", ext_data.get("flip_v", man_flip_v)))
        rot_val = ext_data.get("camera_sensor_to_display_rotation_deg", ext_data.get("rot_deg", man_rot_deg))
        try:
            rot_deg = float(rot_val) if rot_val is not None else 0.0
        except (ValueError, TypeError):
            rot_deg = 0.0

        R_phone_hub = None
        try:
            if "R_phone_hub" in ext_data and ext_data["R_phone_hub"] is not None:
                arr = np.asarray(ext_data["R_phone_hub"], dtype=np.float64)
                if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
                    R_phone_hub = arr
            elif "T_phone_hub" in ext_data and ext_data["T_phone_hub"] is not None:
                arr = np.asarray(ext_data["T_phone_hub"], dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    R_phone_hub = arr[:3, :3]
            elif "T_imu_hub" in ext_data and ext_data["T_imu_hub"] is not None:
                arr = np.asarray(ext_data["T_imu_hub"], dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    R_phone_hub = arr[:3, :3]
        except (ValueError, TypeError):
            R_phone_hub = None

        hub_path = os.path.join(session_dir, "processed_imu.csv")
        if not os.path.isfile(hub_path):
            hub_path = os.path.join(session_dir, "hub_imu.csv")
        if not os.path.isfile(hub_path):
            hub_path = os.path.join(session_dir, "imu.csv")

        # Fallback estimation for R_phone_hub if missing from extrinsics
        if R_phone_hub is None and os.path.isfile(hub_path):
            try:
                raw_hub_df = pd.read_csv(hub_path)
                p_ts_col = next((c for c in ("device_timestamp_ns", "timestamp_nanos", "timestamp") if c in phone_imu_df.columns), None)
                h_ts_col = next((c for c in ("device_timestamp_ns", "timestamp_nanos", "mobile_receive_timestamp_nanos", "timestamp") if c in raw_hub_df.columns), None)
                if p_ts_col and h_ts_col and {"gx", "gy", "gz"}.issubset(phone_imu_df.columns) and {"gx", "gy", "gz"}.issubset(raw_hub_df.columns):
                    wahba = estimate_R_phone_hub(
                        phone_imu_df[p_ts_col].to_numpy(dtype=np.int64),
                        phone_imu_df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64),
                        raw_hub_df[h_ts_col].to_numpy(dtype=np.int64),
                        raw_hub_df[["gx", "gy", "gz"]].to_numpy(dtype=np.float64),
                    )
                    if wahba.get("accepted") and wahba.get("R") is not None:
                        arr = np.asarray(wahba["R"], dtype=np.float64)
                        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
                            R_phone_hub = arr
            except Exception as exc:
                logger.warning("estimate_R_phone_hub fallback failed: %s", exc)

        hub_imu_df = pd.read_csv(hub_path) if (R_phone_hub is not None and os.path.isfile(hub_path)) else None

        lidar_path = os.path.join(session_dir, "processed_lidar.csv")
        if not os.path.isfile(lidar_path):
            lidar_path = os.path.join(session_dir, "lidar.csv")
        spad_lidar_df = pd.read_csv(lidar_path) if os.path.isfile(lidar_path) else None

        T_bc = load_T_bc(session_dir)
        T_lidar_camera = None
        try:
            if "T_lidar_camera" in ext_data and ext_data["T_lidar_camera"] is not None:
                arr = np.asarray(ext_data["T_lidar_camera"], dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    T_lidar_camera = arr
        except (ValueError, TypeError):
            T_lidar_camera = None

        image_paths = [r[2] for r in rgb_frames]
        frame_timestamps = [float(r[1]) for r in rgb_frames]
        frame_ids = [int(r[0]) for r in rgb_frames]

        lidar_intrinsics_path = os.path.join(session_dir, "processed_lidar_intrinsics.json")
        rays = None
        ray_frame = "lidar_optical"
        if os.path.isfile(lidar_intrinsics_path):
            try:
                with open(lidar_intrinsics_path, "r", encoding="utf-8") as f:
                    lidar_int_data = json.load(f)
                if "rays" in lidar_int_data and lidar_int_data["rays"] is not None:
                    rays = np.asarray(lidar_int_data["rays"], dtype=np.float64)
                if "frame" in lidar_int_data and lidar_int_data["frame"] is not None:
                    ray_frame = str(lidar_int_data["frame"])
            except Exception as e:
                logger.warning("Failed to load processed_lidar_intrinsics.json: %s", e)

        # Fallback to load_session_extrinsics if T_lidar_camera or rays missing
        if T_lidar_camera is None or rays is None:
            try:
                _T_imu, fallback_T_lidar, fallback_meta = load_session_extrinsics(session_dir)
                if T_lidar_camera is None and fallback_T_lidar is not None:
                    arr = np.asarray(fallback_T_lidar, dtype=np.float64)
                    if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                        T_lidar_camera = arr
                if rays is None and "rays" in fallback_meta and fallback_meta["rays"] is not None:
                    rays = np.asarray(fallback_meta["rays"], dtype=np.float64)
                    ray_frame = str(fallback_meta.get("ray_frame", ray_frame))
            except Exception as e:
                logger.warning("load_session_extrinsics fallback failed: %s", e)

        # Load odometry_df for scale anchoring & loop gating if available
        odo_raw_path = os.path.join(session_dir, "odometry.csv")
        odo_proc_path = os.path.join(session_dir, "processed_odometry.csv")
        odo_path = odo_proc_path if os.path.isfile(odo_proc_path) else odo_raw_path
        if os.path.isfile(odo_raw_path):
            try:
                raw_df = pd.read_csv(odo_raw_path)
                proc_has_bridged_freezes = False
                if os.path.isfile(odo_proc_path):
                    proc_df_check = pd.read_csv(odo_proc_path)
                    if (
                        "is_frozen_interpolated" in proc_df_check.columns
                        and len(proc_df_check) >= int(0.8 * len(raw_df))
                    ):
                        proc_has_bridged_freezes = True
                if not proc_has_bridged_freezes:
                    raw_xyz = raw_df[["x", "y", "z"]].to_numpy(dtype=float)
                    p0 = raw_xyz[0]
                    pend = raw_xyz[-1]
                    raw_drift = float(np.linalg.norm(pend - p0))
                    n_reset_jumps = int(np.sum(np.linalg.norm(np.diff(raw_xyz, axis=0), axis=1) > 0.15)) if len(raw_xyz) > 1 else 0
                    if raw_drift < 0.25 or (n_reset_jumps >= 5 and raw_drift > 2.0):
                        odo_path = odo_raw_path
            except Exception:
                pass
        odometry_df = pd.read_csv(odo_path) if os.path.isfile(odo_path) else None
        span_odo, _n_odo = _odometry_aabb_span(session_dir)

        remaining_budget = max(0.0, PUBLISH_WALL_S - (time.monotonic() - t_start))
        estimator = ServerSideVioEstimator()
        res = estimator.process_session(
            phone_imu_df=phone_imu_df,
            hub_imu_df=hub_imu_df,
            spad_lidar_df=spad_lidar_df,
            rgb_images=image_paths,
            frame_timestamps=frame_timestamps,
            frame_ids=frame_ids,
            intrinsics=K,
            T_bc=T_bc,
            T_lidar_camera=T_lidar_camera,
            flip_h=flip_h,
            flip_v=flip_v,
            rot_deg=rot_deg,
            R_phone_hub=R_phone_hub,
            max_wall_time_s=remaining_budget,
            rays=rays,
            ray_frame=ray_frame,
            span_odo=span_odo,
            odometry_df=odometry_df,
        )

        del phone_imu_df, hub_imu_df, spad_lidar_df, estimator, image_paths, frame_timestamps, frame_ids
        import gc
        gc.collect()

        timings = dict(res.get("_timings", {})) if isinstance(res, dict) else {}
        timings["publish_total"] = time.monotonic() - t_start

        # Enforce wall clock limit when estimator timed out or returned no trajectory
        has_completed_traj = (
            isinstance(res, dict)
            and res.get("status") == "success"
            and bool(res.get("trajectory"))
        )
        if (isinstance(res, dict) and res.get("status") == "timeout") or (
            (time.monotonic() - t_start > PUBLISH_WALL_S) and not has_completed_traj
        ):
            _unlink_csv()
            timings["publish_total"] = time.monotonic() - t_start
            _write_vio_diagnostics(session_dir, False, "wall_clock_exceeded", _make_default_gates(), timings)
            return False

        trajectory = res.get("trajectory", []) if isinstance(res, dict) else []
        gate_stats = res.get("_gate_stats", {}) if isinstance(res, dict) else {}
        gravity = res.get("gravity", [0.0, 0.0, 0.0]) if isinstance(res, dict) else [0.0, 0.0, 0.0]
        if trajectory:
            try:
                pd.DataFrame(trajectory).to_csv(os.path.join(session_dir, "processed_vio_raw.csv"), index=False)
            except Exception:
                pass

        gates: dict[str, Any] = {}

        # 1. Trajectory rows & finite poses
        n_traj = len(trajectory)
        frames = [r.get("frame") for r in trajectory]
        unique_frames = (len(frames) == len(set(frames))) and (None not in frames)
        ok_traj = (n_traj >= 30) and unique_frames
        gates["trajectory_rows"] = {"ok": bool(ok_traj), "n": int(n_traj)}

        finite_poses = True
        if n_traj == 0:
            finite_poses = False
        else:
            for row in trajectory:
                for k in ("x", "y", "z", "qx", "qy", "qz", "qw"):
                    v = row.get(k)
                    if v is None or not (isinstance(v, (int, float)) and np.isfinite(v)):
                        finite_poses = False
                        break
                if not finite_poses:
                    break
        if not (isinstance(gravity, (list, tuple, np.ndarray)) and len(gravity) == 3 and all(isinstance(g, (int, float)) and np.isfinite(g) for g in gravity)):
            finite_poses = False
        gates["finite_poses"] = {"ok": bool(finite_poses)}

        # 2. Median ACTIVE tracks >= 15 on >= 70% of frames
        median_active = float(gate_stats.get("median_active", 0.0))
        frac_ge_15 = float(gate_stats.get("frac_ge_15", 0.0))
        ok_active = (median_active >= 15.0) and (frac_ge_15 >= 0.70)
        gates["median_active_tracks"] = {
            "ok": bool(ok_active),
            "value": median_active,
            "frac_ge_15": frac_ge_15,
        }

        # 3. Unique SPAD landmarks >= 8, median SPAD >= 5
        unique_spad = int(gate_stats.get("unique_spad", 0))
        median_spad = float(gate_stats.get("median_spad", 0.0))
        ok_spad = (unique_spad >= 8) and (median_spad >= 5.0)
        gates["spad_landmarks"] = {
            "ok": bool(ok_spad),
            "unique": unique_spad,
            "median_per_frame": median_spad,
        }

        # 4. Ecological motion: p99 speed <= 2.5 m/s, p99 delta_theta <= 25 deg, jump_dt check
        if n_traj >= 2:
            speeds = []
            dthetas = []
            jump_count = 0
            total_transitions = len(trajectory) - 1
            for i in range(total_transitions):
                curr = trajectory[i]
                nxt = trajectory[i + 1]
                t_curr = float(curr.get("timestamp", curr.get("device_timestamp_ns", 0) / 1e9))
                t_nxt = float(nxt.get("timestamp", nxt.get("device_timestamp_ns", 0) / 1e9))
                dt = t_nxt - t_curr
                p_curr = np.array([curr["x"], curr["y"], curr["z"]], dtype=float)
                p_nxt = np.array([nxt["x"], nxt["y"], nxt["z"]], dtype=float)
                dp = float(np.linalg.norm(p_nxt - p_curr))
                speeds.append(dp / max(dt, 1e-3))
                if dt > 0.1 and round(dp, 2) > 0.20:
                    jump_count += 1

                q_curr = np.array([curr["qx"], curr["qy"], curr["qz"], curr["qw"]], dtype=float)
                q_nxt = np.array([nxt["qx"], nxt["qy"], nxt["qz"], nxt["qw"]], dtype=float)
                nc = np.linalg.norm(q_curr)
                nn = np.linalg.norm(q_nxt)
                if nc > 1e-6 and nn > 1e-6:
                    dot = np.clip(np.abs(np.dot(q_curr / nc, q_nxt / nn)), 0.0, 1.0)
                    dthetas.append(float(np.degrees(2.0 * np.arccos(dot))))
                else:
                    dthetas.append(0.0)

            p99_speed = float(np.percentile(speeds, 99)) if speeds else 0.0
            p99_dtheta = float(np.percentile(dthetas, 99)) if dthetas else 0.0
            jump_ratio = float(jump_count) / float(max(1, total_transitions))
            ok_speed = (p99_speed <= 2.5)
            ok_dtheta = (p99_dtheta <= 25.0)
            ok_jump = (jump_ratio <= 0.01)
        else:
            p99_speed = 0.0
            p99_dtheta = 0.0
            ok_speed = False
            ok_dtheta = False
            ok_jump = False

        gates["speed_p99_mps"] = {"ok": bool(ok_speed), "value": p99_speed}
        gates["dtheta_p99_deg"] = {"ok": bool(ok_dtheta), "value": p99_dtheta}
        gates["jump_dt"] = {"ok": bool(ok_jump)}

        vio_xyz = np.zeros((0, 3), dtype=np.float64)
        if n_traj > 0:
            vio_xyz = np.array(
                [[row.get("x"), row.get("y"), row.get("z")] for row in trajectory],
                dtype=np.float64,
            )
        span_v = _aabb_span_xyz(vio_xyz)
        span_xy_v, span_z_v = _aabb_span_decoupled(vio_xyz)
        span_xy_o, span_z_o, _n_odo = _odometry_aabb_span_decoupled(session_dir)
        span_o, _ = _odometry_aabb_span(session_dir)
        if span_xy_o is None:
            gates["trajectory_span"] = {
                "ok": bool(span_z_v <= 2.50),
                "span_xyz_m": float(span_v),
                "span_xy_m": float(span_xy_v),
                "span_z_m": float(span_z_v),
                "span_odo_m": 0.0,
                "span_ratio": None,
                "skipped": True,
            }
        else:
            thresh_xy = max(1.8 * float(span_xy_o), float(span_xy_o) + 0.8)
            ok_span = (not (float(span_xy_v) > thresh_xy)) and (span_z_v <= 2.50)
            ratio = (float(span_xy_v) / float(span_xy_o)) if float(span_xy_o) > 0.0 else None
            gates["trajectory_span"] = {
                "ok": bool(ok_span),
                "span_xyz_m": float(span_v),
                "span_xy_m": float(span_xy_v),
                "span_z_m": float(span_z_v),
                "span_odo_m": float(span_xy_o),
                "span_ratio": ratio,
                "skipped": False,
            }

        # 5. Gravity norm in [8.0, 11.0]
        g_arr = np.asarray(gravity, dtype=float)
        if np.all(np.isfinite(g_arr)) and g_arr.size == 3:
            g_norm = float(np.linalg.norm(g_arr))
            ok_grav = (8.0 <= g_norm <= 11.0)
        else:
            g_norm = 0.0
            ok_grav = False
        gates["gravity"] = {"ok": bool(ok_grav), "norm": g_norm}

        # 6. Visual accept frames fraction >= 0.50
        visual_accept_frac = float(gate_stats.get("visual_accept_frac", 0.0))
        ok_visual = (visual_accept_frac >= 0.50)
        gates["visual_accept_frames"] = {"ok": bool(ok_visual), "frac": visual_accept_frac}
        gates["spad_scale_final"] = {"ok": True, "value": float(gate_stats.get("sl_final", 1.0))}

        gate_order = [
            "trajectory_rows",
            "finite_poses",
            "median_active_tracks",
            "spad_landmarks",
            "speed_p99_mps",
            "dtheta_p99_deg",
            "jump_dt",
            "trajectory_span",
            "gravity",
            "visual_accept_frames",
        ]
        first_fail = None
        for gname in gate_order:
            if not gates[gname]["ok"]:
                first_fail = gname
                break

        if first_fail is not None:
            _unlink_csv()
            timings["publish_total"] = time.monotonic() - t_start
            _write_vio_diagnostics(session_dir, False, first_fail, gates, timings)
            return False

        # All gates passed! Write processed_vio.csv
        rows = []
        g_list = [float(gravity[0]), float(gravity[1]), float(gravity[2])]
        for idx, item in enumerate(trajectory):
            dev_ts = item.get("device_timestamp_ns")
            if dev_ts is None:
                dev_ts = int(round(float(item.get("timestamp", 0.0)) * 1e9))
            frame_val = item.get("frame")
            if frame_val is None:
                frame_val = idx
            row_dict = {
                "device_timestamp_ns": int(dev_ts),
                "frame": int(frame_val),
                "x": float(item["x"]),
                "y": float(item["y"]),
                "z": float(item["z"]),
                "qx": float(item["qx"]),
                "qy": float(item["qy"]),
                "qz": float(item["qz"]),
                "qw": float(item["qw"]),
                "grav_x": g_list[0],
                "grav_y": g_list[1],
                "grav_z": g_list[2],
            }
            if "is_frozen_interpolated" in item:
                row_dict["is_frozen_interpolated"] = int(item["is_frozen_interpolated"])
            rows.append(row_dict)
        vio_df = pd.DataFrame(rows)
        raw_vio_path = os.path.join(session_dir, "processed_vio_raw.csv")
        tmp_raw_path = raw_vio_path + ".tmp"
        vio_df.to_csv(tmp_raw_path, index=False)
        os.replace(tmp_raw_path, raw_vio_path)
        num_planes_pgo = 0
        try:
            from app.services.vio_core.pose_graph_optimizer import (
                _atomic_write_csv_and_pgo_metadata,
                optimize_vio_submap_coplanar_pgo,
            )

            vio_df = optimize_vio_submap_coplanar_pgo(session_dir, vio_df)
            num_planes_pgo = int(vio_df.attrs.get("pgo_num_planes", 0))
            if len(vio_df) == len(trajectory):
                x_col = vio_df["x"].to_numpy(dtype=np.float64)
                y_col = vio_df["y"].to_numpy(dtype=np.float64)
                z_col = vio_df["z"].to_numpy(dtype=np.float64)
                has_q = all(c in vio_df.columns for c in ("qx", "qy", "qz", "qw"))
                if has_q:
                    qx_col = vio_df["qx"].to_numpy(dtype=np.float64)
                    qy_col = vio_df["qy"].to_numpy(dtype=np.float64)
                    qz_col = vio_df["qz"].to_numpy(dtype=np.float64)
                    qw_col = vio_df["qw"].to_numpy(dtype=np.float64)
                for idx_t, item in enumerate(trajectory):
                    item["x"] = float(x_col[idx_t])
                    item["y"] = float(y_col[idx_t])
                    item["z"] = float(z_col[idx_t])
                    if has_q:
                        item["qx"] = float(qx_col[idx_t])
                        item["qy"] = float(qy_col[idx_t])
                        item["qz"] = float(qz_col[idx_t])
                        item["qw"] = float(qw_col[idx_t])
            _atomic_write_csv_and_pgo_metadata(
                session_dir,
                vio_df,
                num_planes=num_planes_pgo,
                write_raw_backup=False,
            )
        except Exception as pgo_exc:
            logger.warning("Submap coplanar PGO skipped in publish_session_vio: %s", pgo_exc)
            tmp_vio_path = vio_csv_path + ".tmp"
            vio_df.to_csv(tmp_vio_path, index=False)
            os.replace(tmp_vio_path, vio_csv_path)
        timings["publish_total"] = time.monotonic() - t_start
        _write_vio_diagnostics(session_dir, True, None, gates, timings)
        return True

    except Exception as exc:
        _unlink_csv()
        _write_vio_diagnostics(
            session_dir, False, f"exception:{type(exc).__name__}", _make_default_gates()
        )
        return False

