from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from app.services.calibration import (
    TOF_Z_MAX_M,
    TOF_Z_MIN_M,
    VL53L8CX_VALID_STATUSES,
    chain_wahba_to_lidar_camera_extrinsics,
    extract_lidar_display_metadata,
    load_camera_intrinsics,
    load_processed_lidar_for_tof,
    load_session_extrinsics,
    normalize_quaternions_vectorized,
    probe_session_image_size,
    project_lidar_rays,
    remap_lidar_zones_to_camera_frame,
    resolve_sensor_to_vio_rotation,
)
from app.services.plane_segmentation import is_usable_gravity, resolve_gravity_vector
from app.services.reconstruction_concurrency import get_gpu_vram_gb

SELECTOR_VERSION = "unified_surface_voxel_v1"

_VALID_RGB_EXTS = (".jpg", ".jpeg", ".png")
_SYNTHETIC_HFOV_DEG = 65.0
_DEFAULT_MAX_DELTA_NANOS = 50_000_000
_DEFAULT_DT_LIDAR_S = 1.0 / 15.0
_MIN_DT_S = 1e-3
_IMMERKAER_KERNEL_F32 = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float32,
)
_GRAY_LEVELS = np.arange(256, dtype=np.float64)
_GRAY_NORM = _GRAY_LEVELS / 255.0
_IN_WELL_LUT = ((_GRAY_NORM > (1.0 / 32.0)) & (_GRAY_NORM < (1.0 - 1.0 / 32.0))).astype(np.float64)
_WELL_CURVE_LUT = np.sqrt(np.maximum(0.0, 4.0 * _GRAY_NORM * (1.0 - _GRAY_NORM)))
_GL_TO_CV_DIAG = np.diag([1.0, -1.0, -1.0])


@dataclass
class KeyframeSelectionConfig:
    """Physical sensor constants for unified RGB-LiDAR keyframe selection."""

    spad_fov_deg: float = 45.0
    spad_grid_n: int = 8
    sigma_tof_m: float = 0.025
    sigma_mvs_m: float = 0.030
    sigma_p_vio_m: float = 0.015
    d_vio_m2_per_s: float = 2.5e-5
    stage2_time_budget_s: float = 1.5
    est_decode_ms: float = 3.0


@dataclass
class KeyframeBudget:
    """Hardware- and scene-complexity-adaptive keyframe budgets."""

    vram_gb: float
    tier_name: str
    vggt_hw_cap: int
    depthor_hw_cap: int
    target_vggt: int
    target_depthor: int
    nu_scene: float
    room_complexity: float


@dataclass
class KeyframeSelectionResult:
    """Output container for unified keyframe selection across VGGT and Depthor+."""

    vggt_keyframes: list[dict[str, Any]]
    depthor_keyframes: list[dict[str, Any]]
    budget: KeyframeBudget
    diagnostics: dict[str, Any]


def _load_json_dict(path: str) -> dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_pinhole_rays(rays: np.ndarray) -> np.ndarray:
    arr = np.asarray(rays, dtype=np.float64)
    z_abs = np.abs(arr[:, 2:3])
    return np.where(z_abs > 1e-6, arr / np.maximum(z_abs, 1e-6), arr)


def _is_valid_matrix(arr: Any, shape: tuple[int, ...]) -> bool:
    if arr is None:
        return False
    try:
        np_arr = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return np_arr.shape == shape and bool(np.all(np.isfinite(np_arr)))


def _coerce_rot_deg(val: Any, default: int = 90) -> int:
    if val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _build_lidar_frame_index(df: pd.DataFrame) -> dict[int, int] | None:
    if "matched_frame" not in df.columns:
        return None
    mf = pd.to_numeric(df["matched_frame"], errors="coerce").to_numpy(dtype=np.float64)
    delta = (
        np.abs(pd.to_numeric(df["match_delta_nanos"], errors="coerce").to_numpy(dtype=np.float64))
        if "match_delta_nanos" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    frame_index: dict[int, int] = {}
    for iloc_i in range(len(mf)):
        val = float(mf[iloc_i])
        if not math.isfinite(val) or val < 0.0:
            continue
        key = int(round(val))
        cur_delta = float(delta[iloc_i]) if math.isfinite(float(delta[iloc_i])) else float("inf")
        if key not in frame_index:
            frame_index[key] = iloc_i
        else:
            prev_raw = float(delta[frame_index[key]])
            prev_delta = prev_raw if math.isfinite(prev_raw) else float("inf")
            if cur_delta < prev_delta:
                frame_index[key] = iloc_i
    return frame_index


def _normalize_lidar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    rename_map: dict[str, str] = {}
    if "distance_0" not in out.columns and "d0" in out.columns:
        for z in range(64):
            if f"d{z}" in out.columns and f"distance_{z}" not in out.columns:
                rename_map[f"d{z}"] = f"distance_{z}"
            if f"s{z}" in out.columns and f"status_{z}" not in out.columns:
                rename_map[f"s{z}"] = f"status_{z}"
    if rename_map:
        out = out.rename(columns=rename_map)

    dist_cols = [f"distance_{z}" for z in range(64) if f"distance_{z}" in out.columns]
    if len(dist_cols) == 64:
        d_mat = out[dist_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        pos_d = d_mat[np.isfinite(d_mat) & (d_mat > 0.0)]
        if pos_d.size > 0 and float(np.nanmedian(pos_d)) > 20.0:
            if out is df:
                out = df.copy()
            d_mat = d_mat / 1000.0
            for z, col in enumerate(dist_cols):
                out[col] = d_mat[:, z]
    return out


def _resolve_display_metadata(
    manifest: dict[str, Any],
    proc_ext: dict[str, Any],
    explicit_pack: dict[str, Any] | None = None,
) -> tuple[bool, bool, int]:
    ext_fh = proc_ext.get("lidar_heatmap_display_flip_h", proc_ext.get("flip_h"))
    ext_fv = proc_ext.get("lidar_heatmap_display_flip_v", proc_ext.get("flip_v"))
    ext_rot = proc_ext.get("camera_sensor_to_display_rotation_deg", proc_ext.get("rot_deg"))

    def_fh = bool(ext_fh) if ext_fh is not None else False
    def_fv = bool(ext_fv) if ext_fv is not None else False
    def_rot = _coerce_rot_deg(ext_rot, default=90)

    flip_h, flip_v, rot_deg = extract_lidar_display_metadata(
        manifest if manifest else None,
        default_flip_h=def_fh,
        default_flip_v=def_fv,
        default_rot_deg=def_rot,
    )
    if isinstance(explicit_pack, dict):
        if explicit_pack.get("flip_h") is not None:
            flip_h = bool(explicit_pack["flip_h"])
        if explicit_pack.get("flip_v") is not None:
            flip_v = bool(explicit_pack["flip_v"])
        pack_rot = explicit_pack.get(
            "rot_deg",
            explicit_pack.get("camera_sensor_to_display_rotation_deg"),
        )
        if pack_rot is not None:
            rot_deg = _coerce_rot_deg(pack_rot, default=rot_deg)
    return bool(flip_h), bool(flip_v), int(rot_deg)


def _resolve_session_lidar_pack(
    session_dir: str,
    lidar_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve session LiDAR DataFrame, camera extrinsics, pinhole rays, and display flips."""
    manifest = _load_json_dict(os.path.join(session_dir, "manifest.json")) if session_dir else {}
    proc_ext = _load_json_dict(os.path.join(session_dir, "processed_extrinsics.json")) if session_dir else {}

    candidate_pack = lidar_pack
    if candidate_pack is None and session_dir and os.path.isdir(session_dir):
        try:
            cached_pack = load_processed_lidar_for_tof(session_dir)
            if (
                isinstance(cached_pack, dict)
                and isinstance(cached_pack.get("df"), pd.DataFrame)
                and not cached_pack["df"].empty
            ):
                candidate_pack = cached_pack
        except Exception:
            candidate_pack = None

    if (
        isinstance(candidate_pack, dict)
        and isinstance(candidate_pack.get("df"), pd.DataFrame)
        and not candidate_pack["df"].empty
        and _is_valid_matrix(candidate_pack.get("T_lidar_camera"), (4, 4))
        and _is_valid_matrix(candidate_pack.get("rays"), (64, 3))
    ):
        flip_h, flip_v, rot_deg = _resolve_display_metadata(manifest, proc_ext, explicit_pack=candidate_pack)
        df_norm = _normalize_lidar_dataframe(candidate_pack["df"])
        frame_index = candidate_pack.get("frame_index")
        if frame_index is None:
            frame_index = _build_lidar_frame_index(df_norm)
        return {
            "df": df_norm,
            "T_lidar_camera": np.asarray(candidate_pack["T_lidar_camera"], dtype=np.float64).copy(),
            "rays": _normalize_pinhole_rays(candidate_pack["rays"]),
            "flip_h": flip_h,
            "flip_v": flip_v,
            "rot_deg": rot_deg,
            "frame_index": frame_index,
        }

    flip_h, flip_v, rot_deg = _resolve_display_metadata(manifest, proc_ext)

    if session_dir and os.path.isdir(session_dir):
        try:
            _, T_lidar, meta = load_session_extrinsics(session_dir)
        except Exception:
            T_lidar = np.eye(4, dtype=np.float64)
            meta = {}
    else:
        T_lidar = np.eye(4, dtype=np.float64)
        meta = {}

    if _is_valid_matrix(proc_ext.get("T_lidar_camera"), (4, 4)):
        T_lidar = np.asarray(proc_ext["T_lidar_camera"], dtype=np.float64)
    else:
        R0 = T_lidar[:3, :3]
        if (not bool(meta.get("extrinsics_calibrated"))) and (R0[0, 0] < -0.5) and (R0[1, 1] < -0.5):
            raw_ext = _load_json_dict(os.path.join(session_dir, "lidar_camera_extrinsics.json")) if session_dir else {}
            R_ph_raw = proc_ext.get("R_phone_hub", raw_ext.get("R_phone_hub"))
            R_phone_hub = np.asarray(R_ph_raw, dtype=np.float64) if _is_valid_matrix(R_ph_raw, (3, 3)) else None
            T_lidar = chain_wahba_to_lidar_camera_extrinsics(
                T_lidar,
                R_phone_hub,
                rot_deg=rot_deg,
                extrinsics_calibrated=meta.get("extrinsics_calibrated"),
            )

    proc_intr = _load_json_dict(os.path.join(session_dir, "processed_lidar_intrinsics.json")) if session_dir else {}
    if _is_valid_matrix(proc_intr.get("rays"), (64, 3)):
        rays_raw = np.asarray(proc_intr["rays"], dtype=np.float64)
    elif _is_valid_matrix(meta.get("rays"), (64, 3)):
        rays_raw = np.asarray(meta["rays"], dtype=np.float64)
    else:
        rays_raw = project_lidar_rays(pinhole=True, fov_deg=45.0)
    rays = _normalize_pinhole_rays(rays_raw)

    df_out: pd.DataFrame | None = None
    frame_index: dict[int, int] | None = None
    if session_dir and os.path.isdir(session_dir):
        for csv_name in ("processed_lidar.csv", "lidar.csv"):
            csv_path = os.path.join(session_dir, csv_name)
            if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
                try:
                    loaded = pd.read_csv(csv_path)
                    if not loaded.empty:
                        df_out = _normalize_lidar_dataframe(loaded)
                        frame_index = _build_lidar_frame_index(df_out)
                        break
                except Exception:
                    continue

    return {
        "df": df_out,
        "T_lidar_camera": np.asarray(T_lidar, dtype=np.float64),
        "rays": rays,
        "flip_h": flip_h,
        "flip_v": flip_v,
        "rot_deg": rot_deg,
        "frame_index": frame_index,
    }


def compute_spherical_fov_grid_dims(
    session_dir: str | None = None,
    K: np.ndarray | None = None,
    img_h: int | None = None,
    img_w: int | None = None,
    rot_deg: int | None = None,
) -> tuple[int, int, float]:
    """Derive spherical grid (N_yaw, N_pitch, cone_half_angle_deg) from camera intrinsics K
    and upright image dimensions (H_up, W_up) for target MVS overlap rho_yaw=0.43, rho_pitch=0.64.
    Defaults cleanly to (12, 5, 25.0) when intrinsics are unavailable."""
    default_grid = (12, 5, 25.0)
    try:
        if K is None and session_dir is not None:
            k_path = os.path.join(session_dir, "camera_matrix.csv")
            if os.path.isfile(k_path):
                K = load_camera_intrinsics(k_path)
        if K is None:
            return default_grid
        K_arr = np.asarray(K, dtype=np.float64)
        if K_arr.shape != (3, 3):
            return default_grid

        if rot_deg is None and session_dir is not None:
            manifest = _load_json_dict(os.path.join(session_dir, "manifest.json"))
            _, _, r_deg = extract_lidar_display_metadata(manifest if manifest else None, default_rot_deg=90)
            rot_deg = r_deg % 360
        elif rot_deg is not None:
            rot_deg = int(round(float(rot_deg))) % 360
        else:
            rot_deg = 90

        fx = float(K_arr[0, 0])
        fy = float(K_arr[1, 1])
        cx = float(K_arr[0, 2])
        cy = float(K_arr[1, 2])
        if fx <= 10.0 or fy <= 10.0:
            return default_grid

        if (img_w is None or img_w <= 16 or img_h is None or img_h <= 16) and session_dir is not None:
            rgb_dir_probe = os.path.join(session_dir, "rgb")
            if os.path.isdir(rgb_dir_probe):
                try:
                    for fn_p in sorted(os.listdir(rgb_dir_probe)):
                        if fn_p.lower().endswith(_VALID_RGB_EXTS):
                            with Image.open(os.path.join(rgb_dir_probe, fn_p)) as im_p:
                                w_p, h_p = im_p.size
                                if w_p > 16 and h_p > 16:
                                    img_w, img_h = w_p, h_p
                            break
                except Exception:
                    pass
        w_sens = float(img_w) if (img_w is not None and img_w > 16) else (2.0 * cx if cx > 10.0 else 640.0)
        h_sens = float(img_h) if (img_h is not None and img_h > 16) else (2.0 * cy if cy > 10.0 else 480.0)
        if rot_deg in (90, 270):
            w_up, h_up = h_sens, w_sens
            f_up_x, f_up_y = fy, fx
        else:
            w_up, h_up = w_sens, h_sens
            f_up_x, f_up_y = fx, fy

        fov_yaw_deg = float(np.degrees(2.0 * np.arctan(w_up / (2.0 * f_up_x))))
        fov_pitch_deg = float(np.degrees(2.0 * np.arctan(h_up / (2.0 * f_up_y))))
        if not (25.0 <= fov_yaw_deg <= 110.0 and 25.0 <= fov_pitch_deg <= 110.0):
            return default_grid

        step_yaw = (1.0 - 0.43) * fov_yaw_deg
        step_pitch = (1.0 - 0.64) * fov_pitch_deg
        n_yaw = int(np.clip(round(360.0 / max(step_yaw, 15.0)), 8, 16))
        n_pitch = int(np.clip(round(120.0 / max(step_pitch, 12.0)), 3, 7))
        if 38.0 <= fov_yaw_deg <= 56.0:
            n_yaw = 12
        if 58.0 <= fov_pitch_deg <= 72.0:
            n_pitch = 5
        cone_deg = float(np.clip(0.5 * fov_yaw_deg, 20.0, 28.0))
        if abs(cone_deg - 25.0) <= 2.5:
            cone_deg = 25.0
        return n_yaw, n_pitch, cone_deg
    except Exception:
        return default_grid


def _resolve_effective_intrinsics(
    session_dir: str,
    K: np.ndarray | None,
) -> tuple[np.ndarray, int, int]:
    K_valid: np.ndarray | None = None
    if K is not None and _is_valid_matrix(K, (3, 3)):
        cand = np.asarray(K, dtype=np.float64)
        if cand[0, 0] > 0.0 and cand[1, 1] > 0.0:
            K_valid = cand
    if K_valid is None and session_dir:
        k_path = os.path.join(session_dir, "camera_matrix.csv")
        if os.path.isfile(k_path):
            try:
                K_valid = load_camera_intrinsics(k_path)
            except Exception:
                K_valid = None

    w_sens, h_sens = probe_session_image_size(session_dir=session_dir, K=K_valid)
    w_sens = max(int(w_sens), 16)
    h_sens = max(int(h_sens), 16)

    if K_valid is None:
        f_syn = (0.5 * float(w_sens)) / float(np.tan(np.deg2rad(0.5 * _SYNTHETIC_HFOV_DEG)))
        K_valid = np.array(
            [
                [f_syn, 0.0, 0.5 * float(w_sens)],
                [0.0, f_syn, 0.5 * float(h_sens)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return K_valid, w_sens, h_sens


def _scan_rgb_dir(session_dir: str) -> dict[str, str]:
    rgb_dir = os.path.join(session_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        return {}
    stem_map: dict[str, str] = {}
    ext_rank = {".jpg": 0, ".jpeg": 1, ".png": 2}
    stem_rank: dict[str, int] = {}
    with os.scandir(rgb_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            stem, ext = os.path.splitext(entry.name)
            ext_l = ext.lower()
            if ext_l not in ext_rank:
                continue
            rank = ext_rank[ext_l]
            if stem not in stem_map or rank < stem_rank[stem]:
                stem_map[stem] = entry.path
                stem_rank[stem] = rank
    return stem_map


def _normalize_timestamps_to_seconds(
    ts_raw: np.ndarray,
    pos: np.ndarray,
    has_device_ts_ns: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (raw_ts_int, ts_s, t_mono, ts_diff_to_s)."""
    n = len(ts_raw)
    if n >= 2:
        dt_raw = float(np.median(np.diff(ts_raw)))
        dt_abs = float(np.median(np.abs(np.diff(ts_raw))))
        dp_med = float(np.median(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    else:
        dt_raw = 0.0
        dt_abs = 0.0
        dp_med = 0.0
    med_abs = float(np.median(np.abs(ts_raw))) if n > 0 else 0.0
    max_abs = float(np.max(np.abs(ts_raw))) if n > 0 else 0.0

    unit_index_mode = (
        has_device_ts_ns
        and max_abs < 1e6
        and n >= 2
        and bool(np.isclose(dt_raw, 1.0))
        and dp_med > 0.01
    )
    if unit_index_mode:
        ts_s = ts_raw / 30.0
        scale_to_ns = 1.0
        ts_diff_to_s = 1.0 / 30.0
    elif dt_abs >= 1e5 or med_abs >= 1e11:
        ts_s = ts_raw * 1e-9
        scale_to_ns = 1.0
        ts_diff_to_s = 1e-9
    else:
        ts_s = ts_raw * 1.0
        scale_to_ns = 1e9
        ts_diff_to_s = 1.0 if has_device_ts_ns else 1e-9

    if has_device_ts_ns:
        raw_ts_int = np.rint(ts_raw).astype(np.int64)
    else:
        raw_ts_int = np.rint(ts_raw * scale_to_ns).astype(np.int64)

    t_mono = np.empty(n, dtype=np.float64)
    if n == 1:
        t_mono[0] = float(ts_s[0])
    else:
        raw_dts = np.diff(ts_s)
        pos_dts = raw_dts[raw_dts > 0.0]
        fallback_dt = max(_MIN_DT_S, float(np.median(pos_dts))) if pos_dts.size > 0 else (1.0 / 30.0)
        step_dts = np.where(raw_dts > 0.0, np.maximum(raw_dts, _MIN_DT_S), fallback_dt)
        t_mono[0] = float(ts_s[0])
        t_mono[1:] = float(ts_s[0]) + np.cumsum(step_dts)

    return raw_ts_int, ts_s, t_mono, ts_diff_to_s


def _align_pose_rotations(
    pose_df: pd.DataFrame,
    q_norm: np.ndarray,
    rot_deg: int,
    w_sens: int,
    h_sens: int,
) -> tuple[np.ndarray, np.ndarray]:
    R_wc = Rotation.from_quat(q_norm).as_matrix()
    cam_conv = pose_df.attrs.get("camera_frame_convention")
    pose_source = pose_df.attrs.get("pose_source")
    if cam_conv == "sensor_opencv" or pose_source == "server_vio":
        return R_wc, q_norm

    R_wc_cv = R_wc @ _GL_TO_CV_DIAG
    g_world = resolve_gravity_vector(pose_df, source=pose_source)
    if not is_usable_gravity(g_world):
        g_world = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    R_dc = resolve_sensor_to_vio_rotation(
        rot_deg,
        img_w=w_sens,
        img_h=h_sens,
        R_wc_all=R_wc_cv,
        g_world=g_world,
        camera_frame_convention=cam_conv,
        pose_df=pose_df,
        pose_source=pose_source,
    )
    if not np.allclose(R_dc, np.eye(3)):
        R_wc_cv = R_wc_cv @ R_dc
    q_aligned = normalize_quaternions_vectorized(Rotation.from_matrix(R_wc_cv).as_quat())
    return R_wc_cv, q_aligned


def _load_odometry_frame_lookup(session_dir: str) -> tuple[np.ndarray, np.ndarray] | None:
    odo_path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(odo_path) or os.path.getsize(odo_path) == 0:
        return None
    try:
        odo_df = pd.read_csv(odo_path)
    except Exception:
        return None
    if odo_df.empty or "frame" not in odo_df.columns:
        return None
    ts_col = "device_timestamp_ns" if "device_timestamp_ns" in odo_df.columns else ("timestamp" if "timestamp" in odo_df.columns else None)
    if ts_col is None:
        return None
    ts_num = pd.to_numeric(odo_df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    fr_num = pd.to_numeric(odo_df["frame"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(ts_num) & np.isfinite(fr_num)
    if not np.any(valid):
        return None
    ts_v = ts_num[valid]
    dt_v = float(np.median(np.abs(np.diff(ts_v)))) if len(ts_v) >= 2 else 0.0
    scale = 1.0 if (ts_col == "device_timestamp_ns" or dt_v >= 1e5 or float(np.median(np.abs(ts_v))) >= 1e11) else 1e9
    ts_ns = np.rint(ts_v * scale).astype(np.int64)
    fr_int = np.rint(fr_num[valid]).astype(np.int64)
    order = np.argsort(ts_ns)
    return ts_ns[order], fr_int[order]


def _lookup_rgb_for_row(
    rgb_by_stem: dict[str, str],
    raw_ts: int,
    frame_val: int | None,
    row_idx: int,
    pose_source: Any,
    odo_lookup: tuple[np.ndarray, np.ndarray] | None,
    max_delta_nanos: int,
) -> tuple[int | None, str | None, int]:
    if frame_val is not None:
        if frame_val < 0:
            return None, None, 0
        candidates = [
            f"frame_{raw_ts}",
            f"{frame_val:06d}",
            f"frame_{frame_val}",
            f"frame_{frame_val:06d}",
            f"{frame_val}",
        ]
        for stem in candidates:
            path = rgb_by_stem.get(stem)
            if path is not None:
                return frame_val, path, 0
        return None, None, 0

    # No "frame" column in pose_df
    if pose_source != "server_vio" and odo_lookup is not None:
        odo_ts, odo_fr = odo_lookup
        pos = int(np.searchsorted(odo_ts, raw_ts))
        best_j = -1
        best_dt = max_delta_nanos + 1
        for cand_j in (pos - 1, pos):
            if 0 <= cand_j < len(odo_ts):
                dt = abs(int(odo_ts[cand_j]) - int(raw_ts))
                if dt < best_dt:
                    best_dt = dt
                    best_j = cand_j
        if best_j >= 0 and best_dt <= max_delta_nanos:
            mapped_fr = int(odo_fr[best_j])
            if mapped_fr < 0:
                return None, None, 0
            for stem in (f"frame_{raw_ts}", f"{mapped_fr:06d}", f"frame_{mapped_fr}", f"frame_{mapped_fr:06d}"):
                path = rgb_by_stem.get(stem)
                if path is not None:
                    return mapped_fr, path, int(best_dt)
            return None, None, 0

    ts_stem = f"frame_{raw_ts}"
    if ts_stem in rgb_by_stem:
        try:
            parsed = int(ts_stem.replace("frame_", ""))
        except ValueError:
            parsed = row_idx
        return max(0, parsed), rgb_by_stem[ts_stem], 0

    for stem in (f"{row_idx:06d}", f"frame_{row_idx}", f"frame_{row_idx:06d}", f"{row_idx}"):
        path = rgb_by_stem.get(stem)
        if path is not None:
            return row_idx, path, 0
    return None, None, 0


def _prepare_lidar_timeline(
    lidar_df: pd.DataFrame | None,
    pose_span_m: float,
) -> dict[str, Any]:
    fallback_z = max(pose_span_m, 1.0)
    if lidar_df is None or lidar_df.empty:
        return {
            "has_lidar": False,
            "ts_ns": np.zeros(0, dtype=np.int64),
            "d_mat": np.zeros((0, 64), dtype=np.float64),
            "s_mat": np.zeros((0, 64), dtype=np.int64),
            "z_bar": fallback_z,
            "d_nom": fallback_z,
            "dt_lidar_s": _DEFAULT_DT_LIDAR_S,
            "row_order": np.zeros(0, dtype=np.int64),
        }

    ts_col = None
    for cand_col in (
        "device_timestamp_ns",
        "lidar_android_timestamp_ns",
        "mobile_receive_timestamp_nanos",
        "timestamp",
    ):
        if cand_col in lidar_df.columns:
            ts_col = cand_col
            break

    dist_cols = [f"distance_{z}" for z in range(64) if f"distance_{z}" in lidar_df.columns]
    stat_cols = [f"status_{z}" for z in range(64) if f"status_{z}" in lidar_df.columns]
    if ts_col is None or len(dist_cols) != 64:
        return {
            "has_lidar": False,
            "ts_ns": np.zeros(0, dtype=np.int64),
            "d_mat": np.zeros((0, 64), dtype=np.float64),
            "s_mat": np.zeros((0, 64), dtype=np.int64),
            "z_bar": fallback_z,
            "d_nom": fallback_z,
            "dt_lidar_s": _DEFAULT_DT_LIDAR_S,
            "row_order": np.zeros(0, dtype=np.int64),
        }

    ts_num = pd.to_numeric(lidar_df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    d_mat = lidar_df[dist_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if len(stat_cols) == 64:
        s_mat = np.rint(
            lidar_df[stat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        ).astype(np.int64)
    else:
        s_mat = np.full(d_mat.shape, 5, dtype=np.int64)

    valid_ts = np.isfinite(ts_num)
    if not np.any(valid_ts):
        return {
            "has_lidar": False,
            "ts_ns": np.zeros(0, dtype=np.int64),
            "d_mat": np.zeros((0, 64), dtype=np.float64),
            "s_mat": np.zeros((0, 64), dtype=np.int64),
            "z_bar": fallback_z,
            "d_nom": fallback_z,
            "dt_lidar_s": _DEFAULT_DT_LIDAR_S,
            "row_order": np.zeros(0, dtype=np.int64),
        }

    ts_v = ts_num[valid_ts]
    d_mat = d_mat[valid_ts]
    s_mat = s_mat[valid_ts]

    dt_abs = float(np.median(np.abs(np.diff(ts_v)))) if len(ts_v) >= 2 else 0.0
    med_abs = float(np.median(np.abs(ts_v)))
    if ts_col == "timestamp" and dt_abs < 1e5 and med_abs < 1e11:
        ts_ns = np.rint(ts_v * 1e9).astype(np.int64)
    else:
        ts_ns = np.rint(ts_v).astype(np.int64)

    order = np.argsort(ts_ns, kind="mergesort")
    ts_ns = ts_ns[order]
    d_mat = d_mat[order]
    s_mat = s_mat[order]

    valid_s5 = np.isfinite(d_mat) & (d_mat > TOF_Z_MIN_M) & (d_mat < TOF_Z_MAX_M) & (s_mat == 5)
    all_s5 = d_mat[valid_s5]
    if all_s5.size > 0:
        z_bar = max(float(np.median(all_s5)), TOF_Z_MIN_M)
        d_nom = max(float(np.percentile(all_s5, 75)), z_bar)
    else:
        z_bar = fallback_z
        d_nom = fallback_z

    if len(ts_ns) >= 2:
        diffs = np.diff(ts_ns)
        pos_diffs = diffs[diffs > 0]
        if pos_diffs.size > 0:
            med_diff = float(np.median(pos_diffs))
            dt_lidar_s = max(_MIN_DT_S, med_diff * 1e-9 if med_diff >= 1e5 else _DEFAULT_DT_LIDAR_S)
        else:
            dt_lidar_s = _DEFAULT_DT_LIDAR_S
    else:
        dt_lidar_s = _DEFAULT_DT_LIDAR_S

    return {
        "has_lidar": True,
        "ts_ns": ts_ns,
        "d_mat": d_mat,
        "s_mat": s_mat,
        "valid_s5": valid_s5,
        "z_bar": z_bar,
        "d_nom": d_nom,
        "dt_lidar_s": dt_lidar_s,
    }


def _match_lidar_packets(
    raw_ts_ns: np.ndarray,
    lidar_info: dict[str, Any],
    max_delta_nanos: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (matched_idx, dt_lr_ns, local_z_arr) for all valid pose rows."""
    n = len(raw_ts_ns)
    z_bar = float(lidar_info["z_bar"])
    matched_idx = np.full(n, -1, dtype=np.int64)
    dt_lr_ns = np.zeros(n, dtype=np.int64)
    z_arr = np.full(n, z_bar, dtype=np.float64)

    if not lidar_info["has_lidar"] or len(lidar_info["ts_ns"]) == 0:
        return matched_idx, dt_lr_ns, z_arr

    l_ts = lidar_info["ts_ns"]
    d_mat = lidar_info["d_mat"]
    valid_s5 = lidar_info["valid_s5"]
    n_l = len(l_ts)

    pos = np.searchsorted(l_ts, raw_ts_ns)
    left = np.clip(pos - 1, 0, n_l - 1)
    right = np.clip(pos, 0, n_l - 1)
    dt_left = np.abs(l_ts[left] - raw_ts_ns)
    dt_right = np.abs(l_ts[right] - raw_ts_ns)
    use_right = dt_right < dt_left
    best_j = np.where(use_right, right, left)
    best_dt = np.where(use_right, dt_right, dt_left)

    ok_match = best_dt <= max_delta_nanos
    matched_idx[ok_match] = best_j[ok_match]
    dt_lr_ns[ok_match] = best_dt[ok_match]

    matched_rows = np.flatnonzero(ok_match)
    if matched_rows.size > 0:
        cand_j = best_j[matched_rows]
        s5_counts = np.count_nonzero(valid_s5[cand_j], axis=1)
        enough = matched_rows[s5_counts >= 4]
        enough_j = cand_j[s5_counts >= 4]
        for row_i, j in zip(enough.tolist(), enough_j.tolist()):
            z_arr[row_i] = max(float(np.median(d_mat[j, valid_s5[j]])), TOF_Z_MIN_M)

    return matched_idx, dt_lr_ns, z_arr


def _compute_body_kinematics(
    t_mono: np.ndarray,
    pos: np.ndarray,
    R_wc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute camera body-frame angular velocity omega_c (rad/s) and linear velocity v_c (m/s)."""
    n = len(t_mono)
    omega_c = np.zeros((n, 3), dtype=np.float64)
    v_c = np.zeros((n, 3), dtype=np.float64)

    if n >= 3:
        dt_mid = np.maximum(t_mono[2:] - t_mono[:-2], _MIN_DT_S)
        R_rel_mid = np.einsum("nji,njk->nik", R_wc[:-2], R_wc[2:])
        omega_c[1:-1] = Rotation.from_matrix(R_rel_mid).as_rotvec() / dt_mid[:, None]
        v_world_mid = (pos[2:] - pos[:-2]) / dt_mid[:, None]
        v_c[1:-1] = np.einsum("nji,nj->ni", R_wc[1:-1], v_world_mid)

    if n >= 2:
        dt0 = max(float(t_mono[1] - t_mono[0]), _MIN_DT_S)
        omega_c[0] = Rotation.from_matrix(R_wc[0].T @ R_wc[1]).as_rotvec() / dt0
        v_c[0] = R_wc[0].T @ ((pos[1] - pos[0]) / dt0)

        dtn = max(float(t_mono[-1] - t_mono[-2]), _MIN_DT_S)
        omega_c[-1] = Rotation.from_matrix(R_wc[-2].T @ R_wc[-1]).as_rotvec() / dtn
        v_c[-1] = R_wc[-1].T @ ((pos[-1] - pos[-2]) / dtn)

    return omega_c, v_c


def _compute_center_flow_xy(
    omega_c: np.ndarray,
    v_c: np.ndarray,
    z_arr: np.ndarray,
    K_eff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous optical flow (u_dot_cx, v_dot_cy) in px/s at the optical center."""
    inv_z = 1.0 / np.maximum(z_arr, TOF_Z_MIN_M)
    u_dot_cx = -float(K_eff[0, 0]) * (omega_c[:, 1] + v_c[:, 0] * inv_z)
    v_dot_cy = float(K_eff[1, 1]) * (omega_c[:, 0] - v_c[:, 1] * inv_z)
    return u_dot_cx, v_dot_cy


def _compute_flow_speed_rms_from_kinematics(
    omega_c: np.ndarray,
    v_c: np.ndarray,
    z_arr: np.ndarray,
    K_eff: np.ndarray,
    w_sens: int,
    h_sens: int,
) -> tuple[np.ndarray, float]:
    """Compute closed-form pinhole RMS optical-flow speed u_dot_rms (px/s) and Nyquist blur unit."""
    fx = float(K_eff[0, 0])
    fy = float(K_eff[1, 1])
    alpha_x = float(w_sens) / (2.0 * fx)
    alpha_y = float(h_sens) / (2.0 * fy)
    f_geom = float(math.sqrt(fx * fy))

    ax2 = alpha_x * alpha_x
    ay2 = alpha_y * alpha_y
    c_wx = 1.0 + (2.0 / 3.0) * ay2 + (1.0 / 9.0) * ax2 * ay2
    c_wy = 1.0 + (2.0 / 3.0) * ax2 + (1.0 / 9.0) * ax2 * ay2
    c_wz = (ax2 + ay2) / 3.0

    wx, wy, wz = omega_c[:, 0], omega_c[:, 1], omega_c[:, 2]
    vx, vy, vz = v_c[:, 0], v_c[:, 1], v_c[:, 2]
    inv_z2 = 1.0 / np.maximum(z_arr * z_arr, TOF_Z_MIN_M * TOF_Z_MIN_M)

    u_dot_rms = f_geom * np.sqrt(
        np.maximum(
            0.0,
            c_wx * (wx * wx)
            + c_wy * (wy * wy)
            + c_wz * (wz * wz)
            + (vx * vx + vy * vy + c_wz * (vz * vz)) * inv_z2,
        )
    )
    du_nyq = 2.0 * (max(float(w_sens), float(h_sens)) / 640.0)
    return u_dot_rms, max(du_nyq, 1e-6)


def _compute_flow_speed_rms(
    t_mono: np.ndarray,
    pos: np.ndarray,
    R_wc: np.ndarray,
    z_arr: np.ndarray,
    K_eff: np.ndarray,
    w_sens: int,
    h_sens: int,
) -> tuple[np.ndarray, float]:
    """Compute closed-form pinhole RMS optical-flow speed u_dot_rms (px/s) and Nyquist blur unit."""
    omega_c, v_c = _compute_body_kinematics(t_mono, pos, R_wc)
    return _compute_flow_speed_rms_from_kinematics(omega_c, v_c, z_arr, K_eff, w_sens, h_sens)


def _segment_and_pool_micro_windows(
    rgb_indices: list[int],
    t_mono: np.ndarray,
    pos: np.ndarray,
    R_wc: np.ndarray,
    b_tilde: np.ndarray,
    r_kin: np.ndarray,
    z_bar: float,
    theta_joint: float,
    dt_lidar_s: float,
    config: KeyframeSelectionConfig,
) -> tuple[list[int], int]:
    """Partition RGB-eligible poses into physics micro-windows and pool up to M_max candidates."""
    if not rgb_indices:
        return [], 0

    delta_spad_rad = math.radians(config.spad_fov_deg / float(config.spad_grid_n))
    delta_d_win = max(3.0 * config.sigma_p_vio_m, z_bar * math.tan(delta_spad_rad))
    delta_theta_win = 0.25 * theta_joint
    t_scan = max(float(t_mono[rgb_indices[-1]] - t_mono[rgb_indices[0]]), 0.0)
    m_max = max(1, int(math.floor((config.stage2_time_budget_s * 1000.0) / config.est_decode_ms)))
    tau_win = max((3.0 * t_scan) / float(m_max), dt_lidar_s)

    windows: list[list[int]] = []
    cur_win: list[int] = [rgb_indices[0]]
    anchor = rgb_indices[0]
    for idx in rgb_indices[1:]:
        dp = pos[idx] - pos[anchor]
        dist = math.sqrt(float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]))
        trace_rel = float(np.sum(R_wc[anchor] * R_wc[idx]))
        cos_ang = float(np.clip((trace_rel - 1.0) * 0.5, -1.0, 1.0))
        ang = math.acos(cos_ang)
        dt_w = float(t_mono[idx] - t_mono[anchor])
        if dist >= delta_d_win or ang >= delta_theta_win or dt_w >= tau_win:
            windows.append(cur_win)
            cur_win = [idx]
            anchor = idx
        else:
            cur_win.append(idx)
    if cur_win:
        windows.append(cur_win)

    r_kin_floor = 1.0 / math.sqrt(5.0)
    window_picks: list[tuple[int, list[int]]] = []
    for win in windows:
        best = min(win, key=lambda idx: float(b_tilde[idx]))
        elig = [idx for idx in win if idx != best and float(r_kin[idx]) >= r_kin_floor]
        picked_extras: list[int] = []
        ref_set = [best]
        for _ in range(2):
            if not elig:
                break
            far_idx = max(
                elig,
                key=lambda idx: min(abs(float(t_mono[idx]) - float(t_mono[p])) for p in ref_set),
            )
            picked_extras.append(far_idx)
            ref_set.append(far_idx)
            elig.remove(far_idx)
        window_picks.append((best, picked_extras))

    n_wins = len(window_picks)
    if n_wins > m_max:
        keep_pos = np.unique(np.linspace(0, n_wins - 1, m_max, dtype=int))
        pooled = [window_picks[int(p)][0] for p in keep_pos]
        return sorted(pooled), n_wins

    total_pooled = sum(1 + len(extras) for _, extras in window_picks)
    if total_pooled <= m_max:
        pooled = [idx for best, extras in window_picks for idx in [best, *extras]]
        return sorted(pooled), n_wins

    # Retain 1 calmest candidate per window, then evenly down-stride extras across multi-candidate windows
    extra_slots: list[tuple[int, int]] = []
    for layer in (0, 1):
        layer_wins = [w_i for w_i, (_, extras) in enumerate(window_picks) if len(extras) > layer]
        for w_i in layer_wins:
            extra_slots.append((w_i, window_picks[w_i][1][layer]))

    remaining_budget = m_max - n_wins
    chosen_extras: list[int] = []
    if remaining_budget > 0 and extra_slots:
        if len(extra_slots) <= remaining_budget:
            chosen_extras = [idx for _, idx in extra_slots]
        else:
            stride_pos = np.unique(np.linspace(0, len(extra_slots) - 1, remaining_budget, dtype=int))
            chosen_extras = [extra_slots[int(p)][1] for p in stride_pos]

    pooled = [best for best, _ in window_picks] + chosen_extras
    return sorted(pooled), n_wins


def _compute_acutance_and_exposure(
    gray: np.ndarray,
    flow_disp_gray: tuple[float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Compute Immerkaer noise-debiased 3x3 tile acutance (with optional flow-directional guard),
    max tile gradient, mean gray, and r_exp."""
    h, w = gray.shape
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    inv_n = 1.0 / float(gray.size)
    mean_gray = float(np.dot(hist, _GRAY_LEVELS) * inv_n)
    in_well = float(np.dot(hist, _IN_WELL_LUT) * inv_n)
    well_curve = float(np.dot(hist, _WELL_CURVE_LUT) * inv_n)
    r_exp = float(np.clip(in_well * well_curve, 0.0, 1.0))

    img_f = gray.astype(np.float32)
    imm_resp = cv2.filter2D(img_f, cv2.CV_32F, _IMMERKAER_KERNEL_F32, borderType=cv2.BORDER_REFLECT_101)
    sigma_n = float(math.sqrt(math.pi / 2.0) * (1.0 / 6.0) * float(np.abs(imm_resp[1:-1, 1:-1]).mean(dtype=np.float64)))
    sigma_n2 = sigma_n * sigma_n

    lap = cv2.Laplacian(img_f, cv2.CV_32F, ksize=1)
    lap_sq = lap * lap

    gx = np.empty_like(img_f)
    gx[:, 1:-1] = 0.5 * (img_f[:, 2:] - img_f[:, :-2])
    gx[:, 0] = img_f[:, 1] - img_f[:, 0]
    gx[:, -1] = img_f[:, -1] - img_f[:, -2]

    gy = np.empty_like(img_f)
    gy[1:-1, :] = 0.5 * (img_f[2:, :] - img_f[:-2, :])
    gy[0, :] = img_f[1, :] - img_f[0, :]
    gy[-1, :] = img_f[-1, :] - img_f[-2, :]

    grad_sq = gx * gx + gy * gy

    kappas = np.empty(9, dtype=np.float64)
    g_max = 0.0
    tile_i = 0
    for r in range(3):
        y0, y1 = (r * h) // 3, ((r + 1) * h) // 3
        for c in range(3):
            x0, x1 = (c * w) // 3, ((c + 1) * w) // 3
            l_m = float(lap_sq[y0:y1, x0:x1].mean(dtype=np.float64))
            g_m = float(grad_sq[y0:y1, x0:x1].mean(dtype=np.float64))
            if g_m > g_max:
                g_max = g_m
            kappas[tile_i] = max(l_m - 20.0 * sigma_n2, 0.0) / (g_m + 2.0 * sigma_n2 + 1.0)
            tile_i += 1

    a_iso = float(np.percentile(kappas, 75))
    a_raw = a_iso

    if flow_disp_gray is not None and h >= 3 and w >= 3:
        s_g = math.hypot(float(flow_disp_gray[0]), float(flow_disp_gray[1]))
        if np.isfinite(s_g) and s_g >= 1.5:
            dx = float(flow_disp_gray[0]) / s_g
            dy = float(flow_disp_gray[1]) / s_g
            ix = gx[1:-1, 1:-1]
            iy = gy[1:-1, 1:-1]
            ixx = img_f[1:-1, 2:] - 2.0 * img_f[1:-1, 1:-1] + img_f[1:-1, :-2]
            iyy = img_f[2:, 1:-1] - 2.0 * img_f[1:-1, 1:-1] + img_f[:-2, 1:-1]
            ixy = 0.25 * (img_f[2:, 2:] - img_f[2:, :-2] - img_f[:-2, 2:] + img_f[:-2, :-2])
            i_d = dx * ix + dy * iy
            i_dd = (dx * dx) * ixx + (2.0 * dx * dy) * ixy + (dy * dy) * iyy
            i_d_sq = i_d * i_d
            i_dd_sq = i_dd * i_dd
            hi, wi = h - 2, w - 2
            g_thresh = max(0.10 * g_max, 20.0 * sigma_n2 + 2.0)
            valid_kappa_d: list[float] = []
            for r in range(3):
                y0, y1 = (r * hi) // 3, ((r + 1) * hi) // 3
                for c in range(3):
                    x0, x1 = (c * wi) // 3, ((c + 1) * wi) // 3
                    if y1 <= y0 or x1 <= x0:
                        continue
                    g_d = float(i_d_sq[y0:y1, x0:x1].mean(dtype=np.float64))
                    if g_d >= g_thresh:
                        l_d = float(i_dd_sq[y0:y1, x0:x1].mean(dtype=np.float64))
                        valid_kappa_d.append(max(l_d - 6.0 * sigma_n2, 0.0) / (g_d + 2.0 * sigma_n2 + 1.0))
            if valid_kappa_d:
                a_raw = min(a_iso, 1.5 * float(np.percentile(valid_kappa_d, 75)))

    return a_raw, g_max, mean_gray, r_exp


def _score_deskewed_tof(
    pose_idx: int,
    raw_ts_k: int,
    R_wc_k: np.ndarray,
    lidar_j: int,
    dt_lr_ns: int,
    lidar_info: dict[str, Any],
    slerp_obj: Slerp | None,
    t_mono: np.ndarray,
    ts_diff_to_s: float,
    T_lc: np.ndarray,
    rays: np.ndarray,
    flip_h: bool,
    flip_v: bool,
    rot_deg: int,
    K_eff: np.ndarray,
    w_sens: int,
    h_sens: int,
    n_geom: int,
    max_delta_nanos: int,
    config: KeyframeSelectionConfig,
) -> dict[str, Any]:
    s_tof2 = config.sigma_tof_m * config.sigma_tof_m
    s_mvs2 = config.sigma_mvs_m * config.sigma_mvs_m
    r_tof_floor = float(math.sqrt(s_tof2 / (s_tof2 + s_mvs2)))

    if lidar_j < 0 or not lidar_info["has_lidar"]:
        return {
            "in_rgb_tof_count": 0,
            "r_tof": r_tof_floor,
            "cam_pts": np.zeros((0, 3), dtype=np.float64),
            "cam_weights": np.zeros((0,), dtype=np.float64),
            "superzone_has_tof": np.zeros((4, 4), dtype=bool),
            "dt_lidar_s": 0.0,
        }

    d_raw = lidar_info["d_mat"][lidar_j]
    s_raw = lidar_info["s_mat"][lidar_j]
    d_remapped = remap_lidar_zones_to_camera_frame(d_raw, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)
    s_remapped = remap_lidar_zones_to_camera_frame(s_raw, flip_h=flip_h, flip_v=flip_v, rot_deg=rot_deg)

    R_lc = T_lc[:3, :3]
    t_lc = T_lc[:3, 3]
    p_cam = (d_remapped[:, None] * rays) @ R_lc.T + t_lc

    dt_signed_s = float(int(lidar_info["ts_ns"][lidar_j]) - int(raw_ts_k)) * ts_diff_to_s
    if slerp_obj is not None and abs(dt_signed_s) > 0.0:
        t_query = float(np.clip(t_mono[pose_idx] + dt_signed_s, t_mono[0], t_mono[-1]))
        R_wc_lidar = slerp_obj([t_query]).as_matrix()[0]
        R_deskew = R_wc_k.T @ R_wc_lidar
        p_cam = p_cam @ R_deskew.T

    s_int = np.rint(np.nan_to_num(s_remapped, nan=-1.0)).astype(np.int64)
    valid_status = np.isin(s_int, VL53L8CX_VALID_STATUSES)
    valid_d = np.isfinite(d_remapped) & (d_remapped > 0.0)
    z_cam = p_cam[:, 2]
    valid_z = np.isfinite(z_cam) & (z_cam > TOF_Z_MIN_M) & (z_cam < TOF_Z_MAX_M)

    fx = float(K_eff[0, 0])
    fy = float(K_eff[1, 1])
    cx = float(K_eff[0, 2])
    cy = float(K_eff[1, 2])
    safe_z = np.where(z_cam > 1e-6, z_cam, 1.0)
    u_px = fx * (p_cam[:, 0] / safe_z) + cx
    v_px = fy * (p_cam[:, 1] / safe_z) + cy
    in_rgb = (
        valid_status
        & valid_d
        & valid_z
        & (u_px >= 0.0)
        & (u_px < float(w_sens))
        & (v_px >= 0.0)
        & (v_px < float(h_sens))
    )

    n_s5 = int(np.count_nonzero(in_rgb & (s_int == 5)))
    n_s9 = int(np.count_nonzero(in_rgb & (s_int == 9)))
    in_rgb_count = int(np.count_nonzero(in_rgb))
    sync_att = math.exp(-0.5 * ((float(dt_lr_ns) / float(max(max_delta_nanos, 1))) ** 2))
    f_tof = float(np.clip(((float(n_s5) + 0.5 * float(n_s9)) / float(n_geom)) * sync_att, 0.0, 1.0))
    r_tof = float(math.sqrt((s_tof2 + f_tof * s_mvs2) / (s_tof2 + s_mvs2)))

    cam_pts = p_cam[in_rgb]
    cam_weights = np.where(s_int[in_rgb] == 5, 1.0, 0.5).astype(np.float64)
    superzone_has_tof = in_rgb.reshape(8, 8).reshape(4, 2, 4, 2).any(axis=(1, 3))

    return {
        "in_rgb_tof_count": in_rgb_count,
        "r_tof": r_tof,
        "cam_pts": cam_pts,
        "cam_weights": cam_weights,
        "superzone_has_tof": superzone_has_tof,
        "dt_lidar_s": abs(dt_signed_s),
    }


def _resolve_explicit_shutter_exposure_s(manifest: dict[str, Any]) -> float | None:
    rgb_stream = manifest.get("streams", {}).get("rgb", {}) if isinstance(manifest.get("streams"), dict) else {}
    for key, scale in (
        ("exposure_time_s", 1.0),
        ("exposure_s", 1.0),
        ("exposure_time_ns", 1e-9),
        ("exposure_ns", 1e-9),
        ("exposure_ms", 1e-3),
    ):
        for src in (manifest, rgb_stream):
            if isinstance(src, dict) and src.get(key) is not None:
                try:
                    val = float(src[key]) * scale
                    if np.isfinite(val) and 1e-5 <= val <= 0.25:
                        return val
                except (TypeError, ValueError):
                    pass
    return None


def _compute_180deg_shutter_bound_s(t_mono: np.ndarray, rgb_indices: list[int]) -> float:
    if len(rgb_indices) >= 2:
        t_rgb = t_mono[np.asarray(rgb_indices, dtype=np.int64)]
        dts = np.diff(t_rgb)
        pos_dts = dts[dts > 0.0]
        med_dt = float(np.median(pos_dts)) if pos_dts.size > 0 else (1.0 / 30.0)
    elif len(t_mono) >= 2:
        dts = np.diff(t_mono)
        pos_dts = dts[dts > 0.0]
        med_dt = float(np.median(pos_dts)) if pos_dts.size > 0 else (1.0 / 30.0)
    else:
        med_dt = 1.0 / 30.0
    return float(np.clip(0.5 * med_dt, 1.0 / 240.0, 1.0 / 30.0))


def _resolve_shutter_exposure_s(
    manifest: dict[str, Any],
    t_mono: np.ndarray,
    rgb_indices: list[int],
) -> float:
    explicit = _resolve_explicit_shutter_exposure_s(manifest)
    return explicit if explicit is not None else _compute_180deg_shutter_bound_s(t_mono, rgb_indices)


def score_candidate_pool(
    session_dir: str,
    pose_df: pd.DataFrame,
    lidar_pack: dict[str, Any] | None = None,
    K: np.ndarray | None = None,
    config: KeyframeSelectionConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Stage 1 optical-flow kinematics + micro-window pooling and Stage 2 acutance,
    CMOS exposure, and Fisher RGB-LiDAR scoring on a session's pose/RGB/LiDAR streams."""
    cfg = config or KeyframeSelectionConfig()
    diagnostics: dict[str, Any] = {
        "selector_version": SELECTOR_VERSION,
        "decoded_candidates": 0,
        "all_uniform_frames_fail_open": False,
        "dead_black_stream": False,
        "tau_exp_eff_s": 0.0,
        "shutter_source": "bound_180deg",
    }
    if pose_df is None or not isinstance(pose_df, pd.DataFrame) or pose_df.empty:
        return [], diagnostics

    rgb_by_stem = _scan_rgb_dir(session_dir)
    if not rgb_by_stem:
        return [], diagnostics

    manifest = _load_json_dict(os.path.join(session_dir, "manifest.json")) if session_dir else {}
    matching_cfg = manifest.get("matching") if isinstance(manifest.get("matching"), dict) else {}
    try:
        max_delta_nanos = int(matching_cfg.get("max_delta_nanos", _DEFAULT_MAX_DELTA_NANOS))
    except (TypeError, ValueError):
        max_delta_nanos = _DEFAULT_MAX_DELTA_NANOS

    resolved_lidar = _resolve_session_lidar_pack(session_dir, lidar_pack=lidar_pack)
    K_eff, w_sens, h_sens = _resolve_effective_intrinsics(session_dir, K)

    has_device_ts_ns = "device_timestamp_ns" in pose_df.columns
    ts_col = "device_timestamp_ns" if has_device_ts_ns else ("timestamp" if "timestamp" in pose_df.columns else None)
    required_pose_cols = ("x", "y", "z", "qx", "qy", "qz", "qw")
    if ts_col is None or any(col not in pose_df.columns for col in required_pose_cols):
        return [], diagnostics

    ts_raw_all = pd.to_numeric(pose_df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    pos_all = pose_df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    q_all = pose_df[["qx", "qy", "qz", "qw"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    q_norms = np.linalg.norm(q_all, axis=1)

    valid_mask = (
        np.isfinite(ts_raw_all)
        & np.all(np.isfinite(pos_all), axis=1)
        & np.all(np.isfinite(q_all), axis=1)
        & (q_norms > 1e-8)
    )
    if "is_frozen_interpolated" in pose_df.columns:
        frozen_vals = (
            pd.to_numeric(pose_df["is_frozen_interpolated"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        valid_mask &= frozen_vals == 0.0

    diagnostics["pose_rows_total"] = int(len(pose_df))
    valid_indices = np.flatnonzero(valid_mask)
    diagnostics["pose_rows_valid"] = int(len(valid_indices))
    if len(valid_indices) == 0:
        return [], diagnostics

    ts_raw = ts_raw_all[valid_indices]
    pos = pos_all[valid_indices]
    q_norm = normalize_quaternions_vectorized(q_all[valid_indices])

    raw_ts_ns, _, t_mono, ts_diff_to_s = _normalize_timestamps_to_seconds(
        ts_raw, pos, has_device_ts_ns=has_device_ts_ns
    )
    valid_pose_df = pose_df.iloc[valid_indices]
    valid_pose_df.attrs = dict(pose_df.attrs)
    R_wc, q_aligned = _align_pose_rotations(
        valid_pose_df, q_norm, rot_deg=resolved_lidar["rot_deg"], w_sens=w_sens, h_sens=h_sens
    )

    has_frame_col = "frame" in pose_df.columns
    frame_vals = (
        pd.to_numeric(pose_df["frame"], errors="coerce").to_numpy(dtype=np.float64)[valid_indices]
        if has_frame_col
        else None
    )
    tracked_feat_vals = (
        pd.to_numeric(pose_df["tracked_features"], errors="coerce").to_numpy(dtype=np.float64)[valid_indices]
        if "tracked_features" in pose_df.columns
        else None
    )
    tracking_ratio_vals = (
        pd.to_numeric(pose_df["tracking_ratio"], errors="coerce").to_numpy(dtype=np.float64)[valid_indices]
        if "tracking_ratio" in pose_df.columns
        else None
    )

    if len(pos) >= 2:
        centroid = np.mean(pos, axis=0)
        radii = np.linalg.norm(pos - centroid, axis=1)
        pose_span_m = float(np.round(2.0 * float(np.max(radii)), 9))
    else:
        pose_span_m = 0.0
    lidar_info = _prepare_lidar_timeline(resolved_lidar["df"], pose_span_m=pose_span_m)
    matched_lidar_idx, dt_lr_ns_arr, z_arr = _match_lidar_packets(
        raw_ts_ns, lidar_info, max_delta_nanos=max_delta_nanos
    )

    omega_c, v_c = _compute_body_kinematics(t_mono=t_mono, pos=pos, R_wc=R_wc)
    u_dot_rms, du_nyq = _compute_flow_speed_rms_from_kinematics(
        omega_c=omega_c,
        v_c=v_c,
        z_arr=z_arr,
        K_eff=K_eff,
        w_sens=w_sens,
        h_sens=h_sens,
    )
    u_dot_cx, v_dot_cy = _compute_center_flow_xy(
        omega_c=omega_c,
        v_c=v_c,
        z_arr=z_arr,
        K_eff=K_eff,
    )

    # Stage 1.3 RGB resolution & deduplication (after Stage 1.1 full-trajectory arrays & flow speed)
    pose_source = pose_df.attrs.get("pose_source")
    odo_lookup = _load_odometry_frame_lookup(session_dir) if (not has_frame_col and pose_source != "server_vio") else None
    raw_matches: list[tuple[int, int, str, int]] = []
    for i in range(len(valid_indices)):
        f_val: int | None = None
        if frame_vals is not None:
            if not np.isfinite(frame_vals[i]):
                continue
            f_val = int(round(float(frame_vals[i])))
        resolved_frame, rgb_path, odo_dt_ns = _lookup_rgb_for_row(
            rgb_by_stem=rgb_by_stem,
            raw_ts=int(raw_ts_ns[i]),
            frame_val=f_val,
            row_idx=int(valid_indices[i]),
            pose_source=pose_source,
            odo_lookup=odo_lookup,
            max_delta_nanos=max_delta_nanos,
        )
        if resolved_frame is not None and rgb_path is not None:
            raw_matches.append((i, resolved_frame, rgb_path, odo_dt_ns))

    def _match_rank(m: tuple[int, int, str, int]) -> tuple[int, float, int]:
        m_idx, _, _, m_dt = m
        return (m_dt, float(round(float(u_dot_rms[m_idx]), 9)), m_idx)

    best_by_path: dict[str, tuple[int, int, str, int]] = {}
    for match in raw_matches:
        path_key = match[2]
        prev = best_by_path.get(path_key)
        if prev is None or _match_rank(match) < _match_rank(prev):
            best_by_path[path_key] = match

    best_by_frame: dict[int, tuple[int, int, str, int]] = {}
    for match in best_by_path.values():
        fr_key = match[1]
        prev = best_by_frame.get(fr_key)
        if prev is None or _match_rank(match) < _match_rank(prev):
            best_by_frame[fr_key] = match

    dedup_matches = sorted(best_by_frame.values(), key=lambda m: m[0])
    rgb_indices = [m[0] for m in dedup_matches]
    rgb_info_by_idx = {m[0]: (m[1], m[2]) for m in dedup_matches}

    diagnostics["rgb_raw_matches"] = int(len(raw_matches))
    diagnostics["rgb_eligible_rows"] = int(len(rgb_indices))
    if not rgb_indices:
        return [], diagnostics

    tau_explicit_s = _resolve_explicit_shutter_exposure_s(manifest)
    tau_max_s = _compute_180deg_shutter_bound_s(t_mono, rgb_indices)
    tau_exp_s = tau_explicit_s if tau_explicit_s is not None else tau_max_s
    shutter_source = "manifest" if tau_explicit_s is not None else "bound_180deg"
    diagnostics["tau_exp_eff_s"] = float(tau_exp_s)
    diagnostics["shutter_source"] = shutter_source

    omega_nyq = u_dot_rms / du_nyq
    if tau_explicit_s is not None:
        b_stage1 = omega_nyq * tau_explicit_s
    else:
        omega_thresh = 1.0 / tau_max_s
        omega_rgb = omega_nyq[np.asarray(rgb_indices, dtype=np.int64)]
        active = omega_rgb[omega_rgb > omega_thresh]
        omega_ref = float(np.median(active)) if active.size > 0 else omega_thresh
        b_stage1 = omega_nyq / max(omega_ref, 1e-12)
    r_kin_stage1 = 1.0 / np.sqrt(1.0 + b_stage1 * b_stage1)

    theta_x = 2.0 * math.atan(float(w_sens) / (2.0 * float(K_eff[0, 0])))
    theta_y = 2.0 * math.atan(float(h_sens) / (2.0 * float(K_eff[1, 1])))
    theta_tof = math.radians(cfg.spad_fov_deg)
    theta_joint = min(theta_x, theta_y, theta_tof) if lidar_info["has_lidar"] else min(theta_x, theta_y)

    pooled_indices, n_windows = _segment_and_pool_micro_windows(
        rgb_indices=rgb_indices,
        t_mono=t_mono,
        pos=pos,
        R_wc=R_wc,
        b_tilde=b_stage1,
        r_kin=r_kin_stage1,
        z_bar=float(lidar_info["z_bar"]),
        theta_joint=theta_joint,
        dt_lidar_s=float(lidar_info["dt_lidar_s"]),
        config=cfg,
    )
    diagnostics["micro_windows"] = int(n_windows)
    diagnostics["pooled_candidates"] = int(len(pooled_indices))
    if not pooled_indices:
        return [], diagnostics

    b_tilde = b_stage1
    r_kin = r_kin_stage1

    # Stage 2: Fast grayscale decode & Immerkaer acutance / CMOS exposure
    max_sens_dim = max(w_sens, h_sens)
    min_sens_dim = min(w_sens, h_sens)
    if max_sens_dim >= 2560 and min_sens_dim >= 128:
        read_flag = cv2.IMREAD_REDUCED_GRAYSCALE_8
    elif max_sens_dim >= 1280 and min_sens_dim >= 64:
        read_flag = cv2.IMREAD_REDUCED_GRAYSCALE_4
    elif max_sens_dim > 640 and min_sens_dim >= 32:
        read_flag = cv2.IMREAD_REDUCED_GRAYSCALE_2
    else:
        read_flag = cv2.IMREAD_GRAYSCALE
    decoded_items: list[dict[str, Any]] = []
    decoded_count = 0

    for idx in pooled_indices:
        frame_num, rgb_path = rgb_info_by_idx[idx]
        gray = cv2.imread(rgb_path, read_flag)
        if gray is None or gray.ndim != 2 or min(gray.shape[0], gray.shape[1]) < 16:
            continue
        decoded_count += 1
        gh, gw = gray.shape
        if max(gh, gw) > 320:
            scale = 320.0 / float(max(gh, gw))
            new_w = max(16, int(round(gw * scale)))
            new_h = max(16, int(round(gh * scale)))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

        h_g, w_g = gray.shape
        du_g = float(u_dot_cx[idx]) * tau_exp_s * (float(w_g) / float(max(w_sens, 1)))
        dv_g = float(v_dot_cy[idx]) * tau_exp_s * (float(h_g) / float(max(h_sens, 1)))
        a_raw, g_max, mean_gray, r_exp = _compute_acutance_and_exposure(
            gray, flow_disp_gray=(du_g, dv_g)
        )
        decoded_items.append(
            {
                "pose_idx": idx,
                "frame": frame_num,
                "rgb_path": rgb_path,
                "a_raw": a_raw,
                "g_max": g_max,
                "mean_gray": mean_gray,
                "r_exp": r_exp,
            }
        )

    diagnostics["decoded_candidates"] = int(decoded_count)
    if not decoded_items:
        return [], diagnostics

    max_session_g = max(item["g_max"] for item in decoded_items)
    max_session_mean = max(item["mean_gray"] for item in decoded_items)

    mu_a = 0.0
    if max_session_g <= 1e-3:
        if max_session_mean < 3.0:
            diagnostics["dead_black_stream"] = True
            return [], diagnostics
        diagnostics["all_uniform_frames_fail_open"] = True
        for item in decoded_items:
            item["r_sharp"] = 1.0
        kept_items = decoded_items
    else:
        kept_items = [
            item
            for item in decoded_items
            if not (item["g_max"] <= 1e-3 and item["mean_gray"] < 3.0)
        ]
        if not kept_items:
            return [], diagnostics
        textured_a = [item["a_raw"] for item in kept_items if item["g_max"] > 1e-3]
        mu_a = float(np.median(textured_a)) if textured_a else 0.0
        denom_scale = (mu_a / math.e) ** 2
        for item in kept_items:
            a_val = item["a_raw"]
            if denom_scale > 1e-24:
                a2 = a_val * a_val
                item["r_sharp"] = float(a2 / (a2 + denom_scale))
            elif a_val > 0.0:
                item["r_sharp"] = 1.0
            else:
                item["r_sharp"] = 0.0

    # Precompute N_geom once on the 64 rays at z_bar
    T_lc = resolved_lidar["T_lidar_camera"]
    rays = resolved_lidar["rays"]
    flip_h = bool(resolved_lidar["flip_h"])
    flip_v = bool(resolved_lidar["flip_v"])
    rot_deg = int(resolved_lidar["rot_deg"])
    z_bar = float(lidar_info["z_bar"])
    d_nom = float(lidar_info["d_nom"])
    dt_lidar_s = float(lidar_info["dt_lidar_s"])

    pts_nom = (z_bar * rays) @ T_lc[:3, :3].T + T_lc[:3, 3]
    z_nom = pts_nom[:, 2]
    ok_nom_z = z_nom > 1e-6
    u_nom = K_eff[0, 0] * (pts_nom[:, 0] / np.where(ok_nom_z, z_nom, 1.0)) + K_eff[0, 2]
    v_nom = K_eff[1, 1] * (pts_nom[:, 1] / np.where(ok_nom_z, z_nom, 1.0)) + K_eff[1, 2]
    n_geom = max(
        1,
        int(
            np.count_nonzero(
                ok_nom_z & (u_nom >= 0.0) & (u_nom < float(w_sens)) & (v_nom >= 0.0) & (v_nom < float(h_sens))
            )
        ),
    )

    slerp_obj = Slerp(t_mono, Rotation.from_matrix(R_wc)) if len(t_mono) >= 2 else None

    candidates: list[dict[str, Any]] = []
    for item in kept_items:
        idx = int(item["pose_idx"])
        tof_res = _score_deskewed_tof(
            pose_idx=idx,
            raw_ts_k=int(raw_ts_ns[idx]),
            R_wc_k=R_wc[idx],
            lidar_j=int(matched_lidar_idx[idx]),
            dt_lr_ns=int(dt_lr_ns_arr[idx]),
            lidar_info=lidar_info,
            slerp_obj=slerp_obj,
            t_mono=t_mono,
            ts_diff_to_s=ts_diff_to_s,
            T_lc=T_lc,
            rays=rays,
            flip_h=flip_h,
            flip_v=flip_v,
            rot_deg=rot_deg,
            K_eff=K_eff,
            w_sens=w_sens,
            h_sens=h_sens,
            n_geom=n_geom,
            max_delta_nanos=max_delta_nanos,
            config=cfg,
        )

        r_sharp = float(item["r_sharp"])
        r_kin_val = float(r_kin[idx])
        r_exp = float(item["r_exp"])
        r_tof = float(tof_res["r_tof"])
        q_score = float(np.clip(r_sharp * r_kin_val * r_exp * r_tof, 0.0, 1.0))

        tf_val = 80
        if tracked_feat_vals is not None and np.isfinite(tracked_feat_vals[idx]):
            tf_val = int(round(float(tracked_feat_vals[idx])))
        tr_val = 1.0
        if tracking_ratio_vals is not None and np.isfinite(tracking_ratio_vals[idx]):
            tr_val = float(tracking_ratio_vals[idx])

        frame_num = int(item["frame"])
        rgb_path = str(item["rgb_path"])
        t_wc_k = pos[idx].copy()
        q_k = q_aligned[idx]

        candidates.append(
            {
                "frame": frame_num,
                "source_frame_index": frame_num,
                "source_filename": os.path.basename(rgb_path),
                "_rgb_path": rgb_path,
                "rgb_path": rgb_path,
                "device_timestamp_ns": int(raw_ts_ns[idx]),
                "time_s": float(t_mono[idx]),
                "x": float(t_wc_k[0]),
                "y": float(t_wc_k[1]),
                "z": float(t_wc_k[2]),
                "qx": float(q_k[0]),
                "qy": float(q_k[1]),
                "qz": float(q_k[2]),
                "qw": float(q_k[3]),
                "q_score": q_score,
                "r_sharp": r_sharp,
                "r_kin": r_kin_val,
                "r_exp": r_exp,
                "r_tof": r_tof,
                "acutance_raw": float(item["a_raw"]),
                "optical_flow_blur": float(b_tilde[idx]),
                "in_rgb_tof_count": int(tof_res["in_rgb_tof_count"]),
                "tracked_features": tf_val,
                "tracking_ratio": tr_val,
                # Stage 3 precomputed geometry & metadata cache
                "_cam_pts": tof_res["cam_pts"],
                "_cam_weights": tof_res["cam_weights"],
                "_superzone_has_tof": tof_res["superzone_has_tof"],
                "_R_wc": R_wc[idx].copy(),
                "_t_wc": t_wc_k,
                "_z_bar": z_bar,
                "_dt_lidar_s": dt_lidar_s,
                "_theta_joint_rad": float(theta_joint),
                "_d_nom": d_nom,
                "_T_lc": T_lc.copy(),
                "_K_eff": K_eff.copy(),
                "_img_wh": (w_sens, h_sens),
                "_rays": rays.copy(),
                "_flip_h": flip_h,
                "_flip_v": flip_v,
                "_rot_deg": rot_deg,
            }
        )

    diagnostics.update(
        {
            "n_geom": int(n_geom),
            "z_bar_m": float(z_bar),
            "d_nom_m": float(d_nom),
            "dt_lidar_s": float(dt_lidar_s),
            "theta_joint_rad": float(theta_joint),
            "mu_acutance": float(mu_a),
            "img_wh": [int(w_sens), int(h_sens)],
            "has_lidar": bool(lidar_info["has_lidar"]),
        }
    )
    return candidates, diagnostics


_INTERNAL_STAGE3_CACHE_KEYS = frozenset(
    {
        "_cam_pts",
        "_cam_weights",
        "_superzone_has_tof",
        "_R_wc",
        "_t_wc",
        "_z_bar",
        "_dt_lidar_s",
        "_theta_joint_rad",
        "_d_nom",
        "_T_lc",
        "_K_eff",
        "_img_wh",
        "_rays",
        "_flip_h",
        "_flip_v",
        "_rot_deg",
    }
)


def _resolve_vram_gb(vram_gb: float | None) -> float:
    if vram_gb is not None:
        try:
            val = float(vram_gb)
            if math.isfinite(val):
                return max(0.0, val)
        except (TypeError, ValueError):
            pass
    env_raw = os.getenv("KEYFRAME_VRAM_GB_OVERRIDE")
    if env_raw is not None and env_raw.strip():
        try:
            val = float(env_raw.strip())
            if math.isfinite(val) and val >= 0.0:
                return val
        except (TypeError, ValueError):
            pass
    detected = float(get_gpu_vram_gb())
    if not math.isfinite(detected) or detected <= 0.0:
        return 12.0
    return detected


def _resolve_positive_int_override(explicit_val: int | None, env_name: str) -> int | None:
    if explicit_val is not None:
        try:
            val = int(explicit_val)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    env_raw = os.getenv(env_name)
    if env_raw is not None and env_raw.strip():
        try:
            val = int(env_raw.strip())
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return None


def compute_adaptive_keyframe_budgets(
    nu_scene: float,
    candidate_count: int,
    vram_gb: float | None = None,
    max_vggt_override: int | None = None,
    max_depthor_override: int | None = None,
) -> KeyframeBudget:
    """Derive continuous VRAM- and scene-covering-number-adaptive VGGT and Depthor+ budgets."""
    eff_vram = _resolve_vram_gb(vram_gb)
    if eff_vram < 10.0:
        tier_name = "S"
    elif eff_vram < 14.0:
        tier_name = "M"
    elif eff_vram < 20.0:
        tier_name = "L"
    else:
        tier_name = "XL"

    excess = max(0.0, eff_vram - 6.0)
    vggt_hw_cap = int(np.clip(round(36.0 + 4.2 * excess), 36, 112))
    depthor_hw_cap = int(np.clip(round(96.0 + 8.0 * excess), 96, 240))

    nu_clean = float(max(0.0, nu_scene)) if math.isfinite(nu_scene) else 0.0
    cand_n = max(0, int(candidate_count))

    eff_vggt_override = _resolve_positive_int_override(max_vggt_override, "KEYFRAME_MAX_VGGT")
    eff_depthor_override = _resolve_positive_int_override(max_depthor_override, "KEYFRAME_MAX_DEPTHOR")

    if cand_n == 0:
        return KeyframeBudget(
            vram_gb=eff_vram,
            tier_name=tier_name,
            vggt_hw_cap=vggt_hw_cap,
            depthor_hw_cap=depthor_hw_cap,
            target_vggt=0,
            target_depthor=0,
            nu_scene=nu_clean,
            room_complexity=nu_clean,
        )

    vggt_cap = eff_vggt_override if eff_vggt_override is not None else vggt_hw_cap
    scene_vggt = max(12, int(math.ceil(4.0 * nu_clean)))
    target_vggt = min(cand_n, vggt_cap, scene_vggt)

    depthor_cap = eff_depthor_override if eff_depthor_override is not None else depthor_hw_cap
    depthor_cap = max(target_vggt, depthor_cap)
    scene_depthor = max(target_vggt, 24, int(math.ceil(8.0 * nu_clean)))
    target_depthor = min(cand_n, depthor_cap, scene_depthor)

    return KeyframeBudget(
        vram_gb=eff_vram,
        tier_name=tier_name,
        vggt_hw_cap=vggt_hw_cap,
        depthor_hw_cap=depthor_hw_cap,
        target_vggt=target_vggt,
        target_depthor=target_depthor,
        nu_scene=nu_clean,
        room_complexity=nu_clean,
    )


def _resolve_world_gravity(pose_df: pd.DataFrame | None) -> np.ndarray:
    pose_source = pose_df.attrs.get("pose_source") if pose_df is not None else None
    explicit_g = pose_df.attrs.get("explicit_gravity_world") if pose_df is not None else None
    if explicit_g is not None and is_usable_gravity(explicit_g):
        return np.asarray(explicit_g, dtype=np.float64).reshape(3)
    if pose_df is not None:
        g_cand = resolve_gravity_vector(pose_df, source=pose_source)
        if is_usable_gravity(g_cand):
            return np.asarray(g_cand, dtype=np.float64).reshape(3)
    if pose_source == "server_vio":
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array([0.0, -1.0, 0.0], dtype=np.float64)


def _build_canonical_se3_gauge(
    candidates: list[dict[str, Any]],
    pose_df: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct intrinsic session-canonical SE(3) gauge (R_can, c_can)."""
    g_world = _resolve_world_gravity(pose_df)
    e_z = -g_world / max(float(np.linalg.norm(g_world)), 1e-9)

    t_wc_all = np.stack([cand["_t_wc"] for cand in candidates], axis=0)
    c_can = np.mean(t_wc_all, axis=0)

    e_x: np.ndarray | None = None
    for cand in candidates:
        f_w = cand["_R_wc"][:, 2]
        proj = f_w - float(np.dot(f_w, e_z)) * e_z
        nrm = float(np.linalg.norm(proj))
        if nrm > 0.1:
            e_x = proj / nrm
            break
    if e_x is None:
        for col_idx in (0, 1):
            axis_w = candidates[0]["_R_wc"][:, col_idx]
            proj = axis_w - float(np.dot(axis_w, e_z)) * e_z
            nrm = float(np.linalg.norm(proj))
            if nrm > 1e-6:
                e_x = proj / nrm
                break
        if e_x is None:
            e_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    e_y = np.cross(e_z, e_x)
    e_y = e_y / max(float(np.linalg.norm(e_y)), 1e-9)
    R_can = np.column_stack([e_x, e_y, e_z])
    return R_can, c_can


_KEY4_VOID_DTYPE = np.dtype((np.void, 4 * np.dtype(np.int64).itemsize))


def _deduplicate_candidate_voxels(
    keys_4d: np.ndarray,
    weights: np.ndarray,
    u_can: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if keys_4d.shape[0] == 0:
        return keys_4d, weights, u_can
    keys_v = np.ascontiguousarray(keys_4d, dtype=np.int64).view(_KEY4_VOID_DTYPE).ravel()
    _, uniq_pos, inv = np.unique(keys_v, return_index=True, return_inverse=True)
    if len(uniq_pos) == len(keys_4d):
        return keys_4d, weights, u_can
    n_u = len(uniq_pos)
    uniq_keys = keys_4d[uniq_pos]
    w_dedup = np.zeros(n_u, dtype=np.float64)
    np.maximum.at(w_dedup, inv, weights)
    u_sum = np.zeros((n_u, 3), dtype=np.float64)
    np.add.at(u_sum, inv, u_can)
    u_norms = np.linalg.norm(u_sum, axis=1, keepdims=True)
    u_dedup = u_sum / np.maximum(u_norms, 1e-9)
    return uniq_keys, w_dedup, u_dedup


def _precompute_superzone_proxies_camera(
    rays_4x4: np.ndarray,
    d_nom: float,
    T_lc: np.ndarray,
    K_eff: np.ndarray,
    w_sens: int,
    h_sens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rays_flat = rays_4x4.reshape(16, 3)
    p_cam_all = (d_nom * rays_flat) @ T_lc[:3, :3].T + T_lc[:3, 3]
    z_p = p_cam_all[:, 2]
    ok_z = np.isfinite(z_p) & (z_p > TOF_Z_MIN_M)
    safe_z = np.where(ok_z, z_p, 1.0)
    u_px = float(K_eff[0, 0]) * (p_cam_all[:, 0] / safe_z) + float(K_eff[0, 2])
    v_px = float(K_eff[1, 1]) * (p_cam_all[:, 1] / safe_z) + float(K_eff[1, 2])
    in_rgb = ok_z & (u_px >= 0.0) & (u_px < float(w_sens)) & (v_px >= 0.0) & (v_px < float(h_sens))
    u_cam_all = p_cam_all / np.maximum(np.linalg.norm(p_cam_all, axis=1, keepdims=True), 1e-9)
    return p_cam_all, u_cam_all, in_rgb


def _build_stage3_voxel_representation(
    candidates: list[dict[str, Any]],
    R_can: np.ndarray,
    c_can: np.ndarray,
    cfg: KeyframeSelectionConfig,
) -> dict[str, Any]:
    """Voxelize real ToF hits + per-2x2 super-zone proxies in canonical SE(3) gauge."""
    z_bar = max(float(candidates[0]["_z_bar"]), TOF_Z_MIN_M)
    d_nom = max(float(candidates[0]["_d_nom"]), z_bar)
    delta_spad_rad = math.radians(cfg.spad_fov_deg / float(cfg.spad_grid_n))
    sigma_loc = math.sqrt(cfg.sigma_tof_m * cfg.sigma_tof_m + cfg.sigma_p_vio_m * cfg.sigma_p_vio_m)
    delta_v = max(2.0 * sigma_loc, 2.0 * z_bar * math.tan(0.5 * delta_spad_rad))
    delta_v_proxy = delta_v * (d_nom / z_bar)

    s_tof2 = cfg.sigma_tof_m * cfg.sigma_tof_m
    s_mvs2 = cfg.sigma_mvs_m * cfg.sigma_mvs_m
    w_proxy = s_tof2 / (s_tof2 + s_mvs2)

    rays0 = candidates[0]["_rays"]
    T_lc0 = candidates[0]["_T_lc"]
    K_eff0 = candidates[0]["_K_eff"]
    w0, h0 = candidates[0]["_img_wh"]
    rays_4x4 = _normalize_pinhole_rays(rays0.reshape(4, 2, 4, 2, 3).mean(axis=(1, 3)).reshape(16, 3)).reshape(4, 4, 3)
    p_proxy_cam0, u_proxy_cam0, in_rgb_proxy0 = _precompute_superzone_proxies_camera(
        rays_4x4=rays_4x4,
        d_nom=d_nom,
        T_lc=T_lc0,
        K_eff=K_eff0,
        w_sens=int(w0),
        h_sens=int(h0),
    )

    R_wc_all = np.stack([c["_R_wc"] for c in candidates], axis=0)
    t_wc_all = np.stack([c["_t_wc"] for c in candidates], axis=0)
    R_can_all = np.einsum("ji,njk->nik", R_can, R_wc_all)
    t_can_all = (t_wc_all - c_can) @ R_can

    inv_dv = 1.0 / delta_v
    inv_dv_proxy = 1.0 / delta_v_proxy

    cand_keys_list: list[np.ndarray] = []
    cand_w_list: list[np.ndarray] = []
    cand_u_list: list[np.ndarray] = []

    for idx_k, cand in enumerate(candidates):
        R_can_k = R_can_all[idx_k]
        t_can_k = t_can_all[idx_k]

        cam_pts = cand["_cam_pts"]
        cam_weights = cand["_cam_weights"]
        keys_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        u_parts: list[np.ndarray] = []

        if cam_pts.shape[0] > 0:
            p_can_real = cam_pts @ R_can_k.T + t_can_k
            u_cam_real = cam_pts / np.maximum(np.linalg.norm(cam_pts, axis=1, keepdims=True), 1e-9)
            u_can_real = u_cam_real @ R_can_k.T
            vox_real = np.floor(np.round(p_can_real * inv_dv, 9)).astype(np.int64)
            keys_real = np.empty((len(vox_real), 4), dtype=np.int64)
            keys_real[:, 0] = 0
            keys_real[:, 1:] = vox_real
            keys_parts.append(keys_real)
            w_parts.append(cam_weights.astype(np.float64, copy=False))
            u_parts.append(u_can_real)

        if (
            cand["_T_lc"] is T_lc0
            or (
                np.array_equal(cand["_T_lc"], T_lc0)
                and np.array_equal(cand["_K_eff"], K_eff0)
                and cand["_img_wh"] == (w0, h0)
                and np.array_equal(cand["_rays"], rays0)
            )
        ):
            proxy_mask = (~cand["_superzone_has_tof"].ravel()) & in_rgb_proxy0
            p_cam_proxy = p_proxy_cam0[proxy_mask]
            u_cam_proxy = u_proxy_cam0[proxy_mask]
        else:
            r4 = _normalize_pinhole_rays(
                cand["_rays"].reshape(4, 2, 4, 2, 3).mean(axis=(1, 3)).reshape(16, 3)
            )
            wk, hk = cand["_img_wh"]
            p_all, u_all, in_all = _precompute_superzone_proxies_camera(
                rays_4x4=r4.reshape(4, 4, 3),
                d_nom=d_nom,
                T_lc=cand["_T_lc"],
                K_eff=cand["_K_eff"],
                w_sens=int(wk),
                h_sens=int(hk),
            )
            proxy_mask = (~cand["_superzone_has_tof"].ravel()) & in_all
            p_cam_proxy = p_all[proxy_mask]
            u_cam_proxy = u_all[proxy_mask]

        if p_cam_proxy.shape[0] > 0:
            p_can_proxy = p_cam_proxy @ R_can_k.T + t_can_k
            u_can_proxy = u_cam_proxy @ R_can_k.T
            vox_proxy = np.floor(np.round(p_can_proxy * inv_dv_proxy, 9)).astype(np.int64)
            keys_proxy = np.empty((len(vox_proxy), 4), dtype=np.int64)
            keys_proxy[:, 0] = 1
            keys_proxy[:, 1:] = vox_proxy
            keys_parts.append(keys_proxy)
            w_parts.append(np.full(len(vox_proxy), w_proxy, dtype=np.float64))
            u_parts.append(u_can_proxy)

        if keys_parts:
            keys_raw = np.vstack(keys_parts) if len(keys_parts) > 1 else keys_parts[0]
            w_raw = np.concatenate(w_parts) if len(w_parts) > 1 else w_parts[0]
            u_raw = np.vstack(u_parts) if len(u_parts) > 1 else u_parts[0]
            keys_d, w_d, u_d = _deduplicate_candidate_voxels(keys_raw, w_raw, u_raw)
        else:
            keys_d = np.zeros((0, 4), dtype=np.int64)
            w_d = np.zeros((0,), dtype=np.float64)
            u_d = np.zeros((0, 3), dtype=np.float64)

        cand_keys_list.append(keys_d)
        cand_w_list.append(w_d)
        cand_u_list.append(u_d)

    non_empty_keys = [k for k in cand_keys_list if k.shape[0] > 0]
    if not non_empty_keys:
        m = len(candidates)
        return {
            "n_voxels": 0,
            "nu_scene": 0.0,
            "w_scene": 0.0,
            "w_bar_frame": 0.0,
            "delta_v_m": delta_v,
            "cand_vox_ids": [np.zeros((0,), dtype=np.int64) for _ in range(m)],
            "cand_u_can": cand_u_list,
            "all_cand_idx": np.zeros((0,), dtype=np.int64),
            "all_vox_id": np.zeros((0,), dtype=np.int64),
            "all_w_tilde": np.zeros((0,), dtype=np.float64),
            "all_u_can": np.zeros((0, 3), dtype=np.float64),
            "all_t_k": np.zeros((0,), dtype=np.float64),
            "vox_order": np.zeros((0,), dtype=np.int64),
            "vox_starts": np.zeros((1,), dtype=np.int64),
        }

    stacked_keys = np.vstack(non_empty_keys)
    stacked_v = np.ascontiguousarray(stacked_keys, dtype=np.int64).view(_KEY4_VOID_DTYPE).ravel()
    _, global_inv = np.unique(stacked_v, return_inverse=True)
    n_voxels = int(global_inv.max()) + 1

    cand_vox_ids: list[np.ndarray] = []
    offset = 0
    for keys_d in cand_keys_list:
        cnt = keys_d.shape[0]
        if cnt == 0:
            cand_vox_ids.append(np.zeros((0,), dtype=np.int64))
        else:
            cand_vox_ids.append(global_inv[offset : offset + cnt].astype(np.int64, copy=False))
            offset += cnt

    max_w_per_vox = np.zeros(n_voxels, dtype=np.float64)
    frame_w_sums = np.empty(len(candidates), dtype=np.float64)
    for k, (v_ids, w_d) in enumerate(zip(cand_vox_ids, cand_w_list)):
        if v_ids.size > 0:
            np.maximum.at(max_w_per_vox, v_ids, w_d)
            frame_w_sums[k] = float(np.sum(w_d))
        else:
            frame_w_sums[k] = 0.0

    w_scene = float(np.sum(max_w_per_vox))
    w_bar_frame = float(np.median(frame_w_sums)) if frame_w_sums.size > 0 else 0.0
    nu_scene = w_scene / max(w_bar_frame, 1.0)

    cand_idx_parts: list[np.ndarray] = []
    w_tilde_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    cand_times = np.array([float(c["time_s"]) for c in candidates], dtype=np.float64)

    for k, (v_ids, w_d) in enumerate(zip(cand_vox_ids, cand_w_list)):
        if v_ids.size == 0:
            continue
        denom = max(float(frame_w_sums[k]), 0.5 * w_bar_frame)
        w_tilde = (w_d / denom) if denom > 0.0 else np.zeros_like(w_d)
        cand_idx_parts.append(np.full(v_ids.size, k, dtype=np.int64))
        w_tilde_parts.append(w_tilde)
        t_parts.append(np.full(v_ids.size, cand_times[k], dtype=np.float64))

    all_vox_id = np.concatenate([v for v in cand_vox_ids if v.size > 0])
    vox_order = np.argsort(all_vox_id, kind="mergesort")
    vox_counts = np.bincount(all_vox_id, minlength=n_voxels)
    vox_starts = np.zeros(n_voxels + 1, dtype=np.int64)
    np.cumsum(vox_counts, out=vox_starts[1:])

    return {
        "n_voxels": int(n_voxels),
        "nu_scene": float(nu_scene),
        "w_scene": float(w_scene),
        "w_bar_frame": float(w_bar_frame),
        "delta_v_m": float(delta_v),
        "cand_vox_ids": cand_vox_ids,
        "cand_u_can": cand_u_list,
        "all_cand_idx": np.concatenate(cand_idx_parts),
        "all_vox_id": all_vox_id,
        "all_w_tilde": np.concatenate(w_tilde_parts),
        "all_u_can": np.vstack([u for u in cand_u_list if u.shape[0] > 0]),
        "all_t_k": np.concatenate(t_parts),
        "vox_order": vox_order,
        "vox_starts": vox_starts,
    }


def _compute_entry_contributions(
    idx: np.ndarray,
    all_vox_id: np.ndarray,
    all_w_tilde: np.ndarray,
    all_u_can: np.ndarray,
    all_t_k: np.ndarray,
    c: np.ndarray,
    U_obs: np.ndarray,
    t_obs: np.ndarray,
    c_pass: int,
    denom_cos: float,
    tau_coh: float,
) -> np.ndarray:
    if idx.size == 0:
        return np.zeros((0,), dtype=np.float64)
    v_sub = all_vox_id[idx]
    c_sub = c[v_sub]
    w_sub = all_w_tilde[idx]
    out = np.zeros(idx.size, dtype=np.float64)

    m0 = c_sub == 0
    if np.any(m0):
        out[m0] = w_sub[m0]

    m1 = (c_sub >= 1) & (c_sub < c_pass)
    if np.any(m1):
        idx_m = idx[m1]
        v_m = v_sub[m1]
        c_m = c_sub[m1]
        u_m = all_u_can[idx_m]
        t_m = all_t_k[idx_m]

        mu_max = np.einsum("ij,ij->i", u_m, U_obs[v_m, 0])
        if c_pass > 2:
            m2 = c_m >= 2
            if np.any(m2):
                dot1 = np.einsum("ij,ij->i", u_m[m2], U_obs[v_m[m2], 1])
                mu_max[m2] = np.maximum(mu_max[m2], dot1)

        g_mv = np.log2((c_m + 2.0) / (c_m + 1.0)) * np.clip((1.0 - mu_max) / denom_cos, 0.0, 1.0)
        w_coh = 1.0 / (1.0 + (np.abs(t_m - t_obs[v_m]) / tau_coh))
        out[m1] = w_sub[m1] * g_mv * w_coh
    return out


def _argmax_scale_invariant(vals: np.ndarray, elig_mask: np.ndarray) -> tuple[int, float]:
    raw_elig = np.where(elig_mask, vals, -np.inf)
    raw_max = float(np.max(raw_elig))
    if not math.isfinite(raw_max) or raw_max <= 0.0:
        return int(np.argmax(raw_elig)), raw_max
    normed = np.divide(
        vals,
        raw_max,
        out=np.zeros_like(vals, dtype=np.float64),
        where=elig_mask,
    )
    scaled_elig = np.where(elig_mask, np.round(normed, 12), -np.inf)
    return int(np.argmax(scaled_elig)), raw_max


def _run_submodular_greedy_pass(
    vox_data: dict[str, Any],
    cand_q: np.ndarray,
    cand_t: np.ndarray,
    selected_mask: np.ndarray,
    selected_indices: list[int],
    c: np.ndarray,
    U_obs: np.ndarray,
    t_obs: np.ndarray,
    F_S: float,
    target_count: int,
    min_early_stop: int,
    hw_cap: int,
    c_pass: int,
    min_dt_s: float,
    denom_cos: float,
    tau_coh: float,
    *,
    cand_q_stop: np.ndarray | None = None,
    f_stop_state: list[float] | None = None,
    stop_gain_floor: float = 0.0,
    cand_ang_mat: np.ndarray | None = None,
    cand_pos_mat: np.ndarray | None = None,
    min_rot_rad: float = 0.0,
    min_trans_m: float = 0.0,
) -> float:
    m = len(cand_q)
    q_stop = cand_q if cand_q_stop is None else cand_q_stop
    if f_stop_state is not None:
        if len(f_stop_state) == 0:
            f_stop_state.append(0.0)
        f_stop = float(f_stop_state[0])
    else:
        f_stop = float(F_S) if cand_q_stop is None else 0.0

    all_cand_idx = vox_data["all_cand_idx"]
    all_vox_id = vox_data["all_vox_id"]
    all_w_tilde = vox_data["all_w_tilde"]
    all_u_can = vox_data["all_u_can"]
    all_t_k = vox_data["all_t_k"]
    cand_vox_ids = vox_data["cand_vox_ids"]
    cand_u_can = vox_data["cand_u_can"]
    vox_order = vox_data["vox_order"]
    vox_starts = vox_data["vox_starts"]

    n_entries = all_cand_idx.size
    if n_entries > 0:
        entry_contrib = _compute_entry_contributions(
            idx=np.arange(n_entries, dtype=np.int64),
            all_vox_id=all_vox_id,
            all_w_tilde=all_w_tilde,
            all_u_can=all_u_can,
            all_t_k=all_t_k,
            c=c,
            U_obs=U_obs,
            t_obs=t_obs,
            c_pass=c_pass,
            denom_cos=denom_cos,
            tau_coh=tau_coh,
        )
    else:
        entry_contrib = np.zeros((0,), dtype=np.float64)

    while len(selected_indices) < target_count:
        rem_mask = ~selected_mask
        if not np.any(rem_mask):
            break

        if selected_indices:
            sel_arr = np.asarray(selected_indices, dtype=np.int64)
            if min_dt_s > 0.0:
                sel_t = cand_t[sel_arr]
                dt_to_sel = np.min(np.abs(cand_t[:, None] - sel_t[None, :]), axis=1)
                dt_ok = dt_to_sel >= (min_dt_s - 1e-6)
            else:
                dt_ok = np.ones(m, dtype=bool)

            if (
                cand_ang_mat is not None
                and cand_pos_mat is not None
                and (min_rot_rad > 0.0 or min_trans_m > 0.0)
            ):
                rot_close = (
                    cand_ang_mat[:, sel_arr] < (min_rot_rad - 1e-9)
                    if min_rot_rad > 0.0
                    else np.ones((m, sel_arr.size), dtype=bool)
                )
                pos_close = (
                    np.round(cand_pos_mat[:, sel_arr] / max(min_trans_m, 1e-12), 9) < (1.0 - 1e-9)
                    if min_trans_m > 0.0
                    else np.ones((m, sel_arr.size), dtype=bool)
                )
                too_close = np.any(rot_close & pos_close, axis=1)
                elig_mask = rem_mask & dt_ok & (~too_close)
                if not np.any(elig_mask):
                    elig_mask = rem_mask & dt_ok
            else:
                elig_mask = rem_mask & dt_ok

            if not np.any(elig_mask):
                elig_mask = rem_mask
        else:
            elig_mask = rem_mask

        if n_entries == 0:
            gains = np.zeros(m, dtype=np.float64)
            stop_gains = np.zeros(m, dtype=np.float64)
        else:
            cand_sums = np.bincount(all_cand_idx, weights=entry_contrib, minlength=m)
            gains = cand_q * cand_sums
            stop_gains = q_stop * cand_sums

        best_gain_idx, raw_max_gain = _argmax_scale_invariant(gains, elig_mask)
        _, max_stop_gain = _argmax_scale_invariant(stop_gains, elig_mask)

        stop_thresh = max(
            f_stop / (2.0 * float(max(hw_cap, 1))),
            float(stop_gain_floor),
        )
        if (
            len(selected_indices) >= min_early_stop
            and (f_stop > 0.0 or stop_gain_floor > 0.0)
            and max_stop_gain < stop_thresh
        ):
            break

        if raw_max_gain <= 0.0:
            best_k, _ = _argmax_scale_invariant(cand_q, elig_mask)
        else:
            best_k = best_gain_idx

        selected_mask[best_k] = True
        selected_indices.append(best_k)
        F_S += float(gains[best_k])
        f_stop += float(stop_gains[best_k])
        if f_stop_state is not None:
            f_stop_state[0] = f_stop

        v_sel = cand_vox_ids[best_k]
        u_sel = cand_u_can[best_k]
        if v_sel.size > 0:
            c_prev = c[v_sel]
            m_first = c_prev == 0
            if np.any(m_first):
                v_f = v_sel[m_first]
                U_obs[v_f, 0] = u_sel[m_first]
                t_obs[v_f] = cand_t[best_k]
            m_second = c_prev == 1
            if np.any(m_second):
                v_s = v_sel[m_second]
                U_obs[v_s, 1] = u_sel[m_second]
            c[v_sel] = c_prev + 1

            if n_entries > 0:
                aff_parts = [vox_order[vox_starts[int(v)] : vox_starts[int(v) + 1]] for v in v_sel]
                aff_idx = np.concatenate(aff_parts) if len(aff_parts) > 1 else aff_parts[0]
                if aff_idx.size > 0:
                    entry_contrib[aff_idx] = _compute_entry_contributions(
                        idx=aff_idx,
                        all_vox_id=all_vox_id,
                        all_w_tilde=all_w_tilde,
                        all_u_can=all_u_can,
                        all_t_k=all_t_k,
                        c=c,
                        U_obs=U_obs,
                        t_obs=t_obs,
                        c_pass=c_pass,
                        denom_cos=denom_cos,
                        tau_coh=tau_coh,
                    )

    if f_stop_state is not None:
        f_stop_state[0] = f_stop
    return F_S


def _strip_internal_candidate_fields(cand: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cand.items() if k not in _INTERNAL_STAGE3_CACHE_KEYS}


def _try_load_fast_server_vio_df(session_dir: str) -> pd.DataFrame | None:
    """Fast-path read of processed_vio.csv without importing app.pipeline.runner."""
    vio_path = os.path.join(session_dir, "processed_vio.csv")
    if not os.path.isfile(vio_path) or os.path.getsize(vio_path) <= 0:
        return None
    vio_cols = ["device_timestamp_ns", "x", "y", "z", "qx", "qy", "qz", "qw"]
    try:
        vio_df = pd.read_csv(vio_path)
    except Exception:
        return None
    if vio_df.empty or not set(vio_cols).issubset(set(vio_df.columns)):
        return None
    try:
        if not np.all(np.isfinite(vio_df[vio_cols].to_numpy(dtype=np.float64))):
            return None
    except Exception:
        return None
    vio_df.attrs["pose_source"] = "server_vio"
    vio_df.attrs["camera_frame_convention"] = "sensor_opencv"
    return vio_df


def select_unified_keyframes(
    session_dir: str,
    pose_df: pd.DataFrame | None = None,
    lidar_pack: dict[str, Any] | None = None,
    K: np.ndarray | None = None,
    prefer_server_vio: bool = True,
    apply_island_filter: bool = True,
    max_vggt: int | None = None,
    max_depthor: int | None = None,
    vram_gb_override: float | None = None,
    config: KeyframeSelectionConfig | None = None,
) -> KeyframeSelectionResult:
    """Run unified 3-stage optical/kinematic/Fisher RGB-LiDAR scoring and SE(3)-canonical
    surface-voxel submodular selection to produce strictly nested VGGT <= Depthor+ keyframes."""
    cfg = config or KeyframeSelectionConfig()
    if pose_df is None:
        if prefer_server_vio:
            pose_df = _try_load_fast_server_vio_df(session_dir)
        if pose_df is None:
            from app.pipeline.runner import load_pose_table_for_tsdf

            pose_df = load_pose_table_for_tsdf(
                session_dir,
                apply_island_filter=apply_island_filter,
                prefer_server_vio=prefer_server_vio,
            )

    pose_source = pose_df.attrs.get("pose_source") if pose_df is not None else None
    island = pose_df.attrs.get("selected_island_frames") if pose_df is not None else None
    island_start = int(island[0]) if island else None
    island_end = int(island[1]) if island else None
    discarded_frames = int(pose_df.attrs.get("discarded_frames", 0) or 0) if pose_df is not None else 0

    candidates, diagnostics = score_candidate_pool(
        session_dir=session_dir,
        pose_df=pose_df,
        lidar_pack=lidar_pack,
        K=K,
        config=cfg,
    )
    diagnostics["pose_source"] = pose_source
    diagnostics["island_frame_start"] = island_start
    diagnostics["island_frame_end"] = island_end
    diagnostics["discarded_frames"] = discarded_frames

    if not candidates:
        budget = compute_adaptive_keyframe_budgets(
            nu_scene=0.0,
            candidate_count=0,
            vram_gb=vram_gb_override,
            max_vggt_override=max_vggt,
            max_depthor_override=max_depthor,
        )
        diagnostics.update(
            {
                "nu_scene": 0.0,
                "w_scene": 0.0,
                "w_bar_frame": 0.0,
                "n_voxels": 0,
                "delta_v_m": 0.0,
                "objective_f_opt": 0.0,
                "n_vggt_selected": 0,
                "n_depthor_selected": 0,
            }
        )
        return KeyframeSelectionResult(
            vggt_keyframes=[],
            depthor_keyframes=[],
            budget=budget,
            diagnostics=diagnostics,
        )

    R_can, c_can = _build_canonical_se3_gauge(candidates, pose_df)
    vox_data = _build_stage3_voxel_representation(candidates, R_can, c_can, cfg)

    budget = compute_adaptive_keyframe_budgets(
        nu_scene=vox_data["nu_scene"],
        candidate_count=len(candidates),
        vram_gb=vram_gb_override,
        max_vggt_override=max_vggt,
        max_depthor_override=max_depthor,
    )

    m = len(candidates)
    n_voxels = vox_data["n_voxels"]
    if diagnostics.get("shutter_source") == "bound_180deg":
        r_sharp_arr = np.array([float(c_item["r_sharp"]) for c_item in candidates], dtype=np.float64)
        r_exp_arr = np.array([float(c_item["r_exp"]) for c_item in candidates], dtype=np.float64)
        r_kin_arr = np.array([float(c_item["r_kin"]) for c_item in candidates], dtype=np.float64)
        r_tof_arr = np.array([float(c_item["r_tof"]) for c_item in candidates], dtype=np.float64)
        r_kin_eff = np.minimum(1.0, r_kin_arr / 0.5)
        cand_q = np.clip(r_sharp_arr * r_kin_eff * r_exp_arr * r_tof_arr, 0.0, 1.0)
        cand_q_stop = r_sharp_arr * r_exp_arr * r_kin_eff
    else:
        cand_q = np.array([float(c_item["q_score"]) for c_item in candidates], dtype=np.float64)
        cand_q_stop = np.array(
            [float(c_item["r_sharp"]) * float(c_item["r_exp"]) * float(c_item["r_kin"]) for c_item in candidates],
            dtype=np.float64,
        )
    cand_t = np.array([float(c_item["time_s"]) for c_item in candidates], dtype=np.float64)
    dt_lidar_s = max(float(candidates[0]["_dt_lidar_s"]), 0.0)
    theta_joint = float(candidates[0]["_theta_joint_rad"])
    denom_cos = max(1.0 - math.cos(theta_joint), 1e-6)
    tau_coh = (cfg.sigma_tof_m * cfg.sigma_tof_m) / max(cfg.d_vio_m2_per_s, 1e-12)

    selected_mask = np.zeros(m, dtype=bool)
    selected_indices: list[int] = []
    c_counts = np.zeros(n_voxels, dtype=np.int32)
    U_obs = np.zeros((n_voxels, 2, 3), dtype=np.float64)
    t_obs = np.zeros(n_voxels, dtype=np.float64)
    f_stop_state_p1 = [0.0]

    R_all = np.stack([c_item["_R_wc"] for c_item in candidates], axis=0)
    R_flat = R_all.reshape(m, 9)
    cand_ang_mat = np.round(np.arccos(np.clip((R_flat @ R_flat.T - 1.0) * 0.5, -1.0, 1.0)), 9)
    t_all = np.stack([c_item["_t_wc"] for c_item in candidates], axis=0)
    cand_pos_mat = np.linalg.norm(t_all[:, None, :] - t_all[None, :, :], axis=2)

    min_rot = round(0.25 * theta_joint, 9)
    min_trans = float(vox_data["delta_v_m"])

    # Pass 1: VGGT subset (C_pass = 2, spacing >= 2 * dt_lidar_s)
    F_S = _run_submodular_greedy_pass(
        vox_data=vox_data,
        cand_q=cand_q,
        cand_t=cand_t,
        selected_mask=selected_mask,
        selected_indices=selected_indices,
        c=c_counts,
        U_obs=U_obs,
        t_obs=t_obs,
        F_S=0.0,
        target_count=budget.target_vggt,
        min_early_stop=12,
        hw_cap=budget.vggt_hw_cap,
        c_pass=2,
        min_dt_s=2.0 * dt_lidar_s,
        denom_cos=denom_cos,
        tau_coh=tau_coh,
        cand_q_stop=cand_q_stop,
        f_stop_state=f_stop_state_p1,
        stop_gain_floor=0.0,
        cand_ang_mat=cand_ang_mat,
        cand_pos_mat=cand_pos_mat,
        min_rot_rad=min_rot,
        min_trans_m=min_trans,
    )
    vggt_indices = sorted(selected_indices, key=lambda idx: int(candidates[idx]["source_frame_index"]))

    # Pass 2: Depthor+/TSDF superset seeded with S_vggt (C_pass = 3, spacing >= dt_lidar_s)
    f_stop_state_p2 = [0.0]
    rem_cap_p2 = max(budget.depthor_hw_cap - len(vggt_indices), 1)
    pass2_gain_floor = f_stop_state_p1[0] / (4.0 * float(max(budget.depthor_hw_cap, 1)))
    F_S = _run_submodular_greedy_pass(
        vox_data=vox_data,
        cand_q=cand_q,
        cand_t=cand_t,
        selected_mask=selected_mask,
        selected_indices=selected_indices,
        c=c_counts,
        U_obs=U_obs,
        t_obs=t_obs,
        F_S=F_S,
        target_count=budget.target_depthor,
        min_early_stop=max(len(vggt_indices), 24),
        hw_cap=rem_cap_p2,
        c_pass=3,
        min_dt_s=dt_lidar_s,
        denom_cos=denom_cos,
        tau_coh=tau_coh,
        cand_q_stop=cand_q_stop,
        f_stop_state=f_stop_state_p2,
        stop_gain_floor=pass2_gain_floor,
        cand_ang_mat=cand_ang_mat,
        cand_pos_mat=cand_pos_mat,
        min_rot_rad=min_rot,
        min_trans_m=min_trans,
    )
    depthor_indices = sorted(selected_indices, key=lambda idx: int(candidates[idx]["source_frame_index"]))

    vggt_keyframes = [_strip_internal_candidate_fields(candidates[idx]) for idx in vggt_indices]
    depthor_keyframes = [_strip_internal_candidate_fields(candidates[idx]) for idx in depthor_indices]

    diagnostics.update(
        {
            "nu_scene": float(vox_data["nu_scene"]),
            "w_scene": float(vox_data["w_scene"]),
            "w_bar_frame": float(vox_data["w_bar_frame"]),
            "n_voxels": int(n_voxels),
            "delta_v_m": float(vox_data["delta_v_m"]),
            "objective_f_s": float(F_S),
            "objective_f_opt": float(f_stop_state_p1[0] + f_stop_state_p2[0]),
            "n_vggt_selected": len(vggt_keyframes),
            "n_depthor_selected": len(depthor_keyframes),
        }
    )

    return KeyframeSelectionResult(
        vggt_keyframes=vggt_keyframes,
        depthor_keyframes=depthor_keyframes,
        budget=budget,
        diagnostics=diagnostics,
    )


def _format_manifest_frame_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_frame_index": int(rec["source_frame_index"]),
        "source_filename": str(rec["source_filename"]),
        "device_timestamp_ns": int(rec["device_timestamp_ns"]),
        "time_s": float(rec["time_s"]),
        "x": float(rec["x"]),
        "y": float(rec["y"]),
        "z": float(rec["z"]),
        "qx": float(rec["qx"]),
        "qy": float(rec["qy"]),
        "qz": float(rec["qz"]),
        "qw": float(rec["qw"]),
        "q_score": float(rec["q_score"]),
        "r_sharp": float(rec["r_sharp"]),
        "r_kin": float(rec["r_kin"]),
        "r_exp": float(rec["r_exp"]),
        "r_tof": float(rec["r_tof"]),
        "in_rgb_tof_count": int(rec["in_rgb_tof_count"]),
        "tracked_features": int(rec["tracked_features"]),
        "tracking_ratio": float(rec["tracking_ratio"]),
    }


def export_selected_keyframes(
    session_dir: str,
    result: KeyframeSelectionResult,
    export_vggt_images: bool = False,
) -> dict[str, Any]:
    """Export unified Depthor+ and (optionally) zero-copy unrotated VGGT keyframe manifests."""
    if not result.depthor_keyframes:
        return {
            "keyframes_manifest_path": None,
            "vggt_manifest_path": None,
            "n_depthor_exported": 0,
            "n_vggt_exported": 0,
        }

    diag = result.diagnostics or {}
    pose_source = diag.get("pose_source")
    island_start = diag.get("island_frame_start")
    island_end = diag.get("island_frame_end")
    budget_dict = asdict(result.budget)
    depthor_indices = [int(r["source_frame_index"]) for r in result.depthor_keyframes]
    vggt_indices = [int(r["source_frame_index"]) for r in result.vggt_keyframes]

    kf_dir = os.path.join(session_dir, "keyframes_selected")
    os.makedirs(kf_dir, exist_ok=True)
    keyframes_man_path = os.path.join(kf_dir, "keyframe_manifest.json")
    kf_payload = {
        "selector_version": SELECTOR_VERSION,
        "pose_source": pose_source,
        "island_frame_start": island_start,
        "island_frame_end": island_end,
        "n_depthor_selected": len(result.depthor_keyframes),
        "n_vggt_selected": len(result.vggt_keyframes),
        "depthor_source_frame_indices": depthor_indices,
        "vggt_source_frame_indices": vggt_indices,
        "budget": budget_dict,
        "frames": [_format_manifest_frame_record(r) for r in result.depthor_keyframes],
    }
    with open(keyframes_man_path, "w", encoding="utf-8") as fh:
        json.dump(kf_payload, fh, indent=2)

    vggt_man_path: str | None = None
    n_vggt_exported = 0
    if export_vggt_images and result.vggt_keyframes:
        img_dir = os.path.join(kf_dir, "images")
        if os.path.islink(img_dir):
            os.unlink(img_dir)
        elif os.path.isdir(img_dir):
            shutil.rmtree(img_dir)
        os.makedirs(img_dir, exist_ok=True)

        vggt_frames_out: list[dict[str, Any]] = []
        for i, rec in enumerate(result.vggt_keyframes):
            src_path = rec.get("_rgb_path") or rec.get("rgb_path")
            if not src_path or not os.path.isfile(src_path):
                src_path = os.path.join(session_dir, "rgb", str(rec["source_filename"]))
            ext = ".png" if str(src_path).lower().endswith(".png") else ".jpg"
            vggt_filename = f"{i:06d}{ext}"
            dst_path = os.path.join(img_dir, vggt_filename)
            shutil.copy2(src_path, dst_path)
            vggt_frames_out.append(
                {
                    "vggt_filename": vggt_filename,
                    "source_filename": str(rec["source_filename"]),
                    "source_frame_index": int(rec["source_frame_index"]),
                    "device_timestamp_ns": int(rec["device_timestamp_ns"]),
                    "x": float(rec["x"]),
                    "y": float(rec["y"]),
                    "z": float(rec["z"]),
                    "qx": float(rec["qx"]),
                    "qy": float(rec["qy"]),
                    "qz": float(rec["qz"]),
                    "qw": float(rec["qw"]),
                }
            )

        vggt_dir = os.path.join(session_dir, "vggt")
        if os.path.islink(vggt_dir):
            os.unlink(vggt_dir)
        os.makedirs(vggt_dir, exist_ok=True)
        vggt_man_path = os.path.join(vggt_dir, "keyframe_manifest.json")
        vggt_payload = {
            "selector_version": SELECTOR_VERSION,
            "pose_source": pose_source,
            "island_frame_start": island_start,
            "island_frame_end": island_end,
            "n_selected": len(result.depthor_keyframes),
            "n_sent_to_vggt": len(vggt_frames_out),
            "tsdf_source_frame_indices": depthor_indices,
            "depthor_source_frame_indices": depthor_indices,
            "vggt_source_frame_indices": vggt_indices,
            "budget": budget_dict,
            "frames": vggt_frames_out,
        }
        with open(vggt_man_path, "w", encoding="utf-8") as fh:
            json.dump(vggt_payload, fh, indent=2)
        n_vggt_exported = len(vggt_frames_out)

    return {
        "keyframes_manifest_path": keyframes_man_path,
        "vggt_manifest_path": vggt_man_path,
        "n_depthor_exported": len(result.depthor_keyframes),
        "n_vggt_exported": n_vggt_exported,
    }
