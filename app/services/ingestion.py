import io
import os
import re

import numpy as np
import pandas as pd

from app.core.exceptions import SensorDataIngestionError
from app.services.alignment import calculate_robust_jitter, fit_clock_alignment_model

IMU_CANONICAL_MAPPINGS: dict[str, list[str]] = {
    "timestamp_ns": [
        "timestamp_ns",
        "timestamp",
        "#timestamp",
        "time",
        "t",
        "mcu_timestamp_ns",
        "device_timestamp_ns",
        "header.stamp",
        "header_stamp",
    ],
    "accel_x": [
        "accel_x",
        "ax",
        "a_x",
        "linear_acceleration.x",
        "accelerometer_x",
        "acc_x",
    ],
    "accel_y": [
        "accel_y",
        "ay",
        "a_y",
        "linear_acceleration.y",
        "accelerometer_y",
        "acc_y",
    ],
    "accel_z": [
        "accel_z",
        "az",
        "a_z",
        "linear_acceleration.z",
        "accelerometer_z",
        "acc_z",
    ],
    "gyro_x": [
        "gyro_x",
        "gx",
        "g_x",
        "angular_velocity.x",
        "gyroscope_x",
        "gyr_x",
        "rotation_rate_x",
    ],
    "gyro_y": [
        "gyro_y",
        "gy",
        "g_y",
        "angular_velocity.y",
        "gyroscope_y",
        "gyr_y",
        "rotation_rate_y",
    ],
    "gyro_z": [
        "gyro_z",
        "gz",
        "g_z",
        "angular_velocity.z",
        "gyroscope_z",
        "gyr_z",
        "rotation_rate_z",
    ],
}

PHONE_IMU_MAPPINGS: dict[str, list[str]] = {
    "device_timestamp_ns": ["timestamp_nanos", "timestamp_ns", "timestamp", "time"],
    "ax": ["ax", "a_x", "acc_x", "accel_x"],
    "ay": ["ay", "a_y", "acc_y", "accel_y"],
    "az": ["az", "a_z", "acc_z", "accel_z"],
    "gx": ["gx", "g_x", "gyro_x"],
    "gy": ["gy", "g_y", "gyro_y"],
    "gz": ["gz", "g_z", "gyro_z"],
}


def resolve_imu_scale(manifest: dict | None) -> str:
    if not isinstance(manifest, dict):
        return "mag_heuristic"
    streams = manifest.get("streams") if isinstance(manifest.get("streams"), dict) else {}
    imu = streams.get("imu") if isinstance(streams.get("imu"), dict) else {}
    unit = imu.get("unit_status")
    ver = manifest.get("schema_version")
    if unit == "si_bno08x_div_1000":
        return "identity"
    if unit == "raw_counts_unconfirmed":
        return "div_1000"
    ver_s = str(ver) if ver is not None else None
    if ver_s in {"1.3"}:
        return "identity"
    if ver_s in {"1.1", "1.2"}:
        return "div_1000"
    if ver_s in {"1", "1.0"}:
        return "identity"
    if ver_s is None:
        return "mag_heuristic"
    return "mag_heuristic"


def parse_telemetry_csv(
    file_stream: io.BytesIO,
    column_mappings: dict[str, list[str]],
    *,
    imu_scale: str = "mag_heuristic",
    optional_columns: frozenset[str] | None = None,
) -> pd.DataFrame:
    """Read CSV, strip BOM, trim whitespace, map case-insensitive aliases using PyArrow."""
    file_stream.seek(0)
    row_count = 0
    first_line_bytes = file_stream.readline()
    if first_line_bytes:
        row_count += 1
        if len(first_line_bytes) > 65536:
            raise ValueError("CSV line exceeds 65536 byte limit.")

        first_line_cleaned = first_line_bytes
        if first_line_cleaned.startswith(b"\xef\xbb\xbf"):
            first_line_cleaned = first_line_cleaned[3:]

        first_line_str = first_line_cleaned.decode("utf-8", errors="replace").rstrip("\r\n")
        header_cols = [c.strip().lower() for c in first_line_str.split(",")]
        if len(header_cols) > 150:
            raise ValueError("CSV exceeds maximum columns limit of 150.")

    for line in file_stream:
        row_count += 1
        if row_count > 120001:
            raise ValueError("CSV exceeds maximum rows limit of 120,000.")
        if len(line) > 65536:
            raise ValueError("CSV line exceeds 65536 byte limit.")

    file_stream.seek(0)
    content = file_stream.read()

    # Strip UTF-8 BOM if present
    if content.startswith(b"\xef\xbb\xbf"):
        content = content[3:]

    df = pd.read_csv(
        io.BytesIO(content),
        engine="pyarrow",
        dtype_backend="pyarrow",
    )

    # Security: check payload limits to prevent OOM / resource exhaustion crashes
    if len(df.columns) > 150:
        raise ValueError("CSV exceeds maximum columns limit of 150.")
    if len(df) > 120000:
        raise ValueError("CSV exceeds maximum rows limit of 120,000.")

    # Convert columns to string lower
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Detect 16-element pose matrix columns to automatically reconstruct translations & quaternions
    matrix_cols = [f"transform_{i}" for i in range(16)]
    alt_matrix_cols = [f"m{i}{j}" for i in range(4) for j in range(4)]
    has_matrix = all(col in df.columns for col in matrix_cols)
    has_alt_matrix = all(col in df.columns for col in alt_matrix_cols)
    if has_matrix or has_alt_matrix:
        cols_to_use = matrix_cols if has_matrix else alt_matrix_cols
        # Use import here to avoid circular dependencies
        from app.services.calibration import parse_4x4_pose_matrix

        pose_data = df[cols_to_use].to_numpy(dtype=float)
        translations = []
        quaternions = []
        for row_idx in range(len(pose_data)):
            tx, ty, tz, q = parse_4x4_pose_matrix(pose_data[row_idx])
            translations.append([tx, ty, tz])
            quaternions.append(q)
        translations = np.array(translations)
        quaternions = np.array(quaternions)
        df["x"] = translations[:, 0]
        df["y"] = translations[:, 1]
        df["z"] = translations[:, 2]
        df["qx"] = quaternions[:, 0]
        df["qy"] = quaternions[:, 1]
        df["qz"] = quaternions[:, 2]
        df["qw"] = quaternions[:, 3]

    mapped_data = {}
    optional = optional_columns or frozenset()

    for target_col, aliases in column_mappings.items():
        if target_col.endswith("_{0..63}"):
            base_name = target_col.replace("_{0..63}", "").lower()
            for i in range(64):
                col_key = f"{base_name}_{i}"
                possible_aliases = [
                    col_key,
                    f"{base_name}_{i:02d}",
                    f"{base_name[0]}{i}",
                    f"{base_name[0]}{i:02d}",
                    f"{base_name}{i}",
                    f"{base_name}{i:02d}",
                ]
                found_col = next((a for a in possible_aliases if a in df.columns), None)
                if found_col is not None:
                    mapped_data[col_key] = df[found_col]
                else:
                    raise ValueError(f"Missing column required for pattern: {col_key}")
            continue

        matched_col = None
        for alias in [target_col] + aliases:
            alias_lower = alias.lower()
            if alias_lower in df.columns:
                matched_col = alias_lower
                break

        if matched_col is None:
            if target_col in optional:
                continue
            raise ValueError(f"Required column target mapping not found: {target_col}")
        else:
            mapped_data[target_col] = df[matched_col]

    out_df = pd.DataFrame(mapped_data)

    # Drop any rows where mcu_timestamp_ns, device_timestamp_ns, or timestamp_ns columns contain NaN values
    ts_cols = [
        col
        for col in ["mcu_timestamp_ns", "device_timestamp_ns", "timestamp_ns"]
        if col in out_df.columns
    ]
    if ts_cols:
        out_df = out_df.dropna(subset=ts_cols)

    accel_pairs = [
        (["accel_x", "accel_y", "accel_z"], ["gyro_x", "gyro_y", "gyro_z"]),
        (["ax", "ay", "az"], ["gx", "gy", "gz"]),
    ]
    if imu_scale not in {"identity", "div_1000", "mag_heuristic"}:
        raise ValueError(f"Unknown imu_scale: {imu_scale}")
    if imu_scale != "identity":
        for accel_cols, gyro_cols in accel_pairs:
            if not all(c in out_df.columns for c in accel_cols):
                continue
            if imu_scale == "div_1000":
                for c in accel_cols:
                    out_df[c] = out_df[c].astype(float) / 1000.0
                for c in gyro_cols:
                    if c in out_df.columns:
                        out_df[c] = out_df[c].astype(float) / 1000.0
            elif imu_scale == "mag_heuristic":
                accel_data = out_df[accel_cols].astype(float).to_numpy()
                accel_mag = np.linalg.norm(accel_data, axis=1)
                if (
                    len(accel_mag) > 0
                    and np.any(~np.isnan(accel_mag))
                    and np.nanmedian(accel_mag) > 500.0
                ):
                    for c in accel_cols:
                        out_df[c] = (out_df[c].astype(float) / 1000.0) * 9.80665
                    for c in gyro_cols:
                        if c in out_df.columns:
                            out_df[c] = (out_df[c].astype(float) / 1000.0) * (np.pi / 180.0)
            break

    # Enforce float finiteness for telemetry metrics
    for col in out_df.columns:
        if pd.api.types.is_float_dtype(out_df[col]):
            vals = out_df[col].to_numpy(dtype=float, na_value=np.nan)
            if not np.all(np.isfinite(vals[~np.isnan(vals)])):
                raise ValueError(f"Non-finite float values detected in column: {col}")

    return out_df


def parse_phone_imu(session_dir: str) -> pd.DataFrame:
    phone_imu_path = os.path.join(session_dir, "phone_imu.csv")
    if not os.path.exists(phone_imu_path):
        raise SensorDataIngestionError(
            f"Required IMU file 'phone_imu.csv' missing in session directory: {session_dir}"
        )
    try:
        with open(phone_imu_path, "rb") as f:
            stream = io.BytesIO(f.read())
        return parse_telemetry_csv(
            stream, PHONE_IMU_MAPPINGS, imu_scale="identity"
        )
    except SensorDataIngestionError:
        raise
    except Exception as exc:
        raise SensorDataIngestionError(f"Failed to ingest IMU telemetry: {exc}") from exc


def detect_time_unit(timestamps: pd.Series, is_mcu: bool) -> float:
    """Return scaling factor to multiply by to yield nanoseconds."""
    t_arr = timestamps.dropna().to_numpy(dtype=np.float64)
    if len(t_arr) < 2:
        return 1.0

    if not is_mcu:
        deltas = np.diff(t_arr)
        dt_median = np.median(deltas) if len(deltas) > 0 else 0.0
        # If delta between consecutive samples is >= 2,000,000 ticks (> 2 ms),
        # this is unambiguously a nanosecond stream (e.g. Android monotonic uptime
        # reaching 14-28 days or Unix nanoseconds). Any other unit (s, ms, us)
        # with dt >= 2e6 would mean > 2 seconds between samples.
        if dt_median >= 2_000_000:
            return 1.0

        t_mean = np.mean(t_arr)
        if 1.2e9 <= t_mean < 2.5e9:
            return 1e9
        elif 1.2e12 <= t_mean < 2.5e12:
            return 1e6
        elif 1.2e15 <= t_mean < 2.5e15:
            return 1e3
        else:
            return 1.0
    else:
        deltas = np.diff(t_arr)
        dt_k = np.median(deltas)
        if dt_k < 0.5:
            return 1e9
        elif 0.5 <= dt_k < 500.0:
            return 1e6
        elif 500.0 <= dt_k < 500000.0:
            return 1e3
        else:
            return 1.0


def reconstruct_mcu_rollover(timestamps: list[int] | list[float] | np.ndarray) -> np.ndarray:
    """Unwrap 32-bit raw timer rollovers based on 2^32 bounds BEFORE unit scaling is applied."""
    ts_arr = np.array(timestamps, dtype=np.float64)
    if len(ts_arr) < 2:
        if len(ts_arr) == 0:
            return np.array([], dtype=np.int64)
        val = np.nan_to_num(ts_arr)
        if np.any(np.remainder(val, 1) != 0):
            return val
        return val.astype(np.int64)

    valid_mask = ~np.isnan(ts_arr) & np.isfinite(ts_arr)
    if not np.any(valid_mask):
        return np.zeros_like(ts_arr, dtype=np.int64)

    valid_idx = np.flatnonzero(valid_mask)
    valid_ts = ts_arr[valid_mask]

    # Detect if timestamps are float seconds:
    # 1. dt < 0.5s (high-rate seconds stream, e.g. 10Hz-400Hz)
    # 2. Or values have fractional parts and max < 1e7 (e.g. 1Hz or low-rate seconds stream)
    is_float_seconds = False
    if len(valid_ts) >= 2:
        diffs = np.diff(valid_ts)
        non_zero_diffs = np.abs(diffs[diffs != 0])
        dt_median = np.median(non_zero_diffs) if len(non_zero_diffs) > 0 else 0.0
        if dt_median < 0.5:
            is_float_seconds = True

    # Evaluate fractional check fallback for all valid_ts (including len >= 2 with dt >= 0.5)
    if not is_float_seconds and np.any(np.remainder(valid_ts, 1) != 0) and np.nanmax(valid_ts) < 1e7:
        is_float_seconds = True

    if is_float_seconds:
        # Microsecond counter (2^32 us) represented in seconds:
        # Period is 2^32 * 1e-6 = 4294.967296 seconds
        period = 4294967296 * 1e-6
        rollover_threshold = -2147483648 * 1e-6
        if len(valid_ts) >= 2:
            diffs = np.diff(valid_ts)
            rollovers = diffs < rollover_threshold
            carry = np.cumsum(rollovers) * period
            unwrapped_valid = np.zeros_like(valid_ts, dtype=np.float64)
            unwrapped_valid[0] = valid_ts[0]
            unwrapped_valid[1:] = valid_ts[1:] + carry
        else:
            unwrapped_valid = valid_ts

        unwrapped_full = np.zeros_like(ts_arr, dtype=np.float64)
        unwrapped_full[valid_mask] = unwrapped_valid

        nan_mask = ~valid_mask
        if np.any(nan_mask):
            unwrapped_full[nan_mask] = np.interp(
                np.flatnonzero(nan_mask), valid_idx, unwrapped_valid
            )
        return unwrapped_full
    else:
        valid_ts_int = np.round(valid_ts).astype(np.int64)
        if len(valid_ts_int) >= 2:
            diffs = np.diff(valid_ts_int)
            rollovers = diffs < -2147483648
            carry = np.cumsum(rollovers) * 4294967296
            unwrapped_valid = np.zeros_like(valid_ts_int, dtype=np.int64)
            unwrapped_valid[0] = valid_ts_int[0]
            unwrapped_valid[1:] = valid_ts_int[1:] + carry
        else:
            unwrapped_valid = valid_ts_int

        unwrapped_full = np.zeros_like(ts_arr, dtype=np.float64)
        unwrapped_full[valid_mask] = unwrapped_valid.astype(np.float64)

        nan_mask = ~valid_mask
        if np.any(nan_mask):
            unwrapped_full[nan_mask] = np.interp(
                np.flatnonzero(nan_mask), valid_idx, unwrapped_valid.astype(np.float64)
            )
        return unwrapped_full.astype(np.int64)


def normalize_timestamps(timestamps: pd.Series | np.ndarray, is_mcu: bool = True) -> np.ndarray:
    """Normalize timestamps to nanoseconds int64, handling 32-bit MCU rollover without truncation."""
    unwrapped = reconstruct_mcu_rollover(timestamps)
    s = pd.Series(unwrapped) if not isinstance(unwrapped, pd.Series) else unwrapped
    scale = detect_time_unit(s, is_mcu=is_mcu)
    return np.round(np.asarray(unwrapped, dtype=np.float64) * scale).astype(np.int64)



def parse_odometry_csv(file_stream: io.BytesIO) -> pd.DataFrame:
    mappings = {
        "timestamp": ["timestamp"],
        "frame": ["frame"],
        "x": ["x", "pos_x"],
        "y": ["y", "pos_y"],
        "z": ["z", "pos_z"],
        "qx": ["qx", "quat_x"],
        "qy": ["qy", "quat_y"],
        "qz": ["qz", "quat_z"],
        "qw": ["qw", "quat_w"],
    }
    df = parse_telemetry_csv(file_stream, mappings, imu_scale="identity")
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    dt_odo = float(np.nanmedian(np.abs(np.diff(ts)))) if len(ts) >= 2 else 0.0
    if dt_odo >= 1e5 or float(np.nanmedian(np.abs(ts))) >= 1e11:
        device = np.rint(ts).astype(np.int64)
    else:
        device = np.rint(ts * 1e9).astype(np.int64)
    out = pd.DataFrame({
        "device_timestamp_ns": device,
        "frame": df["frame"].to_numpy(),
        "x": df["x"].to_numpy(dtype=np.float64),
        "y": df["y"].to_numpy(dtype=np.float64),
        "z": df["z"].to_numpy(dtype=np.float64),
        "qx": df["qx"].to_numpy(dtype=np.float64),
        "qy": df["qy"].to_numpy(dtype=np.float64),
        "qz": df["qz"].to_numpy(dtype=np.float64),
        "qw": df["qw"].to_numpy(dtype=np.float64),
    })
    return out


def select_best_tracking_island(
    pose_df: pd.DataFrame,
    imu_df: pd.DataFrame | None = None,
    pose_convention: str = "opengl",
) -> pd.DataFrame:
    """Delegate multi-island SE(3) velocity-bridged trajectory stitching to runner implementation."""
    from app.pipeline.runner import select_best_tracking_island as _runner_select_best_tracking_island

    return _runner_select_best_tracking_island(
        pose_df, imu_df=imu_df, pose_convention=pose_convention
    )


def assign_seq_num(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "seq_num" not in out.columns:
        out["seq_num"] = np.arange(len(out), dtype=np.int64)
    return out


def assign_primary_imu(*, phone_rows: int, hub_rows: int, odo_rows: int) -> tuple[str, str]:
    if phone_rows >= 2:
        return "phone", "constraint"
    if hub_rows >= 2:
        return "hub", "primary"
    if odo_rows >= 2:
        return "none", "none"
    return "none", "none"


def map_hub_android_from_lidar(
    hub_mcu_ns: np.ndarray,
    lidar_mcu_ns: np.ndarray,
    lidar_android_ns: np.ndarray,
    return_lidar_android: bool = False,
) -> tuple:
    if len(lidar_mcu_ns) != len(lidar_android_ns):
        raise ValueError("lidar_mcu_ns and lidar_android_ns must have equal length")
    hub_mcu_ns = np.asarray(hub_mcu_ns, dtype=np.int64)
    lidar_mcu_ns = np.asarray(lidar_mcu_ns, dtype=np.int64)
    lidar_android_ns = np.asarray(lidar_android_ns, dtype=np.int64)
    valid = np.isfinite(lidar_android_ns.astype(np.float64)) & (lidar_android_ns > 0)
    if int(np.count_nonzero(valid)) < 2:
        zeros_hub = np.zeros(len(hub_mcu_ns), dtype=np.int64)
        if return_lidar_android:
            return zeros_hub, lidar_android_ns.copy(), 1.0, 0, "insufficient_anchors"
        return zeros_hub, 1.0, 0, "insufficient_anchors"
    lm = lidar_mcu_ns[valid]
    la = lidar_android_ns[valid]
    t0_mcu = int(lm[0])
    t0_and = int(la[0])
    mcu_rel = (lm - t0_mcu).astype(np.float64)
    and_rel = (la - t0_and).astype(np.float64)
    dts = np.diff(la)
    jitter = calculate_robust_jitter(dts.astype(np.float64))
    s, c_rel = fit_clock_alignment_model(and_rel, mcu_rel, jitter)
    c_rel_i = int(round(c_rel))
    hub_rel = hub_mcu_ns.astype(np.int64) - t0_mcu
    hub_drift = np.round((s - 1.0) * hub_rel.astype(np.float64)).astype(np.int64)
    hub_and = (t0_and + c_rel_i + hub_rel + hub_drift).astype(np.int64)
    if return_lidar_android:
        lidar_rel = lidar_mcu_ns.astype(np.int64) - t0_mcu
        lidar_drift = np.round((s - 1.0) * lidar_rel.astype(np.float64)).astype(np.int64)
        lidar_and = (t0_and + c_rel_i + lidar_rel + lidar_drift).astype(np.int64)
        return hub_and, lidar_and, float(s), c_rel_i, "lidar_mcu_android"
    return hub_and, float(s), c_rel_i, "lidar_mcu_android"


def hub_gap_stats(mcu_ns: np.ndarray, max_hold_ns: int) -> dict:
    mcu_ns = np.asarray(mcu_ns, dtype=np.int64)
    if len(mcu_ns) < 2:
        return {
            "sample_count": int(len(mcu_ns)),
            "gaps_over_max_hold": 0,
            "gaps_over_100ms": 0,
            "max_gap_ns": 0,
            "dropped_intervals": [],
        }
    dt = np.diff(mcu_ns)
    dropped = []
    for i, d in enumerate(dt):
        if int(d) > int(max_hold_ns):
            dropped.append({"from_mcu": int(mcu_ns[i]), "to_mcu": int(mcu_ns[i + 1]), "dt_ns": int(d)})
    return {
        "sample_count": int(len(mcu_ns)),
        "gaps_over_max_hold": int(np.count_nonzero(dt > max_hold_ns)),
        "gaps_over_100ms": int(np.count_nonzero(dt > 100_000_000)),
        "max_gap_ns": int(dt.max()),
        "dropped_intervals": dropped,
    }


def mask_lidar_zones(
    lidar_df: pd.DataFrame, *, strict_primary_statuses: bool = False
) -> pd.DataFrame:
    out = lidar_df.copy()
    valid_statuses = [5, 9] if strict_primary_statuses else [5, 6, 9, 15]
    max_dist_m = 10.0 if strict_primary_statuses else 25.0
    for i in range(64):
        dist_col = f"distance_{i}"
        status_col = f"status_{i}"
        out[dist_col] = out[dist_col].astype(float) / 1000.0
        invalid = ~out[status_col].isin(valid_statuses) | (out[dist_col] < 0.020) | (out[dist_col] > max_dist_m)
        out.loc[invalid, dist_col] = np.nan
    return out


def reorder_bounded_dejitter_buffer(
    df: pd.DataFrame,
    ts_col: str = "mcu_timestamp_ns",
    window_ns: int = 100_000_000,
) -> pd.DataFrame:
    """Bounded de-jitter reordering buffer and MCU clock reset/rollover compensation.

    1. Detect MCU clock resets/rollovers where dt < -window_ns, shifting subsequent timestamps.
    2. Stable-sort (mergesort) by [ts_col, '_orig_idx'] to resolve bounded reordering/jitter.
    3. Ensure strictly monotonic: if ts[i] <= ts[i-1], bump ts[i] = ts[i-1] + 1000 ns (1 us).
    """
    if df is None or len(df) == 0 or ts_col not in df.columns:
        return df

    out = df.copy()
    ts = out[ts_col].to_numpy(dtype=np.int64).copy()
    n = len(ts)
    if n < 2:
        return out

    # 1. MCU clock reset/rollover detection
    diffs = np.diff(ts)
    pos_diffs = diffs[diffs > 0]
    nominal_dt = int(np.median(pos_diffs)) if len(pos_diffs) > 0 else 2_500_000
    if nominal_dt <= 0:
        nominal_dt = 1000

    shift = 0
    for i in range(1, n):
        cur_ts = ts[i] + shift
        prev_ts = ts[i - 1]
        d = cur_ts - prev_ts
        if d < -window_ns:
            # Check if this backward jump is an out-of-order delayed packet
            # or a genuine MCU reboot/clock reset.
            lookahead_end = min(n, i + 50)
            future_returns = any(
                ts[k] >= (prev_ts - shift) - window_ns for k in range(i + 1, lookahead_end)
            )

            is_reset_near_zero = (ts[i] < 5_000_000_000) or (
                (prev_ts - shift) > 2 * window_ns and ts[i] < 0.1 * (prev_ts - shift)
            )

            if not future_returns and is_reset_near_zero:
                shift += int((prev_ts - cur_ts) + nominal_dt)
        if shift > 0:
            ts[i] += shift
    out[ts_col] = ts

    # 2. Stable-sort by [ts_col, '_orig_idx']
    out["_orig_idx"] = np.arange(n, dtype=np.int64)
    out = out.sort_values(by=[ts_col, "_orig_idx"], kind="mergesort").reset_index(drop=True)
    out = out.drop(columns=["_orig_idx"])

    # 3. Drop exact duplicates (identical timestamp and measurement values)
    meas_cols = [
        c for c in out.columns
        if c not in (ts_col, "seq_num", "imu_seq_num", "lidar_seq_num")
    ]
    if meas_cols:
        out = out.drop_duplicates(subset=[ts_col] + meas_cols, keep="first").reset_index(drop=True)
    else:
        out = out.drop_duplicates(subset=[ts_col], keep="first").reset_index(drop=True)

    n = len(out)
    if n < 2:
        return out

    # 4. Distribute FIFO burst duplicate timestamps evenly across nominal sampling period (dt_nom / m)
    ts_sorted = out[ts_col].to_numpy(dtype=np.int64).copy()
    diffs_sorted = np.diff(ts_sorted)
    pos_sorted = diffs_sorted[diffs_sorted > 0]
    dt_nom = int(np.median(pos_sorted)) if len(pos_sorted) > 0 else nominal_dt
    if dt_nom <= 0:
        dt_nom = 1000

    i = 0
    while i < n:
        j = i + 1
        while j < n and ts_sorted[j] == ts_sorted[i]:
            j += 1
        m = j - i
        if m > 1:
            t_burst = ts_sorted[i]
            prev_ts = ts_sorted[i - 1] if i > 0 else (t_burst - m * dt_nom)
            max_span = max(m, int(round((m - 1) * dt_nom / m)))
            if t_burst - prev_ts > max_span:
                t_start = max(prev_ts + 1, t_burst - max_span)
                for k in range(m):
                    ts_sorted[i + k] = t_start + int(round(k * (t_burst - t_start) / max(m - 1, 1)))
            else:
                next_ts = ts_sorted[j] if j < n else (t_burst + m * dt_nom)
                avail_fwd = max(m, min(dt_nom, next_ts - t_burst))
                step = max(1, avail_fwd // m)
                for k in range(1, m):
                    ts_sorted[i + k] = t_burst + k * step
        i = j

    # Final strictly monotonic guard
    for i in range(1, n):
        if ts_sorted[i] <= ts_sorted[i - 1]:
            ts_sorted[i] = ts_sorted[i - 1] + max(1, dt_nom // max(n, 2))
    out[ts_col] = ts_sorted

    return out


def build_cross_stream_index_map(
    lidar_df: pd.DataFrame,
    phone_imu_df: pd.DataFrame | None = None,
    hub_imu_df: pd.DataFrame | None = None,
    odo_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build an explicit cross-stream synchronization index map anchored on LiDAR frames."""
    if lidar_df is None or len(lidar_df) == 0:
        return pd.DataFrame()

    ts_col = "device_timestamp_ns" if "device_timestamp_ns" in lidar_df.columns else "mcu_timestamp_ns"
    l_ts = lidar_df[ts_col].to_numpy(dtype=np.int64)
    n = len(l_ts)

    out: dict[str, np.ndarray] = {
        "lidar_idx": np.arange(n, dtype=np.int64),
        "device_timestamp_ns": l_ts,
    }
    if "mcu_timestamp_ns" in lidar_df.columns:
        out["mcu_timestamp_ns"] = lidar_df["mcu_timestamp_ns"].to_numpy(dtype=np.int64)
    if "matched_frame" in lidar_df.columns:
        mf_arr = lidar_df["matched_frame"].fillna(-1).to_numpy(dtype=np.int64)
        out["matched_frame"] = mf_arr
        out["rgb_frame_idx"] = mf_arr
    else:
        out["rgb_frame_idx"] = np.full(n, -1, dtype=np.int64)
    if "match_delta_nanos" in lidar_df.columns:
        dt_rgb = np.round(lidar_df["match_delta_nanos"].fillna(0).to_numpy(dtype=np.float64) / 1e6, 3)
        out["rgb_dt_ms"] = dt_rgb
        out["delta_t_ms"] = dt_rgb
    else:
        out["delta_t_ms"] = np.zeros(n, dtype=np.float64)

    def _nearest_index_and_dt(target_ts: np.ndarray, ref_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if ref_ts.size == 0:
            return np.full(target_ts.size, -1, dtype=np.int64), np.full(target_ts.size, np.nan, dtype=np.float64)
        idx_r = np.searchsorted(ref_ts, target_ts, side="left")
        idx_r = np.clip(idx_r, 0, ref_ts.size - 1)
        idx_l = np.maximum(0, idx_r - 1)
        dt_r = np.abs(ref_ts[idx_r] - target_ts)
        dt_l = np.abs(ref_ts[idx_l] - target_ts)
        choose_l = dt_l <= dt_r
        best_idx = np.where(choose_l, idx_l, idx_r).astype(np.int64)
        best_dt_ms = (target_ts - ref_ts[best_idx]).astype(np.float64) / 1e6
        return best_idx, best_dt_ms

    if phone_imu_df is not None and len(phone_imu_df) > 0 and "device_timestamp_ns" in phone_imu_df.columns:
        p_ts = phone_imu_df["device_timestamp_ns"].to_numpy(dtype=np.int64)
        p_idx, p_dt = _nearest_index_and_dt(l_ts, p_ts)
        out["phone_imu_idx"] = p_idx
        out["phone_imu_dt_ms"] = np.round(p_dt, 3)

    if hub_imu_df is not None and len(hub_imu_df) > 0 and "device_timestamp_ns" in hub_imu_df.columns:
        h_ts = hub_imu_df["device_timestamp_ns"].to_numpy(dtype=np.int64)
        h_idx, h_dt = _nearest_index_and_dt(l_ts, h_ts)
        out["hub_imu_idx"] = h_idx
        out["iot_imu_idx"] = h_idx
        out["hub_imu_dt_ms"] = np.round(h_dt, 3)

    if odo_df is not None and len(odo_df) > 0 and "device_timestamp_ns" in odo_df.columns:
        o_ts = odo_df["device_timestamp_ns"].to_numpy(dtype=np.int64)
        o_idx, o_dt = _nearest_index_and_dt(l_ts, o_ts)
        out["odo_idx"] = o_idx
        out["odo_dt_ms"] = np.round(o_dt, 3)

    return pd.DataFrame(out)



