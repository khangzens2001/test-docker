from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import Polygon, LineString


SLICE_Z_MIN_M = 0.8
SLICE_Z_MAX_M = 1.8
SLICE_MIN_POINTS = 1000
OCCUPANCY_RESOLUTION_M = 0.01
OCCUPANCY_MAX_PX = 4000
BBOX_FILL_RATIO_THRESHOLD = 0.82
MIN_L_SHAPE_FILL_RATIO = 0.60
MIN_EDGE_SUPPORT = 0.42
MIN_SINGLE_EDGE_SUPPORT = 0.18
MAX_OCC_OUTSIDE_RATIO = 0.10
NOTCH_OPEN_PX = 5
MIN_NOTCH_RATIO = 0.20
MIN_L_SHAPE_NOTCH_SIDE_M = 0.65
MIN_NOTCH_EDGE_SUPPORT = 0.45
MIN_L_SHAPE_SCORE = 0.04
MIN_CONCAVE_AREA_RATIO = 0.03
AXIS_CLOSURE_M = 0.001
DOORWAY_BRIDGE_M = 0.85
DOORWAY_CHOKE_M = 0.78
DOORWAY_CHOKE_KEEP_RATIO = 0.20
CHOKE_MAX_DISCARD_RATIO = 0.25
WALL_KEEP_DILATE_M = 0.15
MIN_CHOKE_BBOX_REDUCTION_M = 0.20
MAX_DOOR_TAIL_SPAN_M = 1.20
MIN_DOOR_TAIL_LEN_M = 0.50
BODY_SPAN_M = 1.50
TAIL_FLUSH_M = 0.25
BUILTIN_MIN_DEPTH_M = 0.35
BUILTIN_MAX_DEPTH_M = 0.90
BUILTIN_MIN_LENGTH_M = 0.80
BUILTIN_MIN_FRONT_M = 0.80
BUILTIN_FRONT_TOL_M = 0.14
BUILTIN_OUTER_MARGIN_M = 0.20
BUILTIN_HIGH_Z_M = 1.55
BUILTIN_HIGH_Z_MIN_POINTS = 40
VERTEX_DECIMALS = 3
MAX_NGON_VERTICES = 16
MIN_NGON_VERTICES = 8
MIN_NGON_EDGE_M = 0.40
ORTHO_EDGE_ANGLE_DEG = 1.5
NGON_CAVITY_CLOSE_M = 0.05
HEADING_CLASS_DEG = (0.0, 45.0, 90.0, 135.0)
HEADING_SNAP_DEG = 7.5
MIN_CHAMFER_M = 0.25
MIN_FREE_OBLIQUE_M = 0.50
OPEN_CORRIDOR_MIN_WIDTH_M = 0.90
OPEN_CORRIDOR_MIN_LENGTH_M = 1.50
ERGONOMIC_REF_HEIGHT_M = 2.40


def _ergonomic_height_scale(height_m: float | None) -> float:
    """Homogeneous architectural scale factor H / 2.40 m (returns 1.0 when height is omitted)."""
    if height_m is None or not np.isfinite(height_m) or float(height_m) <= 0.0:
        return 1.0
    return max(float(height_m) / ERGONOMIC_REF_HEIGHT_M, 1e-4)


def slice_wall_band(points: np.ndarray, height_m: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return np.zeros((0, 3), dtype=float)
    h_ref = max(1e-4, float(height_m))
    z_hi = (19.0 / 21.0) * h_ref
    min_pts = max(50, min(SLICE_MIN_POINTS, int(0.05 * len(pts))))

    def _has_valid_span(b: np.ndarray) -> bool:
        if len(b) < min_pts:
            return False
        sz = float(b[:, 2].max() - b[:, 2].min())
        if sz < 0.10 * h_ref:
            return False
        span_x = float(b[:, 0].max() - b[:, 0].min())
        span_y = float(b[:, 1].max() - b[:, 1].min())
        max_xy = max(span_x, span_y)
        min_xy = min(span_x, span_y)
        return max_xy > 1e-4 and min_xy >= 0.15 * max_xy

    valid_bands = []
    for z_lo_frac in (0.15 / 2.10, 0.30 / 2.10, 0.80 / 2.10):
        z_lo = z_lo_frac * h_ref
        band = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
        if _has_valid_span(band):
            span_x = float(band[:, 0].max() - band[:, 0].min())
            span_y = float(band[:, 1].max() - band[:, 1].min())
            valid_bands.append((span_x * span_y, len(band), band))
    if valid_bands:
        valid_bands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return valid_bands[0][2]

    for z_lo_frac in (0.15 / 2.10, 0.30 / 2.10, 0.80 / 2.10):
        z_lo = z_lo_frac * h_ref
        band = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
        if len(band) >= min_pts:
            return band

    return np.zeros((0, 3), dtype=float)


def keep_largest_occupancy_component(
    points_xyz: np.ndarray,
    trajectory: np.ndarray | None = None,
    *,
    height_m: float | None = None,
) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        return np.zeros((0, 3), dtype=float)
    s_h = _ergonomic_height_scale(height_m)
    p2d = pts[:, :2]
    x_min, y_min = p2d.min(axis=0)
    x_max, y_max = p2d.max(axis=0)
    resolution = OCCUPANCY_RESOLUTION_M * s_h
    width = int(np.ceil((x_max - x_min) / resolution)) + 2
    height = int(np.ceil((y_max - y_min) / resolution)) + 2
    if width > OCCUPANCY_MAX_PX or height > OCCUPANCY_MAX_PX:
        scale = max(width / OCCUPANCY_MAX_PX, height / OCCUPANCY_MAX_PX)
        resolution = resolution * scale
        width = int(np.ceil((x_max - x_min) / resolution)) + 2
        height = int(np.ceil((y_max - y_min) / resolution)) + 2
    counts = np.zeros((height, width), dtype=np.int32)
    ix = np.clip(np.round((p2d[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
    iy = np.clip(np.round((p2d[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
    np.add.at(counts, (iy, ix), 1)
    grid = (counts > 0).astype(np.uint8)
    nz_counts = counts[counts > 0]
    if len(nz_counts) > 0:
        dense_thr = max(4, int(np.percentile(nz_counts, 50.0)))
        if np.any(counts >= dense_thr):
            dense_core = (counts >= dense_thr).astype(np.uint8)
            grid = np.maximum(
                grid,
                cv2.dilate(dense_core, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))),
            )
    opened = cv2.morphologyEx(
        grid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    used_close_fallback = False
    if np.sum(opened) < 0.25 * np.sum(grid):
        opened = cv2.morphologyEx(
            grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        )
        used_close_fallback = True
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    if nlab <= 1:
        return np.zeros((0, 3), dtype=float)
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = float(np.max(areas))
    if (
        not used_close_fallback
        and np.sum(opened) < 0.48 * np.sum(grid)
        and max_area < 0.18 * float(np.sum(opened))
    ):
        opened = cv2.morphologyEx(
            grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        )
        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
        if nlab <= 1:
            return np.zeros((0, 3), dtype=float)
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = float(np.max(areas))
    valid_labels = [i + 1 for i, a in enumerate(areas) if a >= 0.15 * max_area or a >= 200]
    if trajectory is not None:
        t_arr = np.asarray(trajectory, dtype=float)
        if t_arr.ndim == 2 and len(t_arr) > 0 and t_arr.shape[1] >= 2:
            t_valid = t_arr[np.all(np.isfinite(t_arr[:, :2]), axis=1)]
            if len(t_valid) > 0:
                t_ix = np.clip(((t_valid[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
                t_iy = np.clip(((t_valid[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
                t_mask = np.zeros((height, width), dtype=np.uint8)
                t_mask[t_iy, t_ix] = 1
                t_dil = cv2.dilate(t_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)))
                for i, a in enumerate(areas):
                    lab = i + 1
                    if lab not in valid_labels and a >= 50:
                        if np.any((labels == lab) & (t_dil > 0)):
                            valid_labels.append(lab)
    keep = np.isin(labels[iy, ix], valid_labels)
    return pts[keep]


def robust_profile_bounds(
    profile: np.ndarray,
    full_size: int,
) -> tuple[int, int, bool]:
    """Calculate robust 1D profile bounding limits using moving average convolution.

    Args:
        profile: 1D projection density profile array.
        full_size: Total dimension span (e.g. grid width or height).

    Returns:
        (min_bound, max_bound, bounds_detected_boolean).
    """
    if profile is None or len(profile) == 0 or full_size <= 0:
        return 0, max(0, full_size - 1), False

    if not np.all(np.isfinite(profile)):
        return 0, max(0, full_size - 1), False

    if full_size < 16 or np.max(profile) <= 0:
        return 0, max(0, full_size - 1), False

    window = max(5, int(round(full_size * 0.04)))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float32) / window
    smooth = np.convolve(profile.astype(np.float32), kernel, mode="same")
    if smooth.max() <= 0:
        return 0, full_size - 1, False

    threshold = max(8.0, float(smooth.max()) * 0.38)
    strong = np.flatnonzero(smooth >= threshold)
    if len(strong) == 0:
        return 0, full_size - 1, False

    lo = int(strong[0])
    hi = int(strong[-1])
    if (hi - lo + 1) < full_size * 0.55:
        return 0, full_size - 1, False

    for i in range(hi + 1, full_size):
        if smooth[i] >= 8.0 or profile[i] >= 8.0:
            hi = i

    for i in range(lo - 1, -1, -1):
        if smooth[i] >= 8.0 or profile[i] >= 8.0:
            lo = i

    margin = max(3, int(round(full_size * 0.025)))
    return max(0, lo - margin), min(full_size - 1, hi + margin), True


def clean_occupancy_projection_profile(
    points_xyz: np.ndarray,
    resolution_m: float = 0.01,
    trajectory: np.ndarray | None = None,
    *,
    height_m: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Filter 2D/3D point cloud via accumulative density thresholding and 1D profile trimming.

    Layer 1: Accumulative 2D grid rasterization and percentile density thresholding
             to discard isolated flight noise and sparse dust points.
    Layer 2: 1D moving average profile trimming on column and row projection profiles
             to eliminate LiDAR scatter bleeding through glass windows, balconies, or openings.
    Layer 3: Morphological connected component extraction preserving authentic room boundaries.

    Args:
        points_xyz: (N, 3) or (N, >=2) point cloud array.
        resolution_m: Grid cell resolution in meters (default 0.01 = 10mm).

    Returns:
        filtered_points_xyz: Cleaned point cloud array.
        metrics_dict: Filtering diagnostic metrics containing raw_count, clean_points,
                      trimmed_count, density_threshold, bounds_x, bounds_y, did_profile_trim.
    """
    if points_xyz is None or not isinstance(points_xyz, np.ndarray) or points_xyz.size == 0:
        return points_xyz, {
            "applied": False,
            "raw_count": 0,
            "clean_points": 0,
            "trimmed_count": 0,
            "density_threshold": 0,
            "bounds_x": (0, 0),
            "bounds_y": (0, 0),
            "did_profile_trim": False,
        }

    if points_xyz.ndim != 2 or points_xyz.shape[1] < 2 or len(points_xyz) < 4:
        raw_cnt = len(points_xyz) if hasattr(points_xyz, "__len__") else 0
        return points_xyz, {
            "applied": False,
            "raw_count": raw_cnt,
            "clean_points": raw_cnt,
            "trimmed_count": 0,
            "density_threshold": 0,
            "bounds_x": (0, 0),
            "bounds_y": (0, 0),
            "did_profile_trim": False,
        }

    if not np.all(np.isfinite(points_xyz)):
        raw_cnt = len(points_xyz)
        return points_xyz, {
            "applied": False,
            "raw_count": raw_cnt,
            "clean_points": raw_cnt,
            "trimmed_count": 0,
            "density_threshold": 0,
            "bounds_x": (0, 0),
            "bounds_y": (0, 0),
            "did_profile_trim": False,
        }

    base_res = float(resolution_m) if resolution_m is not None else 0.01
    if base_res <= 0 or not np.isfinite(base_res):
        raw_cnt = len(points_xyz)
        return points_xyz, {
            "applied": False,
            "raw_count": raw_cnt,
            "clean_points": raw_cnt,
            "trimmed_count": 0,
            "density_threshold": 0,
            "bounds_x": (0, 0),
            "bounds_y": (0, 0),
            "did_profile_trim": False,
        }
    s_h = _ergonomic_height_scale(height_m)
    resolution = base_res * s_h

    raw_count = int(len(points_xyz))
    pts = points_xyz
    p2d = pts[:, :2].astype(float)
    min_x, max_x = float(p2d[:, 0].min()), float(p2d[:, 0].max())
    min_y, max_y = float(p2d[:, 1].min()), float(p2d[:, 1].max())
    span_x = max_x - min_x
    span_y = max_y - min_y
    if not (np.isfinite(span_x) and np.isfinite(span_y)) or span_x <= 0.0 or span_y <= 0.0:
        return points_xyz, {
            "applied": False,
            "raw_count": raw_count,
            "clean_points": raw_count,
            "trimmed_count": raw_count,
            "density_threshold": 0,
            "bounds_x": (0, 0),
            "bounds_y": (0, 0),
            "did_profile_trim": False,
        }

    max_span = max(span_x, span_y)
    if max_span <= 500.0 * s_h and max_span / max(resolution, 1e-6) > float(OCCUPANCY_MAX_PX - 2):
        resolution = max_span / float(OCCUPANCY_MAX_PX - 2)
    width = int(np.ceil(span_x / resolution)) + 2
    height = int(np.ceil(span_y / resolution)) + 2

    if width <= 0 or height <= 0 or width > 10000 or height > 10000:
        return points_xyz, {
            "applied": False,
            "raw_count": raw_count,
            "clean_points": raw_count,
            "trimmed_count": raw_count,
            "density_threshold": 0,
            "bounds_x": (0, max(0, width - 1)),
            "bounds_y": (0, max(0, height - 1)),
            "did_profile_trim": False,
        }

    width = max(width, 2)
    height = max(height, 2)

    # Accumulative 2D grid
    grid = np.zeros((height, width), dtype=np.int32)
    idx_x = np.clip(((p2d[:, 0] - min_x) / resolution).astype(int), 0, width - 1)
    idx_y = np.clip(((p2d[:, 1] - min_y) / resolution).astype(int), 0, height - 1)
    np.add.at(grid, (idx_y, idx_x), 1)

    nonzero = grid[grid > 0]
    if len(nonzero) == 0:
        return pts, {
            "applied": False,
            "raw_count": raw_count,
            "clean_points": raw_count,
            "density_threshold": 0,
            "trimmed_count": 0,
            "bounds_x": (0, width - 1),
            "bounds_y": (0, height - 1),
            "did_profile_trim": False,
        }

    # Layer 1: Percentile density thresholding with solid-angle trajectory distance normalization
    density_threshold = max(1, int(np.floor(np.percentile(nonzero, 25))))
    occupied = (grid > density_threshold).astype(np.uint8)
    if trajectory is not None and density_threshold >= 1:
        t_arr_d = np.asarray(trajectory, dtype=float)
        if t_arr_d.ndim == 2 and len(t_arr_d) > 0 and t_arr_d.shape[1] >= 2:
            t_val_d = t_arr_d[np.all(np.isfinite(t_arr_d[:, :2]), axis=1), :2]
            if len(t_val_d) > 0:
                step_t = max(1, len(t_val_d) // 64)
                t_sub = t_val_d[::step_t]
                nz_y, nz_x = np.nonzero(grid > 0)
                cx = min_x + (nz_x.astype(float) + 0.5) * resolution
                cy = min_y + (nz_y.astype(float) + 0.5) * resolution
                d_sq = np.min(
                    (cx[:, None] - t_sub[None, :, 0]) ** 2 + (cy[:, None] - t_sub[None, :, 1]) ** 2,
                    axis=1,
                )
                span_ref_sq = max((0.20 * max(span_x, span_y)) ** 2, 1e-6)
                d_ref_sq = max(float(np.median(d_sq)), span_ref_sq)
                dist_gain = np.clip(d_sq / d_ref_sq, 1.0, 4.0)
                eff_counts = grid[nz_y, nz_x].astype(float) * dist_gain
                local_sum = cv2.boxFilter(
                    grid.astype(np.float32), ddepth=-1, ksize=(3, 3), normalize=False
                )
                far_valid = (eff_counts > float(density_threshold)) & (
                    (grid[nz_y, nz_x] >= 2)
                    | (local_sum[nz_y, nz_x] >= max(3.0, float(density_threshold)))
                )
                occupied[nz_y[far_valid], nz_x[far_valid]] = 1
    # Fail-safe: if density threshold cuts too many cells (e.g. uniform corridor or sparse scan), fall back to grid > 0
    if np.count_nonzero(occupied) < max(1, int(0.20 * np.count_nonzero(grid > 0))):
        occupied = (grid > 0).astype(np.uint8)
        density_threshold = 0

    # Layer 2: 1D convolution profile trimming on column profile Px and row profile Py
    col_profile = occupied.sum(axis=0)
    row_profile = occupied.sum(axis=1)
    x0, x1, trimmed_x = robust_profile_bounds(col_profile, width)
    y0, y1, trimmed_y = robust_profile_bounds(row_profile, height)

    if trajectory is not None:
        t_arr = np.asarray(trajectory, dtype=float)
        if t_arr.ndim == 2 and len(t_arr) > 0 and t_arr.shape[1] >= 2:
            t_valid = t_arr[np.all(np.isfinite(t_arr[:, :2]), axis=1)]
            if len(t_valid) > 0:
                pad_t = max(5.0 * resolution, 0.14 * max(min(span_x, span_y), 1e-6))
                t_x0 = float(np.min(t_valid[:, 0])) - pad_t
                t_x1 = float(np.max(t_valid[:, 0])) + pad_t
                t_y0 = float(np.min(t_valid[:, 1])) - pad_t
                t_y1 = float(np.max(t_valid[:, 1])) + pad_t

                ix_t0 = max(0, int(np.floor((t_x0 - min_x) / resolution)))
                ix_t1 = min(width - 1, int(np.ceil((t_x1 - min_x) / resolution)))
                iy_t0 = max(0, int(np.floor((t_y0 - min_y) / resolution)))
                iy_t1 = min(height - 1, int(np.ceil((t_y1 - min_y) / resolution)))

                x0 = min(x0, ix_t0)
                x1 = max(x1, ix_t1)
                y0 = min(y0, iy_t0)
                y1 = max(y1, iy_t1)

    did_profile_trim = bool(
        (trimmed_x and (x0 > 0 or x1 < width - 1))
        or (trimmed_y and (y0 > 0 or y1 < height - 1))
    )

    profile_keep = (idx_x >= x0) & (idx_x <= x1) & (idx_y >= y0) & (idx_y <= y1)

    occupied_trimmed = occupied.copy()
    occupied_trimmed[:, :x0] = 0
    occupied_trimmed[:, x1 + 1:] = 0
    occupied_trimmed[:y0, :] = 0
    occupied_trimmed[y1 + 1:, :] = 0

    # Layer 3: Morphological connected components (CLOSE + connected components + footprint)
    close_kernel = np.ones((5, 5), np.uint8)
    connected = cv2.morphologyEx(occupied_trimmed, cv2.MORPH_CLOSE, close_kernel)
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(connected, 8)
    if nlab > 1 and density_threshold > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = float(np.max(areas))
        valid_labels = [i + 1 for i, a in enumerate(areas) if a >= 0.10 * max_area or a >= 50]
        if trajectory is not None:
            t_arr = np.asarray(trajectory, dtype=float)
            if t_arr.ndim == 2 and len(t_arr) > 0 and t_arr.shape[1] >= 2:
                t_valid = t_arr[np.all(np.isfinite(t_arr[:, :2]), axis=1)]
                if len(t_valid) > 0:
                    t_ix = np.clip(((t_valid[:, 0] - min_x) / resolution).astype(int), 0, width - 1)
                    t_iy = np.clip(((t_valid[:, 1] - min_y) / resolution).astype(int), 0, height - 1)
                    t_labels = labels[t_iy, t_ix]
                    for tl in np.unique(t_labels):
                        if tl > 0 and tl not in valid_labels:
                            valid_labels.append(int(tl))
        component_mask = np.isin(labels, valid_labels).astype(np.uint8)
        footprint = cv2.dilate(component_mask, np.ones((3, 3), np.uint8))
        keep_points = (footprint[idx_y, idx_x] > 0) & profile_keep
    else:
        keep_points = profile_keep

    if not np.any(keep_points):
        keep_points = profile_keep if np.any(profile_keep) else np.ones(raw_count, dtype=bool)

    filtered = pts[keep_points]
    trimmed_count = int(raw_count - len(filtered))

    metrics = {
        "applied": True,
        "raw_count": raw_count,
        "clean_points": int(len(filtered)),
        "trimmed_count": trimmed_count,
        "density_threshold": int(density_threshold),
        "bounds_x": (int(x0), int(x1)),
        "bounds_y": (int(y0), int(y1)),
        "did_profile_trim": did_profile_trim,
    }
    return filtered, metrics


def rotate_points_2d(
    p2d: np.ndarray,
    angle_deg: float,
    center: np.ndarray | None = None,
) -> np.ndarray:
    """Rotate 2D points around center by angle in degrees.

    Args:
        p2d: (N, 2) or (N, >=2) float ndarray.
        angle_deg: Rotation angle in degrees (counter-clockwise).
        center: Optional (2,) center of rotation. If None, uses mean(p2d[:, :2]).

    Returns:
        Rotated copy of points with same shape.
    """
    pts = np.asarray(p2d, dtype=float)
    if len(pts) == 0 or abs(angle_deg) < 1e-9:
        return pts.copy()
    p_xy = pts[:, :2]
    if center is None:
        center = np.mean(p_xy, axis=0)
    else:
        center = np.asarray(center, dtype=float)[:2]
    theta = math.radians(float(angle_deg))
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s], [s, c]], dtype=float)
    rotated_xy = (p_xy - center) @ R.T + center
    out = pts.copy()
    out[:, :2] = rotated_xy
    return out


def _lexsort_xy(pts_2d: np.ndarray) -> np.ndarray:
    """Return canonical lexicographical sort indices by (x, y), using fast single-key argsort when x is unique."""
    x = pts_2d[:, 0]
    if len(x) >= 1024:
        s_sub = np.sort(x[:: max(1, len(x) // 256)])
        if np.any(s_sub[:-1] == s_sub[1:]):
            return np.lexsort((pts_2d[:, 1], x))
    order = np.argsort(x)
    sx = x[order]
    if np.any(sx[:-1] == sx[1:]):
        return np.lexsort((pts_2d[:, 1], x))
    return order


def estimate_manhattan_angle_bbox_sharpness(
    p2d: np.ndarray,
    bin_size_m: float | None = 0.04,
    max_points: int = 7000,
    _pre_sorted_order: np.ndarray | None = None,
) -> dict:
    """Estimate optimal Manhattan alignment angle maximizing BBox compactness and projection sharpness.

    Objective Function:
        Score(theta) = -ln(max(BBox_Area(theta), 1e-9)) + 0.12 * Sharpness(theta)

    Search Grid:
        - Coarse search: theta in [-45.0°, +45.0°] with 1.0° step (91 angles)
        - Fine search: theta in [theta* - 1.5°, theta* + 1.5°] with 0.1° step (31 angles)
        - Deadband snap: if |theta*| < 0.15°, snap to 0.0°

    Args:
        p2d: (N, 2) or (N, >=2) array of 2D coordinates in meters.
        bin_size_m: Histogram bin size in meters for projection sharpness (default 0.04m).
        max_points: Maximum number of points used for grid evaluation (default 7000).

    Returns:
        dict conforming to M1 Manhattan Alignment contract.
    """
    if p2d is None:
        return {
            "best_angle_deg": 0.0,
            "best_score": 0.0,
            "bbox_area": 0.0,
            "sharpness": 0.0,
            "span_x": 0.0,
            "span_y": 0.0,
            "applied": False,
            "angle_deg": 0.0,
            "score_before": 0.0,
            "score_after": 0.0,
            "bbox_area_before": 0.0,
            "bbox_area_after": 0.0,
            "bbox_area_improvement": 0.0,
            "sharpness_before": 0.0,
            "sharpness_after": 0.0,
            "center_xy": [0.0, 0.0],
            "reason": "none_input",
        }

    try:
        pts = np.asarray(p2d, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 100 or pts.shape[1] < 2:
            return {
                "best_angle_deg": 0.0,
                "best_score": 0.0,
                "bbox_area": 0.0,
                "sharpness": 0.0,
                "span_x": 0.0,
                "span_y": 0.0,
                "applied": False,
                "angle_deg": 0.0,
                "score_before": 0.0,
                "score_after": 0.0,
                "bbox_area_before": 0.0,
                "bbox_area_after": 0.0,
                "bbox_area_improvement": 0.0,
                "sharpness_before": 0.0,
                "sharpness_after": 0.0,
                "center_xy": [0.0, 0.0],
                "reason": "too_few_points" if (pts.ndim == 2 and pts.shape[0] < 100) else "invalid_shape",
            }
        if not np.all(np.isfinite(pts)):
            return {
                "best_angle_deg": 0.0,
                "best_score": 0.0,
                "bbox_area": 0.0,
                "sharpness": 0.0,
                "span_x": 0.0,
                "span_y": 0.0,
                "applied": False,
                "angle_deg": 0.0,
                "score_before": 0.0,
                "score_after": 0.0,
                "bbox_area_before": 0.0,
                "bbox_area_after": 0.0,
                "bbox_area_improvement": 0.0,
                "sharpness_before": 0.0,
                "sharpness_after": 0.0,
                "center_xy": [0.0, 0.0],
                "reason": "non_finite_points",
            }
    except Exception:
        return {
            "best_angle_deg": 0.0,
            "best_score": 0.0,
            "bbox_area": 0.0,
            "sharpness": 0.0,
            "span_x": 0.0,
            "span_y": 0.0,
            "applied": False,
            "angle_deg": 0.0,
            "score_before": 0.0,
            "score_after": 0.0,
            "bbox_area_before": 0.0,
            "bbox_area_after": 0.0,
            "bbox_area_improvement": 0.0,
            "sharpness_before": 0.0,
            "sharpness_after": 0.0,
            "center_xy": [0.0, 0.0],
            "reason": "non_finite_points",
        }

    points = pts[:, :2]

    # Subsampling optimization: if N > max_points, sample deterministically after canonical sort
    n_raw = len(points)
    n_pts = n_raw
    if n_pts > max_points:
        order_sub = (
            _pre_sorted_order
            if (_pre_sorted_order is not None and len(_pre_sorted_order) == n_pts)
            else _lexsort_xy(points)
        )
        rng_sub = np.random.default_rng(42)
        sub_idx = np.sort(rng_sub.choice(n_pts, size=int(max_points), replace=False))
        points = points[order_sub[sub_idx]]
        n_pts = len(points)

    # Degenerate points guard (all points concentrated within 1mm)
    ptp = np.ptp(points, axis=0)
    if ptp[0] < 1e-3 and ptp[1] < 1e-3:
        return {
            "best_angle_deg": 0.0,
            "best_score": 0.0,
            "bbox_area": 0.0,
            "sharpness": 0.0,
            "span_x": float(ptp[0]),
            "span_y": float(ptp[1]),
            "applied": False,
            "angle_deg": 0.0,
            "score_before": 0.0,
            "score_after": 0.0,
            "bbox_area_before": 0.0,
            "bbox_area_after": 0.0,
            "bbox_area_improvement": 0.0,
            "sharpness_before": 0.0,
            "sharpness_after": 0.0,
            "center_xy": [float(np.mean(points[:, 0])), float(np.mean(points[:, 1]))],
            "reason": "degenerate_points",
        }

    center = np.mean(points, axis=0)
    pts_c = points - center  # (N, 2)
    work_dtype = np.float32 if max(float(ptp[0]), float(ptp[1])) < 1e4 else np.float64
    x0 = np.ascontiguousarray(pts_c[:, 0], dtype=work_dtype)[None, :]
    y0 = np.ascontiguousarray(pts_c[:, 1], dtype=work_dtype)[None, :]
    if bin_size_m is None or abs(float(bin_size_m) - 0.04) < 1e-9:
        inv_n = 1.0 / max(float(n_pts), 1.0)
        xr = x0.ravel()
        yr = y0.ravel()
        cov_a = float(np.dot(xr, xr)) * inv_n
        cov_c = float(np.dot(yr, yr)) * inv_n
        cov_b = float(np.dot(xr, yr)) * inv_n
        tr = cov_a + cov_c
        disc = math.sqrt(max(0.0, (cov_a - cov_c) ** 2 + 4.0 * cov_b * cov_b))
        eig1 = 0.5 * (tr + disc)
        eig0 = max(0.0, 0.5 * (tr - disc))
        if eig1 > 1e-12 and eig0 > 1e-3 * eig1:
            sigma_harm = math.sqrt(2.0 * eig0 * eig1 / (eig0 + eig1))
            char_span = 2.85 * sigma_harm
        else:
            char_span = 2.0 * math.sqrt(max(0.0, tr))
        if bin_size_m is None:
            bin_size = max(0.01 * char_span, 1e-6)
        else:
            bin_size = max(0.01 * char_span, 1e-6)
    else:
        bin_size = max(float(bin_size_m), 1e-4)
    inv_bin = work_dtype(1.0 / bin_size)

    def _eval_angles_batch(angles_deg: np.ndarray, xa: np.ndarray, ya: np.ndarray):
        n_p = xa.shape[1]
        inv_n2 = 1.0 / (float(n_p) * float(n_p))
        k1 = int(round(0.01 * (n_p - 1)))
        k99 = int(round(0.99 * (n_p - 1)))
        rads = np.radians(angles_deg).astype(work_dtype)
        cos_a = np.cos(rads)[:, None]
        sin_a = np.sin(rads)[:, None]
        k_angles = len(angles_deg)

        # Batch rotation using contiguous (K, N) rows: (K, 1) * (1, N) -> (K, N)
        xs_batch = cos_a * xa
        xs_batch -= sin_a * ya
        ys_batch = sin_a * xa
        ys_batch += cos_a * ya

        # In-place 2-key partition along contiguous axis=1 for 1%/99% percentiles
        xs_pos = xs_batch - xs_batch.min(axis=1, keepdims=True)
        ys_pos = ys_batch - ys_batch.min(axis=1, keepdims=True)
        xs_batch.partition((k1, k99), axis=1)
        ys_batch.partition((k1, k99), axis=1)
        lo_x = xs_batch[:, k1].astype(float)
        hi_x = xs_batch[:, k99].astype(float)
        lo_y = ys_batch[:, k1].astype(float)
        hi_y = ys_batch[:, k99].astype(float)
        spans_x = np.maximum(hi_x - lo_x, 1e-6)
        spans_y = np.maximum(hi_y - lo_y, 1e-6)
        areas = spans_x * spans_y

        idx_x_all = (xs_pos * inv_bin).astype(np.int32)
        idx_y_all = (ys_pos * inv_bin).astype(np.int32)

        scores = np.empty(k_angles, dtype=float)
        sharpnesses = np.empty(k_angles, dtype=float)
        for i in range(k_angles):
            cx = np.bincount(idx_x_all[i])
            cy = np.bincount(idx_y_all[i])
            sx = float(np.dot(cx, cx)) * inv_n2
            sy = float(np.dot(cy, cy)) * inv_n2
            sharp = sx + sy
            sharpnesses[i] = sharp
            scores[i] = -math.log(max(areas[i], 1e-9)) + 0.12 * sharp

        return scores, areas, sharpnesses, spans_x, spans_y

    # Stage 1: Coarse search [-45°, +45°] with 1.0° step (91 angles)
    coarse_angles = np.arange(-45.0, 45.0001, 1.0)
    if n_pts > 4000:
        x0_c = np.ascontiguousarray(x0[:, ::2])
        y0_c = np.ascontiguousarray(y0[:, ::2])
    else:
        x0_c, y0_c = x0, y0
    coarse_scores, _, coarse_sharp, _, _ = _eval_angles_batch(coarse_angles, x0_c, y0_c)
    best_coarse_idx = int(np.argmax(coarse_scores))
    theta_coarse = float(coarse_angles[best_coarse_idx])

    # Stage 2: Fine search [theta_coarse - 1.5°, theta_coarse + 1.5°] with 0.1° step (31 angles) + 0.0° baseline
    fine_angles = np.arange(theta_coarse - 1.5, theta_coarse + 1.5001, 0.1)
    fine_with_zero = np.append(fine_angles, 0.0)
    f_scores, f_areas, f_sharp, f_sx, f_sy = _eval_angles_batch(fine_with_zero, x0, y0)

    base_score = float(f_scores[-1])
    base_area = float(f_areas[-1])
    base_sharpness = float(f_sharp[-1])
    span_x_0 = float(f_sx[-1])
    span_y_0 = float(f_sy[-1])

    fine_scores = f_scores[:-1]
    fine_areas = f_areas[:-1]
    fine_sharp = f_sharp[:-1]
    fine_sx = f_sx[:-1]
    fine_sy = f_sy[:-1]
    best_fine_idx = int(np.argmax(fine_scores))
    best_angle = float(fine_angles[best_fine_idx])

    # Deadband snap: if |best_angle| < 0.15°, snap to 0.0°
    if abs(best_angle) < 0.15:
        best_angle = 0.0
        final_score = base_score
        final_area = base_area
        final_sharp = base_sharpness
        final_span_x = span_x_0
        final_span_y = span_y_0
    else:
        if best_angle > 45.0:
            best_angle -= 90.0
        elif best_angle < -45.0:
            best_angle += 90.0
        best_angle = round(best_angle, 4)
        final_score = float(fine_scores[best_fine_idx])
        final_area = float(fine_areas[best_fine_idx])
        final_sharp = float(fine_sharp[best_fine_idx])
        final_span_x = float(fine_sx[best_fine_idx])
        final_span_y = float(fine_sy[best_fine_idx])

        # Sharpness Gate: if large rotation (|best_angle| >= 10.0°) degrades projection sharpness
        # compared to 0.0° unrotated baseline, the score is dominated by a diagonal bounding box
        # shrinkage artifact rather than true wall alignment. Reject and revert to 0.0°.
        if (abs(best_angle) >= 10.0 and final_sharp < base_sharpness) or (
            final_area > base_area and final_sharp <= base_sharpness
        ):
            best_angle = 0.0
            final_score = base_score
            final_area = base_area
            final_sharp = base_sharpness
            final_span_x = span_x_0
            final_span_y = span_y_0

    improvement = (base_area - final_area) / base_area if base_area > 0 else 0.0

    return {
        "best_angle_deg": float(best_angle),
        "best_score": float(final_score),
        "bbox_area": float(final_area),
        "sharpness": float(final_sharp),
        "span_x": float(final_span_x),
        "span_y": float(final_span_y),
        "applied": bool(abs(best_angle) > 0.0),
        "angle_deg": float(best_angle),
        "score_before": float(base_score),
        "score_after": float(final_score),
        "bbox_area_before": float(base_area),
        "bbox_area_after": float(final_area),
        "bbox_area_improvement": float(improvement),
        "sharpness_before": float(base_sharpness),
        "sharpness_after": float(final_sharp),
        "center_xy": [float(center[0]), float(center[1])],
    }


def apply_hough_yaw(points_xyz: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Dual-Stage Manhattan alignment combining global search with residual Hough refinement.

    Stage 1: Global objective grid search via estimate_manhattan_angle_bbox_sharpness
             finds coarse-to-subdegree optimal angle theta_global.
    Stage 2: HoughLinesP detects fine residual Delta_theta on pre-rotated points within
             tight window |Delta_theta| <= 1.5 deg.
             If Hough detects < 4 lines, |Delta_theta| > 1.5 deg, or Hough fails,
             it safely falls back 100% to Delta_theta = 0.0 (preserving theta_global).

    Returns:
        (rotated_points_xyz, total_yaw_deg, line_count)
    """
    if points_xyz is None:
        return points_xyz, 0.0, 0
    try:
        pts = np.asarray(points_xyz, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 100:
            return pts, 0.0, 0
        if not np.all(np.isfinite(pts)):
            return points_xyz, 0.0, 0
    except (TypeError, ValueError):
        return points_xyz, 0.0, 0

    p2d = pts[:, :2]
    order_p2d = _lexsort_xy(p2d) if len(p2d) > 7000 else None

    # --- Stage 1: Global Objective Alignment ---
    stage1 = estimate_manhattan_angle_bbox_sharpness(
        p2d, max_points=7000, _pre_sorted_order=order_p2d
    )
    theta_global = float(stage1.get("best_angle_deg", stage1.get("angle_deg", 0.0)))

    # Subsample canonically BEFORE Stage 1 rotation so we only rotate <=10k points for Stage 2 grid
    if len(p2d) <= 10000:
        p2d_sub = p2d
    else:
        p2d_sub = p2d[order_p2d[:: max(1, len(p2d) // 10000)]]

    if abs(theta_global) >= 1e-6:
        th1 = np.radians(theta_global)
        c1, s1 = np.cos(th1), np.sin(th1)
        R1 = np.array([[c1, -s1], [s1, c1]], dtype=float)
        p2d_grid = p2d_sub @ R1.T
    else:
        p2d_grid = p2d_sub

    # --- Stage 2: Residual Hough Refinement ---
    delta_theta = 0.0
    line_count = 0

    if not np.all(np.isfinite(p2d_grid)):
        if abs(theta_global) >= 1e-6:
            out_stage1 = pts.copy()
            out_stage1[:, :2] = p2d @ R1.T
            return out_stage1, float(theta_global), 0
        return pts, float(theta_global), 0
    x_min, y_min = p2d_grid.min(axis=0)
    x_max, y_max = p2d_grid.max(axis=0)
    resolution = OCCUPANCY_RESOLUTION_M
    span_x = (x_max - x_min) / resolution
    span_y = (y_max - y_min) / resolution

    if not (np.isfinite(span_x) and np.isfinite(span_y)):
        if abs(theta_global) >= 1e-6:
            out_stage1 = pts.copy()
            out_stage1[:, :2] = p2d @ R1.T
            return out_stage1, float(theta_global), 0
        return pts, float(theta_global), 0

    max_span_m = max(float(x_max - x_min), float(y_max - y_min))
    if max_span_m > 0.0 and max(span_x, span_y) > float(OCCUPANCY_MAX_PX - 2):
        resolution = max_span_m / float(OCCUPANCY_MAX_PX - 2)
        span_x = (x_max - x_min) / resolution
        span_y = (y_max - y_min) / resolution

    width = int(np.ceil(span_x)) + 2
    height = int(np.ceil(span_y)) + 2

    if not (0 < width <= 10000 and 0 < height <= 10000):
        if abs(theta_global) >= 1e-6:
            out_stage1 = pts.copy()
            out_stage1[:, :2] = p2d @ R1.T
            return out_stage1, float(theta_global), 0
        return pts, float(theta_global), 0

    if 32 <= width <= OCCUPANCY_MAX_PX and 32 <= height <= OCCUPANCY_MAX_PX:
        grid = np.zeros((height, width), dtype=np.uint8)
        ix = np.clip(np.round((p2d_grid[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
        iy = np.clip(np.round((p2d_grid[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
        grid[iy, ix] = 255
        grid_closed = cv2.morphologyEx(
            grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )
        min_line = max(25, int(min(width, height) * 0.15))
        lines = cv2.HoughLinesP(grid_closed, 1, np.pi / 180, 25, minLineLength=min_line, maxLineGap=8)

        if lines is not None:
            residuals, weights = [], []
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                length = float(np.hypot(x2 - x1, y2 - y1))
                if length < min_line:
                    continue
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                residual = ((angle + 45.0) % 90.0) - 45.0
                if abs(abs(residual) - 45.0) < 1.5:
                    # Ignore 45-degree diagonal lines
                    continue
                if abs(residual) > 20.0:
                    # Ignore non-orthogonal lines
                    continue
                residuals.append(residual)
                weights.append(length ** 2)

            line_count = len(residuals)
            if line_count >= 4:
                residuals_arr = np.asarray(residuals, dtype=float)
                weights_arr = np.asarray(weights, dtype=float)
                bins = np.linspace(-45.0, 45.0, 91)
                hist, bin_edges = np.histogram(residuals_arr, bins=bins, weights=weights_arr)
                mode_idx = int(np.argmax(hist))
                bin_lo = bin_edges[mode_idx]
                bin_hi = bin_edges[mode_idx + 1]
                in_bin = (residuals_arr >= bin_lo - 1.5) & (residuals_arr <= bin_hi + 1.5)
                if np.any(in_bin):
                    best_residual = float(
                        np.sum(residuals_arr[in_bin] * weights_arr[in_bin]) / np.sum(weights_arr[in_bin])
                    )
                else:
                    best_residual = float(0.5 * (bin_lo + bin_hi))

                hough_corr = -best_residual
                # Narrow window constraint: |Delta_theta| <= 1.5 deg
                # Discretization deadband: < 0.15 deg snaps to 0.0
                if abs(hough_corr) <= 1.5 and abs(hough_corr) >= 0.15:
                    delta_theta = hough_corr

    # --- Total Angle Composition & Transformation ---
    theta_total = theta_global + delta_theta
    if abs(theta_total) < 0.15:
        theta_total = 0.0

    if abs(theta_total) < 1e-6:
        return pts, 0.0, int(line_count)

    out = pts.copy()
    theta_rad = np.radians(theta_total)
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    R_total = np.array([[c, -s], [s, c]], dtype=float)
    out[:, :2] = p2d @ R_total.T
    return out, float(theta_total), int(line_count)


def _raster_u8(
    p2d: np.ndarray, *, scale_adaptive: bool = False, resolution_scale: float = 1.0
) -> tuple[np.ndarray, float, float, float, int, int]:
    x_min, y_min = p2d.min(axis=0)
    x_max, y_max = p2d.max(axis=0)
    if scale_adaptive:
        diag = max(float(np.hypot(x_max - x_min, y_max - y_min)), 1e-4)
        resolution = max(diag / 220.0, 1e-5)
    else:
        resolution = OCCUPANCY_RESOLUTION_M * max(float(resolution_scale), 1e-4)
    width = int(np.ceil((x_max - x_min) / resolution)) + 2
    height = int(np.ceil((y_max - y_min) / resolution)) + 2
    if width > OCCUPANCY_MAX_PX or height > OCCUPANCY_MAX_PX:
        scale = max(width / OCCUPANCY_MAX_PX, height / OCCUPANCY_MAX_PX)
        resolution = resolution * scale
        width = int(np.ceil((x_max - x_min) / resolution)) + 2
        height = int(np.ceil((y_max - y_min) / resolution)) + 2
    grid = np.zeros((height, width), dtype=np.uint8)
    ix = np.clip(np.round((p2d[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
    iy = np.clip(np.round((p2d[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
    grid[iy, ix] = 255
    return grid, float(x_min), float(y_min), float(resolution), width, height


def _odd_px(meters: float, resolution: float, minimum: int = 3) -> int:
    k = int(round(float(meters) / float(resolution)))
    if k % 2 == 0:
        k += 1
    return max(minimum, k)


def choke_doorway_tails(
    points_xyz: np.ndarray,
    trajectory: np.ndarray | None = None,
    neck: dict | None = None,
    *,
    height_m: float | None = None,
) -> tuple[np.ndarray, dict]:
    s_h = _ergonomic_height_scale(height_m)
    s_h2 = s_h * s_h
    pts = np.asarray(points_xyz, dtype=float)
    empty_info = {
        "doorway_choke_applied": False,
        "pre_choke_bbox_m": [0.0, 0.0],
        "post_choke_bbox_m": [0.0, 0.0],
        "kernel_px": 0,
        "bridge_px": 0,
        "cavity_area_m2": 0.0,
        "discarded_cavity_ratio": 0.0,
        "choke_guard_reason": None,
    }
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) == 0:
        return np.zeros((0, 3), dtype=float), empty_info
    occupied, x_min, y_min, resolution, width, height = _raster_u8(pts[:, :2], resolution_scale=s_h)
    support = (occupied > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(support)
    if len(xs) == 0:
        return pts, empty_info
    pre = [float((xs.max() - xs.min()) * resolution), float((ys.max() - ys.min()) * resolution)]
    bridge_px = _odd_px(DOORWAY_BRIDGE_M * s_h, resolution, 11)
    if max(pre) >= 2.5 * s_h:
        test_k = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_px, bridge_px))
        test_closed = cv2.morphologyEx(np.pad(support, bridge_px + 2, mode="constant"), cv2.MORPH_CLOSE, test_k)
        cnts, _ = cv2.findContours(test_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or (max([cv2.contourArea(c) for c in cnts]) * (resolution ** 2) < 1.0 * s_h2):
            bridge_px = _odd_px(1.10 * s_h, resolution, 11)
    choke_m = min(DOORWAY_CHOKE_M * s_h, max(0.40 * s_h, min(pre) * 0.70))
    kernel_px = max(11, _odd_px(choke_m, resolution, 11))
    info = {
        "doorway_choke_applied": False,
        "pre_choke_bbox_m": pre,
        "post_choke_bbox_m": pre,
        "kernel_px": int(kernel_px),
        "bridge_px": int(bridge_px),
        "cavity_area_m2": 0.0,
        "discarded_cavity_ratio": 0.0,
        "choke_guard_reason": None,
    }
    pad = max(bridge_px, kernel_px) + 2
    padded_support = np.pad(support, pad, mode="constant", constant_values=0)
    bridge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_px, bridge_px))
    closed = cv2.morphologyEx(padded_support, cv2.MORPH_CLOSE, bridge_k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pts, info

    best_cnt = max(contours, key=cv2.contourArea)
    cavity = np.zeros_like(closed)
    cv2.drawContours(cavity, [best_cnt], -1, 255, thickness=cv2.FILLED)

    cavity_unpadded = cavity[pad:-pad, pad:-pad]
    cav_cells = int(np.count_nonzero(cavity_unpadded))
    info["cavity_area_m2"] = float(cav_cells * resolution * resolution)
    x, y, w, h = cv2.boundingRect(best_cnt)
    best_cnt_span = max(w, h) * resolution
    pre_span = max(pre)

    opened = cv2.morphologyEx(
        cavity, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    )
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats((opened > 0).astype(np.uint8), 8)
    cav_area = float(np.count_nonzero(cavity))

    dilate_radius_px = max(1, int(round((WALL_KEEP_DILATE_M * s_h) / resolution)))
    dilate_px = 2 * dilate_radius_px + 1
    mask_cav = None
    if neck is not None and neck.get("cut_coord") is not None and neck.get("axis") is not None and neck.get("neck_kind") in ("door", "open_corridor"):
        axis = int(neck["axis"])
        cut_coord = float(neck["cut_coord"])
        tail_dir = neck.get("tail_dir", "prefix")

        frac_in_tail = 0.0
        all_cams_one_side = True
        if trajectory is not None:
            traj_arr_c = np.asarray(trajectory, dtype=float)
            if traj_arr_c.ndim == 2 and len(traj_arr_c) > 0 and traj_arr_c.shape[1] >= 2:
                coords_c = traj_arr_c[:, axis]
                valid_coords = coords_c[np.isfinite(coords_c)]
                if len(valid_coords) > 0:
                    if tail_dir == "prefix":
                        n_tail = int(np.count_nonzero(valid_coords < cut_coord))
                        t_turn = float(np.min(valid_coords))
                    else:
                        n_tail = int(np.count_nonzero(valid_coords > cut_coord))
                        t_turn = float(np.max(valid_coords))
                    frac_in_tail = float(n_tail) / float(len(valid_coords))
                    if n_tail > 0:
                        all_cams_one_side = False
                    is_shallow_turn = (
                        abs(t_turn - cut_coord) <= 0.40 * s_h
                        and (n_tail <= 20 or frac_in_tail < 0.15)
                    )
                    if is_shallow_turn:
                        if tail_dir == "prefix" and cut_coord > t_turn:
                            cut_coord = t_turn
                        elif tail_dir == "suffix" and cut_coord < t_turn:
                            cut_coord = t_turn

        cut_px = int(round((cut_coord - (x_min if axis == 0 else y_min)) / resolution))

        # Topological check: Specular void (mirror) vs doorway choke
        # If all camera poses lie on one side of cut (looking at mirror, not crossing through)
        # and both adjacent orthogonal walls extend past the cut plane -> mark specular_void
        is_specular_void = False
        if all_cams_one_side and 0 < cut_px < (width if axis == 0 else height):
            slice_body = cavity_unpadded[:, :cut_px] if (axis == 0 and tail_dir == "suffix") else (
                cavity_unpadded[:, cut_px:] if (axis == 0 and tail_dir == "prefix") else (
                    cavity_unpadded[:cut_px, :] if (axis == 1 and tail_dir == "suffix") else cavity_unpadded[cut_px:, :]
                )
            )
            slice_tail = cavity_unpadded[:, cut_px:] if (axis == 0 and tail_dir == "suffix") else (
                cavity_unpadded[:, :cut_px] if (axis == 0 and tail_dir == "prefix") else (
                    cavity_unpadded[cut_px:, :] if (axis == 1 and tail_dir == "suffix") else cavity_unpadded[:cut_px, :]
                )
            )
            if np.count_nonzero(slice_body) > 0 and np.count_nonzero(slice_tail) > 0:
                axis_proj = 0 if axis == 0 else 1
                hits_body = np.flatnonzero(np.any(slice_body, axis=axis_proj))
                hits_tail = np.flatnonzero(np.any(slice_tail, axis=axis_proj))
                if len(hits_body) and len(hits_tail):
                    span_body_lo, span_body_hi = hits_body.min(), hits_body.max()
                    span_tail_lo, span_tail_hi = hits_tail.min(), hits_tail.max()
                    if (
                        abs(span_body_lo - span_tail_lo) * resolution <= 0.20 * s_h
                        and abs(span_body_hi - span_tail_hi) * resolution <= 0.20 * s_h
                    ):
                        is_specular_void = True

        if is_specular_void:
            info["doorway_choke_applied"] = False
            info["specular_void"] = True
            info["choke_guard_reason"] = "specular_void"
            return pts, info

        mask_cav_unpadded = cavity_unpadded.copy()
        if axis == 0:
            if tail_dir == "prefix":
                mask_cav_unpadded[:, :max(0, cut_px)] = 0
            else:
                mask_cav_unpadded[:, min(width, cut_px):] = 0
        else:
            if tail_dir == "prefix":
                mask_cav_unpadded[:max(0, cut_px), :] = 0
            else:
                mask_cav_unpadded[min(height, cut_px):, :] = 0

        mask_cav = np.pad(mask_cav_unpadded, pad, mode="constant", constant_values=0)
    elif len(contours) > 1 and (pre_span - best_cnt_span) >= MIN_CHOKE_BBOX_REDUCTION_M * s_h:
        mask_cav = cavity
    elif nlab > 1:
        best_i = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        if stats[best_i, cv2.CC_STAT_AREA] >= DOORWAY_CHOKE_KEEP_RATIO * max(cav_area, 1.0):
            mask_cav = (labels == best_i).astype(np.uint8) * 255

    if mask_cav is not None:
        cavity_unpadded = cavity[pad:-pad, pad:-pad]
        mask_cav_unpadded = mask_cav[pad:-pad, pad:-pad]
        closed_unpadded = closed[pad:-pad, pad:-pad]
        total_cells = max(int(np.count_nonzero(closed_unpadded)), int(np.count_nonzero(cavity_unpadded)), 1)
        kept_cells = int(np.count_nonzero(mask_cav_unpadded))
        cavity_area_m2 = info["cavity_area_m2"]
        discarded_cavity_ratio = 1.0 - (kept_cells / total_cells)
        info["discarded_cavity_ratio"] = float(discarded_cavity_ratio)
        # Check if discarded region forms a narrow aperture leakage tail
        tail_cells = (cavity_unpadded > 0) & (mask_cav_unpadded == 0)
        is_narrow_tail = False
        if np.count_nonzero(tail_cells) > 0:
            ys_t, xs_t = np.nonzero(tail_cells)
            t_span_x = (xs_t.max() - xs_t.min() + 1) * resolution
            t_span_y = (ys_t.max() - ys_t.min() + 1) * resolution
            t_len = max(t_span_x, t_span_y)
            t_wid = min(t_span_x, t_span_y)
            if t_len / max(t_wid, 0.05 * s_h) > 1.2:
                is_narrow_tail = True

        w_neck_val = float(neck.get("neck_width_m", 0.0)) if neck else 0.0
        area_a_neck = float(neck.get("area_a_m2", 0.0)) if neck else 0.0
        mean_cavity_thickness_m = cavity_area_m2 / max(max(pre), 1e-3 * s_h)
        has_bounded_cavity = (
            mean_cavity_thickness_m < 2.0 * DOORWAY_CHOKE_M * s_h
            or (neck is not None and 0.0 < area_a_neck < 2.0 * max(pre) * DOORWAY_CHOKE_M * s_h)
        )
        is_narrow_aperture = (w_neck_val > 0.0 and w_neck_val <= 2.0 * BUILTIN_MIN_LENGTH_M * s_h) or is_narrow_tail

        max_discard = (
            0.35 if (has_bounded_cavity and trajectory is not None)
            else (0.40 if (is_narrow_tail and trajectory is not None) else CHOKE_MAX_DISCARD_RATIO)
        )
        if mean_cavity_thickness_m < 2.0 * DOORWAY_CHOKE_M * s_h and discarded_cavity_ratio > max_discard:
            info["doorway_choke_applied"] = False
            info["choke_guard_reason"] = "small_room_discard_cap"
            pts_clip, info_clip = _clip_doorway_profile_tails(
                pts, support, x_min, y_min, resolution, width, height, dict(info), trajectory=trajectory, height_m=height_m
            )
            if info_clip.get("doorway_choke_applied"):
                info_clip["choke_guard_reason"] = None
                return pts_clip, info_clip
            return pts, info
        mask_d = cv2.dilate(
            mask_cav, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        )
        mask = mask_d[pad:-pad, pad:-pad]
        ix = np.clip(np.round((pts[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
        iy = np.clip(np.round((pts[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
        keep = mask[iy, ix] > 0
        out = pts[keep]
        if len(out):
            post = [
                float(out[:, 0].max() - out[:, 0].min()),
                float(out[:, 1].max() - out[:, 1].min()),
            ]
            if has_bounded_cavity and (
                min(post) < BUILTIN_MIN_LENGTH_M * s_h
                or (min(pre) > 1.10 * s_h and post[0] * post[1] < 2.0 * BUILTIN_MIN_LENGTH_M * s_h2)
            ):
                info["doorway_choke_applied"] = False
                info["choke_guard_reason"] = "small_room_post_bbox_too_small"
                pts_clip, info_clip = _clip_doorway_profile_tails(
                    pts, support, x_min, y_min, resolution, width, height, dict(info), trajectory=trajectory, height_m=height_m
                )
                if info_clip.get("doorway_choke_applied"):
                    info_clip["choke_guard_reason"] = None
                    return pts_clip, info_clip
                return pts, info
            reduction = max(pre[0] - post[0], pre[1] - post[1])
            min_red = MIN_CHOKE_BBOX_REDUCTION_M * s_h
            if reduction >= min_red:
                if trajectory is not None:
                    traj_arr = np.asarray(trajectory, dtype=float)
                    if traj_arr.ndim == 2 and len(traj_arr) > 0 and traj_arr.shape[1] >= 2:
                        t_x0, t_x1 = float(np.min(traj_arr[:, 0])), float(np.max(traj_arr[:, 0]))
                        t_y0, t_y1 = float(np.min(traj_arr[:, 1])), float(np.max(traj_arr[:, 1]))
                        o_x0, o_x1 = float(np.min(out[:, 0])), float(np.max(out[:, 0]))
                        o_y0, o_y1 = float(np.min(out[:, 1])), float(np.max(out[:, 1]))

                        if o_x0 > t_x0 + 0.05 * s_h or o_x1 < t_x1 - 0.05 * s_h or o_y0 > t_y0 + 0.05 * s_h or o_y1 < t_y1 - 0.05 * s_h:
                            allow_tail_clip = False
                            if (is_narrow_aperture or has_bounded_cavity) and len(traj_arr) > 0:
                                t_ix = np.clip(np.round((traj_arr[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
                                t_iy = np.clip(np.round((traj_arr[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
                                if tail_cells.shape == (height, width):
                                    in_tail_mask = tail_cells[t_iy, t_ix] > 0
                                else:
                                    in_tail_mask = (
                                        (traj_arr[:, 0] < o_x0) | (traj_arr[:, 0] > o_x1) |
                                        (traj_arr[:, 1] < o_y0) | (traj_arr[:, 1] > o_y1)
                                    )
                                frac_in_tail = float(np.count_nonzero(in_tail_mask)) / float(len(traj_arr))
                                is_door_neck = (
                                    neck is not None
                                    and neck.get("neck_kind") in ("door", "open_corridor")
                                    and 0.0 < float(neck.get("neck_width_m", 0.0)) <= 2.0 * BUILTIN_MIN_LENGTH_M * s_h
                                )
                                allow_tail_clip = (frac_in_tail < 0.25) or (is_door_neck and frac_in_tail < 0.40)

                            if not allow_tail_clip:
                                info["doorway_choke_applied"] = False
                                info["choke_guard_reason"] = "trajectory_encroachment_guard"
                                return pts, info
                info["doorway_choke_applied"] = True
                info["post_choke_bbox_m"] = post
                return out, info

    return _clip_doorway_profile_tails(
        pts, support, x_min, y_min, resolution, width, height, info, trajectory=trajectory, height_m=height_m
    )


def _clip_doorway_profile_tails(
    pts: np.ndarray,
    support: np.ndarray,
    x_min: float,
    y_min: float,
    resolution: float,
    width: int,
    height: int,
    info: dict,
    trajectory: np.ndarray | None = None,
    *,
    height_m: float | None = None,
) -> tuple[np.ndarray, dict]:
    s_h = _ergonomic_height_scale(height_m)
    s_h2 = s_h * s_h
    binary = support > 0

    def spans_along(axis: int) -> np.ndarray:
        n = width if axis == 0 else height
        spans = np.zeros(n, dtype=float)
        for i in range(n):
            hits = np.flatnonzero(binary[:, i] if axis == 0 else binary[i, :])
            if len(hits):
                spans[i] = (hits.max() - hits.min() + 1) * resolution
        return spans

    def ortho_range(axis: int, start: int, end: int) -> tuple[float, float] | None:
        if end < start:
            return None
        if axis == 0:
            hits = np.flatnonzero(np.any(binary[:, start : end + 1], axis=1))
        else:
            hits = np.flatnonzero(np.any(binary[start : end + 1, :], axis=0))
        if len(hits) == 0:
            return None
        return float(hits.min() * resolution), float(hits.max() * resolution)

    def is_flush_arm(tail_rng: tuple[float, float] | None, body_rng: tuple[float, float] | None) -> bool:
        if tail_rng is None or body_rng is None:
            return True
        tol = TAIL_FLUSH_M * s_h
        return (
            abs(tail_rng[0] - body_rng[0]) <= tol
            or abs(tail_rng[1] - body_rng[1]) <= tol
        )

    def clip_ends(axis: int, spans: np.ndarray) -> tuple[int, int] | None:
        occ = np.flatnonzero(spans > 0.05 * s_h)
        if len(occ) < 10:
            return None
        max_span = float(np.max(spans[occ]))
        effective_body_span = min(BODY_SPAN_M * s_h, max(0.50 * s_h, 0.45 * max_span))
        body = np.flatnonzero(spans >= effective_body_span)
        if len(body) < 5:
            return None
        b0, b1 = int(body[0]), int(body[-1])
        lo, hi = int(occ[0]), int(occ[-1])
        body_rng = ortho_range(axis, b0, b1)
        prefix = spans[lo:b0]
        if len(prefix):
            p_occ = np.flatnonzero(prefix > 0.05 * s_h)
            if len(p_occ):
                plen = (b0 - lo) * resolution
                pspan = float(prefix[p_occ].max())
                tail_rng = ortho_range(axis, lo, b0 - 1)
                if (
                    plen >= MIN_DOOR_TAIL_LEN_M * s_h
                    and pspan <= MAX_DOOR_TAIL_SPAN_M * s_h
                    and not is_flush_arm(tail_rng, body_rng)
                ):
                    lo = b0
        suffix = spans[b1 + 1 : hi + 1]
        if len(suffix):
            s_occ = np.flatnonzero(suffix > 0.05 * s_h)
            if len(s_occ):
                slen = (hi - b1) * resolution
                sspan = float(suffix[s_occ].max())
                tail_rng = ortho_range(axis, b1 + 1, hi)
                if (
                    slen >= MIN_DOOR_TAIL_LEN_M * s_h
                    and sspan <= MAX_DOOR_TAIL_SPAN_M * s_h
                    and not is_flush_arm(tail_rng, body_rng)
                ):
                    hi = b1
        return lo, hi

    x_range = clip_ends(0, spans_along(0))
    y_range = clip_ends(1, spans_along(1))
    if x_range is None or y_range is None:
        return pts, info
    nx_lo, nx_hi = x_range
    ny_lo, ny_hi = y_range
    ix = np.clip(np.round((pts[:, 0] - x_min) / resolution).astype(int), 0, width - 1)
    iy = np.clip(np.round((pts[:, 1] - y_min) / resolution).astype(int), 0, height - 1)
    keep = (ix >= nx_lo) & (ix <= nx_hi) & (iy >= ny_lo) & (iy <= ny_hi)
    out = pts[keep]
    if len(out) == 0:
        return pts, info
    post = [
        float(out[:, 0].max() - out[:, 0].min()),
        float(out[:, 1].max() - out[:, 1].min()),
    ]
    pre = info["pre_choke_bbox_m"]
    reduction = max(pre[0] - post[0], pre[1] - post[1])
    if reduction < MIN_CHOKE_BBOX_REDUCTION_M * s_h:
        return pts, info
    info = dict(info)

    mean_cavity_thickness_m = float(info.get("cavity_area_m2", 0.0)) / max(max(pre), 1e-3 * s_h)
    has_bounded_cavity = (mean_cavity_thickness_m < 2.0 * DOORWAY_CHOKE_M * s_h)
    if has_bounded_cavity and (
        min(post) < BUILTIN_MIN_LENGTH_M * s_h
        or (min(pre) > 1.10 * s_h and post[0] * post[1] < 2.0 * BUILTIN_MIN_LENGTH_M * s_h2)
    ):
        info["doorway_choke_applied"] = False
        info["choke_guard_reason"] = "small_room_post_bbox_too_small"
        return pts, info

    discarded_ratio = 1.0 - (len(out) / max(len(pts), 1))
    info["discarded_cavity_ratio"] = float(discarded_ratio)

    discarded_mask = ~keep
    is_narrow_tail = False
    if np.count_nonzero(discarded_mask) > 0:
        disc_pts = pts[discarded_mask, :2]
        d_span_x = float(np.ptp(disc_pts[:, 0])) if len(disc_pts) else 0.0
        d_span_y = float(np.ptp(disc_pts[:, 1])) if len(disc_pts) else 0.0
        d_len = max(d_span_x, d_span_y)
        d_wid = min(d_span_x, d_span_y)
        if d_len / max(d_wid, 0.05 * s_h) > 1.2:
            is_narrow_tail = True

    max_discard = (
        0.35 if has_bounded_cavity and trajectory is not None
        else (0.40 if is_narrow_tail and trajectory is not None else CHOKE_MAX_DISCARD_RATIO)
    )
    if has_bounded_cavity and discarded_ratio > max_discard:
        info["doorway_choke_applied"] = False
        info["choke_guard_reason"] = "small_room_discard_cap"
        return pts, info
    if trajectory is not None:
        traj_arr = np.asarray(trajectory, dtype=float)
        if traj_arr.ndim == 2 and len(traj_arr) > 0 and traj_arr.shape[1] >= 2:
            t_x0, t_x1 = float(np.min(traj_arr[:, 0])), float(np.max(traj_arr[:, 0]))
            t_y0, t_y1 = float(np.min(traj_arr[:, 1])), float(np.max(traj_arr[:, 1]))
            o_x0, o_x1 = float(np.min(out[:, 0])), float(np.max(out[:, 0]))
            o_y0, o_y1 = float(np.min(out[:, 1])), float(np.max(out[:, 1]))

            if o_x0 > t_x0 + 0.05 * s_h or o_x1 < t_x1 - 0.05 * s_h or o_y0 > t_y0 + 0.05 * s_h or o_y1 < t_y1 - 0.05 * s_h:
                bypass_guard = False
                if (is_narrow_tail or has_bounded_cavity) and len(traj_arr) > 0:
                    in_tail_mask = (
                        (traj_arr[:, 0] < o_x0) | (traj_arr[:, 0] > o_x1) |
                        (traj_arr[:, 1] < o_y0) | (traj_arr[:, 1] > o_y1)
                    )
                    n_in_tail = int(np.count_nonzero(in_tail_mask))
                    frac_in_tail = n_in_tail / float(len(traj_arr))
                    L_in_tail = 0.0
                    if n_in_tail > 1:
                        diffs = np.linalg.norm(np.diff(traj_arr[:, :2], axis=0), axis=1)
                        step_in = in_tail_mask[:-1] & in_tail_mask[1:] & (diffs < 2.0 * s_h)
                        L_in_tail = float(np.sum(diffs[step_in]))
                    t_span_tail = max(float(np.ptp(traj_arr[in_tail_mask, 0])), float(np.ptp(traj_arr[in_tail_mask, 1]))) if n_in_tail > 1 else 0.0
                    dwell_ratio_b = float(frac_in_tail / max(1.0 - frac_in_tail, 0.01))
                    is_true_tail = (frac_in_tail < 0.30 and dwell_ratio_b < 0.25)
                    if has_bounded_cavity and frac_in_tail < 0.40:
                        bypass_guard = True
                    elif is_true_tail:
                        if has_bounded_cavity and frac_in_tail < 0.30:
                            bypass_guard = True
                        elif frac_in_tail < 0.20 and (L_in_tail < 1.50 * s_h or t_span_tail < 0.80 * s_h):
                            bypass_guard = True
                if not bypass_guard:
                    info["doorway_choke_applied"] = False
                    info["choke_guard_reason"] = "trajectory_encroachment_guard"
                    return pts, info
    info["doorway_choke_applied"] = True
    info["post_choke_bbox_m"] = post
    return out, info


def _filled_bbox_ratio(occupied: np.ndarray, close_m: float, resolution: float) -> tuple[float, float, np.ndarray]:
    close_px = _odd_px(close_m, resolution, 5)
    closed = cv2.morphologyEx(
        occupied,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0, 0.0, closed
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros(closed.shape, dtype=np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    x, y, w, h = cv2.boundingRect(contour)
    bbox = max(1, w * h)
    filled_area = float(np.count_nonzero(filled[y : y + h, x : x + w]))
    return float(filled_area / bbox), filled_area, closed


def _complete_cavity_with_first_hit_raycast(
    occupied: np.ndarray,
    closed: np.ndarray,
    filled: np.ndarray,
    x_min: float,
    y_min: float,
    resolution: float,
    close_px: int,
    trajectory: np.ndarray | None,
) -> np.ndarray:
    if trajectory is None:
        return filled
    try:
        traj = np.asarray(trajectory, dtype=float)
    except Exception:
        return filled
    if traj.ndim != 2 or traj.shape[1] < 2 or len(traj) == 0:
        return filled
    t_xy = traj[:, :2]
    t_xy = t_xy[np.all(np.isfinite(t_xy), axis=1)]
    if len(t_xy) == 0:
        return filled

    H, W = closed.shape
    tx_all = np.round((t_xy[:, 0] - x_min) / resolution).astype(np.int32)
    ty_all = np.round((t_xy[:, 1] - y_min) / resolution).astype(np.int32)
    in_bounds = (tx_all >= 0) & (tx_all < W) & (ty_all >= 0) & (ty_all < H)
    tx_in = tx_all[in_bounds]
    ty_in = ty_all[in_bounds]
    if len(tx_in) == 0:
        return filled

    by_arr, bx_arr = np.nonzero(closed > 0)
    if len(bx_arr) == 0:
        return filled

    free_mask = np.zeros_like(closed, dtype=np.uint8)
    if len(tx_in) > 1:
        dx_step = np.abs(tx_in[1:] - tx_in[:-1])
        dy_step = np.abs(ty_in[1:] - ty_in[:-1])
        n_steps_arr = np.maximum(dx_step, dy_step)
        same_step = n_steps_arr == 0
        if np.any(same_step):
            free_mask[ty_in[:-1][same_step], tx_in[:-1][same_step]] = 255
        m1 = n_steps_arr == 1
        if np.any(m1):
            x0_1 = tx_in[:-1][m1]
            y0_1 = ty_in[:-1][m1]
            x1_1 = tx_in[1:][m1]
            y1_1 = ty_in[1:][m1]
            ok1 = (closed[y0_1, x0_1] <= 0) & (closed[y1_1, x1_1] <= 0)
            if np.any(ok1):
                free_mask[y0_1[ok1], x0_1[ok1]] = 255
                free_mask[y1_1[ok1], x1_1[ok1]] = 255
        for k in np.flatnonzero(n_steps_arr > 1):
            x0_p, y0_p = int(tx_in[k]), int(ty_in[k])
            x1_p, y1_p = int(tx_in[k + 1]), int(ty_in[k + 1])
            n_steps = int(n_steps_arr[k])
            xs_s = np.round(np.linspace(x0_p, x1_p, n_steps + 1)).astype(np.int32)
            ys_s = np.round(np.linspace(y0_p, y1_p, n_steps + 1)).astype(np.int32)
            if not np.any(closed[ys_s, xs_s] > 0):
                cv2.line(free_mask, (x0_p, y0_p), (x1_p, y1_p), 255, thickness=1)
        step_keep = np.concatenate(([True], ~same_step))
        tx_wp = tx_in[step_keep]
        ty_wp = ty_in[step_keep]
    else:
        tx_wp, ty_wp = tx_in, ty_in

    waypoints: list[tuple[int, int]] = []
    for x_p, y_p in zip(tx_wp, ty_wp):
        if not waypoints or np.hypot(x_p - waypoints[-1][0], y_p - waypoints[-1][1]) >= 3.0:
            waypoints.append((int(x_p), int(y_p)))
    if (int(tx_in[-1]), int(ty_in[-1])) not in waypoints:
        waypoints.append((int(tx_in[-1]), int(ty_in[-1])))

    wp_arr = np.asarray(waypoints, dtype=np.float64)
    oy_occ, ox_occ = np.nonzero(occupied > 0)
    if len(ox_occ) == 0:
        return filled
    occ_pts = np.column_stack([ox_occ, oy_occ]).astype(np.float64)
    if len(occ_pts) > 2500:
        step = max(1, len(occ_pts) // 2500)
        occ_sample = occ_pts[::step]
    else:
        occ_sample = occ_pts
    d_mat = np.hypot(
        occ_sample[:, None, 0] - wp_arr[None, :, 0],
        occ_sample[:, None, 1] - wp_arr[None, :, 1],
    )
    r_max = max(float(np.percentile(d_mat, 90.0)), 4.0)

    angles_rad = np.deg2rad(np.arange(360, dtype=np.float64) + 0.5)
    cos_tab = np.cos(angles_rad)
    sin_tab = np.sin(angles_rad)
    bx_f = bx_arr.astype(np.float64)
    by_f = by_arr.astype(np.float64)

    for tx, ty in waypoints:
        dx_all = bx_f - float(tx)
        dy_all = by_f - float(ty)
        m_box = (np.abs(dx_all) <= r_max) & (np.abs(dy_all) <= r_max)
        if not np.any(m_box):
            continue
        dx = dx_all[m_box]
        dy = dy_all[m_box]
        r = np.hypot(dx, dy)
        valid = (r > 0.5) & (r <= r_max)
        if not np.any(valid):
            continue
        dx_v = dx[valid]
        dy_v = dy[valid]
        r_v = r[valid]
        ang = np.degrees(np.arctan2(dy_v, dx_v)) % 360.0
        delta_ang = np.maximum(0.6, np.degrees(np.arctan2(1.0, np.maximum(r_v, 1.0))))

        r_first = np.full(360, np.inf, dtype=np.float64)
        for offset in (0.0, -1.0, 1.0):
            b_idx = np.floor((ang + offset * delta_ang) % 360.0).astype(np.int32) % 360
            np.minimum.at(r_first, b_idx, r_v)

        finite = np.isfinite(r_first)
        if np.any(finite) and not np.all(finite):
            first_valid = int(np.argmax(finite))
            idx_rot = (np.arange(360) + first_valid) % 360
            fin_rot = finite[idx_rot]
            k = 0
            while k < 360:
                if fin_rot[k]:
                    k += 1
                    continue
                j = k
                while j < 360 and not fin_rot[j]:
                    j += 1
                gap_len = j - k
                if 1 <= gap_len <= 40:
                    b1 = int(idx_rot[(k - 1) % 360])
                    b2 = int(idx_rot[j % 360])
                    r1 = float(r_first[b1])
                    r2 = float(r_first[b2])
                    if np.isfinite(r1) and np.isfinite(r2):
                        p1x = float(tx) + r1 * cos_tab[b1]
                        p1y = float(ty) + r1 * sin_tab[b1]
                        p2x = float(tx) + r2 * cos_tab[b2]
                        p2y = float(ty) + r2 * sin_tab[b2]
                        chord = float(np.hypot(p2x - p1x, p2y - p1y))
                        if chord <= r_max:
                            tri_pts = np.array(
                                [
                                    [int(round(tx)), int(round(ty))],
                                    [int(round(p1x)), int(round(p1y))],
                                    [int(round(p2x)), int(round(p2y))],
                                ],
                                dtype=np.int32,
                            )
                            x0_t = max(0, int(np.min(tri_pts[:, 0])))
                            x1_t = min(W - 1, int(np.max(tri_pts[:, 0])))
                            y0_t = max(0, int(np.min(tri_pts[:, 1])))
                            y1_t = min(H - 1, int(np.max(tri_pts[:, 1])))
                            has_interior_barrier = False
                            if x1_t > x0_t and y1_t > y0_t:
                                sub_h = y1_t - y0_t + 1
                                sub_w = x1_t - x0_t + 1
                                tri_mask = np.zeros((sub_h, sub_w), dtype=np.uint8)
                                tri_local = tri_pts - np.array([[x0_t, y0_t]], dtype=np.int32)
                                cv2.fillPoly(tri_mask, [tri_local], 255)
                                for vx, vy in tri_local:
                                    cv2.circle(tri_mask, (int(vx), int(vy)), 2, 0, thickness=-1)
                                sub_closed = closed[y0_t : y1_t + 1, x0_t : x1_t + 1]
                                if np.any((sub_closed > 0) & (tri_mask > 0)):
                                    has_interior_barrier = True
                            if not has_interior_barrier:
                                for s_idx in range(gap_len):
                                    alpha = float(s_idx + 1) / float(gap_len + 1)
                                    b_gap = int(idx_rot[k + s_idx])
                                    r_first[b_gap] = (1.0 - alpha) * r1 + alpha * r2
                k = j

        r_eff = np.where(np.isfinite(r_first), np.maximum(0.0, r_first - 1.0), 0.0)
        fan_x = np.clip(np.round(float(tx) + r_eff * cos_tab).astype(np.int32), 0, W - 1)
        fan_y = np.clip(np.round(float(ty) + r_eff * sin_tab).astype(np.int32), 0, H - 1)
        fan_pts = np.column_stack([fan_x, fan_y]).astype(np.int32)
        cv2.fillPoly(free_mask, [fan_pts], 255)

    merged = cv2.morphologyEx(
        np.maximum(closed, free_mask),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)),
    )
    cnts_m, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_m:
        filled_ray = np.zeros_like(filled)
        cv2.drawContours(
            filled_ray, [max(cnts_m, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED
        )
        if int(cv2.countNonZero(filled_ray)) > int(cv2.countNonZero(filled)):
            return filled_ray
    return filled


def filled_cavity_mask(
    points_xy: np.ndarray, trajectory: np.ndarray | None = None, *, height_m: float | None = None
) -> tuple[np.ndarray, float, float, float]:
    s_h = _ergonomic_height_scale(height_m)
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return np.zeros((1, 1), dtype=np.uint8), 0.0, 0.0, OCCUPANCY_RESOLUTION_M * s_h
    occupied, x_min, y_min, resolution, width, height = _raster_u8(pts[:, :2], resolution_scale=s_h)
    close_px = _odd_px(min(NGON_CAVITY_CLOSE_M * s_h, (MIN_NGON_EDGE_M * s_h) / 2.0), resolution, 5)
    closed = cv2.morphologyEx(
        occupied,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(closed.shape, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    if trajectory is not None:
        iy, ix = np.nonzero(occupied > 0)
        if len(ix) > 0:
            raw_bbox_px = max(1, (int(ix.max() - ix.min()) + 1) * (int(iy.max() - iy.min()) + 1))
            if int(cv2.countNonZero(filled)) < int(0.45 * raw_bbox_px):
                filled = _complete_cavity_with_first_hit_raycast(
                    occupied, closed, filled, float(x_min), float(y_min), float(resolution), close_px, trajectory
                )
    return filled, float(x_min), float(y_min), float(resolution)


def _is_partition_endcap_edge(
    verts: np.ndarray,
    i: int,
    min_edge_m: float = MIN_NGON_EDGE_M,
    resolution: float = 0.025,
) -> bool:
    v = np.asarray(verts, dtype=float)
    if v.ndim != 2 or v.shape[1] < 2 or len(v) < MIN_NGON_VERTICES:
        return False
    n = len(v)
    i = int(i) % n
    prev_idx = (i - 1) % n
    next_idx = (i + 1) % n
    d_prev = v[i, :2] - v[prev_idx, :2]
    d_i = v[next_idx, :2] - v[i, :2]
    d_next = v[(next_idx + 1) % n, :2] - v[next_idx, :2]
    L_prev = float(np.hypot(d_prev[0], d_prev[1]))
    L_i = float(np.hypot(d_i[0], d_i[1]))
    L_next = float(np.hypot(d_next[0], d_next[1]))
    if L_prev < float(min_edge_m) - 1e-4 or L_next < float(min_edge_m) - 1e-4 or L_i <= 1e-9:
        return False
    if not (
        3.0 * float(resolution) - 1e-4
        <= L_i
        < min(float(min_edge_m), 0.5 * min(L_prev, L_next))
    ):
        return False
    u_prev = d_prev / L_prev
    u_i = d_i / L_i
    u_next = d_next / L_next
    if float(np.dot(u_prev, u_next)) > -0.95:
        return False
    signed_area = 0.5 * float(
        np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    )
    if abs(signed_area) <= 1e-9:
        return False
    area_sign = 1.0 if signed_area > 0.0 else -1.0
    cross_prev = float(u_prev[0] * u_i[1] - u_prev[1] * u_i[0]) * area_sign
    cross_next = float(u_i[0] * u_next[1] - u_i[1] * u_next[0]) * area_sign
    return bool(cross_prev < -1e-6 and cross_next < -1e-6)


def rectilinearize_contour(
    filled: np.ndarray,
    x_min: float,
    y_min: float,
    resolution: float,
    min_edge_m: float = MIN_NGON_EDGE_M,
    *,
    scale_h: float = 1.0,
) -> np.ndarray | None:
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    eps_px = min(2.0, max(1.0, (0.025 * max(float(scale_h), 1e-4)) / max(float(resolution), 1e-4)))
    approx = cv2.approxPolyDP(cnt, eps_px, closed=True).reshape(-1, 2)
    if len(approx) < 4:
        return None
    pts = [
        [x_min + float(p[0]) * resolution, y_min + float(p[1]) * resolution]
        for p in approx
    ]
    lines: list[list] = []
    n_pts = len(pts)
    for i in range(n_pts):
        p0 = pts[i]
        p1 = pts[(i + 1) % n_pts]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            continue
        if abs(dx) >= abs(dy):
            lines.append(["H", float((p0[1] + p1[1]) / 2.0)])
        else:
            lines.append(["V", float((p0[0] + p1[0]) / 2.0)])

    def _merge_collinear(cur_lines: list[list]) -> list[list]:
        changed = True
        while changed and len(cur_lines) > 2:
            changed = False
            n = len(cur_lines)
            for i in range(n):
                next_i = (i + 1) % n
                if cur_lines[i][0] == cur_lines[next_i][0]:
                    cur_lines[i][1] = (cur_lines[i][1] + cur_lines[next_i][1]) / 2.0
                    cur_lines.pop(next_i)
                    changed = True
                    break
        return cur_lines

    _collapse_collinear_runs = _merge_collinear

    def _compute_vertices(cur_lines: list[list]) -> np.ndarray:
        n = len(cur_lines)
        verts = []
        for i in range(n):
            l_prev = cur_lines[(i - 1) % n]
            l_cur = cur_lines[i]
            if l_prev[0] == "H" and l_cur[0] == "V":
                verts.append([l_cur[1], l_prev[1]])
            elif l_prev[0] == "V" and l_cur[0] == "H":
                verts.append([l_prev[1], l_cur[1]])
            else:
                verts.append([0.0, 0.0])
        return np.asarray(verts, dtype=float)

    lines = _collapse_collinear_runs(lines)
    if len(lines) < 4 or len(lines) % 2 != 0:
        return None

    while len(lines) > 4:
        verts = _compute_vertices(lines)
        n = len(lines)
        diffs = [verts[(i + 1) % n] - verts[i] for i in range(n)]
        lengths = [float(np.hypot(d[0], d[1])) for d in diffs]
        u_vecs = [
            d / lengths[i] if lengths[i] > 1e-9 else np.zeros(2, dtype=float)
            for i, d in enumerate(diffs)
        ]
        stair_short = [
            i
            for i, L in enumerate(lengths)
            if L < min_edge_m
            and float(np.dot(u_vecs[(i - 1) % n], u_vecs[(i + 1) % n])) > 0.95
        ]
        if stair_short:
            i = min(stair_short, key=lambda k: lengths[k])
        else:
            short = [
                i
                for i, L in enumerate(lengths)
                if L < min_edge_m
                and not _is_partition_endcap_edge(
                    verts, i, min_edge_m=min_edge_m, resolution=resolution
                )
            ]
            if not short:
                break
            i = min(short, key=lambda k: lengths[k])
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n
        chosen_coord = lines[prev_idx][1] if lengths[prev_idx] >= lengths[next_idx] else lines[next_idx][1]
        lines[prev_idx][1] = chosen_coord
        for idx in sorted([i, next_idx], reverse=True):
            lines.pop(idx)
        lines = _collapse_collinear_runs(lines)
        if len(lines) < 4 or len(lines) % 2 != 0:
            return None

    lines = _collapse_collinear_runs(lines)
    if len(lines) < 4 or len(lines) % 2 != 0:
        return None

    verts = _compute_vertices(lines)
    verts = close_orthogonal_polygon(verts)
    if len(verts) < 4 or len(verts) % 2 != 0:
        return None

    n = len(verts)
    for i in range(n):
        d = verts[(i + 1) % n] - verts[i]
        if min(abs(d[0]), abs(d[1])) >= 1e-4:
            return None
        if float(np.hypot(d[0], d[1])) < min_edge_m - 1e-4 and not _is_partition_endcap_edge(
            verts, i, min_edge_m=min_edge_m, resolution=resolution
        ):
            return None

    poly = Polygon(verts)
    if not poly.is_valid or poly.geom_type != "Polygon" or poly.area <= 0.0:
        return None

    return verts



def filled_bbox_fill_ratio(
    points_xy: np.ndarray, *, height_m: float | None = None
) -> float:
    s_h = _ergonomic_height_scale(height_m)
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) < 3:
        return 1.0
    occupied, x_min, y_min, resolution, width, height = _raster_u8(pts[:, :2], resolution_scale=s_h)
    ratio_small, filled_small, _closed_small = _filled_bbox_ratio(occupied, 0.05 * s_h, resolution)
    ratio_door, filled_door, _ = _filled_bbox_ratio(occupied, DOORWAY_BRIDGE_M * s_h, resolution)
    # Door-width close is for hollow wall rings: 5 cm fill stays a thin stroke
    # while door-width fill becomes the room. A solid L already fills at 5 cm.
    if filled_door > 1.0 and filled_small / filled_door < 0.50:
        return ratio_door
    return ratio_small


def close_orthogonal_polygon(xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(pts)
    lengths, axes, signs = [], [], []
    for i in range(n):
        d = pts[(i + 1) % n] - pts[i]
        if abs(d[0]) >= abs(d[1]):
            axes.append("x")
            signs.append(1.0 if d[0] >= 0 else -1.0)
            lengths.append(abs(float(d[0])))
        else:
            axes.append("y")
            signs.append(1.0 if d[1] >= 0 else -1.0)
            lengths.append(abs(float(d[1])))
    for axis in ("x", "y"):
        idx = [i for i, a in enumerate(axes) if a == axis]
        delta = sum(signs[i] * lengths[i] for i in idx)
        if abs(delta) <= AXIS_CLOSURE_M:
            continue
        j = max(idx, key=lambda i: lengths[i])
        lengths[j] = lengths[j] - delta / signs[j]
        if lengths[j] <= AXIS_CLOSURE_M:
            return pts
    out = [pts[0].copy()]
    for i in range(n - 1):
        cur = out[-1]
        if axes[i] == "x":
            out.append(np.array([cur[0] + signs[i] * lengths[i], cur[1]]))
        else:
            out.append(np.array([cur[0], cur[1] + signs[i] * lengths[i]]))
    return np.vstack(out)


def classify_heading(heading_deg: float, length_m: float) -> tuple[str, float]:
    """Classify a wall segment heading in degrees.

    Returns:
        ("class", class_deg) if within HEADING_SNAP_DEG of a canonical heading
                             (or if length_m < MIN_FREE_OBLIQUE_M and snaps to nearest).
        ("obl", heading_deg) if free oblique and length_m >= MIN_FREE_OBLIQUE_M.
    """
    h = float(heading_deg) % 180.0
    if h < 0.0:
        h += 180.0
    if h >= 180.0:
        h -= 180.0

    best_c = HEADING_CLASS_DEG[0]
    min_diff = 180.0
    for c in HEADING_CLASS_DEG:
        diff = min(abs(h - c), 180.0 - abs(h - c))
        if diff < min_diff:
            min_diff = diff
            best_c = c

    if min_diff <= HEADING_SNAP_DEG:
        return ("class", float(best_c))
    if length_m >= MIN_FREE_OBLIQUE_M:
        return ("obl", float(h))
    return ("class", float(best_c))


def close_polygon_xy(xy: np.ndarray) -> np.ndarray | None:
    from shapely.geometry import Polygon

    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return None

    diffs = [pts[(i + 1) % n] - pts[i] for i in range(n)]
    lengths = [float(np.hypot(d[0], d[1])) for d in diffs]
    if any(L < AXIS_CLOSURE_M for L in lengths):
        return None

    u_vecs = []
    for i in range(n):
        d = diffs[i]
        deg = float(np.degrees(np.arctan2(d[1], d[0])))
        kind, class_deg = classify_heading(deg, lengths[i])
        if kind == "class":
            k = round(deg / 45.0)
            rad = np.radians(k * 45.0)
            u = np.array([np.cos(rad), np.sin(rad)])
        else:
            u = d / lengths[i]
        u_vecs.append(u)

    u_mat = np.column_stack(u_vecs)  # 2 x n
    E = u_mat @ np.array(lengths)  # 2-vector closure error

    # Solve least-squares length adjustments: u_mat @ delta_L = -E
    AAT = u_mat @ u_mat.T
    det = AAT[0, 0] * AAT[1, 1] - AAT[0, 1] * AAT[1, 0]
    if abs(det) < 1e-9:
        return None

    delta_L = u_mat.T @ np.linalg.solve(AAT, -E)
    new_lengths = np.array(lengths) + delta_L
    if any(L <= AXIS_CLOSURE_M for L in new_lengths):
        return None

    # Reconstruct vertices
    out = [pts[0].copy()]
    for i in range(n - 1):
        out.append(out[-1] + new_lengths[i] * u_vecs[i])
    res = np.vstack(out)

    # Check closure residual
    residual = (res[0] - (res[-1] + new_lengths[-1] * u_vecs[-1]))
    if float(np.hypot(residual[0], residual[1])) > AXIS_CLOSURE_M:
        return None

    try:
        poly = Polygon(res)
        if not poly.is_valid or poly.geom_type != "Polygon" or poly.is_empty:
            return None
    except Exception:
        return None

    return res


def fit_orthogonal_ngon(
    points_xy: np.ndarray,
    trajectory: np.ndarray | None = None,
    min_edge_m: float = MIN_NGON_EDGE_M,
    max_vertices: int = MAX_NGON_VERTICES,
    *,
    height_m: float | None = None,
) -> np.ndarray | None:
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return None
    s_h = _ergonomic_height_scale(height_m)
    eff_min_edge_m = float(min_edge_m) * s_h if height_m is not None else float(min_edge_m)
    filled, x_min, y_min, resolution = filled_cavity_mask(
        pts[:, :2], trajectory=trajectory, height_m=height_m
    )
    xy = rectilinearize_contour(
        filled, x_min, y_min, resolution, min_edge_m=eff_min_edge_m, scale_h=s_h
    )
    if xy is None:
        return None
    n = len(xy)
    if n < MIN_NGON_VERTICES or n > max_vertices or n % 2 != 0:
        return None
    for i in range(n):
        d = xy[(i + 1) % n] - xy[i]
        ang = abs(np.degrees(np.arctan2(d[1], d[0]))) % 90.0
        err = min(ang, 90.0 - ang)
        if err > ORTHO_EDGE_ANGLE_DEG:
            return None
        if float(np.hypot(*d)) < eff_min_edge_m - 1e-4 and not _is_partition_endcap_edge(
            xy, i, min_edge_m=eff_min_edge_m, resolution=resolution
        ):
            return None
    xy = close_orthogonal_polygon(xy)
    try:
        raw_poly = Polygon(xy)
        geom = raw_poly
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty or geom.geom_type != "Polygon":
            return None
        if not raw_poly.is_valid and (abs(geom.area - raw_poly.area) / max(geom.area, 1e-6) > 0.02):
            return None
    except Exception:
        return None
    return np.asarray(xy, dtype=float)


def evaluate_l_shape_occupancy_mdl_bic(
    iou_rect: float,
    iou_l: float,
    rect_support: float,
    l_support: float,
    *,
    notch_support_h: float = 1.0,
    notch_support_v: float = 1.0,
    n_eff: float = 96.0,
    delta_k: int = 2,
) -> dict:
    """Evaluate dimensionless MDL/BIC model selection between 4-parameter rectangle M_4
    and 6-parameter single-corner L-shape M_6 over occupancy and boundary support evidence.

    Complexity penalty is (delta_k / 2) * ln(max(N_eff, 2)) where delta_k = 2.
    In a single-missing-corner model M_6 = M_4 \\ R_notch, if residual unmodeled void
    v_6 = 1 - IoU(M_6) exceeds the void explained by the single notch
    Delta_IoU = IoU(M_6) - IoU(M_4), the excess multi-corner void penalizes L(M_6).
    """
    n_eff_val = max(float(n_eff), 2.0)
    dk = float(max(int(delta_k), 1))
    ln_n = math.log(n_eff_val)
    bic_penalty = 0.5 * dk * ln_n
    bic_term = bic_penalty / n_eff_val

    void_m4 = max(0.0, 1.0 - float(iou_rect))
    void_m6 = max(0.0, 1.0 - float(iou_l))
    explained_void = max(0.0, float(iou_l) - float(iou_rect))
    unmodeled_multi_corner_void = max(0.0, void_m6 - explained_void)

    loss_m4 = void_m4 + 0.10 * max(0.0, 1.0 - float(rect_support))

    min_notch_sup = min(float(notch_support_h), float(notch_support_v))
    step_halluc_penalty = 2.0 * max(0.0, MIN_NOTCH_EDGE_SUPPORT - min_notch_sup)
    unmodeled_void_penalty = 6.0 * unmodeled_multi_corner_void

    loss_m6 = (
        void_m6
        + 0.10 * max(0.0, 1.0 - float(l_support))
        + step_halluc_penalty
        + unmodeled_void_penalty
    )

    j_mdl_m4 = loss_m4 + (2.0 * ln_n) / n_eff_val
    j_mdl_m6 = loss_m6 + ((2.0 + 0.5 * dk) * ln_n) / n_eff_val
    evidence_gain = (float(iou_l) - float(iou_rect)) + 0.10 * (
        float(l_support) - float(rect_support)
    )
    mdl_gain = j_mdl_m4 - j_mdl_m6
    delta_bic = n_eff_val * mdl_gain
    accept_m6 = bool(
        j_mdl_m6 < j_mdl_m4
        and min_notch_sup >= MIN_NOTCH_EDGE_SUPPORT
    )
    return {
        "accept_m6": accept_m6,
        "j_mdl_m4": float(j_mdl_m4),
        "j_mdl_m6": float(j_mdl_m6),
        "mdl_gain": float(mdl_gain),
        "delta_bic": float(delta_bic),
        "bic_penalty": float(bic_penalty),
        "bic_term": float(bic_term),
        "n_eff": float(n_eff_val),
        "evidence_gain": float(evidence_gain),
        "void_m4": float(void_m4),
        "void_m6": float(void_m6),
        "explained_void": float(explained_void),
        "unmodeled_multi_corner_void": float(unmodeled_multi_corner_void),
        "min_notch_support": float(min_notch_sup),
    }


def fit_missing_corner_l_shape(
    points_xy: np.ndarray,
    *,
    return_info: bool = False,
    allow_tilted_notch: bool = False,
    trajectory: np.ndarray | None = None,
    height_m: float | None = None,
) -> np.ndarray | tuple[np.ndarray, float] | None:
    fit_missing_corner_l_shape.last_mdl_info = None
    pts_arr = np.asarray(points_xy, dtype=float)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 2 or len(pts_arr) < 6:
        return None
    p2d = pts_arr[:, :2]
    has_3d = pts_arr.shape[1] >= 3 and float(np.ptp(pts_arr[:, 2])) > 1e-4
    fill = filled_bbox_fill_ratio(p2d, height_m=height_m)
    occupied, x_min, y_min, resolution, width, height = _raster_u8(p2d, scale_adaptive=True)
    support = (occupied > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(support)
    if len(xs) == 0:
        return None
    span_x = (xs.max() - xs.min()) * resolution
    span_y = (ys.max() - ys.min()) * resolution
    if span_x <= 1e-4 or span_y <= 1e-4 or (xs.max() - xs.min()) < 8 or (ys.max() - ys.min()) < 8:
        return None

    L_diag = max(1e-4, float(np.hypot(span_x, span_y)))
    dilated = cv2.dilate(support, np.ones((11, 11), np.uint8))
    close_px = _odd_px(0.018 * L_diag, resolution, 5)
    closed = cv2.morphologyEx(
        occupied,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)),
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cavity = np.zeros_like(occupied)
    if contours:
        cv2.drawContours(cavity, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    raw_bbox_px = max(1, (int(xs.max() - xs.min()) + 1) * (int(ys.max() - ys.min()) + 1))
    if trajectory is not None and int(cv2.countNonZero(cavity)) < int(0.45 * raw_bbox_px):
        cavity = _complete_cavity_with_first_hit_raycast(
            occupied, closed, cavity, float(x_min), float(y_min), float(resolution), close_px, trajectory
        )
    if int(cv2.countNonZero(cavity)) < int(0.45 * raw_bbox_px):
        for bridge_m in (0.28 * min(span_x, span_y), 0.70 * min(span_x, span_y)):
            if int(cv2.countNonZero(cavity)) >= int(0.45 * raw_bbox_px):
                break
            if bridge_m <= 1e-4:
                continue
            door_px = _odd_px(bridge_m, resolution, 5)
            pad = door_px + 2
            closed_pad = np.pad(closed, pad, mode="constant", constant_values=0)
            closed_h = cv2.morphologyEx(
                closed_pad,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (door_px, 3)),
            )[pad:-pad, pad:-pad]
            closed_v = cv2.morphologyEx(
                closed_pad,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, door_px)),
            )[pad:-pad, pad:-pad]
            closed_hv = np.maximum(closed_h, closed_v)
            contours_hv, _ = cv2.findContours(closed_hv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours_hv:
                cavity_hv = np.zeros_like(occupied)
                cv2.drawContours(
                    cavity_hv, [max(contours_hv, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED
                )
                if int(cv2.countNonZero(cavity_hv)) > int(cv2.countNonZero(cavity)):
                    cavity = cavity_hv
    if fill < MIN_L_SHAPE_FILL_RATIO and int(cv2.countNonZero(cavity)) < int(MIN_L_SHAPE_FILL_RATIO * raw_bbox_px):
        return None
    target_mask = np.maximum(cavity, occupied)
    target_count = int(cv2.countNonZero(target_mask))
    _line_cache = {}

    notch_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (NOTCH_OPEN_PX, NOTCH_OPEN_PX))
    support_for_open = support
    support_open = cv2.morphologyEx(support_for_open, cv2.MORPH_OPEN, notch_kernel)
    integral_open = cv2.integral((support_open > 0).astype(np.uint8))
    integral_dilated = cv2.integral((dilated > 0).astype(np.uint8))
    integral_support = cv2.integral((support > 0).astype(np.uint8))

    H, W = dilated.shape

    def poly_iou(mask: np.ndarray, poly: list[tuple[int, int]]) -> float:
        poly_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.asarray(poly, dtype=np.int32)], 255)
        poly_count = int(cv2.countNonZero(poly_mask))
        if poly_count == 0:
            return 0.0
        inter = int(cv2.countNonZero(cv2.bitwise_and(mask, poly_mask)))
        union = target_count + poly_count - inter
        return float(inter / union) if union > 0 else 0.0

    def line_sup(px: int, py: int, qx: int, qy: int) -> float:
        k = (px, py, qx, qy)
        if k in _line_cache:
            return _line_cache[k]
        if py == qy:
            y = 0 if py < 0 else (H - 1 if py >= H else py)
            p_lo = px if px <= qx else qx
            p_hi = qx if px <= qx else px
            x_lo = 0 if p_lo < 0 else (W - 1 if p_lo >= W else p_lo)
            x_hi = 0 if p_hi < 0 else (W - 1 if p_hi >= W else p_hi)
            cnt = x_hi - x_lo + 1
            if cnt <= 0:
                res = 0.0
            else:
                r_sum = int(
                    integral_dilated[y + 1, x_hi + 1]
                    - integral_dilated[y, x_hi + 1]
                    - integral_dilated[y + 1, x_lo]
                    + integral_dilated[y, x_lo]
                )
                res = float(r_sum / cnt)
            _line_cache[k] = res
            return res
        elif px == qx:
            x = 0 if px < 0 else (W - 1 if px >= W else px)
            p_lo = py if py <= qy else qy
            p_hi = qy if py <= qy else py
            y_lo = 0 if p_lo < 0 else (H - 1 if p_lo >= H else p_lo)
            y_hi = 0 if p_hi < 0 else (H - 1 if p_hi >= H else p_hi)
            cnt = y_hi - y_lo + 1
            if cnt <= 0:
                res = 0.0
            else:
                c_sum = int(
                    integral_dilated[y_hi + 1, x + 1]
                    - integral_dilated[y_lo, x + 1]
                    - integral_dilated[y_hi + 1, x]
                    + integral_dilated[y_lo, x]
                )
                res = float(c_sum / cnt)
            _line_cache[k] = res
            return res
        else:
            n_samp = max(1, abs(qx - px) + abs(qy - py))
            xs_e = np.clip(np.linspace(px, qx, n_samp).astype(int), 0, W - 1)
            ys_e = np.clip(np.linspace(py, qy, n_samp).astype(int), 0, H - 1)
            return float((dilated[ys_e, xs_e] > 0).mean())

    def calc_support(poly: list[tuple[int, int]]) -> tuple[float, list[float]]:
        hits = []
        n_p = len(poly)
        for i in range(n_p):
            p = poly[i]
            q = poly[(i + 1) % n_p]
            hits.append(line_sup(p[0], p[1], q[0], q[1]))
        return float(np.mean(hits)) if hits else 0.0, hits

    base_notch_px = 8

    best = None
    best_rejected_mdl = None
    for p in (0.0, 1.5, 2.5):
        x0 = int(np.percentile(xs, p))
        x1 = int(np.percentile(xs, 100.0 - p)) + 1
        y0 = int(np.percentile(ys, p))
        y1 = int(np.percentile(ys, 100.0 - p)) + 1
        bbox_w, bbox_h = x1 - x0, y1 - y0
        bbox_area = max(1, bbox_w * bbox_h)
        total_occ = int(
            integral_support[y1, x1]
            - integral_support[y0, x1]
            - integral_support[y1, x0]
            + integral_support[y0, x0]
        )
        max_open = MAX_OCC_OUTSIDE_RATIO * max(total_occ, 1)
        min_area_px = MIN_CONCAVE_AREA_RATIO * bbox_area
        min_bbox_dim = bbox_w if bbox_w <= bbox_h else bbox_h
        min_notch_px = max(base_notch_px, int(round(0.12 * min_bbox_dim)))
        min_rem_px = max(base_notch_px, int(round(0.12 * min_bbox_dim)))

        rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        iou_rect = poly_iou(target_mask, rect)
        rect_sup, _ = calc_support(rect)
        perim_px = 2.0 * float(bbox_w + bbox_h)
        corr_px = max(1.0, 0.008 * perim_px)
        n_eff_bbox = min(160.0, max(24.0, (max(rect_sup, 0.25) * perim_px) / corr_px))

        min_notch_side = max(10, int(round(min_bbox_dim * 0.08)))
        x_cands = np.unique(np.concatenate([
            np.linspace(x0 + min_notch_side, x1 - min_notch_side, 28).astype(int),
            np.percentile(xs, np.linspace(15, 85, 15)).astype(int),
        ]))
        y_cands = np.unique(np.concatenate([
            np.linspace(y0 + min_notch_side, y1 - min_notch_side, 28).astype(int),
            np.percentile(ys, np.linspace(15, 85, 15)).astype(int),
        ]))
        x_cands = x_cands[(x_cands > x0 + min_notch_side) & (x_cands < x1 - min_notch_side)]
        y_cands = y_cands[(y_cands > y0 + min_notch_side) & (y_cands < y1 - min_notch_side)]

        for xs_mid in x_cands.tolist():
            for ys_mid in y_cands.tolist():
                for corner_id, mx0, my0, mx1, my1 in (
                    (0, x0, ys_mid, xs_mid, y1),
                    (1, xs_mid, ys_mid, x1, y1),
                    (2, xs_mid, y0, x1, ys_mid),
                    (3, x0, y0, xs_mid, ys_mid),
                ):
                    notch_w = mx1 - mx0
                    notch_h = my1 - my0
                    min_nh = notch_w if notch_w <= notch_h else notch_h
                    if min_nh < min_notch_px:
                        continue
                    if (bbox_w - notch_w) < min_rem_px or (bbox_h - notch_h) < min_rem_px:
                        continue
                    if (notch_w * notch_h) < min_area_px:
                        continue

                    open_count = int(
                        integral_open[my1, mx1]
                        - integral_open[my0, mx1]
                        - integral_open[my1, mx0]
                        + integral_open[my0, mx0]
                    )
                    if open_count > max_open:
                        continue

                    # Inward notch edges
                    sup_h = line_sup(mx0, ys_mid, mx1, ys_mid)
                    if sup_h < MIN_NOTCH_EDGE_SUPPORT:
                        continue
                    sup_v = line_sup(xs_mid, my0, xs_mid, my1)
                    if sup_v < MIN_NOTCH_EDGE_SUPPORT:
                        continue

                    # Construct polygon only when candidate passes all gates so far
                    if corner_id == 2:
                        poly = [
                            (x0, y0),
                            (xs_mid, y0),
                            (xs_mid, ys_mid),
                            (x1, ys_mid),
                            (x1, y1),
                            (x0, y1),
                        ]
                    elif corner_id == 3:
                        poly = [
                            (x0, ys_mid),
                            (xs_mid, ys_mid),
                            (xs_mid, y0),
                            (x1, y0),
                            (x1, y1),
                            (x0, y1),
                        ]
                    elif corner_id == 1:
                        poly = [
                            (x0, y0),
                            (x1, y0),
                            (x1, ys_mid),
                            (xs_mid, ys_mid),
                            (xs_mid, y1),
                            (x0, y1),
                        ]
                    else:
                        poly = [
                            (x0, y0),
                            (x1, y0),
                            (x1, y1),
                            (xs_mid, y1),
                            (xs_mid, ys_mid),
                            (x0, ys_mid),
                        ]

                    edge_support, edge_hits = calc_support(poly)
                    min_edge_sup = min(edge_hits) if edge_hits else 0.0
                    if edge_support < MIN_EDGE_SUPPORT or min_edge_sup < MIN_SINGLE_EDGE_SUPPORT:
                        continue

                    iou_l = poly_iou(target_mask, poly)
                    mdl_eval = evaluate_l_shape_occupancy_mdl_bic(
                        iou_rect=iou_rect,
                        iou_l=iou_l,
                        rect_support=rect_sup,
                        l_support=edge_support,
                        notch_support_h=sup_h,
                        notch_support_v=sup_v,
                        n_eff=n_eff_bbox,
                    )
                    if (
                        best_rejected_mdl is None
                        or mdl_eval["mdl_gain"] > best_rejected_mdl["mdl_gain"]
                    ):
                        best_rejected_mdl = mdl_eval
                    if not mdl_eval["accept_m6"]:
                        continue
                    score = float(mdl_eval["mdl_gain"])

                    if best is not None and score <= best[0]:
                        continue

                    if has_3d:
                        x_mid_m = xs_mid * resolution + x_min
                        y_mid_m = ys_mid * resolution + y_min
                        mx0_m = mx0 * resolution + x_min
                        mx1_m = mx1 * resolution + x_min
                        my0_m = my0 * resolution + y_min
                        my1_m = my1 * resolution + y_min
                        pad_c = 0.018 * L_diag
                        win_c = 0.036 * L_diag
                        h_x0 = mx0_m + (pad_c if corner_id in (0, 3) else 0.0)
                        h_x1 = mx1_m - (pad_c if corner_id in (1, 2) else 0.0)
                        v_y0 = my0_m + (pad_c if corner_id in (2, 3) else 0.0)
                        v_y1 = my1_m - (pad_c if corner_id in (0, 1) else 0.0)
                        sub_h = pts_arr[
                            (np.abs(p2d[:, 1] - y_mid_m) <= win_c)
                            & (p2d[:, 0] >= h_x0)
                            & (p2d[:, 0] <= h_x1)
                        ]
                        sub_v = pts_arr[
                            (np.abs(p2d[:, 0] - x_mid_m) <= win_c)
                            & (p2d[:, 1] >= v_y0)
                            & (p2d[:, 1] <= v_y1)
                        ]
                        min_notch_pts = max(8, min(30, int(0.00025 * len(pts_arr))))
                        narrow_ok = False
                        z_span_all = float(np.ptp(pts_arr[:, 2]))
                        z_base = float(np.percentile(pts_arr[:, 2], 1.0))
                        z_top = float(np.percentile(pts_arr[:, 2], 99.5))
                        z_span_ref = max(z_top - z_base, 1e-4)
                        if len(sub_h) >= min_notch_pts and len(sub_v) >= min_notch_pts:
                            z_h = sub_h[:, 2]
                            z_v = sub_v[:, 2]
                            min_z_req = z_base + (0.58 if not allow_tilted_notch else 0.65) * z_span_ref
                            min_h_span = 0.25 * z_span_all
                            low_z_req = float(np.percentile(pts_arr[:, 2], 15)) + 0.25 * z_span_all
                            c1 = float(np.percentile(z_h, 90)) >= min_z_req
                            c2 = float(np.percentile(z_v, 90)) >= min_z_req
                            c3 = float(np.percentile(z_h, 15)) <= low_z_req
                            c4 = float(np.percentile(z_v, 15)) <= low_z_req
                            span_h = float(np.percentile(z_h, 90) - np.percentile(z_h, 10))
                            span_v = float(np.percentile(z_v, 90) - np.percentile(z_v, 10))
                            c5 = span_h >= min_h_span
                            c6 = span_v >= min_h_span
                            c_bal = True
                            if not allow_tilted_notch:
                                c_bal = (
                                    min(float(np.percentile(z_h, 75)), float(np.percentile(z_v, 75)))
                                    >= z_base + 0.50 * z_span_ref
                                    and max(float(np.median(z_h)), float(np.median(z_v)))
                                    >= z_base + 0.36 * z_span_ref
                                )
                            if c1 and c2 and c3 and c4 and c5 and c6 and c_bal:
                                xh_raw = sub_h[:, 0]
                                yv_raw = sub_v[:, 1]
                                nw_m = mx1_m - mx0_m
                                nh_m = my1_m - my0_m
                                if (
                                    float(np.percentile(xh_raw, 90) - np.percentile(xh_raw, 10)) >= 0.38 * nw_m
                                    and float(np.percentile(yv_raw, 90) - np.percentile(yv_raw, 10)) >= 0.38 * nh_m
                                ):
                                    xh = (
                                        xh_raw - np.polyval(np.polyfit(z_h, xh_raw, 1), z_h)
                                        if float(np.std(z_h)) >= 0.03 * z_span_ref
                                        else xh_raw
                                    )
                                    yv = (
                                        yv_raw - np.polyval(np.polyfit(z_v, yv_raw, 1), z_v)
                                        if float(np.std(z_v)) >= 0.03 * z_span_ref
                                        else yv_raw
                                    )
                                    r_h = float(np.percentile(xh, 90) - np.percentile(xh, 10)) / max(nw_m, 1e-6)
                                    r_v = float(np.percentile(yv, 90) - np.percentile(yv, 10)) / max(nh_m, 1e-6)
                                    r_short = min(r_h, r_v)
                                    if r_short >= 0.35 and max(r_h, r_v) >= 0.50:
                                        narrow_ok = True
                        if not narrow_ok:
                            if not allow_tilted_notch:
                                continue
                            win_tilt = 0.16 * L_diag
                            pad_tilt = 0.068 * L_diag
                            sub_h_tilt = pts_arr[
                                (np.abs(p2d[:, 1] - y_mid_m) <= win_tilt)
                                & (p2d[:, 0] >= mx0_m - pad_tilt)
                                & (p2d[:, 0] <= mx1_m + pad_tilt)
                            ]
                            sub_v_tilt = pts_arr[
                                (np.abs(p2d[:, 0] - x_mid_m) <= win_tilt)
                                & (p2d[:, 1] >= my0_m - pad_tilt)
                                & (p2d[:, 1] <= my1_m + pad_tilt)
                            ]
                            if len(sub_h_tilt) < min_notch_pts or len(sub_v_tilt) < min_notch_pts:
                                continue
                            zh_t = sub_h_tilt[:, 2]
                            zv_t = sub_v_tilt[:, 2]
                            zh90_t = float(np.percentile(zh_t, 90))
                            zv90_t = float(np.percentile(zv_t, 90))
                            zh_span_t = float(zh90_t - np.percentile(zh_t, 10))
                            zv_span_t = float(zv90_t - np.percentile(zv_t, 10))
                            if (
                                max(zh90_t, zv90_t) < z_base + 0.72 * z_span_ref
                                or min(zh90_t, zv90_t) < z_base + 0.22 * z_span_ref
                                or max(zh_span_t, zv_span_t) < 0.45 * z_span_all
                            ):
                                continue

                    best = (score, poly, edge_support, mdl_eval)

    if best is None:
        fit_missing_corner_l_shape.last_mdl_info = (
            dict(best_rejected_mdl) if best_rejected_mdl is not None else None
        )
        return None
    fit_missing_corner_l_shape.last_edge_support = float(best[2])
    fit_missing_corner_l_shape.last_mdl_info = dict(best[3])
    pix = np.array(best[1], dtype=float)
    metres = np.column_stack(
        [pix[:, 0] * resolution + x_min, pix[:, 1] * resolution + y_min]
    )
    if return_info:
        return metres, float(best[2])
    return metres


def _rect_polygon(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [
        [float(x0), float(y0)],
        [float(x1), float(y0)],
        [float(x1), float(y1)],
        [float(x0), float(y1)],
    ]


def _keepout_strip_along_axis(
    occupied: np.ndarray,
    origin_a: float,
    origin_b: float,
    resolution: float,
    *,
    along_axis: int,
    toward_high: bool,
) -> dict | None:
    """Find a built-in strip on one AABB side.

    along_axis=0 scans columns (strip along X, depth in Y).
    along_axis=1 scans rows (strip along Y, depth in X).
    toward_high selects the + side of the depth axis.
    """
    ny, nx = occupied.shape
    n_along = nx if along_axis == 0 else ny
    n_depth = ny if along_axis == 0 else nx
    if n_along < 8 or n_depth < 8:
        return None
    mid = n_depth // 2
    firsts = np.full(n_along, np.nan)
    lasts = np.full(n_along, np.nan)
    for i in range(n_along):
        line = occupied[:, i] if along_axis == 0 else occupied[i, :]
        hits = np.flatnonzero(line > 0)
        if len(hits) == 0:
            continue
        if toward_high:
            outer_hits = hits[hits >= mid]
            if len(outer_hits) == 0:
                continue
            firsts[i] = float(outer_hits.min())
            lasts[i] = float(outer_hits.max())
        else:
            outer_hits = hits[hits <= mid]
            if len(outer_hits) == 0:
                continue
            firsts[i] = float(outer_hits.max())
            lasts[i] = float(outer_hits.min())
    valid = np.isfinite(firsts) & np.isfinite(lasts)
    if not np.any(valid):
        return None
    if toward_high:
        first_m = origin_b + firsts * resolution
        last_m = origin_b + lasts * resolution
        outer_m = float(np.nanpercentile(last_m[valid], 95))
        inset = outer_m - first_m
    else:
        first_m = origin_b + firsts * resolution
        last_m = origin_b + lasts * resolution
        outer_m = float(np.nanpercentile(last_m[valid], 5))
        inset = first_m - outer_m
    span_along = max(float(n_along) * resolution, 1e-4)
    span_depth = max(float(n_depth) * resolution, 1e-4)
    min_depth = 0.09 * span_depth
    max_depth = 0.27 * span_depth
    front_tol = 0.038 * span_depth
    min_front = 0.24 * span_along
    min_len = 0.25 * span_along

    in_band = valid & (inset >= min_depth) & (inset <= max_depth)
    if int(np.count_nonzero(in_band)) * resolution < min_front:
        return None
    mode_depth = float(np.median(inset[in_band]))
    front = valid & (np.abs(inset - mode_depth) <= front_tol)
    cavity = valid & (inset < (mode_depth - front_tol))
    if int(np.count_nonzero(front)) * resolution < min_front:
        return None
    front_i = np.flatnonzero(front)
    lo, hi = int(front_i.min()), int(front_i.max())
    mask = np.zeros(n_along, dtype=bool)
    mask[lo : hi + 1] = front[lo : hi + 1] | cavity[lo : hi + 1]
    if int(np.count_nonzero(mask)) * resolution < min_len:
        return None
    mi = np.flatnonzero(mask)
    a0 = origin_a + mi.min() * resolution
    a1 = origin_a + (mi.max() + 1) * resolution
    if toward_high:
        b1 = float(outer_m)
        b0 = b1 - mode_depth
    else:
        b0 = float(outer_m)
        b1 = b0 + mode_depth
    if along_axis == 0:
        poly = _rect_polygon(a0, b0, a1, b1)
        side = "+y" if toward_high else "-y"
    else:
        poly = _rect_polygon(b0, a0, b1, a1)
        side = "+x" if toward_high else "-x"
    return {
        "side": side,
        "polygon": poly,
        "depth_m": float(round(mode_depth, 3)),
        "length_m": float(round((mi.max() - mi.min() + 1) * resolution, 3)),
        "open_bay": bool(np.any(cavity[lo : hi + 1])),
    }


def detect_builtin_keepouts(
    points_xy: np.ndarray, *, trajectory: np.ndarray | None = None
) -> dict:
    empty = {"strips": [], "envelope": None}
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or len(pts) < 50:
        return empty
    if pts.shape[1] < 2:
        return empty

    p2d = pts[:, :2]
    p_dx = float(np.percentile(p2d[:, 0], 98) - np.percentile(p2d[:, 0], 2))
    p_dy = float(np.percentile(p2d[:, 1], 98) - np.percentile(p2d[:, 1], 2))
    short_side = min(p_dx, p_dy)
    if short_side <= 1e-4:
        return empty

    has_bounded_cavity = False
    if trajectory is not None and len(trajectory):
        traj_arr = np.asarray(trajectory, dtype=float)
        if traj_arr.ndim == 2 and traj_arr.shape[0] and traj_arr.shape[1] >= 2:
            t_dx = float(traj_arr[:, 0].max() - traj_arr[:, 0].min())
            t_dy = float(traj_arr[:, 1].max() - traj_arr[:, 1].min())
            if min(t_dx, t_dy) < 0.80 * short_side:
                has_bounded_cavity = True

    if has_bounded_cavity:
        return empty

    occupied, x_min, y_min, resolution, width, height = _raster_u8(p2d, scale_adaptive=True)
    diag = max(float(np.hypot(p_dx, p_dy)), 1e-4)
    close_px = _odd_px(0.012 * diag, resolution, 3)
    occupied = cv2.morphologyEx(
        occupied,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)),
    )
    envelope = {
        "x_min": float(pts[:, 0].min()),
        "x_max": float(pts[:, 0].max()),
        "y_min": float(pts[:, 1].min()),
        "y_max": float(pts[:, 1].max()),
    }
    strips = []
    for along_axis, toward_high in ((0, True), (0, False), (1, True), (1, False)):
        origin_a = x_min if along_axis == 0 else y_min
        origin_b = y_min if along_axis == 0 else x_min
        strip = _keepout_strip_along_axis(
            occupied,
            origin_a,
            origin_b,
            resolution,
            along_axis=along_axis,
            toward_high=toward_high,
        )
        if strip is not None:
            strips.append(strip)
    if pts.shape[1] >= 3:
        strips = [s for s in strips if _keepout_has_high_z(s, pts)]
    return {"strips": strips, "envelope": envelope if strips else None}


def _keepout_has_high_z(strip: dict, pts_xyz: np.ndarray) -> bool:
    poly = np.asarray(strip.get("polygon"), dtype=float)
    if poly.ndim != 2 or len(poly) < 4 or len(pts_xyz) == 0:
        return False
    x0, y0 = float(poly[:, 0].min()), float(poly[:, 1].min())
    x1, y1 = float(poly[:, 0].max()), float(poly[:, 1].max())
    z_lo = float(np.percentile(pts_xyz[:, 2], 1.0))
    z_hi = float(np.percentile(pts_xyz[:, 2], 99.5))
    z_span = z_hi - z_lo
    if z_span <= 1e-4:
        return False
    side = str(strip.get("side", ""))
    ix0, ix1, iy0, iy1 = x0, x1, y0, y1
    if side == "+y":
        iy1 = y0 + 0.65 * (y1 - y0)
    elif side == "-y":
        iy0 = y0 + 0.35 * (y1 - y0)
    elif side == "+x":
        ix1 = x0 + 0.65 * (x1 - x0)
    elif side == "-x":
        ix0 = x0 + 0.35 * (x1 - x0)
    high_z_thresh = z_lo + 0.82 * z_span
    inside = (
        (pts_xyz[:, 0] >= ix0)
        & (pts_xyz[:, 0] <= ix1)
        & (pts_xyz[:, 1] >= iy0)
        & (pts_xyz[:, 1] <= iy1)
        & (pts_xyz[:, 2] >= high_z_thresh)
    )
    return int(np.count_nonzero(inside)) >= BUILTIN_HIGH_Z_MIN_POINTS


def finishable_floor_polygon(
    room_xy: np.ndarray, keepout_polygons: list
) -> dict:
    from shapely.geometry import MultiPolygon
    from shapely.geometry import Polygon as ShapelyPolygon

    room = ShapelyPolygon(np.asarray(room_xy, dtype=float))
    if not room.is_valid:
        room = room.buffer(0)
    cut = room
    for raw in keepout_polygons:
        poly = ShapelyPolygon(np.asarray(raw, dtype=float))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        cut = cut.difference(poly)
    if cut.is_empty:
        return {"vertices": np.asarray(room_xy, dtype=float).tolist(), "area_m2": 0.0}
    if isinstance(cut, MultiPolygon):
        cut = max(cut.geoms, key=lambda g: g.area)
    verts = [
        [float(round(x, VERTEX_DECIMALS)), float(round(y, VERTEX_DECIMALS))]
        for x, y in cut.exterior.coords[:-1]
    ]
    return {"vertices": verts, "area_m2": float(cut.area)}
 
 
def _is_flush_arm(
    tail_rng: tuple[float, float] | None,
    body_rng: tuple[float, float] | None,
    *,
    tol_m: float = TAIL_FLUSH_M,
) -> bool:
    if tail_rng is None or body_rng is None:
        return True
    return (
        abs(tail_rng[0] - body_rng[0]) <= tol_m
        or abs(tail_rng[1] - body_rng[1]) <= tol_m
    )


def _eval_trajectory_split(
    traj: np.ndarray | None, axis: int, cut_coord: float, *, max_step_m: float = 2.0
) -> tuple[int, int, float, float, float, float]:
    """Evaluates trajectory split into region 1 (coord < cut_coord) and region 2 (coord >= cut_coord).
    Returns (tc_1, tc_2, L_1, L_2, span_1, span_2) where span is the traversal span along the cut axis.
    """
    if traj is None:
        return 0, 0, 0.0, 0.0, 0.0, 0.0
    t_arr = np.asarray(traj, dtype=float)
    if t_arr.ndim != 2 or t_arr.shape[0] == 0 or t_arr.shape[1] < 2:
        return 0, 0, 0.0, 0.0, 0.0, 0.0
    coords = t_arr[:, 0] if axis == 0 else t_arr[:, 1]
    m1 = coords < cut_coord
    m2 = coords >= cut_coord
    tc_1 = int(np.count_nonzero(m1))
    tc_2 = int(np.count_nonzero(m2))
    L_1, L_2 = 0.0, 0.0
    span_1, span_2 = 0.0, 0.0
    if len(t_arr) > 1:
        diffs = np.linalg.norm(np.diff(t_arr[:, :2], axis=0), axis=1)
        valid = diffs < max_step_m
        if tc_1 > 1:
            in_1_step = m1[:-1] & m1[1:] & valid
            L_1 = float(np.sum(diffs[in_1_step]))
            span_1 = float(np.ptp(coords[m1]))
            L_1 = max(L_1, span_1)
        if tc_2 > 1:
            in_2_step = m2[:-1] & m2[1:] & valid
            L_2 = float(np.sum(diffs[in_2_step]))
            span_2 = float(np.ptp(coords[m2]))
            L_2 = max(L_2, span_2)
    return tc_1, tc_2, L_1, L_2, span_1, span_2


def _eval_split_and_pick_tail(
    trajectory: np.ndarray | None,
    axis: int,
    cut_coord: float,
    area_1: float,
    area_2: float,
    *,
    scale_h: float = 1.0,
) -> tuple[dict, str]:
    """Evaluates split into region 1 (coord < cut_coord) and region 2 (coord >= cut_coord),
    and determines which region is the main body ('a') vs tail ('b').
    Returns (metrics_dict, tail_dir) where tail_dir is 'suffix' if region 2 is tail,
    or 'prefix' if region 1 is tail.
    """
    s_h = max(float(scale_h), 1e-4)
    s_h2 = s_h * s_h
    tc_1, tc_2, L_1, L_2, sp_1, sp_2 = _eval_trajectory_split(trajectory, axis, cut_coord, max_step_m=2.0 * s_h)
    if area_1 >= 1.5 * max(area_2, 0.1 * s_h2) and area_1 >= 1.5 * s_h2:
        is_1_body = True
    elif area_2 >= 1.5 * max(area_1, 0.1 * s_h2) and area_2 >= 1.5 * s_h2:
        is_1_body = False
    else:
        tot_tc = tc_1 + tc_2
        if tot_tc >= 10:
            if tc_1 >= 0.60 * tot_tc:
                is_1_body = True
            elif tc_2 >= 0.60 * tot_tc:
                is_1_body = False
            else:
                if abs(L_1 - L_2) > 0.50 * s_h:
                    is_1_body = (L_1 > L_2)
                elif abs(area_1 - area_2) > 0.20 * s_h2:
                    is_1_body = (area_1 >= area_2)
                else:
                    is_1_body = (tc_1 >= tc_2)
        else:
            is_1_body = (area_1 >= area_2)

    if is_1_body:
        tail_dir = "suffix"
        m = {
            "area_a": area_1,
            "area_b": area_2,
            "tc_a": tc_1,
            "tc_b": tc_2,
            "L_a": L_1,
            "L_b": L_2,
            "sp_a": sp_1,
            "sp_b": sp_2,
        }
    else:
        tail_dir = "prefix"
        m = {
            "area_a": area_2,
            "area_b": area_1,
            "tc_a": tc_2,
            "tc_b": tc_1,
            "L_a": L_2,
            "L_b": L_1,
            "sp_a": sp_2,
            "sp_b": sp_1,
        }
    return m, tail_dir


def classify_occupancy_necks(
    points_xyz: np.ndarray, trajectory: np.ndarray | None = None, *, height_m: float | None = None
) -> dict:
    s_h = _ergonomic_height_scale(height_m)
    s_h2 = s_h * s_h
    dec = 6 if abs(s_h - 1.0) > 1e-6 else 3
    empty = {
        "neck_kind": "door",
        "neck_width_m": 0.0,
        "tail_length_m": 0.0,
        "area_a_m2": 0.0,
        "area_b_m2": 0.0,
        "traj_count_a": 0,
        "traj_count_b": 0,
        "start_xy": [],
        "end_xy": [],
    }
    pts = np.asarray(points_xyz, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 10:
        return empty

    cavity, x_min, y_min, resolution = filled_cavity_mask(pts[:, :2], trajectory=trajectory, height_m=height_m)
    bbox_w = float(pts[:, 0].max() - pts[:, 0].min())
    bbox_h = float(pts[:, 1].max() - pts[:, 1].min())
    bbox_area = bbox_w * bbox_h
    cav_cells = int(np.count_nonzero(cavity)) if cavity is not None else 0
    if cavity is None or cav_cells * resolution * resolution < 0.20 * max(bbox_area, 1.0 * s_h2):
        occupied, x_min, y_min, resolution, width, height = _raster_u8(pts[:, :2], resolution_scale=s_h)
        bridge_m = DOORWAY_BRIDGE_M * s_h
        if max(bbox_w, bbox_h) >= 2.5 * s_h:
            test_px = _odd_px(bridge_m, resolution, 11)
            test_closed = cv2.morphologyEx(
                occupied,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (test_px, test_px)),
            )
            cnts, _ = cv2.findContours(test_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts or (max([cv2.contourArea(c) for c in cnts]) * (resolution ** 2) < 1.0 * s_h2):
                bridge_m = 1.10 * s_h
        bridge_px = _odd_px(bridge_m, resolution, 11)
        closed = cv2.morphologyEx(
            occupied,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_px, bridge_px)),
        )
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cavity = np.zeros_like(closed)
            cv2.drawContours(cavity, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
            cav_cells = int(np.count_nonzero(cavity))

    if cavity is None or cav_cells < 100:
        return empty

    binary = cavity > 0
    H, W = binary.shape
    candidates = []

    for axis in (0, 1):
        n_scan = W if axis == 0 else H
        spans = np.zeros(n_scan, dtype=float)
        rngs = []
        for i in range(n_scan):
            h = np.flatnonzero(binary[:, i] if axis == 0 else binary[i, :])
            if len(h):
                spans[i] = (h.max() - h.min() + 1) * resolution
                rngs.append((float(h.min() * resolution), float(h.max() * resolution)))
            else:
                rngs.append(None)

        occ = np.flatnonzero(spans > 0.05 * s_h)
        if len(occ) < 10:
            continue
        lo, hi = int(occ[0]), int(occ[-1])

        max_span = float(np.max(spans[occ]))
        effective_body_span = min(BODY_SPAN_M * s_h, max(0.50 * s_h, 0.45 * max_span))
        is_body = spans >= effective_body_span
        diff = np.diff(is_body.astype(int))
        starts = np.flatnonzero(diff == 1) + 1
        if is_body[0]:
            starts = np.r_[0, starts]
        ends = np.flatnonzero(diff == -1)
        if is_body[-1]:
            ends = np.r_[ends, n_scan - 1]

        runs = []
        for s, e in zip(starts, ends):
            if (e - s + 1) * resolution >= 0.30 * s_h:
                runs.append((s, e))

        if len(runs) >= 2:
            for r_idx in range(len(runs) - 1):
                e_k = runs[r_idx][1]
                s_next = runs[r_idx + 1][0]
                gap_len = (s_next - e_k) * resolution
                gap_spans = spans[e_k:s_next]
                if len(gap_spans) == 0:
                    continue
                neck_idx = (e_k + s_next) // 2
                h = np.flatnonzero(binary[:, neck_idx] if axis == 0 else binary[neck_idx, :])
                if len(h) == 0:
                    continue
                w_neck = (h.max() - h.min() + 1) * resolution
                if axis == 0:
                    cut_coord = x_min + neck_idx * resolution
                    s_xy = [float(round(cut_coord, dec)), float(round(y_min + h.min() * resolution, dec))]
                    e_xy = [float(round(cut_coord, dec)), float(round(y_min + h.max() * resolution, dec))]
                    area_1 = float(round(np.count_nonzero(cavity[:, :neck_idx]) * resolution * resolution, dec))
                    area_2 = float(round(np.count_nonzero(cavity[:, neck_idx:]) * resolution * resolution, dec))
                else:
                    cut_coord = y_min + neck_idx * resolution
                    s_xy = [float(round(x_min + h.min() * resolution, dec)), float(round(cut_coord, dec))]
                    e_xy = [float(round(x_min + h.max() * resolution, dec)), float(round(cut_coord, dec))]
                    area_1 = float(round(np.count_nonzero(cavity[:neck_idx, :]) * resolution * resolution, dec))
                    area_2 = float(round(np.count_nonzero(cavity[neck_idx:, :]) * resolution * resolution, dec))

                m, tail_dir = _eval_split_and_pick_tail(trajectory, axis, cut_coord, area_1, area_2, scale_h=s_h)
                dwell_ratio_b = float(m["tc_b"] / max(m["tc_a"], 1))

                candidates.append({
                    "neck_kind": "candidate",
                    "axis": axis,
                    "cut_coord": float(round(cut_coord, dec)),
                    "tail_dir": tail_dir,
                    "is_tail": False,
                    "neck_width_m": float(round(w_neck, dec)),
                    "tail_length_m": float(round(gap_len, dec)),
                    "area_a_m2": m["area_a"],
                    "area_b_m2": m["area_b"],
                    "traj_count_a": m["tc_a"],
                    "traj_count_b": m["tc_b"],
                    "traj_len_a_m": float(round(m["L_a"], dec)),
                    "traj_len_b_m": float(round(m["L_b"], dec)),
                    "traj_span_a_m": float(round(m["sp_a"], dec)),
                    "traj_span_b_m": float(round(m["sp_b"], dec)),
                    "dwell_ratio_b": float(round(dwell_ratio_b, 3)),
                    "start_xy": s_xy,
                    "end_xy": e_xy,
                })
        elif len(runs) == 1:
            b0, b1 = runs[0]
            body_hits = [rngs[i] for i in range(b0, b1 + 1) if rngs[i] is not None]
            body_rng = None
            if body_hits:
                body_rng = (min(h[0] for h in body_hits), max(h[1] for h in body_hits))

            # Prefix tail
            if (b0 - lo) * resolution >= MIN_DOOR_TAIL_LEN_M * s_h:
                prefix_spans = spans[lo:b0]
                p_occ = np.flatnonzero(prefix_spans > 0.05 * s_h)
                if len(p_occ):
                    pspan = float(prefix_spans[p_occ].max())
                    h = np.flatnonzero(binary[:, b0 - 1] if axis == 0 else binary[b0 - 1, :])
                    if len(h):
                        w_neck = (h.max() - h.min() + 1) * resolution
                        if axis == 0:
                            cut_coord = x_min + b0 * resolution
                            s_xy = [float(round(cut_coord, dec)), float(round(y_min + h.min() * resolution, dec))]
                            e_xy = [float(round(cut_coord, dec)), float(round(y_min + h.max() * resolution, dec))]
                            area_1 = float(round(np.count_nonzero(cavity[:, :b0]) * resolution * resolution, dec))
                            area_2 = float(round(np.count_nonzero(cavity[:, b0:]) * resolution * resolution, dec))
                        else:
                            cut_coord = y_min + b0 * resolution
                            s_xy = [float(round(x_min + h.min() * resolution, dec)), float(round(cut_coord, dec))]
                            e_xy = [float(round(x_min + h.max() * resolution, dec)), float(round(cut_coord, dec))]
                            area_1 = float(round(np.count_nonzero(cavity[:b0, :]) * resolution * resolution, dec))
                            area_2 = float(round(np.count_nonzero(cavity[b0:, :]) * resolution * resolution, dec))

                        m, tail_dir = _eval_split_and_pick_tail(trajectory, axis, cut_coord, area_1, area_2, scale_h=s_h)
                        dwell_ratio_b = float(m["tc_b"] / max(m["tc_a"], 1))
                        tlen = (b0 - lo) * resolution if tail_dir == "prefix" else (hi - b0) * resolution
                        tail_hits = [rngs[i] for i in (range(lo, b0) if tail_dir == "prefix" else range(b0, hi + 1)) if rngs[i] is not None]
                        tail_rng = (min(h[0] for h in tail_hits), max(h[1] for h in tail_hits)) if tail_hits else None
                        flush = _is_flush_arm(tail_rng, body_rng, tol_m=TAIL_FLUSH_M * s_h)

                        if not (flush and (m["tc_a"] < 5 or m["tc_b"] < 5)):
                            candidates.append({
                                "neck_kind": "candidate",
                                "axis": axis,
                                "cut_coord": float(round(cut_coord, dec)),
                                "tail_dir": tail_dir,
                                "is_tail": True,
                                "neck_width_m": float(round(w_neck, dec)),
                                "tail_length_m": float(round(tlen, dec)),
                                "area_a_m2": m["area_a"],
                                "area_b_m2": m["area_b"],
                                "traj_count_a": m["tc_a"],
                                "traj_count_b": m["tc_b"],
                                "traj_len_a_m": float(round(m["L_a"], dec)),
                                "traj_len_b_m": float(round(m["L_b"], dec)),
                                "traj_span_a_m": float(round(m["sp_a"], dec)),
                                "traj_span_b_m": float(round(m["sp_b"], dec)),
                                "dwell_ratio_b": float(round(dwell_ratio_b, 3)),
                                "start_xy": s_xy,
                                "end_xy": e_xy,
                            })

            # Suffix tail
            if (hi - b1) * resolution >= MIN_DOOR_TAIL_LEN_M * s_h:
                suffix_spans = spans[b1 + 1 : hi + 1]
                s_occ = np.flatnonzero(suffix_spans > 0.05 * s_h)
                if len(s_occ):
                    sspan = float(suffix_spans[s_occ].max())
                    h = np.flatnonzero(binary[:, b1 + 1] if axis == 0 else binary[b1 + 1, :])
                    if len(h):
                        w_neck = (h.max() - h.min() + 1) * resolution
                        if axis == 0:
                            cut_coord = x_min + (b1 + 1) * resolution
                            s_xy = [float(round(cut_coord, dec)), float(round(y_min + h.min() * resolution, dec))]
                            e_xy = [float(round(cut_coord, dec)), float(round(y_min + h.max() * resolution, dec))]
                            area_1 = float(round(np.count_nonzero(cavity[:, :b1+1]) * resolution * resolution, dec))
                            area_2 = float(round(np.count_nonzero(cavity[:, b1+1:]) * resolution * resolution, dec))
                        else:
                            cut_coord = y_min + (b1 + 1) * resolution
                            s_xy = [float(round(x_min + h.min() * resolution, dec)), float(round(cut_coord, dec))]
                            e_xy = [float(round(x_min + h.max() * resolution, dec)), float(round(cut_coord, dec))]
                            area_1 = float(round(np.count_nonzero(cavity[:b1+1, :]) * resolution * resolution, dec))
                            area_2 = float(round(np.count_nonzero(cavity[b1+1:, :]) * resolution * resolution, dec))

                        m, tail_dir = _eval_split_and_pick_tail(trajectory, axis, cut_coord, area_1, area_2, scale_h=s_h)
                        dwell_ratio_b = float(m["tc_b"] / max(m["tc_a"], 1))
                        tlen = (hi - b1) * resolution if tail_dir == "suffix" else (b1 - lo) * resolution
                        tail_hits = [rngs[i] for i in (range(b1 + 1, hi + 1) if tail_dir == "suffix" else range(lo, b1 + 1)) if rngs[i] is not None]
                        tail_rng = (min(h[0] for h in tail_hits), max(h[1] for h in tail_hits)) if tail_hits else None
                        flush = _is_flush_arm(tail_rng, body_rng, tol_m=TAIL_FLUSH_M * s_h)

                        if not (flush and (m["tc_a"] < 5 or m["tc_b"] < 5)):
                            candidates.append({
                                "neck_kind": "candidate",
                                "axis": axis,
                                "cut_coord": float(round(cut_coord, dec)),
                                "tail_dir": tail_dir,
                                "is_tail": True,
                                "neck_width_m": float(round(w_neck, dec)),
                                "tail_length_m": float(round(tlen, dec)),
                                "area_a_m2": m["area_a"],
                                "area_b_m2": m["area_b"],
                                "traj_count_a": m["tc_a"],
                                "traj_count_b": m["tc_b"],
                                "traj_len_a_m": float(round(m["L_a"], dec)),
                                "traj_len_b_m": float(round(m["L_b"], dec)),
                                "traj_span_a_m": float(round(m["sp_a"], dec)),
                                "traj_span_b_m": float(round(m["sp_b"], dec)),
                                "dwell_ratio_b": float(round(dwell_ratio_b, 3)),
                                "start_xy": s_xy,
                                "end_xy": e_xy,
                            })

    if not candidates:
        return empty

    # Priority 1: room_connector
    for c in candidates:
        dwell_b = c.get("dwell_ratio_b", c["traj_count_b"] / max(c["traj_count_a"], 1))
        L_b = c.get("traj_len_b_m", 0.0)
        span_b = c.get("traj_span_b_m", 1.0 * s_h)
        has_kinetic_movement = (
            c["traj_count_b"] >= 5
            and L_b >= 1.50 * s_h
            and span_b >= 0.80 * s_h
            and dwell_b >= 0.15
        )
        w_n = max(float(c.get("neck_width_m", 0.0)), OPEN_CORRIDOR_MIN_WIDTH_M * s_h)
        l_t = max(float(c.get("tail_length_m", 0.0)), OPEN_CORRIDOR_MIN_LENGTH_M * s_h)
        min_ab = min(float(c["area_a_m2"]), float(c["area_b_m2"]))
        max_ab = max(float(c["area_a_m2"]), float(c["area_b_m2"]), 1e-3 * s_h2)
        if (
            has_kinetic_movement
            and min_ab >= 1.5 * w_n * l_t
            and min_ab >= 0.35 * max_ab
        ):
            c["neck_kind"] = "room_connector"
            return c

    # Priority 2: open_corridor
    for c in candidates:
        dwell_b = c.get("dwell_ratio_b", c["traj_count_b"] / max(c["traj_count_a"], 1))
        L_b = c.get("traj_len_b_m", 0.0)
        span_b = c.get("traj_span_b_m", 1.0 * s_h)
        has_kinetic_movement = (
            c["traj_count_b"] >= 5
            and L_b >= 1.50 * s_h
            and span_b >= 0.80 * s_h
            and dwell_b >= 0.15
        )
        w_n = max(float(c.get("neck_width_m", 0.0)), OPEN_CORRIDOR_MIN_WIDTH_M * s_h)
        l_t = max(float(c.get("tail_length_m", 0.0)), OPEN_CORRIDOR_MIN_LENGTH_M * s_h)
        has_bounded_cavity = float(c.get("area_a_m2", 0.0)) < 2.5 * w_n * l_t
        is_narrow_neck = float(c.get("neck_width_m", 0.0)) < 2.0 * OPEN_CORRIDOR_MIN_WIDTH_M * s_h
        if (
            has_kinetic_movement
            and c["tail_length_m"] >= OPEN_CORRIDOR_MIN_LENGTH_M * s_h
            and c["neck_width_m"] >= OPEN_CORRIDOR_MIN_WIDTH_M * s_h
            and not (has_bounded_cavity and is_narrow_neck)
        ):
            c["neck_kind"] = "open_corridor"
            return c

    # Priority 3: door
    door_cands = [c for c in candidates if c.get("is_tail", True)]
    if door_cands:
        best = max(door_cands, key=lambda c: c["neck_width_m"])
        best["neck_kind"] = "door"
        return best
    return empty


def keepout_is_interior_hole(
    keepout_poly: list | np.ndarray, room_xy: np.ndarray
) -> bool:
    try:
        k_pts = np.asarray(keepout_poly, dtype=float)
        r_pts = np.asarray(room_xy, dtype=float)
        if k_pts.ndim != 2 or len(k_pts) < 3 or r_pts.ndim != 2 or len(r_pts) < 3:
            return False

        keepout_poly_geom = Polygon(k_pts[:, :2])
        if not keepout_poly_geom.is_valid:
            keepout_poly_geom = keepout_poly_geom.buffer(0)
        room_poly_geom = Polygon(r_pts[:, :2])
        if not room_poly_geom.is_valid:
            room_poly_geom = room_poly_geom.buffer(0)

        if keepout_poly_geom.is_empty or room_poly_geom.is_empty:
            return False

        keepout_diff = keepout_poly_geom.difference(room_poly_geom)
        if keepout_diff.area / max(keepout_poly_geom.area, 1e-6) > 0.10:
            return False

        n_pts = len(r_pts)
        for i in range(n_pts):
            p1 = r_pts[i, :2]
            p2 = r_pts[(i + 1) % n_pts, :2]
            L = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            if L < 1e-6:
                continue
            edge_line = LineString([p1, p2]).buffer(0.03)
            overlap = keepout_poly_geom.intersection(edge_line)
            if not overlap.is_empty and overlap.area > 1e-7:
                u = (p2 - p1) / L
                coords = []
                if hasattr(overlap, "geoms"):
                    for g in overlap.geoms:
                        if hasattr(g, "exterior"):
                            coords.extend(list(g.exterior.coords))
                        elif hasattr(g, "coords"):
                            coords.extend(list(g.coords))
                elif hasattr(overlap, "exterior"):
                    coords = list(overlap.exterior.coords)
                elif hasattr(overlap, "coords"):
                    coords = list(overlap.coords)
                if coords:
                    projs = [float(np.dot(np.array(pt[:2]) - p1, u)) for pt in coords]
                    t_min = max(0.0, min(projs))
                    t_max = min(L, max(projs))
                    overlap_len = max(0.0, t_max - t_min)
                    if overlap_len / L >= 0.50:
                        return False

        return True
    except Exception:
        return False



