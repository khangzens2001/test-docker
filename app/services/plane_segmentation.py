"""Gravity-aligned soft-constrained RANSAC helpers (Task 3.4)."""
from __future__ import annotations

import copy
import json
import logging
import os
import cv2
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.optimize import least_squares
from shapely.geometry import (
    LineString as ShapelyLineString,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)
from shapely.ops import split as shapely_split

from app.services.manhattan_alignment import detect_manhattan_yaw, yaw_rotation_matrix
from app.services.semantic_perception import classify_recessed_region_4way
from app.services.occupancy_layout import (
    BBOX_FILL_RATIO_THRESHOLD,
    DOORWAY_BRIDGE_M,
    DOORWAY_CHOKE_M,
    MAX_NGON_VERTICES,
    MIN_CONCAVE_AREA_RATIO,
    MIN_NGON_EDGE_M,
    MIN_NGON_VERTICES,
    OPEN_CORRIDOR_MIN_WIDTH_M,
    _is_partition_endcap_edge,
    _odd_px,
    _raster_u8,
    apply_hough_yaw,
    choke_doorway_tails,
    classify_heading,
    classify_occupancy_necks,
    close_orthogonal_polygon,
    close_polygon_xy,
    detect_builtin_keepouts,
    fit_missing_corner_l_shape,
    fit_orthogonal_ngon,
    clean_occupancy_projection_profile,
    filled_bbox_fill_ratio,
    filled_cavity_mask,
    keep_largest_occupancy_component,
    keepout_is_interior_hole,
    rectilinearize_contour,
    slice_wall_band,
)
from app.services.vggt_prior import (
    RobustVggtPointcloudRegistrar,
    SIM3_SCALE_MAX,
    SIM3_SCALE_MIN,
    T2_CLIP_MARGIN_M,
    T2Wall,
    VggtPrior,
    WallHint,
    _clip_mask_for_t2_walls,
    _hints_from_ring,
    apply_sim3,
    apply_vggt_topology_prior,
    empty_vggt_diag,
    estimate_sim3_camera_centers,
    extract_elevation_grid_planar_modes,
    extract_vggt_wall_axes,
    occupancy_frame_from_vio,
)
from app.services.layout_mdl import (
    OrientedRayBundle,
    _eval_continuous_kde_1d,
    _irls_huber_1d_lidar,
    _pou_cell_weights_3d,
    _solve_bayesian_4wall_rectangle_bounds,
    _solve_bayesian_4wall_side,
    _weighted_median_1d,
    _weighted_quantile_1d,
    compute_scale_invariant_polygon_mdl_bic,
    smooth_rational_carve_penalty,
    solve_exact_l_shape_step_vertex,
    validate_polygon_candidate_3d_mdl,
)

logger = logging.getLogger(__name__)

GRAVITY_NORM_EPS = 1e-6
GRAVITY_ALIGN_DEG = 2.0
CLASSIFY_WALL_MAX_DEG = 30.0
CLASSIFY_HORIZ_MAX_DEG = 30.0
FLOOR_LEVELED_MAX_TILT_DEG = 3.0
FLOOR_PRE_RANSAC_BELOW_MODE_M = 0.05
FLOOR_MODE_BIN_M = 0.01
RANSAC_DISTANCE_THRESHOLD = 0.05
RANSAC_N = 3
RANSAC_NUM_ITERATIONS = 1000
RANSAC_MIN_INLIERS = 30
RANSAC_MIN_REMAINING = 50
MAX_RANSAC_PLANES = 20
LAMBDA_GRAVITY_PER_INLIER = (RANSAC_DISTANCE_THRESHOLD ** 2) / (
    np.sin(np.radians(GRAVITY_ALIGN_DEG)) ** 2
)
LINE_DET_EPS = 1e-4
PLANE3_DET_EPS = 1e-6
SNAP_VERTEX_EPS = 0.02
MIN_POLYGON_AREA_M2 = 0.10
DEFAULT_WALL_THICKNESS_M = 0.15
HEIGHT_SPAN_MIN_M = 0.10
DEFAULT_HEIGHT_M = 2.70
MESH_SAMPLE_POINTS = 300000
STAT_NB_NEIGHBORS = 20
STAT_STD_RATIO = 2.0
FLOOR_P_LOW = 2
FLOOR_P_HIGH = 20
FLOOR_RANSAC_DIST_M = 0.035
SUBSURFACE_MARGIN_M = 0.03
HEIGHT_PERCENTILE = 98
CEILING_BULK_PERCENTILE = 90
CEILING_PEAK_SLACK_M = 0.05
CEILING_RANSAC_GATE_M = 0.06
CEILING_HARVEST_BELOW_M = 0.10
CEILING_WALL_BAND_LO_M = 1.0
CEILING_WALL_BAND_HI_M = 1.8
CEILING_DROP_FRAC = 0.58
CEILING_PEAK_NEAR_CLIFF_M = 0.08
CEILING_CLIFF_WALL_FRAC = 0.15
CEILING_RECOVERY_FRAC = 1.5
CEILING_RECOVERY_WINDOW_M = 0.20
VERTEX_DECIMALS = 3
AXIS_CLOSURE_M = 0.001
MERGE_NORMAL_DEG = 10.0
MERGE_NORMAL_DOT_MIN = float(np.cos(np.radians(MERGE_NORMAL_DEG)))
MERGE_OFFSET_M = 0.05
TANGENT_AXIS_DOT_MAX = 0.9
G_WORK = np.array([0.0, 0.0, -1.0])
G_ARCORE_WORLD = np.array([0.0, -9.80665, 0.0], dtype=np.float64)
MANHATTAN_ASSIGN_MAX_DEG = 25.0
MANHATTAN_ASSIGN_DOT_MIN = float(np.cos(np.radians(MANHATTAN_ASSIGN_MAX_DEG)))
MANHATTAN_MIN_SPAN_M = 0.05
MANHATTAN_FURNITURE_SPAN_RATIO = 0.5
MAX_STANDOFF_M = 0.65
OCC_OUTER_BIN_M = 0.05
OCC_OUTER_MIN_FRAC = 0.12
OCC_OUTER_MIN_COUNT = 80
OCC_INNER_TO_OUTER_M = 0.12
OCC_THICK_SLAB_M = 0.30
WALK_ENTERED_MARGIN_M = 0.30
MIRROR_MIN_POS_DIST_M = 0.30
MIRROR_TAIL_ABS_M = 0.20
MIRROR_TAIL_REL = 0.15



def is_usable_gravity(g: np.ndarray | None) -> bool:
    if g is None:
        return False
    try:
        arr = np.asarray(g, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return False
    if arr.size != 3:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return float(np.linalg.norm(arr)) >= GRAVITY_NORM_EPS


def gravity_from_vio_df(df: pd.DataFrame | None) -> np.ndarray | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    required = ("grav_x", "grav_y", "grav_z")
    if any(col not in df.columns for col in required):
        return None
    try:
        row = df.iloc[0]
        g = np.array(
            [float(row["grav_x"]), float(row["grav_y"]), float(row["grav_z"])],
            dtype=float,
        )
    except (TypeError, ValueError):
        return None
    if not is_usable_gravity(g):
        return None
    return g


def resolve_gravity_vector(
    pose_df: pd.DataFrame | str | os.PathLike | None,
    source: str | None = None,
) -> np.ndarray | None:
    if isinstance(pose_df, (str, os.PathLike)) and os.path.isdir(str(pose_df)):
        try:
            from app.pipeline.runner import load_pose_table_for_tsdf

            pose_df = load_pose_table_for_tsdf(str(pose_df))
        except Exception:
            pose_df = None
    if source is None or source == "":
        if not isinstance(pose_df, pd.DataFrame):
            source = "unknown"
        else:
            source = pose_df.attrs.get("pose_source", "unknown")
    source = str(source)
    if source == "arcore_odometry":
        return G_ARCORE_WORLD.copy()
    if source == "server_vio":
        return gravity_from_vio_df(pose_df)
    return gravity_from_vio_df(pose_df)


def empty_layout(gravity: np.ndarray | None) -> dict:
    if gravity is None:
        gravity_vector = [0.0, 0.0, 0.0]
    else:
        try:
            arr = np.asarray(gravity, dtype=float).reshape(-1)
            if arr.size == 3:
                gravity_vector = arr.tolist()
            else:
                padded = np.zeros(3, dtype=float)
                n = min(3, int(arr.size))
                if n:
                    padded[:n] = arr[:n]
                gravity_vector = padded.tolist()
        except (TypeError, ValueError):
            gravity_vector = [0.0, 0.0, 0.0]
    return {
        "vertices": {},
        "walls": [],
        "portals": [],
        "floor": None,
        "ceiling": None,
        "gravity_vector": gravity_vector,
    }


def align_rotation(g_hat: np.ndarray) -> np.ndarray:
    g_hat = np.asarray(g_hat, dtype=float).reshape(3)
    nrm = np.linalg.norm(g_hat)
    if nrm < GRAVITY_NORM_EPS:
        return np.eye(3)
    g_hat = g_hat / nrm
    z_target = G_WORK
    cos_angle = float(np.dot(g_hat, z_target))
    if abs(cos_angle - 1.0) < 1e-6:
        return np.eye(3)
    if abs(cos_angle + 1.0) < 1e-6:
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        )
    axis = np.cross(g_hat, z_target)
    axis = axis / np.linalg.norm(axis)
    angle = float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    kx, ky, kz = axis
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def extract_ransac_planes(pcd: o3d.geometry.PointCloud) -> list[dict]:
    o3d.utility.random.seed(42)
    planes: list[dict] = []
    work = o3d.geometry.PointCloud(pcd)
    n_total = len(work.points)
    min_rem = min(RANSAC_MIN_REMAINING, max(12, int(0.02 * n_total)))
    min_inl = min(RANSAC_MIN_INLIERS, max(8, int(0.01 * n_total)))
    for _ in range(MAX_RANSAC_PLANES):
        if len(work.points) < min_rem:
            break
        model, inliers = work.segment_plane(
            distance_threshold=RANSAC_DISTANCE_THRESHOLD,
            ransac_n=RANSAC_N,
            num_iterations=RANSAC_NUM_ITERATIONS,
        )
        if len(inliers) < min_inl:
            break
        inlier_pts = np.asarray(work.select_by_index(inliers).points, dtype=float)
        a, b, c, d = [float(v) for v in model]
        n = np.array([a, b, c], dtype=float)
        n_norm = float(np.linalg.norm(n))
        if n_norm < GRAVITY_NORM_EPS:
            work = work.select_by_index(inliers, invert=True)
            continue
        n = n / n_norm
        d = d / n_norm
        planes.append(
            {
                "n": n,
                "d": float(d),
                "inliers": inlier_pts,
                "inlier_count": int(len(inliers)),
            }
        )
        work = work.select_by_index(inliers, invert=True)
    return planes


def _unique_inliers(pts: np.ndarray) -> np.ndarray:
    rounded = np.round(np.asarray(pts, dtype=float), 6)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    return np.asarray(pts, dtype=float)[np.sort(idx)]


def _planes_similar(a: dict, b: dict) -> bool:
    ni = np.asarray(a["n"], dtype=float)
    nj = np.asarray(b["n"], dtype=float)
    dot = float(np.clip(np.dot(ni, nj), -1.0, 1.0))
    if abs(dot) <= MERGE_NORMAL_DOT_MIN:
        return False
    s = 1.0 if dot >= 0.0 else -1.0
    return abs(float(a["d"]) - s * float(b["d"])) < MERGE_OFFSET_M


def merge_similar_planes(planes: list[dict]) -> list[dict]:
    if not planes:
        return []
    order = sorted(range(len(planes)), key=lambda i: planes[i]["inlier_count"], reverse=True)
    used = [False] * len(planes)
    out: list[dict] = []
    for i in order:
        if used[i]:
            continue
        acc = {
            "n": np.asarray(planes[i]["n"], dtype=float).copy(),
            "d": float(planes[i]["d"]),
            "inliers": np.asarray(planes[i]["inliers"], dtype=float).copy(),
            "inlier_count": int(planes[i]["inlier_count"]),
        }
        used[i] = True
        for j in order:
            if used[j]:
                continue
            if not _planes_similar(acc, planes[j]):
                continue
            acc["inliers"] = _unique_inliers(
                np.vstack([acc["inliers"], planes[j]["inliers"]])
            )
            acc["inlier_count"] = int(len(acc["inliers"]))
            used[j] = True
        out.append(acc)
    return out


def _centroid(pl: dict) -> np.ndarray:
    return np.mean(np.asarray(pl["inliers"], dtype=float), axis=0)


def classify_planes(
    planes: list[dict], g_hat: np.ndarray, z_med: float
) -> tuple[list[dict], dict | None, dict | None]:
    g_hat = np.asarray(g_hat, dtype=float).reshape(3)
    g_nrm = np.linalg.norm(g_hat)
    if g_nrm < GRAVITY_NORM_EPS:
        g_hat = G_WORK.copy()
    else:
        g_hat = g_hat / g_nrm
    sin_wall = float(np.sin(np.radians(CLASSIFY_WALL_MAX_DEG)))
    cos_horiz = float(np.cos(np.radians(CLASSIFY_HORIZ_MAX_DEG)))
    walls: list[dict] = []
    horizontals: list[dict] = []
    for pl in planes:
        n = np.asarray(pl["n"], dtype=float)
        n = n / np.linalg.norm(n)
        mag = abs(float(np.dot(n, g_hat)))
        item = {**pl, "n": n}
        if mag < sin_wall:
            walls.append(item)
        elif mag > cos_horiz:
            horizontals.append(item)
    floor = None
    ceiling = None
    below = [h for h in horizontals if float(_centroid(h)[2]) < z_med]
    above = [h for h in horizontals if float(_centroid(h)[2]) >= z_med]
    if below:
        floor = max(below, key=lambda p: p["inlier_count"])
    if above:
        ceiling = max(above, key=lambda p: p["inlier_count"])
    return walls, floor, ceiling


def _tangent_basis(n0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ez = np.array([0.0, 0.0, 1.0])
    ex = np.array([1.0, 0.0, 0.0])
    axis = ez if abs(float(np.dot(n0, ez))) < TANGENT_AXIS_DOT_MAX else ex
    b1 = np.cross(n0, axis)
    b1_n = np.linalg.norm(b1)
    if b1_n < GRAVITY_NORM_EPS:
        axis = np.array([0.0, 1.0, 0.0])
        b1 = np.cross(n0, axis)
        b1_n = np.linalg.norm(b1)
    b1 = b1 / b1_n
    b2 = np.cross(n0, b1)
    b2 = b2 / np.linalg.norm(b2)
    return b1, b2


def refine_plane_lm(
    n0: np.ndarray,
    d0: float,
    inliers: np.ndarray,
    g_hat: np.ndarray,
    kind: str,
    lambda_n: float,
) -> tuple[np.ndarray, float]:
    try:
        n0_arr = np.asarray(n0, dtype=float).reshape(3)
        n0_n = np.linalg.norm(n0_arr)
        if n0_n < GRAVITY_NORM_EPS:
            return n0, float(d0)
        n0_arr = n0_arr / n0_n
        pts = np.asarray(inliers, dtype=float).reshape(-1, 3)
        if pts.shape[0] < 1:
            return n0, float(d0)
        g_hat_arr = np.asarray(g_hat, dtype=float).reshape(3)
        g_n = np.linalg.norm(g_hat_arr)
        g_hat_arr = g_hat_arr / g_n if g_n >= GRAVITY_NORM_EPS else G_WORK.copy()
        b1, b2 = _tangent_basis(n0_arr)

        def residual(x: np.ndarray) -> np.ndarray:
            n_un = n0_arr + b1 * x[0] + b2 * x[1]
            n_n = np.linalg.norm(n_un)
            if n_n < GRAVITY_NORM_EPS:
                n = n0_arr
            else:
                n = n_un / n_n
            r_pts = pts @ n + x[2]
            if lambda_n <= 0.0:
                return r_pts
            sqrt_l = np.sqrt(float(lambda_n))
            if kind == "wall":
                return np.concatenate([r_pts, [sqrt_l * float(np.dot(n, g_hat_arr))]])
            return np.concatenate([r_pts, sqrt_l * np.cross(n, g_hat_arr)])

        sol = least_squares(
            residual, x0=np.array([0.0, 0.0, float(d0)]), method="lm"
        )
        if not np.all(np.isfinite(sol.x)):
            return n0, float(d0)
        n_un = n0_arr + b1 * sol.x[0] + b2 * sol.x[1]
        n_n = np.linalg.norm(n_un)
        if n_n < GRAVITY_NORM_EPS:
            return n0, float(d0)
        n = n_un / n_n
        d = float(sol.x[2])
        if not np.all(np.isfinite(n)) or not np.isfinite(d):
            return n0, float(d0)
        return n, d
    except Exception:
        return n0, float(d0)


def intersect_lines_2d(
    a1: float, b1: float, d1: float, a2: float, b2: float, d2: float
) -> np.ndarray | None:
    det = a1 * b2 - a2 * b1
    if abs(det) < LINE_DET_EPS:
        return None
    x = (b1 * d2 - b2 * d1) / det
    y = (a2 * d1 - a1 * d2) / det
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return np.array([float(x), float(y)], dtype=float)


PLANE_SNAP_MAX_M = 0.08
NGON_IOU_GAIN_MIN = 0.05
NGON_TRAJ_CLEARANCE_M = 0.05


def _has_oblique_edge(pts: np.ndarray) -> bool:
    arr = np.asarray(pts, dtype=float).reshape(-1, 2)
    n = len(arr)
    for i in range(n):
        d = arr[(i + 1) % n] - arr[i]
        deg = float(np.degrees(np.arctan2(d[1], d[0]))) % 180.0
        if deg < 0.0:
            deg += 180.0
        d0 = min(deg, 180.0 - deg)
        d90 = abs(deg - 90.0)
        if d0 > 15.0 and d90 > 15.0:
            return True
    return False


def fit_heading_polygon(
    points_xy: np.ndarray,
    walls: list[dict] | None = None,
    trajectory: np.ndarray | None = None,
) -> np.ndarray | None:
    pts = np.asarray(points_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return None
    filled, x_min, y_min, resolution = filled_cavity_mask(pts[:, :2], trajectory=trajectory)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    for eps in [2.0, 1.5, 2.5]:
        approx = cv2.approxPolyDP(cnt, eps, closed=True).reshape(-1, 2)
        n = len(approx)
        if n < 4 or n > MAX_NGON_VERTICES:
            continue
        verts = np.array(
            [[x_min + float(p[0]) * resolution, y_min + float(p[1]) * resolution] for p in approx],
            dtype=float,
        )
        diffs = [verts[(i + 1) % n] - verts[i] for i in range(n)]
        lengths = [float(np.hypot(d[0], d[1])) for d in diffs]
        if any(L < AXIS_CLOSURE_M for L in lengths):
            continue
        has_chamfer_or_obl = False
        for i in range(n):
            deg = float(np.degrees(np.arctan2(diffs[i][1], diffs[i][0])))
            kind, class_deg = classify_heading(deg, lengths[i])
            if kind == "obl" or (kind == "class" and class_deg in (45.0, 135.0)):
                has_chamfer_or_obl = True
                break
        if not has_chamfer_or_obl:
            continue
        cand = verts
        if walls:
            cand = snap_edges_to_planes(cand, walls)
        cand = close_polygon_xy(cand)
        if cand is None:
            continue
        if len(cand) < 4 or len(cand) > MAX_NGON_VERTICES:
            continue
        try:
            raw_poly = ShapelyPolygon(cand)
            geom = raw_poly
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.is_empty or geom.geom_type != "Polygon":
                continue
            if not raw_poly.is_valid and (
                abs(geom.area - raw_poly.area) / max(geom.area, 1e-6) > 0.02
            ):
                continue
            return np.asarray(cand, dtype=float)
        except Exception:
            continue
    return None


def snap_edges_to_planes(xy: np.ndarray, walls: list[dict]) -> np.ndarray:
    from app.services.occupancy_layout import ORTHO_EDGE_ANGLE_DEG
    from shapely.geometry import Polygon

    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n < 4:
        return pts
    dot_min = float(np.cos(np.radians(ORTHO_EDGE_ANGLE_DEG)))
    lines: list[tuple[float, float, float]] = []
    orig_lines: list[tuple[float, float, float]] = []
    chosen_wall_idx: list[int | None] = []
    chosen_scores: list[float] = []
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        t = q - p
        ln = float(np.hypot(t[0], t[1]))
        if ln < 1e-9:
            nxy = np.array([1.0, 0.0])
        else:
            nxy = np.array([-t[1], t[0]]) / ln
        # intersect_lines_2d solves a*x + b*y + d = 0, so d = -float(n @ point)
        d_occ = -float(nxy @ p)
        orig_line = (float(nxy[0]), float(nxy[1]), d_occ)
        orig_lines.append(orig_line)
        best = None
        best_w_idx = None
        best_score = -1.0
        for w_idx, w in enumerate(walls or []):
            wn = np.asarray(w.get("n", w.get("normal", [0, 0, 1])), dtype=float).reshape(3)
            n2 = wn[:2]
            nrm = float(np.linalg.norm(n2))
            if nrm < 1e-9:
                continue
            n2 = n2 / nrm
            if abs(float(n2 @ nxy)) < dot_min:
                continue
            inliers = np.asarray(w.get("inliers", []), dtype=float)
            if inliers.ndim != 2 or len(inliers) == 0:
                continue
            d_pl = -float(n2 @ inliers[:, :2].mean(axis=0))
            if n2 @ nxy < 0:
                n2 = -n2
                d_pl = -d_pl
            offset = abs(d_pl - d_occ)
            if offset > PLANE_SNAP_MAX_M:
                continue
            span = float(np.ptp(inliers[:, :2] @ np.array([-n2[1], n2[0]])))
            score = float(len(inliers)) * span
            if score > best_score:
                best_score = score
                best = (float(n2[0]), float(n2[1]), d_pl)
                best_w_idx = w_idx
        if best is None:
            lines.append(orig_line)
            chosen_wall_idx.append(None)
            chosen_scores.append(-1.0)
        else:
            lines.append(best)
            chosen_wall_idx.append(best_w_idx)
            chosen_scores.append(best_score)

    # Prevent dual-face collapse on thin partition end-caps: flanking edges (i-1, i+1)
    # must never snap to the same RANSAC plane and must maintain separation >= 0.75 * L_i.
    for i in range(n):
        if not _is_partition_endcap_edge(pts, i):
            continue
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n
        L_i = float(np.hypot(pts[(i + 1) % n, 0] - pts[i, 0], pts[(i + 1) % n, 1] - pts[i, 1]))
        min_sep = 0.75 * L_i

        def _flank_sep(lp: tuple[float, float, float], ln_next: tuple[float, float, float]) -> float:
            ap, bp, dp = lp
            an, bn, dn = ln_next
            dot_pn = ap * an + bp * bn
            return abs(dp - dot_pn * dn)

        same_plane = (
            chosen_wall_idx[prev_idx] is not None
            and chosen_wall_idx[prev_idx] == chosen_wall_idx[next_idx]
        )
        cur_sep = _flank_sep(lines[prev_idx], lines[next_idx])
        if same_plane or cur_sep < min_sep:
            if chosen_scores[prev_idx] >= chosen_scores[next_idx]:
                cand_next = orig_lines[next_idx]
                if _flank_sep(lines[prev_idx], cand_next) >= min_sep:
                    lines[next_idx] = cand_next
                    chosen_wall_idx[next_idx] = None
                else:
                    lines[prev_idx] = orig_lines[prev_idx]
                    lines[next_idx] = orig_lines[next_idx]
                    chosen_wall_idx[prev_idx] = None
                    chosen_wall_idx[next_idx] = None
            else:
                cand_prev = orig_lines[prev_idx]
                if _flank_sep(cand_prev, lines[next_idx]) >= min_sep:
                    lines[prev_idx] = cand_prev
                    chosen_wall_idx[prev_idx] = None
                else:
                    lines[prev_idx] = orig_lines[prev_idx]
                    lines[next_idx] = orig_lines[next_idx]
                    chosen_wall_idx[prev_idx] = None
                    chosen_wall_idx[next_idx] = None

    out = []
    for i in range(n):
        a1, b1, d1 = lines[i]
        a2, b2, d2 = lines[(i + 1) % n]
        hit = intersect_lines_2d(a1, b1, d1, a2, b2, d2)
        if hit is None:
            return pts
        out.append(hit)
    res = np.vstack(out)
    try:
        geom = Polygon(res)
        if not geom.is_valid or geom.geom_type != "Polygon" or geom.is_empty:
            return pts
    except Exception:
        return pts
    return res


def _poly_iou(xy: np.ndarray, cavity) -> float:
    try:
        from shapely.geometry import Polygon as ShapelyPolygon

        p = ShapelyPolygon(np.asarray(xy, dtype=float))
        if not p.is_valid:
            p = p.buffer(0)
        c = cavity
        if not c.is_valid:
            c = c.buffer(0)
        inter = p.intersection(c).area
        union = p.union(c).area
        if union <= 1e-12:
            return 0.0
        return float(inter / union)
    except Exception:
        return 0.0


def _traj_ok(xy: np.ndarray, trajectory: np.ndarray | None) -> bool:
    from shapely.geometry import Point, Polygon as ShapelyPolygon

    if trajectory is None:
        return True
    traj = np.asarray(trajectory, dtype=float)
    if traj.ndim != 2 or len(traj) < 8:
        return True
    p = ShapelyPolygon(np.asarray(xy, dtype=float))
    if not p.is_valid:
        p = p.buffer(0)
    grown = p.buffer(NGON_TRAJ_CLEARANCE_M)
    for row in traj:
        pt = Point(float(row[0]), float(row[1]))
        if not (grown.contains(pt) or grown.touches(pt)):
            return False
    return True


def pick_layout_candidate(
    rect_xy: np.ndarray,
    l_xy: np.ndarray | None,
    ngon_xy: np.ndarray | None,
    cavity,
    trajectory: np.ndarray | None,
    heading_xy: np.ndarray | None = None,
    *,
    pts_3d: np.ndarray | None = None,
    wb_3d: np.ndarray | None = None,
    height_m: float | None = None,
    z_split: float | None = None,
    trajectory_xy: np.ndarray | None = None,
    ray_bundle: OrientedRayBundle | None = None,
) -> np.ndarray:
    winner = np.asarray(rect_xy, dtype=float)
    iou_w = _poly_iou(winner, cavity)
    has_3d_val = (pts_3d is not None and len(pts_3d) >= 50) or (wb_3d is not None and len(wb_3d) >= 50)
    pts_use = pts_3d if (pts_3d is not None and len(pts_3d) >= 50) else wb_3d
    wb_use = wb_3d if (wb_3d is not None and len(wb_3d) >= 50) else pts_3d
    h_use = float(height_m) if (height_m is not None and np.isfinite(height_m)) else DEFAULT_HEIGHT_M
    traj_xy_use = trajectory_xy if trajectory_xy is not None else (
        np.asarray(trajectory, dtype=float)[:, :2]
        if (trajectory is not None and np.asarray(trajectory).ndim == 2 and len(trajectory) > 0)
        else None
    )
    box_lim = None
    if len(winner) >= 4:
        box_lim = (
            float(winner[:, 0].min()),
            float(winner[:, 0].max()),
            float(winner[:, 1].min()),
            float(winner[:, 1].max()),
        )

    mdl_precomp_cav: dict = {}
    if l_xy is not None:
        l_cand = np.asarray(l_xy, dtype=float)
        if _traj_ok(l_cand, trajectory):
            iou_l = _poly_iou(l_cand, cavity)
            if has_3d_val:
                _, mdl_6 = compute_scale_invariant_polygon_mdl_bic(
                    pts_use,
                    l_cand,
                    height_m=h_use,
                    box_limits=box_lim,
                    trajectory_xy=traj_xy_use,
                    z_split=z_split,
                    wb_3d=wb_use,
                    ray_bundle=ray_bundle,
                    return_details=True,
                    _precomp=mdl_precomp_cav,
                )
                if bool(mdl_6.get("accept_m6", False)):
                    winner, iou_w = l_cand, iou_l
            elif iou_l > iou_w:
                winner, iou_w = l_cand, iou_l
    if ngon_xy is not None:
        ngon_cand = np.asarray(ngon_xy, dtype=float)
        if _traj_ok(ngon_cand, trajectory):
            iou_n = _poly_iou(ngon_cand, cavity)
            has_endcap = any(
                _is_partition_endcap_edge(ngon_cand, i) for i in range(len(ngon_cand))
            )
            if has_3d_val and len(ngon_cand) > 4:
                _, mdl_n = compute_scale_invariant_polygon_mdl_bic(
                    pts_use,
                    ngon_cand,
                    height_m=h_use,
                    box_limits=box_lim,
                    trajectory_xy=traj_xy_use,
                    z_split=z_split,
                    wb_3d=wb_use,
                    ray_bundle=ray_bundle,
                    return_details=True,
                    _precomp=mdl_precomp_cav,
                )
                if bool(mdl_n.get("accept_m6", False)) and (has_endcap or iou_n >= iou_w):
                    winner, iou_w = ngon_cand, iou_n
            elif iou_n > iou_w:
                winner, iou_w = ngon_cand, iou_n
    if heading_xy is not None:
        heading_cand = np.asarray(heading_xy, dtype=float)
        if _traj_ok(heading_cand, trajectory):
            iou_h = _poly_iou(heading_cand, cavity)
            if iou_h >= iou_w + NGON_IOU_GAIN_MIN:
                if has_3d_val and len(heading_cand) >= 6:
                    j_w = float(
                        compute_scale_invariant_polygon_mdl_bic(
                            pts_use,
                            winner,
                            height_m=h_use,
                            box_limits=box_lim,
                            trajectory_xy=traj_xy_use,
                            z_split=z_split,
                            wb_3d=wb_use,
                            ray_bundle=ray_bundle,
                            _precomp=mdl_precomp_cav,
                        )
                    )
                    j_h, mdl_h = compute_scale_invariant_polygon_mdl_bic(
                        pts_use,
                        heading_cand,
                        height_m=h_use,
                        box_limits=box_lim,
                        trajectory_xy=traj_xy_use,
                        z_split=z_split,
                        wb_3d=wb_use,
                        ray_bundle=ray_bundle,
                        return_details=True,
                        _precomp=mdl_precomp_cav,
                    )
                    if bool(mdl_h.get("accept_m6", False)) and j_h < j_w:
                        winner = heading_cand
                else:
                    winner = heading_cand
    return winner



def _mean_z(pl: dict | None) -> float | None:
    if pl is None or pl["inliers"] is None or len(pl["inliers"]) == 0:
        return None
    return float(np.mean(np.asarray(pl["inliers"], dtype=float)[:, 2]))


def _wall_height(floor: dict | None, ceiling: dict | None, pcd_z_span: float) -> float:
    zf = _mean_z(floor)
    zc = _mean_z(ceiling)
    if zf is not None and zc is not None:
        h = abs(zc - zf)
    else:
        h = float(pcd_z_span)
    if h < 0.08 or not np.isfinite(h):
        return DEFAULT_HEIGHT_M
    return float(round(h, VERTEX_DECIMALS))


def _orient_walls_inward(walls: list[dict]) -> list[dict]:
    all_pts = np.vstack([np.asarray(w["inliers"], dtype=float)[:, :2] for w in walls])
    c_room = np.mean(all_pts, axis=0)
    out = []
    for w in walls:
        item = {
            "n": np.asarray(w["n"], dtype=float).copy(),
            "d": float(w["d"]),
            "inliers": np.asarray(w["inliers"], dtype=float),
            "inlier_count": int(w.get("inlier_count", len(w["inliers"]))),
        }
        ci = np.mean(item["inliers"][:, :2], axis=0)
        nxy = item["n"][:2]
        if float(nxy @ (c_room - ci)) < 0.0:
            item["n"] = -item["n"]
            item["d"] = -item["d"]
        out.append(item)
    return out


def _intersect_wall_pair(
    w1: dict, w2: dict, floor: dict | None
) -> np.ndarray | None:
    n1 = w1["n"]
    n2 = w2["n"]
    if floor is not None:
        nf = np.asarray(floor["n"], dtype=float)
        a = np.stack([n1, n2, nf], axis=0)
        if abs(float(np.linalg.det(a))) < PLANE3_DET_EPS:
            return None
        try:
            p = np.linalg.solve(a, -np.array([w1["d"], w2["d"], float(floor["d"])]))
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(p)):
            return None
        return np.array([float(p[0]), float(p[1])], dtype=float)
    nxy1 = np.hypot(n1[0], n1[1])
    nxy2 = np.hypot(n2[0], n2[1])
    if nxy1 < GRAVITY_NORM_EPS or nxy2 < GRAVITY_NORM_EPS:
        return None
    return intersect_lines_2d(n1[0], n1[1], w1["d"], n2[0], n2[1], w2["d"])


def horizontal_record(plane: dict | None) -> dict | None:
    if plane is None:
        return None
    inls = np.asarray(plane.get("inliers", []), dtype=float)
    if len(inls) > 0:
        z = float(np.mean(inls[:, 2]))
    else:
        z = float(plane.get("d", 0.0))
    n = np.asarray(plane["n"], dtype=float).reshape(3)
    n = n / np.linalg.norm(n)
    return {
        "normal": n.tolist(),
        "d": float(plane["d"]),
        "inlier_count": int(plane.get("inlier_count", len(inls))),
        "height_meters": z,
    }


def _gravity_output_vector(gravity: np.ndarray | None) -> list[float]:
    if gravity is None:
        return [0.0, 0.0, 0.0]
    return np.asarray(gravity, dtype=float).reshape(3).tolist()


def rotation_to_plus_z(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=float).reshape(3)
    nrm = np.linalg.norm(n)
    if nrm < GRAVITY_NORM_EPS:
        return np.eye(3)
    n = n / nrm
    if n[2] < 0.0:
        n = -n
    target = np.array([0.0, 0.0, 1.0])
    cos_angle = float(np.clip(np.dot(n, target), -1.0, 1.0))
    if abs(cos_angle - 1.0) < 1e-6:
        return np.eye(3)
    if abs(cos_angle + 1.0) < 1e-6:
        return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    axis = np.cross(n, target)
    axis = axis / np.linalg.norm(axis)
    angle = float(np.arccos(cos_angle))
    kx, ky, kz = axis
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _refine_ceiling_z_continuous(z_arr: np.ndarray, z_init: float, scale: float = 1.0) -> float:
    win = z_arr[(z_arr >= z_init - 0.045 * scale) & (z_arr <= z_init + 0.045 * scale)]
    if len(win) >= 5:
        return float(round(_irls_huber_1d_lidar(win, z_init, delta=0.015 * scale), VERTEX_DECIMALS))
    return float(round(z_init, VERTEX_DECIMALS))


def estimate_ceiling_height(z_out: np.ndarray, default_h: float = DEFAULT_HEIGHT_M) -> float:
    if len(z_out) == 0:
        return default_h
    z_min = float(np.min(z_out))
    z_max = float(np.max(z_out))
    if z_max < 0.08:
        return default_h

    z_p98 = float(np.percentile(z_out, 98.0))
    s_z = max(0.05, z_p98 / DEFAULT_HEIGHT_M)
    z_top = min(max(6.0 * s_z, 2.5 * z_p98), float(np.percentile(z_out, 99.8)))
    bin_w = 0.03 * s_z
    min_search_z = max(0.0, z_min)
    n_bins = max(2, int(round((z_top - min_search_z) / max(bin_w, 1e-6))) + 1)
    if n_bins < 5:
        return float(round(z_top, VERTEX_DECIMALS))
    bins = min_search_z + np.arange(n_bins + 1, dtype=float) * bin_w

    counts, edges = np.histogram(z_out, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    kernel = np.array([1, 2, 4, 2, 1], dtype=float) / 10.0
    smoothed = np.convolve(counts, kernel, mode="same")
    max_c = float(np.max(smoothed)) if len(smoothed) else 0.0
    if max_c <= 0.0:
        return float(round(z_top, VERTEX_DECIMALS))

    wall_band_lo = CEILING_WALL_BAND_LO_M * s_z
    wall_band_hi = CEILING_WALL_BAND_HI_M * s_z
    rec_win = CEILING_RECOVERY_WINDOW_M * s_z
    near_cliff = CEILING_PEAK_NEAR_CLIFF_M * s_z

    mid_mask = (centers >= wall_band_lo) & (centers <= wall_band_hi)
    rho_wall = float(np.median(smoothed[mid_mask])) if np.any(mid_mask) else 0.0

    peak_min = (
        min(0.4 * max_c, max(0.25 * max_c, 2.5 * rho_wall))
        if rho_wall > 0.0
        else 0.4 * max_c
    )
    peaks = [
        i
        for i in range(1, len(smoothed) - 1)
        if smoothed[i] >= smoothed[i - 1]
        and smoothed[i] >= smoothed[i + 1]
        and smoothed[i] >= peak_min
    ]

    cliff_z = None
    if rho_wall >= CEILING_CLIFF_WALL_FRAC * max_c:
        thresh = CEILING_DROP_FRAC * rho_wall
        recover_thresh = CEILING_RECOVERY_FRAC * rho_wall
        seen_wall = False
        for i, (cz, rho) in enumerate(zip(centers, smoothed)):
            if cz < wall_band_hi:
                continue
            if rho >= 0.85 * rho_wall:
                seen_wall = True
            if not (seen_wall and rho < thresh):
                continue
            lookahead = smoothed[i : min(len(smoothed), i + 4)]
            if len(lookahead) >= 2 and float(np.min(lookahead)) > 0.08 * rho_wall:
                continue
            recovered = False
            for cz2, rho2 in zip(centers[i + 1 :], smoothed[i + 1 :]):
                if cz2 > cz + rec_win:
                    break
                if rho2 >= recover_thresh:
                    recovered = True
                    break
            if recovered:
                continue
            cliff_z = float(edges[i])
            break

    if cliff_z is not None:
        near = [
            float(centers[i])
            for i in peaks
            if abs(float(centers[i]) - cliff_z) <= near_cliff
            and float(centers[i]) <= cliff_z + 0.06 * s_z
            and float(smoothed[i]) >= 1.25 * rho_wall
        ]
        if near:
            return _refine_ceiling_z_continuous(z_out, max(near), scale=s_z)
        return _refine_ceiling_z_continuous(z_out, cliff_z, scale=s_z)

    valid_peaks = [i for i in peaks if centers[i] >= wall_band_hi]
    if valid_peaks:
        i = valid_peaks[-1]
        return _refine_ceiling_z_continuous(z_out, float(centers[i]), scale=s_z)
    z_p90 = float(np.percentile(z_out, CEILING_BULK_PERCENTILE))
    if z_p90 >= wall_band_hi:
        return float(round(z_p90, VERTEX_DECIMALS))
    if z_top >= wall_band_hi:
        return float(round(z_top, VERTEX_DECIMALS))
    return default_h


def _extract_ceiling_height_from_dtof(
    session_dir: str | None,
    trajectory: np.ndarray | None,
    gravity: np.ndarray | None,
    level_frame: dict | None,
) -> float | None:
    """Extract physical ceiling height from raw dToF SPAD rays when TSDF mesh is truncated vertically."""
    if not session_dir or not os.path.isdir(session_dir):
        return None
    try:
        from scipy.spatial.transform import Rotation
        from app.services.calibration import (
            probe_session_image_size,
            remap_lidar_zones_to_camera_frame,
            resolve_sensor_to_vio_rotation,
        )
    except ImportError:
        return None

    proc_lidar_path = os.path.join(session_dir, "processed_lidar.csv")
    raw_lidar_path = os.path.join(session_dir, "lidar.csv")
    lidar_path = proc_lidar_path if os.path.isfile(proc_lidar_path) else raw_lidar_path
    if not os.path.isfile(lidar_path):
        return None

    vio_path = os.path.join(session_dir, "processed_vio.csv")
    use_vio = os.path.isfile(vio_path)
    if not use_vio:
        vio_path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(vio_path):
        return None

    try:
        from app.services.calibration import load_processed_lidar_for_tof

        tof_pack = load_processed_lidar_for_tof(session_dir)
    except Exception:
        tof_pack = {}

    try:
        lidar_df = tof_pack.get("df") if isinstance(tof_pack, dict) and tof_pack.get("df") is not None else pd.read_csv(lidar_path)
        vio_df = pd.read_csv(vio_path)
        if lidar_df.empty or vio_df.empty:
            return None

        raw_df = None
        if os.path.isfile(raw_lidar_path) and lidar_path != raw_lidar_path:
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

        if isinstance(tof_pack, dict) and tof_pack.get("T_lidar_camera") is not None and tof_pack.get("rays") is not None:
            T_lc = np.asarray(tof_pack["T_lidar_camera"], dtype=float)
            R_cl = T_lc[:3, :3]
            t_cl = T_lc[:3, 3]
            rays = np.asarray(tof_pack["rays"], dtype=float)
        else:
            if ext_data is None:
                return None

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
                return None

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
                try:
                    from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays
                    rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)
                except Exception:
                    return None

        if rays is None or rays.shape != (64, 3):
            try:
                from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays
                rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)
            except Exception:
                return None

        rot_deg = int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90)) if isinstance(tof_pack, dict) else 90
        manifest_path = os.path.join(session_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    rot_deg = int(json.load(f).get("display_rotation_degrees", rot_deg) or rot_deg)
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
            grav = np.array([0.0, 0.0, -9.80665])

        r_align = align_rotation(grav / np.linalg.norm(grav))

        if use_vio:
            vio_ts = vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            if "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            elif "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64)
            else:
                return None
        else:
            vio_ts = vio_df["timestamp"].to_numpy(dtype=np.float64)
            if len(vio_ts) and float(np.nanmedian(np.abs(vio_ts))) > 1e11:
                vio_ts = vio_ts / 1e9
            if "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64) / 1e9
            elif "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64) / 1e9
            else:
                return None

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
        vio_pos = vio_df[["x", "y", "z"]].to_numpy()
        dz_pgo_arr = (
            pd.to_numeric(vio_df["dz_pgo"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "dz_pgo" in vio_df.columns
            else None
        )
        raw_pos = None
        R_wc_raw_all = None
        raw_vio_path = os.path.join(session_dir, "processed_vio_raw.csv")
        if os.path.isfile(raw_vio_path):
            try:
                raw_vio_df = pd.read_csv(raw_vio_path)
                if len(raw_vio_df) == len(vio_pos) and {"x", "y", "z", "qx", "qy", "qz", "qw"}.issubset(raw_vio_df.columns):
                    raw_pos = raw_vio_df[["x", "y", "z"]].to_numpy(dtype=float)
                    R_wc_raw_all = Rotation.from_quat(
                        raw_vio_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)
                    ).as_matrix()
                    if dz_pgo_arr is not None:
                        z_shift_applied = ((r_align @ (vio_pos - raw_pos).T).T)[:, 2]
                        if (
                            float(np.max(np.abs(dz_pgo_arr))) > 1e-3
                            and float(np.max(np.abs(z_shift_applied - dz_pgo_arr))) < 1e-3
                        ):
                            dz_pgo_arr = None
            except Exception:
                raw_pos = None
                R_wc_raw_all = None
        vio_quat = vio_df[["qx", "qy", "qz", "qw"]].to_numpy()
        R_wc_all = Rotation.from_quat(vio_quat).as_matrix()
        img_w, img_h = probe_session_image_size(session_dir=session_dir, default_size=(640, 480))
        pose_src = "server_vio" if use_vio else None
        session_R_dc = resolve_sensor_to_vio_rotation(
            rot_deg, img_w, img_h, R_wc_all, grav, pose_source=pose_src
        )

        rays_pinhole = rays / np.maximum(np.abs(rays[:, 2:3]), 1e-6)
        rays_unit = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)

        floor_s5 = []
        ceil_s5 = []
        floor_hits = []
        ceil_hits = []
        n_bins = 5
        floor_s5_bins: list[list[np.ndarray]] = [[] for _ in range(n_bins)]
        ceil_s5_bins: list[list[np.ndarray]] = [[] for _ in range(n_bins)]
        m_s5_g = (s_arr == 5) & np.isfinite(d_arr) & (d_arr > 1e-3)
        d_med_h = float(np.median(d_arr[m_s5_g])) if np.any(m_s5_g) else 1.25
        s_dtof_h = max(d_med_h / 1.25, 1e-3)
        step = max(1, len(lidar_df) // 1500)
        n_lidar = max(len(lidar_df), 1)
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
            valid = np.isin(s, [5, 9]) & (d > 0.04 * s_dtof_h) & (d < 12.0 * s_dtof_h)
            if not np.any(valid):
                continue
            pts_lidar = rays_pinhole[valid] * d[valid, None]
            pts_cam = (R_cl @ pts_lidar.T).T + t_cl
            pts_world = (R_wc @ pts_cam.T).T + p_wc
            pts_grav = (r_align @ pts_world.T).T
            rel_grav = pts_grav - (r_align @ p_wc)
            z_grav_pgo = (
                pts_grav[:, 2] + float(dz_pgo_arr[idx])
                if dz_pgo_arr is not None
                else pts_grav[:, 2]
            )

            ray_cam = (R_cl @ rays_unit[valid].T).T
            ray_world = (R_wc @ ray_cam.T).T
            ray_grav = (r_align @ ray_world.T).T
            st_valid = s[valid]
            is_s5 = st_valid == 5

            down_s5 = is_s5 & (ray_grav[:, 2] <= -0.75) & (rel_grav[:, 2] <= -0.35 * s_dtof_h)
            up_s5 = is_s5 & (ray_grav[:, 2] >= 0.70) & (rel_grav[:, 2] >= 0.35 * s_dtof_h)
            b_idx = min(n_bins - 1, (i * n_bins) // n_lidar)
            if np.any(down_s5):
                floor_s5.append(z_grav_pgo[down_s5])
                floor_s5_bins[b_idx].append(z_grav_pgo[down_s5])
            if np.any(up_s5):
                ceil_s5.append(z_grav_pgo[up_s5])
                ceil_s5_bins[b_idx].append(z_grav_pgo[up_s5])

            down = (ray_grav[:, 2] <= -0.75) & (rel_grav[:, 2] <= -0.35 * s_dtof_h)
            up = (ray_grav[:, 2] >= 0.70) & (rel_grav[:, 2] >= 0.35 * s_dtof_h)
            if np.any(down):
                floor_hits.append(z_grav_pgo[down])
            if np.any(up):
                ceil_hits.append(z_grav_pgo[up])

        s_ext = 1.0
        if trajectory is not None:
            t_in = np.asarray(trajectory, dtype=float)
            if t_in.ndim == 2 and len(t_in) >= 10 and t_in.shape[1] >= 2 and len(vio_pos) >= 10:
                t_in_xy = (r_align @ t_in[:, :3].T).T[:, :2] if t_in.shape[1] >= 3 else t_in[:, :2]
                sp_in = float(np.max(np.ptp(t_in_xy, axis=0)))
                sp_v = float(np.max(np.ptp((r_align @ vio_pos.T).T[:, :2], axis=0)))
                if sp_v > 0.1 and sp_in > 0.01:
                    ratio_s = sp_in / sp_v
                    if abs(ratio_s - 1.0) > 0.25:
                        s_ext = ratio_s

        def _fit_planar_z_cluster(vals: np.ndarray) -> tuple[float | None, float]:
            if len(vals) < 15:
                return None, 1.0
            vmin, vmax = float(np.percentile(vals, 2.0)), float(np.percentile(vals, 98.0))
            if vmax - vmin <= 1e-4:
                return float(np.median(vals)), 0.0
            g_z = np.linspace(vmin - 0.03 * s_dtof_h, vmax + 0.03 * s_dtof_h, 128)
            kde_z = _eval_continuous_kde_1d(vals, g_z, bandwidth=0.020 * s_dtof_h, window_scale=0.050 * s_dtof_h)
            z_init = float(g_z[int(np.argmax(kde_z))]) if len(kde_z) and np.max(kde_z) > 0 else float(np.median(vals))
            win = vals[np.abs(vals - z_init) <= 0.065 * s_dtof_h]
            if len(win) < 10:
                win = vals
            z_est = _irls_huber_1d_lidar(win, z_init, delta=0.025 * s_dtof_h)
            mad = float(np.median(np.abs(win - z_est))) * 1.4826
            if mad > 0.085 * s_dtof_h:
                return None, mad
            return float(z_est), mad

        # Cancel slow vertical VIO trajectory drift delta_z_VIO(t) by evaluating
        # ceiling-minus-floor separation within synchronous temporal quintiles first.
        h_lo_gate = (CEILING_WALL_BAND_HI_M + 0.30) * min(s_dtof_h, 1.0)
        h_hi_gate = 6.0 * max(s_dtof_h, 1.0)
        bin_heights: list[float] = []
        for b_idx in range(n_bins):
            fb = np.concatenate(floor_s5_bins[b_idx]) if floor_s5_bins[b_idx] else np.zeros(0, dtype=float)
            cb = np.concatenate(ceil_s5_bins[b_idx]) if ceil_s5_bins[b_idx] else np.zeros(0, dtype=float)
            if len(fb) >= 20 and len(cb) >= 20:
                z_fl_b, _ = _fit_planar_z_cluster(fb)
                z_c_b, _ = _fit_planar_z_cluster(cb)
                if z_fl_b is not None and z_c_b is not None:
                    h_b = float(z_c_b - z_fl_b)
                    if h_lo_gate < h_b <= h_hi_gate:
                        bin_heights.append(h_b)
        if bin_heights:
            z_p = float(np.percentile(bin_heights, 75.0)) * s_ext
            return float(round(z_p, VERTEX_DECIMALS))

        f_s5 = np.concatenate(floor_s5) if floor_s5 else np.zeros(0, dtype=float)
        c_s5 = np.concatenate(ceil_s5) if ceil_s5 else np.zeros(0, dtype=float)
        if len(f_s5) >= 30 and len(c_s5) >= 30:
            z_fl, _ = _fit_planar_z_cluster(f_s5)
            z_c, _ = _fit_planar_z_cluster(c_s5)
            if z_fl is not None and z_c is not None:
                z_p = float(z_c - z_fl)
                if h_lo_gate < z_p <= h_hi_gate:
                    return float(round(z_p * s_ext, VERTEX_DECIMALS))

        if floor_hits and ceil_hits:
            f_all = np.concatenate(floor_hits)
            c_all = np.concatenate(ceil_hits)
            if len(f_all) >= 50 and len(c_all) >= 50:
                z_fl, _ = _fit_planar_z_cluster(f_all)
                z_c, _ = _fit_planar_z_cluster(c_all)
                if z_fl is not None and z_c is not None:
                    z_p = float(z_c - z_fl)
                    if h_lo_gate < z_p <= h_hi_gate:
                        return float(round(z_p * s_ext, VERTEX_DECIMALS))
        return None
    except Exception as exc:
        logger.warning("Failed to extract ceiling height from dToF: %s", exc)
        return None


def _extract_direct_dtof_s5_cloud(
    session_dir: str | None,
    gravity: np.ndarray | None,
    level_frame: dict | None,
    traj_leveled: np.ndarray | None = None,
) -> np.ndarray | None:
    """Project direct status=5 dToF SPAD time-of-flight measurements into the leveled 3D room frame.

    Direct status=5 dToF rays are physical time-of-flight measurements unsmoothed by monocular
    depth completion or 2 cm TSDF voxelization, preserving structural wall depth at room corners
    and upper wall bands above mirrors or thin racks.
    """
    if not session_dir or not os.path.isdir(session_dir):
        return None
    try:
        from scipy.spatial.transform import Rotation
        from app.services.calibration import (
            load_processed_lidar_for_tof,
            probe_session_image_size,
            remap_lidar_zones_to_camera_frame,
            resolve_sensor_to_vio_rotation,
        )
    except ImportError:
        return None

    proc_lidar_path = os.path.join(session_dir, "processed_lidar.csv")
    raw_lidar_path = os.path.join(session_dir, "lidar.csv")
    lidar_path = proc_lidar_path if os.path.isfile(proc_lidar_path) else raw_lidar_path
    if not os.path.isfile(lidar_path):
        return None

    vio_path = os.path.join(session_dir, "processed_vio.csv")
    use_vio = os.path.isfile(vio_path)
    if not use_vio:
        vio_path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(vio_path):
        return None

    try:
        tof_pack = load_processed_lidar_for_tof(session_dir)
    except Exception:
        tof_pack = {}

    try:
        lidar_df = (
            tof_pack.get("df")
            if isinstance(tof_pack, dict) and tof_pack.get("df") is not None
            else pd.read_csv(lidar_path)
        )
        vio_df = pd.read_csv(vio_path)
        if lidar_df.empty or vio_df.empty:
            return None

        raw_df = None
        if os.path.isfile(raw_lidar_path) and lidar_path != raw_lidar_path:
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
                return None
            if "T_lidar_camera" in ext_data:
                T_lc = np.asarray(ext_data["T_lidar_camera"], dtype=float)
                R_cl = T_lc[:3, :3]
                t_cl = T_lc[:3, 3]
            elif "lidar_to_camera" in ext_data:
                R_cl = np.array(
                    ext_data["lidar_to_camera"]["rotation_row_major_3x3"], dtype=float
                ).reshape(3, 3)
                t_cl = np.array(ext_data["lidar_to_camera"]["translation_meters"], dtype=float)
            else:
                return None
            ray_path = os.path.join(session_dir, "processed_lidar_intrinsics.json")
            if os.path.isfile(ray_path):
                with open(ray_path, encoding="utf-8") as f:
                    rays = np.asarray(json.load(f).get("rays", []), dtype=float)
            else:
                from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays
                rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)

        if rays is None or rays.shape != (64, 3):
            from app.services.vio_core.spad_depth_fusion import compute_vl53l8cx_rays
            rays = compute_vl53l8cx_rays(grid_size=8, fov_deg=45.0)

        rot_deg = (
            int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90))
            if isinstance(tof_pack, dict)
            else 90
        )
        manifest_path = os.path.join(session_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    rot_deg = int(json.load(f).get("display_rotation_degrees", rot_deg) or rot_deg)
            except Exception:
                rot_deg = 90

        grav = None
        if gravity is not None and is_usable_gravity(gravity):
            grav = np.asarray(gravity, dtype=float).reshape(3)
        elif isinstance(tof_pack, dict) and tof_pack.get("g_world") is not None:
            grav = np.asarray(tof_pack["g_world"], dtype=float).reshape(3)
        elif ext_grav is not None:
            grav = np.asarray(ext_grav, dtype=float).reshape(3)
        if grav is None:
            grav = np.array([0.0, 0.0, -9.80665])

        r_align = align_rotation(grav / np.linalg.norm(grav))
        R_floor = (
            np.array(level_frame.get("rotation_3x3", np.eye(3)), dtype=float)
            if isinstance(level_frame, dict)
            else np.eye(3)
        )
        t_floor = (
            np.array(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=float)
            if isinstance(level_frame, dict)
            else np.zeros(3)
        )

        if use_vio:
            vio_ts = vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            if "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64)
            elif "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64)
            else:
                return None
        else:
            vio_ts = vio_df["timestamp"].to_numpy(dtype=np.float64)
            if len(vio_ts) and float(np.nanmedian(np.abs(vio_ts))) > 1e11:
                vio_ts = vio_ts / 1e9
            if "mobile_receive_timestamp_nanos" in lidar_df:
                lidar_ts = lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64) / 1e9
            elif "device_timestamp_ns" in lidar_df:
                lidar_ts = lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64) / 1e9
            else:
                return None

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

        rays_pinhole = rays / np.maximum(np.abs(rays[:, 2:3]), 1e-6)
        rays_unit = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
        m_s5_d = (s_arr == 5) & np.isfinite(d_arr) & (d_arr > 1e-3)
        d_med_d = float(np.median(d_arr[m_s5_d])) if np.any(m_s5_d) else 1.25
        s_dtof_d = max(d_med_d / 1.25, 1e-3)
        wall_pts_list = []
        step = max(1, len(lidar_df) // 2500)
        for i in range(0, len(lidar_df), step):
            t = lidar_ts[i]
            if t < vio_ts[0] or t > vio_ts[-1]:
                continue
            idx = int(np.searchsorted(vio_ts, t))
            if idx >= len(vio_ts):
                idx = len(vio_ts) - 1
            elif idx > 0 and abs(vio_ts[idx - 1] - t) < abs(vio_ts[idx] - t):
                idx -= 1
            if use_vio and abs(vio_ts[idx] - t) > 50_000_000:
                continue
            p_wc = vio_pos[idx]
            R_wc = R_wc_all[idx] @ session_R_dc
            d = remap_lidar_zones_to_camera_frame(d_arr[i], rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)
            s = remap_lidar_zones_to_camera_frame(s_arr[i], rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)
            valid = (s == 5) & (d > 0.08 * s_dtof_d) & (d < 10.0 * s_dtof_d)
            if not np.any(valid):
                continue
            ray_cam = (R_cl @ rays_unit[valid].T).T
            ray_world = (R_wc @ ray_cam.T).T
            ray_grav = (r_align @ ray_world.T).T
            # Keep horizontal wall rays (exclude steep floor/ceiling/oblique crown rays)
            wall_ray = np.abs(ray_grav[:, 2]) <= 0.30
            if not np.any(wall_ray):
                continue
            v_idx = np.flatnonzero(valid)[wall_ray]
            pts_lidar = rays_pinhole[v_idx] * d[v_idx, None]
            pts_cam = (R_cl @ pts_lidar.T).T + t_cl
            pts_world = (R_wc @ pts_cam.T).T + p_wc
            pts_grav = (r_align @ pts_world.T).T
            pts_leveled = (pts_grav @ R_floor.T) + t_floor
            ray_leveled = ray_grav[wall_ray] @ R_floor.T
            wall_pts_list.append(np.hstack([pts_leveled, ray_leveled]))

        if not wall_pts_list:
            return None
        s5_out = np.vstack(wall_pts_list)
        if traj_leveled is not None and len(traj_leveled) >= 10 and len(vio_pos) >= 10:
            try:
                from app.services.vio_core.pose_graph_optimizer import _fit_similarity_transform

                p_vio_rot = (r_align @ vio_pos.T).T @ R_floor.T
                t_lvl_2d = np.asarray(traj_leveled[:, :2], dtype=np.float64)
                if len(t_lvl_2d) == len(p_vio_rot):
                    s_tr, R_tr, t_tr = _fit_similarity_transform(p_vio_rot[:, :2], t_lvl_2d)
                    if abs(s_tr - 1.0) > 0.25 or np.linalg.norm(R_tr - np.eye(2)) > 0.05 or np.linalg.norm(t_tr - t_floor[:2]) > 0.50:
                        pts_rot = s5_out[:, :3] - t_floor
                        s5_out[:, :2] = s_tr * (pts_rot[:, :2] @ R_tr.T) + t_tr
                        s5_out[:, 2] = s_tr * pts_rot[:, 2] + t_floor[2]
                        if s5_out.shape[1] >= 5:
                            s5_out[:, 3:5] = s5_out[:, 3:5] @ R_tr.T
                else:
                    sp_in = float(np.max(np.ptp(t_lvl_2d, axis=0)))
                    sp_v = float(np.max(np.ptp(p_vio_rot[:, :2], axis=0)))
                    if sp_v > 0.1 and sp_in > 0.01 and abs(sp_in / sp_v - 1.0) > 0.25:
                        s_tr = sp_in / sp_v
                        pts_rot = s5_out[:, :3] - t_floor
                        s5_out[:, :2] = s_tr * pts_rot[:, :2] + t_floor[:2]
                        s5_out[:, 2] = s_tr * pts_rot[:, 2] + t_floor[2]
            except Exception:
                pass
        return s5_out
    except Exception as exc:
        logger.warning("Failed to extract direct status=5 dToF cloud: %s", exc)
        return None


def prepare_leveled_cloud(
    pcd: o3d.geometry.PointCloud, gravity: np.ndarray | None
) -> tuple[o3d.geometry.PointCloud, float, dict]:
    o3d.utility.random.seed(42)
    _rng = np.random.default_rng(42)
    work = copy.deepcopy(pcd)
    if gravity is None:
        r_align = np.eye(3)
    else:
        g = np.asarray(gravity, dtype=float).reshape(3)
        r_align = align_rotation(g / np.linalg.norm(g))
    work.rotate(r_align, center=(0.0, 0.0, 0.0))
    if len(work.points) >= RANSAC_MIN_REMAINING:
        cleaned, _ = work.remove_statistical_outlier(
            nb_neighbors=STAT_NB_NEIGHBORS, std_ratio=STAT_STD_RATIO
        )
        if len(cleaned.points) >= RANSAC_MIN_REMAINING:
            work = cleaned
    pts = np.asarray(work.points, dtype=float)
    if len(pts) == 0:
        level_frame = {
            "from": "gravity_work",
            "to": "floor_z0",
            "rotation_3x3": np.eye(3).tolist(),
            "translation": [0.0, 0.0, 0.0],
            "floor_tilt_rejected": False,
            "detected_tilt_deg": 0.0,
            "fallback_to_gravity_locked": False,
        }
        return work, DEFAULT_HEIGHT_M, level_frame

    z = pts[:, 2]
    z_span_raw = float(np.percentile(z, 98.0) - np.percentile(z, 2.0))
    s_lvl = max(0.05, z_span_raw / DEFAULT_HEIGHT_M)
    s_tol = s_lvl
    z_p01 = float(np.percentile(z, 1.0))
    z_p25 = float(np.percentile(z, 25.0))
    z_hi = min(z_p25, z_p01 + 0.35 * s_lvl)
    band = pts[(z >= z_p01 - 0.05 * s_tol) & (z <= z_hi)]
    if len(band) < 500:
        z_hi = float(np.percentile(z, 40))
        band = pts[z <= z_hi]
    floor_n = np.array([0.0, 0.0, 1.0])
    z_floor = float(np.percentile(z, 5))
    floor_inliers = band
    detected_tilt_deg = 0.0
    floor_tilt_rejected = False
    cos_floor = float(np.cos(np.radians(FLOOR_LEVELED_MAX_TILT_DEG)))
    z_floor_mode = z_floor
    mode_bin = FLOOR_MODE_BIN_M * s_tol

    if len(band) >= 50:
        z_lo_b = float(band[:, 2].min())
        z_hi_b = float(band[:, 2].max()) + mode_bin
        n_eb = max(2, int(round((z_hi_b - z_lo_b) / max(mode_bin, 1e-6))) + 1)
        edges = z_lo_b + np.arange(n_eb, dtype=float) * mode_bin
        if len(edges) >= 2:
            counts, edges = np.histogram(band[:, 2], bins=edges)
            mode_i = int(np.argmax(counts))
            in_mode = band[(band[:, 2] >= edges[mode_i]) & (band[:, 2] <= edges[mode_i + 1]), 2]
            z_floor_mode = float(np.median(in_mode)) if len(in_mode) else float(0.5 * (edges[mode_i] + edges[mode_i + 1]))
            stage1 = pts[:, 2] >= (z_floor_mode - FLOOR_PRE_RANSAC_BELOW_MODE_M * s_tol)
            idx = np.flatnonzero(stage1)
            if len(idx) == 0:
                level_frame = {
                    "from": "gravity_work",
                    "to": "floor_z0",
                    "rotation_3x3": np.eye(3).tolist(),
                    "translation": [0.0, 0.0, 0.0],
                    "floor_tilt_rejected": True,
                    "detected_tilt_deg": 0.0,
                    "fallback_to_gravity_locked": True,
                }
                return work, DEFAULT_HEIGHT_M, level_frame
            work = work.select_by_index(idx.tolist())
            pts = np.asarray(work.points, dtype=float)
            z = pts[:, 2]
            z_hi = min(
                float(np.percentile(z, 40.0)),
                z_floor_mode + 0.35 * s_lvl,
            )
            band = pts[z <= z_hi]
            if len(band) < 500:
                z_hi = float(np.percentile(z, 40))
                band = pts[z <= z_hi]
            floor_inliers = band
            z_floor = float(np.percentile(z, 5))

    min_fl_pts = min(300, max(30, int(0.05 * len(band))))
    s_band = s_lvl
    if len(band) >= max(50, min_fl_pts):
        if (z_hi - z_floor_mode) > 0.45 * s_band:
            floor_n = np.array([0.0, 0.0, 1.0])
            floor_inliers = band
            detected_tilt_deg = 45.0
            floor_tilt_rejected = True
        else:
            is_compact_band = (z_hi - z_floor_mode) <= 0.22 * s_band
            fl_mask = np.abs(band[:, 2] - z_floor_mode) <= ((0.12 if is_compact_band else 0.08) * s_tol)
            fl = band[fl_mask]
            if len(fl) >= min_fl_pts:
                mp = np.mean(fl, axis=0)
                _, _, vt = np.linalg.svd(fl - mp, full_matrices=False)
                fn = vt[-1]
                if fn[2] < 0.0:
                    fn = -fn
                if not is_compact_band:
                    d_k = -float(np.dot(fn, mp))
                    inls = np.flatnonzero(np.abs(band @ fn + d_k) <= FLOOR_RANSAC_DIST_M * s_tol)
                    if len(inls) >= min_fl_pts:
                        ip = band[inls]
                        mp2 = np.mean(ip, axis=0)
                        _, _, vt2 = np.linalg.svd(ip - mp2, full_matrices=False)
                        fn = vt2[-1]
                        if fn[2] < 0.0:
                            fn = -fn
                tilt_k = float(np.degrees(np.arccos(np.clip(fn[2], -1.0, 1.0))))
                if fn[2] >= cos_floor:
                    d_k = -float(np.dot(fn, mp))
                    inls = np.flatnonzero(np.abs(band @ fn + d_k) <= FLOOR_RANSAC_DIST_M * s_tol)
                    ip = band[inls] if len(inls) >= max(20, min_fl_pts // 3) else fl
                    detected_tilt_deg = tilt_k
                    floor_n = fn
                    floor_inliers = ip
                    z_floor = float(np.mean(floor_inliers[:, 2]))
                    floor_tilt_rejected = False
                else:
                    detected_tilt_deg = tilt_k
                    floor_n = np.array([0.0, 0.0, 1.0])
                    floor_inliers = band
                    floor_tilt_rejected = True
            else:
                floor_n = np.array([0.0, 0.0, 1.0])
                floor_inliers = band
                floor_tilt_rejected = True

    if floor_tilt_rejected:
        R_floor = np.eye(3)
        med_z = float(np.median(band[:, 2])) if len(band) else 0.0
        if med_z - z_floor_mode > 0.15 * s_tol:
            Z0 = float(z_floor_mode)
        else:
            Z0 = med_z
        tz = -float(Z0)
    else:
        R_floor = rotation_to_plus_z(floor_n)
        pts = pts @ R_floor.T
        if len(floor_inliers):
            fi = floor_inliers @ R_floor.T
            fi_z = fi[:, 2]
            if len(fi_z) >= 50 and (float(fi_z.max()) - float(fi_z.min())) > 0.01 * s_tol:
                fine_step = 0.005 * s_tol
                n_fb = max(2, int(round((float(fi_z.max()) - float(fi_z.min())) / max(fine_step, 1e-6))) + 1)
                f_edges = float(fi_z.min()) + np.arange(n_fb, dtype=float) * fine_step
                if len(f_edges) >= 2:
                    f_counts, f_edges = np.histogram(fi_z, bins=f_edges)
                    f_i = int(np.argmax(f_counts))
                    in_f = fi_z[(fi_z >= f_edges[f_i] - fine_step) & (fi_z <= f_edges[f_i + 1] + fine_step)]
                    tz = -float(np.median(in_f)) if len(in_f) else -float(np.median(fi_z))
                else:
                    tz = -float(np.median(fi_z))
            else:
                tz = -float(np.median(fi_z))
        else:
            tz = -float(np.percentile(pts[:, 2], 5)) if len(pts) else 0.0
        floor_inliers = floor_inliers @ R_floor.T if len(floor_inliers) else floor_inliers

    t = np.array([0.0, 0.0, tz])
    pts = pts + t
    keep = pts[:, 2] >= -SUBSURFACE_MARGIN_M * s_tol
    pts = pts[keep]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts)
    if work.has_colors() and len(work.colors) == len(keep) and keep.any():
        cols = np.asarray(work.colors)[keep]
        out.colors = o3d.utility.Vector3dVector(cols)
    if work.has_normals() and len(work.normals) == len(keep) and keep.any():
        nrms = np.asarray(work.normals, dtype=float)[keep]
        if not floor_tilt_rejected:
            nrms = nrms @ R_floor.T
        out.normals = o3d.utility.Vector3dVector(nrms)
    z_out = pts[:, 2] if len(pts) else np.array([0.0])
    h = estimate_ceiling_height(z_out, DEFAULT_HEIGHT_M * s_tol)
    if h < 0.08 or not np.isfinite(h):
        h = DEFAULT_HEIGHT_M * s_tol
    level_frame = {
        "from": "gravity_work",
        "to": "floor_z0",
        "rotation_3x3": R_floor.tolist(),
        "translation": t.tolist(),
        "floor_tilt_rejected": bool(floor_tilt_rejected),
        "detected_tilt_deg": float(detected_tilt_deg),
        "fallback_to_gravity_locked": bool(floor_tilt_rejected),
    }
    return out, float(h), level_frame


def emit_portals(neck_info: dict, floorplan_frame: dict | None) -> list[dict]:
    if not isinstance(neck_info, dict):
        return []
    kind = neck_info.get("neck_kind")
    if kind not in ("open_corridor", "room_connector"):
        return []
    start_xy = neck_info.get("start_xy")
    end_xy = neck_info.get("end_xy")
    if not start_xy or not end_xy or len(start_xy) < 2 or len(end_xy) < 2:
        return []

    s = np.asarray(start_xy, dtype=float)[:2]
    e = np.asarray(end_xy, dtype=float)[:2]
    if floorplan_frame and isinstance(floorplan_frame, dict):
        try:
            rot = np.asarray(floorplan_frame.get("rotation_2x2"), dtype=float)
            trans = np.asarray(floorplan_frame.get("translation_xy"), dtype=float).reshape(2)
            if rot.shape == (2, 2) and np.all(np.isfinite(rot)) and np.all(np.isfinite(trans)):
                s = (rot @ s) + trans
                e = (rot @ e) + trans
        except (TypeError, ValueError):
            pass

    return [
        {
            "id": "P0",
            "kind": kind,
            "start_xy": [float(round(s[0], 3)), float(round(s[1], 3))],
            "end_xy": [float(round(e[0], 3)), float(round(e[1], 3))],
            "width_m": float(round(neck_info.get("neck_width_m", 0.0), 3)),
            "from_room": "primary",
            "to_room": "R1" if kind == "room_connector" else "primary",
        }
    ]


def split_occupancy_neck(
    cavity, neck: dict, traj_leveled: np.ndarray | None = None
) -> tuple[Any, Any] | None:
    """Split cavity along neck cut line into (primary_poly, secondary_poly).

    Returns None if GEOS fails or fewer than 2 valid polygon parts > 1.0 m² are produced.
    """
    try:
        if cavity is None or cavity.is_empty:
            return None
        if not neck.get("start_xy") or not neck.get("end_xy"):
            return None
        s_neck = np.asarray(neck["start_xy"], dtype=float)
        e_neck = np.asarray(neck["end_xy"], dtype=float)
        v = e_neck - s_neck
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 1e-4:
            return None
        u = v / v_norm
        cut_line = ShapelyLineString([s_neck - 0.5 * u, e_neck + 0.5 * u])
        parts = shapely_split(cavity, cut_line)
        polys = [
            p
            for p in getattr(parts, "geoms", [parts])
            if isinstance(p, ShapelyPolygon) and p.area > 1.0
        ]
        if len(polys) < 2:
            return None
        scored = []
        for p in polys:
            t_count = 0
            if traj_leveled is not None and len(traj_leveled):
                t_count = sum(
                    1
                    for pt in traj_leveled
                    if p.contains(ShapelyPoint(pt)) or p.intersects(ShapelyPoint(pt))
                )
            scored.append((p, t_count, p.area))
        scored.sort(key=lambda item: (item[1], item[2]), reverse=True)
        return scored[0][0], scored[1][0]
    except Exception:
        return None


def _layout_from_forced_l_walls(
    forced_wall_positions: list[tuple[np.ndarray, float]],
    height_m: float,
) -> dict:
    try:
        if forced_wall_positions is None or len(forced_wall_positions) != 6:
            return {"vertices": {}, "walls": []}
        lines = []
        for n_xy, pos in forced_wall_positions:
            n_xy = np.asarray(n_xy, dtype=float).reshape(-1)[:2]
            nrm = float(np.linalg.norm(n_xy))
            if nrm < GRAVITY_NORM_EPS:
                return {"vertices": {}, "walls": []}
            n_xy = n_xy / nrm
            lines.append((float(n_xy[0]), float(n_xy[1]), float(-pos)))
        corners = []
        for i in range(6):
            a1, b1, d1 = lines[i]
            a2, b2, d2 = lines[(i + 1) % 6]
            p = intersect_lines_2d(a1, b1, d1, a2, b2, d2)
            if p is None:
                return {"vertices": {}, "walls": []}
            corners.append(p)
        xy = np.stack(corners, axis=0)
        if _signed_shoelace(xy) < 0.0:
            xy = xy[::-1]
        if _has_oblique_edge(xy):
            return {"vertices": {}, "walls": []}
        xy = close_orthogonal_polygon(xy)
        # close_orthogonal_polygon returns an ndarray; verify exactly 6 vertices and no oblique edges
        if xy is None or len(xy) != 6 or _has_oblique_edge(xy):
            return {"vertices": {}, "walls": []}
        vertices = {f"v{i}": [float(xy[i, 0]), float(xy[i, 1])] for i in range(6)}
        walls_out = [
            {
                "wall_index": i,
                "joints": [f"v{i}", f"v{(i + 1) % 6}"],
                "thickness_meters": DEFAULT_WALL_THICKNESS_M,
                "height_meters": float(height_m),
            }
            for i in range(6)
        ]
        return {
            "vertices": vertices,
            "walls": walls_out,
            "mirror_reflection_detected": False,
        }
    except Exception:
        return {"vertices": {}, "walls": []}



def filter_wall_aperture_leakage(
    pcd: o3d.geometry.PointCloud,
    ceiling_height_m: float,
    wall_thickness_tolerance_m: float = 0.15,
    trajectory: np.ndarray | None = None,
    room_area_m2: float | None = None,
) -> o3d.geometry.PointCloud:
    """Filters laser points that penetrated ventilation vents, frosted glass, or open doors.
    Extracts primary wall planes using RANSAC half-space inward bounding without coordinate hardcoding.
    """
    pts = np.asarray(pcd.points, dtype=float)
    if len(pts) < 100:
        return pcd

    # 1. Dynamic architectural height cut
    # Points higher than detected ceiling + tolerance are impossible interior hits (vent leakage)
    s_f = max(0.05, float(ceiling_height_m) / DEFAULT_HEIGHT_M)
    z_cap = max(float(ceiling_height_m), float(np.percentile(pts[:, 2], 99.5))) + 0.10 * s_f
    valid_z = (pts[:, 2] >= -0.15 * s_f) & (pts[:, 2] <= z_cap)
    idx_clean = np.flatnonzero(valid_z)
    if len(idx_clean) < 100:
        return pcd

    pts_clean = pts[idx_clean]

    if not pcd.has_normals() or len(pcd.normals) != len(pts):
        work_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_clean))
        work_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.10 * s_f, max_nn=30)
        )
        normals_clean = np.asarray(work_pcd.normals, dtype=float)
    else:
        normals_clean = np.asarray(pcd.normals, dtype=float)[idx_clean]

    # 2. Extract vertical wall points
    vert_mask = np.abs(normals_clean[:, 2]) < 0.25
    wall_pts = pts_clean[vert_mask]
    if len(wall_pts) < 100:
        z_lo = max(0.50 * s_f, float(np.percentile(pts_clean[:, 2], 10)))
        z_hi = min(float(ceiling_height_m) - 0.20 * s_f, CEILING_WALL_BAND_HI_M * s_f)
        if z_hi > z_lo:
            band_mask = (pts_clean[:, 2] >= z_lo) & (pts_clean[:, 2] <= z_hi)
            wall_pts = pts_clean[band_mask]

    if len(wall_pts) < 50:
        pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_clean))
        if pcd.has_colors() and len(pcd.colors) == len(pts):
            pcd_out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx_clean])
        if pcd.has_normals() and len(pcd.normals) == len(pts):
            pcd_out.normals = o3d.utility.Vector3dVector(normals_clean)
        return pcd_out

    # 3. Trajectory check: require trajectory (only apply in real scans, not synthetic poly tests)
    traj_2d = None
    if trajectory is not None:
        t_arr = np.asarray(trajectory, dtype=float)
        if t_arr.ndim == 2 and t_arr.shape[0] and t_arr.shape[1] >= 2:
            traj_2d = t_arr[:, :2]

    if traj_2d is None or len(traj_2d) < 5:
        pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_clean))
        if pcd.has_colors() and len(pcd.colors) == len(pts):
            pcd_out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx_clean])
        if pcd.has_normals() and len(pcd.normals) == len(pts):
            pcd_out.normals = o3d.utility.Vector3dVector(normals_clean)
        return pcd_out

    # 4. Determine room center in XY
    center_xy = np.median(traj_2d, axis=0)

    # 5. Downsample wall points for efficient, lightweight RANSAC
    if len(wall_pts) > 3000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(wall_pts), 3000, replace=False)
        pts_2d = wall_pts[sample_idx, :2].copy()
    else:
        pts_2d = wall_pts[:, :2].copy()

    # 6. Extract dominant vertical wall planes with RANSAC
    planes = []
    rng = np.random.default_rng(42)
    for _ in range(12):
        if len(pts_2d) < 40:
            break
        best_inls, best_line, best_cnt = None, None, 0
        n_p = len(pts_2d)
        for _ in range(300):
            idx = rng.choice(n_p, 2, replace=False)
            p1, p2 = pts_2d[idx]
            delta = p2 - p1
            length = float(np.hypot(delta[0], delta[1]))
            if length < 0.20 * s_f:
                continue
            n_line = np.array([-delta[1], delta[0]]) / length
            d_line = -float(n_line @ p1)
            dists = np.abs(pts_2d @ n_line + d_line)
            inls = np.flatnonzero(dists < 0.06 * s_f)
            if len(inls) > best_cnt:
                best_cnt, best_line, best_inls = len(inls), (n_line, d_line), inls

        if best_cnt < 35 or best_line is None:
            break

        n_line, d_line = best_line
        inlier_pts = pts_2d[best_inls]
        c_w = np.mean(inlier_pts, axis=0)
        cov = (inlier_pts - c_w).T @ (inlier_pts - c_w)
        _, eigvecs = np.linalg.eigh(cov)
        n_ref = eigvecs[:, 0]
        d_ref = -float(n_ref @ c_w)

        # Orient normal inward toward room centroid
        if np.dot(n_ref, center_xy) + d_ref < 0:
            n_ref = -n_ref
            d_ref = -d_ref

        # Validate that the plane behaves as a room boundary wall (only sparse aperture leakage outside)
        dist_all = pts_clean[:, :2] @ n_ref + d_ref
        n_outside = int(np.count_nonzero(dist_all < -float(wall_thickness_tolerance_m) * s_f))
        if n_outside > min(120, max(10, int(0.005 * len(pts_clean)))):
            pts_2d = np.delete(pts_2d, best_inls, axis=0)
            continue

        u_ref = np.array([-n_ref[1], n_ref[0]])
        t_inls = (inlier_pts - c_w) @ u_ref
        t_min, t_max = float(np.min(t_inls)), float(np.max(t_inls))
        r_inls = inlier_pts @ n_ref + d_ref
        sigma_wall = max(0.025 * s_f, float(np.std(r_inls)), float(np.median(np.abs(r_inls))) * 1.4826)

        planes.append((n_ref, d_ref, c_w, u_ref, t_min, t_max, sigma_wall))
        pts_2d = np.delete(pts_2d, best_inls, axis=0)

    if not planes:
        pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_clean))
        if pcd.has_colors() and len(pcd.colors) == len(pts):
            pcd_out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx_clean])
        if pcd.has_normals() and len(pcd.normals) == len(pts):
            pcd_out.normals = o3d.utility.Vector3dVector(normals_clean)
        return pcd_out

    # 7. Half-space inward bounding pruning within wall lateral spans
    keep_mask = np.ones(len(pts_clean), dtype=bool)
    sub_traj = traj_2d[::max(1, len(traj_2d) // 200)] if (traj_2d is not None and len(traj_2d) > 0) else None

    for n_2d, d, c_w, u_w, t_min, t_max, sigma_wall in planes:
        if sub_traj is not None and len(sub_traj) > 0:
            t_dists = (sub_traj - c_w) @ n_2d
            outside_traj_mask = t_dists < -3.0 * float(sigma_wall)
            n_traj_outside = int(np.count_nonzero(outside_traj_mask))
            frac_traj_outside = n_traj_outside / max(len(sub_traj), 1)
            if n_traj_outside >= 3 or frac_traj_outside >= 0.10:
                continue

        dist = pts_clean[:, :2] @ n_2d + d
        t_pts = (pts_clean[:, :2] - c_w) @ u_w

        outer_tol = float(wall_thickness_tolerance_m) * s_f
        in_lateral = (t_pts >= t_min - 0.25 * s_f) & (t_pts <= t_max + 0.25 * s_f)
        outer = (
            (dist < -outer_tol)
            & in_lateral
        )
        keep_mask &= ~outer

    # Fail-safe check: keep at least 20% of points and at least 100 points
    if np.count_nonzero(keep_mask) < max(100, int(0.20 * len(pts_clean))):
        pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_clean))
        if pcd.has_colors() and len(pcd.colors) == len(pts):
            pcd_out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx_clean])
        if pcd.has_normals() and len(pcd.normals) == len(pts):
            pcd_out.normals = o3d.utility.Vector3dVector(normals_clean)
        return pcd_out

    filtered_pts = pts_clean[keep_mask]
    pcd_out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(filtered_pts))
    if pcd.has_colors() and len(pcd.colors) == len(pts):
        pcd_out.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx_clean][keep_mask])
    if pcd.has_normals() and len(pcd.normals) == len(pts):
        pcd_out.normals = o3d.utility.Vector3dVector(normals_clean[keep_mask])
    return pcd_out


def extract_2d_line_walls(xy_kept: np.ndarray, height_m: float = DEFAULT_HEIGHT_M) -> list[dict]:
    """Runs 2D Line RANSAC on the (x, y) plane with vertical normal n = [a, b, 0.0] (nz = 0).
    Fallback when 3D thin-disc RANSAC degenerates (e.g. Pure LiDAR with insufficient vertical span).
    """
    pts_all = np.asarray(xy_kept, dtype=float)
    if len(pts_all) < 20:
        return []

    pts_2d = pts_all[:, :2].copy()
    if pts_all.shape[1] >= 3:
        pts_3d = pts_all[:, :3].copy()
    else:
        pts_3d = np.column_stack([pts_2d, np.full(len(pts_2d), float(height_m) * 0.5)])

    walls: list[dict] = []
    rng = np.random.default_rng(42)
    active_indices = np.arange(len(pts_2d))

    for _ in range(8):
        if len(active_indices) < 20:
            break
        best_inls, best_line, best_cnt = None, None, 0
        cur_pts = pts_2d[active_indices]
        n_p = len(cur_pts)
        for _ in range(250):
            idx = rng.choice(n_p, 2, replace=False)
            p1, p2 = cur_pts[idx]
            delta = p2 - p1
            length = float(np.hypot(delta[0], delta[1]))
            if length < 0.20:
                continue
            n_line = np.array([-delta[1], delta[0]]) / length
            d_line = -float(n_line @ p1)
            dists = np.abs(cur_pts @ n_line + d_line)
            inls = np.flatnonzero(dists < 0.06)
            if len(inls) > best_cnt:
                best_cnt, best_line, best_inls = len(inls), (n_line, d_line), inls

        if best_cnt < 20 or best_line is None:
            break

        # Refine normal using 2x2 covariance
        inlier_pts = cur_pts[best_inls]
        c_w = np.mean(inlier_pts, axis=0)
        cov = (inlier_pts - c_w).T @ (inlier_pts - c_w)
        eigvals, eigvecs = np.linalg.eigh(cov)
        n_ref = eigvecs[:, 0]
        n_norm = np.linalg.norm(n_ref)
        if n_norm < 1e-12:
            break
        n_ref = n_ref / n_norm
        d_ref = -float(n_ref @ c_w)

        # Refine inliers with refined line
        dists_ref = np.abs(cur_pts @ n_ref + d_ref)
        refined_inls = np.flatnonzero(dists_ref < 0.06)
        if len(refined_inls) >= 15:
            best_inls = refined_inls
            inlier_pts = cur_pts[best_inls]
            c_w = np.mean(inlier_pts, axis=0)
            d_ref = -float(n_ref @ c_w)

        orig_inls = active_indices[best_inls]
        inlier_3d = pts_3d[orig_inls]
        n_3d = np.array([n_ref[0], n_ref[1], 0.0], dtype=float)

        walls.append({
            "n": n_3d,
            "d": float(d_ref),
            "inliers": inlier_3d,
            "inlier_count": len(orig_inls),
        })

        mask_keep = np.ones(len(active_indices), dtype=bool)
        mask_keep[best_inls] = False
        active_indices = active_indices[mask_keep]

    return walls


def _interp_flank_crossing(
    ctrs: np.ndarray,
    cnts: np.ndarray,
    start_idx: int,
    step: int,
    target_cnt: float,
    max_steps: int = 20,
    *,
    stop_at_valley: bool = False,
) -> float:
    k = start_idx
    n = len(cnts)
    steps = 0
    while 0 <= k + step < n and steps < max_steps:
        c0 = float(cnts[k])
        c1 = float(cnts[k + step])
        if c1 < target_cnt:
            denom = c0 - c1
            frac = max(0.0, min(1.0, (c0 - target_cnt) / denom)) if denom > 1e-6 else 0.0
            return float(ctrs[k] + (ctrs[k + step] - ctrs[k]) * frac)
        if stop_at_valley and steps >= 1 and c0 < 0.75 * float(cnts[start_idx]) and c1 > c0:
            if steps >= 2 and abs(c0 - float(cnts[k - step])) <= 0.05 * c0:
                return float(ctrs[k - step])
            return float(ctrs[k])
        k += step
        steps += 1
    return float(ctrs[k])


def separate_foreground_fixtures_from_walls(
    pts: np.ndarray, height_m: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Separate lower-stratum foreground 3D fixtures (toilets, sinks, beds, tables)
    backed by upper-stratum structural walls before fitting 2D room boundary polygons,
    and orthogonally project removed fixture points onto the backing outer wall plane(s)
    so corner wall coverage remains continuous."""
    if pts is None:
        return np.empty((0, 3), dtype=float), np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}
    pts_arr = np.asarray(pts, dtype=float)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 3 or len(pts_arr) < 100:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    finite_mask = np.all(np.isfinite(pts_arr[:, :3]), axis=1)
    if int(np.count_nonzero(finite_mask)) < 100:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    z = pts_arr[:, 2]
    z_fin = z[finite_mask]
    z_floor = float(np.percentile(z_fin, 1.0))
    z_p99 = float(np.percentile(z_fin, 99.0))
    xy_fin = pts_arr[finite_mask, :2]
    sp_98_init = np.maximum(np.percentile(xy_fin, 98.0, axis=0) - np.percentile(xy_fin, 2.0, axis=0), 1e-3)
    L_char = max(1e-3, float(np.sqrt(float(sp_98_init[0]) * float(sp_98_init[1]))))
    z_top = (
        min(float(height_m), z_p99)
        if (height_m is not None and np.isfinite(height_m) and float(height_m) > z_floor + 0.05 * L_char)
        else z_p99
    )
    H_eff = z_top - z_floor
    if H_eff <= 0.08 * min(float(sp_98_init[0]), float(sp_98_init[1])):
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    has_floor_plane = z_floor < 0.04 * H_eff
    z_lo_band = (z_floor + 0.05 * H_eff) if has_floor_plane else (z_floor - 0.02 * H_eff)
    z_hi_band = (z_top - 0.05 * H_eff) if has_floor_plane else (z_top + 0.02 * H_eff)
    band_mask = finite_mask & (z >= z_lo_band) & (z <= z_hi_band)
    if int(np.count_nonzero(band_mask)) < 80:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    up_pre = band_mask & (z >= z_floor + 0.48 * H_eff)
    R_m_2d = np.eye(2, dtype=float)
    if int(np.count_nonzero(up_pre)) >= 80:
        yaw_deg = detect_manhattan_yaw(pts_arr[up_pre, :3], up_axis=2)
        if abs(yaw_deg) > 0.5:
            R_m_2d = yaw_rotation_matrix(2, yaw_deg)[:2, :2].copy()
    xy_rot = pts_arr[:, :2] @ R_m_2d.T

    ref_xy = xy_rot[up_pre] if int(np.count_nonzero(up_pre)) >= 80 else xy_rot[band_mask]
    x_q0, x_q1 = np.percentile(ref_xy[:, 0], [0.5, 99.5])
    y_q0, y_q1 = np.percentile(ref_xy[:, 1], [0.5, 99.5])
    L_ax_ref = np.maximum(np.percentile(ref_xy, 98.0, axis=0) - np.percentile(ref_xy, 2.0, axis=0), 1e-3)
    L_x_ref = float(L_ax_ref[0])
    L_y_ref = float(L_ax_ref[1])
    s_xy = max(1e-3, 0.5 * float(np.sqrt(L_x_ref * L_y_ref)))
    if H_eff <= 0.08 * min(L_x_ref, L_y_ref):
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    in_core = (
        band_mask
        & (xy_rot[:, 0] >= x_q0 - 0.08 * L_x_ref)
        & (xy_rot[:, 0] <= x_q1 + 0.08 * L_x_ref)
        & (xy_rot[:, 1] >= y_q0 - 0.08 * L_y_ref)
        & (xy_rot[:, 1] <= y_q1 + 0.08 * L_y_ref)
    )
    if int(np.count_nonzero(in_core)) < 80:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    core_idx = np.flatnonzero(in_core)
    core_xy = xy_rot[core_idx]
    core_z = z[core_idx]
    minx_g = float(core_xy[:, 0].min()) - 0.04 * s_xy
    maxx_g = float(core_xy[:, 0].max()) + 0.04 * s_xy
    miny_g = float(core_xy[:, 1].min()) - 0.04 * s_xy
    maxy_g = float(core_xy[:, 1].max()) + 0.04 * s_xy
    res = max(1e-4, 0.025 * s_xy)
    nx = int(np.ceil((maxx_g - minx_g) / res)) + 2
    ny = int(np.ceil((maxy_g - miny_g) / res)) + 2
    if nx <= 4 or ny <= 4 or nx > 1200 or ny > 1200:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    gx = np.clip(((core_xy[:, 0] - minx_g) / res).astype(np.int32), 0, nx - 1)
    gy = np.clip(((core_xy[:, 1] - miny_g) / res).astype(np.int32), 0, ny - 1)
    cell_id = gy * nx + gx
    order = np.lexsort((core_z, cell_id))
    cell_sorted = cell_id[order]
    z_sorted = core_z[order]
    u_cells, u_start, u_counts = np.unique(cell_sorted, return_index=True, return_counts=True)
    p90_idx = u_start + np.clip(np.floor(0.90 * (u_counts - 1)).astype(np.int64), 0, u_counts - 1)
    u_z90 = z_sorted[p90_idx]

    # 1D horizontal occupied-area profile A(z) across z in [z_floor + 0.10*H_eff, z_floor + 0.85*H_eff]
    z_prof_grid = np.linspace(z_floor + 0.10 * H_eff, z_floor + 0.85 * H_eff, 26)
    u_z90_valid = u_z90[u_counts >= 2]
    if len(u_z90_valid) < 10:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}
    area_prof = np.array([float(np.count_nonzero(u_z90_valid >= zk)) for zk in z_prof_grid], dtype=float)
    drops = area_prof[:-1] - area_prof[1:]
    z_mids = 0.5 * (z_prof_grid[:-1] + z_prof_grid[1:])
    cand_drop_mask = (z_mids >= z_floor + 0.18 * H_eff) & (z_mids <= z_floor + 0.58 * H_eff)
    if np.any(cand_drop_mask) and float(np.max(drops[cand_drop_mask])) > 0.0:
        cand_indices = np.flatnonzero(cand_drop_mask)
        best_drop_i = int(cand_indices[int(np.argmax(drops[cand_drop_mask]))])
        z_split = float(
            np.clip(
                z_prof_grid[best_drop_i + 1] + 0.05 * H_eff,
                z_floor + 0.38 * H_eff,
                z_floor + 0.60 * H_eff,
            )
        )
    else:
        z_split = float(z_floor + 0.48 * H_eff)

    upper_core_mask = core_z >= z_split
    upper_frac = float(np.count_nonzero(upper_core_mask)) / float(max(1, len(core_z)))
    if upper_frac < 0.08 or int(np.count_nonzero(upper_core_mask)) < 50:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": None}

    up_xy = core_xy[upper_core_mask]

    def _estimate_outer_wall_pair(ax: int) -> tuple[float, float] | None:
        v = up_xy[:, ax]
        v_ortho = up_xy[:, 1 - ax]
        L_ax = float(L_ax_ref[ax])
        L_ortho = float(L_ax_ref[1 - ax])
        vmin, vmax = float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))
        if vmax - vmin < 0.25 * L_ax:
            return None
        g = np.linspace(vmin - 0.04 * L_ax, vmax + 0.04 * L_ax, 140)
        kde = _eval_continuous_kde_1d(v, g, bandwidth=0.012 * L_ax, window_scale=0.03 * L_ax)
        mk = float(np.max(kde)) if len(kde) else 0.0
        if mk <= 0.0:
            return (vmin, vmax)
        ospan_tot = max(float(np.percentile(v_ortho, 95.0) - np.percentile(v_ortho, 5.0)), 0.20 * L_ortho)
        t_med = float(np.median(v))
        pks = [
            i
            for i in range(1, len(kde) - 1)
            if kde[i] >= kde[i - 1] and kde[i] >= kde[i + 1] and kde[i] >= 0.12 * mk
        ]

        def _ospan_at(c: float) -> float:
            sl = v_ortho[np.abs(v - c) <= 0.04 * L_ax]
            if len(sl) < 6:
                return 0.0
            return float(np.percentile(sl, 95.0) - np.percentile(sl, 5.0))

        lo_pks = [i for i in pks if g[i] <= t_med and _ospan_at(float(g[i])) >= 0.30 * ospan_tot]
        hi_pks = [i for i in pks if g[i] >= t_med and _ospan_at(float(g[i])) >= 0.30 * ospan_tot]
        if lo_pks:
            max_lo = max(float(kde[i]) for i in lo_pks)
            cand_lo = [i for i in lo_pks if float(kde[i]) >= 0.35 * max_lo]
            lo_init = float(g[cand_lo[0]])
        else:
            lo_init = vmin
        if hi_pks:
            max_hi = max(float(kde[i]) for i in hi_pks)
            cand_hi = [i for i in hi_pks if float(kde[i]) >= 0.35 * max_hi]
            hi_init = float(g[cand_hi[-1]])
        else:
            hi_init = vmax
        lo_w = v[np.abs(v - lo_init) <= 0.035 * L_ax]
        hi_w = v[np.abs(v - hi_init) <= 0.035 * L_ax]
        lo_c = _irls_huber_1d_lidar(lo_w, lo_init, delta=0.015 * L_ax) if len(lo_w) >= 6 else lo_init
        hi_c = _irls_huber_1d_lidar(hi_w, hi_init, delta=0.015 * L_ax) if len(hi_w) >= 6 else hi_init
        return (float(lo_c), float(hi_c))

    bx_pair = _estimate_outer_wall_pair(0)
    by_pair = _estimate_outer_wall_pair(1)
    if bx_pair is None or by_pair is None:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": z_split}
    x0_up, x1_up = bx_pair
    y0_up, y1_up = by_pair
    span_x = x1_up - x0_up
    span_y = y1_up - y0_up
    if span_x < 0.35 * L_x_ref or span_y < 0.35 * L_y_ref:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": z_split}
    bbox_area = span_x * span_y

    grid_z90 = np.zeros((ny, nx), dtype=float)
    grid_z90[u_cells // nx, u_cells % nx] = u_z90
    grid_low = np.zeros((ny, nx), dtype=np.int32)
    grid_high = np.zeros((ny, nx), dtype=np.int32)
    low_core_m = core_z < z_split
    np.add.at(grid_low, (gy[low_core_m], gx[low_core_m]), 1)
    np.add.at(grid_high, (gy[upper_core_mask], gx[upper_core_mask]), 1)

    wall_tol = 0.022 * s_xy
    xs_centers = minx_g + (np.arange(nx, dtype=float) + 0.5) * res
    ys_centers = miny_g + (np.arange(ny, dtype=float) + 0.5) * res
    XX, YY = np.meshgrid(xs_centers, ys_centers)
    interior_grid_mask = (
        (XX > x0_up + wall_tol)
        & (XX < x1_up - wall_tol)
        & (YY > y0_up + wall_tol)
        & (YY < y1_up - wall_tol)
    )

    low_only = (
        interior_grid_mask
        & (grid_low >= 2)
        & (grid_high <= np.floor(0.20 * grid_low))
        & (grid_z90 < z_split)
    ).astype(np.uint8) * 255

    if int(np.count_nonzero(low_only)) == 0:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": z_split}

    kernel = np.ones((3, 3), dtype=np.uint8)
    low_closed = cv2.morphologyEx(low_only, cv2.MORPH_CLOSE, kernel)
    low_closed = np.where(interior_grid_mask, low_closed, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_closed, connectivity=8)
    if num_labels <= 1:
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": z_split}

    is_interior_pt = (
        (core_xy[:, 0] > x0_up + wall_tol)
        & (core_xy[:, 0] < x1_up - wall_tol)
        & (core_xy[:, 1] > y0_up + wall_tol)
        & (core_xy[:, 1] < y1_up - wall_tol)
    )
    remove_global_mask = np.zeros(len(pts_arr), dtype=bool)
    fixture_global_mask = np.zeros(len(pts_arr), dtype=bool)
    projected_chunks: list[np.ndarray] = []
    rng_proj = np.random.default_rng(0)

    def _wall_has_upper_support(ax_w: int, w_coord: float, t_lo: float, t_hi: float) -> bool:
        if t_hi - t_lo < 0.08 * s_xy:
            return False
        w_band = 0.035 * s_xy
        m_w = (
            (np.abs(up_xy[:, ax_w] - w_coord) <= w_band)
            & (up_xy[:, 1 - ax_w] >= t_lo - 0.03 * s_xy)
            & (up_xy[:, 1 - ax_w] <= t_hi + 0.03 * s_xy)
        )
        cnt = int(np.count_nonzero(m_w))
        if cnt < 10:
            return False
        t_vals = up_xy[m_w, 1 - ax_w]
        t_span = float(np.percentile(t_vals, 90.0) - np.percentile(t_vals, 10.0))
        return t_span >= 0.35 * (t_hi - t_lo)

    for lbl in range(1, num_labels):
        cell_area = float(stats[lbl, cv2.CC_STAT_AREA]) * (res * res)
        if cell_area > 0.35 * bbox_area:
            continue
        comp_core_sel = (labels[gy, gx] == lbl) & low_core_m & is_interior_pt
        if int(np.count_nonzero(comp_core_sel)) < 15:
            continue
        c_xy = core_xy[comp_core_sel]
        cx0, cx1 = float(np.percentile(c_xy[:, 0], 2.0)), float(np.percentile(c_xy[:, 0], 98.0))
        cy0, cy1 = float(np.percentile(c_xy[:, 1], 2.0)), float(np.percentile(c_xy[:, 1], 98.0))
        if (cx1 - cx0) * (cy1 - cy0) > 0.38 * bbox_area:
            continue

        adj_tol = 0.15 * s_xy
        backed_walls: list[tuple[int, float, float, float, float]] = []
        # Check X outer walls (ax_w=0, tangential axis=1)
        if (cx0 - x0_up) <= adj_tol and (cx1 - x0_up) <= 0.55 * span_x:
            t_lo = min(cy0, y0_up if (cy0 - y0_up) <= adj_tol else cy0)
            if _wall_has_upper_support(0, x0_up, t_lo, cy1):
                backed_walls.append((0, x0_up, +1.0, t_lo, cy1))
        if (x1_up - cx1) <= adj_tol and (x1_up - cx0) <= 0.55 * span_x:
            t_hi = max(cy1, y1_up if (y1_up - cy1) <= adj_tol else cy1)
            if _wall_has_upper_support(0, x1_up, cy0, t_hi):
                backed_walls.append((0, x1_up, -1.0, cy0, t_hi))
        # Check Y outer walls (ax_w=1, tangential axis=0)
        if (cy0 - y0_up) <= adj_tol and (cy1 - y0_up) <= 0.55 * span_y:
            t_lo = min(cx0, x0_up if (cx0 - x0_up) <= adj_tol else cx0)
            if _wall_has_upper_support(1, y0_up, t_lo, cx1):
                backed_walls.append((1, y0_up, +1.0, t_lo, cx1))
        if (y1_up - cy1) <= adj_tol and (y1_up - cy0) <= 0.55 * span_y:
            t_hi = max(cx1, x1_up if (x1_up - cx1) <= adj_tol else cx1)
            if _wall_has_upper_support(1, y1_up, cx0, t_hi):
                backed_walls.append((1, y1_up, -1.0, cx0, t_hi))

        if not backed_walls:
            continue

        # Gather all lower-stratum interior points inside component footprint
        box_low_sel = (
            low_core_m
            & is_interior_pt
            & (core_xy[:, 0] >= cx0 - 0.03 * s_xy)
            & (core_xy[:, 0] <= cx1 + 0.03 * s_xy)
            & (core_xy[:, 1] >= cy0 - 0.03 * s_xy)
            & (core_xy[:, 1] <= cy1 + 0.03 * s_xy)
            & ((labels[gy, gx] == lbl) | (grid_z90[gy, gx] < z_split))
        )
        comp_global_idx = core_idx[box_low_sel]
        fixture_global_mask[comp_global_idx] = True
        remove_global_mask[comp_global_idx] = True

        # If corner fixture is backed by two orthogonal walls, also clear junction points on the
        # inward step lines (cx_inward, cy_inward) so 2D projections see zero step-wall artifact
        backed_axes = {bw[0] for bw in backed_walls}
        inward_step_x: float | None = None
        inward_step_y: float | None = None
        if 0 in backed_axes and 1 in backed_axes:
            for ax_w, w_coord, sgn, t_lo, t_hi in backed_walls:
                if ax_w == 0:
                    inward_step_x = cx1 if sgn > 0 else cx0
                else:
                    inward_step_y = cy1 if sgn > 0 else cy0
            step_strip = 0.045 * s_xy
            if inward_step_x is not None and inward_step_y is not None:
                x_wall_c = next(bw[1] for bw in backed_walls if bw[0] == 0)
                y_wall_c = next(bw[1] for bw in backed_walls if bw[0] == 1)
                x_box_lo, x_box_hi = min(x_wall_c, inward_step_x), max(x_wall_c, inward_step_x)
                y_box_lo, y_box_hi = min(y_wall_c, inward_step_y), max(y_wall_c, inward_step_y)
                junc_x_sel = (
                    (np.abs(core_xy[:, 0] - inward_step_x) <= step_strip)
                    & (core_xy[:, 1] >= y_box_lo - 0.03 * s_xy)
                    & (core_xy[:, 1] <= y_box_hi + 0.03 * s_xy)
                    & (np.abs(core_xy[:, 0] - x_wall_c) > wall_tol)
                )
                junc_y_sel = (
                    (np.abs(core_xy[:, 1] - inward_step_y) <= step_strip)
                    & (core_xy[:, 0] >= x_box_lo - 0.03 * s_xy)
                    & (core_xy[:, 0] <= x_box_hi + 0.03 * s_xy)
                    & (np.abs(core_xy[:, 1] - y_wall_c) > wall_tol)
                )
                remove_global_mask[core_idx[junc_x_sel | junc_y_sel]] = True

        # Orthogonally project a downsampled set of fixture points onto each backing outer wall W_k
        comp_pts_rot = core_xy[box_low_sel]
        comp_pts_z = core_z[box_low_sel]
        n_proj = min(len(comp_pts_rot), max(80, len(comp_pts_rot) // 2))
        if n_proj > 0:
            sel_idx = rng_proj.choice(len(comp_pts_rot), size=n_proj, replace=False)
            for ax_w, w_coord, _sgn, t_lo, t_hi in backed_walls:
                p_xy_rot = comp_pts_rot[sel_idx].copy()
                p_xy_rot[:, ax_w] = w_coord + rng_proj.normal(0.0, 0.002 * s_xy, size=n_proj)
                # Spread tangential coordinate evenly across the occluded backing wall segment [t_lo, t_hi]
                t_Avoid = inward_step_x if ax_w == 1 else inward_step_y
                t_samples = rng_proj.uniform(t_lo, t_hi, size=n_proj)
                if t_Avoid is not None:
                    near_step = np.abs(t_samples - t_Avoid) < 0.055 * s_xy
                    if np.any(near_step):
                        n_near = int(np.count_nonzero(near_step))
                        if abs(t_Avoid - t_hi) <= abs(t_Avoid - t_lo):
                            t_samples[near_step] = rng_proj.uniform(
                                t_lo, max(t_lo + 0.02 * s_xy, t_Avoid - 0.06 * s_xy), size=n_near
                            )
                        else:
                            t_samples[near_step] = rng_proj.uniform(
                                min(t_hi - 0.02 * s_xy, t_Avoid + 0.06 * s_xy), t_hi, size=n_near
                            )
                p_xy_rot[:, 1 - ax_w] = t_samples
                p_z = np.clip(
                    comp_pts_z[sel_idx],
                    z_floor + 0.12 * H_eff,
                    z_split - 0.02 * H_eff,
                )
                p_xy_orig = p_xy_rot @ R_m_2d
                proj_3d = np.zeros((n_proj, pts_arr.shape[1]), dtype=pts_arr.dtype)
                proj_3d[:, :2] = p_xy_orig
                proj_3d[:, 2] = p_z
                projected_chunks.append(proj_3d)

    if not np.any(fixture_global_mask):
        return pts_arr, np.empty((0, 3), dtype=float), {"applied": False, "z_split": z_split}

    fixture_pts = pts_arr[fixture_global_mask, :3].copy()
    kept_structural = pts_arr[~remove_global_mask]
    if projected_chunks:
        pts_structural = np.vstack([kept_structural, *projected_chunks])
    else:
        pts_structural = kept_structural

    return (
        pts_structural,
        fixture_pts,
        {
            "applied": True,
            "z_split": float(z_split),
            "num_fixture_points": int(len(fixture_pts)),
            "num_projected_points": int(sum(len(c) for c in projected_chunks)),
        },
    )


def _extract_pure_lidar_topology_wall_hints(
    pts: np.ndarray,
    kept: np.ndarray,
    traj_leveled: np.ndarray | None,
    height_m: float,
    *,
    has_keepouts: bool = False,
    dtof_s5_xyz: np.ndarray | None = None,
    z_split: float | None = None,
    doorway_choke_applied: bool = False,
    foreground_fixture_pts: np.ndarray | None = None,
    ray_bundle: OrientedRayBundle | None = None,
) -> list[WallHint] | None:
    """Extract 4-wall or 6-wall (L-shape) WallHint list from Pure LiDAR + Depthor TSDF cloud."""
    kc = np.asarray(kept, dtype=float)
    if kc.ndim != 2 or len(kc) < 50 or kc.shape[1] < 2:
        return None
    pts_arr = np.asarray(pts, dtype=float) if pts is not None else kc
    fg_arr = (
        np.asarray(foreground_fixture_pts, dtype=float)
        if foreground_fixture_pts is not None
        else None
    )
    z_split_val: float | None = z_split
    if pts_arr.ndim == 2 and pts_arr.shape[1] >= 3 and len(pts_arr) >= 100:
        if z_split_val is None:
            pts_arr, fg_sep, sep_info = separate_foreground_fixtures_from_walls(pts_arr, height_m)
            z_split_val = sep_info.get("z_split")
            if fg_arr is None and len(fg_sep) > 0:
                fg_arr = fg_sep
        wb = slice_wall_band(pts_arr, height_m)
        if len(wb) < 100:
            wb = kc
        wb_bayes = slice_wall_band(pts_arr[:, :3], height_m)
        if len(wb_bayes) < 100:
            wb_bayes = wb
    else:
        wb = kc
        wb_bayes = wb

    dtof_s5_arr = None
    if dtof_s5_xyz is not None:
        s5_tmp = np.asarray(dtof_s5_xyz, dtype=float)
        if s5_tmp.ndim == 2 and s5_tmp.shape[1] >= 3 and len(s5_tmp) >= 8:
            dtof_s5_arr = s5_tmp.copy()

    # Step 1: Align to the 2D Manhattan frame via detect_manhattan_yaw on the wall band
    # when the cloud is tilted in XY (reduces [2, 98] percentile bounding box area by > 8%
    # and increases 1D wall-mode peak concentration by > 25%).
    R_m_applied = np.eye(2, dtype=float)
    if wb.shape[1] >= 3 and len(wb) >= 100:
        yaw_deg = detect_manhattan_yaw(wb, up_axis=2)
        if abs(yaw_deg) > 0.5:
            R_m = yaw_rotation_matrix(2, yaw_deg)
            wb_rot = wb @ R_m.T
            sp0 = np.percentile(wb[:, :2], 98.0, axis=0) - np.percentile(wb[:, :2], 2.0, axis=0)
            sp1 = np.percentile(wb_rot[:, :2], 98.0, axis=0) - np.percentile(wb_rot[:, :2], 2.0, axis=0)
            if (sp1[0] * sp1[1]) < 0.92 * (sp0[0] * sp0[1]):
                pk0 = 0.0
                pk1 = 0.0
                for ax_k in (0, 1):
                    s_pre0 = max(1e-3, float(sp0[ax_k]))
                    v0_k = wb[:, ax_k]
                    g0_k = np.linspace(float(np.percentile(v0_k, 0.5)) - 0.04 * s_pre0, float(np.percentile(v0_k, 99.5)) + 0.04 * s_pre0, 120)
                    kde0_k = _eval_continuous_kde_1d(v0_k, g0_k, bandwidth=0.012 * s_pre0, window_scale=0.03 * s_pre0)
                    pk0 += float(np.max(kde0_k)) * s_pre0 if len(kde0_k) else 0.0
                    s_pre1 = max(1e-3, float(sp1[ax_k]))
                    v1_k = wb_rot[:, ax_k]
                    g1_k = np.linspace(float(np.percentile(v1_k, 0.5)) - 0.04 * s_pre1, float(np.percentile(v1_k, 99.5)) + 0.04 * s_pre1, 120)
                    kde1_k = _eval_continuous_kde_1d(v1_k, g1_k, bandwidth=0.012 * s_pre1, window_scale=0.03 * s_pre1)
                    pk1 += float(np.max(kde1_k)) * s_pre1 if len(kde1_k) else 0.0
                if pk1 > 1.25 * pk0:
                    wb_was_bayes = wb_bayes is wb
                    wb = wb_rot
                    if wb_was_bayes:
                        wb_bayes = wb
                    elif wb_bayes.ndim == 2 and wb_bayes.shape[1] >= 3:
                        wb_bayes = wb_bayes @ R_m.T
                    R_m_applied = R_m[:2, :2].copy()
                    if pts_arr.ndim == 2 and pts_arr.shape[1] >= 3:
                        pts_arr = pts_arr @ R_m.T
                    if dtof_s5_arr is not None:
                        dtof_s5_arr[:, :3] = dtof_s5_arr[:, :3] @ R_m.T
                        if dtof_s5_arr.shape[1] >= 6:
                            dtof_s5_arr[:, 3:6] = dtof_s5_arr[:, 3:6] @ R_m.T
                    if ray_bundle is not None:
                        ray_bundle = ray_bundle.rotated_xy(R_m_applied)
                    if kc.shape[1] >= 3:
                        kc = kc @ R_m.T
                    else:
                        kc = kc @ R_m[:2, :2].T
                    if traj_leveled is not None and len(traj_leveled) > 0:
                        traj_leveled = traj_leveled[:, :2] @ R_m[:2, :2].T

    L_ax_wb = np.maximum(np.percentile(wb[:, :2], 98.0, axis=0) - np.percentile(wb[:, :2], 2.0, axis=0), 1e-3)
    s_xy = max(1e-3, 0.5 * float(np.sqrt(float(L_ax_wb[0]) * float(L_ax_wb[1]))))

    if len(wb) >= 100 and len(kc) >= 50 and wb is not kc:
        if doorway_choke_applied:
            wb_lo_xy = np.min(wb[:, :2], axis=0)
            wb_hi_xy = np.max(wb[:, :2], axis=0)
            kc_lo_xy = np.min(kc[:, :2], axis=0)
            kc_hi_xy = np.max(kc[:, :2], axis=0)
            m_wb_kc = np.ones(len(wb), dtype=bool)
            m_bayes_kc = np.ones(len(wb_bayes), dtype=bool)
            for ax_c in (0, 1):
                s_ax_c = 0.5 * float(L_ax_wb[ax_c])
                if kc_lo_xy[ax_c] - wb_lo_xy[ax_c] > 0.20 * s_ax_c:
                    m_wb_kc &= wb[:, ax_c] >= (kc_lo_xy[ax_c] - 0.02 * s_ax_c)
                    m_bayes_kc &= wb_bayes[:, ax_c] >= (kc_lo_xy[ax_c] - 0.02 * s_ax_c)
                if wb_hi_xy[ax_c] - kc_hi_xy[ax_c] > 0.20 * s_ax_c:
                    m_wb_kc &= wb[:, ax_c] <= (kc_hi_xy[ax_c] + 0.02 * s_ax_c)
                    m_bayes_kc &= wb_bayes[:, ax_c] <= (kc_hi_xy[ax_c] + 0.02 * s_ax_c)
            if not np.all(m_wb_kc) and int(np.count_nonzero(m_wb_kc)) >= 100:
                wb_was_bayes = wb_bayes is wb
                wb = wb[m_wb_kc]
                if wb_was_bayes:
                    wb_bayes = wb
                elif int(np.count_nonzero(m_bayes_kc)) >= 100:
                    wb_bayes = wb_bayes[m_bayes_kc]
                L_ax_wb = np.maximum(np.percentile(wb[:, :2], 98.0, axis=0) - np.percentile(wb[:, :2], 2.0, axis=0), 1e-3)
                s_xy = max(1e-3, 0.5 * float(np.sqrt(float(L_ax_wb[0]) * float(L_ax_wb[1]))))

    # Step 2: Estimate outer bounding box [x0, x1] x [y0, y1] using continuous 1D KDE
    # + IRLS Huber M-estimator along both Manhattan axes.
    def _solve_axis_bounds(ax: int, ortho_bounds: tuple[float, float] | None = None) -> tuple[float, float] | None:
        s_xy = max(1e-4, 0.5 * float(L_ax_wb[ax]))
        s_ortho = max(1e-4, 0.5 * float(L_ax_wb[1 - ax]))
        wb_use = wb
        o_span_cap = None
        if ortho_bounds is not None:
            o_lo, o_hi = ortho_bounds
            o_span = o_hi - o_lo
            wb_o_span = float(np.percentile(wb[:, 1 - ax], 98.0) - np.percentile(wb[:, 1 - ax], 2.0))
            if o_span >= 0.40 * s_ortho and wb_o_span > o_span + 0.35 * s_ortho:
                m_in_o = (wb[:, 1 - ax] >= o_lo - 0.12 * s_ortho) & (wb[:, 1 - ax] <= o_hi + 0.12 * s_ortho)
                if int(np.count_nonzero(m_in_o)) >= 100:
                    wb_use = wb[m_in_o]
                    o_span_cap = o_span

        v_wb = wb_use[:, ax]
        v_ortho = wb_use[:, 1 - ax]
        v_kc_ortho = kc[:, 1 - ax] if len(kc) >= 50 else v_ortho
        ospan_wb = float(np.percentile(v_ortho, 95.0) - np.percentile(v_ortho, 5.0))
        ospan_kc = float(np.percentile(v_kc_ortho, 95.0) - np.percentile(v_kc_ortho, 5.0))
        core_ospan = max(min(ospan_wb, ospan_kc), 0.20 * s_xy)
        if o_span_cap is not None:
            core_ospan = max(min(core_ospan, o_span_cap), 0.20 * s_xy)
        ospan99_wb = float(np.percentile(v_ortho, 99.0) - np.percentile(v_ortho, 1.0))
        ospan99_kc = float(np.percentile(v_kc_ortho, 99.0) - np.percentile(v_kc_ortho, 1.0))
        core_ospan_99 = max(min(ospan99_wb, ospan99_kc), 0.20 * s_xy)
        if o_span_cap is not None:
            core_ospan_99 = max(min(core_ospan_99, o_span_cap), 0.20 * s_xy)
        if traj_leveled is not None and len(traj_leveled) > 0:
            t_med = float(np.median(traj_leveled[:, ax]))
        else:
            t_med = float(np.median(v_wb))

        v_p001 = float(np.percentile(v_wb, 0.1))
        v_p999 = float(np.percentile(v_wb, 99.9))
        v_min = max(float(v_wb.min()), v_p001 - 0.15 * s_xy) if float(v_wb.min()) < v_p001 - 0.50 * s_xy else float(v_wb.min())
        v_max = min(float(v_wb.max()), v_p999 + 0.15 * s_xy) if float(v_wb.max()) > v_p999 + 0.50 * s_xy else float(v_wb.max())
        if v_max - v_min < 0.25 * s_xy:
            return None

        step = 0.005 * s_xy
        n_grid = max(8, int(round((v_max - v_min + 0.08 * s_xy) / max(step, 1e-6))) + 1)
        grid = np.linspace(v_min - 0.04 * s_xy, v_max + 0.04 * s_xy, n_grid)
        if len(grid) < 8:
            return (float(np.percentile(v_wb, 0.5)), float(np.percentile(v_wb, 99.5)))

        kde = _eval_continuous_kde_1d(v_wb, grid, bandwidth=0.0125 * s_xy, window_scale=0.035 * s_xy)
        max_kde = float(np.max(kde)) if len(kde) else 0.0
        if max_kde <= 0.0:
            return (float(np.percentile(v_wb, 0.5)), float(np.percentile(v_wb, 99.5)))

        min_slice_pts = max(8, int(0.00008 * len(v_wb)))
        win_sl = 0.05 * s_xy
        has_z_mid = wb_use.shape[1] >= 3 and int(np.count_nonzero(wb_use[:, 2] <= 0.83 * float(height_m))) >= 100
        z_mid_mask = (wb_use[:, 2] <= 0.83 * float(height_m)) if has_z_mid else None
        kc_use = None
        if len(kc) >= 0.75 * len(wb):
            if ortho_bounds is not None and o_span_cap is not None:
                o_lo, o_hi = ortho_bounds
                m_kc_o = (kc[:, 1 - ax] >= o_lo - 0.12 * s_xy) & (kc[:, 1 - ax] <= o_hi + 0.12 * s_xy)
                if int(np.count_nonzero(m_kc_o)) >= 100:
                    kc_use = kc[m_kc_o]
            else:
                kc_use = kc

        def _ortho_span_at(coord_val: float) -> float:
            m_sl = np.abs(v_wb - coord_val) <= win_sl
            sl = v_ortho[m_sl]
            if len(sl) < min_slice_pts:
                return 0.0
            sp_res = float(np.percentile(sl, 95.0) - np.percentile(sl, 5.0))
            if z_mid_mask is not None:
                sl_mid = v_ortho[m_sl & z_mid_mask]
                if len(sl_mid) >= min_slice_pts:
                    sp_mid = float(np.percentile(sl_mid, 95.0) - np.percentile(sl_mid, 5.0))
                    if len(sl_mid) < 0.65 * len(sl) or sp_mid < 0.50 * sp_res:
                        sp_res = min(sp_res, sp_mid)
            return sp_res

        def _ortho_span_kc(coord_val: float) -> float:
            if kc_use is None:
                return _ortho_span_at(coord_val)
            m_kc = np.abs(kc_use[:, ax] - coord_val) <= win_sl
            sl_kc = kc_use[m_kc, 1 - ax]
            if len(sl_kc) < min_slice_pts:
                return 0.0
            return float(np.percentile(sl_kc, 95.0) - np.percentile(sl_kc, 5.0))

        def _ortho_span_99(coord_val: float) -> float:
            sl = v_ortho[np.abs(v_wb - coord_val) <= win_sl]
            if len(sl) < min_slice_pts:
                return 0.0
            return float(np.percentile(sl, 99.0) - np.percentile(sl, 1.0))

        kde_up = None
        m_up_wb = None
        max_kde_up = 0.0
        if wb_use.shape[1] >= 3 and len(wb_use) >= 120:
            z_wb = wb_use[:, 2]
            z_p01 = float(np.percentile(z_wb, 1.0))
            z_p99 = float(np.percentile(z_wb, 99.0))
            if (z_p99 - z_p01) >= 0.20 * s_xy:
                m_up_cand = z_wb >= (z_p01 + 0.50 * (z_p99 - z_p01))
                if int(np.count_nonzero(m_up_cand)) >= max(80, int(0.08 * len(wb_use))):
                    m_up_wb = m_up_cand
                    kde_up = _eval_continuous_kde_1d(
                        v_wb[m_up_wb], grid, bandwidth=0.010 * s_xy, window_scale=0.025 * s_xy
                    )
                    max_kde_up = float(np.max(kde_up)) if len(kde_up) else 0.0

        pts_z_ref = kc_use if (kc_use is not None and kc_use.shape[1] >= 3 and len(kc_use) >= 120) else (
            kc if (kc.ndim == 2 and kc.shape[1] >= 3 and len(kc) >= 200) else wb_use
        )

        peaks_set = {
            i
            for i in range(1, len(kde) - 1)
            if kde[i] >= kde[i - 1]
            and kde[i] >= kde[i + 1]
            and kde[i] >= 0.08 * max_kde
        }
        if kde_up is not None and max_kde_up > 0.0:
            for i in range(1, len(kde_up) - 1):
                if (
                    kde_up[i] >= kde_up[i - 1]
                    and kde_up[i] >= kde_up[i + 1]
                    and kde_up[i] >= 0.15 * max_kde_up
                    and kde[i] >= 0.04 * max_kde
                ):
                    peaks_set.add(i)
        peaks = sorted(peaks_set)

        def _peak_vertical_fractions(idx_pk: int) -> tuple[float, float, float]:
            if pts_z_ref.shape[1] < 3:
                return 0.33, 0.33, _ortho_span_at(float(grid[idx_pk]))
            v_ref = pts_z_ref[:, ax]
            t_ref = pts_z_ref[:, 1 - ax]
            z_w = pts_z_ref[:, 2]
            z01 = float(np.percentile(z_w, 1.0))
            z99 = float(np.percentile(z_w, 99.0))
            z_sp = z99 - z01
            pk_hw = 0.015 * s_xy
            m_pk = np.abs(v_ref - float(grid[idx_pk])) <= pk_hw
            min_pk_pts = max(20, min(45, len(pts_z_ref) // 60))
            if z_sp < 0.20 * s_xy or int(np.count_nonzero(m_pk)) < min_pk_pts:
                return 0.33, 0.33, _ortho_span_at(float(grid[idx_pk]))
            osp_pk = float(np.percentile(t_ref[m_pk], 95.0) - np.percentile(t_ref[m_pk], 5.0))
            zn_pk = (z_w[m_pk] - z01) / z_sp
            f_mid_pk = float(np.mean((zn_pk >= 0.35) & (zn_pk < 0.68)))
            f_hi_pk = float(np.mean(zn_pk >= 0.68))
            return f_mid_pk, f_hi_pk, osp_pk

        def _is_top_heavy_crown_ghost(idx_cand: int, idx_plumb: int) -> bool:
            if m_up_wb is None or wb_use.shape[1] < 3:
                return False
            z_w = wb_use[:, 2]
            z01 = float(np.percentile(z_w, 1.0))
            z99 = float(np.percentile(z_w, 99.0))
            z_sp = z99 - z01
            if z_sp < 0.20 * s_xy:
                return False
            mc = np.abs(v_wb - float(grid[idx_cand])) <= 0.028 * s_xy
            mp = np.abs(v_wb - float(grid[idx_plumb])) <= 0.028 * s_xy
            min_pk_pts = max(25, min(50, len(wb_use) // 50))
            if int(np.count_nonzero(mc)) >= min_pk_pts and int(np.count_nonzero(mp)) >= min_pk_pts:
                zn_c = (z_w[mc] - z01) / z_sp
                zn_p = (z_w[mp] - z01) / z_sp
                f_mid_c = float(np.mean((zn_c >= 0.35) & (zn_c < 0.68)))
                f_hi_c = float(np.mean(zn_c >= 0.68))
                f_mid_p = float(np.mean((zn_p >= 0.35) & (zn_p < 0.68)))
                f_hi_p = float(np.mean(zn_p >= 0.68))
                z_med_c = float(np.median(zn_c))
                z_med_p = float(np.median(zn_p))
                if (
                    z_med_c > 0.72
                    and f_hi_c >= 3.0 * max(f_mid_c, 0.01)
                    and 0.35 <= z_med_p <= 0.66
                    and f_mid_p >= 0.20
                ):
                    return True
                osp_c = _ortho_span_at(float(grid[idx_cand]))
                osp_p = _ortho_span_at(float(grid[idx_plumb]))
                if (
                    f_hi_c >= 2.0 * max(f_mid_c, 0.01)
                    and f_mid_p >= max(0.25, 1.05 * f_hi_p)
                    and osp_p >= max(1.03 * osp_c, 0.72 * core_ospan)
                ):
                    return True
            sep_cp = abs(float(grid[idx_cand]) - float(grid[idx_plumb]))
            if 0.025 * s_xy <= sep_cp <= 0.095 * s_xy:
                fm_c_ref, fh_c_ref, osp_c_ref = _peak_vertical_fractions(idx_cand)
                fm_p_ref, fh_p_ref, osp_p_ref = _peak_vertical_fractions(idx_plumb)
                if (
                    osp_c_ref < 0.90 * osp_p_ref
                    and (fh_c_ref / max(fm_c_ref, 0.05)) >= 1.15 * (fh_p_ref / max(fm_p_ref, 0.05))
                    and fm_p_ref >= 0.22
                ):
                    return True
                if (
                    osp_c_ref < 0.75 * osp_p_ref
                    and (fm_c_ref + fh_c_ref) < 0.60 * (fm_p_ref + fh_p_ref)
                    and fm_p_ref >= 0.35
                ):
                    return True
            return False

        def _flare_inward_score(idx_out: int, idx_in: int) -> float:
            sep = abs(float(grid[idx_out]) - float(grid[idx_in]))
            if not (0.030 * s_xy <= sep <= 0.085 * s_xy):
                return 0.0
            osp_in = _ortho_span_at(float(grid[idx_in]))
            if osp_in < 0.72 * core_ospan:
                return 0.0
            if float(kde[idx_in]) < 0.20 * float(kde[idx_out]):
                return 0.0
            f_mid_o, f_hi_o, osp_out_ref = _peak_vertical_fractions(idx_out)
            f_mid_i, f_hi_i, osp_in_ref = _peak_vertical_fractions(idx_in)
            if osp_in_ref < 1.005 * osp_out_ref:
                return 0.0
            # Case A: Outer peak is top-heavy pitch flare while inner peak has stronger mid-wall plumb support
            if (
                f_hi_o >= 1.15 * max(f_mid_o, 0.01)
                and f_mid_i >= max(0.20, 1.02 * f_hi_i)
            ):
                return (f_hi_o / max(f_mid_o, 0.05)) * (f_mid_i / max(f_hi_i, 0.05)) * (osp_in_ref / max(osp_out_ref, 0.05 * s_xy))
            # Case B: Outer peak is a narrower recess/niche where the inner peak has wider orthogonal coverage
            if (
                (
                    osp_out_ref < 0.88 * osp_in_ref
                    and (f_hi_i / max(f_mid_i, 0.05)) <= 0.88 * (f_hi_o / max(f_mid_o, 0.05))
                    and f_mid_i >= 0.18
                )
                or (
                    osp_out_ref < 0.72 * osp_in_ref
                    and f_mid_i >= 0.16
                    and f_hi_i <= 1.10 * max(f_mid_i, 0.01)
                )
            ):
                return 2.0 * (osp_in_ref / max(osp_out_ref, 0.05 * s_xy)) * (f_mid_i / max(f_hi_i, 0.05))
            return 0.0

        span_gate = 0.25 * core_ospan
        lo_peaks = [i for i in peaks if grid[i] <= t_med and _ortho_span_at(float(grid[i])) >= span_gate]
        lo_init = float(np.percentile(v_wb, 1.0))
        ortho_lo_b = float(np.percentile(v_ortho, 0.5))
        ortho_hi_b = float(np.percentile(v_ortho, 99.5))
        has_ortho_span = (ortho_hi_b - ortho_lo_b) >= 0.25 * s_xy

        def _is_unoccluded_structural_wing(idx_cand: int, idx_inner: int) -> bool:
            if m_up_wb is None or not has_ortho_span or idx_cand == idx_inner:
                return False
            sep_ci = abs(float(grid[idx_cand]) - float(grid[idx_inner]))
            if sep_ci < 0.12 * s_xy:
                return False
            m_c = (np.abs(v_wb - float(grid[idx_cand])) <= win_sl) & m_up_wb
            m_i = (np.abs(v_wb - float(grid[idx_inner])) <= win_sl) & m_up_wb
            n_c = int(np.count_nonzero(m_c))
            n_i = int(np.count_nonzero(m_i))
            min_up_pts = max(6, min(20, int(0.012 * int(np.count_nonzero(m_up_wb)))))
            if n_c < min_up_pts or n_i < min_up_pts:
                return False
            n_bins_o = int(
                np.clip(
                    round((ortho_hi_b - ortho_lo_b) / max(0.05 * s_xy, 1e-6)),
                    8,
                    max(8, min(32, min(n_c, n_i) // 2)),
                )
            )
            bins_o = np.linspace(ortho_lo_b, ortho_hi_b, n_bins_o + 1)
            h_c = np.histogram(v_ortho[m_c], bins=bins_o)[0]
            h_i = np.histogram(v_ortho[m_i], bins=bins_o)[0]
            min_bin_c = 1 if n_c < 45 else max(2, int(0.01 * n_c))
            min_bin_i = 1 if n_i < 45 else max(2, int(0.01 * n_i))
            occ_c = h_c >= min_bin_c
            occ_i = h_i >= min_bin_i
            n_occ_c = int(np.count_nonzero(occ_c))
            if n_occ_c == 0 or int(np.count_nonzero(occ_i)) == 0:
                return False
            bw = float(bins_o[1] - bins_o[0])
            min_wing_cov = 0.26 * core_ospan
            if float(n_occ_c) * bw < min_wing_cov:
                return False
            overlap_frac = float(np.count_nonzero(occ_c & occ_i)) / float(n_occ_c)
            if overlap_frac > 0.35:
                return False
            # Reject mid-wall recesses where the inner wall flanks the candidate opening on both sides
            c_idx_arr = np.where(occ_c)[0]
            i_idx_arr = np.where(occ_i)[0]
            n_i_left = int(np.count_nonzero(i_idx_arr < int(np.min(c_idx_arr))))
            n_i_right = int(np.count_nonzero(i_idx_arr > int(np.max(c_idx_arr))))
            if min(n_i_left, n_i_right) >= max(2, int(0.20 * len(i_idx_arr))):
                return False
            # Verify ceiling-stratum continuity on candidate wing and absence of doorway lintel on inner wall
            if pts_z_ref.shape[1] >= 3:
                v_ref = pts_z_ref[:, ax]
                t_ref = pts_z_ref[:, 1 - ax]
                z_ref = pts_z_ref[:, 2]
                z01_r = float(np.percentile(z_ref, 1.0))
                z99_r = float(np.percentile(z_ref, 99.0))
                z_sp_r = z99_r - z01_r
                if z_sp_r >= 0.20 * s_xy:
                    w_ref = 0.035 * s_xy
                    m_c_3d = np.abs(v_ref - float(grid[idx_cand])) <= w_ref
                    if int(np.count_nonzero(m_c_3d)) >= 10:
                        if float(np.percentile(z_ref[m_c_3d], 90.0)) < (z01_r + 0.72 * z_sp_r):
                            return False
                    m_top = z_ref >= (z01_r + 0.72 * z_sp_r)
                    m_i_top = (np.abs(v_ref - float(grid[idx_inner])) <= w_ref) & m_top
                    if int(np.count_nonzero(m_i_top)) >= 8:
                        h_i_top = np.histogram(t_ref[m_i_top], bins=bins_o)[0]
                        occ_i_top = h_i_top >= max(1, int(0.015 * int(np.count_nonzero(m_i_top))))
                        if float(np.count_nonzero(occ_c & occ_i_top)) / float(n_occ_c) > 0.25:
                            return False
            return True

        lo_use_up = False
        if lo_peaks:
            max_lo_kde = max(float(kde[i]) for i in lo_peaks)
            max_lo_up = (
                max((float(kde_up[i]) for i in lo_peaks), default=0.0)
                if kde_up is not None
                else 0.0
            )
            best_lo_idx = max(lo_peaks, key=lambda i: float(kde[i]))
            best_lo_ospan = _ortho_span_at(float(grid[best_lo_idx]))
            best_lo_kc_ospan = _ortho_span_kc(float(grid[best_lo_idx]))
            cand_lo = [
                i
                for i in lo_peaks
                if float(kde[i]) >= 0.45 * max_lo_kde
                or (
                    float(kde[i]) >= 0.35 * max_lo_kde
                    and _ortho_span_at(float(grid[i])) >= min(0.85 * core_ospan, 0.85 * best_lo_ospan)
                    and _ortho_span_kc(float(grid[i])) >= min(0.85 * core_ospan, 0.85 * best_lo_kc_ospan)
                )
                or (
                    kde_up is not None
                    and max_lo_up > 0.0
                    and float(kde_up[i]) >= 0.50 * max_lo_up
                    and _ortho_span_at(float(grid[i])) >= min(0.55 * core_ospan, 0.55 * best_lo_ospan)
                )
                or (
                    kde_up is not None
                    and max_lo_up > 0.0
                    and float(kde_up[i]) >= 0.20 * max_lo_up
                    and float(kde[i]) >= 0.18 * max_lo_kde
                    and _is_unoccluded_structural_wing(i, best_lo_idx)
                )
            ]
            chosen_lo_idx = best_lo_idx
            for idx_c in cand_lo:
                if idx_c >= best_lo_idx:
                    chosen_lo_idx = best_lo_idx
                    break
                if _is_top_heavy_crown_ghost(idx_c, best_lo_idx):
                    continue
                val_slice = kde[idx_c : best_lo_idx + 1]
                min_rel = int(np.argmin(val_slice))
                val_min = float(val_slice[min_rel])
                val_coord = float(grid[idx_c + min_rel])
                cand_ospan = _ortho_span_at(float(grid[idx_c]))
                val_ospan = _ortho_span_at(val_coord)
                is_connected_wing = val_min >= 0.02 * float(kde[idx_c]) and val_ospan >= 0.80 * cand_ospan
                is_upper_dominant = (
                    kde_up is not None
                    and max_lo_up > 0.0
                    and float(kde_up[idx_c]) >= max(0.70 * max_lo_up, float(kde_up[best_lo_idx]))
                    and cand_ospan >= min(0.55 * core_ospan, 0.55 * best_lo_ospan)
                )
                is_wider_structural_wing = (
                    kde_up is not None
                    and max_lo_up > 0.0
                    and float(kde_up[idx_c]) >= 0.20 * max_lo_up
                    and _is_unoccluded_structural_wing(idx_c, best_lo_idx)
                )
                if val_min < 0.25 * float(kde[idx_c]) and val_ospan < 0.65 * core_ospan and not is_connected_wing and not is_upper_dominant and not is_wider_structural_wing:
                    continue
                w_nar = min(win_sl, max(0.015 * s_xy, 0.45 * (float(grid[best_lo_idx]) - float(grid[idx_c]))))
                m_nar = np.abs(v_wb - float(grid[idx_c])) <= w_nar
                if (
                    not is_connected_wing
                    and not is_upper_dominant
                    and not is_wider_structural_wing
                    and float(kde[idx_c]) < 0.72 * max_lo_kde
                    and (
                        cand_ospan < 0.72 * best_lo_ospan
                        or _ortho_span_kc(float(grid[idx_c])) < 0.72 * best_lo_kc_ospan
                        or (
                            float(np.percentile(v_ortho[m_nar], 95.0) - np.percentile(v_ortho[m_nar], 5.0))
                            < 0.72 * best_lo_ospan
                            if int(np.count_nonzero(m_nar)) >= min_slice_pts
                            else True
                        )
                    )
                ):
                    continue
                chosen_lo_idx = idx_c
                lo_use_up = bool(is_upper_dominant or is_wider_structural_wing)
                break
            lo_init = float(grid[chosen_lo_idx])

        hi_peaks = [i for i in peaks if grid[i] >= t_med and _ortho_span_at(float(grid[i])) >= span_gate]
        hi_init = float(np.percentile(v_wb, 99.0))
        hi_use_up = False
        if hi_peaks:
            max_hi_kde = max(float(kde[i]) for i in hi_peaks)
            max_hi_up = (
                max((float(kde_up[i]) for i in hi_peaks), default=0.0)
                if kde_up is not None
                else 0.0
            )
            best_hi_idx = max(hi_peaks, key=lambda i: float(kde[i]))
            best_hi_ospan = _ortho_span_at(float(grid[best_hi_idx]))
            best_hi_kc_ospan = _ortho_span_kc(float(grid[best_hi_idx]))
            cand_hi = [
                i
                for i in hi_peaks
                if float(kde[i]) >= 0.45 * max_hi_kde
                or (
                    float(kde[i]) >= 0.35 * max_hi_kde
                    and _ortho_span_at(float(grid[i])) >= min(0.85 * core_ospan, 0.85 * best_hi_ospan)
                    and _ortho_span_kc(float(grid[i])) >= min(0.85 * core_ospan, 0.85 * best_hi_kc_ospan)
                )
                or (
                    kde_up is not None
                    and max_hi_up > 0.0
                    and float(kde_up[i]) >= 0.50 * max_hi_up
                    and _ortho_span_at(float(grid[i])) >= min(0.55 * core_ospan, 0.55 * best_hi_ospan)
                )
                or (
                    kde_up is not None
                    and max_hi_up > 0.0
                    and float(kde_up[i]) >= 0.20 * max_hi_up
                    and float(kde[i]) >= 0.18 * max_hi_kde
                    and _is_unoccluded_structural_wing(i, best_hi_idx)
                )
            ]
            chosen_hi_idx = best_hi_idx
            for idx_c in reversed(cand_hi):
                if idx_c <= best_hi_idx:
                    chosen_hi_idx = best_hi_idx
                    break
                if _is_top_heavy_crown_ghost(idx_c, best_hi_idx):
                    continue
                val_slice = kde[best_hi_idx : idx_c + 1]
                min_rel = int(np.argmin(val_slice))
                val_min = float(val_slice[min_rel])
                val_coord = float(grid[best_hi_idx + min_rel])
                cand_ospan = _ortho_span_at(float(grid[idx_c]))
                val_ospan = _ortho_span_at(val_coord)
                is_connected_wing = val_min >= 0.02 * float(kde[idx_c]) and val_ospan >= 0.80 * cand_ospan
                is_upper_dominant = (
                    kde_up is not None
                    and max_hi_up > 0.0
                    and float(kde_up[idx_c]) >= max(0.70 * max_hi_up, float(kde_up[best_hi_idx]))
                    and cand_ospan >= min(0.55 * core_ospan, 0.55 * best_hi_ospan)
                )
                is_wider_structural_wing = (
                    kde_up is not None
                    and max_hi_up > 0.0
                    and float(kde_up[idx_c]) >= 0.20 * max_hi_up
                    and _is_unoccluded_structural_wing(idx_c, best_hi_idx)
                )
                if val_min < 0.25 * float(kde[idx_c]) and val_ospan < 0.65 * core_ospan and not is_connected_wing and not is_upper_dominant and not is_wider_structural_wing:
                    continue
                w_nar = min(win_sl, max(0.015 * s_xy, 0.45 * (float(grid[idx_c]) - float(grid[best_hi_idx]))))
                m_nar = np.abs(v_wb - float(grid[idx_c])) <= w_nar
                if (
                    not is_connected_wing
                    and not is_upper_dominant
                    and not is_wider_structural_wing
                    and float(kde[idx_c]) < 0.72 * max_hi_kde
                    and (
                        cand_ospan < 0.72 * best_hi_ospan
                        or _ortho_span_kc(float(grid[idx_c])) < 0.72 * best_hi_kc_ospan
                        or (
                            float(np.percentile(v_ortho[m_nar], 95.0) - np.percentile(v_ortho[m_nar], 5.0))
                            < 0.72 * best_hi_ospan
                            if int(np.count_nonzero(m_nar)) >= min_slice_pts
                            else True
                        )
                    )
                ):
                    continue
                chosen_hi_idx = idx_c
                hi_use_up = bool(is_upper_dominant or is_wider_structural_wing)
                break
            hi_init = float(grid[chosen_hi_idx])

        # Coupled translational-drift & pitch-flare deskew across (lo, hi):
        # A rigid inter-pass trajectory translation delta_x shifts BOTH walls in the same coordinate
        # direction, while camera pitch flare pushes the upper wall outward. If BOTH lo and hi exhibit
        # outer->inner flare doublets, stepping both inward would double-subtract the translation.
        # We deskew at most ONE side per axis (the side with stronger inward plumb dominance), or
        # deskew a single flared side when the opposite wall is already vertically balanced.
        if lo_peaks and hi_peaks:
            lo_stepA_idx = chosen_lo_idx
            hi_stepA_idx = chosen_hi_idx
            best_lo_in_idx = chosen_lo_idx
            best_lo_in_score = 0.0
            for idx_p in lo_peaks:
                if idx_p > chosen_lo_idx:
                    if (
                        float(grid[best_lo_idx]) - float(grid[chosen_lo_idx]) >= 0.035 * s_xy
                        and float(grid[idx_p]) - float(grid[best_lo_idx]) > 0.015 * s_xy
                    ):
                        break
                    sc = _flare_inward_score(chosen_lo_idx, idx_p)
                    if sc > 0.0:
                        best_lo_in_score = sc
                        best_lo_in_idx = idx_p
                        break
            best_hi_in_idx = chosen_hi_idx
            best_hi_in_score = 0.0
            for idx_p in reversed(hi_peaks):
                if idx_p < chosen_hi_idx:
                    if (
                        float(grid[chosen_hi_idx]) - float(grid[best_hi_idx]) >= 0.035 * s_xy
                        and float(grid[best_hi_idx]) - float(grid[idx_p]) > 0.015 * s_xy
                    ):
                        break
                    sc = _flare_inward_score(chosen_hi_idx, idx_p)
                    if sc > 0.0:
                        best_hi_in_score = sc
                        best_hi_in_idx = idx_p
                        break
            f_mid_lo_ch, f_hi_lo_ch, osp_lo_ch = _peak_vertical_fractions(chosen_lo_idx)
            f_mid_hi_ch, f_hi_hi_ch, osp_hi_ch = _peak_vertical_fractions(chosen_hi_idx)
            lo_opp_balanced = f_hi_hi_ch <= 1.05 * max(f_mid_hi_ch, 0.01)
            hi_opp_balanced = f_hi_lo_ch <= 1.05 * max(f_mid_lo_ch, 0.01)
            if not lo_opp_balanced and best_lo_in_score > 0.0:
                sep_lo = float(grid[best_lo_in_idx]) - float(grid[chosen_lo_idx])
                idx_hm = int(np.argmin(np.abs(grid - (float(grid[chosen_hi_idx]) - sep_lo))))
                fm_hm, fh_hm, osp_hm = _peak_vertical_fractions(idx_hm)
                if fm_hm >= max(0.22, 1.20 * fh_hm) and osp_hm >= 1.02 * osp_hi_ch:
                    lo_opp_balanced = True
            if not hi_opp_balanced and best_hi_in_score > 0.0:
                sep_hi = float(grid[chosen_hi_idx]) - float(grid[best_hi_in_idx])
                idx_lm = int(np.argmin(np.abs(grid - (float(grid[chosen_lo_idx]) + sep_hi))))
                fm_lm, fh_lm, osp_lm = _peak_vertical_fractions(idx_lm)
                if fm_lm >= max(0.22, 1.20 * fh_lm) and osp_lm >= 1.02 * osp_lo_ch:
                    hi_opp_balanced = True

            lo_deskewed = False
            hi_deskewed = False
            if best_lo_in_score > 0.0 and best_hi_in_score > 0.0:
                if best_lo_in_score > best_hi_in_score:
                    chosen_lo_idx = best_lo_in_idx
                    lo_init = float(grid[chosen_lo_idx])
                    lo_use_up = False
                    lo_deskewed = True
                else:
                    chosen_hi_idx = best_hi_in_idx
                    hi_init = float(grid[chosen_hi_idx])
                    hi_use_up = False
                    hi_deskewed = True
            elif best_lo_in_score > 0.0:
                if lo_opp_balanced or osp_lo_ch < 0.86 * osp_hi_ch:
                    chosen_lo_idx = best_lo_in_idx
                    lo_init = float(grid[chosen_lo_idx])
                    lo_use_up = False
                    lo_deskewed = True
                    # Rigid pass-pair parity: if lo was at best_lo_idx (outer pass) and stepped +sep_lo
                    # to its inner pass while hi was already sitting at best_hi_idx (its inner pass, with
                    # best_hi_in_score == 0.0) because hi's outer pass peak in cand_hi was rejected in Step A,
                    # shift hi to that matching outer pass peak so both walls stay in the same pass.
                    if (
                        abs(float(grid[lo_stepA_idx]) - float(grid[best_lo_idx])) <= 0.015 * s_xy
                        and abs(float(grid[hi_stepA_idx]) - float(grid[best_hi_idx])) <= 0.015 * s_xy
                    ):
                        sep_lo_shift = float(grid[chosen_lo_idx]) - float(grid[lo_stepA_idx])
                        for idx_ho in cand_hi:
                            if idx_ho > hi_stepA_idx:
                                sep_ho = float(grid[idx_ho]) - float(grid[hi_stepA_idx])
                                if (
                                    0.030 * s_xy <= sep_ho <= 0.090 * s_xy
                                    and abs(sep_ho - sep_lo_shift) <= 0.025 * s_xy
                                    and _ortho_span_at(float(grid[idx_ho])) >= 0.60 * core_ospan
                                ):
                                    chosen_hi_idx = idx_ho
                                    hi_init = float(grid[chosen_hi_idx])
                                    hi_deskewed = True
                                    break
            elif best_hi_in_score > 0.0:
                if hi_opp_balanced or osp_hi_ch < 0.86 * osp_lo_ch:
                    chosen_hi_idx = best_hi_in_idx
                    hi_init = float(grid[chosen_hi_idx])
                    hi_use_up = False
                    hi_deskewed = True
                    if (
                        abs(float(grid[hi_stepA_idx]) - float(grid[best_hi_idx])) <= 0.015 * s_xy
                        and abs(float(grid[lo_stepA_idx]) - float(grid[best_lo_idx])) <= 0.015 * s_xy
                    ):
                        sep_hi_shift = float(grid[hi_stepA_idx]) - float(grid[chosen_hi_idx])
                        for idx_lo_o in reversed(cand_lo):
                            if idx_lo_o < lo_stepA_idx:
                                sep_lo_o = float(grid[lo_stepA_idx]) - float(grid[idx_lo_o])
                                if (
                                    0.030 * s_xy <= sep_lo_o <= 0.090 * s_xy
                                    and abs(sep_lo_o - sep_hi_shift) <= 0.025 * s_xy
                                    and _ortho_span_at(float(grid[idx_lo_o])) >= 0.60 * core_ospan
                                ):
                                    chosen_lo_idx = idx_lo_o
                                    lo_init = float(grid[chosen_lo_idx])
                                    lo_deskewed = True
                                    break
        else:
            lo_deskewed = False
            hi_deskewed = False

        win_up_sl = 0.025 * s_xy
        v_lo_pool = v_wb[m_up_wb] if (lo_use_up and m_up_wb is not None) else v_wb
        lo_w = win_up_sl if (lo_use_up and m_up_wb is not None) else win_sl
        lo_win = v_lo_pool[np.abs(v_lo_pool - lo_init) <= lo_w]
        lo_cont = (
            _irls_huber_1d_lidar(lo_win, lo_init, delta=0.015 * s_xy)
            if len(lo_win) >= min_slice_pts
            else lo_init
        )
        if not lo_use_up and m_up_wb is not None and kde_up is not None and lo_peaks and max_lo_up > 0.0:
            if float(kde_up[chosen_lo_idx]) >= 0.80 * max_lo_up:
                v_up_all = v_wb[m_up_wb]
                lo_win_up = v_up_all[np.abs(v_up_all - lo_init) <= win_up_sl]
                if len(lo_win_up) >= max(min_slice_pts, 25) and len(lo_win) >= min_slice_pts:
                    lo_cont_up = _irls_huber_1d_lidar(lo_win_up, lo_init, delta=0.012 * s_xy)
                    if abs(lo_cont_up - lo_init) <= win_up_sl:
                        mad_all = max(float(np.median(np.abs(lo_win - lo_cont))), 0.003 * s_xy)
                        mad_up = max(float(np.median(np.abs(lo_win_up - lo_cont_up))), 0.003 * s_xy)
                        prec_all = 1.0 / (mad_all ** 2)
                        prec_up = 1.0 / (mad_up ** 2)
                        w_up = prec_up / (prec_all + prec_up)
                        lo_cont = (1.0 - w_up) * lo_cont + w_up * lo_cont_up

        v_hi_pool = v_wb[m_up_wb] if (hi_use_up and m_up_wb is not None) else v_wb
        hi_w = win_up_sl if (hi_use_up and m_up_wb is not None) else win_sl
        hi_win = v_hi_pool[np.abs(v_hi_pool - hi_init) <= hi_w]
        hi_cont = (
            _irls_huber_1d_lidar(hi_win, hi_init, delta=0.015 * s_xy)
            if len(hi_win) >= min_slice_pts
            else hi_init
        )
        if not hi_use_up and m_up_wb is not None and kde_up is not None and hi_peaks and max_hi_up > 0.0:
            if float(kde_up[chosen_hi_idx]) >= 0.80 * max_hi_up:
                v_up_all = v_wb[m_up_wb]
                hi_win_up = v_up_all[np.abs(v_up_all - hi_init) <= win_up_sl]
                if len(hi_win_up) >= max(min_slice_pts, 25) and len(hi_win) >= min_slice_pts:
                    hi_cont_up = _irls_huber_1d_lidar(hi_win_up, hi_init, delta=0.012 * s_xy)
                    if abs(hi_cont_up - hi_init) <= win_up_sl:
                        mad_all = max(float(np.median(np.abs(hi_win - hi_cont))), 0.003 * s_xy)
                        mad_up = max(float(np.median(np.abs(hi_win_up - hi_cont_up))), 0.003 * s_xy)
                        prec_all = 1.0 / (mad_all ** 2)
                        prec_up = 1.0 / (mad_up ** 2)
                        w_up = prec_up / (prec_all + prec_up)
                        hi_cont = (1.0 - w_up) * hi_cont + w_up * hi_cont_up

        pts_tz = pts_arr if (pts_arr.ndim == 2 and pts_arr.shape[1] >= 3 and len(pts_arr) >= 120) else wb_use
        if pts_tz is pts_arr and len(kc) >= 50:
            kc_lo = np.min(kc[:, :2], axis=0) - 0.06 * s_xy
            kc_hi = np.max(kc[:, :2], axis=0) + 0.06 * s_xy
            m_kc_box = (
                (pts_tz[:, 0] >= kc_lo[0])
                & (pts_tz[:, 0] <= kc_hi[0])
                & (pts_tz[:, 1] >= kc_lo[1])
                & (pts_tz[:, 1] <= kc_hi[1])
            )
            if int(np.count_nonzero(m_kc_box)) >= 120:
                pts_tz = pts_tz[m_kc_box]
        s5_tz = None
        if dtof_s5_arr is not None and len(dtof_s5_arr) >= 8:
            s5_tz = dtof_s5_arr
            if len(kc) >= 50:
                kc_lo_s5 = np.min(kc[:, :2], axis=0) - 0.05 * s_xy
                kc_hi_s5 = np.max(kc[:, :2], axis=0) + 0.05 * s_xy
                m_s5_box = (
                    (s5_tz[:, 0] >= kc_lo_s5[0])
                    & (s5_tz[:, 0] <= kc_hi_s5[0])
                    & (s5_tz[:, 1] >= kc_lo_s5[1])
                    & (s5_tz[:, 1] <= kc_hi_s5[1])
                )
                if int(np.count_nonzero(m_s5_box)) >= 8:
                    s5_tz = s5_tz[m_s5_box]
        if pts_tz.shape[1] >= 3 and len(pts_tz) >= 120:
            z_tz = pts_tz[:, 2]
            z_p01 = float(np.percentile(z_tz, 1.0))
            z_p99 = float(np.percentile(z_tz, 99.0))
            z_sp = z_p99 - z_p01
            if z_sp >= 0.20 * s_xy:
                def _refine_bound_with_tz_modes(cur_coord: float, sign: float) -> float:
                    p_tz = sign * pts_tz[:, ax]
                    t_tz = pts_tz[:, 1 - ax]
                    p_cur = sign * cur_coord
                    s5_side = None
                    if s5_tz is not None and len(s5_tz) >= 8:
                        if s5_tz.shape[1] >= 6:
                            r_xy_norm = np.linalg.norm(s5_tz[:, 3:5], axis=1)
                            r_xy_ref = max(float(np.median(r_xy_norm)), 1e-6)
                            m_dir = (r_xy_norm >= 0.35 * r_xy_ref) & ((sign * s5_tz[:, 3 + ax]) >= 0.72 * r_xy_norm)
                            if int(np.count_nonzero(m_dir)) >= 8:
                                s5_side = s5_tz[m_dir]
                        else:
                            s5_side = s5_tz
                    s5_p = (sign * s5_side[:, ax]) if (s5_side is not None and len(s5_side) >= 8) else None
                    s5_t = s5_side[:, 1 - ax] if (s5_side is not None and len(s5_side) >= 8) else None
                    s5_z = s5_side[:, 2] if (s5_side is not None and len(s5_side) >= 8) else None
                    p_hi_win = (p_cur + 0.11 * s_xy) if s5_p is not None else (p_cur + 0.10 * s_xy)
                    tz_modes = extract_elevation_grid_planar_modes(
                        p_tz,
                        t_tz,
                        z_tz,
                        p_cur - 0.10 * s_xy,
                        p_hi_win,
                        t_bounds=ortho_bounds,
                        scale=s_xy,
                        dtof_s5_proj=s5_p,
                        dtof_s5_t=s5_t,
                        dtof_s5_z=s5_z,
                    )
                    hi_tz = [m for m in tz_modes if m["tier"] == "hi"]
                    if not hi_tz:
                        return cur_coord
                    cur_hi_modes = [m for m in hi_tz if abs(float(m["pos"]) - p_cur) <= 0.025 * s_xy]
                    cols_cur = {int(c) for m_c in cur_hi_modes for c in m_c.get("cols", [])}
                    n_cols_cur = max((int(m_c["n_cols"]) for m_c in cur_hi_modes), default=len(cols_cur))
                    idx_cur = int(np.argmin(np.abs(grid - cur_coord)))
                    best_p = p_cur
                    ortho_span = (
                        float(ortho_bounds[1]) - float(ortho_bounds[0])
                        if ortho_bounds is not None
                        else float(s_xy)
                    )
                    sloped_cur = [
                        m_s
                        for m_s in hi_tz
                        if abs(float(m_s.get("slope_k", 0.0))) >= 0.005
                        and int(m_s["n_cols"]) >= 6
                        and int(m_s["n_plumb_cols"]) >= 4
                        and bool(m_s.get("cols"))
                        and min(int(c) for c in m_s.get("cols", [])) <= 1
                        and max(int(c) for c in m_s.get("cols", [])) >= 6
                        and abs(float(m_s["pos"]) - p_cur)
                        <= max(0.025 * s_xy, 0.55 * abs(float(m_s["slope_k"])) * max(ortho_span, s_xy))
                        and not any(
                            abs(float(m_f.get("slope_k", 0.0))) < 0.005
                            and abs(float(m_f["pos"]) - p_cur) <= 0.030 * s_xy
                            and int(m_f["n_cols"]) >= int(m_s["n_cols"]) - 1
                            for m_f in hi_tz
                        )
                    ]
                    if sloped_cur:
                        best_sl = max(
                            sloped_cur,
                            key=lambda m_s: (int(m_s["n_cols"]), int(m_s["n_plumb_cols"]), -abs(float(m_s["pos"]) - p_cur)),
                        )
                        best_p = float(best_sl["pos"])
                        p_cur = best_p
                        cur_hi_modes = [m for m in hi_tz if abs(float(m["pos"]) - p_cur) <= 0.025 * s_xy]
                        cols_cur = {int(c) for m_c in cur_hi_modes for c in m_c.get("cols", [])}
                        n_cols_cur = max((int(m_c["n_cols"]) for m_c in cur_hi_modes), default=len(cols_cur))
                    n_s5_cur = (
                        int(np.count_nonzero(np.abs(s5_p - p_cur) <= 0.025 * s_xy))
                        if s5_p is not None and len(s5_p) >= 8
                        else 0
                    )
                    best_key = (0, 0.0, 0, best_p)
                    for m_tz in hi_tz:
                        p_cand = float(m_tz["pos"])
                        n_cols = int(m_tz["n_cols"])
                        n_plumb = int(m_tz["n_plumb_cols"])
                        n_s5_cols = int(m_tz.get("n_s5_cols", 0))
                        cols_cand = {int(c) for c in m_tz.get("cols", [])}
                        n_s5_cand = (
                            int(np.count_nonzero(np.abs(s5_p - p_cand) <= 0.025 * s_xy))
                            if s5_p is not None and len(s5_p) >= 8
                            else 0
                        )
                        is_s5_corner_exposed = (
                            n_s5_cols >= 3
                            and bool(cols_cand)
                            and min(cols_cand) <= 1
                            and max(cols_cand) >= 6
                            and len(cols_cand & {0, 1, 6, 7}) >= 3
                            and n_s5_cand > n_s5_cur
                        )
                        max_step = (0.10 * s_xy) if is_s5_corner_exposed else (0.08 * s_xy)
                        if not (0.025 * s_xy <= (p_cand - p_cur) <= max_step):
                            continue
                        if n_cols < 3 or (n_plumb < 2 and n_s5_cols < 3):
                            continue
                        if (
                            not is_s5_corner_exposed
                            and cols_cur
                            and n_cols < n_cols_cur
                            and len(cols_cand - cols_cur) < 2
                        ):
                            continue
                        coord_cand = sign * p_cand
                        idx_cand = int(np.argmin(np.abs(grid - coord_cand)))
                        if _is_top_heavy_crown_ghost(idx_cand, idx_cur):
                            continue
                        cand_key = (
                            1 if is_s5_corner_exposed else 0,
                            round(p_cand / max(s_xy, 1e-6), 2) if is_s5_corner_exposed else float(n_cols),
                            max(n_plumb, n_s5_cols),
                            p_cand,
                        )
                        if cand_key > best_key:
                            best_p = p_cand
                            best_key = cand_key
                    return float(sign * best_p)

                if not lo_deskewed:
                    lo_cont = _refine_bound_with_tz_modes(float(lo_cont), -1.0)
                if not hi_deskewed:
                    hi_cont = _refine_bound_with_tz_modes(float(hi_cont), +1.0)

        return (float(lo_cont), float(hi_cont))

    b0 = _solve_axis_bounds(0, None)
    if b0 is None:
        return None
    b1 = _solve_axis_bounds(1, b0)
    if b1 is None:
        return None
    b0_ref = _solve_axis_bounds(0, b1)
    if b0_ref is not None:
        b0 = b0_ref
    b1_ref = _solve_axis_bounds(1, b0)
    if b1_ref is not None:
        b1 = b1_ref
    cont_bounds = [b0, b1]

    (x0_cont, x1_cont), (y0_cont, y1_cont) = cont_bounds
    span_x_box = x1_cont - x0_cont
    span_y_box = y1_cont - y0_cont
    if span_x_box < 0.40 * (0.5 * float(L_ax_wb[0])) or span_y_box < 0.40 * (0.5 * float(L_ax_wb[1])):
        return None

    bayes_bounds = _solve_bayesian_4wall_rectangle_bounds(
        wb_bayes, traj_leveled, s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
    )

    is_volumetric_interior_cloud = False
    if (
        dtof_s5_arr is None
        and ray_bundle is None
        and wb_bayes.shape[1] >= 3
        and len(wb_bayes) >= 200
    ):
        z_vb = wb_bayes[:, 2]
        z01_vb = float(np.percentile(z_vb, 1.0))
        z99_vb = float(np.percentile(z_vb, 99.0))
        z_sp_vb = z99_vb - z01_vb
        sx_vb = float(x1_cont - x0_cont)
        sy_vb = float(y1_cont - y0_cont)
        if z_sp_vb > 1e-4 and sx_vb > 1e-4 and sy_vb > 1e-4:
            m_up_vb = (z_vb >= z01_vb + 0.55 * z_sp_vb) & (z_vb <= z01_vb + 0.90 * z_sp_vb)
            n_up_vb = int(np.count_nonzero(m_up_vb))
            if n_up_vb >= 40:
                m_air_vb = (
                    m_up_vb
                    & (wb_bayes[:, 0] >= x0_cont + 0.18 * sx_vb)
                    & (wb_bayes[:, 0] <= x1_cont - 0.18 * sx_vb)
                    & (wb_bayes[:, 1] >= y0_cont + 0.18 * sy_vb)
                    & (wb_bayes[:, 1] <= y1_cont - 0.18 * sy_vb)
                )
                is_volumetric_interior_cloud = (
                    float(np.count_nonzero(m_air_vb)) / float(n_up_vb)
                ) >= 0.28

    def _check_disjoint_alcove_wing(
        ax_w: int, coord_out: float, coord_in: float, ortho_lim: tuple[float, float]
    ) -> bool:
        s_ax_w = max(0.5 * float(L_ax_wb[ax_w]), 1e-4)
        s_ortho_w = max(0.5 * float(L_ax_wb[1 - ax_w]), 1e-4)
        sep_w = abs(coord_out - coord_in)
        if sep_w < 0.10 * s_ax_w:
            return False
        o_lo_w, o_hi_w = float(ortho_lim[0]), float(ortho_lim[1])
        o_span_w = o_hi_w - o_lo_w
        if o_span_w < 0.25 * s_ortho_w:
            return False
        w_sl = 0.04 * s_ax_w
        w_or_pad = 0.04 * s_ortho_w
        v_ax = wb_bayes[:, ax_w]
        v_or = wb_bayes[:, 1 - ax_w]
        m_o = (v_or >= o_lo_w - w_or_pad) & (v_or <= o_hi_w + w_or_pad)
        z_sp_b = 0.0
        if wb_bayes.shape[1] >= 3 and len(wb_bayes) >= 120:
            z_b = wb_bayes[:, 2]
            z01_b = float(np.percentile(z_b, 1.0))
            z99_b = float(np.percentile(z_b, 99.0))
            z_sp_b = z99_b - z01_b
            if z_sp_b > 1e-4:
                m_out_3d = m_o & (np.abs(v_ax - coord_out) <= w_sl)
                if int(np.count_nonzero(m_out_3d)) < max(6, min(15, len(wb_bayes) // 80)):
                    return False
                if float(np.percentile(z_b[m_out_3d], 90.0)) < (z01_b + 0.72 * z_sp_b):
                    return False
                m_up_b = m_o & (z_b >= (z01_b + 0.50 * z_sp_b))
                m_top_b = m_o & (z_b >= (z01_b + 0.72 * z_sp_b))
            else:
                m_up_b = m_o
                m_top_b = m_o
        else:
            m_up_b = m_o
            m_top_b = m_o
        m_c_w = m_up_b & (np.abs(v_ax - coord_out) <= w_sl)
        m_i_w = m_up_b & (np.abs(v_ax - coord_in) <= w_sl)
        n_c_w = int(np.count_nonzero(m_c_w))
        n_i_w = int(np.count_nonzero(m_i_w))
        min_w_pts = max(6, min(15, int(0.012 * int(np.count_nonzero(m_up_b)))))
        if n_c_w < min_w_pts or n_i_w < min_w_pts:
            return False
        n_bins_w = int(np.clip(round(o_span_w / max(0.05 * s_ortho_w, 1e-6)), 8, max(8, min(30, min(n_c_w, n_i_w) // 2))))
        bins_w = np.linspace(o_lo_w, o_hi_w, n_bins_w + 1)
        if is_volumetric_interior_cloud:
            m_c_fl = m_up_b & (np.abs(v_ax - coord_out) > w_sl) & (np.abs(v_ax - coord_out) <= 2.0 * w_sl)
            m_i_fl = m_up_b & (np.abs(v_ax - coord_in) > w_sl) & (np.abs(v_ax - coord_in) <= 2.0 * w_sl)
            h_c_raw = np.histogram(v_or[m_c_w], bins=bins_w)[0].astype(float)
            h_i_raw = np.histogram(v_or[m_i_w], bins=bins_w)[0].astype(float)
            h_c_fl = np.histogram(v_or[m_c_fl], bins=bins_w)[0].astype(float)
            h_i_fl = np.histogram(v_or[m_i_fl], bins=bins_w)[0].astype(float)
            h_c_w = np.maximum(0.0, h_c_raw - h_c_fl)
            h_i_w = np.maximum(0.0, h_i_raw - h_i_fl)
            c_pos = h_c_w[h_c_w >= 1.0]
            i_pos = h_i_w[h_i_w >= 1.0]
            thr_c = 1.0 if n_c_w < 45 else max(2.0, 0.40 * (float(np.percentile(c_pos, 75.0)) if len(c_pos) > 0 else 0.0))
            thr_i = 1.0 if n_i_w < 45 else max(2.0, 0.40 * (float(np.percentile(i_pos, 75.0)) if len(i_pos) > 0 else 0.0))
            occ_c_w = h_c_w >= thr_c
            occ_i_w = h_i_w >= thr_i
        else:
            h_c_w = np.histogram(v_or[m_c_w], bins=bins_w)[0]
            h_i_w = np.histogram(v_or[m_i_w], bins=bins_w)[0]
            occ_c_w = h_c_w >= (1 if n_c_w < 45 else max(2, int(0.01 * n_c_w)))
            occ_i_w = h_i_w >= (1 if n_i_w < 45 else max(2, int(0.01 * n_i_w)))
        n_occ_cw = int(np.count_nonzero(occ_c_w))
        if n_occ_cw == 0:
            return False
        bw_w = float(bins_w[1] - bins_w[0])
        min_cov_w = 0.25 * o_span_w
        if float(n_occ_cw) * bw_w < min_cov_w:
            return False

        # Two-half corridor bridge filtering
        c_min_w = min(float(coord_in), float(coord_out))
        c_max_w = max(float(coord_in), float(coord_out))
        pad_corridor = min(1.25 * w_sl, 0.28 * sep_w)
        c_lo_m = c_min_w + pad_corridor
        c_hi_m = c_max_w - pad_corridor
        c_mid_m = 0.5 * (c_min_w + c_max_w)

        mask_bridge = np.zeros(n_bins_w, dtype=bool)
        if c_lo_m < c_mid_m < c_hi_m:
            m_corr_lo = m_up_b & (v_ax >= c_lo_m) & (v_ax <= c_mid_m)
            m_corr_hi = m_up_b & (v_ax >= c_mid_m) & (v_ax <= c_hi_m)
            h_corr_lo = np.histogram(v_or[m_corr_lo], bins=bins_w)[0]
            h_corr_hi = np.histogram(v_or[m_corr_hi], bins=bins_w)[0]
            if is_volumetric_interior_cloud:
                thr_corr_lo = max(1.0, 1.6 * float(np.median(h_corr_lo)))
                thr_corr_hi = max(1.0, 1.6 * float(np.median(h_corr_hi)))
                occ_corr_lo = h_corr_lo >= thr_corr_lo
                occ_corr_hi = h_corr_hi >= thr_corr_hi
            else:
                occ_corr_lo = h_corr_lo >= 1
                occ_corr_hi = h_corr_hi >= 1
            occ_bridge_raw = occ_corr_lo & occ_corr_hi
            idx_b = 0
            while idx_b < n_bins_w:
                if occ_bridge_raw[idx_b]:
                    start_b = idx_b
                    while idx_b < n_bins_w and occ_bridge_raw[idx_b]:
                        idx_b += 1
                    run_w = idx_b - start_b
                    if run_w <= 2:
                        d_lo = max(0, start_b - 1)
                        d_hi = min(n_bins_w, idx_b + 1)
                        mask_bridge[d_lo:d_hi] = True
                else:
                    idx_b += 1

        occ_i_w_filtered = occ_i_w & (~mask_bridge) if np.any(mask_bridge) else occ_i_w
        if float(np.count_nonzero(occ_c_w & occ_i_w_filtered)) / float(n_occ_cw) > 0.35:
            return False
        if (
            wb_bayes.shape[1] >= 3
            and len(wb_bayes) >= 120
            and z_sp_b > 1e-4
            and n_bins_w > 0
            and float(n_occ_cw) / float(n_bins_w) >= 0.88
        ):
            m_lo_z = m_o & (z_b >= (z01_b + 0.05 * z_sp_b)) & (z_b <= (z01_b + 0.35 * z_sp_b))
            out_lo_cnt = int(np.count_nonzero(m_lo_z & (np.abs(v_ax - coord_out) <= 1.25 * w_sl)))
            in_lo_cnt = int(np.count_nonzero(m_lo_z & (np.abs(v_ax - coord_in) <= 1.25 * w_sl)))
            if out_lo_cnt < 0.05 * float(n_c_w) and in_lo_cnt >= 0.25 * float(n_c_w):
                return False
        m_i_top_w = m_top_b & (np.abs(v_ax - coord_in) <= w_sl)
        if int(np.count_nonzero(m_i_top_w)) >= 8:
            if is_volumetric_interior_cloud:
                m_i_top_fl = m_top_b & (np.abs(v_ax - coord_in) > w_sl) & (np.abs(v_ax - coord_in) <= 2.0 * w_sl)
                h_i_top_raw = np.histogram(v_or[m_i_top_w], bins=bins_w)[0].astype(float)
                h_i_top_fl = np.histogram(v_or[m_i_top_fl], bins=bins_w)[0].astype(float)
                h_i_top_w = np.maximum(0.0, h_i_top_raw - h_i_top_fl)
                it_pos = h_i_top_w[h_i_top_w >= 1.0]
                thr_it = max(1.5, 0.40 * (float(np.percentile(it_pos, 75.0)) if len(it_pos) > 0 else 0.0))
                occ_i_top_w = h_i_top_w >= thr_it
            else:
                h_i_top_w = np.histogram(v_or[m_i_top_w], bins=bins_w)[0]
                occ_i_top_w = h_i_top_w >= max(1, int(0.015 * int(np.count_nonzero(m_i_top_w))))
            occ_i_top_w_filtered = occ_i_top_w & (~mask_bridge) if np.any(mask_bridge) else occ_i_top_w
            if float(np.count_nonzero(occ_c_w & occ_i_top_w_filtered)) / float(n_occ_cw) > 0.25:
                return False
        return True

    if bayes_bounds is not None:
        (x0_b, x1_b), (y0_b, y1_b) = bayes_bounds

        def _wing_or_bayes_bound(
            ax_w: int,
            coord_cont: float,
            coord_in: float | None,
            ortho_lim: tuple[float, float],
            is_min: bool,
        ) -> float:
            if coord_in is None or not np.isfinite(coord_in):
                return float(coord_cont)
            s_ax_w = max(0.5 * float(L_ax_wb[ax_w]), 1e-4)
            s_ortho_w = max(0.5 * float(L_ax_wb[1 - ax_w]), 1e-4)
            if coord_cont < coord_in if is_min else coord_cont > coord_in:
                if _check_disjoint_alcove_wing(ax_w, coord_cont, coord_in, ortho_lim):
                    gap_w = abs(float(coord_cont) - float(coord_in))
                    sign_w = -1.0 if is_min else 1.0
                    cut_w = max(0.35 * gap_w, 0.06 * s_ax_w)
                    wb_wing_env = wb_bayes[
                        (wb_bayes[:, ax_w] <= float(coord_in) - cut_w)
                        if is_min
                        else (wb_bayes[:, ax_w] >= float(coord_in) + cut_w)
                    ]
                    if len(wb_wing_env) >= 25:
                        v_or_w = wb_wing_env[:, 1 - ax_w]
                        o_wing = (float(np.percentile(v_or_w, 1.0)), float(np.percentile(v_or_w, 99.0)))
                        solved_w = _solve_bayesian_4wall_side(
                            wb_wing_env,
                            ax_w,
                            sign_w,
                            sign_w * float(coord_in) + cut_w,
                            o_wing,
                            s_ax_w,
                            dtof_s5=dtof_s5_arr,
                            ray_bundle=ray_bundle,
                        )
                        if (
                            solved_w is not None
                            and abs(float(solved_w) - float(coord_cont)) <= 0.25 * gap_w
                            and _check_disjoint_alcove_wing(ax_w, float(solved_w), coord_in, ortho_lim)
                        ):
                            return float(solved_w)
                    return float(coord_cont)
                p_lo = min(float(coord_in), float(coord_cont))
                p_hi = max(float(coord_in), float(coord_cont))
                if p_hi - p_lo >= 0.12 * s_ax_w:
                    v_ax = wb_bayes[:, ax_w]
                    v_or = wb_bayes[:, 1 - ax_w]
                    w_or_sl = 0.04 * s_ortho_w
                    m_sub = (v_or >= ortho_lim[0] - w_or_sl) & (v_or <= ortho_lim[1] + w_or_sl) & (v_ax >= p_lo) & (v_ax <= p_hi)
                    if wb_bayes.shape[1] >= 3 and len(wb_bayes) >= 120:
                        z_b = wb_bayes[:, 2]
                        z01_b = float(np.percentile(z_b, 1.0))
                        z99_b = float(np.percentile(z_b, 99.0))
                        if z99_b - z01_b > 1e-4:
                            m_sub &= z_b >= z01_b + 0.50 * (z99_b - z01_b)
                    v_sub = v_ax[m_sub]
                    if len(v_sub) >= 15:
                        step_g = max(0.005 * s_ax_w, 1e-6)
                        n_g = max(40, int(round((p_hi - p_lo) / step_g)) + 1)
                        p_grid = np.linspace(p_lo, p_hi, n_g)
                        kde_g = _eval_continuous_kde_1d(
                            v_sub, p_grid, bandwidth=0.0125 * s_ax_w, window_scale=0.035 * s_ax_w
                        )
                        if len(kde_g) > 2 and float(np.max(kde_g)) > 1.0:
                            max_k = float(np.max(kde_g))
                            pks = [
                                i
                                for i in range(1, len(kde_g) - 1)
                                if kde_g[i] >= kde_g[i - 1]
                                and kde_g[i] >= kde_g[i + 1]
                                and kde_g[i] >= 0.35 * max_k
                            ]
                            cand_peaks = [
                                float(p_grid[i])
                                for i in pks
                                if abs(float(p_grid[i]) - float(coord_in)) >= 0.12 * s_ax_w
                            ]
                            cand_peaks.sort(key=lambda p: p if is_min else -p)
                            for p_cand in cand_peaks:
                                if _check_disjoint_alcove_wing(ax_w, p_cand, coord_in, ortho_lim):
                                    return float(p_cand)
            return float(coord_in)

        if is_volumetric_interior_cloud:
            y_lim_init = (min(y0_cont, y0_b), max(y1_cont, y1_b))
            x0_env = _wing_or_bayes_bound(0, x0_cont, x0_b, y_lim_init, is_min=True)
            x1_env = _wing_or_bayes_bound(0, x1_cont, x1_b, y_lim_init, is_min=False)
            x_lim_init = (min(x0_env, x0_cont, x0_b), max(x1_env, x1_cont, x1_b))
            y0_env = _wing_or_bayes_bound(1, y0_cont, y0_b, x_lim_init, is_min=True)
            y1_env = _wing_or_bayes_bound(1, y1_cont, y1_b, x_lim_init, is_min=False)
        else:
            x0_env = _wing_or_bayes_bound(0, x0_cont, x0_b, (y0_b, y1_b), is_min=True)
            x1_env = _wing_or_bayes_bound(0, x1_cont, x1_b, (y0_b, y1_b), is_min=False)
            y0_env = _wing_or_bayes_bound(1, y0_cont, y0_b, (x0_env, x1_env), is_min=True)
            y1_env = _wing_or_bayes_bound(1, y1_cont, y1_b, (x0_env, x1_env), is_min=False)
    else:
        x0_env, x1_env, y0_env, y1_env = x0_cont, x1_cont, y0_cont, y1_cont

    span_x_env = x1_env - x0_env
    span_y_env = y1_env - y0_env
    pad_box_m = 0.06 * s_xy
    grid_x_env = (float(x0_env - pad_box_m), float(x1_env + pad_box_m))
    grid_y_env = (float(y0_env - pad_box_m), float(y1_env + pad_box_m))
    l_cell_env = max(0.04 * s_xy, 1e-6)
    in_box_mask = (
        (wb[:, 0] >= x0_env - pad_box_m)
        & (wb[:, 0] <= x1_env + pad_box_m)
        & (wb[:, 1] >= y0_env - pad_box_m)
        & (wb[:, 1] <= y1_env + pad_box_m)
    )
    wb_in_box = wb[in_box_mask]
    _, n_occ_wb_box = _pou_cell_weights_3d(wb_in_box, grid_x_env, grid_y_env, l_cell_env)
    if n_occ_wb_box < 8.0:
        wb_in_box = wb

    wb_in_box_full = wb_in_box
    wb_step_pool = wb_in_box
    z_crown_step_cut: float | None = None
    w_in_box, n_occ_in_box = _pou_cell_weights_3d(wb_in_box, grid_x_env, grid_y_env, l_cell_env)
    if wb_in_box.shape[1] >= 3 and n_occ_in_box >= 12.0:
        z_ib = wb_in_box[:, 2]
        z_ib_p01 = float(np.percentile(z_ib, 1.0))
        z_ib_p99 = float(np.percentile(z_ib, 99.0))
        z_ib_sp = z_ib_p99 - z_ib_p01
        wb_pool_src = wb_in_box
        w_pool_src = w_in_box
        n_occ_pool_src = n_occ_in_box
        if dtof_s5_arr is not None and len(dtof_s5_arr) > 0 and dtof_s5_arr.shape[1] >= 3 and z_ib_sp >= 0.20 * s_xy:
            z_s5_cap = max(float(np.percentile(dtof_s5_arr[:, 2], 98.5)), z_ib_p01 + 0.74 * z_ib_sp)
            if (
                z_ib_p99 > z_s5_cap + 0.12 * s_xy
                and float(np.sum(w_in_box[z_ib <= z_s5_cap])) / max(n_occ_in_box, 1e-6) >= 0.65
            ):
                wb_pool_src = wb_in_box[z_ib <= z_s5_cap]
                z_ib = wb_pool_src[:, 2]
                z_ib_p01 = float(np.percentile(z_ib, 1.0))
                z_ib_p99 = float(np.percentile(z_ib, 99.0))
                z_ib_sp = z_ib_p99 - z_ib_p01
                w_pool_src, n_occ_pool_src = _pou_cell_weights_3d(
                    wb_pool_src, grid_x_env, grid_y_env, l_cell_env
                )
        if z_ib_sp >= 0.20 * s_xy:
            z_cut_l = (
                float(z_split_val)
                if (z_split_val is not None and np.isfinite(z_split_val))
                else float(z_ib_p01 + 0.48 * z_ib_sp)
            )
            z_crown_step_cut = float(z_ib_p01 + 0.72 * z_ib_sp)
            m_up_l = z_ib >= z_cut_l
            occ_up_l = float(np.sum(w_pool_src[m_up_l]))
            if n_occ_pool_src > 0.0 and occ_up_l >= max(4.0, 0.10 * n_occ_pool_src):
                wb_step_pool = wb_pool_src[m_up_l]

    # Step 3: Evaluate L-shape candidates via solve_exact_l_shape_step_vertex and
    # compute_scale_invariant_polygon_mdl_bic against the 4-wall rectangle M_4.
    l_cands: list[np.ndarray] = []
    corners_spec = [
        ("bl", x0_env, y0_env, +1.0, +1.0),
        ("br", x1_env, y0_env, -1.0, +1.0),
        ("tr", x1_env, y1_env, -1.0, -1.0),
        ("tl", x0_env, y1_env, +1.0, -1.0),
    ]
    w_step_env, n_occ_step_env = _pou_cell_weights_3d(wb_step_pool, grid_x_env, grid_y_env, l_cell_env)
    min_sub_occ = max(3.0, 0.005 * n_occ_step_env)
    wb_step_search = wb_step_pool
    dtof_s5_step_search = dtof_s5_arr
    z_cr_search: float | None = None
    if z_crown_step_cut is not None and wb_step_pool.ndim == 2 and wb_step_pool.shape[1] >= 3:
        z_sp_pool = float(np.percentile(wb_step_pool[:, 2], 99.0) - np.percentile(wb_step_pool[:, 2], 1.0))
        z_cr_search = max(
            float(z_crown_step_cut),
            float(np.percentile(wb_step_pool[:, 2], 50.0)),
        )
        m_cr_pool = wb_step_pool[:, 2] >= z_cr_search
        if z_sp_pool >= 0.15 * s_xy and float(np.sum(w_step_env[m_cr_pool])) >= max(4.0, 0.25 * n_occ_step_env):
            wb_step_search = wb_step_pool[m_cr_pool]
            if (
                dtof_s5_arr is not None
                and isinstance(dtof_s5_arr, np.ndarray)
                and dtof_s5_arr.ndim == 2
                and dtof_s5_arr.shape[1] >= 3
                and len(dtof_s5_arr) > 0
            ):
                m_cr_s5 = dtof_s5_arr[:, 2] >= z_cr_search
                w_s5_cr, n_occ_s5_cr = _pou_cell_weights_3d(dtof_s5_arr, grid_x_env, grid_y_env, l_cell_env)
                if float(np.sum(w_s5_cr[m_cr_s5])) >= max(4.0, 0.20 * n_occ_s5_cr):
                    dtof_s5_step_search = dtof_s5_arr[m_cr_s5]
                else:
                    dtof_s5_step_search = None

    if not (isinstance(pts_arr, np.ndarray) and pts_arr.dtype == np.float64 and pts_arr.flags.c_contiguous):
        pts_arr = np.ascontiguousarray(pts_arr, dtype=float)
    if not (
        isinstance(wb_in_box_full, np.ndarray)
        and wb_in_box_full.dtype == np.float64
        and wb_in_box_full.flags.c_contiguous
    ):
        wb_in_box_full = np.ascontiguousarray(wb_in_box_full, dtype=float)

    pts_mdl_step_eval = (
        pts_arr
        if (pts_arr.ndim == 2 and pts_arr.shape[1] >= 3 and len(pts_arr) >= 30)
        else wb_in_box_full
    )
    _pou_cache: dict[tuple[str, float], tuple[np.ndarray, float]] = {
        ("wb_step_pool", round(float(l_cell_env), 6)): (w_step_env, n_occ_step_env),
    }

    def _pou_cached(src_pts: np.ndarray, id_tag: str, l_cell_val: float) -> tuple[np.ndarray, float]:
        ck = (id_tag, round(float(l_cell_val), 6))
        cached = _pou_cache.get(ck)
        if cached is None:
            cached = _pou_cell_weights_3d(src_pts, grid_x_env, grid_y_env, l_cell_val)
            _pou_cache[ck] = cached
        return cached

    corner_cands: list[tuple[float, np.ndarray]] = []
    mdl_precomp_env: dict = {}
    for cname, cx, cy, sx, sy in corners_spec:
        dx_lo = 0.055 * span_x_env
        dx_hi = 0.945 * span_x_env
        dy_lo = 0.055 * span_y_env
        dy_hi = 0.945 * span_y_env
        m_sub_x = (
            (sy * (wb_step_pool[:, 1] - cy) >= 0.0)
            & (sy * (wb_step_pool[:, 1] - cy) <= dy_hi)
            & (sx * (wb_step_pool[:, 0] - cx) >= dx_lo)
            & (sx * (wb_step_pool[:, 0] - cx) <= dx_hi)
        )
        m_sub_y = (
            (sx * (wb_step_pool[:, 0] - cx) >= 0.0)
            & (sx * (wb_step_pool[:, 0] - cx) <= dx_hi)
            & (sy * (wb_step_pool[:, 1] - cy) >= dy_lo)
            & (sy * (wb_step_pool[:, 1] - cy) <= dy_hi)
        )
        if float(np.sum(w_step_env[m_sub_x])) < min_sub_occ or float(np.sum(w_step_env[m_sub_y])) < min_sub_occ:
            continue

        poly_3x3 = solve_exact_l_shape_step_vertex(
            wb_step_search,
            outer_bounds=(float(x0_env), float(x1_env), float(y0_env), float(y1_env)),
            missing_corner=cname,
            height_m=float(height_m),
            dtof_s5=dtof_s5_step_search,
            ray_bundle=ray_bundle,
            trajectory_xy=traj_leveled,
            z_split=z_split_val,
            mdl_pts=pts_mdl_step_eval,
            mdl_wb_3d=wb_in_box_full,
            _precomp=mdl_precomp_env,
        )
        if poly_3x3 is None or len(poly_3x3) != 6:
            continue
        reflex_idx = 5 if cname == "bl" else (2 if cname == "br" else (4 if cname == "tl" else 3))
        ix_step = float(poly_3x3[reflex_idx, 0])
        iy_step = float(poly_3x3[reflex_idx, 1])

        def _eval_corner_step_candidate(ix_c: float, iy_c: float):
            w_n = abs(ix_c - cx)
            d_n = abs(iy_c - cy)
            s_n = max(0.20 * s_xy, min(s_xy, 1.5 * min(w_n, d_n)))
            s_hw = 0.045 * s_n
            s_pad_in = 0.05 * s_n
            s_pad_out = 0.04 * s_n
            m_svx = (
                (np.abs(wb_step_pool[:, 0] - ix_c) <= s_hw)
                & (sy * (wb_step_pool[:, 1] - cy) >= s_pad_in)
                & (sy * (wb_step_pool[:, 1] - iy_c) <= s_pad_out)
            )
            m_svy = (
                (np.abs(wb_step_pool[:, 1] - iy_c) <= s_hw)
                & (sx * (wb_step_pool[:, 0] - cx) >= s_pad_in)
                & (sx * (wb_step_pool[:, 0] - ix_c) <= s_pad_out)
            )
            l_cell_st = max(0.04 * s_n, 1e-6)
            w_st, n_occ_st = _pou_cached(wb_step_pool, "wb_step_pool", l_cell_st)
            return (
                w_n,
                d_n,
                s_n,
                s_hw,
                s_pad_in,
                s_pad_out,
                m_svx,
                m_svy,
                wb_step_pool[m_svx],
                wb_step_pool[m_svy],
                w_st,
                n_occ_st,
            )

        (
            w_notch,
            d_notch,
            s_notch,
            seg_hw,
            seg_pad_in,
            seg_pad_out,
            m_svx,
            m_svy,
            seg_vx,
            seg_vy,
            w_step_c,
            n_occ_step_c,
        ) = _eval_corner_step_candidate(ix_step, iy_step)
        min_seg_occ = max(2.5, 0.004 * n_occ_step_c)
        occ_cur_x = float(np.sum(w_step_c[m_svx]))
        occ_cur_y = float(np.sum(w_step_c[m_svy]))
        fail_min_cur = occ_cur_x < min_seg_occ or occ_cur_y < min_seg_occ
        miss_sub_cur = False
        if z_cr_search is not None and wb_step_pool.ndim == 2 and wb_step_pool.shape[1] >= 3:
            z_bot_cut = float(np.percentile(wb_step_pool[:, 2], 25.0))
            m_bot_pool = wb_step_pool[:, 2] <= z_bot_cut
            if int(np.count_nonzero(m_bot_pool)) >= 20:
                bot_occ_x = float(np.sum(w_step_c[m_svx & m_bot_pool]))
                bot_occ_y = float(np.sum(w_step_c[m_svy & m_bot_pool]))
                miss_sub_cur = (
                    bot_occ_x < max(0.50 * min_seg_occ, 0.12 * occ_cur_x)
                    or bot_occ_y < max(0.50 * min_seg_occ, 0.12 * occ_cur_y)
                )

        if (fail_min_cur or miss_sub_cur) and (wb_step_search is not wb_step_pool):
            fallback_specs = [(wb_step_pool, dtof_s5_arr)]
            if wb_pool_src is not wb_step_pool:
                fallback_specs.append((wb_pool_src, dtof_s5_arr))
            for cand_pool_pts, cand_s5 in fallback_specs:
                poly_full_pool = solve_exact_l_shape_step_vertex(
                    cand_pool_pts,
                    outer_bounds=(float(x0_env), float(x1_env), float(y0_env), float(y1_env)),
                    missing_corner=cname,
                    height_m=float(height_m),
                    dtof_s5=cand_s5,
                    ray_bundle=ray_bundle,
                    trajectory_xy=traj_leveled,
                    z_split=z_split_val,
                    mdl_pts=pts_mdl_step_eval,
                    mdl_wb_3d=wb_in_box_full,
                    _precomp=mdl_precomp_env,
                )
                if poly_full_pool is None or len(poly_full_pool) != 6:
                    continue
                cand_ix = float(poly_full_pool[reflex_idx, 0])
                cand_iy = float(poly_full_pool[reflex_idx, 1])
                cand_eval = _eval_corner_step_candidate(cand_ix, cand_iy)
                cand_m_svx, cand_m_svy = cand_eval[6], cand_eval[7]
                cand_w_step_c, cand_n_occ = cand_eval[10], cand_eval[11]
                cand_min_occ = max(2.5, 0.004 * cand_n_occ)
                cand_occ_x = float(np.sum(cand_w_step_c[cand_m_svx]))
                cand_occ_y = float(np.sum(cand_w_step_c[cand_m_svy]))
                cur_deficit = min(occ_cur_x - min_seg_occ, occ_cur_y - min_seg_occ)
                new_deficit = min(cand_occ_x - cand_min_occ, cand_occ_y - cand_min_occ)
                accept_cand = fail_min_cur and (new_deficit > cur_deficit)
                if not accept_cand and not fail_min_cur and miss_sub_cur and z_cr_search is not None:
                    z_bot_cut = float(np.percentile(wb_step_pool[:, 2], 25.0))
                    m_bot_pool = wb_step_pool[:, 2] <= z_bot_cut
                    cand_bot_x = float(np.sum(cand_w_step_c[cand_m_svx & m_bot_pool]))
                    cand_bot_y = float(np.sum(cand_w_step_c[cand_m_svy & m_bot_pool]))
                    w_pool_cmp, _ = _pou_cached(wb_pool_src, "wb_pool_src", max(0.04 * s_notch, 1e-6))
                    m_cur_src_x = (
                        (np.abs(wb_pool_src[:, 0] - ix_step) <= seg_hw)
                        & (sy * (wb_pool_src[:, 1] - cy) >= seg_pad_in)
                        & (sy * (wb_pool_src[:, 1] - iy_step) <= seg_pad_out)
                    )
                    m_cur_src_y = (
                        (np.abs(wb_pool_src[:, 1] - iy_step) <= seg_hw)
                        & (sx * (wb_pool_src[:, 0] - cx) >= seg_pad_in)
                        & (sx * (wb_pool_src[:, 0] - ix_step) <= seg_pad_out)
                    )
                    m_cnd_src_x = (
                        (np.abs(wb_pool_src[:, 0] - cand_ix) <= seg_hw)
                        & (sy * (wb_pool_src[:, 1] - cy) >= seg_pad_in)
                        & (sy * (wb_pool_src[:, 1] - cand_iy) <= seg_pad_out)
                    )
                    m_cnd_src_y = (
                        (np.abs(wb_pool_src[:, 1] - cand_iy) <= seg_hw)
                        & (sx * (wb_pool_src[:, 0] - cx) >= seg_pad_in)
                        & (sx * (wb_pool_src[:, 0] - cand_ix) <= seg_pad_out)
                    )
                    cur_src_occ = float(np.sum(w_pool_cmp[m_cur_src_x])) + float(np.sum(w_pool_cmp[m_cur_src_y]))
                    cnd_src_occ = float(np.sum(w_pool_cmp[m_cnd_src_x])) + float(np.sum(w_pool_cmp[m_cnd_src_y]))
                    if (
                        cand_occ_x >= cand_min_occ
                        and cand_occ_y >= cand_min_occ
                        and cand_bot_x >= max(0.50 * cand_min_occ, 0.12 * cand_occ_x)
                        and cand_bot_y >= max(0.50 * cand_min_occ, 0.12 * cand_occ_y)
                        and cnd_src_occ > 1.15 * cur_src_occ
                    ):
                        accept_cand = True
                if accept_cand:
                    ix_step, iy_step = cand_ix, cand_iy
                    (
                        w_notch,
                        d_notch,
                        s_notch,
                        seg_hw,
                        seg_pad_in,
                        seg_pad_out,
                        m_svx,
                        m_svy,
                        seg_vx,
                        seg_vy,
                        w_step_c,
                        n_occ_step_c,
                    ) = cand_eval
                    min_seg_occ = cand_min_occ
                    break
        if (
            float(np.sum(w_step_c[m_svx])) < min_seg_occ
            or float(np.sum(w_step_c[m_svy])) < min_seg_occ
        ) and min(span_x_env, span_y_env) > 1.8 * float(height_m):
            L_sub = 1.5 * float(height_m)
            sub_bounds = (
                float(min(cx, cx + sx * L_sub)),
                float(max(cx, cx + sx * L_sub)),
                float(min(cy, cy + sy * L_sub)),
                float(max(cy, cy + sy * L_sub)),
            )
            poly_sub = solve_exact_l_shape_step_vertex(
                wb_step_search,
                outer_bounds=sub_bounds,
                missing_corner=cname,
                height_m=float(height_m),
                dtof_s5=dtof_s5_step_search,
                ray_bundle=ray_bundle,
                trajectory_xy=traj_leveled,
                z_split=z_split_val,
                mdl_pts=pts_mdl_step_eval,
                mdl_wb_3d=wb_in_box_full,
                _precomp=mdl_precomp_env,
            )
            if poly_sub is not None and len(poly_sub) == 6:
                ix_step = float(poly_sub[reflex_idx, 0])
                iy_step = float(poly_sub[reflex_idx, 1])
                (
                    w_notch,
                    d_notch,
                    s_notch,
                    seg_hw,
                    seg_pad_in,
                    seg_pad_out,
                    m_svx,
                    m_svy,
                    seg_vx,
                    seg_vy,
                    w_step_c,
                    n_occ_step_c,
                ) = _eval_corner_step_candidate(ix_step, iy_step)
                min_seg_occ = max(2.5, 0.004 * n_occ_step_c)

        c_lo = min(0.04 * s_xy, 0.20 * min(w_notch, d_notch))
        c_hi_x = max(c_lo + 1e-4, min(0.75 * w_notch, w_notch - 0.06 * s_notch))
        c_hi_y = max(c_lo + 1e-4, min(0.75 * d_notch, d_notch - 0.06 * s_notch))

        def _compute_ck_occ(src_pts: np.ndarray, src_tag: str) -> dict[str, float]:
            res_ck: dict[str, float] = {}
            w_ck_ref = _pou_cached(src_pts, src_tag, max(0.04 * s_notch, 1e-6))[0]
            for cname2, cx2, cy2, sx2, sy2 in corners_spec:
                m_ck2 = (
                    (sx2 * (src_pts[:, 0] - cx2) >= c_lo)
                    & (sx2 * (src_pts[:, 0] - cx2) <= c_hi_x)
                    & (sy2 * (src_pts[:, 1] - cy2) >= c_lo)
                    & (sy2 * (src_pts[:, 1] - cy2) <= c_hi_y)
                )
                res_ck[cname2] = float(np.sum(w_ck_ref[m_ck2]))
            return res_ck

        ck_occ = _compute_ck_occ(wb_in_box_full, "wb_in_box_full")
        other_ck_vals = [float(ck_occ[k]) for k in ck_occ if k != cname]
        if (
            (max(ck_occ.values()) <= 0.0 or (other_ck_vals and float(np.median(other_ck_vals)) < 1.0))
            and pts_arr.ndim == 2
            and len(pts_arr) > 0
        ):
            # Clean wall-only clouds have empty wall-band corner interiors; check full cloud (floor/ceiling).
            ck_occ = _compute_ck_occ(pts_arr, "pts_arr")
        if max(ck_occ.values()) > 0.0:
            med_ck = max(float(np.median(list(ck_occ.values()))), 1e-6)
            rk = float(ck_occ[cname]) / med_ck
            other_cks = [ck_occ[k] for k in ck_occ if k != cname]
            other_rks = [float(c) / med_ck for c in other_cks]
            if rk > 1.05 or min(other_rks) < 0.35:
                continue

        huber_delta = 0.015 * s_notch
        if float(np.sum(w_step_c[m_svx])) < min_seg_occ or float(np.sum(w_step_c[m_svy])) < min_seg_occ:
            continue
        flare_hw_x = max(seg_hw, min(0.10 * s_xy, 0.45 * w_notch))
        flare_hw_y = max(seg_hw, min(0.10 * s_xy, 0.45 * d_notch))
        m_svx_crown = (
            (np.abs(wb_step_pool[:, 0] - ix_step) <= flare_hw_x)
            & (sy * (wb_step_pool[:, 1] - cy) >= seg_pad_in)
            & (sy * (wb_step_pool[:, 1] - iy_step) <= seg_pad_out)
        )
        m_svy_crown = (
            (np.abs(wb_step_pool[:, 1] - iy_step) <= flare_hw_y)
            & (sx * (wb_step_pool[:, 0] - cx) >= seg_pad_in)
            & (sx * (wb_step_pool[:, 0] - ix_step) <= seg_pad_out)
        )
        if z_crown_step_cut is not None and wb_step_pool.shape[1] >= 3:
            vx_cr_check = seg_vx[:, 2] if float(np.percentile(seg_vx[:, 2], 90.0)) >= z_crown_step_cut else (
                wb_step_pool[m_svx_crown, 2] if int(np.count_nonzero(m_svx_crown)) > 0 else seg_vx[:, 2]
            )
            vy_cr_check = seg_vy[:, 2] if float(np.percentile(seg_vy[:, 2], 90.0)) >= z_crown_step_cut else (
                wb_step_pool[m_svy_crown, 2] if int(np.count_nonzero(m_svy_crown)) > 0 else seg_vy[:, 2]
            )
            if (
                float(np.percentile(vx_cr_check, 90.0)) < z_crown_step_cut
                or float(np.percentile(vy_cr_check, 90.0)) < z_crown_step_cut
            ):
                continue

        ix_step = _irls_huber_1d_lidar(seg_vx[:, 0], ix_step, delta=huber_delta, weights=w_step_c[m_svx])
        iy_step = _irls_huber_1d_lidar(seg_vy[:, 1], iy_step, delta=huber_delta, weights=w_step_c[m_svy])
        if wb.ndim == 2 and wb.shape[1] >= 3:
            l_cell_step = max(0.04 * s_notch, 1e-6)
            w_wb_step, n_occ_wb_step = _pou_cached(wb, "wb", l_cell_step)
            if n_occ_wb_step > n_occ_step_c:
                z01_wb, z99_wb = float(np.percentile(wb[:, 2], 1.0)), float(np.percentile(wb[:, 2], 99.0))
                if z99_wb - z01_wb >= 0.20 * s_xy:
                    zn_wb = (wb[:, 2] - z01_wb) / (z99_wb - z01_wb)
                    hw_tr = 0.040 * s_xy
                    delta_tr = 0.015 * s_xy
                    min_tr_occ = max(2.5, 0.004 * n_occ_wb_step)
                    m_vx_tr = (
                        (np.abs(wb[:, 0] - ix_step) <= hw_tr)
                        & (sy * (wb[:, 1] - cy) >= seg_pad_in)
                        & (sy * (wb[:, 1] - iy_step) <= -2.0 * seg_pad_in)
                        & (zn_wb <= 0.72)
                    )
                    if float(np.sum(w_wb_step[m_vx_tr])) >= min_tr_occ:
                        sub_vx_tr = wb[m_vx_tr, 0]
                        w_vx_tr = w_wb_step[m_vx_tr]
                        ix_tr = _irls_huber_1d_lidar(
                            sub_vx_tr,
                            _weighted_median_1d(sub_vx_tr, w_vx_tr),
                            delta=delta_tr,
                            weights=w_vx_tr,
                        )
                        if abs(ix_tr - ix_step) <= 0.020 * s_notch:
                            ix_step = float(ix_tr)
                    m_vy_tr = (
                        (np.abs(wb[:, 1] - iy_step) <= hw_tr)
                        & (sx * (wb[:, 0] - cx) >= seg_pad_in)
                        & (sx * (wb[:, 0] - ix_step) <= -2.0 * seg_pad_in)
                        & (zn_wb <= 0.72)
                    )
                    if float(np.sum(w_wb_step[m_vy_tr])) >= min_tr_occ:
                        sub_vy_tr = wb[m_vy_tr, 1]
                        w_vy_tr = w_wb_step[m_vy_tr]
                        iy_tr = _irls_huber_1d_lidar(
                            sub_vy_tr,
                            _weighted_median_1d(sub_vy_tr, w_vy_tr),
                            delta=delta_tr,
                            weights=w_vy_tr,
                        )
                        if abs(iy_tr - iy_step) <= 0.020 * s_notch:
                            iy_step = float(iy_tr)

        # Verify notch interior is genuinely empty and outer corner wall segments are absent
        m_notch_interior = (
            (sx * (wb_step_pool[:, 0] - cx) >= seg_pad_out)
            & (sx * (wb_step_pool[:, 0] - ix_step) <= -flare_hw_x)
            & (sy * (wb_step_pool[:, 1] - cy) >= seg_pad_out)
            & (sy * (wb_step_pool[:, 1] - iy_step) <= -flare_hw_y)
        )
        if z_cr_search is not None and wb_step_pool.shape[1] >= 3:
            m_notch_interior &= wb_step_pool[:, 2] >= z_cr_search
        m_outer_corner_x = (
            (np.abs(wb_step_pool[:, 0] - cx) <= seg_hw)
            & (sy * (wb_step_pool[:, 1] - cy) >= seg_pad_out)
            & (sy * (wb_step_pool[:, 1] - iy_step) <= -seg_pad_out)
        )
        m_outer_corner_y = (
            (np.abs(wb_step_pool[:, 1] - cy) <= seg_hw)
            & (sx * (wb_step_pool[:, 0] - cx) >= seg_pad_out)
            & (sx * (wb_step_pool[:, 0] - ix_step) <= -seg_pad_out)
        )
        notch_occ = float(np.sum(w_step_c[m_notch_interior]))
        removed_outer_occ = float(np.sum(w_step_c[m_outer_corner_x])) + float(
            np.sum(w_step_c[m_outer_corner_y])
        )
        step_occ = float(np.sum(w_step_c[m_svx])) + float(np.sum(w_step_c[m_svy]))
        if notch_occ > 0.35 * step_occ or removed_outer_occ >= 0.50 * step_occ:
            continue
        if z_crown_step_cut is not None and wb_step_pool.shape[1] >= 3:
            m_top_pool = wb_step_pool[:, 2] >= z_crown_step_cut
            rem_top_occ = float(np.sum(w_step_c[m_outer_corner_x & m_top_pool])) + float(
                np.sum(w_step_c[m_outer_corner_y & m_top_pool])
            )
            step_top_occ = float(np.sum(w_step_c[m_svx_crown & m_top_pool])) + float(
                np.sum(w_step_c[m_svy_crown & m_top_pool])
            )
            min_step_top_occ = min(6.0, max(2.0, 0.008 * n_occ_step_c))
            if step_top_occ < min_step_top_occ or rem_top_occ >= 0.45 * step_top_occ:
                continue

        l_cell_inline = max(0.04 * s_notch, 1e-9)
        perim_inline = max(2.0 * (span_x_env + span_y_env), 1e-9)
        n_eff_inline = max(perim_inline / l_cell_inline, 4.0)
        m_perim_inline = (
            (np.abs(wb_step_pool[:, 0] - x0_env) <= seg_hw)
            | (np.abs(wb_step_pool[:, 0] - x1_env) <= seg_hw)
            | (np.abs(wb_step_pool[:, 1] - y0_env) <= seg_hw)
            | (np.abs(wb_step_pool[:, 1] - y1_env) <= seg_hw)
        )
        perim_wall_occ = float(np.sum(w_step_c[m_perim_inline]))
        rho_perim_col = max(perim_wall_occ / n_eff_inline, 1e-3)
        mdl_penalty = float(0.5 * 2.0 * np.log(n_eff_inline) * rho_perim_col)
        score = float(step_occ - removed_outer_occ - 2.0 * notch_occ) - mdl_penalty
        if score > 0.0:
            if cname == "bl":
                corner_poly = np.array(
                    [[ix_step, y0_env], [x1_env, y0_env], [x1_env, y1_env], [x0_env, y1_env], [x0_env, iy_step], [ix_step, iy_step]],
                    dtype=float,
                )
            elif cname == "br":
                corner_poly = np.array(
                    [[x0_env, y0_env], [ix_step, y0_env], [ix_step, iy_step], [x1_env, iy_step], [x1_env, y1_env], [x0_env, y1_env]],
                    dtype=float,
                )
            elif cname == "tr":
                corner_poly = np.array(
                    [[x0_env, y0_env], [x1_env, y0_env], [x1_env, iy_step], [ix_step, iy_step], [ix_step, y1_env], [x0_env, y1_env]],
                    dtype=float,
                )
            else:
                corner_poly = np.array(
                    [[x0_env, y0_env], [x1_env, y0_env], [x1_env, y1_env], [ix_step, y1_env], [ix_step, iy_step], [x0_env, iy_step]],
                    dtype=float,
                )
            corner_cands.append((score, corner_poly))

    rect_ring = np.array([[x0_cont, y0_cont], [x1_cont, y0_cont], [x1_cont, y1_cont], [x0_cont, y1_cont]], dtype=float)
    corner_cands.sort(key=lambda item: -item[0])
    for _c_sc, _c_poly in corner_cands:
        l_cands.append(_c_poly)
    occ_l = fit_missing_corner_l_shape(wb_step_pool, return_info=True, trajectory=traj_leveled)
    if occ_l is not None:
        l_cands.append(np.asarray(occ_l[0] if isinstance(occ_l, tuple) else occ_l, dtype=float))

    def _p_bound_l(ax_b: int, sign_b: float) -> float:
        if traj_leveled is not None and len(traj_leveled) > 0:
            t_pr = sign_b * traj_leveled[:, ax_b]
            return max(float(np.median(t_pr)), float(np.percentile(t_pr, 90.0)))
        return float(sign_b * float(np.median(wb_bayes[:, ax_b])))

    edge_env_tol = 0.02 * s_xy
    best_accepted_poly: np.ndarray | None = None
    best_accepted_j = float("inf")
    for l_poly_raw in l_cands:
        l_poly_raw = l_poly_raw.copy()
        if len(l_poly_raw) != 6:
            continue
        l_edges_len_init = [
            float(np.linalg.norm(l_poly_raw[(k + 1) % 6] - l_poly_raw[k]))
            for k in range(6)
        ]
        min_edge_init = max(min(l_edges_len_init), 1e-6)
        snap_env_tol_x = min(0.04 * span_x_env, 0.35 * min_edge_init)
        snap_env_tol_y = min(0.04 * span_y_env, 0.35 * min_edge_init)
        lx_min, ly_min = l_poly_raw.min(axis=0)
        lx_max, ly_max = l_poly_raw.max(axis=0)
        m_xmin = np.isclose(l_poly_raw[:, 0], lx_min, atol=snap_env_tol_x)
        m_xmax = np.isclose(l_poly_raw[:, 0], lx_max, atol=snap_env_tol_x)
        m_ymin = np.isclose(l_poly_raw[:, 1], ly_min, atol=snap_env_tol_y)
        m_ymax = np.isclose(l_poly_raw[:, 1], ly_max, atol=snap_env_tol_y)
        l_poly_raw[m_xmin, 0] = x0_env
        l_poly_raw[m_xmax, 0] = x1_env
        l_poly_raw[m_ymin, 1] = y0_env
        l_poly_raw[m_ymax, 1] = y1_env

        # Evaluate MDL/BIC on the coherent crown-frame L-polygon candidate first.
        l_poly = close_orthogonal_polygon(l_poly_raw)
        if l_poly is not None and len(l_poly) == 6:
            bx_lo, by_lo = l_poly.min(axis=0)
            bx_hi, by_hi = l_poly.max(axis=0)
            pts_mdl_eval = pts_arr if (pts_arr.ndim == 2 and pts_arr.shape[1] >= 3 and len(pts_arr) >= 30) else wb_in_box_full
            _j_l, mdl_info = compute_scale_invariant_polygon_mdl_bic(
                pts_mdl_eval,
                l_poly,
                height_m=float(height_m),
                box_limits=(float(bx_lo), float(bx_hi), float(by_lo), float(by_hi)),
                ray_bundle=ray_bundle,
                trajectory_xy=traj_leveled,
                z_split=z_split_val,
                wb_3d=wb_in_box_full,
                return_details=True,
                _precomp=mdl_precomp_env,
            )
            if mdl_info.get("accept_m6", False):
                cand_hints = _hints_from_ring(l_poly @ R_m_applied)
                if len(cand_hints) == 6 and float(_j_l) < best_accepted_j:
                    best_accepted_j = float(_j_l)
                    best_accepted_poly = l_poly.copy()

    if best_accepted_poly is not None:
        l_poly_u = best_accepted_poly.copy()
        poly_env_ref = l_poly_u.copy()
        lx_u_min, ly_u_min = l_poly_u.min(axis=0)
        lx_u_max, ly_u_max = l_poly_u.max(axis=0)
        l_edges_u = [
            float(np.linalg.norm(l_poly_u[(k + 1) % 6] - l_poly_u[k]))
            for k in range(6)
        ]
        min_edge_u = max(min(l_edges_u), 1e-6)
        snap_u_x = min(0.04 * span_x_env, 0.35 * min_edge_u)
        snap_u_y = min(0.04 * span_y_env, 0.35 * min_edge_u)
        m_xmin = np.isclose(l_poly_u[:, 0], lx_u_min, atol=snap_u_x)
        m_xmax = np.isclose(l_poly_u[:, 0], lx_u_max, atol=snap_u_x)
        m_ymin = np.isclose(l_poly_u[:, 1], ly_u_min, atol=snap_u_y)
        m_ymax = np.isclose(l_poly_u[:, 1], ly_u_max, atol=snap_u_y)
        min_step_clear = 0.10 * min(0.50 * s_xy, min_edge_u)

        mid_xs = l_poly_u[~(m_xmin | m_xmax), 0]
        mid_ys = l_poly_u[~(m_ymin | m_ymax), 1]
        if len(mid_xs) > 0 and len(mid_ys) > 0:
            ix_crown = float(np.median(mid_xs))
            iy_crown = float(np.median(mid_ys))

            if bayes_bounds is not None:
                (x0_b, x1_b), (y0_b, y1_b) = bayes_bounds
                x0_full, x1_full, y0_full, y1_full = float(x0_b), float(x1_b), float(y0_b), float(y1_b)
                if x0_b > ix_crown - min_step_clear or x1_b < ix_crown + min_step_clear:
                    y0_f = _solve_bayesian_4wall_side(
                        wb_bayes, 1, -1.0, _p_bound_l(1, -1.0), (float(x0_env), float(x1_env)), s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                    )
                    y1_f = _solve_bayesian_4wall_side(
                        wb_bayes, 1, +1.0, _p_bound_l(1, +1.0), (float(x0_env), float(x1_env)), s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                    )
                    if y0_f is not None:
                        y0_full = float(y0_f)
                    if y1_f is not None:
                        y1_full = float(y1_f)
                if y0_b > iy_crown - min_step_clear or y1_b < iy_crown + min_step_clear:
                    x0_f = _solve_bayesian_4wall_side(
                        wb_bayes, 0, -1.0, _p_bound_l(0, -1.0), (float(y0_env), float(y1_env)), s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                    )
                    x1_f = _solve_bayesian_4wall_side(
                        wb_bayes, 0, +1.0, _p_bound_l(0, +1.0), (float(y0_env), float(y1_env)), s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                    )
                    if x0_f is not None:
                        x0_full = float(x0_f)
                    if x1_f is not None:
                        x1_full = float(x1_f)
                for e_idx in range(6):
                    pa_ref = poly_env_ref[e_idx]
                    pb_ref = poly_env_ref[(e_idx + 1) % 6]
                    if abs(pb_ref[0] - pa_ref[0]) < abs(pb_ref[1] - pa_ref[1]):
                        x_mid = 0.5 * (pa_ref[0] + pb_ref[0])
                        if abs(pb_ref[1] - pa_ref[1]) >= 0.92 * span_y_env:
                            if abs(x_mid - x0_env) <= edge_env_tol and x0_full <= ix_crown - min_step_clear:
                                l_poly_u[m_xmin, 0] = float(x0_full)
                            elif abs(x_mid - x1_env) <= edge_env_tol and x1_full >= ix_crown + min_step_clear:
                                l_poly_u[m_xmax, 0] = float(x1_full)
                    else:
                        y_mid = 0.5 * (pa_ref[1] + pb_ref[1])
                        if abs(pb_ref[0] - pa_ref[0]) >= 0.92 * span_x_env:
                            if abs(y_mid - y0_env) <= edge_env_tol and y0_full <= iy_crown - min_step_clear:
                                l_poly_u[m_ymin, 1] = float(y0_full)
                            elif abs(y_mid - y1_env) <= edge_env_tol and y1_full >= iy_crown + min_step_clear:
                                l_poly_u[m_ymax, 1] = float(y1_full)
                for e_idx in range(6):
                    pa_ref = poly_env_ref[e_idx]
                    pb_ref = poly_env_ref[(e_idx + 1) % 6]
                    pa = l_poly_u[e_idx]
                    pb = l_poly_u[(e_idx + 1) % 6]
                    if abs(pb_ref[0] - pa_ref[0]) < abs(pb_ref[1] - pa_ref[1]):
                        x_mid = 0.5 * (pa_ref[0] + pb_ref[0])
                        if abs(pb_ref[1] - pa_ref[1]) < 0.92 * span_y_env:
                            ys_span = (float(min(pa[1], pb[1])), float(max(pa[1], pb[1])))
                            if abs(x_mid - x0_env) <= edge_env_tol:
                                if abs(x0_env - x0_b) <= 0.04 * s_xy and x0_b <= ix_crown - min_step_clear:
                                    x0_seg = float(x0_b)
                                else:
                                    x0_seg = _solve_bayesian_4wall_side(
                                        wb_bayes, 0, -1.0, _p_bound_l(0, -1.0), ys_span, s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                                    )
                                if x0_seg is not None and x0_seg <= ix_crown - min_step_clear:
                                    l_poly_u[m_xmin, 0] = float(x0_seg)
                            elif abs(x_mid - x1_env) <= edge_env_tol:
                                if abs(x1_env - x1_b) <= 0.04 * s_xy and x1_b >= ix_crown + min_step_clear:
                                    x1_seg = float(x1_b)
                                else:
                                    x1_seg = _solve_bayesian_4wall_side(
                                        wb_bayes, 0, +1.0, _p_bound_l(0, +1.0), ys_span, s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                                    )
                                if x1_seg is not None and x1_seg >= ix_crown + min_step_clear:
                                    l_poly_u[m_xmax, 0] = float(x1_seg)
                    else:
                        y_mid = 0.5 * (pa_ref[1] + pb_ref[1])
                        if abs(pb_ref[0] - pa_ref[0]) < 0.92 * span_x_env:
                            xs_span = (float(min(pa[0], pb[0])), float(max(pa[0], pb[0])))
                            if abs(y_mid - y0_env) <= edge_env_tol:
                                if abs(y0_env - y0_b) <= 0.04 * s_xy and y0_b <= iy_crown - min_step_clear:
                                    y0_seg = float(y0_b)
                                else:
                                    y0_seg = _solve_bayesian_4wall_side(
                                        wb_bayes, 1, -1.0, _p_bound_l(1, -1.0), xs_span, s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                                    )
                                if y0_seg is not None and y0_seg <= iy_crown - min_step_clear:
                                    l_poly_u[m_ymin, 1] = float(y0_seg)
                            elif abs(y_mid - y1_env) <= edge_env_tol:
                                if abs(y1_env - y1_b) <= 0.04 * s_xy and y1_b >= iy_crown + min_step_clear:
                                    y1_seg = float(y1_b)
                                else:
                                    y1_seg = _solve_bayesian_4wall_side(
                                        wb_bayes, 1, +1.0, _p_bound_l(1, +1.0), xs_span, s_xy, dtof_s5=dtof_s5_arr, ray_bundle=ray_bundle
                                    )
                                if y1_seg is not None and y1_seg >= iy_crown + min_step_clear:
                                    l_poly_u[m_ymax, 1] = float(y1_seg)

            # Symmetric PoU-weighted median + Huber IRLS Z-flare deskew for inner step walls (ix, iy)
            if wb_in_box_full.ndim == 2 and wb_in_box_full.shape[1] >= 3 and len(wb_in_box_full) > 0:
                z01_u = float(np.percentile(wb_in_box_full[:, 2], 1.0))
                z99_u = float(np.percentile(wb_in_box_full[:, 2], 99.0))
                h_u = z99_u - z01_u
                x0_u = float(np.median(l_poly_u[m_xmin, 0]))
                x1_u = float(np.median(l_poly_u[m_xmax, 0]))
                y0_u = float(np.median(l_poly_u[m_ymin, 1]))
                y1_u = float(np.median(l_poly_u[m_ymax, 1]))
                s_u = max(min(x1_u - x0_u, y1_u - y0_u), 1e-6)
                if h_u >= 0.20 * s_u:
                    zn_u = (wb_in_box_full[:, 2] - z01_u) / h_u
                    l_cell_u = max(0.06 * s_u, 1e-6)
                    gx_u = (float(np.min(wb_in_box_full[:, 0])), float(np.max(wb_in_box_full[:, 0])))
                    gy_u = (float(np.min(wb_in_box_full[:, 1])), float(np.max(wb_in_box_full[:, 1])))
                    w_u, n_occ_u = _pou_cell_weights_3d(wb_in_box_full, gx_u, gy_u, l_cell_u)
                    min_wing_occ = max(2.0, 0.005 * n_occ_u)
                    miss_bl = not bool(np.any(m_xmin & m_ymin))
                    miss_br = not bool(np.any(m_xmax & m_ymin))
                    miss_tl = not bool(np.any(m_xmin & m_ymax))
                    sx_i = 1.0 if (miss_bl or miss_tl) else -1.0
                    sy_i = 1.0 if (miss_bl or miss_br) else -1.0
                    cx_u = x0_u if sx_i > 0.0 else x1_u
                    x_opp_u = x1_u if sx_i > 0.0 else x0_u
                    cy_u = y0_u if sy_i > 0.0 else y1_u
                    y_opp_u = y1_u if sy_i > 0.0 else y0_u
                    m_step_x_verts = ~(m_xmin | m_xmax)
                    m_step_y_verts = ~(m_ymin | m_ymax)
                    wing_specs = (
                        (0, sx_i, cx_u, x_opp_u, ix_crown, sy_i, cy_u, iy_crown, m_step_x_verts),
                        (1, sy_i, cy_u, y_opp_u, iy_crown, sx_i, cx_u, ix_crown, m_step_y_verts),
                    )
                    for ax_w, s_ax, c_ax, opp_ax, cur_val, s_perp, c_perp, cur_perp, m_verts in wing_specs:
                        m_wing = (
                            (s_perp * (wb_in_box_full[:, 1 - ax_w] - c_perp) >= 0.035 * s_u)
                            & (s_perp * (wb_in_box_full[:, 1 - ax_w] - cur_perp) <= -0.03 * s_u)
                            & ((-s_ax) * (wb_in_box_full[:, ax_w] - opp_ax) >= 0.12 * s_u)
                        )
                        m_w_lo = m_wing & (zn_u >= 0.05) & (zn_u < 0.28)
                        m_w_up = m_wing & (zn_u >= 0.45) & (zn_u < 0.75)
                        if (
                            float(np.sum(w_u[m_w_lo])) >= min_wing_occ
                            and float(np.sum(w_u[m_w_up])) >= min_wing_occ
                        ):
                            def _dominant_wall_mode_1d(vals_1d: np.ndarray, wts_1d: np.ndarray) -> float:
                                p_min, p_max = float(np.min(vals_1d)), float(np.max(vals_1d))
                                if p_max - p_min <= 0.01 * s_u:
                                    return _weighted_median_1d(vals_1d, wts_1d)
                                n_g = max(64, int(round((p_max - p_min) / max(0.004 * s_u, 1e-6))) + 1)
                                g_1d = np.linspace(p_min, p_max, n_g)
                                kde_1d = _eval_continuous_kde_1d(
                                    vals_1d,
                                    g_1d,
                                    bandwidth=0.0125 * s_u,
                                    window_scale=0.035 * s_u,
                                    weights=wts_1d,
                                )
                                pk_val = float(g_1d[int(np.argmax(kde_1d))])
                                in_pk = np.abs(vals_1d - pk_val) <= 0.045 * s_u
                                if np.any(in_pk):
                                    return _irls_huber_1d_lidar(
                                        vals_1d[in_pk],
                                        pk_val,
                                        delta=0.015 * s_u,
                                        weights=wts_1d[in_pk],
                                    )
                                return pk_val

                            v_lo = _dominant_wall_mode_1d(wb_in_box_full[m_w_lo, ax_w], w_u[m_w_lo])
                            v_up = _dominant_wall_mode_1d(wb_in_box_full[m_w_up, ax_w], w_u[m_w_up])
                            v_plumb = 0.5 * (v_lo + v_up)
                            m_plumb_z = m_wing & (zn_u >= 0.05) & (zn_u < 0.65)
                            occ_cur_plumb = float(np.sum(w_u[m_plumb_z & (np.abs(wb_in_box_full[:, ax_w] - cur_val) <= 0.025 * s_u)]))
                            occ_v_plumb = float(np.sum(w_u[m_plumb_z & (np.abs(wb_in_box_full[:, ax_w] - v_plumb) <= 0.025 * s_u)]))
                            is_lin_flare = (
                                (-s_ax) * (v_up - v_lo) >= 0.05 * s_u
                                and (-s_ax) * (cur_val - v_lo) >= 0.05 * s_u
                            )
                            is_crown_flare = (
                                abs(v_up - v_lo) <= 0.025 * s_u
                                and (-s_ax) * (cur_val - v_plumb) >= 0.04 * s_u
                                and occ_v_plumb >= min_wing_occ
                                and occ_cur_plumb < 0.15 * occ_v_plumb
                            )
                            if is_lin_flare or is_crown_flare:
                                v_target = v_lo if is_lin_flare else v_plumb
                                lo_clip = min(c_ax, opp_ax) + 0.08 * s_u
                                hi_clip = max(c_ax, opp_ax) - 0.08 * s_u
                                if lo_clip < v_target < hi_clip:
                                    l_poly_u[m_verts, ax_w] = float(v_target)

        l_poly_closed = close_orthogonal_polygon(l_poly_u)
        if l_poly_closed is None or len(l_poly_closed) != 6:
            l_poly_closed = best_accepted_poly
        final_hints = _hints_from_ring(l_poly_closed @ R_m_applied)
        if len(final_hints) == 6:
            return final_hints

    if bayes_bounds is not None:
        (x0_b, x1_b), (y0_b, y1_b) = bayes_bounds
        rect_ring = np.array(
            [[x0_b, y0_b], [x1_b, y0_b], [x1_b, y1_b], [x0_b, y1_b]], dtype=float
        )
    else:
        rect_ring = np.array(
            [[x0_env, y0_env], [x1_env, y0_env], [x1_env, y1_env], [x0_env, y1_env]], dtype=float
        )
    return _hints_from_ring(rect_ring @ R_m_applied)



def extract_pure_lidar_topology_walls(
    pts: np.ndarray,
    kept: np.ndarray,
    traj_leveled: np.ndarray | None,
    height_m: float,
    *,
    has_keepouts: bool = False,
    dtof_s5_xyz: np.ndarray | None = None,
    z_split: float | None = None,
    doorway_choke_applied: bool = False,
    foreground_fixture_pts: np.ndarray | None = None,
    ray_bundle: OrientedRayBundle | None = None,
) -> list[tuple[np.ndarray, float]] | None:
    """Extract 4-wall or 6-wall (L-shape) forced wall positions from Pure LiDAR + Depthor TSDF cloud."""
    hints = _extract_pure_lidar_topology_wall_hints(
        pts,
        kept,
        traj_leveled,
        height_m,
        has_keepouts=has_keepouts,
        dtof_s5_xyz=dtof_s5_xyz,
        z_split=z_split,
        doorway_choke_applied=doorway_choke_applied,
        foreground_fixture_pts=foreground_fixture_pts,
        ray_bundle=ray_bundle,
    )
    if hints is None:
        return None
    return [(h.n, float(h.pos_hint)) for h in hints]


def extract_room_dimensions(
    vertices: np.ndarray,
    triangles: np.ndarray | None = None,
    dtof_s5_points: np.ndarray | None = None,
    trajectory: np.ndarray | None = None,
) -> dict:
    """Extract room dimensions and wall segments from 3D mesh vertices or point cloud."""
    pts = np.asarray(vertices, dtype=float)
    if pts.ndim != 2 or len(pts) < 10:
        return {"vertices": {}, "walls": []}
    height_m = (
        float(np.percentile(pts[:, 2], 99.0) - np.percentile(pts[:, 2], 1.0))
        if pts.shape[1] >= 3
        else DEFAULT_HEIGHT_M
    )
    if not np.isfinite(height_m) or height_m < 0.5:
        height_m = DEFAULT_HEIGHT_M

    forced_pure = extract_pure_lidar_topology_walls(
        pts,
        pts,
        trajectory,
        float(height_m),
        has_keepouts=False,
        dtof_s5_xyz=dtof_s5_points,
    )
    if forced_pure is not None and len(forced_pure) == 6:
        l_layout = _layout_from_forced_l_walls(forced_pure, height_m)
        verts = l_layout.get("vertices", {})
        for w in l_layout.get("walls", []):
            j = w.get("joints", [])
            if len(j) >= 2 and j[0] in verts and j[1] in verts:
                p0 = np.array(verts[j[0]], dtype=float)
                p1 = np.array(verts[j[1]], dtype=float)
                w_len = float(np.linalg.norm(p1 - p0))
                w["length"] = w_len
                w["length_meters"] = w_len
        return l_layout
    elif forced_pure is not None and len(forced_pure) == 4:
        lines = []
        for n_xy, pos in forced_pure:
            n_xy = np.asarray(n_xy, dtype=float).reshape(-1)[:2]
            nrm = float(np.linalg.norm(n_xy))
            if nrm > GRAVITY_NORM_EPS:
                n_xy = n_xy / nrm
            lines.append((float(n_xy[0]), float(n_xy[1]), float(-pos)))
        corners = []
        for i in range(4):
            a1, b1, d1 = lines[i]
            a2, b2, d2 = lines[(i + 1) % 4]
            p = intersect_lines_2d(a1, b1, d1, a2, b2, d2)
            if p is not None:
                corners.append(p)
        if len(corners) == 4:
            xy = np.stack(corners, axis=0)
            if _signed_shoelace(xy) < 0.0:
                xy = xy[::-1]
            verts = {f"v{i}": [float(xy[i, 0]), float(xy[i, 1])] for i in range(4)}
            walls = []
            for i in range(4):
                p0 = xy[i]
                p1 = xy[(i + 1) % 4]
                w_len = float(np.linalg.norm(p1 - p0))
                walls.append({
                    "wall_index": i,
                    "joints": [f"v{i}", f"v{(i + 1) % 4}"],
                    "thickness_meters": DEFAULT_WALL_THICKNESS_M,
                    "height_meters": float(height_m),
                    "length": w_len,
                    "length_meters": w_len,
                })
            return {"vertices": verts, "walls": walls}
    return {"vertices": {}, "walls": []}


def segment_point_cloud(
    pcd: o3d.geometry.PointCloud,
    gravity: np.ndarray | None,
    trajectory: np.ndarray | None = None,
    *,
    vggt_prior: VggtPrior | None = None,
    session_dir: str | None = None,
    ray_bundle: OrientedRayBundle | None = None,
) -> tuple[dict, o3d.geometry.PointCloud]:
    o3d.utility.random.seed(42)
    _rng = np.random.default_rng(42)
    if vggt_prior is not None and hasattr(vggt_prior, "prior"):
        vggt_prior = vggt_prior.prior
    empty_pcd = o3d.geometry.PointCloud()
    vggt_diag = empty_vggt_diag()

    def _finish(layout, work_pcd):
        layout.setdefault("diagnostics", {})
        layout["diagnostics"]["vggt_prior"] = vggt_diag
        return layout, work_pcd

    if gravity is not None and not is_usable_gravity(gravity):
        res = empty_layout(gravity)
        return _finish(res, empty_pcd)

    if len(pcd.points) == 0:
        res = empty_layout(gravity)
        return _finish(res, empty_pcd)

    if (
        gravity is None
        and vggt_prior is not None
        and getattr(vggt_prior, "frame", "") == "occupancy"
    ):
        work = o3d.geometry.PointCloud(pcd)
        pts_init = np.asarray(work.points, dtype=float)
        height_m = (
            float(estimate_ceiling_height(pts_init[:, 2], DEFAULT_HEIGHT_M))
            if len(pts_init)
            else DEFAULT_HEIGHT_M
        )
        if height_m < 0.08 or not np.isfinite(height_m):
            height_m = DEFAULT_HEIGHT_M
        level_frame = {
            "from": "occupancy",
            "to": "floor_z0",
            "rotation_3x3": np.eye(3).tolist(),
            "translation": [0.0, 0.0, 0.0],
            "floor_tilt_rejected": False,
            "detected_tilt_deg": 0.0,
            "fallback_to_gravity_locked": True,
        }
    else:
        work, height_m, level_frame = prepare_leveled_cloud(pcd, gravity)
    pts = np.asarray(work.points, dtype=float)
    if len(pts) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, empty_pcd)

    dtof_height_m: float | None = None
    if session_dir and gravity is not None:
        dtof_height_m = _extract_ceiling_height_from_dtof(
            session_dir, trajectory, gravity, level_frame
        )
    cloud_height_m = float(height_m)
    if dtof_height_m is not None and float(dtof_height_m) >= 0.08 and np.isfinite(dtof_height_m):
        height_m = float(round(float(dtof_height_m), VERTEX_DECIMALS))
        cloud_height_m = min(cloud_height_m, height_m)
    z_max_cloud = float(np.max(pts[:, 2])) if len(pts) else 0.0

    traj_source = trajectory
    if (
        traj_source is None
        and vggt_prior is not None
        and getattr(vggt_prior, "frame", "") != "occupancy"
        and getattr(vggt_prior, "t_vio", None) is not None
        and len(vggt_prior.t_vio) >= 10
    ):
        traj_source = vggt_prior.t_vio

    traj_leveled_for_choke = None
    if traj_source is not None:
        traj_arr = np.asarray(traj_source, dtype=float)
        if session_dir and gravity is not None and traj_arr.ndim == 2 and traj_arr.shape[1] >= 3:
            from app.services.vio_core.pose_graph_optimizer import resolve_pre_pgo_trajectory_for_choke

            traj_arr = resolve_pre_pgo_trajectory_for_choke(traj_arr, session_dir)
        if traj_arr.ndim == 2 and traj_arr.shape[0] and traj_arr.shape[1] >= 3:
            g = np.asarray(gravity, dtype=float).reshape(3) if gravity is not None else None
            r_align = np.eye(3) if g is None else align_rotation(g / np.linalg.norm(g))
            cam_work = traj_arr @ r_align.T
            R_floor = np.array(level_frame.get("rotation_3x3", np.eye(3)), dtype=float)
            t_floor = np.array(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=float)
            cam_leveled_3d = (cam_work @ R_floor.T) + t_floor
            traj_leveled_for_choke = cam_leveled_3d[:, :2]
        elif traj_arr.ndim == 2 and traj_arr.shape[0] and traj_arr.shape[1] == 2:
            traj_leveled_for_choke = traj_arr[:, :2]

    ray_bundle_leveled: OrientedRayBundle | None = None
    if ray_bundle is not None:
        g_rb = np.asarray(gravity, dtype=float).reshape(3) if gravity is not None else None
        r_align_rb = np.eye(3) if g_rb is None else align_rotation(g_rb / np.linalg.norm(g_rb))
        R_floor_rb = np.array(level_frame.get("rotation_3x3", np.eye(3)), dtype=float)
        t_floor_rb = np.array(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=float)
        ray_bundle_leveled = ray_bundle.subsample(16000).transformed_3d(R_floor_rb @ r_align_rb, t_floor_rb)

    skip_hough = bool(
        vggt_prior is not None and getattr(vggt_prior, "frame", "") == "occupancy"
    )
    R_yaw_2x2 = np.eye(2)
    yaw = 0.0
    line_count = 0
    if not skip_hough:
        wb_init = slice_wall_band(pts, cloud_height_m)
        if len(wb_init) >= 50:
            yaw_3d = detect_manhattan_yaw(wb_init, up_axis=2) if wb_init.shape[1] >= 3 else 0.0
            _, yaw_h, line_count = apply_hough_yaw(wb_init)
            if vggt_prior is not None and line_count == 0 and abs(yaw_h) >= 25.0:
                yaw_h = 0.0
            if abs(yaw_3d) > 0.25:
                yaw = float(yaw_3d)
                if line_count >= 50 and abs(yaw_h - yaw_3d) > 5.0:
                    def _yaw_kde_pk(y_cand: float) -> float:
                        th_c = np.radians(y_cand)
                        cc, sc = np.cos(th_c), np.sin(th_c)
                        wbr_c = wb_init[:, :2] @ np.array([[cc, -sc], [sc, cc]], dtype=float).T
                        pk_c = 0.0
                        for ax_c in (0, 1):
                            vc = wbr_c[:, ax_c]
                            s_c = max(1e-3, float(np.percentile(vc, 98.0) - np.percentile(vc, 2.0)))
                            gc = np.linspace(float(np.percentile(vc, 0.5)) - 0.04 * s_c, float(np.percentile(vc, 99.5)) + 0.04 * s_c, 120)
                            kc = _eval_continuous_kde_1d(vc, gc, bandwidth=0.012 * s_c, window_scale=0.03 * s_c)
                            pk_c += float(np.max(kc)) * s_c if len(kc) else 0.0
                        return pk_c
                    def _yaw_bbox_area(y_cand: float) -> float:
                        th_c = np.radians(y_cand)
                        cc, sc = np.cos(th_c), np.sin(th_c)
                        wbr_c = wb_init[:, :2] @ np.array([[cc, -sc], [sc, cc]], dtype=float).T
                        sp_c = np.percentile(wbr_c, 98.0, axis=0) - np.percentile(wbr_c, 2.0, axis=0)
                        return float(sp_c[0] * sp_c[1])
                    pk_3d_ref = _yaw_kde_pk(float(yaw_3d))
                    area_3d_ref = _yaw_bbox_area(float(yaw_3d))
                    cands_h = np.linspace(float(yaw_h) - 3.0, float(yaw_h) + 3.0, 25)
                    valid_h = [
                        (float(c), _yaw_kde_pk(float(c)))
                        for c in cands_h
                        if _yaw_bbox_area(float(c)) < 0.96 * area_3d_ref
                    ]
                    if valid_h:
                        cand_yaw_h, best_pk_h = max(valid_h, key=lambda item: item[1])
                        if best_pk_h > 1.08 * pk_3d_ref:
                            yaw = cand_yaw_h
                            if yaw > 45.0:
                                yaw -= 90.0
                            elif yaw <= -45.0:
                                yaw += 90.0
                else:
                    line_count = max(line_count, 2)
            else:
                yaw = float(yaw_h)
            if abs(yaw) > 1e-6:
                theta = np.radians(yaw)
                c, s = np.cos(theta), np.sin(theta)
                R_yaw_3x3 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
                R_yaw_2x2 = np.array([[c, -s], [s, c]], dtype=float)
                pts = pts @ R_yaw_3x3.T
                work.points = o3d.utility.Vector3dVector(pts)
                if work.has_normals() and len(work.normals) == len(pts):
                    n_rot = np.asarray(work.normals, dtype=float) @ R_yaw_3x3.T
                    work.normals = o3d.utility.Vector3dVector(n_rot)
                if "rotation_3x3" in level_frame:
                    R_prev = np.array(level_frame["rotation_3x3"], dtype=float)
                    R_combined = R_yaw_3x3 @ R_prev
                    level_frame["rotation_3x3"] = [
                        [float(R_combined[i, j]) for j in range(3)] for i in range(3)
                    ]
                if "translation" in level_frame:
                    t_prev = np.array(level_frame["translation"], dtype=float)
                    t_rot = R_yaw_3x3 @ t_prev
                    level_frame["translation"] = [float(x) for x in t_rot]
                if traj_leveled_for_choke is not None:
                    traj_leveled_for_choke = traj_leveled_for_choke @ R_yaw_2x2.T
                if ray_bundle_leveled is not None:
                    ray_bundle_leveled = ray_bundle_leveled.rotated_xy(R_yaw_2x2)

    traj_leveled_pre_yaw = traj_leveled_for_choke

    if vggt_prior is None or getattr(vggt_prior, "frame", "") != "occupancy":
        work = filter_wall_aperture_leakage(work, cloud_height_m, trajectory=traj_leveled_for_choke)
    pts = np.asarray(work.points, dtype=float)
    if len(pts) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, empty_pcd)

    pts_structural, foreground_fixture_pts, _fixture_sep_info = (
        separate_foreground_fixtures_from_walls(pts, float(cloud_height_m))
    )
    slice_pts = slice_wall_band(pts_structural, cloud_height_m)
    if len(slice_pts) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, work)

    _h_pr = max(float(cloud_height_m), 1e-3)
    _n_fl_pr = int(np.count_nonzero(np.abs(pts[:, 2]) <= 0.05 * _h_pr))
    _z_p99_pr = float(np.percentile(pts[:, 2], 99.0))
    _n_cl_pr = int(np.count_nonzero((pts[:, 2] >= 0.96 * _h_pr) & (pts[:, 2] <= 1.04 * _h_pr)))
    _n_uw_pr = int(np.count_nonzero((pts[:, 2] >= 0.65 * _h_pr) & (pts[:, 2] <= 0.90 * _h_pr)))
    has_verified_vertical_enclosure = bool(
        _n_fl_pr >= 50
        and (
            (dtof_height_m is not None and float(dtof_height_m) >= 0.08 and np.isfinite(dtof_height_m))
            or (
                abs(_z_p99_pr - _h_pr) <= 0.08 * _h_pr
                and _n_cl_pr >= 50
                and _n_cl_pr >= 0.35 * max(_n_uw_pr, 1)
            )
        )
    )
    eff_occ_height_m = float(cloud_height_m) if has_verified_vertical_enclosure else None

    kept = keep_largest_occupancy_component(
        slice_pts, trajectory=traj_leveled_for_choke, height_m=eff_occ_height_m
    )
    if len(kept) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, work)

    layout_diag = {}

    choke_info = {
        "doorway_choke_applied": False,
        "choke_guard_reason": None,
    }
    alcove_l_wing_protected = False
    s_h_choke = max(eff_occ_height_m / 2.40, 1e-4) if eff_occ_height_m is not None else 1.0
    kept_before_choke = kept.copy()
    for _ in range(2):
        neck = classify_occupancy_necks(
            kept, trajectory=traj_leveled_for_choke, height_m=eff_occ_height_m
        )
        neck_kind = neck.get("neck_kind", "door")
        w_neck = float(neck.get("neck_width_m", 0.0))
        area_a = float(neck.get("area_a_m2", 0.0))
        w_ref = max(w_neck, OPEN_CORRIDOR_MIN_WIDTH_M * s_h_choke)
        is_compact_neck = (0.0 < area_a < 4.0 * (w_ref ** 2))
        is_narrow_aperture = (0.0 < w_neck < 2.0 * OPEN_CORRIDOR_MIN_WIDTH_M * s_h_choke)
        should_choke = (
            neck_kind == "door"
            or (neck_kind == "open_corridor" and is_compact_neck and is_narrow_aperture)
        )
        if should_choke and neck.get("cut_coord") is not None and neck.get("axis") is not None and pts.shape[1] >= 3:
            ax_n = int(neck["axis"])
            cut_c = float(neck["cut_coord"])
            tail_d = neck.get("tail_dir", "prefix")
            z_fl_n = float(np.percentile(pts[:, 2], 1.0))
            h_rm_n = max(float(cloud_height_m) - z_fl_n, 1e-3)
            tail_3d_mask = (pts[:, ax_n] < cut_c) if tail_d == "prefix" else (pts[:, ax_n] > cut_c)
            if int(np.count_nonzero(tail_3d_mask)) >= 25:
                tail_pts_3d = pts[tail_3d_mask]
                ortho_ax = 1 - ax_n
                o_lo = float(np.percentile(tail_pts_3d[:, ortho_ax], 5.0))
                o_hi = float(np.percentile(tail_pts_3d[:, ortho_ax], 95.0))
                sigma_n = max(0.015 * h_rm_n, 1e-4)
                lintel_3d = (
                    (np.abs(pts[:, ax_n] - cut_c) <= 2.0 * sigma_n)
                    & (pts[:, ortho_ax] >= o_lo)
                    & (pts[:, ortho_ax] <= o_hi)
                    & (pts[:, 2] >= z_fl_n + 0.82 * h_rm_n)
                    & (pts[:, 2] <= z_fl_n + 0.96 * h_rm_n)
                )
                has_lintel_3d = int(np.count_nonzero(lintel_3d)) >= max(10, int(0.05 * len(tail_pts_3d)))
                sill_3d = max(0.0, float(np.percentile(tail_pts_3d[:, 2], 5.0)) - z_fl_n)
                top_3d = max(sill_3d, float(np.percentile(tail_pts_3d[:, 2], 95.0)) - z_fl_n)
                recess_d_3d = float(np.median(np.abs(tail_pts_3d[:, ax_n] - cut_c)))

                has_closed_3walls = False
                has_interior_floor_core = False
                has_ceil_slab_core = False
                tail_wb = tail_pts_3d[
                    (tail_pts_3d[:, 2] >= z_fl_n + 0.15 * h_rm_n)
                    & (tail_pts_3d[:, 2] <= z_fl_n + 0.85 * h_rm_n)
                ]
                if len(tail_wb) >= 15:
                    end_c = (
                        float(np.percentile(tail_wb[:, ax_n], 2.0))
                        if tail_d == "prefix"
                        else float(np.percentile(tail_wb[:, ax_n], 98.0))
                    )
                    o_lo_wb = float(np.percentile(tail_wb[:, ortho_ax], 2.0))
                    o_hi_wb = float(np.percentile(tail_wb[:, ortho_ax], 98.0))
                    depth_alc = abs(end_c - cut_c)
                    width_alc = o_hi_wb - o_lo_wb
                    wall_band_tol = 2.5 * sigma_n
                    leak_mask = (
                        (tail_wb[:, ax_n] < end_c - wall_band_tol)
                        if tail_d == "prefix"
                        else (tail_wb[:, ax_n] > end_c + wall_band_tol)
                    )
                    leak_frac = float(np.count_nonzero(leak_mask)) / float(len(tail_wb))

                    def _wall_face_closed(face_t: np.ndarray, face_z: np.ndarray, span_lo: float, span_hi: float) -> bool:
                        if len(face_t) < 8 or span_hi - span_lo <= 1e-4:
                            return False
                        z_span_face = float(np.percentile(face_z, 95.0) - np.percentile(face_z, 5.0))
                        if z_span_face < 0.55 * (0.70 * h_rm_n):
                            return False
                        bins_f = np.clip(((face_t - span_lo) / (span_hi - span_lo) * 8.0).astype(int), 0, 7)
                        return int(np.count_nonzero(np.bincount(bins_f, minlength=8) > 0)) >= 5

                    if depth_alc >= 3.0 * sigma_n and width_alc >= 3.0 * sigma_n and leak_frac < 0.03:
                        ax_span_lo = min(cut_c, end_c)
                        ax_span_hi = max(cut_c, end_c)
                        m_back = np.abs(tail_wb[:, ax_n] - end_c) <= wall_band_tol
                        m_side_lo = np.abs(tail_wb[:, ortho_ax] - o_lo_wb) <= wall_band_tol
                        m_side_hi = np.abs(tail_wb[:, ortho_ax] - o_hi_wb) <= wall_band_tol
                        has_closed_3walls = (
                            _wall_face_closed(tail_wb[m_back, ortho_ax], tail_wb[m_back, 2], o_lo_wb, o_hi_wb)
                            and _wall_face_closed(tail_wb[m_side_lo, ax_n], tail_wb[m_side_lo, 2], ax_span_lo, ax_span_hi)
                            and _wall_face_closed(tail_wb[m_side_hi, ax_n], tail_wb[m_side_hi, 2], ax_span_lo, ax_span_hi)
                        )
                        if o_hi_wb - o_lo_wb > 2.0 * wall_band_tol and ax_span_hi - ax_span_lo > 2.0 * wall_band_tol:
                            m_core_xy = (
                                (tail_pts_3d[:, ortho_ax] > o_lo_wb + wall_band_tol)
                                & (tail_pts_3d[:, ortho_ax] < o_hi_wb - wall_band_tol)
                                & (tail_pts_3d[:, ax_n] > ax_span_lo + wall_band_tol)
                                & (tail_pts_3d[:, ax_n] < ax_span_hi - wall_band_tol)
                            )
                            has_interior_floor_core = bool(
                                int(np.count_nonzero(m_core_xy & (tail_pts_3d[:, 2] <= z_fl_n + 0.08 * h_rm_n))) >= 5
                                and not has_lintel_3d
                            )
                            has_ceil_slab_core = bool(
                                int(np.count_nonzero(m_core_xy & (tail_pts_3d[:, 2] >= z_fl_n + 0.92 * h_rm_n))) >= 5
                                and not has_lintel_3d
                            )

                cls_neck = classify_recessed_region_4way(
                    recess_depth_m=recess_d_3d,
                    opening_width_m=max(w_neck, o_hi - o_lo, 0.05 * h_rm_n),
                    sill_height_m=sill_3d,
                    top_height_m=top_3d,
                    room_height_m=h_rm_n,
                    sigma_surf_m=sigma_n,
                    has_coplanar_lintel_header=has_lintel_3d,
                    has_continuous_ceiling_slab=has_ceil_slab_core,
                    has_interior_floor_hits=has_interior_floor_core,
                    has_closed_side_back_walls=bool(has_closed_3walls and not has_lintel_3d),
                )
                if (
                    cls_neck.category == "ALCOVE_L_WING"
                    and cls_neck.keep_in_structural_cloud
                    and has_closed_3walls
                    and has_interior_floor_core
                    and has_ceil_slab_core
                    and not has_lintel_3d
                ):
                    should_choke = False
                    alcove_l_wing_protected = True
                    choke_info = {
                        "doorway_choke_applied": False,
                        "choke_guard_reason": "alcove_l_wing_preserved",
                    }

        if should_choke:
            kept_choked, cur_choke_info = choke_doorway_tails(
                kept,
                trajectory=traj_leveled_for_choke,
                neck=neck,
                height_m=eff_occ_height_m,
            )
            if cur_choke_info.get("doorway_choke_applied"):
                neck["neck_kind"] = "door"
                neck_kind = "door"
                kept = kept_choked
                choke_info = cur_choke_info
                break
            else:
                if not choke_info.get("doorway_choke_applied"):
                    choke_info = cur_choke_info
        else:
            if not choke_info.get("doorway_choke_applied") and choke_info.get("choke_guard_reason") != "alcove_l_wing_preserved":
                choke_info = {
                    "doorway_choke_applied": False,
                    "choke_guard_reason": f"neck_is_{neck_kind}",
                }
            if choke_info.get("choke_guard_reason") != "alcove_l_wing_preserved":
                break
    layout_diag["post_choke_point_count"] = len(kept)
    layout_diag["choke_info"] = choke_info
    if len(kept) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, work)

    kept, density_diag = clean_occupancy_projection_profile(
        kept, trajectory=traj_leveled_for_choke, height_m=eff_occ_height_m
    )
    if len(kept) == 0:
        res = empty_layout(gravity)
        res["level_frame"] = level_frame
        return _finish(res, work)
    layout_diag["density_trim_diag"] = density_diag

    if session_dir and gravity is not None:
        from app.services.vio_core.pose_graph_optimizer import (
            apply_submap_pgo_to_leveled_cloud,
            is_cloud_already_post_pgo,
        )

        if not is_cloud_already_post_pgo(session_dir):
            traj_pre_pgo = None if traj_leveled_for_choke is None else np.asarray(traj_leveled_for_choke, dtype=float).copy()
            if ray_bundle_leveled is not None and len(ray_bundle_leveled.hits_3d) > 0:
                pgo_res = apply_submap_pgo_to_leveled_cloud(
                    session_dir,
                    gravity,
                    level_frame,
                    pts,
                    kept,
                    kept_before_choke,
                    pts_structural,
                    foreground_fixture_pts,
                    traj_leveled_for_choke,
                    dtof_s5_pts=ray_bundle_leveled.hits_3d,
                )
                if len(pgo_res) == 7:
                    (
                        pts,
                        kept,
                        kept_before_choke,
                        pts_structural,
                        foreground_fixture_pts,
                        traj_leveled_for_choke,
                        rb_hits_post,
                    ) = pgo_res
                else:
                    (
                        pts,
                        kept,
                        kept_before_choke,
                        pts_structural,
                        foreground_fixture_pts,
                        traj_leveled_for_choke,
                    ) = pgo_res
                    rb_hits_post = ray_bundle_leveled.hits_3d.copy()
                rb_delta = np.asarray(rb_hits_post, dtype=np.float64) - np.asarray(ray_bundle_leveled.hits_3d, dtype=np.float64)
                rb_origs_post = np.asarray(ray_bundle_leveled.origins_3d, dtype=np.float64) + rb_delta
                if (
                    traj_pre_pgo is not None
                    and traj_leveled_for_choke is not None
                    and len(traj_pre_pgo) == len(traj_leveled_for_choke)
                    and len(traj_pre_pgo) > 0
                ):
                    unshifted = np.linalg.norm(rb_delta, axis=1) < 1e-6
                    if np.any(unshifted):
                        t_pre_xy = np.asarray(traj_pre_pgo[:, :2], dtype=np.float64)
                        t_post_xy = np.asarray(traj_leveled_for_choke[:, :2], dtype=np.float64)
                        d_t_xy = t_post_xy - t_pre_xy
                        if float(np.max(np.abs(d_t_xy))) > 1e-6:
                            orig_xy = rb_origs_post[unshifted, :2]
                            nearest_k = np.argmin(
                                np.linalg.norm(orig_xy[:, None, :] - t_pre_xy[None, :, :], axis=2),
                                axis=1,
                            )
                            shift_xy = d_t_xy[nearest_k]
                            rb_origs_post[unshifted, :2] += shift_xy
                            rb_hits_post = np.asarray(rb_hits_post, dtype=np.float64).copy()
                            rb_hits_post[unshifted, :2] += shift_xy
                ray_bundle_leveled = OrientedRayBundle(
                    origins_3d=rb_origs_post,
                    hits_3d=np.asarray(rb_hits_post, dtype=np.float64),
                    statuses=ray_bundle_leveled.statuses.copy(),
                    inc_cos=None if ray_bundle_leveled.inc_cos is None else ray_bundle_leveled.inc_cos.copy(),
                    semantic_class=(
                        None
                        if ray_bundle_leveled.semantic_class is None
                        else ray_bundle_leveled.semantic_class.copy()
                    ),
                )
            else:
                (
                    pts,
                    kept,
                    kept_before_choke,
                    pts_structural,
                    foreground_fixture_pts,
                    traj_leveled_for_choke,
                ) = apply_submap_pgo_to_leveled_cloud(
                    session_dir,
                    gravity,
                    level_frame,
                    pts,
                    kept,
                    kept_before_choke,
                    pts_structural,
                    foreground_fixture_pts,
                    traj_leveled_for_choke,
                )
            work.points = o3d.utility.Vector3dVector(pts)
            traj_leveled_pre_yaw = traj_leveled_for_choke

    dtof_s5_pts_raw: np.ndarray | None = None
    if session_dir and gravity is not None:
        dtof_s5_pts_raw = _extract_direct_dtof_s5_cloud(
            session_dir, gravity, level_frame, traj_leveled=traj_leveled_for_choke
        )
    dtof_s5_pts = dtof_s5_pts_raw

    def _clip_s5_to_kept(s5_src: np.ndarray | None, kept_ref: np.ndarray) -> np.ndarray | None:
        if s5_src is None or len(s5_src) == 0 or len(kept_ref) < 50:
            return s5_src
        L_kept = np.maximum(
            np.percentile(kept_ref[:, :2], 98.0, axis=0) - np.percentile(kept_ref[:, :2], 2.0, axis=0),
            1e-3,
        )
        k_lo = np.min(kept_ref[:, :2], axis=0) - 0.05 * L_kept
        k_hi = np.max(kept_ref[:, :2], axis=0) + 0.05 * L_kept
        m_in = (
            (s5_src[:, 0] >= k_lo[0])
            & (s5_src[:, 0] <= k_hi[0])
            & (s5_src[:, 1] >= k_lo[1])
            & (s5_src[:, 1] <= k_hi[1])
        )
        return s5_src[m_in] if int(np.count_nonzero(m_in)) >= 8 else s5_src

    dtof_s5_pts = _clip_s5_to_kept(dtof_s5_pts_raw, kept)

    if (
        ray_bundle_leveled is None
        and dtof_s5_pts is not None
        and len(dtof_s5_pts) >= 8
        and traj_leveled_for_choke is not None
        and len(traj_leveled_for_choke) > 0
    ):
        from scipy.spatial import cKDTree

        traj_xy_fb = np.asarray(traj_leveled_for_choke[:, :2], dtype=float)
        z_cam_fb = 0.55 * float(cloud_height_m)
        hits_fb = np.asarray(dtof_s5_pts[:, :3], dtype=float)
        if len(hits_fb) > 0:
            tree_fb = cKDTree(traj_xy_fb)
            _, nn_idx_fb = tree_fb.query(hits_fb[:, :2], k=1)
            orig_xy_fb = traj_xy_fb[nn_idx_fb]
            orig_3d_fb = np.column_stack([orig_xy_fb, np.full(len(hits_fb), z_cam_fb, dtype=float)])
            ray_bundle_leveled = OrientedRayBundle(
                origins_3d=orig_3d_fb,
                hits_3d=hits_fb.copy(),
                statuses=np.full(len(hits_fb), 5, dtype=np.int32),
                inc_cos=np.full(len(hits_fb), 0.90, dtype=float),
            )

    forced_wall_positions = None
    prior_used = False
    kept_before_t2 = kept
    if vggt_prior is not None:
        try:
            frame = getattr(vggt_prior, "frame", "vggt_prediction") or "vggt_prediction"
            vggt_diag["n_images"] = int(len(getattr(vggt_prior, "vggt_filenames", []) or []))
            vggt_diag["n_correspondences"] = int(len(np.asarray(getattr(vggt_prior, "t_vio", []))))
            if gravity is None and frame == "vggt_prediction":
                vggt_diag["skip_reason"] = "missing_poses"
            else:
                points_vggt = np.asarray(vggt_prior.points, dtype=float)
                sim3_ok = True
                if gravity is None or frame == "occupancy":
                    points_occ = points_vggt
                else:
                    sim3 = estimate_sim3_camera_centers(vggt_prior.C_vggt, vggt_prior.t_vio)
                    vggt_diag["sim3_s"] = sim3.s
                    vggt_diag["sim3_rmse"] = sim3.rmse
                    vggt_diag["n_correspondences"] = int(sim3.n)

                    reg = RobustVggtPointcloudRegistrar()
                    pts_lidar = (
                        np.asarray(pcd.points, dtype=float)
                        if len(pcd.points)
                        else pts
                    )
                    init_R = (
                        sim3.R
                        if (sim3.ok and sim3.R is not None and np.all(np.isfinite(sim3.R)))
                        else getattr(vggt_prior, "R0", None)
                    )
                    if init_R is None or not np.all(np.isfinite(init_R)):
                        init_R = getattr(vggt_prior, "R0", None)
                    if init_R is None or not np.all(np.isfinite(init_R)):
                        init_R = np.eye(3)
                    cam_centers = getattr(vggt_prior, "t_vio", None)
                    cam_degenerate = False
                    if cam_centers is not None:
                        c_arr = np.asarray(cam_centers, dtype=float)
                        if c_arr.ndim == 2 and len(c_arr) >= 3:
                            c_cent = c_arr - np.mean(c_arr, axis=0)
                            r_rms = float(np.sqrt(np.mean(np.sum(c_cent ** 2, axis=1))))
                            _, svals, _ = np.linalg.svd(c_cent, full_matrices=False)
                            planar_ratio = float(svals[1] / svals[0]) if (svals.size >= 2 and svals[0] > 1e-9) else 0.0
                            sig_ratio = (
                                float(svals[-1] / svals[0])
                                if (svals.size >= 3 and svals[0] > 1e-9)
                                else planar_ratio
                            )
                            if planar_ratio >= 0.25:
                                if r_rms < 0.08 or sig_ratio < 0.05:
                                    cam_degenerate = True
                            elif r_rms < 0.20 or sig_ratio < 0.16:
                                cam_degenerate = True

                    imu_h_v = getattr(vggt_prior, "imu_leveled_h_vggt", None)
                    init_s = (
                        sim3.s
                        if (sim3.ok and sim3.s is not None and np.isfinite(sim3.s) and SIM3_SCALE_MIN <= sim3.s <= SIM3_SCALE_MAX)
                        else None
                    )
                    if (
                        init_s is None
                        and imu_h_v is not None
                        and float(imu_h_v) >= 1.50
                        and len(points_vggt) >= 100
                    ):
                        z_rot = (points_vggt @ np.asarray(init_R, dtype=float).T)[:, 2]
                        h_rot = float(np.percentile(z_rot, 99.5) - np.percentile(z_rot, 0.5))
                        if float(imu_h_v) > h_rot + 0.10:
                            init_s = float(
                                np.clip(float(cloud_height_m) / float(imu_h_v), SIM3_SCALE_MIN, SIM3_SCALE_MAX)
                            )

                    ok_reg, s_reg, R_reg, t_reg, rmse_reg = reg.register(
                        points_vggt,
                        pts_lidar,
                        initial_R=init_R,
                        initial_s=init_s,
                        height_m=cloud_height_m,
                        camera_centers=cam_centers,
                        vggt_camera_centers=getattr(vggt_prior, "C_vggt", None),
                    )
                    use_pointcloud_reg = ok_reg and (
                        not sim3.ok
                        or (rmse_reg is not None and sim3.rmse is not None and rmse_reg < sim3.rmse - 0.01)
                    )
                    if use_pointcloud_reg:
                        sim3_ok = True
                        vggt_diag["sim3_s"] = float(s_reg)
                        vggt_diag["sim3_rmse"] = float(rmse_reg)
                        vggt_diag["sim3_R"] = R_reg.tolist()
                        vggt_diag["sim3_t"] = t_reg.tolist()
                        p_vio = apply_sim3(points_vggt, s_reg, R_reg, t_reg)
                        g = np.asarray(gravity, dtype=float).reshape(3)
                        r_align = align_rotation(g / np.linalg.norm(g))
                        points_occ = occupancy_frame_from_vio(p_vio, r_align, level_frame)
                    elif sim3.ok:
                        sim3_ok = True
                        h_v = float(np.percentile(points_vggt[:, 2], 99.8) - np.percentile(points_vggt[:, 2], 0.2))
                        s_fallback = float(np.clip(float(cloud_height_m) / max(h_v, 0.05), SIM3_SCALE_MIN, SIM3_SCALE_MAX))
                        s_use = (s_reg if (s_reg is not None and s_reg > 0) else s_fallback) if cam_degenerate else sim3.s
                        vggt_diag["sim3_s"] = float(s_use)
                        vggt_diag["sim3_R"] = sim3.R.tolist()
                        vggt_diag["sim3_t"] = sim3.t.tolist()
                        vggt_diag["sim3_rmse"] = float(sim3.rmse)
                        p_vio = apply_sim3(points_vggt, s_use, sim3.R, sim3.t)
                        g = np.asarray(gravity, dtype=float).reshape(3)
                        r_align = align_rotation(g / np.linalg.norm(g))
                        points_occ = occupancy_frame_from_vio(p_vio, r_align, level_frame)
                    else:
                        vggt_diag["skip_reason"] = sim3.reason
                        sim3_ok = False
                if sim3_ok and vggt_diag["skip_reason"] is None:
                    p_floor_aligned = points_occ.copy()
                    if len(p_floor_aligned):
                        p_floor_aligned[:, 2] -= np.percentile(points_occ[:, 2], 0.5)
                    wall_band = pts[(pts[:, 2] >= 0.15) & (pts[:, 2] <= max(1.8, float(cloud_height_m) - 0.2))]
                    if (choke_info.get("doorway_choke_applied") or vggt_prior is not None) and len(kept) >= 50:
                        wall_band_3d = kept
                        wall_band_xy = kept[:, :2]
                    else:
                        wall_band_3d = wall_band if len(wall_band) >= 50 else kept
                        wall_band_xy = wall_band_3d[:, :2]
                    axes = extract_vggt_wall_axes(
                        p_floor_aligned,
                        cloud_height_m,
                        trajectory=traj_leveled_for_choke,
                        lidar_xy=wall_band_xy,
                        unchoked_xy=pts[:, :2],
                    )
                    leveled_h = getattr(axes, "leveled_height_m", None)
                    if leveled_h is not None and float(leveled_h) > max(float(height_m), z_max_cloud) + 0.15 and float(leveled_h) <= 6.0:
                        height_m = float(round(float(leveled_h), VERTEX_DECIMALS))
                    if axes.hints is None:
                        vggt_diag["skip_reason"] = axes.skip_reason or "unsupported_shape"
                    else:
                        hints_to_apply = axes.hints
                        if choke_info.get("doorway_choke_applied") and axes.hints:
                            choked_hints = []
                            any_small_interior_choke = False
                            kept_before_yaw = (
                                kept_before_choke[:, :2] if len(kept_before_choke) else wall_band_xy
                            )
                            hint_by_dir = {}
                            for h_it in axes.hints:
                                nd = np.asarray(h_it.n, dtype=float).reshape(-1)[:2]
                                nd_len = float(np.linalg.norm(nd))
                                if nd_len > 1e-6:
                                    k_dir = tuple(np.round(nd / nd_len, 1))
                                    prev_h = hint_by_dir.get(k_dir)
                                    if prev_h is None or float(h_it.pos_hint) > float(prev_h.pos_hint):
                                        hint_by_dir[k_dir] = h_it

                            min_choke_span_m = CEILING_WALL_BAND_HI_M * max(0.5, float(cloud_height_m) / DEFAULT_HEIGHT_M)
                            for h in axes.hints:
                                n_h = np.asarray(h.n, dtype=float).reshape(-1)[:2]
                                nrm_h = float(np.linalg.norm(n_h))
                                if nrm_h > 1e-6:
                                    n_h = n_h / nrm_h
                                outer_h = hint_by_dir.get(tuple(np.round(n_h, 1)))
                                is_inner_l_wall = (
                                    len(axes.hints) == 6
                                    and outer_h is not None
                                    and float(h.pos_hint) < float(outer_h.pos_hint) - 0.15
                                )
                                if is_inner_l_wall:
                                    choked_hints.append(h)
                                    continue
                                proj_w = wall_band_xy @ n_h if len(wall_band_xy) else np.zeros(0)
                                max_w = float(np.max(proj_w)) if len(proj_w) else float(h.pos_hint)
                                proj_before = kept_before_yaw @ n_h if len(kept_before_yaw) else proj_w
                                max_before = float(np.max(proj_before)) if len(proj_before) else max_w
                                is_tail_severed = (max_before - max_w) >= 0.25

                                opp_h = hint_by_dir.get(tuple(np.round(-n_h, 1)))
                                is_interior_choke = False
                                is_exterior_leakage = False
                                if opp_h is not None:
                                    vggt_axis_span = float(h.pos_hint + opp_h.pos_hint)
                                    choked_axis_span = max_w + float(opp_h.pos_hint)
                                    n_ortho = np.array([-n_h[1], n_h[0]], dtype=float)
                                    ortho_pos = hint_by_dir.get(tuple(np.round(n_ortho, 1)))
                                    ortho_neg = hint_by_dir.get(tuple(np.round(-n_ortho, 1)))
                                    ortho_span = (
                                        float(ortho_pos.pos_hint + ortho_neg.pos_hint)
                                        if (ortho_pos is not None and ortho_neg is not None)
                                        else 0.0
                                    )
                                    has_traj = traj_leveled_for_choke is not None and len(traj_leveled_for_choke) > 0
                                    traj_in_severed = bool(
                                        has_traj and np.any((traj_leveled_for_choke[:, :2] @ n_h) > max_w + 0.05)
                                    )
                                    valid_short_side_tail_sever = (
                                        is_tail_severed
                                        and choked_axis_span >= 0.75 * vggt_axis_span
                                        and ortho_span >= min_choke_span_m
                                        and has_traj
                                        and not traj_in_severed
                                    )
                                    if vggt_axis_span >= 1.0 and (
                                        choked_axis_span < 0.75 * vggt_axis_span
                                        or (vggt_axis_span < min_choke_span_m and choked_axis_span < vggt_axis_span - 0.35)
                                        or (
                                            vggt_axis_span >= min_choke_span_m
                                            and not valid_short_side_tail_sever
                                            and (choked_axis_span < min_choke_span_m or (choked_axis_span < 0.88 * vggt_axis_span and not is_tail_severed))
                                        )
                                    ):
                                        is_interior_choke = True
                                        if vggt_axis_span < min_choke_span_m:
                                            any_small_interior_choke = True
                                    elif (
                                        float(h.pos_hint) > max_w + 0.20
                                        and (vggt_axis_span - choked_axis_span) >= 0.30
                                        and vggt_axis_span > max(ortho_span, min_choke_span_m)
                                        and choked_axis_span >= min_choke_span_m
                                    ):
                                        is_exterior_leakage = True

                                if (is_tail_severed or is_exterior_leakage) and float(h.pos_hint) > max_w + 0.15 and not is_interior_choke:
                                    choked_hints.append(WallHint(n=h.n, pos_hint=max_w, p0=h.p0, p1=h.p1))
                                else:
                                    choked_hints.append(h)
                            hints_to_apply = choked_hints
                            if any_small_interior_choke and len(kept_before_choke) >= 50:
                                kept_unchoked, _ = clean_occupancy_projection_profile(
                                    kept_before_choke, trajectory=traj_leveled_pre_yaw
                                )
                                if len(kept_unchoked) >= 50:
                                    wall_band_xy = kept_unchoked[:, :2]
                                    kept = np.column_stack([wall_band_xy, kept_unchoked[:, 2]])
                                    wall_band_3d = kept
                                    dtof_s5_pts = _clip_s5_to_kept(dtof_s5_pts_raw, kept)
                        t2 = apply_vggt_topology_prior(
                            wall_band_3d,
                            hints_to_apply,
                            dtof_s5_xyz=dtof_s5_pts,
                        )
                        walls = list(t2.walls)
                        forced_wall_positions = [(w.n, float(w.pos_metric)) for w in walls]
                        vggt_diag["lidar_wall_fusion_applied"] = False
                        if (
                            frame != "occupancy"
                            and neck_kind != "room_connector"
                            and traj_leveled_for_choke is not None
                        ):
                            try:
                                pure_walls_session = extract_pure_lidar_topology_walls(
                                    pts_structural,
                                    kept,
                                    traj_leveled_for_choke,
                                    float(cloud_height_m),
                                    has_keepouts=False,
                                    dtof_s5_xyz=dtof_s5_pts,
                                    z_split=_fixture_sep_info.get("z_split"),
                                    doorway_choke_applied=bool(choke_info.get("doorway_choke_applied")),
                                    foreground_fixture_pts=foreground_fixture_pts,
                                    ray_bundle=ray_bundle_leveled,
                                )
                            except TypeError:
                                pure_walls_session = extract_pure_lidar_topology_walls(
                                    pts_structural,
                                    kept,
                                    traj_leveled_for_choke,
                                    float(cloud_height_m),
                                    has_keepouts=False,
                                    dtof_s5_xyz=dtof_s5_pts,
                                    z_split=_fixture_sep_info.get("z_split"),
                                    doorway_choke_applied=bool(choke_info.get("doorway_choke_applied")),
                                    foreground_fixture_pts=foreground_fixture_pts,
                                )
                            if (
                                pure_walls_session is not None
                                and len(pure_walls_session) == len(walls)
                                and len(walls) in (4, 6)
                            ):
                                s_span = (
                                    max(float(np.max(np.ptp(wall_band_xy, axis=0))), 1e-3)
                                    if len(wall_band_xy) >= 4
                                    else 1.0
                                )
                                s_f = max(1e-3, 0.45 * s_span)
                                match_tol = 0.12 * s_span
                                band_hw = 0.016 * s_span
                                tol_disagree = 0.025 * s_f
                                tol_hint = 0.035 * s_f
                                tol_inward = 0.020 * s_f
                                sigma_dropout = 0.015 * s_f
                                fusion_xy = wall_band_xy
                                fusion_hi_xy = None
                                if wall_band_3d.ndim == 2 and wall_band_3d.shape[1] >= 3 and len(wall_band_3d) >= 200:
                                    z_f = wall_band_3d[:, 2]
                                    z_f01 = float(np.percentile(z_f, 1.0))
                                    z_f99 = float(np.percentile(z_f, 99.0))
                                    if (z_f99 - z_f01) >= 0.35 * s_f:
                                        m_f_up = z_f >= (z_f01 + 0.50 * (z_f99 - z_f01))
                                        if int(np.count_nonzero(m_f_up)) >= 100:
                                            fusion_xy = wall_band_3d[m_f_up, :2]
                                        m_f_hi = z_f >= (z_f01 + 0.68 * (z_f99 - z_f01))
                                        if int(np.count_nonzero(m_f_hi)) >= 80:
                                            fusion_hi_xy = wall_band_3d[m_f_hi, :2]
                                fused_walls: list[tuple[np.ndarray, float]] = []
                                used_pure: set[int] = set()
                                n_fused_walls = 0
                                for w_v in walls:
                                    n_v_arr = np.asarray(w_v.n, dtype=float).reshape(2)
                                    best_idx = -1
                                    best_diff = 1e9
                                    for idx_l, (n_l, pos_l) in enumerate(pure_walls_session):
                                        if idx_l in used_pure:
                                            continue
                                        n_l_arr = np.asarray(n_l, dtype=float).reshape(2)
                                        if float(np.dot(n_v_arr, n_l_arr)) >= 0.90:
                                            diff = abs(float(w_v.pos_metric) - float(pos_l))
                                            if diff < best_diff:
                                                best_diff = diff
                                                best_idx = idx_l
                                    if best_idx >= 0 and (
                                        best_diff <= match_tol
                                        or (len(walls) == 4 and len(pure_walls_session) == 4)
                                    ):
                                        used_pure.add(best_idx)
                                        pos_l = float(pure_walls_session[best_idx][1])
                                        pos_v = float(w_v.pos_metric)
                                        pos_h_v = float(getattr(w_v, "pos_hint", pos_v))
                                        is_vggt_dropout_hint = getattr(w_v, "source", "") == "vggt_hint"
                                        opp_l_pos = None
                                        for n_opp_l, p_opp_l in pure_walls_session:
                                            if float(np.dot(n_v_arr, np.asarray(n_opp_l, dtype=float).reshape(2))) <= -0.90:
                                                opp_l_pos = float(p_opp_l)
                                                break
                                        opp_v_pos = None
                                        for w_opp_v in walls:
                                            if float(np.dot(n_v_arr, np.asarray(w_opp_v.n, dtype=float).reshape(2))) <= -0.90:
                                                opp_v_pos = float(w_opp_v.pos_metric)
                                                break
                                        is_rigid_epoch_shift = bool(
                                            opp_l_pos is not None
                                            and opp_v_pos is not None
                                            and abs((pos_l + opp_l_pos) - (pos_v + opp_v_pos)) <= tol_disagree
                                            and (pos_l - pos_v) * (opp_l_pos - opp_v_pos) < -((0.02 * s_f) ** 2)
                                        )
                                        proj_wb = fusion_xy @ n_v_arr if len(fusion_xy) else np.zeros(0)
                                        if (
                                            fusion_hi_xy is not None
                                            and abs(pos_v - pos_l) >= tol_disagree
                                        ):
                                            proj_hi = fusion_hi_xy @ n_v_arr
                                            outer_p = max(pos_v, pos_l)
                                            inner_p = min(pos_v, pos_l)
                                            cnt_hi_out = int(np.count_nonzero(np.abs(proj_hi - outer_p) <= band_hw))
                                            cnt_hi_in = int(np.count_nonzero(np.abs(proj_hi - inner_p) <= band_hw))
                                            if cnt_hi_out >= max(50, int(0.85 * cnt_hi_in)):
                                                proj_wb = proj_hi
                                        inliers_l = proj_wb[np.abs(proj_wb - pos_l) <= band_hw]
                                        inliers_v = proj_wb[np.abs(proj_wb - pos_v) <= band_hw]
                                        sup_l = float(len(inliers_l))
                                        sup_v = float(len(inliers_v))
                                        var_l = float(np.var(inliers_l)) + (0.01 * s_f) ** 2 if len(inliers_l) >= 5 else (0.05 * s_f) ** 2
                                        var_v = float(np.var(inliers_v)) + (0.01 * s_f) ** 2 if len(inliers_v) >= 5 else (0.05 * s_f) ** 2

                                        # Direct dToF status=5 support at pos_l and pos_v when T2 and PW disagree
                                        cnt_s5_l = 0
                                        cnt_s5_v = 0
                                        if (
                                            dtof_s5_pts is not None
                                            and len(dtof_s5_pts) >= 20
                                            and abs(pos_v - pos_l) >= tol_disagree
                                        ):
                                            s5_f = dtof_s5_pts
                                            if s5_f.shape[1] >= 5:
                                                r_xy_f = np.linalg.norm(s5_f[:, 3:5], axis=1)
                                                s5_f = s5_f[(r_xy_f >= 0.35) & ((s5_f[:, 3:5] @ n_v_arr) >= 0.72 * r_xy_f)]
                                            if (
                                                len(s5_f) >= 8
                                                and wall_band_3d.ndim == 2
                                                and wall_band_3d.shape[1] >= 3
                                                and len(wall_band_3d) >= 200
                                            ):
                                                z_f_all = wall_band_3d[:, 2]
                                                z_f01 = float(np.percentile(z_f_all, 1.0))
                                                z_f99 = float(np.percentile(z_f_all, 99.0))
                                                if len(s5_f) >= 20:
                                                    z_f99 = max(z_f99, float(np.percentile(s5_f[:, 2], 98.5)))
                                                z_f_cut = z_f01 + 0.68 * (z_f99 - z_f01)
                                                s5_f_hi = s5_f[s5_f[:, 2] >= z_f_cut]
                                                if len(s5_f_hi) >= 8:
                                                    s5_f = s5_f_hi
                                            s5_proj_all = s5_f[:, :2] @ n_v_arr if len(s5_f) else np.zeros(0)
                                            cnt_s5_l = int(np.count_nonzero(np.abs(s5_proj_all - pos_l) <= band_hw))
                                            cnt_s5_v = int(np.count_nonzero(np.abs(s5_proj_all - pos_v) <= band_hw))
                                            if not is_vggt_dropout_hint:
                                                sup_l += 8.0 * float(cnt_s5_l)
                                            if pos_v <= pos_h_v + tol_hint:
                                                sup_v += 8.0 * float(cnt_s5_v)

                                        # Evaluate vertical plumbness & mid-wall coverage across full 3D wall band
                                        plumb_l = 1.0
                                        plumb_v = 1.0
                                        if wall_band_3d.ndim == 2 and wall_band_3d.shape[1] >= 3 and len(wall_band_3d) >= 200:
                                            proj_all = wall_band_3d[:, :2] @ n_v_arr
                                            n_ortho_f = np.array([-n_v_arr[1], n_v_arr[0]], dtype=float)
                                            t_all = wall_band_3d[:, :2] @ n_ortho_f
                                            z_all = wall_band_3d[:, 2]
                                            z01 = float(np.percentile(z_all, 1.0))
                                            z99 = float(np.percentile(z_all, 99.0))
                                            z_sp = max(z99 - z01, 0.25 * s_f)
                                            m_all_l = np.abs(proj_all - pos_l) <= band_hw
                                            m_all_v = np.abs(proj_all - pos_v) <= band_hw
                                            if int(np.count_nonzero(m_all_l)) >= 40 and int(np.count_nonzero(m_all_v)) >= 40:
                                                zn_l = (z_all[m_all_l] - z01) / z_sp
                                                zn_v = (z_all[m_all_v] - z01) / z_sp
                                                f_mid_l = float(np.mean((zn_l >= 0.35) & (zn_l < 0.68)))
                                                f_hi_l = float(np.mean(zn_l >= 0.68))
                                                f_mid_v = float(np.mean((zn_v >= 0.35) & (zn_v < 0.68)))
                                                f_hi_v = float(np.mean(zn_v >= 0.68))
                                                osp_l = float(np.percentile(t_all[m_all_l], 95.0) - np.percentile(t_all[m_all_l], 5.0))
                                                osp_v = float(np.percentile(t_all[m_all_v], 95.0) - np.percentile(t_all[m_all_v], 5.0))
                                                s5_rescue_v = cnt_s5_v >= 8 and pos_v <= pos_h_v + tol_hint
                                                s5_rescue_l = cnt_s5_l >= 8
                                                ratio_l = f_mid_l / max(f_hi_l, 0.05)
                                                ratio_v = f_mid_v / max(f_hi_v, 0.05)
                                                if is_rigid_epoch_shift:
                                                    plumb_l = 1.0
                                                    plumb_v = 0.02
                                                    sup_l = max(sup_l, float(np.count_nonzero(m_all_l)))
                                                elif f_hi_v >= 3.0 * max(f_mid_v, 0.01) and f_mid_l >= 0.20 and not s5_rescue_v:
                                                    plumb_v = 0.02
                                                    sup_l = max(sup_l, float(np.count_nonzero(m_all_l)))
                                                elif f_hi_l >= 3.0 * max(f_mid_l, 0.01) and f_mid_v >= 0.20 and not s5_rescue_l:
                                                    plumb_l = 0.02
                                                elif (
                                                    pos_v > pos_l + tol_disagree
                                                    and f_mid_l >= max(0.18, 0.90 * f_hi_l)
                                                    and ((f_hi_v >= 1.15 * max(f_mid_v, 0.01) and ratio_l >= 1.15 * ratio_v) or osp_v < 0.86 * osp_l)
                                                ):
                                                    plumb_v = 0.02
                                                    sup_l = max(sup_l, float(np.count_nonzero(m_all_l)))
                                                    cnt_s5_l = max(cnt_s5_l, cnt_s5_v)
                                                elif (
                                                    pos_l > pos_v + tol_disagree
                                                    and pos_l > pos_h_v + tol_disagree
                                                    and not s5_rescue_l
                                                    and osp_v >= 1.03 * osp_l
                                                    and ((f_mid_v >= max(0.25, 1.05 * f_hi_v) and f_hi_l >= 1.15 * max(f_mid_l, 0.01)) or (osp_l < 0.78 * osp_v and f_mid_v >= max(0.18, 0.90 * f_hi_v)))
                                                ):
                                                    plumb_l = 0.02
                                                elif (
                                                    pos_l < pos_v - tol_inward
                                                    and f_hi_v >= 0.25
                                                    and float(np.mean(zn_l < 0.55)) >= 0.65
                                                    and f_mid_l < 0.90 * f_hi_l
                                                    and osp_l < 1.01 * osp_v
                                                ):
                                                    plumb_l = 0.05

                                        if plumb_l >= 0.5 and sup_l >= max(20.0, 0.25 * sup_v):
                                            pos_fused = pos_l
                                        elif is_vggt_dropout_hint:
                                            dropout_inward = max(0.0, pos_v - pos_l)
                                            w_dropout = 1.0 / (1.0 + (dropout_inward / sigma_dropout) ** 4)
                                            conf_l = w_dropout * plumb_l * ((sup_l + 10.0) / var_l)
                                            conf_v = plumb_v * (max(sup_v, sup_l, 80.0) / min(var_v, (0.02 * s_f) ** 2))
                                            w_lidar = float(conf_l / max(conf_l + conf_v, 1e-9))
                                            pos_fused = (1.0 - w_lidar) * pos_v + w_lidar * pos_l
                                        else:
                                            conf_l = plumb_l * ((sup_l + 10.0) / var_l)
                                            conf_v = plumb_v * ((sup_v + 10.0) / var_v)
                                            w_lidar = float(conf_l / max(conf_l + conf_v, 1e-9))
                                            pos_fused = (1.0 - w_lidar) * pos_v + w_lidar * pos_l
                                        n_fused_walls += 1
                                    else:
                                        pos_fused = float(w_v.pos_metric)
                                    fused_walls.append((n_v_arr, float(pos_fused)))
                                forced_wall_positions = fused_walls
                                walls = [
                                    T2Wall(n=w_orig.n, pos_hint=w_orig.pos_hint, pos_metric=float(p_f), source=w_orig.source)
                                    for w_orig, (_, p_f) in zip(walls, fused_walls)
                                ]
                                vggt_diag["lidar_wall_fusion_applied"] = bool(n_fused_walls > 0)
                            elif (
                                pure_walls_session is not None
                                and len(pure_walls_session) == 6
                                and len(walls) == 4
                                and _layout_from_forced_l_walls(pure_walls_session, height_m).get("walls")
                            ):
                                forced_wall_positions = [
                                    (np.asarray(n_l, dtype=float).reshape(2), float(pos_l))
                                    for n_l, pos_l in pure_walls_session
                                ]
                                walls = [
                                    T2Wall(n=n_l, pos_hint=float(pos_l), pos_metric=float(pos_l), source="lidar_peak")
                                    for n_l, pos_l in forced_wall_positions
                                ]
                                vggt_diag["lidar_wall_fusion_applied"] = True
                        mask = _clip_mask_for_t2_walls(kept[:, :2], walls)
                        if int(np.count_nonzero(mask)) >= 50:
                            kept = kept[mask]
                        vggt_diag["n_fallback_hints"] = int(t2.n_fallback_hints)
                        vggt_diag["all_walls_hint"] = bool(t2.all_walls_hint)
                        n_w = len(forced_wall_positions)
                        if n_w not in (4, 6):
                            kept = kept_before_t2
                            forced_wall_positions = None
                            vggt_diag["skip_reason"] = "unsupported_shape"
                        else:
                            vggt_diag["used"] = True
                            vggt_diag["n_walls"] = n_w
                            prior_used = True
                    if prior_used:
                            logger.info(
                                "VGGT topology prior used: images=%s correspondences=%s s=%s rmse=%s walls=%s fallbacks=%s",
                                vggt_diag["n_images"],
                                vggt_diag["n_correspondences"],
                                vggt_diag["sim3_s"],
                                vggt_diag["sim3_rmse"],
                                vggt_diag["n_walls"],
                                vggt_diag["n_fallback_hints"],
                            )
                            if vggt_diag.get("all_walls_hint"):
                                logger.warning("VGGT topology prior: all_walls_hint")
        except Exception:
            logger.exception("VGGT topology prior failed")
            vggt_diag = empty_vggt_diag()
            vggt_diag["skip_reason"] = "exception"
            kept = kept_before_t2
            forced_wall_positions = None
            prior_used = False
    if vggt_diag.get("skip_reason") and not vggt_diag.get("used"):
        logger.warning("VGGT topology prior skipped: %s", vggt_diag["skip_reason"])

    traj_leveled = None
    if trajectory is not None:
        traj_arr = np.asarray(trajectory, dtype=float)
        if traj_arr.ndim == 2 and traj_arr.shape[0] and traj_arr.shape[1] >= 2:
            if traj_arr.shape[1] >= 3:
                if gravity is None:
                    r_align = np.eye(3)
                else:
                    g = np.asarray(gravity, dtype=float).reshape(3)
                    r_align = align_rotation(g / np.linalg.norm(g))
                cam_work = traj_arr @ r_align.T
                R_combined = np.array(level_frame.get("rotation_3x3", np.eye(3)), dtype=float)
                t_floor = np.array(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=float)
                cam_leveled = (cam_work @ R_combined.T) + t_floor
                traj_leveled = cam_leveled[:, :2]
            else:
                traj_leveled = traj_arr[:, :2] @ R_yaw_2x2.T

    lambda0 = 0.0 if gravity is None else float(LAMBDA_GRAVITY_PER_INLIER)
    g_work = G_WORK.copy()
    h_peak = float(height_m)
    s_ceil = max(0.05, h_peak / DEFAULT_HEIGHT_M)
    z_med = float(np.median(pts[:, 2]))

    floor = None
    floor_cand = pts[np.abs(pts[:, 2]) <= 0.08 * s_ceil]
    if len(floor_cand) >= 100:
        floor = {
            "n": np.array([0.0, 0.0, 1.0]),
            "d": 0.0,
            "inliers": floor_cand,
            "inlier_count": len(floor_cand),
        }
    ceiling = None
    pts_ceil_z = pts[:, 2]
    ceil_mask = (
        (pts_ceil_z >= h_peak - CEILING_HARVEST_BELOW_M * s_ceil)
        & (pts_ceil_z <= h_peak + CEILING_RANSAC_GATE_M * s_ceil)
    )
    ceil_cand = pts[ceil_mask].copy()
    if len(ceil_cand) >= 100:
        ceiling = {
            "n": np.array([0.0, 0.0, -1.0]),
            "d": float(h_peak),
            "inliers": ceil_cand,
            "inlier_count": len(ceil_cand),
        }
    elif float(h_peak) >= 0.08 and np.isfinite(h_peak):
        ceiling = {
            "n": np.array([0.0, 0.0, -1.0]),
            "d": float(h_peak),
            "inliers": np.empty((0, 3)),
            "inlier_count": 0,
        }

    work_slice = o3d.geometry.PointCloud()
    work_slice.points = o3d.utility.Vector3dVector(kept)
    planes = merge_similar_planes(extract_ransac_planes(work_slice))
    walls, _, _ = classify_planes(planes, g_work, z_med)
    if len(walls) < 3 and len(kept) >= 50:
        line_walls = extract_2d_line_walls(kept, height_m)
        if len(line_walls) >= len(walls):
            walls = line_walls
        else:
            walls.extend(line_walls)

    refined_walls = []
    for w in walls:
        lam = lambda0 * float(w["inlier_count"])
        n, d = refine_plane_lm(w["n"], w["d"], w["inliers"], g_work, "wall", lam)
        refined_walls.append({**w, "n": n, "d": d})
    if floor is not None:
        lam = lambda0 * float(floor["inlier_count"])
        n, d = refine_plane_lm(floor["n"], floor["d"], floor["inliers"], g_work, "floor", lam)
        floor = {**floor, "n": n, "d": d}
    ceiling_source = "density_peak"
    ceiling_plane_m = None
    if ceiling is not None and len(ceiling.get("inliers", [])) >= 50:
        lam = lambda0 * float(ceiling["inlier_count"])
        n, d = refine_plane_lm(
            ceiling["n"], ceiling["d"], ceiling["inliers"], g_work, "ceiling", lam
        )
        ceiling = {**ceiling, "n": n, "d": d}
        n_up = np.asarray(ceiling["n"], dtype=float).reshape(3)
        if n_up[2] > 0:
            n_up = -n_up
        z_plane = float(np.mean(np.asarray(ceiling["inliers"], dtype=float)[:, 2]))
        ceiling_plane_m = z_plane
        tilt = float(np.degrees(np.arccos(np.clip(abs(n_up[2]), 0.0, 1.0))))
        min_cand_z = max(1.2 * s_ceil, float(np.percentile(pts[:, 2], 50)))
        n_upper = int(np.count_nonzero(pts[:, 2] >= min_cand_z))
        if (
            abs(z_plane - h_peak) <= CEILING_RANSAC_GATE_M * s_ceil
            and tilt <= 3.0
            and n_upper > 0
            and len(ceil_cand) >= 0.25 * n_upper
        ):
            height_m = float(z_plane)
            ceiling["d"] = float(height_m)
            ceiling_source = "ransac_gated"
    if dtof_height_m is not None and float(dtof_height_m) >= 0.08 and np.isfinite(dtof_height_m):
        height_m = float(round(float(dtof_height_m), VERTEX_DECIMALS))
        ceiling_source = "dtof_gravity_gauge"
        if ceiling is not None:
            ceiling["d"] = float(height_m)
    pcd_z_span = float(height_m)

    fill = filled_bbox_fill_ratio(kept[:, :2], height_m=eff_occ_height_m)
    out_bbox_fill_ratio = float(fill)
    edge_support = None
    keepout_raw = detect_builtin_keepouts(kept, trajectory=traj_leveled)
    has_keepouts = bool(keepout_raw.get("strips", []))
    if prior_used and forced_wall_positions is not None and len(forced_wall_positions) == 6:
        l_layout = _layout_from_forced_l_walls(forced_wall_positions, height_m)
        if not l_layout.get("walls"):
            prior_used = False
            forced_wall_positions = None
            kept = kept_before_t2
            vggt_diag["used"] = False
            vggt_diag["skip_reason"] = "unsupported_shape"
            rect_snapped = fit_oriented_manhattan_rectangle(
                refined_walls,
                floor,
                ceiling,
                kept,
                pcd_z_span,
                keepouts=keepout_raw.get("strips", []),
                trajectory=traj_leveled,
            )
        else:
            rect_snapped = l_layout
    else:
        rect_snapped = fit_oriented_manhattan_rectangle(
            refined_walls,
            floor,
            ceiling,
            kept,
            pcd_z_span,
            keepouts=keepout_raw.get("strips", []),
            trajectory=traj_leveled,
            forced_wall_positions=forced_wall_positions if prior_used else None,
        )
        if prior_used and not rect_snapped.get("walls"):
            prior_used = False
            forced_wall_positions = None
            kept = kept_before_t2
            vggt_diag["used"] = False
            vggt_diag["skip_reason"] = "unsupported_shape"
            rect_snapped = fit_oriented_manhattan_rectangle(
                refined_walls,
                floor,
                ceiling,
                kept,
                pcd_z_span,
                keepouts=keepout_raw.get("strips", []),
                trajectory=traj_leveled,
            )
    mirror_detected = bool(rect_snapped.get("mirror_reflection_detected", False))

    keepout_interior_ok = False
    if has_keepouts and not mirror_detected:
        n_cand_xy = fit_orthogonal_ngon(kept[:, :2], trajectory=traj_leveled, height_m=eff_occ_height_m)
        if n_cand_xy is not None:
            n_cand_xy = snap_edges_to_planes(n_cand_xy, refined_walls)
            n_cand_xy = close_orthogonal_polygon(n_cand_xy)
            if n_cand_xy is not None and len(n_cand_xy) >= 3:
                strips = keepout_raw.get("strips", [])
                if strips and all(
                    keepout_is_interior_hole(s.get("polygon", []), n_cand_xy)
                    for s in strips
                    if s.get("polygon")
                ):
                    keepout_interior_ok = True

    gates = (not mirror_detected) and ((not has_keepouts) or keepout_interior_ok)
    if prior_used:
        gates = False
    ngon_attempted = False
    ngon_reject_reason = None
    heading_poly_attempted = False
    heading_poly_accepted = False
    heading_poly_n = 0
    heading_poly_reject_reason = None

    h_xy = None
    if gates and fill < BBOX_FILL_RATIO_THRESHOLD:
        heading_poly_attempted = True
        h_xy = fit_heading_polygon(kept[:, :2], refined_walls, trajectory=traj_leveled)
        if h_xy is not None:
            heading_poly_n = len(h_xy)
        else:
            heading_poly_reject_reason = "fit_failed"

    winner_xy = None
    secondary_poly = None
    rooms_out = None

    if neck_kind == "room_connector" and not prior_used:
        alpha_neck = float(neck.get("tail_length_m", 0.0)) / max(
            float(neck.get("neck_width_m", 0.0)), 0.05
        )
        if alpha_neck < 0.75:
            # Partial partition wall (slit / open archway) inside a single open-plan space:
            # do not slice the polygon into separate disconnected rooms; keep unified polygon
            # and allow N-gon partition fitting below.
            gates = True
        else:
            filled, x_min, y_min, resolution = filled_cavity_mask(
                kept[:, :2], trajectory=traj_leveled, height_m=eff_occ_height_m
            )
            contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cavity = ShapelyPolygon()
            if contours:
                cnt = max(contours, key=cv2.contourArea).reshape(-1, 2)
                if len(cnt) >= 3:
                    poly_pts = [
                        (float(x_min + p[0] * resolution), float(y_min + p[1] * resolution))
                        for p in cnt
                    ]
                    cavity = ShapelyPolygon(poly_pts)
                    if not cavity.is_valid:
                        cavity = cavity.buffer(0)
            parts = split_occupancy_neck(cavity, neck, traj_leveled)
            if parts is None:
                if not alcove_l_wing_protected:
                    neck["neck_kind"] = "door"
                    neck_kind = "door"
                    kept, choke_info = choke_doorway_tails(
                        kept, trajectory=traj_leveled, neck=neck, height_m=eff_occ_height_m
                    )
                    fill = filled_bbox_fill_ratio(kept[:, :2], height_m=eff_occ_height_m)
                    out_bbox_fill_ratio = float(fill)
            else:
                primary_poly, secondary_poly = parts
                minx, miny, maxx, maxy = primary_poly.bounds
                p_rect = np.array(
                    [[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]], dtype=float
                )
                p_rect = snap_edges_to_planes(p_rect, refined_walls)
                rect_cand = close_orthogonal_polygon(p_rect)

                if not gates:
                    winner_xy = rect_cand
                else:
                    res = max(0.02 * max(maxx - minx, maxy - miny), 1e-4)
                    w_px = int(np.ceil((maxx - minx) / res)) + 4
                    h_px = int(np.ceil((maxy - miny) / res)) + 4
                    mask = np.zeros((h_px, w_px), dtype=np.uint8)
                    ext = np.array(primary_poly.exterior.coords)
                    px = np.round((ext[:, 0] - minx) / res + 2).astype(np.int32)
                    py = np.round((ext[:, 1] - miny) / res + 2).astype(np.int32)
                    pts_poly = np.column_stack([px, py])
                    cv2.fillPoly(mask, [pts_poly], 255)
                    rect_xy = rectilinearize_contour(mask, minx - 2 * res, miny - 2 * res, res)
                    if rect_xy is not None:
                        rect_xy = snap_edges_to_planes(rect_xy, refined_walls)
                        rect_xy = close_orthogonal_polygon(rect_xy)

                    l_cand = None
                    ngon_cand = None
                    if rect_xy is not None:
                        np_cnt = len(rect_xy)
                        if np_cnt == 6:
                            l_cand = rect_xy
                        elif 8 <= np_cnt <= 16 and np_cnt % 2 == 0:
                            ngon_cand = rect_xy

                    winner_xy = pick_layout_candidate(
                        rect_cand,
                        l_cand,
                        ngon_cand,
                        primary_poly,
                        traj_leveled,
                        pts_3d=pts_structural,
                        wb_3d=kept,
                        height_m=float(cloud_height_m),
                        z_split=_fixture_sep_info.get("z_split"),
                        trajectory_xy=traj_leveled,
                        ray_bundle=ray_bundle_leveled,
                    )
                    if winner_xy is None:
                        winner_xy = rect_cand

    if prior_used and rect_snapped.get("walls"):
        n_forced = len(rect_snapped["walls"])
        winner_xy = np.array(
            [rect_snapped["vertices"][f"v{i}"] for i in range(n_forced)], dtype=float
        )

    if winner_xy is None:
        if not gates:
            snapped = rect_snapped
            gate_reason = (
                "keepouts"
                if (has_keepouts and not keepout_interior_ok)
                else "mirror"
                if mirror_detected
                else "fill"
            )
            ngon_reject_reason = gate_reason
            heading_poly_reject_reason = gate_reason
        else:
            ngon_attempted = True
            l_xy = None
            n_xy = None
            l_res = fit_missing_corner_l_shape(
                kept, return_info=True, trajectory=traj_leveled, height_m=eff_occ_height_m
            )
            if l_res is not None:
                lxy_raw, edge_support = l_res
                l_xy = close_orthogonal_polygon(lxy_raw)

            n_xy = fit_orthogonal_ngon(kept[:, :2], trajectory=traj_leveled, height_m=eff_occ_height_m)
            if n_xy is not None:
                n_xy = snap_edges_to_planes(n_xy, refined_walls)
                n_xy = close_orthogonal_polygon(n_xy)

            filled, x_min, y_min, resolution = filled_cavity_mask(
                kept[:, :2], trajectory=traj_leveled, height_m=eff_occ_height_m
            )
            contours, _ = cv2.findContours(
                filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                cnt = max(contours, key=cv2.contourArea).reshape(-1, 2)
                if len(cnt) >= 3:
                    poly_pts = [
                        (float(x_min + p[0] * resolution), float(y_min + p[1] * resolution))
                        for p in cnt
                    ]
                    cavity = ShapelyPolygon(poly_pts)
                    if not cavity.is_valid:
                        cavity = cavity.buffer(0)
                else:
                    cavity = ShapelyPolygon()
            else:
                cavity = ShapelyPolygon()

            rect_corners = (
                np.array([rect_snapped["vertices"][f"v{i}"] for i in range(4)], dtype=float)
                if len(rect_snapped.get("walls") or []) == 4
                else np.zeros((0, 2))
            )
            winner_xy = pick_layout_candidate(
                rect_corners,
                l_xy,
                n_xy,
                cavity,
                traj_leveled,
                heading_xy=h_xy,
                pts_3d=pts_structural,
                wb_3d=kept,
                height_m=float(cloud_height_m),
                z_split=_fixture_sep_info.get("z_split"),
                trajectory_xy=traj_leveled,
                ray_bundle=ray_bundle_leveled,
            )

    heading_won = bool(
        winner_xy is not None
        and h_xy is not None
        and len(winner_xy) == len(h_xy)
        and np.array_equal(winner_xy, h_xy)
    )
    if (
        not prior_used
        and (vggt_prior is None or vggt_diag.get("skip_reason") != "unsupported_shape")
        and neck_kind != "room_connector"
        and not has_keepouts
        and not heading_won
        and (winner_xy is None or len(winner_xy) == 4 or (len(winner_xy) == 6 and not _has_oblique_edge(winner_xy)))
    ):
        try:
            try:
                forced_pure = extract_pure_lidar_topology_walls(
                    pts_structural,
                    kept,
                    traj_leveled_for_choke,
                    float(cloud_height_m),
                    has_keepouts=has_keepouts,
                    dtof_s5_xyz=dtof_s5_pts,
                    z_split=_fixture_sep_info.get("z_split"),
                    doorway_choke_applied=bool(choke_info.get("doorway_choke_applied")),
                    foreground_fixture_pts=foreground_fixture_pts,
                    ray_bundle=ray_bundle_leveled,
                )
            except TypeError:
                forced_pure = extract_pure_lidar_topology_walls(
                    pts_structural,
                    kept,
                    traj_leveled_for_choke,
                    float(cloud_height_m),
                    has_keepouts=has_keepouts,
                    dtof_s5_xyz=dtof_s5_pts,
                    z_split=_fixture_sep_info.get("z_split"),
                    doorway_choke_applied=bool(choke_info.get("doorway_choke_applied")),
                    foreground_fixture_pts=foreground_fixture_pts,
                )
            if forced_pure is not None and len(forced_pure) == 6:
                l_layout = _layout_from_forced_l_walls(forced_pure, height_m)
                if l_layout.get("walls"):
                    rect_snapped = l_layout
                    winner_xy = np.array(
                        [l_layout["vertices"][f"v{i}"] for i in range(6)], dtype=float
                    )
                    walls_pure = [
                        T2Wall(n=n_w, pos_hint=pos_m, pos_metric=pos_m, source="lidar_peak")
                        for n_w, pos_m in forced_pure
                    ]
                    mask_p = _clip_mask_for_t2_walls(kept[:, :2], walls_pure)
                    if int(np.count_nonzero(mask_p)) >= 50:
                        kept = kept[mask_p]
                        fill = filled_bbox_fill_ratio(kept[:, :2], height_m=eff_occ_height_m)
                        out_bbox_fill_ratio = float(fill)
            elif (
                forced_pure is not None
                and len(forced_pure) == 4
                and (winner_xy is None or len(winner_xy) in (4, 6))
            ):
                rect_pure = fit_oriented_manhattan_rectangle(
                    refined_walls,
                    floor,
                    ceiling,
                    kept,
                    pcd_z_span,
                    keepouts=[],
                    trajectory=traj_leveled,
                    forced_wall_positions=forced_pure,
                )
                if len(rect_pure.get("walls") or []) == 4:
                    rect_pure_xy = np.array(
                        [rect_pure["vertices"][f"v{i}"] for i in range(4)], dtype=float
                    )
                    keep_existing_6 = False
                    if winner_xy is not None and len(winner_xy) == 6:
                        box_lim_pure = (
                            float(rect_pure_xy[:, 0].min()),
                            float(rect_pure_xy[:, 0].max()),
                            float(rect_pure_xy[:, 1].min()),
                            float(rect_pure_xy[:, 1].max()),
                        )
                        j_rect4 = float(
                            compute_scale_invariant_polygon_mdl_bic(
                                pts_structural,
                                rect_pure_xy,
                                height_m=float(cloud_height_m),
                                box_limits=box_lim_pure,
                                trajectory_xy=traj_leveled,
                                z_split=_fixture_sep_info.get("z_split"),
                                wb_3d=kept,
                                ray_bundle=ray_bundle_leveled,
                            )
                        )
                        j_win6, mdl_win6 = compute_scale_invariant_polygon_mdl_bic(
                            pts_structural,
                            winner_xy,
                            height_m=float(cloud_height_m),
                            box_limits=box_lim_pure,
                            trajectory_xy=traj_leveled,
                            z_split=_fixture_sep_info.get("z_split"),
                            wb_3d=kept,
                            ray_bundle=ray_bundle_leveled,
                            return_details=True,
                        )
                        keep_existing_6 = bool(mdl_win6.get("accept_m6", False)) and float(j_win6) < float(j_rect4)
                    if not keep_existing_6:
                        rect_snapped = rect_pure
                        winner_xy = rect_pure_xy
                        walls_pure = [
                            T2Wall(n=n_w, pos_hint=pos_m, pos_metric=pos_m, source="lidar_peak")
                            for n_w, pos_m in forced_pure
                        ]
                        mask_p = _clip_mask_for_t2_walls(kept[:, :2], walls_pure)
                        if int(np.count_nonzero(mask_p)) >= 50:
                            kept = kept[mask_p]
                            fill = filled_bbox_fill_ratio(kept[:, :2])
                            out_bbox_fill_ratio = float(fill)
        except Exception:
            logger.exception("Pure LiDAR topology wall extraction failed")

    if winner_xy is not None:
        if len(winner_xy) == 4:
            snapped = canonicalize_floorplan_se2(winner_xy, height_m)
        elif len(winner_xy) == 6:
            if _has_oblique_edge(winner_xy):
                snapped = canonicalize_polygon_se2(winner_xy, height_m)
            else:
                snapped = canonicalize_l_polygon_se2(winner_xy, height_m)
        elif len(winner_xy) >= 5:
            snapped = canonicalize_polygon_se2(winner_xy, height_m)
        else:
            snapped = rect_snapped

    if secondary_poly is not None and "floorplan_frame" in snapped:
        frame = snapped["floorplan_frame"]
        rot = np.asarray(frame.get("rotation_2x2"), dtype=float)
        trans = np.asarray(frame.get("translation_xy"), dtype=float).reshape(2)
        sec_pts = np.array(secondary_poly.exterior.coords)[:-1]
        sec_pts = close_orthogonal_polygon(sec_pts)
        sec_canon = (rot @ sec_pts.T).T + trans
        sec_canon = np.round(sec_canon, VERTEX_DECIMALS)
        n_sec = len(sec_canon)
        sec_vertices = {f"v{i}": [float(sec_canon[i, 0]), float(sec_canon[i, 1])] for i in range(n_sec)}
        sec_walls = [
            {
                "wall_index": i,
                "joints": [f"v{i}", f"v{(i + 1) % n_sec}"],
                "thickness_meters": DEFAULT_WALL_THICKNESS_M,
                "height_meters": float(height_m),
            }
            for i in range(n_sec)
        ]
        rooms_out = [{"id": "R1", "vertices": sec_vertices, "walls": sec_walls}]

    n_w = len(snapped.get("walls") or [])
    if heading_poly_attempted:
        if (
            winner_xy is not None
            and h_xy is not None
            and len(winner_xy) == len(h_xy)
            and np.array_equal(winner_xy, h_xy)
        ):
            heading_poly_accepted = True
            heading_poly_reject_reason = None
        elif heading_poly_reject_reason is None:
            heading_poly_reject_reason = "iou"

    l_shape_accepted = bool(n_w == 6 and not heading_poly_accepted)
    ngon_accepted = bool(n_w >= MIN_NGON_VERTICES and not heading_poly_accepted)
    if ngon_accepted or l_shape_accepted:
        ngon_reject_reason = None
    elif ngon_attempted:
        if heading_poly_accepted:
            ngon_reject_reason = "heading_poly_won"
        else:
            ngon_reject_reason = "iou"

    diagnostics = {
        "occupancy_raw_points": int(len(slice_pts)),
        "occupancy_kept_points": int(len(kept)),
        "refined_rotation_deg": float(yaw),
        "refine_applied": bool(abs(yaw) > 1e-6),
        "refine_line_count": int(line_count),
        "bbox_fill_ratio": out_bbox_fill_ratio,
        "edge_support": float(edge_support) if edge_support is not None else None,
        "mirror_reflection_detected": mirror_detected,
        "keepout_count": int(len(keepout_raw["strips"])),
        "keepout_open_bay": bool(any(s.get("open_bay") for s in keepout_raw["strips"])),
        "l_shape_accepted": bool(l_shape_accepted),
        "ngon_attempted": bool(ngon_attempted),
        "ngon_accepted": bool(ngon_accepted),
        "ngon_n": int(n_w),
        "ngon_reject_reason": ngon_reject_reason,
        "heading_poly_attempted": bool(heading_poly_attempted),
        "heading_poly_accepted": bool(heading_poly_accepted),
        "heading_poly_n": int(heading_poly_n),
        "heading_poly_reject_reason": heading_poly_reject_reason,
        "ceiling_source": ceiling_source,
        "ceiling_peak_m": float(h_peak),
        "ceiling_plane_m": float(ceiling_plane_m) if ceiling_plane_m is not None else None,
        "vggt_prior": vggt_diag,
        **choke_info,
    }

    if not snapped["walls"]:
        res = {
            "vertices": {},
            "walls": [],
            "portals": [],
            "floor": horizontal_record(floor),
            "ceiling": horizontal_record(ceiling),
            "height_m": float(height_m),
            "gravity_vector": _gravity_output_vector(gravity),
        }
        if res["ceiling"] is not None:
            res["ceiling"]["height_meters"] = float(height_m)
        res["level_frame"] = level_frame
        res["bbox_fill_ratio"] = out_bbox_fill_ratio
        diagnostics["neck_kind"] = neck_kind
        diagnostics["portal_count"] = 0
        res["diagnostics"] = diagnostics
        return res, work

    if n_w == 4 and "floorplan_frame" not in snapped:
        corners = np.array(
            [snapped["vertices"][f"v{i}"] for i in range(4)], dtype=float
        )
        wall_h = float(height_m)
        canon = canonicalize_floorplan_se2(corners, wall_h)
    else:
        canon = snapped

    frame = canon.get("floorplan_frame")
    layout_portals = emit_portals(neck, frame)
    diagnostics["neck_kind"] = neck_kind
    diagnostics["portal_count"] = len(layout_portals)

    out = {
        "vertices": canon.get("vertices", {}),
        "walls": canon.get("walls", []),
        "portals": layout_portals,
        "floor": horizontal_record(floor),
        "ceiling": horizontal_record(ceiling),
        "height_m": float(height_m),
        "gravity_vector": _gravity_output_vector(gravity),
    }
    if out["ceiling"] is not None:
        out["ceiling"]["height_meters"] = float(height_m)
    if frame is not None:
        out["floorplan_frame"] = frame
    out["level_frame"] = level_frame
    out["bbox_fill_ratio"] = out_bbox_fill_ratio
    out["diagnostics"] = diagnostics
    clear_interior_dims = rect_snapped.get("clear_interior_dimensions")
    if clear_interior_dims is not None:
        out["clear_interior_dimensions"] = copy.deepcopy(clear_interior_dims)
        if height_m is not None and float(height_m) >= 0.08 and np.isfinite(height_m):
            out["clear_interior_dimensions"]["height_m"] = float(round(height_m, 6))
            out["clear_interior_dimensions"]["height_cm"] = float(round(height_m * 100.0, 1))
    elif canon.get("vertices"):
        cv = canon["vertices"]
        s0, s1 = 0.0, 0.0
        if len(cv) == 4 and "v0" in cv and "v1" in cv and "v2" in cv:
            s0 = float(np.linalg.norm(np.array(cv["v1"]) - np.array(cv["v0"])))
            s1 = float(np.linalg.norm(np.array(cv["v2"]) - np.array(cv["v1"])))
        elif len(cv) == 6:
            xs = [float(v[0]) for v in cv.values()]
            ys = [float(v[1]) for v in cv.values()]
            s0 = float(max(xs) - min(xs))
            s1 = float(max(ys) - min(ys))
        if s0 > 0.0 and s1 > 0.0:
            short_s = min(s0, s1)
            long_s = max(s0, s1)
            out["clear_interior_dimensions"] = {
                "height_m": float(round(height_m, 6)),
                "short_side_m": float(round(short_s, 4)),
                "long_side_m": float(round(long_s, 4)),
                "height_cm": float(round(height_m * 100.0, 1)),
                "short_side_cm": float(round(short_s * 100.0, 1)),
                "long_side_cm": float(round(long_s * 100.0, 1)),
            }
    if rooms_out:
        out["rooms"] = rooms_out
    if keepout_raw["strips"]:
        out["keepouts"] = _keepouts_in_floorplan_frame(keepout_raw["strips"], frame)
    obstacles = extract_interior_3d_obstacles(
        pts,
        out.get("vertices", {}),
        out.get("walls", []),
        frame,
        float(height_m) if height_m is not None else 2.25,
        keepouts_canon=out.get("keepouts"),
        foreground_fixture_pts=foreground_fixture_pts,
        ray_bundle=ray_bundle_leveled,
    )
    if obstacles:
        out["obstacles"] = obstacles
    diagnostics["obstacle_count"] = len(obstacles)
    if (
        len(work.points) >= 500
        and isinstance(out.get("vertices"), dict)
        and len(out["vertices"]) >= 4
        and isinstance(out.get("floorplan_frame"), dict)
    ):
        try:
            from shapely.vectorized import contains as _contains_wf_xy

            verts_wf = out["vertices"]
            coords_wf = [verts_wf[f"v{i}"] for i in range(len(verts_wf)) if f"v{i}" in verts_wf]
            if len(coords_wf) >= 4:
                poly_wf = ShapelyPolygon(coords_wf).buffer(0.18 * max(1.0, s_ceil))
                rot_wf = np.asarray(out["floorplan_frame"].get("rotation_2x2", np.eye(2)), dtype=float)
                trans_wf = np.asarray(out["floorplan_frame"].get("translation_xy", [0.0, 0.0]), dtype=float).reshape(2)
                pts_wf = np.asarray(work.points, dtype=float)
                xy_wf = (rot_wf @ pts_wf[:, :2].T).T + trans_wf
                keep_wf = _contains_wf_xy(poly_wf, xy_wf[:, 0], xy_wf[:, 1])
                if int(np.count_nonzero(keep_wf)) >= 500:
                    work = work.select_by_index(np.flatnonzero(keep_wf).tolist())
        except Exception:
            pass
    return out, work




def canonicalize_l_polygon_se2(
    corners_xy: np.ndarray, height_meters: float
) -> dict:
    try:
        pts = np.asarray(corners_xy, dtype=float).reshape(6, 2)
    except (ValueError, TypeError):
        return {"vertices": {}, "walls": []}
    if not np.all(np.isfinite(pts)):
        return {"vertices": {}, "walls": []}

    # Search ONLY over the 4 proper 2D rotations in SO(2), det(R) = +1 (0, 90, 180, 270 deg)
    SO2_ROTATIONS = [
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, -1.0], [1.0, 0.0]]),
        np.array([[-1.0, 0.0], [0.0, -1.0]]),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
    ]

    best_score = -1e9
    best_rot = np.eye(2)
    best_t = np.zeros(2)
    best_ordered = None

    for rot_cand in SO2_ROTATIONS:
        primed = (rot_cand @ pts.T).T
        t_cand = -primed.min(axis=0)
        canon = primed + t_cand
        rounded = np.round(canon, VERTEX_DECIMALS)

        origin_i = int(np.argmin(rounded[:, 0] ** 2 + rounded[:, 1] ** 2))
        ordered = np.array(
            [rounded[(origin_i + k) % 6] for k in range(6)], dtype=float
        )
        if _signed_shoelace(ordered) < 0.0:
            ordered = ordered[::-1]
            origin_i = int(np.argmin(ordered[:, 0] ** 2 + ordered[:, 1] ** 2))
            ordered = np.array(
                [ordered[(origin_i + k) % 6] for k in range(6)], dtype=float
            )

        w = float(np.max(ordered[:, 0]))
        d = float(np.max(ordered[:, 1]))
        if w < 1e-6 or d < 1e-6:
            continue

        tol_sq = (0.05 * max(w, d)) ** 2
        origin_dist = float(np.min(ordered[:, 0] ** 2 + ordered[:, 1] ** 2))
        origin_ok = origin_dist <= tol_sq
        aspect_pref = 1000.0 if (w >= d) else 0.0

        # Bounding box corners: (0, 0), (w, 0), (w, d), (0, d).
        # Canonical preference: missing corner at Top-Left (0, d)
        d_tl = float(np.min((ordered[:, 0] - 0.0) ** 2 + (ordered[:, 1] - d) ** 2))
        tl_missing = d_tl > tol_sq

        score = aspect_pref
        if origin_ok:
            score += 50.0
        if tl_missing:
            score += 200.0

        if score > best_score:
            best_score = score
            best_rot = rot_cand
            best_t = t_cand
            best_ordered = ordered

    if best_ordered is None:
        return {"vertices": {}, "walls": []}

    ordered = best_ordered
    rot = best_rot
    t = best_t

    vertices = {
        f"v{i}": [float(ordered[i, 0]), float(ordered[i, 1])]
        for i in range(6)
    }
    walls = [
        {
            "wall_index": i,
            "joints": [f"v{i}", f"v{(i + 1) % 6}"],
            "thickness_meters": DEFAULT_WALL_THICKNESS_M,
            "height_meters": float(height_meters),
        }
        for i in range(6)
    ]
    return {
        "vertices": vertices,
        "walls": walls,
        "floorplan_frame": {
            "from": "floor_z0_xy",
            "to": "canonical_floorplan",
            "rotation_2x2": [
                [float(rot[0, 0]), float(rot[0, 1])],
                [float(rot[1, 0]), float(rot[1, 1])],
            ],
            "translation_xy": [float(t[0]), float(t[1])],
        },
    }


def canonicalize_polygon_se2(
    corners_xy: np.ndarray, height_meters: float
) -> dict:
    try:
        pts = np.asarray(corners_xy, dtype=float).reshape(-1, 2)
    except (ValueError, TypeError):
        return {"vertices": {}, "walls": []}
    n = len(pts)
    if n < 3 or not np.all(np.isfinite(pts)):
        return {"vertices": {}, "walls": []}
    rot = np.eye(2)
    primed = (rot @ pts.T).T
    t = -primed.min(axis=0)
    canon = primed + t
    rounded = np.round(canon, VERTEX_DECIMALS)
    origin_i = int(np.argmin(rounded[:, 0] ** 2 + rounded[:, 1] ** 2))
    ordered = np.array(
        [rounded[(origin_i + k) % n] for k in range(n)], dtype=float
    )
    if _signed_shoelace(ordered) < 0.0:
        ordered = ordered[::-1]
        origin_i = int(np.argmin(ordered[:, 0] ** 2 + ordered[:, 1] ** 2))
        ordered = np.array(
            [ordered[(origin_i + k) % n] for k in range(n)], dtype=float
        )
    xs, ys = ordered[:, 0], ordered[:, 1]
    if float(np.max(xs) - np.min(xs)) < float(np.max(ys) - np.min(ys)):
        rot90 = np.array([[0.0, -1.0], [1.0, 0.0]])
        rot = rot90 @ rot
        primed = (rot @ pts.T).T
        t = -primed.min(axis=0)
        rounded = np.round(primed + t, VERTEX_DECIMALS)
        origin_i = int(np.argmin(rounded[:, 0] ** 2 + rounded[:, 1] ** 2))
        ordered = np.array(
            [rounded[(origin_i + k) % n] for k in range(n)], dtype=float
        )
        if _signed_shoelace(ordered) < 0.0:
            ordered = ordered[::-1]
            origin_i = int(np.argmin(ordered[:, 0] ** 2 + ordered[:, 1] ** 2))
            ordered = np.array(
                [ordered[(origin_i + k) % n] for k in range(n)], dtype=float
            )
    vertices = {
        f"v{i}": [float(ordered[i, 0]), float(ordered[i, 1])]
        for i in range(n)
    }
    walls = [
        {
            "wall_index": i,
            "joints": [f"v{i}", f"v{(i + 1) % n}"],
            "thickness_meters": DEFAULT_WALL_THICKNESS_M,
            "height_meters": float(height_meters),
        }
        for i in range(n)
    ]
    return {
        "vertices": vertices,
        "walls": walls,
        "floorplan_frame": {
            "from": "gravity_work_xy",
            "to": "canonical_floorplan",
            "rotation_2x2": [
                [float(rot[0, 0]), float(rot[0, 1])],
                [float(rot[1, 0]), float(rot[1, 1])],
            ],
            "translation_xy": [float(t[0]), float(t[1])],
        },
    }


def _keepouts_in_floorplan_frame(strips: list, frame: dict | None) -> list[dict]:
    if not frame:
        return [dict(s) for s in strips]
    try:
        rot = np.asarray(frame.get("rotation_2x2"), dtype=float)
        trans = np.asarray(frame.get("translation_xy"), dtype=float).reshape(2)
    except (TypeError, ValueError):
        return [dict(s) for s in strips]
    if rot.shape != (2, 2) or not np.all(np.isfinite(rot)) or not np.all(np.isfinite(trans)):
        return [dict(s) for s in strips]
    out = []
    for strip in strips:
        item = dict(strip)
        poly = np.asarray(strip.get("polygon"), dtype=float)
        if poly.ndim == 2 and poly.shape[1] >= 2:
            xy = (rot @ poly[:, :2].T).T + trans
            item["polygon"] = np.round(xy, VERTEX_DECIMALS).tolist()
        out.append(item)
    return out


def canonicalize_floorplan_se2(
    corners_xy: np.ndarray, height_meters: float
) -> dict:
    try:
        pts = np.asarray(corners_xy, dtype=float).reshape(4, 2)
    except (ValueError, TypeError):
        return {"vertices": {}, "walls": []}
    if not np.all(np.isfinite(pts)):
        return {"vertices": {}, "walls": []}
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    w_max = float(np.max(lengths))
    if w_max < 1e-9:
        return {"vertices": {}, "walls": []}
    if float(np.max(np.abs(lengths - lengths[0]))) < 1e-9:
        i_long = int(np.argmin(pts[:, 0] + pts[:, 1]))
    else:
        i_long = int(np.argmax(lengths))
    u = edges[i_long]
    nrm = float(np.linalg.norm(u))
    if nrm < 1e-9:
        return {"vertices": {}, "walls": []}
    u = u / nrm
    R0 = np.array([[u[0], u[1]], [-u[1], u[0]]], dtype=float)

    # Search ONLY over the 4 proper 2D rotations in SO(2), det(R) = +1 (0, 90, 180, 270 deg)
    SO2_ROTATIONS = [
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, -1.0], [1.0, 0.0]]),
        np.array([[-1.0, 0.0], [0.0, -1.0]]),
        np.array([[0.0, 1.0], [-1.0, 0.0]]),
    ]

    best_score = -1e9
    best_rot = R0
    best_t = np.zeros(2)
    best_w, best_d = 0.0, 0.0

    for r_k in SO2_ROTATIONS:
        rot_cand = r_k @ R0
        primed = (rot_cand @ pts.T).T
        t_cand = -primed.min(axis=0)
        canon = primed + t_cand
        w_cand = float(canon[:, 0].max())
        d_cand = float(canon[:, 1].max())
        if w_cand < 1e-9 or d_cand < 1e-9:
            continue

        score = 100.0 if (w_cand >= d_cand) else 0.0
        trace_val = float(rot_cand[0, 0] + rot_cand[1, 1])
        score += trace_val * 0.1

        if score > best_score:
            best_score = score
            best_rot = rot_cand
            best_t = t_cand
            best_w = w_cand
            best_d = d_cand

    rot = best_rot
    t = best_t
    w = float(round(best_w, VERTEX_DECIMALS))
    d = float(round(best_d, VERTEX_DECIMALS))
    if w < 1e-9 or not np.isfinite(w) or not np.isfinite(d):
        return {"vertices": {}, "walls": []}
    vertices = {
        "v0": [0.0, 0.0],
        "v1": [w, 0.0],
        "v2": [w, d],
        "v3": [0.0, d],
    }
    walls = [
        {
            "wall_index": i,
            "joints": [f"v{i}", f"v{(i + 1) % 4}"],
            "thickness_meters": DEFAULT_WALL_THICKNESS_M,
            "height_meters": float(height_meters),
        }
        for i in range(4)
    ]
    return {
        "vertices": vertices,
        "walls": walls,
        "floorplan_frame": {
            "from": "gravity_work_xy",
            "to": "canonical_floorplan",
            "rotation_2x2": [
                [float(rot[0, 0]), float(rot[0, 1])],
                [float(rot[1, 0]), float(rot[1, 1])],
            ],
            "translation_xy": [float(t[0]), float(t[1])],
        },
    }


def _signed_shoelace(xy: np.ndarray) -> float:
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _span_along(xy: np.ndarray, axis: np.ndarray) -> float:
    if xy is None or len(xy) == 0:
        return 0.0
    s = np.asarray(xy, dtype=float) @ np.asarray(axis, dtype=float)
    return float(s.max() - s.min())


def _outer_occupancy_along(
    xy: np.ndarray,
    direction: np.ndarray,
    bin_m: float = OCC_OUTER_BIN_M,
    min_frac: float = OCC_OUTER_MIN_FRAC,
    min_count: int = OCC_OUTER_MIN_COUNT,
) -> float | None:
    """Outermost dense occupancy support along ``direction`` (projection).

    Sparse mirror/door tails below ``min_frac`` of the peak bin are ignored so
    a walk-envelope cap can still reject ghosts that are not in the occupancy
    mass. Dense outer walls beyond a short walk standoff are kept.
    """
    pts = np.asarray(xy, dtype=float)
    d = np.asarray(direction, dtype=float).reshape(-1)
    if pts.ndim != 2 or len(pts) < 20 or d.size < 2:
        return None
    nrm = float(np.linalg.norm(d[:2]))
    if nrm < GRAVITY_NORM_EPS:
        return None
    proj = pts[:, :2] @ (d[:2] / nrm)
    if not np.all(np.isfinite(proj)):
        return None
    pmin = float(np.min(proj))
    pmax = float(np.max(proj))
    if pmax - pmin < bin_m:
        return pmax
    bins = np.arange(pmin, pmax + bin_m, bin_m)
    if len(bins) < 3:
        return pmax
    counts, edges = np.histogram(proj, bins=bins)
    if len(counts) == 0:
        return pmax
    cmax = float(np.max(counts))
    if cmax <= 0.0:
        return pmax
    thresh = max(float(min_count), float(min_frac) * cmax)
    valid = np.flatnonzero(counts >= thresh)
    if len(valid) == 0:
        return float(np.percentile(proj, 98.5))
    i1 = int(valid[-1])
    i0 = i1
    while i0 > 0 and counts[i0 - 1] >= thresh:
        i0 -= 1
    run_start = float(edges[i0])
    run_end = float(edges[i1 + 1])
    span = float(np.max(proj) - np.min(proj))
    far_side = float(np.min(proj)) + 0.40 * span
    if (run_end - run_start) >= OCC_THICK_SLAB_M and run_start >= far_side:
        return run_start
    return run_end


def _wall_along_walk_occupancy(
    xy: np.ndarray,
    direction: np.ndarray,
    traj_xy: np.ndarray,
) -> float | None:
    try:
        pts = np.asarray(xy, dtype=float)
        d = np.asarray(direction, dtype=float).reshape(-1)
        if pts.ndim != 2 or len(pts) < 20 or d.size < 2:
            return None
        nrm = float(np.linalg.norm(d[:2]))
        if nrm < GRAVITY_NORM_EPS:
            return None
        dhat = d[:2] / nrm
        proj = pts[:, :2] @ dhat
        if not np.all(np.isfinite(proj)):
            return None
        if traj_xy is None:
            return None
        traj = np.asarray(traj_xy, dtype=float)
        if traj.ndim != 2 or traj.shape[0] < 1 or traj.shape[1] < 2:
            return None
        walk_proj = traj[:, :2] @ dhat
        if not np.all(np.isfinite(walk_proj)):
            return None
        walk_min = float(np.min(walk_proj))
        walk_max = float(np.max(walk_proj))
        bin_m = float(OCC_OUTER_BIN_M)
        pmin = float(np.min(proj))
        pmax = float(np.max(proj))
        if pmax - pmin < bin_m:
            return pmax
        bins = np.arange(pmin, pmax + bin_m, bin_m)
        if len(bins) < 3:
            return pmax
        counts, edges = np.histogram(proj, bins=bins)
        if len(counts) == 0:
            return pmax
        cmax = float(np.max(counts))
        if cmax <= 0.0:
            return pmax
        thresh = max(float(OCC_OUTER_MIN_COUNT), float(OCC_OUTER_MIN_FRAC) * cmax)
        valid = np.flatnonzero(counts >= thresh)
        if len(valid) == 0:
            return float(np.percentile(proj, 98.5))
        i1 = int(valid[-1])
        i0 = i1
        while i0 > 0 and counts[i0 - 1] >= thresh:
            i0 -= 1
        run_start = float(edges[i0])
        run_end = float(edges[i1 + 1])
        entered = (
            (run_end - run_start) >= float(OCC_THICK_SLAB_M)
            and run_start >= walk_min + float(WALK_ENTERED_MARGIN_M)
            and walk_max >= run_start
            and run_start >= walk_max - float(OCC_THICK_SLAB_M)
        )
        if entered:
            return run_start
        best_count = -1.0
        best_center = None
        for i in range(len(counts)):
            if float(counts[i]) < thresh:
                continue
            center = 0.5 * (float(edges[i]) + float(edges[i + 1]))
            if center <= walk_max:
                continue
            if (float(counts[i]) > best_count) or (
                float(counts[i]) == best_count
                and best_center is not None
                and center < best_center
            ):
                best_count = float(counts[i])
                best_center = center
        if best_center is not None:
            return float(best_center)
        return run_end
    except Exception:
        return None


def _find_wall_density_peak(
    dist_vals: np.ndarray | list[float],
    bin_size: float = 0.04,
    min_peak_count: int = 25,
    prominence_ratio: float = 1.8,
) -> float:
    arr = np.asarray(dist_vals, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0
    if len(arr) == 1:
        return float(arr[0])

    p98 = float(np.percentile(arr, 98.5))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if max_v - min_v < bin_size:
        return p98

    bins = np.arange(min_v, max_v + bin_size, bin_size)
    if len(bins) < 3:
        return p98

    counts, edges = np.histogram(arr, bins=bins)
    if len(counts) == 0:
        return p98

    c_max = float(np.max(counts))
    c_med = float(np.median(counts))

    if c_max < min_peak_count or c_max < prominence_ratio * max(c_med, 1.0):
        return p98

    thresh = max(float(min_peak_count), 0.25 * c_max)
    peaks = [i for i in range(len(counts)) if counts[i] >= thresh]
    if not peaks:
        return p98

    best_peak_idx = peaks[-1]
    low_e = float(edges[best_peak_idx])
    high_e = float(edges[best_peak_idx + 1])
    in_peak = arr[(arr >= low_e - 0.01) & (arr <= high_e + 0.01)]
    if len(in_peak) > 0:
        return float(np.median(in_peak))
    return float(0.5 * (low_e + high_e))


def fit_oriented_manhattan_rectangle(
    walls: list[dict],
    floor: dict | None,
    ceiling: dict | None,
    pcd_points: np.ndarray,
    pcd_z_span: float,
    keepouts: list[dict] | None = None,
    trajectory: np.ndarray | None = None,
    max_standoff_m: float = MAX_STANDOFF_M,
    *,
    forced_wall_positions: list[tuple[np.ndarray, float]] | None = None,
) -> dict:
    height_meters = _wall_height(floor, ceiling, pcd_z_span)
    pcd_points = np.asarray(pcd_points, dtype=float)
    if pcd_points.ndim != 2 or pcd_points.shape[1] < 2:
        pcd_points = np.zeros((0, 3))
    inlier_xy = []
    for w in walls:
        pts = np.asarray(w.get("inliers", []), dtype=float)
        if pts.ndim == 2 and pts.shape[0] and pts.shape[1] >= 2:
            inlier_xy.append(pts[:, :2])
    if pcd_points is not None and len(pcd_points):
        fallback_xy = pcd_points[:, :2]
    elif floor is not None and len(np.asarray(floor.get("inliers", []), dtype=float)):
        fallback_xy = np.asarray(floor["inliers"], dtype=float)[:, :2]
    else:
        fallback_xy = np.zeros((0, 2))

    if not walls and not forced_wall_positions and len(fallback_xy) < 4:
        return {
            "vertices": {},
            "walls": [],
            "mirror_reflection_detected": False,
            "clear_interior_dimensions": None,
        }
    if len(fallback_xy):
        c = 0.5 * (fallback_xy.min(axis=0) + fallback_xy.max(axis=0))
    elif inlier_xy:
        c = np.mean(np.vstack(inlier_xy), axis=0)
    elif forced_wall_positions:
        c = np.array([0.0, 0.0])
    else:
        return {
            "vertices": {},
            "walls": [],
            "mirror_reflection_detected": False,
            "clear_interior_dimensions": None,
        }

    best_n = None
    if forced_wall_positions is not None and len(forced_wall_positions) == 4:
        n0 = np.asarray(forced_wall_positions[0][0], dtype=float).reshape(-1)[:2]
        nrm0 = float(np.linalg.norm(n0))
        if nrm0 >= GRAVITY_NORM_EPS:
            best_n = n0 / nrm0
    if best_n is None:
        best_count = -1
        for w in walls:
            n = np.asarray(w.get("n", [0, 0, 0]), dtype=float).reshape(3)
            nxy = n[:2]
            nrm = float(np.linalg.norm(nxy))
            if nrm < GRAVITY_NORM_EPS:
                continue
            cnt = int(w.get("inlier_count", len(w.get("inliers", []))))
            if cnt > best_count:
                best_count = cnt
                best_n = nxy / nrm
        if best_n is not None and len(walls) >= 5 and max(abs(float(best_n[0])), abs(float(best_n[1]))) >= float(np.cos(np.radians(15.0))):
            if abs(float(best_n[0])) >= abs(float(best_n[1])):
                best_n = np.array([1.0 if best_n[0] >= 0.0 else -1.0, 0.0], dtype=float)
            else:
                best_n = np.array([0.0, 1.0 if best_n[1] >= 0.0 else -1.0], dtype=float)
    if best_n is None and forced_wall_positions:
        n0 = np.asarray(forced_wall_positions[0][0], dtype=float).reshape(-1)[:2]
        nrm0 = float(np.linalg.norm(n0))
        if nrm0 >= GRAVITY_NORM_EPS:
            best_n = n0 / nrm0

    traj_xy = None
    if trajectory is not None:
        traj_arr = np.asarray(trajectory, dtype=float)
        if traj_arr.ndim == 2 and len(traj_arr) > 0 and traj_arr.shape[1] >= 2:
            traj_xy = traj_arr[:, :2]

    if best_n is None:
        if traj_xy is not None and len(traj_xy) >= 2:
            centered = traj_xy - np.mean(traj_xy, axis=0)
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            best_n = eigvecs[:, 1]
        elif len(fallback_xy) >= 2:
            centered = fallback_xy - np.mean(fallback_xy, axis=0)
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            best_n = eigvecs[:, 1]
        else:
            best_n = np.array([1.0, 0.0], dtype=float)

    nrm_b = float(np.linalg.norm(best_n))
    if nrm_b > 1e-6:
        best_n = best_n / nrm_b
    else:
        best_n = np.array([1.0, 0.0], dtype=float)

    u1 = best_n
    u2 = np.array([-u1[1], u1[0]], dtype=float)
    dirs = [u1, -u1, u2, -u2]

    if forced_wall_positions is not None and len(forced_wall_positions) == 4:
        selected = [None] * 4
        for n_xy, pos_metric in forced_wall_positions:
            n_xy = np.asarray(n_xy, dtype=float).reshape(-1)[:2]
            nrm = float(np.linalg.norm(n_xy))
            if nrm < GRAVITY_NORM_EPS:
                continue
            n_xy = n_xy / nrm
            k = int(np.argmax([float(n_xy @ d) for d in dirs]))
            d = dirs[k]
            n = np.array([d[0], d[1], 0.0], dtype=float)
            n = n / float(np.linalg.norm(n))
            selected[k] = {"n": n, "d": -float(pos_metric)}
        if any(s is None for s in selected):
            return {
                "vertices": {},
                "walls": [],
                "mirror_reflection_detected": False,
                "clear_interior_dimensions": None,
            }
        order = [0, 2, 1, 3]
        corners = []
        for i in range(4):
            a = selected[order[i]]
            b = selected[order[(i + 1) % 4]]
            p = intersect_lines_2d(
                float(a["n"][0]), float(a["n"][1]), float(a["d"]),
                float(b["n"][0]), float(b["n"][1]), float(b["d"]),
            )
            if p is None:
                return {
                    "vertices": {},
                    "walls": [],
                    "mirror_reflection_detected": False,
                    "clear_interior_dimensions": None,
                }
            corners.append(p)
        xy = np.stack(corners, axis=0)
        if _signed_shoelace(xy) < 0.0:
            xy = xy[::-1]
        vertices = {f"v{i}": [float(xy[i, 0]), float(xy[i, 1])] for i in range(4)}
        walls_out = [
            {
                "wall_index": i,
                "joints": [f"v{i}", f"v{(i + 1) % 4}"],
                "thickness_meters": DEFAULT_WALL_THICKNESS_M,
                "height_meters": height_meters,
            }
            for i in range(4)
        ]
        s0 = float(np.linalg.norm(xy[1] - xy[0]))
        s1 = float(np.linalg.norm(xy[2] - xy[1]))
        short_side = min(s0, s1)
        long_side = max(s0, s1)
        clear_interior_dimensions = {
            "height_m": float(round(height_meters, 6)),
            "short_side_m": float(round(short_side, 4)),
            "long_side_m": float(round(long_side, 4)),
            "height_cm": float(round(height_meters * 100.0, 1)),
            "short_side_cm": float(round(short_side * 100.0, 1)),
            "long_side_cm": float(round(long_side * 100.0, 1)),
        }
        return {
            "vertices": vertices,
            "walls": walls_out,
            "mirror_reflection_detected": False,
            "clear_interior_dimensions": clear_interior_dimensions,
        }

    standoffs = [float(max_standoff_m)] * 4

    bins: list[list[dict]] = [[], [], [], []]
    for w in walls:
        nxy = np.asarray(w["n"], dtype=float).reshape(3)[:2]
        nrm = float(np.linalg.norm(nxy))
        if nrm < GRAVITY_NORM_EPS:
            continue
        nxy = nxy / nrm
        pts = np.asarray(w.get("inliers", []), dtype=float)
        if pts.ndim == 2 and len(pts) and pts.shape[1] >= 2:
            ci = np.mean(pts[:, :2], axis=0)
            if float(nxy @ (ci - c)) < 0.0:
                nxy = -nxy
        dots = [float(nxy @ d) for d in dirs]
        k = int(np.argmax(dots))
        if dots[k] < MANHATTAN_ASSIGN_DOT_MIN:
            continue
        bins[k].append(w)

    def _best_wall(candidates, _d_perp):
        if not candidates:
            return None
        def _score(w):
            n_in = int(w.get("inlier_count", len(w["inliers"])))
            span = _span_along(np.asarray(w["inliers"], dtype=float)[:, :2], _d_perp)
            return float(n_in) * float(span)
        return max(candidates, key=_score)

    caps = [None] * 4
    if traj_xy is not None and len(traj_xy) > 0:
        for k_dir, d_dir in enumerate(dirs):
            traj_cap = float(np.max(traj_xy @ d_dir)) + float(standoffs[k_dir])
            occ_outer = _outer_occupancy_along(fallback_xy, d_dir)
            pos = _wall_along_walk_occupancy(fallback_xy, d_dir, traj_xy)
            if pos is None or (occ_outer is not None and occ_outer > pos):
                pos = occ_outer
            if pos is not None:
                caps[k_dir] = float(pos)
            else:
                caps[k_dir] = traj_cap
                d_perp = np.array([-d_dir[1], d_dir[0]], dtype=float)
                bw = _best_wall(bins[k_dir], d_perp)
                if bw is not None:
                    wpts = np.asarray(bw["inliers"], dtype=float)
                    best_pos = float(np.mean(wpts[:, :2] @ d_dir))
                    if (
                        best_pos > traj_cap
                        and occ_outer is not None
                        and occ_outer >= best_pos - 0.10
                    ):
                        caps[k_dir] = max(traj_cap, min(best_pos + 0.05, occ_outer))

    if keepouts is None and len(fallback_xy) >= 50:
        raw = detect_builtin_keepouts(
            pcd_points if pcd_points is not None and len(pcd_points) >= 50 else fallback_xy,
            trajectory=traj_xy,
        )
        keepouts = raw.get("strips", [])
    strips = keepouts if keepouts is not None else []
    has_builtin = bool(strips) or any(len(bins[k]) >= 2 for k in range(4))

    side_vecs = {
        "+x": np.array([1.0, 0.0]),
        "-x": np.array([-1.0, 0.0]),
        "+y": np.array([0.0, 1.0]),
        "-y": np.array([0.0, -1.0]),
    }
    matched_strips: list[list[dict]] = [[], [], [], []]
    for s in strips:
        sv = side_vecs.get(s.get("side"))
        best_k = None
        if sv is not None:
            k_cand = int(np.argmax([float(d @ sv) for d in dirs]))
            if float(dirs[k_cand] @ sv) >= 0.5:
                best_k = k_cand
        if best_k is None and s.get("polygon"):
            poly_c = np.mean(np.asarray(s["polygon"], dtype=float)[:, :2], axis=0)
            rel = poly_c - c
            if np.linalg.norm(rel) > 1e-4:
                best_k = int(np.argmax([float(d @ rel) for d in dirs]))
        if best_k is not None:
            matched_strips[best_k].append(s)

    dominant_anchors = [None] * 4
    dominant_scores = [0.0] * 4
    for k, d in enumerate(dirs):
        d_perp = np.array([-d[1], d[0]], dtype=float)
        strips_k = matched_strips[k]
        cap_k = caps[k]
        if strips_k:
            poly_outer = max(float(np.max(np.asarray(s["polygon"], dtype=float)[:, :2] @ d)) for s in strips_k)
            if cap_k is not None:
                poly_outer = min(poly_outer, cap_k)
            outer_cands = [
                w for w in bins[k]
                if abs(float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) - poly_outer) <= 0.30
                and (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k + 0.10)
            ]
            if outer_cands:
                bw = _best_wall(outer_cands, d_perp)
                w_pos = float(np.mean(np.asarray(bw["inliers"], dtype=float)[:, :2] @ d))
                eff_pos = max(w_pos, poly_outer)
                if cap_k is not None:
                    eff_pos = min(eff_pos, cap_k)
                dominant_anchors[k] = eff_pos * np.array([d[0], d[1], 0.0])
                dominant_scores[k] = max(
                    float(bw.get("inlier_count", len(bw["inliers"]))) * _span_along(
                        np.asarray(bw["inliers"], dtype=float)[:, :2], d_perp
                    ),
                    3000.0,
                )
            elif any(s.get("open_bay") for s in strips_k):
                eff_pos = poly_outer
                if cap_k is not None:
                    eff_pos = min(eff_pos, cap_k)
                dominant_anchors[k] = eff_pos * np.array([d[0], d[1], 0.0])
                dominant_scores[k] = 3000.0 * max(float(s.get("length_m", 2.0)) for s in strips_k)
            else:
                valid_cands = [
                    w for w in bins[k]
                    if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
                ]
                bw = _best_wall(valid_cands if valid_cands else bins[k], d_perp)
                if bw is not None:
                    dominant_anchors[k] = np.mean(np.asarray(bw["inliers"], dtype=float), axis=0)
                    dominant_scores[k] = float(bw.get("inlier_count", len(bw["inliers"]))) * _span_along(
                        np.asarray(bw["inliers"], dtype=float)[:, :2], d_perp
                    )
        elif has_builtin and bins[k]:
            positions = [float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) for w in bins[k]]
            max_pos = max(positions)
            min_pos = min(positions)
            bw = None
            if max_pos - min_pos >= 0.30:
                outer_cands = [
                    w for w, pos in zip(bins[k], positions)
                    if pos >= max_pos - 0.20 and (cap_k is None or pos <= cap_k)
                ]
                valid_outer = [
                    w for w in outer_cands
                    if _span_along(np.asarray(w["inliers"], dtype=float)[:, :2], d_perp) >= 0.5
                    and int(w.get("inlier_count", len(w["inliers"]))) >= 100
                ]
                if valid_outer:
                    bw = _best_wall(valid_outer, d_perp)
            if bw is None:
                valid_cands = [
                    w for w in bins[k]
                    if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
                ]
                bw = _best_wall(valid_cands if valid_cands else bins[k], d_perp)
            if bw is not None:
                dominant_anchors[k] = np.mean(np.asarray(bw["inliers"], dtype=float), axis=0)
                dominant_scores[k] = float(bw.get("inlier_count", len(bw["inliers"]))) * _span_along(
                    np.asarray(bw["inliers"], dtype=float)[:, :2], d_perp
                )
        else:
            valid_cands = [
                w for w in bins[k]
                if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
            ]
            bw = _best_wall(valid_cands if valid_cands else bins[k], d_perp)
            if bw is not None:
                dominant_anchors[k] = np.mean(np.asarray(bw["inliers"], dtype=float), axis=0)
                dominant_scores[k] = float(bw.get("inlier_count", len(bw["inliers"]))) * _span_along(
                    np.asarray(bw["inliers"], dtype=float)[:, :2], d_perp
                )
        if cap_k is not None and dominant_anchors[k] is not None:
            curr_d = float(dominant_anchors[k][:2] @ d)
            if curr_d > cap_k:
                dominant_anchors[k] = dominant_anchors[k] + (cap_k - curr_d) * np.array([d[0], d[1], 0.0])

    is_primary = [False] * 4
    for pair in ((0, 1), (2, 3)):
        p0, p1 = pair
        if dominant_scores[p0] >= dominant_scores[p1]:
            is_primary[p0] = True
        else:
            is_primary[p1] = True

    proj0 = fallback_xy @ dirs[0] if len(fallback_xy) else np.array([])
    span_axis0 = float(np.percentile(proj0, 98) - np.percentile(proj0, 2)) if len(proj0) else 0.0
    proj1 = fallback_xy @ dirs[2] if len(fallback_xy) else np.array([])
    span_axis1 = float(np.percentile(proj1, 98) - np.percentile(proj1, 2)) if len(proj1) else 0.0

    selected = []
    anchors = [None] * 4
    mirror_reflection_detected = False
    for k, d in enumerate(dirs):
        d_perp = np.array([-d[1], d[0]], dtype=float)
        opp_k = k ^ 1
        opp_anchor = dominant_anchors[opp_k]
        other_span = span_axis1 if (k in (0, 1)) else span_axis0
        strips_k = matched_strips[k]
        cap_k = caps[k]

        anchor = None
        chosen = None

        if strips_k:
            poly_outer = max(float(np.max(np.asarray(s["polygon"], dtype=float)[:, :2] @ d)) for s in strips_k)
            if cap_k is not None:
                poly_outer = min(poly_outer, cap_k)
            outer_cands = [
                w for w in bins[k]
                if abs(float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) - poly_outer) <= 0.30
                and (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
            ]
            if outer_cands:
                chosen = _best_wall(outer_cands, d_perp)
                w_pos = float(np.mean(np.asarray(chosen["inliers"], dtype=float)[:, :2] @ d))
                eff_pos = max(w_pos, poly_outer)
                if cap_k is not None:
                    eff_pos = min(eff_pos, cap_k)
                anchor = eff_pos * np.array([d[0], d[1], 0.0])
            elif any(s.get("open_bay") for s in strips_k):
                eff_pos = poly_outer
                if cap_k is not None:
                    eff_pos = min(eff_pos, cap_k)
                anchor = eff_pos * np.array([d[0], d[1], 0.0])
            else:
                valid_cands = [
                    w for w in bins[k]
                    if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
                ]
                chosen = _best_wall(valid_cands if valid_cands else bins[k], d_perp)
        elif has_builtin and bins[k]:
            positions = [float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) for w in bins[k]]
            max_pos = max(positions)
            min_pos = min(positions)
            if max_pos - min_pos >= 0.30:
                outer_cands = [
                    w for w, pos in zip(bins[k], positions)
                    if pos >= max_pos - 0.20 and (cap_k is None or pos <= cap_k)
                ]
                valid_outer = [
                    w for w in outer_cands
                    if _span_along(np.asarray(w["inliers"], dtype=float)[:, :2], d_perp) >= 0.5
                    and int(w.get("inlier_count", len(w["inliers"]))) >= 100
                ]
                if valid_outer:
                    chosen = _best_wall(valid_outer, d_perp)
                    anchor = np.mean(np.asarray(chosen["inliers"], dtype=float), axis=0)
            if chosen is None:
                valid_cands = [
                    w for w in bins[k]
                    if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
                ]
                chosen = _best_wall(valid_cands if valid_cands else bins[k], d_perp)
        else:
            valid_cands = [
                w for w in bins[k]
                if (cap_k is None or float(np.mean(np.asarray(w["inliers"], dtype=float)[:, :2] @ d)) <= cap_k)
            ]
            chosen = _best_wall(valid_cands if valid_cands else bins[k], d_perp)

        if chosen is not None and anchor is None:
            tspan = _span_along(np.asarray(chosen["inliers"], dtype=float)[:, :2], d_perp)
            fspan = _span_along(fallback_xy, d_perp)
            if fspan > MANHATTAN_MIN_SPAN_M and tspan < MANHATTAN_FURNITURE_SPAN_RATIO * fspan:
                chosen = None

        if opp_anchor is not None and len(fallback_xy):
            dist_pts = (fallback_xy - opp_anchor[:2]) @ d
            if cap_k is not None:
                pts_pos = fallback_xy @ d
                valid_dist = dist_pts[pts_pos <= cap_k]
                p95_dist = float(np.percentile(valid_dist, 95)) if len(valid_dist) else float(np.percentile(dist_pts, 95))
            else:
                p95_dist = float(np.percentile(dist_pts, 95))
            cand_dist = float(
                (np.mean(np.asarray(chosen["inliers"], dtype=float)[:, :2], axis=0) - opp_anchor[:2]) @ d
            ) if chosen is not None else p95_dist
            span_along_d = max(float(cand_dist), float(p95_dist), 0.50)

            if not is_primary[k]:
                # 1. Interior partition check:
                if chosen is not None and (cand_dist < p95_dist - 0.35):
                    cand_inliers = int(chosen.get("inlier_count", len(chosen["inliers"])))
                    cand_span = _span_along(
                        np.asarray(chosen["inliers"], dtype=float)[:, :2], d_perp
                    )
                    if cand_inliers < 80 or cand_span < 0.6:
                        chosen = None

            # 2. Mirror reflection check (detect multipath points extending beyond true wall without hardcoded bounds):
            pos_dist = dist_pts[dist_pts >= MIRROR_MIN_POS_DIST_M]
            if len(pos_dist) >= 60:
                d_max = float(pos_dist.max())
                h_bins = np.arange(MIRROR_MIN_POS_DIST_M, d_max + 0.06, 0.05)
                if len(h_bins) >= 3:
                    counts, edges = np.histogram(pos_dist, bins=h_bins)
                    c_max = float(np.max(counts)) if len(counts) else 0.0
                    if c_max >= 20:
                        peaks = [i for i in range(len(counts)) if counts[i] >= 0.25 * c_max]
                        if peaks:
                            drop_dist = float(edges[peaks[-1] + 1])
                            p98_d = float(np.percentile(pos_dist, 98.5))
                            tail_threshold = max(MIRROR_TAIL_ABS_M, MIRROR_TAIL_REL * span_along_d)
                            if p98_d > drop_dist + tail_threshold:
                                cam_past_drop = False
                                if traj_xy is not None and len(traj_xy) > 0:
                                    max_cam_d = float(np.max((traj_xy - opp_anchor[:2]) @ d))
                                    if max_cam_d > drop_dist + 0.15:
                                        cam_past_drop = True
                                if not cam_past_drop:
                                    mirror_reflection_detected = True
                                    chosen = None
                                    anchor = opp_anchor + float(drop_dist) * np.array([d[0], d[1], 0.0])

            # Built-in furniture check: applies even if is_primary, because high inlier count on furniture front can falsely make it primary
            if has_builtin and chosen is not None and cand_dist < p95_dist - 0.35:
                chosen = None

        if traj_xy is not None and len(traj_xy) > 0 and len(fallback_xy) and not mirror_reflection_detected and not strips_k:
            if chosen is not None:
                cur_pos = float(
                    np.mean(np.asarray(chosen["inliers"], dtype=float)[:, :2] @ d)
                )
            elif anchor is not None:
                cur_pos = float(np.asarray(anchor, dtype=float)[:2] @ d)
            else:
                cur_pos = None
            occ_outer = _wall_along_walk_occupancy(fallback_xy, d, traj_xy)
            if occ_outer is None:
                occ_outer = _outer_occupancy_along(fallback_xy, d)
            if (
                cur_pos is not None
                and occ_outer is not None
                and abs(occ_outer - cur_pos) >= OCC_INNER_TO_OUTER_M
            ):
                chosen = None
                zmean = float(np.mean(pcd_points[:, 2])) if len(pcd_points) else 0.0
                d2 = np.asarray(d, dtype=float).reshape(-1)[:2]
                nrm2 = float(np.linalg.norm(d2))
                if nrm2 >= GRAVITY_NORM_EPS:
                    d2 = d2 / nrm2
                    anchor = np.array(
                        [d2[0] * occ_outer, d2[1] * occ_outer, zmean], dtype=float
                    )

        if anchor is None:
            if chosen is not None:
                anchor = np.mean(np.asarray(chosen["inliers"], dtype=float), axis=0)
            else:
                # Infer wall position when chosen is None (e.g. mirror blindness or missing wall):
                ortho_extents = []
                for ok_idx in ((2, 3) if k in (0, 1) else (0, 1)):
                    for bw_w in bins[ok_idx]:
                        inls_w = np.asarray(bw_w.get("inliers", []), dtype=float)
                        if len(inls_w) >= 20:
                            ortho_extents.append(float(np.percentile(inls_w[:, :2] @ d, 98)))
                max_ortho_extent = max(ortho_extents) if ortho_extents else None

                floor_pts = None
                if floor is not None and len(np.asarray(floor.get("inliers", []), dtype=float)):
                    floor_pts = np.asarray(floor["inliers"], dtype=float)[:, :2]
                elif len(pcd_points) and pcd_points.shape[1] >= 3:
                    f_mask = pcd_points[:, 2] <= 0.20
                    if np.count_nonzero(f_mask) >= 50:
                        floor_pts = pcd_points[f_mask, :2]
                floor_p98 = float(np.percentile(floor_pts @ d, 98)) if (floor_pts is not None and len(floor_pts) >= 50) else None

                min_cam_bound = None
                traj_in_bbox = False
                if traj_xy is not None and len(traj_xy) > 0:
                    max_cam_d = float(np.max(traj_xy @ d))
                    traj_in_bbox = True
                    if len(fallback_xy) > 0:
                        max_occ_d = float(np.percentile(fallback_xy @ d, 99.0))
                        if max_cam_d > max_occ_d + 0.30:
                            traj_in_bbox = False
                    if cap_k is not None and max_cam_d > cap_k + 0.20:
                        traj_in_bbox = False
                    if traj_in_bbox:
                        min_cam_bound = max_cam_d + 0.20

                inf_cands = []
                if max_ortho_extent is not None:
                    inf_cands.append(max_ortho_extent)
                if floor_p98 is not None:
                    inf_cands.append(floor_p98)

                if inf_cands:
                    inferred_pos = max(inf_cands)
                    if min_cam_bound is not None and traj_in_bbox:
                        inferred_pos = max(inferred_pos, min_cam_bound)
                    if cap_k is not None:
                        inferred_pos = min(inferred_pos, cap_k)
                    zmean = float(np.mean(pcd_points[:, 2])) if len(pcd_points) else 0.0
                    anchor = np.array([d[0] * inferred_pos, d[1] * inferred_pos, zmean], dtype=float)
                elif opp_anchor is not None and len(fallback_xy):
                    dist_pts = (fallback_xy - opp_anchor[:2]) @ d
                    if cap_k is not None:
                        pts_pos = fallback_xy @ d
                        valid_dist = dist_pts[pts_pos <= cap_k]
                        if len(valid_dist):
                            p_val = _find_wall_density_peak(valid_dist, bin_size=0.04)
                        else:
                            opp_pos = float(opp_anchor[:2] @ d)
                            p_val = max(0.2, cap_k - opp_pos)
                    else:
                        p_val = _find_wall_density_peak(dist_pts, bin_size=0.04)
                    anchor = opp_anchor + p_val * np.array([d[0], d[1], 0.0])
                elif len(fallback_xy):
                    proj = fallback_xy @ d
                    if cap_k is not None:
                        valid_proj = proj[proj <= cap_k]
                        p_val = (
                            _find_wall_density_peak(valid_proj, bin_size=0.04)
                            if len(valid_proj)
                            else cap_k
                        )
                    else:
                        p_val = _find_wall_density_peak(proj, bin_size=0.04)
                    p_star = fallback_xy[np.argmin(np.abs(proj - p_val))]
                    zmean = float(np.mean(pcd_points[:, 2])) if len(pcd_points) else 0.0
                    anchor = np.array([p_star[0], p_star[1], zmean], dtype=float)
                else:
                    return {
                        "vertices": {},
                        "walls": [],
                        "mirror_reflection_detected": False,
                        "clear_interior_dimensions": None,
                    }

        if cap_k is not None and anchor is not None:
            curr_pos = float(anchor[:2] @ d)
            if curr_pos > cap_k:
                anchor = anchor + (cap_k - curr_pos) * np.array([d[0], d[1], 0.0])

        anchors[k] = anchor

        n = np.array([d[0], d[1], 0.0], dtype=float)
        n = n / float(np.linalg.norm(n))
        d_off = -float(n @ anchor)
        selected.append({"n": n, "d": d_off})
    order = [0, 2, 1, 3]  # +u1, +u2, -u1, -u2
    corners = []
    for i in range(4):
        a = selected[order[i]]
        b = selected[order[(i + 1) % 4]]
        p = intersect_lines_2d(
            float(a["n"][0]), float(a["n"][1]), float(a["d"]),
            float(b["n"][0]), float(b["n"][1]), float(b["d"]),
        )
        if p is None:
            return {
                "vertices": {},
                "walls": [],
                "mirror_reflection_detected": False,
                "clear_interior_dimensions": None,
            }
        corners.append(p)
    xy = np.stack(corners, axis=0)
    if _signed_shoelace(xy) < 0.0:
        xy = xy[::-1]
    vertices = {
        f"v{i}": [float(xy[i, 0]), float(xy[i, 1])] for i in range(4)
    }
    walls_out = [
        {
            "wall_index": i,
            "joints": [f"v{i}", f"v{(i + 1) % 4}"],
            "thickness_meters": DEFAULT_WALL_THICKNESS_M,
            "height_meters": height_meters,
        }
        for i in range(4)
    ]

    if all(a is not None for a in anchors):
        L0 = abs(float(anchors[0][:2] @ u1) - float(anchors[1][:2] @ u1))
        L1 = abs(float(anchors[2][:2] @ u2) - float(anchors[3][:2] @ u2))
        short_side = min(L0, L1)
        long_side = max(L0, L1)
    elif len(corners) == 4:
        s0 = float(np.linalg.norm(corners[1] - corners[0]))
        s1 = float(np.linalg.norm(corners[2] - corners[1]))
        short_side = min(s0, s1)
        long_side = max(s0, s1)
    else:
        short_side = 0.0
        long_side = 0.0

    clear_interior_dimensions = {
        "height_m": float(round(height_meters, 6)),
        "short_side_m": float(round(short_side, 4)),
        "long_side_m": float(round(long_side, 4)),
        "height_cm": float(round(height_meters * 100.0, 1)),
        "short_side_cm": float(round(short_side * 100.0, 1)),
        "long_side_cm": float(round(long_side * 100.0, 1)),
    }
    return {
        "vertices": vertices,
        "walls": walls_out,
        "mirror_reflection_detected": mirror_reflection_detected,
        "clear_interior_dimensions": clear_interior_dimensions,
    }


from app.services.fixture_completion import (
    _host_wall_local_axes,
    is_hollow_perimeter_wall_ring,
    estimate_occlusion_aware_z2_symmetry_plane,
    detect_fixture_tank_bowl_step_1d,
    extract_interior_3d_obstacles,
    _extract_interior_3d_obstacles,
)

