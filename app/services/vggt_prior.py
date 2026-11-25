"""VGGT topology prior: Sim(3) camera-centre alignment, T2 LiDAR snap, artifact load."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

import tempfile

os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), f"numba_cache_{os.getuid()}"),
)
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
try:
    from numba import njit as _numba_njit

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

    def _numba_njit(*args, **kwargs):
        def _dec(fn):
            return fn

        return _dec

_JIT_ENABLED = _HAVE_NUMBA and os.environ.get("NUMBA_DISABLE_JIT", "0").strip() != "1"

from app.services.occupancy_layout import (
    BBOX_FILL_RATIO_THRESHOLD,
    DOORWAY_BRIDGE_M,
    MIN_L_SHAPE_FILL_RATIO,
    _clip_doorway_profile_tails,
    _filled_bbox_ratio,
    _raster_u8,
    apply_hough_yaw,
    close_orthogonal_polygon,
    estimate_manhattan_angle_bbox_sharpness,
    filled_bbox_fill_ratio,
    fit_missing_corner_l_shape,
    keep_largest_occupancy_component,
    slice_wall_band,
)

logger = logging.getLogger(__name__)

N_VGGT_MAX = 44
SIM3_RMSE_MAX_M = 0.08
SIM3_SCALE_MIN = 0.2
SIM3_SCALE_MAX = 5.0
SIM3_MIN_CAMERAS = 3
SIM3_MIN_RMS_RADIUS_M = 0.15
SIM3_SVD_COLLINEAR_RATIO = 0.05
T2_WINDOW_M = 0.35
T2_BIN_M = 0.05
T2_PEAK_MIN_COUNT = 30
T2_CLIP_MARGIN_M = 0.08
VGGT_MIN_POLYGON_AREA_M2 = 0.50
YAW_BINS = 8
VGGT_SKIP_REASONS = (
    "missing_artifacts",
    "invalid_npz",
    "missing_poses",
    "too_few_correspondences",
    "degenerate_sim3",
    "sim3_rmse",
    "sim3_scale",
    "degenerate_polygon",
    "unsupported_shape",
    "exception",
)


@dataclass
class Sim3Result:
    ok: bool
    s: float | None
    R: np.ndarray | None
    t: np.ndarray | None
    rmse: float | None
    n: int
    reason: str | None = None


@dataclass
class WallHint:
    n: np.ndarray
    pos_hint: float
    p0: np.ndarray
    p1: np.ndarray


@dataclass
class T2Wall:
    n: np.ndarray
    pos_hint: float
    pos_metric: float
    source: str


@dataclass
class T2Result:
    walls: list[T2Wall]
    clipped_xy: np.ndarray
    n_fallback_hints: int
    all_walls_hint: bool


@dataclass
class WallAxesResult:
    hints: list[WallHint] | None
    skip_reason: str | None = None
    leveled_height_m: float | None = None
    deskewed_structural_pts: np.ndarray | None = None
    l_source_mode: str | None = None


@dataclass
class VggtPrior:
    vggt_filenames: list[str]
    t_vio: np.ndarray
    C_vggt: np.ndarray
    points: np.ndarray
    confidence: np.ndarray | None = None
    frame: str = "vggt_prediction"
    R0: np.ndarray | None = None
    colors: np.ndarray | None = None
    clean_ply_path: str | None = None
    imu_leveled_h_vggt: float | None = None
    imu_leveled_w_vggt: float | None = None
    frame_indices: np.ndarray | None = None


@dataclass
class VggtPriorResult:
    prior: VggtPrior | None
    skip_reason: str | None = None


def apply_sim3(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    return (float(s) * (pts @ np.asarray(R, dtype=float).T)) + np.asarray(t, dtype=float).reshape(3)


def occupancy_frame_from_vio(
    points_vio: np.ndarray, r_align: np.ndarray, level_frame: dict
) -> np.ndarray:
    pts = np.asarray(points_vio, dtype=float).reshape(-1, 3)
    r_align = np.asarray(r_align, dtype=float).reshape(3, 3)
    r_floor = np.asarray(level_frame.get("rotation_3x3", np.eye(3)), dtype=float).reshape(3, 3)
    t_floor = np.asarray(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    work = pts @ r_align.T
    return (work @ r_floor.T) + t_floor


def _empty_sim3(n: int, reason: str) -> Sim3Result:
    return Sim3Result(ok=False, s=None, R=None, t=None, rmse=None, n=int(n), reason=reason)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray] | None:
    n = len(src)
    if n < 3:
        return None
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    var_src = float(np.sum(src_c ** 2) / float(n))
    if var_src < 1e-18:
        return None
    cov = (dst_c.T @ src_c) / float(n)
    U, sing, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if float(np.linalg.det(U) * np.linalg.det(Vt)) < 0.0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(sing) @ D) / var_src)
    t = mu_dst - s * (R @ mu_src)
    return s, R, t


def _robust_sim3_umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
    statuses: np.ndarray | None = None,
    *,
    max_iters: int = 8,
    huber_delta: float = 0.08,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Weighted Sim(3) Umeyama solver with IRLS Huber reweighting and mirror/specular outlier rejection."""
    try:
        from app.services.calibration import _robust_sim3_umeyama as _calib_robust_sim3

        res = _calib_robust_sim3(
            src,
            dst,
            weights=weights,
            statuses=statuses,
            max_iters=max_iters,
            huber_delta=huber_delta,
            scale_bounds=(SIM3_SCALE_MIN, SIM3_SCALE_MAX),
        )
        if res is not None:
            s_r, R_r, t_r, _ = res
            return float(s_r), R_r, t_r
    except Exception:
        pass
    return _umeyama_sim3(src, dst)


def estimate_sim3_camera_centers(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    statuses: np.ndarray | None = None,
) -> Sim3Result:
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 3 or dst.shape[1] != 3:
        return _empty_sim3(0, "too_few_correspondences")
    n = min(src.shape[0], dst.shape[0])
    src = src[:n]
    dst = dst[:n]
    if n < SIM3_MIN_CAMERAS:
        return _empty_sim3(n, "too_few_correspondences")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return _empty_sim3(n, "degenerate_sim3")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    rms_dst = float(np.sqrt(np.mean(np.sum(dst_c ** 2, axis=1))))
    _, S_pts, _ = np.linalg.svd(src_c, full_matrices=False)
    if S_pts.size < 2 or S_pts[0] < 1e-12 or (S_pts[1] / S_pts[0]) < SIM3_SVD_COLLINEAR_RATIO:
        return _empty_sim3(n, "degenerate_sim3")

    min_rms = 0.08 if (n >= 20 and S_pts.size >= 2 and (S_pts[1] / S_pts[0]) >= 0.25) else SIM3_MIN_RMS_RADIUS_M
    if rms_dst < min_rms:
        return _empty_sim3(n, "degenerate_sim3")

    if weights is not None or statuses is not None:
        fit_full = _robust_sim3_umeyama(src, dst, weights=weights, statuses=statuses)
    else:
        fit_full = _umeyama_sim3(src, dst)
    if fit_full is None:
        return _empty_sim3(n, "degenerate_sim3")
    s, R, t = fit_full
    aligned = apply_sim3(src, s, R, t)
    rmse = float(np.sqrt(np.mean(np.sum((dst - aligned) ** 2, axis=1))))
    n_eff = n
    if weights is None and statuses is None and rmse > SIM3_RMSE_MAX_M:
        fit_rob = _robust_sim3_umeyama(src, dst)
        if fit_rob is not None:
            s_r, R_r, t_r = fit_rob
            dists_r = np.linalg.norm(dst - apply_sim3(src, s_r, R_r, t_r), axis=1)
            med_d = float(np.median(dists_r))
            inl_mask = dists_r <= max(SIM3_RMSE_MAX_M, 2.5 * med_d)
            n_inl_rob = int(np.count_nonzero(inl_mask))
            if n_inl_rob >= max(SIM3_MIN_CAMERAS, int(np.ceil(0.75 * n))):
                rmse_inl = float(np.sqrt(np.mean(dists_r[inl_mask] ** 2)))
                if rmse_inl < rmse:
                    s, R, t, rmse, n_eff = s_r, R_r, t_r, rmse_inl, n_inl_rob
    if rms_dst < SIM3_MIN_RMS_RADIUS_M and rmse > 0.025:
        return _empty_sim3(n, "degenerate_sim3")

    if np.isfinite(s) and SIM3_SCALE_MIN <= s <= SIM3_SCALE_MAX and np.isfinite(rmse) and rmse <= SIM3_RMSE_MAX_M:
        return Sim3Result(ok=True, s=s, R=R, t=t, rmse=rmse, n=n_eff, reason=None)

    # RANSAC Umeyama: if full set exceeds RMSE_MAX (e.g. drifting outlier cameras),
    # find consensus inlier set (keeping 70-85% cameras) and refit.
    if n >= 6:
        rng = np.random.default_rng(42)
        n_iters = 300
        k = 4
        min_inliers = max(SIM3_MIN_CAMERAS, int(np.ceil(0.70 * n)))
        inlier_thresh = SIM3_RMSE_MAX_M
        best_inliers = None
        best_score = (-1, float("inf"))

        for _ in range(n_iters):
            samp = rng.choice(n, size=k, replace=False)
            s_mu = src[samp].mean(axis=0)
            _, svals, _ = np.linalg.svd(src[samp] - s_mu)
            if svals.size < 2 or svals[0] < 1e-6 or (svals[1] / svals[0]) < SIM3_SVD_COLLINEAR_RATIO:
                continue
            fit_samp = _umeyama_sim3(src[samp], dst[samp])
            if fit_samp is None:
                continue
            s_c, R_c, t_c = fit_samp
            if not (SIM3_SCALE_MIN <= s_c <= SIM3_SCALE_MAX):
                continue
            dists = np.linalg.norm(dst - apply_sim3(src, s_c, R_c, t_c), axis=1)
            inl = np.flatnonzero(dists <= inlier_thresh)
            n_inl = len(inl)
            if n_inl >= min_inliers:
                sse = float(np.sum(dists[inl] ** 2))
                if (n_inl > best_score[0]) or (n_inl == best_score[0] and sse < best_score[1]):
                    best_score = (n_inl, sse)
                    best_inliers = inl

        if best_inliers is not None and len(best_inliers) >= min_inliers:
            curr_inliers = best_inliers.copy()
            fit_refit = _umeyama_sim3(src[curr_inliers], dst[curr_inliers])
            if fit_refit is not None:
                s_ref, R_ref, t_ref = fit_refit
                dists_ref = np.linalg.norm(dst[curr_inliers] - apply_sim3(src[curr_inliers], s_ref, R_ref, t_ref), axis=1)
                rmse_ref = float(np.sqrt(np.mean(dists_ref ** 2)))
                while rmse_ref > SIM3_RMSE_MAX_M and len(curr_inliers) > int(np.ceil(0.75 * n)):
                    worst = int(np.argmax(dists_ref))
                    curr_inliers = np.delete(curr_inliers, worst)
                    fit_refit = _umeyama_sim3(src[curr_inliers], dst[curr_inliers])
                    if fit_refit is None:
                        break
                    s_ref, R_ref, t_ref = fit_refit
                    dists_ref = np.linalg.norm(dst[curr_inliers] - apply_sim3(src[curr_inliers], s_ref, R_ref, t_ref), axis=1)
                    rmse_ref = float(np.sqrt(np.mean(dists_ref ** 2)))

                if SIM3_SCALE_MIN <= s_ref <= SIM3_SCALE_MAX and rmse_ref <= SIM3_RMSE_MAX_M:
                    return Sim3Result(ok=True, s=s_ref, R=R_ref, t=t_ref, rmse=rmse_ref, n=len(curr_inliers), reason=None)

    if not np.isfinite(s) or s < SIM3_SCALE_MIN or s > SIM3_SCALE_MAX:
        return Sim3Result(ok=False, s=s, R=R, t=t, rmse=rmse, n=n, reason="sim3_scale")
    if not np.isfinite(rmse) or rmse > SIM3_RMSE_MAX_M:
        return Sim3Result(ok=False, s=s, R=R, t=t, rmse=rmse, n=n, reason="sim3_rmse")
    return Sim3Result(ok=True, s=s, R=R, t=t, rmse=rmse, n=n, reason=None)


class RobustVggtPointcloudRegistrar:
    """Robust Multimodal Alignment: Aligns VGGT point cloud to metric LiDAR point cloud."""

    def __init__(self, max_inlier_dist_m: float = 0.15):
        self.max_inlier_dist = max_inlier_dist_m

    def extract_floor_ceiling_height(self, z_pts: np.ndarray, default_h: float | None = None) -> float:
        """Estimates vertical clearance from density peaks rather than naive percentiles."""
        from app.services.plane_segmentation import DEFAULT_HEIGHT_M, estimate_ceiling_height
        fallback_h = float(DEFAULT_HEIGHT_M) if default_h is None else float(default_h)
        if len(z_pts) < 100 or float(np.ptp(z_pts) if len(z_pts) else 0) <= 1e-6:
            return fallback_h
        h = float(estimate_ceiling_height(z_pts, default_h=fallback_h))
        return h if (np.isfinite(h) and h > 0.0) else fallback_h

    def register(
        self,
        vggt_points: np.ndarray,
        lidar_points: np.ndarray,
        initial_R: np.ndarray | None = None,
        initial_s: float | None = None,
        height_m: float | None = None,
        camera_centers: np.ndarray | None = None,
        gravity: np.ndarray | None = None,
        vggt_R0: np.ndarray | None = None,
        vggt_camera_centers: np.ndarray | None = None,
    ) -> tuple[bool, float, np.ndarray, np.ndarray, float]:
        """Aligns VGGT to metric LiDAR using vertical height scale, gravity locking, and 3-DoF planar search."""
        import open3d as o3d

        pts_v = np.asarray(vggt_points, dtype=float)
        pts_l = np.asarray(lidar_points, dtype=float)
        if len(pts_v) < 50 or len(pts_l) < 50:
            return False, 1.0, np.eye(3), np.zeros(3), float("inf")

        R_init = np.asarray(initial_R, dtype=float) if initial_R is not None else np.eye(3)

        pts_rot = pts_v @ R_init.T

        cam_degenerate = False
        if camera_centers is not None:
            c_arr = np.asarray(camera_centers, dtype=float)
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

        h_vggt = float(np.percentile(pts_rot[:, 2], 99.5) - np.percentile(pts_rot[:, 2], 0.5))
        if h_vggt < 0.05:
            h_vggt = float(np.ptp(pts_rot[:, 2]))
        if h_vggt < 0.05:
            return False, 1.0, np.eye(3), np.zeros(3), float("inf")

        if initial_s is not None and SIM3_SCALE_MIN <= initial_s <= SIM3_SCALE_MAX and not cam_degenerate:
            s = float(initial_s)
        else:
            h_lidar = float(height_m) if height_m and height_m > 0 else self.extract_floor_ceiling_height(pts_l[:, 2])
            s = float(np.clip(h_lidar / max(h_vggt, 0.05), SIM3_SCALE_MIN, SIM3_SCALE_MAX))
        scaled_v = pts_rot * s

        pcd_lidar_ds = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_l)).voxel_down_sample(0.05)
        pcd_vggt_ds = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scaled_v)).voxel_down_sample(0.05)
        if len(pcd_lidar_ds.points) < 20 or len(pcd_vggt_ds.points) < 20:
            return False, s, R_init, np.zeros(3), float("inf")

        kdtree = o3d.geometry.KDTreeFlann(pcd_lidar_ds)
        sub_pts_v = np.asarray(pcd_vggt_ds.points)
        if len(sub_pts_v) > 0:
            sub_pts_v = sub_pts_v[np.lexsort((sub_pts_v[:, 2], sub_pts_v[:, 1], sub_pts_v[:, 0]))]
        subsample = max(1, len(sub_pts_v) // 500)
        eval_pts = sub_pts_v[::subsample]
        n_eval = len(eval_pts)

        c_loss = self.max_inlier_dist
        c2_half = 0.5 * (c_loss ** 2)

        best_score = float("inf")
        best_inliers = 0
        best_R_yaw = np.eye(3)
        best_yaw_deg = 0.0
        best_t = np.zeros(3)
        best_rmse = float("inf")

        has_cam = (
            camera_centers is not None
            and vggt_camera_centers is not None
            and len(camera_centers) >= 3
            and len(vggt_camera_centers) >= 3
            and not cam_degenerate
        )
        if has_cam:
            c_vio = np.asarray(camera_centers, dtype=float)
            c_vggt = np.asarray(vggt_camera_centers, dtype=float)
            c_rot_base = (c_vggt @ R_init.T) * s
            t_cam_ref = np.median(c_vio, axis=0)

        lidar_median = np.median(np.asarray(pcd_lidar_ds.points), axis=0)
        yaw_range = (
            np.linspace(-6.0, 6.0, 13)
            if initial_R is not None
            else np.linspace(0.0, 360.0, 72, endpoint=False)
        )
        for yaw_deg in yaw_range:
            rad = np.radians(yaw_deg)
            c, sn = np.cos(rad), np.sin(rad)
            R_yaw = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            rotated_eval = eval_pts @ R_yaw.T
            cand_t = [lidar_median - np.median(rotated_eval, axis=0)]
            if has_cam:
                c_rot = c_rot_base @ R_yaw.T
                cand_t.append(t_cam_ref - np.median(c_rot, axis=0))

            for t in cand_t:
                transformed = rotated_eval + t

                inliers = 0
                sq_err = 0.0
                total_cauchy_loss = 0.0
                for pt in transformed:
                    [_, _, dist2] = kdtree.search_knn_vector_3d(pt, 1)
                    d = float(np.sqrt(dist2[0]))
                    total_cauchy_loss += c2_half * np.log1p((d / c_loss) ** 2)
                    if d <= self.max_inlier_dist:
                        inliers += 1
                        sq_err += d * d

                if total_cauchy_loss < best_score:
                    best_score = total_cauchy_loss
                    best_inliers = inliers
                    best_rmse = float(np.sqrt(sq_err / max(inliers, 1)))
                    best_R_yaw = R_yaw
                    best_yaw_deg = float(yaw_deg)
                    best_t = t

        # Joint 4-DoF (yaw_deg, tx, ty, tz) refinement using Nelder-Mead on Cauchy loss
        from scipy.optimize import minimize

        init_t = best_t.copy()
        base_yaw_deg = float(best_yaw_deg)

        def _cauchy_loss_4dof(params: np.ndarray) -> float:
            dyaw_deg = float(params[0])
            if abs(dyaw_deg) > 2.5:
                return float("inf")
            rad_c = np.radians(base_yaw_deg + dyaw_deg)
            cc, sc = float(np.cos(rad_c)), float(np.sin(rad_c))
            R_y = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            pts_trans = (eval_pts @ R_y.T) + params[1:4]
            loss = 0.0
            for pt in pts_trans:
                [_, _, dist2] = kdtree.search_knn_vector_3d(pt, 1)
                loss += float(c2_half * np.log1p((dist2[0] / (c_loss ** 2))))
            return loss

        init_params = np.array([0.0, best_t[0], best_t[1], best_t[2]], dtype=float)
        opt_res = minimize(
            _cauchy_loss_4dof,
            init_params,
            method="Nelder-Mead",
            options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-3},
        )
        if opt_res.success or opt_res.fun < best_score:
            cand_dyaw = float(opt_res.x[0])
            cand_t_opt = opt_res.x[1:4]
            if abs(cand_dyaw) <= 2.5 and (not has_cam or np.linalg.norm(cand_t_opt - init_t) <= 0.25):
                rad_opt = np.radians(base_yaw_deg + cand_dyaw)
                c_o, s_o = float(np.cos(rad_opt)), float(np.sin(rad_opt))
                best_R_yaw = np.array([[c_o, -s_o, 0.0], [s_o, c_o, 0.0], [0.0, 0.0, 1.0]], dtype=float)
                best_t = cand_t_opt

        rotated_eval = eval_pts @ best_R_yaw.T
        transformed = rotated_eval + best_t
        inliers = 0
        sq_err = 0.0
        for pt in transformed:
            [_, _, dist2] = kdtree.search_knn_vector_3d(pt, 1)
            d = float(np.sqrt(dist2[0]))
            if d <= self.max_inlier_dist:
                inliers += 1
                sq_err += d * d
        best_inliers = inliers
        best_rmse = float(np.sqrt(sq_err / max(inliers, 1)))

        min_inliers = min(15, max(5, int(n_eval * 0.02)))
        try:
            pcd_lidar_ds.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))
            init_trans = np.eye(4)
            init_trans[:3, :3] = best_R_yaw
            init_trans[:3, 3] = best_t
            loss = o3d.pipelines.registration.HuberLoss(self.max_inlier_dist)
            est = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
            criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=30, relative_fitness=1e-6, relative_rmse=1e-6
            )
            icp_res = o3d.pipelines.registration.registration_icp(
                pcd_vggt_ds, pcd_lidar_ds, self.max_inlier_dist * 1.5, init_trans, est, criteria
            )
            if icp_res.inlier_rmse <= self.max_inlier_dist and len(icp_res.correspondence_set) >= min_inliers:
                best_R_yaw = icp_res.transformation[:3, :3]
                best_t = icp_res.transformation[:3, 3]
                best_rmse = float(icp_res.inlier_rmse)
                best_inliers = len(icp_res.correspondence_set)
        except Exception:
            pass

        ok = (best_inliers >= min_inliers) and (best_rmse <= self.max_inlier_dist)
        R_total = best_R_yaw @ R_init
        return ok, s, R_total, best_t, best_rmse


def _signed_area(xy: np.ndarray) -> float:
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_mask_for_t2_walls(xy: np.ndarray, walls: list[T2Wall]) -> np.ndarray:
    mask = np.ones(len(xy), dtype=bool)
    if len(xy) == 0 or not walls:
        return mask
    if len(walls) == 6:
        max_by_dir: dict[tuple[float, float], float] = {}
        for w in walls:
            k = tuple(np.round(w.n, 2))
            if k not in max_by_dir or float(w.pos_metric) > max_by_dir[k]:
                max_by_dir[k] = float(w.pos_metric)
        inner_walls = []
        for w in walls:
            k = tuple(np.round(w.n, 2))
            if float(w.pos_metric) < max_by_dir[k] - 0.05:
                inner_walls.append(w)
            else:
                mask &= (xy @ w.n) <= (w.pos_metric + T2_CLIP_MARGIN_M)
        if len(inner_walls) == 2:
            w0, w1 = inner_walls
            in_notch = ((xy @ w0.n) > (w0.pos_metric + T2_CLIP_MARGIN_M)) & (
                (xy @ w1.n) > (w1.pos_metric + T2_CLIP_MARGIN_M)
            )
            mask &= ~in_notch
        return mask
    for w in walls:
        mask &= (xy @ w.n) <= (w.pos_metric + T2_CLIP_MARGIN_M)
    return mask


@_numba_njit(cache=True)
def _nb_median_1d(vals: np.ndarray) -> float:
    return float(np.median(vals))


@_numba_njit(cache=True)
def _nb_pct_span_1d(vals: np.ndarray, q_lo: float, q_hi: float) -> float:
    return float(np.percentile(vals, q_hi) - np.percentile(vals, q_lo))


@_numba_njit(cache=True)
def _nb_irls_huber_1d(vals: np.ndarray, init_val: float, delta: float, n_iter: int) -> float:
    n = vals.shape[0]
    if n == 0:
        return init_val
    loc = float(np.median(vals))
    for _ in range(n_iter):
        w_sum = 0.0
        w_val_sum = 0.0
        for i in range(n):
            v = vals[i]
            abs_r = abs(v - loc)
            if abs_r <= delta:
                w = 1.0
            else:
                denom = abs_r if abs_r > 1e-9 else 1e-9
                w = delta / denom
            w_sum += w
            w_val_sum += w * v
        if w_sum <= 1e-9:
            break
        loc = w_val_sum / w_sum
    return loc


@_numba_njit(cache=True)
def _nb_irls_huber_window_1d(
    vals: np.ndarray,
    center: float,
    half_width: float,
    init_val: float,
    delta: float,
    n_iter: int,
) -> float:
    n = vals.shape[0]
    cnt = 0
    for i in range(n):
        if abs(vals[i] - center) <= half_width:
            cnt += 1
    if cnt == 0:
        return init_val
    sub = np.empty(cnt, dtype=np.float64)
    j = 0
    for i in range(n):
        v = vals[i]
        if abs(v - center) <= half_width:
            sub[j] = v
            j += 1
    return _nb_irls_huber_1d(sub, init_val, delta, n_iter)


@_numba_njit(cache=True)
def _nb_kde_support_from_hist(
    grid: np.ndarray,
    sub_ctrs: np.ndarray,
    sub_cnts: np.ndarray,
    lo: float,
    hi: float,
    flat_r: float,
    sigma_r: float,
) -> np.ndarray:
    n_grid = grid.shape[0]
    support = np.zeros(n_grid, dtype=np.float64)
    if n_grid <= 1 or hi <= lo:
        return support
    inv_step = (n_grid - 1) / (hi - lo)
    r_cut = flat_r + 9.5 * sigma_r
    inv_sig = 1.0 / sigma_r
    for k in range(sub_ctrs.shape[0]):
        c = sub_ctrs[k]
        w = float(sub_cnts[k])
        i0 = int(math.floor((c - r_cut - lo) * inv_step))
        if i0 < 0:
            i0 = 0
        i1 = int(math.ceil((c + r_cut - lo) * inv_step))
        if i1 >= n_grid:
            i1 = n_grid - 1
        for i in range(i0, i1 + 1):
            d = abs(grid[i] - c)
            if d <= flat_r:
                support[i] += w
            else:
                z = (d - flat_r) * inv_sig
                support[i] += w * math.exp(-0.5 * z * z)
    return support


def _fast_median(vals: np.ndarray) -> float:
    if _JIT_ENABLED and len(vals) > 0:
        return float(_nb_median_1d(np.ascontiguousarray(vals, dtype=np.float64)))
    return float(np.median(vals))


def _fast_pct_span(vals: np.ndarray, q_lo: float, q_hi: float) -> float:
    if _JIT_ENABLED and len(vals) > 0:
        return float(_nb_pct_span_1d(np.ascontiguousarray(vals, dtype=np.float64), float(q_lo), float(q_hi)))
    p_lo, p_hi = np.percentile(vals, [q_lo, q_hi])
    return float(p_hi - p_lo)


def _irls_huber_1d(vals: np.ndarray, init_val: float, delta: float = 0.012, n_iter: int = 5) -> float:
    """Compute continuous 1D location estimate via Iteratively Reweighted Least Squares (Huber M-estimator)."""
    if len(vals) == 0:
        return float(init_val)
    if _JIT_ENABLED:
        return float(
            _nb_irls_huber_1d(
                np.ascontiguousarray(vals, dtype=np.float64),
                float(init_val),
                float(delta),
                int(n_iter),
            )
        )
    loc = float(np.median(vals))
    for _ in range(n_iter):
        abs_r = np.abs(vals - loc)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            break
        loc = float(np.sum(w * vals) / w_sum)
    return loc


def _continuous_kde_modes_1d(
    in_win: np.ndarray,
    lo: float,
    hi: float,
    search_hint: float,
    window_m: float = T2_BIN_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate continuous 1D kernel density support in [lo, hi] and extract mode centres and support."""
    if len(in_win) == 0 or hi <= lo:
        empty = np.zeros(0, dtype=float)
        return empty, empty, empty, empty
    s_w = max(float(window_m) / float(T2_BIN_M), 1e-3)
    step_g = max(1e-5, 0.0025 * s_w)
    n_grid = max(81, int(round((hi - lo) / step_g)) + 1)
    grid = np.linspace(lo, hi, n_grid)
    sub_edges = np.linspace(lo, hi, n_grid + 1)
    sub_cnts, _ = np.histogram(in_win, bins=sub_edges)
    nz = sub_cnts > 0
    if not np.any(nz):
        empty = np.zeros(0, dtype=float)
        return empty, empty, grid, np.zeros(n_grid, dtype=float)
    sub_ctrs = (0.5 * (sub_edges[:-1] + sub_edges[1:]))[nz]
    flat_r = 0.35 * window_m
    sigma_r = max(0.20 * window_m, 1e-5)
    if _JIT_ENABLED:
        support = _nb_kde_support_from_hist(
            grid,
            np.ascontiguousarray(sub_ctrs, dtype=np.float64),
            np.ascontiguousarray(sub_cnts[nz], dtype=np.float64),
            float(lo),
            float(hi),
            float(flat_r),
            float(sigma_r),
        )
    else:
        diff = np.abs(grid[:, None] - sub_ctrs[None, :])
        kern = np.exp(-0.5 * (np.maximum(0.0, diff - flat_r) / sigma_r) ** 2)
        support = kern @ sub_cnts[nz].astype(float)

    min_peak_support = min(float(T2_PEAK_MIN_COUNT), max(5.0, 0.08 * float(len(in_win))))
    left_ok = np.empty(n_grid, dtype=bool)
    left_ok[0] = True
    left_ok[1:] = support[1:] >= support[:-1]
    right_ok = np.empty(n_grid, dtype=bool)
    right_ok[-1] = True
    right_ok[:-1] = support[:-1] >= support[1:]
    strict = np.zeros(n_grid, dtype=bool)
    strict[1:] |= support[1:] > support[:-1]
    strict[:-1] |= support[:-1] > support[1:]
    local_max_idx = np.where(left_ok & right_ok & strict & (support >= min_peak_support))[0].tolist()
    if not local_max_idx and float(np.max(support)) >= min_peak_support:
        local_max_idx.append(int(np.argmax(support)))

    hint_sep_m = 0.035 * s_w
    merge_sep_m = 0.030 * s_w
    huber_delta_m = 0.012 * s_w

    # Only include the grid point closest to search_hint if no stronger true mode exists in the window
    hint_i = int(np.argmin(np.abs(grid - search_hint)))
    if support[hint_i] >= min_peak_support:
        if all(abs(grid[hint_i] - grid[m_i]) > hint_sep_m for m_i in local_max_idx) and all(
            float(support[m_i]) <= 1.02 * float(support[hint_i]) for m_i in local_max_idx
        ):
            local_max_idx.append(hint_i)

    # Merge modes closer than merge_sep_m (keep the higher-support mode)
    local_max_idx.sort(key=lambda idx: float(support[idx]), reverse=True)
    kept_idx: list[int] = []
    for idx in local_max_idx:
        if all(abs(grid[idx] - grid[k]) > merge_sep_m for k in kept_idx):
            kept_idx.append(idx)
    kept_idx.sort()

    if _JIT_ENABLED:
        in_win_c = np.ascontiguousarray(in_win, dtype=np.float64)
        centres = np.array(
            [
                _nb_irls_huber_window_1d(
                    in_win_c, float(grid[idx]), float(merge_sep_m), float(grid[idx]), float(huber_delta_m), 5
                )
                for idx in kept_idx
            ],
            dtype=float,
        )
    else:
        centres = np.array(
            [
                _irls_huber_1d(in_win[np.abs(in_win - grid[idx]) <= merge_sep_m], float(grid[idx]), delta=huber_delta_m)
                for idx in kept_idx
            ],
            dtype=float,
        )
    cand_counts = np.array([float(support[idx]) for idx in kept_idx], dtype=float)
    return centres, cand_counts, grid, support


_ELEV_GRID_CACHE: dict[tuple, list[dict]] = {}
_ELEV_GRID_CACHE_LOCK = threading.Lock()


def extract_elevation_grid_planar_modes(
    proj: np.ndarray,
    t_wall: np.ndarray,
    z_wall: np.ndarray,
    lo: float,
    hi: float,
    *,
    t_bounds: tuple[float, float] | None = None,
    n_t_cols: int = 8,
    max_patch_mad_m: float = 0.010,
    coplanar_tol_m: float = 0.010,
    min_coplanar_cols: int = 3,
    min_plumb_cols: int = 2,
    scale: float = 1.0,
    dtof_s5_proj: np.ndarray | None = None,
    dtof_s5_t: np.ndarray | None = None,
    dtof_s5_z: np.ndarray | None = None,
    max_slope: float = 0.0524,
) -> list[dict[str, float | int | str | np.ndarray]]:
    """Extract genuine planar wall modes from a 2D (t, z) elevation grid of surface patches.

    Decomposes the orthogonal-wall-bounded interior wall surface into (t_i, z_j) cells across
    the full [15%, 96%] wall elevation, fits each cell's local planar mode via 1D Huber IRLS,
    integrates direct status=5 dToF 3D references for exposed corners and upper wall bands,
    retains only flat and vertically plumb patches, and extracts multi-column coplanar modes
    allowing small lateral slope p(t) = c0 + k * (t - t_mid) (|k| <= tan(3 deg) ~ 0.0524) to
    compensate for accumulated VIO yaw drift between opposing walls.
    """
    if len(proj) != len(t_wall) or len(proj) != len(z_wall) or hi <= lo:
        return []
    cache_key = None
    if len(proj) >= 500:
        try:
            def _arr_digest(a: np.ndarray | None) -> bytes:
                if a is None or len(a) == 0:
                    return b""
                return hashlib.blake2b(np.ascontiguousarray(a, dtype=np.float64).view(np.uint8), digest_size=16).digest()

            cache_key = (
                len(proj),
                _arr_digest(proj),
                _arr_digest(t_wall),
                _arr_digest(z_wall),
                round(float(lo), 6),
                round(float(hi), 6),
                (round(float(t_bounds[0]), 6), round(float(t_bounds[1]), 6)) if t_bounds is not None else None,
                int(n_t_cols),
                round(float(max_patch_mad_m), 6),
                round(float(coplanar_tol_m), 6),
                int(min_coplanar_cols),
                int(min_plumb_cols),
                round(float(scale), 6),
                _arr_digest(dtof_s5_proj),
                _arr_digest(dtof_s5_t),
                _arr_digest(dtof_s5_z),
                round(float(max_slope), 6),
            )
            with _ELEV_GRID_CACHE_LOCK:
                cached_modes = _ELEV_GRID_CACHE.get(cache_key)
                if cached_modes is not None:
                    return [
                        {**item, "cols": list(item["cols"]), "inliers": item["inliers"].copy()}
                        for item in cached_modes
                    ]
        except Exception:
            cache_key = None
    s = max(float(scale), 1e-3)
    tol_mad = float(max_patch_mad_m) * s
    tol_cop = float(coplanar_tol_m) * s
    m_win = (proj >= lo) & (proj <= hi)
    if int(np.count_nonzero(m_win)) < 80:
        return []
    p_w = proj[m_win]
    t_w = t_wall[m_win]
    z_w = z_wall[m_win]
    if len(p_w) > 20000:
        step_w = max(1, len(p_w) // 20000)
        p_w = p_w[::step_w]
        t_w = t_w[::step_w]
        z_w = z_w[::step_w]

    has_s5 = (
        dtof_s5_proj is not None
        and dtof_s5_t is not None
        and dtof_s5_z is not None
        and len(dtof_s5_proj) == len(dtof_s5_t)
        and len(dtof_s5_proj) == len(dtof_s5_z)
        and len(dtof_s5_proj) > 0
    )
    if has_s5:
        m_s5_w = (dtof_s5_proj >= lo) & (dtof_s5_proj <= hi)
        p_s5 = np.asarray(dtof_s5_proj[m_s5_w], dtype=float)
        t_s5 = np.asarray(dtof_s5_t[m_s5_w], dtype=float)
        z_s5 = np.asarray(dtof_s5_z[m_s5_w], dtype=float)
        has_s5 = len(p_s5) >= 12
    else:
        p_s5 = np.zeros(0, dtype=float)
        t_s5 = np.zeros(0, dtype=float)
        z_s5 = np.zeros(0, dtype=float)

    margin_t = 0.035 * s
    if t_bounds is not None and float(t_bounds[1]) - float(t_bounds[0]) > 0.25 * s + 2.0 * margin_t:
        t_lo = float(t_bounds[0]) + margin_t
        t_hi = float(t_bounds[1]) - margin_t
    else:
        t_p02, t_p98 = [float(v) for v in np.percentile(t_w, [2.0, 98.0])]
        t_lo = t_p02 + margin_t
        t_hi = t_p98 - margin_t
    z01, z99 = [float(v) for v in np.percentile(z_wall, [1.0, 99.0])]
    if has_s5 and len(z_s5) >= 20:
        z99 = max(z99, float(np.percentile(z_s5, 98.5)))
    z_sp = z99 - z01
    if (t_hi - t_lo) < 0.25 * s or z_sp < 0.20 * s:
        return []

    t_mid = 0.5 * (t_lo + t_hi)
    t_edges = np.linspace(t_lo, t_hi, n_t_cols + 1)
    t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
    z_edges = [z01 + f * z_sp for f in (0.15, 0.42, 0.68, 0.96)]
    z_crown_lo = z01 + 0.78 * z_sp
    by_z: dict[int, list[tuple[float, int, int, float]]] = {0: [], 1: [], 2: []}
    s5_by_z: dict[int, list[tuple[float, int, int, float]]] = {0: [], 1: [], 2: []}

    def _extract_s5_cell_modes(pc_s5: np.ndarray, zc_s5: np.ndarray) -> list[tuple[float, int, float]]:
        if len(pc_s5) < 4:
            return []
        p50_s5 = _fast_median(pc_s5)
        p75_s5 = float(np.percentile(pc_s5, 75.0))
        if len(pc_s5) >= 10:
            c_s5, _, _, _ = _continuous_kde_modes_1d(
                pc_s5, lo, hi, p50_s5, window_m=0.015 * s
            )
            seeds_s5 = [p75_s5, p50_s5] + list(c_s5)
        else:
            seeds_s5 = [p75_s5, p50_s5]
        raw_s5: list[tuple[float, int, float]] = []
        for cm_s5 in seeds_s5:
            inl_s5 = pc_s5[np.abs(pc_s5 - cm_s5) <= 0.016 * s]
            if len(inl_s5) < 4:
                continue
            loc_s5 = _irls_huber_1d(inl_s5, float(cm_s5), delta=0.010 * s)
            if any(abs(loc_s5 - prev[0]) <= 0.012 * s for prev in raw_s5):
                continue
            m_p_s5 = np.abs(pc_s5 - loc_s5) <= 0.020 * s
            p_p_s5 = pc_s5[m_p_s5]
            z_p_s5 = zc_s5[m_p_s5]
            mad_s5 = _fast_median(np.abs(p_p_s5 - loc_s5))
            if mad_s5 > max(tol_mad, 0.014 * s):
                continue
            if (
                len(p_p_s5) >= 8
                and _fast_pct_span(z_p_s5, 15.0, 85.0) >= 0.08 * min(s, z_sp)
            ):
                z_med_s5 = _fast_median(z_p_s5)
                m_top_s5 = z_p_s5 >= z_med_s5
                m_bot_s5 = z_p_s5 < z_med_s5
                if np.any(m_top_s5) and np.any(m_bot_s5):
                    if abs(_fast_median(p_p_s5[m_top_s5]) - _fast_median(p_p_s5[m_bot_s5])) > 0.016 * s:
                        continue
            raw_s5.append((float(loc_s5), int(len(inl_s5)), float(mad_s5)))
        # Within a single (t, z) cell, if a deeper physical status=5 wall mode has strong
        # support, it ray-carves shallower grazing hits in the same cell.
        found_s5: list[tuple[float, int, float]] = []
        min_deep_inl = max(4, int(0.20 * len(pc_s5)))
        for loc_s5, n_inl_s5, mad_s5 in raw_s5:
            carved_by_deeper = any(
                0.012 * s <= (other_loc - loc_s5) <= 0.060 * s and other_inl >= min_deep_inl
                for other_loc, other_inl, _ in raw_s5
            )
            if not carved_by_deeper:
                found_s5.append((loc_s5, n_inl_s5, mad_s5))
        return found_s5

    bridged_s5_cols_z2: set[int] = set()
    p_w = np.ascontiguousarray(p_w, dtype=np.float64)
    z_w = np.ascontiguousarray(z_w, dtype=np.float64)
    p_cols_w: list[np.ndarray] = []
    z_cols_w: list[np.ndarray] = []
    for ti_w in range(n_t_cols):
        m_tw = (
            (t_w >= t_edges[ti_w]) & (t_w <= t_edges[ti_w + 1])
            if ti_w == n_t_cols - 1
            else (t_w >= t_edges[ti_w]) & (t_w < t_edges[ti_w + 1])
        )
        p_cols_w.append(p_w[m_tw])
        z_cols_w.append(z_w[m_tw])

    p_cols_s5: list[np.ndarray] = []
    z_cols_s5: list[np.ndarray] = []
    med_s5_mid_cols: list[float | None] = []
    col_all_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    mz_all_lazy: list[np.ndarray] | None = None
    mz_crown_all_lazy: np.ndarray | None = None

    def _get_col_all(ti_q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal mz_all_lazy, mz_crown_all_lazy
        cached = col_all_cache.get(ti_q)
        if cached is not None:
            return cached
        if mz_all_lazy is None:
            mz_all_lazy = [
                (z_wall >= z_edges[zi_k]) & (z_wall <= z_edges[zi_k + 1] if zi_k == 2 else z_wall < z_edges[zi_k + 1])
                for zi_k in range(3)
            ]
            mz_crown_all_lazy = (z_wall >= z_crown_lo) & (z_wall <= z_edges[3])
        m_t_all = (
            (t_wall >= t_edges[ti_q]) & (t_wall <= t_edges[ti_q + 1])
            if ti_q == n_t_cols - 1
            else (t_wall >= t_edges[ti_q]) & (t_wall < t_edges[ti_q + 1])
        )
        entry = (
            proj[m_t_all],
            mz_all_lazy[0][m_t_all],
            mz_all_lazy[1][m_t_all],
            mz_all_lazy[2][m_t_all],
            mz_crown_all_lazy[m_t_all],
        )
        col_all_cache[ti_q] = entry
        return entry

    if has_s5:
        for ti_s in range(n_t_cols):
            m_ts = (
                (t_s5 >= t_edges[ti_s]) & (t_s5 <= t_edges[ti_s + 1])
                if ti_s == n_t_cols - 1
                else (t_s5 >= t_edges[ti_s]) & (t_s5 < t_edges[ti_s + 1])
            )
            p_cs = p_s5[m_ts]
            z_cs = z_s5[m_ts]
            p_cols_s5.append(p_cs)
            z_cols_s5.append(z_cs)
            m_mid_cs = (z_cs >= z_edges[0]) & (z_cs < z_edges[2])
            med_s5_mid_cols.append(
                _fast_median(p_cs[m_mid_cs]) if int(np.count_nonzero(m_mid_cs)) >= 4 else None
            )

    # Pre-check whether status=5 in the upper crown [78%, 96%] exhibits full-width DepthOR bridging
    # across >= 5 columns including BOTH extreme room corners (ti == 0 and ti == n_t_cols - 1).
    crown_bridged_cols: set[int] = set()
    if has_s5:
        for ti_c in range(n_t_cols):
            p_cs_c = p_cols_s5[ti_c]
            z_cs_c = z_cols_s5[ti_c]
            mc_s5_cr = (z_cs_c >= z_crown_lo) & (z_cs_c <= z_edges[3])
            if int(np.count_nonzero(mc_s5_cr)) < 8:
                continue
            cr_modes = _extract_s5_cell_modes(p_cs_c[mc_s5_cr], z_cs_c[mc_s5_cr])
            if not cr_modes:
                continue
            loc_cr = max(m_c[0] for m_c in cr_modes)
            med_s5_mid_c = med_s5_mid_cols[ti_c]
            if med_s5_mid_c is not None and med_s5_mid_c < loc_cr - 0.018 * s:
                continue
            p_all_c, _, mz1_all_c, _, mzc_all_c = _get_col_all(ti_c)
            m_band_c = (p_all_c >= loc_cr - 0.18 * s) & (p_all_c <= loc_cr + 0.04 * s)
            m_b1_c = m_band_c & mz1_all_c
            m_bcr_c = m_band_c & mzc_all_c
            med1_c = _fast_median(p_all_c[m_b1_c]) if int(np.count_nonzero(m_b1_c)) >= 6 else None
            medcr_c = _fast_median(p_all_c[m_bcr_c]) if int(np.count_nonzero(m_bcr_c)) >= 4 else None
            if (
                med1_c is not None
                and med1_c < loc_cr - 0.025 * s
                and (medcr_c is None or medcr_c < loc_cr - 0.015 * s)
            ):
                crown_bridged_cols.add(ti_c)
    has_full_width_crown_bridging = (
        len(crown_bridged_cols) >= 5
        and 0 in crown_bridged_cols
        and (n_t_cols - 1) in crown_bridged_cols
    )

    for zi in range(3):
        z_lo_zi = z_edges[zi]
        z_hi_zi = z_edges[zi + 1]
        for ti in range(n_t_cols):
            p_col_w = p_cols_w[ti]
            z_col_w = z_cols_w[ti]
            mc = (z_col_w >= z_lo_zi) & (z_col_w <= z_hi_zi if zi == 2 else z_col_w < z_hi_zi)

            is_corner_col = ti <= 1 or ti >= n_t_cols - 2
            cell_s5_modes: list[tuple[float, int, float]] = []
            if has_s5 and (zi == 2 or is_corner_col):
                p_cs_i = p_cols_s5[ti]
                z_cs_i = z_cols_s5[ti]
                mc_s5 = (z_cs_i >= z_lo_zi) & (z_cs_i <= z_hi_zi if zi == 2 else z_cs_i < z_hi_zi)
                med_s5_mid = med_s5_mid_cols[ti]
                if int(np.count_nonzero(mc_s5)) >= 4:
                    for m_s5_item in _extract_s5_cell_modes(p_cs_i[mc_s5], z_cs_i[mc_s5]):
                        if zi == 2 and med_s5_mid is not None and m_s5_item[0] > med_s5_mid + 0.020 * s:
                            continue
                        cell_s5_modes.append(m_s5_item)
                if zi == 2:
                    mc_s5_crown = (z_cs_i >= z_crown_lo) & (z_cs_i <= z_edges[3])
                    if int(np.count_nonzero(mc_s5_crown)) >= 4:
                        crown_modes = [
                            m_cr
                            for m_cr in _extract_s5_cell_modes(p_cs_i[mc_s5_crown], z_cs_i[mc_s5_crown])
                            if med_s5_mid is None or m_cr[0] <= med_s5_mid + 0.020 * s
                        ]
                        if crown_modes:
                            # Upper crown [0.78, 0.96] above mirror/rack ray-carves shallower
                            # lower-zi=2 [0.68, 0.78] fixture modes in the same column
                            max_cr_loc = max(m_cr[0] for m_cr in crown_modes)
                            cell_s5_modes = [
                                ex for ex in cell_s5_modes if not (0.010 * s <= (max_cr_loc - ex[0]) <= 0.090 * s)
                            ]
                            for m_cr in crown_modes:
                                if all(abs(m_cr[0] - ex[0]) > 0.012 * s for ex in cell_s5_modes):
                                    cell_s5_modes.append(m_cr)

            cell_mesh_modes: list[tuple[float, int, int, float]] = []
            if int(np.count_nonzero(mc)) >= 12:
                pc = p_col_w[mc]
                zc = z_col_w[mc]
                c_cell, _, _, _ = _continuous_kde_modes_1d(
                    pc, lo, hi, _fast_median(pc), window_m=0.018 * s
                )
                for cm in c_cell:
                    inl = pc[np.abs(pc - cm) <= 0.015 * s]
                    if len(inl) >= 8:
                        loc = _irls_huber_1d(inl, float(cm), delta=0.010 * s)
                        m_patch = np.abs(pc - loc) <= 0.024 * s
                        p_patch = pc[m_patch]
                        z_patch = zc[m_patch]
                        mad = _fast_median(np.abs(p_patch - loc))
                        if mad > tol_mad:
                            continue
                        if (
                            len(p_patch) >= 8
                            and _fast_pct_span(z_patch, 15.0, 85.0) >= 0.08 * min(s, z_sp)
                        ):
                            z_med_c = _fast_median(z_patch)
                            m_top_c = z_patch >= z_med_c
                            m_bot_c = z_patch < z_med_c
                            if np.any(m_top_c) and np.any(m_bot_c):
                                dz_drift = abs(_fast_median(p_patch[m_top_c]) - _fast_median(p_patch[m_bot_c]))
                                if dz_drift > 0.012 * s:
                                    continue
                        cell_mesh_modes.append((loc, ti, len(inl), mad))

            # Ray-carving reconciliation in cell (zi, ti):
            # If direct status=5 dToF rays measure a deeper flat surface loc_s5 in this cell,
            # any TSDF mesh mode pulled 0.6-16 cm in front of loc_s5 lies in free space traversed
            # by the laser rays (DepthOR bridging artifact) and is superseded by loc_s5.
            if cell_s5_modes:
                raw_mesh_locs = [x[0] for x in cell_mesh_modes]
                if not raw_mesh_locs and int(np.count_nonzero(mc)) >= 4:
                    raw_mesh_locs = [_fast_median(p_col_w[mc])]
                s5_z0_locs = [loc_0 for loc_0, _, _, _ in s5_by_z[0]] if zi >= 1 else []

                valid_s5_for_carve: list[tuple[float, int, float]] = []
                for loc_s5, n_s5_inl, mad_s5 in cell_s5_modes:
                    if zi == 0:
                        valid_s5_for_carve.append((loc_s5, n_s5_inl, mad_s5))
                    elif zi == 1:
                        if any(abs(loc_s5 - l0) <= 0.022 * s for l0 in s5_z0_locs):
                            valid_s5_for_carve.append((loc_s5, n_s5_inl, mad_s5))
                    else:
                        has_s5_z0_plumb = any(abs(loc_s5 - l0) <= 0.022 * s for l0 in s5_z0_locs) or any(
                            ti_m == ti and abs(loc_s5 - loc_m) <= 0.022 * s
                            for loc_m, ti_m, _, _ in (by_z[0] + by_z[1])
                        )
                        p_all_i, mz0_i, mz1_i, mz2_i, mzc_i = _get_col_all(ti)
                        m_band = (p_all_i >= loc_s5 - 0.18 * s) & (p_all_i <= loc_s5 + 0.04 * s)
                        m_b0 = m_band & mz0_i
                        m_b1 = m_band & mz1_i
                        m_b2 = m_band & mz2_i
                        m_bcr = m_band & mzc_i
                        med_z0 = _fast_median(p_all_i[m_b0]) if int(np.count_nonzero(m_b0)) >= 6 else None
                        med_z1 = _fast_median(p_all_i[m_b1]) if int(np.count_nonzero(m_b1)) >= 6 else None
                        med_z2 = _fast_median(p_all_i[m_b2]) if int(np.count_nonzero(m_b2)) >= 6 else None
                        med_cr = _fast_median(p_all_i[m_bcr]) if int(np.count_nonzero(m_bcr)) >= 4 else med_z2
                        eff_z2 = (
                            max(med_z2, med_cr)
                            if (med_z2 is not None and med_cr is not None)
                            else (med_cr if med_cr is not None else med_z2)
                        )
                        has_obstacle_step = (
                            med_z1 is not None
                            and eff_z2 is not None
                            and med_z1 < loc_s5 - 0.028 * s
                            and (eff_z2 - med_z1) >= 0.018 * s
                            and (med_z0 is None or (eff_z2 - med_z0) >= 0.025 * s)
                        )
                        if has_s5_z0_plumb or has_obstacle_step or (has_full_width_crown_bridging and ti in crown_bridged_cols):
                            valid_s5_for_carve.append((loc_s5, n_s5_inl, mad_s5))

                if valid_s5_for_carve:
                    for loc_s5, n_s5_inl, mad_s5 in valid_s5_for_carve:
                        s5_by_z[zi].append((loc_s5, ti, n_s5_inl, mad_s5))
                    min_bridge_gap = 0.006 * s if zi == 2 else 0.015 * s
                    filtered_mesh_modes: list[tuple[float, int, int, float]] = []
                    for loc_m, ti_m, n_inl_m, mad_m in cell_mesh_modes:
                        bridged_by_s5 = any(
                            min_bridge_gap <= (loc_s5 - loc_m) <= 0.16 * s
                            for loc_s5, _, _ in valid_s5_for_carve
                        )
                        if not bridged_by_s5:
                            filtered_mesh_modes.append((loc_m, ti_m, n_inl_m, mad_m))
                    cell_mesh_modes = filtered_mesh_modes
                    for loc_s5, n_s5_inl, mad_s5 in valid_s5_for_carve:
                        cures_bridging = (
                            not raw_mesh_locs
                            or any(min_bridge_gap <= (loc_s5 - m_loc) <= 0.16 * s for m_loc in raw_mesh_locs)
                        )
                        if zi == 2 and cures_bridging and raw_mesh_locs:
                            bridged_s5_cols_z2.add(ti)
                        if cures_bridging and all(abs(loc_s5 - ex[0]) > 0.012 * s for ex in cell_mesh_modes):
                            cell_mesh_modes.append((loc_s5, ti, max(n_s5_inl * 3, 12), mad_s5))

            by_z[zi].extend(cell_mesh_modes)

    all_mid_low = by_z[0] + by_z[1]
    all_z0_patches = by_z[0] + s5_by_z[0]
    all_s5_patches = s5_by_z[0] + s5_by_z[1] + s5_by_z[2]
    out_modes: list[dict[str, float | int | str | list[int] | np.ndarray]] = []
    for zi_tier, tier_name in ((1, "up"), (2, "hi")):
        tier_patches = by_z[zi_tier]
        min_seed_cols = 2 if zi_tier == 2 else min_coplanar_cols
        if len(tier_patches) < min_seed_cols:
            continue
        p_vals = np.array([x[0] for x in tier_patches], dtype=float)
        t_idxs = np.array([x[1] for x in tier_patches], dtype=int)
        dt_vals = t_centers[t_idxs] - t_mid

        cand_seeds: list[float] = p_vals.tolist()
        n_pv = len(p_vals)
        for ia in range(n_pv):
            for ib in range(ia + 1, n_pv):
                if abs(float(p_vals[ia] - p_vals[ib])) <= 2.0 * tol_cop:
                    cand_seeds.append(0.5 * float(p_vals[ia] + p_vals[ib]))

        def _eval_line_candidate(
            c0_init: float, k_init: float, refine_slope: bool
        ) -> tuple[int, int, int, float, list[int], list[int], float, int] | None:
            pred0 = c0_init + k_init * dt_vals
            m_c0 = np.abs(p_vals - pred0) <= tol_cop
            cols0 = sorted(set(t_idxs[m_c0].tolist()))
            if len(cols0) < min_seed_cols:
                return None
            k_use = float(k_init)
            cm = _irls_huber_1d(p_vals[m_c0] - k_use * dt_vals[m_c0], float(c0_init), delta=tol_cop)
            if refine_slope and len(cols0) >= 2:
                dt_sub = dt_vals[m_c0]
                p_sub = p_vals[m_c0] - cm
                denom_dt = float(np.sum(dt_sub * dt_sub))
                if denom_dt > 1e-4:
                    for _ in range(3):
                        r_sub = p_sub - k_use * dt_sub
                        a_sub = np.abs(r_sub)
                        w_sub = np.where(a_sub <= tol_cop, 1.0, tol_cop / np.maximum(a_sub, 1e-9))
                        w_dt2 = float(np.sum(w_sub * dt_sub * dt_sub))
                        if w_dt2 > 1e-5:
                            k_use = float(
                                np.clip(
                                    np.sum(w_sub * dt_sub * (p_vals[m_c0] - cm)) / w_dt2,
                                    -float(max_slope),
                                    float(max_slope),
                                )
                            )
                        cm = _irls_huber_1d(p_vals[m_c0] - k_use * dt_vals[m_c0], float(cm), delta=tol_cop)

            m_coplanar = np.abs(p_vals - (cm + k_use * dt_vals)) <= tol_cop
            cols = sorted(set(t_idxs[m_coplanar].tolist()))
            is_bilateral_full_height = (
                zi_tier == 2
                and len(cols) == 2
                and (cols[-1] - cols[0]) >= max(n_t_cols - 3, 2)
                and all(
                    any(
                        ti_0 == ti and abs(loc_0 - (cm + k_use * (t_centers[ti] - t_mid))) <= 1.5 * tol_cop
                        for loc_0, ti_0, _, _ in by_z[0]
                    )
                    and any(
                        ti_1 == ti and abs(loc_1 - (cm + k_use * (t_centers[ti] - t_mid))) <= 1.5 * tol_cop
                        for loc_1, ti_1, _, _ in by_z[1]
                    )
                    for ti in cols
                )
            )
            if len(cols) < min_coplanar_cols and not is_bilateral_full_height:
                return None

            s5_cols = [
                ti
                for ti in cols
                if any(
                    ti_5 == ti and abs(loc_5 - (cm + k_use * (t_centers[ti] - t_mid))) <= 1.8 * tol_cop
                    for loc_5, ti_5, _, _ in all_s5_patches
                )
            ]
            plumb_cols = [
                ti
                for ti in cols
                if any(
                    ti_m == ti and abs(loc_m - (cm + k_use * (t_centers[ti] - t_mid))) <= 0.025 * s
                    for loc_m, ti_m, _, _ in all_mid_low
                )
            ]
            # If direct status=5 dToF rays confirm this upper wall across >= 3 columns (e.g. above a mirror
            # or rack that occludes the mid/lower wall), count status=5 columns as physically plumb-supported
            # ONLY when the mode spans bilateral room corners (min(cols) <= 1 and max(cols) >= n_t_cols - 2)
            # AND either:
            # (a) DepthOR bridged the TSDF mesh inward relative to status=5 in >= 2 columns of this mode, OR
            # (b) At least one lower-stratum (zi=0) patch confirms vertical plumbness down to the floor band.
            if (
                len(plumb_cols) < min_plumb_cols
                and len(s5_cols) >= 3
                and bool(cols)
                and min(cols) <= 1
                and max(cols) >= n_t_cols - 2
            ):
                n_bridged_here = sum(1 for ti in s5_cols if ti in bridged_s5_cols_z2)
                has_z0_plumb = any(
                    abs(loc_0 - (cm + k_use * (t_centers[ti_0] - t_mid))) <= 0.025 * s
                    for loc_0, ti_0, _, _ in all_z0_patches
                )
                if n_bridged_here >= 2 or has_z0_plumb:
                    for ti in s5_cols:
                        if ti not in plumb_cols:
                            expected_p = cm + k_use * (t_centers[ti] - t_mid)
                            has_inward_obstacle = any(
                                ti_m == ti and loc_m < expected_p - 0.015 * s
                                for loc_m, ti_m, _, _ in all_mid_low
                            )
                            if has_inward_obstacle or n_bridged_here >= 2:
                                plumb_cols.append(ti)
                    plumb_cols.sort()

            if len(plumb_cols) < min_plumb_cols:
                return None
            eff_n_cols = max(len(cols), min_coplanar_cols) if is_bilateral_full_height else len(cols)
            return (
                eff_n_cols,
                len(plumb_cols),
                int(np.count_nonzero(m_coplanar)),
                float(cm),
                cols,
                plumb_cols,
                float(k_use),
                len(s5_cols),
            )

        k0_candidates: list[tuple[int, int, int, float, list[int], list[int], float, int]] = []
        for c0 in cand_seeds:
            cand0 = _eval_line_candidate(float(c0), 0.0, False)
            if cand0 is not None:
                k0_candidates.append(cand0)

        mz_tier = (
            (z_w >= z_edges[zi_tier]) & (z_w <= z_edges[zi_tier + 1])
            if zi_tier == 2
            else (z_w >= z_edges[zi_tier]) & (z_w < z_edges[zi_tier + 1])
        )
        mz_s5_tier = (
            (
                (z_s5 >= z_edges[zi_tier]) & (z_s5 <= z_edges[zi_tier + 1])
                if zi_tier == 2
                else (z_s5 >= z_edges[zi_tier]) & (z_s5 < z_edges[zi_tier + 1])
            )
            if has_s5
            else None
        )
        raw_candidates = list(k0_candidates)
        if float(max_slope) > 0.0 and n_pv >= 2:
            min_dt_span = 0.25 * (t_hi - t_lo)
            min_sloped_cols = max(4, min_coplanar_cols + 1)
            for ia in range(n_pv):
                for ib in range(ia + 1, n_pv):
                    dt_ab = float(dt_vals[ib] - dt_vals[ia])
                    if abs(dt_ab) < min_dt_span:
                        continue
                    k_pair = float(p_vals[ib] - p_vals[ia]) / dt_ab
                    if abs(k_pair) < 0.005 or abs(k_pair) > float(max_slope):
                        continue
                    c0_pair = float(p_vals[ia]) - k_pair * float(dt_vals[ia])
                    cand_s = _eval_line_candidate(c0_pair, k_pair, True)
                    if cand_s is None or abs(cand_s[6]) < 0.005 or cand_s[0] < min_sloped_cols:
                        continue
                    cm_s = cand_s[3]
                    cols_s = cand_s[4]
                    k_s = cand_s[6]
                    # Reject step-bridging: a sloped line must link strictly more columns than any
                    # nearby k=0 mode (otherwise a flat k=0 mode already explains those columns)
                    bridged_k0 = any(
                        abs(c_k0[3] - cm_s) <= 3.5 * tol_cop and c_k0[0] >= cand_s[0]
                        for c_k0 in k0_candidates
                    )
                    if bridged_k0:
                        continue
                    # Verify genuine intra-column local slope (dp/dt) matches k_s (distinguishing
                    # continuous VIO yaw tilt from a staircase step between two flat surfaces)
                    col_slopes: list[float] = []
                    for ti in cols_s:
                        t_in_c = (
                            (t_w >= t_edges[ti]) & (t_w <= t_edges[ti + 1])
                            if ti == n_t_cols - 1
                            else (t_w >= t_edges[ti]) & (t_w < t_edges[ti + 1])
                        )
                        pred_c = cm_s + k_s * (t_w - t_mid)
                        mc_pts = t_in_c & mz_tier & (np.abs(p_w - pred_c) <= 0.020 * s)
                        if int(np.count_nonzero(mc_pts)) >= 10:
                            tc_v = t_w[mc_pts] - float(np.mean(t_w[mc_pts]))
                            pc_v = p_w[mc_pts] - float(np.mean(p_w[mc_pts]))
                            var_tc = float(np.sum(tc_v * tc_v))
                            if var_tc > 1e-4:
                                col_slopes.append(float(np.sum(tc_v * pc_v) / var_tc))
                        elif has_s5 and mz_s5_tier is not None:
                            t_in_s5_c = (
                                (t_s5 >= t_edges[ti]) & (t_s5 <= t_edges[ti + 1])
                                if ti == n_t_cols - 1
                                else (t_s5 >= t_edges[ti]) & (t_s5 < t_edges[ti + 1])
                            )
                            pred_s5_c = cm_s + k_s * (t_s5 - t_mid)
                            mz_s5_c = (
                                mz_s5_tier | ((z_s5 >= z_crown_lo) & (z_s5 <= z_edges[3]))
                                if zi_tier == 2
                                else mz_s5_tier
                            )
                            mc_s5_pts = t_in_s5_c & mz_s5_c & (np.abs(p_s5 - pred_s5_c) <= 0.022 * s)
                            if int(np.count_nonzero(mc_s5_pts)) >= 5:
                                tc_v = t_s5[mc_s5_pts] - float(np.mean(t_s5[mc_s5_pts]))
                                pc_v = p_s5[mc_s5_pts] - float(np.mean(p_s5[mc_s5_pts]))
                                var_tc = float(np.sum(tc_v * tc_v))
                                if var_tc > 1e-5:
                                    col_slopes.append(float(np.sum(tc_v * pc_v) / var_tc))
                    if len(col_slopes) < max(3, len(cols_s) // 2):
                        continue
                    k_intra = float(np.median(col_slopes))
                    if k_intra * k_s <= 0.0 or abs(k_intra - k_s) > max(0.015, 0.60 * abs(k_s)):
                        continue
                    raw_candidates.append(cand_s)

        raw_candidates.sort(key=lambda item: (item[0], item[1], item[7], item[2]), reverse=True)
        dedup_candidates: list[tuple[int, int, int, float, list[int], list[int], float, int]] = []
        for cand in raw_candidates:
            if all(
                abs(cand[3] - kept[3]) > 1.5 * tol_cop
                and not (
                    abs(kept[6]) >= 0.005
                    and kept[0] >= cand[0] + 2
                    and set(cand[4]).issubset(set(kept[4]))
                )
                for kept in dedup_candidates
            ):
                dedup_candidates.append(cand)
        dedup_candidates.sort(key=lambda item: item[3])
        for eff_n_cols, _, _, cm, cols, plumb_cols, k_ref, n_s5_cols in dedup_candidates:
            col_mask = np.zeros(len(p_w), dtype=bool)
            for ti in cols:
                col_mask |= (
                    (t_w >= t_edges[ti]) & (t_w <= t_edges[ti + 1])
                    if ti == n_t_cols - 1
                    else (t_w >= t_edges[ti]) & (t_w < t_edges[ti + 1])
                )
            pred_w = cm + k_ref * (t_w - t_mid)
            m_pts = col_mask & mz_tier & (np.abs(p_w - pred_w) <= 0.016 * s)
            mesh_deskewed = p_w[m_pts] - k_ref * (t_w[m_pts] - t_mid)
            inl_list = [mesh_deskewed]
            if has_s5 and mz_s5_tier is not None and n_s5_cols > 0:
                col_s5_mask = np.zeros(len(p_s5), dtype=bool)
                for ti in cols:
                    col_s5_mask |= (
                        (t_s5 >= t_edges[ti]) & (t_s5 <= t_edges[ti + 1])
                        if ti == n_t_cols - 1
                        else (t_s5 >= t_edges[ti]) & (t_s5 < t_edges[ti + 1])
                    )
                pred_s5 = cm + k_ref * (t_s5 - t_mid)
                m_s5_pts = col_s5_mask & mz_s5_tier & (np.abs(p_s5 - pred_s5) <= 0.016 * s)
                if zi_tier == 2:
                    m_s5_cr = (
                        col_s5_mask
                        & (z_s5 >= z_crown_lo)
                        & (z_s5 <= z_edges[3])
                        & (np.abs(p_s5 - pred_s5) <= 0.015 * s)
                    )
                    if int(np.count_nonzero(m_s5_cr)) >= 6:
                        m_s5_pts = m_s5_cr
                if np.any(m_s5_pts):
                    s5_deskewed = p_s5[m_s5_pts] - k_ref * (t_s5[m_s5_pts] - t_mid)
                    is_bridged_mode = zi_tier == 2 and any(ti in bridged_s5_cols_z2 for ti in cols)
                    # If this mode cures DepthOR inward bridging, anchor inliers directly on the
                    # unbridged status=5 dToF measurements so inward-pulled mesh tails do not bias ref_p.
                    if (
                        is_bridged_mode
                        or len(mesh_deskewed) == 0
                        or float(np.median(mesh_deskewed)) < cm - 0.004 * s
                    ):
                        inl_list = [np.repeat(s5_deskewed, 4)]
                    else:
                        inl_list.append(np.repeat(s5_deskewed, 3))
            inl_pts = np.concatenate(inl_list) if len(inl_list) > 1 else inl_list[0]
            if len(inl_pts) < 30 and n_s5_cols < 2:
                continue
            ref_p = _irls_huber_1d(inl_pts, float(cm), delta=0.010 * s) if len(inl_pts) >= 5 else float(cm)
            out_modes.append(
                {
                    "tier": tier_name,
                    "pos": float(ref_p),
                    "n_cols": int(eff_n_cols),
                    "n_plumb_cols": int(len(plumb_cols)),
                    "cols": list(cols),
                    "n_pts": int(len(inl_pts)),
                    "inliers": inl_pts,
                    "slope_k": float(k_ref),
                    "n_s5_cols": int(n_s5_cols),
                }
            )
    if cache_key is not None:
        cached_copy = [
            {**item, "cols": list(item["cols"]), "inliers": item["inliers"].copy()}
            for item in out_modes
        ]
        with _ELEV_GRID_CACHE_LOCK:
            if len(_ELEV_GRID_CACHE) >= 64:
                _ELEV_GRID_CACHE.pop(next(iter(_ELEV_GRID_CACHE)), None)
            _ELEV_GRID_CACHE[cache_key] = cached_copy
    return out_modes



def apply_vggt_topology_prior(
    lidar_xy: np.ndarray,
    hints: list[WallHint],
    *,
    height_m: float | None = None,
    dtof_s5_xyz: np.ndarray | None = None,
    allow_inner_without_s5: bool = True,
) -> T2Result:
    pts_in = np.asarray(lidar_xy, dtype=float)
    if pts_in.ndim == 2 and pts_in.shape[1] >= 3:
        xy = pts_in[:, :2]
        z_all = pts_in[:, 2]
    else:
        xy = pts_in.reshape(-1, 2)
        z_all = None

    s5_in = (
        np.asarray(dtof_s5_xyz, dtype=float)
        if (dtof_s5_xyz is not None and len(dtof_s5_xyz) > 0)
        else None
    )
    if s5_in is not None and (s5_in.ndim != 2 or s5_in.shape[1] < 3):
        s5_in = None

    has_3d_strata = False
    z_up_cut = 0.0
    z_hi_cut = 0.0
    if z_all is not None and len(z_all) >= 100:
        z_p01 = float(np.percentile(z_all, 1.0))
        z_p99 = float(np.percentile(z_all, 99.0))
        if height_m is not None and float(height_m) > 0:
            z_p99 = max(z_p99, min(float(height_m) * 0.88, z_p99 + 0.15))
        z_span = z_p99 - z_p01
        if z_span >= 0.80:
            has_3d_strata = True
            z_up_cut = z_p01 + 0.50 * z_span
            z_hi_cut = z_p01 + 0.68 * z_span

    centroid = xy.mean(axis=0) if len(xy) else np.zeros(2)
    walls: list[T2Wall] = []

    hint_map: dict[tuple[float, float], float] = {}
    for h in hints:
        nh = np.asarray(h.n, dtype=float)[:2]
        nrm_h = float(np.linalg.norm(nh))
        if nrm_h > 1e-6:
            nh = nh / nrm_h
            key_h = tuple(np.round(nh, 2))
            if key_h not in hint_map or float(h.pos_hint) > hint_map[key_h]:
                hint_map[key_h] = float(h.pos_hint)

    parsed_hints: list[dict] = []
    outer_base_metric: dict[tuple[float, float], float] = {}

    for h in hints:
        n = np.asarray(h.n, dtype=float).reshape(-1)[:2]
        nrm = float(np.linalg.norm(n))
        if nrm < 1e-12:
            continue
        n = n / nrm
        pos_hint = float(h.pos_hint)
        dir_key = tuple(np.round(n, 2))
        is_inner_l_wall = (len(hints) == 6) and (pos_hint < hint_map.get(dir_key, pos_hint) - 0.05)
        xy_wall = xy
        z_wall = z_all
        s5_wall = s5_in
        if s5_wall is not None and len(s5_wall) and s5_wall.shape[1] >= 5:
            r_xy_norm = np.linalg.norm(s5_wall[:, 3:5], axis=1)
            s5_wall = s5_wall[(r_xy_norm >= 0.35) & ((s5_wall[:, 3:5] @ n) >= 0.72 * r_xy_norm)]
        t_vec = np.array([-n[1], n[0]], dtype=float)
        t_pos_ortho = hint_map.get(tuple(np.round(t_vec, 2)))
        t_neg_ortho = hint_map.get(tuple(np.round(-t_vec, 2)))
        t_bounds_wall = (
            (-float(t_neg_ortho), float(t_pos_ortho))
            if (not is_inner_l_wall and t_pos_ortho is not None and t_neg_ortho is not None)
            else None
        )
        if is_inner_l_wall and len(xy) and h.p0 is not None and h.p1 is not None:
            p0_2d = np.asarray(h.p0, dtype=float).reshape(-1)[:2]
            p1_2d = np.asarray(h.p1, dtype=float).reshape(-1)[:2]
            seg_len = float(np.linalg.norm(p1_2d - p0_2d))
            if seg_len > 0.05:
                t0, t1 = sorted([float(p0_2d @ t_vec), float(p1_2d @ t_vec)])
                t_proj = xy @ t_vec
                pad = 0.025 if seg_len >= 0.12 else 0.0
                seg_mask = (t_proj >= t0 + pad) & (t_proj <= t1 - pad)
                xy_wall = xy[seg_mask]
                if z_wall is not None:
                    z_wall = z_wall[seg_mask]
                if s5_wall is not None and len(s5_wall):
                    t_s5_proj = s5_wall[:, :2] @ t_vec
                    s5_wall = s5_wall[(t_s5_proj >= t0 + pad) & (t_s5_proj <= t1 - pad)]
        proj = xy_wall @ n if len(xy_wall) else np.zeros(0)
        t_wall = xy_wall @ t_vec if len(xy_wall) else np.zeros(0)
        s5_proj_wall = s5_wall[:, :2] @ n if (s5_wall is not None and len(s5_wall)) else None
        s5_t_wall = s5_wall[:, :2] @ t_vec if (s5_wall is not None and len(s5_wall)) else None
        s5_z_wall = s5_wall[:, 2] if (s5_wall is not None and len(s5_wall)) else None
        wall_ospan = (
            float(np.percentile(t_wall, 95.0) - np.percentile(t_wall, 5.0))
            if len(t_wall) >= 20
            else 0.0
        )
        search_hint = pos_hint
        win_m = 0.12 if is_inner_l_wall else T2_WINDOW_M
        lo = search_hint - win_m
        hi = search_hint + win_m
        in_win = proj[(proj >= lo) & (proj <= hi)]
        centres, cand_counts, grid, support = _continuous_kde_modes_1d(in_win, lo, hi, search_hint)
        if is_inner_l_wall and len(centres) == 0:
            win_m = T2_WINDOW_M
            lo = search_hint - win_m
            hi = search_hint + win_m
            in_win = proj[(proj >= lo) & (proj <= hi)]
            centres, cand_counts, grid, support = _continuous_kde_modes_1d(in_win, lo, hi, search_hint)

        c_hint = pos_hint
        cnt_hint = 0.0
        base_metric = pos_hint
        inliers_for_metric = in_win
        stratified_used = False
        proj_up = np.zeros(0, dtype=float)

        if len(centres) > 0:
            c_proj = float(centroid @ n)
            dist_cost = np.abs(centres - search_hint)
            order = np.lexsort((centres, np.abs(centres - c_proj), -cand_counts, np.round(dist_cost, 2)))
            best_hint_idx = int(order[0])
            c_hint = float(centres[best_hint_idx])
            cnt_hint = float(cand_counts[best_hint_idx])
            if not is_inner_l_wall and len(cand_counts) > 1:
                dom_idx = int(np.argmax(cand_counts))
                if float(centres[dom_idx]) < c_hint - 0.04 and cnt_hint < 0.25 * float(cand_counts[dom_idx]):
                    # Only collapse inward to dom_idx if c_hint is beyond pos_hint or separated by a deep empty gap
                    in_btw = (grid >= float(centres[dom_idx])) & (grid <= c_hint)
                    val_min = float(np.min(support[in_btw])) if np.any(in_btw) else 0.0
                    if c_hint > pos_hint + 0.025 or val_min < 0.35 * cnt_hint:
                        best_hint_idx = dom_idx
                        c_hint = float(centres[dom_idx])
                        cnt_hint = float(cand_counts[dom_idx])

            # Height-Stratified Wall Slicing & Outer Boundary Envelope Guard:
            # Lower/mid-height fixtures (shelves, sinks, towel bars, cabinets) create dense inward
            # peaks at low Z while the structural wall is exposed in the upper/high Z strata.
            if has_3d_strata and not is_inner_l_wall and z_wall is not None and len(z_wall) == len(proj):
                m_up = z_wall >= z_up_cut
                m_hi = z_wall >= z_hi_cut
                proj_up = proj[m_up]
                t_up = t_wall[m_up]
                in_win_up = proj[m_up & (proj >= lo) & (proj <= hi)]
                in_win_hi = proj[m_hi & (proj >= lo) & (proj <= hi)]
                if len(in_win_up) >= 40:
                    c_up, cnt_up, g_up, sup_up = _continuous_kde_modes_1d(
                        in_win_up, lo, hi, search_hint, window_m=0.024
                    )
                    c_hi, cnt_hi, _, _ = (
                        _continuous_kde_modes_1d(in_win_hi, lo, hi, search_hint, window_m=0.024)
                        if len(in_win_hi) >= 25
                        else (np.zeros(0, dtype=float), np.zeros(0, dtype=float), np.zeros(0, dtype=float), np.zeros(0, dtype=float))
                    )
                    max_up = float(np.max(cnt_up)) if len(cnt_up) else 0.0
                    max_hi = float(np.max(cnt_hi)) if len(cnt_hi) else 0.0

                    z_up_vals = z_wall[m_up]

                    def _lat_ok(c_val: float) -> bool:
                        if wall_ospan <= 0.25 or len(proj_up) < 30:
                            return True
                        m_s = np.abs(proj_up - c_val) <= 0.030
                        if int(np.count_nonzero(m_s)) < 10:
                            return False
                        sp_s = float(np.percentile(t_up[m_s], 95.0) - np.percentile(t_up[m_s], 5.0))
                        return sp_s >= 0.40 * wall_ospan

                    def _plumb_ok(c_val: float) -> bool:
                        m_p = np.abs(proj_up - c_val) <= 0.040
                        if int(np.count_nonzero(m_p)) < 20:
                            return True
                        z_p = z_up_vals[m_p]
                        p_p = proj_up[m_p]
                        m_mid = z_p < z_hi_cut
                        m_crn = z_p >= z_hi_cut
                        if int(np.count_nonzero(m_mid)) >= 8 and int(np.count_nonzero(m_crn)) >= 8:
                            if abs(float(np.median(p_p[m_crn])) - float(np.median(p_p[m_mid]))) > 0.030:
                                return False
                        # Reject top-heavy high-pitch crown ghosts relative to a vertically balanced plumb wall c_hint
                        if abs(c_val - c_hint) >= 0.025:
                            m_all_c = np.abs(proj - c_val) <= 0.028
                            m_all_h = np.abs(proj - c_hint) <= 0.028
                            if int(np.count_nonzero(m_all_c)) >= 50 and int(np.count_nonzero(m_all_h)) >= 50:
                                z_c_pts = z_wall[m_all_c]
                                z_h_pts = z_wall[m_all_h]
                                f_mid_c = float(np.mean((z_c_pts >= z_up_cut) & (z_c_pts < z_hi_cut)))
                                f_hi_c = float(np.mean(z_c_pts >= z_hi_cut))
                                f_mid_h = float(np.mean((z_h_pts >= z_up_cut) & (z_h_pts < z_hi_cut)))
                                if f_hi_c >= 3.0 * max(f_mid_c, 0.01) and f_mid_h >= 0.20:
                                    return False
                        return True

                    def _up_frac(c_val: float) -> float:
                        n_all_c = int(np.count_nonzero(np.abs(in_win - c_val) <= 0.025))
                        n_up_c = int(np.count_nonzero(np.abs(in_win_up - c_val) <= 0.025))
                        return float(n_up_c) / max(float(n_all_c), 1.0)

                    frac_hint = _up_frac(c_hint)
                    best_strat_c = None
                    best_strat_inliers = None
                    best_strat_score = -1e9

                    strat_pool: list[tuple[float, float, float, np.ndarray, bool, bool]] = []
                    for idx_u in range(len(c_up)):
                        strat_pool.append((float(c_up[idx_u]), float(cnt_up[idx_u]), max_up, in_win_up, False, False))
                    for idx_h in range(len(c_hi)):
                        strat_pool.append((float(c_hi[idx_h]), float(cnt_hi[idx_h]), max_hi, in_win_hi, True, False))

                    s_room = 1.0
                    tz_modes = extract_elevation_grid_planar_modes(
                        proj,
                        t_wall,
                        z_wall,
                        lo,
                        hi,
                        t_bounds=t_bounds_wall,
                        scale=s_room,
                        dtof_s5_proj=s5_proj_wall,
                        dtof_s5_t=s5_t_wall,
                        dtof_s5_z=s5_z_wall,
                    )
                    hi_tz = [m for m in tz_modes if m["tier"] == "hi"]

                    def _hi_cols_at(p_val: float, tol: float | None = None) -> tuple[set[int], int]:
                        eff_tol = 0.025 * s_room if tol is None else tol
                        ms = [m for m in hi_tz if abs(float(m["pos"]) - p_val) <= eff_tol]
                        cols = {int(c) for m in ms for c in m.get("cols", [])}
                        n_c = max((int(m["n_cols"]) for m in ms), default=len(cols))
                        return cols, n_c

                    def _is_s5_tz_wall(p_val: float) -> bool:
                        return any(
                            abs(float(m["pos"]) - p_val) <= 0.025 * s_room
                            and int(m.get("n_s5_cols", 0)) >= 3
                            and bool(m.get("cols"))
                            and min(int(c) for c in m.get("cols", [])) <= 1
                            and max(int(c) for c in m.get("cols", [])) >= 6
                            for m in hi_tz
                        )

                    def _is_bilateral_or_s5_wall(p_val: float, cols_val: set[int], n_val: int) -> bool:
                        if cols_val and min(cols_val) <= 1 and max(cols_val) >= 6 and n_val >= 4:
                            return True
                        return _is_s5_tz_wall(p_val)

                    def _enclosing_inward_wall(
                        p_out: float, cols_out: set[int], n_out: int
                    ) -> dict | None:
                        if not cols_out:
                            return None
                        if _is_bilateral_or_s5_wall(p_out, cols_out, n_out):
                            return None
                        for m_in in hi_tz:
                            p_in = float(m_in["pos"])
                            if p_in < p_out - 0.020 * s_room and p_in >= min(c_hint, pos_hint) - 0.08 * s_room:
                                cols_in = {int(c) for m_in_c in [m_in] for c in m_in_c.get("cols", [])}
                                n_in = max(int(m_in["n_cols"]), len(cols_in))
                                if n_out < n_in and len(cols_out - cols_in) < 2:
                                    return m_in
                        return None

                    cols_cur_tz, n_cols_cur_tz = _hi_cols_at(c_hint)
                    sloped_deskew_span = 0.0
                    enc_in = _enclosing_inward_wall(c_hint, cols_cur_tz, n_cols_cur_tz)
                    if enc_in is not None:
                        c_hint = float(enc_in["pos"])
                        enc_inl = np.asarray(enc_in["inliers"], dtype=float)
                        inliers_for_metric = enc_inl if len(enc_inl) >= 5 else in_win_hi
                        stratified_used = True
                        frac_hint = _up_frac(c_hint)
                        cols_cur_tz, n_cols_cur_tz = _hi_cols_at(c_hint)
                    elif hi_tz:
                        # If a full-width sloped wall mode (|k| >= 0.005, n_cols >= 6) spans c_hint
                        # within its lateral tilt envelope, deskew c_hint to the canonical t_mid position.
                        sloped_matches = [
                            m_s
                            for m_s in hi_tz
                            if abs(float(m_s.get("slope_k", 0.0))) >= 0.005
                            and int(m_s["n_cols"]) >= 6
                            and int(m_s["n_plumb_cols"]) >= 4
                            and bool(m_s.get("cols"))
                            and min(int(c) for c in m_s.get("cols", [])) <= 1
                            and max(int(c) for c in m_s.get("cols", [])) >= 6
                            and abs(float(m_s["pos"]) - c_hint)
                            <= max(0.025 * s_room, 0.55 * abs(float(m_s["slope_k"])) * max(wall_ospan, s_room))
                            and not any(
                                abs(float(m_f.get("slope_k", 0.0))) < 0.005
                                and abs(float(m_f["pos"]) - c_hint) <= 0.030 * s_room
                                and int(m_f["n_cols"]) >= int(m_s["n_cols"]) - 1
                                for m_f in hi_tz
                            )
                        ]
                        if sloped_matches:
                            best_sloped = max(
                                sloped_matches,
                                key=lambda m_s: (int(m_s["n_cols"]), int(m_s["n_plumb_cols"]), -abs(float(m_s["pos"]) - c_hint)),
                            )
                            c_hint = float(best_sloped["pos"])
                            sloped_deskew_span = max(
                                0.025 * s_room, 0.60 * abs(float(best_sloped["slope_k"])) * max(wall_ospan, s_room)
                            )
                            sl_inl = np.asarray(best_sloped["inliers"], dtype=float)
                            inliers_for_metric = sl_inl if len(sl_inl) >= 5 else in_win_hi
                            stratified_used = True
                            frac_hint = _up_frac(c_hint)
                            cols_cur_tz, n_cols_cur_tz = _hi_cols_at(c_hint)

                    def _ray_carved_by_outer_s5_corner_wall(
                        p_in: float, cols_in: set[int]
                    ) -> bool:
                        if 0 in cols_in and 7 in cols_in:
                            return False
                        return any(
                            float(m_out["pos"]) > p_in + 0.020 * s_room
                            and float(m_out["pos"]) <= pos_hint + 0.035 * s_room
                            and int(m_out.get("n_s5_cols", 0)) >= 3
                            and 0 in {int(c) for c in m_out.get("cols", [])}
                            and 7 in {int(c) for c in m_out.get("cols", [])}
                            for m_out in hi_tz
                        )

                    if hi_tz:
                        max_tz_cols = max(int(m["n_cols"]) for m in hi_tz)
                        ref_hi_tier = max(max_hi, 30.0)
                        for m_tz in hi_tz:
                            n_cols_m = int(m_tz["n_cols"])
                            if n_cols_m >= 3 and int(m_tz["n_plumb_cols"]) >= 2:
                                p_tz = float(m_tz["pos"])
                                cols_m = {int(c) for c in m_tz.get("cols", [])}
                                n_s5_m = int(m_tz.get("n_s5_cols", 0))
                                if n_s5_m > 0 and p_tz > c_hint + 0.015:
                                    if not (p_tz <= pos_hint + 0.035 and _is_s5_tz_wall(p_tz)):
                                        continue
                                if p_tz > c_hint and _enclosing_inward_wall(p_tz, cols_m, n_cols_m) is not None:
                                    continue
                                if _ray_carved_by_outer_s5_corner_wall(p_tz, cols_m):
                                    continue
                                cnt_tz = ref_hi_tier * (float(n_cols_m) / float(max(max_tz_cols, 1)))
                                tz_inl = np.asarray(m_tz["inliers"], dtype=float)
                                strat_pool.append(
                                    (p_tz, cnt_tz, ref_hi_tier, tz_inl if len(tz_inl) >= 5 else in_win_hi, True, True)
                                )

                    for c_cand, cnt_cand, max_tier, tier_win, is_hi_tier, is_tz_mode in strat_pool:
                        min_tier_req = max(30.0, (0.32 if is_hi_tier else 0.38) * max_tier)
                        if not is_tz_mode and cnt_cand < min_tier_req:
                            continue
                        if sloped_deskew_span > 0.0 and not is_tz_mode and abs(c_cand - c_hint) <= sloped_deskew_span:
                            continue
                        if abs(c_cand - c_hint) < (0.020 if is_tz_mode else 0.008) or abs(c_cand - pos_hint) > 0.15:
                            continue
                        cols_cand_tz, n_cols_cand_tz = _hi_cols_at(c_cand)
                        if _ray_carved_by_outer_s5_corner_wall(c_cand, cols_cand_tz):
                            continue
                        if c_cand > c_hint:
                            if cols_cand_tz:
                                if _enclosing_inward_wall(c_cand, cols_cand_tz, n_cols_cand_tz) is not None:
                                    continue
                            elif n_cols_cur_tz >= 6:
                                continue
                        if c_cand < c_hint and abs(c_cand - pos_hint) >= abs(c_hint - pos_hint) - 0.010:
                            continue
                        n_s5_cur_h = (
                            int(np.count_nonzero(np.abs(s5_proj_wall - c_hint) <= 0.025))
                            if s5_proj_wall is not None and len(s5_proj_wall) >= 8
                            else 0
                        )
                        n_s5_cand_h = (
                            int(np.count_nonzero(np.abs(s5_proj_wall - c_cand) <= 0.025))
                            if s5_proj_wall is not None and len(s5_proj_wall) >= 8
                            else 0
                        )
                        is_s5_cand = (
                            is_tz_mode
                            and _is_s5_tz_wall(c_cand)
                            and (c_cand <= pos_hint + 0.035)
                            and n_s5_cand_h > n_s5_cur_h
                        )
                        bypass_1d_plumb = (
                            is_tz_mode
                            and _is_bilateral_or_s5_wall(c_cand, cols_cand_tz, n_cols_cand_tz)
                            and (c_cand <= pos_hint + 0.035)
                        )
                        if (not is_tz_mode and not _lat_ok(c_cand)) or (
                            not bypass_1d_plumb and not _plumb_ok(c_cand)
                        ):
                            continue
                        # Discontinuous gap guard:
                        # Reject 1D c_cand separated from c_hint by an empty gap (<1.5% of peak support)
                        # or when c_hint is already a strong upper-stratum wall separated by a deep valley.
                        if not is_tz_mode and abs(c_cand - pos_hint) > 0.035 and len(g_up) > 0:
                            lo_b, hi_b = (c_hint, c_cand) if c_hint <= c_cand else (c_cand, c_hint)
                            in_b = (g_up >= lo_b) & (g_up <= hi_b)
                            if np.any(in_b):
                                v_min = float(np.min(sup_up[in_b]))
                                hint_up_i = int(np.argmin(np.abs(g_up - c_hint)))
                                sup_up_hint = float(sup_up[hint_up_i])
                                if v_min < 0.015 * cnt_cand:
                                    continue
                                if sup_up_hint >= 0.65 * cnt_cand and v_min < 0.35 * cnt_cand:
                                    continue
                        dist_cand = abs(c_cand - pos_hint)
                        dist_cur = abs(c_hint - pos_hint)
                        frac_cand = _up_frac(c_cand)
                        has_hi_persistence = (
                            is_tz_mode
                            or (
                                any(abs(c_cand - float(c_hi[kh])) <= 0.025 and float(cnt_hi[kh]) >= 0.65 * max_hi for kh in range(len(c_hi)))
                                if len(c_hi) > 0 and max_hi > 0
                                else False
                            )
                        )
                        is_full_height_dominant = (
                            has_hi_persistence
                            and any(abs(c_cand - float(c_up[ku])) <= 0.025 and float(cnt_up[ku]) >= 0.90 * max_up for ku in range(len(c_up)))
                            and any(abs(c_cand - float(c_hi[kh])) <= 0.025 and float(cnt_hi[kh]) >= 0.90 * max_hi for kh in range(len(c_hi)))
                        )
                        closer_to_prior = (
                            dist_cand <= (max(dist_cur + 0.035, 0.055) if (is_s5_cand and c_cand > c_hint) else (dist_cur + 0.015))
                        )
                        dominant_upper_wall = (
                            not is_tz_mode
                            and cnt_cand >= 0.85 * max_tier
                            and (frac_cand >= frac_hint + 0.08 or is_full_height_dominant)
                        )
                        if (
                            (c_cand > c_hint and (closer_to_prior or dominant_upper_wall))
                            or (c_cand < c_hint and closer_to_prior and dominant_upper_wall)
                        ):
                            hi_bonus = (
                                (0.08 if is_full_height_dominant else (0.03 if has_hi_persistence else 0.0))
                                + (0.05 if is_tz_mode else 0.0)
                                + (0.08 if (is_s5_cand and c_cand > c_hint) else 0.0)
                            )
                            score_c = -dist_cand + 0.04 * (cnt_cand / max(max_tier, 1.0)) + hi_bonus
                            if score_c > best_strat_score:
                                best_strat_score = score_c
                                best_strat_c = c_cand
                                best_strat_inliers = tier_win

                    if best_strat_c is not None and best_strat_inliers is not None:
                        c_hint = float(best_strat_c)
                        inliers_for_metric = best_strat_inliers
                        stratified_used = True
                    elif n_cols_cur_tz >= 4 or any(
                        abs(float(c_up[ku]) - c_hint) <= 0.015 and float(cnt_up[ku]) >= 0.70 * max_up and _lat_ok(float(c_up[ku]))
                        for ku in range(len(c_up))
                    ):
                        stratified_used = True

            inliers_base = inliers_for_metric[np.abs(inliers_for_metric - c_hint) <= (0.028 if stratified_used else 0.035)]
            base_metric = _irls_huber_1d(inliers_base, c_hint) if len(inliers_base) >= 5 else float(c_hint)

        if not is_inner_l_wall:
            if dir_key not in outer_base_metric or pos_hint >= hint_map.get(dir_key, pos_hint) - 0.05:
                outer_base_metric[dir_key] = float(base_metric)

        parsed_hints.append(
            {
                "n": n,
                "pos_hint": pos_hint,
                "dir_key": dir_key,
                "is_inner_l_wall": is_inner_l_wall,
                "proj": proj,
                "proj_up": proj_up,
                "in_win": in_win,
                "inliers_for_metric": inliers_for_metric,
                "stratified_used": stratified_used,
                "centres": centres,
                "cand_counts": cand_counts,
                "grid": grid,
                "support": support,
                "c_hint": c_hint,
                "cnt_hint": cnt_hint,
                "base_metric": base_metric,
                "s5_proj_wall": s5_proj_wall,
            }
        )

    for item in parsed_hints:
        n = item["n"]
        pos_hint = item["pos_hint"]
        is_inner_l_wall = item["is_inner_l_wall"]
        proj = item["proj"]
        proj_up = item["proj_up"]
        in_win = item["in_win"]
        inliers_for_metric = item["inliers_for_metric"]
        stratified_used = item["stratified_used"]
        centres = item["centres"]
        cand_counts = item["cand_counts"]
        grid = item["grid"]
        support = item["support"]
        c_hint = item["c_hint"]
        cnt_hint = item["cnt_hint"]
        s5_proj_wall = item["s5_proj_wall"]

        if not allow_inner_without_s5 and is_inner_l_wall:
            ref_s5_pos = c_hint if len(centres) > 0 else pos_hint
            n_s5_inner = (
                int(np.count_nonzero(np.abs(s5_proj_wall - ref_s5_pos) <= 0.04))
                if s5_proj_wall is not None and len(s5_proj_wall) > 0
                else 0
            )
            if n_s5_inner < 8:
                walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_hint, source="vggt_hint"))
                continue

        if len(centres) == 0:
            walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_hint, source="vggt_hint"))
            continue

        opp_key = tuple(np.round(-n, 2))
        opp_pos = None if is_inner_l_wall else hint_map.get(opp_key)
        max_p = (
            float(np.percentile(proj, 99.5))
            if len(proj) >= 20
            else (float(np.max(proj)) if len(proj) else 0.0)
        )
        max_p_up = (
            float(np.percentile(proj_up, 99.0))
            if len(proj_up) >= 40
            else max_p
        )

        if opp_pos is not None:
            opp_effective = float(outer_base_metric.get(opp_key, opp_pos))
            vggt_span = float(pos_hint + opp_pos)
        else:
            opp_effective = None
            vggt_span = None

        n_total = max(len(proj), 1)
        n_win = max(len(in_win), 1)
        eff_min_peak = min(float(T2_PEAK_MIN_COUNT), max(5.0, 0.08 * float(n_win)))
        min_struct_support = max(eff_min_peak, 0.025 * n_total, 0.12 * n_win)
        strong_struct_support = max(eff_min_peak, 0.05 * n_total, 0.25 * n_win)

        if opp_effective is not None and vggt_span is not None and not stratified_used:
            structural_candidates = []
            for j in range(len(centres)):
                if (centres[j] - c_hint) < 0.04:
                    continue
                if (centres[j] + opp_effective) > vggt_span + T2_WINDOW_M:
                    continue
                if abs(c_hint - pos_hint) <= 0.04 and centres[j] > pos_hint + 0.04:
                    in_between = (grid >= c_hint) & (grid <= centres[j])
                    valley_min = float(np.min(support[in_between])) if np.any(in_between) else 0.0
                    if valley_min < 0.65 * cnt_hint:
                        continue
                if cand_counts[j] >= min_struct_support and (
                    (opp_pos is not None and cand_counts[j] >= 2.5 * cnt_hint)
                    or (
                        cand_counts[j] >= max(strong_struct_support, 0.85 * cnt_hint)
                        and pos_hint > c_hint + 0.02
                        and (centres[j] + opp_effective) <= vggt_span + 0.12
                    )
                ):
                    structural_candidates.append(j)
            if structural_candidates:
                best_outer = max(structural_candidates, key=lambda j: float(cand_counts[j]))
                c_outer = float(centres[best_outer])
                inliers = in_win[np.abs(in_win - c_outer) <= 0.035]
                pos_metric = _irls_huber_1d(inliers, c_outer)
                walls.append(
                    T2Wall(
                        n=n,
                        pos_hint=pos_hint,
                        pos_metric=pos_metric,
                        source="lidar_peak_structural",
                    )
                )
                continue

        # Occlusion / specular dropout check:
        lidar_dense_at_hint = (
            np.count_nonzero((proj >= pos_hint - 0.05) & (proj <= pos_hint + 0.05)) >= max(int(eff_min_peak), int(0.015 * n_total))
            if len(proj)
            else False
        )
        lidar_dense_up_at_hint = (
            np.count_nonzero((proj_up >= pos_hint - 0.04) & (proj_up <= pos_hint + 0.04)) >= max(20, int(0.015 * len(proj_up)))
            if len(proj_up) >= 40
            else lidar_dense_at_hint
        )
        if (
            opp_pos is not None
            and not stratified_used
            and cnt_hint < strong_struct_support
            and (pos_hint - c_hint) >= 0.05
            and (
                (max_p < pos_hint - 0.015 and not lidar_dense_at_hint)
                or (len(proj_up) >= 40 and max_p_up < pos_hint - 0.025 and not lidar_dense_up_at_hint)
            )
        ):
            walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_hint, source="vggt_hint"))
            continue

        if opp_effective is not None and vggt_span is not None and not stratified_used:
            current_span = float(c_hint + opp_effective)
            span_deficit = vggt_span - current_span
            if (c_hint - pos_hint >= 0.03) and span_deficit <= -0.04:
                inner_candidates = [
                    j
                    for j in range(len(centres))
                    if (c_hint - centres[j] >= 0.02)
                    and (c_hint - centres[j] <= T2_WINDOW_M)
                    and (abs(centres[j] - pos_hint) <= 0.06)
                    and (abs((centres[j] + opp_effective) - vggt_span) <= 0.06)
                    and (cand_counts[j] >= eff_min_peak)
                ]
                if inner_candidates:
                    best_inner = min(
                        inner_candidates,
                        key=lambda j: abs((centres[j] + opp_effective) - vggt_span),
                    )
                    c_inner = float(centres[best_inner])
                    pos_metric = _irls_huber_1d(in_win[np.abs(in_win - c_inner) <= 0.035], c_inner)
                    walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_metric, source="lidar_peak"))
                    continue
                elif cnt_hint < strong_struct_support:
                    pos_metric = min(pos_hint, vggt_span - opp_effective)
                    walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_metric, source="vggt_hint"))
                    continue

        hw_inlier = 0.028 if stratified_used else 0.035
        inliers = inliers_for_metric[np.abs(inliers_for_metric - c_hint) <= hw_inlier]
        pos_metric = _irls_huber_1d(inliers, c_hint) if len(inliers) >= 5 else float(c_hint)
        walls.append(T2Wall(n=n, pos_hint=pos_hint, pos_metric=pos_metric, source="lidar_peak"))

    mask = _clip_mask_for_t2_walls(xy, walls)
    clipped = xy[mask] if len(xy) else xy
    n_fallback = sum(1 for w in walls if w.source == "vggt_hint")
    return T2Result(
        walls=walls,
        clipped_xy=clipped,
        n_fallback_hints=int(n_fallback),
        all_walls_hint=bool(walls) and n_fallback == len(walls),
    )



def _basename(name: object) -> str:
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    return os.path.basename(str(name))


def _camera_center(entry: dict) -> np.ndarray | None:
    if "center" in entry and entry["center"] is not None:
        c = np.asarray(entry["center"], dtype=float).reshape(-1)
        if c.size == 3 and np.all(np.isfinite(c)):
            return c
    ext = np.asarray(entry.get("extrinsic_3x4"), dtype=float)
    if ext.shape == (3, 4) and np.all(np.isfinite(ext)):
        R = ext[:, :3]
        t = ext[:, 3]
        c = -R.T @ t
        if np.all(np.isfinite(c)):
            return c
    return None


def empty_vggt_diag() -> dict:
    return {
        "used": False,
        "skip_reason": None,
        "n_images": 0,
        "n_correspondences": 0,
        "sim3_s": None,
        "sim3_rmse": None,
        "n_walls": 0,
        "n_fallback_hints": 0,
        "all_walls_hint": False,
        "lidar_wall_fusion_applied": False,
    }


def attach_vggt_diagnostics(layout: dict, result: VggtPriorResult) -> None:
    diag = layout.setdefault("diagnostics", {})
    current = diag.get("vggt_prior")
    if not isinstance(current, dict):
        current = empty_vggt_diag()
        diag["vggt_prior"] = current
    if not current.get("used") and result.skip_reason and not current.get("skip_reason"):
        current["skip_reason"] = result.skip_reason


def _match_frames(
    frames: list[dict],
    vio_poses: dict[int, list[float]],
    cam_by: dict[str, dict],
    npz_basenames: set[str] | None = None,
) -> list[dict]:
    """Match VGGT keyframe manifest frames strictly against VIO poses.
    Never falls back to idx - 1 or arbitrary adjacent poses.
    """
    matched = []
    for fr in frames:
        fn = _basename(fr.get("vggt_filename", ""))
        if fn not in cam_by:
            continue
        if npz_basenames and fn not in npz_basenames:
            continue
        center = _camera_center(cam_by[fn])
        if center is None:
            continue

        s_idx = fr.get("source_frame_index")
        if s_idx is None and "source_filename" in fr:
            try:
                s_idx = int(str(fr["source_filename"]).split(".")[0])
            except (ValueError, TypeError):
                s_idx = None

        if s_idx is not None and s_idx in vio_poses:
            t = vio_poses[s_idx]
        elif {"x", "y", "z"}.issubset(fr.keys()):
            t = [float(fr["x"]), float(fr["y"]), float(fr["z"])]
        else:
            # Strictly skip frame if no exact corresponding pose is found; NEVER fallback to idx - 1
            continue

        matched.append({
            "vggt_filename": fn,
            "source_frame_index": s_idx,
            "t_vio": t,
            "center": center,
            "frame": fr,
        })
    return matched


def load_vggt_prior(session_dir: str) -> VggtPriorResult:
    try:
        vggt_dir = os.path.join(session_dir, "vggt")
        man_path = os.path.join(vggt_dir, "keyframe_manifest.json")
        npz_path = os.path.join(vggt_dir, "project_point_cloud.npz")
        cam_path = os.path.join(vggt_dir, "cameras.json")
        clean_candidate = os.path.join(vggt_dir, "project_point_cloud_clean.ply")
        clean_ply_path = clean_candidate if (os.path.isfile(clean_candidate) and os.path.getsize(clean_candidate) > 0) else None
        if not os.path.isfile(man_path) or not os.path.isfile(npz_path):
            return VggtPriorResult(prior=None, skip_reason="missing_artifacts")
        with open(man_path, encoding="utf-8") as f:
            manifest = json.load(f)
        frames = manifest.get("frames") or []
        try:
            npz = np.load(npz_path, allow_pickle=True)
        except Exception:
            return VggtPriorResult(prior=None, skip_reason="invalid_npz")
        if "points" not in npz:
            return VggtPriorResult(prior=None, skip_reason="invalid_npz")
        points = np.asarray(npz["points"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.all(np.isfinite(points)):
            return VggtPriorResult(prior=None, skip_reason="invalid_npz")
        if not os.path.isfile(cam_path):
            return VggtPriorResult(prior=None, skip_reason="missing_poses")
        with open(cam_path, encoding="utf-8") as f:
            cam_doc = json.load(f)
        cam_list = cam_doc.get("cameras") or []
        cam_by = {_basename(c.get("vggt_filename", "")): c for c in cam_list}
        image_names = npz["image_names"] if "image_names" in npz else np.array([])
        npz_basenames = {_basename(n) for n in np.asarray(image_names).tolist()} if len(image_names) else set()

        vio_path = os.path.join(session_dir, "processed_vio.csv")
        vio_poses = {}
        vio_quats = {}
        if (
            manifest.get("pose_source") != "arcore_odometry"
            and os.path.isfile(vio_path)
            and os.path.getsize(vio_path) > 0
        ):
            try:
                vio_df = pd.read_csv(vio_path)
                if {"frame", "x", "y", "z"}.issubset(vio_df.columns):
                    has_q = {"qx", "qy", "qz", "qw"}.issubset(vio_df.columns)
                    for _, r in vio_df.iterrows():
                        f_id = int(r["frame"])
                        vio_poses[f_id] = [float(r["x"]), float(r["y"]), float(r["z"])]
                        if has_q:
                            vio_quats[f_id] = [float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]
            except Exception:
                vio_poses = {}
                vio_quats = {}

        matched = _match_frames(frames, vio_poses, cam_by, npz_basenames)
        if len(matched) < SIM3_MIN_CAMERAS:
            return VggtPriorResult(prior=None, skip_reason="too_few_correspondences")
        names = [m["vggt_filename"] for m in matched]
        t_vio = [m["t_vio"] for m in matched]
        C_vggt = [m["center"] for m in matched]
        conf = np.asarray(npz["confidence"], dtype=float) if "confidence" in npz else None
        R0 = None
        if len(frames) > 0:
            f0 = frames[0]
            s_idx0 = f0.get("source_frame_index")
            if s_idx0 is None and "source_filename" in f0:
                try:
                    s_idx0 = int(str(f0["source_filename"]).split(".")[0])
                except (ValueError, TypeError):
                    s_idx0 = None
            if s_idx0 is not None and s_idx0 in vio_quats:
                try:
                    from scipy.spatial.transform import Rotation
                    R0 = Rotation.from_quat(vio_quats[s_idx0]).as_matrix()
                except Exception:
                    R0 = None
            if R0 is None and "qx" in f0 and "qw" in f0:
                try:
                    from scipy.spatial.transform import Rotation
                    qx = float(f0.get("qx", 0.0))
                    qy = float(f0.get("qy", 0.0))
                    qz = float(f0.get("qz", 0.0))
                    qw = float(f0.get("qw", 1.0))
                    R0 = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                except Exception:
                    R0 = None
            is_z_up_vio = bool(vio_poses) or manifest.get("pose_source") != "arcore_odometry"
            vert_row = 2 if is_z_up_vio else 1
            if (
                R0 is not None
                and cam_doc.get("image_orientation") == "upright"
                and abs(float(R0[vert_row, 0])) > abs(float(R0[vert_row, 1]))
            ):
                R0 = R0 @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        colors = np.asarray(npz["colors"]) if "colors" in npz else None
        imu_h_v = None
        imu_w_v = None
        try:
            from app.services.manhattan_alignment import estimate_vggt_gravity_up
            from app.services.plane_segmentation import align_rotation
            imu_up = estimate_vggt_gravity_up(session_dir)
            if imu_up is not None and len(points) >= 100:
                r_lvl = align_rotation(-imu_up / (np.linalg.norm(imu_up) + 1e-9))
                pv = points @ r_lvl.T
                for ax in (0, 1):
                    info_ax = estimate_manhattan_angle_bbox_sharpness(pv[:, [ax, 2]])
                    ang_a = float(info_ax.get("angle_deg", 0.0))
                    if abs(ang_a) >= 45.0:
                        ang_a = ang_a - 90.0 if ang_a > 0 else ang_a + 90.0
                    if abs(ang_a) <= 15.0 and float(info_ax.get("bbox_area_improvement", 0.0)) >= 0.02:
                        rad = np.radians(ang_a)
                        ca, sa = float(np.cos(rad)), float(np.sin(rad))
                        r_a = (
                            np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]], dtype=float)
                            if ax == 0
                            else np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=float)
                        )
                        pv = pv @ r_a.T
                z05, z995 = np.percentile(pv[:, 2], [0.5, 99.5])
                imu_h_v = float(z995 - z05)
                info_xy = estimate_manhattan_angle_bbox_sharpness(pv[:, :2])
                ang_xy = np.radians(float(info_xy.get("angle_deg", 0.0)))
                cxy, sxy = float(np.cos(ang_xy)), float(np.sin(ang_xy))
                pv_xy = pv[:, :2] @ np.array([[cxy, -sxy], [sxy, cxy]], dtype=float).T
                wx = float(np.percentile(pv_xy[:, 0], 99.5) - np.percentile(pv_xy[:, 0], 0.5))
                wy = float(np.percentile(pv_xy[:, 1], 99.5) - np.percentile(pv_xy[:, 1], 0.5))
                imu_w_v = float(max(wx, wy))
        except Exception:
            imu_h_v = None
            imu_w_v = None

        fidx = np.asarray(npz["frame_indices"], dtype=np.int32) if "frame_indices" in npz else None
        prior = VggtPrior(
            vggt_filenames=names,
            t_vio=np.asarray(t_vio, dtype=float),
            C_vggt=np.asarray(C_vggt, dtype=float),
            points=points,
            confidence=conf,
            frame="vggt_prediction",
            R0=R0,
            colors=colors,
            clean_ply_path=clean_ply_path,
            imu_leveled_h_vggt=imu_h_v,
            imu_leveled_w_vggt=imu_w_v,
            frame_indices=fidx,
        )
        return VggtPriorResult(prior=prior, skip_reason=None)
    except Exception:
        logger.exception("load_vggt_prior failed")
        return VggtPriorResult(prior=None, skip_reason="exception")





def _hints_from_ring(xy: np.ndarray) -> list[WallHint]:
    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    if _signed_area(pts) < 0.0:
        pts = pts[::-1]
    hints: list[WallHint] = []
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        tang = p1 - p0
        nxy = np.array([tang[1], -tang[0]], dtype=float)
        nrm = float(np.linalg.norm(nxy))
        if nrm < 1e-9:
            continue
        nxy = nxy / nrm
        mid = 0.5 * (p0 + p1)
        hints.append(WallHint(n=nxy, pos_hint=float(nxy @ mid), p0=p0, p1=p1))
    return hints


def _validate_hints(hints: list[WallHint]) -> WallAxesResult:
    if len(hints) < 4:
        return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    if len(hints) not in (4, 6):
        return WallAxesResult(hints=None, skip_reason="unsupported_shape")
    ring = np.stack([h.p0 for h in hints])
    area = abs(_signed_area(ring))
    if area < VGGT_MIN_POLYGON_AREA_M2:
        return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    try:
        from shapely.geometry import Polygon as ShapelyPolygon
        poly = ShapelyPolygon(ring)
        if not poly.is_valid or (hasattr(poly, "is_simple") and not poly.is_simple):
            return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    except Exception:
        return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    return WallAxesResult(hints=hints, skip_reason=None)


def _bounding_box_percentiles(xy: np.ndarray) -> tuple[float, float, float, float]:
    if len(xy) >= 50:
        xmin, xmax = [float(v) for v in np.percentile(xy[:, 0], [0.50, 99.50])]
        ymin, ymax = [float(v) for v in np.percentile(xy[:, 1], [0.50, 99.50])]
    else:
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
    return xmin, ymin, xmax, ymax


def _deskew_tilted_wall_axes(
    kept: np.ndarray,
    z_lo: float,
    z_hi: float,
) -> np.ndarray:
    """Level parallel 3D vertical tilt of opposing walls using a strictly rigid 3D rotation R in SO(3).

    Preserves all pairwise 3D Euclidean distances (no non-rigid shear distortion).
    """
    if len(kept) < 400 or (z_hi - z_lo) < 0.80:
        return kept
    min_slice_pts = max(50, min(2000, len(kept) // 25))

    c_3d = np.mean(kept, axis=0)
    R_total = np.eye(3, dtype=float)
    any_rotated = False
    work = kept
    for _pass in range(3):
        z_p12 = float(np.percentile(work[:, 2], 12.0))
        z_p88 = float(np.percentile(work[:, 2], 88.0))
        z_start = max(z_lo, z_p12)
        z_stop = min(z_hi - 0.15, z_p88 - 0.15)
        if z_stop <= z_start + 0.30:
            z_start, z_stop = z_lo, z_hi - 0.20

        zs: list[float] = []
        los: tuple[list[float], list[float]] = ([], [])
        his: tuple[list[float], list[float]] = ([], [])
        for z0 in np.arange(z_start, z_stop, 0.12):
            sl = work[(work[:, 2] >= z0) & (work[:, 2] < z0 + 0.20)]
            if len(sl) >= min_slice_pts:
                b = _bounding_box_percentiles(sl[:, :2])
                zs.append(float(z0 + 0.10))
                los[0].append(float(b[0]))
                his[0].append(float(b[2]))
                los[1].append(float(b[1]))
                his[1].append(float(b[3]))
        if len(zs) < 4:
            break

        z_arr_all = np.asarray(zs, dtype=float)
        k_vec = np.zeros(2, dtype=float)
        min_k = 0.035
        for ax in (0, 1):
            lo_all = np.asarray(los[ax], dtype=float)
            hi_all = np.asarray(his[ax], dtype=float)
            spans = hi_all - lo_all
            med_span = float(np.median(spans))
            full_mask = np.abs(spans - med_span) <= max(0.04, 0.04 * med_span)
            if int(np.count_nonzero(full_mask)) >= 4:
                z_arr = z_arr_all[full_mask]
                lo_arr = lo_all[full_mask]
                hi_arr = hi_all[full_mask]
            else:
                z_arr = z_arr_all
                lo_arr = lo_all
                hi_arr = hi_all
            p_lo = np.polyfit(z_arr, lo_arr, 1)
            p_hi = np.polyfit(z_arr, hi_arr, 1)
            k_lo = float(p_lo[0])
            k_hi = float(p_hi[0])
            rmse_lo = float(np.sqrt(np.mean((lo_arr - np.polyval(p_lo, z_arr)) ** 2)))
            rmse_hi = float(np.sqrt(np.mean((hi_arr - np.polyval(p_hi, z_arr)) ** 2)))
            if (
                k_lo * k_hi > 0.0
                and min(abs(k_lo), abs(k_hi)) >= min_k
                and abs(k_lo - k_hi) <= 0.12
                and max(rmse_lo, rmse_hi) <= 0.05
            ):
                k_vec[ax] = 0.5 * (k_lo + k_hi)

        if float(np.linalg.norm(k_vec)) < 1e-9:
            break

        # Exact axis-symmetric minimal-angle SO(3) rotation mapping tilted axis (kx, ky, 1) -> (0, 0, 1)
        u_vec = np.array([k_vec[0], k_vec[1], 1.0], dtype=float)
        u_vec /= float(np.linalg.norm(u_vec))
        ux, uy, uz = float(u_vec[0]), float(u_vec[1]), float(u_vec[2])
        denom = max(1.0 + uz, 1e-9)
        R_step = np.array(
            [
                [1.0 - (ux * ux) / denom, -(ux * uy) / denom, -ux],
                [-(ux * uy) / denom, 1.0 - (uy * uy) / denom, -uy],
                [ux, uy, uz],
            ],
            dtype=float,
        )
        R_total = R_step @ R_total
        work = (kept - c_3d) @ R_total.T + c_3d
        any_rotated = True

    return work if any_rotated else kept


def _level_diagonal_3d_tilt(
    pts: np.ndarray,
    *,
    lidar_xy: np.ndarray | None = None,
    unchoked_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float] | None:
    """Level a 3D-tilted VGGT point cloud when initial camera orientation has both diagonal yaw and pitch."""
    if len(pts) < 400:
        return None
    info_xy = estimate_manhattan_angle_bbox_sharpness(pts[:, :2])
    ang_xy = float(info_xy.get("angle_deg", 0.0))
    impr_xy = float(info_xy.get("bbox_area_improvement", 0.0))
    if abs(ang_xy) < 25.0 or impr_xy < 0.15:
        return None

    th = np.radians(ang_xy - 90.0 if ang_xy >= 0.0 else ang_xy + 90.0)
    c_th, s_th = float(np.cos(th)), float(np.sin(th))
    R1 = np.array([[c_th, -s_th, 0.0], [s_th, c_th, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    c_3d = np.median(pts, axis=0)
    p1 = (pts - c_3d) @ R1.T + c_3d

    info_xz = estimate_manhattan_angle_bbox_sharpness(p1[:, [0, 2]])
    ang_xz = float(info_xz.get("angle_deg", 0.0))
    impr_xz = float(info_xz.get("bbox_area_improvement", 0.0))
    if abs(ang_xz) >= 20.0 and impr_xz >= 0.15:
        pitch_ax = 0
        ang_p = ang_xz
    else:
        info_yz = estimate_manhattan_angle_bbox_sharpness(p1[:, [1, 2]])
        ang_yz = float(info_yz.get("angle_deg", 0.0))
        impr_yz = float(info_yz.get("bbox_area_improvement", 0.0))
        if abs(ang_yz) >= 20.0 and impr_yz >= 0.15:
            pitch_ax = 1
            ang_p = ang_yz
        else:
            return None

    ph = np.radians(ang_p - 90.0 if ang_p >= 0.0 else ang_p + 90.0)
    c_ph, s_ph = float(np.cos(ph)), float(np.sin(ph))
    if pitch_ax == 0:
        R2 = np.array([[c_ph, 0.0, -s_ph], [0.0, 1.0, 0.0], [s_ph, 0.0, c_ph]], dtype=float)
    else:
        R2 = np.array([[1.0, 0.0, 0.0], [0.0, c_ph, -s_ph], [0.0, s_ph, c_ph]], dtype=float)
    p2 = (p1 - c_3d) @ R2.T + c_3d
    p2[:, 2] -= float(np.percentile(p2[:, 2], 0.5))
    z_top = float(round(np.percentile(p2[:, 2], 99.5), 3))
    band2 = p2[(p2[:, 2] >= 0.20) & (p2[:, 2] <= max(0.50, z_top - 0.15))]
    if len(band2) >= 400:
        info_res = estimate_manhattan_angle_bbox_sharpness(band2[:, :2])
        ang_res = float(info_res.get("angle_deg", 0.0))
        if 0.5 <= abs(ang_res) <= 6.0 and float(info_res.get("bbox_area_improvement", 0.0)) >= 0.01:
            rad_res = np.radians(ang_res)
            cr, sr = float(np.cos(rad_res)), float(np.sin(rad_res))
            R_res = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            p2 = (p2 - c_3d) @ R_res.T + c_3d

    k_eff = float(np.tan(0.5 * abs(ph)))
    ortho_ax = 1 - pitch_ax
    if (
        lidar_xy is not None
        and len(lidar_xy) >= 50
        and unchoked_xy is not None
        and len(unchoked_xy) >= 50
    ):
        l_xy = np.asarray(lidar_xy, dtype=float)[:, :2]
        u_xy = np.asarray(unchoked_xy, dtype=float)[:, :2]
        p2[:, ortho_ax] += float(np.median(l_xy[:, ortho_ax]) - np.median(u_xy[:, ortho_ax]))

    return p2, z_top, k_eff


def _strip_unsupported_ceiling_overhang(
    pts_3d: np.ndarray,
    *,
    z_span_min: float = 0.80,
) -> np.ndarray:
    """Strip upper horizontal ceiling-overhang slabs unsupported by mid-body walls."""
    if pts_3d is None:
        return pts_3d
    pts = np.asarray(pts_3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 400:
        return pts_3d
    finite_mask = np.all(np.isfinite(pts[:, :3]), axis=1)
    if int(np.count_nonzero(finite_mask)) < 400:
        return pts_3d

    pts_fin = pts[finite_mask]
    z01, z99 = [float(v) for v in np.percentile(pts_fin[:, 2], [1.0, 99.0])]
    z_span = float(z99 - z01)
    if not np.isfinite(z_span) or z_span < float(z_span_min):
        return pts_3d

    zn = (pts[:, 2] - z01) / z_span
    mid_mask = finite_mask & (zn >= 0.18) & (zn < 0.70)
    if int(np.count_nonzero(mid_mask)) < 20:
        return pts_3d
    up_eval_mask = finite_mask & (zn >= 0.70)
    up_strip_mask = finite_mask & (zn >= 0.72)
    if not np.any(up_strip_mask):
        return pts_3d

    xy_grid = pts[:, :2]
    if int(np.count_nonzero(mid_mask)) >= 50:
        info_ov = estimate_manhattan_angle_bbox_sharpness(pts[mid_mask, :2])
        ang_ov = float(info_ov.get("angle_deg", 0.0))
        if bool(info_ov.get("applied", False)) and abs(ang_ov) >= 2.0:
            th_ov = math.radians(ang_ov)
            c_ov_r, s_ov_r = math.cos(th_ov), math.sin(th_ov)
            R_ov = np.array([[c_ov_r, -s_ov_r], [s_ov_r, c_ov_r]], dtype=float)
            xy_grid = pts[:, :2] @ R_ov.T
    xy_fin = xy_grid[finite_mask]
    x0 = float(np.min(xy_fin[:, 0]))
    y0 = float(np.min(xy_fin[:, 1]))
    dx = float(np.ptp(xy_fin[:, 0]))
    dy = float(np.ptp(xy_fin[:, 1]))
    L_diag = float(np.hypot(dx, dy))
    c_ov = max(0.05, 0.02 * L_diag)
    nx = max(1, int(np.floor(dx / c_ov)) + 1)
    ny = max(1, int(np.floor(dy / c_ov)) + 1)

    ix = np.clip(np.floor((xy_grid[:, 0] - x0) / c_ov).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((xy_grid[:, 1] - y0) / c_ov).astype(np.int32), 0, ny - 1)

    occ_mid = np.zeros((ny, nx), dtype=np.uint8)
    occ_mid[iy[mid_mask], ix[mid_mask]] = 1
    occ_mid_dil = cv2.dilate(occ_mid, np.ones((3, 3), dtype=np.uint8), iterations=1)

    up_cell_id = iy[up_eval_mask].astype(np.int64) * nx + ix[up_eval_mask].astype(np.int64)
    z_up = pts[up_eval_mask, 2]
    order = np.lexsort((z_up, up_cell_id))
    cell_sorted = up_cell_id[order]
    z_sorted = z_up[order]
    u_cells, u_start, u_counts = np.unique(cell_sorted, return_index=True, return_counts=True)

    pos10 = 0.10 * (u_counts - 1)
    i10_lo = np.floor(pos10).astype(np.int64)
    i10_hi = np.minimum(i10_lo + 1, u_counts - 1)
    f10 = pos10 - i10_lo
    q10 = (1.0 - f10) * z_sorted[u_start + i10_lo] + f10 * z_sorted[u_start + i10_hi]
    q10_zn = (q10 - z01) / z_span

    pos25 = 0.25 * (u_counts - 1)
    i25_lo = np.floor(pos25).astype(np.int64)
    i25_hi = np.minimum(i25_lo + 1, u_counts - 1)
    f25 = pos25 - i25_lo
    q25 = (1.0 - f25) * z_sorted[u_start + i25_lo] + f25 * z_sorted[u_start + i25_hi]

    pos75 = 0.75 * (u_counts - 1)
    i75_lo = np.floor(pos75).astype(np.int64)
    i75_hi = np.minimum(i75_lo + 1, u_counts - 1)
    f75 = pos75 - i75_lo
    q75 = (1.0 - f75) * z_sorted[u_start + i75_lo] + f75 * z_sorted[u_start + i75_hi]
    u_iqr = q75 - q25

    slab_grid = np.zeros((ny, nx), dtype=bool)
    is_thin_slab = u_iqr < min(0.065 * z_span, 0.13)
    is_crown_fringe = (q10_zn >= 0.82) & (u_iqr < min(0.11 * z_span, 0.22))
    slab_grid[u_cells // nx, u_cells % nx] = is_thin_slab | is_crown_fringe

    strip_mask = up_strip_mask & (occ_mid_dil[iy, ix] == 0) & slab_grid[iy, ix]
    if not np.any(strip_mask):
        return pts_3d
    kept_out = pts_3d[~strip_mask] if isinstance(pts_3d, np.ndarray) else pts[~strip_mask]
    if len(kept_out) < 200:
        return pts_3d
    return kept_out


def _snap_l_ring_outer_bounds(lxy_raw: np.ndarray, xy_for_bbox: np.ndarray) -> np.ndarray | None:
    """Snap outer vertices of a 6-vertex orthogonal L-ring within 0.08 m to empirical bounds."""
    ring = np.asarray(lxy_raw, dtype=float).copy()
    if len(ring) == 6 and len(xy_for_bbox) > 0:
        diffs = np.roll(ring, -1, axis=0) - ring
        lens = np.hypot(diffs[:, 0], diffs[:, 1])
        is_axis_aligned = bool(
            np.all(np.minimum(np.abs(diffs[:, 0]), np.abs(diffs[:, 1])) <= 1e-3 * np.maximum(lens, 1e-9))
        )
        if not is_axis_aligned and float(np.max(lens)) > 1e-6:
            i_max = int(np.argmax(lens))
            e0 = diffs[i_max] / float(lens[i_max])
            e1 = np.array([-e0[1], e0[0]], dtype=float)
            B = np.column_stack([e0, e1])
            ring_u = ring @ B
            bbox_u = np.asarray(xy_for_bbox, dtype=float)[:, :2] @ B
            xmin, ymin, xmax, ymax = _bounding_box_percentiles(bbox_u)
            l_xmin, l_ymin = ring_u.min(axis=0)
            l_xmax, l_ymax = ring_u.max(axis=0)
            if abs(l_xmin - xmin) <= 0.08:
                ring_u[np.isclose(ring_u[:, 0], l_xmin, atol=0.02), 0] = xmin
            if abs(l_xmax - xmax) <= 0.08:
                ring_u[np.isclose(ring_u[:, 0], l_xmax, atol=0.02), 0] = xmax
            if abs(l_ymin - ymin) <= 0.08:
                ring_u[np.isclose(ring_u[:, 1], l_ymin, atol=0.02), 1] = ymin
            if abs(l_ymax - ymax) <= 0.08:
                ring_u[np.isclose(ring_u[:, 1], l_ymax, atol=0.02), 1] = ymax
            closed_u = close_orthogonal_polygon(ring_u)
            return None if closed_u is None else (closed_u @ B.T)

        xmin, ymin, xmax, ymax = _bounding_box_percentiles(xy_for_bbox)
        l_xmin, l_ymin = ring.min(axis=0)
        l_xmax, l_ymax = ring.max(axis=0)
        if abs(l_xmin - xmin) <= 0.08:
            ring[np.isclose(ring[:, 0], l_xmin, atol=0.02), 0] = xmin
        if abs(l_xmax - xmax) <= 0.08:
            ring[np.isclose(ring[:, 0], l_xmax, atol=0.02), 0] = xmax
        if abs(l_ymin - ymin) <= 0.08:
            ring[np.isclose(ring[:, 1], l_ymin, atol=0.02), 1] = ymin
        if abs(l_ymax - ymax) <= 0.08:
            ring[np.isclose(ring[:, 1], l_ymax, atol=0.02), 1] = ymax
    return close_orthogonal_polygon(ring)


def extract_vggt_wall_axes(
    points_occ: np.ndarray,
    height_m: float,
    trajectory: np.ndarray | None = None,
    *,
    lidar_xy: np.ndarray | None = None,
    unchoked_xy: np.ndarray | None = None,
) -> WallAxesResult:
    pts = np.asarray(points_occ, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        return WallAxesResult(hints=None, skip_reason="degenerate_polygon")
    z_lo = 0.20
    z_hi = max(0.50, float(height_m) - 0.20)
    band_pts = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
    band = band_pts if len(band_pts) >= 10 else pts
    kept = keep_largest_occupancy_component(band, trajectory=trajectory)
    if len(kept) == 0:
        kept = band
    kept_deskewed = _deskew_tilted_wall_axes(kept, z_lo=z_lo, z_hi=z_hi)
    has_deskew_tilt = kept_deskewed is not kept
    leveled_height_m: float | None = None
    if len(kept) >= 400:
        b_k = _bounding_box_percentiles(kept[:, :2])
        span_kx = b_k[2] - b_k[0]
        span_ky = b_k[3] - b_k[1]
        min_tilt_span_m = 0.85 * float(height_m)
        if kept_deskewed is kept and min(span_kx, span_ky) >= 0.80 * float(height_m) and max(span_kx, span_ky) >= min_tilt_span_m:
            info_k = estimate_manhattan_angle_bbox_sharpness(kept[:, :2])
            if (
                abs(float(info_k.get("angle_deg", 0.0))) >= 30.0
                and float(info_k.get("bbox_area_improvement", 0.0))
                >= (0.20 if min(span_kx, span_ky) >= 0.85 * max(span_kx, span_ky) else 0.15)
            ):
                leveled = _level_diagonal_3d_tilt(
                    pts, lidar_xy=lidar_xy, unchoked_xy=unchoked_xy
                )
                if leveled is not None:
                    pts, leveled_height_m, _ = leveled
                    z_hi = max(0.50, float(max(height_m, leveled_height_m)) - 0.20)
                    band_pts = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
                    kept_deskewed = band_pts if len(band_pts) >= 10 else pts
    kept = kept_deskewed
    xy = kept[:, :2]

    fill = filled_bbox_fill_ratio(xy)
    occupied, x_min, y_min, res, w, h = _raster_u8(xy)
    ratio_door, _, _ = _filled_bbox_ratio(occupied, DOORWAY_BRIDGE_M, res)
    if ratio_door < MIN_L_SHAPE_FILL_RATIO and (fill < 0.35 or leveled_height_m is not None):
        wide_bridge_m = min(1.05, 0.70 * min(w * res, h * res))
        if wide_bridge_m > DOORWAY_BRIDGE_M and (
            leveled_height_m is not None
            or fit_missing_corner_l_shape(
                kept, allow_tilted_notch=has_deskew_tilt
            )
            is not None
        ):
            ratio_door = max(ratio_door, _filled_bbox_ratio(occupied, wide_bridge_m, res)[0])

    if fill < MIN_L_SHAPE_FILL_RATIO and ratio_door < MIN_L_SHAPE_FILL_RATIO:
        if trajectory is None:
            return WallAxesResult(hints=None, skip_reason="unsupported_shape", leveled_height_m=leveled_height_m)

    # Prune doorway/corridor profile tails on supported shapes
    if len(xy) >= 20:
        occupied_raw, x_min_raw, y_min_raw, res_raw, w_raw, h_raw = _raster_u8(xy)
        supp_raw = (occupied_raw > 0).astype(np.uint8) * 255
        pre_span = [float(xy[:, 0].max() - xy[:, 0].min()), float(xy[:, 1].max() - xy[:, 1].min())]
        clip_inf = {
            "doorway_choke_applied": False,
            "pre_choke_bbox_m": pre_span,
            "post_choke_bbox_m": pre_span,
            "kernel_px": 0,
            "bridge_px": 0,
            "cavity_area_m2": float(pre_span[0] * pre_span[1]),
            "discarded_cavity_ratio": 0.0,
            "choke_guard_reason": None,
        }
        clipped_kept, clip_out = _clip_doorway_profile_tails(
            kept, supp_raw, x_min_raw, y_min_raw, res_raw, w_raw, h_raw, clip_inf, trajectory=trajectory
        )
        if clip_out.get("doorway_choke_applied") and len(clipped_kept) >= 10:
            post = clip_out.get("post_choke_bbox_m", pre_span)
            long_ax = 1 if pre_span[1] >= pre_span[0] else 0
            short_ax = 1 - long_ax
            keep_mask = np.ones(len(kept), dtype=bool)
            min_clip_span_m = 2.0 * DOORWAY_BRIDGE_M + 0.10
            allow_long_clip = not (
                pre_span[long_ax] >= min_clip_span_m
                and post[long_ax] < min_clip_span_m
                and not (
                    post[long_ax] >= 0.55 * pre_span[long_ax]
                    and post[long_ax] >= 0.70 * post[short_ax]
                    and post[short_ax] >= min_clip_span_m
                    and trajectory is not None
                    and len(trajectory) > 0
                )
            )
            if allow_long_clip:
                keep_mask &= (kept[:, long_ax] >= clipped_kept[:, long_ax].min()) & (kept[:, long_ax] <= clipped_kept[:, long_ax].max())
            if post[short_ax] >= 0.65 * pre_span[short_ax]:
                keep_mask &= (kept[:, short_ax] >= clipped_kept[:, short_ax].min()) & (kept[:, short_ax] <= clipped_kept[:, short_ax].max())
            kept = kept[keep_mask]
            xy = kept[:, :2]
            fill = filled_bbox_fill_ratio(xy)
            occupied, x_min, y_min, res, w, h = _raster_u8(xy)
            ratio_door, _, _ = _filled_bbox_ratio(occupied, DOORWAY_BRIDGE_M, res)

    xy_for_bbox = xy

    z_span_kept = (
        float(np.percentile(kept[:, 2], 99.0) - np.percentile(kept[:, 2], 1.0))
        if (kept.ndim == 2 and kept.shape[1] >= 3 and len(kept) >= 400)
        else 0.0
    )
    is_genuine_3d = bool(
        kept.ndim == 2
        and kept.shape[1] >= 3
        and len(kept) >= 400
        and np.isfinite(z_span_kept)
        and z_span_kept >= 0.80
    )
    pts_struct_v = kept
    kept_struct_v = kept
    fg_v = np.empty((0, 3), dtype=float)
    sep_v: dict = {}
    if is_genuine_3d:
        # Lazy local import avoids circular import since plane_segmentation imports vggt_prior at module level.
        from app.services.plane_segmentation import (
            _layout_from_forced_l_walls,
            extract_pure_lidar_topology_walls,
            separate_foreground_fixtures_from_walls,
        )

        kept_ov = _strip_unsupported_ceiling_overhang(kept)
        pts_struct_v, fg_v, sep_v = separate_foreground_fixtures_from_walls(
            kept_ov, float(height_m), project_to_backing_walls=False
        )
        if len(pts_struct_v) < 200:
            pts_struct_v = kept_ov
            fg_v = np.empty((0, 3), dtype=float)
            sep_v = {}
        pts_struct_v = _strip_unsupported_ceiling_overhang(pts_struct_v)
        kept_struct_v = pts_struct_v

    l_res = fit_missing_corner_l_shape(
        kept, return_info=True, allow_tilted_notch=has_deskew_tilt
    )
    if l_res is not None:
        lxy_raw = np.asarray(l_res[0] if isinstance(l_res, tuple) else l_res, dtype=float)
        lxy = _snap_l_ring_outer_bounds(lxy_raw, xy_for_bbox)
        if lxy is not None and len(lxy) == 6:
            res = _validate_hints(_hints_from_ring(lxy))
            if res.hints is not None:
                res.leveled_height_m = leveled_height_m
                res.deskewed_structural_pts = kept_struct_v
                res.l_source_mode = "2d_occ"
                return res

    if is_genuine_3d:
        wb_v = slice_wall_band(pts_struct_v, float(height_m))
        if len(wb_v) < 200:
            wb_v = kept_struct_v
        traj_ref = (
            np.asarray(trajectory, dtype=float)
            if (trajectory is not None and len(trajectory) > 0)
            else np.median(kept[:, :2], axis=0, keepdims=True)
        )
        pw_vggt = extract_pure_lidar_topology_walls(
            pts_struct_v,
            wb_v,
            traj_ref,
            float(height_m),
            z_split=sep_v.get("z_split"),
            foreground_fixture_pts=fg_v if len(fg_v) > 0 else None,
        )
        if pw_vggt is not None and len(pw_vggt) == 6:
            l_layout_v = _layout_from_forced_l_walls(pw_vggt, float(height_m))
            verts_v = l_layout_v.get("vertices", {}) if isinstance(l_layout_v, dict) else {}
            if len(verts_v) == 6:
                ring_v = np.array([verts_v[f"v{i}"] for i in range(6)], dtype=float)
                lxy_v = _snap_l_ring_outer_bounds(ring_v, xy_for_bbox)
                if lxy_v is not None and len(lxy_v) == 6:
                    res = _validate_hints(_hints_from_ring(lxy_v))
                    if res.hints is not None:
                        res.leveled_height_m = leveled_height_m
                        res.deskewed_structural_pts = kept_struct_v
                        res.l_source_mode = "3d_mdl_fallback"
                        return res

    if fill >= BBOX_FILL_RATIO_THRESHOLD or ratio_door >= BBOX_FILL_RATIO_THRESHOLD:
        xmin, ymin, xmax, ymax = _bounding_box_percentiles(xy_for_bbox)
        ring = np.array(
            [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float
        )
        res = _validate_hints(_hints_from_ring(ring))
        res.leveled_height_m = leveled_height_m
        res.deskewed_structural_pts = kept_struct_v
        return res

    span = xy_for_bbox.max(axis=0) - xy_for_bbox.min(axis=0)
    if span[0] >= 0.5 and span[1] >= 0.5 and (fill >= 0.25 or ratio_door >= 0.25):
        xmin, ymin, xmax, ymax = _bounding_box_percentiles(xy_for_bbox)
        ring = np.array(
            [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float
        )
        res = _validate_hints(_hints_from_ring(ring))
        if res.hints is not None:
            res.leveled_height_m = leveled_height_m
            res.deskewed_structural_pts = kept_struct_v
            return res

    return WallAxesResult(hints=None, skip_reason="unsupported_shape", leveled_height_m=leveled_height_m)

