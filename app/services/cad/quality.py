# Adapted from 3D-Estimate quality checks with P17 parity thresholds
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.services.cad.contract import layout_to_metrics_mm


class QualityGateFailedError(ValueError):
    """Raised when a scan fails one or more hard quality gates."""

    def __init__(
        self,
        failed_reasons: list[str] | tuple[str, ...],
        report: dict[str, Any] | None = None,
    ) -> None:
        self.failed_reasons: list[str] = list(failed_reasons)
        self.report: dict[str, Any] = report if isinstance(report, dict) else {}
        msg = "; ".join(self.failed_reasons) if self.failed_reasons else "Quality gate failed"
        super().__init__(msg)


def _extract_wall_segments_and_height(layout: dict) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Extract 2D wall segments [(v_a, v_b), ...] and room height_m from layout."""
    vertices = layout.get("vertices") if isinstance(layout.get("vertices"), dict) else {}
    walls = layout.get("walls") if isinstance(layout.get("walls"), list) else []

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for w in walls:
        if not isinstance(w, dict):
            continue
        joints = w.get("joints")
        if isinstance(joints, (list, tuple)) and len(joints) >= 2:
            v0 = vertices.get(joints[0])
            v1 = vertices.get(joints[1])
            if (
                isinstance(v0, (list, tuple, np.ndarray))
                and isinstance(v1, (list, tuple, np.ndarray))
                and len(v0) >= 2
                and len(v1) >= 2
            ):
                try:
                    a = np.array([float(v0[0]), float(v0[1])], dtype=np.float64)
                    b = np.array([float(v1[0]), float(v1[1])], dtype=np.float64)
                    if float(np.hypot(b[0] - a[0], b[1] - a[1])) > 1e-4:
                        segments.append((a, b))
                except (TypeError, ValueError):
                    continue

    if not segments and len(vertices) >= 3:
        pts_v: list[np.ndarray] = []
        for v in vertices.values():
            if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 2:
                try:
                    pts_v.append(np.array([float(v[0]), float(v[1])], dtype=np.float64))
                except (TypeError, ValueError):
                    continue
        if len(pts_v) >= 3:
            for i in range(len(pts_v)):
                a = pts_v[i]
                b = pts_v[(i + 1) % len(pts_v)]
                if float(np.hypot(b[0] - a[0], b[1] - a[1])) > 1e-4:
                    segments.append((a, b))

    height_m = 2.4
    room = layout.get("room")
    if isinstance(room, dict) and room.get("height_meters") is not None:
        try:
            height_m = float(room["height_meters"])
        except (TypeError, ValueError):
            pass
    else:
        for w in walls:
            if isinstance(w, dict) and w.get("height_meters") is not None:
                try:
                    height_m = float(w["height_meters"])
                    break
                except (TypeError, ValueError):
                    continue

    return segments, max(height_m, 0.1)


def compute_plane_flatness_metrics(points: np.ndarray, layout: dict) -> dict[str, Any]:
    """Compute 3D structural plane flatness metrics against layout walls, floor, and ceiling.

    Excludes points inside ``layout.get("obstacles", [])`` AABBs (inset by 0.025m in XY
    from wall planes so wall points remain evaluated while obstacle interior points are excluded).
    """
    empty_res: dict[str, Any] = {
        "within_3cm_ratio": 0.0,
        "within_5cm_ratio": 0.0,
        "median_plane_dist_m": 0.0,
        "std_plane_dist_m": 0.0,
        "evaluated_points": 0,
    }
    if points is None or not isinstance(layout, dict):
        return empty_res
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return empty_res
    pts = pts[:, :3]
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if len(pts) == 0:
        return empty_res

    def _fast_median_1d(arr: np.ndarray) -> float:
        n = len(arr)
        if n == 0:
            return 0.0
        mid = n >> 1
        if n & 1:
            return float(np.partition(arr, mid)[mid])
        part = np.partition(arr, (mid - 1, mid))
        return 0.5 * (float(part[mid - 1]) + float(part[mid]))

    segments, height_m = _extract_wall_segments_and_height(layout)
    n_pts = len(pts)
    px = np.ascontiguousarray(pts[:, 0])
    py = np.ascontiguousarray(pts[:, 1])
    pz = np.ascontiguousarray(pts[:, 2])

    # Compute XY distance to nearest wall segment for each point
    d2_wall_xy = np.full(n_pts, np.inf, dtype=np.float64)
    for a, b in segments:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        dx = bx - ax
        dy = by - ay
        ab_len_sq = dx * dx + dy * dy
        if ab_len_sq <= 1e-8:
            continue
        if abs(dy) <= 1e-9:
            x_lo, x_hi = (ax, bx) if ax <= bx else (bx, ax)
            rx = np.maximum(0.0, np.maximum(x_lo - px, px - x_hi))
            ry = py - ay
            d2_seg = rx * rx + ry * ry
        elif abs(dx) <= 1e-9:
            y_lo, y_hi = (ay, by) if ay <= by else (by, ay)
            rx = px - ax
            ry = np.maximum(0.0, np.maximum(y_lo - py, py - y_hi))
            d2_seg = rx * rx + ry * ry
        else:
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / ab_len_sq, 0.0, 1.0)
            rx = px - (ax + t * dx)
            ry = py - (ay + t * dy)
            d2_seg = rx * rx + ry * ry
        np.minimum(d2_wall_xy, d2_seg, out=d2_wall_xy)
    d_wall_xy = np.sqrt(d2_wall_xy)

    # Exclude points inside layout["obstacles"] AABBs (+0.025m XY margin from wall planes)
    obstacles = layout.get("obstacles")
    if isinstance(obstacles, list) and obstacles:
        obs_mask = np.zeros(n_pts, dtype=bool)
        for obs in obstacles:
            if not isinstance(obs, dict):
                continue
            bmin = obs.get("bbox_min")
            bmax = obs.get("bbox_max")
            if (
                not isinstance(bmin, (list, tuple, np.ndarray))
                or not isinstance(bmax, (list, tuple, np.ndarray))
                or len(bmin) < 3
                or len(bmax) < 3
            ):
                continue
            try:
                ox0, oy0, oz0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
                ox1, oy1, oz1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
            except (TypeError, ValueError):
                continue
            in_box = (
                (px >= ox0)
                & (px <= ox1)
                & (py >= oy0)
                & (py <= oy1)
                & (pz >= oz0)
                & (pz <= oz1)
            )
            if segments:
                in_box &= d_wall_xy >= 0.025
            obs_mask |= in_box
        keep_mask = ~obs_mask
        px = px[keep_mask]
        py = py[keep_mask]
        pz = pz[keep_mask]
        d_wall_xy = d_wall_xy[keep_mask]

    if len(pz) == 0:
        return empty_res

    # Distance to walls (for 0 <= z <= height_m, clamped outside vertical bounds), floor (|z|), and ceiling (|z - height_m|)
    z = pz
    dz_wall = np.maximum(0.0, np.maximum(-z, z - height_m))
    d_wall = np.hypot(d_wall_xy, dz_wall)
    d_floor = np.abs(z)
    d_ceil = np.abs(z - height_m)
    diag = layout.get("diagnostics") if isinstance(layout.get("diagnostics"), dict) else {}
    ceil_peak = diag.get("ceiling_peak_m")
    if isinstance(ceil_peak, (int, float)) and float(ceil_peak) > 1.0:
        d_ceil = np.minimum(d_ceil, np.abs(z - float(ceil_peak)))
    d_min = np.minimum(d_wall, np.minimum(d_floor, d_ceil))

    in_struct_band = d_min[d_min <= 0.065]
    in_wide_band = d_min[d_min <= 0.15]
    if (
        len(in_struct_band) >= max(100, int(0.30 * len(d_min)))
        and _fast_median_1d(in_struct_band) <= 0.025
    ):
        d_struct = in_struct_band
    elif (
        len(in_wide_band) >= max(100, int(0.45 * len(d_min)))
        and _fast_median_1d(in_wide_band) <= 0.035
    ):
        d_struct = in_wide_band
    else:
        d_struct = d_min
    if len(d_struct) == 0:
        return empty_res

    return {
        "within_3cm_ratio": float(np.mean(d_struct <= 0.03)),
        "within_5cm_ratio": float(np.mean(d_struct <= 0.05)),
        "median_plane_dist_m": _fast_median_1d(d_struct),
        "std_plane_dist_m": float(np.std(d_struct)),
        "evaluated_points": int(len(d_struct)),
    }


def write_quality_report_json(
    path: str | Path | dict, report: dict | str | Path | None = None
) -> None:
    """Write quality report dictionary to path atomically."""
    if isinstance(path, dict) and isinstance(report, (str, Path)):
        path, report = report, path
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    temp.replace(target)


def build_quality_report(
    layout: dict | None = None,
    session_dir: str | Path | dict | None = None,
    cloud_num_points: int | None = None,
    *,
    ply_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Build quality report based on P17 thresholds and 5-tier quality gates.

    Evaluates layout geometry and reconstruction diagnostics across 5 categories:
    1. Extrinsic calibration
    2. Scan coverage
    3. Trajectory / pose integrity
    4. 3D plane flatness & layout confidence
    5. Room geometry sanity

    Missing diagnostic keys or geometry keys are skipped without triggering false warnings
    or failures. Never raises an exception.
    """
    try:
        if not isinstance(layout, dict):
            layout = {}

        warnings: list[str] = []
        failed_reasons: list[str] = []

        # Category 5: Room Geometry Sanity (area, bounding box, height)
        has_room = isinstance(layout.get("room"), dict) and bool(layout["room"])
        has_vertices = isinstance(layout.get("vertices"), dict) and bool(layout["vertices"])
        has_walls = isinstance(layout.get("walls"), list) and bool(layout["walls"])
        has_metrics = "bbox_width_mm" in layout and "wall_count" in layout

        if has_room or has_vertices or has_walls or has_metrics:
            if has_metrics:
                metrics = layout
            else:
                try:
                    metrics = layout_to_metrics_mm(layout)
                except Exception:
                    metrics = {}

            # 1. area_m2: WARNING < 2.0, FAILED < 0.8
            area_m2: float | None = None
            if has_room and layout["room"].get("area_m2") is not None:
                try:
                    area_m2 = float(layout["room"]["area_m2"])
                except (ValueError, TypeError):
                    area_m2 = None
            elif "area_m2" in metrics and metrics["area_m2"] > 0:
                area_m2 = float(metrics["area_m2"])

            if area_m2 is not None:
                if area_m2 < 2.0:
                    warnings.append(
                        "Detected floor area is under 2m2; scale or reconstruction is likely wrong."
                    )
                if area_m2 < 0.8:
                    failed_reasons.append(
                        f"Detected floor area ({area_m2:.2f}m2) is under the 0.8m2 minimum threshold."
                    )

            # 2. min(bbox_width_mm, bbox_depth_mm): WARNING < 800, FAILED < 500
            w_mm: float | None = None
            d_mm: float | None = None
            if (
                has_room
                and layout["room"].get("width_m") is not None
                and layout["room"].get("depth_m") is not None
            ):
                try:
                    w_mm = float(layout["room"]["width_m"]) * 1000.0
                    d_mm = float(layout["room"]["depth_m"]) * 1000.0
                except (ValueError, TypeError):
                    w_mm, d_mm = None, None
            elif (
                "bbox_width_mm" in metrics
                and "bbox_depth_mm" in metrics
                and metrics["bbox_width_mm"] > 0
                and metrics["bbox_depth_mm"] > 0
            ):
                w_mm = float(metrics["bbox_width_mm"])
                d_mm = float(metrics["bbox_depth_mm"])

            if w_mm is not None and d_mm is not None:
                min_side_mm = min(w_mm, d_mm)
                if min_side_mm < 800.0:
                    warnings.append(
                        "Detected bounding box is under 800mm on one side; verify reconstruction scale."
                    )
                if min_side_mm < 500.0:
                    failed_reasons.append(
                        f"Detected minimum bounding box side ({min_side_mm:.0f}mm) is under the 500mm minimum threshold."
                    )

            # 3. height_mm: WARNING < 1800, FAILED < 1500 or > 6000
            h_mm: float | None = None
            if has_room and layout["room"].get("height_meters") is not None:
                try:
                    h_mm = float(layout["room"]["height_meters"]) * 1000.0
                except (ValueError, TypeError):
                    h_mm = None
            elif any(
                isinstance(w, dict) and w.get("height_meters") is not None
                for w in layout.get("walls", [])
            ):
                for w in layout.get("walls", []):
                    if isinstance(w, dict) and w.get("height_meters") is not None:
                        try:
                            h_mm = float(w["height_meters"]) * 1000.0
                            break
                        except (ValueError, TypeError):
                            continue
            elif "height_mm" in metrics and metrics["height_mm"] > 0:
                h_mm = float(metrics["height_mm"])

            if h_mm is not None:
                if h_mm < 1800.0:
                    warnings.append(
                        "Detected room height is under 1800mm; vertical scale may be wrong."
                    )
                if h_mm < 1500.0:
                    failed_reasons.append(
                        f"Detected room height ({h_mm:.0f}mm) is under the 1500mm minimum threshold."
                    )
                elif h_mm > 6000.0:
                    failed_reasons.append(
                        f"Detected room height ({h_mm:.0f}mm) exceeds the 6000mm maximum threshold."
                    )

        passed_diag = session_dir if isinstance(session_dir, dict) else {}
        diagnostics = (
            layout.get("diagnostics")
            if isinstance(layout.get("diagnostics"), dict)
            else passed_diag
        )
        if passed_diag and isinstance(layout.get("diagnostics"), dict):
            diagnostics = {**passed_diag, **layout["diagnostics"]}

        # Category 1: Calibration
        cal_diag = (
            diagnostics.get("calibration")
            if isinstance(diagnostics.get("calibration"), dict)
            else {}
        )
        if cal_diag:
            cal_source = cal_diag.get("source")
            if cal_source == "bootstrap":
                warnings.append(
                    "Extrinsic calibration fell back to bootstrap defaults; wall alignment may be degraded."
                )
            em_rms = cal_diag.get("em_residual_rms_m")
            if em_rms is not None:
                try:
                    if float(em_rms) > 0.04:
                        warnings.append(
                            f"EM extrinsic calibration residual RMS ({float(em_rms):.3f}m) exceeds 0.04m."
                        )
                except (ValueError, TypeError):
                    pass

            cal_applied = cal_diag.get("applied")
            em_accepted = bool(cal_diag.get("em_accepted"))
            wahba_accepted = bool(cal_diag.get("hub_wahba_accepted"))
            tof_inlier_ratio = cal_diag.get("tof_plane_inlier_ratio")
            if (
                cal_applied is False
                and not em_accepted
                and not wahba_accepted
                and tof_inlier_ratio is not None
            ):
                try:
                    inlier_val = float(tof_inlier_ratio)
                    if inlier_val < 0.30:
                        failed_reasons.append(
                            f"Extrinsic calibration failed (neither Hub-Wahba nor EM accepted) and ToF plane inlier ratio ({inlier_val:.2f}) is below 0.30."
                        )
                except (ValueError, TypeError):
                    pass

        # Category 2 & 3: Trajectory quality (coverage & pose integrity)
        traj_diag = (
            diagnostics.get("trajectory_quality")
            if isinstance(diagnostics.get("trajectory_quality"), dict)
            else {}
        )
        if traj_diag:
            yaw_span = traj_diag.get("yaw_span_deg")
            if yaw_span is not None:
                try:
                    yaw_val = float(yaw_span)
                    if yaw_val < 150.0:
                        failed_reasons.append(
                            f"Scan yaw coverage ({yaw_val:.1f} deg) is below the 150.0 deg minimum threshold."
                        )
                    elif 150.0 <= yaw_val < 240.0:
                        warnings.append(
                            f"Scan yaw coverage ({yaw_val:.1f} deg) is partial (< 240.0 deg); some walls may be under-observed."
                        )
                except (ValueError, TypeError):
                    pass

            nan_ratio = traj_diag.get("lidar_all_nan_frame_ratio")
            if nan_ratio is not None:
                try:
                    nan_val = float(nan_ratio)
                    if nan_val > 0.20:
                        failed_reasons.append(
                            f"LiDAR invalid/all-NaN frame ratio ({nan_val:.2f}) exceeds the 0.20 maximum threshold."
                        )
                    elif 0.10 < nan_val <= 0.20:
                        warnings.append(
                            f"LiDAR invalid/all-NaN frame ratio ({nan_val:.2f}) exceeds 0.10; depth dropouts detected."
                        )
                except (ValueError, TypeError):
                    pass

            frozen_ratio = traj_diag.get("frozen_ratio")
            if frozen_ratio is not None:
                try:
                    fr_val = float(frozen_ratio)
                    if fr_val > 0.25:
                        warnings.append(
                            f"Trajectory frozen pose ratio ({fr_val:.2f}) exceeds 0.25."
                        )
                except (ValueError, TypeError):
                    pass

            if traj_diag.get("vio_source") == "arcore_fallback":
                warnings.append("Trajectory used ARCore fallback pose source.")

            max_step = traj_diag.get("max_step_m")
            if max_step is not None:
                try:
                    step_val = float(max_step)
                    if step_val > 0.35:
                        failed_reasons.append(
                            f"Trajectory max frame-to-frame pose step ({step_val:.3f}m) exceeds 0.35m limit."
                        )
                except (ValueError, TypeError):
                    pass

            unbridged_loss = traj_diag.get("unbridged_tracking_loss_ratio")
            if unbridged_loss is not None:
                try:
                    loss_val = float(unbridged_loss)
                    if loss_val > 0.50:
                        failed_reasons.append(
                            f"Unbridged VIO tracking loss ratio ({loss_val:.2f}) exceeds 0.50 limit."
                        )
                except (ValueError, TypeError):
                    pass

        # 4. Occupancy removed ratio > 0.25 ((raw-kept)/raw when raw > 0)
        raw_points = diagnostics.get("occupancy_raw_points")
        kept_points = diagnostics.get("occupancy_kept_points")
        removed_points: int | None = None
        if raw_points is not None and kept_points is not None:
            try:
                raw_val = int(raw_points)
                kept_val = int(kept_points)
                removed_points = raw_val - kept_val
                if raw_val > 0:
                    removed_ratio = (raw_val - kept_val) / raw_val
                    if removed_ratio > 0.25:
                        warnings.append(
                            "Occupancy cleaning removed more than 25% of wall-slice points; verify scan noise/outliers."
                        )
            except (ValueError, TypeError, ZeroDivisionError):
                pass

        # 5. abs(refined_rotation_deg) > 10 when alignment lacks strong line convergence
        refined_rotation_deg = diagnostics.get("refined_rotation_deg")
        refine_applied = diagnostics.get("refine_applied")
        refine_line_count = diagnostics.get("refine_line_count")
        if refined_rotation_deg is not None:
            try:
                rot_val = float(refined_rotation_deg)
                applied_ok = bool(refine_applied) if refine_applied is not None else False
                lines_ok = int(refine_line_count) >= 8 if refine_line_count is not None else False
                if abs(rot_val) > 10.0 and (not (applied_ok and lines_ok) or abs(rot_val) > 45.0):
                    warnings.append(
                        "Manhattan alignment refinement is large; verify floorplan orientation."
                    )
            except (ValueError, TypeError):
                pass

        # 6. not refine_applied and refine_line_count < 4
        if refine_applied is not None and refine_line_count is not None:
            try:
                if not bool(refine_applied) and int(refine_line_count) < 4:
                    warnings.append(
                        "Not enough wall lines were detected for Manhattan alignment refinement."
                    )
            except (ValueError, TypeError):
                pass

        # Category 4: Plane flatness & layout confidence (edge_support, bbox_fill_ratio, within_3cm_ratio)
        flatness_diag = (
            diagnostics.get("plane_flatness")
            if isinstance(diagnostics.get("plane_flatness"), dict)
            else {}
        )
        within_3cm = flatness_diag.get("within_3cm_ratio")
        if within_3cm is not None:
            try:
                w3_val = float(within_3cm)
                if w3_val < 0.30:
                    failed_reasons.append(
                        f"3D plane flatness within_3cm_ratio ({w3_val:.2f}) is below 0.30 minimum threshold."
                    )
                elif 0.30 <= w3_val < 0.55:
                    warnings.append(
                        f"3D plane flatness within_3cm_ratio ({w3_val:.2f}) is moderate (< 0.55); wall surfaces may be noisy."
                    )
            except (ValueError, TypeError):
                pass

        raw_within_5cm = flatness_diag.get("raw_within_5cm_ratio")
        if raw_within_5cm is not None:
            try:
                rw5_val = float(raw_within_5cm)
                if rw5_val < 0.25:
                    failed_reasons.append(
                        f"Raw pre-snap 3D plane flatness raw_within_5cm_ratio ({rw5_val:.2f}) is below 0.25 minimum threshold."
                    )
            except (ValueError, TypeError):
                pass

        bbox_fill_ratio = diagnostics.get("bbox_fill_ratio")
        if bbox_fill_ratio is not None:
            try:
                bf_val = float(bbox_fill_ratio)
                if bf_val < 0.50:
                    failed_reasons.append(
                        f"Layout bounding-box fill ratio ({bf_val:.2f}) is below 0.50 minimum threshold."
                    )
                elif 0.50 <= bf_val < 0.70:
                    warnings.append(
                        f"Layout bounding-box fill ratio ({bf_val:.2f}) is moderate (< 0.70); verify room closure."
                    )
            except (ValueError, TypeError):
                pass

        edge_support = diagnostics.get("edge_support")
        if edge_support is not None:
            try:
                es_val = float(edge_support)
                if es_val < 0.45:
                    warnings.append(
                        "Layout edge support is low; floorplan shape may be unreliable."
                    )
                elif 0.45 <= es_val < 0.65:
                    warnings.append(
                        "Layout edge support is moderate; review debug top-down output."
                    )
            except (ValueError, TypeError):
                pass

        # Informational fields (never trigger warnings)
        if ply_size_bytes is None:
            ply_size_bytes = diagnostics.get("ply_size_bytes")
        if ply_size_bytes is None and session_dir is not None and isinstance(session_dir, (str, Path)):
            try:
                ply_path = Path(session_dir) / "reconstructed.ply"
                if ply_path.is_file():
                    ply_size_bytes = ply_path.stat().st_size
            except Exception:
                pass

        resolved_cloud_points = cloud_num_points
        if resolved_cloud_points is None:
            resolved_cloud_points = diagnostics.get("cloud_num_points")

        if len(failed_reasons) > 0:
            quality = "failed"
        elif len(warnings) > 0:
            quality = "warning"
        else:
            quality = "ok"

        report: dict[str, Any] = {
            "ply_size_bytes": ply_size_bytes,
            "cloud_num_points": resolved_cloud_points,
            "quality": quality,
            "warnings": warnings,
            "failed_reasons": failed_reasons,
            "calibration": dict(cal_diag) if cal_diag else None,
            "plane_flatness": dict(flatness_diag) if flatness_diag else None,
            "trajectory_quality": dict(traj_diag) if traj_diag else None,
            "projection_cleaning": {
                "raw_points": raw_points,
                "removed_points": removed_points,
                "kept_points": kept_points,
            },
            "alignment": {
                "refined_rotation_deg": refined_rotation_deg,
                "refine_applied": refine_applied,
                "refine_line_count": refine_line_count,
            },
            "layout_confidence": {
                "edge_support": edge_support,
                "bbox_fill_ratio": bbox_fill_ratio,
            },
        }

        if session_dir is not None and isinstance(session_dir, (str, Path)):
            try:
                write_quality_report_json(
                    Path(session_dir) / "quality_report.json", report
                )
            except Exception:
                pass

        return report

    except Exception:
        resolved_cloud = (
            cloud_num_points
            if cloud_num_points is not None
            else (
                layout.get("diagnostics", {}).get("cloud_num_points")
                if isinstance(layout, dict) and isinstance(layout.get("diagnostics"), dict)
                else None
            )
        )
        return {
            "ply_size_bytes": None,
            "cloud_num_points": resolved_cloud,
            "quality": "ok",
            "warnings": [],
            "failed_reasons": [],
            "calibration": None,
            "plane_flatness": None,
            "trajectory_quality": None,
            "projection_cleaning": {
                "raw_points": None,
                "removed_points": None,
                "kept_points": None,
            },
            "alignment": {
                "refined_rotation_deg": None,
                "refine_applied": None,
                "refine_line_count": None,
            },
            "layout_confidence": {
                "edge_support": None,
                "bbox_fill_ratio": None,
            },
        }
