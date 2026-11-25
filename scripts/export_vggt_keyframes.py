"""Export unified VGGT keyframes from a session trajectory (zero-copy)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from app.services.keyframe_selection import (
    SELECTOR_VERSION,
    compute_spherical_fov_grid_dims,
    export_selected_keyframes,
    score_candidate_pool,
    select_unified_keyframes,
)
from app.services.vggt_prior import N_VGGT_MAX, YAW_BINS
try:
    from app.pipeline.runner import load_pose_table_for_tsdf
except ImportError:
    from app.tasks.pipeline import load_pose_table_for_tsdf

logger = logging.getLogger(__name__)


@dataclass
class KeyframeExport:
    n_selected: int
    n_sent_to_vggt: int
    manifest_path: str | None
    island_frame_start: int | None
    island_frame_end: int | None
    pose_source: str | None


def extract_yaw_deg(qx: float, qy: float, qz: float, qw: float, is_server_vio: bool = False) -> float:
    R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    if is_server_vio:
        # VIO world (+Z up), OpenCV camera convention (+Z optical axis forward)
        fwd = R @ np.array([0.0, 0.0, 1.0])
        return float(np.degrees(np.arctan2(fwd[1], fwd[0])) % 360.0)
    else:
        # ARCore world (+Y up), OpenGL camera convention (-Z optical axis forward)
        fwd = R @ np.array([0.0, 0.0, -1.0])
        return float(np.degrees(np.arctan2(fwd[0], fwd[2])) % 360.0)


def extract_elevation_deg(qx: float, qy: float, qz: float, qw: float, is_server_vio: bool = False) -> float:
    R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    if is_server_vio:
        # VIO world (+Z up), OpenCV camera convention (+Z optical axis forward)
        fwd = R @ np.array([0.0, 0.0, 1.0])
        return float(np.degrees(np.arctan2(fwd[2], np.hypot(fwd[0], fwd[1]))))
    else:
        # ARCore world (+Y up), OpenGL camera convention (-Z optical axis forward)
        fwd = R @ np.array([0.0, 0.0, -1.0])
        return float(np.degrees(np.arctan2(fwd[1], np.hypot(fwd[0], fwd[2]))))


def opengl_yaw_deg(qx, qy, qz, qw) -> float:
    return extract_yaw_deg(qx, qy, qz, qw, is_server_vio=False)


def _elevation_bin(elev_deg: float) -> int:
    if elev_deg < -42.0:
        return 0  # Downward: floor & floor basins
    if elev_deg > 14.0:
        return 2  # Upward: upper walls, ventilation louver, exhaust fan, shower head
    return 1      # Horizontal/mid: walls, mirror, shelves, shower mixer, door, toilet


def yaw_coverage_subsample(
    records: list[dict],
    max_n: int = N_VGGT_MAX,
    target_yaw_deg: float | None = None,
    min_target_count: int = 6,
    max_safe_gap: int = 120,
) -> list[dict]:
    kept = list(records)
    if len(kept) <= max_n:
        return kept

    target_b = None
    if target_yaw_deg is not None:
        target_b = int(float(target_yaw_deg % 360.0) // (360.0 / YAW_BINS)) % YAW_BINS

    has_all_src = len(kept) > 2 and all("source_frame_index" in r for r in kept)
    total_span = (
        int(kept[-1]["source_frame_index"]) - int(kept[0]["source_frame_index"])
        if has_all_src
        else 0
    )
    eff_safe_gap = 65 if total_span > 500 else max_safe_gap
    min_frame_gap = max(8, int(total_span / (max_n * 2.2))) if total_span > 500 else 8
    eff_min_target = 5 if total_span > 500 else min_target_count
    has_elev = any(abs(float(r.get("elevation_deg", 0.0))) > 1e-3 for r in kept)
    eb_min_quota = {0: 1, 1: 3, 2: 1}

    while len(kept) > max_n:
        bins = [[] for _ in range(YAW_BINS)]
        grid_bins = {(yb, eb): [] for yb in range(YAW_BINS) for eb in range(3)}
        for i, r in enumerate(kept):
            b = int(float(r["yaw_deg"]) // (360.0 / YAW_BINS)) % YAW_BINS
            eb = _elevation_bin(float(r.get("elevation_deg", 0.0))) if has_elev else 1
            bins[b].append(i)
            grid_bins[(b, eb)].append(i)

        cand_bins = sorted(range(YAW_BINS), key=lambda b: len(bins[b]), reverse=True)
        chosen_b = cand_bins[0]
        # Protect target bin if it has <= eff_min_target frames and another bin has frames to spare
        if target_b is not None and chosen_b == target_b and len(bins[target_b]) <= eff_min_target:
            for alt_b in cand_bins[1:]:
                if len(bins[alt_b]) > 0:
                    chosen_b = alt_b
                    break

        def _get_bin_cands(yb: int) -> list[int]:
            if not has_elev:
                return bins[yb]
            eb_order = sorted(
                range(3),
                key=lambda eb: (
                    len(grid_bins[(yb, eb)]) - eb_min_quota[eb],
                    len(grid_bins[(yb, eb)]),
                ),
                reverse=True,
            )
            for eb in eb_order:
                cands_eb = grid_bins[(yb, eb)]
                if len(cands_eb) > eb_min_quota[eb] or (
                    len(cands_eb) >= 1
                    and min(float(kept[i]["sharpness_score"]) for i in cands_eb) < 15.0
                ):
                    return cands_eb
            return bins[yb]

        bin_cands = _get_bin_cands(chosen_b)
        has_src = all("source_frame_index" in kept[i] for i in bin_cands)
        if has_src and len(kept) > 2:
            def _cand_key(i: int):
                gap_l = (
                    kept[i]["source_frame_index"] - kept[i - 1]["source_frame_index"]
                    if i > 0
                    else float("inf")
                )
                gap_r = (
                    kept[i + 1]["source_frame_index"] - kept[i]["source_frame_index"]
                    if i + 1 < len(kept)
                    else float("inf")
                )
                min_g = min(gap_l, gap_r)
                is_dup = 0 if min_g < 8 else (1 if min_g < min_frame_gap else 2)
                return (is_dup, float(kept[i]["sharpness_score"]), min_g)

            safe_cands = [
                i
                for i in bin_cands
                if 0 < i < len(kept) - 1
                and (kept[i + 1]["source_frame_index"] - kept[i - 1]["source_frame_index"] <= eff_safe_gap)
            ]
            if safe_cands:
                drop_i = min(safe_cands, key=_cand_key)
            else:
                found_alt = False
                for alt_b in cand_bins[1:]:
                    if target_b is not None and alt_b == target_b and len(bins[target_b]) <= eff_min_target:
                        continue
                    if len(bins[alt_b]) > 2:
                        alt_bin_cands = _get_bin_cands(alt_b)
                        alt_safe = [
                            i
                            for i in alt_bin_cands
                            if 0 < i < len(kept) - 1
                            and (kept[i + 1]["source_frame_index"] - kept[i - 1]["source_frame_index"] <= eff_safe_gap)
                        ]
                        if alt_safe:
                            drop_i = min(alt_safe, key=_cand_key)
                            found_alt = True
                            break
                if not found_alt:
                    all_safe = [
                        i
                        for i in bins[chosen_b]
                        if 0 < i < len(kept) - 1
                        and (kept[i + 1]["source_frame_index"] - kept[i - 1]["source_frame_index"] <= eff_safe_gap)
                    ]
                    if all_safe:
                        drop_i = min(all_safe, key=_cand_key)
                    else:
                        mid_cands = [i for i in bin_cands if 0 < i < len(kept) - 1]
                        cands = mid_cands if mid_cands else bin_cands
                        drop_i = min(cands, key=_cand_key)
        else:
            drop_i = min(bin_cands, key=lambda i: float(kept[i]["sharpness_score"]))

        kept.pop(drop_i)
    return kept


def uniform_trajectory_subsample(
    records: list[dict],
    max_n: int = N_VGGT_MAX,
) -> list[dict]:
    """Sample <=max_n keyframes with uniform linspace spacing along the trajectory."""
    kept = list(records)
    if len(kept) <= max_n:
        return kept

    indices = np.round(np.linspace(0, len(kept) - 1, max_n)).astype(int)
    return [kept[idx] for idx in indices]


def select_two_tier_spherical_keyframes(
    session_dir: str,
    pose_df: pd.DataFrame,
    n_vggt: int = 72,
    n_tsdf: int = 160,
    **kwargs,
) -> tuple[list[dict], list[dict]]:
    """Delegate two-tier keyframe selection to native app.services.keyframe_selection."""
    if pose_df is None or pose_df.empty:
        return [], []
    res = select_unified_keyframes(
        session_dir,
        pose_df=pose_df,
        max_vggt=n_vggt,
        max_depthor=n_tsdf,
    )
    return res.vggt_keyframes, res.depthor_keyframes


def _candidate_yaw_and_elev(
    cand: dict,
    is_server_vio: bool,
    is_sensor_opencv: bool,
) -> tuple[float, float]:
    qx, qy, qz, qw = float(cand["qx"]), float(cand["qy"]), float(cand["qz"]), float(cand["qw"])
    if is_server_vio:
        return (
            extract_yaw_deg(qx, qy, qz, qw, is_server_vio=True),
            extract_elevation_deg(qx, qy, qz, qw, is_server_vio=True),
        )
    if is_sensor_opencv:
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        fwd = R @ np.array([0.0, 0.0, 1.0])
        yaw = float(np.degrees(np.arctan2(fwd[0], -fwd[2])) % 360.0)
        elev = float(np.degrees(np.arctan2(fwd[1], np.hypot(fwd[0], fwd[2]))))
        return yaw, elev
    return (
        extract_yaw_deg(qx, qy, qz, qw, is_server_vio=False),
        extract_elevation_deg(qx, qy, qz, qw, is_server_vio=False),
    )


def _compute_target_yaw_deg(pose_df: pd.DataFrame, is_server_vio: bool) -> float | None:
    if len(pose_df) < 2 or not {"x", "y"}.issubset(pose_df.columns):
        return None
    dx = float(pose_df["x"].iloc[-1] - pose_df["x"].iloc[0])
    dy = float(pose_df["y"].iloc[-1] - pose_df["y"].iloc[0])
    if np.hypot(dx, dy) >= 0.3:
        return (
            float(np.degrees(np.arctan2(dy, dx)) % 360.0)
            if is_server_vio
            else float(np.degrees(np.arctan2(dx, dy)) % 360.0)
        )
    try:
        xy = pose_df[["x", "y"]].to_numpy(dtype=float)
        xy_valid = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy_valid) >= 5:
            xy_c = xy_valid - xy_valid.mean(axis=0)
            _, _, vt = np.linalg.svd(xy_c, full_matrices=False)
            v_pca = vt[0]
            if np.hypot(v_pca[0], v_pca[1]) > 1e-4:
                return (
                    float(np.degrees(np.arctan2(v_pca[1], v_pca[0])) % 360.0)
                    if is_server_vio
                    else float(np.degrees(np.arctan2(v_pca[0], v_pca[1])) % 360.0)
                )
    except Exception:
        return None
    return None


def export_vggt_keyframes(
    session_dir: str,
    subsample_method: str = "voxel_3d",
    prefer_server_vio: bool = True,
    max_n: int | None = None,
) -> KeyframeExport:
    """Select and export VGGT keyframes zero-copy using native keyframe_selection."""
    pose_df = load_pose_table_for_tsdf(session_dir, prefer_server_vio=prefer_server_vio)
    pose_source = pose_df.attrs.get("pose_source") if hasattr(pose_df, "attrs") else None
    empty = KeyframeExport(0, 0, None, None, None, pose_source)
    if pose_df is None or pose_df.empty:
        return empty

    island = pose_df.attrs.get("selected_island_frames")
    island_start = int(island[0]) if island else None
    island_end = int(island[1]) if island else None
    eff_max = int(max_n) if (max_n is not None and int(max_n) > 0) else None

    if subsample_method in ("voxel_3d", "spherical"):
        sel = select_unified_keyframes(
            session_dir,
            pose_df=pose_df,
            prefer_server_vio=prefer_server_vio,
            max_vggt=eff_max,
        )
        if not sel.vggt_keyframes:
            return empty
        exp = export_selected_keyframes(session_dir, sel, export_vggt_images=True)
        return KeyframeExport(
            n_selected=len(sel.depthor_keyframes),
            n_sent_to_vggt=int(exp.get("n_vggt_exported", len(sel.vggt_keyframes))),
            manifest_path=exp.get("vggt_manifest_path"),
            island_frame_start=sel.diagnostics.get("island_frame_start", island_start),
            island_frame_end=sel.diagnostics.get("island_frame_end", island_end),
            pose_source=sel.diagnostics.get("pose_source", pose_source),
        )

    eff_limit = eff_max if eff_max is not None else N_VGGT_MAX
    candidates, _ = score_candidate_pool(session_dir, pose_df)
    if not candidates:
        return empty

    candidates = sorted(candidates, key=lambda c: int(c["source_frame_index"]))
    n_selected = len(candidates)
    is_server_vio = pose_source == "server_vio"
    is_sensor_opencv = pose_df.attrs.get("camera_frame_convention") == "sensor_opencv"

    recs = []
    for cand in candidates:
        yaw, elev = _candidate_yaw_and_elev(cand, is_server_vio=is_server_vio, is_sensor_opencv=is_sensor_opencv)
        sharp = float(cand.get("q_score", 0.0)) * 100.0
        src_path = str(cand.get("_rgb_path") or cand.get("rgb_path") or "")
        if not src_path or not os.path.isfile(src_path):
            src_path = os.path.join(session_dir, "rgb", str(cand["source_filename"]))
        recs.append(
            {
                "source_frame_index": int(cand["source_frame_index"]),
                "source_filename": str(cand["source_filename"]),
                "rgb_path": src_path,
                "device_timestamp_ns": int(cand.get("device_timestamp_ns", 0)),
                "yaw_deg": yaw,
                "elevation_deg": elev,
                "sharpness_score": sharp,
                "x": float(cand["x"]),
                "y": float(cand["y"]),
                "z": float(cand["z"]),
                "qx": float(cand["qx"]),
                "qy": float(cand["qy"]),
                "qz": float(cand["qz"]),
                "qw": float(cand["qw"]),
            }
        )

    target_yaw = _compute_target_yaw_deg(pose_df, is_server_vio=is_server_vio)
    if subsample_method == "yaw":
        sent = (
            yaw_coverage_subsample(recs, max_n=eff_limit, target_yaw_deg=target_yaw, min_target_count=8)
            if n_selected > eff_limit
            else recs
        )
    else:
        sent = (
            uniform_trajectory_subsample(recs, max_n=eff_limit)
            if n_selected > eff_limit
            else recs
        )

    if not sent:
        return empty

    img_dir = os.path.join(session_dir, "keyframes_selected", "images")
    if os.path.islink(img_dir):
        os.unlink(img_dir)
    elif os.path.isdir(img_dir):
        shutil.rmtree(img_dir)
    os.makedirs(img_dir, exist_ok=True)

    frames_out = []
    for i, rec in enumerate(sent):
        ext = ".png" if str(rec["rgb_path"]).lower().endswith(".png") else ".jpg"
        vggt_filename = f"{i:06d}{ext}"
        dst_path = os.path.join(img_dir, vggt_filename)
        shutil.copy2(rec["rgb_path"], dst_path)
        frames_out.append(
            {
                "vggt_filename": vggt_filename,
                "source_filename": rec["source_filename"],
                "source_frame_index": rec["source_frame_index"],
                "device_timestamp_ns": rec["device_timestamp_ns"],
                "x": rec["x"],
                "y": rec["y"],
                "z": rec["z"],
                "qx": rec["qx"],
                "qy": rec["qy"],
                "qz": rec["qz"],
                "qw": rec["qw"],
            }
        )

    vggt_dir = os.path.join(session_dir, "vggt")
    os.makedirs(vggt_dir, exist_ok=True)
    man_path = os.path.join(vggt_dir, "keyframe_manifest.json")
    payload = {
        "selector_version": SELECTOR_VERSION,
        "subsample_method": subsample_method,
        "pose_source": pose_source,
        "island_frame_start": island_start,
        "island_frame_end": island_end,
        "n_selected": n_selected,
        "n_sent_to_vggt": len(frames_out),
        "frames": frames_out,
    }
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return KeyframeExport(
        n_selected=n_selected,
        n_sent_to_vggt=len(frames_out),
        manifest_path=man_path,
        island_frame_start=island_start,
        island_frame_end=island_end,
        pose_source=pose_source,
    )


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session_dir")
    p.add_argument(
        "--method",
        default="voxel_3d",
        choices=["voxel_3d", "spherical", "yaw", "uniform"],
    )
    p.add_argument("--max-n", type=int, default=None)
    args = p.parse_args()
    out = export_vggt_keyframes(
        args.session_dir, subsample_method=args.method, max_n=args.max_n
    )
    print(f"selected={out.n_selected} sent={out.n_sent_to_vggt} manifest={out.manifest_path}")


if __name__ == "__main__":
    main()
