from __future__ import annotations

import logging
import os
import cv2
import numpy as np
import pandas as pd
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from app.services.plane_segmentation import align_rotation, G_ARCORE_WORLD
from app.services.room_model import (
    layout_height_m,
    layout_xy_polygon,
    triangulate_floor_xy,
    z_up_to_gltf_y_up,
)

logger = logging.getLogger(__name__)


def _find_coherent_camera_cluster(cams: list[dict], max_gap: int = 20) -> list[dict]:
    """Group cameras by frame index into contiguous sweeps and return the largest cluster."""
    if not cams:
        return []
    cams_sorted = sorted(cams, key=lambda c: c["idx"])
    clusters = []
    cur = [cams_sorted[0]]
    for i in range(1, len(cams_sorted)):
        if cams_sorted[i]["idx"] - cams_sorted[i - 1]["idx"] <= max_gap:
            cur.append(cams_sorted[i])
        else:
            clusters.append(cur)
            cur = [cams_sorted[i]]
    if cur:
        clusters.append(cur)
    clusters.sort(key=len, reverse=True)
    return clusters[0]


def _sample_bilinear(img_rgb: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation of RGB image."""
    n = len(u)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    H, W = img_rgb.shape[:2]
    u_c = np.clip(u, 0, W - 1.001).astype(np.float32)
    v_c = np.clip(v, 0, H - 1.001).astype(np.float32)
    cols = 1024
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    if pad > 0:
        u_c = np.pad(u_c, (0, pad), mode="edge")
        v_c = np.pad(v_c, (0, pad), mode="edge")
    out = cv2.remap(
        img_rgb,
        u_c.reshape(rows, cols),
        v_c.reshape(rows, cols),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1, 3)
    return out[:n]


def _enhance_atlas_patch_detail(patch_bgr: np.ndarray, cov_mask: np.ndarray) -> np.ndarray:
    """Smooth unobserved/inpainted regions with bilateral filtering and sharpen observed regions."""
    if patch_bgr.size == 0:
        return patch_bgr
    cov_bool = np.asarray(cov_mask, dtype=bool)
    smoothed = cv2.bilateralFilter(patch_bgr, d=5, sigmaColor=25, sigmaSpace=25)
    blurred = cv2.GaussianBlur(patch_bgr, (0, 0), 1.2)
    sharpened = cv2.addWeighted(patch_bgr, 1.25, blurred, -0.25, 0)
    return np.where(cov_bool[..., None], sharpened, smoothed).astype(np.uint8)


def _scale_intrinsics(
    K: np.ndarray,
    calib_w: float | None,
    calib_h: float | None,
    im_w: int,
    im_h: int,
) -> np.ndarray:
    """Scale pinhole intrinsics when calibration and RGB image resolutions differ."""
    if calib_w is not None and calib_h is not None and calib_w > 0 and calib_h > 0:
        if abs(float(calib_w) - float(im_w)) > 2.0 or abs(float(calib_h) - float(im_h)) > 2.0:
            K_use = K.copy()
            sx = float(im_w) / float(calib_w)
            sy = float(im_h) / float(calib_h)
            K_use[0, 0] *= sx
            K_use[0, 2] *= sx
            K_use[1, 1] *= sy
            K_use[1, 2] *= sy
            return K_use
    return K


def export_room_model_texture_glb(
    session_dir: str,
    layout: dict | None = None,
    texture_size: int = 2048,
    max_cameras_per_surface: int = 12,
) -> str | None:
    """Project camera RGB images onto parametric room walls & floor using coherent temporal clustering & soft feathering.

    Preserves room_model.glb untouched. Fail-open (returns None on failure, never raises).
    """
    try:
        if layout is None:
            fp_path = os.path.join(session_dir, "floorplan.json")
            if not os.path.isfile(fp_path):
                return None
            import json

            with open(fp_path, "r", encoding="utf-8") as f:
                layout = json.load(f)

        xy = layout_xy_polygon(layout)
        if len(xy) < 4:
            return None

        height_m = layout_height_m(layout)
        if not np.isfinite(height_m) or height_m <= 0.10:
            return None

        cam_matrix_path = os.path.join(session_dir, "camera_matrix.csv")
        if not os.path.isfile(cam_matrix_path):
            return None
        K = np.loadtxt(cam_matrix_path, delimiter=",")
        if K.shape != (3, 3):
            return None

        from app.pipeline.runner import (
            _display_to_camera_sensor_rotation,
            extract_lidar_display_metadata,
            load_pose_table_for_tsdf,
            resolve_gravity_vector,
            resolve_keyframe_rgb_path,
        )

        pose_df = load_pose_table_for_tsdf(session_dir)
        if pose_df.empty:
            return None

        # Build coordinate frame conversions
        lf = layout.get("level_frame") if isinstance(layout.get("level_frame"), dict) else {}
        R_level = np.asarray(lf.get("rotation_3x3", np.eye(3)), dtype=float).reshape(3, 3)
        t_level = np.asarray(lf.get("translation", [0.0, 0.0, 0.0]), dtype=float).reshape(3)

        ff = layout.get("floorplan_frame") if isinstance(layout.get("floorplan_frame"), dict) else None
        if ff is not None:
            R_ff = np.asarray(ff.get("rotation_2x2", np.eye(2)), dtype=float).reshape(2, 2)
            t_ff = np.asarray(ff.get("translation_xy", [0.0, 0.0]), dtype=float).reshape(2)
        else:
            R_ff = np.eye(2)
            t_ff = np.zeros(2)

        g_raw = layout.get("gravity_vector") if isinstance(layout, dict) else None
        if g_raw is None:
            g_raw = resolve_gravity_vector(
                pose_df, source=pose_df.attrs.get("pose_source", "unknown")
            )
        if g_raw is None:
            g_raw = G_ARCORE_WORLD
        g = np.asarray(g_raw, dtype=float).reshape(3)
        g_norm = float(np.linalg.norm(g))
        R_grav = align_rotation(g / g_norm) if g_norm > 0 else np.eye(3)

        def layout_to_world(pts_layout: np.ndarray) -> np.ndarray:
            p_l = np.empty_like(pts_layout)
            p_l[:, :2] = (R_ff.T @ (pts_layout[:, :2] - t_ff).T).T
            p_l[:, 2] = pts_layout[:, 2]
            p_g = (R_level.T @ (p_l - t_level).T).T
            p_w = (R_grav.T @ p_g.T).T
            return p_w

        def world_to_layout(pts_world: np.ndarray) -> np.ndarray:
            p_w = np.asarray(pts_world, dtype=float)
            p_g = (R_grav @ p_w.T).T
            p_l = (R_level @ p_g.T).T + t_level
            p_lay = np.empty_like(p_l)
            p_lay[:, :2] = (R_ff @ p_l[:, :2].T).T + t_ff
            p_lay[:, 2] = p_l[:, 2]
            return p_lay

        def _check_occlusion(C_xy: np.ndarray, P_xy: np.ndarray, wall_idx: int, xy_poly: np.ndarray) -> np.ndarray:
            n_w = len(xy_poly)
            if n_w < 4 or len(P_xy) == 0:
                return np.zeros(len(P_xy), dtype=bool)
            occluded = np.zeros(len(P_xy), dtype=bool)
            d = P_xy - C_xy[None, :]
            for j in range(n_w):
                if j == wall_idx:
                    continue
                A_j = xy_poly[j]
                B_j = xy_poly[(j + 1) % n_w]
                s = B_j - A_j
                delta = A_j - C_xy
                det = d[:, 0] * s[1] - d[:, 1] * s[0]
                non_par = np.abs(det) > 1e-7
                if not np.any(non_par):
                    continue
                t = np.zeros(len(P_xy), dtype=float)
                u = np.zeros(len(P_xy), dtype=float)
                t[non_par] = (delta[0] * s[1] - delta[1] * s[0]) / det[non_par]
                u[non_par] = (delta[0] * d[non_par, 1] - delta[1] * d[non_par, 0]) / det[non_par]
                is_adj = (j == (wall_idx - 1) % n_w) or (j == (wall_idx + 1) % n_w)
                u_min = 0.03 if is_adj else 0.001
                u_max = 0.97 if is_adj else 0.999
                hit = non_par & (t > 0.02) & (t < 0.98) & (u >= u_min) & (u <= u_max)
                occluded |= hit
                if np.all(occluded):
                    break
            return occluded

        obstacles_list = layout.get("obstacles", []) if isinstance(layout, dict) else []
        if not isinstance(obstacles_list, list):
            obstacles_list = []

        obs_aabbs_f32: list[tuple[np.ndarray, np.ndarray]] = []
        for ob in obstacles_list:
            if not isinstance(ob, dict):
                continue
            bmin = ob.get("bbox_min")
            bmax = ob.get("bbox_max")
            if (
                not isinstance(bmin, (list, tuple))
                or not isinstance(bmax, (list, tuple))
                or len(bmin) < 3
                or len(bmax) < 3
            ):
                continue
            obs_aabbs_f32.append((
                np.array([float(bmin[0]) - 0.015, float(bmin[1]) - 0.015, float(bmin[2])], dtype=np.float32),
                np.array([float(bmax[0]) + 0.015, float(bmax[1]) + 0.015, float(bmax[2]) + 0.015], dtype=np.float32),
            ))

        # Load foreground interior points (at least 7cm inside room walls) for Z-buffer occlusion check
        fg_pts_world = np.zeros((0, 3), dtype=np.float32)
        try:
            import open3d as _o3d
            from shapely.geometry import Polygon as _ShapelyPolygon
            from shapely import contains_xy as _contains_xy

            room_poly_occ = _ShapelyPolygon(xy)
            inner_poly_occ = room_poly_occ.buffer(-0.075)
            cand_ply = os.path.join(session_dir, "reconstructed.ply")
            if os.path.isfile(cand_ply) and not inner_poly_occ.is_empty:
                pcd_occ = _o3d.io.read_point_cloud(cand_ply)
                pts_occ_w = np.asarray(pcd_occ.points, dtype=float)
                if len(pts_occ_w) > 0:
                    if len(pts_occ_w) > 16000:
                        step_o = max(1, len(pts_occ_w) // 16000)
                        pts_occ_w = pts_occ_w[::step_o]
                    pts_occ_lay = world_to_layout(pts_occ_w)
                    in_fg = (
                        _contains_xy(inner_poly_occ, pts_occ_lay[:, 0], pts_occ_lay[:, 1])
                        & (pts_occ_lay[:, 2] >= 0.08)
                        & (pts_occ_lay[:, 2] <= height_m - 0.12)
                    )
                    if np.any(in_fg):
                        fg_pts_world = pts_occ_w[in_fg].astype(np.float32, copy=False)
        except Exception:
            fg_pts_world = np.zeros((0, 3), dtype=np.float32)

        def _check_3d_obstacle_occlusion(
            C_lay: np.ndarray,
            P_lay: np.ndarray,
            obs_boxes: list[dict],
            delta_m: float = 0.06,
        ) -> np.ndarray:
            """Ray-AABB 3D slab intersection checking if Z_obstacle < Z_wall - delta_m."""
            if len(P_lay) == 0 or not obs_aabbs_f32:
                return np.zeros(len(P_lay), dtype=bool)
            occ = np.zeros(len(P_lay), dtype=bool)
            C_f32 = np.asarray(C_lay, dtype=np.float32)
            P_f32 = np.asarray(P_lay, dtype=np.float32)
            ray_d = P_f32 - C_f32[None, :]
            ray_len = np.sqrt(np.einsum("ij,ij->i", ray_d, ray_d))
            valid_len = ray_len > np.float32(0.15)
            if not np.any(valid_len):
                return occ
            nz = np.abs(ray_d) > np.float32(1e-6)
            inv_d = np.where(nz, np.float32(1.0) / np.where(nz, ray_d, np.float32(1.0)), np.float32(np.inf))
            t_max_limit = np.maximum(np.float32(0.05), np.float32(1.0) - (np.float32(delta_m) / np.maximum(ray_len, np.float32(0.15))))
            for box_lo, box_hi in obs_aabbs_f32:
                t1 = (box_lo - C_f32)[None, :] * inv_d
                t2 = (box_hi - C_f32)[None, :] * inv_d
                t_near = np.max(np.minimum(t1, t2), axis=1)
                t_far = np.min(np.maximum(t1, t2), axis=1)
                hit = (
                    valid_len
                    & (t_far >= np.maximum(t_near, np.float32(0.02)))
                    & (t_near < t_max_limit)
                    & (t_far > np.float32(0.03))
                )
                occ |= hit
            return occ

        def _check_fg_zbuffer_occlusion(
            cam_R: np.ndarray,
            cam_t: np.ndarray,
            K_cam: np.ndarray,
            im_w: int,
            im_h: int,
            u_wall: np.ndarray,
            v_wall: np.ndarray,
            z_wall: np.ndarray,
            delta_m: float = 0.08,
            cell_px: int = 12,
        ) -> np.ndarray:
            """Project interior foreground 3D points into camera coarse Z-buffer and check Z_fg < Z_wall - delta_m."""
            if len(fg_pts_world) == 0 or len(z_wall) == 0:
                return np.zeros(len(z_wall), dtype=bool)
            cam_t32 = np.asarray(cam_t, dtype=np.float32)
            cam_R32 = np.asarray(cam_R, dtype=np.float32)
            p_fg_c = (fg_pts_world - cam_t32) @ cam_R32
            front = p_fg_c[:, 2] > np.float32(0.20)
            if not np.any(front):
                return np.zeros(len(z_wall), dtype=bool)
            p_fg_c = p_fg_c[front]
            u_fg = K_cam[0, 0] * p_fg_c[:, 0] / p_fg_c[:, 2] + K_cam[0, 2]
            v_fg = K_cam[1, 1] * p_fg_c[:, 1] / p_fg_c[:, 2] + K_cam[1, 2]
            in_b = (u_fg >= 0) & (u_fg < im_w) & (v_fg >= 0) & (v_fg < im_h)
            if not np.any(in_b):
                return np.zeros(len(z_wall), dtype=bool)
            u_fg = u_fg[in_b]
            v_fg = v_fg[in_b]
            z_fg = p_fg_c[in_b, 2]
            gw = int(np.ceil(im_w / float(cell_px))) + 1
            gh = int(np.ceil(im_h / float(cell_px))) + 1
            zbuf = np.full((gh, gw), np.inf, dtype=np.float32)
            gx = np.clip((u_fg / float(cell_px)).astype(np.int32), 0, gw - 1)
            gy = np.clip((v_fg / float(cell_px)).astype(np.int32), 0, gh - 1)
            np.minimum.at(zbuf, (gy, gx), z_fg.astype(np.float32))
            # 3x3 min-pooling dilation so sparse foreground points cover the obstacle silhouette
            zbuf_dil = cv2.erode(zbuf, np.ones((3, 3), dtype=np.uint8))
            wx = np.clip((u_wall / float(cell_px)).astype(np.int32), 0, gw - 1)
            wy = np.clip((v_wall / float(cell_px)).astype(np.int32), 0, gh - 1)
            z_obs_at_wall = zbuf_dil[wy, wx]
            return z_obs_at_wall < (z_wall - float(delta_m))

        manifest_data = None
        manifest_path = os.path.join(session_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                import json as _json
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest_data = _json.load(mf)
            except Exception:
                manifest_data = None
        _, _, rot_deg = extract_lidar_display_metadata(manifest_data)

        calib_w = None
        calib_h = None
        if manifest_data:
            calib_w = (
                manifest_data.get("calibration_width")
                or manifest_data.get("calibration_image_width")
                or manifest_data.get("rgb_width")
                or (manifest_data.get("streams", {}).get("rgb", {}).get("width") if isinstance(manifest_data.get("streams"), dict) else None)
            )
            calib_h = (
                manifest_data.get("calibration_height")
                or manifest_data.get("calibration_image_height")
                or manifest_data.get("rgb_height")
                or (manifest_data.get("streams", {}).get("rgb", {}).get("height") if isinstance(manifest_data.get("streams"), dict) else None)
            )
        if calib_w is None or calib_h is None:
            calib_w = 2.0 * float(K[0, 2]) if K[0, 2] > 10 else None
            calib_h = 2.0 * float(K[1, 2]) if K[1, 2] > 10 else None

        convention = pose_df.attrs.get("camera_frame_convention")
        if convention == "sensor_opencv" or pose_df.attrs.get("pose_source") == "server_vio":
            R_dc = np.eye(3)
        else:
            R_dc = (
                _display_to_camera_sensor_rotation(rot_deg)
                if rot_deg is not None
                else np.eye(3)
            )

        # Gather all valid camera poses (vectorized pose extraction)
        all_keyframes = []
        if not pose_df.empty:
            if "frame" in pose_df.columns:
                fn_arr = pose_df["frame"].to_numpy(dtype=np.int64, copy=False)
            elif "frame_index" in pose_df.columns:
                fn_arr = pose_df["frame_index"].to_numpy(dtype=np.int64, copy=False)
            else:
                fn_arr = np.arange(len(pose_df), dtype=np.int64)
            quats_arr = pose_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64, copy=False)
            trans_arr = pose_df[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=False)
            R_mats = Rotation.from_quat(quats_arr).as_matrix() @ R_dc
            rgb_dir = os.path.join(session_dir, "rgb")
            for idx in range(len(pose_df)):
                fn = int(fn_arr[idx])
                rgb_file = os.path.join(rgb_dir, f"{fn:06d}.jpg")
                if not os.path.isfile(rgb_file):
                    rgb_file = resolve_keyframe_rgb_path(session_dir, {"frame": fn}) or ""
                if rgb_file and os.path.isfile(rgb_file):
                    all_keyframes.append(
                        {
                            "frame": fn,
                            "path": rgb_file,
                            "R": R_mats[idx],
                            "t": trans_arr[idx],
                            "idx": idx,
                        }
                    )

        if not all_keyframes:
            return None

        n_walls = len(xy)
        wall_lengths = [
            float(np.linalg.norm(xy[(i + 1) % n_walls] - xy[i])) for i in range(n_walls)
        ]
        total_perimeter = max(1e-3, sum(wall_lengths))

        tex_w, tex_h = texture_size, texture_size
        atlas = np.full((tex_h, tex_w, 3), 225, dtype=np.uint8)

        wall_h_px = int(tex_h * 0.60)
        cum_u = 0.0

        verts_3d = []
        faces = []
        uvs = []
        _img_rgb_cache: dict[str, np.ndarray] = {}

        def _get_cam_rgb(path: str) -> np.ndarray | None:
            cached = _img_rgb_cache.get(path)
            if cached is not None:
                return cached
            img = cv2.imread(path)
            if img is None:
                return None
            rgb_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if len(_img_rgb_cache) < 48:
                _img_rgb_cache[path] = rgb_u8
            return rgb_u8

        e_z_w = (
            layout_to_world(np.array([[0.0, 0.0, 1.0]])) - layout_to_world(np.zeros((1, 3)))
        )[0].astype(np.float32)

        # 1. Bake each wall with coherent temporal clustering & soft feathering
        signed_2a = float(
            np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
        )
        winding_sign = 1.0 if signed_2a >= 0.0 else -1.0
        for i in range(n_walls):
            A = xy[i]
            B = xy[(i + 1) % n_walls]
            L = wall_lengths[i]
            T = (B - A) / max(1e-6, L)
            N_in = np.array([-winding_sign * T[1], winding_sign * T[0], 0.0])
            N_w = layout_to_world(N_in.reshape(1, 3)) - layout_to_world(np.zeros((1, 3)))
            N_w = N_w[0] / max(1e-6, float(np.linalg.norm(N_w[0])))

            w_frac = L / total_perimeter
            u_start = cum_u
            u_end = cum_u + w_frac
            cum_u = u_end

            col_start = int(round(u_start * tex_w))
            col_end = int(round(u_end * tex_w))
            w_px = max(1, col_end - col_start)
            bake_scale = 1
            w_bake = max(1, (w_px + bake_scale - 1) // bake_scale)
            h_bake = max(1, (wall_h_px + bake_scale - 1) // bake_scale)

            z_coords = (height_m - (np.arange(h_bake) / h_bake) * height_m).astype(np.float32)
            s_coords = ((np.arange(w_bake) / w_bake) * L).astype(np.float32)
            row0_lay = np.column_stack(
                [
                    A[0] + s_coords * T[0],
                    A[1] + s_coords * T[1],
                    np.full(w_bake, height_m, dtype=np.float32),
                ]
            )
            row0_w = layout_to_world(row0_lay.astype(np.float64)).astype(np.float32)
            dz_row = (z_coords - np.float32(height_m)).astype(np.float32)
            N_w32 = N_w.astype(np.float32, copy=False)

            # Find cameras that directly look at this wall
            mid_layout = np.array([(A[0] + B[0]) / 2.0, (A[1] + B[1]) / 2.0, height_m / 2.0])
            mid_w = layout_to_world(mid_layout.reshape(1, 3))[0]
            mid_w32 = mid_w.astype(np.float32, copy=False)

            wall_cams = []
            for cam in all_keyframes:
                D = cam["t"] - mid_w
                dist = np.linalg.norm(D)
                cos_a = float(np.dot(D, N_w) / (dist + 1e-6))
                cam_z = cam["R"][:, 2]
                cos_opt = float(-np.dot(cam_z, D) / (dist + 1e-6))
                if cos_a > 0.35 and cos_opt > 0.35:
                    wall_cams.append(cam)

            # Select largest contiguous sweep
            selected_cluster = _find_coherent_camera_cluster(wall_cams)
            if not selected_cluster:
                selected_cluster = wall_cams if wall_cams else all_keyframes[::10]

            stride = max(1, len(selected_cluster) // max_cameras_per_surface)
            cams_to_use = selected_cluster[::stride]

            accum_color = np.zeros((h_bake, w_bake, 3), dtype=np.float32)
            accum_weight = np.zeros((h_bake, w_bake), dtype=np.float32)

            for cam in cams_to_use:
                img_rgb = _get_cam_rgb(cam["path"])
                if img_rgb is None:
                    continue
                im_h, im_w = img_rgb.shape[:2]
                K_use = _scale_intrinsics(K, calib_w, calib_h, im_w, im_h)

                cam_t32 = cam["t"].astype(np.float32, copy=False)
                cam_R32 = cam["R"].astype(np.float32, copy=False)
                cos_num = float(np.dot(cam_t32 - mid_w32, N_w32))
                if cos_num <= 0.0:
                    continue

                cam_lay_3d = world_to_layout(cam["t"].reshape(1, 3))[0]
                col_vis = ~_check_occlusion(cam_lay_3d[:2], row0_lay[:, :2], i, xy)
                if not np.any(col_vis):
                    continue

                # Rank-1 separable projection in float32 over (h_bake, w_bake)
                c_act = np.where(col_vis)[0]
                p_cam_col = (row0_w[c_act] - cam_t32) @ cam_R32
                d_row_cam = dz_row[:, None] * (e_z_w @ cam_R32)[None, :]
                pc_z = p_cam_col[None, :, 2] + d_row_cam[:, None, 2]
                vis_act = pc_z > np.float32(0.2)
                if not np.any(vis_act):
                    continue

                pc_x = p_cam_col[None, :, 0] + d_row_cam[:, None, 0]
                pc_y = p_cam_col[None, :, 1] + d_row_cam[:, None, 1]
                inv_z = np.float32(1.0) / np.maximum(pc_z, np.float32(0.2))
                u_act = np.float32(K_use[0, 0]) * (pc_x * inv_z) + np.float32(K_use[0, 2])
                v_act = np.float32(K_use[1, 1]) * (pc_y * inv_z) + np.float32(K_use[1, 2])
                vis_act &= (
                    (u_act >= np.float32(8.0))
                    & (u_act < np.float32(im_w - 8))
                    & (v_act >= np.float32(8.0))
                    & (v_act < np.float32(im_h - 8))
                )
                if not np.any(vis_act):
                    continue

                rows_vis = np.where(np.any(vis_act, axis=1))[0]
                ca_vis = np.where(np.any(vis_act, axis=0))[0]
                r0, r1 = int(rows_vis[0]), int(rows_vis[-1]) + 1
                ca0, ca1 = int(ca_vis[0]), int(ca_vis[-1]) + 1
                c_slice = c_act[ca0:ca1]
                c0, c1 = int(c_slice[0]), int(c_slice[-1]) + 1
                col_full_stride = len(c_slice) == (c1 - c0)

                if col_full_stride:
                    vis_sub = vis_act[r0:r1, ca0:ca1]
                    u_sub = u_act[r0:r1, ca0:ca1]
                    v_sub = v_act[r0:r1, ca0:ca1]
                    z_sub = pc_z[r0:r1, ca0:ca1]
                    x_sub = pc_x[r0:r1, ca0:ca1]
                    y_sub = pc_y[r0:r1, ca0:ca1]
                else:
                    sh_s, sw_s = r1 - r0, c1 - c0
                    rel_c = c_slice - c0
                    vis_sub = np.zeros((sh_s, sw_s), dtype=bool)
                    u_sub = np.full((sh_s, sw_s), np.float32(-1.0), dtype=np.float32)
                    v_sub = np.full((sh_s, sw_s), np.float32(-1.0), dtype=np.float32)
                    z_sub = np.ones((sh_s, sw_s), dtype=np.float32)
                    x_sub = np.zeros((sh_s, sw_s), dtype=np.float32)
                    y_sub = np.zeros((sh_s, sw_s), dtype=np.float32)
                    vis_sub[:, rel_c] = vis_act[r0:r1, ca0:ca1]
                    u_sub[:, rel_c] = u_act[r0:r1, ca0:ca1]
                    v_sub[:, rel_c] = v_act[r0:r1, ca0:ca1]
                    z_sub[:, rel_c] = pc_z[r0:r1, ca0:ca1]
                    x_sub[:, rel_c] = pc_x[r0:r1, ca0:ca1]
                    y_sub[:, rel_c] = pc_y[r0:r1, ca0:ca1]

                dist_sub = np.sqrt(x_sub * x_sub + y_sub * y_sub + z_sub * z_sub)
                cos_sub = np.float32(cos_num) / (dist_sub + np.float32(1e-6))
                vis_sub &= cos_sub > np.float32(0.15)
                if not np.any(vis_sub):
                    continue

                d_u = np.minimum(u_sub, np.float32(im_w - 1) - u_sub)
                d_v = np.minimum(v_sub, np.float32(im_h - 1) - v_sub)
                t_b = np.clip((np.minimum(d_u, d_v) - np.float32(8.0)) / np.float32(45.0), 0.0, 1.0)
                w_border = t_b * t_b * (np.float32(3.0) - np.float32(2.0) * t_b)
                w_sub = np.where(
                    vis_sub,
                    w_border * (cos_sub ** 3) / (dist_sub + np.float32(0.1)),
                    np.float32(0.0),
                )

                if len(obs_aabbs_f32) > 0 or len(fg_pts_world) > 0:
                    sh_s, sw_s = vis_sub.shape
                    if sh_s >= 16 and sw_s >= 16:
                        vis_4 = vis_sub[::4, ::4]
                        rr4, cc4 = np.where(vis_4)
                        if len(rr4) > 0:
                            u_4 = u_sub[::4, ::4][rr4, cc4]
                            v_4 = v_sub[::4, ::4][rr4, cc4]
                            z_4 = z_sub[::4, ::4][rr4, cc4]
                            if len(obs_aabbs_f32) > 0:
                                s_4 = s_coords[c0 + cc4 * 4]
                                pts_lay_4 = np.column_stack(
                                    [A[0] + s_4 * T[0], A[1] + s_4 * T[1], z_coords[r0 + rr4 * 4]]
                                )
                                obs_4 = _check_3d_obstacle_occlusion(cam_lay_3d, pts_lay_4, obstacles_list, delta_m=0.06)
                            else:
                                obs_4 = np.zeros(len(rr4), dtype=bool)
                            zbuf_4 = _check_fg_zbuffer_occlusion(
                                cam["R"], cam["t"], K_use, im_w, im_h, u_4, v_4, z_4, delta_m=0.08
                            )
                            fg_occ_4 = obs_4 | zbuf_4
                            if np.any(fg_occ_4):
                                occ_grid = np.zeros(vis_4.shape, dtype=np.uint8)
                                occ_grid[rr4[fg_occ_4], cc4[fg_occ_4]] = 1
                                occ_full = cv2.resize(
                                    occ_grid, (sw_s, sh_s), interpolation=cv2.INTER_NEAREST
                                ).astype(bool)
                                w_sub[vis_sub & occ_full] *= np.float32(1e-4)
                    else:
                        rr_v, cc_v = np.where(vis_sub)
                        u_v = u_sub[rr_v, cc_v]
                        v_v = v_sub[rr_v, cc_v]
                        z_v = z_sub[rr_v, cc_v]
                        if len(obs_aabbs_f32) > 0:
                            s_v = s_coords[c0 + cc_v]
                            pts_lay_v = np.column_stack(
                                [A[0] + s_v * T[0], A[1] + s_v * T[1], z_coords[r0 + rr_v]]
                            )
                            obs_occ = _check_3d_obstacle_occlusion(cam_lay_3d, pts_lay_v, obstacles_list, delta_m=0.06)
                        else:
                            obs_occ = np.zeros(len(u_v), dtype=bool)
                        zbuf_occ = _check_fg_zbuffer_occlusion(
                            cam["R"], cam["t"], K_use, im_w, im_h, u_v, v_v, z_v, delta_m=0.08
                        )
                        fg_occ = obs_occ | zbuf_occ
                        if np.any(fg_occ):
                            w_sub[rr_v[fg_occ], cc_v[fg_occ]] *= np.float32(1e-4)

                map_x = np.where(vis_sub, u_sub, np.float32(-1.0)).astype(np.float32, copy=False)
                map_y = np.where(vis_sub, v_sub, np.float32(-1.0)).astype(np.float32, copy=False)
                c_sub = cv2.remap(
                    img_rgb,
                    map_x,
                    map_y,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                ).astype(np.float32)

                accum_color[r0:r1, c0:c1] += c_sub * w_sub[..., None]
                accum_weight[r0:r1, c0:c1] += w_sub

            wall_patch = np.full((h_bake, w_bake, 3), 220, dtype=np.uint8)
            has_unoccluded = accum_weight >= 1e-2
            has_any = accum_weight > 1e-6
            if np.any(has_unoccluded):
                unocc_rgb = accum_color[has_unoccluded] / accum_weight[has_unoccluded, None]
                wall_patch[:, :] = np.median(np.clip(unocc_rgb, 0.0, 255.0), axis=0).astype(np.uint8)
                wall_patch[has_unoccluded] = np.clip(np.round(unocc_rgb), 0, 255).astype(np.uint8)
                wall_mask = has_unoccluded.astype(np.uint8) * 255
            elif np.any(has_any):
                wall_patch[has_any] = np.clip(
                    np.round(accum_color[has_any] / accum_weight[has_any, None]), 0, 255
                ).astype(np.uint8)
                wall_mask = has_any.astype(np.uint8) * 255
            else:
                wall_mask = np.zeros((h_bake, w_bake), dtype=np.uint8)

            if np.any(wall_mask == 0) and np.any(wall_mask > 0):
                if h_bake > 180 and w_bake > 140:
                    inp_scale = 4 if max(h_bake, w_bake) > 400 else 2
                    inp_rad = 3 if inp_scale == 4 else 4
                    sh_w = max(32, w_bake // inp_scale)
                    sh_h = max(32, h_bake // inp_scale)
                    small_patch = cv2.resize(wall_patch, (sh_w, sh_h), interpolation=cv2.INTER_AREA)
                    small_mask = cv2.resize((wall_mask == 0).astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST)
                    small_inp = cv2.inpaint(small_patch, small_mask, inpaintRadius=inp_rad, flags=cv2.INPAINT_TELEA)
                    up_inp = cv2.resize(small_inp, (w_bake, h_bake), interpolation=cv2.INTER_LINEAR)
                    inpainted = np.where((wall_mask == 0)[..., None], up_inp, wall_patch)
                else:
                    inpainted = cv2.inpaint(
                        wall_patch,
                        (wall_mask == 0).astype(np.uint8),
                        inpaintRadius=7,
                        flags=cv2.INPAINT_TELEA,
                    )
                # Smoothly feather the occluded-to-unoccluded boundary so no sharp fixture silhouette remains
                occ_float = (wall_mask == 0).astype(np.float32)
                occ_soft = cv2.GaussianBlur(occ_float, (15, 15), 4.0)[..., None]
                smooth_bg = cv2.GaussianBlur(inpainted, (21, 21), 6.0)
                wall_patch = np.clip(
                    np.round((1.0 - occ_soft) * inpainted + occ_soft * smooth_bg),
                    0,
                    255,
                ).astype(np.uint8)
            wall_patch = _enhance_atlas_patch_detail(wall_patch, wall_mask > 0)
            if (h_bake, w_bake) != (wall_h_px, w_px):
                wall_patch = cv2.resize(wall_patch, (w_px, wall_h_px), interpolation=cv2.INTER_LINEAR)

            atlas[0:wall_h_px, col_start:col_end] = wall_patch

            # 3D vertices and UV for wall i
            i0 = len(verts_3d)
            verts_3d.append([A[0], A[1], 0.0])
            verts_3d.append([B[0], B[1], 0.0])
            verts_3d.append([B[0], B[1], height_m])
            verts_3d.append([A[0], A[1], height_m])

            uvs.append([u_start, 0.40])
            uvs.append([u_end, 0.40])
            uvs.append([u_end, 1.00])
            uvs.append([u_start, 1.00])

            faces.append([i0 + 0, i0 + 2, i0 + 1])
            faces.append([i0 + 0, i0 + 3, i0 + 2])

        # 2. Bake Floor with coherent temporal clustering & soft feathering
        floor_row_start = int(tex_h * 0.62)
        floor_row_end = tex_h - 10
        floor_col_start = 10
        floor_col_end = tex_w - 10
        f_w = floor_col_end - floor_col_start
        f_h = floor_row_end - floor_row_start
        f_bake_scale = 1
        fw_bake = max(1, (f_w + f_bake_scale - 1) // f_bake_scale)
        fh_bake = max(1, (f_h + f_bake_scale - 1) // f_bake_scale)

        min_x, max_x = float(xy[:, 0].min()), float(xy[:, 0].max())
        min_y, max_y = float(xy[:, 1].min()), float(xy[:, 1].max())
        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)

        xs = (min_x + (np.arange(fw_bake) / fw_bake) * span_x).astype(np.float32)
        ys = (max_y - (np.arange(fh_bake) / fh_bake) * span_y).astype(np.float32)
        row0_floor_lay = np.column_stack([xs, np.full(fw_bake, ys[0], dtype=np.float32), np.zeros(fw_bake, dtype=np.float32)])
        row0_floor_w = layout_to_world(row0_floor_lay.astype(np.float64)).astype(np.float32)
        e_y_w = (
            layout_to_world(np.array([[0.0, 1.0, 0.0]])) - layout_to_world(np.zeros((1, 3)))
        )[0].astype(np.float32)
        dy_row = (ys - ys[0]).astype(np.float32)
        N_floor = np.array([0.0, 0.0, 1.0])
        N_w = layout_to_world(N_floor.reshape(1, 3)) - layout_to_world(np.zeros((1, 3)))
        N_w = N_w[0] / max(1e-6, float(np.linalg.norm(N_w[0])))

        mid_floor_layout = np.array([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0, 0.0])
        mid_floor_w = layout_to_world(mid_floor_layout.reshape(1, 3))[0]
        mid_floor_w32 = mid_floor_w.astype(np.float32, copy=False)

        floor_cams = []
        for cam in all_keyframes:
            D = cam["t"] - mid_floor_w
            dist = np.linalg.norm(D)
            cos_a = float(np.dot(D, N_w) / (dist + 1e-6))
            cam_z = cam["R"][:, 2]
            cos_opt = float(-np.dot(cam_z, D) / (dist + 1e-6))
            if cos_a > 0.25 and cos_opt > 0.25:
                floor_cams.append(cam)

        selected_floor_cluster = _find_coherent_camera_cluster(floor_cams)
        if not selected_floor_cluster:
            selected_floor_cluster = floor_cams if floor_cams else all_keyframes[::10]

        stride = max(1, len(selected_floor_cluster) // max_cameras_per_surface)
        cams_to_use_floor = selected_floor_cluster[::stride]

        accum_color_f = np.zeros((fh_bake, fw_bake, 3), dtype=np.float32)
        accum_weight_f = np.zeros((fh_bake, fw_bake), dtype=np.float32)

        N_w32_f = N_w.astype(np.float32, copy=False)
        for cam in cams_to_use_floor:
            img_rgb = _get_cam_rgb(cam["path"])
            if img_rgb is None:
                continue
            im_h, im_w = img_rgb.shape[:2]
            K_use = _scale_intrinsics(K, calib_w, calib_h, im_w, im_h)

            cam_t32 = cam["t"].astype(np.float32, copy=False)
            cam_R32 = cam["R"].astype(np.float32, copy=False)
            cos_num_f = float(np.dot(cam_t32 - mid_floor_w32, N_w32_f))
            if cos_num_f <= 0.0:
                continue

            p_cam_col = (row0_floor_w - cam_t32) @ cam_R32
            d_row_cam = dy_row[:, None] * (e_y_w @ cam_R32)[None, :]
            pc_z = p_cam_col[None, :, 2] + d_row_cam[:, None, 2]
            vis_2d = pc_z > np.float32(0.2)
            if not np.any(vis_2d):
                continue

            pc_x = p_cam_col[None, :, 0] + d_row_cam[:, None, 0]
            pc_y = p_cam_col[None, :, 1] + d_row_cam[:, None, 1]
            inv_z = np.float32(1.0) / np.maximum(pc_z, np.float32(0.2))
            u_2d = np.float32(K_use[0, 0]) * (pc_x * inv_z) + np.float32(K_use[0, 2])
            v_2d = np.float32(K_use[1, 1]) * (pc_y * inv_z) + np.float32(K_use[1, 2])
            vis_2d &= (
                (u_2d >= np.float32(8.0))
                & (u_2d < np.float32(im_w - 8))
                & (v_2d >= np.float32(8.0))
                & (v_2d < np.float32(im_h - 8))
            )
            if not np.any(vis_2d):
                continue

            rows_vis = np.where(np.any(vis_2d, axis=1))[0]
            cols_vis = np.where(np.any(vis_2d, axis=0))[0]
            r0, r1 = int(rows_vis[0]), int(rows_vis[-1]) + 1
            c0, c1 = int(cols_vis[0]), int(cols_vis[-1]) + 1

            vis_sub = vis_2d[r0:r1, c0:c1]
            u_sub = u_2d[r0:r1, c0:c1]
            v_sub = v_2d[r0:r1, c0:c1]
            x_sub = pc_x[r0:r1, c0:c1]
            y_sub = pc_y[r0:r1, c0:c1]
            z_sub = pc_z[r0:r1, c0:c1]
            dist_sub = np.sqrt(x_sub * x_sub + y_sub * y_sub + z_sub * z_sub)
            cos_sub = np.float32(cos_num_f) / (dist_sub + np.float32(1e-6))
            vis_sub &= cos_sub > np.float32(0.15)
            if not np.any(vis_sub):
                continue

            d_u = np.minimum(u_sub, np.float32(im_w - 1) - u_sub)
            d_v = np.minimum(v_sub, np.float32(im_h - 1) - v_sub)
            t_b = np.clip((np.minimum(d_u, d_v) - np.float32(8.0)) / np.float32(45.0), 0.0, 1.0)
            w_border = t_b * t_b * (np.float32(3.0) - np.float32(2.0) * t_b)
            w_sub = np.where(
                vis_sub,
                w_border * (cos_sub ** 3) / (dist_sub + np.float32(0.1)),
                np.float32(0.0),
            )

            map_x = np.where(vis_sub, u_sub, np.float32(-1.0)).astype(np.float32, copy=False)
            map_y = np.where(vis_sub, v_sub, np.float32(-1.0)).astype(np.float32, copy=False)
            c_sub = cv2.remap(
                img_rgb,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(np.float32)

            accum_color_f[r0:r1, c0:c1] += c_sub * w_sub[..., None]
            accum_weight_f[r0:r1, c0:c1] += w_sub

        floor_patch = np.full((fh_bake, fw_bake, 3), 215, dtype=np.uint8)
        has_w_f = accum_weight_f > 1e-4
        if np.any(has_w_f):
            floor_patch[has_w_f] = np.clip(
                np.round(accum_color_f[has_w_f] / accum_weight_f[has_w_f, None]), 0, 255
            ).astype(np.uint8)

        floor_mask = has_w_f.astype(np.uint8) * 255
        if np.any(floor_mask == 0) and np.any(floor_mask > 0):
            if fh_bake > 180 and fw_bake > 180:
                inp_scale = 4 if max(fh_bake, fw_bake) > 400 else 2
                sh_fw = max(32, fw_bake // inp_scale)
                sh_fh = max(32, fh_bake // inp_scale)
                small_fp = cv2.resize(floor_patch, (sh_fw, sh_fh), interpolation=cv2.INTER_AREA)
                small_fm = cv2.resize((floor_mask == 0).astype(np.uint8), (sh_fw, sh_fh), interpolation=cv2.INTER_NEAREST)
                small_finp = cv2.inpaint(small_fp, small_fm, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
                up_finp = cv2.resize(small_finp, (fw_bake, fh_bake), interpolation=cv2.INTER_LINEAR)
                floor_patch = np.where((floor_mask == 0)[..., None], up_finp, floor_patch)
            else:
                floor_patch = cv2.inpaint(
                    floor_patch,
                    (floor_mask == 0).astype(np.uint8),
                    inpaintRadius=5,
                    flags=cv2.INPAINT_TELEA,
                )
        floor_patch = _enhance_atlas_patch_detail(floor_patch, floor_mask > 0)
        if (fh_bake, fw_bake) != (f_h, f_w):
            floor_patch = cv2.resize(floor_patch, (f_w, f_h), interpolation=cv2.INTER_LINEAR)

        atlas[floor_row_start:floor_row_end, floor_col_start:floor_col_end] = floor_patch

        # Floor 3D vertices and UV
        u_f_min = floor_col_start / tex_w
        u_f_max = floor_col_end / tex_w
        v_f_min = 1.0 - (floor_row_end / tex_h)
        v_f_max = 1.0 - (floor_row_start / tex_h)

        base_floor = len(verts_3d)
        for p in xy:
            verts_3d.append([float(p[0]), float(p[1]), 0.0])
            u_p = u_f_min + (p[0] - min_x) / span_x * (u_f_max - u_f_min)
            v_p = v_f_min + (p[1] - min_y) / span_y * (v_f_max - v_f_min)
            uvs.append([u_p, v_p])

        for tri in triangulate_floor_xy(xy):
            faces.append(
                [base_floor + int(tri[0]), base_floor + int(tri[1]), base_floor + int(tri[2])]
            )

        obstacles = layout.get("obstacles") if isinstance(layout, dict) else None
        if isinstance(obstacles, list) and obstacles:
            sw_r0 = max(wall_h_px, floor_row_start - 12)
            sw_r1 = min(tex_h, floor_row_start - 2)
            if sw_r1 > sw_r0:
                atlas[sw_r0:sw_r1, 10:50] = np.array([195, 208, 222], dtype=np.uint8)
                u_fix = 30.0 / tex_w
                v_fix = 1.0 - (0.5 * (sw_r0 + sw_r1) / tex_h)
            else:
                u_fix, v_fix = 0.5, 0.39
            for obs in obstacles:
                if not isinstance(obs, dict):
                    continue
                bmin = obs.get("bbox_min")
                bmax = obs.get("bbox_max")
                if (
                    not isinstance(bmin, (list, tuple))
                    or not isinstance(bmax, (list, tuple))
                    or len(bmin) < 3
                    or len(bmax) < 3
                ):
                    continue
                try:
                    ox0, oy0, oz0 = float(bmin[0]), float(bmin[1]), max(0.0, float(bmin[2]))
                    ox1, oy1, oz1 = float(bmax[0]), float(bmax[1]), min(height_m - 0.10, float(bmax[2]))
                except (TypeError, ValueError):
                    continue
                if ox1 - ox0 < 0.05 or oy1 - oy0 < 0.05 or oz1 - oz0 < 0.05:
                    continue
                ob = len(verts_3d)
                verts_3d.extend(
                    [
                        [ox0, oy0, oz0],
                        [ox1, oy0, oz0],
                        [ox1, oy1, oz0],
                        [ox0, oy1, oz0],
                        [ox0, oy0, oz1],
                        [ox1, oy0, oz1],
                        [ox1, oy1, oz1],
                        [ox0, oy1, oz1],
                    ]
                )
                for _ in range(8):
                    uvs.append([u_fix, v_fix])
                faces.extend(
                    [
                        [ob + 0, ob + 1, ob + 5],
                        [ob + 0, ob + 5, ob + 4],
                        [ob + 1, ob + 2, ob + 6],
                        [ob + 1, ob + 6, ob + 5],
                        [ob + 2, ob + 3, ob + 7],
                        [ob + 2, ob + 7, ob + 6],
                        [ob + 3, ob + 0, ob + 4],
                        [ob + 3, ob + 4, ob + 7],
                        [ob + 4, ob + 5, ob + 6],
                        [ob + 4, ob + 6, ob + 7],
                        [ob + 0, ob + 2, ob + 1],
                        [ob + 0, ob + 3, ob + 2],
                    ]
                )

        # Save atlas image as PNG for 2D inspection
        atlas_path = os.path.join(session_dir, "room_model_texture_atlas.png")
        cv2.imwrite(atlas_path, cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])

        # 3. Export GLB with PBR material
        verts_y_up = z_up_to_gltf_y_up(np.asarray(verts_3d, dtype=float))
        faces_arr = np.asarray(faces, dtype=np.int32)
        uvs_arr = np.asarray(uvs, dtype=float)

        pil_atlas = Image.fromarray(atlas)
        pil_atlas.format = "JPEG"
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=pil_atlas,
            roughnessFactor=0.85,
            metallicFactor=0.05,
        )
        vis = trimesh.visual.TextureVisuals(uv=uvs_arr, material=mat, image=pil_atlas)
        tm = trimesh.Trimesh(vertices=verts_y_up, faces=faces_arr, visual=vis, process=False)

        tmp_glb = os.path.join(session_dir, "room_model_texture.tmp.glb")
        final_glb = os.path.join(session_dir, "room_model_texture.glb")
        textured_alias_glb = os.path.join(session_dir, "room_model_textured.glb")

        tm.export(tmp_glb, file_type="glb")
        if not os.path.isfile(tmp_glb) or os.path.getsize(tmp_glb) == 0:
            return None

        os.replace(tmp_glb, final_glb)
        try:
            import shutil
            shutil.copy2(final_glb, textured_alias_glb)
        except OSError:
            pass
        logger.info("Exported textured room model: %s (%d bytes)", final_glb, os.path.getsize(final_glb))
        return final_glb

    except Exception:
        logger.exception("export_room_model_texture_glb failed for %s", session_dir)
        return None
