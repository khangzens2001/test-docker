import json
import os
import shutil
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import List, Optional

import boto3
import gdown
import numpy as np
import open3d as o3d
import requests
import torch
from botocore.config import Config
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


APP_NAME = "VGGT Room3D Extended Backend"
BASE_DIR = os.getenv("BASE_DIR", "/app/vggt_room3d_jobs")
MODEL_ID = "facebook/VGGT-1B-Commercial"
DEFAULT_HARD_MAX_POINTS = 300_000_000
R2_BUCKET = os.getenv("R2_BUCKET", "3d-ply")
R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID", "")
R2_ENDPOINT_URL = os.getenv("R2_ENDPOINT_URL") or (f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com" if R2_ACCOUNT_ID else "")
R2_PRESIGN_EXPIRES = int(os.getenv("R2_PRESIGN_EXPIRES", str(3 * 24 * 60 * 60)))
DEFAULT_CONF_THRESHOLD = 1.0
DEFAULT_CLEAN_VOXEL = 0.012
DEFAULT_CLEAN_STAT_NEIGHBORS = 16
DEFAULT_CLEAN_STAT_STD = 2.8

os.makedirs(BASE_DIR, exist_ok=True)
app = FastAPI(title=APP_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    dtype = torch.float32

model = None


def get_model():
    global model
    if model is None:
        print(f"Loading VGGT model: {MODEL_ID}")
        print("Device:", device)
        print("Dtype:", dtype)
        model = VGGT.from_pretrained(MODEL_ID).to(device)
        model.eval()
        print("VGGT loaded.")
    return model


def is_image(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))


def safe_name(filename: str) -> str:
    return os.path.basename(filename).replace(" ", "_")


def safe_object_part(value: str) -> str:
    value = str(value or "item")
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in value).strip("_")
    return cleaned or "item"


def clean_stem(path: Path) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem).strip("_")
    return cleaned or "point_cloud"


def get_r2_client():
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    if not R2_ENDPOINT_URL or not access_key or not secret_key:
        raise RuntimeError("Missing R2 config. Set R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY before starting uvicorn.")
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT_URL,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def upload_to_r2(local_path: str, key: str) -> dict:
    client = get_r2_client()
    with open(local_path, "rb") as f:
        client.put_object(
            Bucket=R2_BUCKET,
            Key=key,
            Body=f,
            ContentType="application/octet-stream",
        )
    head = client.head_object(Bucket=R2_BUCKET, Key=key)
    url = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": R2_BUCKET, "Key": key},
        ExpiresIn=R2_PRESIGN_EXPIRES,
    )
    return {
        "bucket": R2_BUCKET,
        "key": key,
        "size": int(head.get("ContentLength", os.path.getsize(local_path))),
        "etag": str(head.get("ETag", "")).strip('\"'),
        "presigned_url": url,
        "expires_in": R2_PRESIGN_EXPIRES,
    }


def upload_cleaned_images_to_r2(image_paths: List[str], batch_id: str, job_id: str) -> List[str]:
    urls: List[str] = []
    object_prefix = f"{safe_object_part(batch_id)}/{job_id}"
    for img_path in sorted(image_paths):
        if not os.path.exists(img_path):
            continue
        try:
            name = safe_name(os.path.basename(img_path))
            res = upload_to_r2(img_path, f"cleaned_images/{object_prefix}/{name}")
            if res.get("presigned_url"):
                urls.append(res["presigned_url"])
        except Exception as e:
            print(f"[CleanedUpload] Warning failed to upload {img_path}: {e}", flush=True)
    return urls


def clean_ply_file(path: str, output_dir: str, voxel: float, stat_neighbors: int, stat_std: float) -> dict:
    input_path = Path(path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pcd = o3d.io.read_point_cloud(str(input_path))
    if pcd.is_empty():
        raise RuntimeError(f"Cannot read point cloud or file has no points: {input_path}")

    original_points = len(pcd.points)
    pcd = pcd.remove_non_finite_points(remove_nan=True, remove_infinite=True)
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    after_voxel_points = len(pcd.points)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=stat_neighbors, std_ratio=stat_std)

    output_path = out_dir / f"{clean_stem(input_path)}_clean.ply"
    o3d.io.write_point_cloud(str(output_path), pcd, write_ascii=False, compressed=False)
    report = {
        "input": str(input_path),
        "output": str(output_path),
        "mode": "ultra_fast",
        "original_points": original_points,
        "after_voxel_points": after_voxel_points,
        "output_points": len(pcd.points),
        "settings": {"voxel": voxel, "stat_neighbors": stat_neighbors, "stat_std": stat_std},
    }
    report_path = out_dir / f"{clean_stem(input_path)}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def rotation_from_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source /= np.linalg.norm(source) + 1e-9
    target /= np.linalg.norm(target) + 1e-9

    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    cross_norm = np.linalg.norm(cross)
    if cross_norm < 1e-9:
        if dot > 0:
            return np.eye(3)
        # 180-degree rotation around an axis orthogonal to source
        ortho = np.array([1.0, 0.0, 0.0]) if abs(source[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, ortho)
        axis /= np.linalg.norm(axis) + 1e-9
        k = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        return np.eye(3) + 2.0 * (k @ k)

    vx = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ])
    return np.eye(3) + vx + vx @ vx * ((1.0 - dot) / (cross_norm ** 2))


def angle_to_axis(vector: np.ndarray) -> tuple[int, float]:
    vector = vector / (np.linalg.norm(vector) + 1e-9)
    axis = int(np.argmax(np.abs(vector)))
    angle = np.degrees(np.arccos(np.clip(abs(vector[axis]), -1.0, 1.0)))
    return axis, float(angle)


def fit_plane_svd(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    return normal / (np.linalg.norm(normal) + 1e-9)


def detect_floor_normal(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    camera_centers: Optional[np.ndarray] = None,
    floor_pts: Optional[np.ndarray] = None,
    ceiling_pts: Optional[np.ndarray] = None,
    max_sample: int = 80_000,
):
    """
    Finds the true Floor -> Ceiling unit vector `up_vec` at ANY room tilt (0..90 deg)
    using 3D sequential multi-plane RANSAC + Ceiling-vs-Floor signature:
      - Ceiling end: flattest white/bright slab (high luminance & light hotspots)
        with LOW interior clutter just below it.
      - Floor end: opposite planar slab with furniture/clutter sitting above it.
      - Camera trajectory (if available): human walking plane is perpendicular
        to `up_vec` (smallest camera-height variance).
    """
    rng = np.random.default_rng(7)
    sample = points
    sample_cols = colors
    if len(sample) > max_sample:
        idx = rng.choice(len(sample), max_sample, replace=False)
        sample = sample[idx]
        if sample_cols is not None and len(sample_cols) == len(points):
            sample_cols = sample_cols[idx]

    diagonal = float(np.linalg.norm(np.ptp(sample, axis=0)))
    threshold = max(diagonal * 0.010, 0.018)

    # 1. Extract top 8 largest 3D planes via sequential RANSAC (tilt-invariant)
    rem = np.arange(len(sample))
    planes = []
    for _ in range(8):
        if len(rem) < 500:
            break
        rp = sample[rem]
        best_cnt, best_inl = 0, None
        for _ in range(400):
            a, b, c = rp[rng.choice(len(rp), 3, replace=False)]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n /= nn
            inl = np.abs((rp - a) @ n) < threshold
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best_cnt, best_inl = cnt, inl
        if best_cnt < 400 or best_inl is None:
            break
        inl_pts = rp[best_inl]
        n_ref = fit_plane_svd(inl_pts)
        planes.append((n_ref, best_cnt))
        rem = rem[~best_inl]

    if not planes:
        return 1, np.array([0.0, -1.0, 0.0]), 0, len(sample), 0.0, threshold

    # Camera trajectory horizontal-plane spread (optional physical tie-breaker)
    cam_spreads = None
    if camera_centers is not None and len(camera_centers) >= 4:
        cam_c = np.asarray(camera_centers, dtype=np.float64)
        cam_c = cam_c - cam_c.mean(axis=0)
        cam_span = float(np.linalg.norm(np.ptp(cam_c, axis=0)))
        if cam_span > 0.20:
            cam_spreads = (cam_c, cam_span)

    col_arr = None
    if sample_cols is not None and len(sample_cols) == len(sample):
        col_arr = np.asarray(sample_cols, dtype=np.float64)
        if col_arr.max() > 1.5:
            col_arr = col_arr / 255.0

    best_score = -1.0
    best_up = np.array([0.0, 0.0, 1.0])
    best_cnt_out = 0

    has_sem_floor = floor_pts is not None and len(floor_pts) >= 50
    has_sem_ceil = ceiling_pts is not None and len(ceiling_pts) >= 50
    f_arr = np.asarray(floor_pts, dtype=np.float64) if has_sem_floor else None
    c_arr = np.asarray(ceiling_pts, dtype=np.float64) if has_sem_ceil else None

    for n, cnt in planes:
        proj = sample @ n
        lo, hi = np.percentile(proj, [2, 98])
        span = max(float(hi - lo), 0.4)
        m_lo = proj <= lo + 0.12 * span
        m_hi = proj >= hi - 0.12 * span

        flat_lo = float((np.abs(proj[m_lo] - np.median(proj[m_lo])) < 0.035).mean()) if m_lo.any() else 0.0
        flat_hi = float((np.abs(proj[m_hi] - np.median(proj[m_hi])) < 0.035).mean()) if m_hi.any() else 0.0
        br_lo = float((col_arr[m_lo].mean(axis=1) > 0.88).mean()) if (col_arr is not None and m_lo.any()) else 0.0
        br_hi = float((col_arr[m_hi].mean(axis=1) > 0.88).mean()) if (col_arr is not None and m_hi.any()) else 0.0
        near_lo = float(((proj > lo + 0.12 * span) & (proj <= lo + 0.30 * span)).mean())
        near_hi = float(((proj < hi - 0.12 * span) & (proj >= hi - 0.30 * span)).mean())

        cam_bonus = 1.0
        if cam_spreads is not None:
            cam_c, cam_span = cam_spreads
            vert_ratio = float(np.std(cam_c @ n)) / cam_span
            cam_bonus = 1.0 + max(0.0, 0.40 - vert_ratio) * 2.5

        sem_hi, sem_lo = 0.0, 0.0
        if has_sem_floor or has_sem_ceil:
            c_flat, f_flat = 0.0, 0.0
            c_med = f_med = 0.5 * (lo + hi)
            if c_arr is not None:
                cp = c_arr @ n
                c_med = float(np.median(cp))
                c_flat = max(0.0, 1.0 - float(np.std(cp)) / (0.15 * span))
            if f_arr is not None:
                fp = f_arr @ n
                f_med = float(np.median(fp))
                f_flat = max(0.0, 1.0 - float(np.std(fp)) / (0.15 * span))
            if c_arr is not None and f_arr is not None:
                sep = float(np.clip((c_med - f_med) / span, -1.0, 1.0))
                flat_w = 0.5 + 0.5 * (c_flat + f_flat)
                sem_hi = 20.0 * max(0.0, sep) * flat_w
                sem_lo = 20.0 * max(0.0, -sep) * flat_w
            elif c_arr is not None:
                pos = float(np.clip((c_med - 0.5 * (lo + hi)) / (0.5 * span), -1.0, 1.0))
                sem_hi = 15.0 * max(0.0, pos) * c_flat
                sem_lo = 15.0 * max(0.0, -pos) * c_flat
            else:
                pos = float(np.clip((0.5 * (lo + hi) - f_med) / (0.5 * span), -1.0, 1.0))
                sem_hi = 15.0 * max(0.0, pos) * f_flat
                sem_lo = 15.0 * max(0.0, -pos) * f_flat

        s_hi = sem_hi + cam_bonus * (flat_hi * (1.0 + 0.3 * br_hi) + 0.5 * flat_lo + 2.0 * max(0.0, near_lo - near_hi))
        s_lo = sem_lo + cam_bonus * (flat_lo * (1.0 + 0.3 * br_lo) + 0.5 * flat_hi + 2.0 * max(0.0, near_hi - near_lo))

        if s_hi > best_score:
            best_score, best_up, best_cnt_out = s_hi, n, cnt
        if s_lo > best_score:
            best_score, best_up, best_cnt_out = s_lo, -n, cnt

    up_axis, angle = angle_to_axis(best_up)
    return up_axis, best_up, best_cnt_out, len(sample), angle, threshold


def yaw_rotation_matrix(up_axis: int, angle_deg: float) -> np.ndarray:
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    if up_axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if up_axis == 1:
        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def detect_manhattan_yaw(points: np.ndarray, up_axis: int, max_sample: int = 220_000) -> float:
    rng = np.random.default_rng(11)
    sample = points
    if len(sample) > max_sample:
        sample = sample[rng.choice(len(sample), max_sample, replace=False)]

    axes = [axis for axis in range(3) if axis != up_axis]
    footprint = sample[:, axes]
    best_angle = 0.0
    best_area = float("inf")

    for angle in np.linspace(-45.0, 45.0, 361):
        theta = np.deg2rad(angle)
        c, s = np.cos(theta), np.sin(theta)
        rotated = footprint @ np.array([[c, -s], [s, c]]).T
        extent = rotated.max(axis=0) - rotated.min(axis=0)
        area = float(extent[0] * extent[1])
        if area < best_area:
            best_area = area
            best_angle = float(angle)

    return best_angle


def align_clean_ply_to_manhattan(
    path: str,
    extra_points: Optional[np.ndarray] = None,
    camera_centers: Optional[np.ndarray] = None,
    floor_pts: Optional[np.ndarray] = None,
    ceiling_pts: Optional[np.ndarray] = None,
) -> dict:
    clean_path = Path(path)
    pcd = o3d.io.read_point_cloud(str(clean_path))
    if pcd.is_empty():
        raise RuntimeError(f"Cannot read clean point cloud: {clean_path}")

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    center = points.mean(axis=0)
    up_axis, normal, inliers, candidates, floor_tilt, threshold = detect_floor_normal(
        points,
        colors=colors,
        camera_centers=camera_centers,
        floor_pts=floor_pts,
        ceiling_pts=ceiling_pts,
    )

    # Rotate detected Floor->Ceiling vector directly to canonical Z-up [0, 0, 1]
    z_target = np.array([0.0, 0.0, 1.0])
    level_rotation = rotation_from_vectors(normal, z_target)
    leveled = (points - center) @ level_rotation.T + center

    yaw_deg = detect_manhattan_yaw(leveled, 2)
    yaw_rotation = yaw_rotation_matrix(2, yaw_deg)
    aligned = (leveled - center) @ yaw_rotation.T + center
    floor_z = float(np.percentile(aligned[:, 2], 2))
    aligned[:, 2] -= floor_z

    combined_rotation = yaw_rotation @ level_rotation
    extra_aligned = None
    if extra_points is not None and len(extra_points) > 0:
        extra_aligned = (np.asarray(extra_points, dtype=np.float64) - center) @ combined_rotation.T + center
        extra_aligned[:, 2] -= floor_z

    # Overwrite the clean file so there is only one final PLY artifact.
    pcd.points = o3d.utility.Vector3dVector(aligned)
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)
        pcd.normals = o3d.utility.Vector3dVector(normals @ combined_rotation.T)
    if not o3d.io.write_point_cloud(str(clean_path), pcd, write_ascii=False, compressed=False):
        raise RuntimeError(f"Could not write Manhattan-aligned point cloud: {clean_path}")

    info = {
        "applied": True,
        "method": "floor_ransac_svd_and_min_area_yaw",
        "output": str(clean_path),
        "input_up_axis": "XYZ"[up_axis],
        "output_up_axis": "Z",
        "floor_normal_before": normal.tolist(),
        "floor_tilt_deg": float(floor_tilt),
        "floor_inliers": int(inliers),
        "floor_candidates": int(candidates),
        "plane_threshold": float(threshold),
        "yaw_correction_deg": float(yaw_deg),
        "z_floor_offset": floor_z,
    }
    report_path = clean_path.with_name(f"{clean_path.stem}_alignment.json")
    report_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    info["report_path"] = str(report_path)
    if extra_aligned is not None:
        info["_extra_aligned"] = extra_aligned
    info["_transform"] = (center, combined_rotation, floor_z)
    return info


def remove_stray_clusters_ply(
    ply_path: str,
    eps: float = 0.12,
    min_points: int = 25,
    min_cluster_ratio: float = 0.005,
) -> dict:
    """
    Removes isolated floating point clusters outside the main room using DBSCAN
    (in metric Manhattan coordinates). Always keeps at least the largest cluster.
    """
    pcd = o3d.io.read_point_cloud(ply_path)
    n_total = len(pcd.points)
    if n_total < 200:
        return {"applied": False, "reason": "too_few_points", "removed": 0}

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    valid_labels = labels[labels >= 0]
    if valid_labels.size == 0:
        return {"applied": False, "reason": "no_clusters", "removed": 0}

    unique_ids, counts = np.unique(valid_labels, return_counts=True)
    largest_id = int(unique_ids[np.argmax(counts)])
    min_keep_count = max(min_points, int(n_total * min_cluster_ratio))
    keep_ids = set(int(cid) for cid, cnt in zip(unique_ids, counts) if cnt >= min_keep_count)
    keep_ids.add(largest_id)

    keep_mask = np.isin(labels, list(keep_ids))
    removed = int(n_total - np.sum(keep_mask))
    if removed <= 0:
        return {"applied": False, "kept": n_total, "removed": 0}

    filtered = pcd.select_by_index(np.flatnonzero(keep_mask))
    o3d.io.write_point_cloud(ply_path, filtered, write_ascii=False, compressed=False)
    return {
        "applied": True,
        "clusters_kept": len(keep_ids),
        "kept_points": int(len(filtered.points)),
        "removed_points": removed,
    }


def zip_job(job_dir: str, job_id: str) -> str:
    zip_path = os.path.join(job_dir, f"{job_id}_result.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(job_dir):
            for file in files:
                full_path = os.path.join(root, file)
                if full_path == zip_path:
                    continue
                z.write(full_path, os.path.relpath(full_path, job_dir))
    return zip_path


def tensor_to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().float().numpy()
    return x


def write_binary_ply(path: str, points: np.ndarray, colors: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        vertex.tofile(f)


def export_point_cloud(
    predictions,
    image_names: list[str],
    out_dir: str,
    conf_threshold: float,
    max_points: int,
    hard_max_points: int,
    keep_masks: Optional[List[Optional[np.ndarray]]] = None,
    ply_filename: str = "project_point_cloud.ply",
    save_npz: bool = True,
) -> dict:
    max_points = min(int(max_points), int(hard_max_points), DEFAULT_HARD_MAX_POINTS)
    world_points = tensor_to_numpy(predictions["world_points"])
    world_conf = tensor_to_numpy(predictions["world_points_conf"])
    images = tensor_to_numpy(predictions["images"])

    pts_all, rgb_all, conf_all, obj_pts_all = [], [], [], []
    rescue_pts_all, rescue_rgb_all, rescue_conf_all = [], [], []
    per_view = {}
    for view_idx in range(world_points.shape[1]):
        pts = world_points[0, view_idx]
        conf = world_conf[0, view_idx]
        img = np.transpose(images[0, view_idx], (1, 2, 0))
        img = ((img + 1.0) * 127.5) if img.min() < 0 else (img * 255.0)
        img = np.clip(img, 0, 255).astype(np.uint8)
        finite_mask = np.isfinite(pts).all(axis=-1) & np.isfinite(conf)
        base_mask = finite_mask & (conf > conf_threshold)
        mask = base_mask
        km_valid = None
        if keep_masks is not None and view_idx < len(keep_masks) and keep_masks[view_idx] is not None:
            km = keep_masks[view_idx]
            if km.shape[:2] != mask.shape[:2]:
                import cv2
                km = cv2.resize(km.astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            km_valid = km
            mask = base_mask & km
            obj_mask = base_mask & (~km)
            if np.any(obj_mask):
                obj_pts_all.append(pts[obj_mask])
        name = image_names[view_idx] if view_idx < len(image_names) else f"view_{view_idx:03d}.jpg"
        safe_key = name.replace(".", "_").replace("/", "_").replace(" ", "_")
        per_view[f"view_points__{safe_key}"] = pts.astype(np.float32)
        per_view[f"view_conf__{safe_key}"] = conf.astype(np.float32)
        per_view[f"view_colors__{safe_key}"] = img.astype(np.uint8)
        if np.any(mask):
            pts_all.append(pts[mask])
            rgb_all.append(img[mask])
            conf_all.append(conf[mask])

        # Pass-2: keep ALL remaining finite low-confidence points (even conf near 0);
        # far-away flying outliers will be cropped by the trusted room bounding box below.
        if conf_threshold > 0:
            cand_mask = finite_mask & (~base_mask) & (conf > 0.0)
            if km_valid is not None:
                cand_mask = cand_mask & km_valid
            if np.any(cand_mask):
                rescue_pts_all.append(pts[cand_mask])
                rescue_rgb_all.append(img[cand_mask])
                rescue_conf_all.append(conf[cand_mask])

    if not pts_all:
        points = np.empty((0, 3), dtype=np.float32)
        colors = np.empty((0, 3), dtype=np.uint8)
        conf = np.empty((0,), dtype=np.float32)
        high_points = points
        high_colors = colors
    else:
        points = np.concatenate(pts_all, axis=0).astype(np.float32)
        colors = np.concatenate(rgb_all, axis=0).astype(np.uint8)
        conf = np.concatenate(conf_all, axis=0).astype(np.float32)
        high_points = points
        high_colors = colors

        if rescue_pts_all and len(points) >= 100:
            try:
                r_pts = np.concatenate(rescue_pts_all, axis=0).astype(np.float32)
                r_rgb = np.concatenate(rescue_rgb_all, axis=0).astype(np.uint8)
                r_conf = np.concatenate(rescue_conf_all, axis=0).astype(np.float32)

                # Crop out low-confidence points that fly outside the trusted room bounding box
                bb_min = np.percentile(points, 1, axis=0)
                bb_max = np.percentile(points, 99, axis=0)
                room_diag = float(np.linalg.norm(bb_max - bb_min))
                margin = max(0.05 * room_diag, 1e-4)
                in_room = np.all((r_pts >= (bb_min - margin)) & (r_pts <= (bb_max + margin)), axis=1)

                if np.any(in_room):
                    points = np.concatenate([points, r_pts[in_room]], axis=0)
                    colors = np.concatenate([colors, r_rgb[in_room]], axis=0)
                    conf = np.concatenate([conf, r_conf[in_room]], axis=0)
                    print(
                        f"[LowConfRescue] Kept {int(np.sum(in_room))}/{len(r_pts)} low-conf points inside room bounds "
                        f"(dropped {int(len(r_pts) - np.sum(in_room))} far outliers).",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[LowConfRescue] Warning (non-fatal): {exc}", flush=True)

    if len(points) > max_points:
        # Uniformly subsample instead of sorting by conf, so rescued low-conf regions are preserved
        rng = np.random.default_rng(42)
        idx = rng.choice(len(points), size=max_points, replace=False)
        points, colors, conf = points[idx], colors[idx], conf[idx]

    npz_path = os.path.join(out_dir, "project_point_cloud.npz")
    ply_path = os.path.join(out_dir, ply_filename)
    high_conf_ply_path = os.path.join(out_dir, f"{Path(ply_filename).stem}_highconf.ply")
    if save_npz:
        np.savez_compressed(
            npz_path,
            points=points,
            colors=colors,
            confidence=conf,
            image_names=np.array(image_names),
            **per_view,
        )
    write_binary_ply(ply_path, points, colors)
    if len(high_points) > max_points:
        h_idx = np.random.default_rng(42).choice(len(high_points), size=max_points, replace=False)
        write_binary_ply(high_conf_ply_path, high_points[h_idx], high_colors[h_idx])
    else:
        write_binary_ply(high_conf_ply_path, high_points, high_colors)
    excluded_points = (
        np.concatenate(obj_pts_all, axis=0).astype(np.float32)
        if obj_pts_all
        else np.empty((0, 3), dtype=np.float32)
    )
    return {
        "num_points": int(len(points)),
        "npz_path": npz_path,
        "ply_path": ply_path,
        "high_conf_ply_path": high_conf_ply_path,
        "max_points": int(max_points),
        "excluded_points": excluded_points,
    }


def prediction_shapes(predictions) -> dict:
    shapes = {}
    for key, value in predictions.items():
        if hasattr(value, "shape"):
            shapes[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        else:
            shapes[key] = str(type(value))
    return shapes


@app.get("/")
def home():
    return {"status": "ok", "app": APP_NAME, "device": device, "dtype": str(dtype), "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "model_loaded": model is not None}


def download_and_extract_zip(url: str, job_dir: str, dest_dir: str) -> List[str]:
    zip_path = os.path.join(job_dir, "temp_images.zip")
    
    # 1. Download the file
    print(f"Downloading ZIP from: {url}")
    if "drive.google.com" in url or "docs.google.com" in url:
        gdown.download(url, zip_path, quiet=True)
    else:
        response = requests.get(url, stream=True, timeout=600)
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    
    if not os.path.exists(zip_path) or os.path.getsize(zip_path) == 0:
        raise RuntimeError(f"Failed to download zip file from URL: {url}")
        
    # 2. Extract the file
    print(f"Extracting ZIP to: {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)
        
    # Clean up the downloaded ZIP
    try:
        os.remove(zip_path)
    except OSError:
        pass
        
    # 3. Find image paths
    image_extensions = (".jpg", ".jpeg", ".png", ".webp")
    image_paths = []
    
    for root, _, files in os.walk(dest_dir):
        for file in files:
            full_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                image_paths.append(full_path)
            
    return sorted(image_paths)


def run_inference_pipeline(
    image_paths: List[str],
    batch_id: str,
    metadata: list,
    conf_threshold: float,
    max_points: int,
    hard_max_points: int,
    max_images: Optional[int],
    clean_voxel: float,
    clean_stat_neighbors: int,
    clean_stat_std: float,
    job_id: str,
    job_dir: str,
    img_dir: str,
    out_dir: str,
    object_removal_info: Optional[dict] = None,
    cleaned_image_urls: Optional[List[str]] = None,
    filter_3d_structure: bool = False,
) -> dict:
    image_paths = sorted(image_paths)
    if max_images is not None and max_images > 0 and len(image_paths) > max_images:
        idx = np.linspace(0, len(image_paths) - 1, max_images, dtype=int)
        image_paths = [image_paths[i] for i in idx]
    if not image_paths:
        raise RuntimeError("No valid images found for processing")

    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    try:
        from floorplan_generator.core.image_preprocessor import preprocess_images_for_vggt

        image_paths = preprocess_images_for_vggt(image_paths, out_dir)
    except Exception as exc:
        print(f"[ImagePreproc] Warning: {exc}", flush=True)

    m = get_model()
    images = load_and_preprocess_images(image_paths).to(device)
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = m(images)
        else:
            predictions = m(images)

    torch.save(predictions, os.path.join(out_dir, "predictions.pt"))
    if device == "cuda":
        torch.cuda.empty_cache()

    sem_door_pts, sem_win_pts, sem_furn_pts, sem_floor_pts, sem_ceil_pts = None, None, None, None, None
    try:
        from floorplan_generator.core.opening_segmenter import extract_opening_points_from_views

        sem_door_pts, sem_win_pts, sem_furn_pts, sem_floor_pts, sem_ceil_pts = extract_opening_points_from_views(
            images=tensor_to_numpy(predictions["images"]),
            world_points=tensor_to_numpy(predictions["world_points"]),
            world_conf=tensor_to_numpy(predictions["world_points_conf"]),
            conf_threshold=conf_threshold,
            return_furniture=True,
            return_floor_ceiling=True,
        )
    except Exception as exc:
        print(f"[OpeningSegmenter] Warning: {exc}", flush=True)

    image_names = [os.path.basename(p) for p in image_paths]
    clean_dir = os.path.join(out_dir, "clean")
    os.makedirs(clean_dir, exist_ok=True)
    object_prefix = f"{safe_object_part(batch_id)}/{job_id}"

    # 1. Export, clean, align, and upload ORIGINAL (unfiltered) PLY
    cloud_info = export_point_cloud(
        predictions,
        image_names,
        out_dir,
        conf_threshold,
        max_points,
        hard_max_points,
        keep_masks=None,
        ply_filename="project_point_cloud.ply",
        save_npz=True,
    )
    orig_clean_dir = os.path.join(out_dir, "clean_original")
    clean_info = clean_ply_file(
        cloud_info["ply_path"],
        orig_clean_dir,
        clean_voxel,
        clean_stat_neighbors,
        clean_stat_std,
    )
    camera_centers = None
    if "pose_enc" in predictions:
        try:
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            pose_enc = predictions["pose_enc"]
            if torch.is_tensor(pose_enc):
                pose_enc = pose_enc.float()
            ext_t, _ = pose_encoding_to_extri_intri(pose_enc, tuple(images.shape[-2:]))
            ext = tensor_to_numpy(ext_t)[0]  # (N, 3, 4) world-to-cam [R | t]
            camera_centers = np.array(
                [-ext[i, :3, :3].T @ ext[i, :3, 3] for i in range(len(ext))],
                dtype=np.float64,
            )
        except Exception as exc:
            print(f"[CameraCenters] Warning: {exc}", flush=True)

    extra_sem_pts = None
    n_sem_door = 0
    n_sem_win = 0
    if sem_door_pts is not None or sem_win_pts is not None or sem_furn_pts is not None:
        d_arr = sem_door_pts if sem_door_pts is not None else np.empty((0, 3), dtype=np.float64)
        w_arr = sem_win_pts if sem_win_pts is not None else np.empty((0, 3), dtype=np.float64)
        f_arr = sem_furn_pts if sem_furn_pts is not None else np.empty((0, 3), dtype=np.float64)
        n_sem_door = len(d_arr)
        n_sem_win = len(w_arr)
        if len(d_arr) + len(w_arr) + len(f_arr) > 0:
            extra_sem_pts = np.vstack([d_arr, w_arr, f_arr])

    high_conf_clean_dir = os.path.join(out_dir, "clean_highconf")
    high_conf_clean_info = clean_ply_file(
        cloud_info["high_conf_ply_path"],
        high_conf_clean_dir,
        clean_voxel,
        clean_stat_neighbors,
        clean_stat_std,
    )

    alignment_info = align_clean_ply_to_manhattan(
        high_conf_clean_info["output"],
        extra_points=extra_sem_pts,
        camera_centers=camera_centers,
        floor_pts=sem_floor_pts,
        ceiling_pts=sem_ceil_pts,
    )
    manhattan_transform = alignment_info.pop("_transform", None)
    if manhattan_transform is not None:
        m_center, m_rot, m_floor_z = manhattan_transform
        orig_pcd = o3d.io.read_point_cloud(clean_info["output"])
        if not orig_pcd.is_empty():
            o_pts = np.asarray(orig_pcd.points)
            o_aligned = (o_pts - m_center) @ m_rot.T + m_center
            o_aligned[:, 2] -= m_floor_z
            orig_pcd.points = o3d.utility.Vector3dVector(o_aligned)
            if orig_pcd.has_normals():
                o_norms = np.asarray(orig_pcd.normals)
                orig_pcd.normals = o3d.utility.Vector3dVector(o_norms @ m_rot.T)
            o3d.io.write_point_cloud(clean_info["output"], orig_pcd, write_ascii=False, compressed=False)

    try:
        cluster_info_high = remove_stray_clusters_ply(high_conf_clean_info["output"])
        print(f"[StrayClusterFilter:HighConf] {cluster_info_high}", flush=True)
    except Exception as exc:
        print(f"[StrayClusterFilter:HighConf] Warning (non-fatal): {exc}", flush=True)

    try:
        cluster_info_orig = remove_stray_clusters_ply(clean_info["output"])
        print(f"[StrayClusterFilter:Original] {cluster_info_orig}", flush=True)
    except Exception as exc:
        print(f"[StrayClusterFilter:Original] Warning (non-fatal): {exc}", flush=True)

    try:
        from floorplan_generator.core.hole_filler import fill_enclosed_planar_holes_ply

        hole_fill_high = fill_enclosed_planar_holes_ply(high_conf_clean_info["output"])
        print(f"[PlanarHoleFill:HighConf] {hole_fill_high}", flush=True)
        hole_fill_info = fill_enclosed_planar_holes_ply(clean_info["output"])
        print(f"[PlanarHoleFill:Original] {hole_fill_info}", flush=True)
    except Exception as exc:
        print(f"[PlanarHoleFill] Warning (non-fatal): {exc}", flush=True)
    extra_aligned = alignment_info.pop("_extra_aligned", None)
    aligned_door_pts = None
    aligned_win_pts = None
    aligned_furn_pts = None
    if sem_door_pts is not None or sem_win_pts is not None or sem_furn_pts is not None:
        if extra_aligned is not None and len(extra_aligned) > 0:
            aligned_door_pts = extra_aligned[:n_sem_door]
            aligned_win_pts = extra_aligned[n_sem_door : n_sem_door + n_sem_win]
            aligned_furn_pts = extra_aligned[n_sem_door + n_sem_win :]
        else:
            aligned_door_pts = np.empty((0, 3), dtype=np.float64)
            aligned_win_pts = np.empty((0, 3), dtype=np.float64)
            aligned_furn_pts = np.empty((0, 3), dtype=np.float64)
    original_r2 = upload_to_r2(
        clean_info["output"],
        f"ply_clean/{object_prefix}/project_point_cloud_original.ply",
    )
    original_glb_r2 = None
    try:
        from floorplan_generator.core.glb_exporter import pointcloud_to_glb

        orig_glb_path = os.path.join(orig_clean_dir, "project_point_cloud_original.glb")
        orig_glb_info = pointcloud_to_glb(clean_info["output"], orig_glb_path)
        if orig_glb_info and os.path.exists(orig_glb_path):
            original_glb_r2 = upload_to_r2(
                orig_glb_path,
                f"ply_clean/{object_prefix}/project_point_cloud_original.glb",
            )
            print(f"[OriginalGLB] {orig_glb_info}", flush=True)
    except Exception as exc:
        print(f"Warning: Failed to export original GLB: {exc}", flush=True)
    try:
        os.remove(cloud_info["ply_path"])
        os.remove(cloud_info["high_conf_ply_path"])
    except OSError:
        pass

    clean_ply_path = os.path.join(clean_dir, "project_point_cloud_clean.ply")
    clean_glb_path = os.path.join(clean_dir, "project_point_cloud_clean.glb")
    shutil.copy2(high_conf_clean_info["output"], clean_ply_path)

    # 2. Extract 2D Floorplan & outer wall polygon (vertices_world_m)
    room_metrics = None
    floorplan_files = {}
    verts_world = None
    try:
        from floorplan_generator.main import generate_floorplan_from_ply

        fp_result = generate_floorplan_from_ply(
            pointcloud_path=clean_ply_path,
            output_dir=clean_dir,
            project_name=safe_object_part(batch_id),
            sheet_size="A3",
            no_wall_slice=False,
            projection_view="xy_pos_z",
            alignment_mode="off",
            render_drawings=False,
            projection_mode="topdown",
        )
        room_metrics = fp_result.get("metrics")
        fp_files = fp_result.get("files", {})
        if isinstance(room_metrics, dict):
            verts_world = (
                room_metrics.get("projection_cleaning", {})
                .get("topdown", {})
                .get("vertices_world_m")
            )
            # Exact dimensions from RANSAC wall/floor/ceiling plane intersections + door detection
            try:
                from floorplan_generator.core.plane_layout import refine_room_metrics_with_planes

                room_metrics, verts_world = refine_room_metrics_with_planes(
                    clean_ply_path,
                    room_metrics,
                    door_pts=aligned_door_pts,
                    window_pts=aligned_win_pts,
                    furniture_pts=aligned_furn_pts,
                )
                if fp_files.get("metrics_json"):
                    with open(fp_files["metrics_json"], "w", encoding="utf-8") as f:
                        json.dump(room_metrics, f, ensure_ascii=False, indent=2)
                print(
                    f"[PlaneLayout] {room_metrics.get('layout_confidence')} "
                    f"doors={room_metrics.get('door_count', 0)} "
                    f"windows={room_metrics.get('window_count', 0)}",
                    flush=True,
                )
            except Exception as exc:
                print(f"Warning: RANSAC plane layout refinement failed: {exc}", flush=True)
                traceback.print_exc()

        if fp_files.get("metrics_json") and os.path.exists(fp_files["metrics_json"]):
            floorplan_files["metrics_json"] = upload_to_r2(
                fp_files["metrics_json"], f"ply_clean/{object_prefix}/metrics.json"
            )
    except Exception as exc:
        print(f"Warning: Failed to extract 2D floorplan metrics on AI server: {exc}")
        traceback.print_exc()

    # 3. Pure 3D Geometric RANSAC Multi-Plane Shell Segmentation & Flattening
    clean_glb_r2 = None
    if filter_3d_structure:
        try:
            from floorplan_generator.core.hole_filler import segment_and_flatten_3d_room

            flatten_info = segment_and_flatten_3d_room(
                ply_path=clean_ply_path,
                vertices_world_m=verts_world,
                output_glb_path=clean_glb_path,
                voxel_size=clean_voxel,
            )
            print(f"[RansacFlatten3D] {flatten_info}", flush=True)
            object_removal_info = {
                "enabled": True,
                "mode": "parametric_room_shell_texture_projection",
                "flatten_3d": flatten_info,
                "errors": [],
            }
        except Exception as exc:
            print(f"Warning: Failed 3D RANSAC shell flatten: {exc}", flush=True)
            traceback.print_exc()
            object_removal_info = {
                "enabled": True,
                "mode": "parametric_room_shell_texture_projection",
                "errors": [str(exc)],
            }

        clean_r2 = upload_to_r2(
            clean_ply_path,
            f"ply_clean/{object_prefix}/project_point_cloud_clean.ply",
        )
        if os.path.exists(clean_glb_path):
            clean_glb_r2 = upload_to_r2(
                clean_glb_path,
                f"ply_clean/{object_prefix}/project_point_cloud_clean.glb",
            )
    else:
        clean_r2 = original_r2
        clean_glb_r2 = original_glb_r2

    meta = {
        "status": "success",
        "job_id": job_id,
        "batch_id": batch_id,
        "room_metrics": room_metrics,
        "floorplan_files": floorplan_files,
        "object_removal": object_removal_info or {"enabled": False},
        "cleaned_image_urls": cleaned_image_urls or [],
        "num_images": len(image_paths),
        "image_names": image_names,
        "device": device,
        "dtype": str(dtype),
        "model_id": MODEL_ID,
        "conf_threshold": float(conf_threshold),
        "point_cloud": {
            "num_points": cloud_info["num_points"],
            "max_points": cloud_info["max_points"],
            "files": ["output/clean/project_point_cloud_clean.ply"],
        },
        "cleaning": {
            "mode": clean_info["mode"],
            "original_points": clean_info["original_points"],
            "after_voxel_points": clean_info["after_voxel_points"],
            "output_points": clean_info["output_points"],
            "settings": clean_info["settings"],
        },
        "alignment": alignment_info,
        "storage": {
            "provider": "cloudflare_r2",
            "bucket": R2_BUCKET,
            "endpoint": R2_ENDPOINT_URL,
            "expires_in": R2_PRESIGN_EXPIRES,
            "expires_days": round(R2_PRESIGN_EXPIRES / 86400, 2),
        },
        "clean_ply": clean_r2,
        "original_ply": original_r2,
        "original_ply_url": original_r2["presigned_url"],
        "clean_glb": clean_glb_r2,
        "original_glb": original_glb_r2,
        "clean_glb_url": clean_glb_r2["presigned_url"] if clean_glb_r2 else None,
        "original_glb_url": original_glb_r2["presigned_url"] if original_glb_r2 else None,
        "prediction_keys": list(predictions.keys()),
        "shape_info": prediction_shapes(predictions),
        "download_url": f"/download/{job_id}",
        "npz_url": f"/download_npz/{job_id}",
        "job_url": f"/jobs/{job_id}",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    zip_job(job_dir, job_id)
    if device == "cuda":
        torch.cuda.empty_cache()
    return meta


@app.post("/predict_project_batch")
async def predict_project_batch(
    files: List[UploadFile] = File(...),
    batch_id: str = Form("batch"),
    metadata_json: str = Form("[]"),
    conf_threshold: float = Form(DEFAULT_CONF_THRESHOLD),
    max_points: int = Form(3_000_000),
    hard_max_points: int = Form(DEFAULT_HARD_MAX_POINTS),
    max_images: Optional[int] = Form(None),
    clean_voxel: float = Form(DEFAULT_CLEAN_VOXEL),
    clean_stat_neighbors: int = Form(DEFAULT_CLEAN_STAT_NEIGHBORS),
    clean_stat_std: float = Form(DEFAULT_CLEAN_STAT_STD),
):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(BASE_DIR, job_id)
    img_dir = os.path.join(job_dir, "images")
    out_dir = os.path.join(job_dir, "output")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    try:
        metadata = json.loads(metadata_json) if metadata_json else []
        image_paths = []
        for f in files:
            name = safe_name(f.filename)
            if not is_image(name):
                continue
            path = os.path.join(img_dir, name)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            image_paths.append(path)

        if not image_paths:
            return JSONResponse(status_code=400, content={"status": "error", "error": "No valid images uploaded"})

        meta = run_inference_pipeline(
            image_paths=image_paths,
            batch_id=batch_id,
            metadata=metadata,
            conf_threshold=conf_threshold,
            max_points=max_points,
            hard_max_points=hard_max_points,
            max_images=max_images,
            clean_voxel=clean_voxel,
            clean_stat_neighbors=clean_stat_neighbors,
            clean_stat_std=clean_stat_std,
            job_id=job_id,
            job_dir=job_dir,
            img_dir=img_dir,
            out_dir=out_dir
        )
        return meta
    except Exception as e:
        if device == "cuda":
            torch.cuda.empty_cache()
        error_text = traceback.format_exc()
        with open(os.path.join(out_dir, "error.txt"), "w", encoding="utf-8") as f:
            f.write(error_text)
        zip_job(job_dir, job_id)
        return JSONResponse(status_code=500, content={"status": "error", "job_id": job_id, "error": str(e), "download_url": f"/download/{job_id}"})


class PresignZipRequest(BaseModel):
    batch_id: str = "mobile_scan"
    file_name: str = "scan.zip"
    expires_in: int = 3600


@app.post("/r2/presign-zip-upload")
async def presign_zip_upload(req: PresignZipRequest):
    client = get_r2_client()
    safe_batch = safe_object_part(req.batch_id)
    key = f"scans_mobile/{safe_batch}/{uuid.uuid4().hex[:12]}.zip"
    expires = max(300, min(int(req.expires_in), 86400))
    upload_url = client.generate_presigned_url(
        "put_object",
        Params={
            "Bucket": R2_BUCKET,
            "Key": key,
            "ContentType": "application/zip",
        },
        ExpiresIn=expires,
    )
    zip_url = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": R2_BUCKET, "Key": key},
        ExpiresIn=max(expires, R2_PRESIGN_EXPIRES),
    )
    return {
        "status": "success",
        "bucket": R2_BUCKET,
        "key": key,
        "upload_url": upload_url,
        "zip_url": zip_url,
        "expires_in": expires,
    }


class ZipUrlRequest(BaseModel):
    zip_url: str
    batch_id: str = "batch"
    metadata: list = []
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    max_points: int = 3000000
    hard_max_points: int = DEFAULT_HARD_MAX_POINTS
    max_images: Optional[int] = None
    clean_voxel: float = DEFAULT_CLEAN_VOXEL
    clean_stat_neighbors: int = DEFAULT_CLEAN_STAT_NEIGHBORS
    clean_stat_std: float = DEFAULT_CLEAN_STAT_STD
    remove_objects: bool = True
    removal_prompts: Optional[List[str]] = None


@app.post("/predict_zip_url")
async def predict_zip_url(req: ZipUrlRequest):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(BASE_DIR, job_id)
    img_dir = os.path.join(job_dir, "images")
    out_dir = os.path.join(job_dir, "output")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    try:
        image_paths = download_and_extract_zip(req.zip_url, job_dir, img_dir)
        if not image_paths:
            return JSONResponse(status_code=400, content={"status": "error", "error": "No valid images found in the zip file"})

        meta = run_inference_pipeline(
            image_paths=image_paths,
            batch_id=req.batch_id,
            metadata=req.metadata,
            conf_threshold=req.conf_threshold,
            max_points=req.max_points,
            hard_max_points=req.hard_max_points,
            max_images=req.max_images,
            clean_voxel=req.clean_voxel,
            clean_stat_neighbors=req.clean_stat_neighbors,
            clean_stat_std=req.clean_stat_std,
            job_id=job_id,
            job_dir=job_dir,
            img_dir=img_dir,
            out_dir=out_dir,
            filter_3d_structure=req.remove_objects,
        )
        return meta
    except Exception as e:
        if device == "cuda":
            torch.cuda.empty_cache()
        error_text = traceback.format_exc()
        with open(os.path.join(out_dir, "error.txt"), "w", encoding="utf-8") as f:
            f.write(error_text)
        zip_job(job_dir, job_id)
        return JSONResponse(status_code=500, content={"status": "error", "job_id": job_id, "error": str(e), "download_url": f"/download/{job_id}"})


@app.post("/predict_zip_url_form")
async def predict_zip_url_form(
    zip_url: str = Form(...),
    batch_id: str = Form("batch"),
    metadata_json: str = Form("[]"),
    conf_threshold: float = Form(DEFAULT_CONF_THRESHOLD),
    max_points: int = Form(3_000_000),
    hard_max_points: int = Form(DEFAULT_HARD_MAX_POINTS),
    max_images: Optional[int] = Form(None),
    clean_voxel: float = Form(DEFAULT_CLEAN_VOXEL),
    clean_stat_neighbors: int = Form(DEFAULT_CLEAN_STAT_NEIGHBORS),
    clean_stat_std: float = Form(DEFAULT_CLEAN_STAT_STD),
    remove_objects: bool = Form(True),
):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(BASE_DIR, job_id)
    img_dir = os.path.join(job_dir, "images")
    out_dir = os.path.join(job_dir, "output")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    try:
        metadata = json.loads(metadata_json) if metadata_json else []
        image_paths = download_and_extract_zip(zip_url, job_dir, img_dir)
        if not image_paths:
            return JSONResponse(status_code=400, content={"status": "error", "error": "No valid images found in the zip file"})

        meta = run_inference_pipeline(
            image_paths=image_paths,
            batch_id=batch_id,
            metadata=metadata,
            conf_threshold=conf_threshold,
            max_points=max_points,
            hard_max_points=hard_max_points,
            max_images=max_images,
            clean_voxel=clean_voxel,
            clean_stat_neighbors=clean_stat_neighbors,
            clean_stat_std=clean_stat_std,
            job_id=job_id,
            job_dir=job_dir,
            img_dir=img_dir,
            out_dir=out_dir,
            filter_3d_structure=remove_objects,
        )
        return meta
    except Exception as e:
        if device == "cuda":
            torch.cuda.empty_cache()
        error_text = traceback.format_exc()
        with open(os.path.join(out_dir, "error.txt"), "w", encoding="utf-8") as f:
            f.write(error_text)
        zip_job(job_dir, job_id)
        return JSONResponse(status_code=500, content={"status": "error", "job_id": job_id, "error": str(e), "download_url": f"/download/{job_id}"})


@app.get("/download/{job_id}")
def download(job_id: str):
    zip_path = os.path.join(BASE_DIR, job_id, f"{job_id}_result.zip")
    if not os.path.exists(zip_path):
        return JSONResponse(status_code=404, content={"status": "error", "error": "Result not found"})
    return FileResponse(zip_path, filename=f"{job_id}_result.zip", media_type="application/zip")


@app.get("/download_npz/{job_id}")
def download_npz(job_id: str):
    npz_path = os.path.join(BASE_DIR, job_id, "output", "project_point_cloud.npz")
    if not os.path.exists(npz_path):
        return JSONResponse(status_code=404, content={"status": "error", "error": "NPZ not found"})
    return FileResponse(npz_path, filename=f"{job_id}_point_cloud.npz", media_type="application/octet-stream")


@app.get("/jobs/{job_id}")
def check_job(job_id: str):
    job_dir = os.path.join(BASE_DIR, job_id)
    if not os.path.exists(job_dir):
        return JSONResponse(status_code=404, content={"status": "error", "error": "Job not found"})
    files = []
    for root, _, names in os.walk(job_dir):
        for name in names:
            files.append(os.path.relpath(os.path.join(root, name), job_dir))
    return {"status": "ok", "job_id": job_id, "files": sorted(files), "download_url": f"/download/{job_id}"}
