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
# Per-view confidence percentile: drop the lowest X% confidence pixels of EACH view
# (VGGT confidence scale varies per image, so an absolute threshold is unreliable).
DEFAULT_CONF_PERCENTILE = 45.0
VGGT_INPUT_SIZE = 518
VGGT_PREPROCESS_MODE = "pad"  # "crop" center-crops portrait photos (loses ceiling/floor)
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
        return np.eye(3)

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


def detect_floor_normal(points: np.ndarray, max_sample: int = 220_000):
    rng = np.random.default_rng(7)
    sample = points
    if len(sample) > max_sample:
        sample = sample[rng.choice(len(sample), max_sample, replace=False)]

    room_center = sample.mean(axis=0)
    diagonal = float(np.linalg.norm(np.ptp(sample, axis=0)))
    threshold = max(diagonal * 0.008, 0.012)
    min_candidates = min(1000, max(40, int(len(sample) * 0.04)))
    best = None

    # VGGT uses OpenCV camera coordinates where +Y points DOWN (floor) and -Y
    # points UP (ceiling). Restrict up_axis to Y (axis 1) so a large flat wall
    # along X or Z is never mistaken for the floor and flips the room 90 deg.
    up_axis = 1
    values = sample[:, up_axis]
    bands = [(75, 98, True), (2, 25, False)]
    for p_low, p_high, is_high_band in bands:
        low = np.percentile(values, p_low)
        high = np.percentile(values, p_high)
        candidates = sample[(values >= low) & (values <= high)]
        if len(candidates) < min_candidates:
            continue

        best_plane = None
        for _ in range(1800):
            ids = rng.choice(len(candidates), 3, replace=False)
            a, b, c = candidates[ids]
            normal = np.cross(b - a, c - a)
            norm = np.linalg.norm(normal)
            if norm < 1e-9:
                continue

            normal /= norm
            distances = np.abs((candidates - a) @ normal)
            inlier_mask = distances < threshold
            count = int(inlier_mask.sum())
            if best_plane is None or count > best_plane[0]:
                best_plane = (count, inlier_mask)

        if best_plane is None:
            continue

        count, inlier_mask = best_plane
        inlier_pts = candidates[inlier_mask]
        refined = fit_plane_svd(inlier_pts)
        plane_center = inlier_pts.mean(axis=0)
        # Point normal inward from the floor plane toward the room centroid
        if np.dot(refined, room_center - plane_center) < 0:
            refined = -refined

        _, angle = angle_to_axis(refined)
        # Strongly prefer +Y (OpenCV floor) over -Y (ceiling)
        axis_bias = 1.5 if is_high_band else 1.0
        score = (count * axis_bias) / max(angle + 1.0, 1.0)
        item = (score, up_axis, refined, count, len(candidates), angle, threshold)
        if best is None or item[0] > best[0]:
            best = item

    if best is None:
        # Fallback to canonical OpenCV Y-down -> Z-up orientation instead of failing the job
        return 1, np.array([0.0, -1.0, 0.0]), 0, len(sample), 0.0, threshold

    _, up_axis, normal, inliers, candidates, angle, threshold = best
    return up_axis, normal, inliers, candidates, angle, threshold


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


def align_clean_ply_to_manhattan(path: str, extra_points: Optional[np.ndarray] = None) -> dict:
    clean_path = Path(path)
    pcd = o3d.io.read_point_cloud(str(clean_path))
    if pcd.is_empty():
        raise RuntimeError(f"Cannot read clean point cloud: {clean_path}")

    points = np.asarray(pcd.points)
    center = points.mean(axis=0)
    up_axis, normal, inliers, candidates, floor_tilt, threshold = detect_floor_normal(points)

    target = np.zeros(3)
    target[up_axis] = 1.0
    level_rotation = rotation_from_vectors(normal, target)
    leveled = (points - center) @ level_rotation.T + center

    yaw_deg = detect_manhattan_yaw(leveled, up_axis)
    yaw_rotation = yaw_rotation_matrix(up_axis, yaw_deg)
    aligned = (leveled - center) @ yaw_rotation.T + center

    # Canonical output for 3D viewers: X/Y floor plane and Z as height.
    z_up_rotation = rotation_from_vectors(target, np.array([0.0, 0.0, 1.0]))
    aligned = (aligned - center) @ z_up_rotation.T + center
    floor_z = float(np.percentile(aligned[:, 2], 2))
    aligned[:, 2] -= floor_z

    combined_rotation = z_up_rotation @ yaw_rotation @ level_rotation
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
    return info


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


def load_images_pad(image_paths: List[str], erode_px: int = 3):
    """
    Equivalent of vggt load_and_preprocess_images(mode="pad"): keeps ALL pixels
    (largest side -> 518px, other side padded with white to 518x518, divisible by 14).
    Returns (images tensor (N,3,518,518) in [0,1], list of boolean valid-pixel masks).
    """
    from PIL import Image, ImageOps

    target = VGGT_INPUT_SIZE
    tensors, masks = [], []
    for path in image_paths:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = img.convert("RGB")
        w, h = img.size
        if w >= h:
            new_w = target
            new_h = max(14, int(round(h * (new_w / w) / 14) * 14))
        else:
            new_h = target
            new_w = max(14, int(round(w * (new_h / h) / 14) * 14))
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0

        canvas = np.ones((target, target, 3), dtype=np.float32)
        top = (target - new_h) // 2
        left = (target - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = arr
        tensors.append(torch.from_numpy(canvas).permute(2, 0, 1).contiguous())

        mask = np.zeros((target, target), dtype=bool)
        y0, y1 = top + erode_px, top + new_h - erode_px
        x0, x1 = left + erode_px, left + new_w - erode_px
        if y1 > y0 and x1 > x0:
            mask[y0:y1, x0:x1] = True
        masks.append(mask)
    return torch.stack(tensors), masks


def attach_depth_branch_points(predictions: dict, image_hw) -> str:
    """
    Builds world points from VGGT depth head + predicted cameras (more accurate than
    the direct point-map head, per the VGGT paper). Returns the point source used.
    """
    if "depth" not in predictions or "pose_enc" not in predictions:
        return "point_map"
    try:
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        pose_enc = predictions["pose_enc"]
        if torch.is_tensor(pose_enc):
            pose_enc = pose_enc.float()
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, tuple(image_hw))
        depth = tensor_to_numpy(predictions["depth"])[0]
        ext = tensor_to_numpy(extrinsic)[0]
        intr = tensor_to_numpy(intrinsic)[0]
        world = unproject_depth_map_to_point_map(depth, ext, intr)
        predictions["world_points_from_depth"] = np.asarray(world, dtype=np.float32)[None]
        predictions["extrinsic"] = ext[None]
        predictions["intrinsic"] = intr[None]
        return "depth_camera"
    except Exception as exc:
        print(f"[DepthBranch] Falling back to point map head: {exc}", flush=True)
        traceback.print_exc()
        return "point_map"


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
    point_source: str = "point_map",
    conf_percentile: float = DEFAULT_CONF_PERCENTILE,
    valid_masks: Optional[List[np.ndarray]] = None,
) -> dict:
    max_points = min(int(max_points), int(hard_max_points), DEFAULT_HARD_MAX_POINTS)
    if point_source == "depth_camera" and "world_points_from_depth" in predictions:
        world_points = np.asarray(predictions["world_points_from_depth"], dtype=np.float32)
        world_conf = tensor_to_numpy(predictions["depth_conf"])
    else:
        world_points = tensor_to_numpy(predictions["world_points"])
        world_conf = tensor_to_numpy(predictions["world_points_conf"])
    images = tensor_to_numpy(predictions["images"])
    per_view_thresholds = []

    pts_all, rgb_all, conf_all, obj_pts_all = [], [], [], []
    per_view = {}
    for view_idx in range(world_points.shape[1]):
        pts = world_points[0, view_idx]
        conf = world_conf[0, view_idx]
        img = np.transpose(images[0, view_idx], (1, 2, 0))
        img = ((img + 1.0) * 127.5) if img.min() < 0 else (img * 255.0)
        img = np.clip(img, 0, 255).astype(np.uint8)
        valid = np.isfinite(pts).all(axis=-1) & np.isfinite(conf)
        if valid_masks is not None and view_idx < len(valid_masks) and valid_masks[view_idx] is not None:
            vm = valid_masks[view_idx]
            if vm.shape[:2] == valid.shape[:2]:
                valid &= vm
        thr = float(conf_threshold)
        if conf_percentile and conf_percentile > 0 and np.any(valid):
            thr = max(thr, float(np.percentile(conf[valid], conf_percentile)))
        per_view_thresholds.append(thr)
        base_mask = valid & (conf >= thr)
        mask = base_mask
        if keep_masks is not None and view_idx < len(keep_masks) and keep_masks[view_idx] is not None:
            km = keep_masks[view_idx]
            if km.shape[:2] != mask.shape[:2]:
                import cv2
                km = cv2.resize(km.astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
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

    if not pts_all:
        points = np.empty((0, 3), dtype=np.float32)
        colors = np.empty((0, 3), dtype=np.uint8)
        conf = np.empty((0,), dtype=np.float32)
    else:
        points = np.concatenate(pts_all, axis=0).astype(np.float32)
        colors = np.concatenate(rgb_all, axis=0).astype(np.uint8)
        conf = np.concatenate(conf_all, axis=0).astype(np.float32)

    if len(points) > max_points:
        idx = np.argsort(conf)[-max_points:]
        points, colors, conf = points[idx], colors[idx], conf[idx]

    npz_path = os.path.join(out_dir, "project_point_cloud.npz")
    ply_path = os.path.join(out_dir, ply_filename)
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
    excluded_points = (
        np.concatenate(obj_pts_all, axis=0).astype(np.float32)
        if obj_pts_all
        else np.empty((0, 3), dtype=np.float32)
    )
    return {
        "num_points": int(len(points)),
        "npz_path": npz_path,
        "ply_path": ply_path,
        "max_points": int(max_points),
        "excluded_points": excluded_points,
        "point_source": point_source,
        "conf_percentile": float(conf_percentile or 0.0),
        "per_view_conf_thresholds": [round(t, 4) for t in per_view_thresholds],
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
    conf_percentile: float = DEFAULT_CONF_PERCENTILE,
) -> dict:
    image_paths = sorted(image_paths)
    if max_images is not None and max_images > 0 and len(image_paths) > max_images:
        idx = np.linspace(0, len(image_paths) - 1, max_images, dtype=int)
        image_paths = [image_paths[i] for i in idx]
    if not image_paths:
        raise RuntimeError("No valid images found for processing")

    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    m = get_model()
    preprocess_mode = VGGT_PREPROCESS_MODE
    if preprocess_mode == "pad":
        # Own implementation: the HF Space vggt snapshot only supports center-crop
        images, valid_masks = load_images_pad(image_paths)
        images = images.to(device)
    else:
        images = load_and_preprocess_images(image_paths).to(device)
        valid_masks = None
    img_h, img_w = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = m(images)
        else:
            predictions = m(images)

    torch.save(predictions, os.path.join(out_dir, "predictions.pt"))
    if device == "cuda":
        torch.cuda.empty_cache()
    point_source = attach_depth_branch_points(predictions, (img_h, img_w))
    print(f"[VGGT] mode={preprocess_mode} input={img_w}x{img_h} point_source={point_source}", flush=True)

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
        point_source=point_source,
        conf_percentile=conf_percentile,
        valid_masks=valid_masks,
    )
    orig_clean_dir = os.path.join(out_dir, "clean_original")
    clean_info = clean_ply_file(
        cloud_info["ply_path"],
        orig_clean_dir,
        clean_voxel,
        clean_stat_neighbors,
        clean_stat_std,
    )
    alignment_info = align_clean_ply_to_manhattan(clean_info["output"])
    original_r2 = upload_to_r2(
        clean_info["output"],
        f"ply_clean/{object_prefix}/project_point_cloud_original.ply",
    )
    try:
        os.remove(cloud_info["ply_path"])
    except OSError:
        pass

    clean_ply_path = os.path.join(clean_dir, "project_point_cloud_clean.ply")
    shutil.copy2(clean_info["output"], clean_ply_path)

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

                room_metrics, verts_world = refine_room_metrics_with_planes(clean_ply_path, room_metrics)
                if fp_files.get("metrics_json"):
                    with open(fp_files["metrics_json"], "w", encoding="utf-8") as f:
                        json.dump(room_metrics, f, ensure_ascii=False, indent=2)
                print(
                    f"[PlaneLayout] {room_metrics.get('layout_confidence')} "
                    f"doors={room_metrics.get('door_count', 0)}",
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
    if filter_3d_structure:
        try:
            from floorplan_generator.core.hole_filler import segment_and_flatten_3d_room

            flatten_info = segment_and_flatten_3d_room(
                ply_path=clean_ply_path,
                vertices_world_m=verts_world,
                voxel_size=clean_voxel,
            )
            print(f"[RansacFlatten3D] {flatten_info}", flush=True)
            object_removal_info = {
                "enabled": True,
                "mode": "3d_ransac_shell_flatten",
                "flatten_3d": flatten_info,
                "errors": [],
            }
        except Exception as exc:
            print(f"Warning: Failed 3D RANSAC shell flatten: {exc}", flush=True)
            traceback.print_exc()
            object_removal_info = {
                "enabled": True,
                "mode": "3d_ransac_shell_flatten",
                "errors": [str(exc)],
            }

        clean_r2 = upload_to_r2(
            clean_ply_path,
            f"ply_clean/{object_prefix}/project_point_cloud_clean.ply",
        )
    else:
        clean_r2 = original_r2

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
        "conf_percentile": float(conf_percentile or 0.0),
        "preprocess_mode": preprocess_mode,
        "point_source": point_source,
        "point_cloud": {
            "num_points": cloud_info["num_points"],
            "per_view_conf_thresholds": cloud_info.get("per_view_conf_thresholds", []),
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
    conf_percentile: float = DEFAULT_CONF_PERCENTILE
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
            conf_percentile=req.conf_percentile,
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
