import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import uuid
import traceback
import numpy as np
import runpod
import torch
from vggt.models.vggt import VGGT

# Define global constants matching backend
MODEL_ID = "facebook/VGGT-1B-Commercial"
BASE_DIR = os.getenv("BASE_DIR", "/app/vggt_room3d_jobs")
DEFAULT_HARD_MAX_POINTS = 300_000_000

# 1. Khởi tạo & Warm-up Model (Global Scope)
print("--> Loading VGGT Model to GPU...", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    dtype = torch.float32

# Load and compile weights to GPU VRAM
model = VGGT.from_pretrained(MODEL_ID).to(device)
model.eval()

# Inject the model into the backend_api module to prevent reloading
import backend_api_extended_manhattan
backend_api_extended_manhattan.model = model
backend_api_extended_manhattan.device = device
backend_api_extended_manhattan.dtype = dtype

print("--> Model loaded successfully!", flush=True)

def handler(job):
    """
    RunPod Serverless Handler.
    Receives JSON input from the RunPod Queue and processes it.
    """
    job_input = job.get("input", {})
    zip_url = job_input.get("zip_url")
    if not zip_url:
        return {"status": "error", "error": "Missing 'zip_url' in input"}
        
    batch_id = job_input.get("batch_id", "batch")
    metadata = job_input.get("metadata", [])
    conf_threshold = float(job_input.get("conf_threshold", backend_api_extended_manhattan.DEFAULT_CONF_THRESHOLD))
    max_points = int(job_input.get("max_points", 3000000))
    hard_max_points = int(job_input.get("hard_max_points", DEFAULT_HARD_MAX_POINTS))
    max_images = job_input.get("max_images")
    if max_images is not None:
        max_images = int(max_images)
    clean_voxel = float(job_input.get("clean_voxel", backend_api_extended_manhattan.DEFAULT_CLEAN_VOXEL))
    clean_stat_neighbors = int(job_input.get("clean_stat_neighbors", backend_api_extended_manhattan.DEFAULT_CLEAN_STAT_NEIGHBORS))
    clean_stat_std = float(job_input.get("clean_stat_std", backend_api_extended_manhattan.DEFAULT_CLEAN_STAT_STD))
    remove_objects = bool(job_input.get("remove_objects", True))
    removal_prompts = job_input.get("removal_prompts")

    # Generate job IDs and paths
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(BASE_DIR, job_id)
    img_dir = os.path.join(job_dir, "images")
    out_dir = os.path.join(job_dir, "output")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    try:
        # Download and extract the zip file
        image_paths = backend_api_extended_manhattan.download_and_extract_zip(zip_url, job_dir, img_dir)
        if not image_paths:
            return {"status": "error", "error": "No valid images found in the zip file"}

        # Guard 20GB GPUs (e.g., RTX A4500) against VGGT global-attention OOM on >24 photos
        if max_images is None and torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_vram_gb <= 22.0 and len(image_paths) > 24:
                idx = np.linspace(0, len(image_paths) - 1, 24, dtype=int)
                image_paths = [image_paths[i] for i in idx]
                print(f"--> Subsampled {len(idx)} evenly-spaced views for {total_vram_gb:.1f}GB GPU", flush=True)

        # Run VGGT on original crisp photos, then filter 3D points to keep ONLY
        # walls, floor, ceiling, doors, and windows (no 2D inpainting artifacts).
        meta = backend_api_extended_manhattan.run_inference_pipeline(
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

        presigned_url = meta["clean_ply"]["presigned_url"]
        r2_key = meta["clean_ply"]["key"]
        orig_ply = meta.get("original_ply") or {}
        clean_glb = meta.get("clean_glb") or {}
        orig_glb = meta.get("original_glb") or {}

        return {
            "status": "success",
            "job_id": job_id,
            "download_url": presigned_url,
            "clean_ply": {
                "presigned_url": presigned_url,
                "r2_key": r2_key
            },
            "original_ply": {
                "presigned_url": orig_ply.get("presigned_url"),
                "r2_key": orig_ply.get("key"),
            },
            "original_ply_url": orig_ply.get("presigned_url"),
            "clean_glb": {
                "presigned_url": clean_glb.get("presigned_url"),
                "r2_key": clean_glb.get("key"),
            } if clean_glb else None,
            "original_glb": {
                "presigned_url": orig_glb.get("presigned_url"),
                "r2_key": orig_glb.get("key"),
            } if orig_glb else None,
            "clean_glb_url": clean_glb.get("presigned_url"),
            "original_glb_url": orig_glb.get("presigned_url"),
            "room_metrics": meta.get("room_metrics"),
            "floorplan_files": meta.get("floorplan_files", {}),
            "alignment": meta.get("alignment"),
            "object_removal": meta.get("object_removal", {"enabled": False}),
            "cleaned_image_urls": [],
        }

    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        error_text = traceback.format_exc()
        with open(os.path.join(out_dir, "error.txt"), "w", encoding="utf-8") as f:
            f.write(error_text)
        try:
            backend_api_extended_manhattan.zip_job(job_dir, job_id)
        except Exception:
            pass
        return {"status": "error", "job_id": job_id, "error": str(e)}

if __name__ == "__main__":
    print("Starting RunPod Serverless Worker...", flush=True)
    runpod.serverless.start({"handler": handler})
