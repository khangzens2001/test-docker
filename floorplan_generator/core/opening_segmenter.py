"""
2D -> 3D Semantic Opening Extractor using SegFormer (ADE20K).

Runs `nvidia/segformer-b5-finetuned-ade-640-640` on the crisp input views
already processed by VGGT, extracts pixels belonging to:
  - class 14: door
  - class 8:  windowpane
and maps them to their corresponding VGGT `world_points` 3D coordinates.
"""

from typing import Optional, Tuple

import numpy as np

ADE20K_WINDOW_ID = 8
ADE20K_DOOR_ID = 14
SEGFORMER_MODEL_ID = "nvidia/segformer-b5-finetuned-ade-640-640"
FURNITURE_LABEL_KEYWORDS = (
    "cabinet",
    "wardrobe",
    "closet",
    "chest of drawers",
    "shelf",
    "bookcase",
    "counter",
    "countertop",
    "desk",
    "refrigerator",
)
WALL_PILLAR_LABEL_KEYWORDS = (
    "wall",
    "column",
    "pillar",
)


def _resolve_class_ids(model, keywords: tuple) -> set:
    id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
    ids = set()
    for cid, label in id2label.items():
        low = str(label).lower()
        if any(kw in low for kw in keywords):
            try:
                ids.add(int(cid))
            except (TypeError, ValueError):
                pass
    return ids


def _cap_points(chunks: list, max_points: int) -> np.ndarray:
    arr = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 3), dtype=np.float64)
    if len(arr) > max_points:
        sel = np.linspace(0, len(arr) - 1, max_points, dtype=int)
        arr = arr[sel]
    return arr


def extract_opening_points_from_views(
    images: np.ndarray,
    world_points: np.ndarray,
    world_conf: np.ndarray,
    conf_threshold: float = 0.45,
    max_views: int = 24,
    batch_size: int = 4,
    max_points_per_class: int = 35000,
    return_furniture: bool = False,
    return_wall_pillars: bool = False,
):
    """
    Returns `(door_pts, window_pts)` in raw VGGT world coordinates (plus
    `furniture_pts` when `return_furniture=True`, and `wall_pillar_pts` when
    `return_wall_pillars=True`), or `None` tuple if SegFormer cannot be loaded.
    """
    def _empty_ret():
        n_extra = int(return_furniture) + int(return_wall_pillars)
        return (None,) * (2 + n_extra)
    try:
        import cv2
        import torch
        from PIL import Image
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    except Exception as exc:
        print(f"[OpeningSegmenter] SegFormer unavailable ({exc}); using geometric fallback.", flush=True)
        return _empty_ret()

    if images is None or world_points is None or world_conf is None:
        return _empty_ret()

    n_views = int(world_points.shape[1])
    if n_views == 0:
        return _empty_ret()

    view_indices = (
        np.linspace(0, n_views - 1, max_views, dtype=int)
        if n_views > max_views
        else np.arange(n_views, dtype=int)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = None
    seg_model = None
    door_chunks = []
    win_chunks = []
    furn_chunks = []
    wall_chunks = []

    try:
        print(f"[OpeningSegmenter] Loading {SEGFORMER_MODEL_ID} on {device}...", flush=True)
        processor = SegformerImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
        seg_model = SegformerForSemanticSegmentation.from_pretrained(
            SEGFORMER_MODEL_ID,
            torch_dtype=dtype,
        ).to(device)
        seg_model.eval()
        furn_ids = _resolve_class_ids(seg_model, FURNITURE_LABEL_KEYWORDS) if return_furniture else set()
        wall_ids = _resolve_class_ids(seg_model, WALL_PILLAR_LABEL_KEYWORDS) if return_wall_pillars else set()

        for start in range(0, len(view_indices), batch_size):
            batch_idx = view_indices[start : start + batch_size]
            pil_batch = []
            for vi in batch_idx:
                img = np.transpose(images[0, vi], (1, 2, 0))
                img = ((img + 1.0) * 127.5) if img.min() < 0 else (img * 255.0)
                img = np.clip(img, 0, 255).astype(np.uint8)
                pil_batch.append(Image.fromarray(img))

            inputs = processor(images=pil_batch, return_tensors="pt")
            inputs = {
                k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            with torch.no_grad():
                logits = seg_model(**inputs).logits  # (B, C, h', w')
                preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for bi, vi in enumerate(batch_idx):
                pts = world_points[0, vi]
                conf = world_conf[0, vi]
                h, w = pts.shape[:2]
                pred_hw = cv2.resize(preds[bi], (w, h), interpolation=cv2.INTER_NEAREST)
                valid = np.isfinite(pts).all(axis=-1) & np.isfinite(conf) & (conf > conf_threshold)

                door_mask = valid & (pred_hw == ADE20K_DOOR_ID)
                if np.any(door_mask):
                    door_chunks.append(pts[door_mask].astype(np.float64))

                win_mask = valid & (pred_hw == ADE20K_WINDOW_ID)
                if np.any(win_mask):
                    win_chunks.append(pts[win_mask].astype(np.float64))

                if furn_ids:
                    furn_mask = valid & np.isin(pred_hw, list(furn_ids))
                    if np.any(furn_mask):
                        furn_chunks.append(pts[furn_mask].astype(np.float64))

                if wall_ids:
                    wall_mask = valid & np.isin(pred_hw, list(wall_ids))
                    if np.any(wall_mask):
                        wall_chunks.append(pts[wall_mask].astype(np.float64))

        door_pts = _cap_points(door_chunks, max_points_per_class)
        win_pts = _cap_points(win_chunks, max_points_per_class)
        furn_pts = _cap_points(furn_chunks, max_points_per_class)
        wall_pts = _cap_points(wall_chunks, max_points_per_class)

        print(
            f"[OpeningSegmenter] Extracted door_pts={len(door_pts)}, window_pts={len(win_pts)}, "
            f"furniture_pts={len(furn_pts)}, wall_pillar_pts={len(wall_pts)} from {len(view_indices)} views.",
            flush=True,
        )
        ret = [door_pts, win_pts]
        if return_furniture:
            ret.append(furn_pts)
        if return_wall_pillars:
            ret.append(wall_pts)
        return tuple(ret)
    except Exception as exc:
        print(f"[OpeningSegmenter] Inference failed ({exc}); using geometric fallback.", flush=True)
        return _empty_ret()
    finally:
        if seg_model is not None:
            del seg_model
        if processor is not None:
            del processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
