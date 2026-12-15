"""
Zero-drop image preprocessing for VGGT 3D reconstruction.

Rescues dark/backlit, overexposed, low-contrast (plain white wall), and mildly
blurry photos WITHOUT dropping frames or altering pixel geometry/intrinsics.
"""

import math
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np


def enhance_image_for_vggt(bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, bool]]:
    """
    Enhances a single BGR uint8 image in-place geometrically (same HxW).
    Returns `(enhanced_bgr, flags)` where `flags` records which rescues ran.
    """
    flags = {"dark_rescued": False, "highlight_rescued": False, "deblurred": False}
    if bgr is None or bgr.size == 0:
        return bgr, flags

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_f = l_ch.astype(np.float32) / 255.0

    mean_l = float(l_f.mean())
    p95 = float(np.percentile(l_f, 95))
    dark_frac = float((l_f <= 0.18).mean())
    bright_frac = float((l_f >= 0.94).mean())

    # 1. Rescue dark / backlit shadows while protecting bright highlights
    if mean_l < 0.45 or dark_frac > 0.25:
        h, w = l_f.shape
        sigma = max(12.0, 0.04 * max(h, w))
        illum = cv2.GaussianBlur(l_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        target_gamma = math.log(0.52) / math.log(max(mean_l, 0.08))
        gamma = float(np.clip(target_gamma, 0.42, 0.90))
        lifted = np.power(np.clip(l_f, 1e-4, 1.0), gamma)
        # Weight lift strongest where local illumination is dark, zero near clipped highlights
        shadow_w = np.clip((0.75 - illum) / 0.75, 0.0, 1.0) * np.clip((0.92 - l_f) / 0.92, 0.0, 1.0)
        l_f = l_f * (1.0 - 0.85 * shadow_w) + lifted * (0.85 * shadow_w)
        flags["dark_rescued"] = True

    # 2. Soft-knee highlight compression for overexposed regions
    if p95 > 0.88 or bright_frac > 0.12:
        knee = 0.72
        over = np.maximum(0.0, l_f - knee)
        compressed = knee + over / (1.0 + over * 2.2)
        l_f = np.where(l_f > knee, compressed, l_f)
        flags["highlight_rescued"] = True

    # 3. Gentle CLAHE on luminance to bring out plain white-wall & corner texture
    l_u8 = np.clip(l_f * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_u8)
    l_out = cv2.addWeighted(l_clahe, 0.60, l_u8, 0.40, 0)

    # 4. Mild edge-preserving unsharp mask ONLY if image is noticeably soft/blurry
    lap_var = float(cv2.Laplacian(l_out, cv2.CV_64F).var())
    if lap_var < 90.0:
        blur = cv2.GaussianBlur(l_out, (0, 0), sigmaX=1.2, sigmaY=1.2)
        l_out = np.clip(
            l_out.astype(np.float32) + 0.45 * (l_out.astype(np.float32) - blur.astype(np.float32)),
            0,
            255,
        ).astype(np.uint8)
        flags["deblurred"] = True

    merged = cv2.merge([l_out, a_ch, b_ch])
    out_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return out_bgr, flags


def preprocess_images_for_vggt(image_paths: List[str], out_dir: str) -> List[str]:
    """
    Preprocesses all input images into `out_dir/preprocessed/` without dropping
    any frame. Falls back to the original path on any per-image read/write error.
    """
    if not image_paths:
        return image_paths

    prep_dir = os.path.join(out_dir, "preprocessed")
    os.makedirs(prep_dir, exist_ok=True)

    out_paths: List[str] = []
    n_dark = n_hi = n_blur = 0

    for idx, src in enumerate(image_paths):
        try:
            bgr = cv2.imread(src, cv2.IMREAD_COLOR)
            if bgr is None:
                out_paths.append(src)
                continue
            enhanced, flags = enhance_image_for_vggt(bgr)
            n_dark += int(flags["dark_rescued"])
            n_hi += int(flags["highlight_rescued"])
            n_blur += int(flags["deblurred"])

            ext = os.path.splitext(src)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            dst = os.path.join(prep_dir, f"prep_{idx:04d}{ext}")
            params = [cv2.IMWRITE_JPEG_QUALITY, 96] if ext in (".jpg", ".jpeg") else []
            if cv2.imwrite(dst, enhanced, params):
                out_paths.append(dst)
            else:
                out_paths.append(src)
        except Exception:
            out_paths.append(src)

    print(
        f"[ImagePreproc] Rescued {len(out_paths)}/{len(image_paths)} images "
        f"(dark={n_dark}, highlight={n_hi}, deblur={n_blur}).",
        flush=True,
    )
    return out_paths
