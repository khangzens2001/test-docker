import gc
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# ADE20K structural classes to KEEP in the 3D point cloud:
# 0: wall, 3: floor, 5: ceiling, 8: windowpane, 14: door, 42: column/pillar
ADE20K_STRUCTURE_KEEP_IDS: Set[int] = {0, 3, 5, 8, 14, 42}

# ADE20K classes that must NEVER be masked or overwritten (doors & windows)
ADE20K_PROTECT_CLASS_IDS: Set[int] = {
    8,    # windowpane
    14,   # door
}

# ADE20K semantic class IDs to REMOVE (furniture, appliances, clutter, people)
ADE20K_REMOVE_CLASS_IDS: Set[int] = {
    7,    # bed
    10,   # cabinet
    12,   # person
    15,   # table
    18,   # curtain
    19,   # chair
    22,   # painting / picture
    23,   # sofa
    24,   # shelf
    27,   # mirror
    28,   # rug / carpet
    30,   # armchair
    33,   # desk
    36,   # lamp
    39,   # cushion
    41,   # box
    44,   # chest of drawers
    45,   # counter
    50,   # refrigerator
    57,   # pillow
    62,   # bookcase
    64,   # coffee table
    65,   # toilet
    67,   # book
    70,   # countertop
    71,   # stove
    73,   # kitchen island
    74,   # computer / monitor
    75,   # swivel chair
    82,   # light / chandelier
    89,   # television
    92,   # apparel / clothes
    97,   # ottoman
    99,   # bottle
    100,  # poster
    110,  # stool
    112,  # washer
    115,  # bag
    118,  # oven
    124,  # microwave
    130,  # screen
    131,  # blanket
    134,  # sconce
    135,  # vase
    143,  # clock
    144,  # appliance
}

# Complementary open-vocab prompts to catch clutter, hanging clothes, kitchen shelves, wardrobes, etc.
DEFAULT_REMOVAL_PROMPTS: List[str] = [
    "air conditioner",
    "wardrobe",
    "cabinet",
    "refrigerator",
    "bed",
    "sofa",
    "kitchen shelf",
    "range hood",
    "hanging clothes",
    "clothes",
    "towel",
    "shoes",
    "bag",
    "bottle",
    "cup",
    "helmet",
    "appliance",
    "person",
]

SEGFORMER_MODEL_ID = os.getenv(
    "SEGFORMER_MODEL",
    "nvidia/segformer-b2-finetuned-ade-512-512",
)
GROUNDING_MODEL_ID = os.getenv(
    "GROUNDING_DINO_MODEL",
    "IDEA-Research/grounding-dino-tiny",
)
SAM_MODEL_ID = os.getenv("SAM_MODEL", "facebook/sam-vit-base")
POWERPAINT_MODEL_ID = os.getenv(
    "POWERPAINT_MODEL",
    "Sanster/PowerPaint-v1-stable-diffusion-inpainting",
)
SD_INPAINT_MODEL_ID = os.getenv(
    "SD_INPAINT_MODEL",
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
)

INPAINT_PROMPT = "plain bare wall and flat bare floor"
INPAINT_NEGATIVE_PROMPT = (
    "object, furniture, bed, cabinet, wardrobe, table, chair, sofa, refrigerator, "
    "plant, flowerpot, bush, tree, vase, clothes, hanger, shoes, bag, bottle, cup, "
    "pot, shelf, appliance, television, mirror, curtain, person, clutter, artifacts"
)


def reduce_glare_and_normalize(image_bgr: np.ndarray) -> np.ndarray:
    """
    Suppresses harsh ceiling-light glare / blown-out highlights and normalizes
    local exposure using LAB CLAHE + soft highlight roll-off.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    glare_mask = ((l_chan >= 242) & (sat <= 25)).astype(np.uint8) * 255
    if np.any(glare_mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)
        glare_repaired = cv2.inpaint(
            image_bgr, glare_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA
        )
        alpha = (glare_mask.astype(np.float32) / 255.0)[..., None] * 0.65
        image_bgr = np.clip(
            image_bgr.astype(np.float32) * (1.0 - alpha)
            + glare_repaired.astype(np.float32) * alpha,
            0,
            255,
        ).astype(np.uint8)
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

    l_float = l_chan.astype(np.float32)
    bright_mask = l_float > 210.0
    if np.any(bright_mask):
        l_float[bright_mask] = 210.0 + (l_float[bright_mask] - 210.0) * 0.45

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(np.clip(l_float, 0, 255).astype(np.uint8))
    l_blended = cv2.addWeighted(
        np.clip(l_float, 0, 255).astype(np.uint8), 0.45, l_clahe, 0.55, 0
    )

    merged = cv2.merge([l_blended, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _refine_solid_mask(mask_u8: np.ndarray, dilate_px: int) -> np.ndarray:
    """
    Cleans tiny noise specks, closes gaps, fills interior holes, and dilates
    so the inpainter only sees clean wall/floor pixels at the mask boundary.
    """
    if not np.any(mask_u8):
        return mask_u8

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    # Fill any interior holes inside detected furniture silhouettes
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(cleaned)
    min_area = max(100, int(cleaned.shape[0] * cleaned.shape[1] * 0.001))
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)

    if dilate_px > 0 and np.any(filled):
        k_dilate = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)
        )
        filled = cv2.dilate(filled, k_dilate, iterations=1)

    return filled


class RoomObjectRemover:
    """
    Two-phase VRAM-safe pipeline:
      Phase 1: Glare normalization + SegFormer + GroundingDINO/SAM -> solid masks (then unload)
      Phase 2: Stable Diffusion 2 Inpainting -> reconstruct empty wall/floor (then unload)
    """

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._seg_processor = None
        self._seg_model = None
        self._gd_processor = None
        self._gd_model = None
        self._sam_processor = None
        self._sam_model = None
        self._sd_pipe = None
        self._lama = None
        self.inpainter_used = "none"
        self.inpainter_error: Optional[str] = None

    def _load_segmentation_models(self):
        from transformers import (
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        if self._seg_model is None:
            print(f"[ObjectRemover] Loading {SEGFORMER_MODEL_ID} on {self.device}...", flush=True)
            self._seg_processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
            self._seg_model = AutoModelForSemanticSegmentation.from_pretrained(
                SEGFORMER_MODEL_ID
            ).to(self.device)
            self._seg_model.eval()

        if self._gd_model is None or self._sam_model is None:
            try:
                print(f"[ObjectRemover] Loading {GROUNDING_MODEL_ID} & {SAM_MODEL_ID}...", flush=True)
                self._gd_processor = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
                self._gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    GROUNDING_MODEL_ID
                ).to(self.device)
                self._gd_model.eval()

                self._sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
                self._sam_model = SamModel.from_pretrained(SAM_MODEL_ID).to(self.device)
                self._sam_model.eval()
            except Exception as e:
                print(f"[ObjectRemover] GroundingDINO/SAM unavailable ({e}), using SegFormer only.", flush=True)
                self._gd_model = False
                self._sam_model = False

    def _unload_segmentation_models(self):
        self._seg_processor = None
        self._seg_model = None
        self._gd_processor = None
        self._gd_model = None
        self._sam_processor = None
        self._sam_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_inpainter(self):
        if self._sd_pipe is None:
            sd_dtype = torch.float16 if self.device == "cuda" else torch.float32
            # 1. Try PowerPaint-v1 (dedicated Object Removal model using P_ctxt / P_obj tokens)
            try:
                from huggingface_hub import snapshot_download

                print(f"[ObjectRemover] Loading {POWERPAINT_MODEL_ID} on {self.device}...", flush=True)
                local_pp_dir = snapshot_download(repo_id=POWERPAINT_MODEL_ID)
                if local_pp_dir not in sys.path:
                    sys.path.insert(0, local_pp_dir)

                from pipeline_PowerPaint import StableDiffusionInpaintPipeline as PowerPaintPipeline
                from power_paint_tokenizer import PowerPaintTokenizer

                pipe = PowerPaintPipeline.from_pretrained(
                    local_pp_dir,
                    torch_dtype=sd_dtype,
                    safety_checker=None,
                    variant="fp16" if self.device == "cuda" else None,
                )
                pipe.tokenizer = PowerPaintTokenizer(pipe.tokenizer)
                pipe = pipe.to(self.device)
                pipe.enable_attention_slicing()
                self._sd_pipe = pipe
                self.inpainter_used = "powerpaint_v1_obj_removal"
                print("[ObjectRemover] PowerPaint-v1 Object Removal loaded.", flush=True)
                return
            except Exception as e:
                import traceback
                self.inpainter_error = f"PowerPaint: {e}\n{traceback.format_exc()}"
                print(f"[ObjectRemover] PowerPaint unavailable ({e}), trying SD1.5...", flush=True)

            # 2. Fallback to SD 1.5 Inpainting
            try:
                from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

                print(f"[ObjectRemover] Loading {SD_INPAINT_MODEL_ID} on {self.device}...", flush=True)
                pipe = StableDiffusionInpaintPipeline.from_pretrained(
                    SD_INPAINT_MODEL_ID,
                    torch_dtype=sd_dtype,
                    safety_checker=None,
                    requires_safety_checker=False,
                )
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
                pipe = pipe.to(self.device)
                pipe.enable_attention_slicing()
                self._sd_pipe = pipe
                self.inpainter_used = "sd15_inpaint"
                print("[ObjectRemover] Stable Diffusion 1.5 Inpainting loaded.", flush=True)
            except Exception as e:
                import traceback
                self.inpainter_error = f"{self.inpainter_error or ''}\nSD15: {e}\n{traceback.format_exc()}"
                print(f"[ObjectRemover] SD Inpainting unavailable ({e}), falling back to LaMa/OpenCV.", flush=True)
                self._sd_pipe = False

        if self._sd_pipe is False and self._lama is None:
            try:
                from simple_lama_inpainting import SimpleLama

                self._lama = SimpleLama(device=torch.device(self.device))
                self.inpainter_used = "lama_fallback"
                print("[ObjectRemover] SimpleLama fallback loaded.", flush=True)
            except Exception as e:
                print(f"[ObjectRemover] SimpleLama unavailable ({e}), using OpenCV inpaint.", flush=True)
                self._lama = False
                self.inpainter_used = "opencv_fallback"

    def unload_models(self):
        """Releases all object-removal models from GPU/RAM so VGGT has full VRAM."""
        self._unload_segmentation_models()
        self._sd_pipe = None
        self._lama = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ObjectRemover] Unloaded all models and cleared CUDA cache.", flush=True)

    def _segformer_masks(self, image_pil: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (remove_mask, protect_door_window_mask)."""
        inputs = self._seg_processor(images=image_pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._seg_model(**inputs)

        logits = torch.nn.functional.interpolate(
            outputs.logits,
            size=image_pil.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        pred_seg = logits.argmax(dim=1)[0].cpu().numpy()
        remove_mask = np.isin(pred_seg, list(ADE20K_REMOVE_CLASS_IDS)).astype(np.uint8) * 255
        protect_mask = np.isin(pred_seg, list(ADE20K_PROTECT_CLASS_IDS)).astype(np.uint8) * 255
        if np.any(protect_mask):
            k_prot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            protect_mask = cv2.dilate(protect_mask, k_prot, iterations=1)
        return remove_mask, protect_mask

    def _grounding_sam_mask(
        self,
        image_pil: Image.Image,
        prompts: List[str],
        box_threshold: float,
        text_threshold: float,
    ) -> Tuple[np.ndarray, int]:
        h, w = image_pil.size[1], image_pil.size[0]
        if not self._gd_model or self._gd_model is False:
            return np.zeros((h, w), dtype=np.uint8), 0

        text_query = ". ".join(p.strip() for p in prompts if p.strip()) + "."
        inputs = self._gd_processor(
            images=image_pil, text=text_query, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._gd_model(**inputs)

        results = self._gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image_pil.size[::-1]],
        )[0]

        boxes = results.get("boxes")
        if boxes is None or len(boxes) == 0:
            return np.zeros((h, w), dtype=np.uint8), 0

        input_boxes = [boxes.detach().cpu().tolist()]
        sam_inputs = self._sam_processor(
            image_pil,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            sam_outputs = self._sam_model(**sam_inputs)

        masks = self._sam_processor.image_processor.post_process_masks(
            sam_outputs.pred_masks.cpu(),
            sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu(),
        )[0]

        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for obj_masks in masks:
            m = obj_masks[0].numpy() > 0.5
            combined_mask[m] = 255

        return combined_mask, int(len(boxes))

    def _inpaint(self, image_pil: Image.Image, mask_u8: np.ndarray) -> Image.Image:
        if not np.any(mask_u8):
            return image_pil

        coverage = float(np.mean(mask_u8 > 0))
        if coverage > 0.85:
            return image_pil

        if self._sd_pipe and self._sd_pipe is not False:
            orig_w, orig_h = image_pil.size
            scale = min(768.0 / max(orig_w, orig_h), 1.0)
            inf_w = max(256, int(round((orig_w * scale) / 8.0)) * 8)
            inf_h = max(256, int(round((orig_h * scale) / 8.0)) * 8)

            img_resized = image_pil.resize((inf_w, inf_h), Image.Resampling.LANCZOS)
            mask_pil = Image.fromarray(mask_u8).convert("L")
            mask_resized = mask_pil.resize((inf_w, inf_h), Image.Resampling.NEAREST)

            generator = torch.Generator(device=self.device).manual_seed(42)
            with torch.inference_mode():
                if self.inpainter_used == "powerpaint_v1_obj_removal":
                    # Official PowerPaint object-removal uses pure P_ctxt / P_obj tokens
                    out_pil = self._sd_pipe(
                        promptA="P_ctxt",
                        promptB="P_ctxt",
                        tradoff=1.0,
                        tradoff_nag=1.0,
                        negative_promptA=f"{INPAINT_NEGATIVE_PROMPT} P_obj",
                        negative_promptB=f"{INPAINT_NEGATIVE_PROMPT} P_obj",
                        image=img_resized,
                        mask_image=mask_resized.convert("RGB"),
                        width=inf_w,
                        height=inf_h,
                        guidance_scale=7.5,
                        num_inference_steps=25,
                        generator=generator,
                    ).images[0]
                else:
                    out_pil = self._sd_pipe(
                        prompt=INPAINT_PROMPT,
                        negative_prompt=INPAINT_NEGATIVE_PROMPT,
                        image=img_resized,
                        mask_image=mask_resized,
                        width=inf_w,
                        height=inf_h,
                        num_inference_steps=24,
                        guidance_scale=7.5,
                        strength=1.0,
                        generator=generator,
                    ).images[0]

            out_full = out_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            soft_mask = cv2.GaussianBlur(mask_u8, (9, 9), 0).astype(np.float32) / 255.0
            alpha = soft_mask[..., None]
            orig_np = np.array(image_pil, dtype=np.float32)
            out_np = np.array(out_full, dtype=np.float32)
            blended = np.clip(orig_np * (1.0 - alpha) + out_np * alpha, 0, 255).astype(np.uint8)
            return Image.fromarray(blended)

        if self._lama and self._lama is not False:
            mask_pil = Image.fromarray(mask_u8).convert("L")
            return self._lama(image_pil, mask_pil)

        bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)


_remover_instance: Optional[RoomObjectRemover] = None


def get_object_remover() -> RoomObjectRemover:
    global _remover_instance
    if _remover_instance is None:
        _remover_instance = RoomObjectRemover()
    return _remover_instance


def clean_room_images(
    image_paths: List[str],
    output_dir: str,
    prompts: Optional[List[str]] = None,
    box_threshold: float = 0.28,
    text_threshold: float = 0.24,
    mask_dilate_px: int = 16,
) -> Tuple[List[str], dict]:
    """
    Two-phase room cleaning:
      1. Compute solid, hole-filled masks for all images -> unload segmentation models
      2. Run Stable Diffusion 2 Inpainting on masked images -> unload SD2
    """
    os.makedirs(output_dir, exist_ok=True)
    remover = get_object_remover()
    prompt_list = prompts if prompts else DEFAULT_REMOVAL_PROMPTS

    staged: List[Dict] = []
    total_removed = 0
    errors: List[str] = []

    try:
        # Phase 1: Segmentation & solid mask generation
        remover._load_segmentation_models()
        for src_path in sorted(image_paths):
            filename = Path(src_path).name
            dst_path = os.path.join(output_dir, filename)
            try:
                raw_bgr = cv2.imread(src_path)
                if raw_bgr is None:
                    raise RuntimeError(f"Failed to read image: {src_path}")

                norm_bgr = reduce_glare_and_normalize(raw_bgr)
                image_pil = Image.fromarray(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB))

                seg_mask, protect_mask = remover._segformer_masks(image_pil)
                dino_mask, count = remover._grounding_sam_mask(
                    image_pil=image_pil,
                    prompts=prompt_list,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                )
                combined_mask = _refine_solid_mask(
                    cv2.bitwise_or(seg_mask, dino_mask),
                    dilate_px=mask_dilate_px,
                )
                # Strictly protect doors & windows so they are NEVER erased or smudged
                if np.any(protect_mask):
                    combined_mask = cv2.bitwise_and(
                        combined_mask, cv2.bitwise_not(protect_mask)
                    )
                staged.append({
                    "filename": filename,
                    "src_path": src_path,
                    "dst_path": dst_path,
                    "image_pil": image_pil,
                    "mask_u8": combined_mask,
                    "dino_count": count,
                })
                total_removed += count
            except Exception as e:
                import traceback
                print(f"[ObjectRemover] Phase-1 ERROR on {filename}: {e}", flush=True)
                traceback.print_exc()
                errors.append(f"{filename}: {e}")
                staged.append({
                    "filename": filename,
                    "src_path": src_path,
                    "dst_path": src_path,
                    "image_pil": None,
                    "mask_u8": None,
                    "dino_count": 0,
                })

        remover._unload_segmentation_models()

        # Phase 2: Context-aware Diffusion Inpainting
        has_any_mask = any(
            item["mask_u8"] is not None and np.any(item["mask_u8"])
            for item in staged
        )
        if has_any_mask:
            remover._load_inpainter()

        cleaned_paths: List[str] = []
        for item in staged:
            if item["image_pil"] is None:
                cleaned_paths.append(item["src_path"])
                continue
            try:
                cleaned_pil = remover._inpaint(item["image_pil"], item["mask_u8"])
                cleaned_pil.save(item["dst_path"], quality=95)
                cov = round(float(np.mean(item["mask_u8"] > 0)), 4)
                print(
                    f"[ObjectRemover] {item['filename']}: "
                    f"inpainter={remover.inpainter_used}, mask_coverage={cov}, dino_boxes={item['dino_count']}",
                    flush=True,
                )
                cleaned_paths.append(item["dst_path"])
            except Exception as e:
                import traceback
                print(f"[ObjectRemover] Phase-2 ERROR on {item['filename']}: {e}", flush=True)
                traceback.print_exc()
                errors.append(f"{item['filename']}: {e}")
                cleaned_paths.append(item["src_path"])
    finally:
        remover.unload_models()

    return cleaned_paths, {
        "enabled": True,
        "inpainter_used": remover.inpainter_used,
        "inpainter_error": remover.inpainter_error,
        "processed_images": len(cleaned_paths),
        "removed_instances": total_removed,
        "errors": errors,
    }


def compute_structure_keep_masks(
    image_paths: List[str],
    target_hw: Optional[Tuple[int, int]] = None,
    vggt_images_np: Optional[np.ndarray] = None,
    dilate_object_px: int = 9,
) -> Tuple[List[Optional[np.ndarray]], dict]:
    """
    Computes pixel-level boolean masks keeping ONLY structural room surfaces
    (wall, floor, ceiling, door, window, column) directly on VGGT's preprocessed
    view tensors (1:1 pixel alignment with world_points), combining SegFormer-b2
    ADE20K + GroundingDINO boxes and dilating object masks so no furniture rim
    survives in the structural point cloud.
    """
    from transformers import (
        AutoImageProcessor,
        AutoModelForSemanticSegmentation,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    masks: List[Optional[np.ndarray]] = []
    errors: List[str] = []
    kept_ratios: List[float] = []

    processor = None
    seg_model = None
    gd_processor = None
    gd_model = None
    try:
        print(f"[StructureFilter3D] Loading {SEGFORMER_MODEL_ID} on {device}...", flush=True)
        processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
        seg_model = AutoModelForSemanticSegmentation.from_pretrained(
            SEGFORMER_MODEL_ID
        ).to(device)
        seg_model.eval()

        try:
            gd_processor = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
            gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                GROUNDING_MODEL_ID
            ).to(device)
            gd_model.eval()
        except Exception as e:
            print(f"[StructureFilter3D] GroundingDINO optional load skipped: {e}", flush=True)
            gd_model = None

        keep_ids = list(ADE20K_STRUCTURE_KEEP_IDS)
        protect_ids = list(ADE20K_PROTECT_CLASS_IDS)
        text_query = ". ".join(DEFAULT_REMOVAL_PROMPTS) + "."

        num_views = (
            vggt_images_np.shape[1]
            if (vggt_images_np is not None and vggt_images_np.ndim == 5)
            else len(image_paths)
        )

        for idx in range(num_views):
            filename = Path(image_paths[idx]).name if idx < len(image_paths) else f"view_{idx:03d}"
            try:
                if vggt_images_np is not None and vggt_images_np.ndim == 5:
                    # Exact 1:1 pixel match with VGGT world_points[0, idx]
                    arr = np.transpose(vggt_images_np[0, idx], (1, 2, 0))
                    arr = ((arr + 1.0) * 127.5) if arr.min() < 0 else (arr * 255.0)
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                    img_pil = Image.fromarray(arr)
                    out_hw = (arr.shape[0], arr.shape[1])
                else:
                    img_pil = Image.open(image_paths[idx]).convert("RGB")
                    out_hw = target_hw if target_hw is not None else (img_pil.size[1], img_pil.size[0])

                inputs = processor(images=img_pil, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = seg_model(**inputs)

                logits = torch.nn.functional.interpolate(
                    outputs.logits,
                    size=out_hw,
                    mode="bilinear",
                    align_corners=False,
                )
                pred_seg = logits.argmax(dim=1)[0].cpu().numpy()
                obj_mask = (~np.isin(pred_seg, keep_ids)).astype(np.uint8) * 255
                door_win_mask = np.isin(pred_seg, protect_ids).astype(np.uint8) * 255

                # Add GroundingDINO detections for hanging clothes, wardrobes, kitchen shelves, AC, etc.
                if gd_model is not None:
                    gd_in = gd_processor(images=img_pil, text=text_query, return_tensors="pt").to(device)
                    with torch.no_grad():
                        gd_out = gd_model(**gd_in)
                    res = gd_processor.post_process_grounded_object_detection(
                        gd_out,
                        gd_in.input_ids,
                        box_threshold=0.30,
                        text_threshold=0.25,
                        target_sizes=[out_hw],
                    )[0]
                    boxes = res.get("boxes")
                    if boxes is not None and len(boxes) > 0:
                        dino_box_mask = np.zeros(out_hw, dtype=np.uint8)
                        for bx in boxes.detach().cpu().numpy():
                            x0, y0, x1, y1 = [int(round(v)) for v in bx]
                            x0, y0 = max(0, x0), max(0, y0)
                            x1, y1 = min(out_hw[1], x1), min(out_hw[0], y1)
                            if x1 > x0 and y1 > y0:
                                dino_box_mask[y0:y1, x0:x1] = 255
                        # Protect genuine doors/windows from rough box overlap
                        if np.any(door_win_mask):
                            dino_box_mask = cv2.bitwise_and(
                                dino_box_mask, cv2.bitwise_not(door_win_mask)
                            )
                        obj_mask = cv2.bitwise_or(obj_mask, dino_box_mask)

                # Dilate object mask so NO furniture rim pixels remain in structure points
                if dilate_object_px > 0 and np.any(obj_mask):
                    k = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (dilate_object_px * 2 + 1, dilate_object_px * 2 + 1),
                    )
                    obj_mask = cv2.dilate(obj_mask, k, iterations=1)
                    if np.any(door_win_mask):
                        obj_mask = cv2.bitwise_and(obj_mask, cv2.bitwise_not(door_win_mask))

                keep_mask = obj_mask == 0
                ratio = float(np.mean(keep_mask))
                if ratio < 0.08:
                    masks.append(None)
                else:
                    masks.append(keep_mask)
                    kept_ratios.append(ratio)
            except Exception as e:
                print(f"[StructureFilter3D] ERROR on {filename}: {e}", flush=True)
                errors.append(f"{filename}: {e}")
                masks.append(None)
    finally:
        del processor, seg_model, gd_processor, gd_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_kept = round(float(np.mean(kept_ratios)), 4) if kept_ratios else 1.0
    print(
        f"[StructureFilter3D] Processed {len(masks)} views, avg_structure_kept={avg_kept}",
        flush=True,
    )
    return masks, {
        "enabled": True,
        "mode": "3d_analytical_plane_flatten",
        "inpainter_used": "3d_plane_flatten",
        "inpainter_error": None,
        "processed_images": len(masks),
        "avg_structure_kept_ratio": avg_kept,
        "removed_instances": len(masks),
        "errors": errors,
    }
