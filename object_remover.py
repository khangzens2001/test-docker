import gc
import os
from pathlib import Path
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# ADE20K semantic class IDs to REMOVE (furniture, appliances, clutter, people, decor)
# Preserves architectural structure (walls, floor, ceiling, doors, windows, columns, corners)
# so VGGT retains sharp multi-view anchor features.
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
    144,  # microwave/appliance
    148,  # glass / tableware
}

# Complementary open-vocab prompts for wall-mounted items not in ADE20K (e.g. AC unit)
DEFAULT_REMOVAL_PROMPTS: List[str] = [
    "air conditioner",
    "mirror",
    "wall clock",
    "television",
    "cabinet",
    "wardrobe",
    "refrigerator",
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
SD_INPAINT_MODEL_ID = os.getenv(
    "SD_INPAINT_MODEL",
    "stabilityai/stable-diffusion-2-inpainting",
)

INPAINT_PROMPT = (
    "empty clean room interior, plain smooth painted wall, clean flat floor, "
    "sharp wall and floor corner, realistic architectural photography, no furniture"
)
INPAINT_NEGATIVE_PROMPT = (
    "furniture, bed, cabinet, wardrobe, table, chair, sofa, refrigerator, "
    "television, mirror, curtain, person, clutter, blurry, smudge, artifacts, text"
)


def reduce_glare_and_normalize(image_bgr: np.ndarray) -> np.ndarray:
    """
    Suppresses harsh ceiling-light glare / blown-out highlights and normalizes
    local exposure using LAB CLAHE + soft highlight roll-off so VGGT receives
    clean, evenly-lit wall & door textures.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # 1. Detect extreme blown-out glare hotspots (very high L + near-zero chroma)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    glare_mask = ((l_chan >= 242) & (sat <= 25)).astype(np.uint8) * 255
    if np.any(glare_mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)
        # Gently tone down glare cores by blending with an inpainted version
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

    # 2. Soft highlight compression for bright areas (L > 210)
    l_float = l_chan.astype(np.float32)
    bright_mask = l_float > 210.0
    if np.any(bright_mask):
        l_float[bright_mask] = 210.0 + (l_float[bright_mask] - 210.0) * 0.45

    # 3. Mild CLAHE on L channel to recover wall detail in shadows without over-amplifying noise
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(np.clip(l_float, 0, 255).astype(np.uint8))
    l_blended = cv2.addWeighted(
        np.clip(l_float, 0, 255).astype(np.uint8), 0.45, l_clahe, 0.55, 0
    )

    merged = cv2.merge([l_blended, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class RoomObjectRemover:
    """
    Removes all non-structural objects (furniture, cabinets, beds, fridges,
    appliances, mirrors, people, wall clutter) while keeping ONLY walls, floor,
    ceiling, and doors, and normalizes ceiling-light glare before VGGT.

    Pipeline:
      1. Glare suppression & LAB CLAHE exposure normalization
      2. SegFormer ADE20K pixel-level mask: mask everything NOT in {wall, floor, ceiling, door}
      3. GroundingDINO + SAM refinement for wall-mounted items (AC, mirror, glass, etc.)
      4. LaMa inpainting to reconstruct clean walls/floors behind removed objects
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

    def _load_models(self):
        from transformers import (
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        if self._seg_model is None:
            print(f"[ObjectRemover] Loading {SEGFORMER_MODEL_ID} on {self.device}...")
            self._seg_processor = AutoImageProcessor.from_pretrained(SEGFORMER_MODEL_ID)
            self._seg_model = AutoModelForSemanticSegmentation.from_pretrained(
                SEGFORMER_MODEL_ID
            ).to(self.device)
            self._seg_model.eval()

        if self._gd_model is None or self._sam_model is None:
            try:
                print(f"[ObjectRemover] Loading {GROUNDING_MODEL_ID} & {SAM_MODEL_ID}...")
                self._gd_processor = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
                self._gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    GROUNDING_MODEL_ID
                ).to(self.device)
                self._gd_model.eval()

                self._sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
                self._sam_model = SamModel.from_pretrained(SAM_MODEL_ID).to(self.device)
                self._sam_model.eval()
            except Exception as e:
                print(f"[ObjectRemover] GroundingDINO/SAM unavailable ({e}), using SegFormer only.")
                self._gd_model = False
                self._sam_model = False

        if self._sd_pipe is None:
            try:
                from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

                print(f"[ObjectRemover] Loading {SD_INPAINT_MODEL_ID} on {self.device}...")
                sd_dtype = torch.float16 if self.device == "cuda" else torch.float32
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
                print("[ObjectRemover] Stable Diffusion Inpainting loaded.", flush=True)
            except Exception as e:
                print(f"[ObjectRemover] SD Inpainting unavailable ({e}), falling back to LaMa/OpenCV.", flush=True)
                self._sd_pipe = False

        if self._sd_pipe is False and self._lama is None:
            try:
                from simple_lama_inpainting import SimpleLama

                self._lama = SimpleLama(device=torch.device(self.device))
                print("[ObjectRemover] SimpleLama fallback loaded.")
            except Exception as e:
                print(f"[ObjectRemover] SimpleLama unavailable ({e}), using OpenCV inpaint fallback.")
                self._lama = False

    def unload_models(self):
        """Releases all object-removal models from GPU/RAM so VGGT has full VRAM."""
        self._seg_processor = None
        self._seg_model = None
        self._gd_processor = None
        self._gd_model = None
        self._sam_processor = None
        self._sam_model = None
        self._sd_pipe = None
        self._lama = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ObjectRemover] Unloaded models and cleared CUDA cache.", flush=True)

    def _segformer_non_structure_mask(self, image_pil: Image.Image) -> np.ndarray:
        inputs = self._seg_processor(images=image_pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._seg_model(**inputs)

        logits = torch.nn.functional.interpolate(
            outputs.logits,
            size=image_pil.size[::-1],  # (H, W)
            mode="bilinear",
            align_corners=False,
        )
        pred_seg = logits.argmax(dim=1)[0].cpu().numpy()

        # Remove ONLY explicit furniture/object classes; preserve walls, floor, ceiling, doors, windows & corners
        remove_mask = np.isin(pred_seg, list(ADE20K_REMOVE_CLASS_IDS)).astype(np.uint8) * 255
        return remove_mask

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

        # If > 85% of the image is masked, skip full-frame wipeout to protect VGGT geometry
        coverage = float(np.mean(mask_u8 > 0))
        if coverage > 0.85:
            return image_pil

        if self._sd_pipe and self._sd_pipe is not False:
            orig_w, orig_h = image_pil.size
            # SD2 Inpainting works cleanly at multiples of 8 (target max side 768)
            scale = min(768.0 / max(orig_w, orig_h), 1.0)
            inf_w = max(256, int(round((orig_w * scale) / 8.0)) * 8)
            inf_h = max(256, int(round((orig_h * scale) / 8.0)) * 8)

            img_resized = image_pil.resize((inf_w, inf_h), Image.Resampling.LANCZOS)
            mask_pil = Image.fromarray(mask_u8).convert("L")
            mask_resized = mask_pil.resize((inf_w, inf_h), Image.Resampling.NEAREST)

            generator = torch.Generator(device=self.device).manual_seed(42)
            with torch.inference_mode():
                out_pil = self._sd_pipe(
                    prompt=INPAINT_PROMPT,
                    negative_prompt=INPAINT_NEGATIVE_PROMPT,
                    image=img_resized,
                    mask_image=mask_resized,
                    width=inf_w,
                    height=inf_h,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    generator=generator,
                ).images[0]

            out_full = out_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            # Composite ONLY the masked region with soft 5px feathering so unmasked walls stay crisp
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

    def process_image(
        self,
        image_path: str,
        output_path: str,
        prompts: Optional[List[str]] = None,
        box_threshold: float = 0.32,
        text_threshold: float = 0.28,
        mask_dilate_px: int = 12,
    ) -> dict:
        self._load_models()
        prompt_list = prompts if prompts else DEFAULT_REMOVAL_PROMPTS

        raw_bgr = cv2.imread(image_path)
        if raw_bgr is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        normalized_bgr = reduce_glare_and_normalize(raw_bgr)
        image_pil = Image.fromarray(cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2RGB))

        seg_mask = self._segformer_non_structure_mask(image_pil)
        dino_mask, count = self._grounding_sam_mask(
            image_pil=image_pil,
            prompts=prompt_list,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        combined_mask = cv2.bitwise_or(seg_mask, dino_mask)

        # Clean small isolated noise speckles (< 0.05% of frame) and dilate edges
        if np.any(combined_mask):
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)
            if mask_dilate_px > 0:
                kernel_dilate = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (mask_dilate_px * 2 + 1, mask_dilate_px * 2 + 1),
                )
                combined_mask = cv2.dilate(combined_mask, kernel_dilate, iterations=1)

        cleaned_pil = self._inpaint(image_pil, combined_mask)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cleaned_pil.save(output_path, quality=95)

        return {
            "source": image_path,
            "output": output_path,
            "removed_count": count,
            "mask_coverage": round(float(np.mean(combined_mask > 0)), 4),
        }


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
    box_threshold: float = 0.32,
    text_threshold: float = 0.28,
    mask_dilate_px: int = 12,
) -> Tuple[List[str], dict]:
    """
    Runs glare suppression + object removal on all extracted room images and returns:
      (cleaned_image_paths, summary_stats)
    """
    os.makedirs(output_dir, exist_ok=True)
    remover = get_object_remover()

    cleaned_paths: List[str] = []
    total_removed = 0
    errors: List[str] = []

    try:
        for src_path in sorted(image_paths):
            filename = Path(src_path).name
            dst_path = os.path.join(output_dir, filename)
            try:
                info = remover.process_image(
                    image_path=src_path,
                    output_path=dst_path,
                    prompts=prompts,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    mask_dilate_px=mask_dilate_px,
                )
                print(
                    f"[ObjectRemover] Cleaned {filename}: "
                    f"mask_coverage={info['mask_coverage']}, dino_boxes={info['removed_count']}",
                    flush=True,
                )
                cleaned_paths.append(dst_path)
                total_removed += info["removed_count"]
            except Exception as e:
                import traceback
                print(f"[ObjectRemover] ERROR on {filename}: {e}", flush=True)
                traceback.print_exc()
                errors.append(f"{filename}: {e}")
                cleaned_paths.append(src_path)
    finally:
        remover.unload_models()

    return cleaned_paths, {
        "enabled": True,
        "processed_images": len(cleaned_paths),
        "removed_instances": total_removed,
        "errors": errors,
    }
