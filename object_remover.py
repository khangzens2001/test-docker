import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

DEFAULT_REMOVAL_PROMPTS: List[str] = [
    "person",
    "cabinet",
    "wardrobe",
    "cupboard",
    "shelf",
    "mirror",
    "glass",
    "picture",
    "painting",
    "poster",
    "wall clock",
    "air conditioner",
    "television",
    "curtain",
    "chair",
    "table",
    "sofa",
    "bed",
    "desk",
    "lamp",
    "refrigerator",
]

GROUNDING_MODEL_ID = os.getenv("GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-tiny")
SAM_MODEL_ID = os.getenv("SAM_MODEL", "facebook/sam-vit-base")


class RoomObjectRemover:
    """
    Detects and removes indoor clutter (people, cabinets, mirrors, glass,
    wall-mounted items, AC units, furniture) from room photos before 3D reconstruction.

    Pipeline:
      1. GroundingDINO (open-vocabulary box detection from text prompts)
      2. SAM (pixel-accurate segmentation mask per detected box)
      3. LaMa inpainting (reconstructs clean wall/floor surfaces; falls back to OpenCV TELEA)
    """

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._gd_processor = None
        self._gd_model = None
        self._sam_processor = None
        self._sam_model = None
        self._lama = None

    def _load_models(self):
        if self._gd_model is None or self._sam_model is None:
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                SamModel,
                SamProcessor,
            )

            print(f"[ObjectRemover] Loading {GROUNDING_MODEL_ID} & {SAM_MODEL_ID} on {self.device}...")
            self._gd_processor = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
            self._gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_MODEL_ID).to(self.device)
            self._gd_model.eval()

            self._sam_processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
            self._sam_model = SamModel.from_pretrained(SAM_MODEL_ID).to(self.device)
            self._sam_model.eval()

        if self._lama is None:
            try:
                from simple_lama_inpainting import SimpleLama

                self._lama = SimpleLama(device=torch.device(self.device))
                print("[ObjectRemover] SimpleLama loaded.")
            except Exception as e:
                print(f"[ObjectRemover] SimpleLama unavailable ({e}), using OpenCV inpaint fallback.")
                self._lama = False

    def _detect_and_mask(
        self,
        image_pil: Image.Image,
        prompts: List[str],
        box_threshold: float,
        text_threshold: float,
        mask_dilate_px: int,
    ) -> Tuple[np.ndarray, int]:
        text_query = ". ".join(p.strip() for p in prompts if p.strip()) + "."
        inputs = self._gd_processor(images=image_pil, text=text_query, return_tensors="pt").to(self.device)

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
            h, w = image_pil.size[1], image_pil.size[0]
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

        combined_mask = np.zeros((image_pil.size[1], image_pil.size[0]), dtype=np.uint8)
        for obj_masks in masks:
            # Take the highest-resolution primary mask (index 0)
            m = obj_masks[0].numpy() > 0.5
            combined_mask[m] = 255

        if mask_dilate_px > 0 and np.any(combined_mask):
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (mask_dilate_px * 2 + 1, mask_dilate_px * 2 + 1),
            )
            combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)

        return combined_mask, int(len(boxes))

    def _inpaint(self, image_pil: Image.Image, mask_u8: np.ndarray) -> Image.Image:
        if not np.any(mask_u8):
            return image_pil

        if self._lama and self._lama is not False:
            mask_pil = Image.fromarray(mask_u8).convert("L")
            return self._lama(image_pil, mask_pil)

        # OpenCV fallback if SimpleLama is not installed
        bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def process_image(
        self,
        image_path: str,
        output_path: str,
        prompts: Optional[List[str]] = None,
        box_threshold: float = 0.28,
        text_threshold: float = 0.25,
        mask_dilate_px: int = 10,
    ) -> dict:
        self._load_models()
        prompt_list = prompts if prompts else DEFAULT_REMOVAL_PROMPTS

        image_pil = Image.open(image_path).convert("RGB")
        mask_u8, count = self._detect_and_mask(
            image_pil=image_pil,
            prompts=prompt_list,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            mask_dilate_px=mask_dilate_px,
        )

        cleaned_pil = self._inpaint(image_pil, mask_u8)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cleaned_pil.save(output_path, quality=95)

        return {
            "source": image_path,
            "output": output_path,
            "removed_count": count,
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
    box_threshold: float = 0.28,
    text_threshold: float = 0.25,
    mask_dilate_px: int = 10,
) -> Tuple[List[str], dict]:
    """
    Runs object removal on all extracted room images and returns:
      (cleaned_image_paths, summary_stats)
    """
    os.makedirs(output_dir, exist_ok=True)
    remover = get_object_remover()

    cleaned_paths: List[str] = []
    total_removed = 0
    errors: List[str] = []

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
            cleaned_paths.append(dst_path)
            total_removed += info["removed_count"]
        except Exception as e:
            errors.append(f"{filename}: {e}")
            cleaned_paths.append(src_path)

    return cleaned_paths, {
        "enabled": True,
        "processed_images": len(cleaned_paths),
        "removed_instances": total_removed,
        "errors": errors,
    }
