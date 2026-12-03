import os
"""
SAM2 Segmentation Module — YOLO bbox → pixel-accurate food mask.

Uses Meta's SAM 2.1 (Segment Anything Model 2) with YOLO bounding boxes
as spatial prompts to produce accurate food segmentation masks.

Post-processing includes:
  - Boundary erosion to strip plate/bowl rim pixels
  - Oversized-mask flagging (>90% of bbox → likely plate included)
  - Touching-food merge detection (high IoU between masks of different classes)

Fallback: if SAM2 is not available, returns rectangular bbox masks.
"""

import os
import numpy as np
import cv2
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Result from segmenting a single food detection."""
    mask: np.ndarray              # binary mask (H, W), dtype bool
    class_name: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    warnings: List[str] = field(default_factory=list)
    # --- provenance (defaults keep SAM2Segmenter/YOLO behaviour unchanged) ---
    source: str = "yolo"                 # "yolo" dish | "foodsam_ingredient"
    is_ingredient: bool = False          # True for FoodSAM-only ingredient items
    component_id: str = ""               # FoodSAM component trace id
    semantic_purity: Optional[float] = None  # majority-label share (ingredients)
    mapping_type: str = ""               # direct | approximate | generic


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = (mask_a & mask_b).sum()
    union = (mask_a | mask_b).sum()
    return float(intersection / union) if union > 0 else 0.0


def erode_boundary(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Shrink mask slightly to strip likely plate/bowl rim pixels.
    
    Tune kernel_size empirically against ground-truth masks.
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


def flag_oversized_mask(mask: np.ndarray, bbox_area: float,
                        threshold: float = 0.90) -> bool:
    """Return True if mask area exceeds threshold fraction of bbox area.
    
    Likely means the plate/bowl got included — flag for manual review.
    """
    mask_area = mask.sum()
    return (mask_area / bbox_area) > threshold if bbox_area > 0 else False


def check_mask_multiplicity(masks: List[np.ndarray],
                             class_names: List[str]) -> List[str]:
    """Heuristic: if two YOLO boxes for different classes produce nearly
    identical masks (IoU > 0.5), flag for review — SAM likely merged them."""
    warnings = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            iou = _mask_iou(masks[i], masks[j])
            if iou > 0.5:
                warnings.append(
                    f"Masks for '{class_names[i]}' and '{class_names[j]}' "
                    f"overlap significantly (IoU={iou:.2f}) — SAM may have "
                    f"merged touching foods."
                )
    return warnings


class SAM2Segmenter:
    """Segment food items using SAM 2.1 prompted by YOLO bounding boxes.
    
    Args:
        model_cfg: SAM2 config yaml path (e.g. "configs/sam2.1/sam2.1_hiera_small.yaml")
        checkpoint: Path to SAM2 checkpoint .pt file
        device: "cuda" or "cpu"
        erode_kernel: kernel size for boundary erosion post-processing
        oversized_threshold: flag masks exceeding this fraction of bbox area
    """

    def __init__(
        self,
        model_cfg: str = None,
        checkpoint: str = None,
        device: str = None,
        erode_kernel: int = None,
        min_mask_threshold: float = None,
        oversized_threshold: float = None,
    ):
        from pipeline_config import (
            SAM2_MODEL_CFG, SAM2_CHECKPOINT, DEVICE,
            SAM2_ERODE_KERNEL_SIZE, SAM2_MIN_MASK_RATIO, SAM2_OVERSIZED_MASK_THRESHOLD,
        )

        self.model_cfg = model_cfg or SAM2_MODEL_CFG
        self.checkpoint = checkpoint or SAM2_CHECKPOINT
        self.device = device or DEVICE
        self.erode_kernel = erode_kernel or SAM2_ERODE_KERNEL_SIZE
        self.min_mask_threshold = min_mask_threshold or SAM2_MIN_MASK_RATIO
        self.oversized_threshold = oversized_threshold or SAM2_OVERSIZED_MASK_THRESHOLD

        self._predictor = None
        self._available = None
        self._use_hf_sam = False

    def _load_model(self):
        """Lazy-load SAM2 model on first use."""
        if self._predictor is not None or (
            getattr(self, "_use_hf_sam", False) and getattr(self, "_hf_model", None) is not None
        ):
            return

        # 1. Try SAM2 via build_sam2 with local checkpoint (Fast & offline)
        if os.path.exists(self.checkpoint):
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                sam2_model = build_sam2(
                    self.model_cfg,
                    self.checkpoint,
                    device=self.device,
                )
                self._predictor = SAM2ImagePredictor(sam2_model)
                self._available = True
                logger.info(
                    f"SAM2 loaded successfully from checkpoint: cfg={self.model_cfg}, "
                    f"ckpt={self.checkpoint}, device={self.device}"
                )
                return
            except Exception as e:
                logger.info(f"SAM2 build_sam2 from local checkpoint failed: {e}")

        # 2. Try SAM2 via from_pretrained (HuggingFace Hub)
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            logger.info("Attempting to load SAM2 via from_pretrained('facebook/sam2.1-hiera-small')...")
            self._predictor = SAM2ImagePredictor.from_pretrained(
                "facebook/sam2.1-hiera-small",
                device=self.device
            )
            self._available = True
            logger.info(f"SAM2 loaded successfully via from_pretrained, device={self.device}")
            return
        except Exception as e:
            logger.info(f"SAM2 from_pretrained not available: {e}")

        # 3. Try HuggingFace Transformers SAM
        try:
            from transformers import SamModel, SamProcessor
            logger.info("Attempting to load SAM via transformers ('facebook/sam-vit-base')...")
            self._hf_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
            self._hf_model = SamModel.from_pretrained("facebook/sam-vit-base").to(self.device)
            self._hf_model.eval()
            self._available = True
            self._use_hf_sam = True
            logger.info("HuggingFace SAM loaded successfully!")
            return
        except Exception as e:
            logger.warning(f"Neural segmentation model not available ({e}). Using refined GrabCut/Otsu fallback.")
            self._available = False

    @property
    def is_available(self) -> bool:
        """Check if SAM2 model loaded successfully."""
        if self._available is None:
            self._load_model()
        return self._available

    def _bbox_fallback_mask(
        self, image_rgb: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Create a refined foreground mask using GrabCut/ellipse within the bbox."""
        h, w = image_rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 4 or bh <= 4:
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            return mask

        # Refined elliptical crop to avoid table background corners of rectangle
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        axes = (int(bw * 0.45), int(bh * 0.45))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        
        # GrabCut refinement within the bbox
        try:
            crop = image_rgb[y1:y2, x1:x2]
            gc_mask = np.zeros(crop.shape[:2], np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            rect = (max(1, int(bw * 0.05)), max(1, int(bh * 0.05)), int(bw * 0.9), int(bh * 0.9))
            cv2.grabCut(crop, gc_mask, rect, bgdModel, fgdModel, 2, cv2.GC_INIT_WITH_RECT)
            gc_fg = (gc_mask == 1) | (gc_mask == 3)
            refined_mask = np.zeros((h, w), dtype=bool)
            refined_mask[y1:y2, x1:x2] = gc_fg
            if refined_mask.sum() > 0.15 * (bw * bh):
                return refined_mask
        except Exception:
            pass

        return mask.astype(bool)

    def segment(
        self,
        image_rgb: np.ndarray,
        detections: List[dict],
    ) -> List[SegmentationResult]:
        """Segment all detected food items in the image.
        
        Args:
            image_rgb: Input image in RGB format, shape (H, W, 3), uint8
            detections: List of dicts with keys:
                - "bbox": (x1, y1, x2, y2)
                - "class_name": str
                - "confidence": float
        
        Returns:
            List of SegmentationResult, one per detection.
        """
        self._load_model()
        results = []
        all_masks = []
        all_class_names = []

        import torch

        h_orig, w_orig = image_rgb.shape[:2]
        max_dim = 1024
        if max(h_orig, w_orig) > max_dim:
            scale_sam = max_dim / float(max(h_orig, w_orig))
            w_sam, h_sam = int(round(w_orig * scale_sam)), int(round(h_orig * scale_sam))
            image_sam = cv2.resize(image_rgb, (w_sam, h_sam))
        else:
            scale_sam = 1.0
            image_sam = image_rgb

        if self._available and not getattr(self, "_use_hf_sam", False) and self._predictor is not None:
            # Set the image once for all prompts with inference mode
            with torch.inference_mode():
                self._predictor.set_image(image_sam)

        for det in detections:
            bbox = det["bbox"]
            class_name = det["class_name"]
            confidence = det.get("confidence", 0.0)
            warnings = []

            x1, y1, x2, y2 = bbox
            bbox_area = max(1, (x2 - x1) * (y2 - y1))

            if self._available and not getattr(self, "_use_hf_sam", False):
                try:
                    # Scale bbox for SAM2 predictor
                    sbx1, sby1 = x1 * scale_sam, y1 * scale_sam
                    sbx2, sby2 = x2 * scale_sam, y2 * scale_sam
                    s_bbox_area = max(1, (sbx2 - sbx1) * (sby2 - sby1))

                    with torch.inference_mode():
                        input_box = np.array([[sbx1, sby1, sbx2, sby2]])
                        masks_pred, scores, _ = self._predictor.predict(
                            box=input_box,
                            multimask_output=True,
                        )
                    # SAM returns 3 candidate masks at different granularities
                    candidate_masks = [m.astype(bool) for m in masks_pred]
                    valid_candidates = [m for m in candidate_masks if (m.sum() / s_bbox_area) >= self.min_mask_threshold]
                    if valid_candidates:
                        mask_small = min(valid_candidates, key=lambda m: m.sum())
                    else:
                        mask_small = max(candidate_masks, key=lambda m: m.sum())

                    # If mask is still under threshold, supplement with point prompts
                    if (mask_small.sum() / s_bbox_area) < self.min_mask_threshold:
                        scx, scy = (sbx1 + sbx2) / 2.0, (sby1 + sby2) / 2.0
                        sbw, sbh = float(sbx2 - sbx1), float(sby2 - sby1)
                        point_coords = np.array([
                            [scx, scy],
                            [scx - sbw * 0.2, scy - sbh * 0.2],
                            [scx + sbw * 0.2, scy - sbh * 0.2],
                            [scx - sbw * 0.2, scy + sbh * 0.2],
                            [scx + sbw * 0.2, scy + sbh * 0.2],
                        ])
                        point_labels = np.array([1, 1, 1, 1, 1])
                        with torch.inference_mode():
                            m_pt, pt_scores_raw, _ = self._predictor.predict(
                                point_coords=point_coords,
                                point_labels=point_labels,
                                box=input_box,
                                multimask_output=True,
                            )
                        pt_masks = [m.astype(bool) for m in m_pt]
                        # Select by SAM's own predicted-IoU score, not by
                        # area: the largest point mask routinely swells to the
                        # whole bowl (measured: mask spilled 24 px outside the
                        # YOLO bbox and inflated a pho bowl to 0.865 fill).
                        pt_scores = [float(s) for s in pt_scores_raw]
                        order = np.argsort(pt_scores)[::-1]
                        best_idx = int(order[0])
                        # Near-tie (scores within 0.02): prefer the SMALLER
                        # mask. The scores are frequently within noise of each
                        # other (measured 0.892 vs 0.891), and CUDA
                        # non-determinism can swap them between runs — the
                        # smaller mask is the conservative, deterministic
                        # choice (under-counting beats integrating the bowl).
                        if (len(order) > 1
                                and pt_scores[order[0]] - pt_scores[order[1]] < 0.02):
                            areas = [int(m.sum()) for m in pt_masks]
                            if areas[order[1]] < areas[order[0]]:
                                best_idx = int(order[1])
                        best_pt = pt_masks[best_idx]
                        # The YOLO detection bounds the food — any mask spill
                        # beyond it is segmentation noise, so clip.
                        best_pt[:int(sby1), :] = False
                        best_pt[int(sby2):, :] = False
                        best_pt[:, :int(sbx1)] = False
                        best_pt[:, int(sbx2):] = False
                        if (best_pt.sum() / s_bbox_area) > (mask_small.sum() / s_bbox_area):
                            mask_small = best_pt

                    # Resize mask back to full original resolution
                    if scale_sam != 1.0:
                        try:
                            mask = cv2.resize(
                                mask_small.astype(np.uint8),
                                (w_orig, h_orig),
                                interpolation=cv2.INTER_NEAREST
                            ) > 0
                        except Exception:
                            from PIL import Image as PILImage
                            pil_m = PILImage.fromarray(mask_small.astype(np.uint8) * 255)
                            mask = np.array(pil_m.resize((w_orig, h_orig), PILImage.NEAREST)) > 0
                    else:
                        mask = mask_small

                    # If still under threshold on full scale, supplement with foreground fallback
                    if (mask.sum() / bbox_area) < self.min_mask_threshold:
                        fallback_fg = self._bbox_fallback_mask(image_rgb, bbox)
                        mask = mask | fallback_fg

                except Exception as e:
                    logger.warning(
                        f"SAM2 predict failed for '{class_name}': {e}. "
                        f"Using refined fallback."
                    )
                    mask = self._bbox_fallback_mask(image_rgb, bbox)
                    warnings.append(f"SAM2 prediction failed: {e}")
            elif self._available and getattr(self, "_use_hf_sam", False):
                try:
                    import torch
                    from PIL import Image as PILImage
                    pil_img = PILImage.fromarray(image_rgb)
                    # input_boxes shape: [[[x1, y1, x2, y2]]]
                    input_boxes = [[[float(x1), float(y1), float(x2), float(y2)]]]
                    inputs = self._hf_processor(pil_img, input_boxes=input_boxes, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        outputs = self._hf_model(**inputs)
                    masks_pred = self._hf_processor.image_processor.post_process_masks(
                        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
                    )
                    # masks_pred[0] shape: (1, 3, H, W)
                    candidate_masks = [masks_pred[0][0, i].numpy().astype(bool) for i in range(masks_pred[0].shape[1])]
                    valid_candidates = [m for m in candidate_masks if (m.sum() / bbox_area) >= self.min_mask_threshold]
                    mask = min(valid_candidates, key=lambda m: m.sum()) if valid_candidates else max(candidate_masks, key=lambda m: m.sum())
                    if (mask.sum() / bbox_area) < self.min_mask_threshold:
                        mask = mask | self._bbox_fallback_mask(image_rgb, bbox)
                except Exception as e:
                    logger.warning(f"HF SAM predict failed: {e}. Using refined fallback.")
                    mask = self._bbox_fallback_mask(image_rgb, bbox)
                    warnings.append(f"SAM prediction failed: {e}")
            else:
                mask = self._bbox_fallback_mask(image_rgb, bbox)
                warnings.append("Neural segmentation not available — using refined GrabCut/ellipse mask")

            # Post-processing: boundary erosion
            mask = erode_boundary(mask, self.erode_kernel)

            # Post-processing: flag oversized masks
            if flag_oversized_mask(mask, bbox_area, self.oversized_threshold):
                warnings.append(
                    f"Mask for '{class_name}' covers >{self.oversized_threshold*100:.0f}% "
                    f"of bbox — plate/bowl rim may be included."
                )

            results.append(SegmentationResult(
                mask=mask,
                class_name=class_name,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=confidence,
                warnings=warnings,
            ))
            all_masks.append(mask)
            all_class_names.append(class_name)

        # Post-processing: check for merged masks between different classes
        merge_warnings = check_mask_multiplicity(all_masks, all_class_names)
        if merge_warnings:
            for result in results:
                result.warnings.extend(merge_warnings)

        if self._available and hasattr(self, "_predictor") and self._predictor is not None:
            if hasattr(self._predictor, "reset_predictor"):
                try:
                    self._predictor.reset_predictor()
                except Exception:
                    pass

        return results

    def visualize_masks(
        self,
        image_rgb: np.ndarray,
        seg_results: List[SegmentationResult],
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Overlay colored masks on the original image for visualization.
        
        Returns image_rgb with semi-transparent mask overlays and labels.
        """
        overlay = image_rgb.copy()
        # Generate distinct colors for each detection
        colors = [
            (255, 100, 100), (100, 255, 100), (100, 100, 255),
            (255, 255, 100), (255, 100, 255), (100, 255, 255),
            (200, 150, 50),  (50, 200, 150),  (150, 50, 200),
        ]

        for i, seg in enumerate(seg_results):
            color = colors[i % len(colors)]
            mask_3ch = np.stack([seg.mask] * 3, axis=-1)
            color_mask = np.zeros_like(overlay)
            color_mask[:] = color
            overlay = np.where(mask_3ch, 
                              (overlay * (1 - alpha) + color_mask * alpha).astype(np.uint8),
                              overlay)

            # Draw bbox and label
            x1, y1, x2, y2 = seg.bbox
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{seg.class_name} ({seg.confidence:.0%})"
            cv2.putText(overlay, label, (x1, max(y1 - 8, 12)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                       cv2.LINE_AA)

        return overlay



class MobileSAMSegmenter:
    """Segment food items using MobileSAM (TinyViT) via Ultralytics SAMPredictor.

    Runs the TinyViT image encoder once per image (`get_im_features`), then
    decodes masks per bounding box prompt (`prompt_inference`) and scales masks
    back to original image coordinates.

    Config C (production default):
      - `prefers_full_res = True`: consumes aspect-preserving `volume_source_image`
        directly (Ultralytics LetterBox(1024, center=False) preserves aspect ratio
        internally; avoids 640x640 stretch distortion and INTER_NEAREST rescale).
      - Candidate area filter (`min_mask_threshold = 2/3` bbox, pick smallest
        valid candidate else largest candidate), NO erosion, NO GrabCut OR on
        valid masks < 2/3 bbox. GrabCut is strictly an emergency fallback when
        the model is unavailable, raises an exception, or returns an empty/invalid
        mask.
    """

    prefers_full_res = True

    def __init__(
        self,
        checkpoint: str = None,
        device: str = None,
        erode_kernel: int = None,
        min_mask_threshold: float = None,
        oversized_threshold: float = None,
        enable_candidate_filter: bool = None,
        enable_erosion: bool = None,
    ):
        from pipeline_config import (
            MOBILESAM_CHECKPOINT,
            DEVICE,
            MOBILESAM_ENABLE_CANDIDATE_FILTER,
            MOBILESAM_ENABLE_EROSION,
            MOBILESAM_ERODE_KERNEL_SIZE,
            MOBILESAM_MIN_MASK_RATIO,
            MOBILESAM_OVERSIZED_MASK_THRESHOLD,
        )

        self.checkpoint = checkpoint or MOBILESAM_CHECKPOINT
        self.device = device or DEVICE
        self.enable_candidate_filter = (
            enable_candidate_filter
            if enable_candidate_filter is not None
            else MOBILESAM_ENABLE_CANDIDATE_FILTER
        )
        self.enable_erosion = (
            enable_erosion if enable_erosion is not None else MOBILESAM_ENABLE_EROSION
        )
        self.erode_kernel = erode_kernel if erode_kernel is not None else MOBILESAM_ERODE_KERNEL_SIZE
        self.min_mask_threshold = (
            min_mask_threshold if min_mask_threshold is not None else MOBILESAM_MIN_MASK_RATIO
        )
        self.oversized_threshold = (
            oversized_threshold if oversized_threshold is not None else MOBILESAM_OVERSIZED_MASK_THRESHOLD
        )
        self._predictor = None
        self._available = None
        self.last_emergency_fallback_count: int = 0
        self.last_emergency_fallback_reasons: List[str] = []

    def _load_model(self):
        """Lazy-load MobileSAM via Ultralytics SAMPredictor."""
        if self._predictor is not None:
            return
        import torch  # noqa: F401 (must precede av so CUDA stays available)
        try:
            import av  # noqa: F401
        except Exception:
            pass
        try:
            from ultralytics.models.sam import Predictor as SAMPredictor

            ckpt = self.checkpoint if os.path.isfile(self.checkpoint) else "mobile_sam.pt"
            overrides = dict(
                conf=0.25,
                task="segment",
                mode="predict",
                imgsz=1024,
                model=ckpt,
                device=self.device,
                save=False,
                verbose=False,
            )
            self._predictor = SAMPredictor(overrides=overrides)
            self._predictor.setup_model(model=None, verbose=False)
            self._available = True
            logger.info(f"MobileSAM loaded successfully via Ultralytics SAMPredictor ({ckpt}), device={self.device}")
        except Exception as e:
            logger.warning(f"MobileSAM not available ({e}). Using refined GrabCut/ellipse fallback.")
            self._available = False

    @property
    def is_available(self) -> bool:
        if self._available is None:
            self._load_model()
        return bool(self._available)

    @staticmethod
    def _bbox_fallback_mask(
        image_rgb: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Refined GrabCut/ellipse fallback mask within the bbox."""
        h, w = image_rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 4 or bh <= 4:
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            return mask
        try:
            crop = image_rgb[y1:y2, x1:x2]
            gc_mask = np.zeros(crop.shape[:2], np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            rect = (max(1, int(bw * 0.05)), max(1, int(bh * 0.05)), int(bw * 0.9), int(bh * 0.9))
            cv2.grabCut(crop, gc_mask, rect, bgdModel, fgdModel, 2, cv2.GC_INIT_WITH_RECT)
            gc_fg = (gc_mask == 1) | (gc_mask == 3)
            refined_mask = np.zeros((h, w), dtype=bool)
            refined_mask[y1:y2, x1:x2] = gc_fg
            if refined_mask.sum() > 0.15 * (bw * bh):
                return refined_mask
        except Exception:
            pass
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            mask,
            ((x1 + x2) // 2, (y1 + y2) // 2),
            (int(bw * 0.45), int(bh * 0.45)),
            0, 0, 360, 255, -1,
        )
        return mask.astype(bool)

    def segment(
        self,
        image_rgb: np.ndarray,
        detections: List[dict],
        raw_only: bool = False,
    ) -> List[SegmentationResult]:
        """Segment detected food items using MobileSAM box prompts.

        Args:
            image_rgb: Input RGB image (H, W, 3), uint8.
            detections: List of dicts with "bbox", "class_name", "confidence".
            raw_only: If True, returns pure model output (argmax score mask
                scaled to original image size, without heuristic candidate
                filtering, point-prompt supplement, fallback, or erosion).
        """
        self._load_model()
        results: List[SegmentationResult] = []
        all_masks: List[np.ndarray] = []
        all_class_names: List[str] = []
        self.last_emergency_fallback_count = 0
        self.last_emergency_fallback_reasons = []

        import torch
        from ultralytics.utils import ops

        h_orig, w_orig = image_rgb.shape[:2]

        def _is_valid_mask(m) -> bool:
            return (
                isinstance(m, np.ndarray)
                and m.ndim == 2
                and m.shape == (h_orig, w_orig)
                and bool(m.any())
            )

        def _emergency_fallback(reason: str, bbox_xyxy, cls_lbl: str, warns: List[str]) -> np.ndarray:
            self.last_emergency_fallback_count += 1
            self.last_emergency_fallback_reasons.append(f"{cls_lbl}:{reason}")
            logger.warning(
                f"MobileSAM emergency GrabCut fallback for '{cls_lbl}' "
                f"(reason={reason}, count={self.last_emergency_fallback_count})"
            )
            warns.append(f"MobileSAM emergency fallback ({reason})")
            return self._bbox_fallback_mask(image_rgb, bbox_xyxy)
        # Ultralytics SAMPredictor.preprocess flips channels [..., ::-1] (expects BGR)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        encode_error: Optional[Exception] = None
        if self._available and self._predictor is not None and len(detections) > 0:
            try:
                self._predictor.reset_image()
                self._predictor.batch = [["in_memory.jpg"], [image_bgr], None]
                with torch.inference_mode():
                    im_tensor = self._predictor.preprocess([image_bgr])
                    self._predictor.im = im_tensor
                    self._predictor.features = self._predictor.get_im_features(im_tensor)
            except Exception as e:
                encode_error = e
                logger.warning(f"MobileSAM image encode failed: {e}")

        for det in detections:
            bbox = det["bbox"]
            class_name = det["class_name"]
            confidence = det.get("confidence", 0.0)
            warnings: List[str] = []
            x1, y1, x2, y2 = bbox
            bbox_area = max(1.0, float((x2 - x1) * (y2 - y1)))

            if encode_error is not None:
                if raw_only:
                    mask = np.zeros((h_orig, w_orig), dtype=bool)
                    warnings.append(f"MobileSAM image encode failed: {encode_error}")
                else:
                    mask = _emergency_fallback(
                        f"encode_exception:{type(encode_error).__name__}", bbox, class_name, warnings
                    )
            elif self._available and self._predictor is not None:
                try:
                    with torch.inference_mode():
                        pred_logits, pred_scores = self._predictor.prompt_inference(
                            self._predictor.im,
                            bboxes=[[float(x1), float(y1), float(x2), float(y2)]],
                            multimask_output=True,
                        )
                        if (
                            pred_logits is None
                            or pred_logits.ndim < 3
                            or pred_logits.shape[0] == 0
                            or pred_logits.numel() == 0
                        ):
                            cand_masks = np.zeros((0, h_orig, w_orig), dtype=bool)
                            scores_np = np.zeros((0,), dtype=np.float32)
                        else:
                            scaled_logits = ops.scale_masks(
                                pred_logits[None].float(), (h_orig, w_orig), padding=False
                            )[0]
                            cand_masks = (
                                (scaled_logits > self._predictor.model.mask_threshold)
                                .cpu()
                                .numpy()
                                .astype(bool)
                            )
                            scores_np = pred_scores.cpu().numpy()

                    if cand_masks.ndim < 3 or cand_masks.shape[0] == 0:
                        mask = np.zeros((h_orig, w_orig), dtype=bool)
                    elif raw_only or not self.enable_candidate_filter:
                        best_idx = int(np.argmax(scores_np))
                        mask = cand_masks[best_idx]
                    else:
                        candidate_list = [cand_masks[i] for i in range(cand_masks.shape[0])]
                        valid_candidates = [
                            m for m in candidate_list
                            if (m.sum() / bbox_area) >= self.min_mask_threshold
                        ]
                        if valid_candidates:
                            mask = min(valid_candidates, key=lambda m: m.sum())
                        else:
                            mask = max(candidate_list, key=lambda m: m.sum())

                    # Emergency fallback ONLY when output mask is empty or invalid shape.
                    # Valid non-empty masks with area < min_mask_threshold are preserved verbatim.
                    if not raw_only and not _is_valid_mask(mask):
                        mask = _emergency_fallback("empty_or_invalid_mask", bbox, class_name, warnings)
                except Exception as e:
                    logger.warning(f"MobileSAM predict failed for '{class_name}': {e}")
                    if raw_only:
                        mask = np.zeros((h_orig, w_orig), dtype=bool)
                        warnings.append(f"MobileSAM prediction failed: {e}")
                    else:
                        mask = _emergency_fallback(
                            f"prediction_exception:{type(e).__name__}", bbox, class_name, warnings
                        )
            else:
                if raw_only:
                    mask = np.zeros((h_orig, w_orig), dtype=bool)
                    warnings.append("MobileSAM not available")
                else:
                    mask = _emergency_fallback("model_unavailable", bbox, class_name, warnings)

            if not raw_only and self.enable_erosion and self.erode_kernel and self.erode_kernel > 0:
                mask = erode_boundary(mask, self.erode_kernel)

            if flag_oversized_mask(mask, bbox_area, self.oversized_threshold):
                warnings.append(
                    f"Mask for '{class_name}' covers >{self.oversized_threshold*100:.0f}% "
                    f"of bbox ? plate/bowl rim may be included."
                )

            results.append(SegmentationResult(
                mask=mask,
                class_name=class_name,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=confidence,
                warnings=warnings,
            ))
            all_masks.append(mask)
            all_class_names.append(class_name)

        merge_warnings = check_mask_multiplicity(all_masks, all_class_names)
        if merge_warnings:
            for r in results:
                r.warnings.extend(merge_warnings)

        if self.last_emergency_fallback_count > 0:
            logger.warning(
                f"MobileSAM emergency fallback summary: "
                f"{self.last_emergency_fallback_count}/{len(detections)} detections "
                f"({self.last_emergency_fallback_reasons})"
            )

        if self._available and self._predictor is not None:
            self._predictor.reset_image()

        return results

    def visualize_masks(
        self,
        image_rgb: np.ndarray,
        seg_results: List[SegmentationResult],
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Overlay colored masks on the original image for visualization."""
        overlay = image_rgb.copy()
        colors = [
            (255, 100, 100), (100, 255, 100), (100, 100, 255),
            (255, 255, 100), (255, 100, 255), (100, 255, 255),
            (200, 150, 50),  (50, 200, 150),  (150, 50, 200),
        ]
        for i, seg in enumerate(seg_results):
            color = colors[i % len(colors)]
            mask_3ch = np.stack([seg.mask] * 3, axis=-1)
            color_mask = np.zeros_like(overlay)
            color_mask[:] = color
            overlay = np.where(
                mask_3ch,
                (overlay * (1 - alpha) + color_mask * alpha).astype(np.uint8),
                overlay,
            )
            x1, y1, x2, y2 = seg.bbox
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{seg.class_name} ({seg.confidence:.0%})"
            cv2.putText(
                overlay, label, (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
        return overlay
