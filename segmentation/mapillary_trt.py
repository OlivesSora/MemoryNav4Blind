"""Mapillary Mask2Former 224x224 TensorRT walkable-region predictor.

The worker returns the same full-resolution boolean walkable mask previously
provided by CAT-Seg. Inference uses a bottom-aligned, centered crop whose source
dimensions are 224/384 of the original frame, resized to the fixed engine input.
"""
from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
from transformers import AutoConfig, AutoImageProcessor

from memory_nav.segmentation.catseg_trt import _CudaRuntime, _TensorRTEngine

INPUT_SIZE = 224
FALLBACK_SIZE = 384
REFERENCE_SIZE = 384
MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
DEFAULT_CONFIDENCE_THRESHOLD = 0.293
WALKABLE_CLASSES = {
    "road", "service lane", "sidewalk", "pedestrian area",
    "crosswalk - plain", "curb cut", "bike lane",
}
DEFAULT_ENGINE = Path(
    "/home/wheeltec/projects/xzd/vistas_tensorrt/vistas_mask2former_224_fp16.engine"
)
DEFAULT_FALLBACK_ENGINE = Path(
    "/home/wheeltec/projects/xzd/vistas_tensorrt/vistas_mask2former_384_fp16.engine"
)


def crop_bounds(height: int, width: int) -> tuple[int, int, int, int]:
    """Return centered, bottom-aligned source crop at the 224/384 ratio."""
    ratio = INPUT_SIZE / REFERENCE_SIZE
    crop_w = max(1, round(width * ratio))
    crop_h = max(1, round(height * ratio))
    x0 = (width - crop_w) // 2
    y0 = height - crop_h
    return x0, y0, x0 + crop_w, height


class MapillaryTensorRTPredictor:
    """Fixed-shape Mapillary TensorRT engine returning a full-frame walkable mask."""

    def __init__(
        self,
        engine_path: str | Path = DEFAULT_ENGINE,
        fallback_engine_path: str | Path = DEFAULT_FALLBACK_ENGINE,
        model_id: str = MODEL_ID,
        tensorrt_python_path: str | None = "/usr/lib/python3.10/dist-packages",
        warmup: int = 1,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        if warmup < 0:
            raise ValueError("warmup must be non-negative")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        self.confidence_threshold = float(confidence_threshold)
        self.processor = AutoImageProcessor.from_pretrained(
            model_id, local_files_only=True, use_fast=False
        )
        config = AutoConfig.from_pretrained(model_id, local_files_only=True)
        labels = {int(k): str(v).casefold() for k, v in config.id2label.items()}
        self.walkable_ids = tuple(
            idx for idx, label in labels.items() if label in WALKABLE_CLASSES
        )
        missing = WALKABLE_CLASSES - {labels[idx] for idx in self.walkable_ids}
        if missing:
            raise ValueError(f"Mapillary model is missing walkable classes: {sorted(missing)}")

        import sys
        if tensorrt_python_path and tensorrt_python_path not in sys.path:
            sys.path.append(tensorrt_python_path)
        import tensorrt as trt

        self.cuda = _CudaRuntime()
        self.stream = self.cuda.stream()
        self.engine224 = _TensorRTEngine(
            Path(engine_path).expanduser(), trt, self.cuda, self.stream,
            {"pixel_values": (1, 3, INPUT_SIZE, INPUT_SIZE)},
        )
        self.engine384 = _TensorRTEngine(
            Path(fallback_engine_path).expanduser(), trt, self.cuda, self.stream,
            {"pixel_values": (1, 3, FALLBACK_SIZE, FALLBACK_SIZE)},
        )
        self._last_valid_mask: np.ndarray | None = None
        self.last_confidence: float | None = None
        self.last_fallback_used = False
        zero224 = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        zero384 = np.zeros((1, 3, FALLBACK_SIZE, FALLBACK_SIZE), dtype=np.float32)
        for _ in range(warmup):
            self.engine224.run({"pixel_values": zero224})
            self.engine384.run({"pixel_values": zero384})

    def _input_tensor(self, crop_bgr: np.ndarray, size: int) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        self.processor.size = {"height": size, "width": size}
        return self.processor(images=rgb, return_tensors="np")["pixel_values"].astype(np.float32)

    def _decode(self, outputs: dict[str, np.ndarray], size_wh: tuple[int, int]) -> tuple[np.ndarray, float]:
        class_logits = outputs["class_logits"][0].astype(np.float32)
        class_logits -= class_logits.max(axis=-1, keepdims=True)
        class_probs = np.exp(class_logits)
        class_probs /= class_probs.sum(axis=-1, keepdims=True)
        class_probs = class_probs[:, :-1]  # drop no-object class

        mask_logits = outputs["mask_logits"][0].astype(np.float32)
        mask_probs = 1.0 / (1.0 + np.exp(-np.clip(mask_logits, -80.0, 80.0)))
        scores = np.einsum("qc,qhw->chw", class_probs, mask_probs, optimize=True)
        width, height = size_wh
        scores = np.stack([
            cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR)
            for channel in scores
        ])
        denominator = np.maximum(scores.sum(axis=0), 1e-8)
        walkable_mass = scores[np.asarray(self.walkable_ids)].sum(axis=0) / denominator
        return scores.argmax(axis=0), float(walkable_mass.mean())

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("expected a BGR image with three channels")
        height, width = image_bgr.shape[:2]
        x0, y0, x1, y1 = crop_bounds(height, width)
        crop = image_bgr[y0:y1, x0:x1]
        tensor = self._input_tensor(crop, INPUT_SIZE)
        outputs = self.engine224.run({"pixel_values": tensor})
        labels, confidence = self._decode(outputs, (crop.shape[1], crop.shape[0]))
        self.last_confidence = confidence
        self.last_fallback_used = confidence < self.confidence_threshold
        if self.last_fallback_used:
            full_tensor = self._input_tensor(image_bgr, FALLBACK_SIZE)
            full_outputs = self.engine384.run({"pixel_values": full_tensor})
            full_labels, _ = self._decode(full_outputs, (width, height))
            full_mask = np.isin(full_labels, self.walkable_ids)
            self._last_valid_mask = np.ones((height, width), dtype=bool)
        else:
            crop_walkable = np.isin(labels, self.walkable_ids)
            full_mask = np.zeros((height, width), dtype=bool)
            full_mask[y0:y1, x0:x1] = crop_walkable
            self._last_valid_mask = np.zeros((height, width), dtype=bool)
            self._last_valid_mask[y0:y1, x0:x1] = True
        return full_mask

    def valid_mask(self, image_shape: tuple[int, ...]) -> np.ndarray:
        """Pixels covered by the latest inference, in full-frame coordinates."""
        if self._last_valid_mask is not None and self._last_valid_mask.shape == image_shape[:2]:
            return self._last_valid_mask.copy()
        height, width = image_shape[:2]
        x0, y0, x1, y1 = crop_bounds(height, width)
        valid = np.zeros((height, width), dtype=bool)
        valid[y0:y1, x0:x1] = True
        return valid

    def close(self) -> None:
        for name in ("engine224", "engine384"):
            engine = getattr(self, name, None)
            if engine is not None:
                engine.close()
                setattr(self, name, None)
        stream = getattr(self, "stream", None)
        if stream is not None:
            stream.close()
            self.stream = None
        gc.collect()
