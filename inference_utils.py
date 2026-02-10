"""Inference utilities for TFLite YOLOv8 edge deployment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import cv2
import numpy as np


class ModelFormat(Enum):
    """YOLOv8 output format."""
    MONOBLOCK = "monoblock"      # 1 output: [1, 84, N]
    TRIPLEBLOCK = "tripleblock"  # 3 outputs: boxes, scores, class_ids


@dataclass
class Detection:
    """Single detection result."""

    bbox: tuple[int, int, int, int]  # x, y, w, h
    class_id: int
    label: str
    confidence: float


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image with letterboxing to maintain aspect ratio.

    Args:
        image: Input BGR image.
        target_size: (height, width) of the model input.
        pad_value: Pixel value for padding border.

    Returns:
        Tuple of (padded_image, scale_ratio, (pad_w, pad_h)).
    """
    target_h, target_w = target_size
    h, w = image.shape[:2]

    ratio = min(target_h / h, target_w / w)
    new_w = int(round(w * ratio))
    new_h = int(round(h * ratio))

    pad_w = (target_w - new_w) / 2
    pad_h = (target_h - new_h) / 2

    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value),
    )
    return padded, ratio, (pad_w, pad_h)


def quantize_input(
    image: np.ndarray,
    dtype: np.dtype,
    scale: float,
    zero_point: int,
) -> np.ndarray:
    """Quantize preprocessed image for TFLite input tensor.

    Applies TFLite quantization formula:
        quantized = float_value / scale + zero_point

    Args:
        image: RGB uint8 image [H, W, 3].
        dtype: Target dtype from input_details (float32, int8, uint8).
        scale: Quantization scale from input_details.
        zero_point: Quantization zero point from input_details.

    Returns:
        Quantized input tensor [1, H, W, 3].
    """
    if dtype == np.float32:
        blob = image.astype(np.float32) / 255.0
    elif dtype == np.int8:
        normalized = image.astype(np.float32) / 255.0
        blob = np.clip(normalized / scale + zero_point, -128, 127).astype(np.int8)
    elif dtype == np.uint8:
        if scale > 0 and abs(scale - 1.0 / 255.0) > 1e-6:
            normalized = image.astype(np.float32) / 255.0
            blob = np.clip(normalized / scale + zero_point, 0, 255).astype(np.uint8)
        else:
            blob = image  # Standard scale ≈ 1/255, zp=0: pass-through
    else:
        blob = image.astype(dtype)

    return np.expand_dims(blob, axis=0)


def dequantize_output(
    raw: np.ndarray,
    scale: float,
    zero_point: int,
) -> np.ndarray:
    """Dequantize TFLite output tensor.

    Applies: float_value = (quantized - zero_point) * scale

    Args:
        raw: Raw quantized output tensor.
        scale: Quantization scale from output_details.
        zero_point: Quantization zero point from output_details.

    Returns:
        Dequantized float32 tensor.
    """
    if scale > 0:
        return (raw.astype(np.float32) - zero_point) * scale
    return raw.astype(np.float32)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    conf_thres: float = 0.5,
    iou_thres: float = 0.5,
) -> list[int]:
    """Apply non-maximum suppression.

    Args:
        boxes: Array of shape [N, 4] in (x, y, w, h) format.
        scores: Array of shape [N] with confidence scores.
        conf_thres: Minimum confidence threshold.
        iou_thres: IoU threshold for suppression.

    Returns:
        List of kept indices.
    """
    if len(boxes) == 0:
        return []

    boxes_list = boxes.tolist()
    scores_list = scores.tolist()

    indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, conf_thres, iou_thres)
    if indices is None or len(indices) == 0:
        return []
    return indices.flatten().tolist()


def detect_model_format(output_details: list[dict]) -> ModelFormat:
    """Auto-detect YOLOv8 output format from TFLite output details.

    Args:
        output_details: List of output tensor details from interpreter.

    Returns:
        Detected ModelFormat.
    """
    if len(output_details) == 1:
        return ModelFormat.MONOBLOCK
    elif len(output_details) >= 3:
        return ModelFormat.TRIPLEBLOCK
    raise ValueError(f"Unsupported output count: {len(output_details)}")


def decode_yolov8_monoblock(
    output: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    conf_thres: float = 0.5,
    iou_thres: float = 0.5,
    labels: Sequence[str] | None = None,
) -> list[Detection]:
    """Decode YOLOv8 monoblock (single-output) detection tensor.

    Expected tensor shape: [1, 84, N] where 84 = 4 bbox + 80 classes.

    Args:
        output: Dequantized output tensor [1, 84, N].
        ratio: Scale ratio from letterboxing.
        pad: (pad_w, pad_h) from letterboxing.
        conf_thres: Confidence threshold.
        iou_thres: IoU threshold for NMS.
        labels: Optional class label names.

    Returns:
        List of Detection objects.
    """
    pad_w, pad_h = pad

    # Transpose: [1, 84, N] -> [N, 84]
    preds = output[0].T

    coords = preds[:, :4]   # cx, cy, w, h
    scores = preds[:, 4:]   # class scores

    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]

    mask = confidences > conf_thres
    coords = coords[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    if len(coords) == 0:
        return []

    # Convert center-format to corner-format and undo letterbox
    cx, cy, w, h = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    x = (cx - w / 2 - pad_w) / ratio
    y = (cy - h / 2 - pad_h) / ratio
    bw = w / ratio
    bh = h / ratio

    boxes = np.stack([x, y, bw, bh], axis=1)

    kept = nms(boxes, confidences, conf_thres, iou_thres)
    detections = []
    for i in kept:
        cid = int(class_ids[i])
        label = labels[cid] if labels and cid < len(labels) else f"class_{cid}"
        detections.append(Detection(
            bbox=tuple(boxes[i].astype(int).tolist()),
            class_id=cid,
            label=label,
            confidence=float(confidences[i]),
        ))
    return detections


def decode_yolov8_tripleblock(
    outputs: list[np.ndarray],
    ratio: float,
    pad: tuple[float, float],
    conf_thres: float = 0.5,
    iou_thres: float = 0.5,
    labels: Sequence[str] | None = None,
) -> list[Detection]:
    """Decode YOLOv8 tripleblock (3-output) detection tensors.

    Expected tensors:
        outputs[0]: boxes  [1, N, 4] in (x1, y1, x2, y2) pixel coordinates
        outputs[1]: scores [1, N]    confidence scores
        outputs[2]: ids    [1, N]    class indices

    Args:
        outputs: List of 3 dequantized output tensors.
        ratio: Scale ratio from letterboxing.
        pad: (pad_w, pad_h) from letterboxing.
        conf_thres: Confidence threshold.
        iou_thres: IoU threshold for NMS.
        labels: Optional class label names.

    Returns:
        List of Detection objects.
    """
    pad_w, pad_h = pad

    raw_boxes = outputs[0][0]   # [N, 4] xyxy
    raw_scores = outputs[1][0]  # [N]
    raw_ids = outputs[2][0]     # [N]

    mask = raw_scores > conf_thres
    filt_boxes = raw_boxes[mask]
    filt_scores = raw_scores[mask]
    filt_ids = raw_ids[mask]

    if len(filt_boxes) == 0:
        return []

    # Convert xyxy to xywh and undo letterbox
    x1 = (filt_boxes[:, 0] - pad_h) / ratio
    y1 = (filt_boxes[:, 1] - pad_w) / ratio
    x2 = (filt_boxes[:, 2] - pad_h) / ratio
    y2 = (filt_boxes[:, 3] - pad_w) / ratio

    bw = x2 - x1
    bh = y2 - y1

    boxes = np.stack([x1, y1, bw, bh], axis=1)

    kept = nms(boxes, filt_scores, conf_thres, iou_thres)
    detections = []
    for i in kept:
        cid = int(filt_ids[i])
        label = labels[cid] if labels and cid < len(labels) else f"class_{cid}"
        detections.append(Detection(
            bbox=tuple(boxes[i].astype(int).tolist()),
            class_id=cid,
            label=label,
            confidence=float(filt_scores[i]),
        ))
    return detections


def decode_detections(
    outputs: list[np.ndarray],
    model_format: ModelFormat,
    ratio: float,
    pad: tuple[float, float],
    conf_thres: float = 0.5,
    iou_thres: float = 0.5,
    labels: Sequence[str] | None = None,
) -> list[Detection]:
    """Unified decode dispatcher.

    Args:
        outputs: List of dequantized output tensors.
        model_format: Detected model format.
        ratio: Scale ratio from letterboxing.
        pad: (pad_w, pad_h) from letterboxing.
        conf_thres: Confidence threshold.
        iou_thres: IoU threshold for NMS.
        labels: Optional class label names.

    Returns:
        List of Detection objects.
    """
    if model_format == ModelFormat.MONOBLOCK:
        return decode_yolov8_monoblock(
            outputs[0], ratio, pad, conf_thres, iou_thres, labels,
        )
    elif model_format == ModelFormat.TRIPLEBLOCK:
        return decode_yolov8_tripleblock(
            outputs, ratio, pad, conf_thres, iou_thres, labels,
        )
    raise ValueError(f"Unsupported format: {model_format}")


def draw_detections(
    image: np.ndarray,
    detections: list[Detection],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw detection boxes and labels on image.

    Args:
        image: BGR image to draw on (will be modified in-place).
        detections: List of Detection objects.
        color: BGR color for bounding boxes.
        thickness: Line thickness.

    Returns:
        Image with drawn detections.
    """
    for det in detections:
        x, y, w, h = det.bbox
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
        text = f"{det.label} {det.confidence:.2f}"
        cv2.putText(
            image, text, (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )
    return image
