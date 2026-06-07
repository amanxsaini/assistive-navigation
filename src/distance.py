"""Monocular distance estimation and close-range occlusion detection."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import (
    DISTANCE_CRITICAL_M,
    DISTANCE_HIGH_M,
    DISTANCE_MEDIUM_M,
    FOCAL_LENGTH_PX,
    LENS_BLOCK_LAPLACIAN_MAX,
    LENS_BLOCK_SKIN_RATIO,
    REAL_WIDTH_M,
)


def focal_length_for_frame(frame_w: int, reference_w: int = 640) -> float:
    return FOCAL_LENGTH_PX * (frame_w / reference_w)


def estimate_distance_m(class_name: str, bbox_width_px: int, frame_w: int) -> float:
    """
    Pinhole camera model: distance = (real_width * focal_length) / pixel_width.
    Uses typical real-world widths per COCO class.
    """
    real_w = REAL_WIDTH_M.get(class_name, REAL_WIDTH_M["default"])
    focal = focal_length_for_frame(frame_w)
    width_px = max(bbox_width_px, 8)
    return (real_w * focal) / width_px


def distance_risk_factor(distance_m: float) -> float:
    """Closer objects multiply danger score more aggressively."""
    if distance_m < DISTANCE_CRITICAL_M:
        return 2.2
    if distance_m < DISTANCE_HIGH_M:
        return 1.7
    if distance_m < DISTANCE_MEDIUM_M:
        return 1.25
    if distance_m < 6.0:
        return 1.0
    return 0.55


def distance_to_proximity(distance_m: float) -> str:
    if distance_m < DISTANCE_HIGH_M:
        return "near"
    if distance_m < DISTANCE_MEDIUM_M:
        return "mid"
    return "far"


def level_from_distance(distance_m: float, base_level: str) -> str:
    """Boost threat level when object is physically very close."""
    order = ["low", "medium", "high", "critical"]
    idx = order.index(base_level) if base_level in order else 0
    if distance_m < DISTANCE_CRITICAL_M:
        idx = max(idx, order.index("critical"))
    elif distance_m < DISTANCE_HIGH_M:
        idx = max(idx, order.index("high"))
    elif distance_m < DISTANCE_MEDIUM_M:
        idx = max(idx, order.index("medium"))
    return order[idx]


def detect_lens_occlusion(frame: np.ndarray) -> dict | None:
    """
    Detect hand/object blocking the webcam (not in COCO or too close for YOLO).
    Uses skin-tone coverage + low edge detail (blur from close surface).
    """
    h, w = frame.shape[:2]
    frame_area = h * w

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, np.array([0, 25, 50]), np.array([22, 255, 255]))
    skin_ratio = float(np.count_nonzero(skin)) / max(frame_area, 1)

    # Large close contour (palm, paper, object pressed on lens)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_contour_ratio = 0.0
    if contours:
        max_area = max(cv2.contourArea(c) for c in contours)
        max_contour_ratio = max_area / frame_area

    blocked = False
    distance_m = 0.35

    if skin_ratio >= LENS_BLOCK_SKIN_RATIO and lap_var <= LENS_BLOCK_LAPLACIAN_MAX:
        blocked = True
        distance_m = 0.2 + (1.0 - skin_ratio) * 0.3
    elif max_contour_ratio >= 0.55 and lap_var <= LENS_BLOCK_LAPLACIAN_MAX * 1.2:
        blocked = True
        distance_m = 0.25
    elif brightness < 35 and lap_var < 40:
        blocked = True
        distance_m = 0.15

    if not blocked:
        return None

    x1, y1 = int(w * 0.05), int(h * 0.05)
    x2, y2 = int(w * 0.95), int(h * 0.95)
    bbox_w = x2 - x1

    return {
        "class": "obstacle",
        "confidence": min(0.95, 0.5 + skin_ratio + max_contour_ratio * 0.3),
        "bbox": (x1, y1, x2, y2),
        "zone": "center",
        "proximity": "near",
        "distance_m": distance_m,
        "distance_factor": distance_risk_factor(distance_m),
        "score": 0.95,
        "level": "critical",
        "source": "occlusion",
    }
