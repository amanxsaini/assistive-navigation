"""Risk-aware danger scoring from detections with monocular distance."""

from __future__ import annotations

import numpy as np

from src.config import (
    LEVEL_CRITICAL,
    LEVEL_HIGH,
    LEVEL_MEDIUM,
    PROXIMITY_FACTORS,
    ZONE_FACTORS,
    classes_for_env,
    danger_for_env,
)
from src.distance import (
    detect_lens_occlusion,
    distance_risk_factor,
    distance_to_proximity,
    estimate_distance_m,
    level_from_distance,
)
from src.utils import get_proximity, get_zone


def score_to_level(score: float) -> str:
    if score >= LEVEL_CRITICAL:
        return "critical"
    if score >= LEVEL_HIGH:
        return "high"
    if score >= LEVEL_MEDIUM:
        return "medium"
    return "low"


def rank_detections(
    boxes,
    names: dict,
    frame_w: int,
    frame_h: int,
    env: str,
    frame: np.ndarray | None = None,
) -> list[dict]:
    """Score and sort YOLO boxes; merge lens-occlusion threats when camera is blocked."""
    allowed = classes_for_env(env)
    weights = danger_for_env(env)
    frame_area = frame_w * frame_h
    results: list[dict] = []

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0])
            class_name = names[cls_id]
            if class_name not in allowed:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox_w = max(1, x2 - x1)
            zone = get_zone(x1, x2, frame_w)
            distance_m = estimate_distance_m(class_name, bbox_w, frame_w)
            proximity = distance_to_proximity(distance_m)
            area_proximity = get_proximity(x1, y1, x2, y2, frame_area)
            if area_proximity == "near" and proximity == "far":
                proximity = "mid"

            dist_factor = distance_risk_factor(distance_m)
            base = weights.get(class_name, 0.3)
            score = base * PROXIMITY_FACTORS[proximity] * ZONE_FACTORS[zone] * dist_factor * conf
            level = score_to_level(score)
            level = level_from_distance(distance_m, level)

            results.append(
                {
                    "class": class_name,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                    "zone": zone,
                    "proximity": proximity,
                    "distance_m": round(distance_m, 2),
                    "distance_factor": round(dist_factor, 2),
                    "score": round(score, 3),
                    "level": level,
                    "source": "yolo",
                }
            )

    if frame is not None:
        occlusion = detect_lens_occlusion(frame)
        if occlusion is not None:
            results.append(occlusion)

    results.sort(key=lambda d: (d.get("distance_m", 99.0), -d["score"]))
    return results
