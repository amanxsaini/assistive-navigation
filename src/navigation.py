"""Convert top threat into navigation action and phrase key."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import DISTANCE_CRITICAL_M, DISTANCE_HIGH_M, DISTANCE_MEDIUM_M
from src.phrases import build_message


@dataclass
class NavigationDecision:
    action: str
    phrase_key: str
    class_name: str
    danger_level: str
    score: float
    message: str


def decide_clear(lang: str) -> NavigationDecision:
    """Speak when no COCO obstacles are in the active environment filter."""
    return NavigationDecision(
        action="clear",
        phrase_key="clear",
        class_name="",
        danger_level="low",
        score=0.0,
        message=build_message("clear", lang, ""),
    )


def decide(top: dict | None, lang: str) -> NavigationDecision | None:
    """Map top threat to stop / turn / caution using distance + zone."""
    if top is None:
        return None

    level = top["level"]
    zone = top["zone"]
    proximity = top["proximity"]
    class_name = top["class"]
    score = top["score"]
    distance_m = top.get("distance_m", 10.0)

    if level == "low" and distance_m > DISTANCE_MEDIUM_M:
        return None

    phrase_key = "caution"
    danger_level = level

    if distance_m < DISTANCE_CRITICAL_M:
        danger_level = "critical"
        if zone == "center":
            phrase_key = "stop"
        elif zone == "left":
            phrase_key = "turn_right"
        elif zone == "right":
            phrase_key = "turn_left"
    elif distance_m < DISTANCE_HIGH_M:
        danger_level = "critical" if level in ("critical", "high") else "high"
        if zone == "center":
            phrase_key = "stop"
        elif zone == "left":
            phrase_key = "turn_right"
        elif zone == "right":
            phrase_key = "turn_left"
    elif level in ("critical", "high"):
        if zone == "center" and proximity in ("near", "mid"):
            phrase_key = "stop"
        elif zone == "left":
            phrase_key = "turn_right"
        elif zone == "right":
            phrase_key = "turn_left"
        elif zone == "center":
            phrase_key = "stop" if proximity == "mid" else "caution"
    elif level == "medium":
        if zone == "left":
            phrase_key = "turn_right"
        elif zone == "right":
            phrase_key = "turn_left"
        else:
            phrase_key = "caution"

    message = build_message(phrase_key, lang, class_name)
    return NavigationDecision(
        action=phrase_key,
        phrase_key=phrase_key,
        class_name=class_name,
        danger_level=danger_level,
        score=score,
        message=message,
    )


def decision_from_event_key(
    event_key: str,
    lang: str,
    top: dict | None = None,
) -> NavigationDecision | None:
    """Rebuild speakable decision from stabilizer key (survives frame flicker)."""
    if event_key == "clear":
        return decide_clear(lang)
    parts = event_key.split(":", 2)
    if len(parts) != 3:
        return None
    phrase_key, class_name, danger_level = parts
    score = top["score"] if top else 0.0
    if top and top.get("distance_m", 99) < DISTANCE_CRITICAL_M:
        danger_level = "critical"
    return NavigationDecision(
        action=phrase_key,
        phrase_key=phrase_key,
        class_name=class_name,
        danger_level=danger_level,
        score=score,
        message=build_message(phrase_key, lang, class_name),
    )
