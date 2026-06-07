"""Spatial helpers, low-light enhancement, and HUD overlay."""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.config import LOW_LIGHT_THRESHOLD, MID_AREA_RATIO, NEAR_AREA_RATIO

# HUD palette (BGR)
C_BG = (18, 18, 24)
C_PANEL = (32, 32, 42)
C_ACCENT = (255, 180, 60)
C_TEXT = (240, 240, 245)
C_DIM = (140, 145, 160)
C_GREEN = (80, 220, 100)
C_BLUE = (255, 160, 60)
C_YELLOW = (60, 220, 255)
C_RED = (80, 80, 255)
C_WHITE = (255, 255, 255)

STATE_COLORS = {
    "ready": C_GREEN,
    "scanning": C_GREEN,
    "queued": C_YELLOW,
    "speaking": C_BLUE,
    "caching": C_YELLOW,
    "muted": C_DIM,
    "initializing": C_DIM,
    "idle": C_DIM,
    "error": C_RED,
}

STATE_LABELS = {
    "ready": "SCANNING",
    "scanning": "SCANNING",
    "queued": "QUEUED",
    "speaking": "SPEAKING",
    "caching": "SYNTHESIZING",
    "muted": "MUTED",
    "initializing": "STARTING",
    "idle": "STOPPED",
    "error": "ERROR",
}


def mean_brightness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def should_enhance_low_light(frame: np.ndarray, force: bool = False) -> bool:
    if force:
        return True
    return mean_brightness(frame) < LOW_LIGHT_THRESHOLD


def enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """CLAHE on L channel in LAB color space."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def get_zone(x1: int, x2: int, frame_w: int) -> str:
    """Wider left/right bands (38%) so turns trigger without extreme positioning."""
    center = (x1 + x2) // 2
    if center < int(frame_w * 0.38):
        return "left"
    if center > int(frame_w * 0.62):
        return "right"
    return "center"


def get_proximity(x1: int, y1: int, x2: int, y2: int, frame_area: int) -> str:
    box_area = max(1, (x2 - x1) * (y2 - y1))
    ratio = box_area / max(1, frame_area)
    if ratio >= NEAR_AREA_RATIO:
        return "near"
    if ratio >= MID_AREA_RATIO:
        return "mid"
    return "far"


def _draw_rounded_panel(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _draw_zone_guides(frame: np.ndarray) -> None:
    h, w, _ = frame.shape
    third = w // 3
    for x, label in ((third, "L"), (2 * third, "R")):
        cv2.line(frame, (x, 0), (x, h), (60, 60, 80), 1)
    cv2.putText(frame, "LEFT", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_DIM, 1)
    cv2.putText(frame, "CENTER", (w // 2 - 36, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_DIM, 1)
    cv2.putText(frame, "RIGHT", (w - 58, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_DIM, 1)


def _danger_color(level: str) -> tuple[int, int, int]:
    if level in ("critical", "high"):
        return C_RED
    if level == "medium":
        return C_YELLOW
    return C_GREEN


class SceneStabilizer:
    """Require consecutive frames before confirming a scene change (reduces TTS spam)."""

    def __init__(self, speak_frames: int = 6, clear_frames: int = 12) -> None:
        self.speak_frames = speak_frames
        self.clear_frames = clear_frames
        self._history: list[str | None] = []
        self.confirmed: str | None = None

    def _tail_uniform(self, n: int) -> str | None:
        if len(self._history) < n:
            return None
        tail = self._history[-n:]
        if all(v == tail[0] for v in tail):
            return tail[0]
        return None

    def update(self, raw_event: str | None) -> str | None:
        self._history.append(raw_event)
        if len(self._history) > 30:
            self._history.pop(0)

        if raw_event is None or raw_event == "clear":
            stable = self._tail_uniform(self.clear_frames)
        else:
            stable = self._tail_uniform(self.speak_frames)

        if stable is not None:
            self.confirmed = stable
        return self.confirmed


class FpsCounter:
    def __init__(self) -> None:
        self._last = time.time()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.time()
        dt = now - self._last
        self._last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
        return self.fps


def draw_overlay(
    frame: np.ndarray,
    detections: list[dict],
    message: str,
    env: str,
    lang: str,
    low_light: bool,
    pipeline_status,
    fps: float = 0.0,
    top_threat: dict | None = None,
) -> np.ndarray:
    out = frame.copy()
    h, w, _ = out.shape
    _draw_zone_guides(out)

    # Detection boxes
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = _danger_color(det.get("level", "low"))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        dist = det.get("distance_m")
        dist_s = f"{dist:.1f}m" if dist is not None else det.get("proximity", "?")
        tag = f"{det['class']}  {dist_s}  {det['level']}  {det['zone']}"
        cv2.rectangle(out, (x1, max(0, y1 - 22)), (x1 + min(len(tag) * 9, w - x1), y1), color, -1)
        cv2.putText(out, tag, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WHITE, 1)

    # --- Top HUD bar ---
    bar_h = 118
    _draw_rounded_panel(out, 0, 0, w, bar_h, C_BG, alpha=0.78)

    state = getattr(pipeline_status, "state", "ready")
    state_color = STATE_COLORS.get(state, C_GREEN)
    state_label = STATE_LABELS.get(state, state.upper())

    # Pulsing status dot when speaking
    pulse = 1.0 if state != "speaking" else (0.6 + 0.4 * abs(np.sin(time.time() * 6)))
    dot_r = int(9 * pulse)
    cv2.circle(out, (28, 28), dot_r, state_color, -1)
    cv2.circle(out, (28, 28), dot_r + 3, state_color, 1)

    cv2.putText(out, state_label, (48, 34), cv2.FONT_HERSHEY_DUPLEX, 0.75, state_color, 1)
    cv2.putText(out, f"Assistive Navigation  |  TTS: {lang.upper()}", (48, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)

    # Main guidance message (must be ASCII — OpenCV cannot draw Hindi script)
    msg_color = C_RED if top_threat and top_threat.get("level") in ("critical", "high") else C_ACCENT
    cv2.putText(out, message[:60], (16, 92), cv2.FONT_HERSHEY_DUPLEX, 0.62, msg_color, 1)
    if lang == "hi":
        cv2.putText(out, "(Hindi audio — Roman preview on screen)", (16, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_DIM, 1)

    # --- Right metrics panel ---
    panel_w = 210
    panel_x = w - panel_w - 10
    panel_h = 168
    _draw_rounded_panel(out, panel_x, bar_h + 8, panel_w, panel_h, C_PANEL, alpha=0.82)

    lat = getattr(pipeline_status, "last_latency_ms", None)
    queue_sz = getattr(pipeline_status, "queue_size", 0)
    engine = getattr(pipeline_status, "engine", lang)
    spoken = getattr(pipeline_status, "total_spoken", 0)
    note = getattr(pipeline_status, "note", "")[:28]

    metrics = [
        ("FPS", f"{fps:.0f}"),
        ("DETECTIONS", str(len(detections))),
        ("ENV / LANG", f"{env} / {lang}"),
        ("ENGINE", engine),
        ("TTS LATENCY", f"{lat:.0f} ms" if lat else "--"),
        ("QUEUE", str(queue_sz)),
        ("SPOKEN", str(spoken)),
        ("LOW-LIGHT", "ON" if low_light else "off"),
    ]
    if top_threat:
        dist = top_threat.get("distance_m")
        dist_txt = f" @ {dist:.1f}m" if dist is not None else ""
        src = top_threat.get("source", "")
        src_txt = " [BLOCK]" if src == "occlusion" else ""
        metrics.insert(2, ("THREAT", f"{top_threat['class']} {top_threat['level']}{dist_txt}{src_txt}"))
        metrics.insert(3, ("DISTANCE", f"{dist:.2f} m" if dist is not None else "--"))

    y0 = bar_h + 28
    for i, (label, value) in enumerate(metrics):
        y = y0 + i * 16
        cv2.putText(out, label, (panel_x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_DIM, 1)
        cv2.putText(out, value, (panel_x + 110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEXT, 1)

    # Backend note strip
    if note:
        _draw_rounded_panel(out, 10, bar_h + 8, panel_x - 20, 28, C_PANEL, alpha=0.65)
        cv2.putText(out, note, (18, bar_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)

    # Hotkey hint
    cv2.putText(
        out,
        "i/o env  |  1/2/3 lang  |  m mute  |  q quit",
        (10, h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        C_DIM,
        1,
    )

    return out
