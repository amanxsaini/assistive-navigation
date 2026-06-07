"""Project configuration: COCO class subsets, danger weights, TTS settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache" / "tts"
MODEL_PATH = ROOT / "yolov8n.pt"

# Detection
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45
CAMERA_ID = 0

# Low-light: auto-enable CLAHE when mean brightness below this (0-255)
LOW_LIGHT_THRESHOLD = 70

# Speech
SPEECH_COOLDOWN_SEC = 4.0
CLEAR_SPEECH_COOLDOWN_SEC = 12.0
MIN_ENQUEUE_GAP_SEC = 3.0
DEMO_SUPPRESS_AUTO_SEC = 6.0

# Detection stability — avoid YOLO flicker spamming TTS
STABLE_FRAMES_TO_SPEAK = 4
STABLE_FRAMES_TO_CLEAR = 10
DEFAULT_LANG = "en"
SUPPORTED_LANGS = ("en", "hi", "hinglish")

# Hinglish: pyttsx3 first for low latency; Coqui optional for richer voice
HINGLISH_PREFER_PYTTSX3 = True

# Latency targets (ms) for logging warnings
LATENCY_TARGET_MS = {"en": 200, "hi": 800, "hinglish": 1500}

# MS COCO class subsets (Ultralytics spelling)
COCO_INDOOR = {
    "chair",
    "couch",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "backpack",
    "handbag",
    "suitcase",
    "refrigerator",
    "microwave",
    "oven",
    "sink",
}

COCO_OUTDOOR = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
}

INDOOR_DANGER = {
    "chair": 0.5,
    "dining table": 0.5,
    "couch": 0.4,
    "bed": 0.4,
    "backpack": 0.4,
    "handbag": 0.4,
    "suitcase": 0.4,
    "toilet": 0.6,
    "tv": 0.3,
    "refrigerator": 0.5,
    "microwave": 0.4,
    "oven": 0.5,
    "sink": 0.5,
}

OUTDOOR_DANGER = {
    "car": 1.0,
    "bus": 1.0,
    "truck": 1.0,
    "person": 0.9,
    "bicycle": 0.8,
    "motorcycle": 0.8,
    "traffic light": 0.6,
    "fire hydrant": 0.5,
    "stop sign": 0.6,
    "parking meter": 0.4,
    "bench": 0.3,
}

PROXIMITY_FACTORS = {"near": 1.5, "mid": 1.0, "far": 0.5}
ZONE_FACTORS = {"center": 1.3, "left": 1.0, "right": 1.0}

# Proximity buckets by bbox area / frame area (fallback when distance unavailable)
NEAR_AREA_RATIO = 0.10
MID_AREA_RATIO = 0.03

# Monocular distance (pinhole model) — tune FOCAL_LENGTH_PX for your webcam
FOCAL_LENGTH_PX = 520
REAL_WIDTH_M: dict[str, float] = {
    "default": 0.5,
    "person": 0.45,
    "bicycle": 0.6,
    "car": 1.8,
    "motorcycle": 0.8,
    "bus": 2.5,
    "truck": 2.5,
    "chair": 0.5,
    "couch": 1.6,
    "bed": 1.4,
    "dining table": 1.0,
    "backpack": 0.35,
    "handbag": 0.3,
    "suitcase": 0.4,
    "obstacle": 0.35,
}

# Distance thresholds (metres) for risk + navigation
DISTANCE_CRITICAL_M = 0.6
DISTANCE_HIGH_M = 1.2
DISTANCE_MEDIUM_M = 2.5

# Lens blocked by hand / object (no COCO label)
LENS_BLOCK_SKIN_RATIO = 0.28
LENS_BLOCK_LAPLACIAN_MAX = 90.0

# Danger level thresholds on final score
LEVEL_CRITICAL = 0.7
LEVEL_HIGH = 0.5
LEVEL_MEDIUM = 0.35

# Priority for speech queue (lower number = higher priority)
PRIORITY_CRITICAL = 0
PRIORITY_HIGH = 1
PRIORITY_MEDIUM = 2
PRIORITY_LOW = 3


def classes_for_env(env: str) -> set[str]:
    if env == "indoor":
        return COCO_INDOOR
    return COCO_OUTDOOR


def danger_for_env(env: str) -> dict[str, float]:
    if env == "indoor":
        return INDOOR_DANGER
    return OUTDOOR_DANGER
