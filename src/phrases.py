"""Multilingual phrase templates and object name translations."""

PHRASES: dict[str, dict[str, str]] = {
    "en": {
        "stop": "Stop. {obj} ahead.",
        "turn_left": "Obstacle on the right. Move left.",
        "turn_right": "Obstacle on the left. Move right.",
        "caution": "Caution. {obj} ahead.",
        "clear": "Path clear.",
    },
    "hi": {
        "stop": "रुकें। आगे {obj} है।",
        "turn_left": "दाईं ओर बाधा है। बाएं मुड़ें।",
        "turn_right": "बाईं ओर बाधा है। दाएं मुड़ें।",
        "caution": "सावधान। आगे {obj} है।",
        "clear": "रास्ता साफ है।",
    },
    "hinglish": {
        "stop": "Stop karo. {obj} ahead hai.",
        "turn_left": "Right side obstacle hai. Left move karo.",
        "turn_right": "Left side obstacle hai. Right move karo.",
        "caution": "Caution. {obj} ahead hai.",
        "clear": "Path clear hai.",
    },
}

# COCO class -> localized object label for TTS
OBJECT_NAMES: dict[str, dict[str, str]] = {
    "person": {"en": "person", "hi": "व्यक्ति", "hinglish": "person"},
    "car": {"en": "car", "hi": "गाड़ी", "hinglish": "car"},
    "bus": {"en": "bus", "hi": "बस", "hinglish": "bus"},
    "truck": {"en": "truck", "hi": "ट्रक", "hinglish": "truck"},
    "bicycle": {"en": "bicycle", "hi": "साइकिल", "hinglish": "cycle"},
    "motorcycle": {"en": "motorcycle", "hi": "मोटरसाइकिल", "hinglish": "bike"},
    "chair": {"en": "chair", "hi": "कुर्सी", "hinglish": "chair"},
    "dining table": {"en": "table", "hi": "मेज", "hinglish": "table"},
    "couch": {"en": "couch", "hi": "सोफा", "hinglish": "sofa"},
    "bed": {"en": "bed", "hi": "बिस्तर", "hinglish": "bed"},
    "backpack": {"en": "bag", "hi": "बैग", "hinglish": "bag"},
    "handbag": {"en": "bag", "hi": "बैग", "hinglish": "bag"},
    "traffic light": {"en": "traffic light", "hi": "ट्रैफिक लाइट", "hinglish": "traffic light"},
    "fire hydrant": {"en": "hydrant", "hi": "हाइड्रेंट", "hinglish": "hydrant"},
    "stop sign": {"en": "stop sign", "hi": "स्टॉप साइन", "hinglish": "stop sign"},
    "bench": {"en": "bench", "hi": "बेंच", "hinglish": "bench"},
    "suitcase": {"en": "suitcase", "hi": "सूटकेस", "hinglish": "suitcase"},
    "toilet": {"en": "toilet", "hi": "शौचालय", "hinglish": "toilet"},
    "tv": {"en": "TV", "hi": "टीवी", "hinglish": "TV"},
    "refrigerator": {"en": "fridge", "hi": "फ्रिज", "hinglish": "fridge"},
    "microwave": {"en": "microwave", "hi": "माइक्रोवेव", "hinglish": "microwave"},
    "oven": {"en": "oven", "hi": "ओवन", "hinglish": "oven"},
    "sink": {"en": "sink", "hi": "सिंक", "hinglish": "sink"},
    "parking meter": {"en": "parking meter", "hi": "पार्किंग मीटर", "hinglish": "parking meter"},
    "obstacle": {"en": "obstacle", "hi": "बाधा", "hinglish": "obstacle"},
}

# Sample phrases for cache warmup (phrase_key, sample obj)
WARMUP_SAMPLES = [
    ("stop", "car"),
    ("turn_left", "person"),
    ("turn_right", "chair"),
    ("caution", "bicycle"),
    ("clear", ""),
]

# Pre-cache stop/caution for all known COCO objects (avoids live synth during run)
PRECACHE_PHRASES = ("stop", "caution", "turn_left", "turn_right")


def all_warmup_pairs() -> list[tuple[str, str]]:
    pairs = list(WARMUP_SAMPLES)
    seen = set(pairs)
    for obj in OBJECT_NAMES:
        for key in PRECACHE_PHRASES:
            item = (key, obj)
            if item not in seen:
                pairs.append(item)
                seen.add(item)
    return pairs


def localize_object(class_name: str, lang: str) -> str:
    names = OBJECT_NAMES.get(class_name, {})
    return names.get(lang, class_name.replace("_", " "))


def build_message(phrase_key: str, lang: str, class_name: str = "") -> str:
    template = PHRASES.get(lang, PHRASES["en"]).get(phrase_key, "")
    if not template:
        return ""
    obj = localize_object(class_name, lang) if class_name else ""
    return template.format(obj=obj)


def hud_message(phrase_key: str, lang: str, class_name: str = "") -> str:
    """ASCII/Latin text for OpenCV overlay — cv2.putText cannot render Devanagari."""
    if lang == "hi":
        return build_message(phrase_key, "hinglish", class_name) or build_message(phrase_key, "en", class_name)
    return build_message(phrase_key, lang, class_name)


def hud_from_text(message: str, lang: str, phrase_key: str = "", class_name: str = "") -> str:
    """Best-effort HUD string from a spoken message."""
    if phrase_key:
        return hud_message(phrase_key, lang, class_name)
    if lang == "hi" and any(ord(c) > 127 for c in message):
        return message.encode("ascii", "replace").decode("ascii")
    return message
