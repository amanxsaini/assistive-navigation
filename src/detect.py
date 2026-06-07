"""Real-time assistive navigation: YOLOv8 COCO + danger scoring + multilingual TTS."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

from src.config import (
    CAMERA_ID,
    CLEAR_SPEECH_COOLDOWN_SEC,
    CONF_THRESHOLD,
    DEFAULT_LANG,
    DEMO_SUPPRESS_AUTO_SEC,
    IOU_THRESHOLD,
    MODEL_PATH,
    STABLE_FRAMES_TO_CLEAR,
    STABLE_FRAMES_TO_SPEAK,
)
from src.danger_score import rank_detections
from src.navigation import decide, decide_clear, decision_from_event_key
from src.phrases import build_message, hud_message
from src.tts import VoicePipeline
from src.utils import FpsCounter, SceneStabilizer, draw_overlay, enhance_low_light, should_enhance_low_light


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Voice Navigation Assistant")
    parser.add_argument("--env", choices=["indoor", "outdoor"], default="outdoor")
    parser.add_argument("--lang", choices=["en", "hi", "hinglish"], default=DEFAULT_LANG)
    parser.add_argument("--camera", type=int, default=CAMERA_ID)
    parser.add_argument("--video", type=str, default="", help="Video file instead of webcam (demo)")
    parser.add_argument("--show", action="store_true", help="Show OpenCV window (required for hotkeys)")
    parser.add_argument("--lowlight", action="store_true", help="Force CLAHE low-light mode")
    parser.add_argument("--no-precache", action="store_true", help="Skip TTS phrase precache")
    return parser.parse_args()


def open_capture(camera_id: int, video_path: str) -> cv2.VideoCapture:
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            return cap
        raise RuntimeError(f"Cannot open video: {video_path}")

    if sys.platform == "darwin":
        cap = cv2.VideoCapture(camera_id, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap

    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap

    return cv2.VideoCapture(camera_id)


def camera_error_help() -> None:
    print("Camera/video source not working.")
    if sys.platform == "darwin":
        print(
            "macOS: grant camera access in\n"
            "  System Settings → Privacy & Security → Camera\n"
            "  Enable Terminal (or your IDE), then restart the app."
        )
    print("Tip: use --video path/to/file.mp4 if no webcam is available.")


def event_key_from_decision(decision) -> str | None:
    if decision.phrase_key == "clear":
        return "clear"
    return f"{decision.phrase_key}:{decision.class_name}:{decision.danger_level}"


def announcement_for_scene(top, lang: str):
    """Build the phrase to speak for the current scene in the given language."""
    if top is None:
        return decide_clear(lang)
    return decide(top, lang) or decide_clear(lang)


def apply_lang_change(
    voice: VoicePipeline,
    lang: str,
    top,
    last_spoken: tuple[str, str] | None,
) -> tuple[str, str] | None:
    """Switch TTS language and immediately speak in the new language."""
    voice.set_language(lang)
    decision = announcement_for_scene(top, lang)
    voice.announce(decision.message, danger_level=decision.danger_level, lang=lang)
    key = event_key_from_decision(decision)
    return (key, lang) if key else last_spoken


def main() -> None:
    args = parse_args()
    env = args.env
    lang = args.lang
    force_lowlight = args.lowlight

    if not args.show and sys.platform != "win32":
        print("[detect] Use --show for hotkeys on macOS/Linux.")

    print("[detect] Loading YOLOv8n (MS COCO pretrained — no local dataset)...")
    model = YOLO(str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt")

    print("[detect] Starting voice pipeline (primary focus: low-latency TTS)...")
    voice = VoicePipeline(lang=lang, precache=not args.no_precache)

    try:
        cap = open_capture(args.camera, args.video)
    except RuntimeError as exc:
        print(exc)
        voice.shutdown()
        sys.exit(1)

    if not cap.isOpened():
        camera_error_help()
        voice.shutdown()
        sys.exit(1)

    stabilizer = SceneStabilizer(STABLE_FRAMES_TO_SPEAK, STABLE_FRAMES_TO_CLEAR)
    fps_counter = FpsCounter()
    last_spoken_key: tuple[str, str] | None = None
    last_clear_time = 0.0
    suppress_auto_until = 0.0
    message = hud_message("clear", lang, "")

    print("[detect] Running. Keys: i/o env | 1/2/3 lang | m mute | q quit")
    print("[detect] Demo TTS (click video window first): t/g/y/p/s = turn L/R, caution, clear, stop")
    print("[detect] Distance-aware: hand on lens -> obstacle critical stop (not path clear)")
    print("[detect] This app SPEAKS guidance (TTS). It does not listen to your microphone.")
    if args.show:
        print("[detect] ESC also quits when --show is on.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if args.video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            fps = fps_counter.tick()

            low_light_active = should_enhance_low_light(frame, force_lowlight)
            if low_light_active:
                frame = enhance_low_light(frame)

            h, w, _ = frame.shape
            results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)
            boxes = results[0].boxes
            names = results[0].names

            ranked = rank_detections(boxes, names, w, h, env, frame=frame)
            top = ranked[0] if ranked else None

            if top is None:
                raw_decision = decide_clear(lang)
            else:
                raw_decision = decide(top, lang)

            if raw_decision:
                message = hud_message(raw_decision.phrase_key, lang, raw_decision.class_name)
                raw_key = event_key_from_decision(raw_decision)
            else:
                message = hud_message("clear", lang, "")
                raw_key = "clear"

            confirmed_key = stabilizer.update(raw_key)

            now = time.time()
            speak_now = False
            speak_key = (confirmed_key, lang) if confirmed_key else None
            if speak_key and speak_key != last_spoken_key:
                if confirmed_key == "clear":
                    if (now - last_clear_time) >= CLEAR_SPEECH_COOLDOWN_SEC:
                        speak_now = True
                else:
                    speak_now = True

            if speak_now and confirmed_key and now >= suppress_auto_until:
                to_speak = decision_from_event_key(confirmed_key, lang, top)
                if to_speak:
                    last_phrase = last_spoken_key[0].split(":")[0] if last_spoken_key else ""
                    new_phrase = confirmed_key.split(":")[0] if confirmed_key != "clear" else "clear"
                    phrase_changed = new_phrase != last_phrase
                    voice.enqueue(
                        to_speak.message,
                        danger_level=to_speak.danger_level,
                        lang=lang,
                        force=to_speak.danger_level == "critical" or phrase_changed,
                    )
                    last_spoken_key = (confirmed_key, lang)
                    if confirmed_key == "clear":
                        last_clear_time = now

            pipe_status = voice.get_status()
            if pipe_status.state == "ready":
                pipe_status.state = "scanning"

            key = -1
            if args.show:
                display = draw_overlay(
                    frame,
                    ranked[:5],
                    message,
                    env,
                    lang,
                    low_light_active,
                    pipe_status,
                    fps=fps,
                    top_threat=top,
                )
                cv2.imshow("Voice Navigation Assistant", display)
                key = cv2.waitKey(30) & 0xFF
            else:
                if sys.platform == "win32":
                    try:
                        import msvcrt

                        if msvcrt.kbhit():
                            ch = msvcrt.getch()
                            key = ord(ch) if len(ch) == 1 else -1
                    except ImportError:
                        pass
                time.sleep(0.01)

            if key == ord("q") or key == 27:
                break
            if key == ord("i"):
                env = "indoor"
                stabilizer = SceneStabilizer(STABLE_FRAMES_TO_SPEAK, STABLE_FRAMES_TO_CLEAR)
                last_spoken_key = None
                print("[detect] Environment -> indoor")
            if key == ord("o"):
                env = "outdoor"
                stabilizer = SceneStabilizer(STABLE_FRAMES_TO_SPEAK, STABLE_FRAMES_TO_CLEAR)
                last_spoken_key = None
                print("[detect] Environment -> outdoor")
            if key == ord("1"):
                lang = "en"
                last_spoken_key = apply_lang_change(voice, lang, top, last_spoken_key)
                suppress_auto_until = time.time() + 2.0
            if key == ord("2"):
                lang = "hi"
                last_spoken_key = apply_lang_change(voice, lang, top, last_spoken_key)
                suppress_auto_until = time.time() + 2.0
            if key == ord("3"):
                lang = "hinglish"
                last_spoken_key = apply_lang_change(voice, lang, top, last_spoken_key)
                suppress_auto_until = time.time() + 2.0
            if key == ord("m"):
                voice.set_muted(not voice.muted)
                print(f"[detect] Mute -> {voice.muted}")
            demo_keys = {
                ord("t"): ("turn_left", ""),
                ord("g"): ("turn_right", ""),
                ord("y"): ("caution", "person"),
                ord("p"): ("clear", ""),
                ord("s"): ("stop", "person"),
            }
            if key in demo_keys:
                phrase_key, obj = demo_keys[key]
                level = "low" if phrase_key == "clear" else "medium"
                voice.speak_phrase(phrase_key, lang=lang, class_name=obj, danger_level=level)
                suppress_auto_until = time.time() + DEMO_SUPPRESS_AUTO_SEC
                if phrase_key == "clear":
                    last_spoken_key = ("clear", lang)
                else:
                    last_spoken_key = (f"{phrase_key}:{obj or 'demo'}:{level}", lang)
                print(f"[detect] Demo: {phrase_key} ({lang}) — click video window if no audio")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        voice.shutdown()
        print("[detect] Latency summary:", voice.metrics.summary())


if __name__ == "__main__":
    main()
