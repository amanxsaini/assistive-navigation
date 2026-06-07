"""Multilingual TTS pipeline: routing, cache, async queue, latency metrics."""

from __future__ import annotations

import hashlib
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pyttsx3

from src.config import (
    CACHE_DIR,
    DEFAULT_LANG,
    HINGLISH_PREFER_PYTTSX3,
    LATENCY_TARGET_MS,
    MIN_ENQUEUE_GAP_SEC,
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    SPEECH_COOLDOWN_SEC,
    SUPPORTED_LANGS,
)
from src.phrases import all_warmup_pairs, build_message

try:
    import sounddevice as sd
    import soundfile as sf

    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

try:
    from gtts import gTTS

    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

_COQUI_MODEL = None
_HAS_COQUI = False
try:
    from TTS.api import TTS as CoquiTTS

    _HAS_COQUI = True
except ImportError:
    pass

ENGINE_FOR_LANG = {"en": "pyttsx3", "hi": "gTTS", "hinglish": "pyttsx3"}
USE_AFPLAY = sys.platform == "darwin"


@dataclass
class PipelineStatus:
    """Live backend state for HUD / debugging."""

    state: str = "initializing"
    queue_size: int = 0
    current_phrase: str = ""
    engine: str = ""
    last_latency_ms: float | None = None
    total_spoken: int = 0
    muted: bool = False
    note: str = "Watching camera for obstacles"


def danger_level_to_priority(level: str) -> int:
    mapping = {
        "critical": PRIORITY_CRITICAL,
        "high": PRIORITY_HIGH,
        "medium": PRIORITY_MEDIUM,
        "low": PRIORITY_LOW,
    }
    return mapping.get(level, PRIORITY_LOW)


@dataclass(order=True)
class SpeechJob:
    priority: int
    text: str = field(compare=False)
    lang: str = field(compare=False)
    danger_level: str = field(compare=False, default="low")
    enqueued_at: float = field(compare=False, default_factory=time.time)


class LatencyTracker:
    """Tracks time-to-first-audio per engine/lang."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = {}

    def record(self, key: str, latency_ms: float) -> None:
        self._samples.setdefault(key, []).append(latency_ms)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for key, vals in self._samples.items():
            if not vals:
                continue
            sorted_vals = sorted(vals)
            p50 = statistics.median(sorted_vals)
            p95_idx = max(0, int(len(sorted_vals) * 0.95) - 1)
            out[key] = {
                "count": len(vals),
                "p50_ms": round(p50, 1),
                "p95_ms": round(sorted_vals[p95_idx], 1),
                "last_ms": round(vals[-1], 1),
            }
        return out

    def last_latency_ms(self) -> float | None:
        last = None
        for vals in self._samples.values():
            if vals:
                last = vals[-1]
        return last


def _safe_filename(text: str, lang: str) -> str:
    digest = hashlib.md5(f"{lang}:{text}".encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^\w\-]", "_", text[:40])
    ext = "mp3" if lang == "hi" else "wav"
    return f"{lang}_{safe}_{digest}.{ext}"


class VoicePipeline:
    """Async multilingual speech with cache-first playback and interrupt support."""

    def __init__(self, lang: str = DEFAULT_LANG, precache: bool = True) -> None:
        self.lang = lang if lang in SUPPORTED_LANGS else DEFAULT_LANG
        self.muted = False
        self._cooldown = SPEECH_COOLDOWN_SEC
        self._last_spoken_text: str | None = None
        self._last_spoken_lang: str | None = None
        self._last_spoken_time = 0.0
        self._last_enqueue_time = 0.0
        self._last_enqueue_lang: str | None = None
        self._queue: queue.PriorityQueue[SpeechJob] = queue.PriorityQueue()
        self._stop_event = threading.Event()
        self._interrupt = threading.Event()
        self._cached_paths: set[str] = set()
        self._play_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._play_proc: subprocess.Popen | None = None
        self._status = PipelineStatus(engine=ENGINE_FOR_LANG.get(self.lang, ""))
        self._status_lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.metrics = LatencyTracker()
        self._pyttsx = pyttsx3.init()
        self._pyttsx.setProperty("rate", 165)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._coqui = self._init_coqui()
        if precache:
            self.precache_phrases()
        self._set_state("ready", "Phrases cached — scanning camera")
        self._worker.start()

    def _set_state(self, state: str, note: str = "") -> None:
        with self._status_lock:
            self._status.state = state
            self._status.muted = self.muted
            self._status.engine = ENGINE_FOR_LANG.get(self.lang, "")
            self._status.queue_size = self._queue.qsize()
            if note:
                self._status.note = note

    def get_status(self) -> PipelineStatus:
        with self._status_lock:
            self._status.queue_size = self._queue.qsize()
            self._status.muted = self.muted
            self._status.last_latency_ms = self.metrics.last_latency_ms()
            return PipelineStatus(
                state=self._status.state,
                queue_size=self._status.queue_size,
                current_phrase=self._status.current_phrase,
                engine=self._status.engine,
                last_latency_ms=self._status.last_latency_ms,
                total_spoken=self._status.total_spoken,
                muted=self._status.muted,
                note=self._status.note,
            )

    def _init_coqui(self):
        global _COQUI_MODEL
        if not _HAS_COQUI or HINGLISH_PREFER_PYTTSX3:
            return None
        try:
            if _COQUI_MODEL is None:
                _COQUI_MODEL = CoquiTTS(
                    model_name="tts_models/en/ljspeech/tacotron2-DDC",
                    progress_bar=False,
                )
            return _COQUI_MODEL
        except Exception as exc:
            print(f"[tts] Coqui init failed, Hinglish will use pyttsx3: {exc}")
            return None

    def set_language(self, lang: str) -> None:
        if lang in SUPPORTED_LANGS:
            self.lang = lang
            self._set_state(self._status.state, f"Language -> {lang}")
            print(f"[tts] Language -> {lang} (engine: {ENGINE_FOR_LANG[lang]})")

    def announce(
        self,
        text: str,
        danger_level: str = "medium",
        lang: str | None = None,
    ) -> None:
        """Speak immediately — used on language switch / demo (bypasses cooldown)."""
        use_lang = lang or self.lang
        self._flush_queue()
        self._stop_playback()
        self.enqueue(text, danger_level=danger_level, lang=use_lang, force=True)

    def speak_phrase(
        self,
        phrase_key: str,
        lang: str | None = None,
        class_name: str = "",
        danger_level: str = "medium",
    ) -> None:
        """Speak a phrase by key — reliable path for demo hotkeys."""
        use_lang = lang or self.lang
        text = build_message(phrase_key, use_lang, class_name)
        if text:
            self.announce(text, danger_level=danger_level, lang=use_lang)

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self._flush_queue()
            self._stop_playback()
            self._set_state("muted", "Audio muted")
        else:
            self._set_state("ready", "Unmuted — scanning")

    def precache_phrases(self) -> None:
        print("[tts] Pre-caching phrases (cache-first = low latency)...")
        self._set_state("caching", "Building phrase cache...")
        for lang in SUPPORTED_LANGS:
            for phrase_key, sample_obj in all_warmup_pairs():
                text = build_message(phrase_key, lang, sample_obj)
                if text:
                    path = self._ensure_cached(text, lang)
                    self._cached_paths.add(str(path))
        print(f"[tts] Cache warmup done ({len(self._cached_paths)} files).")

    def _cache_path(self, text: str, lang: str) -> Path:
        return CACHE_DIR / _safe_filename(text, lang)

    def _ensure_cached(self, text: str, lang: str) -> Path:
        path = self._cache_path(text, lang)
        if path.exists():
            return path
        with self._synth_lock:
            if path.exists():
                return path
            return self._synthesize_to_file(text, lang, path)

    def _synthesize_to_file(self, text: str, lang: str, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if lang == "en":
            self._synth_pyttsx3_file(text, path)
        elif lang == "hi":
            self._synth_gtts_file(text, path)
        else:
            self._synth_hinglish_file(text, path)
        return path

    def _synth_pyttsx3_file(self, text: str, path: Path) -> None:
        tmp = path.with_suffix(".tmp.wav")
        self._pyttsx.save_to_file(text, str(tmp))
        self._pyttsx.runAndWait()
        if tmp.exists():
            tmp.rename(path)

    def _synth_gtts_file(self, text: str, path: Path) -> None:
        if not HAS_GTTS:
            self._synth_pyttsx3_file(text, path.with_suffix(".wav"))
            return
        try:
            mp3 = path if path.suffix == ".mp3" else path.with_suffix(".mp3")
            gTTS(text=text, lang="hi").save(str(mp3))
        except Exception as exc:
            print(f"[tts] gTTS failed ({exc}), falling back to pyttsx3")
            self._synth_pyttsx3_file(text, path.with_suffix(".wav"))

    def _synth_hinglish_file(self, text: str, path: Path) -> None:
        if HINGLISH_PREFER_PYTTSX3:
            self._synth_pyttsx3_file(text, path)
            return
        if self._coqui is not None:
            try:
                self._coqui.tts_to_file(text=text, file_path=str(path))
                return
            except Exception as exc:
                print(f"[tts] Coqui failed ({exc}), falling back to pyttsx3")
        self._synth_pyttsx3_file(text, path)

    def _stop_playback(self) -> None:
        """Barge-in: stop current audio so critical alerts can speak immediately."""
        self._interrupt.set()
        proc = self._play_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._play_proc = None
        if HAS_SOUNDDEVICE and not USE_AFPLAY:
            try:
                sd.stop()
            except Exception:
                pass

    def _wait_proc(self, proc: subprocess.Popen) -> None:
        try:
            while proc.poll() is None:
                if self._interrupt.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return
                time.sleep(0.04)
        finally:
            if self._play_proc is proc:
                self._play_proc = None

    def _speak_macos_say(self, text: str, rate: int = 178) -> None:
        """Native macOS TTS — reliable for English and Romanized Hinglish."""
        self._interrupt.clear()
        proc = subprocess.Popen(
            ["say", "-r", str(rate), text],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._play_proc = proc
        self._wait_proc(proc)

    def _play_afplay(self, path: Path) -> None:
        if not path.exists() or path.stat().st_size < 256:
            return
        self._interrupt.clear()
        proc = subprocess.Popen(
            ["afplay", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._play_proc = proc
        self._wait_proc(proc)

    def _speak_job(self, job: SpeechJob) -> None:
        """Play speech for a queued job — macOS say for en/hinglish, afplay for Hindi."""
        with self._play_lock:
            if USE_AFPLAY and job.lang in ("en", "hinglish"):
                self._speak_macos_say(job.text)
                return
            if job.lang == "hi":
                cache_path = self._ensure_cached(job.text, job.lang)
                play_path = cache_path if cache_path.suffix == ".mp3" else cache_path.with_suffix(".mp3")
                if not play_path.exists():
                    play_path = cache_path
                if play_path.exists() and play_path.stat().st_size > 256:
                    self._play_afplay(play_path)
                else:
                    print(f"[tts] Hindi cache miss, retrying gTTS...")
                    self._ensure_cached(job.text, job.lang)
                    if play_path.exists():
                        self._play_afplay(play_path)
                return
            cache_path = self._cache_path(job.text, job.lang)
            if cache_path.exists() and cache_path.stat().st_size > 256:
                self._play_afplay(cache_path)
            elif job.lang in ("en", "hinglish"):
                self._speak_macos_say(job.text)
            else:
                self._pyttsx.say(job.text)
                self._pyttsx.runAndWait()

    def _play_sounddevice(self, path: Path) -> None:
        self._interrupt.clear()
        data, samplerate = sf.read(str(path), dtype="float32")
        sd.play(data, samplerate)
        while True:
            if self._interrupt.is_set():
                sd.stop()
                return
            stream = sd.get_stream()
            if stream is None or not stream.active:
                break
            time.sleep(0.02)
        sd.wait()

    def _play_file(self, path: Path) -> None:
        if not path.exists():
            return
        with self._play_lock:
            if USE_AFPLAY:
                self._play_afplay(path)
                return
            if path.suffix == ".mp3":
                try:
                    from playsound import playsound

                    if not self._interrupt.is_set():
                        playsound(str(path), block=True)
                except Exception:
                    pass
                return
            if HAS_SOUNDDEVICE:
                self._play_sounddevice(path)
            else:
                try:
                    from playsound import playsound

                    playsound(str(path), block=True)
                except Exception:
                    self._pyttsx.say(path.stem)
                    self._pyttsx.runAndWait()

    def enqueue(
        self,
        text: str,
        danger_level: str = "medium",
        lang: str | None = None,
        force: bool = False,
    ) -> None:
        if not text or self.muted:
            return
        use_lang = lang or self.lang
        now = time.time()
        if not force and danger_level != "critical":
            same_lang = use_lang == self._last_spoken_lang
            if same_lang and text == self._last_spoken_text and (now - self._last_spoken_time) < self._cooldown:
                return
            if (
                use_lang == self._last_enqueue_lang
                and (now - self._last_enqueue_time) < MIN_ENQUEUE_GAP_SEC
            ):
                return
        priority = danger_level_to_priority(danger_level)
        job = SpeechJob(priority=priority, text=text, lang=use_lang, danger_level=danger_level)
        if danger_level == "critical":
            self._flush_queue()
            self._stop_playback()
        self._queue.put(job)
        self._last_enqueue_time = now
        self._last_enqueue_lang = use_lang
        self._set_state("queued", f"Alert queued ({use_lang})")

    def _flush_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                if not self.muted and self._status.state in ("queued", "speaking", "caching"):
                    self._set_state("ready", "Watching for obstacles")
                continue
            if self.muted:
                continue

            try:
                with self._status_lock:
                    self._status.current_phrase = job.text
                self._set_state("speaking", f"Speaking ({job.lang})")

                start = time.time()
                cache_path = self._cache_path(job.text, job.lang)
                cache_hit = str(cache_path) in self._cached_paths or cache_path.exists()
                if not cache_hit:
                    self._set_state("caching", f"Building audio ({job.lang})")
                    cache_path = self._ensure_cached(job.text, job.lang)
                    self._cached_paths.add(str(cache_path))

                self._speak_job(job)
                latency_ms = (time.time() - start) * 1000
                engine = ENGINE_FOR_LANG.get(job.lang, "unknown")
                key = f"{engine}_{'cache' if cache_hit else 'live'}"
                self.metrics.record(key, latency_ms)

                with self._status_lock:
                    self._status.last_latency_ms = latency_ms
                    self._status.total_spoken += 1

                target = LATENCY_TARGET_MS.get(job.lang, 1000)
                if latency_ms > target:
                    print(f"[tts] latency {latency_ms:.0f}ms > target {target}ms ({job.lang})")
                else:
                    print(f"[tts] spoke ({job.lang}, {latency_ms:.0f}ms): {job.text}")

                self._last_spoken_text = job.text
                self._last_spoken_lang = job.lang
                self._last_spoken_time = time.time()
                self._set_state("ready", "Watching for obstacles")
            except Exception as exc:
                print(f"[tts] playback error: {exc}")
                self._stop_playback()
                self._set_state("error", "Audio error — recovering")
                time.sleep(0.3)
                self._set_state("ready", "Watching for obstacles")

    def shutdown(self) -> None:
        self._stop_event.set()
        self._stop_playback()
        self._worker.join(timeout=2)
        self._set_state("idle", "Shutdown")
