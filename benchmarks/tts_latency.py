"""Offline TTS latency benchmark: p50/p95 per engine and language."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.phrases import build_message
from src.tts import VoicePipeline

ITERATIONS = 20
ENGINE_NAMES = {"en": "pyttsx3", "hi": "gTTS", "hinglish": "pyttsx3"}
SAMPLE_PHRASES = [
    ("stop", "car"),
    ("caution", "chair"),
    ("turn_left", "person"),
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, int(len(sorted_vals) * pct) - 1)
    return sorted_vals[idx]


def bench_lang(lang: str) -> dict:
    pipeline = VoicePipeline(lang=lang, precache=True)
    latencies: list[float] = []
    cache_latencies: list[float] = []

    for phrase_key, obj in SAMPLE_PHRASES:
        text = build_message(phrase_key, lang, obj)
        if not text:
            continue
        for i in range(ITERATIONS):
            path = pipeline._cache_path(text, lang)
            if path.exists():
                path.unlink()
            start = time.time()
            pipeline._ensure_cached(text, lang)
            latencies.append((time.time() - start) * 1000)

            start = time.time()
            pipeline._play_file(path)
            cache_latencies.append((time.time() - start) * 1000)

    pipeline.shutdown()
    return {
        "lang": lang,
        "engine": ENGINE_NAMES.get(lang, lang),
        "synth_p50_ms": round(statistics.median(latencies), 1) if latencies else 0,
        "synth_p95_ms": round(percentile(latencies, 0.95), 1) if latencies else 0,
        "cache_hit_p50_ms": round(statistics.median(cache_latencies), 1) if cache_latencies else 0,
        "cache_hit_p95_ms": round(percentile(cache_latencies, 0.95), 1) if cache_latencies else 0,
    }


def main() -> None:
    results = [bench_lang(lang) for lang in ("en", "hi", "hinglish")]
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tts_latency.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nTTS Latency Benchmark")
    print("-" * 72)
    print(f"{'Engine':<10} {'Lang':<10} {'Synth p50':>10} {'Synth p95':>10} {'Play p50':>10} {'Play p95':>10}")
    for row in results:
        print(
            f"{row['engine']:<10} "
            f"{row['lang']:<10} "
            f"{row['synth_p50_ms']:>10} "
            f"{row['synth_p95_ms']:>10} "
            f"{row['cache_hit_p50_ms']:>10} "
            f"{row['cache_hit_p95_ms']:>10}"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
