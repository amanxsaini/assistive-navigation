# AI-Powered Multilingual Voice Navigation Assistant for Visually Impaired Users

A real-time assistive navigation system that watches your webcam, detects obstacles with YOLOv8, and speaks turn-by-turn guidance in English, Hindi, or Hinglish.  
Built for visually impaired users and accessibility research — a portfolio-grade prototype, not a certified medical device.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-via_Ultralytics-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-MS_COCO-00FFFF)
![pyttsx3](https://img.shields.io/badge/TTS-pyttsx3_|_gTTS-green)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Features

- **Real-time obstacle detection** — YOLOv8n pretrained on [Microsoft COCO](https://cocodataset.org/); indoor/outdoor class filters; no local dataset required
- **Distance-aware danger scoring** — monocular distance estimate (metres), zone-based risk, and lens-occlusion detection when the camera is blocked
- **Spoken navigation** — stop, turn left/right, caution, and path-clear instructions via a low-latency multilingual TTS pipeline
- **Multilingual output** — English (pyttsx3 / macOS `say`), Hindi (gTTS), Hinglish (pyttsx3); switch live with hotkeys `1` / `2` / `3`
- **Low-light support** — automatic CLAHE enhancement when the scene is dim, or force with `--lowlight`

---

## Demo

![Assistive navigation HUD demo](docs/demo.png)



**Live demo:** Coming soon

> **Note:** This is a **voice output** app (camera → speech). It does not use your microphone.

---

## Installation & Setup

### Prerequisites

- Python 3.10 or newer
- Webcam (or a video file for testing)
- macOS, Linux, or Windows

### 1. Clone the repository

```bash
git clone https://github.com/amanxsaini/assistive_navigation.git
cd assistive_navigation
```

### 2. Create a virtual environment

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**

```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

YOLOv8 weights (`yolov8n.pt`) download automatically on first run.

**Optional** — Coqui-TTS for alternative Hinglish synthesis:

```bash
pip install -r requirements-coqui.txt
```

### 4. macOS camera permission

If the camera fails to open, enable access for Terminal or your IDE under  
**System Settings → Privacy & Security → Camera**.

---

## How to Use

### Run the assistant

```bash
python src/detect.py --env outdoor --lang en --show
```

Use `--show` on macOS/Linux so the OpenCV window receives keyboard input.

### Common commands

| Command | Description |
|---------|-------------|
| `python src/detect.py --env outdoor --lang en --show` | Outdoor mode, English |
| `python src/detect.py --env indoor --lang hi --show` | Indoor mode, Hindi |
| `python src/detect.py --env outdoor --lang hinglish --lowlight --show` | Hinglish + forced low-light |
| `python src/detect.py --video demo.mp4 --lang en --show` | Run on a video file (no webcam) |

### Runtime hotkeys

Click the **Voice Navigation Assistant** window first, then:

| Key | Action |
|-----|--------|
| `i` / `o` | Switch indoor / outdoor COCO class filter |
| `1` / `2` / `3` | English / Hindi / Hinglish |
| `m` | Mute / unmute speech |
| `t` / `g` / `y` / `p` / `s` | Demo: turn left, turn right, caution, path clear, stop |
| `q` or `ESC` | Quit |

### Example behaviour

| Scene | Spoken output (English) |
|-------|-------------------------|
| Person close, centre of frame | *"Stop. person ahead."* |
| Obstacle on the left | *"Obstacle on the left. Move right."* |
| Hand covering the lens | *"Stop. obstacle ahead."* (critical) |
| No obstacles detected | *"Path clear."* |

### Benchmark TTS latency

```bash
python benchmarks/tts_latency.py
```

Results are saved to `benchmarks/results/tts_latency.json`.

---

## Project Structure

```
assistive_navigation/
├── src/
│   ├── detect.py          # Main entry — webcam loop, hotkeys, TTS wiring
│   ├── danger_score.py    # Threat ranking + distance-weighted scoring
│   ├── distance.py        # Monocular distance + lens-occlusion detection
│   ├── navigation.py      # Maps threats → stop / turn / caution phrases
│   ├── tts.py             # Multilingual voice pipeline (cache, queue, playback)
│   ├── phrases.py         # en / hi / hinglish phrase templates
│   ├── config.py          # COCO subsets, danger weights, distance thresholds
│   └── utils.py           # CLAHE, zones, HUD overlay, stabilizer
├── benchmarks/
│   └── tts_latency.py     # Offline TTS latency benchmark
├── docs/
│   └── demo.png           # Screenshot / GIF for README (add your own)
├── cache/tts/             # Pre-generated audio (gitignored)
├── requirements.txt
├── requirements-coqui.txt # Optional Coqui-TTS stack
├── LICENSE
└── README.md
```

---

## Architecture

```
Webcam → [CLAHE low-light] → YOLOv8n (COCO) → class filter (indoor/outdoor)
       → danger_score + distance → navigation → VoicePipeline → pyttsx3 / gTTS
```

**Danger score:**

```
score = class_weight × proximity × zone × distance_factor × confidence
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Disclaimer

Research prototype only. Uses COCO-pretrained obstacle classes (not stairs, cables, or custom labels). Not intended as a replacement for a certified assistive or medical device.
