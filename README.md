# Basir (بصير) — AI Smart Glasses for the Visually Impaired

**Basir** ("the seeing one" in Arabic) is an offline, voice-controlled assistant built for
Raspberry Pi 5 that gives visually impaired users real-time awareness of their surroundings
in **Arabic**. It combines live obstacle detection, a hands-free voice assistant, scene
description, directed object search, and Arabic text reading (OCR) — all running fully
on-device with no internet connection required.

## Table of Contents
- [Features](#features)
- [System Architecture](#system-architecture)
- [Module Breakdown](#module-breakdown)
- [Hardware Requirements](#hardware-requirements)
- [Software Dependencies](#software-dependencies)
- [Project Structure & Setup](#project-structure--setup)
- [Usage](#usage)
- [Voice Commands](#voice-commands)
- [Known Limitations / Notes](#known-limitations--notes)
- [Roadmap](#roadmap)

## Features

- 🚧 **Real-time obstacle detection** — continuously scans the camera feed with YOLO and
  speaks a warning in Arabic when something is close ("There is a car to your right").
- 🎙️ **Offline voice assistant ("Basir")** — wake word activated (`يا بصير`), fully offline
  speech recognition via Vosk, no cloud APIs.
- 🧭 **Directed object search** — ask "where is my phone?" and the glasses scan the room and
  report its direction (left / right / in front).
- 🏠 **Scene / room description** — describes what's around the user and infers what room
  they're likely in (kitchen, bedroom, office, etc.).
- 📖 **Arabic OCR reading** — points the camera at printed Arabic text (signs, labels,
  documents) and reads it aloud.
- 🔊 **Natural Arabic speech output** — powered by the Piper offline TTS engine.
- 🌐 **Offline English→Arabic translation** — object names detected in English (from YOLO)
  are translated to Arabic via Argos Translate before being spoken.
- 🔘 **Physical button control** — a GPIO push-button lets the user switch from obstacle
  detection mode into voice-assistant mode.

## System Architecture

`launcher.py` is the entry point and supervises the two main operating modes, switching
between them in a loop:

```
                     ┌────────────────────┐
                     │     launcher.py     │  (supervisor / auto-restart loop)
                     └─────────┬───────────┘
                               │
                 ┌─────────────┴─────────────┐
                 ▼                             ▼
      ┌────────────────────┐        ┌────────────────────┐
      │  smart_glasses.py   │◄──────►│       NLP.py         │
      │  (obstacle mode)     │ button │  ("Basir" assistant) │
      │  - runs continuously │ press  │  - wake-word listener │
      │  - YOLO + distance   │        │  - intent routing      │
      │  - speaks warnings   │        └──────────┬────────────┘
      └────────────────────┘                     │
                                     ┌────────────┼─────────────┐
                                     ▼             ▼             ▼
                          ┌────────────────┐┌─────────────┐┌───────────────┐
                          │ Environment.py ││ detector.py ││ camera_ocr.py │
                          │ scene/room     ││ find object ││ read Arabic   │
                          │ description    ││ + direction ││ text (OCR)    │
                          └────────────────┘└─────────────┘└───────────────┘
```

**Flow:**
1. `launcher.py` starts `smart_glasses.py`, which continuously watches for nearby obstacles.
2. Pressing the GPIO button stops obstacle mode and hands control to `NLP.py`.
3. `NLP.py` listens for the wake word **"يا بصير"** (*"Ya Basir"*) and then parses the
   command that follows it, routing to one of three tools as a subprocess:
   - `Environment.py` — describe surroundings
   - `camera_ocr.py` — read text
   - `detector.py` — find a specific object
4. When `NLP.py` exits (user says "توقف" / stop), `launcher.py` restarts `smart_glasses.py`,
   and the cycle repeats.

## Module Breakdown

### `launcher.py`
The top-level process supervisor. Runs `smart_glasses.py` to completion, waits, then runs
`NLP.py`, and loops forever — restarting either script if it crashes. Uses a fixed path to a
Python virtual environment interpreter.

### `smart_glasses.py`
The default "always-on" mode.
- Captures a raw YUV420 video stream directly from the Raspberry Pi camera via `rpicam-vid`
  (piped into OpenCV) rather than using a Python camera library — this is done for speed.
- Runs a lightweight YOLO11n model (`yolo11n.pt`) on every 4th frame for performance.
- Estimates each detected object's **distance** from its bounding-box height and its
  **position** (left / right / center) from its horizontal center.
- If the closest object is within ~1 meter, it builds a sentence in English, translates it
  to Arabic (Argos Translate), and speaks it (Piper TTS) — rate-limited to once every 4
  seconds to avoid spamming warnings.
- Polls a GPIO button (BCM pin 17); pressing it terminates the camera pipeline and exits,
  handing control back to `launcher.py`, which then starts `NLP.py`.

### `NLP.py` — "Basir" Voice Assistant
The main conversational layer.
- Listens continuously on a USB microphone (auto-detected by name, falling back to the
  system default input device).
- Uses **Vosk** (offline Arabic speech-to-text model `vosk-model-ar-mgb2-0.4`) to transcribe
  speech in real time, buffering partial results until ~0.5s of silence marks end-of-speech.
- Normalizes Arabic text (unifies letter variants like أ/إ/آ → ا, removes diacritics) and
  auto-corrects common mis-transcriptions of the wake word ("بسيط", "مصير" → "بصير").
- Only acts on speech that follows the wake word **"يا بصير"**.
- A simple keyword-based **intent router** (`command_router`) dispatches the command to one
  of three behaviors:
  - Words like "حول" / "ماذا حولي" (*"around me"*) → runs `Environment.py`
  - Words like "اقرأ" (*"read"*) → runs `camera_ocr.py`
  - Words like "اين" / "دور" / "ابحث" (*"where is" / "search"*) → extracts the target object
    name, translates it to English (with a hand-built dictionary of common objects checked
    before falling back to Argos Translate), and runs `detector.py <object>`
  - Says "توقف" (*"stop"*) to exit back to obstacle-detection mode.
- Speech output again goes through the shared Piper → PipeWire (`pw-play`) pipeline used by
  the other modules.

### `Environment.py`
A one-shot "describe my surroundings" tool, invoked as a subprocess by `NLP.py`.
- Shows a live camera preview for a few seconds, then takes a high-res still photo
  (`rpicam-still`).
- Runs a more accurate YOLO11m model on the still image.
- Counts detected objects and builds a natural English sentence ("I see a chair, 2 people
  and a tv."), then infers the likely **room type** by matching detected object classes
  against a hand-coded dictionary (`ROOMS`: Living room, Bedroom, Kitchen, Bathroom, Office,
  Outside).
- Translates the sentence to Arabic and speaks it.

### `detector.py`
A one-shot "find this specific object" tool, invoked as `detector.py <object_name_in_english>`.
- Shows a live preview for up to 10 seconds, then captures a still image.
- Runs YOLO11m and looks specifically for boxes matching the requested class name.
- If found, picks the highest-confidence match and reports its direction (left / right /
  in front, in Arabic) via a machine-readable stdout line (`RESULT:FOUND:<name>:<direction>`
  or `RESULT:NOT_FOUND:<name>`), which `NLP.py` parses and speaks aloud.

### `camera_ocr.py`
A one-shot Arabic reading tool.
- Uses `picamera2` directly (rather than the `rpicam-*` CLI tools used elsewhere) to show a
  live preview and capture a still image.
- Pre-processes the image for OCR accuracy: upscaling, grayscale conversion, bilateral
  denoising, and a sharpening convolution kernel.
- Runs `ArabicOcr` on the processed image to detect Arabic words with bounding boxes and
  confidence scores.
- Reconstructs proper **right-to-left reading order**: groups words into lines by vertical
  position, then sorts words within each line right-to-left.
- Annotates the original image with bounding boxes + text for debugging, saves the OCR'd
  image and the extracted text to disk, exports all detected words with confidence scores to
  an Excel file (`ocr_results.xlsx`), and speaks the full recognized text aloud.

## Hardware Requirements

- Raspberry Pi 5 (referenced explicitly for performance — YOLO11n is used specifically for
  Pi 5 speed)
- Raspberry Pi Camera Module (accessed via `rpicam-vid` / `rpicam-still` / `picamera2`)
- USB microphone (auto-detected by a name containing "usb audio")
- Speaker/audio output via PipeWire (`pw-play`)
- A push-button wired to GPIO pin 17 (BCM numbering), pulled up internally

## Software Dependencies

- Python 3 with a dedicated virtual environment
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (`yolo11n.pt`, `yolo11m.pt`
  weight files)
- OpenCV (`cv2`)
- [Vosk](https://alphacephei.com/vosk/) + an Arabic acoustic model
  (`vosk-model-ar-mgb2-0.4`)
- [Piper](https://github.com/rhasspy/piper) TTS + an Arabic voice model
  (`ar_JO-kareem-medium.onnx`)
- [Argos Translate](https://github.com/argosopentech/argos-translate) with an installed
  en↔ar language pack
- [Stanza](https://stanfordnlp.github.io/stanza/) (patched at import time to force fully
  offline operation from a local resource directory)
- `ArabicOcr`, `arabic_reshaper`, `python-bidi` (for OCR + correct RTL text display)
- `picamera2`, `RPi.GPIO`
- `sounddevice`, `numpy`, `pandas`

## Project Structure & Setup

> ⚠️ **Important:** the code currently has several **hardcoded absolute paths** tied to the
> original developer's environment (username `team_extreme`). Before running this on your
> own Raspberry Pi, update these paths:

- Python interpreter: `/home/team_extreme/venvs/jupyter/bin/python` (`launcher.py`)
- Script locations: `/home/team_extreme/models/*.py` (`launcher.py`, `NLP.py`)
- YOLO weights: `/home/team_extreme/models/yolo11n.pt`, `yolo11m.pt`
- Stanza resources: `/home/team_extreme/stanza_resources`
- Piper binary + voice model: `/home/team_extreme/piper/piper`,
  `/home/team_extreme/piper/ar_JO-kareem-medium.onnx`
- Vosk model: `/home/team_extreme/models/vosk-model-ar-mgb2-0.4`
- Image/output storage: `/home/team_extreme/Pictures/`

A suggested repo layout once paths are made configurable:

```
basir/
├── launcher.py
├── smart_glasses.py
├── NLP.py
├── Environment.py
├── detector.py
├── camera_ocr.py
├── models/            # YOLO .pt weights, Vosk model folder
├── piper/             # piper binary + .onnx voice model
├── stanza_resources/  # offline Stanza language resources
└── README.md
```

## Usage

1. Set up the Raspberry Pi with camera, microphone, speaker, and the GPIO button wired to
   pin 17.
2. Install all dependencies inside a Python virtual environment and download/place the
   model files at the paths referenced above.
3. Run the launcher:
   ```bash
   python launcher.py
   ```
4. The system boots into **obstacle-detection mode** by default and announces "النظام جاهز"
   (*"System ready"*).
5. Press the physical button to switch to **voice-assistant mode**.
6. Say **"يا بصير"** followed by a command (see below).
7. Say **"توقف"** to stop the assistant and return to obstacle-detection mode.

## Voice Commands

All commands must be preceded by the wake word **"يا بصير"**.

| Say (Arabic) | Meaning | Action |
|---|---|---|
| `يا بصير ماذا حولي` | "What's around me?" | Describes the room and visible objects |
| `يا بصير اقرأ` | "Read" | Captures and reads aloud any Arabic text in view |
| `يا بصير اين الهاتف` / `دور على الكرسي` | "Where is my phone" / "Find the chair" | Scans and reports the object's direction |
| `يا بصير توقف` | "Stop" | Exits the assistant, returns to obstacle-detection mode |

## Known Limitations / Notes

- All file paths are currently hardcoded for a single machine/user — not yet portable
  without editing each script.
- Intent recognition in `NLP.py` is pure keyword matching (no real NLU/ML classifier), so
  phrasing must closely match the supported keywords.
- The English object vocabulary for search is limited to YOLO's default class list, plus a
  small hand-built Arabic→English dictionary before falling back to machine translation.
- Some comments and print statements are in Arabic, reflecting the developers' working
  language.
- `smart_glasses.py`'s obstacle detection loop displays a live `cv2.imshow` window, which
  requires a display/X server to be available — this may need adjusting for a headless
  deployment.

## Roadmap

- [ ] Externalize all hardcoded paths into a config file or environment variables
- [ ] Replace keyword-based intent routing with a lightweight intent classifier
- [ ] Add automated setup/install script for dependencies and models
- [ ] Headless mode (no `cv2.imshow`) for a true wearable deployment
- [ ] Expand the Arabic object vocabulary for object search
