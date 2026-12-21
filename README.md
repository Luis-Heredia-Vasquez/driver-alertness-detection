---
title: Driver Alertness Detection
emoji: 🚗
colorFrom: blue
colorTo: blue
sdk: docker
app_port: 7860
---

<div align="center">

# Driver Alertness Detection

**Driver drowsiness detection from facial landmarks**

by Gustavo Heredia

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097A7?style=flat-square&logo=google&logoColor=white)](https://mediapipe.dev)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)

[![Tests](https://img.shields.io/badge/Tests-140%2B%20passing-success?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

**[Live demo](https://huggingface.co/spaces/Luis1001/driver-alertness-detection)**

[Quick Start](#quick-start) · [API Reference](#api-reference) · [Results](#results) · [Docker](#docker-deployment) · [Training](#training)

</div>

---

## Overview

Driver Alertness Detection watches a driver through a webcam and raises an alert when the eyes stay closed, the driver yawns or looks away. It tracks Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), PERCLOS, and 3-axis head pose from **MediaPipe** face landmarks.

The live dashboard runs face tracking in the browser with the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js) (WebAssembly, GPU when available). Frames are not sent to the server. The Python version of the same measurements (`src/preprocessing/landmark_extractor.py`) is kept for the benchmarks, the REST API and the OpenCV webcam demo, and a test checks that both versions compute the same numbers.

**Key capabilities**

- Browser dashboard that runs face tracking locally and shows live EAR / MAR / PERCLOS with colour-coded alert status
- Per-user calibration: the first 3 seconds learn your open-eye EAR and head pose, so glasses or narrow eyes don't cause false alarms
- Time-based alerts: eyes closed > 0.5 s, microsleep > 1.5 s, PERCLOS over 20% of the last 30 s, long yawns, looking away or leaving the frame for 2 s, looking down (e.g. at a phone) for 2 s
- Head nods: the head dropping 20 degrees below the calibrated pose and coming back within 1.5 s. One nod is a drowsy warning, two in a minute an alert
- Blink rate and slow blinks (300 to 500 ms) over the last minute
- Fatigue score from 0 to 100 that combines PERCLOS (30%), nods (20%), yawns (15%), long eye closures and microsleeps (15%), blink rate (10%) and slow blinks (10%) over the last 5 minutes, smoothed over about 10 s; 60 or more is reported as drowsy
- Session report when you press Stop: summary, fatigue timeline with each warning, CSV download and a print view for saving as PDF
- Suggested action when fatigue builds up: plan a break (moderate) or stop and rest (high score or any microsleep)
- "This alert was wrong" button. A dispute only adds a flag: the warning stays in the report and CSV, its events still count in the fatigue score, and microsleeps cannot be disputed. The fleet demo flags drivers who dispute far more than the rest for review
- Share report: the phone's share sheet (CSV plus a text summary) or an email draft. Nothing is sent unless the driver chooses to
- First-run guide (camera placement, calibration, what each warning means) and a disclaimer that this is not a certified safety device
- Fleet dashboard demo (`fleet.html`) with 12 generated drivers: who needs a break now, fatigue events per driving hour by time of day, and a ranking by weighted events. It shows how a fleet version would work with events only (no video), driver consent, and the data used for shift planning rather than discipline
- Driving mode for a phone on a dashboard mount: full screen, only the video and status, a full-screen warning, vibration on alerts, and the screen kept on with the Wake Lock API
- Audio alerts made with the Web Audio API (chime, beep, and an alarm that speeds up), with a mute toggle
- Handles edge cases: no face, several faces (tracks the closest), low light, low tracking confidence, camera denied or busy, hidden tab, face model failing to load
- Optional REST API endpoint (`POST /predict`) running the Python version, for per-frame integration into dashcam systems or vehicle telemetry pipelines
- Optional SimpleCNN eye-state classifier with a training and evaluation pipeline (the live demo uses the landmark rules above)
- Docker-ready deployment with optional Nginx reverse proxy; non-root image, built-in `/health` probe
- 140+ pytest tests plus Node tests for the alert rules and the JavaScript metrics (`make test-js`), including a JS/Python parity test; graceful degradation when MediaPipe or PyTorch are unavailable

---

## Architecture

**Live dashboard (in the browser)**

```mermaid
flowchart LR
    A([Webcam]) --> B[MediaPipe Face Landmarker\nWebAssembly, 478 landmarks]
    B --> C[face_metrics.js\nEAR · MAR · head pose · confidence]
    C --> D[alert_logic.js\ncalibration · PERCLOS · alerts]
    D --> E[Dashboard + sound]
```

Everything in this chain runs on the user's device. The Flask server only serves the page.

| File | What it does |
|------|--------------|
| `static/js/face_tracker.js` | Loads Face Landmarker and runs it on each new video frame |
| `static/js/face_metrics.js` | EAR, MAR, head pose, brightness and tracking confidence; a port of `landmark_extractor.py` |
| `static/js/alert_logic.js` | Per-user calibration, PERCLOS, blinks, nods, yawns, distraction rules and the fatigue score |
| `static/js/session_report.js` | Records the session and builds the report, CSV and shared summary |
| `static/js/fleet_data.js`, `fleet.js` | Generated demo fleet and the fleet dashboard |
| `static/js/dashboard.js` | Camera, drawing, charts, session statistics |

**Python pipeline (benchmarks, API, OpenCV demo)**

```mermaid
flowchart LR
    A([Camera / Image]) --> B

    subgraph Preprocessing
        B[OpenCV Frame Capture] --> C[MediaPipe FaceMesh\n468 landmarks]
        C --> D[EAR · MAR\nHead Pose]
        D --> E[Sliding Window\nPERCLOS · Blinks · Yawns]
    end

    subgraph Inference
        E --> F[SimpleCNN\n2 Conv + 2 FC]
        F --> G{Drowsy?}
    end

    G --> H[Flask REST API]
    G --> I[OpenCV Webcam Overlay]
    G --> J[Web Dashboard]
```

**Data flow**

| Stage | Component | Output |
|-------|-----------|--------|
| Capture | OpenCV `VideoCapture` | BGR frame, 1280 × 720 |
| Detection | MediaPipe FaceMesh | 468 × (x, y, z) normalised landmarks |
| Metric extraction | `landmark_extractor.py` | EAR left/right, MAR, pitch/yaw/roll |
| Feature engineering | `feature_engineering.py` | PERCLOS, blink count, yawn flag |
| Classification | `SimpleCNN` | 2-class logits → softmax drowsiness probability |
| Output | Flask / OpenCV | JSON metrics or annotated frame |

---

## Results

### Eye state on a public dataset (CEW)

The live demo decides "eyes closed" with a landmark rule: the average Eye Aspect Ratio (EAR) of both eyes is below a threshold. To check that rule on data it has never seen, `scripts/benchmark_cew.py` runs the exact same MediaPipe FaceMesh and EAR code on every image of [CEW (Closed Eyes in the Wild)](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html): 2,423 face photos from the internet, 1,231 with eyes open and 1,192 with eyes closed, with varied lighting, glasses, makeup and head poses. Nothing was trained or tuned on it.

| Measure | Result |
|---|---|
| Faces found by FaceMesh | 2,418 of 2,423 (99.8%) |
| ROC AUC of EAR alone | **0.991** |
| Accuracy at the dashboard's default threshold (0.18) | **95.5%** |
| Closed eyes caught (recall) / closed calls that were right (precision) | 96.5% / 94.6% |
| Accuracy with a threshold picked by 5-fold cross-validation | 95.2% (threshold about 0.16) |
| Median EAR, eyes open vs closed | 0.281 vs 0.076 |

<p align="center">
  <img src="results/cew/ear_histogram.png" width="520" alt="EAR histogram for open and closed eyes on CEW">
  <img src="results/cew/roc_curve.png" width="260" alt="ROC curve of EAR on CEW">
</p>

How the threshold matters (detected faces, n = 2,418):

| EAR threshold | Accuracy | Precision | Recall |
|---|---|---|---|
| 0.15 | 95.3% | 97.9% | 92.3% |
| **0.18** (default) | **95.5%** | 94.6% | 96.5% |
| 0.20 | 94.6% | 91.6% | 97.9% |
| 0.22 | 92.0% | 86.8% | 98.7% |
| 0.25 | 85.2% | 77.1% | 99.3% |

**What this shows.** A single geometric rule with no training reaches 95.5%, close to trained CNNs on the same dataset (for example 97.9% reported by [Kayadibi et al., 2022](https://link.springer.com/article/10.1007/s44196-022-00108-2) on CEW eye crops). The images it gets wrong are mostly big smiles and squints, narrow eyes and glasses (open eyes called closed), and people looking down or wearing heavy eye makeup (closed eyes called open). Those are exactly the cases the dashboard's per-user calibration is for, since it sets the threshold to 70% of each driver's own open-eye EAR instead of one value for everybody. CEW has one photo per person, so this benchmark cannot measure the gain from calibration, and it scores single frames, not the time-based alerts (PERCLOS, microsleep). The common 0.25 threshold from many tutorials only reaches 85.2% here, so the config default was lowered to 0.18 to match the dashboard.

**Reproduce** (about 20 seconds on a laptop CPU):

```bash
# Download "facial images warped to 100x100" from the CEW page above and unpack it into data/CEW/
make benchmark   # same as: python scripts/benchmark_cew.py --data-dir data/CEW/dataset_B_FacialImages
```

The script writes `results/cew/summary.json` and the two plots. Per-image values are not committed because CEW may not be redistributed.

### Fairness across race, gender and age (FairFace)

A common worry with EAR is that people whose eyes look narrower in photos get false "eyes closed" alarms. Instead of asking users for their race, the dashboard calibrates to each person, but the fixed starting threshold still matters before calibration and for scripts that skip it. `scripts/benchmark_fairface.py` measures this on the [FairFace](https://github.com/joojs/fairface) validation set: 10,954 photos with race, gender and age labeled by human annotators (CC BY 4.0). Each photo goes through the same FaceMesh, EAR, head pose and tracking-confidence steps as a dashboard frame, and photos the dashboard would not trust (confidence below 0.3, for example a turned head) are left out, as the dashboard does.

FairFace does not label eye state, so the "called closed" column is an upper bound on false alarms. A look at 40 random flagged photos per group found mostly big smiles, people looking down and real mid-blink shots, plus a few neutral faces with narrow eyes, in every group.

Adults (20 and over), fixed threshold 0.18:

| Group | Trusted photos | Median EAR | 10th percentile EAR | Called closed at 0.18 |
|---|---|---|---|---|
| East Asian | 773 | 0.253 | 0.134 | **18.0%** |
| Southeast Asian | 720 | 0.268 | 0.149 | 16.1% |
| Middle Eastern | 620 | 0.269 | 0.164 | 13.7% |
| Latino / Hispanic | 852 | 0.266 | 0.168 | 12.8% |
| Black | 687 | 0.264 | 0.172 | 12.4% |
| White | 1,079 | 0.264 | 0.166 | 12.2% |
| Indian | 738 | 0.279 | 0.184 | **8.9%** |
| Men / Women | 2,808 / 2,661 | 0.257 / 0.276 | 0.156 / 0.170 | 14.9% / 11.8% |
| Age 20-29 / 50-59 | 2,216 / 528 | 0.276 / 0.252 | 0.167 / 0.148 | 11.8% / 18.2% |

<p align="center">
  <img src="results/fairface/ear_by_group.png" width="640" alt="EAR by FairFace race group">
</p>

**What this shows.**

- The middle of every group is nearly the same (median EAR 0.25 to 0.28), far above both the 0.18 threshold and a typical closed eye (0.076 on CEW).
- The difference is in the low tail. With one fixed threshold, East Asian faces were called closed 1.5 times as often as White faces (18.0% vs 12.2%, two-proportion z = 3.5, p < 0.001). Faces aged 50-59 were flagged more often than faces aged 20-29 (18.2% vs 11.8%, p < 0.001), which matches the age effect reported for landmark detectors ([arXiv 2604.06961](https://arxiv.org/abs/2604.06961)).
- Per-user calibration is the fix, and it needs no demographic data. Even a person at the 10th percentile of the lowest group (open-eye EAR 0.134) gets a calibrated threshold of 0.12, still well above a typical closed eye at 0.076.
- Face detection (86 to 93%) and the share of trusted photos (62 to 72%) were similar across groups. In particular, the low-light check did not drop darker-skinned faces more often (Black 64.1% trusted, White 64.3%).

What this cannot show yet: whether calibrated users with narrow eyes still have every real eye closure caught. That needs video of the same person with eyes open and closed.

```bash
python scripts/benchmark_fairface.py --data-dir data/FairFace   # about 1.5 minutes on a laptop CPU
```

### CNN classifier

Trained weights are not included in this repository, so the live demo reports the real-time landmark metrics (EAR, MAR, PERCLOS, head pose) and does not yet run the CNN classifier. To train and evaluate it on the MRL Eye or NTHU-DDD datasets (see [Datasets](#datasets)):

```bash
make train
make evaluate
```

`make evaluate` writes the confusion matrix, ROC curve and metrics chart to `outputs/plots/`.

### Keeping the browser and Python versions in sync

The formulas exist twice, in `static/js/face_metrics.js` and `src/preprocessing/landmark_extractor.py`, so the CEW and FairFace results below describe what the browser computes. `scripts/make_parity_fixtures.py` runs a set of inputs through the Python code (eye and mouth point sets, rotation matrices, pixel blocks, and whole faces built from a real Face Landmarker result: eyes open, half closed and closed, yawning, far away in the dark, two faces, head turned) and saves inputs and results to `tests/fixtures/face_metrics_parity.json`. `tests/test_face_metrics_parity.py` checks the Python code still gives those numbers and `tests/js/face_metrics.test.js` checks the JavaScript gives the same ones (to 1e-9; confidence and brightness exactly).

One difference is by design: head pose. The browser reads it from Face Landmarker's facial transformation matrix (MediaPipe's own 3D face fit), while the Python version, built on the older FaceMesh API, fits six points with `cv2.solvePnP`. Both are converted to pitch, yaw and roll with the same function and sign convention, which the parity test covers. On the same face the two can differ by several degrees (the six point fit is rougher), which matters little because the alerts compare head pose to each user's own calibrated pose.

### Night driving

The page warns when the image is dark (mean brightness below 40 of 255) and tracking confidence drops with brightness, reaching 0 below 25. The eye rules skip low-confidence frames, so in a very dark cabin the page stops judging the eyes instead of raising false alarms. In a test with a photo dimmed to a mean brightness of 10, Face Landmarker still found the face, so brightening frames in software did not help and is not included; noise and motion blur in real night footage are the bigger problem. A dim cabin light helps, and an infrared (IR) webcam with its own IR light should work, since Face Landmarker also found the face in a dark, noisy grayscale version of the same photo.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Luis-Heredia-Vasquez/driver-alertness-detection.git
cd driver-alertness-detection

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment config
cp .env.example .env               # edit MODEL_PATH if you have trained weights

# 5. Start the server
make serve
# → http://localhost:5000
```

The page can also be hosted as a static site without the server: `scripts/build_static.sh` copies `templates/index.html` and `static/` into `_site/`, and `vercel.json` uses it for Vercel. Locally, the server only hosts the page; open it, press **Start Monitoring** and allow the camera. The face model (about 4 MB) is downloaded once from Google's CDN and cached by the browser. Cameras need a secure page, so use `localhost` or HTTPS.

**Webcam demo** (standalone, no Flask required):
```bash
make webcam
# Q: quit · S: screenshot · P: pause/resume
```

**Full workflow from scratch:**
```bash
make train      # trains SimpleCNN → outputs/models/
make evaluate   # classification report + plots → outputs/plots/
make serve      # REST API on :5000
```

---

## Project Structure

```
driver-alertness-detection/
│
├── configs/
│   └── default.yaml               # All hyperparameters and thresholds
│
├── scripts/
│   ├── train.py                   # Click CLI: --config --data-dir --output-dir --resume
│   ├── evaluate.py                # Metrics, confusion matrix, ROC curve
│   ├── benchmark_cew.py           # EAR eye-state benchmark on the CEW dataset
│   ├── benchmark_fairface.py      # EAR differences across race, gender and age (FairFace)
│   ├── make_parity_fixtures.py    # Builds the JS/Python parity test data
│   └── run_webcam.py              # Standalone OpenCV demo (no Flask)
│
├── src/
│   ├── api/
│   │   ├── app.py                 # Flask application factory + route definitions
│   │   └── inference.py           # InferenceEngine: PyTorch wrapper with fallback
│   ├── models/
│   │   └── cnn.py                 # SimpleCNN architecture
│   ├── preprocessing/
│   │   ├── landmark_extractor.py  # MediaPipe FaceMesh; EAR, MAR, head-pose
│   │   ├── feature_engineering.py # Sliding-window PERCLOS, blink count, yawn detection
│   │   └── data_pipeline.py       # MRL Eye / NTHU-DDD loaders + tf.data pipeline
│   └── utils/
│       ├── config.py              # YAML config loader
│       ├── logger.py              # Structured logging setup
│       └── metrics.py             # Accuracy, precision, recall helpers
│
├── static/js/
│   ├── face_tracker.js            # MediaPipe Face Landmarker in the browser
│   ├── face_metrics.js            # EAR, MAR, head pose, confidence (port of landmark_extractor.py)
│   ├── alert_logic.js             # Calibration, PERCLOS, blinks, nods, fatigue score and alert rules
│   ├── session_report.js          # End-of-session report, CSV and shared summary
│   ├── fleet_data.js              # Generated demo fleet and its summary numbers
│   ├── fleet.js                   # Fleet dashboard page
│   ├── alert_sound.js             # Web Audio alerts
│   └── dashboard.js               # Dashboard UI
│
├── templates/
│   ├── index.html                 # Web dashboard UI
│   └── fleet.html                 # Fleet dashboard demo (generated data)
│
├── tests/                         # 140+ pytest tests, Node tests in tests/js
│   ├── conftest.py                # Fixtures and dependency mocks
│   ├── fixtures/                  # JS/Python parity data
│   ├── js/                        # Node tests for the dashboard JavaScript
│   ├── test_face_metrics_parity.py
│   ├── test_model.py
│   ├── test_landmark_extractor.py
│   ├── test_feature_engineering.py
│   ├── test_data_pipeline.py
│   ├── test_api.py
│   └── test_utils.py
│
├── outputs/                       # Generated, git-ignored
│   ├── models/                    # Epoch checkpoints + best_model.pt
│   └── plots/                     # confusion_matrix.png  roc_curve.png  metrics_summary.png
│
├── data/                          # Datasets, git-ignored
│   ├── MRL/
│   └── NTHU_DDD/
│
├── nginx/
│   └── default.conf               # Nginx reverse-proxy config
│
├── .env.example                   # Environment variable template
├── .gitignore
├── Dockerfile                     # Multi-stage python:3.11-slim, non-root user
├── docker-compose.yml             # App service + optional Nginx profile
├── Makefile                       # Developer shortcuts
└── requirements.txt
```

---

## Configuration

All behaviour is driven by [`configs/default.yaml`](configs/default.yaml). No code changes are needed for the most common tuning scenarios.

```yaml
default:
  model:
    name: "SimpleCNN"
    input_size: [3, 64, 64]    # channels × height × width
    num_classes: 2             # 0 = Alert, 1 = Drowsy

  thresholds:
    ear:            0.18       # EAR below this → eye counted as "closed"
    mar:            0.60       # MAR above this → mouth counted as "open" / yawning
    perclos_window: 30         # rolling-window size in frames

  training:
    batch_size:     32
    epochs:         50
    learning_rate:  0.001
    optimizer:      "adam"
    scheduler:      "cosine"
```

Runtime overrides via `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `outputs/models/best_model.pt` | Path to trained weights file |
| `FLASK_ENV` | `development` | Flask run mode: use `production` in deploy |
| `PORT` | `5000` | HTTP port for gunicorn / Flask dev server |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG` \| `INFO` \| `WARNING` \| `ERROR`) |
| `EAR_THRESHOLD` | `0.18` | Eye Aspect Ratio threshold for "closed eye" detection |
| `MAR_THRESHOLD` | `0.60` | Mouth Aspect Ratio threshold for yawn detection |
| `PERCLOS_THRESHOLD` | `0.80` | PERCLOS fraction that triggers a Drowsy alert |

---

## API Reference

Base URL: `http://localhost:5000`

---

### `GET /`

Returns the web dashboard HTML.

**Response:** `200 text/html`

---

### `GET /health`

Liveness probe. Safe to use as a Docker / Kubernetes readiness target.

**Response `200 application/json`:**
```json
{
  "status": "healthy",
  "timestamp": 1704067200.123,
  "mediapipe_available": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | `string` | Always `"healthy"` when the server is reachable |
| `timestamp` | `float` | Unix epoch seconds at response time |
| `mediapipe_available` | `bool` | `true` if MediaPipe FaceMesh initialised successfully |

---

### `POST /predict`

Accepts a base64-encoded image frame and returns computed facial metrics using the Python pipeline. The dashboard does not call it (it computes the same fields in the browser); it is there for scripts and other systems that want to send frames to a server.

**Request body `application/json`:**
```json
{
  "data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD..."
}
```

| Field | Type | Required | Description |
|-------|------|:--------:|-------------|
| `data` | `string` | ✓ | Base64 data URL (`data:image/jpeg;base64,...`) or raw base64 |

**Response `200 application/json`:**
```json
{
  "ear_left":    0.312,
  "ear_right":   0.298,
  "mar":         0.142,
  "pitch":      -2.4,
  "yaw":         5.1,
  "roll":        1.3,
  "perclos":     0.0,
  "confidence":  0.89,
  "face_detected": true,
  "num_faces":   1,
  "brightness":  118.4,
  "low_light":   false,
  "landmarks_available": true,
  "landmarks_left_eye":  [[0.41, 0.44], ...],
  "landmarks_right_eye": [[0.55, 0.44], ...]
}
```

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `ear_left` | `float` | 0-1 | Left Eye Aspect Ratio |
| `ear_right` | `float` | 0-1 | Right Eye Aspect Ratio |
| `mar` | `float` | 0-1 | Mouth Aspect Ratio |
| `pitch` | `float` | ±90° | Head tilt forward / backward |
| `yaw` | `float` | ±90° | Head turn left / right |
| `roll` | `float` | ±90° | Head tilt side-to-side |
| `perclos` | `float` | 0 | Always 0 for a single frame; the dashboard computes PERCLOS over a 30 s window |
| `confidence` | `float` | 0-1 | Tracking confidence: drops when the face is small, turned away or poorly lit |
| `face_detected` | `bool` | | False when no face was found; all metrics are then 0 |
| `num_faces` | `int` | 0-2 | Faces in the frame; metrics come from the largest |
| `brightness` | `float` | 0-255 | Mean frame brightness |
| `low_light` | `bool` | | True when brightness is below 40 |
| `landmarks_available` | `bool` | | False when MediaPipe is not installed on the server |
| `landmarks_left_eye`, `landmarks_right_eye` | `list` | 0-1 | Normalized eye points for the overlay (only when a face is found) |

**Error responses:**

| Status | Body | Cause |
|--------|------|-------|
| `400` | `{"error": "No image data provided"}` | Missing or empty `data` field |
| `400` | `{"error": "Failed to decode image"}` | Corrupt or unsupported image format |
| `500` | `{"error": "<message>"}` | Unhandled internal exception |

**cURL example:**
```bash
IMAGE_B64=$(base64 -w0 frame.jpg)
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d "{\"data\": \"data:image/jpeg;base64,${IMAGE_B64}\"}" \
  | python -m json.tool
```

**Python example:**
```python
import base64, requests

with open("frame.jpg", "rb") as fh:
    b64 = base64.b64encode(fh.read()).decode()

resp = requests.post(
    "http://localhost:5000/predict",
    json={"data": f"data:image/jpeg;base64,{b64}"},
    timeout=5,
)
m = resp.json()
print(f"EAR L/R: {m['ear_left']:.3f} / {m['ear_right']:.3f}")
print(f"Status: {'DROWSY' if m['perclos'] > 0.8 else 'ALERT'}")
```

---

## Model Architecture

**SimpleCNN**: a two-block convolutional network optimised for real-time CPU inference (~1.05 M parameters, ~4 MB on disk):

```
Input  (B, 3, 64, 64)   normalised RGB frame

  ┌── Conv2d(3 → 16, 3×3, pad=1) + ReLU + MaxPool2d(2) ──► (B, 16, 32, 32)
  ├── Conv2d(16 → 32, 3×3, pad=1) + ReLU + MaxPool2d(2) ─► (B, 32, 16, 16)
  │
  ├── Flatten ──────────────────────────────────────────── (B, 8192)
  ├── Linear(8192 → 128) + ReLU ────────────────────────── (B, 128)
  └── Linear(128 → 2)  ─────────────────────────────────── (B, 2)  logits

Output  argmax → class 0 (Alert) or 1 (Drowsy)
        softmax[:, 1] → drowsiness probability ∈ [0, 1]
```

| Layer | Output shape | Parameters |
|-------|-------------|------------|
| Conv2d 1 + MaxPool | (B, 16, 32, 32) | 448 |
| Conv2d 2 + MaxPool | (B, 32, 16, 16) | 4,640 |
| Linear 1 | (B, 128) | 1,048,704 |
| Linear 2 (head) | (B, 2) | 258 |
| **Total** | | **1,054,050** |

The model is intentionally compact to run in real-time alongside the MediaPipe graph on a single CPU core. Checkpoints are saved as `state_dict`-only (`best_model.pt`) and as full training snapshots (`checkpoint_epoch_NNN.pt`) for resumability.

---

## Datasets

### MRL Eye Dataset

~84,898 eye images (open / closed) across subjects, lighting conditions, and eye-wear.

**Expected directory layout:**
```
data/MRL/
├── s0001/
│   ├── open/
│   │   ├── 0001_0001_0_0_0_0_0_01.png
│   │   └── ...
│   └── closed/
│       └── ...
├── s0002/
│   └── ...
```

**Download:**
```bash
# Request the dataset at: http://mrl.cs.vsb.cz/eyedataset
# Once you have mrlEyes_2018_01.zip:
mkdir -p data/MRL
unzip mrlEyes_2018_01.zip -d data/MRL/
```

---

### CEW (Closed Eyes in the Wild)

2,423 face images, eyes open or closed, used for the [eye-state benchmark](#results). Free for research use from the [CEW page](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html) (Song et al., Pattern Recognition 2014). Download "facial images warped to 100x100" and unpack it so that `data/CEW/dataset_B_FacialImages/OpenFace` and `ClosedFace` exist.

---

### FairFace

108,501 face photos balanced across 7 race groups, with race, gender and age labels (CC BY 4.0), used for the [fairness check](#fairness-across-race-gender-and-age-fairface). From the [FairFace repository](https://github.com/joojs/fairface), download the "Padding=0.25" images and the validation labels, and place them so that `data/FairFace/val/` and `data/FairFace/fairface_label_val.csv` exist. Only the `val/` folder is used.

---

### NTHU Drowsy Driver Detection (NTHU-DDD)

Video sequences of drivers under varying conditions (glasses / no glasses, day / night).

**Expected directory layout:**
```
data/NTHU_DDD/
├── Training_Evaluation_Dataset/
│   ├── 001/
│   │   ├── glasses_night/
│   │   │   └── *.avi
│   │   └── noglasses_day/
│   │       └── *.avi
│   └── ...
└── Testing_Dataset/
    └── ...
```

**Access:** Submit a request at [NTHU DDD dataset page](http://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/). Extract to `data/NTHU_DDD/`.

---

### Custom data

Any class-labelled folder structure works:
```
data/custom/
├── alert/    ← images of alert drivers
└── drowsy/   ← images of drowsy drivers
```

Pass `--data-dir data/custom/` to `scripts/train.py`.

---

## Training

```bash
# 1. Prepare data (see Datasets above).
#    The script generates 1000 synthetic samples automatically if data-dir contains no images.

# 2. Review / adjust configs/default.yaml
#    (epochs, learning_rate, batch_size, thresholds, etc.)

# 3. Train
make train
# Equivalent:
python scripts/train.py \
  --config   configs/default.yaml \
  --data-dir data/ \
  --output-dir outputs/

# 4. Resume an interrupted run
make train-resume
# Equivalent:
python scripts/train.py \
  --config  configs/default.yaml \
  --resume  outputs/models/checkpoint_epoch_025.pt

# 5. Evaluate and generate plots
make evaluate
# Writes:
#   outputs/plots/confusion_matrix.png
#   outputs/plots/roc_curve.png
#   outputs/plots/metrics_summary.png
```

**Checkpoint strategy:**

| File | Saved | Contents |
|------|-------|----------|
| `outputs/models/best_model.pt` | Every time val loss improves | `state_dict` only |
| `outputs/models/checkpoint_epoch_NNN.pt` | Every `save_interval` epochs (default: 5) | Weights + optimizer state + epoch |

---

## Docker Deployment

### API only (default)

```bash
# Build image
make docker-build

# Start detached
docker-compose up -d

# Check health
curl http://localhost:5000/health

# Tail logs
docker-compose logs -f app
```

### With Nginx reverse proxy

```bash
docker-compose --profile with-nginx up -d
# API now available at http://localhost:80
```

### Environment configuration

```bash
cp .env.example .env
# Edit MODEL_PATH, PORT, LOG_LEVEL as needed, then:
docker-compose up -d
```

### Multi-stage build

| Stage | Base image | Purpose |
|-------|-----------|---------|
| `builder` | `python:3.11-slim` | Install all deps with build tools present |
| `runtime` | `python:3.11-slim` | Copy installed packages only, no compiler |

The `runtime` image runs as non-root user `appuser`, has no write access outside `outputs/`, and exposes `GET /health` as a Docker `HEALTHCHECK` probe (interval: 30 s, retries: 3).

### Approximate resource footprint

| Resource | Value |
|----------|-------|
| Image size (with OpenCV) | ~600 MB |
| RAM at idle | ~120 MB |
| RAM under load | ~250 MB |

---

## Development

```bash
# Run tests
make test

# Coverage report (HTML)
pytest --cov=src --cov-report=html tests/

# Lint: errors and fatals only
make lint

# Auto-format (isort + black)
make format
```

### Makefile reference

| Target | Action |
|--------|--------|
| `make train` | Train with `configs/default.yaml` |
| `make train-resume` | Resume from `outputs/models/best_model.pt` |
| `make evaluate` | Evaluate best model, generate plots |
| `make webcam` | Standalone OpenCV demo |
| `make serve` | Flask dev server on `:5000` |
| `make test` | Run pytest suite |
| `make test-cov` | Tests with HTML coverage report |
| `make lint` | Pylint: errors and fatals |
| `make format` | isort + black |
| `make docker-build` | Build Docker image |
| `make docker-up` | `docker-compose up --build` |
| `make clean` | Remove `__pycache__`, `.pytest_cache` etc. |
| `make clean-models` | Remove all checkpoint files |

---

## Related work

Eye Aspect Ratio comes from Soukupová and Čech, [Real-Time Eye Blink Detection using Facial Landmarks](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf) (2016), and became a popular starter project through a 2017 PyImageSearch tutorial. Most open-source versions are a single script with a fixed EAR threshold (often 0.25) and a fixed frame count, and few report results on a public dataset. This project differs in four ways: detection runs client-side in the browser, it calibrates the threshold to each user, it uses PERCLOS (the share of time the eyes are closed, a standard fatigue measure) and time-based microsleep and distraction alerts instead of frame counts, and it is benchmarked on CEW and checked for differences across race, gender and age on FairFace above. Calibrating EAR and MAR thresholds per driver is also the idea behind [Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification](https://arxiv.org/abs/2604.22479) (2026).

---

## License

MIT. See [LICENSE](LICENSE).

---

<div align="center">

Built by **Luis Heredia** · Data Science · Pitzer College
· [lheredia@students.pitzer.edu](mailto:lheredia@students.pitzer.edu)

</div>
