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
[![JavaScript](https://img.shields.io/badge/JavaScript-browser-F7DF1E?style=flat-square&logo=javascript&logoColor=black)](static/js)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097A7?style=flat-square&logo=google&logoColor=white)](https://mediapipe.dev)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)

[![Tests](https://github.com/Luis-Heredia-Vasquez/driver-alertness-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Luis-Heredia-Vasquez/driver-alertness-detection/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-All%20rights%20reserved-lightgrey?style=flat-square)](LICENSE)

**[Live demo](https://driver-alertness-detection.vercel.app/)**

![The dashboard going from calibrating to normal, eyes-closed alert, microsleep and drowsy](docs/demo.gif)

[Quick Start](#quick-start) · [Results](#results) · [API Reference](#api-reference) · [Docker](#docker-deployment)

</div>

---

## Overview

Driver Alertness Detection watches a driver through a webcam and raises an alert when the eyes stay closed, the driver yawns or looks away. It tracks Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), PERCLOS, and 3-axis head pose from **MediaPipe** face landmarks.

The live dashboard runs face tracking in the browser with the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js) (WebAssembly, GPU when available). Frames are not sent to the server. The Python version of the same measurements (`src/preprocessing/landmark_extractor.py`) is kept for the benchmarks and the REST API, and a test checks that both versions compute the same numbers.

**Key capabilities**

- Browser dashboard that runs face tracking locally and shows live EAR / MAR / PERCLOS with colour-coded alert status
- Per-user calibration: the first 3 seconds learn your open-eye EAR and head pose, meant to reduce false alarms for people with glasses or narrow eyes (not yet measured on video)
- Time-based alerts: eyes closed > 0.5 s, microsleep > 1.5 s, PERCLOS over 20% of the last 30 s, long yawns, looking away or leaving the frame for 2 s, looking down (e.g. at a phone) for 2 s
- Head nods: the head dropping 20 degrees below the calibrated pose and coming back within 1.5 s. One nod is a drowsy warning, two in a minute an alert
- Blink rate and slow blinks (300 to 500 ms) over the last minute
- Fatigue score from 0 to 100 that combines PERCLOS (30%), nods (20%), yawns (15%), long eye closures and microsleeps (15%), blink rate (10%) and slow blinks (10%) over the last 5 minutes, smoothed over about 10 s; 60 or more is reported as drowsy
- Session report when you press Stop: summary, fatigue timeline with each warning, CSV download and a print view for saving as PDF
- Suggested action when fatigue builds up: plan a break (moderate) or stop and rest (high score or any microsleep)
- "This alert was wrong" button. A dispute only adds a flag: the warning stays in the report and CSV, its events still count in the fatigue score, and microsleeps cannot be disputed
- Share report: the phone's share sheet (CSV plus a text summary) or an email draft. Nothing is sent unless the driver chooses to
- First-run guide (camera placement, calibration, what each warning means) and a disclaimer that this is not a certified safety device
- Driving mode for a phone on a dashboard mount: full screen, only the video and status, a full-screen warning, vibration on alerts, and the screen kept on with the Wake Lock API
- Audio alerts made with the Web Audio API (chime, beep, and an alarm that speeds up), with a mute toggle
- Handles edge cases: no face, several faces (tracks the closest), low light, low tracking confidence, camera denied or busy, hidden tab, face model failing to load
- Optional REST API endpoint (`POST /predict`) running the Python version, for per-frame integration into dashcam systems or vehicle telemetry pipelines
- Docker image (used by the Hugging Face Space): non-root, built-in `/health` probe
- Python tests (pytest) and JavaScript tests (Node), both run by GitHub Actions on every push, including a JS/Python parity test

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
| `static/js/dashboard.js` | Camera, drawing, charts, session statistics |

**Python version (benchmarks and API)**

```mermaid
flowchart LR
    A([Image or frame]) --> B[MediaPipe FaceMesh\n468 landmarks]
    B --> C[landmark_extractor.py\nEAR · MAR · head pose · confidence]
    C --> D[Benchmarks on CEW and FairFace]
    C --> E[Flask POST /predict]
```

The same EAR, MAR, brightness and confidence formulas as the browser, so the benchmark results describe what the live demo computes (see [Keeping the browser and Python versions in sync](#keeping-the-browser-and-python-versions-in-sync)).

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

**What this shows.** A single geometric rule with no training reaches 95.5%, close to trained CNNs on the same dataset (for example 97.9% reported by [Kayadibi et al., 2022](https://link.springer.com/article/10.1007/s44196-022-00108-2) on CEW eye crops). The images it gets wrong are mostly big smiles and squints, narrow eyes and glasses (open eyes called closed), and people looking down or wearing heavy eye makeup (closed eyes called open). Those are exactly the cases the dashboard's per-user calibration is for, since it sets the threshold to 70% of each driver's own open-eye EAR instead of one value for everybody. CEW has one photo per person, so this benchmark cannot measure the gain from calibration, and it scores single frames, not the time-based alerts (PERCLOS, microsleep). The common 0.25 threshold from many tutorials only reaches 85.2% here; the dashboard uses 0.18 until a driver is calibrated (`defaultEarThreshold` in `static/js/alert_logic.js`).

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

### Keeping the browser and Python versions in sync

The formulas exist twice, in `static/js/face_metrics.js` and `src/preprocessing/landmark_extractor.py`, so the CEW and FairFace results below describe what the browser computes. `scripts/make_parity_fixtures.py` runs a set of inputs through the Python code (eye and mouth point sets, rotation matrices, pixel blocks, and whole faces built from a real Face Landmarker result: eyes open, half closed and closed, yawning, far away in the dark, two faces, head turned) and saves inputs and results to `tests/fixtures/face_metrics_parity.json`. `tests/test_face_metrics_parity.py` checks the Python code still gives those numbers and `tests/js/face_metrics.test.js` checks the JavaScript gives the same ones (to 1e-9; confidence and brightness exactly).

One difference is by design: head pose. The browser reads it from Face Landmarker's facial transformation matrix (MediaPipe's own 3D face fit), while the Python version, built on the older FaceMesh API, fits six points with `cv2.solvePnP`. Both are converted to pitch, yaw and roll with the same function and sign convention, which the parity test covers. On the same face the two can differ by several degrees (the six point fit is rougher), which matters little because the alerts compare head pose to each user's own calibrated pose.

### Night driving

The page warns when the image is dark (mean brightness below 40 of 255) and tracking confidence drops with brightness, reaching 0 below 25. The eye rules skip low-confidence frames, so in a very dark cabin the page stops judging the eyes instead of raising false alarms. In a test with a photo dimmed to a mean brightness of 10, Face Landmarker still found the face, so brightening frames in software did not help and is not included; noise and motion blur in real night footage are the bigger problem. A dim cabin light helps, and an infrared (IR) webcam with its own IR light should work, since Face Landmarker also found the face in a dark, noisy grayscale version of the same photo.

---

## Quick Start

The easiest way to try it is the [live demo](https://driver-alertness-detection.vercel.app/). To run it locally:

```bash
git clone https://github.com/Luis-Heredia-Vasquez/driver-alertness-detection.git
cd driver-alertness-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make serve                         # http://localhost:5000
```

Open the page and allow the camera to see a preview, then press **Start Monitoring**. Nothing is analysed until you press Start. The face model (about 4 MB) is downloaded once from Google's CDN and cached by the browser. Cameras need a secure page, so use `localhost` or HTTPS.

The page does not need the Python server. `scripts/build_static.sh` (or `make static`) copies `templates/index.html` and `static/` into `_site/`, and `vercel.json` uses it to deploy the same page on Vercel on every push to `main`. The Flask server is used by the Hugging Face Space and for the `/predict` API.

---

## Project Structure

```
driver-alertness-detection/
├── static/js/
│   ├── face_tracker.js            # MediaPipe Face Landmarker in the browser
│   ├── face_metrics.js            # EAR, MAR, head pose, confidence (port of landmark_extractor.py)
│   ├── alert_logic.js             # Calibration, PERCLOS, blinks, nods, fatigue score and alert rules
│   ├── session_report.js          # End-of-session report, CSV and shared summary
│   ├── alert_sound.js             # Web Audio alerts
│   └── dashboard.js               # Camera, drawing, charts, guide, driving mode
├── static/css/style.css
├── templates/index.html           # The page
│
├── src/
│   ├── api/app.py                 # Flask: serves the page, /health and POST /predict
│   ├── preprocessing/
│   │   └── landmark_extractor.py  # Python EAR, MAR, head pose, brightness, confidence
│   └── utils/
│       ├── benchmark.py           # Accuracy, ROC AUC and threshold helpers for the benchmarks
│       └── logger.py
│
├── scripts/
│   ├── benchmark_cew.py           # EAR eye-state benchmark on CEW
│   ├── benchmark_fairface.py      # EAR differences across race, gender and age (FairFace)
│   ├── make_parity_fixtures.py    # Builds the JS/Python parity test data
│   └── build_static.sh            # Static build for Vercel
├── results/                       # Benchmark outputs (CEW, FairFace)
│
├── tests/
│   ├── js/                        # Node tests for the browser code
│   ├── fixtures/                  # JS/Python parity data
│   └── test_*.py                  # pytest
│
├── .github/workflows/tests.yml    # Runs both test suites on every push
├── Dockerfile                     # python:3.11-slim, non-root, used by the Hugging Face Space
├── docker-compose.yml
├── vercel.json
├── Makefile
└── requirements.txt               # requirements-dev.txt adds pytest
```

---

## Configuration

The live thresholds are in `DEFAULT_CONFIG` at the top of [`static/js/alert_logic.js`](static/js/alert_logic.js): calibration time, the closed-eye ratio (70% of the driver's own open-eye EAR, kept between 0.12 and 0.22), how long the eyes must be closed for an alert (0.5 s) or a microsleep (1.5 s), the PERCLOS window and limit, yawn, look-away, look-down and nod limits, and the fatigue score settings. Change them there and reload the page.

The Python server reads one setting from the environment, `PORT` (default 5000), see `.env.example`.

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
print(f"Tracking confidence: {m['confidence']:.2f}")
```

---

## Datasets

The datasets are not included; download them to reproduce the benchmarks.

### CEW (Closed Eyes in the Wild)

2,423 face images, eyes open or closed, used for the [eye-state benchmark](#results). Free for research use from the [CEW page](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html) (Song et al., Pattern Recognition 2014). Download "facial images warped to 100x100" and unpack it so that `data/CEW/dataset_B_FacialImages/OpenFace` and `ClosedFace` exist.

---

### FairFace

108,501 face photos balanced across 7 race groups, with race, gender and age labels (CC BY 4.0), used for the [fairness check](#fairness-across-race-gender-and-age-fairface). From the [FairFace repository](https://github.com/joojs/fairface), download the "Padding=0.25" images and the validation labels, and place them so that `data/FairFace/val/` and `data/FairFace/fairface_label_val.csv` exist. Only the `val/` folder is used.

---

## Docker Deployment

The Dockerfile builds the image the Hugging Face Space runs: Flask under gunicorn on port 7860, as a non-root user, with `GET /health` as the Docker health check.

```bash
docker compose up --build          # http://localhost:5000
```

---

## Development

```bash
make test        # Python tests
make test-js     # JavaScript tests (needs Node.js 18+)
make static      # build _site/ like Vercel does
```

GitHub Actions runs both suites on every push and pull request (`.github/workflows/tests.yml`).

---

## Related work

Eye Aspect Ratio comes from Soukupová and Čech, [Real-Time Eye Blink Detection using Facial Landmarks](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf) (2016), and became a popular starter project through a 2017 PyImageSearch tutorial. Most open-source versions are a single script with a fixed EAR threshold (often 0.25) and a fixed frame count, and few report results on a public dataset. This project differs in four ways: detection runs client-side in the browser, it calibrates the threshold to each user, it uses PERCLOS (the share of time the eyes are closed, a standard fatigue measure) and time-based microsleep and distraction alerts instead of frame counts, and it is benchmarked on CEW and checked for differences across race, gender and age on FairFace above. Calibrating EAR and MAR thresholds per driver is also the idea behind [Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification](https://arxiv.org/abs/2604.22479) (2026).

---

## License

All rights reserved. You can read the code and try the demo, but you may not copy, modify or reuse it without permission. See [LICENSE](LICENSE).

---

<div align="center">

Built by **Luis Heredia** · Data Science · Pitzer College
· [lheredia@students.pitzer.edu](mailto:lheredia@students.pitzer.edu)

</div>
