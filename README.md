# 🎥 Supermarket Tracker

Real-time people tracking and zone-based analytics for retail environments.
Built with YOLOv8 object detection and ByteTrack multi-object tracking,
served through a live web dashboard.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-purple)

---

## What it does

- Detects and tracks every person in a video or webcam feed
- Assigns each person a unique ID and follows them across frames
- Maps each person to configurable store zones in real time
- Generates a heatmap showing where people spend the most time
- Records dwell times, zone transitions, and occupancy over time
- Streams everything to a live web dashboard with no page reloads

---

## Dashboard

The web UI is served at `http://localhost:5001` and updates every second.

```
┌─────────────────────────────────────────────────────────────┐
│  🎥 Supermarket Tracker          [● LIVE]   videoname.mp4   │
├──────────────────────────────────┬──────────────────────────┤
│                                  │  Live Metrics            │
│                                  │  ┌──────┬──────┐         │
│                                  │  │  4   │  17  │         │
│        Live video stream         │  │People│Unique│         │
│        with bounding boxes,      │  ├──────┼──────┤         │
│        track IDs, zone           │  │ 1823 │ 28.4 │         │
│        overlays, heatmap         │  │Frame │ FPS  │         │
│                                  │  └──────┴──────┘         │
│                                  │  [occupancy sparkline]   │
│                                  ├──────────────────────────┤
│                                  │  📂 Video Source         │
│                                  │  Zone Activity           │
│                                  │  📊 Session Summary      │
│                                  │  ⏱ Zone Dwell Times      │
│                                  │  🔀 Zone Flow            │
│                                  │  ⚠ Alerts                │
├──────────────────────────────────┴──────────────────────────┤
│  ▶ Start  ■ Stop  👁 Preview  |  🌡 Heatmap  📐 Zones  |     │
│  📸 Snapshot  ⬇ CSV  ⬇ Heatmap  ⬇ Timeline                │
└─────────────────────────────────────────────────────────────┘
```

---

## Tech stack

| Component   | Library                       |
|-------------|-------------------------------|
| Detection   | YOLOv8 — `ultralytics`        |
| Tracking    | ByteTrack — built into YOLO   |
| Backend     | Flask                         |
| Video       | OpenCV                        |
| Numerics    | NumPy                         |
| Acceleration| PyTorch (CUDA / MPS / CPU)    |

---

## Project structure

```
BKR/
├── core/
│   ├── analytics.py          # per-track stats, heatmap, zone dwell
│   ├── tracker.py            # YOLOv8 + ByteTrack wrapper
│   ├── visualizer.py         # bounding boxes, labels, overlays
│   └── zones.py              # polygon zone manager
│
├── config/
│   ├── settings.py           # all tuneable parameters
│   ├── zones_config.py       # zone definitions (normalised coords)
│   └── bytetrack.yaml        # ByteTrack tracker config
│
├── static/
│   ├── css/style.css
│   └── js/app.js
│
├── templates/
│   └── index.html
│
├── scripts/
│   ├── main.py               # CLI runner (no web UI)
│   └── zone_configurator.py  # interactive zone drawing tool
│
├── input/                    # drop video files here
│   └── .gitkeep
│
├── models/                   # YOLOv8 weights (auto-downloaded)
│   └── .gitkeep
│
├── output/                   # one folder per session, auto-created
│   └── .gitkeep
│
├── app.py                    # Flask entry point
├── requirements.txt
├── environment.yml
├── .gitignore
└── README.md
```

---

## Prerequisites

- Python **3.10 – 3.12**
- One of: **Anaconda / Miniconda** (recommended) or plain Python with pip
- A video file or a connected webcam
- Internet access on first run (model weights are downloaded automatically)

---

## Installation

### Option A — conda (recommended)

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd BKR

# 2. Create the environment
conda env create -f environment.yml

# 3. Activate it
conda activate bkr

# 4. Install PyTorch for your platform (see PyTorch installation section below)

# 5. Done — run the app
python app.py
```

### Option B — pip + venv

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd BKR

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install PyTorch for your platform (see PyTorch installation section below)

# 5. Done — run the app
python app.py
```

---

## PyTorch installation

PyTorch must be installed separately because the correct package depends on
your hardware. The app auto-detects the best available device at startup —
you only need to install the right build once.

### macOS — Apple Silicon (M1 / M2 / M3)

MPS acceleration is included in the standard wheel.

```bash
pip install torch torchvision
```

### macOS — Intel

CPU only. Same command:

```bash
pip install torch torchvision
```

### Linux / Windows — NVIDIA GPU

Replace `cu121` with your CUDA version (`cu118`, `cu121`, `cu124`, ...).
Check your CUDA version with `nvidia-smi`.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Linux / Windows — CPU only

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Verify installation

```python
import torch
print(torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("MPS: ", torch.backends.mps.is_available())
```

The app selects the device automatically — you never need to set it manually:

```
CUDA available  →  runs on NVIDIA GPU
MPS available   →  runs on Apple Silicon GPU
neither         →  runs on CPU
```

---

## Model weights

Weights are **not stored in this repository**. On first run the app downloads
them automatically via the `ultralytics` library and caches them locally.

| Model        | Size  | Speed | Accuracy |
|--------------|-------|-------|----------|
| `yolov8n.pt` | 6 MB  | ████░ | ██░░░    |
| `yolov8s.pt` | 22 MB | ███░░ | ███░░    |
| `yolov8m.pt` | 52 MB | ██░░░ | ████░    |

Change the model in `config/settings.py`:

```python
MODEL_PATH = "yolov8n.pt"   # fast, less accurate
MODEL_PATH = "yolov8s.pt"   # balanced
MODEL_PATH = "yolov8m.pt"   # slower, more accurate
```

If you are offline, download weights manually and place them in `models/`:

- [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt)
- [yolov8s.pt](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt)
- [yolov8m.pt](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt)

Then set the full path in `config/settings.py`:

```python
MODEL_PATH = "models/yolov8n.pt"
```

---

## Running the app

```bash
python app.py
```

Open **http://localhost:5001** in your browser.

### CLI runner (no web UI)

Process a file directly and save outputs without starting Flask:

```bash
python scripts/main.py --source input/videoplayback.mp4
python scripts/main.py --source 0                        # webcam index 0
```

---

## Usage

### 1. Select a source

- Video files placed in `input/` appear automatically in the source panel
- Webcams are detected and listed
- Upload a file by dragging it onto the upload area
- Click any source to select it — a live preview starts automatically

### 2. Start tracking

Click **▶ Start**. The tracker initialises, then the annotated stream appears.

### 3. Controls

| Control        | Action                                          |
|----------------|-------------------------------------------------|
| **■ Stop**     | Stop tracking and save all outputs              |
| **🌡 Heatmap** | Toggle heatmap overlay on the stream            |
| **📐 Zones**   | Toggle zone polygon overlay                     |
| **📸 Snapshot**| Save the current frame as a JPEG                |
| **⬇ CSV**      | Download per-track analytics                    |
| **⬇ Heatmap**  | Download heatmap image                          |
| **⬇ Timeline** | Download occupancy-over-time CSV                |

### 4. Stop

Click **■ Stop** or let the video finish. All output files are saved to a
timestamped folder inside `output/`. Preview resumes automatically.

---

## Configuration

All settings live in `config/settings.py`.

```python
class Config:
    # Model
    MODEL_PATH    = "yolov8n.pt"  # yolov8n / yolov8s / yolov8m
    CONFIDENCE    = 0.35          # detection confidence threshold (0–1)
    IOU_THRESHOLD = 0.45          # NMS IoU threshold              (0–1)

    # Device — set automatically, override here if needed
    # DEVICE = "cuda" / "mps" / "cpu"

    # Alerts
    DWELL_ALERT_SECONDS = 30      # alert when person stays > N seconds
    MAX_PEOPLE_ALERT    = 50      # alert when more than N people in frame

    # Heatmap appearance
    HEATMAP_BLOB_FACTOR = 5       # larger = wider blobs
    HEATMAP_MIN_RADIUS  = 8       # minimum blob radius in pixels

    # Analytics
    MIN_TRACK_DWELL_SEC = 1.0     # ignore tracks shorter than N seconds
```

---

## Zone configuration

Zones are defined in `config/zones_config.py` as normalised coordinates
(0.0 – 1.0), so they work at any resolution.

### Rectangle format

```python
ZONES = {
    "Entrance": (0.0, 0.0, 0.2, 0.15),   # (x1, y1, x2, y2) normalised
}
```

### Polygon format

```python
ZONES = {
    "Produce": [
        (0.05, 0.10),
        (0.30, 0.10),
        (0.30, 0.55),
        (0.05, 0.55),
    ],
}
```

### Interactive zone drawing tool

If you do not know the coordinates, use the visual configurator:

```bash
python scripts/zone_configurator.py
```

Click to place polygon points on the video frame, press `S` to save,
`Q` to quit. Coordinates are printed ready to paste into `zones_config.py`.

---

## Output files

Every session creates a timestamped folder: `output/YYYY-MM-DD_HH-MM-SS/`

```
output/2026-05-21_13-52-01/
├── annotated.mp4         full video with bounding boxes and overlays
├── analytics.csv         per-person summary
├── timeline.csv          occupancy count sampled every 15 frames
├── summary.json          aggregate statistics
├── heatmap_clean.png     JET colourmap on black background
├── heatmap_overlay.png   heatmap blended over the last video frame
├── heatmap_raw.png       single-channel greyscale for post-processing
└── snapshot_*.jpg        manual snapshots if any were taken
```

### analytics.csv

One row per tracked person. Tracks shorter than `MIN_TRACK_DWELL_SEC`
are excluded as ghost detections.

```
track_id, dwell_sec, path_px, zone_history
1,        15.6,      936.9,   Entrance -> Aisle_1 -> Checkout
2,        22.9,      774.1,   Produce -> Dairy
3,        8.3,       1010.6,  Entrance -> Aisle_2 -> Aisle_3
```

| Column         | Description                               |
|----------------|-------------------------------------------|
| `track_id`     | Unique ID assigned by ByteTrack           |
| `dwell_sec`    | Total seconds the person was visible      |
| `path_px`      | Total distance walked in pixels           |
| `zone_history` | Ordered list of zones visited             |

### timeline.csv

Occupancy sampled every 15 frames. Used to plot foot traffic over time.

```
frame, elapsed_sec, people_count
0,     0.0,         2
15,    0.5,         3
30,    1.0,         3
```

### summary.json

Pre-computed aggregate statistics, useful for reports and further analysis.

```json
{
  "peak_occupancy":  { "count": 8, "elapsed_sec": 142.5 },
  "avg_occupancy":   3.2,
  "zone_dwell": {
    "Aisle_1": { "avg": 18.4, "median": 16.1, "max": 54.2, "visits": 23 },
    "Produce": { "avg": 12.7, "median": 11.0, "max": 38.9, "visits": 15 }
  },
  "zone_conversion": {
    "Aisle_1": 82.1,
    "Produce": 53.6
  },
  "top_transitions": {
    "Entrance -> Aisle_1": 18,
    "Aisle_1 -> Checkout": 12
  }
}
```

---

## Sidebar panels

| Panel               | Updates   | Description                                    |
|---------------------|-----------|------------------------------------------------|
| Live Metrics        | every 1 s | People now, unique total, frames, FPS          |
| Occupancy chart     | every 1 s | Sparkline of people count over time            |
| Video Source        | manual    | File list, webcam list, upload area            |
| Zone Activity       | every 1 s | Current occupants and total visits per zone    |
| Session Summary     | every 3 s | Peak and average occupancy                     |
| Zone Dwell Times    | every 3 s | Avg / max dwell and visit count per zone       |
| Zone Flow           | every 3 s | Most common zone-to-zone transitions           |
| Alerts              | every 1 s | Capacity warnings and long-dwell alerts        |

---

## Troubleshooting

### Camera or video not opening

```
[ERROR] Cannot open: input/video.mp4
```

- Check the file path is correct and the file is not corrupted
- For webcams try index `0`, `1`, `2` — macOS sometimes uses index `1`
  when a virtual camera is installed

### Low FPS

- Switch to a smaller model: `yolov8n.pt`
- Increase the confidence threshold to reduce detections: `CONFIDENCE = 0.50`
- Confirm the correct device is selected — check the startup log for
  `[Tracker] device: cpu / mps / cuda`

### MPS errors on Apple Silicon

Some PyTorch operations fall back to CPU silently on MPS. If you see
MPS-related errors, force CPU in `config/settings.py`:

```python
DEVICE = "cpu"
```

### Port already in use

```
OSError: [Errno 48] Address already in use
```

Change the port at the bottom of `app.py`:

```python
app.run(host="0.0.0.0", port=5002)
```

Or free the port:

```bash
lsof -ti:5001 | xargs kill    # macOS / Linux
```

### Zones appear in wrong position

Zone coordinates were defined at a different resolution than the current
video. Re-run the configurator on your actual footage:

```bash
python scripts/zone_configurator.py
```

---

## Adding a new zone

1. Open `config/zones_config.py` and add an entry:

```python
ZONES = {
    ...
    "Freezer": [
        (0.70, 0.60),
        (0.95, 0.60),
        (0.95, 0.95),
        (0.70, 0.95),
    ],
}
```

2. Optionally assign a colour in `core/zones.py` under `ZONE_COLORS`
   (BGR format):

```python
ZONE_COLORS = {
    ...
    "Freezer": (173, 216, 230),
}
```

3. Restart the app.

---

## Requirements

```
flask>=3.0
opencv-python>=4.9
numpy>=1.26
ultralytics>=8.2
lap>=0.5.12

# PyTorch: install separately — see PyTorch installation section above
```

---

## Quick start

```bash
git clone <repo-url> && cd BKR
conda env create -f environment.yml && conda activate bkr
python -m pip install torch torchvision          # macOS — adjust for your platform
python app.py                          # open http://localhost:5001
```