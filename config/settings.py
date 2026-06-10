# ============================================================
# Configuration Settings
# ============================================================
from pathlib import Path
import torch
import yaml


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Project root — always BKR/ regardless of where Python is launched from
ROOT = Path(__file__).resolve().parent.parent


class Config:

    # ── Paths ──────────────────────────────────────────────────────────
    ROOT        = Path(__file__).resolve().parent.parent
    INPUT_DIR   = ROOT / "input"
    OUTPUT_DIR  = ROOT / "output"
    MODEL_PATH  = str(ROOT / "models" / "yolov8s.pt")      # yolov8n / s / m / l / x
    TRACKER_CFG = str(ROOT / "config" / "bytetrack.yaml")

    # ── Device ─────────────────────────────────────────────────────────
    DEVICE = _get_device()   # auto-detected: cuda → mps → cpu

    # ── Detection ──────────────────────────────────────────────────────
    CONFIDENCE      = 0.4
    IOU_THRESHOLD   = 0.4
    PERSON_CLASS_ID = 0      # COCO class 0 = person

    # ── Video ──────────────────────────────────────────────────────────
    FRAME_WIDTH  = 1280
    FRAME_HEIGHT = 720
    TARGET_FPS   = 30

    # ── Tracking ───────────────────────────────────────────────────────
    MIN_TRACK_DWELL_SEC = 1.0   # tracks shorter than this are ignored

    # ── Visualization ──────────────────────────────────────────────────
    TRAIL_LENGTH     = 40
    SHOW_LABELS      = True
    SHOW_CONFIDENCE  = True
    SHOW_TRAILS      = True
    SHOW_HEATMAP     = True
    SHOW_ZONES       = True
    SHOW_STATS       = True

    # ── Heatmap ────────────────────────────────────────────────────────
    HEATMAP_BLOB_FACTOR = 5     # radius = bbox_height / factor
    HEATMAP_MIN_RADIUS  = 8     # minimum blob radius in pixels
    HEATMAP_ALPHA       = 0.45  # overlay transparency  (0.0–1.0)

    # ── Alerts ─────────────────────────────────────────────────────────
    DWELL_ALERT_SECONDS = 40    # alert if person stays longer than N seconds
    MAX_PEOPLE_ALERT    = 20    # alert if occupancy exceeds N

    # ── Zones (normalised 0.0 – 1.0) ───────────────────────────────────
    # Rectangle shorthand : (x1, y1, x2, y2)
    # Polygon              : [(x, y), ...]

    # ZONES = {
    # "entrance exit": [(0.7732, 0.7014), (0.5906, 0.9653), (0.6315, 0.9944), (0.8866, 0.9931), (0.9197, 0.9014)],
    # "cash desk": [(0.137, 0.2833), (0.226, 0.6667), (0.3205, 0.5889), (0.2126, 0.2361)],
    # "central shelf": [(0.252, 0.2875), (0.5268, 0.8347), (0.7575, 0.5153), (0.415, 0.1625)],
    # "back zone": [(0.0071, 0.0194), (0.4591, 0.0097), (0.4567, 0.1514), (0.0362, 0.2639)],
    # "side shelf": [(0.4709, 0.0056), (0.4685, 0.1944), (0.9283, 0.7042), (0.9953, 0.2375)],
    # "left shelf": [(0.0031, 0.5583), (0.1496, 0.7917), (0.2929, 0.7736), (0.3567, 0.9361), (0.3512, 0.9889), (0.0055, 0.9792)],
    # }
    
    ZONES = {
    "entrance": [(0.7661, 0.5667), (0.9961, 0.7167), (0.9866, 0.9736), (0.5315, 0.9944), (0.526, 0.825)],
    "center": [(0.5236, 0.8208), (0.7646, 0.5597), (0.3787, 0.1556), (0.2535, 0.2778)],
    "cashdesk": [(0.1504, 0.2167), (0.2874, 0.7028), (0.4016, 0.5792), (0.2102, 0.1903)],
    "right shelf": [(0.9961, 0.7125), (0.7677, 0.5639), (0.3787, 0.1569), (0.4457, 0.0056), (0.9969, 0.2292)],
    "backzone": [(0.378, 0.1542), (0.4465, 0.0056), (0.0055, 0.0458), (0.037, 0.2194), (0.1504, 0.2167), (0.2126, 0.1972), (0.2535, 0.2778)],
    "leftshelf": [(0.4024, 0.5819), (0.5252, 0.8236), (0.5315, 0.9917), (0.0094, 0.9917), (0.0055, 0.6528), (0.1465, 0.6833), (0.174, 0.5972), (0.2496, 0.5806), (0.2858, 0.7042)],
    }

    # ── Tracker buffer (read from bytetrack.yaml) ─────────────────────
    @property
    def TRACK_BUFFER(self) -> int:
        try:
            with open(self.TRACKER_CFG) as f:
                return int(yaml.safe_load(f).get("track_buffer", 30))
        except Exception:
            return 30

    # ── Colour palette (BGR) ───────────────────────────────────────────
    COLOR_PALETTE = [
        (255,  56,  56), (255, 157,  51), (255, 221,  51),
        ( 51, 255, 255), ( 51, 153, 255), (153,  51, 255),
        (255,  51, 153), ( 51, 255, 153), (255, 255,  51),
        ( 56, 255,  56),
    ]