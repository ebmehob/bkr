# ============================================================
# Configuration Settings
# ============================================================
import torch

def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Config:
    # Model settings
    MODEL_PATH       = "models/yolov8s.pt"        # yolov8n/s/m/l/x.pt
    CONFIDENCE       = 0.4
    IOU_THRESHOLD    = 0.5
    PERSON_CLASS_ID  = 0                   # COCO class 0 = person
    DEVICE           = _get_device()       # "cuda" or "cpu"

    # Video / Camera settings
    SOURCE           = "input/videoplayback.mp4"                   # 0 = webcam | "path/to/video.mp4"
    OUTPUT_PATH      = "output.mp4"
    FRAME_WIDTH      = 1280
    FRAME_HEIGHT     = 720
    TARGET_FPS       = 30

    # ByteTrack settings
    TRACKER_CFG  = "bytetrack.yaml"
    MIN_TRACK_DWELL_SEC = 1.0

    # Visualization
    TRAIL_LENGTH     = 40
    SHOW_LABELS      = True
    SHOW_CONFIDENCE  = True
    SHOW_TRAILS      = True
    SHOW_HEATMAP     = True
    SHOW_ZONES       = True
    SHOW_STATS       = True

    # Analytics
    DWELL_ALERT_SECONDS  = 30             # Alert if person stays > N seconds
    MAX_PEOPLE_ALERT     = 50             # Alert if count exceeds N

    # Zone definitions (x1, y1, x2, y2) — normalized 0.0–1.0
    # ZONES = {
    #     "Entrance":   (0.00, 0.00, 0.20, 1.00),
    #     "Aisle_1":    (0.20, 0.00, 0.40, 1.00),
    #     "Aisle_2":    (0.40, 0.00, 0.60, 1.00),
    #     "Aisle_3":    (0.60, 0.00, 0.80, 1.00),
    #     "Checkout":   (0.80, 0.00, 1.00, 1.00),
    # }
    ZONES = {
    "entrance exit": [(0.7732, 0.7014), (0.5906, 0.9653), (0.6315, 0.9944), (0.8866, 0.9931), (0.9197, 0.9014)],
    "cash desk": [(0.137, 0.2833), (0.226, 0.6667), (0.3205, 0.5889), (0.2126, 0.2361)],
    "central shelf": [(0.252, 0.2875), (0.5268, 0.8347), (0.7575, 0.5153), (0.415, 0.1625)],
    "back zone": [(0.0071, 0.0194), (0.4591, 0.0097), (0.4567, 0.1514), (0.0362, 0.2639)],
    "side shelf": [(0.4709, 0.0056), (0.4685, 0.1944), (0.9283, 0.7042), (0.9953, 0.2375)],
    "left shelf": [(0.0031, 0.5583), (0.1496, 0.7917), (0.2929, 0.7736), (0.3567, 0.9361), (0.3512, 0.9889), (0.0055, 0.9792)],
    }

    # Colors (BGR)
    COLOR_PALETTE = [
        (255,  56,  56), (255, 157,  51), (255, 221,  51),
        ( 51, 255, 255), ( 51, 153, 255), (153,  51, 255),
        (255,  51, 153), ( 51, 255, 153), (255, 255,  51),
        ( 56, 255,  56),
    ]

    HEATMAP_BLOB_FACTOR = 5      # radius = bbox_height / factor
    HEATMAP_MIN_RADIUS  = 8      # мінімальний радіус у пікселях
    HEATMAP_ALPHA       = 0.45   # прозорість overlay