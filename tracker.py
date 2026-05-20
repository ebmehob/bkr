from ultralytics import YOLO
import numpy as np


class PersonTracker:
    """
    Wraps YOLOv8 + ByteTrack.
    Yields a list of Track objects on each frame.
    """

    def __init__(self, model_path: str,
                 conf: float,
                 iou: float,
                 device: str,
                 tracker_cfg: str = "bytetrack.yaml"):

        self.model       = YOLO(model_path)
        self.conf        = conf
        self.iou         = iou
        self.device      = device
        self.tracker_cfg = tracker_cfg
        self.PERSON_CLS  = 0

    # ------------------------------------------------------------------
    def predict(self, frame: np.ndarray) -> list:
        """
        Run detection + tracking on one frame.
        Returns list of ByteTrack track objects (with .track_id, .tlbr, .score).
        """
        results = self.model.track(
            source    = frame,
            conf      = self.conf,
            iou       = self.iou,
            classes   = [self.PERSON_CLS],
            tracker   = self.tracker_cfg,
            device    = self.device,
            persist   = True,           # keep track state between frames
            verbose   = False,
        )

        tracks = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            if boxes.id is not None:
                for i in range(len(boxes)):
                    track = TrackObject(
                        track_id = int(boxes.id[i].item()),
                        tlbr     = boxes.xyxy[i].cpu().numpy(),
                        score    = float(boxes.conf[i].item()),
                        cls      = int(boxes.cls[i].item()),
                    )
                    tracks.append(track)

        return tracks


class TrackObject:
    """Lightweight container for a tracked detection."""

    def __init__(self, track_id: int, tlbr: np.ndarray,
                 score: float, cls: int):
        self.track_id = track_id
        self.tlbr     = tlbr       # [x1, y1, x2, y2]
        self.score    = score
        self.cls      = cls

    def __repr__(self):
        return (f"Track(id={self.track_id}, "
                f"bbox={self.tlbr.astype(int)}, "
                f"conf={self.score:.2f})")