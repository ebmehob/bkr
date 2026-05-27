"""
YOLOv8 + ByteTrack wrapper.
Produces a list of TrackObject per frame.
"""

import numpy as np
from ultralytics import YOLO


class TrackObject:
    """Lightweight container for one tracked detection."""

    __slots__ = ("track_id", "tlbr", "score", "cls")

    def __init__(self, track_id: int, tlbr: np.ndarray,
                 score: float, cls: int):
        self.track_id = track_id
        self.tlbr     = tlbr      # [x1, y1, x2, y2]
        self.score    = score
        self.cls      = cls

    def __repr__(self) -> str:
        return (f"Track(id={self.track_id}, "
                f"bbox={self.tlbr.astype(int).tolist()}, "
                f"conf={self.score:.2f})")


class PersonTracker:
    """Wraps YOLOv8 + ByteTrack and returns TrackObject lists per frame."""

    PERSON_CLASS = 0   # COCO class 0 = person

    def __init__(self, model_path: str, conf: float, iou: float,
                 device: str, tracker_cfg: str):
        self.model       = YOLO(model_path)
        self.conf        = conf
        self.iou         = iou
        self.device      = device
        self.tracker_cfg = tracker_cfg

        print(f"[Tracker] model={model_path}  device={device}  "
              f"conf={conf}  iou={iou}")

    def predict(self, frame: np.ndarray) -> list[TrackObject]:
        """Run detection + tracking on one frame."""
        results = self.model.track(
            source  = frame,
            imgsz = (1280, 736),
            conf    = self.conf,
            iou     = self.iou,
            classes = [self.PERSON_CLASS],
            tracker = self.tracker_cfg,
            device  = self.device,
            persist = True,    # keep ByteTrack state between frames
            verbose = False,
        )

        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        if boxes.id is None:
            return []

        return [
            TrackObject(
                track_id = int(boxes.id[i].item()),
                tlbr     = boxes.xyxy[i].cpu().numpy(),
                score    = float(boxes.conf[i].item()),
                cls      = int(boxes.cls[i].item()),
            )
            for i in range(len(boxes))
        ]