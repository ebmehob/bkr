"""
Zone management — polygon hit-testing and per-zone occupancy tracking.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field


@dataclass(eq=False)   # eq=False avoids numpy array comparison issues
class Zone:
    name:         str
    color:        tuple[int, int, int]
    poly_px:      np.ndarray              # shape (N, 2)  int32
    occupants:    int = 0
    total_visits: int = 0
    active_ids:   set[int] = field(default_factory=set, repr=False)
    _prev_ids:    set[int] = field(default_factory=set, init=False, repr=False)
    # Maps track id → frame number when it last left this zone.
    # Used to avoid re-counting the same person when the tracker briefly drops them.
    _left_frame:  dict     = field(default_factory=dict, init=False, repr=False)


class ZoneManager:

    # Named colors — matched by zone name, case-sensitive
    ZONE_COLORS: dict[str, tuple[int, int, int]] = {
        "Entrance":     (  0, 255,   0),
        "Aisle_1":      (255, 165,   0),
        "Aisle_2":      (  0, 165, 255),
        "Aisle_3":      (255,   0, 165),
        "Checkout":     (  0,   0, 255),
        "Produce":      (255, 255,   0),
        "Dairy":        (  0, 255, 255),
        "Bakery":       (255,   0, 255),
    }

    # Cycled through when a zone name has no entry in ZONE_COLORS
    DEFAULT_COLORS: list[tuple[int, int, int]] = [
        (100, 200, 100), (200, 100, 100), (100, 100, 200),
        (200, 200, 100), (100, 200, 200), (200, 100, 200),
    ]

    def __init__(self, zone_config: dict, frame_w: int, frame_h: int,
                 reentry_cooldown: int = 30):
        """
        zone_config accepts two formats per zone:

        Rectangle  →  (x1_norm, y1_norm, x2_norm, y2_norm)
        Polygon    →  [(x_norm, y_norm), ...]

        reentry_cooldown: frames a track must be absent from a zone before
        a re-entry is counted as a new visit. Should match track_buffer in
        bytetrack.yaml so brief tracker drops are not counted twice.
        """
        self.zones: dict[str, Zone] = {}
        self._color_idx = 0
        self._reentry_cooldown = reentry_cooldown
        self._frame = 0

        for name, shape in zone_config.items():
            color   = self._get_color(name)
            poly_px = self._to_pixel_poly(shape, frame_w, frame_h)
            self.zones[name] = Zone(name=name, color=color, poly_px=poly_px)

    # ── Initialisation helpers ────────────────────────────────────────

    def _get_color(self, name: str) -> tuple[int, int, int]:
        if name in self.ZONE_COLORS:
            return self.ZONE_COLORS[name]
        color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
        self._color_idx += 1
        return color

    @staticmethod
    def _to_pixel_poly(shape, fw: int, fh: int) -> np.ndarray:
        """Convert any zone format to a pixel polygon array of shape (N, 2) int32."""
        # Rectangle: (x1n, y1n, x2n, y2n) — four plain numbers
        if (
            isinstance(shape, (tuple, list))
            and len(shape) == 4
            and isinstance(shape[0], (int, float))
        ):
            x1n, y1n, x2n, y2n = shape
            pts = [(x1n, y1n), (x2n, y1n), (x2n, y2n), (x1n, y2n)]

        # Polygon: [(x1n, y1n), (x2n, y2n), ...]
        elif isinstance(shape, (tuple, list)):
            pts = shape

        else:
            raise ValueError(f"Unknown zone format: {shape!r}")

        return np.array(
            [[int(x * fw), int(y * fh)] for x, y in pts],
            dtype=np.int32,
        )

    # ── Per-frame update ──────────────────────────────────────────────

    def update(self, tracks: list) -> dict[str, list[int]]:
        """
        Assign each track to at most one zone (first polygon match wins).
        Returns mapping  zone_name → [track_ids currently inside].
        """
        self._frame += 1

        for zone in self.zones.values():
            zone.occupants = 0
            zone.active_ids.clear()

        zone_map: dict[str, list[int]] = {name: [] for name in self.zones}

        for track in tracks:
            tid = track.track_id
            bbox = track.tlbr
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)

            for name, zone in self.zones.items():
                inside = cv2.pointPolygonTest(
                    zone.poly_px, (float(cx), float(cy)), False
                )
                if inside >= 0:
                    zone.occupants += 1
                    zone.active_ids.add(tid)
                    zone_map[name].append(tid)

                    # Count as new visit only if the track wasn't here last frame
                    # AND has been absent long enough to rule out a tracker drop.
                    if tid not in zone._prev_ids:
                        last_left = zone._left_frame.get(tid, -(self._reentry_cooldown + 1))
                        if self._frame - last_left > self._reentry_cooldown:
                            zone.total_visits += 1

                    break  # one zone per person

        for zone in self.zones.values():
            # Record the frame each track left this zone
            for tid in zone._prev_ids - zone.active_ids:
                zone._left_frame[tid] = self._frame
            zone._prev_ids = set(zone.active_ids)

        return zone_map

    # ── Drawing ───────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray) -> np.ndarray:
        for zone in self.zones.values():
            pts = zone.poly_px.reshape((-1, 1, 2))

            # Semi-transparent fill — fresh overlay per zone to avoid bleed
            overlay = frame.copy()
            cv2.fillPoly(overlay, [zone.poly_px], zone.color)
            frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

            # Outline
            cv2.polylines(frame, [pts], isClosed=True,
                          color=zone.color, thickness=2, lineType=cv2.LINE_AA)

            # Label at centroid
            cx = int(zone.poly_px[:, 0].mean())
            cy = int(zone.poly_px[:, 1].mean())

            label       = f"{zone.name}: {zone.occupants}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            lx          = max(0, cx - tw // 2)

            cv2.rectangle(frame,
                          (lx - 3, cy - th - 6), (lx + tw + 3, cy + 4),
                          zone.color, -1)
            cv2.putText(frame, label, (lx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return frame