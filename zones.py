import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Zone:
    name:      str
    color:     Tuple[int, int, int]
    poly_px:   np.ndarray          # shape (N,2) int32 — пікселі
    occupants:    int = 0
    total_visits: int = 0
    active_ids:   set = field(default_factory=set)
    _prev_ids:     set = field(default_factory=set)   # ← додати



class ZoneManager:
    ZONE_COLORS = {
        "Entrance": (0, 255, 0),   "Aisle_1":  (255, 165, 0),
        "Aisle_2":  (0, 165, 255), "Aisle_3":  (255, 0, 165),
        "Checkout": (0, 0, 255),   "Produce":  (255, 255, 0),
        "Dairy":    (0, 255, 255), "Bakery":   (255, 0, 255),
    }
    DEFAULT_COLORS = [
        (100, 200, 100), (200, 100, 100), (100, 100, 200),
        (200, 200, 100), (100, 200, 200), (200, 100, 200),
    ]

    def __init__(self, zone_config: dict, frame_w: int, frame_h: int):
        """
        zone_config — словник двох можливих форматів:

        Прямокутник (старий формат):
            "Entrance": (x1_norm, y1_norm, x2_norm, y2_norm)

        Полігон (новий формат):
            "Entrance": [(x1_norm,y1_norm), (x2_norm,y2_norm), ...]
        """
        self.zones: Dict[str, Zone] = {}
        self._color_idx = 0

        for name, shape in zone_config.items():
            color   = self._get_color(name)
            poly_px = self._to_pixel_poly(shape, frame_w, frame_h)
            self.zones[name] = Zone(name=name, color=color, poly_px=poly_px)

    # ── Ініціалізація ──────────────────────────────────────────────────────────

    def _get_color(self, name: str) -> Tuple[int, int, int]:
        if name in self.ZONE_COLORS:
            return self.ZONE_COLORS[name]
        color = self.DEFAULT_COLORS[self._color_idx % len(self.DEFAULT_COLORS)]
        self._color_idx += 1
        return color

    @staticmethod
    def _to_pixel_poly(shape, fw: int, fh: int) -> np.ndarray:
        """Конвертує будь-який формат зони у масив пікселів (N,2) int32."""

        # Прямокутник: (x1n, y1n, x2n, y2n)
        if (isinstance(shape, (tuple, list))
                and len(shape) == 4
                and not isinstance(shape[0], (tuple, list))):
            x1n, y1n, x2n, y2n = shape
            pts = [
                (x1n, y1n), (x2n, y1n),
                (x2n, y2n), (x1n, y2n),
            ]

        # Полігон: [(x1n,y1n), (x2n,y2n), ...]
        elif isinstance(shape, (tuple, list)):
            pts = shape

        else:
            raise ValueError(f"Unknown zone format: {shape}")

        return np.array(
            [[int(x * fw), int(y * fh)] for x, y in pts],
            dtype=np.int32,
        )

    # ── Оновлення кожного кадру ────────────────────────────────────────────────

    def update(self, tracks: list) -> Dict[str, List[int]]:
        # Скидаємо поточну зайнятість
        for z in self.zones.values():
            z.occupants  = 0
            z.active_ids.clear()

        zone_map = {name: [] for name in self.zones}

        for track in tracks:
            tid  = track.track_id
            bbox = track.tlbr
            cx   = int((bbox[0] + bbox[2]) / 2)
            cy   = int(bbox[3])          # нижній центр

            for name, zone in self.zones.items():
                result = cv2.pointPolygonTest(zone.poly_px, (float(cx), float(cy)), False)
                if result >= 0:
                    zone.occupants  += 1
                    zone.active_ids.add(tid)
                    zone_map[name].append(tid)

                    # ▼ ЦЕЙ РЯДОК БУВ ВІДСУТНІЙ — лічильник ніколи не рахувався
                    if tid not in zone._prev_ids:
                        zone.total_visits += 1

                    break

        # Зберігаємо поточні id для порівняння на наступному кадрі
        for zone in self.zones.values():
            zone._prev_ids = set(zone.active_ids)

        return zone_map

    # ── Візуалізація ───────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray) -> np.ndarray:
        overlay = frame.copy()

        for zone in self.zones.values():
            pts = zone.poly_px.reshape((-1, 1, 2))

            # Напівпрозора заливка
            cv2.fillPoly(overlay, [zone.poly_px], zone.color)
            frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

            # Контур
            cv2.polylines(frame, [pts], isClosed=True,
                          color=zone.color, thickness=2, lineType=cv2.LINE_AA)

            # Центроїд для мітки
            cx = int(zone.poly_px[:, 0].mean())
            cy = int(zone.poly_px[:, 1].mean())

            label = f"{zone.name}: {zone.occupants}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            lx = max(0, cx - tw // 2)
            ly = cy

            cv2.rectangle(frame,
                          (lx - 3, ly - th - 6),
                          (lx + tw + 3, ly + 4),
                          zone.color, -1)
            cv2.putText(frame, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return frame