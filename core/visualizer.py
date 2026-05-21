import cv2
import numpy as np
from typing import Dict, List, Tuple
from collections import deque
from config.settings import Config
from core.analytics import Analytics


class Visualizer:
    """Handles all drawing and on-screen information."""

    def __init__(self, config: Config):
        self.cfg    = config
        self.trails: Dict[int, deque] = {}
        self.colors: Dict[int, Tuple[int, int, int]] = {}

    # ------------------------------------------------------------------
    def _get_color(self, tid: int) -> Tuple[int, int, int]:
        if tid not in self.colors:
            self.colors[tid] = self.cfg.COLOR_PALETTE[
                tid % len(self.cfg.COLOR_PALETTE)
            ]
        return self.colors[tid]

    # ------------------------------------------------------------------
    def _update_trail(self, tid: int, cx: int, cy: int):
        if tid not in self.trails:
            self.trails[tid] = deque(maxlen=self.cfg.TRAIL_LENGTH)
        self.trails[tid].append((cx, cy))

    # ------------------------------------------------------------------
    def draw_tracks(self, frame: np.ndarray,
                    tracks: list,
                    analytics: Analytics) -> np.ndarray:

        for track in tracks:
            tid  = int(track.track_id)
            bbox = track.tlbr
            conf = track.score if hasattr(track, "score") else 0.0

            x1, y1, x2, y2 = map(int, bbox)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            color = self._get_color(tid)

            # Trail
            self._update_trail(tid, cx, cy)
            if self.cfg.SHOW_TRAILS:
                self._draw_trail(frame, tid, color)

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Corner accents
            self._draw_corners(frame, x1, y1, x2, y2, color)

            # Label
            if self.cfg.SHOW_LABELS:
                dwell = analytics.get_dwell_time(tid)
                label_parts = [f"ID:{tid}"]
                if self.cfg.SHOW_CONFIDENCE:
                    label_parts.append(f"{conf:.2f}")
                label_parts.append(f"{dwell:.0f}s")
                label = " | ".join(label_parts)

                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame,
                              (x1, y1 - th - 8), (x1 + tw + 6, y1),
                              color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

            # Center dot
            cv2.circle(frame, (cx, cy), 4, color, -1)

        return frame

    # ------------------------------------------------------------------
    def _draw_trail(self, frame: np.ndarray,
                    tid: int,
                    color: Tuple[int, int, int]):
        pts = list(self.trails[tid])
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            t_color = tuple(int(c * alpha) for c in color)
            thick   = max(1, int(3 * alpha))
            cv2.line(frame, pts[i - 1], pts[i], t_color, thick, cv2.LINE_AA)

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_corners(frame, x1, y1, x2, y2, color, length=15, thick=3):
        corners = [
            ((x1, y1), (x1 + length, y1), (x1, y1 + length)),
            ((x2, y1), (x2 - length, y1), (x2, y1 + length)),
            ((x1, y2), (x1 + length, y2), (x1, y2 - length)),
            ((x2, y2), (x2 - length, y2), (x2, y2 - length)),
        ]
        for apex, h_end, v_end in corners:
            cv2.line(frame, apex, h_end, color, thick, cv2.LINE_AA)
            cv2.line(frame, apex, v_end, color, thick, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def draw_stats(self, frame: np.ndarray,
                   current_count: int,
                   analytics: Analytics,
                   alerts: List[str]) -> np.ndarray:

        if not self.cfg.SHOW_STATS:
            return frame

        h, w = frame.shape[:2]

        # Stats panel background
        panel_w, panel_h = 260, 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10),
                      (10 + panel_w, 10 + panel_h),
                      (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        stats = [
            (f"People Now : {current_count}",   (0, 255, 120)),
            (f"Total Seen : {analytics.total_unique}", (0, 200, 255)),
            (f"Avg FPS    : {analytics.get_avg_fps():.1f}", (255, 200,  50)),
            (f"Frames     : {analytics.frame_count}", (200, 200, 200)),
        ]
        for i, (text, color) in enumerate(stats):
            cv2.putText(frame, text, (18, 35 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        # Alerts
        for i, alert in enumerate(alerts[:4]):
            ay = h - 20 - i * 28
            (aw, _), _ = cv2.getTextSize(
                alert, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (8, ay - 20), (14 + aw, ay + 6),
                          (0, 0, 180), -1)
            cv2.putText(frame, alert, (10, ay),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return frame