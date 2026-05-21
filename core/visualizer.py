"""
On-screen drawing — bounding boxes, trails, stats panel, alerts.
"""

import cv2
import numpy as np
from collections import deque

from config.settings import Config
from core.analytics  import Analytics


class Visualizer:

    def __init__(self, config: Config):
        self.cfg    = config
        self.trails: dict[int, deque] = {}
        self.colors: dict[int, tuple[int, int, int]] = {}

    # ── Color / trail helpers ─────────────────────────────────────────

    def _get_color(self, tid: int) -> tuple[int, int, int]:
        if tid not in self.colors:
            self.colors[tid] = self.cfg.COLOR_PALETTE[
                tid % len(self.cfg.COLOR_PALETTE)
            ]
        return self.colors[tid]

    def _update_trail(self, tid: int, cx: int, cy: int) -> None:
        if tid not in self.trails:
            self.trails[tid] = deque(maxlen=self.cfg.TRAIL_LENGTH)
        self.trails[tid].append((cx, cy))

    # ── Public draw methods ───────────────────────────────────────────

    def draw_tracks(self, frame: np.ndarray,
                    tracks: list,
                    analytics: Analytics) -> np.ndarray:

        for track in tracks:
            tid         = int(track.track_id)
            x1, y1, x2, y2 = map(int, track.tlbr)
            conf        = float(track.score) if hasattr(track, "score") else 0.0
            cx, cy      = (x1 + x2) // 2, (y1 + y2) // 2
            color       = self._get_color(tid)

            self._update_trail(tid, cx, cy)

            if self.cfg.SHOW_TRAILS:
                self._draw_trail(frame, tid, color)

            # Bounding box + corner accents
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            self._draw_corners(frame, x1, y1, x2, y2, color)

            # Label
            if self.cfg.SHOW_LABELS:
                parts = [f"ID:{tid}"]
                if self.cfg.SHOW_CONFIDENCE:
                    parts.append(f"{conf:.2f}")
                parts.append(f"{analytics.get_dwell_time(tid):.0f}s")
                label       = " | ".join(parts)
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame,
                              (x1, y1 - th - 8), (x1 + tw + 6, y1),
                              color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

            # Centre dot
            cv2.circle(frame, (cx, cy), 4, color, -1)

        return frame

    def draw_stats(self, frame: np.ndarray,
                   current_count: int,
                   analytics: Analytics,
                   alerts: list[str]) -> np.ndarray:

        if not self.cfg.SHOW_STATS:
            return frame

        h, w = frame.shape[:2]

        # Stats panel
        panel_w, panel_h = 260, 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                      (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        rows = [
            (f"People Now : {current_count}",              (  0, 255, 120)),
            (f"Total Seen : {analytics.total_unique}",     (  0, 200, 255)),
            (f"Avg FPS    : {analytics.get_avg_fps():.1f}",(255, 200,  50)),
            (f"Frames     : {analytics.frame_count}",      (200, 200, 200)),
        ]
        for i, (text, color) in enumerate(rows):
            cv2.putText(frame, text, (18, 35 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        # Alert banners (bottom of frame)
        for i, alert in enumerate(alerts[:4]):
            ay          = h - 20 - i * 28
            (aw, _), _  = cv2.getTextSize(alert, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (8, ay - 20), (14 + aw, ay + 6), (0, 0, 180), -1)
            cv2.putText(frame, alert, (10, ay),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    # ── Private draw helpers ──────────────────────────────────────────

    def _draw_trail(self, frame: np.ndarray,
                    tid: int,
                    color: tuple[int, int, int]) -> None:
        pts = list(self.trails[tid])
        for i in range(1, len(pts)):
            alpha   = i / len(pts)
            t_color = tuple(int(c * alpha) for c in color)
            thick   = max(1, int(3 * alpha))
            cv2.line(frame, pts[i - 1], pts[i], t_color, thick, cv2.LINE_AA)

    @staticmethod
    def _draw_corners(frame: np.ndarray,
                      x1: int, y1: int, x2: int, y2: int,
                      color: tuple[int, int, int],
                      length: int = 15,
                      thick:  int = 3) -> None:
        corners = [
            ((x1, y1), (x1 + length, y1), (x1, y1 + length)),
            ((x2, y1), (x2 - length, y1), (x2, y1 + length)),
            ((x1, y2), (x1 + length, y2), (x1, y2 - length)),
            ((x2, y2), (x2 - length, y2), (x2, y2 - length)),
        ]
        for apex, h_end, v_end in corners:
            cv2.line(frame, apex, h_end, color, thick, cv2.LINE_AA)
            cv2.line(frame, apex, v_end, color, thick, cv2.LINE_AA)