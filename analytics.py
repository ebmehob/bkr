import time
import csv
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple
import cv2


class Analytics:
    """
    Tracks per-person analytics:
      - First/last seen timestamps
      - Dwell time
      - Path length (distance traveled)
      - Zone visit history
    """

    def __init__(self, dwell_alert: float = 30.0, max_people: int = 50):
        self.dwell_alert   = dwell_alert
        self.max_people    = max_people

        self.first_seen:   Dict[int, float] = {}
        self.last_seen:    Dict[int, float] = {}
        self.positions:    Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.path_lengths: Dict[int, float] = defaultdict(float)
        self.zone_history: Dict[int, List[str]] = defaultdict(list)

        self.total_unique  = 0
        self.seen_ids      = set()
        self.frame_count   = 0
        self.fps_history:  List[float] = []

        # Heatmap accumulator
        self.heatmap: np.ndarray = None
        

    # ------------------------------------------------------------------
    def init_heatmap(self, h: int, w: int):
        self.heatmap = np.zeros((h, w), dtype=np.float32)

    # ------------------------------------------------------------------
    def update(self, tracks: list, zone_map: dict, fps: float):
        now = time.time()
        self.frame_count += 1
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)

        active_ids = set()

        for track in tracks:
            tid  = track.track_id
            bbox = track.tlbr
            cx   = int((bbox[0] + bbox[2]) / 2)
            cy   = int((bbox[1] + bbox[3]) / 2)

            # Register new person
            if tid not in self.seen_ids:
                self.seen_ids.add(tid)
                self.total_unique += 1
                self.first_seen[tid] = now

            self.last_seen[tid] = now
            active_ids.add(tid)

            # Path tracking
            prev = self.positions[tid]
            if prev:
                dist = np.linalg.norm(
                    np.array([cx, cy]) - np.array(prev[-1])
                )
                self.path_lengths[tid] += dist
            self.positions[tid].append((cx, cy))

            # Heatmap update
            if self.heatmap is not None:
                h, w = self.heatmap.shape
                if 0 <= cy < h and 0 <= cx < w:
                    # Accumulate over a small disk — avoids single-pixel sparsity
                    cv2.circle(self.heatmap, (cx, cy), radius=8, color=1.0,
                            thickness=-1)          # filled circle, adds 1.0 to all pixels

            # Zone history
            for zname, ids in zone_map.items():
                if tid in ids:
                    hist = self.zone_history[tid]
                    if not hist or hist[-1] != zname:
                        hist.append(zname)

        return active_ids

    # ------------------------------------------------------------------
    def get_dwell_time(self, tid: int) -> float:
        if tid in self.first_seen and tid in self.last_seen:
            return self.last_seen[tid] - self.first_seen[tid]
        return 0.0

    # ------------------------------------------------------------------
    def get_alerts(self, active_ids: set, current_count: int) -> List[str]:
        alerts = []

        if current_count > self.max_people:
            alerts.append(f"⚠ CAPACITY: {current_count} people detected!")

        for tid in active_ids:
            dwell = self.get_dwell_time(tid)
            if dwell > self.dwell_alert:
                alerts.append(f"⚠ Person #{tid} dwell: {dwell:.0f}s")

        return alerts

    # ------------------------------------------------------------------
    def get_avg_fps(self) -> float:
        return sum(self.fps_history) / max(len(self.fps_history), 1)

    # ------------------------------------------------------------------
    def render_heatmap_overlay(self, frame: np.ndarray,
                               alpha: float = 0.4) -> np.ndarray:
        if self.heatmap is None:
            return frame

        hm_norm = cv2.normalize(self.heatmap, None, 0, 255,
                                cv2.NORM_MINMAX).astype(np.uint8)
        hm_blur = cv2.GaussianBlur(hm_norm, (51, 51), 0)
        hm_color = cv2.applyColorMap(hm_blur, cv2.COLORMAP_JET)

        mask = hm_blur > 10
        mask_3ch = np.stack([mask] * 3, axis=-1)
        blended = np.where(mask_3ch,
                           cv2.addWeighted(frame, 1 - alpha, hm_color, alpha, 0),
                           frame)
        return blended.astype(np.uint8)

    # ------------------------------------------------------------------
    def save_csv(self, path: str = "analytics.csv"):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", "dwell_sec",
                             "path_px", "zone_history"])
            for tid in self.seen_ids:
                writer.writerow([
                    tid,
                    f"{self.get_dwell_time(tid):.1f}",
                    f"{self.path_lengths[tid]:.1f}",
                    " -> ".join(self.zone_history[tid]),
                ])
        print(f"[Analytics] Saved to {path}")



    def _build_heatmap_layers(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (colored, blurred_norm):
        colored      – JET-mapped uint8 BGR image, ready to overlay
        blurred_norm – single-channel uint8 for the mask / raw save
        """
        # Log scale compresses hot-spots and lifts sparse areas
        hm_log = np.log1p(self.heatmap)

        # Normalise to [0, 255]
        norm = cv2.normalize(hm_log, None, 0, 255,
                            cv2.NORM_MINMAX).astype(np.uint8)

        # Blur for smoothness
        blurred = cv2.GaussianBlur(norm, (51, 51), 0)

        # ── KEY FIX: re-normalise AFTER blur so values span full range ──
        blurred_norm = cv2.normalize(blurred, None, 0, 255,
                                    cv2.NORM_MINMAX).astype(np.uint8)

        colored = cv2.applyColorMap(blurred_norm, cv2.COLORMAP_JET)

        # Soft mask — keep only pixels meaningfully above background
        # Use a low threshold on the re-normalised image (not the raw blurred one)
        mask = (blurred_norm > 15).astype(np.uint8) * 255
        colored = cv2.bitwise_and(colored, colored, mask=mask)

        return colored, blurred_norm


    def _add_heatmap_legend(self, img: np.ndarray) -> np.ndarray:
        """Додає кольорову шкалу та підпис внизу зображення."""
        h, w  = img.shape[:2]
        bar_h = 40    # висота панелі легенди
        panel = np.zeros((bar_h, w, 3), dtype=np.uint8)

        # Градієнтна смуга
        bar_w = w // 2
        bar_x = w // 4
        for i in range(bar_w):
            val   = int(i / bar_w * 255)
            color = cv2.applyColorMap(np.array([[val]], dtype=np.uint8),
                                    cv2.COLORMAP_JET)[0][0].tolist()
            cv2.line(panel, (bar_x + i, 6), (bar_x + i, 26), color, 1)

        cv2.rectangle(panel, (bar_x, 6), (bar_x + bar_w, 26), (180, 180, 180), 1)
        cv2.putText(panel, "Low",  (bar_x - 30, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(panel, "High", (bar_x + bar_w + 5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(panel, "Visitor density", (bar_x + bar_w // 2 - 55, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)

        return np.vstack([img, panel])
    
    def save_heatmap(self, output_path: str = "heatmap.png",
                    frame: np.ndarray = None):
        if self.heatmap is None or self.heatmap.max() == 0:
            print("[HEATMAP] Nothing to save — heatmap is empty")
            return

        colored, _ = self._build_heatmap_layers()

        if frame is not None:
            fh, fw = frame.shape[:2]
            if colored.shape[:2] != (fh, fw):
                colored = cv2.resize(colored, (fw, fh))
            result = cv2.addWeighted(frame, 0.55, colored, 0.45, 0)
        else:
            result = colored

        result = self._add_heatmap_legend(result)
        cv2.imwrite(output_path, result)
        print(f"[HEATMAP] Saved → {output_path}")


    def save_heatmap_variants(self, last_frame: np.ndarray = None,
                            out_dir: str = "."):
        """Saves three heatmap variants simultaneously."""
        import os
        os.makedirs(out_dir, exist_ok=True)

        if self.heatmap is None or self.heatmap.max() == 0:
            print("[HEATMAP] Empty — nothing saved")
            return

        colored, blurred_norm = self._build_heatmap_layers()

        # ── 1. Clean heatmap on black background ──────────────────────
        p1 = os.path.join(out_dir, "heatmap_clean.png")
        cv2.imwrite(p1, self._add_heatmap_legend(colored.copy()))
        print(f"[HEATMAP] Saved → {p1}")

        # ── 2. Overlay on last frame ───────────────────────────────────
        p2 = os.path.join(out_dir, "heatmap_overlay.png")
        if last_frame is not None and last_frame.size > 0:
            fh, fw = last_frame.shape[:2]
            col_rs = (cv2.resize(colored, (fw, fh))
                    if colored.shape[:2] != (fh, fw) else colored)
            overlay = cv2.addWeighted(last_frame, 0.55, col_rs, 0.45, 0)
            cv2.imwrite(p2, self._add_heatmap_legend(overlay))
            print(f"[HEATMAP] Saved → {p2}")
        else:
            print("[HEATMAP] Skipped overlay — no valid frame")

        # ── 3. Raw grayscale (single-channel, for post-processing) ─────
        p3 = os.path.join(out_dir, "heatmap_raw.png")
        cv2.imwrite(p3, blurred_norm)
        print(f"[HEATMAP] Saved → {p3}")