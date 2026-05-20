import time
import csv
import os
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
      - Heatmap accumulation (Gaussian blob per position)
    """

    def __init__(self, dwell_alert: float = 30.0, max_people: int = 50, blob_factor=5, min_radius=8):
        self.dwell_alert = dwell_alert
        self.max_people  = max_people
        self._blob_factor  = blob_factor
        self._min_radius   = min_radius

        self.first_seen:   Dict[int, float]                = {}
        self.last_seen:    Dict[int, float]                = {}
        self.positions:    Dict[int, List[Tuple[int,int]]] = defaultdict(list)
        self.path_lengths: Dict[int, float]                = defaultdict(float)
        self.zone_history: Dict[int, List[str]]            = defaultdict(list)

        self.total_unique = 0
        self.seen_ids     = set()
        self.frame_count  = 0
        self.fps_history: List[float] = []

        # Heatmap
        self.heatmap:  np.ndarray = None
        self._hmap_h:  int = 0
        self._hmap_w:  int = 0

    # ──────────────────────────────────────────────────────────────────
    # Initialisation
    # ──────────────────────────────────────────────────────────────────

    def init_heatmap(self, h: int, w: int) -> None:
        """Must be called once after the video source is opened."""
        self.heatmap = np.zeros((h, w), dtype=np.float32)
        self._hmap_h = h
        self._hmap_w = w

    # ──────────────────────────────────────────────────────────────────
    # Per-frame update
    # ──────────────────────────────────────────────────────────────────

    def update(self, tracks: list, zone_map: dict, fps: float) -> set:
        """
        Call once per frame with the current track list and zone mapping.
        Returns the set of track IDs active this frame.
        """
        now = time.time()
        self.frame_count += 1

        self.fps_history.append(fps)
        if len(self.fps_history) > 60:
            self.fps_history.pop(0)

        active_ids: set = set()

        for track in tracks:
            tid  = int(track.track_id)
            bbox = track.tlbr                          # [x1, y1, x2, y2]
            cx   = int((bbox[0] + bbox[2]) / 2)
            cy   = int((bbox[1] + bbox[3]) / 2)

            # Blob radius scales with bounding-box height so that
            # people closer to the camera leave a larger footprint.
            person_h = max(int(bbox[3] - bbox[1]), 20)
            radius   = max(person_h // self._blob_factor, self._min_radius)


            # ── Register new visitor ──────────────────────────────────
            if tid not in self.seen_ids:
                self.seen_ids.add(tid)
                self.total_unique += 1
                self.first_seen[tid] = now

            self.last_seen[tid] = now
            active_ids.add(tid)

            # ── Path length ───────────────────────────────────────────
            prev = self.positions[tid]
            if prev:
                dist = float(np.linalg.norm(
                    np.array([cx, cy]) - np.array(prev[-1])
                ))
                self.path_lengths[tid] += dist
            self.positions[tid].append((cx, cy))

            # ── Heatmap ───────────────────────────────────────────────
            if self.heatmap is not None:
                self._add_gaussian_blob(cx, cy, radius)

            # ── Zone history ──────────────────────────────────────────
            for zname, ids in zone_map.items():
                if tid in ids:
                    hist = self.zone_history[tid]
                    if not hist or hist[-1] != zname:
                        hist.append(zname)
                    break   # one person → one zone

        return active_ids

    # ──────────────────────────────────────────────────────────────────
    # Heatmap internals
    # ──────────────────────────────────────────────────────────────────

    def _add_gaussian_blob(self, cx: int, cy: int, radius: int) -> None:
        """
        Accumulates a 2-D Gaussian centred at (cx, cy) into self.heatmap.
        sigma = radius / 2.5  gives a blob that is clearly visible yet
        falls off naturally at the edges of the bounding box.
        """
        h, w = self._hmap_h, self._hmap_w

        # Clamp region of interest to frame boundaries
        x0 = max(0, cx - radius);  x1 = min(w, cx + radius + 1)
        y0 = max(0, cy - radius);  y1 = min(h, cy + radius + 1)

        if x0 >= x1 or y0 >= y1:
            return

        xs = np.arange(x0, x1, dtype=np.float32) - cx
        ys = np.arange(y0, y1, dtype=np.float32) - cy
        xx, yy = np.meshgrid(xs, ys)

        sigma = max(radius / 2.5, 1.0)
        blob  = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))

        self.heatmap[y0:y1, x0:x1] += blob

    def _build_heatmap_layers(self) -> tuple:
        """
        Builds display-ready heatmap that preserves density differences.

        Key change: percentile-based normalization instead of NORM_MINMAX.
        NORM_MINMAX always stretches to full 0-255 range, making a zone
        with 2 visitors look identical to a zone with 20.
        Percentile cap preserves relative differences.
        """
        hm = self.heatmap.copy()

        # ── Percentile normalisation ──────────────────────────────────────
        # Take only pixels where someone actually stood
        nonzero = hm[hm > 0]
        if nonzero.size == 0:
            empty = np.zeros((*hm.shape, 3), dtype=np.uint8)
            return empty, np.zeros(hm.shape, dtype=np.uint8)

        # Cap at 95th percentile so a single extreme hot-spot does not
        # compress everything else into the bottom of the colour range
        p_high = float(np.percentile(nonzero, 95))
        p_high = max(p_high, 1.0)

        hm_clipped = np.clip(hm, 0.0, p_high)

        # Map to [0, 255] — preserves relative density between zones
        norm = (hm_clipped / p_high * 255.0).astype(np.uint8)

        # ── Single, moderate blur pass ────────────────────────────────────
        blurred = cv2.GaussianBlur(norm, (21, 21), 0)

        # ── Colour map ────────────────────────────────────────────────────
        colored = cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

        # Mask out background (pixels no one ever visited)
        mask    = (blurred > 8).astype(np.uint8) * 255
        colored = cv2.bitwise_and(colored, colored, mask=mask)

        return colored, blurred

    # ──────────────────────────────────────────────────────────────────
    # Real-time overlay
    # ──────────────────────────────────────────────────────────────────

    def render_heatmap_overlay(self, frame: np.ndarray,
                               alpha: float = 0.45) -> np.ndarray:
        """Blend the heatmap on top of *frame* and return the result."""
        if self.heatmap is None or self.heatmap.max() == 0:
            return frame

        colored, blurred_norm = self._build_heatmap_layers()

        # Resize if accumulator resolution differs from display frame
        fh, fw = frame.shape[:2]
        if colored.shape[:2] != (fh, fw):
            colored      = cv2.resize(colored,      (fw, fh))
            blurred_norm = cv2.resize(blurred_norm, (fw, fh))

        mask     = (blurred_norm > 15)
        mask_3ch = np.stack([mask] * 3, axis=-1)

        blended = np.where(
            mask_3ch,
            cv2.addWeighted(frame, 1.0 - alpha, colored, alpha, 0),
            frame,
        )
        return blended.astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────
    # Legend helper
    # ──────────────────────────────────────────────────────────────────

    def _add_heatmap_legend(self, img: np.ndarray) -> np.ndarray:
        """Appends a colour-scale legend bar below *img*."""
        h, w  = img.shape[:2]
        bar_h = 44
        panel = np.zeros((bar_h, w, 3), dtype=np.uint8)

        bar_w = w // 2
        bar_x = w // 4

        # Gradient strip
        for i in range(bar_w):
            val   = int(i / bar_w * 255)
            color = cv2.applyColorMap(
                np.array([[val]], dtype=np.uint8), cv2.COLORMAP_JET
            )[0][0].tolist()
            cv2.line(panel, (bar_x + i, 8), (bar_x + i, 28), color, 1)

        cv2.rectangle(panel,
                      (bar_x, 8), (bar_x + bar_w, 28),
                      (180, 180, 180), 1)

        cv2.putText(panel, "Low",
                    (bar_x - 34, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 180, 180), 1,
                    cv2.LINE_AA)
        cv2.putText(panel, "High",
                    (bar_x + bar_w + 6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 180, 180), 1,
                    cv2.LINE_AA)
        cv2.putText(panel, "Visitor density",
                    (bar_x + bar_w // 2 - 58, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 130, 130), 1,
                    cv2.LINE_AA)

        return np.vstack([img, panel])

    # ──────────────────────────────────────────────────────────────────
    # Save helpers
    # ──────────────────────────────────────────────────────────────────

    def save_heatmap(self, output_path: str = "heatmap.png",
                     frame: np.ndarray = None) -> None:
        """
        Save a single heatmap image.

        Parameters
        ----------
        output_path : destination file (PNG)
        frame       : if provided, heatmap is blended over this frame;
                      otherwise saved on a black background.
        """
        if self.heatmap is None or self.heatmap.max() == 0:
            print("[HEATMAP] Nothing to save — heatmap is empty")
            return

        colored, _ = self._build_heatmap_layers()

        if frame is not None and frame.size > 0:
            fh, fw = frame.shape[:2]
            if colored.shape[:2] != (fh, fw):
                colored = cv2.resize(colored, (fw, fh))
            result = cv2.addWeighted(frame, 0.55, colored, 0.45, 0)
        else:
            result = colored

        cv2.imwrite(output_path, self._add_heatmap_legend(result))
        print(f"[HEATMAP] Saved → {output_path}")

    def save_heatmap_variants(self, last_frame: np.ndarray = None,
                              out_dir: str = "output") -> None:
        """
        Save three variants at once inside *out_dir*:
          heatmap_clean.png   – JET map on black background
          heatmap_overlay.png – blended over the last video frame
          heatmap_raw.png     – single-channel greyscale (for post-processing)
        """
        os.makedirs(out_dir, exist_ok=True)

        if self.heatmap is None or self.heatmap.max() == 0:
            print("[HEATMAP] Empty — nothing saved")
            return

        colored, blurred_norm = self._build_heatmap_layers()

        # 1. Clean ─────────────────────────────────────────────────────
        p1 = os.path.join(out_dir, "heatmap_clean.png")
        cv2.imwrite(p1, self._add_heatmap_legend(colored.copy()))
        print(f"[HEATMAP] Saved → {p1}")

        # 2. Overlay ───────────────────────────────────────────────────
        p2 = os.path.join(out_dir, "heatmap_overlay.png")
        if last_frame is not None and last_frame.size > 0:
            fh, fw = last_frame.shape[:2]
            col_rs = (cv2.resize(colored, (fw, fh))
                      if colored.shape[:2] != (fh, fw) else colored)
            overlay = cv2.addWeighted(last_frame, 0.55, col_rs, 0.45, 0)
            cv2.imwrite(p2, self._add_heatmap_legend(overlay))
            print(f"[HEATMAP] Saved → {p2}")
        else:
            print("[HEATMAP] Overlay skipped — no valid last frame provided")

        # 3. Raw greyscale ─────────────────────────────────────────────
        p3 = os.path.join(out_dir, "heatmap_raw.png")
        cv2.imwrite(p3, blurred_norm)
        print(f"[HEATMAP] Saved → {p3}")

    # ──────────────────────────────────────────────────────────────────
    # Queries
    # ──────────────────────────────────────────────────────────────────

    def get_dwell_time(self, tid: int) -> float:
        """Returns seconds since the track was first seen."""
        if tid in self.first_seen and tid in self.last_seen:
            return self.last_seen[tid] - self.first_seen[tid]
        return 0.0

    def get_avg_fps(self) -> float:
        return sum(self.fps_history) / max(len(self.fps_history), 1)

    def get_alerts(self, active_ids: set, current_count: int) -> List[str]:
        alerts: List[str] = []

        if current_count > self.max_people:
            alerts.append(f"⚠ CAPACITY: {current_count} people detected!")

        for tid in active_ids:
            dwell = self.get_dwell_time(tid)
            if dwell > self.dwell_alert:
                alerts.append(f"⚠ Person #{tid} dwell: {dwell:.0f}s")

        return alerts

    # ──────────────────────────────────────────────────────────────────
    # Export
    # ──────────────────────────────────────────────────────────────────

    def save_csv(self, path: str = "analytics.csv",
                min_dwell: float = 1.0) -> None:
        """
        min_dwell — мінімальний час перебування у секундах.
        Треки коротші за цей час вважаються ghost і не записуються.
        """
        valid = {
            tid for tid in self.seen_ids
            if self.get_dwell_time(tid) >= min_dwell
        }
        ghost_count = len(self.seen_ids) - len(valid)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", "dwell_sec",
                            "path_px",  "zone_history"])
            for tid in sorted(valid):
                writer.writerow([
                    tid,
                    f"{self.get_dwell_time(tid):.1f}",
                    f"{self.path_lengths[tid]:.1f}",
                    " -> ".join(self.zone_history[tid]),
                ])

        print(f"[Analytics] Saved {len(valid)} tracks "
            f"(filtered {ghost_count} ghosts < {min_dwell}s) → {path}")