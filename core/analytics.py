"""
Per-person tracking analytics.
  - First/last seen, dwell time, path length
  - Zone visit history and dwell-time recording
  - Occupancy timeline
  - Heatmap accumulation (Gaussian blob per position)
  - Export: CSV, JSON, PNG heatmaps
"""

import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np


class Analytics:
    """
    Accumulates per-frame statistics for every tracked person.

    Typical call sequence
    ---------------------
    analytics.init_heatmap(frame_h, frame_w)   # once, after source is opened
    active = analytics.update(tracks, zone_map, fps)  # once per frame
    """

    TIMELINE_SAMPLE_EVERY: int = 15   # record occupancy every N frames

    def __init__(
        self,
        dwell_alert: float = 30.0,
        max_people:  int   = 50,
        blob_factor: int   = 5,
        min_radius:  int   = 8,
    ):
        self.dwell_alert  = dwell_alert
        self.max_people   = max_people
        self._blob_factor = blob_factor
        self._min_radius  = min_radius

        # Per-track state
        self.first_seen:   dict[int, float]        = {}
        self.last_seen:    dict[int, float]        = {}
        self.positions:    dict[int, list[tuple]]  = defaultdict(list)
        self.path_lengths: dict[int, float]        = defaultdict(float)
        self.zone_history: dict[int, list[str]]    = defaultdict(list)

        # Session counters
        self.total_unique: int         = 0
        self.seen_ids:     set[int]    = set()
        self.frame_count:  int         = 0
        self.fps_history:  deque[float] = deque(maxlen=60)

        # Heatmap
        self.heatmap: np.ndarray | None = None
        self._hmap_h: int               = 0
        self._hmap_w: int               = 0

        # Timeline and zone analytics
        self.occupancy_timeline: list[tuple]             = []  # (frame, elapsed_sec, count)
        self.zone_dwell_times:   dict[str, list[float]]  = {}
        self.transitions:        list[tuple]             = []  # (frame, tid, from, to)

        self._track_last_zone:    dict[int, str | None] = {}
        self._track_zone_entry_f: dict[int, int]        = {}

    # ── Static helpers ────────────────────────────────────────────────

    @staticmethod
    def _get_tid(track) -> int | None:
        """Extract integer track ID; returns None on failure."""
        try:
            return int(track.track_id)
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _invert_zone_map(zone_map: dict) -> dict[int, str]:
        """
        Normalise zone_map to {track_id: zone_name}.
        Accepts both  {zone: [ids]}  and  {id: zone}  formats.
        """
        if not zone_map:
            return {}
        first_val = next(iter(zone_map.values()))
        if isinstance(first_val, (list, set, tuple)):
            result: dict[int, str] = {}
            for zone, ids in zone_map.items():
                for tid in ids:
                    try:
                        result[int(tid)] = zone
                    except (TypeError, ValueError):
                        pass
            return result
        return {int(k): v for k, v in zone_map.items()}

    # ── Initialisation ────────────────────────────────────────────────

    def init_heatmap(self, h: int, w: int) -> None:
        """Call once after the video source is opened."""
        self.heatmap = np.zeros((h, w), dtype=np.float32)
        self._hmap_h = h
        self._hmap_w = w

    # ── Per-frame update ──────────────────────────────────────────────

    def update(self, tracks: list, zone_map: dict, fps: float) -> set[int]:
        """
        Process one frame.
        Returns the set of track IDs active this frame.
        """
        now = time.time()
        self.frame_count += 1
        self.fps_history.append(fps)

        active_ids: set[int] = set()

        for track in tracks:
            tid  = int(track.track_id)
            bbox = track.tlbr                   # [x1, y1, x2, y2]
            cx   = int((bbox[0] + bbox[2]) / 2)
            cy   = int((bbox[1] + bbox[3]) / 2)

            # Blob radius scales with person height in frame
            person_h = max(int(bbox[3] - bbox[1]), 20)
            radius   = max(person_h // self._blob_factor, self._min_radius)

            # Register new visitor
            if tid not in self.seen_ids:
                self.seen_ids.add(tid)
                self.total_unique += 1
                self.first_seen[tid] = now

            self.last_seen[tid] = now
            active_ids.add(tid)

            # Path length
            prev_pos = self.positions[tid]
            if prev_pos:
                dist = float(np.linalg.norm(
                    np.array([cx, cy]) - np.array(prev_pos[-1])
                ))
                self.path_lengths[tid] += dist
            self.positions[tid].append((cx, cy))

            # Heatmap
            if self.heatmap is not None:
                self._add_gaussian_blob(cx, cy, radius)

            # Zone history — append only on zone change
            for zname, ids in zone_map.items():
                if tid in ids:
                    hist = self.zone_history[tid]
                    if not hist or hist[-1] != zname:
                        hist.append(zname)
                    break   # one zone per person

        tid_zone = self._invert_zone_map(zone_map)
        self._collect_occupancy(len(tracks), fps)
        self._collect_zone_stats(tracks, tid_zone, fps)

        return active_ids

    # ── Internal collectors ───────────────────────────────────────────

    def _collect_occupancy(self, count: int, fps: float) -> None:
        if self.frame_count % self.TIMELINE_SAMPLE_EVERY:
            return
        elapsed = round(self.frame_count / max(fps, 1.0), 2)
        self.occupancy_timeline.append((self.frame_count, elapsed, count))

    def _collect_zone_stats(self, tracks: list,
                            tid_zone: dict[int, str],
                            fps: float) -> None:
        active: set[int] = set()

        for track in tracks:
            tid = self._get_tid(track)
            if tid is None:
                continue
            active.add(tid)

            cur  = tid_zone.get(tid)
            prev = self._track_last_zone.get(tid, "<<NEW>>")

            if prev == "<<NEW>>":               # first appearance
                self._track_last_zone[tid] = cur
                if cur is not None:
                    self._track_zone_entry_f[tid] = self.frame_count
                continue

            if cur == prev:                     # still in same zone
                continue

            # Zone changed — record dwell in previous zone
            if prev is not None and tid in self._track_zone_entry_f:
                dwell = (
                    (self.frame_count - self._track_zone_entry_f[tid])
                    / max(fps, 1.0)
                )
                self.zone_dwell_times.setdefault(prev, []).append(round(dwell, 2))

            self.transitions.append(
                (self.frame_count, tid, prev or "outside", cur or "outside")
            )

            self._track_last_zone[tid] = cur
            if cur is not None:
                self._track_zone_entry_f[tid] = self.frame_count
            else:
                self._track_zone_entry_f.pop(tid, None)

        # Finalise disappeared tracks
        for tid in set(self._track_last_zone) - active:
            zone = self._track_last_zone.pop(tid, None)
            if zone and tid in self._track_zone_entry_f:
                dwell = (
                    (self.frame_count - self._track_zone_entry_f.pop(tid))
                    / max(fps, 1.0)
                )
                self.zone_dwell_times.setdefault(zone, []).append(round(dwell, 2))

    # ── Heatmap internals ─────────────────────────────────────────────

    def _add_gaussian_blob(self, cx: int, cy: int, radius: int) -> None:
        """
        Accumulate a 2-D Gaussian centred at (cx, cy) into self.heatmap.
        sigma = radius / 2.5 gives a blob that falls off naturally
        at the edges of the person's bounding box.
        """
        h, w = self._hmap_h, self._hmap_w
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)

        if x0 >= x1 or y0 >= y1:
            return

        xs = np.arange(x0, x1, dtype=np.float32) - cx
        ys = np.arange(y0, y1, dtype=np.float32) - cy
        xx, yy = np.meshgrid(xs, ys)

        sigma = max(radius / 2.5, 1.0)
        self.heatmap[y0:y1, x0:x1] += np.exp(
            -(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)
        )

    def _build_heatmap_layers(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (colored_bgr, blurred_grey) using percentile-based
        normalisation to preserve relative density differences between zones.

        Percentile cap prevents one extreme hot-spot from compressing
        everything else into the bottom of the colour range.
        """
        hm      = self.heatmap.copy()
        nonzero = hm[hm > 0]

        if nonzero.size == 0:
            empty = np.zeros((*hm.shape, 3), dtype=np.uint8)
            return empty, np.zeros(hm.shape, dtype=np.uint8)

        p_high  = max(float(np.percentile(nonzero, 95)), 1.0)
        norm    = (np.clip(hm, 0.0, p_high) / p_high * 255.0).astype(np.uint8)
        blurred = cv2.GaussianBlur(norm, (21, 21), 0)
        colored = cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

        # Mask out background (pixels nobody visited)
        mask    = (blurred > 8).astype(np.uint8) * 255
        colored = cv2.bitwise_and(colored, colored, mask=mask)

        return colored, blurred

    # ── Real-time overlay ─────────────────────────────────────────────

    def render_heatmap_overlay(self, frame: np.ndarray,
                               alpha: float = 0.45) -> np.ndarray:
        """Blend the heatmap over frame and return the result."""
        if self.heatmap is None or self.heatmap.max() == 0:
            return frame

        colored, blurred = self._build_heatmap_layers()

        fh, fw = frame.shape[:2]
        if colored.shape[:2] != (fh, fw):
            colored = cv2.resize(colored, (fw, fh))
            blurred = cv2.resize(blurred, (fw, fh))

        mask_3ch = np.stack([(blurred > 15)] * 3, axis=-1)
        blended  = np.where(
            mask_3ch,
            cv2.addWeighted(frame, 1.0 - alpha, colored, alpha, 0),
            frame,
        )
        return blended.astype(np.uint8)

    # ── Legend ────────────────────────────────────────────────────────

    def _add_heatmap_legend(self, img: np.ndarray) -> np.ndarray:
        """Append a colour-scale legend bar below img."""
        h, w   = img.shape[:2]
        panel  = np.zeros((44, w, 3), dtype=np.uint8)
        bar_w  = w // 2
        bar_x  = w // 4

        for i in range(bar_w):
            val   = int(i / bar_w * 255)
            color = cv2.applyColorMap(
                np.array([[val]], dtype=np.uint8), cv2.COLORMAP_JET
            )[0][0].tolist()
            cv2.line(panel, (bar_x + i, 8), (bar_x + i, 28), color, 1)

        cv2.rectangle(panel, (bar_x, 8), (bar_x + bar_w, 28), (180, 180, 180), 1)

        for label, x_off in [("Low", bar_x - 34), ("High", bar_x + bar_w + 6)]:
            cv2.putText(panel, label, (x_off, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.putText(panel, "Visitor density",
                    (bar_x + bar_w // 2 - 58, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 130, 130), 1, cv2.LINE_AA)

        return np.vstack([img, panel])

    # ── Export ────────────────────────────────────────────────────────

    def save_csv(self, path: str = "analytics.csv",
                 min_dwell: float = 1.0) -> None:
        """
        Write per-track summary to CSV.
        Tracks shorter than min_dwell seconds are excluded as ghost detections.
        """
        valid  = {tid for tid in self.seen_ids if self.get_dwell_time(tid) >= min_dwell}
        ghosts = len(self.seen_ids) - len(valid)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", "dwell_sec", "path_px", "zone_history"])
            for tid in sorted(valid):
                writer.writerow([
                    tid,
                    f"{self.get_dwell_time(tid):.1f}",
                    f"{self.path_lengths[tid]:.1f}",
                    " -> ".join(self.zone_history[tid]),
                ])

        print(f"[Analytics] CSV: {len(valid)} tracks, "
              f"{ghosts} ghosts filtered (< {min_dwell}s) → {path}")

    def save_timeline_csv(self, path: str) -> None:
        """Write occupancy-over-time records to CSV."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "elapsed_sec", "people_count"])
            writer.writerows(self.occupancy_timeline)
        print(f"[Analytics] Timeline  → {path}")

    def save_summary_json(self, path: str) -> None:
        """Write aggregate session statistics to JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_summary_stats(), f, indent=2)
        print(f"[Analytics] Summary   → {path}")

    def save_heatmap_variants(self, last_frame: np.ndarray | None = None,
                              out_dir: str = "output") -> None:
        """
        Save three heatmap files inside out_dir:
          heatmap_clean.png   — JET colourmap on black background
          heatmap_overlay.png — blended over last_frame
          heatmap_raw.png     — single-channel greyscale for post-processing
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.heatmap is None or self.heatmap.max() == 0:
            print("[Heatmap] Empty — nothing saved")
            return

        colored, blurred = self._build_heatmap_layers()

        # Clean
        p_clean = out / "heatmap_clean.png"
        cv2.imwrite(str(p_clean), self._add_heatmap_legend(colored.copy()))
        print(f"[Heatmap] Saved → {p_clean}")

        # Overlay
        p_overlay = out / "heatmap_overlay.png"
        if last_frame is not None and last_frame.size > 0:
            fh, fw  = last_frame.shape[:2]
            col_rs  = (cv2.resize(colored, (fw, fh))
                       if colored.shape[:2] != (fh, fw) else colored)
            blended = cv2.addWeighted(last_frame, 0.55, col_rs, 0.45, 0)
            cv2.imwrite(str(p_overlay), self._add_heatmap_legend(blended))
            print(f"[Heatmap] Saved → {p_overlay}")
        else:
            print("[Heatmap] Overlay skipped — no valid last frame")

        # Raw greyscale
        p_raw = out / "heatmap_raw.png"
        cv2.imwrite(str(p_raw), blurred)
        print(f"[Heatmap] Saved → {p_raw}")

    # ── Queries ───────────────────────────────────────────────────────

    def get_dwell_time(self, tid: int) -> float:
        """Seconds between first and last sighting of track tid."""
        if tid in self.first_seen and tid in self.last_seen:
            return self.last_seen[tid] - self.first_seen[tid]
        return 0.0

    def get_valid_unique(self, min_dwell: float) -> int:
        """Count of unique tracks whose dwell time meets the minimum threshold."""
        return sum(1 for tid in self.seen_ids if self.get_dwell_time(tid) >= min_dwell)

    def get_avg_fps(self) -> float:
        return sum(self.fps_history) / max(len(self.fps_history), 1)

    def get_alerts(self, active_ids: set[int],
                   current_count: int) -> list[str]:
        alerts: list[str] = []

        if current_count > self.max_people:
            alerts.append(f"⚠ CAPACITY: {current_count} people detected!")

        for tid in active_ids:
            dwell = self.get_dwell_time(tid)
            if dwell > self.dwell_alert:
                alerts.append(f"⚠ Person #{tid} dwell: {dwell:.0f}s")

        return alerts

    def get_summary_stats(self) -> dict:
        counts = [r[2] for r in self.occupancy_timeline] or [0]
        peak_r = max(self.occupancy_timeline,
                     key=lambda r: r[2], default=(0, 0.0, 0))

        zone_dwell: dict = {}
        for zone, dwells in self.zone_dwell_times.items():
            if not dwells:
                continue
            sd = sorted(dwells)
            zone_dwell[zone] = {
                "avg":    round(sum(sd) / len(sd), 1),
                "median": round(sd[len(sd) // 2], 1),
                "max":    round(sd[-1], 1),
                "visits": len(sd),
            }

        total_u = max(self.total_unique, 1)
        zone_conversion = {
            z: round(info["visits"] / total_u * 100, 1)
            for z, info in zone_dwell.items()
        }

        matrix: dict[str, int] = {}
        for _, _, frm, to in self.transitions:
            if frm != "outside" and to != "outside":
                key = f"{frm} → {to}"
                matrix[key] = matrix.get(key, 0) + 1

        return {
            "peak_occupancy":  {"count": peak_r[2], "elapsed_sec": peak_r[1]},
            "avg_occupancy":   round(sum(counts) / len(counts), 1),
            "zone_dwell":      zone_dwell,
            "zone_conversion": zone_conversion,
            "top_transitions": dict(
                sorted(matrix.items(), key=lambda kv: -kv[1])[:8]
            ),
        }