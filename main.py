#!/usr/bin/env python3
"""
Supermarket People Recognition & Tracking System
================================================
YOLOv8  — person detection
ByteTrack — multi-object tracking
"""

import cv2
import time
import argparse
import numpy as np

from config     import Config
from tracker    import PersonTracker
from zones      import ZoneManager
from analytics  import Analytics
from visualizer import Visualizer


# ──────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Supermarket People Tracking — YOLOv8 + ByteTrack"
    )
    parser.add_argument("--source",  type=str, default=None,
                        help="Video path or camera index (overrides config)")
    parser.add_argument("--model",   type=str, default=None,
                        help="YOLOv8 model path")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save output video")
    parser.add_argument("--heatmap", action="store_true",
                        help="Show heatmap overlay")
    parser.add_argument("--headless", action="store_true",
                        help="Run without display window")
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────
def open_capture(source) -> cv2.VideoCapture:
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


# ──────────────────────────────────────────────────────────────────────
def build_writer(cap: cv2.VideoCapture,
                 path: str) -> cv2.VideoWriter:
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))


# ──────────────────────────────────────────────────────────────────────
def run(cfg: Config, args):
    # ── Source ─────────────────────────────────────────────────────
    source = args.source if args.source is not None else cfg.SOURCE
    cap    = open_capture(source)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"[INFO] Source  : {source}")
    print(f"[INFO] Resolution : {frame_w}×{frame_h}  FPS: {src_fps:.1f}")

    # ── Components ─────────────────────────────────────────────────
    model_path = args.model if args.model else cfg.MODEL_PATH
    tracker    = PersonTracker(model_path, cfg.CONFIDENCE,
                               cfg.IOU_THRESHOLD, cfg.DEVICE)

    zone_mgr   = ZoneManager(cfg.ZONES, frame_w, frame_h)
    analytics  = Analytics(cfg.DWELL_ALERT_SECONDS, cfg.MAX_PEOPLE_ALERT)
    analytics.init_heatmap(frame_h, frame_w)
    visualizer = Visualizer(cfg)

    writer = None if args.no_save else build_writer(cap, cfg.OUTPUT_PATH)

    show_heatmap = args.heatmap or cfg.SHOW_HEATMAP

    # ── Loop ───────────────────────────────────────────────────────
    prev_time  = time.time()
    frame_idx  = 0
    last_valid_frame = None


    print("[INFO] Starting tracking … (press Q to quit)")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        last_valid_frame = frame.copy()   # ← always keep a clean copy

        frame_idx += 1

        # ── Detection + Tracking ──────────────────────────────────
        tracks = tracker.predict(frame)

        # ── Zone Analysis ─────────────────────────────────────────
        zone_map = zone_mgr.update(tracks)

        # ── Analytics ─────────────────────────────────────────────
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        active_ids = analytics.update(tracks, zone_map, fps)
        alerts     = analytics.get_alerts(active_ids, len(tracks))

        # ── Visualisation ─────────────────────────────────────────
        if show_heatmap:
            frame = analytics.render_heatmap_overlay(frame)

        if cfg.SHOW_ZONES:
            frame = zone_mgr.draw(frame)

        frame = visualizer.draw_tracks(frame, tracks, analytics)
        frame = visualizer.draw_stats(frame, len(tracks), analytics, alerts)

        # FPS counter (top-right)
        fps_label = f"FPS: {fps:.1f}"
        (fw, _), _ = cv2.getTextSize(
            fps_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(frame, fps_label,
                    (frame_w - fw - 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

        # ── Output ────────────────────────────────────────────────
        if writer:
            writer.write(frame)

        if not args.headless:
            cv2.imshow("Supermarket Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] Quit by user.")
                break
            elif key == ord("h"):
                show_heatmap = not show_heatmap
            elif key == ord("s"):
                snap = f"snapshot_{frame_idx}.jpg"
                cv2.imwrite(snap, frame)
                print(f"[INFO] Snapshot saved: {snap}")

    # ── Cleanup ────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
        print(f"[INFO] Video saved to {cfg.OUTPUT_PATH}")

    cv2.destroyAllWindows()
    analytics.save_csv()


    if last_valid_frame is not None:                          # ← guard
        analytics.save_heatmap_variants(
            last_frame=last_valid_frame, out_dir="output"     # ← fixed var name
        )
    else:
        print("[WARN] No valid frame captured — skipping heatmap export")

    # ── Final Report ───────────────────────────────────────────────
    print("\n" + "=" * 45)
    print("           TRACKING SUMMARY")
    print("=" * 45)
    print(f"  Total Frames Processed : {analytics.frame_count}")
    print(f"  Total Unique People    : {analytics.total_unique}")
    print(f"  Average FPS            : {analytics.get_avg_fps():.1f}")
    print("-" * 45)
    print("  Zone Visit Totals:")
    for name, zone in zone_mgr.zones.items():
        print(f"    {name:<12}: {zone.total_visits} visits")
    print("=" * 45)


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    cfg  = Config()
    run(cfg, args)