#!/usr/bin/env python3
"""
Supermarket People Recognition & Tracking System
================================================
YOLOv8    — person detection
ByteTrack — multi-object tracking
"""

import cv2
import time
import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from config     import Config
from tracker    import PersonTracker
from zones      import ZoneManager
from analytics  import Analytics
from visualizer import Visualizer


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supermarket People Tracking — YOLOv8 + ByteTrack"
    )
    parser.add_argument("--source",   type=str, default=None,
                        help="Video path or camera index (overrides config)")
    parser.add_argument("--model",    type=str, default=None,
                        help="YOLOv8 model path (overrides config)")
    parser.add_argument("--no-save",  action="store_true",
                        help="Do not save annotated output video")
    parser.add_argument("--heatmap",  action="store_true",
                        help="Show heatmap overlay from the first frame")
    parser.add_argument("--headless", action="store_true",
                        help="Run without display window (batch mode)")
    parser.add_argument("--out-dir",  type=str, default="output",
                        help="Root folder for all outputs (default: output/)")
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Output directory
# ──────────────────────────────────────────────────────────────────────

def make_run_dir(root: str) -> Path:
    """
    Creates a timestamped subfolder for this run.

        output/
        └── 2024-01-15_14-30-22/
            ├── annotated.mp4
            ├── analytics.csv
            ├── heatmap_clean.png
            ├── heatmap_overlay.png
            ├── heatmap_raw.png
            ├── snapshot_000042.jpg   (if S pressed)
            └── run_info.txt
    """
    ts      = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(root) / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_info(run_dir: Path, cfg: Config, args: argparse.Namespace,
                  frame_w: int, frame_h: int, fps_src: float) -> None:
    path = run_dir / "run_info.txt"
    lines = [
        "=" * 50,
        "  Run configuration",
        "=" * 50,
        f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Source     : {args.source or cfg.SOURCE}",
        f"  Resolution : {frame_w} x {frame_h}",
        f"  Source FPS : {fps_src:.1f}",
        f"  Model      : {args.model or cfg.MODEL_PATH}",
        f"  Confidence : {cfg.CONFIDENCE}",
        f"  IoU thresh : {cfg.IOU_THRESHOLD}",
        f"  Device     : {cfg.DEVICE}",
        f"  Zones      : {list(cfg.ZONES.keys())}",
        f"  Save video : {not args.no_save}",
        f"  Headless   : {args.headless}",
        "=" * 50,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OUTPUT] Run info     → {path}")


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def open_capture(source) -> cv2.VideoCapture:
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


def build_writer(path: Path, frame_w: int, frame_h: int,
                 fps: float) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        print(f"[WARNING] VideoWriter failed to open {path}")
    return writer


# ──────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────

def run(cfg: Config, args: argparse.Namespace) -> None:

    # ── Video source ───────────────────────────────────────────────
    source  = args.source if args.source is not None else cfg.SOURCE
    cap     = open_capture(source)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Source     : {source}")
    print(f"[INFO] Resolution : {frame_w}×{frame_h}")
    print(f"[INFO] FPS        : {src_fps:.1f}")
    print(f"[INFO] Frames     : {total if total > 0 else 'live'}")

    # ── Output directory ───────────────────────────────────────────
    run_dir = make_run_dir(args.out_dir)
    print(f"[OUTPUT] Directory    → {run_dir}/")

    # ── Sub-systems ────────────────────────────────────────────────
    model_path = args.model if args.model else cfg.MODEL_PATH
    tracker    = PersonTracker(model_path, cfg.CONFIDENCE,
                               cfg.IOU_THRESHOLD, cfg.DEVICE, tracker_cfg=cfg.TRACKER_CFG,)
    zone_mgr   = ZoneManager(cfg.ZONES, frame_w, frame_h)
    analytics = Analytics(
        dwell_alert  = cfg.DWELL_ALERT_SECONDS,
        max_people   = cfg.MAX_PEOPLE_ALERT,
        blob_factor  = cfg.HEATMAP_BLOB_FACTOR,   # ← передати з конфігу
        min_radius   = cfg.HEATMAP_MIN_RADIUS,)    
    analytics.init_heatmap(frame_h, frame_w)
    visualizer = Visualizer(cfg)

    # ── VideoWriter ────────────────────────────────────────────────
    writer      = None
    video_path  = run_dir / "annotated.mp4"
    if not args.no_save:
        writer = build_writer(video_path, frame_w, frame_h, src_fps)
        print(f"[OUTPUT] Video        → {video_path}")

    save_run_info(run_dir, cfg, args, frame_w, frame_h, src_fps)

    # ── Runtime state ──────────────────────────────────────────────
    show_heatmap     = args.heatmap or cfg.SHOW_HEATMAP
    prev_time        = time.perf_counter()
    frame_idx        = 0
    last_clean_frame = None          # clean (un-annotated) frame for heatmap export
    snap_count       = 0

    print("\n  H = toggle heatmap   S = screenshot   Q = quit\n")

    # ── Main loop ──────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        frame_idx       += 1
        last_clean_frame = frame.copy()   # store before any annotation

        # ── Detection + Tracking ──────────────────────────────────
        tracks = tracker.predict(frame)

        # ── Zone analysis ─────────────────────────────────────────
        zone_map = zone_mgr.update(tracks)

        # ── Analytics ─────────────────────────────────────────────
        t_now     = time.perf_counter()
        fps       = 1.0 / max(t_now - prev_time, 1e-6)
        prev_time = t_now

        active_ids = analytics.update(tracks, zone_map, fps)
        alerts     = analytics.get_alerts(active_ids, len(tracks))

        # ── Rendering ─────────────────────────────────────────────
        display = frame.copy()

        if show_heatmap:
            display = analytics.render_heatmap_overlay(display)

        if cfg.SHOW_ZONES:
            display = zone_mgr.draw(display)

        display = visualizer.draw_tracks(display, tracks, analytics)
        display = visualizer.draw_stats(display, len(tracks),
                                        analytics, alerts)

        # FPS counter (top-right corner)
        fps_label      = f"FPS: {fps:.1f}"
        (fw_txt, _), _ = cv2.getTextSize(
            fps_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(display, fps_label,
                    (frame_w - fw_txt - 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

        # ── Write to disk ─────────────────────────────────────────
        if writer and writer.isOpened():
            writer.write(display)

        # ── Display + keyboard ────────────────────────────────────
        if not args.headless:
            cv2.imshow("Supermarket Tracker  (H=heatmap  S=snap  Q=quit)",
                       display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("[INFO] Quit by user.")
                break

            elif key == ord("h"):
                show_heatmap = not show_heatmap
                print(f"[UI] Heatmap {'ON' if show_heatmap else 'OFF'}")

            elif key == ord("s"):
                snap_count += 1
                snap_path   = run_dir / f"snapshot_{frame_idx:06d}.jpg"
                cv2.imwrite(str(snap_path), display)
                print(f"[OUTPUT] Snapshot     → {snap_path}")

    # ── Teardown ───────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ── Save all outputs ───────────────────────────────────────────
    _save_outputs(analytics, last_clean_frame, run_dir)

    # ── Final report ───────────────────────────────────────────────
    _print_summary(analytics, zone_mgr, run_dir, snap_count)


# ──────────────────────────────────────────────────────────────────────
# Output saving
# ──────────────────────────────────────────────────────────────────────

def _save_outputs(analytics: Analytics,
                  last_frame,
                  run_dir: Path) -> None:
    print(f"\n[OUTPUT] Saving results to {run_dir}/ ...")

    # CSV
    csv_path = run_dir / "analytics.csv"
    analytics.save_csv(str(csv_path), cfg.MIN_TRACK_DWELL_SEC)

    # Heatmap variants
    analytics.save_heatmap_variants(
        last_frame=last_frame,
        out_dir=str(run_dir),
    )


# ──────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────

def _print_summary(analytics: Analytics,
                   zone_mgr:  ZoneManager,
                   run_dir:   Path,
                   snap_count: int) -> None:

    avg_dwell = 0.0
    if analytics.seen_ids:
        avg_dwell = sum(
            analytics.get_dwell_time(tid) for tid in analytics.seen_ids
        ) / len(analytics.seen_ids)

    print("\n" + "=" * 47)
    print("  TRACKING SUMMARY")
    print("=" * 47)
    print(f"  Total Frames Processed : {analytics.frame_count}")
    print(f"  Total Unique People    : {analytics.total_unique}")
    print(f"  Average FPS            : {analytics.get_avg_fps():.1f}")
    print(f"  Avg Dwell Time         : {avg_dwell:.1f} s")
    print("-" * 47)
    print("  Zone Visit Totals:")
    for name, zone in zone_mgr.zones.items():
        bar_len = min(int(zone.total_visits / max(
            max(z.total_visits for z in zone_mgr.zones.values()), 1
        ) * 20), 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"    {name:<14} {bar}  {zone.total_visits} visits")
    print("-" * 47)
    print(f"  Output folder : {run_dir}/")
    print(f"    ├── annotated.mp4")
    print(f"    ├── analytics.csv")
    print(f"    ├── heatmap_clean.png")
    print(f"    ├── heatmap_overlay.png")
    print(f"    ├── heatmap_raw.png")
    if snap_count:
        print(f"    ├── snapshot_xxxxxx.jpg  (×{snap_count})")
    print(f"    └── run_info.txt")
    print("=" * 47 + "\n")


# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    cfg  = Config()
    run(cfg, args)