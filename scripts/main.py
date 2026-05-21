#!/usr/bin/env python3
"""
Supermarket People Tracking — CLI runner
Usage:  python scripts/main.py --source input/video.mp4
        python scripts/main.py --source 0 --headless
"""

import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path when running from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from config.settings import Config
from core.analytics  import Analytics
from core.tracker    import PersonTracker
from core.visualizer import Visualizer
from core.zones      import ZoneManager


# ── CLI ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supermarket People Tracking — YOLOv8 + ByteTrack",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",   type=str, default=None,
        help="Video file path or camera index (0, 1, …)",
    )
    parser.add_argument(
        "--model",    type=str, default=None,
        help="YOLOv8 model path — overrides config",
    )
    parser.add_argument(
        "--out-dir",  type=str, default=None,
        help="Root output folder — overrides config OUTPUT_DIR",
    )
    parser.add_argument(
        "--heatmap",  action="store_true",
        help="Show heatmap overlay from the first frame",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without a display window (batch / server mode)",
    )
    parser.add_argument(
        "--no-save",  action="store_true",
        help="Do not write annotated output video",
    )
    return parser.parse_args()


# ── Run-directory helpers ─────────────────────────────────────────────

def make_run_dir(root: Path) -> Path:
    run_dir = root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_info(run_dir: Path, cfg: Config, args: argparse.Namespace,
                  source: str, frame_w: int, frame_h: int, fps: float) -> None:
    lines = [
        "=" * 50,
        "  Run configuration",
        "=" * 50,
        f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Source     : {source}",
        f"  Resolution : {frame_w} x {frame_h}",
        f"  Source FPS : {fps:.1f}",
        f"  Model      : {args.model or cfg.MODEL_PATH}",
        f"  Confidence : {cfg.CONFIDENCE}",
        f"  IoU thresh : {cfg.IOU_THRESHOLD}",
        f"  Device     : {cfg.DEVICE}",
        f"  Zones      : {list(cfg.ZONES.keys())}",
        f"  Save video : {not args.no_save}",
        f"  Headless   : {args.headless}",
        "=" * 50,
    ]
    path = run_dir / "run_info.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OUTPUT] Run info      → {path}")


# ── Video I/O helpers ─────────────────────────────────────────────────

def open_capture(source: str) -> cv2.VideoCapture:
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source!r}")
    return cap


def build_writer(path: Path, frame_w: int, frame_h: int,
                 fps: float) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_w, frame_h),
    )
    if not writer.isOpened():
        print(f"[WARNING] VideoWriter failed to open: {path}")
    return writer


# ── Save outputs ──────────────────────────────────────────────────────

def save_outputs(analytics: Analytics, last_frame, run_dir: Path,
                 min_dwell: float) -> None:
    print(f"\n[OUTPUT] Saving results → {run_dir}/")
    analytics.save_csv(str(run_dir / "analytics.csv"), min_dwell=min_dwell)
    analytics.save_heatmap_variants(last_frame=last_frame, out_dir=str(run_dir))
    analytics.save_timeline_csv(str(run_dir / "timeline.csv"))
    analytics.save_summary_json(str(run_dir / "summary.json"))


# ── Summary report ────────────────────────────────────────────────────

def print_summary(analytics: Analytics, zone_mgr: ZoneManager,
                  run_dir: Path, snap_count: int) -> None:

    avg_dwell = (
        sum(analytics.get_dwell_time(tid) for tid in analytics.seen_ids)
        / len(analytics.seen_ids)
    ) if analytics.seen_ids else 0.0

    max_visits = max(
        (z.total_visits for z in zone_mgr.zones.values()), default=1
    )

    print("\n" + "=" * 47)
    print("  TRACKING SUMMARY")
    print("=" * 47)
    print(f"  Frames processed  : {analytics.frame_count}")
    print(f"  Unique people     : {analytics.total_unique}")
    print(f"  Average FPS       : {analytics.get_avg_fps():.1f}")
    print(f"  Avg dwell time    : {avg_dwell:.1f} s")
    print("-" * 47)
    print("  Zone visit totals:")

    for name, zone in zone_mgr.zones.items():
        filled  = min(round(zone.total_visits / max(max_visits, 1) * 20), 20)
        bar     = "█" * filled + "░" * (20 - filled)
        print(f"    {name:<16} {bar}  {zone.total_visits}")

    print("-" * 47)
    print(f"  Output → {run_dir}/")
    print(f"    ├── annotated.mp4")
    print(f"    ├── analytics.csv")
    print(f"    ├── timeline.csv")
    print(f"    ├── summary.json")
    print(f"    ├── heatmap_clean.png")
    print(f"    ├── heatmap_overlay.png")
    print(f"    ├── heatmap_raw.png")
    if snap_count:
        print(f"    ├── snapshot_xxxxxx.jpg  ×{snap_count}")
    print(f"    └── run_info.txt")
    print("=" * 47 + "\n")


# ── Main pipeline ─────────────────────────────────────────────────────

def run(cfg: Config, args: argparse.Namespace) -> None:

    # ── Resolve source ────────────────────────────────────────────────
    if args.source:
        source = args.source
    else:
        # Fall back to first video found in input/
        candidates = sorted(cfg.INPUT_DIR.glob("*.mp4"))
        if not candidates:
            raise RuntimeError(
                "No --source given and no .mp4 files found in input/"
            )
        source = str(candidates[0])
        print(f"[INFO] No --source given, using: {source}")

    # ── Open capture ──────────────────────────────────────────────────
    cap     = open_capture(source)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Source     : {source}")
    print(f"[INFO] Resolution : {frame_w} × {frame_h}")
    print(f"[INFO] FPS        : {fps_src:.1f}")
    print(f"[INFO] Frames     : {total if total > 0 else 'live'}")

    # ── Output directory ──────────────────────────────────────────────
    out_root = Path(args.out_dir) if args.out_dir else cfg.OUTPUT_DIR
    run_dir  = make_run_dir(out_root)
    print(f"[OUTPUT] Directory → {run_dir}/")

    # ── Sub-systems ───────────────────────────────────────────────────
    tracker = PersonTracker(
        args.model or cfg.MODEL_PATH,
        cfg.CONFIDENCE,
        cfg.IOU_THRESHOLD,
        cfg.DEVICE,
        cfg.TRACKER_CFG,
    )
    zone_mgr  = ZoneManager(cfg.ZONES, frame_w, frame_h)
    analytics = Analytics(
        dwell_alert = cfg.DWELL_ALERT_SECONDS,
        max_people  = cfg.MAX_PEOPLE_ALERT,
        blob_factor = cfg.HEATMAP_BLOB_FACTOR,
        min_radius  = cfg.HEATMAP_MIN_RADIUS,
    )
    analytics.init_heatmap(frame_h, frame_w)
    visualizer = Visualizer(cfg)

    # ── Video writer ──────────────────────────────────────────────────
    writer     = None
    video_path = run_dir / "annotated.mp4"
    if not args.no_save:
        writer = build_writer(video_path, frame_w, frame_h, fps_src)
        print(f"[OUTPUT] Video     → {video_path}")

    save_run_info(run_dir, cfg, args, source, frame_w, frame_h, fps_src)

    # ── Runtime state ─────────────────────────────────────────────────
    show_heatmap     = args.heatmap or cfg.SHOW_HEATMAP
    prev_time        = time.perf_counter()
    frame_idx        = 0
    last_clean_frame = None
    snap_count       = 0

    if not args.headless:
        print("\n  H = toggle heatmap   S = screenshot   Q = quit\n")

    # ── Main loop ─────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        frame_idx       += 1
        last_clean_frame = frame.copy()

        # Detection + tracking
        tracks   = tracker.predict(frame)
        zone_map = zone_mgr.update(tracks)

        # Analytics
        now       = time.perf_counter()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        active_ids = analytics.update(tracks, zone_map, fps)
        alerts     = analytics.get_alerts(active_ids, len(tracks))

        # Compose display frame
        display = frame.copy()
        if show_heatmap:
            display = analytics.render_heatmap_overlay(display)
        if cfg.SHOW_ZONES:
            display = zone_mgr.draw(display)

        display = visualizer.draw_tracks(display, tracks, analytics)
        display = visualizer.draw_stats(display, len(tracks), analytics, alerts)

        # FPS counter (top-right)
        fps_label      = f"FPS: {fps:.1f}"
        (fw_txt, _), _ = cv2.getTextSize(
            fps_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2,
        )
        cv2.putText(
            display, fps_label, (frame_w - fw_txt - 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
        )

        # Write frame
        if writer and writer.isOpened():
            writer.write(display)

        # Display + keyboard
        if not args.headless:
            cv2.imshow("Supermarket Tracker  (H=heatmap  S=snap  Q=quit)", display)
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
                print(f"[OUTPUT] Snapshot  → {snap_path}")

    # ── Teardown ──────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    save_outputs(analytics, last_clean_frame, run_dir, cfg.MIN_TRACK_DWELL_SEC)
    print_summary(analytics, zone_mgr, run_dir, snap_count)


# ── Entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    cfg  = Config()
    run(cfg, args)