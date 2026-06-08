#!/usr/bin/env python3
"""
FPS benchmark: yolov8n / yolov8s / yolov8m.

Usage (з будь-якої директорії):
    conda activate bkr
    python experiments/benchmark.py --source input/videoplayback.mp4

Результат → experiments/results/own_video/benchmark_results.json
"""

import json, time, argparse, sys
from pathlib import Path

import cv2
import numpy as np

# ── шляхи ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent          # experiments/
ROOT = HERE.parent                              # BKR/
sys.path.insert(0, str(ROOT))

from config.settings import Config
from core.tracker import PersonTracker

MODELS = [
    ("yolov8n", ROOT / "models" / "yolov8n.pt"),
    ("yolov8s", ROOT / "models" / "yolov8s.pt"),
    ("yolov8m", ROOT / "models" / "yolov8m.pt"),
]
OUT_FILE = HERE / "results" / "own_video" / "benchmark_results.json"


def run_benchmark(source: str, max_frames: int = 200):
    results = []
    cap_test = cv2.VideoCapture(source)
    total_frames = int(cap_test.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_test.release()
    frames_to_process = min(max_frames, total_frames)
    print(f"Video: {source}  |  Frames to process: {frames_to_process}\n")

    for model_name, model_path in MODELS:
        if not model_path.exists():
            print(f"[SKIP] {model_path} not found")
            continue

        cfg = Config()
        tracker = PersonTracker(
            model_path=str(model_path),
            conf=cfg.CONFIDENCE,
            iou=cfg.IOU_THRESHOLD,
            device=cfg.DEVICE,
            tracker_cfg=cfg.TRACKER_CFG,
        )

        cap = cv2.VideoCapture(source)
        frame_times = []
        detections_per_frame = []
        frame_idx = 0

        print(f"Running {model_name}...", end=" ", flush=True)
        t_total_start = time.perf_counter()

        while frame_idx < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            tracks = tracker.predict(frame)
            t1 = time.perf_counter()
            frame_times.append(t1 - t0)
            detections_per_frame.append(len(tracks))
            frame_idx += 1

        t_total = time.perf_counter() - t_total_start
        cap.release()

        avg_ms   = np.mean(frame_times) * 1000
        fps      = 1.0 / np.mean(frame_times)
        min_fps  = 1.0 / np.max(frame_times)
        max_fps  = 1.0 / np.min(frame_times)
        avg_dets = np.mean(detections_per_frame)

        print(f"FPS={fps:.1f}  avg_ms={avg_ms:.1f}  dets/frame={avg_dets:.1f}")

        results.append({
            "model":            model_name,
            "model_path":       str(model_path),
            "frames_processed": frame_idx,
            "total_sec":        round(t_total, 2),
            "avg_fps":          round(fps, 1),
            "min_fps":          round(min_fps, 1),
            "max_fps":          round(max_fps, 1),
            "avg_ms_per_frame": round(avg_ms, 1),
            "avg_detections":   round(float(avg_dets), 2),
        })

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved → {OUT_FILE}")
    print(f"\n{'Model':<12} {'FPS':>7} {'ms/frame':>10} {'dets/f':>8}")
    print("-" * 42)
    for r in results:
        print(f"{r['model']:<12} {r['avg_fps']:>7.1f}"
              f" {r['avg_ms_per_frame']:>10.1f} {r['avg_detections']:>8.2f}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",     required=True, help="Шлях до відео")
    p.add_argument("--max-frames", type=int, default=200)
    args = p.parse_args()
    run_benchmark(args.source, args.max_frames)
