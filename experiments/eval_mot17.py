#!/usr/bin/env python3
"""
Оцінка детектора на послідовності MOT17.

MOT17 GT-формат (gt/gt.txt):
    frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility
    class=1 → pedestrian  |  visibility ≥ 0.25 — стандартний поріг

Usage:
    conda activate bkr
    python experiments/eval_mot17.py \
        --seq input/MOT17/MOT17-04-DPM \
        --model models/yolov8s.pt \
        [--n-frames 30] [--iou 0.5]

Результат → experiments/mot17_<seq>_<model>.json
"""

import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from config.settings import Config
from core.tracker import PersonTracker


IOU_THRESHOLD = 0.4
MOT17_PERSON_CLASS = 1
MIN_VISIBILITY     = 0.25


# ── GT ───────────────────────────────────────────────────────────────────────

def load_mot17_gt(gt_path: Path) -> dict[int, list[list[int]]]:
    """
    Повертає dict {frame_no: [[x1,y1,x2,y2], ...]}
    Залишає лише class=1 (pedestrian) з visibility ≥ MIN_VISIBILITY.
    """
    gt: dict[int, list] = {}
    with open(gt_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 9:
                continue
            frame   = int(parts[0])
            cls     = int(parts[7])
            vis     = float(parts[8])
            if cls != MOT17_PERSON_CLASS or vis < MIN_VISIBILITY:
                continue
            x, y, w, h = (float(p) for p in parts[2:6])
            box = [int(x), int(y), int(x + w), int(y + h)]
            gt.setdefault(frame, []).append(box)
    return gt


# ── IoU + matching ─────────────────────────────────────────────────────────────

def iou(a, b) -> float:
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    aA = (a[2] - a[0]) * (a[3] - a[1])
    aB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aA + aB - inter)


def match_detections(gt_boxes, pred_boxes, iou_thresh=IOU_THRESHOLD):
    matched = set()
    tp = 0
    for pred in pred_boxes:
        best, bidx = 0.0, -1
        for i, gt in enumerate(gt_boxes):
            if i in matched:
                continue
            s = iou(pred, gt)
            if s > best:
                best, bidx = s, i
        if best >= iou_thresh:
            tp += 1
            matched.add(bidx)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


# ── main ──────────────────────────────────────────────────────────────────────

def run(seq_dir: str, model_path: str, n_frames: int, iou_thresh: float):
    seq_path = Path(seq_dir)
    gt_file  = seq_path / "gt" / "gt.txt"
    img_dir  = seq_path / "img1"

    if not gt_file.exists():
        print(f"Помилка: {gt_file} не знайдено"); return
    if not img_dir.exists():
        print(f"Помилка: {img_dir} не знайдено"); return

    # ── завантаження GT ──
    all_gt = load_mot17_gt(gt_file)
    all_frames = sorted(all_gt.keys())
    total_frames = len(all_frames)
    print(f"Послідовність : {seq_path.name}")
    print(f"GT кадрів     : {total_frames}  (усього GT боксів: "
          f"{sum(len(v) for v in all_gt.values())})")

    # ── рівномірне семплювання ──
    step = max(1, total_frames // n_frames)
    sampled = sorted(all_frames[::step][:n_frames])
    print(f"Семплюємо     : {len(sampled)} кадрів (крок ~{step})")

    # ── ініціалізація детектора (без трекінгу — лише детекція) ──
    cfg = Config()
    from ultralytics import YOLO
    model = YOLO(model_path)
    model_name = Path(model_path).stem
    device = cfg.DEVICE
    conf   = cfg.CONFIDENCE
    print(f"Модель        : {model_path}  device={device}  conf={conf}\n")

    # ── зображення MOT17 — пронумеровані PNG: 000001.jpg ──
    imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    # frame_no у GT починається з 1
    frame_map = {i + 1: p for i, p in enumerate(imgs)}

    total_tp = total_fp = total_fn = total_gt_count = 0
    frame_results = []

    print(f"{'Frame':>7}  {'GT':>4}  {'Det':>4}  {'TP':>4}  {'FP':>4}  {'FN':>4}")
    print("─" * 42)

    for frame_no in sampled:
        gt_boxes = all_gt.get(frame_no, [])
        img_path = frame_map.get(frame_no)
        if img_path is None:
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        results = model.predict(
            source=frame,
            conf=conf,
            iou=cfg.IOU_THRESHOLD,
            classes=[0],   # person
            device=device,
            verbose=False,
        )
        pred_boxes = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes.xyxy.cpu().numpy():
                pred_boxes.append([int(b) for b in box])

        tp, fp, fn = match_detections(gt_boxes, pred_boxes, iou_thresh)
        total_tp += tp; total_fp += fp; total_fn += fn
        total_gt_count += len(gt_boxes)

        frame_results.append({
            "frame": frame_no, "gt": len(gt_boxes), "det": len(pred_boxes),
            "TP": tp, "FP": fp, "FN": fn,
        })
        print(f"{frame_no:>7}  {len(gt_boxes):>4}  {len(pred_boxes):>4}  "
              f"{tp:>4}  {fp:>4}  {fn:>4}")

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print("─" * 42)
    print(f"\n  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  GT боксів : {total_gt_count}")

    report = {
        "sequence":        seq_path.name,
        "model":           model_path,
        "model_name":      model_name,
        "iou_threshold":   iou_thresh,
        "n_frames":        len(sampled),
        "total_GT":        total_gt_count,
        "total_TP":        total_tp,
        "total_FP":        total_fp,
        "total_FN":        total_fn,
        "precision":       round(precision, 4),
        "recall":          round(recall, 4),
        "f1":              round(f1, 4),
        "frames":          frame_results,
    }
    mot17_dir = HERE / "results" / "mot17"
    mot17_dir.mkdir(parents=True, exist_ok=True)
    out = mot17_dir / f"mot17_{seq_path.name}_{model_name}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Збережено → {out}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seq",       required=True,  help="Шлях до seq: input/MOT17/MOT17-04-DPM")
    p.add_argument("--model",     required=True,  help="Шлях до моделі: models/yolov8s.pt")
    p.add_argument("--n-frames",  type=int, default=30, help="Кількість кадрів для оцінки")
    p.add_argument("--iou",       type=float, default=IOU_THRESHOLD)
    args = p.parse_args()
    run(args.seq, args.model, args.n_frames, args.iou)
