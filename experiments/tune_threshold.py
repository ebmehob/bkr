#!/usr/bin/env python3
"""
Grid search по CONFIDENCE і IOU_THRESHOLD.
Використовує вже готову gt_annotations.json — нічого анотувати заново.

Usage:
    python experiments/tune_threshold.py --source input/videoplayback.mp4 --model models/yolov8m.pt
"""

import json, sys, argparse
from pathlib import Path
from itertools import product

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from config.settings import Config
from core.tracker import PersonTracker

GT_FILE      = HERE / "gt_annotations.json"
OUT_FILE     = HERE / "tuning_results.json"
IOU_MATCH    = 0.35   # поріг зіставлення GT↔pred (не змінювати)


def iou_box(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if not inter:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def evaluate(tracks, gt_boxes):
    matched = set()
    tp = 0
    pred_boxes = [[int(t.tlbr[0]), int(t.tlbr[1]), int(t.tlbr[2]), int(t.tlbr[3])] for t in tracks]
    for pred in pred_boxes:
        best, bidx = 0.0, -1
        for i, gt in enumerate(gt_boxes):
            if i in matched: continue
            s = iou_box(pred, gt)
            if s > best: best, bidx = s, i
        if best >= IOU_MATCH:
            tp += 1
            matched.add(bidx)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def run(source: str, model_path: str):
    if not GT_FILE.exists():
        print(f"Помилка: {GT_FILE} не знайдено. Спочатку запусти annotate_gt.py")
        return

    with open(GT_FILE) as f:
        gt_data = {int(k): v for k, v in json.load(f).items()}

    # Сітка параметрів
    conf_values = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    iou_values  = [0.30, 0.40, 0.50, 0.60, 0.70]

    print(f"Model: {model_path}")
    print(f"GT кадрів: {len(gt_data)}  |  IoU match threshold: {IOU_MATCH}")
    print(f"Grid: {len(conf_values)} conf × {len(iou_values)} iou = {len(conf_values)*len(iou_values)} комбінацій\n")

    # Кешуємо кадри щоб не читати відео багато разів
    cap = cv2.VideoCapture(source)
    frames_cache = {}
    for frame_no in gt_data:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if ret:
            frames_cache[frame_no] = frame
    cap.release()
    print(f"Кадрів у кеші: {len(frames_cache)}\n")

    results = []
    best_f1 = 0
    best_cfg = None

    print(f"{'conf':>6}  {'iou_nms':>7}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'TP':>5}  {'FP':>5}  {'FN':>5}")
    print("─" * 62)

    for conf, iou_nms in product(conf_values, iou_values):
        cfg = Config()
        tracker = PersonTracker(
            model_path=model_path,
            conf=conf,
            iou=iou_nms,
            device=cfg.DEVICE,
            tracker_cfg=cfg.TRACKER_CFG,
        )

        total_tp = total_fp = total_fn = 0
        for frame_no, gt_boxes in sorted(gt_data.items()):
            if frame_no not in frames_cache:
                continue
            tracks = tracker.predict(frames_cache[frame_no])
            tp, fp, fn = evaluate(tracks, gt_boxes)
            total_tp += tp; total_fp += fp; total_fn += fn

        prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0
        rec  = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0

        marker = " ◄ best" if f1 > best_f1 else ""
        print(f"{conf:>6.2f}  {iou_nms:>7.2f}  {prec:>6.3f}  {rec:>6.3f}  {f1:>6.3f}"
              f"  {total_tp:>5}  {total_fp:>5}  {total_fn:>5}{marker}")

        results.append({
            "conf": conf, "iou_nms": iou_nms,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "TP": total_tp, "FP": total_fp, "FN": total_fn,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_cfg = {"conf": conf, "iou_nms": iou_nms,
                        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    print("\n" + "═" * 62)
    print(f"  Найкраща комбінація (за F1={best_f1:.3f}):")
    print(f"    CONFIDENCE    = {best_cfg['conf']}")
    print(f"    IOU_THRESHOLD = {best_cfg['iou_nms']}")
    print(f"    Precision={best_cfg['precision']}  Recall={best_cfg['recall']}  F1={best_cfg['f1']}")

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"best": best_cfg, "grid": results}, f, indent=2)
    print(f"\n  Збережено → {OUT_FILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--model",  default="models/yolov8m.pt")
    args = p.parse_args()
    run(args.source, args.model)
