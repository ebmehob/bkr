#!/usr/bin/env python3
"""
КРОК 2 — оцінка моделі за збереженою GT-анотацією.
Запускай скільки завгодно разів з будь-якою моделлю.

Usage:
    python eval_detector.py --source input/videoplayback.mp4 --model models/yolov8n.pt
    python eval_detector.py --source input/videoplayback.mp4 --model models/yolov8s.pt
    python eval_detector.py --source input/videoplayback.mp4 --model models/yolov8m.pt

Результати зберігаються у experiments/results/own_video/eval_<model_name>.json
"""

import json, argparse, sys
from pathlib import Path

import numpy as np
import cv2

HERE    = Path(__file__).resolve().parent   # experiments/
ROOT    = HERE.parent                       # BKR/
sys.path.insert(0, str(ROOT))

from config.settings import Config
from core.tracker import PersonTracker

RESULTS_DIR   = HERE / "results" / "own_video"
GT_FILE       = RESULTS_DIR / "gt_annotations.json"
IOU_THRESHOLD = 0.4


def iou(boxA, boxB):
    """IoU між двома боксами [x1,y1,x2,y2]."""
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    aA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    aB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (aA + aB - inter)


def match_detections(gt_boxes, pred_boxes, iou_thresh=IOU_THRESHOLD):
    """
    Жадібне зіставлення pred → gt за IoU.
    Повертає (TP, FP, FN).
    """
    matched_gt = set()
    tp = 0
    for pred in pred_boxes:
        best_iou, best_idx = 0.0, -1
        for i, gt in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            score = iou(pred, gt)
            if score > best_iou:
                best_iou, best_idx = score, i
        if best_iou >= iou_thresh:
            tp += 1
            matched_gt.add(best_idx)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def run(source: str, model_path: str):
    if not GT_FILE.exists():
        print(f"Помилка: {GT_FILE} не знайдено. Спочатку запусти annotate_gt.py")
        return

    with open(GT_FILE) as f:
        gt_data = {int(k): v for k, v in json.load(f).items()}

    cfg = Config()
    tracker = PersonTracker(
        model_path=model_path,
        conf=cfg.CONFIDENCE,
        iou=cfg.IOU_THRESHOLD,
        device=cfg.DEVICE,
        tracker_cfg=cfg.TRACKER_CFG,
    )

    model_name = Path(model_path).stem
    cap = cv2.VideoCapture(source)

    total_tp = total_fp = total_fn = 0
    frame_results = []

    print(f"\nМодель: {model_path}")
    print(f"GT-кадрів: {len(gt_data)}")
    print(f"IoU-поріг: {IOU_THRESHOLD}\n")
    print(f"{'Frame':>7}  {'GT':>4}  {'Det':>4}  {'TP':>4}  {'FP':>4}  {'FN':>4}")
    print("─" * 42)

    for frame_no, gt_boxes in sorted(gt_data.items()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            continue

        tracks = tracker.predict(frame)
        pred_boxes = [[int(t.tlbr[0]), int(t.tlbr[1]),
                       int(t.tlbr[2]), int(t.tlbr[3])] for t in tracks]

        tp, fp, fn = match_detections(gt_boxes, pred_boxes)
        total_tp += tp; total_fp += fp; total_fn += fn

        frame_results.append({
            "frame": frame_no,
            "gt_count":   len(gt_boxes),
            "pred_count": len(pred_boxes),
            "TP": tp, "FP": fp, "FN": fn,
        })
        print(f"{frame_no:>7}  {len(gt_boxes):>4}  {len(pred_boxes):>4}  {tp:>4}  {fp:>4}  {fn:>4}")

    cap.release()

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0
    total_gt  = total_tp + total_fn

    print("─" * 42)
    print(f"{'TOTAL':>7}  {total_gt:>4}  {total_tp+total_fp:>4}  {total_tp:>4}  {total_fp:>4}  {total_fn:>4}")
    print()
    print(f"  Precision : {precision:.3f}  ({total_tp}/{total_tp+total_fp})")
    print(f"  Recall    : {recall:.3f}  ({total_tp}/{total_tp+total_fn})")
    print(f"  F1        : {f1:.3f}")
    print()
    print("─── MOTA ─────────────────────────────────────────")
    print(f"  GT детекцій (TP+FN) = {total_gt}")
    print(f"  FP = {total_fp}, FN = {total_fn}")
    print(f"  Залишилось додати: ID-switch (дивись annotated.mp4)")
    print()
    print("  Формула: MOTA = 1 - (FN + FP + ID_sw) / GT")
    for id_sw in [0, 1, 2, 3, 5]:
        mota = 1 - (total_fn + total_fp + id_sw) / max(total_gt, 1)
        print(f"    ID_sw={id_sw}  →  MOTA = {mota:.3f}")

    report = {
        "model":      model_path,
        "model_name": model_name,
        "iou_threshold": IOU_THRESHOLD,
        "frames_evaluated": len(frame_results),
        "total_TP": total_tp, "total_FP": total_fp, "total_FN": total_fn,
        "total_GT": total_gt,
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "frames": frame_results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"eval_{model_name}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Збережено → {out.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",  required=True)
    p.add_argument("--model",   required=True)
    args = p.parse_args()
    run(args.source, args.model)
