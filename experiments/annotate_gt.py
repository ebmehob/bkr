#!/usr/bin/env python3
"""
КРОК 1 — одноразова анотація ground truth.
Малюєш прямокутники мишкою навколо кожної людини.
Результат → experiments/gt_annotations.json

Управління:
  Ліва кнопка (drag)  — намалювати бокс
  Z                   — скасувати останній бокс
  ENTER / SPACE       — підтвердити кадр і перейти до наступного
  Q                   — зберегти і вийти

Usage (з кореня BKR або звідки завгодно):
    conda activate bkr
    python experiments/annotate_gt.py --source input/videoplayback.mp4 --frames 25
"""

import json, sys, argparse
from pathlib import Path

import cv2

HERE     = Path(__file__).resolve().parent   # experiments/
ROOT     = HERE.parent                       # BKR/
OUT_FILE = HERE / "gt_annotations.json"

sys.path.insert(0, str(ROOT))


def pick_frames(total: int, n: int):
    step = max(1, total // n)
    return sorted(set(range(0, total, step)[:n]))


# ── mouse state ───────────────────────────────────────────────────────────────
state = {"drawing": False, "x0": 0, "y0": 0, "boxes": [], "tmp": None}

def mouse_cb(event, x, y, flags, param):
    s = param
    if event == cv2.EVENT_LBUTTONDOWN:
        s["drawing"] = True
        s["x0"], s["y0"] = x, y
        s["tmp"] = None
    elif event == cv2.EVENT_MOUSEMOVE and s["drawing"]:
        s["tmp"] = (s["x0"], s["y0"], x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        s["drawing"] = False
        x0, y0 = s["x0"], s["y0"]
        box = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
        if (box[2] - box[0]) > 10 and (box[3] - box[1]) > 10:
            s["boxes"].append(box)
        s["tmp"] = None


def draw_overlay(frame, boxes, tmp_box, idx, total):
    vis = frame.copy()
    hints = [
        "LMB drag = намалювати бокс",
        "Z = скасувати останній",
        "ENTER = підтвердити кадр",
        "Q = зберегти і вийти",
        f"Кадр {idx}/{total}",
        f"Боксів: {len(boxes)}",
    ]
    for i, h in enumerate(hints):
        cv2.putText(vis, h, (10, 28 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
    for b in boxes:
        cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
    if tmp_box:
        cv2.rectangle(vis, (tmp_box[0], tmp_box[1]),
                      (tmp_box[2], tmp_box[3]), (0, 200, 255), 1)
    return vis


def run(source: str, n_frames: int):
    cap = cv2.VideoCapture(source)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample = pick_frames(total, n_frames)
    print(f"Відео: {source}  ({total} кадрів)")
    print(f"Анотуємо {len(sample)} кадрів → {OUT_FILE}\n")

    # Продовжити з попереднього місця якщо файл існує
    existing = {}
    if OUT_FILE.exists():
        with open(OUT_FILE) as f:
            existing = {int(k): v for k, v in json.load(f).items()}
        print(f"Знайдено існуючі анотації: {len(existing)} кадрів — продовжуємо.\n")

    annotations = dict(existing)
    cv2.namedWindow("Annotate", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Annotate", 1280, 720)

    for idx, frame_no in enumerate(sample):
        if frame_no in annotations:
            print(f"  [{idx+1}/{len(sample)}] frame {frame_no} — вже є, пропускаємо")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            continue

        state["boxes"] = []
        state["tmp"] = None
        cv2.setMouseCallback("Annotate", mouse_cb, state)
        print(f"  [{idx+1}/{len(sample)}] frame {frame_no} — малюй бокси, ENTER щоб далі")

        while True:
            vis = draw_overlay(frame, state["boxes"], state["tmp"], idx + 1, len(sample))
            cv2.imshow("Annotate", vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):
                annotations[frame_no] = state["boxes"]
                print(f"    → збережено {len(state['boxes'])} боксів")
                break
            elif key in (ord('z'), ord('Z')):
                if state["boxes"]:
                    state["boxes"].pop()
            elif key in (ord('q'), ord('Q')):
                cap.release()
                cv2.destroyAllWindows()
                _save(annotations)
                return

    cap.release()
    cv2.destroyAllWindows()
    _save(annotations)


def _save(annotations):
    out = {str(k): v for k, v in sorted(annotations.items())}
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    total_boxes = sum(len(v) for v in out.values())
    print(f"\nЗбережено {len(out)} кадрів, {total_boxes} боксів → {OUT_FILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--frames", type=int, default=25)
    args = p.parse_args()
    run(args.source, args.frames)
