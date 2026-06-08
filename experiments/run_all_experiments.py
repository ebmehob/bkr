#!/usr/bin/env python3
"""
Запуск усього експериментального конвеєру одною командою.

Виконує по порядку:
  1. FPS-бенчмарк (benchmark.py)          → benchmark_results.json
  2. Оцінка на власному відео (eval_detector.py) для всіх 3 моделей
  3. Оцінка на MOT17-послідовностях (eval_mot17.py) для yolov8s
  4. Вибір оптимальної моделі (model_selection.py)

Usage:
    conda activate bkr
    cd BKR
    python experiments/run_all_experiments.py \
        --source input/videoplayback.mp4 \
        --mot17-dir input/MOT17
"""

import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Послідовності MOT17 для тестування (статичні камери, різна щільність)
MOT17_SEQUENCES = [
    "MOT17-04-FRCNN",   # торговий центр, 60+ осіб, статична камера
    "MOT17-09-FRCNN",   # вулиця, мала щільність, статична камера
    "MOT17-02-FRCNN",   # вулиця, помірна щільність, статична камера
]
EVAL_MODEL = "models/yolov8s.pt"
ALL_MODELS = ["models/yolov8n.pt", "models/yolov8s.pt", "models/yolov8m.pt"]


def run_cmd(args: list[str], label: str):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable] + args,
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        print(f"  [УВАГА] Завершено з кодом {result.returncode}")
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",    default="input/videoplayback.mp4",
                   help="Основний відеофайл для тестування")
    p.add_argument("--mot17-dir", default="input/MOT17",
                   help="Директорія MOT17 (напр. input/MOT17)")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--skip-eval",      action="store_true")
    p.add_argument("--skip-mot17",     action="store_true")
    p.add_argument("--n-frames", type=int, default=30,
                   help="Кількість кадрів для MOT17-оцінки")
    args = p.parse_args()

    # ── 1. FPS бенчмарк ──────────────────────────────────────────────
    if not args.skip_benchmark:
        run_cmd(
            ["experiments/benchmark.py", "--source", args.source, "--max-frames", "200"],
            "КРОК 1: FPS-бенчмарк",
        )

    # ── 2. Оцінка детекції на власному відео (всі 3 моделі) ──────────
    if not args.skip_eval:
        for model in ALL_MODELS:
            model_name = Path(model).stem
            run_cmd(
                ["experiments/eval_detector.py",
                 "--source", args.source, "--model", model],
                f"КРОК 2: Оцінка {model_name} на {args.source}",
            )

    # ── 3. Оцінка на MOT17 ───────────────────────────────────────────
    if not args.skip_mot17:
        mot17_root = ROOT / args.mot17_dir
        if not mot17_root.exists():
            print(f"\n[ПРОПУСК] MOT17 не знайдено: {mot17_root}")
            print("  → Завантажте датасет (інструкція нижче)")
            print_mot17_instructions(mot17_root)
        else:
            for seq_name in MOT17_SEQUENCES:
                seq_path = mot17_root / seq_name
                if not seq_path.exists():
                    print(f"  [ПРОПУСК] {seq_name} не знайдено в {mot17_root}")
                    continue
                run_cmd(
                    ["experiments/eval_mot17.py",
                     "--seq", str(seq_path),
                     "--model", EVAL_MODEL,
                     "--n-frames", str(args.n_frames)],
                    f"КРОК 3: MOT17 {seq_name}",
                )

    # ── 4. Вибір оптимальної моделі ──────────────────────────────────
    run_cmd(
        ["experiments/model_selection.py", "--all-evals"],
        "КРОК 4: Вибір оптимальної моделі (критерій S)",
    )

    print("\n✓ Усі кроки завершено.")
    print("  Результати → experiments/*.json")


def print_mot17_instructions(mot17_root):
    print("""
┌─────────────────────────────────────────────────────────────────┐
│                 ЯК ЗАВАНТАЖИТИ MOT17                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Варіант 1 — офіційний сайт (безкоштовно, потрібна реєстрація) │
│    1. Зайдіть: https://motchallenge.net/data/MOT17/             │
│    2. Завантажте MOT17.zip (~5.5 GB) або окремі послідовності   │
│    3. Розпакуйте в BKR/input/MOT17/                             │
│                                                                 │
│  Варіант 2 — тільки потрібні кліпи (~150 MB кожен)              │
│    Прямі посилання після реєстрації на motchallenge.net:        │
│      MOT17-04  (торговий центр, 1050 кадрів)                    │
│      MOT17-09  (вулиця, 525 кадрів)                             │
│      MOT17-11  (вулиця, 900 кадрів)                             │
│                                                                 │
│  Очікувана структура:                                           │
│    BKR/input/MOT17/                                             │
│      MOT17-04-DPM/                                              │
│        img1/           ← кадри відео (000001.jpg ...)           │
│        gt/gt.txt       ← ground truth                           │
│        seqinfo.ini     ← метадані                               │
│      MOT17-09-DPM/                                              │
│        ...                                                      │
│                                                                 │
│  Альтернатива без реєстрації (GitHub):                          │
│    pip install gdown                                            │
│    # або через roboflow / kaggle:                               │
│    https://www.kaggle.com/datasets/awsaf49/mot17-dataset        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
