#!/usr/bin/env python3
"""
Математично обґрунтований вибір оптимальної моделі YOLOv8.

Критерій: зважена композитна оцінка з обмеженням на продуктивність.

    S(m) = α · F1(m) + β · min(FPS(m) / FPS_target, 1.0)

де:
    α = 0.7  — вага якості детекції (пріоритетний критерій)
    β = 0.3  — вага продуктивності (β = 1 − α)
    FPS_target = 30  — цільова частота кадрів (NFR-02)
    FPS насичується при FPS_target: приріст понад 30 FPS
    не покращує якість потокового відображення (MJPEG ≤ 30 fps).

Usage:
    conda activate bkr
    python experiments/model_selection.py

    # Для підсумкової таблиці на основі всіх eval-файлів:
    python experiments/model_selection.py --all-evals
"""

import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ── параметри критерію ────────────────────────────────────────────────────────
ALPHA      = 0.7    # вага F1
BETA       = 0.3    # вага FPS
FPS_MIN    = 15.0   # жорстке обмеження (реальний час, NFR-01)
FPS_TARGET = 30.0   # насичення FPS-виграшу


def composite_score(f1: float, fps: float) -> float:
    fps_norm = min(fps / FPS_TARGET, 1.0)
    return ALPHA * f1 + BETA * fps_norm


OWN_DIR  = HERE / "results" / "own_video"
MOT17_DIR = HERE / "results" / "mot17"


def load_benchmark() -> dict:
    """Завантажує FPS із benchmark_results.json."""
    p = OWN_DIR / "benchmark_results.json"
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    return {r["model"]: r for r in data}


def load_eval(model_name: str) -> dict | None:
    """Завантажує eval_<model>.json."""
    p = OWN_DIR / f"eval_{model_name}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def load_mot17_evals(model_name: str) -> list[dict]:
    """Збирає всі mot17_*_<model>.json для моделі."""
    results = []
    for p in sorted(MOT17_DIR.glob(f"mot17_*_{model_name}.json")):
        with open(p) as f:
            results.append(json.load(f))
    return results


# ── форматування ──────────────────────────────────────────────────────────────

def fmt_row(name, fps, fps_ok, f1, score, best=False):
    mark = " ◄ ОБРАНО" if best else ""
    fps_flag = "✓" if fps_ok else "✗"
    return (f"  {name:<12} {fps:>6.1f} {fps_flag}  {f1:>6.3f}  {score:>7.4f}{mark}")


def run(all_evals: bool = False):
    bench = load_benchmark()
    models = ["yolov8n", "yolov8s", "yolov8m"]

    print("=" * 65)
    print("  Вибір оптимальної моделі YOLOv8 (критерій S)")
    print("=" * 65)
    print(f"\n  Формула : S(m) = {ALPHA}·F1 + {BETA}·min(FPS/{FPS_TARGET:.0f}, 1.0)")
    print(f"  Обмеження: FPS ≥ {FPS_MIN:.0f} (жорстке, NFR-01)\n")
    print(f"  {'Модель':<12} {'FPS':>6}    {'F1':>6}  {'S(m)':>7}")
    print("  " + "─" * 42)

    rows = []
    for m in models:
        b = bench.get(m)
        e = load_eval(m)
        if b is None or e is None:
            print(f"  {m:<12}  — дані відсутні")
            continue
        fps  = b["avg_fps"]
        f1   = e["f1"]
        fps_ok = fps >= FPS_MIN
        score = composite_score(f1, fps) if fps_ok else 0.0
        rows.append((m, fps, fps_ok, f1, score))

    if not rows:
        print("  Немає даних. Спочатку запустіть benchmark.py та eval_detector.py")
        return

    best_model = max(rows, key=lambda r: r[4])
    for r in rows:
        print(fmt_row(*r, best=(r[0] == best_model[0])))

    print("\n" + "─" * 65)
    name, fps, fps_ok, f1, score = best_model
    print(f"\n  Результат: оптимальна модель — {name.upper()}")
    print(f"    FPS  = {fps:.1f}  ({'≥' if fps_ok else '<'} {FPS_MIN:.0f}, обмеження {'виконано' if fps_ok else 'НЕ виконано'})")
    print(f"    F1   = {f1:.3f}")
    print(f"    S(m) = {score:.4f}")

    # ── MOT17 результати (якщо є) ──
    if all_evals:
        print("\n" + "=" * 65)
        print("  Результати на послідовностях MOT17")
        print("=" * 65)
        for m in models:
            mot_evals = load_mot17_evals(m)
            if not mot_evals:
                continue
            print(f"\n  Модель: {m}")
            print(f"  {'Послідовність':<25} {'GT':>5} {'Prec':>6} {'Rec':>6} {'F1':>6}")
            print("  " + "─" * 50)
            total_tp = total_fp = total_fn = total_gt = 0
            for r in mot_evals:
                total_tp += r["total_TP"]
                total_fp += r["total_FP"]
                total_fn += r["total_FN"]
                total_gt += r["total_GT"]
                print(f"  {r['sequence']:<25} {r['total_GT']:>5} "
                      f"{r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f}")
            # macro average
            prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
            rec  = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
            f1_avg = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            print("  " + "─" * 50)
            print(f"  {'СЕРЕДНЄ (micro avg)':<25} {total_gt:>5} "
                  f"{prec:>6.3f} {rec:>6.3f} {f1_avg:>6.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all-evals", action="store_true",
                   help="Показати також MOT17-результати")
    args = p.parse_args()
    run(args.all_evals)
