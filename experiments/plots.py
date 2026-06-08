#!/usr/bin/env python3
"""
Генерує всі графіки для розділу 4 звіту.

Usage:
    conda activate bkr
    cd BKR
    python experiments/plots.py
    python experiments/plots.py --data output/2026-05-21_13-15-05

Графіки зберігаються у experiments/plots/:
  fps_comparison.png       — FPS і мс/кадр по моделях
  composite_score.png      — зважена оцінка S(m)
  detection_metrics.png    — Precision/Recall/F1 по моделях
  recall_vs_density.png    — Recall залежно від щільності (MOT17)
  cross_scenario_f1.png    — F1 yolov8s на різних сценаріях
  occupancy_timeline.png   — завантаженість залу по часу
  zone_dwell.png           — час перебування у зонах
  zone_visits.png          — кількість відвідувань зон
  dwell_distribution.png   — розподіл часу перебування по треках
"""

import json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── стиль ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})

HERE      = Path(__file__).resolve().parent
OWN_DIR   = HERE / "results" / "own_video"
MOT17_DIR = HERE / "results" / "mot17"
OUT_DIR   = HERE / "plots"
OUT_DIR.mkdir(exist_ok=True)

BLUE   = "#2E86AB"
RED    = "#E84855"
GREEN  = "#3BB273"
ORANGE = "#F5A623"
GRAY   = "#7F8C8D"

MODELS       = ["yolov8n", "yolov8s", "yolov8m"]
MODEL_LABELS = ["YOLOv8n", "YOLOv8s", "YOLOv8m"]
MODEL_COLORS = [BLUE, GREEN, ORANGE]

MOT17_DISPLAY = {
    "MOT17-02-FRCNN": "MOT17-02\n(вулиця, помірна\nщільність)",
    "MOT17-04-FRCNN": "MOT17-04\n(торг. центр,\nвисока щільність)",
    "MOT17-09-FRCNN": "MOT17-09\n(супермаркет,\nмала щільність)",
}

# ── helpers ────────────────────────────────────────────────────────────────────

def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  OK {path.name}")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_benchmark():
    p = OWN_DIR / "benchmark_results.json"
    if not p.exists():
        return {}
    return {r["model"]: r for r in load_json(p)}


def load_evals():
    result = {}
    for m in MODELS:
        p = OWN_DIR / f"eval_{m}.json"
        if p.exists():
            result[m] = load_json(p)
    return result


def load_mot17():
    result = {}
    for p in sorted(MOT17_DIR.glob("mot17_*.json")):
        d = load_json(p)
        result[d["sequence"]] = d
    return result


# ── 1. FPS comparison ──────────────────────────────────────────────────────────

def plot_fps(bench):
    models   = [m for m in MODELS if m in bench]
    labels   = [MODEL_LABELS[MODELS.index(m)] for m in models]
    fps_vals = [bench[m]["avg_fps"] for m in models]
    ms_vals  = [bench[m]["avg_ms_per_frame"] for m in models]
    colors   = [MODEL_COLORS[MODELS.index(m)] for m in models]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()

    bars = ax1.bar(labels, fps_vals, color=colors, width=0.45, zorder=3)
    ax1.bar_label(bars, fmt="%.1f", padding=4, fontsize=10, fontweight="bold")
    ax1.axhline(15, color=RED, linestyle="--", linewidth=1.4,
                label="Мінімум 15 FPS (NFR-01)", zorder=4)

    ax2.plot(labels, ms_vals, color=GRAY, marker="D",
             linewidth=2, markersize=8, label="мс/кадр", zorder=5)
    for lbl, ms in zip(labels, ms_vals):
        ax2.annotate(f"{ms:.1f}", (lbl, ms),
                     textcoords="offset points", xytext=(14, 4),
                     fontsize=9, color=GRAY)

    ax1.set_ylabel("Кадрів/с (FPS)")
    ax2.set_ylabel("Час обробки (мс/кадр)", color=GRAY)
    ax1.set_title("Продуктивність моделей YOLOv8 (Apple MPS)")
    ax1.set_ylim(0, max(fps_vals) * 1.35)
    ax2.set_ylim(0, max(ms_vals) * 1.8)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)

    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, frameon=False,
               loc="upper right", fontsize=9)
    save(fig, "fps_comparison.png")


# ── 2. Detection metrics ───────────────────────────────────────────────────────

def plot_detection_metrics(evals):
    models = [m for m in MODELS if m in evals]
    labels = [MODEL_LABELS[MODELS.index(m)] for m in models]
    prec   = [evals[m]["precision"] for m in models]
    rec    = [evals[m]["recall"]    for m in models]
    f1     = [evals[m]["f1"]        for m in models]

    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w, prec, w, label="Precision", color=BLUE,   alpha=0.9)
    b2 = ax.bar(x,     rec,  w, label="Recall",    color=ORANGE, alpha=0.9)
    b3 = ax.bar(x + w, f1,   w, label="F1-score",  color=GREEN,  alpha=0.9)
    for bars in [b1, b2, b3]:
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Значення метрики")
    ax.set_ylim(0, 1.15)
    ax.set_title("Метрики якості детекції (власний відеозапис, 15 кадрів, IoU ≥ 0.4)")
    ax.axhline(0.75, color=RED, linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(len(models) - 0.5, 0.76, "Цільовий F1 = 0.75",
            fontsize=8.5, color=RED, alpha=0.8)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "detection_metrics.png")


# ── 3. Composite score ─────────────────────────────────────────────────────────

def plot_composite_score(bench, evals):
    ALPHA = 0.7; BETA = 0.3; FPS_T = 30.0

    models    = [m for m in MODELS if m in bench and m in evals]
    labels    = [MODEL_LABELS[MODELS.index(m)] for m in models]
    f1_parts  = [ALPHA * evals[m]["f1"] for m in models]
    fps_parts = [BETA * min(bench[m]["avg_fps"] / FPS_T, 1.0) for m in models]
    scores    = [a + b for a, b in zip(f1_parts, fps_parts)]

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x, f1_parts,  0.5, label=f"α·F1 (α={ALPHA})",          color=GREEN, alpha=0.9)
    ax.bar(x, fps_parts, 0.5, label=f"β·FPS_norm (β={BETA})",
           bottom=f1_parts, color=BLUE, alpha=0.9)

    for i, s in enumerate(scores):
        ax.text(x[i], s + 0.008, f"S={s:.4f}",
                ha="center", fontsize=10, fontweight="bold")

    best = int(np.argmax(scores))
    ax.annotate("ОБРАНО", xy=(x[best], scores[best] + 0.03),
                xytext=(x[best], scores[best] + 0.09),
                ha="center", fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))

    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("S(m)"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Композитна оцінка вибору моделі\n"
                 f"S(m) = {ALPHA}·F1 + {BETA}·min(FPS/{int(FPS_T)}, 1.0)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "composite_score.png")


# ── 4. Recall vs density ───────────────────────────────────────────────────────

def plot_recall_vs_density(mot17):
    if not mot17:
        return
    seqs    = list(mot17.keys())
    labels  = [MOT17_DISPLAY.get(s, s) for s in seqs]
    recalls = [mot17[s]["recall"] for s in seqs]
    gt_pp   = [mot17[s]["total_GT"] / mot17[s]["n_frames"] for s in seqs]
    f1s     = [mot17[s]["f1"] for s in seqs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    colors = [RED if r < 0.6 else ORANGE if r < 0.8 else GREEN for r in recalls]
    bars = ax1.bar(labels, recalls, color=colors, alpha=0.88, width=0.5)
    ax1.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 1.2)
    ax1.set_ylabel("Recall")
    ax1.set_title("Recall по сценаріях MOT17 (yolov8s)")

    sc_colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(seqs))]
    for i, (seq, lbl) in enumerate(zip(seqs, labels)):
        ax2.scatter(gt_pp[i], recalls[i], color=sc_colors[i],
                    s=130, zorder=5, label=seq.replace("-FRCNN", ""))
        ax2.annotate(f"F1={f1s[i]:.3f}", (gt_pp[i], recalls[i]),
                     textcoords="offset points", xytext=(8, 5), fontsize=8.5)

    ax2.set_xlabel("Середня кількість GT-об'єктів/кадр")
    ax2.set_ylabel("Recall")
    ax2.set_title("Залежність Recall від щільності сцени")
    ax2.set_ylim(0.2, 1.15)
    if len(seqs) >= 2:
        z = np.polyfit(gt_pp, recalls, 1)
        xr = np.linspace(min(gt_pp) - 2, max(gt_pp) + 5, 50)
        ax2.plot(xr, np.poly1d(z)(xr), "--", color=GRAY, linewidth=1.3, alpha=0.6)
    ax2.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    save(fig, "recall_vs_density.png")


# ── 5. Cross-scenario F1 ──────────────────────────────────────────────────────

def plot_cross_scenario(evals, mot17):
    scenarios, f1s, precs, recs = [], [], [], []

    if "yolov8s" in evals:
        e = evals["yolov8s"]
        scenarios.append("Власне відео\n(супермаркет)")
        f1s.append(e["f1"]); precs.append(e["precision"]); recs.append(e["recall"])

    for s in ["MOT17-09-FRCNN", "MOT17-04-FRCNN", "MOT17-02-FRCNN"]:
        if s in mot17:
            d = mot17[s]
            scenarios.append(MOT17_DISPLAY.get(s, s))
            f1s.append(d["f1"]); precs.append(d["precision"]); recs.append(d["recall"])

    if not scenarios:
        return

    x = np.arange(len(scenarios))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - w, precs, w, label="Precision", color=BLUE,   alpha=0.88)
    b2 = ax.bar(x,     recs,  w, label="Recall",    color=ORANGE, alpha=0.88)
    b3 = ax.bar(x + w, f1s,   w, label="F1-score",  color=GREEN,  alpha=0.88)
    ax.bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
    ax.bar_label(b2, fmt="%.2f", padding=2, fontsize=8)
    ax.bar_label(b3, fmt="%.2f", padding=2, fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Значення метрики")
    ax.set_title("Якість детекції yolov8s на різних відеосценаріях")
    ax.axhline(0.75, color=RED, linestyle=":", linewidth=1.1, alpha=0.6)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    save(fig, "cross_scenario_f1.png")


# ── 6–9. Analytics plots ───────────────────────────────────────────────────────

def plot_occupancy(timeline_csv):
    df = pd.read_csv(timeline_csv).sort_values("frame").reset_index(drop=True)
    total_sec = 14.45
    df["video_sec"] = df["frame"] / df["frame"].max() * total_sec
    mean_val = df["people_count"].mean()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.step(df["video_sec"], df["people_count"],
            where="post", color=BLUE, linewidth=2.5, label="Кількість осіб")
    ax.fill_between(df["video_sec"], df["people_count"],
                    step="post", alpha=0.12, color=BLUE)
    ax.scatter(df["video_sec"], df["people_count"], color=BLUE, s=35, zorder=5)
    ax.axhline(mean_val, color=GRAY, linestyle="--",
               linewidth=1.3, label=f"Середнє: {mean_val:.1f}")
    ax.set_xlabel("Час відео (с)")
    ax.set_ylabel("Кількість осіб у кадрі")
    ax.set_title("Динаміка завантаженості торгового залу")
    ax.set_xlim(0, total_sec + 0.5)
    ax.set_ylim(0, df["people_count"].max() + 2)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.legend(frameon=False)
    save(fig, "occupancy_timeline.png")


def plot_zone_dwell(summary_json):
    data  = load_json(summary_json)
    zones = list(data["zone_dwell"].keys())
    avgs  = [data["zone_dwell"][z]["avg"]    for z in zones]
    maxs  = [data["zone_dwell"][z]["max"]    for z in zones]
    x = np.arange(len(zones)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w/2, avgs, w, label="Середнє (с)", color=BLUE)
    b2 = ax.bar(x + w/2, maxs, w, label="Максимум (с)", color=RED)
    ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(zones, rotation=15, ha="right")
    ax.set_ylabel("Час перебування (с)")
    ax.set_title("Середній та максимальний час перебування у зонах")
    ax.legend(frameon=False)
    save(fig, "zone_dwell.png")


def plot_zone_visits(summary_json):
    data   = load_json(summary_json)
    zones  = list(data["zone_dwell"].keys())
    visits = [data["zone_dwell"][z]["visits"] for z in zones]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(zones, visits, color=GREEN, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Кількість відвідувань")
    ax.set_title("Кількість відвідувань зон спостереження")
    ax.set_xticklabels(zones, rotation=15, ha="right")
    save(fig, "zone_visits.png")


def plot_dwell_distribution(analytics_csv):
    df   = pd.read_csv(analytics_csv)
    df   = df[df["dwell_sec"] > 0]
    bins = np.arange(0, df["dwell_sec"].max() + 2, 2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n, edges, _ = ax.hist(df["dwell_sec"], bins=bins,
                          color=ORANGE, edgecolor="white", linewidth=1.2)
    for count, left, right in zip(n, edges[:-1], edges[1:]):
        if count > 0:
            ax.text((left + right) / 2, count + 0.05, str(int(count)),
                    ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Час перебування (с)")
    ax.set_ylabel("Кількість треків")
    ax.set_title("Розподіл часу перебування у кадрі по треках")
    ax.set_xticks(bins)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, n.max() + 1.5)
    save(fig, "dwell_distribution.png")


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None,
                        help="Папка з результатами сесії (timeline.csv, summary.json)")
    parser.add_argument("--skip-analytics", action="store_true")
    args = parser.parse_args()

    bench = load_benchmark()
    evals = load_evals()
    mot17 = load_mot17()

    print("Генеруємо графіки...")
    print()
    print("Продуктивність:")
    if bench:
        plot_fps(bench)
        if evals:
            plot_composite_score(bench, evals)
    else:
        print("  [ПРОПУСК] benchmark_results.json не знайдено")

    print("Якість детекції:")
    if evals:
        plot_detection_metrics(evals)
    if mot17:
        plot_recall_vs_density(mot17)
        plot_cross_scenario(evals, mot17)
    else:
        print("  [ПРОПУСК] MOT17 результати відсутні")

    print("Аналітика сесії:")
    if args.skip_analytics:
        print("  [ПРОПУСК]")
    else:
        data_dir = None
        if args.data:
            data_dir = Path(args.data)
        else:
            output_dir = HERE.parent / "output"
            sessions = sorted(output_dir.glob("*")) if output_dir.exists() else []
            if sessions:
                data_dir = sessions[-1]
                print(f"  Авто: {data_dir.name}")
        if data_dir:
            plot_occupancy(data_dir / "timeline.csv")
            plot_zone_dwell(data_dir / "summary.json")
            plot_zone_visits(data_dir / "summary.json")
            plot_dwell_distribution(data_dir / "analytics.csv")
        else:
            print("  [ПРОПУСК] вкажіть --data output/<session>")

    print(f"\nГрафіки збережено: {OUT_DIR}/")
