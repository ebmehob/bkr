#!/usr/bin/env python3
"""
Генерує графіки для розділу 4.3 звіту.
Використовує наявні CSV — повторного запуску системи НЕ потребує.

Usage: python plots.py --data output/2026-05-21_13-15-05

Виводить у папку plots/:
  occupancy_timeline.png  — кількість людей у кадрі по часу
  zone_dwell.png          — середній / максимальний час у зонах
  zone_visits.png         — кількість відвідувань зон
  dwell_distribution.png  — розподіл часу перебування по трекам
  fps_comparison.png      — FPS по моделях (якщо є benchmark_results.json)
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── стиль ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   11,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
})
HERE    = Path(__file__).resolve().parent   # experiments/
COLORS  = ["#2E86AB", "#E84855", "#3BB273", "#F5A623", "#9B59B6"]
OUT_DIR = HERE / "plots"
OUT_DIR.mkdir(exist_ok=True)


def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_occupancy(timeline_csv: Path):
    df = pd.read_csv(timeline_csv)
    # Sort by frame number — elapsed_sec is wall-clock time (non-monotonic)
    df = df.sort_values("frame").reset_index(drop=True)
    # Derive uniform video time from frame index (last frame / total frames)
    total_sec = 14.45
    total_frames = df["frame"].max()
    df["video_sec"] = df["frame"] / total_frames * total_sec

    mean_val = df["people_count"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.step(df["video_sec"], df["people_count"],
            where="post", color=COLORS[0], linewidth=2.5, label="Кількість осіб")
    ax.fill_between(df["video_sec"], df["people_count"],
                    step="post", alpha=0.12, color=COLORS[0])
    ax.scatter(df["video_sec"], df["people_count"],
               color=COLORS[0], s=35, zorder=5)
    ax.axhline(mean_val, color="gray", linestyle="--",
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


def plot_zone_dwell(summary_json: Path):
    with open(summary_json) as f:
        data = json.load(f)
    zones = list(data["zone_dwell"].keys())
    avgs  = [data["zone_dwell"][z]["avg"]  for z in zones]
    maxs  = [data["zone_dwell"][z]["max"]  for z in zones]

    x = np.arange(len(zones))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w/2, avgs, w, label="Середнє (с)", color=COLORS[0])
    b2 = ax.bar(x + w/2, maxs, w, label="Максимум (с)", color=COLORS[1])
    ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(zones, rotation=15, ha="right")
    ax.set_ylabel("Час перебування (с)")
    ax.set_title("Середній та максимальний час перебування у зонах")
    ax.legend(frameon=False)
    save(fig, "zone_dwell.png")


def plot_zone_visits(summary_json: Path):
    with open(summary_json) as f:
        data = json.load(f)
    zones  = list(data["zone_dwell"].keys())
    visits = [data["zone_dwell"][z]["visits"] for z in zones]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(zones, visits, color=COLORS[2], edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Кількість відвідувань")
    ax.set_title("Кількість відвідувань зон спостереження")
    ax.set_xticklabels(zones, rotation=15, ha="right")
    save(fig, "zone_visits.png")


def plot_dwell_distribution(analytics_csv: Path):
    df = pd.read_csv(analytics_csv)
    df = df[df["dwell_sec"] > 0]
    # Fixed uniform bin edges: 0–2, 2–4, 4–6, 6–8, 8–10, 10–12, 12–14, 14–16
    bins = np.arange(0, df["dwell_sec"].max() + 2, 2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n, edges, patches = ax.hist(df["dwell_sec"], bins=bins,
                                 color=COLORS[3], edgecolor="white", linewidth=1.2)
    # Label count above each bar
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


def plot_fps(benchmark_json: Path):
    with open(benchmark_json) as f:
        data = json.load(f)
    models = [r["model"]   for r in data]
    fps    = [r["avg_fps"] for r in data]
    ms     = [r["avg_ms_per_frame"] for r in data]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()
    bars = ax1.bar(models, fps, color=COLORS[0], width=0.45, label="FPS")
    ax1.bar_label(bars, fmt="%.1f", padding=3)
    ax1.axhline(15, color="red", linestyle="--", linewidth=1, label="Ціль: 15 FPS")
    ax2.plot(models, ms, color=COLORS[1], marker="D",
             linewidth=2, markersize=7, label="мс/кадр")
    ax1.set_ylabel("Кадрів/с (FPS)")
    ax2.set_ylabel("мс на кадр")
    ax1.set_title("Продуктивність: порівняння моделей YOLOv8")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")
    save(fig, "fps_comparison.png")


# ── main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="Папка з результатами запуску (містить analytics.csv, timeline.csv, summary.json)")
    args = parser.parse_args()
    data_dir = Path(args.data)

    print("Generating plots...")
    plot_occupancy(data_dir / "timeline.csv")
    plot_zone_dwell(data_dir / "summary.json")
    plot_zone_visits(data_dir / "summary.json")
    plot_dwell_distribution(data_dir / "analytics.csv")

    bench = HERE / "benchmark_results.json"
    if bench.exists():
        plot_fps(bench)
        print("  FPS plot generated from benchmark_results.json")
    else:
        print("  [INFO] benchmark_results.json not found — FPS plot skipped")
        print("         Run benchmark.py first to get it")

    print(f"\nAll plots saved to: {OUT_DIR.resolve()}/")
