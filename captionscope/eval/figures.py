"""Static result figures (PNG) for the README.

Colours are the first three categorical slots of the validated reference
palette (light mode): blue, orange, aqua. Text stays in ink colours; every
series is named in a legend (and directly labelled where labels do not collide),
so identity never rests on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def reliability_plot(curves: dict[str, list[dict]], ece_by_name: dict[str, float], path: Path) -> None:
    """curves: label -> reliability rows (mean_conf, accuracy, n)."""
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=160, facecolor=SURFACE)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.80, 0.74, "perfect calibration", color=INK_2, fontsize=8, ha="center", va="top", rotation=40)
    for (label, rows), color in zip(curves.items(), SERIES):
        x = [r["mean_conf"] for r in rows]
        y = [r["accuracy"] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"{label} (ECE {ece_by_name[label]:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted confidence", color=INK, fontsize=10)
    ax.set_ylabel("Share of keywords that were correct", color=INK, fontsize=10)
    ax.set_title("Calibration on the COCO test set", color=INK, fontsize=11, loc="left")
    leg = ax.legend(loc="upper left", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def threshold_plot(rows: list[dict], chosen: float, path: Path) -> None:
    """rows: threshold, P(ret), R@10, halluc (dev-set means)."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160, facecolor=SURFACE)
    _style(ax)
    t = [r["threshold"] for r in rows]
    series = [("Precision of returned words", "P(ret)"), ("Recall@10", "R@10"),
              ("Hallucination rate", "halluc")]
    for (label, key), color in zip(series, SERIES):
        y = [r[key] for r in rows]
        ax.plot(t, y, color=color, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        ax.annotate(label, (t[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
    ax.axvline(chosen, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(chosen, 1.0, f" chosen on dev: {chosen:.2f}", color=INK_2, fontsize=8, va="top")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(min(t) - 0.02, max(t) + 0.16)
    ax.set_xlabel("Confidence threshold (learned re-ranker)", color=INK, fontsize=10)
    ax.set_ylabel("Mean over dev images", color=INK, fontsize=10)
    ax.set_title("Adaptive length: the threshold trade-off (dev set)", color=INK, fontsize=11, loc="left")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3, fontsize=8, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
