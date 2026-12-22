"""Static matplotlib figures for the notebooks and README. Notebooks call these only."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated default categorical slots 1 and 2 (light surface), then text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def cuped_ci_plot(itt: pd.DataFrame, cuped: pd.DataFrame, outcome: str = "visit") -> plt.Figure:
    """Raw ITT vs CUPED ITT for one outcome: same point, narrower 95% CI (in points)."""
    r = itt.set_index("outcome").loc[outcome]
    c = cuped.set_index("outcome").loc[outcome]
    rows = [
        ("Raw ITT", r.abs_lift, r.abs_ci_low, r.abs_ci_high, BLUE),
        ("CUPED ITT", c.abs_lift, c.abs_ci_low, c.abs_ci_high, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(7, 2.4), dpi=150)
    for i, (_label, est, lo, hi, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([100 * lo, 100 * hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(100 * est, y, "o", color=color, markersize=8, markeredgecolor="white")
        ax.annotate(
            f"{100 * est:+.3f} [{100 * lo:.3f}, {100 * hi:.3f}]",
            (100 * hi, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(f"{outcome.capitalize()} lift, percentage points (95% CI)", color=INK)
    ax.set_title(
        f"CUPED narrows the {outcome} CI by {100 * c.ci_shrinkage:.1f}%"
        " without moving the estimate",
        loc="left",
        color=INK,
        fontsize=10,
    )
    _style(ax)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + 0.35 * (xmax - xmin))  # room for the labels
    fig.tight_layout()
    return fig


def peeking_plot(peeking: dict) -> plt.Figure:
    """False positive rate of 'stop at the first significant daily look' vs number of looks."""
    rates = np.asarray(peeking["fpr_by_looks"])
    looks = np.arange(1, len(rates) + 1)
    alpha = peeking["alpha"]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.axhline(100 * alpha, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(
        f"Nominal {100 * alpha:.0f}% (one look at the planned end)",
        (1, 100 * alpha),
        xytext=(10, -12),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
    )
    ax.plot(looks, 100 * rates, color=BLUE, linewidth=2, marker="o", markersize=5)
    ax.annotate(
        f"{100 * rates[-1]:.1f}% after {looks[-1]} daily looks",
        (looks[-1], 100 * rates[-1]),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    ax.set_xticks(looks)
    ax.set_ylim(0, max(100 * rates.max() * 1.2, 2 * 100 * alpha))
    ax.set_xlabel("Number of daily looks (stop at the first p < 0.05)", color=INK)
    ax.set_ylabel("False positive rate (%)", color=INK)
    ax.set_title(
        f"Peeking in an A/A test: {peeking['n_experiments']:,} simulated experiments",
        loc="left",
        color=INK,
        fontsize=10,
    )
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig
