# -*- coding: utf-8 -*-
"""
Fig. X | Optimization performance under learned candidate screening
V3 candidate final version

Experimental protocol:
    10 test instances × 5 runs = 50 runs per CVRP size.

Panels:
(a-c) Distribution of paired relative differences to Full-Evaluation SA.
(d)   Paired comparison between Random Top-10 and HGNN Top-10.

All plotted observations come from actual experimental results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results_all" / "optimization"
SAVE_DIR = ROOT / "figure_outputs"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

FULL_FILE = DATA_DIR / "full_sa_all_sizes.csv"
RANDOM_FILE = DATA_DIR / "random_top10_sa_all_sizes.csv"
HGNN_FILE = DATA_DIR / "hgnn_top10_sa_all_sizes.csv"


# ============================================================
# 2. Global style
# ============================================================

plt.rcParams.update({
    "font.family": "Times New Roman",

    "font.size": 10.5,
    "axes.labelsize": 11.0,
    "axes.titlesize": 12.0,

    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,

    "legend.fontsize": 9.3,

    "axes.linewidth": 0.8,

    "xtick.direction": "out",
    "ytick.direction": "out",

    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 3. Colors
# ============================================================

# Method colors: panels (a-c)
COLOR_RANDOM = "#E5A03C"
COLOR_HGNN = "#4C78A8"

COLOR_RANDOM_LIGHT = "#F3D89F"
COLOR_HGNN_LIGHT = "#B6CEE1"

# Problem-size colors: panel (d)
SIZE_COLORS = {
    20: "#4C78A8",      # blue
    50: "#E39C37",      # orange
    100: "#3A9D8F",     # teal
}

SIZE_MARKERS = {
    20: "o",
    50: "s",
    100: "^",
}

REFERENCE_COLOR = "#888888"
GRID_COLOR = "#D9D9D9"
TEXT_COLOR = "#222222"


# ============================================================
# 4. Load data
# ============================================================

full = pd.read_csv(FULL_FILE)
random_df = pd.read_csv(RANDOM_FILE)
hgnn = pd.read_csv(HGNN_FILE)

keys = [
    "problem_size",
    "instance_id",
    "run_id",
    "seed"
]

paired = (
    full[keys + ["best_cost"]]
    .rename(columns={"best_cost": "full_cost"})

    .merge(
        random_df[keys + ["best_cost"]]
        .rename(columns={"best_cost": "random_cost"}),
        on=keys,
        how="inner"
    )

    .merge(
        hgnn[keys + ["best_cost"]]
        .rename(columns={"best_cost": "hgnn_cost"}),
        on=keys,
        how="inner"
    )
)


# ============================================================
# 5. Safety checks
# ============================================================

expected_sizes = [20, 50, 100]

for size in expected_sizes:

    n = len(
        paired[
            paired["problem_size"] == size
        ]
    )

    if n != 50:
        raise ValueError(
            f"CVRP{size}: expected 50 paired runs, found {n}."
        )

if len(paired) != 150:
    raise ValueError(
        f"Expected 150 paired runs, found {len(paired)}."
    )


# ============================================================
# 6. Paired relative differences
# ============================================================

paired["random_vs_full"] = (
    (paired["random_cost"] - paired["full_cost"])
    / paired["full_cost"]
    * 100
)

paired["hgnn_vs_full"] = (
    (paired["hgnn_cost"] - paired["full_cost"])
    / paired["full_cost"]
    * 100
)


# ============================================================
# 7. Win statistics
# ============================================================

win_stats = {}

for size in expected_sizes:

    sub = paired[
        paired["problem_size"] == size
    ]

    wins = (
        sub["hgnn_cost"]
        <
        sub["random_cost"]
    ).sum()

    ties = np.isclose(
        sub["hgnn_cost"],
        sub["random_cost"]
    ).sum()

    losses = len(sub) - wins - ties

    win_stats[size] = {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "pct": wins / len(sub) * 100
    }


overall_wins = (
    paired["hgnn_cost"]
    <
    paired["random_cost"]
).sum()

overall_pct = (
    overall_wins
    / len(paired)
    * 100
)


# ============================================================
# 8. Helper functions
# ============================================================

def beautify_axis(ax, grid_axis="y"):

    # 四周边框全部显示
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)

    ax.tick_params(
        width=0.8,
        color="#333333"
    )

    if grid_axis is not None:
        ax.grid(
            axis=grid_axis,
            color=GRID_COLOR,
            linewidth=0.50,
            alpha=0.32,
            zorder=0
        )

def add_panel_label(ax, label):

    ax.text(
        -0.115,
        1.045,
        label,

        transform=ax.transAxes,

        fontsize=12,
        fontweight="bold",

        ha="left",
        va="top",

        color=TEXT_COLOR
    )


# ============================================================
# 9. Figure layout
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10.2, 8.1)
)

ax_a = axes[0, 0]
ax_b = axes[0, 1]
ax_c = axes[1, 0]
ax_d = axes[1, 1]

distribution_axes = [
    ax_a,
    ax_b,
    ax_c
]

rng = np.random.default_rng(2026)


# ============================================================
# 10. Panels (a-c)
# ============================================================

for idx, (ax, size) in enumerate(
    zip(distribution_axes, expected_sizes)
):

    sub = paired[
        paired["problem_size"] == size
    ]

    random_values = (
        sub["random_vs_full"]
        .to_numpy()
    )

    hgnn_values = (
        sub["hgnn_vs_full"]
        .to_numpy()
    )

    values_list = [
        random_values,
        hgnn_values
    ]

    positions = [1, 2]


    # --------------------------------------------------------
    # Full-Evaluation reference
    # --------------------------------------------------------

    ax.axhline(
        0,
        color=REFERENCE_COLOR,
        linestyle=(0, (5, 3)),
        linewidth=1.0,
        zorder=1
    )


    # --------------------------------------------------------
    # Violin distributions
    # --------------------------------------------------------

    violin = ax.violinplot(
        values_list,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method=0.18,  # ← 新增
        points=300,  # ← 新增
    )

    for body, facecolor in zip(
        violin["bodies"],
        [
            COLOR_RANDOM_LIGHT,
            COLOR_HGNN_LIGHT
        ]
    ):

        body.set_facecolor(facecolor)
        body.set_edgecolor("none")
        body.set_alpha(0.62)
        body.set_zorder(1)


    # --------------------------------------------------------
    # Raw observations
    # --------------------------------------------------------

    for xpos, values, color in [

        (
            1,
            random_values,
            COLOR_RANDOM
        ),

        (
            2,
            hgnn_values,
            COLOR_HGNN
        )
    ]:

        jitter = rng.normal(
            loc=0,
            scale=0.045,
            size=len(values)
        )

        ax.scatter(
            xpos + jitter,
            values,

            s=19,

            facecolor=color,
            edgecolor="white",

            linewidth=0.45,
            alpha=0.72,

            zorder=4
        )


    # --------------------------------------------------------
    # Boxplots
    # --------------------------------------------------------

    bp = ax.boxplot(
        values_list,

        positions=positions,
        widths=0.22,

        patch_artist=True,
        showfliers=False,

        medianprops={
            "color": "#222222",
            "linewidth": 1.3
        },

        whiskerprops={
            "color": "#555555",
            "linewidth": 0.85
        },

        capprops={
            "color": "#555555",
            "linewidth": 0.85
        },

        boxprops={
            "color": "#555555",
            "linewidth": 0.85
        }
    )

    for patch, color in zip(
        bp["boxes"],
        [
            COLOR_RANDOM_LIGHT,
            COLOR_HGNN_LIGHT
        ]
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.92)


    # --------------------------------------------------------
    # Mean diamonds
    # --------------------------------------------------------

    means = [
        random_values.mean(),
        hgnn_values.mean()
    ]

    ax.scatter(
        positions,
        means,

        marker="D",
        s=47,

        facecolor="white",
        edgecolor="#222222",

        linewidth=1.0,

        zorder=6
    )


    # --------------------------------------------------------
    # Mean-value labels
    # --------------------------------------------------------

    data_min = min(
        random_values.min(),
        hgnn_values.min()
    )

    data_max = max(
        random_values.max(),
        hgnn_values.max()
    )

    data_range = max(
        data_max - data_min,
        1
    )

    for xpos, mean_value in zip(positions, means):

        if mean_value >= 0:
            offset = 0.085 * data_range
            va = "bottom"
        else:
            offset = -0.085 * data_range
            va = "top"

        ax.text(
            xpos,
            mean_value + offset,
            f"{mean_value:+.2f}%",
            ha="center",
            va=va,
            fontsize=9.6,
            fontweight="bold",
            color="#222222",
            zorder=8,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.90
            )
        )



    # --------------------------------------------------------
    # Axis settings
    # --------------------------------------------------------

    ax.set_xticks(
        [1, 2]
    )

    ax.set_xticklabels([
        "Random\nTop-10",
        "HGNN\nTop-10"
    ])

    ax.set_xlim(
        0.45,
        2.55
    )

    ax.set_title(
        f"CVRP{size}",
        fontweight="bold",
        pad=8
    )

    if idx in [0, 2]:

        ax.set_ylabel(
            "Relative difference to\n"
            "Full-Evaluation SA (%)"
        )

    beautify_axis(
        ax,
        grid_axis="y"
    )

    add_panel_label(
        ax,
        f"({chr(97 + idx)})"
    )


# ============================================================
# 11. Panel (d): paired comparison
# ============================================================

for size in expected_sizes:

    sub = paired[
        paired["problem_size"] == size
    ]

    ax_d.scatter(
        sub["random_vs_full"],
        sub["hgnn_vs_full"],

        s=44,

        marker=SIZE_MARKERS[size],

        facecolor=SIZE_COLORS[size],
        edgecolor="white",

        linewidth=0.55,
        alpha=0.78,

        zorder=4
    )


# ============================================================
# 12. Panel (d): common limits
# ============================================================

all_values = np.concatenate([
    paired["random_vs_full"].to_numpy(),
    paired["hgnn_vs_full"].to_numpy()
])

plot_min = (
    np.floor(
        all_values.min() / 5
    ) * 5
    - 2
)

plot_max = (
    np.ceil(
        all_values.max() / 5
    ) * 5
    + 2
)


# ============================================================
# 13. y = x
# ============================================================

ax_d.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],

    linestyle=(0, (5, 3)),
    linewidth=1.1,

    color=REFERENCE_COLOR,

    zorder=1
)

ax_d.text(
    plot_max - 1.2,
    plot_max - 2.0,

    r"$y=x$",

    fontsize=9.5,

    ha="right",
    va="top",

    color=REFERENCE_COLOR
)


# ============================================================
# 14. Zero reference lines
# ============================================================

ax_d.axhline(
    0,

    color="#AAAAAA",

    linestyle=":",
    linewidth=0.8,

    zorder=1
)

ax_d.axvline(
    0,

    color="#AAAAAA",

    linestyle=":",
    linewidth=0.8,

    zorder=1
)


# ============================================================
# 15. Legend
# ============================================================

size_legend = []

for size in expected_sizes:

    size_legend.append(

        Line2D(
            [0],
            [0],

            marker=SIZE_MARKERS[size],
            linestyle="none",

            markerfacecolor=SIZE_COLORS[size],
            markeredgecolor="white",

            markeredgewidth=0.6,
            markersize=7.5,

            label=f"CVRP{size}"
        )
    )

ax_d.legend(
    handles=size_legend,

    loc="upper left",

    frameon=False,

    ncol=1,

    handletextpad=0.5,
    borderaxespad=0.4
)


# ============================================================
# 16. Win-rate annotation ABOVE data region
# ============================================================

win_text = (
    "HGNN lower cost than Random:   "
    f"CVRP20 {win_stats[20]['pct']:.0f}%   |   "
    f"CVRP50 {win_stats[50]['pct']:.0f}%   |   "
    f"CVRP100 {win_stats[100]['pct']:.0f}%"
)

ax_d.text(
    0.50,
    1.065,   # 原来是 1.035，增大后向上移动
    win_text,
    transform=ax_d.transAxes,

    ha="center",
    va="bottom",

    fontsize=8.5,
    color="#444444",

    clip_on=False
)


# ============================================================
# 17. Panel-d axes
# ============================================================

ax_d.set_xlim(
    plot_min,
    plot_max
)

ax_d.set_ylim(
    plot_min,
    plot_max
)

# Critical:
# makes y=x visually 45 degrees
ax_d.set_aspect(
    "equal",
    adjustable="box"
)

ax_d.set_xlabel(
    "Random Top-10 relative difference\n"
    "to Full-Evaluation SA (%)"
)

ax_d.set_ylabel(
    "HGNN Top-10 relative difference\n"
    "to Full-Evaluation SA (%)"
)

beautify_axis(
    ax_d,
    grid_axis=None
)

ax_d.grid(
    True,

    color=GRID_COLOR,

    linewidth=0.50,
    alpha=0.30,

    zorder=0
)

add_panel_label(
    ax_d,
    "(d)"
)


# ============================================================
# 18. Method legend for panels (a-c)
# ============================================================

method_handles = [

    Line2D(
        [0],
        [0],

        marker="o",
        linestyle="none",

        markerfacecolor=COLOR_RANDOM,
        markeredgecolor="white",

        markersize=7,

        label="Random Top-10"
    ),

    Line2D(
        [0],
        [0],

        marker="o",
        linestyle="none",

        markerfacecolor=COLOR_HGNN,
        markeredgecolor="white",

        markersize=7,

        label="HGNN Top-10"
    )
]

fig.legend(
    handles=method_handles,

    loc="upper center",

    bbox_to_anchor=(
        0.50,
        0.992
    ),

    ncol=2,

    frameon=False,

    columnspacing=1.8,
    handletextpad=0.5
)


# ============================================================
# 19. Layout
# ============================================================

plt.subplots_adjust(
    left=0.095,
    right=0.975,

    bottom=0.085,
    top=0.915,

    wspace=0.30,
    hspace=0.38
)


# ============================================================
# 20. Save
# ============================================================

png_path = (
    SAVE_DIR
    / "fig_optimization_distribution_v3.png"
)

pdf_path = (
    SAVE_DIR
    / "fig_optimization_distribution_v3.pdf"
)

plt.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    pdf_path,
    bbox_inches="tight"
)

print("\nSaved:")
print(png_path)
print(pdf_path)


# ============================================================
# 21. Numerical summary
# ============================================================

print("\n" + "=" * 72)
print("FIGURE V3 — NUMERICAL CHECK")
print("=" * 72)

for size in expected_sizes:

    sub = paired[
        paired["problem_size"] == size
    ]

    stat = win_stats[size]

    print(f"\nCVRP{size}")

    print(
        f"Runs: {len(sub)} "
        "(10 test instances × 5 runs)"
    )

    print(
        "Random vs Full: "
        f"{sub['random_vs_full'].mean():+.4f}% "
        f"± {sub['random_vs_full'].std():.4f}%"
    )

    print(
        "HGNN vs Full:   "
        f"{sub['hgnn_vs_full'].mean():+.4f}% "
        f"± {sub['hgnn_vs_full'].std():.4f}%"
    )

    print(
        "HGNN vs Random: "
        f"{stat['wins']} wins / "
        f"{stat['ties']} ties / "
        f"{stat['losses']} losses "
        f"({stat['pct']:.1f}% wins)"
    )


print("\nOverall")

print(
    f"HGNN lower cost than Random: "
    f"{overall_wins}/{len(paired)} "
    f"({overall_pct:.1f}%)"
)

plt.show()