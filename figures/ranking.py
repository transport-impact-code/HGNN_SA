# -*- coding: utf-8 -*-

"""
Candidate ranking consistency and Top-K screening performance
Publication figure V4

Main panel
----------
x-axis : Exact candidate rank
y-axis : HGNN-predicted candidate rank

Candidate strata:
    Top 1-10
    Rank 11-30
    Rank 31-60
    Rank 61-100

Inset
-----
Recall@K and Hit@K for K = 1, 5, 10, 20.

V4 changes
----------
1. Move inset slightly to the right.
2. Use complete rectangular frames for main panels.
3. Use complete rectangular frames for inset panels.
4. Preserve all numerical calculations from V3.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import make_interp_spline
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RANK_DIR = ROOT / "results_all" / "ranking"

OUT_DIR = ROOT / "figure_outputs"

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. Problem sizes
# ============================================================

PROBLEM_SIZES = [
    20,
    50,
    100
]

PANEL_LABELS = {
    20: "(a)",
    50: "(b)",
    100: "(c)"
}


# ============================================================
# 3. Color system
# ============================================================

RED = "#D84A4A"
ORANGE = "#E39C37"
TEAL = "#3A9D8F"
BLUE = "#4C78A8"

GRAY = "#858585"
LIGHT_GRAY = "#D8D8D8"
DARK = "#333333"


GROUPS = [
    {
        "name": "Top 1–10",
        "lo": 1,
        "hi": 10,
        "color": RED
    },
    {
        "name": "Rank 11–30",
        "lo": 11,
        "hi": 30,
        "color": ORANGE
    },
    {
        "name": "Rank 31–60",
        "lo": 31,
        "hi": 60,
        "color": TEAL
    },
    {
        "name": "Rank 61–100",
        "lo": 61,
        "hi": 100,
        "color": BLUE
    }
]


# ============================================================
# 4. Drawing parameters
# ============================================================

# Number of raw candidate points displayed for each group.
# All observations are still used for statistics and curves.

SCATTER_PER_GROUP = 450

SCATTER_SIZE = 9

SCATTER_ALPHA = 0.11

BIN_WIDTH = 2

RANDOM_SEED = 2026


# ============================================================
# 5. Matplotlib style
# ============================================================

plt.rcParams.update(
    {
        "font.family": "Arial",

        "font.size": 10,

        "axes.labelsize": 11.5,

        "axes.titlesize": 12.5,

        "xtick.labelsize": 9.5,

        "ytick.labelsize": 9.5,

        "legend.fontsize": 9,

        "axes.linewidth": 0.90,

        "xtick.direction": "out",

        "ytick.direction": "out",

        "xtick.major.size": 3.5,

        "ytick.major.size": 3.5,

        "xtick.major.width": 0.8,

        "ytick.major.width": 0.8,

        "pdf.fonttype": 42,

        "ps.fonttype": 42
    }
)


# ============================================================
# 6. Load candidate-level data
# ============================================================

def load_candidate_data(problem_size):

    path = (
        RANK_DIR
        / f"ranking_candidate_results_cvrp{problem_size}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Candidate-level ranking file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "instance_id",
        "state_index",
        "exact_rank",
        "predicted_rank"
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{path.name} missing columns: {missing}"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "exact_rank",
            "predicted_rank"
        ]
    )

    return df


# ============================================================
# 7. Load state-level ranking metrics
# ============================================================

def load_state_data(problem_size):

    path = (
        RANK_DIR
        / f"ranking_state_results_cvrp{problem_size}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"State-level ranking file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "spearman",

        "recall@1",
        "best_hit@1",

        "recall@5",
        "best_hit@5",

        "recall@10",
        "best_hit@10",
        "regret@10_pct",

        "recall@20",
        "best_hit@20"
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{path.name} missing columns: {missing}"
        )

    return df


# ============================================================
# 8. Conditional ranking response
# ============================================================

def calculate_binned_response(
    df,
    lo,
    hi
):

    sub = df[
        (df["exact_rank"] >= lo)
        &
        (df["exact_rank"] <= hi)
    ].copy()

    if sub.empty:

        return pd.DataFrame()

    edges = np.arange(
        lo,
        hi + BIN_WIDTH + 1,
        BIN_WIDTH
    )

    if edges[-1] <= hi:

        edges = np.append(
            edges,
            hi + 1
        )

    sub["rank_bin"] = pd.cut(
        sub["exact_rank"],
        bins=edges,
        right=False,
        include_lowest=True
    )

    rows = []

    for _, group in sub.groupby(
        "rank_bin",
        observed=True
    ):

        if len(group) < 10:
            continue

        rows.append(
            {
                "x":
                    group[
                        "exact_rank"
                    ].mean(),

                "mean":
                    group[
                        "predicted_rank"
                    ].mean(),

                "q25":
                    group[
                        "predicted_rank"
                    ].quantile(0.25),

                "q75":
                    group[
                        "predicted_rank"
                    ].quantile(0.75),

                "n":
                    len(group)
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 9. Smooth curve
# ============================================================

def smooth_curve(
    x,
    y,
    points=160
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    mask = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if len(x) == 0:

        return (
            np.array([]),
            np.array([])
        )

    order = np.argsort(x)

    x = x[order]
    y = y[order]

    unique_x, unique_idx = np.unique(
        x,
        return_index=True
    )

    x = unique_x
    y = y[unique_idx]

    if len(x) == 1:

        return (
            x,
            y
        )

    x_new = np.linspace(
        x.min(),
        x.max(),
        points
    )

    if len(x) >= 4:

        try:

            spline = make_interp_spline(
                x,
                y,
                k=3
            )

            y_new = spline(x_new)

        except Exception:

            y_new = np.interp(
                x_new,
                x,
                y
            )

    else:

        y_new = np.interp(
            x_new,
            x,
            y
        )

    return (
        x_new,
        y_new
    )


# ============================================================
# 10. Top-10 screening region
# ============================================================

def draw_top10_region(ax):

    # --------------------------------------------------------
    # True Top-10 AND predicted Top-10
    # --------------------------------------------------------

    rectangle = Rectangle(
        (0.5, 0.5),

        width=10.0,
        height=10.0,

        facecolor=RED,

        edgecolor="none",

        alpha=0.075,

        zorder=0
    )

    ax.add_patch(rectangle)

    # --------------------------------------------------------
    # Exact Top-10 boundary
    # --------------------------------------------------------

    ax.axvline(
        10.5,

        color=RED,

        linestyle=":",

        linewidth=1.05,

        alpha=0.68,

        zorder=4
    )

    # --------------------------------------------------------
    # Predicted Top-10 boundary
    # --------------------------------------------------------

    ax.axhline(
        10.5,

        color=RED,

        linestyle=":",

        linewidth=1.05,

        alpha=0.68,

        zorder=4
    )


# ============================================================
# 11. Recall@K / Hit@K inset
# ============================================================

def draw_k_inset(
    ax,
    state_df
):

    # ========================================================
    # Data
    # ========================================================

    ks = np.array(
        [
            1,
            5,
            10,
            20
        ],
        dtype=float
    )

    recall = np.array(
        [
            state_df[
                "recall@1"
            ].mean(),

            state_df[
                "recall@5"
            ].mean(),

            state_df[
                "recall@10"
            ].mean(),

            state_df[
                "recall@20"
            ].mean()
        ],
        dtype=float
    )

    hit = np.array(
        [
            state_df[
                "best_hit@1"
            ].mean(),

            state_df[
                "best_hit@5"
            ].mean(),

            state_df[
                "best_hit@10"
            ].mean(),

            state_df[
                "best_hit@20"
            ].mean()
        ],
        dtype=float
    )

    # ========================================================
    # Position
    #
    # V3:
    # [0.055, 0.705, 0.38, 0.255]
    #
    # V4:
    # moved to the RIGHT so that the inset does not crowd
    # the main-panel y-axis.
    # ========================================================

    inset = ax.inset_axes(
        [
            0.115,    # left
            0.705,    # bottom
            0.40,     # width
            0.255     # height
        ]
    )

    # ========================================================
    # White inset background
    # ========================================================

    inset.set_facecolor("white")

    inset.patch.set_alpha(0.96)


    # ========================================================
    # Recall@K
    # ========================================================

    inset.plot(
        ks,
        recall,

        color=RED,

        linewidth=1.55,

        marker="o",

        markersize=4.0,

        markerfacecolor=RED,

        markeredgecolor=RED,

        label="Recall@K",

        zorder=5
    )


    # ========================================================
    # Hit@K
    # ========================================================

    inset.plot(
        ks,
        hit,

        color=BLUE,

        linewidth=1.55,

        marker="s",

        markersize=3.9,

        markerfacecolor=BLUE,

        markeredgecolor=BLUE,

        label="Hit@K",

        zorder=5
    )


    # ========================================================
    # Selected K = 10
    # ========================================================

    inset.axvline(
        10,

        color="#999999",

        linestyle="--",

        linewidth=0.85,

        alpha=0.85,

        zorder=1
    )


    # ========================================================
    # Inset axes
    # ========================================================

    inset.set_xlim(
        0.3,
        21.0
    )

    inset.set_ylim(
        0.0,
        1.08
    )

    inset.set_xticks(
        [
            1,
            5,
            10,
            20
        ]
    )

    inset.set_yticks(
        [
            0.0,
            0.5,
            1.0
        ]
    )

    inset.tick_params(
        axis="both",

        labelsize=6.5,

        length=2.5,

        width=0.70,

        pad=1.5
    )


    # ========================================================
    # Axis labels
    # ========================================================

    inset.set_xlabel(
        "K",

        fontsize=7.0,

        labelpad=1.0
    )

    inset.set_ylabel(
        "Rate",

        fontsize=7.0,

        labelpad=1.0
    )


    # ========================================================
    # Inset legend
    # ========================================================

    inset.legend(
        loc="lower right",

        fontsize=6.25,

        frameon=False,

        handlelength=1.5,

        handletextpad=0.45,

        labelspacing=0.25,

        borderaxespad=0.20
    )


    # ========================================================
    # COMPLETE RECTANGULAR FRAME
    # ========================================================

    for spine_name in [
        "left",
        "right",
        "top",
        "bottom"
    ]:

        inset.spines[
            spine_name
        ].set_visible(True)

        inset.spines[
            spine_name
        ].set_linewidth(0.75)

        inset.spines[
            spine_name
        ].set_color("#444444")


    return inset


# ============================================================
# 12. Draw one panel
# ============================================================

def draw_panel(
    ax,
    candidate_df,
    state_df,
    problem_size
):

    # ========================================================
    # Perfect ranking
    # ========================================================

    ax.plot(
        [
            1,
            100
        ],
        [
            1,
            100
        ],

        linestyle="--",

        linewidth=1.25,

        color=GRAY,

        alpha=0.80,

        zorder=1
    )


    # ========================================================
    # Top-10 screening region
    # ========================================================

    draw_top10_region(ax)


    # ========================================================
    # Candidate quality strata
    # ========================================================

    for group in GROUPS:

        lo = group["lo"]

        hi = group["hi"]

        color = group["color"]


        # ----------------------------------------------------
        # Select candidate group
        # ----------------------------------------------------

        sub = candidate_df[
            (
                candidate_df[
                    "exact_rank"
                ]
                >=
                lo
            )
            &
            (
                candidate_df[
                    "exact_rank"
                ]
                <=
                hi
            )
        ].copy()

        if sub.empty:
            continue


        # ====================================================
        # Raw scatter
        # ====================================================

        n_sample = min(
            SCATTER_PER_GROUP,
            len(sub)
        )

        sampled = sub.sample(
            n=n_sample,

            replace=False,

            random_state=(
                RANDOM_SEED
                +
                problem_size
                +
                lo
            )
        )

        ax.scatter(
            sampled[
                "exact_rank"
            ],

            sampled[
                "predicted_rank"
            ],

            s=SCATTER_SIZE,

            color=color,

            alpha=SCATTER_ALPHA,

            edgecolors="none",

            rasterized=True,

            zorder=2
        )


        # ====================================================
        # Conditional ranking response
        # ====================================================

        response = calculate_binned_response(
            candidate_df,
            lo,
            hi
        )

        if response.empty:
            continue


        x = response[
            "x"
        ].to_numpy(
            dtype=float
        )

        mean_y = response[
            "mean"
        ].to_numpy(
            dtype=float
        )

        q25_y = response[
            "q25"
        ].to_numpy(
            dtype=float
        )

        q75_y = response[
            "q75"
        ].to_numpy(
            dtype=float
        )


        # ====================================================
        # Mean response curve
        # ====================================================

        (
            mean_x_smooth,
            mean_y_smooth
        ) = smooth_curve(
            x,
            mean_y
        )

        if len(mean_x_smooth) > 1:

            ax.plot(
                mean_x_smooth,
                mean_y_smooth,

                color=color,

                linewidth=2.25,

                solid_capstyle="round",

                zorder=7
            )


        # ====================================================
        # IQR band
        # ====================================================

        (
            q25_x_smooth,
            q25_y_smooth
        ) = smooth_curve(
            x,
            q25_y
        )

        (
            q75_x_smooth,
            q75_y_smooth
        ) = smooth_curve(
            x,
            q75_y
        )

        if (
            len(q25_x_smooth) > 1
            and
            len(q75_x_smooth) > 1
        ):

            common_min = max(
                q25_x_smooth.min(),
                q75_x_smooth.min()
            )

            common_max = min(
                q25_x_smooth.max(),
                q75_x_smooth.max()
            )

            if common_max > common_min:

                common_x = np.linspace(
                    common_min,
                    common_max,
                    160
                )

                q25_common = np.interp(
                    common_x,
                    q25_x_smooth,
                    q25_y_smooth
                )

                q75_common = np.interp(
                    common_x,
                    q75_x_smooth,
                    q75_y_smooth
                )

                ax.fill_between(
                    common_x,
                    q25_common,
                    q75_common,

                    color=color,

                    alpha=0.105,

                    linewidth=0,

                    zorder=3
                )


        # ====================================================
        # Binned mean markers
        # ====================================================

        ax.scatter(
            x,
            mean_y,

            s=28,

            facecolor="white",

            edgecolor=color,

            linewidth=1.15,

            zorder=9
        )


    # ========================================================
    # Summary statistics
    # ========================================================

    rho = state_df[
        "spearman"
    ].mean()

    regret10 = state_df[
        "regret@10_pct"
    ].mean()


    metric_text = (
        rf"$\rho$ = {rho:.3f}"
        "\n"
        rf"Regret@10 = {regret10:.3f}%"
    )


    # ========================================================
    # Statistics box
    # ========================================================

    ax.text(
        0.965,
        0.055,

        metric_text,

        transform=ax.transAxes,

        ha="right",

        va="bottom",

        fontsize=8.7,

        linespacing=1.35,

        color=DARK,

        bbox=dict(
            boxstyle="round,pad=0.42",

            facecolor="white",

            edgecolor=LIGHT_GRAY,

            linewidth=0.75,

            alpha=0.94
        ),

        zorder=20
    )


    # ========================================================
    # K-sensitivity inset
    # ========================================================

    draw_k_inset(
        ax,
        state_df
    )


    # ========================================================
    # Main axes
    # ========================================================

    ax.set_xlim(
        0,
        101
    )

    ax.set_ylim(
        0,
        101
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )


    ticks = [
        1,
        20,
        40,
        60,
        80,
        100
    ]

    ax.set_xticks(
        ticks
    )

    ax.set_yticks(
        ticks
    )


    # ========================================================
    # Axis labels
    # ========================================================

    ax.set_xlabel(
        "Exact candidate rank"
    )

    if problem_size == 20:

        ax.set_ylabel(
            "HGNN-predicted candidate rank"
        )

    else:

        ax.set_ylabel("")


    # ========================================================
    # COMPLETE RECTANGULAR FRAME
    # ========================================================

    for spine_name in [
        "left",
        "right",
        "top",
        "bottom"
    ]:

        ax.spines[
            spine_name
        ].set_visible(True)

        ax.spines[
            spine_name
        ].set_linewidth(0.90)

        ax.spines[
            spine_name
        ].set_color("#333333")


    # --------------------------------------------------------
    # Ticks only on left/bottom
    # --------------------------------------------------------

    ax.tick_params(
        top=False,
        right=False
    )


    # --------------------------------------------------------
    # No background grid
    # --------------------------------------------------------

    ax.grid(False)


    # ========================================================
    # Panel title
    # ========================================================

    ax.set_title(
        (
            f"{PANEL_LABELS[problem_size]} "
            f"CVRP{problem_size}"
        ),

        loc="left",

        fontweight="bold",

        fontsize=12.8,

        pad=8
    )


# ============================================================
# 13. Print numerical summary
# ============================================================

def print_summary(
    problem_size,
    state_df
):

    rho = state_df[
        "spearman"
    ].mean()

    recall = state_df[
        "recall@10"
    ].mean()

    hit = state_df[
        "best_hit@10"
    ].mean()

    regret = state_df[
        "regret@10_pct"
    ].mean()

    print(
        f"CVRP{problem_size:<3} | "
        f"rho={rho:.4f} | "
        f"Recall@10={recall:.4f} | "
        f"Hit@10={hit:.4f} | "
        f"Regret@10={regret:.4f}%"
    )


# ============================================================
# 14. Main
# ============================================================

def main():

    print(
        "=" * 100
    )

    print(
        "Candidate Ranking Consistency "
        "and Top-K Screening Performance - V4"
    )

    print(
        "=" * 100
    )


    candidate_data = {}

    state_data = {}


    # ========================================================
    # Load all data
    # ========================================================

    for size in PROBLEM_SIZES:

        candidate_data[
            size
        ] = load_candidate_data(
            size
        )

        state_data[
            size
        ] = load_state_data(
            size
        )

        print(
            f"CVRP{size}: "
            f"{len(candidate_data[size]):,} candidates, "
            f"{len(state_data[size])} states"
        )


    print()


    # ========================================================
    # Numerical verification
    # ========================================================

    for size in PROBLEM_SIZES:

        print_summary(
            size,
            state_data[size]
        )


    # ========================================================
    # Create figure
    # ========================================================

    fig, axes = plt.subplots(
        1,
        3,

        figsize=(
            13.4,
            4.55
        )
    )


    plt.subplots_adjust(
        left=0.065,

        right=0.985,

        bottom=0.175,

        top=0.91,

        wspace=0.18
    )


    # ========================================================
    # Draw all panels
    # ========================================================

    for ax, size in zip(
        axes,
        PROBLEM_SIZES
    ):

        draw_panel(
            ax=ax,

            candidate_df=
                candidate_data[size],

            state_df=
                state_data[size],

            problem_size=size
        )


    # ========================================================
    # Shared legend
    # ========================================================

    legend_handles = []


    # --------------------------------------------------------
    # Rank groups
    # --------------------------------------------------------

    for group in GROUPS:

        legend_handles.append(
            Line2D(
                [0],
                [0],

                color=
                    group["color"],

                linewidth=2.3,

                marker="o",

                markersize=5.6,

                markerfacecolor="white",

                markeredgecolor=
                    group["color"],

                markeredgewidth=1.2,

                label=
                    group["name"]
            )
        )


    # --------------------------------------------------------
    # Perfect ranking
    # --------------------------------------------------------

    legend_handles.append(
        Line2D(
            [0],
            [0],

            color=GRAY,

            linestyle="--",

            linewidth=1.25,

            label=
                "Perfect ranking ($y=x$)"
        )
    )


    # ========================================================
    # Bottom shared legend
    # ========================================================

    fig.legend(
        handles=
            legend_handles,

        loc=
            "lower center",

        bbox_to_anchor=(
            0.5,
            0.018
        ),

        ncol=5,

        frameon=False,

        columnspacing=1.55,

        handlelength=2.5
    )


    # ========================================================
    # Output paths
    # ========================================================

    png_path = (
        OUT_DIR
        / "fig_candidate_ranking_v4.png"
    )

    pdf_path = (
        OUT_DIR
        / "fig_candidate_ranking_v4.pdf"
    )


    # ========================================================
    # Save PNG
    # ========================================================

    fig.savefig(
        png_path,

        dpi=600,

        bbox_inches="tight",

        facecolor="white"
    )


    # ========================================================
    # Save PDF
    # ========================================================

    fig.savefig(
        pdf_path,

        bbox_inches="tight",

        facecolor="white"
    )


    print()

    print(
        "=" * 100
    )

    print(
        "Saved:"
    )

    print(
        png_path
    )

    print(
        pdf_path
    )

    print(
        "=" * 100
    )


    plt.show()


# ============================================================
# 15. Entry
# ============================================================

if __name__ == "__main__":

    main()