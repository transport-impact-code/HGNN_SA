# -*- coding: utf-8 -*-

"""
Final Figure 3
Route-level prediction performance of HGNN

Panels:
(a) CVRP20
(b) CVRP50
(c) CVRP100

Visual elements:
1. Raw held-out test samples
2. 2D KDE density contours
3. Perfect-prediction reference y = x
4. Conditional mean prediction curve
5. Binned conditional-mean markers
6. R² / MAE / RMSE annotation

Input:
results_all/prediction/
    prediction_cvrp20.csv
    prediction_cvrp50.csv
    prediction_cvrp100.csv

Output:
figure_outputs/
    fig3_prediction_performance_final.png
    fig3_prediction_performance_final.pdf
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import gaussian_kde
from scipy.interpolate import make_interp_spline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from matplotlib.lines import Line2D


# ============================================================
# 1. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PRED_DIR = ROOT / "results_all" / "prediction"

OUT_DIR = ROOT / "figure_outputs"

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. Problem settings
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
# 3. Colors
# ============================================================

# Keep the same color language as the ranking figure
COLORS = {
    20: "#4C78A8",   # blue
    50: "#E39C37",   # orange
    100: "#3A9D8F"   # teal
}

GRAY = "#8C8C8C"
DARK = "#333333"
LIGHT_GRAY = "#D9D9D9"


# ============================================================
# 4. Drawing parameters
# ============================================================

# Raw samples
SCATTER_SIZE = 10.0

# Slightly darker than the previous version
SCATTER_ALPHA = 0.22

# KDE
N_CONTOUR_LEVELS = 9

# Conditional mean bins
N_BINS = 22


# ============================================================
# 5. Matplotlib style
# ============================================================

plt.rcParams.update(
    {
        "font.family": "Arial",

        "font.size": 10,

        "axes.labelsize": 12,

        "axes.titlesize": 13,

        "xtick.labelsize": 10,

        "ytick.labelsize": 10,

        "legend.fontsize": 9.5,

        "axes.linewidth": 0.95,

        "xtick.direction": "out",

        "ytick.direction": "out",

        "xtick.major.size": 4.0,

        "ytick.major.size": 4.0,

        "xtick.major.width": 0.85,

        "ytick.major.width": 0.85,

        "pdf.fonttype": 42,

        "ps.fonttype": 42
    }
)


# ============================================================
# 6. Load prediction data
# ============================================================

def load_prediction_data(problem_size):

    path = (
        PRED_DIR
        / f"prediction_cvrp{problem_size}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Prediction file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "true_cost",
        "predicted_cost"
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{path.name} missing columns: "
            f"{missing_columns}"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "true_cost",
            "predicted_cost"
        ]
    ).copy()

    return df


# ============================================================
# 7. Metrics
# ============================================================

def calculate_metrics(df):

    y_true = df[
        "true_cost"
    ].to_numpy(dtype=float)

    y_pred = df[
        "predicted_cost"
    ].to_numpy(dtype=float)

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# 8. Conditional mean statistics
# ============================================================

def calculate_conditional_mean(
    df,
    n_bins=N_BINS
):

    x = df[
        "true_cost"
    ].to_numpy(dtype=float)

    y = df[
        "predicted_cost"
    ].to_numpy(dtype=float)

    # --------------------------------------------------------
    # Quantile-based bins
    #
    # Quantile bins are used instead of equal-width bins so
    # that the sparse high-cost tail does not produce empty
    # intervals.
    # --------------------------------------------------------

    quantiles = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )

    edges = np.quantile(
        x,
        quantiles
    )

    edges = np.unique(
        edges
    )

    rows = []

    for i in range(
        len(edges) - 1
    ):

        lower = edges[i]
        upper = edges[i + 1]

        if i == len(edges) - 2:

            mask = (
                (x >= lower)
                &
                (x <= upper)
            )

        else:

            mask = (
                (x >= lower)
                &
                (x < upper)
            )

        if mask.sum() < 10:
            continue

        x_group = x[mask]
        y_group = y[mask]

        rows.append(
            {
                "x":
                    np.mean(x_group),

                "mean":
                    np.mean(y_group),

                "n":
                    mask.sum()
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# 9. Smooth conditional mean curve
# ============================================================

def smooth_curve(
    x,
    y,
    n_points=300
):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    valid = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 2:

        return x, y

    order = np.argsort(x)

    x = x[order]
    y = y[order]

    unique_x, unique_index = np.unique(
        x,
        return_index=True
    )

    x = unique_x
    y = y[unique_index]

    x_new = np.linspace(
        x.min(),
        x.max(),
        n_points
    )

    # --------------------------------------------------------
    # Cubic spline only inside the observed range.
    # No extrapolation is performed.
    # --------------------------------------------------------

    if len(x) >= 4:

        try:

            spline = make_interp_spline(
                x,
                y,
                k=3
            )

            y_new = spline(
                x_new
            )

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
# 10. 2D KDE contours
# ============================================================

def draw_density_contours(
    ax,
    df,
    color
):

    x = df[
        "true_cost"
    ].to_numpy(dtype=float)

    y = df[
        "predicted_cost"
    ].to_numpy(dtype=float)

    values = np.vstack(
        [
            x,
            y
        ]
    )

    try:

        kde = gaussian_kde(
            values,
            bw_method="scott"
        )

    except Exception:

        return


    # --------------------------------------------------------
    # KDE grid
    # --------------------------------------------------------

    x_range = (
        x.max()
        -
        x.min()
    )

    y_range = (
        y.max()
        -
        y.min()
    )

    xmin = (
        x.min()
        -
        0.03 * x_range
    )

    xmax = (
        x.max()
        +
        0.03 * x_range
    )

    ymin = (
        y.min()
        -
        0.03 * y_range
    )

    ymax = (
        y.max()
        +
        0.03 * y_range
    )


    xx, yy = np.meshgrid(
        np.linspace(
            xmin,
            xmax,
            150
        ),

        np.linspace(
            ymin,
            ymax,
            150
        )
    )


    positions = np.vstack(
        [
            xx.ravel(),
            yy.ravel()
        ]
    )


    zz = np.reshape(
        kde(
            positions
        ).T,

        xx.shape
    )


    positive_density = zz[
        zz > 0
    ]

    if len(
        positive_density
    ) == 0:

        return


    # --------------------------------------------------------
    # Remove very low-density outer tail
    # --------------------------------------------------------

    lower_density = np.quantile(
        positive_density,
        0.40
    )

    upper_density = zz.max()

    if (
        upper_density
        <=
        lower_density
    ):

        return


    levels = np.linspace(
        lower_density,
        upper_density,
        N_CONTOUR_LEVELS
    )


    # --------------------------------------------------------
    # Very light filled contours
    # --------------------------------------------------------

    ax.contourf(
        xx,
        yy,
        zz,

        levels=levels,

        colors=[color],

        alpha=0.050,

        antialiased=True,

        zorder=1
    )


    # --------------------------------------------------------
    # Contour lines
    # --------------------------------------------------------

    ax.contour(
        xx,
        yy,
        zz,

        levels=levels,

        colors=[color],

        linewidths=0.72,

        alpha=0.42,

        zorder=2
    )


# ============================================================
# 11. Draw conditional mean
# ============================================================

def draw_conditional_mean(
    ax,
    df,
    color
):

    response = (
        calculate_conditional_mean(
            df
        )
    )

    if response.empty:
        return


    x = response[
        "x"
    ].to_numpy(dtype=float)

    mean_y = response[
        "mean"
    ].to_numpy(dtype=float)


    x_smooth, y_smooth = smooth_curve(
        x,
        mean_y
    )


    # --------------------------------------------------------
    # Smooth conditional mean
    # --------------------------------------------------------

    ax.plot(
        x_smooth,
        y_smooth,

        color=color,

        linewidth=2.35,

        solid_capstyle="round",

        zorder=8
    )


    # --------------------------------------------------------
    # Binned conditional means
    # --------------------------------------------------------

    ax.scatter(
        x,
        mean_y,

        s=31,

        facecolor="white",

        edgecolor=color,

        linewidth=1.25,

        zorder=9
    )


# ============================================================
# 12. Draw one panel
# ============================================================

def draw_panel(
    ax,
    df,
    problem_size,
    global_min,
    global_max
):

    color = COLORS[
        problem_size
    ]


    # ========================================================
    # KDE
    # ========================================================

    draw_density_contours(
        ax=ax,
        df=df,
        color=color
    )


    # ========================================================
    # Raw test samples
    # ========================================================

    ax.scatter(
        df[
            "true_cost"
        ],

        df[
            "predicted_cost"
        ],

        s=SCATTER_SIZE,

        color=color,

        alpha=SCATTER_ALPHA,

        edgecolors="none",

        rasterized=True,

        zorder=4
    )


    # ========================================================
    # Perfect prediction line
    # ========================================================

    ax.plot(
        [
            global_min,
            global_max
        ],

        [
            global_min,
            global_max
        ],

        linestyle="--",

        color=GRAY,

        linewidth=1.35,

        alpha=0.90,

        zorder=5
    )


    # ========================================================
    # Conditional mean
    # ========================================================

    draw_conditional_mean(
        ax=ax,
        df=df,
        color=color
    )


    # ========================================================
    # Metrics
    # ========================================================

    metrics = calculate_metrics(
        df
    )


    metric_text = (
        rf"$R^2$ = {metrics['R2']:.3f}"
        "\n"
        rf"MAE = {metrics['MAE']:.3f}"
        "\n"
        rf"RMSE = {metrics['RMSE']:.3f}"
    )


    ax.text(
        0.955,
        0.055,

        metric_text,

        transform=ax.transAxes,

        horizontalalignment="right",

        verticalalignment="bottom",

        fontsize=9.0,

        linespacing=1.30,

        color="#444444",

        bbox=dict(
            boxstyle="round,pad=0.42",

            facecolor="white",

            edgecolor="#D6D6D6",

            linewidth=0.75,

            alpha=0.95
        ),

        zorder=20
    )


    # ========================================================
    # Limits
    # ========================================================

    ax.set_xlim(
        global_min,
        global_max
    )

    ax.set_ylim(
        global_min,
        global_max
    )


    # ========================================================
    # Equal scale
    # ========================================================

    ax.set_aspect(
        "equal",
        adjustable="box"
    )


    # ========================================================
    # Labels
    # ========================================================

    ax.set_xlabel(
        "Exact route cost",
        fontsize=12
    )

    if problem_size == 20:

        ax.set_ylabel(
            "HGNN-predicted route cost",
            fontsize=12
        )

    else:

        ax.set_ylabel("")


    # ========================================================
    # Full rectangular frame
    # ========================================================

    for spine_name in [
        "left",
        "right",
        "top",
        "bottom"
    ]:

        spine = ax.spines[
            spine_name
        ]

        spine.set_visible(
            True
        )

        spine.set_linewidth(
            0.95
        )

        spine.set_color(
            "#333333"
        )


    # Ticks only on left/bottom,
    # while keeping the complete frame
    ax.tick_params(
        axis="both",
        which="major",

        top=False,
        right=False,

        width=0.85,

        length=4.0,

        color="#333333"
    )


    # No grid
    ax.grid(
        False
    )


    # ========================================================
    # Panel title
    # ========================================================

    ax.set_title(
        (
            f"{PANEL_LABELS[problem_size]} "
            f"CVRP{problem_size}"
        ),

        loc="left",

        fontsize=13.5,

        fontweight="bold",

        pad=8
    )


# ============================================================
# 13. Main
# ============================================================

def main():

    print(
        "=" * 100
    )

    print(
        "FINAL FIGURE 3: "
        "HGNN Route-level Prediction Performance"
    )

    print(
        "=" * 100
    )


    # ========================================================
    # Load all prediction files
    # ========================================================

    data = {}

    for problem_size in PROBLEM_SIZES:

        df = load_prediction_data(
            problem_size
        )

        data[
            problem_size
        ] = df

        print(
            f"CVRP{problem_size}: "
            f"{len(df):,} test samples"
        )


    # ========================================================
    # Calculate common axis limits
    # ========================================================

    all_true = np.concatenate(
        [
            data[size][
                "true_cost"
            ].to_numpy(dtype=float)

            for size in PROBLEM_SIZES
        ]
    )


    all_pred = np.concatenate(
        [
            data[size][
                "predicted_cost"
            ].to_numpy(dtype=float)

            for size in PROBLEM_SIZES
        ]
    )


    raw_min = min(
        all_true.min(),
        all_pred.min()
    )

    raw_max = max(
        all_true.max(),
        all_pred.max()
    )


    data_range = (
        raw_max
        -
        raw_min
    )


    padding = (
        0.035
        *
        data_range
    )


    global_min = max(
        0.0,
        raw_min - padding
    )

    global_max = (
        raw_max
        +
        padding
    )


    # ========================================================
    # Print numerical results
    # ========================================================

    print()

    print(
        "-" * 100
    )

    print(
        f"{'Problem':<12}"
        f"{'N':>10}"
        f"{'MAE':>12}"
        f"{'RMSE':>12}"
        f"{'R2':>12}"
    )

    print(
        "-" * 100
    )


    for size in PROBLEM_SIZES:

        metrics = calculate_metrics(
            data[size]
        )

        print(
            f"{'CVRP' + str(size):<12}"
            f"{len(data[size]):>10,d}"
            f"{metrics['MAE']:>12.4f}"
            f"{metrics['RMSE']:>12.4f}"
            f"{metrics['R2']:>12.4f}"
        )


    print(
        "-" * 100
    )


    # ========================================================
    # Create figure
    # ========================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,

        figsize=(
            13.4,
            4.65
        )
    )


    # --------------------------------------------------------
    # More bottom space than previous version.
    #
    # This prevents the shared legend from colliding with
    # the x-axis title of the middle panel.
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.067,

        right=0.987,

        bottom=0.205,

        top=0.915,

        wspace=0.205
    )


    # ========================================================
    # Draw panels
    # ========================================================

    for ax, size in zip(
        axes,
        PROBLEM_SIZES
    ):

        draw_panel(
            ax=ax,

            df=data[size],

            problem_size=size,

            global_min=global_min,

            global_max=global_max
        )


    # ========================================================
    # Shared legend
    # ========================================================

    perfect_handle = Line2D(
        [0],
        [0],

        linestyle="--",

        color=GRAY,

        linewidth=1.35,

        label=r"Perfect prediction ($y=x$)"
    )


    # Use neutral gray in shared legend because
    # the actual conditional-mean curve adopts
    # the color assigned to each problem size.
    conditional_handle = Line2D(
        [0],
        [0],

        linestyle="-",

        color="#666666",

        linewidth=2.2,

        marker="o",

        markersize=6.0,

        markerfacecolor="white",

        markeredgecolor="#666666",

        markeredgewidth=1.15,

        label="Conditional mean prediction"
    )


    fig.legend(
        handles=[
            perfect_handle,
            conditional_handle
        ],

        loc="lower center",

        bbox_to_anchor=(
            0.5,
            0.035
        ),

        ncol=2,

        frameon=False,

        handlelength=2.8,

        handletextpad=0.7,

        columnspacing=2.2,

        fontsize=9.7
    )


    # ========================================================
    # Save figure
    # ========================================================

    png_path = (
        OUT_DIR
        /
        "fig3_prediction_performance_final.png"
    )


    pdf_path = (
        OUT_DIR
        /
        "fig3_prediction_performance_final.pdf"
    )


    fig.savefig(
        png_path,

        dpi=600,

        bbox_inches="tight",

        facecolor="white"
    )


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
        "Figure saved successfully:"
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
# 14. Entry
# ============================================================

if __name__ == "__main__":

    main()