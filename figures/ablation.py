# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import matplotlib as mpl


# ============================================================
# 0. Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results_all"
OUT_DIR = ROOT / "figure_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Main optimization results
# ------------------------------------------------------------

OPT_DIR = RESULTS / "optimization"

# 自动搜索，避免你的实际文件名和我记忆中略有差别
def find_csv(folder, keywords):
    files = list(folder.rglob("*.csv"))

    matched = []
    for f in files:
        name = f.name.lower()

        if all(k.lower() in name for k in keywords):
            matched.append(f)

    if len(matched) == 0:
        raise FileNotFoundError(
            f"\nCould not find CSV in:\n{folder}\n"
            f"with keywords: {keywords}\n"
        )

    # 优先最短文件名
    matched = sorted(matched, key=lambda x: len(x.name))

    print(f"Matched {keywords}:")
    print(f"  {matched[0]}")

    return matched[0]


OURS_FILE = find_csv(
    OPT_DIR,
    ["hgnn", "top10", "cvrp50"]
)

RANDOM_FILE = find_csv(
    OPT_DIR,
    ["random", "top10", "cvrp50"]
)


# ------------------------------------------------------------
# Structural ablation
# ------------------------------------------------------------

ABL_OPT_DIR = RESULTS / "ablation" / "optimization"

NO_HG_FILE = (
    ABL_OPT_DIR /
    "ablation_no_hg_top10_sa_cvrp50.csv"
)

NO_GRAPH_FILE = (
    ABL_OPT_DIR /
    "ablation_no_graph_top10_sa_cvrp50.csv"
)


# ------------------------------------------------------------
# Training-level ablation summary
# ------------------------------------------------------------

TRAIN_SUMMARY_FILE = (
    RESULTS /
    "ablation" /
    "ablation_training_summary_cvrp50.csv"
)


# ============================================================
# 1. Plot style
# ============================================================

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 10.5,

    "axes.labelsize": 11,
    "axes.titlesize": 11,

    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,

    "axes.linewidth": 0.9,

    "legend.fontsize": 9,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ------------------------------------------------------------
# Colors
# ------------------------------------------------------------

C_OURS = "#C84A44"       # red
C_NO_HG = "#E39C37"      # orange
C_NO_GRAPH = "#3A9D8F"   # teal
C_RANDOM = "#4C78A8"     # blue

COLORS = {
    "Ours": C_OURS,
    "w/o HG": C_NO_HG,
    "w/o Graph": C_NO_GRAPH,
    "Random Top-10": C_RANDOM,
}


# ============================================================
# 2. Load data
# ============================================================

ours = pd.read_csv(OURS_FILE)
random_df = pd.read_csv(RANDOM_FILE)
no_hg = pd.read_csv(NO_HG_FILE)
no_graph = pd.read_csv(NO_GRAPH_FILE)
train_summary = pd.read_csv(TRAIN_SUMMARY_FILE)


print("\n" + "=" * 80)
print("DATA SHAPES")
print("=" * 80)

print("Ours:", ours.shape)
print("Random:", random_df.shape)
print("w/o HG:", no_hg.shape)
print("w/o Graph:", no_graph.shape)


# ============================================================
# 3. Standardize pairing keys
# ============================================================

PAIR_KEYS = [
    "instance_id",
    "run_id",
    "seed",
]

for name, df in [
    ("Ours", ours),
    ("Random", random_df),
    ("w/o HG", no_hg),
    ("w/o Graph", no_graph),
]:
    missing = [
        c for c in PAIR_KEYS + ["best_cost"]
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )


# ============================================================
# 4. Pair every variant with Ours
# ============================================================

ours_small = ours[
    PAIR_KEYS + ["best_cost"]
].copy()

ours_small = ours_small.rename(
    columns={"best_cost": "ours_cost"}
)


def pair_with_ours(df, variant_name):

    temp = df[
        PAIR_KEYS + ["best_cost"]
    ].copy()

    temp = temp.rename(
        columns={"best_cost": "variant_cost"}
    )

    paired = ours_small.merge(
        temp,
        on=PAIR_KEYS,
        how="inner",
        validate="one_to_one",
    )

    paired["variant"] = variant_name

    paired["relative_difference"] = (
        (
            paired["variant_cost"]
            -
            paired["ours_cost"]
        )
        /
        paired["ours_cost"]
        *
        100.0
    )

    return paired


paired_no_hg = pair_with_ours(
    no_hg,
    "w/o HG"
)

paired_no_graph = pair_with_ours(
    no_graph,
    "w/o Graph"
)

paired_random = pair_with_ours(
    random_df,
    "Random Top-10"
)


paired_all = pd.concat(
    [
        paired_no_hg,
        paired_no_graph,
        paired_random,
    ],
    ignore_index=True,
)


print("\n" + "=" * 80)
print("PAIRED RUN COUNTS")
print("=" * 80)

print(
    paired_all
    .groupby("variant")
    .size()
)


print("\n" + "=" * 80)
print("RELATIVE DIFFERENCE TO OURS (%)")
print("=" * 80)

summary = (
    paired_all
    .groupby("variant")["relative_difference"]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

print(summary)


# ============================================================
# 5. Prediction-level ablation data
# ============================================================

# Ours measured Test MSE from the main CVRP50 model
OURS_TEST_MSE = 0.070554

pred_ablation = {
    "Ours": OURS_TEST_MSE,
}

for _, row in train_summary.iterrows():

    variant = str(row["variant"])

    if variant == "no_hg":
        pred_ablation["w/o HG"] = float(row["test_mse"])

    elif variant == "no_graph":
        pred_ablation["w/o Graph"] = float(row["test_mse"])


required_prediction = [
    "Ours",
    "w/o HG",
    "w/o Graph",
]

for key in required_prediction:

    if key not in pred_ablation:
        raise ValueError(
            f"Missing prediction ablation result: {key}"
        )


# ============================================================
# 6. Instance-level aggregation
# ============================================================

instance_summary = (
    paired_all
    .groupby(
        ["instance_id", "variant"],
        as_index=False
    )
    .agg(
        mean_relative_difference=(
            "relative_difference",
            "mean"
        ),
        std_relative_difference=(
            "relative_difference",
            "std"
        ),
    )
)


# ------------------------------------------------------------
# Pivot for panel (c)
# ------------------------------------------------------------

variant_order = [
    "w/o HG",
    "w/o Graph",
    "Random Top-10",
]

instance_ids = sorted(
    instance_summary["instance_id"]
    .unique()
)

matrix = np.full(
    (
        len(variant_order),
        len(instance_ids)
    ),
    np.nan
)

for i, variant in enumerate(variant_order):

    for j, instance_id in enumerate(instance_ids):

        temp = instance_summary[
            (
                instance_summary["variant"]
                ==
                variant
            )
            &
            (
                instance_summary["instance_id"]
                ==
                instance_id
            )
        ]

        if len(temp) == 1:

            matrix[i, j] = (
                temp[
                    "mean_relative_difference"
                ].iloc[0]
            )


# ============================================================
# 7. Figure layout
# ============================================================

fig = plt.figure(
    figsize=(12.8, 4.25)
)

gs = fig.add_gridspec(
    1,
    3,
    width_ratios=[
        0.90,
        1.20,
        1.65,
    ],
    wspace=0.34,
)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])


# ============================================================
# Panel (a)
# Prediction-level structural ablation
# ============================================================

labels_a = [
    "Ours",
    "w/o HG",
    "w/o Graph",
]

values_a = np.array([
    pred_ablation[x]
    for x in labels_a
])

x_a = np.arange(
    len(labels_a)
)

colors_a = [
    COLORS[x]
    for x in labels_a
]


# thin stems
for x, y, color in zip(
    x_a,
    values_a,
    colors_a,
):

    ax1.plot(
        [x, x],
        [0, y],
        color=color,
        alpha=0.35,
        lw=2.0,
        zorder=1,
    )


# points
ax1.scatter(
    x_a,
    values_a,
    s=125,
    c=colors_a,
    edgecolor="white",
    linewidth=1.3,
    zorder=3,
)


# connect points
ax1.plot(
    x_a,
    values_a,
    color="#777777",
    lw=1.1,
    alpha=0.55,
    zorder=2,
)


# numeric labels
for x, y in zip(
    x_a,
    values_a,
):

    ax1.text(
        x,
        y + 0.017,
        f"{y:.3f}",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )


ax1.set_xticks(
    x_a
)

ax1.set_xticklabels(
    labels_a,
    rotation=18,
    ha="right",
)

ax1.set_ylabel(
    "Test MSE"
)

ax1.set_ylim(
    0,
    max(values_a) * 1.22
)

ax1.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.35,
)

ax1.set_title(
    "(a) Prediction-level ablation",
    loc="left",
    fontweight="bold",
)


# ============================================================
# Panel (b)
# Run-level optimization ablation
# ============================================================

rng = np.random.default_rng(42)

positions = np.arange(
    len(variant_order)
)

for pos, variant in zip(
    positions,
    variant_order,
):

    vals = (
        paired_all.loc[
            paired_all["variant"] == variant,
            "relative_difference"
        ]
        .to_numpy()
    )

    color = COLORS[variant]

    # --------------------------------------------------------
    # violin
    # --------------------------------------------------------

    vp = ax2.violinplot(
        vals,
        positions=[pos],
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body in vp["bodies"]:

        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.16)
        body.set_linewidth(0.9)


    # --------------------------------------------------------
    # jittered raw observations
    # --------------------------------------------------------

    jitter = rng.normal(
        0,
        0.055,
        size=len(vals)
    )

    ax2.scatter(
        np.full(len(vals), pos) + jitter,
        vals,
        s=14,
        color=color,
        alpha=0.30,
        edgecolor="none",
        zorder=2,
    )


    # --------------------------------------------------------
    # box: Q1–Q3
    # --------------------------------------------------------

    q1, median, q3 = np.percentile(
        vals,
        [25, 50, 75]
    )

    ax2.plot(
        [pos, pos],
        [q1, q3],
        color=color,
        lw=7.5,
        alpha=0.70,
        solid_capstyle="round",
        zorder=4,
    )

    ax2.scatter(
        pos,
        median,
        s=28,
        facecolor="white",
        edgecolor=color,
        linewidth=1.4,
        zorder=5,
    )


    # --------------------------------------------------------
    # mean diamond
    # --------------------------------------------------------

    mean_val = np.mean(vals)

    ax2.scatter(
        pos,
        mean_val,
        marker="D",
        s=42,
        color=color,
        edgecolor="white",
        linewidth=0.8,
        zorder=6,
    )


    # mean annotation
    offset = (
        1.3
        if mean_val >= 0
        else -1.3
    )

    va = (
        "bottom"
        if mean_val >= 0
        else "top"
    )

    ax2.text(
        pos,
        mean_val + offset,
        f"{mean_val:+.2f}%",
        ha="center",
        va=va,
        fontsize=9,
        fontweight="bold",
        color=color,
    )


ax2.axhline(
    0,
    color="#555555",
    linestyle="--",
    lw=1.1,
    alpha=0.8,
)

ax2.set_xticks(
    positions
)

ax2.set_xticklabels(
    variant_order,
    rotation=20,
    ha="right",
)

ax2.set_ylabel(
    "Relative cost difference to Ours (%)"
)

ax2.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.35,
)

ax2.set_title(
    "(b) Optimization-level ablation",
    loc="left",
    fontweight="bold",
)


# ============================================================
# Panel (c)
# Instance-level degradation landscape
# ============================================================

# ------------------------------------------------------------
# Symmetric normalization around zero
# ------------------------------------------------------------

finite_values = matrix[
    np.isfinite(matrix)
]

abs_max = np.max(
    np.abs(finite_values)
)

# Slight padding
lim = abs_max * 1.08

norm = TwoSlopeNorm(
    vmin=-lim,
    vcenter=0,
    vmax=lim,
)

cmap = plt.get_cmap(
    "RdBu_r"
)


# ------------------------------------------------------------
# Light matrix background
# ------------------------------------------------------------

im = ax3.imshow(
    matrix,
    aspect="auto",
    cmap=cmap,
    norm=norm,
    alpha=0.20,
    interpolation="nearest",
)


# ------------------------------------------------------------
# Bubble overlay
#
# bubble size = absolute magnitude
# color = signed relative difference
# ------------------------------------------------------------

for i in range(
    len(variant_order)
):

    for j in range(
        len(instance_ids)
    ):

        value = matrix[i, j]

        if not np.isfinite(value):
            continue

        # nonlinear bubble scaling for readability
        size = (
            45
            +
            13
            *
            np.sqrt(
                abs(value) + 0.05
            )
        )

        ax3.scatter(
            j,
            i,
            s=size,
            c=[cmap(norm(value))],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

        # value label
        text_color = (
            "black"
            if abs(value) < lim * 0.65
            else "white"
        )

        ax3.text(
            j,
            i,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=7.6,
            color=text_color,
            fontweight="bold",
            zorder=4,
        )


ax3.set_xticks(
    np.arange(
        len(instance_ids)
    )
)

ax3.set_xticklabels(
    [
        str(x)
        for x in instance_ids
    ]
)

ax3.set_yticks(
    np.arange(
        len(variant_order)
    )
)

ax3.set_yticklabels(
    variant_order
)

ax3.set_xlabel(
    "Held-out CVRP50 instance ID"
)

ax3.set_title(
    "(c) Instance-level degradation landscape",
    loc="left",
    fontweight="bold",
)


# ------------------------------------------------------------
# cell boundaries
# ------------------------------------------------------------

ax3.set_xticks(
    np.arange(
        -0.5,
        len(instance_ids),
        1
    ),
    minor=True,
)

ax3.set_yticks(
    np.arange(
        -0.5,
        len(variant_order),
        1
    ),
    minor=True,
)

ax3.grid(
    which="minor",
    color="white",
    linestyle="-",
    linewidth=1.3,
)

ax3.tick_params(
    which="minor",
    bottom=False,
    left=False,
)


# ------------------------------------------------------------
# Colorbar
# ------------------------------------------------------------

cbar = fig.colorbar(
    mpl.cm.ScalarMappable(
        norm=norm,
        cmap=cmap
    ),
    ax=ax3,
    fraction=0.035,
    pad=0.025,
)

cbar.set_label(
    "Relative cost difference (%)",
    fontsize=9.5,
)

cbar.ax.tick_params(
    labelsize=8.5
)


# ============================================================
# 8. Clean axes
# ============================================================

for ax in [
    ax1,
    ax2,
    ax3,
]:

    for spine in ax.spines.values():
        spine.set_linewidth(0.85)

    ax.tick_params(
        direction="out",
        length=3.5,
        width=0.8,
    )


# ============================================================
# 9. Legend
# ============================================================

legend_handles = [

    Line2D(
        [0],
        [0],
        marker="D",
        linestyle="none",
        markerfacecolor="#777777",
        markeredgecolor="white",
        markersize=7,
        label="Mean",
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="#777777",
        markeredgewidth=1.3,
        markersize=7,
        label="Median",
    ),

]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.43, -0.035),
    ncol=2,
    frameon=False,
)


# ============================================================
# 10. Save
# ============================================================

plt.subplots_adjust(
    left=0.075,
    right=0.965,
    top=0.90,
    bottom=0.22,
)

png_path = (
    OUT_DIR /
    "fig6_efficiency_ablation_v1.png"
)

pdf_path = (
    OUT_DIR /
    "fig6_efficiency_ablation_v1.pdf"
)

fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
)

print("\n" + "=" * 80)
print("FIGURE SAVED")
print("=" * 80)

print(png_path)
print(pdf_path)

plt.show()