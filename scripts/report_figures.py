"""Report figures (Project 2), from numbers recorded in notes/experiment_log.md and dhanush/README.md.

Fig. 1: validation accuracy at each step of the recipe (greedy, 300 questions).
Fig. 2: held-out sampling errors per GRPO recipe, summed over the 5 folds (1,800 questions, 64 samples each at T = 1.5).

usage: python scripts/report_figures.py  ->  report/figures/fig1_val_steps.png, report/figures/fig2_oof_sampling.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("report/figures")
BLUE, GRAY, INK, INK2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# Fig. 1: (label, correct of 300), in the order the recipe was built.
STEPS = [
    ("Frozen model, basic prompt", 149),
    ("Frozen model, decomposition prompt", 221),
    ("Starter GRPO (basic prompt, q/v rank 8)", 224),
    ("GRPO only, decomposition prompt", 286),
    ("SFT on the model's own correct samples", 295),
    ("SFT on scripted traces (chunk3)", 299),
    ("SFT on reversed-sum traces (rev)", 300),
    ("rev SFT + GRPO (final, rev_s0_os5)", 300),
]


def fig1():
    fig, ax = plt.subplots(figsize=(6.5, 2.9), dpi=200)
    labels, vals = zip(*STEPS)
    ys = list(range(len(STEPS)))[::-1]
    ax.barh(ys, [v / 3 for v in vals], height=0.6, color=BLUE, edgecolor="white", linewidth=2)
    for y, v in zip(ys, vals):
        ax.text(v / 3 + 0.8, y, f"{v}/300 ({v / 3:.1f}%)", va="center", color=INK, fontsize=8)
    ax.set_yticks(ys, labels, fontsize=8, color=INK)
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Validation accuracy (%), greedy")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_val_steps.png")


# Fig. 2: 5-fold totals (wrong digits, noise tokens, junk after a right FINAL).
RECIPES = ["SFT", "os5", "stage2", "focus", "tfocus"]  # os5 is the final recipe
PANELS = [
    ("Wrong digits", [640, 186, 202, 166, 152]),
    ("Noise tokens in the trace", [544, 71, 70, 33, 32]),
    ("Junk after a correct FINAL", [2224, 268, 212, 164, 174]),
]


def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), dpi=200)
    for ax, (title, vals) in zip(axes, PANELS):
        colors = [GRAY] + [BLUE] * (len(vals) - 1)
        ax.bar(range(len(vals)), vals, width=0.7, color=colors, edgecolor="white", linewidth=2)
        for x, v in enumerate(vals):
            ax.text(x, v + max(vals) * 0.02, str(v), ha="center", va="bottom", color=INK, fontsize=7)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xticks(range(len(vals)), RECIPES, fontsize=6.5, color=INK)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Samples (of 115,200)")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_oof_sampling.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
