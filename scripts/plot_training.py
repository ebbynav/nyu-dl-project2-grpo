"""Training curves from runs/<run>/log.jsonl (GRPO: reward, accuracy of samples, completion length; SFT: loss).

    python scripts/plot_training.py runs/grpo_a runs/grpo_b --out figures/reward.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run):
    return [json.loads(line) for line in open(Path(run) / "log.jsonl")]


def series(rows, key):
    pts = [(r["step"], r[key]) for r in rows if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def smooth(ys, k=5):
    return [sum(ys[max(0, i - k + 1) : i + 1]) / len(ys[max(0, i - k + 1) : i + 1]) for i in range(len(ys))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figures/training.png")
    args = ap.parse_args()
    panels = [("reward", "mean reward"), ("rewards/correct/mean", "accuracy of sampled completions"),
              ("completions/mean_length", "mean completion length (tokens)"), ("loss", "training loss")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2))
    for run in args.runs:
        rows = load(run)
        for ax, (key, title) in zip(axes, panels):
            xs, ys = series(rows, key)
            if xs:
                ax.plot(xs, smooth(ys), label=Path(run).name, lw=1.5)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
