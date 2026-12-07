"""
Plots the mean learning curves over the folds (one line per learning rate),
WITHOUT the standard deviation bands.

Reads epoch_mean_std.csv made by scripts/epoch_std.py, so run that first.

Usage (from the project folder):
    python -m scripts.plot_mean_curves experiments/holdout_cv/11.23.26/run1
    python -m scripts.plot_mean_curves experiments/holdout_cv/11.23.26/run1 --out mis_adp_curves.png

Saves <run_dir>/history_mean_all_noband.png by default.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder with epoch_mean_std.csv")
    ap.add_argument("--out", default=None, help="output png (default: in run_dir)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    df = pd.read_csv(run_dir / "epoch_mean_std.csv", header=[0, 1], index_col=[0, 1, 2])
    df.index.names = ["modality", "lr", "epoch"]

    panels = [("train_loss", "Training loss", "Loss"),
              ("val_loss", "Validation loss", "Loss"),
              ("val_bf1", "Validation boundary F1", "Boundary F1")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for (mod, lr), g in df.groupby(level=["modality", "lr"]):
        epochs = g.index.get_level_values("epoch")
        for ax, (col, _, _) in zip(axes, panels):
            ax.plot(epochs, g[(col, "mean")], label=f"lr = {lr:g} (11 folds)")

    for ax, (_, title, ylabel) in zip(axes, panels):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
    axes[2].legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    out = Path(args.out) if args.out else run_dir / "history_mean_all_noband.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()