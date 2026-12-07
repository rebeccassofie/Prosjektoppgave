"""Plotting training histories: one run (plot_training_history, used by src/train.py),
and history.csv files read back and plotted over cross-validation folds.

Shared by src/train.py and scripts/holdout_cv.py.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_history(path):
    """Reads the per-epoch part of a run's history.csv (written by train_model):
    list of (train_loss, val_loss, val_score, lr), one per epoch."""
    history = []
    with open(path) as f:
        next(f)                                    # header
        for line in f:
            if not line.strip():                   # blank line = end of the epoch table
                break
            history.append(tuple(float(x) for x in line.split(",")))
    return history


def _style_axes(axes, metric, title=""):
    """Layout of the history figures. 3 panels: training loss | validation loss | val score.
    2 panels: training (solid) and validation (dashed) loss together | val score."""
    from matplotlib.lines import Line2D
    metric_label = "boundary F1" if metric == "boundary_f1" else "Dice"
    loss_axes, score_ax = axes[:-1], axes[-1]
    if len(loss_axes) == 1:
        loss_axes[0].set_title("Training and validation loss")
        loss_axes[0].legend(handles=[Line2D([], [], color="k", ls="-", label="Training"),
                                     Line2D([], [], color="k", ls="--", label="Validation")],
                            fontsize=8, loc="upper right")
    else:
        loss_axes[0].set_title("Training loss")
        loss_axes[1].set_title("Validation loss")
    for ax in loss_axes:
        ax.set_ylabel("Loss")
    # cut off the val loss spikes of the first epochs, but always show the whole training loss
    train_max = max((max(l.get_ydata()) for l in loss_axes[0].get_lines()
                     if l.get_linestyle() == "-"), default=1.0)
    loss_axes[-1].set_ylim(top=max(1.0, train_max) * 1.02)
    score_ax.set_title(f"Validation {metric_label}")
    score_ax.set_ylabel(metric_label)
    score_ax.legend(fontsize=7, loc="lower right")
    for ax in axes:
        ax.set_xlabel("Epoch")
    if title:
        axes[0].figure.suptitle(title)
    plt.tight_layout()


def plot_fold_histories(history_rows, metric, save_path):
    """One figure per modality, one colour per fold: training loss, validation loss and
    validation score in separate panels."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax in axes:
        ax.set_prop_cycle(color=plt.cm.tab20.colors)    # 20 colours: no repeats for 13 folds
    for fold in dict.fromkeys(r["fold"] for r in history_rows):
        rows = [r for r in history_rows if r["fold"] == fold]
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["train_loss"] for r in rows], lw=1)
        axes[1].plot(epochs, [r["val_loss"] for r in rows], lw=1)
        axes[2].plot(epochs, [r[f"val_{metric}"] for r in rows], lw=1,
                     label=f"fold {fold} ({rows[0]['test_group']})")
    _style_axes(axes, metric)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _mean_std_per_epoch(rows, key):
    """Mean and std of rows[key] over the folds, per epoch. Returns (epochs, mean, std)."""
    epochs = sorted({r["epoch"] for r in rows})
    vals = [[r[key] for r in rows if r["epoch"] == e] for e in epochs]
    return (np.array(epochs), np.array([np.mean(v) for v in vals]),
            np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))


def plot_mean_history(history_rows, save_path, metric, group_key="modality", title="",
                      combine_loss=False):
    """Mean +- std over the folds per epoch (line + shaded band), one colour per value of
    group_key (one modality, or every modality to compare them).
    combine_loss=True: training (solid) and validation (dashed) loss in the same panel."""
    n_panels = 2 if combine_loss else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(13 if combine_loss else 16, 4.5))
    panels = ([(axes[0], "train_loss", "-"), (axes[0], "val_loss", "--"), (axes[1], f"val_{metric}", "-")]
              if combine_loss else
              [(axes[0], "train_loss", "-"), (axes[1], "val_loss", "-"), (axes[2], f"val_{metric}", "-")])
    for group in dict.fromkeys(r[group_key] for r in history_rows):
        rows = [r for r in history_rows if r[group_key] == group]
        n_folds = len({r["fold"] for r in rows})
        color = None
        for ax, key, ls in panels:
            epochs, mean, std = _mean_std_per_epoch(rows, key)
            label = f"{group} ({n_folds} folds)" if ax is axes[-1] else None
            line, = ax.plot(epochs, mean, ls=ls, color=color, label=label)
            color = line.get_color()
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)
    _style_axes(axes, metric, title)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def make_history_plots(history_rows, metric, cv_dir):
    """All history figures: per modality one line per fold and the mean +- std, and (if more
    than one modality) the mean +- std of every modality in one figure."""
    mods = list(dict.fromkeys(r["modality"] for r in history_rows))
    for mod in mods:
        rows = [r for r in history_rows if r["modality"] == mod]
        plot_fold_histories(rows, metric, cv_dir / f"history_{mod}.png")
        plot_mean_history(rows, cv_dir / f"history_{mod}_mean.png", metric,
                          title=f"{mod}: mean $\\pm$ std over folds", combine_loss=True)
    if len(mods) > 1:
        plot_mean_history(history_rows, cv_dir / "history_mean_all.png", metric,
                          title="Mean $\\pm$ std over folds")


def plot_training_history(history, save_path, metric="boundary_f1"):
    train_losses, val_losses, val_scores, lrs = zip(*history)
    epochs = range(1, len(train_losses) + 1)
    metric_label = "boundary F1" if metric == "boundary_f1" else "Dice"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))

    ax1.plot(epochs, train_losses, marker="o", label="Train loss")
    ax1.plot(epochs, val_losses, marker="o", label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss per epoch")
    ax1.set_ylim(top=1.0) #avoid ugly val loss plot
    ax1.legend()

    ax2.plot(epochs, val_scores, marker="o", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(f"Validation {metric_label} score")
    ax2.set_title(f"Validation {metric_label} score per epoch")

    ax3.plot(epochs, lrs, marker="o", color="purple")
    ax3.set_yscale("log")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning rate")
    ax3.set_title("Learning rate per epoch")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
