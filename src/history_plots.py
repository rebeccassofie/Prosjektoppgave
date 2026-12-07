"""Training curves: for one run, and mean +- std over cross-validation folds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def metric_label(metric):
    return "boundary F1" if metric == "boundary_f1" else "Dice"


def read_history(path):
    """The epoch table of a run's history.csv: [(train_loss, val_loss, val_score, lr), ...]."""
    history = []
    with open(path) as f:
        next(f)                             # header
        for line in f:
            if not line.strip():            # a blank line ends the epoch table
                break
            history.append(tuple(float(x) for x in line.split(",")))
    return history


# ------------------------------------------------------------------ one run
def plot_training_history(history, save_path, metric="boundary_f1"):
    """Loss, validation score and learning rate per epoch of one run."""
    train_losses, val_losses, val_scores, lrs = zip(*history)
    epochs = range(1, len(train_losses) + 1)
    label = metric_label(metric)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))

    ax1.plot(epochs, train_losses, marker="o", label="Train loss")
    ax1.plot(epochs, val_losses, marker="o", label="Val loss")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss per epoch")
    ax1.set_ylim(top=1.0)                   # hide the large val loss of the first epochs
    ax1.legend()

    ax2.plot(epochs, val_scores, marker="o", color="green")
    ax2.set_ylabel(f"Validation {label} score")
    ax2.set_title(f"Validation {label} score per epoch")

    ax3.plot(epochs, lrs, marker="o", color="purple")
    ax3.set_yscale("log")
    ax3.set_ylabel("Learning rate")
    ax3.set_title("Learning rate per epoch")

    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ cross-validation folds
# history_rows: one dict per (fold, epoch) with modality, fold, test_group, epoch,
# train_loss, val_loss and val_<metric>

def _style_axes(axes, metric, title=""):
    """Titles, labels and legends. 3 panels: train loss | val loss | val score.
    2 panels: train (solid) and val (dashed) loss together | val score."""
    label = metric_label(metric)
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

    score_ax.set_title(f"Validation {label}")
    score_ax.set_ylabel(label)
    score_ax.legend(fontsize=7, loc="lower right")
    for ax in axes:
        ax.set_xlabel("Epoch")
    if title:
        axes[0].figure.suptitle(title)
    plt.tight_layout()


def plot_fold_histories(history_rows, metric, save_path):
    """One line per fold: training loss, validation loss and validation score."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax in axes:
        ax.set_prop_cycle(color=plt.cm.tab20.colors)    # 20 colours, so no repeats for 13 folds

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
    """(epochs, mean, std) of rows[key] over the folds."""
    epochs = sorted({r["epoch"] for r in rows})
    vals = [[r[key] for r in rows if r["epoch"] == e] for e in epochs]
    return (np.array(epochs), np.array([np.mean(v) for v in vals]),
            np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))


def plot_mean_history(history_rows, save_path, metric, group_key="modality", title="",
                      combine_loss=False):
    """Mean over the folds (line) +- std (band), one colour per value of group_key.
    combine_loss=True puts training and validation loss in the same panel."""
    if combine_loss:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        panels = [(axes[0], "train_loss", "-"), (axes[0], "val_loss", "--"),
                  (axes[1], f"val_{metric}", "-")]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        panels = [(axes[0], "train_loss", "-"), (axes[1], "val_loss", "-"),
                  (axes[2], f"val_{metric}", "-")]

    for group in dict.fromkeys(r[group_key] for r in history_rows):
        rows = [r for r in history_rows if r[group_key] == group]
        n_folds = len({r["fold"] for r in rows})
        color = None                        # the first panel picks a colour, the others reuse it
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
    """Per modality: one line per fold, and the mean +- std. With several modalities also
    one figure comparing their means."""
    mods = list(dict.fromkeys(r["modality"] for r in history_rows))
    for mod in mods:
        rows = [r for r in history_rows if r["modality"] == mod]
        plot_fold_histories(rows, metric, cv_dir / f"history_{mod}.png")
        plot_mean_history(rows, cv_dir / f"history_{mod}_mean.png", metric,
                          title=f"{mod}: mean $\\pm$ std over folds", combine_loss=True)
    if len(mods) > 1:
        plot_mean_history(history_rows, cv_dir / "history_mean_all.png", metric,
                          title="Mean $\\pm$ std over folds")
