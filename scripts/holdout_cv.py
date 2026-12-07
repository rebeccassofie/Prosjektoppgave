"""
Held-out test maps + cross-validated hyperparameter search + final model.

  1. Test set, chosen at the start and not used for anything until step 4:
       --test-maps: whole map(s) (all their crops), e.g. 1_midt_x100 4_indre_x200.
     The same test maps are used for every modality.
  2. Hyperparameter search with leave-one-map-out cross-validation on the remaining maps:
     for every combination in PARAM_GRID, one fold per map, where that map is the VALIDATION
     set and all other maps are the training set. Each run uses ReduceLROnPlateau on the
     validation loss and keeps its best epoch. The combination with the highest MEAN
     validation score over the folds wins.
  3. The best combination is trained on all remaining maps (no validation set left), so:
       - number of epochs: the same as in the cross-validation (--cv-epochs, default 80), or
         --final-epochs N, or --final-epochs-from-cv for the mean best epoch of the winning
         combination; the model after the last epoch is kept
       - learning rate: the SAME schedule as in the cross-validation, as a fixed schedule: the
         learning rate is halved at the median epoch where it was halved in the folds of the
         winning combination (the k-th halving is used if it happened in at least half of the
         folds, before the final number of epochs)
  4. That model is evaluated ONCE on the test maps:
       crops       mean F1 over the test crops (all test maps together, and per map) --
                   the same metric as the validation scores
       whole scan  every test map predicted crop by crop, stitched together and compared with
                   PGs_full/<map>_full.png, F1 computed once over the whole map (as predict_scan.py)
     Figures and masks in runs/<modality>/final_train/scan_predictions/.
  5. A model trained on ALL maps incl. the test maps, with the same settings, for use on new
     data (skip with --skip-final-all). It cannot be evaluated; its expected performance is step 4.

--no-lr-scheduler: constant learning rate in every run.

Output in experiments/holdout_cv/<date>/run<N>/ (all files rewritten after every run):
  test_maps.csv      every test crop: crop name, map
  cv_results.csv     one row per (modality, combination, fold): val map, best val score,
                     best epoch, epochs where the learning rate was halved
  cv_summary.csv     one row per (modality, combination): mean/std val score over the folds
  epoch_mean_std.csv one row per (modality, combination, epoch): mean/std over the folds of
                     the training loss, validation loss and validation score
  best_params.csv    the winning combination per modality, final epochs and LR milestones
  final.csv          per modality: test score (all test crops, mean whole scan) and where the model is
  final_per_map.csv  per modality and test map: score on that map's crops and on the whole scan
  plots/<modality>/  grid_heatmap.png, history_<combination>(_mean).png, history_mean_all.png
  runs/<modality>/cv/<combination>/fold<NN>_<val map>/   the cross-validation runs
  runs/<modality>/final_train/   step 3 + 4 (training_history.png, predictions.png, predicted_label/)
  runs/<modality>/final_all/     step 5

Usage (from the project root):
    python -m scripts.holdout_cv --list-maps                      # only show maps and crop counts
    python -m scripts.holdout_cv --modalities mis_adp --test-maps 1_midt_x100 4_indre_x200
    python -m scripts.holdout_cv --modalities iq adp euler mis mis_adp --test-maps 1_midt_x100 4_indre_x200
    # loss comparison: weighted BCE only, in its own folder
    python -m scripts.holdout_cv --modalities mis_adp --test-maps 1_midt_x100 4_indre_x200 \
        --loss bce --experiments-dir experiments/holdout_cv_bce
--loss: dice_bce (1*Dice + 0.001*BCE, default), bce (weighted BCE only), dice_bce_equal (0.5/0.5).
Runs: (combinations x CV maps + 2) per modality, e.g. 16 x 11 + 2 = 178 with 13 maps.
"""
import argparse
import csv
import itertools
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import SegmentationDataset, group_of
from src.experiment_utils import create_run_dir
from src.history_plots import make_history_plots, plot_training_history, read_history
from src.predict import predict_scan
from src.train import train_model

MODALITIES = ["iq", "adp", "mis", "euler", "mis_adp"]

# the hyperparameters searched in step 2 (every combination x every fold is one training run)
PARAM_GRID = {
    "lr": [3e-4, 1e-3, 3e-3, 1e-2],
    "pos_weight": [1.0],                  # earlier: [2.0, 5.0, 8.0, 10.3]
}
# grid key -> argument name in train_model
TRAIN_ARG = {"lr": "learning_rate", "pos_weight": "pos_weight_value",
             "optimizer": "optimizer_name", "momentum": "momentum",
             "beta2": "beta2", "batch_size": "batch_size"}


# ------------------------------------------------------------------ small helpers
def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def crop_key(sample):
    """Modality-independent name of a crop: its mask file, e.g. '1_midt_x100_17'."""
    return Path(sample["mask_path"]).stem


def combo_name(params):
    return "_".join(f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k}{v}"
                    for k, v in params.items())


def grid_combinations():
    keys = list(PARAM_GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*PARAM_GRID.values())]


def lr_drop_epochs(history):
    """Epochs (1-based) that were the first to use a lower learning rate than the epoch before."""
    lrs = [h[3] for h in history]
    return [e + 1 for e in range(1, len(lrs)) if lrs[e] < lrs[e - 1] * 0.999]


def final_milestones(drops_per_fold, final_epochs):
    """Fixed LR schedule for the final models from the halvings in the CV folds.
    The k-th halving is used if it happened in at least half of the folds; its epoch is the
    median over those folds. Returned as MultiStepLR milestones (= epochs completed before the
    halving), only those before the end of the final training."""
    milestones = []
    n_folds = len(drops_per_fold)
    for k in range(max((len(d) for d in drops_per_fold), default=0)):
        epochs_k = [d[k] for d in drops_per_fold if len(d) > k]
        if len(epochs_k) < n_folds / 2:
            break
        m = int(round(float(np.median(epochs_k)))) - 1     # first epoch with the new LR - 1
        if m >= final_epochs:
            break
        if not milestones or m > milestones[-1]:
            milestones.append(m)
    return milestones


def read_extra_scores(run_dir, metric):
    """{name: (n_crops, loss, score)} from a run's extra_test_scores.csv."""
    path = Path(run_dir) / "extra_test_scores.csv"
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["name"]: (int(r["n_crops"]), float(r["loss"]), float(r[metric]))
                for r in csv.DictReader(f)}


def epoch_mean_std(history_rows, mod, params, metric):
    """Mean and std over the folds of one (modality, combination), per epoch: rows for
    epoch_mean_std.csv. std is the sample std (ddof=1), as in cv_summary.csv."""
    rows = [r for r in history_rows if r["mod"] == mod and r["modality"] == combo_name(params)]
    out = []
    for epoch in sorted({r["epoch"] for r in rows}):
        at_epoch = [r for r in rows if r["epoch"] == epoch]
        row = {"modality": mod, **params, "epoch": epoch, "n_folds": len(at_epoch)}
        for key in ("train_loss", "val_loss", f"val_{metric}"):
            vals = [r[key] for r in at_epoch]
            row[f"mean_{key}"] = round(float(np.mean(vals)), 4)
            row[f"std_{key}"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        out.append(row)
    return out


def plot_grid_heatmap(summary_rows, metric, save_path):
    """Mean validation score per combination as a heatmap (only for a 2-key grid)."""
    if len(PARAM_GRID) != 2:
        return
    (k1, v1), (k2, v2) = PARAM_GRID.items()
    grid = np.full((len(v1), len(v2)), np.nan)
    for r in summary_rows:
        grid[v1.index(r[k1]), v2.index(r[k2])] = r[f"mean_val_{metric}"]
    fig, ax = plt.subplots(figsize=(1.3 * len(v2) + 2, 1.0 * len(v1) + 1.5))
    im = ax.imshow(grid, cmap="viridis")
    for i in range(len(v1)):
        for j in range(len(v2)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        color="white" if grid[i, j] < np.nanmean(grid) else "black", fontsize=9)
    ax.set_xticks(range(len(v2)), [f"{v:g}" for v in v2])
    ax.set_yticks(range(len(v1)), [f"{v:g}" for v in v1])
    ax.set_xlabel(k2)
    ax.set_ylabel(k1)
    label = "boundary F1" if metric == "boundary_f1" else "Dice"
    ax.set_title(f"Mean validation {label} over the folds")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ bookkeeping
@dataclass
class Results:
    """All result tables of one holdout_cv run. save() rewrites every CSV, so the files are
    up to date after every training run."""
    root: Path
    cv: list = field(default_factory=list)          # cv_results.csv
    summary: list = field(default_factory=list)     # cv_summary.csv
    epoch_stats: list = field(default_factory=list) # epoch_mean_std.csv
    best: list = field(default_factory=list)        # best_params.csv
    final: list = field(default_factory=list)       # final.csv
    per_map: list = field(default_factory=list)     # final_per_map.csv
    history: list = field(default_factory=list)     # per-epoch history of the CV runs (plots only)

    FILES = {"cv": "cv_results.csv", "summary": "cv_summary.csv",
             "epoch_stats": "epoch_mean_std.csv", "best": "best_params.csv",
             "final": "final.csv", "per_map": "final_per_map.csv"}

    def save(self):
        for attr, name in self.FILES.items():
            write_csv(self.root / name, getattr(self, attr))


class Progress:
    def __init__(self, total):
        self.done, self.total = 0, total

    def step(self, msg):
        self.done += 1
        print(f"[{self.done}/{self.total}] {msg}")


@dataclass
class MapSplit:
    """Which crops (dataset indices) belong to which map, and which maps are test / CV maps."""
    idx_map: list          # map name per crop
    cv_maps: list          # maps used in the cross-validation (one fold each)
    dev_idx: list          # crops of all non-test maps (CV + final training)
    test_idx: list         # crops of the test maps


def make_split(ds, test_maps, cv_maps, group_by):
    idx_map = [group_of(s["map_key"], group_by) for s in ds.samples]
    return MapSplit(idx_map=idx_map, cv_maps=cv_maps,
                    dev_idx=[i for i, m in enumerate(idx_map) if m not in test_maps],
                    test_idx=[i for i, m in enumerate(idx_map) if m in test_maps])


# ------------------------------------------------------------------ steps
def base_train_kwargs(args, modality):
    """Training settings that are the same for every run of one modality (not in PARAM_GRID)."""
    return dict(image_dir=args.image_dir, mask_dir=args.mask_dir,
                orientation_dir=args.orientation_dir,
                learning_rate=args.lr, pos_weight_value=args.pos_weight,
                batch_size=args.batch_size, optimizer_name=args.optimizer,
                momentum=args.momentum, beta2=args.beta2, loss=args.loss,
                use_augmentation=not args.no_augmentation,
                use_lr_scheduler=not args.no_lr_scheduler, modality=modality,
                metric=args.metric, tolerance=args.tolerance,
                verbose=False, save_visualizations=False)


def run_cv_fold(mod, params, kwargs, fold, val_map, split, args, res, progress):
    """One CV run: train on all dev maps except val_map, validate on val_map.
    Returns (best val score, best epoch, LR halving epochs)."""
    metric = args.metric
    fold_split = {"train": [i for i in split.dev_idx if split.idx_map[i] != val_map],
                  "val": [i for i in split.dev_idx if split.idx_map[i] == val_map],
                  "test": []}
    progress.step(f"{mod} | {params} | fold {fold}: val={val_map}")
    start = time.time()
    run_dir, _, best_val, _, _, _ = train_model(
        **kwargs, num_epochs=args.cv_epochs, split_indices=fold_split, seed=fold,
        run_dir=res.root / "runs" / mod / "cv" / combo_name(params) / f"fold{fold:02d}_{val_map}")

    history = read_history(Path(run_dir) / "history.csv")
    best_epoch = int(np.argmax([h[2] for h in history])) + 1
    drops = lr_drop_epochs(history)
    plot_training_history(history, Path(run_dir) / "training_history.png", metric=metric)

    for epoch, (tr_loss, v_loss, v_score, lr) in enumerate(history, start=1):
        # make_history_plots groups by "modality", so the combination goes there
        res.history.append({"modality": combo_name(params), "mod": mod, "fold": fold,
                            "test_group": val_map, "epoch": epoch,
                            "train_loss": tr_loss, "val_loss": v_loss,
                            f"val_{metric}": v_score, "lr": lr})
    res.cv.append({"modality": mod, **params, "fold": fold, "val_map": val_map,
                   "n_val_crops": len(fold_split["val"]),
                   f"best_val_{metric}": round(best_val, 4), "best_epoch": best_epoch,
                   "lr_halved_at_epochs": " ".join(map(str, drops)),
                   "minutes": round((time.time() - start) / 60, 1), "run_dir": str(run_dir)})
    res.save()
    return best_val, best_epoch, drops


def cv_search(mod, base, combos, split, args, res, progress):
    """Step 2: every combination x every CV map. Returns {combination name: LR drops per fold}."""
    metric = args.metric
    plot_dir = res.root / "plots" / mod
    plot_dir.mkdir(parents=True, exist_ok=True)
    drops = {}
    for params in combos:
        kwargs = dict(base, **{TRAIN_ARG[k]: v for k, v in params.items()})
        folds = [run_cv_fold(mod, params, kwargs, fold, val_map, split, args, res, progress)
                 for fold, val_map in enumerate(split.cv_maps, start=1)]
        val_scores = [f[0] for f in folds]
        drops[combo_name(params)] = [f[2] for f in folds]

        res.summary.append({"modality": mod, **params, "n_folds": len(val_scores),
                            f"mean_val_{metric}": round(float(np.mean(val_scores)), 4),
                            f"std_val_{metric}": round(float(np.std(val_scores, ddof=1))
                                                       if len(val_scores) > 1 else 0.0, 4),
                            "mean_best_epoch": round(float(np.mean([f[1] for f in folds])), 1)})
        res.epoch_stats.extend(epoch_mean_std(res.history, mod, params, metric))
        res.save()
        make_history_plots([r for r in res.history if r["mod"] == mod], metric, plot_dir)
        plot_grid_heatmap([r for r in res.summary if r["modality"] == mod], metric,
                          plot_dir / "grid_heatmap.png")
    return drops


def choose_final_settings(mod, drops, args, res):
    """Best combination of the CV, plus the number of epochs and the fixed LR schedule for the
    final models. Returns (best_params, final_epochs, milestones, schedule description)."""
    metric = args.metric
    best = max((r for r in res.summary if r["modality"] == mod), key=lambda r: r[f"mean_val_{metric}"])
    best_params = {k: best[k] for k in PARAM_GRID}

    if args.final_epochs:
        final_epochs = args.final_epochs
    elif args.final_epochs_from_cv:
        final_epochs = max(1, int(round(best["mean_best_epoch"])))
    else:
        final_epochs = args.cv_epochs                   # default: same length as the CV runs

    if args.no_lr_scheduler:
        milestones, schedule = [], "none"
    else:
        milestones = final_milestones(drops[combo_name(best_params)], final_epochs)
        schedule = f"halved after epochs {milestones}" if milestones else "constant (no halving)"

    res.best.append({"modality": mod, **best_params,
                     f"mean_val_{metric}": best[f"mean_val_{metric}"],
                     "final_epochs": final_epochs,
                     "final_lr_milestones": " ".join(map(str, milestones))})
    res.save()
    print(f"\n{mod}: best {best_params} (mean val {best[f'mean_val_{metric}']:.4f}); final models: "
          f"{final_epochs} epochs, learning rate {schedule}")
    return best_params, final_epochs, milestones, schedule


def train_and_test(mod, ds, final_kwargs, split, args, res, progress):
    """Steps 3+4: train on all non-test maps, evaluate once on the test maps (crops, per map
    and whole scan). Returns (final_train run dir, the test columns of final.csv)."""
    metric = args.metric
    extra = {"test": split.test_idx}
    extra.update({f"test:{m}": [i for i in split.test_idx if split.idx_map[i] == m]
                  for m in args.test_maps})
    progress.step(f"{mod} | final model on all non-test maps -> evaluated on the test maps")
    run_dir, *_ = train_model(
        **dict(final_kwargs, save_visualizations=True),
        split_indices={"train": split.dev_idx, "val": [], "test": split.test_idx},
        test_groups=list(args.test_maps), group_by=args.group_by,   # recorded in params.csv
        extra_test_splits=extra, run_dir=res.root / "runs" / mod / "final_train")

    # crop scores: all test crops together, and per test map
    row = {}
    scores = read_extra_scores(run_dir, metric)
    if "test" in scores:
        n, loss, score = scores.pop("test")
        row.update({"test_n_crops": n, f"test_{metric}": round(score, 4), "test_loss": round(loss, 4)})
        print(f"  -> test: {metric} {score:.4f} ({n} crops)")
    row["final_train_run"] = str(run_dir)
    per_map = {}
    for name, (n, loss, score) in scores.items():
        if name.startswith("test:"):
            m = name.split(":", 1)[1]
            per_map[m] = {"modality": mod, "map": m, "n_crops": n,
                          metric: round(score, 4), "loss": round(loss, 4)}
            print(f"     {m}: {metric} {score:.4f} ({n} crops)")

    # whole-scan scores: every test map predicted crop by crop and stitched (as predict_scan.py)
    whole = []
    for map_key in sorted({ds.samples[i]["map_key"] for i in split.test_idx}):
        try:
            sr = predict_scan(run_dir, map_key, args.full_mask_dir, args.threshold,
                              args.tolerance, ds=ds, warn=False)
        except (FileNotFoundError, SystemExit) as e:
            print(f"  !! whole-scan prediction of {map_key} skipped: {e}")
            continue
        whole.append(sr["boundary_f1"])
        pm = per_map.get(map_key) or per_map.get(group_of(map_key, args.group_by))
        if pm is not None:
            pm.update({f"whole_scan_{metric}": sr["boundary_f1"],
                       "whole_scan_precision": sr["precision"], "whole_scan_recall": sr["recall"]})
    if whole:
        row[f"test_whole_scan_mean_{metric}"] = round(float(np.mean(whole)), 4)

    res.per_map.extend(per_map.values())
    res.save()
    return row


def train_final_all(mod, ds, final_kwargs, res, progress):
    """Step 5: the same settings on ALL crops incl. the test maps, for use on new data."""
    progress.step(f"{mod} | final model on ALL crops (for use on new data)")
    run_dir, *_ = train_model(
        **final_kwargs, split_indices={"train": list(range(len(ds))), "val": [], "test": []},
        run_dir=res.root / "runs" / mod / "final_all")
    return run_dir


def print_summary(res, metric):
    print("\nResults (step 4, test maps):")
    for r in res.final:
        per_map = " | ".join(f"{pm['map']}: {pm[metric]:.3f} crops / "
                             f"{pm.get(f'whole_scan_{metric}', float('nan')):.3f} whole scan"
                             for pm in res.per_map if pm["modality"] == r["modality"])
        params = ", ".join(f"{k}={r[k]}" for k in PARAM_GRID)
        print(f"  {r['modality']:10s} test (crops): {r.get(f'test_{metric}', float('nan')):.3f}  "
              f"({per_map})  ({params}, {r['final_epochs']} epochs)")
    print(f"Saved in {res.root}")
    print("Whole-scan figures of the test maps: runs/<modality>/final_train/scan_predictions/")


# ------------------------------------------------------------------ main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", default="datasets/cropped/SDA")
    ap.add_argument("--mask-dir", default="datasets/cropped/PGs")
    ap.add_argument("--orientation-dir", default=None)
    ap.add_argument("--modalities", nargs="+", default=["mis_adp"], choices=MODALITIES)
    ap.add_argument("--group-by", default="map", choices=["location", "map"])
    ap.add_argument("--list-maps", action="store_true", help="print the maps and crop counts and exit")
    ap.add_argument("--experiments-dir", default="experiments/holdout_cv")
    # step 1: test set
    ap.add_argument("--test-maps", nargs="+", default=None,
                    help="whole map(s) held out as the test set, e.g. 1_midt_x100 4_indre_x200")
    # training settings that are NOT in PARAM_GRID
    ap.add_argument("--cv-epochs", type=int, default=80, help="epochs of every cross-validation run")
    ap.add_argument("--final-epochs", type=int, default=None,
                    help="epochs of the final models (default: the same as --cv-epochs)")
    ap.add_argument("--final-epochs-from-cv", action="store_true",
                    help="final models train for the mean best epoch of the winning combination instead")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--optimizer", default="rmsprop", choices=["adam", "adamw", "sgd", "rmsprop"])
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--loss", default="dice_bce", choices=["dice_bce", "bce", "dice_bce_equal"],
                    help="dice_bce: 1*Dice + 0.001*BCE (Deng 2018, default) | bce: weighted BCE only "
                         "(Chowdhury 2023) | dice_bce_equal: 0.5*Dice + 0.5*BCE")
    ap.add_argument("--metric", default="boundary_f1", choices=["boundary_f1", "dice"])
    ap.add_argument("--tolerance", type=int, default=3)
    ap.add_argument("--no-augmentation", action="store_true")
    ap.add_argument("--no-lr-scheduler", action="store_true",
                    help="constant learning rate in every run")
    ap.add_argument("--threshold", type=float, default=0.5, help="for the whole-scan predictions")
    ap.add_argument("--full-mask-dir", default=None,
                    help="folder with <map>_full.png (default: PGs_full next to --mask-dir)")
    ap.add_argument("--skip-final-all", action="store_true",
                    help="skip step 5 (the model on ALL maps incl. the test maps)")
    return ap.parse_args()


def main():
    args = parse_args()
    datasets = {m: SegmentationDataset(args.image_dir, args.mask_dir, modality=m,
                                       orientation_dir=args.orientation_dir)
                for m in args.modalities}
    first = datasets[args.modalities[0]]
    crop_maps = [group_of(s["map_key"], args.group_by) for s in first.samples]
    maps = sorted(set(crop_maps))

    if args.list_maps:
        counts = Counter(crop_maps)
        print(f"{len(maps)} maps (by {args.group_by}):")
        for m in maps:
            print(f"  {m:30s} {counts[m]} crops")
        return

    # ---- step 1: test maps (same for every modality)
    if not args.test_maps:
        raise SystemExit(f"Give --test-maps. Maps: {maps}")
    unknown = set(args.test_maps) - set(maps)
    if unknown:
        raise SystemExit(f"Unknown --test-maps {sorted(unknown)}. Maps: {maps}")
    cv_maps = [m for m in maps if m not in args.test_maps]
    if len(cv_maps) < 2:
        raise SystemExit("Need at least 2 maps for the cross-validation.")

    res = Results(root=create_run_dir(args.experiments_dir))
    test_crops = sorted((crop_key(s), m) for s, m in zip(first.samples, crop_maps)
                        if m in args.test_maps)
    write_csv(res.root / "test_maps.csv", [{"crop": k, "map": m} for k, m in test_crops])

    combos = grid_combinations()
    runs_per_modality = len(combos) * len(cv_maps) + 1 + (not args.skip_final_all)
    progress = Progress(len(args.modalities) * runs_per_modality)
    print(f"Loss: {args.loss}, momentum {args.momentum}")
    print(f"Test maps: {args.test_maps} ({len(test_crops)} crops).\n"
          f"Cross-validation over {len(cv_maps)} maps x {len(combos)} combinations of {list(PARAM_GRID)}. "
          f"LR schedule: {'none' if args.no_lr_scheduler else 'plateau in CV, fixed copy in final'}.\n"
          f"{progress.total} training runs in total. Results in {res.root}")

    for mod in args.modalities:
        ds = datasets[mod]
        split = make_split(ds, args.test_maps, cv_maps, args.group_by)
        base = base_train_kwargs(args, mod)

        # step 2: cross-validated hyperparameter search (test maps never used)
        drops = cv_search(mod, base, combos, split, args, res, progress)
        best_params, final_epochs, milestones, schedule = choose_final_settings(mod, drops, args, res)

        # steps 3+4: final model on all non-test maps, evaluated once on the test maps
        final_kwargs = dict(base, **{TRAIN_ARG[k]: v for k, v in best_params.items()},
                            num_epochs=final_epochs, seed=0, lr_milestones=milestones)
        row = {"modality": mod, **best_params, "final_epochs": final_epochs,
               "final_lr_schedule": schedule}
        row.update(train_and_test(mod, ds, final_kwargs, split, args, res, progress))

        # step 5: final model on ALL crops, for use on new data (not evaluated)
        if not args.skip_final_all:
            row["final_all_run"] = str(train_final_all(mod, ds, final_kwargs, res, progress))
        res.final.append(row)
        res.save()

    print_summary(res, args.metric)


if __name__ == "__main__":
    main()
