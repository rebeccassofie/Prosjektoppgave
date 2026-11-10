"""
Leave-one-scan-out cross-validation.

Each fold holds out ONE group (scan/location) as the test set and the NEXT group as the
validation set (for choosing the best epoch), and trains on all the others. Every group is
tested exactly once. Crops from the same scan are never split between training and test,
so the test score is not inflated by near-identical neighbouring crops.

The same folds (and the same seed per fold) are used for every modality, so the
modalities can be compared fold by fold.

Groups (--group-by):
  location  <sample>_<location>        (default: scans of the same place at different
                                         magnifications cover the same area, so they stay together)
  map       <sample>_<location>_<mag>  (every scan on its own)

Output in experiments/cross_validation/<date>/run<N>/:
  folds.csv    one row per (modality, fold): test group, val group, number of test crops, scores
  summary.csv  per modality: mean +- std of the test score over folds, and the
               crop-weighted mean (= score over all test crops pooled)
Both are rewritten after every run, so you can stop at any time.

Usage (from the project root):
    python -m scripts.cross_validate --list-groups                # only show the groups and crop counts
    python -m scripts.cross_validate --modalities adp iq mis2_adp
    python -m scripts.cross_validate --modalities adp --epochs 40 --group-by map
"""
import argparse
import csv
import time
from collections import Counter

import numpy as np

from src.dataset import SegmentationDataset
from src.experiment_utils import create_run_dir
from src.train import train_model, group_of

MODALITIES = ["both", "iq", "adp", "stacked",
              "mis", "mis2", "euler", "mis_adp", "mis2_adp", "euler_adp"]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarise(fold_rows, metric):
    out = []
    for mod in dict.fromkeys(r["modality"] for r in fold_rows):
        rows = [r for r in fold_rows if r["modality"] == mod]
        scores = np.array([r[f"test_{metric}"] for r in rows])
        weights = np.array([r["n_test_crops"] for r in rows])
        out.append({
            "modality": mod,
            "n_folds": len(rows),
            f"mean_test_{metric}": round(float(scores.mean()), 4),
            f"std_test_{metric}": round(float(scores.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            f"pooled_test_{metric}": round(float((scores * weights).sum() / weights.sum()), 4),
            f"min_test_{metric}": round(float(scores.min()), 4),
            f"max_test_{metric}": round(float(scores.max()), 4),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", default="datasets/cropped/SDA")
    ap.add_argument("--mask-dir", default="datasets/cropped/PGs")
    ap.add_argument("--orientation-dir", default=None)
    ap.add_argument("--modalities", nargs="+", default=["adp"], choices=MODALITIES)
    ap.add_argument("--group-by", default="location", choices=["location", "map"])
    ap.add_argument("--list-groups", action="store_true", help="print the groups and exit")
    ap.add_argument("--experiments-dir", default="experiments/cross_validation")
    # training settings: same defaults as scripts/train.py (best from the grid search)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--optimizer", default="rmsprop", choices=["adam", "adamw", "sgd", "rmsprop"])
    ap.add_argument("--momentum", type=float, default=0.8)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--metric", default="boundary_f1", choices=["boundary_f1", "dice"])
    ap.add_argument("--tolerance", type=int, default=3)
    ap.add_argument("--no-augmentation", action="store_true")
    ap.add_argument("--save-visualizations", action="store_true",
                    help="also save prediction figures for every fold (slower)")
    args = ap.parse_args()

    # the groups come from the first modality's dataset; all modalities must have the same ones
    group_counts = {}
    for mod in args.modalities:
        ds = SegmentationDataset(args.image_dir, args.mask_dir, modality=mod,
                                 orientation_dir=args.orientation_dir)
        group_counts[mod] = Counter(group_of(s["map_key"], args.group_by) for s in ds.samples)
    groups = sorted(group_counts[args.modalities[0]])

    print(f"{len(groups)} groups (by {args.group_by}):")
    for g in groups:
        print(f"  {g:30s} " + "  ".join(f"{m}: {group_counts[m].get(g, 0)} crops" for m in args.modalities))
    for mod in args.modalities[1:]:
        if sorted(group_counts[mod]) != groups:
            print(f"!! modality {mod} has different groups: {sorted(group_counts[mod])}")
    if args.list_groups:
        return
    if len(groups) < 3:
        raise SystemExit("Need at least 3 groups (train, val and test).")

    # fold i: test = group i, val = group i+1 (wraps around), train = the rest
    folds = [(groups[i], groups[(i + 1) % len(groups)]) for i in range(len(groups))]

    cv_dir = create_run_dir(args.experiments_dir)
    folds_file, summary_file = cv_dir / "folds.csv", cv_dir / "summary.csv"
    print(f"\n{len(folds)} folds x {len(args.modalities)} modalities = "
          f"{len(folds) * len(args.modalities)} runs. Results in {cv_dir}")

    rows = []
    total, done = len(folds) * len(args.modalities), 0
    for mod in args.modalities:
        for fold, (test_g, val_g) in enumerate(folds, start=1):
            done += 1
            print(f"\n[{done}/{total}] {mod} | fold {fold}: test={test_g}, val={val_g}")
            start = time.time()
            run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score = train_model(
                image_dir=args.image_dir, mask_dir=args.mask_dir,
                orientation_dir=args.orientation_dir,
                learning_rate=args.lr, pos_weight_value=args.pos_weight,
                batch_size=args.batch_size, num_epochs=args.epochs,
                experiments_dir=cv_dir / "runs", use_augmentation=not args.no_augmentation,
                optimizer_name=args.optimizer, momentum=args.momentum, beta2=args.beta2,
                modality=mod, metric=args.metric, tolerance=args.tolerance,
                verbose=False, save_visualizations=args.save_visualizations,
                test_groups=[test_g], val_groups=[val_g], group_by=args.group_by,
                seed=fold,                                  # same seed per fold for every modality
            )
            minutes = (time.time() - start) / 60
            rows.append({
                "modality": mod, "fold": fold, "test_group": test_g, "val_group": val_g,
                "n_test_crops": group_counts[mod][test_g],
                f"test_{args.metric}": round(test_score, 4),
                f"best_val_{args.metric}": round(best_val_score, 4),
                "test_loss": round(test_loss, 4),
                "minutes": round(minutes, 1), "run_dir": str(run_dir),
            })
            write_csv(folds_file, rows)
            write_csv(summary_file, summarise(rows, args.metric))
            print(f"  -> test {args.metric}: {test_score:.4f} | val: {best_val_score:.4f} | "
                  f"{minutes:.1f} min (about {minutes * (total - done):.0f} min left)")

    print("\nSummary:")
    for r in summarise(rows, args.metric):
        print(f"  {r['modality']:10s} {r[f'mean_test_{args.metric}']:.3f} +- "
              f"{r[f'std_test_{args.metric}']:.3f}  (pooled {r[f'pooled_test_{args.metric}']:.3f}, "
              f"{r['n_folds']} folds)")
    print(f"Saved {folds_file} and {summary_file}")


if __name__ == "__main__":
    main()