"""
Grid search over training hyperparameters. Every combination in PARAM_GRID is
trained once; results are written after each run, so you can stop it at any time.

The data is split by MAP/LOCATION (like the cross-validation), not by random crops:
whole groups are held out for validation, so the validation score measures performance
on maps the model has not seen. By default there is NO test set: the grid search only
chooses settings, and the reported test scores come from scripts/cross_validate.py
(--n-test-groups / --test-groups to hold out test maps anyway). The groups are picked at random (fixed
--split-seed) unless given with --val-groups / --test-groups, and are printed and stored.
--random-split gives the old random 80/10/10 crop split.

One search per modality in --modalities (default mis_adp), all on the SAME split, each
over learning rate and pos_weight (6 x 5 = 30 runs per modality).
The best combination is chosen by the VALIDATION score.

Output in experiments/grid_search/<date>/run<N>/:
  grid_search_results.csv   every run
  top_<n>_<modality>.csv    best runs per modality
  best_params.csv           the best combination per modality -> cross_validate --params-file

Usage (from the project root):
    python -m scripts.grid_search
    python -m scripts.grid_search --modalities iq adp euler mis mis_adp
    python -m scripts.grid_search --val-groups 2_kant 4_midt --test-groups 1_midt
"""
import argparse
import csv
import itertools
import random
import time

from src.dataset import SegmentationDataset
from src.experiment_utils import create_run_dir
from src.train import train_model, group_of

# Values around the current best setting (lr 3e-4, pos_weight 3, rmsprop).

PARAM_GRID = {
    "lr": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2], #1e-4
    "pos_weight": [1.0, 2.0, 3.0, 5.0, 8.0, 10.3],      # how much a missed boundary pixel costs vs. a false one
    #"optimizer": ["rmsprop"],
    #"momentum": [0.8, 0.9, 0.95, 0.99],          # uncomment to also search these (x4 runs each)
    #"beta2": [0.9, 0.95, 0.99, 0.999]
    #"batch_size": [8, 16],            # uncomment to also search batch size (x2 runs)
}

# grid key: argument name in train_model
TRAIN_ARG = {"lr": "learning_rate", "pos_weight": "pos_weight_value",
             "optimizer": "optimizer_name", "momentum": "momentum",
             "beta2": "beta2", "batch_size": "batch_size"}

MODALITIES = ["iq", "adp",
              "mis", "euler", "mis_adp"]


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", default="datasets/cropped/SDA")
    parser.add_argument("--mask-dir", default="datasets/cropped/PGs")
    parser.add_argument("--orientation-dir", default=None,
                        help="euler/mis .npy crops (default: the 'orientation' folder next to --image-dir)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--experiments-dir", default="experiments/grid_search")
    parser.add_argument("--top-n", type=int, default=10)
    # values used for everything that is NOT in PARAM_GRID
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--optimizer", default="rmsprop")
    parser.add_argument("--modalities", nargs="+", default=["mis_adp"], choices=MODALITIES,
                        help="one grid search per modality, all on the same split")
    parser.add_argument("--metric", default="boundary_f1", choices=["boundary_f1", "dice"])
    parser.add_argument("--tolerance", type=int, default=3)
    parser.add_argument("--momentum", type=float, default=0.8)
    parser.add_argument("--beta2", type=float, default=0.95)
    # how the data is split
    parser.add_argument("--group-by", default="map", choices=["location", "map"])
    parser.add_argument("--val-groups", nargs="+", default=None,
                        help="groups held out for validation (default: picked at random)")
    parser.add_argument("--test-groups", nargs="+", default=None,
                        help="groups held out for test (default: picked at random)")
    parser.add_argument("--n-val-groups", type=int, default=3)
    parser.add_argument("--n-test-groups", type=int, default=0,
                        help="0 = no test set: not needed, the reported test scores come from "
                             "cross_validate; the maps are used for training instead")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--random-split", action="store_true",
                        help="old random 80/10/10 split of crops (crops of one map in train AND val/test)")
    args = parser.parse_args()

    if args.random_split:
        val_groups = test_groups = None
        print("Split: random crops (80/10/10)")
    else:
        ds = SegmentationDataset(args.image_dir, args.mask_dir, modality=args.modalities[0],
                                 orientation_dir=args.orientation_dir)
        groups = sorted({group_of(s["map_key"], args.group_by) for s in ds.samples})
        rest = [g for g in groups if g not in (args.val_groups or []) + (args.test_groups or [])]
        random.Random(args.split_seed).shuffle(rest)
        val_groups = args.val_groups or [rest.pop() for _ in range(args.n_val_groups)]
        test_groups = args.test_groups or [rest.pop() for _ in range(args.n_test_groups)]
        print(f"Split by {args.group_by} ({len(groups)} groups):\n"
              f"  val:   {val_groups}\n  test:  {test_groups}\n  train: the other {len(rest)}")

    keys = list(PARAM_GRID.keys())
    combos = list(itertools.product(*PARAM_GRID.values()))
    total = len(combos) * len(args.modalities)
    print(f"Grid search on {args.modalities}: {len(combos)} combinations of {keys} "
          f"per modality = {total} runs, {args.epochs} epochs each.")

    search_dir = create_run_dir(args.experiments_dir)
    results_file = search_dir / "grid_search_results.csv"
    best_file = search_dir / "best_params.csv"
    print(f"Search run directory: {search_dir}")

    score_key = f"best_val_{args.metric}"
    fieldnames = ["modality"] + keys + ["val_groups", "test_groups", score_key, "best_train_loss",
                                        "best_val_loss", f"test_{args.metric}", "minutes", "run_dir"]
    all_results, done = [], 0

    for mod in args.modalities:
        # fixed settings, overwritten per run by the values in PARAM_GRID
        base = dict(
            image_dir=args.image_dir, mask_dir=args.mask_dir,
            orientation_dir=args.orientation_dir,
            learning_rate=3e-4, pos_weight_value=args.pos_weight,
            batch_size=args.batch_size, num_epochs=args.epochs,
            experiments_dir=search_dir / "trials" / mod, use_augmentation=True,
            optimizer_name=args.optimizer, verbose=False,
            modality=mod, metric=args.metric, tolerance=args.tolerance,
            save_history=True, save_visualizations=False,
            momentum=args.momentum, beta2=args.beta2,
            test_groups=test_groups, val_groups=val_groups, group_by=args.group_by,
            seed=args.split_seed,                   # same seed for every combination and modality
        )

        for combo in combos:
            done += 1
            params = dict(zip(keys, combo))
            print(f"\n[{done}/{total}] {mod} | {params}")

            kwargs = dict(base)
            kwargs.update({TRAIN_ARG[k]: v for k, v in params.items()})

            start = time.time()
            run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score = \
                train_model(**kwargs)
            minutes = (time.time() - start) / 60

            all_results.append({
                "modality": mod,
                **params,
                "val_groups": " ".join(val_groups) if val_groups else "random",
                "test_groups": "random" if test_groups is None else (" ".join(test_groups) or "none"),
                score_key: best_val_score,
                "best_train_loss": best_train_loss,
                "best_val_loss": best_val_loss,
                f"test_{args.metric}": test_score,
                "minutes": round(minutes, 1),
                "run_dir": str(run_dir),
            })
            write_csv(results_file, fieldnames, all_results)

            # per modality: all its results sorted by val score, and the best combination
            mod_rows = sorted((r for r in all_results if r["modality"] == mod),
                              key=lambda r: r[score_key], reverse=True)
            write_csv(search_dir / f"top_{args.top_n}_{mod}.csv", fieldnames, mod_rows[:args.top_n])
            best = {}
            for m in args.modalities:
                rows = [r for r in all_results if r["modality"] == m]
                if rows:
                    best[m] = max(rows, key=lambda r: r[score_key])
            write_csv(best_file, fieldnames, list(best.values()))

            print(f"  -> val {args.metric}: {best_val_score:.4f} | train loss: {best_train_loss:.4f} | "
                  f"val loss: {best_val_loss:.4f} | {minutes:.1f} min "
                  f"(about {minutes * (total - done):.0f} min left)")

    print("\nGrid search complete. Best per modality (by validation score):")
    for m, r in best.items():
        print(f"  {m:10s} " + ", ".join(f"{k}={r[k]}" for k in keys) + f"  (val {r[score_key]:.4f})")
    print(f"All results: {results_file}")
    print(f"Best per modality: {best_file}   <- use with cross_validate --params-file")


if __name__ == "__main__":
    main()