"""
Grid search over training hyperparameters. Every combination in PARAM_GRID is
trained once; results are written after each run, so you can stop it at any time.

Default: mis2 + ADP (3 channels), searching learning rate, pos_weight and optimizer
(3 x 3 x 2 = 18 runs). The best combination is chosen by the VALIDATION score;
the test score is only stored for reference.

Usage (from the project root):
    python -m scripts.grid_search
    python -m scripts.grid_search --epochs 30 --modality mis_adp
"""
import argparse
import csv
import itertools
import time

from src.experiment_utils import create_run_dir
from src.train import train_model

# Values around the current best setting (lr 3e-4, pos_weight 3, rmsprop).

PARAM_GRID = {
    "lr": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3],           
    "pos_weight": [1.0, 2.0, 3.0, 5.0, 8.0],      # how much a missed boundary pixel costs vs. a false one
    "optimizer": ["rmsprop"],  
    "momentum": [0.8, 0.9, 0.95, 0.99],     
    "beta2": [0.9, 0.95, 0.99, 0.999]
    #"batch_size": [8, 16],            # uncomment to also search batch size (x2 runs)
}

# grid key: argument name in train_model
TRAIN_ARG = {"lr": "learning_rate", "pos_weight": "pos_weight_value",
             "optimizer": "optimizer_name", "momentum": "momentum",
             "beta2": "beta2", "batch_size": "batch_size"}

MODALITIES = ["both", "iq", "adp", "stacked",
              "mis", "mis2", "euler", "mis_adp", "mis2_adp", "euler_adp"]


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
                        help="euler/mis2 .npy crops (default: the 'orientation' folder next to --image-dir)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--experiments-dir", default="experiments/grid_search")
    parser.add_argument("--top-n", type=int, default=10)
    # values used for everything that is NOT in PARAM_GRID
    parser.add_argument("--pos-weight", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--optimizer", default="rmsprop")
    parser.add_argument("--modality", default="mis_adp", choices=MODALITIES)
    parser.add_argument("--metric", default="boundary_f1", choices=["boundary_f1", "dice"])
    parser.add_argument("--tolerance", type=int, default=3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    args = parser.parse_args()

    keys = list(PARAM_GRID.keys())
    combos = list(itertools.product(*PARAM_GRID.values()))
    print(f"Grid search on modality '{args.modality}': {len(combos)} combinations "
          f"of {keys}, {args.epochs} epochs each.")

    search_dir = create_run_dir(args.experiments_dir)
    trials_dir = search_dir / "trials"
    results_file = search_dir / "grid_search_results.csv"
    top_n_file = search_dir / f"top_{args.top_n}_results.csv"
    print(f"Search run directory: {search_dir}")

    score_key = f"best_val_{args.metric}"
    fieldnames = keys + [score_key, "best_train_loss", "best_val_loss",
                         f"test_{args.metric}", "minutes", "run_dir"]
    all_results = []

    # fixed settings, overwritten per run by the values in PARAM_GRID
    base = dict(
        image_dir=args.image_dir, mask_dir=args.mask_dir,
        orientation_dir=args.orientation_dir,
        learning_rate=3e-4, pos_weight_value=args.pos_weight,
        batch_size=args.batch_size, num_epochs=args.epochs,
        experiments_dir=trials_dir, use_augmentation=True,
        optimizer_name=args.optimizer, verbose=False,
        modality=args.modality, metric=args.metric, tolerance=args.tolerance,
        save_history=True, save_visualizations=False,
        momentum=args.momentum, beta2=args.beta2,
    )

    for i, combo in enumerate(combos, start=1):
        params = dict(zip(keys, combo))
        print(f"\n[{i}/{len(combos)}] {params}")

        kwargs = dict(base)
        kwargs.update({TRAIN_ARG[k]: v for k, v in params.items()})

        start = time.time()
        run_dir, best_val_loss, best_val_score, best_train_loss, test_loss, test_score = \
            train_model(**kwargs)
        minutes = (time.time() - start) / 60

        row = {
            **params,
            score_key: best_val_score,
            "best_train_loss": best_train_loss,
            "best_val_loss": best_val_loss,
            f"test_{args.metric}": test_score,
            "minutes": round(minutes, 1),
            "run_dir": str(run_dir),
        }
        all_results.append(row)
        write_csv(results_file, fieldnames, all_results)

        print(f"  -> val {args.metric}: {best_val_score:.4f} | train loss: {best_train_loss:.4f} | "
              f"val loss: {best_val_loss:.4f} | {minutes:.1f} min "
              f"(about {minutes * (len(combos) - i):.0f} min left)")

        top_results = sorted(all_results, key=lambda r: r[score_key], reverse=True)[:args.top_n]
        write_csv(top_n_file, fieldnames, top_results)

    print("\nGrid search complete.")
    print(f"All results saved to: {results_file}")
    print(f"Top {args.top_n} results saved to: {top_n_file}")
    print(f"Best combination (by validation {args.metric}): {top_results[0]}")


if __name__ == "__main__":
    main()