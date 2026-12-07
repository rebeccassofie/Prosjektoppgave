"""
Predicts the WHOLE validation map of cross-validation folds and plots it
(ground truth | probability | prediction | overlay), using predict_scan.py.

Each fold's model is used on the map that was its validation map, so the
model has not been trained on it. The validation map is read from the
folder name (fold07_3_overflate_x100 -> 3_overflate_x100).

Usage (from the project folder):

    # one fold
    python -m scripts.predict_cv_folds \\
        experiments/holdout_cv/11.23.26/run4/runs/mis_adp/cv/lr0.001_pos_weight1/fold07_3_overflate_x100

    # all 11 folds of one learning rate
    python -m scripts.predict_cv_folds \\
        experiments/holdout_cv/11.23.26/run4/runs/mis_adp/cv/lr0.001_pos_weight1

Output in each fold folder, in scan_predictions/:
    <map>_prediction.png   ground truth | probability | prediction | overlay
    <map>_pred_mask.png    predicted boundary mask
    scan_scores.csv        whole-map precision / recall / BF1

Note: the CV models are the BEST epoch of each fold (best_unet.pth), so the
score here can differ a bit from the last-epoch curves.
"""
import argparse
import re
from pathlib import Path

from src.predict import predict_scan


def fold_dirs(path):
    """The given fold folder, or all fold folders inside a learning-rate folder."""
    path = Path(path)
    if (path / "best_unet.pth").exists():
        return [path]
    folds = sorted(p for p in path.glob("fold*") if (p / "best_unet.pth").exists())
    if not folds:
        raise SystemExit(f"No best_unet.pth in {path} or in fold*/ inside it")
    return folds


def val_map(fold_dir):
    m = re.match(r"fold\d+_(.+)", fold_dir.name)
    if not m:
        raise SystemExit(f"Cannot read the validation map from the folder name {fold_dir.name}")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a fold folder, or a learning-rate folder with fold* folders")
    ap.add_argument("--full-mask-dir", default=None,
                    help="folder with <map>_full.png (default: PGs_full next to the mask dir)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tolerance", type=int, default=3)
    args = ap.parse_args()

    rows = []
    for fd in fold_dirs(args.path):
        scan = val_map(fd)
        print(f"\n{fd.name}: predicting validation map {scan}")
        # warn=False: the model was trained with this map as validation, not training,
        # so the "seen in training" warning in predict_scan does not apply here
        row = predict_scan(fd, scan, args.full_mask_dir, args.threshold, args.tolerance, warn=False)
        rows.append(row)
        print(f"Saved to {fd / 'scan_predictions'}/")

    if len(rows) > 1:
        print("\nWhole-map BF1 per validation map:")
        for r in rows:
            print(f"  {r['scan']:<20} BF1 {r['boundary_f1']:.3f}  "
                  f"(P {r['precision']:.2f}, R {r['recall']:.2f})")


if __name__ == "__main__":
    main()