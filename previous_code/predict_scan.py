"""
Predict the PAG boundaries of a WHOLE scan with a trained model and compare them with
the MTEX ground truth.

The scan is predicted crop by crop, exactly the way the model saw data during training
(same crops, same normalisation, same input channels), and the crops are stitched back
together. Use a model that has NOT been trained on this scan -- easiest is the
cross-validation fold where the scan was the test set:

    # let the script find the right fold in a cross-validation run
    python -m scripts.predict_scan --cv-dir experiments/cross_validation/mis_adp/11.10.26/run1 \\
        --modality mis_adp --scan 1_midt_x200

    # or give one training run directly
    python -m scripts.predict_scan --run-dir <.../runs/11.10.26/run3> --scan 1_midt_x200

    # a test map of a holdout_cv run (the model that never saw the test maps)
    python -m scripts.predict_scan --run-dir experiments/holdout_cv/<date>/run1/runs/mis_adp/final_train \\
        --scan 1_midt_x100

    python -m scripts.predict_scan --list-scans --run-dir <run>     # which scans exist

    # several scans at once
    python -m scripts.predict_scan --run-dir <run> --scan 1_midt_x100 4_indre_x200

Output (in <run-dir>/scan_predictions/):
  <scan>_prediction.png   ground truth | probability | prediction | overlay, with boundary F1
  <scan>_pred_mask.png    the stitched predicted boundary mask (black lines on white)
  scan_scores.csv         whole-scan precision / recall / F1, one row per scan predicted
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

from src.dataset import SegmentationDataset, location_key
from src.predict import crop_index, get_device, predict_scan, read_params


def find_fold_run(cv_dir, modality, scan):
    """The run in a cross-validation folder where `scan` was the test set."""
    with open(Path(cv_dir) / "folds.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["modality"] == modality]
    if not rows:
        raise SystemExit(f"No runs for modality '{modality}' in {cv_dir}/folds.csv")
    for r in rows:
        if r["test_group"] in (scan, location_key(scan)):
            return Path(r["run_dir"])
    raise SystemExit(f"Scan {scan} was not a test group in {cv_dir}. "
                     f"Test groups: {[r['test_group'] for r in rows]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="a training run folder (best_unet.pth + params.csv)")
    ap.add_argument("--cv-dir", help="a cross-validation run folder (with folds.csv); use with --modality")
    ap.add_argument("--modality", help="with --cv-dir: which modality's model to use")
    ap.add_argument("--scan", nargs="+", help="scan key(s), e.g. 1_midt_x200 (several allowed)")
    ap.add_argument("--list-scans", action="store_true")
    ap.add_argument("--full-mask-dir", default=None,
                    help="folder with <scan>_full.png (default: PGs_full next to the mask dir)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tolerance", type=int, default=3)
    args = ap.parse_args()

    if not (args.cv_dir or args.run_dir):
        raise SystemExit("Give --run-dir or --cv-dir")
    if args.list_scans or not args.scan:
        if not args.run_dir:
            raise SystemExit("--list-scans needs --run-dir")
        p = read_params(args.run_dir)
        orientation_dir = p.get("orientation_dir") or None
        if orientation_dir and orientation_dir.startswith("default"):
            orientation_dir = None
        ds = SegmentationDataset(p["image_dir"], p["mask_dir"], transform=None,
                                 modality=p["modality"], orientation_dir=orientation_dir)
        print("Scans:", " ".join(sorted({s["map_key"] for s in ds.samples})))
        return

    for scan in args.scan:
        if args.cv_dir:
            if not args.modality:
                raise SystemExit("--cv-dir needs --modality")
            run_dir = find_fold_run(args.cv_dir, args.modality, scan)
            print(f"Using the fold where {scan} was the test set: {run_dir}")
        else:
            run_dir = Path(args.run_dir)
        predict_scan(run_dir, scan, args.full_mask_dir, args.threshold, args.tolerance)
        print(f"Saved to {run_dir / 'scan_predictions'}/ (score in scan_scores.csv)")


if __name__ == "__main__":
    main()