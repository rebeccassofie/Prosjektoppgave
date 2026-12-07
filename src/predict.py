"""Predicting a whole map crop by crop with a trained model, and scoring it against
the full ground truth mask (PGs_full). Used by scripts/holdout_cv.py."""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.dataset import SegmentationDataset, location_key
from src.evaluate import _boundary_prf_single
from src.model import build_model, get_device


def read_params(run_dir):
    """The params.csv of a run as a dict (all values are strings)."""
    with open(Path(run_dir) / "params.csv") as f:
        return {row["parameter"]: row["value"] for row in csv.DictReader(f)}


def crop_index(name):
    """The crop number, e.g. '1_midt_x100_adp_17.png' gives 17."""
    return int(re.search(r"_(\d+)\.png$", name).group(1))


def save_scan_score(out_dir, row):
    """Adds (or replaces) this scan's row in <out_dir>/scan_scores.csv."""
    path = Path(out_dir) / "scan_scores.csv"
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["scan"] != row["scan"]]
    rows.append({k: str(v) for k, v in row.items()})
    rows.sort(key=lambda r: r["scan"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)


def _seen_in_training(p, scan):
    """Warning text if the run probably trained on this scan, else None."""
    test_groups = p.get("test_groups", "").split()
    if not test_groups and p.get("split", "").startswith("explicit"):
        return ("This model was trained on all maps (e.g. holdout_cv final_all), so this scan was "
                "in the TRAINING set. The score will be too optimistic. Use final_train instead.")
    if not test_groups:
        return ("This run used a random crop split, so crops of this scan were probably in the "
                "TRAINING set. The score will be too optimistic. Use a cross-validation fold instead.")
    if scan not in test_groups and location_key(scan) not in test_groups:
        return (f"{scan} was not the test set of this run (test: {test_groups}). "
                f"It was probably used for training or validation.")
    return None


def _save_figure(path, scan, modality, gt, prob, pred, P, R, F1):
    """Ground truth | probability | prediction | overlay of the two."""
    overlay = np.ones(gt.shape + (3,))
    overlay[gt] = [0.85, 0.2, 0.2]          # ground truth only: red
    overlay[pred] = [0.15, 0.35, 0.85]      # prediction only: blue
    overlay[gt & pred] = [0.1, 0.1, 0.1]    # both: black

    panels = [(~gt, "Ground truth (MTEX)", "gray"), (prob, "Boundary probability", "magma"),
              (~pred, "Prediction", "gray"), (overlay, "Overlay (red GT, blue pred)", None)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    for ax, (img, title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{scan}  |  {modality}  |  boundary F1 = {F1:.3f} (P {P:.2f}, R {R:.2f})")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close(fig)


def predict_scan(run_dir, scan, full_mask_dir=None, threshold=0.5, tolerance=3, ds=None, warn=True):
    """Predicts every crop of one map, stitches them together and scores the whole map.
    Saves the figure, the predicted mask and scan_scores.csv in <run_dir>/scan_predictions/.
    Returns the row written to scan_scores.csv."""
    run_dir = Path(run_dir)
    p = read_params(run_dir)

    # dataset with the same settings as in training
    if ds is None:
        orientation_dir = p.get("orientation_dir") or None
        if orientation_dir and orientation_dir.startswith("default"):
            orientation_dir = None
        ds = SegmentationDataset(p["image_dir"], p["mask_dir"], transform=None,
                                 modality=p["modality"], orientation_dir=orientation_dir)
    scans = sorted({s["map_key"] for s in ds.samples})
    if scan not in scans:
        raise SystemExit(f"Scan {scan} not found. Scans: {scans}")

    msg = _seen_in_training(p, scan)
    if msg and warn:
        print("!! " + msg)

    # predict every crop of the map
    device = get_device()
    model = build_model(int(p["in_channels"]), encoder_weights=None).to(device)
    model.load_state_dict(torch.load(run_dir / "best_unet.pth", map_location=device))
    model.eval()

    idxs = [i for i, s in enumerate(ds.samples) if s["map_key"] == scan]
    crops = {}                              # probability map of every crop, by crop number
    with torch.no_grad():
        for i in idxs:
            image, _ = ds[i]
            prob = torch.sigmoid(model(image.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
            crops[crop_index(ds.samples[i]["name"])] = prob
    crop = next(iter(crops.values())).shape[0]

    # stitch the crops back together (row by row, like generate_crops.py numbers them)
    full_dir = Path(full_mask_dir) if full_mask_dir else Path(p["mask_dir"]).parent / "PGs_full"
    gt_full = np.array(Image.open(full_dir / f"{scan}_full.png").convert("L")) < 127
    n_rows, n_cols = gt_full.shape[0] // crop, gt_full.shape[1] // crop

    prob = np.full((n_rows * crop, n_cols * crop), np.nan)
    for idx, c in crops.items():
        r, col = divmod(idx - 1, n_cols)
        prob[r * crop:(r + 1) * crop, col * crop:(col + 1) * crop] = c
    if np.isnan(prob).any():
        print(f"!! {np.isnan(prob).mean():.1%} of the map has no crop -- left empty")

    gt = gt_full[:n_rows * crop, :n_cols * crop]
    pred = np.nan_to_num(prob, nan=0.0) > threshold

    # score the whole map at once
    P, R, F1 = _boundary_prf_single(pred, gt, tolerance)
    print(f"{scan} ({p['modality']}): whole-scan boundary F1 = {F1:.3f}  "
          f"(precision {P:.3f}, recall {R:.3f}, tolerance {tolerance} px)")

    # save
    out = run_dir / "scan_predictions"
    out.mkdir(exist_ok=True)
    Image.fromarray(((~pred) * 255).astype(np.uint8)).save(out / f"{scan}_pred_mask.png")
    _save_figure(out / f"{scan}_prediction.png", scan, p["modality"], gt, prob, pred, P, R, F1)

    row = {"scan": scan, "modality": p["modality"], "precision": round(P, 4),
           "recall": round(R, 4), "boundary_f1": round(F1, 4), "n_crops": len(idxs),
           "threshold": threshold, "tolerance": tolerance,
           "scan_seen_in_training": "probably" if msg else "no"}
    save_scan_score(out, row)
    return row
