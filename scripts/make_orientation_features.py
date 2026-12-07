"""
Turns each orientation map (Euler angles) into float input channels for the U-Net
and saves them as .npy (float32, shape (H, W, C)), so no PNG and no 8-bit rounding.

Feature (1 channel, "mis"): misorientation to the 4 nearest neighbours (max), in degrees / 62.8
  -> ~0 inside a grain, ~1 at the largest possible cubic misorientation

The misorientation is symmetry-aware (all 24 equivalent cube rotations are tried and the
smallest angle kept), and it does not change if the image is rotated or flipped, so the
flip/rot90 augmentations stay valid.

Usage (from the project root):
    python -m scripts.make_orientation_features
"""
import argparse
from pathlib import Path

import numpy as np

from src.orientation import find_scans, load_scan, orientation_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/raw/orientation_maps")
    ap.add_argument("--out-dir", default="datasets/raw/orientation_features")
    args = ap.parse_args()

    root, out_dir = Path(args.root), Path(args.out_dir) / "mis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in find_scans(root):
        key = "_".join(folder.relative_to(root).parts)
        euler, phases, _, _ = load_scan(folder)
        feat = orientation_features(euler, phases)
        np.save(out_dir / f"{key}.npy", feat)
        print(f"{key}: {feat.shape}  min {feat.min():.2f}  max {feat.max():.2f}")
    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()