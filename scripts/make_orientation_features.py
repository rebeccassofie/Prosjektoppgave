"""
Computes the misorientation feature of every orientation map and saves it as .npy
(float32, (H, W, 1)): the largest misorientation to the 4 nearest neighbours / 62.8,
so ~0 inside a grain and up to 1 at a boundary.

The misorientation takes the cubic symmetry into account, and it doesn't change when the
image is flipped or rotated, so the flip/rotation augmentations are still valid.

Usage (from the project root):
    python -m scripts.make_orientation_features
"""
import argparse
from pathlib import Path

import numpy as np

from src.orientation import find_scans, load_scan, orientation_features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/raw/orientation_maps")
    ap.add_argument("--out-dir", default="datasets/raw/orientation_features")
    args = ap.parse_args()

    root, out_dir = Path(args.root), Path(args.out_dir) / "mis"
    out_dir.mkdir(parents=True, exist_ok=True)

    for folder in find_scans(root):
        key = "_".join(folder.relative_to(root).parts)     # e.g. 1/midt becomes 1_midt
        euler, phases, _, _ = load_scan(folder)
        feat = orientation_features(euler, phases)
        np.save(out_dir / f"{key}.npy", feat)
        print(f"{key}: {feat.shape}  min {feat.min():.2f}  max {feat.max():.2f}")
    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()
