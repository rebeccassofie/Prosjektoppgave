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
from orix.quaternion import Orientation
from orix.quaternion.symmetry import Oh

from scripts.inspect.inspect_orientation_maps import find_scans, load_scan

MAX_CUBIC_MIS = 62.8   # largest possible misorientation between two cubic crystals (deg)


def neighbour_misorientation(ori, valid, step=1):
    """Max symmetry-aware misorientation (deg) from each pixel to the pixels `step` px
    up, down, left and right. Not-indexed neighbours are ignored."""
    h, w = ori.shape
    out = np.zeros((h, w))
    right = np.asarray(ori[:, :-step].angle_with(ori[:, step:], degrees=True))  # (h, w-step)
    down = np.asarray(ori[:-step, :].angle_with(ori[step:, :], degrees=True))   # (h-step, w)
    right[~(valid[:, :-step] & valid[:, step:])] = 0
    down[~(valid[:-step, :] & valid[step:, :])] = 0
    out[:, :-step] = np.maximum(out[:, :-step], right)   # pixel vs its right neighbour
    out[:, step:] = np.maximum(out[:, step:], right)     # pixel vs its left neighbour
    out[:-step, :] = np.maximum(out[:-step, :], down)    # pixel vs the one below
    out[step:, :] = np.maximum(out[step:, :], down)      # pixel vs the one above
    return out


def orientation_features(euler, phases):
    """(H, W, 1) float32: misorientation to the nearest neighbours / 62.8."""
    h, w, _ = euler.shape
    valid = phases >= 0
    ori = Orientation.from_euler(euler.reshape(-1, 3), symmetry=Oh).reshape(h, w)
    mis = neighbour_misorientation(ori, valid, 1) / MAX_CUBIC_MIS
    return mis[..., None].astype(np.float32)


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