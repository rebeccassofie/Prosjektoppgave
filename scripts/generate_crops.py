"""
Makes the training crops from the raw maps.

For every MTEX mask (.mat) and its IQ/ADP maps:
  1. align the mask with IQ/ADP, fill NaN pixels with the nearest grain, merge tiny regions
  2. turn it into a boundary mask (black lines on white)
  3. cut mask, IQ, ADP (and mis/euler) into non-overlapping crops on the same grid,
     so crop n is the same area in every folder. Edge strips that don't fill a crop are dropped.

Output in --output-dir (<map> = <sample>_<location>_<magnification>):
  PGs/<map>_<n>.png                   boundary mask crops
  SDA/<map>_iq_<n>.png, _adp_<n>.png  IQ/ADP crops (min-max scaled per crop)
  orientation/<map>_mis_<n>.npy       misorientation / 62.8, (H, W, 1)
  orientation/<map>_euler_<n>.npy     Euler angles in radians, (H, W, 3)
  PGs_full/, SDA_full/                the whole area covered by the crops, for figures

The orientation crops need make_orientation_features.py to have been run first.

Usage (from the project root):
    python -m scripts.generate_crops
    python -m scripts.generate_crops --crop-size 128 --no-orientation
"""
import argparse
from pathlib import Path

import numpy as np

from src.mask_utils import (
    build_pairs, load_mat_array, align_mask_to_image, fill_nan_nearest, denoise_labels,
    remove_small_regions, mask_to_binary_boundary, crop_non_overlapping,
    save_float01_as_png, normalize_for_display,
)
from src.orientation import load_orientation_inputs


def process_pair(pair, args):
    """Makes all crops of one map. Returns the number of crops."""
    output_dir, crop_size = Path(args.output_dir), args.crop_size
    key = f"{pair['sample']}_{pair['location']}_{pair['magnification']}"
    print(f"\n--- {key} ---")

    # load
    mask = load_mat_array(str(pair["mask_path"]))
    iq = np.load(pair["iq_path"])
    adp = np.load(pair["adp_path"])
    print(f"mask raw: shape={mask.shape} | iq: shape={iq.shape} | adp: shape={adp.shape}")

    # grain map to boundary mask
    mask, orientation, margin = align_mask_to_image(mask.astype(float), iq, adp)
    print(f"aligned mask with '{orientation}' (margin {margin:.2f})")
    labels = fill_nan_nearest(mask)
    labels = denoise_labels(labels, radius=args.mode_filter_radius)
    labels = remove_small_regions(labels, min_size=args.min_region_size).astype(np.int64)
    boundary = mask_to_binary_boundary(labels)

    # cut into crops (the same grid for all three)
    mask_tiles = crop_non_overlapping(boundary, crop_size)
    iq_tiles = crop_non_overlapping(iq, crop_size)
    adp_tiles = crop_non_overlapping(adp, crop_size)
    if not mask_tiles:
        print(f"  WARNING: {key} is smaller than {crop_size}x{crop_size} "
              f"({boundary.shape}) -- no crops produced.")
        return 0

    dirs = {name: output_dir / name for name in ("PGs", "SDA", "PGs_full", "SDA_full", "orientation")}
    for name in ("PGs", "SDA", "PGs_full", "SDA_full"):
        dirs[name].mkdir(parents=True, exist_ok=True)

    # the full images, cut to the area the crops cover
    h = (boundary.shape[0] // crop_size) * crop_size
    w = (boundary.shape[1] // crop_size) * crop_size
    save_float01_as_png(boundary[:h, :w], dirs["PGs_full"] / f"{key}_full.png")
    save_float01_as_png(normalize_for_display(iq[:h, :w]), dirs["SDA_full"] / f"{key}_iq_full.png")
    save_float01_as_png(normalize_for_display(adp[:h, :w]), dirs["SDA_full"] / f"{key}_adp_full.png")
    print(f"saved full images ({h}x{w}, from {boundary.shape}) to PGs_full/, SDA_full/")

    # the crops
    for (idx, mask_tile), (_, iq_tile), (_, adp_tile) in zip(mask_tiles, iq_tiles, adp_tiles):
        save_float01_as_png(mask_tile, dirs["PGs"] / f"{key}_{idx}.png")
        save_float01_as_png(normalize_for_display(iq_tile), dirs["SDA"] / f"{key}_iq_{idx}.png")
        save_float01_as_png(normalize_for_display(adp_tile), dirs["SDA"] / f"{key}_adp_{idx}.png")
    print(f"saved {len(mask_tiles)} crop(s) of size {crop_size}x{crop_size}")

    # orientation crops (float .npy, same grid)
    if not args.no_orientation:
        arrays = load_orientation_inputs(pair, iq, args.ori_feature_dir, args.ori_map_root)
        if arrays:
            dirs["orientation"].mkdir(parents=True, exist_ok=True)
        for name, arr in arrays.items():
            for idx, tile in crop_non_overlapping(arr, crop_size):
                np.save(dirs["orientation"] / f"{key}_{name}_{idx}.npy", tile)
            print(f"  saved {name} crops ({arr.shape[-1]} channel(s)) to {dirs['orientation']}")

    return len(mask_tiles)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-root", default="datasets/raw/PGs", help="MTEX .mat masks")
    ap.add_argument("--image-root", default="datasets/raw/SDA", help="IQ/ADP .npy maps")
    ap.add_argument("--output-dir", default="datasets/cropped")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--mode-filter-radius", type=int, default=0,
                    help="0 = off; the mode filter removed real boundaries")
    ap.add_argument("--min-region-size", type=int, default=50)
    ap.add_argument("--ori-feature-dir", default="datasets/raw/orientation_features/mis",
                    help="misorientation .npy files from make_orientation_features.py")
    ap.add_argument("--ori-map-root", default="datasets/raw/orientation_maps",
                    help="raw Euler angles, one folder per scan")
    ap.add_argument("--no-orientation", action="store_true", help="only make the mask/IQ/ADP crops")
    return ap.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.mask_root, args.image_root)
    total = sum(process_pair(pair, args) for pair in pairs)
    print(f"\nDone. {len(pairs)} mask(s) processed, {total} total crop(s) saved to {output_dir}/")


if __name__ == "__main__":
    main()
