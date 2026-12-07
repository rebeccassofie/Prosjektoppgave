"""
Walks every .mat mask under --mask-root, pairs each with its iq/adp .npy
files under --image-root, and for each pair:

  1. Loads the mask, aligns it to the IQ/ADP maps (automatic flip/rotation
     check, see align_mask_to_image), fills NaN pixels with the nearest
     grain, and removes tiny regions
  2. Converts it to a binary boundary image (white background, black lines)
  3. Saves the images the crops are cut from -- the area covered by the crops,
     i.e. without the leftover edge strips (see 4):
       PGs_full/<sample>_<location>_<mag>_full.png      (boundary mask)
       SDA_full/<sample>_<location>_<mag>_iq_full.png   (iq,  min-max scaled over this area)
       SDA_full/<sample>_<location>_<mag>_adp_full.png  (adp, min-max scaled over this area)
     The crops in SDA/ are scaled per crop, so the grey levels of a crop and the same
     area in the full image differ slightly. The full images are for viewing/figures.
  4. Crops the boundary mask, iq, and adp into non-overlapping
     --crop-size x --crop-size tiles (leftover edge strips are dropped, not
     padded), using the SAME tile grid for all three so crop N always
     lines up across mask/iq/adp
  5. Saves each crop (mask -> PGs/, iq/adp -> SDA/, orientation -> orientation/):
       <sample>_<location>_<mag>_<n>.png       (mask boundary crop)
       <sample>_<location>_<mag>_iq_<n>.png    (iq crop)
       <sample>_<location>_<mag>_adp_<n>.png   (adp crop)
     in <output-dir>/orientation/:
       <sample>_<location>_<mag>_mis_<n>.npy   (misorientation crop, float32 (size, size, 1):
                                                misorientation to the nearest neighbours / 62.8)
       <sample>_<location>_<mag>_euler_<n>.npy (raw Euler crop, float32 (size, size, 3):
                                                phi1, Phi, phi2 in radians, as stored in the scan)
     The orientation crops are only made if the scan has files in --ori-feature-dir
     (from scripts/make_orientation_features.py) and --ori-map-root.
     Both are turned with the SAME flip/rotation, found once from the IQ map.
     Use --no-orientation to make only the mask/iq/adp crops.

Usage (run from the project root):
    python -m scripts.generate_crops                       # all defaults below
    python -m scripts.generate_crops --output-dir datasets/cropped --crop-size 128
    python -m scripts.generate_crops --no-orientation      # only mask/iq/adp
    python -m scripts.generate_crops --help                # list all options
"""
import argparse
from pathlib import Path
import numpy as np

from src.orientation import load_orientation_inputs
from src.mask_utils import (
    build_pairs, load_mat_array, align_mask_to_image,
    fill_nan_nearest, denoise_labels, mask_to_binary_boundary,
    crop_non_overlapping, save_float01_as_png, normalize_for_display,
    remove_small_regions
)


def process_pair(pair, args):
    output_dir, crop_size = Path(args.output_dir), args.crop_size
    key = f"{pair['sample']}_{pair['location']}_{pair['magnification']}"
    print(f"\n--- {key} ---")

    mask = load_mat_array(str(pair["mask_path"]))
    iq = np.load(pair["iq_path"])
    adp = np.load(pair["adp_path"])

    print(f"mask raw: shape={mask.shape} | iq: shape={iq.shape} | adp: shape={adp.shape}")

    mask, orientation, margin = align_mask_to_image(mask.astype(float), iq, adp)
    print(f"aligned mask with '{orientation}' (margin {margin:.2f})")
    mask = fill_nan_nearest(mask)
    denoised = denoise_labels(mask, radius=args.mode_filter_radius)
    denoised = remove_small_regions(denoised, min_size=args.min_region_size)
    denoised = denoised.astype(np.int64)

    boundary_full = mask_to_binary_boundary(denoised)

    output_dir_full = output_dir / "PGs_full"
    output_dir_sda_full = output_dir / "SDA_full"
    output_dir_PGs= output_dir / "PGs"
    output_dir_SDA= output_dir / "SDA"
    output_dir_ori = output_dir / "orientation"     # euler/mis .npy crops, kept apart from iq/adp
    for d in (output_dir_full, output_dir_sda_full, output_dir_PGs, output_dir_SDA):
        d.mkdir(parents=True, exist_ok=True)

    # Crop mask, iq, adp using the SAME grid so indices line up
    mask_tiles = crop_non_overlapping(boundary_full, crop_size)
    iq_tiles = crop_non_overlapping(iq, crop_size)
    adp_tiles = crop_non_overlapping(adp, crop_size)

    n_crops = len(mask_tiles)
    if n_crops == 0:
        print(f"  WARNING: {key} is smaller than {crop_size}x{crop_size} "
              f"({boundary_full.shape}) -- no crops produced.")
        return 0

    # Save the images the crops come from: the area covered by the crop grid
    h = (boundary_full.shape[0] // crop_size) * crop_size
    w = (boundary_full.shape[1] // crop_size) * crop_size
    save_float01_as_png(boundary_full[:h, :w], output_dir_full / f"{key}_full.png")
    save_float01_as_png(normalize_for_display(iq[:h, :w]), output_dir_sda_full / f"{key}_iq_full.png")
    save_float01_as_png(normalize_for_display(adp[:h, :w]), output_dir_sda_full / f"{key}_adp_full.png")
    print(f"saved full images ({h}x{w}, from {boundary_full.shape}) -> PGs_full/, SDA_full/")

    for (idx, mask_tile), (_, iq_tile), (_, adp_tile) in zip(mask_tiles, iq_tiles, adp_tiles):
        save_float01_as_png(mask_tile, output_dir_PGs / f"{key}_{idx}.png")
        save_float01_as_png(normalize_for_display(iq_tile), output_dir_SDA / f"{key}_iq_{idx}.png")
        save_float01_as_png(normalize_for_display(adp_tile), output_dir_SDA / f"{key}_adp_{idx}.png")

    print(f"saved {n_crops} crop(s) of size {crop_size}x{crop_size}")

    # orientation inputs (misorientation + raw Euler): same tile grid, saved as float .npy
    if not args.no_orientation:
        arrays = load_orientation_inputs(pair, iq, args.ori_feature_dir, args.ori_map_root)
        if arrays:
            output_dir_ori.mkdir(parents=True, exist_ok=True)
        for name, arr in arrays.items():
            for idx, tile in crop_non_overlapping(arr, crop_size):
                np.save(output_dir_ori / f"{key}_{name}_{idx}.npy", tile)
            print(f"  saved {name} crops ({arr.shape[-1]} channel(s)) -> {output_dir_ori}")
    return n_crops


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mask-root", default="datasets/raw/PGs", help="MTEX .mat masks")
    ap.add_argument("--image-root", default="datasets/raw/SDA", help="iq/adp .npy maps")
    ap.add_argument("--output-dir", default="datasets/cropped")
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--mode-filter-radius", type=int, default=0,
                    help="0 = off (was 3); the mode filter erased real boundaries")
    ap.add_argument("--min-region-size", type=int, default=50)
    ap.add_argument("--ori-feature-dir", default="datasets/raw/orientation_features/mis",
                    help="misorientation .npy files from make_orientation_features.py")
    ap.add_argument("--ori-map-root", default="datasets/raw/orientation_maps",
                    help="raw euler_angles(rad).npy per scan")
    ap.add_argument("--no-orientation", action="store_true",
                    help="skip the euler/mis crops, make only mask/iq/adp")
    return ap.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.mask_root, args.image_root)

    total_crops = 0
    for pair in pairs:
        total_crops += process_pair(pair, args)

    print(f"\nDone. {len(pairs)} mask(s) processed, {total_crops} total crop(s) "
          f"saved to {output_dir}/")


if __name__ == "__main__":
    main()