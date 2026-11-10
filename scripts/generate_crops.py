"""
Walks every .mat mask under --mask-root, pairs each with its iq/adp .npy
files under --image-root, and for each pair:

  1. Loads the mask, aligns it to the IQ/ADP maps (automatic flip/rotation
     check, see align_mask_to_image), fills NaN pixels with the nearest
     grain, and removes tiny regions
  2. Converts it to a binary boundary image (white background, black lines)
  3. Saves the FULL boundary mask as <sample>_<location>_<mag>_full.png
  4. Crops the boundary mask, iq, and adp into non-overlapping
     --crop-size x --crop-size tiles (leftover edge strips are dropped, not
     padded), using the SAME tile grid for all three so crop N always
     lines up across mask/iq/adp
  5. Saves each crop (mask -> PGs/, iq/adp -> SDA/, orientation -> orientation/):
       <sample>_<location>_<mag>_<n>.png       (mask boundary crop)
       <sample>_<location>_<mag>_iq_<n>.png    (iq crop)
       <sample>_<location>_<mag>_adp_<n>.png   (adp crop)
     in <output-dir>/orientation/:
       <sample>_<location>_<mag>_mis2_<n>.npy  (misorientation crop, float32 (size, size, 2):
                                                ch 0 = misorientation 1 px, ch 1 = 3 px, both / 62.8;
                                                "mis" in dataset.py uses only ch 0)
       <sample>_<location>_<mag>_euler_<n>.npy (raw Euler crop, float32 (size, size, 3):
                                                phi1, Phi, phi2 in radians, as stored in the scan)
     The orientation crops are only made if the scan has files in --ori-feature-dir
     (from scripts/make_orientation_features.py --features mis2) and --ori-map-root.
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
from skimage.segmentation import find_boundaries

from scripts.inspect.inspect_orientation_maps import find_scans, load_scan
from src.mask_utils import (
    build_pairs, load_mat_array, align_mask_to_image,
    fill_nan_nearest, denoise_labels, mask_to_binary_boundary,
    crop_non_overlapping, save_float01_as_png, normalize_for_display,
    remove_small_regions
)

# all 8 flips/rotations of a (H, W[, C]) array
DIHEDRAL = {
    "as-is": lambda a: a, "transpose": lambda a: a.swapaxes(0, 1),
    "flip up-down": lambda a: a[::-1], "flip left-right": lambda a: a[:, ::-1],
    "rotate 180": lambda a: np.rot90(a, 2), "rotate 90": lambda a: np.rot90(a, 1),
    "rotate 270": lambda a: np.rot90(a, 3), "anti-transpose": lambda a: np.rot90(a, 2).swapaxes(0, 1),
}


def scan_names(pair):
    """Possible names of this scan in the orientation folders. Most lack the
    magnification (1_midt vs 1_midt_x200), so try the full key first, then without it."""
    return [f"{pair['sample']}_{pair['location']}_{pair['magnification']}",
            f"{pair['sample']}_{pair['location']}"]


def find_alignment(mis, iq):
    """Which flip/rotation makes the misorientation map line up with the IQ map.
    IQ is dark on boundaries, where misorientation is high, so the right one gives the
    most negative correlation. Returns the DIHEDRAL name, or None if no shape fits."""
    iq_flat = np.nan_to_num(iq.astype(float), nan=np.nanmean(iq)).ravel()
    corr = {name: np.corrcoef(f(mis).ravel(), iq_flat)[0, 1]
            for name, f in DIHEDRAL.items() if f(mis).shape == iq.shape}
    if not corr:
        print(f"  orientation map has shape {mis.shape}, IQ has {iq.shape} -- cannot be lined up, skipped")
        return None
    best = min(corr, key=corr.get)
    print(f"  orientation maps aligned with '{best}' "
          f"(corr with IQ {corr[best]:.2f}; as-is {corr.get('as-is', float('nan')):.2f})")
    if best != "as-is":
        print("  !! orientation map is flipped/rotated relative to IQ -- check the figure")
    if corr[best] > -0.1:
        print("  !! weak correlation with IQ -- alignment uncertain, check before training")
    return best


def load_orientation_inputs(pair, iq, feature_dir, map_root):
    """Loads the mis2 features and the raw Euler angles for this scan and turns both
    with the same flip/rotation so they line up with IQ/ADP and the mask.
    Returns {"mis2": (H, W, 2), "euler": (H, W, 3)} -- only the ones found -- or {}."""
    names = scan_names(pair)
    feature_dir, map_root = Path(feature_dir), Path(map_root)
    feat_path = next((feature_dir / f"{n}.npy" for n in names
                      if (feature_dir / f"{n}.npy").exists()), None)
    scans = {"_".join(f.relative_to(map_root).parts): f for f in find_scans(map_root)}
    euler_folder = next((scans[n] for n in names if n in scans), None)

    arrays = {}
    if feat_path is not None:
        arrays["mis2"] = np.load(feat_path)
    if euler_folder is not None:
        arrays["euler"] = load_scan(euler_folder)[0]           # (H, W, 3), radians
    missing = [n for n in ("mis2", "euler") if n not in arrays]
    if missing:
        print(f"  no {' / '.join(missing)} found for {' or '.join(names)} -- those crops skipped")
    if not arrays:
        return {}

    # the alignment is found from the misorientation map (or computed from the Euler angles)
    if "mis2" in arrays:
        mis = arrays["mis2"][..., 0]
    else:
        from scripts.make_orientation_features import orientation_features
        mis = orientation_features(arrays["euler"], np.zeros(arrays["euler"].shape[:2]), "mis")[..., 0]
    best = find_alignment(mis, iq)
    if best is None:
        return {}
    return {k: np.ascontiguousarray(DIHEDRAL[best](a), dtype=np.float32) for k, a in arrays.items()}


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
    output_dir_PGs= output_dir / "PGs"
    output_dir_SDA= output_dir / "SDA"
    output_dir_ori = output_dir / "orientation"     # euler/mis2 .npy crops, kept apart from iq/adp
    for d in (output_dir_full, output_dir_PGs, output_dir_SDA):
        d.mkdir(parents=True, exist_ok=True)

    # Save the full mask
    full_path = output_dir_full / f"{key}_full.png"
    save_float01_as_png(boundary_full, full_path)
    print(f"saved full mask -> {full_path.name}  (shape={boundary_full.shape})")

    # Crop mask, iq, adp using the SAME grid so indices line up
    mask_tiles = crop_non_overlapping(boundary_full, crop_size)
    iq_tiles = crop_non_overlapping(iq, crop_size)
    adp_tiles = crop_non_overlapping(adp, crop_size)

    n_crops = len(mask_tiles)
    if n_crops == 0:
        print(f"  WARNING: {key} is smaller than {crop_size}x{crop_size} "
              f"({boundary_full.shape}) -- no crops produced.")
        return 0

    for (idx, mask_tile), (_, iq_tile), (_, adp_tile) in zip(mask_tiles, iq_tiles, adp_tiles):
        save_float01_as_png(mask_tile, output_dir_PGs / f"{key}_{idx}.png")
        save_float01_as_png(normalize_for_display(iq_tile), output_dir_SDA / f"{key}_iq_{idx}.png")
        save_float01_as_png(normalize_for_display(adp_tile), output_dir_SDA / f"{key}_adp_{idx}.png")

    print(f"saved {n_crops} crop(s) of size {crop_size}x{crop_size}")

    # orientation inputs (mis2 features + raw Euler): same tile grid, saved as float .npy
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
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--mode-filter-radius", type=int, default=0,
                    help="0 = off (was 3); the mode filter erased real boundaries")
    ap.add_argument("--min-region-size", type=int, default=50)
    ap.add_argument("--ori-feature-dir", default="datasets/raw/orientation_features/mis2",
                    help="mis2 .npy files from make_orientation_features.py")
    ap.add_argument("--ori-map-root", default="datasets/raw/orientation_maps",
                    help="raw euler_angles(rad).npy per scan")
    ap.add_argument("--no-orientation", action="store_true",
                    help="skip the euler/mis2 crops, make only mask/iq/adp")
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