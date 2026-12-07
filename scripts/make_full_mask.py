"""
Makes the ground truth boundary mask of ONE whole map (the full size, without
cutting away the edges that do not fill a whole crop), for figures.

It uses exactly the same steps as generate_crops.py:
  MTEX label map -> align with IQ/ADP -> fill NaN with the nearest grain ->
  merge regions < --min-region-size px -> boundary mask (black lines on white)

It also saves the IQ, ADP, MIS and the MTEX PAG map (random colours) of the same
map in full size, and an overview figure of all five, so the panels line up exactly.
MIS is read from make_orientation_features.py's output and turned with the same
flip/rotation as in generate_crops.py (found from the correlation with IQ).

Usage (from the project root):
    python -m scripts.make_full_mask --list                 # show the map names
    python -m scripts.make_full_mask --map 1_midt_x100

Output in figures/full_masks/<map>/:
    <map>_gt_full.png      ground truth boundary mask (black lines on white)
    <map>_iq_full.png      IQ  (min-max scaled over the whole map)
    <map>_adp_full.png     ADP (min-max scaled over the whole map)
    <map>_mis_full.png     MIS (misorientation / 62.8 deg, bright = high misorientation)
    <map>_pag_full.png     MTEX PAG map, one random colour per grain
    <map>_overview.png     top: IQ | ADP | MIS,  bottom: PAG map | ground truth
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

from src.mask_utils import (
    ORIENTATIONS, build_pairs, load_mat_array, align_mask_to_image, fill_nan_nearest,
    remove_small_regions, mask_to_binary_boundary, normalize_for_display,
)
from src.orientation import find_alignment, scan_names


def map_key(pair):
    return f"{pair['sample']}_{pair['location']}_{pair['magnification']}"


def load_mis(pair, feature_dir, iq):
    """The full misorientation map of this scan, lined up with IQ, or None if not found.
    The orientation files often lack the magnification (1_midt instead of 1_midt_x100)."""
    names = scan_names(pair)
    path = next((Path(feature_dir) / f"{n}.npy" for n in names
                 if (Path(feature_dir) / f"{n}.npy").exists()), None)
    if path is None:
        print(f"  no MIS found in {feature_dir} for {' or '.join(names)} -- MIS panel left out")
        return None
    mis = np.load(path)[..., 0]
    best = find_alignment(mis, iq)
    return None if best is None else np.ascontiguousarray(ORIENTATIONS[best](mis))


def random_colours(labels, seed=0):
    """(H, W, 3) image with one random colour per grain ID."""
    ids, inv = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(seed)
    palette = rng.uniform(0.25, 1.0, size=(len(ids), 3))
    return palette[inv].reshape(labels.shape + (3,))


def save_png(array01, path):
    Image.fromarray((np.clip(array01, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", help="map name, e.g. 1_midt_x100 (see --list)")
    ap.add_argument("--list", action="store_true", help="only list the map names")
    ap.add_argument("--mask-root", default="datasets/raw/PGs", help="MTEX .mat masks (as generate_crops.py)")
    ap.add_argument("--image-root", default="datasets/raw/SDA", help="iq/adp .npy maps (as generate_crops.py)")
    ap.add_argument("--mis-dir", default="datasets/raw/orientation_features/mis",
                    help="misorientation .npy files from make_orientation_features.py")
    ap.add_argument("--min-region-size", type=int, default=50, help="same default as generate_crops.py")
    ap.add_argument("--out-dir", default="figures/full_masks")
    args = ap.parse_args()

    pairs = {map_key(p): p for p in build_pairs(args.mask_root, args.image_root, verbose=False)}
    if args.list or not args.map:
        print("Maps:", " ".join(sorted(pairs)))
        return
    if args.map not in pairs:
        raise SystemExit(f"Unknown map '{args.map}'. Maps: {' '.join(sorted(pairs))}")
    pair = pairs[args.map]

    # ---- same steps as generate_crops.py
    mask = load_mat_array(str(pair["mask_path"])).astype(float)
    iq = np.load(pair["iq_path"])
    adp = np.load(pair["adp_path"])
    mask, orientation, margin = align_mask_to_image(mask, iq, adp)
    labels = fill_nan_nearest(mask)
    labels = remove_small_regions(labels, min_size=args.min_region_size).astype(np.int64)
    boundary = mask_to_binary_boundary(labels)            # 1 = background (white), 0 = boundary (black)

    # ---- save
    out = Path(args.out_dir) / args.map
    out.mkdir(parents=True, exist_ok=True)
    iq01, adp01 = normalize_for_display(iq), normalize_for_display(adp)
    pag = random_colours(labels)
    save_png(boundary, out / f"{args.map}_gt_full.png")
    save_png(iq01, out / f"{args.map}_iq_full.png")
    save_png(adp01, out / f"{args.map}_adp_full.png")
    mis = load_mis(pair, args.mis_dir, iq)
    if mis is not None:
        save_png(mis, out / f"{args.map}_mis_full.png")
    Image.fromarray((pag * 255).astype(np.uint8)).save(out / f"{args.map}_pag_full.png")

    # top row: the inputs, bottom row: what the model should find (centred)
    top = [(iq01, "(a) IQ", "gray"), (adp01, "(b) ADP", "gray")]
    if mis is not None:
        top.append((mis, "(c) MIS", "gray"))
    k = len(top)
    bottom = [(pag, f"({chr(97 + k)}) MTEX reconstruction", None),
              (boundary, f"({chr(98 + k)}) Ground truth", "gray")]
    ratio = iq.shape[0] / iq.shape[1]
    fig = plt.figure(figsize=(4.2 * k, 2 * 4.2 * ratio + 0.8))
    gs = GridSpec(2, 2 * k, figure=fig)
    axes = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(k)]
    off = k - 2                                   # centre the two bottom panels
    axes += [fig.add_subplot(gs[1, off + 2 * i:off + 2 * i + 2]) for i in range(2)]
    for ax, (img, title, cmap) in zip(axes, top + bottom):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None,
                  interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out / f"{args.map}_overview.png", dpi=200)
    plt.close(fig)

    h, w = boundary.shape
    print(f"{args.map}: {w} x {h} px (width x height), aligned with '{orientation}', "
          f"{len(np.unique(labels))} PAGs, {(boundary == 0).mean():.1%} boundary pixels")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()