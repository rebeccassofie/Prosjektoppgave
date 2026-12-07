"""
Makes the full-size ground truth mask of one map, plus IQ, ADP, MIS and the MTEX grain map,
and an overview figure of all of them. Unlike PGs_full/, the edges are not cut off.

The mask is made with the same steps as in generate_crops.py.

Usage (from the project root):
    python -m scripts.make_full_mask --list            # show the map names
    python -m scripts.make_full_mask --map 1_midt_x100

Output in figures/full_masks/<map>/:
    <map>_gt_full.png     ground truth boundary mask (black lines on white)
    <map>_iq_full.png     IQ (min-max scaled)
    <map>_adp_full.png    ADP (min-max scaled)
    <map>_mis_full.png    misorientation / 62.8
    <map>_pag_full.png    MTEX grain map, one random colour per grain
    <map>_overview.png    top: IQ | ADP | MIS, bottom: grain map | ground truth
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from src.mask_utils import (
    ORIENTATIONS, build_pairs, load_mat_array, align_mask_to_image, fill_nan_nearest,
    remove_small_regions, mask_to_binary_boundary, normalize_for_display, save_float01_as_png,
)
from src.orientation import find_alignment, scan_names


def map_key(pair):
    return f"{pair['sample']}_{pair['location']}_{pair['magnification']}"


def load_mis(pair, feature_dir, iq):
    """The misorientation map of this scan lined up with IQ, or None if there is none."""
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
    """(H, W, 3) image with one random colour per grain."""
    ids, inv = np.unique(labels, return_inverse=True)
    palette = np.random.default_rng(seed).uniform(0.25, 1.0, size=(len(ids), 3))
    return palette[inv].reshape(labels.shape + (3,))


def plot_overview(top, bottom, save_path):
    """Inputs in the top row, grain map and ground truth centred below.
    top, bottom: lists of (image, title, colormap)."""
    k = len(top)
    ratio = top[0][0].shape[0] / top[0][0].shape[1]
    fig = plt.figure(figsize=(4.2 * k, 2 * 4.2 * ratio + 0.8))

    # every panel is 2 grid columns wide, so the two bottom panels can be centred
    gs = GridSpec(2, 2 * k, figure=fig)
    axes = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(k)]
    off = k - 2
    axes += [fig.add_subplot(gs[1, off + 2 * i:off + 2 * i + 2]) for i in range(2)]

    for ax, (img, title, cmap) in zip(axes, top + bottom):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None,
                  interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", help="map name, e.g. 1_midt_x100 (see --list)")
    ap.add_argument("--list", action="store_true", help="only list the map names")
    ap.add_argument("--mask-root", default="datasets/raw/PGs", help="MTEX .mat masks")
    ap.add_argument("--image-root", default="datasets/raw/SDA", help="IQ/ADP .npy maps")
    ap.add_argument("--mis-dir", default="datasets/raw/orientation_features/mis",
                    help="misorientation .npy files from make_orientation_features.py")
    ap.add_argument("--min-region-size", type=int, default=50, help="same default as generate_crops.py")
    ap.add_argument("--out-dir", default="figures/full_masks")
    args = ap.parse_args()

    # pick the map
    pairs = {map_key(p): p for p in build_pairs(args.mask_root, args.image_root, verbose=False)}
    if args.list or not args.map:
        print("Maps:", " ".join(sorted(pairs)))
        return
    if args.map not in pairs:
        raise SystemExit(f"Unknown map '{args.map}'. Maps: {' '.join(sorted(pairs))}")
    pair = pairs[args.map]

    # grain map to boundary mask (as in generate_crops.py)
    mask = load_mat_array(str(pair["mask_path"])).astype(float)
    iq = np.load(pair["iq_path"])
    adp = np.load(pair["adp_path"])
    mask, orientation, _ = align_mask_to_image(mask, iq, adp)
    labels = fill_nan_nearest(mask)
    labels = remove_small_regions(labels, min_size=args.min_region_size).astype(np.int64)
    boundary = mask_to_binary_boundary(labels)

    # save the single images
    out = Path(args.out_dir) / args.map
    out.mkdir(parents=True, exist_ok=True)
    iq01, adp01 = normalize_for_display(iq), normalize_for_display(adp)
    pag = random_colours(labels)
    mis = load_mis(pair, args.mis_dir, iq)

    save_float01_as_png(boundary, out / f"{args.map}_gt_full.png")
    save_float01_as_png(iq01, out / f"{args.map}_iq_full.png")
    save_float01_as_png(adp01, out / f"{args.map}_adp_full.png")
    if mis is not None:
        save_float01_as_png(mis, out / f"{args.map}_mis_full.png")
    save_float01_as_png(pag, out / f"{args.map}_pag_full.png")

    # overview figure, panels labelled (a), (b), ...
    top = [(iq01, "(a) IQ", "gray"), (adp01, "(b) ADP", "gray")]
    if mis is not None:
        top.append((mis, "(c) MIS", "gray"))
    k = len(top)
    bottom = [(pag, f"({chr(97 + k)}) MTEX reconstruction", None),
              (boundary, f"({chr(98 + k)}) Ground truth", "gray")]
    plot_overview(top, bottom, out / f"{args.map}_overview.png")

    h, w = boundary.shape
    print(f"{args.map}: {w} x {h} px (width x height), aligned with '{orientation}', "
          f"{len(np.unique(labels))} PAGs, {(boundary == 0).mean():.1%} boundary pixels")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
