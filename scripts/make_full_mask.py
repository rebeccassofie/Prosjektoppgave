"""
Makes the full-size ground truth mask of one map, plus IQ, ADP, MIS and the MTEX grain map,
and an overview figure of all of them. Unlike PGs_full/, the edges are not cut off.

The mask is made with the same steps as in generate_crops.py.

Usage (from the project root):
    python -m scripts.make_full_mask --list            # show the map names
    python -m scripts.make_full_mask --map 1_midt_x100
    python -m scripts.make_full_mask --map 1_midt_x100 --step-size 0.5    # with scalebar
    python -m scripts.make_full_mask --map 1_midt_x100 --step-size 0.5 --crop-size 128

Output in figures/full_masks/<map>/:
    <map>_gt_full.png     ground truth boundary mask (black lines on white)
    <map>_iq_full.png     IQ (min-max scaled)
    <map>_adp_full.png    ADP (min-max scaled)
    <map>_mis_full.png    misorientation / 62.8
    <map>_pag_full.png    MTEX grain map, one random colour per grain
    <map>_overview.png    top: IQ | ADP | MIS, bottom: grain map | ground truth
    <map>_<kind>_cropped.png   with --crop-size: the same images cut to the area the
                               crop grid covers (as PGs_full/ and SDA_full/)

The full and cropped images get a scalebar when --step-size (the EBSD step size in µm) is given.
The length is picked automatically, or set with --scalebar. The overview has no scalebar.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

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


def nice_length(width_um):
    """A round scalebar length, about a fifth of the image width."""
    for length in (1000, 500, 200, 100, 50, 20, 10, 5, 2, 1):
        if length <= width_um / 5:
            return length
    return 1


def add_scalebar(ax, step_size, length_um, color="white"):
    """Scalebar in the lower right corner, with an outline in the opposite colour.
    step_size: µm per pixel, length_um: length of the bar in µm."""
    font = fm.FontProperties(size=20, weight="bold")
    bar = AnchoredSizeBar(ax.transData, length_um / step_size, f"{length_um:g} µm",
                          loc="lower right", pad=0.4, borderpad=0.6, sep=4, color=color,
                          frameon=False, size_vertical=max(1, 0.012 * ax.get_images()[0].get_array().shape[0]),
                          label_top=True, fontproperties=font)
    # outline on the bar and the text, so they also show on busy parts of the image
    outline = [patheffects.withStroke(linewidth=2.5, foreground="black" if color == "white" else "white")]
    bar.size_bar.get_children()[0].set_path_effects(outline)
    bar.txt_label._text.set_path_effects(outline)
    ax.add_artist(bar)


def save_image(img, path, step_size=None, scalebar_um=None):
    """Saves a 0-1 image (gray or RGB) at its own size, one image pixel per PNG pixel.
    With step_size (µm per pixel) a scalebar is drawn on it."""
    if not step_size:
        save_float01_as_png(img, path)
        return

    h, w = img.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])          # the image fills the whole figure
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    # black bar on light images (e.g. the ground truth), white on dark ones
    corner = img[-h // 6:, -w // 3:]
    color = "black" if corner.mean() > 0.6 else "white"
    add_scalebar(ax, step_size, scalebar_um or nice_length(w * step_size), color)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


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
    ap.add_argument("--step-size", type=float, default=None,
                    help="EBSD step size in µm per pixel; adds a scalebar to the full images")
    ap.add_argument("--scalebar", type=float, default=None,
                    help="scalebar length in µm (default: picked from the map width)")
    ap.add_argument("--crop-size", type=int, default=None,
                    help="also save the images cut to the crop grid (128 in generate_crops.py)")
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

    if args.step_size is None:
        print("No --step-size given, so the full images have no scalebar.")
    images = {"gt": boundary, "iq": iq01, "adp": adp01, "mis": mis, "pag": pag}
    for name, img in images.items():
        if img is not None:
            save_image(img, out / f"{args.map}_{name}_full.png", args.step_size, args.scalebar)

    # the same images cut to the crop grid; edge strips that don't fill a crop are dropped
    if args.crop_size:
        h = (boundary.shape[0] // args.crop_size) * args.crop_size
        w = (boundary.shape[1] // args.crop_size) * args.crop_size
        # IQ/ADP are scaled over the cut area, like in SDA_full/
        cropped = {"gt": boundary[:h, :w], "iq": normalize_for_display(iq[:h, :w]),
                   "adp": normalize_for_display(adp[:h, :w]),
                   "mis": None if mis is None else mis[:h, :w], "pag": pag[:h, :w]}
        for name, img in cropped.items():
            if img is not None:
                save_image(img, out / f"{args.map}_{name}_cropped.png", args.step_size, args.scalebar)
        print(f"cropped images: {w} x {h} px (width x height)")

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
