"""
Shows the training augmentations on any PNG image, for a figure.

Usage:
    python -m scripts.show_augmentations path/to/image.png
    python -m scripts.show_augmentations path/to/image.png --out augmentations.png

Panels: original, horizontal flip, vertical flip, rotation 90 deg, brightness +20 %,
contrast +20 %, gamma 1.2 (the largest changes used in training).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.gridspec import GridSpec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-path", default="datasets/augmentation/katt.png")
    ap.add_argument("--out", default="datasets/augmentation/katt_augmentations.png")
    args = ap.parse_args()

    img = np.array(Image.open(args.image_path).convert("L"), dtype=float) / 255.0   # grayscale, 0-1

    panels = [
        ("Original", img),
        ("Horizontal flip", img[:, ::-1]),
        ("Vertical flip", img[::-1, :]),
        ("Rotation 90°", np.rot90(img)),
        ("Brightness +20%", np.clip(img + 0.2, 0, 1)),
        ("Contrast +20%", np.clip((img - img.mean()) * 1.2 + img.mean(), 0, 1)),
        ("Gamma 1.8", img ** 1.8),
    ]

    fig = plt.figure(figsize=(10, 5.4))
    gs = GridSpec(2, 4, figure=fig, wspace=0.05, hspace=0.15)

    # original: first column, spanning both rows (centred vertically)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(panels[0][1], cmap="gray", vmin=0, vmax=1)
    ax.set_title(panels[0][0], fontsize=10)
    ax.axis("off")

    # the six augmentations: 2 x 3 grid to the right
    for i, (title, im) in enumerate(panels[1:]):
        ax = fig.add_subplot(gs[i // 3, 1 + i % 3])
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    out = Path(args.out) if args.out else Path(args.image_path).with_name(Path(args.image_path).stem + "_augmentations.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()