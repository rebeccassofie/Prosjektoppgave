"""
Visualize Kikuchi patterns from an EBSD map (e.g. NORDIF Pattern.dat).

Only the patterns that are shown are read from disk, so this is fast
even for very large maps. Figures are saved as PNG files (works on a
cluster without a display).

Usage:
  python3 kikuchi_view.py data/Pattern.dat                 # 3x3 patterns spread over the map
  python3 kikuchi_view.py data/Pattern.dat --grid 4        # 4x4 patterns
  python3 kikuchi_view.py data/Pattern.dat --xy 300 280    # one specific pattern (x, y)
  python3 kikuchi_view.py data/Pattern.dat --xy 300 280 --xy 100 50
  python3 kikuchi_view.py data/Pattern.dat --raw           # no background correction
  python3 kikuchi_view.py data/Pattern.dat --size 120 --clahe        # 120x120 px, more contrast
  python3 kikuchi_view.py "data/Calibration (164,103)BS.bmp" --contrast 3       # gentle contrast
  python3 kikuchi_view.py "data/Calibration (164,103)BS.bmp" --denoise          # one saved image
  python3 kikuchi_view.py "data/Calibration (164,103)BS.bmp" --smooth
  python3 kikuchi_view.py "data/Calibration (164,103)BS.bmp" --denoise --clahe 0.008

Each pattern is shown raw and processed:
  static background removed -> dynamic background removed -> 3x3 neighbour average
  -> contrast stretched.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no display needed
import matplotlib.pyplot as plt
import numpy as np
import kikuchipy as kp
from PIL import Image
from skimage.exposure import equalize_adapthist
from skimage.transform import resize
from skimage.filters import gaussian
from skimage.restoration import denoise_nl_means


def get_pattern(s, x, y, process=True, average=True):
    """Return (raw, processed) 2D arrays for pattern at (x, y)."""
    nx, ny = s.axes_manager.navigation_shape
    # Read a small 3x3 neighbourhood around (x, y) (clipped at map edges)
    x0, x1 = max(x - 1, 0), min(x + 2, nx)
    y0, y1 = max(y - 1, 0), min(y + 2, ny)
    sub = s.inav[x0:x1, y0:y1]
    if sub._lazy:
        sub.compute(show_progressbar=False)
    sub = sub.deepcopy()
    raw = sub.data[y - y0, x - x0].copy()

    if not process:
        return raw, None

    if sub.static_background is not None:
        sub.remove_static_background(show_progressbar=False)
    sub.remove_dynamic_background(show_progressbar=False)
    if average and sub.data.shape[0] > 1 and sub.data.shape[1] > 1:
        sub.average_neighbour_patterns(window="gaussian", std=1,
                                       show_progressbar=False)
    sub.rescale_intensity(percentiles=(0.5, 99.5), show_progressbar=False)
    return raw, sub.data[y - y0, x - x0]


def enhance(img, size=None, clahe=None, stretch=True, smooth=None, denoise=None,
            contrast=None):
    """Resize (bicubic interpolation) and/or boost contrast of one 2D pattern.

    NB: resizing only interpolates between the measured pixels; it makes the
    pattern look smoother but adds no new detail.
    """
    out = img.astype(np.float64)
    if contrast:  # gentle: multiply deviations from the mean grey level
        if size and out.shape != (size, size):
            out = resize(out, (size, size), order=3, mode="reflect", anti_aliasing=False)
        if smooth:
            out = gaussian(out, sigma=smooth, preserve_range=True)
        m = out.mean()
        return np.clip(m + contrast * (out - m), 0, 255).round().astype(np.uint8)
    if size and out.shape != (size, size):
        out = resize(out, (size, size), order=3, mode="reflect", anti_aliasing=False)
    if smooth or denoise:
        out = (out - out.min()) / max(out.max() - out.min(), 1e-12)
    if smooth:   # light Gaussian smoothing, sigma in pixels
        out = gaussian(out, sigma=smooth)
    if denoise:  # non-local means: removes noise but keeps band edges sharp
        sig = np.std(out - gaussian(out, 1.5))
        out = denoise_nl_means(out, h=denoise * sig, sigma=sig, patch_size=5,
                               patch_distance=6, fast_mode=True)
    if stretch:
        lo, hi = np.percentile(out, (1, 99))
        out = np.clip((out - lo) / max(hi - lo, 1e-12), 0, 1)
    else:
        out = (out - out.min()) / max(out.max() - out.min(), 1e-12)
    if clahe:  # clahe = clip limit (strength)
        k = max(out.shape[0] // 4, 2)   # local contrast window ~1/4 of pattern
        out = equalize_adapthist(out, kernel_size=k, clip_limit=clahe)
    return (out * 255).round().astype(np.uint8)


IMAGE_EXT = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def view_image_file(path, args):
    """Contrast-enhance a single saved pattern image (e.g. a calibration BMP)."""
    raw = np.asarray(Image.open(path).convert("L"))
    proc = enhance(raw, args.size, args.clahe, smooth=args.smooth, denoise=args.denoise,
                   contrast=args.contrast)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(path).stem.replace(" ", "_").replace("(", "").replace(")", "")
    plt.imsave(out / f"{name}_enhanced.png", proc, cmap="gray", vmin=0, vmax=255)
    fig, ax = plt.subplots(1, 2, figsize=(6, 3.2))
    ax[0].imshow(raw, cmap="gray"); ax[0].set_title("original", fontsize=9)
    ax[1].imshow(proc, cmap="gray", vmin=0, vmax=255)
    ax[1].set_title("contrast enhanced", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{name}_compare.png", dpi=200)
    print(f"{path}: {raw.shape[1]}x{raw.shape[0]} px -> saved "
          f"{out / (name + '_enhanced.png')} and {name}_compare.png")


def main():
    ap = argparse.ArgumentParser(description="Plot Kikuchi patterns")
    ap.add_argument("file", help="EBSD file, e.g. data/Pattern.dat")
    ap.add_argument("--grid", type=int, default=3,
                    help="Show N x N patterns spread evenly over the map (default 3)")
    ap.add_argument("--xy", nargs=2, type=int, action="append", metavar=("X", "Y"),
                    help="Show the pattern at map position X Y (can be repeated)")
    ap.add_argument("--raw", action="store_true", help="Only raw patterns")
    ap.add_argument("--no-average", action="store_true",
                    help="Skip neighbour averaging")
    ap.add_argument("--scale", type=int, default=1,
                    help="Also save single PNGs enlarged N times (e.g. 5 -> 400x400 px)")
    ap.add_argument("--size", type=int,
                    help="Resize patterns to SIZE x SIZE px, e.g. 120 (interpolated)")
    ap.add_argument("--clahe", nargs="?", type=float, const=0.01, default=None,
                    metavar="STRENGTH",
                    help="Stronger local contrast (adaptive histogram equalization). "
                         "Optional strength, default 0.01; try 0.02-0.03 for more")
    ap.add_argument("--contrast", type=float, metavar="FACTOR",
                    help="Gentle contrast increase, e.g. 2 = twice the contrast "
                         "(no other processing). Try 2-4")
    ap.add_argument("--smooth", nargs="?", type=float, const=0.8, default=None,
                    metavar="SIGMA",
                    help="Light Gaussian smoothing before contrast (default 0.8 px)")
    ap.add_argument("--denoise", nargs="?", type=float, const=0.9, default=None,
                    metavar="STRENGTH",
                    help="Non-local-means denoising before contrast "
                         "(default 0.9; higher = smoother)")
    ap.add_argument("-o", "--outdir", default="kikuchi_figures")
    args = ap.parse_args()

    # Single image file(s), e.g. "Calibration (164,103)BS.bmp"
    if Path(args.file).suffix.lower() in IMAGE_EXT:
        view_image_file(args.file, args)
        return

    s = kp.load(args.file, lazy=True)
    nx, ny = s.axes_manager.navigation_shape
    print(f"Map: {nx} x {ny} patterns (x, y), pattern size "
          f"{s.axes_manager.signal_shape}")

    if args.xy:
        positions = [tuple(p) for p in args.xy]
    else:
        xs = np.linspace(0, nx - 1, args.grid + 2)[1:-1].astype(int)
        ys = np.linspace(0, ny - 1, args.grid + 2)[1:-1].astype(int)
        positions = list(dict.fromkeys((int(x), int(y)) for y in ys for x in xs))
    for x, y in positions:
        if not (0 <= x < nx and 0 <= y < ny):
            raise SystemExit(f"Position ({x}, {y}) is outside the map "
                             f"(x: 0-{nx-1}, y: 0-{ny-1})")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    patterns = [get_pattern(s, x, y, process=not args.raw,
                            average=not args.no_average) for x, y in positions]
    if args.size or args.clahe or args.smooth or args.denoise or args.contrast:
        patterns = [(enhance(r, args.size, None, stretch=False),
                     None if p is None else enhance(p, args.size, args.clahe,
                                                   smooth=args.smooth, denoise=args.denoise,
                                                   contrast=args.contrast))
                    for r, p in patterns]

    # Figure: one tile per position; raw + processed side by side
    n = len(positions)
    ncols = min(n, args.grid if not args.xy else n, 4)
    nrows = int(np.ceil(n / ncols))
    per = 1 if args.raw else 2
    fig, axes = plt.subplots(nrows, ncols * per,
                             figsize=(2.4 * ncols * per, 2.6 * nrows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, ((x, y), (raw, proc)) in enumerate(zip(positions, patterns)):
        r, c = divmod(i, ncols)
        a = axes[r, c * per]
        a.imshow(raw, cmap="gray")
        a.set_title(f"({x}, {y}) raw", fontsize=8)
        if proc is not None:
            b = axes[r, c * per + 1]
            b.imshow(proc, cmap="gray")
            b.set_title(f"({x}, {y}) processed", fontsize=8)
    fig.tight_layout()

    name = Path(args.file).stem
    fname = out / (f"{name}_patterns.png" if not args.xy else
                   f"{name}_patterns_" + "_".join(f"{x}-{y}" for x, y in positions) + ".png")
    fig.savefig(fname, dpi=200)
    print("Saved", fname)

    # Each pattern as its own PNG (exact pixels, grayscale)
    single = out / "single_patterns"
    single.mkdir(exist_ok=True)
    for (x, y), (raw, proc) in zip(positions, patterns):
        plt.imsave(single / f"{name}_x{x}_y{y}_raw.png", raw, cmap="gray")
        if proc is not None:
            plt.imsave(single / f"{name}_x{x}_y{y}_processed.png", proc, cmap="gray")
        if args.scale > 1:  # enlarged versions, easier to view
            for tag, img in (("raw", raw), ("processed", proc)):
                if img is not None:
                    big = np.kron(img, np.ones((args.scale, args.scale), img.dtype))
                    plt.imsave(single / f"{name}_x{x}_y{y}_{tag}_x{args.scale}.png",
                               big, cmap="gray")
    print(f"Saved {len(positions) * (1 if args.raw else 2)} single-pattern PNGs to", single)


if __name__ == "__main__":
    main()