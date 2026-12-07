"""
TEST SCRIPT (standalone, safe to delete): does a misorientation map that only keeps
boundaries with a misorientation between --lo and --hi degrees (default 20-47, the range
suggested for PAG boundaries) match the MTEX PAG boundaries better than the normal map?

For every scan that has both an orientation map and a ground-truth image in PGs_full, it:
  1. computes the misorientation to the 4 nearest neighbours from the raw Euler angles,
     (a) the normal way: the largest misorientation of the 4 neighbours, and
     (b) filtered: each neighbour only counts if its misorientation is between lo and hi
         (filtered BEFORE taking the largest, so a 55 deg block boundary next to a 30 deg
         boundary does not hide the 30 deg one)
  2. turns the map with the flip/rotation that lines it up with the ground truth
  3. compares three boundary maps with the ground truth, using the same boundary F1 as the
     training (3 px tolerance, skeletonized):
       "mis > --hag"        every high-angle boundary (default > 15 deg)
       "mis lo-hi"          only boundaries between lo and hi degrees
       "mis lo-hi, cleaned" the same, without tiny fragments (< --min-size px)
  4. saves a figure per scan and a summary table

Nothing else in the project is changed, and no model is trained.

Usage (from the project root):
    python -m scripts.check_mispag                              # all scans, 20-47 deg
    python -m scripts.check_mispag --scans 1_midt_x100 4_indre_x200
    python -m scripts.check_mispag --lo 15 --hi 50              # try another range

Output in experiments/check_mispag/<lo>-<hi>deg/:
  <scan>_mispag.png   ground truth | normal misorientation | filtered | overlays
  summary.csv         precision / recall / F1 per scan and map type
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from orix.quaternion import Orientation
from orix.quaternion.symmetry import Oh
from PIL import Image
from scipy import ndimage as ndi

from src.orientation import find_scans, load_scan
from src.evaluate import _boundary_prf_single

# all 8 flips/rotations of a 2D map (same as generate_crops.py)
DIHEDRAL = {
    "as-is": lambda a: a, "transpose": lambda a: a.swapaxes(0, 1),
    "flip up-down": lambda a: a[::-1], "flip left-right": lambda a: a[:, ::-1],
    "rotate 180": lambda a: np.rot90(a, 2), "rotate 90": lambda a: np.rot90(a, 1),
    "rotate 270": lambda a: np.rot90(a, 3), "anti-transpose": lambda a: np.rot90(a, 2).swapaxes(0, 1),
}


def neighbour_angles(ori, valid, step=1):
    """Misorientation (deg) to the right and lower neighbour; 0 where a pixel is not indexed."""
    right = np.asarray(ori[:, :-step].angle_with(ori[:, step:], degrees=True))
    down = np.asarray(ori[:-step, :].angle_with(ori[step:, :], degrees=True))
    right[~(valid[:, :-step] & valid[:, step:])] = 0
    down[~(valid[:-step, :] & valid[step:, :])] = 0
    return right, down


def max_over_neighbours(right, down, shape, step=1):
    """Per pixel: the largest of the misorientations to its 4 neighbours."""
    out = np.zeros(shape)
    out[:, :-step] = np.maximum(out[:, :-step], right)
    out[:, step:] = np.maximum(out[:, step:], right)
    out[:-step, :] = np.maximum(out[:-step, :], down)
    out[step:, :] = np.maximum(out[step:, :], down)
    return out


def misorientation_maps(euler, phases, lo, hi):
    """(normal, filtered) misorientation maps in degrees. The filtered one only keeps
    neighbour misorientations between lo and hi (filtered before taking the maximum)."""
    h, w, _ = euler.shape
    ori = Orientation.from_euler(euler.reshape(-1, 3), symmetry=Oh).reshape(h, w)
    right, down = neighbour_angles(ori, phases >= 0)
    normal = max_over_neighbours(right, down, (h, w))
    keep = lambda a: np.where((a >= lo) & (a <= hi), a, 0.0)
    filtered = max_over_neighbours(keep(right), keep(down), (h, w))
    return normal, filtered


def align_to_gt(normal, gt, hag):
    """The flip/rotation (and crop to the ground-truth size) that lines the misorientation
    map up with the ground truth: the one where most high-angle pixels lie near a GT boundary."""
    near_gt = ndi.binary_dilation(gt, iterations=2)
    best, best_score = None, -1.0
    for name, f in DIHEDRAL.items():
        a = f(normal)
        if a.shape[0] < gt.shape[0] or a.shape[1] < gt.shape[1]:
            continue
        hi_ang = a[:gt.shape[0], :gt.shape[1]] > hag
        score = (hi_ang & near_gt).sum() / max(hi_ang.sum(), 1)
        if score > best_score:
            best, best_score = name, score
    return best, best_score


def remove_small(mask, min_size):
    """Removes connected pieces smaller than min_size pixels."""
    if min_size <= 0:
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_size
    return keep[lab]


def overlay(gt, pred):
    img = np.ones(gt.shape + (3,))
    img[gt] = [0.85, 0.2, 0.2]          # ground truth only: red
    img[pred] = [0.15, 0.35, 0.85]      # map only: blue
    img[gt & pred] = [0.1, 0.1, 0.1]    # both: black
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-root", default="datasets/raw/orientation_maps",
                    help="raw euler_angles(rad).npy per scan (same as generate_crops.py)")
    ap.add_argument("--full-mask-dir", default="datasets/cropped/PGs_full",
                    help="ground truth <scan>_full.png from generate_crops.py")
    ap.add_argument("--scans", nargs="*", default=None, help="default: every scan with a ground truth")
    ap.add_argument("--lo", type=float, default=20.0)
    ap.add_argument("--hi", type=float, default=47.0)
    ap.add_argument("--hag", type=float, default=15.0, help="'high-angle' limit for the normal map")
    ap.add_argument("--min-size", type=int, default=10, help="fragments smaller than this are removed (cleaned)")
    ap.add_argument("--tolerance", type=int, default=3)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"experiments/check_mispag/{args.lo:g}-{args.hi:g}deg")
    out_dir.mkdir(parents=True, exist_ok=True)
    full_dir, map_root = Path(args.full_mask_dir), Path(args.map_root)
    gts = {p.name[:-len("_full.png")]: p for p in sorted(full_dir.glob("*_full.png"))}
    scans = {"_".join(f.relative_to(map_root).parts): f for f in find_scans(map_root)}
    keys = args.scans or sorted(gts)

    rows = []
    for key in keys:
        if key not in gts:
            print(f"{key}: no ground truth in {full_dir}, skipped")
            continue
        # orientation folders often lack the magnification (1_midt instead of 1_midt_x100)
        folder = scans.get(key) or scans.get("_".join(key.split("_")[:2]))
        if folder is None:
            print(f"{key}: no orientation map in {map_root}, skipped")
            continue
        gt = np.array(Image.open(gts[key]).convert("L")) < 127
        euler, phases = load_scan(folder)[:2]
        normal, filtered = misorientation_maps(euler, np.asarray(phases), args.lo, args.hi)
        name, score = align_to_gt(normal, gt, args.hag)
        if name is None:
            print(f"{key}: orientation map {normal.shape} is smaller than the ground truth {gt.shape}, skipped")
            continue
        H, W = gt.shape
        normal = DIHEDRAL[name](normal)[:H, :W]
        filtered = DIHEDRAL[name](filtered)[:H, :W]
        print(f"{key}: aligned with '{name}' ({score:.0%} of the high-angle pixels lie near a GT boundary)")

        maps = {f"mis > {args.hag:g} deg": normal > args.hag,
                f"mis {args.lo:g}-{args.hi:g} deg": filtered > 0,
                f"mis {args.lo:g}-{args.hi:g} deg, cleaned": remove_small(filtered > 0, args.min_size)}
        for label, m in maps.items():
            P, R, F1 = _boundary_prf_single(m, gt, args.tolerance)
            rows.append({"scan": key, "map": label, "precision": round(P, 4),
                         "recall": round(R, 4), "f1": round(F1, 4)})
            print(f"   {label:28s} F1 {F1:.3f}  (P {P:.3f}, R {R:.3f})")

        labels = list(maps)
        panels = [(~gt, "Ground truth (MTEX)", "gray", None),
                  (normal, "Misorientation (deg)", "magma", (0, 62.8)),
                  (filtered, f"Only {args.lo:g}-{args.hi:g} deg", "magma", (0, 62.8)),
                  (overlay(gt, maps[labels[0]]), f"{labels[0]} vs GT", None, None),
                  (overlay(gt, maps[labels[2]]), f"{labels[2]} vs GT", None, None)]
        fig, axes = plt.subplots(1, 5, figsize=(26, 5.8))
        for ax, (img, title, cmap, lim) in zip(axes, panels):
            kw = {"vmin": lim[0], "vmax": lim[1]} if lim else {}
            ax.imshow(img, cmap=cmap, interpolation="nearest", **kw)
            f1 = next((r["f1"] for r in rows if r["scan"] == key and r["map"] in title), None)
            ax.set_title(title + (f"  (F1 {f1:.3f})" if f1 is not None else ""))
            ax.axis("off")
        fig.suptitle(f"{key}  |  overlays: red = GT only, blue = map only, black = both")
        plt.tight_layout()
        plt.savefig(out_dir / f"{key}_mispag.png", dpi=110)
        plt.close(fig)

    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("\nMean over scans:")
        for label in dict.fromkeys(r["map"] for r in rows):
            rs = [r for r in rows if r["map"] == label]
            print(f"  {label:28s} F1 {np.mean([r['f1'] for r in rs]):.3f}  "
                  f"(P {np.mean([r['precision'] for r in rs]):.3f}, R {np.mean([r['recall'] for r in rs]):.3f})")
        print(f"Saved figures and summary.csv in {out_dir}")


if __name__ == "__main__":
    main()