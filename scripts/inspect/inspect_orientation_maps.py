"""
Inspects the EBSD orientation maps (Euler angles) before using them for training.

Expected layout (one folder per scan, any depth):
    datasets/raw/orientation_maps/<sample>/<location>/[<mag>/]
        euler_angles(rad).npy   (H*W, 3) or (H, W, 3): phi1, Phi, phi2 in radians
        phases.npy              (H, W): phase id per pixel (-1 = not indexed)
        phase_labels.txt        phase names and ids

For every scan it writes to experiments/data_inspection/orientation_maps/:
    <scan>_overview.png     phase map, phi1 / Phi / phi2, Euler-RGB, IPF-Z colours,
                            raw "Euler jump" map vs. symmetry-aware misorientation map
    <scan>_boundaries.png   high-angle boundaries from the orientations, compared with
                            the PAG ground truth (if a PGs_full mask is found)
    <scan>_histograms.png   distributions of the three angles and of neighbour misorientations
    summary.csv             one row per scan

IPF colours and symmetry-aware misorientation need `orix` (pip install orix);
without it those panels are skipped.

Usage (from the project root):
    python -m scripts.inspect_orientation_maps
    python -m scripts.inspect_orientation_maps --key 1_midt --hagb 15
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

try:
    from orix.plot import IPFColorKeyTSL
    from orix.quaternion import Orientation
    from orix.quaternion.symmetry import Oh
    from orix.vector import Vector3d
    HAVE_ORIX = True
except ImportError:
    HAVE_ORIX = False

EULER_FILE = "euler_angles(rad).npy"
PHASE_FILE = "phases.npy"
NAMES = ["φ1", "Φ", "φ2"]

# all 8 flips/rotations, to check how the PAG mask lines up with the orientation map
DIHEDRAL = {
    "as-is": lambda a: a, "transpose": lambda a: a.T,
    "flip up-down": np.flipud, "flip left-right": np.fliplr,
    "rotate 180": lambda a: np.rot90(a, 2), "rotate 90": lambda a: np.rot90(a, 1),
    "rotate 270": lambda a: np.rot90(a, 3), "anti-transpose": lambda a: np.rot90(a, 2).T,
}


# ------------------------------------------------------------------ loading
def load_scan(folder):
    phases = np.load(folder / PHASE_FILE, allow_pickle=False)
    euler = np.load(folder / EULER_FILE, allow_pickle=False).astype(float)
    h, w = phases.shape
    order = "already (H, W, 3)"
    if euler.ndim == 2:
        if euler.shape[0] != h * w:
            raise ValueError(f"{folder}: {euler.shape[0]} Euler rows but phase map is {h}x{w}")
        # pick the reshape order that gives the smoother map (Phi is not periodic, so a fair test)
        c = euler.reshape(h, w, 3)
        f = euler.reshape(w, h, 3).transpose(1, 0, 2)
        rough = lambda g: np.abs(np.diff(g[..., 1], axis=0)).mean() + np.abs(np.diff(g[..., 1], axis=1)).mean()
        euler, order = (c, "row-major (C)") if rough(c) <= rough(f) else (f, "column-major (F)")
    elif euler.shape[0] == 3 and euler.shape[1:] == (h, w):
        euler, order = np.moveaxis(euler, 0, -1), "channels-first -> moved"
    labels = (folder / "phase_labels.txt").read_text().strip() if (folder / "phase_labels.txt").exists() else ""
    return euler, phases, labels, order


def find_scans(root):
    return sorted(p.parent for p in Path(root).rglob(EULER_FILE))


def find_gt(gt_dir, key, shape):
    """PGs_full masks are named <sample>_<location>_<mag>_full.png; the orientation folders
    may lack the magnification, so match on the start of the name and the image shape."""
    hits = []
    for p in sorted(Path(gt_dir).glob(f"{key}*_full.png")):
        m = np.array(Image.open(p).convert("L")) < 128          # black lines = boundary
        if m.shape == shape or m.shape == shape[::-1]:
            hits.append((p, m))
    return hits[0] if len(hits) == 1 else (None, None) if not hits else hits[0]


# ------------------------------------------------------------------ maps
def euler_rgb(euler, valid, phi_max):
    rgb = np.stack([euler[..., 0] / (2 * np.pi), euler[..., 1] / phi_max, euler[..., 2] / (2 * np.pi)], -1)
    rgb = np.clip(rgb, 0, 1)
    rgb[~valid] = 0
    return rgb


def naive_jump(euler, valid):
    """Largest raw angle difference (deg) to the right/lower neighbour, ignoring periodicity
    and symmetry -- shows why Euler angles cannot be fed to a CNN as they are."""
    d = np.zeros(euler.shape[:2])
    for axis in (0, 1):
        diff = np.degrees(np.abs(np.diff(euler, axis=axis))).max(-1)
        pad = [(0, 1), (0, 0)] if axis == 0 else [(0, 0), (0, 1)]
        d = np.maximum(d, np.pad(diff, pad))
    d[~valid] = np.nan
    return d


def orix_maps(euler, valid):
    """IPF-Z colours and symmetry-aware neighbour misorientation (deg)."""
    h, w, _ = euler.shape
    ori = Orientation.from_euler(euler.reshape(-1, 3), symmetry=Oh)
    ipf = IPFColorKeyTSL(Oh, direction=Vector3d.zvector()).orientation2color(ori).reshape(h, w, 3)
    ipf[~valid] = 0
    o = ori.reshape(h, w)
    mis = np.zeros((h, w))
    right = np.asarray(o[:, :-1].angle_with(o[:, 1:], degrees=True))
    down = np.asarray(o[:-1, :].angle_with(o[1:, :], degrees=True))
    mis[:, :-1] = np.maximum(mis[:, :-1], right)
    mis[:-1, :] = np.maximum(mis[:-1, :], down)
    mis[~valid] = np.nan
    return ipf, mis


def overlap(pred, gt, tol=1):
    """Share of GT boundary pixels within `tol` px of `pred` boundary pixels (recall-like)."""
    if gt.sum() == 0 or pred.sum() == 0:
        return 0.0
    near = ndi.distance_transform_edt(~pred) <= tol
    return float(near[gt].mean())


# ------------------------------------------------------------------ per scan
def inspect(folder, root, out_dir, gt_dir, hagb):
    key = "_".join(folder.relative_to(root).parts)
    euler, phases, labels, order = load_scan(folder)
    h, w = phases.shape
    valid = phases >= 0
    deg = np.degrees(euler[valid])
    phi_max = max(euler[..., 1].max(), 1e-6)
    print(f"\n=== {key} ===  {h} x {w} px | Euler order: {order} | "
          f"not indexed: {100 * (~valid).mean():.2f} %")
    for i, n in enumerate(NAMES):
        print(f"  {n}: {deg[:, i].min():6.1f} – {deg[:, i].max():6.1f} deg (mean {deg[:, i].mean():6.1f})")
    reduced = np.degrees(phi_max) < 65
    if reduced:
        print(f"  Φ ≤ {np.degrees(phi_max):.1f}°: angles look reduced to the cubic fundamental zone")
    zero_mismatch = int((np.all(euler == 0, -1) != ~valid).sum())
    if zero_mismatch:
        print(f"  !! {zero_mismatch} px where 'all angles 0' and 'not indexed' disagree")

    jump = naive_jump(euler, valid)
    ipf = mis = None
    if HAVE_ORIX:
        ipf, mis = orix_maps(euler, valid)

    # ---- overview figure
    panels = [
        (np.where(valid, phases, np.nan), "Phase map (white = not indexed)", "tab10", None),
        (np.where(valid, np.degrees(euler[..., 0]), np.nan), "φ1 (deg)", "twilight", (0, 360)),
        (np.where(valid, np.degrees(euler[..., 1]), np.nan), "Φ (deg)", "viridis", None),
        (np.where(valid, np.degrees(euler[..., 2]), np.nan), "φ2 (deg)", "twilight", (0, 360)),
        (euler_rgb(euler, valid, phi_max), "Euler RGB (φ1, Φ, φ2)", None, None),
        (ipf, "IPF-Z colours (cubic)", None, None),
        (np.clip(jump, 0, 90), "Raw Euler jump to neighbour (deg)", "magma", (0, 90)),
        (np.clip(mis, 0, 63) if mis is not None else None,
         "Misorientation to neighbour, symmetry-aware (deg)", "magma", (0, 63)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(22, 10.5))
    for ax, (img, title, cmap, lim) in zip(axes.flat, panels):
        ax.axis("off")
        if img is None:
            ax.text(0.5, 0.5, "needs orix\n(pip install orix)", ha="center", va="center")
            ax.set_title(title)
            continue
        kw = dict(interpolation="nearest")
        if cmap:
            kw["cmap"] = cmap
        if lim:
            kw["vmin"], kw["vmax"] = lim
        im = ax.imshow(img, **kw)
        ax.set_title(title)
        if cmap and cmap != "tab10" and img.ndim == 2:   # no colourbar for phase ids
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{key}   ({h} x {w} px)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{key}_overview.png", dpi=110)
    plt.close(fig)

    # ---- boundaries vs ground truth
    gt_path, gt = find_gt(gt_dir, key, (h, w))
    row_gt = {}
    if mis is not None:
        hab = np.nan_to_num(mis) >= hagb
        if gt is not None:
            scores = {n: overlap(hab, f(gt)) for n, f in DIHEDRAL.items() if f(gt).shape == (h, w)}
            best = max(scores, key=scores.get)
            gt_al = DIHEDRAL[best](gt)
            print(f"  GT {gt_path.name}: best alignment '{best}' "
                  f"({100 * scores[best]:.0f} % of PAG boundary on a ≥{hagb:g}° boundary; "
                  f"as-is {100 * scores.get('as-is', 0):.0f} %)")
            # chance level: the same mask shifted 25 px, so lines no longer sit on real boundaries
            chance = overlap(hab, np.roll(gt_al, (25, 25), axis=(0, 1)))
            print(f"  chance level (mask shifted 25 px): {100 * chance:.0f} %  "
                  f"-> PAG lines follow orientation boundaries only if clearly above this")
            share_pag = overlap(gt_al, hab)
            print(f"  only {100 * share_pag:.0f} % of all ≥{hagb:g}° boundaries are PAG boundaries")
            row_gt = {"gt_file": gt_path.name, "gt_best_alignment": best,
                      "pag_on_hagb_%": round(100 * scores[best], 1),
                      "chance_level_%": round(100 * chance, 1),
                      "hagb_that_are_pag_%": round(100 * share_pag, 1)}
        fig, axes = plt.subplots(1, 3 if gt is not None else 2, figsize=(21 if gt is not None else 14, 7))
        axes[0].imshow(ipf, interpolation="nearest")
        axes[0].set_title("IPF-Z colours")
        axes[1].imshow(~hab, cmap="gray", interpolation="nearest")
        axes[1].set_title(f"All boundaries ≥ {hagb:g}° (from orientations)")
        if gt is not None:
            over = np.ones((h, w, 3))
            over[hab] = (0.75, 0.75, 0.75)
            over[gt_al] = (0.85, 0, 0)
            axes[2].imshow(over, interpolation="nearest")
            axes[2].set_title(f"Grey: ≥{hagb:g}° boundaries, red: PAG ground truth ({best})")
        for a in np.atleast_1d(axes):
            a.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{key}_boundaries.png", dpi=110)
        plt.close(fig)
    elif gt is None:
        print("  (no matching PGs_full mask found)")

    # ---- histograms
    n = 4 if mis is not None else 3
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    for i in range(3):
        axes[i].hist(deg[:, i], bins=90, color="C0")
        axes[i].set_title(f"{NAMES[i]} (deg)")
    if mis is not None:
        m = mis[np.isfinite(mis) & (mis > 0)]
        axes[3].hist(m, bins=63, range=(0, 63), color="C3", log=True)
        axes[3].axvline(hagb, color="k", ls="--", lw=1)
        axes[3].set_title("Neighbour misorientation (deg, log)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{key}_histograms.png", dpi=110)
    plt.close(fig)

    row = {"scan": key, "height": h, "width": w, "euler_order": order,
           "not_indexed_%": round(100 * (~valid).mean(), 3),
           "phi1_range_deg": f"{deg[:, 0].min():.1f}-{deg[:, 0].max():.1f}",
           "Phi_range_deg": f"{deg[:, 1].min():.1f}-{deg[:, 1].max():.1f}",
           "phi2_range_deg": f"{deg[:, 2].min():.1f}-{deg[:, 2].max():.1f}",
           "reduced_to_fundamental_zone": reduced, "phase_labels": labels.replace("\n", " | ")}
    if mis is not None:
        row[f"boundary_px_ge_{hagb:g}deg_%"] = round(100 * (np.nan_to_num(mis) >= hagb).mean(), 2)
    row.update(row_gt)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/raw/orientation_maps")
    ap.add_argument("--gt-dir", default="datasets/cropped/PGs_full")
    ap.add_argument("--out-dir", default="experiments/data_inspection/orientation_maps")
    ap.add_argument("--key", default=None, help="only scans whose name contains this text, e.g. 1_midt")
    ap.add_argument("--hagb", type=float, default=15.0, help="high-angle boundary threshold (deg)")
    args = ap.parse_args()

    root, out_dir = Path(args.root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not HAVE_ORIX:
        print("orix not installed: IPF and misorientation panels are skipped (pip install orix)")

    scans = [f for f in find_scans(root)
             if args.key is None or args.key in "_".join(f.relative_to(root).parts)]
    print(f"Found {len(scans)} scan(s) under {root}")
    rows = [inspect(f, root, out_dir, args.gt_dir, args.hagb) for f in scans]
    if rows:
        fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(out_dir / "summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
    print(f"\nSaved figures and summary.csv to {out_dir}/")


if __name__ == "__main__":
    main()