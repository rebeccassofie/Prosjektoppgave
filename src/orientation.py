"""EBSD orientation maps: loading the Euler angles, computing the misorientation feature,
and lining both up with the IQ/ADP maps.

Used by scripts/make_orientation_features.py, generate_crops.py and make_full_mask.py.
"""
from pathlib import Path

import numpy as np

from src.mask_utils import ORIENTATIONS

EULER_FILE = "euler_angles(rad).npy"
PHASE_FILE = "phases.npy"
MAX_CUBIC_MIS = 62.8    # largest possible misorientation between two cubic crystals (deg)


# ------------------------------------------------------------------ loading
def load_scan(folder):
    """Returns (euler (H, W, 3) in radians, phases (H, W), phase labels, how it was reshaped)."""
    phases = np.load(folder / PHASE_FILE, allow_pickle=False)
    euler = np.load(folder / EULER_FILE, allow_pickle=False).astype(float)
    h, w = phases.shape
    order = "already (H, W, 3)"

    if euler.ndim == 2:
        # one row per pixel: try both reshape orders and keep the smoother map
        # (Phi is not periodic, so it is a fair test)
        if euler.shape[0] != h * w:
            raise ValueError(f"{folder}: {euler.shape[0]} Euler rows but phase map is {h}x{w}")
        c = euler.reshape(h, w, 3)
        f = euler.reshape(w, h, 3).transpose(1, 0, 2)
        rough = lambda g: np.abs(np.diff(g[..., 1], axis=0)).mean() + np.abs(np.diff(g[..., 1], axis=1)).mean()
        euler, order = (c, "row-major (C)") if rough(c) <= rough(f) else (f, "column-major (F)")
    elif euler.shape[0] == 3 and euler.shape[1:] == (h, w):
        euler, order = np.moveaxis(euler, 0, -1), "channels-first, moved to last"

    label_file = folder / "phase_labels.txt"
    labels = label_file.read_text().strip() if label_file.exists() else ""
    return euler, phases, labels, order


def find_scans(root):
    """Every folder under root that has an Euler angle file."""
    return sorted(p.parent for p in Path(root).rglob(EULER_FILE))


# ------------------------------------------------------------------ misorientation feature
def neighbour_misorientation(ori, valid, step=1):
    """Largest misorientation (deg) from each pixel to its 4 neighbours `step` px away.
    Pixels that are not indexed are ignored."""
    h, w = ori.shape
    out = np.zeros((h, w))

    # angle between each pixel and the one to the right / below
    right = np.asarray(ori[:, :-step].angle_with(ori[:, step:], degrees=True))
    down = np.asarray(ori[:-step, :].angle_with(ori[step:, :], degrees=True))
    right[~(valid[:, :-step] & valid[:, step:])] = 0
    down[~(valid[:-step, :] & valid[step:, :])] = 0

    # each angle belongs to both pixels of the pair
    out[:, :-step] = np.maximum(out[:, :-step], right)
    out[:, step:] = np.maximum(out[:, step:], right)
    out[:-step, :] = np.maximum(out[:-step, :], down)
    out[step:, :] = np.maximum(out[step:, :], down)
    return out


def orientation_features(euler, phases):
    """(H, W, 1) float32: misorientation to the nearest neighbours / 62.8."""
    from orix.quaternion import Orientation      # imported here, so loading works without orix
    from orix.quaternion.symmetry import Oh

    h, w, _ = euler.shape
    ori = Orientation.from_euler(euler.reshape(-1, 3), symmetry=Oh).reshape(h, w)
    mis = neighbour_misorientation(ori, phases >= 0, 1) / MAX_CUBIC_MIS
    return mis[..., None].astype(np.float32)


# ------------------------------------------------------------------ lining up with IQ/ADP
def scan_names(pair):
    """Possible names of a scan in the orientation folders. Most lack the magnification
    (1_midt instead of 1_midt_x200), so the full name is tried first."""
    return [f"{pair['sample']}_{pair['location']}_{pair['magnification']}",
            f"{pair['sample']}_{pair['location']}"]


def find_alignment(mis, iq):
    """The flip/rotation (name in ORIENTATIONS) that lines the misorientation map up with IQ,
    or None if no shape fits. IQ is dark where the misorientation is high, so the right one
    has the most negative correlation."""
    iq_flat = np.nan_to_num(iq.astype(float), nan=np.nanmean(iq)).ravel()
    corr = {name: np.corrcoef(f(mis).ravel(), iq_flat)[0, 1]
            for name, f in ORIENTATIONS.items() if f(mis).shape == iq.shape}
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
    """The misorientation map and the Euler angles of one scan, lined up with IQ.
    Returns {"mis": (H, W, 1), "euler": (H, W, 3)} with the ones that were found, or {}."""
    names = scan_names(pair)
    feature_dir, map_root = Path(feature_dir), Path(map_root)

    # find the files (the first name that exists)
    feat_path = next((feature_dir / f"{n}.npy" for n in names
                      if (feature_dir / f"{n}.npy").exists()), None)
    scans = {"_".join(f.relative_to(map_root).parts): f for f in find_scans(map_root)}
    euler_folder = next((scans[n] for n in names if n in scans), None)

    arrays = {}
    if feat_path is not None:
        arrays["mis"] = np.load(feat_path)[..., :1]
    if euler_folder is not None:
        arrays["euler"] = load_scan(euler_folder)[0]
    missing = [n for n in ("mis", "euler") if n not in arrays]
    if missing:
        print(f"  no {' / '.join(missing)} found for {' or '.join(names)} -- those crops skipped")
    if not arrays:
        return {}

    # find the flip from the misorientation map (computed from the Euler angles if needed),
    # then turn both maps the same way
    if "mis" in arrays:
        mis = arrays["mis"][..., 0]
    else:
        mis = orientation_features(arrays["euler"], np.zeros(arrays["euler"].shape[:2]))[..., 0]
    best = find_alignment(mis, iq)
    if best is None:
        return {}
    return {k: np.ascontiguousarray(ORIENTATIONS[best](a), dtype=np.float32) for k, a in arrays.items()}
