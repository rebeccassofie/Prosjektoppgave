"""Turning the MTEX grain maps (.mat) into boundary masks, and cropping.

Used by scripts/generate_crops.py and scripts/make_full_mask.py.
"""
from pathlib import Path

import numpy as np
import scipy.io
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters.rank import modal
from skimage.morphology import disk
from skimage.segmentation import find_boundaries

# All 8 flips/rotations of a (H, W) or (H, W, C) array. The MTEX maps are usually the
# transpose of the IQ/ADP maps, but not always (2_910nr5_x200 is anti-transposed).
ORIENTATIONS = {
    "as-is":            lambda a: a,
    "transpose":        lambda a: a.swapaxes(0, 1),
    "flip up-down":     lambda a: np.flipud(a),
    "flip left-right":  lambda a: np.fliplr(a),
    "rotate 180":       lambda a: np.rot90(a, 2),
    "rotate 90":        lambda a: np.rot90(a, 1),
    "rotate 270":       lambda a: np.rot90(a, 3),
    "anti-transpose":   lambda a: np.rot90(a, 2).swapaxes(0, 1),
}


# ------------------------------------------------------------------ loading
def load_mat_array(path):
    """The array stored in a .mat file (the first variable if there are several)."""
    data = scipy.io.loadmat(path)
    keys = [k for k in data if not k.startswith("__")]

    print(f"Keys found in {path}: {keys}")
    for k in keys:
        print(f"  '{k}': shape={data[k].shape}, dtype={data[k].dtype}")

    if len(keys) > 1:
        print(f"Multiple keys found, using '{keys[0]}' -- edit load_mat_array() to change this.")
    return data[keys[0]]


# ------------------------------------------------------------------ aligning with IQ/ADP
def _zscore(img):
    img = np.asarray(img, dtype=float)
    good = np.isfinite(img)
    out = (img - img[good].mean()) / (img[good].std() + 1e-9)
    out[~good] = 0.0
    return out


def orientation_scores(mask, iq, adp):
    """For every flip/rotation of the mask that fits the image: how much darker IQ and ADP
    are on its boundaries than elsewhere (in std). The right one scores clearly highest."""
    iq_z, adp_z = _zscore(iq), _zscore(adp)
    filled = fill_nan_nearest(np.asarray(mask, dtype=float))

    scores = {}
    for name, fn in ORIENTATIONS.items():
        candidate = fn(filled)
        if candidate.shape != iq.shape:
            continue
        b = find_boundaries(candidate.astype(np.int64), mode="inner")
        if b.any() and (~b).any():
            scores[name] = 0.5 * ((iq_z[~b].mean() - iq_z[b].mean())
                                  + (adp_z[~b].mean() - adp_z[b].mean()))
    return scores


def align_mask_to_image(mask, iq, adp, min_margin=0.1):
    """Flips/rotates the mask so it lines up with IQ/ADP.
    Returns (aligned mask, name of the flip, margin to the second best).
    Raises an error if nothing fits or the best choice is unclear."""
    scores = orientation_scores(mask, iq, adp)
    if not scores:
        raise ValueError(f"No flip/rotation of mask {mask.shape} matches image shape {iq.shape}.")

    ranked = sorted(scores, key=scores.get, reverse=True)
    best = ranked[0]
    margin = scores[best] - (scores[ranked[1]] if len(ranked) > 1 else 0.0)
    if margin < min_margin:
        raise ValueError(f"Orientation unclear (best '{best}', margin {margin:.3f}); "
                         f"scores: {scores}. Check this scan by eye.")
    return ORIENTATIONS[best](mask), best, margin


def resize_mask_to(mask, target_shape):
    """Old alignment from the shape alone, kept for experiments/data_inspection.
    Fails for square maps and maps that need another flip; use align_mask_to_image."""
    if mask.shape == target_shape:
        return mask
    if mask.shape == target_shape[::-1]:
        return mask.T

    print(f"Mask shape {mask.shape} does not match target {target_shape} -- "
          f"resizing with nearest-neighbor interpolation.")
    zoom_factors = (target_shape[0] / mask.shape[0], target_shape[1] / mask.shape[1])
    return ndi.zoom(mask, zoom_factors, order=0)


# ------------------------------------------------------------------ cleaning the grain map
def fill_nan_nearest(mask):
    """Gives every NaN pixel (not indexed / not reconstructed) the grain ID of the nearest
    grain, so no boundaries are drawn around NaN patches."""
    nan = np.isnan(mask)
    if not nan.any():
        return mask
    idx = ndi.distance_transform_edt(nan, return_distances=False, return_indices=True)
    return mask[tuple(idx)]


def handle_nan_labels(mask):
    """Old NaN handling (one shared label for all NaN pixels), kept for experiments/."""
    nan_mask = np.isnan(mask)
    n_nan = nan_mask.sum()
    if n_nan > 0:
        sentinel = np.nanmax(mask) + 1 if np.isfinite(np.nanmax(mask)) else -1
        print(f"Found {n_nan} NaN pixels ({100 * n_nan / mask.size:.1f}%) -- "
              f"replacing with sentinel label {sentinel}.")
        mask = np.where(nan_mask, sentinel, mask)
    return mask


def denoise_labels(mask, radius=3):
    """Mode filter over a disk. radius=0 skips it (default in generate_crops, since the
    filter also removed real thin grains)."""
    if radius <= 0:
        return mask
    unique_vals, remapped = np.unique(mask, return_inverse=True)
    remapped = remapped.reshape(mask.shape).astype(np.uint16)
    return unique_vals[modal(remapped, disk(radius))]


def remove_small_regions(mask, min_size=50):
    """Merges every region smaller than min_size px into the grain around it
    (the neighbour label it touches most). Repeats until nothing changes."""
    mask = mask.copy()
    struct = ndi.generate_binary_structure(2, 2)      # 8-connectivity

    while True:
        removed_any = False
        for val in np.unique(mask):
            binary = mask == val
            components, n_components = ndi.label(binary, structure=struct)
            if n_components == 0:
                continue
            sizes = ndi.sum(binary, components, index=range(1, n_components + 1))

            for comp_id, size in enumerate(sizes, start=1):
                if size >= min_size:
                    continue
                island = components == comp_id

                # labels in the 1 px ring around the island
                ring = ndi.binary_dilation(island, structure=struct) & ~island
                neighbours = mask[ring]
                neighbours = neighbours[neighbours != val]
                if neighbours.size == 0:
                    continue

                vals, counts = np.unique(neighbours, return_counts=True)
                mask[island] = vals[np.argmax(counts)]
                removed_any = True

        if not removed_any:
            return mask


def mask_to_binary_boundary(mask):
    """Turns a grain map into a boundary image: 1.0 (white) = background, 0.0 (black) = boundary."""
    binary = np.ones(mask.shape, dtype=float)
    binary[find_boundaries(mask, mode="outer")] = 0.0
    return binary


# ------------------------------------------------------------------ finding the files
def find_mask_files(mask_root, suffix=".mat"):
    return sorted(Path(mask_root).rglob(f"*{suffix}"))


def find_modality_files(processed_dir, iq_pattern="iq_sdan", adp_pattern="adp_1Dsig"):
    """The IQ and ADP .npy files in one x*_processed folder."""
    iq_path, adp_path = None, None
    for f in Path(processed_dir).glob("*.npy"):
        if iq_pattern in f.name:
            iq_path = f
        elif adp_pattern in f.name:
            adp_path = f
    return iq_path, adp_path


def build_pairs(mask_root, image_root, mask_suffix=".mat", verbose=True):
    """Pairs every mask with its IQ/ADP files, matched by folder (not by file name):

        PGs/<sample>/<location>/<mask>         pairs with every SDA/<sample>/<location>/x*_processed
        PGs/<sample>/<location>/<mag>/<mask>   pairs only with SDA/<sample>/<location>/<mag>_processed

    Returns a list of {"sample", "location", "magnification", "mask_path", "iq_path", "adp_path"}.
    """
    mask_root = Path(mask_root)
    pairs, unmatched = [], []

    for mask_path in find_mask_files(mask_root, mask_suffix):
        parts = mask_path.relative_to(mask_root).parts
        if len(parts) == 3:
            sample, location, required_mag = parts[0], parts[1], None
        elif len(parts) == 4:
            sample, location, required_mag = parts[0], parts[1], parts[2]
        else:
            unmatched.append(str(mask_path))
            continue

        loc_dir = Path(image_root) / sample / location
        if not loc_dir.exists():
            unmatched.append(str(mask_path))
            continue

        found_any = False
        for processed_dir in sorted(loc_dir.glob("x*_processed")):
            magnification = processed_dir.name.replace("_processed", "")
            if required_mag is not None and magnification != required_mag:
                continue

            iq_path, adp_path = find_modality_files(processed_dir)
            if iq_path is None or adp_path is None:
                continue

            pairs.append({"sample": sample, "location": location, "magnification": magnification,
                          "mask_path": mask_path, "iq_path": iq_path, "adp_path": adp_path})
            found_any = True

        if not found_any:
            unmatched.append(str(mask_path))

    if verbose:
        print(f"Built {len(pairs)} mask/iq/adp pair(s).")
        if unmatched:
            print(f"Warning: {len(unmatched)} mask file(s) had no matching "
                  f"SDA images and were skipped: {unmatched}")
    return pairs


# ------------------------------------------------------------------ cropping and saving
def crop_non_overlapping(array, tile_size=128):
    """Cuts the array into tile_size x tile_size tiles from the top left corner.
    Edge strips that don't fill a whole tile are dropped.
    Returns [(n, tile)], n = 1, 2, ... row by row."""
    n_rows = array.shape[0] // tile_size
    n_cols = array.shape[1] // tile_size

    tiles = []
    for r in range(n_rows):
        for c in range(n_cols):
            tile = array[r * tile_size:(r + 1) * tile_size, c * tile_size:(c + 1) * tile_size]
            tiles.append((len(tiles) + 1, tile))
    return tiles


def save_float01_as_png(array, path):
    """Saves a 0-1 float array as an 8-bit PNG."""
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


def normalize_for_display(array):
    """Min-max scaling to 0-1 (the IQ/ADP maps are raw floats)."""
    lo, hi = np.nanmin(array), np.nanmax(array)
    return (array - lo) / (hi - lo + 1e-6)
