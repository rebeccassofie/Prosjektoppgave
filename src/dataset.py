"""The crop dataset (made by scripts/generate_crops.py) and the training augmentations.

Crop names:
    SDA/<map>_iq_<n>.png, SDA/<map>_adp_<n>.png     IQ and ADP crops
    PGs/<map>_<n>.png                               boundary mask (the same for every modality)
    orientation/<map>_mis_<n>.npy                   misorientation / 62.8, (H, W, 1)
    orientation/<map>_euler_<n>.npy                 raw Euler angles in radians, (H, W, 3)
where <map> = <sample>_<location>_<magnification>.
"""
import os
import re

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VALID_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# "_iq" / "_adp" in a crop name; removing it gives the mask name
MODALITY_INFIX_RE = re.compile(r"_(iq|adp)(?=_\d+\.[^.]+$)")
ORIENTATION_INFIX_RE = re.compile(r"_(mis|euler)(?=_\d+\.npy$)")

# for each orientation modality: (which .npy file, number of channels, add ADP as an extra channel?)
ORIENTATION_SPECS = {
    "mis":       ("mis",   1, False),
    "euler":     ("euler", 3, False),
    "mis_adp":   ("mis",   1, True),
    "euler_adp": ("euler", 3, True),
}
ORIENTATION_MODALITIES = tuple(ORIENTATION_SPECS)

# Euler angles are divided by their full range to get 0-1 (phi1, phi2: 0-2pi, Phi: 0-pi)
EULER_RANGE = np.array([2 * np.pi, np.pi, 2 * np.pi], dtype=np.float32)

# number of input channels per modality
MODALITY_CHANNELS = {"both": 1, "iq": 1, "adp": 1, "stacked": 2}
MODALITY_CHANNELS.update({m: n + int(adp) for m, (_, n, adp) in ORIENTATION_SPECS.items()})


# ------------------------------------------------------------------ names and groups
def map_key_from_mask_name(mask_filename):
    """The map a crop came from, e.g. '1_midt_x100_17.png' gives '1_midt_x100'."""
    return os.path.splitext(mask_filename)[0].rsplit("_", 1)[0]


def location_key(map_key):
    """The location of a map, e.g. '1_midt_x100' gives '1_midt'. Maps of one location at
    different magnifications overlap, so in cross-validation they should be in the same fold."""
    parts = map_key.split("_")
    if len(parts) > 2 and re.fullmatch(r"x\d+", parts[-1]):
        return "_".join(parts[:-1])
    return map_key


def group_of(map_key, group_by="location"):
    """Cross-validation group of a crop: its map ("map") or its location ("location")."""
    if group_by == "map":
        return map_key
    if group_by == "location":
        return location_key(map_key)
    raise ValueError(f"group_by must be 'map' or 'location', got {group_by!r}")


# ------------------------------------------------------------------ augmentation
def build_train_transform(brightness_contrast_p=0.3, gamma_p=0.3,
                          hflip_p=0.5, vflip_p=0.5, geometric_only=False):
    """Random flips and 90 degree rotations, plus brightness/contrast/gamma.
    geometric_only=True is used for the orientation inputs: their values are angles,
    so changing the brightness would change what they mean."""
    geometric = [
        A.HorizontalFlip(p=hflip_p),
        A.VerticalFlip(p=vflip_p),
        A.RandomRotate90(p=0.5),   # only 90/180/270, so no pixels have to be filled in
    ]
    if geometric_only:
        return A.Compose(geometric)
    return A.Compose(geometric + [
        A.RandomBrightnessContrast(p=brightness_contrast_p),
        A.RandomGamma(p=gamma_p),
    ])


def _warn_skipped(skipped, what):
    if skipped:
        print(f"Warning: {len(skipped)} crop(s) had no matching {what} and were skipped: "
              f"{skipped[:5]}" + (" ..." if len(skipped) > 5 else ""))


# ------------------------------------------------------------------ dataset
class SegmentationDataset(Dataset):
    """Input crops + boundary masks. Returns (image (C, H, W), mask (1, H, W), 1 = boundary).

    modality:
        "iq", "adp"   1 channel
        "both"        1 channel, IQ and ADP crops as separate samples
        "stacked"     2 channels: IQ, ADP of the same crop
        "mis"         1 channel: misorientation
        "euler"       3 channels: Euler angles (scaled to 0-1)
        "mis_adp"     "mis" + ADP as the last channel (2 channels)
        "euler_adp"   "euler" + ADP as the last channel (4 channels)

    orientation_dir: folder with the .npy crops (default: "orientation" next to image_dir).
    """

    def __init__(self, image_dir, mask_dir, transform=None, modality="both", orientation_dir=None):
        if modality not in MODALITY_CHANNELS:
            raise ValueError(f"modality must be one of {list(MODALITY_CHANNELS)}, got {modality!r}")
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.orientation_dir = orientation_dir or os.path.join(
            os.path.dirname(os.path.normpath(image_dir)), "orientation")
        self.transform = transform          # an albumentations Compose, or None
        self.modality = modality
        self.in_channels = MODALITY_CHANNELS[modality]
        self.samples = self._build_index()

    # finding the crops
    # every sample is a dict: image_paths, mask_path, name (for saving predictions), map_key

    def _build_index(self):
        if self.modality == "stacked":
            return self._build_stacked_index()
        if self.modality in ORIENTATION_MODALITIES:
            return self._build_orientation_index()

        samples, skipped = [], []
        for filename in self._image_crops():
            match = MODALITY_INFIX_RE.search(filename)
            if self.modality != "both" and (match is None or match.group(1) != self.modality):
                continue

            mask_filename = MODALITY_INFIX_RE.sub("", filename)
            mask_path = os.path.join(self.mask_dir, mask_filename)
            if not os.path.exists(mask_path):
                skipped.append(filename)
                continue

            samples.append({
                "image_paths": [os.path.join(self.image_dir, filename)],
                "mask_path": mask_path,
                "name": filename,
                "map_key": map_key_from_mask_name(mask_filename),
            })
        _warn_skipped(skipped, "mask")
        return samples

    def _build_stacked_index(self):
        """One sample per crop that has both an IQ and an ADP crop. Channels: [iq, adp]."""
        samples, skipped = [], []
        for filename in self._image_crops():
            match = MODALITY_INFIX_RE.search(filename)
            if match is None or match.group(1) != "adp":
                continue            # find each crop once, through its ADP file

            adp_path = os.path.join(self.image_dir, filename)
            iq_path = os.path.join(self.image_dir, MODALITY_INFIX_RE.sub("_iq", filename))
            mask_filename = MODALITY_INFIX_RE.sub("", filename)
            mask_path = os.path.join(self.mask_dir, mask_filename)
            if not (os.path.exists(iq_path) and os.path.exists(mask_path)):
                skipped.append(filename)
                continue

            samples.append({
                "image_paths": [iq_path, adp_path],
                "mask_path": mask_path,
                "name": MODALITY_INFIX_RE.sub("_stacked", filename),
                "map_key": map_key_from_mask_name(mask_filename),
            })
        _warn_skipped(skipped, "IQ crop or mask")
        return samples

    def _build_orientation_index(self):
        """One sample per mis/euler .npy crop (plus its ADP crop for the *_adp modalities)."""
        source, _, use_adp = ORIENTATION_SPECS[self.modality]
        if not os.path.isdir(self.orientation_dir):
            raise FileNotFoundError(
                f"Orientation crop folder {self.orientation_dir} not found. Run "
                f"make_orientation_features.py and generate_crops.py first, or pass orientation_dir.")

        samples, skipped = [], []
        for filename in sorted(os.listdir(self.orientation_dir)):
            match = ORIENTATION_INFIX_RE.search(filename)
            if match is None or match.group(1) != source:
                continue

            base = ORIENTATION_INFIX_RE.sub("", filename)[:-len(".npy")]     # <map>_<n>
            mask_path = os.path.join(self.mask_dir, base + ".png")
            paths = [os.path.join(self.orientation_dir, filename)]
            if use_adp:
                key, idx = base.rsplit("_", 1)
                paths.append(os.path.join(self.image_dir, f"{key}_adp_{idx}.png"))
            if not all(os.path.exists(p) for p in paths + [mask_path]):
                skipped.append(filename)
                continue

            samples.append({
                "image_paths": paths,
                "mask_path": mask_path,
                "name": ORIENTATION_INFIX_RE.sub(f"_{self.modality}", filename)[:-len(".npy")] + ".png",
                "map_key": map_key_from_mask_name(base + ".png"),
            })

        if not samples:
            print(f"Warning: no *_{source}_<idx>.npy orientation crops found in {self.orientation_dir}. "
                  f"Run make_orientation_features.py and generate_crops.py first.")
        _warn_skipped(skipped, "mask or ADP crop" if use_adp else "mask")
        return samples

    def _image_crops(self):
        """Image files in image_dir, without the *_full images."""
        return [f for f in sorted(os.listdir(self.image_dir))
                if f.lower().endswith(VALID_EXT) and "_full." not in f.lower()]

    # loading one sample

    def _load_image(self, sample):
        """Returns (image (H, W, C), scale). PNG crops stay uint8 until after augmentation
        (scale = 255); orientation inputs are already 0-1 (scale = 1)."""
        if self.modality in ORIENTATION_MODALITIES:
            source, n_channels, use_adp = ORIENTATION_SPECS[self.modality]
            image = np.load(sample["image_paths"][0]).astype(np.float32)[..., :n_channels]
            if source == "euler":
                image = image / EULER_RANGE
            if use_adp:
                adp = np.array(Image.open(sample["image_paths"][1]).convert("L"), dtype=np.float32) / 255.0
                image = np.concatenate([image, adp[..., None]], axis=-1)
            return image, 1.0

        # grayscale PNGs, one per channel
        channels = [np.array(Image.open(p).convert("L")) for p in sample["image_paths"]]
        return np.stack(channels, axis=-1), 255.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image, scale = self._load_image(sample)
        mask = np.array(Image.open(sample["mask_path"]).convert("L"))

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        # from (H, W, C) to (C, H, W), scaled to 0-1
        image = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1) / scale
        # masks are black lines on white, so dark pixels become 1 (boundary)
        mask = (torch.from_numpy(mask).float() < 127).float().unsqueeze(0)
        return image, mask
