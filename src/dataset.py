import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A

VALID_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# SDA crops are named <sample>_<location>_<mag>_<modality>_<idx>.ext (modality
# is "iq" or "adp"), while their matching mask in PGs has no modality infix:
# <sample>_<location>_<mag>_<idx>.ext. Strip it to find the mask filename.
MODALITY_INFIX_RE = re.compile(r"_(iq|adp)(?=_\d+\.[^.]+$)")

# Orientation crops (from generate_crops.py) are float .npy files in their own
# folder (default: <crop folder>/orientation, next to <crop folder>/SDA):
#   <sample>_<location>_<mag>_mis_<idx>.npy    (H, W, 1) misorientation to the nearest neighbours / 62.8
#   <sample>_<location>_<mag>_euler_<idx>.npy  (H, W, 3) raw phi1, Phi, phi2 in radians
# Each orientation modality = (which .npy file, how many of its channels, add the ADP crop?)
ORIENTATION_SPECS = {
    "mis":       ("mis",   1, False),
    "euler":     ("euler", 3, False),
    "mis_adp":   ("mis",   1, True),
    "euler_adp": ("euler", 3, True),
}
ORIENTATION_MODALITIES = tuple(ORIENTATION_SPECS)
ORIENTATION_INFIX_RE = re.compile(r"_(mis|euler)(?=_\d+\.npy$)")
# raw Euler angles are only divided by their full range, so they become 0-1:
# phi1 and phi2 go 0-2pi, Phi goes 0-pi. Nothing else is done to them.
EULER_RANGE = np.array([2 * np.pi, np.pi, 2 * np.pi], dtype=np.float32)


def map_key_from_mask_name(mask_filename):
    """'<sample>_<location>_<mag>_<idx>.png' -> '<sample>_<location>_<mag>' (the scan the crop came from)."""
    return os.path.splitext(mask_filename)[0].rsplit("_", 1)[0]


def location_key(map_key):
    """'<sample>_<location>_<mag>' -> '<sample>_<location>'. Scans of the same location at
    different magnifications cover overlapping areas, so for cross-validation they should
    stay in the same fold."""
    parts = map_key.split("_")
    if len(parts) > 2 and re.fullmatch(r"x\d+", parts[-1]):
        return "_".join(parts[:-1])
    return map_key


def group_of(map_key, group_by="location"):
    """The cross-validation group a crop belongs to: its scan ("map") or its
    <sample>_<location> ("location", so magnifications of one place stay together)."""
    if group_by == "map":
        return map_key
    if group_by == "location":
        return location_key(map_key)
    raise ValueError(f"group_by must be 'map' or 'location', got {group_by!r}")


# number of input channels per modality
MODALITY_CHANNELS = {"both": 1, "iq": 1, "adp": 1, "stacked": 2}
MODALITY_CHANNELS.update({m: n + int(adp) for m, (_, n, adp) in ORIENTATION_SPECS.items()})


def build_train_transform(brightness_contrast_p=0.3, gamma_p=0.3,
                           hflip_p=0.5, vflip_p=0.5, geometric_only=False):  #undersøk hva alle gjør, få ut på bilder
    """
    Builds the training-time augmentation pipeline.

    geometric_only=True keeps only flips/rotations. Used for the orientation
    modalities: their values are angles (0.5 = ~31 deg), so changing
    brightness/contrast/gamma would change what they mean.
    """
    geometric = [
        A.HorizontalFlip(p=hflip_p),
        A.VerticalFlip(p=vflip_p),
        A.RandomRotate90(p=0.5), #90, 180, 270, hvis den roterer en annen måte vil den fylle inn med piksler
    ]
    if geometric_only:
        return A.Compose(geometric)
    return A.Compose(geometric + [
        A.RandomBrightnessContrast(p=brightness_contrast_p),
        A.RandomGamma(p=gamma_p),
    ])


class SegmentationDataset(Dataset):
    """
    Reads crops from `image_dir` (cropped/SDA, containing both iq and adp
    crops) and their matching boundary masks from `mask_dir` (cropped/PGs),
    as produced by scripts/generate_crops.py.

    image_dir holds iq and adp crops together, named
    <sample>_<location>_<mag>_<modality>_<idx>.png, while mask_dir holds one
    mask per crop location, named <sample>_<location>_<mag>_<idx>.png (no
    modality infix, since the same mask applies to both modalities). The
    modality infix is stripped to look up each crop's mask.

    Orientation crops (.npy) are read from `orientation_dir` (default: the
    "orientation" folder next to image_dir, e.g. cropped/SDA -> cropped/orientation).

    "_full" images (the uncropped full-scan renders) are excluded; this
    dataset only yields fixed-size crops.

    modality controls which crops are indexed:
      "iq" / "adp" -- one channel, only that modality
      "both"       -- one channel; iq and adp crops are separate samples
      "stacked"    -- two channels (channel 0 = iq, channel 1 = adp) from the
                      SAME location in one sample, so the model sees both at once
      "mis"        -- 1 channel: misorientation to the nearest neighbours
                      (from the *_mis_<idx>.npy orientation crops)
      "euler"      -- 3 channels: raw Euler angles phi1, Phi, phi2 (divided by 2pi, pi, 2pi)
      "mis_adp", "euler_adp"
                   -- the same + the ADP crop of the same location as the LAST channel
                      (2 and 4 channels)
    """

    def __init__(self, image_dir, mask_dir, transform=None, modality="both",
                 orientation_dir=None):
        """
        modality selects which crops to use, see the class docstring.
        """
        if modality not in MODALITY_CHANNELS:
            raise ValueError(
                f"modality must be one of {list(MODALITY_CHANNELS)}, got {modality!r}"
            )
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.orientation_dir = orientation_dir or os.path.join(
            os.path.dirname(os.path.normpath(image_dir)), "orientation")
        self.transform = transform  # an Albumentations Compose, or None
        self.modality = modality
        self.in_channels = MODALITY_CHANNELS[modality]
        self.samples = self._build_index()

    def _build_index(self):
        if self.modality == "stacked":
            return self._build_stacked_index()
        if self.modality in ORIENTATION_MODALITIES:
            return self._build_orientation_index()

        samples = []
        skipped = []

        for filename in sorted(os.listdir(self.image_dir)):
            if not filename.lower().endswith(VALID_EXT):
                continue
            if "_full." in filename.lower():
                continue  # full-scan renders aren't crops, skip them

            match = MODALITY_INFIX_RE.search(filename)
            if self.modality != "both" and (
                match is None or match.group(1) != self.modality
            ):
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

        if skipped:
            preview = skipped[:5]
            print(f"Warning: {len(skipped)} file(s) in {self.image_dir} had no "
                  f"matching mask and were skipped: {preview}"
                  + (" ..." if len(skipped) > 5 else ""))

        return samples

    def _build_stacked_index(self):
        """One sample per crop location that has BOTH an iq and an adp crop
        (plus a mask). Channel order is always [iq, adp]."""
        samples = []
        skipped = []

        for filename in sorted(os.listdir(self.image_dir)):
            if not filename.lower().endswith(VALID_EXT):
                continue
            if "_full." in filename.lower():
                continue
            match = MODALITY_INFIX_RE.search(filename)
            if match is None or match.group(1) != "adp":
                continue  # index each location once, via its adp crop

            adp_path = os.path.join(self.image_dir, filename)
            iq_filename = MODALITY_INFIX_RE.sub("_iq", filename)
            iq_path = os.path.join(self.image_dir, iq_filename)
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

        if skipped:
            print(f"Warning: {len(skipped)} adp crop(s) had no matching iq crop "
                  f"or mask and were skipped: {skipped[:5]}"
                  + (" ..." if len(skipped) > 5 else ""))

        return samples

    def _build_orientation_index(self):
        """One sample per orientation crop (*_mis_<idx>.npy or *_euler_<idx>.npy) that
        has a mask, and an ADP crop if the modality needs one."""
        source, _, use_adp = ORIENTATION_SPECS[self.modality]
        if not os.path.isdir(self.orientation_dir):
            raise FileNotFoundError(
                f"Orientation crop folder {self.orientation_dir} not found. Run "
                f"make_orientation_features.py and generate_crops.py first, or pass orientation_dir.")
        samples = []
        skipped = []

        for filename in sorted(os.listdir(self.orientation_dir)):
            match = ORIENTATION_INFIX_RE.search(filename)
            if match is None or match.group(1) != source:
                continue
            base = ORIENTATION_INFIX_RE.sub("", filename)[:-len(".npy")]   # <key>_<idx>
            mask_path = os.path.join(self.mask_dir, base + ".png")
            paths = [os.path.join(self.orientation_dir, filename)]
            if use_adp:                       # ADP crop of the same location, from image_dir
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
        if skipped:
            print(f"Warning: {len(skipped)} orientation crop(s) had no matching mask"
                  + (" or ADP crop" if use_adp else "")
                  + f" and were skipped: {skipped[:5]}" + (" ..." if len(skipped) > 5 else ""))

        return samples

    def _load_image(self, sample):
        """Returns (image (H, W, C), scale). PNG crops stay uint8 (as before), so the
        brightness/gamma augmentations behave exactly like in earlier runs; they are
        divided by `scale` = 255 after augmentation. Orientation inputs are already 0-1."""
        if self.modality in ORIENTATION_MODALITIES:
            source, n_channels, use_adp = ORIENTATION_SPECS[self.modality]
            image = np.load(sample["image_paths"][0]).astype(np.float32)[..., :n_channels]
            if source == "euler":
                image = image / EULER_RANGE                  # radians -> 0-1
            if use_adp:                                      # ADP as the last channel, 0-1
                adp = np.array(Image.open(sample["image_paths"][1]).convert("L"), dtype=np.float32) / 255.0
                image = np.concatenate([image, adp[..., None]], axis=-1)
            return image, 1.0
        # each crop is single-channel grayscale; "stacked" puts iq and adp
        # side by side as channels -> (H, W, C)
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

        # (H, W, C) -> (C, H, W); C = number of input channels of the modality
        image = torch.from_numpy(np.ascontiguousarray(image)).float().permute(2, 0, 1) / scale
        mask = torch.from_numpy(mask).float()
        mask = (mask < 127).float().unsqueeze(0)  # 1 = boundary line, 0 = background

        return image, mask