import numpy as np
import pytest
import torch

from conftest import MAPS, N_CROPS, SIZE
from src.dataset import (SegmentationDataset, build_train_transform, group_of, location_key,
                         map_key_from_mask_name, MODALITY_CHANNELS)


def make_ds(crop_dir, modality, **kwargs):
    return SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality=modality, **kwargs)


# names and groups

def test_map_key_from_mask_name():
    assert map_key_from_mask_name("1_midt_x100_17.png") == "1_midt_x100"


def test_location_key():
    assert location_key("1_midt_x100") == "1_midt"
    assert location_key("1_midt") == "1_midt"           # no magnification: unchanged


def test_group_of():
    assert group_of("1_midt_x100", "map") == "1_midt_x100"
    assert group_of("1_midt_x100", "location") == "1_midt"
    with pytest.raises(ValueError):
        group_of("1_midt_x100", "sample")


# dataset

@pytest.mark.parametrize("modality, n_samples", [
    ("iq", len(MAPS) * N_CROPS),
    ("adp", len(MAPS) * N_CROPS),
    ("both", 2 * len(MAPS) * N_CROPS),                  # IQ and ADP as separate samples
    ("stacked", len(MAPS) * N_CROPS),
    ("mis", len(MAPS) * N_CROPS),
    ("euler", len(MAPS) * N_CROPS),
    ("mis_adp", len(MAPS) * N_CROPS),
    ("euler_adp", len(MAPS) * N_CROPS),
])
def test_dataset_size_and_shapes(crop_dir, modality, n_samples):
    ds = make_ds(crop_dir, modality)
    assert len(ds) == n_samples
    assert ds.in_channels == MODALITY_CHANNELS[modality]

    image, mask = ds[0]
    assert image.shape == (MODALITY_CHANNELS[modality], SIZE, SIZE)
    assert mask.shape == (1, SIZE, SIZE)
    assert image.dtype == torch.float32


@pytest.mark.parametrize("modality", ["iq", "stacked", "euler", "mis_adp"])
def test_inputs_are_scaled_to_0_1(crop_dir, modality):
    image, _ = make_ds(crop_dir, modality)[0]
    assert image.min() >= 0 and image.max() <= 1


def test_mask_is_1_on_boundary(crop_dir):
    _, mask = make_ds(crop_dir, "iq")[0]
    assert set(mask.unique().tolist()) == {0.0, 1.0}
    assert mask[0, :, SIZE // 2].eq(1).all()             # the black line in the PNG
    assert mask.sum() == SIZE


def test_full_images_are_skipped(crop_dir):
    assert not any("_full" in s["name"] for s in make_ds(crop_dir, "iq").samples)


def test_map_keys(crop_dir):
    assert sorted({s["map_key"] for s in make_ds(crop_dir, "mis").samples}) == sorted(MAPS)


def test_crop_without_mask_is_skipped(crop_dir):
    (crop_dir / "PGs" / f"{MAPS[0]}_1.png").unlink()
    assert len(make_ds(crop_dir, "iq")) == len(MAPS) * N_CROPS - 1


def test_stacked_channels_are_iq_then_adp(crop_dir):
    ds = make_ds(crop_dir, "stacked")
    iq_path, adp_path = ds.samples[0]["image_paths"]
    assert "_iq_" in iq_path and "_adp_" in adp_path


def test_unknown_modality(crop_dir):
    with pytest.raises(ValueError):
        make_ds(crop_dir, "rgb")


def test_missing_orientation_folder(crop_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        make_ds(crop_dir, "mis", orientation_dir=str(tmp_path / "nope"))


# augmentation

def test_geometric_augmentation_keeps_values(crop_dir):
    """Flips/rotations only move pixels, so the sorted values stay the same."""
    ds = make_ds(crop_dir, "mis", transform=build_train_transform(geometric_only=True))
    plain = make_ds(crop_dir, "mis")
    image, mask = ds[0]
    image_plain, mask_plain = plain[0]
    assert torch.equal(image.flatten().sort().values, image_plain.flatten().sort().values)
    assert mask.sum() == mask_plain.sum()


def test_full_augmentation_runs(crop_dir):
    ds = make_ds(crop_dir, "stacked", transform=build_train_transform())
    image, mask = ds[0]
    assert image.shape == (2, SIZE, SIZE)
    assert np.isfinite(image.numpy()).all()
