import numpy as np
import pytest
from skimage.segmentation import find_boundaries

from src.mask_utils import (ORIENTATIONS, align_mask_to_image, build_pairs, crop_non_overlapping,
                            denoise_labels, fill_nan_nearest, mask_to_binary_boundary,
                            normalize_for_display, remove_small_regions, save_float01_as_png)


def grain_map(h=40, w=60):
    """Four rectangular grains, labelled 1-4."""
    labels = np.ones((h, w))
    labels[:, w // 2:] = 2
    labels[h // 2:, :w // 2] = 3
    labels[h // 2:, w // 2:] = 4
    return labels


def image_from(labels):
    """A fake IQ/ADP map: bright inside the grains, dark on the boundaries."""
    return np.where(find_boundaries(labels.astype(int), mode="inner"), 0.2, 1.0)


# flips and alignment

def test_orientations_are_8_different_flips():
    a = np.arange(12).reshape(3, 4)
    results = [f(a) for f in ORIENTATIONS.values()]
    assert len({r.tobytes() + bytes(r.shape) for r in results}) == 8


def test_orientations_keep_channels_together():
    a = np.random.rand(3, 4, 2)
    for f in ORIENTATIONS.values():
        assert np.array_equal(f(a)[..., 1], f(a[..., 1]))


@pytest.mark.parametrize("flip", ["transpose", "anti-transpose", "rotate 180", "flip up-down"])
def test_align_mask_finds_the_flip(flip):
    """The mask is a flipped copy of the image; aligning it should undo that."""
    labels = grain_map(40, 60)
    labels[5:15, 5:12] = 5                                 # break the symmetry
    image = image_from(labels)
    flipped = {"transpose": labels.T, "anti-transpose": np.rot90(labels, 2).T,
               "rotate 180": np.rot90(labels, 2), "flip up-down": np.flipud(labels)}[flip]

    aligned, _, _ = align_mask_to_image(flipped, image, image)
    assert np.array_equal(aligned, labels)


def test_align_mask_wrong_shape():
    with pytest.raises(ValueError):
        align_mask_to_image(grain_map(40, 60), np.ones((50, 50)), np.ones((50, 50)))


# cleaning the grain map

def test_fill_nan_nearest():
    labels = grain_map()
    holey = labels.copy()
    holey[2:5, 2:5] = np.nan                               # inside grain 1
    filled = fill_nan_nearest(holey)
    assert not np.isnan(filled).any()
    assert np.array_equal(filled, labels)


def test_remove_small_regions_merges_islands():
    labels = grain_map()
    labels[5:8, 5:8] = 9                                   # 9 px island in grain 1
    cleaned = remove_small_regions(labels, min_size=50)
    assert 9 not in cleaned
    assert np.array_equal(cleaned, grain_map())


def test_remove_small_regions_keeps_big_grains():
    labels = grain_map()
    assert np.array_equal(remove_small_regions(labels, min_size=50), labels)


def test_denoise_radius_0_does_nothing():
    labels = grain_map()
    assert denoise_labels(labels, radius=0) is labels


def test_binary_boundary():
    boundary = mask_to_binary_boundary(grain_map().astype(int))
    assert set(np.unique(boundary)) == {0.0, 1.0}          # 0 = boundary, 1 = background
    assert boundary[0, 0] == 1.0
    assert (boundary == 0).any()


# cropping and saving

def test_crop_non_overlapping():
    a = np.arange(10 * 7).reshape(10, 7)
    tiles = crop_non_overlapping(a, 3)
    assert len(tiles) == 3 * 2                             # leftover strips are dropped
    assert [n for n, _ in tiles] == [1, 2, 3, 4, 5, 6]
    assert np.array_equal(tiles[1][1], a[0:3, 3:6])        # numbered row by row
    assert np.array_equal(tiles[2][1], a[3:6, 0:3])


def test_crop_works_on_channels():
    tiles = crop_non_overlapping(np.zeros((8, 8, 3)), 4)
    assert all(t.shape == (4, 4, 3) for _, t in tiles)


def test_normalize_for_display():
    out = normalize_for_display(np.array([[2.0, 4.0], [6.0, np.nan]]))
    assert np.nanmin(out) == 0 and np.nanmax(out) == pytest.approx(1, abs=1e-5)


def test_save_float01_as_png(tmp_path):
    from PIL import Image
    save_float01_as_png(np.array([[0.0, 1.0], [2.0, -1.0]]), tmp_path / "a.png")
    assert np.array_equal(np.array(Image.open(tmp_path / "a.png")), [[0, 255], [255, 0]])


# pairing masks with images

def test_build_pairs(tmp_path):
    def touch(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    # mask without a magnification folder: pairs with both magnifications
    touch(tmp_path / "PGs/1/midt/mask.mat")
    for mag in ("x100", "x200"):
        touch(tmp_path / f"SDA/1/midt/{mag}_processed/iq_sdan.npy")
        touch(tmp_path / f"SDA/1/midt/{mag}_processed/adp_1Dsig.npy")
    # mask in a magnification folder: pairs only with that one
    touch(tmp_path / "PGs/2/kant/x100/mask.mat")
    for mag in ("x100", "x200"):
        touch(tmp_path / f"SDA/2/kant/{mag}_processed/iq_sdan.npy")
        touch(tmp_path / f"SDA/2/kant/{mag}_processed/adp_1Dsig.npy")
    # mask with no images
    touch(tmp_path / "PGs/3/ingen/mask.mat")

    pairs = build_pairs(tmp_path / "PGs", tmp_path / "SDA", verbose=False)
    keys = sorted(f"{p['sample']}_{p['location']}_{p['magnification']}" for p in pairs)
    assert keys == ["1_midt_x100", "1_midt_x200", "2_kant_x100"]
