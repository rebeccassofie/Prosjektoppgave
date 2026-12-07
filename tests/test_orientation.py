import numpy as np
import pytest

from src.mask_utils import ORIENTATIONS
from src.orientation import (find_alignment, find_scans, load_orientation_inputs, load_scan,
                             orientation_features, scan_names, EULER_FILE, PHASE_FILE)

PAIR = {"sample": "1", "location": "midt", "magnification": "x100"}


def two_grains(h=20, w=30):
    """Euler angles (H, W, 3) of two grains, 30 degrees apart in phi1."""
    euler = np.zeros((h, w, 3))
    euler[:, w // 2:, 0] = np.radians(30)
    return euler


def write_scan(folder, euler):
    """Saves a scan like the exported ones: one row of Euler angles per pixel."""
    folder.mkdir(parents=True)
    np.save(folder / EULER_FILE, euler.reshape(-1, 3))
    np.save(folder / PHASE_FILE, np.zeros(euler.shape[:2]))


def test_scan_names():
    assert scan_names(PAIR) == ["1_midt_x100", "1_midt"]


# misorientation feature

def test_misorientation_is_high_only_at_the_boundary():
    h, w = 20, 30
    mis = orientation_features(two_grains(h, w), np.zeros((h, w)))[..., 0]
    assert mis.shape == (h, w)
    assert mis[:, w // 2 - 1:w // 2 + 1] == pytest.approx(30 / 62.8, abs=1e-3)
    assert mis[:, :w // 2 - 1].max() == pytest.approx(0, abs=1e-6)


def test_misorientation_uses_cubic_symmetry():
    """90 degrees about a cube axis gives the same crystal, so there is no boundary."""
    euler = np.zeros((10, 10, 3))
    euler[:, 5:, 0] = np.radians(90)
    assert orientation_features(euler, np.zeros((10, 10))).max() == pytest.approx(0, abs=1e-4)


def test_not_indexed_pixels_are_ignored():
    phases = np.zeros((20, 30))
    phases[:, 14:16] = -1                   # not indexed on both sides of the boundary
    assert orientation_features(two_grains(), phases).max() == pytest.approx(0, abs=1e-6)


# loading and aligning

def test_load_scan(tmp_path):
    euler = two_grains()
    write_scan(tmp_path / "1" / "midt", euler)
    loaded, _, _, _ = load_scan(tmp_path / "1" / "midt")
    assert np.allclose(loaded, euler)
    assert find_scans(tmp_path) == [tmp_path / "1" / "midt"]


@pytest.mark.parametrize("flip", ["as-is", "transpose", "rotate 90", "flip left-right"])
def test_find_alignment(flip):
    mis = np.random.default_rng(0).random((20, 30))
    iq = 1 - ORIENTATIONS[flip](mis)        # IQ is dark where the misorientation is high
    assert find_alignment(mis, iq) == flip


def test_find_alignment_no_shape_fits():
    assert find_alignment(np.zeros((20, 30)), np.zeros((25, 25))) is None


def test_load_orientation_inputs(tmp_path):
    """Both maps are found (under the name without magnification) and turned to fit IQ."""
    euler = two_grains(20, 30)
    write_scan(tmp_path / "maps" / "1" / "midt", euler)
    mis = orientation_features(euler, np.zeros((20, 30)))
    (tmp_path / "mis").mkdir()
    np.save(tmp_path / "mis" / "1_midt.npy", mis)

    iq = 1 - mis[..., 0].T                  # this IQ map is the transpose
    arrays = load_orientation_inputs(PAIR, iq, tmp_path / "mis", tmp_path / "maps")
    assert arrays["mis"].shape == (30, 20, 1)
    assert arrays["euler"].shape == (30, 20, 3)
    assert np.allclose(arrays["mis"][..., 0], mis[..., 0].T)


def test_load_orientation_inputs_nothing_found(tmp_path):
    (tmp_path / "maps").mkdir()
    assert load_orientation_inputs(PAIR, np.zeros((5, 5)), tmp_path, tmp_path / "maps") == {}
