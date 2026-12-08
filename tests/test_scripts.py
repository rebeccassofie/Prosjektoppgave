"""The scripts in scripts/, run on a small fake raw dataset."""
import argparse
import csv
import sys

import numpy as np
import pytest
import scipy.io
from PIL import Image
from skimage.segmentation import find_boundaries

import scripts.generate_crops as generate_crops
import scripts.holdout_cv as holdout_cv
import scripts.make_full_mask as make_full_mask
import scripts.make_orientation_features as make_orientation_features
import src.train
from conftest import MAPS, N_CROPS, SIZE, save_png
from src.model import build_model
from src.orientation import EULER_FILE, PHASE_FILE

H, W, CROP = 140, 200, 64          # gives 2 x 3 crops


def grain_map(seed=0, n_grains=15):
    """Random grains (Voronoi cells), labelled 1..n_grains."""
    rng = np.random.default_rng(seed)
    seeds = rng.uniform([0, 0], [H, W], size=(n_grains, 2))
    yy, xx = np.mgrid[:H, :W]
    dist = (yy[..., None] - seeds[:, 0]) ** 2 + (xx[..., None] - seeds[:, 1]) ** 2
    return dist.argmin(axis=-1).astype(float) + 1


@pytest.fixture
def raw_dir(tmp_path):
    """raw/PGs/1/midt/x100/mask.mat (transposed, like the MTEX exports) and
    raw/SDA/1/midt/x100_processed/ with IQ and ADP that are dark on the boundaries."""
    labels = grain_map()
    image = np.where(find_boundaries(labels.astype(int), mode="inner"), 0.2, 1.0)

    mask_dir = tmp_path / "PGs" / "1" / "midt" / "x100"
    sda_dir = tmp_path / "SDA" / "1" / "midt" / "x100_processed"
    mask_dir.mkdir(parents=True)
    sda_dir.mkdir(parents=True)
    scipy.io.savemat(mask_dir / "mask.mat", {"grains": labels.T})
    np.save(sda_dir / "iq_sdan.npy", image)
    np.save(sda_dir / "adp_1Dsig.npy", image * 2)

    # misorientation feature, as made by make_orientation_features.py
    (tmp_path / "mis").mkdir()
    np.save(tmp_path / "mis" / "1_midt.npy", (1 - image)[..., None].astype(np.float32))
    return tmp_path


def crop_args(raw_dir, **kwargs):
    args = dict(mask_root=raw_dir / "PGs", image_root=raw_dir / "SDA", output_dir=raw_dir / "out",
                crop_size=CROP, mode_filter_radius=0, min_region_size=50,
                ori_feature_dir=raw_dir / "mis", ori_map_root=raw_dir / "maps", no_orientation=False)
    args.update(kwargs)
    return argparse.Namespace(**args)


# generate_crops.py

def test_generate_crops(raw_dir):
    (raw_dir / "maps").mkdir()
    pair = {"sample": "1", "location": "midt", "magnification": "x100",
            "mask_path": raw_dir / "PGs/1/midt/x100/mask.mat",
            "iq_path": raw_dir / "SDA/1/midt/x100_processed/iq_sdan.npy",
            "adp_path": raw_dir / "SDA/1/midt/x100_processed/adp_1Dsig.npy"}
    assert generate_crops.process_pair(pair, crop_args(raw_dir)) == 6

    out = raw_dir / "out"
    assert len(list((out / "PGs").glob("1_midt_x100_*.png"))) == 6
    assert len(list((out / "SDA").glob("1_midt_x100_iq_*.png"))) == 6
    assert len(list((out / "SDA").glob("1_midt_x100_adp_*.png"))) == 6
    assert len(list((out / "orientation").glob("1_midt_x100_mis_*.npy"))) == 6
    assert np.load(out / "orientation" / "1_midt_x100_mis_1.npy").shape == (CROP, CROP, 1)

    # the full images cover exactly the cropped area
    full = np.array(Image.open(out / "PGs_full" / "1_midt_x100_full.png"))
    assert full.shape == (2 * CROP, 3 * CROP)

    # crop 2 is the second crop in the first row, and the mask lines up with IQ
    crop = np.array(Image.open(out / "PGs" / "1_midt_x100_2.png"))
    assert np.array_equal(crop, full[:CROP, CROP:2 * CROP])
    iq = np.load(raw_dir / "SDA/1/midt/x100_processed/iq_sdan.npy")[:CROP, CROP:2 * CROP]
    assert iq[crop == 0].mean() < iq[crop == 255].mean()     # IQ is dark on the boundaries


def test_generate_crops_without_orientation(raw_dir):
    pairs = generate_crops.build_pairs(raw_dir / "PGs", raw_dir / "SDA")
    generate_crops.process_pair(pairs[0], crop_args(raw_dir, no_orientation=True))
    assert not (raw_dir / "out" / "orientation").exists()


def test_generate_crops_map_smaller_than_a_crop(raw_dir):
    pairs = generate_crops.build_pairs(raw_dir / "PGs", raw_dir / "SDA")
    assert generate_crops.process_pair(pairs[0], crop_args(raw_dir, crop_size=500)) == 0


# make_full_mask.py

def test_random_colours():
    labels = np.array([[1, 1, 2], [3, 3, 2]])
    colours = make_full_mask.random_colours(labels)
    assert colours.shape == (2, 3, 3)
    assert np.array_equal(colours[0, 0], colours[0, 1])      # same grain, same colour
    assert not np.array_equal(colours[0, 0], colours[0, 2])


def test_make_full_mask(raw_dir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_full_mask", "--map", "1_midt_x100",
                                      "--mask-root", str(raw_dir / "PGs"),
                                      "--image-root", str(raw_dir / "SDA"),
                                      "--mis-dir", str(raw_dir / "mis"),
                                      "--out-dir", str(raw_dir / "full")])
    make_full_mask.main()
    out = raw_dir / "full" / "1_midt_x100"
    for kind in ("gt", "iq", "adp", "mis", "pag"):
        assert np.array(Image.open(out / f"1_midt_x100_{kind}_full.png")).shape[:2] == (H, W)
    assert (out / "1_midt_x100_overview.png").exists()


def test_nice_length():
    assert make_full_mask.nice_length(300) == 50          # about a fifth of the width
    assert make_full_mask.nice_length(1000) == 200
    assert make_full_mask.nice_length(3) == 1


def test_make_full_mask_with_scalebar(raw_dir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_full_mask", "--map", "1_midt_x100",
                                      "--mask-root", str(raw_dir / "PGs"),
                                      "--image-root", str(raw_dir / "SDA"),
                                      "--mis-dir", str(raw_dir / "mis"),
                                      "--out-dir", str(raw_dir / "full"), "--step-size", "0.5"])
    make_full_mask.main()
    out = raw_dir / "full" / "1_midt_x100"
    for kind in ("gt", "iq", "adp", "mis", "pag"):
        # still the size of the map, one image pixel per PNG pixel
        assert np.array(Image.open(out / f"1_midt_x100_{kind}_full.png")).shape[:2] == (H, W)


def test_make_full_mask_cropped(raw_dir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_full_mask", "--map", "1_midt_x100",
                                      "--mask-root", str(raw_dir / "PGs"),
                                      "--image-root", str(raw_dir / "SDA"),
                                      "--mis-dir", str(raw_dir / "mis"),
                                      "--out-dir", str(raw_dir / "full"),
                                      "--step-size", "0.5", "--crop-size", str(CROP)])
    make_full_mask.main()
    out = raw_dir / "full" / "1_midt_x100"
    for kind in ("gt", "iq", "adp", "mis", "pag"):
        # cut to the crop grid: 2 x 3 crops
        assert np.array(Image.open(out / f"1_midt_x100_{kind}_cropped.png")).shape[:2] == (2 * CROP, 3 * CROP)


def test_make_full_mask_unknown_map(raw_dir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_full_mask", "--map", "9_x_x100",
                                      "--mask-root", str(raw_dir / "PGs"),
                                      "--image-root", str(raw_dir / "SDA")])
    with pytest.raises(SystemExit):
        make_full_mask.main()


# make_orientation_features.py

def test_make_orientation_features(tmp_path, monkeypatch):
    scan = tmp_path / "maps" / "1" / "midt"
    scan.mkdir(parents=True)
    euler = np.zeros((10, 12, 3))
    euler[:, 6:, 0] = np.radians(30)
    np.save(scan / EULER_FILE, euler.reshape(-1, 3))
    np.save(scan / PHASE_FILE, np.zeros((10, 12)))

    monkeypatch.setattr(sys, "argv", ["make_orientation_features", "--root", str(tmp_path / "maps"),
                                      "--out-dir", str(tmp_path / "features")])
    make_orientation_features.main()
    feat = np.load(tmp_path / "features" / "mis" / "1_midt.npy")
    assert feat.shape == (10, 12, 1) and feat.dtype == np.float32
    assert feat[:, 5:7].min() == pytest.approx(30 / 62.8, abs=1e-3)


# holdout_cv.py: helpers

def test_combo_name():
    assert holdout_cv.combo_name({"lr": 0.001, "batch_size": 16}) == "lr0.001_batch_size16"
    assert holdout_cv.combo_name({"optimizer": "adam"}) == "optimizeradam"


def test_grid_combinations(monkeypatch):
    monkeypatch.setattr(holdout_cv, "PARAM_GRID", {"lr": [1, 2], "batch_size": [3, 4, 5]})
    combos = holdout_cv.grid_combinations()
    assert len(combos) == 6 and combos[0] == {"lr": 1, "batch_size": 3}


def test_lr_drop_epochs():
    history = [(0, 0, 0, lr) for lr in (1e-3, 1e-3, 5e-4, 5e-4, 2.5e-4)]
    assert holdout_cv.lr_drop_epochs(history) == [3, 5]


def test_final_milestones():
    # first drop in all 3 folds (median epoch 20), second only in 1 fold: not used
    drops = [[10, 30], [20], [25]]
    assert holdout_cv.final_milestones(drops, final_epochs=80) == [19]
    assert holdout_cv.final_milestones(drops, final_epochs=10) == []     # after the last epoch
    assert holdout_cv.final_milestones([[], []], final_epochs=80) == []


def test_epoch_mean_std():
    params = {"lr": 0.001}
    rows = [{"mod": "iq", "modality": "lr0.001", "fold": f, "epoch": e,
             "train_loss": 0.5 + f / 10, "val_loss": 0.6, "val_boundary_f1": 0.1 * f}
            for f in (1, 2, 3) for e in (1, 2)]
    rows.append({**rows[0], "mod": "adp", "train_loss": 99})          # other modality: ignored
    out = holdout_cv.epoch_mean_std(rows, "iq", params, "boundary_f1")
    assert [r["epoch"] for r in out] == [1, 2]
    assert out[0]["n_folds"] == 3
    assert out[0]["mean_train_loss"] == pytest.approx(0.7)
    assert out[0]["std_train_loss"] == pytest.approx(0.1)
    assert out[0]["std_val_loss"] == 0


def test_write_csv(tmp_path):
    holdout_cv.write_csv(tmp_path / "a.csv", [{"x": 1}, {"x": 2, "y": 3}])
    with open(tmp_path / "a.csv") as f:
        assert list(csv.DictReader(f)) == [{"x": "1", "y": ""}, {"x": "2", "y": "3"}]
    holdout_cv.write_csv(tmp_path / "empty.csv", [])
    assert not (tmp_path / "empty.csv").exists()


# holdout_cv.py: the whole pipeline

def test_holdout_cv(crop_dir, tmp_path, monkeypatch):
    """Two CV folds of 1 epoch, the final model, the test and the model on all maps."""
    monkeypatch.setattr(src.train, "build_model", lambda c: build_model(c, encoder_weights=None))
    monkeypatch.setattr(holdout_cv, "PARAM_GRID", {"lr": [1e-3]})
    test_map = MAPS[2]
    full = np.ones((SIZE, SIZE * N_CROPS))
    full[:, SIZE // 2::SIZE] = 0
    (crop_dir / "PGs_full").mkdir()
    save_png(full, crop_dir / "PGs_full" / f"{test_map}_full.png")

    monkeypatch.setattr(sys, "argv", [
        "holdout_cv", "--modalities", "mis_adp", "--test-maps", test_map, "--cv-epochs", "1",
        "--batch-size", "2", "--image-dir", str(crop_dir / "SDA"), "--mask-dir", str(crop_dir / "PGs"),
        "--experiments-dir", str(tmp_path / "cv")])
    holdout_cv.main()

    root = next((tmp_path / "cv").glob("*/run1"))
    for name in ("cv_results.csv", "cv_summary.csv", "epoch_mean_std.csv", "best_params.csv",
                 "final.csv", "final_per_map.csv", "test_maps.csv"):
        assert (root / name).exists(), name
    with open(root / "cv_results.csv") as f:
        assert sorted(r["val_map"] for r in csv.DictReader(f)) == sorted(MAPS[:2])
    with open(root / "final.csv") as f:
        final = next(csv.DictReader(f))
    assert 0 <= float(final["test_boundary_f1"]) <= 1
    assert final["test_whole_scan_mean_boundary_f1"] != ""
    assert (root / "runs" / "mis_adp" / "final_all" / "best_unet.pth").exists()


def test_holdout_cv_unknown_test_map(crop_dir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["holdout_cv", "--test-maps", "9_x_x100",
                                      "--image-dir", str(crop_dir / "SDA"),
                                      "--mask-dir", str(crop_dir / "PGs")])
    with pytest.raises(SystemExit):
        holdout_cv.main()
