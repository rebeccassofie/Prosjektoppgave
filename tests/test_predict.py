import csv

import numpy as np
import pytest

import src.train
from conftest import MAPS, SIZE, N_CROPS, save_png
from src.model import build_model
from src.predict import _seen_in_training, crop_index, predict_scan, save_scan_score
from src.train import train_model


def test_crop_index():
    assert crop_index("1_midt_x100_adp_17.png") == 17
    assert crop_index("1_midt_x100_mis_adp_3.png") == 3


def test_save_scan_score_replaces_the_row(tmp_path):
    save_scan_score(tmp_path, {"scan": "b", "boundary_f1": 0.5})
    save_scan_score(tmp_path, {"scan": "a", "boundary_f1": 0.1})
    save_scan_score(tmp_path, {"scan": "b", "boundary_f1": 0.9})
    with open(tmp_path / "scan_scores.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["scan"], r["boundary_f1"]) for r in rows] == [("a", "0.1"), ("b", "0.9")]


@pytest.mark.parametrize("params, seen", [
    ({"test_groups": "1_midt_x100", "split": "explicit indices"}, False),
    ({"test_groups": "1_midt", "split": "by location"}, False),        # the location counts too
    ({"test_groups": "2_kant_x100", "split": "explicit indices"}, True),
    ({"test_groups": "", "split": "explicit indices"}, True),          # trained on all maps
    ({"test_groups": "", "split": "random crops"}, True),
])
def test_seen_in_training(params, seen):
    assert (_seen_in_training(params, "1_midt_x100") is not None) == seen


def test_predict_scan(crop_dir, tmp_path, monkeypatch):
    """Train a tiny model, then predict a whole map from its crops."""
    monkeypatch.setattr(src.train, "build_model", lambda c: build_model(c, encoder_weights=None))
    run_dir, *_ = train_model(image_dir=str(crop_dir / "SDA"), mask_dir=str(crop_dir / "PGs"),
                              modality="mis_adp", num_epochs=1, batch_size=2, verbose=False,
                              save_visualizations=False, run_dir=tmp_path / "run",
                              split_indices={"train": [0, 1, 2, 3], "val": [], "test": [4, 5]},
                              test_groups=[MAPS[0]])

    # the full mask: the crops side by side
    full = np.ones((SIZE, SIZE * N_CROPS))
    full[:, SIZE // 2::SIZE] = 0
    (crop_dir / "PGs_full").mkdir()
    save_png(full, crop_dir / "PGs_full" / f"{MAPS[0]}_full.png")

    row = predict_scan(run_dir, MAPS[0])
    assert row["scan"] == MAPS[0] and row["n_crops"] == N_CROPS
    assert 0 <= row["boundary_f1"] <= 1
    assert row["scan_seen_in_training"] == "no"
    out = run_dir / "scan_predictions"
    for name in (f"{MAPS[0]}_pred_mask.png", f"{MAPS[0]}_prediction.png", "scan_scores.csv"):
        assert (out / name).exists(), name


def test_predict_unknown_scan(crop_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(src.train, "build_model", lambda c: build_model(c, encoder_weights=None))
    run_dir, *_ = train_model(image_dir=str(crop_dir / "SDA"), mask_dir=str(crop_dir / "PGs"),
                              modality="iq", num_epochs=1, verbose=False, save_visualizations=False,
                              run_dir=tmp_path / "run", split_indices={"train": [0, 1], "val": []})
    with pytest.raises(SystemExit):
        predict_scan(run_dir, "9_nowhere_x100")
