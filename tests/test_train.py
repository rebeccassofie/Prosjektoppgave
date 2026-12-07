import pytest
import torch

import src.train
from conftest import MAPS, N_CROPS
from src.dataset import SegmentationDataset
from src.history_plots import read_history
from src.model import build_model
from src.train import (build_criterion, build_optimizer, build_scheduler, split_dataset,
                       train_model, write_history_csv)


@pytest.fixture
def no_download(monkeypatch):
    """Random encoder weights instead of downloading the ImageNet ones."""
    monkeypatch.setattr(src.train, "build_model", lambda c: build_model(c, encoder_weights=None))


def run_training(crop_dir, run_dir, **kwargs):
    settings = dict(image_dir=str(crop_dir / "SDA"), mask_dir=str(crop_dir / "PGs"),
                    modality="mis_adp", num_epochs=2, batch_size=2, seed=0, verbose=False,
                    run_dir=run_dir)
    settings.update(kwargs)
    return train_model(**settings)


# splitting

def test_split_explicit_indices(crop_dir):
    ds = SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality="iq")
    split = {"train": [0, 1, 2], "val": [3], "test": [4, 5]}
    assert split_dataset(ds, split, None, None, "map", 0.8, 0.1) == ([0, 1, 2], [3], [4, 5])


def test_split_explicit_overlap(crop_dir):
    ds = SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality="iq")
    with pytest.raises(ValueError):
        split_dataset(ds, {"train": [0, 1], "val": [1]}, None, None, "map", 0.8, 0.1)


def test_split_by_map(crop_dir):
    ds = SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality="iq")
    train, val, test = split_dataset(ds, None, ["1_midt_x100"], ["2_kant_x100"], "map", 0.8, 0.1)
    maps = lambda idx: {ds.samples[i]["map_key"] for i in idx}
    assert maps(train) == {"1_midt_x200"}
    assert maps(val) == {"2_kant_x100"}
    assert maps(test) == {"1_midt_x100"}


def test_split_by_location_keeps_magnifications_together(crop_dir):
    """Testing on location 1_midt takes both 1_midt_x100 and 1_midt_x200,
    and with 2_kant as validation nothing is left for training."""
    ds = SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality="iq")
    with pytest.raises(ValueError, match="Empty split"):
        split_dataset(ds, None, ["1_midt"], ["2_kant"], "location", 0.8, 0.1)


def test_split_random_is_always_the_same(crop_dir):
    ds = SegmentationDataset(str(crop_dir / "SDA"), str(crop_dir / "PGs"), modality="iq")
    first = split_dataset(ds, None, None, None, "map", 0.5, 0.25)
    assert first == split_dataset(ds, None, None, None, "map", 0.5, 0.25)
    assert sorted(sum(first, [])) == list(range(len(ds)))


# building blocks

@pytest.mark.parametrize("name, cls", [("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW),
                                       ("sgd", torch.optim.SGD), ("RMSprop", torch.optim.RMSprop)])
def test_build_optimizer(name, cls):
    assert isinstance(build_optimizer(name, [torch.zeros(1, requires_grad=True)], 1e-3), cls)


def test_build_optimizer_unknown():
    with pytest.raises(ValueError):
        build_optimizer("lbfgs", [torch.zeros(1, requires_grad=True)], 1e-3)


def test_build_scheduler():
    opt = build_optimizer("adam", [torch.zeros(1, requires_grad=True)], 1e-3)
    assert build_scheduler(opt, False, None) is None
    assert isinstance(build_scheduler(opt, True, [5, 10]), torch.optim.lr_scheduler.MultiStepLR)
    assert isinstance(build_scheduler(opt, True, None), torch.optim.lr_scheduler.ReduceLROnPlateau)


def test_build_criterion_bce_only():
    """With "bce" the loss is exactly the (weighted) BCE."""
    logits, masks = torch.randn(2, 1, 8, 8), (torch.rand(2, 1, 8, 8) > 0.5).float()
    expected = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))(logits, masks)
    assert build_criterion("bce", 2.0, "cpu")(logits, masks).item() == pytest.approx(expected.item())


def test_history_csv_round_trip(tmp_path):
    history = [(0.9, 0.8, 0.1, 1e-3), (0.7, 0.6, 0.3, 5e-4)]
    write_history_csv(tmp_path / "history.csv", history, (0.7, 0.6, 0.3), (0.5, 0.4), "boundary_f1")
    assert read_history(tmp_path / "history.csv") == history


# training

def test_train_model_with_validation(crop_dir, tmp_path, no_download):
    split = {"train": [0, 1, 2], "val": [3, 4], "test": [5]}
    run_dir, best_val_loss, best_val, _, test_loss, test_score = run_training(
        crop_dir, tmp_path / "run", split_indices=split)

    for name in ("params.csv", "best_unet.pth", "history.csv", "training_history.png",
                 "predictions.png"):
        assert (run_dir / name).exists(), name
    assert len(read_history(run_dir / "history.csv")) == 2
    assert 0 <= best_val <= 1 and 0 <= test_score <= 1
    assert best_val_loss <= 1                           # the loss is capped at 1
    # one predicted mask per crop, in a folder per split
    assert len(list((run_dir / "predicted_label" / "train").iterdir())) == 3
    assert len(list((run_dir / "predicted_label" / "test").iterdir())) == 1


def test_train_model_without_validation(crop_dir, tmp_path, no_download):
    """No validation set: the model after the last epoch is kept and there is no test score."""
    n = len(MAPS) * N_CROPS
    run_dir, *_, test_loss, _ = run_training(
        crop_dir, tmp_path / "run", split_indices={"train": list(range(n)), "val": [], "test": []},
        lr_milestones=[1], save_visualizations=False)
    history = read_history(run_dir / "history.csv")
    assert (run_dir / "best_unet.pth").exists()
    assert history[1][3] == pytest.approx(history[0][3] / 2)    # LR halved after epoch 1
    assert test_loss != test_loss                               # nan


def test_train_model_extra_test_splits(crop_dir, tmp_path, no_download):
    run_dir, *_ = run_training(crop_dir, tmp_path / "run",
                               split_indices={"train": [0, 1, 2, 3], "val": [], "test": [4, 5]},
                               extra_test_splits={"test": [4, 5], "test:a": [4]},
                               save_visualizations=False, num_epochs=1)
    lines = (run_dir / "extra_test_scores.csv").read_text().splitlines()
    assert lines[0] == "name,n_crops,loss,boundary_f1"
    assert [l.split(",")[:2] for l in lines[1:]] == [["test", "2"], ["test:a", "1"]]


def test_train_model_bad_arguments(crop_dir, tmp_path):
    with pytest.raises(ValueError):
        run_training(crop_dir, tmp_path / "a", loss="mse")
    with pytest.raises(ValueError):
        run_training(crop_dir, tmp_path / "b", metric="iou")
