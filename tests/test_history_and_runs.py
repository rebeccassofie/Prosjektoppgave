"""src/history_plots.py and src/experiment_utils.py"""
from datetime import datetime

from src.experiment_utils import create_run_dir
from src.history_plots import make_history_plots, plot_training_history


def fake_history_rows(groups=("lr0.001", "lr0.01"), folds=3, epochs=4):
    return [{"modality": g, "fold": f, "test_group": f"map{f}", "epoch": e,
             "train_loss": 1 / e, "val_loss": 1 / e + 0.1, "val_boundary_f1": 0.1 * e + 0.01 * f}
            for g in groups for f in range(1, folds + 1) for e in range(1, epochs + 1)]


def test_create_run_dir_counts_up(tmp_path):
    first = create_run_dir(tmp_path)
    second = create_run_dir(tmp_path)
    assert first.name == "run1" and second.name == "run2"
    assert first.parent.name == datetime.now().strftime("%m.%d.%y")


def test_plot_training_history(tmp_path):
    history = [(0.9, 0.8, 0.1, 1e-3), (0.7, 0.6, 0.3, 5e-4)]
    plot_training_history(history, tmp_path / "h.png")
    assert (tmp_path / "h.png").stat().st_size > 0


def test_make_history_plots(tmp_path):
    make_history_plots(fake_history_rows(), "boundary_f1", tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["history_lr0.001.png", "history_lr0.001_mean.png", "history_lr0.01.png",
                     "history_lr0.01_mean.png", "history_mean_all.png"]


def test_make_history_plots_one_group(tmp_path):
    make_history_plots(fake_history_rows(groups=("only",)), "boundary_f1", tmp_path)
    assert not (tmp_path / "history_mean_all.png").exists()
