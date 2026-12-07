import numpy as np
import pytest
import torch

from src.evaluate import _boundary_prf_single, boundary_scores, dice_score, evaluate_model
from src.losses import DiceLoss


def line_image(col, size=32, width=1):
    """Bool image with one vertical line at column col."""
    img = np.zeros((size, size), dtype=bool)
    img[:, col:col + width] = True
    return img


def to_logits(mask):
    """Bool mask to (1, 1, H, W) logits that give exactly this mask."""
    return torch.tensor(np.where(mask, 10.0, -10.0), dtype=torch.float32)[None, None]


# boundary F1

def test_boundary_perfect():
    assert _boundary_prf_single(line_image(10), line_image(10), 3) == (1.0, 1.0, 1.0)


def test_boundary_shift_within_tolerance():
    assert _boundary_prf_single(line_image(12), line_image(10), 3)[2] == 1.0


def test_boundary_shift_outside_tolerance():
    assert _boundary_prf_single(line_image(20), line_image(10), 3)[2] == 0.0


def test_boundary_thickness_does_not_matter():
    """A 3 px thick line is thinned to 1 px (which also shortens its ends by a pixel),
    so it still scores 1 with a small tolerance."""
    assert _boundary_prf_single(line_image(9, width=3), line_image(10), 2)[2] == 1.0


def test_boundary_extra_line_lowers_precision_only():
    pred = line_image(5) | line_image(25)
    precision, recall, _ = _boundary_prf_single(pred, line_image(5), 3)
    assert recall == 1.0
    assert precision == pytest.approx(0.5, abs=0.05)


def test_boundary_empty_images():
    empty = np.zeros((32, 32), dtype=bool)
    assert _boundary_prf_single(empty, empty, 3) == (1.0, 1.0, 1.0)
    assert _boundary_prf_single(empty, line_image(10), 3) == (0.0, 0.0, 0.0)


def test_boundary_scores_on_a_batch():
    outputs = torch.cat([to_logits(line_image(10)), to_logits(line_image(20))])
    masks = torch.cat([to_logits(line_image(10)) > 0, to_logits(line_image(10)) > 0]).float()
    _, _, f1 = boundary_scores(outputs, masks, tolerance=3)
    assert f1 == pytest.approx(0.5)                        # one perfect, one wrong


# Dice

def test_dice_score():
    mask = to_logits(line_image(10)) > 0
    assert dice_score(to_logits(line_image(10)), mask.float()) == pytest.approx(1.0)
    assert dice_score(to_logits(line_image(20)), mask.float()) == pytest.approx(0.0, abs=1e-6)


def test_dice_loss():
    mask = (to_logits(line_image(10)) > 0).float()
    loss = DiceLoss()
    assert loss(to_logits(line_image(10)), mask).item() == pytest.approx(0.0, abs=1e-3)
    assert loss(to_logits(line_image(20)), mask).item() == pytest.approx(1.0, abs=1e-3)


# evaluate_model

class FixedModel(torch.nn.Module):
    """Always predicts the same line, whatever the input."""

    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, x):
        return self.logits.expand(x.shape[0], -1, -1, -1)


def test_evaluate_model():
    mask = (to_logits(line_image(10)) > 0).float()
    loader = [(torch.zeros(3, 1, 32, 32), mask.expand(3, -1, -1, -1))]
    model = FixedModel(to_logits(line_image(10)))
    loss, score = evaluate_model(model, loader, DiceLoss(), "cpu")
    assert score == 1.0
    assert loss == pytest.approx(0.0, abs=1e-3)


def test_evaluate_model_unknown_metric():
    with pytest.raises(ValueError):
        evaluate_model(None, [], DiceLoss(), "cpu", metric="iou")
