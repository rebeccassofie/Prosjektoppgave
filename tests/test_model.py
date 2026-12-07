import torch

from src.model import build_model


def test_forward_model():
    model = build_model(in_channels=2, encoder_weights=None)
    out = model(torch.rand((1, 2, 128, 128)))
    assert out.shape == (1, 1, 128, 128)
