"""Shared test data: a small fake crop folder like the one generate_crops.py makes."""
import numpy as np
import pytest
from PIL import Image

MAPS = ["1_midt_x100", "1_midt_x200", "2_kant_x100"]
N_CROPS = 2
SIZE = 64


def save_png(array01, path):
    Image.fromarray((np.clip(array01, 0, 1) * 255).astype(np.uint8)).save(path)


@pytest.fixture
def crop_dir(tmp_path):
    """SDA/, PGs/ and orientation/ with N_CROPS crops of every map in MAPS.
    Each mask has one vertical boundary line (black on white)."""
    rng = np.random.default_rng(0)
    for name in ("SDA", "PGs", "orientation"):
        (tmp_path / name).mkdir()

    for key in MAPS:
        for n in range(1, N_CROPS + 1):
            mask = np.ones((SIZE, SIZE))
            mask[:, SIZE // 2] = 0
            save_png(mask, tmp_path / "PGs" / f"{key}_{n}.png")
            save_png(rng.random((SIZE, SIZE)), tmp_path / "SDA" / f"{key}_iq_{n}.png")
            save_png(rng.random((SIZE, SIZE)), tmp_path / "SDA" / f"{key}_adp_{n}.png")
            np.save(tmp_path / "orientation" / f"{key}_mis_{n}.npy",
                    rng.random((SIZE, SIZE, 1)).astype(np.float32))
            np.save(tmp_path / "orientation" / f"{key}_euler_{n}.npy",
                    (rng.random((SIZE, SIZE, 3)) * [2 * np.pi, np.pi, 2 * np.pi]).astype(np.float32))

    # a full image, which the dataset should skip
    save_png(np.ones((SIZE, SIZE)), tmp_path / "SDA" / f"{MAPS[0]}_iq_full.png")
    return tmp_path
