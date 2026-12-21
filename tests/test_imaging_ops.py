import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "imaging_lab"))
from ops import OPERATIONS  # noqa: E402

IMG = np.random.default_rng(1).integers(0, 256, (61, 83, 3), dtype=np.uint8)


def test_every_operation_keeps_shape_and_type_at_all_slider_positions():
    for name, (func, rng, text) in OPERATIONS.items():
        before = IMG.copy()
        for v in (rng or (0,)):
            out = func(IMG, v)
            assert out.shape == IMG.shape and out.dtype == np.uint8, name
        assert np.array_equal(IMG, before), f"{name} changed its input"
        assert text


def test_median_removes_salt_and_pepper():
    flat = np.full((50, 50, 3), 128, np.uint8)
    noisy = OPERATIONS["Salt and pepper noise"][0](flat, 8)
    fixed = OPERATIONS["Median blur"][0](noisy, 5)
    assert np.abs(fixed.astype(int) - 128).mean() < np.abs(noisy.astype(int) - 128).mean() / 10
