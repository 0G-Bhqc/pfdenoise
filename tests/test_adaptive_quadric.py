import numpy as np
import pytest

from pfdenoise.adaptive_quadric import adaptive_quadric, select_ridge
from pfdenoise.quadric import denoise_xyz


def test_single_candidate_equals_fixed_regularization_and_preserves_input():
    points = np.random.default_rng(9).normal(size=(65, 3))
    before = points.copy()
    actual, info = adaptive_quadric(points, candidates=(0.1,), k=16, return_info=True, block_size=11)
    expected = denoise_xyz(points, ridge=0.1, k=16, block_size=64)
    assert np.allclose(actual, expected, atol=1e-12)
    assert np.array_equal(points, before)
    assert np.all(info["ridge"][info["kept"]] == 0.1)


def test_equivariance_and_block_independence():
    rng = np.random.default_rng(12)
    points = rng.normal(size=(60, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = np.array([1., -2., 3.])
    base = adaptive_quadric(points, k=16, block_size=7)
    moved = adaptive_quadric(points @ rotation.T + shift, k=16, block_size=99)
    assert np.allclose(moved, base @ rotation.T + shift, atol=1e-8)
    assert np.allclose(adaptive_quadric(3 * points, k=16), 3 * base, atol=1e-8)


def test_selector_and_invalid_settings():
    x = np.random.default_rng(2).normal(size=(20, 6))
    assert select_ridge(x, np.zeros(20)) in (0.001, 0.1, 10.0)
    for kwargs in ({"candidates": []}, {"candidates": [float('nan')]}, {"penalty": -1}, {"k": 8}):
        with pytest.raises(ValueError):
            adaptive_quadric(np.zeros((20, 3)), **kwargs)


def test_point_order_and_degenerate_input():
    rng = np.random.default_rng(15)
    points = rng.normal(size=(70, 3))
    order = rng.permutation(len(points))
    reference = adaptive_quadric(points, k=16)
    shuffled = adaptive_quadric(points[order], k=16)
    assert np.allclose(shuffled, reference[order], atol=1e-8)
    repeated = np.ones((20, 3))
    output, info = adaptive_quadric(repeated, k=16, return_info=True)
    assert np.array_equal(output, repeated)
    assert set(info["reason"]) <= {"scale", "rank", "sample", "condition"}
