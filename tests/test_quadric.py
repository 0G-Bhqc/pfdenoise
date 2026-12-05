"""无噪平面和抛物面，以及刚体、尺度、点序。"""

import numpy as np
import pytest

from pfdenoise.quadric import denoise_xyz


def _grid(n=12, span=0.4):
    axis = np.linspace(-span, span, n)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def test_strength_zero_returns_a_copy():
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0],
                    [0.0, 0.0, 0.1], [0.1, 0.1, 0.0], [0.1, 0.0, 0.1],
                    [0.0, 0.1, 0.1]])
    original = pts.copy()
    out = denoise_xyz(pts, strength=0.0)
    assert out is not pts
    assert np.array_equal(out, original)
    assert np.array_equal(pts, original)


def test_flat_grid_barely_moves():
    uv = _grid()
    pts = np.column_stack([uv, np.zeros(len(uv))])
    out, info = denoise_xyz(pts, model="quadric", return_info=True)
    assert np.nanmax(np.abs(out - pts)) < 1e-8
    assert info["kept"].all()


def _graph_gap(points):
    grad = np.column_stack([-points[:, 0], -points[:, 1], np.ones(len(points))])
    height = points[:, 2] - 0.5 * np.sum(points[:, :2] ** 2, axis=1)
    return np.abs(height) / np.linalg.norm(grad, axis=1)


def test_clean_paraboloid_stays_and_an_offset_point_returns():
    uv = _grid(n=11, span=0.35)
    clean = np.column_stack([uv, 0.5 * np.sum(uv ** 2, axis=1)])
    stayed = denoise_xyz(clean, model="quadric", k=24, alpha=2.0)
    # 切平面上的二次图不是抛物面的精确重写，无噪残差停在局部尺度的千分之几。
    assert _graph_gap(stayed).max() < 5e-4
    center = int(np.argmin(np.sum(uv ** 2, axis=1)))
    grad = np.array([-clean[center, 0], -clean[center, 1], 1.0])
    normal = grad / np.linalg.norm(grad)
    moved = clean.copy()
    moved[center] = clean[center] + 0.02 * normal
    out = denoise_xyz(moved, model="quadric", k=24, alpha=2.0)
    assert _graph_gap(out[center:center + 1])[0] < 0.5 * _graph_gap(moved[center:center + 1])[0]


def test_rigid_motion_and_scale_and_order():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(80, 3))
    base = denoise_xyz(pts, model="quadric", k=12, alpha=1.0)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    shift = np.array([2.0, -1.0, 0.5])
    moved = pts @ rotation.T + shift
    out = denoise_xyz(moved, model="quadric", k=12, alpha=1.0)
    assert np.allclose(out, base @ rotation.T + shift, atol=1e-8)
    scaled = denoise_xyz(pts * 3.0, model="quadric", k=12, alpha=1.0)
    assert np.allclose(scaled, base * 3.0, atol=1e-8)
    order = rng.permutation(len(pts))
    shuffled = denoise_xyz(pts[order], model="quadric", k=12, alpha=1.0)
    assert np.allclose(shuffled, base[order], atol=1e-8)


def test_repeated_points_stay_put():
    pts = np.ones((10, 3))
    out, info = denoise_xyz(pts, return_info=True)
    assert np.array_equal(out, pts)
    assert set(info["reason"]) <= {"scale", "rank", "sample"}


def test_stability_score_follows_order_and_rigid_motion():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(90, 3))
    _, base = denoise_xyz(pts, k=16, return_info=True)
    order = rng.permutation(len(pts))
    _, shuffled = denoise_xyz(pts[order], k=16, return_info=True)
    assert np.allclose(shuffled["q"], base["q"][order], atol=1e-8)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    moved = pts @ rotation.T + np.array([1.0, -2.0, 0.3])
    _, turned = denoise_xyz(moved, k=16, return_info=True)
    assert np.allclose(turned["q"], base["q"], atol=1e-8)


def test_equal_distance_tie_does_not_follow_storage_order():
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(40, 3))
    pts[1] = pts[0] + np.array([0.2, 0.0, 0.0])
    pts[2] = pts[0] + np.array([-0.2, 0.0, 0.0])
    _, first = denoise_xyz(pts, k=12, return_info=True)
    swapped = pts.copy()
    swapped[[1, 2]] = pts[[2, 1]]
    _, second = denoise_xyz(swapped, k=12, return_info=True)
    assert second["q"][0] == pytest.approx(first["q"][0])


def test_gate_keeps_the_full_step_or_the_input():
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(80, 3))
    full, info = denoise_xyz(pts, k=16, return_info=True)
    kept = denoise_xyz(pts, k=16, q_max=np.inf)
    assert np.allclose(kept, full)
    blocked = denoise_xyz(pts, k=16, q_max=-1.0)
    assert np.array_equal(blocked, pts)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="NaN"):
        denoise_xyz([[0.0, 0.0, np.nan]])
    with pytest.raises(ValueError, match="strength"):
        denoise_xyz(np.zeros((8, 3)), strength=1.2)
    assert denoise_xyz(np.zeros((0, 3))).shape == (0, 3)


def test_invalid_configuration_rejected_even_for_empty_input():
    for options in ({"k": 3}, {"alpha": 0}, {"alpha": float("nan")}, {"ridge": -1}):
        with pytest.raises(ValueError):
            denoise_xyz(np.zeros((0, 3)), **options)


def test_block_size_preserves_output_and_diagnostics():
    rng = np.random.default_rng(42)
    pts = rng.normal(size=(80, 3))
    reference, info = denoise_xyz(pts, k=12, block_size=100, return_info=True)
    actual, other = denoise_xyz(pts, k=12, block_size=7, return_info=True)
    assert np.allclose(reference, actual)
    assert np.allclose(info["q"], other["q"], equal_nan=True)
    assert np.array_equal(info["reason"], other["reason"])
    with pytest.raises(ValueError, match="block_size"):
        denoise_xyz(pts, block_size=0)


def test_basic_diagnostics_do_not_compute_stability(monkeypatch):
    from pfdenoise import quadric
    points = np.random.default_rng(51).normal(size=(64, 3))
    research, full = quadric.denoise_xyz(points, k=12, return_info=True)
    def unexpected(*args):
        raise AssertionError("basic diagnostics computed stability")
    monkeypatch.setattr(quadric, "_stability", unexpected)
    basic, info = quadric.denoise_xyz(points, k=12, return_info=True, diagnostics="basic")
    assert np.allclose(basic, research)
    assert "q" not in info and "q" in full
    assert np.array_equal(info["reason"], full["reason"])
    with pytest.raises(ValueError, match="q_max"):
        quadric.denoise_xyz(points, q_max=float("nan"))
