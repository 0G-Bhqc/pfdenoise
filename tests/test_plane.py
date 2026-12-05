"""局部平面一步：只沿法向移动，开发种子上的 Chamfer 低于三个旧工具。"""

import numpy as np

from pfdenoise.metrics import chamfer
from pfdenoise.noise import _NN, Gaussian
from pfdenoise.shapes import make_shape
from pfdenoise.solvers import bilateral, laplacian, plane


def test_plane_moves_only_along_its_normal():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(40, 3))
    N = rng.normal(size=(40, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    out = plane(P, N, k=8, lam=0.2)
    delta = out - P
    # 重建同一次法向，确认位移落在该方向上。
    _, idx = _NN(P).query(P, 8)
    nb = P[idx]
    cen = nb.mean(1)
    cov = np.einsum("nki,nkj->nij", nb - cen[:, None, :], nb - cen[:, None, :]) / 8
    normal = np.linalg.eigh(cov)[1][:, :, 0]
    flip = np.sum(normal * N, axis=1) < 0
    normal[flip] *= -1
    tangent = delta - np.sum(delta * normal, axis=1, keepdims=True) * normal
    assert np.linalg.norm(tangent) < 1e-8


def test_plane_beats_existing_tools_on_dev_seed():
    """种子 0 是调参时看过的开发种子，只锁住回归，不当作新实验。"""
    P, N, _, _ = make_shape("sphere", 400, seed=0)
    rng = np.random.default_rng(1)
    noisy = Gaussian(0.02).apply(P, N, rng)
    est = plane(noisy, N)
    assert chamfer(est, P) < chamfer(noisy, P)
    assert chamfer(est, P) < chamfer(laplacian(noisy, N), P)
    assert chamfer(est, P) < chamfer(bilateral(noisy, N), P)
