"""restored 把平均半径收到输入点云的去偏估计，不把法向当成坐标。"""

import numpy as np

from pfdenoise.solvers import restored


def test_restored_mean_radius_is_the_debiased_input_radius():
    rng = np.random.default_rng(0)
    clean = rng.normal(size=(80, 3))
    clean /= np.linalg.norm(clean, axis=1, keepdims=True)
    noisy = clean + rng.normal(scale=0.02, size=clean.shape)
    # 法向故意换成与位置无关的方向，避免把法向当成答案。
    orient = rng.normal(size=noisy.shape)
    orient /= np.linalg.norm(orient, axis=1, keepdims=True)
    out = restored(noisy, orient)
    d = np.linalg.norm(noisy - noisy.mean(0), axis=1)
    target = float(d.mean() - d.var() / d.mean())
    got = float(np.linalg.norm(out - out.mean(0), axis=1).mean())
    assert abs(got - target) < 1e-8
    assert np.linalg.norm(out - orient) > 1.0
