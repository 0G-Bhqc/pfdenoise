"""Experimental curvature regularization selected by held-out prediction.

The folds share a noisy neighborhood. The score is a model-selection heuristic,
not an independent confidence interval or an estimate of true surface error.
"""
from __future__ import annotations

import numpy as np

from .quadric import _solve, denoise_xyz

DEFAULT_RIDGES = (0.001, 0.1, 10.0)
DEFAULT_PENALTY = 0.1


def select_ridge(weighted, target, candidates=DEFAULT_RIDGES, penalty=DEFAULT_PENALTY):
    """Choose a fixed grid value using alternating distance-ordered folds.

    Both prediction error and effective model complexity are weighted. The
    complexity term uses the training residual scale and penalized hat trace.
    """
    scores = []
    for ridge in candidates:
        errors = []
        for held in (0, 1):
            test = np.arange(len(target)) % 2 == held
            x_train, y_train = weighted[~test], target[~test]
            x_test, y_test = weighted[test], target[test]
            coeff = _solve(x_train, y_train, "quadric", ridge)
            prediction_error = float(np.mean((x_test @ coeff - y_test) ** 2))
            train_residual = float(np.mean((x_train @ coeff - y_train) ** 2))
            gram = x_train.T @ x_train
            regularizer = np.diag([0.0, 0.0, 0.0, ridge, 2 * ridge, ridge])
            effective_df = float(np.trace(np.linalg.pinv(gram + regularizer) @ gram))
            errors.append(
                prediction_error + penalty * train_residual * effective_df / len(y_train))
        scores.append(float(np.mean(errors)))
    return float(candidates[int(np.argmin(scores))])


def adaptive_quadric(points, *, candidates=DEFAULT_RIDGES, penalty=DEFAULT_PENALTY,
                     k=48, alpha=1.0, strength=1.0, block_size=1024, return_info=False):
    """Return experimental adaptive output, optionally with selected ridge per point."""
    values = tuple(float(value) for value in candidates)
    penalty = float(penalty)
    if not values or any(not np.isfinite(value) or value < 0 for value in values):
        raise ValueError("candidates 必须是有限非负正则值")
    if len(set(values)) != len(values):
        raise ValueError("candidates 不能重复")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty 必须为有限非负数")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 12:
        raise ValueError("双折二次拟合需要至少 12 个邻点")
    def selector(weighted, target):
        return select_ridge(weighted, target, values, penalty)
    return denoise_xyz(points, k=k, alpha=alpha, strength=strength, block_size=block_size,
                       return_info=return_info, diagnostics="basic", _ridge_selector=selector)
