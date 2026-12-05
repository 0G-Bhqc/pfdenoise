"""一次邻域、一次更新的局部平面和二次拟合。

平面 f = a + b·u，二次 f = a + b·u + ½ uᵀHu。
两者共用 k 近邻、空间权重和位移限幅。二次项只加旋转不变的 ||H||²_F 正则。
正则之前的秩和条件数留下来；秩不足或条件数过大时该点留在原地。
传入的法向不参与计算。
"""

from __future__ import annotations

import inspect

import numpy as np

from .noise import _NN

# 形状种子 0、n=2000、高斯噪声上，k=48 的二次模型在平面、球、环面都低于 k=24。
# alpha 取 0.5、1、2 时位移都短于 0.5 sᵢ，三档结果相同，冻结中间值。确认种子不参与。
FROZEN_K = 48
FROZEN_ALPHA = 1.0
RIDGE = 1e-3
COND_LIMIT = 1e8


def denoise_xyz(points, *, model="quadric", k=FROZEN_K, alpha=FROZEN_ALPHA,
                strength=1.0, ridge=RIDGE, q_max=None, return_info=False, block_size=1024,
                diagnostics="research", _ridge_selector=None):
    """去噪有限坐标。basic 跳过稳定性评分，research 保持历史诊断。"""
    src = np.asarray(points, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"需要形状 (N, 3)，收到 {src.shape}")
    if not np.isfinite(src).all():
        raise ValueError("坐标含 NaN 或 Inf")
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength 必须在 [0, 1]")
    if model not in ("plane", "quadric"):
        raise ValueError("model 只能是 plane 或 quadric")
    if diagnostics not in ("basic", "research"):
        raise ValueError("diagnostics 只能是 basic 或 research")
    if _ridge_selector is not None and (model != "quadric" or q_max is not None
                                        or (return_info and diagnostics == "research")):
        raise ValueError("自适应正则只支持二次拟合和基础诊断")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 6:
        raise ValueError("k 必须为至少 6 的整数")
    alpha = float(alpha)
    ridge = float(ridge)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须为有限正数")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge 必须为有限非负数")
    if q_max is not None and np.isnan(float(q_max)):
        raise ValueError("q_max 不能为 NaN")
    if (isinstance(block_size, (bool, np.bool_))
            or not isinstance(block_size, (int, np.integer)) or block_size < 1):
        raise ValueError("block_size 必须为正整数")
    # 正则回调统一为 (weighted, target, scale) 三参约定:scale 是 _step 在该点算出的
    # sᵢ(非零距离中位数)。旧的两参回调在此包一层适配,数值行为不变。
    ridge_arg = ridge
    if _ridge_selector is not None:
        base = _ridge_selector
        if _selector_arity(base) >= 3:
            ridge_arg = base
        else:
            def ridge_arg(weighted, target, scale):
                return base(weighted, target)
    out = src.copy()
    n = len(src)
    info = _empty_info(n, include_stability=diagnostics == "research") if return_info else None
    if n == 0 or strength == 0.0:
        return (out, info) if return_info else out
    k = int(k)
    if k < 6:
        raise ValueError("k 至少为 6，二次模型才有六个系数")
    if n <= k:
        if info is not None:
            info["reason"][:] = "sample"
        return (out, info) if return_info else out

    index = _NN(src)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        _, indices = index.query(src[start:stop], k + 1)
        for offset, neighbours in enumerate(indices):
            i = start + offset
            nbr = [int(j) for j in neighbours if int(j) != i][:k]
            if len(nbr) < k:
                if info is not None:
                    info["reason"][i] = "sample"
                continue
            block = src[np.asarray(nbr)]
            step, rec = _step(src[i], block, model, alpha, ridge_arg)
            if rec["reason"] == "" and (
                    q_max is not None or (return_info and diagnostics == "research")):
                rec["q"] = _stability(src[i], block, model, alpha, ridge, rec["scale"])
            if (q_max is not None and rec["reason"] == ""
                    and (not np.isfinite(rec["q"]) or rec["q"] > float(q_max))):
                step = np.zeros(3)
                rec["kept"] = False
                rec["reason"] = "gate"
                rec["displacement"] = 0.0
            else:
                step = step * strength
                rec["displacement"] = float(rec["displacement"] * strength)
            out[i] = src[i] - step
            if info is not None:
                for key, value in rec.items():
                    if key in info:
                        info[key][i] = value
    if return_info:
        return out, info
    return out


def fixed_plane(P, N, k=FROZEN_K, alpha=FROZEN_ALPHA, strength=1.0, **kw):
    del N
    return denoise_xyz(P, model="plane", k=k, alpha=alpha, strength=strength, **kw)


def fixed_quadric(P, N, k=FROZEN_K, alpha=FROZEN_ALPHA, strength=1.0, **kw):
    del N
    return denoise_xyz(P, model="quadric", k=k, alpha=alpha, strength=strength, **kw)


def _empty_info(n, *, include_stability=True):
    info = {
        "kept": np.ones(n, dtype=bool),
        "reason": np.full(n, "", dtype=object),
        "scale": np.zeros(n),
        "displacement": np.zeros(n),
        "rank": np.zeros(n, dtype=int),
        "cond": np.full(n, np.nan),
        "ridge": np.full(n, np.nan),
    }
    if include_stability:
        info["q"] = np.full(n, np.nan)
    return info


def _selector_arity(selector):
    """正则回调可接收的位置参数个数;无法内省时按旧的两参约定。"""
    try:
        parameters = inspect.signature(selector).parameters.values()
    except (TypeError, ValueError):
        return 2
    positional = 0
    for parameter in parameters:
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return 3
    return positional


def _distance_halves(point, nbr):
    """按到目标点的距离分成两组。距离相同再按偏移坐标排序，不看输入下标。"""
    offset = nbr - point
    dist = np.linalg.norm(offset, axis=1)
    order = np.lexsort((offset[:, 2], offset[:, 1], offset[:, 0], dist))
    return nbr[order[0::2]], nbr[order[1::2]]


def _stability(point, nbr, model, alpha, ridge, scale):
    left, right = _distance_halves(point, nbr)
    if len(left) < 6 or len(right) < 6 or scale <= 0.0:
        return float("inf")
    step_a, rec_a = _step(point, left, model, alpha, ridge)
    step_b, rec_b = _step(point, right, model, alpha, ridge)
    if rec_a["reason"] or rec_b["reason"]:
        return float("inf")
    return float(np.linalg.norm(step_a - step_b) / scale)


def _step(point, nbr, model, alpha, ridge):
    """单点一步拟合。ridge 为数值,或回调 (weighted, target, scale) -> λ,
    scale 是该点的 sᵢ(非零距离中位数),供按点标定的正则使用。"""
    rec = {"kept": True, "reason": "", "scale": 0.0, "displacement": 0.0,
           "rank": 0, "cond": np.nan, "q": np.nan, "ridge": np.nan,
           "residual": np.nan}
    delta = nbr - point
    dist = np.linalg.norm(delta, axis=1)
    positive = dist[dist > 1e-15]
    if positive.size < 6:
        rec["kept"] = False
        rec["reason"] = "scale"
        return np.zeros(3), rec
    scale = float(np.median(positive))
    rec["scale"] = scale
    centroid = nbr.mean(0)
    centered = nbr - centroid
    _, axes = np.linalg.eigh(centered.T @ centered / len(nbr))
    frame = np.column_stack([axes[:, 2], axes[:, 1], axes[:, 0]])
    local_n = centered @ frame / scale
    local_i = (point - centroid) @ frame / scale
    span = np.linalg.svd(local_n[:, :2], compute_uv=False)
    if span.size < 2 or span[-1] <= 1e-8 * span[0]:
        rec["kept"] = False
        rec["reason"] = "rank"
        return np.zeros(3), rec
    u = local_n[:, :2]
    z = local_n[:, 2]
    ui = local_i[:2]
    zi = float(local_i[2])
    design = _design(u, model)
    weight = np.exp(-0.5 * np.sum(((nbr - point) / scale) ** 2, axis=1))
    weighted = design * np.sqrt(weight)[:, None]
    singular = np.linalg.svd(weighted, compute_uv=False)
    cond = float(singular[0] / max(singular[-1], 1e-15))
    rank = int(np.sum(singular > 1e-8 * singular[0]))
    rec["rank"] = rank
    rec["cond"] = cond
    if rank < design.shape[1] or cond > COND_LIMIT:
        rec["kept"] = False
        rec["reason"] = "condition"
        return np.zeros(3), rec
    target = z * np.sqrt(weight)
    selected_ridge = ridge(weighted, target, scale) if callable(ridge) else ridge
    rec["ridge"] = float(selected_ridge)
    coeff = _solve(weighted, target, model, selected_ridge)
    predicted, grad = _eval(coeff, ui, model)
    residual = zi - predicted
    # 诊断量:有符号法向残差(局部标架 z 向,即邻域 PCA 法向),世界尺度,
    # 未做 1/(1+|g|²) 投影、未限幅、未乘 strength。info 不含此字段,只供
    # 标定通道(如 2pass 的 σ̂ 估计)读取。
    rec["residual"] = scale * float(residual)
    denom = 1.0 + float(grad @ grad)
    step = scale * residual * np.array([-grad[0], -grad[1], 1.0]) / denom
    world = frame @ step
    length = float(np.linalg.norm(world))
    limit = alpha * scale
    if length > limit > 0.0:
        world *= limit / length
        length = limit
    rec["displacement"] = length
    return world, rec


def _design(u, model):
    ones = np.ones(len(u))
    plane = np.column_stack([ones, u[:, 0], u[:, 1]])
    if model == "plane":
        return plane
    uu, vv = u[:, 0], u[:, 1]
    quad = np.column_stack([0.5 * uu * uu, uu * vv, 0.5 * vv * vv])
    return np.column_stack([plane, quad])


def _solve(weighted, target, model, ridge):
    if model == "plane" or ridge <= 0.0:
        coeff, *_ = np.linalg.lstsq(weighted, target, rcond=None)
        return coeff
    penalty = np.zeros((3, weighted.shape[1]))
    scale = np.sqrt(float(ridge))
    penalty[0, 3] = scale
    penalty[1, 4] = scale * np.sqrt(2.0)
    penalty[2, 5] = scale
    coeff, *_ = np.linalg.lstsq(
        np.vstack([weighted, penalty]),
        np.concatenate([target, np.zeros(3)]),
        rcond=None,
    )
    return coeff


def _eval(coeff, ui, model):
    predicted = float(coeff[0] + coeff[1] * ui[0] + coeff[2] * ui[1])
    grad = coeff[1:3].copy()
    if model == "quadric":
        h11, h12, h22 = coeff[3], coeff[4], coeff[5]
        uu, vv = float(ui[0]), float(ui[1])
        predicted += 0.5 * h11 * uu * uu + h12 * uu * vv + 0.5 * h22 * vv * vv
        grad = grad + np.array([h11 * uu + h12 * vv, h12 * uu + h22 * vv])
    return predicted, grad
