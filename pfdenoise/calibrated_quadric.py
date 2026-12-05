"""噪声标定二次收缩(calibrated_quadric)。

设计文档:docs/plans/原创算子设计-噪声标定二次收缩算子-2026-11-14.md(§3 机制、
§3.2 σ̂ 估计器、§4 接口契约)。把二次项的收缩强度按全局噪声尺度与局部采样尺度
闭式标定:

    λᵢ = σ̂² · R² / (c² · sᵢ⁴)

实现上写成 (σ̂·R/(c·sᵢ²))²,数值等价、中间量不易溢出。sᵢ 沿用 quadric.py 的
「非零距离中位数」,直接取自 _step 回调传入的 scale,不重复计算;R 是各点到
几何中位数中心的最大距离(2026-11-14 运行方裁决:原 §3.1 的逐轴坐标中位数
不满足 §4 的旋转等变——逐轴中位数不与旋转交换,实测该夹具上 R 相对漂移
4.7e-3——故改为 Weiszfeld 几何中位数,同样抗离群,旋转等变至 1e-16);
σ̂ 全局估计一次。λᵢ 由公式闭式给出:不读残差、不做折、不做逐点比较,
没有逐点模型切换。

σ̂ 估计器(§3.2,两臂,预定规则二选一):
- "eigen"(默认):各点邻域加权 PCA 的最小特征值 λ₃ 取中位数后开平方。
  权重与 _step 的拟合核一致(w = exp(-½(d/sᵢ)²)),加权协方差取
  Σw·(x-μ)(x-μ)ᵀ/Σw(μ 为加权均值),即 quadric.py 现有「除以计数」约定的
  加权对应(人口/MLE 约定,不做无偏修正)。邻域有效性沿用 _step 的退化判据
  (正距离 < 1e-15 的点数不足 6 视为无效)。已知偏差:曲率使 λ₃ 偏大,
  方向单一,只记录不修正。
- "2pass":第一遍用 λ₀=30 的收缩拟合,取全点有符号法向残差(局部标架 z 向,
  即邻域 PCA 法向;_step 的 rec["residual"])的 MAD × 1.4826(高斯一致性
  常数)为 σ̂;第二遍按其重算 λᵢ 并输出。欠收缩残差仍含曲率偏置;两遍确定性。
  若第一遍没有任何可行点(σ̂ 不可得),保留原点,reason 记 "sigma"。

info 契约(§4):既有字段 kept/reason/scale/displacement/rank/cond/ridge 之上
新增 sigma(全局标量,不逐点重复)、R(全局标量)、lambda(逐点,该点标定正则;
未计算的点为 NaN,如 scale 失败、n ≤ k、2pass 的 σ̂ 不可得)、center_converged
(全局标量:R 中心的 Weiszfeld 迭代 1=收敛 0=未收敛,未计算为 NaN)。
严格 JSON 导出用 info_to_json:非有限值一律写 null,null 的原因见逐点 reason
与 null_reasons。
"""
from __future__ import annotations

import math

import numpy as np

from .noise import _NN
from .quadric import FROZEN_ALPHA, FROZEN_K, _empty_info, _step

LAMBDA0 = 30.0          # E-2pass 第一遍的固定正则(设计文档 §3.2)
MAD_TO_SIGMA = 1.4826   # MAD → 高斯标准差的一致性常数(1/Φ⁻¹(0.75) 的常用舍入)
MIN_POSITIVE = 6        # 与 _step 一致:正距离不足 6 视为尺度退化
CENTER_MAX_ITER = 100   # 几何中位数 Weiszfeld 迭代上限(2026-11-14 裁决)
CENTER_TOL = 1e-12      # 相对收敛容差:‖Δc‖ ≤ tol·‖c‖(不收敛取末次迭代值)


def calibrated_quadric(points, *, c, sigma_estimator="eigen", k=FROZEN_K, alpha=FROZEN_ALPHA,
                       strength=1.0, block_size=1024, return_info=False):
    """噪声标定二次收缩。返回去噪副本;return_info=True 时附带标定与诊断信息。

    参数 c 为唯一超参(曲率先验 ≈ c/R),必须为有限正数;sigma_estimator 只能是
    "eigen" 或 "2pass"。不暴露 ridge/q_max:本算子没有门控,正则由公式决定。
    所有参数检查先于空集等短路返回。
    """
    raw = np.asarray(points)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"需要形状 (N, 3),收到 {raw.shape}")
    if raw.dtype == bool:
        raise ValueError("布尔数组不能充当坐标")
    src = raw.astype(np.float64, copy=False)
    if not np.isfinite(src).all():
        raise ValueError("坐标含 NaN 或 Inf")
    if isinstance(c, (bool, np.bool_)):
        raise ValueError("c 必须为有限正数,不接受布尔值")
    c = float(c)
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("c 必须为有限正数")
    if sigma_estimator not in ("eigen", "2pass"):
        raise ValueError("sigma_estimator 只能是 eigen 或 2pass")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 6:
        raise ValueError("k 必须为至少 6 的整数")
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha 必须为有限正数,不接受布尔值")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须为有限正数")
    if isinstance(strength, (bool, np.bool_)):
        raise ValueError("strength 必须在 [0, 1],不接受布尔值")
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength 必须在 [0, 1]")
    if (isinstance(block_size, (bool, np.bool_))
            or not isinstance(block_size, (int, np.integer)) or block_size < 1):
        raise ValueError("block_size 必须为正整数")

    out = src.copy()
    n = len(src)
    info = None
    if return_info:
        info = _empty_info(n, include_stability=False)
        info["sigma"] = float("nan")
        info["R"] = float("nan")
        info["center_converged"] = float("nan")
        info["lambda"] = np.full(n, np.nan)
    if n == 0 or strength == 0.0:
        return (out, info) if return_info else out

    center, converged = _calibration_center(src)
    radius = _radius(src, center)
    if info is not None:
        info["R"] = radius
        info["center_converged"] = 1.0 if converged else 0.0

    if n <= k:
        # 样本不足:整批保留原点。σ̂ 里只有 eigen 臂可独立计算;2pass 需要第一遍
        # 拟合的残差,此处不可得,保持明确缺省 NaN。
        if info is not None:
            info["reason"][:] = "sample"
            if sigma_estimator == "eigen":
                info["sigma"] = _sigma_eigen(_NN(src), src, k, block_size)
        return (out, info) if return_info else out

    index = _NN(src)
    def selector(weighted, target, scale):
        return _calibrated_lambda(sigma_hat, radius, c, scale)

    if sigma_estimator == "eigen":
        sigma_hat = _sigma_eigen(index, src, k, block_size)
        _run_pass(index, src, out, info, k=k, alpha=alpha, strength=strength,
                  block_size=block_size, ridge=selector)
    else:
        # 第一遍:λ₀=30 的收缩拟合只为了取残差,不写输出。
        residual = _run_pass(index, src, out, info, k=k, alpha=alpha, strength=strength,
                             block_size=block_size, ridge=LAMBDA0,
                             collect_residual=True, write_output=False)
        sigma_hat = _sigma_from_residuals(residual)
        if np.isfinite(sigma_hat):
            _run_pass(index, src, out, info, k=k, alpha=alpha, strength=strength,
                      block_size=block_size, ridge=selector)
        elif info is not None:
            # σ̂ 不可得:保留原点,原因显式记录;第一遍留下的位移/正则不是最终
            # 行为,清零并保持 lambda 的明确缺省。
            info["reason"][:] = "sigma"
            info["kept"][:] = False
            info["displacement"][:] = 0.0
            info["ridge"][:] = np.nan

    if info is not None:
        info["sigma"] = sigma_hat
        has_scale = info["scale"] > 0.0
        info["lambda"][has_scale] = _calibrated_lambda(
            sigma_hat, radius, c, info["scale"][has_scale])
    return (out, info) if return_info else out


def _calibration_center(src):
    """几何中位数中心(2026-11-14 运行方裁决,替代原 §3.1 的逐轴中位数)。

    Weiszfeld 确定性迭代:初值取逐轴中位数,固定 CENTER_MAX_ITER 次迭代上限,
    收敛判据 ‖Δc‖ ≤ CENTER_TOL·‖c‖;不收敛时取最后一次迭代值,由调用方在
    info["center_converged"] 记 0。与中心重合的点距离下限钳在 1e-12 防除零,
    保持确定性。只依赖 NumPy。
    """
    center = np.median(src, axis=0)
    for _ in range(CENTER_MAX_ITER):
        offset = src - center
        dist = np.sqrt(np.einsum("ij,ij->i", offset, offset))
        weight = 1.0 / np.maximum(dist, 1e-12)
        updated = (weight[:, None] * src).sum(0) / weight.sum()
        shift = float(np.linalg.norm(updated - center))
        center = updated
        if shift <= CENTER_TOL * max(float(np.linalg.norm(center)), 1e-300):
            return center, True
    return center, False


def _radius(src, center):
    """R = 各点到几何中位数中心的最大距离(2026-11-14 裁决后的 §3.1 定义)。"""
    return float(np.linalg.norm(src - center, axis=1).max())


def _calibrated_lambda(sigma_hat, radius, c, scale):
    """λᵢ = σ̂²·R²/(c²·sᵢ⁴),等价因式化 (σ̂·R/(c·sᵢ²))²;标量与数组均可。"""
    return (sigma_hat * radius / (c * scale * scale)) ** 2


def _sigma_eigen(index, src, k, block_size):
    """E-eigen:各点加权 PCA 最小特征值 λ₃ 的中位数开平方(复用既有索引)。

    逐块向量化:每块一次 query、一批 3×3 eigvalsh。sᵢ 与权重约定见模块 docstring。
    """
    n = len(src)
    lam3 = np.full(n, np.nan)
    count = min(k + 1, n)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        dist, idx = index.query(src[start:stop], count)
        other = idx != np.arange(start, stop)[:, None]
        positive = other & (dist > 1e-15)
        enough = positive.sum(1) >= MIN_POSITIVE
        if not enough.any():
            continue
        dist_ok = dist[enough]
        scale = np.nanmedian(np.where(positive[enough], dist_ok, np.nan), axis=1)
        ratio = np.where(other[enough], dist_ok, 0.0) / scale[:, None]
        weight = np.exp(-0.5 * ratio * ratio) * other[enough]
        neighbours = src[idx[enough]]
        weight_sum = weight.sum(1)
        mean = np.einsum("nk,nki->ni", weight, neighbours) / weight_sum[:, None]
        centered = neighbours - mean[:, None, :]
        cov = np.einsum("nk,nki,nkj->nij", weight, centered, centered)
        cov = cov / weight_sum[:, None, None]
        values = np.linalg.eigvalsh(cov)
        lam3[start:stop][enough] = np.maximum(values[:, 0], 0.0)
    valid = np.isfinite(lam3)
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.median(lam3[valid])))


def _sigma_from_residuals(residual):
    """E-2pass 的 σ̂:全点法向残差的 MAD × 1.4826;无残差时不可得(NaN)。"""
    values = residual[np.isfinite(residual)]
    if values.size == 0:
        return float("nan")
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return MAD_TO_SIGMA * mad


def _run_pass(index, src, out, info, *, k, alpha, strength, block_size, ridge,
              collect_residual=False, write_output=True):
    """一遍逐点二次收缩拟合,复用 _step 与既有索引。

    ridge 是数值或 (weighted, target, scale) 回调。write_output=False 时不修改
    out(如 2pass 的第一遍)。collect_residual=True 时返回逐点有符号法向残差
    (来自 _step 的 rec["residual"],只有可行点非 NaN)。
    """
    n = len(src)
    residual = np.full(n, np.nan) if collect_residual else None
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
            step, rec = _step(src[i], block, "quadric", alpha, ridge)
            if write_output:
                step = step * strength
                rec["displacement"] = float(rec["displacement"] * strength)
                out[i] = src[i] - step
            if info is not None:
                for key, value in rec.items():
                    if key in info:
                        info[key][i] = value
            if residual is not None and rec["reason"] == "":
                residual[i] = rec["residual"]
    return residual


def info_to_json(info):
    """info → 严格 JSON 可导出的 dict:非有限值一律 null,绝不输出 NaN。

    逐点字段的 null 原因见同下标的 reason;全局字段(sigma/R/center_converged)
    的 null 原因写在 null_reasons。返回值可直接交给 json.dumps(..., allow_nan=False)。
    """
    exported = {}
    for key, value in info.items():
        if isinstance(value, np.ndarray):
            exported[key] = _json_column(value)
        else:
            number = float(value)
            exported[key] = number if math.isfinite(number) else None
    reasons = {"per_point": "逐点 null 的原因见 reason 字段的同下标取值"}
    n = len(exported["kept"]) if "kept" in exported else 0
    for key in ("sigma", "R", "center_converged"):
        if key in exported:
            reasons[key] = (None if exported[key] is not None
                            else ("输入为空集" if n == 0 else "未计算(短路或无有效邻域)"))
    exported["null_reasons"] = reasons
    return exported


def _json_column(column):
    kind = column.dtype.kind
    if kind == "b":
        return [bool(value) for value in column]
    if kind == "i":
        return [int(value) for value in column]
    if kind == "f":
        return [float(value) if math.isfinite(value) else None for value in column]
    return [str(value) for value in column]
