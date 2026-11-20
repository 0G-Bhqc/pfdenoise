"""calibrated_quadric 契约测试(规格来源:设计文档 §4,不读实现)。

规格:docs/plans/原创算子设计-噪声标定二次收缩算子-2026-11-14.md
  - §4(接口与契约):签名、输入校验、info 字段、等变性回归、严格 JSON 导出;
  - §2:λᵢ = σ̂²·R²/(c²·sᵢ⁴);
  - §3.1:sᵢ 为既有逻辑(非零距离中位数);R 的中心按 2026-11-14 运行方裁决
    由逐轴坐标中位数改为几何中位数(逐轴中位数不满足 §4 旋转等变,实测漂移
    4.7e-3 ≫ rtol 1e-9),R 为点集到几何中位数中心的最大距离。

签名按 §4(第 77-80 行):

    out = calibrated_quadric(points, *, c=..., sigma_estimator="eigen",
                             k=48, alpha=1.0, strength=1.0, block_size=1024)
    out, info = calibrated_quadric(points, ..., return_info=True)

本文件只锁 §4 声明的行为。实现正在并行编写;若实现与文档签名/契约不一致,
以测试失败的形式暴露并写入偏差报告,不改测试迁就实现。
"""

import json
import math

import numpy as np
import pytest

from pfdenoise.calibrated_quadric import calibrated_quadric

# c 取 §5.1 候选格之一;契约只要求 c 为有限正数,固定取值让 λᵢ 手算可复核。
C = 2.0
# 小夹具的邻域数;§4 默认 k=48 的行为由「文档默认签名」测试单独锁定。
K = 24

REQUIRED_FIELDS = ("kept", "reason", "scale", "displacement",
                   "rank", "cond", "sigma", "R", "lambda")


# ---------------------------------------------------------------- 夹具与工具

def _noisy_plane(n_side=14, span=0.6, sigma=0.02, seed=0):
    """已知 σ 的高斯噪声平面网格:n=n_side²,用于等变与 σ̂ 偏差检查。"""
    rng = np.random.default_rng(seed)
    axis = np.linspace(-span, span, n_side)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    return pts + rng.normal(scale=sigma, size=pts.shape)


def _run(points, **kw):
    """按 §4 关键字签名调用,c/k 取固定合法值,kw 可覆盖。"""
    setup = {"c": C, "k": K}
    setup.update(kw)
    return calibrated_quadric(points, **setup)


def _reasons(info):
    return [str(r) for r in np.asarray(info["reason"]).tolist()]


def _hand_center(points):
    """§3.1(2026-11-14 裁决)几何中位数中心:测试内独立按 Weiszfeld 重算参考值,
    与实现互为对照。初值逐轴中位数,100 次迭代上限,‖Δc‖ ≤ 1e-12·‖c‖ 收敛。"""
    center = np.median(points, axis=0)
    for _ in range(100):
        offset = points - center
        dist = np.sqrt(np.sum(offset * offset, axis=1))
        weight = 1.0 / np.maximum(dist, 1e-12)
        updated = (weight[:, None] * points).sum(0) / weight.sum()
        shift = float(np.linalg.norm(updated - center))
        center = updated
        if shift <= 1e-12 * max(float(np.linalg.norm(center)), 1e-300):
            break
    return center


def _hand_R(points):
    """§3.1(2026-11-14 裁决):R = 点集到几何中位数中心的最大距离(手算复核用)。"""
    center = _hand_center(points)
    return float(np.max(np.linalg.norm(points - center, axis=1)))


def _hand_scales(points, k):
    """§3.1 既有逻辑:sᵢ = 到 k 个最近邻(不含自身)非零距离的中位数。

    _NN.query 返回含自身(距离 0)的精确 k 近邻、距离升序;此处用 NumPy 暴力
    精确 kNN(逐对距离 + 稳定排序)独立复现同一多重集(夹具无距离 tie,
    邻域集合由距离唯一确定)。不用 scipy(非项目依赖,顶层导入会中断
    声明开发环境下的整个收集),也不复用实现的 _NN。
    """
    diff = points[:, None, :] - points[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    nearest = np.take_along_axis(dists, np.argsort(dists, axis=1, kind="stable"), axis=1)
    out = np.empty(len(points))
    for i in range(len(points)):
        positive = nearest[i][nearest[i] > 1e-15]
        out[i] = float(np.median(positive[:k]))
    return out


def _json_safe(info):
    """§4「严格 JSON 导出 null 加原因,不输出 NaN」:非有限值/None 转 null 并登记位置。"""
    payload, nulls = {}, []
    for key, value in info.items():
        arr = np.asarray(value)
        entries = arr.tolist() if arr.ndim else [arr.item()]
        cleaned = []
        for idx, item in enumerate(entries):
            if item is None or (isinstance(item, float) and not math.isfinite(item)):
                cleaned.append(None)
                nulls.append((key, None if arr.ndim == 0 else idx))
            else:
                cleaned.append(item)
        payload[key] = cleaned[0] if arr.ndim == 0 else cleaned
    return payload, nulls


def _assert_nulls_have_reason(info, nulls):
    """null 必须有原因:逐点 null 对应点的 reason 非空;标量 null 要求全体点有原因。"""
    reasons = _reasons(info)
    for key, idx in nulls:
        if idx is None:
            assert all(r != "" for r in reasons), \
                f"标量字段 {key} 导出为 null,但存在未记录原因的点"
        else:
            assert reasons[idx] != "", \
                f"info[{key}][{idx}] 导出为 null,但该点 reason 为空"


# ------------------------------------------------------------ §4 等变性回归

def test_translation_equivariance_and_invariant_calibration():
    """平移等变;σ̂、R、sᵢ、λᵢ 平移不变(§4:按同一变换律重算)。"""
    pts = _noisy_plane()
    base, bi = _run(pts, return_info=True)
    shift = np.array([1.5, -2.0, 0.75])
    moved, mi = _run(pts + shift, return_info=True)
    assert np.allclose(moved, base + shift, atol=1e-8)
    for key in ("sigma", "R"):
        assert np.allclose(np.asarray(mi[key], dtype=float),
                           np.asarray(bi[key], dtype=float), rtol=1e-12, atol=0), key
    assert np.allclose(mi["scale"], bi["scale"], rtol=1e-12, atol=0)
    assert np.allclose(mi["lambda"], bi["lambda"], rtol=1e-9, atol=0, equal_nan=True)
    assert _reasons(mi) == _reasons(bi)


def test_rotation_equivariance_and_invariant_calibration():
    """旋转等变( QR 取 det=+1);σ̂、R、sᵢ、λᵢ 旋转不变。"""
    rng = np.random.default_rng(7)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    pts = _noisy_plane()
    base, bi = _run(pts, return_info=True)
    turned, ti = _run(pts @ rotation.T, return_info=True)
    assert np.allclose(turned, base @ rotation.T, atol=1e-8)
    for key in ("sigma", "R"):
        assert np.allclose(np.asarray(ti[key], dtype=float),
                           np.asarray(bi[key], dtype=float), rtol=1e-9, atol=0), key
    assert np.allclose(ti["scale"], bi["scale"], rtol=1e-9, atol=0)
    assert np.allclose(ti["lambda"], bi["lambda"], rtol=1e-8, atol=0, equal_nan=True)
    assert _reasons(ti) == _reasons(bi)


def test_point_order_equivariance():
    """点序等变:输出与逐点 info 按置换对齐;全局 σ̂、R 不变。"""
    rng = np.random.default_rng(8)
    pts = _noisy_plane(seed=2)
    base, bi = _run(pts, return_info=True)
    order = rng.permutation(len(pts))
    shuffled, si = _run(pts[order], return_info=True)
    assert np.allclose(shuffled, base[order], atol=1e-8)
    assert _reasons(si) == [_reasons(bi)[j] for j in order]
    assert np.allclose(si["scale"], np.asarray(bi["scale"])[order], rtol=1e-12, atol=0)
    assert np.allclose(si["lambda"], np.asarray(bi["lambda"])[order],
                       rtol=1e-9, atol=0, equal_nan=True)
    for key in ("sigma", "R"):
        assert np.allclose(np.asarray(si[key], dtype=float),
                           np.asarray(bi[key], dtype=float), rtol=1e-12, atol=0), key


@pytest.mark.parametrize("factor", [3.0, 0.25], ids=["x3", "x0.25"])
def test_scale_equivariance_with_spatial_normalized_tolerance(factor):
    """尺度等变:输出按空间尺度归一化后比较;σ̂、R、sᵢ 线性缩放,λᵢ 不变(§4)。"""
    pts = _noisy_plane()
    base, bi = _run(pts, return_info=True)
    scaled, si = _run(pts * factor, return_info=True)
    assert np.allclose(scaled / factor, base, atol=1e-8)
    assert _reasons(si) == _reasons(bi)
    for key in ("sigma", "R"):
        assert np.allclose(np.asarray(si[key], dtype=float),
                           np.asarray(bi[key], dtype=float) * factor,
                           rtol=1e-9, atol=0), key
    assert np.allclose(si["scale"], np.asarray(bi["scale"], dtype=float) * factor,
                       rtol=1e-9, atol=0)
    assert np.allclose(si["lambda"], bi["lambda"], rtol=1e-8, atol=0, equal_nan=True)


def test_equal_distance_tie_does_not_follow_storage_order():
    """等距 tie(§4 回归清单):交换两个等距邻居不得改变结果,即不跟随存储顺序。"""
    rng = np.random.default_rng(9)
    pts = rng.normal(size=(40, 3))
    pts[1] = pts[0] + np.array([0.2, 0.0, 0.0])
    pts[2] = pts[0] + np.array([-0.2, 0.0, 0.0])
    out_a, info_a = calibrated_quadric(pts, c=C, k=12, return_info=True)
    swapped = pts.copy()
    swapped[[1, 2]] = pts[[2, 1]]
    out_b, info_b = calibrated_quadric(swapped, c=C, k=12, return_info=True)
    assert out_b[0] == pytest.approx(out_a[0], abs=1e-8)
    assert float(info_b["scale"][0]) == pytest.approx(float(info_a["scale"][0]), rel=1e-10)
    assert float(info_b["lambda"][0]) == pytest.approx(float(info_a["lambda"][0]), rel=1e-8)


@pytest.mark.parametrize("factor", [1e-6, 1e6], ids=["tiny", "huge"])
def test_extreme_scales_stay_finite_and_do_not_touch_input(factor):
    """极小/极大尺度(§4 回归清单):有限输出、形状不变、输入不被改动。"""
    pts = _noisy_plane(seed=10) * factor
    before = pts.copy()
    out, info = calibrated_quadric(pts, c=C, k=K, return_info=True)
    assert out.shape == pts.shape
    assert np.isfinite(out).all()
    assert np.array_equal(pts, before)
    assert np.isfinite(np.asarray(info["sigma"], dtype=float)).all()


# ------------------------------------------------- §4 机制量:λᵢ 公式与 σ̂

def test_lambda_formula_hand_check_on_small_sample():
    """§2/§3.1/§4 手算小样例:λᵢ = σ̂²·R²/(c²·sᵢ⁴),其中 sᵢ、R 按文档定义手算。"""
    pts = _noisy_plane(n_side=10, seed=1)
    out, info = _run(pts, return_info=True)
    kept = np.asarray(info["kept"], dtype=bool)
    kept_idx = np.flatnonzero(kept)
    assert kept_idx.size > 0
    sigma = np.asarray(info["sigma"], dtype=float).reshape(-1)
    assert sigma[0] > 0 and math.isfinite(sigma[0])
    R_arr = np.asarray(info["R"], dtype=float).reshape(-1)
    assert R_arr.size in (1, len(pts))
    R_hand = _hand_R(pts)
    assert R_hand > 0
    assert R_arr[0] == pytest.approx(R_hand, rel=1e-10)
    s_hand = _hand_scales(pts, K)
    for i in kept_idx:
        assert float(info["scale"][i]) == pytest.approx(s_hand[i], rel=1e-10)
        expected = (sigma[0] ** 2) * (R_hand ** 2) / ((C ** 2) * (s_hand[i] ** 4))
        assert float(info["lambda"][i]) == pytest.approx(expected, rel=1e-8)


def test_sigma_estimator_deviation_on_known_sigma_plane():
    """§4:σ̂ 估计器在已知 σ 的合成夹具上报告实测偏差(平面 λ₃≈σ²,偏差应有界)。"""
    sigma_true = 0.02
    pts = _noisy_plane(n_side=14, sigma=sigma_true, seed=4)
    _, info = _run(pts, sigma_estimator="eigen", return_info=True)
    sigma_hat = float(np.asarray(info["sigma"], dtype=float).reshape(-1)[0])
    assert sigma_hat > 0
    ratio = sigma_hat / sigma_true
    assert 0.5 <= ratio <= 2.0, f"σ̂ 实测 {sigma_hat:.6g},σ={sigma_true}," \
        f"相对偏差 {ratio - 1.0:+.1%} 超出 [0.5, 2] 倍界"


def test_two_pass_estimator_runs_and_is_deterministic():
    """§4 合法值 "2pass":可运行、输出有限、σ̂>0,且两遍确定性(§3.2 无随机性)。"""
    pts = _noisy_plane(seed=5)
    out_a, info_a = _run(pts, sigma_estimator="2pass", return_info=True)
    out_b, info_b = _run(pts, sigma_estimator="2pass", return_info=True)
    assert np.array_equal(out_a, out_b)
    assert np.isfinite(out_a).all()
    assert float(np.asarray(info_a["sigma"], dtype=float).reshape(-1)[0]) > 0
    kept_a = np.asarray(info_a["kept"], dtype=bool)
    assert np.isfinite(np.asarray(info_a["lambda"], dtype=float)[kept_a]).all()
    assert np.array_equal(np.asarray(info_b["lambda"], dtype=float)[kept_a],
                          np.asarray(info_a["lambda"], dtype=float)[kept_a])


# ------------------------------------------------------ §4 block_size 与原地

def test_block_size_does_not_change_output_or_info():
    """block_size 不变性(§4):输出与 info(含 σ̂、R、λᵢ、reason)在容差内一致。"""
    pts = _noisy_plane()
    ref, ri = _run(pts, block_size=1024, return_info=True)
    for size in (64, 7, 3):
        out, info = _run(pts, block_size=size, return_info=True)
        assert np.allclose(ref, out, rtol=1e-10, atol=1e-12)
        assert _reasons(info) == _reasons(ri)
        assert np.array_equal(np.asarray(info["rank"]), np.asarray(ri["rank"]))
        assert np.allclose(info["scale"], ri["scale"], rtol=1e-12, atol=0)
        for key in ("sigma", "R"):
            assert np.allclose(np.asarray(info[key], dtype=float),
                               np.asarray(ri[key], dtype=float), rtol=1e-12, atol=0), key
        assert np.allclose(np.asarray(info["lambda"], dtype=float),
                           np.asarray(ri["lambda"], dtype=float),
                           rtol=1e-12, atol=0, equal_nan=True)


def test_input_array_is_not_modified_in_place():
    """输入不原地修改(§4);返回的是副本而非同一对象。"""
    pts = _noisy_plane(seed=3)
    before = pts.copy()
    out = _run(pts)
    assert out is not pts
    assert np.array_equal(pts, before)
    out2, info = _run(pts, return_info=True)
    assert out2 is not pts
    assert np.array_equal(pts, before)
    # 退化输入同样不得被改动
    dup = np.tile([0.3, -0.2, 0.1], (40, 1))
    before_dup = dup.copy()
    _run(dup, k=16, return_info=True)
    assert np.array_equal(dup, before_dup)


# ------------------------------------------------- §4 空输入、n≤k、退化邻域

def test_empty_input_returns_empty_copy_with_all_fields():
    """空集返回空副本(§4);return_info 时全部字段存在、逐点字段长度 0,仍可严格 JSON 导出。"""
    empty = np.zeros((0, 3))
    out = _run(empty)
    assert out.shape == (0, 3)
    assert out is not empty
    out2, info = _run(empty, return_info=True)
    assert out2.shape == (0, 3)
    assert set(REQUIRED_FIELDS) <= set(info)
    for key in ("kept", "reason", "scale", "displacement", "rank", "cond", "lambda"):
        assert np.asarray(info[key]).size == 0, key
    payload, nulls = _json_safe(info)
    json.dumps(payload, allow_nan=False)
    _assert_nulls_have_reason(info, nulls)


@pytest.mark.parametrize("k", [None, 36], ids=["default-k48", "exact-boundary-n-equals-k"])
def test_sample_shortage_keeps_points_and_records_reason(k):
    """n ≤ k(§4):保留原点且逐点记录 reason(36 点对默认 k=48 与 n==k 边界)。"""
    pts = _noisy_plane(n_side=6, seed=6)
    before = pts.copy()
    if k is None:
        out, info = calibrated_quadric(pts, c=C, return_info=True)
    else:
        out, info = calibrated_quadric(pts, c=C, k=k, return_info=True)
    assert np.array_equal(out, pts)
    assert np.array_equal(pts, before)
    reasons = _reasons(info)
    assert len(reasons) == len(pts)
    assert all(r != "" for r in reasons)


@pytest.mark.parametrize("maker", [
    pytest.param(lambda: np.tile([0.3, -0.2, 0.1], (60, 1)), id="repeated-points"),
    pytest.param(lambda: np.column_stack([np.linspace(-1.0, 1.0, 60),
                                          np.zeros(60), np.zeros(60)]), id="collinear-points"),
])
def test_degenerate_neighborhoods_keep_points_and_record_reason(maker):
    """重复点/共线点(§4 回归清单):退化邻域保留原点、记录 reason、kept=False(既有契约)。"""
    pts = maker()
    out, info = calibrated_quadric(pts, c=C, k=16, return_info=True)
    assert np.array_equal(out, pts)
    reasons = _reasons(info)
    assert all(r != "" for r in reasons)
    assert not np.asarray(info["kept"], dtype=bool).any()


# --------------------------------------------- §4 info 字段与严格 JSON 导出

def test_return_info_field_layout():
    """info 字段存在性与布局:9 个必需字段;sigma/R 全局(标量或单列),lambda 逐点。"""
    pts = _noisy_plane()
    out, info = _run(pts, return_info=True)
    n = len(pts)
    assert set(REQUIRED_FIELDS) <= set(info)
    kept = np.asarray(info["kept"])
    assert kept.dtype.kind == "b" and kept.size == n
    for key in ("reason", "scale", "displacement", "rank", "cond", "lambda"):
        assert np.asarray(info[key]).size == n, key
    assert np.asarray(info["rank"]).dtype.kind in "iu"
    for key in ("sigma", "R"):  # §4:sigma 允许标量或逐点单列;R 同为全局量,两种布局都接受
        assert np.asarray(info[key]).size in (1, n), key
    # 既有契约:成功点 reason 为空串,失败点 reason 非空
    for flag, reason in zip(kept.tolist(), _reasons(info)):
        assert (reason == "") == bool(flag)


def test_strict_json_export_uses_null_with_reason_and_no_nan():
    """严格 JSON 导出(§4):allow_nan=False 可序列化;null 必须有 reason 背书;
    保留点的数值字段全有限(含全局 σ̂、R)。夹具含 30 个重合点构成退化簇。"""
    plane = _noisy_plane(n_side=12)
    cluster = np.tile(plane[0] + np.array([0.0, 0.0, 5.0]), (30, 1))
    pts = np.vstack([plane, cluster])  # n=174 > k=24,簇内 25 近邻全为零距离 → 退化回退
    out, info = _run(pts, return_info=True)
    payload, nulls = _json_safe(info)
    json.dumps(payload, allow_nan=False)  # 残留任何 NaN/Inf 都会在此抛错
    _assert_nulls_have_reason(info, nulls)
    kept = np.asarray(info["kept"], dtype=bool)
    assert kept[:len(plane)].all()      # 平面点全部保留,下面的有限值检查有实效
    assert not kept[len(plane):].any()  # 退化簇全部回退,null 加原因路径被真实覆盖
    for key in ("scale", "displacement", "rank", "cond", "lambda"):
        assert np.isfinite(np.asarray(info[key], dtype=float)[kept]).all(), key
    for key in ("sigma", "R"):
        assert np.isfinite(np.asarray(info[key], dtype=float)).all(), key


# ------------------------------------------------------------- §4 参数校验

@pytest.mark.parametrize("kwargs", [
    pytest.param({"c": float("nan")}, id="c-nan"),
    pytest.param({"c": float("inf")}, id="c-inf"),
    pytest.param({"c": -float("inf")}, id="c-neg-inf"),
    pytest.param({"c": 0.0}, id="c-zero"),
    pytest.param({"c": -1.0}, id="c-negative"),
    pytest.param({"k": True}, id="k-bool"),
    pytest.param({"k": 5}, id="k-too-small"),
    pytest.param({"sigma_estimator": "mean"}, id="sigma-estimator-unknown"),
    pytest.param({"sigma_estimator": "oracle"}, id="sigma-estimator-oracle"),
    pytest.param({"sigma_estimator": None}, id="sigma-estimator-none"),
    pytest.param({"strength": -0.1}, id="strength-negative"),
    pytest.param({"strength": 1.5}, id="strength-above-one"),
    pytest.param({"strength": float("nan")}, id="strength-nan"),
])
def test_parameter_validation_matrix(kwargs):
    """参数校验矩阵(§4):c 非有限正数、k 布尔/过小、sigma_estimator 越界、strength 越界。"""
    pts = np.tile([0.1, 0.2, 0.3], (40, 1))  # n > k,排除 n≤k 短路掩盖校验
    with pytest.raises(ValueError):
        _run(pts, **kwargs)


@pytest.mark.parametrize("points", [
    pytest.param(np.array([[0.0, 0.0, np.nan], [0.1, 0.2, 0.3]]), id="nan"),
    pytest.param(np.array([[0.0, 0.0, np.inf], [0.1, 0.2, 0.3]]), id="inf"),
    pytest.param(np.array([[0.0, 0.0, -np.inf], [0.1, 0.2, 0.3]]), id="neg-inf"),
    pytest.param(np.zeros((4, 2)), id="two-columns"),
    pytest.param(np.zeros((4, 4)), id="four-columns"),
    pytest.param(np.zeros(4), id="one-dimensional"),
    pytest.param(np.zeros((2, 2, 2)), id="three-dimensional"),
    pytest.param(np.ones((8, 3), dtype=bool), id="bool-masquerade"),
])
def test_input_validation_matrix(points):
    """输入校验(§4):仅接受有限实数 (N,3);拒绝 NaN/Inf、形状错误与布尔伪装数值。"""
    with pytest.raises(ValueError):
        _run(points)


def test_invalid_configuration_rejected_even_for_empty_input():
    """校验先于空集短路(与既有 test_quadric 契约一致):空输入上非法参数仍须报错。"""
    for override in ({"c": 0.0}, {"c": float("nan")}, {"k": True},
                     {"sigma_estimator": "mean"}, {"strength": 2.0}):
        kwargs = {"c": C, "k": K}
        kwargs.update(override)
        with pytest.raises(ValueError):
            calibrated_quadric(np.zeros((0, 3)), **kwargs)


# ------------------------------------------------------- §4 默认签名可用性

def test_documented_defaults_run_and_return_shapes():
    """按 §4 签名的文档默认参数(sigma_estimator="eigen", k=48, alpha=1.0,
    strength=1.0, block_size=1024)直接调用;return_info 两种返回形态。"""
    pts = _noisy_plane()  # 196 点 > 默认 k=48
    out = calibrated_quadric(pts, c=C)
    assert isinstance(out, np.ndarray)
    assert out.shape == pts.shape
    assert np.isfinite(out).all()
    out2, info = calibrated_quadric(pts, c=C, return_info=True)
    assert np.array_equal(out, out2)
    assert set(REQUIRED_FIELDS) <= set(info)
