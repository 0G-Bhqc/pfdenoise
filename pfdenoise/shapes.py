"""shapes.py — 解析参考曲面（无外部资产依赖）

每个曲面提供三样东西：
  points(N, 3)   均匀采样的干净点
  normals(N, 3)  解析法向（去噪评测里 P2M / 法向误差都需要它）
  enclosed_volume()  被曲面包住的体积（用来量化「保体积」，经典文献的卖点、
                    深度学习论文通常不报的一项）

刻意用解析曲面而不是 .ply 资产，原因有三：
  1. 干净真值精确已知，不需要额外的网格文件；
  2. 自包含，pip install 之后立刻能跑，不需要下载数据；
  3. 解析法向让「法向保持」这类指标没有离散化误差，可以干净地归因到求解器。
"""

import numpy as np

__all__ = ["make_shape", "SHAPES", "VERIFIED_SHAPES", "surface_distance",
           "source_layer_distance", "superquadric_implicit"]

# 解析夹具的参数。采样和距离必须读同一组数，不能各写一份。
SPHERE_R = 1.0
TORUS_R = 1.0
TORUS_r = 0.38
PLANE_EXTENT = 1.0
BILAYER_GAP = 0.1
BILAYER_EXTENT = 1.0


def _sample_sphere(rng, n, R=SPHERE_R):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * R, d.copy(), lambda: 4.0 / 3.0 * np.pi * R ** 3


def _sample_plane(rng, n, extent=PLANE_EXTENT):
    """z=0 上的正方形。法向朝 +z。距离是 |z|。"""
    xy = rng.uniform(-extent, extent, size=(n, 2))
    P = np.column_stack([xy, np.zeros(n)])
    N = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    return P, N, lambda: float("nan")


def _sample_bilayer(rng, n, extent=BILAYER_EXTENT, gap=BILAYER_GAP):
    """两张平行平面，z = ±gap/2。用来检查方法会不会把薄双层并成一张。"""
    half = gap / 2.0
    xy = rng.uniform(-extent, extent, size=(n, 2))
    on_top = np.arange(n) < (n + 1) // 2
    z = np.where(on_top, half, -half)
    P = np.column_stack([xy, z])
    N = np.zeros((n, 3))
    N[:, 2] = np.where(on_top, 1.0, -1.0)
    return P, N, lambda: float("nan")


def _sample_torus(rng, n, R=TORUS_R, r=TORUS_r):
    # 面积元 dA = R(R + r cos v) dv du —— v 的边缘密度 ∝ (R + r·cos v)，拒绝采样。
    # ⚠ 只对**未接受**的点重采样。早先实现每轮对全部 n 个点重抽 v/w、再要求
    #   keep.all() 才退出 —— 单轮全接受概率 ≈ 0.725^n，n>100 时概率上永不终止
    #   （make_shape("torus") 直接挂死；此前测试只覆盖 sphere/bumpy，从未暴露）。
    u = rng.uniform(0, 2 * np.pi, n)
    v = np.empty(n)
    pending = np.arange(n)
    while len(pending):
        v_new = rng.uniform(0, 2 * np.pi, len(pending))
        w = rng.uniform(0.0, 1.0, len(pending))
        ok = w <= (R + r * np.cos(v_new)) / (R + r)
        acc = pending[ok]
        v[acc] = v_new[ok]
        pending = pending[~ok]
    P = np.stack([(R + r * np.cos(v)) * np.cos(u),
                  (R + r * np.cos(v)) * np.sin(u),
                  r * np.sin(v)], axis=1)
    Nv = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=1)
    return P, Nv, lambda: 2 * np.pi ** 2 * R * r ** 2


def superquadric_implicit(P, a=1.0, b=0.8, c=0.7, e1=0.6, e2=0.6):
    """F=1 才在曲面上。F<1 是内部。当前采样接受 F≤1，所以含体积点。"""
    e1v, e2v = 2.0 / e1, 2.0 / e2
    X, Y, Z = np.asarray(P, dtype=np.float64).T
    return (np.abs(X / a) ** e1v + np.abs(Y / b) ** e2v + np.abs(Z / c) ** e2v)


def _sample_superquadric(rng, n, a=1.0, b=0.8, c=0.7, e1=0.6, e2=0.6):
    # |x/a|^e1v + |y/b|^e2v + |z/c|^e2v = 1 的椭球型超二次曲面（可调「方-ness」，
    # 用来测试求解器在平坦大面 + 锐利棱边处的行为）。
    # ⚠ 拒绝采样同样只对未接受的点重跑（理由同 _sample_torus 的死循环修复）。
    # ⚠ 接受条件是 F≤1，采到的是实心体积，不是曲面。主协议在修好之前拒绝它。
    e1v, e2v = 2.0 / e1, 2.0 / e2
    scale = np.array([a, b, c])
    P = np.empty((n, 3))
    pending = np.arange(n)
    while len(pending):
        cand = rng.uniform(-1, 1, (len(pending), 3)) * scale
        val = superquadric_implicit(cand, a, b, c, e1, e2)
        ok = val <= 1.0
        acc = pending[ok]
        P[acc] = cand[ok]
        pending = pending[~ok]
    # 解析梯度：F = |x/a|^e1v + |y/b|^e2v + |z/c|^e2v，∂F/∂x = e1v·sign(x)·|x/a|^(e1v-1)/a。
    # ⚠ sign(x) 不能丢：早先版本用 np.abs(...)** (e-1) 求梯度，负象限的法向
    # 全部镜像指错方向（|·| 把符号抹掉了）。e1v/e2v 的逐轴系数也必须带上，
    # 否则即使方向「不出错」、权重也是错的。
    X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
    Nv = np.stack([
        e1v * np.sign(X) * np.abs(X / a) ** (e1v - 1) / a,
        e2v * np.sign(Y) * np.abs(Y / b) ** (e2v - 1) / b,
        e2v * np.sign(Z) * np.abs(Z / c) ** (e2v - 1) / c,
    ], axis=1)
    nrm = np.linalg.norm(Nv, axis=1, keepdims=True)
    Nv = Nv / np.maximum(nrm, 1e-12)          # 尖棱处梯度可能退化，防除零
    return P, Nv, lambda: float("nan")     # 超二次曲面无解析体积


def _sample_bumpy(rng, n, R=1.0, amp=0.12, k=7):
    """半径带多频起伏的球（类 Stanford bunny 的「非平凡拓扑 + 特征」替身）。

    刻意做成高频起伏 + 整体光滑：这是去噪算法最容易「过度平滑」的工况，
    能把 accuracy / structure-preservation 的权衡暴露出来。
    """
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    # 半径扰动：低频大形 + 高频细节
    low = (0.6 * np.sin(3 * np.arctan2(y, x)) * np.cos(2 * z)
           + 0.4 * np.sin(4 * np.arctan2(z, x) + 0.7))
    hi = (0.25 * np.sin(k * x + 1.1) * np.sin(k * y + 0.4) * np.cos(k * z))
    rad = R * (1.0 + amp * (low + hi))
    P = d * rad[:, None]
    # 数值法向（该曲面的解析梯度太啰嗦，且我们只要真值精度到 1e-3 量级）
    eps = 1e-4
    def f(Q):
        return (np.linalg.norm(Q, axis=1) - R * (1.0 + amp * (
            0.6 * np.sin(3 * np.arctan2(Q[:, 1], Q[:, 0])) * np.cos(2 * Q[:, 2])
            + 0.4 * np.sin(4 * np.arctan2(Q[:, 2], Q[:, 0]) + 0.7)
            + 0.25 * np.sin(k * Q[:, 0] + 1.1) * np.sin(k * Q[:, 1] + 0.4)
            * np.cos(k * Q[:, 2]))))
    Nv = np.stack([(f(P + eps * np.eye(3)[j]) - f(P - eps * np.eye(3)[j])) / (2 * eps)
                   for j in range(3)], axis=1)
    Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
    return P, Nv, lambda: float("nan")


SHAPES = {
    "sphere":  _sample_sphere,
    "torus":   _sample_torus,
    "plane":   _sample_plane,
    "bilayer": _sample_bilayer,
    "superquadric": _sample_superquadric,
    "bumpy":   _sample_bumpy,
}

# 第一轮主协议只用这四个：干净样本到解析曲面的距离是数值噪声。
VERIFIED_SHAPES = ("plane", "sphere", "torus", "bilayer")


def surface_distance(name, P):
    """无符号解析距离。没有解析式的曲面直接拒绝，不用点云代理冒充。"""
    P = np.asarray(P, dtype=np.float64)
    if name == "sphere":
        return np.abs(np.linalg.norm(P, axis=1) - SPHERE_R)
    if name == "torus":
        radial = np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2)
        tube = np.sqrt((radial - TORUS_R) ** 2 + P[:, 2] ** 2)
        return np.abs(tube - TORUS_r)
    if name == "plane":
        return np.abs(P[:, 2])
    if name == "bilayer":
        half = BILAYER_GAP / 2.0
        return np.minimum(np.abs(P[:, 2] - half), np.abs(P[:, 2] + half))
    raise ValueError(f"{name} 没有解析点到面距离，不能当作主协议几何")


def source_layer_distance(P, layer, gap=BILAYER_GAP):
    """到点所属那一层的距离。最近表面距离会把跨层移动记成 0。"""
    P = np.asarray(P, dtype=np.float64)
    sign = np.where(np.asarray(layer) > 0, 1.0, -1.0)
    target = sign * (float(gap) / 2.0)
    return np.abs(P[:, 2] - target)


def make_shape(name="bumpy", n=4000, seed=0):
    """返回 (points, normals, volume_fn, bbox_scale)。"""
    if name not in SHAPES:
        raise ValueError(f"未知曲面 {name!r}，可选：{list(SHAPES)}")
    rng = np.random.default_rng(seed)
    P, N, vfn = SHAPES[name](rng, n)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    scale = float(np.abs(P).max())          # 用 bbox 半宽做尺度的归一化基准
    return P, N, vfn, scale
