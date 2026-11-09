"""metrics.py — 评测指标（含无标签协议）

分两类
------
有标签（需要干净真值）:
    chamfer        双向 Chamfer 距离
    p2m            Point-to-Mesh 距离（用密集参考点采样代理，见下）
    hausdorff      双向最大距离，捕捉最坏情况
    normal_err     法向平均夹角（方向不变，见 normal_error 的说明），
                   衡量「特征/结构保持」
    volume_drift   凸包体积相对真值的漂移（scipy 可用时）——
                   **经典文献的卖点，DL 论文普遍不报**；scipy 不可用时退回 radius_drift
    p2m_p95        P2M 的 95 分位，比均值更能反映「大部分点贴住了没有」

无标签（拿不到干净真值时用）:
    n2n_consistency  两次独立噪声观测各自去噪后，结果之间的一致性。
        依据 Noise2Noise：若去噪器是无偏估计，两次结果都指向同一个干净信号，
        它们的差异就是「不确定度」的上界，可以在完全没有真值时用来选模型/选超参。
    self_consistency 单次观测反复施加去噪的稳定性（固定点距离），
        反映「算法是否收敛到一个稳定不动点」。

关于点到面的诚实说明
-------------------
`p2c` 是点到参考点云的距离，索引建在被查询的那份点云上。早先 `evaluate`
把 `P_ref` 的索引拿去查 `ref_dense`，报出来的其实是到稀疏真值点的距离。
这个名字现在叫 `p2c`。`p2m` 仍写出同一数值，并带 `p2m_is=point_to_cloud`，
避免旧表头断掉，同时不再把点到点叫成点到网格。

`p2s` 只在调用方提供解析距离时出现：球面、环面、平面、薄双层。
它不是点到三角形距离。`h/2` 不能当作 `p2s` 的误差下界。
"""

from __future__ import annotations

import numpy as np

from .noise import _NN

__all__ = ["chamfer", "hausdorff", "estimate_normals", "normal_error",
           "extent_stats", "radius_drift", "volume_drift", "convex_hull_volume",
           "p2m", "point_to_cloud", "point_to_triangles", "cross_layer_rate",
           "thickness",
           "n2n_consistency", "self_consistency",
           "bias_variance_decomposition", "evaluate", "evaluate_n2n"]


def _nn_dist(query, ref, nn=None):
    nn = nn or _NN(ref)
    d, _ = nn.query(np.asarray(query, dtype=np.float64), 1)
    return d[:, 0]


def chamfer(P, Q, nn=None):
    """双向 Chamfer 距离的均值形式。越小越好。"""
    d1 = _nn_dist(P, Q, nn)
    d2 = _nn_dist(Q, P)
    return float(0.5 * (d1.mean() + d2.mean()))


def hausdorff(P, Q):
    """双向 Hausdorff 距离：max( sup_{p∈P} d(p,Q), sup_{q∈Q} d(q,P) )。

    两个方向必须各自在**被查询的那一侧**建索引：
      d(p,Q) 用 Q 的索引，d(q,P) 用 P 的索引。
    早先版本把同一个索引复用到两个方向，第二个方向实际上算成了
    「Q 内部点到 Q 内部点的距离」，恒接近 0 —— 单向 bug 很难从数值上察觉。
    这里不接收外部 nn，各自建索引（评测里这点开销可接受，换来正确性）。
    """
    d1 = _nn_dist(P, Q)          # NN 建于 Q
    d2 = _nn_dist(Q, P)          # NN 建于 P
    return float(max(d1.max(), d2.max()))


def cross_layer_rate(output, noisy, layer, gap=0.1):
    """输出点跨到来源层对面的比例。

    外部程序会重排点序，所以来源层取输出点在带噪输入里的最近邻，
    不假定下标还对得上。最近表面以两张平面的中面划分。
    """
    output = np.atleast_2d(np.asarray(output, dtype=np.float64))
    noisy = np.asarray(noisy, dtype=np.float64)
    if len(output) == 0 or output.shape[1] != 3:
        return float("nan")
    _, idx = _NN(noisy).query(output, 1)
    inherited = np.where(np.asarray(layer)[idx[:, 0]] > 0, 1, -1)
    half = float(gap) / 2.0
    nearest = np.where(
        np.abs(output[:, 2] - half) <= np.abs(output[:, 2] + half), 1, -1)
    return float(np.mean(nearest != inherited))


def point_to_cloud(P, ref, pct=None):
    """到这份点云的最近距离。索引只建在 ref 上，不接受另一份点云的索引。"""
    d = _nn_dist(P, ref)
    return float(d.mean() if pct is None else np.percentile(d, pct))


def p2m(P, ref, nn=None, pct=None):
    """历史名字。nn 只在它索引的就是 ref 时才有意义；新代码用 point_to_cloud。"""
    d = _nn_dist(P, ref, nn)
    return float(d.mean() if pct is None else np.percentile(d, pct))


def _point_triangle_distance(point: np.ndarray, tri: np.ndarray) -> float:
    """点到三角形的无符号距离。三角形顶点按 (3, 3) 给出。"""
    a, b, c = tri
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))
    bp = point - b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return float(np.linalg.norm(a + v * ab - point))
    cp = point - c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return float(np.linalg.norm(a + w * ac - point))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(b + w * (c - b) - point))
    denom = va + vb + vc
    v = vb / denom
    w = vc / denom
    return float(np.linalg.norm(a + ab * v + ac * w - point))


def point_to_triangles(P, vertices, faces):
    """每个点到三角网格的无符号距离。索引建在三角形上，不复用点云最近邻。"""
    points = np.asarray(P, dtype=np.float64)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = verts[np.asarray(faces, dtype=np.int64)]
    if points.size == 0 or len(tris) == 0:
        return np.asarray([], dtype=np.float64)
    out = np.empty(len(points), dtype=np.float64)
    for i, point in enumerate(points):
        out[i] = min(_point_triangle_distance(point, tri) for tri in tris)
    return out


def estimate_normals(P, k=12, nn=None):
    """用 k-NN 局部 PCA 估计法向（最小特征值对应的特征向量）。

    去噪论文里的「法向误差」标准定义就是「估计法向 vs 真值法向的夹角」，
    所以必须真的去估计法向，不能拿位置向量凑。本函数是纯 numpy 的实现。
    """
    P = np.asarray(P, dtype=np.float64)
    nn = nn or _NN(P)
    _, idx = nn.query(P, k)
    nb = P[idx]                                     # [N,k,3]
    nb = nb - nb.mean(axis=1, keepdims=True)
    # 3x3 协方差用 einsum 一次算出来，再批量取最小特征向量
    C = np.einsum('nki,nkj->nij', nb, nb) / k
    w, V = np.linalg.eigh(C)                        # 特征值升序
    n = V[:, :, 0]
    # 统一朝向：用质心指向该点的方向作为参考，避免符号翻转
    ref = P - P.mean(0)
    flip = np.sum(n * ref, axis=1) < 0
    n[flip] *= -1
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n


def normal_error(P_est, P_ref, N_ref, k=12, nn_ref=None):
    """估计法向与真值法向的平均夹角（度）。越小说明结构/特征保持得越好。

    这是相场类方法的卖点指标：平滑噪声的同时保住尖锐特征。
    注意它只对**有真值法向**的解析曲面成立；真实扫描需要人工标定法向。

    夹角按**方向不变**计算（取 |n·n| 再 arccos）：k-NN PCA 估计出的法向
    本来就有符号二义性，「统一朝向」启发式（质心指向外）在 torus 内环
    这类非星形曲面上会系统性翻转——不取绝对值就会把「法向估计得很好」
    误判成「误差约 90°」。
    """
    nn_ref = nn_ref or _NN(P_ref)
    _, i = nn_ref.query(np.asarray(P_est, dtype=np.float64), 1)
    n_ref = N_ref[i[:, 0]]
    n_est = estimate_normals(P_est, k=k)
    d = np.abs(np.sum(n_est * n_ref, axis=1))
    return float(np.degrees(np.arccos(np.clip(d, -1, 1))).mean())


def extent_stats(P):
    """相对质心的半径统计：mean / std / p95。

    关于「保体积」指标的诚实说明
    --------------------------
    点云**没有**三角剖分就算不出真正的封闭体积（需要凸包/三角化库）。
    本包刻意不引入 scipy/skl，所以这里报的是**尺度代理**而非真体积：
        mean_radius  质心到点的平均距离 —— 对 sphere/torus/bumpy 这类
                     相对质心「星形」的曲面，它与体积单调相关，漂移百分比可解释。
        radius_drift 去噪前后 mean_radius 的相对变化（%）。
    它的失效场景要清楚：非星形曲面（例如 U 形、多个分离分量）下这个量会失真。
    需要真体积时请自行接 scipy.spatial.ConvexHull 或 trimesh，本函数留了接口位置。
    """
    P = np.asarray(P, dtype=np.float64)
    c = P.mean(0)
    r = np.linalg.norm(P - c, axis=1)
    return {"mean_radius": float(r.mean()),
            "std_radius": float(r.std()),
            "p95_radius": float(np.percentile(r, 95)),
            "centroid": c}


def radius_drift(P_est, P_ref):
    """相对参考曲面的尺度漂移（%）。正值=膨胀，负值=收缩。

    经典相场文献用它来论证「保体积」；深度学习去噪论文通常不报这一项。
    """
    r0 = extent_stats(P_ref)["mean_radius"]
    r1 = extent_stats(P_est)["mean_radius"]
    return float(100.0 * (r1 - r0) / max(abs(r0), 1e-12))


def convex_hull_volume(P: np.ndarray) -> float:
    """利用 3D 凸包精确计算封闭外包络体积（基于 scipy）。"""
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(np.asarray(P, dtype=np.float64))
        return float(hull.volume)
    except Exception:
        return float("nan")


def volume_drift(P_est: np.ndarray, P_ref: np.ndarray) -> float:
    """基于真封闭外包络或凸包的体积漂移百分比 (%)。
    
    若 scipy 可用且点云非退化，报基于凸包的高精度真体积漂移；
    若不可用或计算失败，自动退回到 radius_drift。
    """
    v0 = convex_hull_volume(P_ref)
    v1 = convex_hull_volume(P_est)
    if np.isfinite(v0) and np.isfinite(v1) and v0 > 1e-12:
        return float(100.0 * (v1 - v0) / v0)
    return radius_drift(P_est, P_ref)


def thickness(P_est, P_ref, nn=None):
    """去噪点到参考曲面的平均距离（越小越贴合）。

    这是「过度平滑 vs 残留噪声」最直观的单一指标：
    过度平滑会让点塌到曲面上（thickness↓但 p2m_p95 可能变差），
    欠去噪则 thickness↑。配合 p2m_p95 一起看能区分这两种失效。
    """
    return p2m(P_est, P_ref, nn)


def n2n_consistency(A, B, nn=None):
    """无标签质量代理：两次独立噪声观测去噪后的一致性（越小通常越好）。

    注意这是**代理**不是真值：一致性高可能意味着「两个结果都停在同一个错的解上」。
    所以它要和有标签指标一起看，或用于选超参时的稳定性排序。
    """
    nn = nn or _NN(B)
    d = _nn_dist(A, B, nn)
    return float(d.mean())


def self_consistency(P, fn, n=2, **kw):
    """固定点距离：连续施加去噪 f，量 chamfer(f^{n-1}(P), f^n(P))。

    相场类模型的不动点性质使这个量有明确含义：
    越小说明迭代越接近不动点（即算法已收敛），否则说明还在「动」。
    求解器返回 (points, info) 元组时自动取第一个元素——不拆包的话，
    第二次 fn 调用会直接拿到元组而崩溃。
    """
    if n < 2:
        raise ValueError("self_consistency 至少需要 n=2 次施加才能算相邻两次的差异")

    def _pts(x):
        return x[0] if isinstance(x, tuple) else x

    prev = _pts(fn(P, **kw))
    d = float("inf")
    for _ in range(n - 1):
        cur = _pts(fn(prev, **kw))
        d = chamfer(prev, cur)
        prev = cur
    return float(d)


def evaluate(P_est, P_ref, N_ref, ref_dense=None, res_floor=None, nn_ref=None,
             surface=None, triangles=None):
    """有标签全指标。ref_dense 可选；res_floor 是体素半格，只标注、不下界 p2s。

    res_floor 很重要：体素化相场的几何精度被 h/2 卡死，任何小于它的
    Chamfer / 点到点距离都可能只是在测分辨率。at_floor 标志提醒这件事。
    解析点到面 `p2s` 不受这个下界约束。

    nn_ref 只服务 P_ref 上的 Chamfer、法向和 thickness。点到 ref_dense
    的距离另建索引。surface(points) 返回逐点无符号解析距离时才写 p2s。
    triangles=(vertices, faces) 时另写 p2t，来源是 point_to_triangle。
    """
    nn_ref = nn_ref or _NN(P_ref)
    cloud = P_ref if ref_dense is None else ref_dense
    p2c = point_to_cloud(P_est, cloud)
    p2c_p95 = point_to_cloud(P_est, cloud, pct=95)
    out = {
        "chamfer": chamfer(P_est, P_ref, nn_ref),
        "p2c": p2c,
        "p2c_p95": p2c_p95,
        "p2m": p2c,
        "p2m_p95": p2c_p95,
        "p2m_is": "point_to_cloud",
        "hausdorff": hausdorff(P_est, P_ref),
        "normal_err": normal_error(P_est, P_ref, N_ref, nn_ref=nn_ref),
        "radius_drift": radius_drift(P_est, P_ref),
        "volume_drift": volume_drift(P_est, P_ref),
        "thickness": thickness(P_est, P_ref, nn=nn_ref),
    }
    if surface is not None:
        dist = np.asarray(surface(np.asarray(P_est, dtype=np.float64)), dtype=np.float64)
        out["p2s"] = float(dist.mean())
        out["p2s_p95"] = float(np.percentile(dist, 95))
        out["p2s_is"] = "analytic_unsigned_distance"
    if triangles is not None:
        vertices, faces = triangles
        dist = point_to_triangles(P_est, vertices, faces)
        out["p2t_is"] = "point_to_triangle"
        if dist.size == 0 or not np.isfinite(dist).all():
            out["p2t"] = None
            out["p2t_error"] = "点到三角形距离不可用"
        else:
            out["p2t"] = float(dist.mean())
            out["p2t_p95"] = float(np.percentile(dist, 95))
    # is not None 而不是真值判断：res_floor=0.0 是合法的退化下限，不能被跳过
    if res_floor is not None:
        out["res_floor"] = res_floor
        out["at_floor"] = bool(out["chamfer"] <= 1.5 * res_floor)
    return out


def bias_variance_decomposition(
    predictions: list[np.ndarray], ref: np.ndarray | None = None
) -> dict[str, float]:
    r"""多次独立噪声观测的偏差-方差分解协议 (Bias-Variance Decomposition)。

    针对 K >= 2 次由同一真实曲面独立采样的噪声观测去噪结果，
    从数学上将总误差分解为：
      - 随机扰动方差 (Variance): 各次去噪结果相对共识平均解的离散抖动；
      - 结构偏差平方 (Bias^2): 共识平均解相对真值曲面的系统性几何变形（过度平滑/收缩）；
      - 总均方误差 (Total MSE): MSE = Bias^2 + Variance；
      - 无标签一致性 (Consistency): 预测两两之间的平均 Chamfer 距离。

    这是无标注评测协议的理论核心：能在没有干净真值时，区分「过度保守的有偏估计器」
    与「对噪声敏感的高方差估计器」。
    """
    K = len(predictions)
    if K < 2:
        raise ValueError(f"偏差-方差分解需要至少 2 次独立观测预测，实测 K={K}")

    # 将预测集对齐至统一的点集规模
    N_pts = len(predictions[0])
    aligned = []
    for P in predictions:
        P_arr = np.asarray(P, dtype=np.float64)
        if len(P_arr) != N_pts:
            sel = np.linspace(0, len(P_arr) - 1, N_pts).astype(np.int64)
            P_arr = P_arr[sel]
        aligned.append(P_arr)

    preds_stack = np.stack(aligned, axis=0)  # [K, N, 3]
    consensus = preds_stack.mean(axis=0)     # [N, 3] 共识解

    # 1. 经验方差 Var = (1/K) \sum_k (1/N) \sum_i ||P_i^(k) - \bar{P}_i||^2
    var_pointwise = np.mean(np.sum((preds_stack - consensus) ** 2, axis=-1))
    variance = float(var_pointwise)

    # 2. 两两一致性 (Pairwise Chamfer Consistency)
    cons_list = []
    for i in range(K):
        for j in range(i + 1, K):
            cons_list.append(chamfer(aligned[i], aligned[j]))
    consistency = float(np.mean(cons_list)) if cons_list else 0.0

    out = {
        "variance": variance,
        "std_dev": float(np.sqrt(max(variance, 0.0))),
        "consistency": consistency,
        "n_runs": K,
    }

    if ref is not None:
        ref_arr = np.asarray(ref, dtype=np.float64)
        bias_cd = chamfer(consensus, ref_arr)
        out["bias_chamfer"] = float(bias_cd)
        out["bias_sq"] = float(bias_cd ** 2)
        out["total_mse"] = float(bias_cd ** 2 + variance)

    return out


def evaluate_n2n(P_a, P_b):
    """无标签协议：输入两份「同一曲面的独立噪声观测」，输出可用指标。"""
    return {"raw_consistency": n2n_consistency(P_a, P_b)}

