"""主协议：求解器只看见带噪坐标，评分用解析点到面。

历史的 run_benchmark 仍把真值法向交给求解器，并在每行标明 normal_source=oracle。
那些结果停在 exp-pfdenoise-003 到 006。本模块拒绝把新协议写回这些编号。
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

import numpy as np

from .exchange import SCHEMA_V2, build_exchange, validate_exchange
from .ipol_external import status as ipol_status
from .metrics import cross_layer_rate, estimate_normals, evaluate
from .noise import _NN, displacement_rms, make_noise
from .shapes import VERIFIED_SHAPES, make_shape, source_layer_distance, surface_distance
from .solvers import get_solver

PROTOCOL = "pfdenoise.main/1"
_INDEX_ALIGNED = frozenset({"none", "plane", "xyz_bilateral", "fixed_plane", "fixed_quadric"})
HISTORICAL_EXPERIMENT_IDS = frozenset({
    "exp-pfdenoise-003",
    "exp-pfdenoise-004",
    "exp-pfdenoise-005",
    "exp-pfdenoise-006",
})

EXTERNAL_BASELINE = {
    "cgal_jet": False,
    "ipol_binary": False,
    "ran": "xyz_bilateral",
    "limitation": (
        "本机没有接通 CGAL Jet 或 IPOL 可执行文件。"
        "xyz_bilateral 是库内双边滤波，法向由输入坐标估计，不读真值法向。"
        "它不能代替 CGAL Jet 或 IPOL 的比较结论。"
    ),
}


class ProtocolError(ValueError):
    """主协议拒绝这份输入。不产生质量结论。"""


def _sha256_points(P: np.ndarray) -> str:
    arr = np.ascontiguousarray(P, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _config_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _noise_record(model, scale: float, clean: np.ndarray, noisy: np.ndarray) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "name": model.name,
        "assumption": model.assumption_text(),
        "n2n_compatible": bool(model.n2n_compatible),
        "sigma_unit": "absolute_coordinate_length",
        "bbox_half_width": float(scale),
        "clean_sha256": _sha256_points(clean),
        "noisy_sha256": _sha256_points(noisy),
    }
    if hasattr(model, "sigma"):
        rec["sigma"] = float(model.sigma)
        rec["sigma_over_bbox"] = float(model.sigma) / max(float(scale), 1e-12)
    if hasattr(model, "sigma_n"):
        rec["sigma_n"] = float(model.sigma_n)
        rec["sigma_t"] = float(model.sigma_t)
    aligned = (clean.shape == noisy.shape
               and bool(getattr(model, "preserves_index", True)))
    rec["index_aligned"] = aligned
    rec["n_noisy"] = int(len(noisy))
    if aligned:
        rec["displacement_rms"] = displacement_rms(clean, noisy)
    else:
        rec["displacement_rms"] = None
    return rec


def prepare_observation(shape: str, n: int, noise: str, seed: int, dense_mult: int = 4):
    """采样、核对解析曲面，再加噪。返回真值只给评分，不给求解器。"""
    if shape not in VERIFIED_SHAPES:
        raise ProtocolError(
            f"{shape} 不在已验证几何 {list(VERIFIED_SHAPES)} 里。"
            "superquadric 的采样含内部体积；bumpy 没有解析距离。"
        )
    P_ref, N_ref, _, scale = make_shape(shape, n, seed)
    dist = surface_distance(shape, P_ref)
    if float(np.max(dist)) > 1e-6:
        raise ProtocolError(
            f"{shape} 的干净样本离开解析曲面，max={float(np.max(dist)):.3e}。"
            "测量路径未验证，不跑求解器。"
        )
    model = make_noise(noise)
    rng = np.random.default_rng(seed + 1)
    Pn = model.apply(P_ref, N_ref, rng, _NN(P_ref))
    P_dense, _, _, _ = make_shape(shape, n=int(len(P_ref) * dense_mult), seed=seed + 991)
    return {
        "P_ref": P_ref,
        "N_ref": N_ref,
        "Pn": Pn,
        "P_dense": P_dense,
        "scale": float(scale),
        "model": model,
        "noise_seed": seed + 1,
        "noise_record": _noise_record(model, float(scale), P_ref, Pn),
    }


def run_main_protocol(shape: str = "sphere", n: int = 2000, noise: str = "gaussian",
                      seed: int = 7, solver_names: list[str] | None = None,
                      solver_kwargs: dict | None = None, dense_mult: int = 4,
                      experiment_id: str | None = None,
                      prereg_path: str | None = None,
                      solver_overrides: dict[str, Callable] | None = None,
                      verbose: bool = True) -> dict[str, Any]:
    """跑一格主协议并返回 schema v2 文档。不写历史实验编号。"""
    from .prereg_lock import PreregLockError, prereg_snapshot, resolve_run
    solver_names = list(solver_names or ["none", "plane", "xyz_bilateral"])
    try:
        prereg_bytes = prereg_snapshot(prereg_path)
        experiment_id = resolve_run(
            prereg_path, shape=shape, n=n, noise=noise, seed=seed,
            solvers=solver_names, experiment_id=experiment_id, dense_mult=dense_mult,
            solver_kwargs=solver_kwargs, prereg_bytes=prereg_bytes, allow_main_matrix=True,
        )
    except PreregLockError as exc:
        raise ProtocolError(str(exc)) from exc
    if not experiment_id:
        experiment_id = "exp-pfdenoise-007"
    if experiment_id == "exp-pfdenoise-023" or experiment_id.startswith("exp-pfdenoise-023/"):
        raise ProtocolError("023 独立确认尚未接入对象证据与执行器，不能通过主协议运行")
    if any(experiment_id == historical or experiment_id.startswith(historical + "/")
           for historical in HISTORICAL_EXPERIMENT_IDS):
        raise ProtocolError(
            f"{experiment_id} 是历史归档。主协议不能写回这些编号。"
        )
    solver_kwargs = solver_kwargs or {}
    obs = prepare_observation(shape, n, noise, seed, dense_mult)
    Pn = obs["Pn"]
    rows = []
    for name in solver_names:
        if solver_overrides and name in solver_overrides:
            fn = solver_overrides[name]
        else:
            fn = get_solver(name)
        kw = solver_kwargs.get(name, {})
        t0 = time.perf_counter()
        try:
            normals = estimate_normals(Pn)
            out = fn(Pn, normals, **kw)
            P_est = out[0] if isinstance(out, tuple) else out
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "shape": shape,
                "noise": noise,
                "solver": name,
                "normal_source": "estimated",
                "error": f"{type(exc).__name__}: {exc}",
            })
            if verbose:
                print(f"  {name:<18} FAILED: {exc}")
            continue
        dt_s = time.perf_counter() - t0
        metrics = evaluate(
            P_est, obs["P_ref"], obs["N_ref"], ref_dense=obs["P_dense"],
            surface=lambda Q, shape=shape: surface_distance(shape, Q),
        )
        metrics.update(
            shape=shape, noise=noise, solver=name, seconds=dt_s,
            n_out=len(P_est), normal_source="estimated",
        )
        if shape == "bilayer":
            layer = np.where(obs["P_ref"][:, 2] > 0, 1, -1)
            metrics["cross_layer_rate"] = cross_layer_rate(P_est, Pn, layer)
            index_aligned = (
                name in _INDEX_ALIGNED
                and not (solver_overrides and name in solver_overrides)
                and len(P_est) == len(layer)
                and bool(obs["noise_record"].get("index_aligned"))
            )
            metrics["index_aligned"] = index_aligned
            if index_aligned:
                nearest_layer = np.where(P_est[:, 2] >= 0, 1, -1)
                metrics["source_layer_cross_rate"] = float(np.mean(nearest_layer != layer))
                metrics["source_layer_p2s"] = float(source_layer_distance(P_est, layer).mean())
        rows.append(metrics)
        if verbose:
            print(f"  {name:<18} P2S={metrics['p2s']:.4f}  CD={metrics['chamfer']:.4f}  "
                  f"({dt_s:.2f}s，含法向估计)")
    payload = {
        "protocol": PROTOCOL,
        "shape": shape,
        "n": int(n),
        "noise": noise,
        "seed": int(seed),
        "noise_seed": obs["noise_seed"],
        "dense_mult": int(dense_mult),
        "solvers": solver_names,
        "solver_kwargs": solver_kwargs,
        "normal_source": "estimated",
        "distance": "analytic_unsigned",
    }
    doc = build_exchange(
        rows, shape=shape, n=n, noise=noise, seed=seed, solvers=solver_names,
        dense_mult=dense_mult, experiment_id=experiment_id,
        prereg_path=prereg_path, schema=SCHEMA_V2, prereg_bytes=prereg_bytes,
    )
    doc["protocol"] = PROTOCOL
    doc["config"].update({
        "protocol": PROTOCOL,
        "normal_source": "estimated",
        "noise_seed": obs["noise_seed"],
        "distance": "analytic_unsigned",
        "solver_kwargs": solver_kwargs,
        "config_sha256": _config_sha256(payload),
    })
    doc["noise_record"] = obs["noise_record"]
    if "ipol_bilateral" in solver_names:
        doc["external_baseline"] = ipol_status()
    else:
        doc["external_baseline"] = dict(EXTERNAL_BASELINE)
    doc["limitations"] = list(doc["limitations"]) + [
        "求解器收到的法向由带噪坐标估计，计时包含这次估计。真值法向只用于评分。",
        "p2s 是无符号解析距离。p2c 是点到密集采样的距离，不是点到三角形。",
        "res_floor = h/2 不是 p2s 的误差下界。",
        "gaussian 的 sigma 是坐标绝对长度。sigma_over_bbox 只是事后比值。",
        "aniso 仍是空间相关切向场。独立各向异性要用 aniso_indep。",
        str(doc["external_baseline"].get("limitation")
            or doc["external_baseline"].get("sample_check")
            or ""),
        "这一格只检查测量路径，不是候选算子的确认实验。",
    ]
    validate_exchange(doc)
    return doc
