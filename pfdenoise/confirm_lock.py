"""固定二次拟合的独立确认锁。

规则以预注册为准。开发用过的解析几何不能充当主名单。
名单不足、网格距离未验证，或候选参数与代码里的冻结值不一致时，拒绝运行。
拒绝发生在采样之前，不写结果文件。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .quadric import FROZEN_ALPHA, FROZEN_K

_RELATIVE_FLOOR = 1e-12

# Fields registered in exp-pfdenoise-023. Object evidence is separate.
_FROZEN_023 = {'id': 'exp-pfdenoise-023',
 'candidate': {'solver': 'fixed_quadric',
               'model': 'quadric',
               'k': 48,
               'alpha': 1.0,
               'strength': 1.0,
               'q_max': None,
               'gate': False},
 'development_shapes': ['sphere', 'torus', 'plane', 'bilayer', 'superquadric', 'bumpy'],
 'development_seeds': [0, 1, 2, 7, 17, 101, 202, 303, 707, 808, 909],
 'guardrails': {'plane_degradation': {'shape': 'plane',
                                      'metric': 'p2s',
                                      'versus_plane_fit': '(p2s(fixed_quadric)'
                                                          ' - p2s(fixed_plane)) '
                                                          '/ p2s(fixed_plane)',
                                      'versus_input': '(p2s(fixed_quadric) - p2s(none)) / '
                                                      'p2s(none)',
                                      'max_mean_relative': 0.02,
                                      'noises': ['gaussian', 'gaussian_hi'],
                                      'n': [2000, 10000],
                                      'seeds': [1009, 1013, 1021],
                                      'solvers': ['none', 'fixed_plane', 'fixed_quadric']},
                'bilayer_cross': {'shape': 'bilayer',
                                  'metric': 'source_layer_cross_rate',
                                  'comparison': 'source_layer_cross_rate(fixed_quadric) - '
                                                'source_layer_cross_rate(none)',
                                  'max_mean_increase': 0.02,
                                  'noises': ['gaussian', 'gaussian_hi'],
                                  'n': [2000, 10000],
                                  'seeds': [1009, 1013, 1021],
                                  'solvers': ['none', 'fixed_quadric']}},
 'primary': {'population': 'smooth_single_layer',
             'metric': 'p2s',
             'baseline': 'none',
             'improvement': '1 - p2s(fixed_quadric) / p2s(none)',
             'aggregate': 'median_over_objects',
             'bootstrap': {'unit': 'object', 'draws': 5000, 'seed': 23,
                           'lower_percentile': 2.5},
             'pass': {'median_improvement_min': 0.05, 'lower_bound_gt': 0.0},
             'noises': ['gaussian', 'gaussian_hi'],
             'n': [2000, 10000],
             'seeds': [4001, 4003, 4007],
             'min_objects': 20}}



class ConfirmRefused(RuntimeError):
    """确认不能开始。调用方不得补跑或补写结果。"""


def load_protocol(path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ConfirmRefused("确认预注册不是 JSON 对象")
    if doc.get("id") != "exp-pfdenoise-023":
        raise ConfirmRefused("这份文件不是固定二次拟合的确认协议 exp-pfdenoise-023")
    return doc


def refusal_reasons(doc: dict[str, Any]) -> list[str]:
    """返回阻止运行的原因；对象与测量证据尚未接入时始终拒绝。"""
    reasons: list[str] = []
    if not isinstance(doc, dict):
        return ["确认协议必须是对象"]
    primary_doc = doc.get("primary")
    if not isinstance(primary_doc, dict):
        return ["primary 必须是对象"]
    current = {key: doc.get(key) for key in _FROZEN_023 if key != "primary"}
    current["primary"] = {key: primary_doc.get(key) for key in _FROZEN_023["primary"]}
    if json.dumps(current, sort_keys=True, ensure_ascii=False) != json.dumps(
            _FROZEN_023, sort_keys=True, ensure_ascii=False):
        return ["确认协议冻结字段不匹配，至少需要 20 个独立对象且不得变更冻结条件"]
    # A list of names and a boolean cannot prove provenance, object-level
    # independence, or that a distance-validation attachment matches the code
    # and data being used.  Remain closed until those checks are implemented;
    # never remove this guard merely because a caller supplies a true flag.
    reasons.append("对象来源、开发对象排除及网格距离验证附件尚未接入内容绑定核验")
    candidate = doc.get("candidate") or {}
    if candidate.get("solver") != "fixed_quadric" or candidate.get("gate") is not False:
        reasons.append("候选只能是不带稳定性筛选的 fixed_quadric")
    if candidate.get("q_max") is not None:
        reasons.append("确认协议不接受筛选阈值 q_max")
    if candidate.get("k") != FROZEN_K or candidate.get("alpha") != FROZEN_ALPHA:
        reasons.append(
            f"候选参数与代码冻结值不一致：协议 k={candidate.get('k')}"
            f" alpha={candidate.get('alpha')}，"
            f"代码 k={FROZEN_K} alpha={FROZEN_ALPHA}"
        )
    if float(candidate.get("strength", -1)) != 1.0:
        reasons.append("确认强度固定为 1")

    primary = doc.get("primary") or {}
    if primary.get("population") != "smooth_single_layer":
        reasons.append("主主张只能是平滑单层曲面")
    if primary.get("baseline") != "none" or primary.get("metric") != "p2s":
        reasons.append("主指标必须是相对不做处理的解析或网格点到面距离")
    objects = primary.get("objects")
    if not isinstance(objects, list):
        reasons.append("主名单不是列表")
        objects = []
    minimum = primary.get("min_objects")
    if type(minimum) is not int or minimum < 20:
        reasons.append("确认至少需要 20 个独立对象")
        minimum = 20
    if len(objects) < minimum:
        reasons.append(f"主名单只有 {len(objects)} 个对象，确认至少需要 {minimum} 个")
    if primary.get("mesh_distance_verified") is not True:
        reasons.append("网格点到三角形距离尚未单独验证，确认不能开跑")

    excluded = set(doc.get("development_shapes") or [])
    used_seeds = set(doc.get("development_seeds") or [])
    seen: set[str] = set()
    for item in objects:
        if not isinstance(item, dict):
            reasons.append("主名单里有无法识别的对象")
            continue
        name = str(item.get("id") or "")
        shape = str(item.get("shape") or "")
        if not name or name in seen:
            reasons.append("主名单缺少对象编号，或编号重复")
        seen.add(name)
        if shape in excluded:
            reasons.append(f"{name} 使用了开发几何 {shape}，不能进入主名单")
        if item.get("distance") == "mesh" and primary.get("mesh_distance_verified") is not True:
            reasons.append(f"{name} 的网格距离还没有验证记录")
        if item.get("distance") not in ("mesh", "analytic"):
            reasons.append(f"{name} 没有声明 analytic 或 mesh 距离")
    for seed in list(primary.get("seeds") or []):
        if int(seed) in used_seeds:
            reasons.append(f"主条件种子 {seed} 已经用于开发或早先确认")
    for guard in (doc.get("guardrails") or {}).values():
        if not isinstance(guard, dict):
            continue
        for seed in guard.get("seeds") or []:
            if int(seed) in used_seeds:
                reasons.append(f"护栏种子 {seed} 已经用于开发或早先确认")
    guards = doc.get("guardrails") or {}
    if "plane_degradation" not in guards or "bilayer_cross" not in guards:
        reasons.append("平面退化和薄双层跨层率都必须留在验收护栏里")
    return reasons


def refuse_to_run(doc: dict[str, Any]) -> None:
    reasons = refusal_reasons(doc)
    if reasons:
        raise ConfirmRefused("；".join(reasons) + "。不采样，不写结果。")


def _design_keys(spec: dict[str, Any]) -> list[tuple[int, str, int]]:
    keys = []
    for n in spec["n"]:
        for noise in spec["noises"]:
            for seed in spec["seeds"]:
                keys.append((int(n), str(noise), int(seed)))
    return keys


def _relative_increase(numerator: float, denominator: float) -> float | None:
    if denominator <= _RELATIVE_FLOOR:
        return None
    return (numerator - denominator) / denominator


def _object_gains(doc: dict[str, Any], rows: list[dict[str, Any]]) -> list[float] | None:
    primary = doc["primary"]
    wanted = _design_keys(primary)
    gains = []
    for obj in primary["objects"]:
        matched = [
            row for row in rows
            if row.get("object") == obj["id"] and row.get("role") == "primary"
        ]
        found = {(int(row["n"]), str(row["noise"]), int(row["seed"])): row for row in matched}
        if set(found) != set(wanted):
            return None
        pieces = []
        for key in wanted:
            row = found[key]
            degradation = _relative_increase(
                float(row["p2s_fixed_quadric"]), float(row["p2s_none"]))
            if degradation is None:
                return None
            pieces.append(-degradation)
        gains.append(float(np.mean(pieces)))
    return gains


def _bootstrap_lower(values: list[float], doc: dict[str, Any]) -> float:
    spec = doc["primary"]["bootstrap"]
    rng = np.random.default_rng(int(spec["seed"]))
    sample = np.asarray(values, dtype=np.float64)
    draws = int(spec["draws"])
    picked = rng.integers(0, len(sample), size=(draws, len(sample)))
    stats = np.median(sample[picked], axis=1)
    return float(np.percentile(stats, float(spec["lower_percentile"])))


def _guard_rows(rows: list[dict[str, Any]], name: str,
                spec: dict[str, Any]) -> dict[tuple, dict[str, Any]] | None:
    found = {}
    for row in rows:
        if row.get("role") != name:
            continue
        key = (int(row["n"]), str(row["noise"]), int(row["seed"]))
        found[key] = row
    if set(found) != set(_design_keys(spec)):
        return None
    return found


def judge(doc: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按已冻结的阈值给出三项判定。缺格不能算通过。"""
    refuse_to_run(doc)
    return _judge_statistics(doc, rows)


def _judge_statistics(doc: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """内部统计计算；未核验协议或证据，输出不得作为确认结果。"""
    seen = set()
    roles = {"primary", "plane_degradation", "bilayer_cross"}
    for row in rows:
        if not isinstance(row, dict) or row.get("role") not in roles or "error" in row:
            raise ConfirmRefused("结果行无效或包含失败标记")
        role = row["role"]
        key = (role, row.get("object") if role == "primary" else None,
               row.get("n"), row.get("noise"), row.get("seed"))
        if key in seen:
            raise ConfirmRefused("结果包含重复工况")
        seen.add(key)
        fields = (["p2s_none", "p2s_fixed_quadric"] if role == "primary" else
                  ["p2s_none", "p2s_fixed_plane", "p2s_fixed_quadric"]
                  if role == "plane_degradation" else ["cross_none", "cross_fixed_quadric"])
        for field in fields:
            value = row.get(field)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or value < 0
                    or (field.startswith("cross_") and value > 1)):
                raise ConfirmRefused(f"结果指标无效: {field}")
        if role == "primary" and row.get("object") not in {
                o["id"] for o in doc["primary"]["objects"]}:
            raise ConfirmRefused("结果包含未注册对象")
        spec = doc["primary"] if role == "primary" else doc["guardrails"][role]
        if (row.get("n"), row.get("noise"), row.get("seed")) not in _design_keys(spec):
            raise ConfirmRefused("结果包含未注册工况")
    primary_spec = doc["primary"]["pass"]
    gains = _object_gains(doc, rows) if doc["primary"]["objects"] else None
    if not gains:
        primary = {"pass": False, "reason": "主名单没有完整工况"}
    else:
        median = float(np.median(gains))
        lower = _bootstrap_lower(gains, doc)
        primary = {
            "pass": bool(median >= float(primary_spec["median_improvement_min"])
                         and lower > float(primary_spec["lower_bound_gt"])),
            "median": median,
            "lower": lower,
            "n_objects": len(gains),
        }

    plane_spec = doc["guardrails"]["plane_degradation"]
    plane_rows = _guard_rows(rows, "plane_degradation", plane_spec)
    plane_limit = float(plane_spec["max_mean_relative"])
    if plane_rows is None:
        plane = {"pass": False, "reason": "平面护栏缺格"}
    else:
        versus_plane = []
        versus_input = []
        for row in plane_rows.values():
            versus_plane.append(_relative_increase(
                float(row["p2s_fixed_quadric"]), float(row["p2s_fixed_plane"])))
            versus_input.append(_relative_increase(
                float(row["p2s_fixed_quadric"]), float(row["p2s_none"])))
        if any(item is None for item in versus_plane + versus_input):
            plane = {"pass": False, "reason": "平面参照距离接近零，相对退化无法计算"}
        else:
            mean_plane = float(np.mean(versus_plane))
            mean_input = float(np.mean(versus_input))
            plane = {
                "pass": bool(mean_plane <= plane_limit and mean_input <= plane_limit),
                "mean_relative_vs_plane": mean_plane,
                "mean_relative_vs_input": mean_input,
            }

    layer_spec = doc["guardrails"]["bilayer_cross"]
    layer_rows = _guard_rows(rows, "bilayer_cross", layer_spec)
    layer_limit = float(layer_spec["max_mean_increase"])
    if layer_rows is None:
        layer = {"pass": False, "reason": "薄双层护栏缺格"}
    else:
        delta = [
            float(row["cross_fixed_quadric"]) - float(row["cross_none"])
            for row in layer_rows.values()
        ]
        mean_delta = float(np.mean(delta))
        layer = {"pass": bool(mean_delta <= layer_limit), "mean_increase": mean_delta}

    return {
        "primary": primary,
        "plane_degradation": plane,
        "bilayer_cross": layer,
        "accepted": bool(primary["pass"] and plane["pass"] and layer["pass"]),
    }
