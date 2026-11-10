"""把 run_benchmark 的行导出成 FieldMate 可核验的结果文件。

契约版本：pfdenoise.fieldmate.results/1
FieldMate 的 verify 只读 rows / created / noise / res_floor。
其余字段是追溯信息，核验器忽略，但不得删掉。

失败行只保留 error，不补 0。
radius_drift 是平均半径的百分比，不是体积。
res_floor 是体素半格长度，只和 Chamfer、P2M、Hausdorff、thickness 同一量纲。
"""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .noise import make_noise

SCHEMA = "pfdenoise.fieldmate.results/1"
SCHEMA_V2 = "pfdenoise.fieldmate.results/2"
ACCEPTED_SCHEMAS = frozenset({SCHEMA, SCHEMA_V2})

METRIC_UNITS = {
    "chamfer": "length",
    "p2s": "analytic_unsigned_length",
    "p2s_p95": "analytic_unsigned_length",
    "source_layer_p2s": "analytic_unsigned_length",
    "source_layer_cross_rate": "fraction",
    "cross_layer_rate": "fraction",
    "p2c": "point_to_cloud_length",
    "p2c_p95": "point_to_cloud_length",
    "p2m": "point_to_cloud_length",
    "p2m_p95": "point_to_cloud_length",
    "hausdorff": "length",
    "thickness": "length",
    "normal_err": "degree",
    "radius_drift": "percent_of_mean_radius",
    "volume_drift": "percent",
    "res_floor": "length_half_voxel",
    "seconds": "second",
}

_LENGTH_METRICS = ("chamfer", "p2m", "p2m_p95", "hausdorff", "thickness")


class ExchangeError(ValueError):
    """结果文件不符合当前契约。调用方不得据此宣称假设成立。"""


def _git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=False, capture_output=True, text=True,
        )

    rev = run("rev-parse", "HEAD")
    if rev.returncode != 0:
        err = (rev.stderr or rev.stdout or "git unavailable").strip()
        return {"available": False, "error": err}
    status = run("status", "--porcelain")
    lines = [ln for ln in (status.stdout or "").splitlines() if ln.strip()]
    return {
        "available": True,
        "commit": rev.stdout.strip(),
        "dirty": bool(lines),
        "porcelain": lines,
    }


def _dependency_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pfdenoise": __version__,
        "scipy": None,
        "volume_drift_source": "radius_drift_proxy",
    }
    try:
        import scipy
    except ImportError:
        return state
    state["scipy"] = getattr(scipy, "__version__", "unknown")
    state["volume_drift_source"] = "convex_hull"
    return state


def provenance() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    info = _dependency_state()
    info["git"] = _git_state(root)
    return info


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (float, np.floating)):
        return math.isfinite(float(value))
    return False


def _jsonify(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _prereg_record(path: str | Path | None, raw: bytes | None = None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if raw is None:
        raw = p.read_bytes()
    return {
        "path": str(p),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }


def _shared_res_floor(rows: list[dict[str, Any]]) -> float | None:
    floors = []
    for row in rows:
        if "error" in row or "res_floor" not in row:
            continue
        floors.append(float(row["res_floor"]))
    if not floors:
        return None
    if max(floors) - min(floors) > 1e-12:
        return None
    return floors[0]


def build_exchange(rows: list[dict[str, Any]], *, shape: str, n: int,
                   noise: str, seed: int, solvers: list[str],
                   dense_mult: int = 4, prereg_path: str | Path | None = None,
                   experiment_id: str | None = None, created: str | None = None,
                   provenance_info: dict[str, Any] | None = None,
                   schema: str = SCHEMA, prereg_bytes: bytes | None = None) -> dict[str, Any]:
    """把基准行包成一份可追溯、可被 FieldMate 直接读取的结果。"""
    model = make_noise(noise)
    info = provenance_info if provenance_info is not None else provenance()
    clean_rows = [_jsonify(dict(row)) for row in rows]
    limitations = [
        "radius_drift 是平均半径的百分比，不是体积。",
        "res_floor = h/2，单位是长度，只适用于 "
        + ", ".join(_LENGTH_METRICS) + "。",
        "无标签一致性不是质量指标，本文件不包含该协议。",
        "单次种子不能外推到其他噪声或分辨率。",
    ]
    if info.get("volume_drift_source") != "convex_hull":
        limitations.append(
            "当前环境没有 SciPy，volume_drift 退回 radius_drift，不能称作凸包体积。"
        )
    floors = [r["res_floor"] for r in clean_rows
              if "error" not in r and "res_floor" in r]
    if len(floors) > 1 and _shared_res_floor(clean_rows) is None:
        limitations.append("体素求解器的 res_floor 不一致，顶层留空，请看各行。")
    git = info.get("git") or {}
    if git.get("dirty"):
        limitations.append("pfdenoise 工作树不干净，结果只对应当时的工作区。")
    stamp = created or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if schema not in ACCEPTED_SCHEMAS:
        raise ExchangeError(
            f"不兼容的结果 schema {schema!r}，需要 {sorted(ACCEPTED_SCHEMAS)}。"
            "未核验，不会给出 SUPPORTED。"
        )
    doc = {
        "schema": schema,
        "experiment_id": experiment_id or f"{shape}-{noise}-n{n}-seed{seed}",
        "created": stamp,
        "prereg": _prereg_record(prereg_path, prereg_bytes),
        "provenance": info,
        "config": {
            "shape": shape,
            "n": int(n),
            "noise": noise,
            "noise_assumption": model.assumption_text(),
            "n2n_compatible": bool(model.n2n_compatible),
            "seed": int(seed),
            "dense_mult": int(dense_mult),
            "solvers": list(solvers),
        },
        "metric_units": dict(METRIC_UNITS),
        "noise": f"{noise} ({model.assumption_text()})",
        "res_floor": _shared_res_floor(clean_rows),
        "rows": clean_rows,
        "limitations": limitations,
    }
    return doc


def validate_exchange(doc: dict[str, Any]) -> None:
    """结构不合法就拒绝。不产生任何 supported 判定。"""
    if not isinstance(doc, dict):
        raise ExchangeError("结果不是 JSON 对象")
    if doc.get("schema") not in ACCEPTED_SCHEMAS:
        raise ExchangeError(
            f"不兼容的结果 schema {doc.get('schema')!r}，"
            f"需要 {sorted(ACCEPTED_SCHEMAS)}。"
            "未核验，不会给出 SUPPORTED。"
        )
    if not isinstance(doc.get("created"), str) or not doc["created"]:
        raise ExchangeError("缺少 created")
    config = doc.get("config")
    if not isinstance(config, dict):
        raise ExchangeError("缺少 config")
    for key in ("shape", "n", "noise", "seed", "solvers"):
        if key not in config:
            raise ExchangeError(f"config 缺少 {key}")
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ExchangeError("rows 必须是非空列表")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("solver"):
            raise ExchangeError(f"rows[{i}] 缺少 solver")
        if "error" in row:
            err = row.get("error")
            if not isinstance(err, str) or not err.strip():
                raise ExchangeError(f"rows[{i}] 的失败原因是空的")
            leaked = [k for k in ("chamfer", "radius_drift", "hausdorff") if k in row]
            if leaked:
                raise ExchangeError(
                    f"rows[{i}] 同时有 error 和 {leaked}，拒绝把失败写成数值"
                )
            continue
        numeric = [k for k, v in row.items() if _finite_number(v) and k != "n_out"]
        if not numeric:
            raise ExchangeError(f"rows[{i}] 既没有 error，也没有有限数值指标")
    if doc.get("schema") == SCHEMA_V2:
        _validate_v2(doc)


def _validate_v2(doc: dict[str, Any]) -> None:
    """v2 是主协议。缺解析距离或仍在用真值法向，就拒绝。"""
    from .protocol import HISTORICAL_EXPERIMENT_IDS

    if doc.get("experiment_id") in HISTORICAL_EXPERIMENT_IDS:
        raise ExchangeError(
            f"{doc.get('experiment_id')} 是历史归档，不能用 schema v2 回填。"
        )
    config = doc["config"]
    if config.get("normal_source") != "estimated":
        raise ExchangeError("schema v2 要求 config.normal_source = estimated")
    if not isinstance(config.get("config_sha256"), str) or len(config["config_sha256"]) != 64:
        raise ExchangeError("schema v2 缺少 config_sha256")
    record = doc.get("noise_record")
    if not isinstance(record, dict) or "displacement_rms" not in record:
        raise ExchangeError("schema v2 缺少实测 displacement_rms")
    for i, row in enumerate(doc["rows"]):
        if "error" in row:
            continue
        if row.get("normal_source") != "estimated":
            raise ExchangeError(f"rows[{i}] 的法向来源不是 estimated")
        if "p2s" not in row:
            raise ExchangeError(f"rows[{i}] 缺少解析距离 p2s")
