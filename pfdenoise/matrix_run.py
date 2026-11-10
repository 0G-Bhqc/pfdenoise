"""按预注册里的 matrix 逐格跑基准，再汇总核验。

条件只来自预注册。调用方不能在命令行临时改噪声或种子。
每一格单独留下结果。汇总只计数，不把多数格合成一条新的支持结论。
求解器失败写成 error，不补 0。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from .benchmark import run_benchmark
from .exchange import build_exchange, validate_exchange
from .noise import NOISE_MODELS
from .shapes import SHAPES
from .solvers import SOLVERS

VERDICT_NAMES = ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "UNTESTED")
_METRIC_KEYS = ("chamfer", "radius_drift")


class MatrixSpecError(ValueError):
    """预注册矩阵不完整。此时不跑实验，也不产生判定。"""


def parse_matrix(prereg: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(prereg, dict):
        raise MatrixSpecError("预注册不是 JSON 对象")
    spec = prereg.get("matrix")
    if not isinstance(spec, dict):
        raise MatrixSpecError("预注册缺少 matrix，拒绝临时拼实验条件")
    missing = [key for key in ("shape", "n", "noises", "seeds", "solvers")
               if key not in spec]
    if missing:
        raise MatrixSpecError(f"matrix 缺少 {missing}")
    noises = [str(item) for item in spec["noises"]]
    seeds = [int(item) for item in spec["seeds"]]
    solvers = [str(item) for item in spec["solvers"]]
    if len(noises) < 2 or len(set(noises)) != len(noises):
        raise MatrixSpecError("matrix.noises 至少两种，且不能重复")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise MatrixSpecError("matrix.seeds 至少两个，且不能重复")
    if not solvers or len(set(solvers)) != len(solvers):
        raise MatrixSpecError("matrix.solvers 不能为空，也不能重复")
    unknown_noise = [name for name in noises if name not in NOISE_MODELS]
    if unknown_noise:
        raise MatrixSpecError(f"未知噪声 {unknown_noise}")
    unknown_solver = [name for name in solvers if name not in SOLVERS]
    if unknown_solver:
        raise MatrixSpecError(f"未知求解器 {unknown_solver}")
    shape = str(spec["shape"])
    if shape not in SHAPES:
        raise MatrixSpecError(f"未知曲面 {shape!r}")
    n = int(spec["n"])
    if n < 1:
        raise MatrixSpecError("matrix.n 必须是正整数")
    study = str(prereg.get("id") or "").strip()
    if not study:
        raise MatrixSpecError("预注册缺少 id")
    return {
        "experiment_id": study,
        "shape": shape,
        "n": n,
        "dense_mult": int(spec.get("dense_mult", 4)),
        "noises": noises,
        "seeds": seeds,
        "solvers": solvers,
    }


def iter_cells(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """噪声在外、种子在内，顺序与预注册列表一致。"""
    cells = []
    for noise in spec["noises"]:
        for seed in spec["seeds"]:
            cells.append({
                "noise": noise,
                "seed": seed,
                "experiment_id": f"{spec['experiment_id']}/{noise}/seed-{seed}",
            })
    return cells


def _failed_rows(solvers: list[str], exc: BaseException) -> list[dict[str, str]]:
    message = f"{type(exc).__name__}: {exc}"
    return [{"solver": name, "error": message} for name in solvers]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def _metric_map(rows: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    found: dict[str, float | None] = {}
    for row in rows:
        solver = str(row.get("solver"))
        if "error" in row or key not in row:
            found[solver] = None
            continue
        found[solver] = float(row[key])
    return found


def _cell_record(cell: dict[str, Any], results: dict[str, Any],
                 verdict: dict[str, Any] | None, verify_exit: int | None,
                 verify_error: str | None) -> dict[str, Any]:
    rows = results.get("rows") or []
    failures = [
        {"solver": row.get("solver"), "error": row.get("error")}
        for row in rows if isinstance(row, dict) and "error" in row
    ]
    hypotheses = []
    if isinstance(verdict, dict):
        for item in verdict.get("hypotheses") or []:
            if not isinstance(item, dict):
                continue
            hypotheses.append({
                "id": item.get("id"),
                "verdict": item.get("verdict"),
                "observed": item.get("observed") or "",
            })
    return {
        "noise": cell["noise"],
        "seed": cell["seed"],
        "experiment_id": cell["experiment_id"],
        "res_floor": results.get("res_floor"),
        "failures": failures,
        "metrics": {key: _metric_map(rows, key) for key in _METRIC_KEYS},
        "backfilled": None if verdict is None else bool(verdict.get("backfilled")),
        "hypotheses": hypotheses,
        "verify_exit": verify_exit,
        "verify_error": verify_error,
    }


def summarize(study_id: str, prereg_sha256: str,
              cells: list[dict[str, Any]]) -> dict[str, Any]:
    """分格计数。调用方不得把计数最多的判定写成整体 SUPPORTED。"""
    order: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for cell in cells:
        for item in cell.get("hypotheses") or []:
            hid = str(item.get("id"))
            if hid not in counts:
                order.append(hid)
                counts[hid] = {name: 0 for name in VERDICT_NAMES}
            verdict = item.get("verdict")
            if verdict not in counts[hid]:
                counts[hid][str(verdict)] = 0
            counts[hid][str(verdict)] += 1
    return {
        "experiment_id": study_id,
        "prereg_sha256": prereg_sha256,
        "cells": cells,
        "counts": {hid: counts[hid] for hid in order},
        "interpretation": (
            "每一格单独计数。多数格方向一致也不是一条新的合并假设，"
            "不能外推到矩阵以外的形状、点数或分辨率。"
        ),
    }


def verify_with_fieldmate(prereg: Path, results: Path, verdict: Path,
                          fieldmate_project: Path) -> tuple[int, str]:
    """退出码 0 和 5 都表示核验完成。5 是假设被推翻，不是命令崩溃。"""
    cmd = [
        "uv", "run", "--project", str(fieldmate_project),
        "python", "-m", "fieldmate", "verify",
        "--prereg", str(prereg),
        "--results", str(results),
        "--format", "json",
        "--out", str(verdict),
    ]
    proc = subprocess.run(
        cmd, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    log = ((proc.stderr or "") + (proc.stdout or "")).strip()
    return proc.returncode, log


def run_matrix(prereg_path: str | Path, out_dir: str | Path, *,
               benchmark: Callable[..., list[dict[str, Any]]] | None = None,
               verify: Callable[[Path, Path, Path], tuple[int, str]] | None = None,
               ) -> dict[str, Any]:
    prereg_path = Path(prereg_path)
    out_dir = Path(out_dir)
    raw = prereg_path.read_bytes()
    prereg = json.loads(raw.decode("utf-8"))
    spec = parse_matrix(prereg)
    run = benchmark or run_benchmark
    records = []
    for cell in iter_cells(spec):
        cell_dir = out_dir / cell["noise"] / f"seed-{cell['seed']}"
        try:
            rows = run(
                shape=spec["shape"], n=spec["n"], noise=cell["noise"],
                seed=cell["seed"], solver_names=spec["solvers"],
                solver_kwargs={name: {} for name in spec["solvers"]},
                dense_mult=spec["dense_mult"],
            )
        except Exception as exc:  # noqa: BLE001 — 格子失败要留下，不能中断矩阵
            rows = _failed_rows(spec["solvers"], exc)
        doc = build_exchange(
            rows, shape=spec["shape"], n=spec["n"], noise=cell["noise"],
            seed=cell["seed"], solvers=list(spec["solvers"]),
            dense_mult=spec["dense_mult"], prereg_path=prereg_path,
            prereg_bytes=raw,
            experiment_id=cell["experiment_id"],
        )
        validate_exchange(doc)
        results_path = cell_dir / "results.json"
        _write_json(results_path, doc)
        verdict_doc = None
        verify_exit = None
        verify_error = None
        if verify is not None:
            verdict_path = cell_dir / "verdict.json"
            verify_exit, log = verify(prereg_path, results_path, verdict_path)
            if verify_exit in (0, 5) and verdict_path.is_file():
                verdict_doc = json.loads(verdict_path.read_text(encoding="utf-8"))
            else:
                verify_error = log or f"fieldmate verify 退出码 {verify_exit}"
        records.append(_cell_record(cell, doc, verdict_doc, verify_exit, verify_error))
    summary = summarize(
        spec["experiment_id"], hashlib.sha256(raw).hexdigest(), records,
    )
    _write_json(out_dir / "summary.json", summary)
    return summary
