"""按预注册里的 matrix 逐格跑基准，再汇总核验。

条件只来自预注册。调用方不能在命令行临时改噪声或种子。
每一格单独留下结果。汇总只计数，不把多数格合成一条新的支持结论。
求解器失败写成 error，不补 0。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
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
    if (not isinstance(spec["noises"], list)
            or any(type(item) is not str or not item.strip() for item in spec["noises"])
            or not isinstance(spec["seeds"], list)
            or any(type(item) is not int or isinstance(item, bool) for item in spec["seeds"])
            or not isinstance(spec["solvers"], list)
            or any(type(item) is not str or not item.strip() for item in spec["solvers"])):
        raise MatrixSpecError("matrix.noises、seeds、solvers 必须使用非空字符串或整数列表")
    noises = list(spec["noises"])
    seeds = list(spec["seeds"])
    solvers = list(spec["solvers"])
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
    if type(spec["shape"]) is not str or not spec["shape"].strip():
        raise MatrixSpecError("matrix.shape 必须是非空字符串")
    shape = spec["shape"]
    if shape not in SHAPES:
        raise MatrixSpecError(f"未知曲面 {shape!r}")
    if type(spec["n"]) is not int or isinstance(spec["n"], bool):
        raise MatrixSpecError("matrix.n 必须是整数")
    n = spec["n"]
    if n < 1:
        raise MatrixSpecError("matrix.n 必须是正整数")
    study = str(prereg.get("id") or "").strip()
    if not study:
        raise MatrixSpecError("预注册缺少 id")
    result = {
        "experiment_id": study,
        "shape": shape,
        "n": n,
        "dense_mult": spec.get("dense_mult", 4),
        "noises": noises,
        "seeds": seeds,
        "solvers": solvers,
    }
    if (type(result["dense_mult"]) is not int or isinstance(result["dense_mult"], bool)
            or result["dense_mult"] < 1):
        raise MatrixSpecError("matrix.dense_mult 必须是正整数")
    protocol = spec.get("protocol", "legacy_oracle")
    if protocol not in ("legacy_oracle", "pfdenoise.main/1"):
        raise MatrixSpecError("未知矩阵协议")
    if protocol == "pfdenoise.main/1":
        from .protocol import HISTORICAL_EXPERIMENT_IDS
        from .shapes import VERIFIED_SHAPES
        if study in HISTORICAL_EXPERIMENT_IDS or shape not in VERIFIED_SHAPES:
            raise MatrixSpecError("主协议不接受历史编号或未经验证的几何")
        if (type(spec["n"]) is not int or type(spec.get("dense_mult", 4)) is not int
                or spec.get("dense_mult", 4) < 1
                or any(type(seed) is not int or seed < 0 for seed in spec["seeds"])
                or any(type(value) is not str for value in spec["noises"] + spec["solvers"])
                or type(spec["shape"]) is not str):
            raise MatrixSpecError("主协议矩阵的点数、密度和种子必须是整数")
        kwargs = spec.get("solver_kwargs", {})
        if not isinstance(kwargs, dict) or any(
                name not in solvers or not isinstance(value, dict)
                for name, value in kwargs.items()):
            raise MatrixSpecError("主协议矩阵 solver_kwargs 无效")
        result.update(protocol=protocol, solver_kwargs=kwargs)
    return result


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


def _validate_cell_binding(doc, cell, spec, prereg_hash):
    """Bind a completed exchange to its registered cell and solver list."""
    config = doc["config"]
    expected = {
        "shape": spec["shape"], "n": spec["n"], "noise": cell["noise"],
        "seed": cell["seed"], "dense_mult": spec["dense_mult"],
        "solvers": spec["solvers"],
    }
    if (doc.get("experiment_id") != cell["experiment_id"]
            or any(config.get(key) != value for key, value in expected.items())
            or not isinstance(doc.get("prereg"), dict)
            or doc["prereg"].get("sha256") != prereg_hash
            or [row.get("solver") for row in doc["rows"]] != spec["solvers"]):
        raise MatrixSpecError("结果与预注册工况或求解器不匹配")


def _failed_rows(solvers: list[str], exc: BaseException) -> list[dict[str, str]]:
    message = f"{type(exc).__name__}: {exc}"
    return [{"solver": name, "error": message} for name in solvers]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".matrix-", delete=False) as stream:
            name = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            os.unlink(name)


def _write_snapshot(path: Path, raw: bytes) -> None:
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".matrix-",
                                         delete=False) as stream:
            name = stream.name
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            os.unlink(name)


def _manifest(raw: bytes, spec: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    package = Path(__file__).resolve().parent
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(package.glob("*.py"))}
    return {"schema": "pfdenoise.matrix.manifest/1",
            "protocol": spec.get("protocol", "legacy_oracle"),
            "prereg_sha256": hashlib.sha256(raw).hexdigest(), "spec": spec,
            "source_sha256": files, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy_version}


@contextmanager
def _matrix_lock(out_dir: Path):
    try:
        import fcntl
    except ImportError as exc:
        raise MatrixSpecError("此平台没有文件锁，矩阵运行不可用") from exc
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".matrix.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MatrixSpecError("输出目录正被另一矩阵运行占用") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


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
        "metrics": {key: _metric_map(rows, key) for key in (
            _METRIC_KEYS + (("p2s",) if results.get("schema")
                            == "pfdenoise.fieldmate.results/2" else ())
        )},
        "backfilled": None if verdict is None else bool(verdict.get("backfilled")),
        "hypotheses": hypotheses,
        "verify_exit": verify_exit,
        "verify_error": verify_error,
    }


def summarize(study_id: str, prereg_sha256: str,
              cells: list[dict[str, Any]], *,
              expected_cells: int | None = None) -> dict[str, Any]:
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
        "expected_cells": expected_cells,
        "recorded_cells": len(cells),
        "all_cells_recorded": expected_cells is not None and len(cells) == expected_cells,
        "counts": {hid: counts[hid] for hid in order},
        "interpretation": (
            "每一格单独计数。多数格方向一致也不是一条新的合并假设，"
            "不能外推到矩阵以外的形状、点数或分辨率。"
        ),
    }


def verify_with_fieldmate(prereg: Path, results: Path, verdict: Path,
                          fieldmate_project: Path) -> tuple[int, str]:
    """退出码 0 和 5 都表示核验完成。5 是假设被推翻，不是命令崩溃。"""
    project = fieldmate_project.resolve()
    cmd = [
        "uv", "run", "--project", str(project),
        "python", "-m", "fieldmate", "verify",
        "--prereg", str(prereg.resolve()),
        "--results", str(results.resolve()),
        "--format", "json",
        "--strict",
        "--out", str(verdict.resolve()),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project)
    proc = subprocess.run(
        cmd, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace", cwd=str(project), env=env,
    )
    log = ((proc.stderr or "") + (proc.stdout or "")).strip()
    return proc.returncode, log


def _external_identity(spec: dict[str, Any], fieldmate_project: Path | None) -> dict[str, Any]:
    identity: dict[str, Any] = {}
    if fieldmate_project is not None:
        project = fieldmate_project.resolve()
        package = project / "fieldmate"
        if not package.is_dir() or not (project / "pyproject.toml").is_file():
            raise MatrixSpecError("FieldMate 项目缺少源码或 pyproject.toml")
        files = [path for path in package.rglob("*")
                 if path.is_file() and "__pycache__" not in path.parts
                 and path.suffix not in (".pyc", ".pyo")]
        files.append(project / "pyproject.toml")
        if (project / "uv.lock").is_file():
            files.append(project / "uv.lock")
        identity["fieldmate"] = {
            "project": str(project),
            "files": {str(path.relative_to(project)):
                      hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in sorted(files)},
        }
    if "ipol_bilateral" in spec["solvers"]:
        from .ipol_external import binary_path
        path = binary_path()
        identity["ipol_bilateral"] = (
            None if path is None else {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return identity


def run_matrix(prereg_path: str | Path, out_dir: str | Path, *,
               benchmark: Callable[..., list[dict[str, Any]]] | None = None,
               verify: Callable[[Path, Path, Path], tuple[int, str]] | None = None,
               fieldmate_project: str | Path | None = None,
               resume: bool = False, benchmark_id: str | None = None,
               retry_failed: bool = False) -> dict[str, Any]:
    prereg_path, out_dir = Path(prereg_path), Path(out_dir)
    raw = prereg_path.read_bytes()
    spec = parse_matrix(json.loads(raw.decode("utf-8")))
    if spec.get("protocol") == "pfdenoise.main/1" and benchmark is not None:
        raise MatrixSpecError("主协议矩阵不接受替换基准")
    if fieldmate_project is not None and verify is not None:
        raise MatrixSpecError("不能同时指定 FieldMate 项目和自定义核验器")
    project = Path(fieldmate_project) if fieldmate_project is not None else None
    if project is not None:
        def verify(prereg, results, verdict):
            return verify_with_fieldmate(prereg, results, verdict, project)
    if retry_failed and not resume:
        raise MatrixSpecError("重试失败格需要 --resume")
    if benchmark is not None and resume and not benchmark_id:
        raise MatrixSpecError("自定义 benchmark 恢复需要固定 benchmark_id")
    manifest = _manifest(raw, spec)
    manifest["benchmark"] = ("builtin" if benchmark is None else
                             {"custom_id": benchmark_id})
    identity = None
    if spec.get("protocol") == "pfdenoise.main/1":
        identity = _external_identity(spec, project)
        manifest["external_identity"] = identity
    with _matrix_lock(out_dir):
        manifest_path = out_dir / "manifest.json"
        if resume:
            if not manifest_path.is_file():
                raise MatrixSpecError("恢复需要已有 manifest")
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise MatrixSpecError("manifest 无效") from exc
            if existing != manifest:
                raise MatrixSpecError("manifest 不匹配：预注册、代码或环境已改变")
        else:
            if any(path.name != ".matrix.lock" for path in out_dir.iterdir()):
                raise MatrixSpecError("输出目录非空；禁止覆盖，请指定新目录或使用 --resume")
            _write_json(manifest_path, manifest)
        snapshot = out_dir / "prereg.snapshot.json"
        if resume:
            if not snapshot.exists():
                # No cell may exist before the initial snapshot is committed.
                if any(p.is_dir() for p in out_dir.iterdir()):
                    raise MatrixSpecError("预注册快照缺失且已存在结果目录")
                _write_snapshot(snapshot, raw)
            elif not snapshot.is_file() or snapshot.read_bytes() != raw:
                raise MatrixSpecError("预注册快照不匹配")
        else:
            _write_snapshot(snapshot, raw)
        return _run_cells(snapshot, out_dir, raw, spec, benchmark or run_benchmark,
                          verify, retry_failed, identity, project)


def _run_cells(prereg_path, out_dir, raw, spec, run, verify, retry_failed,
               identity, fieldmate_project):
    records = []
    cells = iter_cells(spec)
    prereg_hash = hashlib.sha256(raw).hexdigest()
    _write_json(out_dir / "summary.json", summarize(
        spec["experiment_id"], prereg_hash, records, expected_cells=len(cells)))
    for cell in cells:
        if identity is not None and _external_identity(spec, fieldmate_project) != identity:
            raise MatrixSpecError("外部程序或 FieldMate 身份在运行中改变")
        cell_dir = out_dir / cell["noise"] / f"seed-{cell['seed']}"
        results_path = cell_dir / "results.json"
        marker = cell_dir / "complete.json"
        if marker.exists():
            try:
                marker_doc = json.loads(marker.read_text(encoding="utf-8"))
                data = results_path.read_bytes()
                if marker_doc != {"sha256": hashlib.sha256(data).hexdigest()}:
                    raise ValueError("hash mismatch")
                doc = json.loads(data)
                validate_exchange(doc)
                _validate_cell_binding(doc, cell, spec, prereg_hash)
            except (OSError, ValueError, TypeError) as exc:
                raise MatrixSpecError(f"已完成格损坏: {cell_dir}") from exc
            if retry_failed and any("error" in row for row in doc["rows"]):
                archive_dir = out_dir / ".attempts" / cell["noise"] / f"seed-{cell['seed']}"
                archive_dir.mkdir(parents=True, exist_ok=True)
                os.replace(cell_dir, archive_dir / uuid.uuid4().hex)
                doc = None
        else:
            doc = None
        if doc is None:
            if spec.get("protocol") == "pfdenoise.main/1":
                from .protocol import run_main_protocol
                failure_path = cell_dir / "failure.json"
                if failure_path.exists():
                    os.replace(failure_path,
                               cell_dir / f"failure.previous.{uuid.uuid4().hex}.json")
                try:
                    doc = run_main_protocol(
                        shape=spec["shape"], n=spec["n"], noise=cell["noise"],
                        seed=cell["seed"], solver_names=spec["solvers"],
                        solver_kwargs=spec["solver_kwargs"], dense_mult=spec["dense_mult"],
                        experiment_id=cell["experiment_id"], prereg_path=str(prereg_path),
                        verbose=False,
                    )
                except Exception as exc:
                    _write_json(failure_path, {"experiment_id": cell["experiment_id"],
                                               "error": f"{type(exc).__name__}: {exc}"})
                    raise MatrixSpecError(f"主协议矩阵单元失败: {cell_dir}") from exc
            else:
                try:
                    rows = run(shape=spec["shape"], n=spec["n"], noise=cell["noise"],
                               seed=cell["seed"], solver_names=spec["solvers"],
                               solver_kwargs={name: {} for name in spec["solvers"]},
                               dense_mult=spec["dense_mult"])
                except Exception as exc:  # noqa: BLE001
                    rows = _failed_rows(spec["solvers"], exc)
                doc = build_exchange(rows, shape=spec["shape"], n=spec["n"],
                    noise=cell["noise"], seed=cell["seed"], solvers=list(spec["solvers"]),
                    dense_mult=spec["dense_mult"], prereg_path=prereg_path, prereg_bytes=raw,
                    experiment_id=cell["experiment_id"])
            if prereg_path.read_bytes() != raw:
                raise MatrixSpecError("预注册快照在基准运行中被修改")
            if identity is not None and _external_identity(spec, fieldmate_project) != identity:
                raise MatrixSpecError("外部程序或 FieldMate 身份在基准运行中改变")
            validate_exchange(doc)
            _validate_cell_binding(doc, cell, spec, prereg_hash)
            _write_json(results_path, doc)
            data = results_path.read_bytes()
            _write_json(marker, {"sha256": hashlib.sha256(data).hexdigest()})
        verdict_doc = None
        verify_exit = None
        verify_error = None
        if verify is not None:
            verdict_path = cell_dir / "verdict.json"
            # A stale verdict must never be mistaken for the current verifier output.
            if verdict_path.exists():
                archived = cell_dir / f"verdict.previous.{uuid.uuid4().hex}.json"
                os.replace(verdict_path, archived)
            pending = cell_dir / ".verdict.pending.json"
            pending.unlink(missing_ok=True)
            if prereg_path.read_bytes() != raw:
                raise MatrixSpecError("预注册快照在运行中被修改")
            if results_path.read_bytes() != data:
                raise MatrixSpecError("结果文件在核验前被修改")
            verify_exit, log = verify(prereg_path, results_path, pending)
            if identity is not None and _external_identity(spec, fieldmate_project) != identity:
                raise MatrixSpecError("外部程序或 FieldMate 身份在核验时改变")
            if prereg_path.read_bytes() != raw:
                raise MatrixSpecError("预注册快照在核验时被修改")
            if results_path.read_bytes() != data:
                raise MatrixSpecError("结果文件在核验时被修改")
            if verify_exit in (0, 5) and pending.is_file():
                verdict_doc = json.loads(pending.read_text(encoding="utf-8"))
                _write_json(verdict_path, verdict_doc)
                pending.unlink()
            else:
                verify_error = log or f"fieldmate verify 退出码 {verify_exit}"
        records.append(_cell_record(cell, doc, verdict_doc, verify_exit, verify_error))
        _write_json(out_dir / "summary.json", summarize(
            spec["experiment_id"], prereg_hash, records, expected_cells=len(cells)))
    return summarize(spec["experiment_id"], prereg_hash, records, expected_cells=len(cells))
