"""把本次运行对回预注册里已经冻结的条件。对不上就停，不改预注册。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FROZEN_KEYS = ("shape", "n", "noise", "seed", "solvers", "dense_mult", "solver_kwargs")


class PreregLockError(ValueError):
    """运行条件和预注册不一致。此时不写结果，也不出科学判定。"""


def prereg_snapshot(path: str | Path | None) -> bytes | None:
    if not path:
        return None
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise PreregLockError(f"无法读取预注册：{exc}") from exc


def read_prereg(path: str | Path, raw: bytes | None = None) -> dict[str, Any]:
    try:
        data = raw if raw is not None else Path(path).read_bytes()
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise PreregLockError(f"无法读取预注册：{exc}") from exc
    if not isinstance(doc, dict):
        raise PreregLockError("预注册不是 JSON 对象")
    return doc


def locked_config(doc: dict[str, Any]) -> dict[str, Any]:
    src = doc.get("reproduce")
    if not isinstance(src, dict):
        return {}
    return {key: src[key] for key in FROZEN_KEYS if key in src}


def lock_problems(declared: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    problems = []
    for key, want in declared.items():
        got = actual[key]
        if type(want) is not type(got) or want != got:
            problems.append(f"{key}：预注册 {want!r}，本次 {got!r}")
    return problems


def resolve_run(prereg_path: str | Path | None, *, shape: str, n: int, noise: str,
                seed: int, solvers: list[str], experiment_id: str | None,
                dense_mult: int = 4, solver_kwargs: dict[str, Any] | None = None,
                prereg_bytes: bytes | None = None,
                allow_main_matrix: bool = False,
                ) -> str | None:
    """没有预注册时原样返回实验 ID。有预注册时，ID 以文件里的为准。"""
    if not prereg_path:
        return experiment_id
    doc = read_prereg(prereg_path, prereg_bytes)
    actual = {
        "shape": shape, "n": int(n), "noise": noise, "seed": int(seed),
        "solvers": list(solvers),
        "dense_mult": dense_mult,
        "solver_kwargs": solver_kwargs or {},
    }
    problems = lock_problems(locked_config(doc), actual)
    if problems:
        raise PreregLockError(
            "冻结条件与本次运行不一致：" + "；".join(problems)
        )
    pid = str(doc.get("id") or "").strip()
    if allow_main_matrix and "matrix" in doc:
        from .matrix_run import MatrixSpecError, parse_matrix
        try:
            spec = parse_matrix(doc)
        except (MatrixSpecError, TypeError, ValueError) as exc:
            raise PreregLockError(f"矩阵预注册无效：{exc}") from exc
        if spec.get("protocol") != "pfdenoise.main/1":
            raise PreregLockError("主协议矩阵必须显式声明 pfdenoise.main/1")
        expected = {
            "shape": spec["shape"], "n": spec["n"], "solvers": spec["solvers"],
            "dense_mult": spec["dense_mult"], "solver_kwargs": spec["solver_kwargs"],
        }
        problems = lock_problems(expected, actual)
        if (type(noise) is not str or type(seed) is not int
                or noise not in spec["noises"] or seed not in spec["seeds"]):
            problems.append("噪声或种子不在矩阵中")
        cell_id = f"{pid}/{noise}/seed-{seed}"
        if experiment_id is not None and experiment_id != cell_id:
            problems.append("矩阵单元编号与条件不一致")
        if problems:
            raise PreregLockError("冻结条件与本次运行不一致：" + "；".join(problems))
        return cell_id
    if experiment_id and pid and str(experiment_id) != pid:
        raise PreregLockError(f"实验 ID {experiment_id} 与预注册 {pid} 不一致")
    if experiment_id:
        return str(experiment_id)
    if not pid:
        raise PreregLockError("预注册没有 id，不能省略 --experiment-id")
    return pid
