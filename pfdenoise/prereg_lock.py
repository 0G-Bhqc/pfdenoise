"""把本次运行对回预注册里已经冻结的条件。对不上就停，不改预注册。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FROZEN_KEYS = ("shape", "n", "noise", "seed", "solvers")


class PreregLockError(ValueError):
    """运行条件和预注册不一致。此时不写结果，也不出科学判定。"""


def read_prereg(path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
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
        if key == "solvers":
            if [str(item) for item in want] != [str(item) for item in got]:
                problems.append(f"求解器：预注册 {list(want)}，本次 {list(got)}")
        elif key in ("n", "seed"):
            if int(want) != int(got):
                problems.append(f"{key}：预注册 {want}，本次 {got}")
        elif str(want) != str(got):
            problems.append(f"{key}：预注册 {want}，本次 {got}")
    return problems


def resolve_run(prereg_path: str | Path | None, *, shape: str, n: int, noise: str,
                seed: int, solvers: list[str], experiment_id: str | None) -> str | None:
    """没有预注册时原样返回实验 ID。有预注册时，ID 以文件里的为准。"""
    if not prereg_path:
        return experiment_id
    doc = read_prereg(prereg_path)
    actual = {
        "shape": shape, "n": int(n), "noise": noise, "seed": int(seed),
        "solvers": list(solvers),
    }
    problems = lock_problems(locked_config(doc), actual)
    if problems:
        raise PreregLockError(
            "冻结条件与本次运行不一致：" + "；".join(problems)
        )
    pid = str(doc.get("id") or "").strip()
    if experiment_id and pid and str(experiment_id) != pid:
        raise PreregLockError(f"实验 ID {experiment_id} 与预注册 {pid} 不一致")
    if experiment_id:
        return str(experiment_id)
    if not pid:
        raise PreregLockError("预注册没有 id，不能省略 --experiment-id")
    return pid
