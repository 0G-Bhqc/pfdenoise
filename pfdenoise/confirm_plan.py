"""Read-only expansion and evidence preflight for the registered 023 design."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .confirm_evidence import audit_measurement_manifest, audit_object_ledger
from .confirm_lock import _FROZEN_023, ConfirmRefused, _design_keys, refusal_reasons


def _snapshot(path):
    """Return bytes for an evidence file, or ``None`` when it is unreadable."""
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def _check_snapshot(label, path, before, reasons):
    """Report evidence changes that happen while the plan is being checked."""
    if before is None:
        return
    after = _snapshot(path)
    if after is None:
        reasons.append(f"{label}在预检期间无法读取")
    elif after != before:
        reasons.append(f"{label}在预检期间发生变化")


def build_confirm_plan(protocol_path, *, object_ledger=None, measurement_manifest=None):
    """Enumerate registered cells without sampling or producing a verdict."""
    path = Path(protocol_path)
    raw = path.read_bytes()
    ledger_raw = _snapshot(object_ledger) if object_ledger is not None else None
    manifest_raw = (_snapshot(measurement_manifest)
                    if measurement_manifest is not None else None)
    doc = json.loads(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get("primary"), dict):
        raise ConfirmRefused("确认协议结构无效")
    current = {key: doc.get(key) for key in _FROZEN_023 if key != "primary"}
    current["primary"] = {key: doc["primary"].get(key) for key in _FROZEN_023["primary"]}
    if json.dumps(current, sort_keys=True) != json.dumps(_FROZEN_023, sort_keys=True):
        raise ConfirmRefused("确认协议冻结字段不匹配")
    objects = doc["primary"].get("objects")
    if not isinstance(objects, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("id"), str)
        or not item["id"].strip() or item["id"] != item["id"].strip()
        for item in objects
    ):
        raise ConfirmRefused("对象名单格式无效")
    ids = [item["id"] for item in objects]
    if len(set(ids)) != len(ids):
        raise ConfirmRefused("对象编号重复")
    cells = []
    for object_id in ids:
        for n, noise, seed in _design_keys(doc["primary"]):
            cells.append({"role": "primary", "object": object_id, "n": n,
                          "noise": noise, "seed": seed,
                          "solvers": ["none", "fixed_quadric"]})
    for role in ("plane_degradation", "bilayer_cross"):
        spec = doc["guardrails"][role]
        for n, noise, seed in _design_keys(spec):
            cells.append({"role": role, "n": n, "noise": noise, "seed": seed,
                          "solvers": list(spec["solvers"])})
    reasons = refusal_reasons(doc)
    if object_ledger is None:
        reasons.append("未提供对象台账")
    else:
        reasons.extend(audit_object_ledger(doc, object_ledger))
    if measurement_manifest is None:
        reasons.append("未提供测量清单")
    elif object_ledger is None:
        reasons.append("测量清单检查需要对象台账")
    else:
        reasons.extend(audit_measurement_manifest(path, object_ledger, measurement_manifest))
    _check_snapshot("对象台账", object_ledger, ledger_raw, reasons)
    _check_snapshot("测量清单", measurement_manifest, manifest_raw, reasons)
    if _snapshot(path) != raw:
        raise ConfirmRefused("预注册在预检期间发生变化")
    return {
        "schema": "pfdenoise.confirm.plan/1",
        "protocol_sha256": hashlib.sha256(raw).hexdigest(),
        "executable": False,
        "object_count": len(ids),
        "expected_cells": len(cells),
        "expected_method_runs": sum(len(cell["solvers"]) for cell in cells),
        "cells": cells,
        "refusal_reasons": reasons,
    }
