"""Mechanical checks for a confirmation object ledger; not a release decision.

A matching hash and a filled source field cannot prove physical independence,
license authority, or that the distance measurement is scientifically valid.
The confirmation gate remains closed pending those checks.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
# Development data used in mesh-distance-validation-20261110. Different
# reconstructions of the same object require a manual identity review too.
_DEVELOPMENT_SHA256 = frozenset({
    "b47bef76b4a890b8e7186eb3abdb28c137ae1804f1a31bcd8ded26405159b84e",
    "3ef1a312213874d230fb49b6de053be3f0050cbd1375c2b7b87edb11efd16bee",
    "b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe",
})
_DEVELOPMENT_IDENTITIES = frozenset(
    {"stanford:drill", "stanford:bunny", "gso:adizero_5tool_25"}
)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _https_url(value: str) -> bool:
    try:
        url = urlparse(value)
        return url.scheme == "https" and bool(url.hostname)
    except ValueError:
        return False


def audit_measurement_manifest(protocol_path: str | Path, ledger_path: str | Path,
                               manifest_path: str | Path) -> list[str]:
    """Check content bindings of a measurement evidence manifest.

    This verifies file identity only. Scientific validation, review and the
    confirmation execution gate require separate checks.
    """
    import platform

    import numpy as np

    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    manifest_path = Path(manifest_path)
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return [f"无法读取测量清单: {exc}"]
    if not isinstance(doc, dict) or doc.get("schema") != "pfdenoise.confirm.measurement/1":
        return ["测量清单 schema 无效"]
    reasons = []
    if doc.get("backend") not in ("tree", "exhaustive"):
        reasons.append("测量后端无效")
    targets = (
        ("protocol_sha256", Path(protocol_path)),
        ("ledger_sha256", Path(ledger_path)),
        ("distance_source_sha256", Path(__file__).with_name("mesh_distance.py")),
    )
    for key, target in targets:
        expected = doc.get(key)
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            reasons.append(f"{key} 格式无效")
            continue
        try:
            if _digest(target) != expected:
                reasons.append(f"{key} 摘要不匹配")
        except OSError as exc:
            reasons.append(f"{key} 无法读取: {exc}")
    environment = doc.get("environment")
    if (not isinstance(environment, dict)
            or environment.get("python") != platform.python_version()
            or environment.get("numpy") != np.__version__
            or "scipy" not in environment or environment["scipy"] != scipy_version):
        reasons.append("测量运行环境与清单不匹配")
    reports = doc.get("reports")
    if not isinstance(reports, list) or not reports:
        return reasons + ["测量报告清单为空或无效"]
    root = manifest_path.resolve().parent
    seen = set()
    for report in reports:
        if (not isinstance(report, dict) or not isinstance(report.get("path"), str)
                or not isinstance(report.get("sha256"), str)
                or not _SHA256.fullmatch(report["sha256"])):
            reasons.append("测量报告记录无效")
            continue
        relative = Path(report["path"])
        try:
            target = (root / relative).resolve(strict=True)
            if (relative.is_absolute() or not target.is_relative_to(root)
                    or not target.is_file()):
                raise ValueError("报告路径不在清单目录内")
            if target in seen:
                raise ValueError("报告路径重复")
            seen.add(target)
            if _digest(target) != report["sha256"]:
                raise ValueError("报告摘要不匹配")
        except (OSError, RuntimeError, ValueError) as exc:
            reasons.append(f"测量报告不可核验: {exc}")
    return reasons


def audit_object_ledger(protocol: dict, ledger_path: str | Path) -> list[str]:
    """Check declared files and identity fields. An empty list is not approval.

    The ledger and its object files must be stored under the same directory.
    All paths are relative to that directory; paths resolving outside it are
    rejected, including symlinks. The caller must still verify provenance,
    physical-object identity, licensing, and measurement evidence separately.
    """
    path = Path(ledger_path)
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return [f"无法读取对象台账: {exc}"]
    if not isinstance(ledger, dict) or ledger.get("schema") != "pfdenoise.confirm.objects/1":
        return ["对象台账 schema 无效"]
    records = ledger.get("objects")
    if not isinstance(records, list):
        return ["对象台账 objects 必须是列表"]
    primary = protocol.get("primary") if isinstance(protocol, dict) else None
    expected = primary.get("objects") if isinstance(primary, dict) else None
    if (not isinstance(expected, list) or len(expected) < 20
            or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                   or not item["id"].strip() for item in expected)):
        return ["协议必须先列出至少 20 个有效对象编号"]
    expected_ids = [item["id"] for item in expected]
    if len(set(expected_ids)) != len(expected_ids):
        return ["协议对象编号重复"]

    reasons = []
    root = path.resolve().parent
    ids, identities, hashes = set(), set(), set()
    for index, record in enumerate(records):
        label = f"对象台账第 {index + 1} 项"
        if not isinstance(record, dict):
            reasons.append(f"{label} 不是对象")
            continue
        fields = ("id", "identity", "source_url", "license_name", "license_url", "path",
                  "sha256")
        if any(not isinstance(record.get(key), str) or not record[key].strip()
               for key in fields):
            reasons.append(f"{label} 缺少必要字符串字段")
            continue
        item_id, identity, digest = record["id"], record["identity"], record["sha256"]
        if any(record[key] != record[key].strip() for key in fields):
            reasons.append(f"{label} 字段含首尾空白")
            continue
        for value, collection, description in (
            (item_id, ids, "编号"),
            (identity.casefold(), identities, "物理身份"),
            (digest, hashes, "文件摘要"),
        ):
            if value in collection:
                reasons.append(f"{label} 的{description}重复")
            collection.add(value)
        if identity.casefold() in _DEVELOPMENT_IDENTITIES or digest in _DEVELOPMENT_SHA256:
            reasons.append(f"{label} 是已知开发对象或文件，不能用于独立确认")
        if not _SHA256.fullmatch(digest):
            reasons.append(f"{label} 的 SHA-256 格式无效")
            continue
        if any(not _https_url(record[key]) for key in ("source_url", "license_url")):
            reasons.append(f"{label} 来源或许可链接必须是 HTTPS 地址")
        rel = Path(record["path"])
        if rel.is_absolute():
            reasons.append(f"{label} 文件路径必须是相对路径")
            continue
        try:
            target = (root / rel).resolve(strict=True)
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError("不在台账目录内或不是普通文件")
            if _digest(target) != digest:
                reasons.append(f"{label} 文件摘要不匹配")
        except (OSError, RuntimeError, ValueError) as exc:
            reasons.append(f"{label} 文件不可核验: {exc}")
    if ids != set(expected_ids):
        reasons.append("对象台账编号与协议主名单不一致")
    return reasons
