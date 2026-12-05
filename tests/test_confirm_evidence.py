import hashlib
import json
import platform

import numpy as np
import pytest

from pfdenoise import confirm_evidence
from pfdenoise.confirm_evidence import audit_measurement_manifest, audit_object_ledger


def _ledger(tmp_path):
    entries = []
    for i in range(20):
        name = f"mesh-{i}.ply"
        data = f"fixture {i}".encode()
        (tmp_path / name).write_bytes(data)
        entries.append({
            "id": f"obj-{i}", "identity": f"fixture:{i}",
            "source_url": "https://example.org/source", "license_name": "fixture-only",
            "license_url": "https://example.org/license", "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    path = tmp_path / "objects.json"
    protocol = {"primary": {"objects": [{"id": e["id"]} for e in entries]}}
    return path, protocol, {"schema": "pfdenoise.confirm.objects/1", "objects": entries}


def _write(path, ledger):
    path.write_text(json.dumps(ledger), encoding="utf-8")


def test_content_tampering_and_protocol_mismatch_are_detected(tmp_path):
    path, protocol, ledger = _ledger(tmp_path)
    _write(path, ledger)
    assert audit_object_ledger(protocol, path) == []  # mechanical checks only
    (tmp_path / "mesh-3.ply").write_text("changed", encoding="utf-8")
    assert any("摘要不匹配" in e for e in audit_object_ledger(protocol, path))
    protocol["primary"]["objects"][2]["id"] = "substitution"
    assert any("主名单不一致" in e for e in audit_object_ledger(protocol, path))


def test_reject_duplicate_identity_development_object_and_invalid_url(tmp_path):
    path, protocol, ledger = _ledger(tmp_path)
    rows = ledger["objects"]
    rows[1]["identity"] = rows[0]["identity"].upper()
    rows[2]["identity"] = "Stanford:Drill"
    rows[3]["source_url"] = "https://[bad"
    _write(path, ledger)
    errors = audit_object_ledger(protocol, path)
    assert any("物理身份重复" in e for e in errors)
    assert any("已知开发对象" in e for e in errors)
    assert any("HTTPS" in e for e in errors)


def test_excludes_gso_development_identity_even_with_different_file(tmp_path):
    path, protocol, ledger = _ledger(tmp_path)
    ledger["objects"][0]["identity"] = "GSO:adizero_5Tool_25"
    _write(path, ledger)
    assert any("已知开发对象" in error for error in audit_object_ledger(protocol, path))


def test_excludes_stanford_bunny_development_identity(tmp_path):
    path, protocol, ledger = _ledger(tmp_path)
    ledger["objects"][0]["identity"] = "Stanford:Bunny"
    _write(path, ledger)
    assert any("已知开发对象" in error for error in audit_object_ledger(protocol, path))


def test_reject_traversal_symlink_and_duplicate_content(tmp_path):
    path, protocol, ledger = _ledger(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.ply"
    outside.write_text("outside", encoding="utf-8")
    try:
        (tmp_path / "escape.ply").symlink_to(outside)
    except OSError as exc:  # 无特权的 Windows 建不了符号链接（WinError 1314）
        pytest.skip(f"此平台无法创建符号链接：{exc}")
    ledger["objects"][0]["path"] = "escape.ply"
    ledger["objects"][1]["path"] = f"../{outside.name}"
    ledger["objects"][2]["sha256"] = ledger["objects"][3]["sha256"]
    _write(path, ledger)
    errors = audit_object_ledger(protocol, path)
    assert sum("不在台账目录内" in e for e in errors) == 2
    assert any("文件摘要重复" in e for e in errors)


def test_malformed_ledger_and_insufficient_protocol_fail_closed(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    assert audit_object_ledger({}, path)
    path.write_text('{"schema":"pfdenoise.confirm.objects/1","objects":[]}', encoding="utf-8")
    assert any("至少 20" in e for e in audit_object_ledger({"primary": {"objects": []}}, path))


def test_measurement_manifest_binds_content_environment_and_report_paths(tmp_path):
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    protocol, ledger, report = (tmp_path / name for name in
                                ("protocol.json", "ledger.json", "report.json"))
    protocol.write_text('{"id":"fixture"}')
    ledger.write_text('{"objects":[]}')
    report.write_text('{"validation":"fixture"}')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
    source = confirm_evidence.__file__
    from pathlib import Path
    source = Path(source).with_name("mesh_distance.py")
    manifest = {
        "schema": "pfdenoise.confirm.measurement/1", "backend": "tree",
        "protocol_sha256": sha(protocol), "ledger_sha256": sha(ledger),
        "distance_source_sha256": sha(source),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy_version},
        "reports": [{"path": report.name, "sha256": sha(report)}],
    }
    path = tmp_path / "measurement.json"
    path.write_text(json.dumps(manifest))
    assert audit_measurement_manifest(protocol, ledger, path) == []
    report.write_text("changed")
    assert any("摘要不匹配" in x for x in audit_measurement_manifest(protocol, ledger, path))
    report.write_text('{"validation":"fixture"}')
    protocol.write_text("changed")
    assert any("protocol_sha256" in x for x in
               audit_measurement_manifest(protocol, ledger, path))
    manifest["reports"][0]["path"] = "../outside"
    manifest["environment"]["numpy"] = "changed"
    path.write_text(json.dumps(manifest))
    errors = audit_measurement_manifest(protocol, ledger, path)
    assert any("报告不可核验" in x for x in errors)
    assert any("运行环境" in x for x in errors)
