import json
from pathlib import Path

import pytest

from pfdenoise import confirm_plan as confirm_plan_module
from pfdenoise.cli import main
from pfdenoise.confirm_lock import ConfirmRefused
from pfdenoise.confirm_plan import build_confirm_plan

# 内置副本：来源与 SHA-256 见 tests/fixtures/fieldmate/PROVENANCE.txt。
PROTOCOL = Path(__file__).parent / "fixtures/fieldmate" / (
    "prereg_exp-pfdenoise-023_fixed_quadric_confirm.json"
)


def test_original_plan_reports_missing_evidence_without_creating_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = build_confirm_plan(PROTOCOL)
    assert plan["object_count"] == 0
    assert plan["expected_cells"] == 24
    assert plan["expected_method_runs"] == 60
    assert plan["executable"] is False
    assert any("对象台账" in reason for reason in plan["refusal_reasons"])
    assert not list(tmp_path.iterdir())


def test_twenty_object_design_expands_exact_registered_grid(tmp_path):
    doc = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    doc["primary"]["objects"] = [
        {"id": f"object-{i}", "shape": "heldout", "distance": "mesh"} for i in range(20)
    ]
    doc["primary"]["mesh_distance_verified"] = True
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(doc))
    plan = build_confirm_plan(path)
    assert plan["expected_cells"] == 264
    assert plan["expected_method_runs"] == 540
    primary = [row for row in plan["cells"] if row["role"] == "primary"]
    assert len(primary) == 240
    assert all(row["solvers"] == ["none", "fixed_quadric"] for row in primary)
    assert any("附件尚未接入" in reason for reason in plan["refusal_reasons"])
    doc["primary"]["objects"][1]["id"] = doc["primary"]["objects"][0]["id"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ConfirmRefused, match="重复"):
        build_confirm_plan(path)
    doc["primary"]["n"] = [48]
    path.write_text(json.dumps(doc))
    with pytest.raises(ConfirmRefused, match="冻结字段"):
        build_confirm_plan(path)


def test_cli_outputs_machine_readable_plan_and_exits_blocked(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["confirm-plan", "--prereg", str(PROTOCOL)])
    assert caught.value.code == 2
    output = json.loads(capsys.readouterr().out)
    assert output["expected_cells"] == 24
    assert output["executable"] is False


def test_plan_reports_evidence_attachment_changes_during_preflight(tmp_path, monkeypatch):
    doc = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    doc["primary"]["objects"] = [
        {"id": f"object-{i}", "shape": "heldout", "distance": "mesh"}
        for i in range(20)
    ]
    doc["primary"]["mesh_distance_verified"] = True
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(doc))
    ledger = tmp_path / "objects.json"
    ledger.write_text("before-ledger")
    manifest = tmp_path / "measurement.json"
    manifest.write_text("before-manifest")

    def audit_ledger(*args):
        ledger.write_text("after-ledger")
        return []

    monkeypatch.setattr(confirm_plan_module, "audit_object_ledger", audit_ledger)
    monkeypatch.setattr(confirm_plan_module, "audit_measurement_manifest", lambda *args: [])
    plan = build_confirm_plan(protocol, object_ledger=ledger, measurement_manifest=manifest)
    assert any("对象台账在预检期间发生变化" in reason
               for reason in plan["refusal_reasons"])

    ledger.write_text("before-ledger")

    def audit_manifest(*args):
        manifest.write_text("after-manifest")
        return []

    monkeypatch.setattr(confirm_plan_module, "audit_object_ledger", lambda *args: [])
    monkeypatch.setattr(confirm_plan_module, "audit_measurement_manifest", audit_manifest)
    plan = build_confirm_plan(protocol, object_ledger=ledger, measurement_manifest=manifest)
    assert any("测量清单在预检期间发生变化" in reason
               for reason in plan["refusal_reasons"])


def test_plan_keeps_missing_ledger_and_empty_manifest_blocked(tmp_path):
    doc = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    doc["primary"]["objects"] = [
        {"id": f"object-{i}", "shape": "heldout", "distance": "mesh"}
        for i in range(20)
    ]
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(doc))
    missing_ledger = tmp_path / "missing-objects.json"
    empty_manifest = tmp_path / "measurement.json"
    empty_manifest.write_text("")

    plan = build_confirm_plan(
        protocol, object_ledger=missing_ledger, measurement_manifest=empty_manifest
    )
    assert any("无法读取对象台账" in reason for reason in plan["refusal_reasons"])
    assert any("无法读取测量清单" in reason for reason in plan["refusal_reasons"])
