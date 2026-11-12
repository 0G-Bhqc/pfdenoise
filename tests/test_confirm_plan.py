import json
from pathlib import Path

import pytest

from pfdenoise.cli import main
from pfdenoise.confirm_lock import ConfirmRefused
from pfdenoise.confirm_plan import build_confirm_plan

PROTOCOL = Path(__file__).parents[2] / "fieldmate/examples" / (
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
    doc = json.loads(PROTOCOL.read_text())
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
