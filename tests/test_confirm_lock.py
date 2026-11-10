"""固定二次拟合的确认协议：阈值、护栏和拒绝运行。"""

from pathlib import Path

import pytest

from pfdenoise.cli import main
from pfdenoise.confirm_lock import judge, load_protocol, refusal_reasons
from pfdenoise.quadric import FROZEN_ALPHA, FROZEN_K

PROTOCOL = Path(__file__).parents[2] / "fieldmate" / "examples" / (
    "prereg_exp-pfdenoise-023_fixed_quadric_confirm.json")


def _protocol():
    return load_protocol(PROTOCOL)


def test_registered_protocol_matches_the_frozen_operator_and_refuses():
    doc = _protocol()
    assert doc["candidate"]["k"] == FROZEN_K
    assert doc["candidate"]["alpha"] == FROZEN_ALPHA
    assert doc["candidate"]["gate"] is False
    assert doc["primary"]["pass"]["median_improvement_min"] == 0.05
    assert doc["primary"]["pass"]["lower_bound_gt"] == 0.0
    assert doc["guardrails"]["plane_degradation"]["max_mean_relative"] == 0.02
    assert doc["guardrails"]["bilayer_cross"]["max_mean_increase"] == 0.02
    assert doc["primary"]["objects"] == []
    assert doc["primary"]["mesh_distance_verified"] is False
    reasons = refusal_reasons(doc)
    assert any("至少需要 20" in reason for reason in reasons)
    assert any("网格点到三角形" in reason for reason in reasons)
    assert "sphere" in doc["development_shapes"]
    assert "torus" in doc["development_shapes"]


def test_development_geometry_cannot_fill_the_primary_list():
    doc = _protocol()
    doc["primary"]["objects"] = [
        {"id": f"obj-{i}", "shape": "sphere", "distance": "analytic"}
        for i in range(20)
    ]
    doc["primary"]["mesh_distance_verified"] = True
    reasons = refusal_reasons(doc)
    assert any("开发几何 sphere" in reason for reason in reasons)


def _filled(doc):
    doc["primary"]["objects"] = [
        {"id": f"obj-{i}", "shape": "heldout", "distance": "analytic"}
        for i in range(20)
    ]
    doc["primary"]["mesh_distance_verified"] = True
    return doc


def _rows(doc, *, quad_scale=0.8, plane_gap=0.0, cross_gap=0.0):
    rows = []
    for obj in doc["primary"]["objects"]:
        for n in doc["primary"]["n"]:
            for noise in doc["primary"]["noises"]:
                for seed in doc["primary"]["seeds"]:
                    rows.append({
                        "role": "primary",
                        "object": obj["id"],
                        "n": n,
                        "noise": noise,
                        "seed": seed,
                        "p2s_none": 0.01,
                        "p2s_fixed_quadric": 0.01 * quad_scale,
                    })
    for spec, role in (
        (doc["guardrails"]["plane_degradation"], "plane_degradation"),
        (doc["guardrails"]["bilayer_cross"], "bilayer_cross"),
    ):
        for n in spec["n"]:
            for noise in spec["noises"]:
                for seed in spec["seeds"]:
                    rows.append({
                        "role": role,
                        "n": n,
                        "noise": noise,
                        "seed": seed,
                        "p2s_none": 0.02,
                        "p2s_fixed_plane": 0.01,
                        "p2s_fixed_quadric": 0.01 * (1 + plane_gap),
                        "cross_none": 0.0,
                        "cross_fixed_quadric": cross_gap,
                    })
    return rows


def test_acceptance_needs_the_primary_claim_and_both_guardrails():
    doc = _filled(_protocol())
    assert refusal_reasons(doc) == []
    passed = judge(doc, _rows(doc))
    assert passed["primary"]["pass"] is True
    assert passed["plane_degradation"]["pass"] is True
    assert passed["bilayer_cross"]["pass"] is True
    assert passed["accepted"] is True

    plane_fail = judge(doc, _rows(doc, plane_gap=0.8))
    assert plane_fail["primary"]["pass"] is True
    assert plane_fail["plane_degradation"]["pass"] is False
    assert plane_fail["accepted"] is False

    layer_fail = judge(doc, _rows(doc, cross_gap=0.436))
    assert layer_fail["bilayer_cross"]["pass"] is False
    assert layer_fail["accepted"] is False

    weak = judge(doc, _rows(doc, quad_scale=0.97))
    assert weak["primary"]["pass"] is False
    assert weak["accepted"] is False


def test_a_missing_guardrail_cell_is_not_acceptance():
    doc = _filled(_protocol())
    rows = _rows(doc)
    rows.pop()
    verdict = judge(doc, rows)
    assert verdict["bilayer_cross"]["pass"] is False
    assert verdict["accepted"] is False


def test_confirm_command_exits_without_writing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as caught:
        main(["confirm", "--prereg", str(PROTOCOL)])
    assert caught.value.code == 2
    assert list(tmp_path.iterdir()) == []
