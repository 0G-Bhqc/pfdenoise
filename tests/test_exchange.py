"""结果交换格式：失败不补零，未知 schema 不核验。"""

import copy

import pytest

from pfdenoise.exchange import SCHEMA, ExchangeError, build_exchange, validate_exchange


def _doc():
    rows = [
        {"solver": "none", "chamfer": 0.2, "radius_drift": 1.0},
        {"solver": "laplacian", "chamfer": 0.1, "radius_drift": -3.0},
        {"solver": "pf_ac_conserved", "error": "RuntimeError: diverged"},
    ]
    return build_exchange(
        rows, shape="sphere", n=32, noise="gaussian", seed=7,
        solvers=["none", "laplacian", "pf_ac_conserved"],
        experiment_id="exp-test", created="2026-11-02T10:30:00Z",
        provenance_info={
            "python": "3.12.0", "numpy": "2.0.0", "pfdenoise": "0.1.1",
            "scipy": None, "volume_drift_source": "radius_drift_proxy",
            "git": {"available": True, "commit": "abc", "dirty": True, "porcelain": []},
        },
    )


def test_exchange_keeps_failure_and_units():
    doc = _doc()
    validate_exchange(doc)
    assert doc["schema"] == SCHEMA
    failed = doc["rows"][2]
    assert failed["error"].startswith("RuntimeError")
    assert "chamfer" not in failed
    assert doc["metric_units"]["radius_drift"] == "percent_of_mean_radius"
    assert doc["metric_units"]["res_floor"] == "length_half_voxel"
    assert any("工作树不干净" in item for item in doc["limitations"])
    assert any("不是体积" in item for item in doc["limitations"])


def test_exchange_rejects_fake_success_numbers():
    doc = _doc()
    doc["rows"][2]["chamfer"] = 0.0
    with pytest.raises(ExchangeError, match="失败写成数值"):
        validate_exchange(doc)


def test_exchange_rejects_unknown_schema_without_verdict():
    doc = _doc()
    doc["schema"] = "pfdenoise.fieldmate.results/0"
    with pytest.raises(ExchangeError, match="不会给出 SUPPORTED"):
        validate_exchange(doc)


def test_exchange_does_not_mutate_caller_rows():
    rows = [{"solver": "none", "chamfer": 0.2}]
    snapshot = copy.deepcopy(rows)
    build_exchange(
        rows, shape="sphere", n=8, noise="gaussian", seed=1,
        solvers=["none"], provenance_info={"git": {"dirty": False},
                                           "volume_drift_source": "convex_hull"},
    )
    assert rows == snapshot
