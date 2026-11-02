"""预注册矩阵：条件不能临时拼，失败不补零，计数不合并成支持结论。"""

import json

import pytest

from pfdenoise.exchange import validate_exchange
from pfdenoise.matrix_run import MatrixSpecError, parse_matrix, run_matrix


def _prereg():
    return {
        "id": "exp-matrix",
        "created": "2026-11-02T12:00:00Z",
        "matrix": {
            "shape": "sphere",
            "n": 32,
            "noises": ["gaussian", "aniso"],
            "seeds": [7, 11],
            "solvers": ["none", "laplacian", "pf_ac_conserved"],
        },
        "hypotheses": [],
    }


def _rows(seed, noise):
    return [
        {"solver": "none", "chamfer": 0.20, "radius_drift": 0.10},
        {"solver": "laplacian", "chamfer": 0.10, "radius_drift": -0.40},
        {"solver": "pf_ac_conserved", "chamfer": 0.05, "radius_drift": 0.01,
         "res_floor": 0.02},
    ]


def test_parse_rejects_single_noise():
    doc = _prereg()
    doc["matrix"]["noises"] = ["gaussian"]
    with pytest.raises(MatrixSpecError, match="至少两种"):
        parse_matrix(doc)


def test_parse_rejects_missing_matrix():
    with pytest.raises(MatrixSpecError, match="缺少 matrix"):
        parse_matrix({"id": "x"})


def test_run_writes_each_cell_and_keeps_solver_failure(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()), encoding="utf-8")

    def benchmark(**kwargs):
        if kwargs["noise"] == "aniso" and kwargs["seed"] == 11:
            raise RuntimeError("diverged")
        return _rows(kwargs["seed"], kwargs["noise"])

    def verify(prereg_path, results_path, verdict_path):
        doc = json.loads(results_path.read_text(encoding="utf-8"))
        failed = any("error" in row for row in doc["rows"])
        verdict = {
            "prereg_id": "exp-matrix",
            "created": "2026-11-02T12:00:00Z",
            "backfilled": False,
            "hypotheses": [
                {"id": "H1", "verdict": "UNTESTED" if failed else "REFUTED",
                 "observed": "kept"},
                {"id": "H2", "verdict": "UNTESTED" if failed else "SUPPORTED",
                 "observed": "kept"},
            ],
        }
        verdict_path.write_text(json.dumps(verdict), encoding="utf-8")
        return (0 if failed else 5), ""

    summary = run_matrix(prereg, tmp_path / "out", benchmark=benchmark, verify=verify)
    assert [ (c["noise"], c["seed"]) for c in summary["cells"] ] == [
        ("gaussian", 7), ("gaussian", 11), ("aniso", 7), ("aniso", 11),
    ]
    failed = json.loads(
        (tmp_path / "out" / "aniso" / "seed-11" / "results.json").read_text(encoding="utf-8")
    )
    validate_exchange(failed)
    assert failed["rows"][0]["error"].startswith("RuntimeError")
    assert "chamfer" not in failed["rows"][0]
    assert summary["counts"]["H1"]["REFUTED"] == 3
    assert summary["counts"]["H1"]["UNTESTED"] == 1
    assert summary["counts"]["H2"]["SUPPORTED"] == 3
    assert "不是一条新的合并假设" in summary["interpretation"]
    assert summary["cells"][3]["failures"][0]["error"].startswith("RuntimeError")
