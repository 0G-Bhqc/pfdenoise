"""预注册矩阵：条件不能临时拼，失败不补零，计数不合并成支持结论。"""

import hashlib
import json

import pytest

from pfdenoise.exchange import validate_exchange
from pfdenoise.matrix_run import MatrixSpecError, parse_matrix, run_matrix

try:
    import fcntl
except ImportError:  # Windows 没有 fcntl；包内对这种平台本来就声明"矩阵运行不可用"
    fcntl = None

needs_file_lock = pytest.mark.skipif(fcntl is None, reason="矩阵运行依赖 fcntl 文件锁")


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


@pytest.mark.parametrize("field, value", [
    ("noises", "gaussian"),
    ("noises", ["gaussian", 1]),
    ("seeds", ["7", 11]),
    ("seeds", True),
    ("solvers", ["none", None]),
    ("n", "32"),
    ("n", True),
    ("dense_mult", 0),
])
def test_parse_rejects_implicitly_coerced_matrix_values(field, value):
    doc = _prereg()
    if field in ("noises", "seeds", "solvers"):
        doc["matrix"][field] = value
    else:
        doc["matrix"][field] = value
    with pytest.raises(MatrixSpecError):
        parse_matrix(doc)


@needs_file_lock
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
    assert summary["expected_cells"] == 4
    assert summary["recorded_cells"] == 4
    assert summary["all_cells_recorded"] is True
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


@needs_file_lock
def test_interrupted_run_resumes_without_recomputing_and_rejects_mismatch(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    calls = []
    def interrupted(**kwargs):
        calls.append((kwargs["noise"], kwargs["seed"]))
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return _rows(kwargs["seed"], kwargs["noise"])
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        run_matrix(prereg, out, benchmark=interrupted, benchmark_id="test-v1")
    partial = json.loads((out / "summary.json").read_text())
    assert partial["recorded_cells"] == 1
    assert partial["expected_cells"] == 4
    assert partial["all_cells_recorded"] is False
    resumed = []
    def benchmark(**kwargs):
        resumed.append((kwargs["noise"], kwargs["seed"]))
        return _rows(kwargs["seed"], kwargs["noise"])
    summary = run_matrix(prereg, out, benchmark=benchmark, resume=True, benchmark_id="test-v1")
    assert len(summary["cells"]) == 4
    assert ("gaussian", 7) not in resumed
    assert len(resumed) == 3
    with pytest.raises(MatrixSpecError, match="禁止覆盖"):
        run_matrix(prereg, out, benchmark=benchmark)
    prereg.write_text(prereg.read_text() + " ")
    with pytest.raises(MatrixSpecError, match="manifest 不匹配"):
        run_matrix(prereg, out, benchmark=benchmark, resume=True, benchmark_id="test-v1")


@needs_file_lock
def test_resume_rejects_tampered_results(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"
    run_matrix(prereg, out, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]), benchmark_id="test-v1")
    result = out / "gaussian" / "seed-7" / "results.json"
    result.write_text(result.read_text() + " ")
    with pytest.raises(MatrixSpecError, match="损坏"):
        run_matrix(prereg, out, benchmark=lambda **kw: [], resume=True, benchmark_id="test-v1")


@needs_file_lock
@pytest.mark.parametrize("change", ["noise", "prereg", "solver"])
def test_resume_rejects_mismatched_cell_even_with_updated_marker(tmp_path, change):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"
    run_matrix(prereg, out, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]),
               benchmark_id="test-v1")
    cell = out / "gaussian" / "seed-7"
    result = cell / "results.json"
    doc = json.loads(result.read_text())
    if change == "noise":
        doc["config"]["noise"] = "aniso"
    elif change == "prereg":
        doc["prereg"]["sha256"] = "0" * 64
    else:
        doc["rows"][0]["solver"] = "another"
    result.write_text(json.dumps(doc))
    (cell / "complete.json").write_text(json.dumps({
        "sha256": hashlib.sha256(result.read_bytes()).hexdigest()
    }))
    with pytest.raises(MatrixSpecError, match="损坏"):
        run_matrix(prereg, out, benchmark=lambda **kw: [], resume=True,
                   benchmark_id="test-v1")


@needs_file_lock
def test_failed_verifier_cannot_reuse_old_verdict(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"
    run_matrix(prereg, out, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]), benchmark_id="test-v1")
    stale = out / "gaussian" / "seed-7" / "verdict.json"
    stale.write_text('{"hypotheses": [{"id": "H1", "verdict": "SUPPORTED"}]}')
    summary = run_matrix(prereg, out, benchmark=lambda **kw: [], benchmark_id="test-v1", resume=True, verify=lambda *args: (5, ""))
    assert summary["cells"][0]["hypotheses"] == []
    assert summary["cells"][0]["verify_error"]
    assert not stale.exists()
    assert len(list(stale.parent.glob("verdict.previous.*.json"))) == 1


@needs_file_lock
def test_verifier_uses_original_snapshot_when_source_changes(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    original = prereg.read_bytes()
    seen = []
    def benchmark(**kwargs):
        prereg.write_bytes(original + b" ")
        return _rows(kwargs["seed"], kwargs["noise"])
    def verify(snapshot, result, verdict):
        seen.append(snapshot.read_bytes())
        return 1, "test verifier"
    run_matrix(prereg, tmp_path / "out", benchmark=benchmark, verify=verify)
    assert seen == [original] * 4


@needs_file_lock
def test_rejects_snapshot_changed_by_benchmark_without_verifier(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"

    def benchmark(**kwargs):
        snapshot = out / "prereg.snapshot.json"
        snapshot.write_bytes(snapshot.read_bytes() + b" ")
        return _rows(kwargs["seed"], kwargs["noise"])

    with pytest.raises(MatrixSpecError, match="快照在基准运行中被修改"):
        run_matrix(prereg, out, benchmark=benchmark)
    assert not (out / "gaussian" / "seed-7" / "results.json").exists()


@needs_file_lock
def test_rejects_results_changed_by_verifier_before_counting(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"
    first = run_matrix(prereg, out, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]),
                       benchmark_id="test")
    assert first["all_cells_recorded"] is True

    def verifier(snapshot, results, verdict):
        results.write_bytes(results.read_bytes() + b" ")
        verdict.write_text(json.dumps({
            "hypotheses": [{"id": "H1", "verdict": "SUPPORTED"}],
        }))
        return 0, ""

    with pytest.raises(MatrixSpecError, match="结果文件在核验时被修改"):
        run_matrix(prereg, out, benchmark=lambda **kw: [], verify=verifier,
                   benchmark_id="test", resume=True)
    partial = json.loads((out / "summary.json").read_text())
    assert partial["recorded_cells"] == 0
    assert partial["all_cells_recorded"] is False
    assert not (out / "gaussian" / "seed-7" / "verdict.json").exists()
    with pytest.raises(MatrixSpecError, match="已完成格损坏"):
        run_matrix(prereg, out, benchmark=lambda **kw: [], benchmark_id="test", resume=True)


@needs_file_lock
def test_resume_repairs_initial_interruption_before_snapshot(tmp_path, monkeypatch):
    from pfdenoise import matrix_run
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    output = tmp_path / "out"
    with monkeypatch.context() as patch:
        patch.setattr(matrix_run, "_write_snapshot", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            run_matrix(prereg, output, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]), benchmark_id="v1")
    assert not (output / "prereg.snapshot.json").exists()
    summary = run_matrix(prereg, output, benchmark=lambda **kw: _rows(kw["seed"], kw["noise"]),
                         benchmark_id="v1", resume=True)
    assert len(summary["cells"]) == 4
    assert (output / "prereg.snapshot.json").read_bytes() == prereg.read_bytes()


@needs_file_lock
def test_retry_failed_preserves_attempt_and_does_not_rerun_successes(tmp_path):
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(_prereg()))
    out = tmp_path / "out"
    calls = []
    def benchmark(**kwargs):
        key = (kwargs["noise"], kwargs["seed"])
        calls.append(key)
        if key == ("aniso", 11) and calls.count(key) == 1:
            raise RuntimeError("first attempt failed")
        return _rows(kwargs["seed"], kwargs["noise"])
    first = run_matrix(prereg, out, benchmark=benchmark, benchmark_id="test")
    assert first["cells"][-1]["failures"]
    second = run_matrix(prereg, out, benchmark=benchmark, benchmark_id="test",
                        resume=True, retry_failed=True)
    assert not second["cells"][-1]["failures"]
    assert calls.count(("aniso", 11)) == 2
    assert len(calls) == 5
    archived = list((out / ".attempts" / "aniso" / "seed-11").glob("*/results.json"))
    assert len(archived) == 1
    assert "first attempt failed" in archived[0].read_text()


@needs_file_lock
def test_main_protocol_matrix_recovers_with_same_non_timing_results(tmp_path, monkeypatch):
    from pfdenoise import protocol

    prereg_doc = _prereg()
    prereg_doc["id"] = "exp-main-matrix-fixture"
    prereg_doc["matrix"] = {
        "protocol": "pfdenoise.main/1", "shape": "sphere", "n": 64, "dense_mult": 1,
        "noises": ["gaussian", "gaussian_hi"], "seeds": [101, 102],
        "solvers": ["none", "fixed_plane"], "solver_kwargs": {},
    }
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(prereg_doc))
    original = protocol.run_main_protocol
    calls = []

    def interrupt_once(**kwargs):
        calls.append((kwargs["noise"], kwargs["seed"]))
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(protocol, "run_main_protocol", interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            run_matrix(prereg, tmp_path / "interrupted")
    resumed = run_matrix(prereg, tmp_path / "interrupted", resume=True)
    complete = run_matrix(prereg, tmp_path / "complete")
    assert resumed["all_cells_recorded"] and complete["all_cells_recorded"]
    for left, right in zip(resumed["cells"], complete["cells"]):
        assert left["metrics"] == right["metrics"]
        assert "p2s" in left["metrics"]
    first = json.loads((tmp_path / "interrupted/gaussian/seed-101/results.json").read_text())
    assert first["schema"] == "pfdenoise.fieldmate.results/2"
    assert first["config"]["normal_source"] == "estimated"
    assert first["experiment_id"] == "exp-main-matrix-fixture/gaussian/seed-101"


def test_main_protocol_matrix_blocks_historical_and_unregistered_inputs(tmp_path):
    from pfdenoise.protocol import ProtocolError, run_main_protocol

    doc = _prereg()
    doc["id"] = "exp-pfdenoise-004"
    doc["matrix"]["protocol"] = "pfdenoise.main/1"
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(doc))
    with pytest.raises(MatrixSpecError, match="历史编号"):
        run_matrix(prereg, tmp_path / "out")
    doc["id"] = "exp-main-fixture"
    prereg.write_text(json.dumps(doc))
    with pytest.raises(ProtocolError, match="噪声或种子"):
        run_main_protocol(shape="sphere", n=32, noise="gaussian", seed=999,
                          solver_names=doc["matrix"]["solvers"], prereg_path=str(prereg))
    with pytest.raises(ProtocolError, match="023"):
        run_main_protocol(experiment_id="exp-pfdenoise-023")
    with pytest.raises(ProtocolError, match="历史归档"):
        run_main_protocol(experiment_id="exp-pfdenoise-004/gaussian/seed-7")


@needs_file_lock
def test_main_matrix_archives_preparation_failure_before_retry(tmp_path, monkeypatch):
    from pfdenoise import protocol

    doc = _prereg()
    doc["id"] = "exp-main-fixture"
    doc["matrix"].update(protocol="pfdenoise.main/1", solvers=["none"], dense_mult=1)
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(doc))
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        def fail(**kwargs):
            raise RuntimeError("preparation failed")
        patch.setattr(protocol, "run_main_protocol", fail)
        with pytest.raises(MatrixSpecError, match="单元失败"):
            run_matrix(prereg, out)
    cell = out / "gaussian/seed-7"
    assert "preparation failed" in (cell / "failure.json").read_text()
    assert not (cell / "complete.json").exists()
    result = run_matrix(prereg, out, resume=True)
    assert result["all_cells_recorded"]
    assert len(list(cell.glob("failure.previous.*.json"))) == 1


@needs_file_lock
def test_main_matrix_rejects_changed_fieldmate_before_resume_and_during_verify(
        tmp_path, monkeypatch):
    from pfdenoise import matrix_run

    doc = _prereg()
    doc["id"] = "exp-main-identity"
    doc["matrix"].update(protocol="pfdenoise.main/1", solvers=["none"], dense_mult=1)
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(doc))
    project = tmp_path / "fieldmate-project"
    (project / "fieldmate").mkdir(parents=True)
    source = project / "fieldmate" / "__init__.py"
    source.write_text("version = 1\n")
    (project / "pyproject.toml").write_text("[project]\nname = 'fixture'\n")

    def verify(project_prereg, results, verdict, fieldmate_project):
        verdict.write_text(json.dumps({"hypotheses": []}))
        return 0, ""

    monkeypatch.setattr(matrix_run, "verify_with_fieldmate", verify)
    out = tmp_path / "out"
    summary = run_matrix(prereg, out, fieldmate_project=project)
    assert summary["all_cells_recorded"]
    source.write_text("version = 2\n")
    with pytest.raises(MatrixSpecError, match="manifest 不匹配"):
        run_matrix(prereg, out, fieldmate_project=project, resume=True)
    source.write_text("version = 1\n")

    def changed_during_verify(project_prereg, results, verdict, fieldmate_project):
        source.write_text("version = 3\n")
        verdict.write_text(json.dumps({"hypotheses": []}))
        return 0, ""

    monkeypatch.setattr(matrix_run, "verify_with_fieldmate", changed_during_verify)
    with pytest.raises(MatrixSpecError, match="核验时改变"):
        run_matrix(prereg, out, fieldmate_project=project, resume=True)
    summary = json.loads((out / "summary.json").read_text())
    assert not summary["all_cells_recorded"]


@needs_file_lock
def test_main_matrix_rejects_replaced_external_binary_on_resume(tmp_path, monkeypatch):
    from pfdenoise import protocol

    doc = _prereg()
    doc["id"] = "exp-main-ipol-identity"
    doc["matrix"].update(protocol="pfdenoise.main/1",
                         solvers=["none", "ipol_bilateral"], dense_mult=1)
    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps(doc))
    binary = tmp_path / "ipol"
    binary.write_text("#!/bin/sh\nexit 1\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PF_IPOL_BILATERAL", str(binary))
    out = tmp_path / "out"
    first = run_matrix(prereg, out)
    assert first["all_cells_recorded"]
    assert first["cells"][0]["failures"]
    binary.write_text("#!/bin/sh\nexit 2\n")
    with pytest.raises(MatrixSpecError, match="manifest 不匹配"):
        run_matrix(prereg, out, resume=True)
    binary.write_text("#!/bin/sh\nexit 1\n")
    original = protocol.run_main_protocol

    def changed_during_run(**kwargs):
        result = original(**kwargs)
        binary.write_text("#!/bin/sh\nexit 3\n")
        return result

    monkeypatch.setattr(protocol, "run_main_protocol", changed_during_run)
    with pytest.raises(MatrixSpecError, match="基准运行中改变"):
        run_matrix(prereg, out, resume=True, retry_failed=True)
