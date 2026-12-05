import hashlib
import json

import numpy as np
import pytest

from pfdenoise import confirm_fixture_matrix as matrix
from pfdenoise.matrix_run import MatrixSpecError, _matrix_lock
from pfdenoise.mesh_io import save_ply

try:
    import fcntl
except ImportError:  # Windows 没有 fcntl；包内对这种平台本来就声明"矩阵运行不可用"
    fcntl = None

needs_file_lock = pytest.mark.skipif(fcntl is None, reason="矩阵运行依赖 fcntl 文件锁")


def _setup(tmp_path):
    mesh = tmp_path / "mesh.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(mesh, vertices, faces=np.array([[0, 1, 2]]))
    design = {
        "schema": "pfdenoise.confirm-fixture/1", "object_id": "development-plane",
        "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
        "distance_backend": "tree",
        "cells": [{"role": role, "n": 64, "noise": "gaussian", "seed": 31}
                  for role in ("primary", "plane_degradation", "bilayer_cross")],
    }
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    return path, mesh


@needs_file_lock
def test_interrupted_fixture_resume_matches_fresh_run(tmp_path, monkeypatch):
    design, mesh = _setup(tmp_path)
    original = matrix.guard_fixture
    with monkeypatch.context() as patch:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt()
        patch.setattr(matrix, "guard_fixture", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.run_fixture_matrix(design, mesh, tmp_path / "resumed")
    result_path = tmp_path / "resumed/cells/0000/result.json"
    before = result_path.read_bytes()
    resumed = matrix.run_fixture_matrix(design, mesh, tmp_path / "resumed", resume=True)
    fresh = matrix.run_fixture_matrix(design, mesh, tmp_path / "fresh")
    assert result_path.read_bytes() == before
    assert resumed == fresh
    assert resumed["completed_cells"] == resumed["expected_cells"] == 3
    assert original is matrix.guard_fixture


@needs_file_lock
def test_fixture_refuses_tamper_and_changed_mesh(tmp_path):
    design, mesh = _setup(tmp_path)
    out = tmp_path / "out"
    matrix.run_fixture_matrix(design, mesh, out)
    result = out / "cells/0000/result.json"
    result.write_bytes(result.read_bytes() + b" ")
    with pytest.raises(MatrixSpecError, match="corrupt"):
        matrix.run_fixture_matrix(design, mesh, out, resume=True)
    mesh.write_bytes(mesh.read_bytes() + b" ")
    with pytest.raises(MatrixSpecError, match="mesh digest"):
        matrix.run_fixture_matrix(design, mesh, out, resume=True)


@needs_file_lock
def test_fixture_keeps_failed_attempt_then_retries(tmp_path, monkeypatch):
    design, mesh = _setup(tmp_path)
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise ValueError("solver failed")
        patch.setattr(matrix, "guard_fixture", fail)
        with pytest.raises(ValueError, match="solver failed"):
            matrix.run_fixture_matrix(design, mesh, out)
    folder = out / "cells/0001"
    assert (json.loads((folder / "failure.json").read_text())["error"]
            == "ValueError: solver failed")
    assert matrix.run_fixture_matrix(design, mesh, out, resume=True)["completed_cells"] == 3
    assert len(list(folder.glob("failure.previous.*.json"))) == 1


@needs_file_lock
def test_fixture_recovers_interruption_before_snapshot(tmp_path, monkeypatch):
    design, mesh = _setup(tmp_path)
    out = tmp_path / "out"
    with monkeypatch.context() as patch:
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt()
        patch.setattr(matrix, "_write_snapshot", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.run_fixture_matrix(design, mesh, out)
    assert (out / "manifest.json").exists()
    assert matrix.run_fixture_matrix(design, mesh, out, resume=True)["completed_cells"] == 3


@needs_file_lock
def test_fixture_rejects_concurrent_writer(tmp_path):
    design, mesh = _setup(tmp_path)
    out = tmp_path / "out"
    with _matrix_lock(out):
        with pytest.raises(MatrixSpecError, match="另一矩阵运行"):
            matrix.run_fixture_matrix(design, mesh, out)
