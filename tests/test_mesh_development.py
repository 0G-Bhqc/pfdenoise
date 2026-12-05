import hashlib
import json

import numpy as np
import pytest

from pfdenoise.mesh_development import run_mesh_development
from pfdenoise.mesh_io import save_ply


def test_mesh_development_is_paired_and_reproducible(tmp_path):
    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2], [0, 2, 3], [0, 0, 1]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    first = run_mesh_development(path, expected_sha256=digest, n=64, noise="gaussian", seed=3)
    second = run_mesh_development(path, expected_sha256=digest, n=64, noise="gaussian", seed=3)
    assert first["zero_area_faces"] == 1
    assert first["clean_sha256"] == second["clean_sha256"]
    assert first["noisy_sha256"] == second["noisy_sha256"]
    assert first["normal_source"] == "estimated_from_noisy_coordinates"
    assert [row["solver"] for row in first["rows"]] == ["none", "fixed_plane", "fixed_quadric"]
    for a, b in zip(first["rows"], second["rows"]):
        assert "error" not in a
        assert a["output_sha256"] == b["output_sha256"]
        assert a["p2t"] == b["p2t"]
        assert a["n_out"] == 64
    assert first["rows"][0]["output_sha256"] == first["noisy_sha256"]


def test_mesh_development_rejects_changed_or_degenerate_input(tmp_path):
    path = tmp_path / "bad.ply"
    save_ply(path, np.zeros((3, 3)), faces=np.array([[0, 1, 2]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        run_mesh_development(path, expected_sha256="0" * 64, n=64, noise="gaussian", seed=3)
    with pytest.raises(ValueError, match="diagonal"):
        run_mesh_development(path, expected_sha256=digest, n=64, noise="gaussian", seed=3)


def test_mesh_development_parses_the_hashed_snapshot(tmp_path, monkeypatch):
    from pfdenoise import mesh_development

    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    original_loader = mesh_development.load_ply

    def replace_source_after_snapshot(snapshot):
        path.write_text("changed after reading")
        return original_loader(snapshot)

    monkeypatch.setattr(mesh_development, "load_ply", replace_source_after_snapshot)
    result = run_mesh_development(path, expected_sha256=digest, n=64, noise="gaussian", seed=3)
    assert result["input_sha256"] == digest
    assert all("error" not in row for row in result["rows"])


def test_development_tree_matches_exhaustive_metrics(tmp_path):
    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2], [0, 2, 3], [0, 0, 1]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    options = dict(expected_sha256=digest, n=100, noise="gaussian", seed=13)
    exhaustive = run_mesh_development(path, **options)
    tree = run_mesh_development(path, **options, distance_backend="tree")
    assert exhaustive["distance_backend"] == "exhaustive"
    assert tree["distance_backend"] == "tree"
    for left, right in zip(exhaustive["rows"], tree["rows"]):
        assert left["output_sha256"] == right["output_sha256"]
        assert left["p2t"] == pytest.approx(right["p2t"], abs=1e-15)
        assert left["p2t_p95"] == pytest.approx(right["p2t_p95"], abs=1e-15)
    gain = lambda rows: 1 - rows[2]["p2t"] / rows[0]["p2t"]  # noqa: E731
    assert gain(exhaustive["rows"]) == pytest.approx(gain(tree["rows"]), abs=1e-15)
    with pytest.raises(ValueError, match="distance_backend"):
        run_mesh_development(path, **options, distance_backend="unknown")


def test_optional_ipol_records_binary_and_rejects_replacement(tmp_path, monkeypatch):
    from pfdenoise import ipol_external, mesh_development

    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2]]))
    executable = tmp_path / "ipol"
    executable.write_bytes(b"first version")
    monkeypatch.setattr(ipol_external, "binary_path", lambda: executable)
    original = mesh_development.get_solver

    def solver(name):
        if name == "ipol_bilateral":
            return lambda points, normals: points[:-1]
        return original(name)

    monkeypatch.setattr(mesh_development, "get_solver", solver)
    options = dict(expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   n=64, noise="gaussian", seed=3, include_ipol=True)
    result = run_mesh_development(path, **options)
    assert result["rows"][-1]["solver"] == "ipol_bilateral"
    assert result["rows"][-1]["n_out"] == 63
    assert result["external_baseline"]["sha256"] == hashlib.sha256(b"first version").hexdigest()

    def changed_solver(name):
        if name == "ipol_bilateral":
            def change(points, normals):
                executable.write_bytes(b"replacement")
                return points
            return change
        return original(name)

    monkeypatch.setattr(mesh_development, "get_solver", changed_solver)
    with pytest.raises(RuntimeError, match="IPOL executable changed"):
        run_mesh_development(path, **options)


def test_optional_cgal_records_binary_and_rejects_replacement(tmp_path, monkeypatch):
    from pfdenoise import cgal_external

    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2]]))
    executable = tmp_path / "cgal"
    executable.write_bytes(b"first version")
    monkeypatch.setattr(cgal_external, "binary_path", lambda: executable)
    monkeypatch.setattr(cgal_external, "cgal_jet", lambda points, normals: points)
    options = dict(expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   n=64, noise="gaussian", seed=3, include_cgal=True)
    result = run_mesh_development(path, **options)
    assert result["rows"][-1]["solver"] == "cgal_jet"
    assert result["rows"][-1]["n_out"] == 64
    assert result["cgal_baseline"]["sha256"] == hashlib.sha256(b"first version").hexdigest()

    def change(points, normals):
        executable.write_bytes(b"replacement")
        return points

    monkeypatch.setattr(cgal_external, "cgal_jet", change)
    with pytest.raises(RuntimeError, match="CGAL Jet executable changed"):
        run_mesh_development(path, **options)


def test_cgal_runtime_snapshot_is_checked_before_and_after(tmp_path, monkeypatch):
    from pfdenoise import cgal_external, cgal_runtime

    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2]]))
    binary, runtime = tmp_path / "cgal", tmp_path / "runtime.json"
    binary.write_bytes(b"binary")
    runtime.write_text(json.dumps({"library": "expected"}))
    monkeypatch.setattr(cgal_external, "binary_path", lambda: binary)
    monkeypatch.setattr(cgal_external, "cgal_jet", lambda points, normals: points)
    calls = []

    def probe(_binary):
        calls.append(1)
        return {"library": "expected"}

    monkeypatch.setattr(cgal_runtime, "snapshot", probe)
    options = dict(expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   n=64, noise="gaussian", seed=3, include_cgal=True,
                   cgal_runtime_snapshot=runtime)
    result = run_mesh_development(path, **options)
    assert len(calls) == 2
    assert result["cgal_baseline"]["runtime_snapshot_sha256"] == hashlib.sha256(
        runtime.read_bytes()).hexdigest()
    calls.clear()

    def changed_probe(_binary):
        calls.append(1)
        return {"library": "expected" if len(calls) == 1 else "changed"}

    monkeypatch.setattr(cgal_runtime, "snapshot", changed_probe)
    with pytest.raises(RuntimeError, match="runtime snapshot changed"):
        run_mesh_development(path, **options)
