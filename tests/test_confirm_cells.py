import hashlib

import numpy as np
import pytest

from pfdenoise.confirm_cells import guard_fixture, mesh_primary_fixture
from pfdenoise.mesh_io import save_ply
from pfdenoise.protocol import prepare_observation


def test_mesh_primary_fixture_uses_same_outputs_as_full_report(tmp_path):
    path = tmp_path / "fixture.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2], [0, 2, 3]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    kwargs = dict(object_id="fixture", expected_sha256=digest, n=64,
                  noise="gaussian", seed=31)
    tree, report = mesh_primary_fixture(path, **kwargs, distance_backend="tree")
    exhaustive, _ = mesh_primary_fixture(path, **kwargs)
    values = {row["solver"]: row["p2t"] for row in report["rows"]}
    assert tree["p2s_none"] == values["none"]
    assert tree["p2s_fixed_quadric"] == values["fixed_quadric"]
    assert tree == exhaustive
    assert report["role"] == "development only"
    with pytest.raises(ValueError, match="SHA-256"):
        mesh_primary_fixture(path, **{**kwargs, "expected_sha256": "0" * 64})


def test_guard_fixtures_bind_to_paired_observation_and_source_layer():
    for role in ("plane_degradation", "bilayer_cross"):
        row, evidence = guard_fixture(role, n=64, noise="gaussian", seed=31)
        repeated, evidence2 = guard_fixture(role, n=64, noise="gaussian", seed=31)
        assert row == repeated
        assert evidence == evidence2
        assert len(evidence["output_sha256"]["none"]) == 64
        if role == "bilayer_cross":
            observation = prepare_observation("bilayer", 64, "gaussian", 31, dense_mult=1)
            layer = np.where(observation["P_ref"][:, 2] > 0, 1, -1)
            expected = np.mean(np.where(observation["Pn"][:, 2] >= 0, 1, -1) != layer)
            assert row["cross_none"] == expected
        else:
            assert row["p2s_none"] >= 0
    with pytest.raises(ValueError, match="unknown guard"):
        guard_fixture("unknown", n=64, noise="gaussian", seed=31)
    with pytest.raises(ValueError, match="only gaussian"):
        guard_fixture("bilayer_cross", n=64, noise="aniso", seed=31)


def test_guard_fixture_refuses_failed_or_unaligned_solver(monkeypatch):
    from pfdenoise import confirm_cells

    def bad_solver(points, normals):
        return points[:-1]

    monkeypatch.setattr(confirm_cells, "get_solver", lambda name: bad_solver)
    with pytest.raises(ValueError, match="unaligned"):
        guard_fixture("bilayer_cross", n=64, noise="gaussian", seed=31)


def test_fixture_rows_feed_statistics_and_missing_guard_cannot_pass(tmp_path):
    from pathlib import Path

    from pfdenoise.confirm_lock import _judge_statistics, load_protocol

    # 内置副本：来源与 SHA-256 见 tests/fixtures/fieldmate/PROVENANCE.txt。
    prereg = Path(__file__).parent / "fixtures/fieldmate" / (
        "prereg_exp-pfdenoise-023_fixed_quadric_confirm.json"
    )
    doc = load_protocol(prereg)
    doc["primary"].update(objects=[{"id": "fixture"}], n=[64],
                          noises=["gaussian"], seeds=[31])
    for spec in doc["guardrails"].values():
        spec.update(n=[64], noises=["gaussian"], seeds=[31])
    path = tmp_path / "plane.ply"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    save_ply(path, vertices, faces=np.array([[0, 1, 2]]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    primary, _ = mesh_primary_fixture(
        path, object_id="fixture", expected_sha256=digest, n=64, noise="gaussian", seed=31
    )
    plane, _ = guard_fixture("plane_degradation", n=64, noise="gaussian", seed=31)
    layer, _ = guard_fixture("bilayer_cross", n=64, noise="gaussian", seed=31)
    result = _judge_statistics(doc, [primary, plane, layer])
    assert result["primary"]["n_objects"] == 1
    assert "mean_relative_vs_input" in result["plane_degradation"]
    assert "mean_increase" in result["bilayer_cross"]
    incomplete = _judge_statistics(doc, [primary, plane])
    assert incomplete["accepted"] is False
    assert incomplete["bilayer_cross"]["pass"] is False
