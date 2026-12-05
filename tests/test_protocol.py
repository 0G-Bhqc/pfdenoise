"""主协议：解析距离、真值法向隔离、噪声尺度，以及不能回填历史实验。"""

import json

import numpy as np
import pytest

from pfdenoise.metrics import evaluate
from pfdenoise.noise import AnisoIndep, displacement_rms, make_noise
from pfdenoise.prereg_lock import PreregLockError, resolve_run
from pfdenoise.protocol import ProtocolError, prepare_observation, run_main_protocol
from pfdenoise.shapes import (
    VERIFIED_SHAPES,
    make_shape,
    source_layer_distance,
    superquadric_implicit,
    surface_distance,
)
from pfdenoise.solvers import xyz_bilateral


@pytest.mark.parametrize("shape", VERIFIED_SHAPES)
def test_verified_samples_lie_on_the_analytic_surface(shape):
    P, _, _, _ = make_shape(shape, 400, seed=1)
    dist = surface_distance(shape, P)
    assert dist.max() < 1e-8


def test_superquadric_sampling_includes_the_interior():
    P, _, _, _ = make_shape("superquadric", 400, seed=0)
    implicit = superquadric_implicit(P)
    assert implicit.max() <= 1.0 + 1e-8
    assert (implicit < 0.95).mean() > 0.2


def test_protocol_rejects_unverified_geometry_and_historical_ids():
    with pytest.raises(ProtocolError, match="superquadric"):
        prepare_observation("superquadric", 50, "gaussian", 0)
    with pytest.raises(ProtocolError, match="bumpy"):
        prepare_observation("bumpy", 50, "gaussian", 0)
    with pytest.raises(ProtocolError, match="历史归档"):
        run_main_protocol(n=40, experiment_id="exp-pfdenoise-005",
                          solver_names=["none"], verbose=False)


def test_point_to_cloud_uses_the_dense_cloud_index():
    """P_ref 的最近邻和 ref_dense 的最近邻故意不同，旧索引会量错。"""
    est = np.array([[0.0, 0.0, 0.2]])
    P_ref = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    dense = np.array([[0.0, 0.0, 1.0]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    metrics = evaluate(est, P_ref, normals, ref_dense=dense)
    assert metrics["p2c"] == pytest.approx(0.8)
    assert metrics["p2m"] == pytest.approx(0.8)
    assert metrics["p2m_is"] == "point_to_cloud"
    assert metrics["thickness"] == pytest.approx(0.2)


def test_protocol_passes_estimated_normals_not_the_reference():
    seen = {}

    def spy(P, N, **kw):
        seen["N"] = np.array(N, copy=True)
        return np.array(P, copy=True)

    obs = prepare_observation("sphere", 180, "gaussian", 7)
    doc = run_main_protocol(
        shape="sphere", n=180, noise="gaussian", seed=7,
        solver_names=["spy"], solver_overrides={"spy": spy}, verbose=False,
    )
    from pfdenoise.metrics import estimate_normals
    assert np.allclose(seen["N"], estimate_normals(obs["Pn"]))
    assert not np.allclose(seen["N"], obs["N_ref"])
    assert doc["rows"][0]["normal_source"] == "estimated"
    assert "p2s" in doc["rows"][0]
    assert doc["schema"] == "pfdenoise.fieldmate.results/2"
    assert doc["config"]["config_sha256"]
    assert doc["noise_record"]["displacement_rms"] > 0


def test_repeated_protocol_metrics_match():
    kw = dict(shape="plane", n=80, noise="gaussian", seed=3,
              solver_names=["none"], verbose=False)
    a = run_main_protocol(**kw)
    b = run_main_protocol(**kw)
    assert a["config"]["config_sha256"] == b["config"]["config_sha256"]
    assert a["noise_record"]["noisy_sha256"] == b["noise_record"]["noisy_sha256"]
    assert a["rows"][0]["p2s"] == b["rows"][0]["p2s"]
    assert a["rows"][0]["chamfer"] == b["rows"][0]["chamfer"]


def test_solver_failure_is_not_written_as_numbers():
    def boom(P, N, **kw):
        raise RuntimeError("boom")

    doc = run_main_protocol(
        shape="sphere", n=40, noise="gaussian", seed=1,
        solver_names=["boom"], solver_overrides={"boom": boom}, verbose=False,
    )
    row = doc["rows"][0]
    assert row["error"].startswith("RuntimeError")
    assert "p2s" not in row
    assert "chamfer" not in row


def test_gaussian_rms_is_absolute_and_aniso_indep_is_uncorrelated():
    P, N, _, scale = make_shape("sphere", 8000, seed=0)
    noisy = make_noise("gaussian").apply(P, N, np.random.default_rng(0))
    rms = displacement_rms(P, noisy)
    assert rms == pytest.approx(0.01 * np.sqrt(3), rel=0.08)
    # 有限样本的 bbox 半宽略小于球半径，不能把 sigma 再除一次这个数。
    assert 0.9 < scale <= 1.0
    assert "绝对长度" in make_noise("gaussian").assumption_text()

    off = AnisoIndep(sigma_t=0.02, sigma_n=0.0).apply(P, N, np.random.default_rng(1)) - P
    assert np.abs(np.sum(off * N, axis=1)).max() < 1e-8
    from pfdenoise.noise import _NN
    _, nb = _NN(P).query(P, 3)
    nrm = np.linalg.norm(off, axis=1)
    cos_nb = np.sum(off * off[nb[:, 1]], axis=1) / (nrm * nrm[nb[:, 1]] + 1e-12)
    perm = np.random.default_rng(2).permutation(len(P))
    cos_rd = np.sum(off * off[perm], axis=1) / (nrm * nrm[perm] + 1e-12)
    assert abs(cos_nb.mean() - cos_rd.mean()) < 0.08


def test_xyz_bilateral_ignores_supplied_normals():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(70, 3))
    n1 = np.zeros_like(P)
    n1[:, 2] = 1.0
    n2 = np.zeros_like(P)
    n2[:, 0] = 1.0
    a = xyz_bilateral(P, n1, iters=1, sigma_s=0.5)
    b = xyz_bilateral(P, n2, iters=1, sigma_s=0.5)
    assert np.allclose(a, b)


def test_point_to_triangle_is_not_the_cloud_proxy():
    est = np.array([[0.0, 0.0, 1.0]])
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    # 最近顶点距离是 1，但若误用另一份点云索引会量到 5。
    cloud = np.array([[0.0, 0.0, 6.0]])
    normals = np.array([[0.0, 0.0, 1.0]])
    metrics = evaluate(est, cloud, normals, triangles=(vertices, faces))
    assert metrics["p2t"] == pytest.approx(1.0)
    assert metrics["p2t_is"] == "point_to_triangle"
    assert metrics["p2c"] == pytest.approx(5.0)
    assert metrics["p2m_is"] == "point_to_cloud"


def test_mesh_metric_handles_thin_and_degenerate_faces():
    from pfdenoise.metrics import point_to_triangles

    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1e-10, 0.]])
    point = np.array([[.75, 1e-10, 0.]])
    reference = np.array([[.75, 0., 0.]])
    normals = np.array([[0., 0., 1.]])
    metrics = evaluate(point, reference, normals, triangles=(vertices, [[0, 1, 2]]))
    assert metrics["p2t"] == pytest.approx(2.5e-11, abs=1e-20)
    assert point_to_triangles([[1.5, 1., 0.]], [[0., 0., 0.], [1., 0., 0.],
                                               [2., 0., 0.]], [[0, 1, 2]]) == pytest.approx([1.])
    assert point_to_triangles(point, vertices, []).size == 0
    with pytest.raises(ValueError, match="faces"):
        point_to_triangles(point, vertices, [[0, 1, -1]])
    with pytest.raises(ValueError, match="faces"):
        point_to_triangles(point, vertices, [[0., 1., 2.]])


def test_estimated_benchmark_does_not_pass_reference_normals():
    seen = {}

    def spy(P, N, **kw):
        seen["N"] = np.array(N, copy=True)
        return np.array(P, copy=True)

    import pfdenoise as pfd
    from pfdenoise.metrics import estimate_normals
    from pfdenoise.shapes import make_shape
    from pfdenoise.solvers import SOLVERS

    SOLVERS["spy"] = spy
    try:
        rows = pfd.run_benchmark(
            shape="sphere", n=80, noise="gaussian", seed=0,
            solver_names=["spy"], normal_source="estimated", verbose=False,
        )
    finally:
        del SOLVERS["spy"]
    P_ref, N_ref, _, _ = make_shape("sphere", 80, 0)
    from pfdenoise.benchmark import _obs
    from pfdenoise.noise import make_noise
    Pn, _, _ = _obs(P_ref, N_ref, make_noise("gaussian"), 1, "sphere", 0)
    assert np.allclose(seen["N"], estimate_normals(Pn))
    assert not np.allclose(seen["N"], N_ref)
    assert rows[0]["normal_source"] == "estimated"


def test_prereg_supplies_the_experiment_id_and_rejects_a_different_shape(tmp_path):
    path = tmp_path / "prereg.json"
    path.write_text(json.dumps({
        "id": "exp-pfdenoise-008",
        "reproduce": {"shape": "sphere", "n": 40, "noise": "gaussian", "seed": 7,
                      "solvers": ["none"]},
    }), encoding="utf-8")
    assert resolve_run(
        path, shape="sphere", n=40, noise="gaussian", seed=7,
        solvers=["none"], experiment_id=None,
    ) == "exp-pfdenoise-008"
    with pytest.raises(PreregLockError, match="shape"):
        resolve_run(
            path, shape="torus", n=40, noise="gaussian", seed=7,
            solvers=["none"], experiment_id=None,
        )


def test_protocol_rejects_changed_scoring_and_solver_options(tmp_path):
    path = tmp_path / "prereg.json"
    path.write_text(json.dumps({
        "id": "locked",
        "reproduce": {"dense_mult": 2, "solver_kwargs": {"none": {}}},
    }), encoding="utf-8")
    with pytest.raises(ProtocolError, match="dense_mult"):
        run_main_protocol(n=40, solver_names=["none"], prereg_path=path, verbose=False)
    with pytest.raises(ProtocolError, match="solver_kwargs"):
        run_main_protocol(n=40, solver_names=["none"], dense_mult=2,
                          prereg_path=path, verbose=False)


def test_protocol_binds_preregistration_bytes_read_before_execution(tmp_path):
    import hashlib

    path = tmp_path / "prereg.json"
    initial = b'{"id":"locked","reproduce":{"solvers":["spy"]}}'
    path.write_bytes(initial)

    def spy(points, normals):
        path.write_bytes(initial + b"\n")
        return points

    doc = run_main_protocol(n=40, solver_names=["spy"], solver_overrides={"spy": spy},
                            prereg_path=path, verbose=False)
    assert doc["prereg"]["sha256"] == hashlib.sha256(initial).hexdigest()
    assert doc["prereg"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()


def test_missing_ipol_binary_is_an_error(monkeypatch):
    monkeypatch.setenv("PF_IPOL_BILATERAL", "/no/such/bilateralfilter")
    from pfdenoise.ipol_external import ipol_bilateral
    with pytest.raises(RuntimeError, match="找不到 IPOL"):
        ipol_bilateral(np.zeros((8, 3)), np.zeros((8, 3)))


def test_cross_layer_rate_counts_a_sheet_change():
    from pfdenoise.metrics import cross_layer_rate
    noisy = np.array([[0.0, 0.0, 0.05], [0.0, 0.2, -0.05]])
    layer = np.array([1, -1])
    moved = noisy.copy()
    moved[0, 2] = -0.05
    assert cross_layer_rate(moved, noisy, layer) == pytest.approx(0.5)


def test_crossed_bilayer_keeps_source_distance():
    points, _, _, _ = make_shape("bilayer", 20, seed=0)
    layer = np.where(points[:, 2] > 0, 1, -1)
    moved = points.copy()
    moved[layer > 0, 2] = -0.05
    assert surface_distance("bilayer", moved)[layer > 0].max() == pytest.approx(0.0)
    assert source_layer_distance(moved, layer)[layer > 0].min() == pytest.approx(0.1)


def test_protocol_keeps_original_layer_for_point_aligned_solver():
    obs = prepare_observation("bilayer", 300, "gaussian_hi", 7, dense_mult=1)
    layer = np.where(obs["P_ref"][:, 2] > 0, 1, -1)
    crossed = np.mean(np.where(obs["Pn"][:, 2] >= 0, 1, -1) != layer)
    assert crossed > 0
    row = run_main_protocol(shape="bilayer", n=300, noise="gaussian_hi", seed=7,
                            solver_names=["none"], dense_mult=1, verbose=False)["rows"][0]
    assert row["source_layer_cross_rate"] == pytest.approx(crossed)
    assert row["source_layer_p2s"] > row["p2s"]


def test_density_jump_thins_one_side_and_keeps_coordinates():
    P, N, _, _ = make_shape("sphere", 400, seed=1)
    model = make_noise("density_jump")
    out = model.apply(P, N, np.random.default_rng(3))
    again = model.apply(P, N, np.random.default_rng(3))
    assert model.preserves_index is False
    assert np.array_equal(out, again)
    def keys(Q):
        return set(map(tuple, np.round(Q, 10)))
    low = P[:, 0] < np.median(P[:, 0])
    assert keys(P[low]) <= keys(out)
    assert keys(out) < keys(P)


def test_unaligned_noise_omits_source_layer_metrics():
    doc = run_main_protocol(
        shape="bilayer", n=80, noise="density_jump", seed=1,
        solver_names=["none"], verbose=False,
    )
    row = doc["rows"][0]
    assert np.isfinite(row["p2s"])
    assert row["index_aligned"] is False
    assert "source_layer_cross_rate" not in row
    assert doc["noise_record"]["index_aligned"] is False
    assert doc["noise_record"]["displacement_rms"] is None
    assert doc["noise_record"]["n_noisy"] < 80


def test_oracle_benchmark_is_labeled():
    import pfdenoise as pfd
    rows = pfd.run_benchmark(shape="sphere", n=80, noise="gaussian", seed=0,
                             solver_names=["none"], verbose=False)
    assert rows[0]["normal_source"] == "oracle"
