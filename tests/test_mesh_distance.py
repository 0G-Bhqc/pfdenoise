import numpy as np
import pytest

from pfdenoise.mesh_distance import MeshDistanceTree, point_mesh_distance


def test_triangle_interior_edge_vertex_and_degenerate():
    vertices = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [2., 0, 0]])
    points = np.array([[.25, .25, 2], [.5, -.5, 0], [-1, -1, 0], [1.5, 1, 0]])
    got = point_mesh_distance(
        points, vertices, [[0, 1, 2], [0, 1, 3]], point_block=1, face_block=1
    )
    assert np.allclose(got, [2, .5, np.sqrt(2), 1])


def test_distance_preserves_rigid_motion_scale_and_blocks():
    rng = np.random.default_rng(51)
    vertices = rng.normal(size=(20, 3))
    faces = np.array([[i, i+1, i+2] for i in range(0, 18, 3)])
    points = rng.normal(size=(15, 3))
    baseline = point_mesh_distance(points, vertices, faces)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = np.array([3., -2., 1.])
    transformed = point_mesh_distance(
        2 * points @ rotation + shift, 2 * vertices @ rotation + shift,
        faces, point_block=3, face_block=2,
    )
    assert np.allclose(transformed, 2 * baseline, atol=1e-12)


def test_thin_triangle_outside_points_do_not_project_inside():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1e-10, 0.]])
    points = np.array([[.75, .5e-10, 0.], [.75, 1e-10, 0.],
                       [.75, 2e-10, 0.]])
    distances = point_mesh_distance(points, vertices, [[0, 1, 2]])
    assert distances == pytest.approx([0., .25e-10, 1.25e-10], abs=1e-20)


def test_reject_invalid_mesh_and_allow_empty_points():
    v = np.zeros((3, 3))
    assert point_mesh_distance(np.empty((0, 3)), v, [[0, 1, 2]]).shape == (0,)
    with pytest.raises(ValueError):
        point_mesh_distance([[0, 0, 0]], v, [[0, 1, 3]])
    with pytest.raises(ValueError):
        point_mesh_distance([[0, 0, 0]], v, [[0., 1., 2.]])


def test_tree_matches_exhaustive_on_degenerate_and_random_faces():
    rng = np.random.default_rng(917)
    vertices = rng.normal(size=(120, 3))
    faces = rng.integers(0, len(vertices), size=(180, 3))
    faces[:2] = [[0, 0, 0], [1, 2, 2]]
    points = np.concatenate((rng.normal(size=(100, 3)), vertices[:5]))
    tree = MeshDistanceTree(vertices, faces, leaf_size=7)
    expected = point_mesh_distance(points, vertices, faces)
    assert tree.query(points) == pytest.approx(expected, abs=1e-12)
    assert tree.query(np.empty((0, 3))).shape == (0,)
    with pytest.raises(ValueError):
        tree.query([[np.nan, 0, 0]])


def test_tree_keeps_a_snapshot_of_mesh():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2]])
    tree = MeshDistanceTree(vertices, faces, leaf_size=1)
    vertices[:] = 50
    faces[:] = 0
    assert tree.query([[0.25, 0.25, 1]]) == pytest.approx([1])


@pytest.mark.parametrize("scale", [1e-6, 1., 1e6])
def test_tree_thin_faces_and_layers_at_multiple_scales(scale):
    vertices = scale * np.array([
        [0., 0., 0.], [1., 0., 0.], [1., 1e-10, 0.],
        [0., 0., 1e-7], [1., 0., 1e-7], [0., 1., 1e-7],
        [3., 0., 0.], [4., 0., 0.], [5., 0., 0.],
    ])
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 0, 0]])
    points = scale * np.array([
        [.75, 1e-10, 0.], [.75, 2e-10, 0.], [.25, .25, 1e-7],
        [.25, .25, 0.], [4., 1., 0.], [0., 0., 0.],
    ])
    expected = point_mesh_distance(points, vertices, faces)
    result = MeshDistanceTree(vertices, faces, leaf_size=1).query(points)
    assert result / scale == pytest.approx(expected / scale, abs=1e-12)
    assert result[0] / scale == pytest.approx(.25e-10, abs=1e-20)
