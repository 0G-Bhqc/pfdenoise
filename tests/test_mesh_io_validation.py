"""Malformed mesh inputs must not silently change geometry or hang."""
import pytest

from pfdenoise.mesh_io import load_obj, load_ply


def test_ply_missing_header_terminates(tmp_path):
    path = tmp_path / "truncated.ply"
    path.write_bytes(b"ply\nformat ascii 1.0\n")
    with pytest.raises(ValueError, match="end_header"):
        load_ply(path)


def test_ply_rejects_incomplete_and_nontriangular_faces(tmp_path):
    path = tmp_path / "mesh.ply"
    header = ("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
              "property float y\nproperty float z\nelement face 1\n"
              "property list uchar int vertex_indices\nend_header\n")
    vertices = "0 0 0\n1 0 0\n0 1 0\n"
    for face in ("4 0 1 2 2\n", "3 0 1 4\n", ""):
        path.write_text(header + vertices + face)
        with pytest.raises(ValueError, match="PLY 面"):
            load_ply(path)
    path.write_text(header + vertices + "3 0 1 2\n")
    _, _, faces = load_ply(path)
    assert faces.tolist() == [[0, 1, 2]]


def test_binary_ply_with_faces_is_explicitly_rejected(tmp_path):
    path = tmp_path / "mesh.ply"
    path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nelement face 1\nend_header\n")
    with pytest.raises(ValueError, match="二进制 PLY"):
        load_ply(path)


def test_obj_rejects_polygons_and_invalid_indices(tmp_path):
    path = tmp_path / "mesh.obj"
    vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
    for face in ("f 1 2 3 1\n", "f 0 2 3\n", "f 1 2 4\n"):
        path.write_text(vertices + face)
        with pytest.raises(ValueError, match="OBJ 面"):
            load_obj(path)
    path.write_text(vertices + "f -3 -2 -1\n")
    _, _, faces = load_obj(path)
    assert faces.tolist() == [[0, 1, 2]]


def test_binary_ply_triangles_with_face_scalar_and_truncation(tmp_path):
    import struct

    import numpy as np
    path = tmp_path / "triangles.ply"
    header = (b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
              b"property float x\nproperty float y\nproperty float z\n"
              b"element face 1\nproperty uchar material\n"
              b"property list uchar int vertex_indices\nend_header\n")
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4').tobytes()
    face = struct.pack('<BBiii', 5, 3, 0, 1, 2)
    path.write_bytes(header + vertices + face)
    points, _, faces = load_ply(path)
    assert np.allclose(points, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert faces.tolist() == [[0, 1, 2]]
    path.write_bytes(header + vertices + face[:-1])
    with pytest.raises(ValueError, match="数据不完整"):
        load_ply(path)
    path.write_bytes(header + vertices + struct.pack('<BBiii', 5, 3, 0, 1, 4))
    with pytest.raises(ValueError, match="索引越界"):
        load_ply(path)


def test_ascii_ply_face_scalar_properties_and_element_order(tmp_path):
    path = tmp_path / "mesh.ply"
    header = ("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
              "property float y\nproperty float z\nelement face 1\n"
              "property uchar material\nproperty list uchar int vertex_indices\n"
              "property float quality\nend_header\n")
    vertices = "0 0 0\n1 0 0\n0 1 0\n"
    path.write_text(header + vertices + "7 3 0 1 2 0.5\n")
    _, _, faces = load_ply(path)
    assert faces.tolist() == [[0, 1, 2]]
    for face in ("7 3 0 1 2\n", "7 3 0 1 2 0.5 9\n"):
        path.write_text(header + vertices + face)
        with pytest.raises(ValueError, match="PLY 面"):
            load_ply(path)

    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "element edge 1\nproperty int vertex1\nend_header\n0 0 0\n0\n"
    )
    with pytest.raises(ValueError, match="元素顺序"):
        load_ply(path)


def test_mesh_loaders_reject_nonfinite_vertices(tmp_path):
    obj = tmp_path / "invalid.obj"
    obj.write_text("v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises(ValueError, match="有限"):
        load_obj(obj)
    ply = tmp_path / "invalid.ply"
    ply.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                   "property float y\nproperty float z\nend_header\nnan 0 0\n")
    with pytest.raises(ValueError, match="有限"):
        load_ply(ply)
