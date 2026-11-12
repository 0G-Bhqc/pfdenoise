"""Compare tree, exhaustive and independent distances on the development drill."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import trimesh

from pfdenoise.mesh_distance import MeshDistanceTree, point_mesh_distance
from pfdenoise.mesh_io import load_ply

EXPECTED = "b47bef76b4a890b8e7186eb3abdb28c137ae1804f1a31bcd8ded26405159b84e"
SEED = 20261111
COUNT = 2000
REFERENCE_COUNT = 160
TOLERANCE = 1e-6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("output already exists")
    raw = args.mesh.read_bytes()
    if digest(raw) != EXPECTED:
        raise ValueError("unexpected drill file digest")
    vertices, _, faces = load_ply(args.mesh)
    vertices = (vertices - vertices.min(axis=0)) / np.linalg.norm(np.ptp(vertices, axis=0))
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    picked = np.random.default_rng(SEED).choice(len(faces), COUNT, p=areas / areas.sum())
    bary = np.random.default_rng(SEED + 1).random((COUNT, 2))
    mask = bary.sum(axis=1) > 1
    bary[mask] = 1 - bary[mask]
    selected = triangles[picked]
    points = (selected[:, 0] + bary[:, :1] * (selected[:, 1] - selected[:, 0])
              + bary[:, 1:] * (selected[:, 2] - selected[:, 0]))
    points += np.random.default_rng(SEED + 2).normal(0, .01, points.shape)
    start = time.perf_counter()
    tree = MeshDistanceTree(vertices, faces)
    build = time.perf_counter() - start
    start = time.perf_counter()
    actual = tree.query(points)
    tree_seconds = time.perf_counter() - start
    start = time.perf_counter()
    expected = point_mesh_distance(points, vertices, faces)
    exhaustive_seconds = time.perf_counter() - start
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    _, independent, _ = trimesh.proximity.closest_point_naive(mesh, points[:REFERENCE_COUNT])
    errors = np.abs(actual - expected)
    independent_errors = np.abs(actual[:REFERENCE_COUNT] - independent)
    if args.mesh.read_bytes() != raw:
        raise ValueError("mesh changed during run")
    source = Path(__file__).resolve().parents[1] / "pfdenoise/mesh_distance.py"
    report = {
        "mesh_sha256": digest(raw), "vertices": len(vertices), "faces": len(faces),
        "point_count": COUNT, "seed": SEED,
        "points_sha256": digest(points.tobytes()),
        "tree_source_sha256": digest(source.read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "normalization": "bbox diagonal, componentwise minimum origin",
        "sampling": "area-weighted surface, Gaussian noise sigma 0.01",
        "tolerance": TOLERANCE, "max_abs": float(errors.max()),
        "p95_abs": float(np.quantile(errors, .95)),
        "p99_abs": float(np.quantile(errors, .99)),
        "above_tolerance": int(np.count_nonzero(errors > TOLERANCE)),
        "independent_count": REFERENCE_COUNT,
        "independent_max_abs": float(independent_errors.max()),
        "build_seconds": build, "tree_seconds": tree_seconds,
        "exhaustive_seconds": exhaustive_seconds,
        "python": platform.python_version(), "numpy": np.__version__,
        "trimesh": trimesh.__version__, "platform": platform.platform(),
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))
    if max(errors.max(), independent_errors.max()) > TOLERANCE:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
