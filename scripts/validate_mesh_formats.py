"""Cross-check three serializations of a real triangular development mesh."""

import argparse
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import trimesh

from pfdenoise.mesh_distance import point_mesh_distance
from pfdenoise.mesh_io import load_point_cloud


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to overwrite existing report")

    # Freeze the point generation and tolerances before comparison.
    seed = 20261112
    tolerance = 1e-6
    count = 160
    mesh = trimesh.load_mesh(args.mesh, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("expected a nonempty triangular mesh")
    diagonal = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    if diagonal <= 0:
        raise ValueError("mesh has zero extent")
    origin = mesh.vertices.min(axis=0)
    normalized = (mesh.vertices - origin) / diagonal
    rng = np.random.default_rng(seed)
    points = rng.uniform(normalized.min(axis=0) - 0.1,
                         normalized.max(axis=0) + 0.1, size=(count, 3))
    results = {}
    with tempfile.TemporaryDirectory(prefix="pfd-formats-") as temp:
        temp_path = Path(temp)
        formats = {
            "ascii_ply": (
                "mesh-ascii.ply", trimesh.exchange.ply.export_ply(mesh, encoding="ascii")
            ),
            "binary_ply": (
                "mesh-binary.ply",
                trimesh.exchange.ply.export_ply(mesh, encoding="binary_little_endian"),
            ),
            "obj": (
                "mesh.obj",
                trimesh.exchange.obj.export_obj(
                    mesh, include_normals=False, include_color=False, include_texture=False
                ),
            ),
        }
        for name, (filename, content) in formats.items():
            path = temp_path / filename
            raw = content.encode("utf-8") if isinstance(content, str) else content
            path.write_bytes(raw)
            vertices, _, faces = load_point_cloud(path)
            reference = trimesh.load_mesh(path, process=False, maintain_order=True)
            if not isinstance(reference, trimesh.Trimesh) or faces is None:
                raise ValueError(f"{name}: expected one triangular mesh")
            topology_equal = np.array_equal(faces, reference.faces)
            if vertices.shape != reference.vertices.shape or not topology_equal:
                raise ValueError(f"{name}: parsed mesh topology differs")
            parse_error = float(np.max(np.abs(vertices - reference.vertices))) / diagonal
            ours = (vertices - origin) / diagonal
            reference_vertices = (reference.vertices - origin) / diagonal
            reference_mesh = trimesh.Trimesh(vertices=reference_vertices, faces=reference.faces,
                                            process=False)
            start = time.perf_counter()
            actual = point_mesh_distance(points, ours, faces)
            our_seconds = time.perf_counter() - start
            start = time.perf_counter()
            _, expected, _ = trimesh.proximity.closest_point_naive(reference_mesh, points)
            reference_seconds = time.perf_counter() - start
            errors = np.abs(actual - expected)
            results[name] = {
                "file_sha256": digest(raw),
                "vertices": len(vertices),
                "faces": len(faces),
                "topology_equal": topology_equal,
                "parse_max_abs_normalized": parse_error,
                "distance_max_abs_normalized": float(errors.max()),
                "distance_p95_abs_normalized": float(np.quantile(errors, .95)),
                "seconds": {"pfdenoise": our_seconds, "trimesh_naive": reference_seconds},
                "passed": max(parse_error, float(errors.max())) <= tolerance,
            }
    root = Path(__file__).resolve().parents[1]
    report = {
        "role": "development mesh, never an independent confirmation object",
        "input_sha256": digest(args.mesh.read_bytes()),
        "seed": seed,
        "point_count": count,
        "points_sha256_float64_native": digest(points.tobytes()),
        "tolerance_normalized": tolerance,
        "normalization": (
            "translate by original coordinate minimum, divide by original bounding-box diagonal"
        ),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "trimesh": trimesh.__version__,
        "script_sha256": digest(Path(__file__).read_bytes()),
        "mesh_io_sha256": digest((root / "pfdenoise/mesh_io.py").read_bytes()),
        "mesh_distance_sha256": digest((root / "pfdenoise/mesh_distance.py").read_bytes()),
        "formats": results,
        "passed": all(item["passed"] for item in results.values()),
        "limits": (
            "One reconstructed object and derived serializations; box-distributed points; "
            "no independent confirmation or large-mesh performance claim."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "formats": results}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
