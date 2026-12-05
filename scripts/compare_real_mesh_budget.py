"""Compare real-mesh distance queries in separate child processes."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import trimesh

from pfdenoise.mesh_distance import point_mesh_distance
from pfdenoise.mesh_io import load_obj


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare_points(path, design, n):
    raw = path.read_bytes()
    if digest(raw) != design["input_sha256"]:
        raise ValueError("mesh digest mismatch")
    with tempfile.TemporaryDirectory(prefix="pfd-real-snapshot-") as temp:
        source = Path(temp) / "mesh.obj"
        source.write_bytes(raw)
        vertices, _, faces = load_obj(source)
        reference = trimesh.load_mesh(source, process=False, maintain_order=True)
    if faces is None or not isinstance(reference, trimesh.Trimesh):
        raise ValueError("one triangular mesh is required")
    if not np.array_equal(faces, reference.faces) or not np.array_equal(
            vertices, reference.vertices):
        raise ValueError("mesh parser outputs differ")
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("invalid mesh scale")
    vertices = (vertices - vertices.min(axis=0)) / diagonal
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("mesh has no positive area")
    seed = design["seed"]
    picked = np.random.default_rng(seed).choice(len(faces), n, p=areas / areas.sum())
    bary = np.random.default_rng(seed + 1).random((n, 2))
    reflected = bary.sum(axis=1) > 1
    bary[reflected] = 1 - bary[reflected]
    chosen = triangles[picked]
    points = (chosen[:, 0] + bary[:, :1] * (chosen[:, 1] - chosen[:, 0])
              + bary[:, 1:] * (chosen[:, 2] - chosen[:, 0]))
    points += np.random.default_rng(seed + 2).normal(
        0, design["sigma_normalized"], points.shape)
    return vertices, faces, areas, points


def worker(path, design, method, n, output):
    vertices, faces, areas, points = prepare_points(path, design, n)
    model = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    start = time.perf_counter()
    if method == "project":
        distances = point_mesh_distance(
            points, vertices, faces, point_block=design["project_point_block"],
            face_block=design["project_face_block"],
        )
    elif method == "trimesh_rtree":
        _, distances, _ = trimesh.proximity.closest_point(model, points)
    elif method == "trimesh_naive":
        _, distances, _ = trimesh.proximity.closest_point_naive(model, points)
    else:
        raise ValueError("unknown method")
    seconds = time.perf_counter() - start
    np.save(output, distances, allow_pickle=False)
    return {
        "method": method, "points": n, "vertices": len(vertices), "faces": len(faces),
        "zero_area_faces": int(np.count_nonzero(areas == 0)),
        "point_sha256_float64_native": digest(points.tobytes()),
        "reference_prefix_sha256": digest(points[:design["reference_points"]].tobytes()),
        "distance_sha256_float64_native": digest(distances.tobytes()),
        "seconds": seconds, "finite": bool(np.isfinite(distances).all()),
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_unit": "bytes on macOS, KiB on Linux; whole child process",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", nargs=3, metavar=("METHOD", "N", "OUTPUT"))
    args = parser.parse_args()
    design_raw = args.design.read_bytes()
    design = json.loads(design_raw)
    if args.worker:
        method, n, output = args.worker
        result = worker(args.mesh, design, method, int(n), Path(output))
        print(json.dumps(result, allow_nan=False))
        return
    if args.out is None or args.out.exists():
        raise SystemExit("Specify an output path that does not exist")
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "pfdenoise/mesh_distance.py",
               root / "pfdenoise/mesh_io.py"]
    hashes = {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources}
    cases = [(method, n) for n in design["point_counts"]
             for method in ("project", "trimesh_rtree")]
    cases.append(("trimesh_naive", design["reference_points"]))
    results, arrays = [], {}
    with tempfile.TemporaryDirectory(prefix="pfd-real-budget-") as temp:
        for index, (method, n) in enumerate(cases):
            output = Path(temp) / f"distance-{index}.npy"
            cmd = [sys.executable, str(sources[0]), "--mesh", str(args.mesh.resolve()),
                   "--design", str(args.design.resolve()), "--worker", method, str(n),
                   str(output)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode:
                raise RuntimeError(f"{method}/{n} failed: {proc.stderr[-1500:]}")
            result = json.loads(proc.stdout)
            values = np.load(output, allow_pickle=False)
            if digest(values.tobytes()) != result["distance_sha256_float64_native"]:
                raise ValueError("child distance output digest mismatch")
            results.append(result)
            arrays[method, n] = values
    if (args.design.read_bytes() != design_raw
            or hashes != {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources}):
        raise RuntimeError("design or code changed during measurement")
    if len({r["reference_prefix_sha256"] for r in results}) != 1:
        raise ValueError("reference query points differ")
    comparisons = {}
    for n in design["point_counts"]:
        error = np.abs(arrays["project", n] - arrays["trimesh_rtree", n])
        comparisons[str(n)] = {"max_abs": float(error.max()),
                               "p95_abs": float(np.quantile(error, .95))}
    ref = design["reference_points"]
    naive_error = np.abs(arrays["project", design["point_counts"][0]][:ref]
                         - arrays["trimesh_naive", ref])
    # Select the largest differences after seeing the results as a diagnostic.
    largest_n = max(design["point_counts"])
    differences = np.abs(arrays["project", largest_n] - arrays["trimesh_rtree", largest_n])
    indices = np.argsort(differences)[-8:][::-1]
    vertices, faces, _, points = prepare_points(args.mesh, design, largest_n)
    expected_hash = next(row["point_sha256_float64_native"] for row in results
                         if row["method"] == "project" and row["points"] == largest_n)
    if digest(points.tobytes()) != expected_hash:
        raise ValueError("diagnostic point set differs")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    _, diagnostic_naive, _ = trimesh.proximity.closest_point_naive(mesh, points[indices])
    diagnostics = [
        {"index": int(index), "project": float(arrays["project", largest_n][index]),
         "rtree": float(arrays["trimesh_rtree", largest_n][index]),
         "naive": float(naive)}
        for index, naive in zip(indices, diagnostic_naive)
    ]
    tolerance = design["comparison_tolerance_normalized"]
    for n in design["point_counts"]:
        errors = np.abs(arrays["project", n] - arrays["trimesh_rtree", n])
        comparisons[str(n)]["above_tolerance"] = int(np.count_nonzero(errors > tolerance))
    if (args.design.read_bytes() != design_raw
            or hashes != {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources}):
        raise RuntimeError("design or code changed during diagnostic")
    report = {
        "design_sha256": digest(design_raw), "input_sha256": design["input_sha256"],
        "source_sha256": hashes, "python": platform.python_version(),
        "platform": platform.platform(), "numpy": np.__version__,
        "trimesh": trimesh.__version__,
        "scipy": version("scipy"), "rtree": version("rtree"),
        "cases": results, "project_vs_rtree": comparisons,
        "project_vs_naive": {"count": ref, "max_abs": float(naive_error.max()),
                             "p95_abs": float(np.quantile(naive_error, .95))},
        "posthoc_largest_rtree_differences": diagnostics,
        "tolerance_normalized": design["comparison_tolerance_normalized"],
        "limitations": ("One reconstructed development object; R-tree includes first index "
                        "build; trimesh naive is checked on the first 160 points only."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"cases": results, "project_vs_rtree": comparisons,
                      "project_vs_naive": report["project_vs_naive"]}))


if __name__ == "__main__":
    main()
