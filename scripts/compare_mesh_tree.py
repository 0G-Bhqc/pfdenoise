"""Measure the tree and exhaustive mesh distance on the registered shoe points."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from compare_real_mesh_budget import prepare_points

from pfdenoise.mesh_distance import MeshDistanceTree, point_mesh_distance


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(mesh, base, design, method, count, output):
    vertices, faces, _, points = prepare_points(mesh, base, count)
    start = time.perf_counter()
    if method == "tree":
        tree = MeshDistanceTree(vertices, faces, leaf_size=design["leaf_size"])
        build = time.perf_counter() - start
        start = time.perf_counter()
        distances = tree.query(points)
        query = time.perf_counter() - start
        start = time.perf_counter()
        warm = tree.query(points)
        warm_seconds = time.perf_counter() - start
        if not np.array_equal(distances, warm):
            raise ValueError("warm query differs")
    elif method == "exhaustive":
        build = 0.0
        distances = point_mesh_distance(points, vertices, faces)
        query = time.perf_counter() - start
        warm_seconds = None
    else:
        model = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        _, distances, _ = trimesh.proximity.closest_point_naive(model, points)
        build = 0.0
        query = time.perf_counter() - start
        warm_seconds = None
    np.save(output, distances, allow_pickle=False)
    return {
        "method": method, "count": count, "build_seconds": build,
        "query_seconds": query, "warm_query_seconds": warm_seconds,
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "points_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
        "distances_sha256": hashlib.sha256(distances.tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", nargs=3, metavar=("METHOD", "COUNT", "ARRAY"))
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    base_path = args.design.parent / design["base_design"]
    base = json.loads(base_path.read_text())
    if args.worker:
        method, count, array = args.worker
        print(json.dumps(worker(args.mesh, base, design, method, int(count), array)))
        return
    if args.output.exists():
        raise SystemExit("output already exists")
    source_paths = [Path(__file__), Path("pfdenoise/mesh_distance.py"),
                    Path("pfdenoise/mesh_io.py"), Path("scripts/compare_real_mesh_budget.py"),
                    args.design, base_path, args.mesh]
    hashes = {str(path): sha(path) for path in source_paths}
    results = []
    comparisons = []
    with tempfile.TemporaryDirectory(prefix="mesh-tree-") as temp:
        def run(method, count, name):
            array = Path(temp) / f"{name}.npy"
            command = [sys.executable, str(Path(__file__).resolve()), "--mesh",
                       str(args.mesh.resolve()), "--design", str(args.design.resolve()),
                       "--output", str(args.output.resolve()), "--worker",
                       method, str(count), str(array)]
            process = subprocess.run(command, capture_output=True, text=True, check=True)
            row = json.loads(process.stdout)
            values = np.load(array, allow_pickle=False)
            if hashlib.sha256(values.tobytes()).hexdigest() != row["distances_sha256"]:
                raise ValueError("distance digest mismatch")
            results.append(row)
            return row, values

        for count in design["point_counts"]:
            for repetition in range(design["repetitions"]):
                order = ["tree", "exhaustive"]
                if repetition % 2:
                    order.reverse()
                cases = {method: run(method, count, f"{count}-{repetition}-{method}")
                         for method in order}
                tree_row, tree = cases["tree"]
                ref_row, ref = cases["exhaustive"]
                if tree_row["points_sha256"] != ref_row["points_sha256"]:
                    raise ValueError("points differ")
                error = np.abs(tree - ref)
                comparisons.append({
                    "count": count, "repetition": repetition,
                    "max_abs": float(error.max()),
                    "p95_abs": float(np.quantile(error, .95)),
                    "p99_abs": float(np.quantile(error, .99)),
                    "above_tolerance": int(np.count_nonzero(
                        error > design["tolerance_normalized"])),
                })
                print(f"completed {count} points repetition {repetition + 1}", flush=True)
            count_ref = design["reference_points"]
            _, naive = run("naive", count_ref, f"{count}-naive")
            error = np.abs(tree[:count_ref] - naive)
            comparisons.append({"count": count, "independent_points": count_ref,
                                "independent_max_abs": float(error.max())})
    if hashes != {str(path): sha(path) for path in source_paths}:
        raise ValueError("input or code changed during benchmark")
    report = {"hashes": hashes, "python": platform.python_version(),
              "platform": platform.platform(), "numpy": np.__version__,
              "trimesh": trimesh.__version__, "results": results,
              "comparisons": comparisons,
              "rss_unit": "bytes on macOS, KiB on Linux"}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
