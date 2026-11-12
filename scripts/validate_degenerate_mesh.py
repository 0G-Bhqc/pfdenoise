"""Validate collinear, repeated-vertex and point faces against segment distances."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from pfdenoise.mesh_distance import point_mesh_distance


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to overwrite existing report")

    # Register the scale-normalized error bound and seed before generating cases.
    seed = 20261111
    tolerance = 1e-12
    rng = np.random.default_rng(seed)
    points = rng.uniform(-2, 2, size=(200, 3))
    cases = {
        "collinear": np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]]),
        "repeated_vertex": np.array([[0., 0, 0], [0., 0, 0], [2., 0, 0]]),
        "point": np.zeros((3, 3)),
    }
    results = {}
    for name, triangle in cases.items():
        expected_points = points.copy()
        expected_points[:, 0] -= np.clip(
            points[:, 0], triangle[:, 0].min(), triangle[:, 0].max()
        )
        expected = np.linalg.norm(expected_points, axis=1)
        for scale in (1e-6, 1., 1e6):
            started = time.perf_counter()
            actual = point_mesh_distance(points * scale, triangle * scale, [[0, 1, 2]],
                                         point_block=13, face_block=1) / scale
            elapsed = time.perf_counter() - started
            errors = np.abs(actual - expected)
            results[f"{name}/{scale:g}"] = {
                "max_abs_normalized": float(errors.max()),
                "p95_abs_normalized": float(np.quantile(errors, .95)),
                "seconds": elapsed,
                "passed": bool(errors.max() <= tolerance),
            }
    root = Path(__file__).resolve().parents[1]
    report = {
        "seed": seed,
        "point_count_per_case": len(points),
        "points_sha256_float64_native": hashlib.sha256(points.tobytes()).hexdigest(),
        "tolerance_normalized": tolerance,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "script_sha256": sha(Path(__file__)),
        "mesh_distance_sha256": sha(root / "pfdenoise/mesh_distance.py"),
        "cases": results,
        "passed": all(case["passed"] for case in results.values()),
        "limits": "Axis-aligned exact degeneracy and three uniform scales; "
                  "not an audit of all near-degenerate triangles or real datasets.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "cases": results}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
