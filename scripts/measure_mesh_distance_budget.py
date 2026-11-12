"""Measure the registered development distance budget in fresh processes."""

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

from pfdenoise.mesh_distance import point_mesh_distance
from pfdenoise.mesh_io import load_ply


def digest(data):
    return hashlib.sha256(data).hexdigest()


def worker(mesh, design, index):
    raw = mesh.read_bytes()
    if digest(raw) != design["input_sha256"]:
        raise ValueError("input mesh digest mismatch")
    with tempfile.TemporaryDirectory(prefix="pfd-budget-") as temp:
        snapshot = Path(temp) / "mesh.ply"
        snapshot.write_bytes(raw)
        vertices, _, faces = load_ply(snapshot)
    if faces is None or len(faces) != 1288:
        raise ValueError("unexpected development mesh topology")
    origin = vertices.min(axis=0)
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    vertices = (vertices - origin) / diagonal
    cases = [(n, f) for n in design["point_counts"] for f in design["face_counts"]]
    n, face_count = cases[index]
    repeated = np.tile(faces, ((face_count + len(faces) - 1) // len(faces), 1))[:face_count]
    rng = np.random.default_rng(design["seed"])
    points = rng.uniform(vertices.min(axis=0), vertices.max(axis=0), size=(n, 3))
    started = time.perf_counter()
    distances = point_mesh_distance(points, vertices, repeated,
                                    point_block=design["point_block"],
                                    face_block=design["face_block"])
    seconds = time.perf_counter() - started
    return {
        "points": n, "faces": face_count, "seconds": seconds,
        "point_sha256_float64_native": digest(points.tobytes()),
        "distance_sha256_float64_native": digest(distances.tobytes()),
        "finite": bool(np.isfinite(distances).all()),
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_unit": "bytes on macOS, KiB on Linux; whole child process",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    design_raw = args.design.read_bytes()
    design = json.loads(design_raw)
    if args.worker is not None:
        print(json.dumps(worker(args.mesh, design, args.worker), allow_nan=False))
        return
    if args.out is None or args.out.exists():
        raise SystemExit("Specify an output path that does not exist")
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "pfdenoise/mesh_distance.py",
               root / "pfdenoise/mesh_io.py"]
    hashes = {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources}
    cases = len(design["point_counts"]) * len(design["face_counts"])
    results = []
    for index in range(cases):
        command = [sys.executable, str(sources[0]), "--mesh", str(args.mesh.resolve()),
                   "--design", str(args.design.resolve()), "--worker", str(index)]
        child = subprocess.run(command, capture_output=True, text=True, check=False)
        if child.returncode:
            raise RuntimeError(f"worker {index} failed: {child.stderr[-1000:]}")
        results.append(json.loads(child.stdout))
    if (design_raw != args.design.read_bytes()
            or hashes != {str(p.relative_to(root)): digest(p.read_bytes()) for p in sources}):
        raise RuntimeError("design or implementation changed during measurement")
    report = {
        "design_sha256": digest(design_raw), "source_sha256": hashes,
        "input_sha256": design["input_sha256"], "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "cases": results,
        "limitations": ("Repeated faces from one small development mesh; timing excludes "
                        "solver and loading; each peak RSS covers the whole child process. "
                        "No confirmation data or denoising quality measurement."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"cases": len(results), "finite": all(c["finite"] for c in results)}))
    if not all(case["finite"] for case in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
