"""Run a paired development-only evaluation on one verified triangular mesh."""

import argparse
import hashlib
import json
from pathlib import Path

from pfdenoise.mesh_development import run_mesh_development


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--noise", choices=("gaussian", "gaussian_hi"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--distance-backend", choices=("exhaustive", "tree"),
                        default="exhaustive")
    parser.add_argument("--include-ipol", action="store_true")
    parser.add_argument("--include-cgal", action="store_true")
    parser.add_argument("--cgal-runtime-snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to overwrite existing report")
    launcher_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = run_mesh_development(args.mesh, expected_sha256=args.sha256,
                                  n=args.n, noise=args.noise, seed=args.seed,
                                  distance_backend=args.distance_backend,
                                  include_ipol=args.include_ipol,
                                  include_cgal=args.include_cgal,
                                  cgal_runtime_snapshot=args.cgal_runtime_snapshot)
    if launcher_sha256 != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError("launcher changed during the development run")
    report["launcher_sha256"] = launcher_sha256
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in report["rows"]:
        print(row)
    if any("error" in row for row in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
