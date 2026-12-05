"""Development-only mesh sampling and paired denoising measurement."""
from __future__ import annotations

import hashlib
import json
import platform
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .mesh_distance import MeshDistanceTree, point_mesh_distance
from .mesh_io import load_obj, load_ply
from .metrics import estimate_normals
from .noise import make_noise
from .protocol import _sha256_points
from .quadric import FROZEN_K
from .solvers import get_solver


def run_mesh_development(path, *, expected_sha256, n, noise, seed,
                         distance_backend="exhaustive", include_ipol=False, include_cgal=False,
                         cgal_runtime_snapshot=None):
    """Evaluate three methods on one verified mesh snapshot; no confirmation verdict."""
    package = Path(__file__).resolve().parent
    source_sha256 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(package.glob("*.py"))}
    path = Path(path)
    if path.suffix.lower() not in (".ply", ".obj"):
        raise ValueError("development mesh must be PLY or OBJ")
    if type(n) is not int or n < FROZEN_K or type(seed) is not int or seed < 0:
        raise ValueError("n must be at least 48 and seed must be a nonnegative integer")
    if noise not in ("gaussian", "gaussian_hi"):
        raise ValueError("only gaussian and gaussian_hi are supported")
    if distance_backend not in ("exhaustive", "tree"):
        raise ValueError("distance_backend must be exhaustive or tree")
    if type(include_ipol) is not bool or type(include_cgal) is not bool:
        raise ValueError("external baseline options must be booleans")
    if cgal_runtime_snapshot is not None and not include_cgal:
        raise ValueError("cgal_runtime_snapshot requires include_cgal")
    ipol = None
    if include_ipol:
        from .ipol_external import binary_path, status
        binary = binary_path()
        if binary is None:
            raise ValueError("IPOL executable is not available")
        binary = binary.resolve()
        ipol = status()
        ipol["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    cgal = None
    if include_cgal:
        from .cgal_external import DEFAULT_K
        from .cgal_external import binary_path as cgal_binary_path
        cgal_binary = cgal_binary_path()
        if cgal_binary is None:
            raise ValueError("CGAL Jet executable is not available")
        cgal_binary = cgal_binary.resolve()
        cgal = {"name": "cgal_jet", "path": str(cgal_binary),
                "sha256": hashlib.sha256(cgal_binary.read_bytes()).hexdigest(),
                "parameters": {"k": DEFAULT_K, "degree_fitting": 2, "degree_monge": 2,
                               "execution": "sequential"}}
        if cgal_runtime_snapshot is not None:
            from .cgal_runtime import snapshot as cgal_runtime
            runtime_path = Path(cgal_runtime_snapshot)
            runtime_bytes = runtime_path.read_bytes()
            runtime = json.loads(runtime_bytes)
            if cgal_runtime(cgal_binary) != runtime:
                raise RuntimeError("CGAL runtime snapshot mismatch before run")
            cgal["runtime_snapshot_sha256"] = hashlib.sha256(runtime_bytes).hexdigest()
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("mesh SHA-256 does not match")
    # Parse the same immutable bytes that were hashed, even if the source changes.
    with tempfile.TemporaryDirectory(prefix="pfd-mesh-snapshot-") as folder:
        snapshot = Path(folder) / ("mesh" + path.suffix.lower())
        snapshot.write_bytes(raw)
        vertices, _, faces = (load_ply(snapshot) if path.suffix.lower() == ".ply"
                              else load_obj(snapshot))
    if faces is None or len(faces) == 0:
        raise ValueError("mesh must contain triangles")
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("mesh bounding-box diagonal must be finite and positive")
    origin = vertices.min(axis=0)
    vertices = (vertices - origin) / diagonal
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("mesh has no positive-area faces")
    tree = MeshDistanceTree(vertices, faces) if distance_backend == "tree" else None

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(faces), size=n, p=areas / total_area)
    bary = rng.random((n, 2))
    reflected = bary.sum(axis=1) > 1
    bary[reflected] = 1 - bary[reflected]
    selected = triangles[chosen]
    clean = (selected[:, 0] + bary[:, :1] * (selected[:, 1] - selected[:, 0])
             + bary[:, 1:] * (selected[:, 2] - selected[:, 0]))
    model = make_noise(noise)
    noisy = model.apply(clean, None, np.random.default_rng(seed + 1))
    started = time.perf_counter()
    normals = estimate_normals(noisy)
    normal_seconds = time.perf_counter() - started
    rows = []
    solvers = ["none", "fixed_plane", "fixed_quadric"]
    if include_ipol:
        solvers.append("ipol_bilateral")
    if include_cgal:
        solvers.append("cgal_jet")
    for name in solvers:
        started = time.perf_counter()
        try:
            if name == "cgal_jet":
                from .cgal_external import cgal_jet
                output = cgal_jet(noisy.copy(), normals.copy())
            else:
                output = get_solver(name)(noisy.copy(), normals.copy())
            points = np.asarray(output[0] if isinstance(output, tuple) else output,
                                dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 3 or not len(points):
                raise ValueError("solver returned invalid point shape")
            distances = (tree.query(points) if tree is not None
                         else point_mesh_distance(points, vertices, faces))
            if not np.isfinite(distances).all():
                raise ValueError("non-finite point-to-triangle distance")
            rows.append({"solver": name, "n_out": len(points),
                         "output_sha256": _sha256_points(points),
                         "p2t": float(distances.mean()),
                         "p2t_p95": float(np.quantile(distances, .95)),
                         "seconds_including_distance": time.perf_counter() - started})
        except Exception as exc:  # noqa: BLE001
            rows.append({"solver": name, "error": f"{type(exc).__name__}: {exc}"})
    current_sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(package.glob("*.py"))}
    if current_sources != source_sha256:
        raise RuntimeError("package source changed during the development run")
    if ipol is not None:
        from .ipol_external import binary_path
        current_binary = binary_path()
        if (current_binary is None or current_binary.resolve() != binary
                or hashlib.sha256(binary.read_bytes()).hexdigest() != ipol["sha256"]):
            raise RuntimeError("IPOL executable changed during the development run")
    if cgal is not None:
        current_cgal = cgal_binary_path()
        if (current_cgal is None or current_cgal.resolve() != cgal_binary
                or hashlib.sha256(cgal_binary.read_bytes()).hexdigest() != cgal["sha256"]):
            raise RuntimeError("CGAL Jet executable changed during the development run")
        if cgal_runtime_snapshot is not None:
            if (runtime_path.read_bytes() != runtime_bytes
                    or cgal_runtime(cgal_binary) != runtime):
                raise RuntimeError("CGAL runtime snapshot changed during run")
    try:
        scipy_version = version("scipy")
    except PackageNotFoundError:
        scipy_version = None
    return {
        "schema": "pfdenoise.mesh-development/1",
        "role": "development only",
        "input_sha256": actual_sha,
        "input_format": path.suffix.lower(),
        "vertices": len(vertices), "faces": len(faces),
        "zero_area_faces": int(np.count_nonzero(areas == 0)),
        "normalization": {"origin": origin.tolist(), "bbox_diagonal": diagonal},
        "sampling": ("area-weighted triangle, uniform barycentric; "
                     "zero-area faces have zero weight"),
        "n": n, "seed": seed, "noise": noise, "noise_seed": seed + 1,
        "sigma_normalized": float(model.sigma),
        "clean_sha256": _sha256_points(clean), "noisy_sha256": _sha256_points(noisy),
        "normal_source": "estimated_from_noisy_coordinates",
        "normal_estimation_seconds": normal_seconds,
        "distance": "unsigned_point_to_triangle",
        "distance_backend": distance_backend,
        "external_baseline": ipol,
        "cgal_baseline": cgal,
        "rows": rows,
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy_version,
        "source_sha256": source_sha256,
        "limitations": ["development data and sampling only; no independent confirmation",
                        "no real-sensor noise validation"],
    }
