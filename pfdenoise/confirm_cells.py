"""Development fixtures for the 023 measurement rows.

These helpers do not authorize or execute an independent confirmation.
"""
from __future__ import annotations

import numpy as np

from .mesh_development import run_mesh_development
from .metrics import estimate_normals
from .protocol import _sha256_points, prepare_observation
from .shapes import surface_distance
from .solvers import get_solver


def mesh_primary_fixture(path, *, object_id, expected_sha256, n, noise, seed,
                         distance_backend="exhaustive"):
    """Build one primary-shaped development row and retain the full measurement."""
    if not isinstance(object_id, str) or not object_id.strip():
        raise ValueError("object_id must be a nonempty string")
    report = run_mesh_development(
        path, expected_sha256=expected_sha256, n=n, noise=noise, seed=seed,
        distance_backend=distance_backend,
    )
    rows = {row["solver"]: row for row in report["rows"]}
    for name in ("none", "fixed_quadric"):
        if "error" in rows[name]:
            raise ValueError(f"{name} failed: {rows[name]['error']}")
    return {
        "role": "primary", "object": object_id, "n": n, "noise": noise, "seed": seed,
        "p2s_none": rows["none"]["p2t"],
        "p2s_fixed_quadric": rows["fixed_quadric"]["p2t"],
    }, report


def guard_fixture(role, *, n, noise, seed):
    """Measure an analytic guard row with index-aligned built-in solvers."""
    if role not in ("plane_degradation", "bilayer_cross"):
        raise ValueError("unknown guard role")
    if type(n) is not int or n < 48 or type(seed) is not int or seed < 0:
        raise ValueError("n must be at least 48 and seed must be nonnegative")
    if noise not in ("gaussian", "gaussian_hi"):
        raise ValueError("only gaussian and gaussian_hi are supported")
    shape = "plane" if role == "plane_degradation" else "bilayer"
    observation = prepare_observation(shape, n, noise, seed, dense_mult=1)
    if not observation["noise_record"]["index_aligned"]:
        raise ValueError("guard noise must preserve source point indices")
    noisy = observation["Pn"]
    normals = estimate_normals(noisy)
    names = (("none", "fixed_plane", "fixed_quadric") if shape == "plane"
             else ("none", "fixed_quadric"))
    values = {}
    output_hashes = {}
    for name in names:
        output = get_solver(name)(noisy.copy(), normals.copy())
        points = np.asarray(output[0] if isinstance(output, tuple) else output,
                            dtype=np.float64)
        if points.shape != noisy.shape or not np.isfinite(points).all():
            raise ValueError(f"{name} returned invalid or unaligned points")
        output_hashes[name] = _sha256_points(points)
        if shape == "plane":
            distance = surface_distance(shape, points)
            if not np.isfinite(distance).all():
                raise ValueError(f"{name} returned invalid surface distance")
            values[f"p2s_{name}"] = float(np.mean(distance))
        else:
            layer = np.where(observation["P_ref"][:, 2] > 0, 1, -1)
            nearest = np.where(points[:, 2] >= 0, 1, -1)
            values[f"cross_{name}"] = float(np.mean(nearest != layer))
    row = {"role": role, "n": n, "noise": noise, "seed": seed, **values}
    return row, {"noise_record": observation["noise_record"], "output_sha256": output_hashes}
