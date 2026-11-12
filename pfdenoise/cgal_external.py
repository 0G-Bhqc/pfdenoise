"""Development adapter for the separately built CGAL Jet executable."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_K = 48


def binary_path():
    value = os.environ.get("PF_CGAL_JET")
    path = Path(value) if value else None
    return path if path is not None and path.is_file() else None


def cgal_jet(points, normals=None, *, k=DEFAULT_K):
    """Smooth XYZ points using the explicit CGAL binary and its quadratic jet."""
    del normals
    binary = binary_path()
    if binary is None:
        raise RuntimeError("CGAL Jet binary not found; set PF_CGAL_JET")
    points = np.asarray(points, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or type(k) is not int or k < 6 or len(points) <= k):
        raise ValueError("CGAL Jet requires finite (N, 3) points and 6 <= k < N")
    with tempfile.TemporaryDirectory(prefix="pfd-cgal-") as folder:
        source, target = Path(folder) / "input.xyz", Path(folder) / "output.xyz"
        np.savetxt(source, points, fmt="%.17g")
        process = subprocess.run([str(binary.resolve()), str(source), str(target), str(k)],
                                 capture_output=True, text=True, check=False)
        if process.returncode:
            raise RuntimeError(f"CGAL Jet exited {process.returncode}: "
                               f"{(process.stderr or process.stdout).strip()[-400:]}")
        try:
            output = np.atleast_2d(np.loadtxt(target, dtype=np.float64))
        except (OSError, ValueError) as exc:
            raise RuntimeError("CGAL Jet output could not be read") from exc
    if output.shape != points.shape or not np.isfinite(output).all():
        raise RuntimeError("CGAL Jet output must contain one finite XYZ point per input")
    return output
