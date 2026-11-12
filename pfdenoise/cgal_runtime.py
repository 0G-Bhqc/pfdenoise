"""Record loaded CGAL libraries on macOS using an actual executable probe."""

import hashlib
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

LOADED = re.compile(r"^dyld\[\d+\]: <([0-9A-F-]+)> (/.+)$")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(binary):
    if platform.system() != "Darwin":
        raise RuntimeError("runtime probe requires macOS dyld")
    binary = binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="pfd-cgal-runtime-") as temp:
        source = Path(temp) / "input.xyz"
        target = Path(temp) / "output.xyz"
        points = np.random.default_rng(11).normal(size=(64, 3))
        np.savetxt(source, points, fmt="%.17g")
        environment = dict(os.environ, DYLD_PRINT_LIBRARIES="1")
        result = subprocess.run([str(binary), str(source), str(target), "48"],
                                capture_output=True, text=True, env=environment, check=False)
        if result.returncode:
            raise RuntimeError(f"CGAL runtime probe failed: {result.stderr[-500:]}")
        output = np.atleast_2d(np.loadtxt(target))
        if output.shape != points.shape or not np.isfinite(output).all():
            raise RuntimeError("CGAL runtime probe output is invalid")
    libraries = {}
    for line in result.stderr.splitlines():
        match = LOADED.match(line.strip())
        if match is None:
            continue
        uuid, path = match.groups()
        resolved = Path(path).resolve()
        if resolved == binary:
            continue
        if path.startswith(("/usr/lib/", "/System/Library/")):
            libraries[path] = {"uuid": uuid, "system_shared_cache": True}
        else:
            if not resolved.is_file():
                raise RuntimeError(f"loaded non-system library cannot be read: {path}")
            libraries[path] = {"uuid": uuid, "sha256": digest(resolved)}
    if not libraries:
        raise RuntimeError("dyld did not report loaded libraries")
    return {
        "schema": "pfdenoise.cgal-runtime/1",
        "binary": str(binary), "binary_sha256": digest(binary),
        "platform": platform.platform(),
        "environment": {name: os.environ.get(name) for name in (
            "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
            "DYLD_FRAMEWORK_PATH", "DYLD_INSERT_LIBRARIES")},
        "libraries": dict(sorted(libraries.items())),
    }


