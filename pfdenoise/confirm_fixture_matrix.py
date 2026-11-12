"""Recoverable development matrix for testing 023-shaped measurement rows."""
from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from .confirm_cells import guard_fixture, mesh_primary_fixture
from .matrix_run import MatrixSpecError, _manifest, _matrix_lock, _write_json, _write_snapshot

_ROLES = ("primary", "plane_degradation", "bilayer_cross")


def run_fixture_matrix(design_path, mesh_path, out_dir, *, resume=False):
    """Run a registered development fixture; outputs are not confirmation results."""
    design_path, mesh_path, out_dir = map(Path, (design_path, mesh_path, out_dir))
    raw = design_path.read_bytes()
    design = json.loads(raw)
    if (not isinstance(design, dict) or design.get("schema") != "pfdenoise.confirm-fixture/1"
            or not isinstance(design.get("object_id"), str)
            or not design["object_id"].strip()
            or design.get("distance_backend") not in ("tree", "exhaustive")
            or not isinstance(design.get("cells"), list) or not design["cells"]):
        raise MatrixSpecError("invalid development fixture design")
    cells = design["cells"]
    keys = set()
    for cell in cells:
        if (not isinstance(cell, dict) or set(cell) != {"role", "n", "noise", "seed"}
                or cell["role"] not in _ROLES or type(cell["n"]) is not int
                or cell["n"] < 48 or cell["noise"] not in ("gaussian", "gaussian_hi")
                or type(cell["seed"]) is not int or cell["seed"] < 0):
            raise MatrixSpecError("invalid development fixture cell")
        key = (cell["role"], cell["n"], cell["noise"], cell["seed"])
        if key in keys:
            raise MatrixSpecError("duplicate development fixture cell")
        keys.add(key)
    mesh_sha = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    if design.get("mesh_sha256") != mesh_sha:
        raise MatrixSpecError("development mesh digest mismatch")
    spec = {"protocol": "development-confirm-fixture/1", "design": design,
            "mesh_sha256": mesh_sha, "mesh_format": mesh_path.suffix.lower()}
    manifest = _manifest(raw, spec)
    with _matrix_lock(out_dir):
        manifest_path = out_dir / "manifest.json"
        snapshot = out_dir / "design.snapshot.json"
        if resume:
            if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
                raise MatrixSpecError("fixture manifest or snapshot mismatch")
            if not snapshot.exists() and not (out_dir / "cells").exists():
                _write_snapshot(snapshot, raw)
            elif not snapshot.is_file() or snapshot.read_bytes() != raw:
                raise MatrixSpecError("fixture manifest or snapshot mismatch")
        else:
            if any(p.name != ".matrix.lock" for p in out_dir.iterdir()):
                raise MatrixSpecError("fixture output directory is not empty")
            _write_json(manifest_path, manifest)
            _write_snapshot(snapshot, raw)
        results = []
        for index, cell in enumerate(cells):
            if (snapshot.read_bytes() != raw or _manifest(raw, spec) != manifest
                    or hashlib.sha256(mesh_path.read_bytes()).hexdigest() != mesh_sha):
                raise MatrixSpecError("fixture snapshot, source, environment or mesh changed")
            folder = out_dir / "cells" / f"{index:04d}"
            result_path, marker_path = folder / "result.json", folder / "complete.json"
            if marker_path.exists():
                try:
                    data = result_path.read_bytes()
                    marker = json.loads(marker_path.read_text())
                    result = json.loads(data)
                    if (marker != {"sha256": hashlib.sha256(data).hexdigest()}
                            or result["cell"] != cell
                            or any(result["row"].get(k) != v for k, v in cell.items())
                            or (cell["role"] == "primary"
                                and result["row"].get("object") != design["object_id"])):
                        raise ValueError("cell binding mismatch")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise MatrixSpecError(f"corrupt fixture cell {index}") from exc
            else:
                failure = folder / "failure.json"
                if failure.exists():
                    failure.rename(folder / f"failure.previous.{uuid.uuid4().hex}.json")
                try:
                    kwargs = {k: cell[k] for k in ("n", "noise", "seed")}
                    if cell["role"] == "primary":
                        row, evidence = mesh_primary_fixture(
                            mesh_path, object_id=design["object_id"], expected_sha256=mesh_sha,
                            distance_backend=design["distance_backend"], **kwargs)
                    else:
                        row, evidence = guard_fixture(cell["role"], **kwargs)
                    if (snapshot.read_bytes() != raw or _manifest(raw, spec) != manifest
                            or hashlib.sha256(mesh_path.read_bytes()).hexdigest() != mesh_sha):
                        raise MatrixSpecError("fixture inputs changed during cell")
                    result = {"cell": cell, "row": row, "evidence": evidence}
                    _write_json(result_path, result)
                    _write_json(marker_path, {"sha256": hashlib.sha256(
                        result_path.read_bytes()).hexdigest()})
                except Exception as exc:
                    _write_json(failure, {
                        "cell": cell, "error": f"{type(exc).__name__}: {exc}",
                    })
                    raise
            results.append(result["row"])
        summary = {"role": "development only", "expected_cells": len(cells),
                   "completed_cells": len(results), "rows": results}
        _write_json(out_dir / "summary.json", summary)
        return summary
