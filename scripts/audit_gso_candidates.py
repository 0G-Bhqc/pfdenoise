"""Inspect candidate mesh topology without running a denoising experiment."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from pfdenoise.mesh_io import load_obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("Refusing to overwrite existing report")
    manifest_raw = args.candidates.read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get("schema") != "pfdenoise.mesh-candidates/1":
        raise ValueError("unexpected candidate manifest")
    root = args.candidates.resolve().parent
    records = []
    for item in manifest["candidates"]:
        if item.get("status") != "pending_review":
            records.append({"id": item.get("id"), "status": "candidate_unavailable"})
            continue
        path = (root / item["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("candidate mesh resolves outside candidate directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"mesh digest mismatch: {item['id']}")
        with tempfile.TemporaryDirectory(prefix="pfd-gso-audit-") as folder:
            snapshot = Path(folder) / "mesh.obj"
            snapshot.write_bytes(raw)
            vertices, _, faces = load_obj(snapshot)
        if faces is None or not len(faces):
            raise ValueError(f"no triangle faces: {item['id']}")
        tris = vertices[faces]
        area2 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0],
                                        tris[:, 2] - tris[:, 0]), axis=1)
        edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                        faces[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        records.append({
            "id": item["id"], "mesh_sha256": item["sha256"],
            "vertices": len(vertices), "faces": len(faces),
            "unused_vertices": len(vertices) - len(np.unique(faces)),
            "zero_area_faces": int(np.count_nonzero(area2 == 0)),
            "boundary_edges": int(np.count_nonzero(counts == 1)),
            "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
            "status": "pending_review",
        })
    report = {
        "schema": "pfdenoise.mesh-candidate-audit/1",
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "mesh_io_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "pfdenoise/mesh_io.py").read_bytes()
        ).hexdigest(),
        "numpy": np.__version__, "objects": records,
        "limitations": (
            "Edge counts and exact degeneracy do not establish physical-object independence, "
            "smoothness, single-layer geometry or confirmation eligibility."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"audited {len(records)} candidates; all require review")


if __name__ == "__main__":
    main()
