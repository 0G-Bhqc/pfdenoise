import hashlib
import json
import sys

import pytest

from scripts.audit_gso_candidates import main


def test_audit_uses_hashed_mesh_and_rejects_tampering(tmp_path, monkeypatch):
    folder = tmp_path / "object"
    folder.mkdir()
    mesh = folder / "model.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    record = {"id": "example", "status": "pending_review", "path": "object/model.obj",
              "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest()}
    manifest = tmp_path / "candidates.json"
    manifest.write_text(json.dumps({"schema": "pfdenoise.mesh-candidates/1",
                                    "candidates": [record]}))
    report = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["audit", "--candidates", str(manifest),
                                      "--out", str(report)])
    main()
    result = json.loads(report.read_text())["objects"][0]
    assert result["boundary_edges"] == 3
    assert result["nonmanifold_edges"] == 0
    assert result["status"] == "pending_review"
    mesh.write_text(mesh.read_text() + "# changed\n")
    monkeypatch.setattr(sys, "argv", ["audit", "--candidates", str(manifest),
                                      "--out", str(tmp_path / "changed.json")])
    with pytest.raises(ValueError, match="digest mismatch"):
        main()
    assert not (tmp_path / "changed.json").exists()
