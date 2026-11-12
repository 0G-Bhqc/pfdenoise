import subprocess

import numpy as np
import pytest

from pfdenoise import cgal_runtime as snapshot_cgal_runtime


def test_snapshot_records_loaded_files_and_detects_changes(tmp_path, monkeypatch):
    binary, library = tmp_path / "jet", tmp_path / "lib.dylib"
    binary.write_bytes(b"jet")
    library.write_bytes(b"library")
    monkeypatch.setattr(snapshot_cgal_runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(snapshot_cgal_runtime.platform, "platform", lambda: "test-platform")

    def fake_run(command, **kwargs):
        assert kwargs["env"]["DYLD_PRINT_LIBRARIES"] == "1"
        points = np.loadtxt(command[1])
        np.savetxt(command[2], points)
        stderr = (f"dyld[123]: <AAAA-1234> {library}\n"
                  "dyld[123]: <BBBB-5678> /usr/lib/libSystem.B.dylib\n")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr=stderr)

    monkeypatch.setattr(snapshot_cgal_runtime.subprocess, "run", fake_run)
    first = snapshot_cgal_runtime.snapshot(binary)
    assert first["libraries"][str(library)]["sha256"]
    assert first["libraries"]["/usr/lib/libSystem.B.dylib"]["system_shared_cache"]
    library.write_bytes(b"changed")
    assert snapshot_cgal_runtime.snapshot(binary) != first
    library.unlink()
    with pytest.raises(RuntimeError, match="cannot be read"):
        snapshot_cgal_runtime.snapshot(binary)
