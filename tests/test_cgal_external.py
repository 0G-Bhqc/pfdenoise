import os

import numpy as np
import pytest

from pfdenoise.cgal_external import cgal_jet


@pytest.mark.skipif(os.name == "nt", reason="fixture executable uses POSIX shell")
def test_cgal_adapter_validates_input_and_output(tmp_path, monkeypatch):
    binary = tmp_path / "fake-jet"
    binary.write_text("#!/bin/sh\ncp \"$1\" \"$2\"\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PF_CGAL_JET", str(binary))
    points = np.random.default_rng(11).normal(size=(64, 3))
    assert np.array_equal(cgal_jet(points, k=48), points)
    with pytest.raises(ValueError, match="finite"):
        cgal_jet(points, k=64)
    points[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cgal_jet(points)
    points[0, 0] = 0
    binary.write_text("#!/bin/sh\necho '0 0 0' > \"$2\"\n")
    with pytest.raises(RuntimeError, match="one finite"):
        cgal_jet(points)
    binary.write_text("#!/bin/sh\necho failure >&2\nexit 7\n")
    with pytest.raises(RuntimeError, match="exited 7"):
        cgal_jet(points)
