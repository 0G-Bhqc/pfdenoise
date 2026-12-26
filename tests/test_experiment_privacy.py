"""Keep machine-specific paths and personal email addresses out of experiment data."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PATH = re.compile(
    r"(?<![A-Za-z0-9_:/])/(?:Users|home|private/tmp|tmp)/"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/]"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def privacy_violations(text: str) -> list[str]:
    """Return sensitive tokens, while allowing relative paths and <TEMP_DIR>."""
    return [match.group(0) for pattern in (PRIVATE_PATH, EMAIL) for match in pattern.finditer(text)]


def test_tracked_experiment_json_has_no_private_paths_or_emails() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "experiments"], cwd=ROOT
    ).decode("utf-8")
    artifacts = [
        name
        for name in tracked.split("\0")
        if name and Path(name).suffix.lower() in {".json", ".jsonl"}
    ]
    assert artifacts, "expected tracked experiment JSON artifacts"
    violations = []
    for name in artifacts:
        text = (ROOT / name).read_text(encoding="utf-8")
        violations.extend(f"{name}: {token}" for token in privacy_violations(text))
    assert not violations, "\n".join(violations)


def test_privacy_check_allows_reproducible_paths_and_copyright_context() -> None:
    assert not privacy_violations(
        '{"path": "third_party/ipol-2017.179/BilateralFilter/build-bilateralfilter", '
        '"temporary_path": "<TEMP_DIR>/pfd-cgal-build/pfdenoise_cgal_jet"}'
    )
    # License/copyright files are outside the experiment-artifact scan entirely;
    # this guards against over-broad path matching in URLs and ordinary prose.
    assert not privacy_violations("See https://example.org/home/docs for documentation.")
