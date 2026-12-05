"""Run a development-only 023-shaped fixture matrix."""

import argparse
import json
from pathlib import Path

from pfdenoise.confirm_fixture_matrix import run_fixture_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run_fixture_matrix(args.design, args.mesh, args.out, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
