"""Record loaded CGAL libraries on macOS using an actual executable probe."""

import argparse
import json
from pathlib import Path

from pfdenoise.cgal_runtime import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--check", type=Path)
    args = parser.parse_args()
    current = snapshot(args.binary)
    if args.check:
        if json.loads(args.check.read_text()) != current:
            raise SystemExit("CGAL runtime identity changed")
        print("CGAL runtime identity matches")
    else:
        with args.out.open("x") as stream:
            json.dump(current, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"CGAL runtime identity saved to {args.out}")


if __name__ == "__main__":
    main()
