"""Split an audited dataset by sidecar value and audit the resulting parts."""

import argparse
import sys

from core.datasets.split import split_dataset
from core.generate.errors import GenerationError


def _ratio(text):
    result = {}
    try:
        for item in text.split(","):
            name, number = item.split("=", 1)
            if not name or name in result or int(number) <= 0:
                raise ValueError
            result[name] = int(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a ratio such as success=2,failure=1,recovery=1") from exc
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src_root", required=True)
    parser.add_argument("--dst_root", required=True)
    parser.add_argument("--by", required=True)
    parser.add_argument("--ratio", type=_ratio)
    parser.add_argument("--source_root", help="Original dataset for auditing parts containing DR copies")
    args = parser.parse_args(argv)
    try:
        results = split_dataset(args.src_root, args.dst_root, by=args.by, ratio=args.ratio, source_root=args.source_root)
    except (GenerationError, OSError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for name, count in sorted(results.items()):
        print(f"{name}: {count} episodes, audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
