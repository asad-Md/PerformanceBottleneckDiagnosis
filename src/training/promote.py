"""Make a registered version the live one used by src/realtime.

    python -m src.training.promote severity_classifier v9
"""
from __future__ import annotations

import argparse

from . import registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("version")
    args = parser.parse_args()
    model_dir = registry.REPO_ROOT / "models" / args.task / args.version
    if not model_dir.is_dir():
        raise SystemExit(f"{model_dir} does not exist")
    previous = registry.promote(args.task, args.version)
    print(f"{args.task}: live {previous} -> {args.version}. The previous version's files are untouched.")


if __name__ == "__main__":
    main()
