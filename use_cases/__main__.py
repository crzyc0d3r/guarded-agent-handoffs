"""CLI entrypoint for executing all practical use cases offline."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import USE_CASE_BY_SLUG, run_all_use_cases


def _parse_non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"seed must be >= 0, got {value}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run practical offline use cases for guarded-agent-handoffs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=_parse_non_negative_int,
        default=42,
        help="Deterministic random seed (non-negative integer, default: 42).",
    )
    parser.add_argument(
        "--use-case",
        choices=tuple(USE_CASE_BY_SLUG.keys()),
        default=None,
        help="Optional single use-case slug to run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = run_all_use_cases(seed=args.seed, slug=args.use_case)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0

    for entry in payload["use_cases"]:
        print(f"[{entry['slug']}] {entry['title']}")
        print(f"  Summary: {entry['summary']}")
        for key, val in entry["metrics"].items():
            print(f"  - {key}: {val}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
