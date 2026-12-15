"""Top-level `turfcv` parser and subcommand dispatch."""

from __future__ import annotations

import argparse
import sys

from turf_cv.config import ConfigValidationError

from . import audit_output, benchmark, extract, schema, validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turfcv",
        description="TurfCV feature extraction and inspection tools.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract.add_parser(subparsers)
    validate.add_parser(subparsers)
    schema.add_parser(subparsers)
    benchmark.add_parser(subparsers)
    audit_output.add_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args._turfcv_command_argv = list(sys.argv) if argv is None else [parser.prog, *argv]
    try:
        return int(args.func(args) or 0)
    except (
        ConfigValidationError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
