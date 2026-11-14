"""The `sd` command line (CLAUDE.md 15.1). Subcommands are added by the steps that need them."""

import argparse
from collections.abc import Sequence

from second_derivative import __version__


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level `sd` argument parser."""
    parser = argparse.ArgumentParser(prog="sd", description="Second Derivative command line.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code (2 = usage shown, no command given)."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 2
