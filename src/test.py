#!/usr/bin/env python3
"""Temporary wrapper for ``sageflex evaluate CONFIG``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sageflex.cli import main as sageflex_main


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Use `sageflex evaluate CONFIG`.")
    parser.add_argument("--config", required=True)
    args, remaining = parser.parse_known_args(argv)
    forwarded = [
        "--force-random-policy" if value == "--force_random_policy" else value
        for value in remaining
    ]
    sageflex_main(["evaluate", args.config, *forwarded])


if __name__ == "__main__":
    main()
