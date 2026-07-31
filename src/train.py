#!/usr/bin/env python3
"""Temporary wrapper for ``sageflex train CONFIG``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sageflex.cli import main as sageflex_main


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Use `sageflex train CONFIG`.")
    parser.add_argument("--config", required=True)
    args, remaining = parser.parse_known_args(argv)
    sageflex_main(["train", args.config, *remaining])


if __name__ == "__main__":
    main()
