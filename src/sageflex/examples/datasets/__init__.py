"""Paths to the read-only examples distributed with SAGEflex."""

from pathlib import Path


def realistic_default() -> Path:
    """Return the source profiles for 365 independent days."""
    return Path(__file__).parent / "realistic_default"
