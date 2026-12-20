"""Paths to the read-only examples distributed with SAGEflex."""

from pathlib import Path


def realistic_default() -> Path:
    """Return the source profiles used by init_data for 365 independent days."""
    return Path(__file__).parent / "realistic_default"


def hedge() -> Path:
    """Return the four-home HEDGE sample archive."""
    return Path(__file__).parent / "hedge" / "hedge_sample.npz"
