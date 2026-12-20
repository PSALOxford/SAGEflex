"""Generate the twelve training, validation and test days used in the tutorials."""

from pathlib import Path

from sageflex.examples.three_sites import prepare_profiles


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    prepare_profiles(root / "data/three_sites", print_fn=lambda _: None)
