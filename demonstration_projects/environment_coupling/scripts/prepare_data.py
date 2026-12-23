"""Generate the hourly profiles shared by the three physical settings."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    recipe = runpy.run_path(str(root / "conf/figure4.py"))
    recipe["prepare"](root / "data/coupling_illustration", print_fn=lambda _: None)
