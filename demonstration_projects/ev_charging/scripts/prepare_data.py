"""Generate the two-site EV profiles and certify them for the training configuration."""

from pathlib import Path
import runpy

import sageflex


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    config = sageflex.load_config(root / "conf/maddpg.py")
    source = runpy.run_path(str(root / "data/charging_inputs/dataset.py"))
    profiles = source["prepare_profiles"](config, print_fn=lambda _: None)
    sageflex.verify_data(profiles, config=config, print_fn=lambda _: None)
