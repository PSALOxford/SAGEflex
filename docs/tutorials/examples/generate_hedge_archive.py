#!/usr/bin/env python3
"""Generate one continuous HEDGE archive for later SAGEflex conversion."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch

# Run this script from the checked-out HEDGE repository so its own `src`
# package and relative config/data paths resolve without installing it into
# the SAGEflex environment.
sys.path.insert(0, str(Path.cwd()))
from src.hedge import HEDGE


_TORCH_LOAD = torch.load


def _load_trusted_hedge_checkpoint(*args: Any, **kwargs: Any) -> Any:
    """Load HEDGE's published legacy model objects on PyTorch 2.6+."""
    kwargs.setdefault("weights_only", False)
    return _TORCH_LOAD(*args, **kwargs)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--homes", type=int, default=20)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--steps-per-day", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-ev-demand",
        action="store_true",
        help="Add HEDGE EV charging to the inflexible-demand archive channel.",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.homes <= 0 or args.days <= 0 or args.steps_per_day <= 0:
        raise ValueError("homes, days, and steps-per-day must be positive.")
    if 24 * 60 % args.steps_per_day != 0:
        raise ValueError("steps-per-day must divide 1,440 minutes exactly.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # HEDGE's sample generator checkpoints contain complete torch modules and
    # predate the PyTorch 2.6 weights_only default. Only run this against the
    # trusted HEDGE checkout named in the tutorial.
    torch.load = _load_trusted_hedge_checkpoint

    # Keep one generator alive so HEDGE advances factors, clusters, and calendar
    # state across days. Reconstructing it per day would destroy continuity.
    generator = HEDGE(n_homes=args.homes, n_steps=args.steps_per_day)
    required_channels = {"loads", "gen"}
    if args.include_ev_demand:
        required_channels.add("car")
    missing_channels = required_channels - set(generator.data_types)
    if missing_channels:
        raise ValueError(
            "HEDGE config_parameters/hedge_config.yaml must enable "
            f"{sorted(missing_channels)}."
        )

    residential_days: list[np.ndarray] = []
    solar_days: list[np.ndarray] = []
    for _ in range(args.days):
        generated_day = generator.make_next_day()
        residential_energy = np.asarray(generated_day["loads"], dtype=np.float32)
        if args.include_ev_demand:
            residential_energy = residential_energy + np.asarray(
                generated_day["loads_car"], dtype=np.float32
            )
        residential_days.append(residential_energy)
        solar_days.append(np.asarray(generated_day["gen"], dtype=np.float32))

    residential_energy = np.stack(residential_days)
    solar_energy = np.stack(solar_days)
    expected_shape = (args.days, args.homes, args.steps_per_day)
    if residential_energy.shape != expected_shape or solar_energy.shape != expected_shape:
        raise ValueError(
            f"HEDGE returned unexpected shapes: loads={residential_energy.shape}, "
            f"gen={solar_energy.shape}, expected={expected_shape}."
        )
    if (
        not np.isfinite(residential_energy).all()
        or not np.isfinite(solar_energy).all()
        or np.any(residential_energy < 0.0)
        or np.any(solar_energy < 0.0)
    ):
        raise ValueError("HEDGE output must be finite and non-negative.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        loads=residential_energy,
        gen=solar_energy,
        interval_minutes=np.int64(24 * 60 // args.steps_per_day),
        seed=np.int64(args.seed),
        includes_ev_demand=np.bool_(args.include_ev_demand),
    )
    print(f"Archive: {args.output.resolve()}")
    print(f"loads: {residential_energy.shape} kWh/interval")
    print(f"gen:   {solar_energy.shape} kWh/interval")


if __name__ == "__main__":
    main()
