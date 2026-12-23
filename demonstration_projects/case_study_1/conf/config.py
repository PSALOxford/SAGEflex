"""Set the CS1 compilation and worker comparison parameters."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def study_parameters():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "jit", "epymarl-workers"), default="all")
    parser.add_argument("--epymarl-workers", default="10,100")
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--gpu-only", action="store_true", help="Skip CPU worker runs.")
    arms.add_argument("--epymarl-only", action="store_true", help="Time only CPU worker runs.")
    parser.add_argument("--transmission-cases", default="case14,case118,GBnetwork")
    parser.add_argument(
        "--network-input-root",
        help="Explicitly reuse each network's prepared inputs from a prior campaign.",
    )
    parser.add_argument("--jit-envs", default="HEMS,DistNetEnv,TransDistNetEnv")
    parser.add_argument("--jit-network", default="ieee123")
    parser.add_argument(
        "--jit-batches",
        help="Override the paper grid (10,60,120,240 for TransDistNetEnv, plus 480 otherwise).",
    )
    parser.add_argument("--jit-seeds", default="42,43,44")
    parser.add_argument("--jit-agents", type=int, default=10)
    parser.add_argument("--jit-distnet-agents", type=int, default=100, help="Agents per distribution network.")
    parser.add_argument("--jit-updates", type=int, default=10)
    parser.add_argument("--jit-repetitions", type=int, default=3)
    parser.add_argument("--jit-ppo-epochs", type=int, default=10)
    parser.add_argument("--jit-hidden-dims", default="16,16")
    parser.add_argument("--jit-timeout-sec", type=float, default=900)
    parser.add_argument("--jit-dataset", default=str(ROOT / "data/distnet"))
    parser.add_argument("--agents", default="10,100,300,500,1000,3000")
    parser.add_argument("--sageflex-agent-envs", type=int, default=100)
    parser.add_argument("--n-updates", type=int, default=30)
    parser.add_argument("--sageflex-updates", type=int, default=10)
    parser.add_argument("--epymarl-timeout-sec", type=float, default=300)
    parser.add_argument("--sageflex-timeout-sec", type=float, default=600)
    parser.add_argument("--data-size", type=int, default=32)
    parser.add_argument("--capacity-scaler", type=float, default=10.0)
    parser.add_argument("--line-mva-limit", type=float, default=2500.0)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--linear-solver", default="native_lu")
    parser.add_argument("--jax-platform", default="cuda")
    parser.add_argument(
        "--epymarl-python",
        default=os.environ.get(
            "EPYMARL_PYTHON", str(ROOT / ".cache/epymarl/.venv/bin/python")
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT / "results/runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ),
    )
    return parser.parse_args()
