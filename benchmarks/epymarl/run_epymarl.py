"""
Helper script called by run_benchmark.py via subprocess.
Registers our custom gym envs and then delegates to EPyMARL's main.py.

Usage:
    python benchmarks/epymarl/run_epymarl.py --config=ippo --env-config=gymma \
        with env_args.key=HEMSBattery-v0 ...
"""
import json
import os
import runpy
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT     = BENCHMARK_DIR.parents[1]
EPYMARL_SRC   = BENCHMARK_DIR / "epymarl" / "src"

# Use the same canonical manifest-backed example as SAGEflex.
DATA_DIR = str(
    REPO_ROOT / "src" / "sageflex" / "data" / "envs" / "example_device_data"
)


def _merge_environment_options(name: str) -> None:
    """Force one EPyMARL env onto the benchmark's canonical dataset."""
    raw = json.loads(os.environ.get(name, "{}"))
    raw["data_dir"] = DATA_DIR
    os.environ[name] = json.dumps(raw)


def main() -> None:
    # bench_envs and epymarl/src both go on sys.path. Their package names do
    # not clash because the benchmark environments live under bench_envs.
    sys.path.insert(0, str(EPYMARL_SRC))
    sys.path.insert(0, str(BENCHMARK_DIR))
    os.chdir(str(REPO_ROOT))

    _merge_environment_options("HEMS_BATTERY_KWARGS_JSON")
    _merge_environment_options("DISTNET_BATTERY_KWARGS_JSON")

    # Imports register the fixed benchmark environments with Gymnasium.
    import bench_envs.distnet_discrete_ep  # noqa: F401
    import bench_envs.hems_discrete_ep  # noqa: F401
    import bench_envs.scaled_bat_ep  # noqa: F401

    sys.argv = [str(EPYMARL_SRC / "main.py")] + sys.argv[1:]
    runpy.run_path(str(EPYMARL_SRC / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
