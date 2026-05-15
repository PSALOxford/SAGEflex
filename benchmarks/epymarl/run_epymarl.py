"""
Helper script called by run_benchmark.py via subprocess.
Registers our custom gym envs and then delegates to EPyMARL's main.py.

Usage:
    python benchmarks/epymarl/run_epymarl.py --config=ippo --env-config=gymma \
        with env_args.key=HEMSBattery-v0 ...
"""
import sys, os
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent
REPO_ROOT     = BENCHMARK_DIR.parents[1]
EPYMARL_SRC   = BENCHMARK_DIR / "epymarl" / "src"

# bench_envs (our package) and epymarl/src both go on sys.path.
# They no longer clash because we renamed our package from 'envs' → 'bench_envs'.
sys.path.insert(0, str(EPYMARL_SRC))
sys.path.insert(0, str(BENCHMARK_DIR))
os.chdir(str(REPO_ROOT))

# set data dir env var so gym env can find .npy files
data_dir = str(REPO_ROOT / "src" / "sageflex" / "data" / "envs")
import json as _json


def _merge_env_kwargs(name):
    raw = _json.loads(os.environ.get(name, "{}"))
    raw.setdefault("data_dir", data_dir)
    os.environ[name] = _json.dumps(raw)


_merge_env_kwargs("HEMS_BATTERY_KWARGS_JSON")
_merge_env_kwargs("DISTNET_BATTERY_KWARGS_JSON")

# register gym envs (import triggers gymnasium.register side effects)
import bench_envs.hems_discrete_ep    # noqa: F401 – registers HEMSBattery-v0
import bench_envs.distnet_discrete_ep  # noqa: F401 – registers DistNetBattery-v0
import bench_envs.scaled_bat_ep       # noqa: F401 – registers ScaledBat{30,100,300,1000}-v0

# hand off to EPyMARL (which will find our registered envs via gymnasium)
import runpy
sys.argv = [str(EPYMARL_SRC / "main.py")] + sys.argv[1:]
runpy.run_path(str(EPYMARL_SRC / "main.py"), run_name="__main__")
