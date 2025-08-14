# vis_ippo_d_ep_smart.py — Auto-discovery + Compatibility with non-numeric named checkpoints (.th/.pt/.tar)

import os, sys, json, yaml, runpy, importlib, shutil, time, zipfile
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np

def load_yaml(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _ensure_numeric_checkpoint(ckpt_file: Path) -> Tuple[str, int]:
    tmpdir = ckpt_file.parent / ("_eval_alias_" + ckpt_file.stem)
    tmpdir.mkdir(parents=True, exist_ok=True)
    alias = tmpdir / f"0{ckpt_file.suffix}"
    if not alias.exists():
        try:
            os.link(ckpt_file, alias)
        except Exception:
            shutil.copy2(ckpt_file, alias)
    return str(tmpdir), 0

def _latest_numeric_step(run_dir: Path) -> int:
    nums = []
    for f in run_dir.glob("*.tar"):
        s = f.stem
        if s.isdigit():
            nums.append(int(s))
    return max(nums) if nums else -1

def _find_non_numeric_checkpoint(run_dir: Path) -> Optional[Path]:
    # Pick the newest .th/.pt/.tar that doesn't have a numeric stem
    cands = []
    for suf in (".th", ".pt", ".tar"):
        cands += [f for f in run_dir.glob(f"*{suf}") if not f.stem.isdigit()]
    if not cands:
        return None
    cands.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return cands[0]

def resolve_checkpoint_path(final_path: Optional[str], repo_root: str, seed: Optional[int], env_key="HEMSDiscrete-v0"):
    def autodiscover() -> Path:
        bases = [Path(repo_root)/"results"/"models", Path.cwd()/"results"/"models"]
        pats = [f"ippo_*_{env_key}_*"] if seed is None else [f"ippo_seed{seed}_{env_key}_*"]
        cands = []
        for b in bases:
            if b.is_dir():
                for pat in pats:
                    cands += [d for d in b.glob(pat) if d.is_dir()]
        if not cands: raise FileNotFoundError("Failed to automatically find the model directory.")
        cands.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        return cands[0]

    if final_path and str(final_path).strip():
        p = Path(os.path.expanduser(final_path)).resolve()
        if p.is_file():
            if p.stem.isdigit():
                return str(p.parent), int(p.stem)
            return _ensure_numeric_checkpoint(p)
        if p.is_dir():
            run_dir = p
        else:
            raise FileNotFoundError(p)
    else:
        run_dir = autodiscover()

    # Prefer numeric step tar files
    step = _latest_numeric_step(run_dir)
    if step >= 0:
        return str(run_dir), step

    # Fallback: Map non-numeric files to 0.step
    nn = _find_non_numeric_checkpoint(run_dir)
    if nn is not None:
        return _ensure_numeric_checkpoint(nn)

    # Final fallback: Use directory + step=0 (determined by EPyMARL itself)
    return str(run_dir), 0

def main():
    here = Path(__file__).parent.resolve()
    cfg = load_yaml(here/"ippo_ff_hems_d_ep.yaml")

    repo_root = os.path.abspath(os.path.expanduser(cfg["EPYMARL"]["repo_root"]))
    main_py = os.path.join(repo_root, "src", "main.py")

    checkpoint_dir, load_step = resolve_checkpoint_path(cfg.get("FINAL_MODEL_SAVE_PATH", ""), repo_root, cfg.get("SEED", None), env_key="HEMSDiscrete-v0")
    print(f"[SMART] checkpoint_dir={checkpoint_dir}")
    print(f"[SMART] load_step={load_step}")

    env_kwargs = dict(cfg.get("ENV_KWARGS", {}))
    record_dir = os.path.abspath(cfg.get("RECORD_DIR", here / "rollout_visualization_data"))
    os.makedirs(record_dir, exist_ok=True)
    os.environ["HEMS_ENV_KWARGS_JSON"] = json.dumps({**env_kwargs, "record": True, "record_path": record_dir})

    sys.path.insert(0, str(here))
    if "hems_d_ep" in sys.modules: del sys.modules["hems_d_ep"]
    import hems_d_ep as hems_d_ep; importlib.reload(hems_d_ep)
    SimpleHEMS_d = hems_d_ep.SimpleHEMS_d

    hours = float(env_kwargs.get("hours", 24.0))
    dt = float(env_kwargs.get("dt", 1.0))
    time_limit = int(round(hours / dt))

    argv = [
        "",
        "--config=ippo", "--env-config=gymma",
        "with",
        'env_args.key="HEMSDiscrete-v0"',
        f"env_args.time_limit={time_limit}",
        "evaluate=True", "test_nepisode=1", "test_greedy=True",
        f"checkpoint_path={checkpoint_dir}",
        f"load_step={int(load_step)}",
        "use_wandb=False", "use_cuda=False", "batch_size_run=1",
    ]

    for s in cfg.get("ALG_OVERRIDES", []):
        argv.append(str(s))

    sys.path.insert(0, os.path.join(repo_root, "src"))
    argv_bak = sys.argv[:]
    sys.argv = argv
    try:
        runpy.run_path(main_py, run_name="__main__")
    finally:
        sys.argv = argv_bak

    npz_path = os.path.join(record_dir, "rollout_episode0.npz")
    for _ in range(5):
        try:
            data = np.load(npz_path); _ = data.files; break
        except Exception: time.sleep(0.3)
    env = SimpleHEMS_d(**env_kwargs)
    out_png_path = here/"trained_policy_rollout.png"
    env.plot_rollout(
        soc_hist=data["soc_hist"], power_hist=data["power_hist"],
        reward_hist=data["reward_hist"], solar_hist=data["solar_hist"],
        demand_hist=data["demand_hist"], substation_power_hist=data["substation_power_hist"],
        save_path=str(out_png_path)
    )
    print(f"✅ Saved: {out_png_path}")

if __name__ == "__main__":
    main()
