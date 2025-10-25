# train_ippo_d_ep.py — Executes EPyMARL in the same process; ENV_KWARGS are injected into register(kwargs) via environment variables.
import os, sys, json, time, yaml, runpy
from pathlib import Path

def load_yaml(p: Path):
    """Safely load a YAML file."""
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    # 1. Load configuration
    here = Path(__file__).parent.resolve()
    cfg_path = here / "ippo_ff_hems_d_ep.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found, please ensure {cfg_path} exists!")
    cfg = load_yaml(cfg_path)

    # 2. Locate EPyMARL's main.py
    repo_root = os.path.abspath(os.path.expanduser(cfg.get("EPYMARL", {}).get("repo_root", "")))
    if not repo_root or "/path/to/your/epymarl" in repo_root:
        raise ValueError("Please provide a valid local path to the EPyMARL repository in ippo_ff_hems_d_ep.yaml under EPYMARL.repo_root")
    main_py = os.path.join(repo_root, "src", "main.py")
    if not os.path.isfile(main_py):
        raise FileNotFoundError(f"EPyMARL main.py not found: {main_py}")

    # 3. Set environment variables so that the custom environment can receive parameters
    env_kwargs = cfg.get("ENV_KWARGS", {})
    os.environ["HEMS_ENV_KWARGS_JSON"] = json.dumps(env_kwargs)

    # 4. Import the environment module to trigger Gymnasium's register()
    #    This allows E-PyMARL to find our environment via gym.make()
    sys.path.insert(0, str(here))
    import hems_d_ep  # noqa: F401

    # 5. Prepare command-line arguments (argv) for E-PyMARL
    # Calculate episode_limit (referred to as time_limit in E-PyMARL)
    hours = float(env_kwargs.get("hours", 24.0))
    dt = float(env_kwargs.get("dt", 1.0))
    time_limit = int(round(hours / dt))

    runner = cfg.get("RUNNER", "episode")

    # This is the argument list passed to EPyMARL src/main.py
    argv = [
        "",  # Placeholder for script name
        "--config=ippo",            # Use the default configuration for IPPO
        "--env-config=gymma",       # Use Gymnasium's environment interface
        "with",
        # --- Key modification here ---
        'env_args.key="HEMSDiscrete-v0"',  # **Must match the ID registered in hems_d_ep.py**
        # ---------------------
        f"env_args.time_limit={time_limit}",
        f"seed={int(cfg.get('SEED', 0))}",
        f"t_max={int(cfg.get('TOTAL_TIMESTEPS', 2000000))}",
        f"runner={runner}",
        "use_tensorboard=False",     # Disable TensorBoard if using wandb
        "common_reward=False",       # IPPO requires independent rewards
        "save_model=True",
        f"save_model_interval={int(cfg.get('TOTAL_TIMESTEPS', 2000000)) // 10}", # Save model every 10%
        f"use_wandb={bool(cfg.get('USE_WANDB', False))}",
        f"wandb_mode={repr(cfg.get('WANDB_MODE', 'offline'))}",
        f"wandb_project={repr(cfg.get('PROJECT', 'HEMS-IPPO'))}",
        f"wandb_team={repr(cfg.get('ENTITY', 'hems'))}",
        f"batch_size_run={int(cfg.get('BATCH_SIZE_RUN', 1))}",
        f"use_cuda={bool(cfg.get('USE_CUDA', False))}",
    ]

    for s in cfg.get("ALG_OVERRIDES", []):
        argv.append(str(s))

    # Set n_test_runs to the same as batch_size_run
    argv += [
        f"test_nepisode={int(cfg.get('BATCH_SIZE_RUN', 1))}",
    ]

    # The episode runner for IPPO (and many other algorithms) requires batch_size to be 1
    if runner == "episode":
        argv += ["batch_size=1", "batch_size_run=1"]

    # 6. Execute E-PyMARL using runpy
    # Backup the current sys.argv, replace it with our constructed list, and execute
    print("--- Preparing to launch E-PyMARL ---")
    print(f"Executing: python {' '.join(argv)}")
    print("------------------------------------")
    
    sys.path.insert(0, os.path.join(repo_root, "src"))
    argv_bak = sys.argv[:]
    sys.argv = argv
    try:
        t0 = time.time()
        runpy.run_path(main_py, run_name="__main__")
        print(f"Training completed in {time.time() - t0:.2f} seconds, the number of env interaction steps is {cfg['TOTAL_TIMESTEPS']}, the number of agents is {cfg['ENV_KWARGS']['num_agents']}.")
    except Exception as e:
        print(f"An error occurred during training: {e}")
    finally:
        # Restore the original sys.argv
        sys.argv = argv_bak

if __name__ == "__main__":
    main()