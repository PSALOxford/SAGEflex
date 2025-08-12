# train_ippo_c_ep.py — 同进程执行 EPyMARL；ENV_KWARGS 通过环境变量注入到 register(kwargs)
import os, sys, json, time, yaml, runpy
from pathlib import Path

def load_yaml(p: Path):
    """安全地加载 YAML 文件。"""
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    # 1. 加载配置
    here = Path(__file__).parent.resolve()
    cfg_path = here / "ippo_ff_hems_c_ep.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"配置文件未找到，请确保 {cfg_path} 存在！")
    cfg = load_yaml(cfg_path)

    # 2. 定位 EPyMARL 的 main.py
    repo_root = os.path.abspath(os.path.expanduser(cfg.get("EPYMARL", {}).get("repo_root", "")))
    if not repo_root or "/path/to/your/epymarl" in repo_root:
        raise ValueError("请在 ippo_ff_hems_c_ep.yaml 的 EPYMARL.repo_root 填写本地 EPyMARL 仓库的有效路径")
    main_py = os.path.join(repo_root, "src", "main.py")
    if not os.path.isfile(main_py):
        raise FileNotFoundError(f"EPyMARL main.py 未找到：{main_py}")

    # 3. 设置环境变量，以便自定义环境能够接收参数
    env_kwargs = cfg.get("ENV_KWARGS", {})
    os.environ["HEMS_ENV_KWARGS_JSON"] = json.dumps(env_kwargs)

    # 4. 导入环境模块，以触发 Gymnasium 的 register()
    #    这将使 E-PyMARL 能通过 gym.make() 找到我们的环境
    sys.path.insert(0, str(here))
    import hems_c_ep  # noqa: F401

    # 5. 准备 E-PyMARL 的命令行参数 (argv)
    # 计算 episode_limit (在 E-PyMARL 中称为 time_limit)
    hours = float(env_kwargs.get("hours", 24.0))
    dt = float(env_kwargs.get("dt", 1.0))
    time_limit = int(round(hours / dt))

    runner = cfg.get("RUNNER", "episode")

    # 这是传递给 EPyMARL src/main.py 的参数列表
    argv = [
        "",  # 脚本名称占位符
        "--config=ippo",            # 使用 ippo 的默认配置
        "--env-config=gymma",       # 使用 gymnasium 的环境接口
        "with",
        # --- 关键修改在这里 ---
        'env_args.key="HEMSDiscrete-v0"',  # **必须与 hems_c_ep.py 中注册的 ID 匹配**
        # ---------------------
        f"env_args.time_limit={time_limit}",
        f"seed={int(cfg.get('SEED', 0))}",
        f"t_max={int(cfg.get('TOTAL_TIMESTEPS', 2000000))}",
        f"runner={runner}",
        "use_tensorboard=False",     # 如果使用 wandb，可以关掉 tensorboard
        "common_reward=False",       # IPPO 需要独立奖励
        "save_model=True",
        f"save_model_interval={int(cfg.get('TOTAL_TIMESTEPS', 2000000)) // 10}", # 每 10% 保存一次模型
        f"use_wandb={bool(cfg.get('USE_WANDB', False))}",
        f"wandb_mode={repr(cfg.get('WANDB_MODE', 'offline'))}",
        f"wandb_project={repr(cfg.get('PROJECT', 'HEMS-IPPO'))}",
        f"wandb_team={repr(cfg.get('ENTITY', 'hems'))}",
        f"batch_size_run={int(cfg.get('BATCH_SIZE_RUN', 1))}",
        "use_cuda=False",
    ]

    for s in cfg.get("ALG_OVERRIDES", []):
        argv.append(str(s))

    # IPPO (以及许多其他算法) 的 episode runner 要求 batch_size 为 1
    if runner == "episode":
        argv += ["batch_size=1", "batch_size_run=1"]

    # 6. 使用 runpy 执行 E-PyMARL
    # 备份当前的 sys.argv，用我们构造的列表替换它，然后执行
    print("--- 准备启动 E-PyMARL ---")
    print(f"执行: python {' '.join(argv)}")
    print("--------------------------")
    
    sys.path.insert(0, os.path.join(repo_root, "src"))
    argv_bak = sys.argv[:]
    sys.argv = argv
    try:
        t0 = time.time()
        runpy.run_path(main_py, run_name="__main__")
        print(f"训练完成，用时 {time.time() - t0:.2f} 秒。")
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
    finally:
        # 恢复原始的 sys.argv
        sys.argv = argv_bak

if __name__ == "__main__":
    main()