# visualize.py
import os
import jax
import jax.numpy as jnp
import numpy as np  # onp is not used here, standard np is fine
import hydra
from omegaconf import OmegaConf
import jaxmarl
from flax.training import checkpoints

# --- 确保 ActorCritic 类是从您的离散版本训练脚本中导入的 ---
# 假设 IPPO.py 包含的是处理离散动作的原始 ActorCritic
from IPPO import ActorCritic

@hydra.main(version_base=None, config_path="config", config_name="ippo_ff_hems")
def main(config):
    config = OmegaConf.to_container(config)

    # 1. 初始化环境 (这部分不变)
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])

    # 2. 初始化网络和训练状态
    rng = jax.random.PRNGKey(config["SEED"])

    # --- CHANGE START ---
    # 使用 .n 获取离散动作空间的数量
    action_dim = env.action_space(env.agents[0]).n 
    # --- CHANGE END ---

    network = ActorCritic(action_dim, activation=config["ACTIVATION"])
    init_x = jnp.zeros(env.observation_space(env.agents[0]).shape)
    
    rng, _rng = jax.random.split(rng)
    init_params = network.init(_rng, init_x)["params"]
    
    # 3. 加载模型 (这部分不变)
    relative_load_path = config.get("SAVE_PATH", "models/hems_ppo")
    absolute_load_path = os.path.abspath(relative_load_path)
    loaded_params = checkpoints.restore_checkpoint(ckpt_dir=absolute_load_path, target=init_params)

    if loaded_params is None:
        raise FileNotFoundError(f"Could not load model checkpoint from: {absolute_load_path}. Please train the model first.")

    print(f"Model loaded successfully from {absolute_load_path}")
    
    # 4. 运行一个 rollout
    key = jax.random.PRNGKey(100)
    obs, state = env.reset(key)

    soc_hist, power_hist, reward_hist, solar_hist, demand_hist = [], [], [], [], []

    print("Running visualization rollout...")
    for _ in range(env.episode_length):
        soc_hist.append(state.soc[0])
        solar_hist.append(env.solar_profile[0, state.t])
        demand_hist.append(env.demand_profile[0, state.t])

        obs_batch = jnp.stack([obs[a] for a in env.agents])
        
        pi, _ = network.apply({"params": loaded_params}, obs_batch)

        # --- CHANGE START ---
        # **关键**: 对于离散策略，使用 .mode() 获取最可能的动作
        rng, _rng = jax.random.split(rng)
        # actions_discrete = pi.sample(seed=_rng)
        actions_discrete = pi.mode()
        
        # 记录 agent_0 的动作，并将其转换为功率值用于绘图
        action_0 = actions_discrete[0]
        power_control_coeff_0 = (action_0 - 2) / 2.0
        commanded_power = power_control_coeff_0 * env.max_power
        power_hist.append(commanded_power)
        
        # 将整数动作转换回环境需要的字典格式
        actions = {agent: actions_discrete[i] for i, agent in enumerate(env.agents)}
        # --- CHANGE END ---

        # 步进环境
        key, step_key = jax.random.split(key)
        obs, state, rewards, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(rewards['agent_0'])

        if dones["__all__"]:
            break

    print("Rollout finished. Generating plot...")
    
    # 5. 调用绘图函数 (这部分不变)
    env._plot_rollout(soc_hist, power_hist, reward_hist, solar_hist, demand_hist, save_path="trained_policy_rollout.png")

if __name__ == "__main__":
    main()