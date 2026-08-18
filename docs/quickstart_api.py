"""Executable Python equivalent of the account-free CPU quickstart."""

import sageflex


config = sageflex.load_config("conf/hems/ippo_smoke_2node.py")
training = sageflex.train(config)
evaluation = sageflex.evaluate(
    training.run_directory,
    evaluation_seeds=(1001,),
    max_episodes=1,
)
figure_path = sageflex.plot_dispatch(
    training.run_directory,
    evaluation_seed=1001,
    episode_index=0,
)

print(f"Python quickstart run: {training.run_directory}")
print(
    "Python quickstart evaluation cost: "
    f"{evaluation.aggregate.economic_cost_mean:.4f}"
)
print(f"Python quickstart dispatch: {figure_path}")
