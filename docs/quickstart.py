"""Train, evaluate, and plot the maintained three-home CUDA tutorial."""

import sageflex
from sageflex.viz import plot_run_costs

config = sageflex.load_config("conf/hems/ippo_quickstart.py")
result = sageflex.train(config)
sageflex.evaluate(result.run_dir)
plot_run_costs(result.run_dir)
sageflex.plot_dispatch(result.run_dir)
