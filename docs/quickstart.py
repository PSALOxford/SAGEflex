"""Train, evaluate, and plot the maintained three-home CUDA tutorial."""

import sageflex
from sageflex.viz_tools import plot_run_costs

config = sageflex.load_config("conf/hems/ippo_quickstart.py")
training_result = sageflex.train(config)
sageflex.evaluate(training_result.run_directory)
plot_run_costs(training_result.run_directory)
sageflex.plot_dispatch(training_result.run_directory)
