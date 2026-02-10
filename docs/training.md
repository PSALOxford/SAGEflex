# Training the model

The train script is located at `src/train.py`. The script uses [hydra](https://hydra.cc) and OmegaConf to provide configuration and override parameters. Example invocations:

```shell
python src/train.py --config-path conf/ippo_ff_hems_c.yaml
python src/train.py --config-path conf/ippo_ff_hems_d.yaml
python src/train.py --config-path conf/ippo_ff_hems_c.yaml algorithm=IPPO seed=123
```

The training process can also log to a [Weights & Biases](https://wandb.ai) account. This is recommended, particularly if you are implementing a new environment and want to see training progress. The training process can be run without a W&B account, in which case it will log basic statistics to the standard output.

The primary method of passing the suite of parameters that are needed for MARL training is via a YAML file, with the `--config-path` option to the training script as shown in the above example.

## Configuration

SAGEflex experiments are configured via YAML files that specify the environment, algorithm, training hyperparameters, and logging settings.

### Environment Configuration

These parameters define which environment is used and how it is instantiated.

- **ENV_NAME**: String identifier of the environment to load. This should
  correspond to a registered JaxMARL-compatible environment.
- **ENV_KWARGS**: Dictionary of keyword arguments passed directly to the
environment constructor. Common parameters include: **num_agents** (number of agents) and **dt** (simulation time step)

### Algorithm Selection

- **ALGORITHM**: Specifies the training algorithm, currently only `IPPO` is supported.

### Training Configuration

- **TOTAL_TIMESTEPS**:
Total number of environment interaction steps across all environments and updates.
- **NUM_ENVS**: Number of parallel environments run in vectorised form
- **NUM_STEPS**: Number of steps collected per environment before policy update
- **NUM_MINIBATCHES**: Number of minibatches used when updating policy
- **UPDATE_EPOCHS**: Number of optimisation epochs

### Optimisation and PPO parameters

- **LR**: Learning rate for the optimiser
- **ANNEAL_LR**: Whether to anneal the learning rate
- **GAMMA**: Discount factor for future rewards
- **GAE_LAMBDA**: Lambda parameter for Generalised Advantage Estimation (GAE)
- **CLIP_EPS**: PPO clipping parameter controlling the size of policy updates
- **ENT_COEFF**: Entropy regularisation coefficient
- **VF_COEF**: Weight of value function loss term
- **MAX_GRAD_NORM**: Maximum norm for gradient clipping

### Policy Architecture

- **ACTIVATION**: Activation function used in neural network layers, such as `tanh` or `relu`
- **INIT_LOG_STD**: Initial log standard deviation for Gaussian policies in continuous action spaces. Only relevant for continuous-control environments.

### Model Saving

- **SAVE_PATH**: Directory where trained models and checkpoints are stored

### Reproducibility

- **SEED**: Base random seed used for environment initialisation and training
- **NUM_SEEDS**: Number of independent runs with different random seeds

### Logging using WandB

- **ENTITY**: WandB entity name
- **PROJECT**: WandB project name under which runs will be grouped
- **WANDB_MODE**: One of `online` or `offline`. If `offline` only local logs are kept