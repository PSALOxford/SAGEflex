# Training

The training runner is at `src/train.py`. It takes a single `--config` argument pointing to a Python config file:

```shell
uv run src/train.py --config conf/ippo_hems_smoke_2node.py
```

or, with a data path for dataset-backed training:

```shell
uv run src/train.py --config conf/primal_dual_mappo_het_ieee13.py --data-path /path/to/data/
```

or, to generate more complex 6-node example data on the fly and to skip the validation:

```shell
uv run src/train.py \
  --config conf/ippo_hems.py \
  --generate-example-6-node-data \
  --data-path src/sageflex/data/envs/example_6_nodes_csv \
  --validation none
```

## Configuration files

Configuration is a plain Python file that exposes a `config` dictionary. The loader reads `config` from the module and maps keys to the appropriate `TrainingConfig` dataclass for the chosen algorithm. Any key not recognised by the dataclass is silently ignored, so helper variables can sit alongside the dict.

```python
# conf/my_experiment.py
config = dict(
    algorithm="ippo",          # "ippo" or "primal_dual_marl"
    network_name="hems",
    action_type="discrete",    # "discrete" or "continuous"
    seed=42,
    learning_rate=3e-4,
    # ... other fields
    agent_configs=[...],       # required — see Agent configuration below
)
```

The `algorithm` key selects the trainer. Setting `algorithm="primal_dual_marl"` with `policy_variant="mappo_homo"` or `policy_variant="mappo_het"` selects the corresponding MAPPO critic variant inside the primal-dual trainer.

The following configuration files are provided with SAGEflex:

| Config file | Algorithm | Environment |
|---|---|---|
| `conf/ippo_hems_smoke_2node.py` | IPPO | HEMS smoke test using the repo-included 2-node dataset |
| `conf/primal_dual_mappo_het_ieee13.py` | Primal-Dual MAPPO | IEEE-13 distribution network, 3 heterogeneous agents |
| `conf/primal_dual_mappo_het_trans_distnet.py` | Primal-Dual MAPPO | Hierarchical case14 transmission + IEEE-13 distribution network |
| `conf/primal_dual_mappo_het_trans_distnet_unconstrained.py` | Primal-Dual MAPPO | Hierarchical case14 + IEEE-13 baseline with network constraint learning rates disabled |

The 2-node dataset at `src/sageflex/data/envs/example_2_nodes_csv/` is only compatible with the smoke configs under `conf/*_smoke*.py`.

## Configuration reference

All configuration parameters are documented on the `TrainingConfig` dataclass for each algorithm:

- {class}`sageflex.algorithms.config.BaseTrainingConfig` — fields shared by all trainers (optimisation, PPO, agent configs)
- {class}`sageflex.algorithms.ippo.TrainingConfig` — IPPO-specific fields
- {class}`sageflex.algorithms.primal_dual_marl.TrainingConfig` — primal-dual-specific fields (policy variant, dual iterations, constraint learning rates)

### Constraints

Constraints are specified as a dictionary mapping constraint names to scalar values.

**`constraint_coeffs`** — fixed penalty coefficients used by IPPO, and by the primal-dual trainer when `constraint_mode="fixed"`:

```python
constraint_coeffs={
    "soc_step":  50.0,
    "soc_end":   50.0,
    "temp_step": 50.0,
    "temp_end":  50.0,
    "gen_ramp":   0.0,
    "substation": 50.0,
},
```

**`constraint_lrs`** — per-constraint dual variable learning rates for the primal-dual trainer when `constraint_mode="dual"`. A rate of `0.0` freezes that multiplier:

```python
constraint_lrs={
    "soc_step":  150.0,
    "soc_end":   150.0,
    "temp_step": 150.0,
    "temp_end":  150.0,
    "gen_ramp":  150.0,
    "voltage":     0.0,   # frozen — not enforced this run
},
```

### Agent configuration

`agent_configs` is a required list of per-agent dictionaries. Each entry names an agent and lists its devices. The number of agents is derived from the length of this list.

Each device dictionary must include a `type` field (`"battery"`, `"heat_pump"`, or `"gen"`) and a `device_name`, followed by device-specific parameters:

```python
agent_configs=[
    dict(
        agent_name="agent_home_0",
        devices=[
            dict(type="battery", device_name="battery_main",
                 capacity=9.0, max_power=4.0, end_soc_target=4.5,
                 solar_scaler=0.8, net_index=0),
            dict(type="heat_pump", device_name="heat_pump_main",
                 p_rated=5.6, p_rated_ref=5.6, c_th=2.0, r_th=5.0,
                 cop=2.25, theta_r=20.0, end_temp_target=20.0,
                 deadband=1.0, temp_t_penalty_coeff=1.0,
                 temp_end_penalty_coeff=2.0),
            dict(type="gen", device_name="gen_main",
                 p_max=4.5, p_min=0.9, ramp_up=0.5, ramp_down=0.5,
                 solar_scaler=1.0, net_index=14),
        ],
    ),
    # ... more agents
],
```

`net_index` (optional) connects a device to a node in the distribution network model.

If you are supplying custom time-series data, run the validation workflow before training:
see [Data Validation](data-validation.md).

## Outputs

After training completes, the runner saves artefacts under `outputs/<algorithm_dir>/`:

- **Model parameters** (`checkpoints`) — a serialised Flax parameter tree (`.msgpack`)
- **Training history** (`results`) — a JSON file containing per-step metrics (cost, losses, constraint violations, dual variable values)
- **Training curves** — a PNG figure plotted from the history, saved under `outputs/<algorithm_dir>/figures/`

## Evaluation

### Trained policy

```bash
uv run src/test.py --config conf/ippo_hems_smoke_2node.py
```

The checkpoint path is auto-derived from the config. To specify one explicitly:

```bash
uv run src/test.py --config conf/ippo_hems_smoke_2node.py --model outputs/rl/checkpoints/<stem>.msgpack
```

### Random policy baseline

```bash
uv run src/test.py --config conf/ippo_hems_smoke_2node.py --force_random_policy
```

Uses randomly-initialised network weights instead of loading a checkpoint. Outputs are saved with a `random_` prefix so they do not overwrite trained-policy results. Useful for sanity-checking that the trained policy meaningfully outperforms chance.

### Evaluation output

Both modes print a summary and save results to `outputs/rl/results/`:

```
Evaluation summary | substationFreq: 0.12 | substationMag: 0.03 | EndFreq: 0.06 | EndMag: 0.01 | MeanDailyCost: 312.4
```

A rollout plot for a specific test day is saved to `outputs/rl/figures/` (skipped if `num_agents > 10`):

```bash
uv run src/test.py --config conf/ippo_hems_smoke_2node.py --data-idx 5
```

## Dataset-backed training flow (validation + providers)

Use the validated-data runner when training from canonical datasets:

```bash
uv run python src/train.py \
  --config conf/ippo_hems_smoke_2node.py
```

This runner:
- validates the raw CSV dataset before training (default `--validation basic`)
- use `--validation full` for the slower row-by-row schema scan
- use `--validation none` to skip raw CSV validation entirely
- `--episode-provider grain` skips raw CSV validation and validates the artifact manifest when the provider is constructed
- reads `manifest.json` for `episode_length`
- injects an episode provider into the training config.
- See [Data Validation](data-validation.md) for the mode breakdown.

### In-memory provider

Default mode:

```bash
uv run python src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --episode-provider inmemory
```

### Grain provider (artifact-backed)

1. Build artifacts:

```bash
uv run python src/sageflex/data/build_training_store.py src/sageflex/data/envs/example_6_nodes_csv
```

2. Train with grain provider:

```bash
uv run python src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --episode-provider grain
```

Optional explicit artifact path:

```bash
uv run python src/train.py \
  --config conf/ippo_hems_smoke_2node.py \
  --episode-provider grain \
  --artifacts-dir /abs/path/to/artifacts
```

**Note**: the Grain provider reads the training-store artifact directory, not the raw CSV files. Use the in-memory provider when you want to validate or load the CSV dataset directly.

The validation mode only covers the raw CSV dataset for `inmemory` runs. If you use `--episode-provider grain`, the runner skips raw CSV validation, uses the artifact manifest as the source of truth, and still needs a built training-store artifact directory. The raw CSV files are not consulted in this mode; the run can still fail later if the artifacts are missing or stale.

## Troubleshooting

- `Artifacts manifest not found ... artifacts.manifest.json`:
  - run `uv run python src/sageflex/data/build_training_store.py <dataset_dir>`
  - or pass `--artifacts-dir` if artifacts are stored elsewhere.
- `num_devices mismatch` / `episode_length mismatch` from `GrainEpisodeProvider`:
  - ensure dataset and artifacts are built from the same source manifest
  - rebuild artifacts after changing canonical data or preprocessing settings.
- Validation fails before training:
  - run validator directly for details:
  - `uv run python src/sageflex/data/validation/validator.py <dataset_dir> --config <agent_config.py>`
