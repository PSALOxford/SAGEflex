# Experiment configs

Configs are grouped by environment first. Inside each environment directory,
the filename starts with the algorithm so that comparable experiments sit next
to one another:

```text
conf/
├── hems/             # HEMS: ippo, mappo, qmix, and primal-dual variants
├── distnet/           # IEEE distribution-network experiments
├── trans_distnet/     # coupled transmission-distribution experiments
├── baselines/         # versioned science-baseline protocols, then environment
└── sweeps/            # sweep specifications, then environment
```

For example:

```bash
uv run sageflex train conf/hems/ippo_500.py
uv run sageflex train conf/hems/qmix.py
uv run sageflex train conf/hems/prdl_qmix.py
```

Names containing `smoke` are intentionally tiny integration checks. The
`*_500.py` PPO configs and the full `qmix.py` / `prdl_qmix.py` configs run 500
updates. The old flat config paths are not aliases: use the environment
directory explicitly so a saved command identifies both the environment and
algorithm.
