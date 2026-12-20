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
uv run sageflex init-data --config conf/hems/ippo_500.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_500.py
uv run sageflex train conf/hems/ippo_500.py
uv run sageflex train conf/hems/qmix.py
uv run sageflex train conf/hems/prdl_qmix.py
uv run sageflex train conf/hems/ippo_hedge_smoke.py
```

Every runnable config starts with its required `data_path`, a subpath below the
project `data/` directory. `profile_assignments` lower in the file contains only
static source assignments and their seed.
Configs may deliberately share one verified package: the HEMS examples above
all use `data/hems`, so initialization and verification happen once.

`conf/hems/ippo.py`, `conf/distnet/ippo_ieee13_d5.py`, and
`conf/trans_distnet/prdl_mappo.py` are the commented reference configs for the
three built-in environments. Smaller or derived configs stay concise.

Names containing `smoke` are short integration checks. The
`*_500.py` PPO configs run 500 updates; the full `qmix.py` / `prdl_qmix.py`
configs run 1000 updates. Use the environment directory in config paths; old
flat paths are not aliases. A saved command then identifies both the environment
and algorithm.

`conf/hems/ippo_hedge_smoke.py` is the configuration for [the HEDGE example](../docs/how-to/train-with-hedge.ipynb).
It expects the tutorial's verified `data/hedge-study` package and retains the
four sample homes' converted demand and solar peak powers.

## Three-site training examples

The [training notebooks](../docs/tutorials/index.md) use
`sageflex.examples.three_site_dispatch`. To edit files instead, initialise
the [three-site project](../demonstration_projects/three_site_dispatch/README.md).
Both use the settings in `src/sageflex/examples/three_sites.py`.
