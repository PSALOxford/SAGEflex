# Installation

SAGEflex requires Python 3.12+ and uses [uv](https://docs.astral.sh/uv/) for dependency management.

Clone the repository and move into it:

```shell
git clone https://github.com/PSALOxford/SAGEflex
cd SAGEflex
```

Install the package and its dependencies:

```shell
uv sync
```

The install provides the `sageflex` command. If the `uv` environment is not
activated, invoke it as `uv run sageflex`. Verify the public entry point with:

```shell
uv run sageflex --help
```

For GPU support, install the appropriate JAX backend as an extra:

```shell
uv sync --extra cuda12   # NVIDIA GPU (CUDA 12)
uv sync --extra tpu      # Google TPU
```

To include development dependencies (pytest, etc.):

```shell
uv sync --group dev
```

W&B mirroring is optional and is not imported by normal local runs. Install it
only for `tracking_mode="offline"` or `"online"` and later sync:

```shell
uv sync --extra tracking
```

## Testing

Run the test suite with:

```shell
uv run pytest -vv
```

The test suite should pass without any errors -- if you encounter any errors, have a look at
https://github.com/PSALOxford/SAGEflex/issues to see if this is a known issue. Otherwise,
report a new issue with your OS, Python version, and the configuration files used along with
the error message obtained.

## Next steps

Run the CPU smoke experiment:

```shell
uv run sageflex init-data --config conf/hems/ippo_smoke_2node.py
uv run sageflex verify-data data/hems --config conf/hems/ippo_smoke_2node.py
uv run sageflex train conf/hems/ippo_smoke_2node.py
```

The command prints a run directory. Evaluate it with
`uv run sageflex evaluate runs/<run>`. See {doc}`training`, {doc}`evaluation`,
and {doc}`sweeps-and-tracking` for the full lifecycle.
