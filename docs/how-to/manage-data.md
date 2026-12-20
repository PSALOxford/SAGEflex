# Initialise and reuse profile data

Every experiment must use an initialized and verified package below project
`data/`. Training does not create or select a default package automatically.

## Create the package

Use the [HEMS project example](configure-experiment.md) in `conf/ippo.py`.
In Python, pass your experiment configuration to both calls. If you choose
custom profiles, fill the CSV templates before you run the last line.

```python
import sageflex

config = sageflex.load_config("conf/ippo.py")
profiles = sageflex.init_data(config=config)
report = sageflex.verify_data(profiles, config=config)
```

From the terminal, use the same configuration:

```shell
uv run sageflex init-data --config conf/ippo.py
```

When asked whether to provide custom data, answer `no` to use compatible
bundled profiles. Answer `yes` to select custom groups and source counts.
Specify the time resolution in either case.
The command creates templates and a `data-plan.json`. You must supply the
measurements for any groups that you selected as custom data.

## Verify the package from the terminal

```shell
uv run sageflex verify-data data/hems --config conf/ippo.py
```

Verification checks the manifest, CSV schema, values, timeline, plan, and
requirements from the config. It then writes a certificate tied to the file contents.
Training and sweeps reject missing or stale certificates before JAX
compilation.

## Reuse it safely

One package can support many agent counts and networks when its verified source
pool and profile groups are sufficient. Assignment modes are independent for
agents, each device type, and network-owned demand:

- `shared`: all targets use the first sorted source ID;
- `unique`: target $i$ uses sorted source ID $i$;
- `sample_with_replacement`: each target samples one source ID once for the
  complete run using `assignment_seed`.

Replacement assignment never remaps a device on every episode. Dataset
episodes remain chronological within each source trajectory.

See [Tutorial 1](../tutorials/1_dataset.ipynb) for profile conversion and plots, and
{doc}`../how-to/dataset-authoring` for the exact CSV and manifest format.
