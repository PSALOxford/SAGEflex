# Initialise and reuse profile data

Every runnable experiment points to an initialised and verified package below
repository `data/`. There is no implicit runtime default.

## Create the package

Use the experiment config so the terminal can resolve agent, device, and
network profile schemas:

```shell
uv run sageflex init-data --config conf/hems/ippo.py
```

Answer `no` at the first question to use compatible bundled source profiles.
Answer `yes` to select custom profile groups, source counts, and resolution.
The command creates templates and a `data-plan.json`; it does not invent your
measurements.

## Verify it

```shell
uv run sageflex verify-data data/hems --config conf/hems/ippo.py
```

Verification checks the manifest, CSV schema, values, timeline, plan, and
config-resolved requirements before writing a content-bound certificate.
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

See {doc}`../tutorials/05_training_tutorial_2` for raw-to-processed plots and
{doc}`../tutorials/06_dataset_authoring` for the exact CSV and manifest format.
