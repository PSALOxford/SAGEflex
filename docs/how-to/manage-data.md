# Initialise and reuse profile data

Every experiment must use an initialized and verified package below repository
`data/`. Training does not create or select a default package automatically.

## Create the package

Use the experiment config so the terminal can resolve agent, device, and
network profile schemas:

```shell
uv run sageflex init-data --config conf/hems/ippo.py
```

When asked whether to provide custom data, answer `no` to use compatible
bundled profiles. Answer `yes` to select custom groups and source counts.
Specify the time resolution in either case.
The command creates templates and a `data-plan.json`. You must supply the
measurements for any groups that you selected as custom data.

## Verify it

```shell
uv run sageflex verify-data data/hems --config conf/hems/ippo.py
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

See {doc}`../tutorials/05_training_tutorial_2` for raw-to-processed plots and
{doc}`../tutorials/06_dataset_authoring` for the exact CSV and manifest format.
