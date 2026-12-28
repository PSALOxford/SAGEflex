# Release checklist

The manual `Release checks` workflow prepares verified test profiles and
runs the unit suite. It records the commit and distribution checksums, then
installs the wheel in a fresh environment and runs the CPU quickstart and
power flow example outside the checkout. It has read-only repository access.

## Prepare one version

1. Choose a semantic version and update it in `pyproject.toml` and
   `docs/conf.py`.
2. Add the same version and release date to `CITATION.cff`.
3. Move the relevant `CHANGELOG.md` entries from `Unreleased` into a dated
   version heading.
4. Confirm that benchmark and science records name the source commits they
   actually measured. Do not relabel an old record as a new release result.

## Verify the candidate

Set `HEDGE_DIR` to the HEDGE checkout prepared in
[Tutorial 1](tutorials/1_dataset.ipynb). From a clean release checkout, run

```bash
bash ci/check_pr_build.sh --full
bash ci/run_notebooks.sh
bash ci/build_docs.sh
uv build
```

Manually dispatch the `tests` workflow on the same candidate branch for the full
Linux, macOS, and Windows suite. Ordinary PRs run Linux portability checks,
typing, and two installed training smokes. The separate
manual `Release checks` workflow verifies Linux packaging, not the full matrix.

Install the built wheel into a fresh environment and run `sageflex --help` plus
the CPU quickstart. If compiled behavior changed, also regenerate the relevant
clean CPU/GPU benchmark evidence rather than copying prior measurements.

Review the generated HTML tree and its downloads separately from the
source checkout. Publish only `docs/_build/html/` after approval. Keep the
Sphinx cache, private benchmark records and original trial identifiers out
of the site. The site substitutes `~/` for home directories in historical
JSON downloads. Check the numerical fields against the original records.
Audit Git history separately before changing repository visibility.

Offer the extended CLNR profiles as a separate optional download.

## Build the CLNR archive

Put the three original [CLNR TC1a trial files](https://www.networkrevolution.co.uk/resources/project-data/)
in one directory.

- `CustomerTestCellDefinition.csv`
- `HalfHourlyDataSource.csv`
- `TrialMonitoringDataHH.csv`

Use a SAGEflex checkout that matches the installed version. From an empty
output directory, run

```shell
python /path/to/SAGEflex/ci/package_clnr.py /path/to/trial
```

Keep `sageflex-profiles-clnr-data-<version>.zip` and the matching
`sageflex-profiles-clnr-data-<version>.zip.sha256` file together. Include only `clnr-data/demand.npy`,
`clnr-data/provenance.json` and `clnr-data/DATA_LICENSES.md` in the ZIP.
Exclude raw meter IDs and paper inputs. CS4 uses a separate resampled
population.

Check the three input hashes in `provenance.json` against the source files.
Verify the household count, retained dates and array dimensions.

- Of 2,953 Logica homes in TC1a region 1, 2,116 have observations for more
  than 99% of the 35,040 retained half hours between 1 May 2011 and 7 May 2013.
- The builder linearly interpolates gaps by index before selecting days.
  The 365 selected days span 1 January 2012 through 5 January 2013, omitting
  11 and 20 February, 25 October, 29 November and 19 December 2012 and
  2 January 2013. Interpolation supplies all readings for 5,350 household-days.
- The array has shape `(2116, 365, 48)` in household, day and half-hour order.
  The builder divides each half-hourly energy reading in kWh by that
  household's maximum over the selected days, with no temporal resampling.

## Prepare project archives

Run `uv run python ci/package_demos.py dist/demos` from the checkout.
Each archive has a version and SHA-256 sidecar. The wheel supplies the
project's local SAGEflex dependency. Follow the
[paper guide](../demonstration_projects/PAPER.md) to package
`distnet`, `policy_gallery` and `cs4_ieee8500_single_device_20261116`
with `ci/package_benchmarks.py --dataset`. Keep large household profiles
outside the wheel.
For a combined offline bundle, include the verified inputs in the demos.
The `--include-inputs` build checks the certified files. It rejects
additional profile files except for `verification.json`, `encoding.json`,
`provenance.json` and `DATA_LICENSES.md`. Keep trial identifiers out of
these metadata files.

## Test local archives before publication

For an offline or pre-release check, put the versioned ZIPs and their
`.sha256` files in one directory. Set `SAGEFLEX_RESOURCES` to its absolute
path before running `sageflex download` or `sageflex init` with `--demo` or
`--demos`. These commands will read local archives for the installed version.

From the archive directory, run the command for your shell.

```bash
export SAGEFLEX_RESOURCES="$PWD"
```

```powershell
$env:SAGEFLEX_RESOURCES = (Get-Location).Path
```

If you have a combined `sageflex-inputs-<version>.zip`, put it in the same
directory to include the paper inputs during project creation. To test the
individual dataset downloads, leave the combined ZIP out.

In the same shell, switch to an empty directory and test the installed wheel.

- Follow the [CLNR download and 24-household example](reference/data.md#extended-household-demand).
  Check that the example uses distinct profiles and that repeating the
  download preserves local edits.
- Run `sageflex init study --demos` and check each project's lockfile.
  Test each paper dataset in its own project.

To enable remote downloads, attach approved archives and their checksums to
the matching `v<version>` release. Use a fresh shell with `SAGEFLEX_RESOURCES`
unset to check the hosted downloads. Once the package is available on PyPI,
verify `pip install sageflex` and `uv add sageflex` in clean environments
before updating the install page.

## Publish explicitly

After maintainers approve the candidate, create the version tag and hosted
release from that exact commit, then upload the already verified distributions
through the chosen package index's authenticated release process. Record the
release commit and artifact digests in the hosted release notes. Credentials
belong in the release service or local credential store, never in repository
files.

Publication is an operator action, not a fallback from failed verification. If
any upload fails, keep the local candidate and diagnose the failure before
retrying the same version and artifact bytes.
