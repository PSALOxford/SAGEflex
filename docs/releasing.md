---
orphan: true
---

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

From a clean checkout of the intended release commit, run:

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

Keep the four-home HEDGE example bundled for Tutorial 1. Offer the extended
CLNR profiles as a separate optional download.

## Build the CLNR archive

Obtain the original [CLNR TC1a trial data](https://www.networkrevolution.co.uk/resources/project-data/).
Put `CustomerTestCellDefinition.csv`, `HalfHourlyDataSource.csv` and
`TrialMonitoringDataHH.csv` in one directory. With SAGEflex installed, run
the following command in an empty output directory.

```shell
python /path/to/SAGEflex/ci/package_clnr.py /path/to/trial
```

Check the three source digests, [calendar and count](reference/data.md#extended-household-demand)
and the three archive members. Only `demand.npy`, `provenance.json` and
`DATA_LICENSES.md` belong in `clnr-data/`. Keep the resulting ZIP and
SHA-256 sidecar together for offline use. Do not bundle raw meter IDs or
the separate paper input archive with the demand shapes.

To try the local archive in a new project, stay in the output directory
and set `SAGEFLEX_RESOURCES` to that directory. In a POSIX shell run

```bash
export SAGEFLEX_RESOURCES="$PWD"
sageflex init homes
cd homes
sageflex download clnr-data
```

The original TC1a files yield 2,116 profiles. Confirm that the
[24-household HEMS example](reference/data.md#extended-household-demand)
uses distinct profiles and that a second download preserves local edits.

## Prepare project archives

Run `uv run python ci/package_demos.py dist/demos` from the checkout.
Each archive has a version and SHA-256 sidecar. The wheel supplies the
project's local SAGEflex dependency. Follow the
{download}`paper guide <../demonstration_projects/PAPER.md>` to package
`distnet`, `policy_gallery` and `cs4_ieee8500_single_device_20261116`
with `ci/package_benchmarks.py --dataset`. Test each download inside its
project. Keep large household profiles outside the wheel.
For a combined offline bundle, include the verified inputs in the demos.
The `--include-inputs` build checks the certified files. It rejects
additional profile files except for `verification.json`, `encoding.json`,
`provenance.json` and `DATA_LICENSES.md`. Keep trial identifiers out of
these metadata files.

Set `SAGEFLEX_RESOURCES` to the absolute archive directory and test the
installed wheel in an empty directory. Run `sageflex init study --demos`
and check the individual project lockfiles. To enable remote downloads,
attach approved archives and their sidecars to the matching `v<version>`
release. Once the package is available on PyPI, verify `pip install sageflex`
and `uv add sageflex` in clean environments before updating the install page.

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
