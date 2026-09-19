# Release checklist

Release verification and release publication are deliberately separate. The
manual `Release checks` workflow builds and installs a candidate, but it has no
credentials or step that can create a tag, hosted release, or package upload.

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
Linux, macOS, and Windows suite. Ordinary PRs run full numerical coverage only
on Linux; their macOS/Windows checks are deliberately smaller. The separate
manual `Release checks` workflow verifies Linux packaging, not the full matrix.

Install the built wheel into a fresh environment and run `sageflex --help` plus
the CPU quickstart. If compiled behavior changed, also regenerate the relevant
clean CPU/GPU benchmark evidence rather than copying prior measurements.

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
