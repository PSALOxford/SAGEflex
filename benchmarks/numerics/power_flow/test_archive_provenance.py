"""A deployed source archive has verifiable provenance without a Git checkout."""

from benchmarks.numerics.power_flow import measure


def test_archive_runtime_record_does_not_require_git(monkeypatch):
    monkeypatch.setenv('SAGEFLEX_SOURCE_ARCHIVE_SHA256', 'a' * 64)
    monkeypatch.setenv('SAGEFLEX_SOURCE_BASE_COMMIT', 'b' * 40)
    original = measure.subprocess.check_output

    def reject_git(command, *args, **kwargs):
        if command[:2] == ['git', 'rev-parse']:
            raise AssertionError('An explicitly declared archive does not have a Git checkout.')
        return original(command, *args, **kwargs)

    monkeypatch.setattr(measure.subprocess, 'check_output', reject_git)
    recorded = measure.runtime_record()
    assert recorded['git_commit'] is None
    assert recorded['source_origin'] == {
        'kind': 'source_archive', 'archive_sha256': 'a' * 64, 'base_commit': 'b' * 40,
    }
    assert recorded['source_sha256']['benchmarks/numerics/power_flow/measure.py']
