"""Archive the identified CS4 source arrays, preparation and reference records."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

from benchmarks.case_study_4.prepare_dataset import file_sha256


README = """# IEEE8500 GradMAP source dataset and CS4 preparation

This package contains all four physical NPY input files read by the archived
100k-agent IEEE8500 GradMAP worker, its source snapshot and case records,
small network references, and the new CS4 training-only preparation.
It does not contain expanded million-agent trajectories or GPU caches.

The source loader uses the first396 source days. Training is day indices
[0,365), test is[365,396), with no validation split. Sources are paired by
day index across different historical years, not by a shared real-world date.
See MANIFEST.json for the actual calendar mapping and dropped source dates.

prepared/ contains endpoint-aligned interpolation to96 samples per source day.
Demand maxima are fitted separately per household on365 training days; the
solar maximum uses the same training days. Price and temperature stay in
GBP/kWh and degC. This differs from the old396-day demand/solar scaling.
Test demand above1 is retained. These arrays are not yet a verified SAGEflex
profile package; a consumer must support the recorded physical input range.

To reproduce prepared arrays after extraction, install NumPy and SciPy, then:

    python preparation/prepare_dataset.py --raw-root raw --output prepared_again

Compare the output SHA256 hashes with prepared/protocol.json. The one solar
trace is not the complete old per-agent solar input: the original worker also
uses declared agent/time random multipliers. Its rules and source code are
retained; no N-agent expansion is packaged.

MANIFEST.json lists every included file and its SHA256. Raw hashes identify
the current physical files referenced by the old run's data symlink; no
immutable historical per-NPY hash was found. The old network data_manifest
is preserved unchanged and mentions dense z_pu.npy, which is explicitly
excluded here. The new package manifest is authoritative for ZIP contents.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    mapping = json.loads(args.inputs.read_text())
    included = [*mapping['raw_input_files'],*mapping['reference_files']]
    for source in sorted(args.prepared.iterdir()):
        if source.is_file():
            included.append({'source_path':str(source),'archive_path':'prepared/'+source.name,
                             'bytes':source.stat().st_size,'sha256':file_sha256(source)})
    preparation = Path(__file__).with_name('prepare_dataset.py')
    included.append({'source_path':str(preparation),'archive_path':'preparation/prepare_dataset.py',
                     'bytes':preparation.stat().st_size,'sha256':file_sha256(preparation)})
    manifest = {**mapping,'created_utc':datetime.now(timezone.utc).isoformat(),
        'new_preparation':json.loads((args.prepared/'protocol.json').read_text()),
        'included_files':included}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        archive.writestr('README.md',README)
        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
        for entry in included:
            source = Path(entry['source_path']);digest = hashlib.sha256()
            with source.open('rb') as reader,archive.open(entry['archive_path'],'w',force_zip64=True) as writer:
                for block in iter(lambda:reader.read(1024**2),b''):
                    digest.update(block);writer.write(block)
            assert digest.hexdigest() == entry['sha256'],entry['archive_path']
    with zipfile.ZipFile(args.output) as archive:
        assert len(archive.namelist()) == len(included)+2
        for entry in included:
            digest = hashlib.sha256()
            with archive.open(entry['archive_path']) as stream:
                for block in iter(lambda:stream.read(1024**2),b''):
                    digest.update(block)
            assert digest.hexdigest() == entry['sha256'],entry['archive_path']
    sha256 = file_sha256(args.output)
    args.output.with_suffix('.zip.sha256').write_text(sha256+'  '+args.output.name+'\n')
    print(json.dumps({'archive':str(args.output),'bytes':args.output.stat().st_size,
                      'sha256':sha256,'verified_files':len(included)}))


if __name__ == '__main__':
    main()
