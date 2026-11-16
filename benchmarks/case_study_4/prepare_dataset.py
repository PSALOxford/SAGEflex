"""Prepare the100k IEEE8500 source data with365-day training-only scaling."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d


RAW_FILES = {
    'demand':'res_load_data/processed_reshaped_res_load_data.npy',
    'solar':'processed_reshaped_pv_data.npy',
    'temperature':'processed_reshaped_temp_data.npy',
    'price':'processed_reshaped_agile_data.npy',
}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(raw_root, output):
    """Keep source day-index pairing and endpoint-aligned interpolation."""
    output.mkdir(parents=True)
    raw_hashes = {};prepared = {}
    for name,relative in RAW_FILES.items():
        source = raw_root/relative
        raw = np.load(source,mmap_mode='r')
        selected = raw[:, :396] if name == 'price' else raw[:396]
        interpolated = interp1d(np.arange(raw.shape[-1]),selected,axis=-1)(
            np.linspace(0,raw.shape[-1]-1,96)).astype(np.float32)
        raw_hashes[relative] = file_sha256(source)
        if name == 'demand':
            denominator = np.maximum(interpolated[:365].max(axis=(0,2),keepdims=True),1e-8)
            np.save(output/'demand_train_maximum.npy',denominator)
            interpolated = interpolated/denominator
        elif name == 'solar':
            denominator = max(float(interpolated[:365].max()),1e-8)
            np.save(output/'solar_train_maximum.npy',np.float32(denominator))
            interpolated = interpolated/denominator
        target = output/f'{name}.npy';np.save(target,interpolated)
        prepared[name] = {'file':target.name,'shape':list(interpolated.shape),
            'dtype':str(interpolated.dtype),'sha256':file_sha256(target),
            'units':{'demand':'multiple of household training maximum',
                     'solar':'multiple of solar training maximum',
                     'temperature':'degC','price':'GBP/kWh'}[name]}
        if name == 'demand':
            test_maxima = interpolated[365:].max(axis=(0,2))
            prepared[name].update(test_households_above_one=int(np.count_nonzero(test_maxima>1)),
                                  test_maximum=float(test_maxima.max()))
        del interpolated,selected,raw
    protocol = {'schema_version':1,'raw_sha256':raw_hashes,'prepared':prepared,
        'split':{'train_days':[0,365],'validation_days':[],'test_days':[365,396],
                 'steps_per_day':96,'intervals':'half-open'},
        'interpolation':'Per-day scipy interp1d with linspace(0,old_steps-1,96), float32; endpoint aligned, not an alternative clock resampling.',
        'normalization':'Fit only first365 interpolated days. Demand per household and solar global, denominator floor1e-8; price/temperature remain physical.',
        'historical_difference':'Original100k loader fit demand/solar maxima on all396days. This archive also retains the original raw arrays and code.',
        'calendar':'Original day-index pairing across different source years; not a common real-world calendar.',
        'solar_noise':'One base solar trace only. Original per-agent/time stochastic multipliers are specified in the archive manifest and are not expanded here.',
        'consumer_scope':'Prepared arrays are not yet a verified SAGEflex profile package. Test demand above1 is preserved; do not clip it or silently feed it to a[0,1] schema.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    protocol = prepare(args.raw_root,args.output)
    print(json.dumps(protocol['prepared']))


if __name__ == '__main__':
    main()
