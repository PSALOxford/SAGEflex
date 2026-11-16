"""Encode the prepared CS4 arrays for the existing bounded profile interface."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from benchmarks.case_study_4.prepare_dataset import file_sha256


def write_csv(path,columns):
    pd.DataFrame(columns).to_csv(path,index=False,float_format='%.9g')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-plan',type=Path,required=True,
        help='Custom-source data-plan.json created by public init-data for this schema/calendar.')
    args = parser.parse_args();args.output.mkdir(parents=True)
    demand = np.load(args.prepared/'demand.npy',mmap_mode='r')
    solar = np.load(args.prepared/'solar.npy',mmap_mode='r')
    temperature = np.load(args.prepared/'temperature.npy',mmap_mode='r')
    price = np.load(args.prepared/'price.npy',mmap_mode='r')
    demand_maximum = np.load(args.prepared/'demand_train_maximum.npy')
    solar_maximum = float(np.load(args.prepared/'solar_train_maximum.npy'))
    # Raw NPY units were already bounded by1 before this experiment. These
    # envelopes use only that fixed unit definition and training-day maxima.
    demand_scale = int(2**np.ceil(np.log2(1/float(demand_maximum.min()))))
    solar_scale = int(2**np.ceil(np.log2(1.3/solar_maximum)))
    ticks = np.arange(396*96,dtype=np.int32)
    demand_path = args.output/'demand.csv'
    with demand_path.open('w',newline='') as stream:
        for household in range(demand.shape[1]):
            encoded = np.asarray(demand[:,household,:]).reshape(-1)/np.float32(demand_scale)
            table = pd.DataFrame({'time_idx':ticks,'device_id':[f'home_{household:04d}']*len(ticks),
                                   'demand__unitless':encoded})
            table.to_csv(stream,index=False,header=household==0,float_format='%.9g')
    write_csv(args.output/'agent.csv',{'time_idx':ticks,'agent_id':['tariff']*len(ticks),
        'import_price__GBP_per_kWh':np.asarray(price[0]).reshape(-1),
        'export_price__GBP_per_kWh':np.asarray(price[1]).reshape(-1)})
    write_csv(args.output/'solar.csv',{'time_idx':ticks,'device_id':['solar']*len(ticks),
        'solar__unitless':np.asarray(solar).reshape(-1)/np.float32(solar_scale)})
    write_csv(args.output/'heat_pump.csv',{'time_idx':ticks,'device_id':['weather']*len(ticks),
        'outdoor_temp__degC':np.asarray(temperature).reshape(-1)})
    write_csv(args.output/'distribution_demand.csv',{'time_idx':ticks,
        'network_profile_id':['native']*len(ticks),'demand__unitless':np.ones(len(ticks),dtype=np.float32)})
    write_csv(args.output/'profile_clock.csv',{'time_idx':ticks,
        'network_profile_id':['clock']*len(ticks),'source_global_step__index':ticks})
    manifest = {'schema_version':'0.3.0','dataset_id':'cs4_ieee8500_100k_trainonly',
        'time_axis':{'column':'time_idx','step':1,'interval_seconds':900,
                     'independent_segment_seconds':86400},'groups':{
            'agent':{'file':'agent.csv','id_column':'agent_id','signals':{
                'import_price':'import_price__GBP_per_kWh','export_price':'export_price__GBP_per_kWh'}},
            'demand':{'file':'demand.csv','id_column':'device_id','signals':{'demand':'demand__unitless'}},
            'solar':{'file':'solar.csv','id_column':'device_id','signals':{'solar':'solar__unitless'}},
            'heat_pump':{'file':'heat_pump.csv','id_column':'device_id','signals':{'outdoor_temp':'outdoor_temp__degC'}},
            'distribution_demand':{'file':'distribution_demand.csv','id_column':'network_profile_id',
                'signals':{'demand':'demand__unitless'}},
            'profile_clock':{'file':'profile_clock.csv','id_column':'network_profile_id',
                'signals':{'source_global_step':'source_global_step__index'}},
        }}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copy2(args.data_plan,args.output/'data-plan.json')
    protocol = {'schema_version':1,'prepared_protocol_sha256':file_sha256(args.prepared/'protocol.json'),
        'demand_encoding_scale':demand_scale,'solar_encoding_scale':solar_scale,
        'physical_demand':'source=(train-normalized demand)/K; declared peak=K*P; product remains normalized demand*P.',
        'physical_solar':'source=(train-normalized solar)/Ks; declared peak=Ks*P*solar_scaler; CS4 build_state multiplies fixed U[.7,1.3].',
        'bounds_source':'Existing raw source unit upper bound1 and first365day maxima only; no test-fit envelope or clipping.',
        'train_days':[0,365],'validation_days':[],'test_days':[365,396],
        'solar_noise':'fold_in(PRNGKey(345),source_global_step), full agent-vector uniform[.7,1.3]; independent of learner seed, environment row and GPU ordinal.',
        'calendar':'Original independent source-day pairing; see archive calendar map. Endpoint interpolation is retained.',
        'observation_statistics':'Use current provider training-only static profile statistics; they do not include every dynamic solar noise realization.',
        'files':{path.name:file_sha256(path) for path in sorted(args.output.glob('*.csv'))}}
    (args.output/'encoding.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'demand_encoding_scale':demand_scale,
                      'solar_encoding_scale':solar_scale,'files':len(protocol['files'])}))


if __name__ == '__main__':
    main()
