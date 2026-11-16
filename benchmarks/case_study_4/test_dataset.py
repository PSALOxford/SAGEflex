"""Protect the user-selected training-only scaling and untouched test extremes."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_preparation_fits_training_days_and_preserves_test_peaks(tmp_path):
    raw = tmp_path/'raw';(raw/'res_load_data').mkdir(parents=True)
    demand = np.ones((396,2,48),dtype=np.float64)
    demand[:365,0] = .125;demand[:365,1] = .03125
    np.save(raw/'res_load_data/processed_reshaped_res_load_data.npy',demand)
    solar = np.ones((396,24),dtype=np.float32);solar[:365] = .5
    np.save(raw/'processed_reshaped_pv_data.npy',solar)
    np.save(raw/'processed_reshaped_temp_data.npy',np.full((396,24),20.,dtype=np.float32))
    np.save(raw/'processed_reshaped_agile_data.npy',np.full((2,396,48),.2,dtype=np.float64))
    output = tmp_path/'prepared'
    subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_dataset.py')),
        '--raw-root',str(raw),'--output',str(output)],check=True,capture_output=True,text=True)
    prepared = np.load(output/'demand.npy')
    np.testing.assert_array_equal(np.load(output/'demand_train_maximum.npy').ravel(),[.125,.03125])
    np.testing.assert_array_equal(prepared[:365],1.)
    np.testing.assert_array_equal(prepared[365:,0],8.)
    np.testing.assert_array_equal(prepared[365:,1],32.)
    np.testing.assert_array_equal(np.load(output/'solar.npy')[365:],2.)
    protocol = json.loads((output/'protocol.json').read_text())
    assert protocol['split']['train_days'] == [0,365]
    assert protocol['split']['test_days'] == [365,396]
    assert protocol['split']['validation_days'] == []
