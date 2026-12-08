"""Rebuild the radial reference from raw P26. Run with analysis on PYTHONPATH.

Set DSMC_DATA_PATH and DSMC_OUTPUT_PATH as in README.md. This audit does not
require the author's workstation paths or cached production reductions.
"""
from pathlib import Path
import json
import numpy as np
import helper_funcs as h

run=h.load_run('P26')
primary=h.compute_density_growth(run,**h.GROWTH_RECIPE)
z,g=h.growth_curve(primary,0,n_last_peaks=2)
assert not np.ma.getmaskarray(g).any()
assert np.isfinite(g).all()
fit=h.exponential_growth_slope(z,g)
assert abs(fit['c_at_target']-.8452497759315102)<1e-12
legacy=h.compute_density_growth(run)
r=next(v for v in legacy['growth_results'].values() if v is not None)
expected=np.loadtxt(Path(__file__).with_name('historical_growth_values.csv'),delimiter=',',skiprows=1)
assert np.array_equal(np.asarray(r['growth_peaks']),expected)
assert abs(np.max(r['growth_peaks'][:,-1])-5.678792137510099)<1e-12
record={'primary':fit,'all_100_historical_values_exact':True,'new_simulation':False}
p=h.output_dir('tables')/'radial_reference_verification.json'
p.write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record,indent=2))
