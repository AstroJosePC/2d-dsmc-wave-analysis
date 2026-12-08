import os
from pathlib import Path
import json,numpy as np
import helper_funcs as h
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'growth_audit';out.mkdir(exist_ok=True)
run=h.load_run('S6');p=run.params;end=h.forcing_start_index(p)
cols=h.centre_and_edge_columns(run.compute_osc_cols());keep=sorted(set(cols['center']+cols['edge']))
run.compute_osc_cols=lambda:np.array(keep)
_zref,_gref=h.radial_growth_reference();ref=h.exponential_growth_slope(_zref,_gref)
rows=[]
for snapshots in [7,17,34]:
    h.PREFORCING_SNAPSHOTS=snapshots
    data=h.compute_density_growth(run,background='azimean_preforcing',altitude_cells='nearest')
    summary=h.centre_and_edge_growth(data,n_last_peaks=2)
    for group in ['center','edge']:
        r=h.exponential_growth_slope(summary['altitudes'],summary[group]);rows.append({'background':'azimuthal_mean','snapshots':snapshots,'time_start_s':float(p.time[end-snapshots]),'time_end_s':float(p.time[end-1]),'group':group,'c':r['c_at_target'],'G230':r['g_at_target'],'c_vs_P26_pct':100*(r['c_at_target']/ref['c_at_target']-1)})
h.PREFORCING_SNAPSHOTS=17
data=h.compute_density_growth(run,background='mad_column0',altitude_cells='nearest');summary=h.centre_and_edge_growth(data,n_last_peaks=2)
for group in ['center','edge']:
    r=h.exponential_growth_slope(summary['altitudes'],summary[group]);rows.append({'background':'minimum_MAD_column0','snapshots':None,'group':group,'c':r['c_at_target'],'G230':r['g_at_target'],'c_vs_P26_pct':100*(r['c_at_target']/ref['c_at_target']-1)})
record={'primary':'last17pre-forcing outputs, azimuthal mean; same production definition across grid series','rationale':'Fixed rule aligned to onset, using all azimuthal cells. The shared coarse-grid archives retain only about17pre-forcing outputs; a34-output window is only a fine-grid sensitivity, not a matched series baseline.','limitation':'17outputs span about105s, substantially less than one forcing period. This choice should be disclosed and supported by sensitivity, not selected to tighten an asymptotic fit.','sensitivity':rows}
(out/'normalization_sensitivity.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
