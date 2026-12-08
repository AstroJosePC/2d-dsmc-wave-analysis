import os
from pathlib import Path
import json,numpy as np
import helper_funcs as h
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'growth_audit';out.mkdir(exist_ok=True)
record={'note':'The primary Figure3/Table2 reference is raw P26 reduced by the matched17-output/nearest-cell/final-two-cycle rule. The untraced hard-coded curve below is retired and retained solely for historical sensitivity comparison.'}
data=h.cached_growth('P26');col=int(data['azimuthal_indices'][0]);z,g=h.growth_curve(data,col,n_last_peaks=2)
record['P26_archived_density_last2_cycles']=h.exponential_growth_slope(z,g)
record['P26_retired_untraced_constants']=h.exponential_growth_slope(h.SPHERICAL_1D_ALTITUDES,h.SPHERICAL_1D_GROW)
run=h.load_run('P26');matched=h.compute_density_growth(run,background='azimean_preforcing',altitude_cells='nearest')
z2,g2=h.growth_curve(matched,int(matched['azimuthal_indices'][0]),n_last_peaks=2)
record['P26_archived_density_matched_17snapshot_recipe']=h.exponential_growth_slope(z2,g2)
record['P26_archive_native_base_top_km']=[float(z2.min()),float(z2.max())]
record['comparisons_by_reference']={}
s6=h.centre_and_edge_growth(h.cached_growth('S6',**h.GROWTH_RECIPE),n_last_peaks=2)
for refname in ['P26_retired_untraced_constants','P26_archived_density_last2_cycles','P26_archived_density_matched_17snapshot_recipe']:
    reference=record[refname];record['comparisons_by_reference'][refname]={}
    for group in ['center','edge']:
        v=h.exponential_growth_slope(s6['altitudes'],s6[group]);record['comparisons_by_reference'][refname][group]={'c_vs_reference_pct':100*(v['c_at_target']/reference['c_at_target']-1),'G_vs_reference_pct':100*(v['g_at_target']/reference['g_at_target']-1)}
record['thermal_common_physical_interval_150_320_km']={}
for name in ['P26','S6']:
    d=h.cached_temperature_last_cycle(name);z=np.asarray(d['altitudes']);mask=(z>=150)&(z<=320)
    pairs=h.centre_and_edge_columns(d['azimuthal_indices']) if name=='S6' else {'radial':[int(d['azimuthal_indices'][0])]}
    record['thermal_common_physical_interval_150_320_km'][name]={}
    for group,cols in pairs.items():
        t=np.ma.mean(np.ma.vstack([d['temp_last_cycle'][c] for c in cols]),axis=0)
        record['thermal_common_physical_interval_150_320_km'][name][group]=h.heating_slope(z[mask],t[mask])
(out/'reference_window_sensitivity.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
