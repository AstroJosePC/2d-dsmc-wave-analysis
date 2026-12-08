import os
from pathlib import Path
import csv,json,numpy as np
import helper_funcs as h
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'growth_audit'
rows=[]
for name in ['S4','S5','S6']:
    run=h.load_run(name);p=run.params;red=h.cached_lockin_reduction(name);end=h.forcing_start_index(p);idx=np.arange(end-17,end);time=np.asarray(p.time)[idx]
    bg=h.background_profiles(run,'azimean_preforcing')['density'];quiet=np.empty_like(red['Z_quiet'])
    for j,offset in enumerate(red['k']):
        left=(run.density_data[idx,:,int(red['j_left'])-offset]-bg)/bg
        right=(run.density_data[idx,:,int(red['j_right'])+offset]-bg)/bg
        quiet[:,j]=h.lockin_projection(.5*(left+right),time,float(red['omega']))
    short=dict(red);short['sigma_c']=np.sqrt(np.mean(abs(quiet)**2,axis=1))
    short['sigma_c_exterior']=np.sqrt(np.mean(abs(quiet[:,red['k']>=1])**2,axis=1));short['sigma_c_interior']=np.sqrt(np.mean(abs(quiet[:,red['k']<1])**2,axis=1))
    amp=np.abs(red['Z_sym']);k=red['k'];i0=int(np.where(k==0)[0][0])
    for target in [150,230,320]:
        z=int(np.argmin(abs(red['radial_cells']-target)));s=red['s_km'][z]
        for policy,d in [('native_available_period',red),('last17_outputs',short)]:
            sigma=float(d['sigma_c'][z]);_,i1=h.fit_range(amp[z],s,sigma,i0,3.,400.)
            f=h.fit_exp_at(amp[z],s,sigma,i0,i1)
            rows.append({'run':name,'altitude_km':float(red['radial_cells'][z]),'quiet_policy':policy,'quiet_time_start_s':float(time[0]) if policy=='last17_outputs' else float(red['quiet_start_s']),'quiet_time_end_s':float(time[-1]) if policy=='last17_outputs' else float(red['quiet_end_s']),'sigma_c':sigma,'L_fit_km':float(f['L']) if f['n']>=4 else None,'n_fit_points':f['n']})
with (out/'quiet_window_sensitivity.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
(out/'quiet_window_caveat.txt').write_text('S2/S3 have only17pre-forcing ensemble-mean outputs, spanning104.56s; S4–S6 primary lock-in noise floors use aboutone full period. Therefore noise-floor sampling is not matched across the resolution series. The last17-output sensitivity here changes only the fine-grid noise-floor/detection threshold, holding the coherent signal fixed. A partial-period estimate is not an improved or calibrated primary floor. Do not interpret S2/S3 nondetections as pure grid-resolution thresholds.\n')
print(json.dumps(rows[-6:],indent=2))
