import os
from pathlib import Path
import json,csv,numpy as np
import helper_funcs as h
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'growth_audit';out.mkdir(exist_ok=True)
_zref,_gref=h.radial_growth_reference();ref=h.exponential_growth_slope(_zref,_gref)
g=h.centre_and_edge_growth(h.cached_growth('S6',**h.GROWTH_RECIPE),n_last_peaks=2)
growth={k:h.exponential_growth_slope(g['altitudes'],g[k]) for k in ['center','edge']}
record={'growth_definition':'G(z) is relative-density peak amplitude normalized at the base cell; reported c=ln G(230km), spline evaluated at230km. A percentage change in c is not the percentage change in G.','growth_native_altitude_range_km':[float(g['altitudes'].min()),float(g['altitudes'].max())],'P26_reference':ref,'S6':growth,'comparison':{k:{'c_vs_P26_pct':100*(v['c_at_target']/ref['c_at_target']-1),'G_vs_P26_pct':100*(v['g_at_target']/ref['g_at_target']-1)} for k,v in growth.items()},'thermal_fits':{}}
for name in ['P26','S6']:
    temp=h.cached_temperature_last_cycle(name)
    if name=='S6':fits=h.group_heating_slopes(temp)
    else:
        col=int(temp['azimuthal_indices'][0]);fits={'radial':h.heating_slope(temp['altitudes'],temp['temp_last_cycle'][col])}
    record['thermal_fits'][name]=fits
record['notes']=['The center/edge c comparisons reproduce Table2; G comparisons are separately calculated and must not be conflated in abstract wording.','Thermal OLS t intervals describe the selected spatial profile fit; spatial covariance and ensemble/model uncertainty are not calibrated by those intervals.','Legacy density and thermal diagnostics use different native altitude-cell selection rules. Report their exact ranges, rather than claiming identical sampling.','Growth comparison to P26 also changes collision model (HS versus VHS).']
(out/'growth_definition_verification.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
rows=[]
for name in ['S4','S5','S6']:
    red=h.cached_lockin_reduction(name);k=np.asarray(red['k']);amp=np.abs(red['Z_sym'])
    for target in [150.,230.,320.]:
        zi=int(np.argmin(abs(red['radial_cells']-target)));sc=float(red['sigma_c'][zi]);s=red['s_km'][zi]
        for cut in [2.,3.,4.]:
            for start in [0,1]:
                for maximum in [200.,300.,400.]:
                    i0=int(np.where(k==start)[0][0]);_,iend=h.fit_range(amp[zi],s,sc,i0,cut,maximum)
                    fit=h.fit_exp_at(amp[zi],s,sc,i0,iend)
                    # Power-floor subtraction is a sensitivity diagnostic, not an unbiased amplitude estimator.
                    corrected=np.sqrt(np.maximum(amp[zi]**2-sc**2,0))
                    deb=h.fit_exp_at(corrected,s,sc,i0,iend)
                    rows.append({'run':name,'altitude_km':float(red['radial_cells'][zi]),'snr_cut':cut,'start_k':start,'max_distance_km':maximum,'n_points':fit['n'],'L_fit_km':float(fit['L']) if fit['n']>=4 else None,'L_power_floor_sensitivity_km':float(deb['L']) if deb['n']>=4 else None})
with (out/'attenuation_robustness.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print(json.dumps(record,indent=2))
