import os
"""Fresh phase-only rerun of paired synthetic seeds; no Bayesian chain is rerun."""
from pathlib import Path
import json,numpy as np
import synthetic_method_comparison as m
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True)
out=root/'calibration';out.mkdir(exist_ok=True)
cells=[(s,i) for s in m.SCENARIO_ORDER for i in range(len(m.SCENARIOS[s]['lambdas']))]
seeds=dict(zip(cells,np.random.SeedSequence(m.MASTER_SEED).spawn(len(cells))))
rows=[]
for scen,i in cells:
    truth=float(m.SCENARIOS[scen]['lambdas'][i]); cfg=m.SCENARIOS[scen]
    rec=[];err=[]
    for child in seeds[scen,i].spawn(m.N_REALIZATIONS):
        stacks,x,t,_=m.make_realization(cfg,truth,np.random.default_rng(child))
        a,b=m.phase_lag_wavelength(stacks,x,t);rec.append(a);err.append(b)
    rec=np.asarray(rec);err=np.asarray(err)
    filename=f'results_scenario_{scen}_{truth:.0f}.npz'
    saved=Path(os.environ['DSMC_EVIDENCE_PATH'])/'uncertainty/saved_outputs/synthetic_method_comparison_figures'/filename
    with np.load(saved) as d:
        delta=float(np.max(np.abs(rec-d['pl_lam'])));edelta=float(np.max(np.abs(err-d['pl_err'])))
    finite=np.isfinite(rec)&np.isfinite(err);rec=rec[finite];err=err[finite]
    row={'scenario':scen,'truth_km':truth if np.isfinite(truth) else None,'n':len(rec),'mean_km':float(rec.mean()),'std_km':float(rec.std()),'mean_odr_se_km':float(err.mean()),'scatter_over_mean_se':float(rec.std()/err.mean()),'max_abs_difference_saved_km':delta,'max_abs_se_difference_saved_km':edelta}
    if np.isfinite(truth):row.update({'bias_pct':float(100*(rec.mean()/truth-1)),'raw_coverage_pct':float(100*np.mean(abs(rec-truth)<=err)),'scaled_1p4_coverage_pct':float(100*np.mean(abs(rec-truth)<=1.4*err))})
    rows.append(row);np.savez_compressed(out/filename,pl_lam=rec,pl_err=err)
    print(json.dumps(row),flush=True)
(out/'phase_only_verification.json').write_text(json.dumps(rows,indent=2))
