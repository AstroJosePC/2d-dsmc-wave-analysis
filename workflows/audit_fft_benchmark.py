import os
"""Audit the supplied vertical toy benchmark without adopting its printed conclusions."""
from pathlib import Path
import ast,json,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'fft_audit';out.mkdir(exist_ok=True)
source=(Path(__file__).resolve().parents[1]/'qa/uncertainty/scripts/test_2dfft_robustness.py').read_text(encoding='utf-8')
tree=ast.parse(source)
definitions=ast.Module(body=[x for x in tree.body if isinstance(x,(ast.Import,ast.ImportFrom,ast.FunctionDef))],type_ignores=[])
original={};exec(compile(definitions,'supplied_fft_definitions','exec'),original)
corrected=source.replace('omega_positive = omega_vals > 0','omega_positive = omega_vals < 0').replace('omega_vals_positive = omega_vals[omega_positive]','omega_vals_positive = -omega_vals[omega_positive]')
tree=ast.parse(corrected);definitions=ast.Module(body=[x for x in tree.body if isinstance(x,(ast.Import,ast.ImportFrom,ast.FunctionDef))],type_ignores=[])
fixed={};exec(compile(definitions,'sign_corrected_fft_definitions','exec'),fixed)
z=np.linspace(100,300,100);t=np.linspace(0,3600,500);truth=50.;P=600.;omega=2*np.pi/P
if not hasattr(np,'trapz'):np.trapz=np.trapezoid
methods=[('original_basic',original,'extract_wavenumber_2dfft_basic',False),('corrected_basic',fixed,'extract_wavenumber_2dfft_basic',False),('original_windowed',original,'extract_wavenumber_2dfft_improved',False),('corrected_windowed',fixed,'extract_wavenumber_2dfft_improved',False),('original_frequency_constrained',original,'extract_wavenumber_2dfft_improved',True),('corrected_frequency_constrained',fixed,'extract_wavenumber_2dfft_improved',True)]
results={name:[] for name,*_ in methods};projected=[]
for seed in range(100):
    field,_,_=original['generate_wave_field'](z,t,.1,truth,P,phase=np.pi/4,noise_level=.5,seed=seed)
    for name,namespace,function,constrain in methods:
        kw={'omega_known':omega,'omega_tolerance':.1} if constrain else {}
        k,*_=namespace[function](field,z,t,200.,**kw);results[name].append(2*np.pi/k)
    k,_=original['extract_wavenumber_projection'](field,z,t,omega);projected.append(2*np.pi/k)
results['projection_known_period']=projected
stats={}
for name,v in results.items():
    v=np.asarray(v);err=100*abs(v/truth-1)
    stats[name]={'mean_wavelength_km':float(v.mean()),'std_wavelength_km':float(v.std()),'mean_absolute_error_pct':float(err.mean()),'std_absolute_error_pct':float(err.std())}
clean,_,_=original['generate_wave_field'](z,t,.1,truth,P,phase=np.pi/4,noise_level=0,seed=0)
clean_k,*_=fixed['extract_wavenumber_2dfft_basic'](clean,z,t,200.)
record={'geometry':'VERTICAL toy:100–300km,100 spatial points;0–3600s,500 times;lambda=50km,P=600s;100 noise seeds,noise sd=.5 amplitude','finding':'For cos(k*z-omega*t), numpy fft2 has peaks at (+k,-omega) and (-k,+omega). The supplied benchmark searches (+k,+omega), excluding the intended traveling-wave peak.','action':'Retire the approximately70% Fourier-error claim and its superiority interpretation. The vertical geometry also does not establish performance for a311km horizontal aperture.','correction':'Search positive k and negative temporal FFT frequency; report physical positive omega=-omega_fft; otherwise preserve benchmark settings.','corrected_noiseless_wavelength_km':float(2*np.pi/clean_k),'statistics':stats}
(out/'fft_sign_geometry_audit.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
np.savez_compressed(out/'benchmark_recoveries.npz',**{k:np.asarray(v) for k,v in results.items()})
fig,ax=plt.subplots(figsize=(8,4.2))
names=list(stats);ax.barh(np.arange(len(names)),[stats[n]['mean_absolute_error_pct'] for n in names],color=['#aa3344' if n.startswith('original') else '#226688' for n in names]);ax.set_yticks(np.arange(len(names)),[n.replace('_',' ') for n in names]);ax.set_xlabel('Mean absolute wavelength error (%)');ax.set_title('Vertical toy benchmark: Fourier-sign audit (100 realizations)');fig.tight_layout()
fig.savefig(out/'fft_sign_audit.pdf',bbox_inches='tight');fig.savefig(out/'fft_sign_audit.png',dpi=220,bbox_inches='tight');plt.close(fig)
print(json.dumps(record,indent=2))
