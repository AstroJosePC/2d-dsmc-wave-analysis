import os
from pathlib import Path
import json,csv,numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from helper_funcs import cached_transport_profiles

root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True);out=root/'transport_audit';out.mkdir(exist_ok=True)
w=.67;a=w-.5
weighted_ratio=quad(lambda x:np.exp(-x*x)*x**7*(2/(np.sqrt(np.pi)*x))**(2*a),0,np.inf,epsabs=1e-12)[0]/3.0
solver=1/weighted_ratio
closed=6*(np.pi/4)**a/gamma(4-a)
bird=24/((5-2*w)*(7-2*w))
assert np.isclose(solver,closed,rtol=1e-12)
assert np.isclose(6/gamma(4),1)
tr=cached_transport_profiles('S6')
rows=[]
for target in [150,230,320]:
    i=int(np.argmin(abs(tr['altitude_km']-target)))
    c=float(tr['thermal_speed_ms'][i]);mfp=float(tr['mean_free_path_m'][i]);period=float(tr['wave_period_s'])
    nu_hs=5*np.pi/32*c*mfp
    rows.append({'altitude_km':float(tr['altitude_km'][i]),'period_s':period,'mfp_km':mfp/1000,'mean_thermal_speed_ms':c,'nu_solver_m2s':nu_hs*solver,'nu_bird_m2s':nu_hs*bird,'delta_solver_km':float(np.sqrt(nu_hs*solver*period/np.pi)/1000),'delta_bird_km':float(np.sqrt(nu_hs*bird*period/np.pi)/1000),'acoustic_diffusivity_length_km':float(np.sqrt((7/3)*nu_hs*solver*period/np.pi)/1000),'random_walk_scale_km':float(np.sqrt(mfp*c*period)/1000)})
record={'omega':w,'sigma_ref_m2':4.5e-20,'T_ref_K':273,'convention':'sigma_lambda(T) evaluated at the mean relative speed; lambda=1/(sqrt(2)*n*sigma_lambda)','collision_integral_dimensionless_ratio':weighted_ratio,'solver_factor_quadrature':solver,'solver_factor_gamma':closed,'bird_factor':bird,'solver_over_bird':solver/bird,'diffusion_length_change_pct':100*(np.sqrt(solver/bird)-1),'solver_to_HS_viscosity_270K':solver*(270/273)**a,'bird_to_HS_viscosity_270K':bird*(270/273)**a,'notes':['First Chapman-Enskog isotropic-scattering approximation under the supplied solver cross-section convention.','Uses product of separately averaged cbar and mean free path, preserving production averaging.','delta=sqrt(nu*P/pi) is a momentum-diffusion comparison scale. Acoustic effective diffusivity (7/3)*nu is separately labeled.','Neither coefficient is a direct transport-flux diagnostic or a kinetic attenuation prediction. Exact executable/source provenance remains unverified.'],'rows':rows}
(out/'transport_convention_verification.json').write_text(json.dumps(record,indent=2))
with (out/'diffusion_comparison.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print(json.dumps(record,indent=2))
