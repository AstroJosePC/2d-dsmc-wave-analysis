"""Independent archival wavelength-injection and lock-in attenuation analysis. NumPy only; no production-code equivalence assumed."""
from pathlib import Path
import numpy as np,json,csv,hashlib,math,time

import argparse
from common import REPO, verify_inputs
parser=argparse.ArgumentParser(description='Independent archival validation, not revised production reproduction')
parser.add_argument('--inputs',type=Path,default=REPO/'data/revision_inputs')
parser.add_argument('--output',type=Path,default=REPO/'results/independent')
args=parser.parse_args()
SRC=args.inputs.resolve();OUT=args.output.resolve()
verify_inputs(SRC)
if OUT.exists() and any(OUT.iterdir()):raise SystemExit('Choose a new or empty output directory; existing results are preserved.')
OUT.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261001)
meta=json.loads((SRC/'metadata_all_runs.json').read_text())
z=np.load(SRC/'S6_reduced/density_three_altitudes.npz');density=z['density'];alt=z['altitudes']
s6=meta[-1];dt=s6['dt_output_s'];period=2*np.pi/s6['Wave Injection Frequency'];onset=s6['forcing_start_s']
times=np.arange(1,len(density)+1)*dt
jleft,jright=512,599
pre=(times>=onset-2000)&(times<onset)
n0=np.mean(density[pre],axis=(0,2))
relative=density/n0[None,:,None]-1

def block_sample(field,n,block,rng):
    """Moving blocks sampled jointly across columns; preserve within-block covariance."""
    starts=rng.integers(0,len(field)-block+1,size=math.ceil(n/block))
    idx=(starts[:,None]+np.arange(block)).ravel()[:n]
    return field[idx]

def project(field,t):return 2*np.mean(field*np.exp(-2j*np.pi*t[:,None]/period),axis=0)
def corr(a,b):return float(np.corrcoef(a.ravel(),b.ravel())[0,1])
def golden(func,a,b,n=65):
    phi=(1+np.sqrt(5))/2;c=b-(b-a)/phi;d=a+(b-a)/phi;fc=func(c);fd=func(d)
    for _ in range(n):
        if fc<fd:b,d,fd=d,c,fc;c=b-(b-a)/phi;fc=func(c)
        else:a,c,fc=c,d,fd;d=a+(b-a)/phi;fd=func(d)
    return (a+b)/2
def fit_decay(s,y,floor,threshold=3,start=0,maxdist=400):
    eligible=(s<=maxdist)&(np.arange(len(s))>=start)
    indices=np.where(eligible)[0];good=[]
    for i in indices:
        if y[i]<=threshold*floor:break
        good.append(i)
    if len(good)<4:return None
    good=np.array(good);x=s[good];a=y[good]
    def score(L):
        e=np.exp(-x/L);v=np.dot(a,e)/np.dot(e,e)
        return np.sum((a-v*e)**2)
    L=golden(score,5,800);e=np.exp(-x/L);A=np.dot(a,e)/np.dot(e,e)
    residual=a-A*e
    return {'length_km':float(L),'edge_amplitude':float(A),'n_points':len(good),'indices':good,'residual':residual,'model':A*e,'r2':float(1-np.sum(residual**2)/np.sum((a-np.mean(a))**2))}
def serialfit(f):return {k:v for k,v in f.items() if k not in ['indices','residual','model']} if f else None

atten=[];noise_info=[]
cycle4=(times>=onset+3*period)&(times<onset+4*period)
cycle5=(times>=onset+4*period)&(times<onset+5*period)
for ri,height in enumerate(alt):
    dx=(s6['Radius']+height)*2*np.pi/1024
    k=np.arange(24);s=(k-0.5)*dx
    pair=(relative[:,ri,jleft-k]+relative[:,ri,jright+k])/2
    noise=pair[pre];noise=noise-np.mean(noise,axis=0)
    z4=project(pair[cycle4],times[cycle4]);z5=project(pair[cycle5],times[cycle5]);zw=(z4+z5)/2;amp=abs(zw)
    onepre=(times>=onset-period)&(times<onset)
    zp=project(pair[onepre],times[onepre]);floor=float(np.std(zp[:19]))
    empirical=[]
    nt=np.count_nonzero(cycle4)+np.count_nonzero(cycle5);tt=np.arange(nt)*dt
    noise_z=np.array([project(block_sample(noise,nt,20,rng),tt) for _ in range(800)])
    empirical_floor=float(np.sqrt(np.mean(abs(noise_z)**2)))
    base=fit_decay(s,amp,floor)
    choices=[]
    for floorlabel,ff in [('last_pre_cycle',floor),('joint_block_two_cycle',empirical_floor)]:
        for threshold in [2,3,4,5]:
            for start in [0,1,2]:
                fit=fit_decay(s,amp,ff,threshold,start)
                choices.append({'floor_method':floorlabel,'floor':ff,'threshold':threshold,'start_cells':start,'fit':serialfit(fit)})
    lengths=[];residual_lengths=[];cycles=[]
    if base:
        for nz in noise_z:
            fit=fit_decay(s,abs(zw+nz),floor)
            if fit:lengths.append(fit['length_km'])
        good=base['indices']
        for _ in range(800):
            vals=base['model']+rng.choice(base['residual'],len(good),replace=True)
            yy=amp.copy();yy[good]=vals;fit=fit_decay(s,yy,floor)
            if fit:residual_lengths.append(fit['length_km'])
        for zz in [z4,z5]:cycles.append(serialfit(fit_decay(s,abs(zz),floor)))
    magnitude=[]
    # Use one fixed near-edge column across joint block draws to avoid pseudo-replication.
    nz=noise_z[:,0];sig=float(np.sqrt(np.mean(abs(nz)**2)))
    for ratio in [0,1,2,3,5,10]:
        A=ratio*sig;mean=float(np.mean(abs(A+nz)))
        magnitude.append({'true_amplitude_over_complex_rms':ratio,'mean_recovered_over_complex_rms':mean/sig,'relative_bias_pct':100*(mean/A-1) if A else None})
    rec={'altitude_km':float(height),'cell_width_km':float(dx),'cycle4_samples':int(cycle4.sum()),'cycle5_samples':int(cycle5.sum()),'one_cycle_floor':floor,'two_cycle_joint_block_complex_rms':empirical_floor,'base_fit':serialfit(base),'sensitivity':choices,'cycle_fits':cycles,'joint_noise_bootstrap_valid':len(lengths),'joint_noise_bootstrap_percentiles_2_5_50_97_5':np.percentile(lengths,[2.5,50,97.5]).tolist() if lengths else None,'residual_bootstrap_sd':float(np.std(residual_lengths,ddof=1)) if residual_lengths else None,'magnitude_bias':magnitude}
    atten.append(rec)
    noise_info.append({'altitude_km':float(height),'pre_duration_s':float(pre.sum()*dt),'n_time':int(pre.sum()),'pair_relative_rms':float(np.sqrt(np.mean(noise**2))),'temporal_lag1':corr(noise[:-1],noise[1:]),'adjacent_pair_correlation':corr(noise[:,:-1],noise[:,1:]),'pre_first_half_rms':float(np.sqrt(np.mean(noise[:len(noise)//2]**2))),'pre_second_half_rms':float(np.sqrt(np.mean(noise[len(noise)//2:]**2)))})
    np.savez_compressed(OUT/f'attenuation_profile_{height:.1f}km.npz',distance_km=s,amplitude=amp,complex_amplitude=zw,noise_z=noise_z)
    print('Attenuation',json.dumps({k:rec[k] for k in ['altitude_km','base_fit','one_cycle_floor','two_cycle_joint_block_complex_rms','joint_noise_bootstrap_percentiles_2_5_50_97_5']}),flush=True)

# Reconstructed constrained phase-lag retrieval. Integer shifts reproduce the
# snapshot's discretized RMS objective; parabolic refinement interpolates the
# local minimum. This is an explicit diagnostic variant, not an unverified claim
# of identity to the authors' updated production pipeline.
dx=(s6['Radius']+alt[1])*2*np.pi/1024
k=np.arange(15);x=k*dx
pair=(relative[:,1,jleft-k]+relative[:,1,jright+k])/2
noise=pair[pre]-np.mean(pair[pre],axis=0)
wave_mask=cycle4|cycle5
measured_A=abs(project(pair[wave_mask],times[wave_mask]))
nt=int(np.ceil(2.8*period/dt));t=np.arange(nt)*dt

def retrieve(field,maxpoints=14):
    field=field[:,:maxpoints];positions=x[:maxpoints]
    normalized=(field-np.mean(field,axis=0))/np.std(field,axis=0)
    common=int(2*period/dt);ref=normalized[:common,0];ref=(ref-ref.mean())/ref.std();seed=np.zeros(len(positions));lag=np.zeros(len(positions))
    half=int(period/(2*dt));dphase=dt/period
    for j in range(1,len(positions)):
        cross=np.correlate(normalized[:common,j],ref,'full');center=common-1
        shift=int(np.argmax(cross[center-half:center+half+1]))-half
        seed[j]=max(abs(shift*dphase),seed[j-1])
        lows=max(0,int(np.ceil((seed[j]-.2)/dphase)));highs=min(nt-common-1,int(np.floor((seed[j]+.2)/dphase)))
        shifts=np.arange(lows,highs+1)
        # Shift an unmasked target and retain reference two-cycle window. This
        # avoids masking by a noisy preliminary lag; a deliberate stated variant.
        windows=np.lib.stride_tricks.sliding_window_view(normalized[:,j],common)[shifts]
        windows=(windows-windows.mean(axis=1,keepdims=True))/windows.std(axis=1,keepdims=True)
        rms=np.mean((windows-ref)**2,axis=1);m=int(np.argmin(rms));best=float(shifts[m])
        if 0<m<len(shifts)-1:
            den=rms[m-1]-2*rms[m]+rms[m+1]
            if den>0:best+=float(np.clip(.5*(rms[m-1]-rms[m+1])/den,-.5,.5))
        lag[j]=best*dphase
    # Deming regression with fixed position and temporal sampling errors.
    xx=positions-positions.mean();yy=lag-lag.mean();Sxx=np.mean(xx**2);Syy=np.mean(yy**2);Sxy=np.mean(xx*yy)
    delta=(dt/period)**2/(dx/2)**2
    beta=(Syy-delta*Sxx+np.sqrt((Syy-delta*Sxx)**2+4*delta*Sxy*Sxy))/(2*Sxy)
    return float(1/beta)

injections=[];N=500
for true in [350.,450.,650.]:
    signal=measured_A[None,:]*np.cos(2*np.pi*(t[:,None]/period-x[None,:]/true))
    clean=retrieve(signal)
    if true>=450:assert abs(clean/true-1)<0.001,('Noiseless recovery failed',true,clean)
    for label,block in [('independent_gaussian',0),('measured_joint_blocks_10',10),('measured_joint_blocks_20',20),('measured_joint_blocks_40',40)]:
        estimates=[]
        for _ in range(N):
            eta=rng.normal(size=signal.shape)*np.std(noise,axis=0) if not block else block_sample(noise,nt,block,rng)
            estimates.append(retrieve(signal+eta))
        estimates=np.array(estimates);errors=estimates-true
        rec={'true_wavelength_km':true,'noise_model':label,'baseline_km':float(x[13]),'points':14,'extended_baseline_noiseless_retrieval_km':retrieve(signal,15),'noise_model':label,'block_samples':block,'block_seconds':block*dt,'realizations':N,'noiseless_retrieval_km':clean,'mean_recovered_km':float(np.mean(estimates)),'bias_km':float(np.mean(errors)),'bias_pct':float(100*np.mean(errors)/true),'sd_km':float(np.std(estimates,ddof=1)),'error_quantiles_2_5_16_50_84_97_5':np.percentile(errors,[2.5,16,50,84,97.5]).tolist(),'coverage_fixed_plus_minus_11_km':float(np.mean(abs(errors)<=11)),'coverage_fixed_plus_minus_14_km':float(np.mean(abs(errors)<=14)),'coverage_fixed_plus_minus_1_96_times_11_km':float(np.mean(abs(errors)<=1.96*11)),'coverage_fixed_plus_minus_1_96_times_14_km':float(np.mean(abs(errors)<=1.96*14))}
        injections.append(rec);print('Injection',json.dumps(rec),flush=True)
        np.save(OUT/f'injection_{int(true)}_{label}.npy',estimates)

grid=[]
for m in meta:
    sim=m['simulation'];surface=np.loadtxt(SRC/'metadata'/sim/'Surface_Cells.ascii')
    Nphi=len(surface);width_deg=surface[0,6]-surface[0,5];band_deg=surface[0,4]-surface[0,3]
    lower=m['Radius']+100;cell=lower*np.deg2rad(width_deg)
    injection=surface[0,13]*m['Time Step']/m['Particle Weight']
    grid.append({'simulation':sim,'azimuthal_cells':Nphi,'lower_cell_width_km':cell,'band_width_deg':band_deg,'band_arc_at_lower_km':lower*np.deg2rad(band_deg),'forced_cells':m['forced_cells'],'source_width_lower_km':cell*m['forced_cells'],'implied_particles_injected_per_step_per_cell':injection,'particle_weight':m['Particle Weight'],'forcing_start_s':m['forcing_start_s'],'output_time_dimension':m['density_shape'][-3],'metadata_expected_outputs':int(m['Number of Total Simulations Steps']/m['Averages Taken Every'])})
result={'scope':'Archival S6 measured-noise reanalysis and all-run metadata audit; not verified production reprocessing','seed':20261001,'period_s':period,'onset_s':onset,'output_cadence_s':dt,'noise_window_s':[float(times[pre][0]),float(times[pre][-1])],'cycle4_window_s':[onset+3*period,onset+4*period],'cycle5_window_s':[onset+4*period,onset+5*period],'noise_statistics':noise_info,'attenuation':atten,'wavelength_injection':injections,'resolution_metadata':grid,'production_equivalence_verified':False,'energy_flux_supported':False}
(OUT/'analysis_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
with (OUT/'resolution_metadata.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(grid[0]));w.writeheader();w.writerows(grid)
print('Results saved',flush=True)
