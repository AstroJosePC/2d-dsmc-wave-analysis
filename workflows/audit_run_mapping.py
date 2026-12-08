import os
from pathlib import Path
import json,hashlib,numpy as np
from helper_funcs import DATA_DIR,RUN_FOLDERS
root=Path(os.environ["DSMC_AUDIT_OUTPUT"]).resolve();root.mkdir(parents=True,exist_ok=True)
out=root/'run_audit';out.mkdir(exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
rows=[]
for run,folder in RUN_FOLDERS.items():
    p=DATA_DIR/folder;info={}
    for line in (p/'Info/Simulation_Parameters.ascii').read_text().splitlines():
        if ':' in line:
            k,v=line.split(':',1);info.setdefault(k.strip(),v.strip())
    number=lambda k:float(info[k].split()[0])
    times=np.load(p/'time_stamps.npy');density=np.load(p/'density_data.npy',mmap_mode='r');temp=np.load(p/'temperature_data.npy',mmap_mode='r')
    grid=np.loadtxt(p/'Info/Grid.ascii');nphi=int(number('Number of Azimuth Cells'));nr=int(number('Number of Radial Cells'))
    vol=grid[:,13].reshape(nr,nphi);band=float(grid[0,7]-grid[0,6]);weight=number('Particle Weight')
    start=number('Start Step of Wave Injection')*number('Time Step');i=int(np.searchsorted(times,start));sl=slice(i-17,i)
    estimated=float(np.mean(np.sum(density[sl]*vol[None,:,:],axis=(1,2)))/weight)
    width_deg=float(len(np.atleast_1d(np.loadtxt(p/'forced_columns.txt')))*(360/nphi)) if nphi>1 else None
    row={'run':run,'input_folder':folder,'run_provenance_text':(p/'PROVENANCE.txt').read_text(),'density_shape':list(density.shape),'time_start_s':float(times[0]),'time_end_s':float(times[-1]),'cadence_s':float(np.median(np.diff(times))),'forcing_onset_s':start,'forcing_end_s':number('End Step of Wave Injection')*number('Time Step'),'period_imposed_s':float(2*np.pi/number('Wave Injection Frequency')),'forcing_amplitude':number('Wave Injection Amplitude'),'background_start_index':i-17,'background_end_index_inclusive':i-1,'background_time_start_s':float(times[i-17]),'background_time_end_s':float(times[i-1]),'latitudinal_band_deg':band,'particle_weight_molecules_per_particle':weight,'estimated_mean_particle_inventory_from_nV_over_weight':estimated,'forced_width_deg':width_deg,'files':[],'analysis_code':'production/analysis/helper_funcs.py; production/figures/*.py','manuscript_outputs':['Figure3/Table2 growth/thermal (S6/P26 plus digitized T23)','Figure4/Table3/SI TableS3 lock-in (S2–S6)','Figures5–6/Table4 phase','Figure7/SI FigureS2 growth-resolution']}
    for name in ['density_data.npy','temperature_data.npy','time_stamps.npy','forced_columns.txt','Info/Simulation_Parameters.ascii','Info/Grid.ascii','PROVENANCE.txt']:
        f=p/name;row['files'].append({'name':name,'bytes':f.stat().st_size,'sha256':sha(f)})
    if run=='S6':
        with np.load(p/'preforcing_fields.npz') as pre:direct=float(pre['number_particles'].sum(axis=(1,2)).mean())
        row['direct_archived_mean_particle_inventory']=direct
        row['reconstructed_vs_direct_relative_difference']=estimated/direct-1
        assert abs(estimated/direct-1)<1e-7
    rows.append(row);print(run,'band',band,'estimated_particles',estimated,flush=True)
(out/'run_to_output_mapping.json').write_text(json.dumps({'note':'Inventory is reconstructed from time-averaged density*cell-volume/particle-weight over17pre-forcing outputs, not a newly measured instantaneous particle-count diagnostic. S1–S3 are10-member mean fields.','runs':rows},indent=2),encoding='utf-8')
