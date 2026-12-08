"""Presentation-only figure layout; source numeric reductions are unchanged."""
from pathlib import Path
import numpy as np,matplotlib,inspect,importlib.util,json
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import helper_funcs as h
import os
root=Path(__file__).resolve().parents[1];work=Path(os.environ['DSMC_OUTPUT_PATH']);out=work/'publication_figures';out.mkdir(exist_ok=True)
# Same data, fit rule, detection masks and uncertainty bars; horizontal layout improves legibility.
source=inspect.getsource(h.plot_attenuation_panels)
source=source.replace('plt.subplots(len(altitudes_km), 1, figsize=(5.0, 10.0), sharex=True)','plt.subplots(1, len(altitudes_km), figsize=(14.0, 4.5), sharex=True)')
source=source.replace('axes[len(axes) // 2].set_ylabel','axes[0].set_ylabel')
source=source.replace('fontsize=15','fontsize=18').replace('labelsize=15','labelsize=17').replace('fontsize=17','fontsize=20').replace('fontsize=9','fontsize=13')
source=source.replace('bbox_to_anchor=(0.5, 1.0), ncol=2','bbox_to_anchor=(0.5, 1.07), ncol=5')
source=source.replace('fig.subplots_adjust(top=0.90, hspace=0.10)','fig.subplots_adjust(left=.075,right=.99,bottom=.24,top=.82,wspace=.26)\n    for axis in axes: axis.set_xlabel("Signed edge distance, s (km)",fontsize=19)')
scope=dict(h.__dict__);exec(source,scope)
reds={}
for rid,n in [('S4',512),('S5',640),('S6',1024)]:
 with np.load(work/'analysis'/f'lockin_attenuation_{rid}_azimean_preforcing.npz') as f:reds[n]={k:f[k] for k in f.files}
fig=scope['plot_attenuation_panels'](reds)
fig.savefig(out/'Figure4c_layout.pdf',bbox_inches='tight');plt.close(fig)
# Recompute only the display waveforms with the same imposed policy; no tables/caches are overwritten.
path=root/'figures/Figure_5_left_center_panel.py'
spec=importlib.util.spec_from_file_location('waveform_layout',path);module=importlib.util.module_from_spec(spec)
import sys;sys.modules[spec.name]=module;spec.loader.exec_module(module)
prepared=[module.prepare_simulation(module.load_processor(str(h.run_path(rid))),col) for rid,col in [('P26',0),('S6',554)]]
fig,axes=plt.subplots(1,2,figsize=(14,7))
for j,(axis,simulation) in enumerate(zip(axes,prepared)):
 module.plot_panel(axis,simulation,label_offset=.04 if j else 0)
 axis.set_xlabel('Time since forcing onset\n(periods)',fontsize=25)
 axis.set_ylabel('Normalized perturbation + offset',fontsize=25)
 axis.tick_params(axis='x',labelsize=22)
 for text in axis.texts:text.set_fontsize(25)
fig.tight_layout();fig.savefig(out/'Figure5ab_layout.pdf',bbox_inches='tight');plt.close(fig)
(out/'figure_layout_record.json').write_text(json.dumps({'numerical_reductions_changed':False,'attenuation':'Identical cached complex fields, fits, masks and bars; three altitude panels placed horizontally.','waveforms':'Same imposed-period preparation routine and same P26/S6 center columns; larger display labels.','source_period_policy':'imposed'},indent=2))
print('Presentation panels prepared')
