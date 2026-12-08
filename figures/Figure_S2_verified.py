"""SI S2 from the same verified production growth profiles as Figure7 (last cycle).

Replaces the historical precomputed parquet visualization so its included columns,
background and normalization match the revised production inputs. No numerical
convergence claim is inferred from this figure.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import helper_funcs as h
df=h.last_cycle_profiles();ref=h.cached_growth('P26');r=next(x for x in ref['growth_results'].values() if x is not None)
zref=r['radial_distances'][r['cell_min_idx']:r['cell_max_idx']+1];gref=np.asarray(r['growth_peaks'][:,-1])
edge=h.centre_and_edge_growth(h.cached_growth('S6',**h.GROWTH_RECIPE),n_last_peaks=1)
norm=Normalize(0,1000);cmap=plt.get_cmap('viridis');fig,axes=plt.subplots(2,3,figsize=(11,8),sharex=True,sharey=True,layout='constrained')
for ax,name in zip(axes.flat,h.RUNS_2D):
    sub=df[df['Simulation']==name];cols=sorted(sub['Azi Num'].unique());center=.5*(cols[0]+cols[-1]);spacing=2*np.pi*3489.5/h.N_PHI[name]
    for col in cols:
        d=sub[sub['Azi Num']==col];ax.plot(d[h.GROWTH],d[h.ALTITUDE],color=cmap(norm(abs(col-center)*spacing)),lw=.8,alpha=.8)
    ax.plot(h.TIAN_GROW,h.TIAN_ALTITUDES,color='#666666',ls=':',lw=1.5,label='1D Cartesian (T23)')
    ax.plot(gref,zref,'k--',lw=1.5,label='P26: historical fifth cycle')
    ax.plot(edge['edge'],edge['altitudes'],color='#bb5566',ls='-.',lw=1.5,label='S6 edge mean')
    ax.set_title(f'{name}: {h.N_PHI[name]} azimuth cells; {len(cols)} forced',fontsize=10)
    ax.grid(alpha=.2);ax.set_ylim(145,330);ax.set_xlim(.9,6.3)
for ax in axes[:,0]:ax.set_ylabel('Altitude (km)')
fig.supxlabel('Normalized relative-density peak amplitude, G',fontsize=12)
axes[0,0].legend(fontsize=8,loc='lower right');cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes,shrink=.8,pad=.02);cb.set_label('Distance from source center (km)')
p=h.output_dir('figures')/'figureS2_growth_profiles_verified'
fig.savefig(p.with_suffix('.pdf'));fig.savefig(p.with_suffix('.png'),dpi=300);plt.close(fig)
print('Verified S2 forced-column counts:',df.groupby('Simulation')['Azi Num'].nunique().to_dict())
