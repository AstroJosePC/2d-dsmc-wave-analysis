"""Export independent SI numeric products and an injection-validation figure."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import REPO,new_output

def table(out,name,headers,rows):
 with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(headers);w.writerows(rows)
 text='| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
 (out/(name+'.md')).write_text(text,encoding='utf8')

def export(results,out):
 d=json.loads((results/'analysis_results.json').read_text());new_output(out,directory=True)
 rows=[]
 for r in d['wavelength_injection']:
  if r['true_wavelength_km'] in [450,650]:rows.append([int(r['true_wavelength_km']),r['noise_model'],f"{r['bias_km']:.2f}",f"{r['sd_km']:.2f}",f"{100*r['coverage_fixed_plus_minus_11_km']:.1f}%",f"{100*r['coverage_fixed_plus_minus_14_km']:.1f}%"])
 table(out,'Table_S2_independent',['True wavelength km','Noise','Bias km','SD km','Fixed ±11 coverage','Fixed ±14 coverage'],rows)
 rows=[]
 for r in d['attenuation']:
  lo,med,hi=r['joint_noise_bootstrap_percentiles_2_5_50_97_5'];rows.append([f"{r['altitude_km']:.1f}",f"{r['base_fit']['length_km']:.2f}",f'{lo:.2f}–{hi:.2f}',f"{r['residual_bootstrap_sd']:.2f}"])
 table(out,'Table_S4_independent',['Altitude km','Independent L km','Conditional perturbation range km','Residual SD km'],rows)
 fig,ax=plt.subplots(figsize=(6.5,4.2),layout='constrained')
 noise=['independent_gaussian','measured_joint_blocks_10','measured_joint_blocks_20','measured_joint_blocks_40'];labels=['Independent Gaussian','Joint blocks: 10','Joint blocks: 20','Joint blocks: 40']
 for model,label,shift in zip(noise,labels,[-9,-3,3,9]):
  records=[r for r in d['wavelength_injection'] if r['noise_model']==model]
  ax.errorbar([r['true_wavelength_km']+shift for r in records],[r['mean_recovered_km'] for r in records],yerr=[r['sd_km'] for r in records],marker='o',ls='none',capsize=3,label=label)
 ax.plot([330,680],[330,680],'k--',lw=1);ax.set(xlabel='Injected wavelength (km)',ylabel='Recovered wavelength (km)');ax.legend(fontsize=8);ax.grid(alpha=.15)
 fig.savefig(out/'Figure_S3_independent_candidate.pdf');fig.savefig(out/'Figure_S3_independent_candidate.png',dpi=200);plt.close(fig)
 (out/'SCOPE.txt').write_text('Independent archival products. Figure bars are sample standard deviations, not confidence intervals; horizontal offsets are display-only. Table S2 uses fixed-band coverage. Table S4 ranges are conditional perturbation sensitivity, not calibrated 95% intervals. No revised production figure/table is certified.\n',encoding='utf8')
 print(f'Independent Figure S3 candidate and Tables S2/S4 exported: {out}')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=REPO/'results/independent');p.add_argument('--output',type=Path,default=REPO/'results/products');a=p.parse_args();export(a.results,a.output)
