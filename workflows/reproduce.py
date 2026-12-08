"""Run production, QA/provenance or independent archival recipes separately."""
from pathlib import Path
import argparse,os,sys,subprocess,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('workflow',choices=['production','qa','independent'])
p.add_argument('--data',type=Path,help='Extracted production root (P26/S1/.../S6)')
p.add_argument('--evidence',type=Path,default=ROOT/'data/evidence',help='Extracted evidence-input root')
p.add_argument('--output',required=True,type=Path,help='New empty output root')
p.add_argument('--mode',choices=['imposed','fft'],default='imposed')
p.add_argument('--no-layout',action='store_true',help='Skip publication panel composition')
p.add_argument('--full-qa',action='store_true',help='Repeat long unchanged synthetic sweeps as well as portable QA checks')
args=p.parse_args();out=args.output.resolve()
if out.exists() and any(out.iterdir()):raise SystemExit('Choose an empty output root: existing results are preserved.')
out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir()
evidence=args.evidence.resolve();env=os.environ.copy();env.update({'MPLBACKEND':'Agg','PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1','DSMC_OUTPUT_PATH':str(out),'DSMC_AUDIT_OUTPUT':str(out/'audits'),'DSMC_PERIOD_MODE':args.mode,'DSMC_VISCOSITY_MODE':'solver','DSMC_EVIDENCE_PATH':str(evidence)})
env['PYTHONPATH']=str(ROOT/'analysis')+os.pathsep+env.get('PYTHONPATH','')
records=[]
def run(label,command,extra=None,cwd=None):
 start=time.monotonic();local=dict(env);local.update(extra or {})
 with (out/'logs'/(label+'.log')).open('w',encoding='utf-8') as log:
  result=subprocess.run([sys.executable,*map(str,command)],env=local,cwd=cwd or ROOT,stdout=log,stderr=subprocess.STDOUT)
 records.append({'label':label,'exit_code':result.returncode,'seconds':round(time.monotonic()-start,3),'command':[str(x) for x in command]})
 (out/'execution.json').write_text(json.dumps({'workflow':args.workflow,'period_mode':args.mode,'viscosity':'solver','records':records},indent=2),encoding='utf-8')
 print(label,result.returncode,flush=True)
 if result.returncode:raise SystemExit(f'{label} failed; see {out}/logs')
if args.workflow in ['production','qa']:
 if not args.data:p.error('--data is required for this workflow')
 env['DSMC_DATA_PATH']=str(args.data.resolve())
if args.workflow=='production':
 scripts=['Figure_3_left_right_panel.py','Figure_7_and_S2.py','Figure_S2_verified.py','Figure_2.py','Figure_4_left_center_panel.py','Figure_4_right_panel.py','Figure_5_left_center_panel.py','Figure_5_right_panel.py','Figure_6_left_panel.py','Figure_6_right_panel.py','Figures_S4_S5_S6.py','Tables.py']
 for name in scripts:run(name,[ROOT/'workflows/run_figure.py',ROOT/'figures'/name])
 run('raw_radial_check',[ROOT/'verification/verify_radial_reference.py'])
 run('growth_and_attenuation_audit',[ROOT/'workflows/audit_growth_and_robustness.py'])
 run('transport_convention',[ROOT/'workflows/audit_transport.py'])
 if not args.no_layout:
  run('publication_layout',[ROOT/'workflows/layout_panels.py'])
  run('publication_composition',[ROOT/'workflows/compose_figures.py'])
 run('compare_retained_tables',[ROOT/'verification/verify_tables.py','--output',out,'--mode',args.mode])
elif args.workflow=='independent':
 inputs=evidence/'independent_inputs'
 run('independent_reanalysis',[ROOT/'revision/run_independent.py','--inputs',inputs,'--output',out/'analysis'])
 run('verify_independent',[ROOT/'revision/verify_independent.py','--results',out/'analysis','--report',out/'verification.json'],{'DSMC_EVIDENCE_PATH':str(evidence)})
 run('independent_products',[ROOT/'revision/export_products.py','--results',out/'analysis','--output',out/'products'])
else:
 qa=ROOT/'qa/uncertainty/scripts';qimp=ROOT/'qa/uncertainty_imposed/scripts'
 for name in (['synthetic_phase_lag_ablation.py','synthetic_phase_lag_validation.py','synthetic_colored_noise_check.py'] if args.full_qa else []):
  run(name,[ROOT/'workflows/run_qa_script.py',qa/name],{'PYTHONPATH':str(qa)+os.pathsep+env['PYTHONPATH']},cwd=out)
 for name in ['s6_baseline_crosscheck.py','s6_max_distance_sweep.py','s6_reviewer_facts.py']:
  (out/'manuscript_review').mkdir(exist_ok=True)
  run('imposed_'+name,[ROOT/'workflows/run_qa_script.py',qimp/name],{'DSMC_QA_DATA':str(evidence/'uncertainty_imposed/data'),'PYTHONPATH':str(qimp)+os.pathsep+env['PYTHONPATH']},cwd=out)
 run('paired_phase_only',[ROOT/'workflows/audit_phase_calibration.py'],{'PYTHONPATH':str(qa)+os.pathsep+env['PYTHONPATH']},cwd=out)
 run('fft_geometry_quadrant_audit',[ROOT/'workflows/audit_fft_benchmark.py'],cwd=out)
 collision=ROOT/'qa/collision/scripts';croot=out/'collision'
 for name in ['compute_collision_xsec.py','collision_xsec_si.py']:
  run(name,[collision/name],{'DSMC_COLLISION_DATA':str(evidence/'collision/data'),'DSMC_OUTPUT_ROOT':str(croot),'PYTHONPATH':str(collision)+os.pathsep+env['PYTHONPATH']},cwd=out)
 (out/'SCOPE.txt').write_text('QA component tests and collision subsample fits, not a new DSMC simulation, direct energy budget, full-data collision refit, or fresh Bayesian-chain run. Original saved Bayesian arrays remain separately identified. Long unchanged synthetic sweeps run only with --full-qa; their earlier verified evidence remains separately preserved.\n',encoding='utf-8')
