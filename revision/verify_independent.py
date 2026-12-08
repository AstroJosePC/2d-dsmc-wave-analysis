"""Compare complete JSON and every retained numeric array, not plot appearance."""
import argparse,json,os
from pathlib import Path
import numpy as np
from common import REPO,new_output

def compare(actual,expected,rtol=0.,atol=0.,where='root'):
 if isinstance(expected,dict):
  if not isinstance(actual,dict) or actual.keys()!=expected.keys():return [where+': keys/type differ']
  return [e for k in expected for e in compare(actual[k],expected[k],rtol,atol,where+'.'+k)]
 if isinstance(expected,list):
  if not isinstance(actual,list) or len(actual)!=len(expected):return [where+': list length/type differs']
  return [e for i,v in enumerate(expected) for e in compare(actual[i],v,rtol,atol,f'{where}[{i}]')]
 if isinstance(expected,(int,float)) and not isinstance(expected,bool):
  return [] if isinstance(actual,(int,float)) and np.isclose(actual,expected,rtol=rtol,atol=atol,equal_nan=True) else [where+': numeric difference']
 return [] if actual==expected else [where+': value differs']

def verify(results,rtol=0.,atol=0.):
 expected=Path(os.environ.get('DSMC_EVIDENCE_PATH',REPO/'data/evidence'))/'independent_expected';fail=compare(json.loads((results/'analysis_results.json').read_text()),json.loads((expected/'analysis_results.json').read_text()),rtol,atol)
 count=0
 for p in sorted(expected.iterdir()):
  if p.suffix not in ['.npy','.npz']:continue
  q=results/p.name
  if not q.is_file():fail.append(p.name+': missing');continue
  a,b=np.load(q,allow_pickle=False),np.load(p,allow_pickle=False);count+=1
  if p.suffix=='.npz':
   with a,b:
    if set(a.files)!=set(b.files):fail.append(p.name+': array members differ')
    else:
     for k in b.files:
      if a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype or not np.allclose(a[k],b[k],rtol=rtol,atol=atol,equal_nan=True):fail.append(p.name+': '+k+' differs')
  elif a.shape!=b.shape or a.dtype!=b.dtype or not np.allclose(a,b,rtol=rtol,atol=atol,equal_nan=True):fail.append(p.name+': array differs')
 if count!=15:fail.append(f'Expected 15 array files; found {count}')
 return {'passed':not fail,'comparison':'exact numeric equality' if rtol==atol==0 else 'tolerance comparison','rtol':rtol,'atol':atol,'array_files_compared':count,'failures':fail,'production_equivalence_verified':False}

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=REPO/'results/independent');p.add_argument('--rtol',type=float,default=0.);p.add_argument('--atol',type=float,default=0.);p.add_argument('--report',type=Path)
 a=p.parse_args();r=verify(a.results,a.rtol,a.atol);print(json.dumps(r,indent=2))
 if a.report:new_output(a.report).write_text(json.dumps(r,indent=2),encoding='utf8')
 raise SystemExit(0 if r['passed'] else 1)
