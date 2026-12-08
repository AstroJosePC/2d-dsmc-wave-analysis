"""Shared path and pinned-input checks; no production identity is inferred."""
from pathlib import Path
import hashlib,json
import numpy as np

REPO=Path(__file__).resolve().parents[1]
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def array_signatures(path):
 z=np.load(path,allow_pickle=False)
 def one(a):return {'dtype':a.dtype.str,'shape':list(a.shape),'sha256_bytes':hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
 if isinstance(z,np.lib.npyio.NpzFile):
  with z:return {k:one(z[k]) for k in z.files}
 return {'array':one(z)}
def manifest():return json.loads((REPO/'provenance/independent_input_manifest.json').read_text(encoding='utf8'))
def verify_inputs(directory):
 directory=Path(directory);failures=[]
 for name,spec in manifest()['required_files'].items():
  p=directory/name
  if not p.is_file():failures.append(f'{name}: missing');continue
  if 'sha256' in spec and sha256(p)!=spec['sha256']:failures.append(f'{name}: SHA-256 mismatch')
  if 'arrays' in spec and array_signatures(p)!=spec['arrays']:failures.append(f'{name}: array-content mismatch')
 if failures:raise ValueError('Input identity failed:\n'+'\n'.join(failures))
 return True
def new_output(path,directory=False):
 p=Path(path)
 if directory:
  if p.exists() and any(p.iterdir()):raise ValueError(f'Existing output preserved: {p}')
  p.mkdir(parents=True,exist_ok=True)
 else:
  if p.exists():raise ValueError(f'Existing output preserved: {p}')
  p.parent.mkdir(parents=True,exist_ok=True)
 return p
