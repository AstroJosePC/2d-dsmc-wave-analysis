"""Verify a supplied input ZIP and extract only into an empty destination."""
from pathlib import Path
import argparse,hashlib,zipfile,json
p=argparse.ArgumentParser();p.add_argument('--archive',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--sha256',required=True);a=p.parse_args()
h=hashlib.sha256()
with a.archive.open('rb') as f:
 for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
if h.hexdigest()!=a.sha256:raise SystemExit('Archive SHA-256 mismatch; no extraction performed.')
out=a.output.resolve()
if out.exists() and any(out.iterdir()):raise SystemExit('Existing input directory preserved; choose an empty destination.')
out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.archive) as z:
 for item in z.infolist():
  dest=(out/item.filename).resolve()
  if not dest.is_relative_to(out) or item.filename.startswith(('/','\\')):raise SystemExit('Unsafe archive member')
 z.extractall(out)
print(json.dumps({'archive':a.archive.name,'sha256':h.hexdigest(),'output':str(out)},indent=2))
