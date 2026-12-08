"""Prepare pinned ORIGINAL archival inputs; never identify S4 as production."""
from pathlib import Path
import argparse,hashlib,io,json,shutil,struct,tarfile,urllib.request,zipfile
import numpy as np
from common import REPO,sha256,array_signatures,manifest,verify_inputs

def verify_archive(path,spec):
 if sha256(path)!=spec['s6_sha256']:raise ValueError('Original S6 archive SHA-256 mismatch')

def extract_density(archive,output):
 """Read NumPy slabs without extracting archive paths or loading pickle objects."""
 dest=output/'S6_reduced';dest.mkdir(exist_ok=True);metadata={}
 with tarfile.open(archive,mode='r|xz') as tf:
  for member in tf:
   name=Path(member.name).name
   if name in ['Simulation_Parameters.ascii','Surface_Cells.ascii','Radial_Cells.ascii']:
    if not member.isfile() or member.size>1_000_000:raise ValueError('Unexpected metadata member')
    metadata[name]=tf.extractfile(member).read();(dest/name).write_bytes(metadata[name])
   if name!='density_data.npy':continue
   if set(metadata)!={'Simulation_Parameters.ascii','Surface_Cells.ascii','Radial_Cells.ascii'}:raise ValueError('S6 metadata must precede density')
   radial=np.loadtxt(io.BytesIO(metadata['Radial_Cells.ascii']))
   meta=json.loads((output/'metadata_all_runs.json').read_text())[-1]
   alt=(radial[:,1]+radial[:,2])/2/1000-meta['Radius']
   idx=np.array([np.argmin(abs(alt-v)) for v in [150,230,320]])
   f=tf.extractfile(member);version=np.lib.format.read_magic(f)
   if version not in [(1,0),(2,0)]:raise ValueError(f'Unsupported NumPy header: {version}')
   shape,order,dtype=(np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f))
   if shape!=(1480,75,1024) or order or dtype!=np.dtype('float64'):raise ValueError('Unexpected original S6 density shape/type')
   result=np.empty((shape[0],3,1024),dtype=dtype);nbytes=75*1024*dtype.itemsize
   for ti in range(shape[0]):
    raw=f.read(nbytes)
    if len(raw)!=nbytes:raise ValueError('Truncated density array')
    result[ti]=np.frombuffer(raw,dtype=dtype).reshape(75,1024)[idx]
    if ti%300==0:print(f'Extracted density {ti}/{shape[0]}',flush=True)
   np.savez_compressed(dest/'density_three_altitudes.npz',density=result,altitudes=alt[idx],radial_indices=idx)
   return
 raise ValueError('Original S6 density not found')

def range_read(url,start,end):
 request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'DSMC-revision-input-preparer/1.0'})
 with urllib.request.urlopen(request,timeout=90) as r:
  if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('Server did not return the exact byte range')
  data=r.read(end-start+2)
  if len(data)!=end-start+1:raise ValueError('Incorrect range size')
  return data

def download_s6(spec,cache):
 cache.mkdir(parents=True,exist_ok=True);target=cache/Path(spec['s6_member']['name']).name
 if target.exists():verify_archive(target,spec);return target
 with urllib.request.urlopen(spec['record_api'],timeout=30) as r:record=json.load(r)
 file=next(f for f in record['files'] if f['key']=='2d-dsmc-wave-data.zip')
 if file['checksum']!='md5:'+spec['zip_md5'] or file['size']!=spec['zip_size']:raise ValueError('Original public archive metadata changed')
 entry=spec['s6_member'];head=range_read(spec['zip_url'],entry['offset'],entry['offset']+29)
 fields=struct.unpack('<4s5H3L2H',head)
 if fields[0]!=b'PK\x03\x04' or fields[3]!=0:raise ValueError('Expected an uncompressed outer-ZIP member')
 start=entry['offset']+30+fields[-2]+fields[-1];partial=target.with_suffix(target.suffix+'.part')
 if partial.exists():raise ValueError(f'Partial download preserved; choose a new cache: {partial}')
 with partial.open('xb') as f:
  for offset in range(0,entry['size'],16*1024*1024):
   n=min(16*1024*1024,entry['size']-offset)
   f.write(range_read(spec['zip_url'],start+offset,start+offset+n-1))
   print(f'Downloaded {offset+n:,}/{entry["size"]:,} bytes',flush=True)
 verify_archive(partial,spec);partial.rename(target);return target

def prepare(args):
 out=args.output.resolve()
 if out.exists() and any(out.iterdir()):verify_inputs(out);print('Existing inputs verified; preserved.');return
 out.mkdir(parents=True,exist_ok=True)
 shutil.copytree(REPO/'revision/reference_inputs',out,dirs_exist_ok=True)
 spec=json.loads((REPO/'provenance/original_download.json').read_text())
 if args.review_bundle:
  # Read only fixed member names. No ZIP scripts or arbitrary member paths execute.
  with zipfile.ZipFile(args.review_bundle) as z:
   name='S6_reduced/density_three_altitudes.npz';p=out/name;p.parent.mkdir(exist_ok=True)
   with z.open('work/step3_sources/'+name) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)
   opt=manifest()['optional_original_s6_probe'];member='work/provenance_dec05/'+opt['path']
   if member in z.namelist():
    p=out/opt['path']
    with z.open(member) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)
    if array_signatures(p)!=opt['arrays']:raise ValueError('Optional original-S6 probe identity mismatch')
 else:
  archive=args.s6_archive
  if args.original_zip:
   h=hashlib.md5()
   with args.original_zip.open('rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
   if h.hexdigest()!=spec['zip_md5']:raise ValueError('Original complete ZIP MD5 mismatch')
   archive=args.cache/Path(spec['s6_member']['name']).name;archive.parent.mkdir(parents=True,exist_ok=True)
   if not archive.exists():
    with zipfile.ZipFile(args.original_zip) as z,z.open(spec['s6_member']['name']) as src,archive.open('xb') as dst:shutil.copyfileobj(src,dst)
  if args.download_original_s6:archive=download_s6(spec,args.cache)
  verify_archive(archive,spec);extract_density(archive,out)
 verify_inputs(out);print(f'Pinned original archival inputs verified: {out}')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--review-bundle',type=Path);g.add_argument('--s6-archive',type=Path);g.add_argument('--original-zip',type=Path);g.add_argument('--download-original-s6',action='store_true')
 p.add_argument('--output',type=Path,default=REPO/'data/revision_inputs');p.add_argument('--cache',type=Path,default=REPO/'downloads')
 prepare(p.parse_args())
