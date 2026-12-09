"""Verify fixed identities, provenance, exact bytes and cross-part near copies."""
import argparse,itertools
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn
from common import CONFIG,load,save,digest,safe_path

def phash(im):
 a=np.asarray(im.convert('L').resize((32,32)),dtype=float);v=dctn(a,norm='ortho')[:8,:8].ravel();return ''.join('1' if t>np.median(v[1:]) else '0' for t in v)
def run(data,out):
 m=load(data/'manifest.json');rows=m['records'];ids=set();images=set();info=[]
 for r in rows:
  if r['id'] in ids or r['image'] in images:raise ValueError('Duplicate reference ID/path')
  ids.add(r['id']);images.add(r['image']);p=safe_path(data,r['image'])
  if digest(p)!=r['image_sha256']:raise ValueError('Image bytes changed: '+r['id'])
  with Image.open(p) as im:
   rgb=im.convert('RGB');a=np.asarray(rgb);info.append((r,phash(rgb),__import__('hashlib').sha256(a.tobytes()+str(rgb.size).encode()).hexdigest()))
 expected={r['image'] for r in rows};actual={p.relative_to(data).as_posix() for p in (data/'images').rglob('*') if p.is_file()}
 if actual!=expected:raise ValueError('Extra or missing images, including nested copies')
 errors=[];n=len(info);parts=np.array([r['split'] for r,_,_ in info]);pairs=(n*n-sum(int(np.sum(parts==s))**2 for s in set(parts)))//2
 # Exact provenance/copy keys first; unknown meter IDs never count as equal devices.
 for key in ['meter_id','source_group','image_sha256','decoded_pixels']:
  buckets={}
  for r,h,decoded in info:
   value=decoded if key=='decoded_pixels' else r.get(key)
   if value:buckets.setdefault(value,[]).append(r)
  for group in buckets.values():
   if len({r['split'] for r in group})>1:errors.append([key,group[0]['id'],next(r['id'] for r in group if r['split']!=group[0]['split'])])
 # Packed 64-bit hashes and a byte popcount LUT avoid quadratic Python bit loops.
 hashes=np.array([int(h,2) for _,h,_ in info],dtype=np.uint64);lut=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
 for i in range(n):
  candidates=np.flatnonzero((np.arange(n)>i)&(parts!=parts[i]))
  if not len(candidates):continue
  xor=np.bitwise_xor(hashes[candidates],hashes[i]);dist=lut[xor.view(np.uint8).reshape(-1,8)].sum(axis=1)
  for j in candidates[dist<=CONFIG['duplicate_phash_threshold']][:8]:errors.append(['near_copy',info[i][0]['id'],info[int(j)][0]['id']])
  if len(errors)>8:break
 if errors:raise ValueError('Cross-part source/copy/near-copy conflicts: '+str(errors[:8]))
 counts={s:sum(r['split']==s for r in rows) for s in sorted({r['split'] for r in rows})}
 reserve=m['protocol']=='yamaton-microreserve-v1'
 if reserve and (set(counts)!={'reserve_test'} or len({r['meter_id'] for r in rows})!=1):raise ValueError('Reserve must stay one physical group, test-only')
 receipt=dict(ok=True,manifest_sha256=digest(data/'manifest.json'),counts=counts,cross_part_pairs=pairs,physical_devices=len({r['meter_id'] for r in rows if r.get('meter_id')}),unknown_physical_meter_ids=sum(not r.get('meter_id') for r in rows),device_independence_verified=all(bool(r.get('meter_id')) for r in rows) and len(counts)>1,limitations='A single-device reserve has no train/val split and cannot establish new-device generalization; zero cross-part pairs there is not a large-dataset leakage claim.' if reserve else 'Provenance IDs require independent instructor verification. Hashes do not find all revisits.')
 save(out,receipt);return receipt
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(run(a.data,a.out))
