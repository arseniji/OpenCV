"""Download the exact official RDD2022 teaching subset, validate bytes, write YOLO data."""
import argparse,binascii,hashlib,json,struct,zlib,urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import xml.etree.ElementTree as E
from PIL import Image
HERE=Path(__file__).resolve().parent

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fetch(url,lo,hi):
 req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'ACOM-RDD2022-education'})
 for attempt in range(3):
  try:
   with urllib.request.urlopen(req,timeout=120) as r:
    if r.status!=206:raise ValueError('Server must honor HTTP ranges; refusing a full 13GB transfer.')
    data=r.read(hi-lo+2)
    if len(data)!=hi-lo+1:raise ValueError('Unexpected range size')
    return data
  except Exception:
   if attempt==2:raise

def unpack_member(blob,lo,item):
 offset=item['offset']-lo
 if blob[offset:offset+4]!=b'PK\x03\x04':raise ValueError('ZIP member header differs from pinned release')
 n,e=struct.unpack_from('<HH',blob,offset+26);start=offset+30+n+e
 data=blob[start:start+item['compressed']]
 if item['compression']==8:data=zlib.decompress(data,-15)
 elif item['compression']!=0:raise ValueError('Unsupported ZIP compression')
 if len(data)!=item['size'] or binascii.crc32(data)&0xffffffff!=item['crc']:raise ValueError('ZIP CRC mismatch')
 return data

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=Path,default=HERE/'data')
 p.add_argument('--raw',type=Path,default=HERE/'raw')
 p.add_argument('--download',action='store_true')
 p.add_argument('--offline',action='store_true',help='Use the provided prepared images and annotations without network.')
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);a.raw.mkdir(parents=True,exist_ok=True)
 selected=json.loads((HERE/'selection.json').read_text());records=selected['records'];missing=[]
 for row in records:
  for kind,ext,hkey in [('image','.jpg','image_sha256'),('annotation','.xml','xml_sha256')]:
   fn=a.raw/(row['id']+ext)
   # Prepared data archive also retains the original XML next to its manifest.
   offline=a.out/('images/'+row['split'] if kind=='image' else 'annotations')/fn.name
   if not fn.exists() and offline.exists():
    if digest(offline)!=row[hkey]:raise ValueError(f'Changed offline file: {offline}')
    import shutil;shutil.copyfile(offline,fn)
   if fn.exists() and digest(fn)==row[hkey]:continue
   if not a.download or a.offline:raise FileNotFoundError(f'{fn}: use --download or unpack the prepared data archive')
   missing.append((row[kind],fn,row[hkey]))
 batches=[]
 for item,fn,sha in sorted(missing,key=lambda t:t[0]['offset']):
  lo=item['offset'];hi=lo+item['compressed']+256
  if batches and lo-batches[-1][1]<250000 and hi-batches[-1][0]<6000000:
   batches[-1][1]=max(hi,batches[-1][1]);batches[-1][2].append((item,fn,sha))
  else:batches.append([lo,hi,[(item,fn,sha)]])
 def job(batch):
  lo,hi,items=batch;blob=fetch(selected['source_url'],lo,hi)
  for item,fn,sha in items:
   data=unpack_member(blob,lo,item)
   if hashlib.sha256(data).hexdigest()!=sha:raise ValueError(f'Pinned release SHA-256 mismatch: {fn.name}')
   fn.write_bytes(data)
  return len(items)
 with ThreadPoolExecutor(max_workers=4) as pool:
  for f in as_completed(pool.submit(job,b) for b in batches):print('Fetched verified members:',f.result(),flush=True)
 from shutil import copyfile
 ann_dir=a.out/'annotations';ann_dir.mkdir(exist_ok=True)
 for row in records:
  src=a.raw/(row['id']+'.jpg')
  with Image.open(src) as im:
   w,h=im.size
   if (w,h)!=(row['width'],row['height']):raise ValueError(src)
  images=a.out/'images'/row['split'];labels=a.out/'labels'/row['split']
  images.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
  copyfile(src,images/src.name);copyfile(a.raw/(row['id']+'.xml'),ann_dir/(row['id']+'.xml'))
  text=[]
  for cls,x0,y0,x1,y1 in row['boxes']:
   text.append(f'{int(cls)} {(x0+x1)/(2*w):.10f} {(y0+y1)/(2*h):.10f} {(x1-x0)/w:.10f} {(y1-y0)/h:.10f}')
  label='\n'.join(text)+('\n' if text else '')
  if hashlib.sha256(label.encode()).hexdigest()!=row['label_sha256']:raise ValueError('Conversion changed')
  (labels/(row['id']+'.txt')).write_text(label,encoding='utf-8',newline='\n')
 (a.out/'manifest.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
 yaml='path: '+str(a.out.resolve())+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n'
 (a.out/'rdd.yaml').write_text(yaml)
 print('Prepared',len(records),'images. Run audit.py before training.')
if __name__=='__main__':main()
