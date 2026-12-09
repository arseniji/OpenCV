"""Audit exact files, decoded RGB, labels, groups, ID guards and perceptual copies."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.fft import dctn
from PIL import Image
HERE=Path(__file__).resolve().parent

def sha(data):return hashlib.sha256(data).hexdigest()
def image_hashes(p):
 with Image.open(p) as im:
  im=im.convert('RGB');v=np.asarray(im);g=im.convert('L')
  a=np.asarray(g.resize((9,8)));dh=int(''.join('1' if x else '0' for x in (a[:,1:]>a[:,:-1]).flat),2)
  z=dctn(np.asarray(g.resize((32,32)),dtype=float),norm='ortho')[:8,:8];threshold=np.median(z.flat[1:]);ph=int(''.join('1' if x else '0' for x in (z>threshold).flat),2)
 return sha(v.tobytes()+str(v.shape).encode()),dh,ph

def run(root,out):
 expected=json.loads((HERE/'selection.json').read_text());actual=json.loads((root/'manifest.json').read_text())
 if actual!=expected:raise ValueError('Manifest differs from the fixed released protocol')
 rows=actual['records'];errors=[];fresh=[]
 import yaml
 cfg=yaml.safe_load((root/'rdd.yaml').read_text())
 if Path(cfg.get('path','')).resolve()!=root.resolve() or [cfg.get(s) for s in ['train','val','test']]!=['images/train','images/val','images/test'] or list(cfg.get('names',{}).values())!=['D00','D10','D20','D40']:
  errors.append(['yaml','fixed_paths_or_classes_changed'])
 for r in rows:
  image=root/'images'/r['split']/(r['id']+'.jpg');label=root/'labels'/r['split']/(r['id']+'.txt')
  xml=root/'annotations'/(r['id']+'.xml')
  if sha(image.read_bytes())!=r['image_sha256']:errors.append([r['id'],'image_sha256'])
  if sha(label.read_bytes())!=r['label_sha256']:errors.append([r['id'],'label_sha256'])
  if not xml.exists() or sha(xml.read_bytes())!=r['xml_sha256']:errors.append([r['id'],'xml_sha256'])
  pix,dh,ph=image_hashes(image)
  if pix!=r['pixel_sha256'] or dh!=int(r['dhash'],16) or ph!=int(r['phash'],16):errors.append([r['id'],'recomputed_image_hashes'])
  if not 16<=r['number']%128<112:errors.append([r['id'],'guard'])
  fresh.append((r,pix,dh,ph))
 pairs={}
 for ai,first in enumerate(['train','val','test']):
  for second in ['train','val','test'][ai+1:]:
   a=[v for v in fresh if v[0]['split']==first];b=[v for v in fresh if v[0]['split']==second]
   overlap=[]
   for r,pix,dh,ph in a:
    for s,sp,sd,sh in b:
     if r['id']==s['id'] or r['group']==s['group'] or abs(r['number']-s['number'])<=32 or pix==sp or r['image_sha256']==s['image_sha256'] or (dh^sd).bit_count()<=4 or (ph^sh).bit_count()<=4:overlap.append([r['id'],s['id']])
   pairs[first+':'+second]={'overlaps':overlap,'tested_pairs':len(a)*len(b)}
   errors.extend(overlap)
 counts={}
 for part in ['train','val','test']:
  rs=[r for r in rows if r['split']==part]
  allowed={r['id'] for r in rs}
  supported={'.bmp','.dng','.jpeg','.jpg','.mpo','.png','.tif','.tiff','.webp','.pfm','.heic'}
  actual_names={p.relative_to(root/'images'/part).as_posix() for p in (root/'images'/part).rglob('*') if p.is_file() and p.suffix.lower() in supported}
  label_names={p.relative_to(root/'labels'/part).as_posix() for p in (root/'labels'/part).rglob('*.txt')}
  if label_names!={s+'.txt' for s in allowed}:errors.append([part,'extra_or_missing_labels'])
  if actual_names!={s+'.jpg' for s in allowed}:errors.append([part,'extra_or_missing_files'])
  counts[part]={'images':len(rs),'groups':len({r['group'] for r in rs}),'boxes_per_class':dict(Counter(int(b[0]) for r in rs for b in r['boxes'])),'backgrounds':sum(not r['boxes'] for r in rs)}
 report={'ok':not errors,'errors':errors,'counts':counts,'cross_split':pairs,'manifest_sha256':sha((root/'manifest.json').read_bytes()),'limitations':'No official route/physical-road IDs. Numeric guards and hashes test known adjacency/copies, not all possible revisits.'}
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,ensure_ascii=False))
 print(json.dumps(report,indent=2,ensure_ascii=False))
 if errors:raise SystemExit(1)
 return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--out',type=Path,default=HERE/'results/audit.json');a=p.parse_args();run(a.data,a.out)
if __name__=='__main__':main()
