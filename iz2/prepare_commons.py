"""Fetch the five fixed, licensed real Commons full-scene technical photos."""
import argparse
from pathlib import Path
from urllib.request import urlopen
from common import HERE,load,save,digest
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=HERE/'data/commons');p.add_argument('--download',action='store_true');a=p.parse_args();m=load(HERE/'commons_selection.json');a.out.mkdir(parents=True,exist_ok=True)
 for r in m['records']:
  f=a.out/r['image'];f.parent.mkdir(parents=True,exist_ok=True)
  if not f.exists():
   if not a.download:raise FileNotFoundError('Unpack data ZIP or use --download')
   f.write_bytes(urlopen(r['source_url'],timeout=45).read())
  if digest(f)!=r['image_sha256']:raise ValueError('Pinned image bytes changed: '+r['id'])
 save(a.out/'manifest.json',m);print('Prepared 5 full scenes. Two visual model reviews; provisional labels, test-only technical smoke.')
