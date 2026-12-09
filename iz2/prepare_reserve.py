"""Fetch a pinned MIT-licensed REAL one-device recognition reserve; no training split."""
import argparse,shutil
from urllib.request import urlopen
from pathlib import Path
from common import HERE,load,save,digest

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=HERE/'data/reserve');p.add_argument('--download',action='store_true');a=p.parse_args()
 selection=load(HERE/'reserve_selection.json');a.out.mkdir(parents=True,exist_ok=True)
 for row in selection['records']:
  f=a.out/row['image'];f.parent.mkdir(parents=True,exist_ok=True)
  if not f.exists():
   if not a.download:raise FileNotFoundError(f'{f}: unpack supplied data ZIP or use --download')
   f.write_bytes(urlopen(row['source_url'],timeout=45).read())
  if digest(f)!=row['image_sha256']:raise ValueError(f'File bytes differ from pinned source: {f}')
 save(a.out/'manifest.json',selection)
 print('Prepared',len(selection['records']),'reserve_test photos. One physical device, no training or tuning.')
if __name__=='__main__':main()
