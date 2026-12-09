"""Record the exact baseline/config/source before an official held-out test."""
from pathlib import Path
import argparse
from common import HERE,save,load,digest,safe_path
F=HERE/'freeze.json'
def verify(expected,data):
 if digest(F)!=expected:raise ValueError('freeze.json changed after registration')
 x=load(F)
 if digest(Path(data)/'manifest.json')!=x['manifest_sha256']:raise ValueError('Dataset manifest changed after registration')
 for r in load(Path(data)/'manifest.json')['records']:
  if digest(safe_path(data,r['image']))!=r['image_sha256']:raise ValueError('Image bytes changed after registration: '+r['id'])
 for n,sha in x['sources_sha256'].items():
  if digest(HERE/n)!=sha:raise ValueError('Source/config changed after freeze: '+n)
 return x
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--notes',type=Path,required=True);p.add_argument('--data',type=Path,required=True);a=p.parse_args()
 files=[*HERE.glob('*.py'),HERE/'config.json',HERE/'requirements.txt'];sources={f.name:digest(f) for f in sorted(files)}
 save(F,dict(manifest_sha256=digest(a.data/'manifest.json'),sources_sha256=sources,experiment_notes=a.notes.read_text(encoding='utf-8'),notes_sha256=digest(a.notes),warning='Register hash externally with teacher before test. A local receipt alone cannot prove no earlier test inspection.'))
 print(digest(F))
