"""Preregister a small grouped subset while retaining every original official split."""
import argparse,csv,hashlib,shutil
from pathlib import Path
from common import load,save,digest,safe_path,CONFIG

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--ids',type=Path,help='Teacher preregistered CSV with id column, chosen BEFORE any predictions');p.add_argument('--readable-only',action='store_true');p.add_argument('--train',type=int,default=200);p.add_argument('--val',type=int,default=100);p.add_argument('--test',type=int,default=200);a=p.parse_args();m=load(a.data/'manifest.json')
 if not m['protocol'].startswith('official-'):raise ValueError('Select from full authorized official manifest, not from a reserve/subset')
 if a.out.exists():raise FileExistsError(a.out)
 rows=[r for r in m['records'] if r['readable'] or not a.readable_only];groups={}
 for r in rows:groups.setdefault((r['split'],r['source_group']),[]).append(r)
 if a.ids:
  requested={r['id'] for r in csv.DictReader(a.ids.open(encoding='utf-8-sig'))};known={r['id'] for r in rows}
  if not requested or not requested<=known:raise ValueError('Unknown, excluded or empty preregistered ID list')
  selected=[r for g in groups.values() if any(r['id'] in requested for r in g) for r in g]
 else:
  selected=[]
  for split in ['train','val','test']:
   budget=getattr(a,split);used=0
   ordered=sorted((key for key in groups if key[0]==split),key=lambda key:hashlib.sha256(f'{CONFIG["seed"]}|{m["dataset"]}|{key[1]}'.encode()).hexdigest())
   for key in ordered:
    if used+len(groups[key])<=budget:selected.extend(groups[key]);used+=len(groups[key])
   if not used:raise ValueError('No complete group fits '+split+' budget; increase budget or supply preregistered IDs')
 a.out.mkdir(parents=True);out=[]
 for r in selected:
  r=dict(r);src=safe_path(a.data,r['image']);dst=a.out/r['image'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);out.append(r)
 save(a.out/'manifest.json',dict(**{k:v for k,v in m.items() if k not in ['records','protocol']},protocol='educational-subset-of-'+m['protocol'],records=out,parent_manifest_sha256=digest(a.data/'manifest.json'),selection_rule='whole source groups by SHA256(seed,dataset,source_group), official split unchanged' if not a.ids else 'preregistered teacher IDs expanded to complete source groups',selection_ids_sha256=digest(a.ids) if a.ids else None,readable_only=a.readable_only,warning='Selection is reproducible, not guaranteed easy. Teacher controlled subset criteria and IDs must be approved before model/test access. Run audit.py; keep full official field test separate.'))
 print({s:sum(r['split']==s for r in out) for s in ['train','val','test']});print('Manifest SHA256:',digest(a.out/'manifest.json'))
if __name__=='__main__':main()
