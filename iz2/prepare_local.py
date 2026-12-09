"""Prepare authorized UFPR/Copel originals through the supplied NORMALIZED metadata table."""
import argparse,csv,json,shutil
from pathlib import Path
from common import CONFIG,digest,save,safe_path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--images',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--dataset',choices=['ufpr_amr','copel_amr'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-length',type=int,default=5);a=p.parse_args()
 rows=list(csv.DictReader(a.metadata.open(encoding='utf-8-sig',newline='')));required={'id','image','split','reading','readable','meter_id','source_group','corners_json'}
 if not rows or not required<=set(rows[0]):raise ValueError('Use metadata_schema.csv; official split assignments must be retained')
 counts={s:sum(r['split']==s for r in rows) for s in ['train','val','test']}
 if counts!=CONFIG['official_counts'][a.dataset]:raise ValueError(f'Expected full official split counts {CONFIG["official_counts"][a.dataset]}, got {counts}; do not relabel a subset as the full benchmark.')
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir(parents=True);records=[]
 for r in rows:
  if not r['source_group']:raise ValueError('Require checked source-group provenance; hashes alone cannot infer it. Device ID may be unknown, document that limitation.')
  if r['readable'] not in ['0','1']:raise ValueError('readable is original legibility label, 0 or1, not an OCR confidence decision')
  reading=r['reading'];readable=r['readable']=='1'
  if readable and (len(reading)!=a.expected_length or not reading.isascii() or not reading.isdigit()):raise ValueError('Preserve fixed length and leading zeros')
  if not readable and reading:raise ValueError('Unreadable reference reading must be empty')
  corners=json.loads(r['corners_json']) if r['corners_json'] else None
  if corners is not None and (len(corners)!=4 or any(len(v)!=2 for v in corners)):raise ValueError('Corners must be four [x,y] points, TL/TR/BR/BL')
  f=safe_path(a.images,r['image']);dst=a.out/'images'/r['split']/f.name;dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():raise ValueError('Duplicate original filename; normalize unique relative names first')
  shutil.copyfile(f,dst)
  records.append(dict(id=r['id'],image=dst.relative_to(a.out).as_posix(),split=r['split'],reading=reading if readable else None,readable=readable,meter_id=r['meter_id'] or None,source_group=r['source_group'],corners=corners,image_sha256=digest(dst)))
 save(a.out/'manifest.json',dict(protocol='official-'+a.dataset+'-split-v1',dataset=a.dataset,expected_length=a.expected_length,records=records,source_metadata_sha256=digest(a.metadata)))
 print('Prepared official split',counts,'Run audit.py before any fitting.')
if __name__=='__main__':main()
