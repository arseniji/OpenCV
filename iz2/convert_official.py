"""Bulk sidecar-key converter; instructor maps actual authorized syntax ONCE, no manual row typing."""
import argparse,csv,json,re
from pathlib import Path
from common import load,safe_path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--mapping',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();m=load(a.mapping)
 if m.get('format_checked_against_authorized_sample') is not True:raise ValueError('Inspect one authorized native annotation and set exact keys; this converter does not guess private syntax.')
 if any(str(v).startswith('__SET_') for v in m.values()):raise ValueError('Unfilled mapping example')
 splits={}
 for part,filename in m.get('official_split_lists',{}).items():
  if part not in ['train','val','test']:raise ValueError('Invalid split')
  for line in safe_path(a.root,filename).read_text().splitlines():
   if line.strip():
    stem=Path(line.strip()).stem
    if stem in splits:raise ValueError('Duplicate split entry')
    splits[stem]=part
 rows=[]
 for ann in sorted(a.root.glob(m['annotation_glob'])):
  fields={}
  for line in ann.read_text(encoding=m.get('encoding','utf-8-sig')).splitlines():
   if m['separator'] in line:
    k,v=line.split(m['separator'],1);fields[k.strip()]=v.strip()
  key=m['reading_key']
  if key not in fields:raise ValueError(f'Missing mapped reading key {key} in {ann}; stop, do not invent GT')
  image=ann.with_suffix(m['image_extension'])
  if not image.exists():raise ValueError('Missing matching original image '+str(image))
  if splits:part=splits.get(ann.stem)
  else:
   parts={v for k,v in m['official_split_folders'].items() if k in ann.relative_to(a.root).parts}
   if len(parts)!=1:raise ValueError('Cannot determine unique official split '+str(ann))
   part=parts.pop()
  if part not in ['train','val','test']:raise ValueError('Image missing from official split')
  if m.get('all_readable') is True:readable=True
  else:
   if m['legibility_key'] not in fields:raise ValueError('Missing explicit physical-legibility annotation')
   value=fields[m['legibility_key']]
   if value not in [m['readable_value'],m['unreadable_value']]:raise ValueError('Unknown legibility value')
   readable=value==m['readable_value']
  reading=fields[key] if readable else ''
  if readable and (not reading.isascii() or not reading.isdigit()):raise ValueError('Reading must retain digit text and leading zeros')
  corners=[]
  if m.get('corners_key'):
   numbers=[float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',fields[m['corners_key']])]
   if len(numbers)!=8:raise ValueError('Expected eight corner numbers in mapped TL/TR/BR/BL order')
   corners=[numbers[i:i+2] for i in range(0,8,2)]
  elif m.get('bbox_key'):
   numbers=[float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',fields[m['bbox_key']])]
   if len(numbers)!=4:raise ValueError('Expected x,y,w,h in mapped bbox')
   x,y,w,h=numbers;corners=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
  relative=image.relative_to(a.root).as_posix();rows.append(dict(id=ann.stem,image=relative,split=part,reading=reading,readable=int(readable),meter_id=fields.get(m.get('meter_id_key',''),''),source_group=ann.relative_to(a.root).with_suffix('').as_posix(),corners_json=json.dumps(corners) if corners else ''))
 if not rows:raise ValueError('No annotation files matched; no empty success')
 if len({r['id'] for r in rows})!=len(rows):raise ValueError('Native image stems are not unique; provide canonical original IDs before conversion')
 with a.out.open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Converted',len(rows),'sidecars. Now prepare_local validates official counts and audit checks groups.')
if __name__=='__main__':main()
