from pathlib import Path
import json,hashlib,unicodedata,math
root=Path(__file__).resolve().parents[1]
gp=root/'data/gold.json';pp=root/'results/ocr_predictions.json'
g=json.loads(gp.read_text());p=json.loads(pp.read_text());tasks={t['image_id']:t for t in g['tasks'] if t['split']=='test'}
def normalize(s):
 s=unicodedata.normalize('NFKC',s).casefold()
 return ' '.join(''.join(ch if ch.isalnum() or ch.isspace() else ' ' for ch in s).split())
def edits(a,b):
 matrix=[[0]*(len(b)+1) for _ in range(len(a)+1)]
 for i in range(len(a)+1):matrix[i][0]=i
 for j in range(len(b)+1):matrix[0][j]=j
 for i in range(1,len(a)+1):
  for j in range(1,len(b)+1):
   matrix[i][j]=min(matrix[i-1][j]+1,matrix[i][j-1]+1,matrix[i-1][j-1]+int(a[i-1]!=b[j-1]))
 return matrix[-1][-1]
def overlap(box1,box2):
 xa,ya=max(box1[0],box2[0]),max(box1[1],box2[1]);xb,yb=min(box1[2],box2[2]),min(box1[3],box2[3])
 intersection=max(0,xb-xa)*max(0,yb-ya)
 aa=max(0,box1[2]-box1[0])*max(0,box1[3]-box1[1]);ab=max(0,box2[2]-box2[0])*max(0,box2[3]-box2[1]);den=aa+ab-intersection
 return intersection/den if den>0 else 0.
rows=[]
for pred in p['records']:
 if pred['image_id'] not in tasks:continue
 t=tasks[pred['image_id']];truth=normalize(t['ocr_text']);oracle=normalize(pred['ocr'])
 word=pred.get('word_grounding',[]);acceptable=t.get('word_bboxes_xyxy',[t['word_bbox_xyxy']])
 wi=max([overlap(word[0],b) for b in acceptable]) if word else 0
 candidates=[(overlap(reg['bbox'],t['word_bbox_xyxy']),reg['text']) for reg in pred.get('regions',[])]
 match=max(candidates,key=lambda x:x[0]) if candidates else (0,'')
 dt=normalize(match[1]) if match[0]>=0.5 else ''
 rows.append({'image_id':t['image_id'],'oracle_edits':edits(truth,oracle),'reference_characters':len(truth),'oracle_exact':int(truth==oracle),'vqa_exact':int(normalize(pred['vqa']) in [normalize(a) for a in t['answers']]),'word_iou':wi,'word_success':int(wi>=.5),'detected':int(match[0]>=.5),'detected_edits':edits(truth,dt),'detected_exact':int(truth==dt)})
n=len(rows);chars=sum(r['reference_characters'] for r in rows)
measurements={'n':n,'oracle_word_crop_CER':sum(r['oracle_edits'] for r in rows)/chars,'oracle_word_crop_exact':sum(r['oracle_exact'] for r in rows)/n,'vqa_exact':sum(r['vqa_exact'] for r in rows)/n,'word_grounding_mean_top1_iou':sum(r['word_iou'] for r in rows)/n,'word_grounding_success_05':sum(r['word_success'] for r in rows)/n,'detected_target_recall_05':sum(r['detected'] for r in rows)/n,'detected_target_CER':sum(r['detected_edits'] for r in rows)/chars,'detected_target_exact':sum(r['detected_exact'] for r in rows)/n,'ocr_edits':sum(r['oracle_edits'] for r in rows),'ocr_reference_characters':chars}
expected=json.loads((root/'results/ocr_test/metrics.json').read_text())
checks={key:math.isclose(value,expected[key],rel_tol=0,abs_tol=1e-12) for key,value in measurements.items()}
out={'status':'PASS' if all(checks.values()) else 'FAIL','method':'Independent Python implementation. No imports from common.py or evaluate.py. Recomputed from raw predictions and frozen gold.','gold_sha256':hashlib.sha256(gp.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(pp.read_bytes()).hexdigest(),'metric_checks':checks,'recomputed':measurements,'per_image':sorted(rows,key=lambda r:r['image_id'])}
(root/'teacher_evidence/independent_metrics_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({key:out[key] for key in ['status','gold_sha256','predictions_sha256','recomputed']},indent=2))
