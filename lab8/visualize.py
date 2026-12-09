"""Export real full-frame errors, prompts and annotated boxes to a self-contained HTML folder."""
import argparse,html
from pathlib import Path
from PIL import Image,ImageDraw
from common import HERE,read,sha,norm
from audit import run as audit
from evaluate import row_metrics

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--predictions',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--part',choices=['dev','test','all'],default='test');a=p.parse_args()
 checked=audit(a.data);saved=read(a.predictions)
 if saved['gold_sha256']!=sha(a.data/'gold.json') or saved['manifest_sha256']!=checked['manifest_sha256']:raise ValueError('Predictions/gold mismatch')
 a.out.mkdir(parents=True,exist_ok=False);tasks={t['image_id']:t for t in read(a.data/'gold.json')['tasks']};items=[]
 for prediction in saved['records']:
  task=tasks[prediction['image_id']]
  if a.part!='all' and task['split']!=a.part:continue
  metric=row_metrics(task,prediction);items.append((metric,task,prediction))
 items.sort(key=lambda x:(x[0]['vqa_exact'],-x[0]['ocr_edits']/max(1,x[0]['ocr_chars']),x[0]['image_id']))
 fragments=[];esc=lambda x:html.escape(str(x))
 for metric,t,r in items:
  image=Image.open(a.data/'images'/(t['image_id']+'.jpg')).convert('RGB');draw=ImageDraw.Draw(image)
  for box in t.get('word_bboxes_xyxy',[t['word_bbox_xyxy']]):draw.rectangle(box,outline='lime',width=4)
  draw.rectangle(t['object_bbox_xyxy'],outline='cyan',width=3)
  for box in r.get('word_grounding',[]):draw.rectangle(box,outline='red',width=4)
  for box in r.get('object_grounding',[]):draw.rectangle(box,outline='magenta',width=3)
  image.thumbnail((1000,900));name=t['image_id']+'.jpg';image.save(a.out/name,quality=90)
  fragments.append(f'<article><h2>{esc(t["image_id"])} / {esc(t["split"])}</h2><img src="{name}" alt="Исходный кадр и рамки"><p>Зелёный: слово TextOCR; голубой: ручная рамка объекта; красный: найденное слово; пурпурный: найденный объект.</p><table>')
  fields=[('Вопрос',t['question']),('VQA эталон',' / '.join(t['answers'])),('VQA ответ',r.get('vqa','')),('Описание',r.get('caption','')),('OCR полного кадра',r.get('ocr_full','')),('OCR эталонного кропа',r.get('ocr','')),('Эталон слова',t['ocr_text']),('Запрос слова',t['word_query']),('Запрос объекта',t['object_query']),('IoU слова',metric['word_iou']),('IoU объекта (ручной эталон)',metric['object_iou']),('Статус объекта',r.get('object_grounding_status','supported; parse failures count as misses')),('Замечание разметки',t.get('annotation_note',''))]
  fragments.extend('<tr><th>'+esc(k)+'</th><td>'+esc(v).replace('\n','<br>')+'</td></tr>' for k,v in fields);fragments.append('</table></article>')
 style='body{font:18px Georgia,serif;max-width:1100px;margin:30px auto}img{max-width:100%;height:auto}article{margin-bottom:50px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #aaa;padding:9px;text-align:left;vertical-align:top}th{width:25%}'
 (a.out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ЛР8. Разбор ошибок</title><style>'+style+'</style><h1>ЛР8. Ошибки и видимые доказательства</h1><p>Сортировка: неверный VQA, затем высокая CER кропа. Это не автоматическое доказательство галлюцинации: проверяйте атомарные утверждения по пикселям. Подписи TextCaps могут быть неполными или ошибочными.</p>'+''.join(fragments),encoding='utf-8');print(a.out/'index.html')
if __name__=='__main__':main()
