"""Independent saved-prediction metrics and worst-error report; no model loaded."""
import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common import load,save,digest,safe_path
from metrics import summarize

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--split',default='test');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 m=load(a.data/'manifest.json');pred=load(a.predictions)
 if pred['manifest_sha256']!=digest(a.data/'manifest.json') or pred['split']!=a.split:raise ValueError('Wrong manifest/split')
 rows=[r for r in m['records'] if r['split']==a.split];metrics,per=summarize(rows,pred['predictions']);a.out.mkdir(parents=True,exist_ok=False)
 save(a.out/'metrics.json',dict(**metrics,scope=pred.get('scope'),variant=pred['variant'],manifest_sha256=pred['manifest_sha256'],predictions_sha256=digest(a.predictions)))
 per.sort(key=lambda x:(-(x['distance'] if x['distance'] is not None else 0),x['id']))
 with (a.out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=['id','reference','prediction','unreadable_gt','unreadable_pred','distance','correct','substitutions','deletions','insertions','reference_length','exact_match'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(per)
 by={r['id']:r for r in rows};pb={r['id']:r for r in pred['predictions']}
 canv=Image.new('RGB',(1000,160*min(5,len(per))),'white');d=ImageDraw.Draw(canv)
 for i,r in enumerate(per[:5]):
  im=Image.open(safe_path(a.data,by[r['id']]['image'])).convert('RGB');im.thumbnail((500,135));canv.paste(im,(0,i*160+20))
  d.text((510,i*160+25),r['id']+'\nGT: '+str(r['reference'])+'\nOCR: '+r['prediction']+'\nRejected: '+str(r['unreadable_pred'])+'; edit='+str(r['distance']),fill='black')
 canv.save(a.out/'worst_errors.png')
 lines=['# Результаты базового метода','',f"Изображений: {metrics['n']}, читаемых: {metrics['n_readable']}, нечитаемых: {metrics['n_unreadable']}.",'']
 for k in ['digit_accuracy','reading_accuracy','cer','mean_edit_distance','unreadable_f1','coverage','selective_reading_accuracy']:lines.append(f"- {k}: {metrics[k] if metrics[k] is not None else 'не оценивается'}")
 lines+=['',metrics['definition'],'',pred.get('scope','')];(a.out/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(metrics)
if __name__=='__main__':main()
