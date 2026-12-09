"""Evaluate fixed detections and save automatic per-image errors with original pixels."""
import argparse,hashlib,json,csv
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class
from ultralytics.models.yolo.detect.val import DetectionValidator
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
CLASSES=['D00','D10','D20','D40']

def iou(a,b):
 a=np.asarray(a,dtype=np.float32).reshape(-1,4);b=np.asarray(b,dtype=np.float32).reshape(-1,4)
 if not len(a) or not len(b):return np.zeros((len(a),len(b)))
 lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:]);inter=np.prod(np.maximum(hi-lo,0),axis=2)
 aa=np.prod(np.maximum(a[:,2:]-a[:,:2],0),axis=1);bb=np.prod(np.maximum(b[:,2:]-b[:,:2],0),axis=1)
 return inter/(aa[:,None]+bb[None,:]-inter+1e-7)

def matches(gt,pred,threshold=.5):
 # Pinned Ultralytics8.3.231 matching order: descending IoU, unique
 # prediction index, then unique target index. This differs from global greedy.
 mat=iou([b[1:] for b in gt],[b[:4] for b in pred])
 if not len(gt) or not len(pred):return []
 correct=np.asarray([g[0] for g in gt])[:,None]==np.asarray([p[5] for p in pred])[None,:]
 mat=mat*correct
 idx=np.array(np.nonzero(mat>=threshold)).T
 if not len(idx):return []
 if len(idx)>1:
  idx=idx[mat[idx[:,0],idx[:,1]].argsort()[::-1]]
  idx=idx[np.unique(idx[:,1],return_index=True)[1]]
  idx=idx[np.unique(idx[:,0],return_index=True)[1]]
 return [(int(g),int(p),float(mat[g,p])) for g,p in idx]

def summarize(records):
 tp=[];conf=[];predcls=[];targetcls=[]
 for r in records:
  gt=r.get('eval_gt',r['gt']);pred=r.get('eval_predictions',r['predictions']);correct=np.zeros((len(pred),10),dtype=bool)
  for j,t in enumerate(torch.linspace(.5,.95,10).tolist()):
   for _,p,_ in matches(gt,pred,t):correct[p,j]=True
  tp.append(correct);conf.extend(p[4] for p in pred);predcls.extend(p[5] for p in pred);targetcls.extend(g[0] for g in gt)
 tp=np.concatenate(tp,axis=0) if tp else np.zeros((0,10),dtype=bool)
 if not len(conf):return {'mAP50':0.0,'mAP50_95':0.0,'classes':[{ 'class':c,'n':targetcls.count(i),'AP50':0.0,'AP50_95':0.0} for i,c in enumerate(CLASSES)]}
 stats=ap_per_class(tp,np.asarray(conf),np.asarray(predcls),np.asarray(targetcls),plot=False)
 ap=stats[5];ci=stats[6].astype(int)
 vals=[]
 for i,c in enumerate(CLASSES):
  ids=np.where(ci==i)[0];row=ap[ids[0]] if len(ids) else np.zeros(10)
  vals.append({'class':c,'n':targetcls.count(i),'AP50':float(row[0]),'AP50_95':float(row.mean())})
 return {'mAP50':float(ap[:,0].mean()),'mAP50_95':float(ap.mean()),'classes':vals}

def plot_frame(root,row,out,conf=.10,title=None):
 image=Image.open(root/'images'/row['split']/(row['id']+'.jpg')).convert('RGB')
 from matplotlib.font_manager import findfont
 font_path=findfont('DejaVu Sans')
 im=image.copy();draw=ImageDraw.Draw(im);font=ImageFont.truetype(font_path,18)
 for cls,*box in row['gt']:
  draw.rectangle(box,outline='#21D5A7',width=4);draw.text((box[0]+2,max(0,box[1]-21)),CLASSES[int(cls)]+' GT',fill='#054E3B',font=font,stroke_width=1,stroke_fill='white')
 for x0,y0,x1,y1,score,cls in row['predictions']:
  if score<conf:continue
  draw.rectangle((x0,y0,x1,y1),outline='#D32F2F',width=3);draw.text((x0+2,min(im.height-24,y1+2)),f'{CLASSES[int(cls)]} {score:.2f}',fill='#A30D0D',font=font,stroke_width=1,stroke_fill='white')
 if title:
  panel=Image.new('RGB',(im.width,im.height+62),'white');panel.paste(im,(0,62));d=ImageDraw.Draw(panel);d.text((12,9),title,font=ImageFont.truetype(font_path,21),fill='black');d.text((12,36),'GT: зелёный, ответ: красный; conf ≥ '+str(conf),font=ImageFont.truetype(font_path,16),fill='#444444');im=panel
 im.save(out)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--weights',type=Path)
 p.add_argument('--predictions',type=Path,help='Recompute metrics from saved predictions, without model inference.')
 p.add_argument('--part',choices=['val','test'],default='val');p.add_argument('--out',type=Path,required=True)
 p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--conf',type=float,default=.10)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
 manifest=json.loads((a.data/'manifest.json').read_text());rows=[r for r in manifest['records'] if r['split']==a.part]
 if a.predictions:
  saved=json.loads(a.predictions.read_text());results=saved['records']
  if [r['id'] for r in results]!=[r['id'] for r in rows]:raise ValueError('Prediction IDs differ from fixed split')
  for r,s in zip(results,rows):
   if r['gt']!=s['boxes']:raise ValueError('Changed ground truth in predictions')
  builtin=None
 else:
  if a.weights is None:raise ValueError('Supply --weights or --predictions')
  model=YOLO(str(a.weights))
  if list(model.names.values())!=CLASSES:raise ValueError('Model must use the four RDD classes, not COCO classes')
  recorded=[];row_byid={r['id']:r for r in rows}
  class Recorder(DetectionValidator):
   def update_metrics(self,preds,batch):
    for si,pred in enumerate(preds):
     pbatch=self._prepare_batch(si,batch);scaled=self.scale_preds(pred,pbatch)
     sample=Path(pbatch['im_file']).stem;r=row_byid[sample]
     native=torch.cat([pred['bboxes'],pred['conf'][:,None],pred['cls'][:,None]],dim=1).cpu().numpy().astype(float).tolist()
     native_gt=torch.cat([pbatch['cls'][:,None],pbatch['bboxes']],dim=1).cpu().numpy().astype(float).tolist()
     boxes=torch.cat([scaled['bboxes'],scaled['conf'][:,None],scaled['cls'][:,None]],dim=1).cpu().numpy().astype(float).tolist()
     recorded.append({'id':sample,'split':a.part,'gt':r['boxes'],'predictions':boxes,'eval_gt':native_gt,'eval_predictions':native,'eval_coordinates':'validator model-input pixels after resize and padding'})
    return super().update_metrics(preds,batch)
  metrics=model.val(validator=Recorder,data=str((a.data/'rdd.yaml').resolve()),split=a.part,imgsz=320,batch=8,device=a.device,workers=0,
                    conf=.001,iou=.7,max_det=300,plots=False,save_json=False,verbose=False,project=str(a.out),name='validator')
  builtin={'mAP50':float(metrics.box.map50),'mAP50_95':float(metrics.box.map)}
  native_ap=metrics.box.all_ap;native_ci=metrics.box.ap_class_index
  native_classes=[{'class':CLASSES[int(ci)],'n':sum(int(g[0])==int(ci) for r in rows for g in r['boxes']),'AP50':float(native_ap[j,0]),'AP50_95':float(native_ap[j].mean())} for j,ci in enumerate(native_ci)]
  byid={r['id']:r for r in recorded};results=[byid[r['id']] for r in rows]
  (a.out/'predictions.json').write_text(json.dumps({'records':results,'weights_sha256':hashlib.sha256(a.weights.read_bytes()).hexdigest(),'part':a.part,'prediction_conf':.001,'nms_iou':.7,'multi_label':True,'canonical_metrics':builtin,'canonical_classes':native_classes},ensure_ascii=False))
 summary=summarize(results)
 if builtin:
  summary['ultralytics_validator']=builtin
  # Save the validator outputs themselves, including multi-label NMS.
  # Reconstruct AP from those same detections in the exact validator float32 coordinates.
  summary['reconstruction_difference']={k:summary[k]-builtin[k] for k in builtin}
  summary['reconstructed_AP']={k:summary[k] for k in builtin}
  summary.update(builtin)
  summary['classes']=native_classes
 if a.predictions and 'canonical_metrics' in saved:
  summary['reconstructed_AP']={k:summary[k] for k in saved['canonical_metrics']}
  summary['reconstruction_difference']={k:summary[k]-saved['canonical_metrics'][k] for k in saved['canonical_metrics']}
  summary.update(saved['canonical_metrics']);summary['classes']=saved['canonical_classes']
 perimage=[]
 for r in results:
  selected=[b for b in r['predictions'] if b[4]>=a.conf];mat=matches(r['gt'],selected,.5)
  tp=len(mat);fp=len(selected)-tp;fn=len(r['gt'])-tp
  small=[i for i,g in enumerate(r['gt']) if (g[3]-g[1])*(g[4]-g[2])/(next(v['width']*v['height'] for v in rows if v['id']==r['id']))<.01]
  matched={g for g,_,_ in mat}
  perimage.append({'id':r['id'],'TP':tp,'FP':fp,'FN':fn,'errors':fp+fn,'n_gt':len(r['gt']),'small_gt':len(small),'small_TP':sum(i in matched for i in small)})
 perimage.sort(key=lambda r:(-r['errors'],-r['FN'],r['id']))
 summary.update(part=a.part,images=len(results),boxes=sum(len(r['gt']) for r in results),operating_conf=a.conf,operating_iou=.5,
                TP=sum(r['TP'] for r in perimage),FP=sum(r['FP'] for r in perimage),FN=sum(r['FN'] for r in perimage),
                small_gt=sum(r['small_gt'] for r in perimage),small_TP=sum(r['small_TP'] for r in perimage),
                definition='Pinned Ultralytics8.3.231 validator outputs (multi_label=True) at conf0.001, NMS IoU0.70, max_det300; matching unique-prediction then unique-target and101-point AP integration. mAP four present classes, IoU0.50:0.05:0.95. Operating errors at conf0.10/IoU0.50.')
 (a.out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 with (a.out/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(perimage[0]));w.writeheader();w.writerows(perimage)
 byid={r['id']:r for r in results}
 for i,row in enumerate(perimage[:6],1):plot_frame(a.data,byid[row['id']],a.out/f'worst_{i}.jpg',a.conf,f"{row['id']}: FN={row['FN']}, FP={row['FP']}")
 fig,ax=plt.subplots(figsize=(7.6,4.3));x=np.arange(4);ax.bar(x-.18,[r['AP50'] for r in summary['classes']],width=.36,label='AP50',color='#669999');ax.bar(x+.18,[r['AP50_95'] for r in summary['classes']],width=.36,label='AP50–95',color='#330066');ax.set_xticks(x,CLASSES);ax.set_ylim(0,1);ax.set_ylabel('Доля');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(a.out/'per_class.png',dpi=160);plt.close(fig)
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
