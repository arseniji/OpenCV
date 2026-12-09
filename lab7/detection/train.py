"""Four RDD classes: baseline before target updates and fixed small fine-tuning."""
import argparse,json,hashlib,random
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=HERE/'data/rdd.yaml')
 p.add_argument('--out',type=Path,default=HERE/'runs/rdd')
 p.add_argument('--weights',type=Path,default=Path('yolo11n.pt'))
 p.add_argument('--epochs',type=int,default=6)
 p.add_argument('--device',default='cpu')
 p.add_argument('--threads',type=int,default=2)
 a=p.parse_args()
 if a.out.exists():raise FileExistsError('Use a new output directory, preserving previous initial/best checkpoints.')
 from audit import run as audit_data
 audit_data(a.data.parent,a.out.parent/(a.out.name+'_audit.json'))
 a.out.mkdir(parents=True)
 torch.set_num_threads(a.threads);torch.manual_seed(20261127);random.seed(20261127);np.random.seed(20261127)
 pretrained=YOLO(str(a.weights))
 model=YOLO('yolo11n.yaml')
 # A new four-class head is constructed before transfer. Class IDs are never
 # reinterpreted from the unrelated 80 COCO classes.
 model.model=DetectionModel(model.model.yaml,nc=4,verbose=False)
 model.model.load(pretrained.model)
 model.model.names={0:'D00',1:'D10',2:'D20',3:'D40'}
 model.model.args=dict(pretrained.model.args)
 model.model.args.update(task='detect',data=str(a.data.resolve()),imgsz=320)
 initial=a.out/'initial_4class.pt';model.save(str(initial))
 model=YOLO(str(initial))
 model.train(data=str(a.data.resolve()),epochs=a.epochs,imgsz=320,batch=8,device=a.device,
             workers=0,seed=20261127,deterministic=True,optimizer='AdamW',lr0=0.001,
             cos_lr=False,mosaic=0.0,mixup=0.0,fliplr=0.5,flipud=0.0,degrees=0.0,
             translate=0.05,scale=0.1,hsv_h=0.01,hsv_s=0.2,hsv_v=0.2,
             cache=False,amp=False,plots=True,save=True,patience=100,pretrained=False,
             project=str(a.out.resolve()),name='finetune',exist_ok=False)
 best=a.out/'finetune/weights/best.pt'
 info=dict(seed=20261127,epochs=a.epochs,imgsz=320,batch=8,initial_sha256=sha(initial),
           best_sha256=sha(best),source_weights_sha256=sha(a.weights),torch=str(torch.__version__),
           description='COCO feature transfer, newly initialized four-class target head; epoch chosen on val only.')
 (a.out/'training.json').write_text(json.dumps(info,indent=2))
 print(json.dumps(info,indent=2))
if __name__=='__main__':main()
