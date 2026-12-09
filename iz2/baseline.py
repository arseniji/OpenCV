"""Weak ready baseline: image-only display heuristic, optional rectification and OCR."""
import argparse,csv,io,json,re,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from common import HERE,CONFIG,load,save,digest,safe_path

def ordered(points):
 p=np.asarray(points,dtype=np.float32).reshape(4,2);s=p.sum(1);d=np.diff(p,axis=1).ravel()
 return np.array([p[np.argmin(s)],p[np.argmin(d)],p[np.argmax(s)],p[np.argmax(d)]],np.float32)
def localize(image):
 gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),50,150)
 joined=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(23,5)))
 contours,_=cv2.findContours(joined,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);best=None
 h,w=gray.shape
 for cont in contours:
  x,y,bw,bh=cv2.boundingRect(cont);area=bw*bh;aspect=bw/max(1,bh)
  if .025*w*h<=area<=.96*w*h and 2.0<=aspect<=12:
   score=area*(1.0-min(abs(aspect-4)/10,.7))
   if best is None or score>best[0]:
    rect=cv2.minAreaRect(cont);best=(score,ordered(cv2.boxPoints(rect)))
 if best is None:return np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32),'whole_image_fallback'
 q=best[1];q[:,0]=np.clip(q[:,0],0,w-1);q[:,1]=np.clip(q[:,1],0,h-1);return q,'image_only_contour_heuristic'
def rectify(image,quad):
 q=ordered(quad);w=int(max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3])));h=int(max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1])))
 w=max(w,8);h=max(h,8);dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
 return cv2.warpPerspective(image,cv2.getPerspectiveTransform(q,dst),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def preprocess(image):
 g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);g=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(g)
 return cv2.fastNlMeansDenoising(g,None,h=5,templateWindowSize=7,searchWindowSize=21)
def ocr(image):
 h,w=image.shape[:2];scale=max(1.0,96/h);image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_CUBIC)
 if image.ndim==2:image=cv2.copyMakeBorder(image,12,12,12,12,cv2.BORDER_CONSTANT,value=255)
 else:image=cv2.copyMakeBorder(image,12,12,12,12,cv2.BORDER_CONSTANT,value=(255,255,255))
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'ocr.png';cv2.imwrite(str(p),image)
  cmd=['tesseract',str(p),'stdout','-l','eng','--psm',str(CONFIG['tesseract']['psm']),'-c','tessedit_char_whitelist=0123456789','tsv']
  run=subprocess.run(cmd,check=True,capture_output=True,text=True)
 rows=list(csv.DictReader(io.StringIO(run.stdout),delimiter='\t'));tokens=[r for r in rows if r.get('text','').strip() and float(r.get('conf','-1'))>=0]
 raw=''.join(r['text'].strip() for r in tokens);confidence=float(np.mean([float(r['conf']) for r in tokens])) if tokens else 0.0
 return raw,confidence

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--split',default='test');p.add_argument('--variant',choices=['raw','localized','rectified','processed','enhanced'],default='enhanced');p.add_argument('--out',type=Path,required=True);p.add_argument('--registered-freeze-sha256');a=p.parse_args()
 manifest=load(a.data/'manifest.json');yamaton=manifest['protocol']=='yamaton-microreserve-v1';reserve=yamaton or manifest.get('technical_reserve',False)
 if a.split=='test' and not reserve:
  if not a.registered_freeze_sha256:raise ValueError('Register freeze.json before official test; pass --registered-freeze-sha256')
  from freeze import verify
  verify(a.registered_freeze_sha256,a.data)
 rows=[r for r in manifest['records'] if r['split']==a.split]
 if not rows:raise ValueError('No images in requested fixed part')
 if a.out.exists():raise FileExistsError('Keep prior outputs; use new --out')
 expected=CONFIG['reserve']['expected_length'] if yamaton else manifest['expected_length'];pred=[]
 for r in rows:
  image=cv2.imread(str(safe_path(a.data,r['image'])))
  if image is None:raise ValueError('Unreadable file '+r['id'])
  quad,loc=localize(image);roi=image
  if a.variant in ['localized','processed']:
   x,y,w,h=cv2.boundingRect(quad);roi=image[y:y+h,x:x+w]
  elif a.variant in ['rectified','enhanced']:roi=rectify(image,quad)
  if a.variant in ['processed','enhanced']:roi=preprocess(roi)
  raw,conf=ocr(roi);text=''.join(re.findall('[0-9]',raw))
  # Source documents one fixed printed zero; it is excluded from six rolling-digit task.
  if yamaton and len(text)==7 and text.endswith('0'):text=text[:-1]
  reject=(len(text)!=expected if expected is not None else not(1<=len(text)<=12)) or conf<CONFIG['tesseract']['minimum_confidence']
  pred.append(dict(id=r['id'],text=text,unreadable=reject,confidence=conf,raw_ocr=raw,quad=quad.astype(float).tolist(),localizer=loc))
  print(r['id'],text,round(conf,2),reject,flush=True)
 save(a.out,dict(variant=a.variant,split=a.split,manifest_sha256=digest(a.data/'manifest.json'),configuration_sha256=digest(HERE/'config.json'),baseline_source_sha256=digest(HERE/'baseline.py'),tesseract_version=subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0],predictions=pred,scope='already-cropped one-device recognition microreserve; no localization accuracy claims' if yamaton else 'provisional Commons full-scene technical smoke; one unreadable case does not validate F1 target' if reserve else 'image-only predicted ROI; no ground-truth corner input'))
if __name__=='__main__':main()
