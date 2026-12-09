"""Separate PP-OCRv3 text detector, Tesseract recognizer and fixed, weak textual rules."""
import argparse,subprocess,tempfile,urllib.request,shutil,re,time
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
from common import HERE,read,write,sha,norm,distance
from audit import run as audit_data

MODEL_URL="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx"
def recognize(image,tesseract):
 if image.size[0]<2 or image.size[1]<2:return ""
 # Fixed x2 upscaling is applied equally to all recognition crops.
 image=image.convert("RGB");image=image.resize((max(8,image.width*2),max(8,image.height*2)))
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/"crop.png";image.save(p)
  result=subprocess.run([tesseract,str(p),"stdout","--oem","1","--psm","7","-l","eng"],capture_output=True,encoding="utf-8",check=True)
 return result.stdout.strip()
def rectify(image,quad):
 quad=np.asarray(quad,dtype=np.float32);sm=quad.sum(1);df=np.diff(quad,axis=1).ravel()
 points=np.array([quad[np.argmin(sm)],quad[np.argmin(df)],quad[np.argmax(sm)],quad[np.argmax(df)]],np.float32)
 tl,tr,br,bl=points
 w=max(2,int(max(np.linalg.norm(br-bl),np.linalg.norm(tr-tl))))
 h=max(2,int(max(np.linalg.norm(tr-br),np.linalg.norm(tl-bl))))
 if w*h>image.shape[0]*image.shape[1]*2:return None
 mat=cv.getPerspectiveTransform(points,np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32))
 return cv.warpPerspective(image,mat,(w,h),borderMode=cv.BORDER_REPLICATE)
def build_detector(path,config):
 model=cv.dnn_TextDetectionModel_DB(cv.dnn.readNet(str(path)))
 model.setBinaryThreshold(config["binary_threshold"]);model.setPolygonThreshold(config["polygon_threshold"])
 model.setUnclipRatio(config["unclip_ratio"]);model.setMaxCandidates(200)
 model.setInputSize((config["input_side"],config["input_side"]))
 model.setInputMean((123.675,116.28,103.53))
 model.setInputScale(1.0/255.0/np.array([.229,.224,.225]))
 return model
def rule_answer(question,regions,width,height):
 if not regions:return ""
 q=question.casefold()
 candidates=[r for r in regions if len(norm(r["text"]))>=3]
 if not candidates:return ""
 if "lower right" in q:candidates=[r for r in candidates if (r["bbox"][0]+r["bbox"][2])/(2*width)>.65 and (r["bbox"][1]+r["bbox"][3])/(2*height)>.5] or candidates
 if "near the bottom" in q:candidates=[r for r in candidates if (r["bbox"][1]+r["bbox"][3])/(2*height)>.6] or candidates
 # Rules use only detected text and the incoming question, never the answer key.
 tokens=[]
 for r in sorted(regions,key=lambda r:(r["bbox"][1],r["bbox"][0])):tokens+=r["text"].split()
 normalized=[norm(t) for t in tokens]
 before=re.search(r"before ([A-Za-z]+)",question)
 follows=re.search(r"follows ([A-Za-z]+)",question)
 if before:
  anchor=norm(before.group(1))
  for i,t in enumerate(normalized):
   if t==anchor and i:return tokens[i-1]
 if follows:
  anchor=norm(follows.group(1))
  for i,t in enumerate(normalized):
   if t==anchor and i+1<len(tokens):return tokens[i+1]
 return max(candidates,key=lambda r:(r["bbox"][2]-r["bbox"][0])*(r["bbox"][3]-r["bbox"][1]))["text"]
def word_grounding(query,regions):
 target=norm(query.removeprefix("word "))
 scored=[]
 for r in regions:
  t=norm(r["text"]);score=distance(target,t)/max(1,len(target),len(t))
  if score<=.5:scored.append((score,-r["confidence"],r["bbox"]))
 return [min(scored,key=lambda a:a[:2])[2]] if scored else []
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=HERE/"data")
 p.add_argument("--out",type=Path,default=HERE/"results/ocr_predictions.json");p.add_argument("--part",choices=["dev","test","all"],default="all")
 p.add_argument("--model",type=Path,default=HERE/"models/ppocr_det.onnx");p.add_argument("--tesseract",default="tesseract");a=p.parse_args()
 if a.out.exists():raise FileExistsError("Choose a new output, preserving previous runs")
 if not shutil.which(a.tesseract):raise RuntimeError("Install Tesseract and its English language data, seeREADME")
 audit=audit_data(a.data);config=read(HERE/"config.json");gold=read(a.data/"gold.json")
 if not a.model.exists():
  a.model.parent.mkdir(parents=True,exist_ok=True);urllib.request.urlretrieve(MODEL_URL,a.model)
 expected=config.get("detector_sha256")
 if expected and sha(a.model)!=expected:raise ValueError("Changed detector weights")
 cv.setNumThreads(2);detector=build_detector(a.model,config["detector"])
 predictions=[];start=time.perf_counter()
 for task in gold["tasks"]:
  if a.part!="all" and task["split"]!=a.part:continue
  image=Image.open(a.data/"images"/(task["image_id"]+".jpg")).convert("RGB")
  rgb=np.asarray(image);w,h=image.size;side=config["detector"]["input_side"]
  resized=cv.resize(cv.cvtColor(rgb,cv.COLOR_RGB2BGR),(side,side)) # Official PP-OCRv3 wrapper consumes BGR 736x736.
  quads,confidence=detector.detect(resized);regions=[]
  for quad,conf in zip(quads,confidence):
   quad=np.asarray(quad,dtype=np.float32)*np.array([w/side,h/side],np.float32)
   cropped=rectify(rgb,quad)
   if cropped is None:continue
   text=recognize(Image.fromarray(cropped),a.tesseract)
   bbox=[float(quad[:,0].min()),float(quad[:,1].min()),float(quad[:,0].max()),float(quad[:,1].max())]
   regions.append({"bbox":bbox,"polygon":quad.tolist(),"confidence":float(conf),"text":text})
  crop=image.crop(tuple(task["word_bbox_xyxy"]))
  recognized=recognize(crop,a.tesseract)
  answer=rule_answer(task["question"],regions,w,h)
  words=[r["text"] for r in sorted(regions,key=lambda r:(r["bbox"][1],r["bbox"][0])) if norm(r["text"])]
  predictions.append({"image_id":task["image_id"],"split":task["split"],"caption":"Visible text: "+ "; ".join(words[:5]) if words else "No readable text was detected.",
    "vqa":answer,"ocr":recognized,"ocr_full":"\n".join(words),"word_grounding":word_grounding(task["word_query"],regions),
    "object_grounding":[],"object_grounding_status":"not_supported_by_text_only_rules","regions":regions,
    "ocr_input":"author-provided word crop; recognition-only diagnostic, not full textspotting"})
  print(task["image_id"],"regions",len(regions),"crop",repr(recognized),"answer",repr(answer),flush=True)
 version=subprocess.run([a.tesseract,"--version"],capture_output=True,text=True).stdout.splitlines()[0]
 write(a.out,{"model":"PP-OCRv3 detector + Tesseract LSTM eng + frozen rules","model_sha256":sha(a.model),
  "config_sha256":sha(HERE/"config.json"),"gold_sha256":sha(a.data/"gold.json"),"manifest_sha256":audit["manifest_sha256"],
  "elapsed_seconds":time.perf_counter()-start,"tesseract":version,"opencv":cv.__version__,"records":predictions})
if __name__=="__main__":main()
