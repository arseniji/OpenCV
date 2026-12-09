"""Run the fixed no-fine-tuning PaliGemma2 MIX experiment after the user accepts Gemma terms."""
import argparse,os,time
from pathlib import Path
from PIL import Image
from common import HERE,read,write,sha,parse_locations
from audit import run as audit_data

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=HERE/"data")
 p.add_argument("--out",type=Path,default=HERE/"results/paligemma_predictions.json")
 p.add_argument("--part",choices=["dev","test","all"],default="dev");p.add_argument("--model-id",default=None)
 p.add_argument("--registered-protocol-sha256",help="For test, register audit protocol digest covering config, gold and manifest")
 a=p.parse_args()
 if a.out.exists():raise FileExistsError("Use a new output path")
 audit=audit_data(a.data);cfg=read(HERE/"config.json")
 if a.part in ("test","all") and a.registered_protocol_sha256!=audit["protocol_registration_sha256"]:raise ValueError("Register audit protocol SHA256 covering config, gold and manifest before the final test.")
 import torch,transformers
 from transformers import AutoProcessor,PaliGemmaForConditionalGeneration
 model_id=a.model_id or cfg["model_id"]
 if a.model_id and a.model_id!=cfg["model_id"]:raise ValueError("Edit and register config on dev before choosing another checkpoint.")
 device="cuda" if torch.cuda.is_available() else "cpu";dtype=torch.float16 if device=="cuda" else torch.float32
 token=os.environ.get("HF_TOKEN") or None # Colab login may instead use the user's local HF cache.
 try:
  processor=AutoProcessor.from_pretrained(model_id,token=token)
  model=PaliGemmaForConditionalGeneration.from_pretrained(model_id,torch_dtype=dtype,token=token).to(device).eval()
 except Exception as error:
  raise RuntimeError("Official checkpoint unavailable. Accept Gemma conditions on itsHF modelpage, then login inColab. Do not use an unreviewed mirror. No predictions were generated.") from error
 def generate(image,prompt,locations=False):
  inputs=processor(images=image,text=prompt,return_tensors="pt").to(device)
  if "pixel_values" in inputs:inputs["pixel_values"]=inputs["pixel_values"].to(dtype)
  n=inputs["input_ids"].shape[-1]
  with torch.inference_mode():ids=model.generate(**inputs,max_new_tokens=cfg["max_new_tokens"],do_sample=False)[0][n:]
  # Do not discard <locNNNN> tokens when decoding grounding.
  answer=processor.decode(ids,skip_special_tokens=not locations)
  if locations:
   for special in ("<bos>","<eos>","<pad>"):answer=answer.replace(special,"")
  return answer.strip()
 records=[];start=time.perf_counter()
 for task in read(a.data/"gold.json")["tasks"]:
  if a.part!="all" and task["split"]!=a.part:continue
  image=Image.open(a.data/"images"/(task["image_id"]+".jpg")).convert("RGB");w,h=image.size
  caption=generate(image,cfg["caption_prompt"])
  vqa=generate(image,cfg["vqa_prefix"]+task["question"])
  ocr_full=generate(image,cfg["ocr_prompt"])
  ocr=generate(image.crop(task["word_bbox_xyxy"]),cfg["ocr_prompt"])
  word=generate(image,cfg["grounding_prefix"]+task["word_query"],True)
  obj=generate(image,cfg["grounding_prefix"]+task["object_query"],True)
  records.append({"image_id":task["image_id"],"split":task["split"],"caption":caption,"vqa":vqa,"ocr":ocr,"ocr_full":ocr_full,
    "word_grounding":parse_locations(word,w,h),"object_grounding":parse_locations(obj,w,h),
    "word_grounding_raw":word,"object_grounding_raw":obj,"ocr_input":"author-provided word crop; recognition-only diagnostic"})
  print(task["image_id"],"completed",flush=True)
 write(a.out,{"model":model_id,"model_revision":getattr(model.config,"_commit_hash",None),"transformers":transformers.__version__,
   "torch":str(torch.__version__),"device":device,"dtype":str(dtype),"config_sha256":sha(HERE/"config.json"),
   "gold_sha256":sha(a.data/"gold.json"),"manifest_sha256":audit["manifest_sha256"],
   "protocol_registration_sha256":audit["protocol_registration_sha256"],"elapsed_seconds":time.perf_counter()-start,"records":records})
if __name__=="__main__":main()
