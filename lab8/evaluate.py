"""Evaluate saved answers without rerunning models; human reviews remain explicitly separate."""
import argparse,csv
from pathlib import Path
import numpy as np
from PIL import Image
from common import HERE,read,write,sha,norm,distance,iou
from audit import run as audit_data

def row_metrics(task,pred):
 truth=norm(task["ocr_text"]);answer=norm(pred.get("ocr",""))
 word_gt=task.get("word_bboxes_xyxy",[task["word_bbox_xyxy"]])
 word=pred.get("word_grounding",[]);obj=pred.get("object_grounding",[])
 wi=max((iou(word[0],box) for box in word_gt),default=0.) if word else 0.
 supported=pred.get("object_grounding_status")!="not_supported_by_text_only_rules"
 oi=(iou(obj[0],task["object_bbox_xyxy"]) if obj else 0.) if supported else None
 # Detection+recognition diagnostic uses geometry only to assign the target region.
 has_regions="regions" in pred
 regs=pred.get("regions",[])
 best=max(regs,key=lambda r:iou(r["bbox"],task["word_bbox_xyxy"]),default=None)
 matched=best is not None and iou(best["bbox"],task["word_bbox_xyxy"])>=.5
 detected_text=norm(best["text"]) if matched else ""
 return dict(image_id=task["image_id"],split=task["split"],target_role=task.get("target_role","scene_text"),
   ocr_truth=task["ocr_text"],ocr_prediction=pred.get("ocr",""),ocr_edits=distance(truth,answer),ocr_chars=len(truth),ocr_exact=int(truth==answer),
   vqa_truth=" / ".join(task["answers"]),vqa_prediction=pred.get("vqa",""),
   vqa_exact=int(norm(pred.get("vqa","")) in [norm(a) for a in task["answers"]]),
   word_iou=wi,word_success_05=int(wi>=.5),word_outputs=len(word),
   object_iou=oi,object_success_05=int(oi>=.5) if oi is not None else None,object_outputs=len(obj),
   detected_target=int(matched) if has_regions else None,detected_target_prediction=detected_text if has_regions else None,
   detected_target_edits=distance(truth,detected_text) if has_regions else None,detected_target_chars=len(truth) if has_regions else 0,
   detected_target_exact=int(truth==detected_text) if has_regions else None)
def summarize(rows):
 n=len(rows);chars=sum(r["ocr_chars"] for r in rows)
 detected=[r for r in rows if r["detected_target"] is not None];dc=sum(r["detected_target_chars"] for r in detected)
 return {"n":n,"oracle_word_crop_CER":sum(r["ocr_edits"] for r in rows)/chars if chars else None,
 "oracle_word_crop_exact":sum(r["ocr_exact"] for r in rows)/n if n else None,
 "vqa_exact":sum(r["vqa_exact"] for r in rows)/n if n else None,
 "word_grounding_mean_top1_iou":float(np.mean([r["word_iou"] for r in rows])) if n else None,
 "word_grounding_success_05":sum(r["word_success_05"] for r in rows)/n if n else None,
 "object_grounding_mean_top1_iou":float(np.mean([r["object_iou"] for r in rows if r["object_iou"] is not None])) if any(r["object_iou"] is not None for r in rows) else None,
 "object_grounding_success_05":sum(r["object_success_05"] for r in rows if r["object_success_05"] is not None)/sum(r["object_success_05"] is not None for r in rows) if any(r["object_success_05"] is not None for r in rows) else None,
 "object_grounding_output_coverage":sum(r["object_outputs"]>0 for r in rows)/n if n else None,
 "detected_target_recall_05":sum(r["detected_target"] for r in detected)/len(detected) if detected else None,
 "detected_target_CER":sum(r["detected_target_edits"] for r in detected)/dc if dc else None,
 "detected_target_exact":sum(r["detected_target_exact"] for r in detected)/len(detected) if detected else None,
 "ocr_edits":sum(r["ocr_edits"] for r in rows),"ocr_reference_characters":chars}
def csv_write(path,rows,fields=None):
 with path.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def reviews(response_path,claims_path,ids):
 result={"available":False,"reviewed_responses":0,"expected_responses":len(ids)*3,"review_coverage":0.,"unsupported_claim_rate":None}
 if response_path is None and claims_path is None:return result
 if response_path is None:raise ValueError("Claims require response reviews recording complete enumeration")
 with response_path.open(encoding="utf-8-sig",newline="") as f:responses=list(csv.DictReader(f))
 complete={};seen=set()
 for row in responses:
  key=(row["image_id"],row["mode"])
  if key[0] not in ids or key[1] not in ("caption","vqa","ocr"):raise ValueError("Unexpected review ID/mode")
  if key in seen:raise ValueError("Duplicate response review")
  seen.add(key)
  if row["correct"] not in ("","0","1") or row["review_complete"] not in ("","0","1"):raise ValueError("Review fields must be0/1/blank")
  if row["review_complete"]=="1":
   if row["correct"] not in ("0","1"):raise ValueError("Completed response requires correctness0/1, including refusals/empty")
   if row["response_type"] not in ("claims","refusal","empty"):raise ValueError("Completed review requires response_type")
   complete[key]=row
 claims=[];seen=set()
 if claims_path is not None:
  with claims_path.open(encoding="utf-8-sig",newline="") as f:allclaims=list(csv.DictReader(f))
  for row in allclaims:
   if not row["claim"].strip() and not row["support_label"].strip():continue
   key=(row["image_id"],row["mode"]);ckey=key+(row["claim_id"],)
   if key[0] not in ids or key[1] not in ("caption","vqa","ocr"):raise ValueError("Unexpected claim ID/mode")
   if ckey in seen:raise ValueError("Duplicate atomic claim_id")
   seen.add(ckey)
   if not row["claim"].strip() or not row["claim_id"].strip():raise ValueError("Atomic claim text/id required")
   if row["support_label"] not in ("supported","unsupported","uncertain"):raise ValueError("Invalid atomic claim support label")
   if not row["evidence"].strip():raise ValueError("Give pixel/crop evidence for each claim")
   if key in complete:
    if complete[key]["response_type"]!="claims":raise ValueError("Refusal/empty response cannot contain factual claims")
    claims.append(row)
 for key,row in complete.items():
  if row["response_type"]=="claims" and not any((c["image_id"],c["mode"])==key for c in claims):raise ValueError("Completed response needs all enumerated atomic claims")
 counts={k:sum(r["support_label"]==k for r in claims) for k in ("supported","unsupported","uncertain")};denom=counts["supported"]+counts["unsupported"]
 result.update(available=True,reviewed_responses=len(complete),review_coverage=len(complete)/(len(ids)*3),atomic_claim_counts=counts,
  unsupported_claim_rate=counts["unsupported"]/denom if denom else None,
  refusals=sum(r["response_type"]=="refusal" for r in complete.values()),empty=sum(r["response_type"]=="empty" for r in complete.values()),
  note="H counts atomic claims only from completely reviewed responses; uncertain excluded. Refusals/empty are separate, never counted as correct by default.")
 mode_stats={}
 for mode in ("caption","vqa","ocr"):
  mode_responses={k:v for k,v in complete.items() if k[1]==mode};mc=[r for r in claims if r["mode"]==mode]
  cc={k:sum(r["support_label"]==k for r in mc) for k in ("supported","unsupported","uncertain")};den=cc["supported"]+cc["unsupported"]
  judged=[r for r in mode_responses.values() if r["correct"] in ("0","1")]
  mode_stats[mode]={"reviewed_responses":len(mode_responses),"expected_responses":len(ids),"review_coverage":len(mode_responses)/len(ids),
   "correct_among_judged":sum(int(r["correct"]) for r in judged)/len(judged) if judged else None,"judged_correctness_n":len(judged),
   "atomic_claim_counts":cc,"unsupported_claim_rate":cc["unsupported"]/den if den else None,
   "refusals":sum(r["response_type"]=="refusal" for r in mode_responses.values()),"empty":sum(r["response_type"]=="empty" for r in mode_responses.values())}
 result["by_mode"]=mode_stats
 return result
def error_plot(data,tasks,rows,out):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 plt.rcParams["font.family"]=["Times New Roman","DejaVu Serif"]
 worst=sorted(rows,key=lambda r:(-r["ocr_edits"]/max(1,r["ocr_chars"]),r["image_id"]))[:6]
 fig,axes=plt.subplots(2,3,figsize=(10.5,6.3))
 for ax in axes.ravel():ax.axis("off")
 for ax,row in zip(axes.ravel(),worst):
  task=tasks[row["image_id"]];im=Image.open(data/"images"/(row["image_id"]+".jpg")).convert("RGB")
  ax.imshow(im.crop(task["word_bbox_xyxy"]));ax.axis("off")
  pred=row["ocr_prediction"].replace("\n"," ") or "[пусто]"
  ax.set_title(f"{row['image_id'][:8]}\nэталон: {row['ocr_truth']}\nответ: {pred[:24]}",fontsize=14)
 fig.suptitle("Ошибки распознавания по эталонным кропам, не по найденным рамкам",fontsize=16)
 fig.tight_layout();fig.savefig(out/"worst_ocr.png",dpi=160);plt.close(fig)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=HERE/"data")
 p.add_argument("--predictions",type=Path,required=True);p.add_argument("--part",choices=["dev","test","all"],default="test")
 p.add_argument("--out",type=Path,required=True);p.add_argument("--reviews",type=Path);p.add_argument("--claims",type=Path);a=p.parse_args()
 audit=audit_data(a.data);saved=read(a.predictions)
 if saved["config_sha256"]!=sha(HERE/"config.json"):raise ValueError("Configuration changed since inference")
 if saved["gold_sha256"]!=sha(a.data/"gold.json") or saved["manifest_sha256"]!=audit["manifest_sha256"]:raise ValueError("Predictions and gold/data differ")
 tasks={r["image_id"]:r for r in read(a.data/"gold.json")["tasks"]}
 expected={i for i,t in tasks.items() if a.part=="all" or t["split"]==a.part}
 pred={r["image_id"]:r for r in saved["records"]}
 if len(pred)!=len(saved["records"]) or not expected<=pred.keys():raise ValueError("Missing/duplicate predictions; rerun missing modes")
 a.out.mkdir(parents=True,exist_ok=False)
 rows=[row_metrics(tasks[i],pred[i]) for i in sorted(expected)]
 csv_write(a.out/"per_image.csv",rows);result=summarize(rows)
 result.update(model=saved["model"],part=a.part,predictions_sha256=sha(a.predictions),gold_sha256=sha(a.data/"gold.json"),
   human_review=reviews(a.reviews,a.claims,expected),
   warning="OCRcrop metrics use author word boxes. Physical object boxes are teacher annotations. Caption correctness/unsupported claims require human review; no missing judgment is treated as correct.")
 write(a.out/"metrics.json",result)
 blank=[dict(image_id=i,mode=mode,output=pred[i].get("ocr_full" if mode=="ocr" else mode,""),correct="",review_complete="",response_type="",notes="") for i in sorted(expected) for mode in ("caption","vqa","ocr")]
 csv_write(a.out/"review_template.csv",blank)
 claims=[dict(image_id=i,mode=mode,claim_id="1",claim="",support_label="",evidence="") for i in sorted(expected) for mode in ("caption","vqa","ocr")]
 csv_write(a.out/"claims_template.csv",claims)
 error_plot(a.data,tasks,rows,a.out)
 print(result)
if __name__=="__main__":main()
