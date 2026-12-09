"""Check actual image bytes, joined dataset identity and near-copy leakage."""
import argparse,hashlib,json
from pathlib import Path
from itertools import combinations
from PIL import Image
from common import HERE,read,write,sha,rgb_sha,phash,dhash

def run(data):
 m=read(data/"manifest.json");gold=read(data/"gold.json");rows=m["records"];config=read(HERE/"config.json")
 assert len(rows)==20 and len({r["image_id"] for r in rows})==20,"Twenty unique source IDs required"
 assert {part:sum(r["split"]==part for r in rows) for part in ("dev","test")}=={"dev":8,"test":12}
 if sha(data/"gold.json")!=m["gold_sha256"] or sha(HERE/"gold.json")!=m["gold_sha256"]:raise ValueError("Task gold changed")
 ids={r["image_id"] for r in rows}
 if len(gold["tasks"])!=20 or len({t["image_id"] for t in gold["tasks"]})!=20:raise ValueError("Gold needs20 unique task IDs")
 splits={r["image_id"]:r["split"] for r in rows}
 if any(splits.get(t["image_id"])!=t["split"] for t in gold["tasks"]):raise ValueError("Gold/manifest split mismatch")
 if ids!={r["image_id"] for r in gold["tasks"]}:raise ValueError("Gold/image ID mismatch")
 expected={r["image_id"]+".jpg" for r in rows}
 found={p.relative_to(data/"images").as_posix() for p in (data/"images").rglob("*") if p.is_file()}
 if found!=expected:raise ValueError("Unexpected or missing image files, including nested copies")
 for row in rows:
  p=data/"images"/(row["image_id"]+".jpg")
  if sha(p)!=row["sha256"]:raise ValueError("Original byte hash differs")
  with Image.open(p) as im:
   if rgb_sha(im)!=row["rgb_sha256"] or str(phash(im))!=row["phash"] or str(dhash(im))!=row["dhash"]:raise ValueError("Decoded hash differs")
   if list(im.size)!=[row["image_meta"]["width"],row["image_meta"]["height"]]:raise ValueError("Geometry differs")
  if row["textcaps"]["image_id"]!=row["image_id"] or row["image_meta"]["id"]!=row["image_id"]:raise ValueError("Cross-dataset join mismatch")
 pairs=0;issues=[]
 for a,b in combinations(rows,2):
  if a["split"]==b["split"]:continue
  pairs+=1
  near=min((int(a[k])^int(b[k])).bit_count() for k in ("phash","dhash"))
  if a["rgb_sha256"]==b["rgb_sha256"] or a["sha256"]==b["sha256"] or near<=config["near_duplicate_hamming"]:
   issues.append({"a":a["image_id"],"b":b["image_id"],"min_hamming":near})
 if issues:raise ValueError({"cross_split_suspects":issues})
 registration=hashlib.sha256(json.dumps({"config":sha(HERE/"config.json"),"gold":sha(data/"gold.json"),"manifest":sha(data/"manifest.json")},sort_keys=True).encode()).hexdigest()
 return {"protocol_registration_sha256":registration,"ok":True,"images":20,"dev":8,"test":12,"cross_split_pairs":pairs,"manifest_sha256":sha(data/"manifest.json"),
  "gold_sha256":sha(data/"gold.json"),"limitation":"No weight training. Images shared byTextOCR/TextCaps are grouped by original ID. These checks cannot exclude unknown related scenes or pretraining overlap with the upstream VLM."}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=HERE/"data")
 p.add_argument("--out",type=Path,default=HERE/"results/audit.json");a=p.parse_args();result=run(a.data);write(a.out,result);print(result)
if __name__=="__main__":main()
