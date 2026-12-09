"""Fetch only the pinned real TextOCR/TextCaps frames, without the full 7 GB image ZIP."""
import argparse,binascii,struct,zlib,urllib.request,shutil
from pathlib import Path
from PIL import Image
from common import HERE,read,write,sha,rgb_sha,phash,dhash

def fetch(row,out):
 item=row["zip"];lo=item["offset"];hi=lo+item["compressed"]+256
 req=urllib.request.Request("https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",
   headers={"Range":f"bytes={lo}-{hi}","User-Agent":"ACOM-LR8-education"})
 with urllib.request.urlopen(req,timeout=90) as response:
  if response.status!=206:raise ValueError("Server did not honor a range request; full archive download refused.")
  blob=response.read(hi-lo+2)
 if len(blob)!=hi-lo+1 or blob[:4]!=b"PK\x03\x04":raise ValueError("Pinned ZIP member differs")
 n,e=struct.unpack_from("<HH",blob,26);data=blob[30+n+e:30+n+e+item["compressed"]]
 if item["method"]==8:data=zlib.decompress(data,-15)
 elif item["method"]!=0:raise ValueError("Unsupported ZIP method")
 if len(data)!=item["size"] or binascii.crc32(data)&0xffffffff!=item["crc"]:raise ValueError("ZIP CRC mismatch")
 out.write_bytes(data)
 if sha(out)!=row["sha256"]:raise ValueError("Official frame SHA-256 differs")

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=HERE/"data")
 p.add_argument("--download",action="store_true");p.add_argument("--offline",action="store_true");a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True);(a.out/"images").mkdir(exist_ok=True)
 selected=read(HERE/"selection.json");gold=read(HERE/"gold.json")
 records=[]
 for row in selected:
  dest=a.out/"images"/(row["image_id"]+".jpg")
  if not dest.exists():
   if not a.download or a.offline:raise FileNotFoundError(f"{dest}: unpack the prepared data or use --download")
   fetch(row,dest)
  if sha(dest)!=row["sha256"]:raise ValueError(f"Changed image {dest}")
  with Image.open(dest) as image:
   if list(image.size)!=[row["image_meta"]["width"],row["image_meta"]["height"]]:raise ValueError("Image geometry differs")
   records.append({**row,"rgb_sha256":rgb_sha(image),"phash":str(phash(image)),"dhash":str(dhash(image))})
 write(a.out/"manifest.json",{"protocol":gold["protocol"],"seed":gold["seed"],
  "official_source_split":"val","local_split":"8 dev and12 final evaluation, no weight training",
  "gold_sha256":sha(HERE/"gold.json"),"records":records})
 shutil.copyfile(HERE/"gold.json",a.out/"gold.json")
 print("Prepared",len(records),"real frames. Run audit.py.")
if __name__=="__main__":main()
