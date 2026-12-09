"""Shared fixed protocol utilities. Scores are classroom diagnostics, not official leaderboard scores."""
from pathlib import Path
import hashlib,json,re,unicodedata
import numpy as np
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norm(text):
 s=unicodedata.normalize("NFKC",str(text)).casefold()
 return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in s).split())
def distance(a,b):
 prev=list(range(len(b)+1))
 for i,ca in enumerate(a,1):
  row=[i]
  for j,cb in enumerate(b,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
  prev=row
 return prev[-1]
def iou(a,b):
 if len(a)!=4 or len(b)!=4 or not all(np.isfinite([*a,*b])):return 0.
 x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]))
 inter=x*y;union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
 return inter/union if union else 0.
def phash(image):
 from scipy.fft import dctn
 ar=np.asarray(image.convert("L").resize((32,32)),dtype=float)
 block=dctn(ar,type=2,norm="ortho")[:8,:8]
 bits=(block>np.median(block.ravel()[1:])).ravel()
 return int("".join("1" if b else "0" for b in bits),2)
def dhash(image):
 ar=np.asarray(image.convert("L").resize((9,8)))
 return int("".join("1" if b else "0" for b in (ar[:,1:]>ar[:,:-1]).ravel()),2)
def rgb_sha(image):
 ar=np.asarray(image.convert("RGB"));return hashlib.sha256(str(ar.shape).encode()+ar.tobytes()).hexdigest()
def parse_locations(text,width,height):
 # PaliGemma emits y_min,x_min,y_max,x_max using 1024 position bins.
 pattern=r"<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})>"
 boxes=[]
 for y0,x0,y1,x1 in re.findall(pattern,text):
  values=list(map(int,(x0,y0,x1,y1)))
  if not all(0<=v<=1023 for v in values):continue
  x0,y0,x1,y1=values
  if x1<=x0 or y1<=y0:continue
  boxes.append([x0/1024*width,y0/1024*height,x1/1024*width,y1/1024*height])
 return boxes
