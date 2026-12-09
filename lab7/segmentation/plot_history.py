"""Plot saved training and validation curves without retraining."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,required=True);a=p.parse_args()
h=json.loads((a.run/"history.json").read_text(encoding="utf-8"))
fig,ax=plt.subplots(1,2,figsize=(9,3.7));e=[r['epoch'] for r in h]
ax[0].plot(e,[r['train_loss'] for r in h],'-o');ax[0].set_ylabel('Cross entropy train')
ax[1].plot(e,[r['mean_iou'] for r in h],'-o');ax[1].set_ylabel('mIoU validation')
for k in ax:k.set_xlabel('Epoch');k.grid(alpha=.3)
fig.tight_layout();fig.savefig(a.run/'history.png',dpi=140)
