from pathlib import Path
from PIL import Image, ImageSequence
import numpy as np
g1=Path("outputs/scaled_flow/cloud_nowcast.gif")
g2=Path("outputs/recursive/cloud_nowcast.gif")
print("exists", g1.exists(), g2.exists())
im1=Image.open(g1)
im2=Image.open(g2)
seq1=[f.copy().convert("RGB") for f in ImageSequence.Iterator(im1)]
seq2=[f.copy().convert("RGB") for f in ImageSequence.Iterator(im2)]
print("nframes", len(seq1), len(seq2))
n=min(len(seq1), len(seq2))
mae=[]
for i in range(n):
    a=np.asarray(seq1[i], dtype=np.int16)
    b=np.asarray(seq2[i], dtype=np.int16)
    mae.append(float(np.mean(np.abs(a-b))))
print("MAE mean", float(np.mean(mae)), "max", float(np.max(mae)))
print("first10", mae[:10])
