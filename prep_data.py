"""Download CINIC-10 and save its cats and dogs to data/catdog.npz."""
import os, numpy as np
from datasets import load_dataset
here = os.path.dirname(os.path.abspath(__file__))
ds = load_dataset("flwrlabs/cinic10", cache_dir=f"{here}/data/hf")
def grab(split):
    d = ds[split]; lab = np.array(d["label"]); idx = np.where((lab == 3) | (lab == 5))[0]
    X = np.stack([np.array(im.convert("RGB")) for im in d.select(idx)["image"]]).astype(np.uint8)
    return X, (lab[idx] == 5).astype(np.int64)          # 1 = dog, 0 = cat
Xa, ya = grab("train"); Xb, yb = grab("validation"); Xt, yt = grab("test")
np.savez(f"{here}/data/catdog.npz", Xtr=np.concatenate([Xa, Xb]), ytr=np.concatenate([ya, yb]), Xte=Xt, yte=yt)
