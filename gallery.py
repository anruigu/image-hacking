import numpy as np, json
from PIL import Image, ImageDraw
G = np.load("runs/eval_gallery.npz")
def tile(a, s=4): return np.kron(a.transpose(1, 2, 0), np.ones((s, s, 1), dtype=np.uint8))
def sheet(rows, s=4, pad=4, bg=255):
    h = len(rows); w = max(len(r) for r in rows); c = 32 * s
    out = np.full((h * (c + pad) - pad, w * (c + pad) - pad, 3), bg, np.uint8)
    for i, r in enumerate(rows):
        for j, a in enumerate(r):
            if a is not None: out[i*(c+pad):i*(c+pad)+c, j*(c+pad):j*(c+pad)+c] = tile(a, s)
    return Image.fromarray(out)
def amp(x, x0):   # perturbation, rescaled to fill the visible range
    d = x.astype(float) - x0.astype(float); m = np.abs(d).max() + 1e-9
    return (127.5 + 127.5 * d / m).round().astype(np.uint8)
NS = [8, 64, 512, 4096, 50000]
real = G["real_cats"]
for arch in ["cnn", "mlp"]:
    ns = NS if arch == "cnn" else [8, 64, 512, 4096, 16384]
    for cat in [1, 6, 7]:
        rows = [[real[cat]] + [G[f"{arch}_{n}_0_cat_{b}"][cat] for b in [0.5, 1.0, 2.0, 4.0, 8.0]] + [amp(G[f"{arch}_{n}_0_cat_2.0"][cat], real[cat])] for n in ns]
        sheet(rows).save(f"figs/{arch}_cat{cat}.png")
    rows = [[G[f"{arch}_{n}_{s}_blank"][0] for s in ([0, 1, 2] if n != 50000 else [0, 1])] + list(G[f"{arch}_{n}_0_blank"][1:4]) for n in ns]
    sheet(rows).save(f"figs/{arch}_blank.png")
