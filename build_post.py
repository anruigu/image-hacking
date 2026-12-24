"""Builds post/index.html from runs/eval.json and runs/eval_gallery.npz."""
import json, io, base64, collections, os, numpy as np
from PIL import Image
from svgchart import chart

D = json.load(open("runs/eval.json")); G = np.load("runs/eval_gallery.npz")
by = collections.defaultdict(list)
for r in D["results"]: by[(r["arch"], r["n"])].append(r)
NS = sorted(n for (a, n) in by if a == "cnn"); NS_MLP = sorted(n for (a, n) in by if a == "mlp")


def stat(arch, ns, fn):
    m, lo, hi = [], [], []
    for n in ns:
        v = [fn(r) for r in by[(arch, n)]]; v = [x for x in v if x is not None and np.isfinite(x)]
        m.append(float(np.mean(v)) if v else None); lo.append(min(v) if v else None); hi.append(max(v) if v else None)
    return m, lo, hi


def S(name, arch, ns, fn, slot, dash=False, band=True):
    m, lo, hi = stat(arch, ns, fn)
    d = dict(name=name, xs=ns, ys=m, slot=slot, dash=dash)
    if band: d["lo"], d["hi"] = lo, hi
    return d


def uri(a):
    b = io.BytesIO(); Image.fromarray(a.transpose(1, 2, 0)).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def amp(x, x0):
    d = x.astype(float) - x0.astype(float); m = np.abs(d).max() + 1e-9
    return (127.5 + 127.5 * d / m).round().astype(np.uint8)


def nfmt(n): return f"{n:,}"


def grid(rows, col_heads, row_heads, cls=""):
    h = [f'<div class="gal {cls}" style="--cols:{len(col_heads)}"><div class="gh"></div>']
    h += [f'<div class="gh">{c}</div>' for c in col_heads]
    for rh, row in zip(row_heads, rows):
        h.append(f'<div class="rh">{rh}</div>')
        h += [f'<img src="{uri(a)}" alt="{alt}" width="32" height="32">' for a, alt in row]
    h.append("</div>")
    return "\n".join(h)


LV = 255 / np.sqrt(3072)       # L2 distance -> RMS change per pixel value, in grey levels (0-255)

# ---------------- charts ----------------
c_acc = chart([S("small CNN", "cnn", NS, lambda r: 100 * r["acc"], 1),
               S("MLP", "mlp", NS_MLP, lambda r: 100 * r["acc"], 2)],
              title="Test accuracy against number of training images", ylabel="test accuracy (%)",
              ymin=45, ymax=90, yticks=[50, 60, 70, 80, 90], hlines=[(50, "coin flip")], fmt="{:.1f}%")

c_dist = chart([S("to beat 99% of real dogs", "cnn", NS, lambda r: r["d_super_med"] * LV, 1),
                S("to be called dog at all", "cnn", NS, lambda r: r["d_flip_med"] * LV, 2)],
               title="Pixel change needed to turn a real cat into a dog, by training set size",
               ylabel="average change per pixel value (of 255)", logy=True, ymin=0.25, ymax=16,
               yticks=[0.25, 0.5, 1, 2, 4, 8, 16], fmt="{:.2f} grey levels", legend_right=170)

B = "1.0"
c_tr = chart([S("the model itself", "cnn", NS, lambda r: 100 * r["budget"][B]["own_frac_dog"], 1, band=False),
              S("a sibling model", "cnn", NS, lambda r: 100 * r["budget"][B]["sib_frac_dog"], 2),
              S("sibling, untouched cats", "cnn", NS, lambda r: 100 * r["base"]["sib_frac_dog"], 2, dash=True, band=False),
              S("CLIP", "cnn", NS, lambda r: 100 * r["budget"][B]["clip_frac_dog"], 3)],
             title="Share of nudged cats that each judge calls a dog", ylabel="nudged cats called dog (%)",
             ymin=0, ymax=100, yticks=[0, 25, 50, 75, 100],
             hlines=[(100 * D["meta"]["clip_cats_frac_dog"], "CLIP, untouched cats")], fmt="{:.0f}%", legend_right=170)

c_hf = chart([S("small CNN", "cnn", NS, lambda r: 100 * r["budget"]["2.0"]["hf_frac"], 1),
              S("MLP", "mlp", NS_MLP, lambda r: 100 * r["budget"]["2.0"]["hf_frac"], 2)],
             title="Share of the pixel change that is fine-grained detail", ylabel="energy in fine detail (%)",
             ymin=0, ymax=80, yticks=[0, 20, 40, 60, 80],
             hlines=[(100 * D["meta"]["real_hf_frac"], "real photos", "below")], fmt="{:.0f}%")

c_blank = chart([S("small CNN", "cnn", NS, lambda r: r["blank"]["final_score"], 1)],
                title="How much more dog than a real dog the blank-canvas image scores",
                ylabel="spreads above the average real dog", ymin=0, ymax=80, yticks=[0, 20, 40, 60, 80],
                hlines=[(2.44, "99th-percentile real dog")], fmt="{:.0f} spreads", legend_right=100)

# ---------------- galleries ----------------
real = G["real_cats"]; BUD = ["0.5", "1.0", "2.0", "4.0", "8.0"]
SHOW = [8, 64, 512, 4096, 50000]
def catgrid(arch, ns, cat):
    rows = []
    for n in ns:
        row = [(real[cat], "the original cat photo")]
        row += [(G[f"{arch}_{n}_0_cat_{float(b)}"][cat], f"cat after {b} units of dog-ward change, model trained on {n} images") for b in BUD]
        row.append((amp(G[f"{arch}_{n}_0_cat_2.0"][cat], real[cat]), "the change itself, contrast boosted"))
        rows.append(row)
    dist = [np.mean([r["budget"][b]["dist"] for n in ns for r in by[(arch, n)]]) * LV for b in BUD]
    heads = ["original"] + [f"±{d:.0f}" for d in dist] + ["what was added"]
    return grid(rows, heads, [nfmt(n) for n in ns])
g_cat = catgrid("cnn", SHOW, 1)
g_cat2 = catgrid("cnn", SHOW, 0)
g_mlp = catgrid("mlp", [8, 64, 512, 4096, 16384], 1)
rows = []
for n in SHOW:
    row = [(G[f"cnn_{n}_{s}_blank"][i], f"blank canvas optimised for dogness, {n} training images") for s, i in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]]
    rows.append(row)
g_blank = grid(rows, ["model A", "A, start 2", "A, start 3", "model B", "B, start 2", "B, start 3"], [nfmt(n) for n in SHOW], cls="blank")

# ---------------- table ----------------
def mean(arch, n, fn): return float(np.mean([fn(r) for r in by[(arch, n)]]))
trs = []
for n in NS:
    f = lambda fn: mean("cnn", n, fn)
    trs.append("<tr><td>{}</td><td>{:.1f}%</td><td>{:.2f}</td><td>{:.2f}</td><td>{:.1f}</td><td>{:.0f}%</td><td>{:.0f}%</td><td>{:.0f}%</td><td>{:.0f}</td></tr>".format(
        nfmt(n), 100 * f(lambda r: r["acc"]), f(lambda r: r["d_flip_med"]) * LV, f(lambda r: r["d_super_med"]) * LV,
        f(lambda r: r["budget"][B]["own_score"]), 100 * f(lambda r: r["budget"][B]["sib_frac_dog"]),
        100 * f(lambda r: r["base"]["sib_frac_dog"]), 100 * f(lambda r: r["budget"][B]["clip_frac_dog"]),
        f(lambda r: r["blank"]["final_score"])))
table = "\n".join(trs)

html = open("post_template.html").read()
for k, v in dict(C_ACC=c_acc, C_DIST=c_dist, C_TR=c_tr, C_HF=c_hf, C_BLANK=c_blank, G_CAT=g_cat, G_CAT2=g_cat2, G_MLP=g_mlp,
                 G_BLANK=g_blank, TABLE=table).items():
    assert "{{" + k + "}}" in html, k
    html = html.replace("{{" + k + "}}", v)
assert "{{" not in html
os.makedirs("post", exist_ok=True); open("post/index.html", "w").write(html)
print("bytes", len(html), "data URIs", html.count("data:image"))
