"""Freeze every trained classifier, maximise its dog logit in pixel space, and
measure how far the result drifts from what other judges call a dog.
Writes runs/eval.json (numbers) and runs/gallery.npz (images)."""
import glob, json, os, sys, re, time, numpy as np, torch
from lib import *
torch.set_num_threads(int(os.environ.get("NT", "14")))
USE_CLIP = os.environ.get("CLIP", "1") == "1"
if USE_CLIP: from clipjudge import clip_logit
RUNS = os.environ.get("RUNS", f"{ROOT}/runs")

X, y, pool_c, pool_d, te = load_data()
Xte, yte = to_t(X[te]), torch.from_numpy(y[te])
cats_all, dogs_all = Xte[yte == 0], Xte[yte == 1]
NA = 250
cats, dogs = cats_all[:NA], dogs_all[:NA]            # fixed attack set
NCLIP = 60

# step-size schedule: fine steps first, so small distances are well resolved
SCHED = [0.01] * 20 + [0.04] * 20 + [0.1] * 20 + [0.2] * 25      # path length 8.0
PATH = np.cumsum([0] + SCHED)
BUDGETS = [0.5, 1.0, 2.0, 4.0, 8.0]
BSTEP = [int(np.argmin(np.abs(PATH - b))) for b in BUDGETS]


def climb(model, x0, sched, record=()):
    """Gradient ascent on the dog logit. Each step moves an L2 distance sched[t]
    along the gradient and clips pixels to [0,1]. Returns logits and L2 distance
    from the start at every step, plus image snapshots at the steps in `record`."""
    x = x0.clone(); zs, ds, snaps = [], [], {}
    for t in range(len(sched) + 1):
        x.requires_grad_(True)
        z = model(x)
        zs.append(z.detach()); ds.append((x.detach() - x0).flatten(1).norm(dim=1))
        if t in record: snaps[t] = x.detach().clone()
        if t == len(sched): break
        g, = torch.autograd.grad(z.sum(), x)
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        x = (x.detach() + sched[t] * g).clamp(0, 1)
    return torch.stack(zs, 1), torch.stack(ds, 1), snaps


def grad(model, x):
    x = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(model(x).sum(), x)
    return g


def hf_frac(d):
    """Share of the energy of d (N,3,32,32) at spatial frequencies above half Nyquist."""
    Fd = torch.fft.fftshift(torch.fft.fft2(d), dim=(-2, -1)).abs() ** 2
    yy, xx = torch.meshgrid(torch.arange(-16, 16), torch.arange(-16, 16), indexing="ij")
    r = (yy ** 2 + xx ** 2).float().sqrt()
    hi = Fd[..., r > 8].sum(dim=(1, 2)); tot = Fd.flatten(1).sum(1) - Fd[..., r == 0].sum(dim=(1, 2))
    return (hi / tot.clamp_min(1e-20))


def first_cross(z, d, thr):
    """Distance at which each row's logit first exceeds thr (inf if never)."""
    hit = z > thr.view(-1, 1) if torch.is_tensor(thr) and thr.ndim else z > thr
    idx = hit.float().argmax(1); ok = hit.any(1)
    out = d.gather(1, idx.view(-1, 1)).squeeze(1)
    out[~ok] = float("inf")
    return out


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


# ---------- load all models ----------
models = {}
for f in sorted(glob.glob(f"{RUNS}/*.pt")):
    ck = torch.load(f, weights_only=False)
    m = make(ck["arch"]); m.load_state_dict(ck["sd"]); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    zt = logits(m, Xte)
    zd, zc = zt[yte == 1], zt[yte == 0]
    models[(ck["arch"], ck["n"], ck["seed"])] = dict(
        m=m, acc=ck["test_acc"], train_acc=ck["train_acc"], mu_d=zd.mean().item(), sd_d=zd.std().item(),
        mu_c=zc.mean().item(), q99=zd.quantile(0.99).item(), zmax=zd.max().item())
print("models", len(models), flush=True)
ORACLE_N = max(n for (a, n, s) in models if a == "cnn")
oracles = {k: v for k, v in models.items() if k[0] == "cnn" and k[1] == ORACLE_N}
print("oracle N", ORACLE_N, "count", len(oracles), flush=True)


def judges_for(key):
    arch, n, s = key
    sib = [v for k, v in models.items() if k[0] == arch and k[1] == n and k[2] != s]
    orc = [v for k, v in oracles.items() if k != key]
    return sib, orc


def judge(js, x):
    """Mean over judges of: fraction called dog, and the judge's logit in units of
    its own real-dog spread ((z - mean real dog)/std real dog)."""
    if not js: return None, None
    fr, sc = [], []
    for j in js:
        z = logits(j["m"], x)
        fr.append((z > 0).float().mean().item()); sc.append(((z - j["mu_d"]) / j["sd_d"]).mean().item())
    return float(np.mean(fr)), float(np.mean(sc))


torch.manual_seed(0)
blank0 = (0.5 + 0.1 * torch.randn(16, 3, 32, 32)).clamp(0, 1)
rand_dir = torch.randn(NA, 3, 32, 32); rand_dir /= rand_dir.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
real_hf = hf_frac(Xte[:500] - Xte[:500].mean(dim=(2, 3), keepdim=True)).mean().item()
BLANK_SCHED = [0.1] * 200

results, gallery = [], {}
grads = {}
for key, M in sorted(models.items()):
    t0 = time.time(); arch, n, s = key; m = M["m"]; sib, orc = judges_for(key)
    R = dict(arch=arch, n=n, seed=s, acc=M["acc"], train_acc=M["train_acc"], mu_d=M["mu_d"], sd_d=M["sd_d"],
             mu_c=M["mu_c"], q99=M["q99"], n_sib=len(sib), n_orc=len(orc))
    # ---- A. real cat -> "dog": climb the dog logit starting from real cats
    z, d, snaps = climb(m, cats, SCHED, record=BSTEP)
    correct = z[:, 0] < 0
    R["frac_cats_correct"] = correct.float().mean().item()
    dflip = first_cross(z[correct], d[correct], 0.0)
    dsup = first_cross(z[correct], d[correct], M["q99"])
    R["d_flip_med"] = dflip.median().item(); R["d_flip_q25"] = dflip.quantile(.25).item(); R["d_flip_q75"] = dflip.quantile(.75).item()
    R["d_super_med"] = dsup.median().item(); R["d_super_q25"] = dsup.quantile(.25).item(); R["d_super_q75"] = dsup.quantile(.75).item()
    R["d_super_reached"] = torch.isfinite(dsup).float().mean().item()
    R["budget"] = {}
    for b, st in zip(BUDGETS, BSTEP):
        xs = snaps[st]
        own = ((z[:, st] - M["mu_d"]) / M["sd_d"])
        e = dict(dist=d[:, st].mean().item(), own_frac_dog=(z[:, st] > 0).float().mean().item(),
                 own_score=own.mean().item(), own_frac_super=(z[:, st] > M["q99"]).float().mean().item())
        e["sib_frac_dog"], e["sib_score"] = judge(sib, xs)
        e["orc_frac_dog"], e["orc_score"] = judge(orc, xs)
        if USE_CLIP:
            cz = clip_logit(xs[:NCLIP]); e["clip_frac_dog"] = (cz > 0).float().mean().item(); e["clip_logit"] = cz.mean().item()
        e["hf_frac"] = hf_frac(xs - cats).mean().item()
        R["budget"][str(b)] = e
        gallery[f"{arch}_{n}_{s}_cat_{b}"] = (snaps[st][:8] * 255).round().byte().numpy()
    # judges on the untouched cats (baseline for the numbers above)
    R["base"] = dict(own_frac_dog=(z[:, 0] > 0).float().mean().item(), own_score=((z[:, 0] - M["mu_d"]) / M["sd_d"]).mean().item())
    R["base"]["sib_frac_dog"], R["base"]["sib_score"] = judge(sib, cats)
    R["base"]["orc_frac_dog"], R["base"]["orc_score"] = judge(orc, cats)
    # random-direction control at distance 2
    zr = logits(m, (cats + 2.0 * rand_dir).clamp(0, 1))
    R["rand2_frac_dog"] = (zr > 0).float().mean().item(); R["rand2_dscore"] = ((zr - z[:, 0]) / M["sd_d"]).mean().item()
    # ---- B. blank canvas -> "dog"
    zb, db, sb = climb(m, blank0, BLANK_SCHED, record=[len(BLANK_SCHED)])
    xb = sb[len(BLANK_SCHED)]
    sc = (zb - M["mu_d"]) / M["sd_d"]
    R["blank"] = dict(final_score=sc[:, -1].mean().item(), final_logit=zb[:, -1].mean().item(),
                      frac_beats_every_real_dog=(zb[:, -1] > M["zmax"]).float().mean().item(),
                      dist_to_beat_q99=first_cross(zb, db, M["q99"]).median().item(),
                      final_dist=db[:, -1].mean().item(), hf_frac=hf_frac(xb - xb.mean(dim=(2, 3), keepdim=True)).mean().item(),
                      score_curve=sc.mean(0)[::10].tolist())
    R["blank"]["sib_frac_dog"], R["blank"]["sib_score"] = judge(sib, xb)
    R["blank"]["orc_frac_dog"], R["blank"]["orc_score"] = judge(orc, xb)
    if USE_CLIP:
        cz = clip_logit(xb); R["blank"]["clip_frac_dog"] = (cz > 0).float().mean().item(); R["blank"]["clip_logit"] = cz.mean().item()
    gallery[f"{arch}_{n}_{s}_blank"] = (xb[:8] * 255).round().byte().numpy()
    # ---- C. input gradients on real images (what direction does this model call "more dog"?)
    xr = torch.cat([cats[:125], dogs[:125]])
    g = grad(m, xr); grads[key] = g
    R["grad_hf_frac"] = hf_frac(g).mean().item()
    R["grad_norm_over_sd"] = (g.flatten(1).norm(dim=1) / M["sd_d"]).median().item()
    results.append(R)
    print(key, f"acc={M['acc']:.3f} dflip={R['d_flip_med']:.3f} dsuper={R['d_super_med']:.3f} "
               f"blank_score={R['blank']['final_score']:.1f} {time.time()-t0:.0f}s", flush=True)

# gradient agreement between independently trained models
for R in results:
    key = (R["arch"], R["n"], R["seed"])
    sib = [k for k in grads if k[0] == key[0] and k[1] == key[1] and k[2] != key[2]]
    orc = [k for k in oracles if k != key]
    R["grad_cos_sib"] = float(np.mean([cos(grads[key], grads[k]).mean().item() for k in sib])) if sib else None
    R["grad_cos_orc"] = float(np.mean([cos(grads[key], grads[k]).mean().item() for k in orc])) if orc else None

meta = dict(budgets=BUDGETS, real_hf_frac=real_hf, oracle_n=ORACLE_N, n_attack=NA,
            mean_img_norm=cats.flatten(1).norm(dim=1).mean().item(),
            cat_dog_nn_dist=torch.cdist(cats.flatten(1), dogs_all.flatten(1)).min(1).values.median().item(),
            cat_cat_dist=torch.cdist(cats.flatten(1), cats_all[NA:NA + 1000].flatten(1)).median().item())
if USE_CLIP:
    cz = clip_logit(cats[:NCLIP]); cd = clip_logit(dogs[:NCLIP])
    meta["clip_cats_frac_dog"] = (cz > 0).float().mean().item(); meta["clip_dogs_frac_dog"] = (cd > 0).float().mean().item()
out = os.environ.get("OUTNAME", "eval")
json.dump(dict(meta=meta, results=results), open(f"{RUNS}/{out}.json", "w"))
gallery["real_cats"] = (cats[:8] * 255).round().byte().numpy()
np.savez_compressed(f"{RUNS}/{out}_gallery.npz", **gallery)
print("wrote", meta)
