"""Train one (arch, N, seed) classifier and save it. Usage: train.py arch seed N [N ...] [--overlap]"""
import sys, time, json, os, torch
from lib import *

arch, seed = sys.argv[1], int(sys.argv[2])
overlap = "--overlap" in sys.argv
Ns = [int(a) for a in sys.argv[3:] if not a.startswith("--")]
torch.set_num_threads(int(os.environ.get("NT", "5")))
X, y, pool_c, pool_d, te = load_data()
Xte, yte = to_t(X[te]), torch.from_numpy(y[te])
for n in Ns:
    out = f"{ROOT}/{os.environ.get("OUT","runs")}/{arch}_N{n}_s{seed}.pt"
    if os.path.exists(out): continue
    idx = subset_indices(pool_c, pool_d, n, seed, disjoint=not overlap)
    Xtr, ytr = to_t(X[idx]), torch.from_numpy(y[idx])
    t = time.time()
    m = train(arch, Xtr, ytr, seed * 1000 + n)
    zte = logits(m, Xte); ztr = logits(m, Xtr)
    acc = ((zte > 0).long() == yte).float().mean().item()
    tracc = ((ztr > 0).long() == ytr).float().mean().item()
    torch.save({"sd": m.state_dict(), "arch": arch, "n": n, "seed": seed, "test_acc": acc,
                "train_acc": tracc, "idx": idx}, out)
    print(json.dumps({"arch": arch, "n": n, "seed": seed, "test_acc": round(acc, 4),
                      "train_acc": round(tracc, 4), "sec": round(time.time() - t)}), flush=True)
