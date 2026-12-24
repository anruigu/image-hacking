"""Shared pieces: data, models, training, dogness maximisation."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

import os
ROOT = os.path.dirname(os.path.abspath(__file__))
N_TEST = 4000          # held-out images (2000 cats, 2000 dogs)
N_SPLITS = 3           # disjoint thirds of the training pool, one per seed


def load_data():
    """Returns pool (X uint8 NHWC, y) and test (X, y). y=1 is dog, y=0 is cat."""
    d = np.load(f"{ROOT}/data/catdog.npz")
    X = np.concatenate([d["Xtr"], d["Xte"]]); y = np.concatenate([d["ytr"], d["yte"]])
    rng = np.random.default_rng(1234)
    cats = rng.permutation(np.where(y == 0)[0]); dogs = rng.permutation(np.where(y == 1)[0])
    h = N_TEST // 2
    te = np.concatenate([cats[:h], dogs[:h]])
    pool_c, pool_d = cats[h:], dogs[h:]
    return X, y, pool_c, pool_d, te


def subset_indices(pool_c, pool_d, n, seed, disjoint=True):
    """Balanced subset of n images. With disjoint=True, seed s draws only from
    the s-th third of the pool, so models with different seeds share no images."""
    half = n // 2
    if disjoint:
        k = len(pool_c) // N_SPLITS
        c = pool_c[seed * k:(seed + 1) * k]; d = pool_d[seed * k:(seed + 1) * k]
        assert half <= k
    else:
        rng = np.random.default_rng(999 + seed)
        c = rng.permutation(pool_c); d = rng.permutation(pool_d)
    return np.concatenate([c[:half], d[:half]])


def to_t(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255.)


MEAN = torch.tensor([0.47, 0.45, 0.40]).view(1, 3, 1, 1)
STD = torch.tensor([0.25, 0.24, 0.25]).view(1, 3, 1, 1)


class CNN(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(blk(3, w), nn.MaxPool2d(2), blk(w, 2 * w), nn.MaxPool2d(2),
                               blk(2 * w, 4 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x):                      # x in [0,1]; returns dog-minus-cat logit
        return self.head(self.f((x - MEAN) / STD)).squeeze(1)


class MLP(nn.Module):
    def __init__(self, w=512):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3072, w), nn.ReLU(),
                                 nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))

    def forward(self, x):
        return self.net((x - MEAN) / STD).squeeze(1)


def make(arch):
    if arch == "cnn": return CNN(32)
    if arch == "cnnwide": return CNN(64)
    if arch == "mlp": return MLP(512)
    raise ValueError(arch)


def augment(x):
    if torch.rand(()) < 0.5: x = x.flip(3)
    p = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = torch.randint(0, 9, (2,))
    return p[:, :, i:i + 32, j:j + 32]


@torch.no_grad()
def logits(model, x, bs=1000):
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def train(arch, Xtr, ytr, seed, epochs=30, min_steps=400, bs=128, lr=3e-3, wd=5e-4):
    torch.manual_seed(seed)
    model = make(arch)
    n = len(Xtr); bs = min(bs, n)
    steps = max(min_steps, epochs * n // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    yf = ytr.float(); step = 0
    while step < steps:
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(model(augment(Xtr[idx])), yf[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            step += 1
            if step >= steps: break
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model


def maximise(model, x0, steps, alpha, sign=1.0, record=None):
    """Freeze the model and climb its dog logit in pixel space.
    Each step moves every image a fixed L2 distance `alpha` along its own
    gradient, then clips pixels back to [0,1]. Returns per-step logits (before
    each step, plus the final one) and snapshots of the images at the step
    numbers listed in `record`."""
    x = x0.clone(); zs = []; snaps = {}
    record = set(record or [])
    for t in range(steps + 1):
        x.requires_grad_(True)
        z = model(x)
        zs.append(z.detach().clone())
        if t in record: snaps[t] = x.detach().clone()
        if t == steps: break
        g, = torch.autograd.grad((sign * z).sum(), x)
        g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        x = (x.detach() + alpha * g).clamp(0, 1)
    return torch.stack(zs, 1), snaps, x.detach()
