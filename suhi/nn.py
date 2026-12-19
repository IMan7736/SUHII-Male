"""PyTorch models and a small, generic training loop."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, min(C.TORCH_THREADS, torch.get_num_threads())))
torch.use_deterministic_algorithms(True, warn_only=True)


def set_seed(seed: int = C.SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def T(a, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=dtype)


# ------------------------------------------------------------------ architectures
class MLP(nn.Module):
    """Deep feed-forward network (Analysis 3)."""

    def __init__(self, d_in: int, d_out: int = 1, hidden=(128, 64, 32), drop: float = 0.1):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PatchNet(nn.Module):
    """Multi-block CNN: conv blocks over the 5x5 patch + a fully connected block over low-resolution
    (meteorology/calendar) inputs, merged in a head - the layout of Ge et al. (2025).
    """

    def __init__(self, c_in: int, d_aux: int, d_out: int, width: int = 32, drop: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.Conv2d(2 * width, 2 * width, 3, padding=0), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.aux = nn.Sequential(nn.Linear(d_aux, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU()) if d_aux else None
        self.head = nn.Sequential(
            nn.Linear(2 * width + (32 if d_aux else 0), 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, d_out)
        )

    def forward(self, patch, aux=None):
        h = self.conv(patch)
        if self.aux is not None:
            h = torch.cat([h, self.aux(aux)], dim=1)
        return self.head(h)


class SeqNet(nn.Module):
    """LSTM over the preceding acquisitions + target-date covariates (Analysis 4)."""

    def __init__(self, d_seq: int, d_aux: int, hidden: int = 64, layers: int = 1, drop: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(d_seq, hidden, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0)
        self.aux = nn.Sequential(nn.Linear(d_aux, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + 32, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, seq, aux):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], self.aux(aux)], dim=1))


class DEC(nn.Module):
    """Autoencoder + Student-t soft cluster assignment (Xie et al., 2016 / IDEC)."""

    def __init__(self, d_in: int, k: int, latent: int = C.LATENT_DIM, hidden=(64, 32)):
        super().__init__()
        enc, d = [], d_in
        for h in hidden:
            enc += [nn.Linear(d, h), nn.ReLU()]
            d = h
        enc.append(nn.Linear(d, latent))
        dec, d = [], latent
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.ReLU()]
            d = h
        dec.append(nn.Linear(d, d_in))
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        self.centres = nn.Parameter(torch.zeros(k, latent))

    def forward(self, x):
        z = self.enc(x)
        return z, self.dec(z), soft_assign(z, self.centres)


def soft_assign(z, centres, alpha: float = 1.0):
    q = (1.0 + torch.cdist(z, centres) ** 2 / alpha) ** (-(alpha + 1) / 2)
    return q / q.sum(1, keepdim=True)


def target_distribution(q):
    w = q ** 2 / q.sum(0)
    return (w.T / w.sum(1)).T


# ------------------------------------------------------------------ generic supervised training
def fit(model: nn.Module, train: tuple, val: tuple | None, loss_fn, epochs: int, lr: float = 2e-3,
        batch: int = 512, patience: int = 10, wd: float = 1e-4, seed: int = C.SEED) -> dict:
    """train/val are tuples of tensors (*model_inputs, target). Restores the best-validation weights."""
    set_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    n = len(train[0])
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            b = [t[idx].to(DEVICE) for t in train]
            opt.zero_grad()
            loss = loss_fn(model(*b[:-1]), b[-1])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        tr_loss = tot / n
        if val is not None and len(val[0]) > 0:
            vl = evaluate_loss(model, val, loss_fn)
            sched.step(vl)
        else:
            vl = tr_loss
        hist.append((tr_loss, vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"epochs_run": len(hist), "best_val": best, "train_time_s": time.time() - t0, "n_params": count_params(model)}


@torch.no_grad()
def evaluate_loss(model, data: tuple, loss_fn, batch: int = 4096) -> float:
    model.eval()
    tot, n = 0.0, len(data[0])
    for i in range(0, n, batch):
        b = [t[i:i + batch].to(DEVICE) for t in data]
        tot += float(loss_fn(model(*b[:-1]), b[-1])) * len(b[0])
    return tot / max(n, 1)


@torch.no_grad()
def predict(model: nn.Module, inputs: tuple, batch: int = 4096) -> np.ndarray:
    model.eval().to(DEVICE)
    out = []
    for i in range(0, len(inputs[0]), batch):
        out.append(model(*[t[i:i + batch].to(DEVICE) for t in inputs]).cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ deep embedded clustering
def train_dec(X: np.ndarray, k: int, seed: int = C.SEED, gamma: float = 0.1, update_every: int = 3,
              batch: int = 512) -> DEC:
    """Pre-train the autoencoder, initialise centres with k-means in latent space, then refine with
    the DEC clustering loss (KL to the sharpened target distribution) + a small reconstruction term."""
    from sklearn.cluster import KMeans

    set_seed(seed)
    Xt = T(X)
    model = DEC(X.shape[1], k).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    n = len(Xt)
    for _ in range(C.epochs("ae")):                                   # 1) reconstruction pre-training
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            xb = Xt[perm[i:i + batch]].to(DEVICE)
            opt.zero_grad()
            _, xr, _ = model(xb)
            F.mse_loss(xr, xb).backward()
            opt.step()
    with torch.no_grad():
        z = model.enc(Xt.to(DEVICE)).cpu().numpy()
    km = KMeans(k, n_init=10, random_state=seed).fit(z)               # 2) centre initialisation
    model.centres.data = T(km.cluster_centers_).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    p_all = None
    for ep in range(C.epochs("dec")):                                 # 3) DEC refinement
        if ep % update_every == 0:
            with torch.no_grad():
                p_all = target_distribution(model(Xt.to(DEVICE))[2]).cpu()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, pb = Xt[idx].to(DEVICE), p_all[idx].to(DEVICE)
            opt.zero_grad()
            _, xr, q = model(xb)
            loss = F.kl_div(q.clamp_min(1e-8).log(), pb, reduction="batchmean") + gamma * F.mse_loss(xr, xb)
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def dec_embed_predict(model: DEC, X: np.ndarray, batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    zs, ls = [], []
    for i in range(0, len(X), batch):
        z, _, q = model(T(X[i:i + batch]).to(DEVICE))
        zs.append(z.cpu().numpy())
        ls.append(q.argmax(1).cpu().numpy())
    return np.concatenate(zs), np.concatenate(ls)
