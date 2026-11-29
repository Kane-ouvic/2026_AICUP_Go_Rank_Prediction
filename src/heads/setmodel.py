"""Head D: per-move transformer inside each game, DeepSets across a question's games."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import BUCKET_MIX, BUCKETS, NCLS, log
from movefeat import GAME_FEATS, MAX_MOVES, MOVE_FEATS

DEFAULTS = {
    "d": 128, "layers": 2, "heads": 4, "ff": 256, "dropout": 0.1, "epochs": 40, "batch": 32,
    "lr": 3e-4, "wd": 0.01, "smooth": 0.1, "warmup": 200,
}


class Packed:
    """All games' per-move inputs concatenated on one device."""

    def __init__(self, caches, device):
        moves, tgt, offs, gfe = [], [], [], []
        base = 0
        self.base = []
        total = 0
        for c in caches:
            self.base.append(base)
            moves.append(torch.as_tensor(np.asarray(c.moves, dtype=np.float16)))
            tgt.append(torch.as_tensor(np.asarray(c.is_target, dtype=bool)))
            offs.append(torch.as_tensor(c.offsets[:-1] + total))
            gfe.append(torch.as_tensor(c.game_feats))
            total += int(c.offsets[-1])
            base += len(c.keys)
        self.moves = torch.cat(moves).to(device)
        self.is_target = torch.cat(tgt).to(device)
        self.offsets = torch.cat(offs).to(device)
        ends = torch.cat([torch.as_tensor(c.offsets[1:] - c.offsets[:-1]) for c in caches])
        self.lengths = ends.to(device)
        self.game_feats = torch.cat(gfe).to(device)
        self.device = device

    def batch(self, questions):
        """``questions``: list of global game-row lists → padded tensors + question index."""
        rows = torch.as_tensor(np.concatenate([np.asarray(q, dtype=np.int64) for q in questions]),
                               device=self.device)
        qidx = torch.as_tensor(np.repeat(np.arange(len(questions)), [len(q) for q in questions]),
                               device=self.device)
        lens = self.lengths[rows]
        L = int(lens.max().item())
        ar = torch.arange(L, device=self.device)
        mask = ar[None, :] < lens[:, None]
        idx = (self.offsets[rows][:, None] + ar[None, :]).clamp(max=self.moves.shape[0] - 1)
        x = self.moves[idx].float() * mask[..., None]
        tgt = self.is_target[idx] & mask
        ng = torch.as_tensor([len(q) for q in questions], device=self.device, dtype=torch.float32)
        return x, mask, tgt, self.game_feats[rows], qidx, ng


class SetModel(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, ff=256, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(MOVE_FEATS, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(MAX_MOVES, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.game = nn.Sequential(nn.Linear(3 * d + GAME_FEATS, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d, 2 * d))
        self.head = nn.Sequential(nn.Linear(4 * d + 1, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d, NCLS))

    def forward(self, x, mask, tgt, gfeat, qidx, ng):
        L = x.shape[1]
        h = self.inp(x) + self.pos(torch.arange(L, device=x.device))[None]
        h = self.enc(h, src_key_padding_mask=~mask)
        h = self.norm(h).float()
        mt = tgt.float()[..., None]
        mo = (mask & ~tgt).float()[..., None]
        mean_t = (h * mt).sum(1) / mt.sum(1).clamp(min=1.0)
        mean_o = (h * mo).sum(1) / mo.sum(1).clamp(min=1.0)
        mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
        g = self.game(torch.cat([mean_t, mean_o, mx, gfeat], dim=1))
        nq = int(ng.shape[0])
        D = g.shape[1]
        qsum = torch.zeros(nq, D, device=g.device, dtype=g.dtype).index_add_(0, qidx, g)
        qmean = qsum / ng[:, None]
        qmax = torch.full((nq, D), -1e4, device=g.device, dtype=g.dtype).scatter_reduce(
            0, qidx[:, None].expand(-1, D), g, reduce="amax", include_self=True)
        return self.head(torch.cat([qmean, qmax, torch.log(ng)[:, None]], dim=1))


def smooth_targets(y, eps):
    y = torch.as_tensor(y)
    t = torch.zeros(len(y), NCLS, device=y.device)
    t[torch.arange(len(y)), y] = 1.0
    if eps > 0:
        lo = (y - 1).clamp(min=0)
        hi = (y + 1).clamp(max=NCLS - 1)
        has_lo = (y > 0).float()
        has_hi = (y < NCLS - 1).float()
        t[torch.arange(len(y)), y] -= eps / 2 * (has_lo + has_hi)
        t[torch.arange(len(y)), lo] += eps / 2 * has_lo
        t[torch.arange(len(y)), hi] += eps / 2 * has_hi
    return t


class Sampler:
    """Random 5/10/15/20-game questions; players drawn with class weights."""

    def __init__(self, players, class_weight, rng):
        self.players = players                      # list of (label, np.array of global rows)
        w = np.asarray([class_weight[lab] for lab, _ in players], dtype=np.float64)
        self.prob = w / w.sum()
        self.rng = rng

    def draw(self, n):
        pick = self.rng.choice(len(self.players), size=n, p=self.prob)
        out, ys = [], []
        for i in pick:
            lab, rows = self.players[i]
            size = int(self.rng.choice(BUCKETS, p=BUCKET_MIX))
            if size > len(rows):
                fit = [b for b in BUCKETS if b <= len(rows)]
                size = fit[-1] if fit else len(rows)
            out.append(self.rng.choice(rows, size=size, replace=False))
            ys.append(lab)
        return out, np.asarray(ys, dtype=np.int64)


@torch.no_grad()
def predict_logits(model, packed, questions, batch=64):
    model.eval()
    outs = []
    for i in range(0, len(questions), batch):
        with torch.autocast(device_type=packed.device.type, dtype=torch.bfloat16,
                            enabled=packed.device.type == "cuda"):
            z = model(*packed.batch(questions[i:i + batch]))
        outs.append(z.float().cpu())
    return torch.cat(outs).numpy().astype(np.float64)


def fit_temperature(logits, y):
    z = torch.as_tensor(logits, dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y, dtype=np.int64))
    lt = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(lt), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(lt).item())


def nll_of(logits, y, T=1.0):
    z = torch.as_tensor(logits, dtype=torch.float64) / T
    return float(F.cross_entropy(z, torch.as_tensor(np.asarray(y, dtype=np.int64))).item())


def train_one(packed, players, class_weight, val_questions, val_y, seed, cfg=None, max_seconds=None):
    """Train one seed; returns (model at best val-NLL epoch, temperature, history)."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = packed.device
    model = SetModel(cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sampler = Sampler(players, class_weight, rng)
    steps_per_epoch = max(1, len(players) // cfg["batch"])
    total = steps_per_epoch * cfg["epochs"]

    def lr_at(step):
        if step < cfg["warmup"]:
            return (step + 1) / cfg["warmup"]
        prog = (step - cfg["warmup"]) / max(1, total - cfg["warmup"])
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best = (math.inf, None, -1)
    history = []
    t0 = time.time()
    step = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        run = 0.0
        for _ in range(steps_per_epoch):
            qs, ys = sampler.draw(cfg["batch"])
            target = smooth_targets(torch.as_tensor(ys, device=dev), cfg["smooth"])
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = model(*packed.batch(qs))
            loss = -(target * F.log_softmax(z.float(), dim=1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += float(loss.item())
        vz = predict_logits(model, packed, val_questions)
        vnll = nll_of(vz, val_y)
        history.append({"epoch": epoch, "train_loss": run / steps_per_epoch, "val_nll": vnll,
                        "seconds": round(time.time() - t0, 1)})
        if vnll < best[0]:
            best = (vnll, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        if max_seconds and time.time() - t0 > max_seconds:
            log(f"D seed {seed}: time budget hit at epoch {epoch}")
            break
    model.load_state_dict(best[1])
    vz = predict_logits(model, packed, val_questions)
    T = fit_temperature(vz, val_y)
    log(f"D seed {seed}: best epoch {best[2]} val_nll {best[0]:.4f} T {T:.3f} "
        f"({time.time() - t0:.0f}s)")
    return model, T, {"best_epoch": best[2], "best_val_nll": best[0], "T": T,
                      "val_nll_calibrated": nll_of(vz, val_y, T), "history": history}
