"""HD: the D set model with per-move inputs = dense 98 ‖ hslft 12 (t2-heads2 PLAN).

``PackedX`` keeps the dense per-move inputs and the hslft per-move inputs as two GPU tensors (no CPU copy of the
concatenation) and concatenates per batch. The hslft tensor holds the single-model version everywhere; for FIT
held-out / test prediction ``set_version('m1'|'m2')`` swaps the contiguous fit and test move ranges in place and
``set_version('single')`` restores them.
"""
from __future__ import annotations

import gc
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import log
from hx_feats import HS_FEATS
from movefeat import MOVE_FEATS
from setmodel import DEFAULTS, Sampler, SetModel, fit_temperature, nll_of, predict_logits, smooth_targets


def _to_device(arr, device, out=None, chunk=1 << 22):
    """Copy a (rows, F) numpy float16 array chunk by chunk into ``out`` (a preallocated device tensor/slice)."""
    if out is None:
        out = torch.empty(arr.shape, dtype=torch.float16, device=device)
    if tuple(out.shape) != tuple(arr.shape):
        raise ValueError(f"shape {arr.shape} vs destination {tuple(out.shape)}")
    for a in range(0, arr.shape[0], chunk):
        out[a:a + chunk].copy_(torch.from_numpy(np.ascontiguousarray(arr[a:a + chunk], dtype=np.float16)))
    return out


def log_softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class PackedX:
    """Caches in the order [fit, expand, test] (as ``Experiment``); ``hs_path`` = hs_moves.npz in the same order."""

    def __init__(self, caches, hs_path, device, free_cpu=True):
        self.device = device
        self.base, offs, lens, tgt, gfe = [], [], [], [], []
        total, rows = 0, 0
        n_moves = sum(int(c.offsets[-1]) for c in caches)
        self.moves = torch.empty((n_moves, MOVE_FEATS), dtype=torch.float16, device=device)
        for c in caches:
            self.base.append(rows)
            m = int(c.offsets[-1])
            _to_device(c.moves, device, out=self.moves[total:total + m])
            tgt.append(torch.as_tensor(np.asarray(c.is_target, dtype=bool)))
            offs.append(torch.as_tensor(c.offsets[:-1] + total))
            lens.append(torch.as_tensor(c.offsets[1:] - c.offsets[:-1]))
            gfe.append(torch.as_tensor(c.game_feats))
            total += m
            rows += len(c.keys)
            if free_cpu:
                c.moves = None
                gc.collect()
        self.is_target = torch.cat(tgt).to(device)
        self.offsets = torch.cat(offs).to(device)
        self.lengths = torch.cat(lens).to(device)
        self.game_feats = torch.cat(gfe).to(device)
        with np.load(hs_path, allow_pickle=False) as z:
            single = z["single"]
            if single.shape != (n_moves, HS_FEATS):
                raise ValueError(f"hs_moves single {single.shape} does not match {n_moves} dense moves")
            self.ranges = {g: tuple(int(v) for v in z[f"range_{g}"]) for g in ("fit", "expand", "test")}
            if self.ranges["fit"] != (0, int(caches[0].offsets[-1])) or self.ranges["test"][1] != n_moves:
                raise ValueError("hs_moves ranges do not match the packed dense order")
            self.hs = _to_device(single, device)
            del single
            self.alt = {"single": {g: self.hs[a:b].clone() for g, (a, b) in self.ranges.items() if g != "expand"}}
            for m in ("m1", "m2"):
                self.alt[m] = {g: _to_device(z[f"{m}_{g}"], device) for g in ("fit", "test")}
        self.version = "single"
        gc.collect()

    def set_version(self, version):
        for g in ("fit", "test"):
            a, b = self.ranges[g]
            self.hs[a:b].copy_(self.alt[version][g])
        self.version = version

    def batch(self, questions):
        rows = torch.as_tensor(np.concatenate([np.asarray(q, dtype=np.int64) for q in questions]), device=self.device)
        qidx = torch.as_tensor(np.repeat(np.arange(len(questions)), [len(q) for q in questions]), device=self.device)
        lens = self.lengths[rows]
        L = int(lens.max().item())
        ar = torch.arange(L, device=self.device)
        mask = ar[None, :] < lens[:, None]
        idx = (self.offsets[rows][:, None] + ar[None, :]).clamp(max=self.moves.shape[0] - 1)
        x = torch.cat([self.moves[idx], self.hs[idx]], dim=-1).float() * mask[..., None]
        tgt = self.is_target[idx] & mask
        ng = torch.as_tensor([len(q) for q in questions], device=self.device, dtype=torch.float32)
        return x, mask, tgt, self.game_feats[rows], qidx, ng


class SetModelX(SetModel):
    def __init__(self, in_dim, d=128, layers=2, heads=4, ff=256, dropout=0.1):
        super().__init__(d, layers, heads, ff, dropout)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))


def train_one_x(packed, players, class_weight, val_questions, val_y, seed, in_dim, cfg=None, max_seconds=None):
    """``setmodel.train_one`` with the input width as a parameter (same schedule, smoothing, selection, T)."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = packed.device
    model = SetModelX(in_dim, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["dropout"]).to(dev)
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
    if packed.version != "single":
        raise RuntimeError("training must use the single-model hslft inputs")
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
            run += float(loss.item())
        vz = predict_logits(model, packed, val_questions)
        vnll = nll_of(vz, val_y)
        history.append({"epoch": epoch, "train_loss": run / steps_per_epoch, "val_nll": vnll,
                        "seconds": round(time.time() - t0, 1)})
        if vnll < best[0]:
            best = (vnll, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        if max_seconds and time.time() - t0 > max_seconds:
            log(f"HD seed {seed}: time budget hit at epoch {epoch}")
            break
    model.load_state_dict(best[1])
    vz = predict_logits(model, packed, val_questions)
    T = fit_temperature(vz, val_y)
    log(f"HD seed {seed}: best epoch {best[2]} val_nll {best[0]:.4f} T {T:.3f} ({time.time() - t0:.0f}s)")
    return model, T, {"best_epoch": best[2], "best_val_nll": best[0], "T": T,
                      "val_nll_calibrated": nll_of(vz, val_y, T), "history": history}


def predict_averaged(model, packed, questions, T):
    """M1 and M2 hslft inputs separately → softmax(z/T) each → mean log-posterior → renormalise; restores single."""
    lps = []
    for v in ("m1", "m2"):
        packed.set_version(v)
        lps.append(log_softmax_np(predict_logits(model, packed, questions) / T))
    packed.set_version("single")
    lp = np.mean(lps, axis=0)
    lp = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)
