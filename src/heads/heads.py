"""Heads A (LR), B (LightGBM), C (naive Bayes over games), E (log-linear pooling), F (EM prior)."""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch.nn import functional as F

from common import BUCKETS, NCLS, bucket_of, log, player_split

FAST = bool(os.environ.get("T2H_FAST"))          # synthetic smoke tests only
L2_GRID = (1e-3, 1e-2) if FAST else (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def weighted_nll(p, y, w=None):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    ll = -np.log(p[np.arange(len(y)), np.asarray(y, dtype=np.int64)])
    if w is None:
        return float(ll.mean())
    w = np.asarray(w, dtype=np.float64)
    return float((w * ll).sum() / w.sum())


# --------------------------------------------------------------------------- A: LR
class Standardizer:
    def __init__(self, X, w=None):
        X = np.asarray(X, dtype=np.float64)
        if w is None:
            self.mean = X.mean(axis=0)
            self.std = X.std(axis=0)
        else:
            w = np.asarray(w, dtype=np.float64) / np.sum(w)
            self.mean = (w[:, None] * X).sum(axis=0)
            self.std = np.sqrt((w[:, None] * (X - self.mean) ** 2).sum(axis=0))
        self.std = np.where(self.std > 1e-8, self.std, 1.0)

    def __call__(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std


def fit_lr(X, y, w=None, l2=1e-3, iters=None, init=None, scaler=None):
    """Weighted L2 multinomial LR on standardised inputs (LBFGS, float64)."""
    dev = _device()
    iters = iters or (60 if FAST else 300)
    scaler = scaler or Standardizer(X, w)
    Xs = torch.as_tensor(scaler(X), dtype=torch.float64, device=dev)
    yt = torch.as_tensor(np.asarray(y, dtype=np.int64), device=dev)
    wt = torch.ones(len(y), dtype=torch.float64, device=dev) if w is None else \
        torch.as_tensor(np.asarray(w, dtype=np.float64), device=dev)
    wt = wt / wt.sum()
    D = Xs.shape[1]
    W0 = np.zeros((D, NCLS)) if init is None else init["W"]
    b0 = np.zeros(NCLS) if init is None else init["b"]
    W = torch.tensor(W0, dtype=torch.float64, device=dev, requires_grad=True)
    b = torch.tensor(b0, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        z = Xs @ W + b
        loss = (F.cross_entropy(z, yt, reduction="none") * wt).sum() + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"W": W.detach().cpu().numpy(), "b": b.detach().cpu().numpy(), "scaler": scaler, "l2": l2}


def predict_lr(model, X, log=False):
    z = model["scaler"](X) @ model["W"] + model["b"]
    z = z - z.max(axis=1, keepdims=True)
    if log:
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def select_l2_and_fit(X, y, w, players, is_fit, grid=L2_GRID, salt="A-inner"):
    """Inner 2-fold (player hash) NLL on the fit-pool rows chooses l2; refit on everything.

    Also returns the inner out-of-fold log-posteriors of the fit rows for the chosen l2
    (used for the per-bucket temperature)."""
    half = player_split(players, salt, 0.5)
    scores = {l2: [] for l2 in grid}
    inner = {l2: np.full((len(y), NCLS), np.nan) for l2 in grid}
    for h in (False, True):
        val = is_fit & (half == h)
        trn = ~val
        if val.sum() == 0 or trn.sum() == 0:
            continue
        scaler = Standardizer(X[trn], w[trn])
        init = None
        for l2 in sorted(grid, reverse=True):          # warm start strong → weak penalty
            m = fit_lr(X[trn], y[trn], w[trn], l2=l2, init=init, scaler=scaler)
            init = m
            lp = predict_lr(m, X[val], log=True)
            inner[l2][val] = lp
            scores[l2].append(weighted_nll(np.exp(lp), y[val]))
    mean = {l2: float(np.mean(v)) if v else math.inf for l2, v in scores.items()}
    best = min(mean, key=mean.get)
    model = fit_lr(X, y, w, l2=best)
    return model, {"l2": best, "inner_nll": mean}, inner[best]


def fit_bucket_temperature(logp, num_games, y, l2=1e-2, iters=100):
    """Per num_games bucket inverse temperature on log-posteriors (NLL, shrunk toward 1)."""
    z = torch.as_tensor(np.asarray(logp, dtype=np.float64))
    b = torch.as_tensor(bucket_of(num_games), dtype=torch.long)
    yt = torch.as_tensor(np.asarray(y, dtype=np.int64))
    lt = torch.zeros(len(BUCKETS), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt], lr=0.5, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z * torch.exp(lt)[b][:, None], yt) + l2 * (lt ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return np.exp(lt.detach().numpy())


def apply_bucket_temperature(beta, p, num_games):
    z = np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-300, None)) * np.asarray(beta)[bucket_of(num_games)][:, None]
    z = z - z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- B: LightGBM
LGB_PARAMS = {
    "objective": "multiclass", "num_class": NCLS, "learning_rate": 0.03, "num_leaves": 15,
    "min_data_in_leaf": 50, "feature_fraction": 0.3, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 1.0, "max_bin": 127, "verbose": -1, "num_threads": int(os.environ.get("T2H_LGB_THREADS", "12")),
    "seed": 20261108,
    "deterministic": True, "force_row_wise": True,
}


def fit_lgb(X, y, w, players, is_fit, max_rounds=3000, patience=100, salt="B-inner", params=None):
    """Early stopping on 15% of the fit-pool players; refit on all rows with best_iter.

    Returns (model, info, val_mask, val_posterior) — the early-stopped model's inner predictions."""
    import lightgbm as lgb
    params = dict(LGB_PARAMS, **(params or {}))
    if FAST:
        max_rounds, patience = min(max_rounds, 40), min(patience, 10)
        params.update(num_threads=2, min_data_in_leaf=5)
    val = is_fit & player_split(players, salt, 0.15)
    trn = ~val
    dtr = lgb.Dataset(X[trn], label=y[trn], weight=w[trn], free_raw_data=False)
    dva = lgb.Dataset(X[val], label=y[val], weight=w[val], reference=dtr, free_raw_data=False)
    booster = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(patience, verbose=False)])
    best = int(booster.best_iteration or max_rounds)
    pval = predict_lgb(booster, X[val], num_iteration=best)
    full = lgb.train(params, lgb.Dataset(X, label=y, weight=w), num_boost_round=best)
    return full, {"best_iter": best, "inner_val_rows": int(val.sum())}, val, pval


def predict_lgb(model, X, num_iteration=None):
    p = np.asarray(model.predict(X, num_iteration=num_iteration), dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- C: naive Bayes over games
def nb_scores(game_logp, groups, log_prior):
    """Σ_g [log p(c|g) − log π(c)] per question; ``groups`` are row-index lists into game_logp."""
    out = np.zeros((len(groups), NCLS))
    lr = game_logp - log_prior[None, :]
    for i, idx in enumerate(groups):
        out[i] = lr[np.asarray(idx, dtype=np.int64)].sum(axis=0)
    return out


def fit_nb_calibration(scores, num_games, y, w=None, l2=1e-3, iters=300):
    """softmax(α_bucket · s + β): 4 positive temperatures and 10 class biases (NLL, LBFGS)."""
    s = torch.as_tensor(scores, dtype=torch.float64)
    b_idx = torch.as_tensor(bucket_of(num_games), dtype=torch.long)
    yt = torch.as_tensor(np.asarray(y, dtype=np.int64))
    wt = torch.ones(len(y), dtype=torch.float64) if w is None else torch.as_tensor(w, dtype=torch.float64)
    wt = wt / wt.sum()
    log_alpha = torch.full((len(BUCKETS),), math.log(0.3), dtype=torch.float64, requires_grad=True)
    beta = torch.zeros(NCLS, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_alpha, beta], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = torch.exp(log_alpha)[b_idx][:, None] * s + beta
        loss = (F.cross_entropy(z, yt, reduction="none") * wt).sum() + l2 * (beta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"alpha": torch.exp(log_alpha).detach().numpy(), "beta": beta.detach().numpy()}


def apply_nb_calibration(cal, scores, num_games):
    z = cal["alpha"][bucket_of(num_games)][:, None] * scores + cal["beta"]
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- E: log-linear pooling
def fit_pool(logps, y, l2=1e-3, iters=300):
    """``logps``: (n, M, 10) member log-posteriors. Returns weights (M,) and bias (10,)."""
    L = torch.as_tensor(np.asarray(logps, dtype=np.float64))
    yt = torch.as_tensor(np.asarray(y, dtype=np.int64))
    M = L.shape[1]
    w = torch.full((M,), 1.0 / M, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(NCLS, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = (L * w[None, :, None]).sum(dim=1) + b
        loss = F.cross_entropy(z, yt) + l2 * ((w ** 2).sum() + (b ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return {"w": w.detach().numpy(), "b": b.detach().numpy()}


def apply_pool(pool, logps):
    z = (np.asarray(logps, dtype=np.float64) * pool["w"][None, :, None]).sum(axis=1) + pool["b"]
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- F: EM label shift
def em_prior(posterior, train_prior, lam=50.0, iters=200, tol=1e-8):
    """Saerens et al. EM for a shifted class prior, Dirichlet-smoothed toward ``train_prior``."""
    p = np.clip(np.asarray(posterior, dtype=np.float64), 1e-12, None)
    p = p / p.sum(axis=1, keepdims=True)
    base = np.asarray(train_prior, dtype=np.float64)
    base = base / base.sum()
    pi = base.copy()
    adj = p
    for it in range(iters):
        adj = p * (pi / base)[None, :]
        adj /= adj.sum(axis=1, keepdims=True)
        new = (adj.sum(axis=0) + lam * base) / (len(p) + lam)
        if np.max(np.abs(new - pi)) < tol:
            pi = new
            break
        pi = new
    adj = p * (pi / base)[None, :]
    adj /= adj.sum(axis=1, keepdims=True)
    return adj, pi, it + 1


def log_post(p):
    return np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, None))


def describe(name, info):
    log(f"{name}: " + ", ".join(f"{k}={v}" for k, v in info.items() if not isinstance(v, dict)))
