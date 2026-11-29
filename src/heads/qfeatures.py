"""Question-level features from summed per-game statistics (vectorised over rows).

``features(S)`` maps (rows, STAT_DIM) summed statistics to (rows, FEATURE_DIM). A single
game is a valid row too (head C uses exactly the same transform per game).
"""
from __future__ import annotations

import numpy as np

from common import NPROF
from gamestats import HD_GROUPS, LAYOUT, LOSS_CLIP, LOSS_EDGES, NBINS, PHASES, RESULT_GROUPS, SIDES

POST_TEMPS = (3.0, 10.0, 30.0)
_PIDX = np.arange(NPROF, dtype=np.float64) / (NPROF - 1)
# Finite stand-ins for the open-ended histogram bins when interpolating quantiles.
_QEDGES = LOSS_EDGES.copy()
_QEDGES[0], _QEDGES[-1] = LOSS_CLIP[0], LOSS_CLIP[1]


def _g(S, name):
    return S[:, LAYOUT[name]]


def _safe_div(a, b):
    b = np.asarray(b, dtype=np.float64)
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), 0.0)


def _hist_quantile(h, q):
    """Linear interpolation of quantile ``q`` from per-row bin counts (rows, NBINS)."""
    total = h.sum(axis=1)
    cdf = np.cumsum(h, axis=1)
    target = q * total
    idx = np.minimum((cdf < target[:, None]).sum(axis=1), NBINS - 1)
    prev = np.where(idx > 0, np.take_along_axis(cdf, np.maximum(idx - 1, 0)[:, None], 1)[:, 0], 0.0)
    cnt = np.take_along_axis(h, idx[:, None], 1)[:, 0]
    frac = _safe_div(target - prev, cnt)
    lo, hi = _QEDGES[idx], _QEDGES[idx + 1]
    out = lo + np.clip(frac, 0, 1) * (hi - lo)
    return np.where(total > 0, out, 0.0)


def _posterior_summary(Lsum, T):
    z = Lsum / T
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    mean = (p * _PIDX).sum(axis=1)
    ent = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)
    return mean, ent


def features(S, return_names=False, hd=False):
    """``hd=True`` adds the HD-derived block — only for the pre-registered A+HD ablation (OOF only)."""
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    cols, names = [], []

    def put(x, name):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
            nm = [name]
        else:
            nm = [f"{name}[{j}]" for j in range(x.shape[1])]
        cols.append(x)
        names.extend(nm)

    games = _g(S, "games")[:, 0]
    for s in SIDES:
        n_all = _g(S, f"n_{s}_all")[:, 0]
        mean_all = _safe_div(_g(S, f"L_{s}_all"), n_all[:, None])
        put(mean_all, f"mean_{s}_all")
        put(mean_all - mean_all.mean(axis=1, keepdims=True), f"cent_{s}_all")
        for ph in PHASES[1:]:
            n = _g(S, f"n_{s}_{ph}")[:, 0]
            m = _safe_div(_g(S, f"L_{s}_{ph}"), n[:, None])
            put(np.where(n[:, None] > 0, m - m.mean(axis=1, keepdims=True), 0.0), f"cent_{s}_{ph}")
            put(m.mean(axis=1), f"level_{s}_{ph}")
            put(_safe_div(n, n_all), f"frac_{s}_{ph}")
        for T in POST_TEMPS:
            mean, ent = _posterior_summary(_g(S, f"L_{s}_all"), T)
            put(np.where(n_all > 0, mean, 0.0), f"post_mean_{s}_T{int(T)}")
            put(np.where(n_all > 0, ent, 0.0), f"post_ent_{s}_T{int(T)}")
        put(_safe_div(_g(S, f"H_{s}"), n_all[:, None]), f"ent_{s}")
        put(_safe_div(_g(S, f"M_{s}"), n_all[:, None]), f"match_{s}")
        put(_safe_div(_g(S, f"R_{s}"), n_all[:, None]), f"lrank_{s}")
        put(_safe_div(_g(S, f"T1_{s}") - _g(S, f"L_{s}_all"), n_all[:, None]), f"regret_{s}")
        for ph in PHASES:
            nl = _g(S, f"nl_{s}_{ph}")[:, 0]
            mean = _safe_div(_g(S, f"ls_{s}_{ph}")[:, 0], nl)
            var = np.maximum(_safe_div(_g(S, f"ls2_{s}_{ph}")[:, 0], nl) - mean ** 2, 0.0)
            h = _g(S, f"lh_{s}_{ph}")
            put(mean, f"loss_mean_{s}_{ph}")
            put(np.sqrt(var), f"loss_std_{s}_{ph}")
            put(_safe_div(h[:, 6:].sum(axis=1), nl), f"loss_gt3_{s}_{ph}")
            put(_safe_div(h[:, 8:].sum(axis=1), nl), f"loss_gt10_{s}_{ph}")
            put(_hist_quantile(h, 0.5), f"loss_med_{s}_{ph}")
            put(_hist_quantile(h, 0.9), f"loss_p90_{s}_{ph}")
        nw = _g(S, f"nw_{s}")[:, 0]
        put(_safe_div(_g(S, f"ws_{s}")[:, 0], nw), f"wloss_mean_{s}")
        put(_safe_div(_g(S, f"w1_{s}")[:, 0], nw), f"wloss_gt01_{s}")
        put(_safe_div(_g(S, f"w2_{s}")[:, 0], nw), f"wloss_gt02_{s}")
        npass = _g(S, f"npass_{s}")[:, 0]
        put(_safe_div(npass, n_all + npass), f"pass_rate_{s}")
        put(_safe_div(_g(S, f"wins_{s}"), games[:, None]), f"wins_{s}")

    n_t = _g(S, "n_t_all")[:, 0]
    n_o = _g(S, "n_o_all")[:, 0]
    put(games, "num_games")
    put(np.log(np.maximum(games, 1.0)), "log_num_games")
    put(np.log1p(n_t), "log_n_t")
    put(np.log1p(n_o), "log_n_o")
    mean_len = _safe_div(_g(S, "nmoves")[:, 0], games)
    put(mean_len, "mean_len")
    put(np.log1p(mean_len), "log_mean_len")
    nf = _g(S, "n_final")[:, 0]
    put(_safe_div(_g(S, "final_gain")[:, 0], nf), "final_gain_mean")
    put(_safe_div(_g(S, "final_win")[:, 0], nf), "final_win_frac")
    put(_safe_div(_g(S, "mean_gain")[:, 0], _g(S, "n_mlead")[:, 0]), "mean_gain_mean")
    groups = RESULT_GROUPS
    if hd:
        # target colour is included here: its class signal comes only from the HD1 colour rule
        for name in ("hd1", "tblack", "hd1_tb", "hd1_tw", "komi"):
            put(_safe_div(_g(S, name)[:, 0], games), f"{name}_frac")
        groups = HD_GROUPS + RESULT_GROUPS
    for g in groups:
        n = _g(S, f"no_{g}")[:, 0]
        m = _safe_div(_g(S, f"Lo_{g}"), n[:, None])
        put(np.where(n[:, None] > 0, m - m.mean(axis=1, keepdims=True), 0.0), f"cent_o_{g}")
        put((n > 0).astype(np.float64), f"has_o_{g}")
        put(_safe_div(n, n_o), f"frac_o_{g}")
    X = np.concatenate(cols, axis=1)
    if not np.isfinite(X).all():
        raise ValueError("non-finite question features")
    return (X, names) if return_names else X


FEATURE_NAMES = features(np.ones((1, LAYOUT.size)), return_names=True)[1]
FEATURE_DIM = len(FEATURE_NAMES)
HD_FEATURE_NAMES = features(np.ones((1, LAYOUT.size)), return_names=True, hd=True)[1]
HD_TOKENS = ("hd1", "tblack", "hd1_tb", "hd1_tw", "komi", "hd0")
assert not any(t in n for n in FEATURE_NAMES for t in HD_TOKENS), "HD leaked into the default features"


def question_stats(game_stats, groups):
    """Sum per-game statistics over each question's game indices."""
    G = np.asarray(game_stats, dtype=np.float64)
    out = np.zeros((len(groups), G.shape[1]), dtype=np.float64)
    for i, idx in enumerate(groups):
        out[i] = G[np.asarray(idx, dtype=np.int64)].sum(axis=0)
    return out
