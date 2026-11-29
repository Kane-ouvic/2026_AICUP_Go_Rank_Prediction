"""Paired OOF comparison against the baseline posterior (wraps cursor eval_lib)."""
from __future__ import annotations

import numpy as np

import common  # noqa: F401  (puts eval_lib on sys.path)
from common import BUCKETS, NCLS, RANKS, normalize_rows
from eval_lib import bayes_decision, cluster_bootstrap, confusion, paired_bootstrap, utilities
from heads import weighted_nll

N_BOOT = 2000
SEED = 20261107


def compare(name, posterior, base_posterior, y, players, num_games, n_boot=N_BOOT, seed=SEED):
    p = normalize_rows(posterior)
    pb = normalize_rows(base_posterior)
    y = np.asarray(y, dtype=np.int64)
    players = np.asarray(players).astype(str)
    games = np.asarray(num_games, dtype=np.int64)
    pred, pred_b = bayes_decision(p), bayes_decision(pb)
    u, ub = utilities(y, pred), utilities(y, pred_b)
    out = {
        "name": name,
        "questions": int(len(y)),
        "utility": float(u.mean()),
        "baseline_utility": float(ub.mean()),
        "nll": weighted_nll(p, y),
        "baseline_nll": weighted_nll(pb, y),
        "utility_ci95": cluster_bootstrap(players, u, n_boot=n_boot, seed=seed),
        "gain": paired_bootstrap(players, u, ub, n_boot=n_boot, seed=seed),
        "exact_rate": float((pred == y).mean()),
        "off2_rate": float((np.abs(pred - y) >= 2).mean()),
        "low_conf_rate": float((p.max(axis=1) < 0.4).mean()),
        "by_num_games": {},
        "by_rank": {},
        "confusion_true_rows_pred_cols": confusion(y, pred),
        "pred_counts": np.bincount(pred, minlength=NCLS).tolist(),
    }
    for b in BUCKETS:
        m = games == b
        if m.sum() == 0:
            continue
        g = paired_bootstrap(players[m], u[m], ub[m], n_boot=n_boot, seed=seed)
        out["by_num_games"][str(b)] = {"questions": int(m.sum()), "utility": float(u[m].mean()),
                                        "baseline": float(ub[m].mean()), "gain": g["mean"],
                                        "gain_lo": g["lo"], "gain_hi": g["hi"]}
    for k in range(NCLS):
        m = y == k
        if m.sum() == 0:
            continue
        out["by_rank"][RANKS[k]] = {"questions": int(m.sum()), "utility": float(u[m].mean()),
                                     "baseline": float(ub[m].mean()), "gain": float((u[m] - ub[m]).mean())}
    lo = out["gain"]["lo"]
    mean = out["gain"]["mean"]
    out["verdict"] = "strong" if lo > 0 else ("weak" if mean > 0 else "reject")
    return out


def short_row(rep):
    g = rep["gain"]
    b = rep["by_num_games"]
    r = rep["by_rank"]
    return {
        "name": rep["name"], "utility": round(rep["utility"], 4), "gain": round(g["mean"], 4),
        "ci": [round(g["lo"], 4), round(g["hi"], 4)], "verdict": rep["verdict"], "nll": round(rep["nll"], 4),
        "b5": round(b.get("5", {}).get("gain", np.nan), 4), "b10": round(b.get("10", {}).get("gain", np.nan), 4),
        "b15": round(b.get("15", {}).get("gain", np.nan), 4), "b20": round(b.get("20", {}).get("gain", np.nan), 4),
        "1D": round(r.get("1D", {}).get("utility", np.nan), 3), "2D": round(r.get("2D", {}).get("utility", np.nan), 3),
        "3D": round(r.get("3D", {}).get("utility", np.nan), 3),
    }


def uniform_prior(posterior, prior):
    """Divide by the training class frequency and renormalise (uniform test prior)."""
    pi = np.clip(np.asarray(prior, dtype=np.float64), 1e-6, None)   # only bites if a class is absent
    p = normalize_rows(posterior) / pi[None, :]
    return p / p.sum(axis=1, keepdims=True)


def uniform_prior_oof(posterior, y, folds):
    """OOF version: fold k divides by the class frequency of the other folds."""
    y = np.asarray(y, dtype=np.int64)
    folds = np.asarray(folds)
    out = np.zeros_like(np.asarray(posterior, dtype=np.float64))
    for k in np.unique(folds):
        held = folds == k
        pi = np.bincount(y[~held], minlength=NCLS).astype(np.float64)
        out[held] = uniform_prior(np.asarray(posterior)[held], pi / pi.sum())
    return out


def balanced_subsample(utils, y, per_class=40, reps=200, seed=20261108):
    """t2-quick's balanced view: ``per_class`` questions per class without replacement, ``reps`` times.

    ``utils``: {name: per-question utility}. Returns per-name mean utility and per-pair gains."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int64)
    by = [np.flatnonzero(y == k) for k in range(NCLS)]
    names = list(utils)
    U = np.stack([np.asarray(utils[n], dtype=np.float64) for n in names])
    means = np.zeros((reps, len(names)))
    for r in range(reps):
        idx = np.concatenate([rng.choice(ix, size=min(per_class, len(ix)), replace=False) for ix in by if len(ix)])
        means[r] = U[:, idx].mean(axis=1)
    return {"names": names, "mean": dict(zip(names, means.mean(axis=0).tolist())), "draws": means,
            "per_class": per_class, "reps": reps, "seed": seed}


def subsample_gain(bal, a, b):
    d = bal["draws"][:, bal["names"].index(a)] - bal["draws"][:, bal["names"].index(b)]
    return {"gain": float(d.mean()), "p2.5": float(np.quantile(d, 0.025)), "p97.5": float(np.quantile(d, 0.975)),
            "frac_positive": float((d > 0).mean())}


def reweighted_gain(players, u_cand, u_ref, y, prior, n_boot=N_BOOT, seed=SEED):
    """Class-uniform view: weights 0.1/π_y, player-cluster weighted bootstrap of the weighted mean gain."""
    players = np.asarray(players).astype(str)
    y = np.asarray(y, dtype=np.int64)
    w = (1.0 / NCLS) / np.asarray(prior, dtype=np.float64)[y]
    d = np.asarray(u_cand, dtype=np.float64) - np.asarray(u_ref, dtype=np.float64)
    uniq, inv = np.unique(players, return_inverse=True)
    wd = np.bincount(inv, weights=w * d, minlength=len(uniq))
    ws = np.bincount(inv, weights=w, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    draws = wd[pick].sum(axis=1) / ws[pick].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float((w * d).sum() / w.sum()), "lo": float(lo), "hi": float(hi), "n_boot": n_boot,
            "players": int(len(uniq))}


def reweighted_utility(u, y, prior):
    w = (1.0 / NCLS) / np.asarray(prior, dtype=np.float64)[np.asarray(y, dtype=np.int64)]
    return float((w * np.asarray(u, dtype=np.float64)).sum() / w.sum())


def per_question_utility(posterior, y):
    return utilities(np.asarray(y, dtype=np.int64), bayes_decision(normalize_rows(posterior)))
