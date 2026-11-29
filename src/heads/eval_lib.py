"""Official Task2 utility, utility-Bayes decisions, and player-cluster bootstrap.

Question-weighted means match the official average over questions. Uncertainty
resamples players (all of a player's questions stay together). No I/O.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJACENT = math.exp(-1.0)
GAME_BUCKETS = (5, 10, 15, 20)


def question_utility(true_idx, pred_idx) -> float:
    gap = abs(int(true_idx) - int(pred_idx))
    if gap == 0:
        return 1.0
    if gap == 1:
        return ADJACENT
    return 0.0


def bayes_scores(posterior) -> np.ndarray:
    """Return ``p_k + e^{-1}(p_{k-1}+p_{k+1})`` with missing neighbours as 0."""
    p = np.asarray(posterior, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[1] != 10:
        raise ValueError("posterior must be (..., 10)")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("posterior must be finite and non-negative")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("posterior rows must sum to 1")
    scores = p.copy()
    scores[:, :-1] += ADJACENT * p[:, 1:]
    scores[:, 1:] += ADJACENT * p[:, :-1]
    return scores


def bayes_decision(posterior) -> np.ndarray:
    return bayes_scores(posterior).argmax(axis=1).astype(np.int64)


def utilities(true_idx, pred_idx) -> np.ndarray:
    y = np.asarray(true_idx, dtype=np.int64)
    pred = np.asarray(pred_idx, dtype=np.int64)
    if y.shape != pred.shape or y.ndim != 1:
        raise ValueError("true and pred must be 1-d and aligned")
    if np.any((y < 0) | (y > 9) | (pred < 0) | (pred > 9)):
        raise ValueError("class index out of range")
    gap = np.abs(y - pred)
    out = np.zeros(len(y), dtype=np.float64)
    out[gap == 0] = 1.0
    out[gap == 1] = ADJACENT
    return out


def _groups(player_ids, *columns):
    buckets = defaultdict(list)
    for row in zip(player_ids, *columns):
        buckets[str(row[0])].append(row[1:])
    keys = list(buckets)
    blocks = []
    for key in keys:
        cols = list(zip(*buckets[key]))
        blocks.append(tuple(np.asarray(c) for c in cols))
    return blocks


def _question_mean(blocks, column=0):
    if not blocks:
        raise ValueError("empty sample")
    parts = [block[column] for block in blocks]
    return float(np.concatenate(parts).mean())


def cluster_bootstrap(player_ids, values, n_boot=2000, seed=20261107):
    """Question-weighted mean and 95% CI, resampling players with replacement."""
    values = np.asarray(values, dtype=np.float64)
    if len(player_ids) != len(values):
        raise ValueError("player ids and values misaligned")
    if not isinstance(n_boot, int) or n_boot < 2000:
        raise ValueError("n_boot must be an int >= 2000")
    blocks = _groups(player_ids, values)
    point = _question_mean(blocks)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    n = len(blocks)
    for i in range(n_boot):
        pick = rng.integers(0, n, n)
        draws[i] = _question_mean([blocks[j] for j in pick])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "players": n, "questions": int(len(values)),
            "n_boot": n_boot, "seed": seed}


def paired_bootstrap(player_ids, candidate, baseline, n_boot=2000, seed=20261107):
    """CI for the question-weighted mean of ``candidate - baseline``, clustered by player."""
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    if len(delta) != len(player_ids):
        raise ValueError("paired values misaligned")
    out = cluster_bootstrap(player_ids, delta, n_boot=n_boot, seed=seed)
    out["comparison"] = "candidate_minus_baseline"
    return out


def confusion(true_idx, pred_idx) -> list:
    y = np.asarray(true_idx, dtype=np.int64)
    pred = np.asarray(pred_idx, dtype=np.int64)
    table = np.zeros((10, 10), dtype=np.int64)
    np.add.at(table, (y, pred), 1)
    return table.tolist()


def _slice_report(y, pred, posterior):
    u = utilities(y, pred)
    gap = np.abs(y - pred)
    conf = posterior.max(axis=1)
    exact = gap == 0
    adjacent = gap == 1
    off = gap >= 2
    headroom_exact = float((1.0 - u).sum())
    headroom_to_adjacent = float(np.where(off, ADJACENT - u, 0.0).sum())
    return {
        "questions": int(len(y)),
        "utility": float(u.mean()) if len(y) else None,
        "exact_rate": float(exact.mean()) if len(y) else None,
        "adjacent_rate": float(adjacent.mean()) if len(y) else None,
        "off_by_2plus_rate": float(off.mean()) if len(y) else None,
        "low_confidence_rate": float((conf < 0.4).mean()) if len(y) else None,
        "utility_if_all_exact_gain": headroom_exact / len(y) if len(y) else None,
        "utility_if_off2_become_adjacent_gain": headroom_to_adjacent / len(y) if len(y) else None,
    }


def summarize(true_idx, pred_idx, num_games, posterior, player_ids, n_boot=2000, seed=20261107):
    y = np.asarray(true_idx, dtype=np.int64)
    pred = np.asarray(pred_idx, dtype=np.int64)
    games = np.asarray(num_games)
    posterior = np.asarray(posterior, dtype=np.float64)
    if not (len(y) == len(pred) == len(games) == len(posterior) == len(player_ids)):
        raise ValueError("columns misaligned")
    bayes_scores(posterior)  # validate
    overall = _slice_report(y, pred, posterior)
    overall["utility_ci95"] = cluster_bootstrap(player_ids, utilities(y, pred), n_boot=n_boot, seed=seed)
    by_games = {}
    for bucket in GAME_BUCKETS:
        mask = games == bucket
        by_games[str(bucket)] = _slice_report(y[mask], pred[mask], posterior[mask])
    other = ~np.isin(games, GAME_BUCKETS)
    by_games["other"] = _slice_report(y[other], pred[other], posterior[other])
    by_rank = {RANKS[k]: _slice_report(y[y == k], pred[y == k], posterior[y == k]) for k in range(10)}
    return {
        "overall": overall,
        "by_num_games": by_games,
        "by_rank": by_rank,
        "confusion_true_rows_pred_cols": confusion(y, pred),
        "ranks": list(RANKS),
        "decision": "utility_bayes",
    }
