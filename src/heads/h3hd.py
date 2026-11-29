"""H3 variants with HD-aware opponent aggregation (PLAN revision 1): H3o (opponent from HD0 games only) and
H3s (HD1 opponent class log-likelihoods shifted by ±δ along the class axis before aggregation).

Inputs are the 88 additive per-game hslft base statistics (the first 88 columns of the HX cache, identical to
``hslft_feats.game_stats``) plus per-game HD and target colour from the dense index. HD and colour only decide how
opponent statistics are aggregated; no feature exposes an HD1 rate, flag or colour share (the opponent move-count
feature always uses all games).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hslft_feats import NC, PHASES, STAT_DIM, _slot
from hslft_feats import features as base_features

O_COUNT = [_slot("o", p)[0] for p in PHASES]
O_SUMS = [_slot("o", p)[1] for p in PHASES]
O_COLS = np.concatenate([[_slot("o", p)[0]] + list(range(_slot("o", p)[1].start, _slot("o", p)[1].stop))
                         for p in PHASES])
O_N_ALL = _slot("o", "all")[0]
LOG1P_NO_COL = 8 * NC + 1          # base feature layout: 80 centred means, log1p n_T, log1p n_O, level_T, level_O
DELTAS = (0.5, 1.0)


def shift_matrix(delta: float, sign: int) -> np.ndarray:
    """P with new = P @ old, new[k] = old evaluated at clamp(k + sign·δ, 0, 9) by linear interpolation."""
    P = np.zeros((NC, NC))
    for k in range(NC):
        pos = min(max(k + sign * delta, 0.0), NC - 1.0)
        i = int(np.floor(pos))
        f = pos - i
        P[k, i] += 1.0 - f
        if f > 0:
            P[k, min(i + 1, NC - 1)] += f
    return P


def shift_opponent(stats, hd, color, delta):
    """Per-game base statistics with HD1 games' opponent log-lik sums shifted (+δ target Black, −δ target White)."""
    S = np.array(stats, dtype=np.float64, copy=True)
    if delta == 0:
        return S
    for sign, col in ((+1, "B"), (-1, "W")):
        m = (np.asarray(hd) == 1) & (np.asarray(color) == col)
        if not m.any():
            continue
        P = shift_matrix(delta, sign)
        for sl in O_SUMS:
            S[np.ix_(m, np.arange(sl.start, sl.stop))] = S[m][:, sl] @ P.T
    return S


def question_stats(stats, hd, groups, mode):
    """Summed statistics per question. ``mode``: 'h3' (unchanged), 'o' (opponent block from HD0 games; fallback all).

    Returns (S, n_o_all) — the all-games opponent move count is returned separately for the count feature."""
    out = np.zeros((len(groups), STAT_DIM))
    n_o_all = np.zeros(len(groups))
    hd = np.asarray(hd)
    for i, rows in enumerate(groups):
        rows = np.asarray(rows, dtype=np.int64)
        S = stats[rows].sum(axis=0)
        n_o_all[i] = S[O_N_ALL]
        if mode == "o":
            r0 = rows[hd[rows] == 0]
            if len(r0):
                S[O_COLS] = stats[r0][:, O_COLS].sum(axis=0)
        out[i] = S
    return out, n_o_all


def features(stats, hd, color, groups, mode, delta=0.0):
    """84-d H3-definition features for ``mode`` ∈ {'h3', 'o', 's'} (rows of ``stats`` indexed by ``groups``)."""
    if mode == "s":
        st = shift_opponent(stats, hd, color, delta)
        S, n_o = question_stats(st, hd, groups, "h3")
    else:
        S, n_o = question_stats(stats, hd, groups, mode)
    X = base_features(S)
    X[:, LOG1P_NO_COL] = np.log1p(n_o)       # identical to H3 for 'h3'/'s'; all-games count for 'o'
    if not np.isfinite(X).all():
        raise ValueError("non-finite H3-variant features")
    return X


class GameMeta:
    """Per-game HD and target colour keyed by dense game key (from the dense index games.json)."""

    def __init__(self, dense_root, groups):
        self.hd, self.color, self.counts = {}, {}, {}
        for g in groups:
            entries = json.loads((Path(dense_root) / g / "index" / "games.json").read_text())
            c = {}
            for e in entries:
                k = str(e["game_key"])
                self.hd[k] = int(e["hd"])
                self.color[k] = str(e["target_color"])
                c[int(e["hd"])] = c.get(int(e["hd"]), 0) + 1
            self.counts[g] = c

    def arrays(self, keys):
        return (np.asarray([self.hd[k] for k in keys], dtype=np.int64),
                np.asarray([self.color[k] for k in keys]))


class VariantCache:
    """Base statistics (single / m1 / m2) from the HX cache, aligned with HD and colour."""

    def __init__(self, hx_cache_path, meta: GameMeta):
        with np.load(hx_cache_path, allow_pickle=False) as z:
            self.keys = {"single": z["keys"].astype(str), "m1": z["mkeys"].astype(str)}
            self.keys["m2"] = self.keys["m1"]
            self.stats = {"single": np.asarray(z["stats"][:, :STAT_DIM], dtype=np.float64),
                          "m1": np.asarray(z["stats_m1"][:, :STAT_DIM], dtype=np.float64),
                          "m2": np.asarray(z["stats_m2"][:, :STAT_DIM], dtype=np.float64)}
        self.row = {v: {k: i for i, k in enumerate(self.keys[v].tolist())} for v in ("single", "m1")}
        self.row["m2"] = self.row["m1"]
        self.meta = {v: meta.arrays(self.keys[v].tolist()) for v in ("single", "m1")}
        self.meta["m2"] = self.meta["m1"]

    def question_features(self, keys_per_question, version, mode, delta=0.0):
        row = self.row[version]
        groups = [[row[k] for k in ks] for ks in keys_per_question]
        hd, color = self.meta[version]
        return features(self.stats[version], hd, color, groups, mode, delta)

    def question_hd_share_and_color(self, keys_per_question):
        hd, color = self.meta["single"]
        row = self.row["single"]
        share, col = [], []
        for ks in keys_per_question:
            r = [row[k] for k in ks]
            share.append(float((hd[r] == 1).mean()))
            cs = set(color[r].tolist())
            col.append(cs.pop() if len(cs) == 1 else "mixed")
        return np.asarray(share), np.asarray(col)
