"""Per-game additive statistics from one dense per-move record.

Every block is a sum or a count, so the statistics of a question are the plain sum
of its games' vectors. ``qfeatures`` turns a summed vector into model features.

Conventions (t2-dense FORMAT): ``logp``/``entropy``/``top1`` are (moves, 17) under the
17 HumanSL profiles; ``winrate``/``score_lead`` come from rank_9d, side to move, for the
position *before* move t. The played move t therefore loses
``lead[t] + lead[t+1]`` points (after the move the opponent is to play).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from common import NPROF

PHASES = ("all", "open", "mid", "end")
PHASE_EDGES = (50, 150)          # open: t<50, mid: 50<=t<150, end: t>=150
SIDES = ("t", "o")
LOSS_EDGES = np.asarray([-np.inf, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, np.inf])
NBINS = len(LOSS_EDGES) - 1
LOSS_CLIP = (-10.0, 40.0)
LEAD_CLIP = 40.0
LOGP_FLOOR = -20.0
TOP1_RTOL = 0.02
HD_GROUPS = ("hd0", "hd1_tb", "hd1_tw")
RESULT_GROUPS = ("won", "lost")     # by the target's final rank_9d lead


class Layout:
    def __init__(self):
        self.blocks = OrderedDict()
        self.size = 0

    def add(self, name, width):
        if name in self.blocks:
            raise ValueError(name)
        self.blocks[name] = slice(self.size, self.size + width)
        self.size += width

    def __getitem__(self, name):
        return self.blocks[name]


def _build_layout() -> Layout:
    lay = Layout()
    lay.add("games", 1)
    lay.add("nmoves", 1)
    for s in SIDES:
        for ph in PHASES:
            lay.add(f"n_{s}_{ph}", 1)
            lay.add(f"L_{s}_{ph}", NPROF)
            lay.add(f"nl_{s}_{ph}", 1)
            lay.add(f"ls_{s}_{ph}", 1)
            lay.add(f"ls2_{s}_{ph}", 1)
            lay.add(f"lh_{s}_{ph}", NBINS)
        lay.add(f"H_{s}", NPROF)
        lay.add(f"M_{s}", NPROF)
        lay.add(f"R_{s}", NPROF)
        lay.add(f"T1_{s}", NPROF)
        lay.add(f"nw_{s}", 1)
        lay.add(f"ws_{s}", 1)
        lay.add(f"w1_{s}", 1)
        lay.add(f"w2_{s}", 1)
        lay.add(f"npass_{s}", 1)
        lay.add(f"wins_{s}", NPROF)
    # HD-derived blocks (hd1 … komi, Lo_hd*) stay in the statistics only for the A+HD ablation;
    # the default feature set never reads them (PLAN revision 5).
    for name in ("hd1", "tblack", "hd1_tb", "hd1_tw", "komi", "final_gain", "final_win", "n_final",
                 "mean_gain", "n_mlead"):
        lay.add(name, 1)
    for g in HD_GROUPS + RESULT_GROUPS:
        lay.add(f"Lo_{g}", NPROF)
        lay.add(f"no_{g}", 1)
    return lay


LAYOUT = _build_layout()
STAT_DIM = LAYOUT.size


def _as_str(a) -> np.ndarray:
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(a).tolist()])


def target_color(mover, is_target) -> str:
    mover = _as_str(mover)
    is_target = np.asarray(is_target, dtype=bool)
    colors = set(mover[is_target].tolist())
    if len(colors) != 1:
        raise ValueError("target colour must be unique and present")
    return colors.pop()


def point_loss(score_lead) -> np.ndarray:
    lead = np.asarray(score_lead, dtype=np.float64)
    out = np.full(lead.shape, np.nan)
    if len(lead) >= 2:
        out[:-1] = lead[:-1] + lead[1:]
    return out


def winrate_loss(winrate) -> np.ndarray:
    wr = np.asarray(winrate, dtype=np.float64)
    out = np.full(wr.shape, np.nan)
    if len(wr) >= 2:
        out[:-1] = wr[:-1] + wr[1:] - 1.0
    return out


def phase_masks(turn) -> dict:
    t = np.asarray(turn, dtype=np.int64)
    a, b = PHASE_EDGES
    return {"all": np.ones(len(t), bool), "open": t < a, "mid": (t >= a) & (t < b), "end": t >= b}


def game_stats(rec) -> np.ndarray:
    """One game's additive statistics vector (float64, ``STAT_DIM``)."""
    logp = np.asarray(rec["logp"], dtype=np.float64)
    n = logp.shape[0]
    if logp.ndim != 2 or logp.shape[1] != NPROF:
        raise ValueError("logp must be (moves, 17)")
    ent = np.asarray(rec["entropy"], dtype=np.float64)
    top1 = np.asarray(rec["top1"], dtype=np.float64)
    wr = np.asarray(rec["winrate"], dtype=np.float64).reshape(-1)
    lead = np.asarray(rec["score_lead"], dtype=np.float64).reshape(-1)
    is_t = np.asarray(rec["is_target"], dtype=bool).reshape(-1)
    mover = _as_str(rec["mover"])
    gtp = _as_str(rec["gtp"])
    turn = np.asarray(rec["turn"], dtype=np.int64).reshape(-1) if "turn" in rec else np.arange(n)
    if not (ent.shape == top1.shape == logp.shape and len(wr) == len(lead) == len(is_t) == len(mover) == n):
        raise ValueError("per-move arrays misaligned")
    hd = int(rec["hd"])
    komi = float(rec["komi"])
    tcol = target_color(mover, is_t)
    is_pass = np.char.lower(gtp.astype(str)) == "pass"

    v = np.zeros(STAT_DIM, dtype=np.float64)
    L = LAYOUT
    v[L["games"]] = 1.0
    v[L["nmoves"]] = n
    lp_ok = np.isfinite(logp).all(axis=1) & ~is_pass
    lp = np.maximum(np.where(np.isfinite(logp), logp, LOGP_FLOOR), LOGP_FLOOR)
    loss = point_loss(lead)
    wloss = winrate_loss(wr)
    phases = phase_masks(turn)
    ent_ok = np.isfinite(ent).all(axis=1)
    ltop1 = np.log(np.clip(np.where(np.isfinite(top1), top1, 1.0), 1e-9, 1.0))
    if "played_rank" in rec:
        prank = np.asarray(rec["played_rank"], dtype=np.float64)
        if prank.shape != logp.shape:
            raise ValueError("played_rank misaligned")
        match = prank == 0
        lrank = np.log1p(np.maximum(prank, 0.0))
    else:   # synthetic/legacy records without played_rank: top-1 by probability match
        match = np.isfinite(top1) & np.isfinite(logp) & (np.abs(np.exp(lp) - top1) <= TOP1_RTOL * np.maximum(top1, 1e-9))
        lrank = np.where(match, 0.0, np.log(2.0))
    for s, side in (("t", is_t), ("o", ~is_t)):
        for ph in PHASES:
            m = side & phases[ph] & lp_ok
            v[L[f"n_{s}_{ph}"]] = m.sum()
            v[L[f"L_{s}_{ph}"]] = lp[m].sum(axis=0)
            ml = side & phases[ph] & ~is_pass & np.isfinite(loss)
            x = np.clip(loss[ml], *LOSS_CLIP)
            v[L[f"nl_{s}_{ph}"]] = ml.sum()
            v[L[f"ls_{s}_{ph}"]] = x.sum()
            v[L[f"ls2_{s}_{ph}"]] = (x ** 2).sum()
            v[L[f"lh_{s}_{ph}"]] = np.histogram(loss[ml], bins=LOSS_EDGES)[0]
        m = side & lp_ok & ent_ok
        v[L[f"H_{s}"]] = np.where(m[:, None], ent, 0.0).sum(axis=0)
        m = side & lp_ok
        v[L[f"M_{s}"]] = (match & m[:, None]).sum(axis=0)
        v[L[f"R_{s}"]] = np.where(m[:, None], lrank, 0.0).sum(axis=0)
        v[L[f"T1_{s}"]] = np.where(m[:, None], ltop1, 0.0).sum(axis=0)
        mw = side & ~is_pass & np.isfinite(wloss)
        w = np.clip(wloss[mw], -1.0, 1.0)
        v[L[f"nw_{s}"]] = mw.sum()
        v[L[f"ws_{s}"]] = w.sum()
        v[L[f"w1_{s}"]] = (w > 0.1).sum()
        v[L[f"w2_{s}"]] = (w > 0.2).sum()
        v[L[f"npass_{s}"]] = (side & is_pass).sum()
        if v[L[f"n_{s}_all"]][0] > 0:
            v[L[f"wins_{s}"].start + int(np.argmax(v[L[f"L_{s}_all"]]))] = 1.0
    tb = tcol == "B"
    handicap = hd >= 1           # test/expansion are HD 0/1 only; HD>=2 folds into the HD1 group
    v[L["hd1"]] = float(handicap)
    v[L["tblack"]] = float(tb)
    v[L["hd1_tb"]] = float(handicap and tb)
    v[L["hd1_tw"]] = float(handicap and not tb)
    v[L["komi"]] = komi
    sign = np.where(mover == tcol, 1.0, -1.0)
    tlead = sign * lead
    ok = np.isfinite(tlead)
    if ok.any():
        idx = np.flatnonzero(ok)
        # komi (set from HD) shifts every lead by a constant; measure gains from the first position
        base = tlead[idx[0]]
        v[L["final_gain"]] = np.clip(tlead[idx[-1]] - base, -LEAD_CLIP, LEAD_CLIP)
        v[L["final_win"]] = float(tlead[idx[-1]] > 0)          # game result (komi included)
        v[L["n_final"]] = 1.0
        v[L["mean_gain"]] = np.clip(tlead[ok] - base, -LEAD_CLIP, LEAD_CLIP).mean()
        v[L["n_mlead"]] = 1.0
    group = "hd0" if not handicap else ("hd1_tb" if tb else "hd1_tw")
    v[L[f"Lo_{group}"]] = v[L["L_o_all"]]
    v[L[f"no_{group}"]] = v[L["n_o_all"]]
    if v[L["n_final"]][0] > 0:
        res = "won" if v[L["final_win"]][0] > 0 else "lost"
        v[L[f"Lo_{res}"]] = v[L["L_o_all"]]
        v[L[f"no_{res}"]] = v[L["n_o_all"]]
    if not np.isfinite(v).all():
        raise ValueError("non-finite game statistics")
    return v
