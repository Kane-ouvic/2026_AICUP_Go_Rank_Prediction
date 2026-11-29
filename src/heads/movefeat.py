"""Per-move input features for the set model (head D)."""
from __future__ import annotations

import numpy as np

from common import NPROF
from gamestats import LEAD_CLIP, LOGP_FLOOR, PHASE_EDGES, _as_str, point_loss, target_color, winrate_loss

MAX_MOVES = 384
GAME_FEATS = 1   # log length only — no HD, komi or target colour (PLAN revision 5)
MOVE_FEATS = 5 * NPROF + 13


def move_features(rec):
    """(min(n, MAX_MOVES), MOVE_FEATS) float32, is_target (bool), game features (GAME_FEATS,)."""
    logp = np.asarray(rec["logp"], dtype=np.float64)
    n = logp.shape[0]
    ent = np.asarray(rec["entropy"], dtype=np.float64)
    top1 = np.asarray(rec["top1"], dtype=np.float64)
    wr = np.asarray(rec["winrate"], dtype=np.float64).reshape(-1)
    lead = np.asarray(rec["score_lead"], dtype=np.float64).reshape(-1)
    is_t = np.asarray(rec["is_target"], dtype=bool).reshape(-1)
    mover = _as_str(rec["mover"])
    gtp = _as_str(rec["gtp"])
    turn = np.asarray(rec["turn"], dtype=np.int64).reshape(-1) if "turn" in rec else np.arange(n)
    tcol = target_color(mover, is_t)
    is_pass = np.char.lower(gtp.astype(str)) == "pass"

    ok = np.isfinite(logp)
    lp = np.where(ok, np.maximum(logp, LOGP_FLOOR), LOGP_FLOOR)
    valid = ok.all(axis=1)
    cent = lp - lp.mean(axis=1, keepdims=True)
    e = np.where(np.isfinite(ent), ent, 0.0)
    lt = np.log(np.clip(np.where(np.isfinite(top1), top1, 1.0), 1e-9, 1.0))
    regret = np.clip(lp - lt, LOGP_FLOOR, 0.0)
    if "played_rank" in rec:
        prank = np.asarray(rec["played_rank"], dtype=np.float64)
        lrank = np.log1p(np.maximum(prank, 0.0)) / 3.0
    else:
        lrank = np.where(regret > -0.02, 0.0, np.log(2.0) / 3.0)
    loss = point_loss(lead)
    wl = winrate_loss(wr)
    sign = np.where(mover == tcol, 1.0, -1.0)
    tl = sign * lead
    twr = np.where(mover == tcol, wr, 1.0 - wr)
    fin = np.flatnonzero(np.isfinite(tl))
    # komi (from HD) shifts the whole lead/winrate trajectory: use changes since the first position
    tlead = np.clip(tl - (tl[fin[0]] if len(fin) else 0.0), -LEAD_CLIP, LEAD_CLIP)
    fw = np.flatnonzero(np.isfinite(twr))
    twr = twr - (twr[fw[0]] if len(fw) else 0.5)
    a, b = PHASE_EDGES
    cols = [
        lp / 5.0, cent, e / 3.0, regret / 5.0, lrank,
        is_t[:, None].astype(np.float64),
        is_pass[:, None].astype(np.float64),
        valid[:, None].astype(np.float64),
        (turn / 200.0)[:, None],
        (turn < a)[:, None].astype(np.float64),
        ((turn >= a) & (turn < b))[:, None].astype(np.float64),
        (turn >= b)[:, None].astype(np.float64),
        np.nan_to_num(np.clip(loss, -10, 40) / 10.0)[:, None],
        np.isfinite(loss)[:, None].astype(np.float64),
        np.nan_to_num(np.clip(wl, -1, 1))[:, None],
        np.nan_to_num(tlead / 20.0)[:, None],
        np.nan_to_num(twr)[:, None],
        np.isfinite(lead)[:, None].astype(np.float64),
    ]
    X = np.concatenate(cols, axis=1)
    if X.shape[1] != MOVE_FEATS:
        raise AssertionError(X.shape)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    g = np.asarray([np.log1p(n) / 6.0])
    keep = min(n, MAX_MOVES)
    return X[:keep].astype(np.float32), is_t[:keep], g.astype(np.float32)
