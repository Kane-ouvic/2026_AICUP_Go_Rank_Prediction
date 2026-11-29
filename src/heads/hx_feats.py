"""HX: richer question features from the hslft cross-fit per-move 10-class log-probs (t2-heads2 PLAN), and the
per-move hslft inputs of HD.

Every per-game statistic is a sum or a count, so a question's statistics are the plain sum of its games'
vectors and ``features_x`` is the single feature definition for training rows, synthetic questions, FIT
held-out rows and test questions.

Per-game statistics (``XSTAT_DIM`` = 273):
  * the 88 base statistics of ``hslft_feats.game_stats`` (→ the identical 84-d H3 features),
  * per side (target T / opponent O, all phases, valid moves): Σd² (10), #[δ_k>0] (9), #[argmax=c] (10),
    Σsoftmax (10), Σe, Σe² (2), histogram of e over 36 bins of [0, 9] (36),
  * target side per game: game present (1), per-game mean centred log-lik m_g (10), m_g² (10),
    one-hot argmax_c Σ_T ℓ (10).
Valid move = all 10 log-probs finite and not a pass; ℓ = max(logp, −30); d = ℓ − mean_c ℓ; e = Σ_c c·softmax(ℓ)_c;
δ_k = ℓ_{k+1} − ℓ_k.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import log, save_json, save_npz
from hslft_feats import NC, SIDES, STAT_DIM as BASE_DIM, _slot, dense_key, model_for
from hslft_feats import features as base_features
from hslft_feats import game_stats as base_game_stats

LOGP_FLOOR = -30.0
E_BINS = 36
E_EDGES = np.linspace(0.0, float(NC - 1), E_BINS + 1)
TAUS = (10.0, 30.0, 100.0)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
CLS = np.arange(NC, dtype=np.float64)
MAX_MOVES = 384                 # = movefeat.MAX_MOVES (dense per-move inputs are truncated there)
HS_FEATS = 12                   # HD per-move hslft inputs: d (10), level/5, valid


def _layout():
    lay, pos = OrderedDict(), BASE_DIM
    for s in SIDES:
        for name, w in (("S2", NC), ("V", NC - 1), ("A", NC), ("Q", NC), ("E1", 1), ("E2", 1), ("H", E_BINS)):
            lay[f"{name}_{s}"] = slice(pos, pos + w)
            pos += w
    for name, w in (("Gn", 1), ("G1", NC), ("G2", NC), ("GV", NC)):
        lay[name] = slice(pos, pos + w)
        pos += w
    return lay, pos


LAYOUT, XSTAT_DIM = _layout()
SIDE_FEATS = NC + (NC - 1) + NC + NC + 2 + len(QUANTILES) + 2 * len(TAUS)      # 52
XFEATURE_DIM = 84 + 2 * SIDE_FEATS + 2 * NC                                     # 208


def _str(a):
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(a).tolist()])


def valid_moves(rec):
    logp = np.asarray(rec["logp"], dtype=np.float64)
    if logp.ndim != 2 or logp.shape[1] != NC:
        raise ValueError("hslft logp must be (moves, 10)")
    gtp = _str(rec["gtp"])
    ok = np.isfinite(logp).all(axis=1) & (np.char.lower(gtp) != "pass")
    ell = np.maximum(np.where(np.isfinite(logp), logp, LOGP_FLOOR), LOGP_FLOOR)
    return ell, ok


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def game_stats_x(rec) -> np.ndarray:
    v = np.zeros(XSTAT_DIM)
    v[:BASE_DIM] = base_game_stats(rec)
    ell, ok = valid_moves(rec)
    is_t = np.asarray(rec["is_target"], dtype=bool).reshape(-1)
    for s, side in (("t", is_t), ("o", ~is_t)):
        L = ell[side & ok]
        if len(L) == 0:
            continue
        d = L - L.mean(axis=1, keepdims=True)
        q = _softmax(L)
        e = q @ CLS
        v[LAYOUT[f"S2_{s}"]] = (d ** 2).sum(axis=0)
        v[LAYOUT[f"V_{s}"]] = (np.diff(L, axis=1) > 0).sum(axis=0)
        v[LAYOUT[f"A_{s}"]] = np.bincount(L.argmax(axis=1), minlength=NC)
        v[LAYOUT[f"Q_{s}"]] = q.sum(axis=0)
        v[LAYOUT[f"E1_{s}"]] = e.sum()
        v[LAYOUT[f"E2_{s}"]] = (e ** 2).sum()
        v[LAYOUT[f"H_{s}"]] = np.histogram(np.clip(e, 0.0, NC - 1.0), bins=E_EDGES)[0]
    L = ell[is_t & ok]
    if len(L):
        g1 = (L - L.mean(axis=1, keepdims=True)).mean(axis=0)
        v[LAYOUT["Gn"]] = 1.0
        v[LAYOUT["G1"]] = g1
        v[LAYOUT["G2"]] = g1 ** 2
        gv = np.zeros(NC)
        gv[int(L.sum(axis=0).argmax())] = 1.0
        v[LAYOUT["GV"]] = gv
    return v


def _div(a, b):
    b = np.asarray(b, dtype=np.float64)
    if a.ndim == 2 and b.ndim == 1:
        b = b[:, None]
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), 0.0)


def hist_quantile(h, q, edges=E_EDGES):
    total = h.sum(axis=1)
    cdf = np.cumsum(h, axis=1)
    target = q * total
    nb = h.shape[1]
    idx = np.minimum((cdf < target[:, None]).sum(axis=1), nb - 1)
    prev = np.where(idx > 0, np.take_along_axis(cdf, np.maximum(idx - 1, 0)[:, None], 1)[:, 0], 0.0)
    cnt = np.take_along_axis(h, idx[:, None], 1)[:, 0]
    frac = _div(target - prev, cnt)
    out = edges[idx] + np.clip(frac, 0, 1) * (edges[idx + 1] - edges[idx])
    return np.where(total > 0, out, 0.0)


def _nb_summary(S1, tau):
    p = _softmax(S1 / tau)
    mean = (p * CLS).sum(axis=1) / (NC - 1)
    ent = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)
    return mean, ent


def features_x(S) -> np.ndarray:
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    cols = [base_features(S[:, :BASE_DIM])]
    for s in SIDES:
        i, sl = _slot(s, "all")
        n = S[:, i]
        has = (n > 0)[:, None]
        S1 = S[:, sl]
        mean = _div(S1, n)
        cm = mean - mean.mean(axis=1, keepdims=True)
        sd = np.sqrt(np.maximum(_div(S[:, LAYOUT[f"S2_{s}"]], n) - cm ** 2, 0.0))
        em = _div(S[:, LAYOUT[f"E1_{s}"]][:, 0], n)
        esd = np.sqrt(np.maximum(_div(S[:, LAYOUT[f"E2_{s}"]][:, 0], n) - em ** 2, 0.0))
        h = S[:, LAYOUT[f"H_{s}"]]
        qs = [hist_quantile(h, q) for q in QUANTILES]
        nb = []
        for tau in TAUS:
            m, e = _nb_summary(S1, tau)
            nb += [m, e]
        block = np.concatenate([sd, _div(S[:, LAYOUT[f"V_{s}"]], n), _div(S[:, LAYOUT[f"A_{s}"]], n),
                                _div(S[:, LAYOUT[f"Q_{s}"]], n), em[:, None], esd[:, None],
                                np.stack(qs, axis=1), np.stack(nb, axis=1)], axis=1)
        cols.append(np.where(has, block, 0.0))
    gn = S[:, LAYOUT["Gn"]][:, 0]
    g1 = _div(S[:, LAYOUT["G1"]], gn)
    gsd = np.sqrt(np.maximum(_div(S[:, LAYOUT["G2"]], gn) - g1 ** 2, 0.0))
    cols += [gsd, _div(S[:, LAYOUT["GV"]], gn)]
    X = np.concatenate(cols, axis=1)
    assert X.shape[1] == XFEATURE_DIM, X.shape
    return X


def move_inputs(rec, max_moves=MAX_MOVES) -> np.ndarray:
    """HD per-move hslft inputs (first ``max_moves`` moves, float16): centred log-lik (clip ±10), level/5, valid."""
    ell, ok = valid_moves(rec)
    X = np.zeros((len(ell), HS_FEATS))
    lev = ell.mean(axis=1)
    X[ok, :NC] = np.clip(ell[ok] - lev[ok, None], -10.0, 10.0)
    X[ok, NC] = lev[ok] / 5.0
    X[ok, NC + 1] = 1.0
    return X[:max_moves].astype(np.float16)


# --------------------------------------------------------------------------- cache build (compute node)
def read_game(path, group, stage_root):
    """One t2-hslft per-game file → (key, n_moves, source, rec, {version: logp}). Versions: avg, m1, m2 (if any).

    FIT/test files carry ``logp_m1``/``logp_m2``; expand games of val-150 players (source avg) get their
    single-model log-probs from t2-hslft's staging files (lengths and is_target must match)."""
    with np.load(path, allow_pickle=False) as z:
        rec = {k: z[k] for k in ("logp", "is_target", "turn", "gtp") if k in z.files}
        key = str(z["game_key"]) if "game_key" in z.files else Path(path).stem
        src = str(z["source"]) if "source" in z.files else ""
        per = {m: z[f"logp_{m}"] for m in ("m1", "m2") if f"logp_{m}" in z.files}
    if group not in ("fit", "test") and src == "avg" and stage_root and len(per) < 2:
        for m, tag in (("m1", "M1"), ("m2", "M2")):
            sp = Path(stage_root) / group / tag / f"{key}.npz"
            if sp.exists():
                with np.load(sp, allow_pickle=False) as zs:
                    if len(zs["logp"]) != len(rec["logp"]) or not np.array_equal(zs["is_target"], rec["is_target"]):
                        raise ValueError(f"staging mismatch {key}")
                    per[m] = zs["logp"]
    return key, len(rec["logp"]), src, rec, dict(per, avg=rec["logp"])


def single_version(group, src, player_id, available):
    """The single-model version used for training rows (H3 protocol, PLAN rev10)."""
    if group not in ("fit", "test") and src in ("M1", "M2"):
        return "avg"                      # the merged logp of an expand K-player IS its other-half model
    m = model_for(player_id)
    if m in available:
        return m
    if group in ("fit", "test"):
        raise ValueError("fit/test game lacks per-model log-probs")
    return "avg"                          # never expected (counted as avg_fallback)


def _one_x(args):
    path, group, stage_root, want_moves = args
    key, n, src, rec, per = read_game(path, group, stage_root)
    stats = {m: game_stats_x(dict(rec, logp=lp)) for m, lp in per.items()}
    moves = {m: move_inputs(dict(rec, logp=lp)) for m, lp in per.items()} if want_moves else None
    return key, n, src, stats, moves, np.asarray(rec["is_target"], dtype=bool)[:MAX_MOVES]


def build_hx(hslft_root, groups, dense_root, out_dir, stage_root=None, workers=None, split_json=None,
             dense_order=None, key_fn=dense_key):
    """Per-game HX statistics (+ per-move HD inputs aligned to a dense packed cache order).

    ``dense_order``: list of (group_name, keys, offsets, is_target) in the packed order of the HD caches
    ([fit, expand-merged, test]); per-move inputs are written in exactly that order and checked move by move.
    ``split_json`` (t2-hslft xfit_split.json): expand games with source M1 must belong to K2 players, source M2
    to K1 players, source avg to neither (val players)."""
    hslft_root, dense_root, out_dir = Path(hslft_root), Path(dense_root), Path(out_dir)
    stage_root = Path(stage_root) if stage_root else hslft_root.parent / "feats_xfit_stage"
    workers = workers or min(12, len(os.sched_getaffinity(0)))
    K1 = K2 = None
    if split_json:
        sp = json.loads(Path(split_json).read_text())
        K1, K2 = set(sp["K1"]), set(sp["K2"])
    want_moves = dense_order is not None
    keys, single, mkeys, m1, m2, report = [], [], [], [], [], {}
    mv_single, mv_m1, mv_m2, mv_tgt = {}, {}, {}, {}
    for g in groups:
        gd = hslft_root / g
        if not (gd / "manifest.json").exists():
            raise SystemExit(f"hslft group {g} has no manifest.json")
        files = sorted(gd.glob("*.npz"))
        dense = {e["game_key"]: e for e in json.loads((dense_root / g / "index" / "games.json").read_text())}
        bad, srcs, chosen, split_bad = 0, {}, {"own": 0, "m1": 0, "m2": 0, "avg_fallback": 0}, 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, n, src, st, mv, tgt in pool.map(_one_x, [(str(p), g, str(stage_root), want_moves) for p in files],
                                                     chunksize=64):
                dk = key_fn(g, key)
                e = dense.get(dk)
                if e is None or int(e["n_moves"]) != n:
                    bad += 1
                    continue
                pid = str(e["player_id"])
                if K1 is not None and g not in ("fit", "test"):
                    want = {"M1": pid in K2, "M2": pid in K1, "avg": pid not in K1 and pid not in K2}.get(src, False)
                    split_bad += int(not want)
                v = single_version(g, src, pid, st)
                chosen["own" if v == "avg" and src in ("M1", "M2") else ("avg_fallback" if v == "avg" else v)] += 1
                keys.append(dk)
                single.append(st[v])
                if g in ("fit", "test"):
                    mkeys.append(dk)
                    m1.append(st["m1"])
                    m2.append(st["m2"])
                if want_moves:
                    mv_single[dk] = mv[v]
                    mv_tgt[dk] = tgt
                    if g in ("fit", "test"):
                        mv_m1[dk], mv_m2[dk] = mv["m1"], mv["m2"]
                srcs[src] = srcs.get(src, 0) + 1
        report[g] = {"files": len(files), "mapped": len(files) - bad, "mismatch": bad, "dense_games": len(dense),
                     "sources": srcs, "single_version": chosen, "split_violations": split_bad}
        log(f"hx cache {g}: {report[g]}")
        if bad or len(files) != len(dense):
            raise SystemExit(f"hslft group {g}: {bad} unmapped/mismatched, {len(files)} files vs {len(dense)} dense")
        if split_bad:
            raise SystemExit(f"hslft group {g}: {split_bad} expand games whose model is not the other half")
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate dense keys across hslft groups")
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = save_npz(out_dir / "hx_cache.npz", keys=np.asarray(keys), stats=np.asarray(single),
                      mkeys=np.asarray(mkeys), stats_m1=np.asarray(m1), stats_m2=np.asarray(m2))
    info = {"groups": list(groups), "report": report, "hx_cache_sha256": digest, "xstat_dim": XSTAT_DIM,
            "xfeature_dim": XFEATURE_DIM}
    if want_moves:
        info["moves"] = write_moves(out_dir / "hs_moves.npz", dense_order, mv_single, mv_m1, mv_m2, mv_tgt)
    save_json(out_dir / "hx_cache.json", info)
    return info


def write_moves(path, dense_order, mv_single, mv_m1, mv_m2, mv_tgt):
    """Per-move inputs in the dense packed order; every game's length and is_target must match the dense cache."""
    single, mfit, mtest = [], {"m1": [], "m2": []}, {"m1": [], "m2": []}
    checked, ranges, total = 0, {}, 0
    for name, gkeys, offsets, is_t in dense_order:
        start = total
        for i, k in enumerate(gkeys):
            a, b = int(offsets[i]), int(offsets[i + 1])
            if k not in mv_single:
                raise SystemExit(f"per-move inputs missing for {name} game {i}")
            x = mv_single[k]
            if len(x) != b - a or not np.array_equal(mv_tgt[k], np.asarray(is_t[a:b], dtype=bool)):
                raise SystemExit(f"per-move alignment mismatch for {name} game {i}")
            single.append(x)
            if name in ("fit", "test"):
                for m in ("m1", "m2"):
                    (mfit if name == "fit" else mtest)[m].append((mv_m1 if m == "m1" else mv_m2)[k])
            checked += 1
            total += b - a
        ranges[name] = [start, total]
    arrays = {"single": np.concatenate(single)}
    for m in ("m1", "m2"):
        arrays[f"{m}_fit"] = np.concatenate(mfit[m])
        arrays[f"{m}_test"] = np.concatenate(mtest[m])
    for name, (a, b) in ranges.items():
        arrays[f"range_{name}"] = np.asarray([a, b], dtype=np.int64)
    if arrays["m1_fit"].shape[0] != ranges["fit"][1] - ranges["fit"][0] or \
            arrays["m1_test"].shape[0] != ranges["test"][1] - ranges["test"][0]:
        raise SystemExit("m1/m2 move blocks do not cover the fit/test ranges")
    digest = save_npz(path, **arrays)
    log(f"hs moves: {checked} games, {total} moves, ranges {ranges}")
    return {"games": checked, "moves": total, "ranges": ranges, "sha256": digest}


class HXCache:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.keys = z["keys"].astype(str)
            self.stats = {"single": np.asarray(z["stats"], dtype=np.float64)}
            self.mkeys = z["mkeys"].astype(str)
            for v in ("m1", "m2"):
                self.stats[v] = np.asarray(z[f"stats_{v}"], dtype=np.float64)
        self.row = {"single": {k: i for i, k in enumerate(self.keys.tolist())}}
        mrow = {k: i for i, k in enumerate(self.mkeys.tolist())}
        self.row["m1"] = self.row["m2"] = mrow

    def question_stats(self, dense_keys_per_question, version="single"):
        st, row = self.stats[version], self.row[version]
        S = np.zeros((len(dense_keys_per_question), XSTAT_DIM))
        for i, ks in enumerate(dense_keys_per_question):
            S[i] = st[[row[k] for k in ks]].sum(axis=0)     # KeyError = game not covered (must not happen)
        if not np.isfinite(S).all():
            raise ValueError(f"hx version {version} has non-finite statistics")
        return S

    def question_features(self, dense_keys_per_question, version="single"):
        X = features_x(self.question_stats(dense_keys_per_question, version))
        if not np.isfinite(X).all():
            raise ValueError("non-finite HX features")
        return X
