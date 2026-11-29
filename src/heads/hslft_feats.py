"""hslft per-move 10-class log-probs → additive per-game statistics → 84-d question features (PLAN rev7 G3).

Feature definition = t2-hslft member_schema.json: for target (T) and opponent (O) non-pass moves, the
class-centred mean log-prob overall and in phases [0,50), [50,150), [150,∞) (80), log1p move counts (2),
mean uncentred log-prob level (2).

Key mapping to t2-dense game keys (checked against the dense index move counts, never assumed):
  fit  ``fit-<f>-<r>``          → ``tr-<f>-<r+2>``   (hslft rows are 0-based data rows, dense uses CSV line numbers)
  test ``test-<qid>-<slot>``    → ``te-<qid>-<slot>``
  expand* keys are already ``tr-<f>-<r>``.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import log, save_json, save_npz

NC = 10
PHASES = ("all", "open", "mid", "end")
PH_EDGES = (50, 150)
SIDES = ("t", "o")
STAT_DIM = len(SIDES) * len(PHASES) * (1 + NC)
FEATURE_DIM = len(SIDES) * len(PHASES) * NC + 4


def _slot(s, p):
    i = (SIDES.index(s) * len(PHASES) + PHASES.index(p)) * (1 + NC)
    return i, slice(i + 1, i + 1 + NC)


def game_stats(rec) -> np.ndarray:
    logp = np.asarray(rec["logp"], dtype=np.float64)
    if logp.ndim != 2 or logp.shape[1] != NC:
        raise ValueError("hslft logp must be (moves, 10)")
    n = len(logp)
    is_t = np.asarray(rec["is_target"], dtype=bool).reshape(-1)
    turn = np.asarray(rec["turn"], dtype=np.int64).reshape(-1) if "turn" in rec else np.arange(n)
    gtp = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(rec["gtp"]).tolist()])
    ok = np.isfinite(logp).all(axis=1) & (np.char.lower(gtp) != "pass")
    a, b = PH_EDGES
    masks = {"all": np.ones(n, bool), "open": turn < a, "mid": (turn >= a) & (turn < b), "end": turn >= b}
    v = np.zeros(STAT_DIM)
    for s, side in (("t", is_t), ("o", ~is_t)):
        for p in PHASES:
            m = side & ok & masks[p]
            i, sl = _slot(s, p)
            v[i] = m.sum()
            v[sl] = np.maximum(logp[m], -30.0).sum(axis=0)
    return v


def features(S) -> np.ndarray:
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    cols = []
    for s in SIDES:
        for p in PHASES:
            i, sl = _slot(s, p)
            n = S[:, i:i + 1]
            m = np.where(n > 0, S[:, sl] / np.where(n > 0, n, 1.0), 0.0)
            cols.append(np.where(n > 0, m - m.mean(axis=1, keepdims=True), 0.0))
    levels = []
    for s in SIDES:
        i, sl = _slot(s, "all")
        n = S[:, i]
        cols.append(np.log1p(n)[:, None])
        levels.append(np.where(n > 0, S[:, sl].sum(axis=1) / (NC * np.where(n > 0, n, 1.0)), 0.0)[:, None])
    X = np.concatenate(cols + levels, axis=1)
    assert X.shape[1] == FEATURE_DIM
    return X


def dense_key(group, key):
    if group == "fit":
        pre, f, r = key.split("-")
        if pre != "fit":
            raise ValueError(key)
        return f"tr-{f}-{int(r) + 2}"
    if group == "test":
        if not key.startswith("test-"):
            raise ValueError(key)
        return "te-" + key[len("test-"):]
    return key


def _one(args):
    """Stats for every available version of one game: avg (merged ``logp``), m1, m2.

    Expand games of val-150 players are merged as an M1/M2 average; their single-model log-probs are
    read back from t2-hslft's staging files (same game: lengths and is_target must match)."""
    path, group, stage_root = args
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
    out = {"avg": game_stats(rec)}
    for m in ("m1", "m2"):
        out[m] = game_stats(dict(rec, logp=per[m])) if m in per else np.full(STAT_DIM, np.nan)
    return key, len(rec["logp"]), src, out


def model_for(player_id) -> str:
    """Deterministic per-player single-model choice (val-150 expand players, FIT/test training rows)."""
    from common import stable_hash
    return "m1" if stable_hash(str(player_id), "H3-model") % 2 == 0 else "m2"


def build_cache(hslft_root, groups, dense_root, out_path, workers=None, stage_root=None):
    """Per-game hslft statistics keyed by dense game key; fails on any unmapped key or move-count mismatch.

    Stores ``stats`` (single-model training version), ``stats_m1``, ``stats_m2`` (NaN where unavailable) and
    ``stats_avg``. Single version: expand M1/M2 games → their own model; expand val-player games and FIT/test →
    M1 or M2 chosen by player (``model_for``)."""
    hslft_root, dense_root = Path(hslft_root), Path(dense_root)
    stage_root = Path(stage_root) if stage_root else hslft_root.parent / "feats_xfit_stage"
    workers = workers or min(12, len(os.sched_getaffinity(0)))
    keys, single, m1, m2, avg, report = [], [], [], [], [], {}
    for g in groups:
        gd = hslft_root / g
        if not (gd / "manifest.json").exists():
            raise SystemExit(f"hslft group {g} has no manifest.json")
        files = sorted(p for p in gd.glob("*.npz"))
        dense = {e["game_key"]: e for e in json.loads((dense_root / g / "index" / "games.json").read_text())}
        bad, srcs, chosen = 0, {}, {"own": 0, "m1": 0, "m2": 0, "avg_fallback": 0}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, n, src, v in pool.map(_one, [(str(p), g, str(stage_root)) for p in files], chunksize=64):
                dk = dense_key(g, key)
                e = dense.get(dk)
                if e is None or int(e["n_moves"]) != n:
                    bad += 1
                    continue
                if g not in ("fit", "test") and src in ("M1", "M2"):
                    sv = v["avg"]
                    chosen["own"] += 1
                else:
                    m = model_for(e["player_id"])
                    if np.isfinite(v[m]).all():
                        sv = v[m]
                        chosen[m] += 1
                    elif g in ("fit", "test"):
                        raise SystemExit(f"{g} game {key} lacks per-model log-probs")
                    else:
                        sv = v["avg"]
                        chosen["avg_fallback"] += 1
                keys.append(dk)
                single.append(sv)
                m1.append(v["m1"])
                m2.append(v["m2"])
                avg.append(v["avg"])
                srcs[src] = srcs.get(src, 0) + 1
        report[g] = {"files": len(files), "mapped": len(files) - bad, "mismatch": bad, "dense_games": len(dense),
                     "sources": srcs, "single_version": chosen}
        log(f"hslft cache {g}: {report[g]}")
        if bad or len(files) != len(dense):
            raise SystemExit(f"hslft group {g}: {bad} unmapped/mismatched, {len(files)} files vs {len(dense)} dense")
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate dense keys across hslft groups")
    single, avg = np.asarray(single), np.asarray(avg)
    report["shift_diagnostic"] = _shift(np.asarray(keys), single, avg, groups, report)
    digest = save_npz(out_path, keys=np.asarray(keys), stats=single, stats_m1=np.asarray(m1),
                      stats_m2=np.asarray(m2), stats_avg=avg)
    save_json(Path(out_path).with_suffix(".json"), {"groups": groups, "report": report, "sha256": digest})
    return digest


def _shift(keys, single, avg, groups, report):
    """Per-dim standardized mean / std shift of per-game features: FIT (single, avg) vs expand (single)."""
    sizes = [report[g]["mapped"] for g in groups]
    bounds = np.cumsum([0] + sizes)
    part = {g: slice(bounds[i], bounds[i + 1]) for i, g in enumerate(groups)}
    exp = [part[g] for g in groups if g.startswith("expand")]
    if "fit" not in part or not exp:
        return None
    fe = features(np.concatenate([single[s] for s in exp]))
    out = {}
    for name, arr in (("fit_single", single[part["fit"]]), ("fit_avg", avg[part["fit"]])):
        ff = features(arr)
        sd = fe.std(axis=0) + 1e-9
        dm = np.abs(ff.mean(axis=0) - fe.mean(axis=0)) / sd
        rs = ff.std(axis=0) / sd
        out[name] = {"max_std_mean_shift": float(dm.max()), "median_std_mean_shift": float(np.median(dm)),
                     "median_std_ratio": float(np.median(rs)), "min_std_ratio": float(rs.min())}
    return out


class HslftCache:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.keys = z["keys"].astype(str)
            self.stats = {"single": np.asarray(z["stats"], dtype=np.float64)}
            for v in ("m1", "m2", "avg"):
                if f"stats_{v}" in z.files:
                    self.stats[v] = np.asarray(z[f"stats_{v}"], dtype=np.float64)
        self.row = {k: i for i, k in enumerate(self.keys.tolist())}

    def question_features(self, dense_keys_per_question, version="single"):
        st = self.stats[version]
        S = np.zeros((len(dense_keys_per_question), STAT_DIM))
        for i, ks in enumerate(dense_keys_per_question):
            rows = [self.row[k] for k in ks]          # KeyError = missing hslft game (G3 needs full coverage)
            S[i] = st[rows].sum(axis=0)
        if not np.isfinite(S).all():
            raise ValueError(f"hslft version {version} missing for some games")
        return features(S)
