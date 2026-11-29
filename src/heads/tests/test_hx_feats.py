import json

import numpy as np
import pytest

import hx_feats as hx
from hslft_feats import features as base_features, game_stats as base_game_stats, model_for

NC = 10


def _rec(n=150, seed=0, pass_every=37, nan_rows=(), target="alt"):
    rng = np.random.default_rng(seed)
    gtp = np.asarray(["D4"] * n, dtype="<U4")
    gtp[::pass_every] = "pass"
    logp = rng.normal(-2, 0.7, size=(n, NC)) + np.linspace(0, 0.3 * (seed % 3), NC)[None, :]
    logp[rng.random(n) < 0.05, 3] = -40.0           # below the floor
    for r in nan_rows:
        logp[r, 2] = np.nan
    is_t = (np.arange(n) % 2 == 0) if target == "alt" else np.full(n, target == "all")
    return {"logp": logp.astype(np.float32), "is_target": is_t, "turn": np.arange(n), "gtp": gtp}


def _direct(recs):
    """Independent reference: question features straight from the pooled per-move arrays and per-game lists."""
    cols = []
    for side in ("t", "o"):
        Ls = []
        for r in recs:
            lp = np.asarray(r["logp"], np.float64)
            ok = np.isfinite(lp).all(1) & (np.char.lower(np.asarray(r["gtp"]).astype(str)) != "pass")
            m = ok & (r["is_target"] if side == "t" else ~r["is_target"])
            Ls.append(np.maximum(lp[m], -30.0))
        L = np.concatenate(Ls)
        n = len(L)
        if n == 0:
            cols.append(np.zeros(hx.SIDE_FEATS))
            continue
        d = L - L.mean(1, keepdims=True)
        cm = d.mean(0)
        sd = d.std(0)
        q = np.exp(L - L.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        e = q @ np.arange(NC)
        qs = []
        for p in hx.QUANTILES:      # histogram-interpolated quantile, recomputed independently
            h = np.histogram(np.clip(e, 0, 9), bins=hx.E_EDGES)[0].astype(float)
            c = np.cumsum(h)
            t = p * c[-1]
            i = int(np.searchsorted(c, t, side="left"))
            i = min(i, len(h) - 1)
            prev = c[i - 1] if i > 0 else 0.0
            frac = (t - prev) / h[i] if h[i] > 0 else 0.0
            qs.append(hx.E_EDGES[i] + np.clip(frac, 0, 1) * (hx.E_EDGES[i + 1] - hx.E_EDGES[i]))
        nb = []
        for tau in hx.TAUS:
            z = L.sum(0) / tau
            pp = np.exp(z - z.max())
            pp /= pp.sum()
            nb += [(pp * np.arange(NC)).sum() / 9, -(pp * np.log(np.maximum(pp, 1e-300))).sum()]
        assert np.allclose(cm, d.mean(0))
        cols.append(np.concatenate([sd, (np.diff(L, axis=1) > 0).mean(0), np.bincount(L.argmax(1), minlength=NC) / n,
                                    q.mean(0), [e.mean(), e.std()], qs, nb]))
    g = []
    for r in recs:
        lp = np.asarray(r["logp"], np.float64)
        ok = np.isfinite(lp).all(1) & (np.char.lower(np.asarray(r["gtp"]).astype(str)) != "pass") & r["is_target"]
        L = np.maximum(lp[ok], -30.0)
        if len(L):
            g.append(((L - L.mean(1, keepdims=True)).mean(0), int(L.sum(0).argmax())))
    G1 = np.stack([a for a, _ in g])
    cols.append(G1.std(0))
    cols.append(np.bincount([b for _, b in g], minlength=NC) / len(g))
    return np.concatenate(cols)


def test_dims_and_finite_edge_cases():
    recs = [_rec(seed=1), _rec(n=12, seed=2, pass_every=2), _rec(seed=3, nan_rows=(4, 5, 6)),
            _rec(seed=4, target="all"), _rec(n=3, seed=5, pass_every=1)]           # last: all passes
    S = np.stack([hx.game_stats_x(r) for r in recs])
    assert S.shape == (5, hx.XSTAT_DIM) == (5, 273)
    X = hx.features_x(np.concatenate([S, S.sum(0, keepdims=True)]))
    assert X.shape == (6, hx.XFEATURE_DIM) == (6, 208)
    assert np.isfinite(X).all()
    assert np.all(X[4] == 0) or np.isfinite(X[4]).all()          # an all-pass game yields zeros, never NaN


def test_question_features_equal_direct_computation():
    recs = [_rec(seed=s, nan_rows=(7,) if s == 2 else ()) for s in range(6)]
    S = sum(hx.game_stats_x(r) for r in recs)
    X = hx.features_x(S)[0]
    want = _direct(recs)
    assert np.allclose(X[84:], want, atol=1e-8), np.abs(X[84:] - want).max()


def test_base_block_is_the_h3_definition():
    recs = [_rec(seed=s) for s in range(4)]
    X = hx.features_x(sum(hx.game_stats_x(r) for r in recs))
    B = base_features(sum(base_game_stats(r) for r in recs))
    assert np.array_equal(X[:, :84], B)


def test_move_inputs():
    r = _rec(n=500, seed=9, nan_rows=(10,))
    M = hx.move_inputs(r)
    assert M.shape == (384, hx.HS_FEATS) and M.dtype == np.float16
    assert M[0, -1] == 0 and np.all(M[0] == 0)          # move 0 is a pass
    assert M[10, -1] == 0 and M[1, -1] == 1
    assert abs(float(M[1, :10].astype(np.float64).sum())) < 1e-2   # centred


def _write_game(path, rec, key, src, extra=None):
    arrays = dict(rec, game_key=np.asarray(key), source=np.asarray(src), player_id=np.asarray("x"))
    arrays.update(extra or {})
    np.savez(path, **arrays)


def _hslft_layout(tmp_path):
    """fit (2 games, with logp_m1/m2), test (1), expand: K1 player (source M2), K2 player (M1), val player (avg+staging)."""
    root, dense = tmp_path / "feats_xfit", tmp_path / "dense"
    stage = tmp_path / "feats_xfit_stage"
    games, recs = {}, {}
    plan = [("fit", "fit-0-10", "fp1", "avg"), ("fit", "fit-0-11", "fp2", "avg"), ("test", "test-pub_q_0001-01", "pub_q_0001", "avg"),
            ("expand", "tr-1-5", "k1p", "M2"), ("expand", "tr-1-6", "k2p", "M1"), ("expand", "tr-1-7", "valp", "avg")]
    for i, (g, key, pid, src) in enumerate(plan):
        (root / g).mkdir(parents=True, exist_ok=True)
        rec = _rec(n=60 + 10 * i, seed=20 + i)
        extra = {}
        if g in ("fit", "test"):
            extra = {"logp_m1": rec["logp"] + 0.1, "logp_m2": rec["logp"] - 0.1}
        _write_game(root / g / f"{key}.npz", rec, key, src, extra)
        if pid == "valp":
            for tag, off in (("M1", 0.2), ("M2", -0.2)):
                (stage / g / tag).mkdir(parents=True, exist_ok=True)
                np.savez(stage / g / tag / f"{key}.npz", logp=rec["logp"] + off, is_target=rec["is_target"])
        dk = hx.dense_key(g, key)
        games.setdefault(g, []).append({"game_key": dk, "n_moves": len(rec["logp"]), "player_id": pid})
        recs[dk] = rec
    for g, entries in games.items():
        (dense / g / "index").mkdir(parents=True, exist_ok=True)
        (dense / g / "index" / "games.json").write_text(json.dumps(entries))
        (root / g / "manifest.json").write_text("{}")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"K1": ["k1p"], "K2": ["k2p"]}))
    return root, dense, stage, split, games, recs


def _order(games, recs, flip=None):
    out = []
    for name in ("fit", "expand", "test"):
        keys = [e["game_key"] for e in games[name]]
        lens = [min(len(recs[k]["logp"]), hx.MAX_MOVES) for k in keys]
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        tgt = np.concatenate([recs[k]["is_target"][:hx.MAX_MOVES] for k in keys]).copy()
        if flip == name:
            tgt[3] = ~tgt[3]
        out.append((name, keys, offs, tgt))
    return out


def test_build_versions_alignment_and_split(tmp_path):
    root, dense, stage, split, games, recs = _hslft_layout(tmp_path)
    out = tmp_path / "hx"
    info = hx.build_hx(root, ["fit", "test", "expand"], dense, out, stage_root=stage, workers=1, split_json=split,
                       dense_order=_order(games, recs))
    assert info["report"]["expand"]["single_version"] == {"own": 2, model_for("valp"): 1,
                                                          "m1" if model_for("valp") == "m2" else "m2": 0,
                                                          "avg_fallback": 0}
    c = hx.HXCache(out / "hx_cache.npz")
    fk = [e["game_key"] for e in games["fit"]]
    for v, off in (("m1", 0.1), ("m2", -0.1)):
        want = hx.features_x(sum(hx.game_stats_x(dict(recs[k], logp=recs[k]["logp"] + np.float32(off))) for k in fk))
        assert np.allclose(c.question_features([fk], v), want)
    # FIT training rows: the player's hash-chosen single model
    k0 = fk[0]
    m = model_for("fp1")
    want0 = hx.game_stats_x(dict(recs[k0], logp=recs[k0]["logp"] + np.float32(0.1 if m == "m1" else -0.1)))
    assert np.allclose(c.question_stats([[k0]], "single")[0], want0)
    # expand K-players: their merged logp is the other-half model
    assert np.allclose(c.question_stats([["tr-1-5"]], "single")[0], hx.game_stats_x(recs["tr-1-5"]))
    # val player: staging single-model version
    off = 0.2 if model_for("valp") == "m1" else -0.2
    assert np.allclose(c.question_stats([["tr-1-7"]], "single")[0],
                       hx.game_stats_x(dict(recs["tr-1-7"], logp=recs["tr-1-7"]["logp"] + np.float32(off))))
    with pytest.raises(KeyError):
        c.question_stats([["tr-1-5"]], "m1")                 # expand games have no M1/M2 view
    z = np.load(out / "hs_moves.npz")
    n_fit = sum(min(len(recs[k]["logp"]), 384) for k in fk)
    assert z["m1_fit"].shape == (n_fit, hx.HS_FEATS) and tuple(z["range_fit"]) == (0, n_fit)
    assert np.array_equal(z["single"][:len(hx.move_inputs(recs[k0]))], hx.move_inputs(
        dict(recs[k0], logp=recs[k0]["logp"] + np.float32(0.1 if m == "m1" else -0.1))))
    # misaligned is_target → per-move failure; wrong split → hard failure
    with pytest.raises(SystemExit, match="per-move"):
        hx.build_hx(root, ["fit", "test", "expand"], dense, tmp_path / "hx2", stage_root=stage, workers=1,
                    dense_order=_order(games, recs, flip="expand"))
    split.write_text(json.dumps({"K1": ["k2p"], "K2": ["k1p"]}))
    with pytest.raises(SystemExit, match="other half"):
        hx.build_hx(root, ["fit", "test", "expand"], dense, tmp_path / "hx3", stage_root=stage, workers=1,
                    split_json=split)
