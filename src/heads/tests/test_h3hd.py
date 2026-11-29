import numpy as np

import h3hd
from hslft_feats import STAT_DIM, _slot, game_stats
from hslft_feats import features as base_features

NC = 10


def _rec(n, seed, target_black):
    rng = np.random.default_rng(seed)
    gtp = np.asarray(["D4"] * n, dtype="<U4")
    gtp[::29] = "pass"
    logp = rng.normal(-2, 0.7, size=(n, NC)) + np.linspace(0, 0.4 * (seed % 4), NC)[None, :]
    is_t = (np.arange(n) % 2 == 0) if target_black else (np.arange(n) % 2 == 1)
    return {"logp": logp.astype(np.float32), "is_target": is_t, "turn": np.arange(n), "gtp": gtp}


def _games(k=12, seed=0):
    recs = [_rec(80 + 7 * i, seed + i, i % 2 == 0) for i in range(k)]
    stats = np.stack([game_stats(r) for r in recs])
    color = np.asarray(["B" if i % 2 == 0 else "W" for i in range(k)])
    return recs, stats, color


def test_all_hd0_and_zero_delta_equal_h3():
    _, stats, color = _games()
    groups = [[0, 1, 2], [3, 4, 5, 6, 7], [8, 9, 10, 11]]
    h3 = base_features(np.stack([stats[g].sum(0) for g in groups]))
    hd0 = np.zeros(len(stats), int)
    for mode, d in (("h3", 0.0), ("o", 0.0), ("s", 0.5), ("s", 1.0)):
        assert np.array_equal(h3hd.features(stats, hd0, color, groups, mode, d), h3)
    hd1 = np.asarray([0, 1] * 6)
    assert np.array_equal(h3hd.features(stats, hd1, color, groups, "s", 0.0), h3)
    assert np.array_equal(h3hd.features(stats, hd1, color, groups, "h3"), h3)
    assert not np.allclose(h3hd.features(stats, hd1, color, groups, "s", 0.5), h3)


def test_matrix_shift_equals_per_move_shift():
    recs, stats, color = _games(4, seed=5)
    hd = np.ones(4, int)
    for delta in (0.5, 1.0):
        S = h3hd.shift_opponent(stats, hd, color, delta)
        for i, r in enumerate(recs):
            P = h3hd.shift_matrix(delta, +1 if color[i] == "B" else -1)
            lp = np.asarray(r["logp"], np.float64)
            o = ~r["is_target"]
            shifted = np.where(o[:, None], np.maximum(lp, -30.0) @ P.T, np.maximum(lp, -30.0))
            want = game_stats(dict(r, logp=shifted))      # clip(-30) is a no-op on the already-clipped values here
            assert np.allclose(S[i], want, atol=1e-8)
    P = h3hd.shift_matrix(1.0, +1)
    v = np.arange(NC, dtype=float)
    assert np.allclose(P @ v, np.minimum(v + 1, 9))      # read at k+1, clamped at 9
    assert np.allclose(h3hd.shift_matrix(0.5, -1) @ v, np.maximum(v - 0.5, 0))
    assert np.allclose(P.sum(1), 1)


def test_hd0_only_opponent_fallback_and_count_feature():
    _, stats, color = _games()
    hd = np.asarray([1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    groups = [[0, 1, 2], [3, 4, 5]]                       # q0: no HD0 game → fallback; q1: HD0 = {3, 5}
    X = h3hd.features(stats, hd, color, groups, "o")
    allq = base_features(np.stack([stats[g].sum(0) for g in groups]))
    assert np.array_equal(X[0], allq[0])
    S = stats[[3, 4, 5]].sum(0)
    S[h3hd.O_COLS] = stats[[3, 5]][:, h3hd.O_COLS].sum(0)
    want = base_features(S)[0]
    want[h3hd.LOG1P_NO_COL] = np.log1p(stats[[3, 4, 5]].sum(0)[_slot("o", "all")[0]])
    assert np.allclose(X[1], want)
    # target side untouched; the count feature is the all-games opponent count
    assert np.array_equal(X[1, :40], allq[1, :40])
    assert X[1, h3hd.LOG1P_NO_COL] == allq[1, h3hd.LOG1P_NO_COL]
    assert h3hd.LOG1P_NO_COL == 81 and len(h3hd.O_COLS) == 44 and STAT_DIM == 88
