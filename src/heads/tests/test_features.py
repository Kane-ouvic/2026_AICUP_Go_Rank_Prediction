import numpy as np
import pytest

from common import NPROF
from gamestats import LAYOUT, STAT_DIM, game_stats, point_loss
from movefeat import MOVE_FEATS, move_features
from qfeatures import FEATURE_DIM, FEATURE_NAMES, _hist_quantile, features, question_stats
from synth import make_game


def _game(seed=0, **kw):
    rng = np.random.default_rng(seed)
    return make_game(rng, skill=kw.get("skill", 5.0), opp_skill=kw.get("opp", 5.0), hd=kw.get("hd", 0),
                     target_black=kw.get("tb", True), length=kw.get("length", 200))


def test_point_loss_sign_convention():
    # mover leads +2, after the move the opponent (to move) leads +1 → mover now −1 → lost 3 points
    lead = np.asarray([2.0, 1.0, 4.0])
    loss = point_loss(lead)
    assert loss[0] == pytest.approx(3.0)
    assert loss[1] == pytest.approx(5.0)
    assert np.isnan(loss[2])


def test_stats_finite_and_additive():
    a, b = game_stats(_game(1)), game_stats(_game(2, hd=1, tb=False))
    assert a.shape == (STAT_DIM,) and np.isfinite(a).all()
    S = question_stats(np.stack([a, b]), [[0, 1]])
    assert np.allclose(S[0], a + b)
    assert S[0, LAYOUT["games"]][0] == 2
    assert S[0, LAYOUT["hd1_tw"]][0] == 1 and S[0, LAYOUT["hd1_tb"]][0] == 0


def test_target_moves_split_and_counts():
    rec = _game(3, length=101)
    s = game_stats(rec)
    nt = s[LAYOUT["n_t_all"]][0]
    no = s[LAYOUT["n_o_all"]][0]
    # 101 moves, last two are passes: black moves 51, white 50 (one pass each side)
    assert nt + no == 99
    assert s[LAYOUT["npass_t"]][0] + s[LAYOUT["npass_o"]][0] == 2
    assert s[LAYOUT["n_t_open"]][0] + s[LAYOUT["n_t_mid"]][0] + s[LAYOUT["n_t_end"]][0] == nt


def test_top1_match_detected():
    rec = _game(4)
    rec["played_rank"][:] = 0
    s = game_stats(rec)
    nt = s[LAYOUT["n_t_all"]][0]
    assert np.all(s[LAYOUT["M_t"]] == nt) and np.all(s[LAYOUT["R_t"]] == 0)
    legacy = dict(rec)
    del legacy["played_rank"]
    legacy["top1"] = np.exp(rec["logp"]).astype(np.float16)
    s2 = game_stats(legacy)
    assert np.all(s2[LAYOUT["M_t"]] == nt)


def test_features_shape_names_and_signal():
    lo = game_stats(_game(5, skill=1.0, opp=1.0))
    hi = game_stats(_game(5, skill=8.0, opp=8.0))
    X, names = features(np.stack([lo, hi]), return_names=True)
    assert X.shape == (2, FEATURE_DIM) and names == FEATURE_NAMES
    i = names.index("post_mean_t_T3")
    assert X[1, i] > X[0, i]
    assert len(set(names)) == len(names)


def test_hist_quantile_monotone():
    h = np.zeros((1, 10))
    h[0, 2] = 10   # all mass in [0, 0.5)
    assert 0.0 <= _hist_quantile(h, 0.5)[0] <= 0.5
    h2 = np.zeros((1, 10))
    h2[0, 7] = 10  # [5, 10)
    assert 5.0 <= _hist_quantile(h2, 0.9)[0] <= 10.0
    assert _hist_quantile(np.zeros((1, 10)), 0.5)[0] == 0.0


def test_missing_profiles_and_nan_lead_are_tolerated():
    rec = _game(6)
    rec["logp"][5, 3] = np.nan
    rec["score_lead"][10:20] = np.nan
    rec["winrate"][10:20] = np.nan
    s = game_stats(rec)
    assert np.isfinite(s).all()
    X, is_t, g = move_features(rec)
    assert X.shape[1] == MOVE_FEATS and np.isfinite(X).all() and g.shape == (1,)


def test_single_target_colour_required():
    rec = _game(7)
    rec["is_target"] = np.ones_like(rec["is_target"])
    with pytest.raises(ValueError):
        game_stats(rec)


def test_profile_count():
    assert NPROF == 17


def test_default_features_have_no_hd_and_ablation_adds_it():
    from qfeatures import HD_FEATURE_NAMES
    a, b = game_stats(_game(8, hd=1, tb=True)), game_stats(_game(9, hd=0, tb=False))
    X = features(np.stack([a, b]))
    Xh = features(np.stack([a, b]), hd=True)
    assert X.shape[1] == FEATURE_DIM and Xh.shape[1] == len(HD_FEATURE_NAMES) > FEATURE_DIM
    assert not any("hd" in n or "komi" in n or "tblack" in n for n in FEATURE_NAMES)


def test_komi_offset_does_not_change_default_features():
    # the same game with every lead shifted by a constant (komi) gives identical HD-free features
    rec = _game(10, hd=0)
    shifted = dict(rec)
    sign = np.where(rec["mover"] == "B", 1.0, -1.0)
    shifted["score_lead"] = (rec["score_lead"] + 6.0 * sign).astype(np.float32)
    x0 = features(game_stats(rec)[None])
    x1 = features(game_stats(shifted)[None])
    keep = np.asarray([not (n.startswith("final_win") or "_won" in n or "_lost" in n) for n in FEATURE_NAMES])
    assert np.allclose(x0[0, keep], x1[0, keep], atol=1e-4)
    m0, _, _ = move_features(rec)
    m1, _, _ = move_features(shifted)
    assert np.allclose(m0, m1, atol=1e-3)
