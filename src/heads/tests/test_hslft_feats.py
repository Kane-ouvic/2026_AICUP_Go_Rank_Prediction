import numpy as np
import pytest

from hslft_feats import FEATURE_DIM, STAT_DIM, HslftCache, dense_key, features, game_stats


def _rec(n=120, seed=0):
    rng = np.random.default_rng(seed)
    gtp = np.asarray(["D4"] * n)
    gtp[-1] = "pass"
    return {"logp": rng.normal(-2, 0.5, size=(n, 10)).astype(np.float32), "is_target": np.arange(n) % 2 == 0,
            "turn": np.arange(n), "gtp": gtp}


def test_stats_additive_and_features_shape():
    a, b = game_stats(_rec(seed=1)), game_stats(_rec(seed=2))
    assert a.shape == (STAT_DIM,)
    X = features(np.stack([a, b, a + b]))
    assert X.shape == (3, FEATURE_DIM) == (3, 84)
    assert np.isfinite(X).all()
    # centred blocks sum to ~0 across classes
    assert abs(X[0, :10].sum()) < 1e-9


def test_dense_key_mapping():
    assert dense_key("fit", "fit-6-20534") == "tr-6-20536"
    assert dense_key("test", "test-priv_q_0001-01") == "te-priv_q_0001-01"
    assert dense_key("expand3", "tr-3-77") == "tr-3-77"
    with pytest.raises(ValueError):
        dense_key("fit", "tr-1-2")


def test_cache_question_features(tmp_path):
    keys = ["tr-0-2", "tr-0-3", "tr-0-4"]
    stats = np.stack([game_stats(_rec(seed=i)) for i in range(3)])
    np.savez(tmp_path / "h.npz", keys=np.asarray(keys), stats=stats)
    c = HslftCache(tmp_path / "h.npz")
    X = c.question_features([["tr-0-2", "tr-0-3"], ["tr-0-4"]])
    assert X.shape == (2, 84)
    with pytest.raises(KeyError):
        c.question_features([["tr-9-9"]])


def test_cache_versions_and_missing_model(tmp_path):
    keys = ["tr-0-2", "tr-0-3"]
    st = np.stack([game_stats(_rec(seed=i)) for i in range(2)])
    m2 = st.copy()
    m2[1] = np.nan
    np.savez(tmp_path / "h.npz", keys=np.asarray(keys), stats=st, stats_m1=st + 1.0, stats_m2=m2, stats_avg=st)
    c = HslftCache(tmp_path / "h.npz")
    a = c.question_features([keys], "single")
    b = c.question_features([keys], "m1")
    assert a.shape == b.shape == (1, 84) and not np.allclose(a, b)
    with pytest.raises(ValueError):
        c.question_features([keys], "m2")


def test_model_for_is_deterministic_and_balanced():
    from hslft_feats import model_for
    picks = [model_for(f"p{i}") for i in range(2000)]
    assert picks == [model_for(f"p{i}") for i in range(2000)]
    assert 0.45 < picks.count("m1") / len(picks) < 0.55
