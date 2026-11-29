import numpy as np

from common import NCLS
from heads import (apply_bucket_temperature, apply_nb_calibration, apply_pool, em_prior, fit_bucket_temperature,
                   fit_lgb, fit_lr, fit_nb_calibration, fit_pool, log_post, nb_scores, predict_lgb, predict_lr,
                   select_l2_and_fit, weighted_nll)


def _blobs(n=600, d=6, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, NCLS, n)
    X = rng.normal(size=(n, d))
    X[:, 0] += scale * y
    return X, y


def test_lr_learns_ordinal_signal():
    X, y = _blobs()
    m = fit_lr(X, y, l2=1e-3)
    p = predict_lr(m, X)
    assert np.allclose(p.sum(1), 1)
    assert weighted_nll(p, y) < np.log(NCLS) - 0.5
    lp = predict_lr(m, X, log=True)
    assert np.allclose(np.exp(lp), p)


def test_select_l2_runs_and_picks_from_grid():
    X, y = _blobs(400)
    players = np.asarray([f"p{i % 80}" for i in range(len(y))])
    m, info, inner = select_l2_and_fit(X, y, np.ones(len(y)), players, np.ones(len(y), bool), grid=(1e-3, 1e-1))
    assert info["l2"] in (1e-3, 1e-1)
    assert np.isfinite(inner).all()
    beta = fit_bucket_temperature(inner, np.full(len(y), 10), y)
    assert beta.shape == (4,) and np.all(beta > 0)
    p = apply_bucket_temperature(beta, np.exp(inner), np.full(len(y), 10))
    assert np.allclose(p.sum(1), 1)


def test_lgb_runs():
    X, y = _blobs(500)
    players = np.asarray([f"p{i % 100}" for i in range(len(y))])
    m, info, vmask, pval = fit_lgb(X, y, np.ones(len(y)), players, np.ones(len(y), bool), max_rounds=50,
                                   patience=10, params={"num_threads": 2, "min_data_in_leaf": 5})
    assert pval.shape == (vmask.sum(), NCLS)
    p = predict_lgb(m, X)
    assert p.shape == (len(y), NCLS) and info["best_iter"] >= 1


def test_nb_calibration_tempers_overcounted_evidence():
    rng = np.random.default_rng(1)
    n_q, per = 300, 10
    y = rng.integers(0, NCLS, n_q)
    prior = np.full(NCLS, 0.1)
    # each game gives a weak, noisy log-prob for the true class; duplicated games overcount evidence
    game_lp, groups = [], []
    for i in range(n_q):
        g = []
        z = rng.normal(size=NCLS)
        z[y[i]] += 1.0
        for _ in range(per):
            game_lp.append(z - np.log(np.exp(z).sum()))
            g.append(len(game_lp) - 1)
        groups.append(g)
    game_lp = np.asarray(game_lp)
    s = nb_scores(game_lp, groups, np.log(prior))
    cal = fit_nb_calibration(s, np.full(n_q, per), y)
    assert 0.0 < cal["alpha"][1] < 0.5   # copies of one game must be divided back down
    p = apply_nb_calibration(cal, s, np.full(n_q, per))
    assert np.allclose(p.sum(1), 1)


def test_pool_weights_prefer_informative_member():
    rng = np.random.default_rng(2)
    n = 800
    y = rng.integers(0, NCLS, n)
    good = np.full((n, NCLS), 0.02)
    good[np.arange(n), y] = 0.82
    noise = rng.dirichlet(np.ones(NCLS), size=n)
    L = np.stack([log_post(good), log_post(noise)], axis=1)
    pool = fit_pool(L, y)
    assert pool["w"][0] > pool["w"][1]
    p = apply_pool(pool, L)
    assert np.allclose(p.sum(1), 1)


def test_em_recovers_shifted_prior():
    rng = np.random.default_rng(3)
    train_prior = np.linspace(1, 3, NCLS)
    train_prior /= train_prior.sum()
    k = np.arange(NCLS)
    px_c = np.exp(-1.2 * np.abs(k[:, None] - k[None, :]))      # rows: c, cols: x
    px_c /= px_c.sum(axis=1, keepdims=True)
    n = 4000
    y = rng.integers(0, NCLS, n)                                # uniform test prior
    x = np.asarray([rng.choice(NCLS, p=px_c[c]) for c in y])
    post = px_c[:, x].T * train_prior
    post /= post.sum(1, keepdims=True)
    adj, pi, it = em_prior(post, train_prior, lam=10.0)
    assert np.abs(pi - 0.1).max() < 0.5 * np.abs(train_prior - 0.1).max()
    assert np.allclose(adj.sum(1), 1)
    # no shift → EM stays near the training prior
    y2 = rng.choice(NCLS, size=n, p=train_prior)
    x2 = np.asarray([rng.choice(NCLS, p=px_c[c]) for c in y2])
    post2 = px_c[:, x2].T * train_prior
    post2 /= post2.sum(1, keepdims=True)
    _, pi2, _ = em_prior(post2, train_prior, lam=10.0)
    assert np.abs(pi2 - train_prior).max() < 0.03
