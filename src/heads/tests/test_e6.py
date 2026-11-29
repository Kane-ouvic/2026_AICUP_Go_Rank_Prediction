import numpy as np
from scipy.optimize import check_grad

from heads import fit_pool, log_post
from run_e6 import fit_pool_scipy, objective


def _data(n=600, M=4, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    P = []
    for m in range(M):
        z = rng.normal(size=(n, 10))
        z[np.arange(n), y] += 1.5 - 0.4 * m
        P.append(np.exp(z) / np.exp(z).sum(1, keepdims=True))
    return np.stack([log_post(p) for p in P], axis=1), y


def test_gradient_and_same_objective_as_fit_pool():
    L, y = _data()
    M = L.shape[1]
    x = np.random.default_rng(1).normal(size=M + 10) * 0.3
    err = check_grad(lambda t: objective(t, L, y, M)[0], lambda t: objective(t, L, y, M)[1], x)
    assert err < 1e-5
    tp = fit_pool(L, y)
    free = fit_pool_scipy(L, y, nonneg=False)
    assert abs(objective(np.concatenate([tp["w"], tp["b"]]), L, y, M)[0] - free["obj"]) < 1e-7
    L2 = L.copy()
    L2[:, 3] = -L2[:, 0]             # an anti-informative member gets a negative free weight, 0 under the bound
    nn = fit_pool_scipy(L2, y, nonneg=True)
    assert np.all(nn["w"] >= 0) and nn["obj"] >= fit_pool_scipy(L2, y, nonneg=False)["obj"] - 1e-12
