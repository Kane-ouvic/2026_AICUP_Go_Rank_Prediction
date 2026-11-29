import numpy as np
import torch

from hd_model import PackedX, SetModelX, predict_averaged, train_one_x
from hx_feats import HS_FEATS
from movefeat import MOVE_FEATS


class _C:
    def __init__(self, rng, n_games, label0=0):
        lens = rng.integers(5, 20, n_games)
        self.offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        n = int(self.offsets[-1])
        self.moves = rng.normal(size=(n, MOVE_FEATS)).astype(np.float16)
        self.is_target = rng.random(n) < 0.5
        self.game_feats = rng.normal(size=(n_games, 1)).astype(np.float32)
        self.keys = np.asarray([f"g{label0}-{i}" for i in range(n_games)])


def _setup(tmp_path):
    rng = np.random.default_rng(0)
    caches = [_C(rng, 6, 0), _C(rng, 10, 1), _C(rng, 4, 2)]
    sizes = [int(c.offsets[-1]) for c in caches]
    F, E, T = sizes
    hs = {"single": np.full((F + E + T, HS_FEATS), 1.0, np.float16),
          "m1_fit": np.full((F, HS_FEATS), 2.0, np.float16), "m2_fit": np.full((F, HS_FEATS), 3.0, np.float16),
          "m1_test": np.full((T, HS_FEATS), 4.0, np.float16), "m2_test": np.full((T, HS_FEATS), 5.0, np.float16),
          "range_fit": np.asarray([0, F]), "range_expand": np.asarray([F, F + E]), "range_test": np.asarray([F + E, F + E + T])}
    np.savez(tmp_path / "hs.npz", **hs)
    return caches, sizes, tmp_path / "hs.npz"


def test_packed_versions_and_batch(tmp_path):
    caches, (F, E, T), path = _setup(tmp_path)
    ref = [c.moves.copy() for c in caches]
    p = PackedX(caches, path, torch.device("cpu"))
    assert caches[0].moves is None                        # CPU copies freed
    assert torch.equal(p.moves[:F], torch.from_numpy(ref[0]))
    x, mask, tgt, g, q, ng = p.batch([[0, 1], [p.base[2]]])
    assert x.shape[-1] == MOVE_FEATS + HS_FEATS
    assert torch.all(x[mask][:, -HS_FEATS:] == 1.0)
    p.set_version("m1")
    assert float(p.hs[0, 0]) == 2.0 and float(p.hs[F + E, 0]) == 4.0 and float(p.hs[F, 0]) == 1.0
    p.set_version("m2")
    assert float(p.hs[F - 1, 0]) == 3.0 and float(p.hs[-1, 0]) == 5.0
    p.set_version("single")
    assert torch.all(p.hs == 1.0)


def test_train_and_averaged_prediction(tmp_path):
    caches, _, path = _setup(tmp_path)
    p = PackedX(caches, path, torch.device("cpu"))
    players = [(k % 10, np.arange(p.base[1], p.base[1] + 10)) for k in range(10)]
    cw = np.ones(10)
    val_q = [[0, 1], [2, 3, 4]]
    model, T, hist = train_one_x(p, players, cw, val_q, np.asarray([1, 2]), 0, MOVE_FEATS + HS_FEATS,
                                 {"epochs": 1, "d": 8, "ff": 16, "layers": 1, "batch": 4, "warmup": 1})
    assert isinstance(model, SetModelX) and T > 0
    held = [[p.base[2] + 0, p.base[2] + 1], [p.base[2] + 2]]
    probs = predict_averaged(model, p, held, T)
    assert probs.shape == (2, 10) and np.allclose(probs.sum(1), 1) and p.version == "single"
    assert torch.all(p.hs == 1.0)
