"""Experiment data assembly shared by the A/B/C, D and E/F drivers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import BASELINE_OOF, BUCKET_MIX, BUCKETS, FIT_Q_PER_PLAYER, NCLS, log
from dense_io import Cache, players_from_questions, read_catalog

SYN_K = 8
SYN_SEED = 20261108
CLASS_W_CAP = 5.0


def load_baseline(path=BASELINE_OOF, expect=4567):
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["question_id"] = out["question_id"].astype(str)
    out["player_id"] = out["player_id"].astype(str)
    if expect is not None and len(out["y"]) != expect:
        raise ValueError(f"baseline must have {expect} questions")
    return out


def align_questions(catalog, question_ids):
    """Catalog questions reordered to ``question_ids`` (must be the identical set)."""
    idx = {str(q["question_id"]): q for q in catalog["questions"]}
    if len(idx) != len(catalog["questions"]):
        raise ValueError("duplicate question ids in catalog")
    missing = [q for q in question_ids if q not in idx]
    if missing or len(idx) != len(question_ids):
        raise ValueError(f"catalog/baseline question sets differ (missing {len(missing)})")
    return [idx[q] for q in question_ids]


def fit_prior(y):
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=NCLS).astype(np.float64)
    return c / c.sum()


def synthetic_questions(players, k=SYN_K, seed=SYN_SEED):
    """K random 5/10/15/20-game questions per player (capped by the player's games)."""
    rng = np.random.default_rng(seed)
    out = []
    for p in players:
        rows = np.asarray(p["rows"], dtype=np.int64)
        if len(rows) < BUCKETS[0]:
            continue
        for _ in range(k):
            size = int(rng.choice(BUCKETS, p=BUCKET_MIX))
            if size > len(rows):
                size = max(b for b in BUCKETS if b <= len(rows))
            out.append({"player_id": p["player_id"], "label": int(p["label"]),
                        "rows": np.sort(rng.choice(rows, size=size, replace=False))})
    return out


def class_weights(labels, target_prior, cap=CLASS_W_CAP):
    labels = np.asarray(labels, dtype=np.int64)
    have = np.bincount(labels, minlength=NCLS).astype(np.float64)
    have = have / max(have.sum(), 1.0)
    w = np.where(have > 0, np.asarray(target_prior) / np.where(have > 0, have, 1.0), 0.0)
    w = np.minimum(w, cap)
    return w[labels], w


class Experiment:
    """Fit pool aligned to the baseline + optional expansion players + test questions."""

    def __init__(self, cache_dir, baseline_path=BASELINE_OOF, with_expand=True, mmap=False, expect=4567,
                 with_moves=True):
        cache_dir = Path(cache_dir)
        self.base = load_baseline(baseline_path, expect=expect)
        self.y = self.base["y"].astype(np.int64)
        self.players = self.base["player_id"]
        self.num_games = self.base["num_games"].astype(np.int64)
        self.fold = self.base["fold"].astype(np.int64)
        self.prior = fit_prior(self.y)
        self.fit = Cache(cache_dir / "fit_cache.npz", mmap=mmap, with_moves=with_moves)
        cat = read_catalog(cache_dir / "fit_catalog.json")
        qs = align_questions(cat, self.base["question_id"].tolist())
        self.fit_groups = [self.fit.rows(q["keys"]) for q in qs]
        short = 0
        for q, g, n, lab, pid, f in zip(qs, self.fit_groups, self.num_games, self.y, self.players, self.fold):
            if int(q["label"]) != int(lab) or str(q["player_id"]) != str(pid):
                raise ValueError("fit catalog does not bind to the baseline rows")
            if int(q.get("fold", -1)) >= 0 and int(q["fold"]) != int(f):
                raise ValueError("fit catalog fold differs from the baseline fold")
            if not 1 <= len(g) <= int(n):
                raise ValueError("fit question lost all games or has too many")
            short += len(g) < int(n)
        if short:
            log(f"experiment: {short} fit questions lost games with non-ok status")
        self.fit_players = [{"player_id": p["player_id"], "label": p["label"], "rows": self.fit.rows(p["keys"])}
                            for p in players_from_questions({"questions": qs})]
        self.expand = None
        self.expand_players = []
        if with_expand and (cache_dir / "expand_cache.npz").exists():
            self.expand = Cache(cache_dir / "expand_cache.npz", mmap=mmap, with_moves=with_moves)
            ecat = read_catalog(cache_dir / "expand_catalog.json")
            fit_ids = set(self.players.tolist())
            for p in ecat["players"]:
                if str(p["player_id"]) in fit_ids:
                    raise ValueError("expansion player overlaps the fit pool")
                rows = self.expand.rows(p["keys"])
                if len(rows):
                    self.expand_players.append({"player_id": str(p["player_id"]), "label": int(p["label"]),
                                                "rows": rows})
        self.test = None
        if (cache_dir / "test_cache.npz").exists():
            self.test = Cache(cache_dir / "test_cache.npz", mmap=mmap, with_moves=with_moves)
            tcat = read_catalog(cache_dir / "test_catalog.json")
            tq = sorted(tcat["questions"], key=lambda q: int(q.get("index", 0)))
            self.test_ids = [str(q["question_id"]) for q in tq]
            self.test_groups = [self.test.rows(q["keys"]) for q in tq]
            if any(len(g) == 0 for g in self.test_groups):
                raise ValueError("a test question has no usable game")
            self.test_num_games = np.asarray([int(q["num_games"]) for q in tq], dtype=np.int64)
        log(f"experiment: fit {len(self.y)} q / {len(self.fit.keys)} games, expand "
            f"{len(self.expand_players)} players, test {0 if self.test is None else len(self.test_ids)} q")

    def synthetic(self):
        """Synthetic expansion questions, their labels, players and training weights."""
        if not self.expand_players:
            return [], np.zeros(0, np.int64), np.zeros(0, str), np.zeros(0)
        syn = synthetic_questions(self.expand_players)
        y = np.asarray([s["label"] for s in syn], dtype=np.int64)
        cw, _ = class_weights(y, self.prior)
        w = (FIT_Q_PER_PLAYER / SYN_K) * cw
        return syn, y, np.asarray([s["player_id"] for s in syn]), w
