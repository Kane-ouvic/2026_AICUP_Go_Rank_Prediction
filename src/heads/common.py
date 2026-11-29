"""Shared constants and small helpers for the question-level heads. No data access at import."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

REPO = GP.REPO
# Two output folders. First round: question-feature caches, heads on the engine features (A, B, D), head H3 and
# the first pools. Second round: heads on the fine-tuned features (HB, HJ, HD, H3o, H3s) and the later pools.
# Second-round scripts read the first-round folder and never write to it; pipeline_round1.py sets T2H_ROUND=1
# so that the scripts both rounds share write to the first-round folder.
ROUND1 = GP.path("heads_round1")
ROUND2 = GP.path("heads_round2")
RESULTS = ROUND1 if os.environ.get("T2H_ROUND") == "1" else ROUND2
OLD_RESULTS = ROUND1

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
NCLS = len(RANKS)
ADJ = math.exp(-1.0)
BUCKETS = (5, 10, 15, 20)
# Fit-pool num_games mix (baseline REPORT): 1574/1274/976/743.
BUCKET_MIX = np.asarray([1574, 1274, 976, 743], dtype=np.float64) / 4567.0
FIT_Q_PER_PLAYER = 4567.0 / 880.0

PROFILES = (
    "rank_18k", "rank_15k", "rank_12k", "rank_10k", "rank_8k", "rank_5k", "rank_3k",
    "rank_2k", "rank_1k", "rank_1d", "rank_2d", "rank_3d", "rank_4d", "rank_5d",
    "rank_6d", "rank_7d", "rank_9d",
)
NPROF = len(PROFILES)

BASELINE_OOF = GP.path("fit_set")       # fit questions: ids, players, labels, folds, reference posterior
EVAL_LIB_DIR = CODE                     # eval_lib.py (metric, Bayes decision, bootstrap) is in this folder
SAMPLE_SUBMISSION = GP.path("tests") / "sample_submission_rank.csv"
# reference system (our first-week baseline): its test posterior is the pool member "baseline" and its
# submission is the file candidates are compared with
BEST_CANDIDATE = GP.path("baseline_dir") / "candidate_rank.csv"
BEST_TEST_POSTERIOR = GP.path("baseline_dir") / "posterior.npz"

DENSE_DIR = GP.path("dense_dir")        # engine-feature groups (src/engine_features)
HSLFT_DIR = GP.path("finetune_work")    # fine-tuned HumanSL features (src/finetune)

if str(EVAL_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_LIB_DIR))


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes() -> dict:
    out = {}
    for path in sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sbatch")):
        out[path.name] = sha256(path)
    return out


def save_npz(path, **arrays) -> str:
    """Atomic npz write through an open handle (np.savez never renames it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)
    return sha256(path)


def save_json(path, payload) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    os.replace(tmp, path)
    return sha256(path)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stable_hash(text: str, salt: str = "") -> int:
    return int(hashlib.sha256((salt + "|" + str(text)).encode()).hexdigest()[:15], 16)


def player_split(players, salt: str, frac: float) -> np.ndarray:
    """Deterministic player-level boolean mask with roughly ``frac`` True."""
    players = np.asarray(players).astype(str)
    uniq = sorted(set(players.tolist()))
    pick = {p: (stable_hash(p, salt) % 10_000) < int(round(frac * 10_000)) for p in uniq}
    return np.asarray([pick[p] for p in players], dtype=bool)


def bucket_of(num_games) -> np.ndarray:
    n = np.asarray(num_games, dtype=np.float64).reshape(-1)
    centers = np.asarray(BUCKETS, dtype=np.float64)
    return np.abs(n[:, None] - centers[None, :]).argmin(axis=1)


def normalize_rows(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)


def softmax(z, axis=-1) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def require_slurm(what: str) -> None:
    if not os.environ.get("SLURM_JOB_ID") and not os.environ.get("T2H_SYNTHETIC"):
        raise SystemExit(f"{what} reads competition data and must run under sbatch")
