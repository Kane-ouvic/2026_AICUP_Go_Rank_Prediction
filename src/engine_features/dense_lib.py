"""Shared pieces for the dense HumanSL extract.

No engine launch and no data access at import (only the path configuration is read).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

CODE = Path(__file__).resolve().parent
FROZEN = CODE  # the SGF parser, the request builder and the engine wrapper of the first-week pipeline are in this folder
OUT = GP.path("dense_dir")

OLD_PROFILES = ("rank_15k", "rank_10k", "rank_5k", "rank_1k", "rank_3d", "rank_6d")
DENSE_PROFILES = (
    "rank_18k", "rank_15k", "rank_12k", "rank_10k", "rank_8k", "rank_5k", "rank_3k",
    "rank_2k", "rank_1k", "rank_1d", "rank_2d", "rank_3d", "rank_4d", "rank_5d",
    "rank_6d", "rank_7d", "rank_9d",
)
OLD_COLS = tuple(DENSE_PROFILES.index(p) for p in OLD_PROFILES)  # (1, 3, 5, 8, 11, 14)
STRONG = "rank_9d"
STRONG_COL = DENSE_PROFILES.index(STRONG)
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ROOT9D_FIELDS = ("scoreStdev", "rawStWrError", "rawStScoreError", "rawVarTimeLeft")
LOG_FLOOR = 1e-30
LEGAL_MASS_TOL = 1e-3
BOARD = 19
POLICY_LEN = BOARD * BOARD + 1

ENGINE = str(GP.path("katago_engine"))      # KataGo v1.18.2 executable
WEIGHTS = str(GP.path("humansl_weights"))    # b18c384nbt-humanv0.bin.gz
WEIGHTS_SHA256 = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"
# folders with the CUDA / cuDNN shared libraries the engine needs (prepended to LD_LIBRARY_PATH); may be empty
LIB_DIRS = [str(GP.resolve(d)) for d in GP.value("engine_lib_dirs")]

GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
_COL_INDEX = {c: i for i, c in enumerate(GTP_COLUMNS)}


# ---------------------------------------------------------------- moves / keys
def gtp_to_policy_index(gtp: str) -> int:
    """Same convention as frozen humansl_core._gtp_to_policy_index."""
    if gtp is None or str(gtp).lower() == "pass":
        return BOARD * BOARD
    col = _COL_INDEX[gtp[0].upper()]
    row = int(gtp[1:])
    if not 1 <= row <= BOARD:
        raise ValueError(f"row out of range: {gtp!r}")
    return (BOARD - row) * BOARD + col


def train_key(file_idx: int, row_idx: int) -> str:
    return f"tr-{int(file_idx)}-{int(row_idx)}"


def test_key(question_id: str, slot: int) -> str:
    return f"te-{question_id}-{int(slot):02d}"


def sgf_hash16(sgf_text: str) -> str:
    """sha256 prefix of sgf_content with the HD tag removed (same canonicalisation as bind_inputs)."""
    canonical = re.sub(r"HD\[\d+\]", "", sgf_text, count=1)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def shard_name(i: int) -> str:
    return f"s{int(i):04d}"


# ---------------------------------------------------------------- engine config
def write_config(path: Path, threads: int, batch: int, server_threads: int, seed: int = 20261108,
                 extra: dict | None = None) -> None:
    """extra: additional KataGo keys, e.g. {"nodeTableShardsPowerOfTwo": 4} (search-table size only;
    with maxVisits=1 they do not change NN outputs)."""
    extra_lines = [f"{k} = {v}" for k, v in (extra or {}).items()]
    Path(path).write_text("\n".join(extra_lines + [
        "logToStderr = true",
        f"numAnalysisThreads = {int(threads)}",
        "numSearchThreadsPerAnalysisThread = 1",
        "maxVisits = 1",
        f"nnMaxBatchSize = {int(batch)}",
        "nnCacheSizePowerOfTwo = 18",
        "nnMutexPoolSizePowerOfTwo = 15",
        "nnRandomize = false",
        f"nnRandSeed = {int(seed)}",
        "reportAnalysisWinratesAs = SIDETOMOVE",
        "nnPolicyTemperature = 1.0",
        "ignoreAllHistory = false",
        f"numNNServerThreadsPerModel = {int(server_threads)}",
        "",
    ]))


def engine_env(gpu: str | None = None) -> dict:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUDA_CACHE_DISABLE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["LD_LIBRARY_PATH"] = ":".join(LIB_DIRS + [env.get("LD_LIBRARY_PATH", "")])
    return env


def engine_command(config: Path) -> list:
    import sys
    return [sys.executable, str(FROZEN / "bounded_engine.py"), ENGINE, "analysis",
            "-config", str(config), "-model", WEIGHTS]


# ---------------------------------------------------------------- numerics
def policy_batch_stats(policy: np.ndarray, played: np.ndarray):
    """Vectorised per-row stats on a (L, 362) policy batch.

    Matches frozen played_move_logprob: finite, positive mass within 1e-3 of 1,
    played mass >= 0, log(max(p, 1e-30)); entropy/top1 as Cursor's policy_stats
    (clip at 0, normalise by positive mass, entropy over q>0, top1 = raw max).
    Returns logp, entropy, top1, rank, bad (bool) arrays of length L.
    """
    p = np.asarray(policy, dtype=np.float64)
    L = p.shape[0]
    played = np.asarray(played, dtype=np.int64)
    finite = np.isfinite(p).all(axis=1)
    pos = np.where(p > 0, p, 0.0)
    pos = np.where(np.isfinite(pos), pos, 0.0)
    mass = pos.sum(axis=1)
    p_played = p[np.arange(L), played]
    bad = (~finite) | (np.abs(mass - 1.0) > LEGAL_MASS_TOL) | ~(p_played >= 0)
    logp = np.log(np.maximum(p_played, LOG_FLOOR))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = pos / np.where(mass > 0, mass, 1.0)[:, None]
        ent = -(np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0)), 0.0)).sum(axis=1)
    top1 = np.where(finite, np.max(np.where(np.isfinite(p), p, -np.inf), axis=1), np.nan)
    rank = (p > p_played[:, None]).sum(axis=1)
    logp = np.where(bad, np.nan, logp)
    ent = np.where(mass > 0, ent, np.nan)
    rank = np.where(bad, -1, rank)
    return logp, ent, top1, rank, bad


def point_loss(score_lead: np.ndarray) -> np.ndarray:
    """Mover's lead drop from the played move under rank_9d. Last move has no next position (NaN)."""
    lead = np.asarray(score_lead, dtype=np.float64)
    out = np.full(lead.shape, np.nan, dtype=np.float64)
    if len(lead) >= 2:
        out[:-1] = lead[:-1] + lead[1:]
    return out


# ---------------------------------------------------------------- npz io
GAME_SCALARS = ("game_key", "player_id", "label", "hd", "komi", "target_color", "status", "bad_entries")
GAME_ROWS = ("turn", "mover", "gtp", "is_target", "logp", "entropy", "top1", "played_rank",
             "wr", "lead", "winrate", "score_lead", "root9d")


def empty_arrays(n: int) -> dict:
    p = len(DENSE_PROFILES)
    return {
        "logp": np.full((n, p), np.nan, np.float32),
        "entropy": np.full((n, p), np.nan, np.float32),
        "top1": np.full((n, p), np.nan, np.float32),
        "played_rank": np.full((n, p), -1, np.int16),
        "wr": np.full((n, p), np.nan, np.float32),
        "lead": np.full((n, p), np.nan, np.float32),
        "root9d": np.full((n, len(ROOT9D_FIELDS)), np.nan, np.float32),
    }


def game_payload(meta: dict, arrays: dict, status: str, bad_entries: int) -> dict:
    moves = meta["moves"]
    n = len(moves)
    mover = np.asarray([m[0] for m in moves], dtype="<U1") if n else np.zeros(0, "<U1")
    gtp = np.asarray([m[1] for m in moves], dtype="<U4") if n else np.zeros(0, "<U4")
    return {
        "game_key": np.asarray(meta["game_key"]),
        "player_id": np.asarray(str(meta["player_id"])),
        "label": np.asarray(int(meta["label"]), dtype=np.int8),
        "hd": np.asarray(int(meta["hd"]), dtype=np.int8),
        "komi": np.asarray(float(meta["komi"]), dtype=np.float32),
        "target_color": np.asarray(meta["target_color"], dtype="<U1"),
        "status": np.asarray(status),
        "bad_entries": np.asarray(int(bad_entries), dtype=np.int32),
        "profiles": np.asarray(DENSE_PROFILES),
        "turn": np.arange(n, dtype=np.int16),
        "mover": mover,
        "gtp": gtp,
        "is_target": (mover == meta["target_color"]).astype(np.bool_),
        "logp": arrays["logp"].astype(np.float32),
        "entropy": arrays["entropy"].astype(np.float16),
        "top1": arrays["top1"].astype(np.float16),
        "played_rank": arrays["played_rank"].astype(np.int16),
        "wr": arrays["wr"].astype(np.float16),
        "lead": arrays["lead"].astype(np.float16),
        "winrate": arrays["wr"][:, STRONG_COL].astype(np.float32) if n else np.zeros(0, np.float32),
        "score_lead": arrays["lead"][:, STRONG_COL].astype(np.float32) if n else np.zeros(0, np.float32),
        "root9d": arrays["root9d"].astype(np.float32),
    }


def atomic_savez(path: Path, compressed: bool = True, **arrays) -> None:
    """Write npz atomically. The temp name already ends in .npz, so numpy does not append
    another suffix (the 720440 bug); we also write through a file handle to be explicit."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.partial.npz")
    saver = np.savez_compressed if compressed else np.savez
    with open(tmp, "wb") as handle:
        saver(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    with open(tmp, "w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, value) -> None:
    atomic_write_text(path, json.dumps(value, indent=1, allow_nan=False) + "\n")


def pack_games(payloads: list) -> dict:
    """Concatenate per-game payload dicts into one packed shard dict."""
    out = {}
    for name in GAME_SCALARS:
        out[name] = np.asarray([np.asarray(p[name]).item() for p in payloads])
    out["label"] = out["label"].astype(np.int8)
    out["hd"] = out["hd"].astype(np.int8)
    out["komi"] = out["komi"].astype(np.float32)
    out["bad_entries"] = out["bad_entries"].astype(np.int32)
    sizes = [len(p["turn"]) for p in payloads]
    out["offsets"] = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    for name in GAME_ROWS:
        parts = [np.asarray(p[name]) for p in payloads]
        out[name] = np.concatenate(parts, axis=0)
    out["profiles"] = np.asarray(DENSE_PROFILES)
    return out


def allowed_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
