"""Catalog of dense per-game records and the cache builder.

Internal catalog schema (one per group)::

    {"root", "group",
     "games": [{"key", "shard", "path", "player_id", "label", "hd", "komi", "target_color", ...}],
     "questions": [{"question_id", "index", "player_id", "label", "num_games", "fold", "keys"}],  # fit/test
     "players": [{"player_id", "label", "keys"}]}                                                # fit/expand

The cache holds per-game additive statistics (heads A/B/C) and packed per-move inputs (D).
Games whose ``status`` is not ``ok`` are dropped from the cache and from the written catalog.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import log, save_json, save_npz
from gamestats import STAT_DIM, game_stats
from movefeat import GAME_FEATS, MOVE_FEATS, move_features

PER_MOVE = ("turn", "mover", "gtp", "is_target", "logp", "entropy", "top1", "played_rank", "wr", "lead",
            "winrate", "score_lead", "root9d")
PER_GAME = ("game_key", "player_id", "label", "hd", "komi", "target_color", "status", "bad_entries")
REQUIRED = ("logp", "entropy", "top1", "winrate", "score_lead", "is_target", "mover", "gtp")
LOAD_FIELDS = ("turn", "mover", "gtp", "is_target", "logp", "entropy", "top1", "played_rank", "winrate",
               "score_lead")


def _record_ok(rec):
    status = str(np.asarray(rec.get("status", "ok")).reshape(-1)[0]) if "status" in rec else "ok"
    if status != "ok":
        return False, status
    if len(np.asarray(rec["turn"] if "turn" in rec else rec["logp"])) == 0:
        return False, "empty"
    if not np.asarray(rec["is_target"]).any():
        return False, "no_target_moves"
    return True, "ok"


def _process(rec, meta, with_moves):
    for name in ("hd", "komi"):
        if name not in rec:
            rec[name] = meta[name]
        rec[name] = np.asarray(rec[name]).reshape(-1)[0]
    s = game_stats(rec)
    if not with_moves:
        return s, None
    X, is_t, g = move_features(rec)
    return s, (X.astype(np.float16), is_t, g)


def _shard_job(args):
    """Process one packed shard (or a list of per-game npz files)."""
    packed_path, metas, with_moves = args
    out = []
    if packed_path is not None:
        with np.load(packed_path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k in set(LOAD_FIELDS) | set(PER_GAME) | {"offsets"}}
        off = arrays["offsets"]
        pos = {str(k): i for i, k in enumerate(arrays["game_key"].tolist())}
        for meta in metas:
            i = pos.get(meta["key"])
            if i is None:
                out.append((meta["key"], "missing", None, None))
                continue
            sl = slice(int(off[i]), int(off[i + 1]))
            rec = {k: arrays[k][i] for k in PER_GAME if k in arrays}
            rec.update({k: arrays[k][sl] for k in LOAD_FIELDS if k in arrays})
            ok, why = _record_ok(rec)
            if not ok:
                out.append((meta["key"], why, None, None))
                continue
            s, mv = _process(rec, meta, with_moves)
            out.append((meta["key"], "ok", s, mv))
    else:
        for meta in metas:
            with np.load(meta["path"], allow_pickle=False) as z:
                rec = {k: z[k] for k in z.files}
            ok, why = _record_ok(rec)
            if not ok:
                out.append((meta["key"], why, None, None))
                continue
            s, mv = _process(rec, meta, with_moves)
            out.append((meta["key"], "ok", s, mv))
    return out


def build_cache(catalog, out_path, with_moves=True, workers=None):
    """Compute per-game statistics (+ packed move features); returns (digest, ok_keys, status counts)."""
    games = catalog["games"]
    keys = [g["key"] for g in games]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate game keys in catalog")
    by_shard = defaultdict(list)
    for g in games:
        by_shard[(str(g.get("root") or catalog.get("root") or "."), g.get("shard"))].append(g)
    jobs = []
    for (root, shard), metas in sorted(by_shard.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        packed = Path(root) / "packed" / f"{shard}.npz" if shard is not None else None
        if packed is not None and not packed.exists():
            packed = None
        jobs.append((None if packed is None else str(packed), metas, with_moves))
    workers = workers or max(1, min(12, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))
    log(f"cache: {len(games)} games in {len(jobs)} shards, workers={workers}, moves={with_moves}")
    results = {}
    status = defaultdict(int)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, part in enumerate(pool.map(_shard_job, jobs)):
            for key, why, s, mv in part:
                status[why] += 1
                if why == "ok":
                    results[key] = (s, mv)
            if (n + 1) % 50 == 0:
                log(f"cache: {n + 1}/{len(jobs)} shards")
    ok_keys = [k for k in keys if k in results]
    meta = {g["key"]: g for g in games}
    arrays = {
        "keys": np.asarray(ok_keys),
        "stats": np.stack([results[k][0] for k in ok_keys]) if ok_keys else np.zeros((0, STAT_DIM)),
        "player_id": np.asarray([str(meta[k]["player_id"]) for k in ok_keys]),
        "label": np.asarray([int(meta[k]["label"]) for k in ok_keys], dtype=np.int64),
        "hd": np.asarray([int(meta[k]["hd"]) for k in ok_keys], dtype=np.int64),
    }
    if with_moves:
        lengths = np.asarray([len(results[k][1][0]) for k in ok_keys], dtype=np.int64)
        offsets = np.zeros(len(ok_keys) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        arrays.update(
            moves=np.concatenate([results[k][1][0].astype(np.float16) for k in ok_keys]) if ok_keys
            else np.zeros((0, MOVE_FEATS), np.float16),
            is_target=np.concatenate([results[k][1][1] for k in ok_keys]) if ok_keys else np.zeros(0, bool),
            offsets=offsets,
            game_feats=np.stack([results[k][1][2] for k in ok_keys]) if ok_keys
            else np.zeros((0, GAME_FEATS), np.float32))
    digest = save_npz(out_path, **arrays)
    log(f"cache: wrote {out_path} ({len(ok_keys)} ok) sha256 {digest} status {dict(status)}")
    return digest, ok_keys, dict(status)


def filter_catalog(catalog, ok_keys):
    ok = set(ok_keys)
    out = dict(catalog)
    out["games"] = [g for g in catalog["games"] if g["key"] in ok]
    out["questions"] = [dict(q, keys=[k for k in q["keys"] if k in ok]) for q in catalog.get("questions", [])]
    out["players"] = [dict(p, keys=[k for k in p["keys"] if k in ok]) for p in catalog.get("players", [])]
    out["players"] = [p for p in out["players"] if p["keys"]]
    return out


class Cache:
    """In-memory view of one group's cache with key → row lookup."""

    def __init__(self, path, mmap=False, with_moves=True):
        z = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
        self.keys = np.asarray(z["keys"]).astype(str)
        self.stats = np.asarray(z["stats"], dtype=np.float64)
        self.player_id = np.asarray(z["player_id"]).astype(str)
        self.label = np.asarray(z["label"], dtype=np.int64)
        self.has_moves = with_moves and "moves" in z.files
        if self.has_moves:
            self.moves = z["moves"]
            self.is_target = z["is_target"]
            self.offsets = np.asarray(z["offsets"], dtype=np.int64)
            self.game_feats = np.asarray(z["game_feats"], dtype=np.float32)
        self.row = {k: i for i, k in enumerate(self.keys.tolist())}

    def rows(self, keys):
        return np.asarray([self.row[k] for k in keys if k in self.row], dtype=np.int64)


def read_catalog(path):
    return json.loads(Path(path).read_text())


def write_catalog(path, catalog):
    return save_json(path, catalog)


def merge_catalogs(catalogs):
    """Union of expansion groups (expand + expand2): players merged by id, games keep their root."""
    out = {"root": None, "group": "+".join(c["group"] for c in catalogs), "games": [], "questions": [],
           "players": []}
    by = {}
    for c in catalogs:
        for g in c["games"]:
            out["games"].append(dict(g, root=c.get("root")))
        for p in c["players"]:
            e = by.setdefault(p["player_id"], {"player_id": p["player_id"], "label": p["label"], "keys": []})
            if e["label"] != p["label"]:
                raise ValueError("player label differs between expansion groups")
            e["keys"].extend(p["keys"])
    out["players"] = list(by.values())
    return out


def players_from_questions(catalog):
    """Union of each player's question games (fit pool players for C/D training)."""
    by = {}
    for q in catalog["questions"]:
        entry = by.setdefault(str(q["player_id"]), {"player_id": str(q["player_id"]),
                                                    "label": int(q["label"]), "keys": []})
        if entry["label"] != int(q["label"]):
            raise ValueError("player label differs across questions")
        for k in q["keys"]:
            if k not in entry["keys"]:
                entry["keys"].append(k)
    return list(by.values())
