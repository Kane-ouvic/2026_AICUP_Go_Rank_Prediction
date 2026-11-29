"""Build per-group shard inputs and index files. Runs inside a Slurm job (reads raw CSVs).

Groups:
  test    : 800 questions / 10,000 games from the two test CSVs, sample-submission order.
  fit     : 4,567 questions / 22,835 unique games from fit-map.private.json.gz (v1.1 CSV rows).
  expand  : every v1.1 training player outside the 880 fit players, 20 games each with HD in {0,1},
            drawn with a fixed per-player seed.
  expand2 : the next 20 games of the same per-player permutation (disjoint from expand).
  expand3 : games 41-60 of the same permutation; expand4 : games 61-80 (round 2, 2026-11-08 16:45).
            Planning a later slice re-derives the earlier ones and refuses to write if they differ from
            the already-planned expand/expand2 index (no drift, no overlap).
Parsing is the frozen parse_game (komi 0.5 if HD>0 else 6.5 when no KM; AB/AW setup kept).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from dense_lib import (  # noqa: E402
    FROZEN, OUT, RANKS, allowed_cpus, atomic_write_json, sgf_hash16, sha256_file, shard_name, test_key, train_key,
)

sys.path.insert(0, str(FROZEN))

import gopaths as GP  # noqa: E402

TRAIN_DIR = GP.path("train_csv_v11")
TESTS = GP.path("tests")
FIT_MAP = GP.path("fit_map")
BASELINE_OOF = GP.path("fit_set")
SHARD_SIZE = 256
SEED = 20261108
PER_PLAYER = 20
EXPAND_SLICES = {"expand": (0, 20), "expand2": (20, 40), "expand3": (40, 60), "expand4": (60, 80)}
HD_RE = re.compile(r"HD\[(\d+)\]")
CSV_FIELDS = ["player_id", "game_id", "rank", "color", "sgf_content"]


def _parse(args):
    """Pool task: (sgf_text, color) -> parsed dict or error string."""
    text, color = args
    from frozen_functions import parse_game
    try:
        g = parse_game(text, color)
    except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
        return {"error": f"{type(exc).__name__}:{str(exc)[:80]}"}
    return {"moves": g["moves"], "initial_stones": g["initial_stones"], "komi": g["komi"], "hd": g["hd"],
            "n_old_turns": len(g["turns"])}


def _pool(n=None):
    import multiprocessing as mp
    n = n or max(1, min(48, allowed_cpus() - 1))
    return mp.get_context("fork").Pool(n)


def _write_inputs(args):
    path, games = args
    tmp = Path(str(path) + f".{os.getpid()}.partial")
    with gzip.open(tmp, "wt", compresslevel=1) as handle:
        json.dump(games, handle, separators=(",", ":"))
    os.replace(tmp, path)
    return len(games)


INDEX_FIELDS = ("game_key", "shard", "path", "player_id", "label", "hd", "komi", "target_color", "n_moves",
                "file_idx", "row_idx", "game_id", "sgf_hash16", "overlaps_fit", "question_id", "slot", "frozen_key")


def write_group(group: str, games: list, extra_index: dict, skipped: list, info: dict, pool) -> dict:
    """games: list of dicts with game_key, player_id, label, hd, komi, target_color, moves, initial_stones,
    plus optional index fields. Writes inputs/, index/games.json, plan.json (last)."""
    root = OUT / group
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    (root / "index").mkdir(parents=True, exist_ok=True)
    shards = []
    tasks = []
    index = []
    for s, first in enumerate(range(0, len(games), SHARD_SIZE)):
        name = shard_name(s)
        part = games[first:first + SHARD_SIZE]
        for g in part:
            g["shard"] = name
            g["path"] = f"games/{name}/{g['game_key']}.npz"
            g["n_moves"] = len(g["moves"])
            index.append({k: g[k] for k in INDEX_FIELDS if k in g})
        tasks.append((root / "inputs" / f"{name}.json.gz", part))
        shards.append({"name": name, "games": len(part), "queries": 17 * sum(len(g["moves"]) for g in part)})
    for _ in pool.imap_unordered(_write_inputs, tasks, chunksize=1):
        pass
    atomic_write_json(root / "index" / "games.json", index)
    for name, value in extra_index.items():
        atomic_write_json(root / "index" / f"{name}.json", value)
    plan = {"group": group, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "job_id": os.environ.get("SLURM_JOB_ID"),
            "shard_size": SHARD_SIZE, "games": len(games), "shards": shards,
            "queries": int(sum(s["queries"] for s in shards)), "skipped": skipped,
            "plan_code_sha256": sha256_file(__file__), **info}
    atomic_write_json(root / "plan.json", plan)
    return plan


# ---------------------------------------------------------------- test
def plan_test(pool) -> dict:
    import frozen_test_contract as c
    questions, inputs = c.read_inputs(TESTS / "rank_prediction_test_public.csv",
                                      TESTS / "rank_prediction_test_private.csv",
                                      TESTS / "sample_submission_rank.csv")
    items = [g for q in questions for g in q["games"]]
    parsed = pool.map(_parse, [(g["sgf_text"], g["color"]) for g in items], chunksize=64)
    games, skipped, qrows = [], [], []
    pos = 0
    for qi, q in enumerate(questions):
        keys = []
        for g in q["games"]:
            res = parsed[pos]
            pos += 1
            key = test_key(q["question_id"], g["slot"])
            if "error" in res:
                skipped.append({"game_key": key, "reason": res["error"]})
                continue
            games.append({"game_key": key, "player_id": q["question_id"], "label": -1, "hd": res["hd"],
                          "komi": res["komi"], "target_color": g["color"], "moves": res["moves"],
                          "initial_stones": res["initial_stones"], "question_id": q["question_id"],
                          "slot": g["slot"], "frozen_key": g["key"], "n_old_turns": res["n_old_turns"]})
            keys.append(key)
        qrows.append({"question_id": q["question_id"], "index": qi, "player_id": q["question_id"], "label": -1,
                      "num_games": len(q["games"]), "color": q["games"][0]["color"], "fold": -1, "game_keys": keys})
    info = {"inputs": inputs, "questions": len(qrows), "order": "sample_submission order x slot (= frozen evidence order)",
            "hd_counts": dict(Counter(str(g["hd"]) for g in games))}
    return write_group("test", games, {"questions": qrows}, skipped, info, pool)


# ---------------------------------------------------------------- train scan
def scan_training(fit_keys: set):
    """One pass over the 10 v1.1 CSVs. Returns fit rows (full) and per-player candidate rows."""
    csv.field_size_limit(1 << 24)
    fit_rows = {}
    rows = {}            # (fi, ri) -> (player_id, game_id, color, hd, sgf)
    by_player = defaultdict(list)
    files = {}
    for fi, rank in enumerate(RANKS):
        path = TRAIN_DIR / f"train_{rank}.csv"
        files[path.name] = {"bytes": path.stat().st_size}
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != CSV_FIELDS:
                raise ValueError(f"CSV schema {path.name}")
            for ri, row in enumerate(reader, 2):
                if row["rank"] != rank:
                    raise ValueError("rank column != file class")
                key = (fi, ri)
                sgf = row["sgf_content"]
                m = HD_RE.findall(sgf)
                hd = int(m[0]) if len(m) == 1 else -1
                rec = (row["player_id"], row["game_id"], row["color"], hd, sgf)
                if key in fit_keys:
                    fit_rows[key] = rec
                rows[key] = rec
                by_player[row["player_id"]].append(key)
    return fit_rows, rows, by_player, files


def plan_fit(pool, fit_rows) -> dict:
    groups = json.loads(gzip.open(FIT_MAP, "rb").read())
    with np.load(BASELINE_OOF, allow_pickle=False) as z:
        oof_qid = [str(x) for x in z["question_id"]]
        oof_fold = z["fold"].astype(int)
    fold_of = dict(zip(oof_qid, oof_fold))
    order, owner = [], {}
    for g in groups:
        for s in g["sources"]:
            key = (int(s["file_idx"]), int(s["row_idx"]))
            if key not in owner:
                owner[key] = (g["player_id"], g["color"], g["y"])
                order.append(key)
    missing = [k for k in order if k not in fit_rows]
    if missing:
        raise ValueError(f"fit rows missing from CSV scan: {len(missing)}")
    parsed = pool.map(_parse, [(fit_rows[k][4], fit_rows[k][2]) for k in order], chunksize=64)
    games, skipped = [], []
    for key, res in zip(order, parsed):
        pid, gid, color, hd, sgf = fit_rows[key]
        want_pid, want_color, y = owner[key]
        if (pid, color, key[0]) != (want_pid, want_color, y):
            raise ValueError("fit-map metadata mismatch with v1.1 CSV")
        gk = train_key(*key)
        if "error" in res:
            skipped.append({"game_key": gk, "reason": res["error"]})
            continue
        games.append({"game_key": gk, "player_id": pid, "label": key[0], "hd": res["hd"], "komi": res["komi"],
                      "target_color": color, "moves": res["moves"], "initial_stones": res["initial_stones"],
                      "file_idx": key[0], "row_idx": key[1], "game_id": gid, "sgf_hash16": sgf_hash16(sgf),
                      "n_old_turns": res["n_old_turns"]})
    qrows = []
    for g in groups:
        qrows.append({"question_id": g["question_id"], "index": int(g["oof_index"]), "player_id": g["player_id"],
                      "label": int(g["y"]), "num_games": int(g["size"]), "color": g["color"],
                      "fold": int(fold_of[g["question_id"]]),
                      "game_keys": [train_key(s["file_idx"], s["row_idx"]) for s in g["sources"]]})
    if [q["index"] for q in qrows] != list(range(len(qrows))) or oof_qid != [q["question_id"] for q in qrows]:
        raise ValueError("fit question order != baseline_oof order")
    players = _players(games)
    info = {"questions": len(qrows), "players": len(players), "fit_map_sha256": sha256_file(FIT_MAP),
            "baseline_oof_sha256": sha256_file(BASELINE_OOF),
            "label_counts": dict(Counter(str(g["label"]) for g in games)),
            "hd_counts": dict(Counter(str(g["hd"]) for g in games))}
    return write_group("fit", games, {"questions": qrows, "players": players}, skipped, info, pool)


def _players(games):
    out = {}
    for g in games:
        rec = out.setdefault(g["player_id"], {"label": None, "labels": Counter(), "game_keys": []})
        rec["labels"][str(g["label"])] += 1
        rec["game_keys"].append(g["game_key"])
    for rec in out.values():
        rec["label"] = int(rec["labels"].most_common(1)[0][0])
        rec["labels"] = dict(rec["labels"])
    return out


def player_rng(player_id: str):
    return np.random.default_rng([SEED, int(hashlib.sha256(player_id.encode()).hexdigest()[:8], 16)])


def plan_expand(pool, rows, by_player, fit_players: set, fit_hashes: set, todo=("expand", "expand2")) -> dict:
    """Plans the expand-slice groups in todo. Selection is deterministic; earlier slices that already
    have a plan are re-derived and must match their players.json exactly."""
    perms = {}
    for pid in sorted(by_player):
        if pid in fit_players:
            continue
        cands = sorted(k for k in by_player[pid] if rows[k][3] in (0, 1))
        order = player_rng(pid).permutation(len(cands))
        perms[pid] = [cands[i] for i in order]
    chosen = {pid: [] for pid in perms}
    cursor = {pid: 0 for pid in perms}
    failures = []
    want = max(EXPAND_SLICES[g][1] for g in todo)
    parsed_ok = {}
    while True:
        tasks = []
        for pid, cands in perms.items():
            need = want - len(chosen[pid])
            if need <= 0 or cursor[pid] >= len(cands):
                continue
            take = cands[cursor[pid]:cursor[pid] + need]
            cursor[pid] += len(take)
            tasks.extend((pid, k) for k in take)
        if not tasks:
            break
        results = pool.map(_parse, [(rows[k][4], rows[k][2]) for _, k in tasks], chunksize=64)
        for (pid, key), res in zip(tasks, results):
            if "error" in res or not res["moves"]:
                failures.append({"game_key": train_key(*key), "reason": res.get("error", "empty")})
                continue
            parsed_ok[key] = res
            chosen[pid].append(key)
    for group, (lo, hi) in EXPAND_SLICES.items():
        if group in todo or hi > want or not (OUT / group / "index" / "players.json").exists():
            continue
        done_players = json.loads((OUT / group / "index" / "players.json").read_text())
        for pid in set(done_players) | set(chosen):
            got = [train_key(*k) for k in chosen.get(pid, [])[lo:hi]]
            if got != done_players.get(pid, {}).get("game_keys", []):
                raise ValueError(f"selection drift vs planned {group} for a player; refusing to plan {todo}")
    plans = {}
    first_todo = min(todo, key=lambda g: EXPAND_SLICES[g][0])
    for group, (lo, hi) in EXPAND_SLICES.items():
        if group not in todo:
            continue
        part = slice(lo, hi)
        games = []
        for pid in sorted(chosen):
            for key in chosen[pid][part]:
                res = parsed_ok[key]
                ppid, gid, color, hd, sgf = rows[key]
                h = sgf_hash16(sgf)
                games.append({"game_key": train_key(*key), "player_id": pid, "label": key[0], "hd": res["hd"],
                              "komi": res["komi"], "target_color": color, "moves": res["moves"],
                              "initial_stones": res["initial_stones"], "file_idx": key[0], "row_idx": key[1],
                              "game_id": gid, "sgf_hash16": h, "overlaps_fit": h in fit_hashes,
                              "n_old_turns": res["n_old_turns"]})
        players = _players(games)
        sizes = Counter(len(v["game_keys"]) for v in players.values())
        info = {"players": len(players), "seed": SEED, "per_player": PER_PLAYER,
                "rule": "players not in the 880 fit players; candidates = rows with exactly one HD tag in {0,1}, "
                        "sorted by (file_idx,row_idx), permuted by default_rng([SEED, int(sha256(player_id)[:8],16)]); "
                        "parsable games in permutation order: 1-20 expand, 21-40 expand2, 41-60 expand3, 61-80 expand4",
                "slice": [lo + 1, hi],
                "players_per_game_count": {str(k): v for k, v in sorted(sizes.items())},
                "players_multi_class": sum(len(v["labels"]) > 1 for v in players.values()),
                "players_without_games": sum(1 for pid in chosen if not chosen[pid][part]),
                "overlaps_fit_games": sum(g["overlaps_fit"] for g in games),
                "label_counts": dict(Counter(str(g["label"]) for g in games)),
                "hd_counts": dict(Counter(str(g["hd"]) for g in games)),
                "parse_failures_total": len(failures)}
        plans[group] = write_group(group, games, {"players": players}, failures if group == first_todo else [], info,
                                   pool)
    return plans


def plan_all(groups=("test", "fit", "expand", "expand2"), force=False) -> dict:
    """Plan the requested groups that have no plan.json yet. Returns {group: plan}."""
    out = {}
    todo = [g for g in groups if force or not (OUT / g / "plan.json").exists()]
    for g in groups:
        if g not in todo:
            out[g] = json.loads((OUT / g / "plan.json").read_text())
    if not todo:
        return out
    started = time.monotonic()
    with _pool() as pool:
        if "test" in todo:
            out["test"] = plan_test(pool)
            print(json.dumps({"planned": "test", "games": out["test"]["games"],
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
        train = [g for g in todo if g != "test"]
        if train:
            fit_map = json.loads(gzip.open(FIT_MAP, "rb").read())
            fit_keys = {(int(s["file_idx"]), int(s["row_idx"])) for g in fit_map for s in g["sources"]}
            fit_players = {g["player_id"] for g in fit_map}
            fit_rows, rows, by_player, files = scan_training(fit_keys)
            print(json.dumps({"scanned_rows": len(rows), "players": len(by_player),
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
            fit_hashes = {sgf_hash16(fit_rows[k][4]) for k in fit_keys}
            if "fit" in train:
                out["fit"] = plan_fit(pool, fit_rows)
                print(json.dumps({"planned": "fit", "games": out["fit"]["games"],
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
            exp = tuple(g for g in EXPAND_SLICES if g in train)
            if exp:
                got = plan_expand(pool, rows, by_player, fit_players, fit_hashes, todo=exp)
                out.update(got)
                print(json.dumps({"planned": sorted(got), "games": {k: v["games"] for k, v in got.items()},
                                  "players": {k: v["players"] for k, v in got.items()},
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
    return out


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("planning reads the raw CSVs; run it inside an sbatch job")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="test,fit,expand,expand2")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    plan_all(tuple(a.groups.split(",")), force=a.force)
