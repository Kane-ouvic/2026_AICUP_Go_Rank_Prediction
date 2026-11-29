"""KataGo-input rows for the T2-4 val questions (150 players, 600 questions, 3000 games).

Every non-pass move of the target player in each val game (the evidence v2 quick_eval sums for its
MLE utility). Komi 6.5 for HD0, 0.5 otherwise; Japanese rules. Output: val/val_rows.npz.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402

from go_rank_v2.store import GameStore  # noqa: E402

STORE = GP.path("store")
WORK = GP.path("finetune_work")
_store = None
_hd = None
_offsets = None


def _init():
    global _store, _hd, _offsets
    _store = GameStore(STORE)
    games = np.load(WORK / "data" / "games.npz")
    _hd = games["hd"]
    _offsets = np.concatenate([[0], np.cumsum([fs.n for fs in _store.files])])


def one(args):
    slot, f, g = args
    rec = _store.record(f, g)
    moves = np.asarray(rec.moves)
    movers = np.asarray(rec.movers, bool)
    tb = _store.target_black(f, g)
    pos = [t for t in range(len(moves)) if moves[t] != K.PASS and movers[t] == tb]
    hd = int(_hd[_offsets[f] + g])
    if not pos:
        return slot, None
    binp, glob, mv, pb = K.GameReplay(moves, movers, 6.5 if hd == 0 else 0.5).inputs(pos)
    return slot, {"bin": K.pack_bin(binp), "glob": glob, "move": mv.astype(np.int16),
                  "slot": np.full(len(pos), slot, np.int32), "hd": np.full(len(pos), hd, np.int16),
                  "pla_black": pb}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    t0 = time.time()
    q = json.loads((WORK / "data" / "val_questions.json").read_text())
    players = json.loads((WORK / "data" / "players.json").read_text())
    val_players = set(players["val_players"])
    if set(x["player_id"] for x in q["questions"]) - val_players:
        raise SystemExit("val question player outside the val list")
    jobs = [(i, int(f), int(g)) for i, (f, g) in enumerate(q["games"])]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "12")) - 1
    rows = [None] * len(jobs)
    with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
        for k, (slot, r) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            rows[slot] = r
            if k % 500 == 0:
                print(json.dumps({"done": k, "of": len(jobs), "sec": round(time.time() - t0, 1)}), flush=True)
    rows = [r for r in rows if r is not None]
    out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    (WORK / "val").mkdir(parents=True, exist_ok=True)
    with open(WORK / "val" / ".val_rows.partial.npz", "wb") as fh:
        np.savez(fh, n_games=np.int64(len(jobs)), **out)
    (WORK / "val" / ".val_rows.partial.npz").replace(WORK / "val" / "val_rows.npz")
    summary = {"games": len(jobs), "rows": int(len(out["move"])), "seconds": round(time.time() - t0, 1)}
    (WORK / "val" / "val_rows_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
