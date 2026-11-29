"""Per-group post-processing: consistency check (records only, never fails the job) + manifest.

python post.py --group fit   (inside sbatch; extract.py calls run_post automatically)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from dense_lib import (  # noqa: E402
    FROZEN, OLD_COLS, OUT, allowed_cpus, atomic_write_json, atomic_write_text, sha256_file,
)

sys.path.insert(0, str(FROZEN))
import gopaths as GP  # noqa: E402

# Optional cross-check against the cached features of the first-week pipeline: it is only recorded in
# consistency.json and never fails the job (without these files the record holds the error message).
BASE_DIR = GP.path("baseline_dir")
FIT_FEATURES = BASE_DIR / "fit-features.npz"
TEST_HUMAN = BASE_DIR / "human-features.npz"
TEST_EVIDENCE = BASE_DIR / "evidence.npz"
TEST_BASE = BASE_DIR / "baseline-test-features.npz"
HEADS = BASE_DIR / "frozen-heads.npz"
FIT_EVIDENCE = BASE_DIR / "fit-evidence.npz"
BLOCKS = {"allpos_mean": range(0, 6), "centered_mean": range(6, 12), "centered_std": range(12, 18),
          "gamecentered_std": range(18, 24), "wins": range(24, 30), "counts": range(30, 33)}


def log(*parts):
    print(time.strftime("%H:%M:%S"), "[post]", *parts, flush=True)


def load_packed(group: str) -> dict:
    """game_key -> dict(status, mover, gtp, logp(old cols, float64))."""
    plan = json.loads((OUT / group / "plan.json").read_text())
    games = {}
    for s in plan["shards"]:
        with np.load(OUT / group / "packed" / f"{s['name']}.npz", allow_pickle=False) as z:
            off = z["offsets"]
            keys, status = z["game_key"], z["status"]
            mover, gtp, logp = z["mover"], z["gtp"], z["logp"]
        for i, key in enumerate(keys):
            sl = slice(off[i], off[i + 1])
            games[str(key)] = {"status": str(status[i]), "mover": mover[sl], "gtp": gtp[sl],
                               "logp": logp[sl][:, list(OLD_COLS)].astype(np.float64)}
    return games


def old_block(g: dict, color: str):
    from humansl_core import choose_turns
    moves = [[str(m), str(p)] for m, p in zip(g["mover"], g["gtp"])]
    turns = choose_turns(moves, color, 32, 20, 200)
    block = np.full((32, 6), np.nan)
    row = np.full(32, -1, np.int16)
    if turns:
        block[:len(turns)] = g["logp"][turns]
        row[:len(turns)] = turns
    return block, row


def consistency(group: str) -> dict:
    import frozen_test_contract as c
    from frozen_functions import human_features
    questions = json.loads((OUT / group / "index" / "questions.json").read_text())
    index = {g["game_key"]: g for g in json.loads((OUT / group / "index" / "games.json").read_text())}
    games = load_packed(group)
    with np.load(HEADS, allow_pickle=False) as f:
        heads = {n: {k: f[n + "_" + k].copy() for k in ("mean", "std", "W", "b")} for n in ("baseline", "human")}
    if group == "fit":
        with np.load(FIT_FEATURES, allow_pickle=False) as z:
            cached33, base38 = z["human"].astype(np.float64), z["base"].astype(np.float64)
        y = np.asarray([q["label"] for q in questions])
        sources = {"cached33": str(FIT_FEATURES), "cached38": str(FIT_FEATURES)}
    else:
        with np.load(TEST_HUMAN, allow_pickle=False) as z:
            ids, X = [str(x) for x in z["question_ids"]], z["X"].astype(np.float64)
        with np.load(TEST_BASE, allow_pickle=False) as z:
            bids, B = [str(x) for x in z["question_ids"]], z["X"].astype(np.float64)
        qids = [q["question_id"] for q in questions]
        if ids != qids:
            raise ValueError("test question order mismatch with human-features")
        cached33 = X
        base38 = c.align_baseline(qids, bids, B)
        y = None
        sources = {"cached33": str(TEST_HUMAN), "cached38": str(TEST_BASE)}
    new33 = cached33.copy()
    failed = []
    per_game_blocks = {}
    for q in questions:
        blocks, rows = [], []
        try:
            for key in q["game_keys"]:
                g = games[key]
                if g["status"] != "ok":
                    raise ValueError(f"game status {g['status'][:40]}")
                b, r = old_block(g, q["color"])
                per_game_blocks[key] = (b, r)
                blocks.append(b)
                rows.append(r)
            new33[q["index"]] = human_features(np.asarray(blocks), np.asarray(rows))
        except Exception as exc:  # noqa: BLE001 - recorded only
            failed.append({"question": q["index"], "reason": f"{type(exc).__name__}: {str(exc)[:80]}"})
    ok = np.ones(len(questions), bool)
    ok[[f["question"] for f in failed]] = False
    diff = np.abs(new33 - cached33)[ok]
    ref = np.abs(cached33)[ok]
    rel = diff / np.maximum(ref, 1e-6)
    scale = cached33[ok].std(axis=0)
    per_dim = []
    for d in range(33):
        per_dim.append({"dim": d, "max_abs": float(diff[:, d].max()), "median_abs": float(np.median(diff[:, d])),
                        "median_rel": float(np.median(rel[:, d])), "p95_rel": float(np.quantile(rel[:, d], 0.95)),
                        "max_rel": float(rel[:, d].max()),
                        "p95_scaled": float(np.quantile(diff[:, d] / max(scale[d], 1e-12), 0.95))})
    blocks_summary = {}
    for name, dims in BLOCKS.items():
        dims = list(dims)
        blocks_summary[name] = {
            "median_rel": float(np.median(rel[:, dims])), "p95_rel": float(np.quantile(rel[:, dims], 0.95)),
            "max_rel": float(rel[:, dims].max()), "max_abs": float(diff[:, dims].max()),
            "exact_fraction": float((diff[:, dims] == 0).all(axis=1).mean())}
    p_cached = c.frozen_blend(heads["baseline"], heads["human"], base38, cached33)
    p_new = c.frozen_blend(heads["baseline"], heads["human"], base38, new33)
    d_cached, d_new = c.decode(p_cached), c.decode(p_new)
    agree = float((d_cached == d_new).mean())
    out = {"group": group, "questions": len(questions), "failed_questions": len(failed), "failed": failed[:20],
           "decision_agreement": agree, "decision_agreement_target": 0.98,
           "decision_agreement_ok_questions": float((d_cached == d_new)[ok].mean()),
           "decision_changes": int((d_cached != d_new).sum()),
           "continuous_dims_0_23": {"median_rel": float(np.median(rel[:, :24])),
                                    "p95_rel": float(np.quantile(rel[:, :24], 0.95)),
                                    "max_rel": float(rel[:, :24].max()), "max_abs": float(diff[:, :24].max())},
           "blocks": blocks_summary, "per_dim": per_dim, "sources": sources,
           "heads": str(HEADS), "note": "records only; FP16 + different batch composition gives ~1e-2 per-move noise"}
    if y is not None:
        def utility(dec):
            dist = np.abs(dec - y)
            return float(np.where(dist == 0, 1.0, np.where(dist == 1, math.exp(-1), 0.0)).mean())
        out["utility_in_sample_cached"] = utility(d_cached)
        out["utility_in_sample_recomputed"] = utility(d_new)
        out["utility_note"] = "frozen heads were fit on this pool: in-sample, only for comparing the two inputs"
    out["per_move"] = per_move_check(group, index, per_game_blocks)
    return out


def per_move_check(group, index, per_game_blocks) -> dict:
    """Compare logp at the old 32 turns with the cached per-game evidence (test: frozen run;
    fit: full-modern32-v1)."""
    try:
        if group == "test":
            with np.load(TEST_EVIDENCE, allow_pickle=False) as z:
                keys = [str(k) for k in z["game_keys"]]
                L, T = z["logp"], z["turns"]
            pos = {k: i for i, k in enumerate(keys)}
            lookup = {gk: pos.get(index[gk].get("frozen_key")) for gk in per_game_blocks}
        else:
            if not FIT_EVIDENCE.exists():
                return {"skipped": "no fit evidence file"}
            with np.load(FIT_EVIDENCE, allow_pickle=False) as z:
                k2, L, T = z["keys"], z["logp"], z["turns"]
            pos = {(int(a), int(b)): i for i, (a, b) in enumerate(k2)}
            lookup = {gk: pos.get((index[gk]["file_idx"], index[gk]["row_idx"])) for gk in per_game_blocks}
        diffs, turn_mismatch, missing = [], 0, 0
        for gk, (b, r) in per_game_blocks.items():
            i = lookup.get(gk)
            if i is None:
                missing += 1
                continue
            if not np.array_equal(T[i], r):
                turn_mismatch += 1
                continue
            v = r >= 0
            diffs.append(np.abs(b[v] - L[i][v]).ravel())
        d = np.concatenate(diffs) if diffs else np.zeros(0)
        return {"games_compared": len(diffs), "turn_mismatch": turn_mismatch, "missing": missing,
                "max_abs_logp": float(d.max()) if len(d) else None,
                "mean_abs_logp": float(d.mean()) if len(d) else None,
                "p99_abs_logp": float(np.quantile(d, 0.99)) if len(d) else None,
                "p999_abs_logp": float(np.quantile(d, 0.999)) if len(d) else None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _hash(path):
    return path, sha256_file(path)


def manifest(group: str, job: str, cons: dict | None) -> dict:
    import multiprocessing as mp
    root = OUT / group
    plan = json.loads((root / "plan.json").read_text())
    files = sorted([p for p in (root / "games").rglob("*.npz") if not p.name.endswith(".partial.npz")]
                   + list((root / "packed").glob("s*.npz")) + list((root / "index").glob("*.json"))
                   + list((root / "done").glob("*.done")) + [root / "plan.json"]
                   + ([root / "consistency.json"] if (root / "consistency.json").exists() else []))
    with mp.get_context("fork").Pool(min(32, max(2, allowed_cpus() - 1))) as pool:
        hashes = dict(pool.imap_unordered(_hash, files, chunksize=64))
    lines = [f"{hashes[p]}  {p.relative_to(root)}\n" for p in files]
    atomic_write_text(root / "SHA256SUMS", "".join(lines))
    games = json.loads((root / "index" / "games.json").read_text())
    done = [json.loads((root / "done" / f"{s['name']}.done").read_text()) for s in plan["shards"]]
    progress = {}
    for p in sorted((OUT / "progress").glob("*.json")):
        try:
            progress[p.stem] = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            pass
    out = {"group": group, "games": len(games), "games_ok": sum(d["ok"] for d in done),
           "games_error": sum(d["error"] for d in done), "games_empty": sum(d["empty"] for d in done),
           "bad_entries": sum(d["bad_entries"] for d in done), "moves": sum(d["moves"] for d in done),
           "queries": 17 * sum(d["moves"] for d in done),
           "players": len({g["player_id"] for g in games}),
           "questions": plan.get("questions"),
           "label_counts": dict(sorted(Counter(str(g["label"]) for g in games).items())),
           "hd_counts": dict(sorted(Counter(str(g["hd"]) for g in games).items())),
           "shards": len(plan["shards"]), "shards_done": len(done), "files": len(files),
           "sha256_list": str(root / "SHA256SUMS"), "sha256_list_sha256": sha256_file(root / "SHA256SUMS"),
           "plan_sha256": sha256_file(root / "plan.json"),
           "skipped_at_plan": len(plan.get("skipped", [])),
           "consistency": None if cons is None else {k: cons.get(k) for k in (
               "decision_agreement", "decision_changes", "failed_questions", "continuous_dims_0_23", "per_move")},
           "post_job": job, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "progress_snapshots": progress,
           "code_sha256": {p.name: sha256_file(p) for p in sorted(CODE.glob("*.py"))}}
    for k in ("players_multi_class", "overlaps_fit_games", "players_per_game_count", "seed", "rule"):
        if k in plan:
            out[k] = plan[k]
    atomic_write_json(root / "manifest.json", out)
    return out


def run_post(group: str, job: str) -> None:
    root = OUT / group
    lock = root / "post.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
        os.write(fd, job.encode())
        os.close(fd)
    except FileExistsError:
        log(f"{group}: post.lock exists, skipping")
        return
    t0 = time.monotonic()
    cons = None
    try:
        if group in ("fit", "test"):
            try:
                cons = consistency(group)
                atomic_write_json(root / "consistency.json", cons)
                log(f"{group}: agreement={cons['decision_agreement']:.4f} failed={cons['failed_questions']} "
                    f"rel_med={cons['continuous_dims_0_23']['median_rel']:.2e} "
                    f"rel_p95={cons['continuous_dims_0_23']['p95_rel']:.2e} per_move={cons['per_move']}")
            except Exception as exc:  # noqa: BLE001 - records only
                import traceback
                cons = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}
                atomic_write_json(root / "consistency.json", cons)
                log(f"{group}: consistency error {exc}")
        man = manifest(group, job, cons)
        marker = OUT / "markers" / f"group-{group}.done"
        marker.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(marker, {"group": group, "job_id": job, "games": man["games"],
                                   "games_ok": man["games_ok"], "sha256_list_sha256": man["sha256_list_sha256"],
                                   "seconds": round(time.monotonic() - t0, 1),
                                   "end": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        log(f"{group}: manifest written ({man['files']} files) in {time.monotonic() - t0:.0f}s")
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("post-processing hashes large files; run inside sbatch")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    run_post(a.group, os.environ["SLURM_JOB_ID"])
