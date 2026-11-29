"""Dense HumanSL extraction driver. Slurm only.

python extract.py --groups test,fit,expand,expand2 [--parsers 4 --threads 256 --batch 128 --servers 2]

* plans missing groups (plan.py) under a lock,
* one worker process per visible GPU, one KataGo engine per worker (stream.StreamEngine),
* workers claim 256-game shards through O_EXCL claim files with a heartbeat, so two concurrent
  jobs share the same groups and a resubmitted job resumes (done shards and written games skip),
* each finished shard: read back its per-game npz, write packed/<shard>.npz, then done/<shard>.done,
* when every shard of a group is done: post.py (consistency check that only records, manifest).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from dense_lib import (  # noqa: E402
    OUT, atomic_savez, atomic_write_json, game_payload, pack_games, sha256_file, write_config,
)

STALE_SECONDS = 1200
HEARTBEAT_SECONDS = 60
LOW_WATER_GAMES = 48


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def claim_file(root: Path, shard: str) -> Path:
    return root / "claims" / f"{shard}.claim"


def done_file(root: Path, shard: str) -> Path:
    return root / "done" / f"{shard}.done"


def try_claim(root: Path, shard: str, tag: str, stale: float = STALE_SECONDS) -> bool:
    if done_file(root, shard).exists():
        return False
    path = claim_file(root, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
        except FileExistsError:
            if attempt:
                return False
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < stale:
                return False
            try:  # atomic takeover of a stale claim: only one renamer wins
                os.rename(path, path.with_name(f"{shard}.stale-{tag.replace(':', '_')}-{time.time_ns()}"))
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as handle:
            handle.write(f"{tag} {time.time():.0f} {socket.gethostname()}\n")
        if done_file(root, shard).exists():
            path.unlink(missing_ok=True)
            return False
        return True
    return False


def release_own_claims(groups, tag: str) -> int:
    """A respawned worker drops claims left by its previous incarnation (same job and GPU)."""
    n = 0
    for group in groups:
        claims = OUT / group / "claims"
        if not claims.exists():
            continue
        for path in claims.glob("*.claim"):
            try:
                if path.read_text().split()[0] == tag:
                    path.unlink(missing_ok=True)
                    n += 1
            except (FileNotFoundError, IndexError):
                pass
    return n


class Shard:
    def __init__(self, group, name, games):
        self.group = group
        self.name = name
        self.root = OUT / group
        self.keys = [g["game_key"] for g in games]
        self.paths = [self.root / g["path"] for g in games]
        self.remaining = 0
        self.counts = Counter()
        self.bad = 0
        self.started = time.monotonic()
        self.queries = 0


def finalize_shard(shard: Shard, job_tag: str) -> dict:
    """Read back every per-game npz of the shard, write packed, then the done marker."""
    payloads = []
    for path in shard.paths:
        with np.load(path, allow_pickle=False) as z:
            payloads.append({k: z[k] for k in z.files})
    packed = pack_games(payloads)
    (shard.root / "packed").mkdir(parents=True, exist_ok=True)
    atomic_savez(shard.root / "packed" / f"{shard.name}.npz", **packed)
    status = Counter(str(s).split(":")[0] for s in packed["status"])
    info = {"shard": shard.name, "group": shard.group, "games": len(payloads), "ok": status.get("ok", 0),
            "error": status.get("error", 0), "empty": status.get("empty", 0),
            "bad_entries": int(packed["bad_entries"].sum()), "moves": int(packed["offsets"][-1]),
            "seconds": round(time.monotonic() - shard.started, 1), "job_tag": job_tag,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (shard.root / "done").mkdir(parents=True, exist_ok=True)
    atomic_write_json(done_file(shard.root, shard.name), info)
    for tmp in (shard.root / "games" / shard.name).glob("*.partial.npz"):
        tmp.unlink(missing_ok=True)
    claim_file(shard.root, shard.name).unlink(missing_ok=True)
    return info


# ---------------------------------------------------------------- GPU worker
def gpu_worker(gpu: str, groups: list, config: str, n_parsers: int, max_inflight: int, job: str, slot: str = "",
               cpus=None):
    from stream import StreamEngine
    wid = f"{gpu}{slot}"
    if cpus:
        # Pin this worker (KataGo + parsers inherit it). Unpinned KataGo engines on a shared node spin on
        # whatever cores are free (seen: 20+ cores per engine, half the per-GPU throughput of the 12-CPU bench).
        os.sched_setaffinity(0, set(cpus))
    tag = f"{job}:{wid}"
    progress_path = OUT / "progress" / f"{job}-gpu{wid}.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    released = release_own_claims(groups, tag)
    if released:
        log(f"[gpu{wid}] released {released} claims of a previous incarnation")
    plans = {g: json.loads((OUT / g / "plan.json").read_text()) for g in groups}
    active = {}
    finalize_q = queue.Queue()
    lock = threading.Lock()
    totals = Counter()

    def on_game_done(meta, arrays, status, bad):
        shard = active[(meta["_group"], meta["shard"])]
        payload = game_payload(meta, arrays, status, bad)
        path = shard.root / meta["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez(path, **payload)
        with lock:
            shard.counts[status.split(":")[0]] += 1
            shard.bad += bad
            shard.remaining -= 1
            totals["games"] += 1
            if shard.remaining == 0:
                finalize_q.put(shard)

    engine = StreamEngine(Path(config), gpu, n_parsers, OUT / "logs" / f"engine-{job}-gpu{wid}.stderr",
                          on_game_done, max_inflight=max_inflight, log=log)

    def on_term(*_):
        engine.abort()
        os._exit(143)

    signal.signal(signal.SIGTERM, on_term)

    def finalizer():
        while True:
            shard = finalize_q.get()
            if shard is None:
                return
            try:
                info = finalize_shard(shard, tag)
                log(f"[gpu{wid}] done {shard.group}/{shard.name} games={info['games']} ok={info['ok']} "
                    f"err={info['error']} bad={info['bad_entries']} {info['seconds']}s")
            except Exception as exc:  # noqa: BLE001
                log(f"[gpu{wid}] finalize failed {shard.group}/{shard.name}: {type(exc).__name__}: {exc}")
            finally:
                with lock:
                    active.pop((shard.group, shard.name), None)

    fin = threading.Thread(target=finalizer, daemon=True)
    fin.start()

    def claim_next():
        for group in groups:
            root = OUT / group
            for s in plans[group]["shards"]:
                name = s["name"]
                if (group, name) in active or done_file(root, name).exists():
                    continue
                if try_claim(root, name, tag):
                    return group, name
        return None

    started = time.monotonic()
    last_beat = last_prog = time.monotonic()
    exhausted = False
    try:
        while True:
            if engine.fatal:
                raise RuntimeError(engine.fatal)
            if not exhausted and engine.queued() < LOW_WATER_GAMES:
                got = claim_next()
                if got is None:
                    exhausted = True
                else:
                    group, name = got
                    with gzip.open(OUT / group / "inputs" / f"{name}.json.gz", "rt") as handle:
                        games = json.load(handle)
                    shard = Shard(group, name, games)
                    todo = [g for g, p in zip(games, shard.paths) if not p.exists()]
                    shard.remaining = len(todo)
                    with lock:
                        active[(group, name)] = shard
                    if not todo:
                        finalize_q.put(shard)
                    for g in todo:
                        g["_group"] = group
                        engine.submit(g)
                    log(f"[gpu{wid}] claimed {group}/{name} games={len(games)} todo={len(todo)}")
            now = time.monotonic()
            if now - last_beat > HEARTBEAT_SECONDS:
                with lock:
                    keys = list(active)
                for group, name in keys:
                    try:
                        os.utime(claim_file(OUT / group, name))
                    except FileNotFoundError:
                        pass
                last_beat = now
                if engine.busy() and now - engine.last_progress > 900:
                    raise RuntimeError("no engine progress for 900 s")
            if now - last_prog > 60:
                stats = dict(engine.stats)
                stats.update(gpu=wid, job=job, elapsed=round(now - started, 1),
                             qps=round(stats["queries"] / max(now - started, 1e-9), 1),
                             active=[f"{g}/{n}" for g, n in list(active)], updated=time.strftime("%H:%M:%S"))
                atomic_write_json(progress_path, stats)
                last_prog = now
            with lock:
                idle = not active
            if exhausted and idle and not engine.busy():
                break
            time.sleep(0.25)
        engine.finish()
    except BaseException:
        engine.abort()
        raise
    finally:
        finalize_q.put(None)
        fin.join(timeout=120)
    now = time.monotonic()
    stats = dict(engine.stats)
    stats.update(gpu=wid, job=job, elapsed=round(now - started, 1),
                 qps=round(stats["queries"] / max(now - started, 1e-9), 1), finished=True,
                 messages=engine.msgs[:20], updated=time.strftime("%H:%M:%S"))
    atomic_write_json(progress_path, stats)
    log(f"[gpu{wid}] exit queries={stats['queries']} games={stats['games']} qps={stats['qps']}")


# ---------------------------------------------------------------- main
def plan_with_lock(groups):
    import plan as planner
    missing = [g for g in groups if not (OUT / g / "plan.json").exists()]
    if not missing:
        return
    lock = OUT / "plan.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
    except FileExistsError:
        deadline = time.time() + 3600
        while time.time() < deadline:
            if all((OUT / g / "plan.json").exists() for g in groups):
                return
            if not lock.exists():
                return plan_with_lock(groups)
            time.sleep(20)
        raise SystemExit("waited an hour for another job's plan")
    os.write(fd, os.environ.get("SLURM_JOB_ID", "?").encode())
    os.close(fd)
    try:
        planner.plan_all(tuple(groups))
    finally:
        lock.unlink(missing_ok=True)


def group_complete(group) -> bool:
    path = OUT / group / "plan.json"
    if not path.exists():
        return False
    plan = json.loads(path.read_text())
    return all(done_file(OUT / group, s["name"]).exists() for s in plan["shards"])


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("extraction must run under sbatch")
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="test,fit,expand,expand2")
    ap.add_argument("--parsers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--servers", type=int, default=2)
    ap.add_argument("--max-inflight", type=int, default=40000)
    ap.add_argument("--engines-per-gpu", type=int, default=1)
    ap.add_argument("--pin", type=int, default=1, help="pin each worker to an equal slice of the allowed CPUs")
    ap.add_argument("--extra", default="", help="extra KataGo keys k=v,k=v (search-table sizes only)")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    groups = args.groups.split(",")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    plan_with_lock(groups)
    log(f"plans ready in {time.monotonic() - t0:.1f}s")
    if args.plan_only:
        return
    runtime = Path(os.environ.get("TMPDIR", str(OUT) + "-runtime"))
    runtime.mkdir(parents=True, exist_ok=True)
    config = runtime / f"dense-{job}.cfg"
    extra = dict(kv.split("=", 1) for kv in args.extra.split(",") if kv)
    write_config(config, args.threads, args.batch, args.servers, extra=extra)
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    slots = [g if args.engines_per_gpu == 1 else f"{g}.{k}" for g in gpus for k in range(args.engines_per_gpu)]
    allowed = sorted(os.sched_getaffinity(0))
    per = max(1, len(allowed) // len(gpus))
    # all engines of one GPU share that GPU's CPU slice (bench3b Q4 ran 4 engines on one 12-CPU set)
    cpu_of = {w: (allowed[gpus.index(w.partition(".")[0]) * per:(gpus.index(w.partition(".")[0]) + 1) * per]
                  if args.pin else None) for w in slots}

    def start(wid):
        gpu, _, k = wid.partition(".")
        p = ctx.Process(target=gpu_worker, args=(gpu, groups, str(config), args.parsers, args.max_inflight, job,
                                                 f".{k}" if k else "", cpu_of[wid]), name=f"gpu{wid}")
        p.start()
        return p

    workers = {w: start(w) for w in slots}
    restarts = Counter()
    stopping = {"flag": False}

    def on_term(*_):
        stopping["flag"] = True
        for p in workers.values():
            if p.is_alive():
                p.terminate()
        deadline = time.time() + 20
        for p in workers.values():
            p.join(timeout=max(0.1, deadline - time.time()))
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    log(f"job {job}: {len(slots)} workers on {len(gpus)} GPUs, groups={groups}, parsers={args.parsers}, "
        f"threads={args.threads}, batch={args.batch}, servers={args.servers}, extra={extra}, "
        f"cpus/gpu={per if args.pin else 'unpinned'} of {len(allowed)}")
    post_proc = None
    posted = set()
    while workers or (post_proc is not None and post_proc.is_alive()):
        time.sleep(15)
        for gpu, p in list(workers.items()):
            if p.is_alive():
                continue
            p.join()
            if p.exitcode == 0:
                del workers[gpu]
                continue
            restarts[gpu] += 1
            log(f"worker gpu{gpu} exit {p.exitcode}; restart {restarts[gpu]}/3")
            if restarts[gpu] <= 3 and not stopping["flag"]:
                workers[gpu] = start(gpu)
            else:
                del workers[gpu]
        if post_proc is None or not post_proc.is_alive():
            for group in groups:
                if group in posted or not group_complete(group) or (OUT / group / "manifest.json").exists():
                    continue
                import post
                posted.add(group)
                post_proc = ctx.Process(target=post.run_post, args=(group, job), name=f"post-{group}")
                post_proc.start()
                log(f"post-processing {group} started")
                break
    # final pass: anything completed by the last workers
    for group in groups:
        if group not in posted and group_complete(group) and not (OUT / group / "manifest.json").exists():
            import post
            post.run_post(group, job)
    incomplete = [g for g in groups if not group_complete(g)]
    log(f"job {job} finished; incomplete groups: {incomplete}; restarts: {dict(restarts)}")


if __name__ == "__main__":
    main()
