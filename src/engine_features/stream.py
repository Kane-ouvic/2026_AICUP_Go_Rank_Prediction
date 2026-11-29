"""Streaming KataGo analysis client: one engine, P parser processes, no per-batch barrier.

Threads in the owning process:
  writer    : turns submitted games into 17 JSON requests (one per profile, analyzeTurns = all turns),
              bounded by an in-flight query budget.
  reader    : reads raw stdout bytes, cuts at the last newline, hands whole-line blobs to parsers
              round-robin. It never parses JSON.
  collector : receives compact per-query stats from parsers, fills per-game arrays, calls
              on_game_done(meta, arrays, status, bad_entries) when a game is complete.
Parser processes json-decode lines and compute logp/entropy/top1/played_rank/root values with
numpy on whole batches (dense_lib.policy_batch_stats).
"""
from __future__ import annotations

import fcntl
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from dense_lib import (  # noqa: E402
    DENSE_PROFILES, FROZEN, ROOT9D_FIELDS, STRONG_COL, empty_arrays, engine_command, engine_env,
    gtp_to_policy_index, policy_batch_stats,
)

sys.path.insert(0, str(FROZEN))
P = len(DENSE_PROFILES)
F_SETPIPE_SZ = 1031
MAX_LINE = 1 << 20
FLUSH_ROWS = 2048


class EngineFatal(RuntimeError):
    pass


# ---------------------------------------------------------------- parser process
def parser_main(inq, outq, idx):
    games = {}
    acc = {"gid": [], "col": [], "turn": [], "pol": [], "wr": [], "lead": [], "x9": [], "cp": []}

    def flush():
        if not acc["gid"]:
            return
        gid = np.asarray(acc["gid"], np.int64)
        col = np.asarray(acc["col"], np.int64)
        turn = np.asarray(acc["turn"], np.int64)
        pol = np.asarray(acc["pol"], np.float64)
        if pol.ndim != 2 or pol.shape[1] != 362:
            raise ValueError("policy length")
        played = np.asarray([games[g][0][t] for g, t in zip(acc["gid"], acc["turn"])], np.int64)
        logp, ent, top1, rank, bad = policy_batch_stats(pol, played)
        cp_bad = np.asarray(acc["cp"], bool)
        bad = bad | cp_bad
        logp = np.where(cp_bad, np.nan, logp)
        rank = np.where(cp_bad, -1, rank)
        outq.put(("res", gid.astype(np.int32), col.astype(np.int8), turn.astype(np.int16),
                  logp.astype(np.float32), ent.astype(np.float32), top1.astype(np.float32),
                  rank.astype(np.int16), np.asarray(acc["wr"], np.float32), np.asarray(acc["lead"], np.float32),
                  np.asarray(acc["x9"], np.float32).reshape(-1, len(ROOT9D_FIELDS)), bad))
        for v in acc.values():
            v.clear()

    nan4 = [float("nan")] * len(ROOT9D_FIELDS)
    try:
        while True:
            msg = inq.get()
            kind = msg[0]
            if kind == "lines":
                for line in msg[1].split(b"\n"):
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if "error" in d or "warning" in d:
                        outq.put(("msg", "error" if "error" in d else "warning", d.get("id"),
                                  str(d.get("error") or d.get("warning"))[:200], str(d.get("field", ""))[:40]))
                        continue
                    rid = d["id"]
                    gs, cs = rid.split(":")
                    g, c = int(gs), int(cs)
                    t = d["turnNumber"]
                    if d.get("isDuringSearch") is not False:
                        continue  # partials never requested; finals only
                    if g not in games:
                        raise KeyError(f"unregistered game {g}")
                    root = d["rootInfo"]
                    acc["gid"].append(g)
                    acc["col"].append(c)
                    acc["turn"].append(t)
                    acc["pol"].append(d["policy"])
                    acc["wr"].append(root.get("winrate", float("nan")))
                    acc["lead"].append(root.get("scoreLead", float("nan")))
                    acc["x9"].append([root.get(k, float("nan")) for k in ROOT9D_FIELDS] if c == STRONG_COL else nan4)
                    acc["cp"].append(root.get("currentPlayer") != games[g][1][t])
                if len(acc["gid"]) >= FLUSH_ROWS or inq.empty():
                    flush()
            elif kind == "games":
                games.update(msg[1])
            elif kind == "forget":
                for g in msg[1]:
                    games.pop(g, None)
            elif kind == "stop":
                flush()
                break
    except BaseException as exc:  # noqa: BLE001
        import traceback
        outq.put(("fatal", f"parser {idx}: {type(exc).__name__}: {exc}", traceback.format_exc()[-2000:]))
        raise


# ---------------------------------------------------------------- game state
class GameState:
    __slots__ = ("gid", "meta", "n", "arrays", "filled", "failed_cols", "errors", "expected", "resolved",
                 "dups", "bad")

    def __init__(self, gid, meta):
        self.gid = gid
        self.meta = meta
        self.n = len(meta["moves"])
        self.arrays = empty_arrays(self.n)
        self.filled = np.zeros((self.n, P), bool)
        self.failed_cols = set()
        self.errors = []
        self.expected = self.n * P
        self.resolved = 0
        self.dups = 0
        self.bad = 0


class StreamEngine:
    def __init__(self, config: Path, gpu: str, n_parsers: int, stderr_path: Path, on_game_done,
                 max_inflight: int = 40000, log=print, command=None, env=None):
        import multiprocessing as mp
        self.log = log
        self.on_game_done = on_game_done
        self.max_inflight = int(max_inflight)
        self.ctx = mp.get_context("spawn")
        self.inqs = [self.ctx.Queue() for _ in range(n_parsers)]
        self.outq = self.ctx.Queue()
        self.parsers = [self.ctx.Process(target=parser_main, args=(q, self.outq, i), daemon=True)
                        for i, q in enumerate(self.inqs)]
        for p in self.parsers:
            p.start()
        self.stderr_file = open(stderr_path, "ab", buffering=0)
        if command is None and os.environ.get("DENSE_FAKE_ENGINE"):  # unit tests only
            command = json.loads(os.environ["DENSE_FAKE_ENGINE"])
        self.proc = subprocess.Popen(command or engine_command(config), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr_file,
                                     env=env or engine_env(gpu), bufsize=0)
        for fd in (self.proc.stdout.fileno(), self.proc.stdin.fileno()):
            try:
                fcntl.fcntl(fd, F_SETPIPE_SZ, 1 << 20)
            except OSError:
                pass
        self.cond = threading.Condition()
        self.inflight = 0
        self.games = {}
        self.next_gid = 0
        self.send_q = queue.Queue()
        self.fatal = None
        self.closing = False
        self.stats = {"queries": 0, "games": 0, "errors": 0, "warnings": 0, "dups": 0, "bad": 0}
        self.last_progress = time.monotonic()
        self.msgs = []
        self.threads = [threading.Thread(target=self._writer, name="writer", daemon=True),
                        threading.Thread(target=self._reader, name="reader", daemon=True),
                        threading.Thread(target=self._collector, name="collector", daemon=True)]
        for t in self.threads:
            t.start()

    # ------------------------------------------------------------ public
    def submit(self, meta: dict) -> None:
        if self.fatal:
            raise EngineFatal(self.fatal)
        self.send_q.put(meta)

    def queued(self) -> int:
        return self.send_q.qsize()

    def busy(self) -> bool:
        with self.cond:
            return bool(self.games) or self.send_q.qsize() > 0

    def finish(self, timeout: float = 3600.0) -> None:
        """No more submissions: drain, close engine stdin, stop parsers."""
        self.send_q.put(None)
        deadline = time.monotonic() + timeout
        with self.cond:
            while (self.games or self.send_q.qsize()) and not self.fatal:
                if time.monotonic() > deadline:
                    self.fatal = "finish timeout"
                    break
                self.cond.wait(1.0)
        self.closing = True
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            rc = self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        for q in self.inqs:
            q.put(("stop",))
        for p in self.parsers:
            p.join(timeout=30)
        self.outq.put(("stop",))
        for t in self.threads:
            t.join(timeout=30)
        self.stderr_file.close()
        if self.fatal:
            raise EngineFatal(self.fatal)
        if rc != 0:
            raise EngineFatal(f"engine exit {rc}")

    def abort(self) -> None:
        self.closing = True
        try:
            self.proc.kill()
        except OSError:
            pass
        for p in self.parsers:
            if p.is_alive():
                p.kill()
        try:
            self.stderr_file.close()
        except OSError:
            pass

    # ------------------------------------------------------------ threads
    def _set_fatal(self, why: str) -> None:
        with self.cond:
            if not self.fatal:
                self.fatal = why
            self.cond.notify_all()

    def _writer(self):
        from humansl_core import build_request
        try:
            stdin = self.proc.stdin
            while True:
                meta = self.send_q.get()
                if meta is None:
                    return
                n = len(meta["moves"])
                with self.cond:
                    gid = self.next_gid
                    self.next_gid += 1
                    if n == 0:
                        state = GameState(gid, meta)
                        self.games[gid] = state
                if n == 0:
                    self._complete(state)
                    continue
                need = n * P
                with self.cond:
                    while self.inflight > 0 and self.inflight + need > self.max_inflight and not self.fatal:
                        self.cond.wait(1.0)
                    if self.fatal:
                        return
                    self.inflight += need
                    state = GameState(gid, meta)
                    self.games[gid] = state
                played = np.asarray([gtp_to_policy_index(m[1]) for m in meta["moves"]], np.int16)
                mover = "".join(m[0] for m in meta["moves"])
                for q in self.inqs:
                    q.put(("games", {gid: (played, mover)}))
                base = build_request(str(gid), meta["moves"], list(range(n)), DENSE_PROFILES[0],
                                     komi=float(meta["komi"]), initial_stones=meta.get("initial_stones") or None)
                base.pop("id")
                override = base.pop("overrideSettings")
                override.update(ignoreAllHistory=False, nnPolicyTemperature=1.0, rootNumSymmetriesToSample=1)
                body = json.dumps(base, separators=(",", ":"))[1:-1]
                chunks = []
                for col, profile in enumerate(DENSE_PROFILES):
                    ov = dict(override, humanSLProfile=profile)
                    chunks.append('{"id":"%d:%d",%s,"overrideSettings":%s}\n'
                                  % (gid, col, body, json.dumps(ov, separators=(",", ":"))))
                stdin.write("".join(chunks).encode())
                stdin.flush()
        except BaseException as exc:  # noqa: BLE001
            if not self.closing:
                self._set_fatal(f"writer: {type(exc).__name__}: {exc}")

    def _reader(self):
        fd = self.proc.stdout.fileno()
        buf = b""
        rr = 0
        try:
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    if buf.strip():
                        self._set_fatal("engine stdout ended mid-line")
                    elif not self.closing:
                        self._set_fatal("engine stdout EOF")
                    return
                buf += chunk
                cut = buf.rfind(b"\n")
                if cut < 0:
                    if len(buf) > MAX_LINE:
                        self._set_fatal("line overflow")
                        return
                    continue
                blob, buf = buf[:cut], buf[cut + 1:]
                self.inqs[rr].put(("lines", blob))
                rr = (rr + 1) % len(self.inqs)
        except BaseException as exc:  # noqa: BLE001
            if not self.closing:
                self._set_fatal(f"reader: {type(exc).__name__}: {exc}")

    def _collector(self):
        try:
            while True:
                msg = self.outq.get()
                kind = msg[0]
                if kind == "stop":
                    return
                if kind == "fatal":
                    self._set_fatal(msg[1] + "\n" + msg[2])
                    return
                if kind == "msg":
                    self._on_message(*msg[1:])
                    continue
                _, gid, col, turn, logp, ent, top1, rank, wr, lead, x9, bad = msg
                done = []
                resolved = 0
                with self.cond:
                    order = np.argsort(gid, kind="stable")
                    gid, col, turn = gid[order], col[order], turn[order]
                    logp, ent, top1, rank = logp[order], ent[order], top1[order], rank[order]
                    wr, lead, x9, bad = wr[order], lead[order], x9[order], bad[order]
                    bounds = np.flatnonzero(np.diff(gid)) + 1
                    for sl in np.split(np.arange(len(gid)), bounds):
                        g = int(gid[sl[0]])
                        st = self.games.get(g)
                        if st is None:
                            self.stats["dups"] += len(sl)
                            continue
                        t, c = turn[sl].astype(np.int64), col[sl].astype(np.int64)
                        fresh = ~st.filled[t, c]
                        st.dups += int((~fresh).sum())
                        t, c, sl = t[fresh], c[fresh], sl[fresh]
                        st.filled[t, c] = True
                        a = st.arrays
                        a["logp"][t, c] = logp[sl]
                        a["entropy"][t, c] = ent[sl]
                        a["top1"][t, c] = top1[sl]
                        a["played_rank"][t, c] = rank[sl]
                        a["wr"][t, c] = wr[sl]
                        a["lead"][t, c] = lead[sl]
                        strong = c == STRONG_COL
                        if strong.any():
                            a["root9d"][t[strong]] = x9[sl][strong]
                        st.bad += int(bad[sl].sum())
                        st.resolved += len(sl)
                        resolved += len(sl)
                        if st.resolved >= st.expected:
                            done.append(st)
                    self.inflight -= resolved
                    self.stats["queries"] += resolved
                    self.last_progress = time.monotonic()
                    self.cond.notify_all()
                for st in done:
                    self._complete(st)
        except BaseException as exc:  # noqa: BLE001
            import traceback
            self._set_fatal(f"collector: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")

    def _on_message(self, kind, rid, text, field):
        with self.cond:
            self.stats["errors" if kind == "error" else "warnings"] += 1
            if len(self.msgs) < 50:
                self.msgs.append({"kind": kind, "id": rid, "text": text, "field": field})
        if kind != "error":
            return
        if rid is None:
            self._set_fatal(f"engine error without id: {text}")
            return
        g, c = (int(x) for x in str(rid).split(":"))
        done = None
        with self.cond:
            st = self.games.get(g)
            if st is None or c in st.failed_cols:
                return
            st.failed_cols.add(c)
            st.errors.append(text)
            missing = int((~st.filled[:, c]).sum())
            st.resolved += missing
            self.inflight -= missing
            self.cond.notify_all()
            if st.resolved >= st.expected:
                done = st
        if done is not None:
            self._complete(done)

    def _complete(self, st: GameState) -> None:
        with self.cond:
            self.games.pop(st.gid, None)
            self.stats["games"] += 1
            self.stats["bad"] += st.bad
            self.stats["dups"] += st.dups
        for q in self.inqs:
            q.put(("forget", [st.gid]))
        if st.n == 0:
            status = "empty"
        elif st.failed_cols:
            status = "error:" + (st.errors[0] if st.errors else "unknown")[:120]
            for k in ("logp", "entropy", "top1", "wr", "lead", "root9d"):
                st.arrays[k][:] = np.nan
            st.arrays["played_rank"][:] = -1
        else:
            status = "ok"
        try:
            self.on_game_done(st.meta, st.arrays, status, st.bad)
        except BaseException as exc:  # noqa: BLE001
            self._set_fatal(f"on_game_done: {type(exc).__name__}: {exc}")
        with self.cond:
            self.cond.notify_all()
