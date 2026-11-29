"""Second-round stage runner (one Slurm job; the first-round stages are in pipeline_round1.py).

    python pipeline_round2.py main [--skip-hd]   # selftest → leakcheck → HX/HS cache → HB ‖ HJ ‖ HD(4 folds) → E4a → E4a+E4b
    python pipeline_round2.py e4                  # re-run the E4 stage only from existing head outputs
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from common import OLD_RESULTS, RESULTS, log, require_slurm

CODE = Path(__file__).resolve().parent
PY = sys.executable
HX = RESULTS / "cache_hx"
LOGS = RESULTS / "logs"


def run(args, check=True, env=None):
    t0 = time.time()
    log("RUN " + " ".join(args))
    r = subprocess.run([PY, "-B", *args], cwd=str(CODE), env=env)
    log(f"END rc={r.returncode} {time.time() - t0:.0f}s: {args[0]}")
    if check and r.returncode != 0:
        raise SystemExit(f"stage failed: {args}")
    return r.returncode


def popen(args, logname, env):
    log("START " + " ".join(args))
    return subprocess.Popen([PY, "-B", *args], cwd=str(CODE), stdout=open(LOGS / logname, "a"),
                            stderr=subprocess.STDOUT, env=env)


def e4(out, with_hd):
    args = ["run_e4.py", "--out", str(RESULTS / out), "--hx", f"HB:{RESULTS / 'hb'}", "--hx", f"HJ:{RESULTS / 'hj'}",
            "--candidates"]
    if with_hd:
        args += ["--hd", str(RESULTS / "hd")]
    return run(args, check=False)


def main():
    require_slurm("pipeline")
    stage = sys.argv[1]
    extra = sys.argv[2:]
    LOGS.mkdir(parents=True, exist_ok=True)
    if stage == "e4":
        rc = e4("final", with_hd=(RESULTS / "hd" / "d_full.npz").exists())
        raise SystemExit(rc)
    if stage != "main":
        raise SystemExit(f"unknown stage {stage}")
    if run(["selftest.py"], check=False) != 0:
        raise SystemExit("selftest failed; not starting")
    run(["leakcheck.py", "--out", str(RESULTS / "leakcheck.json")])
    if not (HX / "hx_cache.npz").exists():
        run(["build_hx_cache.py", "--out", str(HX)])
    hs = HX / "hs_moves.npz"
    do_hd = hs.exists() and "--skip-hd" not in extra
    if not do_hd:
        log("HD skipped (no per-move hslft inputs or --skip-hd)")
    procs = {}
    for h, thr in (("HB", "4"), ("HJ", "5")):
        env = dict(os.environ, T2H_LGB_THREADS=thr, OMP_NUM_THREADS=thr, MKL_NUM_THREADS=thr)
        procs[h] = popen(["run_hx.py", "--head", h, "--cache-dir", str(OLD_RESULTS / "cache_g3"),
                          "--hx-cache", str(HX / "hx_cache.npz"), "--out", str(RESULTS / h.lower())], f"{h}.log", env)
    dprocs = []
    if do_hd:
        for i, fold in enumerate(("0", "1", "2", "full")):
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            dprocs.append(popen(["run_hd.py", "--cache-dir", str(OLD_RESULTS / "cache_g3m"), "--hs-moves", str(hs),
                                 "--out", str(RESULTS / "hd"), "--fold", fold, "--start-delay", str(75 * i)],
                                f"HD-{fold}.log", env))
    rc = {h: p.wait() for h, p in procs.items()}
    log(f"HB/HJ return codes {rc}")
    rc_e4a = e4("final_e4a", with_hd=False) if not any(rc.values()) else None
    rc_d = [p.wait() for p in dprocs]
    log(f"HD return codes {rc_d}")
    rc_final = e4("final", with_hd=do_hd and not any(rc_d)) if not any(rc.values()) else None
    if any(rc.values()) or any(rc_d) or rc_e4a or rc_final:
        raise SystemExit(f"a stage failed: HB/HJ {rc}, HD {rc_d}, E4a {rc_e4a}, final {rc_final}")


if __name__ == "__main__":
    main()
