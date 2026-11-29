"""First-round stage runner (one Slurm job per stage; one GPU).

    python pipeline_round1.py caches        # synthetic tests, then question-feature caches of the fit and test groups
    python pipeline_round1.py g1g2          # heads A, B, D on fit + expand + expand2, first pool  -> final_g1g2
    python pipeline_round1.py g3            # heads A3, B3, D3, H3 on fit + expand..expand4, pool    -> final_g3
    python pipeline_round1.py all           # the three stages in order
    add --dry-run to print the commands without running anything

Every stage starts the same scripts with the same arguments as the stages "provisional" (caches only), "g1g2",
"cache34", "g1b", "cache34m" and "g3" of the runner used during the competition; stages of earlier candidates that
the final system does not use were left out, and so was the --uploaded option of run_final.py (it only added a
comparison with the file uploaded before). Outputs go to the first-round folder (heads_round1 in configs/paths.json).

Needs: the engine-feature groups fit, test, expand, expand2, expand3, expand4 (src/engine_features), member_fit.npz /
member_test.npz of the first fine-tuned model for g1g2 and the cross-fitted features feats_xfit/ for g3 (src/finetune).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["T2H_ROUND"] = "1"       # before importing common: every script started here writes to the first-round folder

from common import DENSE_DIR, HSLFT_DIR, RESULTS, log, require_slurm  # noqa: E402

CODE = Path(__file__).resolve().parent
PY = sys.executable
CACHE = RESULTS / "cache"
LOGS = RESULTS / "logs"
EXPAND4 = ("expand", "expand2", "expand3", "expand4")
DRY = "--dry-run" in sys.argv


def run(args, check=True):
    t0 = time.time()
    log("RUN " + " ".join(args))
    if DRY:
        return 0
    r = subprocess.run([PY, "-B", *args], cwd=str(CODE))
    log(f"END rc={r.returncode} {time.time() - t0:.0f}s: {args[0]}")
    if check and r.returncode != 0:
        raise SystemExit(f"stage failed: {args}")
    return r.returncode


def start(args, logname, env):
    log("START " + " ".join(args) + f"  (log {logname})")
    if DRY:
        return None
    return subprocess.Popen([PY, "-B", *args], cwd=str(CODE), stdout=open(LOGS / logname, "a"),
                            stderr=subprocess.STDOUT, env=env)


def wait(procs):
    return [0 if p is None else p.wait() for p in procs]


def link_fit_test(cache_dir):
    """The fit and test caches are the same for every expansion set: link them instead of rebuilding."""
    if DRY:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    for g in ("fit", "test"):
        for suffix in ("_cache.npz", "_catalog.json", "_cache.json"):
            src, dst = CACHE / f"{g}{suffix}", cache_dir / f"{g}{suffix}"
            if src.exists() and not dst.exists():
                os.symlink(src, dst)


def need_groups(groups, root, what):
    if DRY:
        return
    missing = [g for g in groups if not (root / g / "manifest.json").exists()]
    if missing:
        raise SystemExit(f"{what} missing: {missing}")


def d_folds(cache_dir, out, prefix):
    procs = []
    for fold in ("0", "1", "2", "full"):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        procs.append(start(["run_d.py", "--cache-dir", str(cache_dir), "--out", str(out), "--fold", fold],
                           f"{prefix}-{fold}.log", env))
    return procs


def caches():
    need_groups(("fit", "test"), DENSE_DIR, "engine-feature groups")
    if run(["selftest.py"], check=False) != 0:
        raise SystemExit("selftest failed; not starting")
    for g in ("fit", "test"):
        if DRY or not (CACHE / f"{g}_cache.npz").exists():
            run(["run_cache.py", "--group", g])


def g1g2():
    """Heads A (logistic regression), B (LightGBM) and D (set model) with the expansion slices expand + expand2,
    then the pool of A, B, D, the first fine-tuned member and the reference posterior."""
    need_groups(("expand", "expand2"), DENSE_DIR, "engine-feature groups")
    c1 = RESULTS / "cache_g1"
    link_fit_test(c1)
    if DRY or not (c1 / "expand_cache.npz").exists():
        run(["run_cache.py", "--group", "expand", "--with-expand2", "yes", "--cache-dir", str(c1)])
    abc_env = dict(os.environ, T2H_LGB_THREADS="8", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    abc = start(["run_abc.py", "--cache-dir", str(c1), "--out", str(RESULTS / "abc_g1"), "--heads", "A,B"],
                "abc-g1.log", abc_env)
    rc = wait([abc]) + wait(d_folds(c1, RESULTS / "d_g1", "d-g1"))
    log(f"G1 return codes {rc}")
    if any(rc):
        raise SystemExit("a first-round head failed (see logs)")
    run(["run_final.py", "--out", str(RESULTS / "final_g1g2"), "--abc", str(RESULTS / "abc_g1"),
         "--d", str(RESULTS / "d_g1"), "--hslft-fit", str(HSLFT_DIR / "member_fit.npz"),
         "--hslft-test", str(HSLFT_DIR / "member_test.npz"), "--e2", "--no-e",
         "--candidate-roots", "A,B,D,E2", "--label", "rev7-G1", "--candidates"])


def g3():
    """The same heads with four expansion slices (A3, B3, D3) and head H3 on the cross-fitted fine-tuned features."""
    need_groups(EXPAND4, DENSE_DIR, "engine-feature groups")
    need_groups(("fit", "test") + EXPAND4, HSLFT_DIR / "feats_xfit", "cross-fitted fine-tuned features")
    c3, c3m = RESULTS / "cache_g3", RESULTS / "cache_g3m"
    link_fit_test(c3)
    link_fit_test(c3m)
    if DRY or not (c3 / "expand_cache.npz").exists():        # question statistics only (heads A, B, H3)
        run(["run_cache.py", "--group", "expand", "--expand-groups", ",".join(EXPAND4), "--cache-dir", str(c3),
             "--no-moves"])
    if DRY or not (c3m / "expand_cache.npz").exists():       # with per-move inputs (head D)
        run(["run_cache.py", "--group", "expand", "--expand-groups", ",".join(EXPAND4), "--cache-dir", str(c3m)])
    hc = c3 / "hslft_cache.npz"
    if DRY or not hc.exists():
        run(["build_hslft_cache.py", "--out", str(hc), "--groups", ",".join(("fit", "test") + EXPAND4)])
    lgb_env = dict(os.environ, T2H_LGB_THREADS="6", OMP_NUM_THREADS="5", MKL_NUM_THREADS="5")
    jobs = {"A3": ["run_abc.py", "--cache-dir", str(c3), "--heads", "A", "--out", str(RESULTS / "abc_a3")],
            "H3": ["run_abc.py", "--cache-dir", str(c3), "--heads", "A", "--hslft-cache", str(hc), "--only-hslft",
                   "--out", str(RESULTS / "abc_h3")],
            "B3": ["run_abc.py", "--cache-dir", str(c3), "--heads", "B", "--out", str(RESULTS / "abc_g1b")]}
    procs = [start(v, f"g3-{k}.log", lgb_env) for k, v in jobs.items()]
    rc = wait(procs) + wait(d_folds(c3m, RESULTS / "d_g3", "g3-d"))
    log(f"G3 member return codes {rc}")
    if any(rc):
        raise SystemExit("a G3 member failed (see logs)")
    g3m = RESULTS / "g3_members"
    run(["g3_tools.py", "merge", "--out", str(RESULTS / "abc_g3"), "--src", str(RESULTS / "abc_a3") + ":A",
         "--src", str(RESULTS / "abc_g1b") + ":B"])
    run(["g3_tools.py", "member", "--abc", str(RESULTS / "abc_h3"), "--head", "A",
         "--fit-out", str(g3m / "h3_fit.npz"), "--test-out", str(g3m / "h3_test.npz")])
    run(["run_final.py", "--out", str(RESULTS / "final_g3"), "--abc", str(RESULTS / "abc_g3"),
         "--d", str(RESULTS / "d_g3"), "--hslft-fit", str(g3m / "h3_fit.npz"), "--hslft-test", str(g3m / "h3_test.npz"),
         "--e2", "--no-e", "--candidate-roots", "E2", "--label", "rev9-G3", "--candidates"])


def main():
    stages = {"caches": caches, "g1g2": g1g2, "g3": g3}
    names = [a for a in sys.argv[1:] if a != "--dry-run"]
    if len(names) != 1 or names[0] not in list(stages) + ["all"]:
        raise SystemExit(__doc__)
    if not DRY:
        require_slurm("pipeline_round1")
        LOGS.mkdir(parents=True, exist_ok=True)
    for name in (list(stages) if names[0] == "all" else names):
        log(f"stage {name}")
        stages[name]()


if __name__ == "__main__":
    main()
