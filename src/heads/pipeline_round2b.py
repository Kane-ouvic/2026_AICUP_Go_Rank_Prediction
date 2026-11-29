"""Second round, part b: unit tests → H3o ‖ H3s → E5 (needs cache_hx/ written by pipeline_round2.py).

    python pipeline_round2b.py
"""
from __future__ import annotations

import os
import subprocess
import sys

from common import OLD_RESULTS, RESULTS, log, require_slurm

PY = sys.executable
CODE = os.path.dirname(os.path.abspath(__file__))


def main():
    require_slurm("pipeline_round2b")
    logs = RESULTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, T2H_SYNTHETIC="1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={os.environ.get('TMPDIR', '/tmp')}/pt",
                        "tests/test_h3hd.py", "tests/test_hslft_feats.py", "tests/test_hx_feats.py"], cwd=CODE, env=env)
    if r.returncode:
        raise SystemExit("unit tests failed")
    hx = RESULTS / "cache_hx" / "hx_cache.npz"
    procs = {}
    for v in ("o", "s"):
        e = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        args = [PY, "-B", "run_h3hd.py", "--variant", v, "--hx-cache", str(hx), "--out", str(RESULTS / f"h3{v}"),
                "--check-old", str(OLD_RESULTS / "cache_g3" / "hslft_cache.npz")]
        log("START " + " ".join(args))
        procs[v] = subprocess.Popen(args, cwd=CODE, env=e, stdout=open(logs / f"H3{v}.log", "a"), stderr=subprocess.STDOUT)
    rc = {v: p.wait() for v, p in procs.items()}
    log(f"H3o/H3s return codes {rc}")
    if any(rc.values()):
        raise SystemExit(f"a variant failed {rc}")
    r = subprocess.run([PY, "-B", "run_e5.py", "--out", str(RESULTS / "final_e5"), "--h3o", str(RESULTS / "h3o"),
                        "--h3s", str(RESULTS / "h3s"), "--candidates"], cwd=CODE)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
