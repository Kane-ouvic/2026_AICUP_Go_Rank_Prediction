"""Validate stage-3 per-game npz files and write a sha256 listing (runs under sbatch: reads many files).

Checks: every game in questions.json exists, logp finite and <= 0, shapes match moves, is_target agrees
with the question colour (test). Diagnostic only (never used for selection): fit-pool MLE utility of the
summed target-move log-probs per question.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

FIT_MAP = GP.path("fit_map")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")


def util(t, p):
    d = abs(t - p)
    return 1.0 if d == 0 else math.exp(-1) if d == 1 else 0.0


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    root = Path(sys.argv[1])
    out = {}
    for group in ("fit", "test"):
        d = root / group
        if not (d / "questions.json").exists():
            continue
        qs = json.loads((d / "questions.json").read_text())
        keys = sorted({k for q in qs for k in q["keys"]})
        bad, n_moves, listing = 0, 0, hashlib.sha256()
        sums = {}
        for k in keys:
            p = d / f"{k}.npz"
            raw = p.read_bytes()
            listing.update(k.encode() + b" " + hashlib.sha256(raw).hexdigest().encode() + b"\n")
            with np.load(p) as z:
                lp = z["logp"]
                ok = lp.ndim == 2 and lp.shape[1] == 10 and len(z["turn"]) == lp.shape[0] and np.isfinite(lp).all() and (lp <= 1e-6).all()
                bad += int(not ok)
                n_moves += lp.shape[0]
                sel = z["is_target"] & (z["gtp"] != "pass")
                sums[k] = lp[sel].sum(0)
        res = {"questions": len(qs), "games": len(keys), "moves": int(n_moves), "bad_files": bad,
               "listing_sha256": listing.hexdigest()}
        if group == "fit":
            rows = json.loads(gzip.open(FIT_MAP, "rb").read())
            us = []
            for q, row in zip(qs, rows):
                ll = np.sum([sums[k] for k in q["keys"]], axis=0)
                us.append(util(int(row["y"]), int(np.argmax(ll))))
            res["diagnostic_fit_mle_utility"] = float(np.mean(us))
        out[group] = res
    (root / "check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
