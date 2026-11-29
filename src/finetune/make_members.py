"""Per-question member files for t2-heads (common.py HSLFT_DIR / member_{fit,test}.npz).

From the stage-3 per-game logp (n_moves, 10): for target (T) and opponent (O) non-pass moves,
class-centred mean log-prob (logp - mean over classes) overall and in three phases by move index
([0,50), [50,150), [150,inf)); plus log1p move counts and the mean (uncentred) log-prob level.
84 dims. ``posterior`` = uniform-prior softmax of the summed target log-probs (MLE-style, very peaked).
Fit rows follow baseline_oof / fit-map order (4,567); test rows follow sample_submission (800).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402

WORK = GP.path("finetune_work")
PHASES = ((0, 50), (50, 150), (150, 10 ** 6))
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")


def names():
    out = []
    for side in ("T", "O"):
        out += [f"{side}_all_c{r}" for r in RANKS]
        for a, b in PHASES:
            out += [f"{side}_ph{a}_c{r}" for r in RANKS]
    out += ["log1p_nT", "log1p_nO", "T_level", "O_level"]
    return out


def question_features(paths):
    acc = {}
    for side in ("T", "O"):
        acc[side] = {"all": [np.zeros(10), 0]}
        for a, b in PHASES:
            acc[side][a] = [np.zeros(10), 0]
    lvl = {"T": [0.0, 0], "O": [0.0, 0]}
    tsum = np.zeros(10)
    for p in paths:
        with np.load(p) as z:
            lp = z["logp"].astype(np.float64)
            is_t = z["is_target"]
            ok = z["gtp"] != "pass"
            turn = z["turn"].astype(np.int64)
        cen = lp - lp.mean(1, keepdims=True)
        tsum += lp[is_t & ok].sum(0)
        for side, mask in (("T", is_t & ok), ("O", ~is_t & ok)):
            acc[side]["all"][0] += cen[mask].sum(0)
            acc[side]["all"][1] += int(mask.sum())
            lvl[side][0] += float(lp[mask].mean(1).sum())
            lvl[side][1] += int(mask.sum())
            for a, b in PHASES:
                m = mask & (turn >= a) & (turn < b)
                acc[side][a][0] += cen[m].sum(0)
                acc[side][a][1] += int(m.sum())
    x = []
    for side in ("T", "O"):
        s, n = acc[side]["all"]
        x += list(s / max(n, 1))
        for a, b in PHASES:
            s, n = acc[side][a]
            x += list(s / max(n, 1))
    x += [np.log1p(acc["T"]["all"][1]), np.log1p(acc["O"]["all"][1]),
          lvl["T"][0] / max(lvl["T"][1], 1), lvl["O"][0] / max(lvl["O"][1], 1)]
    z = tsum - tsum.max()
    post = np.exp(z) / np.exp(z).sum()
    return np.asarray(x, np.float64), post


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    feats = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "feats"
    out = {}
    for group in ("fit", "test"):
        qs = json.loads((feats / group / "questions.json").read_text())
        man = json.loads((feats / group / "manifest.json").read_text())
        X, P, ids = [], [], []
        for q in qs:
            x, p = question_features([feats / group / f"{k}.npz" for k in q["keys"]])
            X.append(x)
            P.append(p)
            ids.append(q["question_id"])
        X = np.stack(X)
        P = np.stack(P)
        if not np.isfinite(X).all():
            raise SystemExit(f"non-finite member features in {group}")
        path = WORK / f"member_{group}.npz"
        tmp = WORK / f".member_{group}.partial.npz"
        with open(tmp, "wb") as fh:
            np.savez(fh, question_id=np.asarray(ids), X=X, posterior=P, feature_names=np.asarray(names()))
        tmp.replace(path)
        out[group] = {"path": str(path), "rows": len(ids), "dims": int(X.shape[1]),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "model": man.get("model"),
                      "model_sha256": man.get("model_sha256"), "mapping": man.get("mapping")}
    (WORK / "member_schema.json").write_text(json.dumps({"features": names(), "files": out,
                                                         "doc": __doc__}, indent=2) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
