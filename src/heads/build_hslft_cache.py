"""Build the G3 hslft cache from t2-hslft cross-fit per-game files (compute node only).

    python build_hslft_cache.py --out PATH [--groups fit,test,expand,expand2,expand3,expand4] [--check-member]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import DENSE_DIR, HSLFT_DIR, log, require_slurm, save_json
from hslft_feats import build_cache, dense_key, features, game_stats


def check_member(out_json):
    """Recompute the 84-d member features from the full-model feats/fit files and compare with member_fit.npz X."""
    qs = json.loads((HSLFT_DIR / "feats" / "fit" / "questions.json").read_text())
    with np.load(HSLFT_DIR / "member_fit.npz", allow_pickle=False) as z:
        X = z["X"]
        ids = z["question_id"].astype(str).tolist()
    pos = {q: i for i, q in enumerate(ids)}
    cache = {}
    worst, n = 0.0, 0
    for q in qs[:400]:
        keys = q.get("keys") or q.get("game_keys")
        S = 0.0
        for k in keys:
            if k not in cache:
                with np.load(HSLFT_DIR / "feats" / "fit" / f"{k}.npz", allow_pickle=False) as z:
                    cache[k] = game_stats({f: z[f] for f in ("logp", "is_target", "turn", "gtp")})
            S = S + cache[k]
        x = features(S)[0]
        worst = max(worst, float(np.max(np.abs(x - X[pos[q["question_id"]]]))))
        n += 1
    save_json(out_json, {"questions_checked": n, "max_abs_diff_vs_member_X": worst})
    log(f"member definition check on {n} questions: max |diff| = {worst:.3g}")


def main():
    require_slurm("build_hslft_cache")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="fit,test,expand,expand2,expand3,expand4")
    ap.add_argument("--root", default=str(HSLFT_DIR / "feats_xfit"))
    ap.add_argument("--check-member", action="store_true")
    args = ap.parse_args()
    if args.check_member:
        check_member(Path(args.out).with_name("hslft_member_check.json"))
        if args.groups == "none":
            return
    build_cache(args.root, [g for g in args.groups.split(",") if g], DENSE_DIR, args.out)


if __name__ == "__main__":
    main()
