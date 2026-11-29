"""Build the HX statistics cache (+ HD per-move hslft inputs) from t2-hslft feats_xfit (compute node only).

    python build_hx_cache.py --out DIR [--moves-cache-dir OLD/cache_g3m] [--no-moves]

Per-move inputs are written in the packed order of the HD caches: fit_cache, expand_cache (cache_g3m), test_cache.
A per-move alignment failure only disables HD (hx_cache.npz is written first).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import DENSE_DIR, HSLFT_DIR, OLD_RESULTS, log, require_slurm, save_json, source_hashes
from hx_feats import build_hx

GROUPS = "fit,test,expand,expand2,expand3,expand4"


def dense_order(cache_dir):
    out = []
    for name in ("fit", "expand", "test"):
        with np.load(Path(cache_dir) / f"{name}_cache.npz", allow_pickle=False) as z:
            out.append((name, z["keys"].astype(str).tolist(), np.asarray(z["offsets"], dtype=np.int64),
                        np.asarray(z["is_target"], dtype=bool)))
        log(f"dense order {name}: {len(out[-1][1])} games, {int(out[-1][2][-1])} moves")
    return out


def main():
    require_slurm("build_hx_cache")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=GROUPS)
    ap.add_argument("--root", default=str(HSLFT_DIR / "feats_xfit"))
    ap.add_argument("--dense-root", default=str(DENSE_DIR))
    ap.add_argument("--moves-cache-dir", default=str(OLD_RESULTS / "cache_g3m"))
    ap.add_argument("--no-moves", action="store_true")
    ap.add_argument("--split-json", default=str(HSLFT_DIR / "data" / "xfit_split.json"))
    args = ap.parse_args()
    t0 = time.time()
    order = None if args.no_moves else dense_order(args.moves_cache_dir)
    try:
        info = build_hx(args.root, [g for g in args.groups.split(",") if g], args.dense_root, args.out,
                        split_json=args.split_json, dense_order=order)
    except SystemExit as e:
        if order is None or not (Path(args.out) / "hx_cache.npz").exists() or "per-move" not in str(e):
            raise
        log(f"per-move inputs disabled: {e}")
        info = {"moves_error": str(e)}
    info.update(seconds=round(time.time() - t0, 1), source_sha256=source_hashes())
    save_json(Path(args.out) / "hx_cache_build.json", info)
    log(f"hx cache done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
