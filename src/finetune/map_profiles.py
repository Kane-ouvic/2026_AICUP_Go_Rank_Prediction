"""Initial class -> KataGo rank-profile mapping from training-pool target-side moves only.

M[c, r] = mean played-move log-prob of class-c target moves under profile rank_r (29 profiles,
20k..9d), original HumanSL weights. Mapping = strictly increasing assignment (weak -> strong) that
maximises sum_c M[c, r(c)] (dynamic programming). Strictness keeps the 10 metadata rows distinct,
otherwise two classes could never be told apart even after fine-tuning.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402
import hsl_model as H  # noqa: E402
import torch  # noqa: E402

WORK = GP.path("finetune_work")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")


def strict_dp(M):
    C, R = M.shape
    best = np.full((C, R), -np.inf)
    arg = np.zeros((C, R), np.int64)
    best[0] = M[0]
    for c in range(1, C):
        run_best, run_arg = -np.inf, -1
        for r in range(R):
            if r - 1 >= 0 and best[c - 1, r - 1] > run_best:
                run_best, run_arg = best[c - 1, r - 1], r - 1
            if run_arg >= 0:
                best[c, r] = M[c, r] + run_best
                arg[c, r] = run_arg
    r = int(np.argmax(best[C - 1]))
    out = [r]
    for c in range(C - 1, 0, -1):
        r = int(arg[c, r])
        out.append(r)
    return out[::-1]


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run under sbatch")
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("model", "swa"), required=True)
    ap.add_argument("--per-class", type=int, default=20000)
    args = ap.parse_args()
    t0 = time.time()
    files = sorted(glob.glob(str(WORK / "train_rows" / "shard_*.npz")))
    take = {k: [] for k in ("bin", "glob", "move", "cls")}
    have = np.zeros(10, np.int64)
    for p in files:
        with np.load(p) as z:
            sel = np.nonzero(z["is_target"])[0]
            cls = z["cls"][sel]
            for c in range(10):
                need = args.per_class - have[c]
                if need <= 0:
                    continue
                idx = sel[cls == c][:need]
                for k in take:
                    take[k].append(z[k][idx])
                have[c] += len(idx)
        if (have >= args.per_class).all():
            break
    data = {k: np.concatenate(v) for k, v in take.items()}
    dev = torch.device("cuda")
    state, mode = H.read_checkpoint()
    model = H.build_model(state, args.which).to(dev)
    del state
    profiles = K.PROFILE_NAMES
    meta = torch.from_numpy(H.meta_table(profiles)).to(dev)
    sums = np.zeros((10, len(profiles)))
    cnt = np.bincount(data["cls"].astype(np.int64), minlength=10).astype(np.float64)
    cls_t = torch.from_numpy(data["cls"].astype(np.int64))
    with torch.no_grad():
        for s in range(0, len(data["move"]), 2048):
            xb = H.unpack_bits_torch(torch.from_numpy(data["bin"][s:s + 2048]).to(dev))
            gb = torch.from_numpy(data["glob"][s:s + 2048]).to(dev)
            mv = torch.from_numpy(data["move"][s:s + 2048].astype(np.int64)).to(dev)
            legal = H.legal_mask_torch(xb)
            cl = cls_t[s:s + 2048]
            for r in range(len(profiles)):
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = H.policy_forward(model, xb, gb, meta[r].expand(xb.shape[0], -1))[:, H.POLICY_MAIN]
                lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1).double().cpu()
                sums[:, r] += np.bincount(cl.numpy(), weights=lp.numpy(), minlength=10)
    M = sums / cnt[:, None]
    assign = strict_dp(M)
    mapping = [profiles[r] for r in assign]
    out = {"mapping": mapping, "classes": list(RANKS), "profiles": list(profiles), "matrix_mean_logp": M.tolist(),
           "argmax_per_class": [profiles[int(r)] for r in M.argmax(1)], "rows_per_class": cnt.tolist(),
           "which": args.which, "ckpt_load_mode": mode, "source": "training-pool target moves (role 0, HD0/1)",
           "seconds": round(time.time() - t0, 1)}
    (WORK / "data" / "mapping.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("mapping", "argmax_per_class", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
