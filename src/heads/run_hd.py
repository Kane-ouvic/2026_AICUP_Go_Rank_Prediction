"""HD for one outer fold or the full fit (test posteriors), several seeds (t2-heads2 PLAN).

Identical to run_d.py (same players, inner split, sampler, schedule, selection, temperature, seed averaging)
except: per-move inputs = dense ‖ hslft (single-model version for training and inner validation), and
FIT held-out / test posteriors = average of the M1- and M2-input log-posteriors per seed.

    python run_hd.py --cache-dir OLD/cache_g3m --hs-moves DIR/hs_moves.npz --out DIR --fold {0,1,2,full}
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import BASELINE_OOF, NCLS, OLD_RESULTS, log, player_split, require_slurm, save_json, save_npz, source_hashes
from data import Experiment, class_weights
from hd_model import PackedX, predict_averaged, train_one_x
from hx_feats import HS_FEATS
from movefeat import MOVE_FEATS
from setmodel import DEFAULTS


def main():
    require_slurm("run_hd")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(OLD_RESULTS / "cache_g3m"))
    ap.add_argument("--hs-moves", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline", default=str(BASELINE_OOF))
    ap.add_argument("--d-model", type=int, default=DEFAULTS["d"])
    ap.add_argument("--layers", type=int, default=DEFAULTS["layers"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--start-delay", type=float, default=0.0, help="seconds to sleep before loading (memory peaks)")
    args = ap.parse_args()
    if args.start_delay > 0:
        time.sleep(args.start_delay)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ex = Experiment(args.cache_dir, baseline_path=args.baseline, expect=args.expect)
    if not ex.expand_players or ex.test is None:
        raise SystemExit("HD needs the expansion players and the test cache")
    packed = PackedX([ex.fit, ex.expand, ex.test], args.hs_moves, dev)
    base_exp, base_test = packed.base[1], packed.base[2]
    log(f"packed {packed.moves.shape[0]} moves (+hslft {packed.hs.shape[1]}) on {dev} ({time.time() - t0:.0f}s)")

    fold = None if args.fold == "full" else int(args.fold)
    pfold = {p: f for p, f in zip(ex.players, ex.fold)}
    train_fit = [p for p in ex.fit_players if fold is None or pfold[p["player_id"]] != fold]
    inner = player_split([p["player_id"] for p in train_fit], "D-inner", 0.10)
    val_ids = {p["player_id"] for p, v in zip(train_fit, inner) if v}
    players = [(int(p["label"]), np.asarray(p["rows"])) for p, v in zip(train_fit, inner) if not v]
    players += [(int(p["label"]), np.asarray(p["rows"]) + base_exp) for p in ex.expand_players]
    _, cw = class_weights([lab for lab, _ in players], ex.prior)
    val_q = [i for i, pid in enumerate(ex.players) if pid in val_ids]
    val_questions = [ex.fit_groups[i] for i in val_q]
    val_y = ex.y[val_q]
    if fold is None:
        held_questions = [np.asarray(g) + base_test for g in ex.test_groups]
        held_index = None
    else:
        held_index = np.flatnonzero(ex.fold == fold)
        held_questions = [ex.fit_groups[i] for i in held_index]
        if set(ex.players[held_index]) & ({p["player_id"] for p in train_fit}):
            raise SystemExit("held-out players leaked into training")
    log(f"HD fold={args.fold}: train players {len(players)}, inner-val q {len(val_q)}, held q {len(held_questions)}")
    cfg = {"epochs": args.epochs, "d": args.d_model, "layers": args.layers, "batch": args.batch,
           "ff": 2 * args.d_model}
    in_dim = MOVE_FEATS + HS_FEATS
    probs, infos = [], []
    for s in range(args.seeds):
        seed = args.seed0 + s
        model, T, hist = train_one_x(packed, players, cw, val_questions, val_y, seed, in_dim, cfg, args.max_seconds)
        probs.append(predict_averaged(model, packed, held_questions, T))
        infos.append({"seed": seed, **hist})
        save_npz(out / f"hd_{args.fold}_seed{seed}.npz", posterior=probs[-1],
                 **({"index": held_index} if held_index is not None else {}))
    avg = np.mean(probs, axis=0)
    arrays = {"posterior": avg, "per_seed": np.stack(probs)}
    if held_index is not None:
        arrays["index"] = held_index
    else:
        arrays["test_question_id"] = np.asarray(ex.test_ids)
    digest = save_npz(out / f"d_{args.fold}.npz", **arrays)
    save_json(out / f"d_{args.fold}.json", {"fold": args.fold, "seeds": infos, "cfg": dict(DEFAULTS, **cfg),
                                            "in_dim": in_dim, "train_players": len(players),
                                            "inner_val_questions": len(val_q), "posterior_sha256": digest,
                                            "seconds": round(time.time() - t0, 1), "source_sha256": source_hashes(),
                                            "classes": NCLS})
    log(f"HD fold={args.fold} done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
