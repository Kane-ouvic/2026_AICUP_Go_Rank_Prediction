"""Head D (set model) for one outer fold or the full fit (test posteriors), several seeds.

    python run_d.py --cache-dir DIR --out DIR --fold {0,1,2,full} [--seeds 5]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import BASELINE_OOF, NCLS, RESULTS, log, player_split, require_slurm, save_json, save_npz, softmax, source_hashes
from data import Experiment, class_weights
from setmodel import DEFAULTS, Packed, predict_logits, train_one


def main():
    require_slurm("run_d")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(RESULTS / "cache"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline", default=str(BASELINE_OOF))
    ap.add_argument("--allow-no-expand", action="store_true")
    ap.add_argument("--d-model", type=int, default=DEFAULTS["d"])
    ap.add_argument("--layers", type=int, default=DEFAULTS["layers"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ex = Experiment(args.cache_dir, baseline_path=args.baseline, expect=args.expect)
    if not ex.expand_players and not args.allow_no_expand:
        raise SystemExit("D runs only with expansion players (PLAN)")
    caches = [ex.fit] + ([ex.expand] if ex.expand is not None else []) + ([ex.test] if ex.test is not None else [])
    packed = Packed(caches, dev)
    base_exp = packed.base[1] if ex.expand is not None else None
    base_test = packed.base[-1] if ex.test is not None else None
    log(f"packed {packed.moves.shape[0]} moves on {dev} ({time.time() - t0:.0f}s)")

    fold = None if args.fold == "full" else int(args.fold)
    fit_players = ex.fit_players
    pfold = {p: f for p, f in zip(ex.players, ex.fold)}
    train_fit = [p for p in fit_players if fold is None or pfold[p["player_id"]] != fold]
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
    log(f"D fold={args.fold}: train players {len(players)}, inner-val q {len(val_q)}, held q {len(held_questions)}")
    cfg = {"epochs": args.epochs, "d": args.d_model, "layers": args.layers, "batch": args.batch,
           "ff": 2 * args.d_model}
    probs, infos = [], []
    for s in range(args.seeds):
        seed = args.seed0 + s
        model, T, hist = train_one(packed, players, cw, val_questions, val_y, seed, cfg, args.max_seconds)
        z = predict_logits(model, packed, held_questions)
        probs.append(softmax(z / T, axis=1))
        infos.append({"seed": seed, **hist})
        save_npz(out / f"d_{args.fold}_seed{seed}.npz", posterior=probs[-1],
                 **({"index": held_index} if held_index is not None else {}))
    avg = np.mean(probs, axis=0)
    arrays = {"posterior": avg, "per_seed": np.stack(probs)}
    if held_index is not None:
        arrays["index"] = held_index
    else:
        arrays["test_question_id"] = np.asarray(ex.test_ids)
    digest = save_npz(out / f"d_{args.fold}.npz", **arrays)
    save_json(out / f"d_{args.fold}.json", {"fold": args.fold, "seeds": infos, "cfg": dict(DEFAULTS, **cfg),
                                            "train_players": len(players), "inner_val_questions": len(val_q),
                                            "posterior_sha256": digest, "seconds": round(time.time() - t0, 1),
                                            "source_sha256": source_hashes(), "classes": NCLS})
    log(f"D fold={args.fold} done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
