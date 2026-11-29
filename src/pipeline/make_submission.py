#!/usr/bin/env python3
"""Final step: pool the question-level posteriors of the members and write the submission.

    python src/pipeline/make_submission.py --config configs/final_system.json --out DIR [--check-against CSV]
                                           [--drop MEMBER ...]

Inputs (all written by the earlier steps, see docs/PIPELINE.md)

    fit_set                                           fit questions: ids, players, labels, folds, reference posterior
    <heads_round1>/final_g1g2/final_posteriors.npz    heads A/B/D trained with two expansion slices, first fine-tuned member
    <finetune_work>/member_{fit,test}.npz             question features of the first fine-tuned model
    <heads_round1>/final_g3/final_posteriors.npz      heads A3/B3/D3 trained with four expansion slices
    <heads_round1>/g3_members/h3_{fit,test}.npz       head H3 (cross-fitted fine-tuned features)
    <heads_round2>/final/final_posteriors.npz         heads HB/HJ/HD
    <heads_round2>/final_e5/e5_posteriors.npz         heads H3o/H3s
    <baseline_dir>/posterior.npz                      reference posterior of the test questions (member "baseline")

Steps

    1. every member is aligned to the fit-question order (out-of-fold posterior) and to the order of the sample
       submission (test posterior);
    2. log-linear pool with non-negative member weights and a class bias: fitted inside each of the three player
       folds (out-of-fold estimate) and on all fit questions (weights used for the test questions);
    3. Bayes decision under the competition metric: 1 for the exact class, e^-1 for a neighbouring class;
    4. submission.csv (sample order, CRLF), pool_posteriors.npz and report.json.

The pool is run_e6.nested(..., "nonneg"), the function that produced the submitted posterior during the competition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401  (puts the repository's src/* folders on sys.path)
import gopaths as GP
from candidate import read_ids
from common import (BEST_TEST_POSTERIOR, BUCKETS, HSLFT_DIR, NCLS, OLD_RESULTS, RANKS, RESULTS, SAMPLE_SUBMISSION, log,
                    normalize_rows, require_slurm, save_json, save_npz, sha256)
from components import align, load_member_npz, lr_member
from data import load_baseline
from eval_lib import bayes_decision
from run_e4 import reorder
from run_e6 import nested

ADJ = float(np.exp(-1.0))
# UTIL[i, j] = score of answering class j when the true class is i
UTIL = np.eye(NCLS) + ADJ * (np.eye(NCLS, k=1) + np.eye(NCLS, k=-1))


def decide(p):
    """Class with the highest expected score under posterior p."""
    return (np.asarray(p) @ UTIL).argmax(axis=1)


def score(pred, y):
    d = np.abs(np.asarray(pred) - np.asarray(y))
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


def load_members(base, tids):
    """Out-of-fold posterior (fit-question order) and test posterior (order ``tids``) of the 14 members."""
    y, players, folds = base["y"], base["player_id"], base["fold"]
    qids = base["question_id"].tolist()
    oof, test, info = {}, {}, {}
    g2 = np.load(OLD_RESULTS / "final_g1g2" / "final_posteriors.npz", allow_pickle=False)
    g3 = np.load(OLD_RESULTS / "final_g3" / "final_posteriors.npz", allow_pickle=False)
    for name, z in (("final_g1g2", g2), ("final_g3", g3)):
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit(f"{name}: out-of-fold rows are not in fit-question order")
    t2, t3 = g2["test_question_id"].astype(str), g3["test_question_id"].astype(str)
    for n in ("A_uni", "B_uni", "D_uni"):
        oof[f"G2:{n}"], test[f"G2:{n}"] = g2[f"oof_{n}"], reorder(g2[f"test_{n}"], t2, tids)
    # first fine-tuned member: saved out-of-fold posterior; the test posterior is refitted from the saved question
    # features exactly as the first-round pooling script did (LR, salt "hslft-lr")
    mf = align(load_member_npz(HSLFT_DIR / "member_fit.npz"), qids)
    mt = align(load_member_npz(HSLFT_DIR / "member_test.npz"), tids)
    o_h, t_h, _ = lr_member(mf["X"], y, players, folds, mt["X"], salt="hslft-lr")
    info["first_finetuned_member_oof_refit_max_abs"] = float(np.abs(normalize_rows(o_h) - g2["oof_member_hslft"]).max())
    oof["G2:hslft"], test["G2:hslft"] = g2["oof_member_hslft"], normalize_rows(t_h)
    for new, old in (("A3_uni", "A_uni"), ("B3_uni", "B_uni"), ("D3_uni", "D_uni")):
        oof[new], test[new] = g3[f"oof_{old}"], reorder(g3[f"test_{old}"], t3, tids)
    oof["H3"] = normalize_rows(align(load_member_npz(OLD_RESULTS / "g3_members" / "h3_fit.npz"), qids)["posterior"])
    test["H3"] = normalize_rows(align(load_member_npz(OLD_RESULTS / "g3_members" / "h3_test.npz"), tids)["posterior"])
    for path, names in ((RESULTS / "final" / "final_posteriors.npz", ("HB_uni", "HJ_uni", "HD_uni")),
                        (RESULTS / "final_e5" / "e5_posteriors.npz", ("H3o", "H3s"))):
        z = np.load(path, allow_pickle=False)
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit(f"{path}: out-of-fold rows are not in fit-question order")
        for n in names:
            oof[n] = normalize_rows(z[f"oof_{n}"])
            test[n] = normalize_rows(reorder(z[f"test_{n}"], z["test_question_id"].astype(str), tids))
    if Path(BEST_TEST_POSTERIOR).exists():
        zb = np.load(BEST_TEST_POSTERIOR, allow_pickle=False)
        oof["baseline"] = base["posterior"]
        test["baseline"] = reorder(zb["probabilities"], zb["question_ids"].astype(str), tids)
    return oof, test, info


def weighted(u, w):
    return float((u * w).sum() / w.sum())


def summary(p, y, num_games, test_prior, confusion=False):
    """Out-of-fold score of a posterior on the fit questions: as drawn, and re-weighted towards the test set
    (equal weight for the four question sizes, classes weighted by the estimated test prior)."""
    pred = decide(p)
    u = score(pred, y)
    gap = np.abs(pred - y)
    out = {"natural": float(u.mean()), "exact": float((gap == 0).mean()), "adjacent": float((gap == 1).mean()),
           "far": float((gap >= 2).mean()),
           "by_games": {str(b): float(u[num_games == b].mean()) for b in BUCKETS},
           "by_class": {RANKS[c]: float(u[y == c].mean()) for c in range(NCLS)}}
    if test_prior is not None:
        pf = np.bincount(y, minlength=NCLS) / len(y)
        share = {b: float(np.mean(num_games == b)) for b in BUCKETS}
        w = np.asarray([1.0 / (len(BUCKETS) * share[int(b)]) for b in num_games]) * (np.asarray(test_prior) / pf)[y]
        out["test_like"] = weighted(u, w)
    if confusion:       # rows: true class, columns: answered class (question counts)
        out["confusion"] = np.bincount(y * NCLS + pred, minlength=NCLS * NCLS).reshape(NCLS, NCLS).tolist()
    return out


def write_csv(path, ids, labels):
    body = "question_id,pred_rank\r\n" + "".join(f"{q},{l}\r\n" for q, l in zip(ids, labels))
    Path(path).write_bytes(body.encode())
    return hashlib.sha256(body.encode()).hexdigest()


def check_format(path, sample_ids):
    raw = Path(path).read_bytes()
    text = raw.decode("ascii")
    lines = text.split("\r\n")
    rows = [ln.split(",") for ln in lines[1:-1]]
    checks = {"ascii": True, "crlf_only": "\n" not in text.replace("\r\n", ""), "ends_with_newline": lines[-1] == "",
              "header": lines[0] == "question_id,pred_rank", "rows": len(rows) == len(sample_ids),
              "two_fields": all(len(r) == 2 for r in rows),
              "ids_in_sample_order": [r[0] for r in rows] == list(sample_ids),
              "labels_valid": all(r[1] in RANKS for r in rows if len(r) == 2)}
    return checks


def main():
    require_slurm("make_submission")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=GP.REPO / "configs" / "final_system.json")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: <submissions>/final)")
    ap.add_argument("--drop", action="append", default=[], help="leave a member out of the pool (repeatable)")
    ap.add_argument("--check-against", type=Path, default=None, help="a submission file to compare with")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.out or GP.path("submissions") / "final"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base = load_baseline()
    y, folds = base["y"], base["fold"]
    num_games = np.asarray(base["num_games"])
    tids = read_ids(SAMPLE_SUBMISSION)
    oof, test, info = load_members(base, tids)
    members = [m for m in cfg["members"] if m not in args.drop]
    missing = [m for m in members if m not in oof]
    if missing:
        raise SystemExit(f"members without posterior files: {missing} (use --drop to leave them out)")
    log(f"{len(members)} members, {len(y)} fit questions, {len(tids)} test questions")

    p_oof, p_test, weights, full, _ = nested(members, oof, test, y, folds, "nonneg")
    w_full = dict(zip(members, np.asarray(full["w"]).tolist()))
    log("weights (all fit questions): " + ", ".join(f"{m} {v:.3f}" for m, v in w_full.items() if v > 1e-10))

    pred = decide(p_test)
    labels = [RANKS[i] for i in pred]
    csv_path = out / "submission.csv"
    digest = write_csv(csv_path, tids, labels)
    fmt = check_format(csv_path, tids)
    test_prior = cfg.get("test_prior_estimate")
    report = {
        "members": members, "dropped": args.drop,
        "pool": {"objective": float(full["obj"]), "converged": bool(full["converged"]), "iterations": int(full["iters"]),
                 "weights": weights, "weights_full_fit": w_full,
                 "zero_weight_members": [m for m, v in w_full.items() if v <= 1e-10]},
        "out_of_fold": {"pool": summary(p_oof, y, num_games, test_prior, confusion=True),
                        "members": {m: summary(normalize_rows(oof[m]), y, num_games, test_prior) for m in members}},
        "submission": {"file": str(csv_path), "sha256": digest, "rows": len(labels),
                       "label_counts": {r: labels.count(r) for r in RANKS}, "format_checks": fmt,
                       "decisions_equal_eval_lib": bool((pred == bayes_decision(normalize_rows(p_test))).all())},
        "inputs": info, "seconds": None,
    }
    exp = cfg.get("expected", {})
    if exp.get("weights_full_fit") and not args.drop:
        diff = max(abs(w_full[m] - exp["weights_full_fit"].get(m, 0.0)) for m in members)
        report["pool"]["max_abs_diff_vs_recorded_weights"] = diff
        log(f"weights vs recorded (rounded to 4 decimals): max |diff| {diff:.2e}")
    if exp.get("submission_sha256"):
        report["submission"]["matches_recorded_sha256"] = digest == exp["submission_sha256"]
    rc = 0
    if args.check_against:
        ref = args.check_against.read_bytes()
        ref_rows = ref.decode().split("\r\n")[1:-1]
        mine = [f"{q},{l}" for q, l in zip(tids, labels)]
        differ = sum(a != b for a, b in zip(mine, ref_rows)) + abs(len(mine) - len(ref_rows))
        same = ref == csv_path.read_bytes()
        report["submission"]["check_against"] = {"file": str(args.check_against), "sha256": sha256(args.check_against),
                                                 "byte_identical": same, "rows_differing": differ}
        log(f"compared with {args.check_against.name}: byte-identical {same}, rows differing {differ}")
        rc = 0 if same else 1
    save_npz(out / "pool_posteriors.npz", oof=p_oof, test=p_test, question_id=np.asarray(base["question_id"]),
             test_question_id=np.asarray(tids))
    report["seconds"] = round(time.time() - t0, 1)
    save_json(out / "report.json", report)
    s = report["out_of_fold"]["pool"]
    log(f"out-of-fold score {s['natural']:.4f}" + (f" (test-like weighting {s['test_like']:.4f})" if "test_like" in s else ""))
    log(f"submission {csv_path} sha256 {digest} format ok {all(fmt.values())}")
    if not all(fmt.values()):
        raise SystemExit(f"format check failed: {fmt}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
