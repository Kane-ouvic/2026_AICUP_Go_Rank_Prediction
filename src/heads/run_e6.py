"""E6 / E6nn (PLAN revision 2): pooling of every question-level posterior built so far (14 members, no selection).

    python run_e6.py --out DIR [--candidates]

E6 = nested per-fold log-linear pooling (heads.fit_pool) + uniform prior; E6nn = same objective with member weights
≥ 0 (scipy L-BFGS-B). Candidate: E6nn if both promotable, else whichever is (class-uniform CI lower bound vs E2_uni > 0).
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from common import (BEST_TEST_POSTERIOR, HSLFT_DIR, NCLS, OLD_RESULTS, RESULTS, SAMPLE_SUBMISSION, log, normalize_rows,
                    require_slurm, save_json, save_npz, sha256, source_hashes)
from candidate import check_candidate, write_candidate
from components import align, load_member_npz, lr_member
from data import fit_prior, load_baseline
from eval_lib import bayes_decision
from evaluate import (balanced_subsample, per_question_utility, reweighted_utility, uniform_prior, uniform_prior_oof)
from heads import apply_pool, fit_pool, log_post
from run_e4 import REF_CSV, change_counts, reorder, views

G2_NPZ = OLD_RESULTS / "final_g1g2" / "final_posteriors.npz"
G3_NPZ = OLD_RESULTS / "final_g3" / "final_posteriors.npz"
G2_MEMBERS = ("G2:A_uni", "G2:B_uni", "G2:D_uni", "G2:hslft", "baseline")
L2 = 1e-3
TOL = 1e-6


def objective(theta, L, y, M):
    """fit_pool's objective: mean CE of Σ w_m L_m + b, + L2 (‖w‖² + ‖b‖²); returns value and gradient."""
    w, b = theta[:M], theta[M:]
    z = np.einsum("nmc,m->nc", L, w) + b
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    val = float((lse - z[np.arange(len(y)), y]).mean() + L2 * (w @ w + b @ b))
    p = np.exp(z - lse[:, None])
    p[np.arange(len(y)), y] -= 1.0
    p /= len(y)
    gw = np.einsum("nc,nmc->m", p, L) + 2 * L2 * w
    gb = p.sum(axis=0) + 2 * L2 * b
    return val, np.concatenate([gw, gb])


def fit_pool_scipy(L, y, nonneg):
    M = L.shape[1]
    x0 = np.concatenate([np.full(M, 1.0 / M), np.zeros(NCLS)])
    bounds = [(0.0, None)] * M + [(None, None)] * NCLS if nonneg else None
    r = minimize(objective, x0, args=(L, y, M), jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 5000, "maxfun": 20000, "gtol": 1e-10, "ftol": 1e-14})
    return {"w": r.x[:M], "b": r.x[M:], "obj": float(r.fun), "converged": bool(r.success), "iters": int(r.nit)}


def nested(names, oof, test, y, folds, method):
    L = np.stack([log_post(oof[n]) for n in names], axis=1)
    Lt = np.stack([log_post(test[n]) for n in names], axis=1)
    p = np.zeros((len(y), NCLS))
    w = {}
    for k in (0, 1, 2):
        trn, held = folds != k, folds == k
        pool = fit_pool(L[trn], y[trn]) if method == "torch" else fit_pool_scipy(L[trn], y[trn], nonneg=True)
        p[held] = apply_pool(pool, L[held])
        w[f"fold{k}"] = {"w": np.asarray(pool["w"]).tolist(), "b": np.asarray(pool["b"]).tolist()}
    full = fit_pool(L, y) if method == "torch" else fit_pool_scipy(L, y, nonneg=True)
    w["full"] = {"w": np.asarray(full["w"]).tolist(), "b": np.asarray(full["b"]).tolist()}
    w["members"] = list(names)
    return p, apply_pool(full, Lt), w, full, L


def main():
    require_slurm("run_e6")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_baseline()
    y, players, folds = base["y"], base["player_id"], base["fold"]
    qids = base["question_id"].tolist()
    prior = fit_prior(y)
    g2, g3 = np.load(G2_NPZ, allow_pickle=False), np.load(G3_NPZ, allow_pickle=False)
    for z in (g2, g3):
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit("OOF rows not aligned")
    tids = g3["test_question_id"].astype(str).tolist()
    oof, test = {}, {}
    t2 = g2["test_question_id"].astype(str)
    for n in ("A_uni", "B_uni", "D_uni"):
        oof[f"G2:{n}"], test[f"G2:{n}"] = g2[f"oof_{n}"], reorder(g2[f"test_{n}"], t2, tids)
    # old FIT-only hslft member: saved OOF; test recomputed exactly as run_final did (lr_member, salt hslft-lr)
    mf = align(load_member_npz(HSLFT_DIR / "member_fit.npz"), qids)
    mt = align(load_member_npz(HSLFT_DIR / "member_test.npz"), tids)
    o_h, t_h, h_info = lr_member(mf["X"], y, players, folds, mt["X"], salt="hslft-lr")
    hslft_oof_diff = float(np.abs(normalize_rows(o_h) - g2["oof_member_hslft"]).max())
    log(f"old hslft member: recomputed OOF vs saved max |diff| {hslft_oof_diff:.3g}")
    oof["G2:hslft"], test["G2:hslft"] = g2["oof_member_hslft"], normalize_rows(t_h)
    zb = np.load(BEST_TEST_POSTERIOR, allow_pickle=False)
    oof["baseline"], test["baseline"] = base["posterior"], reorder(zb["probabilities"], zb["question_ids"].astype(str), tids)
    # G2 reproduction (OOF exact from saved members; test through the recomputed hslft member)
    p2, t2p, _, _, _ = nested(G2_MEMBERS, oof, test, y, folds, "torch")
    repro = {"oof_max_abs": float(np.abs(uniform_prior_oof(p2, y, folds) - g2["oof_E2_uni"]).max()),
             "test_max_abs": float(np.abs(uniform_prior(t2p, prior) - reorder(g2["test_E2_uni"], t2, tids)).max()),
             "hslft_oof_recompute_max_abs": hslft_oof_diff}
    log(f"G2 reproduction: {repro}")
    if max(repro.values()) > TOL:
        raise SystemExit(f"G2 reproduction failed {repro}")
    for new, old in (("A3_uni", "A_uni"), ("B3_uni", "B_uni"), ("D3_uni", "D_uni")):
        oof[new], test[new] = g3[f"oof_{old}"], g3[f"test_{old}"]
    oof["H3"] = normalize_rows(align(load_member_npz(OLD_RESULTS / "g3_members" / "h3_fit.npz"), qids)["posterior"])
    test["H3"] = normalize_rows(align(load_member_npz(OLD_RESULTS / "g3_members" / "h3_test.npz"), tids)["posterior"])
    for path, names in ((RESULTS / "final" / "final_posteriors.npz", ("HB_uni", "HJ_uni", "HD_uni")),
                        (RESULTS / "final_e5" / "e5_posteriors.npz", ("H3o", "H3s"))):
        z = np.load(path, allow_pickle=False)
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit(f"{path} not aligned")
        for n in names:
            oof[n] = normalize_rows(z[f"oof_{n}"])
            test[n] = normalize_rows(reorder(z[f"test_{n}"], z["test_question_id"].astype(str), tids))
    members = ["G2:A_uni", "G2:B_uni", "G2:D_uni", "G2:hslft", "A3_uni", "B3_uni", "D3_uni", "H3",
               "HB_uni", "HJ_uni", "HD_uni", "H3o", "H3s", "baseline"]
    res = {}
    for name, method in (("E6", "torch"), ("E6nn", "nonneg")):
        p, pt, w, full, L = nested(members, oof, test, y, folds, method)
        oof[name], oof[f"{name}_uni"] = p, uniform_prior_oof(p, y, folds)
        test[name], test[f"{name}_uni"] = pt, uniform_prior(pt, prior)
        res[name] = w
        if method == "torch":       # same objective check: unconstrained scipy vs fit_pool on the full pool
            free = fit_pool_scipy(L, y, nonneg=False)
            obj_torch = objective(np.concatenate([full["w"], full["b"]]), L, y, len(members))[0]
            res["objective_check"] = {"fit_pool": obj_torch, "scipy_unconstrained": free["obj"],
                                      "diff": obj_torch - free["obj"]}
            log(f"objective check {res['objective_check']}")
            if abs(obj_torch - free["obj"]) > TOL:
                raise SystemExit("fit_pool and scipy disagree on the pooling objective")
        else:
            res["nonneg_full_fit"] = {"obj": full["obj"], "converged": full["converged"], "iters": full["iters"],
                                      "zero_weights": [m for m, v in zip(members, full["w"]) if v <= 1e-10]}
        log(f"{name} full weights " + ", ".join(f"{m} {v:+.3f}" for m, v in zip(members, w["full"]["w"])))
    u = {n: per_question_utility(oof[n], y) for n in ("E6", "E6_uni", "E6nn", "E6nn_uni")}
    u["E2_uni"] = per_question_utility(normalize_rows(g2["oof_E2_uni"]), y)
    bal = balanced_subsample(u, y)
    reports = {}
    for n in ("E6_uni", "E6nn_uni", "E6", "E6nn"):
        v = views(players, u, None, y, prior, bal, n, "E2_uni", 2000)
        reports[n] = {"natural": float(u[n].mean()), "balanced40x200": bal["mean"][n],
                      "uniform_weighted": reweighted_utility(u[n], y, prior), "vs_E2_uni": v}
        if n.endswith("_uni"):
            reports[n]["verdict"] = "promotable" if v["uniform_weighted"]["lo"] > 0 else "not promotable"
    prom = [n for n in ("E6nn_uni", "E6_uni") if reports[n]["verdict"] == "promotable"]
    cand = prom[0] if prom else None          # E6nn first: chosen if both pass
    cands = []
    if args.candidates and cand:
        d = out / "candidates" / cand
        csv_path = d / "candidate_rank.csv"
        write_candidate(csv_path, tids, bayes_decision(normalize_rows(test[cand])), sample=REF_CSV)
        chk = check_candidate(csv_path, sample=SAMPLE_SUBMISSION, reference=REF_CSV)
        with open(csv_path, newline="") as fa, open(REF_CSV, newline="") as fb:
            chk["order_matches_reference_csv"] = [r[0] for r in csv.reader(fa)][1:] == [r[0] for r in csv.reader(fb)][1:]
        chk["changes_vs_reference"] = change_counts(csv_path, REF_CSV)
        chk["reference_csv_sha256"] = sha256(REF_CSV)
        save_json(d / "checker.json", chk)
        save_json(d / "submission-receipt.json", {
            "candidate": str(csv_path), "candidate_sha256": chk["sha256"], "config": cand, "plan": "t2-heads2 PLAN.md rev2",
            "oof_vs_E2_uni": reports[cand]["vs_E2_uni"], "pool": res[cand[:-4]], "checker": chk,
            "source_sha256": source_hashes(), "upload": "NOT UPLOADED - manual upload by the owner only",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        cands.append({"name": cand, "csv": str(csv_path), "sha256": chk["sha256"], "ok": chk["ok"],
                      "label_counts": chk["label_counts"], "changes": chk["changes_vs_reference"]})
        log(f"candidate {cand}: ok={chk['ok']} {chk['line_ending']} sha256 {chk['sha256']}")
    arrays = {f"oof_{n}": oof[n] for n in ("E6", "E6_uni", "E6nn", "E6nn_uni")}
    arrays.update({f"test_{n}": test[n] for n in ("E6", "E6_uni", "E6nn", "E6nn_uni")})
    arrays.update(test_old_hslft_member=test["G2:hslft"], question_id=np.asarray(qids), test_question_id=np.asarray(tids))
    digest = save_npz(out / "e6_posteriors.npz", **arrays)
    lines = []
    for n in ("E6_uni", "E6nn_uni", "E6", "E6nn"):
        r, v = reports[n], reports[n]["vs_E2_uni"]
        lines.append(f"{n}: nat {r['natural']:.4f} bal {r['balanced40x200']:.4f} uw {r['uniform_weighted']:.4f} | "
                     f"vs E2_uni nat {v['natural']['mean']:+.4f} [{v['natural']['lo']:+.4f}, {v['natural']['hi']:+.4f}] "
                     f"bal {v['balanced40x200']['gain']:+.4f} [{v['balanced40x200']['p2.5']:+.4f}, {v['balanced40x200']['p97.5']:+.4f}] "
                     f"uw {v['uniform_weighted']['mean']:+.4f} [{v['uniform_weighted']['lo']:+.4f}, {v['uniform_weighted']['hi']:+.4f}] "
                     f"{r.get('verdict', '')}")
    for name in ("E6", "E6nn"):
        w = res[name]
        lines.append(f"{name} weights: " + ", ".join(
            f"{m} {w['full']['w'][i]:+.3f} [{min(w[f'fold{k}']['w'][i] for k in range(3)):+.3f}, "
            f"{max(w[f'fold{k}']['w'][i] for k in range(3)):+.3f}]" for i, m in enumerate(members)))
    (out / "e6_table.txt").write_text("\n".join(lines) + "\n")
    save_json(out / "e6_report.json", {"members": members, "reproduction_of_G2": repro, "hslft_member_info": h_info,
                                       "pools": res, "reports": reports, "candidate": cand, "candidates": cands,
                                       "posteriors_sha256": digest, "source_sha256": source_hashes(),
                                       "seconds": round(time.time() - t0, 1)})
    log("\n".join(lines))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
