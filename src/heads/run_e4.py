"""E4 pooling (t2-heads2 PLAN): G3 members + new heads, nested per-fold log-linear pooling + uniform prior.

    python run_e4.py --out DIR --hx HB:DIR --hx HJ:DIR [--hd DIR] [--candidates]

Reference = G2 (``oof_E2_uni`` of final_g1g2). Pools E4a (7 members) and E4b (E4a + HD, only if HD exists).
Promotion: class-uniform weighted paired gain vs E2_uni, player-cluster bootstrap 2000, CI lower bound > 0.
Candidates only for promotable pools (``_uni`` version), rows in the order of outputs/E2_uni.csv, CRLF.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from common import (BEST_TEST_POSTERIOR, NCLS, OLD_RESULTS, RANKS, SAMPLE_SUBMISSION, log, normalize_rows,
                    require_slurm, save_json, save_npz, sha256, source_hashes)
from candidate import check_candidate, write_candidate
from components import align, load_member_npz
from data import fit_prior, load_baseline
from eval_lib import bayes_decision, paired_bootstrap
from evaluate import (balanced_subsample, compare, per_question_utility, reweighted_gain, reweighted_utility,
                      subsample_gain, uniform_prior, uniform_prior_oof)
from heads import apply_pool, fit_pool, log_post

REF_NPZ = OLD_RESULTS / "final_g1g2" / "final_posteriors.npz"
REF_CSV = OLD_RESULTS / "final_g1g2" / "candidates" / "E2_uni" / "candidate_rank.csv"   # first-round submission
G3_NPZ = OLD_RESULTS / "final_g3" / "final_posteriors.npz"
H3_FIT = OLD_RESULTS / "g3_members" / "h3_fit.npz"
H3_TEST = OLD_RESULTS / "g3_members" / "h3_test.npz"
G3_MEMBERS = ("A3_uni", "B3_uni", "D3_uni", "H3", "baseline")
REPRO_TOL = 1e-6


def reorder(p, ids_from, ids_to):
    pos = {q: i for i, q in enumerate(list(ids_from))}
    if len(pos) != len(ids_from) or set(pos) != set(ids_to):
        raise SystemExit("test id sets differ")
    return np.asarray(p)[[pos[q] for q in ids_to]]


def nested_pool(names, oof, test, y, folds):
    L = np.stack([log_post(oof[n]) for n in names], axis=1)
    p = np.zeros((len(y), NCLS))
    weights = {}
    for k in (0, 1, 2):
        trn, held = folds != k, folds == k
        pool = fit_pool(L[trn], y[trn])
        p[held] = apply_pool(pool, L[held])
        weights[f"fold{k}"] = {"w": pool["w"].tolist(), "b": pool["b"].tolist()}
    full = fit_pool(L, y)
    weights["full"] = {"w": full["w"].tolist(), "b": full["b"].tolist()}
    weights["members"] = list(names)
    pt = apply_pool(full, np.stack([log_post(test[n]) for n in names], axis=1)) if all(n in test for n in names) else None
    return p, pt, weights


def load_hd(directory, n):
    directory = Path(directory)
    oof, seen = np.zeros((n, NCLS)), np.zeros(n, bool)
    for k in (0, 1, 2):
        f = directory / f"d_{k}.npz"
        if not f.exists():
            return None, None, None
        z = np.load(f, allow_pickle=False)
        oof[z["index"]] = z["posterior"]
        seen[z["index"]] = True
    f = directory / "d_full.npz"
    if not seen.all() or not f.exists():
        return None, None, None
    z = np.load(f, allow_pickle=False)
    return oof, z["posterior"], z["test_question_id"].astype(str)


def views(players, u, u_ref, y, prior, bal, name, ref, n_boot):
    return {"natural": paired_bootstrap(players, u[name], u[ref], n_boot=n_boot),
            "balanced40x200": subsample_gain(bal, name, ref),
            "uniform_weighted": reweighted_gain(players, u[name], u[ref], y, prior, n_boot=n_boot)}


def change_counts(cand_csv, ref_csv):
    def read(p):
        with Path(p).open(newline="", encoding="utf-8-sig") as f:
            return {r["question_id"]: r["pred_rank"] for r in csv.DictReader(f)}
    a, b = read(cand_csv), read(ref_csv)
    if set(a) != set(b):
        raise SystemExit("candidate / reference ids differ")
    out = {}
    for part in ("pub", "priv", "all"):
        ids = [q for q in a if part == "all" or q.split("_")[0] == part]
        steps = [abs(RANKS.index(a[q]) - RANKS.index(b[q])) for q in ids]
        out[part] = {"questions": len(ids), "changed": int(sum(s > 0 for s in steps)),
                     "step1": int(sum(s == 1 for s in steps)), "step2": int(sum(s == 2 for s in steps)),
                     "step3plus": int(sum(s >= 3 for s in steps))}
    return out


def main():
    require_slurm("run_e4")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hx", action="append", default=[], help="NAME:DIR with hx_posteriors.npz")
    ap.add_argument("--hd", default=None)
    ap.add_argument("--g3", default=str(G3_NPZ))
    ap.add_argument("--h3-fit", default=str(H3_FIT))
    ap.add_argument("--h3-test", default=str(H3_TEST))
    ap.add_argument("--ref", default=str(REF_NPZ) + ":oof_E2_uni")
    ap.add_argument("--ref-csv", default=str(REF_CSV))
    ap.add_argument("--sample", default=str(SAMPLE_SUBMISSION))
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--baseline-test", default=str(BEST_TEST_POSTERIOR))
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--label", default="t2-heads2")
    ap.add_argument("--test-force-candidates", action="store_true", help="synthetic tests only")
    args = ap.parse_args()
    force = args.test_force_candidates
    if force and not os.environ.get("T2H_SYNTHETIC"):
        raise SystemExit("--test-force-candidates is for synthetic tests only")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_baseline(args.baseline, expect=args.expect) if args.baseline else load_baseline(expect=args.expect)
    y, players, games, folds = base["y"], base["player_id"], base["num_games"], base["fold"]
    qids = base["question_id"].tolist()
    prior = fit_prior(y)

    # ------------------------------------------------------------ G3 members (read-only) + reproduction check
    g3 = np.load(args.g3, allow_pickle=False)
    if g3["question_id"].astype(str).tolist() != qids:
        raise SystemExit("G3 posteriors are not aligned to the baseline rows")
    tids = g3["test_question_id"].astype(str).tolist()
    oof, test = {}, {}
    for new, old in (("A3_uni", "A_uni"), ("B3_uni", "B_uni"), ("D3_uni", "D_uni")):
        oof[new], test[new] = g3[f"oof_{old}"], g3[f"test_{old}"]
    hf = align(load_member_npz(args.h3_fit), qids)
    ht = align(load_member_npz(args.h3_test), tids)
    oof["H3"], test["H3"] = normalize_rows(hf["posterior"]), normalize_rows(ht["posterior"])
    zb = np.load(args.baseline_test, allow_pickle=False)
    oof["baseline"] = base["posterior"]
    test["baseline"] = reorder(zb["probabilities"], zb["question_ids"].astype(str), tids)
    p5, t5, w5 = nested_pool(G3_MEMBERS, oof, test, y, folds)
    repro = {"oof_max_abs": float(np.abs(uniform_prior_oof(p5, y, folds) - g3["oof_E2_uni"]).max()),
             "test_max_abs": float(np.abs(uniform_prior(t5, prior) - g3["test_E2_uni"]).max())}
    log(f"G3 reproduction: {repro}")
    if max(repro.values()) > REPRO_TOL:
        raise SystemExit(f"pooling code does not reproduce final_g3 E2_uni: {repro}")
    h3_uni = g3["oof_member_hslft_uni"]
    if np.abs(uniform_prior_oof(oof["H3"], y, folds) - h3_uni).max() > REPRO_TOL:
        raise SystemExit("H3_uni differs from final_g3 oof_member_hslft_uni")
    oof["H3_uni"] = h3_uni

    # ------------------------------------------------------------ new heads
    new_heads, sources = [], {}
    for spec in args.hx:
        name, d = spec.split(":", 1)
        z = np.load(Path(d) / "hx_posteriors.npz", allow_pickle=False)
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit(f"{name} OOF not aligned")
        oof[name] = normalize_rows(z[f"oof_{name}"])
        test[name] = normalize_rows(reorder(z[f"test_{name}"], z["test_question_id"].astype(str), tids))
        sources[name] = {"dir": d, "sha256": sha256(Path(d) / "hx_posteriors.npz")}
        new_heads.append(name)
    hd_status = "not run"
    if args.hd:
        o, t, hid = load_hd(args.hd, len(y))
        if o is None:
            hd_status = "incomplete"
        else:
            oof["HD"], test["HD"] = normalize_rows(o), normalize_rows(reorder(t, hid, tids))
            sources["HD"] = {"dir": args.hd, "sha256": {f: sha256(Path(args.hd) / f"d_{f}.npz")
                                                        for f in ("0", "1", "2", "full")}}
            new_heads.append("HD")
            hd_status = "complete"
    for h in new_heads:
        oof[f"{h}_uni"] = uniform_prior_oof(oof[h], y, folds)
        test[f"{h}_uni"] = uniform_prior(test[h], prior)

    # ------------------------------------------------------------ registered pools
    pools = {}
    registered = {"E4a": list(G3_MEMBERS) + ["HB_uni", "HJ_uni"]}
    if "HD" in new_heads:
        registered["E4b"] = registered["E4a"] + ["HD_uni"]
    for pname, names in registered.items():
        if not all(n in oof for n in names):
            log(f"{pname}: members missing, skipped ({[n for n in names if n not in oof]})")
            continue
        p, pt, w = nested_pool(names, oof, test, y, folds)
        oof[pname], oof[f"{pname}_uni"] = p, uniform_prior_oof(p, y, folds)
        if pt is not None:
            test[pname], test[f"{pname}_uni"] = pt, uniform_prior(pt, prior)
        pools[pname] = w
        log(f"{pname} full weights " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(names, w["full"]["w"])))

    # ------------------------------------------------------------ evaluation
    rp, rk = args.ref.rsplit(":", 1)
    zr = np.load(rp, allow_pickle=False)
    if zr["question_id"].astype(str).tolist() != qids:
        raise SystemExit("reference OOF not aligned")
    ref = normalize_rows(zr[rk])
    rows_new = [n for h in new_heads for n in (h, f"{h}_uni")] + [n for p in pools for n in (p, f"{p}_uni")]
    u = {n: per_question_utility(oof[n], y) for n in rows_new + ["H3", "H3_uni"]}
    u["E2_uni"] = per_question_utility(ref, y)
    bal = balanced_subsample(u, y)
    reports = {}
    for n in rows_new:
        r = compare(n, oof[n], base["posterior"], y, players, games, n_boot=args.n_boot)
        r["uniform_weighted_utility"] = reweighted_utility(u[n], y, prior)
        r["balanced40x200_utility"] = bal["mean"][n]
        r["vs_E2_uni"] = views(players, u, None, y, prior, bal, n, "E2_uni", args.n_boot)
        r["vs_E2_uni_by_num_games_natural"] = {
            str(b): float((u[n][games == b] - u["E2_uni"][games == b]).mean()) for b in (5, 10, 15, 20)}
        h = n[:-4] if n.endswith("_uni") else n
        if h in new_heads:
            r["vs_H3"] = views(players, u, None, y, prior, bal, n, "H3_uni" if n.endswith("_uni") else "H3", args.n_boot)
        if h in pools and n.endswith("_uni"):
            g = r["vs_E2_uni"]["uniform_weighted"]
            r["verdict"] = "promotable" if g["lo"] > 0 else "not promotable"
            r["pool"] = pools[h]
        reports[n] = r
    ref_views = {}
    for n in ("E2_uni", "H3", "H3_uni"):
        ref_views[n] = {"natural": float(u[n].mean()), "balanced40x200": bal["mean"][n],
                        "uniform_weighted": reweighted_utility(u[n], y, prior)}

    # ------------------------------------------------------------ candidates (promotable pools only)
    cands = []
    if args.candidates:
        for p in pools:
            n = f"{p}_uni"
            if (reports[n].get("verdict") != "promotable" and not force) or n not in test:
                continue
            d = out / "candidates" / n
            csv_path = d / "candidate_rank.csv"
            write_candidate(csv_path, tids, bayes_decision(normalize_rows(test[n])), sample=args.ref_csv)
            chk = check_candidate(csv_path, sample=args.sample, reference=args.ref_csv)
            chk["order_matches_reference_csv"] = [r[0] for r in csv.reader(open(csv_path, newline=""))][1:] == \
                [r[0] for r in csv.reader(open(args.ref_csv, newline=""))][1:]
            chk["changes_vs_reference"] = change_counts(csv_path, args.ref_csv)
            chk["reference_csv_sha256"] = sha256(args.ref_csv)
            save_json(d / "checker.json", chk)
            save_json(d / "submission-receipt.json", {
                "candidate": str(csv_path), "candidate_sha256": chk["sha256"], "config": n, "plan": "t2-heads2 PLAN.md",
                "oof_vs_E2_uni": reports[n]["vs_E2_uni"], "pool": pools[p], "checker": chk,
                "source_sha256": source_hashes(), "upload": "NOT UPLOADED - manual upload by the owner only",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            cands.append({"name": n, "csv": str(csv_path), "sha256": chk["sha256"], "ok": chk["ok"],
                          "label_counts": chk["label_counts"], "changes": chk["changes_vs_reference"]})
            log(f"candidate {n}: ok={chk['ok']} {chk['line_ending']} sha256 {chk['sha256']}")

    # ------------------------------------------------------------ outputs
    arrays = {f"oof_{n}": oof[n] for n in rows_new}
    arrays.update({f"test_{n}": test[n] for n in rows_new if n in test})
    arrays["question_id"] = np.asarray(qids)
    arrays["test_question_id"] = np.asarray(tids)
    digest = save_npz(out / "final_posteriors.npz", **arrays)
    table = []
    for n in rows_new:
        r = reports[n]
        v = r["vs_E2_uni"]
        row = {"name": n, "natural": round(r["utility"], 4), "balanced": round(r["balanced40x200_utility"], 4),
               "uniform": round(r["uniform_weighted_utility"], 4), "nll": round(r["nll"], 4),
               "nat_vs_E2": [round(v["natural"]["mean"], 4), round(v["natural"]["lo"], 4), round(v["natural"]["hi"], 4)],
               "bal_vs_E2": [round(v["balanced40x200"]["gain"], 4), round(v["balanced40x200"]["p2.5"], 4),
                             round(v["balanced40x200"]["p97.5"], 4)],
               "uw_vs_E2": [round(v["uniform_weighted"]["mean"], 4), round(v["uniform_weighted"]["lo"], 4),
                            round(v["uniform_weighted"]["hi"], 4)],
               "verdict": r.get("verdict", "member" if (n[:-4] if n.endswith("_uni") else n) in new_heads
                                else "diagnostic (pre-prior)")}
        if "vs_H3" in r:
            w = r["vs_H3"]
            row.update(nat_vs_H3=[round(w["natural"]["mean"], 4), round(w["natural"]["lo"], 4), round(w["natural"]["hi"], 4)],
                       bal_vs_H3=[round(w["balanced40x200"]["gain"], 4), round(w["balanced40x200"]["p2.5"], 4),
                                  round(w["balanced40x200"]["p97.5"], 4)],
                       uw_vs_H3=[round(w["uniform_weighted"]["mean"], 4), round(w["uniform_weighted"]["lo"], 4),
                                 round(w["uniform_weighted"]["hi"], 4)])
        table.append(row)
    payload = {"label": args.label, "registered_pools": registered, "pools": pools, "hd_status": hd_status,
               "reproduction_of_final_g3": repro, "g3_members_pool_weights_full": w5["full"],
               "reference": {"oof": args.ref, "csv": args.ref_csv, "csv_sha256": sha256(args.ref_csv)},
               "reference_views": ref_views, "sources": sources, "table": table, "reports": reports,
               "candidates": cands, "posteriors_sha256": digest, "fit_prior": prior.tolist(),
               "source_sha256": source_hashes(), "seconds": round(time.time() - t0, 1),
               "rule": "promotable iff class-uniform weighted paired CI lower bound vs E2_uni > 0 (pools, _uni)"}
    save_json(out / "e4_report.json", payload)

    def ci(t):
        return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    md = ["| 設定 | 自然 | 平衡40×200 | 均勻加權 | 自然 vs E2_uni | 平衡 vs E2_uni | 均勻加權 vs E2_uni | 判定 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['name']} | {r['natural']:.4f} | {r['balanced']:.4f} | {r['uniform']:.4f} | {ci(r['nat_vs_E2'])} | "
                  f"{ci(r['bal_vs_E2'])} | {ci(r['uw_vs_E2'])} | {r['verdict']} |")
    md += ["", "| 成員 | 自然 vs H3 | 平衡 vs H3 | 均勻加權 vs H3 |", "|---|---|---|---|"]
    for r in table:
        if "uw_vs_H3" in r:
            md.append(f"| {r['name']} | {ci(r['nat_vs_H3'])} | {ci(r['bal_vs_H3'])} | {ci(r['uw_vs_H3'])} |")
    md.append("\n參考：" + "；".join(f"{n} 自然 {v['natural']:.4f} / 平衡 {v['balanced40x200']:.4f} / 均勻加權 "
                                   f"{v['uniform_weighted']:.4f}" for n, v in ref_views.items()))
    for p, w in pools.items():
        md.append(f"\n{p} 權重（全擬合池）：" + ", ".join(f"{n} {v:+.3f}" for n, v in zip(w["members"], w["full"]["w"])) +
                  "；各折範圍：" + ", ".join(
                      f"{n} [{min(w[f'fold{k}']['w'][i] for k in range(3)):+.3f}, {max(w[f'fold{k}']['w'][i] for k in range(3)):+.3f}]"
                      for i, n in enumerate(w["members"])))
    (out / "oof_table.md").write_text("\n".join(md) + "\n")
    log("\n".join(md))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
