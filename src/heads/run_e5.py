"""E5o / E5s (PLAN revision 1): the G3 pool with H3 replaced by H3o / H3s; member diagnostics by HD1 share / colour.

    python run_e5.py --out DIR --h3o DIR --h3s DIR [--candidates]

Only E5o may produce a candidate (rule: class-uniform weighted paired CI lower bound vs E2_uni > 0); E5s is diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from common import BEST_TEST_POSTERIOR, SAMPLE_SUBMISSION, log, normalize_rows, require_slurm, save_json, save_npz, sha256, source_hashes
from candidate import check_candidate, write_candidate
from components import align, load_member_npz
from data import fit_prior, load_baseline
from eval_lib import bayes_decision, paired_bootstrap
from evaluate import (balanced_subsample, compare, per_question_utility, reweighted_gain, reweighted_utility,
                      uniform_prior, uniform_prior_oof)
from run_e4 import G3_MEMBERS, G3_NPZ, H3_FIT, H3_TEST, REF_CSV, REF_NPZ, REPRO_TOL, change_counts, nested_pool, reorder, views

SHARE_BINS = (("hd1_0", lambda s: s == 0), ("hd1_(0,0.34]", lambda s: (s > 0) & (s <= 0.34)), ("hd1_>0.34", lambda s: s > 0.34))


def subgroup(players, ua, ub, y, prior, mask):
    if mask.sum() == 0:
        return {"questions": 0}
    nat = paired_bootstrap(players[mask], ua[mask], ub[mask])
    uw = reweighted_gain(players[mask], ua[mask], ub[mask], y[mask], prior)
    return {"questions": int(mask.sum()), "players": int(len(set(players[mask].tolist()))),
            "natural": [nat["mean"], nat["lo"], nat["hi"]], "uniform_weighted": [uw["mean"], uw["lo"], uw["hi"]]}


def main():
    require_slurm("run_e5")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--h3o", required=True)
    ap.add_argument("--h3s", required=True)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--expect", type=int, default=4567)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_baseline(expect=args.expect)
    y, players, games, folds = base["y"], base["player_id"], base["num_games"], base["fold"]
    qids = base["question_id"].tolist()
    prior = fit_prior(y)
    g3 = np.load(G3_NPZ, allow_pickle=False)
    if g3["question_id"].astype(str).tolist() != qids:
        raise SystemExit("G3 posteriors not aligned")
    tids = g3["test_question_id"].astype(str).tolist()
    oof, test = {}, {}
    for new, old in (("A3_uni", "A_uni"), ("B3_uni", "B_uni"), ("D3_uni", "D_uni")):
        oof[new], test[new] = g3[f"oof_{old}"], g3[f"test_{old}"]
    oof["H3"] = normalize_rows(align(load_member_npz(H3_FIT), qids)["posterior"])
    test["H3"] = normalize_rows(align(load_member_npz(H3_TEST), tids)["posterior"])
    zb = np.load(BEST_TEST_POSTERIOR, allow_pickle=False)
    oof["baseline"], test["baseline"] = base["posterior"], reorder(zb["probabilities"], zb["question_ids"].astype(str), tids)
    p5, t5, _ = nested_pool(G3_MEMBERS, oof, test, y, folds)
    repro = {"oof_max_abs": float(np.abs(uniform_prior_oof(p5, y, folds) - g3["oof_E2_uni"]).max()),
             "test_max_abs": float(np.abs(uniform_prior(t5, prior) - g3["test_E2_uni"]).max())}
    if max(repro.values()) > REPRO_TOL:
        raise SystemExit(f"G3 reproduction failed {repro}")
    oof["H3_uni"] = g3["oof_member_hslft_uni"]
    share = color = None
    infos = {}
    for name, d in (("H3o", args.h3o), ("H3s", args.h3s)):
        z = np.load(Path(d) / "h3hd_posteriors.npz", allow_pickle=False)
        if z["question_id"].astype(str).tolist() != qids:
            raise SystemExit(f"{name} not aligned")
        oof[name] = normalize_rows(z[f"oof_{name}"])
        test[name] = normalize_rows(reorder(z[f"test_{name}"], z["test_question_id"].astype(str), tids))
        oof[f"{name}_uni"], test[f"{name}_uni"] = uniform_prior_oof(oof[name], y, folds), uniform_prior(test[name], prior)
        share, color = z["fit_hd1_share"], z["fit_color"].astype(str)
        infos[name] = json.loads((Path(d) / "h3hd_report.json").read_text())["info"]
    pools, registered = {}, {"E5o": ["A3_uni", "B3_uni", "D3_uni", "H3o", "baseline"],
                             "E5s": ["A3_uni", "B3_uni", "D3_uni", "H3s", "baseline"]}
    for pname, names in registered.items():
        p, pt, w = nested_pool(names, oof, test, y, folds)
        oof[pname], oof[f"{pname}_uni"] = p, uniform_prior_oof(p, y, folds)
        test[pname], test[f"{pname}_uni"] = pt, uniform_prior(pt, prior)
        pools[pname] = w
        log(f"{pname} full weights " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(names, w["full"]["w"])))
    zr = np.load(REF_NPZ, allow_pickle=False)
    if zr["question_id"].astype(str).tolist() != qids:
        raise SystemExit("reference not aligned")
    rows = ["H3o", "H3o_uni", "H3s", "H3s_uni", "E5o", "E5o_uni", "E5s", "E5s_uni"]
    u = {n: per_question_utility(oof[n], y) for n in rows + ["H3", "H3_uni"]}
    u["E2_uni"] = per_question_utility(normalize_rows(zr["oof_E2_uni"]), y)
    bal = balanced_subsample(u, y)
    reports = {}
    for n in rows:
        r = compare(n, oof[n], base["posterior"], y, players, games)
        r.pop("verdict", None)              # compare()'s verdict is vs the old baseline; not used here
        r["uniform_weighted_utility"] = reweighted_utility(u[n], y, prior)
        r["balanced40x200_utility"] = bal["mean"][n]
        r["vs_E2_uni"] = views(players, u, None, y, prior, bal, n, "E2_uni", 2000)
        ref = "H3_uni" if n.endswith("_uni") else "H3"
        if n.startswith("H3"):
            r["vs_H3"] = views(players, u, None, y, prior, bal, n, ref, 2000)
        comp_ref = ref if n.startswith("H3") else "E2_uni"
        r["split_vs"] = comp_ref
        r["split"] = {lab: subgroup(players, u[n], u[comp_ref], y, prior, f(share)) for lab, f in SHARE_BINS}
        r["split"].update({f"color_{c}": subgroup(players, u[n], u[comp_ref], y, prior, color == c) for c in ("B", "W", "mixed")})
        if n in ("E5o_uni", "E5s_uni"):
            g = r["vs_E2_uni"]["uniform_weighted"]
            ok = g["lo"] > 0
            r["verdict"] = ("promotable" if ok else "not promotable") if n == "E5o_uni" else \
                ("diagnostic only (would pass)" if ok else "diagnostic only (would not pass)")
            r["pool"] = pools[n[:-4]]
        reports[n] = r
    cands = []
    if args.candidates and reports["E5o_uni"]["verdict"] == "promotable":
        n = "E5o_uni"
        d = out / "candidates" / n
        csv_path = d / "candidate_rank.csv"
        write_candidate(csv_path, tids, bayes_decision(normalize_rows(test[n])), sample=REF_CSV)
        chk = check_candidate(csv_path, sample=SAMPLE_SUBMISSION, reference=REF_CSV)
        with open(csv_path, newline="") as fa, open(REF_CSV, newline="") as fb:
            chk["order_matches_reference_csv"] = [r[0] for r in csv.reader(fa)][1:] == [r[0] for r in csv.reader(fb)][1:]
        chk["changes_vs_reference"] = change_counts(csv_path, REF_CSV)
        chk["reference_csv_sha256"] = sha256(REF_CSV)
        save_json(d / "checker.json", chk)
        save_json(d / "submission-receipt.json", {
            "candidate": str(csv_path), "candidate_sha256": chk["sha256"], "config": n, "plan": "t2-heads2 PLAN.md rev1",
            "oof_vs_E2_uni": reports[n]["vs_E2_uni"], "pool": pools["E5o"], "checker": chk,
            "source_sha256": source_hashes(), "upload": "NOT UPLOADED - manual upload by the owner only",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        cands.append({"name": n, "csv": str(csv_path), "sha256": chk["sha256"], "ok": chk["ok"],
                      "label_counts": chk["label_counts"], "changes": chk["changes_vs_reference"]})
        log(f"candidate {n}: ok={chk['ok']} {chk['line_ending']} sha256 {chk['sha256']}")
    arrays = {f"oof_{n}": oof[n] for n in rows}
    arrays.update({f"test_{n}": test[n] for n in rows})
    arrays.update(question_id=np.asarray(qids), test_question_id=np.asarray(tids))
    digest = save_npz(out / "e5_posteriors.npz", **arrays)

    def t3(v):
        return f"{v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]"

    def tb(v):
        return f"{v['gain']:+.4f} [{v['p2.5']:+.4f}, {v['p97.5']:+.4f}]"
    md = ["| 設定 | 自然 | 平衡 | 均勻加權 | 自然 vs E2_uni | 平衡 vs E2_uni | 均勻加權 vs E2_uni | 判定 |", "|---|---|---|---|---|---|---|---|"]
    for n in rows:
        r, v = reports[n], reports[n]["vs_E2_uni"]
        md.append(f"| {n} | {r['utility']:.4f} | {r['balanced40x200_utility']:.4f} | {r['uniform_weighted_utility']:.4f} | "
                  f"{t3(v['natural'])} | {tb(v['balanced40x200'])} | {t3(v['uniform_weighted'])} | {r.get('verdict', '')} |")
    md += ["", "| 成員 | 自然 vs H3 | 平衡 vs H3 | 均勻加權 vs H3 |", "|---|---|---|---|"]
    for n in rows[:4]:
        v = reports[n]["vs_H3"]
        md.append(f"| {n} | {t3(v['natural'])} | {tb(v['balanced40x200'])} | {t3(v['uniform_weighted'])} |")
    md += ["", "| 列 | 對照 | 分組 | 題數 | 自然差 [CI] | 均勻加權差 [CI] |", "|---|---|---|---|---|---|"]
    for n in rows:
        for lab, s in reports[n]["split"].items():
            if s.get("questions"):
                md.append(f"| {n} | {reports[n]['split_vs']} | {lab} | {s['questions']} | {s['natural'][0]:+.4f} "
                          f"[{s['natural'][1]:+.4f}, {s['natural'][2]:+.4f}] | {s['uniform_weighted'][0]:+.4f} "
                          f"[{s['uniform_weighted'][1]:+.4f}, {s['uniform_weighted'][2]:+.4f}] |")
    for p, w in pools.items():
        md.append(f"\n{p} 權重（全擬合池）：" + ", ".join(f"{n} {v:+.3f}" for n, v in zip(w["members"], w["full"]["w"])))
    (out / "e5_table.md").write_text("\n".join(md) + "\n")
    save_json(out / "e5_report.json", {"registered_pools": registered, "pools": pools, "reports": reports,
                                       "reproduction_of_final_g3": repro, "member_info": infos, "candidates": cands,
                                       "reference_views": {n: {"natural": float(u[n].mean()), "balanced40x200": bal["mean"][n],
                                                               "uniform_weighted": reweighted_utility(u[n], y, prior)}
                                                           for n in ("E2_uni", "H3", "H3_uni")},
                                       "fit_questions_by_share": {lab: int(f(share).sum()) for lab, f in SHARE_BINS},
                                       "fit_questions_by_color": {c: int((color == c).sum()) for c in ("B", "W", "mixed")},
                                       "posteriors_sha256": digest, "source_sha256": source_hashes(),
                                       "seconds": round(time.time() - t0, 1)})
    log("\n".join(md))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
