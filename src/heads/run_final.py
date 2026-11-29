"""Collect A–D OOF/test posteriors, build E (pooling), the uniform-prior versions (F ≡ E_uni), report, candidates.

PLAN revision 5: every config X has two versions — X (fit-pool prior) and X_uni (posterior divided by the
training class frequency, renormalised). X is judged on the natural fit distribution against the baseline;
X_uni is judged in the class-uniform view against C3 (baseline + uniform prior). Both views are reported for
both versions. Candidates: a config that passes either gate gets both CSVs. AHD is an OOF-only ablation.

    python run_final.py --out DIR [--abc DIR] [--abc-provisional DIR] [--d DIR]
                        [--v2-fit F --v2-test F] [--hslft-fit F --hslft-test F] [--candidates]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import BEST_TEST_POSTERIOR, NCLS, log, normalize_rows, require_slurm, save_json, save_npz
from candidate import check_candidate, write_candidate, write_receipt
from components import align, load_member_npz, lr_member
from data import fit_prior, load_baseline
from eval_lib import bayes_decision, paired_bootstrap
from evaluate import (balanced_subsample, compare, per_question_utility, reweighted_gain, reweighted_utility,
                      short_row, subsample_gain, uniform_prior, uniform_prior_oof)
from heads import apply_pool, fit_pool, log_post

SINGLES = ("A", "B", "C", "D")
ABLATIONS = ("AHD",)


def load_abc(directory):
    p = Path(directory) / "abc_posteriors.npz"
    if not p.exists():
        return {}, {}, None
    z = np.load(p, allow_pickle=False)
    rep = json.loads((Path(directory) / "abc_report.json").read_text())
    oof = {k[4:]: z[k] for k in z.files if k.startswith("oof_")}
    test = {k[5:]: z[k] for k in z.files if k.startswith("test_") and k != "test_question_id"}
    tids = z["test_question_id"].astype(str) if "test_question_id" in z.files else None
    return oof, {"test": test, "provisional": rep.get("provisional_no_expand")}, tids


def load_d(directory, n):
    directory = Path(directory)
    oof = np.zeros((n, NCLS))
    seen = np.zeros(n, bool)
    for k in (0, 1, 2):
        p = directory / f"d_{k}.npz"
        if not p.exists():
            return None, None, None
        z = np.load(p, allow_pickle=False)
        oof[z["index"]] = z["posterior"]
        seen[z["index"]] = True
    if not seen.all():
        return None, None, None
    full = directory / "d_full.npz"
    test, tids = None, None
    if full.exists():
        z = np.load(full, allow_pickle=False)
        test, tids = z["posterior"], z["test_question_id"].astype(str)
    return oof, test, tids


def reorder(p, ids_from, ids_to):
    pos = {q: i for i, q in enumerate(list(ids_from))}
    return p[[pos[q] for q in ids_to]]


def base_name(name):
    return name[:-4] if name.endswith("_uni") else name


def main():
    require_slurm("run_final")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--abc")
    ap.add_argument("--abc-provisional")
    ap.add_argument("--d")
    ap.add_argument("--v2-fit")
    ap.add_argument("--v2-test")
    ap.add_argument("--hslft-fit")
    ap.add_argument("--hslft-test")
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline")
    ap.add_argument("--baseline-test", default=str(BEST_TEST_POSTERIOR))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--uploaded", default=None,
                    help="NPZ:KEY[:NAME] — OOF posterior of the uploaded candidate; becomes the decision reference")
    ap.add_argument("--no-e", action="store_true", help="skip E/F (best single + members)")
    ap.add_argument("--e2", action="store_true",
                    help="PLAN rev7 G2: pool A_uni, B_uni, D_uni, hslft, baseline; then uniform prior")
    ap.add_argument("--candidate-roots", default=None, help="comma list of roots allowed to produce CSVs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_baseline(args.baseline, expect=args.expect) if args.baseline else load_baseline(expect=args.expect)
    y, players, games, folds = base["y"], base["player_id"], base["num_games"], base["fold"]
    qids = base["question_id"].tolist()
    prior = fit_prior(y)
    oof, test, status = {}, {}, {}
    test_ids = None
    for label, directory in (("official", args.abc), ("provisional", args.abc_provisional)):
        if not directory:
            continue
        o, meta, tids = load_abc(directory)
        if not o:
            continue
        if label == "official" and meta["provisional"]:
            log("warning: --abc run has no expansion data; treating as provisional")
            label = "provisional"
        for h, p in o.items():
            name = h if label == "official" else f"{h}_prov"
            oof[name] = p
            status[name] = label + (" ablation" if h in ABLATIONS else "")
            if h in meta["test"] and h not in ABLATIONS:
                test[name] = meta["test"][h]
        test_ids = tids if tids is not None else test_ids
    if args.d:
        o, t, tids = load_d(args.d, len(y))
        if o is not None:
            oof["D"], status["D"] = o, "official"
            if t is not None:
                if test_ids is not None and list(tids) != list(test_ids):
                    t = reorder(t, tids, test_ids)
                test_ids = tids if test_ids is None else test_ids
                test["D"] = t
    if args.label:
        for name in list(status):
            if status[name] == "official":
                status[name] = args.label
    singles = [n for n in SINGLES if n in oof] or [f"{n}_prov" for n in SINGLES if f"{n}_prov" in oof]
    nat = {name: compare(name, p, base["posterior"], y, players, games, n_boot=args.n_boot)
           for name, p in oof.items()}
    best = max(singles, key=lambda n: (nat[n]["utility"], -nat[n]["nll"])) if singles else None
    if args.label and best is not None and status.get(best) == args.label:
        status[best] = args.label
    log(f"best single: {best}")

    # ---------------------------------------------------------------- pooling members + E
    base_test = None
    if test_ids is not None and Path(args.baseline_test).exists():
        zb = np.load(args.baseline_test, allow_pickle=False)
        base_test = reorder(zb["probabilities"], zb["question_ids"].astype(str), test_ids)
    members = {"baseline": (base["posterior"], base_test)}
    member_info = {}
    for name, fit_path, test_path in (("v2", args.v2_fit, args.v2_test), ("hslft", args.hslft_fit, args.hslft_test)):
        if not fit_path or not Path(fit_path).exists():
            continue
        mf = align(load_member_npz(fit_path), qids)
        mt = align(load_member_npz(test_path), list(test_ids)) if (test_path and test_ids is not None
                                                                     and Path(test_path).exists()) else None
        if mf["X"] is not None:
            o, t, inf = lr_member(mf["X"], y, players, folds, None if mt is None else mt["X"], salt=f"{name}-lr")
            member_info[name] = {"source": "lr_on_features", "dims": int(mf["X"].shape[1]),
                                 "x_blocks": mf.get("x_blocks"), **inf}
        elif mf["posterior"] is not None:
            o, t = mf["posterior"], None if mt is None else mt["posterior"]
            member_info[name] = {"source": "provided_posterior"}
        else:
            continue
        members[name] = (normalize_rows(o), None if t is None else normalize_rows(t))
        oof[f"member_{name}"] = members[name][0]
        status[f"member_{name}"] = "member"
        nat[f"member_{name}"] = compare(f"member_{name}", members[name][0], base["posterior"], y, players, games,
                                        n_boot=args.n_boot)
    pools = {}
    if best is not None and not args.no_e:
        names = [best] + list(members)
        L = np.stack([log_post(oof[best])] + [log_post(members[m][0]) for m in members], axis=1)
        pe = np.zeros((len(y), NCLS))
        for k in (0, 1, 2):
            trn, held = folds != k, folds == k
            pool = fit_pool(L[trn], y[trn])
            pe[held] = apply_pool(pool, L[held])
            pools[f"fold{k}"] = {"w": pool["w"].tolist(), "b": pool["b"].tolist()}
        full_pool = fit_pool(L, y)
        pools["full"] = {"w": full_pool["w"].tolist(), "b": full_pool["b"].tolist(), "members": names}
        tag = "E" if status.get(best) in ("official", args.label) else "E_prov"
        oof[tag], status[tag] = pe, status.get(best, "derived")
        nat[tag] = compare(tag, pe, base["posterior"], y, players, games, n_boot=args.n_boot)
        nat[tag]["pool"] = pools
        if best in test and all(members[m][1] is not None for m in members):
            Lt = np.stack([log_post(test[best])] + [log_post(members[m][1]) for m in members], axis=1)
            test[tag] = apply_pool(full_pool, Lt)

    # ---------------------------------------------------------------- uniform-prior versions + C3
    c3 = uniform_prior_oof(base["posterior"], y, folds)
    c3_test = None if base_test is None else uniform_prior(base_test, prior)
    for name in list(oof):
        oof[f"{name}_uni"] = uniform_prior_oof(oof[name], y, folds)
        status[f"{name}_uni"] = status.get(name, "derived")
        if name in test:
            test[f"{name}_uni"] = uniform_prior(test[name], prior)
    for name in [n for n in oof if n.endswith("_uni")]:
        nat[name] = compare(name, oof[name], base["posterior"], y, players, games, n_boot=args.n_boot)
    if args.e2:
        e2_names = [n for n in ("A_uni", "B_uni", "D_uni") if n in oof]
        e2_src = [oof[n] for n in e2_names]
        e2_test = [test.get(n) for n in e2_names]
        for m in ("hslft", "baseline"):
            if m in members:
                e2_names.append(m)
                e2_src.append(members[m][0])
                e2_test.append(members[m][1])
        if len(e2_names) < 5:
            log(f"warning: E2 members incomplete: {e2_names}")
        L2 = np.stack([log_post(p) for p in e2_src], axis=1)
        p2 = np.zeros((len(y), NCLS))
        pools2 = {}
        for k in (0, 1, 2):
            trn, held = folds != k, folds == k
            pool = fit_pool(L2[trn], y[trn])
            p2[held] = apply_pool(pool, L2[held])
            pools2[f"fold{k}"] = {"w": pool["w"].tolist(), "b": pool["b"].tolist()}
        full2 = fit_pool(L2, y)
        pools2["full"] = {"w": full2["w"].tolist(), "b": full2["b"].tolist(), "members": e2_names}
        oof["E2"], oof["E2_uni"] = p2, uniform_prior_oof(p2, y, folds)
        status["E2"] = status["E2_uni"] = "rev7 G2"
        for name in ("E2", "E2_uni"):
            nat[name] = compare(name, oof[name], base["posterior"], y, players, games, n_boot=args.n_boot)
            nat[name]["pool"] = pools2
        if all(t is not None for t in e2_test):
            test["E2"] = apply_pool(full2, np.stack([log_post(t) for t in e2_test], axis=1))
            test["E2_uni"] = uniform_prior(test["E2"], prior)
    u = {name: per_question_utility(p, y) for name, p in oof.items()}
    u["baseline"] = per_question_utility(base["posterior"], y)
    u["C3"] = per_question_utility(c3, y)
    up_name, up_src = None, None
    if args.uploaded:
        parts = args.uploaded.split(":")
        up_path, up_key = parts[0], parts[1]
        up_name = parts[2] if len(parts) > 2 else "uploaded"
        with np.load(up_path, allow_pickle=False) as zu:
            if zu["question_id"].astype(str).tolist() != qids:
                raise SystemExit("uploaded OOF posterior is not aligned to the baseline rows")
            up = normalize_rows(zu[up_key])
        up_src = {"npz": up_path, "key": up_key, "name": up_name}
        u["UP"] = per_question_utility(up, y)
    bal = balanced_subsample(u, y)
    views = {"baseline": {"balanced40x200": bal["mean"]["baseline"], "uniform_weighted": reweighted_utility(
                 u["baseline"], y, prior), "natural": float(u["baseline"].mean())},
             "C3": {"balanced40x200": bal["mean"]["C3"], "uniform_weighted": reweighted_utility(u["C3"], y, prior),
                    "natural": float(u["C3"].mean())}}
    if up_name:
        views[up_name] = {"balanced40x200": bal["mean"]["UP"], "uniform_weighted": reweighted_utility(u["UP"], y, prior),
                          "natural": float(u["UP"].mean()), "source": up_src}
    reports = {}
    for name in oof:
        ref = "C3" if name.endswith("_uni") else "baseline"
        r = dict(nat[name])
        r["balanced40x200"] = {"utility": bal["mean"][name],
                               "vs_baseline": subsample_gain(bal, name, "baseline"),
                               "vs_C3": subsample_gain(bal, name, "C3")}
        r["uniform_weighted"] = {"utility": reweighted_utility(u[name], y, prior),
                                 "vs_baseline": reweighted_gain(players, u[name], u["baseline"], y, prior),
                                 "vs_C3": reweighted_gain(players, u[name], u["C3"], y, prior)}
        if up_name:
            r["vs_uploaded"] = {
                "name": up_name,
                "natural": paired_bootstrap(players, u[name], u["UP"], n_boot=args.n_boot),
                "balanced40x200": subsample_gain(bal, name, "UP"),
                "uniform_weighted": reweighted_gain(players, u[name], u["UP"], y, prior)}
            g = r["vs_uploaded"]["uniform_weighted"]
            r["verdict"] = "strong" if g["lo"] > 0 else ("weak" if g["mean"] > 0 else "reject")
            r["verdict_rule"] = f"uniform-weighted gain vs {up_name} (main 17:03)"
        elif ref == "C3":
            g = r["uniform_weighted"]["vs_C3"]
            r["verdict"] = "strong" if g["lo"] > 0 else ("weak" if g["mean"] > 0 else "reject")
            r["verdict_rule"] = "uniform-weighted gain vs C3"
        else:
            r["verdict_rule"] = "natural gain vs baseline"
        if base_name(name) in ABLATIONS or status.get(base_name(name), "").endswith("ablation"):
            r["verdict"] = "ablation"
        reports[name] = r
    for e_name, f_name in (("E_uni", "F"), ("E_prov_uni", "F_prov"), ("E2_uni", "G2")):   # aliases
        if e_name in reports:
            reports[f_name] = dict(reports[e_name], name=f_name, alias_of=e_name)
            status[f_name] = status.get(e_name, "derived")

    rows = []
    for name, r in reports.items():
        row = short_row(r)
        uw = r["uniform_weighted"]
        row.update(status=status.get(base_name(name), "derived"), verdict=r["verdict"],
                   bal_util=round(r["balanced40x200"]["utility"], 4), uw_util=round(uw["utility"], 4),
                   uw_vs_C3=round(uw["vs_C3"]["mean"], 4), uw_vs_C3_ci=[round(uw["vs_C3"]["lo"], 4),
                                                                    round(uw["vs_C3"]["hi"], 4)],
                   bal_vs_C3=round(r["balanced40x200"]["vs_C3"]["gain"], 4))
        if "vs_uploaded" in r:
            vu = r["vs_uploaded"]
            row.update(uw_vs_up=round(vu["uniform_weighted"]["mean"], 4),
                       uw_vs_up_ci=[round(vu["uniform_weighted"]["lo"], 4), round(vu["uniform_weighted"]["hi"], 4)],
                       nat_vs_up=round(vu["natural"]["mean"], 4),
                       nat_vs_up_ci=[round(vu["natural"]["lo"], 4), round(vu["natural"]["hi"], 4)],
                       bal_vs_up=round(vu["balanced40x200"]["gain"], 4))
        rows.append(row)
    arrays = {f"oof_{k}": v for k, v in oof.items()}
    arrays.update({f"test_{k}": v for k, v in test.items()})
    arrays["oof_C3"] = c3
    if c3_test is not None:
        arrays["test_C3"] = c3_test
    arrays["question_id"] = np.asarray(qids)
    if test_ids is not None:
        arrays["test_question_id"] = np.asarray(test_ids)
    digest = save_npz(out / "final_posteriors.npz", **arrays)
    payload = {"label": args.label, "uploaded_reference": up_src, "reports": reports, "table": rows,
               "status": status, "best_single": best,
               "members": member_info, "views_reference": views, "posteriors_sha256": digest,
               "fit_prior": prior.tolist(), "note": "F is E_uni (E with the uniform prior); AHD is OOF-only"}

    # ---------------------------------------------------------------- candidates (both prior versions)
    cands = []
    if args.candidates and test_ids is not None:
        roots = [n for n in reports if not n.endswith("_uni") and n not in ("F", "F_prov", "G2")
                 and not n.startswith("member_") and not n.startswith("AHD")]
        if args.candidate_roots:
            allowed = {r.strip() for r in args.candidate_roots.split(",") if r.strip()}
            roots = [n for n in roots if n in allowed]
        for root in roots:
            pair = [root, f"{root}_uni"]
            if not any(reports.get(n, {}).get("verdict") in ("strong", "weak") for n in pair):
                continue
            for name in pair:
                if name not in test:
                    continue
                rep = reports[name]
                d = out / "candidates" / name
                csv_path = d / "candidate_rank.csv"
                kw = {"sample": args.sample} if args.sample else {}
                write_candidate(csv_path, list(test_ids), bayes_decision(normalize_rows(test[name])), **kw)
                chk = check_candidate(csv_path, **kw, **({"reference": args.reference} if args.reference else {}))
                save_json(d / "checker.json", chk)
                g = rep["gain"]
                uw = rep["uniform_weighted"]
                oof_summary = {
                    "prior": "uniform (divide by training class frequency)" if name.endswith("_uni") else "fit pool",
                    "natural": {"utility": rep["utility"], "baseline_utility": rep["baseline_utility"],
                                "gain_vs_baseline": g["mean"], "ci95": [g["lo"], g["hi"]],
                                "by_num_games": rep["by_num_games"]},
                    "uniform_weighted": uw, "balanced40x200": rep["balanced40x200"],
                    "verdict": rep["verdict"], "verdict_rule": rep["verdict_rule"],
                    "status": status.get(base_name(name), "derived")}
                if "vs_uploaded" in rep:
                    oof_summary["vs_uploaded"] = rep["vs_uploaded"]
                write_receipt(d / "submission-receipt.json", csv_path, {"name": name, "plan": "PLAN.md rev5"},
                              oof_summary, chk, extra={"pool": nat.get(base_name(name), {}).get("pool"),
                                                       "uploaded_reference": up_src})
                entry = {"name": name, "csv": str(csv_path), "sha256": chk["sha256"], "ok": chk["ok"],
                         "verdict": rep["verdict"], "natural_gain": g["mean"], "natural_ci": [g["lo"], g["hi"]],
                         "uw_vs_C3": uw["vs_C3"]["mean"], "uw_vs_C3_ci": [uw["vs_C3"]["lo"], uw["vs_C3"]["hi"]],
                         "agreement_with_best": chk.get("reference", {}).get("agreement"),
                         "line_ending": chk.get("line_ending"), "label_counts": chk["label_counts"]}
                if "vs_uploaded" in rep:
                    vu = rep["vs_uploaded"]["uniform_weighted"]
                    entry.update(uw_vs_up=vu["mean"], uw_vs_up_ci=[vu["lo"], vu["hi"]])
                cands.append(entry)
        cands.sort(key=lambda c: -(c.get("uw_vs_up", c["uw_vs_C3"])))
    payload["candidates"] = cands
    payload["seconds"] = round(time.time() - t0, 1)
    save_json(out / "final_report.json", payload)
    md = ["| 設定 | 狀態 | 判定 | 自然 utility | 自然增益 vs 基準 | 95% CI | 5盤 | 10盤 | 15盤 | 20盤 | 1D | 2D | 3D | "
          "平衡40×200 | 均勻加權 utility | 均勻加權 vs C3 | 95% CI |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['name']} | {r['status']} | {r['verdict']} | {r['utility']:.4f} | {r['gain']:+.4f} | "
                  f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {r['b5']:+.4f} | {r['b10']:+.4f} | {r['b15']:+.4f} | "
                  f"{r['b20']:+.4f} | {r['1D']:.3f} | {r['2D']:.3f} | {r['3D']:.3f} | {r['bal_util']:.4f} | "
                  f"{r['uw_util']:.4f} | {r['uw_vs_C3']:+.4f} | [{r['uw_vs_C3_ci'][0]:+.4f}, {r['uw_vs_C3_ci'][1]:+.4f}] |")
    if up_name:
        md += ["", f"| 設定 | 判定 | 均勻加權 vs {up_name} | 95% CI | 自然 vs {up_name} | 95% CI | 平衡40×200 vs {up_name} |",
               "|---|---|---|---|---|---|---|"]
        for r in rows:
            if "uw_vs_up" in r:
                md.append(f"| {r['name']} | {r['verdict']} | {r['uw_vs_up']:+.4f} | [{r['uw_vs_up_ci'][0]:+.4f}, "
                          f"{r['uw_vs_up_ci'][1]:+.4f}] | {r['nat_vs_up']:+.4f} | [{r['nat_vs_up_ci'][0]:+.4f}, "
                          f"{r['nat_vs_up_ci'][1]:+.4f}] | {r['bal_vs_up']:+.4f} |")
    md.append(f"\n參考：基準 自然 {views['baseline']['natural']:.4f} / 平衡 {views['baseline']['balanced40x200']:.4f} / "
              f"均勻加權 {views['baseline']['uniform_weighted']:.4f}；C3 自然 {views['C3']['natural']:.4f} / "
              f"平衡 {views['C3']['balanced40x200']:.4f} / 均勻加權 {views['C3']['uniform_weighted']:.4f}" +
              (f"；{up_name} 自然 {views[up_name]['natural']:.4f} / 平衡 {views[up_name]['balanced40x200']:.4f} / "
               f"均勻加權 {views[up_name]['uniform_weighted']:.4f}" if up_name else ""))
    (out / "oof_table.md").write_text("\n".join(md) + "\n")
    log("\n".join(md))
    for c in cands:
        log(f"candidate {c['name']}: {c['verdict']} uw_vs_C3 {c['uw_vs_C3']:+.4f} "
            f"uw_vs_up {c.get('uw_vs_up', float('nan')):+.4f} ok={c['ok']} {c['line_ending']} sha256 {c['sha256']}")
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
