"""H3o / H3s (PLAN revision 1): H3's A procedure with HD-aware opponent aggregation.

Same calls as run_abc.py head A with --only-hslft (select_l2_and_fit on single-model training rows → per-bucket
temperature from the inner OOF → M1/M2-averaged log-posteriors on FIT held-out / test → temperature).
H3s: both δ ∈ {0.5, 1.0} are fitted per outer fold; the δ with the lower best inner NLL is used.

    python run_h3hd.py --variant o|s --hx-cache DIR/hx_cache.npz --out DIR [--check-old OLD/cache_g3/hslft_cache.npz]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import BASELINE_OOF, DENSE_DIR, NCLS, OLD_RESULTS, log, require_slurm, save_json, save_npz, softmax, source_hashes
from data import Experiment
from evaluate import compare, short_row
from h3hd import DELTAS, GameMeta, VariantCache
from heads import apply_bucket_temperature, fit_bucket_temperature, predict_lr, select_l2_and_fit

MANIFEST_HD = {"fit": {0: 19074, 1: 3761}, "test": {0: 7720, 1: 2280}}
GROUPS = ("fit", "test", "expand", "expand2", "expand3", "expand4")


def check_counts(meta, ex, dense_root):
    """HD0/HD1 counts on the caches must equal the dense manifests."""
    out = {}
    for g in GROUPS:
        man = json.loads((Path(dense_root) / g / "manifest.json").read_text())["hd_counts"]
        out[g] = {"index": meta.counts[g], "manifest": {int(k): v for k, v in man.items()}}
        if out[g]["index"] != out[g]["manifest"]:
            raise SystemExit(f"HD counts differ from the manifest for {g}: {out[g]}")
    for g, cache in (("fit", ex.fit), ("test", ex.test)):
        c = {}
        for k in cache.keys.tolist():
            c[meta.hd[k]] = c.get(meta.hd[k], 0) + 1
        out[g]["cache"] = c
        if c != MANIFEST_HD[g]:
            raise SystemExit(f"{g} cache HD counts {c} != {MANIFEST_HD[g]}")
    exp = {}
    for k in ex.expand.keys.tolist():
        exp[meta.hd[k]] = exp.get(meta.hd[k], 0) + 1
    want = {h: sum(out[g]["manifest"].get(h, 0) for g in GROUPS[2:]) for h in (0, 1)}
    out["expand_cache"] = {"cache": exp, "manifest_sum": want}
    if exp != want:
        raise SystemExit(f"expand cache HD counts {exp} != manifests {want}")
    return out


def main():
    require_slurm("run_h3hd")
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("o", "s"))
    ap.add_argument("--cache-dir", default=str(OLD_RESULTS / "cache_g3"))
    ap.add_argument("--hx-cache", required=True)
    ap.add_argument("--dense-root", default=str(DENSE_DIR))
    ap.add_argument("--check-old", default=None, help="old hslft_cache.npz: H3-mode features must match it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline", default=str(BASELINE_OOF))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    name = f"H3{args.variant}"
    ex = Experiment(args.cache_dir, baseline_path=args.baseline, expect=args.expect, with_moves=False)
    meta = GameMeta(args.dense_root, GROUPS)
    counts = check_counts(meta, ex, args.dense_root)
    log(f"HD counts ok: { {g: v.get('cache', v.get('index')) for g, v in counts.items()} }")
    vc = VariantCache(args.hx_cache, meta)
    syn, y_syn, p_syn, w_syn = ex.synthetic()
    keys = lambda cache, groups: [[cache.keys[r] for r in g] for g in groups]  # noqa: E731
    kf, ks, kt = keys(ex.fit, ex.fit_groups), keys(ex.expand, [s["rows"] for s in syn]), keys(ex.test, ex.test_groups)
    g_syn = np.asarray([len(s["rows"]) for s in syn], dtype=np.int64)
    check = {}
    if args.check_old:                      # H3 mode must be the old H3 feature definition exactly
        from hslft_feats import HslftCache
        old = HslftCache(args.check_old)
        for v, kk, tag in (("single", kf, "fit"), ("m1", kf, "fit"), ("m2", kf, "fit"), ("m1", kt, "test"),
                           ("m2", kt, "test"), ("single", ks[:5000], "syn")):
            d = float(np.abs(vc.question_features(kk, v, "h3") - old.question_features(kk, v)).max())
            check[f"{tag}_{v}"] = d
        log(f"H3-mode vs old hslft cache: {check}")
        if max(check.values()) > 1e-9:
            raise SystemExit(f"H3-mode features differ from the old H3 features: {check}")
        del old
    deltas = DELTAS if args.variant == "s" else (0.0,)
    mats = {}
    for d in deltas:
        mats[d] = {"fit": vc.question_features(kf, "single", args.variant, d),
                   "syn": vc.question_features(ks, "single", args.variant, d),
                   "pred_fit": [vc.question_features(kf, v, args.variant, d) for v in ("m1", "m2")],
                   "pred_test": [vc.question_features(kt, v, args.variant, d) for v in ("m1", "m2")]}
    log(f"{name}: designs built for deltas {deltas} ({time.time() - t0:.0f}s)")
    oof, test, info = np.zeros((len(ex.y), NCLS)), None, {}
    for fold in (0, 1, 2, None):
        tag = "full" if fold is None else f"fold{fold}"
        fit_mask = np.ones(len(ex.y), bool) if fold is None else ex.fold != fold
        y = np.concatenate([ex.y[fit_mask], y_syn])
        w = np.concatenate([np.ones(fit_mask.sum()), w_syn])
        players = np.concatenate([ex.players[fit_mask], p_syn]).astype(str)
        is_fit = np.concatenate([np.ones(fit_mask.sum(), bool), np.zeros(len(syn), bool)])
        ng = np.concatenate([ex.num_games[fit_mask], g_syn])
        fits = {}
        for d in deltas:
            X = np.concatenate([mats[d]["fit"][fit_mask], mats[d]["syn"]])
            m, inf, inner = select_l2_and_fit(X, y, w, players, is_fit)
            fits[d] = (m, inf, inner, min(inf["inner_nll"].values()))
        best = min(deltas, key=lambda d: fits[d][3])
        m, inf, inner, _ = fits[best]
        beta = fit_bucket_temperature(inner[is_fit], ng[is_fit], y[is_fit])
        info[tag] = {"delta": best, "inner_nll_by_delta": {str(d): fits[d][3] for d in deltas}, "l2": inf["l2"],
                     "inner_nll": inf["inner_nll"], "bucket_beta": beta.tolist()}
        inputs = mats[best]["pred_test"] if fold is None else [M[ex.fold == fold] for M in mats[best]["pred_fit"]]
        lp = np.mean([predict_lr(m, Xi, log=True) for Xi in inputs], axis=0)
        gh = ex.test_num_games if fold is None else ex.num_games[ex.fold == fold]
        p = apply_bucket_temperature(beta, softmax(lp, axis=1), gh)
        if fold is None:
            test = p
        else:
            oof[ex.fold == fold] = p
        log(f"{name} {tag}: delta={best} l2={inf['l2']} beta={np.round(beta, 3).tolist()} ({time.time() - t0:.0f}s)")
    rep = compare(name, oof, ex.base["posterior"], ex.y, ex.players, ex.num_games)
    log(json.dumps(short_row(rep)))
    share, color = vc.question_hd_share_and_color(kf)
    digest = save_npz(out / "h3hd_posteriors.npz", **{f"oof_{name}": oof, f"test_{name}": test},
                      question_id=ex.base["question_id"], test_question_id=np.asarray(ex.test_ids),
                      fit_hd1_share=share, fit_color=color)
    save_json(out / "h3hd_report.json", {"variant": name, "report": rep, "info": info, "hd_counts": counts,
                                         "h3_mode_check": check, "posteriors_sha256": digest,
                                         "seconds": round(time.time() - t0, 1), "source_sha256": source_hashes()})
    log(f"{name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
