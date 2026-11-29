"""HB / HJ (t2-heads2 PLAN): B's LightGBM procedure on HX (208-d) or on Q (467-d) ‖ HX.

H3 protocol: training rows (FIT training folds + synthetic expansion questions) use single-model HX features;
FIT held-out rows and test rows are predicted with M1 and with M2 features, the two log-posteriors are averaged,
renormalised, then the per-bucket temperature (fitted on the early-stopped model's inner-validation rows) is applied.

    python run_hx.py --head HB|HJ --cache-dir OLD/cache_g3 --hx-cache DIR/hx_cache.npz --out DIR
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import BASELINE_OOF, NCLS, OLD_RESULTS, log, require_slurm, save_json, save_npz, softmax, source_hashes
from data import Experiment
from evaluate import compare, short_row
from heads import apply_bucket_temperature, fit_bucket_temperature, fit_lgb, predict_lgb
from hx_feats import XFEATURE_DIM, HXCache
from qfeatures import features, question_stats


class DesignX:
    def __init__(self, ex: Experiment, hx: HXCache, joint: bool):
        self.ex = ex
        syn, self.y_syn, self.p_syn, self.w_syn = ex.synthetic()
        self.n_syn = len(syn)
        self.g_syn = np.asarray([len(s["rows"]) for s in syn], dtype=np.int64)
        keys = lambda cache, groups: [[cache.keys[r] for r in g] for g in groups]  # noqa: E731
        kf, ks = keys(ex.fit, ex.fit_groups), keys(ex.expand, [s["rows"] for s in syn])
        kt = keys(ex.test, ex.test_groups) if ex.test is not None else None
        self.X_fit = hx.question_features(kf, "single")
        self.X_syn = hx.question_features(ks, "single") if syn else np.zeros((0, XFEATURE_DIM))
        self.pred_fit = [hx.question_features(kf, v) for v in ("m1", "m2")]
        self.pred_test = None if kt is None else [hx.question_features(kt, v) for v in ("m1", "m2")]
        if joint:
            qf = features(question_stats(ex.fit.stats, ex.fit_groups))
            qs = features(question_stats(ex.expand.stats, [s["rows"] for s in syn]))
            self.X_fit, self.X_syn = np.hstack([qf, self.X_fit]), np.hstack([qs, self.X_syn])
            self.pred_fit = [np.hstack([qf, m]) for m in self.pred_fit]
            if kt is not None:
                qt = features(question_stats(ex.test.stats, ex.test_groups))
                self.pred_test = [np.hstack([qt, m]) for m in self.pred_test]
        for name, M in [("X_fit", self.X_fit), ("X_syn", self.X_syn)] + \
                [(f"pred_fit{i}", m) for i, m in enumerate(self.pred_fit)] + \
                [(f"pred_test{i}", m) for i, m in enumerate(self.pred_test or [])]:
            if not np.isfinite(M).all():
                raise ValueError(f"non-finite design matrix {name}")
        log(f"designX(joint={joint}): X_fit {self.X_fit.shape}, X_syn {self.X_syn.shape}, "
            f"test {None if self.pred_test is None else self.pred_test[0].shape}")

    def train(self, fold=None):
        ex = self.ex
        fit_mask = np.ones(len(ex.y), bool) if fold is None else ex.fold != fold
        X = np.concatenate([self.X_fit[fit_mask], self.X_syn])
        y = np.concatenate([ex.y[fit_mask], self.y_syn])
        w = np.concatenate([np.ones(fit_mask.sum()), self.w_syn])
        players = np.concatenate([ex.players[fit_mask], self.p_syn]).astype(str)
        is_fit = np.concatenate([np.ones(fit_mask.sum(), bool), np.zeros(self.n_syn, bool)])
        games = np.concatenate([ex.num_games[fit_mask], self.g_syn])
        return X, y, w, players, is_fit, games

    def predict_inputs(self, held=None):
        if held is None:
            return self.pred_test
        return [m[held] for m in self.pred_fit]


def averaged_posterior(model, inputs):
    """Mean of the log-posteriors over the M1/M2 inputs, renormalised."""
    lp = np.mean([np.log(np.clip(predict_lgb(model, X), 1e-300, None)) for X in inputs], axis=0)
    return softmax(lp, axis=1)


def main():
    require_slurm("run_hx")
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, choices=("HB", "HJ"))
    ap.add_argument("--cache-dir", default=str(OLD_RESULTS / "cache_g3"))
    ap.add_argument("--hx-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline", default=str(BASELINE_OOF))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ex = Experiment(args.cache_dir, baseline_path=args.baseline, expect=args.expect, with_moves=False)
    if not ex.expand_players:
        raise SystemExit("HB/HJ need the expansion players")
    design = DesignX(ex, HXCache(args.hx_cache), joint=args.head == "HJ")
    h = args.head
    oof = np.zeros((len(ex.y), NCLS))
    test, info = None, {}
    for fold in (0, 1, 2, None):
        tag = "full" if fold is None else f"fold{fold}"
        X, y, w, players, is_fit, ng = design.train(fold)
        m, inf, vmask, pval = fit_lgb(X, y, w, players, is_fit)
        beta = fit_bucket_temperature(np.log(np.clip(pval, 1e-300, None)), ng[vmask], y[vmask])
        inf["bucket_beta"] = beta.tolist()
        inf["train_rows"] = int(len(y))
        info[tag] = inf
        if fold is None:
            if design.pred_test is not None:
                test = apply_bucket_temperature(beta, averaged_posterior(m, design.predict_inputs(None)),
                                                ex.test_num_games)
        else:
            held = np.flatnonzero(ex.fold == fold)
            oof[held] = apply_bucket_temperature(beta, averaged_posterior(m, design.predict_inputs(held)),
                                                 ex.num_games[held])
        log(f"{h} {tag}: best_iter={inf['best_iter']} beta={np.round(beta, 3).tolist()} ({time.time() - t0:.0f}s)")
    rep = compare(h, oof, ex.base["posterior"], ex.y, ex.players, ex.num_games, n_boot=args.n_boot)
    log(json.dumps(short_row(rep)))
    arrays = {f"oof_{h}": oof, "question_id": ex.base["question_id"]}
    if test is not None:
        arrays[f"test_{h}"] = test
        arrays["test_question_id"] = np.asarray(ex.test_ids)
    digest = save_npz(out / "hx_posteriors.npz", **arrays)
    save_json(out / "hx_report.json", {"head": h, "report": rep, "info": info, "feature_dim": int(design.X_fit.shape[1]),
                                       "synthetic_questions": design.n_syn, "expand_players": len(ex.expand_players),
                                       "cache_dir": args.cache_dir, "hx_cache": args.hx_cache,
                                       "posteriors_sha256": digest, "seconds": round(time.time() - t0, 1),
                                       "source_sha256": source_hashes()})
    log(f"{h} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
