"""Heads A/B/C: 3-fold OOF on the fit pool (+ expansion for training) and full-data test posteriors.

Usage (compute node only)::

    python run_abc.py --cache-dir DIR --out DIR [--no-expand] [--heads A,B,C]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import BASELINE_OOF, NCLS, RESULTS, log, require_slurm, save_json, save_npz, source_hashes
from data import Experiment, class_weights
from evaluate import compare, short_row
from heads import (apply_bucket_temperature, apply_nb_calibration, fit_bucket_temperature, fit_lgb, fit_lr,
                   fit_nb_calibration, nb_scores, predict_lgb, predict_lr, select_l2_and_fit)
from common import player_split
from qfeatures import FEATURE_DIM, features, question_stats

C_L2 = 1e-3


def question_matrix(cache, groups, hd=False):
    return features(question_stats(cache.stats, groups), hd=hd)


class Design:
    """Question-level training design for A/B (fit rows + synthetic expansion rows)."""

    def __init__(self, ex: Experiment, hd=False, hslft=None, only_hslft=False):
        self.ex = ex
        self.X_fit = question_matrix(ex.fit, ex.fit_groups, hd=hd)
        syn, y_syn, p_syn, w_syn = ex.synthetic()
        self.n_syn = len(syn)
        self.g_syn = np.asarray([len(s["rows"]) for s in syn], dtype=np.int64)
        dim = self.X_fit.shape[1]
        self.X_syn = question_matrix(ex.expand, [s["rows"] for s in syn], hd=hd) if syn else np.zeros((0, dim))
        self.y_syn, self.p_syn, self.w_syn = y_syn, p_syn, w_syn
        self.X_test = None if (ex.test is None or hd) else question_matrix(ex.test, ex.test_groups)
        self.pred_fit = None      # list of matrices whose log-posteriors are averaged at prediction time
        self.pred_test = None
        if hslft is not None:   # + 84-d hslft question features (cross-fit per-move log-probs)
            keys = lambda cache, groups: [[cache.keys[r] for r in g] for g in groups]  # noqa: E731
            kf = keys(ex.fit, ex.fit_groups)
            kt = keys(ex.test, ex.test_groups) if self.X_test is not None else None
            # training rows: single-model features everywhere (expand: the other-half model; FIT: M1 or M2 per player)
            hf = hslft.question_features(kf, "single")
            hs = hslft.question_features(keys(ex.expand, [s["rows"] for s in syn]), "single") if syn \
                else np.zeros((0, hf.shape[1]))
            if only_hslft:      # PLAN rev9 G3 member H3: hslft features alone, A's procedure
                self.X_fit, self.X_syn = hf, hs
                # main 19:xx: FIT OOF and test = average of the M1- and M2-feature log-posteriors
                self.pred_fit = [hslft.question_features(kf, "m1"), hslft.question_features(kf, "m2")]
                self.X_test = None
                if kt is not None:
                    self.pred_test = [hslft.question_features(kt, "m1"), hslft.question_features(kt, "m2")]
            else:
                ht = hslft.question_features(kt, "single") if kt is not None else None
                self.X_fit = np.hstack([self.X_fit, hf])
                self.X_syn = np.hstack([self.X_syn, hs])
                self.X_test = None if ht is None else np.hstack([self.X_test, ht])
        log(f"design(hd={hd}, hslft={hslft is not None}): X_fit {self.X_fit.shape}, X_syn {self.X_syn.shape}")

    def predict_inputs(self, held=None):
        """Matrices to predict on (log-posteriors are averaged): held-out FIT rows, or the test set."""
        if held is None:
            return self.pred_test if self.pred_test is not None else ([self.X_test] if self.X_test is not None else None)
        return [m[held] for m in self.pred_fit] if self.pred_fit is not None else [self.X_fit[held]]

    def train(self, fold=None):
        fit_mask = np.ones(len(self.ex.y), bool) if fold is None else self.ex.fold != fold
        X = np.concatenate([self.X_fit[fit_mask], self.X_syn])
        y = np.concatenate([self.ex.y[fit_mask], self.y_syn])
        w = np.concatenate([np.ones(fit_mask.sum()), self.w_syn])
        players = np.concatenate([self.ex.players[fit_mask], self.p_syn]).astype(str)
        is_fit = np.concatenate([np.ones(fit_mask.sum(), bool), np.zeros(self.n_syn, bool)])
        games = np.concatenate([self.ex.num_games[fit_mask], self.g_syn])
        return X, y, w, players, is_fit, games


class GameDesign:
    """Per-game design for C: fit-pool training players' unique games + all expansion games."""

    def __init__(self, ex: Experiment):
        self.ex = ex
        self.Xg_fit = features(ex.fit.stats)
        self.Xg_exp = features(ex.expand.stats) if ex.expand is not None else np.zeros((0, FEATURE_DIM))
        self.Xg_test = features(ex.test.stats) if ex.test is not None else None
        # game row -> player/label for the fit cache (labels come from the binding questions)
        self.fit_game_player = np.full(len(ex.fit.keys), "", dtype=object)
        self.fit_game_label = np.full(len(ex.fit.keys), -1, dtype=np.int64)
        self.fit_game_fold = np.full(len(ex.fit.keys), -1, dtype=np.int64)
        for rows, pid, lab, f in zip(ex.fit_groups, ex.players, ex.y, ex.fold):
            self.fit_game_player[rows] = pid
            self.fit_game_label[rows] = lab
            self.fit_game_fold[rows] = f
        if (self.fit_game_label < 0).any():
            log(f"C: {(self.fit_game_label < 0).sum()} fit-cache games not used by any question (ignored)")
        self.exp_player = ex.expand.player_id if ex.expand is not None else np.zeros(0, str)
        self.exp_label = ex.expand.label if ex.expand is not None else np.zeros(0, np.int64)

    def train(self, fold=None):
        used = self.fit_game_label >= 0
        m = used if fold is None else used & (self.fit_game_fold != fold)
        X = np.concatenate([self.Xg_fit[m], self.Xg_exp])
        y = np.concatenate([self.fit_game_label[m], self.exp_label])
        players = np.concatenate([self.fit_game_player[m].astype(str), self.exp_player.astype(str)])
        cw, _ = class_weights(y, self.ex.prior)
        src_rows = np.concatenate([np.flatnonzero(m), -1 - np.arange(len(self.Xg_exp))])
        return X, y, cw, players, src_rows


def run_c(ex, gd, fold):
    """Head C for one outer fold (``fold=None`` → full data, returns test posterior)."""
    X, y, w, players, src = gd.train(fold)
    half = player_split(players, "C-inner", 0.5)
    oof_logp = np.zeros((len(y), NCLS))
    for h in (False, True):
        trn, val = half != h, half == h
        m = fit_lr(X[trn], y[trn], w[trn], l2=C_L2)
        oof_logp[val] = predict_lr(m, X[val], log=True)
    log_prior = np.log(np.clip(ex.prior, 1e-6, None))
    # calibration questions: training-fold fit questions, games mapped to rows of the design
    row_of = {int(r): i for i, r in enumerate(src) if r >= 0}
    q_mask = np.ones(len(ex.y), bool) if fold is None else ex.fold != fold
    q_idx = np.flatnonzero(q_mask)
    groups = [[row_of[int(r)] for r in ex.fit_groups[i]] for i in q_idx]
    s_cal = nb_scores(oof_logp, groups, log_prior)
    cal = fit_nb_calibration(s_cal, ex.num_games[q_idx], ex.y[q_idx])
    full = fit_lr(X, y, w, l2=C_L2)
    info = {"alpha": cal["alpha"].tolist(), "beta": cal["beta"].tolist(), "games": int(len(y))}
    if fold is not None:
        held = np.flatnonzero(ex.fold == fold)
        lp = predict_lr(full, gd.Xg_fit, log=True)
        s = nb_scores(lp, [ex.fit_groups[i] for i in held], log_prior)
        return held, apply_nb_calibration(cal, s, ex.num_games[held]), info
    lp = predict_lr(full, gd.Xg_test, log=True)
    s = nb_scores(lp, ex.test_groups, log_prior)
    return None, apply_nb_calibration(cal, s, ex.test_num_games), info


def main():
    require_slurm("run_abc")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(RESULTS / "cache"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-expand", action="store_true")
    ap.add_argument("--heads", default="A,B,C,AHD")
    ap.add_argument("--hslft-cache", default=None, help="hslft_cache.npz: append 84-d hslft features to A/B")
    ap.add_argument("--only-hslft", action="store_true", help="use the 84-d hslft features alone (G3 member H3)")
    ap.add_argument("--expect", type=int, default=4567)
    ap.add_argument("--baseline", default=str(BASELINE_OOF))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    t0 = time.time()
    ex = Experiment(args.cache_dir, baseline_path=args.baseline, with_expand=not args.no_expand,
                    expect=args.expect, with_moves=False)
    provisional = not ex.expand_players
    hcache = None
    if args.hslft_cache:
        from hslft_feats import HslftCache
        hcache = HslftCache(args.hslft_cache)
    if args.only_hslft and hcache is None:
        raise SystemExit("--only-hslft needs --hslft-cache")
    design = Design(ex, hslft=hcache, only_hslft=args.only_hslft) if {"A", "B"} & set(heads) else None
    design_hd = Design(ex, hd=True) if "AHD" in heads else None   # ablation: OOF only, never a candidate
    gd = GameDesign(ex) if "C" in heads else None
    oof = {h: np.zeros((len(ex.y), NCLS)) for h in heads}
    test = {}
    info = {h: {} for h in heads}
    for fold in (0, 1, 2, None):
        tag = "full" if fold is None else f"fold{fold}"
        held = None if fold is None else np.flatnonzero(ex.fold == fold)
        if design is not None:
            X, y, w, players, is_fit, ng = design.train(fold)
            Xh = design.X_test if fold is None else design.X_fit[held]
            inputs = design.predict_inputs(None if fold is None else held)
            gh = (ex.test_num_games if ex.test is not None else None) if fold is None else ex.num_games[held]
            if "A" in heads:
                m, inf, inner = select_l2_and_fit(X, y, w, players, is_fit)
                beta = fit_bucket_temperature(inner[is_fit], ng[is_fit], y[is_fit])
                inf["bucket_beta"] = beta.tolist()
                inf["prediction_inputs"] = 0 if inputs is None else len(inputs)
                info["A"][tag] = inf
                p = None
                if inputs is not None:
                    lp = np.mean([predict_lr(m, Xi, log=True) for Xi in inputs], axis=0)
                    p = apply_bucket_temperature(beta, np.exp(lp - lp.max(axis=1, keepdims=True)) /
                                                 np.exp(lp - lp.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True), gh)
                if fold is None:
                    test["A"] = p
                else:
                    oof["A"][held] = p
                log(f"A {tag}: l2={inf['l2']} beta={np.round(beta, 3).tolist()} ({time.time() - t0:.0f}s)")
            if "B" in heads:
                m, inf, vmask, pval = fit_lgb(X, y, w, players, is_fit)
                beta = fit_bucket_temperature(np.log(np.clip(pval, 1e-300, None)), ng[vmask], y[vmask])
                inf["bucket_beta"] = beta.tolist()
                info["B"][tag] = inf
                p = apply_bucket_temperature(beta, predict_lgb(m, Xh), gh) if Xh is not None else None
                if fold is None:
                    test["B"] = p
                else:
                    oof["B"][held] = p
                log(f"B {tag}: best_iter={inf['best_iter']} beta={np.round(beta, 3).tolist()} ({time.time() - t0:.0f}s)")
        if design_hd is not None and fold is not None:
            X, y, w, players, is_fit, ng = design_hd.train(fold)
            m, inf, inner = select_l2_and_fit(X, y, w, players, is_fit)
            beta = fit_bucket_temperature(inner[is_fit], ng[is_fit], y[is_fit])
            inf["bucket_beta"] = beta.tolist()
            info["AHD"][tag] = inf
            oof["AHD"][held] = apply_bucket_temperature(beta, predict_lr(m, design_hd.X_fit[held]), ex.num_games[held])
            log(f"AHD {tag}: l2={inf['l2']} ({time.time() - t0:.0f}s)")
        if gd is not None:
            if fold is None and ex.test is None:
                continue
            idx, p, inf = run_c(ex, gd, fold)
            info["C"][tag] = inf
            if fold is None:
                test["C"] = p
            else:
                oof["C"][idx] = p
            log(f"C {tag}: alpha={np.round(inf['alpha'], 3).tolist()} ({time.time() - t0:.0f}s)")
    base = ex.base["posterior"]
    reports = {}
    for h in heads:
        reports[h] = compare(h, oof[h], base, ex.y, ex.players, ex.num_games, n_boot=args.n_boot)
        log(json.dumps(short_row(reports[h])))
    arrays = {f"oof_{h}": oof[h] for h in heads}
    arrays["question_id"] = ex.base["question_id"]
    for h, p in test.items():
        if p is not None:
            arrays[f"test_{h}"] = p
    if ex.test is not None:
        arrays["test_question_id"] = np.asarray(ex.test_ids)
    digest = save_npz(out / "abc_posteriors.npz", **arrays)
    payload = {"provisional_no_expand": provisional, "heads": heads, "reports": reports, "info": info,
               "ablation_only": ["AHD"], "feature_set": "hslft" if args.only_hslft else
               ("q+hslft" if hcache is not None else "q"), "cache_dir": str(args.cache_dir),
               "expand_players": len(ex.expand_players), "synthetic_questions":
               0 if design is None else design.n_syn, "feature_dim": FEATURE_DIM,
               "posteriors_sha256": digest, "seconds": round(time.time() - t0, 1),
               "source_sha256": source_hashes()}
    save_json(out / "abc_report.json", payload)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
