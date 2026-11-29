"""Synthetic end-to-end for t2-heads2: dense caches → synthetic hslft files → HX/HS cache → HB/HJ/HD → G3-like
reference built by the OLD run_final (--e2) → run_e4 (must reproduce it exactly) → CRLF candidate."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import stable_hash

CODE = Path(__file__).resolve().parents[1]
PY = sys.executable


def _run(args, env):
    r = subprocess.run([PY, *args], cwd=str(CODE), env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


def _packed_records(root, group):
    out = {}
    for p in sorted((root / group / "packed").glob("*.npz")):
        z = np.load(p)
        off = z["offsets"]
        for i, k in enumerate(z["game_key"].tolist()):
            sl = slice(int(off[i]), int(off[i + 1]))
            out[str(k)] = {"logp17": z["logp"][sl], "is_target": z["is_target"][sl], "turn": z["turn"][sl],
                           "gtp": z["gtp"][sl], "player_id": str(z["player_id"][i])}
    return out


def test_heads2_end_to_end(tmp_path):
    import synth
    from candidate import write_candidate
    from hx_feats import build_hx

    rng = np.random.default_rng(11)
    root = tmp_path / "dense"
    labels = np.arange(30) % 10
    _, fit_q, _ = synth.write_dense_group(root, "fit", rng, 30, labels=labels, games_per_player=12,
                                          questions_per_player=3, length_range=(40, 90), fail_one=True)
    synth.write_dense_group(root, "expand", rng, 20, labels=labels[:20], games_per_player=10, length_range=(40, 90))
    qid = lambda i: ("pub_" if i % 2 == 0 else "priv_") + f"q_{i:04d}"  # noqa: E731
    _, test_q, _ = synth.write_dense_group(root, "test", rng, 8, games_per_player=10, length_range=(40, 90),
                                           qid_fmt=qid)
    y = np.asarray([q["label"] for q in fit_q])
    players = np.asarray([q["player_id"] for q in fit_q])
    folds = np.asarray([stable_hash(p, "fold") % 3 for p in players])
    z = rng.normal(size=(len(y), 10))
    z[np.arange(len(y)), y] += 1.5
    post = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    base = tmp_path / "baseline_oof.npz"
    qids = [q["question_id"] for q in fit_q]
    np.savez(base, question_id=np.asarray(qids), player_id=players, num_games=np.asarray([q["num_games"] for q in fit_q]),
             y=y, posterior=post, refit_posterior=post, fold=folds)
    tids = [q["question_id"] for q in test_q]
    sample = tmp_path / "sample.csv"
    with sample.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(["question_id", "pred_rank"])
        for q in tids:
            w.writerow([q, "D"])
    np.savez(tmp_path / "base_test.npz", question_ids=np.asarray(tids),
             probabilities=rng.dirichlet(np.ones(10), size=len(tids)))
    env = dict(os.environ, T2H_SYNTHETIC="1", T2H_FAST="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    cache = tmp_path / "cache"
    for g in ("fit", "expand", "test"):
        _run(["run_cache.py", "--group", g, "--dense-root", str(root), "--cache-dir", str(cache), "--workers", "2",
              "--with-expand2", "no"], env)

    # synthetic hslft per-game files keyed by the dense keys (10 of the 17 profile columns carry the class signal)
    hroot = tmp_path / "feats_xfit"
    k1, k2 = [], []
    for g in ("fit", "expand", "test"):
        (hroot / g).mkdir(parents=True)
        for key, r in _packed_records(root, g).items():
            lp = np.asarray(r["logp17"], np.float32)[:, 4:14]
            rec = {"logp": lp, "is_target": r["is_target"], "turn": r["turn"], "gtp": r["gtp"],
                   "game_key": np.asarray(key), "player_id": np.asarray(r["player_id"])}
            if g == "expand":
                src = "M1" if stable_hash(r["player_id"], "x") % 2 else "M2"
                (k2 if src == "M1" else k1).append(r["player_id"])
                rec["source"] = np.asarray(src)
            else:
                rec.update(source=np.asarray("avg"), logp_m1=lp + np.float32(0.05), logp_m2=lp - np.float32(0.05))
            np.savez(hroot / g / f"{key}.npz", **rec)
        (hroot / g / "manifest.json").write_text("{}")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"K1": sorted(set(k1)), "K2": sorted(set(k2))}))
    order = []
    for g in ("fit", "expand", "test"):
        zc = np.load(cache / f"{g}_cache.npz")
        order.append((g, zc["keys"].astype(str).tolist(), zc["offsets"], zc["is_target"]))
    hx = tmp_path / "hx"
    info = build_hx(hroot, ["fit", "test", "expand"], root, hx, stage_root=tmp_path / "none", workers=2,
                    split_json=split, dense_order=order, key_fn=lambda g, k: k)
    assert info["moves"]["games"] == sum(len(o[1]) for o in order)

    common = ["--expect", str(len(y)), "--baseline", str(base)]
    for h in ("HB", "HJ"):
        _run(["run_hx.py", "--head", h, "--cache-dir", str(cache), "--hx-cache", str(hx / "hx_cache.npz"),
              "--out", str(tmp_path / h.lower()), *common], env)
        rep = json.loads((tmp_path / h.lower() / "hx_report.json").read_text())
        assert rep["feature_dim"] == (208 if h == "HB" else 208 + 467)
    for fold in ("0", "1", "2", "full"):
        _run(["run_hd.py", "--cache-dir", str(cache), "--hs-moves", str(hx / "hs_moves.npz"), "--out",
              str(tmp_path / "hd"), "--fold", fold, "--seeds", "2", "--epochs", "2", "--d-model", "16", "--layers", "1",
              "--batch", "8", *common], env)
        _run(["run_d.py", "--cache-dir", str(cache), "--out", str(tmp_path / "d"), "--fold", fold, "--seeds", "1",
              "--epochs", "1", "--d-model", "16", "--layers", "1", "--batch", "8", *common], env)
    assert json.loads((tmp_path / "hd" / "d_0.json").read_text())["in_dim"] == 98 + 12

    # G3-like reference through the old code path (A, B, D, an H3 posterior member, baseline → E2 / E2_uni)
    _run(["run_abc.py", "--cache-dir", str(cache), "--out", str(tmp_path / "abc"), "--heads", "A,B", *common], env)
    zh = rng.normal(size=(len(y), 10))
    zh[np.arange(len(y)), y] += 1.0
    np.savez(tmp_path / "h3_fit.npz", question_id=np.asarray(qids), posterior=np.exp(zh) / np.exp(zh).sum(1, keepdims=True))
    np.savez(tmp_path / "h3_test.npz", question_id=np.asarray(tids), posterior=rng.dirichlet(np.ones(10), size=len(tids)))
    g3 = tmp_path / "g3"
    _run(["run_final.py", "--out", str(g3), "--abc", str(tmp_path / "abc"), "--d", str(tmp_path / "d"),
          "--hslft-fit", str(tmp_path / "h3_fit.npz"), "--hslft-test", str(tmp_path / "h3_test.npz"),
          "--baseline-test", str(tmp_path / "base_test.npz"), "--sample", str(sample), "--reference", str(sample),
          "--e2", "--no-e", "--label", "g3-like", *common], env)
    ref_csv = tmp_path / "E2_uni.csv"
    zg = np.load(g3 / "final_posteriors.npz")
    from eval_lib import bayes_decision
    write_candidate(ref_csv, zg["test_question_id"].astype(str).tolist(), bayes_decision(zg["test_E2_uni"]), sample=sample)
    out = tmp_path / "e4"
    _run(["run_e4.py", "--out", str(out), "--hx", f"HB:{tmp_path / 'hb'}", "--hx", f"HJ:{tmp_path / 'hj'}",
          "--hd", str(tmp_path / "hd"), "--g3", str(g3 / "final_posteriors.npz"), "--h3-fit", str(tmp_path / "h3_fit.npz"),
          "--h3-test", str(tmp_path / "h3_test.npz"), "--ref", str(g3 / "final_posteriors.npz") + ":oof_E2_uni",
          "--ref-csv", str(ref_csv), "--sample", str(sample), "--baseline-test", str(tmp_path / "base_test.npz"),
          "--candidates", "--test-force-candidates", *common], env)
    rep = json.loads((out / "e4_report.json").read_text())
    assert max(rep["reproduction_of_final_g3"].values()) < 1e-6
    assert set(rep["registered_pools"]) == {"E4a", "E4b"} and rep["hd_status"] == "complete"
    assert rep["registered_pools"]["E4b"][-1] == "HD_uni" and len(rep["registered_pools"]["E4a"]) == 7
    names = {r["name"] for r in rep["table"]}
    assert {"HB", "HB_uni", "HJ_uni", "HD_uni", "E4a_uni", "E4b_uni"} <= names
    assert all("uw_vs_H3" in r for r in rep["table"] if r["name"].startswith("H"))
    zf = np.load(out / "final_posteriors.npz")
    for n in ("HB_uni", "HJ_uni", "HD_uni", "E4a_uni", "E4b_uni"):
        assert zf[f"oof_{n}"].shape == (len(y), 10) and zf[f"test_{n}"].shape == (len(tids), 10)
        assert np.allclose(zf[f"oof_{n}"].sum(1), 1)
    assert len(rep["candidates"]) == 2
    for c in rep["candidates"]:
        chk = json.loads((Path(c["csv"]).parent / "checker.json").read_text())
        assert chk["ok"] and chk["line_ending"] == "CRLF" and chk["order_matches_reference_csv"]
        assert chk["changes_vs_reference"]["all"]["questions"] == len(tids)
        assert set(chk["changes_vs_reference"]) == {"pub", "priv", "all"}
