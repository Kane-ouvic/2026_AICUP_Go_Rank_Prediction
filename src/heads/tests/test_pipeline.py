"""End-to-end synthetic run in the t2-dense layout: adapt → caches → A/B/C → D → E/F → candidates."""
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
    r = subprocess.run([PY, *args], cwd=str(CODE), env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_end_to_end(tmp_path):
    import synth
    rng = np.random.default_rng(7)
    root = tmp_path / "dense"
    labels = np.arange(30) % 10
    _, fit_q, _ = synth.write_dense_group(root, "fit", rng, 30, labels=labels, games_per_player=12,
                                          questions_per_player=3, length_range=(40, 90), fail_one=True)
    synth.write_dense_group(root, "expand", rng, 20, labels=labels[:20], games_per_player=10, length_range=(40, 90))
    synth.write_dense_group(root, "expand2", rng, 10, labels=labels[:10], games_per_player=5, length_range=(40, 90))
    # expand2 reuses player ids of expand (same players, more games) like t2-dense
    p2 = json.loads((root / "expand2" / "index" / "players.json").read_text())
    p2 = {k.replace("expand2", "expand"): v for k, v in p2.items()}
    (root / "expand2" / "index" / "players.json").write_text(json.dumps(p2))
    qid = lambda i: ("pub_" if i % 2 == 0 else "priv_") + f"{i:04d}"  # noqa: E731
    _, test_q, _ = synth.write_dense_group(root, "test", rng, 8, games_per_player=10, length_range=(40, 90),
                                           qid_fmt=qid)
    y = np.asarray([q["label"] for q in fit_q])
    players = np.asarray([q["player_id"] for q in fit_q])
    folds = np.asarray([stable_hash(p, "fold") % 3 for p in players])
    z = rng.normal(size=(len(y), 10))
    z[np.arange(len(y)), y] += 1.5
    post = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    base = tmp_path / "baseline_oof.npz"
    np.savez(base, question_id=np.asarray([q["question_id"] for q in fit_q]), player_id=players,
             num_games=np.asarray([q["num_games"] for q in fit_q]), y=y, posterior=post, refit_posterior=post,
             fold=folds)
    tids = [q["question_id"] for q in test_q]
    sample = tmp_path / "sample.csv"
    with sample.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "pred_rank"])
        for q in tids:
            w.writerow([q, "D"])
    np.savez(tmp_path / "base_test.npz", question_ids=np.asarray(tids),
             probabilities=rng.dirichlet(np.ones(10), size=len(tids)))
    v2x = rng.normal(size=(len(y), 5))
    v2x[:, 0] += y
    np.savez(tmp_path / "v2_fit.npz", question_id=np.asarray([q["question_id"] for q in fit_q]), X=v2x)
    np.savez(tmp_path / "v2_test.npz", question_id=np.asarray(tids), X=rng.normal(size=(len(tids), 5)))

    env = dict(os.environ, T2H_SYNTHETIC="1", T2H_FAST="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    cache = tmp_path / "cache"
    for g in ("fit", "expand", "test"):
        _run(["run_cache.py", "--group", g, "--dense-root", str(root), "--cache-dir", str(cache),
              "--workers", "2"], env)
    info = json.loads((cache / "expand_cache.json").read_text())
    assert info["dense_groups"] == ["expand", "expand2"]
    assert json.loads((cache / "fit_cache.json").read_text())["status_counts"].get("error:synthetic") == 1
    abc = tmp_path / "abc"
    _run(["run_abc.py", "--cache-dir", str(cache), "--out", str(abc), "--expect", str(len(y)),
          "--baseline", str(base)], env)
    rep = json.loads((abc / "abc_report.json").read_text())
    assert set(rep["reports"]) == {"A", "B", "C", "AHD"} and rep["synthetic_questions"] > 0
    prov = tmp_path / "abc_prov"
    _run(["run_abc.py", "--cache-dir", str(cache), "--out", str(prov), "--expect", str(len(y)),
          "--no-expand", "--heads", "A,C", "--baseline", str(base)], env)
    d = tmp_path / "d"
    for fold in ("0", "1", "2", "full"):
        _run(["run_d.py", "--cache-dir", str(cache), "--out", str(d), "--fold", fold, "--seeds", "2",
              "--epochs", "2", "--d-model", "16", "--layers", "1", "--batch", "8", "--expect", str(len(y)),
              "--baseline", str(base)], env)
    fin = tmp_path / "final"
    _run(["run_final.py", "--out", str(fin), "--abc", str(abc), "--abc-provisional", str(prov), "--d", str(d),
          "--v2-fit", str(tmp_path / "v2_fit.npz"), "--v2-test", str(tmp_path / "v2_test.npz"),
          "--baseline", str(base), "--baseline-test", str(tmp_path / "base_test.npz"), "--expect", str(len(y)),
          "--sample", str(sample), "--reference", str(sample), "--candidates"], env)
    fr = json.loads((fin / "final_report.json").read_text())
    assert {"A", "B", "C", "D", "E", "F", "E_uni", "A_uni", "member_v2", "AHD", "AHD_uni"} <= set(fr["reports"])
    assert "A_prov" in fr["reports"] and "C_prov" in fr["reports"]
    assert fr["reports"]["AHD"]["verdict"] == "ablation"
    assert fr["reports"]["F"]["alias_of"] == "E_uni"
    assert "vs_C3" in fr["reports"]["A_uni"]["uniform_weighted"]
    assert {"baseline", "C3"} <= set(fr["views_reference"])
    names = {c["name"] for c in fr["candidates"]}
    assert not any(n.startswith("AHD") or n.startswith("member_") for n in names)
    for n in names:   # both prior versions come together
        root = n[:-4] if n.endswith("_uni") else n
        assert root in names and f"{root}_uni" in names
    for c in fr["candidates"]:
        assert c["ok"]
        chk = json.loads((Path(c["csv"]).parent / "checker.json").read_text())
        assert chk["rows"] == len(tids)

    # PLAN rev7 path: G2 (E2) pooling vs an uploaded reference, restricted candidate roots, CRLF output
    fin2 = tmp_path / "final_e2"
    _run(["run_final.py", "--out", str(fin2), "--abc", str(abc), "--d", str(d),
          "--hslft-fit", str(tmp_path / "v2_fit.npz"), "--hslft-test", str(tmp_path / "v2_test.npz"),
          "--baseline", str(base), "--baseline-test", str(tmp_path / "base_test.npz"), "--expect", str(len(y)),
          "--sample", str(sample), "--reference", str(sample), "--candidates", "--e2", "--no-e",
          "--candidate-roots", "A,B,D,E2", "--label", "rev7-G1",
          "--uploaded", str(fin / "final_posteriors.npz") + ":oof_E_uni:E_uni"], env)
    f2 = json.loads((fin2 / "final_report.json").read_text())
    assert {"E2", "E2_uni", "G2"} <= set(f2["reports"]) and "E" not in f2["reports"]
    assert f2["reports"]["G2"]["alias_of"] == "E2_uni"
    assert f2["reports"]["E2_uni"]["verdict_rule"].startswith("uniform-weighted gain vs E_uni")
    assert f2["status"]["A"] == "rev7-G1"
    for c in f2["candidates"]:
        root = c["name"][:-4] if c["name"].endswith("_uni") else c["name"]
        assert root in {"A", "B", "D", "E2"} and c["line_ending"] == "CRLF" and c["ok"]
