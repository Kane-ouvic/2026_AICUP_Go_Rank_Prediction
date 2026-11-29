"""PLAN rev9 G3 helpers: merge per-head A/B/C outputs, export a head as a pooling member, member deltas.

    python g3_tools.py merge  --out DIR --src DIR:HEAD [--src DIR:HEAD ...]
    python g3_tools.py member --abc DIR --head A --fit-out F.npz --test-out F.npz
    python g3_tools.py deltas --new NPZ --old NPZ --pairs NEW:OLD,... --out JSON
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import log, save_json, save_npz, source_hashes
from data import fit_prior, load_baseline
from evaluate import per_question_utility, reweighted_gain, reweighted_utility


def merge(out, srcs):
    out = Path(out)
    arrays, heads, reports = {}, [], {}
    for spec in srcs:
        d, head = spec.rsplit(":", 1)
        z = np.load(Path(d) / "abc_posteriors.npz", allow_pickle=False)
        rep = json.loads((Path(d) / "abc_report.json").read_text())
        if rep.get("provisional_no_expand"):
            raise SystemExit(f"{d} is a provisional (no-expansion) run")
        for k in ("question_id", "test_question_id"):
            if k in z.files:
                if k in arrays and arrays[k].tolist() != z[k].tolist():
                    raise SystemExit(f"{k} differs between merged runs")
                arrays[k] = z[k]
        arrays[f"oof_{head}"] = z[f"oof_{head}"]
        if f"test_{head}" in z.files:
            arrays[f"test_{head}"] = z[f"test_{head}"]
        heads.append(head)
        reports[head] = {"from": str(d), "report": rep["reports"].get(head), "info": rep["info"].get(head)}
    digest = save_npz(out / "abc_posteriors.npz", **arrays)
    save_json(out / "abc_report.json", {"provisional_no_expand": False, "heads": heads, "reports":
                                        {h: r["report"] for h, r in reports.items()}, "info":
                                        {h: r["info"] for h, r in reports.items()}, "merged_from": srcs,
                                        "posteriors_sha256": digest, "source_sha256": source_hashes()})
    log(f"merged {heads} into {out}")


def member(abc, head, fit_out, test_out):
    z = np.load(Path(abc) / "abc_posteriors.npz", allow_pickle=False)
    save_npz(fit_out, question_id=z["question_id"], posterior=z[f"oof_{head}"])
    save_npz(test_out, question_id=z["test_question_id"], posterior=z[f"test_{head}"])
    log(f"exported {abc}:{head} as a pooling member")


def deltas(new, old, pairs, out):
    base = load_baseline()
    y, players = base["y"], base["player_id"]
    prior = fit_prior(y)
    zn = np.load(new, allow_pickle=False)
    zo = np.load(old, allow_pickle=False)
    if zn["question_id"].tolist() != zo["question_id"].tolist():
        raise SystemExit("question order differs")
    res = {}
    for pair in pairs.split(","):
        a, b = pair.split(":")
        if f"oof_{a}" not in zn.files or f"oof_{b}" not in zo.files:
            res[pair] = "missing"
            continue
        ua = per_question_utility(zn[f"oof_{a}"], y)
        ub = per_question_utility(zo[f"oof_{b}"], y)
        g = reweighted_gain(players, ua, ub, y, prior)
        res[pair] = {"new_uniform_weighted": reweighted_utility(ua, y, prior),
                     "old_uniform_weighted": reweighted_utility(ub, y, prior),
                     "gain": g["mean"], "ci95": [g["lo"], g["hi"]], "natural_gain": float((ua - ub).mean())}
        log(f"delta {pair}: {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]")
    save_json(out, {"new": str(new), "old": str(old), "view": "class-uniform weighted, player-cluster bootstrap 2000",
                    "deltas": res})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("--src", action="append", required=True)
    e = sub.add_parser("member")
    e.add_argument("--abc", required=True)
    e.add_argument("--head", required=True)
    e.add_argument("--fit-out", required=True)
    e.add_argument("--test-out", required=True)
    d = sub.add_parser("deltas")
    d.add_argument("--new", required=True)
    d.add_argument("--old", required=True)
    d.add_argument("--pairs", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "merge":
        merge(a.out, a.src)
    elif a.cmd == "member":
        member(a.abc, a.head, a.fit_out, a.test_out)
    else:
        deltas(a.new, a.old, a.pairs, a.out)


if __name__ == "__main__":
    main()
