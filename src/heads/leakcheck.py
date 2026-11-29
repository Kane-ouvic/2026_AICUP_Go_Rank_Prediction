"""Leakage checks for the hslft cross-fit models (compute node; writes aggregates only).

FIT held-out features must not depend on a model that saw that player:
  * t2-hslft players.json fit_players == the 880 baseline FIT players;
  * K1, K2 (training halves) and the 150 val players are disjoint from the FIT players (and K1 ∩ K2 = ∅);
  * allowed_M1 / allowed_M2 (the only rows the cross-fit models trained on) contain role-0 rows only
    (role 2 = FIT, 1 = val) and are disjoint;
  * runs/X1 trains on allowed_M1, runs/X2 on allowed_M2, and feats_xfit's M1/M2 are those runs' checkpoints.

    python leakcheck.py --out leakcheck.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import HSLFT_DIR, log, require_slurm, save_json
from data import load_baseline

ROLE_TRAIN, ROLE_VAL, ROLE_FIT = 0, 1, 2


def check(hslft=HSLFT_DIR, baseline=None):
    hslft = Path(hslft)
    base = load_baseline(baseline) if baseline else load_baseline()
    fit_players = set(base["player_id"].astype(str).tolist())
    P = json.loads((hslft / "data" / "players.json").read_text())
    S = json.loads((hslft / "data" / "xfit_split.json").read_text())
    K1, K2, val, hfit = set(S["K1"]), set(S["K2"]), set(P["val_players"]), set(P["fit_players"])
    G = np.load(hslft / "data" / "games.npz", allow_pickle=False)
    A = np.load(hslft / "data" / "xfit_allowed.npz", allow_pickle=False)
    role = G["role"]
    res = {
        "fit_players_baseline": len(fit_players), "fit_players_hslft": len(hfit),
        "fit_sets_equal": hfit == fit_players,
        "K1": len(K1), "K2": len(K2), "val": len(val),
        "K1_and_K2": len(K1 & K2), "K_and_fit": len((K1 | K2) & fit_players), "val_and_fit": len(val & fit_players),
        "rows": int(len(role)), "rows_role_fit": int((role == ROLE_FIT).sum()), "rows_role_val": int((role == ROLE_VAL).sum()),
    }
    for m in ("allowed_M1", "allowed_M2"):
        a = A[m].astype(bool)
        if len(a) != len(role):
            raise SystemExit(f"{m} length differs from games.npz")
        res[f"{m}_rows"] = int(a.sum())
        res[f"{m}_non_train_rows"] = int((a & (role != ROLE_TRAIN)).sum())
        res[f"{m}_fit_rows"] = int((a & (role == ROLE_FIT)).sum())
    res["allowed_overlap_rows"] = int((A["allowed_M1"].astype(bool) & A["allowed_M2"].astype(bool)).sum())
    cfg = {r: json.loads((hslft / "runs" / r / "config.json").read_text()) for r in ("X1", "X2")}
    res["X1_allowed_key"], res["X2_allowed_key"] = cfg["X1"].get("allowed_key"), cfg["X2"].get("allowed_key")
    man = json.loads((hslft / "feats_xfit" / "fit" / "manifest.json").read_text())
    res["M1_path"], res["M2_path"] = man["models"]["M1"]["path"], man["models"]["M2"]["path"]
    dups = hslft / "data" / "xfit_dups.json"
    if dups.exists():
        c = json.loads(dups.read_text()).get("counts", {})
        res["dropped_dup_fit"] = {m: c.get(m, {}).get("dropped_dup_fit") for m in ("M1", "M2")}
    ok = (res["fit_sets_equal"] and res["K1_and_K2"] == 0 and res["K_and_fit"] == 0 and res["val_and_fit"] == 0
          and res["allowed_M1_non_train_rows"] == 0 and res["allowed_M2_non_train_rows"] == 0
          and res["allowed_overlap_rows"] == 0 and res["X1_allowed_key"] == "allowed_M1"
          and res["X2_allowed_key"] == "allowed_M2" and "/runs/X1/" in res["M1_path"] and "/runs/X2/" in res["M2_path"])
    res["ok"] = bool(ok)
    return res


def main():
    require_slurm("leakcheck")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = check()
    save_json(args.out, res)
    log(f"leakcheck ok={res['ok']}: " + json.dumps({k: v for k, v in res.items() if not isinstance(v, str)}))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
