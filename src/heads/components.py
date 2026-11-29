"""External pooling members (v2, hslft): load per-question features and fit A-style LR in the same folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import NCLS, log
from heads import predict_lr, select_l2_and_fit

ID_KEYS = ("question_id", "question_ids", "qid", "ids")
X_KEYS = ("X", "features", "feats", "x")
P_KEYS = ("posterior", "probabilities", "post", "p")


def _pick(z, keys):
    for k in keys:
        if k in z.files:
            return z[k]
    return None


def _v2_selected(path):
    """t2-v2 writes features_schema.json next to the npz; return the selected member name if stated."""
    schema = Path(path).with_name("features_schema.json")
    if not schema.exists():
        return None
    try:
        meta = json.loads(schema.read_text())
    except ValueError:
        return None
    for key in ("selected", "selected_member", "member", "chosen"):
        val = meta.get(key) if isinstance(meta, dict) else None
        if isinstance(val, str):
            return val
        if isinstance(val, dict) and isinstance(val.get("name"), str):
            return val["name"]
    return None


def load_member_npz(path):
    """Returns dict(ids, X or None, posterior or None) from a loosely-specified npz.

    t2-v2 layout: ``X38__<member>`` blocks → the selected member (features_schema.json), else all
    blocks concatenated."""
    with np.load(path, allow_pickle=False) as z:
        ids = _pick(z, ID_KEYS)
        X = _pick(z, X_KEYS)
        P = _pick(z, P_KEYS)
        files = list(z.files)
        blocks = sorted(k for k in files if k.startswith("X38__"))
        chosen = None
        if X is None and blocks:
            sel = _v2_selected(path)
            if sel and f"X38__{sel}" in blocks:
                chosen = [f"X38__{sel}"]
            else:
                chosen = blocks
            X = np.concatenate([np.asarray(z[k], np.float64) for k in chosen], axis=1)
    if ids is None:
        raise ValueError(f"{Path(path).name}: no question id field (have {files})")
    return {"ids": np.asarray(ids).astype(str), "X": None if X is None else np.asarray(X, np.float64),
            "posterior": None if P is None else np.asarray(P, np.float64), "fields": files,
            "x_blocks": chosen}


def align(member, ids):
    pos = {q: i for i, q in enumerate(member["ids"].tolist())}
    if len(pos) != len(member["ids"]):
        raise ValueError("duplicate ids in member")
    missing = [q for q in ids if q not in pos]
    if missing:
        raise ValueError(f"member lacks {len(missing)} of the required question ids")
    order = np.asarray([pos[q] for q in ids], dtype=np.int64)
    out = dict(member)
    out["ids"] = member["ids"][order]
    out["X"] = None if member["X"] is None else member["X"][order]
    out["posterior"] = None if member["posterior"] is None else member["posterior"][order]
    return out


def lr_member(X_fit, y, players, folds, X_test=None, salt="member"):
    """OOF posterior on the fit pool (same 3 folds) + full-fit test posterior, A's l2 rule."""
    X_fit = np.asarray(X_fit, np.float64)
    keep = np.isfinite(X_fit).all(axis=0) & (X_fit.std(axis=0) > 0)
    X_fit = X_fit[:, keep]
    oof = np.zeros((len(y), NCLS))
    info = {}
    for k in (0, 1, 2):
        trn, held = folds != k, folds == k
        w = np.ones(trn.sum())
        m, inf, _ = select_l2_and_fit(X_fit[trn], y[trn], w, players[trn], np.ones(trn.sum(), bool), salt=salt)
        oof[held] = predict_lr(m, X_fit[held])
        info[f"fold{k}"] = inf
    test = None
    if X_test is not None:
        X_test = np.asarray(X_test, np.float64)[:, keep]
        m, inf, _ = select_l2_and_fit(X_fit, y, np.ones(len(y)), players, np.ones(len(y), bool), salt=salt)
        test = predict_lr(m, X_test)
        info["full"] = inf
    log(f"member LR: dims {int(keep.sum())}, l2 {[v['l2'] for v in info.values()]}")
    return oof, test, info
