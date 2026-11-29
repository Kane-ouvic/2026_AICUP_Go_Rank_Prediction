"""Helpers of the first-week pipeline that the dense extraction still uses.

read_inputs: the two test CSVs in sample-submission order (plan.py). frozen_blend / decode / align_baseline: the
two-head blend of the first-week system, used only for the optional consistency record of post.py.
This module starts no engine and fits nothing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from frozen_functions import human_features, parse_game
from humansl_core import build_request, played_move_logprob

PROFILES = ("rank_15k", "rank_10k", "rank_5k", "rank_1k", "rank_3d", "rank_6d")
LABELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
MAX_POSITIONS = 32
MAX_SHARD_GAMES = 128
MAX_BATCH_GAMES = 16


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def game_key(input_sha, split, question_id, slot, color, sgf_text):
    if not re.fullmatch(r"[0-9a-f]{64}", input_sha):
        raise ValueError("input hash")
    if split not in ("public", "private") or color not in ("B", "W"):
        raise ValueError("split/color")
    # Test identity never reuses training file_idx/row_idx cache keys.
    parts = ["official-test-A32-v1", input_sha, split, question_id, slot, color,
             hashlib.sha256(sgf_text.encode()).hexdigest()]
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def adapt_rows(rows, split, input_sha):
    """CSV structural validation only; does not evaluate a neural/head model."""
    questions = []
    seen = set()
    for row in rows:
        qid = row.get("question_id", "")
        if not qid or qid != qid.strip() or qid in seen:
            raise ValueError("empty/duplicate/noncanonical question_id")
        seen.add(qid)
        try:
            n = int(row["num_games"])
        except (KeyError, ValueError, TypeError):
            raise ValueError("num_games") from None
        if str(n) != row["num_games"] or not 5 <= n <= 20:
            raise ValueError("num_games range/format")
        items = []
        for slot in range(1, 21):
            text = row.get(f"sgf_{slot}", "")
            color = row.get(f"color_{slot}", "")
            if slot > n:
                if text or color:
                    raise ValueError("nonempty inactive slot")
                continue
            if not text or color not in ("B", "W"):
                raise ValueError("empty SGF/invalid color")
            items.append({"key": game_key(input_sha, split, qid, slot, color, text),
                          "question_id": qid, "split": split, "slot": slot,
                          "color": color, "sgf_text": text})
        if len({x["color"] for x in items}) != 1:
            raise ValueError("target color changes within a question")
        questions.append({"question_id": qid, "games": items})
    return questions


def align_questions(questions, sample_ids):
    index = {q["question_id"]: q for q in questions}
    if len(index) != len(questions) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("duplicate question/sample id")
    if set(index) != set(sample_ids):
        raise ValueError("sample question set mismatch")
    return [index[qid] for qid in sample_ids]


def read_inputs(public, private, sample):
    csv.field_size_limit(1 << 24)
    questions = []
    inputs = []
    expected = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)]
    for split, path in (("public", public), ("private", private)):
        digest = sha256(path)
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != expected:
                raise ValueError("test CSV header")
            batch = adapt_rows(reader, split, digest)
        questions.extend(batch)
        inputs.append({"name": Path(path).name, "sha256": digest,
                       "bytes": Path(path).stat().st_size, "questions": len(batch)})
    with Path(sample).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["question_id", "pred_rank"]:
            raise ValueError("sample CSV header")
        ids = [row["question_id"] for row in reader]
    inputs.append({"name": Path(sample).name, "sha256": sha256(sample),
                   "bytes": Path(sample).stat().st_size, "questions": len(ids)})
    return align_questions(questions, ids), inputs


def prepare_item(item):
    # Exact extracted parse_game; ignores identities/ranks/date in SGF metadata.
    g = parse_game(item["sgf_text"], item["color"])
    if not g["turns"]:
        raise ValueError("no target nonpass in frozen interval")
    return {**g, "key": item["key"]}


def requests_for(g):
    requests = []
    for profile in PROFILES:
        req = build_request(g["key"], g["moves"], g["turns"], profile,
                            komi=g["komi"], initial_stones=g["initial_stones"])
        # These equal 714049's explicit config; no recipe change.
        req["overrideSettings"].update(ignoreAllHistory=False, nnPolicyTemperature=1.0)
        requests.append(req)
    return requests


def evaluate_shard(games, client_factory, commit):
    """Injected synthetic backend; commit ONLY after verified clean close.

    Actual JSONL client must perform its own duplicate/trailing-response checks.
    No cache reuse, retry, skipping or fallback on failure is permitted.
    """
    if not 1 <= len(games) <= MAX_SHARD_GAMES:
        raise ValueError("shard size")
    if len({g["key"] for g in games}) != len(games):
        raise ValueError("duplicate game key")
    evidence = np.full((len(games), MAX_POSITIONS, 6), np.nan, dtype=np.float64)
    turns = np.full((len(games), MAX_POSITIONS), -1, dtype=np.int16)
    with client_factory() as client:
        for first in range(0, len(games), MAX_BATCH_GAMES):
            requests, lookup, expected = [], {}, set()
            for idx in range(first, min(first + MAX_BATCH_GAMES, len(games))):
                g = games[idx]
                for pi, req in enumerate(requests_for(g)):
                    requests.append(req)
                    lookup[req["id"]] = (idx, pi, g)
                    expected.update((req["id"], t) for t in g["turns"])
            rows = client.analyse_batch(requests, expected, timeout_seconds=180)
            if set(rows) != expected:
                raise ValueError("missing or unexpected response")
            for (rid, t), row in rows.items():
                idx, pi, g = lookup[rid]
                ti = g["turns"].index(t)
                evidence[idx, ti, pi] = played_move_logprob(row, rid, t, g["moves"])
                turns[idx, ti] = t
    # Leaving context successfully is required before persistence.
    human_features(evidence, turns)  # validates finite values and NaN padding
    commit(evidence, turns)
    return evidence, turns


def align_baseline(sample_ids, cached_ids, X):
    cached_ids = list(map(str, cached_ids))
    X = np.asarray(X, dtype=np.float64)
    if X.shape != (len(cached_ids), 38) or not np.isfinite(X).all():
        raise ValueError("baseline feature shape/values")
    if len(set(cached_ids)) != len(cached_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("duplicate baseline/sample id")
    index = {qid: i for i, qid in enumerate(cached_ids)}
    if set(index) != set(sample_ids):
        raise ValueError("baseline ids mismatch")
    return X[[index[qid] for qid in sample_ids]]


def frozen_head(params, X, beta):
    X = np.asarray(X, dtype=np.float64)
    d = len(params["mean"])
    if X.ndim != 2 or X.shape[1] != d or not np.isfinite(X).all():
        raise ValueError("head inputs")
    for name, shape in (("mean", (d,)), ("std", (d,)), ("W", (d, 10)), ("b", (10,))):
        if np.asarray(params[name]).shape != shape or not np.isfinite(params[name]).all():
            raise ValueError("head parameter shape/values")
    if np.any(params["std"] <= 0):
        raise ValueError("invalid head scale")
    logits = ((X - params["mean"]) / params["std"]) @ params["W"] + params["b"]
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    # Match frozen gate: floor posterior, multiply log by inverse temperature.
    logits = np.log(np.maximum(p, 1e-300)) * beta
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def frozen_blend(base_params, human_params, base_X, human_X):
    if len(base_X) != len(human_X):
        raise ValueError("different question counts")
    if base_X.shape[1:] != (38,) or human_X.shape[1:] != (33,):
        raise ValueError("frozen feature dimensions")
    return 0.5 * frozen_head(base_params, base_X, 1.0) + 0.5 * frozen_head(human_params, human_X, 0.75)


def decode(probs):
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 10 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("posterior")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("posterior normalization")
    scores = p.copy()
    scores[:, :-1] += math.exp(-1.0) * p[:, 1:]
    scores[:, 1:] += math.exp(-1.0) * p[:, :-1]
    return np.argmax(scores, axis=1)


