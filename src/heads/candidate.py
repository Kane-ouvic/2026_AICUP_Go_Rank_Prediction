"""Candidate CSV writer, independent checker and receipt. Never uploads anything.

CLI (aggregates only, no per-question rows are printed)::

    python candidate.py check <candidate.csv> [--sample S] [--reference R]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from common import BEST_CANDIDATE, RANKS, SAMPLE_SUBMISSION, save_json, sha256, source_hashes

HEADER = ["question_id", "pred_rank"]


def read_ids(sample=SAMPLE_SUBMISSION):
    with Path(sample).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise ValueError("sample header")
        return [row["question_id"] for row in reader]


def sample_line_ending(sample=SAMPLE_SUBMISSION):
    raw = Path(sample).read_bytes()
    return "\r\n" if b"\r\n" in raw[:4096] else "\n"


def write_candidate(path, question_ids, pred_idx, sample=SAMPLE_SUBMISSION):
    """Write rows in the sample's ID order with the sample's line ending (CRLF for the official file)."""
    ids = read_ids(sample)
    pred_idx = np.asarray(pred_idx, dtype=np.int64)
    if len(question_ids) != len(pred_idx) or len(set(question_ids)) != len(question_ids):
        raise ValueError("ids/predictions misaligned or duplicated")
    lookup = {str(q): int(k) for q, k in zip(question_ids, pred_idx)}
    if set(lookup) != set(ids):
        raise ValueError("candidate IDs differ from the sample submission")
    if any(not 0 <= lookup[q] < len(RANKS) for q in ids):
        raise ValueError("class index out of range")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator=sample_line_ending(sample))
        w.writerow(HEADER)
        for q in ids:
            w.writerow([q, RANKS[lookup[q]]])
    tmp.replace(path)
    return sha256(path)


def _read_candidate(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)
    return rows


def check_candidate(path, sample=SAMPLE_SUBMISSION, reference=BEST_CANDIDATE):
    """Structural checks + aggregate comparison to the reference candidate."""
    problems = []
    rows = _read_candidate(path)
    if not rows or rows[0] != HEADER:
        problems.append("header must be exactly question_id,pred_rank")
    body = rows[1:]
    ids = read_ids(sample)
    if len(body) != len(ids):
        problems.append(f"row count {len(body)} != {len(ids)}")
    if any(len(r) != 2 for r in body):
        problems.append("every row must have exactly 2 fields")
    got_ids = [r[0] for r in body if len(r) == 2]
    labels = [r[1] for r in body if len(r) == 2]
    if got_ids != ids:
        problems.append("question_id order/set differs from sample submission")
    if len(set(got_ids)) != len(got_ids):
        problems.append("duplicate question_id")
    bad = sum(1 for x in labels if x not in RANKS)
    if bad:
        problems.append(f"{bad} labels outside the 10 classes")
    if any(q != q.strip() for q in got_ids):
        problems.append("whitespace in question_id")
    raw = Path(path).read_bytes()
    ending = "\r\n" if b"\r\n" in raw else "\n"
    want = sample_line_ending(sample)
    if ending != want or (want == "\r\n" and raw.count(b"\n") != raw.count(b"\r\n")):
        problems.append(f"line ending {ending!r} differs from the sample's {want!r}")
    if raw.startswith(b"\xef\xbb\xbf") != Path(sample).read_bytes().startswith(b"\xef\xbb\xbf"):
        problems.append("BOM presence differs from the sample")
    prefixes = Counter(q.split("_")[0] for q in got_ids)
    sample_prefixes = Counter(q.split("_")[0] for q in ids)
    if prefixes != sample_prefixes:
        problems.append("pub_/priv_ prefix counts differ from sample")
    out = {
        "path": str(path), "sha256": sha256(path), "rows": len(body), "ok": not problems,
        "problems": problems, "label_counts": {k: labels.count(k) for k in RANKS},
        "prefix_counts": dict(prefixes), "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "line_ending": "CRLF" if ending == "\r\n" else "LF", "trailing_newline": raw.endswith(b"\n"),
        "sample_sha256": sha256(sample),
    }
    if reference and Path(reference).exists():
        ref = _read_candidate(reference)[1:]
        ref_map = {r[0]: r[1] for r in ref if len(r) == 2}
        agree = [ref_map.get(q) == lab for q, lab in zip(got_ids, labels)]
        dist = [abs(RANKS.index(lab) - RANKS.index(ref_map[q])) for q, lab in zip(got_ids, labels)
                if q in ref_map and lab in RANKS and ref_map[q] in RANKS]
        out["reference"] = {
            "path": str(reference), "sha256": sha256(reference),
            "agreement": float(np.mean(agree)) if agree else None,
            "changed_by_1": int(sum(d == 1 for d in dist)), "changed_by_2plus": int(sum(d >= 2 for d in dist)),
            "reference_label_counts": {k: list(ref_map.values()).count(k) for k in RANKS},
        }
    return out


def write_receipt(path, candidate_path, config, oof, checker, extra=None):
    payload = {
        "candidate": str(candidate_path),
        "candidate_sha256": sha256(candidate_path),
        "config": config,
        "oof": oof,
        "checker": checker,
        "source_sha256": source_hashes(),
        "upload": "NOT UPLOADED - manual upload by the owner only",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    payload.update(extra or {})
    return save_json(path, payload)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("candidate")
    c.add_argument("--sample", default=str(SAMPLE_SUBMISSION))
    c.add_argument("--reference", default=str(BEST_CANDIDATE))
    args = ap.parse_args()
    res = check_candidate(args.candidate, args.sample, args.reference)
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
