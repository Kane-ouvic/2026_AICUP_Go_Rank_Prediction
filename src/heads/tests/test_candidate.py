import csv

import numpy as np
import pytest

from candidate import check_candidate, write_candidate, write_receipt


def _sample(tmp_path, n=20):
    ids = [f"pub_{i:03d}" for i in range(n // 2)] + [f"priv_{i:03d}" for i in range(n // 2)]
    p = tmp_path / "sample.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)          # csv default lineterminator is CRLF, like the official sample
        w.writerow(["question_id", "pred_rank"])
        for q in ids:
            w.writerow([q, "D"])
    return p, ids


def test_write_and_check_roundtrip(tmp_path):
    sample, ids = _sample(tmp_path)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(ids))
    pred = rng.integers(0, 10, len(ids))
    out = tmp_path / "cand.csv"
    write_candidate(out, [ids[i] for i in order], pred[order], sample=sample)
    res = check_candidate(out, sample=sample, reference=sample)
    assert res["ok"], res["problems"]
    assert res["line_ending"] == "CRLF" and out.read_bytes().count(b"\r\n") == len(ids) + 1
    assert res["rows"] == len(ids)
    assert sum(res["label_counts"].values()) == len(ids)
    rec = write_receipt(tmp_path / "r.json", out, {"name": "x"}, {"gain": 0.01}, res)
    assert len(rec) == 64


def test_checker_flags_bad_files(tmp_path):
    sample, ids = _sample(tmp_path)
    bad = tmp_path / "bad.csv"
    with bad.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "pred_rank"])
        for q in reversed(ids):
            w.writerow([q, "7D"])
    res = check_candidate(bad, sample=sample, reference=None)
    assert not res["ok"]
    assert any("order" in p for p in res["problems"])
    assert any("labels outside" in p for p in res["problems"])


def test_write_rejects_id_mismatch(tmp_path):
    sample, ids = _sample(tmp_path)
    with pytest.raises(ValueError):
        write_candidate(tmp_path / "x.csv", ids[:-1] + ["pub_999"], np.zeros(len(ids), int), sample=sample)


def test_checker_flags_lf_when_sample_is_crlf(tmp_path):
    sample, ids = _sample(tmp_path)
    lf = tmp_path / "lf.csv"
    lf.write_text("question_id,pred_rank\n" + "".join(f"{q},D\n" for q in ids))
    res = check_candidate(lf, sample=sample, reference=None)
    assert not res["ok"] and any("line ending" in p for p in res["problems"])
