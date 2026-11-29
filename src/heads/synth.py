"""Synthetic dense groups in the t2-dense FORMAT v1 layout (unit tests only).

Skill s = class + player noise; profile p sits at z_p on the class scale and the played-move
log-prob peaks at the profile nearest to the mover's skill. HD1 games pair players one class
apart (weaker side takes black). Files: plan.json, index/{games,questions,players}.json,
packed/<shard>.npz, done/<shard>.done, manifest.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import BUCKETS, BUCKET_MIX, NCLS, NPROF, PROFILES

Z = np.linspace(-2.0, 11.0, NPROF)
SHARD = 64


def make_game(rng, skill, opp_skill, hd, target_black, length=None):
    n = int(length or rng.integers(120, 320))
    mover = np.where(np.arange(n) % 2 == 0, "B", "W")
    tcol = "B" if target_black else "W"
    is_t = mover == tcol
    sk = np.where(is_t, skill, opp_skill)
    base = -rng.uniform(0.3, 4.0, size=n)
    logp = base[:, None] - 0.03 * (Z[None, :] - sk[:, None]) ** 2 + rng.normal(0, 0.08, size=(n, NPROF))
    logp = np.minimum(logp, -1e-4)
    top1 = np.maximum(np.exp(logp), rng.uniform(0.05, 0.6, size=(n, NPROF)))
    hit = rng.random(n) < 0.25
    top1[hit] = np.exp(logp[hit])
    played_rank = np.where(hit[:, None], 0, rng.integers(1, 30, size=(n, NPROF))).astype(np.int16)
    entropy = rng.uniform(0.5, 4.0, size=(n, NPROF))
    gtp = np.asarray(["D4"] * n, dtype=object)
    gtp[-2:] = "pass"
    lose = rng.exponential(scale=np.maximum(0.3, 3.5 - 0.3 * sk))
    black_lead = np.zeros(n)
    acc = -float(7.5 if hd == 0 else 0.5)
    for t in range(n):
        black_lead[t] = acc
        acc = acc - lose[t] if mover[t] == "B" else acc + lose[t]
    lead = np.where(mover == "B", black_lead, -black_lead) + rng.normal(0, 0.5, n)
    winrate = 1 / (1 + np.exp(-lead / 8.0))
    return {
        "turn": np.arange(n, dtype=np.int16), "mover": mover.astype("<U1"), "gtp": gtp.astype("<U4"),
        "is_target": is_t, "logp": logp.astype(np.float32), "entropy": entropy.astype(np.float16),
        "top1": top1.astype(np.float16), "played_rank": played_rank,
        "wr": np.repeat(winrate[:, None], NPROF, 1).astype(np.float16),
        "lead": np.repeat(lead[:, None], NPROF, 1).astype(np.float16),
        "winrate": winrate.astype(np.float32), "score_lead": lead.astype(np.float32),
        "root9d": np.zeros((n, 4), np.float32),
        "hd": np.int8(hd), "komi": np.float32(0.5 if hd else 6.5), "target_color": np.asarray(tcol),
    }


SCALARS = ("game_key", "player_id", "label", "hd", "komi", "target_color", "status", "bad_entries")
ROWS = ("turn", "mover", "gtp", "is_target", "logp", "entropy", "top1", "played_rank", "wr", "lead",
        "winrate", "score_lead", "root9d")


def _pack(recs):
    out = {k: np.asarray([np.asarray(r[k]).item() for r in recs]) for k in SCALARS}
    out["offsets"] = np.concatenate([[0], np.cumsum([len(r["turn"]) for r in recs])]).astype(np.int64)
    for k in ROWS:
        out[k] = np.concatenate([np.asarray(r[k]) for r in recs], axis=0)
    out["profiles"] = np.asarray(PROFILES)
    return out


def write_dense_group(root, group, rng, n_players, labels=None, games_per_player=20, questions_per_player=0,
                      length_range=(120, 320), hd1_rate=0.25, fail_one=False, qid_fmt=None):
    """Write one group; returns (games index, questions, players)."""
    g_root = Path(root) / group
    for sub in ("index", "packed", "done"):
        (g_root / sub).mkdir(parents=True, exist_ok=True)
    recs, index, questions, players = [], [], [], {}
    test = group == "test"
    for i in range(n_players):
        label = int(labels[i] if labels is not None else rng.integers(0, NCLS))
        pid = f"{group}-p{i:04d}"
        skill = label + rng.normal(0, 0.35)
        keys = []
        for j in range(games_per_player):
            hd = int(rng.random() < hd1_rate)
            tb = bool(rng.random() < 0.5)
            opp = skill + ((1.0 if tb else -1.0) + rng.normal(0, 0.3) if hd else rng.normal(0, 0.5))
            rec = make_game(rng, skill, opp, hd, tb, length=int(rng.integers(*length_range)))
            key = f"te-{pid}-{j + 1:02d}" if test else f"tr-{group}-{i}-{j}"
            rec.update(game_key=np.asarray(key), player_id=np.asarray(pid if not test else ""),
                       label=np.int8(-1 if test else label), status=np.asarray("ok"), bad_entries=np.int32(0))
            if fail_one and i == 0 and j == 0:
                rec["status"] = np.asarray("error:synthetic")
                for k in ("logp", "winrate", "score_lead"):
                    rec[k] = np.full_like(rec[k], np.nan)
            recs.append(rec)
            keys.append(key)
            index.append({"game_key": key, "path": "", "player_id": str(rec["player_id"]),
                          "label": int(rec["label"]), "hd": hd, "komi": float(rec["komi"]),
                          "target_color": str(rec["target_color"]), "n_moves": len(rec["turn"])})
        if test:
            qid = qid_fmt(i) if qid_fmt else f"q{i:04d}"
            for r, e in zip(recs[-len(keys):], index[-len(keys):]):
                e["player_id"] = qid
                e["question_id"] = qid
                r["player_id"] = np.asarray(qid)
            questions.append({"question_id": qid, "index": len(questions), "player_id": qid, "label": -1,
                              "num_games": len(keys), "color": "B", "fold": -1, "game_keys": keys})
        else:
            players[pid] = {"label": label, "labels": {str(label): len(keys)}, "game_keys": keys}
            for _ in range(questions_per_player):
                size = int(rng.choice(BUCKETS, p=BUCKET_MIX))
                size = max([b for b in BUCKETS if b <= len(keys)] or [len(keys)]) if size > len(keys) else size
                pick = sorted(rng.choice(len(keys), size=size, replace=False).tolist())
                questions.append({"question_id": f"{group}-q{len(questions):05d}", "index": len(questions),
                                  "player_id": pid, "label": label, "num_games": size, "color": "B",
                                  "fold": -1, "game_keys": [keys[k] for k in pick]})
    shards = []
    for s in range(0, len(recs), SHARD):
        name = f"s{s // SHARD:04d}"
        part = recs[s:s + SHARD]
        for e in index[s:s + SHARD]:
            e["shard"] = name
            e["path"] = f"games/{name}/{e['game_key']}.npz"
        with (g_root / "packed" / f"{name}.npz").open("wb") as handle:
            np.savez(handle, **_pack(part))
        (g_root / "done" / f"{name}.done").write_text(json.dumps({"shard": name, "games": len(part)}))
        shards.append({"name": name, "games": len(part)})
    (g_root / "plan.json").write_text(json.dumps({"group": group, "shards": shards, "games": len(recs)}))
    (g_root / "index" / "games.json").write_text(json.dumps(index))
    if questions:
        (g_root / "index" / "questions.json").write_text(json.dumps(questions))
    if players:
        (g_root / "index" / "players.json").write_text(json.dumps(players))
    (g_root / "manifest.json").write_text(json.dumps({"games": len(recs)}))
    return index, questions, players
