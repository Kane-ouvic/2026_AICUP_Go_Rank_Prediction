"""t2-dense FORMAT v1 → internal catalog (see dense_io docstring).

Group layout: ``plan.json``, ``index/games.json``, ``index/questions.json`` (fit/test),
``index/players.json`` (fit/expand/expand2), ``packed/<shard>.npz``, ``done/<shard>.done``.
Only shards with a done marker are used; a group is complete when ``manifest.json`` exists.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import DENSE_DIR, log


def group_complete(group, root=DENSE_DIR) -> bool:
    return (Path(root) / group / "manifest.json").exists()


def done_shards(group, root=DENSE_DIR):
    g = Path(root) / group
    plan = json.loads((g / "plan.json").read_text())
    return [s["name"] for s in plan["shards"] if (g / "done" / f"{s['name']}.done").exists()], len(plan["shards"])


def adapt_t2dense(group, root=DENSE_DIR, require_complete=True):
    g = Path(root) / group
    if require_complete and not group_complete(group, root):
        raise SystemExit(f"t2-dense group {group} has no manifest.json yet")
    done, total = done_shards(group, root)
    done_set = set(done)
    games = json.loads((g / "index" / "games.json").read_text())
    keep = [e for e in games if e["shard"] in done_set]
    log(f"adapt {group}: {len(keep)}/{len(games)} games in {len(done)}/{total} done shards")
    catalog = {"root": str(g), "group": group, "games": [], "questions": [], "players": []}
    for e in keep:
        catalog["games"].append({
            "key": e["game_key"], "shard": e["shard"], "path": str(g / e["path"]),
            "player_id": str(e["player_id"]), "label": int(e["label"]), "hd": int(e["hd"]),
            "komi": float(e["komi"]), "target_color": e["target_color"],
            "overlaps_fit": bool(e.get("overlaps_fit", False)),
        })
    have = {e["key"] for e in catalog["games"]}
    qpath = g / "index" / "questions.json"
    if qpath.exists():
        for q in json.loads(qpath.read_text()):
            catalog["questions"].append({
                "question_id": str(q["question_id"]), "index": int(q["index"]), "player_id": str(q["player_id"]),
                "label": int(q["label"]), "num_games": int(q["num_games"]), "fold": int(q.get("fold", -1)),
                "keys": [k for k in q["game_keys"] if k in have], "all_keys": len(q["game_keys"]),
            })
    ppath = g / "index" / "players.json"
    if ppath.exists():
        for pid, p in json.loads(ppath.read_text()).items():
            keys = [k for k in p["game_keys"] if k in have]
            if keys:
                catalog["players"].append({"player_id": str(pid), "label": int(p["label"]), "keys": keys})
    return catalog
