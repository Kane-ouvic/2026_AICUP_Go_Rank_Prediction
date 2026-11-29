"""Bounded-memory, SGF-text-free Stage-0 data preparation for Task 2."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

RANKS = ('D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D')
FIELDS = {'player_id', 'game_id', 'rank', 'color', 'sgf_content'}


def digest(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def valid_sgf(s: str) -> bool:
    """Validate SGF tree/property syntax; not Go move legality or board size."""
    i, n, depth, nodes, props = 0, len(s), 0, 0, 0
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c == '(':
            depth += 1; i += 1
            if depth > 1000: return False
        elif c == ')':
            depth -= 1; i += 1
            if depth < 0: return False
        elif c == ';':
            if depth == 0: return False
            nodes += 1; i += 1
        elif c.isupper() and 'A' <= c <= 'Z':
            if nodes == 0 or depth == 0: return False
            while i < n and 'A' <= s[i] <= 'Z': i += 1
            vals = 0
            while i < n and s[i] == '[':
                vals += 1; i += 1
                while i < n:
                    if s[i] == '\\':
                        i += 2
                    elif s[i] == ']':
                        i += 1; break
                    else: i += 1
                else: return False
            if not vals: return False
            props += 1
        else: return False
    return depth == 0 and nodes > 0 and props > 0 and s.lstrip().startswith('(')


def connect(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db))
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA synchronous=NORMAL')
    return con


def audit(csv_paths: list[Path], db: Path, manifest: Path) -> dict:
    if len(csv_paths) != 10 or len({p.resolve() for p in csv_paths}) != 10:
        raise ValueError('Provide exactly 10 distinct training CSVs')
    if db.exists(): raise FileExistsError(f'Refusing to overwrite database: {db}')
    if manifest.exists(): raise FileExistsError(f'Refusing to overwrite manifest: {manifest}')
    for p in csv_paths:
        if not p.is_file() or p.suffix.lower() != '.csv': raise ValueError(f'Not a CSV file: {p}')
    db.parent.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    con = connect(db)
    con.executescript('''
    CREATE TABLE games(file_idx INTEGER, row_idx INTEGER, player_id TEXT, game_id TEXT,
      rank TEXT, color TEXT, sgf_hash TEXT, PRIMARY KEY(file_idx,row_idx));
    CREATE TABLE players(player_id TEXT PRIMARY KEY, rank TEXT, games INTEGER NOT NULL);
    CREATE TABLE conflicts(player_id TEXT, rank TEXT, games INTEGER,
      PRIMARY KEY(player_id,rank));
    CREATE INDEX games_player ON games(player_id);
    CREATE INDEX games_hash ON games(sgf_hash);
    ''')
    files, totals, errors = [], Counter(), Counter()
    try:
        for idx, path in enumerate(csv_paths):
            count, classes, colors = 0, Counter(), Counter()
            sha = file_sha256(path)
            with path.open('r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if not FIELDS.issubset(reader.fieldnames or []):
                    raise ValueError(f'Missing required columns in {path.name}: {sorted(FIELDS-set(reader.fieldnames or []))}')
                for row_idx, row in enumerate(reader, 2):
                    count += 1
                    pid, gid, rank = (row['player_id'] or '').strip(), (row['game_id'] or '').strip(), (row['rank'] or '').strip()
                    color = (row['color'] or '').strip().upper()
                    sgf = row['sgf_content'] or ''
                    if not pid or not gid: errors['missing_identity'] += 1
                    if rank not in RANKS: errors['invalid_rank'] += 1
                    if color not in ('B', 'W'): errors['invalid_color'] += 1
                    if not valid_sgf(sgf): errors['sgf_parse_failures'] += 1
                    classes[rank] += 1; colors[color] += 1
                    con.execute('INSERT INTO games VALUES (?,?,?,?,?,?,?)',
                                (idx, row_idx, pid, gid, rank, color, digest(sgf)))
                    con.execute('INSERT INTO conflicts VALUES (?,?,1) ON CONFLICT(player_id,rank) DO UPDATE SET games=games+1', (pid,rank))
                    con.execute('INSERT INTO players VALUES (?,?,1) ON CONFLICT(player_id) DO UPDATE SET games=games+1', (pid,rank))
                    if count % 10000 == 0: con.commit()
            con.commit()
            files.append({'name': path.name, 'bytes': path.stat().st_size, 'sha256': sha,
                          'rows': count, 'class_counts': dict(sorted(classes.items())),
                          'target_color_counts': dict(sorted(colors.items()))})
            totals.update(classes)
        multi = con.execute('SELECT COUNT(*) FROM (SELECT player_id FROM conflicts GROUP BY player_id HAVING COUNT(*)>1)').fetchone()[0]
        cross_hashes = con.execute('SELECT COUNT(*) FROM (SELECT sgf_hash FROM games GROUP BY sgf_hash HAVING COUNT(DISTINCT player_id)>1)').fetchone()[0]
        cross_rows = con.execute('SELECT COUNT(*) FROM games WHERE sgf_hash IN (SELECT sgf_hash FROM games GROUP BY sgf_hash HAVING COUNT(DISTINCT player_id)>1)').fetchone()[0]
        colors = dict(con.execute('SELECT color,COUNT(*) FROM games GROUP BY color'))
        result = {'schema_version': 1, 'rank_order': list(RANKS), 'files': files,
                  'rows': sum(x['rows'] for x in files), 'class_counts': dict(sorted(totals.items())),
                  'unique_players': con.execute('SELECT COUNT(*) FROM players').fetchone()[0],
                  'target_color_counts': colors, 'issues': dict(sorted(errors.items())),
                  'players_with_multiple_rank_classes': multi,
                  'exact_sgf_hashes_across_players': cross_hashes,
                  'rows_with_cross_player_sgf_hash': cross_rows,
                  'database': str(db.resolve())}
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        return result
    finally:
        con.close()


def make_folds(db: Path, output: Path, n_folds: int, seed: int) -> dict:
    if n_folds < 2: raise ValueError('n_folds must be at least 2')
    if output.exists(): raise FileExistsError(output)
    con = connect(db)
    try:
        bad = con.execute('SELECT COUNT(*) FROM (SELECT player_id FROM conflicts GROUP BY player_id HAVING COUNT(*)>1)').fetchone()[0]
        if bad: raise ValueError(f'{bad} players have multiple rank classes; resolve/quarantine before splitting')
        invalid = con.execute('SELECT COUNT(DISTINCT player_id) FROM conflicts WHERE rank NOT IN ('+','.join('?'*len(RANKS))+')', RANKS).fetchone()[0]
        if invalid: raise ValueError(f'{invalid} players have invalid rank labels')
        invalid_metadata = con.execute("SELECT COUNT(*) FROM games WHERE player_id='' OR game_id='' OR color NOT IN ('B','W')").fetchone()[0]
        if invalid_metadata: raise ValueError(f'{invalid_metadata} games lack valid identity or target color')
        assignments = []
        for rank in RANKS:
            ids = [r[0] for r in con.execute('SELECT player_id FROM players WHERE rank=?', (rank,))]
            ids.sort(key=lambda p: digest(f'{seed}\0{rank}\0{p}'))
            for j, pid in enumerate(ids): assignments.append({'player_id': pid, 'rank': rank, 'fold': j % n_folds})
        assignments.sort(key=lambda r: r['player_id'])
        fold_of = {r['player_id']: r['fold'] for r in assignments}
        # Exact SGF equality across a training/held-out boundary invalidates every fold.
        cross = con.execute('''SELECT sgf_hash FROM games GROUP BY sgf_hash
                               HAVING COUNT(DISTINCT player_id)>1''')
        leakage = 0
        for (hash_,) in cross:
            if len({fold_of[r[0]] for r in con.execute('SELECT DISTINCT player_id FROM games WHERE sgf_hash=?', (hash_,))}) > 1:
                leakage += 1
        if leakage: raise ValueError(f'{leakage} exact SGF hashes cross folds; quarantine duplicates before using split')
        result = {'schema_version': 1, 'seed': seed, 'n_folds': n_folds,
                  'rank_order': list(RANKS), 'zero_player_overlap': True,
                  'zero_exact_sgf_hash_overlap': True, 'assignments': assignments}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        return result
    finally: con.close()


def make_questions(db: Path, folds_file: Path, output: Path, seed: int) -> dict:
    if output.exists(): raise FileExistsError(output)
    split = json.loads(folds_file.read_text())
    assignments = split['assignments']
    if not split.get('zero_player_overlap') or not split.get('zero_exact_sgf_hash_overlap'):
        raise ValueError('Split has not passed leakage gates')
    if len({r['player_id'] for r in assignments}) != len(assignments):
        raise ValueError('Repeated player in split')
    con = connect(db)
    counts = Counter()
    try:
        actual = dict(con.execute('SELECT player_id,rank FROM players'))
        if len(actual) != len(assignments) or any(actual.get(r['player_id']) != r['rank'] for r in assignments):
            raise ValueError('Split assignments do not match audit database')
        if any(not isinstance(r['fold'], int) or not 0 <= r['fold'] < split['n_folds'] for r in assignments):
            raise ValueError('Invalid fold assignment')
        fold_of = {r['player_id']: r['fold'] for r in assignments}
        for (hash_,) in con.execute('SELECT sgf_hash FROM games GROUP BY sgf_hash HAVING COUNT(DISTINCT player_id)>1'):
            if len({fold_of[r[0]] for r in con.execute('SELECT DISTINCT player_id FROM games WHERE sgf_hash=?', (hash_,))}) > 1:
                raise ValueError('Exact SGF hash crosses fold boundary in current audit database')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w') as out:
            for rec in assignments:
                pid = rec['player_id']
                # Five independent fixed-size reservoirs: bounded Python RAM even for a huge player.
                strata = {}
                for stratum in ('5','10','15','20','random5-20'):
                    rng = random.Random(int(digest(f'{seed}\0{pid}\0{stratum}')[:16],16))
                    size = rng.randint(5,20) if stratum == 'random5-20' else int(stratum)
                    strata[stratum] = {'rng': rng, 'size': size, 'sample': []}
                n_distinct = 0
                # Window query picks the first occurrence of each exact SGF; SQLite may spill sort to disk.
                query = """SELECT file_idx,row_idx,game_id,color,sgf_hash FROM
                  (SELECT file_idx,row_idx,game_id,color,sgf_hash,
                    ROW_NUMBER() OVER (PARTITION BY sgf_hash ORDER BY file_idx,row_idx) AS rn
                   FROM games WHERE player_id=?) WHERE rn=1 ORDER BY file_idx,row_idx"""
                for file_idx,row_idx,gid,color,hash_ in con.execute(query, (pid,)):
                    n_distinct += 1
                    game = {'file_idx': file_idx, 'row_idx': row_idx, 'game_id': gid,
                            'color': color, 'sgf_sha256': hash_}
                    for entry in strata.values():
                        sample, size, rng = entry['sample'], entry['size'], entry['rng']
                        if len(sample) < size: sample.append(game)
                        else:
                            replacement = rng.randrange(n_distinct)
                            if replacement < size: sample[replacement] = game
                for stratum, entry in strata.items():
                    size, chosen = entry['size'], entry['sample']
                    if n_distinct < size:
                        counts[f'skipped_{stratum}'] += 1; continue
                    episode = {'question_id': digest(f'{seed}\0{pid}\0{stratum}')[:24],
                               'player_id': pid, 'rank': rec['rank'], 'fold': rec['fold'],
                               'stratum': stratum, 'n_games': size, 'games': chosen}
                    out.write(json.dumps(episode, sort_keys=True) + '\n')
                    counts[stratum] += 1
        return {'seed': seed, 'split_seed': split['seed'], 'counts': dict(sorted(counts.items())),
                'question_file': str(output.resolve())}
    finally: con.close()


def official_utility(true_rank: str, pred_rank: str) -> float:
    delta = abs(RANKS.index(true_rank) - RANKS.index(pred_rank))
    return 1.0 if delta == 0 else math.exp(-1) if delta == 1 else 0.0


def decode(posterior: list[float]) -> dict:
    if len(posterior) != len(RANKS) or any(not math.isfinite(x) or x < 0 for x in posterior):
        raise ValueError('Expected 10 finite nonnegative probabilities')
    total = sum(posterior)
    if total <= 0: raise ValueError('Posterior has zero mass')
    p = [x/total for x in posterior]
    raw = max(range(10), key=lambda i: p[i])
    scores = [p[i] + math.exp(-1)*((p[i-1] if i else 0)+(p[i+1] if i<9 else 0)) for i in range(10)]
    bayes = max(range(10), key=lambda i: scores[i])
    return {'argmax_rank': RANKS[raw], 'bayes_rank': RANKS[bayes], 'bayes_expected_utility': scores[bayes]}


def metrics(true_ranks: list[str], pred_ranks: list[str]) -> dict:
    if not true_ranks or len(true_ranks) != len(pred_ranks): raise ValueError('Nonempty equal-length inputs required')
    distances = [abs(RANKS.index(a)-RANKS.index(b)) for a,b in zip(true_ranks,pred_ranks)]
    return {'n': len(distances), 'official_utility': sum(1 if d==0 else math.exp(-1) if d==1 else 0 for d in distances)/len(distances),
            'exact_accuracy': sum(d==0 for d in distances)/len(distances),
            'adjacent_accuracy': sum(d<=1 for d in distances)/len(distances)}
