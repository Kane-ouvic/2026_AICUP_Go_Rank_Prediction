#!/usr/bin/env python3
"""Encode the ten official CSVs into the v2 memory-mapped game store (multiprocess)."""
import argparse, csv, json, sys, time
from multiprocessing import get_context
from pathlib import Path
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
from go_rank_stage0.core import file_sha256 as sha256_file
from go_rank_v2.encode import encode_sgf
from go_rank_v2.store import FileStoreWriter, FORMAT, RANKS

csv.field_size_limit(1 << 30)


def _encode_chunk(chunk):
    out = []
    for row_idx, sgf in chunk:
        try:
            r = encode_sgf(sgf)
            out.append((row_idx, True, (r.moves, r.movers, r.stone_pos, r.stone_black, r.stone_start, r.stone_end)))
        except Exception as exc:  # parse/replay failure is kept as an empty record
            out.append((row_idx, False, repr(exc)[:200]))
    return out


def _rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row_idx, row in enumerate(csv.DictReader(f), 2):
            yield row_idx, row


def main():
    from go_rank_v2.encode import GameRecord
    p = argparse.ArgumentParser()
    p.add_argument('--csv', type=Path, nargs=10, required=True)
    p.add_argument('--audit-manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--limit', type=int, default=0, help='debug: rows per file')
    a = p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    manifest = json.loads(a.audit_manifest.read_text()); files = manifest['files']
    if len(files) != 10: raise ValueError('Audit manifest must list ten files')
    for expected, path in zip(files, a.csv):
        if path.name != expected['name'] or sha256_file(path) != expected['sha256']:
            raise ValueError(f'CSV order/hash mismatch: {path}')
    a.out.mkdir(parents=True)
    entries = []; t0 = time.time()
    ctx = get_context('fork')
    with ctx.Pool(a.workers) as pool:
        for file_idx, (path, expected) in enumerate(zip(a.csv, files)):
            writer = FileStoreWriter(); meta_rows = {}; failures = []
            def chunks():
                buf = []
                for row_idx, row in _rows(path):
                    if a.limit and row_idx - 2 >= a.limit: break
                    if row['rank'].strip() not in RANKS or row['color'].strip() not in ('B', 'W'):
                        raise ValueError(f'Bad rank/color at {path.name} row {row_idx}')
                    meta_rows[row_idx] = (row['rank'].strip(), row['color'].strip() == 'B', row['player_id'].strip(), row['game_id'].strip())
                    buf.append((row_idx, row['sgf_content']))
                    if len(buf) == a.chunk: yield buf; buf = []
                if buf: yield buf
            next_row = 2
            for results in pool.imap(_encode_chunk, chunks()):
                for row_idx, ok, payload in results:
                    if row_idx != next_row: raise AssertionError('Row order broken')
                    rank, tb, pid, gid = meta_rows.pop(row_idx)
                    rec = GameRecord(*payload) if ok else None
                    if not ok: failures.append({'row_idx': row_idx, 'error': payload})
                    writer.add(rec, row_idx=row_idx, rank=rank, target_black=tb, player_id=pid, game_id=gid, ok=ok)
                    next_row += 1
            d = f'file_{file_idx:02d}'
            meta = writer.save(a.out / d, file_idx=file_idx, csv_name=path.name, csv_sha256=expected['sha256'])
            meta['failures'] = failures[:50]; meta['dir'] = d; entries.append(meta)
            print(json.dumps({'file': path.name, 'games': meta['games'], 'failed': meta['failed'], 'elapsed_s': round(time.time() - t0, 1)}), flush=True)
    summary = {'format': FORMAT, 'schema_version': 1, 'audit_manifest_sha256': sha256_file(a.audit_manifest), 'files': entries,
               'games': sum(e['games'] for e in entries), 'failed': sum(e['failed'] for e in entries), 'elapsed_s': round(time.time() - t0, 1)}
    (a.out / 'store_manifest.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'files'}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
