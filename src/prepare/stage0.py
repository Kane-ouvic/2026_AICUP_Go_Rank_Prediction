#!/usr/bin/env python3
"""Stage-0 CLI: audit of the ten training CSVs (schema, SGF syntax, duplicates) -> dataset manifest."""
import argparse
import json
import sys
from pathlib import Path
import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
from go_rank_stage0.core import audit, make_folds, make_questions, decode, metrics

p = argparse.ArgumentParser(description=__doc__)
s = p.add_subparsers(dest='cmd', required=True)
a=s.add_parser('audit'); a.add_argument('--csv', type=Path, nargs=10, required=True); a.add_argument('--db', type=Path, required=True); a.add_argument('--manifest', type=Path, required=True)
f=s.add_parser('folds'); f.add_argument('--db', type=Path, required=True); f.add_argument('--output', type=Path, required=True); f.add_argument('--n-folds', type=int, default=5); f.add_argument('--seed', type=int, default=2026)
q=s.add_parser('questions'); q.add_argument('--db', type=Path, required=True); q.add_argument('--folds', type=Path, required=True); q.add_argument('--output', type=Path, required=True); q.add_argument('--seed', type=int, default=2026)
e=s.add_parser('evaluate'); e.add_argument('--input', type=Path, required=True, help='JSONL: true_rank, posterior (10 numbers)')
args=p.parse_args()
if args.cmd=='audit': result=audit(args.csv,args.db,args.manifest)
elif args.cmd=='folds':
    split=make_folds(args.db,args.output,args.n_folds,args.seed)
    result={'output':str(args.output.resolve()), 'players':len(split['assignments']), 'n_folds':split['n_folds'], 'seed':split['seed'], 'zero_player_overlap':split['zero_player_overlap'], 'zero_exact_sgf_hash_overlap':split['zero_exact_sgf_hash_overlap']}
elif args.cmd=='questions': result=make_questions(args.db,args.folds,args.output,args.seed)
else:
    truth=[]; raw=[]; bayes=[]
    with args.input.open() as inp:
        for line in inp:
            row=json.loads(line); dec=decode(row['posterior']); truth.append(row['true_rank']); raw.append(dec['argmax_rank']); bayes.append(dec['bayes_rank'])
    result={'argmax':metrics(truth,raw),'bayes':metrics(truth,bayes)}
print(json.dumps(result, indent=2, sort_keys=True))
