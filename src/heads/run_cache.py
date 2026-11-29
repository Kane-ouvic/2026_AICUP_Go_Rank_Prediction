"""Build the per-group cache (game statistics + packed move inputs) from dense npz records.

    python run_cache.py --group {fit,test,expand} [--catalog JSON] [--cache-dir DIR] [--no-moves]

Without ``--catalog`` the catalog is adapted from the t2-dense manifest (``adapt.py``).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from common import RESULTS, log, require_slurm, save_json, source_hashes
from dense_io import build_cache, filter_catalog, merge_catalogs, read_catalog, write_catalog


def main():
    require_slurm("run_cache")
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=("fit", "test", "expand"))
    ap.add_argument("--catalog")
    ap.add_argument("--cache-dir", default=str(RESULTS / "cache"))
    ap.add_argument("--no-moves", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dense-root", default=None)
    ap.add_argument("--with-expand2", choices=("auto", "yes", "no"), default="auto")
    ap.add_argument("--expand-groups", default=None,
                    help="comma list of dense expansion groups to merge (overrides --with-expand2)")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = [args.group]
    if args.catalog:
        catalog = read_catalog(args.catalog)
    else:
        from adapt import adapt_t2dense, group_complete
        kw = {"root": args.dense_root} if args.dense_root else {}
        if args.group == "expand" and args.expand_groups:
            groups = [g.strip() for g in args.expand_groups.split(",") if g.strip()]
            catalog = merge_catalogs([adapt_t2dense(g, **kw) for g in groups])
        else:
            catalog = adapt_t2dense(args.group, **kw)
            if args.group == "expand" and (args.with_expand2 == "yes" or
                                           (args.with_expand2 == "auto" and group_complete("expand2", **kw))):
                catalog = merge_catalogs([catalog, adapt_t2dense("expand2", **kw)])
                groups.append("expand2")
    if args.group == "expand":
        dropped = sum(1 for g in catalog["games"] if g.get("overlaps_fit"))
        if dropped:
            log(f"expand: dropping {dropped} games that also appear in the fit pool")
            bad = {g["key"] for g in catalog["games"] if g.get("overlaps_fit")}
            catalog = filter_catalog(catalog, [g["key"] for g in catalog["games"] if g["key"] not in bad])
    digest, ok_keys, status = build_cache(catalog, out / f"{args.group}_cache.npz", with_moves=not args.no_moves,
                                          workers=args.workers)
    catalog = filter_catalog(catalog, ok_keys)
    cat_digest = write_catalog(out / f"{args.group}_catalog.json", catalog)
    save_json(out / f"{args.group}_cache.json", {
        "group": args.group, "dense_groups": groups, "games": len(catalog["games"]),
        "questions": len(catalog.get("questions", [])), "players": len(catalog.get("players", [])),
        "status_counts": status, "cache_sha256": digest, "catalog_sha256": cat_digest,
        "seconds": round(time.time() - t0, 1), "source_sha256": source_hashes()})
    log(f"{args.group}: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
