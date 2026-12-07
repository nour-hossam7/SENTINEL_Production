"""Optional manual retention for local outputs, dry-run by default.

Only children containing SENTINEL-generated summary.json are eligible; never
traverses arbitrary paths or deletes dataset input footage.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil


def eligible_runs(root: Path, days: int, now=None):
    if days < 1:raise ValueError('Retention days must be >= 1')
    if not root.is_dir():return []
    timestamp=now or datetime.now(timezone.utc).timestamp()
    return [p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and
        (p/'summary.json').is_file() and timestamp-(p/'summary.json').stat().st_mtime>days*86400]


def main():
    parser=argparse.ArgumentParser(description='Manual privacy/retention cleanup. DRY RUN by default.')
    parser.add_argument('--runs-dir',default='runs')
    parser.add_argument('--older-than-days',type=int,default=30)
    parser.add_argument('--execute',action='store_true')
    options=parser.parse_args()
    for p in eligible_runs(Path(options.runs_dir).resolve(),options.older_than_days):
        if options.execute:
            shutil.rmtree(p)
            print('DELETED',p)
        else:
            print('WOULD DELETE',p)
    if not options.execute:print('DRY RUN. Add --execute to actually delete matching runs.')


if __name__=='__main__':main()
