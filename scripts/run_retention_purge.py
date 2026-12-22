"""Scheduled Data Retention Purge CLI (dry-run by default).

Usage:
  python scripts/run_retention_purge.py --event-days 30 --obs-days 7
  python scripts/run_retention_purge.py --event-days 30 --obs-days 7 --execute
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.config import Settings
from backend.app.db.session import DatabaseManager
from backend.app.services.retention_service import RetentionService


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SENTINEL policy-driven database retention purge.")
    parser.add_argument("--event-days", type=int, default=30, help="Retention window in days for non-held events.")
    parser.add_argument("--obs-days", type=int, default=7, help="Retention window in days for raw observations.")
    parser.add_argument("--execute", action="store_true", help="Actually delete expired rows (default is dry-run).")
    args = parser.parse_args()

    settings = Settings()
    db_mgr = DatabaseManager(settings)
    try:
        with db_mgr.session_factory() as db:
            report = RetentionService(db).run_purge(
                event_retention_days=args.event_days,
                observation_retention_days=args.obs_days,
                dry_run=not args.execute,
            )
    finally:
        db_mgr.dispose()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
