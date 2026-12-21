#!/usr/bin/env bash
# SENTINEL Production — PostgreSQL Restore & Verification Script (Person 3)
#
# Usage:
#   export PGHOST=localhost PGPORT=5432 PGUSER=sentinel_user PGDATABASE=sentinel_db_restore
#   ./scripts/restore_postgres.sh /var/backups/sentinel/sentinel_db_20261221T120000Z.dump
#
# SAFETY: Always restore into an empty/staging target database first and verify
# Alembic revision + row counts before cutting over production traffic.

set -euo pipefail

ARCHIVE_PATH="${1:-}"
DB_NAME="${PGDATABASE:-sentinel_db}"

if [[ -z "${ARCHIVE_PATH}" ]] || [[ ! -f "${ARCHIVE_PATH}" ]]; then
  echo "Usage: $0 <path/to/backup.dump>" >&2
  exit 1
fi

for bin in pg_restore psql sha256sum; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "ERROR: ${bin} not found in PATH." >&2
    exit 1
  fi
done

CHECKSUM_PATH="${ARCHIVE_PATH}.sha256"
if [[ -f "${CHECKSUM_PATH}" ]]; then
  echo "[$(date -u +%FT%TZ)] Verifying SHA-256 checksum..."
  sha256sum --check "${CHECKSUM_PATH}"
else
  echo "WARNING: No sibling .sha256 file found at ${CHECKSUM_PATH}; skipping checksum verification." >&2
fi

echo "[$(date -u +%FT%TZ)] Restoring '${ARCHIVE_PATH}' into database '${DB_NAME}'..."
pg_restore \
  --clean \
  --if-exists \
  --no-owner \
  --no-privileges \
  --single-transaction \
  --dbname="${DB_NAME}" \
  "${ARCHIVE_PATH}"

echo "[$(date -u +%FT%TZ)] Running post-restore verification queries..."
psql --dbname="${DB_NAME}" --set=ON_ERROR_STOP=1 --command="
SELECT 'alembic_version' AS table_name, count(*) AS row_count FROM alembic_version
UNION ALL SELECT 'users', count(*) FROM users
UNION ALL SELECT 'roles', count(*) FROM roles
UNION ALL SELECT 'cameras', count(*) FROM cameras
UNION ALL SELECT 'events', count(*) FROM events
UNION ALL SELECT 'audit_logs', count(*) FROM audit_logs
UNION ALL SELECT 'outbox_events', count(*) FROM outbox_events;
"

echo "[$(date -u +%FT%TZ)] Restore and verification completed."
