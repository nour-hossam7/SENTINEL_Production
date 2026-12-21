#!/usr/bin/env bash
# SENTINEL Production — PostgreSQL Logical Backup Script (Person 3)
#
# Usage:
#   export PGHOST=localhost PGPORT=5432 PGUSER=sentinel_user PGDATABASE=sentinel_db
#   # Supply PGPASSWORD via ~/.pgpass or secret manager (never hardcode in scripts).
#   ./scripts/backup_postgres.sh /var/backups/sentinel 30
#
# NOTE: Requires PostgreSQL client utilities (`pg_dump`, `sha256sum`) and a live
# PostgreSQL instance. Verify restoration in a staging database before relying on backups.

set -euo pipefail

BACKUP_DIR="${1:-./backups/postgres}"
RETENTION_DAYS="${2:-30}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DB_NAME="${PGDATABASE:-sentinel_db}"

if ! command -v pg_dump >/dev/null 2>&1; then
  echo "ERROR: pg_dump not found in PATH. Install postgresql-client." >&2
  exit 1
fi

umask 077
mkdir -p "${BACKUP_DIR}"

ARCHIVE_PATH="${BACKUP_DIR}/${DB_NAME}_${TIMESTAMP}.dump"
CHECKSUM_PATH="${ARCHIVE_PATH}.sha256"

echo "[$(date -u +%FT%TZ)] Starting PostgreSQL custom-format backup of '${DB_NAME}'..."
pg_dump \
  --format=custom \
  --compress=9 \
  --no-owner \
  --no-privileges \
  --file="${ARCHIVE_PATH}" \
  "${DB_NAME}"

sha256sum "${ARCHIVE_PATH}" > "${CHECKSUM_PATH}"
echo "[$(date -u +%FT%TZ)] Backup created: ${ARCHIVE_PATH}"
echo "[$(date -u +%FT%TZ)] Checksum saved: ${CHECKSUM_PATH}"

if [[ "${RETENTION_DAYS}" =~ ^[0-9]+$ ]] && [[ "${RETENTION_DAYS}" -gt 0 ]]; then
  echo "[$(date -u +%FT%TZ)] Pruning backups older than ${RETENTION_DAYS} days in ${BACKUP_DIR}..."
  find "${BACKUP_DIR}" -maxdepth 1 -type f \( -name "${DB_NAME}_*.dump" -o -name "${DB_NAME}_*.dump.sha256" \) -mtime "+${RETENTION_DAYS}" -delete
fi

echo "[$(date -u +%FT%TZ)] Backup workflow completed."
