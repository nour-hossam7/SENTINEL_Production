# SENTINEL Production — PostgreSQL Backup & Recovery Guide (Person 3)

> **Verification Honesty Notice:** No live PostgreSQL server or `pg_dump`/`pg_restore` binary was present in the development/CI test environment. Both helper scripts (`scripts/backup_postgres.sh` and `scripts/restore_postgres.sh`) passed `bash -n` syntax verification, but **live PostgreSQL backup and restore execution remains deferred until a real PostgreSQL instance is provisioned.** Perform an actual staging restore drill before relying on these procedures in production.

## 1. Backup Strategy & Schedule Recommendations

| Tier | Method | Recommended Frequency | Recommended Retention |
|---|---|---|---|
| Logical snapshots | `scripts/backup_postgres.sh` (`pg_dump --format=custom --compress=9`) | Daily (off-peak UTC window) | 30 days encrypted off-host |
| Point-in-Time Recovery (PITR) | PostgreSQL WAL archiving (`archive_mode=on`, `pg_basebackup` or `pgBackRest`) | Continuous WAL + weekly base backup | 7–14 days rolling PITR window |
| Pre-migration snapshot | Manual `scripts/backup_postgres.sh` immediately before `alembic upgrade head` | Every schema release | Retain until release verified + 30 days |

## 2. Backup Procedure

Supply credentials via `~/.pgpass` (chmod `0600`) or a secrets manager — never hardcode passwords in shell history or cron files:

```bash
export PGHOST=db.internal.example
export PGPORT=5432
export PGUSER=sentinel_backup
export PGDATABASE=sentinel_db

./scripts/backup_postgres.sh /var/backups/sentinel 30
```

The script enforces `umask 077`, writes a compressed custom-format archive (`<db>_<UTC>.dump`), generates a sibling `.sha256` checksum file, and prunes archives older than the retention window.

## 3. Secure Backup Storage

- Encrypt backup archives at rest (KMS-managed bucket encryption or GPG/age client-side encryption) before replicating off-host.
- Store off-host copies in a separate failure domain with restricted IAM permissions (append/write-only for backup service; separate read permission for disaster-recovery operators).
- Exclude ephemeral video frames, appearance features (never persisted), and `.env` secret files from database backups.

## 4. Restore & Verification Procedure

Always restore into a **clean staging or recovery database** first:

```bash
export PGHOST=db-staging.internal.example
export PGPORT=5432
export PGUSER=sentinel_admin
export PGDATABASE=sentinel_db_restore

./scripts/restore_postgres.sh /var/backups/sentinel/sentinel_db_20261221T020000Z.dump
```

`scripts/restore_postgres.sh`:
1. Verifies the archive SHA-256 checksum against the `.sha256` file.
2. Runs `pg_restore --clean --if-exists --no-owner --no-privileges --single-transaction`.
3. Queries `alembic_version`, `users`, `roles`, `cameras`, `events`, `audit_logs`, and `outbox_events` row counts.
4. Post-restore operator checks: verify `alembic -c backend/alembic.ini current` matches the expected revision, run `GET /api/v1/ready`, and confirm append-only `audit_logs` integrity and `outbox_events` pending/dead-letter counts.

## 5. Operational Failure Scenarios

| Scenario | Recovery Action |
|---|---|
| Failed schema migration | Abort rollout, restore pre-migration dump into target DB, verify `alembic_version`, investigate failed DDL in staging. |
| Accidental data corruption | Provision fresh DB from latest base backup + WAL PITR to timestamp just prior to incident; audit via `audit_logs`. |
| Outbox downstream outage | No DB restore needed; `outbox_events` retains failed/dead-lettered payloads for replay once downstream broker recovers. |
| Complete DB host loss | Provision replacement PostgreSQL host, restore latest off-host dump (and WAL if PITR enabled), rotate DB credentials if compromise suspected, run `/api/v1/ready` smoke check. |
