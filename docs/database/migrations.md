# SENTINEL Production — Alembic Database Migrations Guide

All schema changes for the Person 3 backend are version-controlled using **Alembic** (`backend/alembic.ini` and `backend/app/db/migrations/`). Production environments must **never** rely on `Base.metadata.create_all()`.

## 1. Migration Revision History

| Revision ID | Down Revision | Summary | Reversible? |
|---|---|---|---|
| `0001_initial_sentinel_backend` | `None` | Creates initial 15 normalized tables (`users`, `roles`, `permissions`, `user_roles`, `role_permissions`, `refresh_token_sessions`, `password_reset_tokens`, `cameras`, `track_segments`, `tracking_observations`, `events`, `evidence`, `review_records`, `audit_logs`, `outbox_events`) with PKs, FKs, unique/check constraints, and composite indexes. | Yes (`downgrade base`) |
| `0002_add_cases_and_site_scope` | `0001_initial_sentinel_backend` | Adds `users.allowed_sites` (nullable JSON for optional site-scoped authorization), `cases` table (`status`/`priority` check constraints, site/assignee indexes), and `case_events` join table (`CASCADE` FKs). | Yes (`downgrade 0001_initial_sentinel_backend`) |

Total managed domain tables at `head`: **17 domain tables** (+ `alembic_version`).

## 2. Commands

```bash
# Preview PostgreSQL DDL without connecting to a live database
.venv/bin/alembic -c backend/alembic.ini upgrade head --sql

# Apply all pending migrations to the configured SENTINEL_DATABASE_URL
export SENTINEL_DATABASE_URL="postgresql+psycopg://sentinel_user:PASSWORD@localhost:5432/sentinel_db"
.venv/bin/alembic -c backend/alembic.ini upgrade head

# Check current active revision
.venv/bin/alembic -c backend/alembic.ini current

# Roll back one revision (staging/dev only; always take a pg_dump backup first)
.venv/bin/alembic -c backend/alembic.ini downgrade -1
```

## 3. SQLite Test Verification vs. Live PostgreSQL Verification

- **Verified in Automated Tests (`backend/tests/test_database_and_migrations.py`):**
  - Full `upgrade head -> downgrade base -> upgrade head` executed against isolated SQLite databases (`PRAGMA foreign_keys=ON`, batch mode enabled in `env.py`).
  - Offline PostgreSQL DDL generation verified via `alembic -c backend/alembic.ini upgrade head --sql` (`PostgresqlImpl`, confirming `CREATE TABLE cases`, `CREATE TABLE case_events`, `ADD COLUMN allowed_sites`, and `0` appearance-feature columns).
- **Deferred (External Infrastructure Required):**
  - Executing `alembic upgrade head` against a live PostgreSQL server and validating concurrent locking behavior during rollout.
