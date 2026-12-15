# Local Docker staging

This packages the read-only dashboard and locked prediction evidence. It does
not run odds collection, train models, schedule jobs or publish a website.
Use Docker Desktop with Linux containers and Docker Compose v2 on Windows.
The original Python launch command still works.

## Start and check

From the project directory in PowerShell:

```powershell
docker compose up -d --build
docker compose ps
python scripts/smoke_dashboard.py
```

Open http://127.0.0.1:8000. If your original Python server still uses port 8000,
stop that server first. The Compose port binds only to loopback. The container
listens on port 8000 internally so Compose can reach it.

The image uses Python 3.12 with pinned dashboard dependencies. It contains
source/static assets, model evidence summaries and prospective locked reports.
It excludes training datasets, raw odds snapshots, model binaries, local
SQLite files and environment files. The dashboard does not need an Odds API
key. The separate research/collection workflow remains on the host for now.
The full research requirements remain in requirements.txt; the image uses
requirements-dashboard.txt.

The process runs as UID/GID 10001 with a read-only application filesystem,
dropped capabilities and no-new-privileges. A named volume at /state holds
/state/dashboard.sqlite3 and writable data/model directories. One worker is
configured for this SQLite staging setup. Container logs rotate locally.
Health checks use the same no-credentials probe as the standalone smoke script.

## Persistence and backups

```powershell
docker compose restart dashboard
python scripts/smoke_dashboard.py
docker compose exec dashboard python scripts/manage_database.py status
```

The named volume remains across restart/rebuild and `docker compose down`.
Do not use `docker compose down -v` unless you intend to erase container state.
The container ledger is separate from your host reports/dashboard.sqlite3.
Initial startup imports the packaged locks; it does not automatically migrate
additional records from your host database. Keep your host ledger backed up.

A consistent backup can be created while the service is running:

```powershell
docker compose exec dashboard python scripts/manage_database.py backup /state/backups/staging-20261008.sqlite3
New-Item -ItemType Directory -Force backups
docker compose cp dashboard:/state/backups/staging-20261008.sqlite3 backups/staging-20261008.sqlite3
```

Choose a new filename for each backup; existing destinations are refused.
Keep copies outside the Docker volume. The backup covers locked dashboard
records, not all research artifacts or the separate host collection ledger.
The database restoration method is documented in README.md: first validate a
backup using an alternate UFC_DATABASE_PATH in a separate local run. For a
container recovery, restore into a separate writable volume with ownership
UID/GID 10001, verify the full smoke checks, then switch the deployment to it.
Do not replace the active SQLite file while the service is running.

## Diagnostics and stopping

```powershell
docker compose logs --tail 100 dashboard
docker compose down
```

A health probe checks service/storage availability. The full smoke check also
requires imported cards, valid complementary probabilities, mapped bookmaker
quotes, model evidence, result status, and scheduler-off status. Run it after
builds, restarts and restores. It makes only dashboard GET requests.

## Validation completed and remaining

Completed in the build environment: 53 Python tests, Compose YAML parsing,
real HTTP dashboard/asset/API smoke checks, health-probe CLI, and a second
server start using the same persistent state directory. No Odds API request
was made. Docker is unavailable in that environment: image build, pinned
package download, volume permission behavior and Docker health status still
require verification with the commands above. This is a local staging package,
not a verified container deployment or a published cloud app.

Before cloud publication: choose hosting and access requirements, provide
persistent storage or finish PostgreSQL/S3 migration, configure HTTPS/private
access as needed, run an actual image/staging smoke test, and verify backups
and rollback. A production image should also pin its base image by reviewed
digest and undergo dependency/image vulnerability checks. There is no cloud
account configuration, CI deployment, scheduler or billing change in this step.

Docker references:
- https://docs.docker.com/reference/dockerfile/
- https://docs.docker.com/reference/compose-file/services/
- https://docs.docker.com/reference/compose-file/volumes/
