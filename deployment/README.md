# OLPAI Deployment — Qdrant Server (Phase 5)

This directory contains the Docker Compose configuration for running **Qdrant Vector Database** as a standalone local server.

> **Why is the desktop GUI / camera not inside Docker?**  
> On Windows, `start.py` / PySide6 Desktop UI / OpenCV webcam access require native display and USB device access. Running **Qdrant** in Docker while running the Python app locally in `.venv` (`QDRANT_MODE=server`) gives reliable multi-process vector storage without fragile webcam/X11 passthrough.

---

## 1. Quick Start

Make sure **Docker Desktop** is running, then run from the repository root (`FACE-detection/`):

```cmd
:: (optional) compose-level overrides: image tag, ports, log level
copy deployment\.env.example deployment\.env

docker compose -f deployment/docker-compose.yml up -d
```

> **Two different `.env` files:** Docker Compose reads `deployment/.env` (image tag, ports). The Python app reads the **root** `.env` (`QDRANT_MODE=server`, `QDRANT_HOST`, `QDRANT_PORT`).

> **Version pinning:** server image `qdrant/qdrant:v1.20.1` matches `qdrant-client>=1.19,<1.22` in `requirements*.txt`. Qdrant only guarantees compatibility when client/server differ by at most 1 minor version. Upgrade both together.

Check status & health:

```cmd
docker compose -f deployment/docker-compose.yml ps
```

Open the Qdrant Web Dashboard (loopback only):

- Dashboard: `http://127.0.0.1:6333/dashboard`
- Readiness probe: `http://127.0.0.1:6333/readyz`

---

## 2. Configure the Python App

Copy `.env.example` to `.env` at the repository root (if you have not already), and set:

```env
QDRANT_MODE=server
QDRANT_HOST=127.0.0.1
QDRANT_PORT=6333
QDRANT_COLLECTION=employees
QDRANT_TIMEOUT=10.0
```

Verify connectivity:

```cmd
python start.py --check
python scripts/register_employee.py --list
```

---

## 3. Common Operations

```cmd
:: View logs
docker compose -f deployment/docker-compose.yml logs -f qdrant

:: Restart (data preserved in named volume olpai_qdrant_data)
docker compose -f deployment/docker-compose.yml restart qdrant

:: Stop containers (data preserved)
docker compose -f deployment/docker-compose.yml down

:: DANGER: Stop and DELETE all Qdrant vector data
docker compose -f deployment/docker-compose.yml down -v
```

---

## 4. Backup & Snapshot

Create snapshots via REST API (while Qdrant is running) — **both** collections are required:

```cmd
curl -X POST http://127.0.0.1:6333/collections/employees/snapshots
curl -X POST http://127.0.0.1:6333/collections/employees_meta/snapshots
```

Or see full backup/restore procedures (both Qdrant and SQLite) in [docs/backup_restore.md](../docs/backup_restore.md).

---

## 5. Run Server Integration Tests

```cmd
set QDRANT_TEST_HOST=127.0.0.1
set QDRANT_TEST_PORT=6333
python -m pytest tests/test_qdrant_server_integration.py -v
```

If Qdrant is not reachable on `127.0.0.1:6333`, these tests are **automatically skipped** so offline test runs remain green.

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `failed to connect to the docker API` | Docker Desktop is not running | Start Docker Desktop and wait until it shows "Engine running" |
| `port is already allocated (6333)` | Another Qdrant/process uses 6333 | Stop the conflicting process or change `QDRANT_PORT` in `.env` |
| `VectorStoreUnavailableError` | App cannot reach Qdrant server | Verify `docker compose ps` is `healthy` and `QDRANT_HOST=127.0.0.1` |
| Data missing after switching from `local` | `qdrant_storage/` is separate from Docker volume `olpai_qdrant_data` | Re-enroll employees in server mode or migrate vectors via Qdrant API |
| `UserWarning: Qdrant client version ... is incompatible with server version` | Client/server minor versions differ by more than 1 | Keep `QDRANT_IMAGE_TAG` and `qdrant-client` pin aligned (currently 1.20.x) |
| Qdrant fails to start after changing image tag | On-disk storage from a much older version | Back up the volume (see docs/backup_restore.md), upgrade one minor version at a time, or recreate the volume if it only holds test data |
