# JARVIS Trace — Backup, Retention & Disaster Recovery Guide

## 1. Persistent Data Assets
| Asset | Default Path / Volume | Backup Priority | Recovery Impact |
| --- | --- | --- | --- |
| PostgreSQL Database (`users`, RBAC, `recordings`, `jobs`, `visual_embeddings`, `fg_observations`) | `pg_data` / `group8_fyp` | **Critical (Daily)** | Restores all accounts, camera scopes, search index metadata & audit trail |
| Fine-Grained SQLite Index + Audit Log | `outputs/fine_grained/` (`fg_index_data`) | **High (Daily)** | Restores structured attributes, OCR spans, track events & JSONL audit log |
| Managed Original Footage | `scene-search-prototype/videos/managed` (`managed_data`) | **Policy-driven** | Original forensic video; SHA-256 verified before serving |
| Configuration & MediaMTX YAML | `config/mediamtx/mediamtx.yml`, encrypted `.env` vault | **Critical (On change)** | Reconstructs camera aliases & service settings |

## 2. Automated PostgreSQL Backup & Restore Verification
```bash
# Create compressed custom-format dump with SHA-256 manifest
TS=$(date -u +%Y%m%dT%H%M%SZ)
pg_dump -h 127.0.0.1 -p 15432 -U fyp_user -Fc -f "backups/jarvistrace_${TS}.dump" group8_fyp
sha256sum "backups/jarvistrace_${TS}.dump" > "backups/jarvistrace_${TS}.dump.sha256"

# Verify restore integrity into a disposable database (mandatory periodic drill)
createdb -h 127.0.0.1 -p 15432 -U fyp_user jarvis_restore_drill
pg_restore --exit-on-error -h 127.0.0.1 -p 15432 -U fyp_user -d jarvis_restore_drill "backups/jarvistrace_${TS}.dump"
dropdb -h 127.0.0.1 -p 15432 -U fyp_user jarvis_restore_drill
```

## 3. SQLite Fine-Grained Store Safe Online Backup
Because `ObservationStore` runs in WAL mode, use SQLite's online backup API (never raw `cp` while writing):
```python
import sqlite3
src = sqlite3.connect("outputs/fine_grained/observations.sqlite3")
dst = sqlite3.connect("backups/observations_backup.sqlite3")
with dst:
    src.backup(dst)
```

## 4. Retention & Controlled Deletion
- Original footage retention uses explicit operator-controlled expiry (`src/recording_retention.py`), supporting dry-run preview, SHA-256 verification before deletion, and explicit `--hold VIDEO_ID` legal/investigative holds.
- Expiring a managed recording removes the original video bytes and matching embeddings while preserving historical audit records and blocking stale playback/thumbnail links (`404`).

## 5. Disaster Recovery Procedure (Host Rebuild)
1. Provision replacement host following `DEPLOYMENT_GUIDE_WINDOWS.md` or `DEPLOYMENT_GUIDE_LINUX.md`.
2. Restore PostgreSQL dump (`pg_restore --exit-on-error`) and verify Alembic head (`python -m src.stage10 migrate`).
3. Restore `managed_data` and `fg_index_data` volumes; run integrity check verifying `sha256` digests match recorded values.
4. Confirm `/api/system/health` returns `status: "ok"` and test one scoped search + Range playback before returning service to investigators.
