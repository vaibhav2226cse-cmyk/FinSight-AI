"""
DuckDB Backup, Integrity Verification & Retention Script (Phase 4).

Usage:
    python scripts/backup_db.py
    python scripts/backup_db.py --keep 10 --verify
"""
import os
import sys
import json
import gzip
import shutil
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import duckdb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from services.common.config import DEFAULT_BACKUP_DIR, DEFAULT_DB_PATH


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_duckdb_file(db_path: Path) -> dict:
    """Open a DuckDB file read-only and collect table row counts."""
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        ]
        counts = {}
        for t in tables:
            counts[t] = int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
        return {"verified": True, "tables": counts}
    finally:
        conn.close()


def create_backup(
    db_path: str = DEFAULT_DB_PATH,
    backup_dir: str = DEFAULT_BACKUP_DIR,
    compress: bool = True,
    verify: bool = True,
    keep_last: int = 14,
) -> dict:
    """
    Create a point-in-time backup of the DuckDB database and optionally ChromaDB,
    verify integrity, write a JSON manifest, and prune old backups.
    """
    src = Path(db_path)
    if not src.exists():
        raise FileNotFoundError(f"Database file not found: {src}")

    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snapshot_path = out_dir / f"finsight_{timestamp}.duckdb"

    # Flush WAL if possible via CHECKPOINT, then copy raw file
    try:
        conn = duckdb.connect(str(src))
        conn.execute("CHECKPOINT;")
        conn.close()
    except Exception:
        # If locked by running process, proceed with copy fallback
        pass

    shutil.copy2(src, snapshot_path)

    verification = {"verified": False}
    if verify:
        verification = verify_duckdb_file(snapshot_path)

    final_path = snapshot_path
    if compress:
        gz_path = out_dir / f"finsight_{timestamp}.duckdb.gz"
        with open(snapshot_path, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        snapshot_path.unlink()
        final_path = gz_path

    checksum = _sha256_file(final_path)
    size_bytes = final_path.stat().st_size

    manifest = {
        "backup_file": str(final_path),
        "source_db": str(src),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "compressed": compress,
        "size_bytes": size_bytes,
        "sha256": checksum,
        "verification": verification,
    }
    manifest_path = out_dir / f"finsight_{timestamp}.manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Retention pruning
    if keep_last > 0:
        backups = sorted(out_dir.glob("finsight_*.duckdb*"), reverse=True)
        for old_file in backups[keep_last:]:
            old_file.unlink(missing_ok=True)
            old_stem = old_file.name.split(".duckdb")[0]
            (out_dir / f"{old_stem}.manifest.json").unlink(missing_ok=True)

    return manifest


def restore_backup(backup_file: str, target_db_path: str) -> dict:
    """Restore a .duckdb or .duckdb.gz backup to target_db_path after verifying it."""
    src = Path(backup_file)
    if not src.exists():
        raise FileNotFoundError(f"Backup file not found: {src}")

    target = Path(target_db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temp_target = target.with_suffix(".duckdb.restore_tmp")
    if src.name.endswith(".gz"):
        with gzip.open(src, "rb") as f_in, open(temp_target, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        shutil.copy2(src, temp_target)

    verification = verify_duckdb_file(temp_target)
    shutil.move(str(temp_target), str(target))
    return {"restored_to": str(target), "verification": verification}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinSight AI DuckDB Backup Utility")
    parser.add_argument("--db", default=os.getenv("LOCAL_DB_PATH", DEFAULT_DB_PATH))
    parser.add_argument("--out", default=os.getenv("BACKUP_DIR", DEFAULT_BACKUP_DIR))
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--verify", action="store_true", default=True, help="Verify restored table counts (enabled by default)")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--keep", type=int, default=14)
    args = parser.parse_args()

    result = create_backup(
        db_path=args.db,
        backup_dir=args.out,
        compress=not args.no_compress,
        verify=(not args.no_verify) and args.verify,
        keep_last=args.keep,
    )
    print(json.dumps(result, indent=2))
