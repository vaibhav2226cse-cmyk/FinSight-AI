"""
Clean operational/test tables in DuckDB while preserving all market data,
assets catalog, historical crisis events, and event impact models.

Usage:
    python scripts/reset_operational_data.py --confirm
"""
import os
import sys
import json
import argparse
from typing import Dict, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.common.config import get_settings
from services.data_ingestion.storage.db import StorageEngine
from services.auth.auth_service import AuthService

OPERATIONAL_TABLES = [
    "audit_log",
    "alerts",
    "trade_suggestions",
    "transactions",
    "holdings",
    "portfolios",
    "clients",
    "users",
]


def reset_operational_data(db_path: str, reseed_admin: bool = True) -> Dict[str, Any]:
    """Delete test/operational rows cleanly and optionally re-seed default CIO admin."""
    storage = StorageEngine(db_path=db_path)
    try:
        removed = {}
        for table in OPERATIONAL_TABLES:
            count = int(storage.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            storage.conn.execute(f"DELETE FROM {table}")
            removed[table] = count

        if reseed_admin:
            AuthService(storage)

        preserved = {
            "assets": int(storage.conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]),
            "price_data": int(storage.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]),
            "historical_events": int(storage.conn.execute("SELECT COUNT(*) FROM historical_events").fetchone()[0]),
            "event_impact_metrics": int(storage.conn.execute("SELECT COUNT(*) FROM event_impact_metrics").fetchone()[0]),
            "users_after": int(storage.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]),
        }
        storage.conn.execute("CHECKPOINT;")
        return {"removed": removed, "preserved": preserved}
    finally:
        storage.close()


if __name__ == "__main__":
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Reset FinSight AI operational/test tables while preserving market data.")
    parser.add_argument("--db", default=settings.local_db_path)
    parser.add_argument("--confirm", action="store_true", help="Required flag to confirm deleting operational rows.")
    parser.add_argument("--no-admin", action="store_true", help="Do not re-seed default bootstrap admin.")
    args = parser.parse_args()

    if not args.confirm:
        print("Refusing to run without --confirm (this clears clients, portfolios, trades, suggestions, alerts, audit logs, and users).")
        sys.exit(2)

    summary = reset_operational_data(db_path=args.db, reseed_admin=not args.no_admin)
    print(json.dumps(summary, indent=2))
