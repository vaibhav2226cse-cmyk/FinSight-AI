"""
Daily Production Maintenance Script (Phase 4).
Combines:
  1. Incremental latest market price refresh for all tracked assets
  2. Market-wide anomaly & regime alert scan
  3. Verified compressed DuckDB backup with retention pruning

Usage:
    python scripts/daily_maintenance.py
    python scripts/daily_maintenance.py --backup-only
"""
import os
import sys
import json
import argparse
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.common.config import get_settings
from services.data_ingestion.storage.db import StorageEngine
from services.data_ingestion.sources.market_collector import MarketDataCollector
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.realtime_service.alert_monitor import AlertMonitorService
from scripts.backup_db import create_backup


def run_daily_maintenance(lookback_days: int = 14, backup_only: bool = False) -> dict:
    settings = get_settings()
    report = {"started_at": datetime.now().isoformat(), "refresh": [], "alerts_generated": 0, "backup": None}

    if not backup_only:
        storage = StorageEngine(db_path=settings.local_db_path)
        try:
            collector = MarketDataCollector()
            start_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            for asset in storage.get_assets():
                ticker = asset.get("yahoo_ticker") or asset.get("eodhd_ticker")
                if not ticker:
                    continue
                try:
                    df = collector.fetch_historical(ticker, start_date=start_date)
                    if not df.empty:
                        saved = storage.save_prices_df(asset["id"], df)
                        report["refresh"].append({"symbol": asset["symbol"], "bars_upserted": saved})
                except Exception as exc:
                    report["refresh"].append({"symbol": asset["symbol"], "error": str(exc)})

            registry = ModelRegistryService()
            alerts = AlertMonitorService(storage, registry).run_market_scan()
            report["alerts_generated"] = len(alerts)
        finally:
            storage.close()

    report["backup"] = create_backup(
        db_path=settings.local_db_path,
        backup_dir=settings.backup_dir,
        compress=True,
        verify=True,
        keep_last=14,
    )
    report["completed_at"] = datetime.now().isoformat()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinSight AI Daily Maintenance Runner")
    parser.add_argument("--lookback-days", type=int, default=14)
    parser.add_argument("--backup-only", action="store_true")
    args = parser.parse_args()

    out = run_daily_maintenance(lookback_days=args.lookback_days, backup_only=args.backup_only)
    print(json.dumps(out, indent=2))
