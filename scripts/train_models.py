"""
Train, evaluate (out-of-sample), and persist all FinSight AI models + 30Y Chatbot Knowledge to disk.

Updates recent completed daily bars from market feeds first (last 30 days)
so saved models are trained on the freshest historical candle bars, then
saves per-asset bundles into services/ml_engine/artifacts/assets/<asset_id>/
and rebuilds the Page 2 30-year candle knowledge index & ChromaDB vectors.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --epochs 10 --skip-refresh
"""

import argparse
import os
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.common.config import PROJECT_ROOT, get_settings
from services.data_ingestion.storage.db import StorageEngine
from services.data_ingestion.sources.market_collector import MarketDataCollector
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.copilot_service.rag.candle_knowledge import CandleKnowledgeEngine
from services.copilot_service.rag.vector_store import FinancialVectorStore
from services.copilot_service.rag.finance_kb import TRADING_FINANCE_KB


def train_and_save_all(
    epochs: int = 6,
    refresh_days: int = 30,
    skip_refresh: bool = False,
    only_assets: list | None = None,
) -> dict:
    settings = get_settings()
    storage = StorageEngine(db_path=settings.local_db_path)
    registry = ModelRegistryService()

    try:
        if not skip_refresh:
            print(f"[1/4] Refreshing last {refresh_days} days of daily candle bars & macro series in DuckDB...")
            collector = MarketDataCollector()
            start_date = (datetime.now() - timedelta(days=refresh_days)).strftime("%Y-%m-%d")
            storage.seed_initial_metadata(
                str(PROJECT_ROOT / "data" / "seeds" / "assets.json"),
                str(PROJECT_ROOT / "data" / "seeds" / "historical_events.json"),
            )
            for asset in storage.get_assets():
                if only_assets and asset["id"] not in only_assets:
                    continue
                ticker = asset.get("yahoo_ticker") or asset.get("eodhd_ticker")
                if not ticker:
                    continue
                try:
                    df = collector.fetch_historical(ticker, start_date=start_date)
                    if not df.empty:
                        saved = storage.save_prices_df(asset["id"], df)
                        print(f"      -> {asset['symbol']:<16} updated {saved} recent bars")
                except Exception as exc:
                    print(f"      -> {asset['symbol']:<16} refresh skipped ({exc})")

            # Refresh Section 4 macro series
            macro_tickers = {
                "macro_vix": "^VIX",
                "macro_us10y": "^TNX",
                "macro_dxy": "DX-Y.NYB",
                "macro_usdinr": "INR=X",
                "macro_copper": "HG=F",
            }
            for sid, m_ticker in macro_tickers.items():
                try:
                    mdf = collector.fetch_historical(m_ticker, start_date=start_date)
                    if not mdf.empty:
                        storage.save_macro_df(sid, mdf)
                except Exception:
                    pass

            # Update event impact records (excluding pre-1971 monetary anchors)
            from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer
            px_map = {a["id"]: storage.get_prices(a["id"]) for a in storage.get_assets()}
            for ev in storage.get_events():
                if ev["id"] in {"event_1929_great_depression", "event_1939_ww2_controls"}:
                    continue
                for aid, pdf in px_map.items():
                    if not pdf.empty:
                        imp = EventImpactAnalyzer.analyze_event_impact(ev, pdf, aid)
                        if imp:
                            storage.save_event_impact(imp)

        print(f"\n[2/4] Training EventImpactPredictor + asset models (epochs={epochs}, with 80/20 OOS eval)...")
        t0 = time.time()
        if only_assets:
            status = {"reports": [], "trained_assets": []}
            impact_df = storage.get_event_impacts()
            if not impact_df.empty:
                status["event_impact_predictor"] = registry.event_predictor.train_from_duckdb(impact_df)
                registry.event_predictor.save(os.path.join(registry.artifacts_dir, "event_predictor"))
            for aid in only_assets:
                df = storage.get_prices(aid)
                if len(df) >= 250:
                    rep = registry.train_asset_models(aid, df, epochs=epochs, evaluate_oos=True, save_to_disk=True)
                    status["reports"].append(rep)
                    if rep.get("status") == "trained":
                        status["trained_assets"].append(aid)
            status["trained_assets_count"] = len(status["trained_assets"])
        else:
            status = registry.train_all_models(
                storage=storage,
                epochs=epochs,
                evaluate_oos=True,
                save_to_disk=True,
            )
        elapsed = time.time() - t0
        status["elapsed_seconds"] = round(elapsed, 2)

        print(f"\n[3/4] Rebuilding Page 2 30-Year Candle Knowledge Index & ChromaDB vectors...")
        ck = CandleKnowledgeEngine(db_path=settings.local_db_path, storage=storage)
        knowledge = ck.build_and_save_knowledge_index()
        vs = FinancialVectorStore()
        vs.seed_historical_events(storage.get_events())
        vs.seed_candle_knowledge(ck.get_chroma_documents())
        vs.seed_finance_kb(TRADING_FINANCE_KB)
        status["knowledge_summary"] = knowledge.get("summary", {})

        print(f"\n[4/4] Completed training {status['trained_assets_count']} assets in {elapsed:.1f}s")
        for rep in status.get("reports", []):
            acc1 = rep.get("oos_accuracy_1d", "N/A")
            acc5 = rep.get("oos_accuracy_5d", "N/A")
            acc21 = rep.get("oos_accuracy_21d", "N/A")
            acc42 = rep.get("oos_accuracy_42d", "N/A")
            acc63 = rep.get("oos_accuracy_63d", "N/A")
            print(
                f"      ✓ {rep['asset_id']:<18} | rows={rep.get('trained_rows', 0):<5} "
                f"| until={rep.get('trained_until')} | 1D={acc1}% | 5D={acc5}% | 1M={acc21}% | 2M={acc42}% | 3M={acc63}%"
            )
        ksum = status["knowledge_summary"]
        print(
            f"      ✓ 30Y Chatbot Index: {ksum.get('total_candle_bars', 0):,} bars "
            f"({ksum.get('min_date')} to {ksum.get('max_date')})"
        )
        return status
    finally:
        storage.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & Persist FinSight AI Asset Models")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--refresh-days", type=int, default=30)
    parser.add_argument("--skip-refresh", action="store_true")
    parser.add_argument("--assets", nargs="*", default=None, help="Optional subset of asset_ids to retrain")
    args = parser.parse_args()

    train_and_save_all(
        epochs=args.epochs,
        refresh_days=args.refresh_days,
        skip_refresh=args.skip_refresh,
        only_assets=args.assets,
    )
