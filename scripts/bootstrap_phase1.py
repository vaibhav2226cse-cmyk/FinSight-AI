import os
import sys
import logging
from datetime import datetime

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.common.config import DEFAULT_DB_PATH, PROJECT_ROOT
from services.data_ingestion.storage.db import StorageEngine
from services.data_ingestion.sources.market_collector import MarketDataCollector
from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer

logging.basicConfig(
    level=logging.WARNING, # Keep clean for console summary
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("finsight.bootstrap")

def run_phase1_bootstrap():
    print("=" * 75)
    print("🚀 FINSIGHT AI — PHASE 1 FOUNDATION & INGESTION BOOTSTRAP")
    print("=" * 75)

    # 1. Initialize Storage Engine
    db_path = DEFAULT_DB_PATH
    print(f"\n[1/4] Connecting to storage engine at: {db_path}...")
    storage = StorageEngine(db_path=db_path)

    # 2. Seed Assets and Events
    assets_file = str(PROJECT_ROOT / "data" / "seeds" / "assets.json")
    events_file = str(PROJECT_ROOT / "data" / "seeds" / "historical_events.json")
    print(f"[2/4] Seeding core assets and historical events catalog...")
    storage.seed_initial_metadata(assets_file, events_file)

    assets = storage.get_assets()
    events = storage.get_events()
    print(f"      Loaded {len(assets)} assets and {len(events)} historical events.")

    # 3. Ingest Historical Data
    collector = MarketDataCollector()
    print(f"\n[3/4] Ingesting multi-decade historical market data...")
    print(f"      Collecting prices (up to 30+ years)...")

    ingested_summary = []
    for asset in assets:
        ticker = asset.get("yahoo_ticker") or asset.get("eodhd_ticker")
        if not ticker:
            continue

        print(f"      -> Ingesting {asset['symbol']:<16} ({asset['name']:<28}) [{ticker:<10}]", end=" ", flush=True)
        try:
            df = collector.fetch_historical(ticker, start_date="1990-01-01")
            if not df.empty:
                count = storage.save_prices_df(asset["id"], df)
                start_yr = df['Date'].min() if 'Date' in df.columns else 'N/A'
                end_yr = df['Date'].max() if 'Date' in df.columns else 'N/A'
                print(f"✓ {count:>5} bars ({str(start_yr)[:10]} to {str(end_yr)[:10]})")
                ingested_summary.append({
                    "symbol": asset["symbol"],
                    "records": count,
                    "from": str(start_yr)[:10],
                    "to": str(end_yr)[:10]
                })
            else:
                print(f"⚠ No data returned")
        except Exception as e:
            print(f"❌ Error: {e}")

    # 4. Run Event Impact Analysis Engine
    print(f"\n[4/4] Executing Event Impact Engine on historical series...")
    total_impacts = 0
    for event in events:
        for asset in assets:
            price_df = storage.get_prices(asset["id"])
            if not price_df.empty:
                impact = EventImpactAnalyzer.analyze_event_impact(event, price_df, asset["id"])
                if impact:
                    storage.save_event_impact(impact)
                    total_impacts += 1

    print(f"      ✓ Computed and stored {total_impacts} asset-event impact models.")

    # 5. Display Verification Results
    print("\n" + "=" * 75)
    print("📊 VERIFICATION 1: COVID-19 CRASH (2020) — CROSS-COUNTRY COMPARISON")
    print("=" * 75)
    covid_impacts = storage.get_event_impacts(event_id="event_2020_covid_crash")
    if not covid_impacts.empty:
        summary_view = EventImpactAnalyzer.generate_cross_country_comparison(covid_impacts)
        cols_to_print = ['asset_country', 'asset_name', 'max_drawdown_pct', 'recovery_days', 'post_event_return_1y', 'volatility_spike_ratio']
        print(summary_view[cols_to_print].to_string(index=False))

    print("\n" + "=" * 75)
    print("📊 VERIFICATION 2: GLOBAL FINANCIAL CRISIS (2008) — CROSS-COUNTRY COMPARISON")
    print("=" * 75)
    gfc_impacts = storage.get_event_impacts(event_id="event_2008_gfc")
    if not gfc_impacts.empty:
        summary_view_gfc = EventImpactAnalyzer.generate_cross_country_comparison(gfc_impacts)
        cols_to_print = ['asset_country', 'asset_name', 'max_drawdown_pct', 'recovery_days', 'post_event_return_1y', 'volatility_spike_ratio']
        print(summary_view_gfc[cols_to_print].to_string(index=False))

    storage.close()
    print("\n" + "=" * 75)
    print("✅ PHASE 1 FOUNDATION & EVENT ENGINE OPERATIONAL!")
    print("=" * 75)

if __name__ == "__main__":
    run_phase1_bootstrap()
