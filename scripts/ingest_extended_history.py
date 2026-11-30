"""
Ingest Extended Pre-1990 Index History, Shared Macro Regime Series (PDF Section 4),
and Recompute Expanded Crisis Impact Metrics in DuckDB.

Uses free-market eras only (S&P 500 1950+, Nasdaq 1971+, Nikkei 1965+, FTSE 1984+,
plus VIX 1990+, US 10Y Yield 1962+, DXY Dollar Index 1971+, USD/INR 2003+, Copper 2000+).
Respects PDF rule: pre-1971 fixed-price monetary eras are separated from ML impact training.
"""

import io
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer
from services.common.config import PROJECT_ROOT, get_settings
from services.data_ingestion.storage.db import StorageEngine

EXTENDED_INDEX_BACKFILL = [
    ("asset_sp500", "^GSPC", "1950-01-01"),
    ("asset_nasdaq", "^IXIC", "1971-01-01"),
    ("asset_nikkei225", "^N225", "1965-01-01"),
    ("asset_ftse100", "^FTSE", "1984-01-01"),
    ("asset_indiavix", "^INDIAVIX", "1996-01-01"),
]

MACRO_SERIES_MAP = [
    ("macro_vix", "^VIX", "1990-01-01", "CBOE Volatility Index (VIX)"),
    ("macro_us10y", "^TNX", "1962-01-01", "US 10-Year Treasury Yield"),
    ("macro_dxy", "DX-Y.NYB", "1971-01-01", "US Dollar Index (DXY)"),
    ("macro_usdinr", "INR=X", "2003-01-01", "USD/INR Exchange Rate"),
    ("macro_copper", "HG=F", "2000-01-01", "COMEX Copper Futures (Industrial Demand Proxy)"),
]

# Pre-1971 events kept as historical reference only; exclude from modern ML impact training per PDF rules
MONETARY_ANCHOR_EVENT_IDS = {"event_1929_great_depression", "event_1939_ww2_controls"}


def fetch_brent_30y_ohlcv(start_date: str = "1996-01-01") -> pd.DataFrame:
    """
    Build a continuous 30+ year daily Crude Oil (Brent) series by combining:
      1. FRED DCOILBRENTEU Europe Brent Spot (start_date to 2007-07-29)
      2. Yahoo Finance ICE Brent Futures BZ=F OHLCV (2007-07-30 to present)
    """
    frames = []
    yf_df = yf.Ticker("BZ=F").history(start=start_date, interval="1d", auto_adjust=False)
    yf_start = None
    if yf_df is not None and not yf_df.empty:
        yf_df = yf_df.reset_index()
        if "Date" in yf_df.columns and getattr(yf_df["Date"].dtype, "tz", None) is not None:
            yf_df["Date"] = yf_df["Date"].dt.tz_localize(None)
        yf_df["Date"] = pd.to_datetime(yf_df["Date"]).dt.normalize()
        yf_start = yf_df["Date"].min()
        frames.append(yf_df[["Date", "Open", "High", "Low", "Close", "Volume"]])

    try:
        res = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU",
            timeout=25,
        )
        if res.status_code == 200 and "DCOILBRENTEU" in res.text:
            fdf = pd.read_csv(io.StringIO(res.text))
            fdf.columns = ["Date", "Close"]
            fdf = fdf[fdf["Close"].astype(str) != "."].copy()
            fdf["Date"] = pd.to_datetime(fdf["Date"]).dt.normalize()
            fdf["Close"] = pd.to_numeric(fdf["Close"], errors="coerce")
            fdf = fdf.dropna(subset=["Date", "Close"])
            fdf = fdf[fdf["Date"] >= pd.Timestamp(start_date)]
            if yf_start is not None:
                fdf = fdf[fdf["Date"] < yf_start]
            fdf = fdf.sort_values("Date").reset_index(drop=True)
            if not fdf.empty:
                prev_close = fdf["Close"].shift(1).fillna(fdf["Close"])
                fdf["Open"] = prev_close
                fdf["High"] = np.maximum(fdf["Open"], fdf["Close"])
                fdf["Low"] = np.minimum(fdf["Open"], fdf["Close"])
                fdf["Volume"] = 0
                frames.insert(0, fdf[["Date", "Open", "High", "Low", "Close", "Volume"]])
    except Exception as exc:
        print(f"      ! FRED DCOILBRENTEU pre-2007 backfill skipped ({exc})")

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return combined


def run_extended_ingestion() -> dict:
    settings = get_settings()
    storage = StorageEngine(db_path=settings.local_db_path)

    try:
        print("[1/4] Updating assets & expanded 27-event crisis catalog in DuckDB...")
        storage.seed_initial_metadata(
            str(PROJECT_ROOT / "data" / "seeds" / "assets.json"),
            str(PROJECT_ROOT / "data" / "seeds" / "historical_events.json"),
        )

        print("\n[2/4] Backfilling pre-1990 indexes & 30-year Crude Oil (Brent) history...")
        index_stats = {}
        for asset_id, ticker, start_dt in EXTENDED_INDEX_BACKFILL:
            df = yf.Ticker(ticker).history(start=start_dt, interval="1d", auto_adjust=False)
            if df is None or df.empty:
                print(f"      -> {asset_id}: skipped (empty)")
                continue
            df = df.reset_index()
            if "Date" in df.columns and getattr(df["Date"].dtype, "tz", None) is not None:
                df["Date"] = df["Date"].dt.tz_localize(None)
            saved = storage.save_prices_df(asset_id, df)
            min_d = str(pd.to_datetime(df["Date"]).min())[:10]
            max_d = str(pd.to_datetime(df["Date"]).max())[:10]
            print(f"      ✓ {asset_id:<18} ({ticker:<8}) | total_upserted={saved:>6} ({min_d} to {max_d})", flush=True)
            index_stats[asset_id] = saved

        brent_df = fetch_brent_30y_ohlcv(start_date="1996-01-01")
        if not brent_df.empty:
            saved_b = storage.save_prices_df("asset_crude_brent", brent_df)
            min_b = str(pd.to_datetime(brent_df["Date"]).min())[:10]
            max_b = str(pd.to_datetime(brent_df["Date"]).max())[:10]
            print(f"      ✓ {'asset_crude_brent':<18} ({'BZ=F+FRED':<8}) | total_upserted={saved_b:>6} ({min_b} to {max_b})", flush=True)
            index_stats["asset_crude_brent"] = saved_b

        print("\n[3/4] Ingesting Section 4 Shared Macro Signals (VIX, US10Y, DXY, USD/INR, Copper)...")
        macro_stats = {}
        for series_id, ticker, start_dt, label in MACRO_SERIES_MAP:
            df = yf.Ticker(ticker).history(start=start_dt, interval="1d", auto_adjust=False)
            if df is None or df.empty:
                print(f"      -> {series_id}: skipped (empty)")
                continue
            df = df.reset_index()
            if "Date" in df.columns and getattr(df["Date"].dtype, "tz", None) is not None:
                df["Date"] = df["Date"].dt.tz_localize(None)
            saved = storage.save_macro_df(series_id, df)
            min_d = str(pd.to_datetime(df["Date"]).min())[:10]
            max_d = str(pd.to_datetime(df["Date"]).max())[:10]
            print(f"      ✓ {series_id:<14} ({label}) | bars={saved:>6} ({min_d} to {max_d})", flush=True)
            macro_stats[series_id] = saved

        print("\n[4/4] Recomputing cross-asset crisis impact metrics (1971-2026 free-market eras)...")
        events = [e for e in storage.get_events() if e["id"] not in MONETARY_ANCHOR_EVENT_IDS]
        assets = storage.get_assets()
        total_impacts = 0
        # Preload price series once per asset for fast impact sweep
        px_cache = {a["id"]: storage.get_prices(a["id"]) for a in assets}

        for event in events:
            ev_count = 0
            for asset in assets:
                pdf = px_cache.get(asset["id"], pd.DataFrame())
                if pdf.empty:
                    continue
                impact = EventImpactAnalyzer.analyze_event_impact(event, pdf, asset["id"])
                if impact:
                    storage.save_event_impact(impact)
                    total_impacts += 1
                    ev_count += 1
            print(f"      ✓ {event['id']:<34} | computed={ev_count:>2} assets", flush=True)

        total_bars_row = storage.conn.execute("SELECT COUNT(*), MIN(trade_date), MAX(trade_date) FROM price_data").fetchone()
        total_imp_row = storage.conn.execute("SELECT COUNT(*) FROM event_impact_metrics").fetchone()
        summary = {
            "total_price_bars": int(total_bars_row[0]),
            "min_price_date": str(total_bars_row[1]),
            "max_price_date": str(total_bars_row[2]),
            "total_events": len(storage.get_events()),
            "total_event_impacts": int(total_imp_row[0]),
            "macro_series": macro_stats,
            "index_backfill": index_stats,
        }
        print("\nSUMMARY:", summary)
        return summary
    finally:
        storage.close()


if __name__ == "__main__":
    run_extended_ingestion()
