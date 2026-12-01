"""
Live & Historical Market Data Connector for FinSight AI.

Combines:
  1. Multi-decade historical candle bars from DuckDB (read-only snapshot)
  2. Live/near-real-time quotes & intraday candles from:
     - EODHD Real-Time API (if EODHD_API_TOKEN is set in .env)
     - CoinGecko Live API for Crypto (if COINGECKO_API_KEY is set in .env)
     - Yahoo Finance (yfinance) free live/delayed feed (always active fallback)
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pandas as pd
import requests

logger = logging.getLogger("finsight.command_center.market_data")

IST_TZ = timezone(timedelta(hours=5, minutes=30))
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_SEED_PATH = PROJECT_ROOT / "data" / "seeds" / "assets.json"
DEFAULT_DB_PATH = os.getenv("LOCAL_DB_PATH", str(PROJECT_ROOT / "data" / "storage" / "finsight.duckdb"))
DASHBOARD_EXCLUDED_ASSET_IDS = {"asset_csi300"}

CATEGORY_META = {
    "INDEX": {"label": "Stock Indexes", "emoji": "📊"},
    "COMMODITY": {"label": "Commodities", "emoji": "🥇"},
    "CRYPTO": {"label": "Crypto", "emoji": "₿"},
}

COINGECKO_ID_MAP = {
    "asset_btc": "bitcoin",
    "asset_eth": "ethereum",
    "asset_sol": "solana",
}

MACRO_SERIES_TICKERS = {
    "macro_vix": "^VIX",
    "macro_us10y": "^TNX",
    "macro_dxy": "DX-Y.NYB",
    "macro_usdinr": "INR=X",
    "macro_copper": "HG=F",
}


def load_asset_catalog(include_excluded: bool = False) -> List[Dict[str, Any]]:
    """Load tracked asset definitions from seed catalog (or DuckDB if seed missing)."""
    records: List[Dict[str, Any]] = []
    if ASSETS_SEED_PATH.exists():
        with open(ASSETS_SEED_PATH, "r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        try:
            conn = duckdb.connect(DEFAULT_DB_PATH, read_only=True)
            df = conn.execute("SELECT * FROM assets ORDER BY category, symbol").df()
            conn.close()
            records = df.to_dict(orient="records")
        except Exception as exc:
            logger.warning(f"Failed loading assets catalog: {exc}")
            return []

    if include_excluded:
        return records
    return [a for a in records if a.get("id") not in DASHBOARD_EXCLUDED_ASSET_IDS]


def load_historical_bars(asset_ids: List[str], limit_per_asset: int = 380) -> Dict[str, pd.DataFrame]:
    """
    Open a short-lived read-only DuckDB connection to fetch recent daily bars
    per asset (~380 trading days, enough for SMA200 + LSTM lookback).
    """
    history_map: Dict[str, pd.DataFrame] = {}
    if not os.path.exists(DEFAULT_DB_PATH):
        return history_map

    try:
        conn = duckdb.connect(DEFAULT_DB_PATH, read_only=True)
        try:
            for aid in asset_ids:
                df = conn.execute(
                    """
                    SELECT trade_date, open, high, low, close, adj_close, volume, daily_return
                    FROM price_data
                    WHERE asset_id = ? AND close IS NOT NULL
                    ORDER BY trade_date DESC
                    LIMIT ?
                    """,
                    [aid, limit_per_asset],
                ).df()
                if not df.empty:
                    df = df.sort_values("trade_date").reset_index(drop=True)
                    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None)
                    history_map[aid] = df
        finally:
            conn.close()
    except Exception as exc:
        logger.warning(f"Could not read DuckDB historical snapshot: {exc}")

    return history_map


def load_macro_context(limit_per_series: int = 120, fetch_live: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load recent shared macro series (VIX, US10Y Yield, DXY Dollar Index, USD/INR, Copper)
    from DuckDB and optionally merge the latest Yahoo Finance daily bars so live scoring
    reflects current macro stress & rate/FX conditions (PDF Section 4).
    """
    macro_map: Dict[str, pd.DataFrame] = {}
    if os.path.exists(DEFAULT_DB_PATH):
        try:
            conn = duckdb.connect(DEFAULT_DB_PATH, read_only=True)
            try:
                for sid in MACRO_SERIES_TICKERS:
                    df = conn.execute(
                        """
                        SELECT trade_date, close, daily_return
                        FROM macro_series
                        WHERE series_id = ? AND close IS NOT NULL
                        ORDER BY trade_date DESC
                        LIMIT ?
                        """,
                        [sid, limit_per_series],
                    ).df()
                    if not df.empty:
                        df = df.sort_values("trade_date").reset_index(drop=True)
                        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
                        macro_map[sid] = df
            finally:
                conn.close()
        except Exception as exc:
            logger.debug(f"Could not read macro_series from DuckDB: {exc}")

    if not fetch_live:
        return macro_map

    import yfinance as yf

    def _fetch_one(sid_ticker):
        sid, ticker = sid_ticker
        try:
            live_df = _normalize_yf_df(yf.Ticker(ticker).history(period="1mo", interval="1d", auto_adjust=False))
            return sid, live_df[["trade_date", "close"]] if not live_df.empty else None
        except Exception:
            return sid, None

    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for sid, ldf in pool.map(_fetch_one, MACRO_SERIES_TICKERS.items()):
                if ldf is None or ldf.empty:
                    continue
                ldf = ldf.copy()
                ldf["trade_date"] = pd.to_datetime(ldf["trade_date"]).dt.normalize()
                if sid in macro_map and not macro_map[sid].empty:
                    comb = pd.concat([macro_map[sid][["trade_date", "close"]], ldf], ignore_index=True)
                    comb = comb.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
                else:
                    comb = ldf.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
                comb["daily_return"] = comb["close"].pct_change() * 100.0
                macro_map[sid] = comb.tail(limit_per_series).reset_index(drop=True)
    except Exception as exc:
        logger.debug(f"Live macro merge skipped: {exc}")

    return macro_map


def _fetch_eodhd_realtime(eodhd_ticker: str, token: str) -> Optional[Dict[str, Any]]:
    """Optional real-time quote upgrade when EODHD_API_TOKEN is present in .env."""
    if not token or not eodhd_ticker:
        return None
    try:
        url = f"https://eodhd.com/api/real-time/{eodhd_ticker}"
        resp = requests.get(url, params={"api_token": token, "fmt": "json"}, timeout=6)
        if resp.status_code != 200:
            return None
        data = resp.json()
        close_val = data.get("close")
        if close_val in (None, "NA"):
            return None
        prev_val = data.get("previousClose")
        return {
            "price": float(close_val),
            "prev_close": float(prev_val) if prev_val not in (None, "NA") else None,
            "open": float(data["open"]) if data.get("open") not in (None, "NA") else float(close_val),
            "high": float(data["high"]) if data.get("high") not in (None, "NA") else float(close_val),
            "low": float(data["low"]) if data.get("low") not in (None, "NA") else float(close_val),
            "volume": int(float(data.get("volume") or 0)),
            "source": "EODHD Real-Time",
        }
    except Exception as exc:
        logger.debug(f"EODHD live fallback for {eodhd_ticker}: {exc}")
        return None


def _fetch_coingecko_realtime(asset_id: str, api_key: str) -> Optional[Dict[str, Any]]:
    """Optional CoinGecko live price + 24h change for crypto when COINGECKO_API_KEY is set."""
    cg_id = COINGECKO_ID_MAP.get(asset_id)
    if not api_key or not cg_id:
        return None
    try:
        headers = {"x-cg-demo-api-key": api_key}
        resp = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": cg_id, "vs_currencies": "usd", "include_24hr_change": "true"},
            headers=headers,
            timeout=6,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json().get(cg_id, {})
        price = payload.get("usd")
        if price is None:
            return None
        return {
            "price": float(price),
            "change_pct_24h": float(payload.get("usd_24h_change", 0.0)),
            "source": "CoinGecko Live",
        }
    except Exception as exc:
        logger.debug(f"CoinGecko live fallback for {asset_id}: {exc}")
        return None


def _normalize_yf_df(df: pd.DataFrame, convert_tz: Optional[Any] = None) -> pd.DataFrame:
    """
    Normalize Yahoo Finance DataFrame into standard lowercase OHLCV + timestamp columns.
    When convert_tz is provided (e.g., IST_TZ for intraday bars), converts timezone-aware
    exchange timestamps into that single target clock before stripping tzinfo so global
    markets compare accurately.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.reset_index().copy()
    dt_col = "Datetime" if "Datetime" in out.columns else ("Date" if "Date" in out.columns else out.columns[0])
    dt_series = pd.to_datetime(out[dt_col])
    if getattr(dt_series.dt, "tz", None) is not None:
        if convert_tz is not None:
            dt_series = dt_series.dt.tz_convert(convert_tz).dt.tz_localize(None)
        else:
            dt_series = dt_series.dt.tz_localize(None)
    elif convert_tz is not None and dt_col == "Datetime":
        # Assume naive Yahoo intraday datetimes are UTC when tzinfo is absent
        dt_series = dt_series.dt.tz_localize(timezone.utc).dt.tz_convert(convert_tz).dt.tz_localize(None)
    out["trade_date"] = dt_series
    out = out.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    if "volume" not in out.columns:
        out["volume"] = 0
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0)
    keep = ["trade_date", "open", "high", "low", "close", "adj_close", "volume"]
    return out[[c for c in keep if c in out.columns]].dropna(subset=["close"]).reset_index(drop=True)


def _merge_historical_and_live(
    hist_df: Optional[pd.DataFrame],
    live_daily_df: pd.DataFrame,
    today_bar: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Combine historical DuckDB daily candles with freshly fetched daily bars
    plus today's live intraday candle so AI models evaluate true live conditions.
    """
    frames = []
    if hist_df is not None and not hist_df.empty:
        h = hist_df.copy()
        h["trade_date"] = pd.to_datetime(h["trade_date"]).dt.normalize()
        frames.append(h[["trade_date", "open", "high", "low", "close", "adj_close", "volume"]])

    if not live_daily_df.empty:
        d = live_daily_df.copy()
        d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.normalize()
        frames.append(d[["trade_date", "open", "high", "low", "close", "adj_close", "volume"]])

    if today_bar is not None:
        t_row = pd.DataFrame([{
            "trade_date": pd.Timestamp(today_bar["date"]).normalize(),
            "open": float(today_bar["open"]),
            "high": float(today_bar["high"]),
            "low": float(today_bar["low"]),
            "close": float(today_bar["close"]),
            "adj_close": float(today_bar["close"]),
            "volume": float(today_bar.get("volume", 0)),
        }])
        frames.append(t_row)

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    merged["daily_return"] = merged["close"].pct_change() * 100.0
    return merged


def fetch_single_asset_live(
    asset: Dict[str, Any],
    hist_df: Optional[pd.DataFrame] = None,
    eodhd_token: Optional[str] = None,
    coingecko_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch live intraday + daily trend data for a single asset and merge with historical DB bars."""
    import yfinance as yf

    asset_id = asset["id"]
    yahoo_ticker = asset.get("yahoo_ticker")
    eodhd_ticker = asset.get("eodhd_ticker")
    eodhd_token = eodhd_token or os.getenv("EODHD_API_TOKEN", "")
    coingecko_key = coingecko_key or os.getenv("COINGECKO_API_KEY", "")

    daily_live = pd.DataFrame()
    intraday_1m = pd.DataFrame()
    intraday_5d = pd.DataFrame()
    raw_1m = pd.DataFrame()
    raw_5d = pd.DataFrame()
    fast_last_px: Optional[float] = None
    fast_prev_close: Optional[float] = None
    feed_source = "Yahoo Finance"

    try:
        if yahoo_ticker:
            tk = yf.Ticker(yahoo_ticker)
            daily_live = _normalize_yf_df(tk.history(period="1y", interval="1d", auto_adjust=False))
            raw_5d = tk.history(period="5d", interval="15m", auto_adjust=False)
            intraday_5d = _normalize_yf_df(raw_5d, convert_tz=IST_TZ)
            raw_1m = tk.history(period="1d", interval="1m", auto_adjust=False)
            if raw_1m is None or raw_1m.empty:
                raw_1m = tk.history(period="1d", interval="5m", auto_adjust=False)
            intraday_1m = _normalize_yf_df(raw_1m, convert_tz=IST_TZ)
            try:
                fi = getattr(tk, "fast_info", None)
                if fi is not None:
                    lp = fi.get("last_price") if isinstance(fi, dict) else getattr(fi, "last_price", None)
                    pc = fi.get("previous_close") if isinstance(fi, dict) else getattr(fi, "previous_close", None)
                    if lp is not None and pd.notnull(lp) and float(lp) > 0:
                        fast_last_px = float(lp)
                    if pc is not None and pd.notnull(pc) and float(pc) > 0:
                        fast_prev_close = float(pc)
            except Exception:
                pass
    except Exception as exc:
        logger.warning(f"Yahoo Finance error for {asset_id} ({yahoo_ticker}): {exc}")

    if eodhd_token and (daily_live.empty or len(daily_live) < 15) and eodhd_ticker:
        try:
            start_str = (datetime.now() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
            eod_res = requests.get(
                f"https://eodhd.com/api/eod/{eodhd_ticker}",
                params={"api_token": eodhd_token, "from": start_str, "fmt": "json"},
                timeout=10,
            )
            if eod_res.status_code == 200 and isinstance(eod_res.json(), list) and eod_res.json():
                eod_df = pd.DataFrame(eod_res.json()).rename(columns={
                    "date": "Date", "open": "Open", "high": "High",
                    "low": "Low", "close": "Close", "adjusted_close": "Adj Close", "volume": "Volume",
                })
                daily_live = _normalize_yf_df(eod_df)
                feed_source = "EODHD"
        except Exception as exc:
            logger.debug(f"EODHD EOD fallback error for {eodhd_ticker}: {exc}")

    # Optional paid/live upgrades if user configured keys in .env
    eodhd_quote = _fetch_eodhd_realtime(eodhd_ticker, eodhd_token) if eodhd_token else None
    cg_quote = _fetch_coingecko_realtime(asset_id, coingecko_key) if (coingecko_key and asset.get("category") == "CRYPTO") else None

    if daily_live.empty and (hist_df is None or hist_df.empty) and intraday_5d.empty:
        return {"asset_id": asset_id, "error": f"No market data available for {yahoo_ticker}"}

    # Determine latest price, previous close, and today's live candle (timestamps in IST)
    now_ist = datetime.now(IST_TZ).replace(tzinfo=None)
    live_price: Optional[float] = None
    prev_close: Optional[float] = None
    day_open: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None
    day_vol: float = 0.0
    last_bar_time: Optional[datetime] = None
    exchange_bar_date: Optional[Any] = None

    if not intraday_1m.empty:
        live_price = float(intraday_1m["close"].iloc[-1])
        day_open = float(intraday_1m["open"].iloc[0])
        day_high = float(intraday_1m["high"].max())
        day_low = float(intraday_1m["low"].min())
        day_vol = float(intraday_1m["volume"].sum())
        last_bar_time = pd.Timestamp(intraday_1m["trade_date"].iloc[-1]).to_pydatetime()
        raw_ts = pd.Timestamp(raw_1m.index[-1])
        exchange_bar_date = (raw_ts.tz_localize(None) if raw_ts.tzinfo is not None else raw_ts).date()
        # Upgrade to Yahoo fast_info live tick when it reflects fresher intraday movement
        if fast_last_px is not None:
            if abs(fast_last_px - live_price) / max(live_price, 1e-9) > 1e-6:
                live_price = fast_last_px
                day_high = max(day_high, live_price)
                day_low = min(day_low, live_price)
                if last_bar_time.date() == now_ist.date() and (now_ist - last_bar_time).total_seconds() <= 1800:
                    last_bar_time = now_ist
        if not daily_live.empty:
            same_day = daily_live[
                pd.to_datetime(daily_live["trade_date"]).dt.normalize() == pd.Timestamp(exchange_bar_date)
            ]
            if not same_day.empty:
                day_vol = max(day_vol, float(same_day["volume"].iloc[-1]))
    elif not intraday_5d.empty:
        live_price = fast_last_px if fast_last_px is not None else float(intraday_5d["close"].iloc[-1])
        day_open = float(intraday_5d["open"].iloc[-1])
        day_high = float(intraday_5d["high"].iloc[-1])
        day_low = float(intraday_5d["low"].iloc[-1])
        day_vol = float(intraday_5d["volume"].iloc[-1])
        last_bar_time = pd.Timestamp(intraday_5d["trade_date"].iloc[-1]).to_pydatetime()
        raw_ts = pd.Timestamp(raw_5d.index[-1])
        exchange_bar_date = (raw_ts.tz_localize(None) if raw_ts.tzinfo is not None else raw_ts).date()
    elif not daily_live.empty:
        live_price = fast_last_px if fast_last_px is not None else float(daily_live["close"].iloc[-1])
        day_open = float(daily_live["open"].iloc[-1])
        day_high = float(daily_live["high"].iloc[-1])
        day_low = float(daily_live["low"].iloc[-1])
        day_vol = float(daily_live["volume"].iloc[-1])
        last_bar_time = pd.Timestamp(daily_live["trade_date"].iloc[-1]).to_pydatetime()
        exchange_bar_date = last_bar_time.date()

    # Override quote if premium real-time API returned fresher price
    if cg_quote:
        live_price = cg_quote["price"]
        feed_source = cg_quote["source"]
        last_bar_time = now_ist
        exchange_bar_date = exchange_bar_date or now_ist.date()
        if day_high is not None:
            day_high = max(day_high, live_price)
        if day_low is not None:
            day_low = min(day_low, live_price)
    elif eodhd_quote:
        live_price = eodhd_quote["price"]
        prev_close = eodhd_quote.get("prev_close") or prev_close
        day_open = eodhd_quote.get("open") or day_open
        day_high = eodhd_quote.get("high") or day_high
        day_low = eodhd_quote.get("low") or day_low
        feed_source = eodhd_quote["source"]
        last_bar_time = now_ist
        exchange_bar_date = exchange_bar_date or now_ist.date()

    # Previous close (strictly prior trading day before latest bar date)
    ref_daily = daily_live if not daily_live.empty else hist_df
    if prev_close is None and fast_prev_close is not None and (ref_daily is None or ref_daily.empty):
        prev_close = fast_prev_close
    if prev_close is None and ref_daily is not None and not ref_daily.empty:
        ref_date = exchange_bar_date or (last_bar_time.date() if last_bar_time else now_ist.date())
        today_norm = pd.Timestamp(ref_date).normalize()
        prior_rows = ref_daily[pd.to_datetime(ref_daily["trade_date"]).dt.normalize() < today_norm]
        if not prior_rows.empty:
            prev_close = float(prior_rows["close"].iloc[-1])
        elif fast_prev_close is not None:
            prev_close = fast_prev_close
        elif len(ref_daily) >= 2:
            prev_close = float(ref_daily["close"].iloc[-2])
        else:
            prev_close = float(ref_daily["close"].iloc[-1])

    if live_price is None:
        return {"asset_id": asset_id, "error": f"Could not resolve live price for {asset_id}"}

    prev_close = prev_close if (prev_close and prev_close > 0) else live_price
    change_abs = live_price - prev_close
    change_pct = (change_abs / prev_close) * 100.0 if prev_close else 0.0

    today_bar = {
        "date": exchange_bar_date or (last_bar_time.date() if last_bar_time else now_ist.date()),
        "open": day_open if day_open is not None else live_price,
        "high": day_high if day_high is not None else live_price,
        "low": day_low if day_low is not None else live_price,
        "close": live_price,
        "volume": day_vol,
    }

    merged_df = _merge_historical_and_live(hist_df, daily_live, today_bar)

    return {
        "asset_id": asset_id,
        "symbol": asset.get("symbol", asset_id),
        "name": asset.get("name", asset_id),
        "category": asset.get("category", "INDEX"),
        "country": asset.get("country", "Global"),
        "exchange": asset.get("exchange", ""),
        "currency": asset.get("currency", "USD"),
        "yahoo_ticker": yahoo_ticker,
        "current_price": round(float(live_price), 2),
        "prev_close": round(float(prev_close), 2),
        "change_abs": round(float(change_abs), 2),
        "change_pct": round(float(change_pct), 2),
        "day_high": round(float(today_bar["high"]), 2),
        "day_low": round(float(today_bar["low"]), 2),
        "feed_source": feed_source,
        "last_bar_time": last_bar_time.strftime("%Y-%m-%d %H:%M") if last_bar_time else now_ist.strftime("%Y-%m-%d %H:%M"),
        "fetched_at": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
        "merged_df": merged_df,
        "intraday_df": intraday_1m if not intraday_1m.empty else intraday_5d,
        "intraday_5d_df": intraday_5d,
    }


def fetch_all_live_markets(max_workers: int = 8) -> List[Dict[str, Any]]:
    """
    Fetch historical DuckDB tail + parallel live market feeds across all tracked assets
    alongside shared macro regime signals (VIX, US 10Y, DXY, USD/INR, Copper).
    """
    catalog = load_asset_catalog()
    hist_map = load_historical_bars([a["id"] for a in catalog], limit_per_asset=380)
    macro_context = load_macro_context(limit_per_series=120, fetch_live=True)

    eodhd_token = os.getenv("EODHD_API_TOKEN", "")
    coingecko_key = os.getenv("COINGECKO_API_KEY", "")

    def _worker(asset: Dict[str, Any]) -> Dict[str, Any]:
        snap = fetch_single_asset_live(
            asset=asset,
            hist_df=hist_map.get(asset["id"]),
            eodhd_token=eodhd_token,
            coingecko_key=coingecko_key,
        )
        if "error" not in snap:
            snap["macro_context"] = macro_context
        return snap

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_worker, catalog))

    return results
