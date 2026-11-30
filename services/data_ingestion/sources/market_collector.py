import os
import logging
from typing import Optional
from datetime import datetime
import pandas as pd
import requests

from .base import BaseDataConnector

logger = logging.getLogger("finsight.collector.market")

class MarketDataCollector(BaseDataConnector):
    """
    Multi-source market data connector:
    - Primary Bootstrap: yfinance (handles 30+ yrs for S&P 500, Dow, Nikkei, Gold, Oil)
    - Production Feed: EODHD REST API (if EODHD_API_TOKEN is set)
    - Fallback: Stooq direct CSV endpoint
    """

    def __init__(self, eodhd_token: Optional[str] = None):
        self.eodhd_token = eodhd_token or os.getenv("EODHD_API_TOKEN")

    def fetch_historical(
        self, 
        symbol: str, 
        start_date: Optional[str] = "1990-01-01", 
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Fetch historical daily OHLCV for any asset.
        `symbol` can be a Yahoo ticker (e.g. ^NSEI, ^GSPC, CL=F, BTC-USD)
        or EODHD ticker (NSEI.INDX).
        """
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")

        # 1. If EODHD token is provided and format is recognized
        if self.eodhd_token and "." in symbol and not symbol.startswith("^"):
            df = self._fetch_from_eodhd(symbol, start_date, end_date)
            if df is not None and not df.empty:
                return df

        # 2. Try yfinance
        df = self._fetch_from_yfinance(symbol, start_date, end_date)
        if df is not None and not df.empty:
            return df

        # 3. Fallback to Stooq if applicable
        df = self._fetch_from_stooq(symbol, start_date, end_date)
        if df is not None and not df.empty:
            return df

        logger.warning(f"Failed to fetch market data for {symbol} across all providers.")
        return pd.DataFrame()

    def _fetch_from_yfinance(self, ticker: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        try:
            import yfinance as yf
            logger.info(f"Fetching {ticker} from yfinance ({start_date} to {end_date})...")
            # Auto-adjust for splits and dividends
            t = yf.Ticker(ticker)
            df = t.history(start=start_date, end=end_date, auto_adjust=False)
            if df.empty:
                return None

            df = df.reset_index()
            # Handle timezone if present
            if 'Date' in df.columns and hasattr(df['Date'].dtype, 'tz') and df['Date'].dtype.tz is not None:
                df['Date'] = df['Date'].dt.tz_localize(None)

            return df
        except Exception as e:
            logger.error(f"yfinance fetch error for {ticker}: {e}")
            return None

    def _fetch_from_eodhd(self, ticker: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        try:
            url = f"https://eodhd.com/api/eod/{ticker}"
            params = {
                "api_token": self.eodhd_token,
                "from": start_date,
                "to": end_date,
                "fmt": "json"
            }
            res = requests.get(url, params=params, timeout=15)
            if res.status_code == 200:
                data = res.json()
                if isinstance(data, list) and len(data) > 0:
                    df = pd.DataFrame(data)
                    df = df.rename(columns={
                        "date": "Date",
                        "adjusted_close": "Adj Close",
                        "close": "Close",
                        "open": "Open",
                        "high": "High",
                        "low": "Low",
                        "volume": "Volume"
                    })
                    return df
            return None
        except Exception as e:
            logger.error(f"EODHD fetch error for {ticker}: {e}")
            return None

    def _fetch_from_stooq(self, ticker: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        try:
            clean_ticker = ticker.lower().replace("^", "")
            url = f"https://stooq.com/q/d/l/?s={clean_ticker}&i=d"
            res = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            if res.status_code == 200 and "Date,Open,High,Low,Close" in res.text:
                from io import StringIO
                df = pd.read_csv(StringIO(res.text))
                df['Date'] = pd.to_datetime(df['Date'])
                df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
                return df
            return None
        except Exception as e:
            logger.error(f"Stooq fallback error for {ticker}: {e}")
            return None
