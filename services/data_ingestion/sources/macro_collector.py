import os
import logging
from typing import Optional, Dict
import requests
import pandas as pd

from .base import BaseDataConnector

logger = logging.getLogger("finsight.collector.macro")

class MacroDataCollector(BaseDataConnector):
    """
    Macroeconomic collector:
    - World Bank Open API (Free, no key required for India, China, Japan, USA, etc.)
    - St. Louis FRED API (If FRED_API_KEY is available)
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred_api_key = fred_api_key or os.getenv("FRED_API_KEY")

    def fetch_historical(
        self, 
        symbol: str, 
        start_date: Optional[str] = "1990", 
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Fetch macroeconomic indicator."""
        if ":" in symbol:
            country, indicator = symbol.split(":", 1)
            return self.fetch_worldbank_indicator(country, indicator, start_year=start_date[:4])
        elif self.fred_api_key:
            return self.fetch_fred_series(symbol, start_date)
        return pd.DataFrame()

    def fetch_worldbank_indicator(
        self, 
        country_code: str, 
        indicator: str = "NY.GDP.MKTP.KD.ZG", # Default: GDP growth (annual %)
        start_year: str = "1990",
        end_year: str = "2026"
    ) -> pd.DataFrame:
        """
        Fetch from World Bank V2 REST API.
        Indicators:
        - NY.GDP.MKTP.KD.ZG : GDP growth (annual %)
        - FP.CPI.TOTL.ZG    : Inflation, consumer prices (annual %)
        - SL.UEM.TOTL.ZS    : Unemployment (% of labor force)
        """
        try:
            url = f"https://api.worldbank.org/v2/country/{country_code}/indicator/{indicator}"
            params = {
                "format": "json",
                "date": f"{start_year}:{end_year}",
                "per_page": 100
            }
            res = requests.get(url, params=params, timeout=15)
            if res.status_code == 200:
                data = res.json()
                if len(data) > 1 and isinstance(data[1], list):
                    records = []
                    for item in data[1]:
                        if item.get("value") is not None:
                            records.append({
                                "year": int(item["date"]),
                                "date": f"{item['date']}-12-31",
                                "value": float(item["value"]),
                                "indicator": item["indicator"]["value"],
                                "country": country_code
                            })
                    df = pd.DataFrame(records).sort_values("year")
                    return df
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"World Bank API fetch error ({country_code}:{indicator}): {e}")
            return pd.DataFrame()

    def fetch_fred_series(self, series_id: str, start_date: str = "1990-01-01") -> pd.DataFrame:
        """Fetch observation series from FRED API."""
        if not self.fred_api_key:
            logger.warning("No FRED_API_KEY configured.")
            return pd.DataFrame()

        try:
            url = "https://api.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": self.fred_api_key,
                "file_type": "json",
                "observation_start": start_date
            }
            res = requests.get(url, params=params, timeout=15)
            if res.status_code == 200:
                obs = res.json().get("observations", [])
                records = []
                for o in obs:
                    if o["value"] != ".":
                        records.append({
                            "date": o["date"],
                            "value": float(o["value"])
                        })
                return pd.DataFrame(records)
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"FRED API fetch error ({series_id}): {e}")
            return pd.DataFrame()
