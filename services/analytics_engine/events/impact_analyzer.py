import logging
from typing import Dict, Any, Optional, List
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

logger = logging.getLogger("finsight.analytics.events")

class EventImpactAnalyzer:
    """
    Computes rigorous event impact metrics as required by Slides 4 & 5:
    - Pre-event trend (30d, 90d returns)
    - Peak-to-trough decline (%)
    - Recovery time in days
    - Volatility spike ratio (during vs before)
    - 1-Year recovery return from trough
    - Cross-country comparative summary
    """

    @staticmethod
    def analyze_event_impact(
        event: Dict[str, Any], 
        price_df: pd.DataFrame, 
        asset_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze the impact of a specific event on an asset.
        price_df must contain ['trade_date', 'close', 'daily_return'].
        """
        if price_df.empty or len(price_df) < 30:
            return None

        df = price_df.copy()
        df['trade_date'] = pd.to_datetime(df['trade_date']).dt.date
        df = df.sort_values('trade_date').reset_index(drop=True)

        start_date = pd.to_datetime(event['start_date']).date()
        
        # End window for crash analysis (up to 180 days after event start or event end_date)
        if event.get('end_date'):
            crash_end_date = pd.to_datetime(event['end_date']).date()
        else:
            crash_end_date = start_date + timedelta(days=180)

        # 1. Pre-event data window (90 days before start)
        pre_90_date = start_date - timedelta(days=90)
        pre_30_date = start_date - timedelta(days=30)

        pre_df = df[(df['trade_date'] >= pre_90_date) & (df['trade_date'] <= start_date)]
        if pre_df.empty:
            # Asset may not have existed during this historical event
            return None

        # Pre-event returns
        price_at_start = pre_df.iloc[-1]['close']
        
        pre_30_slice = pre_df[pre_df['trade_date'] >= pre_30_date]
        if not pre_30_slice.empty:
            pre_30_start_price = pre_30_slice.iloc[0]['close']
            pre_event_return_30d = float((price_at_start - pre_30_start_price) / pre_30_start_price * 100.0)
        else:
            pre_event_return_30d = 0.0

        pre_90_start_price = pre_df.iloc[0]['close']
        pre_event_return_90d = float((price_at_start - pre_90_start_price) / pre_90_start_price * 100.0)

        # Volatility before (annualized std of daily returns)
        daily_rets_before = pre_df['daily_return'].dropna()
        vol_before = float(daily_rets_before.std() * np.sqrt(252)) if len(daily_rets_before) > 5 else 0.0

        # 2. Event window (Crash and Trough search)
        # Search from 15 days before start (to capture immediate pre-crash peak) up to crash_end_date
        peak_search_start = start_date - timedelta(days=15)
        event_df = df[(df['trade_date'] >= peak_search_start) & (df['trade_date'] <= crash_end_date)]
        if event_df.empty or len(event_df) < 5:
            return None

        # Peak price
        peak_idx = event_df['close'].idxmax()
        peak_row = event_df.loc[peak_idx]
        peak_price = float(peak_row['close'])
        peak_date = peak_row['trade_date']

        # Trough price (must occur on or after peak date)
        trough_search_df = event_df[event_df['trade_date'] >= peak_date]
        if trough_search_df.empty:
            trough_search_df = event_df

        trough_idx = trough_search_df['close'].idxmin()
        trough_row = trough_search_df.loc[trough_idx]
        trough_price = float(trough_row['close'])
        trough_date = trough_row['trade_date']

        # Peak-to-trough drawdown (%)
        if peak_price > 0:
            max_drawdown_pct = float((trough_price - peak_price) / peak_price * 100.0)
        else:
            max_drawdown_pct = 0.0

        # Volatility during crash (peak to trough or full event window)
        crash_window_df = event_df[(event_df['trade_date'] >= peak_date) & (event_df['trade_date'] <= trough_date)]
        if len(crash_window_df) >= 3:
            daily_rets_during = crash_window_df['daily_return'].dropna()
        else:
            daily_rets_during = event_df['daily_return'].dropna()

        vol_during = float(daily_rets_during.std() * np.sqrt(252)) if len(daily_rets_during) > 2 else vol_before
        vol_spike_ratio = float(vol_during / vol_before) if vol_before > 0 else 1.0

        # 3. Recovery Days (From trough date to date price crossed above peak_price)
        post_trough_df = df[df['trade_date'] > trough_date]
        recovery_days = None
        recovered_slice = post_trough_df[post_trough_df['close'] >= peak_price]
        if not recovered_slice.empty:
            recovery_date = recovered_slice.iloc[0]['trade_date']
            recovery_days = int((recovery_date - trough_date).days)

        # 4. 1-Year Forward Return from Trough
        one_year_after_trough = trough_date + timedelta(days=365)
        post_1y_slice = post_trough_df[post_trough_df['trade_date'] <= one_year_after_trough]
        post_event_return_1y = None
        if not post_1y_slice.empty and len(post_1y_slice) > 50:
            price_1y = float(post_1y_slice.iloc[-1]['close'])
            post_event_return_1y = float((price_1y - trough_price) / trough_price * 100.0)

        metric_id = f"impact_{event['id']}_{asset_id}"

        return {
            "id": metric_id,
            "event_id": event["id"],
            "asset_id": asset_id,
            "pre_event_return_30d": round(pre_event_return_30d, 2),
            "pre_event_return_90d": round(pre_event_return_90d, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "peak_date": str(peak_date),
            "trough_date": str(trough_date),
            "recovery_days": recovery_days,
            "volatility_before": round(vol_before * 100, 2),
            "volatility_during": round(vol_during * 100, 2),
            "volatility_spike_ratio": round(vol_spike_ratio, 2),
            "post_event_return_1y": round(post_event_return_1y, 2) if post_event_return_1y is not None else None
        }

    @staticmethod
    def generate_cross_country_comparison(impact_df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivots or aggregates event impact metrics across countries for executive comparison.
        """
        if impact_df.empty:
            return pd.DataFrame()

        summary_cols = [
            'event_name', 'asset_symbol', 'asset_name', 'asset_country',
            'max_drawdown_pct', 'recovery_days', 'post_event_return_1y',
            'volatility_during', 'volatility_spike_ratio'
        ]
        available_cols = [c for c in summary_cols if c in impact_df.columns]
        return impact_df[available_cols].sort_values('max_drawdown_pct')
