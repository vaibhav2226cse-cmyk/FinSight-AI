"""
30-Year Historical Candle Bar Knowledge Engine.

Ingests and analyzes all daily OHLCV candle bars (~164K+ bars spanning 1950-2026 across 21 global
stock indexes, commodities, and cryptocurrencies), plus cataloged historical crises and event impact
metrics stored in DuckDB. Produces a cached structured & natural-language knowledge base for the
AI Trading & Markets Chatbot (Page 2).
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.data_ingestion.storage.db import DEFAULT_DB_PATH, StorageEngine

logger = logging.getLogger("finsight.copilot.candle_knowledge")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_KNOWLEDGE_CACHE_PATH = str(
    PROJECT_ROOT / "services" / "ml_engine" / "artifacts" / "copilot_30y_knowledge.json"
)


def _safe_float(val: Any, digits: int = 2) -> Optional[float]:
    """Convert numeric value to rounded Python float, returning None for NaN/inf."""
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _safe_pct_return(start_px: Any, end_px: Any) -> Optional[float]:
    """Compute safe percentage return when start_px > 0."""
    try:
        s = float(start_px)
        e = float(end_px)
        if s <= 0.0 or math.isnan(s) or math.isnan(e):
            return None
        return round((e / s - 1.0) * 100.0, 2)
    except (TypeError, ValueError):
        return None


def _trailing_return(df: pd.DataFrame, years: int) -> Optional[float]:
    """Compute trailing return over N calendar years from the latest candle date."""
    if df.empty or len(df) < 2:
        return None
    last_dt = pd.Timestamp(df["trade_date"].iloc[-1])
    last_px = float(df["close"].iloc[-1])
    cutoff = last_dt - pd.DateOffset(years=years)
    # Require history extending reasonably close to cutoff (within 45 calendar days)
    min_dt = pd.Timestamp(df["trade_date"].iloc[0])
    if min_dt > cutoff + pd.Timedelta(days=45):
        return None
    sub = df[df["trade_date"] >= cutoff]
    if sub.empty:
        return None
    return _safe_pct_return(sub["close"].iloc[0], last_px)


def _cooldown_signal_indices(mask: pd.Series, min_gap: int = 5) -> List[int]:
    """Pick trigger bar indices separated by at least `min_gap` bars to avoid cluster double-counting."""
    selected: List[int] = []
    last_idx = -min_gap - 1
    for i, flag in enumerate(mask.fillna(False).tolist()):
        if flag and (i - last_idx >= min_gap):
            selected.append(i)
            last_idx = i
    return selected


def open_read_connection(db_path: str) -> duckdb.DuckDBPyConnection:
    """
    Open a short-lived DuckDB read connection safely.
    Prefers read_only=True (allows concurrent access across processes), and falls back to
    read_only=False only if the same process already holds a read_write DuckDB connection.
    """
    try:
        return duckdb.connect(db_path, read_only=True)
    except duckdb.ConnectionException:
        return duckdb.connect(db_path, read_only=False)


class CandleKnowledgeEngine:
    """
    Processes and queries multi-decade DuckDB candle history across all tracked markets.
    Supports both short-lived read-only DuckDB connections (safe alongside running daemons
    on Windows) and injected StorageEngine instances (for tests / API server).
    """

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        storage: Optional[StorageEngine] = None,
        cache_path: str = DEFAULT_KNOWLEDGE_CACHE_PATH,
    ):
        self.db_path = db_path
        self.storage = storage
        self.cache_path = cache_path
        self._knowledge: Optional[Dict[str, Any]] = None

    def _run_read_df(self, sql: str, params: Optional[List[Any]] = None) -> pd.DataFrame:
        """Execute a read query cleanly via injected storage or short-lived read connection."""
        params = params or []
        if self.storage is not None:
            return self.storage.conn.execute(sql, params).df()
        if not os.path.exists(self.db_path):
            return pd.DataFrame()
        conn = open_read_connection(self.db_path)
        try:
            return conn.execute(sql, params).df()
        finally:
            conn.close()

    def get_knowledge(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Return cached or freshly built 30-year candle knowledge base."""
        if self._knowledge is not None and not force_rebuild:
            return self._knowledge

        if not force_rebuild and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self._knowledge = json.load(f)
                return self._knowledge
            except Exception as exc:
                logger.warning(f"Failed loading cached 30Y knowledge JSON, rebuilding: {exc}")

        return self.build_and_save_knowledge_index()

    def build_and_save_knowledge_index(self) -> Dict[str, Any]:
        """Compute full 30-year statistics from DuckDB price_data and save JSON cache to disk."""
        assets_df = self._run_read_df("SELECT * FROM assets ORDER BY category, symbol")
        events_df = self._run_read_df("SELECT * FROM historical_events ORDER BY start_date ASC")
        impacts_df = self._run_read_df(
            """
            SELECT m.*, a.symbol as asset_symbol, a.name as asset_name,
                   a.category as asset_category, e.name as event_name,
                   e.start_date as event_start_date, e.category as event_category,
                   e.severity as event_severity
            FROM event_impact_metrics m
            JOIN assets a ON m.asset_id = a.id
            JOIN historical_events e ON m.event_id = e.id
            ORDER BY e.start_date ASC, m.max_drawdown_pct ASC
            """
        )

        asset_profiles: Dict[str, Dict[str, Any]] = {}
        returns_wide: Dict[str, pd.Series] = {}
        total_bars = 0
        min_global_date: Optional[str] = None
        max_global_date: Optional[str] = None

        for _, asset_row in assets_df.iterrows():
            aid = str(asset_row["id"])
            px_df = self._run_read_df(
                """
                SELECT trade_date, open, high, low, close, adj_close, volume, daily_return
                FROM price_data
                WHERE asset_id = ? AND close IS NOT NULL
                ORDER BY trade_date ASC
                """,
                [aid],
            )
            if px_df.empty:
                continue

            px_df = px_df.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
            px_df["trade_date"] = pd.to_datetime(px_df["trade_date"])
            if "daily_return" not in px_df.columns or px_df["daily_return"].isna().all():
                px_df["daily_return"] = px_df["close"].pct_change() * 100.0
            else:
                computed_ret = px_df["close"].pct_change() * 100.0
                px_df["daily_return"] = px_df["daily_return"].fillna(computed_ret)

            bars = len(px_df)
            total_bars += bars
            min_d = str(px_df["trade_date"].iloc[0].date())
            max_d = str(px_df["trade_date"].iloc[-1].date())
            if min_global_date is None or min_d < min_global_date:
                min_global_date = min_d
            if max_global_date is None or max_d > max_global_date:
                max_global_date = max_d

            profile = self._analyze_single_asset_history(asset_row.to_dict(), px_df)
            asset_profiles[aid] = profile

            if bars >= 100:
                ret_series = pd.Series(
                    px_df["daily_return"].values,
                    index=pd.to_datetime(px_df["trade_date"]).dt.normalize(),
                    name=aid,
                ).dropna()
                returns_wide[aid] = ret_series

        # Cross-asset correlation matrix
        corr_matrix_dict: Dict[str, Dict[str, float]] = {}
        if len(returns_wide) >= 2:
            aligned_df = pd.DataFrame(returns_wide)
            corr_df = aligned_df.corr(min_periods=120)
            for aid in corr_df.index:
                row_corrs: Dict[str, float] = {}
                for other_id in corr_df.columns:
                    val = _safe_float(corr_df.loc[aid, other_id], 3)
                    if val is not None:
                        row_corrs[other_id] = val
                corr_matrix_dict[aid] = row_corrs

        # All historical crises summary
        crises_summary = self._build_crises_summary(events_df, impacts_df)

        knowledge = {
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "total_assets": len(assets_df),
                "assets_with_history": len(asset_profiles),
                "total_candle_bars": total_bars,
                "min_date": min_global_date or "N/A",
                "max_date": max_global_date or "N/A",
                "total_crises": len(crises_summary),
            },
            "assets": asset_profiles,
            "correlations": corr_matrix_dict,
            "crises": crises_summary,
        }

        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, indent=2)

        self._knowledge = knowledge
        logger.info(
            f"Built 30Y candle knowledge index: {total_bars:,} bars across "
            f"{len(asset_profiles)} assets ({min_global_date} to {max_global_date})"
        )
        return knowledge

    def _analyze_single_asset_history(
        self, asset_meta: Dict[str, Any], df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Compute multi-decade stats, annual returns, seasonality, and indicator backtests."""
        bars = len(df)
        min_dt = pd.Timestamp(df["trade_date"].iloc[0])
        max_dt = pd.Timestamp(df["trade_date"].iloc[-1])
        years_span = max(0.01, (max_dt - min_dt).days / 365.25)

        first_close = float(df["close"].iloc[0])
        latest_close = float(df["close"].iloc[-1])
        total_ret_pct = _safe_pct_return(first_close, latest_close)

        cagr_pct = None
        if years_span >= 0.5 and first_close > 0 and latest_close > 0:
            cagr_pct = _safe_float(((latest_close / first_close) ** (1.0 / years_span) - 1.0) * 100.0, 2)

        # Price extremes
        high_series = df["high"].fillna(df["close"]) if "high" in df.columns else df["close"]
        low_series = df["low"].fillna(df["close"]) if "low" in df.columns else df["close"]
        ath_idx = high_series.idxmax()
        atl_idx = low_series.idxmin()
        ath_price = float(high_series.loc[ath_idx])
        atl_price = float(low_series.loc[atl_idx])
        pct_from_ath = _safe_float((latest_close / ath_price - 1.0) * 100.0, 2) if ath_price > 0 else None

        clean_rets = df["daily_return"].dropna()
        best_day_pct = None
        best_day_date = None
        worst_day_pct = None
        worst_day_date = None
        pos_days_pct = None
        if not clean_rets.empty:
            b_idx = clean_rets.idxmax()
            w_idx = clean_rets.idxmin()
            best_day_pct = _safe_float(clean_rets.loc[b_idx], 2)
            best_day_date = str(pd.Timestamp(df.loc[b_idx, "trade_date"]).date())
            worst_day_pct = _safe_float(clean_rets.loc[w_idx], 2)
            worst_day_date = str(pd.Timestamp(df.loc[w_idx, "trade_date"]).date())
            pos_days_pct = _safe_float((clean_rets > 0).mean() * 100.0, 1)

        # Risk profile indexed by trade_date for true peak/trough dates
        # Filter positive closes for drawdown series (handles 2020 negative WTI oil outlier safely)
        pos_df = df[df["close"] > 0].copy()
        risk_summary: Dict[str, Any] = {}
        if len(pos_df) >= 10:
            px_by_date = pd.Series(
                pos_df["close"].values,
                index=pos_df["trade_date"].dt.strftime("%Y-%m-%d"),
            )
            ret_by_date = pd.Series(
                pos_df["daily_return"].values,
                index=pos_df["trade_date"].dt.strftime("%Y-%m-%d"),
            )
            rp = RiskMetricsEngine.comprehensive_risk_profile(px_by_date, ret_by_date)
            ann_vol = _safe_float(clean_rets.std() * np.sqrt(252), 2) if len(clean_rets) > 2 else None
            risk_summary = {
                "max_drawdown_pct": _safe_float(rp["max_drawdown"]["max_drawdown_pct"], 2),
                "mdd_peak_date": rp["max_drawdown"]["peak_date"],
                "mdd_trough_date": rp["max_drawdown"]["trough_date"],
                "annualized_vol_pct": ann_vol,
                "sharpe_ratio": _safe_float(rp["risk_adjusted_ratios"]["sharpe_ratio"], 2),
                "sortino_ratio": _safe_float(rp["risk_adjusted_ratios"]["sortino_ratio"], 2),
                "var_95_daily_pct": _safe_float(rp["value_at_risk"]["historical_var_95"], 2),
                "cvar_95_daily_pct": _safe_float(rp["conditional_var_expected_shortfall"]["cvar_95"], 2),
            }

        # Trailing horizons + YTD
        ytd_year = max_dt.year
        ytd_slice = df[df["trade_date"].dt.year == ytd_year]
        prev_year_slice = df[df["trade_date"].dt.year < ytd_year]
        ytd_base = (
            float(prev_year_slice["close"].iloc[-1])
            if not prev_year_slice.empty
            else (float(ytd_slice["close"].iloc[0]) if not ytd_slice.empty else latest_close)
        )
        ytd_ret_pct = _safe_pct_return(ytd_base, latest_close) if not ytd_slice.empty else None

        # Annual calendar returns & intra-year max drawdowns
        annual_returns: Dict[str, Dict[str, Any]] = {}
        if bars >= 10:
            df_years = df.copy()
            df_years["year"] = df_years["trade_date"].dt.year
            prev_year_close: Optional[float] = None
            for yr, grp in df_years.groupby("year"):
                yr_start = prev_year_close if (prev_year_close and prev_year_close > 0) else float(grp["close"].iloc[0])
                yr_end = float(grp["close"].iloc[-1])
                yr_ret = _safe_pct_return(yr_start, yr_end)
                pos_grp = grp[grp["close"] > 0]
                yr_mdd = (
                    _safe_float(RiskMetricsEngine.max_drawdown(pos_grp["close"])["max_drawdown_pct"], 2)
                    if len(pos_grp) >= 2
                    else 0.0
                )
                yr_rets_clean = grp["daily_return"].dropna()
                yr_vol = _safe_float(yr_rets_clean.std() * np.sqrt(252), 2) if len(yr_rets_clean) > 5 else None
                annual_returns[str(yr)] = {
                    "bars": int(len(grp)),
                    "start_close": _safe_float(float(grp["close"].iloc[0]), 2),
                    "end_close": _safe_float(yr_end, 2),
                    "high": _safe_float(float(grp["high"].max()) if "high" in grp.columns else yr_end, 2),
                    "low": _safe_float(float(grp["low"].min()) if "low" in grp.columns else yr_end, 2),
                    "return_pct": yr_ret,
                    "max_drawdown_pct": yr_mdd,
                    "volatility_pct": yr_vol,
                }
                if yr_end > 0:
                    prev_year_close = yr_end

        valid_years = [(yr, d["return_pct"]) for yr, d in annual_returns.items() if d.get("return_pct") is not None and d["bars"] >= 20]
        best_year = max(valid_years, key=lambda x: x[1]) if valid_years else None
        worst_year = min(valid_years, key=lambda x: x[1]) if valid_years else None

        # Monthly seasonality across all history
        monthly_seasonality: Dict[str, Dict[str, Any]] = {}
        if bars >= 120:
            df_m = df[df["close"] > 0].copy()
            df_m["ym"] = df_m["trade_date"].dt.to_period("M")
            m_closes = df_m.groupby("ym")["close"].last()
            m_rets = (m_closes.pct_change() * 100.0).dropna()
            month_names = {
                1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
            }
            for m_num in range(1, 13):
                vals = m_rets[m_rets.index.month == m_num]
                if len(vals) >= 2:
                    monthly_seasonality[month_names[m_num]] = {
                        "avg_return_pct": _safe_float(vals.mean(), 2),
                        "win_rate_pct": _safe_float((vals > 0).mean() * 100.0, 1),
                        "months_counted": int(len(vals)),
                    }

        # Historical technical signal empirical backtest (RSI oversold/overbought + Golden/Death Cross)
        signal_backtest = self._compute_historical_signal_backtest(df)

        return {
            "asset_id": asset_meta["id"],
            "symbol": asset_meta["symbol"],
            "name": asset_meta["name"],
            "category": asset_meta["category"],
            "country": asset_meta.get("country"),
            "currency": asset_meta.get("currency"),
            "bars": bars,
            "min_date": str(min_dt.date()),
            "max_date": str(max_dt.date()),
            "years_span": round(years_span, 1),
            "latest_close": _safe_float(latest_close, 2),
            "total_return_pct": total_ret_pct,
            "cagr_pct": cagr_pct,
            "ytd_return_pct": ytd_ret_pct,
            "return_1y_pct": _trailing_return(df, 1),
            "return_3y_pct": _trailing_return(df, 3),
            "return_5y_pct": _trailing_return(df, 5),
            "return_10y_pct": _trailing_return(df, 10),
            "return_20y_pct": _trailing_return(df, 20),
            "return_30y_pct": _trailing_return(df, 30),
            "all_time_high": _safe_float(ath_price, 2),
            "ath_date": str(pd.Timestamp(df.loc[ath_idx, "trade_date"]).date()),
            "pct_from_ath": pct_from_ath,
            "all_time_low": _safe_float(atl_price, 2),
            "atl_date": str(pd.Timestamp(df.loc[atl_idx, "trade_date"]).date()),
            "best_day": {"date": best_day_date, "return_pct": best_day_pct},
            "worst_day": {"date": worst_day_date, "return_pct": worst_day_pct},
            "positive_days_pct": pos_days_pct,
            "best_year": {"year": best_year[0], "return_pct": best_year[1]} if best_year else None,
            "worst_year": {"year": worst_year[0], "return_pct": worst_year[1]} if worst_year else None,
            "risk": risk_summary,
            "annual_returns": annual_returns,
            "monthly_seasonality": monthly_seasonality,
            "signal_backtest": signal_backtest,
        }

    def _compute_historical_signal_backtest(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Backtest RSI<30, RSI>70, Golden Cross, and Death Cross across all bars for this asset."""
        if len(df) < 220 or (df["close"] <= 0).any():
            return {}

        close = df["close"].astype(float).reset_index(drop=True)
        rsi = TechnicalIndicatorEngine.rsi(close, window=14)
        sma50 = TechnicalIndicatorEngine.sma(close, window=50)
        sma200 = TechnicalIndicatorEngine.sma(close, window=200)

        fwd_5 = (close.shift(-5) / close - 1.0) * 100.0
        fwd_21 = (close.shift(-21) / close - 1.0) * 100.0
        fwd_63 = (close.shift(-63) / close - 1.0) * 100.0

        def _summarize_indices(indices: List[int]) -> Optional[Dict[str, Any]]:
            valid_21 = [i for i in indices if pd.notnull(fwd_21.iloc[i])]
            if not valid_21:
                return None
            r5 = fwd_5.iloc[[i for i in indices if pd.notnull(fwd_5.iloc[i])]]
            r21 = fwd_21.iloc[valid_21]
            r63 = fwd_63.iloc[[i for i in indices if pd.notnull(fwd_63.iloc[i])]]
            return {
                "signals_count": int(len(valid_21)),
                "avg_fwd_5d_pct": _safe_float(r5.mean(), 2) if len(r5) else None,
                "win_rate_5d_pct": _safe_float((r5 > 0).mean() * 100.0, 1) if len(r5) else None,
                "avg_fwd_21d_pct": _safe_float(r21.mean(), 2),
                "win_rate_21d_pct": _safe_float((r21 > 0).mean() * 100.0, 1),
                "avg_fwd_63d_pct": _safe_float(r63.mean(), 2) if len(r63) else None,
                "win_rate_63d_pct": _safe_float((r63 > 0).mean() * 100.0, 1) if len(r63) else None,
            }

        oversold_idxs = _cooldown_signal_indices(rsi < 30.0, min_gap=5)
        overbought_idxs = _cooldown_signal_indices(rsi > 70.0, min_gap=5)

        valid_ma = sma50.notna() & sma200.notna()
        golden_mask = valid_ma & (sma50 > sma200)
        death_mask = valid_ma & (sma50 < sma200)
        daily_ret = close.pct_change() * 100.0

        def _regime_state_stats(mask: pd.Series) -> Optional[Dict[str, Any]]:
            sub_ret = daily_ret[mask].dropna()
            sub_f21 = fwd_21[mask].dropna()
            if len(sub_ret) < 20:
                return None
            return {
                "pct_of_history": _safe_float(mask.sum() / max(1, valid_ma.sum()) * 100.0, 1),
                "annualized_return_pct": _safe_float(sub_ret.mean() * 252.0, 2),
                "avg_fwd_21d_pct": _safe_float(sub_f21.mean(), 2) if len(sub_f21) else None,
                "win_rate_21d_pct": _safe_float((sub_f21 > 0).mean() * 100.0, 1) if len(sub_f21) else None,
            }

        return {
            "rsi_oversold_lt30": _summarize_indices(oversold_idxs),
            "rsi_overbought_gt70": _summarize_indices(overbought_idxs),
            "golden_cross_sma50_gt_sma200": _regime_state_stats(golden_mask),
            "death_cross_sma50_lt_sma200": _regime_state_stats(death_mask),
        }

    def _build_crises_summary(
        self, events_df: pd.DataFrame, impacts_df: pd.DataFrame
    ) -> Dict[str, Dict[str, Any]]:
        """Assemble structured metrics for every cataloged historical crisis."""
        crises: Dict[str, Dict[str, Any]] = {}
        if events_df.empty:
            return crises

        for _, ev in events_df.iterrows():
            eid = str(ev["id"])
            ev_imp = impacts_df[impacts_df["event_id"] == eid] if not impacts_df.empty else pd.DataFrame()
            asset_impacts: List[Dict[str, Any]] = []
            if not ev_imp.empty:
                for _, row in ev_imp.iterrows():
                    asset_impacts.append({
                        "asset_id": str(row["asset_id"]),
                        "asset_name": str(row["asset_name"]),
                        "category": str(row["asset_category"]),
                        "max_drawdown_pct": _safe_float(row["max_drawdown_pct"], 1),
                        "recovery_days": int(row["recovery_days"]) if pd.notnull(row.get("recovery_days")) else None,
                        "volatility_spike_ratio": _safe_float(row.get("volatility_spike_ratio"), 2),
                        "post_event_return_1y": _safe_float(row.get("post_event_return_1y"), 1),
                    })
            crises[eid] = {
                "id": eid,
                "name": str(ev["name"]),
                "category": str(ev["category"]),
                "start_date": str(ev["start_date"])[:10],
                "trough_date": str(ev["trough_approx_date"])[:10] if pd.notnull(ev.get("trough_approx_date")) else None,
                "end_date": str(ev["end_date"])[:10] if pd.notnull(ev.get("end_date")) else None,
                "severity": str(ev["severity"]),
                "description": str(ev.get("description", "")),
                "impacts": asset_impacts,
            }
        return crises

    def query_period_candles(
        self, asset_id: str, start_date: str, end_date: str
    ) -> Optional[Dict[str, Any]]:
        """Query exact DuckDB candle bars for any custom date range and compute stats."""
        df = self._run_read_df(
            """
            SELECT trade_date, open, high, low, close, volume, daily_return
            FROM price_data
            WHERE asset_id = ? AND trade_date >= ? AND trade_date <= ? AND close IS NOT NULL
            ORDER BY trade_date ASC
            """,
            [asset_id, start_date, end_date],
        )
        if df.empty or len(df) < 2:
            return None

        start_px = float(df["close"].iloc[0])
        end_px = float(df["close"].iloc[-1])
        pos_df = df[df["close"] > 0]
        mdd = (
            _safe_float(RiskMetricsEngine.max_drawdown(pos_df["close"])["max_drawdown_pct"], 2)
            if len(pos_df) >= 2
            else None
        )
        clean_rets = df["daily_return"].dropna()
        ann_vol = _safe_float(clean_rets.std() * np.sqrt(252), 2) if len(clean_rets) > 3 else None

        return {
            "asset_id": asset_id,
            "start_date": str(pd.Timestamp(df["trade_date"].iloc[0]).date()),
            "end_date": str(pd.Timestamp(df["trade_date"].iloc[-1]).date()),
            "bars": int(len(df)),
            "start_close": _safe_float(start_px, 2),
            "end_close": _safe_float(end_px, 2),
            "period_high": _safe_float(df["high"].max() if "high" in df.columns else df["close"].max(), 2),
            "period_low": _safe_float(df["low"].min() if "low" in df.columns else df["close"].min(), 2),
            "return_pct": _safe_pct_return(start_px, end_px),
            "max_drawdown_pct": mdd,
            "volatility_pct": ann_vol,
        }

    def get_chroma_documents(self) -> List[Dict[str, Any]]:
        """Build natural-language summary documents across 30Y DB candles for vector indexing."""
        k = self.get_knowledge()
        docs: List[Dict[str, Any]] = []

        # Per-asset 30-year summary documents
        for aid, ap in k.get("assets", {}).items():
            risk = ap.get("risk", {})
            bt = ap.get("signal_backtest", {})
            rsi_os = bt.get("rsi_oversold_lt30") or {}
            gc = bt.get("golden_cross_sma50_gt_sma200") or {}
            best_yr = ap.get("best_year") or {}
            worst_yr = ap.get("worst_year") or {}

            best_months = sorted(
                ap.get("monthly_seasonality", {}).items(),
                key=lambda x: x[1].get("avg_return_pct") or -999,
                reverse=True,
            )[:2]
            best_m_str = ", ".join(
                f"{m} ({v.get('avg_return_pct'):+.2f}%, {v.get('win_rate_pct')}% win)"
                for m, v in best_months
            )

            text = (
                f"30-Year Candle Profile for {ap['name']} ({ap['symbol']}, Category: {ap['category']}). "
                f"Database has {ap['bars']} daily candles from {ap['min_date']} to {ap['max_date']} ({ap['years_span']} years). "
                f"Latest Close: {ap['latest_close']}. All-Time High: {ap['all_time_high']} on {ap['ath_date']} "
                f"({ap['pct_from_ath']}% from ATH). CAGR: {ap.get('cagr_pct')}%. "
                f"Returns: 1Y {ap.get('return_1y_pct')}%, 5Y {ap.get('return_5y_pct')}%, 10Y {ap.get('return_10y_pct')}%. "
                f"Max Drawdown: {risk.get('max_drawdown_pct')}% ({risk.get('mdd_peak_date')} to {risk.get('mdd_trough_date')}). "
                f"Sharpe: {risk.get('sharpe_ratio')}, Daily 95% VaR: {risk.get('var_95_daily_pct')}%. "
                f"Best Year: {best_yr.get('year')} ({best_yr.get('return_pct')}%). "
                f"Worst Year: {worst_yr.get('year')} ({worst_yr.get('return_pct')}%). "
                f"Seasonality top months: {best_m_str}. "
                f"Historical RSI<30 21D bounce avg: {rsi_os.get('avg_fwd_21d_pct')}% (win rate {rsi_os.get('win_rate_21d_pct')}%). "
                f"Golden Cross annualized return: {gc.get('annualized_return_pct')}%."
            )
            docs.append({
                "id": f"candle_profile_{aid}",
                "text": text,
                "metadata": {
                    "asset_id": aid,
                    "symbol": ap["symbol"],
                    "category": ap["category"],
                    "bars": ap["bars"],
                },
            })

        # Per-crisis empirical impact digest
        for eid, cr in k.get("crises", {}).items():
            worst_hits = ", ".join(
                f"{imp['asset_name']} ({imp['max_drawdown_pct']}%, rec {imp['recovery_days']}d)"
                for imp in cr.get("impacts", [])[:4]
            )
            resilient = ", ".join(
                f"{imp['asset_name']} ({imp['max_drawdown_pct']}%)"
                for imp in cr.get("impacts", [])[-2:]
            )
            text = (
                f"Historical Crisis Outcome: {cr['name']} ({cr['start_date']} to {cr['end_date']}, "
                f"Severity: {cr['severity']}). {cr['description']} "
                f"Hardest hit assets: {worst_hits}. Most resilient: {resilient}."
            )
            docs.append({
                "id": f"crisis_outcome_{eid}",
                "text": text,
                "metadata": {
                    "event_id": eid,
                    "severity": cr["severity"],
                    "start_date": cr["start_date"],
                },
            })

        return docs

    def get_summary_table_rows(self) -> List[Dict[str, Any]]:
        """Return tabular overview across all markets for UI display & chatbot ranking."""
        k = self.get_knowledge()
        rows: List[Dict[str, Any]] = []
        for aid, ap in k.get("assets", {}).items():
            risk = ap.get("risk", {})
            rsi_os = (ap.get("signal_backtest") or {}).get("rsi_oversold_lt30") or {}
            rows.append({
                "Asset": ap["name"],
                "Category": ap["category"],
                "Coverage": f"{ap['min_date']} → {ap['max_date']}",
                "Candle Bars": ap["bars"],
                "CAGR %": ap.get("cagr_pct"),
                "1Y %": ap.get("return_1y_pct"),
                "5Y %": ap.get("return_5y_pct"),
                "Max Drawdown %": risk.get("max_drawdown_pct"),
                "Sharpe": risk.get("sharpe_ratio"),
                "RSI<30 21D Win %": rsi_os.get("win_rate_21d_pct"),
                "ATH": ap.get("all_time_high"),
            })
        rows.sort(key=lambda r: (r["Category"], -r["Candle Bars"]))
        return rows
