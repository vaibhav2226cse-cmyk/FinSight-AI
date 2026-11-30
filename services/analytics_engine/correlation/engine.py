"""
Cross-Asset Correlation and Dependency Engine.
Supports Pearson/Spearman matrices, rolling lookbacks (30d, 60d, 90d, 252d),
event-conditional breakdown, correlation distance matrices, and rolling beta.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


class CorrelationEngine:
    """
    Computes cross-asset correlation, dynamic rolling dependencies,
    and event-conditional correlation shifts.
    """

    @staticmethod
    def correlation_matrix(
        returns_df: pd.DataFrame, method: str = "pearson"
    ) -> pd.DataFrame:
        """
        Computes pairwise correlation matrix across multiple assets.
        Method: 'pearson' (linear) or 'spearman' (monotonic/rank).
        """
        return returns_df.corr(method=method)

    @staticmethod
    def correlation_distance(corr_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates correlation distance metric: D = sqrt(2 * (1 - rho)).
        Satisfies metric properties: 0 (identical) to 2 (perfect anti-correlation).
        Critical for hierarchical risk parity and diversification clustering.
        """
        dist = np.sqrt(np.clip(2.0 * (1.0 - corr_matrix), 0.0, 4.0))
        return pd.DataFrame(dist, index=corr_matrix.index, columns=corr_matrix.columns)

    @staticmethod
    def rolling_correlation(
        series_a: pd.Series, series_b: pd.Series, window: int = 60
    ) -> pd.Series:
        """
        Computes rolling correlation between two assets over a specified window.
        """
        combined = pd.concat([series_a, series_b], axis=1, sort=False).dropna()
        if len(combined) < window:
            return pd.Series(dtype=float)

        return combined.iloc[:, 0].rolling(window=window).corr(combined.iloc[:, 1])

    @staticmethod
    def multi_window_rolling_correlation(
        series_a: pd.Series, series_b: pd.Series, windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Computes rolling correlation across multiple horizons (e.g. 30d, 60d, 90d, 252d).
        """
        if windows is None:
            windows = [30, 60, 90, 252]

        combined = pd.concat([series_a, series_b], axis=1, sort=False).dropna()
        s_a = combined.iloc[:, 0]
        s_b = combined.iloc[:, 1]

        res = {}
        for w in windows:
            if len(combined) >= w:
                res[f"corr_{w}d"] = s_a.rolling(window=w).corr(s_b)
            else:
                res[f"corr_{w}d"] = pd.Series(index=combined.index, dtype=float)

        return pd.DataFrame(res, index=combined.index)

    @staticmethod
    def calculate_beta(
        asset_returns: pd.Series, benchmark_returns: pd.Series
    ) -> float:
        """
        Computes capital asset pricing model (CAPM) beta: Cov(asset, bench) / Var(bench).
        """
        df = pd.concat([asset_returns, benchmark_returns], axis=1, sort=False).dropna()
        if len(df) < 10:
            return 1.0

        cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])[0, 1]
        var = np.var(df.iloc[:, 1], ddof=1)
        if var == 0:
            return 1.0
        return float(cov / var)

    @staticmethod
    def rolling_beta(
        asset_returns: pd.Series, benchmark_returns: pd.Series, window: int = 60
    ) -> pd.Series:
        """
        Computes rolling beta against a benchmark over a lookback window.
        """
        df = pd.concat([asset_returns, benchmark_returns], axis=1, sort=False).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        s_asset = df.iloc[:, 0]
        s_bench = df.iloc[:, 1]

        cov = s_asset.rolling(window=window).cov(s_bench)
        var = s_bench.rolling(window=window).var()
        return cov / (var + 1e-12)

    @classmethod
    def event_conditional_correlation(
        cls,
        returns_df: pd.DataFrame,
        event_start: str,
        event_end: str,
        baseline_lookback_days: int = 180,
    ) -> Dict[str, Any]:
        """
        Analyzes diversification breakdown during a crisis event.
        Compares baseline correlation before the event to correlation during the event.
        """
        start_dt = pd.to_datetime(event_start)
        end_dt = pd.to_datetime(event_end)
        baseline_start = start_dt - pd.Timedelta(days=baseline_lookback_days)

        dt_index = pd.to_datetime(returns_df.index)

        # Baseline period
        baseline_mask = (dt_index >= baseline_start) & (dt_index < start_dt)
        during_mask = (dt_index >= start_dt) & (dt_index <= end_dt)

        df_baseline = returns_df.loc[baseline_mask]
        df_during = returns_df.loc[during_mask]

        corr_baseline = df_baseline.corr().to_dict() if len(df_baseline) > 5 else {}
        corr_during = df_during.corr().to_dict() if len(df_during) > 5 else {}

        # Average correlation across all pairs
        avg_base = float(df_baseline.corr().values[np.triu_indices_from(df_baseline.corr().values, k=1)].mean()) if len(df_baseline) > 5 else 0.0
        avg_during = float(df_during.corr().values[np.triu_indices_from(df_during.corr().values, k=1)].mean()) if len(df_during) > 5 else 0.0

        return {
            "baseline_period": {"start": str(baseline_start.date()), "end": str(start_dt.date())},
            "event_period": {"start": str(start_dt.date()), "end": str(end_dt.date())},
            "avg_correlation_baseline": avg_base,
            "avg_correlation_during": avg_during,
            "correlation_shift": avg_during - avg_base,
            "diversification_breakdown": bool(avg_during > avg_base + 0.15),
            "correlation_matrix_baseline": corr_baseline,
            "correlation_matrix_during": corr_during,
        }
