"""
Advanced Volatility Estimators and Term Structure Engine.
Implements Parkinson, Garman-Klass, Close-to-Close Realized, EWMA (RiskMetrics),
and Volatility Term Structure / Cones.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


class VolatilityModelEngine:
    """
    Computes modern quantitative volatility estimators.
    """

    @staticmethod
    def close_to_close_volatility(returns: pd.Series, window: int = 21, annualize: bool = True) -> pd.Series:
        """
        Standard historical sample standard deviation of daily returns.
        """
        ann_factor = np.sqrt(252) if annualize else 1.0
        return returns.rolling(window=window).std() * ann_factor

    @staticmethod
    def parkinson_volatility(df: pd.DataFrame, window: int = 21, annualize: bool = True) -> pd.Series:
        """
        Parkinson high-low volatility estimator.
        Approx 5 times more efficient than close-to-close standard deviation.
        """
        log_hl = np.log(df["high"] / (df["low"] + 1e-12))
        factor = 1.0 / (4.0 * np.log(2.0))
        ann_factor = 252.0 if annualize else 1.0

        rolling_sum = (log_hl ** 2).rolling(window=window).mean()
        return np.sqrt(factor * rolling_sum * ann_factor)

    @staticmethod
    def garman_klass_volatility(df: pd.DataFrame, window: int = 21, annualize: bool = True) -> pd.Series:
        """
        Garman-Klass open-high-low-close volatility estimator.
        Approx 8 times more efficient than standard close-to-close vol.
        """
        log_hl = np.log(df["high"] / (df["low"] + 1e-12))
        log_co = np.log(df["close"] / (df["open"] + 1e-12))

        term1 = 0.5 * (log_hl ** 2)
        term2 = (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
        daily_var = term1 - term2

        ann_factor = 252.0 if annualize else 1.0
        rolling_mean = daily_var.rolling(window=window).mean()
        return np.sqrt(np.clip(rolling_mean * ann_factor, 0.0, None))

    @staticmethod
    def ewma_volatility(returns: pd.Series, decay_lambda: float = 0.94, annualize: bool = True) -> pd.Series:
        """
        RiskMetrics Exponentially Weighted Moving Average (EWMA) volatility.
        Standard decay factor lambda=0.94 for daily returns.
        """
        # alpha in ewm is 1 - lambda
        alpha = 1.0 - decay_lambda
        var_ewma = (returns ** 2).ewm(alpha=alpha, adjust=False).mean()
        ann_factor = np.sqrt(252) if annualize else 1.0
        return np.sqrt(var_ewma) * ann_factor

    @classmethod
    def volatility_term_structure(
        cls, returns: pd.Series, horizons: Optional[List[int]] = None
    ) -> Dict[str, float]:
        """
        Computes current annualized realized volatility across multiple horizons
        (10d, 21d, 63d, 126d, 252d) to form a volatility term structure.
        """
        if horizons is None:
            horizons = [10, 21, 63, 126, 252]

        term_structure = {}
        for h in horizons:
            if len(returns) >= h:
                subset = returns.iloc[-h:]
                vol = float(subset.std() * np.sqrt(252))
                term_structure[f"vol_{h}d"] = vol
            else:
                term_structure[f"vol_{h}d"] = None

        return term_structure

    @classmethod
    def volatility_cones(
        cls, returns: pd.Series, windows: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """
        Computes historical volatility cones across different time horizons.
        Used to assess whether current volatility is historically cheap, normal, or expensive.
        """
        if windows is None:
            windows = [10, 21, 63, 126, 252]

        results = []
        for w in windows:
            if len(returns) < w * 2:
                continue

            roll_vol = returns.rolling(window=w).std() * np.sqrt(252)
            valid = roll_vol.dropna()
            if len(valid) == 0:
                continue

            current_val = float(valid.iloc[-1])
            results.append({
                "window_days": w,
                "current": current_val,
                "min": float(valid.min()),
                "p25": float(np.percentile(valid, 25)),
                "median": float(np.percentile(valid, 50)),
                "p75": float(np.percentile(valid, 75)),
                "max": float(valid.max()),
                "percentile_rank": float(stats_percentile_rank(valid.values, current_val)),
            })

        return results


def stats_percentile_rank(arr: np.ndarray, val: float) -> float:
    """Helper to compute empirical percentile rank (0 to 100)."""
    return float(np.sum(arr <= val) / len(arr) * 100.0)
