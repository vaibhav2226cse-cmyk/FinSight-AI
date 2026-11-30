"""
Statistical Analysis Engine for Financial Asset Returns and Price Series.
Computes empirical distribution metrics, moments, normality, stationarity, and serial dependency.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from scipy import stats


class StatisticalAnalysisEngine:
    """
    Computes statistical characteristics of financial price and return series.
    """

    @staticmethod
    def calculate_moments(returns: pd.Series) -> Dict[str, float]:
        """
        Calculates empirical distribution moments for return series.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) < 4:
            return {
                "mean_daily": 0.0,
                "std_daily": 0.0,
                "annualized_return": 0.0,
                "annualized_volatility": 0.0,
                "skewness": 0.0,
                "kurtosis": 0.0,
            }

        mean_d = float(clean_ret.mean())
        std_d = float(clean_ret.std(ddof=1))
        # Annualized assuming 252 trading days
        ann_ret = float(mean_d * 252)
        ann_vol = float(std_d * np.sqrt(252))

        skew = float(stats.skew(clean_ret))
        # Fisher kurtosis (normal distribution = 0.0)
        kurt = float(stats.kurtosis(clean_ret, fisher=True))

        return {
            "mean_daily": mean_d,
            "std_daily": std_d,
            "annualized_return": ann_ret,
            "annualized_volatility": ann_vol,
            "skewness": skew,
            "kurtosis": kurt,
        }

    @staticmethod
    def test_normality(returns: pd.Series) -> Dict[str, Any]:
        """
        Jarque-Bera test for normality of returns.
        Financial asset returns typically display heavy fat tails (leptokurtosis) and negative skew.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) < 8:
            return {"jb_stat": 0.0, "p_value": 1.0, "is_normal": True}

        jb_stat, p_val = stats.jarque_bera(clean_ret)
        return {
            "jb_stat": float(jb_stat),
            "p_value": float(p_val),
            "is_normal": bool(p_val > 0.05),
        }

    @staticmethod
    def calculate_percentiles(returns: pd.Series) -> Dict[str, float]:
        """
        Empirical percentiles for risk profiling.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return {}

        return {
            "p01": float(np.percentile(clean_ret, 1)),
            "p05": float(np.percentile(clean_ret, 5)),
            "p10": float(np.percentile(clean_ret, 10)),
            "p25": float(np.percentile(clean_ret, 25)),
            "p50_median": float(np.percentile(clean_ret, 50)),
            "p75": float(np.percentile(clean_ret, 75)),
            "p90": float(np.percentile(clean_ret, 90)),
            "p95": float(np.percentile(clean_ret, 95)),
            "p99": float(np.percentile(clean_ret, 99)),
        }

    @staticmethod
    def autocorrelation(returns: pd.Series, max_lags: int = 10) -> Dict[int, float]:
        """
        Autocorrelation function (ACF) up to max_lags to detect serial correlation.
        """
        clean_ret = returns.dropna()
        n = len(clean_ret)
        if n <= max_lags:
            return {}

        mean = clean_ret.mean()
        var = clean_ret.var()
        if var == 0:
            return {lag: 0.0 for lag in range(1, max_lags + 1)}

        acf_dict = {}
        ret_vals = clean_ret.values - mean
        denom = np.sum(ret_vals ** 2)

        for lag in range(1, max_lags + 1):
            num = np.sum(ret_vals[lag:] * ret_vals[:-lag])
            acf_dict[lag] = float(num / denom)

        return acf_dict

    @staticmethod
    def rolling_statistics(returns: pd.Series, window: int = 30) -> pd.DataFrame:
        """
        Computes rolling mean, volatility, and rolling z-scores.
        """
        roll_mean = returns.rolling(window=window).mean()
        roll_std = returns.rolling(window=window).std()
        z_score = (returns - roll_mean) / (roll_std + 1e-12)

        return pd.DataFrame({
            "rolling_mean": roll_mean,
            "rolling_std": roll_std,
            "rolling_vol_ann": roll_std * np.sqrt(252),
            "z_score": z_score,
        }, index=returns.index)

    @classmethod
    def full_profile(cls, returns: pd.Series) -> Dict[str, Any]:
        """
        Generates a complete statistical profile for an asset.
        """
        clean_ret = returns.dropna()
        moments = cls.calculate_moments(clean_ret)
        normality = cls.test_normality(clean_ret)
        percentiles = cls.calculate_percentiles(clean_ret)
        acf = cls.autocorrelation(clean_ret, max_lags=5)

        return {
            "sample_size": len(clean_ret),
            "moments": moments,
            "normality": normality,
            "percentiles": percentiles,
            "autocorrelation": acf,
        }
