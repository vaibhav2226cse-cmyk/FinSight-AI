"""
Comprehensive Quantitative Risk and Performance Metrics Engine.
Implements Historical, Parametric, and Cornish-Fisher VaR & CVaR (Expected Shortfall),
Drawdown Analytics, Sharpe, Sortino, Calmar, and Omega Ratios.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from scipy import stats


class RiskMetricsEngine:
    """
    Computes professional-grade risk and performance metrics.
    """

    @staticmethod
    def calculate_drawdown_series(prices: pd.Series) -> pd.DataFrame:
        """
        Computes the drawdown series, peak values, and percentage drop from peak.
        """
        clean_prices = prices.dropna()
        rolling_max = clean_prices.cummax()
        drawdown = (clean_prices - rolling_max) / rolling_max

        return pd.DataFrame({
            "price": clean_prices,
            "peak": rolling_max,
            "drawdown_pct": drawdown * 100.0,
        }, index=clean_prices.index)

    @classmethod
    def max_drawdown(cls, prices: pd.Series) -> Dict[str, Any]:
        """
        Computes maximum peak-to-trough drawdown and its respective peak/trough dates.
        """
        dd_df = cls.calculate_drawdown_series(prices)
        if dd_df.empty:
            return {"max_drawdown_pct": 0.0, "peak_date": None, "trough_date": None}

        min_dd = float(dd_df["drawdown_pct"].min())
        trough_idx = dd_df["drawdown_pct"].idxmin()
        peak_idx = dd_df.loc[:trough_idx, "price"].idxmax()

        return {
            "max_drawdown_pct": min_dd,
            "peak_date": str(peak_idx),
            "trough_date": str(trough_idx),
        }

    @staticmethod
    def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Empirical Historical Value at Risk (VaR).
        Returns a positive percentage loss. E.g. 2.5 means 2.5% loss.
        """
        clean = returns.dropna()
        if len(clean) == 0:
            return 0.0
        percentile = (1.0 - confidence) * 100.0
        return float(-np.percentile(clean, percentile))

    @staticmethod
    def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Parametric / Normal Distribution VaR.
        VaR = -(mean - z * sigma)
        """
        clean = returns.dropna()
        if len(clean) < 2:
            return 0.0
        mean = clean.mean()
        std = clean.std()
        z = stats.norm.ppf(confidence)
        return float(-(mean - z * std))

    @staticmethod
    def cornish_fisher_var(returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Cornish-Fisher expansion VaR.
        Adjusts Gaussian VaR quantile for skewness (asymmetry) and kurtosis (fat tails).
        """
        clean = returns.dropna()
        if len(clean) < 8:
            return RiskMetricsEngine.parametric_var(clean, confidence)

        mean = clean.mean()
        std = clean.std()
        skew = stats.skew(clean)
        kurt = stats.kurtosis(clean, fisher=True)  # excess kurtosis

        z = stats.norm.ppf(confidence)
        # Cornish-Fisher expansion adjustment for quantile
        z_cf = (
            z
            + (1.0 / 6.0) * (z ** 2 - 1.0) * skew
            + (1.0 / 24.0) * (z ** 3 - 3.0 * z) * kurt
            - (1.0 / 36.0) * (2.0 * z ** 3 - 5.0 * z) * (skew ** 2)
        )

        return float(-(mean - z_cf * std))

    @staticmethod
    def conditional_var(returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Conditional Value at Risk (CVaR / Expected Shortfall).
        Average loss strictly beyond the historical VaR threshold.
        """
        clean = returns.dropna()
        if len(clean) == 0:
            return 0.0
        percentile = (1.0 - confidence) * 100.0
        var_threshold = np.percentile(clean, percentile)
        tail_losses = clean[clean <= var_threshold]

        if len(tail_losses) == 0:
            return float(-var_threshold)

        return float(-tail_losses.mean())

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series, risk_free_rate_annual: float = 0.04
    ) -> float:
        """
        Annualized Sharpe Ratio.
        Assumes risk_free_rate_annual is annualized (e.g. 0.04 for 4%).
        """
        clean = returns.dropna()
        if len(clean) < 2:
            return 0.0
        rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / 252.0) - 1.0
        excess_returns = (clean / 100.0) - rf_daily
        mean_excess = excess_returns.mean()
        std = excess_returns.std()

        if std == 0:
            return 0.0
        return float(np.sqrt(252) * mean_excess / std)

    @staticmethod
    def sortino_ratio(
        returns: pd.Series, risk_free_rate_annual: float = 0.04
    ) -> float:
        """
        Annualized Sortino Ratio.
        Only penalizes downside volatility below target risk-free rate.
        """
        clean = returns.dropna()
        if len(clean) < 2:
            return 0.0
        rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / 252.0) - 1.0
        excess_returns = (clean / 100.0) - rf_daily
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0:
            return 0.0

        downside_dev = np.sqrt(np.mean(downside_returns ** 2))
        if downside_dev == 0:
            return 0.0

        return float(np.sqrt(252) * excess_returns.mean() / downside_dev)

    @classmethod
    def calmar_ratio(
        cls, prices: pd.Series, returns: pd.Series
    ) -> float:
        """
        Calmar Ratio: Annualized Return / Max Drawdown (absolute).
        """
        mdd_dict = cls.max_drawdown(prices)
        mdd = abs(mdd_dict["max_drawdown_pct"])
        if mdd == 0:
            return 0.0

        clean_ret = returns.dropna()
        ann_ret = (clean_ret.mean() * 252)
        return float(ann_ret / mdd)

    @staticmethod
    def omega_ratio(returns: pd.Series, target_return: float = 0.0) -> float:
        """
        Omega Ratio: Probability-weighted ratio of gains vs losses above threshold.
        """
        clean = returns.dropna()
        excess = clean - target_return
        gains = excess[excess > 0].sum()
        losses = -excess[excess < 0].sum()

        if losses == 0:
            return 10.0  # high cap
        return float(gains / losses)

    @classmethod
    def comprehensive_risk_profile(
        cls, prices: pd.Series, returns: pd.Series, risk_free_rate: float = 0.04
    ) -> Dict[str, Any]:
        """
        Computes the complete multi-metric risk profile for an asset.
        """
        clean_ret = returns.dropna()
        clean_px = prices.dropna()

        mdd = cls.max_drawdown(clean_px)
        h_var_95 = cls.historical_var(clean_ret, 0.95)
        h_var_99 = cls.historical_var(clean_ret, 0.99)
        cf_var_95 = cls.cornish_fisher_var(clean_ret, 0.95)
        cvar_95 = cls.conditional_var(clean_ret, 0.95)
        cvar_99 = cls.conditional_var(clean_ret, 0.99)

        sharpe = cls.sharpe_ratio(clean_ret, risk_free_rate)
        sortino = cls.sortino_ratio(clean_ret, risk_free_rate)
        calmar = cls.calmar_ratio(clean_px, clean_ret)
        omega = cls.omega_ratio(clean_ret, 0.0)

        return {
            "max_drawdown": mdd,
            "value_at_risk": {
                "historical_var_95": h_var_95,
                "historical_var_99": h_var_99,
                "cornish_fisher_var_95": cf_var_95,
            },
            "conditional_var_expected_shortfall": {
                "cvar_95": cvar_95,
                "cvar_99": cvar_99,
            },
            "risk_adjusted_ratios": {
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "calmar_ratio": calmar,
                "omega_ratio": omega,
            },
        }
