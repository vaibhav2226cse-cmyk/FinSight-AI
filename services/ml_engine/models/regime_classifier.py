"""
Market Regime Classification Engine.
Uses Gaussian Mixture Models with temporal smoothing across return and volatility
distributions to classify regimes into Bull, Bear/Crisis, Sideways, and High Volatility.
"""

from typing import Dict, Any, List, Optional
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


class MarketRegimeClassifier:
    """
    Unsupervised Bayesian regime classification for asset allocation and risk adjustments.
    """

    REGIME_LABELS = {
        0: "BULL_TREND",
        1: "SIDEWAYS_CONSOLIDATION",
        2: "CORRECTION_PULLBACK",
        3: "BEAR_CRISIS",
    }

    def __init__(self, n_regimes: int = 4, random_state: int = 42):
        self.n_regimes = n_regimes
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(
            n_components=n_regimes,
            covariance_type="full",
            max_iter=200,
            random_state=random_state,
        )
        self.is_fitted = False
        self.regime_map: Dict[int, str] = {}

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts regime-relevant signals: rolling return, rolling vol, ATR, momentum."""
        close = df["close"]
        daily_ret = close.pct_change() * 100.0

        features = pd.DataFrame(index=df.index)
        features["ret_21d"] = close.pct_change(21) * 100.0
        features["vol_21d"] = daily_ret.rolling(21).std() * np.sqrt(252)
        features["vol_63d"] = daily_ret.rolling(63).std() * np.sqrt(252)
        features["vol_ratio"] = features["vol_21d"] / (features["vol_63d"] + 1e-12)
        features["trend_dist"] = (close / close.rolling(50).mean()) - 1.0

        return features.dropna()

    def fit(self, df: pd.DataFrame) -> None:
        """Fits GMM model and maps clusters to meaningful economic regimes."""
        feats = self._extract_features(df)
        scaled_X = self.scaler.fit_transform(feats)
        self.gmm.fit(scaled_X)

        # Label regimes by sorting on mean return and volatility
        cluster_means = feats.copy()
        cluster_means["cluster"] = self.gmm.predict(scaled_X)
        summary = cluster_means.groupby("cluster")[["ret_21d", "vol_21d"]].mean()

        # Sort clusters:
        # Highest return, low vol -> BULL_TREND
        # Lowest return, highest vol -> BEAR_CRISIS
        sorted_by_ret = summary.sort_values("ret_21d", ascending=False).index.tolist()

        mapping = {}
        mapping[sorted_by_ret[0]] = "BULL_TREND"
        mapping[sorted_by_ret[-1]] = "BEAR_CRISIS"

        remaining = [c for c in sorted_by_ret[1:-1]]
        if len(remaining) >= 2:
            # Sort remaining by vol: lower vol -> SIDEWAYS, higher vol -> CORRECTION
            if summary.loc[remaining[0], "vol_21d"] < summary.loc[remaining[1], "vol_21d"]:
                mapping[remaining[0]] = "SIDEWAYS_CONSOLIDATION"
                mapping[remaining[1]] = "CORRECTION_PULLBACK"
            else:
                mapping[remaining[0]] = "CORRECTION_PULLBACK"
                mapping[remaining[1]] = "SIDEWAYS_CONSOLIDATION"
        elif len(remaining) == 1:
            mapping[remaining[0]] = "SIDEWAYS_CONSOLIDATION"

        self.regime_map = mapping
        self.is_fitted = True

    def predict_regimes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predicts historical regime labels and posterior probabilities."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted first.")

        feats = self._extract_features(df)
        scaled_X = self.scaler.transform(feats)
        clusters = self.gmm.predict(scaled_X)
        probs = self.gmm.predict_proba(scaled_X)

        res = pd.DataFrame(index=feats.index)
        res["regime"] = [self.regime_map.get(c, f"REGIME_{c}") for c in clusters]

        for cluster_idx, regime_name in self.regime_map.items():
            res[f"prob_{regime_name}"] = probs[:, cluster_idx]

        return res

    def get_current_regime(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Returns latest market regime state and probability distribution."""
        history = self.predict_regimes(df)
        latest = history.iloc[-1]

        regime = latest["regime"]
        prob_cols = [c for c in history.columns if c.startswith("prob_")]
        prob_dict = {c.replace("prob_", ""): float(latest[c]) for c in prob_cols}

        # Suggest asset allocation multiplier based on regime
        allocation_guidance = {
            "BULL_TREND": {"equity_exposure": "AGGRESSIVE (80-100%)", "hedging": "LOW (0-5%)"},
            "SIDEWAYS_CONSOLIDATION": {"equity_exposure": "BALANCED (50-65%)", "hedging": "MODERATE (5-10%)"},
            "CORRECTION_PULLBACK": {"equity_exposure": "DEFENSIVE (40-50%)", "hedging": "INCREASED (10-15%)"},
            "BEAR_CRISIS": {"equity_exposure": "CAPITAL_PRESERVATION (10-25%)", "hedging": "MAXIMUM (20-30%)"},
        }

        return {
            "current_regime": regime,
            "regime_probabilities": prob_dict,
            "allocation_guidance": allocation_guidance.get(regime, {}),
            "as_of_date": str(history.index[-1]),
        }

    def save(self, dirpath: str) -> None:
        os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self.gmm, os.path.join(dirpath, "gmm.joblib"))
        joblib.dump(self.scaler, os.path.join(dirpath, "scaler.joblib"))
        joblib.dump(self.regime_map, os.path.join(dirpath, "regime_map.joblib"))

    def load(self, dirpath: str) -> None:
        self.gmm = joblib.load(os.path.join(dirpath, "gmm.joblib"))
        self.scaler = joblib.load(os.path.join(dirpath, "scaler.joblib"))
        self.regime_map = joblib.load(os.path.join(dirpath, "regime_map.joblib"))
        self.is_fitted = True
