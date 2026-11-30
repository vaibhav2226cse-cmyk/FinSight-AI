"""
Multivariate Market Anomaly and Outlier Detector.
Combines Scikit-Learn Isolation Forest with Extreme Value Theory (EVT) Z-scores
to flag abnormal price shocks, flash crashes, volume surges, and liquidity dislocations.
"""

from typing import Dict, Any, List, Optional
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


class MarketAnomalyDetector:
    """
    Real-time and historical anomaly detection engine.
    """

    def __init__(self, contamination: float = 0.02, random_state: int = 42):
        self.contamination = contamination
        self.scaler = RobustScaler()
        self.iso_forest = IsolationForest(
            contamination=contamination,
            n_estimators=150,
            max_samples="auto",
            random_state=random_state,
        )
        self.is_fitted = False

    def _build_anomaly_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts shock indicators: return z-score, volume shock, high-low spread."""
        close = df["close"]
        daily_ret = close.pct_change() * 100.0

        feats = pd.DataFrame(index=df.index)
        # 1. Normalized return shock (Rolling 30-day z-score)
        roll_mean = daily_ret.rolling(30).mean()
        roll_std = daily_ret.rolling(30).std()
        feats["ret_zscore"] = (daily_ret - roll_mean) / (roll_std + 1e-12)

        # 2. Intraday range expansion: (High - Low) / Close
        if "high" in df.columns and "low" in df.columns:
            range_pct = (df["high"] - df["low"]) / (close + 1e-12) * 100.0
            range_norm = range_pct / (range_pct.rolling(30).mean() + 1e-12)
            feats["range_expansion"] = range_norm
        else:
            feats["range_expansion"] = 1.0

        # 3. Volume surge ratio (guard zero-volume pre-futures history transitions)
        if "volume" in df.columns and (df["volume"] > 0).any():
            vol = df["volume"]
            roll_med = vol.rolling(30).median()
            safe_den = np.where(roll_med > 0, roll_med + 1e-12, np.where(vol > 0, vol, 1.0))
            feats["vol_surge"] = vol / safe_den
        else:
            feats["vol_surge"] = 1.0

        # 4. Overnight gap: Open vs previous Close
        if "open" in df.columns:
            prev_close = close.shift(1)
            gap_pct = ((df["open"] - prev_close) / (prev_close + 1e-12)) * 100.0
            feats["overnight_gap"] = gap_pct
        else:
            feats["overnight_gap"] = 0.0

        return feats.dropna()

    def fit(self, df: pd.DataFrame) -> None:
        """Fits Isolation Forest on historical data."""
        feats = self._build_anomaly_features(df)
        scaled_X = self.scaler.fit_transform(feats)
        self.iso_forest.fit(scaled_X)
        self.is_fitted = True

    def scan_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scans dataset and tags anomalous days with severity and classification."""
        if not self.is_fitted:
            raise RuntimeError("Anomaly detector must be fitted first.")

        feats = self._build_anomaly_features(df)
        scaled_X = self.scaler.transform(feats)

        # -1 = anomaly, 1 = normal
        raw_pred = self.iso_forest.predict(scaled_X)
        anomaly_scores = self.iso_forest.score_samples(scaled_X)  # Lower is more abnormal

        res = feats.copy()
        res["is_anomaly"] = (raw_pred == -1)
        res["anomaly_score"] = -anomaly_scores  # Invert so higher = more abnormal

        # Vectorized anomaly classification (identical rules, zero iterrows overhead)
        conds = [
            ~res["is_anomaly"],
            (res["ret_zscore"] < -2.5) & (res["vol_surge"] > 1.8),
            (res["ret_zscore"] > 2.5) & (res["vol_surge"] > 1.8),
            res["overnight_gap"].abs() > 2.0,
            res["range_expansion"] > 3.0,
        ]
        choices = [
            "NORMAL",
            "PANIC_SELLOFF_FLASH_CRASH",
            "EUPHORIC_MELT_UP",
            "BLACK_SWAN_OVERNIGHT_GAP",
            "EXTREME_VOLATILITY_EXPANSION",
        ]
        res["anomaly_type"] = np.select(conds, choices, default="STATISTICAL_OUTLIER")
        return res

    def check_latest_bar(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Checks the most recent market bar and returns real-time alert payload."""
        results = self.scan_anomalies(df)
        latest = results.iloc[-1]

        is_anom = bool(latest["is_anomaly"])
        anom_type = str(latest["anomaly_type"])
        score = float(latest["anomaly_score"])

        alert_level = "CRITICAL" if score > 0.65 else ("WARNING" if is_anom else "INFO")

        return {
            "is_anomaly": is_anom,
            "alert_level": alert_level,
            "anomaly_type": anom_type,
            "anomaly_score": score,
            "metrics": {
                "return_zscore": float(latest["ret_zscore"]),
                "volume_surge_ratio": float(latest["vol_surge"]),
                "range_expansion_ratio": float(latest["range_expansion"]),
                "overnight_gap_pct": float(latest["overnight_gap"]),
            },
            "timestamp": str(results.index[-1]),
        }

    def save(self, dirpath: str) -> None:
        os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self.iso_forest, os.path.join(dirpath, "iso_forest.joblib"))
        joblib.dump(self.scaler, os.path.join(dirpath, "scaler.joblib"))

    def load(self, dirpath: str) -> None:
        self.iso_forest = joblib.load(os.path.join(dirpath, "iso_forest.joblib"))
        self.scaler = joblib.load(os.path.join(dirpath, "scaler.joblib"))
        self.is_fitted = True
