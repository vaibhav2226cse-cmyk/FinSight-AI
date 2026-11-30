"""
XGBoost Event Impact Predictor.
Predicts expected peak-to-trough drawdown and recovery duration for assets
during new or emerging geopolitical, macro, and financial crisis events.
"""

from typing import Dict, Any, List, Optional
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder


class EventImpactPredictor:
    """
    Supervised ML model trained on 30+ years of historical market crash and shock data.
    """

    def __init__(self):
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.drawdown_model = xgb.XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
        )
        self.recovery_model = xgb.XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
        )
        self.cat_cols = ["event_category", "severity", "asset_category"]
        self.num_cols = ["pre_event_return_30d", "pre_event_return_90d", "volatility_spike_ratio"]
        self.is_fitted = False

    def _prepare_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        cat_data = df[self.cat_cols].fillna("Unknown")
        num_data = df[self.num_cols].fillna(0.0).values

        if fit:
            encoded_cats = self.encoder.fit_transform(cat_data)
        else:
            encoded_cats = self.encoder.transform(cat_data)

        return np.hstack([encoded_cats, num_data])

    def train_from_duckdb(self, duckdb_impact_df: pd.DataFrame) -> Dict[str, float]:
        """
        Trains model on historical impact records loaded from DuckDB.
        """
        clean_df = duckdb_impact_df.dropna(subset=["max_drawdown_pct"]).copy()
        if len(clean_df) < 20:
            raise ValueError(f"Insufficient training data: {len(clean_df)} records")

        # Normalize severity from event metadata
        if "severity" not in clean_df.columns:
            clean_df["severity"] = "Severe"

        X = self._prepare_features(clean_df, fit=True)
        y_drawdown = clean_df["max_drawdown_pct"].values

        # Recovery days (cast nullable Int32 to float64 before filling fractional median)
        rec_series = clean_df["recovery_days"].astype("float64")
        med_rec = float(rec_series.dropna().median()) if not rec_series.dropna().empty else 90.0
        y_recovery = rec_series.fillna(med_rec).values

        self.drawdown_model.fit(X, y_drawdown)
        self.recovery_model.fit(X, y_recovery)
        self.is_fitted = True

        pred_dd = self.drawdown_model.predict(X)
        mae_dd = float(np.mean(np.abs(pred_dd - y_drawdown)))

        return {
            "samples_trained": len(clean_df),
            "drawdown_mae_pct": mae_dd,
        }

    def predict_impact(
        self,
        event_category: str,
        severity: str,
        asset_category: str,
        pre_event_return_30d: float = 0.0,
        pre_event_return_90d: float = 0.0,
        volatility_spike_ratio: float = 1.5,
    ) -> Dict[str, Any]:
        """
        Predicts expected impact of an emerging event scenario on a given asset class.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained or loaded before prediction.")

        input_df = pd.DataFrame([{
            "event_category": event_category,
            "severity": severity,
            "asset_category": asset_category,
            "pre_event_return_30d": pre_event_return_30d,
            "pre_event_return_90d": pre_event_return_90d,
            "volatility_spike_ratio": volatility_spike_ratio,
        }])

        X = self._prepare_features(input_df, fit=False)
        pred_dd = float(self.drawdown_model.predict(X)[0])
        pred_rec = max(1, int(round(self.recovery_model.predict(X)[0])))

        # Severity risk tier classification
        if abs(pred_dd) >= 30.0:
            risk_tier = "EXTREME_CRISIS"
        elif abs(pred_dd) >= 15.0:
            risk_tier = "HIGH_VOLATILITY"
        elif abs(pred_dd) >= 7.0:
            risk_tier = "MODERATE_CORRECTION"
        else:
            risk_tier = "MILD_FLUCTUATION"

        return {
            "predicted_max_drawdown_pct": pred_dd,
            "predicted_recovery_days": pred_rec,
            "risk_tier": risk_tier,
            "hedging_recommended": bool(abs(pred_dd) >= 12.0),
        }

    def save(self, dirpath: str) -> None:
        os.makedirs(dirpath, exist_ok=True)
        joblib.dump(self.encoder, os.path.join(dirpath, "encoder.joblib"))
        self.drawdown_model.save_model(os.path.join(dirpath, "drawdown_model.json"))
        self.recovery_model.save_model(os.path.join(dirpath, "recovery_model.json"))

    def load(self, dirpath: str) -> None:
        self.encoder = joblib.load(os.path.join(dirpath, "encoder.joblib"))
        self.drawdown_model.load_model(os.path.join(dirpath, "drawdown_model.json"))
        self.recovery_model.load_model(os.path.join(dirpath, "recovery_model.json"))
        self.is_fitted = True
