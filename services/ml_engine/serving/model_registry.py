"""
Central Model Registry and Serving Engine.
Coordinates multi-model inference (Trend, Regime, Anomaly, Event Impact)
with disk artifact persistence for fast real-time serving.
"""

from typing import Dict, Any, Optional
import json
import os
import logging
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from services.data_ingestion.storage.db import StorageEngine
from services.ml_engine.features.feature_engineering import FeatureEngineeringPipeline
from services.ml_engine.models.trend_predictor import DEFAULT_HORIZONS, TrendPredictor
from services.ml_engine.models.event_impact_predictor import EventImpactPredictor
from services.ml_engine.models.regime_classifier import MarketRegimeClassifier
from services.ml_engine.models.anomaly_detector import MarketAnomalyDetector
from services.ml_engine.models.monthly_outlook import (
    build_monthly_analog_stats,
    compute_three_month_outlook,
)

logger = logging.getLogger("finsight.ml_registry")


def sanitize_positive_price_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace rare <= 0 settlement price glitches (e.g. WTI 2020-04-20 at -37.63)
    with valid adjacent closes so percentage returns and RobustScaler remain well-defined.
    """
    if df is None or df.empty or "close" not in df.columns:
        return df
    price_cols = [c for c in ("open", "high", "low", "close", "adj_close") if c in df.columns]
    if not (df["close"] <= 0).any():
        return df
    out = df.copy()
    bad = out["close"] <= 0
    out.loc[bad, price_cols] = np.nan
    out[price_cols] = out[price_cols].ffill().bfill()
    return out


class ModelRegistryService:
    """
    Manages lifecycle, disk persistence, caching, and serving for all AI/ML models.
    """

    def __init__(self, artifacts_dir: Optional[str] = None):
        default_dir = str(Path(__file__).resolve().parents[3] / "services" / "ml_engine" / "artifacts")
        self.artifacts_dir = artifacts_dir or os.getenv("MODEL_ARTIFACTS_DIR", default_dir)
        self.assets_dir = os.path.join(self.artifacts_dir, "assets")
        os.makedirs(self.assets_dir, exist_ok=True)

        self.event_predictor = EventImpactPredictor()
        self.regime_classifiers: Dict[str, MarketRegimeClassifier] = {}
        self.anomaly_detectors: Dict[str, MarketAnomalyDetector] = {}
        self.trend_predictors: Dict[str, TrendPredictor] = {}
        self.feature_pipelines: Dict[str, FeatureEngineeringPipeline] = {}
        self.asset_metadata: Dict[str, Dict[str, Any]] = {}

        # Auto-load pre-trained event impact predictor if available
        evt_path = os.path.join(self.artifacts_dir, "event_predictor")
        if os.path.exists(os.path.join(evt_path, "encoder.joblib")):
            try:
                self.event_predictor.load(evt_path)
            except Exception as exc:
                logger.warning(f"Failed loading saved event_predictor: {exc}")

    def _asset_artifact_dir(self, asset_id: str) -> str:
        return os.path.join(self.assets_dir, asset_id)

    def save_asset_bundle(self, asset_id: str, meta: Optional[Dict[str, Any]] = None) -> None:
        """Persist trained Regime, Anomaly, FeaturePipeline, and LSTM models for an asset."""
        asset_dir = self._asset_artifact_dir(asset_id)
        os.makedirs(asset_dir, exist_ok=True)

        if asset_id in self.regime_classifiers:
            self.regime_classifiers[asset_id].save(os.path.join(asset_dir, "regime"))
        if asset_id in self.anomaly_detectors:
            self.anomaly_detectors[asset_id].save(os.path.join(asset_dir, "anomaly"))
        if asset_id in self.feature_pipelines:
            joblib.dump(self.feature_pipelines[asset_id], os.path.join(asset_dir, "pipeline.joblib"))
        if asset_id in self.trend_predictors:
            pred = self.trend_predictors[asset_id]
            pred.save(os.path.join(asset_dir, "trend_lstm.pt"))
            bundle_meta = dict(meta or {})
            bundle_meta.update({
                "asset_id": asset_id,
                "input_dim": len(self.feature_pipelines[asset_id].feature_columns)
                if asset_id in self.feature_pipelines else bundle_meta.get("input_dim"),
                "seq_len": pred.seq_len,
                "horizons": list(pred.horizons),
                "saved_at": datetime.now().isoformat(),
            })
            self.asset_metadata[asset_id] = bundle_meta
            with open(os.path.join(asset_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(bundle_meta, f, indent=2)

    def load_asset_bundle(self, asset_id: str) -> bool:
        """Load saved per-asset models from disk into memory cache. Returns True if loaded."""
        asset_dir = self._asset_artifact_dir(asset_id)
        meta_path = os.path.join(asset_dir, "meta.json")
        if not os.path.exists(asset_dir):
            return False

        loaded_any = False
        try:
            regime_dir = os.path.join(asset_dir, "regime")
            if os.path.exists(os.path.join(regime_dir, "gmm.joblib")):
                clf = MarketRegimeClassifier()
                clf.load(regime_dir)
                self.regime_classifiers[asset_id] = clf
                loaded_any = True

            anomaly_dir = os.path.join(asset_dir, "anomaly")
            if os.path.exists(os.path.join(anomaly_dir, "iso_forest.joblib")):
                det = MarketAnomalyDetector()
                det.load(anomaly_dir)
                self.anomaly_detectors[asset_id] = det
                loaded_any = True

            pipe_path = os.path.join(asset_dir, "pipeline.joblib")
            lstm_path = os.path.join(asset_dir, "trend_lstm.pt")
            if os.path.exists(pipe_path) and os.path.exists(lstm_path) and os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                pipeline = joblib.load(pipe_path)
                input_dim = int(meta["input_dim"])
                seq_len = int(meta.get("seq_len", 21))
                horizons = tuple(int(h) for h in meta.get("horizons", (1, 5)))
                predictor = TrendPredictor(input_dim=input_dim, seq_len=seq_len, horizons=horizons)
                predictor.load(lstm_path)
                self.feature_pipelines[asset_id] = pipeline
                self.trend_predictors[asset_id] = predictor
                self.asset_metadata[asset_id] = meta
                loaded_any = True
        except Exception as exc:
            logger.warning(f"Failed loading model bundle for {asset_id}: {exc}")
            return False

        return loaded_any

    def train_asset_models(
        self,
        asset_id: str,
        df: pd.DataFrame,
        epochs: int = 6,
        batch_size: int = 256,
        evaluate_oos: bool = True,
        save_to_disk: bool = True,
    ) -> Dict[str, Any]:
        """Train and optionally evaluate & persist Regime, Anomaly, and LSTM models for one asset."""
        clean_df = sanitize_positive_price_series(df.dropna(subset=["close"]).copy())
        if len(clean_df) < 100:
            return {"asset_id": asset_id, "status": "skipped", "reason": f"Only {len(clean_df)} bars"}

        meta: Dict[str, Any] = {
            "trained_rows": int(len(clean_df)),
            "trained_until": str(clean_df["trade_date"].max())[:10]
            if "trade_date" in clean_df.columns else str(clean_df.index.max())[:10],
            "epochs": epochs,
        }

        # 1. Regime Classifier
        regime_clf = MarketRegimeClassifier()
        regime_clf.fit(clean_df)
        self.regime_classifiers[asset_id] = regime_clf

        # 2. Anomaly Detector
        anom_det = MarketAnomalyDetector()
        anom_det.fit(clean_df)
        self.anomaly_detectors[asset_id] = anom_det

        # 3. Pre-compute empirical multi-month analog stats (1M / 2M / 3M)
        meta["monthly_analog_stats"] = build_monthly_analog_stats(clean_df)

        # 4. Trend Predictor (Multi-Horizon LSTM: 1d, 5d, 21d, 42d, 63d; degrades cleanly on short series)
        active_horizons = list(DEFAULT_HORIZONS)
        pipeline = FeatureEngineeringPipeline(forward_horizons=active_horizons)
        clean_X, clean_y = pipeline.prepare_dataset(clean_df)
        if len(clean_X) < 100:
            active_horizons = [1, 5]
            pipeline = FeatureEngineeringPipeline(forward_horizons=active_horizons)
            clean_X, clean_y = pipeline.prepare_dataset(clean_df)

        if len(clean_X) >= 60:
            if evaluate_oos and len(clean_X) >= 400:
                X_tr, X_te, y_tr, y_te = pipeline.train_test_split_chronological(clean_X, clean_y, train_ratio=0.8)
                eval_pipe = FeatureEngineeringPipeline(forward_horizons=active_horizons)
                eval_pipe.feature_columns = list(clean_X.columns)
                X_tr_s = eval_pipe.fit_transform(X_tr)
                X_te_s = eval_pipe.transform(X_te)
                eval_pred = TrendPredictor(input_dim=X_tr_s.shape[1], seq_len=21, horizons=active_horizons)
                eval_pred.train_model(X_tr_s, y_tr, epochs=min(epochs, 5), batch_size=batch_size)
                eval_dict = {}
                for h in active_horizons:
                    if f"target_dir_{h}d" in y_te.columns:
                        eval_dict[f"dir_{h}d"] = y_te[f"target_dir_{h}d"].values
                seq_X_te, seq_y_te = eval_pred._create_sequences(X_te_s, eval_dict)
                import torch
                eval_pred.model.eval()
                with torch.no_grad():
                    bx = torch.tensor(seq_X_te, dtype=torch.float32).to(eval_pred.device)
                    out = eval_pred.model(bx)
                    for h in active_horizons:
                        if f"dir_{h}d" in seq_y_te and f"dir_{h}d_logit" in out:
                            preds = (torch.sigmoid(out[f"dir_{h}d_logit"]).cpu().numpy() >= 0.5).astype(int)
                            meta[f"oos_accuracy_{h}d"] = round(float(np.mean(preds == seq_y_te[f"dir_{h}d"])) * 100.0, 2)

            scaled_X = pipeline.fit_transform(clean_X)
            trend_pred = TrendPredictor(input_dim=scaled_X.shape[1], seq_len=21, horizons=active_horizons)
            trend_pred.train_model(scaled_X, clean_y, epochs=epochs, batch_size=batch_size)
            self.trend_predictors[asset_id] = trend_pred
            self.feature_pipelines[asset_id] = pipeline
            meta["input_dim"] = int(scaled_X.shape[1])
            meta["horizons"] = list(active_horizons)

        if save_to_disk:
            self.save_asset_bundle(asset_id, meta=meta)

        return {"asset_id": asset_id, "status": "trained", **meta}

    def train_all_models(
        self,
        storage: StorageEngine,
        epochs: int = 6,
        evaluate_oos: bool = False,
        save_to_disk: bool = True,
    ) -> Dict[str, Any]:
        """
        Trains, calibrates, and persists all models across historical DuckDB data.
        """
        logger.info("Starting global model training pipeline...")
        status: Dict[str, Any] = {}

        impact_df = storage.get_event_impacts()
        if not impact_df.empty:
            evt_res = self.event_predictor.train_from_duckdb(impact_df)
            evt_path = os.path.join(self.artifacts_dir, "event_predictor")
            self.event_predictor.save(evt_path)
            status["event_impact_predictor"] = evt_res

        assets = storage.get_assets()
        trained_assets = []
        asset_reports = []

        for asset in assets:
            asset_id = asset["id"]
            df = storage.get_prices(asset_id)
            if len(df) < 250:
                continue

            try:
                rep = self.train_asset_models(
                    asset_id, df, epochs=epochs, evaluate_oos=evaluate_oos, save_to_disk=save_to_disk
                )
                asset_reports.append(rep)
                if rep.get("status") == "trained":
                    trained_assets.append(asset_id)
            except Exception as e:
                logger.warning(f"Error training model for {asset_id}: {e}")

        status["trained_assets_count"] = len(trained_assets)
        status["trained_assets"] = trained_assets
        status["reports"] = asset_reports
        return status

    def _infer_trend(self, asset_id: str, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """Run LSTM trend prediction on the latest feature sequence (including live bars)."""
        if asset_id not in self.trend_predictors:
            return None

        pipeline = self.feature_pipelines[asset_id]
        trend_pred = self.trend_predictors[asset_id]

        recent_slice = df.tail(350).copy()
        feat_df = pipeline.build_features(recent_slice).dropna()
        if len(feat_df) < trend_pred.seq_len:
            feat_df = pipeline.build_features(df).dropna()
        if len(feat_df) < trend_pred.seq_len:
            return None

        scaled_X = pipeline.transform(feat_df)
        return trend_pred.predict_latest(scaled_X)

    def get_asset_intelligence(
        self,
        asset_id: str,
        storage: Optional[StorageEngine] = None,
        live_df: Optional[pd.DataFrame] = None,
        asset_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates full multi-model predictive intelligence for an asset.
        Uses pre-trained disk models when available and runs inference up to the
        latest bar (including live market bars if live_df is supplied).
        """
        if live_df is not None and not live_df.empty:
            df = live_df.copy()
        elif storage is not None:
            df = storage.get_prices(asset_id)
        else:
            return {"error": f"No storage or live_df provided for {asset_id}"}

        df = sanitize_positive_price_series(df.dropna(subset=["close"]).copy())
        if df.empty or len(df) < 60:
            return {"error": f"Insufficient price history for {asset_id}"}

        if asset_meta is None and storage is not None:
            asset_meta = storage.get_asset(asset_id)
        category = asset_meta.get("category", "Index") if asset_meta else "Index"

        if asset_id not in self.trend_predictors or asset_id not in self.regime_classifiers:
            self.load_asset_bundle(asset_id)

        # 1. Market Regime
        if asset_id not in self.regime_classifiers:
            regime_clf = MarketRegimeClassifier()
            regime_clf.fit(df)
            self.regime_classifiers[asset_id] = regime_clf
        else:
            regime_clf = self.regime_classifiers[asset_id]
        regime_data = regime_clf.get_current_regime(df)

        # 2. Anomaly Status
        if asset_id not in self.anomaly_detectors:
            anom_det = MarketAnomalyDetector()
            anom_det.fit(df)
            self.anomaly_detectors[asset_id] = anom_det
        else:
            anom_det = self.anomaly_detectors[asset_id]
        anomaly_data = anom_det.check_latest_bar(df)

        # 3. Trend Forecast
        trend_data = None
        if asset_id not in self.trend_predictors:
            fb_horizons = list(DEFAULT_HORIZONS)
            pipeline = FeatureEngineeringPipeline(forward_horizons=fb_horizons)
            clean_X, clean_y = pipeline.prepare_dataset(df)
            if len(clean_X) < 100:
                fb_horizons = [1, 5]
                pipeline = FeatureEngineeringPipeline(forward_horizons=fb_horizons)
                clean_X, clean_y = pipeline.prepare_dataset(df)
            if len(clean_X) >= 60:
                scaled_X = pipeline.fit_transform(clean_X)
                trend_pred = TrendPredictor(input_dim=scaled_X.shape[1], seq_len=21, horizons=fb_horizons)
                trend_pred.train_model(scaled_X, clean_y, epochs=5, batch_size=256)
                self.trend_predictors[asset_id] = trend_pred
                self.feature_pipelines[asset_id] = pipeline
                self.save_asset_bundle(asset_id, meta={"trained_rows": len(df), "epochs": 5, "horizons": fb_horizons})
                trend_data = self._infer_trend(asset_id, df)
        else:
            trend_data = self._infer_trend(asset_id, df)

        # 4. Crisis Event Stress Test Projections
        if not self.event_predictor.is_fitted and storage is not None:
            impact_df = storage.get_event_impacts()
            if not impact_df.empty:
                self.event_predictor.train_from_duckdb(impact_df)

        stress_severe = None
        if self.event_predictor.is_fitted:
            try:
                stress_severe = self.event_predictor.predict_impact(
                    event_category="Financial Crisis",
                    severity="Severe",
                    asset_category=category,
                    volatility_spike_ratio=2.0,
                )
            except Exception:
                stress_severe = None

        asset_meta_saved = self.asset_metadata.get(asset_id, {})
        monthly_outlook = compute_three_month_outlook(
            asset_id=asset_id,
            category=category,
            live_price=float(df["close"].iloc[-1]),
            df=df,
            trend_forecast=trend_data,
            analog_stats=asset_meta_saved.get("monthly_analog_stats"),
            regime=regime_data.get("current_regime", "SIDEWAYS_CONSOLIDATION"),
        )

        return {
            "asset_id": asset_id,
            "asset_name": asset_meta.get("name") if asset_meta else asset_id,
            "model_metadata": asset_meta_saved,
            "regime_analysis": regime_data,
            "anomaly_monitoring": anomaly_data,
            "trend_forecast": trend_data,
            "monthly_fo_outlook": monthly_outlook,
            "stress_test_projection": stress_severe,
        }
