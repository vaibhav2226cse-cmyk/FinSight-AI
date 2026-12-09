"""
Financial Feature Engineering Pipeline.
Transforms raw OHLCV price series into normalized, leak-free feature matrices
for supervised ML and Deep Learning sequence modeling.
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine


class FeatureEngineeringPipeline:
    """
    Constructs stationarized, normalized feature matrices with zero lookahead bias.
    """

    def __init__(self, forward_horizons: Optional[List[int]] = None):
        self.horizons = forward_horizons or [1, 5, 21, 42, 63]
        self.scaler = RobustScaler()
        self.feature_columns: List[str] = []
        self.is_fitted = False

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates stationarized technical and price-action features.
        All inputs are lagged or contemporaneous at bar close.
        """
        # Ensure technical indicators are computed
        tech_df = TechnicalIndicatorEngine.compute_all(df)
        feats = pd.DataFrame(index=tech_df.index)

        # 1. Price Momentum & Lagged Returns (short + medium quarterly context)
        close = tech_df["close"]
        for lag in [1, 2, 3, 5, 10, 21, 63]:
            feats[f"ret_lag_{lag}"] = close.pct_change(lag) * 100.0

        # 2. Moving Average Ratios & 200-SMA Multi-Month Slope (Stationary trend distance)
        feats[f"ratio_close_sma20"] = (close / (tech_df["sma_20"] + 1e-12)) - 1.0
        feats[f"ratio_close_sma50"] = (close / (tech_df["sma_50"] + 1e-12)) - 1.0
        feats[f"ratio_close_sma200"] = (close / (tech_df["sma_200"] + 1e-12)) - 1.0
        feats[f"ratio_ema12_ema26"] = (tech_df["ema_12"] / (tech_df["ema_26"] + 1e-12)) - 1.0
        feats["sma200_slope_21d"] = (tech_df["sma_200"] / (tech_df["sma_200"].shift(21) + 1e-12)) - 1.0

        # 3. Oscillators & Volatility (Already stationary)
        feats["rsi_14_norm"] = (tech_df["rsi_14"] - 50.0) / 50.0  # Normalized to [-1, 1]
        feats["stoch_k_norm"] = (tech_df["stoch_k"] - 50.0) / 50.0
        feats["stoch_d_norm"] = (tech_df["stoch_d"] - 50.0) / 50.0
        feats["bb_pct_b"] = tech_df["bb_pct_b"] - 0.5  # Centered around 0
        feats["bb_bandwidth"] = tech_df["bb_bandwidth"]
        feats["atr_norm"] = tech_df["atr_14"] / (close + 1e-12) * 100.0
        feats["adx_14"] = tech_df["adx_14"] / 100.0
        feats["adx_diff"] = (tech_df["plus_di"] - tech_df["minus_di"]) / 100.0
        feats["supertrend_dir"] = tech_df["supertrend_dir"]

        # 4. Volume Features
        if "volume" in tech_df.columns and (tech_df["volume"] > 0).any():
            vol = tech_df["volume"]
            vol_ma20 = vol.rolling(20).mean()
            feats["vol_ratio_ma20"] = (vol / (vol_ma20 + 1e-12)) - 1.0
            feats["cmf_20"] = tech_df["cmf_20"]
        else:
            feats["vol_ratio_ma20"] = 0.0
            feats["cmf_20"] = 0.0

        # 5. Volatility Shock & Seasonality Features
        daily_ret = tech_df["close"].pct_change() * 100.0
        roll_vol_21 = daily_ret.rolling(21).std()
        roll_vol_63 = daily_ret.rolling(63).std()
        feats["vol_ratio_short_long"] = (roll_vol_21 / (roll_vol_63 + 1e-12)) - 1.0

        if "trade_date" in df.columns:
            dt_idx = pd.to_datetime(df["trade_date"], errors="coerce")
            month_num = dt_idx.dt.month.fillna(6).astype(float)
            feats["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0).values
            feats["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0).values
        else:
            feats["month_sin"] = 0.0
            feats["month_cos"] = 0.0

        return feats

    def build_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates forward returns and binary direction targets (1 = Up, 0 = Down).
        Targets are strictly forward-looking; MUST be dropped during real-time inference.
        """
        close = df["close"]
        targets = pd.DataFrame(index=df.index)

        for h in self.horizons:
            # Forward return: (Price_{t+h} - Price_t) / Price_t
            fwd_ret = (close.shift(-h) / close - 1.0) * 100.0
            targets[f"target_ret_{h}d"] = fwd_ret
            targets[f"target_dir_{h}d"] = (fwd_ret > 0).astype(int)

        return targets

    def prepare_dataset(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepares aligned (X, y) dataset with all NaN rows cleaned.
        """
        X = self.build_features(df)
        y = self.build_targets(df)

        # Merge and drop NaNs
        combined = pd.concat([X, y], axis=1).dropna()
        feature_cols = [c for c in X.columns]
        target_cols = [c for c in y.columns]

        clean_X = combined[feature_cols]
        clean_y = combined[target_cols]

        self.feature_columns = feature_cols
        return clean_X, clean_y

    def train_test_split_chronological(
        self, X: pd.DataFrame, y: pd.DataFrame, train_ratio: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Strict chronological train/test split to eliminate lookahead bias.
        """
        split_idx = int(len(X) * train_ratio)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        return X_train, X_test, y_train, y_test

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fits scaler on training set and transforms."""
        self.is_fitted = True
        return self.scaler.fit_transform(X)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforms validation or test set using fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before transforming.")
        return self.scaler.transform(X)
