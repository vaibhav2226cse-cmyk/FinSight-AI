"""
Production-grade Technical Analysis Indicators Engine.
Optimised with vectorized NumPy and Pandas for high throughput and zero lookahead bias.
"""

from typing import Dict, Any, Optional, Union
import numpy as np
import pandas as pd


class TechnicalIndicatorEngine:
    """
    Computes a comprehensive suite of financial technical indicators.
    Expects DataFrame with standard columns: ['open', 'high', 'low', 'close', 'volume'].
    """

    @staticmethod
    def _validate_columns(df: pd.DataFrame, required: list) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

    # =========================================================================
    # Trend Indicators
    # =========================================================================

    @staticmethod
    def sma(series: pd.Series, window: int = 20) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=window, min_periods=window).mean()

    @staticmethod
    def ema(series: pd.Series, window: int = 20, span: Optional[float] = None) -> pd.Series:
        """Exponential Moving Average."""
        s = span if span is not None else float(window)
        return series.ewm(span=s, adjust=False).mean()

    @staticmethod
    def wma(series: pd.Series, window: int = 20) -> pd.Series:
        """Weighted Moving Average."""
        weights = np.arange(1, window + 1)
        return series.rolling(window).apply(lambda prices: np.dot(prices, weights) / weights.sum(), raw=True)

    @classmethod
    def dema(cls, series: pd.Series, window: int = 20) -> pd.Series:
        """Double Exponential Moving Average: 2*EMA - EMA(EMA)."""
        ema1 = cls.ema(series, window=window)
        ema2 = cls.ema(ema1, window=window)
        return 2 * ema1 - ema2

    @classmethod
    def tema(cls, series: pd.Series, window: int = 20) -> pd.Series:
        """Triple Exponential Moving Average: 3*EMA - 3*EMA(EMA) + EMA(EMA(EMA))."""
        ema1 = cls.ema(series, window=window)
        ema2 = cls.ema(ema1, window=window)
        ema3 = cls.ema(ema2, window=window)
        return 3 * ema1 - 3 * ema2 + ema3

    @classmethod
    def macd(
        cls, series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> Dict[str, pd.Series]:
        """Moving Average Convergence Divergence."""
        ema_fast = cls.ema(series, window=fast)
        ema_slow = cls.ema(series, window=slow)
        macd_line = ema_fast - ema_slow
        signal_line = cls.ema(macd_line, window=signal)
        histogram = macd_line - signal_line
        return {
            "macd_line": macd_line,
            "macd_signal": signal_line,
            "macd_hist": histogram,
        }

    @staticmethod
    def adx(df: pd.DataFrame, window: int = 14) -> Dict[str, pd.Series]:
        """
        Average Directional Movement Index (ADX) with +DI and -DI.
        Measures trend strength independently of direction.
        """
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        tr_smooth = pd.Series(tr).ewm(alpha=1.0 / window, adjust=False).mean()
        plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / window, adjust=False).mean() / tr_smooth)
        minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / window, adjust=False).mean() / tr_smooth)

        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12))
        adx = dx.ewm(alpha=1.0 / window, adjust=False).mean()

        return {
            "adx": adx,
            "plus_di": plus_di,
            "minus_di": minus_di,
        }

    @staticmethod
    def aroon(df: pd.DataFrame, window: int = 25) -> Dict[str, pd.Series]:
        """Aroon Up, Aroon Down, and Aroon Oscillator."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low"])
        high_arr = df["high"].to_numpy(dtype=float)
        low_arr = df["low"].to_numpy(dtype=float)
        n = len(high_arr)
        w = window + 1

        aroon_up_arr = np.full(n, np.nan, dtype=float)
        aroon_down_arr = np.full(n, np.nan, dtype=float)
        if n >= w:
            h_win = np.lib.stride_tricks.sliding_window_view(high_arr, w)
            l_win = np.lib.stride_tricks.sliding_window_view(low_arr, w)
            aroon_up_arr[w - 1 :] = np.argmax(h_win, axis=1) / float(window) * 100.0
            aroon_down_arr[w - 1 :] = np.argmin(l_win, axis=1) / float(window) * 100.0

        aroon_up = pd.Series(aroon_up_arr, index=df.index)
        aroon_down = pd.Series(aroon_down_arr, index=df.index)
        oscillator = aroon_up - aroon_down

        return {
            "aroon_up": aroon_up,
            "aroon_down": aroon_down,
            "aroon_osc": oscillator,
        }

    @classmethod
    def supertrend(cls, df: pd.DataFrame, window: int = 10, multiplier: float = 3.0) -> Dict[str, pd.Series]:
        """
        Supertrend indicator for trend following and stop-loss placement.
        """
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        atr = cls.atr(df, window=window)
        hl2 = (df["high"] + df["low"]) / 2.0

        basic_upper = hl2 + (multiplier * atr)
        basic_lower = hl2 - (multiplier * atr)

        close = df["close"].values
        n = len(df)
        final_upper = np.full(n, np.nan)
        final_lower = np.full(n, np.nan)
        trend = np.ones(n)  # 1 = bullish, -1 = bearish

        b_upper = basic_upper.values
        b_lower = basic_lower.values

        for i in range(1, n):
            if np.isnan(b_upper[i]) or np.isnan(b_lower[i]):
                final_upper[i] = np.nan
                final_lower[i] = np.nan
                trend[i] = trend[i - 1]
                continue
            if np.isnan(final_upper[i - 1]) or np.isnan(final_lower[i - 1]):
                final_upper[i] = b_upper[i]
                final_lower[i] = b_lower[i]
                trend[i] = 1 if close[i] >= float(hl2.iloc[i]) else -1
                continue

            # Final upper band
            if b_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
                final_upper[i] = b_upper[i]
            else:
                final_upper[i] = final_upper[i - 1]

            # Final lower band
            if b_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
                final_lower[i] = b_lower[i]
            else:
                final_lower[i] = final_lower[i - 1]

            # Trend direction
            if trend[i - 1] == 1:
                if close[i] < final_lower[i]:
                    trend[i] = -1
                else:
                    trend[i] = 1
            else:
                if close[i] > final_upper[i]:
                    trend[i] = 1
                else:
                    trend[i] = -1

        supertrend_val = np.where(trend == 1, final_lower, final_upper)

        return {
            "supertrend": pd.Series(supertrend_val, index=df.index),
            "supertrend_direction": pd.Series(trend, index=df.index),
        }

    # =========================================================================
    # Momentum & Oscillators
    # =========================================================================

    @staticmethod
    def rsi(series: pd.Series, window: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI) using standard Wilder's smoothing.
        """
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

        rs = avg_gain / (avg_loss + 1e-12)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi

    @staticmethod
    def stochastic(df: pd.DataFrame, k_window: int = 14, d_window: int = 3) -> Dict[str, pd.Series]:
        """Stochastic Oscillator (%K and %D)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        low_min = df["low"].rolling(window=k_window).min()
        high_max = df["high"].rolling(window=k_window).max()

        k = 100 * ((df["close"] - low_min) / (high_max - low_min + 1e-12))
        d = k.rolling(window=d_window).mean()
        return {"stoch_k": k, "stoch_d": d}

    @staticmethod
    def williams_r(df: pd.DataFrame, window: int = 14) -> pd.Series:
        """Williams %R momentum indicator (-100 to 0)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        high_max = df["high"].rolling(window=window).max()
        low_min = df["low"].rolling(window=window).min()
        return -100 * ((high_max - df["close"]) / (high_max - low_min + 1e-12))

    @staticmethod
    def cci(df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Commodity Channel Index (CCI)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        tp_sma = tp.rolling(window=window).mean()
        tp_arr = tp.to_numpy(dtype=float)
        n = len(tp_arr)
        md_arr = np.full(n, np.nan, dtype=float)
        if n >= window:
            win = np.lib.stride_tricks.sliding_window_view(tp_arr, window)
            means = win.mean(axis=1, keepdims=True)
            md_arr[window - 1 :] = np.mean(np.abs(win - means), axis=1)
        mean_dev = pd.Series(md_arr, index=df.index)
        return (tp - tp_sma) / (0.015 * mean_dev + 1e-12)

    @staticmethod
    def roc(series: pd.Series, window: int = 12) -> pd.Series:
        """Price Rate of Change (ROC) in percentage."""
        return ((series - series.shift(window)) / (series.shift(window) + 1e-12)) * 100.0

    @staticmethod
    def mfi(df: pd.DataFrame, window: int = 14) -> pd.Series:
        """Money Flow Index (volume-weighted RSI)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close", "volume"])
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        raw_money_flow = tp * df["volume"]

        tp_diff = tp.diff()
        pos_flow = np.where(tp_diff > 0, raw_money_flow, 0.0)
        neg_flow = np.where(tp_diff < 0, raw_money_flow, 0.0)

        pos_sum = pd.Series(pos_flow, index=df.index).rolling(window=window).sum()
        neg_sum = pd.Series(neg_flow, index=df.index).rolling(window=window).sum()

        mfr = pos_sum / (neg_sum + 1e-12)
        mfi = 100.0 - (100.0 / (1.0 + mfr))
        return mfi

    # =========================================================================
    # Volatility Indicators
    # =========================================================================

    @staticmethod
    def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
        """Average True Range (ATR)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        return tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    @classmethod
    def bollinger_bands(
        cls, series: pd.Series, window: int = 20, num_std: float = 2.0
    ) -> Dict[str, pd.Series]:
        """Bollinger Bands (Upper, Middle, Lower, Bandwidth, %B)."""
        middle = cls.sma(series, window=window)
        std = series.rolling(window=window).std()
        upper = middle + (num_std * std)
        lower = middle - (num_std * std)
        bandwidth = (upper - lower) / (middle + 1e-12) * 100.0
        pct_b = (series - lower) / (upper - lower + 1e-12)

        return {
            "bb_upper": upper,
            "bb_middle": middle,
            "bb_lower": lower,
            "bb_bandwidth": bandwidth,
            "bb_pct_b": pct_b,
        }

    @classmethod
    def keltner_channels(
        cls, df: pd.DataFrame, ema_window: int = 20, atr_window: int = 10, multiplier: float = 2.0
    ) -> Dict[str, pd.Series]:
        """Keltner Channels based on EMA and ATR."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close"])
        middle = cls.ema(df["close"], window=ema_window)
        atr_val = cls.atr(df, window=atr_window)
        upper = middle + (multiplier * atr_val)
        lower = middle - (multiplier * atr_val)

        return {
            "kc_upper": upper,
            "kc_middle": middle,
            "kc_lower": lower,
        }

    @staticmethod
    def donchian_channels(df: pd.DataFrame, window: int = 20) -> Dict[str, pd.Series]:
        """Donchian Channels (20-day high/low breakout channel)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low"])
        upper = df["high"].rolling(window=window).max()
        lower = df["low"].rolling(window=window).min()
        middle = (upper + lower) / 2.0

        return {
            "donchian_upper": upper,
            "donchian_middle": middle,
            "donchian_lower": lower,
        }

    # =========================================================================
    # Volume Indicators
    # =========================================================================

    @staticmethod
    def obv(df: pd.DataFrame) -> pd.Series:
        """On-Balance Volume (OBV)."""
        TechnicalIndicatorEngine._validate_columns(df, ["close", "volume"])
        price_diff = df["close"].diff()
        direction = np.sign(price_diff).fillna(0)
        signed_volume = direction * df["volume"].fillna(0)
        return signed_volume.cumsum()

    @staticmethod
    def vwap(df: pd.DataFrame) -> pd.Series:
        """Volume Weighted Average Price (VWAP) - Cumulative or Rolling."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close", "volume"])
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        pv = tp * df["volume"].fillna(0)
        cum_pv = pv.cumsum()
        cum_v = df["volume"].fillna(0).cumsum()
        return cum_pv / (cum_v + 1e-12)

    @staticmethod
    def cmf(df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Chaikin Money Flow (CMF)."""
        TechnicalIndicatorEngine._validate_columns(df, ["high", "low", "close", "volume"])
        high, low, close, volume = df["high"], df["low"], df["close"], df["volume"]
        clv = ((close - low) - (high - close)) / (high - low + 1e-12)
        clv_vol = clv * volume

        return clv_vol.rolling(window=window).sum() / (volume.rolling(window=window).sum() + 1e-12)

    # =========================================================================
    # Master Computation Pipeline
    # =========================================================================

    @classmethod
    def compute_all(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes all standard technical indicators and appends them to a copy of df.
        Input df columns must include: ['open', 'high', 'low', 'close', 'volume'].
        """
        cls._validate_columns(df, ["open", "high", "low", "close", "volume"])
        result = df.copy()
        close = result["close"]

        # Moving Averages
        result["sma_20"] = cls.sma(close, 20)
        result["sma_50"] = cls.sma(close, 50)
        result["sma_200"] = cls.sma(close, 200)
        result["ema_12"] = cls.ema(close, 12)
        result["ema_26"] = cls.ema(close, 26)
        result["ema_50"] = cls.ema(close, 50)
        result["dema_20"] = cls.dema(close, 20)
        result["tema_20"] = cls.tema(close, 20)

        # MACD
        macd_dict = cls.macd(close)
        result["macd_line"] = macd_dict["macd_line"]
        result["macd_signal"] = macd_dict["macd_signal"]
        result["macd_hist"] = macd_dict["macd_hist"]

        # RSI & Momentum
        result["rsi_14"] = cls.rsi(close, 14)
        result["roc_10"] = cls.roc(close, 10)
        result["williams_r_14"] = cls.williams_r(result, 14)
        result["cci_20"] = cls.cci(result, 20)
        result["mfi_14"] = cls.mfi(result, 14)

        # Stochastics
        stoch_dict = cls.stochastic(result)
        result["stoch_k"] = stoch_dict["stoch_k"]
        result["stoch_d"] = stoch_dict["stoch_d"]

        # Volatility
        bb_dict = cls.bollinger_bands(close)
        result["bb_upper"] = bb_dict["bb_upper"]
        result["bb_middle"] = bb_dict["bb_middle"]
        result["bb_lower"] = bb_dict["bb_lower"]
        result["bb_bandwidth"] = bb_dict["bb_bandwidth"]
        result["bb_pct_b"] = bb_dict["bb_pct_b"]

        result["atr_14"] = cls.atr(result, 14)

        kc_dict = cls.keltner_channels(result)
        result["kc_upper"] = kc_dict["kc_upper"]
        result["kc_middle"] = kc_dict["kc_middle"]
        result["kc_lower"] = kc_dict["kc_lower"]

        don_dict = cls.donchian_channels(result)
        result["donchian_upper"] = don_dict["donchian_upper"]
        result["donchian_middle"] = don_dict["donchian_middle"]
        result["donchian_lower"] = don_dict["donchian_lower"]

        # Trend & Directional
        adx_dict = cls.adx(result)
        result["adx_14"] = adx_dict["adx"]
        result["plus_di"] = adx_dict["plus_di"]
        result["minus_di"] = adx_dict["minus_di"]

        aroon_dict = cls.aroon(result)
        result["aroon_up"] = aroon_dict["aroon_up"]
        result["aroon_down"] = aroon_dict["aroon_down"]
        result["aroon_osc"] = aroon_dict["aroon_osc"]

        st_dict = cls.supertrend(result)
        result["supertrend"] = st_dict["supertrend"]
        result["supertrend_dir"] = st_dict["supertrend_direction"]

        # Volume
        result["obv"] = cls.obv(result)
        result["vwap"] = cls.vwap(result)
        result["cmf_20"] = cls.cmf(result, 20)

        return result
