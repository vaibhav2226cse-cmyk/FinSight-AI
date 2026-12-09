"""
AI Critical Percentage & Investment Suggestion Engine (Macro-Aware & Calibrated).

Computes a unified Critical Percentage per market:
    0%   = Highest profit opportunity (safest, strongest bullish alignment)
    100% = Highest loss risk (bear/crisis, liquidity tightening, or extreme downtrend)

Evaluates BOTH:
  1. Pre-trained AI models trained on multi-decade historical candle bars & crisis impacts
     (Bi-LSTM + Attention TrendPredictor, GMM MarketRegimeClassifier,
      Isolation Forest MarketAnomalyDetector, XGBoost EventImpactPredictor)
  2. Current live market candles + Section 4 Shared Macro Regime
     (VIX, US 10Y Treasury Yield, DXY Dollar Index, USD/INR, Copper industrial cycle)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from services.analytics_engine.macro.macro_signals import MacroSignalEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.ml_engine.models.monthly_outlook import compute_three_month_outlook
from services.ml_engine.serving.model_registry import (
    ModelRegistryService,
    sanitize_positive_price_series,
)

logger = logging.getLogger("finsight.command_center.critical_scorer")


def suggestion_from_critical_pct(critical_pct: float) -> Dict[str, Any]:
    """Map Critical % (0 safest -> 100 riskiest) into Buy, Hold, and Withdraw guidance."""
    if critical_pct <= 24.0:
        return {
            "action": "STRONG INVEST",
            "badge": "Strong Profit Opportunity — Consider Buying / Overweighting (0% Withdraw)",
            "short_call": "STRONG INVEST / ADD",
            "withdraw_pct": 0,
            "withdraw_call": "HOLD / ACCUMULATE (0% Withdraw)",
            "color": "#00C853",
            "bg": "rgba(0, 200, 83, 0.14)",
        }
    if critical_pct <= 39.0:
        return {
            "action": "INVEST",
            "badge": "Favorable Trend — Buy or Hold Core Allocation (0% Withdraw)",
            "short_call": "INVEST / HOLD CORE",
            "withdraw_pct": 0,
            "withdraw_call": "HOLD CORE (0% Withdraw)",
            "color": "#4CAF50",
            "bg": "rgba(76, 175, 80, 0.14)",
        }
    if critical_pct <= 59.0:
        return {
            "action": "WAIT / HOLD",
            "badge": "Mixed Signals — Pause New Buys • Trim ~30% High-Beta Holdings",
            "short_call": "HOLD / PARTIAL TRIM",
            "withdraw_pct": 30,
            "withdraw_call": "PARTIAL WITHDRAW (Trim 30–40% High-Beta)",
            "color": "#FFB300",
            "bg": "rgba(255, 179, 0, 0.14)",
        }
    if critical_pct <= 74.0:
        return {
            "action": "DO NOT INVEST",
            "badge": "High Loss Risk — Withdraw 50–80% Capital to Treasury / Safe Haven",
            "short_call": "WITHDRAW FUNDS (TRIM 50–80%)",
            "withdraw_pct": 75,
            "withdraw_call": "WITHDRAW 50–80% TO TREASURY CASH",
            "color": "#FF5722",
            "bg": "rgba(255, 87, 34, 0.14)",
        }
    return {
        "action": "STAY AWAY",
        "badge": "Critical Loss Risk — Withdraw 100% Long Funds to Capital Preservation",
        "short_call": "WITHDRAW ALL FUNDS (100% EXIT)",
        "withdraw_pct": 100,
        "withdraw_call": "WITHDRAW 100% (FULL EXIT TO CASH)",
        "color": "#F44336",
        "bg": "rgba(244, 67, 54, 0.18)",
    }


def compute_short_alpha_signal(
    asset_id: str,
    category: str,
    critical_pct: float,
    tech_metrics: Dict[str, Any],
    macro_metrics: Dict[str, Any],
) -> Dict[str, str]:
    """
    Evaluate dedicated early-breakdown Short-Alpha signals validated strictly OOS (2022-2026):
      - S1 (Crypto Early Bear): <20/50-SMA, ST Bear, MACD-, ADX>=18, RSI 36-56 (57.2% 21D Win, +1.61% net)
      - S2 (Structural Death-Trend Non-Oversold): 50<200-SMA, <50-SMA, ST Bear, MACD<Sig, RSI 36-52, VIX<30
        (Crypto 10D: 51.4% Win, 1:1.43 R:R, +1.89% net; Equity Death-Trend 21D: 52.3% Win, +0.09% net)
      - Squeeze Blocker: avoids shorting oversold panic bottoms (Crit>=65, RSI<36, or VIX>=30),
        where strict OOS shorting yielded 20.0% Win / -5.03% avg return.
    """
    if asset_id == "asset_indiavix":
        return {
            "status": "NOT_SHORTABLE",
            "label": "VOLATILITY GAUGE ONLY",
            "color": "#94A3B8",
            "reason": "Volatility gauge excluded from directional short-selling execution.",
            "oos_note": "Signal reference gauge only",
        }

    above_20 = tech_metrics.get("above_20")
    above_50 = tech_metrics.get("above_50")
    death_cross = tech_metrics.get("death_cross")
    st_bull = tech_metrics.get("supertrend_bull")
    macd_bearish = tech_metrics.get("macd_bearish")
    macd_hist_neg = tech_metrics.get("macd_hist_neg")
    rsi = tech_metrics.get("rsi_14")
    adx = tech_metrics.get("adx_14")
    vix = macro_metrics.get("vix") if macro_metrics else None

    vix_calm = vix is None or float(vix) < 30.0
    rsi_val = float(rsi) if rsi is not None else None
    adx_val = float(adx) if adx is not None else 0.0

    # S2: Structural Death-Trend Non-Oversold (50-SMA < 200-SMA, <50-SMA, ST Bear, MACD<Sig, RSI 36-52, VIX<30)
    is_s2 = bool(
        death_cross
        and above_50 is False
        and st_bull is False
        and macd_bearish
        and rsi_val is not None
        and 36.0 <= rsi_val <= 52.0
        and vix_calm
    )
    if is_s2:
        if category == "CRYPTO":
            return {
                "status": "SHORT_ACTIVE",
                "label": "SHORT SELL / BEAR HEDGE (10D–21D)",
                "color": "#F43F5E",
                "reason": (
                    f"Structural Crypto Death-Trend (50<200-SMA, ST Bear, MACD-, RSI {rsi_val:.1f} non-oversold, VIX calm)."
                ),
                "oos_note": "2022–2026 Crypto S2b OOS: 51.4% Win | 1:1.43 R:R (+1.89%/trade)",
            }
        if category == "INDEX":
            return {
                "status": "SHORT_ACTIVE",
                "label": "TACTICAL SHORT / BEAR HEDGE (21D)",
                "color": "#F43F5E",
                "reason": (
                    f"Equity Death-Trend breakdown (50<200-SMA, ST Bear, RSI {rsi_val:.1f} non-oversold, VIX<30)."
                ),
                "oos_note": "2022–2026 Equity S2 OOS: 52.3% Win (+0.09% net after 30 bps)",
            }
        return {
            "status": "SHORT_WATCH",
            "label": "BEAR HEDGE WATCH (Withdraw Preferred)",
            "color": "#FB923C",
            "reason": (
                f"Death-Trend setup active (RSI {rsi_val:.1f}), but Commodity supply spikes make shorting noisy — prefer cash withdrawal."
            ),
            "oos_note": "2022–2026 Commodity S2 OOS: -0.37% to -1.01% mean — exit longs preferred",
        }

    # S1: Crypto Early Bear Momentum (works even before 50/200-SMA Death Cross completes)
    is_s1_crypto = bool(
        category == "CRYPTO"
        and above_20 is False
        and above_50 is False
        and st_bull is False
        and macd_bearish
        and macd_hist_neg
        and adx_val >= 18.0
        and rsi_val is not None
        and 36.0 <= rsi_val <= 56.0
        and vix_calm
    )
    if is_s1_crypto:
        return {
            "status": "SHORT_ACTIVE",
            "label": "SHORT SELL / PERP HEDGE (10D–21D)",
            "color": "#F43F5E",
            "reason": (
                f"Early Crypto Bear Momentum (<20/50-SMA, ST Bear, ADX {adx_val:.1f}, RSI {rsi_val:.1f} non-oversold)."
            ),
            "oos_note": "2022–2026 Crypto S1 OOS: 57.2% 21D Win (+1.61%/trade)",
        }

    # Capitulation / Squeeze Blocker
    is_oversold_or_panic = (rsi_val is not None and rsi_val < 36.0) or (vix is not None and float(vix) >= 30.0)
    if critical_pct >= 65.0 or (above_50 is False and is_oversold_or_panic):
        return {
            "status": "AVOID_SHORT_SQUEEZE",
            "label": "DO NOT SHORT — SQUEEZE RISK",
            "color": "#F59E0B",
            "reason": (
                "Stressed / oversold conditions risk sharp relief bounces. Withdraw long funds to cash instead of opening shorts."
            ),
            "oos_note": "2022–2026 Panic Short OOS: 20.0% Win (-5.03% avg) — exit longs only",
        }

    return {
        "status": "NO_SHORT",
        "label": "NO SHORT SIGNAL",
        "color": "#94A3B8",
        "reason": "No validated early-breakdown bear trend active; maintain Long / Core Hold bias.",
        "oos_note": "Wait for non-oversold trend break before shorting",
    }


def _compute_scorer_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly the indicators needed for scoring (faster than full compute_all)."""
    close = df["close"]
    out = pd.DataFrame(index=df.index)
    out["sma_20"] = TechnicalIndicatorEngine.sma(close, 20)
    out["sma_50"] = TechnicalIndicatorEngine.sma(close, 50)
    out["sma_200"] = TechnicalIndicatorEngine.sma(close, 200)

    macd_d = TechnicalIndicatorEngine.macd(close)
    out["macd_line"] = macd_d["macd_line"]
    out["macd_signal"] = macd_d["macd_signal"]
    out["macd_hist"] = macd_d["macd_hist"]

    out["rsi_14"] = TechnicalIndicatorEngine.rsi(close, 14)
    bb_d = TechnicalIndicatorEngine.bollinger_bands(close)
    out["bb_pct_b"] = bb_d["bb_pct_b"]

    out["atr_14"] = TechnicalIndicatorEngine.atr(df, 14)
    adx_d = TechnicalIndicatorEngine.adx(df)
    out["adx_14"] = adx_d["adx"]

    st_d = TechnicalIndicatorEngine.supertrend(df)
    out["supertrend"] = st_d["supertrend"]
    out["supertrend_dir"] = st_d["supertrend_direction"]
    return out


def _compute_technical_risk(
    df: pd.DataFrame, live_price: float, category: str = "INDEX", asset_id: str = ""
) -> Tuple[float, Dict[str, Any], List[str]]:
    """
    Evaluate category-specific technical structure & entry timing on merged candles.
    Balances trend protection (avoiding sustained bear markets) with pullback discipline
    (avoiding top-chasing on Indexes/Commodities and panic-bottom false alarms).
    """
    if len(df) < 20:
        if len(df) >= 2:
            ret_total = (float(df["close"].iloc[-1]) / float(df["close"].iloc[0]) - 1.0) * 100.0
            score = max(20.0, min(80.0, 50.0 - ret_total * 4.0))
            return round(score, 1), {"mode": "intraday_fallback"}, [
                f"Short-term move {ret_total:+.2f}% across {len(df)} available bars (limited daily history)."
            ]
        return 50.0, {"mode": "minimal"}, ["Only latest live quote available; waiting for more candle history."]

    tech_slice = df.tail(260).copy()
    if tech_slice["open"].isna().any():
        tech_slice["open"] = tech_slice["open"].fillna(tech_slice["close"])
    if tech_slice["high"].isna().any():
        tech_slice["high"] = tech_slice["high"].fillna(tech_slice["close"])
    if tech_slice["low"].isna().any():
        tech_slice["low"] = tech_slice["low"].fillna(tech_slice["close"])

    tech_df = _compute_scorer_indicators(tech_slice)
    last = tech_df.iloc[-1]

    components: List[Tuple[float, float]] = []
    reasons: List[str] = []

    sma20 = last.get("sma_20")
    sma50 = last.get("sma_50")
    sma200 = last.get("sma_200")
    supertrend = last.get("supertrend")
    st_dir = last.get("supertrend_dir")
    rsi = last.get("rsi_14")
    macd_hist = last.get("macd_hist")
    macd_line = last.get("macd_line")
    macd_sig = last.get("macd_signal")
    adx = last.get("adx_14")
    bb_pct_b = last.get("bb_pct_b")
    atr = last.get("atr_14")

    above_20 = bool(pd.notnull(sma20) and live_price > float(sma20))
    above_50 = bool(pd.notnull(sma50) and live_price > float(sma50))
    above_200 = bool(pd.notnull(sma200) and live_price > float(sma200))
    is_st_bull = bool(pd.notnull(st_dir) and float(st_dir) > 0)
    stretch_20 = ((live_price / float(sma20) - 1.0) * 100.0) if (pd.notnull(sma20) and float(sma20) > 0) else 0.0

    primary_uptrend = above_200 or (pd.isna(sma200) and above_50)

    # 1. Structural Trend Score (42%)
    trend_votes: List[float] = []
    is_vol_index = asset_id == "asset_indiavix"
    if is_vol_index:
        # Mean-reverting volatility index: compressed vol below SMA/14.5 has higher upside odds; VIX spikes revert down
        if pd.notnull(sma200):
            trend_votes.extend([26.0 if not above_200 else 74.0] * 2)
        if pd.notnull(sma50):
            trend_votes.append(28.0 if not above_50 else 70.0)
        if pd.notnull(sma20):
            trend_votes.append(30.0 if stretch_20 <= 0.0 else (78.0 if stretch_20 >= 12.0 else 56.0))
        if live_price <= 13.5:
            trend_votes.append(24.0)
            reasons.append(f"India VIX is compressed ({live_price:.2f}) — volatility historically expands from low baselines.")
        elif live_price >= 21.0:
            trend_votes.append(78.0)
            reasons.append(f"India VIX is elevated ({live_price:.2f}) — high mean-reversion pullback risk.")
    elif category == "INDEX":
        # Long-term secular trend weighted heavily; mild dip below SMA20 inside uptrend is healthy, not crisis
        if pd.notnull(sma200):
            trend_votes.extend([22.0 if above_200 else 78.0] * 2)
        if pd.notnull(sma50):
            trend_votes.append(28.0 if above_50 else 70.0)
        if pd.notnull(st_dir):
            trend_votes.append(25.0 if is_st_bull else 72.0)
        if pd.notnull(sma20):
            if above_200 and not above_20 and stretch_20 > -3.5:
                trend_votes.append(34.0)  # Healthy pullback near 20-SMA in uptrend
            else:
                trend_votes.append(26.0 if above_20 else 74.0)
    elif category == "CRYPTO":
        # Trend + disciplined pullback alignment protects against Crypto Winters without chasing tops
        if pd.notnull(sma20):
            trend_votes.append(24.0 if above_20 else 76.0)
        if pd.notnull(sma50):
            trend_votes.extend([24.0 if above_50 else 78.0] * 2)
        if pd.notnull(st_dir):
            trend_votes.append(20.0 if is_st_bull else 80.0)
        if pd.notnull(sma200):
            trend_votes.append(22.0 if above_200 else 78.0)
    else:
        # Commodities (Gold, Silver, Crude Oil WTI & Brent)
        if pd.notnull(sma50):
            trend_votes.extend([24.0 if above_50 else 76.0] * 2)
        if pd.notnull(sma200):
            trend_votes.append(24.0 if above_200 else 74.0)
        if pd.notnull(st_dir):
            trend_votes.append(22.0 if is_st_bull else 78.0)

    if pd.notnull(st_dir) and pd.notnull(supertrend):
        reasons.append(
            f"Live price is {'above' if is_st_bull else 'below'} Supertrend support ({float(supertrend):,.2f}) — "
            f"{'uptrend intact' if is_st_bull else 'downtrend pressure'}."
        )

    if trend_votes:
        trend_struct = float(np.mean(trend_votes))
        if pd.notnull(adx) and float(adx) > 25:
            amp = min(1.22, 1.0 + (float(adx) - 25.0) / 60.0)
            trend_struct = max(10.0, min(90.0, 50.0 + (trend_struct - 50.0) * amp))
        components.append((trend_struct, 0.42))

    # 2. Context-Aware Entry Timing (RSI + 20D Stretch) (30%)
    if pd.notnull(rsi):
        r_val = float(rsi)
        if is_vol_index:
            if r_val <= 38:
                r_score = 22.0
                reasons.append(f"India VIX RSI is oversold ({r_val:.1f}) — favorable vol-expansion setup.")
            elif r_val <= 50:
                r_score = 34.0 if live_price <= 16.5 else 50.0
            elif r_val <= 63:
                r_score = 58.0
            else:
                r_score = 82.0
                reasons.append(f"India VIX RSI is overheated ({r_val:.1f}) — spike tends to mean-revert downward.")
        elif category == "CRYPTO":
            if r_val < 30:
                r_score = 24.0 if primary_uptrend else 66.0
                if primary_uptrend:
                    reasons.append(f"Oversold Crypto pullback inside uptrend (RSI {r_val:.1f}) — rebound zone.")
            elif 30 <= r_val <= 58 and above_50:
                r_score = 26.0
                reasons.append(f"Constructive Crypto uptrend entry (RSI {r_val:.1f} above 50-SMA).")
            elif r_val <= 68:
                r_score = 52.0 if above_50 else 72.0
            else:
                r_score = 78.0
                reasons.append(f"Overheated Crypto rally (RSI {r_val:.1f}) — elevated pullback risk.")
        elif category == "INDEX":
            if r_val <= 34:
                r_score = 18.0 if primary_uptrend else 42.0
                reasons.append(f"RSI is oversold ({r_val:.1f}) — historically high 21D bounce odds.")
            elif r_val <= 50:
                r_score = 24.0 if (above_200 and (above_50 or is_st_bull)) else (36.0 if primary_uptrend else 58.0)
                if primary_uptrend:
                    reasons.append(f"Controlled pullback zone (RSI {r_val:.1f}) inside long-term uptrend.")
            elif r_val <= 65:
                r_score = 34.0 if stretch_20 < 3.0 else 54.0
                reasons.append(f"RSI is constructive at {r_val:.1f}.")
            elif r_val <= 73:
                r_score = 66.0
                reasons.append(f"RSI is getting stretched ({r_val:.1f}) — higher short-term pullback risk.")
            else:
                r_score = 82.0
                reasons.append(f"RSI is overbought ({r_val:.1f}) — avoid chasing tops.")
        else:
            if r_val < 33:
                r_score = 28.0 if primary_uptrend else 54.0
                reasons.append(f"RSI is oversold ({r_val:.1f}).")
            elif 33 <= r_val <= 63:
                r_score = 28.0 if primary_uptrend else 58.0
            elif r_val <= 73:
                r_score = 54.0
            else:
                r_score = 76.0
                reasons.append(f"RSI overbought ({r_val:.1f}) — elevated pullback risk.")
        components.append((r_score, 0.30))

    # 3. MACD Momentum Turning Points (20%)
    if pd.notnull(macd_line) and pd.notnull(macd_sig):
        bullish_cross = float(macd_line) > float(macd_sig)
        macd_hist_val = float(macd_hist) if pd.notnull(macd_hist) else 0.0
        prev_hist = float(tech_df["macd_hist"].iloc[-2]) if len(tech_df) >= 2 and pd.notnull(tech_df["macd_hist"].iloc[-2]) else macd_hist_val
        improving = macd_hist_val > prev_hist
        if bullish_cross and improving:
            m_score = 24.0
            reasons.append("MACD momentum is positive and accelerating.")
        elif bullish_cross:
            m_score = 36.0
            reasons.append("MACD remains bullish above signal line.")
        elif not bullish_cross and improving:
            m_score = 46.0  # Downside pressure easing — avoid flagging recovery turns as high risk
            reasons.append("MACD downside momentum is easing toward stabilization.")
        else:
            m_score = 78.0
            reasons.append("MACD momentum is negative and weakening.")
        components.append((m_score, 0.20))

    # 4. Bollinger Band Position (8%)
    if pd.notnull(bb_pct_b):
        pct_b = float(bb_pct_b)
        if is_vol_index:
            if pct_b > 1.0:
                components.append((78.0, 0.08))
            elif pct_b < 0.10:
                components.append((24.0, 0.08))
            else:
                components.append((30.0 + pct_b * 42.0, 0.08))
        elif pct_b > 1.05:
            components.append((74.0 if category != "CRYPTO" else 58.0, 0.08))
        elif pct_b < 0.05:
            components.append((28.0 if primary_uptrend else 48.0, 0.08))
        else:
            components.append((30.0 + pct_b * 35.0, 0.08))

    w_sum = sum(w for _, w in components)
    tech_score = sum(s * w for s, w in components) / w_sum if w_sum > 0 else 50.0

    metrics = {
        "rsi_14": round(float(rsi), 1) if pd.notnull(rsi) else None,
        "adx_14": round(float(adx), 1) if pd.notnull(adx) else None,
        "supertrend": round(float(supertrend), 2) if pd.notnull(supertrend) else None,
        "supertrend_bull": is_st_bull if pd.notnull(st_dir) else None,
        "sma_20": round(float(sma20), 2) if pd.notnull(sma20) else None,
        "sma_50": round(float(sma50), 2) if pd.notnull(sma50) else None,
        "sma_200": round(float(sma200), 2) if pd.notnull(sma200) else None,
        "above_20": above_20,
        "above_50": above_50,
        "above_200": above_200 if pd.notnull(sma200) else primary_uptrend,
        "death_cross": bool(pd.notnull(sma50) and pd.notnull(sma200) and float(sma50) < float(sma200)),
        "macd_bearish": bool(pd.notnull(macd_line) and pd.notnull(macd_sig) and float(macd_line) < float(macd_sig)),
        "macd_hist_neg": bool(pd.notnull(macd_hist) and float(macd_hist) < 0.0),
        "atr_pct": round(float(atr) / live_price * 100.0, 2) if pd.notnull(atr) and live_price > 0 else None,
        "support_20d": round(float(tech_slice["low"].tail(20).min()), 2),
        "resistance_20d": round(float(tech_slice["high"].tail(20).max()), 2),
    }
    return round(float(max(5.0, min(95.0, tech_score))), 1), metrics, reasons


def _compute_volatility_risk(df: pd.DataFrame, category: str = "INDEX") -> Tuple[float, Dict[str, Any], List[str]]:
    """Evaluate drawdown, annualized 60D volatility, and Value-at-Risk severity over recent bars."""
    if len(df) < 10:
        return 50.0, {"max_drawdown_pct": 0.0, "var_95_pct": 0.0, "ann_vol_60d": 0.25}, []

    recent = sanitize_positive_price_series(df.tail(60).copy())
    if "daily_return" not in recent.columns:
        recent["daily_return"] = recent["close"].pct_change() * 100.0

    risk_prof = RiskMetricsEngine.comprehensive_risk_profile(recent["close"], recent["daily_return"])
    mdd = abs(float(risk_prof.get("max_drawdown", {}).get("max_drawdown_pct", 0.0)))
    var95 = abs(float(risk_prof.get("value_at_risk", {}).get("historical_var_95", 0.0)))
    sharpe = float(risk_prof.get("risk_adjusted_ratios", {}).get("sharpe_ratio", 0.0))

    rets_dec = recent["close"].pct_change().dropna()
    ann_factor = 365.0 if category == "CRYPTO" else 252.0
    ann_vol = float(rets_dec.std() * np.sqrt(ann_factor)) if len(rets_dec) >= 20 else 0.25

    peak_50 = float(df["high"].tail(50).max()) if "high" in df.columns else float(df["close"].tail(50).max())
    curr = float(df["close"].iloc[-1])
    dd_from_peak = ((peak_50 - curr) / peak_50 * 100.0) if peak_50 > 0 else 0.0

    score = 22.0 + min(38.0, mdd * 1.6) + min(26.0, var95 * 6.5)
    if sharpe > 0.8:
        score -= 10.0
    elif sharpe < -0.5:
        score += 10.0

    score = max(12.0, min(92.0, score))
    reasons = []
    if var95 >= 2.5 or mdd >= 15.0:
        reasons.append(f"Elevated swing risk: 60-day max drop {mdd:.1f}% (daily 95% VaR {var95:.1f}%).")

    return round(float(score), 1), {
        "max_drawdown_pct": round(-mdd, 2),
        "var_95_pct": round(var95, 2),
        "drawdown_from_peak_pct": round(-dd_from_peak, 2),
        "sharpe_60d": round(sharpe, 2),
        "ann_vol_60d": round(max(0.05, ann_vol), 4),
    }, reasons


def score_asset_with_ai(
    snapshot: Dict[str, Any],
    registry: ModelRegistryService,
) -> Dict[str, Any]:
    """
    Compute full AI Critical Percentage (0% safe opportunity -> 100% highest loss risk)
    combining pre-trained ML models, live technicals, and Section 4 shared macro signals.
    """
    asset_id = snapshot["asset_id"]
    category = snapshot.get("category", "INDEX")
    merged_df: pd.DataFrame = sanitize_positive_price_series(snapshot["merged_df"])
    intraday_df: pd.DataFrame = snapshot.get("intraday_5d_df", pd.DataFrame())
    macro_context: Optional[Dict[str, pd.DataFrame]] = snapshot.get("macro_context")
    live_price = float(snapshot["current_price"])

    tech_input_df = merged_df if len(merged_df) >= 20 else intraday_df
    tech_score, tech_metrics, tech_reasons = _compute_technical_risk(
        tech_input_df, live_price, category=category, asset_id=asset_id
    )
    vol_score, vol_metrics, vol_reasons = _compute_volatility_risk(tech_input_df, category=category)
    macro_score, macro_metrics, macro_reasons = MacroSignalEngine.compute_macro_risk(
        asset_id=asset_id, category=category, macro_context=macro_context
    )
    has_macro = bool(macro_metrics.get("available"))

    intel = {}
    has_full_ml = len(merged_df) >= 100
    if has_full_ml:
        intel = registry.get_asset_intelligence(
            asset_id=asset_id,
            storage=None,
            live_df=merged_df,
            asset_meta={"name": snapshot["name"], "category": category},
        )
        if "error" in intel:
            has_full_ml = False

    reasons: List[str] = []
    sub_scores: Dict[str, float] = {}
    weights: Dict[str, float] = {}

    if has_full_ml:
        # Category-tailored component weights (PDF Section 5: overlapping but non-identical asset drivers)
        if asset_id == "asset_indiavix":
            w_cfg = {"ai_trend": 0.22, "regime": 0.16, "technical": 0.38, "macro": 0.16, "anomaly": 0.04, "volatility": 0.04}
        elif category == "CRYPTO":
            w_cfg = {"ai_trend": 0.28, "regime": 0.22, "technical": 0.28, "volatility": 0.12, "anomaly": 0.06, "macro": 0.04}
        elif asset_id == "asset_gold":
            w_cfg = {"ai_trend": 0.24, "regime": 0.22, "technical": 0.26, "macro": 0.12, "anomaly": 0.08, "volatility": 0.08}
        elif category == "COMMODITY":
            w_cfg = {"ai_trend": 0.22, "regime": 0.20, "technical": 0.28, "macro": 0.18, "anomaly": 0.06, "volatility": 0.06}
        else:
            w_cfg = {"ai_trend": 0.20, "regime": 0.18, "technical": 0.34, "macro": 0.20, "anomaly": 0.04, "volatility": 0.04}

        # 1. LSTM AI Trend
        trend = intel.get("trend_forecast")
        if trend:
            p1 = float(trend["horizon_1d"]["prob_up"])
            p5 = float(trend["horizon_5d"]["prob_up"])
            ret5 = float(trend["horizon_5d"].get("expected_return_pct", 0.0))
            w_prob = 0.45 * p1 + 0.55 * p5
            lstm_score = 50.0 - (w_prob - 0.50) * 240.0 - float(np.clip(ret5 * 1.8, -10.0, 10.0))
            lstm_score = float(max(6.0, min(94.0, lstm_score)))
            trend_dir = "upward" if w_prob >= 0.53 else ("downward" if w_prob <= 0.47 else "mixed")
            reasons.append(
                f"Historical AI model sees {trend_dir} odds: {p1:.0%} up (1-day) / {p5:.0%} up (5-day)."
            )
            sub_scores["ai_trend"] = round(lstm_score, 1)
            weights["ai_trend"] = w_cfg["ai_trend"]
        else:
            trend = None

        # 2. GMM Regime Probability Risk
        regime_info = intel.get("regime_analysis", {})
        probs = regime_info.get("regime_probabilities", {})
        curr_regime = regime_info.get("current_regime", "SIDEWAYS_CONSOLIDATION")
        if probs:
            regime_score = (
                probs.get("BULL_TREND", 0.0) * 14.0
                + probs.get("SIDEWAYS_CONSOLIDATION", 0.0) * 46.0
                + probs.get("CORRECTION_PULLBACK", 0.0) * 68.0
                + probs.get("BEAR_CRISIS", 0.0) * 92.0
            )
        else:
            regime_score = {
                "BULL_TREND": 14.0,
                "SIDEWAYS_CONSOLIDATION": 46.0,
                "CORRECTION_PULLBACK": 68.0,
                "BEAR_CRISIS": 92.0,
            }.get(curr_regime, 50.0)

        regime_text = {
            "BULL_TREND": "Bull Trend (favorable uptrend environment)",
            "SIDEWAYS_CONSOLIDATION": "Sideways Consolidation (range-bound)",
            "CORRECTION_PULLBACK": "Correction Pullback (elevated caution)",
            "BEAR_CRISIS": "Bear / Crisis Regime (high downside danger)",
        }.get(curr_regime, curr_regime)
        reasons.append(f"Market regime is {regime_text}.")
        sub_scores["regime"] = round(float(regime_score), 1)
        weights["regime"] = w_cfg["regime"]

        # 3. Live Anomaly Risk
        anom = intel.get("anomaly_monitoring", {})
        alert_lvl = anom.get("alert_level", "INFO")
        anom_type = anom.get("anomaly_type", "NORMAL")
        raw_anom_score = float(anom.get("anomaly_score", 0.4))
        type_risk_map = {
            "PANIC_SELLOFF_FLASH_CRASH": 95.0,
            "BLACK_SWAN_OVERNIGHT_GAP": 84.0,
            "EXTREME_VOLATILITY_EXPANSION": 76.0,
            "EUPHORIC_MELT_UP": 68.0,
            "STATISTICAL_OUTLIER": 62.0,
            "NORMAL": max(12.0, min(35.0, raw_anom_score * 45.0)),
        }
        anomaly_score = type_risk_map.get(anom_type, 64.0 if alert_lvl in ("WARNING", "CRITICAL") else 24.0)
        if anom_type != "NORMAL":
            reasons.append(f"Live anomaly alert ({alert_lvl}): {anom_type.replace('_', ' ').title()}.")
        sub_scores["anomaly"] = round(float(anomaly_score), 1)
        weights["anomaly"] = w_cfg["anomaly"]

        # 4. Technicals + Volatility
        sub_scores["technical"] = tech_score
        weights["technical"] = w_cfg["technical"]
        sub_scores["volatility"] = vol_score
        weights["volatility"] = w_cfg["volatility"]

        # 5. Section 4 Shared Macro Regime
        if has_macro:
            sub_scores["macro"] = macro_score
            weights["macro"] = w_cfg["macro"]

        w_total = sum(weights.values())
        critical_pct = sum(sub_scores[k] * weights[k] for k in sub_scores) / w_total

        # Structural Crisis Guardrail (V4 calibrated):
        # Equities remain protected against genuine structural bear crises below 200-SMA without
        # triggering false 62% cash-dumps on mild uptrend pullbacks; Commodities/Crypto stay active.
        above_200 = bool(tech_metrics.get("above_200", True))
        st_bull = tech_metrics.get("supertrend_bull")
        rsi_v = tech_metrics.get("rsi_14")
        if asset_id != "asset_indiavix":
            if category == "INDEX":
                if not above_200 and st_bull is False and curr_regime == "BEAR_CRISIS" and (not has_macro or macro_score >= 56.0):
                    critical_pct = max(critical_pct, 72.0)
                    reasons.append("Structural equity bear-crisis alert: price below 200-SMA with bearish regime & macro stress.")
            else:
                if st_bull is False and curr_regime in ("BEAR_CRISIS", "CORRECTION_PULLBACK") and (rsi_v is None or rsi_v > 36):
                    if not has_macro or macro_score >= 54.0:
                        critical_pct = max(critical_pct, 64.0)

        # Panic crash guardrail
        if anom_type == "PANIC_SELLOFF_FLASH_CRASH" and alert_lvl == "CRITICAL":
            critical_pct = max(critical_pct, 78.0)
    else:
        sub_scores["technical"] = tech_score
        sub_scores["volatility"] = vol_score
        if has_macro:
            sub_scores["macro"] = macro_score
            critical_pct = 0.60 * tech_score + 0.20 * vol_score + 0.20 * macro_score
        else:
            critical_pct = 0.70 * tech_score + 0.30 * vol_score
        curr_regime = "LIMITED_HISTORY"
        alert_lvl = "INFO"
        anom_type = "NORMAL"
        trend = None
        reasons.append("Limited multi-year daily history available for this ticker; scored using live intraday trend.")

    reasons.extend(macro_reasons[:2])
    reasons.extend(tech_reasons[:2])
    reasons.extend(vol_reasons[:1])

    critical_pct = round(float(max(0.0, min(100.0, critical_pct))), 1)
    guidance = suggestion_from_critical_pct(critical_pct)
    short_alpha = compute_short_alpha_signal(
        asset_id=asset_id,
        category=category,
        critical_pct=critical_pct,
        tech_metrics=tech_metrics,
        macro_metrics=macro_metrics,
    )
    model_meta = intel.get("model_metadata", {}) if intel else {}
    monthly_fo_outlook = compute_three_month_outlook(
        asset_id=asset_id,
        category=category,
        live_price=live_price,
        df=merged_df,
        trend_forecast=trend if has_full_ml else None,
        analog_stats=model_meta.get("monthly_analog_stats"),
        regime=curr_regime,
        rsi_14=tech_metrics.get("rsi_14"),
        above_200=tech_metrics.get("above_200"),
        critical_pct=critical_pct,
    )

    return {
        "critical_pct": critical_pct,
        "action": guidance["action"],
        "badge": guidance["badge"],
        "short_call": guidance["short_call"],
        "withdraw_pct": guidance["withdraw_pct"],
        "withdraw_call": guidance["withdraw_call"],
        "short_alpha": short_alpha,
        "color": guidance["color"],
        "bg_color": guidance["bg"],
        "summary_line": " ".join(reasons[:2]),
        "reasons": reasons,
        "sub_scores": sub_scores,
        "weights": weights,
        "regime": curr_regime,
        "anomaly_level": alert_lvl if has_full_ml else "INFO",
        "anomaly_type": anom_type if has_full_ml else "NORMAL",
        "trend_forecast": trend if has_full_ml else None,
        "monthly_fo_outlook": monthly_fo_outlook,
        "model_metadata": model_meta,
        "technical_metrics": tech_metrics,
        "volatility_metrics": vol_metrics,
        "macro_metrics": macro_metrics,
        "stress_projection": intel.get("stress_test_projection") if intel else None,
    }
