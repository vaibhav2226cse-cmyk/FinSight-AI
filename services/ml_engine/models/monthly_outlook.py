"""
Month-by-Month (1M / 2M / 3M) Profit Timing & F&O Expiry Outlook Scorer.

Combines pre-trained multi-horizon Bi-LSTM forecasts (21d, 42d, 63d) with historical
regime-conditioned empirical statistics from multi-decade candle archives to tell traders
whether profit is most likely to arrive in Month 1 (Near), Month 2 (Next), or Month 3 (Far).

Enabled strictly for Buy / Hold (Critical Risk <= 59%) Stock Indexes & Commodities
(excluded for Cryptocurrencies and non-investable volatility gauges like India VIX).
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine

NON_ELIGIBLE_FO_CATEGORIES = {"CRYPTO"}
NON_ELIGIBLE_FO_ASSET_IDS = {"asset_indiavix"}
BUY_HOLD_MAX_CRITICAL_PCT = 59.0

MONTHLY_HORIZONS: Tuple[Tuple[int, int, str, str], ...] = (
    (1, 21, "1M (Near Expiry)", "~21 Trading Days"),
    (2, 42, "2M (Next Expiry)", "~42 Trading Days"),
    (3, 63, "3M (Far Expiry)", "~63 Trading Days"),
)


def is_fo_outlook_eligible(
    asset_id: str,
    category: str,
    critical_pct: Optional[float] = None,
) -> bool:
    """Return True only for non-crypto Stock Indexes & Commodities in Buy/Hold range."""
    cat_u = (category or "").upper()
    if cat_u in NON_ELIGIBLE_FO_CATEGORIES or asset_id in NON_ELIGIBLE_FO_ASSET_IDS:
        return False
    if critical_pct is not None and float(critical_pct) > BUY_HOLD_MAX_CRITICAL_PCT:
        return False
    return True


def _summarize_forward_slice(
    fwd_ret: pd.Series,
    fwd_dip: pd.Series,
    mask: pd.Series,
) -> Optional[Dict[str, Any]]:
    sub_ret = fwd_ret[mask].dropna()
    sub_dip = fwd_dip[mask].reindex(sub_ret.index).dropna()
    n = int(len(sub_ret))
    if n < 25:
        return None
    q25, med, q75 = np.percentile(sub_ret.values, [25.0, 50.0, 75.0])
    win_rate = float(np.mean(sub_ret.values > 0.0) * 100.0)
    typical_dip = float(np.percentile(sub_dip.values, 25.0)) if len(sub_dip) >= 20 else float(min(0.0, q25))
    return {
        "n": n,
        "win_rate_pct": round(win_rate, 1),
        "median_ret_pct": round(float(med), 2),
        "p25_ret_pct": round(float(q25), 2),
        "p75_ret_pct": round(float(q75), 2),
        "typical_dip_pct": round(float(typical_dip), 2),
    }


def build_monthly_analog_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Pre-compute regime-conditioned empirical 21D (1M), 42D (2M), and 63D (3M) forward
    profit distributions from historical candles for fast O(1) inference lookup.
    """
    if df is None or df.empty or len(df) < 120 or "close" not in df.columns:
        return {}

    clean = df.copy()
    clean = clean[clean["close"] > 0].reset_index(drop=True)
    if len(clean) < 120:
        return {}

    close = clean["close"].astype(float)
    for col in ("open", "high", "low"):
        if col not in clean.columns or clean[col].isna().any():
            clean[col] = clean.get(col, close).fillna(close)
    if "volume" not in clean.columns:
        clean["volume"] = 0.0

    tech_df = TechnicalIndicatorEngine.compute_all(clean)
    sma200 = tech_df["sma_200"]
    rsi14 = tech_df["rsi_14"]

    masks: Dict[str, pd.Series] = {
        "all": pd.Series(True, index=clean.index),
        "uptrend": close > sma200,
        "downtrend": close <= sma200,
        "oversold": rsi14 < 35.0,
        "healthy_rsi": (rsi14 >= 35.0) & (rsi14 <= 68.0),
        "overbought": rsi14 > 68.0,
    }

    months_series: Optional[pd.Series] = None
    if "trade_date" in clean.columns:
        months_series = pd.to_datetime(clean["trade_date"], errors="coerce").dt.month

    horizons_out: Dict[str, Any] = {}
    for _, h, _, _ in MONTHLY_HORIZONS:
        fwd_ret = (close.shift(-h) / close - 1.0) * 100.0
        low_s = clean["low"].astype(float)
        future_min = low_s.iloc[::-1].rolling(h, min_periods=h).min().iloc[::-1].shift(-1)
        fwd_dip = (future_min / close - 1.0) * 100.0

        buckets: Dict[str, Any] = {}
        for bname, bmask in masks.items():
            stat = _summarize_forward_slice(fwd_ret, fwd_dip, bmask.fillna(False))
            if stat:
                buckets[bname] = stat

        by_month: Dict[str, Any] = {}
        if months_series is not None:
            for m_num in range(1, 13):
                m_stat = _summarize_forward_slice(fwd_ret, fwd_dip, (months_series == m_num).fillna(False))
                if m_stat:
                    by_month[str(m_num)] = m_stat
        if by_month:
            buckets["by_entry_month"] = by_month

        horizons_out[str(h)] = buckets

    return {"horizons": horizons_out, "sample_bars": int(len(clean))}


def _select_empirical_bucket(
    h_buckets: Dict[str, Any],
    above_200: Optional[bool],
    rsi_14: Optional[float],
    entry_month: int,
) -> Dict[str, Any]:
    """Blend trend, RSI zone, all-history baseline, and seasonal calendar month stats."""
    all_stat = h_buckets.get("all") or {}
    trend_key = "uptrend" if above_200 is True else ("downtrend" if above_200 is False else "all")
    trend_stat = h_buckets.get(trend_key) or all_stat

    rsi_stat = all_stat
    if rsi_14 is not None:
        r_key = "oversold" if rsi_14 < 35.0 else ("overbought" if rsi_14 > 68.0 else "healthy_rsi")
        rsi_stat = h_buckets.get(r_key) or all_stat

    seasonal_stat = (h_buckets.get("by_entry_month") or {}).get(str(entry_month)) or trend_stat

    parts: List[Tuple[Dict[str, Any], float]] = [
        (trend_stat, 0.45),
        (rsi_stat, 0.25),
        (seasonal_stat, 0.20),
        (all_stat, 0.10),
    ]
    valid = [(s, w) for s, w in parts if s]
    if not valid:
        return {}
    w_sum = sum(w for _, w in valid)
    return {
        key: sum(float(s[key]) * w for s, w in valid) / w_sum
        for key in ("win_rate_pct", "median_ret_pct", "p25_ret_pct", "p75_ret_pct", "typical_dip_pct")
    }


def compute_three_month_outlook(
    asset_id: str,
    category: str,
    live_price: float,
    df: Optional[pd.DataFrame] = None,
    trend_forecast: Optional[Dict[str, Any]] = None,
    analog_stats: Optional[Dict[str, Any]] = None,
    regime: str = "SIDEWAYS_CONSOLIDATION",
    rsi_14: Optional[float] = None,
    above_200: Optional[bool] = None,
    critical_pct: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build structured 1M / 2M / 3M profit timing projection for Buy / Hold Indexes & Commodities.
    Returns None for Cryptos, India VIX, or High-Risk (Critical % > 59%) assets.
    """
    if live_price <= 0 or not is_fo_outlook_eligible(asset_id, category, critical_pct=critical_pct):
        return None

    stats = (
        analog_stats
        if (analog_stats and analog_stats.get("horizons"))
        else (build_monthly_analog_stats(df) if df is not None and not df.empty else {})
    )
    h_map = (stats or {}).get("horizons", {})
    entry_month = datetime.now().month
    if df is not None and not df.empty and "trade_date" in df.columns:
        try:
            entry_month = int(pd.Timestamp(df["trade_date"].iloc[-1]).month)
        except Exception:
            pass

    crit_adj = 0.0
    if critical_pct is not None:
        # Subtle alignment nudge: safer setup lifts odds slightly, elevated caution tempers them
        crit_adj = (42.0 - float(critical_pct)) * 0.14

    months_data: List[Dict[str, Any]] = []
    prev_cum_factor = 1.0

    for month_num, h_days, short_lbl, days_lbl in MONTHLY_HORIZONS:
        lstm_h = (trend_forecast or {}).get(f"horizon_{h_days}d")
        emp = _select_empirical_bucket(h_map.get(str(h_days), {}), above_200, rsi_14, entry_month)

        lstm_prob = float(lstm_h["prob_up"]) * 100.0 if lstm_h else None
        lstm_ret = float(lstm_h["expected_return_pct"]) if lstm_h else None

        if lstm_prob is not None and emp:
            prob_up = 0.55 * lstm_prob + 0.45 * emp["win_rate_pct"] + crit_adj
            raw_ret = 0.50 * lstm_ret + 0.50 * emp["median_ret_pct"]
            p25, p75 = emp["p25_ret_pct"], emp["p75_ret_pct"]
            typical_dip = emp["typical_dip_pct"]
            cum_ret = float(np.clip(raw_ret, p25 - 1.5, p75 + 1.5))
        elif lstm_prob is not None:
            prob_up = lstm_prob + crit_adj
            cum_ret = lstm_ret
            band = max(2.5, abs(cum_ret) * 1.3 + 2.5 * np.sqrt(month_num))
            p25, p75 = cum_ret - band, cum_ret + band
            typical_dip = -min(12.0, band * 0.7)
        elif emp:
            prob_up = emp["win_rate_pct"] + crit_adj
            cum_ret = emp["median_ret_pct"]
            p25, p75 = emp["p25_ret_pct"], emp["p75_ret_pct"]
            typical_dip = emp["typical_dip_pct"]
        else:
            return None

        prob_up = round(float(np.clip(prob_up, 18.0, 86.0)), 1)
        cum_ret = round(float(cum_ret), 2)
        cur_factor = max(0.25, 1.0 + cum_ret / 100.0)
        marginal_ret = round(((cur_factor / prev_cum_factor) - 1.0) * 100.0, 2)
        prev_cum_factor = cur_factor

        target_px = round(live_price * (1.0 + cum_ret / 100.0), 2)
        low_px = round(live_price * (1.0 + p25 / 100.0), 2)
        high_px = round(live_price * (1.0 + p75 / 100.0), 2)

        # Risk-adjusted F&O timing score: reward high odds + positive gain, penalize deep pre-expiry dips
        dip_penalty = 1.0 - min(0.45, abs(min(0.0, typical_dip)) / 25.0)
        score = (prob_up / 100.0) * max(0.0, cum_ret) * dip_penalty * (1.04 if month_num == 1 else (1.02 if month_num == 2 else 1.0))

        months_data.append({
            "month": month_num,
            "horizon_days": h_days,
            "label": short_lbl,
            "days_label": days_lbl,
            "prob_up_pct": prob_up,
            "cum_return_pct": cum_ret,
            "marginal_return_pct": marginal_ret,
            "target_price": target_px,
            "range_low_pct": round(float(p25), 2),
            "range_high_pct": round(float(p75), 2),
            "range_low_price": low_px,
            "range_high_price": high_px,
            "typical_dip_pct": round(float(typical_dip), 2),
            "hist_win_rate_pct": round(float(emp["win_rate_pct"]), 1) if emp else prob_up,
            "score": round(float(score), 4),
            "is_best": False,
        })

    favorable = [m for m in months_data if m["cum_return_pct"] > 0.25 and m["prob_up_pct"] >= 51.0]
    if favorable:
        best = max(favorable, key=lambda m: (m["score"], m["prob_up_pct"], m["cum_return_pct"]))
        best["is_best"] = True
        best_month = best["month"]
        best_label = best["label"]
        if best_month == 1:
            advice = (
                f"Best Profit Window: Month 1 (Near Expiry) — Strong early setup ({best['prob_up_pct']:.0f}% up odds, "
                f"est {best['cum_return_pct']:+.1f}% to {best['target_price']:,.2f}); near-month F&O captures initial move cleanly."
            )
        elif best_month == 2:
            advice = (
                f"Best Profit Window: Month 2 (Next Expiry) — Profit odds peak around 2 months ({best['prob_up_pct']:.0f}% up odds, "
                f"est {best['cum_return_pct']:+.1f}% to {best['target_price']:,.2f}); Next-Month F&O gives the trend room without near-expiry decay."
            )
        else:
            advice = (
                f"Best Profit Window: Month 3 (Far Expiry) — Trend needs 2–3 months to compound ({best['prob_up_pct']:.0f}% up odds, "
                f"est {best['cum_return_pct']:+.1f}% to {best['target_price']:,.2f}); prefer Far-Month Futures/Options over short-term calls."
            )
    else:
        best_month = 0
        best_label = "WAIT / MIXED"
        m2 = months_data[1]
        advice = (
            f"Wait for Clearer Breakout — None of Months 1–3 show a high-edge F&O long yet "
            f"(Month 2 odds {m2['prob_up_pct']:.0f}%, est {m2['cum_return_pct']:+.1f}%); avoid rushed option buying on theta decay."
        )

    return {
        "eligible": True,
        "best_month": best_month,
        "best_window_label": best_label,
        "advice_line": advice,
        "regime_used": regime,
        "months": months_data,
    }
