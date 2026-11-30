"""
Shared Cross-Market Macroeconomic Risk Engine (PDF Section 4 & 5 Design).

Computes asset-specific macro headwind/tailwind risk scores (0 = strong tailwind, 100 = crisis stress)
from shared daily macro series:
  - macro_vix    (^VIX)     : Market stress / fear gauge
  - macro_us10y  (^TNX)     : US 10Y Treasury Yield (rates & tightening shock)
  - macro_dxy    (DX-Y.NYB) : US Dollar Index (liquidity & commodity pressure)
  - macro_usdinr (INR=X)    : USD/INR currency pressure (Indian equities FX outflow proxy)
  - macro_copper (HG=F)     : COMEX Copper (industrial demand cycle for Silver & Oil)
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class MacroSignalEngine:
    """Asset-aware macro regime scorer with zero lookahead bias."""

    @staticmethod
    def _series_stats(df: Optional[pd.DataFrame]) -> Optional[Dict[str, float]]:
        """Extract latest level, 5D/20D/60D changes, and 50D SMA position from a macro series."""
        if df is None or df.empty or "close" not in df.columns:
            return None
        s = pd.to_numeric(df["close"], errors="coerce").dropna().reset_index(drop=True)
        if len(s) < 5:
            return None

        curr = float(s.iloc[-1])
        c5 = float(s.iloc[-6]) if len(s) >= 6 else float(s.iloc[0])
        c20 = float(s.iloc[-21]) if len(s) >= 21 else float(s.iloc[0])
        c60 = float(s.iloc[-61]) if len(s) >= 61 else float(s.iloc[0])
        sma20 = float(s.tail(20).mean())
        sma50 = float(s.tail(min(50, len(s))).mean())
        high5 = float(s.tail(5).max())

        return {
            "curr": curr,
            "diff_5d": curr - c5,
            "diff_20d": curr - c20,
            "diff_60d": curr - c60,
            "pct_5d": ((curr / c5 - 1.0) * 100.0) if c5 > 0 else 0.0,
            "pct_20d": ((curr / c20 - 1.0) * 100.0) if c20 > 0 else 0.0,
            "pct_60d": ((curr / c60 - 1.0) * 100.0) if c60 > 0 else 0.0,
            "above_sma20": curr > sma20,
            "above_sma50": curr > sma50,
            "high_5d": high5,
        }

    @classmethod
    def compute_macro_risk(
        cls,
        asset_id: str,
        category: str,
        macro_context: Optional[Dict[str, pd.DataFrame]],
    ) -> Tuple[float, Dict[str, Any], List[str]]:
        """
        Evaluate asset-specific macro environment risk (0=supportive tailwind, 100=severe macro stress).
        """
        if not macro_context:
            return 50.0, {"available": False}, []

        vix = cls._series_stats(macro_context.get("macro_vix"))
        us10y = cls._series_stats(macro_context.get("macro_us10y"))
        dxy = cls._series_stats(macro_context.get("macro_dxy"))
        usdinr = cls._series_stats(macro_context.get("macro_usdinr"))
        copper = cls._series_stats(macro_context.get("macro_copper"))

        metrics: Dict[str, Any] = {
            "available": True,
            "vix": round(vix["curr"], 2) if vix else None,
            "us10y": round(us10y["curr"], 2) if us10y else None,
            "dxy": round(dxy["curr"], 2) if dxy else None,
            "copper_20d_pct": round(copper["pct_20d"], 2) if copper else None,
        }
        reasons: List[str] = []
        components: List[Tuple[float, float]] = []

        # 1. VOLATILITY INDEXES (Mean-Reverting Fear Gauge: India VIX)
        if asset_id == "asset_indiavix":
            if vix:
                v = vix["curr"]
                v_score = 30.0 if v < 15.0 else (46.0 if v <= 20.0 else (72.0 if v <= 26.0 else 86.0))
                if v > 23.0:
                    reasons.append(f"Elevated global fear (VIX={v:.1f}) signals India VIX spike mean-reversion risk.")
                elif v < 15.0:
                    reasons.append(f"Calm global VIX ({v:.1f}) leaves India VIX near compressed floor levels.")
                components.append((v_score, 0.55))
            if usdinr:
                fx_score = 48.0 - float(np.clip(usdinr["pct_20d"] * 8.0, -16.0, 22.0))
                components.append((fx_score, 0.25))
            if us10y:
                t_score = 48.0 - float(np.clip(us10y["diff_20d"] * 25.0, -16.0, 18.0))
                components.append((t_score, 0.20))

        # 2. STOCK INDEXES (Global & India)
        elif category == "INDEX":
            if vix:
                v = vix["curr"]
                if v < 15.0:
                    v_score = 28.0
                elif v <= 21.0:
                    v_score = 42.0 if vix["pct_5d"] <= 10.0 else 54.0
                elif v <= 28.0:
                    v_score = 66.0
                    reasons.append(f"Elevated market fear (VIX={v:.1f}) increases equity swing risk.")
                elif vix["curr"] < vix["high_5d"] * 0.88:
                    v_score = 54.0
                    reasons.append(f"High VIX ({v:.1f}) is cooling off from peak spike.")
                else:
                    v_score = 84.0
                    reasons.append(f"Acute stress regime (VIX={v:.1f}) — heightened equity crash risk.")
                components.append((v_score, 0.50))

            if us10y:
                # Rapid yield surge hurts equity multiples (e.g. 2022 rate-hiking shock)
                t_score = 45.0 + float(np.clip(us10y["diff_20d"] * 55.0, -18.0, 35.0))
                if us10y["diff_20d"] >= 0.30:
                    reasons.append(f"US 10Y yield surged +{us10y['diff_20d']:.2f}% over 20D (tightening pressure).")
                components.append((t_score, 0.25))

            if dxy:
                d_score = 45.0 + float(np.clip(dxy["pct_20d"] * 6.5, -16.0, 32.0))
                components.append((d_score, 0.25 if asset_id not in ("asset_nifty50", "asset_sensex") else 0.15))

            if usdinr and asset_id in ("asset_nifty50", "asset_sensex"):
                fx_score = 45.0 + float(np.clip(usdinr["pct_20d"] * 12.0, -15.0, 35.0))
                if usdinr["pct_20d"] >= 1.5:
                    reasons.append(f"INR weakened {usdinr['pct_20d']:+.1f}% vs USD (20D) — FII outflow headwind.")
                components.append((fx_score, 0.15))

        # 2. COMMODITIES (Asset-Specific Monetary vs Industrial Split)
        elif category == "COMMODITY":
            if asset_id == "asset_gold":
                # Gold thrives on falling DXY / easing yields / moderate fear; suffers during rate/DXY surges (2013/2022)
                if dxy:
                    d_score = 46.0 + float(np.clip(dxy["pct_20d"] * 9.0, -24.0, 34.0))
                    if dxy["pct_20d"] >= 2.0:
                        reasons.append(f"Strong US Dollar (+{dxy['pct_20d']:.1f}% 20D) creates headwind for Gold.")
                    elif dxy["pct_20d"] <= -1.5:
                        reasons.append(f"Weakening US Dollar ({dxy['pct_20d']:.1f}% 20D) is tailwind for Gold.")
                    components.append((d_score, 0.45))
                if us10y:
                    y_score = 45.0 + float(np.clip(us10y["diff_20d"] * 60.0, -22.0, 36.0))
                    if us10y["diff_20d"] >= 0.30:
                        reasons.append("Rising Treasury yields create rate headwind for non-yielding Gold.")
                    components.append((y_score, 0.35))
                if vix:
                    # Moderate elevated VIX supports Gold safe-haven bid; extreme crash >38 causes brief liquidity squeeze
                    v_score = 32.0 if 19.0 <= vix["curr"] <= 35.0 else (56.0 if vix["curr"] > 38.0 else 44.0)
                    components.append((v_score, 0.20))

            elif asset_id == "asset_silver":
                # Silver blends monetary drivers (DXY + 10Y) with industrial demand (Copper, PDF Page 3)
                if dxy:
                    components.append((46.0 + float(np.clip(dxy["pct_20d"] * 8.0, -22.0, 32.0)), 0.30))
                if us10y:
                    components.append((46.0 + float(np.clip(us10y["diff_20d"] * 50.0, -18.0, 30.0)), 0.25))
                if copper:
                    c_score = 46.0 - float(np.clip(copper["pct_20d"] * 3.5, -24.0, 30.0))
                    if not copper["above_sma50"]:
                        c_score = min(85.0, c_score + 10.0)
                        reasons.append("Industrial proxy Copper is weak — weighs on Silver industrial demand.")
                    components.append((c_score, 0.45))

            else:
                # Crude Oil (WTI & Brent): Industrial demand + USD inverse + panic growth shock
                if copper:
                    c_score = 46.0 - float(np.clip(copper["pct_20d"] * 3.2, -22.0, 28.0))
                    if not copper["above_sma50"]:
                        reasons.append("Industrial proxy Copper weakness signals softer global energy demand.")
                    components.append((c_score, 0.45))
                if dxy:
                    components.append((46.0 + float(np.clip(dxy["pct_20d"] * 6.0, -18.0, 26.0)), 0.25))
                if vix:
                    v_score = 72.0 if vix["curr"] > 28.0 else (38.0 if vix["curr"] < 18.0 else 50.0)
                    components.append((v_score, 0.30))

        # 3. CRYPTOCURRENCIES (High-Beta Global Liquidity Regime)
        elif category == "CRYPTO":
            if vix:
                v = vix["curr"]
                v_score = 26.0 if v < 16.0 else (42.0 if v <= 21.0 else (68.0 if v <= 28.0 else 86.0))
                if v > 23.0:
                    reasons.append(f"Risk-off VIX ({v:.1f}) heightens high-beta Crypto drawdown risk.")
                components.append((v_score, 0.40))
            if us10y:
                t_score = 46.0 + float(np.clip(us10y["diff_20d"] * 65.0, -20.0, 38.0))
                if us10y["diff_20d"] >= 0.25:
                    reasons.append("Rising US bond yields tighten liquidity for speculative Crypto assets.")
                components.append((t_score, 0.35))
            if dxy:
                d_score = 46.0 + float(np.clip(dxy["pct_20d"] * 8.0, -20.0, 34.0))
                components.append((d_score, 0.25))

        if not components:
            return 50.0, metrics, reasons

        w_sum = sum(w for _, w in components)
        macro_score = sum(s * w for s, w in components) / w_sum
        return round(float(max(10.0, min(92.0, macro_score))), 1), metrics, reasons
