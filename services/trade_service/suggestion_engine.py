"""
AI Trade Suggestion Engine — Generates actionable buy/sell/hold suggestions
using multi-model ML intelligence (regime, anomaly, trend, risk) with
reasoning text, confidence scores, and supporting evidence.

Every suggestion is logged with a full audit trail:
  Suggestion → Review (Approve/Reject) → Trade Execution → Outcome Tracking
"""

import uuid
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np

from services.data_ingestion.storage.db import StorageEngine
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine

logger = logging.getLogger("finsight.trade_suggestions")


class TradeSuggestionEngine:
    """
    Generates AI-powered trade suggestions by combining:
    1. Market regime classification (GMM)
    2. Anomaly detection (Isolation Forest)
    3. Trend forecasting (LSTM)
    4. Technical indicator signals (RSI, MACD, Supertrend)
    5. Risk metrics (VaR, drawdown)

    Each suggestion includes:
    - Action (BUY / SELL / HOLD)
    - Confidence score (0–1)
    - Detailed reasoning text
    - Supporting quantitative signals dict
    """

    # Regime-based position sizing guidelines
    REGIME_WEIGHTS = {
        "BULL_TREND": {"bias": "BUY", "max_weight": 0.25, "confidence_boost": 0.1},
        "SIDEWAYS_CONSOLIDATION": {"bias": "HOLD", "max_weight": 0.10, "confidence_boost": 0.0},
        "CORRECTION_PULLBACK": {"bias": "HOLD", "max_weight": 0.05, "confidence_boost": -0.05},
        "BEAR_CRISIS": {"bias": "SELL", "max_weight": 0.0, "confidence_boost": -0.15},
    }

    def __init__(self, storage: StorageEngine, model_registry: ModelRegistryService):
        self.storage = storage
        self.model_registry = model_registry

    def generate_suggestions(
        self,
        portfolio_id: str,
        target_asset_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate trade suggestions for a portfolio.
        If target_asset_ids is None, generates for all tracked assets.
        Returns list of suggestion dicts saved to DuckDB.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        if target_asset_ids is None:
            target_asset_ids = [a["id"] for a in self.storage.get_assets()]

        holdings_df = self.storage.get_holdings(portfolio_id)
        held_assets = set(holdings_df["asset_id"].tolist()) if not holdings_df.empty else set()

        suggestions = []
        for asset_id in target_asset_ids:
            try:
                suggestion = self._analyze_and_suggest(
                    portfolio_id, asset_id, asset_id in held_assets
                )
                if suggestion:
                    self.storage.save_trade_suggestion(suggestion)
                    suggestions.append(suggestion)
            except Exception as e:
                logger.warning(f"Error generating suggestion for {asset_id}: {e}")

        logger.info(f"Generated {len(suggestions)} suggestions for portfolio {portfolio_id}")
        return suggestions

    def review_suggestion(
        self,
        suggestion_id: str,
        decision: str,  # "APPROVED", "REJECTED", "MODIFIED"
        reviewed_by: str,
        review_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        PM reviews an AI suggestion. Full audit trail is maintained.
        """
        valid_decisions = {"APPROVED", "REJECTED", "MODIFIED"}
        if decision not in valid_decisions:
            raise ValueError(f"Decision must be one of {valid_decisions}")

        self.storage.update_suggestion_status(
            suggestion_id, decision, reviewed_by, review_notes
        )

        suggestion = self.storage.get_suggestion(suggestion_id)
        logger.info(
            f"Suggestion {suggestion_id} → {decision} by {reviewed_by}"
        )
        return suggestion if suggestion else {"id": suggestion_id, "status": decision}

    def get_suggestion_performance(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Track how accurate past suggestions were.
        Compares suggestion price vs actual price movement.
        """
        all_suggestions = self.storage.get_trade_suggestions(portfolio_id=portfolio_id)
        if not all_suggestions:
            return {"total": 0, "accuracy": None}

        total = len(all_suggestions)
        executed = [s for s in all_suggestions if s.get("status") == "EXECUTED"]
        approved = [s for s in all_suggestions if s.get("status") == "APPROVED"]
        rejected = [s for s in all_suggestions if s.get("status") == "REJECTED"]
        pending = [s for s in all_suggestions if s.get("status") == "PENDING_REVIEW"]

        # For executed suggestions, check if direction was correct
        correct = 0
        evaluated = 0
        for s in executed:
            asset_id = s["asset_id"]
            action = s["action"]
            sugg_price = float(s["suggested_price"])
            latest = self._get_latest_price(asset_id)
            if latest > 0 and sugg_price > 0:
                price_change = (latest - sugg_price) / sugg_price
                if (action == "BUY" and price_change > 0) or (action == "SELL" and price_change < 0):
                    correct += 1
                evaluated += 1

        accuracy = (correct / evaluated * 100) if evaluated > 0 else None

        return {
            "portfolio_id": portfolio_id,
            "total_suggestions": total,
            "pending_review": len(pending),
            "approved": len(approved),
            "rejected": len(rejected),
            "executed": len(executed),
            "evaluated_for_accuracy": evaluated,
            "correct_direction": correct,
            "accuracy_pct": round(accuracy, 1) if accuracy else None,
        }

    # -----------------------------------------------------------------
    # Internal: Multi-Signal Analysis
    # -----------------------------------------------------------------

    def _analyze_and_suggest(
        self, portfolio_id: str, asset_id: str, is_held: bool
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze an asset using all available signals and produce a suggestion.
        """
        df = self.storage.get_prices(asset_id)
        df = df.dropna(subset=["close"])
        if df.empty or len(df) < 60:
            return None

        latest_price = self._get_latest_price(asset_id)
        if latest_price <= 0 or np.isnan(latest_price):
            return None

        asset_meta = self.storage.get_asset(asset_id)
        asset_name = asset_meta.get("name", asset_id) if asset_meta else asset_id

        # 1. ML Intelligence
        intel = self.model_registry.get_asset_intelligence(asset_id, self.storage)
        if "error" in intel:
            return None

        regime = intel.get("regime_analysis", {})
        anomaly = intel.get("anomaly_monitoring", {})
        trend = intel.get("trend_forecast")

        current_regime = regime.get("current_regime", "SIDEWAYS_CONSOLIDATION")
        regime_config = self.REGIME_WEIGHTS.get(current_regime, self.REGIME_WEIGHTS["SIDEWAYS_CONSOLIDATION"])

        # 2. Technical Signals
        recent = df.tail(60)
        tech_df = TechnicalIndicatorEngine.compute_all(recent)
        last_bar = tech_df.iloc[-1] if not tech_df.empty else None

        # 3. Risk Profile
        risk_prof = RiskMetricsEngine.comprehensive_risk_profile(
            recent["close"], recent["daily_return"]
        )

        # Composite scoring
        score = 0.0  # positive = buy signal, negative = sell signal
        signals = {}
        reasons = []

        # --- Regime Signal ---
        if current_regime == "BULL_TREND":
            score += 0.3
            reasons.append(f"Market regime is BULL_TREND — favorable for new positions")
        elif current_regime == "BEAR_CRISIS":
            score -= 0.4
            reasons.append(f"Market regime is BEAR_CRISIS — risk-off environment")
        elif current_regime == "CORRECTION_PULLBACK":
            score -= 0.15
            reasons.append(f"Market in CORRECTION — potential mean-reversion opportunity but elevated risk")
        signals["regime"] = current_regime

        # --- Anomaly Signal ---
        alert_level = anomaly.get("alert_level", "NORMAL")
        if alert_level in ("CRITICAL", "HIGH"):
            anomaly_type = anomaly.get("anomaly_type", "UNKNOWN")
            if anomaly_type == "PANIC_SELLOFF":
                score -= 0.3
                reasons.append(f"Anomaly alert: PANIC_SELLOFF detected — extreme selling pressure")
            elif anomaly_type == "EUPHORIC_MELT_UP":
                score -= 0.1
                reasons.append(f"Anomaly alert: EUPHORIC_MELT_UP — possible blow-off top")
            else:
                score -= 0.15
                reasons.append(f"Anomaly alert: {anomaly_type}")
        signals["anomaly_level"] = alert_level

        # --- LSTM Trend Signal ---
        if trend:
            h1 = trend.get("horizon_1d", {})
            h5 = trend.get("horizon_5d", {})
            prob_up_1d = h1.get("prob_up", 0.5)
            prob_up_5d = h5.get("prob_up", 0.5)

            if prob_up_1d > 0.6 and prob_up_5d > 0.55:
                score += 0.25
                reasons.append(
                    f"LSTM predicts bullish: 1D up prob {prob_up_1d:.0%}, 5D up prob {prob_up_5d:.0%}"
                )
            elif prob_up_1d < 0.4 and prob_up_5d < 0.45:
                score -= 0.25
                reasons.append(
                    f"LSTM predicts bearish: 1D up prob {prob_up_1d:.0%}, 5D up prob {prob_up_5d:.0%}"
                )
            signals["lstm_1d_up_prob"] = round(prob_up_1d, 3)
            signals["lstm_5d_up_prob"] = round(prob_up_5d, 3)

        # --- Technical Signals ---
        if last_bar is not None:
            rsi = last_bar.get("rsi_14")
            macd_hist = last_bar.get("macd_hist")
            supertrend = last_bar.get("supertrend")

            if rsi is not None and not np.isnan(rsi):
                if rsi < 30:
                    score += 0.15
                    reasons.append(f"RSI({rsi:.1f}) below 30 — oversold, potential bounce")
                elif rsi > 70:
                    score -= 0.15
                    reasons.append(f"RSI({rsi:.1f}) above 70 — overbought, potential pullback")
                signals["rsi_14"] = round(float(rsi), 1)

            if macd_hist is not None and not np.isnan(macd_hist):
                if macd_hist > 0:
                    score += 0.1
                elif macd_hist < 0:
                    score -= 0.1
                signals["macd_hist"] = round(float(macd_hist), 4)

            if supertrend is not None and not np.isnan(supertrend):
                if latest_price > supertrend:
                    score += 0.1
                    reasons.append("Price above Supertrend — uptrend intact")
                else:
                    score -= 0.1
                    reasons.append("Price below Supertrend — downtrend signal")

        # --- Risk Signal ---
        mdd = risk_prof.get("max_drawdown", {}).get("max_drawdown_pct", 0)
        var95 = risk_prof.get("value_at_risk", {}).get("historical_var_95", 0)
        signals["max_drawdown_pct"] = round(float(mdd), 2)
        signals["var_95"] = round(float(var95), 2)

        if abs(mdd) > 15:
            score -= 0.1
            reasons.append(f"Recent max drawdown is severe ({mdd:.1f}%)")

        # --- Determine Action ---
        if score >= 0.2:
            action = "BUY"
        elif score <= -0.2:
            action = "SELL" if is_held else "HOLD"
        else:
            action = "HOLD"

        # Confidence = abs(score) clamped to [0.1, 0.95]
        confidence = min(0.95, max(0.1, abs(score)))

        # Suggested quantity (simple position sizing: 5–15% of portfolio)
        portfolio = self.storage.get_portfolio(portfolio_id)
        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0
        target_alloc = cash * regime_config["max_weight"] if action == "BUY" else 0
        suggested_qty = (target_alloc / latest_price) if latest_price > 0 and action == "BUY" else 0

        # For SELL, suggest full exit if held
        if action == "SELL" and is_held:
            holdings_df = self.storage.get_holdings(portfolio_id)
            held = holdings_df[holdings_df["asset_id"] == asset_id]
            suggested_qty = float(held.iloc[0]["quantity"]) if not held.empty else 0

        if action == "HOLD" and suggested_qty == 0:
            suggested_qty = 0

        reasoning = f"**{asset_name}** — {action} recommendation (confidence: {confidence:.0%})\n\n"
        reasoning += "\n".join(f"• {r}" for r in reasons)

        suggestion_id = f"sugg_{uuid.uuid4().hex[:12]}"
        return {
            "id": suggestion_id,
            "portfolio_id": portfolio_id,
            "asset_id": asset_id,
            "action": action,
            "suggested_quantity": round(suggested_qty, 4),
            "suggested_price": round(latest_price, 2),
            "confidence_score": round(confidence, 3),
            "reasoning": reasoning,
            "supporting_signals": json.dumps(signals),
            "status": "PENDING_REVIEW",
        }

    def _get_latest_price(self, asset_id: str) -> float:
        result = self.storage.conn.execute(
            "SELECT close FROM price_data WHERE asset_id = ? AND close IS NOT NULL ORDER BY trade_date DESC LIMIT 1",
            [asset_id],
        ).fetchone()
        return float(result[0]) if (result and result[0] is not None) else 0.0
