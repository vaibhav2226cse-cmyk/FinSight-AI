"""
Portfolio Risk Management Service.
Computes portfolio-level risk metrics including:
- Aggregate Portfolio VaR & CVaR (not just per-asset)
- Stress testing against historical events (using EventImpactPredictor)
- Monte Carlo simulation engine
- Concentration risk alerts (sector/country/asset-class limits)
- Drawdown circuit breakers
- Client risk-profile compliance checking
"""

import uuid
import logging
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np

from services.data_ingestion.storage.db import StorageEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.ml_engine.serving.model_registry import ModelRegistryService

logger = logging.getLogger("finsight.risk_service")


class PortfolioRiskManager:
    """
    Comprehensive portfolio-level risk analytics.
    """

    # Concentration limits (percentage of total AUM)
    DEFAULT_LIMITS = {
        "single_asset_max_pct": 25.0,
        "single_country_max_pct": 40.0,
        "single_category_max_pct": 50.0,
        "crypto_max_pct": 15.0,
        "cash_min_pct": 5.0,
    }

    def __init__(self, storage: StorageEngine, model_registry: ModelRegistryService):
        self.storage = storage
        self.model_registry = model_registry

    # -----------------------------------------------------------------
    # Portfolio-Level VaR & CVaR
    # -----------------------------------------------------------------

    def portfolio_risk_profile(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Compute aggregate portfolio risk using weighted constituent returns.
        """
        holdings_df = self.storage.get_holdings(portfolio_id)
        if holdings_df.empty:
            return {"error": "No holdings in portfolio", "portfolio_id": portfolio_id}

        portfolio = self.storage.get_portfolio(portfolio_id)
        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0

        # Build weighted return series
        total_mkt_val = cash
        asset_returns = {}
        asset_weights = {}

        for _, h in holdings_df.iterrows():
            aid = h["asset_id"]
            qty = float(h["quantity"])
            price_df = self.storage.get_prices(aid)
            price_df = price_df.dropna(subset=["close", "daily_return"])
            if price_df.empty or len(price_df) < 30:
                continue

            latest_price = self._get_latest_price(aid)
            if latest_price <= 0:
                continue
            mkt_val = qty * latest_price
            total_mkt_val += mkt_val
            asset_returns[aid] = price_df["daily_return"]
            asset_weights[aid] = mkt_val

        if not asset_weights:
            return {"error": "No assets with sufficient price history"}

        # Normalize weights
        for aid in asset_weights:
            asset_weights[aid] /= total_mkt_val

        # Build portfolio return series (weighted average)
        min_len = min(len(r) for r in asset_returns.values())
        min_len = min(min_len, 504)  # max 2 years lookback
        portfolio_returns = pd.Series(np.zeros(min_len), dtype=float)
        for aid, ret_series in asset_returns.items():
            w = asset_weights[aid]
            portfolio_returns += ret_series.tail(min_len).reset_index(drop=True) * w

        # Compute aggregate risk metrics
        prices_proxy = (1 + portfolio_returns / 100).cumprod() * 100
        risk_profile = RiskMetricsEngine.comprehensive_risk_profile(
            prices_proxy, portfolio_returns
        )

        # Add portfolio-specific info
        risk_profile["portfolio_id"] = portfolio_id
        risk_profile["total_aum"] = round(total_mkt_val, 2)
        risk_profile["num_holdings"] = len(asset_weights)
        risk_profile["asset_weights"] = {
            aid: round(w * 100, 2) for aid, w in asset_weights.items()
        }

        return risk_profile

    # -----------------------------------------------------------------
    # Stress Testing Against Historical Events
    # -----------------------------------------------------------------

    def stress_test_portfolio(
        self, portfolio_id: str, event_category: str = "Financial Crisis",
        severity: str = "Severe"
    ) -> Dict[str, Any]:
        """
        Stress test the entire portfolio against a hypothetical crisis scenario.
        Uses EventImpactPredictor per-asset + portfolio weights to estimate
        aggregate portfolio drawdown and recovery.
        """
        holdings_df = self.storage.get_holdings(portfolio_id)
        if holdings_df.empty:
            return {"error": "No holdings to stress test"}

        portfolio = self.storage.get_portfolio(portfolio_id)
        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0

        # Ensure event predictor is trained
        if not self.model_registry.event_predictor.is_fitted:
            impact_df = self.storage.get_event_impacts()
            if not impact_df.empty:
                self.model_registry.event_predictor.train_from_duckdb(impact_df)

        total_mkt_val = cash
        asset_stress_results = []

        for _, h in holdings_df.iterrows():
            aid = h["asset_id"]
            qty = float(h["quantity"])
            asset_meta = self.storage.get_asset(aid)
            category = asset_meta.get("category", "Index") if asset_meta else "Index"

            latest_price = self._get_latest_price(aid)
            mkt_val = qty * latest_price
            total_mkt_val += mkt_val

            if self.model_registry.event_predictor.is_fitted:
                pred = self.model_registry.event_predictor.predict_impact(
                    event_category=event_category,
                    severity=severity,
                    asset_category=category,
                    volatility_spike_ratio=2.0,
                )
            else:
                pred = {
                    "predicted_max_drawdown_pct": -20.0,
                    "predicted_recovery_days": 180,
                }

            projected_loss = mkt_val * (abs(pred["predicted_max_drawdown_pct"]) / 100)

            asset_stress_results.append({
                "asset_id": aid,
                "asset_name": asset_meta.get("name", aid) if asset_meta else aid,
                "market_value": round(mkt_val, 2),
                "predicted_drawdown_pct": pred["predicted_max_drawdown_pct"],
                "predicted_recovery_days": pred["predicted_recovery_days"],
                "projected_loss": round(projected_loss, 2),
            })

        # Aggregate portfolio impact (weighted by market value)
        total_projected_loss = sum(r["projected_loss"] for r in asset_stress_results)
        weighted_drawdown = (total_projected_loss / total_mkt_val * 100) if total_mkt_val > 0 else 0
        max_recovery = max((r["predicted_recovery_days"] for r in asset_stress_results), default=0)

        return {
            "portfolio_id": portfolio_id,
            "scenario": {"event_category": event_category, "severity": severity},
            "total_aum": round(total_mkt_val, 2),
            "portfolio_projected_drawdown_pct": round(-abs(weighted_drawdown), 2),
            "portfolio_projected_loss": round(total_projected_loss, 2),
            "estimated_max_recovery_days": max_recovery,
            "cash_buffer": round(cash, 2),
            "survives_stress": total_projected_loss < total_mkt_val * 0.5,
            "per_asset_stress": asset_stress_results,
        }

    # -----------------------------------------------------------------
    # Monte Carlo Simulation
    # -----------------------------------------------------------------

    def monte_carlo_simulation(
        self,
        portfolio_id: str,
        n_simulations: int = 1000,
        horizon_days: int = 252,
    ) -> Dict[str, Any]:
        """
        Run Monte Carlo simulation on portfolio returns.
        Generates n_simulations paths of horizon_days length using
        historical return distribution (mean, std, skew).
        """
        holdings_df = self.storage.get_holdings(portfolio_id)
        if holdings_df.empty:
            return {"error": "No holdings for simulation"}

        portfolio = self.storage.get_portfolio(portfolio_id)
        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0

        # Build weighted portfolio return
        total_val = cash
        weights = {}
        all_returns = {}

        for _, h in holdings_df.iterrows():
            aid = h["asset_id"]
            qty = float(h["quantity"])
            price_df = self.storage.get_prices(aid)
            price_df = price_df.dropna(subset=["close", "daily_return"])
            if price_df.empty or len(price_df) < 60:
                continue
            latest = self._get_latest_price(aid)
            if latest <= 0:
                continue
            mv = qty * latest
            total_val += mv
            weights[aid] = mv
            all_returns[aid] = price_df["daily_return"].values / 100.0

        if not weights:
            return {"error": "No assets with sufficient data"}

        for aid in weights:
            weights[aid] /= total_val

        # Build portfolio return series
        min_len = min(len(r) for r in all_returns.values())
        min_len = min(min_len, 504)
        port_ret = np.zeros(min_len)
        for aid, ret in all_returns.items():
            port_ret += ret[-min_len:] * weights[aid]

        mu = np.mean(port_ret)
        sigma = np.std(port_ret)

        # Simulate
        rng = np.random.default_rng(42)
        simulated_paths = rng.normal(mu, sigma, size=(n_simulations, horizon_days))
        cumulative = np.cumprod(1 + simulated_paths, axis=1)
        final_values = cumulative[:, -1] * total_val

        # Statistics
        percentiles = {
            "p5": float(np.percentile(final_values, 5)),
            "p25": float(np.percentile(final_values, 25)),
            "p50": float(np.percentile(final_values, 50)),
            "p75": float(np.percentile(final_values, 75)),
            "p95": float(np.percentile(final_values, 95)),
        }

        prob_loss = float(np.mean(final_values < total_val))
        prob_severe_loss = float(np.mean(final_values < total_val * 0.8))
        expected_return = float(np.mean(final_values) / total_val - 1) * 100

        return {
            "portfolio_id": portfolio_id,
            "current_aum": round(total_val, 2),
            "simulations": n_simulations,
            "horizon_days": horizon_days,
            "daily_mu": round(mu * 100, 4),
            "daily_sigma": round(sigma * 100, 4),
            "terminal_value_percentiles": {
                k: round(v, 2) for k, v in percentiles.items()
            },
            "expected_return_pct": round(expected_return, 2),
            "probability_of_loss": round(prob_loss * 100, 1),
            "probability_of_20pct_loss": round(prob_severe_loss * 100, 1),
        }

    # -----------------------------------------------------------------
    # Concentration Risk & Compliance
    # -----------------------------------------------------------------

    def check_concentration_risk(
        self, portfolio_id: str, limits: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Check portfolio for concentration risk violations.
        Returns list of breaches and warnings.
        """
        lim = limits or self.DEFAULT_LIMITS
        holdings_df = self.storage.get_holdings(portfolio_id)
        portfolio = self.storage.get_portfolio(portfolio_id)

        if holdings_df.empty:
            return {"alerts": [], "compliant": True}

        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0
        total_val = cash

        asset_values = {}
        country_values = {}
        category_values = {}

        for _, h in holdings_df.iterrows():
            aid = h["asset_id"]
            qty = float(h["quantity"])
            latest = self._get_latest_price(aid)
            mv = qty * latest
            total_val += mv
            asset_values[aid] = {"value": mv, "name": h.get("asset_name", aid)}

            country = h.get("asset_country", "Unknown")
            country_values[country] = country_values.get(country, 0) + mv

            category = h.get("asset_category", "Unknown")
            category_values[category] = category_values.get(category, 0) + mv

        if total_val == 0:
            return {"alerts": [], "compliant": True}

        alerts = []

        # Single asset concentration
        for aid, info in asset_values.items():
            pct = info["value"] / total_val * 100
            if pct > lim["single_asset_max_pct"]:
                alerts.append({
                    "type": "CONCENTRATION_SINGLE_ASSET",
                    "severity": "WARNING",
                    "asset": info["name"],
                    "current_pct": round(pct, 1),
                    "limit_pct": lim["single_asset_max_pct"],
                    "message": f"{info['name']} is {pct:.1f}% of portfolio (limit: {lim['single_asset_max_pct']}%)",
                })

        # Country concentration
        for country, val in country_values.items():
            pct = val / total_val * 100
            if pct > lim["single_country_max_pct"]:
                alerts.append({
                    "type": "CONCENTRATION_COUNTRY",
                    "severity": "WARNING",
                    "country": country,
                    "current_pct": round(pct, 1),
                    "limit_pct": lim["single_country_max_pct"],
                    "message": f"{country} exposure is {pct:.1f}% (limit: {lim['single_country_max_pct']}%)",
                })

        # Category concentration
        for cat, val in category_values.items():
            pct = val / total_val * 100
            limit_key = "crypto_max_pct" if cat.upper() == "CRYPTO" else "single_category_max_pct"
            if pct > lim[limit_key]:
                alerts.append({
                    "type": "CONCENTRATION_CATEGORY",
                    "severity": "WARNING" if cat.upper() != "CRYPTO" else "CRITICAL",
                    "category": cat,
                    "current_pct": round(pct, 1),
                    "limit_pct": lim[limit_key],
                    "message": f"{cat} allocation is {pct:.1f}% (limit: {lim[limit_key]}%)",
                })

        # Cash floor
        cash_pct = cash / total_val * 100
        if cash_pct < lim["cash_min_pct"]:
            alerts.append({
                "type": "LOW_CASH",
                "severity": "WARNING",
                "current_pct": round(cash_pct, 1),
                "limit_pct": lim["cash_min_pct"],
                "message": f"Cash is only {cash_pct:.1f}% (minimum: {lim['cash_min_pct']}%)",
            })

        # Save any critical alerts to DuckDB
        for a in alerts:
            if a.get("severity") == "CRITICAL":
                self.storage.save_alert({
                    "id": f"alert_{uuid.uuid4().hex[:12]}",
                    "portfolio_id": portfolio_id,
                    "alert_type": a["type"],
                    "severity": a["severity"],
                    "title": a["type"],
                    "message": a["message"],
                })

        return {
            "portfolio_id": portfolio_id,
            "total_aum": round(total_val, 2),
            "alerts": alerts,
            "compliant": len(alerts) == 0,
            "exposure_breakdown": {
                "by_country": {k: round(v / total_val * 100, 1) for k, v in country_values.items()},
                "by_category": {k: round(v / total_val * 100, 1) for k, v in category_values.items()},
                "cash_pct": round(cash_pct, 1),
            },
        }

    def check_client_risk_compliance(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Check if portfolio risk is within the client's stated risk tolerance.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            return {"error": f"Portfolio {portfolio_id} not found"}

        client = self.storage.get_client(portfolio["client_id"])
        if not client:
            return {"error": "Client not found"}

        risk_profile = self.portfolio_risk_profile(portfolio_id)
        if "error" in risk_profile:
            return risk_profile

        mdd = abs(risk_profile.get("max_drawdown", {}).get("max_drawdown_pct", 0))
        client_tolerance = float(client.get("max_drawdown_tolerance_pct", 20))
        client_risk = client.get("risk_profile", "Moderate")

        breaches = []
        if mdd > client_tolerance:
            breaches.append({
                "type": "DRAWDOWN_EXCEEDS_TOLERANCE",
                "severity": "CRITICAL",
                "message": f"Portfolio max drawdown ({mdd:.1f}%) exceeds client tolerance ({client_tolerance}%)",
            })

        # Risk profile-based VaR check
        var_limits = {
            "Conservative": 1.5,
            "Moderate": 2.5,
            "Aggressive": 4.0,
            "Ultra Aggressive": 6.0,
        }
        var95 = risk_profile.get("value_at_risk", {}).get("historical_var_95", 0)
        var_limit = var_limits.get(client_risk, 2.5)
        if var95 > var_limit:
            breaches.append({
                "type": "VAR_EXCEEDS_RISK_PROFILE",
                "severity": "WARNING",
                "message": f"Daily VaR ({var95:.2f}%) exceeds {client_risk} profile limit ({var_limit}%)",
            })

        return {
            "portfolio_id": portfolio_id,
            "client_risk_profile": client_risk,
            "max_drawdown_tolerance_pct": client_tolerance,
            "current_max_drawdown_pct": round(mdd, 2),
            "current_var_95": round(var95, 2),
            "compliant": len(breaches) == 0,
            "breaches": breaches,
        }

    # -----------------------------------------------------------------
    # Drawdown Alerts & Circuit Breakers
    # -----------------------------------------------------------------

    def check_drawdown_alerts(
        self, portfolio_id: str, alert_threshold_pct: float = 10.0,
        circuit_breaker_pct: float = 20.0
    ) -> Dict[str, Any]:
        """
        Check portfolio for drawdown alerts and circuit breakers.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            return {"error": "Portfolio not found"}

        nav_data = self._compute_nav_simple(portfolio_id)
        hwm = float(portfolio.get("high_water_mark", 0))
        current_aum = nav_data["total_aum"]

        drawdown_from_hwm = 0.0
        if hwm > 0:
            drawdown_from_hwm = (current_aum - hwm) / hwm * 100

        result = {
            "portfolio_id": portfolio_id,
            "current_aum": round(current_aum, 2),
            "high_water_mark": round(hwm, 2),
            "drawdown_from_hwm_pct": round(drawdown_from_hwm, 2),
            "alert_triggered": False,
            "circuit_breaker_triggered": False,
        }

        if abs(drawdown_from_hwm) >= circuit_breaker_pct:
            result["circuit_breaker_triggered"] = True
            result["alert_triggered"] = True
            self.storage.save_alert({
                "id": f"alert_{uuid.uuid4().hex[:12]}",
                "portfolio_id": portfolio_id,
                "alert_type": "CIRCUIT_BREAKER",
                "severity": "CRITICAL",
                "title": "Circuit Breaker Triggered",
                "message": f"Portfolio drawdown ({drawdown_from_hwm:.1f}%) has breached the {circuit_breaker_pct}% circuit breaker threshold. All new trades should be halted pending review.",
            })
        elif abs(drawdown_from_hwm) >= alert_threshold_pct:
            result["alert_triggered"] = True
            self.storage.save_alert({
                "id": f"alert_{uuid.uuid4().hex[:12]}",
                "portfolio_id": portfolio_id,
                "alert_type": "DRAWDOWN_ALERT",
                "severity": "WARNING",
                "title": "Drawdown Alert",
                "message": f"Portfolio drawdown from HWM is {drawdown_from_hwm:.1f}% (alert threshold: {alert_threshold_pct}%)",
            })

        return result

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _get_latest_price(self, asset_id: str) -> float:
        result = self.storage.conn.execute(
            "SELECT close FROM price_data WHERE asset_id = ? AND close IS NOT NULL ORDER BY trade_date DESC LIMIT 1",
            [asset_id],
        ).fetchone()
        return float(result[0]) if (result and result[0] is not None) else 0.0

    def _compute_nav_simple(self, portfolio_id: str) -> Dict[str, float]:
        """Quick NAV computation without full NAVCalculator dependency."""
        portfolio = self.storage.get_portfolio(portfolio_id)
        cash = float(portfolio.get("current_cash", 0)) if portfolio else 0
        holdings_df = self.storage.get_holdings(portfolio_id)
        total = cash
        for _, h in holdings_df.iterrows():
            qty = float(h["quantity"])
            latest = self._get_latest_price(h["asset_id"])
            total += qty * latest
        return {"total_aum": total, "cash": cash}
