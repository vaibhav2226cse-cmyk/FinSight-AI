"""
Real-Time Alert System.
Monitors market conditions and portfolio state to generate alerts:
- Anomaly alerts (from ML anomaly detector)
- Regime change alerts
- Drawdown alerts
- Concentration risk alerts
- News impact alerts (future: news ingestion pipeline)

Designed to be called periodically (e.g. end-of-day or on new data arrival).
In production, this would run via WebSocket + Kafka consumers.
For development, it runs as a batch check.
"""

import uuid
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

from services.data_ingestion.storage.db import StorageEngine
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.risk_service.portfolio_risk import PortfolioRiskManager

logger = logging.getLogger("finsight.realtime")


class AlertMonitorService:
    """
    Runs periodic market and portfolio health checks.
    Generates and persists alerts to DuckDB for dashboard display.
    """

    def __init__(self, storage: StorageEngine, model_registry: ModelRegistryService):
        self.storage = storage
        self.model_registry = model_registry
        self.risk_manager = PortfolioRiskManager(storage, model_registry)

    def run_market_scan(self, asset_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Scan all (or specified) assets for anomalies and regime changes.
        Returns list of generated alerts.
        """
        if asset_ids is None:
            asset_ids = [a["id"] for a in self.storage.get_assets()]

        alerts = []
        for aid in asset_ids:
            try:
                intel = self.model_registry.get_asset_intelligence(aid, self.storage)
                if "error" in intel:
                    continue

                asset_meta = self.storage.get_asset(aid)
                name = asset_meta.get("name", aid) if asset_meta else aid

                # Anomaly alert
                anomaly = intel.get("anomaly_monitoring", {})
                alert_level = anomaly.get("alert_level", "NORMAL")
                if alert_level in ("CRITICAL", "HIGH"):
                    atype = anomaly.get("anomaly_type", "UNKNOWN")
                    alert = {
                        "id": f"alert_{uuid.uuid4().hex[:12]}",
                        "asset_id": aid,
                        "alert_type": "ANOMALY",
                        "severity": "CRITICAL" if alert_level == "CRITICAL" else "WARNING",
                        "title": f"Anomaly Detected: {name}",
                        "message": f"{name} triggered a {atype} anomaly alert (level: {alert_level}). "
                                   f"Score: {anomaly.get('anomaly_score', 'N/A')}",
                    }
                    self.storage.save_alert(alert)
                    alerts.append(alert)

                # Regime change alert (only flag BEAR_CRISIS)
                regime = intel.get("regime_analysis", {})
                current_regime = regime.get("current_regime", "")
                if current_regime == "BEAR_CRISIS":
                    alert = {
                        "id": f"alert_{uuid.uuid4().hex[:12]}",
                        "asset_id": aid,
                        "alert_type": "REGIME_CHANGE",
                        "severity": "CRITICAL",
                        "title": f"Bear Crisis Regime: {name}",
                        "message": f"{name} has entered BEAR_CRISIS regime. Consider reducing exposure.",
                    }
                    self.storage.save_alert(alert)
                    alerts.append(alert)

            except Exception as e:
                logger.warning(f"Market scan error for {aid}: {e}")

        logger.info(f"Market scan complete: {len(alerts)} alerts generated")
        return alerts

    def run_portfolio_health_check(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Run comprehensive health check on a portfolio.
        Checks drawdown, concentration, and client compliance.
        """
        results = {
            "portfolio_id": portfolio_id,
            "checked_at": datetime.now().isoformat(),
            "alerts": [],
        }

        # Drawdown check
        dd_check = self.risk_manager.check_drawdown_alerts(portfolio_id)
        if dd_check.get("alert_triggered"):
            results["alerts"].append({
                "type": "DRAWDOWN",
                "details": dd_check,
            })

        # Concentration check
        conc_check = self.risk_manager.check_concentration_risk(portfolio_id)
        if not conc_check.get("compliant", True):
            results["alerts"].extend(conc_check.get("alerts", []))

        # Client compliance check
        compliance = self.risk_manager.check_client_risk_compliance(portfolio_id)
        if not compliance.get("compliant", True):
            results["alerts"].extend(compliance.get("breaches", []))

        results["total_alerts"] = len(results["alerts"])
        results["healthy"] = len(results["alerts"]) == 0

        return results

    def get_alert_summary(self, portfolio_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get summary of all recent alerts for dashboard display.
        """
        alerts = self.storage.get_alerts(
            portfolio_id=portfolio_id, unacknowledged_only=False, limit=100
        )

        critical = [a for a in alerts if a.get("severity") == "CRITICAL"]
        warnings = [a for a in alerts if a.get("severity") == "WARNING"]
        info = [a for a in alerts if a.get("severity") == "INFO"]
        unack = [a for a in alerts if not a.get("is_acknowledged")]

        return {
            "total": len(alerts),
            "critical": len(critical),
            "warnings": len(warnings),
            "info": len(info),
            "unacknowledged": len(unack),
            "recent_alerts": alerts[:20],
        }
