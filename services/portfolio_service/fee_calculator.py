"""
Fee Calculator — Management Fee & Performance Fee (High Water Mark) computation.
Implements the standard hedge-fund / PMS fee model:
  - Management Fee: Annual percentage on AUM (charged quarterly)
  - Performance Fee: Percentage of gains above High Water Mark (charged annually)
"""

import logging
from datetime import date
from typing import Dict, Any

from services.data_ingestion.storage.db import StorageEngine
from services.portfolio_service.nav_calculator import NAVCalculator

logger = logging.getLogger("finsight.fees")


class FeeCalculator:
    """
    Calculates management and performance fees for portfolios.
    """

    def __init__(self, storage: StorageEngine):
        self.storage = storage
        self.nav_calc = NAVCalculator(storage)

    def compute_fees(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Compute accrued management fee and performance fee for a portfolio.

        Management Fee = AUM × (annual_rate / 4) [quarterly charge]
        Performance Fee = max(0, (Current AUM - HWM)) × perf_rate
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        nav_data = self.nav_calc.compute_nav(portfolio_id)
        total_aum = nav_data["total_aum"]
        hwm = float(portfolio.get("high_water_mark", 0))
        mgmt_rate = float(portfolio.get("management_fee_pct", 2.0)) / 100.0
        perf_rate = float(portfolio.get("performance_fee_pct", 20.0)) / 100.0

        # Quarterly management fee
        quarterly_mgmt_fee = total_aum * (mgmt_rate / 4.0)

        # Performance fee (only on gains above HWM)
        gains_above_hwm = max(0.0, total_aum - hwm)
        performance_fee = gains_above_hwm * perf_rate

        total_fee = quarterly_mgmt_fee + performance_fee
        fee_drag_pct = (total_fee / total_aum * 100) if total_aum > 0 else 0.0

        return {
            "portfolio_id": portfolio_id,
            "total_aum": round(total_aum, 2),
            "high_water_mark": round(hwm, 2),
            "management_fee_rate_annual": f"{mgmt_rate * 100:.1f}%",
            "quarterly_management_fee": round(quarterly_mgmt_fee, 2),
            "performance_fee_rate": f"{perf_rate * 100:.1f}%",
            "gains_above_hwm": round(gains_above_hwm, 2),
            "performance_fee": round(performance_fee, 2),
            "total_accrued_fee": round(total_fee, 2),
            "fee_drag_pct": round(fee_drag_pct, 3),
        }
