"""
NAV (Net Asset Value) Calculator.
Computes per-unit NAV for portfolios, tracks NAV history,
and provides benchmark-relative performance metrics.
"""

import logging
from datetime import date, datetime
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np

from services.data_ingestion.storage.db import StorageEngine

logger = logging.getLogger("finsight.nav")


class NAVCalculator:
    """
    Computes Net Asset Value and performance metrics for portfolios.
    NAV = (Total Market Value of Holdings + Cash) / Units
    """

    def __init__(self, storage: StorageEngine):
        self.storage = storage

    def compute_nav(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Compute current NAV for a portfolio.
        Returns NAV breakdown with inception-to-date returns.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        holdings_df = self.storage.get_holdings(portfolio_id)
        cash = float(portfolio.get("current_cash", 0))
        initial_capital = float(portfolio.get("initial_capital", 0))

        # Compute total holdings market value using latest prices
        total_holdings_value = 0.0
        for _, h in holdings_df.iterrows():
            asset_id = h["asset_id"]
            qty = float(h["quantity"])
            latest = self._get_latest_price(asset_id)
            total_holdings_value += qty * latest

        total_aum = total_holdings_value + cash
        nav_per_unit = (total_aum / initial_capital) if initial_capital > 0 else 1.0

        # Inception-to-date return
        itd_return = ((total_aum - initial_capital) / initial_capital * 100) if initial_capital > 0 else 0.0

        # High water mark check
        hwm = float(portfolio.get("high_water_mark", 0))
        if total_aum > hwm:
            self.storage.conn.execute(
                "UPDATE portfolios SET high_water_mark = ? WHERE id = ?",
                [total_aum, portfolio_id],
            )
            hwm = total_aum

        return {
            "portfolio_id": portfolio_id,
            "nav_per_unit": round(nav_per_unit, 6),
            "total_aum": round(total_aum, 2),
            "holdings_value": round(total_holdings_value, 2),
            "cash": round(cash, 2),
            "initial_capital": round(initial_capital, 2),
            "itd_return_pct": round(itd_return, 2),
            "high_water_mark": round(hwm, 2),
            "above_hwm": total_aum >= hwm,
            "computed_at": datetime.now().isoformat(),
        }

    def benchmark_comparison(
        self, portfolio_id: str, benchmark_asset_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Compare portfolio performance against a benchmark index.
        Uses the portfolio's assigned benchmark or a specified one.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        bench_id = benchmark_asset_id or portfolio.get("benchmark_asset_id")
        if not bench_id:
            return {"error": "No benchmark assigned to this portfolio"}

        nav_data = self.compute_nav(portfolio_id)
        portfolio_return = nav_data["itd_return_pct"]

        # Get benchmark return over same period
        inception = portfolio.get("inception_date")
        if inception:
            bench_df = self.storage.get_prices(bench_id, start_date=str(inception))
        else:
            bench_df = self.storage.get_prices(bench_id)

        if bench_df.empty or len(bench_df) < 2:
            return {
                "portfolio_return_pct": portfolio_return,
                "benchmark_return_pct": None,
                "alpha_pct": None,
                "note": "Insufficient benchmark data",
            }

        bench_start = float(bench_df.iloc[0]["close"])
        bench_end = float(bench_df.iloc[-1]["close"])
        bench_return = ((bench_end - bench_start) / bench_start * 100) if bench_start > 0 else 0.0
        alpha = portfolio_return - bench_return

        bench_meta = self.storage.get_asset(bench_id)

        return {
            "portfolio_return_pct": round(portfolio_return, 2),
            "benchmark_id": bench_id,
            "benchmark_name": bench_meta.get("name", bench_id) if bench_meta else bench_id,
            "benchmark_return_pct": round(bench_return, 2),
            "alpha_pct": round(alpha, 2),
            "outperforming": alpha > 0,
        }

    def _get_latest_price(self, asset_id: str) -> float:
        result = self.storage.conn.execute(
            "SELECT close FROM price_data WHERE asset_id = ? AND close IS NOT NULL ORDER BY trade_date DESC LIMIT 1",
            [asset_id],
        ).fetchone()
        return float(result[0]) if (result and result[0] is not None) else 0.0
