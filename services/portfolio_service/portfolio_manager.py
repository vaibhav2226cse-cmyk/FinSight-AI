"""
Portfolio Manager — Core portfolio lifecycle, holdings tracking, and trade execution.
Handles client onboarding, portfolio creation, buy/sell execution with full audit trail,
and real-time holdings valuation using latest DuckDB prices.
"""

import uuid
import logging
from datetime import date, datetime
from typing import Dict, Any, Optional, List

import pandas as pd
import numpy as np

from services.data_ingestion.storage.db import StorageEngine

logger = logging.getLogger("finsight.portfolio")


class PortfolioManager:
    """
    Manages the full lifecycle of client portfolios:
    - Client onboarding with risk profiling
    - Portfolio creation with strategy assignment
    - Trade execution (buy/sell) with cost-basis tracking
    - Holdings valuation against latest market prices
    - Transaction history with audit trail
    """

    def __init__(self, storage: StorageEngine):
        self.storage = storage

    # -----------------------------------------------------------------
    # Client Management
    # -----------------------------------------------------------------

    def create_client(
        self,
        name: str,
        email: str,
        phone: Optional[str] = None,
        risk_profile: str = "Moderate",
        pan_number: Optional[str] = None,
        investment_horizon_years: int = 5,
        max_drawdown_tolerance_pct: float = 20.0,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Onboard a new client with risk profiling."""
        client_id = f"client_{uuid.uuid4().hex[:12]}"
        client = {
            "id": client_id,
            "name": name,
            "email": email,
            "phone": phone,
            "risk_profile": risk_profile,
            "kyc_status": "Pending",
            "pan_number": pan_number,
            "investment_horizon_years": investment_horizon_years,
            "max_drawdown_tolerance_pct": max_drawdown_tolerance_pct,
            "notes": notes,
        }
        self.storage.save_client(client)
        logger.info(f"Created client {client_id}: {name}")
        return client

    def update_kyc_status(self, client_id: str, status: str) -> bool:
        """Update KYC verification status."""
        client = self.storage.get_client(client_id)
        if not client:
            return False
        client["kyc_status"] = status
        self.storage.save_client(client)
        return True

    # -----------------------------------------------------------------
    # Portfolio Management
    # -----------------------------------------------------------------

    def create_portfolio(
        self,
        client_id: str,
        name: str,
        strategy: str = "Multi-Asset Global",
        initial_capital: float = 0.0,
        benchmark_asset_id: Optional[str] = None,
        management_fee_pct: float = 2.0,
        performance_fee_pct: float = 20.0,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a new portfolio for a client with initial capital."""
        client = self.storage.get_client(client_id)
        if not client:
            raise ValueError(f"Client {client_id} not found")

        portfolio_id = f"port_{uuid.uuid4().hex[:12]}"
        portfolio = {
            "id": portfolio_id,
            "client_id": client_id,
            "name": name,
            "strategy": strategy,
            "benchmark_asset_id": benchmark_asset_id,
            "status": "Active",
            "inception_date": str(date.today()),
            "initial_capital": initial_capital,
            "current_cash": initial_capital,
            "management_fee_pct": management_fee_pct,
            "performance_fee_pct": performance_fee_pct,
            "high_water_mark": initial_capital,
            "notes": notes,
        }
        self.storage.save_portfolio(portfolio)
        logger.info(f"Created portfolio {portfolio_id} for client {client_id}")
        return portfolio

    # -----------------------------------------------------------------
    # Trade Execution
    # -----------------------------------------------------------------

    def execute_buy(
        self,
        portfolio_id: str,
        asset_id: str,
        quantity: float,
        price: float,
        fees: float = 0.0,
        suggestion_id: Optional[str] = None,
        executed_by: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute a buy order. Deducts cash, creates/updates holding, logs transaction.
        Returns the transaction record.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        total_cost = (quantity * price) + fees
        current_cash = float(portfolio.get("current_cash", 0))
        if total_cost > current_cash:
            raise ValueError(
                f"Insufficient cash: need {total_cost:.2f} but only {current_cash:.2f} available"
            )

        # Update cash
        new_cash = current_cash - total_cost
        self.storage.update_portfolio_cash(portfolio_id, new_cash)

        # Update or create holding
        self._update_holding_on_buy(portfolio_id, asset_id, quantity, price)

        # Log transaction
        txn_id = f"txn_{uuid.uuid4().hex[:12]}"
        txn = {
            "id": txn_id,
            "portfolio_id": portfolio_id,
            "asset_id": asset_id,
            "action": "BUY",
            "quantity": quantity,
            "price": price,
            "total_value": total_cost,
            "fees": fees,
            "suggestion_id": suggestion_id,
            "executed_by": executed_by,
            "notes": notes,
        }
        self.storage.save_transaction(txn)

        # Update suggestion status if linked
        if suggestion_id:
            self.storage.update_suggestion_status(suggestion_id, "EXECUTED", executed_by)

        logger.info(f"BUY executed: {quantity} of {asset_id} @ {price} in {portfolio_id}")
        return txn

    def execute_sell(
        self,
        portfolio_id: str,
        asset_id: str,
        quantity: float,
        price: float,
        fees: float = 0.0,
        suggestion_id: Optional[str] = None,
        executed_by: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute a sell order. Credits cash, reduces holding, logs transaction.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        # Verify holding exists with sufficient quantity
        holdings_df = self.storage.get_holdings(portfolio_id)
        holding_row = holdings_df[holdings_df["asset_id"] == asset_id]
        if holding_row.empty:
            raise ValueError(f"No holding for {asset_id} in portfolio {portfolio_id}")

        current_qty = float(holding_row.iloc[0]["quantity"])
        if quantity > current_qty:
            raise ValueError(
                f"Cannot sell {quantity} units; only {current_qty} held"
            )

        total_proceeds = (quantity * price) - fees
        current_cash = float(portfolio.get("current_cash", 0))
        new_cash = current_cash + total_proceeds
        self.storage.update_portfolio_cash(portfolio_id, new_cash)

        # Update holding
        self._update_holding_on_sell(portfolio_id, asset_id, quantity)

        # Log transaction
        txn_id = f"txn_{uuid.uuid4().hex[:12]}"
        txn = {
            "id": txn_id,
            "portfolio_id": portfolio_id,
            "asset_id": asset_id,
            "action": "SELL",
            "quantity": quantity,
            "price": price,
            "total_value": total_proceeds,
            "fees": fees,
            "suggestion_id": suggestion_id,
            "executed_by": executed_by,
            "notes": notes,
        }
        self.storage.save_transaction(txn)

        if suggestion_id:
            self.storage.update_suggestion_status(suggestion_id, "EXECUTED", executed_by)

        logger.info(f"SELL executed: {quantity} of {asset_id} @ {price} in {portfolio_id}")
        return txn

    # -----------------------------------------------------------------
    # Holdings Valuation
    # -----------------------------------------------------------------

    def get_portfolio_snapshot(self, portfolio_id: str) -> Dict[str, Any]:
        """
        Get complete portfolio snapshot with current valuations, P&L, and weights.
        Uses latest price from DuckDB for each held asset.
        """
        portfolio = self.storage.get_portfolio(portfolio_id)
        if not portfolio:
            raise ValueError(f"Portfolio {portfolio_id} not found")

        client = self.storage.get_client(portfolio["client_id"])
        holdings_df = self.storage.get_holdings(portfolio_id)

        total_market_value = float(portfolio.get("current_cash", 0))
        holdings_list = []

        for _, h in holdings_df.iterrows():
            asset_id = h["asset_id"]
            qty = float(h["quantity"])
            avg_cost = float(h["avg_cost_price"])

            # Get latest price
            latest_price = self._get_latest_price(asset_id)
            mkt_val = qty * latest_price
            cost_basis = qty * avg_cost
            unrealized_pnl = mkt_val - cost_basis
            unrealized_pnl_pct = (unrealized_pnl / cost_basis * 100) if cost_basis > 0 else 0.0

            # Update the holding in DB with current prices
            self.storage.save_holding({
                "id": h["id"],
                "portfolio_id": portfolio_id,
                "asset_id": asset_id,
                "quantity": qty,
                "avg_cost_price": avg_cost,
                "current_price": latest_price,
                "market_value": mkt_val,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": unrealized_pnl_pct,
                "weight_pct": 0.0,  # will be updated below
            })

            total_market_value += mkt_val
            holdings_list.append({
                "holding_id": h["id"],
                "asset_id": asset_id,
                "asset_symbol": h.get("asset_symbol", ""),
                "asset_name": h.get("asset_name", ""),
                "asset_category": h.get("asset_category", ""),
                "quantity": qty,
                "avg_cost_price": round(avg_cost, 2),
                "current_price": round(latest_price, 2),
                "market_value": round(mkt_val, 2),
                "cost_basis": round(cost_basis, 2),
                "unrealized_pnl": round(unrealized_pnl, 2),
                "unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
                "weight_pct": 0.0,
            })

        # Compute weights
        for h in holdings_list:
            h["weight_pct"] = round(
                (h["market_value"] / total_market_value * 100) if total_market_value > 0 else 0.0, 2
            )

        cash_balance = float(portfolio.get("current_cash", 0))
        initial_capital = float(portfolio.get("initial_capital", 0))
        total_pnl = total_market_value - initial_capital
        total_pnl_pct = (total_pnl / initial_capital * 100) if initial_capital > 0 else 0.0

        return {
            "portfolio_id": portfolio_id,
            "portfolio_name": portfolio.get("name", ""),
            "client_name": client.get("name", "") if client else "",
            "strategy": portfolio.get("strategy", ""),
            "status": portfolio.get("status", "Active"),
            "inception_date": str(portfolio.get("inception_date", "")),
            "initial_capital": round(initial_capital, 2),
            "cash_balance": round(cash_balance, 2),
            "cash_weight_pct": round(
                (cash_balance / total_market_value * 100) if total_market_value > 0 else 0.0, 2
            ),
            "total_market_value": round(total_market_value, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "holdings_count": len(holdings_list),
            "holdings": holdings_list,
        }

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    def _get_latest_price(self, asset_id: str) -> float:
        """Get the most recent closing price for an asset from DuckDB."""
        result = self.storage.conn.execute(
            "SELECT close FROM price_data WHERE asset_id = ? AND close IS NOT NULL ORDER BY trade_date DESC LIMIT 1",
            [asset_id],
        ).fetchone()
        return float(result[0]) if (result and result[0] is not None) else 0.0

    def _update_holding_on_buy(
        self, portfolio_id: str, asset_id: str, quantity: float, price: float
    ):
        """Update or create holding with weighted average cost basis."""
        holdings_df = self.storage.get_holdings(portfolio_id)
        existing = holdings_df[holdings_df["asset_id"] == asset_id]

        if not existing.empty:
            row = existing.iloc[0]
            old_qty = float(row["quantity"])
            old_avg = float(row["avg_cost_price"])
            new_qty = old_qty + quantity
            new_avg = ((old_qty * old_avg) + (quantity * price)) / new_qty
            self.storage.save_holding({
                "id": row["id"],
                "portfolio_id": portfolio_id,
                "asset_id": asset_id,
                "quantity": new_qty,
                "avg_cost_price": new_avg,
            })
        else:
            holding_id = f"hold_{uuid.uuid4().hex[:12]}"
            self.storage.save_holding({
                "id": holding_id,
                "portfolio_id": portfolio_id,
                "asset_id": asset_id,
                "quantity": quantity,
                "avg_cost_price": price,
            })

    def _update_holding_on_sell(
        self, portfolio_id: str, asset_id: str, quantity: float
    ):
        """Reduce holding quantity. If zero, remove it."""
        holdings_df = self.storage.get_holdings(portfolio_id)
        existing = holdings_df[holdings_df["asset_id"] == asset_id]
        if existing.empty:
            return

        row = existing.iloc[0]
        old_qty = float(row["quantity"])
        new_qty = old_qty - quantity

        if new_qty <= 0.0001:
            self.storage.delete_holding(row["id"])
        else:
            self.storage.save_holding({
                "id": row["id"],
                "portfolio_id": portfolio_id,
                "asset_id": asset_id,
                "quantity": new_qty,
                "avg_cost_price": float(row["avg_cost_price"]),
            })
