"""
FinSight AI — Customer Portal API Router (Isolated, Read-Only, Client role only).
Mounted optionally onto the FastAPI gateway when ENABLE_CUSTOMER_PORTAL=true.
"""
from typing import Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException, Query

from services.auth.auth_service import require_role


def create_customer_router(
    storage,
    portfolio_manager,
    nav_calculator,
    fee_calculator,
) -> APIRouter:
    """Create the read-only Customer Portal API router with strict row-level security."""
    router = APIRouter(prefix="/api/v1/customer", tags=["Customer Portal"])

    def _verify_ownership(portfolio_id: str, user: Dict[str, Any]) -> Dict[str, Any]:
        client_id = user.get("client_id")
        portfolio = storage.get_portfolio(portfolio_id)
        if not portfolio or portfolio.get("client_id") != client_id:
            raise HTTPException(
                status_code=403,
                detail="Access denied — this portfolio does not belong to you",
            )
        return portfolio

    def _sanitize_transactions(txns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "date": str(t.get("executed_at", ""))[:19],
                "action": t.get("action"),
                "asset_name": t.get("asset_name"),
                "quantity": t.get("quantity"),
                "price": t.get("price"),
                "total_value": t.get("total_value"),
                "fees": t.get("fees"),
            }
            for t in txns
        ]

    @router.get("/portfolio")
    def customer_get_portfolio(user=Depends(require_role("Client"))):
        """Customer: get own portfolio summary."""
        client_id = user.get("client_id")
        if not client_id:
            raise HTTPException(status_code=403, detail="No client profile linked")

        portfolios = storage.get_portfolios(client_id=client_id)
        if not portfolios:
            return {"message": "No portfolios found", "portfolios": []}

        result = []
        for p in portfolios:
            try:
                snapshot = portfolio_manager.get_portfolio_snapshot(p["id"])
                nav_data = nav_calculator.compute_nav(p["id"])
                result.append({
                    "portfolio_id": p["id"],
                    "name": p["name"],
                    "strategy": p.get("strategy"),
                    "status": p.get("status"),
                    "inception_date": str(p.get("inception_date", ""))[:10],
                    "total_aum": nav_data["total_aum"],
                    "nav_per_unit": nav_data["nav_per_unit"],
                    "itd_return_pct": nav_data.get("itd_return_pct", 0),
                    "holdings_count": snapshot["holdings_count"],
                    "cash_balance": snapshot["cash_balance"],
                    "total_pnl": snapshot.get("total_pnl", 0),
                    "total_pnl_pct": snapshot.get("total_pnl_pct", 0),
                })
            except Exception:
                result.append({"portfolio_id": p["id"], "name": p["name"], "error": "Unable to compute snapshot"})

        return {"count": len(result), "portfolios": result}

    @router.get("/portfolio/{portfolio_id}/holdings")
    def customer_get_holdings(portfolio_id: str, user=Depends(require_role("Client"))):
        """Customer: get own portfolio holdings."""
        _verify_ownership(portfolio_id, user)
        try:
            snapshot = portfolio_manager.get_portfolio_snapshot(portfolio_id)
            return {
                "portfolio_id": portfolio_id,
                "holdings": snapshot.get("holdings", []),
                "cash_balance": snapshot["cash_balance"],
                "total_pnl": snapshot.get("total_pnl", 0),
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("/portfolio/{portfolio_id}/transactions")
    def customer_get_transactions(
        portfolio_id: str,
        limit: int = Query(50),
        user=Depends(require_role("Client")),
    ):
        """Customer: get own transaction history."""
        _verify_ownership(portfolio_id, user)
        txns = storage.get_transactions(portfolio_id, limit=limit)
        clean_txns = _sanitize_transactions(txns)
        return {"count": len(clean_txns), "transactions": clean_txns}

    @router.get("/portfolio/{portfolio_id}/performance")
    def customer_get_performance(portfolio_id: str, user=Depends(require_role("Client"))):
        """Customer: get own portfolio performance & fees."""
        _verify_ownership(portfolio_id, user)
        try:
            nav_data = nav_calculator.compute_nav(portfolio_id)
            fee_data = fee_calculator.compute_fees(portfolio_id)
            benchmark = {}
            try:
                benchmark = nav_calculator.benchmark_comparison(portfolio_id)
            except Exception:
                pass

            return {
                "portfolio_id": portfolio_id,
                "nav_per_unit": nav_data["nav_per_unit"],
                "total_aum": nav_data["total_aum"],
                "itd_return_pct": nav_data.get("itd_return_pct", 0),
                "high_water_mark": nav_data.get("high_water_mark", 0),
                "fees": {
                    "quarterly_management_fee": fee_data["quarterly_management_fee"],
                    "performance_fee": fee_data["performance_fee"],
                    "fee_drag_pct": fee_data["fee_drag_pct"],
                },
                "benchmark": benchmark if benchmark and "error" not in benchmark else None,
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("/portfolio/{portfolio_id}/statement")
    def customer_get_statement(portfolio_id: str, user=Depends(require_role("Client"))):
        """Customer: get downloadable read-only portfolio statement summary."""
        portfolio = _verify_ownership(portfolio_id, user)
        try:
            snapshot = portfolio_manager.get_portfolio_snapshot(portfolio_id)
            nav_data = nav_calculator.compute_nav(portfolio_id)
            fee_data = fee_calculator.compute_fees(portfolio_id)
            clean_txns = _sanitize_transactions(storage.get_transactions(portfolio_id, limit=50))
            return {
                "portfolio_id": portfolio_id,
                "portfolio_name": portfolio.get("name"),
                "strategy": portfolio.get("strategy"),
                "generated_at": nav_data["computed_at"],
                "summary": {
                    "total_aum": nav_data["total_aum"],
                    "nav_per_unit": nav_data["nav_per_unit"],
                    "itd_return_pct": nav_data.get("itd_return_pct", 0),
                    "cash_balance": snapshot["cash_balance"],
                    "total_pnl": snapshot.get("total_pnl", 0),
                    "total_pnl_pct": snapshot.get("total_pnl_pct", 0),
                },
                "holdings": snapshot.get("holdings", []),
                "recent_transactions": clean_txns,
                "fees": {
                    "quarterly_management_fee": fee_data["quarterly_management_fee"],
                    "performance_fee": fee_data["performance_fee"],
                },
            }
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    return router
