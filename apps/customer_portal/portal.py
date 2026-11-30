"""
FinSight AI — Customer Read-Only Portal (Phase 4).
A lightweight Streamlit application for customers to view their portfolio
performance, holdings, transactions, and NAV — strictly read-only.

Security:
  - Customers authenticate with email + password → JWT token
  - Row-level security: customers see ONLY their own data
  - NO access to AI Copilot, trade suggestions, raw ML models, or internal analytics
  - 30-minute inactivity timeout (enforced via JWT expiry)
"""

import os
import sys
import json
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add root path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.data_ingestion.storage.db import StorageEngine
from services.auth.auth_service import AuthService, Role
from services.auth.jwt_handler import JWTHandler
from services.portfolio_service.portfolio_manager import PortfolioManager
from services.portfolio_service.nav_calculator import NAVCalculator
from services.portfolio_service.fee_calculator import FeeCalculator
from services.common.config import get_settings

get_settings()

st.set_page_config(
    page_title="FinSight — My Portfolio",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom branding
st.markdown("""
<style>
    .portal-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .portal-sub {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
    }
    .stButton > button {
        border-radius: 8px;
    }
    .positive { color: #16a34a; font-weight: 600; }
    .negative { color: #dc2626; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_services():
    storage = StorageEngine()
    auth = AuthService(storage)
    portfolio_mgr = PortfolioManager(storage)
    nav_calc = NAVCalculator(storage)
    fee_calc = FeeCalculator(storage)
    return storage, auth, portfolio_mgr, nav_calc, fee_calc


storage, auth_service, portfolio_mgr, nav_calc, fee_calc = get_services()


# =============================================================================
# Authentication Gate
# =============================================================================

def show_login_page():
    """Display login form for customer portal."""
    st.markdown('<div class="portal-header">💼 FinSight — My Portfolio</div>', unsafe_allow_html=True)
    st.markdown('<div class="portal-sub">Secure read-only access to your investment portfolio.</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("### Sign In")
        with st.form("login_form"):
            email = st.text_input("Email Address", placeholder="your@email.com")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submitted:
                if not email or not password:
                    st.error("Please enter both email and password.")
                else:
                    result = auth_service.authenticate(email, password)
                    if result is None:
                        st.error("❌ Invalid email or password.")
                    elif result["role"] != Role.CLIENT.value:
                        st.error("❌ This portal is for customers only. Internal team members should use the Command Center.")
                    else:
                        st.session_state["auth_token"] = result["token"]
                        st.session_state["user"] = result
                        # Log the login
                        auth_service.log_action(
                            user_id=result["user_id"],
                            user_email=result["email"],
                            user_role=result["role"],
                            action="CUSTOMER_LOGIN",
                            resource="customer_portal",
                        )
                        st.rerun()

        st.caption("🔒 Your data is encrypted and protected. Contact your portfolio manager for account issues.")


def get_authenticated_user():
    """Check if user is authenticated and token is valid."""
    if "auth_token" not in st.session_state:
        return None

    try:
        payload = JWTHandler.verify_token(st.session_state["auth_token"])
        return payload
    except Exception:
        # Token expired or invalid
        st.session_state.pop("auth_token", None)
        st.session_state.pop("user", None)
        return None


# =============================================================================
# Main Portal Content
# =============================================================================

def show_portal(user: dict):
    """Show the customer portal for an authenticated user."""
    client_id = user.get("client_id")

    # Header with logout
    h1, h2, h3 = st.columns([6, 2, 2])
    with h1:
        st.markdown(f'<div class="portal-header">💼 My Portfolio</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="portal-sub">Welcome, {user["name"]} • {user["email"]}</div>', unsafe_allow_html=True)
    with h3:
        if st.button("🚪 Sign Out"):
            auth_service.log_action(
                user_id=user["sub"],
                user_email=user["email"],
                user_role=user["role"],
                action="CUSTOMER_LOGOUT",
                resource="customer_portal",
            )
            st.session_state.pop("auth_token", None)
            st.session_state.pop("user", None)
            st.rerun()

    if not client_id:
        st.warning("Your account is not linked to a client profile. Please contact your portfolio manager.")
        return

    # Get client info
    client = storage.get_client(client_id)
    if not client:
        st.error("Client profile not found. Please contact support.")
        return

    # Get portfolios for this client only (row-level security)
    portfolios = storage.get_portfolios(client_id=client_id)

    if not portfolios:
        st.info("No portfolios found. Your portfolio manager will set up your investment portfolio.")
        return

    # Navigation tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Portfolio Overview",
        "📋 Holdings",
        "💰 Transactions",
        "📈 Performance",
    ])

    # Let customer select portfolio if they have multiple
    if len(portfolios) > 1:
        port_map = {p["name"]: p["id"] for p in portfolios}
        selected_name = st.sidebar.selectbox("Select Portfolio", list(port_map.keys()))
        portfolio_id = port_map[selected_name]
    else:
        portfolio_id = portfolios[0]["id"]

    portfolio = storage.get_portfolio(portfolio_id)

    # =========================================================================
    # Tab 1: Portfolio Overview
    # =========================================================================
    with tab1:
        st.subheader("Portfolio Summary")

        try:
            nav_data = nav_calc.compute_nav(portfolio_id)
            snapshot = portfolio_mgr.get_portfolio_snapshot(portfolio_id)

            # Key metrics row 1
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Portfolio Value", f"₹{nav_data['total_aum']:,.0f}")
            m2.metric("NAV per Unit", f"{nav_data['nav_per_unit']:.4f}")

            itd_ret = nav_data.get("itd_return_pct", 0)
            m3.metric(
                "Inception-to-Date Return",
                f"{itd_ret:+.2f}%",
                delta=f"{itd_ret:+.2f}%",
                delta_color="normal" if itd_ret >= 0 else "inverse",
            )
            m4.metric("Number of Holdings", f"{snapshot['holdings_count']}")

            # Key metrics row 2
            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Cash Balance", f"₹{snapshot['cash_balance']:,.0f}")
            m6.metric("Strategy", portfolio.get("strategy", "N/A"))
            m7.metric("Status", portfolio.get("status", "N/A"))
            m8.metric("Inception Date", str(portfolio.get("inception_date", "N/A"))[:10])

            # Allocation pie chart
            if snapshot.get("holdings"):
                st.markdown("---")
                st.subheader("Asset Allocation")
                h_df = pd.DataFrame(snapshot["holdings"])
                if not h_df.empty and "market_value" in h_df.columns:
                    # Add cash as a row
                    cash_row = pd.DataFrame([{
                        "asset_name": "Cash",
                        "market_value": snapshot["cash_balance"],
                        "asset_category": "Cash",
                    }])
                    chart_df = pd.concat([h_df, cash_row], ignore_index=True, sort=False)
                    chart_df = chart_df[chart_df["market_value"] > 0]

                    c1, c2 = st.columns(2)
                    with c1:
                        fig = px.pie(
                            chart_df, values="market_value", names="asset_name",
                            title="Allocation by Asset",
                            hole=0.4,
                            color_discrete_sequence=px.colors.qualitative.Set3,
                        )
                        fig.update_traces(textposition="inside", textinfo="percent+label")
                        st.plotly_chart(fig, use_container_width=True)

                    with c2:
                        if "asset_category" in h_df.columns:
                            cat_data = h_df.groupby("asset_category")["market_value"].sum().reset_index()
                            # Add cash
                            cat_data = pd.concat([
                                cat_data,
                                pd.DataFrame([{"asset_category": "Cash", "market_value": snapshot["cash_balance"]}])
                            ], ignore_index=True, sort=False)
                            cat_data = cat_data[cat_data["market_value"] > 0]
                            fig2 = px.pie(
                                cat_data, values="market_value", names="asset_category",
                                title="Allocation by Category",
                                hole=0.4,
                                color_discrete_sequence=px.colors.qualitative.Pastel,
                            )
                            fig2.update_traces(textposition="inside", textinfo="percent+label")
                            st.plotly_chart(fig2, use_container_width=True)

        except Exception as e:
            st.error(f"Unable to load portfolio data: {e}")

    # =========================================================================
    # Tab 2: Holdings
    # =========================================================================
    with tab2:
        st.subheader("Current Holdings")

        try:
            snapshot = portfolio_mgr.get_portfolio_snapshot(portfolio_id)
            holdings = snapshot.get("holdings", [])

            if not holdings:
                st.info("No active holdings in this portfolio.")
            else:
                h_df = pd.DataFrame(holdings)
                display_cols = [
                    "asset_name", "asset_category", "quantity",
                    "avg_cost_price", "current_price", "market_value",
                    "unrealized_pnl", "unrealized_pnl_pct", "weight_pct",
                ]
                available = [c for c in display_cols if c in h_df.columns]
                rename_map = {
                    "asset_name": "Asset",
                    "asset_category": "Category",
                    "quantity": "Qty",
                    "avg_cost_price": "Avg Cost",
                    "current_price": "Current Price",
                    "market_value": "Market Value (₹)",
                    "unrealized_pnl": "P&L (₹)",
                    "unrealized_pnl_pct": "P&L %",
                    "weight_pct": "Weight %",
                }
                display_df = h_df[available].rename(columns=rename_map)
                st.dataframe(display_df, use_container_width=True, hide_index=True)

                # Total P&L summary
                total_pnl = snapshot.get("total_pnl", 0)
                total_pnl_pct = snapshot.get("total_pnl_pct", 0)
                st.markdown(f"""
                **Total Unrealized P&L**: ₹{total_pnl:,.0f} ({total_pnl_pct:+.2f}%)
                """)

        except Exception as e:
            st.error(f"Unable to load holdings: {e}")

    # =========================================================================
    # Tab 3: Transactions
    # =========================================================================
    with tab3:
        st.subheader("Transaction History")

        try:
            txns = storage.get_transactions(portfolio_id, limit=200)

            if not txns:
                st.info("No transactions recorded yet.")
            else:
                t_df = pd.DataFrame(txns)
                display_cols = [
                    "executed_at", "action", "asset_name", "quantity",
                    "price", "total_value", "fees",
                ]
                available = [c for c in display_cols if c in t_df.columns]
                rename_map = {
                    "executed_at": "Date",
                    "action": "Type",
                    "asset_name": "Asset",
                    "quantity": "Qty",
                    "price": "Price",
                    "total_value": "Total Value (₹)",
                    "fees": "Fees (₹)",
                }
                display_df = t_df[available].rename(columns=rename_map)
                st.dataframe(display_df, use_container_width=True, hide_index=True)

                # Summary stats
                if "action" in t_df.columns:
                    buys = t_df[t_df["action"] == "BUY"]
                    sells = t_df[t_df["action"] == "SELL"]
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Total Transactions", len(txns))
                    s2.metric("Buy Orders", len(buys))
                    s3.metric("Sell Orders", len(sells))

        except Exception as e:
            st.error(f"Unable to load transactions: {e}")

    # =========================================================================
    # Tab 4: Performance
    # =========================================================================
    with tab4:
        st.subheader("Performance Summary")

        try:
            nav_data = nav_calc.compute_nav(portfolio_id)
            fee_data = fee_calc.compute_fees(portfolio_id)

            # Performance metrics
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("NAV per Unit", f"{nav_data['nav_per_unit']:.4f}")
            p2.metric("ITD Return", f"{nav_data.get('itd_return_pct', 0):+.2f}%")
            p3.metric("Total AUM", f"₹{nav_data['total_aum']:,.0f}")
            p4.metric("High Water Mark", f"₹{nav_data.get('high_water_mark', 0):,.0f}")

            st.markdown("---")

            # Fee summary (transparency)
            st.subheader("Fee Summary")
            f1, f2, f3 = st.columns(3)
            f1.metric("Management Fee (Quarterly)", f"₹{fee_data['quarterly_management_fee']:,.0f}")
            f2.metric("Performance Fee", f"₹{fee_data['performance_fee']:,.0f}")
            f3.metric("Fee Impact", f"{fee_data['fee_drag_pct']:.3f}%")

            st.caption(f"""
            Management Fee: {fee_data.get('management_fee_rate_annual', '2.0%')} p.a. (charged quarterly) •
            Performance Fee: {fee_data.get('performance_fee_rate', '20.0%')} on gains above High Water Mark
            """)

            # Benchmark comparison (if available)
            st.markdown("---")
            st.subheader("Benchmark Comparison")
            try:
                benchmark = nav_calc.benchmark_comparison(portfolio_id)
                if "error" not in benchmark:
                    b1, b2, b3 = st.columns(3)
                    b1.metric(
                        "Portfolio Return",
                        f"{benchmark.get('portfolio_return_pct', 0):+.2f}%",
                    )
                    bench_ret = benchmark.get("benchmark_return_pct")
                    b2.metric(
                        f"Benchmark ({benchmark.get('benchmark_name', 'Index')})",
                        f"{bench_ret:+.2f}%" if bench_ret is not None else "N/A",
                    )
                    alpha = benchmark.get("alpha_pct")
                    b3.metric(
                        "Alpha (Excess Return)",
                        f"{alpha:+.2f}%" if alpha is not None else "N/A",
                        delta=f"{alpha:+.2f}%" if alpha is not None else None,
                        delta_color="normal" if (alpha or 0) >= 0 else "inverse",
                    )
                else:
                    st.info("Benchmark comparison unavailable — no benchmark assigned to this portfolio.")
            except Exception:
                st.info("Benchmark comparison unavailable.")

            # Statement Download (CSV)
            st.markdown("---")
            st.subheader("Download Portfolio Statement")
            statement_lines = [
                f"FinSight Investment Statement - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Client: {client.get('name', user['name'])} | Portfolio: {portfolio.get('name', portfolio_id)}",
                f"Total AUM: INR {nav_data['total_aum']:,.2f} | NAV/Unit: {nav_data['nav_per_unit']:.4f} | ITD Return: {nav_data.get('itd_return_pct', 0):+.2f}%",
                "",
            ]
            snapshot_stmt = portfolio_mgr.get_portfolio_snapshot(portfolio_id)
            if snapshot_stmt.get("holdings"):
                stmt_csv = pd.DataFrame(snapshot_stmt["holdings"])[
                    ["asset_name", "asset_category", "quantity", "avg_cost_price", "current_price", "market_value", "unrealized_pnl", "weight_pct"]
                ].to_csv(index=False)
                statement_csv = "\n".join(statement_lines) + stmt_csv
            else:
                statement_csv = "\n".join(statement_lines) + "No active holdings."
            st.download_button(
                label="📄 Download Holdings Statement (CSV)",
                data=statement_csv,
                file_name=f"finsight_statement_{portfolio_id}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Unable to load performance data: {e}")

    # Footer
    st.markdown("---")
    st.caption(
        "⚠️ **Disclaimer**: Past performance is not indicative of future results. "
        "Investment values can fluctuate. All data is for informational purposes. "
        "Contact your portfolio manager for investment advice."
    )
    st.caption("🔒 Secured by FinSight AI • Data encrypted in transit and at rest")


# =============================================================================
# Main App Router
# =============================================================================

user = get_authenticated_user()
if user is None:
    show_login_page()
else:
    show_portal(user)
