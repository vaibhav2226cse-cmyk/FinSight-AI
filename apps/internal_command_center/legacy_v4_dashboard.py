"""
FinSight AI — Internal Command Center Dashboard v4.0.
Production-grade interactive financial research, portfolio management,
compliance/audit trail, and AI intelligence portal for internal team.

Modules:
  1. 🌐 Global Market Overview
  2. 📉 Event Impact & Analogues
  3. 📈 Technical & Quant Deep Dive
  4. 🔗 Cross-Asset Correlation
  5. 🧠 AI/ML Predictive Intelligence
  6. 💼 Portfolio Command Center
  7. 📋 Trade Suggestions & Audit
  8. 🛡️ Risk Management & Stress Testing
  9. 🚨 Alerts & Monitoring
  10. 🤖 AI Copilot (RAG Chat)
  11. ⚖️ Compliance, Audit & Admin
"""

import os
import sys
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add root path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.data_ingestion.storage.db import StorageEngine
from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.analytics_engine.correlation.engine import CorrelationEngine
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.copilot_service.copilot_engine import FinSightCopilot
from services.portfolio_service.portfolio_manager import PortfolioManager
from services.portfolio_service.nav_calculator import NAVCalculator
from services.portfolio_service.fee_calculator import FeeCalculator
from services.trade_service.suggestion_engine import TradeSuggestionEngine
from services.risk_service.portfolio_risk import PortfolioRiskManager
from services.realtime_service.alert_monitor import AlertMonitorService
from services.auth.auth_service import AuthService, Role
from services.auth.jwt_handler import JWTHandler
from services.common.config import get_settings

st.set_page_config(
    page_title="FinSight AI — Internal Command Center",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-bull { background-color: #DCFCE7; color: #166534; }
    .badge-bear { background-color: #FEE2E2; color: #991B1B; }
    .badge-warn { background-color: #FEF3C7; color: #92400E; }
    .badge-info { background-color: #E0F2FE; color: #075985; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_services():
    storage = StorageEngine()
    model_registry = ModelRegistryService()
    copilot = FinSightCopilot(storage=storage, model_registry=model_registry)
    portfolio_mgr = PortfolioManager(storage)
    nav_calc = NAVCalculator(storage)
    fee_calc = FeeCalculator(storage)
    suggestion_eng = TradeSuggestionEngine(storage, model_registry)
    risk_mgr = PortfolioRiskManager(storage, model_registry)
    alert_mon = AlertMonitorService(storage, model_registry)
    auth_svc = AuthService(storage)
    return storage, model_registry, copilot, portfolio_mgr, nav_calc, fee_calc, suggestion_eng, risk_mgr, alert_mon, auth_svc

storage, model_registry, copilot, portfolio_mgr, nav_calc, fee_calc, suggestion_eng, risk_mgr, alert_mon, auth_svc = get_services()
_settings = get_settings()

# Internal Authentication Gate
INTERNAL_ROLES = {Role.CIO.value, Role.PORTFOLIO_MANAGER.value, Role.ANALYST.value, Role.COMPLIANCE.value}


def _check_internal_auth():
    if "internal_token" not in st.session_state:
        return None
    try:
        payload = JWTHandler.verify_token(st.session_state["internal_token"])
        if payload.get("role") not in INTERNAL_ROLES:
            return None
        return payload
    except Exception:
        st.session_state.pop("internal_token", None)
        st.session_state.pop("internal_user", None)
        return None


_auth_user = _check_internal_auth()
if _auth_user is None:
    st.markdown('<div class="main-header">🔒 FinSight AI — Internal Command Center</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Authorized Internal Team Only (CIO • Portfolio Manager • Analyst • Compliance)</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        with st.form("internal_login"):
            email = st.text_input("Work Email", placeholder="name@finsight.ai")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In", type="primary", use_container_width=True):
                res = auth_svc.authenticate(email, pw)
                if not res:
                    st.error("❌ Invalid credentials.")
                elif res["role"] not in INTERNAL_ROLES:
                    st.error("❌ Customer accounts cannot access the Internal Command Center.")
                else:
                    st.session_state["internal_token"] = res["token"]
                    st.session_state["internal_user"] = res
                    auth_svc.log_action(res["user_id"], res["email"], res["role"], "INTERNAL_LOGIN", "command_center")
                    st.rerun()
        if not _settings.is_production:
            st.caption("Development mode hint: default CIO `admin@finsight.ai` / `admin123`")
    st.stop()

# Sidebar Navigation
st.sidebar.title("FinSight AI")
st.sidebar.caption(f"Internal Command Center • v4.0 ({_settings.app_env})")
st.sidebar.info(f"👤 **{_auth_user['name']}**\nRole: `{_auth_user['role']}`")
if st.sidebar.button("🚪 Sign Out"):
    auth_svc.log_action(_auth_user["sub"], _auth_user["email"], _auth_user["role"], "INTERNAL_LOGOUT", "command_center")
    st.session_state.pop("internal_token", None)
    st.session_state.pop("internal_user", None)
    st.rerun()

nav = st.sidebar.radio(
    "Modules",
    [
        "🌐 Global Market Overview",
        "📉 Event Impact & Analogues",
        "📈 Technical & Quant Deep Dive",
        "🔗 Cross-Asset Correlation",
        "🧠 AI/ML Predictive Intelligence",
        "💼 Portfolio Command Center",
        "📋 Trade Suggestions & Audit",
        "🛡️ Risk Management & Stress Testing",
        "🚨 Alerts & Monitoring",
        "🤖 AI Copilot (RAG Chat)",
        "⚖️ Compliance, Audit & Admin"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("🔒 **Security Mode**: Internal Team VPN Only")
st.sidebar.caption("⚖️ **Compliance**: Audited & Fiduciary Protected")


# =============================================================================
# 1. Global Market Overview
# =============================================================================
if nav == "🌐 Global Market Overview":
    st.markdown('<div class="main-header">🌐 Global Financial Market Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Unified multi-decade asset coverage: Global Equities, Commodities, and Crypto.</div>', unsafe_allow_html=True)

    assets = storage.get_assets()
    total_assets = len(assets)
    total_bars = storage.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]
    total_events = storage.conn.execute("SELECT COUNT(*) FROM historical_events").fetchone()[0]
    total_impacts = storage.conn.execute("SELECT COUNT(*) FROM event_impact_metrics").fetchone()[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracked Assets", f"{total_assets}")
    c2.metric("Historical Daily Bars", f"{total_bars:,}")
    c3.metric("Cataloged Events", f"{total_events}")
    c4.metric("Computed Impact Models", f"{total_impacts}")

    st.markdown("---")
    st.subheader("Asset Coverage & Historical Depth")

    asset_data = []
    for a in assets:
        summary = storage.conn.execute("""
            SELECT MIN(trade_date) as start_date, MAX(trade_date) as end_date, COUNT(*) as bars,
                   AVG(daily_return) as avg_ret, STDDEV(daily_return)*SQRT(252) as ann_vol
            FROM price_data WHERE asset_id = ?
        """, [a["id"]]).df()
        row = summary.iloc[0]
        asset_data.append({
            "Asset": a["name"],
            "Symbol": a["symbol"],
            "Category": a["category"],
            "Country / Region": a["country"],
            "Currency": a["currency"],
            "From": str(row["start_date"])[:10] if pd.notnull(row["start_date"]) else "N/A",
            "To": str(row["end_date"])[:10] if pd.notnull(row["end_date"]) else "N/A",
            "Historical Bars": int(row["bars"]) if pd.notnull(row["bars"]) else 0,
            "Ann. Volatility (%)": f"{row['ann_vol']:.1f}%" if pd.notnull(row["ann_vol"]) else "N/A"
        })

    coverage_df = pd.DataFrame(asset_data)
    st.dataframe(coverage_df, use_container_width=True, hide_index=True)


# =============================================================================
# 2. Event Impact & Analogues Explorer
# =============================================================================
elif nav == "📉 Event Impact & Analogues":
    st.markdown('<div class="main-header">📉 Historical Event Impact & Cross-Country Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Measure peak-to-trough drawdowns, recovery times, and volatility spikes across major crises.</div>', unsafe_allow_html=True)

    events = storage.get_events()
    event_options = {e["name"]: e["id"] for e in events}
    selected_event_name = st.selectbox("Select Historical Event to Analyze", list(event_options.keys()), index=min(8, len(events)-1))
    selected_event_id = event_options[selected_event_name]

    impacts_df = storage.get_event_impacts(event_id=selected_event_id)

    if not impacts_df.empty:
        summary = EventImpactAnalyzer.generate_cross_country_comparison(impacts_df)
        event_info = events[[e["id"] for e in events].index(selected_event_id)]

        st.info(f"**Category**: {event_info['category']} | **Start Date**: {event_info['start_date']} | **Severity**: {event_info['severity']}\n\n{event_info.get('description', '')}")

        c1, c2 = st.columns(2)

        with c1:
            fig_dd = px.bar(summary, x="max_drawdown_pct", y="asset_name", color="asset_country", orientation="h",
                title=f"Peak-to-Trough Drawdown (%) — {selected_event_name}",
                labels={"max_drawdown_pct": "Max Drawdown (%)", "asset_name": "Asset"})
            fig_dd.update_layout(yaxis={'categoryorder':'total descending'})
            st.plotly_chart(fig_dd, use_container_width=True)

        with c2:
            fig_rec = px.bar(summary, x="recovery_days", y="asset_name", color="asset_category", orientation="h",
                title=f"Trading Days to Recover — {selected_event_name}",
                labels={"recovery_days": "Recovery Days", "asset_name": "Asset"})
            st.plotly_chart(fig_rec, use_container_width=True)

        st.subheader("Cross-Country & Cross-Asset Metric Breakdown")
        st.dataframe(summary, use_container_width=True, hide_index=True)


# =============================================================================
# 3. Technical & Quant Deep Dive
# =============================================================================
elif nav == "📈 Technical & Quant Deep Dive":
    st.markdown('<div class="main-header">📈 Quantitative Analytics & Technical Deep Dive</div>', unsafe_allow_html=True)

    assets = storage.get_assets()
    asset_map = {f"{a['name']} ({a['symbol']})": a["id"] for a in assets}
    selected_asset_label = st.selectbox("Select Asset", list(asset_map.keys()), index=min(10, len(assets)-1))
    selected_asset_id = asset_map[selected_asset_label]

    df = storage.get_prices(selected_asset_id)
    if not df.empty and len(df) >= 50:
        bars_to_show = st.slider("Lookback Bars", min_value=60, max_value=1000, value=250, step=30)
        recent_df = df.tail(bars_to_show).copy()

        tech_df = TechnicalIndicatorEngine.compute_all(recent_df)
        risk_prof = RiskMetricsEngine.comprehensive_risk_profile(recent_df["close"], recent_df["daily_return"])

        k1, k2, k3, k4, k5 = st.columns(5)
        var95 = risk_prof["value_at_risk"]["historical_var_95"]
        cvar95 = risk_prof["conditional_var_expected_shortfall"]["cvar_95"]
        mdd = risk_prof["max_drawdown"]["max_drawdown_pct"]
        sharpe = risk_prof["risk_adjusted_ratios"]["sharpe_ratio"]
        sortino = risk_prof["risk_adjusted_ratios"]["sortino_ratio"]

        k1.metric("Daily VaR (95%)", f"-{var95:.2f}%")
        k2.metric("Expected Shortfall (CVaR)", f"-{cvar95:.2f}%")
        k3.metric("Max Drawdown", f"{mdd:.2f}%")
        k4.metric("Sharpe Ratio", f"{sharpe:.2f}")
        k5.metric("Sortino Ratio", f"{sortino:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=tech_df['trade_date'], open=tech_df['open'], high=tech_df['high'], low=tech_df['low'], close=tech_df['close'], name="OHLC"))
        fig.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['sma_20'], line=dict(color='orange', width=1.5), name="SMA 20"))
        fig.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['sma_50'], line=dict(color='blue', width=1.5), name="SMA 50"))
        fig.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['bb_upper'], line=dict(color='gray', dash='dash', width=1), name="Upper BB"))
        fig.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['bb_lower'], line=dict(color='gray', dash='dash', width=1), name="Lower BB"))
        fig.update_layout(title=f"{selected_asset_label} — Candlestick & Moving Averages", xaxis_rangeslider_visible=False, height=500)
        st.plotly_chart(fig, use_container_width=True)

        o1, o2 = st.columns(2)
        with o1:
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['rsi_14'], line=dict(color='purple', width=2), name="RSI 14"))
            fig_rsi.add_hline(y=70, line=dict(color='red', dash='dash'), annotation_text="Overbought (70)")
            fig_rsi.add_hline(y=30, line=dict(color='green', dash='dash'), annotation_text="Oversold (30)")
            fig_rsi.update_layout(title="RSI (14-day Wilder Smoothing)", yaxis=dict(range=[0, 100]), height=300)
            st.plotly_chart(fig_rsi, use_container_width=True)

        with o2:
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['macd_line'], line=dict(color='blue'), name="MACD"))
            fig_macd.add_trace(go.Scatter(x=tech_df['trade_date'], y=tech_df['macd_signal'], line=dict(color='orange'), name="Signal"))
            fig_macd.add_trace(go.Bar(x=tech_df['trade_date'], y=tech_df['macd_hist'], name="Histogram", marker_color='gray'))
            fig_macd.update_layout(title="MACD (12, 26, 9)", height=300)
            st.plotly_chart(fig_macd, use_container_width=True)


# =============================================================================
# 4. Cross-Asset Correlation
# =============================================================================
elif nav == "🔗 Cross-Asset Correlation":
    st.markdown('<div class="main-header">🔗 Cross-Asset Correlation & Risk Clustering</div>', unsafe_allow_html=True)

    assets = storage.get_assets()
    asset_ids = [a["id"] for a in assets]
    sym_map = {a["id"]: a["symbol"] for a in assets}

    window = st.select_slider("Correlation Lookback Window (Trading Days)", options=[30, 60, 90, 180, 252, 504], value=252)

    series_dict = {}
    for aid in asset_ids:
        df_p = storage.get_prices(aid)
        if not df_p.empty:
            s = df_p.set_index("trade_date")["daily_return"].dropna()
            if len(s) >= window // 2:
                series_dict[sym_map.get(aid, aid)] = s

    if len(series_dict) >= 2:
        ret_df = pd.DataFrame(series_dict).dropna().tail(window)
        corr = CorrelationEngine.correlation_matrix(ret_df)

        fig_heat = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
            zmin=-1.0, zmax=1.0, title=f"Cross-Asset Correlation Heatmap ({window}-Day Lookback)")
        st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Correlation Matrix Table")
        st.dataframe(corr.round(3), use_container_width=True)


# =============================================================================
# 5. AI/ML Predictive Intelligence
# =============================================================================
elif nav == "🧠 AI/ML Predictive Intelligence":
    st.markdown('<div class="main-header">🧠 AI/ML Predictive Engine & Market Regimes</div>', unsafe_allow_html=True)

    assets = storage.get_assets()
    asset_map = {f"{a['name']} ({a['symbol']})": a["id"] for a in assets}
    selected_asset = st.selectbox("Select Target Asset for AI Intelligence", list(asset_map.keys()), index=0)
    aid = asset_map[selected_asset]

    with st.spinner("Generating AI Model Intelligence..."):
        intel = model_registry.get_asset_intelligence(aid, storage)

    if "regime_analysis" in intel:
        regime = intel["regime_analysis"]["current_regime"]
        guidance = intel["regime_analysis"]["allocation_guidance"]
        anom = intel["anomaly_monitoring"]
        trend = intel.get("trend_forecast")

        m1, m2, m3 = st.columns(3)
        m1.metric("Current Market Regime", regime, guidance.get("equity_exposure", "N/A"))
        m2.metric("Anomaly Alert Level", anom["alert_level"], anom["anomaly_type"])
        if trend:
            t1 = trend["horizon_1d"]
            m3.metric("1-Day ML Trend Forecast", t1["direction"], f"Prob: {t1['prob_up']:.1%}")

        st.markdown("---")
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("📊 Regime Probability Distribution")
            probs = intel["regime_analysis"]["regime_probabilities"]
            prob_df = pd.DataFrame(list(probs.items()), columns=["Regime", "Probability"])
            fig_p = px.bar(prob_df, x="Regime", y="Probability", color="Regime", title="Posterior State Probabilities")
            st.plotly_chart(fig_p, use_container_width=True)

        with c2:
            st.subheader("🎯 Multi-Horizon Return & Direction Forecast")
            if trend:
                t1 = trend["horizon_1d"]
                t5 = trend["horizon_5d"]
                st.write(f"- **1-Day Outlook**: **{t1['direction']}** | Expected Return: `{t1['expected_return_pct']:+.2f}%` | Confidence: `{t1['confidence_score']:.1%}`")
                st.write(f"- **5-Day Outlook**: **{t5['direction']}** | Expected Return: `{t5['expected_return_pct']:+.2f}%` | Confidence: `{t5['confidence_score']:.1%}`")
                st.info("💡 **Fiduciary Notice**: Predictions are calibrated Bayesian probabilities based on historical pattern matching, never guarantees.")

        st.markdown("---")
        st.subheader("⚡ Emerging Crisis Stress Test (XGBoost)")
        s1, s2, s3 = st.columns(3)
        ev_cat = s1.selectbox("Event Category", ["Financial Crisis", "Geopolitical Crisis", "Pandemic", "Commodity Shock"])
        ev_sev = s2.selectbox("Severity Tier", ["Moderate", "Severe", "Catastrophic"])
        vol_spike = s3.slider("Anticipated Volatility Spike", 1.0, 5.0, 2.2, 0.2)

        pred_stress = model_registry.event_predictor.predict_impact(
            event_category=ev_cat, severity=ev_sev, asset_category="Equity", volatility_spike_ratio=vol_spike
        )

        st.write(f"- **Projected Peak-to-Trough Drawdown**: `{pred_stress['predicted_max_drawdown_pct']:.1f}%`")
        st.write(f"- **Estimated Time to Full Recovery**: `{pred_stress['predicted_recovery_days']} trading days`")
        st.write(f"- **Risk Classification**: `{pred_stress['risk_tier']}`")
        if pred_stress["hedging_recommended"]:
            st.warning("⚠️ **Hedging Alert**: Tail-risk drawdown exceeds 12%. Consider portfolio index put options or increased safe-haven weighting.")


# =============================================================================
# 6. Portfolio Command Center (Phase 3)
# =============================================================================
elif nav == "💼 Portfolio Command Center":
    st.markdown('<div class="main-header">💼 Portfolio Command Center</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Client management, portfolio oversight, holdings valuation, and trade execution.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["👤 Client Management", "📊 Portfolio Overview", "💰 Execute Trade"])

    with tab1:
        st.subheader("Onboard New Client")
        with st.form("create_client"):
            cl_name = st.text_input("Client Name", "")
            cl_email = st.text_input("Email", "")
            cl_phone = st.text_input("Phone (optional)", "")
            cl_risk = st.selectbox("Risk Profile", ["Conservative", "Moderate", "Aggressive", "Ultra Aggressive"])
            cl_pan = st.text_input("PAN Number (optional)", "")
            cl_horizon = st.slider("Investment Horizon (years)", 1, 20, 5)
            cl_dd = st.slider("Max Drawdown Tolerance (%)", 5.0, 50.0, 20.0, 1.0)
            submitted = st.form_submit_button("Create Client")
            if submitted and cl_name and cl_email:
                client = portfolio_mgr.create_client(
                    name=cl_name, email=cl_email, phone=cl_phone or None,
                    risk_profile=cl_risk, pan_number=cl_pan or None,
                    investment_horizon_years=cl_horizon,
                    max_drawdown_tolerance_pct=cl_dd
                )
                st.success(f"✅ Client created: {client['id']}")

        st.markdown("---")
        st.subheader("Existing Clients")
        clients = storage.get_clients()
        if clients:
            st.dataframe(pd.DataFrame(clients)[["id", "name", "email", "risk_profile", "kyc_status"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("No clients onboarded yet. Use the form above to add one.")

    with tab2:
        st.subheader("Portfolio Overview")
        portfolios = storage.get_portfolios()

        if not portfolios:
            st.info("No portfolios created yet.")
            with st.form("create_portfolio"):
                clients = storage.get_clients()
                if clients:
                    client_map = {c["name"]: c["id"] for c in clients}
                    sel_client = st.selectbox("Client", list(client_map.keys()))
                    p_name = st.text_input("Portfolio Name", "Global Multi-Asset")
                    p_strategy = st.selectbox("Strategy", ["Multi-Asset Global", "India Equity Focus", "Commodities & Crypto", "Fixed Income"])
                    p_capital = st.number_input("Initial Capital (₹)", min_value=100000.0, value=10000000.0, step=100000.0)
                    assets_list = storage.get_assets()
                    bench_map = {f"{a['name']}": a["id"] for a in assets_list}
                    p_bench = st.selectbox("Benchmark", list(bench_map.keys()))
                    p_submit = st.form_submit_button("Create Portfolio")
                    if p_submit:
                        portfolio = portfolio_mgr.create_portfolio(
                            client_id=client_map[sel_client], name=p_name,
                            strategy=p_strategy, initial_capital=p_capital,
                            benchmark_asset_id=bench_map[p_bench],
                        )
                        st.success(f"✅ Portfolio created: {portfolio['id']}")
                        st.rerun()
                else:
                    st.warning("Create a client first.")
        else:
            port_map = {f"{p['name']} ({p['id']})": p["id"] for p in portfolios}
            selected_port = st.selectbox("Select Portfolio", list(port_map.keys()))
            port_id = port_map[selected_port]

            snapshot = portfolio_mgr.get_portfolio_snapshot(port_id)
            nav_data = nav_calc.compute_nav(port_id)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total AUM", f"₹{nav_data['total_aum']:,.0f}")
            m2.metric("NAV per Unit", f"{nav_data['nav_per_unit']:.4f}")
            m3.metric("ITD Return", f"{nav_data['itd_return_pct']:+.2f}%")
            m4.metric("Holdings", f"{snapshot['holdings_count']}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Cash Balance", f"₹{snapshot['cash_balance']:,.0f}")
            m6.metric("Cash Weight", f"{snapshot['cash_weight_pct']:.1f}%")
            m7.metric("Total P&L", f"₹{snapshot['total_pnl']:,.0f}")
            pnl_color = "normal" if snapshot['total_pnl'] >= 0 else "inverse"
            m8.metric("P&L %", f"{snapshot['total_pnl_pct']:+.2f}%")

            if snapshot["holdings"]:
                st.subheader("Current Holdings")
                h_df = pd.DataFrame(snapshot["holdings"])
                display_cols = ["asset_name", "asset_category", "quantity", "avg_cost_price",
                                "current_price", "market_value", "unrealized_pnl", "unrealized_pnl_pct", "weight_pct"]
                available = [c for c in display_cols if c in h_df.columns]
                st.dataframe(h_df[available], use_container_width=True, hide_index=True)

                # Allocation pie chart
                fig_pie = px.pie(h_df, values="market_value", names="asset_name",
                    title="Portfolio Allocation by Market Value")
                st.plotly_chart(fig_pie, use_container_width=True)

            # Fee info
            fee_data = fee_calc.compute_fees(port_id)
            st.subheader("Fee Summary")
            f1, f2, f3 = st.columns(3)
            f1.metric("Quarterly Management Fee", f"₹{fee_data['quarterly_management_fee']:,.0f}")
            f2.metric("Performance Fee", f"₹{fee_data['performance_fee']:,.0f}")
            f3.metric("Fee Drag", f"{fee_data['fee_drag_pct']:.3f}%")

    with tab3:
        st.subheader("Execute Trade")
        portfolios = storage.get_portfolios()
        if portfolios:
            port_map = {f"{p['name']} ({p['id']})": p["id"] for p in portfolios}
            sel_port = st.selectbox("Portfolio", list(port_map.keys()), key="trade_port")
            trade_port_id = port_map[sel_port]

            with st.form("trade_form"):
                assets_list = storage.get_assets()
                asset_map = {f"{a['name']} ({a['symbol']})": a["id"] for a in assets_list}
                sel_asset = st.selectbox("Asset", list(asset_map.keys()))
                trade_action = st.radio("Action", ["BUY", "SELL"], horizontal=True)
                trade_qty = st.number_input("Quantity", min_value=0.001, value=1.0, step=0.1)
                trade_price = st.number_input("Price", min_value=0.01, value=100.0, step=0.01)
                trade_fees = st.number_input("Fees", min_value=0.0, value=0.0, step=1.0)
                trade_by = st.text_input("Executed By", "Portfolio Manager")
                trade_notes = st.text_input("Notes (optional)", "")
                trade_submit = st.form_submit_button("Execute Trade")

                if trade_submit:
                    try:
                        if trade_action == "BUY":
                            txn = portfolio_mgr.execute_buy(
                                portfolio_id=trade_port_id, asset_id=asset_map[sel_asset],
                                quantity=trade_qty, price=trade_price, fees=trade_fees,
                                executed_by=trade_by, notes=trade_notes or None,
                            )
                        else:
                            txn = portfolio_mgr.execute_sell(
                                portfolio_id=trade_port_id, asset_id=asset_map[sel_asset],
                                quantity=trade_qty, price=trade_price, fees=trade_fees,
                                executed_by=trade_by, notes=trade_notes or None,
                            )
                        st.success(f"✅ {trade_action} executed: {txn['id']}")
                    except ValueError as e:
                        st.error(f"❌ Trade failed: {e}")

            st.subheader("Transaction History")
            txns = storage.get_transactions(trade_port_id)
            if txns:
                t_df = pd.DataFrame(txns)
                display = ["executed_at", "action", "asset_name", "quantity", "price", "total_value", "executed_by"]
                available = [c for c in display if c in t_df.columns]
                st.dataframe(t_df[available], use_container_width=True, hide_index=True)
        else:
            st.info("Create a portfolio first.")


# =============================================================================
# 7. Trade Suggestions & Audit (Phase 3)
# =============================================================================
elif nav == "📋 Trade Suggestions & Audit":
    st.markdown('<div class="main-header">📋 AI Trade Suggestions & Audit Trail</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-generated buy/sell/hold suggestions with human review workflow and full audit trail.</div>', unsafe_allow_html=True)

    portfolios = storage.get_portfolios()
    if not portfolios:
        st.info("Create a portfolio first to generate suggestions.")
    else:
        port_map = {f"{p['name']} ({p['id']})": p["id"] for p in portfolios}
        sel_port = st.selectbox("Select Portfolio", list(port_map.keys()), key="sugg_port")
        port_id = port_map[sel_port]

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🤖 Generate New AI Suggestions", type="primary"):
                with st.spinner("Analyzing markets and generating suggestions..."):
                    suggestions = suggestion_eng.generate_suggestions(port_id)
                    st.success(f"Generated {len(suggestions)} suggestions")
                    st.rerun()

        with c2:
            perf = suggestion_eng.get_suggestion_performance(port_id)
            st.metric("Suggestion Accuracy", f"{perf.get('accuracy_pct', 'N/A')}%",
                      f"{perf.get('executed', 0)} executed")

        st.markdown("---")
        status_filter = st.selectbox("Filter by Status", ["All", "PENDING_REVIEW", "APPROVED", "REJECTED", "EXECUTED"])
        status_val = None if status_filter == "All" else status_filter

        suggestions = storage.get_trade_suggestions(portfolio_id=port_id, status=status_val)
        if suggestions:
            for s in suggestions:
                with st.expander(f"{s['action']} {s.get('asset_name', s['asset_id'])} — {s['status']} (Confidence: {s.get('confidence_score', 0):.0%})"):
                    st.markdown(s.get("reasoning", ""))
                    st.json(json.loads(s["supporting_signals"]) if isinstance(s.get("supporting_signals"), str) else s.get("supporting_signals", {}))

                    if s["status"] == "PENDING_REVIEW":
                        r1, r2, r3 = st.columns(3)
                        reviewer = r1.text_input("Reviewer Name", "PM", key=f"rev_{s['id']}")
                        review_note = r2.text_input("Notes", "", key=f"note_{s['id']}")
                        with r3:
                            if st.button("✅ Approve", key=f"app_{s['id']}"):
                                suggestion_eng.review_suggestion(s["id"], "APPROVED", reviewer, review_note)
                                st.rerun()
                            if st.button("❌ Reject", key=f"rej_{s['id']}"):
                                suggestion_eng.review_suggestion(s["id"], "REJECTED", reviewer, review_note)
                                st.rerun()
        else:
            st.info("No suggestions found. Click 'Generate New AI Suggestions' to create some.")


# =============================================================================
# 8. Risk Management & Stress Testing (Phase 3)
# =============================================================================
elif nav == "🛡️ Risk Management & Stress Testing":
    st.markdown('<div class="main-header">🛡️ Portfolio Risk Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Portfolio-level VaR/CVaR, Monte Carlo simulation, stress testing, and concentration risk.</div>', unsafe_allow_html=True)

    portfolios = storage.get_portfolios()
    if not portfolios:
        st.info("Create a portfolio first.")
    else:
        port_map = {f"{p['name']} ({p['id']})": p["id"] for p in portfolios}
        sel_port = st.selectbox("Select Portfolio", list(port_map.keys()), key="risk_port")
        port_id = port_map[sel_port]

        tab1, tab2, tab3, tab4 = st.tabs(["📊 Risk Profile", "⚡ Stress Test", "🎲 Monte Carlo", "🔍 Compliance"])

        with tab1:
            risk_data = risk_mgr.portfolio_risk_profile(port_id)
            if "error" not in risk_data:
                r1, r2, r3, r4 = st.columns(4)
                var95 = risk_data.get("value_at_risk", {}).get("historical_var_95", 0)
                cvar95 = risk_data.get("conditional_var_expected_shortfall", {}).get("cvar_95", 0)
                sharpe = risk_data.get("risk_adjusted_ratios", {}).get("sharpe_ratio", 0)
                mdd = risk_data.get("max_drawdown", {}).get("max_drawdown_pct", 0)

                r1.metric("Portfolio VaR (95%)", f"-{var95:.2f}%")
                r2.metric("CVaR / Exp. Shortfall", f"-{cvar95:.2f}%")
                r3.metric("Sharpe Ratio", f"{sharpe:.2f}")
                r4.metric("Max Drawdown", f"{mdd:.2f}%")

                # Concentration check
                conc = risk_mgr.check_concentration_risk(port_id)
                if not conc.get("compliant", True):
                    st.warning("⚠️ Concentration Risk Alerts:")
                    for alert in conc.get("alerts", []):
                        st.write(f"- {alert['message']}")

                if conc.get("exposure_breakdown"):
                    eb = conc["exposure_breakdown"]
                    e1, e2 = st.columns(2)
                    with e1:
                        if eb.get("by_category"):
                            cat_df = pd.DataFrame(list(eb["by_category"].items()), columns=["Category", "Weight %"])
                            fig = px.pie(cat_df, values="Weight %", names="Category", title="Allocation by Category")
                            st.plotly_chart(fig, use_container_width=True)
                    with e2:
                        if eb.get("by_country"):
                            cou_df = pd.DataFrame(list(eb["by_country"].items()), columns=["Country", "Weight %"])
                            fig = px.pie(cou_df, values="Weight %", names="Country", title="Allocation by Country")
                            st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(risk_data["error"])

        with tab2:
            st.subheader("Historical Event Stress Test")
            s1, s2 = st.columns(2)
            ev_cat = s1.selectbox("Event Category", ["Financial Crisis", "Geopolitical Crisis", "Pandemic", "Commodity Shock"], key="stress_cat")
            ev_sev = s2.selectbox("Severity", ["Moderate", "Severe", "Catastrophic"], key="stress_sev")

            if st.button("Run Stress Test", type="primary"):
                with st.spinner("Running stress simulation..."):
                    result = risk_mgr.stress_test_portfolio(port_id, ev_cat, ev_sev)
                    if "error" not in result:
                        st.metric("Portfolio Projected Drawdown", f"{result['portfolio_projected_drawdown_pct']:.1f}%")
                        st.metric("Projected Loss", f"₹{result['portfolio_projected_loss']:,.0f}")
                        st.metric("Max Recovery Time", f"{result['estimated_max_recovery_days']} days")

                        if result.get("per_asset_stress"):
                            stress_df = pd.DataFrame(result["per_asset_stress"])
                            fig = px.bar(stress_df, x="asset_name", y="predicted_drawdown_pct",
                                color="predicted_drawdown_pct", color_continuous_scale="RdYlGn",
                                title=f"Per-Asset Stress Test: {ev_cat} ({ev_sev})")
                            st.plotly_chart(fig, use_container_width=True)

                        if not result["survives_stress"]:
                            st.error("🚨 Portfolio does NOT survive this stress scenario (>50% loss)!")
                    else:
                        st.error(result["error"])

        with tab3:
            st.subheader("Monte Carlo Portfolio Simulation")
            mc1, mc2 = st.columns(2)
            n_sims = mc1.slider("Number of Simulations", 100, 5000, 1000, 100)
            horizon = mc2.slider("Forecast Horizon (trading days)", 21, 504, 252, 21)

            if st.button("Run Monte Carlo", type="primary"):
                with st.spinner("Running Monte Carlo simulation..."):
                    mc = risk_mgr.monte_carlo_simulation(port_id, n_sims, horizon)
                    if "error" not in mc:
                        mc1, mc2, mc3 = st.columns(3)
                        mc1.metric("Expected Return", f"{mc['expected_return_pct']:+.2f}%")
                        mc2.metric("Prob. of Loss", f"{mc['probability_of_loss']:.1f}%")
                        mc3.metric("Prob. of 20%+ Loss", f"{mc['probability_of_20pct_loss']:.1f}%")

                        pct_data = mc["terminal_value_percentiles"]
                        pct_df = pd.DataFrame(list(pct_data.items()), columns=["Percentile", "Value (₹)"])
                        fig = px.bar(pct_df, x="Percentile", y="Value (₹)",
                            title=f"Terminal Value Distribution ({n_sims} sims, {horizon}d)")
                        fig.add_hline(y=mc["current_aum"], line=dict(color="red", dash="dash"),
                            annotation_text="Current AUM")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error(mc["error"])

        with tab4:
            st.subheader("Client Risk Compliance Check")
            compliance = risk_mgr.check_client_risk_compliance(port_id)
            if "error" not in compliance:
                if compliance["compliant"]:
                    st.success("✅ Portfolio is compliant with client risk profile.")
                else:
                    st.error("❌ Portfolio has compliance breaches:")
                    for breach in compliance.get("breaches", []):
                        st.write(f"- **{breach['type']}**: {breach['message']}")

                st.write(f"- **Client Risk Profile**: {compliance['client_risk_profile']}")
                st.write(f"- **Max Drawdown Tolerance**: {compliance['max_drawdown_tolerance_pct']}%")
                st.write(f"- **Current Max Drawdown**: {compliance['current_max_drawdown_pct']}%")
                st.write(f"- **Current VaR (95%)**: {compliance['current_var_95']}%")


# =============================================================================
# 9. Alerts & Monitoring (Phase 3)
# =============================================================================
elif nav == "🚨 Alerts & Monitoring":
    st.markdown('<div class="main-header">🚨 Alerts & Real-Time Monitoring</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Market anomalies, regime changes, drawdown alerts, and concentration risk warnings.</div>', unsafe_allow_html=True)

    summary = alert_mon.get_alert_summary()
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Alerts", summary["total"])
    a2.metric("🔴 Critical", summary["critical"])
    a3.metric("🟡 Warnings", summary["warnings"])
    a4.metric("Unacknowledged", summary["unacknowledged"])

    if st.button("🔄 Run Market-Wide Scan", type="primary"):
        with st.spinner("Scanning all assets for anomalies and regime changes..."):
            new_alerts = alert_mon.run_market_scan()
            st.success(f"Scan complete: {len(new_alerts)} new alerts")
            st.rerun()

    st.markdown("---")
    alerts = summary.get("recent_alerts", [])
    if alerts:
        for a in alerts:
            severity = a.get("severity", "INFO")
            icon = "🔴" if severity == "CRITICAL" else ("🟡" if severity == "WARNING" else "🔵")
            ack = "✅" if a.get("is_acknowledged") else ""
            with st.expander(f"{icon} {a.get('title', 'Alert')} {ack}"):
                st.write(a.get("message", ""))
                st.caption(f"Type: {a.get('alert_type')} | Created: {a.get('created_at', 'N/A')}")
                if not a.get("is_acknowledged"):
                    if st.button("Acknowledge", key=f"ack_{a['id']}"):
                        storage.acknowledge_alert(a["id"], "Dashboard User")
                        st.rerun()
    else:
        st.info("No alerts. Run a market scan or portfolio health check to generate alerts.")


# =============================================================================
# 10. AI Copilot (RAG Chat)
# =============================================================================
elif nav == "🤖 AI Copilot (RAG Chat)":
    st.markdown('<div class="main-header">🤖 FinSight Institutional AI Copilot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Internal decision-support agent powered by RAG, ChromaDB vectors, and DuckDB quantitative analytics.</div>', unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Welcome to FinSight AI Copilot. Ask me anything about current market status, historical crash analogues, technical indicators, portfolio risk, or trade suggestions."}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("E.g. What is happening in Nifty today? How does it compare to the COVID-19 crash?")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing multi-source market vectors and quant models..."):
                response = copilot.query(user_query)
                answer = response["answer"]
                sources = response.get("sources_cited", [])

                st.markdown(answer)
                if sources:
                    st.caption("🔍 **Sources Cited**: " + ", ".join(sources))

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"{answer}\n\n*Sources: {', '.join(sources)}*"
                })


# =============================================================================
# 11. Compliance, Audit & Admin (Phase 4)
# =============================================================================
elif nav == "⚖️ Compliance, Audit & Admin":
    st.markdown('<div class="main-header">⚖️ Compliance, Audit Trail & User Admin</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Immutable API & decision audit trail, suggestion-to-trade reconciliation, RBAC user management, and DB backups.</div>', unsafe_allow_html=True)

    if _auth_user.get("role") not in {Role.CIO.value, Role.COMPLIANCE.value}:
        st.warning("🔒 Restricted: Audit logs and Admin controls require CIO or Compliance role.")
    else:
        t1, t2, t3 = st.tabs(["📜 Audit Trail", "👥 Users & RBAC", "💾 Database Backups"])

        with t1:
            st.subheader("Immutable Activity & Compliance Log")
            action_filter = st.text_input("Filter by action (optional, e.g. EXECUTE_TRADE, CUSTOMER_LOGIN)", "")
            logs = auth_svc.get_audit_logs(action=action_filter.strip() or None, limit=200)
            if logs:
                st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
            else:
                st.info("No matching audit entries recorded yet.")

        with t2:
            st.subheader("Users & Role-Based Access Control")
            users = auth_svc.list_users()
            if users:
                st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)

            if _auth_user.get("role") == Role.CIO.value:
                st.markdown("---")
                st.subheader("Provision New User (CIO Only)")
                with st.form("create_user_form"):
                    u_email = st.text_input("Email")
                    u_name = st.text_input("Full Name")
                    u_role = st.selectbox("Role", [r.value for r in Role])
                    u_pw = st.text_input("Initial Password", type="password")
                    clients = storage.get_clients()
                    client_opts = {"None": None}
                    for cl in clients:
                        client_opts[f"{cl['name']} ({cl['id']})"] = cl["id"]
                    u_client = st.selectbox("Link Client Profile (required for Client role)", list(client_opts.keys()))
                    if st.form_submit_button("Create User", type="primary"):
                        try:
                            created = auth_svc.create_user(
                                email=u_email, password=u_pw, name=u_name,
                                role=u_role, client_id=client_opts[u_client]
                            )
                            auth_svc.log_action(_auth_user["sub"], _auth_user["email"], _auth_user["role"], "CREATE_USER", "users", created["id"])
                            st.success(f"✅ User created: {created['email']} ({created['role']})")
                            st.rerun()
                        except ValueError as err:
                            st.error(f"❌ {err}")

        with t3:
            st.subheader("DuckDB Backup & Integrity Verification")
            if st.button("💾 Run Backup Now", type="primary"):
                from scripts.backup_db import create_backup
                manifest = create_backup(
                    db_path=_settings.local_db_path,
                    backup_dir=_settings.backup_dir,
                )
                st.success(f"Backup created & verified: `{manifest['backup_file']}`")
                st.json(manifest)
