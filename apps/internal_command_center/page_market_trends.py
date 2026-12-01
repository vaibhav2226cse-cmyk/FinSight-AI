"""
Page 1 — Live Market Trends & AI Investment Suggestions.

Displays live market trends across all Stock Indexes, Commodities, and Crypto,
with AI-calculated Critical Percentage (0% = highest profit opportunity,
100% = highest loss risk) and plain-English investment recommendations
right below every chart.
"""

from datetime import datetime
import logging
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from apps.internal_command_center.critical_scorer import score_asset_with_ai
from apps.internal_command_center.market_data import (
    CATEGORY_META,
    IST_TZ,
    fetch_all_live_markets,
)
from services.ml_engine.serving.model_registry import ModelRegistryService

logger = logging.getLogger("finsight.command_center.page_market_trends")


@st.cache_resource
def get_model_registry() -> ModelRegistryService:
    """Load ModelRegistryService (and disk-persisted AI models) once per server process."""
    return ModelRegistryService()


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_market_intelligence() -> Dict[str, Any]:
    """
    Fetch live market data across all tracked dashboard assets and run pre-trained AI scoring.
    Cached 60 seconds so switching filters/chart timeframes/sort orders is instant while staying fresh.
    """
    snapshots = fetch_all_live_markets(max_workers=8)
    registry = get_model_registry()

    scored_items = []
    errors = []
    for snap in snapshots:
        if "error" in snap:
            errors.append(f"{snap.get('asset_id')}: {snap.get('error')}")
            continue
        ai_result = score_asset_with_ai(snap, registry)
        scored_items.append({"snap": snap, "ai": ai_result})

    return {
        "items": scored_items,
        "errors": errors,
        "fetched_at": datetime.now(IST_TZ).strftime("%H:%M IST"),
    }


def _slice_chart_df(snapshot: Dict[str, Any], timeframe: str) -> pd.DataFrame:
    """Slice intraday or daily OHLCV dataframe for the selected timeframe."""
    if timeframe == "Live (5D Intraday)":
        df = snapshot.get("intraday_5d_df", pd.DataFrame())
        if not df.empty:
            return df
    df = snapshot.get("merged_df", pd.DataFrame())
    intraday = snapshot.get("intraday_5d_df", pd.DataFrame())
    if df.empty or (len(df) < 10 and not intraday.empty and len(intraday) > len(df)):
        return intraday

    bars_map = {"1M": 22, "3M": 66, "6M": 130, "1Y": 252}
    n_bars = bars_map.get(timeframe, 66)
    return df.tail(n_bars).copy()


def _build_trend_chart(
    snapshot: Dict[str, Any],
    timeframe: str,
    chart_style: str,
    critical_color: str,
) -> go.Figure:
    """Build an interactive Plotly price trend chart with clear date & price axes."""
    df = _slice_chart_df(snapshot, timeframe)
    fig = go.Figure()

    if df.empty or len(df) < 2:
        live_px = snapshot["current_price"]
        fig.add_annotation(
            text=f"Live Quote: {live_px:,.2f}",
            showarrow=False,
            font=dict(size=15, color="#e2e8f0"),
        )
        fig.update_layout(height=210, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        return fig

    x_vals = pd.to_datetime(df["trade_date"])
    close_s = df["close"]
    is_uptrend = float(close_s.iloc[-1]) >= float(close_s.iloc[0])
    line_col = "#00C853" if is_uptrend else "#FF5252"
    fill_col = "rgba(0, 200, 83, 0.12)" if is_uptrend else "rgba(255, 82, 82, 0.12)"

    has_ohlc = all(c in df.columns for c in ("open", "high", "low", "close")) and df["open"].notna().all()
    if chart_style == "Candlestick" and has_ohlc and len(df) >= 5:
        fig.add_trace(
            go.Candlestick(
                x=x_vals,
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                increasing_line_color="#00C853",
                decreasing_line_color="#FF5252",
                name="Price",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=close_s,
                mode="lines",
                fill="tozeroy",
                line=dict(color=line_col, width=2.2),
                fillcolor=fill_col,
                name="Price",
                hovertemplate="%{x|%b %d %H:%M}<br>Price: <b>%{y:,.2f}</b><extra></extra>",
            )
        )

    # 20-bar moving average overlay for visual trend clarity
    if len(close_s) >= 20:
        ma20 = close_s.rolling(20).mean()
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=ma20,
                mode="lines",
                line=dict(color="#60A5FA", width=1.2, dash="dot"),
                name="20-MA",
                hovertemplate="20-MA: %{y:,.2f}<extra></extra>",
            )
        )

    # Live price dotted horizontal reference
    fig.add_hline(
        y=snapshot["current_price"],
        line_dash="dash",
        line_width=1,
        line_color=critical_color,
        opacity=0.65,
    )

    y_min = float(df["low"].min() if "low" in df.columns else close_s.min())
    y_max = float(df["high"].max() if "high" in df.columns else close_s.max())
    pad = (y_max - y_min) * 0.08 if y_max > y_min else max(1.0, y_max * 0.02)

    fig.update_layout(
        height=230,
        margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=False,
            tickfont=dict(size=10, color="#94A3B8"),
            rangeslider_visible=False,
        ),
        yaxis=dict(
            range=[y_min - pad, y_max + pad],
            gridcolor="rgba(148, 163, 184, 0.12)",
            tickfont=dict(size=10, color="#94A3B8"),
            side="right",
        ),
        showlegend=False,
        hovermode="x unified",
    )
    return fig


def _render_critical_meter_html(critical_pct: float, color: str, short_call: str, badge: str, bg: str) -> str:
    """Render Critical Percentage gauge bar (0% Profit Opportunity -> 100% Loss Risk) + Suggestion box."""
    pct = max(0.0, min(100.0, critical_pct))
    return f"""
    <div style="background:{bg}; border:1px solid {color}; border-radius:10px; padding:12px 14px; margin-top:6px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="font-size:13px; font-weight:700; color:{color}; letter-spacing:0.3px;">
                {short_call}
            </span>
            <span style="font-size:12px; color:#CBD5E1;">
                Critical Risk: <b style="font-size:19px; color:{color};">{pct:.0f}%</b>
            </span>
        </div>
        <div style="background:#1E293B; border-radius:6px; height:10px; overflow:hidden;">
            <div style="width:{pct}%; height:100%; background:linear-gradient(90deg, #00C853 0%, {color} 100%);
                        border-radius:6px;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#94A3B8; margin-top:4px;">
            <span>0% Highest Profit Opportunity</span>
            <span>100% Highest Loss Risk</span>
        </div>
        <div style="font-size:12.5px; color:#E2E8F0; margin-top:7px;">
            {badge}
        </div>
    </div>
    """


def _render_card_action_pills(ai: Dict[str, Any]) -> str:
    """Render concise Invest/Withdraw guidance, key stop-loss levels, and Short signal pills."""
    withdraw_pct = int(ai.get("withdraw_pct", 0))
    withdraw_call = ai.get("withdraw_call", "HOLD CORE (0% Withdraw)")
    tech = ai.get("technical_metrics") or {}
    sup = tech.get("support_20d")
    st_lvl = tech.get("supertrend")

    if withdraw_pct >= 75:
        accent, bg, ico = "#F87171", "rgba(248, 113, 113, 0.12)", "🔴"
    elif withdraw_pct > 0:
        accent, bg, ico = "#FBBF24", "rgba(251, 191, 36, 0.12)", "🟡"
    else:
        accent, bg, ico = "#34D399", "rgba(52, 211, 153, 0.11)", "🟢"

    level_bits = []
    if sup is not None:
        level_bits.append(f"Support {sup:,.2f}")
    if st_lvl is not None:
        level_bits.append(f"Stop (ST) {st_lvl:,.2f}")
    levels_str = " &bull; ".join(level_bits) if level_bits else "Check Breakdown"

    short_alpha = ai.get("short_alpha") or {}
    short_status = short_alpha.get("status", "NO_SHORT")
    short_label = short_alpha.get("label", "NO SHORT SIGNAL")
    short_oos = short_alpha.get("oos_note", "")

    if short_status == "SHORT_ACTIVE":
        s_acc, s_bg, s_ico = "#F43F5E", "rgba(244, 63, 94, 0.14)", "📉"
    elif short_status == "SHORT_WATCH":
        s_acc, s_bg, s_ico = "#FB923C", "rgba(251, 146, 60, 0.12)", "⚠️"
    elif short_status == "AVOID_SHORT_SQUEEZE":
        s_acc, s_bg, s_ico = "#F59E0B", "rgba(245, 158, 11, 0.10)", "🚫"
    else:
        s_acc, s_bg, s_ico = "#94A3B8", "rgba(148, 163, 184, 0.08)", "⚖️"

    oos_suffix = f"<span style='color:#CBD5E1;'>{short_oos}</span>" if short_oos else ""

    return (
        f"<div style='display:flex; justify-content:space-between; align-items:center; "
        f"background:{bg}; border:1px solid {accent}44; border-radius:8px; "
        f"padding:6px 10px; margin-top:7px; font-size:12px;'>"
        f"<span style='color:{accent}; font-weight:700;'>{ico} {withdraw_call}</span>"
        f"<span style='color:#CBD5E1;'>{levels_str}</span>"
        f"</div>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; "
        f"background:{s_bg}; border:1px solid {s_acc}44; border-radius:8px; "
        f"padding:5px 10px; margin-top:5px; font-size:11.5px;'>"
        f"<span style='color:{s_acc}; font-weight:700;'>{s_ico} {short_label}</span>"
        f"{oos_suffix}"
        f"</div>"
    )


def _render_action_radar_panel(all_items: List[Dict[str, Any]]) -> None:
    """Render a clean Buy / Withdraw / Short daily execution summary + quick reference table."""
    invest_list = sorted(
        [x for x in all_items if x["ai"]["critical_pct"] <= 39.0],
        key=lambda x: x["ai"]["critical_pct"],
    )
    high_withdraw = sorted(
        [x for x in all_items if x["ai"]["critical_pct"] > 59.0],
        key=lambda x: x["ai"]["critical_pct"],
        reverse=True,
    )
    partial_trim = sorted(
        [x for x in all_items if 39.0 < x["ai"]["critical_pct"] <= 59.0],
        key=lambda x: x["ai"]["critical_pct"],
        reverse=True,
    )
    active_shorts = [
        x for x in all_items if (x["ai"].get("short_alpha") or {}).get("status") == "SHORT_ACTIVE"
    ]
    watch_shorts = [
        x for x in all_items if (x["ai"].get("short_alpha") or {}).get("status") == "SHORT_WATCH"
    ]
    squeeze_cnt = sum(
        1 for x in all_items if (x["ai"].get("short_alpha") or {}).get("status") == "AVOID_SHORT_SQUEEZE"
    )

    with st.container(border=True):
        st.markdown(
            "**🎯 Today's Action Radar (Buy • Withdraw • Short)**  \n"
            "<span style='font-size:12.5px; color:#94A3B8;'>"
            "Quick summary of which markets to buy, trim/withdraw, or short right now — verify Entry, Support &amp; Stop-Loss on each card before ordering in Zerodha, Angel One, or any broker."
            "</span>",
            unsafe_allow_html=True,
        )

        col_buy, col_exit, col_short = st.columns(3, gap="medium")
        with col_buy:
            if invest_list:
                tags = " • ".join(
                    f"**{x['snap']['name']}** (`{x['ai']['critical_pct']:.0f}% Risk`)"
                    for x in invest_list[:5]
                )
                extra = f" *(+{len(invest_list) - 5} more)*" if len(invest_list) > 5 else ""
                st.success(f"🟢 **Invest / Buy ({len(invest_list)} Markets):** {tags}{extra}")
            else:
                lowest = sorted(all_items, key=lambda x: x["ai"]["critical_pct"])[:3]
                watch_tags = " • ".join(
                    f"**{x['snap']['name']}** (`{x['ai']['critical_pct']:.0f}%`)"
                    for x in lowest
                )
                st.info(
                    f"🟡 **Invest / Buy (`0` Green `0–39%` Today):** Hold cash or wait for dips — "
                    f"closest setups: {watch_tags}"
                )

        with col_exit:
            if high_withdraw:
                tags = " • ".join(
                    f"**{x['snap']['name']}** (`{x['ai']['critical_pct']:.0f}%` • Exit {x['ai']['withdraw_pct']}%)"
                    for x in high_withdraw[:4]
                )
                extra = f" *(+{len(high_withdraw) - 4} more)*" if len(high_withdraw) > 4 else ""
                st.warning(f"🚨 **Withdraw Funds ({len(high_withdraw)} High-Risk):** {tags}{extra}")
            elif partial_trim:
                tags = " • ".join(
                    f"**{x['snap']['name']}** (`{x['ai']['critical_pct']:.0f}%` • Trim {x['ai']['withdraw_pct']}%)"
                    for x in partial_trim[:4]
                )
                st.warning(f"⚠️ **Partial Trim Only ({len(partial_trim)} Mixed):** {tags}")
            else:
                st.success("✅ **Withdraw / Exit (`0` Alerts):** No markets flashing exit warning today.")

        with col_short:
            if active_shorts:
                tags = " • ".join(
                    f"**{x['snap']['name']}** (`{(x['ai'].get('short_alpha') or {}).get('label', 'SHORT')}`)"
                    for x in active_shorts[:4]
                )
                st.error(f"📉 **Active Short Setups ({len(active_shorts)}):** {tags}")
            elif watch_shorts:
                tags = " • ".join(
                    f"**{x['snap']['name']}** (Bear Watch — withdraw preferred)"
                    for x in watch_shorts[:3]
                )
                st.warning(f"⚠️ **Short Scanner:** `0` confirmed shorts • Watch: {tags}")
            else:
                sq_note = f" ({squeeze_cnt} markets blocked by Squeeze Guard)" if squeeze_cnt else ""
                st.info(f"🛡️ **Short Scanner (`0` Active):** No clean non-oversold short setups today{sq_note}.")

        with st.expander(
            f"📋 View All {len(all_items)} Markets Summary Table (Buy / Withdraw / Short & Stop-Loss Levels)",
            expanded=False,
        ):
            ordered = sorted(all_items, key=lambda x: x["ai"]["critical_pct"])
            table_rows = []
            for x in ordered:
                snap = x["snap"]
                ai = x["ai"]
                tech = ai.get("technical_metrics") or {}
                sa = ai.get("short_alpha") or {}
                sup = tech.get("support_20d")
                res = tech.get("resistance_20d")
                st_lvl = tech.get("supertrend")
                table_rows.append(
                    {
                        "Market": snap["name"],
                        "Cat": snap["category"],
                        "Live Price": f"{snap['current_price']:,.2f} {snap['currency']}",
                        "Today": f"{snap['change_pct']:+.2f}%",
                        "Crit %": f"{ai['critical_pct']:.0f}%",
                        "Buy / Withdraw Action": ai.get("withdraw_call", ai["action"]),
                        "Short Signal": sa.get("label", "NO SHORT SIGNAL"),
                        "20D Support (Stop)": f"{sup:,.2f}" if sup is not None else "N/A",
                        "Supertrend": f"{st_lvl:,.2f}" if st_lvl is not None else "N/A",
                        "20D Resistance": f"{res:,.2f}" if res is not None else "N/A",
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")


def render_market_trends_page():
    """Render Page 1: Live Market Trends & AI Investment Suggestions."""
    st.markdown("""
    <style>
        .market-card-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 4px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Top Control Bar
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([2.1, 1.5, 1.4, 1.2, 1.0])

    with ctrl1:
        cat_choice = st.selectbox(
            "Market Category",
            ["ALL", "INDEX", "COMMODITY", "CRYPTO"],
            format_func=lambda k: {
                "ALL": "🌐 All Markets (Indexes, Commodities, Crypto)",
                "INDEX": "📊 Stock Indexes Only",
                "COMMODITY": "🥇 Commodities Only",
                "CRYPTO": "₿ Crypto Only",
            }[k],
        )
    with ctrl2:
        sort_choice = st.selectbox(
            "Sort Order",
            [
                "Best Opportunity (0% → 100%)",
                "Withdraw Alerts First (Highest Risk)",
                "Active Short Signals First",
                "Biggest Daily Movers",
                "Asset Category",
            ],
        )
    with ctrl3:
        timeframe = st.selectbox(
            "Chart Timeframe",
            ["3M", "Live (5D Intraday)", "1M", "6M", "1Y"],
            index=0,
        )
    with ctrl4:
        chart_style = st.selectbox("Chart Style", ["Area Trend", "Candlestick"], index=0)
    with ctrl5:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Live", width="stretch", type="primary"):
            get_cached_market_intelligence.clear()
            st.rerun()

    # Fetch live data + run fast pre-trained AI scoring (cached for instant filter switching)
    with st.spinner("Fetching live market feeds & running AI analysis across all markets..."):
        payload = get_cached_market_intelligence()
        all_items = payload["items"]
        errors = payload["errors"]

        scored_items = [
            item for item in all_items
            if cat_choice == "ALL" or item["snap"]["category"] == cat_choice
        ]

    if not scored_items:
        st.error("Unable to fetch live market data. Check internet connection or API configuration in `.env`.")
        if errors:
            st.caption("Errors: " + "; ".join(errors))
        return

    # Sort items
    if sort_choice == "Best Opportunity (0% → 100%)":
        scored_items.sort(key=lambda x: x["ai"]["critical_pct"])
    elif sort_choice == "Withdraw Alerts First (Highest Risk)":
        scored_items.sort(
            key=lambda x: (
                x["ai"].get("withdraw_pct", 0),
                x["ai"]["critical_pct"],
            ),
            reverse=True,
        )
    elif sort_choice == "Active Short Signals First":
        short_rank = {"SHORT_ACTIVE": 3, "SHORT_WATCH": 2, "AVOID_SHORT_SQUEEZE": 1, "NO_SHORT": 0, "NOT_SHORTABLE": -1}
        scored_items.sort(
            key=lambda x: (
                short_rank.get((x["ai"].get("short_alpha") or {}).get("status", "NO_SHORT"), 0),
                x["ai"]["critical_pct"],
            ),
            reverse=True,
        )
    elif sort_choice == "Biggest Daily Movers":
        scored_items.sort(key=lambda x: abs(x["snap"]["change_pct"]), reverse=True)
    else:
        scored_items.sort(key=lambda x: (x["snap"]["category"], x["ai"]["critical_pct"]))

    # Summary KPI Strip
    invest_count = sum(1 for x in scored_items if x["ai"]["critical_pct"] <= 39.0)
    hold_count = sum(1 for x in scored_items if 39.0 < x["ai"]["critical_pct"] <= 59.0)
    withdraw_count = sum(1 for x in scored_items if x["ai"]["critical_pct"] > 59.0)
    short_active_cnt = sum(1 for x in scored_items if (x["ai"].get("short_alpha") or {}).get("status") == "SHORT_ACTIVE")

    by_lowest = sorted(scored_items, key=lambda x: x["ai"]["critical_pct"])
    best = by_lowest[0]
    worst = by_lowest[-1]
    latest_time = max(x["snap"]["last_bar_time"] for x in scored_items)
    fetched_at = payload.get("fetched_at") or f"{latest_time[11:]} IST"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Opportunity (Invest)", best["snap"]["name"], f"{best['ai']['critical_pct']:.0f}% Risk ({best['ai']['short_call']})")
    k2.metric("Highest Withdraw Risk", worst["snap"]["name"], f"{worst['ai']['critical_pct']:.0f}% Risk ({worst['ai'].get('withdraw_call', worst['ai']['action'])})")
    k3.metric("Buy / Withdraw / Short", f"{invest_count} Invest • {withdraw_count} Exit", f"{hold_count} Trim/Hold • {short_active_cnt} Active Short")
    k4.metric("Live Feed Status", f"{scored_items[0]['snap']['feed_source']}", f"Synced {fetched_at} • Tick {latest_time[11:]} IST")

    _render_action_radar_panel(all_items)
    st.markdown("---")

    # 2-Column Market Cards Grid
    for row_start in range(0, len(scored_items), 2):
        cols = st.columns(2, gap="medium")
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx >= len(scored_items):
                break

            item = scored_items[idx]
            snap = item["snap"]
            ai = item["ai"]
            cat_emoji = CATEGORY_META.get(snap["category"], {}).get("emoji", "📊")

            price = snap["current_price"]
            chg_pct = snap["change_pct"]
            chg_abs = snap["change_abs"]
            chg_color = "#00C853" if chg_pct >= 0 else "#FF5252"
            arrow = "▲" if chg_pct >= 0 else "▼"

            with col:
                with st.container(border=True):
                    # Card Header: Name + Exchange/Currency + Live Price
                    h_left, h_right = st.columns([1.4, 1.0])
                    with h_left:
                        bar_ts = snap.get("last_bar_time", "")
                        bar_label = f" • {bar_ts[5:]} IST" if len(bar_ts) >= 16 else ""
                        st.markdown(
                            f"**{cat_emoji} {snap['name']}**  \n"
                            f"<span style='font-size:12px; color:#94A3B8;'>"
                            f"{snap['category']} • {snap['exchange']} • {snap['currency']}{bar_label}</span>",
                            unsafe_allow_html=True,
                        )
                    with h_right:
                        st.markdown(
                            f"<div style='text-align:right;'>"
                            f"<span style='font-size:20px; font-weight:700; color:#F8FAFC;'>{price:,.2f}</span> "
                            f"<span style='font-size:11px; color:#94A3B8;'>{snap['currency']}</span><br>"
                            f"<span style='font-size:13px; font-weight:600; color:{chg_color};'>"
                            f"{arrow} {chg_abs:+,.2f} ({chg_pct:+.2f}%)</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    # Live Market Trend Chart
                    fig = _build_trend_chart(snap, timeframe=timeframe, chart_style=chart_style, critical_color=ai["color"])
                    st.plotly_chart(fig, width="stretch", key=f"chart_{snap['asset_id']}_{timeframe}_{chart_style}")

                    # Directly Below Chart: Suggestion + Critical Percentage Meter + Buy/Withdraw/Short Pills
                    st.markdown(
                        _render_critical_meter_html(
                            critical_pct=ai["critical_pct"],
                            color=ai["color"],
                            short_call=ai["short_call"],
                            badge=ai["badge"],
                            bg=ai["bg_color"],
                        ),
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        _render_card_action_pills(ai),
                        unsafe_allow_html=True,
                    )

                    # Concise 1-2 line explanation
                    st.markdown(
                        f"<p style='font-size:12.5px; color:#CBD5E1; margin:8px 0 4px 0;'>"
                        f"🤖 {ai['summary_line']}</p>",
                        unsafe_allow_html=True,
                    )

                    # Expandable Full AI & Live Indicator Breakdown
                    with st.expander("🔍 AI Signal & Key Levels Breakdown", expanded=False):
                        tech = ai["technical_metrics"]
                        vol = ai["volatility_metrics"]
                        meta = ai["model_metadata"]

                        c_a, c_b, c_c = st.columns(3)
                        st_lvl = tech.get("supertrend")
                        c_a.metric("Supertrend Level", f"{st_lvl:,.2f}" if st_lvl else "N/A")
                        c_b.metric("20D Support", f"{tech['support_20d']:,.2f}" if "support_20d" in tech else "N/A")
                        c_c.metric("20D Resistance", f"{tech['resistance_20d']:,.2f}" if "resistance_20d" in tech else "N/A")

                        # Sub-scores table
                        labels = {
                            "technical": ("Live Technical & Entry Timing", "30%"),
                            "ai_trend": ("Historical AI Model (LSTM)", "22%"),
                            "macro": ("Macro Regime (VIX, 10Y, DXY, Copper)", "20%"),
                            "regime": ("Market Regime (GMM)", "18%"),
                            "anomaly": ("Live Anomaly Risk", "6%"),
                            "volatility": ("60D Volatility & Drawdown", "4%"),
                        }
                        rows = []
                        wt_map = ai.get("weights", {})
                        for k, score_val in ai["sub_scores"].items():
                            lbl, default_wt = labels.get(k, (k, "-"))
                            wt_pct = f"{wt_map[k]*100:.0f}%" if k in wt_map else default_wt
                            rows.append({"AI Factor": lbl, "Risk Score (0=Safe, 100=Risk)": f"{score_val:.1f}%", "Weight": wt_pct})
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

                        if ai.get("withdraw_call"):
                            st.markdown(f"- **Capital Exit / Withdraw:** {ai['withdraw_call']}")
                        sa = ai.get("short_alpha") or {}
                        if sa.get("reason"):
                            st.markdown(f"- **Short Posture ({sa.get('label', 'N/A')}):** {sa['reason']}")

                        if ai["reasons"]:
                            for r in ai["reasons"]:
                                st.markdown(f"- {r}")

                        if meta.get("oos_accuracy_1d") is not None:
                            st.caption(
                                f"Trained on {meta.get('trained_rows', 0):,} historical bars "
                                f"(until {meta.get('trained_until', 'N/A')}) • Backtest Accuracy: "
                                f"1D `{meta['oos_accuracy_1d']}%`, 5D `{meta.get('oos_accuracy_5d', 'N/A')}%` • "
                                f"60D VaR(95%): `{vol.get('var_95_pct', 0):.2f}%` • RSI(14): `{tech.get('rsi_14', 'N/A')}`"
                            )

    st.markdown("---")
    st.caption(
        "⚠️ **Decision Support Notice:** Critical Percentage combines pre-trained historical AI pattern models "
        "(LSTM, Market Regime GMM, Isolation Forest) with live market prices & technical indicators. "
        "0% indicates strongest modeled profit setup; 100% indicates highest modeled loss risk. Always manage position sizing carefully."
    )
