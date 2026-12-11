"""
Page 2 — AI Trading, Finance & 30-Year Market History Chatbot.

Provides a specialist conversational assistant trained on:
  - 164,000+ daily OHLCV candle bars (1950–2026) stored in DuckDB across 21 markets
  - 27 cataloged global market crashes & event impact metrics
  - Pre-trained LSTM Trend, GMM Regime, and Isolation Forest Anomaly models
  - Live Page 1 Critical Percentage scores (0% Opportunity -> 100% Loss Risk)
  - Practical trading, risk management, technical analysis, and finance knowledge
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from apps.internal_command_center.page_market_trends import (
    get_cached_market_intelligence,
    get_model_registry,
)
from services.copilot_service.copilot_engine import FinSightCopilot

logger = logging.getLogger("finsight.command_center.page_chatbot")

STARTER_PROMPTS = [
    ("🎯 Best Opportunities Now", "Which markets have the best AI profit opportunity (lowest Critical %) right now?"),
    ("📈 30Y Index Comparison", "Compare Nifty 50 vs S&P 500 over their multi-decade history and during 2008 & 2020 crashes"),
    ("🔁 30Y RSI Bounce Backtest", "When RSI drops below 30 in Bitcoin or Gold, what is the historical 21-day bounce win rate?"),
    ("🛡️ Stop-Loss & Demat Plan", "Explain how to use Critical %, Supertrend, and Stop-Loss sizing before buying in my demat account"),
]


@st.cache_resource
def get_chatbot_copilot() -> FinSightCopilot:
    """
    Initialize FinSightCopilot once per Streamlit server using short-lived read-only
    DuckDB access (storage=None) so Windows never hits database file lock conflicts.
    """
    return FinSightCopilot(
        storage=None,
        model_registry=get_model_registry(),
    )


def _format_assistant_meta(res: Dict[str, Any]) -> str:
    """Build compact caption summarizing data/model sources used for the reply."""
    mode = res.get("execution_mode", "LOCAL_SYNTHESIS")
    model = res.get("model_used", "Quant")
    intent = res.get("intent", "MARKET_STATUS")
    sources = res.get("sources_cited", [])
    src_str = " | ".join(sources[:5]) if sources else "30Y Candle DB + Trading KB"
    fb = res.get("fallback_reason")
    fb_tag = " • Fallback: Gemini API unavailable" if fb and mode == "LOCAL_SYNTHESIS" else ""
    return f"Intent: `{intent}` • Engine: `{model}` ({mode}{fb_tag}) • Sources: {src_str}"


def _process_user_prompt(
    copilot: FinSightCopilot,
    display_prompt: str,
    focus_asset_name: Optional[str],
    live_items: List[Dict[str, Any]],
) -> None:
    """Append user turn, query 30Y RAG copilot, and append assistant response."""
    history_for_llm = list(st.session_state.trading_chat_history) if st.session_state.trading_chat_history else []
    query_for_engine = display_prompt
    if focus_asset_name and focus_asset_name != "Auto-Detect from Question":
        # Append focus market hint if user did not explicitly mention it
        if focus_asset_name.lower().split("(")[0].strip() not in display_prompt.lower():
            query_for_engine = f"{display_prompt} (Focus asset: {focus_asset_name})"

    st.session_state.trading_chat_history.append({"role": "user", "content": display_prompt})

    with st.spinner("Analyzing 30 years of DB candles, live Critical Risk & ML signals..."):
        res = copilot.query(
            question=query_for_engine,
            chat_history=history_for_llm,
            live_items=live_items,
        )

    st.session_state.trading_chat_history.append({
        "role": "assistant",
        "content": res["answer"],
        "meta": _format_assistant_meta(res),
        "chart_bytes": res.get("chart_bytes"),
        "chart_title": res.get("chart_title"),
        "chart_filename": res.get("chart_filename"),
    })


def _render_assistant_message(msg: Dict[str, Any], key_prefix: str) -> None:
    """Render an assistant chat message cleanly with optional PNG chart image & download."""
    st.markdown(msg["content"])
    chart_bytes = msg.get("chart_bytes")
    if chart_bytes:
        st.image(chart_bytes, caption=msg.get("chart_title"), width="stretch")
        st.download_button(
            "⬇️ Download Chart Image (PNG)",
            data=chart_bytes,
            file_name=msg.get("chart_filename") or "finsight_chart.png",
            mime="image/png",
            key=f"dl_chart_{key_prefix}",
        )
    if msg.get("meta"):
        st.caption(msg["meta"])


def render_chatbot_page(live_items: Optional[List[Dict[str, Any]]] = None) -> None:
    """Render Page 2: AI Trading, Finance & 30-Year Market History Chatbot."""
    copilot = get_chatbot_copilot()

    if live_items is None:
        try:
            live_items = get_cached_market_intelligence().get("items", [])
        except Exception as exc:
            logger.warning(f"Page 2 live market cache unavailable, falling back to DuckDB only: {exc}")
            live_items = []

    knowledge = copilot.candle_knowledge.get_knowledge()
    summary = knowledge.get("summary", {})
    assets_kb = knowledge.get("assets", {})
    visible_assets = {aid: ap for aid, ap in assets_kb.items() if aid != "asset_csi300"}
    total_bars = summary.get("total_candle_bars", 0)
    min_d = summary.get("min_date", "1990-01-02")
    max_d = summary.get("max_date", "Present")
    assets_cnt = sum(1 for ap in visible_assets.values() if ap.get("bars", 0) > 0) or summary.get("assets_with_history", 0)
    total_tracked = len(visible_assets) or summary.get("total_assets", 20)
    crises_cnt = summary.get("total_crises", 13)

    # Top AI & Training Coverage Metrics
    m1, m2, m3, m4 = st.columns(4)
    if copilot.llm_client.is_gemini_online and not copilot.llm_client.last_error:
        m1.metric("AI Chatbot Engine", "Gemini Online", copilot.llm_client.model_name)
    elif copilot.llm_client.is_gemini_online:
        m1.metric("AI Chatbot Engine", "Quant Fallback", "Gemini API temporarily unavailable")
    else:
        m1.metric("AI Chatbot Engine", "Local 30Y Quant", "Add GEMINI_API_KEY in .env")
    m2.metric("Candle Training Data", f"{total_bars:,} Bars", f"{min_d} → {max_d}")
    m3.metric("Markets Indexed", f"{assets_cnt} / {total_tracked}", "Indexes • Commodities • Crypto")
    m4.metric("Crisis & ML Training", f"{crises_cnt} Crises", "20 LSTM/GMM/IsoForest Bundles")

    if not copilot.llm_client.is_gemini_online:
        st.caption(
            f"🟡 **Local 30Y Quant Engine Active:** Answers are synthesized deterministically from your {total_bars:,} DB candle bars, "
            "intraday sessions, ML predictions, and live Page 1 Critical % scores. "
            "Paste `GEMINI_API_KEY` into `.env` (or Streamlit Secrets) and restart to unlock full conversational Gemini AI, Web Search, and AI image generation."
        )

    # Control Row + Focus Asset Selector
    asset_names = ["Auto-Detect from Question"] + sorted(
        [ap["name"] for ap in visible_assets.values() if ap.get("name")]
    )

    c1, c2, c3 = st.columns([2.2, 1.0, 1.0])
    with c1:
        focus_asset = st.selectbox(
            "Target Market Context (Optional)",
            asset_names,
            index=0,
            key="chatbot_focus_asset",
            help="Leave on Auto-Detect or pin a specific market for all follow-up questions.",
        )
    with c2:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Rebuild 30Y Index", width="stretch"):
            with st.spinner("Re-indexing 30 years of DuckDB candle bars & vectors..."):
                copilot.rebuild_knowledge_index()
            st.toast("30-year DB candle knowledge index rebuilt.", icon="✅")
            st.rerun()
    with c3:
        st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.pop("trading_chat_history", None)
            st.session_state.pop("pending_chat_prompt", None)
            st.rerun()

    # Expandable Proof Table of 30-Year DB Candle Training
    with st.expander("🗄️ Inspect 30-Year Candle Training Summary (All Tracked Markets)", expanded=False):
        excluded_cols = {"Coverage", "Candle Bars", "Max Drawdown %", "ATH"}
        rows = [
            {k: v for k, v in r.items() if k not in excluded_cols}
            for r in copilot.candle_knowledge.get_summary_table_rows()
            if r.get("Asset") != "CSI 300"
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("No historical candle bars found in DuckDB yet.")

    # Initialize session chat state
    if "trading_chat_history" not in st.session_state:
        st.session_state.trading_chat_history = [
            {
                "role": "assistant",
                "content": (
                    f"Welcome! I am **FinSight AI Trading & Market Assistant**, trained on **{total_bars:,} daily candle bars "
                    f"({min_d} to {max_d})** across **{assets_cnt} global markets** (Stock Indexes, Commodities, Crypto), "
                    f"**{crises_cnt} historical market crashes**, live Critical Risk scores, and trading/risk strategy principles.\n\n"
                    f"Ask me anything in plain language — **Today vs Yesterday intraday comparisons**, **custom charts & AI visuals**, "
                    f"**which markets look best to buy/avoid right now**, **30-year historical returns & drawdowns**, **live news & macro drivers**, or **trading concepts**."
                ),
            }
        ]

    # Trigger any queued starter button question before rendering chat history
    pending = st.session_state.pop("pending_chat_prompt", None)
    if pending:
        _process_user_prompt(copilot, pending, focus_asset, live_items)

    # Quick Starter Questions (compact buttons)
    st.markdown("**Quick Questions:**")
    qcols = st.columns(4)
    for idx, (label, full_q) in enumerate(STARTER_PROMPTS):
        with qcols[idx]:
            if st.button(label, key=f"starter_btn_{idx}", width="stretch"):
                st.session_state["pending_chat_prompt"] = full_q
                st.rerun()

    st.markdown("---")

    # Render Chat Thread
    for idx, msg in enumerate(st.session_state.trading_chat_history):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant_message(msg, key_prefix=f"hist_{idx}")
            else:
                st.markdown(msg["content"])

    # Live Chat Input Box
    user_input = st.chat_input(
        "Ask for charts ('compare Sensex & Nifty chart'), live opportunities, 30Y history, crashes, or RSI...",
        key="page2_trading_chat_input",
    )
    if user_input and user_input.strip():
        clean_q = user_input.strip()
        with st.chat_message("user"):
            st.markdown(clean_q)

        _process_user_prompt(copilot, clean_q, focus_asset, live_items)
        last_reply = st.session_state.trading_chat_history[-1]
        with st.chat_message("assistant"):
            _render_assistant_message(
                last_reply,
                key_prefix=f"live_{len(st.session_state.trading_chat_history)}",
            )
