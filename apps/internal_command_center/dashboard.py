"""
FinSight AI — Personal Trading Intelligence Dashboard (2-Page App)
==================================================================
Page 1: Live Market Trends & AI Suggestions (Indexes, Commodities, Crypto)
Page 2: AI Trading, Finance & 30-Year Market History Chatbot
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(Path(PROJECT_ROOT) / ".env", override=False)

import streamlit as st

st.set_page_config(
    page_title="FinSight AI — Trading Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Bridge Streamlit Community Cloud Secrets into os.environ (safe no-op locally without secrets.toml)
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and not os.environ.get(_k):
            os.environ[_k] = _v
except Exception:
    pass

st.markdown("""
<style>
    .stApp {
        background-color: #090D16;
        color: #E2E8F0;
    }
    .top-banner {
        background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 16px 24px;
        margin-bottom: 16px;
    }
    section[data-testid="stSidebar"] {
        background-color: #0D1117;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="top-banner">
    <h1 style="margin:0; font-size:26px; color:#F8FAFC;">📈 FinSight AI — Live Market & Investment Intelligence</h1>
    <p style="margin:4px 0 0 0; font-size:14px; color:#94A3B8;">
        Page 1: Institutional Regime Engine (V4 Primary Default &bull; V3 Risk-Balanced Toggle) &amp; Critical Risk Meter &bull;
        Page 2: 30-Year Candle-Trained AI Trading &amp; Finance Chatbot
    </p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs([
    "📊 Page 1: Live Markets & AI Suggestions",
    "🤖 Page 2: AI Trading & Market Chatbot",
])

with tab1:
    from apps.internal_command_center.page_market_trends import render_market_trends_page
    render_market_trends_page()

with tab2:
    from apps.internal_command_center.page_chatbot import render_chatbot_page
    render_chatbot_page()
