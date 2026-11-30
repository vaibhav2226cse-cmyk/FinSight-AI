# FinSight AI — Personal Trading Dashboard

Simplified 2-page trading intelligence application designed for solo traders making decisions directly across Indexes, Commodities, and Crypto before placing orders on any broker/demat platform.

## Contents
- `dashboard.py` — 2-page Streamlit entry point
- `page_market_trends.py` — **Page 1**: Live market trend charts + AI suggestions + Critical Risk Meter (`0%` = Highest Profit Opportunity, `100%` = Highest Loss Risk)
- `page_chatbot.py` — **Page 2**: Specialist Trading, Finance & 30-Year DB Candle Chatbot (powered by DuckDB ~130K candle bars 1990–2026, ChromaDB vectors, ML models, live Critical Risk integration, and Gemini API / Local 30Y Quant fallback)
- `market_data.py` — Parallel live quote + intraday + historical DB candle merger (Yahoo Finance + optional EODHD / CoinGecko real-time feeds)
- `critical_scorer.py` — Multi-model scoring engine combining pre-trained LSTM, GMM Regime Classifier, Isolation Forest Anomaly Detector, and live technical/risk indicators
- `legacy_v4_dashboard.py` — Preserved archive of the earlier 11-module institutional dashboard
- `launch.ps1` — One-command launcher (`http://localhost:8501`)

## Environment Keys (`.env`)
- **`GEMINI_API_KEY`** *(Recommended for Page 2)*: Enables full Gemini conversational AI depth on top of the 30-year DB + RAG pipeline. Without it, Page 2 runs in deterministic Local 30Y Quant Engine mode.
- **`EODHD_API_TOKEN`**, **`COINGECKO_API_KEY`**, **`FRED_API_KEY`** *(Optional)*: Upgrade real-time equity/commodity/crypto and macro feeds beyond the built-in Yahoo Finance live feed.

## Run Standalone
```powershell
.\apps\internal_command_center\launch.ps1
```
To refresh historical bars, retrain AI model weights, and rebuild the 30-year chatbot knowledge index:
```powershell
python scripts/train_models.py --epochs 6
```

## Deploy to Streamlit Community Cloud (Shareable Client Link)
1. Push this repository (including `requirements.txt`, `.streamlit/config.toml`, `data/storage/`, and `services/ml_engine/artifacts/`) to a **private** GitHub repository (keep `.env` excluded via `.gitignore`).
2. In [share.streamlit.io](https://share.streamlit.io), create a new app:
   - **Main file path:** `apps/internal_command_center/dashboard.py`
   - **Python version (Advanced Settings):** `3.12`
   - **Secrets:** Copy any API keys from `.env` (`GEMINI_API_KEY`, `EODHD_API_TOKEN`, `COINGECKO_API_KEY`, `FRED_API_KEY`) as `KEY = "value"`.
3. Every subsequent `git push` automatically updates the live client URL.
