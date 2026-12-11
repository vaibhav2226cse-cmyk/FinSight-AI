"""
Tests for Page 2: AI Trading, Finance & 30-Year Market History Chatbot.
"""

import os
import py_compile
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.copilot_service.copilot_engine import FinSightCopilot
from services.copilot_service.rag.candle_knowledge import CandleKnowledgeEngine
from services.copilot_service.rag.router import QueryRouter
from services.copilot_service.rag.vector_store import FinancialVectorStore
from services.data_ingestion.storage.db import StorageEngine


class TestTradingPage2Chatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine("D:/Freelance/data/storage/finsight.duckdb")
        cls.vector_store = FinancialVectorStore()
        cls.candle_knowledge = CandleKnowledgeEngine(storage=cls.storage)
        cls.copilot = FinSightCopilot(
            storage=cls.storage,
            vector_store=cls.vector_store,
            candle_knowledge=cls.candle_knowledge,
        )

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()

    def test_01_page2_and_copilot_files_compile(self):
        files = [
            "apps/internal_command_center/dashboard.py",
            "apps/internal_command_center/page_chatbot.py",
            "services/copilot_service/copilot_engine.py",
            "services/copilot_service/llm/gemini_client.py",
            "services/copilot_service/rag/candle_knowledge.py",
            "services/copilot_service/rag/chart_generator.py",
            "services/copilot_service/rag/context_builder.py",
            "services/copilot_service/rag/finance_kb.py",
            "services/copilot_service/rag/router.py",
            "services/copilot_service/rag/vector_store.py",
            "scripts/train_models.py",
        ]
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        for rel in files:
            py_compile.compile(os.path.join(root, rel), doraise=True)

    def test_02_candle_knowledge_engine_covers_30_years_and_all_markets(self):
        knowledge = self.candle_knowledge.get_knowledge()
        summary = knowledge["summary"]
        self.assertGreaterEqual(summary["assets_with_history"], 18)
        self.assertGreater(summary["total_candle_bars"], 150000)
        self.assertLessEqual(summary["min_date"], "1950-01-05")
        self.assertGreaterEqual(summary["total_crises"], 25)

        sp500 = knowledge["assets"]["asset_sp500"]
        self.assertGreater(sp500["bars"], 19000)
        self.assertIn("1987", sp500["annual_returns"])
        self.assertIn("2008", sp500["annual_returns"])
        self.assertIn("2020", sp500["annual_returns"])
        self.assertIn("Jan", sp500["monthly_seasonality"])
        self.assertIsNotNone(sp500["signal_backtest"].get("rsi_oversold_lt30"))
        self.assertIsNotNone(sp500["signal_backtest"].get("golden_cross_sma50_gt_sma200"))

        nifty = knowledge["assets"]["asset_nifty50"]
        self.assertIn("2008", nifty["annual_returns"])
        self.assertIn("cagr_pct", nifty)

        # Custom DuckDB date range query check
        covid_slice = self.candle_knowledge.query_period_candles(
            "asset_nifty50", "2020-02-01", "2020-04-30"
        )
        self.assertIsNotNone(covid_slice)
        self.assertLess(covid_slice["return_pct"], 0)

    def test_03_router_handles_years_expanded_assets_education_and_guardrail(self):
        r_inv = QueryRouter.route_query("Which market has the best opportunity to invest right now?")
        self.assertEqual(r_inv["intent"], "INVESTMENT_DECISION")
        self.assertTrue(r_inv["asks_all_markets"])

        r_hist = QueryRouter.route_query("How did Gold and Nifty perform in 2008 and 2020?")
        self.assertIn("asset_gold", r_hist["detected_assets"])
        self.assertIn("asset_nifty50", r_hist["detected_assets"])
        self.assertEqual(r_hist["extracted_years"], [2008, 2020])

        r_asia = QueryRouter.route_query("What is the trend in KOSPI, Shanghai, and CSI 300?")
        self.assertEqual(
            set(r_asia["detected_assets"]),
            {"asset_kospi", "asset_shanghai", "asset_csi300"},
        )

        r_brent = QueryRouter.route_query("Should I invest in Crude Oil (Brent) right now?")
        self.assertEqual(r_brent["detected_assets"], ["asset_crude_brent"])
        r_crude_cmp = QueryRouter.route_query("Compare Brent and WTI crude oil performance")
        self.assertEqual(set(r_crude_cmp["detected_assets"]), {"asset_crude_brent", "asset_crude_wti"})
        r_ivix = QueryRouter.route_query("What is India VIX doing compared to Nifty 50?")
        self.assertEqual(set(r_ivix["detected_assets"]), {"asset_indiavix", "asset_nifty50"})

        r_edu = QueryRouter.route_query("Explain what is RSI and how to set stop loss")
        self.assertEqual(r_edu["intent"], "TRADING_EDUCATION")

        r_off = QueryRouter.route_query("Give me a pasta recipe for dinner")
        self.assertEqual(r_off["intent"], "OFF_TOPIC")

        r_crises = QueryRouter.route_query("Compare 1987 Black Monday and 2013 Taper Tantrum on S&P 500 and Gold")
        self.assertIn("event_1987_black_monday", r_crises["matched_events"])
        self.assertIn("event_2013_taper_tantrum", r_crises["matched_events"])
        self.assertIn(1987, r_crises["extracted_years"])

    def test_04_vector_store_seeded_with_candles_and_trading_kb(self):
        self.assertGreaterEqual(self.vector_store.candles_coll.count(), 25)
        self.assertGreaterEqual(self.vector_store.finance_kb_coll.count(), 10)
        hits = self.vector_store.search_candle_knowledge("Nifty 50 drawdown and RSI bounce", top_k=2)
        self.assertGreater(len(hits), 0)
        kb_hits = self.vector_store.search_finance_kb("stop loss position sizing", top_k=2)
        self.assertGreater(len(kb_hits), 0)

    def test_05_copilot_queries_30y_candles_decisions_education_and_guardrail(self):
        # 1. Historical multi-decade + RSI backtest query
        res_hist = self.copilot.query(
            "How did Nifty 50 perform in 2008 and 2020, and what happens historically when RSI drops below 30?"
        )
        self.assertIn("2008", res_hist["answer"])
        self.assertIn("2020", res_hist["answer"])
        self.assertIn("RSI", res_hist["answer"])

        # 2. Live Page 1 Critical % decision query
        mock_live_items = [
            {
                "snap": {
                    "asset_id": "asset_gold",
                    "name": "Gold (XAU/USD)",
                    "category": "COMMODITY",
                    "currency": "USD",
                    "current_price": 2650.0,
                    "change_pct": 0.85,
                    "feed_source": "MockLive",
                    "merged_df": self.storage.get_prices("asset_gold").tail(300),
                },
                "ai": {
                    "critical_pct": 22.0,
                    "action": "STRONG INVEST",
                    "summary_line": "Strong uptrend with bullish Supertrend and calm regime.",
                    "reasons": ["Supertrend bullish", "GMM regime in BULL_TREND"],
                },
            },
            {
                "snap": {
                    "asset_id": "asset_btc",
                    "name": "Bitcoin (BTC)",
                    "category": "CRYPTO",
                    "currency": "USD",
                    "current_price": 91000.0,
                    "change_pct": -3.1,
                    "feed_source": "MockLive",
                    "merged_df": self.storage.get_prices("asset_btc").tail(300),
                },
                "ai": {
                    "critical_pct": 72.0,
                    "action": "DO NOT INVEST",
                    "summary_line": "Elevated volatility and weakening momentum.",
                    "reasons": ["Bearish momentum divergence"],
                },
            },
        ]
        res_dec = self.copilot.query(
            "Which market has the best AI profit opportunity right now?",
            live_items=mock_live_items,
        )
        self.assertIn("Gold", res_dec["answer"])
        self.assertIn("22%", res_dec["answer"])

        # 3. Trading education query
        res_edu = self.copilot.query("Explain stop loss and position sizing before buying in my demat account")
        self.assertIn("Position Size", res_edu["answer"])

        # 4. Off-topic guardrail query
        res_off = self.copilot.query("Tell me a joke about cooking pizza")
        self.assertEqual(res_off["execution_mode"], "DOMAIN_GUARDRAIL")
        self.assertIn("trading", res_off["answer"].lower())

    def test_06_streamlit_page2_renders_cleanly(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(
                "from apps.internal_command_center.page_chatbot import render_chatbot_page\n"
                "render_chatbot_page(live_items=[])\n"
            )
            tmp_script = tf.name

        try:
            at = AppTest.from_file(tmp_script, default_timeout=30)
            at.run()
            self.assertEqual(len(at.exception), 0, f"Streamlit exceptions: {at.exception}")
            self.assertGreaterEqual(len(at.metric), 4)
            self.assertGreaterEqual(len(at.dataframe), 1)
            cols = list(at.dataframe[0].value.columns)
            self.assertEqual(
                cols,
                ["Asset", "Category", "CAGR %", "1Y %", "5Y %", "Sharpe", "RSI<30 21D Win %"],
            )
            # Trigger starter question button
            starter_buttons = [b for b in at.button if b.key and b.key.startswith("starter_btn_")]
            self.assertEqual(len(starter_buttons), 4)
            starter_buttons[1].click().run()
            self.assertEqual(len(at.exception), 0, f"Post-click exceptions: {at.exception}")
            self.assertGreaterEqual(len(at.chat_message), 3)

            # Submit live user chat message via st.chat_input
            at.chat_input[0].set_value("What was Gold max drawdown in 2020?").run()
            self.assertEqual(len(at.exception), 0, f"Post-chat_input exceptions: {at.exception}")
            self.assertGreaterEqual(len(at.chat_message), 5)
        finally:
            if os.path.exists(tmp_script):
                os.remove(tmp_script)

    def test_07_greeting_typo_concise_and_model_fallback(self):
        from services.copilot_service.llm.gemini_client import GeminiCopilotClient

        r_hi = QueryRouter.route_query("Hi")
        self.assertEqual(r_hi["intent"], "GREETING")
        self.assertEqual(r_hi["detected_assets"], [])

        r_nift = QueryRouter.route_query("Hi tell me I should invest in nift or not in a single line")
        self.assertEqual(r_nift["intent"], "INVESTMENT_DECISION")
        self.assertIn("asset_nifty50", r_nift["detected_assets"])
        self.assertTrue(r_nift["concise_requested"])

        # Common English words must not false-trigger asset typo detection
        r_plain = QueryRouter.route_query("Please hold briefly while checking short market trends")
        self.assertEqual(r_plain["detected_assets"], [])

        # Offline synthesis for greeting and concise query should not dump the 4-asset snapshot
        offline_client = GeminiCopilotClient(api_key="your_gemini_api_key_here")
        builder = self.copilot.context_builder

        hi_ctx = builder.assemble_context(r_hi, live_items=[])
        hi_res = offline_client.generate_response("Hi", hi_ctx)
        self.assertNotIn("30-Year Quantitative Snapshot", hi_res["answer"])
        self.assertIn("FinSight AI", hi_res["answer"])

        nift_ctx = builder.assemble_context(r_nift, live_items=[])
        nift_res = offline_client.generate_response(r_nift["raw_query"], nift_ctx)
        self.assertIn("Nifty 50", nift_res["answer"])
        self.assertNotIn("S&P 500", nift_res["answer"])
        self.assertLessEqual(len(nift_res["answer"].splitlines()), 2)

        # Verify automatic model fallback past 404 NOT_FOUND
        class _FakeModels:
            def __init__(self):
                self.calls = []

            def generate_content(self, model, contents, config=None):
                self.calls.append(model)
                if model == "gemini-2.5-flash":
                    raise RuntimeError("404 NOT_FOUND")
                return type("Resp", (), {"text": "Nifty 50 Wait/Hold at 41% risk."})()

        class _FakeClient:
            def __init__(self):
                self.models = _FakeModels()

        fc_client = GeminiCopilotClient(api_key="dummy-key", model_name="gemini-2.5-flash")
        fc_client.client = _FakeClient()
        res_fb = fc_client.generate_response(r_nift["raw_query"], nift_ctx)
        self.assertEqual(res_fb["mode"], "GEMINI_ONLINE")
        self.assertNotEqual(res_fb["model_used"], "gemini-2.5-flash")
        self.assertIn("gemini-2.5-flash", fc_client._dead_models)

    def test_08_chart_image_generation_for_comparison_single_and_scanner(self):
        import io
        from PIL import Image

        # 1. Comparison PNG (Sensex vs Nifty)
        res_cmp = self.copilot.query("Give me a chart and comparison of sensex and nifty")
        self.assertEqual(set(res_cmp["detected_assets"]), {"asset_sensex", "asset_nifty50"})
        self.assertIsNotNone(res_cmp.get("chart_bytes"))
        self.assertTrue(res_cmp["chart_bytes"].startswith(b"\x89PNG"))
        img_cmp = Image.open(io.BytesIO(res_cmp["chart_bytes"]))
        self.assertGreater(img_cmp.width, 1000)
        self.assertGreater(img_cmp.height, 600)

        # 2. Single-asset 1Y Price + RSI PNG
        res_single = self.copilot.query("Plot a 1Y chart of Gold with moving averages")
        self.assertIsNotNone(res_single.get("chart_bytes"))
        self.assertTrue(res_single["chart_bytes"].startswith(b"\x89PNG"))

        # 3. Sample chart when asked "can you generate images?"
        res_img_cap = self.copilot.query("Can you generate images?")
        self.assertIsNotNone(res_img_cap.get("chart_bytes"))
        self.assertTrue(res_img_cap["chart_bytes"].startswith(b"\x89PNG"))

        # 4. Live Critical Risk Scanner chart
        mock_live = [
            {
                "snap": {
                    "asset_id": "asset_gold",
                    "name": "Gold (XAU/USD)",
                    "category": "COMMODITY",
                    "currency": "USD",
                    "current_price": 3690.0,
                    "change_pct": 0.4,
                    "merged_df": self.storage.get_prices("asset_gold").tail(200),
                },
                "ai": {"critical_pct": 28.0, "action": "INVEST", "summary_line": "Healthy.", "reasons": []},
            },
            {
                "snap": {
                    "asset_id": "asset_btc",
                    "name": "Bitcoin (BTC)",
                    "category": "CRYPTO",
                    "currency": "USD",
                    "current_price": 61200.0,
                    "change_pct": -1.5,
                    "merged_df": self.storage.get_prices("asset_btc").tail(200),
                },
                "ai": {"critical_pct": 74.0, "action": "DO NOT INVEST", "summary_line": "High risk.", "reasons": []},
            },
        ]
        res_scan = self.copilot.query("Plot a live risk chart across all markets", live_items=mock_live)
        self.assertIsNotNone(res_scan.get("chart_bytes"))
        self.assertTrue(res_scan["chart_bytes"].startswith(b"\x89PNG"))

    def test_09_three_month_fo_outlook_routing_gating_and_chart(self):
        from services.copilot_service.rag.router import QueryRouter
        from services.ml_engine.models.monthly_outlook import compute_three_month_outlook

        r_fo = QueryRouter.route_query(
            "If I invest in Gold today, will it give profit in 1 month, 2 months or 3 months? Show a chart"
        )
        self.assertIn("asset_gold", r_fo["detected_assets"])
        self.assertTrue(r_fo["wants_monthly_outlook"])
        self.assertTrue(r_fo["wants_chart"])

        # Pure historical 3-month price chart should NOT trigger F&O timing flag
        r_hist_3m = QueryRouter.route_query("Plot a 3 month historical price chart for Gold")
        self.assertFalse(r_hist_3m["wants_monthly_outlook"])
        self.assertEqual(r_hist_3m["chart_horizon"], "3M")

        gold_df = self.storage.get_prices("asset_gold").tail(350)
        gold_mo = compute_three_month_outlook(
            asset_id="asset_gold",
            category="COMMODITY",
            critical_pct=28.0,
            live_price=3690.0,
            df=gold_df,
            trend_forecast={
                "horizon_21d": {"prob_up": 0.60, "expected_return_pct": 1.8},
                "horizon_42d": {"prob_up": 0.69, "expected_return_pct": 4.2},
                "horizon_63d": {"prob_up": 0.65, "expected_return_pct": 5.0},
            },
            analog_stats=None,
            rsi_14=55.0,
            above_200=True,
        )
        mock_live = [
            {
                "snap": {
                    "asset_id": "asset_gold",
                    "name": "Gold (XAU/USD)",
                    "category": "COMMODITY",
                    "currency": "USD",
                    "current_price": 3690.0,
                    "change_pct": 0.4,
                    "merged_df": self.storage.get_prices("asset_gold").tail(200),
                },
                "ai": {
                    "critical_pct": 28.0,
                    "action": "INVEST",
                    "summary_line": "Healthy uptrend.",
                    "reasons": [],
                    "monthly_fo_outlook": gold_mo,
                },
            },
            {
                "snap": {
                    "asset_id": "asset_btc",
                    "name": "Bitcoin (BTC)",
                    "category": "CRYPTO",
                    "currency": "USD",
                    "current_price": 75000.0,
                    "change_pct": 1.2,
                    "merged_df": self.storage.get_prices("asset_btc").tail(200),
                },
                "ai": {
                    "critical_pct": 26.0,
                    "action": "INVEST",
                    "summary_line": "Crypto momentum.",
                    "reasons": [],
                    "monthly_fo_outlook": None,
                },
            },
            {
                "snap": {
                    "asset_id": "asset_sp500",
                    "name": "S&P 500",
                    "category": "INDEX",
                    "currency": "USD",
                    "current_price": 5600.0,
                    "change_pct": -1.1,
                    "merged_df": self.storage.get_prices("asset_sp500").tail(200),
                },
                "ai": {
                    "critical_pct": 72.0,
                    "action": "DO NOT INVEST",
                    "summary_line": "Downtrend warning.",
                    "reasons": [],
                    "monthly_fo_outlook": None,
                },
            },
        ]

        # 1. Eligible Gold query produces 1M/2M/3M breakdown + 3M forecast chart PNG
        res_gold = self.copilot.query(
            "If I invest in Gold today, will it give profit in 1 month, 2 months or 3 months? Show a chart",
            live_items=mock_live,
        )
        self.assertIsNotNone(res_gold.get("chart_bytes"))
        self.assertTrue(res_gold["chart_bytes"].startswith(b"\x89PNG"))
        self.assertIn("1M (Near Expiry)", res_gold["answer"])
        self.assertIn("2M (Next Expiry)", res_gold["answer"])
        self.assertIn("3M (Far Expiry)", res_gold["answer"])

        # 2. Crypto query (even with low risk 26%) must NOT invent 3M F&O outlook
        res_btc = self.copilot.query(
            "Give me 1 month, 2 months, 3 months futures outlook for Bitcoin",
            live_items=mock_live,
        )
        self.assertNotIn("1M (Near Expiry)", res_btc["answer"])
        self.assertIn("Disabled for Cryptocurrencies", res_btc["answer"])

        # 3. High-Risk (> 59%) S&P 500 must hide 3M long F&O outlook
        res_spx = self.copilot.query(
            "Which month will S&P 500 give profit in 1 month, 2 months or 3 months futures?",
            live_items=mock_live,
        )
        self.assertNotIn("1M (Near Expiry)", res_spx["answer"])
        self.assertIn("Critical Risk", res_spx["answer"])

    def test_10_intraday_today_vs_yesterday_custom_chart_and_ai_image_generation(self):
        import io
        import pandas as pd
        from PIL import Image
        from services.copilot_service.llm.gemini_client import GeminiCopilotClient

        # 1. Exact Today vs Yesterday routing & intraday overlay PNG
        r_intra = QueryRouter.route_query("give me chart comparison of nifty 50 between today and yesterday")
        self.assertEqual(r_intra["detected_assets"], ["asset_nifty50"])
        self.assertEqual(r_intra["chart_horizon"], "INTRADAY_COMPARE")
        self.assertTrue(r_intra["wants_chart"])
        self.assertFalse(r_intra["wants_image_gen"])
        self.assertEqual(r_intra["intent"], "MARKET_STATUS")

        # 2-day 5m intraday dataframe simulating Dec 10 (Yesterday) vs Dec 11 (Today)
        ts_y = pd.date_range("2026-12-10 09:15", "2026-12-10 15:30", freq="60min")
        ts_t = pd.date_range("2026-12-11 09:15", "2026-12-11 15:30", freq="60min")
        px_y = [25891.15, 25880.0, 25855.0, 25840.0, 25790.0, 25740.0, 25719.45]
        px_t = [25590.35, 25720.0, 25680.0, 25685.0, 25860.0, 25895.0, 25942.00]
        intraday_df = pd.DataFrame({
            "trade_date": list(ts_y) + list(ts_t),
            "open": [25891.15] * len(ts_y) + [25590.35] * len(ts_t),
            "high": [26008.25] * len(ts_y) + [25953.90] * len(ts_t),
            "low": [25704.40] * len(ts_y) + [25549.90] * len(ts_t),
            "close": px_y + px_t,
            "volume": [1000.0] * (len(ts_y) + len(ts_t)),
        })
        mock_live_intra = [
            {
                "snap": {
                    "asset_id": "asset_nifty50",
                    "name": "Nifty 50 Index",
                    "category": "INDEX",
                    "currency": "INR",
                    "current_price": 25942.00,
                    "change_pct": 0.87,
                    "feed_source": "Yahoo Finance",
                    "merged_df": self.storage.get_prices("asset_nifty50").tail(300),
                    "intraday_5d_df": intraday_df,
                },
                "ai": {
                    "critical_pct": 42.0,
                    "action": "WAIT / HOLD",
                    "summary_line": "Intraday recovery off lows.",
                    "reasons": ["Recovered above yesterday close"],
                },
            }
        ]
        ctx_intra = self.copilot.context_builder.assemble_context(r_intra, live_items=mock_live_intra)
        self.assertIn("25,942.00", ctx_intra["context_text"])
        self.assertIn("25,719.45", ctx_intra["context_text"])
        chart_pl = ctx_intra["structured_data"].get("chart_payload") or {}
        self.assertTrue(chart_pl.get("bytes", b"").startswith(b"\x89PNG"))
        self.assertIn("Intraday Session Comparison", chart_pl.get("title", ""))

        res_offline_intra = GeminiCopilotClient(api_key="your_gemini_api_key_here").generate_response(
            r_intra["raw_query"], ctx_intra
        )
        self.assertIn("25,891.15", res_offline_intra["answer"])
        self.assertIn("25,590.35", res_offline_intra["answer"])
        self.assertTrue((res_offline_intra.get("chart_bytes") or b"").startswith(b"\x89PNG"))

        # 2. Custom declarative chart_spec JSON rendering + Google Search graceful retry + multi-turn history
        class _FakeCustomChartModels:
            def __init__(self):
                self.calls = []

            def generate_content(self, model, contents, config=None):
                self.calls.append({"model": model, "contents": contents, "has_tools": bool(getattr(config, "tools", None))})
                if getattr(config, "tools", None):
                    raise RuntimeError("400 INVALID_ARGUMENT: google_search tool unsupported on mock")
                return type("Resp", (), {
                    "text": (
                        "Here is a custom grouped comparison across your verified 30Y DB metrics.\n\n"
                        "```chart_spec\n"
                        '{"chart_type": "grouped_bar", "title": "1Y vs CAGR Returns", "subtitle": "Verified DB", '
                        '"y_label": "Return %", "x": ["Nifty 50", "Gold"], '
                        '"series": [{"name": "1Y %", "values": [12.4, 24.1]}, {"name": "CAGR %", "values": [11.2, 10.3]}]}\n'
                        "```"
                    )
                })()

        custom_client = GeminiCopilotClient(api_key="dummy-key", model_name="gemini-3-flash-preview")
        custom_client.client = type("FakeC", (), {"models": _FakeCustomChartModels()})()

        r_custom = QueryRouter.route_query("Plot a custom grouped bar comparison of Nifty 50 and Gold")
        ctx_no_prechart = self.copilot.context_builder.assemble_context(
            {**r_custom, "wants_chart": False}, live_items=mock_live_intra
        )
        res_custom = custom_client.generate_response(
            "Plot a grouped bar comparison",
            ctx_no_prechart,
            chat_history=[{"role": "user", "content": "Compare Nifty and Gold"}, {"role": "assistant", "content": "Sure!"}],
        )
        self.assertEqual(res_custom["mode"], "GEMINI_ONLINE")
        self.assertNotIn("chart_spec", res_custom["answer"])
        self.assertTrue((res_custom.get("chart_bytes") or b"").startswith(b"\x89PNG"))
        # Verify tools failed gracefully and retried without tools + preserved multi-turn list contents
        calls = custom_client.client.models.calls
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["has_tools"])
        self.assertFalse(calls[1]["has_tools"])
        self.assertIsInstance(calls[1]["contents"], list)

        # 3. Native AI image generation route (general visual prompt -> inline PNG bytes)
        png_buf = io.BytesIO()
        Image.new("RGB", (64, 64), (11, 92, 240)).save(png_buf, format="PNG")
        sample_png = png_buf.getvalue()

        class _FakeImageModels:
            def generate_content(self, model, contents, config=None):
                if "image" in model:
                    part = type("P", (), {"inline_data": type("ID", (), {"data": sample_png})()})()
                    cand = type("C", (), {"content": type("Ct", (), {"parts": [part]})()})()
                    return type("R", (), {"candidates": [cand], "text": ""})()
                return type("R", (), {"text": "Here is your generated golden bull visual."})()

        img_client = GeminiCopilotClient(api_key="dummy-key")
        img_client.client = type("FakeImgC", (), {"models": _FakeImageModels()})()
        r_img = QueryRouter.route_query("Generate an image of a golden bull and bear on a stock exchange")
        self.assertTrue(r_img["wants_image_gen"])
        ctx_img = self.copilot.context_builder.assemble_context(r_img, live_items=[])
        res_img = img_client.generate_response(r_img["raw_query"], ctx_img)
        self.assertEqual(res_img["mode"], "GEMINI_ONLINE")
        self.assertEqual(res_img.get("chart_bytes"), sample_png)


if __name__ == "__main__":
    unittest.main()
