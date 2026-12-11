"""
Multi-Source Context Assembly Engine for the 30-Year Trading & Market Chatbot.

Merges:
  1. 30+ Years of DuckDB Candle Analytics (1990-2026: multi-horizon returns, annual returns,
     monthly seasonality, empirical RSI/Golden-Cross backtests, correlations, 13 historical crises)
  2. Live Market Snapshots & Page 1 Critical Percentage Scores (when supplied)
  3. Technical Indicators & Quantitative Risk Metrics (RSI, MACD, Supertrend, VaR, CVaR, Sharpe)
  4. Pre-trained ML Models (PyTorch Bi-LSTM Trend, GMM Regime Classifier, Isolation Forest Anomaly)
  5. ChromaDB Vector Search + Curated Trading & Finance Knowledge Base
"""

from typing import Dict, Any, List, Optional
import os
import duckdb
import pandas as pd

from services.data_ingestion.storage.db import DEFAULT_DB_PATH, StorageEngine
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.copilot_service.rag.vector_store import FinancialVectorStore
from services.copilot_service.rag.candle_knowledge import (
    CandleKnowledgeEngine,
    open_read_connection,
)
from services.copilot_service.rag.chart_generator import (
    generate_comparison_chart_png,
    generate_intraday_session_comparison_png,
    generate_risk_scanner_chart_png,
    generate_single_asset_chart_png,
    generate_three_month_forecast_chart_png,
)
from services.copilot_service.rag.finance_kb import match_kb_topics


class ContextBuilder:
    """
    Constructs high-density, cited, multi-source context blocks for Trading & Finance queries.
    """

    def __init__(
        self,
        storage: Optional[StorageEngine] = None,
        vector_store: Optional[FinancialVectorStore] = None,
        model_registry: Optional[ModelRegistryService] = None,
        candle_knowledge: Optional[CandleKnowledgeEngine] = None,
        db_path: str = DEFAULT_DB_PATH,
    ):
        self.storage = storage
        self.db_path = db_path
        self.vector_store = vector_store or FinancialVectorStore()
        self.model_registry = model_registry or ModelRegistryService()
        self.candle_knowledge = candle_knowledge or CandleKnowledgeEngine(
            db_path=self.db_path, storage=self.storage
        )

    def _get_asset_meta(self, asset_id: str) -> Optional[Dict[str, Any]]:
        if self.storage is not None:
            return self.storage.get_asset(asset_id)
        if not os.path.exists(self.db_path):
            return None
        conn = open_read_connection(self.db_path)
        try:
            df = conn.execute("SELECT * FROM assets WHERE id = ?", [asset_id]).df()
            return df.iloc[0].to_dict() if not df.empty else None
        finally:
            conn.close()

    def _get_recent_macro(self) -> Dict[str, Any]:
        """Fetch latest VIX, US 10Y Yield, DXY, Copper, and USD/INR summary from DuckDB macro_series."""
        def _query(conn):
            res: Dict[str, Any] = {}
            labels = {
                "macro_vix": "VIX Volatility Index",
                "macro_us10y": "US 10Y Yield (%)",
                "macro_dxy": "US Dollar Index (DXY)",
                "macro_usdinr": "USD/INR",
                "macro_copper": "Copper Futures",
            }
            for sid, label in labels.items():
                try:
                    df = conn.execute(
                        "SELECT trade_date, close FROM macro_series WHERE series_id = ? ORDER BY trade_date DESC LIMIT 21",
                        [sid],
                    ).df()
                    if not df.empty:
                        df = df.sort_values("trade_date")
                        curr = float(df["close"].iloc[-1])
                        c20 = float(df["close"].iloc[0])
                        chg = curr - c20
                        pct = (curr / c20 - 1.0) * 100.0 if c20 > 0 else 0.0
                        res[sid] = {
                            "label": label,
                            "latest": round(curr, 2),
                            "date": str(df["trade_date"].iloc[-1])[:10],
                            "chg_20d": round(chg, 2),
                            "pct_20d": round(pct, 2),
                        }
                except Exception:
                    continue
            return res

        if self.storage is not None:
            return _query(self.storage.conn)
        if not os.path.exists(self.db_path):
            return {}
        conn = open_read_connection(self.db_path)
        try:
            return _query(conn)
        finally:
            conn.close()

    def _get_recent_prices(self, asset_id: str, limit: int = 420) -> pd.DataFrame:
        if self.storage is not None:
            return self.storage.get_prices(asset_id)
        if not os.path.exists(self.db_path):
            return pd.DataFrame()
        conn = open_read_connection(self.db_path)
        try:
            df = conn.execute(
                """
                SELECT trade_date, open, high, low, close, adj_close, volume, daily_return
                FROM price_data
                WHERE asset_id = ? AND close IS NOT NULL
                ORDER BY trade_date DESC
                LIMIT ?
                """,
                [asset_id, limit],
            ).df()
            if not df.empty:
                df = df.sort_values("trade_date").reset_index(drop=True)
            return df
        finally:
            conn.close()

    def _select_target_assets(self, routed_query: Dict[str, Any]) -> List[str]:
        """Choose up to 4 most relevant tracked assets based on entities, category, or defaults."""
        assets = list(routed_query.get("detected_assets", []))
        cat = routed_query.get("category_filter")
        intent = routed_query.get("intent", "MARKET_STATUS")

        if not assets:
            if cat == "CRYPTO":
                assets = ["asset_btc", "asset_eth", "asset_sol"]
            elif cat == "COMMODITY":
                assets = ["asset_gold", "asset_silver", "asset_crude_wti", "asset_crude_brent"]
            elif cat == "INDEX":
                assets = ["asset_nifty50", "asset_sp500", "asset_nasdaq", "asset_sensex"]
            elif intent == "TRADING_EDUCATION":
                assets = ["asset_nifty50", "asset_gold"]
            else:
                assets = ["asset_nifty50", "asset_sp500", "asset_gold", "asset_btc"]

        return assets[:4]

    def assemble_context(
        self,
        routed_query: Dict[str, Any],
        live_items: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Gathers multi-source evidence across 30Y DuckDB candles, live market feeds,
        ML models, vector DB, historical crises, and trading knowledge base.
        """
        intent = routed_query["intent"]
        raw_query = routed_query["raw_query"]
        extracted_years: List[int] = routed_query.get("extracted_years", [])
        matched_events: List[str] = routed_query.get("matched_events", [])
        asks_all_markets: bool = bool(routed_query.get("asks_all_markets", False))

        if intent == "OFF_TOPIC":
            return {
                "context_text": "Query detected as outside trading, finance, and markets domain.",
                "sources_cited": [],
                "routed_intent": "OFF_TOPIC",
                "structured_data": {"routed": routed_query},
            }

        wants_chart: bool = bool(routed_query.get("wants_chart", False))
        chart_horizon: Optional[str] = routed_query.get("chart_horizon")

        if intent == "GREETING":
            knowledge = self.candle_knowledge.get_knowledge()
            db_summary = knowledge.get("summary", {})
            chart_payload = None
            sources_greeting = ["DuckDB: 30Y Candle Knowledge Index"]
            if wants_chart:
                sample_series = []
                for aid, nm in (("asset_sensex", "BSE Sensex 30"), ("asset_nifty50", "Nifty 50 Index")):
                    df_full = self._get_full_history_for_chart(aid, None)
                    if not df_full.empty:
                        sample_series.append({"asset_id": aid, "name": nm, "df": df_full})
                if len(sample_series) >= 2:
                    chart_payload = generate_comparison_chart_png(sample_series, horizon="5Y")
                if chart_payload:
                    sources_greeting.append("FinSight Chart Engine (PNG)")
            return {
                "context_text": (
                    f"User sent a conversational greeting: '{raw_query}'.\n"
                    f"Available coverage: {db_summary.get('total_assets', 20)} global markets "
                    f"({db_summary.get('total_candle_bars', 0):,} daily candle bars, "
                    f"{db_summary.get('min_date', '1950-01-03')} to {db_summary.get('max_date', 'present')}), "
                    f"{db_summary.get('total_crises', 27)} historical crises, live Critical Risk %, and PNG chart generation."
                ),
                "sources_cited": sources_greeting,
                "routed_intent": "GREETING",
                "structured_data": {
                    "routed": routed_query,
                    "db_summary": db_summary,
                    "chart_payload": chart_payload,
                },
            }

        knowledge = self.candle_knowledge.get_knowledge()
        assets_kb = knowledge.get("assets", {})
        crises_kb = knowledge.get("crises", {})
        corr_kb = knowledge.get("correlations", {})
        db_summary = knowledge.get("summary", {})

        context_sections: List[str] = []
        sources_cited: List[str] = []
        structured_assets: List[Dict[str, Any]] = []
        live_by_id: Dict[str, Dict[str, Any]] = {}
        live_rankings: List[Dict[str, Any]] = []

        # Index Page 1 live market + Critical % scores when available
        if live_items:
            for item in live_items:
                snap = item.get("snap", {})
                ai = item.get("ai", {})
                aid = snap.get("asset_id")
                if aid:
                    live_by_id[aid] = item
                    mo_live = ai.get("monthly_fo_outlook")
                    live_rankings.append({
                        "asset_id": aid,
                        "name": snap.get("name", aid),
                        "category": snap.get("category", ""),
                        "currency": snap.get("currency", ""),
                        "price": snap.get("current_price"),
                        "change_pct": snap.get("change_pct"),
                        "critical_pct": ai.get("critical_pct"),
                        "action": ai.get("action"),
                        "summary_line": ai.get("summary_line"),
                        "best_fo_window": mo_live.get("best_window_label") if mo_live else None,
                    })
            live_rankings.sort(key=lambda r: r.get("critical_pct") if r.get("critical_pct") is not None else 50.0)

        # 1. Database Coverage Header + Shared Macro Context + Live Market Leaderboard
        macro_latest = self._get_recent_macro()
        header_lines = [
            f"### 🗄️ FinSight Multi-Decade Market & Crisis Database Summary",
            f"- Tracked Markets: {db_summary.get('total_assets', 21)} "
            f"(14 Stock & Volatility Indexes, 4 Commodities, 3 Crypto)",
            f"- Total Historical Candle Bars: {db_summary.get('total_candle_bars', 0):,} daily bars "
            f"({db_summary.get('min_date', '1950-01-03')} to {db_summary.get('max_date', 'present')})",
            f"- Cataloged Crises: {db_summary.get('total_crises', 27)} major historical episodes",
        ]
        if macro_latest:
            macro_bits = [
                f"{v['label']}: `{v['latest']}` ({v['pct_20d']:+.1f}% 20D)"
                for v in macro_latest.values()
            ]
            header_lines.append("- **Shared Macro Regime**: " + " | ".join(macro_bits))
            sources_cited.append("DuckDB: Shared Macro Series (VIX, US10Y, DXY, Copper, USD/INR)")
        context_sections.append("\n".join(header_lines))

        if live_rankings and (asks_all_markets or intent in ("INVESTMENT_DECISION", "MARKET_STATUS")):
            top_best = live_rankings[:5]
            top_risky = sorted(live_rankings, key=lambda r: r.get("critical_pct", 0.0), reverse=True)[:3]
            rank_lines = ["### 📡 Live Market Scanner & Critical Risk Meter (0% Opportunity -> 100% Risk)"]
            rank_lines.append("**Top Lowest-Risk / Best AI Opportunity Markets Now:**")
            for r in top_best:
                fo_note = f" | Best F&O Window: **{r['best_fo_window']}**" if r.get("best_fo_window") else ""
                rank_lines.append(
                    f"- **{r['name']}** ({r['category']}): Price {r['price']:,.2f} {r['currency']} "
                    f"({r['change_pct']:+.2f}%) | Critical Risk **{r['critical_pct']:.0f}%** -> **{r['action']}**{fo_note} | {r['summary_line']}"
                )
            rank_lines.append("**Highest Risk Markets Right Now:**")
            for r in top_risky:
                rank_lines.append(
                    f"- **{r['name']}**: Critical Risk **{r['critical_pct']:.0f}%** -> **{r['action']}** | {r['summary_line']}"
                )
            context_sections.append("\n".join(rank_lines))
            sources_cited.append("Live Market Feed & Critical Risk Scorer (Page 1)")

        # 2. Target Asset Deep Intelligence (Live Technicals + ML + 30Y Candle Stats)
        target_assets = self._select_target_assets(routed_query)
        for asset_id in target_assets:
            live_item = live_by_id.get(asset_id)
            snap = live_item["snap"] if live_item else None
            ai_live = live_item["ai"] if live_item else None

            if snap is not None and not snap.get("merged_df", pd.DataFrame()).empty:
                df = snap["merged_df"].copy()
            else:
                df = self._get_recent_prices(asset_id, limit=420)

            asset_meta = self._get_asset_meta(asset_id)
            prof_30y = assets_kb.get(asset_id, {})
            name = (
                (snap.get("name") if snap else None)
                or (asset_meta.get("name") if asset_meta else None)
                or prof_30y.get("name")
                or asset_id
            )

            asset_struct: Dict[str, Any] = {
                "asset_id": asset_id,
                "name": name,
                "category": prof_30y.get("category") or (asset_meta.get("category") if asset_meta else "MARKET"),
                "currency": prof_30y.get("currency") or (asset_meta.get("currency") if asset_meta else ""),
                "profile_30y": prof_30y,
                "live": None,
                "technicals": None,
                "risk_recent": None,
                "ml": None,
                "sessions": None,
                "monthly_fo_outlook": ai_live.get("monthly_fo_outlook") if ai_live else None,
                "requested_years": {},
            }

            sec_lines: List[str] = [f"### 📊 Market Intelligence: {name} ({asset_id})"]

            # Live quote + Critical %
            if snap and ai_live:
                asset_struct["live"] = {
                    "price": snap.get("current_price"),
                    "change_pct": snap.get("change_pct"),
                    "feed_source": snap.get("feed_source"),
                    "critical_pct": ai_live.get("critical_pct"),
                    "action": ai_live.get("action"),
                    "summary_line": ai_live.get("summary_line"),
                    "reasons": ai_live.get("reasons", []),
                }
                sec_lines.append(
                    f"- **Live Price**: {snap['current_price']:,.2f} {snap.get('currency', '')} "
                    f"({snap['change_pct']:+.2f}% today, feed: {snap.get('feed_source', 'Live')})"
                )
                sec_lines.append(
                    f"- **Live Critical Percentage**: **{ai_live['critical_pct']:.0f}%** -> **{ai_live['action']}** "
                    f"({ai_live['summary_line']})"
                )

            # Exact Today vs Yesterday & Recent 5D Session OHLCV Summary
            intraday_df = snap.get("intraday_5d_df", pd.DataFrame()) if snap else pd.DataFrame()
            sess_info = self._build_session_snapshot(
                df,
                intraday_df,
                live_price=float(snap["current_price"]) if snap and snap.get("current_price") is not None else None,
            )
            if sess_info:
                asset_struct["sessions"] = sess_info
                td = sess_info["today"]
                yd = sess_info.get("yesterday")
                if yd:
                    sec_lines.append(
                        f"- **Exact Today vs Yesterday Session OHLCV**: "
                        f"Today ({td['date']}): Open={td['open']:,.2f}, High={td['high']:,.2f}, "
                        f"Low={td['low']:,.2f}, Close/Live={td['close']:,.2f} | "
                        f"Yesterday ({yd['date']}): Open={yd['open']:,.2f}, High={yd['high']:,.2f}, "
                        f"Low={yd['low']:,.2f}, Close={yd['close']:,.2f} | "
                        f"Shift={sess_info['shift_pts']:+,.2f} ({sess_info['shift_pct']:+.2f}%)"
                    )
                    if sess_info.get("intraday_checkpoints"):
                        sec_lines.append(
                            "- **Intraday Time Checkpoints**: " + sess_info["intraday_checkpoints"]
                        )
                    sources_cited.append(f"Live Intraday & Session OHLC ({name})")

            # Recent Technicals & Risk + ML Models
            if not df.empty and len(df) >= 30:
                latest = df.iloc[-1]
                ret_1d = float(latest["daily_return"]) if pd.notnull(latest.get("daily_return")) else 0.0
                if not snap:
                    sec_lines.append(
                        f"- **Latest DB Close Price**: {float(latest['close']):,.2f} ({str(latest['trade_date'])[:10]}), "
                        f"1-Day Change: {ret_1d:+.2f}%"
                    )

                tech_slice = df.tail(260).copy()
                if tech_slice["open"].isna().any():
                    tech_slice["open"] = tech_slice["open"].fillna(tech_slice["close"])
                if tech_slice["high"].isna().any():
                    tech_slice["high"] = tech_slice["high"].fillna(tech_slice["close"])
                if tech_slice["low"].isna().any():
                    tech_slice["low"] = tech_slice["low"].fillna(tech_slice["close"])
                if "volume" not in tech_slice.columns:
                    tech_slice["volume"] = 0.0

                tech_df = TechnicalIndicatorEngine.compute_all(tech_slice)
                lt = tech_df.iloc[-1]
                rsi_v = float(lt["rsi_14"]) if pd.notnull(lt.get("rsi_14")) else 50.0
                rsi_label = "Overbought >70" if rsi_v > 70 else ("Oversold <30" if rsi_v < 30 else "Neutral")
                st_dir_val = lt.get("supertrend_dir")
                st_lbl = "BULLISH (+1)" if pd.notnull(st_dir_val) and float(st_dir_val) > 0 else "BEARISH (-1)"
                st_lvl = float(lt["supertrend"]) if pd.notnull(lt.get("supertrend")) else None
                sup_20 = float(tech_slice["low"].tail(20).min())
                res_20 = float(tech_slice["high"].tail(20).max())

                ret_series = (
                    df["daily_return"]
                    if "daily_return" in df.columns and df["daily_return"].notna().sum() >= 10
                    else df["close"].pct_change() * 100.0
                )
                pos_px = df[df["close"] > 0]
                risk_prof = RiskMetricsEngine.comprehensive_risk_profile(
                    pos_px["close"].tail(252), ret_series.tail(252)
                )

                asset_struct["technicals"] = {
                    "latest_close": float(latest["close"]),
                    "latest_date": str(latest["trade_date"])[:10],
                    "rsi_14": round(rsi_v, 1),
                    "rsi_label": rsi_label,
                    "macd_line": round(float(lt["macd_line"]), 2) if pd.notnull(lt.get("macd_line")) else 0.0,
                    "macd_signal": round(float(lt["macd_signal"]), 2) if pd.notnull(lt.get("macd_signal")) else 0.0,
                    "supertrend_level": round(st_lvl, 2) if st_lvl is not None else None,
                    "supertrend_dir": st_lbl,
                    "support_20d": round(sup_20, 2),
                    "resistance_20d": round(res_20, 2),
                }
                asset_struct["risk_recent"] = {
                    "var_95": round(float(risk_prof["value_at_risk"]["historical_var_95"]), 2),
                    "cvar_95": round(float(risk_prof["conditional_var_expected_shortfall"]["cvar_95"]), 2),
                    "max_drawdown_1y": round(float(risk_prof["max_drawdown"]["max_drawdown_pct"]), 2),
                    "sharpe_1y": round(float(risk_prof["risk_adjusted_ratios"]["sharpe_ratio"]), 2),
                }

                sec_lines.extend([
                    f"- **Technical Signals**: RSI(14)={rsi_v:.1f} ({rsi_label}) | "
                    f"MACD={asset_struct['technicals']['macd_line']:.2f} vs Signal={asset_struct['technicals']['macd_signal']:.2f} | "
                    f"Supertrend={st_lbl}" + (f" ({st_lvl:,.2f})" if st_lvl else "") +
                    f" | 20D Support={sup_20:,.2f}, 20D Resistance={res_20:,.2f}",
                    f"- **1Y Risk Profile**: Daily VaR(95%)={asset_struct['risk_recent']['var_95']:.2f}%, "
                    f"CVaR(95%)={asset_struct['risk_recent']['cvar_95']:.2f}%, "
                    f"1Y Max Drawdown={asset_struct['risk_recent']['max_drawdown_1y']:.2f}%, "
                    f"1Y Sharpe={asset_struct['risk_recent']['sharpe_1y']:.2f}",
                ])
                sources_cited.append(f"DuckDB: price_data ({name})")
                sources_cited.append(f"QuantEngine: technicals & risk ({name})")

                # ML Model Intelligence
                if len(df) >= 60:
                    try:
                        intel = self.model_registry.get_asset_intelligence(
                            asset_id,
                            storage=None,
                            live_df=df,
                            asset_meta=asset_meta,
                        )
                        if "regime_analysis" in intel:
                            regime = intel["regime_analysis"]["current_regime"]
                            anom = intel["anomaly_monitoring"]
                            trend = intel.get("trend_forecast")
                            asset_struct["ml"] = {
                                "regime": regime,
                                "allocation_guidance": intel["regime_analysis"].get("allocation_guidance", {}),
                                "anomaly_level": anom.get("alert_level"),
                                "anomaly_type": anom.get("anomaly_type"),
                                "trend_forecast": trend,
                            }
                            ml_line = f"- **AI/ML Models**: Regime={regime} | Anomaly={anom.get('alert_level')} ({anom.get('anomaly_type')})"
                            if trend:
                                t1, t5 = trend["horizon_1d"], trend["horizon_5d"]
                                ml_line += (
                                    f" | LSTM Forecast: 1D {t1['direction']} ({t1['prob_up']:.1%} up, {t1['expected_return_pct']:+.2f}%), "
                                    f"5D {t5['direction']} ({t5['prob_up']:.1%} up, {t5['expected_return_pct']:+.2f}%)"
                                )
                                for h_days, h_lbl in ((21, "1M"), (42, "2M"), (63, "3M")):
                                    hk = f"horizon_{h_days}d"
                                    if hk in trend:
                                        th = trend[hk]
                                        ml_line += f", {h_lbl} {th['prob_up']:.1%} up ({th['expected_return_pct']:+.2f}%)"
                            sec_lines.append(ml_line)
                            sources_cited.append(f"MLEngine: LSTM & GMM ({name})")

                            # Resolve 3-Month F&O Profit Window (Page 1 live_item authoritative when supplied)
                            mo = (
                                ai_live.get("monthly_fo_outlook")
                                if ai_live is not None
                                else intel.get("monthly_fo_outlook")
                            )
                            asset_struct["monthly_fo_outlook"] = mo
                            if mo and mo.get("eligible") and mo.get("months"):
                                mo_bits = [
                                    f"{'★ ' if m.get('is_best') else ''}{m['label']}: {m['prob_up_pct']:.0f}% up, "
                                    f"{m['cum_return_pct']:+.1f}% (Tgt {m['target_price']:,.2f}, Dip ~{m['typical_dip_pct']:.1f}%)"
                                    for m in mo["months"]
                                ]
                                sec_lines.append(
                                    f"- **3-Month F&O Profit Outlook (Best: {mo.get('best_window_label')})**: "
                                    + " | ".join(mo_bits)
                                    + f" — {mo.get('advice_line', '')}"
                                )
                            elif asset_struct["category"] == "CRYPTO" or asset_id == "asset_indiavix":
                                sec_lines.append(
                                    "- **3-Month F&O Profit Outlook**: Intentionally disabled for Cryptocurrencies/Volatility Index per FinSight strategy rules."
                                )
                            elif ai_live and float(ai_live.get("critical_pct", 0) or 0) > 59.0:
                                sec_lines.append(
                                    f"- **3-Month F&O Profit Outlook**: Hidden because Critical Risk is {ai_live['critical_pct']:.0f}% (> 59% Withdraw/Red zone)."
                                )
                    except Exception:
                        pass

            # 30-Year Historical Candle Statistics
            if prof_30y:
                risk30 = prof_30y.get("risk", {})
                bt = prof_30y.get("signal_backtest", {})
                rsi_os = bt.get("rsi_oversold_lt30") or {}
                rsi_ob = bt.get("rsi_overbought_gt70") or {}
                gc = bt.get("golden_cross_sma50_gt_sma200") or {}
                dc = bt.get("death_cross_sma50_lt_sma200") or {}
                by = prof_30y.get("best_year") or {}
                wy = prof_30y.get("worst_year") or {}

                seas = prof_30y.get("monthly_seasonality", {})
                sorted_m = sorted(seas.items(), key=lambda x: x[1].get("avg_return_pct") or 0.0, reverse=True)
                top_m = ", ".join(f"{m} ({v['avg_return_pct']:+.2f}%, {v['win_rate_pct']}% win)" for m, v in sorted_m[:2])
                bot_m = ", ".join(f"{m} ({v['avg_return_pct']:+.2f}%, {v['win_rate_pct']}% win)" for m, v in sorted_m[-2:])

                sec_lines.append(
                    f"- **Multi-Decade Candle History ({prof_30y['min_date']} → {prof_30y['max_date']}, "
                    f"{prof_30y['bars']:,} daily bars / {prof_30y['years_span']} yrs)**:\n"
                    f"  • **Multi-Horizon Returns**: CAGR={prof_30y.get('cagr_pct')}% | YTD={prof_30y.get('ytd_return_pct')}% | "
                    f"1Y={prof_30y.get('return_1y_pct')}% | 5Y={prof_30y.get('return_5y_pct')}% | "
                    f"10Y={prof_30y.get('return_10y_pct')}% | Total={prof_30y.get('total_return_pct')}%\n"
                    f"  • **All-Time High / Low**: ATH={prof_30y.get('all_time_high')} ({prof_30y.get('ath_date')}, "
                    f"currently {prof_30y.get('pct_from_ath')}% from ATH) | ATL={prof_30y.get('all_time_low')} ({prof_30y.get('atl_date')})\n"
                    f"  • **Historical Extremes & Full-Period Risk**: All-Time Max Drawdown={risk30.get('max_drawdown_pct')}% "
                    f"({risk30.get('mdd_peak_date')} → {risk30.get('mdd_trough_date')}) | Sharpe={risk30.get('sharpe_ratio')} | "
                    f"Best Year={by.get('year')} ({by.get('return_pct')}%), Worst Year={wy.get('year')} ({wy.get('return_pct')}%)"
                )
                if rsi_os or gc:
                    sec_lines.append(
                        f"  • **30Y Pattern Backtests**: "
                        + (
                            f"When RSI<30 ({rsi_os.get('signals_count')} signals): avg 21D fwd return={rsi_os.get('avg_fwd_21d_pct'):+}% "
                            f"(win rate {rsi_os.get('win_rate_21d_pct')}%), 63D avg={rsi_os.get('avg_fwd_63d_pct'):+}% | "
                            if rsi_os and rsi_os.get("avg_fwd_21d_pct") is not None else ""
                        )
                        + (
                            f"When RSI>70 ({rsi_ob.get('signals_count')} signals): avg 21D fwd={rsi_ob.get('avg_fwd_21d_pct'):+}% | "
                            if rsi_ob and rsi_ob.get("avg_fwd_21d_pct") is not None else ""
                        )
                        + (
                            f"Golden Cross (50>200 SMA, {gc.get('pct_of_history')}% of history): ann. return={gc.get('annualized_return_pct')}% vs "
                            f"Death Cross={dc.get('annualized_return_pct')}%"
                            if gc and dc else ""
                        )
                    )
                if top_m:
                    sec_lines.append(f"  • **Monthly Seasonality**: Strongest={top_m} | Weakest={bot_m}")

                # Specific requested years lookup
                if extracted_years:
                    ann = prof_30y.get("annual_returns", {})
                    yr_bits = []
                    for yr in extracted_years:
                        yr_s = str(yr)
                        if yr_s in ann:
                            yd = ann[yr_s]
                            asset_struct["requested_years"][yr_s] = yd
                            yr_bits.append(
                                f"{yr_s}: Return {yd.get('return_pct')}% (MaxDD {yd.get('max_drawdown_pct')}%, "
                                f"Close {yd.get('start_close')}→{yd.get('end_close')}, High {yd.get('high')}/Low {yd.get('low')})"
                            )
                    if yr_bits:
                        sec_lines.append("  • **Requested Years Performance**: " + " | ".join(yr_bits))

                sources_cited.append(f"DuckDB: 30Y Candle Knowledge Index ({name})")

            structured_assets.append(asset_struct)
            context_sections.append("\n".join(sec_lines))

        # 3. Cross-Asset Correlation Matrix (when comparing multiple assets or diversification/hedging asked)
        matched_correlations: List[Dict[str, Any]] = []
        wants_corr = (
            len(target_assets) >= 2
            and (
                intent in ("QUANT_RISK", "HISTORICAL_PERFORMANCE", "HISTORICAL_COMPARE")
                or any(w in raw_query.lower() for w in ("correlat", "hedge", "hedging", "diversif", "safe haven", "vs", "versus", "compare"))
            )
        )
        if wants_corr and corr_kb:
            corr_lines = ["### 🔗 Historical Cross-Asset Daily Return Correlations (30Y DB Overlap)"]
            for i in range(len(target_assets)):
                for j in range(i + 1, len(target_assets)):
                    a1, a2 = target_assets[i], target_assets[j]
                    val = corr_kb.get(a1, {}).get(a2)
                    if val is not None:
                        n1 = assets_kb.get(a1, {}).get("name", a1)
                        n2 = assets_kb.get(a2, {}).get("name", a2)
                        matched_correlations.append({"asset_a": n1, "asset_b": n2, "corr": val})
                        corr_lines.append(f"- **{n1} vs {n2}**: Pearson correlation = `{val:+.3f}`")
            if matched_correlations:
                context_sections.append("\n".join(corr_lines))
                sources_cited.append("DuckDB: Cross-Asset Correlation Matrix")

        # 4. Matched Historical Crises (from matched_events OR COVID/GFC default in compare/status)
        crisis_ids_to_show = list(matched_events)
        if not crisis_ids_to_show and intent in ("HISTORICAL_COMPARE", "MARKET_STATUS"):
            for default_eid in ("event_2020_covid_crash", "event_2008_gfc"):
                if default_eid in crises_kb:
                    crisis_ids_to_show.append(default_eid)

        matched_crises_data: List[Dict[str, Any]] = []
        if crisis_ids_to_show:
            for eid in crisis_ids_to_show[:3]:
                cr = crises_kb.get(eid)
                if not cr:
                    continue
                matched_crises_data.append(cr)
                c_lines = [
                    f"### 📉 Historical Crisis Impact: {cr['name']} ({cr['start_date']} to {cr['end_date']}, Severity: {cr['severity']})",
                    f"- {cr['description']}",
                ]
                impacts = cr.get("impacts", [])
                # Prioritize detected target assets first, plus top 3 worst & best resilient
                prioritized = [imp for imp in impacts if imp["asset_id"] in target_assets]
                for imp in impacts[:4]:
                    if imp not in prioritized:
                        prioritized.append(imp)
                for imp in prioritized[:6]:
                    c_lines.append(
                        f"- **{imp['asset_name']}**: Max Drawdown `{imp['max_drawdown_pct']}%`, "
                        f"Vol Spike `{imp['volatility_spike_ratio']}x`, "
                        f"Recovery `{imp['recovery_days']} days` | "
                        f"1Y Post-Trough Return `{imp['post_event_return_1y']}%`"
                    )
                context_sections.append("\n".join(c_lines))
                sources_cited.append(f"DuckDB: event_impact_metrics ({cr['name']})")

        # 5. ChromaDB Vector Search (Historical Events + 30Y Candle Vectors)
        event_hits = self.vector_store.search_events(raw_query, top_k=2)
        if event_hits:
            evt_text = "### 📚 Semantic Historical Event Matches [ChromaDB: Historical Events Archive]\n"
            for hit in event_hits:
                evt_text += f"- {hit['document']} (Relevance: {hit['relevance_score']:.2f})\n"
            context_sections.append(evt_text)
            sources_cited.append("ChromaDB: Historical Events Archive")

        candle_hits = self.vector_store.search_candle_knowledge(raw_query, top_k=2)
        if candle_hits:
            ck_text = "### 🧠 30Y Candle Knowledge Semantic Hits [ChromaDB: Candle Vectors]\n"
            for hit in candle_hits:
                ck_text += f"- {hit['document']} (Relevance: {hit['relevance_score']:.2f})\n"
            context_sections.append(ck_text)
            sources_cited.append("ChromaDB: 30Y Candle Knowledge Vectors")

        # 6. Trading & Finance Domain Concepts (KB)
        kb_matches = match_kb_topics(raw_query, top_k=3)
        if not kb_matches and intent == "TRADING_EDUCATION":
            kb_hits = self.vector_store.search_finance_kb(raw_query, top_k=2)
            if kb_hits:
                kb_matches = [
                    {"title": h["metadata"].get("title", "Trading Concept"), "category": h["metadata"].get("category", "Finance"), "content": h["document"]}
                    for h in kb_hits
                ]
        if kb_matches:
            kb_lines = ["### 📘 Trading & Finance Specialist Reference"]
            for doc in kb_matches:
                kb_lines.append(f"- **{doc['title']}**: {doc['content']}")
            context_sections.append("\n".join(kb_lines))
            sources_cited.append("FinSight Trading & Finance Knowledge Base")

        full_context_text = "\n\n".join(context_sections)

        # 7. Data-Driven Visual Chart PNG Generation (Comparison / Single Asset + RSI / Live Risk Scanner)
        chart_payload = self._maybe_build_chart(
            routed_query=routed_query,
            intent=intent,
            wants_chart=wants_chart,
            chart_horizon=chart_horizon,
            extracted_years=extracted_years,
            asks_all_markets=asks_all_markets,
            structured_assets=structured_assets,
            live_by_id=live_by_id,
            live_rankings=live_rankings,
        )
        if chart_payload:
            full_context_text += (
                f"\n\n### 📈 Generated Visual Chart\n- **{chart_payload['title']}**: {chart_payload['summary_text']}"
            )
            sources_cited.append("FinSight Chart Engine (PNG)")

        return {
            "context_text": full_context_text,
            "sources_cited": list(dict.fromkeys(sources_cited)),
            "routed_intent": intent,
            "structured_data": {
                "routed": routed_query,
                "db_summary": db_summary,
                "live_rankings": live_rankings,
                "assets": structured_assets,
                "correlations": matched_correlations,
                "crises": matched_crises_data,
                "kb_matches": kb_matches,
                "chart_payload": chart_payload,
            },
        }

    def _get_full_history_for_chart(
        self,
        asset_id: str,
        live_item: Optional[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Merge full DuckDB price history with any fresher live candle rows."""
        db_df = self._get_recent_prices(asset_id, limit=25000)
        live_df = pd.DataFrame()
        if live_item and live_item.get("snap"):
            mdf = live_item["snap"].get("merged_df")
            if mdf is not None and not mdf.empty:
                live_df = mdf.copy()

        frames = []
        for f in (db_df, live_df):
            if f is not None and not f.empty:
                tmp = f.copy()
                tmp["trade_date"] = pd.to_datetime(tmp["trade_date"]).dt.normalize()
                cols = [c for c in ("trade_date", "open", "high", "low", "close", "adj_close", "volume") if c in tmp.columns]
                frames.append(tmp[cols])
        if not frames:
            return pd.DataFrame()
        comb = pd.concat(frames, ignore_index=True)
        return comb.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    @staticmethod
    def _build_session_snapshot(
        daily_df: pd.DataFrame,
        intraday_df: pd.DataFrame,
        live_price: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Extract exact Today vs Yesterday Open/High/Low/Close & intraday checkpoints."""
        today_bar: Optional[Dict[str, Any]] = None
        yest_bar: Optional[Dict[str, Any]] = None
        checkpoints_txt = ""

        if intraday_df is not None and not intraday_df.empty and "trade_date" in intraday_df.columns:
            idf = intraday_df.copy()
            idf["trade_date"] = pd.to_datetime(idf["trade_date"])
            idf = idf[idf["close"] > 0].sort_values("trade_date")
            if not idf.empty:
                idf["_d"] = idf["trade_date"].dt.date
                ds = sorted(idf["_d"].unique())
                if len(ds) >= 2:
                    yd_df = idf[idf["_d"] == ds[-2]]
                    td_df = idf[idf["_d"] == ds[-1]]
                    if not td_df.empty and not yd_df.empty:
                        def _agg(sub: pd.DataFrame, override_c: Optional[float] = None) -> Dict[str, Any]:
                            c = float(override_c if override_c is not None else sub["close"].iloc[-1])
                            o = float(sub["open"].iloc[0]) if "open" in sub.columns and pd.notnull(sub["open"].iloc[0]) else float(sub["close"].iloc[0])
                            h = float(sub["high"].max()) if "high" in sub.columns and sub["high"].notna().any() else float(sub["close"].max())
                            l = float(sub["low"].min()) if "low" in sub.columns and sub["low"].notna().any() else float(sub["close"].min())
                            return {"date": str(sub["_d"].iloc[-1]), "open": o, "high": h, "low": l, "close": c}

                        today_bar = _agg(td_df, live_price)
                        yest_bar = _agg(yd_df, None)

                        step_t = max(1, len(td_df) // 5)
                        step_y = max(1, len(yd_df) // 5)
                        t_pts = ", ".join(
                            f"{r['trade_date'].strftime('%H:%M')}={float(r['close']):,.2f}"
                            for _, r in td_df.iloc[::step_t].iterrows()
                        )
                        y_pts = ", ".join(
                            f"{r['trade_date'].strftime('%H:%M')}={float(r['close']):,.2f}"
                            for _, r in yd_df.iloc[::step_y].iterrows()
                        )
                        checkpoints_txt = f"Today [{t_pts}] vs Yesterday [{y_pts}]"

        if today_bar is None and daily_df is not None and not daily_df.empty:
            ddf = daily_df.copy()
            ddf["trade_date"] = pd.to_datetime(ddf["trade_date"])
            ddf = ddf[ddf["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
            if len(ddf) >= 1:
                tr = ddf.iloc[-1]
                tc = float(live_price if live_price is not None else tr["close"])
                today_bar = {
                    "date": str(tr["trade_date"])[:10],
                    "open": float(tr["open"]) if pd.notnull(tr.get("open")) else tc,
                    "high": float(tr["high"]) if pd.notnull(tr.get("high")) else tc,
                    "low": float(tr["low"]) if pd.notnull(tr.get("low")) else tc,
                    "close": tc,
                }
            if len(ddf) >= 2:
                yr = ddf.iloc[-2]
                yc = float(yr["close"])
                yest_bar = {
                    "date": str(yr["trade_date"])[:10],
                    "open": float(yr["open"]) if pd.notnull(yr.get("open")) else yc,
                    "high": float(yr["high"]) if pd.notnull(yr.get("high")) else yc,
                    "low": float(yr["low"]) if pd.notnull(yr.get("low")) else yc,
                    "close": yc,
                }

        if not today_bar:
            return None

        shift_pts = (today_bar["close"] - yest_bar["close"]) if yest_bar else 0.0
        shift_pct = ((today_bar["close"] / yest_bar["close"] - 1.0) * 100.0) if (yest_bar and yest_bar["close"] > 0) else 0.0
        return {
            "today": today_bar,
            "yesterday": yest_bar,
            "shift_pts": round(float(shift_pts), 2),
            "shift_pct": round(float(shift_pct), 2),
            "intraday_checkpoints": checkpoints_txt,
        }

    def _maybe_build_chart(
        self,
        routed_query: Dict[str, Any],
        intent: str,
        wants_chart: bool,
        chart_horizon: Optional[str],
        extracted_years: List[int],
        asks_all_markets: bool,
        structured_assets: List[Dict[str, Any]],
        live_by_id: Dict[str, Dict[str, Any]],
        live_rankings: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        detected_assets = routed_query.get("detected_assets", [])
        is_compare = intent == "HISTORICAL_COMPARE" and len(detected_assets) >= 2
        if not wants_chart and not is_compare:
            return None

        # When user explicitly asked for general AI image generation (without financial chart focus),
        # let Gemini generate the image online first; GeminiClient falls back to a quantitative chart if offline.
        if routed_query.get("wants_image_gen") and chart_horizon != "INTRADAY_COMPARE":
            return None

        try:
            if (asks_all_markets or (not detected_assets and not routed_query.get("category_filter"))) and live_rankings:
                return generate_risk_scanner_chart_png(live_rankings)

            if len(structured_assets) >= 2:
                series = []
                for a in structured_assets[:4]:
                    aid = a["asset_id"]
                    df_full = self._get_full_history_for_chart(aid, live_by_id.get(aid))
                    if not df_full.empty:
                        series.append({"asset_id": aid, "name": a["name"], "df": df_full})
                if len(series) >= 2:
                    return generate_comparison_chart_png(
                        series,
                        horizon=chart_horizon,
                        extracted_years=extracted_years,
                    )

            if structured_assets:
                a = structured_assets[0]
                aid = a["asset_id"]
                live_item = live_by_id.get(aid)
                df_full = self._get_full_history_for_chart(aid, live_item)
                intraday_df = (live_item.get("snap") or {}).get("intraday_5d_df", pd.DataFrame()) if live_item else pd.DataFrame()

                if chart_horizon == "INTRADAY_COMPARE":
                    return generate_intraday_session_comparison_png(
                        asset_id=aid,
                        asset_name=a["name"],
                        currency=a.get("currency", "USD"),
                        intraday_df=intraday_df,
                        daily_df=df_full,
                        live_info=a.get("live"),
                    )

                if not df_full.empty:
                    mo = a.get("monthly_fo_outlook")
                    wants_monthly = bool(routed_query.get("wants_monthly_outlook"))
                    if (
                        wants_monthly
                        or (intent == "PREDICTION_SCENARIO" and not extracted_years and chart_horizon is None)
                    ) and mo and mo.get("eligible"):
                        return generate_three_month_forecast_chart_png(
                            asset_name=a["name"],
                            asset_id=aid,
                            currency=a.get("currency", "USD"),
                            df=df_full,
                            outlook=mo,
                            live_info=a.get("live"),
                        )
                    return generate_single_asset_chart_png(
                        asset_id=aid,
                        asset_name=a["name"],
                        currency=a.get("currency", "USD"),
                        df=df_full,
                        horizon=chart_horizon,
                        extracted_years=extracted_years,
                        live_info=a.get("live"),
                    )
        except Exception:
            return None
        return None
