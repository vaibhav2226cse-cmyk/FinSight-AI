"""
AI Copilot Gemini Client and 30-Year Quant Analytical Synthesis.

Interfaces with Gemini via google-genai SDK when GEMINI_API_KEY is configured,
with rich domain-specialized offline trading & market synthesis when running locally
without an external LLM key.
"""

from typing import Dict, Any, List, Optional
import json
import os
import re
import logging
from google import genai
from google.genai import types

from services.copilot_service.rag.chart_generator import (
    generate_risk_scanner_chart_png,
    render_declarative_chart_png,
)

logger = logging.getLogger("finsight.copilot")

TRADING_FINANCE_SYSTEM_PROMPT = """You are FinSight AI — an institutional-grade financial, trading, and markets AI assistant built on:
- 30+ years of verified DuckDB daily OHLCV candles across 20 global Stock Indexes, Commodities, and Cryptocurrencies,
- Pre-trained 5-horizon ML models (Bi-LSTM Trend, GMM Regime, Isolation Forest Anomaly, XGBoost Crisis Impact),
- Live Page 1 Critical Risk scoring (0% = Best Opportunity / Lowest Risk -> 100% = Highest Danger) and intraday session bars.

COMMUNICATION STYLE (ChatGPT / Gemini / Claude Standard):
1. NATURAL CONVERSATIONAL FLOW: Answer like an intelligent, fluent human-facing AI assistant — direct, clear, helpful, and natural. NEVER force rigid boilerplate headers like 'Market Intelligence' or 'Key Technical Takeaways' on every reply. Adapt your layout cleanly to what the user asked (short direct prose for simple questions, crisp markdown tables for day-over-day or multi-asset comparisons, step-by-step teaching for concepts, deep synthesis for macro/strategy).
2. STRICT DATA FIDELITY: When citing prices, Today vs. Yesterday Open/High/Low/Close/Intraday checkpoints, returns, RSI/MACD/Supertrend levels, Critical %, or ML probabilities from the verified context below, state the EXACT numbers provided. Never say 'Est. Close' or guess '~' numbers when exact OHLCV values are provided in context.
3. CRITICAL RISK SCALE & TRANSPARENCY:
   - 0–24%: STRONG INVEST | 25–39%: INVEST | 40–59%: WAIT / HOLD | 60–74%: DO NOT INVEST | 75–100%: STAY AWAY.
   - Frame probabilities honestly — highlight Support/Supertrend stops, drawdowns, and risk management rather than guaranteeing gains.
4. 3-MONTH F&O OUTLOOK POLICY: For eligible Buy/Hold non-crypto assets (Critical Risk <= 59%) when 1M/2M/3M data is present, explain which expiry window (1M Near, 2M Next, 3M Far) has the strongest modeled setup. Never invent 3M long F&O forecasts for Cryptocurrencies or High-Risk (> 59%) Withdraw markets.
5. LIVE CONTEXT & VISUAL CHARTS:
   - You have access to web/search context (when enabled) plus the verified local DB/live context below — blend real-world news/catalysts seamlessly with FinSight's quantitative metrics.
   - If a verified chart PNG is already attached in context, refer to it naturally (it renders directly below your response — never say 'displayed above' and never say you cannot create charts/images).
   - ONLY if the user explicitly asks for a custom comparison/bar/scatter/line chart AND no pre-built chart is attached yet, you may append ONE fenced ```chart_spec``` JSON block at the end:
     {"chart_type": "grouped_bar|bar|line|scatter", "title": "...", "subtitle": "...", "y_label": "...", "x": ["..."], "series": [{"name": "...", "values": [1.2, 3.4]}]}
     using strictly verified numbers from context.
"""

# Backwards-compatible alias
FINANCIAL_SYSTEM_PROMPT = TRADING_FINANCE_SYSTEM_PROMPT

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
FALLBACK_GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-flash-latest",
)
IMAGE_GEN_MODELS = (
    "gemini-2.5-flash-image",
    "gemini-2.0-flash-preview-image-generation",
)
IMAGEN_MODELS = ("imagen-3.0-generate-002",)


class GeminiCopilotClient:
    """
    RAG-powered conversational trading & finance chatbot using Gemini when configured,
    with intelligent question-aware local quantitative synthesis offline.
    """

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.client = None
        self.last_error: Optional[str] = None
        self._dead_models: set = set()

        if self.api_key and self.api_key != "your_gemini_api_key_here":
            try:
                self.client = genai.Client(api_key=self.api_key)
                logger.info(f"Initialized Gemini Client with model: {self.model_name}")
            except Exception as e:
                logger.warning(f"Could not initialize Gemini Client: {e}")
                self.last_error = str(e)
                self.client = None

    @property
    def is_gemini_online(self) -> bool:
        return self.client is not None

    def _candidate_models(self) -> List[str]:
        ordered = [self.model_name, DEFAULT_GEMINI_MODEL, *FALLBACK_GEMINI_MODELS]
        seen = set()
        candidates: List[str] = []
        for m in ordered:
            if m and m not in seen and m not in self._dead_models:
                seen.add(m)
                candidates.append(m)
        return candidates

    def generate_response(
        self,
        user_query: str,
        context_payload: Dict[str, Any],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Generates a grounded, trader-focused analysis using Gemini or local quantitative synthesis.
        """
        context_text = context_payload.get("context_text", "")
        sources = context_payload.get("sources_cited", [])
        intent = context_payload.get("routed_intent", "MARKET_STATUS")
        structured = context_payload.get("structured_data", {})

        if intent == "OFF_TOPIC":
            return {
                "answer": (
                    "I am specialized specifically in **trading, finance, financial markets, and the 30-year candle database** "
                    "across your 21 tracked Indexes, Commodities, and Cryptocurrencies.\n\n"
                    "Try asking me things like:\n"
                    "- *Which market has the best AI opportunity (lowest Critical %) right now?*\n"
                    "- *How did Nifty 50 or S&P 500 perform over the past 20–30 years or during 2008 / 2020?*\n"
                    "- *When RSI drops below 30 in Bitcoin or Gold, what is the historical bounce rate?*\n"
                    "- *Explain how to set stop-losses using Supertrend and position sizing.*"
                ),
                "sources_cited": [],
                "model_used": "FinSight-Domain-Guardrail",
                "mode": "DOMAIN_GUARDRAIL",
            }

        routed = structured.get("routed", {})
        concise_requested = bool(routed.get("concise_requested"))
        format_hint = ""
        if intent == "GREETING":
            format_hint = (
                "\n[STYLE INSTRUCTION: This is a greeting/general opener. Reply warmly and concisely "
                "in 2-4 natural sentences without dumping market tables unless asked.]"
            )
        elif concise_requested:
            format_hint = (
                "\n[STYLE INSTRUCTION: The user explicitly asked for a very short / single-line reply. "
                "Answer directly in 1 crisp sentence with the exact key figures — NO bullet lists or headings.]"
            )

        chart_payload = dict(structured.get("chart_payload") or {})
        ai_image_used = False

        # Handle general AI image generation requests via native Gemini Image/Imagen models when online
        if routed.get("wants_image_gen") and not chart_payload.get("bytes") and self.client:
            img_res = self._try_generate_ai_image(user_query)
            if img_res and img_res.get("bytes"):
                chart_payload = img_res
                ai_image_used = True

        chart_hint = ""
        if chart_payload.get("bytes"):
            if ai_image_used:
                chart_hint = (
                    f"\n[AI IMAGE GENERATED: A visual image ('{chart_payload.get('title', 'Generated Visual')}') "
                    "is rendered directly below your reply. Acknowledge it naturally and NEVER say you cannot generate images.]"
                )
            else:
                chart_hint = (
                    f"\n[VERIFIED DATA CHART ATTACHED: '{chart_payload.get('title', 'Market Chart')}' "
                    f"({chart_payload.get('summary_text', '')}) renders directly BELOW your response in the chat card. "
                    "Reference its exact verified values naturally — NEVER claim 'displayed above' or that you cannot generate charts/images.]"
                )
        elif routed.get("wants_chart") and not ai_image_used:
            chart_hint = (
                "\n[CUSTOM CHART OPTION: If a chart improves this answer, you may emit one fenced "
                "```chart_spec``` JSON block using verified numbers from context.]"
            )

        current_turn_prompt = (
            f"USER QUESTION: {user_query}\n\n"
            f"=== VERIFIED DATA CONTEXT (30Y DUCKDB, LIVE SESSION OHLCV, CRITICAL RISK & ML) ===\n"
            f"{context_text}\n"
            f"===================================================================================\n\n"
            f"Respond naturally, directly, and accurately like a world-class AI assistant."
            f"{format_hint}{chart_hint}"
        )

        # Build true multi-turn conversation payload when history exists; fallback cleanly to string for single turn
        contents_payload: Any = current_turn_prompt
        if chat_history:
            turns: List[Any] = []
            for m in [x for x in chat_history[-6:] if x.get("role") in ("user", "assistant")]:
                role_val = "user" if m["role"] == "user" else "model"
                txt = (m.get("content") or "").strip()
                if len(txt) > 900:
                    txt = txt[:900] + "..."
                if txt:
                    turns.append(types.Content(role=role_val, parts=[types.Part.from_text(text=txt)]))
            turns.append(types.Content(role="user", parts=[types.Part.from_text(text=current_turn_prompt)]))
            contents_payload = turns

        use_search_grounding = (
            intent not in ("GREETING", "OFF_TOPIC")
            and not concise_requested
            and not ai_image_used
        )

        fallback_reason: Optional[str] = None
        if self.client:
            for candidate_model in self._candidate_models():
                for try_search in ([True, False] if use_search_grounding else [False]):
                    try:
                        cfg_kwargs: Dict[str, Any] = {
                            "system_instruction": TRADING_FINANCE_SYSTEM_PROMPT,
                            "temperature": 0.35,
                        }
                        if try_search:
                            cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

                        response = self.client.models.generate_content(
                            model=candidate_model,
                            contents=contents_payload,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                        answer_text = (response.text or "").strip()
                        if answer_text:
                            if not chart_payload.get("bytes"):
                                answer_text, custom_chart = self._extract_and_render_chart_spec(answer_text)
                                if custom_chart:
                                    chart_payload = custom_chart
                            out_sources = list(sources)
                            if try_search:
                                out_sources.append("Google Search Grounding")
                            self.model_name = candidate_model
                            self.last_error = None
                            return {
                                "answer": answer_text,
                                "sources_cited": list(dict.fromkeys(out_sources)),
                                "model_used": candidate_model,
                                "mode": "GEMINI_ONLINE",
                                "fallback_reason": None,
                                "chart_bytes": chart_payload.get("bytes"),
                                "chart_title": chart_payload.get("title"),
                                "chart_filename": chart_payload.get("filename"),
                            }
                    except Exception as e:
                        err_str = str(e)
                        # If Google Search tool rejected on this model/mock, retry immediately without tools
                        if try_search and not any(tok in err_str for tok in ("401", "403", "404", "NOT_FOUND", "API_KEY_INVALID", "PERMISSION_DENIED")):
                            logger.debug(f"Retrying {candidate_model} without Google Search tool: {e}")
                            continue
                        if "404" in err_str or "NOT_FOUND" in err_str:
                            self._dead_models.add(candidate_model)
                        fallback_reason = err_str
                        self.last_error = err_str
                        logger.warning(f"Gemini API call failed on {candidate_model}: {e}")
                        if any(tok in err_str for tok in ("401", "403", "API_KEY_INVALID", "PERMISSION_DENIED")):
                            break
                if fallback_reason and any(tok in fallback_reason for tok in ("401", "403", "API_KEY_INVALID", "PERMISSION_DENIED")):
                    break

        # If general image prompt fell back offline and no chart was pre-built, render live scanner chart cleanly
        if (routed.get("wants_image_gen") or routed.get("wants_chart")) and not chart_payload.get("bytes"):
            live_rankings = structured.get("live_rankings") or []
            if live_rankings:
                scanner = generate_risk_scanner_chart_png(live_rankings)
                if scanner:
                    structured = {**structured, "chart_payload": scanner}

        return self._local_trading_synthesis(
            user_query,
            context_text,
            sources,
            intent,
            structured,
            fallback_reason=fallback_reason,
        )

    def _try_generate_ai_image(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Attempt real AI image generation via Gemini image/Imagen models; return None smoothly if unavailable."""
        if not self.client:
            return None

        for img_model in IMAGE_GEN_MODELS:
            if img_model in self._dead_models:
                continue
            try:
                resp = self.client.models.generate_content(
                    model=img_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
                )
                for cand in getattr(resp, "candidates", None) or []:
                    content = getattr(cand, "content", None)
                    for part in getattr(content, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        data = getattr(inline, "data", None) if inline else None
                        if isinstance(data, (bytes, bytearray)) and len(data) > 100:
                            return {
                                "bytes": bytes(data),
                                "title": f"AI Generated Visual ({img_model})",
                                "filename": "finsight_ai_image.png",
                                "summary_text": prompt[:120],
                            }
            except Exception as e:
                err_s = str(e)
                if "404" in err_s or "NOT_FOUND" in err_s:
                    self._dead_models.add(img_model)
                logger.debug(f"Image generation via {img_model} skipped: {e}")
                if any(tok in err_s for tok in ("401", "403", "API_KEY_INVALID", "PERMISSION_DENIED")):
                    return None

        for im_model in IMAGEN_MODELS:
            if im_model in self._dead_models:
                continue
            try:
                resp = self.client.models.generate_images(
                    model=im_model,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(number_of_images=1, output_mime_type="image/png"),
                )
                imgs = getattr(resp, "generated_images", None) or []
                if imgs:
                    img_obj = getattr(imgs[0], "image", None)
                    img_bytes = getattr(img_obj, "image_bytes", None)
                    if isinstance(img_bytes, (bytes, bytearray)) and len(img_bytes) > 100:
                        return {
                            "bytes": bytes(img_bytes),
                            "title": f"AI Generated Image ({im_model})",
                            "filename": "finsight_ai_image.png",
                            "summary_text": prompt[:120],
                        }
            except Exception as e:
                err_s = str(e)
                if "404" in err_s or "NOT_FOUND" in err_s:
                    self._dead_models.add(im_model)
                logger.debug(f"Imagen generation via {im_model} skipped: {e}")
                if any(tok in err_s for tok in ("401", "403", "API_KEY_INVALID", "PERMISSION_DENIED")):
                    return None
        return None

    @staticmethod
    def _extract_and_render_chart_spec(text: str) -> tuple[str, Optional[Dict[str, Any]]]:
        """Parse an optional ```chart_spec``` JSON block emitted by Gemini and render it to PNG."""
        match = re.search(r"```chart_spec\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if not match:
            return text, None
        cleaned_text = (text[:match.start()] + text[match.end():]).strip()
        try:
            spec = json.loads(match.group(1))
            rendered = render_declarative_chart_png(spec)
            return cleaned_text, rendered
        except Exception:
            return cleaned_text, None

    def _local_trading_synthesis(
        self,
        query: str,
        context: str,
        sources: List[str],
        intent: str,
        structured: Dict[str, Any],
        fallback_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Question-aware local quantitative synthesis powered directly by the 30-year DuckDB
        candle index, live Critical % scorer, ML models, and curated trading knowledge base.
        """
        assets = structured.get("assets", [])
        live_rankings = structured.get("live_rankings", [])
        crises = structured.get("crises", [])
        correlations = structured.get("correlations", [])
        kb_matches = structured.get("kb_matches", [])
        routed = structured.get("routed", {})
        extracted_years = routed.get("extracted_years", [])
        concise_requested = bool(routed.get("concise_requested"))
        db_summary = structured.get("db_summary", {})

        chart_payload = structured.get("chart_payload") or {}
        chart_extras = {
            "chart_bytes": chart_payload.get("bytes"),
            "chart_title": chart_payload.get("title"),
            "chart_filename": chart_payload.get("filename"),
        }

        lines: List[str] = []

        # 0. Casual greetings / conversational openers (no data dump)
        if intent == "GREETING":
            total_bars = db_summary.get("total_candle_bars", 0)
            assets_cnt = sum(1 for k in structured.get("db_summary", {}) if False) or db_summary.get("assets_with_history", 20)
            if chart_payload.get("bytes"):
                lines.append(
                    f"Yes! I generate data-backed **PNG chart images** directly from your **{total_bars:,} historical candle bars** "
                    "and live prices — including side-by-side market comparisons, Price + Moving Average + RSI charts, and live Critical Risk bars."
                )
                lines.append(
                    f"Here is a sample chart (**{chart_payload.get('title', 'Market Chart')}**). Ask for any comparison or market chart (e.g., *\"Plot Bitcoin 1Y chart with RSI\"* or *\"Compare Nifty 50 vs S&P 500 chart\"*)."
                )
            else:
                lines.append(
                    f"Hi! I'm **FinSight AI**, your trading & market intelligence assistant covering "
                    f"**{assets_cnt} global markets** and **{total_bars:,} daily candles** of market history."
                )
                lines.append(
                    "Ask me anything in plain language — for example: *\"Give me a chart comparing Sensex and Nifty\"*, "
                    "*\"Should I invest in Nifty 50 right now?\"*, *\"Compare Gold vs S&P 500 in 2020\"*, or *\"Explain RSI and stop-loss\"*."
                )
            return {
                "answer": "\n\n".join(lines),
                "sources_cited": sources,
                "model_used": "FinSight-30Y-Quant-Analyst-v3",
                "mode": "LOCAL_SYNTHESIS",
                "fallback_reason": fallback_reason,
                **chart_extras,
            }

        # 0b. Explicit single-line / concise reply request
        if concise_requested and (assets or live_rankings):
            concise_lines = self._format_concise_answer(intent, assets, live_rankings, crises, kb_matches, extracted_years)
            if concise_lines:
                return {
                    "answer": "\n".join(concise_lines),
                    "sources_cited": sources,
                    "model_used": "FinSight-30Y-Quant-Analyst-v3",
                    "mode": "LOCAL_SYNTHESIS",
                    "fallback_reason": fallback_reason,
                    **chart_extras,
                }

        # 1. Investment Decision / Global Ranking Questions
        if intent == "INVESTMENT_DECISION":
            if live_rankings and (routed.get("asks_all_markets") or not routed.get("detected_assets")):
                invest_picks = [r for r in live_rankings if (r.get("critical_pct") or 100) <= 39.0]
                lines.append("### 🎯 AI Market Opportunity Rankings Right Now")
                lines.append("*(Critical Risk: **0%** = Highest Profit Opportunity → **100%** = Highest Loss Risk)*\n")
                if invest_picks:
                    lines.append("**Favorable Buy / Invest Opportunities (`Critical % <= 39%`):**")
                    for r in invest_picks[:5]:
                        fo_tag = f" | Best F&O: **{r['best_fo_window']}**" if r.get("best_fo_window") else ""
                        lines.append(
                            f"- **{r['name']}** ({r['category']}): **{r['critical_pct']:.0f}% Risk → {r['action']}** | "
                            f"Price `{r['price']:,.2f} {r['currency']}` ({r['change_pct']:+.2f}%){fo_tag} — {r['summary_line']}"
                        )
                else:
                    lines.append("**Top Lowest-Risk Markets (Wait / Watch List — Best Relative Setups):**")
                    for r in live_rankings[:5]:
                        lines.append(
                            f"- **{r['name']}** ({r['category']}): **{r['critical_pct']:.0f}% Risk → {r['action']}** | "
                            f"Price `{r['price']:,.2f} {r['currency']}` — {r['summary_line']}"
                        )
                lines.append("")
                risky = sorted(live_rankings, key=lambda r: r.get("critical_pct") or 0, reverse=True)[:3]
                lines.append("**Highest Risk Markets to Avoid Right Now:**")
                for r in risky:
                    lines.append(f"- **{r['name']}**: **{r['critical_pct']:.0f}% Risk → {r['action']}** — {r['summary_line']}")
                lines.append("")

            if routed.get("detected_assets") or not live_rankings:
                for a in assets:
                    lines.extend(self._format_asset_decision_block(a))

        # 2. Trading / Finance Education Questions
        elif intent == "TRADING_EDUCATION":
            if kb_matches:
                lines.append(f"### 📘 Trading & Finance Guide: {kb_matches[0]['title']}")
                for doc in kb_matches:
                    lines.append(f"\n**{doc['title']}** *({doc['category']})*")
                    lines.append(doc["content"])
                lines.append("")
            if routed.get("detected_assets"):
                lines.append("### 📊 Live & 30-Year Example From Your Tracked Markets")
                for a in assets[:2]:
                    lines.extend(self._format_asset_quick_metrics(a))

        # 3. Historical Performance (30-year DB, CAGR, Years, Seasonality, RSI Backtests)
        elif intent == "HISTORICAL_PERFORMANCE":
            lines.append("### 📈 30-Year Historical Candle Bar Analysis (DuckDB Archive)")
            for a in assets:
                lines.extend(self._format_asset_30y_block(a, extracted_years))

        # 4. Historical Crises Comparison
        elif intent == "HISTORICAL_COMPARE":
            lines.append("### 📉 Historical Crisis & Market Shock Comparison")
            if crises:
                for cr in crises:
                    lines.append(
                        f"**{cr['name']}** (`{cr['start_date']}` to `{cr['end_date']}`, Severity: **{cr['severity']}**)"
                    )
                    lines.append(f"*{cr['description']}*")
                    for imp in cr.get("impacts", [])[:6]:
                        rec = f"{imp['recovery_days']} days" if imp.get("recovery_days") is not None else "Not recovered within window"
                        p1y = f"{imp['post_event_return_1y']:+.1f}%" if imp.get("post_event_return_1y") is not None else "N/A"
                        lines.append(
                            f"- **{imp['asset_name']}**: Max Drop `{imp['max_drawdown_pct']}%` | "
                            f"Vol Spike `{imp['volatility_spike_ratio']}x` | Recovery `{rec}` | 1Y Post-Trough `{p1y}`"
                        )
                    lines.append("")
            if assets:
                lines.append("### 📊 Current vs Historical Context")
                for a in assets[:2]:
                    lines.extend(self._format_asset_quick_metrics(a))

        # 5. ML Prediction / Forecast / Scenario
        elif intent == "PREDICTION_SCENARIO":
            lines.append("### 🔮 AI Forecast & Market Regime Analysis (Trained on Multi-Decade Candles)")
            for a in assets:
                lines.extend(self._format_asset_ml_block(a))

        # 6. Quantitative Risk / Technical Indicators / Correlation
        elif intent == "QUANT_RISK":
            lines.append("### 🛡️ Quantitative Risk, Technical Indicators & Correlation Breakdown")
            for a in assets:
                lines.extend(self._format_asset_risk_tech_block(a))
            if correlations:
                lines.append("**Historical Cross-Asset Return Correlations (30Y Overlap):**")
                for c in correlations:
                    rel = "diversifying / low correlation" if abs(c["corr"]) < 0.25 else ("moderate co-movement" if c["corr"] > 0 else "negative hedge tendency")
                    lines.append(f"- **{c['asset_a']} vs {c['asset_b']}**: `{c['corr']:+.3f}` ({rel})")
                lines.append("")

        # 7. General / Live Market Status (Default)
        else:
            if routed.get("chart_horizon") == "INTRADAY_COMPARE" and assets:
                lines.append("### 📊 Today vs. Yesterday Session Comparison")
                for a in assets:
                    sess = a.get("sessions")
                    if sess and sess.get("yesterday"):
                        td, yd = sess["today"], sess["yesterday"]
                        lines.append(f"**{a['name']}** (`{a['currency']}`)")
                        lines.append("| Metric | Yesterday ({yd_d}) | Today ({td_d}) | Shift |".format(yd_d=yd["date"], td_d=td["date"]))
                        lines.append("| :--- | ---: | ---: | ---: |")
                        lines.append(f"| Open | `{yd['open']:,.2f}` | `{td['open']:,.2f}` | `{td['open'] - yd['open']:+,.2f}` |")
                        lines.append(f"| Intraday High | `{yd['high']:,.2f}` | `{td['high']:,.2f}` | `{td['high'] - yd['high']:+,.2f}` |")
                        lines.append(f"| Intraday Low | `{yd['low']:,.2f}` | `{td['low']:,.2f}` | `{td['low'] - yd['low']:+,.2f}` |")
                        lines.append(f"| Close / Latest | `{yd['close']:,.2f}` | `{td['close']:,.2f}` | `{sess['shift_pts']:+,.2f} ({sess['shift_pct']:+.2f}%)` |")
                        lines.append("")
                    lines.extend(self._format_asset_quick_metrics(a))
            else:
                lines.append("### 📊 Market Intelligence & 30-Year Quantitative Snapshot")
                for a in assets:
                    lines.extend(self._format_asset_quick_metrics(a))
            if crises:
                cr = crises[0]
                lines.append(f"**Reference Stress Event — {cr['name']} ({cr['start_date']}):**")
                for imp in cr.get("impacts", [])[:3]:
                    lines.append(
                        f"- {imp['asset_name']}: Max Drawdown `{imp['max_drawdown_pct']}%`, Recovery `{imp['recovery_days']} days`"
                    )
                lines.append("")
            if kb_matches:
                lines.append(f"**Related Strategy Note ({kb_matches[0]['title']}):** {kb_matches[0]['content']}\n")

        # Fallback if nothing structured matched (e.g., general finance chat like "what can you do?")
        if not lines:
            lines.append("### 🤖 FinSight AI — Your 30-Year Market & Trading Assistant")
            lines.append(
                "I am trained on **164,000+ daily candle bars (1950–2026)** across **21 global Stock Indexes, Commodities, and Cryptocurrencies**, "
                "combined with your pre-trained **LSTM, GMM Regime, Isolation Forest**, and **Live Critical Percentage** models."
            )
            lines.append(
                "\nAsk me about **specific markets** (Nifty 50, S&P 500, Bitcoin, Gold, Crude Oil, etc.), "
                "**live Buy/Wait/Avoid suggestions**, **past years or crashes (2008, 2020, 2022)**, "
                "**RSI/MACD/Supertrend signal win rates**, or **general trading & risk management concepts**."
            )

        if fallback_reason:
            short_reason = fallback_reason.split("\n")[0][:120]
            lines.append(
                f"\n---\n*Mode: **Local 30Y Quant Fallback** (Gemini API unavailable: `{short_reason}`).*"
            )
        else:
            lines.append(
                "\n---\n"
                "*Mode: **Local 30Y Quant Engine** (deterministic database + ML synthesis). "
                "Add `GEMINI_API_KEY` in `.env` to unlock full conversational Gemini AI reasoning on top of the 30-year DB.*"
            )

        return {
            "answer": "\n".join(lines),
            "sources_cited": sources,
            "model_used": "FinSight-30Y-Quant-Analyst-v3",
            "mode": "LOCAL_SYNTHESIS",
            "fallback_reason": fallback_reason,
            **chart_extras,
        }

    @staticmethod
    def _format_concise_answer(
        intent: str,
        assets: List[Dict[str, Any]],
        live_rankings: List[Dict[str, Any]],
        crises: List[Dict[str, Any]],
        kb_matches: List[Dict[str, Any]],
        extracted_years: List[int],
    ) -> List[str]:
        """Produce a crisp 1-line-per-point answer when the user explicitly requests brevity."""
        if intent == "TRADING_EDUCATION" and kb_matches:
            first_line = kb_matches[0]["content"].splitlines()[0]
            return [f"**{kb_matches[0]['title']}:** {first_line}"]

        if intent == "INVESTMENT_DECISION" and not assets and live_rankings:
            top = live_rankings[0]
            return [
                f"Best current setup: **{top['name']}** (**{top['critical_pct']:.0f}% Risk → {top['action']}** at `{top['price']:,.2f} {top['currency']}`, {top['summary_line']})."
            ]

        out: List[str] = []
        for a in assets[:2]:
            live = a.get("live")
            tech = a.get("technicals")
            ml = a.get("ml")
            p30 = a.get("profile_30y", {})
            bits: List[str] = []
            if live:
                bits.append(f"**{live['action']}** (Critical Risk **{live['critical_pct']:.0f}%**, `{live['price']:,.2f} {a['currency']}`)")
            elif tech:
                bits.append(f"Close `{tech['latest_close']:,.2f}` (`{tech['latest_date']}`)")
            if tech:
                bits.append(f"RSI `{tech['rsi_14']}`, Supertrend `{tech['supertrend_dir']}`")
            if ml and ml.get("trend_forecast"):
                bits.append(f"5D Up `{ml['trend_forecast']['horizon_5d']['prob_up']:.0%}`")
            mo = a.get("monthly_fo_outlook")
            if mo and mo.get("eligible") and mo.get("months"):
                bm = int(mo.get("best_month", 0) or 0)
                if bm > 0:
                    best_m = next((m for m in mo["months"] if int(m["month"]) == bm), None)
                    p_str = f" ({best_m['prob_up_pct']:.0f}% up, {best_m['cum_return_pct']:+.1f}%)" if best_m else ""
                    bits.append(f"Best F&O: **{mo.get('best_window_label')}**{p_str}")
            if extracted_years and a.get("requested_years"):
                yr_txt = ", ".join(
                    f"{yr}: `{d.get('return_pct')}%`" for yr, d in sorted(a["requested_years"].items())
                )
                bits.append(yr_txt)
            elif p30 and not live:
                bits.append(f"CAGR `{p30.get('cagr_pct')}%`")
            if bits:
                out.append(f"**{a['name']}:** " + " | ".join(bits) + ".")
        if not out and crises:
            cr = crises[0]
            out.append(f"**{cr['name']} ({cr['start_date']}):** {cr['description']}")
        return out[:2]

    # Backwards-compatible helper name
    def _local_institutional_synthesis(
        self, query: str, context: str, sources: List[str], intent: str,
        structured: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._local_trading_synthesis(query, context, sources, intent, structured or {})

    @staticmethod
    def _format_monthly_fo_lines(a: Dict[str, Any]) -> List[str]:
        """Format 1M / 2M / 3M F&O profit timing lines, strictly respecting Crypto/High-Risk exclusions."""
        mo = a.get("monthly_fo_outlook")
        cat = str(a.get("category", "")).upper()
        aid = str(a.get("asset_id", ""))
        live = a.get("live") or {}
        crit = live.get("critical_pct")
        cur = a.get("currency", "")

        if mo and mo.get("eligible") and mo.get("months"):
            best_lbl = mo.get("best_window_label", "WAIT / MIXED")
            lines = [f"- **📅 3-Month F&O Profit Outlook (Best Expiry Window: `{best_lbl}`)**:"]
            for m in mo["months"]:
                star = "⭐ " if m.get("is_best") else ""
                lines.append(
                    f"  - {star}**{m['label']}**: `{m['prob_up_pct']:.0f}%` upside odds | "
                    f"Est Move `{m['cum_return_pct']:+.1f}%` (Target `{m['target_price']:,.2f} {cur}`, "
                    f"Month Gain `{m['marginal_return_pct']:+.1f}%`, Typical Dip `~{m['typical_dip_pct']:.1f}%`)"
                )
            if mo.get("advice_line"):
                lines.append(f"  - *{mo['advice_line']}*")
            return lines

        if cat == "CRYPTO" or aid == "asset_indiavix":
            return [
                "- **📅 3-Month F&O Profit Outlook**: *Disabled for Cryptocurrencies/Volatility Index under FinSight rules — use Live Critical Risk & Technical levels only.*"
            ]
        if crit is not None and float(crit) > 59.0:
            return [
                f"- **📅 3-Month F&O Profit Outlook**: *Hidden because Critical Risk is **{float(crit):.0f}% (> 59%)** (`{live.get('action', 'DO NOT INVEST')}`) — prioritise capital protection/exit over 1M–3M long F&O positions.*"
            ]
        return []

    @staticmethod
    def _format_asset_decision_block(a: Dict[str, Any]) -> List[str]:
        out = [f"**{a['name']} ({a['category']})**"]
        live = a.get("live")
        tech = a.get("technicals")
        ml = a.get("ml")
        p30 = a.get("profile_30y", {})
        if live:
            out.append(
                f"- **Live Signal**: Critical Risk **{live['critical_pct']:.0f}% → {live['action']}** "
                f"| Price `{live['price']:,.2f} {a['currency']}` ({live['change_pct']:+.2f}%) — {live['summary_line']}"
            )
            for r in live.get("reasons", [])[:3]:
                out.append(f"  - {r}")
        if tech:
            st_txt = f"Supertrend Support/Stop: `{tech['supertrend_level']:,.2f}` ({tech['supertrend_dir']})" if tech.get("supertrend_level") else tech["supertrend_dir"]
            out.append(
                f"- **Key Demat Execution Levels**: {st_txt} | 20D Support: `{tech['support_20d']:,.2f}` | 20D Resistance: `{tech['resistance_20d']:,.2f}` | RSI(14): `{tech['rsi_14']}`"
            )
        if ml and ml.get("trend_forecast"):
            t1, t5 = ml["trend_forecast"]["horizon_1d"], ml["trend_forecast"]["horizon_5d"]
            out.append(
                f"- **AI Forecast**: Regime `{ml['regime']}` | 1D Up Odds `{t1['prob_up']:.1%}` | 5D Up Odds `{t5['prob_up']:.1%}`"
            )
        out.extend(GeminiCopilotClient._format_monthly_fo_lines(a))
        if p30:
            out.append(
                f"- **30Y Benchmark**: `{p30['bars']:,}` bars (`{p30['min_date']} → {p30['max_date']}`), "
                f"CAGR `{p30.get('cagr_pct')}%`, ATH `{p30.get('all_time_high')}` ({p30.get('pct_from_ath')}% off ATH)"
            )
        out.append("")
        return out

    @staticmethod
    def _format_asset_30y_block(a: Dict[str, Any], extracted_years: List[int]) -> List[str]:
        p30 = a.get("profile_30y", {})
        if not p30:
            return [f"**{a['name']}**: Limited historical daily candles in DB."]
        risk = p30.get("risk", {})
        bt = p30.get("signal_backtest", {})
        rsi_os = bt.get("rsi_oversold_lt30") or {}
        gc = bt.get("golden_cross_sma50_gt_sma200") or {}
        dc = bt.get("death_cross_sma50_lt_sma200") or {}
        by = p30.get("best_year") or {}
        wy = p30.get("worst_year") or {}
        seas = p30.get("monthly_seasonality", {})
        sorted_m = sorted(seas.items(), key=lambda x: x[1].get("avg_return_pct") or 0.0, reverse=True)

        out = [
            f"**{a['name']}** (`{p30['bars']:,}` candles from `{p30['min_date']}` to `{p30['max_date']}` — {p30['years_span']} yrs)",
            f"- **Long-Term Growth**: CAGR `{p30.get('cagr_pct')}%` | Total Return `{p30.get('total_return_pct')}%` | 1Y `{p30.get('return_1y_pct')}%` | 5Y `{p30.get('return_5y_pct')}%` | 10Y `{p30.get('return_10y_pct')}%`",
            f"- **All-Time Extremes**: ATH `{p30.get('all_time_high')}` (`{p30.get('ath_date')}`, currently `{p30.get('pct_from_ath')}%` off peak) | Worst Crash `{risk.get('max_drawdown_pct')}%` (`{risk.get('mdd_peak_date')}` → `{risk.get('mdd_trough_date')}`)",
            f"- **Best / Worst Calendar Years**: Best `{by.get('year')}` (`{by.get('return_pct')}%`) | Worst `{wy.get('year')}` (`{wy.get('return_pct')}%`)",
        ]
        if a.get("requested_years"):
            yr_strs = [
                f"**{yr}**: Return `{d.get('return_pct')}%` (Max DD `{d.get('max_drawdown_pct')}%`, Close `{d.get('start_close')}→{d.get('end_close')}`)"
                for yr, d in sorted(a["requested_years"].items())
            ]
            out.append("- **Specific Year(s) Requested**: " + " | ".join(yr_strs))
        if rsi_os and rsi_os.get("avg_fwd_21d_pct") is not None:
            out.append(
                f"- **Historical RSI < 30 Oversold Backtest**: `{rsi_os['signals_count']}` triggers → Avg 5D bounce `{rsi_os.get('avg_fwd_5d_pct'):+.2f}%` ({rsi_os.get('win_rate_5d_pct')}% wins), "
                f"21D avg `{rsi_os['avg_fwd_21d_pct']:+.2f}%` (**{rsi_os['win_rate_21d_pct']}% win rate**), 63D avg `{rsi_os.get('avg_fwd_63d_pct'):+.2f}%`"
            )
        if gc and dc:
            out.append(
                f"- **Trend Cross Backtest**: Golden Cross (`SMA50>200`, {gc.get('pct_of_history')}% of days) avg ann. return `{gc.get('annualized_return_pct')}%` vs Death Cross `{dc.get('annualized_return_pct')}%`"
            )
        if sorted_m:
            best_m = ", ".join(f"{m} (`{v['avg_return_pct']:+.2f}%`, {v['win_rate_pct']}% win)" for m, v in sorted_m[:3])
            worst_m = ", ".join(f"{m} (`{v['avg_return_pct']:+.2f}%`)" for m, v in sorted_m[-2:])
            out.append(f"- **Monthly Seasonality**: Historically strongest {best_m} | Weakest {worst_m}")
        out.append("")
        return out

    @staticmethod
    def _format_asset_ml_block(a: Dict[str, Any]) -> List[str]:
        ml = a.get("ml")
        live = a.get("live")
        tech = a.get("technicals")
        out = [f"**{a['name']}**"]
        if live:
            out.append(f"- **Live Critical Meter**: **{live['critical_pct']:.0f}% → {live['action']}** (`{live['price']:,.2f} {a['currency']}`)")
        if ml:
            out.append(f"- **Market Regime (GMM)**: `{ml['regime']}` | Anomaly Status: `{ml['anomaly_level']}` ({ml['anomaly_type']})")
            tf = ml.get("trend_forecast")
            if tf:
                t1, t5 = tf["horizon_1d"], tf["horizon_5d"]
                tf_txt = (
                    f"- **Bi-LSTM Model Forecast**: 1-Day **{t1['direction']}** (`{t1['prob_up']:.1%}` up prob, est `{t1['expected_return_pct']:+.2f}%`) | "
                    f"5-Day **{t5['direction']}** (`{t5['prob_up']:.1%}` up prob, est `{t5['expected_return_pct']:+.2f}%`)"
                )
                for h_days, h_lbl in ((21, "1M"), (42, "2M"), (63, "3M")):
                    hk = f"horizon_{h_days}d"
                    if hk in tf:
                        th = tf[hk]
                        tf_txt += f" | {h_lbl} `{th['prob_up']:.1%}` up (`{th['expected_return_pct']:+.2f}%`)"
                out.append(tf_txt)
        out.extend(GeminiCopilotClient._format_monthly_fo_lines(a))
        if tech:
            out.append(f"- **Key Technical Levels**: RSI `{tech['rsi_14']}` ({tech['rsi_label']}), Supertrend `{tech['supertrend_dir']}`, 20D Range `{tech['support_20d']:,.2f} – {tech['resistance_20d']:,.2f}`")
        out.append("")
        return out

    @staticmethod
    def _format_asset_risk_tech_block(a: Dict[str, Any]) -> List[str]:
        tech = a.get("technicals")
        r_recent = a.get("risk_recent")
        p30 = a.get("profile_30y", {})
        risk30 = p30.get("risk", {})
        out = [f"**{a['name']}**"]
        if tech:
            out.append(
                f"- **Live Technicals** (as of `{tech['latest_date']}`, close `{tech['latest_close']:,.2f}`): "
                f"RSI(14)=`{tech['rsi_14']}` ({tech['rsi_label']}), MACD=`{tech['macd_line']:.2f}` vs Signal=`{tech['macd_signal']:.2f}`, "
                f"Supertrend=`{tech['supertrend_dir']}`"
                + (f" (`{tech['supertrend_level']:,.2f}`)" if tech.get("supertrend_level") else "")
            )
        if r_recent:
            out.append(
                f"- **1-Year Tail Risk**: Daily VaR(95%)=`{r_recent['var_95']:.2f}%`, CVaR(95%)=`{r_recent['cvar_95']:.2f}%`, "
                f"1Y Max Drawdown=`{r_recent['max_drawdown_1y']:.2f}%`, 1Y Sharpe=`{r_recent['sharpe_1y']:.2f}`"
            )
        if risk30:
            out.append(
                f"- **Full-History Risk ({p30.get('years_span')}Y)**: All-Time Max Drawdown=`{risk30.get('max_drawdown_pct')}%`, "
                f"Sharpe=`{risk30.get('sharpe_ratio')}`, Sortino=`{risk30.get('sortino_ratio')}`, Daily VaR(95%)=`{risk30.get('var_95_daily_pct')}%`"
            )
        out.append("")
        return out

    @staticmethod
    def _format_asset_quick_metrics(a: Dict[str, Any]) -> List[str]:
        live = a.get("live")
        tech = a.get("technicals")
        ml = a.get("ml")
        p30 = a.get("profile_30y", {})
        out = [f"**{a['name']}**"]
        if live:
            out.append(
                f"- **Live**: `{live['price']:,.2f} {a['currency']}` ({live['change_pct']:+.2f}%) | "
                f"Critical Risk: **{live['critical_pct']:.0f}% → {live['action']}** ({live['summary_line']})"
            )
        elif tech:
            out.append(f"- **Latest DB Candle**: `{tech['latest_close']:,.2f}` (`{tech['latest_date']}`)")
        if tech:
            out.append(
                f"- **Technicals**: RSI `{tech['rsi_14']}` ({tech['rsi_label']}) | Supertrend `{tech['supertrend_dir']}` | "
                f"Support `{tech['support_20d']:,.2f}` / Resistance `{tech['resistance_20d']:,.2f}`"
            )
        if ml and ml.get("trend_forecast"):
            t5 = ml["trend_forecast"]["horizon_5d"]
            out.append(
                f"- **AI Engine**: Regime `{ml['regime']}` | 5D Up Odds `{t5['prob_up']:.1%}` | Anomaly `{ml['anomaly_level']}`"
            )
        sess = a.get("sessions")
        if sess and sess.get("yesterday"):
            td, yd = sess["today"], sess["yesterday"]
            out.append(
                f"- **Today ({td['date']}) vs Yesterday ({yd['date']})**: "
                f"Close `{td['close']:,.2f}` vs `{yd['close']:,.2f}` (`{sess['shift_pts']:+,.2f}` / `{sess['shift_pct']:+.2f}%`) | "
                f"Today Range `{td['low']:,.2f} – {td['high']:,.2f}`"
            )
        mo = a.get("monthly_fo_outlook")
        if mo and mo.get("eligible"):
            out.extend(GeminiCopilotClient._format_monthly_fo_lines(a))
        if p30:
            risk30 = p30.get("risk", {})
            out.append(
                f"- **30Y DB History ({p30['bars']:,} bars)**: CAGR `{p30.get('cagr_pct')}%`, 1Y `{p30.get('return_1y_pct')}%`, "
                f"5Y `{p30.get('return_5y_pct')}%`, Max Drawdown `{risk30.get('max_drawdown_pct')}%`"
            )
        out.append("")
        return out
