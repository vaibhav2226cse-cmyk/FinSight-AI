"""
Intelligent Query Router and Entity Extractor for Trading, Finance & Market Queries.
Classifies intent, detects tracked assets/categories/years/crises, and guards domain scope.
"""

from typing import Dict, Any, List
from difflib import get_close_matches
import re

from services.copilot_service.rag.finance_kb import is_clearly_off_topic


class QueryRouter:
    """
    Parses natural language trading and financial questions to extract intent,
    tracked markets, time horizons/years, historical crises, and optimal data sources.
    """

    INTENTS = {
        "MARKET_STATUS": [
            "what is happening", "why is", "market today", "current status",
            "market summary", "falling", "rising", "rally", "selloff", "crash",
            "live price", "today price", "how is ", "today vs yesterday",
            "today and yesterday", "yesterday vs today", "intraday", "yesterday",
        ],
        "INVESTMENT_DECISION": [
            "should i invest", "i should invest", "should we invest", "invest or not",
            "buy or not", "should i buy", "should i sell", "buy or wait",
            "good time to", "worth investing", "worth buying", "safe to buy",
            "safe to invest", "can i buy", "can i invest", "best opportunity",
            "best market", "top market", "top picks", "critical percentage",
            "critical risk", "critical %", "safest market", "riskiest market",
            "where to invest", "recommend", "opportunity", "enter now",
            "invest money", "invest in", "should i enter",
        ],
        "HISTORICAL_COMPARE": [
            "compare", "historical", "similar event", "2008", "gfc", "covid",
            "dot-com", "dotcom", "harshad", "asian crisis", "ukraine", "brexit",
            "demonetisation", "crypto winter", "banking crisis", "negative oil",
            "crash", "past crisis", "analogue", "recession", "shock",
        ],
        "HISTORICAL_PERFORMANCE": [
            "30 year", "30-year", "past 30", "last 30", "30 years",
            "best year", "worst year", "cagr", "all time high", "all-time high",
            "ath", "seasonality", "best month", "worst month", "oversold",
            "overbought", "golden cross", "death cross", "backtest", "win rate",
            "performed in", "perform in", "how did", "over the last", "years ago",
            "annual return", "year by year",
        ],
        "PREDICTION_SCENARIO": [
            "predict", "forecast", "what could happen", "scenario", "outlook",
            "target price", "next 5 days", "next day", "1 month", "2 month", "2 months",
            "3 month", "3 months", "next month", "upcoming 3 months", "which month",
            "after how much time", "monthwise", "month-by-month", "month by month",
            "future", "futures", "options", "f&o", "expiry", "angel one",
            "probabilities", "where is it going", "lstm", "regime",
        ],
        "QUANT_RISK": [
            "var", "cvar", "value at risk", "sharpe", "sortino", "drawdown",
            "volatility", "correlation", "beta", "rsi", "macd", "supertrend",
            "bollinger", "technical", "indicators", "risk", "safe haven",
        ],
        "TRADING_EDUCATION": [
            "explain", "how does", "meaning of", "definition", "tutorial",
            "stop loss", "stop-loss", "position sizing", "position size",
            "risk reward", "risk-reward", "swing trading", "day trading",
            "candlestick", "support and resistance", "demat", "diversification",
            "inflation", "interest rate", "hedging", "bull market", "bear market",
            "how to trade", "beginner", "strategy", "money management", "what are ",
            "what is rsi", "what is macd", "what is var", "what is cvar",
            "what is supertrend", "what is sharpe", "what is bollinger",
            "what is cagr", "what is drawdown", "what is atr", "what is critical",
        ],
    }

    ASSET_ALIASES = {
        "nifty": "asset_nifty50",
        "nifty 50": "asset_nifty50",
        "nifty50": "asset_nifty50",
        "sensex": "asset_sensex",
        "bse sensex": "asset_sensex",
        "bse": "asset_sensex",
        "india vix": "asset_indiavix",
        "indiavix": "asset_indiavix",
        "^indiavix": "asset_indiavix",
        "sp500": "asset_sp500",
        "s&p": "asset_sp500",
        "s&p 500": "asset_sp500",
        "s&p500": "asset_sp500",
        "nasdaq": "asset_nasdaq",
        "ndx": "asset_nasdaq",
        "dow": "asset_dow",
        "dow jones": "asset_dow",
        "djia": "asset_dow",
        "gold": "asset_gold",
        "xau": "asset_gold",
        "xauusd": "asset_gold",
        "silver": "asset_silver",
        "xag": "asset_silver",
        "brent": "asset_crude_brent",
        "brent crude": "asset_crude_brent",
        "crude brent": "asset_crude_brent",
        "crude oil brent": "asset_crude_brent",
        "bz=f": "asset_crude_brent",
        "wti": "asset_crude_wti",
        "wti crude": "asset_crude_wti",
        "crude wti": "asset_crude_wti",
        "crude oil wti": "asset_crude_wti",
        "cl=f": "asset_crude_wti",
        "btc": "asset_btc",
        "bitcoin": "asset_btc",
        "eth": "asset_eth",
        "ethereum": "asset_eth",
        "sol": "asset_sol",
        "solana": "asset_sol",
        "dax": "asset_dax",
        "ftse": "asset_ftse100",
        "ftse 100": "asset_ftse100",
        "cac": "asset_cac40",
        "cac 40": "asset_cac40",
        "nikkei": "asset_nikkei225",
        "nikkei 225": "asset_nikkei225",
        "hang seng": "asset_hangseng",
        "hsi": "asset_hangseng",
        "kospi": "asset_kospi",
        "shanghai": "asset_shanghai",
        "sse": "asset_shanghai",
        "csi 300": "asset_csi300",
        "csi300": "asset_csi300",
        "csi": "asset_csi300",
    }

    EVENT_ALIASES = {
        "event_1929_great_depression": ["great depression", "1929", "1932", "1933"],
        "event_1939_ww2_controls": ["world war", "ww2", "wwii", "bretton woods", "1944"],
        "event_1971_nixon_shock": ["nixon", "1971", "gold convertibility"],
        "event_1973_first_oil_shock": ["first oil", "1973", "1974", "stagflation", "opec embargo"],
        "event_1979_second_oil_shock": ["second oil", "1979", "hunt brothers", "silver thursday", "1980"],
        "event_1987_black_monday": ["black monday", "1987", "october 1987"],
        "event_1990_japan_bubble": ["japan bubble", "japanese bubble", "1990", "nikkei crash"],
        "event_1992_harshad_mehta": ["harshad", "mehta", "1992 scam"],
        "event_1994_mexican_peso": ["mexican peso", "tequila crisis", "1994"],
        "event_1997_asian_crisis": ["asian crisis", "asian financial", "1997"],
        "event_2000_dotcom_bubble": ["dotcom", "dot-com", "dot com", "ketan parekh", "2000 bubble", "tech bubble"],
        "event_2001_911_attacks": ["9/11", "september 11", "2001 attacks", "wtc"],
        "event_2008_gfc": ["2008", "gfc", "global financial crisis", "lehman", "subprime"],
        "event_2010_euro_debt": ["euro debt", "eurozone", "sovereign debt", "greece"],
        "event_2013_taper_tantrum": ["taper tantrum", "2013 taper", "2013 gold"],
        "event_2015_china_turmoil": ["china turmoil", "2015 china", "china crash"],
        "event_2016_brexit": ["brexit", "2016 referendum"],
        "event_2016_demonetisation": ["demonetisation", "demonetization", "notebandi"],
        "event_2018_trade_war": ["trade war", "tariff", "2018", "volmageddon"],
        "event_2020_covid_crash": ["covid", "pandemic", "coronavirus", "2020 crash", "lockdown"],
        "event_2020_negative_oil": ["negative oil", "negative crude", "april 2020 oil"],
        "event_2021_silver_squeeze": ["silver squeeze", "2021 silver"],
        "event_2022_rate_hiking_shock": ["rate hike", "rate-hiking", "inflation shock", "2022 tightening", "fed hikes"],
        "event_2022_ukraine_war": ["ukraine", "russia war", "energy crisis"],
        "event_2022_crypto_winter": ["crypto winter", "ftx", "luna", "terra", "2022 crypto"],
        "event_2023_banking_crisis": ["banking crisis", "svb", "silicon valley bank", "credit suisse"],
        "event_2024_carry_concentration_shock": ["carry trade", "yen carry", "2024 nikkei", "2024"],
    }

    _GREETING_EXACT = {
        "hi", "hii", "hiii", "hello", "hey", "yo", "hola", "namaste",
        "good morning", "good afternoon", "good evening",
        "how are you", "who are you", "what are you", "what can you do",
        "help", "help me", "thanks", "thank you", "ty", "ok", "okay",
        "cool", "great", "nice", "bye", "goodbye",
    }

    _GREETING_TOKENS = {
        "hi", "hii", "hiii", "hello", "hey", "yo", "hola", "namaste",
        "there", "finsight", "ai", "assistant", "bot", "good", "morning",
        "afternoon", "evening", "thanks", "thank", "you", "ok", "okay",
        "please", "pls", "bye", "goodbye",
    }

    _NON_ASSET_STOPWORDS = {
        "about", "after", "again", "before", "below", "between", "brief", "briefly",
        "chart", "charts", "check", "clear", "could", "count", "crash", "crashes",
        "daily", "diagram", "draw", "during", "early", "enough", "enter", "entry",
        "every", "explain", "falling", "first", "focus", "future", "futures",
        "global", "graph", "graphs", "great", "green", "higher", "history", "image",
        "images", "index", "indexes", "indices", "invest", "investing", "large",
        "latest", "level", "levels", "lines", "lower", "macro", "major", "market",
        "markets", "means", "money", "month", "months", "never", "normal", "other",
        "overall", "panic", "percent", "percentage", "picks", "picture", "place",
        "please", "plot", "plots", "point", "price", "prices", "profit", "quick",
        "quickly", "rally", "ratio", "really", "recent", "report", "return",
        "returns", "rising", "safest", "scale", "score", "setup", "share", "shares",
        "short", "should", "signal", "signals", "simple", "single", "since",
        "small", "smart", "solid", "start", "state", "status", "stock", "stocks",
        "strategy", "strong", "summary", "swing", "table", "thank", "thanks",
        "their", "there", "these", "thing", "think", "those", "three", "today",
        "total", "trade", "trades", "trading", "trend", "trends", "under", "until",
        "using", "value", "versus", "visual", "visualise", "visualize", "watch",
        "where", "which", "while", "whose", "within", "worth", "would", "years",
        "yield",
    }

    @classmethod
    def route_query(cls, query: str) -> Dict[str, Any]:
        """
        Analyze query text to extract primary intent, target assets (including minor typos),
        category filter, years, historical crises, and formatting/chart cues.
        """
        q_lower = query.lower().strip()
        concise_requested = bool(
            re.search(
                r"\b(in\s+(?:a\s+)?(?:single|one|1)\s+line|one[- ]line|in\s+one\s+sentence|"
                r"one\s+sentence|in\s+short|short\s+answer|briefly|concise|tl;?dr|yes\s+or\s+no|one\s+word)\b",
                q_lower,
            )
        )
        wants_chart = bool(
            re.search(
                r"\b(chart|charts|graph|graphs|plot|plots|image|images|diagram|"
                r"visual|visualize|visualise|draw|picture|png|candlestick|trendline|"
                r"bar\s+chart|scatter|heatmap|histogram)\b",
                q_lower,
            )
        )
        wants_monthly_outlook = bool(
            re.search(
                r"\b(f&o|fno|futures?|options?|expir(?:y|ies)|month[- ]?(?:by[- ]?month|wise)|monthwise|"
                r"upcoming\s+3\s+months?|next\s+3\s+months?|which\s+month|after\s+how\s+(?:much\s+time|long|many\s+months)|"
                r"will\s+(?:it\s+)?give\s+profit|"
                r"(?:1|2|3|one|two|three)\s+months?\s+(?:profit|outlook|forecast|prediction|predictions|target|expiry))\b",
                q_lower,
            )
            or re.search(r"\b1\s*m\b.*\b2\s*m\b.*\b3\s*m\b", q_lower)
            or (re.search(r"\b1\s+month\b", q_lower) and re.search(r"\b(?:2|3)\s+months?\b", q_lower))
        )
        chart_horizon = None
        if re.search(
            r"\b(today\s+(?:vs\.?|versus|and|or|compared?\s+to|with)\s+yesterday|"
            r"yesterday\s+(?:vs\.?|versus|and|or|compared?\s+to|with)\s+today|"
            r"between\s+today\s+and\s+yesterday|between\s+yesterday\s+and\s+today|"
            r"day[- ]?over[- ]?day|session\s+comparison|today'?s?\s+(?:intraday|session)|"
            r"intraday\s+(?:comparison|chart|session)|intraday|hourly)\b",
            q_lower,
        ):
            chart_horizon = "INTRADAY_COMPARE"
        elif re.search(r"\b(30\s*y|30[- ]year|20\s*y|20[- ]year|all[- ]time|full history|max history|multi[- ]decade)\b", q_lower):
            chart_horizon = "ALL"
        elif re.search(r"\b(10\s*y|10[- ]year|decade)\b", q_lower):
            chart_horizon = "10Y"
        elif re.search(r"\b(5\s*y|5[- ]year)\b", q_lower):
            chart_horizon = "5Y"
        elif re.search(r"\b(3\s*y|3[- ]year)\b", q_lower):
            chart_horizon = "3Y"
        elif re.search(r"\b(1\s*y|1[- ]year|12\s*m|12[- ]month)\b", q_lower):
            chart_horizon = "1Y"
        elif re.search(r"\b(6\s*m|6[- ]month)\b", q_lower):
            chart_horizon = "6M"
        elif re.search(r"\b(3\s*m|3[- ]month)\b", q_lower):
            chart_horizon = "3M"
        elif re.search(r"\b(1\s*m|1[- ]month)\b", q_lower):
            chart_horizon = "1M"
        elif re.search(r"\b(5\s*d|5[- ]day|1\s*w|1[- ]week|this\s+week|weekly)\b", q_lower):
            chart_horizon = "5D"

        # 1. Extract Asset Entities (longest aliases first, plus safe typo recovery)
        detected_assets: List[str] = []
        for alias in sorted(cls.ASSET_ALIASES.keys(), key=len, reverse=True):
            asset_id = cls.ASSET_ALIASES[alias]
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, q_lower) and asset_id not in detected_assets:
                detected_assets.append(asset_id)

        if not detected_assets:
            fuzzy_aliases = [
                a for a in cls.ASSET_ALIASES
                if len(a) >= 5 and " " not in a and not a.startswith("^")
            ]
            for token in re.findall(r"\b[a-z0-9]{4,}\b", q_lower):
                if token in cls._NON_ASSET_STOPWORDS:
                    continue
                matches = get_close_matches(token, fuzzy_aliases, n=1, cutoff=0.84)
                if matches:
                    aid = cls.ASSET_ALIASES[matches[0]]
                    if aid not in detected_assets:
                        detected_assets.append(aid)

        # Fallback to both global crude benchmarks when generic "oil"/"crude" is asked
        if "asset_crude_brent" not in detected_assets and "asset_crude_wti" not in detected_assets:
            if re.search(r"(?<![a-z0-9])(crude oil|crude|oil)(?![a-z0-9])", q_lower):
                detected_assets.extend(["asset_crude_wti", "asset_crude_brent"])

        # 2. Extract Years (1926..2026) and Historical Crises
        extracted_years = sorted(
            {int(y) for y in re.findall(r"\b(19[2-9]\d|20[0-2]\d)\b", q_lower) if 1926 <= int(y) <= 2026}
        )
        matched_events: List[str] = [
            eid for eid, kws in cls.EVENT_ALIASES.items() if any(kw in q_lower for kw in kws)
        ]

        has_financial_chart_noun = bool(
            re.search(r"\b(chart|charts|graph|graphs|plot|plots|candlestick|trendline|bar\s+chart|scatter|heatmap)\b", q_lower)
        )
        wants_image_gen = bool(
            re.search(
                r"\b(generate|create|make|draw|render)\s+(?:an?\s+|me\s+an?\s+)?(?:ai\s+)?(?:image|images|picture|pictures|illustration|artwork|poster|logo|infographic|diagram)\b"
                r"|\bcan\s+you\s+(?:generate|create|make|draw)\s+images?\b",
                q_lower,
            )
            and not (has_financial_chart_noun and (detected_assets or "all" in q_lower))
        )

        # 3. Domain / Off-topic guardrail check
        if is_clearly_off_topic(query, detected_assets, extracted_years):
            return {
                "intent": "OFF_TOPIC",
                "detected_assets": [],
                "category_filter": None,
                "extracted_years": [],
                "matched_events": [],
                "asks_all_markets": False,
                "concise_requested": concise_requested,
                "recommended_sources": [],
                "raw_query": query,
            }

        # 4. Category or global market scan cues
        category_filter = None
        if any(w in q_lower for w in ("crypto", "cryptocurrency", "cryptocurrencies", "coins")):
            category_filter = "CRYPTO"
        elif any(w in q_lower for w in ("commodit", "metals", "precious")):
            category_filter = "COMMODITY"
        elif any(w in q_lower for w in ("index", "indexes", "indices", "stock market", "equities")):
            category_filter = "INDEX"

        asks_all_markets = any(
            kw in q_lower
            for kw in (
                "best market", "best opportunity", "all markets", "which market",
                "safest market", "riskiest market", "top opportunity", "top picks",
                "compare all", "across markets", "where should i", "where to invest",
                "highest profit", "lowest risk", "all crypto", "all commodities",
            )
        )

        # 4b. Pure greeting / conversational small-talk detection (when no market entities/filters were asked)
        q_clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", q_lower)).strip()
        q_tokens = q_clean.split()
        if (
            not detected_assets
            and not extracted_years
            and not matched_events
            and not category_filter
            and not asks_all_markets
            and (
                not q_clean
                or q_clean in cls._GREETING_EXACT
                or (len(q_tokens) <= 4 and all(t in cls._GREETING_TOKENS for t in q_tokens))
                or (wants_chart and any(p in q_lower for p in ("can you", "what can you")))
            )
        ):
            return {
                "intent": "GREETING",
                "detected_assets": [],
                "category_filter": None,
                "extracted_years": [],
                "matched_events": [],
                "asks_all_markets": False,
                "concise_requested": concise_requested,
                "wants_chart": wants_chart,
                "wants_image_gen": wants_image_gen,
                "wants_monthly_outlook": False,
                "chart_horizon": chart_horizon,
                "recommended_sources": ["candle_knowledge_30y"],
                "raw_query": query,
            }

        # 5. Match Primary Intent
        intent_scores: Dict[str, int] = {}
        for intent, keywords in cls.INTENTS.items():
            score = 0
            for kw in keywords:
                if kw in q_lower:
                    score += 2 if " " in kw else 1
            intent_scores[intent] = score

        # Explicit boosts cleanly separating historical comparisons from generic year mentions
        if matched_events and any(w in q_lower for w in ("compare", "crash", "impact", "crisis", "gfc", "covid")):
            intent_scores["HISTORICAL_COMPARE"] = intent_scores.get("HISTORICAL_COMPARE", 0) + 3
        if extracted_years and not matched_events:
            intent_scores["HISTORICAL_PERFORMANCE"] = intent_scores.get("HISTORICAL_PERFORMANCE", 0) + 2
        if re.search(r"\b(what is|how does|how do|explain)\b", q_lower) and not re.search(
            r"\bwhat is happening\b", q_lower
        ):
            intent_scores["TRADING_EDUCATION"] = intent_scores.get("TRADING_EDUCATION", 0) + 2

        detected_intent = "MARKET_STATUS"
        best_score = 0
        # Preserve priority order on exact ties: MARKET_STATUS, HISTORICAL_COMPARE, PREDICTION_SCENARIO, QUANT_RISK, ...
        for intent, score in intent_scores.items():
            if score > best_score:
                best_score = score
                detected_intent = intent

        # 6. Required Data Sources
        source_map = {
            "MARKET_STATUS": ["prices_latest", "candle_knowledge_30y", "regime_detector"],
            "INVESTMENT_DECISION": ["live_critical_scorer", "ml_trend_predictor", "candle_knowledge_30y"],
            "HISTORICAL_COMPARE": ["historical_events_vector", "event_impact_metrics", "candle_knowledge_30y"],
            "HISTORICAL_PERFORMANCE": ["candle_knowledge_30y", "duckdb_price_data", "signal_backtest"],
            "PREDICTION_SCENARIO": ["ml_trend_predictor", "regime_detector", "anomaly_detector"],
            "QUANT_RISK": ["risk_metrics_engine", "technical_engine", "correlation_engine"],
            "TRADING_EDUCATION": ["trading_finance_kb", "candle_knowledge_30y"],
            "GREETING": ["candle_knowledge_30y"],
        }

        return {
            "intent": detected_intent,
            "detected_assets": detected_assets,
            "category_filter": category_filter,
            "extracted_years": extracted_years,
            "matched_events": matched_events,
            "asks_all_markets": asks_all_markets,
            "concise_requested": concise_requested,
            "wants_chart": wants_chart,
            "wants_image_gen": wants_image_gen,
            "wants_monthly_outlook": wants_monthly_outlook,
            "chart_horizon": chart_horizon,
            "recommended_sources": source_map.get(detected_intent, ["candle_knowledge_30y"]),
            "raw_query": query,
        }
