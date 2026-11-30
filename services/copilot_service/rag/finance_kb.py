"""
Domain Knowledge Base & Guardrails for Trading, Finance, and Market Intelligence.

Provides curated, practical trading and financial concepts for:
  1. Technical indicators & price action (RSI, MACD, Supertrend, MAs, Bollinger, Candles)
  2. Quantitative risk management (VaR, CVaR, Max Drawdown, Position Sizing, Stop-Loss)
  3. Market regimes, macro drivers, and crisis hedging (Equities vs Gold vs Crypto)
  4. Personal execution workflow using Critical Percentage (0% Opportunity -> 100% Risk)
"""

from typing import Any, Dict, List
import re


TRADING_FINANCE_KB: List[Dict[str, Any]] = [
    {
        "id": "kb_critical_score_workflow",
        "title": "FinSight Critical Percentage (0%–100%) & Trade Decision Workflow",
        "category": "Decision Workflow",
        "keywords": [
            "critical percentage", "critical risk", "critical %", "should i invest",
            "how to use", "score", "demat", "broker", "workflow", "signal", "invest",
            "stay away", "do not invest", "wait", "strong invest"
        ],
        "content": (
            "FinSight Critical Percentage scores every market from 0% (safest setup / highest modeled profit opportunity) "
            "to 100% (highest modeled loss risk). It blends 5 inputs: Pre-trained Historical LSTM Trend (30%), "
            "GMM Market Regime (25%), Live Technical Signals (25%), Live Anomaly Risk (10%), and 60-Day Volatility/Drawdown (10%).\n"
            "- 0%–24% (STRONG INVEST): Bullish trend + calm regime + aligned indicators.\n"
            "- 25%–39% (INVEST): Favorable risk-reward setup for gradual entry.\n"
            "- 40%–59% (WAIT / HOLD): Mixed or sideways signals; preserve cash until trend clears.\n"
            "- 60%–74% (DO NOT INVEST): Elevated downside risk; avoid opening new long positions.\n"
            "- 75%–100% (STAY AWAY): Bear/Crisis or flash-crash anomaly; protect capital.\n"
            "Execution checklist before ordering in your demat/broker account: "
            "(1) Confirm Critical % <= 39%, (2) Check 20D Support & Supertrend as natural stop-loss level, "
            "(3) Size your position so hitting stop-loss loses at most 1%–2% of capital."
        ),
    },
    {
        "id": "kb_rsi",
        "title": "RSI (14) — Relative Strength Index & Oversold/Overbought Context",
        "category": "Technical Indicators",
        "keywords": [
            "rsi", "relative strength", "oversold", "overbought", "momentum", "divergence", "30", "70"
        ],
        "content": (
            "RSI (14) measures momentum on a 0–100 scale over the last 14 candle bars.\n"
            "- Below 30 (Oversold): Selling pressure has stretched sharply. In an intact uptrend (above 50/200 SMA), "
            "RSI < 30 often marks a mean-reversion bounce setup. In a crisis downtrend, oversold can stay oversold ('falling knife').\n"
            "- 45–65 (Healthy Bullish Zone): Strong sustainable uptrend momentum without extreme overheating.\n"
            "- Above 70 (Overbought): Strong buying momentum, but short-term pullback risk increases.\n"
            "Always combine RSI with trend direction (Supertrend / 50-SMA) and Critical % before buying dips."
        ),
    },
    {
        "id": "kb_macd",
        "title": "MACD — Trend Momentum & Signal Line Crossovers",
        "category": "Technical Indicators",
        "keywords": [
            "macd", "signal line", "histogram", "crossover", "convergence", "divergence", "momentum"
        ],
        "content": (
            "MACD tracks the gap between fast (12-period EMA) and slow (26-period EMA) moving averages, "
            "smoothed by a 9-period Signal line and Histogram.\n"
            "- Bullish Crossover: MACD crosses above Signal line with rising positive histogram -> upward momentum strengthening.\n"
            "- Bearish Crossover: MACD crosses below Signal line -> upside momentum fading or downtrend starting.\n"
            "- Note: MACD lags sudden news spikes, so confirm with ATR volatility and price support/resistance."
        ),
    },
    {
        "id": "kb_supertrend",
        "title": "Supertrend & Dynamic Trailing Stop-Loss",
        "category": "Technical Indicators",
        "keywords": [
            "supertrend", "super trend", "trailing stop", "stop loss", "stop-loss", "atr", "support"
        ],
        "content": (
            "Supertrend plots an ATR-based trend-following line dynamically above or below candle bars:\n"
            "- Price ABOVE green Supertrend: Uptrend active; Supertrend level acts as a rising trailing stop-loss.\n"
            "- Price BELOW red Supertrend: Downtrend pressure; Supertrend acts as overhead resistance.\n"
            "Many disciplined traders hold long positions while daily closes stay above Supertrend and exit when a daily close breaks below it."
        ),
    },
    {
        "id": "kb_moving_averages",
        "title": "Moving Averages (SMA 20 / 50 / 200) — Golden Cross & Death Cross",
        "category": "Technical Indicators",
        "keywords": [
            "moving average", "sma", "ema", "200", "50", "20", "golden cross", "death cross", "trend"
        ],
        "content": (
            "Simple Moving Averages (SMA) smooth noise to reveal trend direction:\n"
            "- 20-SMA: Short-term swing trend (~1 trading month).\n"
            "- 50-SMA: Medium-term institutional trend (~1 quarter).\n"
            "- 200-SMA: Long-term secular bull/bear divider (~1 trading year).\n"
            "- Golden Cross (50-SMA crosses above 200-SMA): Historically marks durable multi-month bull phases.\n"
            "- Death Cross (50-SMA crosses below 200-SMA): Signals prolonged weakness or bear defense."
        ),
    },
    {
        "id": "kb_bollinger_candlesticks",
        "title": "Candle Bars (OHLC), Bollinger Bands & Support/Resistance",
        "category": "Price Action",
        "keywords": [
            "candle", "candlestick", "ohlc", "bollinger", "support", "resistance",
            "breakout", "volume", "price action", "pattern"
        ],
        "content": (
            "Each daily candle bar encodes 4 battle prices: Open, High, Low, Close plus Volume:\n"
            "- Long lower wicks near 20D Support signal buyers defending dips.\n"
            "- Bollinger Bands plot 20-SMA +/- 2 standard deviations: tight band 'squeeze' precedes big breakouts; "
            "moves outside upper/lower bands (%B > 1 or < 0) show short-term stretch.\n"
            "- High-volume breakouts above 20D Resistance carry higher follow-through odds than low-volume drift."
        ),
    },
    {
        "id": "kb_risk_position_sizing",
        "title": "Position Sizing, Stop-Loss & Risk-Reward Discipline",
        "category": "Risk Management",
        "keywords": [
            "position size", "position sizing", "risk management", "stop loss", "stop-loss",
            "risk reward", "risk-reward", "capital", "sizing", "money management", "how much to invest",
            "swing trading", "day trading", "lose money"
        ],
        "content": (
            "Consistent profitability depends more on position sizing and loss control than predicting every tick:\n"
            "1. The 1%–2% Rule: Never risk more than 1%–2% of total trading capital on any single trade's stop-loss distance.\n"
            "   Formula: Position Size = (Account Capital × Risk %) ÷ (Entry Price − Stop-Loss Price).\n"
            "2. Minimum 1:2 Risk-Reward: Target potential upside should be at least 2× your distance to stop-loss (Supertrend / 20D Support).\n"
            "3. Volatility Scaling: Volatile assets like Bitcoin or Solana require smaller capital allocation than Nifty 50 or Gold for equal risk.\n"
            "4. Never average down on a losing leveraged trade; scale into confirmed strength instead."
        ),
    },
    {
        "id": "kb_quant_risk_metrics",
        "title": "Value at Risk (VaR), CVaR, Max Drawdown & Sharpe Ratio Explained",
        "category": "Quantitative Risk",
        "keywords": [
            "var", "cvar", "expected shortfall", "value at risk", "drawdown", "max drawdown",
            "sharpe", "sortino", "volatility", "fat tail", "recovery"
        ],
        "content": (
            "Key institutional risk metrics used across FinSight's 30-year candle engine:\n"
            "- Daily VaR (95%): Estimated worst daily percentage drop exceeded only on the worst 5% of trading days (~1 day/month).\n"
            "- CVaR / Expected Shortfall (95%): Average loss on those worst 5% tail-risk crash days (captures crash severity).\n"
            "- Max Drawdown: Worst peak-to-trough drop in history. Remember asymmetry: a -50% drawdown needs a +100% rally just to break even!\n"
            "- Sharpe Ratio: Excess return per unit of total volatility (>1.0 is strong, >1.5 is excellent). Sortino penalizes only downside volatility."
        ),
    },
    {
        "id": "kb_regimes_macro",
        "title": "Market Regimes, Interest Rates, Inflation & Global Macro Cycles",
        "category": "Macro & Regimes",
        "keywords": [
            "regime", "bull", "bear", "sideways", "correction", "macro", "inflation",
            "interest rate", "fed", "rbi", "gdp", "recession", "rate cut", "rate hike", "crude oil"
        ],
        "content": (
            "Markets cycle through 4 Gaussian Mixture Regimes (GMM): Bull Trend, Sideways Consolidation, Correction Pullback, Bear/Crisis.\n"
            "- Rising Inflation / Tight Central Bank Rates (Fed/RBI hikes): Pressures growth tech (Nasdaq) and high-beta Crypto; strengthens USD initially while commodities react to supply.\n"
            "- Falling Rates / Liquidity Expansion: Generally lifts Equities (S&P 500, Nifty 50) and high-beta Crypto.\n"
            "- Oil Shocks (WTI & Brent Crude spikes): Positive for energy producers, negative macro headwind for oil-importing markets like India (Nifty/Sensex).\n"
            "- Volatility Indexes (India VIX / CBOE VIX): Mean-reverting fear gauges; extreme VIX spikes often signal panic exhaustion while compressed VIX leaves markets vulnerable to sudden volatility expansion."
            "- Geopolitical / Banking Crises: Drive sudden correlation spikes across equities while Gold historically acts as crisis insurance."
        ),
    },
    {
        "id": "kb_diversification_hedging",
        "title": "Cross-Asset Diversification — Equities, Gold/Commodities & Crypto",
        "category": "Portfolio Strategy",
        "keywords": [
            "diversification", "hedge", "hedging", "correlation", "gold vs", "safe haven",
            "portfolio", "allocation", "crypto", "commodities", "indexes", "asset class"
        ],
        "content": (
            "Smart multi-market allocation balances growth, inflation protection, and crash defense:\n"
            "- Global Stock Indexes (S&P 500, Nifty 50, Nasdaq, DAX, Nikkei): Core long-term compounding wealth engines (~8%–14% historical CAGR), moderate drawdown risk.\n"
            "- Precious Metals (Gold, Silver): Low/negative equity crisis correlation; Gold cushioned portfolios in 2000 Dot-com, 2008 GFC, and 2020 COVID.\n"
            "- Crude Oil (WTI & Brent): Cyclical inflation/geopolitical barometers with sharp swing risk.\n"
            "- Crypto (Bitcoin, Ethereum, Solana): High return potential alongside extreme 70%–85% historical drawdowns; keep modest sizing & tight risk limits."
        ),
    },
    {
        "id": "kb_trading_psychology",
        "title": "Trading Psychology, FOMO & Avoiding Emotional Mistakes",
        "category": "Trading Discipline",
        "keywords": [
            "psychology", "fomo", "fear", "greed", "patience", "discipline", "mistake", "beginner", "emotion"
        ],
        "content": (
            "Most retail losses come from emotional reactions rather than missing data:\n"
            "- Chasing Green Candles (FOMO): Buying when RSI > 75 and Critical % > 60% often traps entries right before pullbacks.\n"
            "- Panic Selling Bottoms: Selling quality indexes at -30% crisis troughs locks in losses before recovery cycles.\n"
            "- Antidote: Define entry trigger, Critical % threshold, stop-loss price, and capital size BEFORE logging into your broker/demat platform."
        ),
    },
]


_FINANCE_DOMAIN_TOKENS = {
    "stock", "stocks", "market", "markets", "trade", "trading", "trader", "invest", "investing",
    "investment", "portfolio", "finance", "financial", "economy", "economic", "macro", "inflation",
    "rate", "rates", "fed", "rbi", "gdp", "recession", "bond", "yield", "currency", "forex",
    "index", "indexes", "indices", "commodity", "commodities", "crypto", "cryptocurrency",
    "bitcoin", "btc", "ethereum", "eth", "solana", "sol", "gold", "silver", "oil", "crude", "brent", "wti",
    "nifty", "sensex", "indiavix", "india vix", "vix", "sp500", "s&p", "nasdaq", "dow", "dax", "ftse", "cac", "nikkei",
    "hang seng", "kospi", "shanghai", "csi", "price", "candle", "candles", "candlestick",
    "ohlc", "chart", "trend", "bull", "bear", "rally", "crash", "correction", "drawdown",
    "volatility", "var", "cvar", "sharpe", "sortino", "beta", "correlation", "hedge", "hedging",
    "diversify", "diversification", "rsi", "macd", "supertrend", "sma", "ema", "bollinger",
    "atr", "adx", "support", "resistance", "breakout", "volume", "stop", "loss", "stop-loss",
    "profit", "risk", "critical", "regime", "lstm", "forecast", "predict", "prediction",
    "return", "returns", "cagr", "ath", "demat", "broker", "equity", "equities", "etf",
    "mutual fund", "option", "options", "futures", "derivative", "dividend", "valuation",
    "p/e", "earnings", "buy", "sell", "hold", "long", "short", "swing", "intraday", "scalp",
    "seasonality", "month", "year", "crisis", "covid", "gfc", "2008", "dotcom", "dot-com",
    "backtest", "oversold", "overbought", "golden cross", "death cross", "anomaly", "asset",
    "money", "capital", "wealth", "allocation", "rebalance", "percentage", "opportunities",
    "opportunity", "safe", "safest", "risky", "riskiest", "compare", "performance", "history",
    "historical", "decade", "30", "data", "db", "duckdb", "finsight", "what can you", "help",
    "hello", "hi", "hey",
}

_NON_FINANCE_HINTS = [
    r"\brecipe\b", r"\bcook\b", r"\bpasta\b", r"\bpizza\b", r"\bcake\b",
    r"\bmovie\b", r"\bnetflix\b", r"\bsong\b", r"\blyrics\b", r"\bactor\b",
    r"\bfootball\b", r"\bcricket score\b", r"\bweather forecast\b", r"\bjoke\b",
    r"\bpoem\b", r"\bhoroscope\b", r"\bastrology\b", r"\bhomework\b",
]


def match_kb_topics(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Score and return top matching curated trading/finance knowledge entries."""
    q_lower = query.lower()
    scored = []
    for doc in TRADING_FINANCE_KB:
        score = 0
        for kw in doc["keywords"]:
            if kw in q_lower:
                score += 2 if " " in kw else 1
        if doc["title"].lower() in q_lower:
            score += 3
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def is_clearly_off_topic(
    query: str,
    detected_assets: List[str],
    extracted_years: List[int],
) -> bool:
    """
    Return True only when the query is unambiguously unrelated to trading/finance/markets
    (e.g., cooking recipes, movie plots, jokes) AND mentions no assets, years, or financial terms.
    """
    if detected_assets or extracted_years:
        return False

    q_lower = query.lower().strip()
    if not q_lower:
        return False

    # Check if any financial/trading token appears
    words = set(re.findall(r"[a-z0-9&/-]+", q_lower))
    if words & _FINANCE_DOMAIN_TOKENS:
        return False
    for phrase in _FINANCE_DOMAIN_TOKENS:
        if " " in phrase and phrase in q_lower:
            return False

    # Clearly non-finance topic hints
    for pat in _NON_FINANCE_HINTS:
        if re.search(pat, q_lower):
            return True

    return False
