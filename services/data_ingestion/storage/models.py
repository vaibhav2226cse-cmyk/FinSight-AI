from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional, List, Dict, Any
from enum import Enum


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RiskProfile(str, Enum):
    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    AGGRESSIVE = "Aggressive"
    ULTRA_AGGRESSIVE = "Ultra Aggressive"


class KYCStatus(str, Enum):
    PENDING = "Pending"
    VERIFIED = "Verified"
    REJECTED = "Rejected"
    EXPIRED = "Expired"


class PortfolioStatus(str, Enum):
    ACTIVE = "Active"
    FROZEN = "Frozen"
    CLOSED = "Closed"


class TradeAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class SuggestionStatus(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    EXPIRED = "EXPIRED"


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


# ---------------------------------------------------------------------------
# Phase 1 & 2 Data Models
# ---------------------------------------------------------------------------

@dataclass
class Asset:
    id: str
    symbol: str
    name: str
    category: str  # INDEX, COMMODITY, CRYPTO, EQUITY
    country: str
    exchange: str
    currency: str
    yahoo_ticker: Optional[str] = None
    eodhd_ticker: Optional[str] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PriceBar:
    asset_id: str
    trade_date: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int
    daily_return: Optional[float] = None
    rolling_volatility_30d: Optional[float] = None


@dataclass
class HistoricalEvent:
    id: str
    name: str
    category: str
    start_date: date
    trough_approx_date: Optional[date]
    end_date: Optional[date]
    severity: str
    primary_regions: List[str]
    description: str


@dataclass
class EventImpactMetric:
    id: str
    event_id: str
    asset_id: str
    pre_event_return_30d: float
    pre_event_return_90d: float
    max_drawdown_pct: float
    peak_date: Optional[date]
    trough_date: Optional[date]
    recovery_days: Optional[int]
    volatility_before: float
    volatility_during: float
    volatility_spike_ratio: float
    post_event_return_1y: Optional[float]
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 3 Data Models — Portfolio Management
# ---------------------------------------------------------------------------

@dataclass
class Client:
    id: str
    name: str
    email: str
    phone: Optional[str]
    risk_profile: str  # RiskProfile enum value
    kyc_status: str  # KYCStatus enum value
    pan_number: Optional[str] = None  # India PAN for SEBI compliance
    investment_horizon_years: int = 5
    max_drawdown_tolerance_pct: float = 20.0
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class Portfolio:
    id: str
    client_id: str
    name: str
    strategy: str  # e.g. "Multi-Asset Global", "India Equity Focus"
    benchmark_asset_id: Optional[str] = None  # e.g. asset_nifty50
    status: str = "Active"
    inception_date: Optional[date] = None
    initial_capital: float = 0.0
    current_cash: float = 0.0
    management_fee_pct: float = 2.0
    performance_fee_pct: float = 20.0
    high_water_mark: float = 0.0
    notes: Optional[str] = None
    created_at: Optional[datetime] = None


@dataclass
class Holding:
    id: str
    portfolio_id: str
    asset_id: str
    quantity: float
    avg_cost_price: float
    current_price: float = 0.0
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    weight_pct: float = 0.0
    last_updated: Optional[datetime] = None


@dataclass
class Transaction:
    id: str
    portfolio_id: str
    asset_id: str
    action: str  # BUY / SELL
    quantity: float
    price: float
    total_value: float
    fees: float = 0.0
    suggestion_id: Optional[str] = None  # links back to AI suggestion
    executed_by: Optional[str] = None  # PM who executed
    notes: Optional[str] = None
    executed_at: Optional[datetime] = None


@dataclass
class TradeSuggestion:
    id: str
    portfolio_id: str
    asset_id: str
    action: str  # BUY / SELL / HOLD
    suggested_quantity: float
    suggested_price: float
    confidence_score: float  # 0.0 to 1.0
    reasoning: str
    supporting_signals: Dict[str, Any] = field(default_factory=dict)
    status: str = "PENDING_REVIEW"
    reviewed_by: Optional[str] = None
    review_notes: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None


@dataclass
class Alert:
    id: str
    portfolio_id: Optional[str]
    asset_id: Optional[str]
    alert_type: str  # ANOMALY, DRAWDOWN, REGIME_CHANGE, CONCENTRATION, CIRCUIT_BREAKER
    severity: str  # INFO, WARNING, CRITICAL
    title: str
    message: str
    is_acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    created_at: Optional[datetime] = None
