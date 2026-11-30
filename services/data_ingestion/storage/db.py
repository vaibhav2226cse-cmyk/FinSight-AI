import os
import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import date, datetime
import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger("finsight.storage")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = os.getenv("LOCAL_DB_PATH", str(PROJECT_ROOT / "data" / "storage" / "finsight.duckdb"))

class StorageEngine:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.getenv("LOCAL_DB_PATH", DEFAULT_DB_PATH)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_schema()

    def _init_schema(self):
        """Initialise relational and time-series tables (Phase 1–4)."""
        # --- Phase 1 Tables ---
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS assets (
                id VARCHAR PRIMARY KEY,
                symbol VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                category VARCHAR NOT NULL,
                country VARCHAR NOT NULL,
                exchange VARCHAR NOT NULL,
                currency VARCHAR NOT NULL,
                yahoo_ticker VARCHAR,
                eodhd_ticker VARCHAR,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS price_data (
                asset_id VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                adj_close DOUBLE,
                volume BIGINT,
                daily_return DOUBLE,
                PRIMARY KEY (asset_id, trade_date)
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS historical_events (
                id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                category VARCHAR NOT NULL,
                start_date DATE NOT NULL,
                trough_approx_date DATE,
                end_date DATE,
                severity VARCHAR NOT NULL,
                primary_regions VARCHAR,
                description TEXT
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS event_impact_metrics (
                id VARCHAR PRIMARY KEY,
                event_id VARCHAR NOT NULL,
                asset_id VARCHAR NOT NULL,
                pre_event_return_30d DOUBLE,
                pre_event_return_90d DOUBLE,
                max_drawdown_pct DOUBLE,
                peak_date DATE,
                trough_date DATE,
                recovery_days INTEGER,
                volatility_before DOUBLE,
                volatility_during DOUBLE,
                volatility_spike_ratio DOUBLE,
                post_event_return_1y DOUBLE,
                calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # --- Phase 3 Tables ---
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS clients (
                id VARCHAR PRIMARY KEY,
                name VARCHAR NOT NULL,
                email VARCHAR NOT NULL,
                phone VARCHAR,
                risk_profile VARCHAR NOT NULL DEFAULT 'Moderate',
                kyc_status VARCHAR NOT NULL DEFAULT 'Pending',
                pan_number VARCHAR,
                investment_horizon_years INTEGER DEFAULT 5,
                max_drawdown_tolerance_pct DOUBLE DEFAULT 20.0,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS portfolios (
                id VARCHAR PRIMARY KEY,
                client_id VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                strategy VARCHAR NOT NULL DEFAULT 'Multi-Asset Global',
                benchmark_asset_id VARCHAR,
                status VARCHAR NOT NULL DEFAULT 'Active',
                inception_date DATE,
                initial_capital DOUBLE DEFAULT 0.0,
                current_cash DOUBLE DEFAULT 0.0,
                management_fee_pct DOUBLE DEFAULT 2.0,
                performance_fee_pct DOUBLE DEFAULT 20.0,
                high_water_mark DOUBLE DEFAULT 0.0,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS holdings (
                id VARCHAR PRIMARY KEY,
                portfolio_id VARCHAR NOT NULL,
                asset_id VARCHAR NOT NULL,
                quantity DOUBLE NOT NULL DEFAULT 0.0,
                avg_cost_price DOUBLE NOT NULL DEFAULT 0.0,
                current_price DOUBLE DEFAULT 0.0,
                market_value DOUBLE DEFAULT 0.0,
                unrealized_pnl DOUBLE DEFAULT 0.0,
                unrealized_pnl_pct DOUBLE DEFAULT 0.0,
                weight_pct DOUBLE DEFAULT 0.0,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id VARCHAR PRIMARY KEY,
                portfolio_id VARCHAR NOT NULL,
                asset_id VARCHAR NOT NULL,
                action VARCHAR NOT NULL,
                quantity DOUBLE NOT NULL,
                price DOUBLE NOT NULL,
                total_value DOUBLE NOT NULL,
                fees DOUBLE DEFAULT 0.0,
                suggestion_id VARCHAR,
                executed_by VARCHAR,
                notes TEXT,
                executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trade_suggestions (
                id VARCHAR PRIMARY KEY,
                portfolio_id VARCHAR NOT NULL,
                asset_id VARCHAR NOT NULL,
                action VARCHAR NOT NULL,
                suggested_quantity DOUBLE NOT NULL,
                suggested_price DOUBLE NOT NULL,
                confidence_score DOUBLE DEFAULT 0.0,
                reasoning TEXT,
                supporting_signals TEXT,
                status VARCHAR NOT NULL DEFAULT 'PENDING_REVIEW',
                reviewed_by VARCHAR,
                review_notes TEXT,
                reviewed_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id VARCHAR PRIMARY KEY,
                portfolio_id VARCHAR,
                asset_id VARCHAR,
                alert_type VARCHAR NOT NULL,
                severity VARCHAR NOT NULL DEFAULT 'INFO',
                title VARCHAR NOT NULL,
                message TEXT,
                is_acknowledged BOOLEAN DEFAULT FALSE,
                acknowledged_by VARCHAR,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # --- Phase 4 Tables (Auth, RBAC & Compliance Audit) ---
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id VARCHAR PRIMARY KEY,
                email VARCHAR NOT NULL UNIQUE,
                name VARCHAR NOT NULL,
                role VARCHAR NOT NULL DEFAULT 'Analyst',
                password_hash VARCHAR NOT NULL,
                password_salt VARCHAR NOT NULL DEFAULT 'bcrypt',
                client_id VARCHAR,
                is_active BOOLEAN DEFAULT TRUE,
                last_login TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id VARCHAR PRIMARY KEY,
                user_id VARCHAR,
                user_email VARCHAR,
                user_role VARCHAR,
                action VARCHAR NOT NULL,
                resource VARCHAR,
                resource_id VARCHAR,
                details TEXT,
                ip_address VARCHAR,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS macro_series (
                series_id VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                close DOUBLE,
                daily_return DOUBLE,
                PRIMARY KEY (series_id, trade_date)
            );
        """)

    def save_macro_df(self, series_id: str, df: pd.DataFrame) -> int:
        """Save daily macroeconomic / cross-market indicator series into DuckDB."""
        if df.empty:
            return 0
        df = df.copy()
        if "trade_date" not in df.columns:
            if "Date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["Date"]).dt.date
            else:
                df["trade_date"] = pd.to_datetime(df.index).dt.date
        if "close" not in df.columns and "Close" in df.columns:
            df["close"] = df["Close"]
        df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).dropna(subset=["close"]).reset_index(drop=True)
        if df.empty:
            return 0
        df["daily_return"] = df["close"].pct_change() * 100.0
        tmp_df = pd.DataFrame({
            "series_id": series_id,
            "trade_date": df["trade_date"],
            "close": df["close"].astype("float64"),
            "daily_return": df["daily_return"].astype("float64"),
        })
        self.conn.register("_tmp_macro_df", tmp_df)
        try:
            self.conn.execute("""
                INSERT INTO macro_series (series_id, trade_date, close, daily_return)
                SELECT
                    series_id,
                    CAST(trade_date AS DATE),
                    NULLIF(CAST(close AS DOUBLE), 'nan'::DOUBLE),
                    NULLIF(CAST(daily_return AS DOUBLE), 'nan'::DOUBLE)
                FROM _tmp_macro_df
                ON CONFLICT (series_id, trade_date) DO UPDATE SET
                    close = excluded.close,
                    daily_return = COALESCE(excluded.daily_return, macro_series.daily_return)
            """)
        finally:
            self.conn.unregister("_tmp_macro_df")
        return len(tmp_df)

    def get_macro_series(
        self,
        series_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Retrieve a stored daily macro series (e.g. macro_vix, macro_us10y, macro_dxy)."""
        query = "SELECT * FROM macro_series WHERE series_id = ?"
        params: List[Any] = [series_id]
        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            params.append(end_date)
        query += " ORDER BY trade_date ASC"
        return self.conn.execute(query, params).df()

    def seed_initial_metadata(self, assets_file: str, events_file: str):
        """Load seed assets and historical events if not already present."""
        if os.path.exists(assets_file):
            with open(assets_file, 'r', encoding='utf-8') as f:
                assets = json.load(f)
                for a in assets:
                    self.conn.execute("""
                        INSERT INTO assets 
                        (id, symbol, name, category, country, exchange, currency, yahoo_ticker, eodhd_ticker, description)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            symbol = excluded.symbol,
                            name = excluded.name,
                            category = excluded.category,
                            country = excluded.country,
                            exchange = excluded.exchange,
                            currency = excluded.currency,
                            yahoo_ticker = excluded.yahoo_ticker,
                            eodhd_ticker = excluded.eodhd_ticker,
                            description = excluded.description
                    """, [
                        a["id"], a["symbol"], a["name"], a["category"],
                        a["country"], a["exchange"], a["currency"],
                        a.get("yahoo_ticker"), a.get("eodhd_ticker"), a.get("description")
                    ])

        if os.path.exists(events_file):
            with open(events_file, 'r', encoding='utf-8') as f:
                events = json.load(f)
                for e in events:
                    self.conn.execute("""
                        INSERT INTO historical_events 
                        (id, name, category, start_date, trough_approx_date, end_date, severity, primary_regions, description)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            name = excluded.name,
                            category = excluded.category,
                            start_date = excluded.start_date,
                            trough_approx_date = excluded.trough_approx_date,
                            end_date = excluded.end_date,
                            severity = excluded.severity,
                            primary_regions = excluded.primary_regions,
                            description = excluded.description
                    """, [
                        e["id"], e["name"], e["category"], e["start_date"],
                        e.get("trough_approx_date"), e.get("end_date"),
                        e["severity"], json.dumps(e.get("primary_regions", [])), e["description"]
                    ])

    def save_prices_df(self, asset_id: str, df: pd.DataFrame):
        """
        Save a Pandas DataFrame with OHLCV data for an asset.
        Computes daily returns automatically.
        """
        if df.empty:
            return 0

        df = df.copy()
        if 'trade_date' not in df.columns:
            if 'Date' in df.columns:
                df['trade_date'] = pd.to_datetime(df['Date']).dt.date
            else:
                df['trade_date'] = pd.to_datetime(df.index).dt.date

        col_map = {
            'Open': 'open', 'High': 'high', 'Low': 'low',
            'Close': 'close', 'Adj Close': 'adj_close', 'Volume': 'volume'
        }
        df = df.rename(columns=col_map)
        if 'adj_close' not in df.columns:
            df['adj_close'] = df['close']

        df['asset_id'] = asset_id
        df = df.sort_values('trade_date').drop_duplicates(subset=['trade_date']).reset_index(drop=True)

        # Calculate daily percentage returns (using prior stored bar if this is an incremental refresh)
        df['daily_return'] = df['adj_close'].pct_change() * 100.0
        first_date = df['trade_date'].iloc[0]
        prev_row = self.conn.execute(
            """
            SELECT adj_close FROM price_data
            WHERE asset_id = ? AND trade_date < ? AND adj_close IS NOT NULL
            ORDER BY trade_date DESC LIMIT 1
            """,
            [asset_id, first_date],
        ).fetchone()
        if prev_row and prev_row[0] and float(prev_row[0]) != 0.0 and pd.notnull(df['adj_close'].iloc[0]):
            first_ret = (float(df['adj_close'].iloc[0]) / float(prev_row[0]) - 1.0) * 100.0
            df.loc[df.index[0], 'daily_return'] = first_ret

        tmp_df = pd.DataFrame({
            "asset_id": asset_id,
            "trade_date": df["trade_date"],
            "open": pd.to_numeric(df["open"], errors="coerce").astype("float64") if "open" in df.columns else np.nan,
            "high": pd.to_numeric(df["high"], errors="coerce").astype("float64") if "high" in df.columns else np.nan,
            "low": pd.to_numeric(df["low"], errors="coerce").astype("float64") if "low" in df.columns else np.nan,
            "close": pd.to_numeric(df["close"], errors="coerce").astype("float64") if "close" in df.columns else np.nan,
            "adj_close": pd.to_numeric(df["adj_close"], errors="coerce").astype("float64"),
            "volume": pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0).astype("int64"),
            "daily_return": pd.to_numeric(df["daily_return"], errors="coerce").astype("float64"),
        })
        self.conn.register("_tmp_prices_df", tmp_df)
        try:
            self.conn.execute("""
                INSERT INTO price_data
                (asset_id, trade_date, open, high, low, close, adj_close, volume, daily_return)
                SELECT
                    asset_id,
                    CAST(trade_date AS DATE),
                    NULLIF(CAST(open AS DOUBLE), 'nan'::DOUBLE),
                    NULLIF(CAST(high AS DOUBLE), 'nan'::DOUBLE),
                    NULLIF(CAST(low AS DOUBLE), 'nan'::DOUBLE),
                    NULLIF(CAST(close AS DOUBLE), 'nan'::DOUBLE),
                    NULLIF(CAST(adj_close AS DOUBLE), 'nan'::DOUBLE),
                    CAST(volume AS BIGINT),
                    NULLIF(CAST(daily_return AS DOUBLE), 'nan'::DOUBLE)
                FROM _tmp_prices_df
                ON CONFLICT (asset_id, trade_date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    adj_close = excluded.adj_close,
                    volume = excluded.volume,
                    daily_return = COALESCE(excluded.daily_return, price_data.daily_return)
            """)
        finally:
            self.conn.unregister("_tmp_prices_df")

        return len(tmp_df)

    def get_assets(self) -> List[Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM assets ORDER BY category, symbol").df()
        return df.to_dict(orient="records")

    def get_asset(self, asset_id_or_symbol: str) -> Optional[Dict[str, Any]]:
        res = self.conn.execute(
            "SELECT * FROM assets WHERE id = ? OR symbol = ?", 
            [asset_id_or_symbol, asset_id_or_symbol]
        ).df()
        if res.empty:
            return None
        return res.iloc[0].to_dict()

    def get_prices(
        self, 
        asset_id: str, 
        start_date: Optional[str] = None, 
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        query = "SELECT * FROM price_data WHERE asset_id = ?"
        params = [asset_id]

        if start_date:
            query += " AND trade_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            params.append(end_date)

        query += " ORDER BY trade_date ASC"
        return self.conn.execute(query, params).df()

    def get_events(self) -> List[Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM historical_events ORDER BY start_date ASC").df()
        return df.to_dict(orient="records")

    def save_event_impact(self, metric: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO event_impact_metrics (
                id, event_id, asset_id, pre_event_return_30d, pre_event_return_90d,
                max_drawdown_pct, peak_date, trough_date, recovery_days,
                volatility_before, volatility_during, volatility_spike_ratio,
                post_event_return_1y
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                pre_event_return_30d = excluded.pre_event_return_30d,
                pre_event_return_90d = excluded.pre_event_return_90d,
                max_drawdown_pct = excluded.max_drawdown_pct,
                peak_date = excluded.peak_date,
                trough_date = excluded.trough_date,
                recovery_days = excluded.recovery_days,
                volatility_before = excluded.volatility_before,
                volatility_during = excluded.volatility_during,
                volatility_spike_ratio = excluded.volatility_spike_ratio,
                post_event_return_1y = excluded.post_event_return_1y
        """, [
            metric["id"], metric["event_id"], metric["asset_id"],
            metric.get("pre_event_return_30d"), metric.get("pre_event_return_90d"),
            metric.get("max_drawdown_pct"), metric.get("peak_date"), metric.get("trough_date"),
            metric.get("recovery_days"), metric.get("volatility_before"),
            metric.get("volatility_during"), metric.get("volatility_spike_ratio"),
            metric.get("post_event_return_1y")
        ])

    def get_event_impacts(self, event_id: Optional[str] = None) -> pd.DataFrame:
        query = """
            SELECT 
                m.*,
                a.symbol as asset_symbol,
                a.name as asset_name,
                a.country as asset_country,
                a.category as asset_category,
                e.name as event_name,
                e.start_date as event_start_date,
                e.category as event_category
            FROM event_impact_metrics m
            JOIN assets a ON m.asset_id = a.id
            JOIN historical_events e ON m.event_id = e.id
        """
        params = []
        if event_id:
            query += " WHERE m.event_id = ?"
            params.append(event_id)
        query += " ORDER BY m.max_drawdown_pct ASC"
        return self.conn.execute(query, params).df()

    # =========================================================================
    # Phase 3 — Client & Portfolio CRUD
    # =========================================================================

    def save_client(self, client: Dict[str, Any]) -> str:
        self.conn.execute("""
            INSERT INTO clients (id, name, email, phone, risk_profile, kyc_status,
                pan_number, investment_horizon_years, max_drawdown_tolerance_pct, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                name = excluded.name, email = excluded.email, phone = excluded.phone,
                risk_profile = excluded.risk_profile, kyc_status = excluded.kyc_status,
                pan_number = excluded.pan_number,
                investment_horizon_years = excluded.investment_horizon_years,
                max_drawdown_tolerance_pct = excluded.max_drawdown_tolerance_pct,
                notes = excluded.notes,
                updated_at = now()
        """, [
            client["id"], client["name"], client["email"], client.get("phone"),
            client.get("risk_profile", "Moderate"), client.get("kyc_status", "Pending"),
            client.get("pan_number"), client.get("investment_horizon_years", 5),
            client.get("max_drawdown_tolerance_pct", 20.0), client.get("notes")
        ])
        return client["id"]

    @staticmethod
    def _clean_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None
        return records

    @staticmethod
    def _clean_dict(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not d:
            return None
        for k, v in d.items():
            if pd.isna(v):
                d[k] = None
        return d

    def get_clients(self) -> List[Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM clients ORDER BY created_at DESC").df()
        return self._clean_records(df.to_dict(orient="records"))

    def get_client(self, client_id: str) -> Optional[Dict[str, Any]]:
        res = self.conn.execute("SELECT * FROM clients WHERE id = ?", [client_id]).df()
        return self._clean_dict(res.iloc[0].to_dict()) if not res.empty else None

    def save_portfolio(self, portfolio: Dict[str, Any]) -> str:
        self.conn.execute("""
            INSERT INTO portfolios (id, client_id, name, strategy, benchmark_asset_id,
                status, inception_date, initial_capital, current_cash,
                management_fee_pct, performance_fee_pct, high_water_mark, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                name = excluded.name, strategy = excluded.strategy,
                benchmark_asset_id = excluded.benchmark_asset_id,
                status = excluded.status, current_cash = excluded.current_cash,
                management_fee_pct = excluded.management_fee_pct,
                performance_fee_pct = excluded.performance_fee_pct,
                high_water_mark = excluded.high_water_mark,
                notes = excluded.notes
        """, [
            portfolio["id"], portfolio["client_id"], portfolio["name"],
            portfolio.get("strategy", "Multi-Asset Global"),
            portfolio.get("benchmark_asset_id"),
            portfolio.get("status", "Active"),
            portfolio.get("inception_date"),
            portfolio.get("initial_capital", 0.0),
            portfolio.get("current_cash", 0.0),
            portfolio.get("management_fee_pct", 2.0),
            portfolio.get("performance_fee_pct", 20.0),
            portfolio.get("high_water_mark", 0.0),
            portfolio.get("notes")
        ])
        return portfolio["id"]

    def get_portfolios(self, client_id: Optional[str] = None) -> List[Dict[str, Any]]:
        q = "SELECT * FROM portfolios"
        params = []
        if client_id:
            q += " WHERE client_id = ?"
            params.append(client_id)
        q += " ORDER BY created_at DESC"
        df = self.conn.execute(q, params).df()
        return self._clean_records(df.to_dict(orient="records"))

    def get_portfolio(self, portfolio_id: str) -> Optional[Dict[str, Any]]:
        res = self.conn.execute("SELECT * FROM portfolios WHERE id = ?", [portfolio_id]).df()
        return self._clean_dict(res.iloc[0].to_dict()) if not res.empty else None

    def update_portfolio_cash(self, portfolio_id: str, new_cash: float):
        self.conn.execute("UPDATE portfolios SET current_cash = ? WHERE id = ?", [new_cash, portfolio_id])

    def save_holding(self, holding: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO holdings (id, portfolio_id, asset_id, quantity, avg_cost_price,
                current_price, market_value, unrealized_pnl, unrealized_pnl_pct, weight_pct)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                quantity = excluded.quantity, avg_cost_price = excluded.avg_cost_price,
                current_price = excluded.current_price, market_value = excluded.market_value,
                unrealized_pnl = excluded.unrealized_pnl,
                unrealized_pnl_pct = excluded.unrealized_pnl_pct,
                weight_pct = excluded.weight_pct,
                last_updated = now()
        """, [
            holding["id"], holding["portfolio_id"], holding["asset_id"],
            holding["quantity"], holding["avg_cost_price"],
            holding.get("current_price", 0.0), holding.get("market_value", 0.0),
            holding.get("unrealized_pnl", 0.0), holding.get("unrealized_pnl_pct", 0.0),
            holding.get("weight_pct", 0.0)
        ])

    def get_holdings(self, portfolio_id: str) -> pd.DataFrame:
        return self.conn.execute("""
            SELECT h.*, a.symbol as asset_symbol, a.name as asset_name,
                   a.category as asset_category, a.country as asset_country
            FROM holdings h
            JOIN assets a ON h.asset_id = a.id
            WHERE h.portfolio_id = ? AND h.quantity > 0
            ORDER BY h.market_value DESC
        """, [portfolio_id]).df()

    def delete_holding(self, holding_id: str):
        self.conn.execute("DELETE FROM holdings WHERE id = ?", [holding_id])

    def save_transaction(self, txn: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO transactions (id, portfolio_id, asset_id, action, quantity,
                price, total_value, fees, suggestion_id, executed_by, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                notes = excluded.notes
        """, [
            txn["id"], txn["portfolio_id"], txn["asset_id"], txn["action"],
            txn["quantity"], txn["price"], txn["total_value"],
            txn.get("fees", 0.0), txn.get("suggestion_id"), txn.get("executed_by"),
            txn.get("notes")
        ])

    def get_transactions(self, portfolio_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        df = self.conn.execute("""
            SELECT t.*, a.symbol as asset_symbol, a.name as asset_name
            FROM transactions t
            JOIN assets a ON t.asset_id = a.id
            WHERE t.portfolio_id = ?
            ORDER BY t.executed_at DESC LIMIT ?
        """, [portfolio_id, limit]).df()
        return self._clean_records(df.to_dict(orient="records"))

    def save_trade_suggestion(self, suggestion: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO trade_suggestions (id, portfolio_id, asset_id, action,
                suggested_quantity, suggested_price, confidence_score, reasoning,
                supporting_signals, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                status = excluded.status,
                reviewed_by = excluded.reviewed_by,
                review_notes = excluded.review_notes,
                reviewed_at = excluded.reviewed_at
        """, [
            suggestion["id"], suggestion["portfolio_id"], suggestion["asset_id"],
            suggestion["action"], suggestion["suggested_quantity"],
            suggestion["suggested_price"], suggestion.get("confidence_score", 0.0),
            suggestion.get("reasoning", ""), suggestion.get("supporting_signals", "{}"),
            suggestion.get("status", "PENDING_REVIEW")
        ])

    def update_suggestion_status(self, suggestion_id: str, status: str,
                                  reviewed_by: Optional[str] = None,
                                  review_notes: Optional[str] = None):
        self.conn.execute("""
            UPDATE trade_suggestions 
            SET status = ?, reviewed_by = ?, review_notes = ?, reviewed_at = now()
            WHERE id = ?
        """, [status, reviewed_by, review_notes, suggestion_id])

    def get_trade_suggestions(self, portfolio_id: Optional[str] = None,
                               status: Optional[str] = None) -> List[Dict[str, Any]]:
        q = """
            SELECT ts.*, a.symbol as asset_symbol, a.name as asset_name
            FROM trade_suggestions ts
            JOIN assets a ON ts.asset_id = a.id WHERE 1=1
        """
        params = []
        if portfolio_id:
            q += " AND ts.portfolio_id = ?"
            params.append(portfolio_id)
        if status:
            q += " AND ts.status = ?"
            params.append(status)
        q += " ORDER BY ts.created_at DESC"
        df = self.conn.execute(q, params).df()
        return self._clean_records(df.to_dict(orient="records"))

    def get_suggestion(self, suggestion_id: str) -> Optional[Dict[str, Any]]:
        res = self.conn.execute(
            "SELECT * FROM trade_suggestions WHERE id = ?", [suggestion_id]
        ).df()
        return self._clean_dict(res.iloc[0].to_dict()) if not res.empty else None

    def save_alert(self, alert: Dict[str, Any]):
        self.conn.execute("""
            INSERT INTO alerts (id, portfolio_id, asset_id, alert_type, severity,
                title, message, is_acknowledged)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                is_acknowledged = excluded.is_acknowledged,
                acknowledged_by = excluded.acknowledged_by
        """, [
            alert["id"], alert.get("portfolio_id"), alert.get("asset_id"),
            alert["alert_type"], alert.get("severity", "INFO"),
            alert["title"], alert.get("message", ""), alert.get("is_acknowledged", False)
        ])

    def get_alerts(self, portfolio_id: Optional[str] = None,
                   unacknowledged_only: bool = False, limit: int = 50) -> List[Dict[str, Any]]:
        q = "SELECT * FROM alerts WHERE 1=1"
        params = []
        if portfolio_id:
            q += " AND portfolio_id = ?"
            params.append(portfolio_id)
        if unacknowledged_only:
            q += " AND is_acknowledged = FALSE"
        q += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        df = self.conn.execute(q, params).df()
        return self._clean_records(df.to_dict(orient="records"))

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str):
        self.conn.execute(
            "UPDATE alerts SET is_acknowledged = TRUE, acknowledged_by = ? WHERE id = ?",
            [acknowledged_by, alert_id]
        )

    def close(self):
        self.conn.close()
