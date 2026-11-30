# FinSight AI — User Acceptance Testing (UAT) Checklist (Phase 4 Launch)

## Phase 1: Data & Events
- [ ] All tracked assets return OHLCV coverage via `GET /api/v1/assets`
- [ ] Historical crisis events and cross-country impact metrics query cleanly

## Phase 2: Analytics, ML & Copilot
- [ ] Technical indicators (RSI, MACD, Bollinger, Supertrend) compute without NaN JSON errors
- [ ] Regime classifier (GMM), Anomaly detector (Isolation Forest), and XGBoost event stress predictor return calibrated outputs
- [ ] AI Copilot answers market & historical comparison questions with citations

## Phase 3: Portfolio, Suggestions, Risk & Alerts
- [ ] Client onboarding, KYC status updates, and portfolio creation succeed
- [ ] Buy/Sell execution enforces cash and holding constraints with weighted-average cost basis
- [ ] AI trade suggestions require human review before trade execution
- [ ] Portfolio VaR/CVaR, stress testing, Monte Carlo, concentration limits, and alerts operate end-to-end

## Phase 4: Customer Portal, Security & Production Hardening
- [ ] Unauthenticated requests to protected API endpoints return `401 Unauthorized`
- [ ] Internal users log in with RBAC enforced across `CIO`, `PortfolioManager`, `Analyst`, and `Compliance`
- [ ] Customers (`Client` role) log into Customer Portal (`apps/customer_portal/portal.py`) and see ONLY their own portfolios, holdings, transactions, NAV, fees, and downloadable CSV statement
- [ ] Customers receive `403 Forbidden` when probing Copilot, ML, Suggestions, Clients, Analytics, or another customer's portfolio
- [ ] Audit middleware records all requests in `audit_log`, viewable by `CIO` and `Compliance`
- [ ] Rate limiter protects login and customer endpoints (`429 Too Many Requests` with `Retry-After`)
- [ ] `GET /health` reports healthy DB, ML model status, and config diagnostics
- [ ] DuckDB backup script (`scripts/backup_db.py`) creates verified compressed backup + JSON manifest
