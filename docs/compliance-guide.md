# FinSight AI — Security & Regulatory Compliance Guide

> **Regulatory Notice:** Accepting client capital and executing discretionary or advisory trades is heavily regulated (e.g., SEBI PMS / AIF / RIA in India). Consult specialized securities counsel prior to onboarding live client funds.

---

## 1. Two-Tier Isolation Model

- **AI Isolation Guarantee:** Customers using the Customer Portal (`Client` role) authenticate into a separate application (`apps/customer_portal/portal.py`) and can only invoke `/api/v1/customer/*` endpoints (defined in `apps/customer_portal/api_router.py`, toggleable via `ENABLE_CUSTOMER_PORTAL`).
- **Blocked Internal Endpoints:** All AI Copilot (`/api/v1/copilot/*`), ML predictions (`/api/v1/ml/*`), AI trade suggestions (`/api/v1/suggestions/*`), quantitative analytics (`/api/v1/analytics/*`), and portfolio risk endpoints (`/api/v1/risk/*`) enforce internal RBAC roles and reject `Client` tokens with HTTP `403 Forbidden`.
- **Row-Level Security:** Every `/api/v1/customer/portfolio/{portfolio_id}/*` endpoint validates `portfolio.client_id == user["client_id"]`, blocking horizontal privilege escalation between customers with HTTP `403`.

---

## 2. RBAC Permission Matrix

| Capability | CIO | PortfolioManager | Analyst | Compliance | Client |
|---|---|---|---|---|---|
| Customer Portal (Own Portfolio Only) | — | — | — | — | Read-Only |
| Market Analytics & Event Comparison | Full | Full | Full | Read | Blocked (403) |
| ML Predictions | Full | Full | Full | Blocked (403) | Blocked (403) |
| AI Copilot (RAG) | Full | Full | Full | Read-Only | Blocked (403) |
| Client & Portfolio Write Ops | Full | Full | Blocked (403) | Blocked (403) | Blocked (403) |
| Generate & Review Trade Suggestions | Full | Full | Blocked (403) | View Only | Blocked (403) |
| Execute Trades | Full | Full | Blocked (403) | Blocked (403) | Blocked (403) |
| Audit Logs & Backup Status | Full | Blocked (403) | Blocked (403) | Full | Blocked (403) |
| Provision / Deactivate Users | Full | Blocked (403) | Blocked (403) | Blocked (403) | Blocked (403) |

---

## 3. Immutable Audit Trail & Cryptographic Controls

- **Password Storage:** `bcrypt` work factor 12 (with SHA-256 pre-digest for passwords >72 bytes so bcrypt limits cannot truncate entropy).
- **Session Tokens:** HS256 JWT tokens with 4-hour expiry for internal staff and 30-minute expiry for external clients.
- **Mandatory Trade Audit Lineage:** AI trade suggestions default to `PENDING_REVIEW`, require explicit human approval (`review_suggestion`), and link directly to executed trades (`suggestion_id` FK in `transactions`).
- **API Audit Middleware:** Every non-health HTTP request is captured in DuckDB's `audit_log` table with timestamp, user ID, email, role, HTTP action, resource ID, latency, response status, and client IP.
