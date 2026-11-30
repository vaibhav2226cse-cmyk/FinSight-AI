"""
Live Institutional Cross-Asset Portfolio Allocator (V4 Primary Default & V3 Risk-Balanced Toggle).

Implements the two verified strictly unseen (2022-2026 OOS, 15 bps friction) institutional profiles:
  - V4 (Primary Default): Core Equity Crisis-Shield + 21D Macro Active Cross-Asset Rotation (Ex-WTI 18)
  - V3 (Risk-Balanced / Conservative): Inverse-Volatility Balanced Cross-Asset Rotation (Full 19 Markets)
"""

from typing import Any, Dict, List
import numpy as np

STRATEGY_V4 = "V4"
STRATEGY_V3 = "V3"

HIGH_CONVICTION_CATS = {"COMMODITY", "CRYPTO"}
CYCLICAL_EQUITY_IDS = {"asset_hangseng", "asset_kospi"}
NON_INVESTABLE_IDS = {"asset_indiavix", "asset_csi300"}

STRATEGY_PROFILES: Dict[str, Dict[str, Any]] = {
    STRATEGY_V4: {
        "id": STRATEGY_V4,
        "label": "🛡️ V4: Core Shield + Macro Active (Primary Default)",
        "short_label": "V4 Primary (Core Shield + Macro Active)",
        "rebalance_cadence": "21 Trading Days (Monthly)",
        "universe_label": "18 Investable Markets (Brent Oil active; WTI monitored as duplicate/alert)",
        "description": (
            "Holds core large-cap equities through minor dips while triggering a Structural Crisis Shield below 200-SMA, "
            "actively timing Commodities, Crypto, and cyclical Asian equities, and rotating defensive capital into Gold & healthy uptrends."
        ),
        "oos_benchmarks": {
            "window": "2022–2026 Strictly Unseen OOS (21D Rebalance, 15 bps Fees)",
            "portfolio_net_ret_pct": 60.6,
            "portfolio_cagr_pct": 9.8,
            "portfolio_sharpe": 0.77,
            "portfolio_sortino": 1.04,
            "portfolio_max_dd_pct": -20.5,
            "portfolio_calmar": 0.48,
            "portfolio_21d_win_pct": 59.4,
            "portfolio_21d_rr": "1 : 1.24",
            "bh_net_ret_pct": 60.7,
            "bh_sharpe": 0.67,
            "bh_max_dd_pct": -25.9,
            "equities_net_ret_pct": 46.5,
            "equities_bh_net_ret_pct": 47.3,
            "equities_sharpe": 0.77,
            "equities_bh_sharpe": 0.75,
            "equities_max_dd_pct": -17.2,
            "equities_bh_max_dd_pct": -18.3,
            "macro_net_ret_pct": 63.7,
            "macro_bh_net_ret_pct": 62.9,
            "macro_sharpe": 0.58,
            "macro_bh_sharpe": 0.49,
            "macro_max_dd_pct": -29.7,
            "macro_bh_max_dd_pct": -44.6,
        },
    },
    STRATEGY_V3: {
        "id": STRATEGY_V3,
        "label": "⚖️ V3: Risk-Balanced / Conservative (Vol-Parity)",
        "short_label": "V3 Conservative (Vol-Balanced + Rotation)",
        "rebalance_cadence": "21 Trading Days (Monthly)",
        "universe_label": "19 Investable Markets (Full Coverage via Inverse-Volatility Risk Budgeting)",
        "description": (
            "Weights each market inversely by 60-day trailing volatility (so high-volatility Crypto & Oil don't dominate risk), "
            "pairs Calm-Bull Equity holding with active Commodity/Crypto protection, and rotates spare budget into safe-haven Gold."
        ),
        "oos_benchmarks": {
            "window": "2022–2026 Strictly Unseen OOS (21D Rebalance, 15 bps Fees, 0% Cash)",
            "portfolio_net_ret_pct": 49.4,
            "portfolio_cagr_pct": 8.2,
            "portfolio_sharpe": 0.83,
            "portfolio_sortino": 1.07,
            "portfolio_max_dd_pct": -18.0,
            "portfolio_calmar": 0.46,
            "portfolio_21d_win_pct": 60.2,
            "portfolio_21d_rr": "1 : 1.24",
            "bh_net_ret_pct": 61.1,
            "bh_sharpe": 0.68,
            "bh_max_dd_pct": -24.6,
            "ann_vol_pct": 10.1,
            "bh_ann_vol_pct": 15.5,
        },
    },
}


def _active_regime_multiplier(crit: float) -> float:
    """21D active regime exposure schedule for Commodities, Crypto & Cyclicals."""
    if crit <= 45.0:
        return 1.00
    if crit <= 60.0:
        return 0.60
    if crit <= 72.0:
        return 0.20
    return 0.00


def compute_portfolio_allocation(
    scored_items: List[Dict[str, Any]],
    mode: str = STRATEGY_V4,
) -> Dict[str, Any]:
    """
    Compute live cross-asset target weights across all scored markets using V4 or V3 rules.
    Returns summary totals and a per-asset allocation mapping keyed by asset_id.
    """
    selected_mode = mode if mode in (STRATEGY_V4, STRATEGY_V3) else STRATEGY_V4
    profile = STRATEGY_PROFILES[selected_mode]

    # Identify investable vs monitor-only assets cleanly
    present_ids = {item["snap"]["asset_id"] for item in scored_items}
    skip_wti_in_v4 = selected_mode == STRATEGY_V4 and "asset_crude_brent" in present_ids

    investable: List[Dict[str, Any]] = []
    excluded_reasons: Dict[str, str] = {}

    for item in scored_items:
        aid = item["snap"]["asset_id"]
        if aid == "asset_indiavix":
            excluded_reasons[aid] = "Volatility Hedge Index (Signal Gauge Only)"
            continue
        if aid == "asset_csi300":
            excluded_reasons[aid] = "Insufficient History (N/A Backtest)"
            continue
        if skip_wti_in_v4 and aid == "asset_crude_wti":
            excluded_reasons[aid] = "Monitor Only (Brent active in V4)"
            continue
        investable.append(item)

    n_assets = len(investable)
    per_asset: Dict[str, Dict[str, Any]] = {}

    if n_assets == 0:
        return {
            "mode": selected_mode,
            "profile": profile,
            "invested_pct": 0.0,
            "cash_reserve_pct": 100.0,
            "allocations": per_asset,
            "rows": [],
            "top_leaders": [],
        }

    # Extract state arrays
    aids = [x["snap"]["asset_id"] for x in investable]
    names = [x["snap"]["name"] for x in investable]
    cats = [x["snap"]["category"] for x in investable]
    crits = np.array([float(x["ai"]["critical_pct"]) for x in investable], dtype=float)
    tech_list = [x["ai"].get("technical_metrics", {}) for x in investable]
    vol_list = [x["ai"].get("volatility_metrics", {}) for x in investable]

    ab200 = np.array([bool(t.get("above_200", True)) for t in tech_list], dtype=bool)
    stb = np.array(
        [
            bool(t["supertrend_bull"]) if t.get("supertrend_bull") is not None else bool(ab200[i])
            for i, t in enumerate(tech_list)
        ],
        dtype=bool,
    )
    vols = np.array([float(v.get("ann_vol_60d", 0.25)) for v in vol_list], dtype=float)

    # 1. Base Risk Budget
    if selected_mode == STRATEGY_V3:
        inv_v = 1.0 / np.clip(vols, 0.12, 0.65)
        base_w = inv_v / np.sum(inv_v)
        base_w = np.minimum(base_w, 0.11)
        base_w = base_w / np.sum(base_w)
    else:
        base_w = np.full(n_assets, 1.0 / n_assets, dtype=float)

    # 2. Regime Multiplier
    mult = np.ones(n_assets, dtype=float)
    for i in range(n_assets):
        c = crits[i]
        cat = cats[i]
        aid = aids[i]
        if selected_mode == STRATEGY_V3:
            if cat == "INDEX":
                mult[i] = 1.00 if c <= 65.0 else (0.45 if c <= 73.0 else 0.00)
            else:
                mult[i] = _active_regime_multiplier(c)
        else:
            if cat in HIGH_CONVICTION_CATS or aid in CYCLICAL_EQUITY_IDS:
                mult[i] = _active_regime_multiplier(c)
            else:
                mult[i] = 1.00 if (c < 71.0 or ab200[i]) else 0.25

    w = base_w * mult

    # 3. Unlevered Cross-Asset Regime Rotation (Safe-Haven Gold & Healthy Bulls)
    freed = max(0.0, 1.0 - float(np.sum(w)))
    rotated_delta = np.zeros(n_assets, dtype=float)
    if freed > 0.005:
        cap_per_asset = 0.14 if n_assets >= 15 else (0.16 if n_assets >= 8 else min(0.35, 2.2 / max(1, n_assets)))
        desire = np.zeros(n_assets, dtype=float)
        for i in range(n_assets):
            if w[i] < cap_per_asset - 1e-4:
                if cats[i] == "INDEX" and crits[i] <= 46.0 and ab200[i]:
                    desire[i] = 1.2 if stb[i] else 0.6
                elif aids[i] == "asset_gold" and crits[i] <= 50.0 and ab200[i]:
                    desire[i] = 2.6
                elif cats[i] in HIGH_CONVICTION_CATS and crits[i] <= 42.0 and stb[i]:
                    desire[i] = 1.0
        if np.sum(desire) > 0:
            rem = freed
            for _ in range(4):
                if rem <= 1e-5 or np.sum(desire) <= 0:
                    break
                share = rem * (desire / np.sum(desire))
                room = np.maximum(0.0, cap_per_asset - w)
                add = np.minimum(share, room)
                w += add
                rotated_delta += add
                rem -= float(np.sum(add))
                desire[w >= cap_per_asset - 1e-5] = 0.0

    # Assemble per-asset annotations & sorted table rows
    rows: List[Dict[str, Any]] = []
    for i, item in enumerate(investable):
        aid = aids[i]
        tgt_pct = round(float(w[i]) * 100.0, 1)
        base_pct = round(float(base_w[i]) * 100.0, 1)
        rot_pct = round(float(rotated_delta[i]) * 100.0, 1)
        m_val = float(mult[i])
        withdraw_pct = max(0, 100 - round(m_val * 100))
        c = float(crits[i])
        cat = cats[i]
        short_alpha = item["ai"].get("short_alpha") or {}
        short_status = short_alpha.get("status", "NO_SHORT")
        short_label = short_alpha.get("label", "NO SHORT SIGNAL")
        short_reason = short_alpha.get("reason", "")
        short_oos_note = short_alpha.get("oos_note", "")

        if selected_mode == STRATEGY_V4 and cat == "INDEX" and aid not in CYCLICAL_EQUITY_IDS:
            if m_val >= 0.99:
                role = "Safe-Haven Boost" if rot_pct >= 0.5 else ("Rotation Leader" if rot_pct > 0.2 else "Core Equity Hold")
                call = f"HOLD {tgt_pct:.1f}%" if rot_pct < 0.3 else f"OVERWEIGHT {tgt_pct:.1f}%"
                withdraw_action = "0% Exit (Hold Core)" if rot_pct < 0.3 else f"ADD +{rot_pct:.1f}% (Rotation)"
            else:
                role = "Crisis Shield (Bear Guard)"
                call = f"WITHDRAW {withdraw_pct}% -> {tgt_pct:.1f}%"
                withdraw_action = f"WITHDRAW {withdraw_pct}% (Keep {round(m_val * 100)}% Shield)"
        else:
            if aid == "asset_gold" and rot_pct >= 0.5:
                role = "Safe-Haven Rotation"
                call = f"OVERWEIGHT {tgt_pct:.1f}% (+Gold Hedge)"
                withdraw_action = f"ADD +{rot_pct:.1f}% (Safe-Haven)"
            elif m_val >= 0.99:
                role = "Rotation Leader" if rot_pct >= 0.3 else ("Calm-Bull Hold" if cat == "INDEX" else "High-Conviction Long")
                call = f"INVEST {tgt_pct:.1f}%" if rot_pct < 0.3 else f"OVERWEIGHT {tgt_pct:.1f}%"
                withdraw_action = "0% Exit (Stay Invested)" if rot_pct < 0.3 else f"ADD +{rot_pct:.1f}% (Rotation)"
            elif m_val >= 0.40:
                role = "Partial Trim / Withdraw"
                call = f"WITHDRAW {withdraw_pct}% -> {tgt_pct:.1f}%"
                withdraw_action = f"WITHDRAW {withdraw_pct}% (Trim Gains)"
            elif m_val > 0.0:
                role = "High-Risk Exit Shield"
                call = f"WITHDRAW {withdraw_pct}% -> {tgt_pct:.1f}%"
                withdraw_action = f"WITHDRAW {withdraw_pct}% (Preserve Capital)"
            else:
                role = "Risk-Off Cash Shield"
                call = "WITHDRAW 100% -> 0.0% Cash"
                withdraw_action = "WITHDRAW 100% (Full Exit to Cash)"

        info = {
            "asset_id": aid,
            "name": names[i],
            "category": cat,
            "critical_pct": c,
            "ann_vol_60d_pct": round(float(vols[i]) * 100.0, 1),
            "above_200": bool(ab200[i]),
            "base_weight_pct": base_pct,
            "rotation_boost_pct": rot_pct,
            "target_weight_pct": tgt_pct,
            "multiplier_pct": round(m_val * 100.0),
            "withdraw_pct": withdraw_pct,
            "withdraw_action": withdraw_action,
            "short_status": short_status,
            "short_label": short_label,
            "short_reason": short_reason,
            "short_oos_note": short_oos_note,
            "role": role,
            "signal_call": call,
        }
        per_asset[aid] = info
        rows.append(info)

    # Include non-investable/monitored entries in mapping for badge completeness
    for item in scored_items:
        aid = item["snap"]["asset_id"]
        if aid in excluded_reasons and aid not in per_asset:
            sa = item["ai"].get("short_alpha") or {}
            per_asset[aid] = {
                "asset_id": aid,
                "name": item["snap"]["name"],
                "category": item["snap"]["category"],
                "critical_pct": float(item["ai"]["critical_pct"]),
                "ann_vol_60d_pct": round(float(item["ai"].get("volatility_metrics", {}).get("ann_vol_60d", 0.25)) * 100.0, 1),
                "above_200": bool(item["ai"].get("technical_metrics", {}).get("above_200", True)),
                "base_weight_pct": 0.0,
                "rotation_boost_pct": 0.0,
                "target_weight_pct": 0.0,
                "multiplier_pct": 0,
                "withdraw_pct": int(item["ai"].get("withdraw_pct", 0)),
                "withdraw_action": item["ai"].get("withdraw_call", "MONITOR ONLY"),
                "short_status": sa.get("status", "NO_SHORT"),
                "short_label": sa.get("label", "NO SHORT SIGNAL"),
                "short_reason": sa.get("reason", ""),
                "short_oos_note": sa.get("oos_note", ""),
                "role": excluded_reasons[aid],
                "signal_call": "MONITOR ONLY (0.0%)",
            }

    rows.sort(key=lambda r: r["target_weight_pct"], reverse=True)
    invested_pct = min(100.0, round(float(np.sum(w)) * 100.0, 1))
    cash_reserve_pct = round(max(0.0, 100.0 - invested_pct), 1)
    top_leaders = [r for r in rows if r["rotation_boost_pct"] >= 0.3][:3]
    withdraw_alerts = sorted(
        [r for r in rows if r["withdraw_pct"] > 0],
        key=lambda r: (r["withdraw_pct"], r["critical_pct"]),
        reverse=True,
    )
    short_signals = [r for r in per_asset.values() if r["short_status"] in ("SHORT_ACTIVE", "SHORT_WATCH")]
    squeeze_blocked_count = sum(1 for r in per_asset.values() if r["short_status"] == "AVOID_SHORT_SQUEEZE")

    return {
        "mode": selected_mode,
        "profile": profile,
        "invested_pct": invested_pct,
        "cash_reserve_pct": cash_reserve_pct,
        "investable_count": n_assets,
        "allocations": per_asset,
        "rows": rows,
        "top_leaders": top_leaders,
        "withdraw_alerts": withdraw_alerts,
        "short_signals": short_signals,
        "squeeze_blocked_count": squeeze_blocked_count,
    }
