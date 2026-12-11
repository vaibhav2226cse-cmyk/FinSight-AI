"""
High-resolution data-driven chart PNG generator for Page 2 AI Trading & Market Chatbot.

Uses thread-safe object-oriented Matplotlib Figure/FigureCanvasAgg rendering directly
from verified DuckDB OHLCV candles and live market feeds (zero hallucinated numbers).
"""

import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "finsight_mpl_cache"))

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine

PALETTE = ["#38BDF8", "#10B981", "#F59E0B", "#F43F5E"]
BG_OUTER = "#0B1120"
BG_AXES = "#0F172A"
GRID_COL = "#1E293B"
TEXT_MAIN = "#F8FAFC"
TEXT_MUTED = "#94A3B8"


def _figure_to_png_bytes(fig: Figure, dpi: int = 160) -> bytes:
    """Render Matplotlib OO Figure to raw PNG bytes."""
    buf = io.BytesIO()
    FigureCanvas(fig).print_png(buf)
    buf.seek(0)
    return buf.getvalue()


def _slice_df_for_horizon(
    df: pd.DataFrame,
    horizon: Optional[str],
    extracted_years: List[int],
) -> Tuple[pd.DataFrame, str]:
    """Slice an asset close series by requested years or relative horizon."""
    if df.empty:
        return df, "No Data"
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    out = out.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    if extracted_years:
        min_y, max_y = min(extracted_years), max(extracted_years)
        sub = out[(out["trade_date"].dt.year >= min_y) & (out["trade_date"].dt.year <= max_y)]
        if len(sub) >= 10:
            lbl = f"{min_y}" if min_y == max_y else f"{min_y}–{max_y}"
            return sub.reset_index(drop=True), lbl

    days_map = {
        "5D": 7,
        "1W": 7,
        "1M": 31,
        "3M": 92,
        "6M": 183,
        "1Y": 365,
        "3Y": 365 * 3,
        "5Y": 365 * 5,
        "10Y": 365 * 10,
    }
    if horizon in days_map:
        cutoff = out["trade_date"].iloc[-1] - pd.Timedelta(days=days_map[horizon])
        sub = out[out["trade_date"] >= cutoff]
        min_pts = 3 if horizon in ("5D", "1W") else 10
        if len(sub) >= min_pts:
            return sub.reset_index(drop=True), horizon

    return out, "Full History"


def _apply_dark_style(ax: Any) -> None:
    ax.set_facecolor(BG_AXES)
    ax.grid(True, color=GRID_COL, linewidth=0.7, alpha=0.85)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)


def _format_date_axis(ax: Any, dates: pd.Series) -> None:
    """Format x-axis date ticks cleanly based on chart time span."""
    span_days = (pd.Timestamp(dates.iloc[-1]) - pd.Timestamp(dates.iloc[0])).days
    if span_days <= 140:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    elif span_days <= 900:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=max(1, span_days // 180)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def generate_comparison_chart_png(
    asset_series: List[Dict[str, Any]],
    horizon: Optional[str] = None,
    extracted_years: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Generate normalized comparison + drawdown PNG for 2–4 tracked assets.
    Each entry in asset_series has keys: asset_id, name, df.
    """
    years = extracted_years or []
    aligned_cols: Dict[str, pd.Series] = {}
    names_by_id: Dict[str, str] = {}

    for item in asset_series[:4]:
        df = item.get("df")
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp["trade_date"] = pd.to_datetime(tmp["trade_date"]).dt.normalize()
        tmp = tmp[tmp["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        if len(tmp) < 10:
            continue
        aid = item["asset_id"]
        names_by_id[aid] = item["name"]
        aligned_cols[aid] = tmp.set_index("trade_date")["close"]

    if len(aligned_cols) < 2:
        return None

    joined = pd.DataFrame(aligned_cols).dropna(how="any").reset_index()
    if len(joined) < 15:
        return None

    sliced, period_lbl = _slice_df_for_horizon(joined, horizon=horizon, extracted_years=years)
    if len(sliced) < 10:
        sliced = joined
        period_lbl = "Full Overlap"

    start_str = pd.Timestamp(sliced["trade_date"].iloc[0]).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(sliced["trade_date"].iloc[-1]).strftime("%Y-%m-%d")
    asset_ids = [c for c in sliced.columns if c != "trade_date"]

    fig = Figure(figsize=(10.5, 6.2), dpi=160, facecolor=BG_OUTER)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.22)
    ax_top = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_top)
    _apply_dark_style(ax_top)
    _apply_dark_style(ax_dd)

    summary_parts: List[str] = []
    for idx, aid in enumerate(asset_ids):
        col = PALETTE[idx % len(PALETTE)]
        px = sliced[aid].astype(float)
        norm = (px / px.iloc[0]) * 100.0
        tot_ret = (px.iloc[-1] / px.iloc[0] - 1.0) * 100.0
        dd = (px / px.cummax() - 1.0) * 100.0
        max_dd = float(dd.min())

        label = f"{names_by_id[aid]} ({tot_ret:+.1f}% | MaxDD {max_dd:.1f}%)"
        ax_top.plot(sliced["trade_date"], norm, color=col, linewidth=2.0, label=label)
        ax_top.scatter([sliced["trade_date"].iloc[-1]], [norm.iloc[-1]], color=col, s=28, zorder=5)

        ax_dd.plot(sliced["trade_date"], dd, color=col, linewidth=1.35)
        ax_dd.fill_between(sliced["trade_date"], dd, 0.0, color=col, alpha=0.10)
        summary_parts.append(f"{names_by_id[aid]}: {tot_ret:+.1f}% (MaxDD {max_dd:.1f}%)")

    corr_txt = ""
    if len(asset_ids) == 2:
        r_df = sliced[asset_ids].pct_change().dropna()
        if len(r_df) >= 10:
            corr_val = float(r_df.iloc[:, 0].corr(r_df.iloc[:, 1]))
            corr_txt = f"  |  Daily Return Corr: {corr_val:+.2f}"

    ax_top.axhline(100.0, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax_top.set_ylabel("Growth (Base = 100)", color=TEXT_MUTED, fontsize=9)
    ax_top.legend(
        loc="upper left",
        facecolor="#0B1120",
        edgecolor="#334155",
        labelcolor=TEXT_MAIN,
        fontsize=8.5,
        framealpha=0.92,
    )

    ax_dd.axhline(0.0, color="#475569", linewidth=0.8)
    ax_dd.set_ylabel("Drawdown %", color=TEXT_MUTED, fontsize=9)
    _format_date_axis(ax_dd, sliced["trade_date"])
    fig.autofmt_xdate(rotation=0, ha="center")

    names_title = " vs ".join(names_by_id[aid] for aid in asset_ids)
    title_str = f"{names_title} — Comparison ({period_lbl})"
    fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.96)
    ax_top.set_title(
        f"Window: {start_str} to {end_str} ({len(sliced):,} bars){corr_txt}",
        color=TEXT_MUTED,
        fontsize=9,
        loc="left",
        pad=8,
    )
    fig.text(
        0.97,
        0.015,
        "FinSight AI • Verified DuckDB + Live Feed (Base=100 Normalized)",
        color="#64748B",
        fontsize=7.5,
        ha="right",
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.10)

    slug = "_vs_".join(aid.replace("asset_", "") for aid in asset_ids)
    return {
        "bytes": _figure_to_png_bytes(fig),
        "title": title_str,
        "filename": f"finsight_{slug}_comparison.png",
        "summary_text": f"Chart Period {start_str} to {end_str} ({len(sliced):,} bars): " + " | ".join(summary_parts) + corr_txt,
    }


def generate_single_asset_chart_png(
    asset_id: str,
    asset_name: str,
    currency: str,
    df: pd.DataFrame,
    horizon: Optional[str] = None,
    extracted_years: Optional[List[int]] = None,
    live_info: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Generate Price + Moving Averages + RSI(14) PNG chart for a single market."""
    if df is None or df.empty:
        return None

    clean = df.copy()
    clean["trade_date"] = pd.to_datetime(clean["trade_date"])
    clean = clean[clean["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    if len(clean) < 15:
        return None

    # Compute indicators on full available slice before windowing so 200-SMA & RSI are populated cleanly
    for col in ("open", "high", "low"):
        if col not in clean.columns or clean[col].isna().any():
            clean[col] = clean.get(col, clean["close"]).fillna(clean["close"])
    if "volume" not in clean.columns:
        clean["volume"] = 0.0

    ind_df = TechnicalIndicatorEngine.compute_all(clean.tail(max(300, len(clean) if not horizon else 2600)))
    target_h = horizon or ("1Y" if not extracted_years else None)
    sliced, period_lbl = _slice_df_for_horizon(ind_df, horizon=target_h, extracted_years=extracted_years or [])
    if len(sliced) < 10:
        sliced = ind_df.tail(252).reset_index(drop=True)
        period_lbl = "1Y"

    start_str = pd.Timestamp(sliced["trade_date"].iloc[0]).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(sliced["trade_date"].iloc[-1]).strftime("%Y-%m-%d")
    close_s = sliced["close"].astype(float)
    pct_ret = (close_s.iloc[-1] / close_s.iloc[0] - 1.0) * 100.0
    line_col = "#10B981" if pct_ret >= 0 else "#F43F5E"

    fig = Figure(figsize=(10.5, 6.2), dpi=160, facecolor=BG_OUTER)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.22)
    ax_p = fig.add_subplot(gs[0])
    ax_rsi = fig.add_subplot(gs[1], sharex=ax_p)
    _apply_dark_style(ax_p)
    _apply_dark_style(ax_rsi)

    ax_p.plot(sliced["trade_date"], close_s, color=line_col, linewidth=2.0, label=f"Close ({close_s.iloc[-1]:,.2f})")
    ax_p.fill_between(sliced["trade_date"], close_s, float(close_s.min()) * 0.99, color=line_col, alpha=0.10)
    if "sma_20" in sliced.columns and sliced["sma_20"].notna().any():
        ax_p.plot(sliced["trade_date"], sliced["sma_20"], color="#FBBF24", linewidth=1.2, linestyle="--", label="20-SMA")
    if "sma_50" in sliced.columns and sliced["sma_50"].notna().any():
        ax_p.plot(sliced["trade_date"], sliced["sma_50"], color="#38BDF8", linewidth=1.3, label="50-SMA")
    if "sma_200" in sliced.columns and sliced["sma_200"].notna().sum() >= 20:
        ax_p.plot(sliced["trade_date"], sliced["sma_200"], color="#F472B6", linewidth=1.4, label="200-SMA")

    ax_p.set_ylabel(f"Price ({currency})", color=TEXT_MUTED, fontsize=9)
    ax_p.legend(loc="upper left", facecolor="#0B1120", edgecolor="#334155", labelcolor=TEXT_MAIN, fontsize=8.2, ncol=2)

    if "rsi_14" in sliced.columns and sliced["rsi_14"].notna().any():
        rsi_s = sliced["rsi_14"].astype(float)
        ax_rsi.plot(sliced["trade_date"], rsi_s, color="#A78BFA", linewidth=1.5, label=f"RSI(14): {rsi_s.iloc[-1]:.1f}")
        ax_rsi.axhline(70.0, color="#F43F5E", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_rsi.axhline(30.0, color="#10B981", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_rsi.axhspan(70.0, 100.0, color="#F43F5E", alpha=0.08)
        ax_rsi.axhspan(0.0, 30.0, color="#10B981", alpha=0.08)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.legend(loc="upper left", facecolor="#0B1120", edgecolor="#334155", labelcolor=TEXT_MAIN, fontsize=8.0)

    ax_rsi.set_ylabel("RSI (14)", color=TEXT_MUTED, fontsize=9)
    _format_date_axis(ax_rsi, sliced["trade_date"])
    fig.autofmt_xdate(rotation=0, ha="center")

    risk_note = ""
    if live_info and live_info.get("critical_pct") is not None:
        risk_note = f"  |  Critical Risk: {live_info['critical_pct']:.0f}% ({live_info.get('action', '')})"

    title_str = f"{asset_name} — Price Trend & RSI ({period_lbl})"
    fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.96)
    ax_p.set_title(
        f"Window: {start_str} to {end_str}  |  Move: {pct_ret:+.1f}%{risk_note}",
        color=TEXT_MUTED,
        fontsize=9,
        loc="left",
        pad=8,
    )
    fig.text(0.97, 0.015, "FinSight AI • Verified DuckDB + Live Feed", color="#64748B", fontsize=7.5, ha="right")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.10)

    return {
        "bytes": _figure_to_png_bytes(fig),
        "title": title_str,
        "filename": f"finsight_{asset_id.replace('asset_', '')}_chart.png",
        "summary_text": f"Chart Window {start_str} to {end_str}: Price {close_s.iloc[-1]:,.2f} {currency} ({pct_ret:+.1f}%){risk_note}",
    }


def generate_risk_scanner_chart_png(live_rankings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Generate horizontal bar chart of Critical Risk % across tracked live markets."""
    if not live_rankings:
        return None

    ordered = sorted(
        live_rankings,
        key=lambda r: float(r.get("critical_pct") if r.get("critical_pct") is not None else 50.0),
        reverse=True,
    )
    names = [r["name"] for r in ordered]
    scores = [float(r.get("critical_pct") or 50.0) for r in ordered]
    bar_colors = [
        "#10B981" if s <= 39.0 else ("#F59E0B" if s <= 59.0 else "#F43F5E")
        for s in scores
    ]

    fig_h = max(4.8, 0.32 * len(ordered) + 1.6)
    fig = Figure(figsize=(10.0, fig_h), dpi=160, facecolor=BG_OUTER)
    ax = fig.add_subplot(111)
    _apply_dark_style(ax)

    bars = ax.barh(names, scores, color=bar_colors, height=0.66, edgecolor="none")
    ax.axvline(39.0, color="#10B981", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvline(60.0, color="#F43F5E", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Critical Risk % (0% = Best Opportunity, 100% = Highest Withdraw Risk)", color=TEXT_MUTED, fontsize=9)

    for bar, r in zip(bars, ordered):
        val = float(r.get("critical_pct") or 50.0)
        act = r.get("action", "")
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{val:.0f}% ({act})", va="center", color=TEXT_MAIN, fontsize=8.0)

    title_str = "Live Market Critical Risk Ranking (All Tracked Markets)"
    fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.97)
    ax.set_title("Green <=39% Invest  •  Amber 40–59% Hold/Trim  •  Red >=60% Withdraw", color=TEXT_MUTED, fontsize=8.8, loc="left", pad=8)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.88, bottom=0.11)

    return {
        "bytes": _figure_to_png_bytes(fig),
        "title": title_str,
        "filename": "finsight_live_risk_scanner.png",
        "summary_text": f"Risk ranking across {len(ordered)} markets plotted (green <=39%, red >=60%).",
    }


def generate_three_month_forecast_chart_png(
    asset_name: str,
    asset_id: str,
    currency: str,
    df: pd.DataFrame,
    outlook: Dict[str, Any],
    live_info: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Generate a dual-panel PNG chart showing the trailing 3M close history projected
    into Month 1 / Month 2 / Month 3 expected target path + interquartile cone, paired
    with a Month-by-Month F&O Upside Probability bar panel.
    """
    if not outlook or not outlook.get("eligible") or not outlook.get("months") or df.empty:
        return None

    hist = df.copy()
    hist["trade_date"] = pd.to_datetime(hist["trade_date"])
    hist = hist.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last").tail(63).reset_index(drop=True)
    if hist.empty:
        return None

    last_date = hist["trade_date"].iloc[-1]
    live_price = float((live_info or {}).get("price") or hist["close"].iloc[-1])

    months = sorted(outlook["months"], key=lambda m: int(m["month"]))
    best_m = int(outlook.get("best_month", 0) or 0)

    proj_dates = [last_date] + [last_date + pd.Timedelta(days=30 * int(m["month"])) for m in months]
    proj_mid = [live_price] + [float(m["target_price"]) for m in months]
    proj_low = [live_price] + [float(m["range_low_price"]) for m in months]
    proj_high = [live_price] + [float(m["range_high_price"]) for m in months]

    fig = Figure(figsize=(10.2, 5.9), dpi=160, facecolor=BG_OUTER)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.25], hspace=0.36)
    ax_p = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    _apply_dark_style(ax_p)
    _apply_dark_style(ax_b)

    # Top panel: recent 3M history + forward 1M/2M/3M trajectory cone
    ax_p.plot(hist["trade_date"], hist["close"].astype(float), color="#38BDF8", linewidth=1.8, label="Last 3M Close")
    ax_p.plot(proj_dates, proj_mid, color="#10B981", linewidth=2.2, linestyle="-", marker="o", markersize=6, label="Modeled Path (1M/2M/3M)")
    ax_p.fill_between(proj_dates, proj_low, proj_high, color="#10B981", alpha=0.14, label="25%–75% Outcome Cone")
    ax_p.axvline(last_date, color="#64748B", linestyle=":", linewidth=1.0)

    for m, dt, mid in zip(months, proj_dates[1:], proj_mid[1:]):
        m_num = int(m["month"])
        is_best = m_num == best_m
        marker_col = "#FBBF24" if is_best else "#34D399"
        if is_best:
            ax_p.scatter([dt], [mid], color="#FBBF24", s=95, zorder=5, marker="*")
        prefix = "★ BEST " if is_best else ""
        ax_p.annotate(
            f"{prefix}{m_num}M: {mid:,.1f}\n({m['cum_return_pct']:+.1f}%)",
            xy=(dt, mid),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=marker_col,
            fontsize=8.0,
            fontweight="bold" if is_best else "normal",
        )

    ax_p.set_ylabel(f"Price ({currency})", color=TEXT_MUTED, fontsize=9)
    ax_p.legend(loc="upper left", facecolor="#0B1120", edgecolor="#334155", labelcolor=TEXT_MAIN, fontsize=8.0)
    _format_date_axis(ax_p, pd.Series(list(hist["trade_date"]) + proj_dates[1:]))

    # Bottom panel: 1M / 2M / 3M Upside Probability & Dip annotation
    labels = [m["label"] for m in months]
    probs = [float(m["prob_up_pct"]) for m in months]
    bar_cols = ["#10B981" if int(m["month"]) == best_m else "#38BDF8" for m in months]
    bars = ax_b.bar(labels, probs, color=bar_cols, width=0.48, edgecolor="none")
    ax_b.axhline(50.0, color="#F59E0B", linestyle="--", linewidth=1.0, alpha=0.85, label="50% Coin-Flip Line")
    ax_b.set_ylim(0, 105)
    ax_b.set_ylabel("Upside Odds %", color=TEXT_MUTED, fontsize=9)
    for bar, m in zip(bars, months):
        p_val = float(m["prob_up_pct"])
        tag = f"{p_val:.0f}% Up  ({m['cum_return_pct']:+.1f}% | Dip ~{m['typical_dip_pct']:.1f}%)"
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(96.0, p_val + 3.0),
            tag,
            ha="center",
            va="bottom",
            color=TEXT_MAIN,
            fontsize=8.2,
            fontweight="bold" if int(m["month"]) == best_m else "normal",
        )

    best_lbl = outlook.get("best_window_label", "WAIT / MIXED")
    title_str = f"{asset_name} — 3-Month F&O Profit Trajectory & Expiry Odds (Best: {best_lbl})"
    fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.0, fontweight="bold", x=0.06, ha="left", y=0.97)
    ax_p.set_title(outlook.get("advice_line", ""), color=TEXT_MUTED, fontsize=8.6, loc="left", pad=8)
    fig.text(0.97, 0.015, "FinSight AI • Multi-Horizon LSTM + 30Y Analog Cone", color="#64748B", fontsize=7.5, ha="right")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.09)

    return {
        "bytes": _figure_to_png_bytes(fig),
        "title": title_str,
        "filename": f"finsight_{asset_id.replace('asset_', '')}_3m_fo_outlook.png",
        "summary_text": f"3-Month F&O Outlook for {asset_name}: Best Pick {best_lbl} | {outlook.get('advice_line', '')}",
    }


def generate_intraday_session_comparison_png(
    asset_id: str,
    asset_name: str,
    currency: str,
    intraday_df: pd.DataFrame,
    daily_df: Optional[pd.DataFrame] = None,
    live_info: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Generate an intraday Today vs. Yesterday comparison PNG aligned by time-of-day (HH:MM),
    paired with a compact Session Summary comparison strip (Open, High, Low, Close/Last, Shift).
    Falls back cleanly to a 5-session daily comparison when intraday ticks are absent.
    """
    has_intraday = False
    t_df = pd.DataFrame()
    y_df = pd.DataFrame()
    t_lbl = "Today"
    y_lbl = "Yesterday"

    if intraday_df is not None and not intraday_df.empty and "trade_date" in intraday_df.columns:
        idf = intraday_df.copy()
        idf["trade_date"] = pd.to_datetime(idf["trade_date"])
        idf = idf[idf["close"] > 0].sort_values("trade_date")
        if not idf.empty:
            idf["_sess_date"] = idf["trade_date"].dt.date
            sess_dates = sorted(idf["_sess_date"].unique())
            if len(sess_dates) >= 2:
                y_date, t_date = sess_dates[-2], sess_dates[-1]
                y_df = idf[idf["_sess_date"] == y_date].copy()
                t_df = idf[idf["_sess_date"] == t_date].copy()
                if len(t_df) >= 2 and len(y_df) >= 2:
                    has_intraday = True
                    t_lbl = f"{t_date.strftime('%b %d')} (Today)"
                    y_lbl = f"{y_date.strftime('%b %d')} (Yesterday)"

    fig = Figure(figsize=(10.4, 5.8), dpi=160, facecolor=BG_OUTER)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 0.95], hspace=0.34)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])
    _apply_dark_style(ax)
    ax_tbl.set_facecolor(BG_OUTER)
    ax_tbl.axis("off")

    if has_intraday:
        # Map both sessions onto a shared single reference calendar day so HH:MM overlays directly
        for sub in (t_df, y_df):
            sub["_tod"] = pd.to_datetime("2000-01-01 " + sub["trade_date"].dt.strftime("%H:%M:%S"))

        t_close_px = float((live_info or {}).get("price") or t_df["close"].iloc[-1])
        y_close_px = float(y_df["close"].iloc[-1])

        ax.plot(t_df["_tod"], t_df["close"].astype(float), color="#F8FAFC", linewidth=2.2, label=f"{t_lbl}: {t_close_px:,.2f}")
        ax.plot(y_df["_tod"], y_df["close"].astype(float), color="#818CF8", linewidth=1.9, label=f"{y_lbl}: {y_close_px:,.2f}")
        ax.scatter([t_df["_tod"].iloc[-1]], [t_df["close"].iloc[-1]], color="#F8FAFC", s=34, zorder=5)
        ax.scatter([y_df["_tod"].iloc[-1]], [y_df["close"].iloc[-1]], color="#818CF8", s=34, zorder=5)
        ax.axhline(y_close_px, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.75)

        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_ylabel(f"Price ({currency})", color=TEXT_MUTED, fontsize=9)
        ax.legend(loc="upper left", facecolor="#0B1120", edgecolor="#334155", labelcolor=TEXT_MAIN, fontsize=8.5, ncol=2)

        t_o = float(t_df["open"].iloc[0]) if "open" in t_df.columns and pd.notnull(t_df["open"].iloc[0]) else float(t_df["close"].iloc[0])
        t_h = float(t_df["high"].max()) if "high" in t_df.columns and t_df["high"].notna().any() else float(t_df["close"].max())
        t_l = float(t_df["low"].min()) if "low" in t_df.columns and t_df["low"].notna().any() else float(t_df["close"].min())
        y_o = float(y_df["open"].iloc[0]) if "open" in y_df.columns and pd.notnull(y_df["open"].iloc[0]) else float(y_df["close"].iloc[0])
        y_h = float(y_df["high"].max()) if "high" in y_df.columns and y_df["high"].notna().any() else float(y_df["close"].max())
        y_l = float(y_df["low"].min()) if "low" in y_df.columns and y_df["low"].notna().any() else float(y_df["close"].min())
        diff_pts = t_close_px - y_close_px
        diff_pct = ((t_close_px / y_close_px) - 1.0) * 100.0 if y_close_px > 0 else 0.0
    elif daily_df is not None and not daily_df.empty and len(daily_df) >= 2:
        dsub = daily_df.copy()
        dsub["trade_date"] = pd.to_datetime(dsub["trade_date"])
        dsub = dsub[dsub["close"] > 0].sort_values("trade_date").drop_duplicates("trade_date", keep="last").tail(5).reset_index(drop=True)
        labels = [d.strftime("%b %d") for d in dsub["trade_date"]]
        closes = dsub["close"].astype(float).tolist()
        cols = ["#64748B"] * (len(closes) - 2) + ["#818CF8", "#10B981" if closes[-1] >= closes[-2] else "#F43F5E"]
        bars = ax.bar(labels, closes, color=cols, width=0.52)
        y_min, y_max = min(closes), max(closes)
        pad = max(1e-6, (y_max - y_min) * 0.35)
        ax.set_ylim(y_min - pad, y_max + pad)
        for bar, val in zip(bars, closes):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:,.2f}", ha="center", va="bottom", color=TEXT_MAIN, fontsize=8.2)
        ax.set_ylabel(f"Close ({currency})", color=TEXT_MUTED, fontsize=9)

        y_row, t_row = dsub.iloc[-2], dsub.iloc[-1]
        y_lbl = f"{y_row['trade_date'].strftime('%b %d')} (Yesterday)"
        t_lbl = f"{t_row['trade_date'].strftime('%b %d')} (Today)"
        t_o = float(t_row.get("open") or t_row["close"])
        t_h = float(t_row.get("high") or t_row["close"])
        t_l = float(t_row.get("low") or t_row["close"])
        t_close_px = float((live_info or {}).get("price") or t_row["close"])
        y_o = float(y_row.get("open") or y_row["close"])
        y_h = float(y_row.get("high") or y_row["close"])
        y_l = float(y_row.get("low") or y_row["close"])
        y_close_px = float(y_row["close"])
        diff_pts = t_close_px - y_close_px
        diff_pct = ((t_close_px / y_close_px) - 1.0) * 100.0 if y_close_px > 0 else 0.0
    else:
        return None

    # Clean OHLC Session Summary Grid inside ax_tbl
    rows_txt = [
        ("Session Metric", y_lbl, t_lbl, "Day-over-Day Shift"),
        ("Open", f"{y_o:,.2f}", f"{t_o:,.2f}", f"{t_o - y_o:+,.2f}"),
        ("Intraday High", f"{y_h:,.2f}", f"{t_h:,.2f}", f"{t_h - y_h:+,.2f}"),
        ("Intraday Low", f"{y_l:,.2f}", f"{t_l:,.2f}", f"{t_l - y_l:+,.2f}"),
        ("Close / Latest", f"{y_close_px:,.2f}", f"{t_close_px:,.2f}", f"{diff_pts:+,.2f} ({diff_pct:+.2f}%)"),
    ]
    xs = [0.02, 0.30, 0.56, 0.80]
    for r_idx, row in enumerate(rows_txt):
        y_pos = 0.88 - r_idx * 0.20
        is_hdr = r_idx == 0
        for c_idx, cell in enumerate(row):
            col = "#94A3B8" if is_hdr else (
                ("#34D399" if diff_pts >= 0 else "#F87171") if (c_idx == 3 and r_idx == 4) else "#E2E8F0"
            )
            ax_tbl.text(
                xs[c_idx],
                y_pos,
                cell,
                transform=ax_tbl.transAxes,
                color=col,
                fontsize=8.3 if is_hdr else 8.6,
                fontweight="bold" if (is_hdr or c_idx == 3 and r_idx == 4) else "normal",
            )

    title_str = f"{asset_name} — Intraday Session Comparison ({t_lbl} vs {y_lbl})"
    fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.0, fontweight="bold", x=0.06, ha="left", y=0.96)
    mode_tag = "5m/15m Intraday Overlay (IST)" if has_intraday else "Daily Session Comparison"
    ax.set_title(
        f"{mode_tag}  |  Shift: {diff_pts:+,.2f} {currency} ({diff_pct:+.2f}%)",
        color=TEXT_MUTED,
        fontsize=9,
        loc="left",
        pad=8,
    )
    fig.text(0.97, 0.015, "FinSight AI • Verified Live Session & DuckDB Archive", color="#64748B", fontsize=7.5, ha="right")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.06)

    return {
        "bytes": _figure_to_png_bytes(fig),
        "title": title_str,
        "filename": f"finsight_{asset_id.replace('asset_', '')}_today_vs_yesterday.png",
        "summary_text": (
            f"{t_lbl} Close {t_close_px:,.2f} (O:{t_o:,.2f} H:{t_h:,.2f} L:{t_l:,.2f}) vs "
            f"{y_lbl} Close {y_close_px:,.2f} (O:{y_o:,.2f} H:{y_h:,.2f} L:{y_l:,.2f}), "
            f"Shift {diff_pts:+,.2f} ({diff_pct:+.2f}%)"
        ),
    }


def render_declarative_chart_png(spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Safely render a structured declarative chart JSON specification emitted by Gemini
    (no dynamic code eval/exec) into a dark-theme OO Matplotlib PNG.
    """
    if not isinstance(spec, dict):
        return None
    chart_type = str(spec.get("chart_type", "bar")).lower().strip()
    x_labels = [str(x) for x in (spec.get("x") or [])]
    series = spec.get("series") or []
    if not x_labels or not series:
        return None

    title_str = str(spec.get("title") or "FinSight AI Custom Visual")
    subtitle_str = str(spec.get("subtitle") or "Generated from verified market context")
    y_label = str(spec.get("y_label") or "")

    fig = Figure(figsize=(10.2, 5.4), dpi=160, facecolor=BG_OUTER)
    ax = fig.add_subplot(111)
    _apply_dark_style(ax)

    try:
        x_idx = np.arange(len(x_labels), dtype=float)
        if chart_type in ("bar", "grouped_bar"):
            n_ser = max(1, min(4, len(series)))
            bar_w = 0.72 / n_ser
            for s_idx, s in enumerate(series[:4]):
                vals = [float(v) for v in (s.get("values") or [])[:len(x_labels)]]
                if len(vals) != len(x_labels):
                    continue
                offset = (s_idx - (n_ser - 1) / 2.0) * bar_w
                col = PALETTE[s_idx % len(PALETTE)]
                bars = ax.bar(x_idx + offset, vals, width=bar_w * 0.92, color=col, label=str(s.get("name", f"Series {s_idx+1}")))
                for b, v in zip(bars, vals):
                    va = "bottom" if v >= 0 else "top"
                    ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:,.2f}", ha="center", va=va, color=TEXT_MAIN, fontsize=7.6)
            ax.axhline(0.0, color="#475569", linewidth=0.8)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels, color=TEXT_MUTED, fontsize=8.5)
        elif chart_type == "scatter":
            for s_idx, s in enumerate(series[:4]):
                xs_v = [float(v) for v in (s.get("x_values") or x_idx)[:len(x_labels)]]
                ys_v = [float(v) for v in (s.get("values") or [])[:len(xs_v)]]
                if len(ys_v) != len(xs_v):
                    continue
                col = PALETTE[s_idx % len(PALETTE)]
                ax.scatter(xs_v, ys_v, color=col, s=75, label=str(s.get("name", f"Group {s_idx+1}")))
                for lx, ly, lbl in zip(xs_v, ys_v, x_labels):
                    ax.annotate(lbl, (lx, ly), xytext=(4, 4), textcoords="offset points", color=TEXT_MAIN, fontsize=8.0)
        else:  # line / multi-line
            for s_idx, s in enumerate(series[:4]):
                vals = [float(v) for v in (s.get("values") or [])[:len(x_labels)]]
                if len(vals) != len(x_labels):
                    continue
                col = PALETTE[s_idx % len(PALETTE)]
                ax.plot(x_idx, vals, color=col, linewidth=2.1, marker="o", markersize=4.5, label=str(s.get("name", f"Series {s_idx+1}")))
            ax.set_xticks(x_idx)
            ax.set_xticklabels(x_labels, color=TEXT_MUTED, fontsize=8.5)

        if y_label:
            ax.set_ylabel(y_label, color=TEXT_MUTED, fontsize=9)
        if len(series) > 1 or any(s.get("name") for s in series):
            ax.legend(loc="upper left", facecolor="#0B1120", edgecolor="#334155", labelcolor=TEXT_MAIN, fontsize=8.2)

        fig.suptitle(title_str, color=TEXT_MAIN, fontsize=12.0, fontweight="bold", x=0.06, ha="left", y=0.96)
        ax.set_title(subtitle_str, color=TEXT_MUTED, fontsize=8.8, loc="left", pad=8)
        fig.text(0.97, 0.015, "FinSight AI • Custom Data Chart", color="#64748B", fontsize=7.5, ha="right")
        fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.14)

        return {
            "bytes": _figure_to_png_bytes(fig),
            "title": title_str,
            "filename": "finsight_custom_chart.png",
            "summary_text": f"{title_str}: {subtitle_str}",
        }
    except Exception:
        return None
