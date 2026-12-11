"""
One-Click PDF Export Engine for Page 1 AI Signals & Key Levels Breakdown.

Generates an executive, multi-page A4 PDF summarizing all live Stock Indexes,
Commodities, and Cryptocurrencies along with full per-asset Critical Risk %,
Supertrend / 20D Support & Resistance levels, eligible 1M/2M/3M F&O Outlooks,
AI Factor Weights, rationale bullets, and backtest metadata.
"""

import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "finsight_mpl_cache"))

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_FONTS_INITIALIZED = False
_FONT_REG = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_FONT_ITALIC = "Helvetica-Oblique"

_FACTOR_LABELS = {
    "technical": ("Live Technical & Entry Timing", "30%"),
    "ai_trend": ("Historical AI Model (LSTM)", "22%"),
    "macro": ("Macro Regime (VIX, 10Y, DXY, Copper)", "20%"),
    "regime": ("Market Regime (GMM)", "18%"),
    "anomaly": ("Live Anomaly Risk", "6%"),
    "volatility": ("60D Volatility & Drawdown", "4%"),
}

_CATEGORY_TITLES = [
    ("INDEX", "STOCK INDEXES"),
    ("COMMODITY", "COMMODITIES"),
    ("CRYPTO", "CRYPTOCURRENCIES"),
]

_EMOJI_MAP = {
    "⭐": "[BEST]",
    "🟢": "[BUY]",
    "🟡": "[HOLD]",
    "🔴": "[EXIT]",
    "🚨": "[ALERT]",
    "⚠️": "[WARN]",
    "⚠": "[WARN]",
    "🛡️": "",
    "🛡": "",
    "📉": "",
    "📈": "",
    "📊": "",
    "📅": "",
    "🔍": "",
    "🤖": "",
    "•": "-",
    "→": "->",
    "▲": "+",
    "▼": "-",
}


def _ensure_fonts() -> None:
    """Register Matplotlib's bundled DejaVuSans fonts (works on Linux Cloud & Windows)."""
    global _FONTS_INITIALIZED, _FONT_REG, _FONT_BOLD, _FONT_ITALIC
    if _FONTS_INITIALIZED:
        return
    _FONTS_INITIALIZED = True

    try:
        ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        reg_p = ttf_dir / "DejaVuSans.ttf"
        bold_p = ttf_dir / "DejaVuSans-Bold.ttf"
        ital_p = ttf_dir / "DejaVuSans-Oblique.ttf"
        if reg_p.is_file() and bold_p.is_file() and ital_p.is_file():
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(reg_p)))
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold_p)))
            pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(ital_p)))
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal="DejaVuSans",
                bold="DejaVuSans-Bold",
                italic="DejaVuSans-Oblique",
                boldItalic="DejaVuSans-Bold",
            )
            _FONT_REG = "DejaVuSans"
            _FONT_BOLD = "DejaVuSans-Bold"
            _FONT_ITALIC = "DejaVuSans-Oblique"
    except Exception:
        _FONT_REG = "Helvetica"
        _FONT_BOLD = "Helvetica-Bold"
        _FONT_ITALIC = "Helvetica-Oblique"


def _clean_text(raw: Any) -> str:
    """Sanitize emojis/unsupported glyphs and XML-escape text for ReportLab Paragraphs."""
    txt = str(raw or "")
    for src, dst in _EMOJI_MAP.items():
        txt = txt.replace(src, dst)
    # Strip supplementary Unicode emoji & variation selectors that cause missing-glyph boxes
    txt = re.sub(r"[\U00010000-\U0010FFFF\uFE00-\uFE0F\u2600-\u27BF]", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return escape(txt)


def _fmt_price(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    return f"{num:,.2f}" if abs(num) >= 10 else f"{num:,.3f}"


def _risk_colors(critical_pct: float) -> tuple[colors.Color, colors.Color]:
    """Return (accent_text_color, soft_badge_bg) matching Page 1 risk tiers."""
    if critical_pct <= 39.0:
        return colors.HexColor("#047857"), colors.HexColor("#ECFDF5")
    if critical_pct <= 59.0:
        return colors.HexColor("#B45309"), colors.HexColor("#FFFBEB")
    return colors.HexColor("#BE123C"), colors.HexColor("#FFF1F2")


def _fo_window_summary(ai: Dict[str, Any]) -> str:
    mo = ai.get("monthly_fo_outlook")
    if not mo or not mo.get("months"):
        return "-"
    bm = int(mo.get("best_month", 0) or 0)
    if bm <= 0:
        return "WAIT / MIXED"
    best_obj = next((m for m in mo["months"] if int(m.get("month", 0)) == bm), None)
    prob = f" ({best_obj['prob_up_pct']:.0f}% Up)" if best_obj else ""
    return f"{mo.get('best_window_label', f'{bm}M')}{prob}"


def _draw_chrome(canvas, doc, fetched_label: str) -> None:
    """Render minimal top header accent bar and clean page footer."""
    canvas.saveState()
    page_w, page_h = A4

    canvas.setFillColor(colors.HexColor("#0B5CF0"))
    canvas.rect(0, page_h - 3.2 * mm, page_w * 0.72, 3.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#0F172A"))
    canvas.rect(page_w * 0.72, page_h - 3.2 * mm, page_w * 0.28, 3.2 * mm, stroke=0, fill=1)

    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(14 * mm, 11.5 * mm, page_w - 14 * mm, 11.5 * mm)

    canvas.setFont(_FONT_REG, 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        14 * mm,
        7.5 * mm,
        f"FinSight AI  |  Live AI Signal & Key Levels Report  |  Synced {fetched_label}",
    )
    canvas.drawRightString(page_w - 14 * mm, 7.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _build_asset_parts(
    item: Dict[str, Any],
    usable_w: float,
    styles: Dict[str, ParagraphStyle],
) -> List[Any]:
    """Build a list of flowables representing one tracked market breakdown card."""
    snap = item.get("snap", {})
    ai = item.get("ai", {})
    tech = ai.get("technical_metrics") or {}
    vol = ai.get("volatility_metrics") or {}
    meta = ai.get("model_metadata") or {}
    sa = ai.get("short_alpha") or {}

    name = _clean_text(snap.get("name", snap.get("asset_id", "Market")))
    cat = _clean_text(snap.get("category", ""))
    exch = _clean_text(snap.get("exchange", ""))
    cur = _clean_text(snap.get("currency", ""))
    bar_ts = _clean_text(snap.get("last_bar_time", ""))

    price_str = _fmt_price(snap.get("current_price"))
    chg_pct = float(snap.get("change_pct", 0.0) or 0.0)
    crit_pct = float(ai.get("critical_pct", 50.0) or 50.0)
    action = _clean_text(ai.get("action", "WAIT / HOLD"))
    withdraw_call = _clean_text(ai.get("withdraw_call") or action)
    short_label = _clean_text(sa.get("label", "NO SHORT SIGNAL"))
    risk_fg, risk_bg = _risk_colors(crit_pct)

    navy = colors.HexColor("#0F172A")
    border = colors.HexColor("#CBD5E1")
    soft_bg = colors.HexColor("#F8FAFC")

    parts: List[Any] = []

    # 1. Asset Banner Header
    hdr_left = Paragraph(
        f"<b>{name}</b> &nbsp;<font color='#64748B' size='8'>({cat} • {exch} • {bar_ts})</font>",
        styles["card_title"],
    )
    hdr_right = Paragraph(
        f"<b>{price_str} {cur}</b> ({chg_pct:+.2f}%) &nbsp;|&nbsp; "
        f"<font color='{risk_fg.hexval()}'><b>Risk {crit_pct:.0f}% -> {action}</b></font>",
        styles["card_right"],
    )
    hdr_tbl = Table([[hdr_left, hdr_right]], colWidths=[usable_w * 0.50, usable_w * 0.50])
    hdr_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), risk_bg),
            ("BOX", (0, 0), (-1, -1), 0.7, risk_fg),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ])
    )
    parts.append(hdr_tbl)

    # 2. Key Technical Execution Levels Strip
    st_lvl = _fmt_price(tech.get("supertrend"))
    sup_20 = _fmt_price(tech.get("support_20d"))
    res_20 = _fmt_price(tech.get("resistance_20d"))
    rsi_val = tech.get("rsi_14")
    rsi_str = f"{float(rsi_val):.1f}" if rsi_val is not None else "N/A"
    var_val = vol.get("var_95_pct")
    var_str = f"{float(var_val):.2f}%" if var_val is not None else "N/A"

    lvl_tbl = Table(
        [
            [
                Paragraph(f"<b>Supertrend:</b> {st_lvl}", styles["mini"]),
                Paragraph(f"<b>20D Support:</b> {sup_20}", styles["mini"]),
                Paragraph(f"<b>20D Resistance:</b> {res_20}", styles["mini"]),
                Paragraph(f"<b>RSI(14):</b> {rsi_str} | <b>60D VaR:</b> {var_str}", styles["mini"]),
            ]
        ],
        colWidths=[usable_w * 0.22, usable_w * 0.23, usable_w * 0.24, usable_w * 0.31],
    )
    lvl_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), soft_bg),
            ("BOX", (0, 0), (-1, -1), 0.5, border),
            ("LINEBEFORE", (1, 0), (-1, 0), 0.4, border),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ])
    )
    parts.append(lvl_tbl)

    # 3. 3-Month F&O Outlook Table (strictly ONLY for eligible Buy/Hold Indexes & Commodities)
    mo = ai.get("monthly_fo_outlook")
    if mo and mo.get("eligible") and mo.get("months"):
        fo_rows = [
            [
                Paragraph("Expiry Window", styles["tbl_hdr"]),
                Paragraph("Upside Odds", styles["tbl_hdr_c"]),
                Paragraph("Expected Move", styles["tbl_hdr_c"]),
                Paragraph("Month Gain", styles["tbl_hdr_c"]),
                Paragraph("25%-75% Range", styles["tbl_hdr_c"]),
                Paragraph("Typical Dip", styles["tbl_hdr_c"]),
                Paragraph("Peak Pick", styles["tbl_hdr_c"]),
            ]
        ]
        for m in mo["months"]:
            rng_txt = f"{_fmt_price(m.get('range_low_price'))} - {_fmt_price(m.get('range_high_price'))}"
            fo_rows.append([
                Paragraph(_clean_text(m.get("label", "")), styles["tbl_cell"]),
                Paragraph(f"{float(m.get('prob_up_pct', 0)):.0f}%", styles["tbl_cell_c"]),
                Paragraph(f"{float(m.get('cum_return_pct', 0)):+.1f}%", styles["tbl_cell_c"]),
                Paragraph(f"{float(m.get('marginal_return_pct', 0)):+.1f}%", styles["tbl_cell_c"]),
                Paragraph(rng_txt, styles["tbl_cell_c"]),
                Paragraph(f"{float(m.get('typical_dip_pct', 0)):.1f}%", styles["tbl_cell_c"]),
                Paragraph("<b>BEST</b>" if m.get("is_best") else "", styles["tbl_cell_c"]),
            ])
        fo_tbl = Table(
            fo_rows,
            colWidths=[
                usable_w * 0.20,
                usable_w * 0.11,
                usable_w * 0.13,
                usable_w * 0.11,
                usable_w * 0.24,
                usable_w * 0.11,
                usable_w * 0.10,
            ],
        )
        fo_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ])
        )
        parts.append(Spacer(1, 1.2 * mm))
        parts.append(Paragraph(f"<b>3-Month F&amp;O Outlook:</b> {_clean_text(mo.get('advice_line', ''))}", styles["mini"]))
        parts.append(fo_tbl)

    # 4. AI Factor Breakdown Table
    sub_scores = ai.get("sub_scores") or {}
    wt_map = ai.get("weights") or {}
    if sub_scores:
        f_rows = [
            [
                Paragraph("AI Factor", styles["tbl_hdr"]),
                Paragraph("Risk Score (0=Safe, 100=Risk)", styles["tbl_hdr_r"]),
                Paragraph("Weight", styles["tbl_hdr_r"]),
            ]
        ]
        for k, score_val in sub_scores.items():
            lbl, def_wt = _FACTOR_LABELS.get(k, (k, "-"))
            wt_txt = f"{wt_map[k] * 100:.0f}%" if k in wt_map else def_wt
            f_rows.append([
                Paragraph(_clean_text(lbl), styles["tbl_cell"]),
                Paragraph(f"{float(score_val):.1f}%", styles["tbl_cell_r"]),
                Paragraph(wt_txt, styles["tbl_cell_r"]),
            ])
        f_tbl = Table(f_rows, colWidths=[usable_w * 0.56, usable_w * 0.28, usable_w * 0.16])
        f_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ])
        )
        parts.append(Spacer(1, 1.2 * mm))
        parts.append(f_tbl)

    # 5. Rationale & Backtest Metadata Bullets
    bullets: List[str] = [
        f"<b>Capital Exit / Withdraw:</b> {withdraw_call}",
    ]
    if sa.get("reason"):
        bullets.append(f"<b>Short Posture ({short_label}):</b> {_clean_text(sa.get('reason'))}")
    else:
        bullets.append(f"<b>Short Posture:</b> {short_label}")
    for r in ai.get("reasons") or []:
        cleaned = _clean_text(r)
        if cleaned:
            bullets.append(cleaned)

    bullet_lines = "<br/>".join(f"- {b}" for b in bullets)
    parts.append(Spacer(1, 1.2 * mm))
    parts.append(Paragraph(bullet_lines, styles["reasons"]))

    if meta.get("oos_accuracy_1d") is not None:
        acc_bits = [f"1D {meta['oos_accuracy_1d']}%", f"5D {meta.get('oos_accuracy_5d', 'N/A')}%"]
        for hk, h_lbl in (("oos_accuracy_21d", "1M"), ("oos_accuracy_42d", "2M"), ("oos_accuracy_63d", "3M")):
            if meta.get(hk) is not None:
                acc_bits.append(f"{h_lbl} {meta[hk]}%")
        cap_txt = (
            f"Trained on {int(meta.get('trained_rows', 0)):,} historical bars "
            f"(until {_clean_text(meta.get('trained_until', 'N/A'))}) | "
            f"Backtest Accuracy: {', '.join(acc_bits)}"
        )
        parts.append(Paragraph(cap_txt, styles["caption"]))

    parts.append(Spacer(1, 3.2 * mm))
    return parts


def build_market_signals_pdf(
    all_items: List[Dict[str, Any]],
    fetched_at: str = "",
) -> bytes:
    """
    Build a multi-page A4 PDF summarizing Page 1 Action Radar & full per-market
    AI Signal and Key Levels Breakdowns across Indexes, Commodities, and Crypto.
    """
    _ensure_fonts()

    buf = io.BytesIO()
    fetched_label = _clean_text(fetched_at or "Live Feed")

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=10 * mm,
        bottomMargin=15 * mm,
        title="FinSight AI - Live AI Signal & Key Levels Breakdown",
        author="FinSight AI",
    )

    usable_w = A4[0] - 28 * mm
    navy = colors.HexColor("#0F172A")
    brand_blue = colors.HexColor("#0B5CF0")
    border = colors.HexColor("#CBD5E1")

    styles = {
        "title": ParagraphStyle("T", fontName=_FONT_BOLD, fontSize=14.5, leading=18, textColor=navy),
        "subtitle": ParagraphStyle("ST", fontName=_FONT_REG, fontSize=8.8, leading=12, textColor=brand_blue),
        "cat_hdr": ParagraphStyle("CH", fontName=_FONT_BOLD, fontSize=10.0, leading=13, textColor=colors.white),
        "card_title": ParagraphStyle("CT", fontName=_FONT_REG, fontSize=9.2, leading=12, textColor=navy, alignment=TA_LEFT),
        "card_right": ParagraphStyle("CR", fontName=_FONT_REG, fontSize=8.5, leading=12, textColor=navy, alignment=TA_RIGHT),
        "mini": ParagraphStyle("MN", fontName=_FONT_REG, fontSize=7.7, leading=10.5, textColor=colors.HexColor("#1E293B")),
        "reasons": ParagraphStyle("RS", fontName=_FONT_REG, fontSize=7.7, leading=10.8, textColor=colors.HexColor("#334155")),
        "caption": ParagraphStyle("CP", fontName=_FONT_ITALIC, fontSize=7.1, leading=9.8, textColor=colors.HexColor("#64748B")),
        "tbl_hdr": ParagraphStyle("TH", fontName=_FONT_BOLD, fontSize=6.9, leading=9.0, textColor=colors.white, alignment=TA_LEFT),
        "tbl_hdr_c": ParagraphStyle("THC", fontName=_FONT_BOLD, fontSize=6.9, leading=9.0, textColor=colors.white, alignment=TA_LEFT),
        "tbl_hdr_r": ParagraphStyle("THR", fontName=_FONT_BOLD, fontSize=6.9, leading=9.0, textColor=colors.white, alignment=TA_RIGHT),
        "tbl_cell": ParagraphStyle("TC", fontName=_FONT_REG, fontSize=7.0, leading=9.2, textColor=navy, alignment=TA_LEFT),
        "tbl_cell_c": ParagraphStyle("TCC", fontName=_FONT_REG, fontSize=7.0, leading=9.2, textColor=navy, alignment=TA_LEFT),
        "tbl_cell_r": ParagraphStyle("TCR", fontName=_FONT_REG, fontSize=7.0, leading=9.2, textColor=navy, alignment=TA_RIGHT),
    }

    story: List[Any] = []

    # 1. Cover Header & Market Regime Counts
    story.append(Paragraph("FinSight AI — All Markets AI Signal &amp; Key Levels Breakdown", styles["title"]))
    invest_cnt = sum(1 for x in all_items if float((x.get("ai") or {}).get("critical_pct", 50)) <= 39.0)
    hold_cnt = sum(1 for x in all_items if 39.0 < float((x.get("ai") or {}).get("critical_pct", 50)) <= 59.0)
    exit_cnt = sum(1 for x in all_items if float((x.get("ai") or {}).get("critical_pct", 50)) > 59.0)
    short_cnt = sum(1 for x in all_items if ((x.get("ai") or {}).get("short_alpha") or {}).get("status") == "SHORT_ACTIVE")

    story.append(
        Paragraph(
            f"Stock Indexes, Commodities &amp; Crypto  |  Synced: <b>{fetched_label}</b>  |  "
            f"<b>{invest_cnt}</b> Invest (&lt;=39%)  •  <b>{hold_cnt}</b> Hold/Trim (40–59%)  •  "
            f"<b>{exit_cnt}</b> Exit (&gt;59%)  •  <b>{short_cnt}</b> Active Shorts",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 3 * mm))

    # 2. Master Summary Table (all tracked markets sorted lowest risk first)
    ordered = sorted(all_items, key=lambda x: float((x.get("ai") or {}).get("critical_pct", 50.0)))
    sum_rows = [
        [
            Paragraph("Market", styles["tbl_hdr"]),
            Paragraph("Cat", styles["tbl_hdr"]),
            Paragraph("Live Price", styles["tbl_hdr_r"]),
            Paragraph("Today", styles["tbl_hdr_r"]),
            Paragraph("Crit%", styles["tbl_hdr_r"]),
            Paragraph("Action / Call", styles["tbl_hdr"]),
            Paragraph("Best F&amp;O", styles["tbl_hdr"]),
            Paragraph("20D Sup", styles["tbl_hdr_r"]),
            Paragraph("Supertrend", styles["tbl_hdr_r"]),
            Paragraph("20D Res", styles["tbl_hdr_r"]),
        ]
    ]
    for x in ordered:
        snap = x.get("snap", {})
        ai = x.get("ai", {})
        tech = ai.get("technical_metrics") or {}
        cat_short = {"INDEX": "INDEX", "COMMODITY": "CMDTY", "CRYPTO": "CRYPTO"}.get(
            str(snap.get("category", "")).upper(),
            str(snap.get("category", ""))[:6],
        )
        sum_rows.append([
            Paragraph(_clean_text(snap.get("name", "")), styles["tbl_cell"]),
            Paragraph(_clean_text(cat_short), styles["tbl_cell"]),
            Paragraph(f"{_fmt_price(snap.get('current_price'))} {_clean_text(snap.get('currency', ''))}", styles["tbl_cell_r"]),
            Paragraph(f"{float(snap.get('change_pct', 0) or 0):+.2f}%", styles["tbl_cell_r"]),
            Paragraph(f"{float(ai.get('critical_pct', 50) or 50):.0f}%", styles["tbl_cell_r"]),
            Paragraph(_clean_text(ai.get("action", "")), styles["tbl_cell"]),
            Paragraph(_clean_text(_fo_window_summary(ai)), styles["tbl_cell"]),
            Paragraph(_fmt_price(tech.get("support_20d")), styles["tbl_cell_r"]),
            Paragraph(_fmt_price(tech.get("supertrend")), styles["tbl_cell_r"]),
            Paragraph(_fmt_price(tech.get("resistance_20d")), styles["tbl_cell_r"]),
        ])

    sum_tbl = Table(
        sum_rows,
        colWidths=[
            usable_w * 0.145,
            usable_w * 0.068,
            usable_w * 0.125,
            usable_w * 0.075,
            usable_w * 0.055,
            usable_w * 0.115,
            usable_w * 0.122,
            usable_w * 0.095,
            usable_w * 0.105,
            usable_w * 0.095,
        ],
        repeatRows=1,
    )
    sum_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.35, border),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(sum_tbl)
    story.append(PageBreak())

    # 3. Full Per-Market Detailed Breakdown Sections (Indexes -> Commodities -> Crypto)
    seen_cats = set()
    for cat_code, cat_title in _CATEGORY_TITLES:
        cat_items = sorted(
            [x for x in all_items if (x.get("snap") or {}).get("category") == cat_code],
            key=lambda x: float((x.get("ai") or {}).get("critical_pct", 50.0)),
        )
        seen_cats.add(cat_code)
        if not cat_items:
            continue

        banner = Table(
            [[Paragraph(f"{cat_title} ({len(cat_items)} Markets)", styles["cat_hdr"])]],
            colWidths=[usable_w],
        )
        banner.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ])
        )
        first_parts = _build_asset_parts(cat_items[0], usable_w, styles)
        story.append(KeepTogether([banner, Spacer(1, 2.2 * mm), *first_parts]))
        for item in cat_items[1:]:
            story.append(KeepTogether(_build_asset_parts(item, usable_w, styles)))

    # Any custom uncategorized items if ever present
    other_items = [x for x in all_items if (x.get("snap") or {}).get("category") not in seen_cats]
    for item in other_items:
        story.append(KeepTogether(_build_asset_parts(item, usable_w, styles)))

    story.append(
        Paragraph(
            "Decision Support Notice: Critical Risk % combines pre-trained LSTM, GMM Regime &amp; Isolation Forest "
            "models with live price indicators. Past statistics and 1M/2M/3M probabilities do not guarantee future returns.",
            styles["caption"],
        )
    )

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_chrome(c, d, fetched_label),
        onLaterPages=lambda c, d: _draw_chrome(c, d, fetched_label),
    )
    return buf.getvalue()
