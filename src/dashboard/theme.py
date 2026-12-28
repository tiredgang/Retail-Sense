"""Premium Bento Glassmorphism dark design system for RetailSense."""

from __future__ import annotations

import html
import streamlit as st

BENTO_GLASS_CSS = """
<style>
:root {
    --bg-primary: #070b14;
    --bg-secondary: #0d1321;
    --glass-bg: rgba(18, 26, 46, 0.68);
    --glass-bg-hover: rgba(24, 35, 62, 0.80);
    --glass-border: rgba(148, 163, 184, 0.16);
    --glass-border-strong: rgba(56, 189, 248, 0.35);
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent-blue: #38bdf8;
    --accent-cyan: #22d3ee;
    --accent-violet: #a78bfa;
    --accent-green: #34d399;
    --accent-amber: #fbbf24;
    --accent-red: #f87171;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 15% -10%, rgba(56, 189, 248, 0.14), transparent 60%),
        radial-gradient(ellipse 65% 45% at 88% 8%, rgba(167, 139, 250, 0.13), transparent 55%),
        linear-gradient(160deg, #070b14 0%, #0b1120 45%, #0e1628 100%);
    color: var(--text-primary);
}

/* Sidebar glass styling */
section[data-testid="stSidebar"] {
    background: rgba(10, 15, 29, 0.88);
    backdrop-filter: blur(18px);
    border-right: 1px solid var(--glass-border);
}
section[data-testid="stSidebar"] .stRadio label {
    color: var(--text-secondary) !important;
    padding: 0.25rem 0.2rem;
    border-radius: 8px;
}

/* Typography & headers */
h1, h2, h3, h4 {
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}
p, li, span, label {
    color: var(--text-secondary);
}

/* Glass card */
.rs-card {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.1rem 1.25rem;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
    transition: border-color 0.2s ease, transform 0.2s ease, background 0.2s ease;
    margin-bottom: 0.85rem;
}
.rs-card:hover {
    border-color: var(--glass-border-strong);
    background: var(--glass-bg-hover);
}

/* KPI card */
.rs-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.rs-kpi-value {
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.15;
    color: var(--text-primary);
    margin-bottom: 0.25rem;
}
.rs-kpi-sub {
    font-size: 0.80rem;
    color: var(--text-muted);
    line-height: 1.35;
}

/* Hero header bar */
.rs-header {
    background: linear-gradient(120deg, rgba(18, 28, 52, 0.82), rgba(14, 21, 38, 0.72));
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    padding: 1.15rem 1.45rem;
    backdrop-filter: blur(16px);
    margin-bottom: 1.1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.rs-brand-title {
    font-size: 1.45rem;
    font-weight: 800;
    color: var(--text-primary);
    margin: 0;
}
.rs-brand-sub {
    font-size: 0.84rem;
    color: var(--text-muted);
    margin: 0.15rem 0 0 0;
}

/* Badges */
.rs-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    letter-spacing: 0.03em;
    border: 1px solid transparent;
}
.rs-badge-ok { background: rgba(52, 211, 153, 0.14); color: #6ee7b7; border-color: rgba(52, 211, 153, 0.35); }
.rs-badge-info { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.35); }
.rs-badge-warn { background: rgba(251, 191, 36, 0.14); color: #fde68a; border-color: rgba(251, 191, 36, 0.35); }
.rs-badge-na { background: rgba(248, 113, 113, 0.13); color: #fca5a5; border-color: rgba(248, 113, 113, 0.32); }
.rs-badge-violet { background: rgba(167, 139, 250, 0.14); color: #c4b5fd; border-color: rgba(167, 139, 250, 0.35); }

/* Callout banners */
.rs-banner-warn {
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.32);
    border-left: 4px solid #fbbf24;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.88rem;
    color: #fef3c7;
}
.rs-banner-info {
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-left: 4px solid #38bdf8;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.88rem;
    color: #e0f2fe;
}
.rs-banner-na {
    background: rgba(248, 113, 113, 0.08);
    border: 1px solid rgba(248, 113, 113, 0.30);
    border-left: 4px solid #f87171;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 1rem;
    font-size: 0.90rem;
    color: #fee2e2;
}

/* Native button & download button polish */
.stButton > button, .stDownloadButton > button {
    background: rgba(56, 189, 248, 0.14) !important;
    border: 1px solid rgba(56, 189, 248, 0.40) !important;
    color: #e0f2fe !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(56, 189, 248, 0.25) !important;
    border-color: #38bdf8 !important;
    color: #f8fafc !important;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(BENTO_GLASS_CSS, unsafe_allow_html=True)


def render_header(page_title: str, subtitle: str, badges: list[tuple[str, str]] | None = None) -> None:
    badge_html = ""
    for text, kind in badges or []:
        badge_html += f'<span class="rs-badge rs-badge-{kind}" style="margin-left:6px;">{html.escape(text)}</span>'
    st.markdown(
        f"""
        <div class="rs-header">
            <div>
                <div class="rs-brand-title">{html.escape(page_title)}</div>
                <div class="rs-brand-sub">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    sub: str,
    accent: str = "#38bdf8",
    badge: tuple[str, str] | None = None,
) -> None:
    badge_html = (
        f'<span class="rs-badge rs-badge-{badge[1]}">{html.escape(badge[0])}</span>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="rs-card" style="border-top: 2px solid {accent};">
            <div class="rs-kpi-label"><span>{html.escape(label)}</span>{badge_html}</div>
            <div class="rs-kpi-value">{html.escape(value)}</div>
            <div class="rs-kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(text: str, kind: str = "info") -> None:
    cls = {"warn": "rs-banner-warn", "na": "rs-banner-na"}.get(kind, "rs-banner-info")
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def plotly_dark_layout(fig, title: str = "", height: int = 360):
    """Apply consistent midnight-navy Bento glass layout to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(color="#f8fafc", size=14), x=0.02),
        paper_bgcolor="rgba(18, 26, 46, 0.55)",
        plot_bgcolor="rgba(13, 19, 33, 0.65)",
        font=dict(color="#cbd5e1", size=11),
        height=height,
        margin=dict(l=45, r=25, t=48 if title else 24, b=42),
        legend=dict(
            bgcolor="rgba(10, 15, 29, 0.6)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
            font=dict(color="#e2e8f0"),
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
    )
    return fig
