"""RetailSense — Main Streamlit Bento Glassmorphism Dashboard Entrypoint.

Run (Windows PowerShell from RetailSense root):
    .\\.venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import streamlit as st

from config.phase5_settings import DB_PATH
from src.dashboard.data_access import get_db_table_counts, load_cleaned_products
from src.dashboard.pages import (
    association,
    brand_monitoring,
    classification,
    dataset_explorer,
    overview,
    regression,
    reports_exports,
    sentiment,
    settings,
    visitor_analytics,
)
from src.dashboard.theme import inject_theme

PAGES = [
    ("Overview", "▦", overview.render),
    ("Dataset Explorer", "▤", dataset_explorer.render),
    ("Association Analysis", "⟁", association.render),
    ("Classification", "◈", classification.render),
    ("Regression", "⟋", regression.render),
    ("Visitor Analytics", "◎", visitor_analytics.render),
    ("Sentiment Analysis", "◇", sentiment.render),
    ("Brand Monitoring", "◉", brand_monitoring.render),
    ("Reports & Exports", "⇩", reports_exports.render),
    ("Settings", "⚙", settings.render),
]


def main() -> None:
    st.set_page_config(
        page_title="RetailSense — Smart Retail Analytics",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0; border-bottom:1px solid rgba(148,163,184,0.16); margin-bottom:0.8rem;">
                <div style="font-size:1.3rem; font-weight:800; color:#f8fafc; letter-spacing:-0.02em;">◈ RetailSense</div>
                <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.15rem;">
                    Dwell Time & Product Sentiment Analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [f"{icon}  {name}" for name, icon, _ in PAGES]
        selected_label = st.radio(
            "Navigasi",
            options=labels,
            index=0,
            label_visibility="collapsed",
        )
        selected_idx = labels.index(selected_label)

        st.markdown("<hr style='border-color:rgba(148,163,184,0.16); margin:1rem 0;'>", unsafe_allow_html=True)
        df_len = len(load_cleaned_products())
        counts = get_db_table_counts()
        db_ok = DB_PATH.exists() and bool(counts)
        st.markdown(
            f"""
            <div style="font-size:0.75rem; color:#94a3b8; line-height:1.6;">
                <b>Dataset:</b> {df_len} cleaned listings<br>
                <b>SQLite:</b> {'Connected' if db_ok else 'Offline'} ({len(counts)} tables)<br>
                <b>Sentiment:</b> Unavailable (no reviews)<br>
                <b>Mode:</b> CPU-first · Seed 42
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Dispatch selected page cleanly
    _, _, render_fn = PAGES[selected_idx]
    render_fn()


if __name__ == "__main__":
    main()
