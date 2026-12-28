"""Page 7 — Sentiment Analysis (Explicit Unavailable-Data State)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.data_access import load_sentiment_status
from src.dashboard.theme import render_banner, render_header, render_kpi_card
from src.sentiment.analyzer import analyze_sentiment


def render() -> None:
    sent = load_sentiment_status() or analyze_sentiment(None)

    render_header(
        "Product Sentiment Analysis",
        "Analisis Sentimen Ulasan Produk Outdoor & Hiking Bahasa Indonesia",
        badges=[("Unavailable-Data State", "na"), ("Zero Synthetic Data", "ok")],
    )

    render_banner(
        f"<b>{sent.get('display_label', 'Unavailable-Data State')}</b><br>"
        f"{sent.get('reason', 'Belum ada data ulasan produk asli.')}<br>"
        f"<small>synthetic_data_used = <code>{sent.get('synthetic_data_used', False)}</code> · "
        f"n_texts_received = <code>{sent.get('n_texts_received', 0)}</code></small>",
        kind="na",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Status Modul", "Unavailable", "Menunggu dataset ulasan asli", "#f87171")
    with k2:
        render_kpi_card("Positive", "N/A", "Tidak ada ulasan diproses", "#34d399")
    with k3:
        render_kpi_card("Neutral", "N/A", "Tidak ada ulasan diproses", "#94a3b8")
    with k4:
        render_kpi_card("Negative", "N/A", "Tidak ada ulasan diproses", "#f87171")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Kategori Produk Target")
        cats = sent.get("target_categories", [])
        st.markdown(
            "\n".join(f"- **{c}**" for c in cats)
            if cats
            else "- Belum ada daftar kategori."
        )
    with c2:
        st.markdown("#### Cara Mengaktifkan Modul")
        st.info(
            sent.get(
                "next_step",
                "Unggah CSV/XLSX berisi kolom ulasan Bahasa Indonesia (mis. review_text).",
            )
        )

    st.markdown("#### Uji Interface `analyze_sentiment(texts)` dengan Data Ulasan Asli")
    rev_file = st.file_uploader("Unggah file ulasan asli (.csv / .xlsx)", type=["csv", "xlsx"])
    if rev_file is not None:
        df_rev = pd.read_csv(rev_file) if rev_file.name.endswith(".csv") else pd.read_excel(rev_file)
        text_col = st.selectbox("Pilih kolom teks ulasan", options=list(df_rev.columns))
        if st.button("Jalankan Validasi Interface"):
            out = analyze_sentiment(df_rev[text_col].dropna().astype(str).tolist())
            st.json(out)
