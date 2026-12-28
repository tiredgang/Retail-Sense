"""Page 2 — Dataset Explorer & Repair Provenance."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config.settings import PROJECT_ROOT
from src.dashboard.data_access import (
    load_cleaned_products,
    load_repair_audit,
    load_repair_log,
    read_text_file,
)
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    df = load_cleaned_products()
    rlog = load_repair_log()
    audit_df = load_repair_audit()

    render_header(
        "Dataset Explorer & Provenance",
        "Eksplorasi tokped_cleaned.csv (351 listing) beserta jejak perbaikan column-shift & recovery data",
        badges=[("Raw Preserved", "ok"), (f"{len(df)} rows", "info")],
    )

    if df.empty:
        render_banner("File data/processed/tokped_cleaned.csv belum tersedia.", "na")
        return

    sr = rlog.get("shift_repairs", {})
    pr = rlog.get("price_recovery", {})
    tr = rlog.get("taxonomy_recovery", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Listing", str(len(df)), f"{df['link'].nunique()} URL unik", "#38bdf8")
    with k2:
        render_kpi_card(
            "Shifted Repaired",
            str(sr.get("total_shifted_rows_repaired", 0)),
            f"Shift+2: {sr.get('shift_plus_2_discount_in_nama', 0)} · Shift+1: {sr.get('shift_plus_1_promo_in_toko', 0)}",
            "#fbbf24",
        )
    with k3:
        render_kpi_card(
            "Harga Terverifikasi",
            str(pr.get("total_verified_prices", 0)),
            f"{pr.get('harga_primary_non_null', 0)} utama + {pr.get('harga_asli_recovered', 0)} dari Harga Asli",
            "#34d399",
        )
    with k4:
        render_kpi_card(
            "Keyword Recovered",
            str(tr.get("recovered_from_url_extparam", 0)),
            "100% (351/351) dari URL extParam",
            "#a78bfa",
        )

    c1, c2 = st.columns(2)
    with c1:
        dom_counts = df["domain_group"].value_counts().reset_index()
        dom_counts.columns = ["domain_group", "count"]
        fig = px.bar(
            dom_counts,
            x="domain_group",
            y="count",
            color="domain_group",
            color_discrete_sequence=["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f87171"],
            text="count",
        )
        plotly_dark_layout(fig, "Distribusi Domain Produk (Setelah Recovery URL)", height=320)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        null_df = df[
            ["nama_clean", "nama_toko_clean", "lokasi_clean", "harga_clean", "terjual_clean", "rating_clean", "keyword_clean"]
        ].isna().sum().reset_index()
        null_df.columns = ["column", "null_count"]
        fig2 = px.bar(null_df, x="null_count", y="column", orientation="h", text="null_count", color_discrete_sequence=["#f87171"])
        plotly_dark_layout(fig2, "Jumlah Missing Value Setelah Cleaning", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # Interactive filtered table
    st.markdown("#### Filter Data Produk")
    f1, f2, f3 = st.columns([1.2, 1.0, 1.5])
    with f1:
        domains = ["Semua"] + sorted(df["domain_group"].dropna().unique().tolist())
        sel_dom = st.selectbox("Domain", domains)
    with f2:
        regions = ["Semua"] + sorted(df["region"].dropna().unique().tolist())
        sel_reg = st.selectbox("Wilayah", regions)
    with f3:
        q = st.text_input("Cari nama produk / keyword", placeholder="mis. tenda, tumbler, diving...")

    view = df.copy()
    if sel_dom != "Semua":
        view = view[view["domain_group"] == sel_dom]
    if sel_reg != "Semua":
        view = view[view["region"] == sel_reg]
    if q.strip():
        mask = view["nama_clean"].astype(str).str.contains(q.strip(), case=False, na=False) | view[
            "keyword_clean"
        ].astype(str).str.contains(q.strip(), case=False, na=False)
        view = view[mask]

    st.caption(f"Menampilkan `{len(view)}` dari `{len(df)}` baris")
    show_cols = [
        "row_index", "domain_group", "keyword_clean", "nama_clean", "nama_toko_clean",
        "region", "harga_clean", "price_source", "terjual_clean", "rating_clean", "repair_rule",
    ]
    st.dataframe(view[[c for c in show_cols if c in view.columns]], use_container_width=True, hide_index=True, height=340)

    c3, c4 = st.columns(2)
    with c3:
        priced = df[df["harga_clean"].notna()]
        fig3 = px.histogram(priced, x="harga_clean", nbins=35, log_y=True, color_discrete_sequence=["#22d3ee"])
        plotly_dark_layout(fig3, "Distribusi Harga Terverifikasi (IDR, skala Y log)", height=290)
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        kw_cov = rlog.get("price_coverage_by_keyword", {})
        if kw_cov:
            import pandas as pd
            cov_df = pd.DataFrame(
                [
                    {"keyword": k, "coverage_pct": round(v["priced"] / max(1, v["total"]) * 100, 1)}
                    for k, v in kw_cov.items()
                ]
            ).sort_values("coverage_pct")
            fig4 = px.bar(cov_df, x="coverage_pct", y="keyword", orientation="h", color_discrete_sequence=["#34d399"])
            plotly_dark_layout(fig4, "Cakupan Harga per Keyword (%)", height=290)
            st.plotly_chart(fig4, use_container_width=True)

    with st.expander(f"Log Audit Perbaikan Column-Shift & Harga (`repair_audit.csv`, {len(audit_df)} event)"):
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

    with st.expander("Pemetaan File Sumber (`reports/data_mapping.md`)"):
        md = read_text_file(PROJECT_ROOT / "reports" / "data_mapping.md")
        if md:
            st.markdown(md)
