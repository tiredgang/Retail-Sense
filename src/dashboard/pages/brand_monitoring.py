"""Page 8 — Brand Monitoring (Compliant Public RSS, Separate from Drive Dataset)."""

from __future__ import annotations

from collections import Counter

import plotly.express as px
import streamlit as st

from src.dashboard.data_access import load_rss_items, load_rss_summary, query_sqlite_df
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    rss_sum = load_rss_summary()
    rss_df = load_rss_items()
    meta_df = query_sqlite_df("SELECT * FROM scraping_metadata ORDER BY id DESC")

    render_header(
        "Brand Reputation Monitoring (RSS)",
        "Koleksi berita RSS publik Indonesia patuh robots.txt & rate limit (terpisah dari dataset Drive)",
        badges=[
            ("data_layer: external_rss", "info"),
            (f"Robots OK: {rss_sum.get('feeds_ok', 0)}/{rss_sum.get('feeds_attempted', 0)}", "ok"),
        ],
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("RSS Feeds OK", f"{rss_sum.get('feeds_ok', 0)} / {rss_sum.get('feeds_attempted', 0)}", f"Rate limit: {rss_sum.get('rate_limit_sec', 2.0)} s", "#34d399")
    with k2:
        render_kpi_card("Unique Articles", str(rss_sum.get("total_unique_items_stored", 0)), "Deduplikasi ketat berdasarkan URL", "#38bdf8")
    with k3:
        render_kpi_card("Relevant Mentions", str(rss_sum.get("total_relevant_items_stored", 0)), "Match keyword outdoor/ritel/wisata/lingkungan", "#a78bfa")
    with k4:
        render_kpi_card("Raw Separation", "Isolated", "Disimpan di data/external/ (bukan data/raw/)", "#22d3ee")

    if rss_df.empty:
        render_banner("Belum ada data RSS di data/external/brand_rss_items.csv.", "na")
    else:
        c1, c2 = st.columns(2)
        with c1:
            src_cnt = rss_df["source"].value_counts().reset_index()
            src_cnt.columns = ["source", "articles"]
            fig1 = px.bar(src_cnt, x="articles", y="source", orientation="h", color_discrete_sequence=["#38bdf8"], text="articles")
            plotly_dark_layout(fig1, "Artikel Unik per Sumber RSS", height=300)
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            kw_counter: Counter[str] = Counter()
            for val in rss_df[rss_df["is_relevant"] == True]["matched_keywords"].dropna():
                for kw in str(val).split(","):
                    if kw.strip():
                        kw_counter[kw.strip()] += 1
            if kw_counter:
                import pandas as pd
                kw_df = pd.DataFrame(kw_counter.most_common(12), columns=["keyword", "hits"]).iloc[::-1]
                fig2 = px.bar(kw_df, x="hits", y="keyword", orientation="h", color_discrete_sequence=["#a78bfa"], text="hits")
                plotly_dark_layout(fig2, "Frekuensi Keyword Relevan", height=300)
                st.plotly_chart(fig2, use_container_width=True)

        f1, f2 = st.columns([1, 2])
        with f1:
            only_rel = st.checkbox("Tampilkan hanya artikel relevan", value=True)
        with f2:
            search = st.text_input("Filter judul / keyword", placeholder="mis. wisata, lingkungan, laut...")

        view = rss_df.copy()
        if only_rel:
            view = view[view["is_relevant"] == True]
        if search.strip():
            s = search.strip()
            view = view[
                view["title"].astype(str).str.contains(s, case=False, na=False)
                | view["matched_keywords"].astype(str).str.contains(s, case=False, na=False)
            ]

        st.caption(
            f"Menampilkan `{len(view)}` artikel · "
            "Catatan metodologis: filter relevansi berbasis keyword umum/longgar (`wisata`, `lingkungan`, `laut`, `ritel`, dll.), "
            "sehingga berita non-produk tetap dapat terjaring dan memerlukan kurasi lanjutan."
        )
        st.dataframe(
            view[["source", "matched_keywords", "title", "published", "link"]],
            use_container_width=True,
            hide_index=True,
            height=340,
            column_config={"link": st.column_config.LinkColumn("Source URL")},
        )

    if not meta_df.empty:
        with st.expander("Audit Status `robots.txt` & HTTP (`scraping_metadata`)"):
            st.dataframe(
                meta_df[["source_name", "robots_allowed", "http_status", "fetch_status", "items_fetched", "items_new_inserted", "items_relevant", "fetched_at"]],
                use_container_width=True,
                hide_index=True,
            )

    if st.button("Refresh RSS Feeds (Patuh robots.txt & Rate Limit)"):
        with st.spinner("Mengambil ulang feed RSS publik..."):
            from src.scraping.rss_monitor import run as run_rss
            res = run_rss()
        st.cache_data.clear()
        st.success(f"Selesai: {res['total_unique_items_stored']} artikel unik ({res['total_relevant_items_stored']} relevan).")
        st.rerun()
