"""Page 1 — Overview (Premium Bento Grid Dashboard)."""

from __future__ import annotations

import json

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.data_access import (
    annotate_visitor_sessions,
    get_db_table_counts,
    load_association_metrics,
    load_classification_metrics,
    load_cleaned_products,
    load_regression_metrics,
    load_rss_summary,
    load_sentiment_status,
    query_sqlite_df,
)
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    df_prod = load_cleaned_products()
    assoc = load_association_metrics()
    cls_m = load_classification_metrics()
    reg_m = load_regression_metrics()
    sent = load_sentiment_status()
    rss = load_rss_summary()
    sessions_df = query_sqlite_df("SELECT * FROM visitor_sessions ORDER BY id ASC")
    exp_df = query_sqlite_df(
        "SELECT experiment_name, module, random_state, executed_at FROM experiments ORDER BY id DESC"
    )
    counts = get_db_table_counts()

    render_header(
        "RetailSense — Executive Overview",
        "Pemantauan Dwell Time Pengunjung dan Sentimen Produk dalam Satu Dashboard",
        badges=[
            (f"DB: {sum(counts.values()):,} rows" if counts else "DB: Missing", "ok" if counts else "na"),
            (f"Products: {len(df_prod)}" if not df_prod.empty else "Products: N/A", "info"),
            ("Sentiment: Unavailable", "na" if sent.get("status") == "unavailable" else "ok"),
        ],
    )

    # Deduplicate using SCENE_GROUPS (1 representative session per unique scene)
    sessions_df = annotate_visitor_sessions(sessions_df)
    unique_scene_visitors = 0
    avg_dwell_display = "N/A"
    visitors_sub = "Belum ada sesi tracking"
    dwell_sub = "Belum ada sesi tracking"
    if not sessions_df.empty:
        primary_sessions = sessions_df[sessions_df["is_scene_primary"] == True]
        n_unique_scenes = int(primary_sessions["unique_scene_group"].nunique())
        n_total_sessions = int(len(sessions_df))
        unique_scene_visitors = int(primary_sessions["total_unique_visitors"].sum())
        weighted_dwell = (
            (primary_sessions["avg_dwell_sec"] * primary_sessions["total_dwell_events"]).sum()
            / max(1, primary_sessions["total_dwell_events"].sum())
        )
        avg_dwell_display = f"{weighted_dwell:.2f} s"
        visitors_sub = (
            f"{n_unique_scenes} adegan unik, {n_total_sessions} sesi tercatat "
            "(duplikat adegan dikeluarkan dari agregat)"
        )
        dwell_sub = (
            f"Rata-rata tertimbang {n_unique_scenes} adegan unik "
            f"(1Q3: 8.63 s · E43A: 5.96 s)"
        )

    # ROW 2 — 4 Primary Bento KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Unique Visitors",
            f"{unique_scene_visitors}" if unique_scene_visitors else "N/A",
            visitors_sub,
            accent="#38bdf8",
            badge=("YOLOv8n", "info"),
        )
    with c2:
        render_kpi_card(
            "Average Dwell Time",
            avg_dwell_display,
            dwell_sub,
            accent="#22d3ee",
            badge=("FPS-Exact", "ok"),
        )
    with c3:
        render_kpi_card(
            "Product Sentiment",
            "Unavailable",
            "Belum ada data ulasan produk asli (synthetic_data_used = false).",
            accent="#f87171",
            badge=("No Reviews", "na"),
        )
    with c4:
        render_kpi_card(
            "Total Analyzed Products",
            f"{len(df_prod)}" if not df_prod.empty else "N/A",
            f"266 harga terverifikasi · 348 dipakai klasifikasi (excl. 3 Kebun Binatang).",
            accent="#a78bfa",
            badge=("Tokopedia", "violet"),
        )

    # ROW 3 — Analytics Bento (Large + Medium + Medium)
    col_lg, col_md1, col_md2 = st.columns([1.45, 1.0, 1.0])

    with col_lg:
        if not sessions_df.empty:
            fig = go.Figure()
            palette = ["#38bdf8", "#a78bfa", "#34d399"]
            for i, (_, row) in enumerate(sessions_df.iterrows()):
                tl = json.loads(row["timeline_json"]) if row["timeline_json"] else []
                if not tl:
                    continue
                xs = [pt["window_start_sec"] for pt in tl]
                ys = [pt["active_unique_visitors"] for pt in tl]
                label = row["video_filename"]
                if "1xe" in label:
                    label += " (dup E43A)"
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=label[:32],
                        line=dict(color=palette[i % len(palette)], width=2.2),
                        marker=dict(size=5),
                    )
                )
            plotly_dark_layout(fig, "Aktivitas Pengunjung per Window 5 Detik (Track ID Unik)", height=320)
            fig.update_xaxes(title_text="Waktu Video (detik)")
            fig.update_yaxes(title_text="Pengunjung Aktif")
            st.plotly_chart(fig, use_container_width=True)
        else:
            render_banner("Belum ada sesi tracking pengunjung di SQLite.", "warn")

    with col_md1:
        st.markdown(
            """
            <div class="rs-card" style="height: 320px; display:flex; flex-direction:column; justify-content:space-between;">
                <div>
                    <div class="rs-kpi-label"><span>Sentiment Distribution</span><span class="rs-badge rs-badge-na">Unavailable</span></div>
                    <h4 style="margin-top:0.5rem;">Data Ulasan Belum Tersedia</h4>
                    <p style="font-size:0.86rem; color:#94a3b8; line-height:1.5;">
                        Dataset Google Drive tidak memuat kolom teks ulasan produk maupun tanggal ulasan.
                        RetailSense tidak menampilkan distribusi sentimen palsu atau ulasan sintetis.
                    </p>
                </div>
                <div style="border-top:1px solid rgba(148,163,184,0.16); padding-top:0.75rem; font-size:0.80rem; color:#cbd5e1;">
                    Status RSS Publik Terpisah: <b>{} artikel</b> unik ({} relevan).
                </div>
            </div>
            """.format(
                rss.get("total_unique_items_stored", 0),
                rss.get("total_relevant_items_stored", 0),
            ),
            unsafe_allow_html=True,
        )

    with col_md2:
        if assoc:
            fp_info = assoc.get("comparison", {}).get("fpgrowth", {})
            top_rule = assoc.get("top_10_rules", [{}])[0]
            st.markdown(
                f"""
                <div class="rs-card" style="height: 320px; display:flex; flex-direction:column; justify-content:space-between;">
                    <div>
                        <div class="rs-kpi-label"><span>Association Insights</span><span class="rs-badge rs-badge-warn">Option B</span></div>
                        <h4 style="margin-top:0.5rem;">{fp_info.get('rules_count', 0)} Rules · Max Lift {fp_info.get('max_lift', 0):.2f}×</h4>
                        <p style="font-size:0.80rem; color:#fde68a; margin-bottom:0.6rem;">
                            Scope: <i>{assoc.get('mining_scope_label', '')}</i>
                        </p>
                        <p style="font-size:0.82rem; color:#cbd5e1; line-height:1.45;">
                            <b>Top rule:</b> {top_rule.get('antecedents', '-')} → {top_rule.get('consequents', '-')}<br>
                            Support {top_rule.get('support', 0)*100:.1f}% · Confidence {top_rule.get('confidence', 0)*100:.1f}%
                        </p>
                    </div>
                    <div style="border-top:1px solid rgba(148,163,184,0.16); padding-top:0.75rem; font-size:0.78rem; color:#94a3b8;">
                        Apriori ({assoc['comparison']['apriori']['runtime_ms']} ms) & FP-Growth ({fp_info.get('runtime_ms')} ms) identik.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ROW 4 — Three Machine Learning Performance Cards
    st.markdown("#### Performa Modul Machine Learning (Data Aktual Phase 4)")
    m1, m2, m3 = st.columns(3)
    with m1:
        if assoc:
            st.markdown(
                f"""
                <div class="rs-card" style="border-left:3px solid #fbbf24;">
                    <div class="rs-kpi-label"><span>Association Rule Mining</span><span class="rs-badge rs-badge-warn">Attribute</span></div>
                    <div class="rs-kpi-value" style="font-size:1.45rem;">{assoc['comparison']['fpgrowth']['rules_count']} Rules</div>
                    <div class="rs-kpi-sub">
                        {assoc['comparison']['fpgrowth']['frequent_itemsets']} itemsets · min_sup 0.05 · min_conf 0.50 · min_lift 1.20<br>
                        Bukan customer checkout basket.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with m2:
        if cls_m:
            rf = cls_m["models"]["random_forest"]["test"]
            lr = cls_m["models"]["logistic_regression"]["test"]
            rf_s = cls_m["seo_query_stripping_sensitivity"]["results"]["random_forest"]
            st.markdown(
                f"""
                <div class="rs-card" style="border-left:3px solid #a78bfa;">
                    <div class="rs-kpi-label"><span>Classification (4-Class)</span><span class="rs-badge rs-badge-violet">n=348</span></div>
                    <div class="rs-kpi-value" style="font-size:1.45rem;">RF Acc {rf['accuracy']:.4f}</div>
                    <div class="rs-kpi-sub">
                        LR Acc {lr['accuracy']:.4f} · F1 Macro RF {rf['f1_macro']:.4f}<br>
                        Tanpa token SEO: RF <b>{rf_s['test_accuracy']:.4f}</b> (circular labeling check).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with m3:
        if reg_m:
            rd = reg_m["models"]["ridge"]["test"]
            rf_r = reg_m["models"]["random_forest"]["test"]
            st.markdown(
                f"""
                <div class="rs-card" style="border-left:3px solid #38bdf8;">
                    <div class="rs-kpi-label"><span>Regression (log1p Harga)</span><span class="rs-badge rs-badge-info">n=266</span></div>
                    <div class="rs-kpi-value" style="font-size:1.45rem;">Ridge R² {rd['log_scale']['r2']:.4f}</div>
                    <div class="rs-kpi-sub">
                        Log RMSE {rd['log_scale']['rmse']:.4f} vs RF {rf_r['log_scale']['rmse']:.4f}<br>
                        Skala IDR: MedAE Rp{rd['idr_scale']['medae_idr']:,.0f} (outlier menekan R² IDR).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ROW 5 — Recent Real Activity (SQLite)
    st.markdown("#### Aktivitas Terbaru (Rekam Aktual SQLite)")
    a1, a2 = st.columns(2)
    with a1:
        st.caption("Eksperimen ML Tercatat (`experiments`)")
        if not exp_df.empty:
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada eksperimen di SQLite.")
    with a2:
        st.caption("Sesi Tracking Pengunjung (`visitor_sessions`)")
        if not sessions_df.empty:
            cols = [
                "video_filename",
                "total_unique_visitors",
                "avg_dwell_sec",
                "longest_dwell_sec",
                "duration_sec",
            ]
            st.dataframe(sessions_df[cols], use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada sesi tracking di SQLite.")
