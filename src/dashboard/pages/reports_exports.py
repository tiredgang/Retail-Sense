"""Page 9 — Reports & Exports (Real CSV/JSON Downloads from SQLite & reports/)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import PROJECT_ROOT, REPORTS_DIR
from src.dashboard.data_access import (
    load_association_metrics,
    load_classification_metrics,
    load_cleaned_products,
    load_regression_metrics,
    load_repair_audit,
    load_repair_log,
    load_rss_summary,
    load_sentiment_status,
    load_vision_summary,
    query_sqlite_df,
    read_text_file,
)
from src.dashboard.theme import render_header, render_kpi_card


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding="utf-8").encode("utf-8")


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def render() -> None:
    render_header(
        "Reports & Exports",
        "Unduh seluruh data aktual, rules, metrik model, dwell records, dan brand mentions langsung dari SQLite / reports/",
        badges=[("Real Data Exports", "ok"), ("CSV & JSON", "info")],
    )

    # Load real datasets & SQLite tables
    rules_fp_df = query_sqlite_df("SELECT * FROM association_rules WHERE algorithm='fpgrowth' ORDER BY lift DESC")
    rules_ap_df = query_sqlite_df("SELECT * FROM association_rules WHERE algorithm='apriori' ORDER BY lift DESC")
    cls_sql_df = query_sqlite_df("SELECT * FROM classification_metrics")
    reg_sql_df = query_sqlite_df("SELECT * FROM regression_metrics")
    sess_df = query_sqlite_df("SELECT * FROM visitor_sessions ORDER BY id ASC")
    dwell_df = query_sqlite_df("SELECT * FROM dwell_records ORDER BY session_id, entry_time_sec")
    events_df = query_sqlite_df("SELECT * FROM visitor_events ORDER BY session_id, event_time_sec")
    brand_df = query_sqlite_df("SELECT * FROM brand_mentions ORDER BY is_relevant DESC, id ASC")
    scrap_meta_df = query_sqlite_df("SELECT * FROM scraping_metadata ORDER BY id DESC")
    cleaned_df = load_cleaned_products()
    audit_df = load_repair_audit()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Association Rules", str(len(rules_fp_df)), "FP-Growth & Apriori dari SQLite", "#fbbf24")
    with k2:
        render_kpi_card("Dwell Records", str(len(dwell_df)), f"{len(events_df)} event ENTER/EXIT", "#38bdf8")
    with k3:
        render_kpi_card("Brand Mentions", str(len(brand_df)), f"{int(brand_df['is_relevant'].sum()) if not brand_df.empty else 0} relevan", "#a78bfa")
    with k4:
        render_kpi_card("Cleaned Products", str(len(cleaned_df)), f"{len(audit_df)} log perbaikan data", "#34d399")

    # Section 1: Association & ML exports
    st.markdown("#### 1. Export Machine Learning & Association Rules")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Association Rules**")
        st.download_button(
            "Download FP-Growth Rules (CSV)",
            data=_df_to_csv_bytes(rules_fp_df),
            file_name="retailsense_association_fpgrowth.csv",
            mime="text/csv",
            disabled=rules_fp_df.empty,
            key="dl_assoc_fp_csv",
        )
        st.download_button(
            "Download Apriori Rules (CSV)",
            data=_df_to_csv_bytes(rules_ap_df),
            file_name="retailsense_association_apriori.csv",
            mime="text/csv",
            disabled=rules_ap_df.empty,
            key="dl_assoc_ap_csv",
        )
        st.download_button(
            "Download Association Metrics (JSON)",
            data=_json_bytes(load_association_metrics()),
            file_name="retailsense_association_metrics.json",
            mime="application/json",
            disabled=not bool(load_association_metrics()),
            key="dl_assoc_json",
        )

    with c2:
        st.markdown("**Classification Metrics**")
        st.download_button(
            "Download Classification SQLite (CSV)",
            data=_df_to_csv_bytes(cls_sql_df),
            file_name="retailsense_classification_metrics.csv",
            mime="text/csv",
            disabled=cls_sql_df.empty,
            key="dl_cls_csv",
        )
        st.download_button(
            "Download Classification Full (JSON)",
            data=_json_bytes(load_classification_metrics()),
            file_name="retailsense_classification_metrics.json",
            mime="application/json",
            disabled=not bool(load_classification_metrics()),
            key="dl_cls_json",
        )

    with c3:
        st.markdown("**Regression Metrics**")
        st.download_button(
            "Download Regression SQLite (CSV)",
            data=_df_to_csv_bytes(reg_sql_df),
            file_name="retailsense_regression_metrics.csv",
            mime="text/csv",
            disabled=reg_sql_df.empty,
            key="dl_reg_csv",
        )
        st.download_button(
            "Download Regression Full (JSON)",
            data=_json_bytes(load_regression_metrics()),
            file_name="retailsense_regression_metrics.json",
            mime="application/json",
            disabled=not bool(load_regression_metrics()),
            key="dl_reg_json",
        )

    # Section 2: Computer Vision, Sentiment & Brand Monitoring
    st.markdown("#### 2. Export Visitor Dwell Time, Sentiment & Brand Monitoring")
    v1, v2, v3 = st.columns(3)
    with v1:
        st.markdown("**Computer Vision (SQLite)**")
        st.download_button(
            "Download Visitor Sessions (CSV)",
            data=_df_to_csv_bytes(sess_df),
            file_name="retailsense_visitor_sessions.csv",
            mime="text/csv",
            disabled=sess_df.empty,
            key="dl_sess_csv",
        )
        st.download_button(
            "Download Dwell Records (CSV)",
            data=_df_to_csv_bytes(dwell_df),
            file_name="retailsense_dwell_records.csv",
            mime="text/csv",
            disabled=dwell_df.empty,
            key="dl_dwell_csv",
        )
        st.download_button(
            "Download Entry/Exit Events (CSV)",
            data=_df_to_csv_bytes(events_df),
            file_name="retailsense_visitor_events.csv",
            mime="text/csv",
            disabled=events_df.empty,
            key="dl_events_csv",
        )

    with v2:
        st.markdown("**Brand Monitoring (RSS)**")
        st.download_button(
            "Download All Brand Mentions (CSV)",
            data=_df_to_csv_bytes(brand_df),
            file_name="retailsense_brand_mentions.csv",
            mime="text/csv",
            disabled=brand_df.empty,
            key="dl_brand_csv",
        )
        rel_brand = brand_df[brand_df["is_relevant"] == 1] if not brand_df.empty else pd.DataFrame()
        st.download_button(
            "Download Relevant Mentions (CSV)",
            data=_df_to_csv_bytes(rel_brand),
            file_name="retailsense_brand_mentions_relevant.csv",
            mime="text/csv",
            disabled=rel_brand.empty,
            key="dl_brand_rel_csv",
        )
        st.download_button(
            "Download RSS Scraping Log (CSV)",
            data=_df_to_csv_bytes(scrap_meta_df),
            file_name="retailsense_scraping_metadata.csv",
            mime="text/csv",
            disabled=scrap_meta_df.empty,
            key="dl_scrap_meta_csv",
        )

    with v3:
        st.markdown("**Dataset & Snapshot**")
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            data=_df_to_csv_bytes(cleaned_df),
            file_name="retailsense_tokped_cleaned.csv",
            mime="text/csv",
            disabled=cleaned_df.empty,
            key="dl_cleaned_csv",
        )
        st.download_button(
            "Download Repair Audit Log (CSV)",
            data=_df_to_csv_bytes(audit_df),
            file_name="retailsense_repair_audit.csv",
            mime="text/csv",
            disabled=audit_df.empty,
            key="dl_audit_csv",
        )
        bundle = {
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "repair_log": load_repair_log(),
            "association": load_association_metrics(),
            "classification": load_classification_metrics(),
            "regression": load_regression_metrics(),
            "vision": load_vision_summary(),
            "sentiment": load_sentiment_status(),
            "brand_monitoring": load_rss_summary(),
        }
        st.download_button(
            "Download Full Bundle (JSON)",
            data=_json_bytes(bundle),
            file_name="retailsense_full_export.json",
            mime="application/json",
            key="dl_full_bundle_json",
        )

    # Preview documentation artifacts
    with st.expander("Preview `DATASET_REPORT.md`"):
        st.markdown(read_text_file(PROJECT_ROOT / "DATASET_REPORT.md"))
    with st.expander("Preview `reports/data_mapping.md`"):
        st.markdown(read_text_file(REPORTS_DIR / "data_mapping.md"))
