"""Page 10 — Settings, Reproducibility Constants, Paths & SQLite Status."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from config.phase5_settings import (
    DB_PATH,
    DEFAULT_ROI_CONFIG,
    DEFAULT_TRACKER_CONFIG,
    EXTERNAL_DATA_DIR,
    RSS_ITEMS_CSV,
    RSS_RATE_LIMIT_SEC,
    VISION_EXPORT_DIR,
    VISION_MODEL_WEIGHTS,
)
from config.settings import (
    ASSOCIATION_MODE_LABEL,
    CLEANED_DATA_CSV,
    CLS_MODEL_DIR,
    CV_FOLDS,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_MASTER_FILE,
    REG_MODEL_DIR,
    REPORTS_DIR,
    TEST_SIZE,
    VIDEOS_DIR,
)
from src.dashboard.data_access import get_db_table_counts
from src.dashboard.theme import render_header, render_kpi_card


def _status_row(label: str, path: Path) -> dict:
    exists = path.exists()
    if exists and path.is_file():
        size = f"{path.stat().st_size:,} B"
    elif exists and path.is_dir():
        size = f"{sum(1 for _ in path.iterdir())} items"
    else:
        size = "-"
    return {
        "Komponen": label,
        "Path": str(path),
        "Status": "AVAILABLE" if exists else "MISSING",
        "Ukuran / Isi": size,
    }


def render() -> None:
    counts = get_db_table_counts()
    db_exists = DB_PATH.exists()
    db_size = f"{DB_PATH.stat().st_size / 1024:.1f} KB" if db_exists else "Missing"

    render_header(
        "Settings & System Status",
        "Konfigurasi reproduksibilitas, lokasi dataset, status SQLite, dan inventaris model",
        badges=[
            (f"SEED={RANDOM_STATE}", "info"),
            (f"Split {int((1-TEST_SIZE)*100)}:{int(TEST_SIZE*100)}", "violet"),
            (f"DB {db_size}", "ok" if db_exists else "na"),
        ],
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("RANDOM_STATE", str(RANDOM_STATE), "Konstan di seluruh eksperimen ML", "#38bdf8")
    with k2:
        render_kpi_card("Train : Test Split", f"{int((1-TEST_SIZE)*100)} : {int(TEST_SIZE*100)}", f"CV Folds: {CV_FOLDS}", "#a78bfa")
    with k3:
        render_kpi_card("SQLite Status", "Online" if db_exists else "Offline", f"{len(counts)} tabel · {sum(counts.values()):,} baris", "#34d399" if db_exists else "#f87171")
    with k4:
        render_kpi_card("Execution Mode", "CPU-First", f"Python {sys.version.split()[0]} · {platform.system()}", "#22d3ee")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Path Data & Artefak")
        paths_df = pd.DataFrame(
            [
                _status_row("Project Root", PROJECT_ROOT),
                _status_row("Raw Master Excel", RAW_MASTER_FILE),
                _status_row("Cleaned Tokopedia CSV", CLEANED_DATA_CSV),
                _status_row("Videos Directory", VIDEOS_DIR),
                _status_row("Vision Exports", VISION_EXPORT_DIR),
                _status_row("External RSS CSV", RSS_ITEMS_CSV),
                _status_row("External Data Dir", EXTERNAL_DATA_DIR),
                _status_row("Reports Directory", REPORTS_DIR),
                _status_row("SQLite Database", DB_PATH),
                _status_row("YOLOv8n Weights", VISION_MODEL_WEIGHTS),
            ]
        )
        st.dataframe(paths_df, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("#### Status Tabel SQLite (`retailsense.db`)")
        if counts:
            cnt_df = pd.DataFrame([{"Tabel": t, "Jumlah Baris": n} for t, n in counts.items()])
            st.dataframe(cnt_df, use_container_width=True, hide_index=True)
        else:
            st.error("retailsense.db tidak ditemukan atau kosong.")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Konfigurasi Modul & Daftar 10 Halaman")
        pages_df = pd.DataFrame(
            [
                {"No": i, "Halaman": name, "Status": "Active"}
                for i, name in enumerate(
                    [
                        "Overview",
                        "Dataset Explorer",
                        "Association Analysis",
                        "Classification",
                        "Regression",
                        "Visitor Analytics",
                        "Sentiment Analysis",
                        "Brand Monitoring",
                        "Reports & Exports",
                        "Settings",
                    ],
                    start=1,
                )
            ]
        )
        st.dataframe(pages_df, use_container_width=True, hide_index=True)
        st.json(
            {
                "association_scope_label": ASSOCIATION_MODE_LABEL,
                "default_roi": DEFAULT_ROI_CONFIG,
                "tracker_config": DEFAULT_TRACKER_CONFIG,
                "rss_rate_limit_sec": RSS_RATE_LIMIT_SEC,
            }
        )
    with c4:
        st.markdown("#### Inventaris Model Tersimpan")
        model_rows = []
        for folder in (CLS_MODEL_DIR, REG_MODEL_DIR, VISION_MODEL_WEIGHTS.parent):
            if folder.exists():
                for f in sorted(folder.iterdir()):
                    if f.is_file():
                        model_rows.append(
                            {
                                "Folder": folder.name,
                                "File": f.name,
                                "Size (MB)": round(f.stat().st_size / (1024 * 1024), 3),
                            }
                        )
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    if st.button("Clear Dashboard Cache"):
        st.cache_data.clear()
        st.success("Cache Streamlit dibersihkan.")
