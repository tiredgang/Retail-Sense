"""Read-only cached data access layer for the RetailSense Streamlit dashboard."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config.phase5_settings import DB_PATH, RSS_ITEMS_CSV, RSS_SUMMARY_JSON, SENTIMENT_STATUS_JSON, VISION_SUMMARY_JSON
from config.settings import (
    CLEANED_DATA_CSV,
    REPAIR_AUDIT_CSV,
    REPAIR_LOG_JSON,
    REPORTS_DIR,
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8")


@st.cache_data(ttl=30)
def load_cleaned_products() -> pd.DataFrame:
    return _read_csv(CLEANED_DATA_CSV)


@st.cache_data(ttl=30)
def load_repair_log() -> dict[str, Any]:
    return _read_json(REPAIR_LOG_JSON)


@st.cache_data(ttl=30)
def load_repair_audit() -> pd.DataFrame:
    return _read_csv(REPAIR_AUDIT_CSV)


@st.cache_data(ttl=30)
def load_association_metrics() -> dict[str, Any]:
    return _read_json(REPORTS_DIR / "association_metrics.json")


@st.cache_data(ttl=30)
def load_association_rules(variant: str = "fpgrowth") -> pd.DataFrame:
    mapping = {
        "fpgrowth": REPORTS_DIR / "association_rules_fpgrowth.csv",
        "apriori": REPORTS_DIR / "association_rules_apriori.csv",
        "top_distinct": REPORTS_DIR / "association_rules_top_distinct.csv",
        "cross_domain": REPORTS_DIR / "association_rules_cross_domain.csv",
    }
    return _read_csv(mapping[variant])


@st.cache_data(ttl=30)
def load_classification_metrics() -> dict[str, Any]:
    return _read_json(REPORTS_DIR / "classification_metrics.json")


@st.cache_data(ttl=30)
def load_misclassifications() -> pd.DataFrame:
    return _read_csv(REPORTS_DIR / "classification_misclassifications.csv")


@st.cache_data(ttl=30)
def load_regression_metrics() -> dict[str, Any]:
    return _read_json(REPORTS_DIR / "regression_metrics.json")


@st.cache_data(ttl=30)
def load_regression_predictions() -> pd.DataFrame:
    return _read_csv(REPORTS_DIR / "regression_test_predictions.csv")


@st.cache_data(ttl=30)
def load_regression_top_errors() -> pd.DataFrame:
    return _read_csv(REPORTS_DIR / "regression_top_errors.csv")


@st.cache_data(ttl=30)
def load_vision_summary() -> dict[str, Any]:
    return _read_json(VISION_SUMMARY_JSON)


@st.cache_data(ttl=30)
def load_sentiment_status() -> dict[str, Any]:
    return _read_json(SENTIMENT_STATUS_JSON)


@st.cache_data(ttl=30)
def load_rss_summary() -> dict[str, Any]:
    return _read_json(RSS_SUMMARY_JSON)


@st.cache_data(ttl=30)
def load_rss_items() -> pd.DataFrame:
    return _read_csv(RSS_ITEMS_CSV)


@st.cache_data(ttl=15)
def query_sqlite_df(sql: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(str(DB_PATH)) as conn:
        return pd.read_sql_query(sql, conn)


@st.cache_data(ttl=15)
def get_db_table_counts() -> dict[str, int]:
    if not DB_PATH.exists():
        return {}
    with sqlite3.connect(str(DB_PATH)) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


# Scene deduplication mapping (preserves all DB rows; prevents double-counting in aggregates)
SCENE_GROUPS: dict[str, tuple[str, str, bool]] = {
    "footage_cctv_retail_1Q3.mp4": ("scene_a_110s", "Scene A", True),
    "footage cctv retail (2).mp4": ("scene_a_110s", "Scene A", False),
    "E43A inside the Retail store in USA #2.mp4": ("scene_b_60s", "Scene B", True),
    "footage_cctv_retail_1xe.mp4": ("scene_b_60s", "Scene B", False),
}


def annotate_visitor_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `unique_scene_group`, `is_scene_primary`, and `scene_status` columns."""
    if df.empty:
        return df
    out = df.copy()
    groups = []
    primaries = []
    statuses = []
    seen_primary_groups: set[str] = set()
    for _, row in out.iterrows():
        fname = str(row["video_filename"])
        if fname in SCENE_GROUPS:
            grp, label, is_rep = SCENE_GROUPS[fname]
        else:
            grp, label, is_rep = f"custom_{fname}", "Custom", True
        # Ensure at most 1 primary row per scene group
        is_primary = bool(is_rep and grp not in seen_primary_groups)
        if is_primary:
            seen_primary_groups.add(grp)
        groups.append(grp)
        primaries.append(is_primary)
        statuses.append(
            f"Primer ({label})" if is_primary else "Duplikat adegan / beda resolusi/stride"
        )
    out["unique_scene_group"] = groups
    out["is_scene_primary"] = primaries
    out["scene_status"] = statuses
    return out


def read_text_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")
