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


def read_text_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")
