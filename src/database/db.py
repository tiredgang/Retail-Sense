"""SQLite database management for RetailSense (`retailsense.db`).

Uses Python built-in `sqlite3` (zero external dependencies).
Maintains explicit source traceability via `data_layer`:
  - `raw`          : original immutable inputs (`data/raw/`, `data/videos/`)
  - `processed`    : repaired/cleaned datasets (`data/processed/`)
  - `model_output` : ML/CV/Sentiment evaluation results & artifacts (`models/`, `reports/`)
  - `external_rss` : compliant public RSS feeds (`data/external/`)
  - `export`       : exported reports / annotated preview videos (`data/exports/`)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from config.phase5_settings import DB_PATH
from config.settings import (
    CLEANED_DATA_CSV,
    RAW_MASTER_FILE,
    REPAIR_LOG_JSON,
    REPORTS_DIR,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> Path:
    """Create all RetailSense SQLite tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                data_layer TEXT NOT NULL,
                file_path TEXT NOT NULL,
                row_count INTEGER,
                col_count INTEGER,
                notes TEXT,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                module TEXT NOT NULL,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                random_state INTEGER,
                config_json TEXT,
                summary_json TEXT,
                executed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS association_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER,
                algorithm TEXT NOT NULL,
                mining_scope TEXT NOT NULL,
                antecedents TEXT NOT NULL,
                consequents TEXT NOT NULL,
                support REAL NOT NULL,
                confidence REAL NOT NULL,
                lift REAL NOT NULL,
                leverage REAL,
                conviction REAL,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                FOREIGN KEY (experiment_id) REFERENCES experiments (id)
            );

            CREATE TABLE IF NOT EXISTS classification_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER,
                model_name TEXT NOT NULL,
                split_type TEXT NOT NULL,
                accuracy REAL,
                precision_macro REAL,
                recall_macro REAL,
                f1_macro REAL,
                f1_weighted REAL,
                overfit_gap_acc REAL,
                confusion_matrix_json TEXT,
                extra_json TEXT,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                FOREIGN KEY (experiment_id) REFERENCES experiments (id)
            );

            CREATE TABLE IF NOT EXISTS regression_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER,
                model_name TEXT NOT NULL,
                scale_name TEXT NOT NULL,
                mae REAL,
                rmse REAL,
                r2 REAL,
                medae REAL,
                overfit_gap_log_r2 REAL,
                extra_json TEXT,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                FOREIGN KEY (experiment_id) REFERENCES experiments (id)
            );

            CREATE TABLE IF NOT EXISTS visitor_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_filename TEXT NOT NULL,
                video_path TEXT NOT NULL,
                output_video_path TEXT,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                width INTEGER,
                height INTEGER,
                fps REAL,
                frame_count INTEGER,
                duration_sec REAL,
                frame_stride INTEGER,
                model_name TEXT,
                tracker_name TEXT,
                roi_json TEXT,
                grace_period_sec REAL,
                raw_track_ids_seen INTEGER,
                total_unique_visitors INTEGER,
                total_dwell_events INTEGER,
                avg_dwell_sec REAL,
                longest_dwell_sec REAL,
                median_dwell_sec REAL,
                processing_time_sec REAL,
                timeline_json TEXT,
                processed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dwell_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                roi_name TEXT,
                entry_time_sec REAL NOT NULL,
                exit_time_sec REAL NOT NULL,
                dwell_time_sec REAL NOT NULL,
                hits_in_roi INTEGER NOT NULL,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                FOREIGN KEY (session_id) REFERENCES visitor_sessions (id)
            );

            CREATE TABLE IF NOT EXISTS visitor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                event_time_sec REAL NOT NULL,
                frame_idx INTEGER NOT NULL,
                roi_name TEXT,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                FOREIGN KEY (session_id) REFERENCES visitor_sessions (id)
            );

            CREATE TABLE IF NOT EXISTS sentiment_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT NOT NULL,
                reason TEXT,
                n_texts_received INTEGER NOT NULL,
                positive_count INTEGER,
                negative_count INTEGER,
                neutral_count INTEGER,
                synthetic_data_used INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT,
                data_layer TEXT NOT NULL DEFAULT 'model_output',
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scraping_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                feed_url TEXT NOT NULL,
                robots_allowed INTEGER,
                http_status INTEGER,
                fetch_status TEXT NOT NULL,
                items_fetched INTEGER NOT NULL DEFAULT 0,
                items_new_inserted INTEGER NOT NULL DEFAULT 0,
                items_relevant INTEGER NOT NULL DEFAULT 0,
                error_detail TEXT,
                data_layer TEXT NOT NULL DEFAULT 'external_rss',
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS brand_mentions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                link TEXT NOT NULL UNIQUE,
                published TEXT,
                source TEXT,
                summary TEXT,
                is_relevant INTEGER NOT NULL DEFAULT 0,
                matched_keywords TEXT,
                data_layer TEXT NOT NULL DEFAULT 'external_rss',
                fetched_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    return db_path


def save_dataset_metadata(
    dataset_name: str,
    data_layer: str,
    file_path: str,
    row_count: int | None = None,
    col_count: int | None = None,
    notes: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO dataset_metadata
                (dataset_name, data_layer, file_path, row_count, col_count, notes, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_name, data_layer, file_path, row_count, col_count, notes, _utc_now()),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_experiment(
    experiment_name: str,
    module: str,
    config: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    random_state: int | None = 42,
    data_layer: str = "model_output",
    db_path: Path = DB_PATH,
) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO experiments
                (experiment_name, module, data_layer, random_state, config_json, summary_json, executed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_name,
                module,
                data_layer,
                random_state,
                json.dumps(config or {}, ensure_ascii=False),
                json.dumps(summary or {}, ensure_ascii=False),
                _utc_now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_association_rules(
    experiment_id: int,
    algorithm: str,
    rules_df: pd.DataFrame,
    mining_scope: str,
    data_layer: str = "model_output",
    db_path: Path = DB_PATH,
) -> int:
    rows = []
    for _, r in rules_df.iterrows():
        conv = None
        if "conviction" in r and pd.notna(r["conviction"]):
            try:
                v = float(r["conviction"])
                conv = None if v == float("inf") else v
            except (ValueError, TypeError):
                conv = None
        rows.append(
            (
                experiment_id,
                algorithm,
                mining_scope,
                str(r["antecedents"]),
                str(r["consequents"]),
                float(r["support"]),
                float(r["confidence"]),
                float(r["lift"]),
                float(r["leverage"]) if "leverage" in r and pd.notna(r["leverage"]) else None,
                conv,
                data_layer,
            )
        )
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO association_rules
                (experiment_id, algorithm, mining_scope, antecedents, consequents,
                 support, confidence, lift, leverage, conviction, data_layer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def save_classification_metrics(
    experiment_id: int,
    model_name: str,
    metrics: dict[str, Any],
    data_layer: str = "model_output",
    db_path: Path = DB_PATH,
) -> None:
    test_m = metrics.get("test", {})
    train_m = metrics.get("train", {})
    cv_m = metrics.get("cv_train", {})
    gap = metrics.get("overfitting_gap", {})
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO classification_metrics
                (experiment_id, model_name, split_type, accuracy, precision_macro,
                 recall_macro, f1_macro, f1_weighted, overfit_gap_acc,
                 confusion_matrix_json, extra_json, data_layer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                model_name,
                "test",
                test_m.get("accuracy"),
                test_m.get("precision_macro"),
                test_m.get("recall_macro"),
                test_m.get("f1_macro"),
                test_m.get("f1_weighted"),
                gap.get("accuracy_gap_train_minus_test"),
                json.dumps(metrics.get("confusion_matrix", [])),
                json.dumps({"train": train_m, "cv_train": cv_m}, ensure_ascii=False),
                data_layer,
            ),
        )
        conn.commit()


def save_regression_metrics(
    experiment_id: int,
    model_name: str,
    metrics: dict[str, Any],
    data_layer: str = "model_output",
    db_path: Path = DB_PATH,
) -> None:
    test_log = metrics.get("test", {}).get("log_scale", {})
    test_idr = metrics.get("test", {}).get("idr_scale", {})
    extra = json.dumps(
        {"train": metrics.get("train", {}), "cv_train_log_scale": metrics.get("cv_train_log_scale", {})},
        ensure_ascii=False,
    )
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO regression_metrics
                (experiment_id, model_name, scale_name, mae, rmse, r2, medae,
                 overfit_gap_log_r2, extra_json, data_layer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    experiment_id,
                    model_name,
                    "log1p_idr",
                    test_log.get("mae"),
                    test_log.get("rmse"),
                    test_log.get("r2"),
                    None,
                    metrics.get("overfitting_gap_log_r2"),
                    extra,
                    data_layer,
                ),
                (
                    experiment_id,
                    model_name,
                    "idr",
                    test_idr.get("mae_idr"),
                    test_idr.get("rmse_idr"),
                    test_idr.get("r2_idr"),
                    test_idr.get("medae_idr"),
                    metrics.get("overfitting_gap_log_r2"),
                    extra,
                    data_layer,
                ),
            ],
        )
        conn.commit()


def save_visitor_session(session: dict[str, Any], db_path: Path = DB_PATH) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO visitor_sessions
                (video_filename, video_path, output_video_path, data_layer, width, height,
                 fps, frame_count, duration_sec, frame_stride, model_name, tracker_name,
                 roi_json, grace_period_sec, raw_track_ids_seen, total_unique_visitors,
                 total_dwell_events, avg_dwell_sec, longest_dwell_sec, median_dwell_sec,
                 processing_time_sec, timeline_json, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session["video_filename"],
                session["video_path"],
                session.get("output_video_path"),
                "model_output",
                session.get("width"),
                session.get("height"),
                session.get("fps"),
                session.get("frame_count"),
                session.get("duration_sec"),
                session.get("frame_stride"),
                session.get("model_name"),
                session.get("tracker_name"),
                json.dumps(session.get("roi_config", {}), ensure_ascii=False),
                session.get("grace_period_sec"),
                session.get("raw_track_ids_seen"),
                session.get("total_unique_visitors"),
                session.get("total_dwell_events"),
                session.get("avg_dwell_sec"),
                session.get("longest_dwell_sec"),
                session.get("median_dwell_sec"),
                session.get("processing_time_sec"),
                json.dumps(session.get("timeline", []), ensure_ascii=False),
                session.get("processed_at", _utc_now()),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_dwell_records(
    session_id: int, records: Iterable[dict[str, Any]], db_path: Path = DB_PATH
) -> int:
    rows = [
        (
            session_id,
            int(r["track_id"]),
            r.get("roi_name", "Full Frame"),
            float(r["entry_time_sec"]),
            float(r["exit_time_sec"]),
            float(r["dwell_time_sec"]),
            int(r["hits_in_roi"]),
            "model_output",
        )
        for r in records
    ]
    if not rows:
        return 0
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO dwell_records
                (session_id, track_id, roi_name, entry_time_sec, exit_time_sec,
                 dwell_time_sec, hits_in_roi, data_layer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def save_visitor_events(
    session_id: int, events: Iterable[dict[str, Any]], db_path: Path = DB_PATH
) -> int:
    rows = [
        (
            session_id,
            int(e["track_id"]),
            str(e["event_type"]),
            float(e["event_time_sec"]),
            int(e["frame_idx"]),
            e.get("roi_name", "Full Frame"),
            "model_output",
        )
        for e in events
    ]
    if not rows:
        return 0
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO visitor_events
                (session_id, track_id, event_type, event_time_sec, frame_idx, roi_name, data_layer)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def save_sentiment_run(payload: dict[str, Any], db_path: Path = DB_PATH) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO sentiment_runs
                (status, reason, n_texts_received, positive_count, negative_count,
                 neutral_count, synthetic_data_used, payload_json, data_layer, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.get("status", "unavailable"),
                payload.get("reason"),
                int(payload.get("n_texts_received", 0)),
                payload.get("positive"),
                payload.get("negative"),
                payload.get("neutral"),
                1 if payload.get("synthetic_data_used") else 0,
                json.dumps(payload, ensure_ascii=False),
                "model_output",
                _utc_now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_scraping_meta(meta: dict[str, Any], db_path: Path = DB_PATH) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scraping_metadata
                (source_name, feed_url, robots_allowed, http_status, fetch_status,
                 items_fetched, items_new_inserted, items_relevant, error_detail,
                 data_layer, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["source_name"],
                meta["feed_url"],
                None if meta.get("robots_allowed") is None else int(bool(meta["robots_allowed"])),
                meta.get("http_status"),
                meta["fetch_status"],
                int(meta.get("items_fetched", 0)),
                int(meta.get("items_new_inserted", 0)),
                int(meta.get("items_relevant", 0)),
                meta.get("error_detail"),
                "external_rss",
                meta.get("fetched_at", _utc_now()),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_brand_mentions(items: Iterable[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    """Insert deduplicated RSS items (UNIQUE on `link`). Returns count of newly inserted rows."""
    inserted = 0
    with _connect(db_path) as conn:
        for item in items:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO brand_mentions
                    (title, link, published, source, summary, is_relevant,
                     matched_keywords, data_layer, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.get("title"),
                    item["link"],
                    item.get("published"),
                    item.get("source"),
                    item.get("summary"),
                    1 if item.get("is_relevant") else 0,
                    item.get("matched_keywords", ""),
                    "external_rss",
                    item.get("fetched_at", _utc_now()),
                ),
            )
            inserted += cur.rowcount
        conn.commit()
    return inserted


def get_table_counts(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return actual row counts for every user table in SQLite."""
    with _connect(db_path) as conn:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def seed_phase4_outputs(db_path: Path = DB_PATH) -> dict[str, int]:
    """Read-only ingest of completed Phase 4 artifacts into SQLite (does NOT modify Phase 4 files)."""
    init_db(db_path)

    # Guard against duplicating seed rows if re-run
    with _connect(db_path) as conn:
        existing_exp = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
    if existing_exp > 0:
        return get_table_counts(db_path)

    if REPAIR_LOG_JSON.exists():
        repair_log = json.loads(REPAIR_LOG_JSON.read_text(encoding="utf-8"))
        save_dataset_metadata(
            dataset_name="dataset_bersih_tokped.xlsx",
            data_layer="raw",
            file_path=str(RAW_MASTER_FILE),
            row_count=repair_log.get("raw_rows"),
            col_count=13,
            notes="Immutable primary Google Drive dataset (read-only).",
            db_path=db_path,
        )
        save_dataset_metadata(
            dataset_name="tokped_cleaned.csv",
            data_layer="processed",
            file_path=str(CLEANED_DATA_CSV),
            row_count=repair_log.get("cleaned_rows"),
            col_count=19,
            notes="Column-shift repaired, Harga Asli recovered, URL extParam keywords recovered.",
            db_path=db_path,
        )

    assoc_json = REPORTS_DIR / "association_metrics.json"
    if assoc_json.exists():
        am = json.loads(assoc_json.read_text(encoding="utf-8"))
        exp_id = save_experiment(
            experiment_name="phase4_association_option_b",
            module="Association Rule Mining",
            config=am.get("parameters"),
            summary=am.get("comparison"),
            random_state=42,
            db_path=db_path,
        )
        fp_csv = REPORTS_DIR / "association_rules_fpgrowth.csv"
        ap_csv = REPORTS_DIR / "association_rules_apriori.csv"
        if fp_csv.exists():
            save_association_rules(
                exp_id, "fpgrowth", pd.read_csv(fp_csv), am["mining_scope_label"], db_path=db_path
            )
        if ap_csv.exists():
            save_association_rules(
                exp_id, "apriori", pd.read_csv(ap_csv), am["mining_scope_label"], db_path=db_path
            )

    cls_json = REPORTS_DIR / "classification_metrics.json"
    if cls_json.exists():
        cm = json.loads(cls_json.read_text(encoding="utf-8"))
        exp_id = save_experiment(
            experiment_name="phase4_classification_4class_domain",
            module="Classification",
            config={"features": cm.get("features_used"), "test_size": cm.get("test_size"), "cv_folds": cm.get("cv_folds")},
            summary={"best_model": cm.get("best_model_by_test_f1_macro"), "n_used": cm.get("n_used")},
            random_state=cm.get("random_state", 42),
            db_path=db_path,
        )
        for model_name, metrics in cm.get("models", {}).items():
            save_classification_metrics(exp_id, model_name, metrics, db_path=db_path)

    reg_json = REPORTS_DIR / "regression_metrics.json"
    if reg_json.exists():
        rm = json.loads(reg_json.read_text(encoding="utf-8"))
        exp_id = save_experiment(
            experiment_name="phase4_regression_log1p_price",
            module="Regression",
            config={"features": rm.get("features_used"), "target": rm.get("target"), "test_size": rm.get("test_size")},
            summary={"best_model": rm.get("best_model_by_test_log_rmse"), "n_used": rm.get("n_used_verified_prices")},
            random_state=rm.get("random_state", 42),
            db_path=db_path,
        )
        for model_name, metrics in rm.get("models", {}).items():
            save_regression_metrics(exp_id, model_name, metrics, db_path=db_path)

    return get_table_counts(db_path)
