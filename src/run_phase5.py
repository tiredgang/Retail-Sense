"""End-to-end runner for RetailSense Phase 5 (Additional AI Modules + SQLite).

Usage (Windows PowerShell from RetailSense root):
    .\\.venv\\Scripts\\python.exe -m src.run_phase5
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from config.phase5_settings import DB_PATH, ensure_phase5_dirs
from config.settings import REPORTS_DIR
from src.database.db import get_table_counts, init_db, seed_phase4_outputs
from src.scraping import rss_monitor
from src.sentiment import analyzer
from src.vision import tracker


def main() -> None:
    ensure_phase5_dirs()
    print("=" * 72)
    print("RetailSense — Phase 5 (SQLite + Sentiment + RSS + YOLOv8n/ByteTrack)")
    print("=" * 72)

    init_db()
    seeded_counts = seed_phase4_outputs()
    print(f"[sqlite] Initialized & seeded Phase 4 (read-only) -> {DB_PATH}")
    print(f"[sqlite] Seeded counts: {seeded_counts}")
    print("-" * 72)

    sent_res = analyzer.run()
    print("-" * 72)

    rss_res = rss_monitor.run()
    print("-" * 72)

    vis_res = tracker.run_all()
    print("-" * 72)

    final_counts = get_table_counts()
    summary = {
        "pipeline": "Phase 5 — Additional AI Modules + SQLite",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sqlite_db": str(DB_PATH),
        "sqlite_table_counts": final_counts,
        "sentiment_status": sent_res["status"],
        "rss_feeds_ok": rss_res["feeds_ok"],
        "rss_feeds_attempted": rss_res["feeds_attempted"],
        "rss_total_unique_items": rss_res["total_unique_items_stored"],
        "rss_total_relevant_items": rss_res["total_relevant_items_stored"],
        "vision_videos_processed": vis_res["videos_processed"],
        "vision_sessions": [
            {
                "video": s["video_filename"],
                "unique_visitors": s["total_unique_visitors"],
                "avg_dwell_sec": s["avg_dwell_sec"],
                "longest_dwell_sec": s["longest_dwell_sec"],
                "processing_time_sec": s["processing_time_sec"],
            }
            for s in vis_res["sessions"]
        ],
    }
    out_path = REPORTS_DIR / "phase5_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 72)
    print(f"[run_phase5] Completed cleanly -> {out_path}")


if __name__ == "__main__":
    main()
