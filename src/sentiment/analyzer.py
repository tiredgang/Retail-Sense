"""Indonesian product review sentiment analysis interface (Unavailable-Data State).

Strictly enforces data integrity:
  - No synthetic reviews are generated.
  - No fabricated sentiment scores are returned.
  - Ready interface `analyze_sentiment(texts)` returns an explicit unavailable status
    when no real review texts are supplied.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Sequence

from config.phase5_settings import SENTIMENT_STATUS_JSON, TARGET_SENTIMENT_CATEGORIES, ensure_phase5_dirs
from src.database.db import init_db, save_sentiment_run


def analyze_sentiment(texts: Sequence[str] | None = None) -> dict:
    """Analyze Indonesian product reviews, or return explicit Unavailable-Data State.

    Args:
        texts: Optional sequence of actual Indonesian product review strings.

    Returns:
        Structured dictionary with `status`:
          - `"unavailable"` when no real review texts are provided.
          - `"pending_model"` when real texts are provided but no trained Indonesian
            sentiment classifier has been configured yet (zero fabricated scores).
    """
    cleaned = [str(t).strip() for t in (texts or []) if t is not None and str(t).strip()]
    now = datetime.now(timezone.utc).isoformat()

    if not cleaned:
        return {
            "module": "Sentiment Analysis (Indonesian Product Reviews)",
            "status": "unavailable",
            "display_label": "Unavailable-Data State — Belum Ada Data Ulasan Produk",
            "reason": (
                "Dataset Google Drive dan direktori lokal tidak memuat teks ulasan pelanggan "
                "(review_text / review_date). Sesuai aturan integritas data, sistem tidak membuat "
                "ulasan sintetis maupun skor sentimen palsu."
            ),
            "n_texts_received": 0,
            "positive": None,
            "negative": None,
            "neutral": None,
            "results": [],
            "synthetic_data_used": False,
            "target_categories": TARGET_SENTIMENT_CATEGORIES,
            "next_step": (
                "Unggah CSV/XLSX berisi kolom ulasan produk Bahasa Indonesia (mis. product_name, "
                "review_text, rating, review_date) untuk mengaktifkan pelatihan & evaluasi NLP."
            ),
            "checked_at_utc": now,
        }

    return {
        "module": "Sentiment Analysis (Indonesian Product Reviews)",
        "status": "pending_model",
        "display_label": "Data Ulasan Diterima — Model NLP Belum Dilatih",
        "reason": (
            f"Diterima {len(cleaned)} teks ulasan asli, tetapi belum ada model sentimen "
            "Bahasa Indonesia terlatih yang terpasang. Tidak ada skor palsu dikembalikan."
        ),
        "n_texts_received": len(cleaned),
        "positive": None,
        "negative": None,
        "neutral": None,
        "results": [],
        "synthetic_data_used": False,
        "target_categories": TARGET_SENTIMENT_CATEGORIES,
        "checked_at_utc": now,
    }


def run() -> dict:
    ensure_phase5_dirs()
    init_db()
    payload = analyze_sentiment(None)
    SENTIMENT_STATUS_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_sentiment_run(payload)
    print(f"[sentiment] Status: {payload['status']} | {payload['display_label']}")
    print(f"[sentiment] Saved -> {SENTIMENT_STATUS_JSON}")
    return payload


if __name__ == "__main__":
    run()
