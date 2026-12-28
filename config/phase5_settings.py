"""Phase 5 configuration — Vision, Sentiment, RSS Brand Monitoring, and SQLite.

Kept separate from `config/settings.py` so Phase 4 configuration remains untouched.
"""

from pathlib import Path

from config.settings import DATA_DIR, EXPORTS_DIR, PROJECT_ROOT, REPORTS_DIR, VIDEOS_DIR, VISION_MODEL_DIR

# SQLite database at project root (built-in sqlite3)
DB_PATH = PROJECT_ROOT / "retailsense.db"

# Separate external data folder for compliant RSS brand monitoring (never mixed into data/raw/)
EXTERNAL_DATA_DIR = DATA_DIR / "external"
RSS_ITEMS_CSV = EXTERNAL_DATA_DIR / "brand_rss_items.csv"
RSS_SUMMARY_JSON = REPORTS_DIR / "brand_monitoring_summary.json"

# Vision outputs
VISION_EXPORT_DIR = EXPORTS_DIR / "vision"
VISION_MODEL_WEIGHTS = VISION_MODEL_DIR / "yolov8n.pt"
VISION_SUMMARY_JSON = REPORTS_DIR / "vision_all_sessions.json"

# Sentiment output
SENTIMENT_STATUS_JSON = REPORTS_DIR / "sentiment_status.json"

# Default ROI (full frame). Override with:
#   {"type": "rect", "coords": [0.1, 0.2, 0.9, 0.95], "normalized": True}
#   {"type": "polygon", "points": [[0.1,0.2],[0.9,0.2],[0.9,0.95],[0.1,0.95]], "normalized": True}
DEFAULT_ROI_CONFIG = {"type": "full", "name": "Full Frame"}

# CPU-first tracking defaults for Windows 8 GB RAM
DEFAULT_TRACKER_CONFIG = {
    "model_name": "yolov8n.pt",
    "tracker_yaml": "bytetrack.yaml",
    "imgsz": 640,
    "conf": 0.35,
    "iou": 0.50,
    "grace_period_sec": 2.0,
    "min_hits": 2,
    "max_preview_width": 854,
}

# Target videos & CPU-friendly frame stride (preserving exact frame_idx / fps timestamps)
VIDEO_JOB_CONFIGS = [
    {"filename": "footage_cctv_retail_1Q3.mp4", "frame_stride": 1},
    {"filename": "E43A inside the Retail store in USA #2.mp4", "frame_stride": 2},
    {"filename": "footage_cctv_retail_1xe.mp4", "frame_stride": 2},
]

# Public Indonesian RSS feeds (checked against robots.txt before fetching)
RSS_FEEDS = [
    {"source": "ANTARA News - Terkini", "url": "https://www.antaranews.com/rss/terkini.xml"},
    {"source": "ANTARA News - Ekonomi & Bisnis", "url": "https://www.antaranews.com/rss/ekonomi-bisnis.xml"},
    {"source": "ANTARA News - Lifestyle", "url": "https://www.antaranews.com/rss/lifestyle.xml"},
    {"source": "CNBC Indonesia - News", "url": "https://www.cnbcindonesia.com/news/rss"},
    {"source": "CNN Indonesia - Ekonomi", "url": "https://www.cnnindonesia.com/ekonomi/rss"},
    {"source": "CNN Indonesia - Gaya Hidup", "url": "https://www.cnnindonesia.com/gaya-hidup/rss"},
]

BRAND_RELEVANCE_KEYWORDS = [
    "tokopedia", "outdoor", "hiking", "camping", "berkemah", "pendaki", "gunung",
    "tenda", "ransel", "jaket", "sepatu", "sleeping bag", "ritel", "retail",
    "e-commerce", "marketplace", "wisata", "pariwisata", "konservasi", "lingkungan",
    "laut", "menyelam", "snorkeling", "pancing",
]

RSS_RATE_LIMIT_SEC = 2.0
RSS_TIMEOUT_SEC = 15
RSS_USER_AGENT = "RetailSenseAcademicMonitor/1.0 (UAS Machine Learning; polite RSS reader)"

TARGET_SENTIMENT_CATEGORIES = [
    "Hiking backpacks",
    "Hiking shoes",
    "Camping tents",
    "Sleeping bags",
    "Hiking jackets",
    "Outdoor accessories",
]


def ensure_phase5_dirs() -> None:
    for d in (EXTERNAL_DATA_DIR, VISION_EXPORT_DIR, VISION_MODEL_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
