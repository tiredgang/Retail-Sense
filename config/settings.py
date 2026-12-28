"""Central configuration and reproducible constants for RetailSense."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories (raw data is strictly read-only)
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATASET_DIR = DATA_DIR / "raw" / "google_drive_dataset"
RAW_MASTER_FILE = RAW_DATASET_DIR / "dataset_bersih_tokped.xlsx"
RAW_EMBEDDING_FILE = RAW_DATASET_DIR / "embedding_tokped.npy"
VIDEOS_DIR = DATA_DIR / "videos"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORTS_DIR = DATA_DIR / "exports"

# Processed data artifacts
CLEANED_DATA_CSV = PROCESSED_DIR / "tokped_cleaned.csv"
REPAIR_LOG_JSON = PROCESSED_DIR / "repair_mapping_log.json"
REPAIR_AUDIT_CSV = PROCESSED_DIR / "repair_audit.csv"

# Model and report artifact directories
MODELS_DIR = PROJECT_ROOT / "models"
CLS_MODEL_DIR = MODELS_DIR / "classification"
REG_MODEL_DIR = MODELS_DIR / "regression"
VISION_MODEL_DIR = MODELS_DIR / "vision"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

# Reproducibility constants
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Explicit academic scope label for Association Rule Mining (Option B)
ASSOCIATION_MODE_LABEL = "attribute co-occurrence, bukan customer checkout basket"

# Keyword -> (domain_group, kategori_clean, sub_kategori_clean)
KEYWORD_TAXONOMY = {
    "perlengkapan hiking": ("Camping & Hiking", "Outdoor & Gunung", "Hiking"),
    "perlengkapan berkemah": ("Camping & Hiking", "Outdoor & Gunung", "Berkemah"),
    "perlengkapan laut": ("Perlengkapan Laut", "Wisata Bahari", "Perlengkapan Laut"),
    "perlengkapan wisata": ("Perlengkapan Wisata", "Pariwisata & Travel", "Perlengkapan Wisata"),
    "perlengkapan kebun binatang": ("Kebun Binatang", "Rekreasi & Satwa", "Kebun Binatang"),
    "lensa tele kamera": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Cagar alam"),
    "rompi lapangan": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Cagar alam"),
    "kaos relawan lingkungan": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Cagar alam"),
    "tumbler stainless": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Perubahan iklim"),
    "tas belanja kain": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Perubahan iklim"),
    "sedotan stainless": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Perubahan iklim"),
    "alat ukur kualitas udara": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Perubahan iklim"),
    "tempat sampah pilah": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Pelestarian lingkungan"),
    "komposter": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Pelestarian lingkungan"),
    "pupuk kompos": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Pelestarian lingkungan"),
    "bibit pohon": ("Konservasi & Lingkungan", "Konservasi dan Lingkungan", "Pelestarian lingkungan"),
}

# Classification target domains (exclude Kebun Binatang n=3)
EXCLUDED_CLASSIFICATION_DOMAINS = ["Kebun Binatang"]


def ensure_output_dirs() -> None:
    """Create writable artifact directories without modifying raw data."""
    for directory in (
        PROCESSED_DIR,
        EXPORTS_DIR,
        CLS_MODEL_DIR,
        REG_MODEL_DIR,
        VISION_MODEL_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
