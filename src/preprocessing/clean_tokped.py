"""Reproducible preprocessing and column-shift repair pipeline for Tokopedia data.

Reads the immutable raw master dataset (`data/raw/google_drive_dataset/dataset_bersih_tokped.xlsx`),
repairs shifted `perlengkapan laut` columns (both +1 and +2 shift patterns), recovers
numeric prices from `Harga Asli` where `Harga` is null, recovers exact search keywords
and taxonomy from URL `extParam`, normalizes Indonesian regions, and writes:
  - data/processed/tokped_cleaned.csv
  - data/processed/repair_mapping_log.json
  - data/processed/repair_audit.csv
"""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    CLEANED_DATA_CSV,
    KEYWORD_TAXONOMY,
    RAW_MASTER_FILE,
    REPAIR_AUDIT_CSV,
    REPAIR_LOG_JSON,
    ensure_output_dirs,
)
from src.data.loader import load_raw_tokped

PERCENT_RE = re.compile(r"^\d{1,3}%$")
PROMO_RE = re.compile(r"(bisa\s*cod|hemat\s*s\.?d|pakai\s*bonus|cashback|bebas\s*ongkir|diskon)", re.IGNORECASE)
PRICE_DIGITS_RE = re.compile(r"[^\d]")


def parse_idr_price(val: object) -> float:
    """Parse IDR currency strings such as 'Rp111.351' into numeric float."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        num = float(val)
        return num if num > 0 else np.nan
    digits = PRICE_DIGITS_RE.sub("", str(val))
    if not digits:
        return np.nan
    num = float(digits)
    return num if num > 0 else np.nan


def extract_keyword_from_url(url: object) -> Optional[str]:
    """Extract search keyword embedded in Tokopedia URL `extParam`."""
    if pd.isna(url):
        return None
    parsed = urllib.parse.urlparse(str(url))
    query = urllib.parse.parse_qs(parsed.query)
    ext_param = query.get("extParam", [""])[0]
    unquoted = urllib.parse.unquote(ext_param)
    match = re.search(r"keyword=([^&]+)", unquoted)
    if not match:
        return None
    kw = urllib.parse.unquote_plus(match.group(1)).strip().lower()
    return kw if kw else None


def is_promo_badge(val: object) -> bool:
    if pd.isna(val):
        return False
    return bool(PROMO_RE.search(str(val).strip()))


def normalize_region(lokasi: object) -> str:
    """Map Indonesian city/regency strings into coarse geographic regions."""
    if pd.isna(lokasi) or not str(lokasi).strip():
        return "Tidak Diketahui"
    loc = str(lokasi).strip().lower()

    if any(
        k in loc
        for k in [
            "jakarta",
            "tangerang",
            "bogor",
            "depok",
            "bekasi",
        ]
    ):
        return "Jabodetabek"
    if any(
        k in loc
        for k in [
            "bandung",
            "cimahi",
            "tasikmalaya",
            "cirebon",
            "sukabumi",
            "karawang",
            "garut",
            "subang",
            "sumedang",
            "purwakarta",
            "cianjur",
            "kuningan",
            "majalengka",
            "indramayu",
            "ciamis",
            "banjar",
            "pangandaran",
            "jawa barat",
        ]
    ):
        return "Jawa Barat"
    if any(
        k in loc
        for k in [
            "semarang",
            "surakarta",
            "solo",
            "yogyakarta",
            "jogja",
            "sleman",
            "bantul",
            "gunungkidul",
            "kulon progo",
            "magelang",
            "kebumen",
            "purwokerto",
            "banyumas",
            "tegal",
            "pekalongan",
            "kudus",
            "klaten",
            "boyolali",
            "sukoharjo",
            "karanganyar",
            "cilacap",
            "brebes",
            "pemalang",
            "salatiga",
            "wonogiri",
            "wonosobo",
            "temanggung",
            "kendal",
            "demak",
            "jepara",
            "pati",
            "rembang",
            "blora",
            "grobogan",
            "sragen",
            "banjarnegara",
            "purbalingga",
            "purworejo",
            "batang",
            "jawa tengah",
        ]
    ):
        return "Jawa Tengah & DIY"
    if any(
        k in loc
        for k in [
            "surabaya",
            "malang",
            "sidoarjo",
            "gresik",
            "kediri",
            "blitar",
            "mojokerto",
            "pasuruan",
            "probolinggo",
            "banyuwangi",
            "jember",
            "lumajang",
            "jombang",
            "tulungagung",
            "nganjuk",
            "madiun",
            "ponorogo",
            "pacitan",
            "trenggalek",
            "tuban",
            "lamongan",
            "bojonegoro",
            "ngawi",
            "magetan",
            "bondowoso",
            "situbondo",
            "batu",
            "bangkalan",
            "sampang",
            "pamekasan",
            "sumenep",
            "jawa timur",
        ]
    ):
        return "Jawa Timur"
    if any(k in loc for k in ["serang", "cilegon", "banten", "lebak", "pandeglang"]):
        return "Banten (Non-Jabodetabek)"
    if any(
        k in loc
        for k in [
            "bali",
            "denpasar",
            "badung",
            "gianyar",
            "buleleng",
            "tabanan",
            "klungkung",
            "lombok",
            "mataram",
            "ntb",
            "ntt",
            "kupang",
        ]
    ):
        return "Bali & Nusa Tenggara"
    return "Luar Jawa & Lainnya"


def repair_and_clean(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Apply deterministic, auditable repairs without mutating `df_raw`."""
    df = df_raw.copy()
    audit_records: list[dict] = []

    shift2_count = 0
    shift1_count = 0
    promo_lokasi_cleared = 0
    price_recovered_count = 0
    kw_from_url_count = 0
    kw_from_existing_count = 0
    kw_missing_count = 0

    cleaned_rows: list[dict] = []

    for idx, row in df.iterrows():
        raw_nama = "" if pd.isna(row["Nama"]) else str(row["Nama"]).strip()
        raw_toko = "" if pd.isna(row["Nama toko"]) else str(row["Nama toko"]).strip()
        raw_lokasi = "" if pd.isna(row["Lokasi"]) else str(row["Lokasi"]).strip()
        raw_link = "" if pd.isna(row["Link"]) else str(row["Link"]).strip()
        raw_kw = None if pd.isna(row["Kata kunci"]) else str(row["Kata kunci"]).strip().lower()

        # 1. Column-shift repair (strictly deterministic rules)
        repair_rule = "none"
        discount_badge = None
        if PERCENT_RE.match(raw_nama):
            # Shift +2 pattern: discount % -> Nama, actual title -> Nama toko, promo/shop -> Lokasi
            repair_rule = "shift_plus_2_discount_in_nama"
            shift2_count += 1
            discount_badge = raw_nama
            nama_clean = raw_toko
            if is_promo_badge(raw_lokasi):
                toko_clean = None
            else:
                toko_clean = raw_lokasi if raw_lokasi else None
            lokasi_clean = None
            audit_records.append(
                {
                    "row_index": int(idx),
                    "link": raw_link,
                    "repair_rule": repair_rule,
                    "old_nama": raw_nama,
                    "new_nama": nama_clean[:120],
                    "old_toko": raw_toko[:120],
                    "new_toko": toko_clean or "",
                    "old_lokasi": raw_lokasi,
                    "new_lokasi": "",
                }
            )
        elif is_promo_badge(raw_toko):
            # Shift +1 pattern: actual title -> Nama, promo -> Nama toko, actual shop -> Lokasi
            repair_rule = "shift_plus_1_promo_in_toko"
            shift1_count += 1
            nama_clean = raw_nama
            toko_clean = raw_lokasi if raw_lokasi else None
            lokasi_clean = None
            audit_records.append(
                {
                    "row_index": int(idx),
                    "link": raw_link,
                    "repair_rule": repair_rule,
                    "old_nama": raw_nama[:120],
                    "new_nama": nama_clean[:120],
                    "old_toko": raw_toko,
                    "new_toko": toko_clean or "",
                    "old_lokasi": raw_lokasi,
                    "new_lokasi": "",
                }
            )
        else:
            nama_clean = raw_nama
            toko_clean = raw_toko if raw_toko else None
            if is_promo_badge(raw_lokasi):
                repair_rule = "clear_promo_in_lokasi"
                promo_lokasi_cleared += 1
                lokasi_clean = None
                audit_records.append(
                    {
                        "row_index": int(idx),
                        "link": raw_link,
                        "repair_rule": repair_rule,
                        "old_nama": raw_nama[:120],
                        "new_nama": nama_clean[:120],
                        "old_toko": raw_toko,
                        "new_toko": toko_clean or "",
                        "old_lokasi": raw_lokasi,
                        "new_lokasi": "",
                    }
                )
            else:
                lokasi_clean = raw_lokasi if raw_lokasi else None

        # 2. Price parsing & recovery from Harga Asli
        harga_parsed = parse_idr_price(row["Harga"])
        harga_asli_parsed = parse_idr_price(row["Harga Asli"])
        if not np.isnan(harga_parsed):
            harga_clean = harga_parsed
            price_source = "harga_primary"
        elif not np.isnan(harga_asli_parsed):
            harga_clean = harga_asli_parsed
            price_source = "harga_asli_recovered"
            price_recovered_count += 1
            audit_records.append(
                {
                    "row_index": int(idx),
                    "link": raw_link,
                    "repair_rule": "price_recovered_from_harga_asli",
                    "old_nama": "",
                    "new_nama": nama_clean[:120],
                    "old_toko": "",
                    "new_toko": "",
                    "old_lokasi": str(row["Harga"]),
                    "new_lokasi": f"{int(harga_clean)}",
                }
            )
        else:
            harga_clean = np.nan
            price_source = "missing"

        # 3. Keyword & taxonomy recovery from URL extParam
        url_kw = extract_keyword_from_url(raw_link)
        if raw_kw:
            keyword_clean = raw_kw
            keyword_source = "raw_column"
            kw_from_existing_count += 1
        elif url_kw:
            keyword_clean = url_kw
            keyword_source = "url_extparam_recovered"
            kw_from_url_count += 1
        else:
            keyword_clean = None
            keyword_source = "missing"
            kw_missing_count += 1

        if keyword_clean and keyword_clean in KEYWORD_TAXONOMY:
            domain_group, kategori_clean, sub_kategori_clean = KEYWORD_TAXONOMY[keyword_clean]
        else:
            domain_group = "Tidak Diketahui"
            kategori_clean = None if pd.isna(row["Kategori"]) else str(row["Kategori"]).strip()
            sub_kategori_clean = (
                None if pd.isna(row["Sub kategori"]) else str(row["Sub kategori"]).strip()
            )

        # 4. Numeric fields (preserve NaN honestly; impute inside ML CV folds)
        terjual_clean = np.nan if pd.isna(row["Terjual"]) else float(row["Terjual"])
        rating_clean = np.nan if pd.isna(row["Rating"]) else float(row["Rating"])

        region = normalize_region(lokasi_clean)

        cleaned_rows.append(
            {
                "row_index": int(idx),
                "link": raw_link,
                "nama_clean": nama_clean,
                "nama_toko_clean": toko_clean,
                "lokasi_clean": lokasi_clean,
                "region": region,
                "harga_clean": harga_clean,
                "harga_asli_numeric": harga_asli_parsed,
                "price_source": price_source,
                "discount_badge": discount_badge,
                "terjual_clean": terjual_clean,
                "rating_clean": rating_clean,
                "keyword_clean": keyword_clean,
                "keyword_source": keyword_source,
                "domain_group": domain_group,
                "kategori_clean": kategori_clean,
                "sub_kategori_clean": sub_kategori_clean,
                "repair_rule": repair_rule,
                "is_shifted_repaired": repair_rule != "none",
            }
        )

    cleaned_df = pd.DataFrame(cleaned_rows)
    audit_df = pd.DataFrame(audit_records)

    repair_log = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_source_file": str(RAW_MASTER_FILE),
        "raw_rows": int(len(df_raw)),
        "cleaned_rows": int(len(cleaned_df)),
        "unique_links": int(cleaned_df["link"].nunique()),
        "shift_repairs": {
            "shift_plus_2_discount_in_nama": int(shift2_count),
            "shift_plus_1_promo_in_toko": int(shift1_count),
            "promo_lokasi_cleared_only": int(promo_lokasi_cleared),
            "total_shifted_rows_repaired": int(cleaned_df["is_shifted_repaired"].sum()),
        },
        "price_recovery": {
            "harga_primary_non_null": int((cleaned_df["price_source"] == "harga_primary").sum()),
            "harga_asli_recovered": int(price_recovered_count),
            "total_verified_prices": int(cleaned_df["harga_clean"].notna().sum()),
            "still_missing_prices": int(cleaned_df["harga_clean"].isna().sum()),
        },
        "taxonomy_recovery": {
            "from_raw_column": int(kw_from_existing_count),
            "recovered_from_url_extparam": int(kw_from_url_count),
            "still_missing": int(kw_missing_count),
            "domain_counts": cleaned_df["domain_group"].value_counts().to_dict(),
            "keyword_counts": cleaned_df["keyword_clean"].value_counts().to_dict(),
        },
        "missing_counts_after_clean": {
            col: int(cleaned_df[col].isna().sum())
            for col in [
                "nama_clean",
                "nama_toko_clean",
                "lokasi_clean",
                "harga_clean",
                "terjual_clean",
                "rating_clean",
                "keyword_clean",
            ]
        },
        "region_counts": cleaned_df["region"].value_counts().to_dict(),
        "excluded_raw_columns_note": (
            "Column `knowledge_doc` and `embedding_tokped.npy` are intentionally NOT copied "
            "into `tokped_cleaned.csv` to prevent target leakage and pre-repair text noise."
        ),
        "price_coverage_by_keyword": (
            cleaned_df.groupby("keyword_clean")["harga_clean"]
            .agg(total="size", priced=lambda s: int(s.notna().sum()))
            .assign(missing=lambda d: d["total"] - d["priced"])
            .to_dict(orient="index")
        ),
    }

    return cleaned_df, repair_log, audit_df


def run() -> None:
    ensure_output_dirs()
    raw_df = load_raw_tokped()
    cleaned_df, repair_log, audit_df = repair_and_clean(raw_df)

    cleaned_df.to_csv(CLEANED_DATA_CSV, index=False, encoding="utf-8")
    audit_df.to_csv(REPAIR_AUDIT_CSV, index=False, encoding="utf-8")
    REPAIR_LOG_JSON.write_text(
        json.dumps(repair_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[clean_tokped] Saved {len(cleaned_df)} rows -> {CLEANED_DATA_CSV}")
    print(f"[clean_tokped] Repair audit ({len(audit_df)} events) -> {REPAIR_AUDIT_CSV}")
    print(f"[clean_tokped] Repair log -> {REPAIR_LOG_JSON}")
    print(
        "[clean_tokped] Shifted repaired:",
        repair_log["shift_repairs"]["total_shifted_rows_repaired"],
        "| Verified prices:",
        repair_log["price_recovery"]["total_verified_prices"],
        "| Recovered keywords:",
        repair_log["taxonomy_recovery"]["recovered_from_url_extparam"],
    )


if __name__ == "__main__":
    run()
