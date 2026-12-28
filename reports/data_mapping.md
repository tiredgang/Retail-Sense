# RetailSense — Data Source & Processing Mapping (`reports/data_mapping.md`)

> **Updated:** 2026-12-26  
> **Scope:** Complete traceability mapping between primary Google Drive dataset, local retail CCTV footage, external RSS brand monitoring data, and supporting/excluded files across Phase 4 & Phase 5.

| File | Format | Module | Processing Status |
| --- | --- | --- | --- |
| `data/raw/google_drive_dataset/dataset_bersih_tokped.xlsx` *(Drive ID: `1Q6aUGcAAAQHjUd0EzQgL69zrfQYIeMgw`, 351 rows × 13 cols)* | `.xlsx` | Machine Learning (Preprocessing → Association, Classification, Regression) | **Completed — Phase 4** (Primary raw source preserved read-only; restored as primary proof of source) |
| `data/processed/tokped_cleaned.csv` *(351 rows × 19 cols)* | `.csv` | Machine Learning (Association, Classification, Regression) | **Completed — Phase 4** (`60` shifted `perlengkapan laut` rows repaired, `17` prices recovered from `Harga Asli` → `n=266`, `241` keywords recovered from URL `extParam` → `351/351`) |
| `data/videos/footage_cctv_retail_1Q3.mp4` *(848×480, 13.048 FPS, 110.82 s)* | `.mp4` | Computer Vision (`YOLOv8n` + `ByteTrack` + Dwell Time) | **Completed — Phase 5** (`107` unique visitors, avg `8.63 s`, longest `68.52 s`) |
| `data/videos/E43A inside the Retail store in USA #2.mp4` *(1280×720, 30.0 FPS, 60.43 s)* | `.mp4` | Computer Vision (`YOLOv8n` + `ByteTrack` + Dwell Time) | **Completed — Phase 5** (`34` unique visitors, avg `5.96 s`, longest `42.80 s`; same retail scene as `1xe` at 720p) |
| `data/videos/footage_cctv_retail_1xe.mp4` *(1920×1080, 30.0 FPS, 60.33 s)* | `.mp4` | Computer Vision (`YOLOv8n` + `ByteTrack` + Dwell Time) | **Completed — Phase 5** (`34` unique visitors, avg `5.93 s`, longest `42.67 s`; same retail scene as `E43A` at 1080p) |
| `data/external/brand_rss_items.csv` *(6 public Indonesian RSS feeds)* | `.csv` | Brand Monitoring (`feedparser`, `robots.txt` checked) | **Completed — Phase 5** (`385` unique items by `link`, `24` relevant; stored separately from Drive dataset) |
| *(No review text dataset available)* | — | Sentiment Analysis (`src/sentiment/analyzer.py`) | **Unavailable-Data State — Phase 5** (`synthetic_data_used: false`; ready interface `analyze_sentiment(texts)`) |
| `embedding_tokped.npy` *(Drive ID: `1WfnL9MOou30Lcqgysga63s7HuWj5ssqy`, `(351, 384)` float32)* | `.npy` | Reference / Excluded from ML | **Reference / Excluded** (built from uncleaned `knowledge_doc` prior to column-shift repair; excluded to prevent noise & leakage) |
| `knowledge_doc` *(column inside raw `dataset_bersih_tokped.xlsx`)* | `text col` | Reference / Excluded from ML | **Reference / Excluded** (contains `"Tidak diketahui"` & target strings; excluded to prevent target leakage) |
| `result_tokped.xlsx`, `result_tokped1.xlsx`, `result_tokped_kebun_binatang.xlsx`, `result_tokped_konservasi dan lingkungan.xlsx`, `result_tokped_perlengkapan_laut.xlsx`, `result_tokped_Rizqal_Al_Fauzan.xlsx` | `.xlsx` | Raw per-keyword source scrapes (already merged into `dataset_bersih_tokped.xlsx`) | **Reference / Excluded** (audited in `DATASET_REPORT.md`; not re-downloaded per user instruction) |
| `data/raw/google_drive_dataset/dataset_excel.xlsx/result_1.xlsx` *(pre-existing local copy, 26,917 B)* | `.xlsx` | Reference (local copy matching `konservasi dan lingkungan` size) | **Reference / Excluded** (not used directly; preserved untouched) |
| `master_scrap.py`, `masterscrap_tokped.py`, `masterscrap_tokped_Gunung.py`, `mastercrap_tokped_wisata.py`, `masterscrap_tokped_kebun_binatang.py`, `masterscrap_tokped_laut.py` | `.py` | Reference Tokopedia scraping scripts | **Reference / Excluded** (documented provenance in `DATASET_REPORT.md`; not re-downloaded) |
| `retailsense.db` *(SQLite, 11 tables)* | `.db` | Persistent Application Storage (`raw`, `processed`, `model_output`, `external_rss` layers) | **Active — Phase 5** (read-only seeded Phase 4 + Phase 5 CV, Sentiment, RSS records) |
