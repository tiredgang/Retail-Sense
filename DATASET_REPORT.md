# DATASET_REPORT.md — RetailSense Complete Dataset & Video Audit

> **Audit Date:** 2026-12-25  
> **Primary Source:** Google Drive Folder `tokopedia` (`https://drive.google.com/drive/folders/16s_a-XGxhyO17UJEnxCof-kto9RsOwuP?usp=drive_link`)  
> **Owner (Drive Metadata):** `sabillatriandini2@gmail.com`  
> **Local Raw Paths:** `data/raw/google_drive_dataset/` and `data/videos/`  
> **Audit Status:** **COMPLETE — All 17 Remote Files Downloaded & Verified (Read-Only Raw Preservation)**  
> **Data Integrity Notice:** All original raw files are untouched. Zero synthetic data, fake transactions, or fake reviews have been created.

---

## 1. Executive Summary

Direct Google Drive access succeeded via the authenticated `gdrive` plugin. All **17 files** from the Drive folder were downloaded locally:
- **7 Excel spreadsheets (`.xlsx`)** → **351 unique product listings** in `dataset_bersih_tokped.xlsx` (plus 2 local duplicate copies already present in the folder).
- **1 NumPy embedding matrix (`embedding_tokped.npy`)** → `(351, 384) float32`, zero NaN/Inf.
- **6 Python Tokopedia scraping scripts (`.py`)** → documenting how each raw file was collected.
- **3 distinct retail CCTV videos (`.mp4`)** → verified playable `h264`, distinct SHA-256 hashes, 60–111 s each.

**Critical audit findings:**
1. **No transaction/order IDs and no customer review texts** exist in any file. This directly constrains **Association Rule Mining** (no true customer basket data) and **Sentiment Analysis** (no review text).
2. **Column-shift scraping defect** affects **46–60 rows** from `result_tokped_perlengkapan_laut.xlsx` (propagated into `dataset_bersih_tokped.xlsx`), where discount strings (`"35%"`) occupy `Nama`, real product names occupy `Nama toko`, and promo badges (`"Hemat s.d  8% Pakai Bonus"`) occupy `Lokasi`.
3. **29.06% missing prices (`102/351`)** in `dataset_bersih_tokped.xlsx`, primarily from `perlengkapan hiking` (`55/59` missing) and `perlengkapan berkemah` (`48/60` missing in raw `Harga`). **`17`** of those are recoverable from `Harga Asli`, yielding **`266` verified numeric prices**.
4. **68.66% missing category labels (`241/351`)** in `Kategori`, `Sub kategori`, and `Kata kunci`, **but 100% (`351/351`) exact search keywords are recoverable** from URL `extParam=keyword=...` and raw source file provenance.
5. **All 3 retail CCTV videos are valid and ready** for CPU-first `YOLOv8` + `ByteTrack` dwell-time analytics.

---

## 2. File Inventory & Provenance

### A. Structured Data & Scripts (`data/raw/google_drive_dataset/`)

| Local File | Size (B) | SHA-256 (16) | Rows × Cols | Exact Dups | Notes / Source Keyword |
| --- | ---: | --- | :---: | ---: | --- |
| `dataset_bersih_tokped.xlsx` | 86,563 | `695fd2ef6fc37942` | 351 × 13 | 0 | Merged master table (`knowledge_doc` + 6 raw files) |
| `embedding_tokped.npy` | 539,264 | `69236226991a7408` | `(351, 384)` | — | `float32`, 0 NaN/Inf, row norm 2.22–4.03 (mean 3.00) |
| `result_tokped.xlsx` | 18,225 | `f7e39f880d5b1478` | 60 × 9 | 0 | `perlengkapan berkemah` (60/60 in master) |
| `result_tokped1.xlsx` | 16,039 | `4e90f913ab8e3588` | 60 × 8 | 0 | `perlengkapan wisata` (59/60 in master) |
| `result_tokped_kebun_binatang.xlsx` | 5,986 | `0d797c1d88694c6d` | 3 × 8 | 0 | `perlengkapan kebun binatang` (3/3 in master) |
| `result_tokped_konservasi dan lingkungan.xlsx` | 26,917 | `32d448b3c13d575e` | 110 × 11 | 0 | 11 conservation/environment keywords (110/110 in master) |
| `result_tokped_perlengkapan_laut.xlsx` | 17,977 | `66de66496f55a019` | 60 × 8 | 0 | `perlengkapan laut` (60/60 in master; **shifted cols!**) |
| `result_tokped_Rizqal_Al_Fauzan.xlsx` | 70,433 | `cd6205fd27afb1b6` | 300 × 8 | **240** | `perlengkapan hiking` (60 unique; 59/60 in master) |
| `file_excel_1.xlsx` *(pre-existing local)* | 26,917 | `32d448b3c13d575e` | 110 × 11 | 0 | Byte-identical copy of `konservasi dan lingkungan` |
| `file_excel_2.xlsx` *(pre-existing local)* | 70,433 | `cd6205fd27afb1b6` | 300 × 8 | 240 | Byte-identical copy of `Rizqal_Al_Fauzan` |
| `dataset_excel.xlsx` *(pre-existing local)* | — | — | — | — | Empty directory (preserved untouched) |

Reference scraping scripts (6 files, 87–142 lines each, Selenium + BeautifulSoup targeting Tokopedia search pages):
- `master_scrap.py` (87 lines) — Konservasi & Lingkungan (11 keywords)
- `masterscrap_tokped.py` (141 lines) — `perlengkapan berkemah`
- `masterscrap_tokped_Gunung.py` (142 lines) — `perlengkapan hiking`
- `mastercrap_tokped_wisata.py` (88 lines) — `perlengkapan wisata`
- `masterscrap_tokped_kebun_binatang.py` (90 lines) — `perlengkapan kebun binatang`
- `masterscrap_tokped_laut.py` (90 lines) — `perlengkapan laut`

### B. Retail CCTV Video Files (`data/videos/`)

Two remote files shared the exact name `footage cctv retail.mp4`; both were preserved under distinct local filenames using their Drive ID prefixes.

| Local File | Drive ID | Size (MB) | SHA-256 (16) | Resolution | FPS | Frames | Duration | Codec | Opened |
| --- | --- | ---: | --- | :---: | :---: | ---: | ---: | :---: | :---: |
| `footage_cctv_retail_1Q3.mp4` | `1Q3_Hcuy6W4-VXi7vrZIyNXN9LPGVD0eu` | 17.58 | `313ac9fa791ea63c` | 848 × 480 | 13.048 | 1,446 | 110.82 s (1.85 min) | `h264` | Yes |
| `E43A inside the Retail store in USA #2.mp4` | `1C_yRmOyS561HjS3uy8mD7cmXjUR7aOfX` | 10.47 | `f72653cb60007cad` | 1280 × 720 | 30.000 | 1,813 | 60.43 s (1.01 min) | `h264` | Yes |
| `footage_cctv_retail_1xe.mp4` | `1xeBEi3a1x00ogz7yovLvXoDFMAZIOZuA` | 25.63 | `c7f6e1e15ff1c4a9` | 1920 × 1080 | 30.000 | 1,810 | 60.33 s (1.01 min) | `h264` | Yes |

> **Hardware Note (Windows, 8 GB RAM, CPU-first):** `footage_cctv_retail_1Q3.mp4` (848×480, 13 FPS) is the lightest benchmark video for initial CPU tracking tests; `1920×1080` at 30 FPS should use resized inference (`imgsz=640`) and optional frame skipping (`stride=2` or `3`) while preserving true timestamp dwell calculation via `frame_index / fps`.

---

## 3. Master Dataset Schema & Quality Audit (`dataset_bersih_tokped.xlsx`, `n = 351`)

### A. Column-Level Missingness & Distribution

| Column | Dtype | Non-Null | Nulls | Null % | Unique | Summary / Observations |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Nama` | `str` | 351 | 0 | 0.00% | 307 | **46 rows contain `%` discount strings** (shifted `laut` bug!) |
| `Nama toko` | `str` | 351 | 0 | 0.00% | 303 | Contains real product titles for shifted `laut` rows; 30 shops have >1 item (max 9) |
| `Lokasi` | `str` | 351 | 0 | 0.00% | 62 | **35 rows contain `"Hemat s.d  8% Pakai Bonus"`** promo badge |
| `Harga` | `float64` | 249 | 102 | **29.06%** | 190 | Min Rp500 · Q25 Rp31.999 · Med Rp152.000 · Mean Rp243.641 · Q75 Rp261.052 · Max Rp6.475.000 · SD Rp583.853 |
| `Harga Asli` | `str` | 29 | 322 | **91.74%** | 26 | String (`"Rp111.351"`); **recovers 17 missing `Harga` values** |
| `Terjual` | `float64` | 287 | 64 | 18.23% | 50 | Min 1 · Q25 7 · Med 30 · Mean 1.878 · Q75 250 · Max 100.000 · SD 9.821 |
| `Rating` | `float64` | 272 | 79 | 22.51% | 13 | Min 3.6 · Q25 4.8 · Med 5.0 · Mean 4.85 · Q75 5.0 · Max 5.0 (137/272 = 5.0 → skewed!) |
| `Gambar` | `str` | 351 | 0 | 0.00% | 205 | All 110 `konservasi` rows use a generic SVG placeholder |
| `Link` | `str` | 351 | 0 | 0.00% | **351** | **Unique primary key**; embeds exact `keyword=` inside `extParam` |
| `Kategori` | `str` | 110 | 241 | **68.66%** | 1 | Only `"Konservasi dan Lingkungan"` populated |
| `Sub kategori` | `str` | 110 | 241 | **68.66%** | 3 | Only conservation rows populated |
| `Kata kunci` | `str` | 110 | 241 | **68.66%** | 11 | Recoverable to **100% (351/351)** from `Link` URL `extParam` |
| `knowledge_doc` | `str` | 351 | 0 | 0.00% | 351 | Pre-built text summary containing `"Tidak diketahui"` for 241 rows; **exclude from ML to prevent leakage** |

### B. Complete Recovered Keyword Distribution (from URL `extParam`, `n = 351`)

| Domain Group | Keyword | Count |
| --- | --- | ---: |
| **Camping & Hiking** (`119`) | `perlengkapan berkemah` | 60 |
| | `perlengkapan hiking` | 59 |
| **Konservasi & Lingkungan** (`110`) | 11 keywords × 10 each (`lensa tele kamera`, `rompi lapangan`, `kaos relawan lingkungan`, `tumbler stainless`, `tas belanja kain`, `sedotan stainless`, `alat ukur kualitas udara`, `tempat sampah pilah`, `komposter`, `pupuk kompos`, `bibit pohon`) | 110 |
| **Perlengkapan Laut** (`60`) | `perlengkapan laut` | 60 |
| **Perlengkapan Wisata** (`59`) | `perlengkapan wisata` | 59 |
| **Kebun Binatang** (`3`) | `perlengkapan kebun binatang` | 3 |
| **Total** | **16 unique keywords** | **351** |

### C. Complete-Case Counts for Numeric Modeling
- `Harga` non-null (raw): **249** | after recovering 17 from `Harga Asli`: **266**
- `Harga` & `Terjual` non-null (raw): **185** (increases after `Harga Asli` recovery)
- `Harga`, `Terjual`, & `Rating` all non-null (raw): **170**

### D. Missing / Unavailable Data Elements
- **No `transaction_id` / `order_id` / `customer_id` / checkout baskets** (independent search-result listings only).
- **No customer review text (`ulasan`/`review`) or review timestamps (`review_date`)**.
- **Domain scope mismatch note:** The Drive dataset covers **5 broader eco-tourism/outdoor domains** (`camping/hiking` = 119, `konservasi & lingkungan` = 110, `laut` = 60, `wisata` = 59, `kebun binatang` = 3), not solely the 6 hiking subcategories listed in the Sentiment section.
- **`embedding_tokped.npy`** was generated from the uncleaned `knowledge_doc` (baking in `"Tidak diketahui"` and shifted `laut` titles); clean `TF-IDF` / recomputed features from repaired `Nama` are preferred for leakage-free ML.

---

## 4. ML, CV & AI Module Suitability Matrix

| Module | Mandatory (UAS) | Status | Assessment & Recommended Design |
| --- | :---: | :---: | --- |
| **Association Rule Mining** (`Apriori` / `FP-Growth`) | **Yes (10%)** | **Constrained (No Transaction IDs)** | **No real checkout/order basket exists.** Do NOT fabricate customer transactions. Two honest paths require user validation: **(A)** supply an external real transaction/basket dataset, OR **(B)** run transparent **Product-Attribute Co-occurrence Mining** on the 351 real Tokopedia listings (discretized `Domain`, `Price Tier`, `Sales Tier`, `Rating Tier`, `Region`, `Product Keyword Tokens`) and explicitly document it is *not* customer co-purchase mining. |
| **Classification** (`≥2 models`) | **Yes (15%)** | **Ready** | **Primary task:** 4-class **Product Domain Classification** (`Camping & Hiking`=119, `Konservasi & Lingkungan`=110, `Perlengkapan Laut`=60, `Perlengkapan Wisata`=59; `n=348`, excluding `kebun binatang` `n=3` with explicit note). Input: repaired `Nama` text (`TF-IDF`, strictly excluding `Link`, `Kategori`, `Sub kategori`, `Kata kunci`, `knowledge_doc` to prevent leakage!). Compare `Logistic Regression` (baseline) vs `Random Forest Classifier` (plus `LinearSVC` optional). **Secondary optional task:** High-Sales Popularity (`Terjual >= median`, `n=287`). |
| **Regression / Estimation** (`≥2 models`) | **Yes (10%)** | **Ready (with bias note)** | **Primary task:** **Product Price Estimation** (`log1p(Harga)`, reported in both log and IDR scale) on `n=266` verified-price listings (`249` + `17` recovered from `Harga Asli`). Predictors: repaired `Nama` (`TF-IDF` + `TruncatedSVD`), recovered domain, `Terjual` (`log1p`), `Rating`, `Lokasi` region. Compare `Ridge/Linear Regression` (baseline) vs `Random Forest Regressor`. **Key caveat to discuss in Bab 4:** `perlengkapan hiking` is heavily underrepresented (`4/59` priced), introducing domain bias. |
| **Computer Vision & Dwell Time** (`YOLOv8` + `ByteTrack`) | Additional AI | **Ready** | **3 real, distinct retail CCTV `.mp4` videos** ready for CPU-first detection, tracking, ROI dwell time, unique counts, entry/exit logging, and timeline analytics. |
| **Indonesian Sentiment Analysis** | Additional AI | **Blocked (No Reviews)** | Zero review texts in any Drive file. Dashboard must show an explicit unavailable-data state unless real review data is supplied or collected compliantly from permitted public sources. |
| **Web Scraping & Brand Monitoring** | Additional AI | **Ready to Build** | Modular compliant collectors (public news RSS via `feedparser` / permitted public sources with `robots.txt` + rate limits; no CAPTCHA/anti-bot bypass). Store separately from `data/raw/google_drive_dataset/`. |

---

## 5. Summary of Required Preprocessing (in `data/processed/`, Never Modifying Raw)

1. Load `dataset_bersih_tokped.xlsx` (read-only) with `Link` as unique key.
2. **Repair shifted `perlengkapan laut` rows** (`Nama` matches `^\d+%$` or `Lokasi` contains promo badge): move actual product title from `Nama toko` → `Nama_clean`, mark shifted `Nama toko` / `Lokasi` as `None` (unknown) with an explicit `is_shifted_repaired` flag.
3. **Recover `Harga_clean`:** parse numeric `Harga`, backfill from parsed `Harga Asli` where `Harga` is null (+17 rows → `n=266`). Flag `price_source` (`discounted` vs `original_recovered` vs `missing`).
4. **Recover `keyword_clean` & `domain_group`:** extract `keyword=` from `Link`'s URL `extParam` (`351/351` = 100% coverage).
5. **Log & preserve** missingness flags for `Terjual` (64 nulls) and `Rating` (79 nulls); normalize `Lokasi` city/province into regions.
6. **Prevent leakage:** never pass `knowledge_doc`, `Link`, `Kata kunci`, `Kategori`, or `Sub kategori` into domain classification; never pass `Harga`/`Harga Asli`/`knowledge_doc` into price regression.
7. Fit all imputers, scalers, encoders, and `TF-IDF` / `SVD` transformers **strictly on training splits** (`random_state=42`).
