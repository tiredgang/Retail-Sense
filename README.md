# RetailSense
**Pemantauan Dwell Time Pengunjung dan Sentimen Produk dalam Satu Dashboard**

Platform Smart Retail Analytics terpadu untuk peralatan outdoor dan ritel berbasis **Python 3.11** (Windows, CPU-first, 8 GB RAM), **Scikit-learn**, **mlxtend**, **YOLOv8n + ByteTrack**, **SQLite**, dan **Streamlit (Bento Glassmorphism)**.

---

## 1. Instalasi Environment (Windows PowerShell)

```powershell
cd C:\Users\LENOVO\Desktop\RetailSense
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Catatan:** `sqlite3` sudah tersedia sebagai library bawaan Python. Gunakan `opencv-python-headless` saja (hindari instalasi ganda `opencv-python` + `opencv-python-headless`). Paket `av` (PyAV) digunakan untuk transcoding output video teranotasi ke H.264 (`yuv420p`, `+faststart`) agar dapat diputar di browser.

---

## 2. Cara Menjalankan Pipeline & Dashboard

### Menjalankan Dashboard Streamlit
```powershell
cd C:\Users\LENOVO\Desktop\RetailSense
.\.venv\Scripts\streamlit.exe run app.py
```

### Menjalankan Ulang Pipeline Phase 4 (Preprocessing + Core ML)
```powershell
.\.venv\Scripts\python.exe -m src.run_phase4
```
Menjalankan:
- Perbaikan column-shift `perlengkapan laut`, recovery `Harga Asli`, dan recovery keyword URL `extParam` → `data/processed/`
- Association Rule Mining (`Apriori` & `FP-Growth`, mode *attribute co-occurrence, bukan customer checkout basket*)
- 4-Class Product Domain Classification (`Logistic Regression` vs `Random Forest` + uji sensitivitas SEO)
- Product Price Regression `log1p(Harga)` (`Ridge` vs `Random Forest`)

### Menjalankan Pipeline Phase 5 (SQLite + Sentiment State + RSS + Computer Vision)
```powershell
.\.venv\Scripts\python.exe -m src.run_phase5
```
Menjalankan:
- Inisialisasi & seeding `retailsense.db` (`sqlite3`)
- Pengecekan interface sentimen (`Unavailable-Data State` karena belum ada data ulasan asli)
- Koleksi RSS publik patuh `robots.txt` & rate limit → `data/external/brand_rss_items.csv`
- Deteksi & tracking pengunjung `YOLOv8n` + `ByteTrack` + dwell time berbasis timestamp/FPS pada `data/videos/*.mp4`

---

## 3. Daftar Output Utama

| Lokasi | Isi / Artefak |
| --- | --- |
| `data/raw/google_drive_dataset/` | Dataset mentah primer `dataset_bersih_tokped.xlsx` (read-only) |
| `data/processed/` | `tokped_cleaned.csv`, `repair_audit.csv`, `repair_mapping_log.json` |
| `data/external/` | `brand_rss_items.csv` (RSS publik terpisah dari dataset Drive) |
| `data/exports/vision/` | Video teranotasi H.264 (`*_tracked.mp4`) |
| `models/classification/` | `logistic_regression_domain.joblib`, `random_forest_domain.joblib` |
| `models/regression/` | `ridge_price.joblib`, `random_forest_price.joblib` |
| `models/vision/` | `yolov8n.pt` |
| `reports/` | Metrik JSON/CSV Phase 4 & 5, grafik PNG, `data_mapping.md` |
| `retailsense.db` | Basis data SQLite terstruktur (11 tabel dengan `data_layer` traceability) |
