"""Product-Attribute Co-occurrence Mining using Apriori & FP-Growth (`mlxtend`).

IMPORTANT ACADEMIC SCOPE LABEL:
    "attribute co-occurrence, bukan customer checkout basket"

Because the Google Drive Tokopedia dataset contains independent product listings
without transaction_id / order_id / customer_id, this module does NOT fabricate
checkout baskets. Instead, each real Tokopedia listing (n=351) is represented as a
set of observed, discretized product attributes (domain, price tier, sales tier,
rating tier, normalized region, and high-frequency title attribute tokens).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from config.settings import (
    ASSOCIATION_MODE_LABEL,
    REPORTS_DIR,
    ensure_output_dirs,
)
from src.data.loader import load_cleaned_tokped

TOKEN_RE = re.compile(r"[a-zA-Z]{3,}")

INDONESIAN_STOPWORDS = {
    "dan", "atau", "yang", "untuk", "dengan", "dari", "pada", "ini", "itu", "the",
    "for", "with", "and", "set", "pcs", "pc", "new", "original", "ori", "promo",
    "murah", "terbaru", "premium", "berkualitas", "cod", "bisa", "gratis", "free",
    "warna", "ukuran", "size", "pria", "wanita", "anak", "dewasa", "bahan", "all",
    "non", "full", "box", "pack", "isi", "model", "tipe", "series", "varian",
    "alat", "peralatan", "perlengkapan", "aksesoris", "accessories", "berkemah",
    "hiking", "wisata", "laut", "gunung", "camping", "outdoor", "travel",
    "konservasi", "lingkungan", "kebun", "binatang", "bag", "danau", "sungai",
    "kolam", "air", "super", "plus", "mini", "besar", "kecil", "panjang", "pendek",
    "dalam", "luar", "dapat", "mudah", "bawa", "dibawa", "pakai", "jual", "ready",
    "stok", "stock", "toko", "best", "seller", "termurah", "lengkap", "multi",
    "multifungsi", "serbaguna", "tahan", "kuat", "ringan", "tebal", "halus",
    "anti", "daya", "tipe", "buat", "bagi", "keperluan", "kegiatan", "aktivitas",
    "ruangan", "area", "perairan", "kapal", "putri", "duyung", "pesta", "ulang",
    "tahun", "kue", "dekorasi", "balon", "makanan", "rumah", "dapur", "kamar",
    "baju", "kaos", "rompi", "tas", "lensa", "kamera", "tumbler", "sedotan",
    "kompos", "pupuk", "bibit", "pohon", "sampah", "pilah", "komposter",
    "belanja", "kain", "ukur", "kualitas", "udara", "tempat", "relawan",
    "lapangan", "tele", "pancing", "renang", "selam", "diving", "snorkeling",
    "mancing", "memancing", "kaki", "katak", "fins", "fin", "koper", "organizer",
    "mandi", "packing", "cubes", "penyimpanan", "kantong", "lipat", "portabel",
    "portable", "stainless", "steel", "ultra", "pro", "max", "hitam", "putih",
    "merah", "biru", "hijau", "kuning", "abu", "coklat", "pink", "ungu", "joran",
    "reel", "kail", "tali", "meja", "kursi", "tenda", "matras", "sleeping",
    "ransel", "sepatu", "jaket", "botol", "minum", "ramah", "plastik", "besi",
    "karet", "silikon", "aluminium", "alloy", "pluit", "senter", "headlamp",
    "kompas", "pisau", "flysheet", "hammock", "pole", "trekking", "tongkat",
    "pakaian", "pelampung", "safety", "life", "jacket", "buoy", "ring", "mask",
    "kacamata", "gelas", "mangkuk", "piring", "kompor", "gas", "lampu", "led",
    "baterai", "rechargeable", "waterproof", "panas", "dingin", "angin", "hujan",
    "serut", "selang", "wadah", "ember", "kotak", "pouch", "dompet", "sarung",
    "tangan", "topi", "masker", "kaus", "celana", "sandal", "bantal", "selimut",
}

# Meaningful product attribute tokens to consider ONLY if present in real titles >= min_df
CANDIDATE_ATTR_TOKENS = {
    "lipat": "Fitur=Lipat",
    "portable": "Fitur=Portabel",
    "portabel": "Fitur=Portabel",
    "waterproof": "Fitur=Waterproof",
    "stainless": "Material=Stainless",
    "plastik": "Material=Plastik",
    "silikon": "Material=Silikon",
    "aluminium": "Material=Aluminium",
    "kain": "Material=Kain",
    "tenda": "Produk=Tenda",
    "kursi": "Produk=Kursi/Meja",
    "meja": "Produk=Kursi/Meja",
    "tas": "Produk=Tas/Organizer",
    "organizer": "Produk=Tas/Organizer",
    "ransel": "Produk=Tas/Organizer",
    "koper": "Produk=Tas/Organizer",
    "pancing": "Produk=Pancing",
    "reel": "Produk=Pancing",
    "joran": "Produk=Pancing",
    "diving": "Produk=Selam/Renang",
    "snorkeling": "Produk=Selam/Renang",
    "renang": "Produk=Selam/Renang",
    "pelampung": "Produk=SafetyLaut",
    "tumbler": "Produk=Tumbler/Sedotan",
    "sedotan": "Produk=Tumbler/Sedotan",
    "lensa": "Produk=Kamera/Lensa",
    "kamera": "Produk=Kamera/Lensa",
    "kompos": "Produk=Kompos/Sampah",
    "komposter": "Produk=Kompos/Sampah",
    "sampah": "Produk=Kompos/Sampah",
    "bibit": "Produk=BibitPohon",
    "pohon": "Produk=BibitPohon",
    "mandi": "Produk=KeperluanMandi",
    "lampu": "Produk=Lampu/Senter",
    "senter": "Produk=Lampu/Senter",
    "official": "Toko=OfficialIndicator",
}


def discretize_price_tier(series: pd.Series) -> pd.Series:
    """Discretize observed prices into domain-readable IDR tiers."""
    def _bucket(v):
        if pd.isna(v):
            return None
        if v < 30_000:
            return "Harga=<30rb"
        if v < 100_000:
            return "Harga=30rb-100rb"
        if v < 250_000:
            return "Harga=100rb-250rb"
        return "Harga=>250rb"
    return series.apply(_bucket)


def discretize_sales_tier(series: pd.Series) -> pd.Series:
    """Discretize observed `Terjual` counts using actual data quartiles (7 / 30 / 250)."""
    valid = series.dropna()
    q25, q50, q75 = np.quantile(valid, [0.25, 0.50, 0.75])

    def _bucket(v):
        if pd.isna(v):
            return None
        if v <= q25:
            return f"Terjual=Rendah(<= {int(q25)})"
        if v <= q50:
            return f"Terjual=Sedang({int(q25)+1}-{int(q50)})"
        if v <= q75:
            return f"Terjual=Tinggi({int(q50)+1}-{int(q75)})"
        return f"Terjual=SangatTinggi(>{int(q75)})"

    return series.apply(_bucket)


def discretize_rating_tier(series: pd.Series) -> pd.Series:
    """Discretize observed `Rating` values reflecting actual skew toward 5.0."""
    def _bucket(v):
        if pd.isna(v):
            return None
        if v >= 5.0:
            return "Rating=5.0"
        if v >= 4.8:
            return "Rating=4.8-4.9"
        return "Rating=<4.8"
    return series.apply(_bucket)


def build_attribute_transactions(df: pd.DataFrame) -> tuple[list[list[str]], dict]:
    """Convert each real Tokopedia listing into a set of observed attribute items."""
    price_tiers = discretize_price_tier(df["harga_clean"])
    sales_tiers = discretize_sales_tier(df["terjual_clean"])
    rating_tiers = discretize_rating_tier(df["rating_clean"])

    # Count actual document frequency of candidate attribute tokens
    token_df = Counter()
    row_tokens: list[set[str]] = []
    for _, row in df.iterrows():
        nama = str(row["nama_clean"]).lower() if pd.notna(row["nama_clean"]) else ""
        toko = str(row["nama_toko_clean"]).lower() if pd.notna(row["nama_toko_clean"]) else ""
        found_items = set()
        for tok in TOKEN_RE.findall(nama):
            if tok in CANDIDATE_ATTR_TOKENS and CANDIDATE_ATTR_TOKENS[tok] != "Toko=OfficialIndicator":
                found_items.add(CANDIDATE_ATTR_TOKENS[tok])
        if "anti air" in nama:
            found_items.add("Fitur=Waterproof")
        if "official" in toko:
            found_items.add("Toko=OfficialIndicator")
        row_tokens.append(found_items)
        for item in found_items:
            token_df[item] += 1

    # Keep attribute tokens appearing in at least 15 real listings (>= ~4.3% support)
    kept_tokens = {k for k, c in token_df.items() if c >= 15}

    transactions: list[list[str]] = []
    for idx in range(len(df)):
        items: set[str] = set()
        domain = df.iloc[idx]["domain_group"]
        if pd.notna(domain) and domain != "Tidak Diketahui":
            items.add(f"Domain={domain}")
        if pd.notna(price_tiers.iloc[idx]):
            items.add(str(price_tiers.iloc[idx]))
        if pd.notna(sales_tiers.iloc[idx]):
            items.add(str(sales_tiers.iloc[idx]))
        if pd.notna(rating_tiers.iloc[idx]):
            items.add(str(rating_tiers.iloc[idx]))
        region = df.iloc[idx]["region"]
        if pd.notna(region) and region != "Tidak Diketahui":
            items.add(f"Wilayah={region}")
        for attr in row_tokens[idx]:
            if attr in kept_tokens:
                items.add(attr)
        transactions.append(sorted(items))

    stats = {
        "n_listings": int(len(transactions)),
        "avg_items_per_listing": round(float(np.mean([len(t) for t in transactions])), 2),
        "min_items": int(min(len(t) for t in transactions)),
        "max_items": int(max(len(t) for t in transactions)),
        "kept_title_attribute_tokens": {k: int(token_df[k]) for k in sorted(kept_tokens)},
        "missing_tiers_omitted_note": (
            "Missing Harga (85 rows), Terjual (64 rows), Rating (79 rows), and "
            "shifted/unknown Wilayah are omitted from itemsets so rules reflect only observed attributes."
        ),
    }
    return transactions, stats


def format_rules(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Format mlxtend rules into clean, auditable, labeled tables."""
    if rules_df.empty:
        return rules_df
    out = rules_df.copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
    out["consequents"] = out["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
    out["mining_scope"] = ASSOCIATION_MODE_LABEL
    out = out.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    cols = [
        "antecedents", "consequents", "support", "confidence", "lift",
        "leverage", "conviction", "mining_scope",
    ]
    return out[[c for c in cols if c in out.columns]]


def interpret_rule(row: pd.Series) -> str:
    return (
        f"Listing dengan atribut [{row['antecedents']}] memiliki peluang "
        f"{row['confidence']*100:.1f}% juga memiliki [{row['consequents']}] "
        f"(support {row['support']*100:.1f}%, lift {row['lift']:.2f}x dibanding acak). "
        "Catatan: ini adalah ko-kemunculan atribut listing, bukan basket transaksi pelanggan."
    )


def save_chart(rules_df: pd.DataFrame, out_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.patch.set_facecolor("#0d1321")

    for ax in axes:
        ax.set_facecolor("#141c2f")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    sc = axes[0].scatter(
        rules_df["support"],
        rules_df["confidence"],
        c=rules_df["lift"],
        cmap="cool",
        s=55,
        alpha=0.82,
        edgecolors="#0f172a",
        linewidths=0.4,
    )
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Lift", color="#e2e8f0")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(cbar.ax.get_yticklabels(), color="#cbd5e1")
    axes[0].set_title("Support vs Confidence (Warna = Lift)", color="#f8fafc", fontsize=11, pad=10)
    axes[0].set_xlabel("Support", color="#cbd5e1")
    axes[0].set_ylabel("Confidence", color="#cbd5e1")
    axes[0].grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

    top12 = rules_df.head(12).iloc[::-1]
    labels = [f"{a[:26]} → {c[:20]}" for a, c in zip(top12["antecedents"], top12["consequents"])]
    axes[1].barh(labels, top12["lift"], color="#38bdf8", edgecolor="#0ea5e9", alpha=0.9)
    axes[1].axvline(1.0, color="#f87171", linestyle="--", linewidth=1.2, label="Baseline Lift = 1.0")
    axes[1].set_title("Top 12 Aturan Berdasarkan Lift", color="#f8fafc", fontsize=11, pad=10)
    axes[1].set_xlabel("Lift", color="#cbd5e1")
    axes[1].tick_params(axis="y", labelsize=8)
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.2, color="#94a3b8")

    fig.suptitle(
        "RetailSense — Product-Attribute Co-occurrence Mining (FP-Growth / Apriori)\n"
        f"CATATAN METODOLOGIS: {ASSOCIATION_MODE_LABEL.upper()} (n=351 listing Tokopedia)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run(min_support: float = 0.05, min_confidence: float = 0.50, min_lift: float = 1.20) -> dict:
    ensure_output_dirs()
    df = load_cleaned_tokped()
    transactions, basket_stats = build_attribute_transactions(df)

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    basket_df = pd.DataFrame(te_array, columns=te.columns_)

    # Apriori
    t0 = time.perf_counter()
    freq_apriori = apriori(basket_df, min_support=min_support, use_colnames=True)
    apriori_ms = (time.perf_counter() - t0) * 1000
    rules_ap = association_rules(freq_apriori, metric="confidence", min_threshold=min_confidence)
    rules_ap = rules_ap[rules_ap["lift"] >= min_lift]
    rules_ap_fmt = format_rules(rules_ap)

    # FP-Growth
    t0 = time.perf_counter()
    freq_fp = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
    fp_ms = (time.perf_counter() - t0) * 1000
    rules_fp = association_rules(freq_fp, metric="confidence", min_threshold=min_confidence)
    rules_fp = rules_fp[rules_fp["lift"] >= min_lift]
    rules_fp_fmt = format_rules(rules_fp)

    ap_out = REPORTS_DIR / "association_rules_apriori.csv"
    fp_out = REPORTS_DIR / "association_rules_fpgrowth.csv"
    rules_ap_fmt.to_csv(ap_out, index=False, encoding="utf-8")
    rules_fp_fmt.to_csv(fp_out, index=False, encoding="utf-8")

    # Save top-10 readable interpretations
    top_rules_summary = []
    for _, r in rules_fp_fmt.head(10).iterrows():
        top_rules_summary.append(
            {
                "antecedents": r["antecedents"],
                "consequents": r["consequents"],
                "support": round(float(r["support"]), 4),
                "confidence": round(float(r["confidence"]), 4),
                "lift": round(float(r["lift"]), 4),
                "interpretation_id": interpret_rule(r),
            }
        )

    fig_path = REPORTS_DIR / "fig_association_rules.png"
    if not rules_fp_fmt.empty:
        save_chart(rules_fp_fmt, fig_path)

    metrics = {
        "module": "Association Rule Mining",
        "option": "Option B",
        "mining_scope_label": ASSOCIATION_MODE_LABEL,
        "warning": (
            "Dataset tidak memiliki transaction_id/order_id/customer_id. "
            "Hasil ini merepresentasikan ko-kemunculan atribut produk pada 351 listing Tokopedia "
            "(attribute co-occurrence, bukan customer checkout basket). Tidak ada transaksi yang dikarang."
        ),
        "parameters": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "unique_items": int(basket_df.shape[1]),
        },
        "basket_stats": basket_stats,
        "comparison": {
            "apriori": {
                "frequent_itemsets": int(len(freq_apriori)),
                "rules_count": int(len(rules_ap_fmt)),
                "runtime_ms": round(apriori_ms, 2),
                "max_lift": round(float(rules_ap_fmt["lift"].max()), 4) if not rules_ap_fmt.empty else 0.0,
            },
            "fpgrowth": {
                "frequent_itemsets": int(len(freq_fp)),
                "rules_count": int(len(rules_fp_fmt)),
                "runtime_ms": round(fp_ms, 2),
                "max_lift": round(float(rules_fp_fmt["lift"].max()), 4) if not rules_fp_fmt.empty else 0.0,
            },
            "itemset_counts_match": int(len(freq_apriori)) == int(len(freq_fp)),
            "rule_counts_match": int(len(rules_ap_fmt)) == int(len(rules_fp_fmt)),
        },
        "top_10_rules": top_rules_summary,
        "artifacts": {
            "apriori_csv": str(ap_out),
            "fpgrowth_csv": str(fp_out),
            "figure": str(fig_path) if fig_path.exists() else None,
        },
    }

    metrics_path = REPORTS_DIR / "association_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[association] Scope: {ASSOCIATION_MODE_LABEL}")
    print(
        f"[association] Apriori: {len(freq_apriori)} itemsets, {len(rules_ap_fmt)} rules ({apriori_ms:.2f} ms) | "
        f"FP-Growth: {len(freq_fp)} itemsets, {len(rules_fp_fmt)} rules ({fp_ms:.2f} ms)"
    )
    print(f"[association] Saved -> {metrics_path}")
    return metrics


if __name__ == "__main__":
    run()
