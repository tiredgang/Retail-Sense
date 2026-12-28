"""4-class Product Domain Classification (n=348, excluding Kebun Binatang n=3).

Features:
    TF-IDF strictly from repaired `nama_clean` ONLY.
Excluded to prevent leakage and noise:
    `link`, `kategori_clean`, `sub_kategori_clean`, `keyword_clean`,
    `domain_group`, `knowledge_doc`, and `embedding_tokped.npy`.

Includes:
    - Sastrawi Indonesian stopword removal & lightweight regex normalization
    - Primary experiment: Logistic Regression (baseline) vs Random Forest Classifier
    - Stratified 80:20 split (random_state=42) + 5-fold Stratified CV on train split
    - Class imbalance & overfitting gap (train vs test) analysis
    - Sensitivity check stripping literal search-query tokens to measure SEO-title bias
    - Full misclassification audit export
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from config.settings import (
    CLS_MODEL_DIR,
    CV_FOLDS,
    EXCLUDED_CLASSIFICATION_DOMAINS,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_output_dirs,
)
from src.data.loader import load_cleaned_tokped

NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]+")
MULTI_SPACE_RE = re.compile(r"\s+")
LITERAL_QUERY_TOKENS = re.compile(
    r"\b(perlengkapan|berkemah|camping|hiking|mendaki|wisata|travel|laut|konservasi|lingkungan)\b",
    re.IGNORECASE,
)

# Verified Sastrawi Indonesian stopwords + minimal e-commerce noise tokens
_sastrawi_sw = set(StopWordRemoverFactory().get_stop_words())
CUSTOM_STOPWORDS = sorted(_sastrawi_sw | {"pcs", "pc", "cod", "new", "ori", "original", "promo", "free"})


def clean_title_text(text: object, strip_query_words: bool = False) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower()
    if strip_query_words:
        s = LITERAL_QUERY_TOKENS.sub(" ", s)
    s = NON_ALPHA_RE.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def build_pipelines() -> dict[str, Pipeline]:
    """Construct leakage-free scikit-learn pipelines (TF-IDF fit strictly on train)."""
    tfidf_lr = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=3000,
        sublinear_tf=True,
        stop_words=CUSTOM_STOPWORDS,
    )
    tfidf_rf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=3000,
        sublinear_tf=True,
        stop_words=CUSTOM_STOPWORDS,
    )
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", tfidf_lr),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("tfidf", tfidf_rf),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(
    pipe: Pipeline,
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
    labels: list[str],
) -> tuple[dict, np.ndarray, np.ndarray]:
    # 5-fold Stratified CV on training split only
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_macro", "f1_weighted"],
        n_jobs=1,
    )

    pipe.fit(X_train, y_train)
    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_pred_train))
    train_f1_macro = float(f1_score(y_train, y_pred_train, average="macro", zero_division=0))
    test_acc = float(accuracy_score(y_test, y_pred_test))
    test_prec_macro = float(precision_score(y_test, y_pred_test, average="macro", zero_division=0))
    test_rec_macro = float(recall_score(y_test, y_pred_test, average="macro", zero_division=0))
    test_f1_macro = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
    test_prec_weighted = float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0))
    test_rec_weighted = float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0))
    test_f1_weighted = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred_test, labels=labels)
    report = classification_report(
        y_test, y_pred_test, labels=labels, output_dict=True, zero_division=0
    )

    metrics = {
        "cv_train": {
            "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
            "f1_macro_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
            "f1_weighted_mean": round(float(np.mean(cv_res["test_f1_weighted"])), 4),
        },
        "train": {
            "accuracy": round(train_acc, 4),
            "f1_macro": round(train_f1_macro, 4),
        },
        "test": {
            "accuracy": round(test_acc, 4),
            "precision_macro": round(test_prec_macro, 4),
            "recall_macro": round(test_rec_macro, 4),
            "f1_macro": round(test_f1_macro, 4),
            "precision_weighted": round(test_prec_weighted, 4),
            "recall_weighted": round(test_rec_weighted, 4),
            "f1_weighted": round(test_f1_weighted, 4),
        },
        "overfitting_gap": {
            "accuracy_gap_train_minus_test": round(train_acc - test_acc, 4),
            "f1_macro_gap_train_minus_test": round(train_f1_macro - test_f1_macro, 4),
        },
        "confusion_matrix": cm.tolist(),
        "per_class_report": report,
    }
    return metrics, cm, y_pred_test


def save_confusion_matrices(cms: dict[str, np.ndarray], labels: list[str], out_path: Path) -> None:
    short_labels = [l.replace("Konservasi & Lingkungan", "Konservasi").replace("Perlengkapan ", "") for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.patch.set_facecolor("#0d1321")

    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=short_labels,
            yticklabels=short_labels,
            cbar=False,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
            linewidths=0.5,
            linecolor="#1e293b",
        )
        title = "Logistic Regression (Baseline)" if "logistic" in name else "Random Forest Classifier"
        ax.set_title(f"{title}\n(Test Set, n={int(cm.sum())})", color="#f8fafc", fontsize=11, pad=10)
        ax.set_xlabel("Predicted Label", color="#cbd5e1")
        ax.set_ylabel("True Label", color="#cbd5e1")
        ax.tick_params(colors="#cbd5e1", rotation=0)

    fig.suptitle(
        "RetailSense — Confusion Matrix Klasifikasi Domain Produk (4 Kelas, n=348)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_comparison_chart(
    model_metrics: dict[str, dict], class_counts: dict[str, int], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.patch.set_facecolor("#0d1321")

    for ax in axes:
        ax.set_facecolor("#141c2f")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    metric_names = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)", "Train Acc\n(Overfit Check)"]
    lr_vals = [
        model_metrics["logistic_regression"]["test"]["accuracy"],
        model_metrics["logistic_regression"]["test"]["precision_macro"],
        model_metrics["logistic_regression"]["test"]["recall_macro"],
        model_metrics["logistic_regression"]["test"]["f1_macro"],
        model_metrics["logistic_regression"]["train"]["accuracy"],
    ]
    rf_vals = [
        model_metrics["random_forest"]["test"]["accuracy"],
        model_metrics["random_forest"]["test"]["precision_macro"],
        model_metrics["random_forest"]["test"]["recall_macro"],
        model_metrics["random_forest"]["test"]["f1_macro"],
        model_metrics["random_forest"]["train"]["accuracy"],
    ]
    x = np.arange(len(metric_names))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, lr_vals, w, label="Logistic Regression", color="#38bdf8")
    b2 = axes[0].bar(x + w / 2, rf_vals, w, label="Random Forest", color="#a78bfa")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_names, fontsize=9)
    axes[0].set_title("Perbandingan Metrik & Overfitting Gap", color="#f8fafc", fontsize=11, pad=10)
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.2, color="#94a3b8")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", color="#e2e8f0", fontsize=8
            )

    c_labels = list(class_counts.keys())
    c_vals = list(class_counts.values())
    axes[1].bar(
        [l.replace("Konservasi & Lingkungan", "Konservasi").replace("Perlengkapan ", "") for l in c_labels],
        c_vals,
        color=["#38bdf8", "#34d399", "#f59e0b", "#a78bfa"][: len(c_labels)],
    )
    axes[1].set_title("Distribusi Kelas Domain Produk (n=348)", color="#f8fafc", fontsize=11, pad=10)
    axes[1].set_ylabel("Jumlah Listing", color="#cbd5e1")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.2, color="#94a3b8")
    for i, v in enumerate(c_vals):
        axes[1].text(i, v + 2, f"{v} ({v/sum(c_vals)*100:.1f}%)", ha="center", color="#e2e8f0", fontsize=9)

    fig.suptitle(
        "RetailSense — Evaluasi Klasifikasi Domain Produk (TF-IDF Judul Produk)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run() -> dict:
    ensure_output_dirs()
    df_all = load_cleaned_tokped()
    df = df_all[~df_all["domain_group"].isin(EXCLUDED_CLASSIFICATION_DOMAINS)].copy()
    excluded_count = int(len(df_all) - len(df))

    df["text_primary"] = df["nama_clean"].apply(lambda x: clean_title_text(x, strip_query_words=False))
    df["text_no_query"] = df["nama_clean"].apply(lambda x: clean_title_text(x, strip_query_words=True))

    labels = sorted(df["domain_group"].unique().tolist())
    class_counts = df["domain_group"].value_counts().to_dict()
    imbalance_ratio = round(max(class_counts.values()) / min(class_counts.values()), 2)

    idx_train, idx_test = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        stratify=df["domain_group"],
        random_state=RANDOM_STATE,
    )
    y_train = df.loc[idx_train, "domain_group"]
    y_test = df.loc[idx_test, "domain_group"]

    # Primary experiment
    pipes = build_pipelines()
    results = {}
    cms = {}
    preds = {}
    for name, pipe in pipes.items():
        m, cm, y_pred = evaluate_model(
            pipe,
            df.loc[idx_train, "text_primary"],
            y_train,
            df.loc[idx_test, "text_primary"],
            y_test,
            labels,
        )
        results[name] = m
        cms[name] = cm
        preds[name] = y_pred
        joblib.dump(pipe, CLS_MODEL_DIR / f"{name}_domain.joblib")

    # Sensitivity check: strip literal search-query tokens to measure SEO-title bias
    sens_pipes = build_pipelines()
    sensitivity = {}
    for name, pipe in sens_pipes.items():
        m, _, _ = evaluate_model(
            pipe,
            df.loc[idx_train, "text_no_query"],
            y_train,
            df.loc[idx_test, "text_no_query"],
            y_test,
            labels,
        )
        sensitivity[name] = {
            "test_accuracy": m["test"]["accuracy"],
            "test_f1_macro": m["test"]["f1_macro"],
            "cv_f1_macro_mean": m["cv_train"]["f1_macro_mean"],
        }

    # Misclassification audit table
    mis_rows = []
    test_df = df.loc[idx_test]
    for pos, (_, row) in enumerate(test_df.iterrows()):
        for name in ("logistic_regression", "random_forest"):
            pred_label = preds[name][pos]
            if pred_label != row["domain_group"]:
                mis_rows.append(
                    {
                        "model": name,
                        "row_index": int(row["row_index"]),
                        "true_domain": row["domain_group"],
                        "predicted_domain": pred_label,
                        "nama_clean": str(row["nama_clean"])[:140],
                    }
                )
    mis_df = pd.DataFrame(mis_rows)
    mis_path = REPORTS_DIR / "classification_misclassifications.csv"
    mis_df.to_csv(mis_path, index=False, encoding="utf-8")

    cm_path = REPORTS_DIR / "fig_classification_cm.png"
    cmp_path = REPORTS_DIR / "fig_classification_compare.png"
    save_confusion_matrices(cms, labels, cm_path)
    save_comparison_chart(results, class_counts, cmp_path)

    best_model = max(results.keys(), key=lambda k: results[k]["test"]["f1_macro"])
    payload = {
        "module": "Classification (4-Class Product Domain)",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_total_cleaned": int(len(df_all)),
        "n_excluded_kebun_binatang": excluded_count,
        "n_used": int(len(df)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "labels": labels,
        "class_distribution": {k: int(v) for k, v in class_counts.items()},
        "imbalance_ratio_max_min": imbalance_ratio,
        "features_used": ["nama_clean (TF-IDF unigram+bigram, Sastrawi stopwords)"],
        "features_excluded_leakage_prevention": [
            "link", "kategori_clean", "sub_kategori_clean", "keyword_clean",
            "domain_group", "knowledge_doc", "embedding_tokped.npy",
        ],
        "models": results,
        "best_model_by_test_f1_macro": best_model,
        "seo_query_stripping_sensitivity": {
            "note": (
                "Uji sensitivitas dengan menghapus token kueri pencarian literal "
                "(perlengkapan, berkemah, camping, hiking, mendaki, wisata, travel, laut, konservasi, lingkungan) "
                "dari judul untuk menguji ketergantungan model pada SEO keyword."
            ),
            "results": sensitivity,
        },
        "misclassification_count": {
            "logistic_regression": int((mis_df["model"] == "logistic_regression").sum()) if not mis_df.empty else 0,
            "random_forest": int((mis_df["model"] == "random_forest").sum()) if not mis_df.empty else 0,
        },
        "artifacts": {
            "lr_model": str(CLS_MODEL_DIR / "logistic_regression_domain.joblib"),
            "rf_model": str(CLS_MODEL_DIR / "random_forest_domain.joblib"),
            "misclassifications_csv": str(mis_path),
            "cm_figure": str(cm_path),
            "compare_figure": str(cmp_path),
        },
    }

    out_json = REPORTS_DIR / "classification_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[classification] Used n={len(df)} (excluded {excluded_count} Kebun Binatang) | train={len(idx_train)}, test={len(idx_test)}")
    for name in ("logistic_regression", "random_forest"):
        t = results[name]["test"]
        tr = results[name]["train"]
        g = results[name]["overfitting_gap"]
        print(
            f"[classification] {name}: test_acc={t['accuracy']:.4f}, test_f1_macro={t['f1_macro']:.4f}, "
            f"train_acc={tr['accuracy']:.4f}, gap={g['accuracy_gap_train_minus_test']:.4f} | "
            f"CV_f1_macro={results[name]['cv_train']['f1_macro_mean']:.4f}"
        )
    print(f"[classification] Sensitivity (query stripped): {sensitivity}")
    print(f"[classification] Saved -> {out_json}")
    return payload


if __name__ == "__main__":
    run()
