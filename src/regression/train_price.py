"""Product Price Estimation on log1p(Harga_clean), n=266 verified prices.

Models:
    - Ridge Regression (baseline)
    - Random Forest Regressor

Features (strictly leakage-free):
    - `nama_clean` (TF-IDF unigram+bigram, Sastrawi stopwords)
    - `domain_group` (OneHotEncoder)
    - `region` (OneHotEncoder)
    - `log1p_terjual` + `terjual_missing` flag (median imputed strictly in-fold)
    - `rating_clean` + `rating_missing` flag (median imputed strictly in-fold)

Excluded to prevent target leakage:
    `harga_clean`, `harga_asli_numeric`, `price_source`, `discount_badge`,
    `knowledge_doc`, `link`, and `embedding_tokped.npy`.

Metrics reported in BOTH `log1p` scale AND original IDR scale (`expm1`).
Explicitly records domain bias (`perlengkapan hiking` has only 4/59 priced rows).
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
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import (
    CV_FOLDS,
    RANDOM_STATE,
    REG_MODEL_DIR,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_output_dirs,
)
from src.data.loader import load_cleaned_tokped

NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]+")
MULTI_SPACE_RE = re.compile(r"\s+")
CUSTOM_STOPWORDS = sorted(
    set(StopWordRemoverFactory().get_stop_words()) | {"pcs", "pc", "cod", "new", "ori", "original"}
)


def clean_text(text: object) -> str:
    if pd.isna(text):
        return ""
    return MULTI_SPACE_RE.sub(" ", NON_ALPHA_RE.sub(" ", str(text).lower())).strip()


def make_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    text_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=1200,
        sublinear_tf=True,
        stop_words=CUSTOM_STOPWORDS,
    )
    return ColumnTransformer(
        [
            ("text", text_vec, "nama_text"),
            ("cat", cat_pipe, ["domain_group", "region"]),
            ("num", num_pipe, ["log1p_terjual", "rating_clean", "terjual_missing", "rating_missing"]),
        ],
        remainder="drop",
    )


def build_pipelines() -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            [
                ("prep", make_preprocessor()),
                ("reg", Ridge(alpha=2.0, random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", make_preprocessor()),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def eval_both_scales(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    # Clip extreme expm1 predictions only if unreasonable (none expected for valid models)
    y_true_idr = np.expm1(y_true_log)
    y_pred_idr = np.expm1(np.clip(y_pred_log, 0.0, 20.0))
    return {
        "log_scale": {
            "mae": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
            "rmse": round(float(root_mean_squared_error(y_true_log, y_pred_log)), 4),
            "r2": round(float(r2_score(y_true_log, y_pred_log)), 4),
        },
        "idr_scale": {
            "mae_idr": round(float(mean_absolute_error(y_true_idr, y_pred_idr)), 2),
            "rmse_idr": round(float(root_mean_squared_error(y_true_idr, y_pred_idr)), 2),
            "medae_idr": round(float(median_absolute_error(y_true_idr, y_pred_idr)), 2),
            "r2_idr": round(float(r2_score(y_true_idr, y_pred_idr)), 4),
        },
    }


def save_diagnostics_chart(
    y_true_log: np.ndarray,
    preds_log: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.patch.set_facecolor("#0d1321")

    for ax in axes.flat:
        ax.set_facecolor("#141c2f")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

    colors = {"ridge": "#38bdf8", "random_forest": "#a78bfa"}
    titles = {"ridge": "Ridge Regression (Baseline)", "random_forest": "Random Forest Regressor"}

    lims = [min(y_true_log.min(), min(p.min() for p in preds_log.values())) - 0.3,
            max(y_true_log.max(), max(p.max() for p in preds_log.values())) + 0.3]

    for col, name in enumerate(("ridge", "random_forest")):
        yp = preds_log[name]
        resid = y_true_log - yp

        # Row 0: Actual vs Predicted (log scale)
        axes[0, col].scatter(y_true_log, yp, alpha=0.75, color=colors[name], edgecolors="#0f172a", s=50)
        axes[0, col].plot(lims, lims, color="#f87171", linestyle="--", linewidth=1.2, label="Ideal (y = ŷ)")
        axes[0, col].set_xlim(lims)
        axes[0, col].set_ylim(lims)
        axes[0, col].set_title(f"{titles[name]} — Aktual vs Prediksi (log1p IDR)", color="#f8fafc", fontsize=10.5)
        axes[0, col].set_xlabel("Actual log1p(Harga)", color="#cbd5e1")
        axes[0, col].set_ylabel("Predicted log1p(Harga)", color="#cbd5e1")
        axes[0, col].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        # Row 1: Residual vs Predicted
        axes[1, col].scatter(yp, resid, alpha=0.75, color=colors[name], edgecolors="#0f172a", s=50)
        axes[1, col].axhline(0.0, color="#f87171", linestyle="--", linewidth=1.2)
        axes[1, col].set_title(f"{titles[name]} — Residual Plot (log1p IDR)", color="#f8fafc", fontsize=10.5)
        axes[1, col].set_xlabel("Predicted log1p(Harga)", color="#cbd5e1")
        axes[1, col].set_ylabel("Residual (Actual - Pred)", color="#cbd5e1")

    fig.suptitle(
        "RetailSense — Diagnostik Regresi Harga Produk log1p(Harga) (Test Set, n=54 dari n=266)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run() -> dict:
    ensure_output_dirs()
    df_all = load_cleaned_tokped()
    df = df_all[df_all["harga_clean"].notna()].copy().reset_index(drop=True)

    # Leakage-free feature assembly
    df["nama_text"] = df["nama_clean"].apply(clean_text)
    df["terjual_missing"] = df["terjual_clean"].isna().astype(int)
    df["rating_missing"] = df["rating_clean"].isna().astype(int)
    df["log1p_terjual"] = np.log1p(df["terjual_clean"])  # preserves NaN for in-fold median imputer
    y_log = np.log1p(df["harga_clean"].values)

    feature_cols = [
        "nama_text", "domain_group", "region",
        "log1p_terjual", "rating_clean", "terjual_missing", "rating_missing",
    ]
    X = df[feature_cols]

    # Stratify split by 5 quantile bins of log1p(Harga) for balanced price distribution
    bins = pd.qcut(y_log, q=5, labels=False, duplicates="drop")
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        stratify=bins,
        random_state=RANDOM_STATE,
    )
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y_log[idx_train], y_log[idx_test]

    # Domain bias audit (especially perlengkapan hiking 4/59!)
    kw_bias = (
        df_all.groupby("keyword_clean")["harga_clean"]
        .agg(total="size", priced=lambda s: int(s.notna().sum()))
        .assign(coverage_pct=lambda d: (d["priced"] / d["total"] * 100).round(1))
        .to_dict(orient="index")
    )

    pipes = build_pipelines()
    results = {}
    preds_test = {}
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for name, pipe in pipes.items():
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        pred_train = pipe.predict(X_train)
        pred_test = pipe.predict(X_test)
        preds_test[name] = pred_test

        train_m = eval_both_scales(y_train, pred_train)
        test_m = eval_both_scales(y_test, pred_test)

        results[name] = {
            "cv_train_log_scale": {
                "mae_mean": round(float(-np.mean(cv_res["test_neg_mean_absolute_error"])), 4),
                "rmse_mean": round(float(-np.mean(cv_res["test_neg_root_mean_squared_error"])), 4),
                "r2_mean": round(float(np.mean(cv_res["test_r2"])), 4),
                "r2_std": round(float(np.std(cv_res["test_r2"])), 4),
            },
            "train": train_m,
            "test": test_m,
            "overfitting_gap_log_r2": round(
                train_m["log_scale"]["r2"] - test_m["log_scale"]["r2"], 4
            ),
        }
        joblib.dump(pipe, REG_MODEL_DIR / f"{name}_price.joblib")

    # Full test predictions & top-10 largest IDR errors
    pred_rows = []
    for pos, ridx in enumerate(idx_test):
        r = df.iloc[ridx]
        actual_idr = float(r["harga_clean"])
        for name in ("ridge", "random_forest"):
            pred_idr = float(np.expm1(np.clip(preds_test[name][pos], 0.0, 20.0)))
            err_idr = actual_idr - pred_idr
            pred_rows.append(
                {
                    "model": name,
                    "row_index": int(r["row_index"]),
                    "domain_group": r["domain_group"],
                    "keyword_clean": r["keyword_clean"],
                    "price_source": r["price_source"],
                    "nama_clean": str(r["nama_clean"])[:120],
                    "actual_idr": round(actual_idr, 2),
                    "predicted_idr": round(pred_idr, 2),
                    "residual_idr": round(err_idr, 2),
                    "abs_error_idr": round(abs(err_idr), 2),
                    "actual_log": round(float(y_test[pos]), 4),
                    "predicted_log": round(float(preds_test[name][pos]), 4),
                    "abs_error_log": round(abs(float(y_test[pos] - preds_test[name][pos])), 4),
                }
            )
    pred_df = pd.DataFrame(pred_rows)
    pred_path = REPORTS_DIR / "regression_test_predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    top_err_df = (
        pred_df.sort_values("abs_error_idr", ascending=False)
        .groupby("model", as_index=False)
        .head(10)
        .reset_index(drop=True)
    )
    top_err_path = REPORTS_DIR / "regression_top_errors.csv"
    top_err_df.to_csv(top_err_path, index=False, encoding="utf-8")

    fig_path = REPORTS_DIR / "fig_regression_diagnostics.png"
    save_diagnostics_chart(y_test, preds_test, fig_path)

    best_model = min(results.keys(), key=lambda k: results[k]["test"]["log_scale"]["rmse"])

    hiking_cov = kw_bias.get("perlengkapan hiking", {"priced": 0, "total": 0, "coverage_pct": 0.0})
    domain_bias_msg = (
        f"Keyword `perlengkapan hiking` hanya memiliki {hiking_cov['priced']}/{hiking_cov['total']} "
        f"({hiking_cov['coverage_pct']:.1f}%) harga terverifikasi setelah recovery `Harga Asli` "
        "akibat perubahan CSS selector saat scraping. Model harga bias ke domain dengan cakupan harga tinggi."
    )

    payload = {
        "module": "Regression (Product Price Estimation — log1p IDR)",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_total_cleaned": int(len(df_all)),
        "n_used_verified_prices": int(len(df)),
        "n_price_primary": int((df["price_source"] == "harga_primary").sum()),
        "n_price_recovered_asli": int((df["price_source"] == "harga_asli_recovered").sum()),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "target": "log1p(harga_clean)",
        "target_idr_summary": {
            "min": float(df["harga_clean"].min()),
            "q25": float(df["harga_clean"].quantile(0.25)),
            "median": float(df["harga_clean"].median()),
            "mean": round(float(df["harga_clean"].mean()), 2),
            "q75": float(df["harga_clean"].quantile(0.75)),
            "max": float(df["harga_clean"].max()),
        },
        "features_used": feature_cols,
        "features_excluded_leakage_prevention": [
            "harga_clean", "harga_asli_numeric", "price_source",
            "discount_badge", "knowledge_doc", "link", "embedding_tokped.npy",
        ],
        "domain_bias_warning": domain_bias_msg,
        "price_coverage_by_keyword": kw_bias,
        "models": results,
        "best_model_by_test_log_rmse": best_model,
        "artifacts": {
            "ridge_model": str(REG_MODEL_DIR / "ridge_price.joblib"),
            "rf_model": str(REG_MODEL_DIR / "random_forest_price.joblib"),
            "predictions_csv": str(pred_path),
            "top_errors_csv": str(top_err_path),
            "diagnostics_figure": str(fig_path),
        },
    }

    out_json = REPORTS_DIR / "regression_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[regression] Used n={len(df)} verified prices | train={len(idx_train)}, test={len(idx_test)}")
    for name in ("ridge", "random_forest"):
        tl = results[name]["test"]["log_scale"]
        ti = results[name]["test"]["idr_scale"]
        print(
            f"[regression] {name}: log(MAE={tl['mae']:.4f}, RMSE={tl['rmse']:.4f}, R2={tl['r2']:.4f}) | "
            f"IDR(MAE=Rp{ti['mae_idr']:,.0f}, RMSE=Rp{ti['rmse_idr']:,.0f}, MedAE=Rp{ti['medae_idr']:,.0f}, R2={ti['r2_idr']:.4f}) | "
            f"CV_R2_log={results[name]['cv_train_log_scale']['r2_mean']:.4f}"
        )
    print(f"[regression] Saved -> {out_json}")
    return payload


if __name__ == "__main__":
    run()
