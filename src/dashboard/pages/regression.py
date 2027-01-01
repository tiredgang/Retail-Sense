"""Page 5 — Regression (Product Price Estimation log1p IDR) & Live Inference."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import REG_MODEL_DIR
from src.dashboard.data_access import (
    load_regression_metrics,
    load_regression_predictions,
    load_regression_top_errors,
)
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card
from src.regression.train_price import clean_text


def render() -> None:
    rm = load_regression_metrics()
    preds_df = load_regression_predictions()
    top_err_df = load_regression_top_errors()

    if not rm:
        render_header("Price Regression", "Estimasi Harga Produk log1p(IDR)")
        render_banner("Output reports/regression_metrics.json belum tersedia.", "na")
        return

    render_header(
        "Product Price Estimation",
        "Ridge Regression (baseline) vs Random Forest Regressor · Target `log1p(harga_clean)` (n=266)",
        badges=[("No Target Leakage", "ok"), ("Best: Ridge", "info")],
    )

    render_banner(
        f"<b>Catatan Bias Domain:</b> {rm.get('domain_bias_warning', '')} "
        "Nilai R² skala IDR tertekan oleh 2 produk spesialis bernilai tinggi di test set meski R² skala log mencapai <b>0.5580</b> dan MedAE hanya ~Rp29–37rb.",
        kind="warn",
    )

    rd = rm["models"]["ridge"]["test"]
    rf = rm["models"]["random_forest"]["test"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Ridge R² (log)", f"{rd['log_scale']['r2']:.4f}", f"RMSE log: {rd['log_scale']['rmse']:.4f} · MAE log: {rd['log_scale']['mae']:.4f}", "#38bdf8")
    with k2:
        render_kpi_card("RF R² (log)", f"{rf['log_scale']['r2']:.4f}", f"RMSE log: {rf['log_scale']['rmse']:.4f} · Overfit gap: {rm['models']['random_forest']['overfitting_gap_log_r2']:.4f}", "#a78bfa")
    with k3:
        render_kpi_card("Ridge MedAE (IDR)", f"Rp{rd['idr_scale']['medae_idr']:,.0f}", f"MAE: Rp{rd['idr_scale']['mae_idr']:,.0f} · R² IDR: {rd['idr_scale']['r2_idr']:.4f}", "#34d399")
    with k4:
        render_kpi_card("RF MedAE (IDR)", f"Rp{rf['idr_scale']['medae_idr']:,.0f}", f"MAE: Rp{rf['idr_scale']['mae_idr']:,.0f} · R² IDR: {rf['idr_scale']['r2_idr']:.4f}", "#22d3ee")

    sel_model = st.radio(
        "Model untuk Diagnostik Plot",
        options=["ridge", "random_forest"],
        format_func=lambda k: "Ridge Regression (Baseline)" if k == "ridge" else "Random Forest Regressor",
        horizontal=True,
    )

    sub = preds_df[preds_df["model"] == sel_model].copy() if not preds_df.empty else pd.DataFrame()
    if not sub.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.scatter(
                sub,
                x="actual_log",
                y="predicted_log",
                color="domain_group",
                hover_data=["nama_clean", "actual_idr", "predicted_idr", "abs_error_idr"],
            )
            lo = min(sub["actual_log"].min(), sub["predicted_log"].min()) - 0.3
            hi = max(sub["actual_log"].max(), sub["predicted_log"].max()) + 0.3
            fig1.add_trace(
                go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal y = ŷ", line=dict(color="#f87171", dash="dash"))
            )
            plotly_dark_layout(fig1, "Aktual vs Prediksi (log1p IDR)", height=350)
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            sub["residual_log"] = sub["actual_log"] - sub["predicted_log"]
            fig2 = px.scatter(
                sub,
                x="predicted_log",
                y="residual_log",
                color="domain_group",
                hover_data=["nama_clean", "actual_idr", "predicted_idr"],
            )
            fig2.add_hline(y=0, line_dash="dash", line_color="#f87171")
            plotly_dark_layout(fig2, "Residual Plot (Actual − Predicted, log1p IDR)", height=350)
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Top 5 Error Terbesar (Skala IDR)")
    if not top_err_df.empty:
        st.dataframe(
            top_err_df[top_err_df["model"] == sel_model]
            .sort_values("abs_error_idr", ascending=False)
            .head(5)[
                ["row_index", "domain_group", "nama_clean", "actual_idr", "predicted_idr", "abs_error_idr"]
            ],
            use_container_width=True,
            hide_index=True,
        )

    # Live price estimator
    st.markdown("#### Uji Estimasi Harga Langsung (Pipeline `.joblib` Tersimpan)")
    with st.form("price_est_form"):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            title_in = st.text_input("Judul Produk", value="Tenda Camping Dome 4 Orang Waterproof Double Layer")
            dom_in = st.selectbox("Domain", ["Camping & Hiking", "Konservasi & Lingkungan", "Perlengkapan Laut", "Perlengkapan Wisata"])
        with col_b:
            reg_in = st.selectbox("Wilayah Toko", ["Jabodetabek", "Jawa Barat", "Jawa Timur", "Jawa Tengah & DIY", "Tidak Diketahui"])
            sold_in = st.number_input("Estimasi Terjual", min_value=0, value=50, step=5)
            rating_in = st.slider("Rating Produk", 1.0, 5.0, 4.8, 0.1)
        submitted = st.form_submit_button("Estimasi Harga")

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "nama_text": clean_text(title_in),
                    "domain_group": dom_in,
                    "region": reg_in,
                    "log1p_terjual": float(np.log1p(sold_in)),
                    "rating_clean": float(rating_in),
                    "terjual_missing": 0,
                    "rating_missing": 0,
                }
            ]
        )
        ridge_p = REG_MODEL_DIR / "ridge_price.joblib"
        rf_p = REG_MODEL_DIR / "random_forest_price.joblib"
        if not ridge_p.exists() or not rf_p.exists():
            render_banner("Model regresi `.joblib` tidak ditemukan.", "na")
        else:
            p_ridge = float(np.expm1(np.clip(joblib.load(ridge_p).predict(row)[0], 0.0, 20.0)))
            p_rf = float(np.expm1(np.clip(joblib.load(rf_p).predict(row)[0], 0.0, 20.0)))
            o1, o2 = st.columns(2)
            with o1:
                render_kpi_card("Ridge Estimate", f"Rp{p_ridge:,.0f}", "Baseline (log RMSE terbaik)", "#38bdf8")
            with o2:
                render_kpi_card("Random Forest Estimate", f"Rp{p_rf:,.0f}", "Tree ensemble (perhatikan batas domain)", "#a78bfa")
