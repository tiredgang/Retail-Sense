"""Page 4 — Classification Evaluation, Circular Labeling Audit & Live Inference."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import CLS_MODEL_DIR
from src.classification.train_domain import clean_title_text
from src.dashboard.data_access import load_classification_metrics, load_misclassifications
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    cm_data = load_classification_metrics()
    mis_df = load_misclassifications()
    if not cm_data:
        render_header("Classification", "4-Class Product Domain Classification")
        render_banner("Output reports/classification_metrics.json belum tersedia.", "na")
        return

    render_header(
        "Product Domain Classification",
        "4 Kelas Domain (n=348, exclude Kebun Binatang n=3) · Fitur TF-IDF hanya dari `nama_clean`",
        badges=[
            ("No Direct Leakage", "ok"),
            ("SEO Sensitivity Checked", "warn"),
        ],
    )

    render_banner(
        "<b>Catatan Kritis Circular Labeling:</b> Label kelas berasal dari kueri pencarian Tokopedia dan judul SEO penjual sering menyertakan kata kueri tersebut. "
        "Meski kolom <code>domain_group</code>, <code>keyword_clean</code>, <code>link</code>, <code>knowledge_doc</code>, dan <code>embedding_tokped.npy</code> dikecualikan, "
        "uji sensitivitas tanpa token kueri literal menurunkan akurasi RF <b>0.9857 → 0.8714</b> (-11.43 pp) dan LR <b>0.9429 → 0.9143</b> (-2.86 pp).",
        kind="warn",
    )

    lr = cm_data["models"]["logistic_regression"]
    rf = cm_data["models"]["random_forest"]
    sens = cm_data["seo_query_stripping_sensitivity"]["results"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("RF Test Accuracy", f"{rf['test']['accuracy']:.4f}", f"F1 Macro: {rf['test']['f1_macro']:.4f} · Gap: {rf['overfitting_gap']['accuracy_gap_train_minus_test']:.4f}", "#a78bfa")
    with k2:
        render_kpi_card("LR Test Accuracy", f"{lr['test']['accuracy']:.4f}", f"F1 Macro: {lr['test']['f1_macro']:.4f} · Gap: {lr['overfitting_gap']['accuracy_gap_train_minus_test']:.4f}", "#38bdf8")
    with k3:
        render_kpi_card("No-SEO RF Acc", f"{sens['random_forest']['test_accuracy']:.4f}", f"LR No-SEO: {sens['logistic_regression']['test_accuracy']:.4f} (lebih realistis)", "#fbbf24")
    with k4:
        render_kpi_card("Imbalance Ratio", f"{cm_data['imbalance_ratio_max_min']:.2f}×", f"Train={cm_data['n_train']} · Test={cm_data['n_test']} (5-Fold CV)", "#34d399")

    # Metrics comparison chart
    labels_short = [l.replace("Konservasi & Lingkungan", "Konservasi").replace("Perlengkapan ", "") for l in cm_data["labels"]]
    cmp_rows = []
    for m_key, m_label in [("logistic_regression", "Logistic Regression"), ("random_forest", "Random Forest")]:
        t = cm_data["models"][m_key]["test"]
        tr = cm_data["models"][m_key]["train"]
        cv = cm_data["models"][m_key]["cv_train"]
        s = sens[m_key]
        cmp_rows.extend([
            {"Model": m_label, "Metric": "Test Accuracy", "Score": t["accuracy"]},
            {"Model": m_label, "Metric": "Test F1 Macro", "Score": t["f1_macro"]},
            {"Model": m_label, "Metric": "CV F1 Macro", "Score": cv["f1_macro_mean"]},
            {"Model": m_label, "Metric": "Train Accuracy", "Score": tr["accuracy"]},
            {"Model": m_label, "Metric": "No-SEO Test Acc", "Score": s["test_accuracy"]},
        ])
    fig_cmp = px.bar(
        pd.DataFrame(cmp_rows),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".3f",
        color_discrete_map={"Logistic Regression": "#38bdf8", "Random Forest": "#a78bfa"},
    )
    plotly_dark_layout(fig_cmp, "Perbandingan Metrik, Overfitting Check & Uji Sensitivitas SEO", height=340)
    fig_cmp.update_yaxes(range=[0, 1.12])
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Side-by-side confusion matrices
    c1, c2 = st.columns(2)
    for col, (m_key, title) in zip([c1, c2], [("logistic_regression", "Confusion Matrix — Logistic Regression"), ("random_forest", "Confusion Matrix — Random Forest")]):
        with col:
            cm_arr = np.array(cm_data["models"][m_key]["confusion_matrix"])
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_arr,
                    x=labels_short,
                    y=labels_short,
                    colorscale="Blues",
                    text=cm_arr,
                    texttemplate="%{text}",
                    textfont={"size": 15, "color": "#f8fafc"},
                    showscale=False,
                )
            )
            plotly_dark_layout(fig_cm, f"{title} (n={int(cm_arr.sum())})", height=320)
            fig_cm.update_xaxes(title_text="Predicted")
            fig_cm.update_yaxes(title_text="Actual", autorange="reversed")
            st.plotly_chart(fig_cm, use_container_width=True)

    # Misclassifications table
    st.markdown("#### Audit Kasus Salah Klasifikasi (Test Set)")
    if not mis_df.empty:
        st.dataframe(mis_df, use_container_width=True, hide_index=True)
    else:
        st.success("Tidak ada salah klasifikasi pada test set.")

    # Live Inference Widget using real saved .joblib models
    st.markdown("#### Uji Inferensi Langsung (Model `.joblib` Tersimpan)")
    sample_title = st.text_input(
        "Masukkan judul produk Bahasa Indonesia",
        value="Carrier Eiger 60L Anti Air untuk Pendakian",
    )
    if st.button("Prediksi Domain Produk"):
        cleaned = clean_title_text(sample_title, strip_query_words=False)
        lr_path = CLS_MODEL_DIR / "logistic_regression_domain.joblib"
        rf_path = CLS_MODEL_DIR / "random_forest_domain.joblib"
        if not lr_path.exists() or not rf_path.exists():
            render_banner("Model `.joblib` tidak ditemukan di models/classification/.", "na")
        else:
            lr_model = joblib.load(lr_path)
            rf_model = joblib.load(rf_path)
            p_lr = lr_model.predict([cleaned])[0]
            proba_lr = float(np.max(lr_model.predict_proba([cleaned])[0]))
            p_rf = rf_model.predict([cleaned])[0]
            proba_rf = float(np.max(rf_model.predict_proba([cleaned])[0]))
            r1, r2 = st.columns(2)
            with r1:
                render_kpi_card("Logistic Regression", str(p_lr), f"Confidence: {proba_lr*100:.1f}%", "#38bdf8")
            with r2:
                render_kpi_card("Random Forest", str(p_rf), f"Confidence: {proba_rf*100:.1f}%", "#a78bfa")
