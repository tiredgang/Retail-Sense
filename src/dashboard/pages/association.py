"""Page 3 — Association Rule Mining (Option B: Product-Attribute Co-occurrence)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.dashboard.data_access import load_association_metrics, load_association_rules
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    metrics = load_association_metrics()
    if not metrics:
        render_header("Association Rule Mining", "Apriori & FP-Growth (mlxtend)")
        render_banner("Belum ada output asosiasi di reports/association_metrics.json.", "na")
        return

    render_header(
        "Association Rule Mining",
        "Product-Attribute Co-occurrence Mining menggunakan Apriori & FP-Growth (`mlxtend`)",
        badges=[("Option B", "warn"), ("Apriori = FP-Growth", "ok")],
    )

    render_banner(
        f"<b>CATATAN METODOLOGIS WAJIB:</b> {metrics.get('mining_scope_label', 'attribute co-occurrence, bukan customer checkout basket').upper()}. "
        "Dataset tidak memiliki <code>transaction_id</code>/<code>order_id</code>/<code>customer_id</code>. "
        "Seluruh aturan merepresentasikan ko-kemunculan atribut pada <b>351 listing Tokopedia asli</b>, bukan transaksi keranjang belanja pelanggan.",
        kind="warn",
    )

    ap = metrics["comparison"]["apriori"]
    fp = metrics["comparison"]["fpgrowth"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Frequent Itemsets", str(fp["frequent_itemsets"]), f"Apriori: {ap['frequent_itemsets']} (match: {metrics['comparison']['itemset_counts_match']})", "#38bdf8")
    with k2:
        render_kpi_card("Association Rules", str(fp["rules_count"]), f"min_sup={metrics['parameters']['min_support']}, min_conf={metrics['parameters']['min_confidence']}, min_lift={metrics['parameters']['min_lift']}", "#a78bfa")
    with k3:
        render_kpi_card("Max Lift", f"{fp['max_lift']:.4f}×", "Klaster Konservasi + Stainless + Tumbler/Sedotan", "#34d399")
    with k4:
        render_kpi_card("Runtime (ms)", f"{ap['runtime_ms']} / {fp['runtime_ms']}", "Apriori / FP-Growth (351 listing × 31 atribut)", "#22d3ee")

    variant = st.radio(
        "Pilih Tampilan Rule Set",
        options=["fpgrowth", "apriori", "top_distinct", "cross_domain"],
        format_func=lambda v: {
            "fpgrowth": "Semua Rules — FP-Growth (173)",
            "apriori": "Semua Rules — Apriori (173)",
            "top_distinct": "Top 8 Distinct Consequents",
            "cross_domain": "Top 10 Cross-Domain (Bab 4.2)",
        }[v],
        horizontal=True,
    )
    rules_df = load_association_rules(variant)

    if rules_df.empty:
        render_banner("File rule set terpilih tidak ditemukan.", "warn")
        return

    if variant in ("fpgrowth", "apriori"):
        s1, s2, s3 = st.columns(3)
        with s1:
            min_sup = st.slider("Min Support", 0.05, float(rules_df["support"].max()), 0.05, 0.01)
        with s2:
            min_conf = st.slider("Min Confidence", 0.50, 1.0, 0.50, 0.02)
        with s3:
            min_lift = st.slider("Min Lift", 1.2, float(rules_df["lift"].max()), 1.2, 0.2)
        filtered = rules_df[
            (rules_df["support"] >= min_sup)
            & (rules_df["confidence"] >= min_conf)
            & (rules_df["lift"] >= min_lift)
        ]
    else:
        filtered = rules_df

    st.caption(f"Menampilkan `{len(filtered)}` rules (seluruh baris berlabel `{metrics.get('mining_scope_label')}`)")

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        fig = px.scatter(
            filtered,
            x="support",
            y="confidence",
            color="lift",
            size="lift",
            hover_data=["antecedents", "consequents", "lift"],
            color_continuous_scale="Turbo",
        )
        plotly_dark_layout(fig, "Support vs Confidence (Warna & Ukuran = Lift)", height=360)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        top_bar = filtered.head(10).iloc[::-1].copy()
        top_bar["pair"] = top_bar["antecedents"].str[:24] + " → " + top_bar["consequents"].str[:22]
        fig2 = px.bar(
            top_bar,
            x="lift",
            y="pair",
            orientation="h",
            color="confidence",
            color_continuous_scale="Tealgrn",
            hover_data=["support", "confidence", "lift"],
        )
        plotly_dark_layout(fig2, "Top 10 Rules Berdasarkan Lift", height=360)
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True, height=340)

    with st.expander("Interpretasi Bisnis (Top 10 Rules dari `association_metrics.json`)"):
        for i, item in enumerate(metrics.get("top_10_rules", []), 1):
            st.markdown(
                f"**{i}.** `{item['antecedents']}` → `{item['consequents']}`  \n"
                f"*{item['interpretation_id']}*"
            )
