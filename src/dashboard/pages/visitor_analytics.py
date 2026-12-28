"""Page 6 — Visitor Analytics (YOLOv8n + ByteTrack + Dwell Time + Upload)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import VIDEOS_DIR
from src.dashboard.data_access import query_sqlite_df
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def render() -> None:
    sessions_df = query_sqlite_df("SELECT * FROM visitor_sessions ORDER BY id ASC")

    render_header(
        "Visitor Analytics & Dwell Time",
        "YOLOv8n (CPU-first) + ByteTrack · Perhitungan dwell time berbasis timestamp/FPS aktual",
        badges=[
            (f"{len(sessions_df)} sessions" if not sessions_df.empty else "No sessions", "ok" if not sessions_df.empty else "na"),
            ("ROI Ready", "info"),
        ],
    )

    render_banner(
        "<b>Catatan Duplikasi Adegan CCTV:</b> Verifikasi visual menunjukkan <code>E43A inside the Retail store in USA #2.mp4</code> (720p) "
        "dan <code>footage_cctv_retail_1xe.mp4</code> (1080p) adalah <b>adegan ritel yang sama</b> dalam dua resolusi berbeda "
        "(masing-masing 34 visitor, avg dwell 5.96 s vs 5.93 s). Total lintas 2 adegan unik = <b>141 visitor</b> (107 + 34).",
        kind="warn",
    )

    if not sessions_df.empty:
        options = sessions_df["id"].tolist()
        sel_id = st.selectbox(
            "Pilih Sesi Video Terproses",
            options=options,
            format_func=lambda sid: (
                f"#{sid} — {sessions_df.loc[sessions_df['id']==sid, 'video_filename'].iloc[0]} "
                f"({sessions_df.loc[sessions_df['id']==sid, 'total_unique_visitors'].iloc[0]} visitor)"
            ),
        )
        sess = sessions_df[sessions_df["id"] == sel_id].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Unique Visitors", str(int(sess["total_unique_visitors"])), f"Raw Track IDs: {int(sess['raw_track_ids_seen'])}", "#38bdf8")
        with k2:
            render_kpi_card("Avg Dwell Time", f"{float(sess['avg_dwell_sec']):.2f} s", f"Median: {float(sess['median_dwell_sec']):.2f} s", "#22d3ee")
        with k3:
            render_kpi_card("Longest Dwell", f"{float(sess['longest_dwell_sec']):.2f} s", f"Durasi video: {float(sess['duration_sec']):.2f} s", "#a78bfa")
        with k4:
            render_kpi_card("Dwell Events", str(int(sess["total_dwell_events"])), f"{int(sess['width'])}×{int(sess['height'])} · {float(sess['fps']):.2f} FPS · stride={int(sess['frame_stride'])}", "#34d399")

        dwell_df = query_sqlite_df(f"SELECT * FROM dwell_records WHERE session_id = {int(sel_id)} ORDER BY entry_time_sec ASC")
        events_df = query_sqlite_df(f"SELECT * FROM visitor_events WHERE session_id = {int(sel_id)} ORDER BY event_time_sec ASC")
        tl_list = json.loads(sess["timeline_json"]) if sess["timeline_json"] else []

        c1, c2 = st.columns(2)
        with c1:
            if tl_list:
                tl_df = pd.DataFrame(tl_list)
                fig_tl = px.area(tl_df, x="window_start_sec", y="active_unique_visitors", color_discrete_sequence=["#38bdf8"])
                plotly_dark_layout(fig_tl, "Timeline Aktivitas Pengunjung (Window 5 Detik)", height=310)
                fig_tl.update_xaxes(title_text="Waktu Video (detik)")
                fig_tl.update_yaxes(title_text="Pengunjung Aktif")
                st.plotly_chart(fig_tl, use_container_width=True)
        with c2:
            if not dwell_df.empty:
                fig_hist = px.histogram(dwell_df, x="dwell_time_sec", nbins=20, color_discrete_sequence=["#a78bfa"])
                plotly_dark_layout(fig_hist, "Distribusi Durasi Dwell Time (detik)", height=310)
                fig_hist.update_xaxes(title_text="Dwell Time (detik)")
                fig_hist.update_yaxes(title_text="Jumlah Segmen")
                st.plotly_chart(fig_hist, use_container_width=True)

        # Annotated video preview (if exists)
        out_vid = Path(str(sess["output_video_path"])) if sess["output_video_path"] else None
        if out_vid and out_vid.exists():
            with st.expander(f"Preview Video Teranotasi (`{out_vid.name}`, {out_vid.stat().st_size / (1024*1024):.1f} MB)"):
                st.caption("Catatan: codec output `mp4v`. Jika browser Anda tidak memutar `mp4v` inline, unduh file untuk diputar di VLC/Media Player.")
                st.video(str(out_vid))

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("##### Dwell Records")
            st.dataframe(dwell_df, use_container_width=True, hide_index=True, height=260)
        with t2:
            st.markdown("##### Entry / Exit Event Log")
            st.dataframe(events_df, use_container_width=True, hide_index=True, height=260)
    else:
        render_banner("Belum ada sesi visitor tracking di SQLite.", "na")

    # Real video upload + CPU processing trigger
    with st.expander("Upload & Proses Video CCTV Baru (YOLOv8n + ByteTrack CPU)"):
        uploaded = st.file_uploader("Pilih file video ritel (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            roi_mode = st.selectbox("Konfigurasi ROI", ["full", "rect"])
        with col_r2:
            stride_val = st.number_input("Frame Stride (CPU opt.)", min_value=1, max_value=6, value=2)
        with col_r3:
            grace_val = st.number_input("Grace Period (detik)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

        roi_cfg = {"type": "full", "name": "Full Frame"}
        if roi_mode == "rect":
            rc1, rc2, rc3, rc4 = st.columns(4)
            x1 = rc1.slider("x1", 0.0, 0.9, 0.1, 0.05)
            y1 = rc2.slider("y1", 0.0, 0.9, 0.1, 0.05)
            x2 = rc3.slider("x2", 0.1, 1.0, 0.9, 0.05)
            y2 = rc4.slider("y2", 0.1, 1.0, 0.95, 0.05)
            roi_cfg = {"type": "rect", "name": "Custom Rect ROI", "coords": [x1, y1, x2, y2], "normalized": True}

        if uploaded is not None and st.button("Simpan & Proses Video"):
            VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
            save_path = VIDEOS_DIR / uploaded.name
            save_path.write_bytes(uploaded.getbuffer())
            with st.spinner(f"Memproses {uploaded.name} di CPU (dapat memakan beberapa menit)..."):
                from src.vision.tracker import process_video
                res = process_video(
                    video_path=save_path,
                    roi_config=roi_cfg,
                    frame_stride=int(stride_val),
                    tracker_cfg={"grace_period_sec": float(grace_val)},
                    save_annotated=True,
                    persist_db=True,
                )
            st.cache_data.clear()
            st.success(f"Selesai! Unique visitors: {res['total_unique_visitors']}, avg dwell: {res['avg_dwell_sec']:.2f} s.")
            st.rerun()
