"""Page 6 — Visitor Analytics (YOLOv8n + ByteTrack + Raw vs Tracked Comparison)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import VIDEOS_DIR
from src.dashboard.data_access import annotate_visitor_sessions, query_sqlite_df
from src.dashboard.theme import plotly_dark_layout, render_banner, render_header, render_kpi_card


def _render_video_pair(
    raw_path: Path | None,
    tracked_path: Path | None,
    session_id: int,
    idx: int,
) -> None:
    col_raw, col_trk = st.columns(2)
    with col_raw:
        st.markdown(f"**Raw CCTV** (`{raw_path.name if raw_path else '-'}`)")
        if raw_path and raw_path.exists():
            st.video(str(raw_path))
        else:
            st.warning("File video asli tidak ditemukan di data/videos/.")
    with col_trk:
        # Prefer H.264 .mp4 or .webm sibling if present
        playable_path = tracked_path
        if tracked_path and not tracked_path.exists():
            webm_alt = tracked_path.with_suffix(".webm")
            if webm_alt.exists():
                playable_path = webm_alt

        st.markdown(f"**YOLOv8n + ByteTrack** (`{playable_path.name if playable_path else '-'}`)")
        if playable_path and playable_path.exists():
            try:
                st.video(str(playable_path))
            except Exception as exc:
                st.error(f"Gagal memuat pemutar video: {exc}")
            path_hash = hashlib.md5(str(playable_path).encode("utf-8")).hexdigest()[:8]
            st.download_button(
                f"Download {playable_path.name}",
                data=playable_path.read_bytes(),
                file_name=playable_path.name,
                mime="video/webm" if playable_path.suffix.lower() == ".webm" else "video/mp4",
                key=f"dl_vid_{session_id}_{idx}_{path_hash}",
            )
        else:
            st.error("File video teranotasi tidak ditemukan di data/exports/vision/.")


def render() -> None:
    sessions_df = query_sqlite_df("SELECT * FROM visitor_sessions ORDER BY id ASC")

    render_header(
        "Visitor Analytics & Dwell Time",
        "YOLOv8n (Object Detection) + ByteTrack (Tracking) · Dwell time berbasis timestamp/FPS aktual",
        badges=[
            (f"{len(sessions_df)} sessions" if not sessions_df.empty else "No sessions", "ok" if not sessions_df.empty else "na"),
            ("SQLite Live", "info"),
        ],
    )

    # Explicit pipeline explanation card
    st.markdown(
        """
        <div class="rs-card">
            <div class="rs-kpi-label"><span>Arsitektur Pipeline Computer Vision</span><span class="rs-badge rs-badge-info">CPU-First</span></div>
            <div style="display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap:1rem; margin-top:0.4rem;">
                <div>
                    <div style="font-weight:700; color:#38bdf8; font-size:0.9rem;">1. Object Detection — YOLOv8n</div>
                    <div style="font-size:0.82rem; color:#cbd5e1; margin-top:0.2rem;">
                        Mendeteksi objek manusia (COCO class <code>person</code>) pada setiap frame dengan ukuran inferensi 640px di CPU.
                    </div>
                </div>
                <div>
                    <div style="font-weight:700; color:#a78bfa; font-size:0.9rem;">2. Object Tracking — ByteTrack</div>
                    <div style="font-size:0.82rem; color:#cbd5e1; margin-top:0.2rem;">
                        Menjaga ID unik pengunjung lintas frame serta menangani oklusi sementara melalui <i>grace period</i>.
                    </div>
                </div>
                <div>
                    <div style="font-weight:700; color:#34d399; font-size:0.9rem;">3. Dwell Time — Timestamp/FPS</div>
                    <div style="font-size:0.82rem; color:#cbd5e1; margin-top:0.2rem;">
                        Menghitung durasi tinggal dari <code>frame_idx / FPS</code> aktual antara event <code>ENTER</code> dan <code>EXIT</code> ROI.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_banner(
        "<b>Catatan Duplikasi Adegan CCTV:</b> <code>E43A inside the Retail store in USA #2.mp4</code> (720p) "
        "dan <code>footage_cctv_retail_1xe.mp4</code> (1080p) adalah <b>adegan ritel yang sama</b> dalam dua resolusi berbeda. "
        "Total lintas 2 adegan unik = <b>141 visitor</b> (bukan 175).",
        kind="warn",
    )

    if not sessions_df.empty:
        sessions_df = annotate_visitor_sessions(sessions_df)
        # 1) All sessions summary table directly from SQLite visitor_sessions
        st.markdown("#### Ringkasan Seluruh Sesi Video (`visitor_sessions` di `retailsense.db`)")
        summary_cols = [
            "id",
            "video_filename",
            "scene_status",
            "width",
            "height",
            "fps",
            "frame_stride",
            "duration_sec",
            "total_unique_visitors",
            "total_dwell_events",
            "avg_dwell_sec",
            "longest_dwell_sec",
        ]
        st.dataframe(sessions_df[summary_cols], use_container_width=True, hide_index=True)

        # 2) Video Comparison Tabs (Raw CCTV vs YOLOv8n + ByteTrack) for all sessions
        st.markdown("#### Perbandingan Video: Raw CCTV vs YOLOv8n + ByteTrack")
        st.caption(
            "Seluruh video teranotasi di `data/exports/vision/*.mp4` menggunakan codec **H.264 (`yuv420p`, `+faststart`)** "
            "untuk pemutaran langsung di browser, disertai tombol download fallback."
        )
        tab_labels = [
            f"#{int(r['id'])} {r['video_filename']} [{'Primer' if r['is_scene_primary'] else 'Duplikat'}]"
            for _, r in sessions_df.iterrows()
        ]
        tabs = st.tabs(tab_labels)
        for tab_idx, (tab, (_, row)) in enumerate(zip(tabs, sessions_df.iterrows())):
            with tab:
                badge_kind = "ok" if row["is_scene_primary"] else "warn"
                st.markdown(
                    f'<span class="rs-badge rs-badge-{badge_kind}">{row["scene_status"]}</span>',
                    unsafe_allow_html=True,
                )
                raw_p = Path(str(row["video_path"])) if row["video_path"] else None
                trk_p = Path(str(row["output_video_path"])) if row["output_video_path"] else None
                _render_video_pair(raw_p, trk_p, session_id=int(row["id"]), idx=tab_idx)

        # 3) Detailed per-session timeline, ROI stats, dwell & event logs
        st.markdown("#### Analitik Detail per Sesi (Timeline & Statistik ROI)")
        options = sessions_df["id"].tolist()
        sel_id = st.selectbox(
            "Pilih Sesi Video untuk Detail Timeline & ROI",
            options=options,
            format_func=lambda sid: (
                f"#{sid} — {sessions_df.loc[sessions_df['id']==sid, 'video_filename'].iloc[0]} "
                f"({sessions_df.loc[sessions_df['id']==sid, 'total_unique_visitors'].iloc[0]} visitor)"
            ),
        )
        sess = sessions_df[sessions_df["id"] == sel_id].iloc[0]

        dwell_df = query_sqlite_df(f"SELECT * FROM dwell_records WHERE session_id = {int(sel_id)} ORDER BY entry_time_sec ASC")
        events_df = query_sqlite_df(f"SELECT * FROM visitor_events WHERE session_id = {int(sel_id)} ORDER BY event_time_sec ASC")
        roi_stats_df = query_sqlite_df(
            f"""
            SELECT roi_name,
                   COUNT(DISTINCT track_id) AS unique_visitors,
                   COUNT(*) AS dwell_segments,
                   ROUND(AVG(dwell_time_sec), 2) AS avg_dwell_sec,
                   ROUND(MAX(dwell_time_sec), 2) AS longest_dwell_sec
            FROM dwell_records
            WHERE session_id = {int(sel_id)}
            GROUP BY roi_name
            """
        )

        enter_cnt = int((events_df["event_type"] == "ENTER").sum()) if not events_df.empty else 0
        exit_cnt = int(events_df["event_type"].isin(["EXIT", "EXIT_EOF"]).sum()) if not events_df.empty else 0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Unique Visitors", str(int(sess["total_unique_visitors"])), f"Raw Track IDs: {int(sess['raw_track_ids_seen'])}", "#38bdf8")
        with k2:
            render_kpi_card("Avg Dwell Time", f"{float(sess['avg_dwell_sec']):.2f} s", f"Median: {float(sess['median_dwell_sec']):.2f} s", "#22d3ee")
        with k3:
            render_kpi_card("Longest Dwell", f"{float(sess['longest_dwell_sec']):.2f} s", f"Durasi video: {float(sess['duration_sec']):.2f} s", "#a78bfa")
        with k4:
            render_kpi_card("ROI Events", f"{enter_cnt} / {exit_cnt}", "ENTER / EXIT(+EOF) tercatat di SQLite", "#34d399")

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

        if not roi_stats_df.empty:
            st.markdown("##### Statistik ROI (`dwell_records`)")
            st.dataframe(roi_stats_df, use_container_width=True, hide_index=True)

        t1, t2 = st.columns(2)
        with t1:
            st.markdown("##### Dwell Records")
            st.dataframe(dwell_df, use_container_width=True, hide_index=True, height=260)
        with t2:
            st.markdown("##### Entry / Exit Event Log")
            st.dataframe(events_df, use_container_width=True, hide_index=True, height=260)
    else:
        render_banner("Belum ada sesi visitor tracking di SQLite.", "na")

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
            with st.spinner(f"Memproses {uploaded.name} di CPU..."):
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
