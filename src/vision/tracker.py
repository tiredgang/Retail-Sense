"""CPU-first YOLOv8n + ByteTrack visitor tracking & ROI dwell time engine.

Features:
  - Person detection (COCO class 0) with bounding boxes & ByteTrack tracking IDs
  - Configurable ROI (`full`, `rect`, or `polygon`; normalized or pixel coordinates)
  - Exact timestamp dwell time derived strictly from `frame_idx / fps`
  - Grace period handling for temporary tracking loss / brief occlusion
  - Entry / Exit event logging per ROI
  - Unique visitor deduplication (`min_hits` filter to suppress 1-frame ghost tracks)
  - Memory-safe 8 GB RAM CPU-first execution (one video at a time + `gc.collect()`)
  - Persists JSON/CSV summaries, annotated preview videos, and SQLite records
"""

from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from config.phase5_settings import (
    DEFAULT_ROI_CONFIG,
    DEFAULT_TRACKER_CONFIG,
    VIDEO_JOB_CONFIGS,
    VISION_EXPORT_DIR,
    VISION_MODEL_WEIGHTS,
    VISION_SUMMARY_JSON,
    ensure_phase5_dirs,
)
from config.settings import REPORTS_DIR, VIDEOS_DIR
from src.database.db import (
    init_db,
    save_dwell_records,
    save_visitor_events,
    save_visitor_session,
)


def _slugify(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in Path(name).stem).strip("_").lower()


def _resolve_roi_polygon(roi_config: dict[str, Any], width: int, height: int) -> tuple[str, np.ndarray | None]:
    """Return `(roi_name, polygon_int32_or_None)`. `None` means full frame."""
    roi_type = str(roi_config.get("type", "full")).lower()
    roi_name = str(roi_config.get("name", roi_type.title()))
    normalized = bool(roi_config.get("normalized", True))

    if roi_type == "full":
        return roi_name, None
    if roi_type == "rect":
        x1, y1, x2, y2 = roi_config["coords"]
        if normalized:
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        return roi_name, pts
    if roi_type == "polygon":
        pts_raw = np.array(roi_config["points"], dtype=np.float32)
        if normalized:
            pts_raw[:, 0] *= width
            pts_raw[:, 1] *= height
        return roi_name, pts_raw.astype(np.int32)
    raise ValueError(f"Unsupported ROI type: {roi_type}")


def _point_in_roi(cx: float, cy: float, polygon: np.ndarray | None) -> bool:
    if polygon is None:
        return True
    return cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False) >= 0


def process_video(
    video_path: Path,
    roi_config: dict[str, Any] | None = None,
    frame_stride: int = 1,
    tracker_cfg: dict[str, Any] | None = None,
    save_annotated: bool = True,
    persist_db: bool = True,
) -> dict[str, Any]:
    """Process one retail video end-to-end on CPU and return full analytics summary."""
    ensure_phase5_dirs()
    roi = roi_config or DEFAULT_ROI_CONFIG
    cfg = {**DEFAULT_TRACKER_CONFIG, **(tracker_cfg or {})}

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS ({fps}) for video: {video_path}")

    duration_sec = round(frame_count / fps, 2)
    roi_name, roi_poly = _resolve_roi_polygon(roi, width, height)
    grace_sec = float(cfg["grace_period_sec"])
    min_hits = int(cfg["min_hits"])
    max_prev_w = int(cfg["max_preview_width"])

    # Lightweight annotated preview writer (real-time playback speed: fps / frame_stride)
    slug = _slugify(video_path.name)
    out_video_path = VISION_EXPORT_DIR / f"{slug}_tracked.mp4"
    writer = None
    if save_annotated:
        scale = min(1.0, max_prev_w / max(width, 1))
        out_w = max(2, int(round(width * scale / 2) * 2))
        out_h = max(2, int(round(height * scale / 2) * 2))
        out_fps = max(1.0, round(fps / max(frame_stride, 1), 3))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (out_w, out_h))
    else:
        scale = 1.0
        out_w, out_h = width, height

    # Load YOLOv8n once per video (single model in RAM)
    weights_path = str(VISION_MODEL_WEIGHTS) if VISION_MODEL_WEIGHTS.exists() else cfg["model_name"]
    model = YOLO(weights_path)
    if not VISION_MODEL_WEIGHTS.exists() and Path(cfg["model_name"]).exists():
        Path(cfg["model_name"]).replace(VISION_MODEL_WEIGHTS)

    # Track state inside ROI: tid -> active state
    active_tracks: dict[int, dict[str, Any]] = {}
    raw_track_ids_seen: set[int] = set()
    dwell_records: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    timeline_bins: dict[int, set[int]] = {}  # 5-second bucket -> set of track IDs present

    t_start = time.perf_counter()
    frame_idx = 0
    processed_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            ts_sec = frame_idx / fps
            processed_frames += 1

            results = model.track(
                frame,
                persist=True,
                tracker=cfg["tracker_yaml"],
                classes=[0],  # COCO class 0: person
                imgsz=int(cfg["imgsz"]),
                conf=float(cfg["conf"]),
                iou=float(cfg["iou"]),
                device="cpu",
                verbose=False,
            )

            seen_in_roi_now: set[int] = set()
            r0 = results[0]
            if r0.boxes is not None and r0.boxes.id is not None:
                boxes_xyxy = r0.boxes.xyxy.cpu().numpy()
                track_ids = r0.boxes.id.int().cpu().numpy()
                confs = r0.boxes.conf.cpu().numpy()

                for box, tid_np, conf_val in zip(boxes_xyxy, track_ids, confs):
                    tid = int(tid_np)
                    raw_track_ids_seen.add(tid)
                    x1, y1, x2, y2 = box
                    # Use bottom-center (feet proxy) for accurate floor/ROI membership
                    cx = (x1 + x2) / 2.0
                    cy = y2
                    in_roi = _point_in_roi(cx, cy, roi_poly)

                    if in_roi:
                        seen_in_roi_now.add(tid)
                        bucket = int(ts_sec // 5) * 5
                        timeline_bins.setdefault(bucket, set()).add(tid)

                        if tid not in active_tracks:
                            active_tracks[tid] = {
                                "entry_ts": ts_sec,
                                "last_seen_ts": ts_sec,
                                "last_frame_idx": frame_idx,
                                "hits": 1,
                            }
                            events.append(
                                {
                                    "track_id": tid,
                                    "event_type": "ENTER",
                                    "event_time_sec": round(ts_sec, 3),
                                    "frame_idx": int(frame_idx),
                                    "roi_name": roi_name,
                                }
                            )
                        else:
                            active_tracks[tid]["last_seen_ts"] = ts_sec
                            active_tracks[tid]["last_frame_idx"] = frame_idx
                            active_tracks[tid]["hits"] += 1

                    # Draw annotation on preview frame
                    if writer is not None:
                        color = (56, 189, 248) if in_roi else (148, 163, 184)
                        px1, py1, px2, py2 = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
                        cur_dwell = (
                            ts_sec - active_tracks[tid]["entry_ts"]
                            if tid in active_tracks
                            else 0.0
                        )
                        label = f"ID {tid} | {cur_dwell:.1f}s"
                        cv2.putText(
                            frame, label, (px1, max(18, py1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA
                        )

            # Close tracks absent longer than grace_period_sec
            expired_ids = [
                tid
                for tid, st in active_tracks.items()
                if tid not in seen_in_roi_now and (ts_sec - st["last_seen_ts"]) >= grace_sec
            ]
            for tid in expired_ids:
                st = active_tracks.pop(tid)
                dwell_sec = max(0.0, st["last_seen_ts"] - st["entry_ts"])
                events.append(
                    {
                        "track_id": tid,
                        "event_type": "EXIT",
                        "event_time_sec": round(st["last_seen_ts"], 3),
                        "frame_idx": int(st["last_frame_idx"]),
                        "roi_name": roi_name,
                    }
                )
                if st["hits"] >= min_hits:
                    dwell_records.append(
                        {
                            "track_id": tid,
                            "roi_name": roi_name,
                            "entry_time_sec": round(st["entry_ts"], 3),
                            "exit_time_sec": round(st["last_seen_ts"], 3),
                            "dwell_time_sec": round(dwell_sec, 3),
                            "hits_in_roi": int(st["hits"]),
                        }
                    )

            # Draw ROI & live HUD overlay on preview frame
            if writer is not None:
                if roi_poly is not None:
                    cv2.polylines(frame, [roi_poly], isClosed=True, color=(167, 139, 250), thickness=2)
                active_valid = len(active_tracks)
                hud = (
                    f"RetailSense | {roi_name} | t={ts_sec:.1f}s/{duration_sec:.1f}s "
                    f"| In-ROI: {active_valid} | Completed: {len(dwell_records)}"
                )
                cv2.rectangle(frame, (0, 0), (width, 32), (13, 19, 33), -1)
                cv2.putText(
                    frame, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (248, 250, 252), 1, cv2.LINE_AA
                )
                if scale < 1.0:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                writer.write(frame)

            frame_idx += 1

        # End-of-video flush for active tracks
        for tid, st in list(active_tracks.items()):
            dwell_sec = max(0.0, st["last_seen_ts"] - st["entry_ts"])
            events.append(
                {
                    "track_id": tid,
                    "event_type": "EXIT_EOF",
                    "event_time_sec": round(st["last_seen_ts"], 3),
                    "frame_idx": int(st["last_frame_idx"]),
                    "roi_name": roi_name,
                }
            )
            if st["hits"] >= min_hits:
                dwell_records.append(
                    {
                        "track_id": tid,
                        "roi_name": roi_name,
                        "entry_time_sec": round(st["entry_ts"], 3),
                        "exit_time_sec": round(st["last_seen_ts"], 3),
                        "dwell_time_sec": round(dwell_sec, 3),
                        "hits_in_roi": int(st["hits"]),
                    }
                )
        active_tracks.clear()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        del model
        gc.collect()

    proc_time_sec = round(time.perf_counter() - t_start, 2)

    # Deduplicated unique visitors (by track_id passing min_hits)
    unique_visitors = sorted({r["track_id"] for r in dwell_records})
    dwell_vals = [r["dwell_time_sec"] for r in dwell_records]
    avg_dwell = round(float(np.mean(dwell_vals)), 2) if dwell_vals else 0.0
    longest_dwell = round(float(np.max(dwell_vals)), 2) if dwell_vals else 0.0
    median_dwell = round(float(np.median(dwell_vals)), 2) if dwell_vals else 0.0

    # 5-second visitor activity timeline
    timeline = [
        {"window_start_sec": int(b), "window_end_sec": int(b + 5), "active_unique_visitors": len(ids)}
        for b, ids in sorted(timeline_bins.items())
    ]

    # Save per-video CSV & JSON artifacts
    dwell_csv = REPORTS_DIR / f"vision_{slug}_dwell.csv"
    events_csv = REPORTS_DIR / f"vision_{slug}_events.csv"
    timeline_csv = REPORTS_DIR / f"vision_{slug}_timeline.csv"
    summary_json = REPORTS_DIR / f"vision_{slug}_summary.json"

    pd.DataFrame(dwell_records).to_csv(dwell_csv, index=False, encoding="utf-8")
    pd.DataFrame(events).to_csv(events_csv, index=False, encoding="utf-8")
    pd.DataFrame(timeline).to_csv(timeline_csv, index=False, encoding="utf-8")

    session_summary = {
        "video_filename": video_path.name,
        "video_path": str(video_path),
        "output_video_path": str(out_video_path) if save_annotated else None,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "processed_frames": processed_frames,
        "duration_sec": duration_sec,
        "frame_stride": frame_stride,
        "model_name": cfg["model_name"],
        "tracker_name": cfg["tracker_yaml"],
        "roi_config": roi,
        "roi_name": roi_name,
        "grace_period_sec": grace_sec,
        "min_hits": min_hits,
        "raw_track_ids_seen": len(raw_track_ids_seen),
        "total_unique_visitors": len(unique_visitors),
        "total_dwell_events": len(dwell_records),
        "total_entry_exit_events": len(events),
        "avg_dwell_sec": avg_dwell,
        "longest_dwell_sec": longest_dwell,
        "median_dwell_sec": median_dwell,
        "processing_time_sec": proc_time_sec,
        "timeline": timeline,
        "artifacts": {
            "summary_json": str(summary_json),
            "dwell_csv": str(dwell_csv),
            "events_csv": str(events_csv),
            "timeline_csv": str(timeline_csv),
            "annotated_video": str(out_video_path) if save_annotated else None,
        },
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_json.write_text(json.dumps(session_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if persist_db:
        init_db()
        session_id = save_visitor_session(session_summary)
        save_dwell_records(session_id, dwell_records)
        save_visitor_events(session_id, events)
        session_summary["sqlite_session_id"] = session_id

    print(
        f"[vision] {video_path.name}: unique_visitors={len(unique_visitors)} "
        f"(raw_ids={len(raw_track_ids_seen)}), dwell_events={len(dwell_records)}, "
        f"avg={avg_dwell:.2f}s, longest={longest_dwell:.2f}s | proc={proc_time_sec:.1f}s"
    )
    return session_summary


def run_all() -> dict[str, Any]:
    ensure_phase5_dirs()
    init_db()
    sessions = []
    for job in VIDEO_JOB_CONFIGS:
        vpath = VIDEOS_DIR / job["filename"]
        if not vpath.exists():
            print(f"[vision] MISSING video skipped: {vpath}")
            continue
        res = process_video(
            video_path=vpath,
            roi_config=DEFAULT_ROI_CONFIG,
            frame_stride=int(job["frame_stride"]),
            save_annotated=True,
            persist_db=True,
        )
        sessions.append(res)

    all_summary = {
        "module": "Computer Vision — Visitor Tracking & Dwell Time",
        "device": "cpu",
        "model": DEFAULT_TRACKER_CONFIG["model_name"],
        "tracker": DEFAULT_TRACKER_CONFIG["tracker_yaml"],
        "videos_processed": len(sessions),
        "total_unique_visitors_sum": sum(s["total_unique_visitors"] for s in sessions),
        "sessions": sessions,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    VISION_SUMMARY_JSON.write_text(
        json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[vision] All {len(sessions)} videos completed -> {VISION_SUMMARY_JSON}")
    return all_summary


if __name__ == "__main__":
    run_all()
