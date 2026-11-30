from __future__ import annotations

import contextlib
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch

from utils.detection import (
    CUSTOM_CONFIDENCE,
    DUPLICATE_OVERLAP,
    FALLBACK_CONFIDENCE,
    VEHICLE_CONFIDENCE,
    VEHICLE_OVERLAP,
    DetectorSuite,
)
from utils.geolocation import pixel_to_gps
from utils.tracking import MIN_OBSERVATIONS, CandidateManager
from utils.triage import to_geojson
from utils.ui import (
    ICONS,
    PRIORITY_COLORS,
    build_global_css,
    build_observations_timeline,
    build_triage_donut,
    format_duration,
    format_file_size,
    generate_triage_report,
    image_file_to_data_uri,
    render_candidate_cards_html,
    render_hero_banner_html,
    render_kpi_row_html,
    render_leaflet_map_html,
    render_progress_strip_html,
)

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
CUDA_AVAILABLE = torch.cuda.is_available()
CUDA_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None

st.set_page_config(
    page_title="DisasterSight AI — Disaster Survivor Triage",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_theme_assets() -> tuple[str, str]:
    hero_uri = image_file_to_data_uri(ASSETS_DIR / "hero_banner.png")
    sidebar_uri = image_file_to_data_uri(ASSETS_DIR / "sidebar_drone.png")
    return hero_uri, sidebar_uri


@st.cache_resource(show_spinner="Loading detection models...")
def load_detectors(device: str | int) -> DetectorSuite:
    return DetectorSuite(ROOT, device)


@contextlib.contextmanager
def temporary_video_path(uploaded_file: Any) -> Iterator[Path]:
    """Write a Streamlit UploadedFile to a closed temporary file and unlink it on exit."""
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temp_path: Path | None = None
    try:
        uploaded_file.seek(0)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            shutil.copyfileobj(uploaded_file, temp_file)
        yield temp_path
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


@contextlib.contextmanager
def open_video_capture(video_path: Path) -> Iterator[cv2.VideoCapture]:
    """Open an OpenCV VideoCapture and guarantee release() before the file is unlinked."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        yield capture
    finally:
        capture.release()


def draw_tactical_bbox(
    frame: Any,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    confidence: float,
    priority: str | None,
    source: str,
) -> None:
    """Draw a priority-colored bounding box and filled label pill matching the command-center UI."""
    if priority == "HIGH":
        color_bgr = (68, 68, 239)
        text_bgr = (255, 255, 255)
    elif priority == "MEDIUM":
        color_bgr = (8, 179, 234)
        text_bgr = (12, 18, 30)
    elif priority == "LOW":
        color_bgr = (94, 197, 34)
        text_bgr = (12, 18, 30)
    elif source == "SAR":
        color_bgr = (248, 189, 56)
        text_bgr = (12, 18, 30)
    else:
        color_bgr = (60, 210, 255)
        text_bgr = (12, 18, 30)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
    pill_text = f"{label} ({confidence:.2f})"
    (tw, th), baseline = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    pad_x, pad_y = 6, 4
    box_top = max(0, y1 - th - pad_y * 2 - 2)
    box_bottom = box_top + th + pad_y * 2
    box_right = min(frame.shape[1] - 1, x1 + tw + pad_x * 2)
    cv2.rectangle(frame, (x1, box_top), (box_right, box_bottom), color_bgr, -1)
    cv2.putText(
        frame,
        pill_text,
        (x1 + pad_x, box_bottom - pad_y - baseline // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        text_bgr,
        2,
        cv2.LINE_AA,
    )


def render_playback_bar_html(current_sec: float, total_sec: float, pct: int, playing: bool) -> str:
    icon = "❚❚" if playing else "▶"
    return f"""
    <div class="ds-playback-bar">
        <div class="ds-scrub-track">
            <div class="ds-scrub-fill" style="width:{max(0, min(100, pct))}%;"></div>
        </div>
        <div class="ds-playback-controls">
            <div><strong style="margin-right:8px;color:#f8fafc;">{icon}</strong> {format_duration(current_sec)} / {format_duration(total_sec)}</div>
            <div style="display:flex;align-items:center;gap:12px;">
                <span>🔊</span>
                <span style="padding:1px 7px;border:1px solid rgba(56,139,253,0.35);border-radius:5px;background:rgba(15,32,58,0.85);">1.0×</span>
                <span>⛶</span>
            </div>
        </div>
    </div>
    """


def render_triage_summary(placeholder: Any, candidates: dict[str, dict[str, Any]], key_suffix: str) -> None:
    fig, breakdown = build_triage_donut(candidates)
    high_cnt, high_pct = breakdown["HIGH"]
    med_cnt, med_pct = breakdown["MEDIUM"]
    low_cnt, low_pct = breakdown["LOW"]

    with placeholder.container():
        c_chart, c_leg = st.columns([1.05, 1.0], gap="small")
        with c_chart:
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"triage_donut_{key_suffix}",
            )
        with c_leg:
            st.markdown(
                f"""
                <div class="ds-triage-legend">
                    <div class="ds-triage-row">
                        <span class="ds-triage-dot" style="background:{PRIORITY_COLORS['HIGH']};"></span>
                        <span>High Priority</span>
                        <strong>{high_cnt} ({high_pct}%)</strong>
                    </div>
                    <div class="ds-triage-row">
                        <span class="ds-triage-dot" style="background:{PRIORITY_COLORS['MEDIUM']};"></span>
                        <span>Medium Priority</span>
                        <strong>{med_cnt} ({med_pct}%)</strong>
                    </div>
                    <div class="ds-triage-row">
                        <span class="ds-triage-dot" style="background:{PRIORITY_COLORS['LOW']};"></span>
                        <span>Low Priority</span>
                        <strong>{low_cnt} ({low_pct}%)</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_map_widget(
    placeholder: Any,
    candidates: dict[str, dict[str, Any]],
    drone_lat: float,
    drone_lon: float,
    height_px: int = 338,
) -> None:
    if not candidates:
        placeholder.markdown(
            f"""
            <div class="ds-video-empty" style="height:{height_px}px;">
                <div>{ICONS["map_pin"]}</div>
                <h4>Map Standby</h4>
                <p>Confirmed candidates will appear here after repeated observations.</p>
                <div style="margin-top:0.65rem;font-size:0.74rem;color:#64748b;font-variant-numeric:tabular-nums;">
                    Telemetry origin: {drone_lat:.6f}, {drone_lon:.6f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    with placeholder.container():
        components.html(
            render_leaflet_map_html(candidates, drone_lat, drone_lon, height_px=height_px),
            height=height_px + 6,
            scrolling=False,
        )


# Initialize session state
st.session_state.setdefault("active_tab", "Dashboard")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("analysis_history", [])
st.session_state.setdefault("run_requested", False)
st.session_state.setdefault("stop_requested", False)

# Inject global tactical dark stylesheet
hero_bg_uri, sidebar_bg_uri = load_theme_assets()
st.markdown(build_global_css(hero_bg_uri, sidebar_bg_uri), unsafe_allow_html=True)

# ── Left Sidebar: Flight / Telemetry ──────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f'<div class="ds-sidebar-title">{ICONS["telemetry"]} <span>Flight / Telemetry</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="ds-field-label">{ICONS["pin"]} Drone Latitude</div>', unsafe_allow_html=True)
    drone_lat = st.number_input("Drone Latitude", value=13.0827, format="%.6f", step=0.0001, key="drone_lat")

    st.markdown(f'<div class="ds-field-label">{ICONS["pin"]} Drone Longitude</div>', unsafe_allow_html=True)
    drone_lon = st.number_input("Drone Longitude", value=80.2707, format="%.6f", step=0.0001, key="drone_lon")

    st.markdown(f'<div class="ds-field-label">{ICONS["mountain"]} Altitude above ground (m)</div>', unsafe_allow_html=True)
    altitude = st.number_input("Altitude above ground (m)", min_value=1.0, value=50.0, format="%.2f", step=1.0, key="altitude")

    st.markdown(f'<div class="ds-field-label">{ICONS["compass"]} Drone Heading / Yaw (°)</div>', unsafe_allow_html=True)
    yaw = st.number_input("Drone Heading / Yaw", min_value=0.0, max_value=360.0, value=0.0, format="%.2f", step=1.0, key="yaw")

    st.markdown(f'<div class="ds-field-label">{ICONS["layers"]} Process every N frames</div>', unsafe_allow_html=True)
    process_every = st.slider("Process every N frames", min_value=1, max_value=8, value=2, key="process_every")

    st.markdown(
        f"""
        <div class="ds-sidebar-info">
            <div style="flex-shrink:0;margin-top:1px;">{ICONS["info"]}</div>
            <div>Lower frame skipping improves detection and tracking but increases processing time.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="ds-field-label">{ICONS["cpu"]} Compute Device</div>', unsafe_allow_html=True)
    device_options = [f"GPU ({CUDA_NAME})", "CPU"] if CUDA_AVAILABLE else ["CPU"]
    selected_device_label = st.selectbox("Compute Device", options=device_options, index=0, key="compute_device")
    selected_device: str | int = 0 if selected_device_label.startswith("GPU") else "cpu"

# Load detection models
try:
    detectors = load_detectors(selected_device)
    model_init_error = None
except Exception as exc:
    detectors = None
    model_init_error = str(exc)

if detectors is not None and detectors.custom_available:
    detector_badge = f"✓ Custom SAR Active: {detectors.primary_path.name}"
elif detectors is not None:
    detector_badge = "⚠ Fallback Mode: COCO Person"
else:
    detector_badge = "✕ Detector Initialization Failed"

telemetry_ctx = {
    "lat": drone_lat,
    "lon": drone_lon,
    "altitude": altitude,
    "yaw": yaw,
    "process_every": process_every,
    "device_label": selected_device_label,
}

# ── Top Navigation Bar ────────────────────────────────────────────────────────
nav_items = [
    ("Dashboard", "⌂ Dashboard"),
    ("Analysis", "▥ Analysis"),
    ("Candidates", "◎ Candidates"),
    ("Map", "⌖ Map"),
    ("Reports", "▤ Reports"),
    ("Settings", "⚙ Settings"),
]

nav_cols = st.columns([2.25, 1.05, 0.92, 1.12, 0.72, 0.88, 0.92, 1.32], gap="small")
with nav_cols[0]:
    st.markdown(
        f"""
        <div class="ds-nav-btn-col ds-brand">
            <div>{ICONS["drone"]}</div>
            <div>
                <div class="ds-brand-title">DisasterSight <span>AI</span></div>
                <div class="ds-brand-sub">AI-Assisted Disaster Survivor Detection &amp; Rescue Triage</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

for idx, (tab_key, tab_label) in enumerate(nav_items, start=1):
    with nav_cols[idx]:
        is_active = st.session_state["active_tab"] == tab_key
        if st.button(
            tab_label,
            key=f"nav_{tab_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_tab"] = tab_key
            st.rerun()

with nav_cols[7]:
    if model_init_error:
        pill_html = '<div style="text-align:right;"><span class="ds-status-pill error">● Model Error</span></div>'
    else:
        pill_text = "System Running"
        pill_html = (
            f'<div style="text-align:right;">'
            f'<span class="ds-status-pill running"><span class="ds-pulse-dot"></span> {pill_text}</span>'
            f'</div>'
        )
    st.markdown(pill_html, unsafe_allow_html=True)

if model_init_error:
    st.error(f"Model initialization failed: {model_init_error}")
elif detectors is not None and detectors.load_error:
    st.info(detectors.load_error)

active_tab = st.session_state["active_tab"]
last_result = st.session_state["last_result"]

# ── DASHBOARD VIEW ────────────────────────────────────────────────────────────
if active_tab == "Dashboard":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)

    # 5-KPI Row
    kpi_placeholder = st.empty()
    init_candidates = last_result["candidates"] if last_result else {}
    init_obs = last_result["total_observations"] if last_result else 0
    init_frames = last_result["processed_frames"] if last_result else 0
    init_status = "COMPLETE" if last_result else "READY"
    kpi_placeholder.markdown(
        render_kpi_row_html(
            survivor_candidates=len(init_candidates),
            human_observations=init_obs,
            frames_processed=init_frames,
            confirmed_candidates=len(init_candidates),
            status_text=init_status,
        ),
        unsafe_allow_html=True,
    )

    # Progress Strip + Stop/Reset Button Row
    prog_col, stop_col = st.columns([5.35, 1.05], gap="small", vertical_alignment="center")
    progress_placeholder = prog_col.empty()

    # Middle 3-Column Operational Grid
    alert_placeholder = st.empty()
    col_video, col_map, col_actions = st.columns([1.42, 1.02, 0.96], gap="medium")

    with col_video:
        with st.container(border=True):
            replay_header_placeholder = st.empty()
            replay_header_placeholder.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">
                        {ICONS["play_box"]}
                        <span>Annotated Drone Replay</span>
                        <span class="ds-live-tag">({'Last Run' if last_result else 'Standby'})</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            video_placeholder = st.empty()
            playback_placeholder = st.empty()

    with col_map:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">{ICONS["map_pin"]} <span>Interactive Rescue Map</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            map_placeholder = st.empty()

    with col_actions:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">{ICONS["bolt"]} <span>Actions</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded_video = st.file_uploader(
                "Upload recorded drone / SAR footage",
                type=["mp4", "m4v", "mov", "avi", "mkv"],
                key="dashboard_video_uploader",
            )
            run_clicked = st.button(
                "▶  Run Analysis",
                type="primary",
                use_container_width=True,
                disabled=(uploaded_video is None or detectors is None),
                key="run_analysis_btn",
            )
            dl_col1, dl_col2 = st.columns(2, gap="small")
            with dl_col1:
                st.download_button(
                    "↓ Export GeoJSON",
                    data=to_geojson(init_candidates),
                    file_name=f"{Path(last_result['video_name']).stem if last_result else 'disastersight'}_survivor_triage.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                    key="dash_export_geojson",
                )
            with dl_col2:
                st.download_button(
                    "▤ Generate Report",
                    data=generate_triage_report(last_result, telemetry_ctx),
                    file_name=f"{Path(last_result['video_name']).stem if last_result else 'disastersight'}_triage_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="dash_export_report",
                )

    # Bottom 3-Column Analytics & Rescue Candidates Row
    col_triage, col_timeline, col_cands = st.columns([1.10, 1.24, 0.96], gap="medium")

    with col_triage:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">{ICONS["users_sm"]} <span>Detection &amp; Triage Summary</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            triage_placeholder = st.empty()

    with col_timeline:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">{ICONS["chart"]} <span>Observations Timeline</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            timeline_placeholder = st.empty()

    with col_cands:
        with st.container(border=True):
            cand_header_placeholder = st.empty()
            cand_header_placeholder.markdown(
                f"""
                <div class="ds-panel-header">
                    <div class="ds-panel-title">{ICONS["users_sm"]} <span>Rescue Candidates ({len(init_candidates)})</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cand_list_placeholder = st.empty()
            if st.button("View All Candidates  →", key="view_all_cands_btn", use_container_width=True):
                st.session_state["active_tab"] = "Candidates"
                st.rerun()

    # Stop / Clear button in top progress bar
    with stop_col:
        st.markdown('<span class="ds-stop-marker"></span>', unsafe_allow_html=True)
        if st.button("⊘  Stop Analysis", key="stop_analysis_btn", use_container_width=True):
            st.session_state["stop_requested"] = True
            st.toast("Analysis stop signal sent.")

    # Populate Progress Strip for idle/uploaded state
    if uploaded_video is not None:
        ext_label = Path(uploaded_video.name).suffix.lstrip(".").upper() or "VIDEO"
        size_label = format_file_size(uploaded_video.size)
        is_same_finished = last_result is not None and last_result["video_name"] == uploaded_video.name
        meta_text = (
            f"{ext_label} • {size_label} • {last_result['duration_str']}"
            if is_same_finished
            else f"{ext_label} • {size_label} • Ready for inference"
        )
        progress_placeholder.markdown(
            render_progress_strip_html(
                video_name=uploaded_video.name,
                video_meta=meta_text,
                progress_pct=100 if is_same_finished else 0,
                progress_detail=(
                    f"Completed {last_result['processed_frames']:,} frames | "
                    f"{len(last_result['candidates'])} confirmed survivor candidates"
                    if is_same_finished
                    else "Click 'Run Analysis' in Actions to start survivor detection and ByteTrack fusion."
                ),
                loaded=True,
            ),
            unsafe_allow_html=True,
        )
    elif last_result is not None:
        progress_placeholder.markdown(
            render_progress_strip_html(
                video_name=last_result["video_name"],
                video_meta=f"{last_result['file_meta']} • {last_result['duration_str']}",
                progress_pct=100,
                progress_detail=f"Completed {last_result['processed_frames']:,} frames | {len(last_result['candidates'])} confirmed candidates",
                loaded=True,
            ),
            unsafe_allow_html=True,
        )
    else:
        progress_placeholder.markdown(
            render_progress_strip_html(
                video_name="No drone footage loaded",
                video_meta="MP4 / M4V / MOV / AVI / MKV supported",
                progress_pct=0,
                progress_detail="Upload recorded drone or SAR footage in the Actions panel to begin triage.",
                loaded=False,
            ),
            unsafe_allow_html=True,
        )

    # Execute Live Video Analysis if triggered
    if run_clicked and uploaded_video is not None and detectors is not None:
        st.session_state["stop_requested"] = False
        manager = CandidateManager()
        detectors.reset_trackers()
        processed_frames = 0
        total_observations = 0
        rejected_vehicles = 0
        frame_number = 0
        last_frame_rgb = None
        timeline_points: list[dict[str, Any]] = []
        analysis_succeeded = False
        ext_label = Path(uploaded_video.name).suffix.lstrip(".").upper() or "VIDEO"
        size_label = format_file_size(uploaded_video.size)
        file_meta = f"{ext_label} • {size_label}"
        duration_sec = 0.0

        replay_header_placeholder.markdown(
            f"""
            <div class="ds-panel-header">
                <div class="ds-panel-title">
                    {ICONS["play_box"]}
                    <span>Annotated Drone Replay</span>
                    <span class="ds-live-tag">(Live Analysis)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        try:
            with temporary_video_path(uploaded_video) as temp_path:
                with open_video_capture(temp_path) as capture:
                    if not capture.isOpened():
                        raise ValueError("Could not open the uploaded video. Verify that the file is a valid video stream.")

                    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total_frames = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
                    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                    duration_sec = total_frames / fps
                    duration_str = format_duration(duration_sec)

                    if width <= 0 or height <= 0:
                        raise ValueError("Uploaded video reported invalid frame dimensions.")

                    kpi_placeholder.markdown(
                        render_kpi_row_html(0, 0, 0, 0, "ANALYSIS RUNNING"),
                        unsafe_allow_html=True,
                    )
                    render_map_widget(map_placeholder, manager.candidates, drone_lat, drone_lon, height_px=338)
                    last_map_signature = 0

                    while True:
                        if st.session_state.get("stop_requested"):
                            break
                        success, frame = capture.read()
                        if not success:
                            break
                        frame_number += 1
                        if frame_number % process_every != 0:
                            continue

                        processed_frames += 1
                        annotated = frame.copy()
                        detections, rejected = detectors.process(frame)
                        rejected_vehicles += rejected
                        frame_det_count = len(detections)

                        for detection in detections:
                            bbox = detection["bbox"]
                            confidence = detection["confidence"]
                            total_observations += 1
                            x1, y1, x2, y2 = [max(0, int(value)) for value in bbox]
                            x2, y2 = min(width, x2), min(height, y2)
                            crop = frame[y1:y2, x1:x2]
                            evidence = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.size else None
                            latitude, longitude = pixel_to_gps(bbox, width, height, drone_lat, drone_lon, altitude, yaw)
                            candidate_id, created = manager.update(detection, latitude, longitude, evidence)
                            priority = manager.candidates[candidate_id]["priority"] if candidate_id else None
                            box_label = (
                                f"{candidate_id} ({'MED' if priority == 'MEDIUM' else priority})"
                                if candidate_id and priority
                                else detection["source"]
                            )
                            draw_tactical_bbox(
                                annotated,
                                x1,
                                y1,
                                x2,
                                y2,
                                box_label,
                                confidence,
                                priority,
                                detection["source"],
                            )
                            if created and candidate_id:
                                alert_placeholder.error(
                                    f"POSSIBLE SURVIVOR {candidate_id} DETECTED — {priority} PRIORITY "
                                    f"(approx. {latitude:.6f}, {longitude:.6f})"
                                )
                                st.toast(f"Possible survivor {candidate_id} detected ({priority} priority)")

                        pct = int(min(100, round((frame_number / total_frames) * 100)))
                        elapsed_sec = frame_number / fps
                        last_frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                        video_placeholder.image(last_frame_rgb, channels="RGB", use_container_width=True)
                        playback_placeholder.markdown(
                            render_playback_bar_html(elapsed_sec, duration_sec, pct, playing=True),
                            unsafe_allow_html=True,
                        )
                        kpi_placeholder.markdown(
                            render_kpi_row_html(
                                survivor_candidates=len(manager.candidates),
                                human_observations=total_observations,
                                frames_processed=processed_frames,
                                confirmed_candidates=len(manager.candidates),
                                status_text="ANALYSIS RUNNING",
                            ),
                            unsafe_allow_html=True,
                        )
                        progress_placeholder.markdown(
                            render_progress_strip_html(
                                video_name=uploaded_video.name,
                                video_meta=f"{file_meta} • {duration_str}",
                                progress_pct=pct,
                                progress_detail=f"Processing frame {frame_number:,} / {total_frames:,}  |  Detecting & Tracking Survivors...",
                                loaded=True,
                            ),
                            unsafe_allow_html=True,
                        )
                        cand_header_placeholder.markdown(
                            f"""
                            <div class="ds-panel-header">
                                <div class="ds-panel-title">{ICONS["users_sm"]} <span>Rescue Candidates ({len(manager.candidates)})</span></div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        cand_list_placeholder.markdown(
                            render_candidate_cards_html(manager.candidates, max_items=3),
                            unsafe_allow_html=True,
                        )

                        # Sample timeline every few processed frames so the chart stays smooth and crisp
                        if processed_frames == 1 or processed_frames % 5 == 0:
                            mins, secs = divmod(int(elapsed_sec), 60)
                            timeline_points.append(
                                {
                                    "label": f"{mins}:{secs:02d}",
                                    "detections": frame_det_count,
                                    "confirmed": len(manager.candidates),
                                }
                            )
                            timeline_placeholder.plotly_chart(
                                build_observations_timeline(timeline_points),
                                use_container_width=True,
                                config={"displayModeBar": False},
                                key=f"live_timeline_{processed_frames}",
                            )
                            render_triage_summary(triage_placeholder, manager.candidates, f"live_{processed_frames}")

                        # Only refresh Leaflet map when candidate list changes so tiles remain smooth
                        if len(manager.candidates) != last_map_signature:
                            last_map_signature = len(manager.candidates)
                            render_map_widget(map_placeholder, manager.candidates, drone_lat, drone_lon, height_px=338)

            analysis_succeeded = True
        except Exception as exc:
            kpi_placeholder.markdown(
                render_kpi_row_html(
                    len(manager.candidates),
                    total_observations,
                    processed_frames,
                    len(manager.candidates),
                    "ERROR",
                ),
                unsafe_allow_html=True,
            )
            st.error(f"Video analysis failed: {exc}")

        if analysis_succeeded:
            duration_str = format_duration(duration_sec)
            result_record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "video_name": uploaded_video.name,
                "file_meta": file_meta,
                "duration_sec": duration_sec,
                "duration_str": duration_str,
                "processed_frames": processed_frames,
                "total_observations": total_observations,
                "rejected_vehicles": rejected_vehicles,
                "custom_available": detectors.custom_available,
                "candidates": manager.candidates,
                "last_frame_rgb": last_frame_rgb,
                "timeline": timeline_points,
            }
            st.session_state["last_result"] = result_record
            st.session_state["analysis_history"].insert(
                0,
                {
                    "Timestamp": result_record["timestamp"],
                    "Video": result_record["video_name"],
                    "Frames Processed": processed_frames,
                    "Observations": total_observations,
                    "Candidates": len(manager.candidates),
                    "Vehicles Rejected": rejected_vehicles,
                },
            )
            last_result = result_record

            kpi_placeholder.markdown(
                render_kpi_row_html(
                    survivor_candidates=len(manager.candidates),
                    human_observations=total_observations,
                    frames_processed=processed_frames,
                    confirmed_candidates=len(manager.candidates),
                    status_text="COMPLETE",
                ),
                unsafe_allow_html=True,
            )
            progress_placeholder.markdown(
                render_progress_strip_html(
                    video_name=uploaded_video.name,
                    video_meta=f"{file_meta} • {duration_str}",
                    progress_pct=100,
                    progress_detail=f"Analysis complete ({processed_frames:,} frames processed | {rejected_vehicles:,} vehicles filtered)",
                    loaded=True,
                ),
                unsafe_allow_html=True,
            )
            playback_placeholder.markdown(
                render_playback_bar_html(duration_sec, duration_sec, 100, playing=False),
                unsafe_allow_html=True,
            )
            render_map_widget(map_placeholder, manager.candidates, drone_lat, drone_lon, height_px=338)
            render_triage_summary(triage_placeholder, manager.candidates, "final")
            timeline_placeholder.plotly_chart(
                build_observations_timeline(timeline_points),
                use_container_width=True,
                config={"displayModeBar": False},
                key="final_timeline",
            )
            st.success(
                f"Flight analysis complete for `{uploaded_video.name}`. "
                "AI recommendations remain subject to human verification."
            )

    else:
        # Render idle / last-completed Dashboard panels
        candidates_to_show = last_result["candidates"] if last_result else {}
        if last_result is not None and last_result["last_frame_rgb"] is not None:
            video_placeholder.image(last_result["last_frame_rgb"], channels="RGB", use_container_width=True)
            playback_placeholder.markdown(
                render_playback_bar_html(
                    last_result.get("duration_sec", 0.0),
                    last_result.get("duration_sec", 0.0),
                    100,
                    playing=False,
                ),
                unsafe_allow_html=True,
            )
        else:
            video_placeholder.markdown(
                f"""
                <div class="ds-video-empty">
                    <div>{ICONS["drone"]}</div>
                    <h4>Drone Feed Standby</h4>
                    <p>Upload recorded aerial search-and-rescue footage in the <strong>Actions</strong> panel and select <strong>Run Analysis</strong> to stream live annotated detections.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            playback_placeholder.markdown(
                render_playback_bar_html(0.0, 0.0, 0, playing=False),
                unsafe_allow_html=True,
            )

        render_map_widget(map_placeholder, candidates_to_show, drone_lat, drone_lon, height_px=338)
        cand_list_placeholder.markdown(
            render_candidate_cards_html(candidates_to_show, max_items=3),
            unsafe_allow_html=True,
        )
        render_triage_summary(triage_placeholder, candidates_to_show, "idle")
        timeline_placeholder.plotly_chart(
            build_observations_timeline(last_result["timeline"] if last_result else []),
            use_container_width=True,
            config={"displayModeBar": False},
            key="idle_timeline",
        )

# ── ANALYSIS TAB ──────────────────────────────────────────────────────────────
elif active_tab == "Analysis":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)
    if last_result is None:
        st.info("No completed analysis yet. Switch to **Dashboard**, upload drone footage, and click **Run Analysis**.")
    else:
        st.markdown(
            render_kpi_row_html(
                len(last_result["candidates"]),
                last_result["total_observations"],
                last_result["processed_frames"],
                len(last_result["candidates"]),
                "COMPLETE",
            ),
            unsafe_allow_html=True,
        )
        a_col1, a_col2 = st.columns([1.4, 1.0], gap="medium")
        with a_col1:
            with st.container(border=True):
                st.markdown(
                    f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["play_box"]} <span>Last Annotated Frame — {last_result["video_name"]}</span></div></div>',
                    unsafe_allow_html=True,
                )
                if last_result["last_frame_rgb"] is not None:
                    st.image(last_result["last_frame_rgb"], channels="RGB", use_container_width=True)
        with a_col2:
            with st.container(border=True):
                st.markdown(
                    f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["chart"]} <span>Observations Timeline</span></div></div>',
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    build_observations_timeline(last_result.get("timeline", [])),
                    use_container_width=True,
                    config={"displayModeBar": False},
                    key="analysis_tab_timeline",
                )
                st.caption(
                    f"Vehicle-like detections rejected: {last_result['rejected_vehicles']:,} | "
                    f"Custom detector: {'Active' if last_result['custom_available'] else 'Fallback Only'}"
                )

    if st.session_state["analysis_history"]:
        with st.container(border=True):
            st.markdown(
                f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["layers"]} <span>Detection History</span></div></div>',
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(st.session_state["analysis_history"]), use_container_width=True, hide_index=True)

# ── CANDIDATES TAB ────────────────────────────────────────────────────────────
elif active_tab == "Candidates":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)
    candidates = last_result["candidates"] if last_result else {}
    with st.container(border=True):
        st.markdown(
            f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["users_sm"]} <span>Prioritised Rescue Candidates ({len(candidates)})</span></div></div>',
            unsafe_allow_html=True,
        )
        if not candidates:
            st.warning("No confirmed survivor candidates yet. Run a flight analysis on the Dashboard to identify repeated detections.")
        else:
            for candidate_id, candidate in sorted(
                candidates.items(), key=lambda item: item[1]["triage_score"], reverse=True
            ):
                with st.expander(
                    f"{candidate_id} — {candidate['priority']} PRIORITY — {candidate['max_confidence']:.1%} confidence",
                    expanded=True,
                ):
                    ev_col, det_col = st.columns([1, 2.2])
                    with ev_col:
                        if candidate["evidence"] is not None:
                            st.image(
                                candidate["evidence"],
                                caption=f"Best evidence crop ({candidate_id})",
                                use_container_width=True,
                            )
                    with det_col:
                        st.write(f"**Detector:** `{candidate['source']}`  |  **Track ID:** `{candidate['track_id']}`")
                        st.write(
                            f"**Repeated observations:** `{candidate['observations']}`  |  "
                            f"**Triage score:** `{candidate['triage_score']:.2f}`"
                        )
                        st.write(f"**Estimated GPS (approx.):** `{candidate['latitude']:.6f}, {candidate['longitude']:.6f}`")
                        st.warning("AI recommendation only. Confirm visually and operationally before dispatch.")

# ── MAP TAB ───────────────────────────────────────────────────────────────────
elif active_tab == "Map":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)
    candidates = last_result["candidates"] if last_result else {}
    with st.container(border=True):
        st.markdown(
            f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["map_pin"]} <span>Full-Scale Interactive Rescue Map</span></div></div>',
            unsafe_allow_html=True,
        )
        components.html(
            render_leaflet_map_html(candidates, drone_lat, drone_lon, height_px=540),
            height=548,
            scrolling=False,
        )
    if candidates:
        rows = [
            {
                "Candidate": cid,
                "Priority": cand["priority"],
                "Confidence": f"{cand['max_confidence']:.1%}",
                "Observations": cand["observations"],
                "Triage Score": round(cand["triage_score"], 3),
                "Detector": cand["source"],
                "Latitude": round(cand["latitude"], 6),
                "Longitude": round(cand["longitude"], 6),
            }
            for cid, cand in sorted(candidates.items(), key=lambda item: item[1]["triage_score"], reverse=True)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── REPORTS TAB ───────────────────────────────────────────────────────────────
elif active_tab == "Reports":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)
    candidates = last_result["candidates"] if last_result else {}
    rep_col1, rep_col2 = st.columns([1.15, 1.0], gap="medium")
    with rep_col1:
        with st.container(border=True):
            st.markdown(
                f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["chart"]} <span>Triage Report &amp; Exports</span></div></div>',
                unsafe_allow_html=True,
            )
            report_md = generate_triage_report(last_result, telemetry_ctx)
            st.markdown(report_md)
            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "↓ Export GeoJSON",
                    data=to_geojson(candidates),
                    file_name="survivor_triage.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                    key="reports_export_geojson",
                )
            with b2:
                st.download_button(
                    "▤ Download Markdown Report",
                    data=report_md,
                    file_name="survivor_triage_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="reports_export_md",
                )
    with rep_col2:
        with st.container(border=True):
            st.markdown(
                f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["layers"]} <span>GeoJSON Payload Preview</span></div></div>',
                unsafe_allow_html=True,
            )
            st.code(to_geojson(candidates), language="json")

# ── SETTINGS TAB ──────────────────────────────────────────────────────────────
elif active_tab == "Settings":
    st.markdown(render_hero_banner_html(detector_badge), unsafe_allow_html=True)
    s_col1, s_col2 = st.columns(2, gap="medium")
    with s_col1:
        with st.container(border=True):
            st.markdown(
                f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["cpu"]} <span>Detection Models &amp; Thresholds</span></div></div>',
                unsafe_allow_html=True,
            )
            st.write(f"- **Primary SAR Model:** `{detectors.primary_path.name if detectors and detectors.primary_path else 'Not found'}`")
            st.write(f"- **Fallback Person Model:** `yolo11s.pt` ({'Loaded' if detectors and detectors.fallback else 'Unavailable'})")
            st.write(f"- **Vehicle Filter Model:** `yolo11n.pt` ({'Loaded' if detectors and detectors.vehicle else 'Unavailable'})")
            st.write(f"- **Compute Device:** `{selected_device_label}`")
            st.divider()
            st.write(f"- Custom SAR confidence threshold: `{CUSTOM_CONFIDENCE}`")
            st.write(f"- Fallback COCO person threshold: `{FALLBACK_CONFIDENCE}`")
            st.write(f"- Vehicle filter confidence / overlap: `{VEHICLE_CONFIDENCE}` / `{VEHICLE_OVERLAP}`")
            st.write(f"- Duplicate suppression overlap: `{DUPLICATE_OVERLAP}`")
            st.write(f"- Candidate confirmation threshold: `{MIN_OBSERVATIONS}` observations")
    with s_col2:
        with st.container(border=True):
            st.markdown(
                f'<div class="ds-panel-header"><div class="ds-panel-title">{ICONS["telemetry"]} <span>Geolocation &amp; Responsible Use</span></div></div>',
                unsafe_allow_html=True,
            )
            st.write("- **Camera Projection:** Nadir-facing flat-terrain estimate using bounding-box bottom-center.")
            st.write("- **Field of View:** `78.0°` horizontal / `50.0°` vertical.")
            st.write("- **GeoJSON Review Status:** `REQUIRES HUMAN REVIEW`.")
            st.info(
                "Every marker is an AI recommendation. Human responders must verify video evidence, "
                "telemetry, and local incident-command conditions before acting."
            )
