"""SENTINEL Operations Dashboard — Professional SOC UI with Global English / Arabic Switcher.

Start with:
  streamlit run frontend/dashboard.py --server.address 127.0.0.1 --server.port 8501
"""
from __future__ import annotations

from datetime import date, datetime, time as dt_time, timezone
import html
import json
from pathlib import Path
import sys
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api import ApiError, Client, seg
from frontend.i18n import t
from frontend.rag import answer as rag_answer, generate_draft_timeline


st.set_page_config(
    page_title="SENTINEL Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global Language State (English by default, optional switch to Arabic anywhere)
# ---------------------------------------------------------------------------
if "ui_lang" not in st.session_state:
    st.session_state["ui_lang"] = "en"


def lang() -> str:
    return "ar" if st.session_state.get("ui_lang") == "ar" else "en"


def tr(key: str, **kw) -> str:
    return t(key, lang(), **kw)


def inject_soc_theme(current_lang: str) -> None:
    is_rtl = current_lang == "ar"
    direction_css = (
        """
        .stMainBlockContainer, [data-testid="stSidebar"] {
            direction: rtl;
            text-align: right;
        }
        [data-testid="stPlotlyChart"], .stCode, pre, code {
            direction: ltr !important;
            text-align: left !important;
        }
        """
        if is_rtl
        else """
        .stMainBlockContainer, [data-testid="stSidebar"] {
            direction: ltr;
            text-align: left;
        }
        """
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Cairo:wght@400;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: {'"Cairo", "Inter", sans-serif' if is_rtl else '"Inter", "Cairo", sans-serif'};
        }}

        /* Deep Navy SOC Canvas */
        .stApp {{
            background: radial-gradient(circle at 12% 10%, #111c33 0%, #070d19 48%, #050912 100%);
            color: #e2e8f0;
        }}
        .block-container {{
            padding-top: 2.85rem;
            padding-bottom: 2.5rem;
            max-width: 1520px;
        }}

        /* Sidebar Styling */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0b1324 0%, #080e1c 100%);
            border-inline-end: 1px solid rgba(56, 189, 248, 0.16);
        }}
        .sentinel-brand {{
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.16) 0%, rgba(16, 185, 129, 0.08) 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.9rem;
        }}
        .sentinel-brand-title {{
            font-size: 1.2rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            color: #f8fafc;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .sentinel-brand-sub {{
            font-size: 0.76rem;
            color: #94a3b8;
            margin-top: 0.22rem;
        }}
        .sentinel-live-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: #10b981;
            box-shadow: 0 0 10px #10b981;
        }}

        /* Hero Page Header */
        .soc-hero {{
            background: linear-gradient(125deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 34, 64, 0.86) 60%, rgba(14, 165, 233, 0.14) 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 16px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        }}
        .soc-hero-kicker {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #38bdf8;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .soc-hero-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            line-height: 1.25;
        }}
        .soc-hero-sub {{
            font-size: 0.9rem;
            color: #94a3b8;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }}

        /* Elevated KPI Metric Cards */
        [data-testid="stMetric"] {{
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(15, 23, 42, 0.72) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 2px solid #38bdf8;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.35);
        }}
        [data-testid="stMetricLabel"] {{
            color: #94a3b8 !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            white-space: normal !important;
            overflow: visible !important;
        }}
        [data-testid="stMetricLabel"] > div, [data-testid="stMetricLabel"] p {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            line-height: 1.25 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: #f8fafc !important;
            font-size: 1.42rem !important;
            font-weight: 700 !important;
        }}
        [data-testid="stMetricValue"] > div {{
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            text-overflow: unset !important;
        }}

        /* Section Cards & Answer Box */
        .soc-section-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #e2e8f0;
            margin: 0.75rem 0 0.5rem 0;
            padding-inline-start: 0.65rem;
            border-inline-start: 3px solid #38bdf8;
        }}
        .soc-answer-card {{
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.95) 0%, rgba(17, 24, 39, 0.92) 100%);
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin: 0.75rem 0;
            line-height: 1.7;
            font-size: 0.98rem;
            color: #f1f5f9;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.4);
        }}
        .soc-user-card {{
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
            font-size: 0.8rem;
            color: #cbd5e1;
            margin-top: 0.6rem;
            margin-bottom: 0.6rem;
        }}

        /* Primary Buttons */
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 100%);
            border: 1px solid rgba(125, 211, 252, 0.35);
            color: #ffffff;
            font-weight: 600;
            border-radius: 10px;
            box-shadow: 0 4px 14px rgba(14, 165, 233, 0.28);
        }}
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #0369a1 0%, #0284c7 100%);
            box-shadow: 0 6px 18px rgba(14, 165, 233, 0.42);
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 500;
        }}

        /* Login Card */
        .soc-login-card {{
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.94) 0%, rgba(17, 34, 64, 0.88) 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1rem;
            box-shadow: 0 18px 40px rgba(2, 6, 23, 0.55);
        }}

        /* Dataframes & Expanders */
        [data-testid="stDataFrame"], [data-testid="stExpander"] {{
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }}

        {direction_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_language_switcher(location: str = "sidebar") -> None:
    """Render an optional English (default) / Arabic toggle accessible on every page."""
    options = ["en", "ar"]
    current_idx = 0 if lang() == "en" else 1
    labels = {"en": "EN · English", "ar": "AR · العربية"}

    if location == "sidebar":
        chosen = st.sidebar.radio(
            tr("language_label"),
            options,
            index=current_idx,
            format_func=lambda x: labels[x],
            horizontal=True,
            key="lang_toggle_sidebar",
        )
    else:
        chosen = st.radio(
            tr("language_label"),
            options,
            index=current_idx,
            format_func=lambda x: labels[x],
            horizontal=True,
            key=f"lang_toggle_{location}",
        )

    if chosen != st.session_state["ui_lang"]:
        st.session_state["ui_lang"] = chosen
        st.rerun()


def render_hero(icon: str, kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="soc-hero">
            <div class="soc-hero-kicker">{html.escape(kicker)}</div>
            <div class="soc-hero-title">{icon} {html.escape(title)}</div>
            <p class="soc-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str) -> None:
    st.markdown(f'<div class="soc-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#e2e8f0", size=12),
        title=dict(font=dict(size=13), x=0.02, xanchor="left"),
        height=height,
        margin=dict(l=20, r=20, t=54, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# Apply global SOC theme immediately
inject_soc_theme(lang())
api: Client = st.session_state.setdefault("api", Client())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def table(rows: list[dict[str, Any]], empty: Optional[str] = None):
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info(empty or tr("no_records"))


def paged(path: str, **filters):
    off = st.number_input(tr("offset"), min_value=0, step=50, key=f"off_{path}")
    data = api.get(path, limit=50, offset=int(off), **filters)
    st.caption(tr("total_records", total=data["total"]))
    table(data["items"])
    return data["items"]


def pick(label: str, rows: list[dict[str, Any]], key: str, fmt=None):
    if not rows:
        return None
    opts = [r[key] for r in rows]
    return st.selectbox(label, opts, index=None, format_func=fmt or (lambda x: str(x)))


def _discover_local_runs() -> list[Path]:
    runs_dir = PROJECT_ROOT / "runs"
    if not runs_dir.is_dir():
        return []
    return sorted([p for p in runs_dir.iterdir() if p.is_dir() and (p / "summary.json").exists()], reverse=True)


def _read_video_frame(video_path: Path, sec: float):
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(sec * fps))))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, round(h * 960 / w)))
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Sign-In Gate (English default + optional Arabic toggle right on Login screen)
# ---------------------------------------------------------------------------
if not api.tokens:
    top_l, top_r = st.columns([3, 1])
    with top_r:
        render_language_switcher("login")

    c_pad1, c_main, c_pad2 = st.columns([1, 2.2, 1])
    with c_main:
        st.markdown(
            f"""
            <div class="soc-login-card">
                <div class="soc-hero-kicker">{html.escape(tr("kicker_login"))}</div>
                <div class="soc-hero-title">🛡️ {html.escape(tr("login_title"))}</div>
                <p class="soc-hero-sub">{html.escape(tr("login_subtitle"))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            sso = api.get("/auth/sso/status")
            if sso.get("configured"):
                st.info(tr("sso_configured", provider=sso.get("provider")))
            else:
                st.caption(tr("sso_unconfigured"))
        except ApiError:
            st.caption(tr("backend_hint"))

        with st.form("login"):
            u = st.text_input(tr("username"))
            p = st.text_input(tr("password"), type="password")
            c = st.text_input(tr("mfa_code_opt"))
            if st.form_submit_button(tr("sign_in_btn"), type="primary", use_container_width=True):
                try:
                    api.login(u, p, c)
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))
    st.stop()


# ---------------------------------------------------------------------------
# Page 1: Main Dashboard
# ---------------------------------------------------------------------------
def page_dashboard():
    render_hero("📊", tr("kicker_soc"), tr("dash_hero_title"), tr("dash_hero_sub"))

    cams = api.get("/cameras", limit=200)["items"] if "cameras:read" in perms else []
    ev_resp = api.get("/events", limit=200) if "events:read" in perms else {"items": [], "total": 0}
    ev_items = ev_resp["items"]
    case_resp = api.get("/cases", limit=200) if "cases:read" in perms else {"items": [], "total": 0}
    case_items = case_resp["items"]

    online_cams = sum(1 for c in cams if c.get("status") == "online")
    pending_ev = sum(1 for e in ev_items if e.get("review_state") == "pending")
    confirmed_ev = sum(1 for e in ev_items if e.get("review_state") == "confirmed")
    gap_ev = sum(1 for e in ev_items if e.get("coverage_gaps"))
    open_cases = sum(1 for c in case_items if c.get("status") in ("open", "in_review"))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(tr("kpi_cameras"), f"{online_cams} / {len(cams)}")
    k2.metric(tr("kpi_events"), ev_resp["total"])
    k3.metric(tr("kpi_pending"), pending_ev)
    k4.metric(tr("kpi_confirmed"), confirmed_ev)
    k5.metric(tr("kpi_cases"), f"{open_cases} / {case_resp['total']}")

    if "vms:read" in perms:
        vms = api.get("/vms/health")
        if vms.get("is_mock"):
            st.warning(tr("mock_vms_warn", adapter=vms.get("adapter"), message=vms.get("message")))
        else:
            st.success(tr("vms_connected", adapter=vms.get("adapter"), status=vms.get("status")))

    col_left, col_right = st.columns(2)
    with col_left:
        section_header(tr("cam_health_overview"))
        if cams:
            health_rows = []
            for cam in cams[:20]:
                try:
                    h = api.get(f"/cameras/{seg(cam['camera_id'])}/health")
                except ApiError:
                    h = {}
                health_rows.append(
                    {
                        "camera_id": cam["camera_id"],
                        "site_id": cam.get("site_id", "default"),
                        "state": h.get("state", cam.get("status")),
                        "clock_sync_verified": h.get("clock_sync_verified", cam.get("clock_sync_verified", False)),
                        "snapshot_fresh": h.get("bridge_snapshot_fresh"),
                        "tracker_epoch": h.get("tracker_epoch"),
                        "gaps": len(h.get("gap_intervals") or []),
                    }
                )
            table(health_rows)
        else:
            st.info(tr("no_cameras"))

    with col_right:
        section_header(tr("event_stats"))
        if ev_items:
            df_ev = pd.DataFrame(ev_items)
            counts = df_ev.groupby(["event_type", "review_state"]).size().reset_index(name="count")
            fig = px.bar(
                counts,
                x="event_type",
                y="count",
                color="review_state",
                barmode="group",
                color_discrete_map={
                    "confirmed": "#10b981",
                    "pending": "#38bdf8",
                    "uncertain": "#f59e0b",
                    "rejected": "#ef4444",
                },
                title=tr("event_stats_chart", gaps=gap_ev),
            )
            st.plotly_chart(style_plotly(fig, height=300), use_container_width=True)
        else:
            st.info(tr("no_events"))

    st.divider()
    section_header(tr("case_search_title"))
    search_q = st.text_input(
        tr("case_search_title"),
        placeholder=tr("case_search_placeholder"),
        label_visibility="collapsed",
        key="dash_case_search",
    )
    filtered_cases = case_items
    if search_q.strip():
        needle = search_q.strip().lower()
        filtered_cases = [
            c
            for c in case_items
            if needle in str(c.get("case_id", "")).lower()
            or needle in str(c.get("title", "")).lower()
            or needle in str(c.get("site_id", "")).lower()
            or needle in str(c.get("status", "")).lower()
            or needle in str(c.get("description", "")).lower()
        ]
    table(
        [
            {
                "case_id": c["case_id"],
                "title": c["title"],
                "site_id": c["site_id"],
                "status": c["status"],
                "priority": c["priority"],
                "linked_events": len(c.get("event_ids") or []),
                "updated_at": c.get("updated_at"),
            }
            for c in filtered_cases
        ],
        empty=tr("no_cases_match"),
    )


# ---------------------------------------------------------------------------
# Page 2: Multi-Camera Viewer
# ---------------------------------------------------------------------------
def page_multicamera_viewer():
    render_hero("🎥", tr("kicker_viewer"), tr("viewer_hero_title"), tr("viewer_hero_sub"))

    cams = api.get("/cameras", limit=200)["items"] if "cameras:read" in perms else []
    tracks = api.get("/tracks", limit=200)["items"] if "tracks:read" in perms else []

    cam_ids = [c["camera_id"] for c in cams]
    selected_cams = st.multiselect(tr("select_cameras"), cam_ids, default=cam_ids[:3])
    gap_rows: list[dict[str, Any]] = []
    any_unverified_clock = False
    for cid in selected_cams:
        try:
            h = api.get(f"/cameras/{seg(cid)}/health")
        except ApiError:
            continue
        if not h.get("clock_sync_verified"):
            any_unverified_clock = True
        for g in h.get("gap_intervals") or []:
            gap_rows.append(
                {
                    "camera_id": cid,
                    "type": g.get("type", "coverage_gap"),
                    "start": g.get("start_timestamp", g.get("start_sec", 0.0)),
                    "end": g.get("end_timestamp", g.get("end_sec", 0.0)),
                    "duration_s": g.get("duration_seconds", g.get("duration_sec", 0.0)),
                    "epoch": g.get("stream_epoch", h.get("tracker_epoch")),
                }
            )

    if any_unverified_clock:
        st.warning(tr("clock_unverified_warn"))

    if gap_rows:
        st.error(tr("gaps_highlighted", count=len(gap_rows)))
        table(gap_rows)
        fig_gap = go.Figure()
        for idx, g in enumerate(gap_rows):
            fig_gap.add_trace(
                go.Scatter(
                    x=[g["start"], g["end"]],
                    y=[g["camera_id"], g["camera_id"]],
                    mode="lines+markers",
                    line={"width": 12, "color": "#ef4444"},
                    marker={"size": 9, "color": "#fca5a5"},
                    name=f"Gap #{idx + 1} ({g['camera_id']})",
                )
            )
        fig_gap.update_layout(title=tr("gaps_chart_title"), xaxis_title="Timestamp (s)", yaxis_title="Camera")
        st.plotly_chart(style_plotly(fig_gap, height=240), use_container_width=True)
    elif selected_cams:
        st.success(tr("no_gaps_ok"))

    if selected_cams:
        cam_tracks = [t_row for t_row in tracks if t_row.get("camera_id") in selected_cams]
        section_header(tr("active_segments"))
        table(
            [
                {
                    "segment_id": r["segment_id"],
                    "camera_id": r["camera_id"],
                    "tracker_epoch": r["tracker_epoch"],
                    "local_track_id": r["local_track_id"],
                    "start_sec": r["start_sec"],
                    "end_sec": r["end_sec"],
                    "coverage_state": r["coverage_state"],
                    "identity_verified": r["identity_verified"],
                }
                for r in cam_tracks
            ],
            empty=tr("no_segments"),
        )

    st.divider()
    section_header(tr("sync_clips_title"))
    runs = _discover_local_runs()
    if not runs:
        st.info(tr("no_local_runs"))
        return

    chosen_run = st.selectbox(tr("select_run"), runs, format_func=lambda p: p.name)
    summary = json.loads((chosen_run / "summary.json").read_text(encoding="utf-8"))
    run_cams = summary.get("cameras") or []
    view_cams = st.multiselect(tr("select_sync_cams"), run_cams, default=run_cams[:3], key="mc_run_cams")

    obs_path = chosen_run / "observations.json"
    observations = json.loads(obs_path.read_text(encoding="utf-8")) if obs_path.is_file() else []
    min_t = min((float(o.get("time", 0.0)) for o in observations), default=0.0)
    max_t = max((float(o.get("time", 0.0)) for o in observations), default=max(min_t + 10.0, 10.0))

    sync_t = st.slider(
        tr("sync_slider"),
        min_value=float(min_t),
        max_value=float(max(max_t, min_t + 0.5)),
        value=float(min_t),
        step=0.2,
    )
    if view_cams:
        cols = st.columns(len(view_cams))
        for idx, cam_name in enumerate(view_cams):
            vid_global = chosen_run / "videos_global" / f"{cam_name}.mp4"
            vid_local = chosen_run / "videos" / f"{cam_name}.mp4"
            source_vid = vid_global if vid_global.is_file() else vid_local
            rel_obs = [
                o
                for o in observations
                if o.get("camera") == cam_name and abs(float(o.get("time", 0.0)) - sync_t) <= 0.25
            ]
            rel_sec = max(0.0, sync_t - float((summary.get("settings") or {}).get("start_sec", 0.0)))
            frame = _read_video_frame(source_vid, rel_sec)
            if frame is not None:
                ids_txt = ", ".join(sorted({f"L{o['local_id']}({o.get('global_id', '?')})" for o in rel_obs})) or "none"
                cols[idx].image(frame, caption=f"{cam_name} | t={sync_t:.1f}s | Tracks: {ids_txt}", use_container_width=True)
            else:
                cols[idx].info(tr("clip_unavailable", cam=cam_name, t=sync_t))

    montage = chosen_run / "multi_camera_monitor.mp4"
    if montage.is_file():
        with st.expander(f"▶️ {tr('montage_expander')}"):
            st.video(str(montage))


# ---------------------------------------------------------------------------
# Page 3: Case Timeline
# ---------------------------------------------------------------------------
def page_case_timeline():
    render_hero("🗂️", tr("kicker_cases"), tr("cases_hero_title"), tr("cases_hero_sub"))

    f1, f2 = st.columns([1, 2])
    status_f = f1.selectbox(tr("filter_status"), ["", "open", "in_review", "closed", "archived"], key="case_status_f")
    search_txt = f2.text_input(tr("search_case"), key="case_search_txt")

    if "cases:write" in perms:
        with st.expander(f"➕ {tr('create_case_exp')}"):
            with st.form("create_case_form"):
                c_title = st.text_input(tr("case_title_lbl"))
                cc1, cc2 = st.columns(2)
                c_site = cc1.text_input(tr("site_id_lbl"), value=(me["allowed_sites"][0] if me.get("allowed_sites") else "default"))
                c_prio = cc2.selectbox(tr("priority_lbl"), ["low", "medium", "high", "critical"], index=1)
                c_desc = st.text_area(tr("desc_lbl"))
                c_hold = st.checkbox(tr("legal_hold_lbl"), value=False)
                if st.form_submit_button(tr("create_case_btn"), type="primary") and c_title.strip():
                    created = api.post(
                        "/cases",
                        {
                            "title": c_title.strip(),
                            "site_id": c_site.strip() or "default",
                            "priority": c_prio,
                            "description": c_desc.strip(),
                            "metadata": {"legal_hold": bool(c_hold)},
                        },
                    )
                    st.success(tr("case_created_ok", cid=created["case_id"]))
                    st.rerun()

    rows = api.get("/cases", status=status_f or None, limit=100)["items"]
    if search_txt.strip():
        needle = search_txt.strip().lower()
        rows = [r for r in rows if needle in r["title"].lower() or needle in r["case_id"].lower()]
    table(rows)

    cid = pick(
        tr("inspect_case_lbl"),
        rows,
        "case_id",
        fmt=lambda x: f"{x} — {next((r['title'] for r in rows if r['case_id'] == x), '')}",
    )
    if not cid:
        return

    case = api.get(f"/cases/{seg(cid)}")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.metric(tr("case_id_metric"), case["case_id"])
    c2.metric(tr("site_id_lbl"), case["site_id"])
    c3.metric(tr("status_metric"), case["status"].upper())
    c4.metric(tr("priority_lbl"), case["priority"].upper())

    if "cases:write" in perms:
        with st.expander(tr("edit_case_exp")):
            col_u1, col_u2 = st.columns(2)
            statuses = ["open", "in_review", "closed", "archived"]
            prios = ["low", "medium", "high", "critical"]
            new_status = col_u1.selectbox(tr("update_status_lbl"), statuses, index=statuses.index(case["status"]))
            new_prio = col_u2.selectbox(tr("update_prio_lbl"), prios, index=prios.index(case["priority"]))
            if st.button(tr("save_case_btn"), type="primary"):
                api.patch(f"/cases/{seg(cid)}", {"status": new_status, "priority": new_prio})
                st.success(tr("case_updated_ok"))
                st.rerun()
            avail_evs = api.get("/events", site_id=case["site_id"], limit=100)["items"]
            unlinked = [e["event_id"] for e in avail_evs if e["event_id"] not in (case.get("event_ids") or [])]
            if unlinked:
                to_link = st.selectbox(tr("link_event_lbl"), unlinked)
                if st.button(tr("link_event_btn")):
                    api.post(f"/cases/{seg(cid)}/events/{seg(to_link)}")
                    st.success(tr("event_linked_ok", eid=to_link))
                    st.rerun()

    timeline_rows: list[dict[str, Any]] = []
    candidate_links: list[dict[str, Any]] = []
    evidence_list: list[dict[str, Any]] = []

    for eid in case.get("event_ids") or []:
        try:
            tl = api.get(f"/events/{seg(eid)}/timeline")
        except ApiError:
            continue
        ev = tl["event"]
        iv = ev.get("observed_interval") or {}
        timeline_rows.append(
            {
                "start_sec": float(iv.get("start_sec") or 0.0),
                "end_sec": float(iv.get("end_sec", iv.get("start_sec") or 0.0)),
                "event_id": ev["event_id"],
                "event_type": ev["event_type"],
                "camera_id": ev["camera_id"],
                "zone_id": ev.get("zone_id") or "-",
                "segment_id": ev.get("segment_id") or "-",
                "review_state": ev["review_state"],
                "quality_state": ev["quality_state"],
                "coverage_gaps": len(ev.get("coverage_gaps") or []),
                "identity_verified": ev["identity_verified"],
                "description": ev.get("description", ""),
            }
        )
        for cand in ev.get("related_candidate_links") or []:
            candidate_links.append({"event_id": ev["event_id"], **cand})
        for evd in tl.get("evidence") or []:
            evidence_list.append({"event_id": ev["event_id"], **evd})

    timeline_rows.sort(key=lambda r: (r["start_sec"], r["event_id"]))
    section_header(tr("chrono_timeline"))
    if timeline_rows:
        fig = go.Figure()
        colors = {"confirmed": "#10b981", "rejected": "#ef4444", "uncertain": "#f59e0b", "pending": "#38bdf8"}
        for r in timeline_rows:
            x0, x1 = r["start_sec"], max(r["end_sec"], r["start_sec"] + 0.5)
            fig.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[r["camera_id"], r["camera_id"]],
                    mode="lines+markers",
                    line={"width": 11, "color": colors.get(r["review_state"], "#94a3b8")},
                    marker={"size": 9},
                    name=f"{r['event_id']} ({r['review_state']})",
                    hovertemplate=f"{r['event_id']} | {r['event_type']} | {r['review_state']}<br>{r['start_sec']}s → {r['end_sec']}s<extra></extra>",
                )
            )
        fig.update_layout(title=tr("chrono_chart_title"), xaxis_title="Observed Time (s)", yaxis_title="Camera")
        st.plotly_chart(style_plotly(fig, height=300), use_container_width=True)
        table(timeline_rows)
    else:
        st.info(tr("no_linked_events"))

    section_header(tr("evidence_refs_title"))
    if "evidence:read" in perms:
        table(
            [
                {
                    "evidence_id": v["evidence_id"],
                    "event_id": v["event_id"],
                    "camera_id": v["camera_id"],
                    "status": v["status"],
                    "available": v.get("available"),
                    "clip_interval": json.dumps(v.get("clip_interval") or {}),
                    "expires_at": v.get("expires_at") or "not set",
                    "unavailability_reason": v.get("unavailability_reason") or "",
                }
                for v in evidence_list
            ],
            empty=tr("no_evidence_case"),
        )
    else:
        st.info(tr("no_evidence_perm"))

    section_header(tr("track_links_title"))
    if candidate_links:
        table(candidate_links)
    else:
        runs = _discover_local_runs()
        local_cands: list[dict[str, Any]] = []
        if runs and (runs[0] / "candidates.csv").is_file():
            try:
                df_c = pd.read_csv(runs[0] / "candidates.csv")
                if not df_c.empty:
                    local_cands = df_c.to_dict(orient="records")
            except Exception:
                local_cands = []
        if local_cands:
            st.caption(tr("local_cands_note", run=runs[0].name))
            table(local_cands)
        else:
            st.info(tr("no_track_links"))


# ---------------------------------------------------------------------------
# Page 4: Reviewer Workflow
# ---------------------------------------------------------------------------
def page_events_and_review():
    render_hero("✅", tr("kicker_review"), tr("review_hero_title"), tr("review_hero_sub"))

    c1, c2, c3, c4 = st.columns(4)
    site_f = c1.text_input(tr("site_id_lbl"))
    cam_f = c2.text_input(tr("camera_id_lbl"))
    state_f = c3.selectbox(tr("review_state_lbl"), ["", "pending", "confirmed", "rejected", "uncertain"])
    type_f = c4.text_input(tr("event_type_lbl"))

    d1, d2, d3 = st.columns(3)
    use_dates = d1.checkbox(tr("filter_dates_lbl"), value=False)
    after_iso = None
    before_iso = None
    if use_dates:
        start_d = d2.date_input(tr("created_after_lbl"), value=date.today())
        end_d = d3.date_input(tr("created_before_lbl"), value=date.today())
        after_iso = datetime.combine(start_d, dt_time.min, tzinfo=timezone.utc).isoformat()
        before_iso = datetime.combine(end_d, dt_time.max, tzinfo=timezone.utc).isoformat()

    filters = dict(
        site_id=site_f or None,
        camera_id=cam_f or None,
        review_state=state_f or None,
        event_type=type_f or None,
        created_after=after_iso,
        created_before=before_iso,
    )
    items = paged("/events", **filters)

    if "events:export" in perms:
        ex1, ex2 = st.columns([1, 2])
        if ex1.button(tr("prep_export_btn")):
            st.session_state["prepared_event_export"] = json.dumps(api.get("/events/export", **filters), indent=2)
        if st.session_state.get("prepared_event_export"):
            ex2.download_button(
                tr("download_export_btn"),
                data=st.session_state["prepared_event_export"],
                file_name="sentinel_events_export.json",
                mime="application/json",
            )

    eid = pick(tr("select_event_lbl"), items, "event_id")
    if not eid:
        return

    tl = api.get(f"/events/{seg(eid)}/timeline")
    ev = tl["event"]
    if ev.get("identity_verified"):
        st.info(tr("id_verified_info"))
    else:
        st.warning(tr("id_unverified_warn"))

    if ev.get("coverage_gaps"):
        st.error(tr("ev_gaps_err", count=len(ev["coverage_gaps"])))

    with st.expander(tr("ev_meta_exp"), expanded=False):
        st.json(ev)

    if tl.get("segment"):
        with st.expander(tr("ev_seg_exp"), expanded=False):
            st.json(tl["segment"])

    section_header(tr("ev_evidence_hdr"))
    if "evidence:read" in perms:
        evs = tl.get("evidence") or []
        if evs:
            for v in evs:
                state_lbl = v["status"] if v.get("available") or v["status"] != "available" else "unavailable"
                st.write(
                    f"- `{v['evidence_id']}`: **{state_lbl}** "
                    f"(clip: `{v.get('clip_interval')}`, expires: `{v.get('expires_at') or 'not set'}`)"
                    + (f" — reason: `{v.get('unavailability_reason')}`" if v.get("unavailability_reason") else "")
                )
        else:
            st.info(tr("no_ev_evidence"))
    else:
        st.info(tr("no_evidence_perm"))

    section_header(tr("ev_history_hdr"))
    table(tl.get("reviews") or [], empty=tr("no_reviews_yet"))

    if "events:review" in perms:
        section_header(tr("submit_review_hdr"))
        with st.form("reviewer_decision_form"):
            decision = st.radio(tr("outcome_lbl"), ["confirmed", "rejected", "uncertain", "pending"], horizontal=True)
            reason = st.text_area(tr("reason_lbl"))
            if st.form_submit_button(tr("save_review_btn"), type="primary"):
                if not reason.strip():
                    st.error(tr("reason_required_err"))
                else:
                    api.post(f"/events/{seg(eid)}/review", {"review_state": decision, "note": reason.strip()})
                    st.success(tr("review_saved_ok", decision=decision, eid=eid))
                    st.rerun()


# ---------------------------------------------------------------------------
# Page 5: Read-Only Bilingual AI Assistant
# ---------------------------------------------------------------------------
def page_assistant():
    render_hero("🤖", tr("kicker_ai"), tr("ai_hero_title"), tr("ai_hero_sub"))

    cases_list = api.get("/cases", limit=200)["items"]
    col1, col2, col3 = st.columns([2, 1.3, 1])
    cid = col1.selectbox(
        tr("case_scope_lbl"),
        [None] + [c["case_id"] for c in cases_list],
        format_func=lambda x: tr("sop_only_opt") if x is None else f"{x} — {next((c['title'] for c in cases_list if c['case_id'] == x), '')}",
    )
    mode = col2.radio(
        tr("mode_lbl"),
        ["qa", "draft_timeline"],
        format_func=lambda m: tr("mode_qa") if m == "qa" else tr("mode_timeline"),
        horizontal=True,
    )
    retrieval_mode = col3.selectbox(tr("retrieval_lbl"), ["hybrid", "lexical", "semantic"], index=0)

    t1, t2, t3 = st.columns(3)
    use_range = t1.checkbox(tr("time_range_chk"), value=False, disabled=cid is None)
    start_s = t2.number_input(tr("start_sec_lbl"), min_value=0.0, value=0.0, step=5.0, disabled=not use_range)
    end_s = t3.number_input(tr("end_sec_lbl"), min_value=0.0, value=120.0, step=5.0, disabled=not use_range)
    allow_extractive = st.checkbox(tr("extractive_chk"), value=True)

    default_draft_idx = 1 if lang() == "ar" else 0
    q_lang = (
        st.radio(tr("draft_lang_lbl"), ["en", "ar"], index=default_draft_idx, horizontal=True)
        if mode == "draft_timeline"
        else lang()
    )
    question = (
        ""
        if mode == "draft_timeline"
        else st.text_input(tr("question_lbl"), max_chars=500, placeholder=tr("question_placeholder"))
    )

    run_btn_disabled = (mode == "draft_timeline" and cid is None) or (mode == "qa" and not question.strip())
    if st.button(tr("generate_btn"), type="primary", disabled=run_btn_disabled):
        try:
            if mode == "draft_timeline":
                res = generate_draft_timeline(
                    api.get,
                    cid,
                    language=q_lang,
                    start_sec=start_s if use_range else None,
                    end_sec=end_s if use_range else None,
                    allow_extractive_fallback=allow_extractive,
                )
            else:
                res = rag_answer(
                    api.get if cid else None,
                    cid,
                    question,
                    retrieval_mode=retrieval_mode,
                    start_sec=start_s if use_range else None,
                    end_sec=end_s if use_range else None,
                    allow_extractive_fallback=allow_extractive,
                )

            try:
                api.post(
                    "/system/assistant-audit",
                    {
                        "case_id": cid,
                        "status": res["status"],
                        "language": res.get("language", "en"),
                        "retrieval_mode": res.get("retrieval_mode", retrieval_mode),
                        "source_ids": [s["id"] for s in res.get("sources") or []],
                        "model_version": (res.get("provenance") or {}).get("model_version", "unknown"),
                        "index_version": (res.get("provenance") or {}).get("index_version", "unknown"),
                        "latency_ms": ((res.get("provenance") or {}).get("latency_ms") or {}).get("total_ms", 0.0),
                        "abstention_reason": res.get("abstention_reason"),
                    },
                )
            except ApiError:
                pass

            badge_map = {"answered": st.success, "partial": st.warning, "abstained": st.info}
            badge_map.get(res["status"], st.info)(
                tr("draft_status_badge", status=res["status"].upper(), mode=res["mode"], resp_lang=res["language"])
                + (f" | Reason: `{res['abstention_reason']}`" if res.get("abstention_reason") else "")
            )

            ans_dir = "rtl" if res.get("language") == "ar" else "ltr"
            ans_align = "right" if ans_dir == "rtl" else "left"
            safe_txt = html.escape(res["text"]).replace("\n", "<br>")
            st.markdown(
                f'<div class="soc-answer-card" dir="{ans_dir}" style="text-align:{ans_align};">{safe_txt}</div>',
                unsafe_allow_html=True,
            )

            if res.get("unresolved_questions"):
                st.warning(f"**{tr('unresolved_hdr')}:**\n" + "\n".join(f"- {u}" for u in res["unresolved_questions"]))

            if res.get("claims"):
                with st.expander(tr("verified_claims_exp", count=len(res["claims"]))):
                    table(res["claims"])

            lat = (res.get("provenance") or {}).get("latency_ms") or {}
            st.caption(
                f"Model: `{(res.get('provenance') or {}).get('model_version')}` | "
                f"Index: `{(res.get('provenance') or {}).get('index_version')}` | "
                f"Latency: total={lat.get('total_ms', 0)}ms (retrieval={lat.get('retrieval_ms', 0)}ms, "
                f"generation={lat.get('generation_ms', 0)}ms, verify={lat.get('verification_ms', 0)}ms)"
            )

            section_header(tr("permitted_sources_hdr"))
            for src in res.get("sources") or []:
                with st.expander(f"[{src['id']}] ({src.get('source_type', 'source')})"):
                    st.text(src["text"])
        except ApiError as exc:
            st.error(f"Authorization / API Error: {exc}")
        except Exception:
            st.error(tr("assistant_err"))


# ---------------------------------------------------------------------------
# Supporting Pages
# ---------------------------------------------------------------------------
def page_cameras():
    render_hero("📷", tr("kicker_cameras"), tr("cameras_hero_title"), tr("cameras_hero_sub"))
    if "vms:read" in perms:
        v = api.get("/vms/health")
        if v.get("is_mock"):
            st.warning(tr("mock_vms_warn", adapter=v.get("adapter"), message=v.get("message")))
        st.json(v, expanded=False)
    cid = pick(tr("inspect_cam_health"), paged("/cameras"), "camera_id")
    if cid:
        h = api.get(f"/cameras/{seg(cid)}/health")
        if not h.get("clock_sync_verified"):
            st.warning(tr("clock_unverified_warn"))
        if h.get("bridge_snapshot_fresh") is False:
            st.error(tr("stale_telemetry_err"))
        st.json(h)


def page_tracks():
    render_hero("🧭", tr("kicker_tracks"), tr("tracks_hero_title"), tr("tracks_hero_sub"))
    paged("/tracks", camera_id=st.text_input(tr("camera_id_lbl")))


def page_reviews():
    render_hero("📝", tr("kicker_reviews"), tr("reviews_hero_title"), tr("reviews_hero_sub"))
    paged("/reviews", event_id=st.text_input("Event ID"))


def page_audit():
    render_hero("📜", tr("kicker_audit"), tr("audit_hero_title"), tr("audit_hero_sub"))
    c1, c2, c3 = st.columns(3)
    actor_id = c1.text_input(tr("actor_id_lbl"))
    action = c2.text_input(tr("action_lbl"))
    res_type = c3.text_input(tr("res_type_lbl"))
    aid = int(actor_id) if actor_id.strip().isdigit() else None
    paged("/audit-logs", actor_id=aid, action=action or None, resource_type=res_type or None)


def page_outbox_and_retention():
    render_hero("⚙️", tr("kicker_outbox"), tr("outbox_hero_title"), tr("outbox_hero_sub"))
    section_header(tr("replay_hdr"))
    rows = paged("/outbox", status=st.selectbox(tr("filter_status"), ["", "pending", "failed", "dead_letter", "delivered"]))
    oid = pick(tr("replay_pick"), [r for r in rows if r["status"] in ("failed", "dead_letter")], "id")
    if oid and st.checkbox(tr("replay_confirm")) and st.button(tr("replay_btn"), type="primary"):
        api.post(f"/outbox/{seg(oid)}/replay")
        st.success(tr("replay_ok"))

    st.divider()
    section_header(tr("retention_hdr"))
    r1, r2, r3 = st.columns(3)
    ev_days = int(r1.number_input(tr("ev_ret_days"), min_value=1, max_value=3650, value=30))
    obs_days = int(r2.number_input(tr("obs_ret_days"), min_value=1, max_value=365, value=7))
    dry_run = r3.checkbox(tr("dry_run_chk"), value=True)
    if st.button(tr("run_ret_btn"), type="primary"):
        out = api.post(
            "/system/retention/run",
            {"event_retention_days": ev_days, "observation_retention_days": obs_days, "dry_run": dry_run},
        )
        st.json(out)


def page_account():
    render_hero("👤", tr("kicker_account"), tr("account_hero_title"), tr("account_hero_sub"))
    with st.expander(tr("profile_json_exp"), expanded=False):
        st.json(me)
    section_header(tr("mfa_hdr"))
    if not me["mfa_enabled"]:
        if st.button(tr("start_mfa_btn"), type="primary"):
            st.code(api.post("/auth/mfa/enroll")["provisioning_uri"])
        code = st.text_input(tr("auth_code_lbl"))
        if code and st.button(tr("enable_mfa_btn")):
            st.code("\n".join(api.post("/auth/mfa/enable", {"code": code})["recovery_codes"]))
    else:
        st.success(tr("mfa_enabled_ok"))
        with st.form("disable_mfa"):
            pw = st.text_input(tr("cur_pw_lbl"), type="password")
            mfa_c = st.text_input(tr("mfa_or_rec_lbl"))
            if st.form_submit_button(tr("disable_mfa_btn")) and pw and mfa_c:
                api.post("/auth/mfa/disable", {"password": pw, "code": mfa_c})
                st.success(tr("mfa_disabled_ok"))
                st.rerun()

    st.divider()
    section_header(tr("change_pw_hdr"))
    with st.form("change_pw"):
        cur_p = st.text_input(tr("cur_pw_lbl"), type="password", key="chg_cur_p")
        new_p = st.text_input(tr("new_pw_lbl"), type="password", key="chg_new_p")
        if st.form_submit_button(tr("update_pw_btn"), type="primary") and cur_p and new_p:
            api.post("/auth/change-password", {"current_password": cur_p, "new_password": new_p})
            st.success(tr("pw_updated_ok"))


# ---------------------------------------------------------------------------
# Sidebar Branding, Global Language Switcher & Navigation Shell
# ---------------------------------------------------------------------------
PAGE_SPECS = [
    ("dashboard", "📊", "page_dashboard", page_dashboard, "events:read"),
    ("viewer", "🎥", "page_viewer", page_multicamera_viewer, "cameras:read"),
    ("cases", "🗂️", "page_cases", page_case_timeline, "cases:read"),
    ("review", "✅", "page_review", page_events_and_review, "events:read"),
    ("assistant", "🤖", "page_assistant", page_assistant, "cases:read"),
    ("cameras", "📷", "page_cameras", page_cameras, "cameras:read"),
    ("tracks", "🧭", "page_tracks", page_tracks, "tracks:read"),
    ("reviews", "📝", "page_reviews", page_reviews, "events:read"),
    ("audit", "📜", "page_audit", page_audit, "audit:read"),
    ("outbox", "⚙️", "page_outbox", page_outbox_and_retention, "system:manage"),
    ("account", "👤", "page_account", page_account, None),
]

try:
    me = api.get("/auth/me")
    perms = set(me["permissions"])

    st.sidebar.markdown(
        f"""
        <div class="sentinel-brand">
            <div class="sentinel-brand-title">
                <span class="sentinel-live-dot"></span> 🛡️ {html.escape(tr("brand_title"))}
            </div>
            <div class="sentinel-brand-sub">{html.escape(tr("brand_subtitle"))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_language_switcher("sidebar")
    st.sidebar.divider()

    allowed_specs = [s for s in PAGE_SPECS if s[4] is None or s[4] in perms]
    page_ids = [s[0] for s in allowed_specs]
    label_map = {s[0]: f"{s[1]}  {tr(s[2])}" for s in allowed_specs}
    fn_map = {s[0]: s[3] for s in allowed_specs}

    selected_id = st.sidebar.radio(
        tr("nav_title"),
        page_ids,
        format_func=lambda pid: label_map[pid],
        key="sentinel_active_page",
    )

    sites_txt = tr("all_sites") if me["allowed_sites"] is None else (", ".join(me["allowed_sites"]) or tr("no_sites"))
    roles_txt = ", ".join(me["roles"])
    st.sidebar.markdown(
        f"""
        <div class="soc-user-card">
            <div><strong>{html.escape(tr("user_badge"))}:</strong> {html.escape(str(me["username"]))}</div>
            <div><strong>{html.escape(tr("roles_badge"))}:</strong> {html.escape(roles_txt)}</div>
            <div><strong>{html.escape(tr("sites_badge"))}:</strong> {html.escape(sites_txt)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button(tr("sign_out"), use_container_width=True):
        try:
            api.logout()
        finally:
            keep_lang = lang()
            st.session_state.clear()
            st.session_state["ui_lang"] = keep_lang
            st.rerun()

    fn_map[selected_id]()
except ApiError as exc:
    st.error(str(exc))
    if not api.tokens:
        if st.button(tr("sign_in_again"), type="primary"):
            st.rerun()
