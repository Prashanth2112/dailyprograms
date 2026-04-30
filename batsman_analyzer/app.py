"""
CricketIQ — Batsman Analysis System
Analyzes batsman stance, ball tracking, and provides AI coaching via Claude.
"""

import os
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from src.video_processor import process_video, ProcessingResult
from src.pose_analyzer import AggregatedStance
from src.shot_classifier import BatsmanProfile
from src.ai_coach import stream_coaching_analysis, build_analysis_report
from src.visualizer import (
    stance_radar_chart,
    shot_quality_pie,
    zone_heatmap,
    wagon_wheel,
    shot_type_bar,
    head_position_scatter,
)
from src.ball_tracker import LINE_LABELS, LENGTH_LABELS

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CricketIQ – Batsman Analysis",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa; border-radius: 8px;
        padding: 12px 16px; margin: 4px 0;
        border-left: 4px solid #3498db;
    }
    .strength-card {
        background: #eafaf1; border-radius: 8px;
        padding: 10px 14px; margin: 3px 0;
        border-left: 4px solid #2ecc71;
    }
    .weakness-card {
        background: #fdedec; border-radius: 8px;
        padding: 10px 14px; margin: 3px 0;
        border-left: 4px solid #e74c3c;
    }
    .warning-card {
        background: #fef9e7; border-radius: 8px;
        padding: 10px 14px; margin: 3px 0;
        border-left: 4px solid #f39c12;
    }
    .coaching-text { line-height: 1.7; font-size: 0.97em; }
    h1 { color: #2c3e50; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏏 CricketIQ")
    st.caption("Batsman Analysis System")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Cricket Video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Upload a video of a batsman. Works best with side-on or slightly front-on camera angles.",
    )

    st.subheader("⚙️ Analysis Settings")

    ball_color = st.selectbox(
        "Ball Type",
        options=["auto", "red", "white", "pink", "tennis"],
        index=0,
        help="For display only — the AI detector is fully color-agnostic and handles red, white, pink, and yellow tennis cricket balls automatically.",
    )

    sample_every = st.slider(
        "Process every N frames",
        min_value=1, max_value=10, value=3,
        help="Higher values = faster processing but less accuracy.",
    )

    max_frames = st.slider(
        "Max frames to analyze",
        min_value=100, max_value=1000, value=500,
        step=100,
        help="Limit frames for long videos.",
    )

    save_annotated = st.checkbox("Save annotated frames (preview)", value=True)

    st.divider()
    api_key_input = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="Required for AI Coaching tab. Stored only in this session.",
    )
    if api_key_input:
        os.environ["ANTHROPIC_API_KEY"] = api_key_input

    analyze_btn = st.button(
        "🔍 Analyze Video",
        disabled=uploaded_file is None,
        use_container_width=True,
        type="primary",
    )

    st.divider()
    st.caption(
        "CricketIQ uses MediaPipe for pose estimation, YOLOv8 AI for ball tracking, "
        "and Claude claude-opus-4-7 for AI coaching."
    )


# ── Header ───────────────────────────────────────────────────────────────────
st.title("🏏 CricketIQ — Batsman Analysis System")
st.caption(
    "Upload a cricket video to analyze stance, ball tracking, shot quality, "
    "and get AI-powered coaching recommendations."
)

# ── Session state ─────────────────────────────────────────────────────────────
if "result" not in st.session_state:
    st.session_state.result = None
if "filename" not in st.session_state:
    st.session_state.filename = ""


# ── Process video on button click ────────────────────────────────────────────
if analyze_btn and uploaded_file is not None:
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(uploaded_file.name).suffix
    ) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.session_state.filename = uploaded_file.name
    progress_bar = st.progress(0.0, text="Initializing…")
    status_text  = st.empty()

    def update_progress(pct: float, msg: str):
        progress_bar.progress(pct, text=msg)
        status_text.text(msg)

    try:
        result: ProcessingResult = process_video(
            video_path=tmp_path,
            ball_color=ball_color,
            sample_every=sample_every,
            max_frames=max_frames,
            progress_callback=update_progress,
            save_annotated=save_annotated,
        )
        st.session_state.result = result
        progress_bar.progress(1.0, text="✅ Analysis complete!")
        status_text.success("Video processed successfully.")
    except Exception as e:
        st.error(f"Processing failed: {e}")
    finally:
        os.unlink(tmp_path)


# ── Results ───────────────────────────────────────────────────────────────────
result = st.session_state.result

if result is None:
    st.info(
        "👈 Upload a video and click **Analyze Video** to begin.\n\n"
        "**Tips for best results:**\n"
        "- Use side-on or slightly front-on camera angle\n"
        "- Ensure the full batsman is visible in frame\n"
        "- Good lighting and 720p+ resolution recommended\n"
        "- Works best with highlight clips (5–30 seconds per delivery)"
    )
    st.stop()

stance  = result.stance_data
profile = result.profile

# Top-level summary metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Frames Analyzed", f"{result.processed_frames:,}")
with col2:
    pct_pose = (stance.frames_with_pose / max(stance.total_frames, 1) * 100) if stance else 0
    st.metric("Pose Detection", f"{pct_pose:.0f}%")
with col3:
    ball_pct = result.ball_detection_rate * 100
    st.metric("Ball Detection Rate", f"{ball_pct:.0f}%")
with col4:
    n_shots = len(profile.shots)
    st.metric("Deliveries Classified", f"{n_shots}")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Stance Analysis",
    "🎯 Ball & Shot Analysis",
    "📽️ Annotated Preview",
    "🤖 AI Coaching",
])


# ─────────────────────────── TAB 1: Stance Analysis ──────────────────────────
with tab1:
    if not stance:
        st.warning("No pose data detected. Ensure the batsman is fully visible in frame.")
    else:
        st.subheader("Stance Quality Overview")

        # Key metrics grid
        c1, c2, c3 = st.columns(3)
        with c1:
            score = stance.overall_consistency_score
            color = "normal" if score >= 7 else ("off" if score >= 5 else "inverse")
            st.metric(
                "Overall Consistency",
                f"{score:.1f}/10",
                delta=f"{'Good' if score >= 7 else 'Needs Work'}",
            )
            st.metric("Head Stability", f"{stance.head_stability_score:.1f}/10")
        with c2:
            width_desc = (
                "Narrow" if stance.avg_stance_width < 0.20
                else "Wide" if stance.avg_stance_width > 0.40
                else "Good"
            )
            st.metric("Stance Width", f"{stance.avg_stance_width:.3f}", delta=width_desc)
            wd = stance.avg_weight_distribution
            st.metric(
                "Weight Distribution",
                f"{abs(wd):.2f} {'Forward' if wd > 0 else 'Back'}",
            )
        with c3:
            st.metric("Front Knee Angle", f"{stance.avg_front_knee_angle:.1f}°")
            st.metric("Body Lean Consistency", f"{stance.body_lean_consistency:.1f}/10")

        # Radar chart
        st.plotly_chart(stance_radar_chart(stance), use_container_width=True)

        # Warnings
        if stance.warnings:
            st.subheader("⚠️ Technical Warnings")
            for w in stance.warnings:
                st.markdown(
                    f'<div class="warning-card">⚠️ {w}</div>',
                    unsafe_allow_html=True,
                )

        # Head position scatter
        detected_frames = [m for m in ([] if not hasattr(stance, "_raw") else []) if m.pose_detected]
        st.subheader("Head Position Stability")
        st.caption(
            f"Consistency score: **{stance.head_stability_score:.1f}/10**. "
            "A tight cluster indicates good head stability."
        )
        st.info(
            f"Head stability is rated **{stance.head_stability_score:.1f}/10**. "
            + (
                "Excellent — the batsman keeps their head very still through shots."
                if stance.head_stability_score >= 8
                else "Good head position control overall."
                if stance.head_stability_score >= 6
                else "Head movement is excessive — this is a primary area for improvement."
            )
        )

        # Stance summary box
        with st.expander("📄 Full Stance Data"):
            st.json({
                "avg_stance_width": round(stance.avg_stance_width, 4),
                "stance_width_variance": round(stance.stance_width_variance, 6),
                "head_stability_score": round(stance.head_stability_score, 2),
                "avg_weight_distribution": round(stance.avg_weight_distribution, 3),
                "avg_shoulder_angle_deg": round(stance.avg_shoulder_angle, 2),
                "avg_hip_angle_deg": round(stance.avg_hip_angle, 2),
                "avg_front_knee_angle_deg": round(stance.avg_front_knee_angle, 2),
                "avg_bat_height": round(stance.avg_bat_height, 3),
                "body_lean_consistency": round(stance.body_lean_consistency, 2),
                "overall_consistency_score": round(stance.overall_consistency_score, 2),
                "frames_with_pose": stance.frames_with_pose,
                "total_frames_sampled": stance.total_frames,
            })


# ─────────────────────────── TAB 2: Ball & Shot Analysis ─────────────────────
with tab2:
    if not profile.shots:
        st.warning(
            "No deliveries were classified. This may be because:\n"
            "- Ball color detection didn't pick up enough frames\n"
            "- Video is too short (needs ~2s per delivery)\n"
            "- Try changing ball color setting and re-analyzing"
        )
        if ball_pct > 0:
            st.info(
                f"Ball was detected in {ball_pct:.0f}% of frames but not enough "
                "for full delivery classification."
            )
    else:
        st.subheader("Shot Quality Summary")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(shot_quality_pie(profile), use_container_width=True)
        with c2:
            st.plotly_chart(shot_type_bar(profile), use_container_width=True)

        st.subheader("Zone Quality Heatmap")
        st.caption(
            "Green = strength zone (avg quality ≥ 7), Red = weakness zone (avg quality < 4). "
            "Grey = no data for that zone."
        )
        st.plotly_chart(zone_heatmap(profile), use_container_width=True)

        st.subheader("Wagon Wheel")
        st.caption(
            "Shot distribution by direction and quality. "
            "Radius = quality score; color = quality category."
        )
        st.plotly_chart(wagon_wheel(profile), use_container_width=True)

        # Strengths and weaknesses
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("💪 Strength Zones")
            zones = profile.strength_zones
            if zones:
                for z in zones:
                    line_key, length_key = z.split(" / ")
                    label = (
                        f"{LINE_LABELS.get(line_key, line_key)} — "
                        f"{LENGTH_LABELS.get(length_key, length_key)}"
                    )
                    st.markdown(
                        f'<div class="strength-card">✓ {label}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No clear strength zones identified yet — more data needed.")

        with c2:
            st.subheader("⚠️ Weakness Zones")
            zones = profile.weakness_zones
            if zones:
                for z in zones:
                    line_key, length_key = z.split(" / ")
                    label = (
                        f"{LINE_LABELS.get(line_key, line_key)} — "
                        f"{LENGTH_LABELS.get(length_key, length_key)}"
                    )
                    st.markdown(
                        f'<div class="weakness-card">✗ {label}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.success("No clear weakness zones identified — or insufficient data.")

        # Shot-by-shot table
        with st.expander("📋 Shot-by-Shot Detail"):
            import pandas as pd
            rows = []
            for i, s in enumerate(profile.shots, 1):
                rows.append({
                    "#":        i,
                    "Line":     LINE_LABELS.get(s.delivery_line, s.delivery_line),
                    "Length":   LENGTH_LABELS.get(s.delivery_length, s.delivery_length),
                    "Shot":     s.shot_type,
                    "Quality":  s.quality.capitalize(),
                    "Score":    f"{s.quality_score:.1f}",
                    "Head Stable": "✓" if s.head_stable else "✗",
                    "Body Rot°": f"{s.body_rotation:.0f}",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)


# ─────────────────────────── TAB 3: Annotated Preview ────────────────────────
with tab3:
    if not result.annotated_frames:
        st.info("Enable 'Save annotated frames' in the sidebar and re-analyze to see previews.")
    else:
        st.subheader("Annotated Frame Preview")
        st.caption(
            f"{len(result.annotated_frames)} preview frames available "
            "(every 5th sampled frame). Blue skeleton = detected pose. "
            "Yellow circle = detected ball."
        )

        frame_idx = st.slider(
            "Browse frames",
            0, len(result.annotated_frames) - 1, 0,
        )
        frame_rgb = result.annotated_frames[frame_idx][..., ::-1]  # BGR → RGB
        st.image(frame_rgb, caption=f"Frame {frame_idx + 1}", use_container_width=True)


# ─────────────────────────── TAB 4: AI Coaching ──────────────────────────────
with tab4:
    st.subheader("🤖 AI-Powered Coaching Analysis")
    st.caption(
        "Claude claude-opus-4-7 (with extended thinking) analyzes all the data and "
        "produces personalized coaching recommendations."
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.error(
            "No API key found. Enter your Anthropic API key in the sidebar to enable AI coaching."
        )
        st.stop()

    # Show the raw report that will be sent to Claude
    with st.expander("📊 Data Report (sent to Claude)"):
        report_text = build_analysis_report(stance, profile, st.session_state.filename)
        st.text(report_text)

    if st.button("🚀 Generate AI Coaching Analysis", type="primary", use_container_width=True):
        st.divider()
        coaching_placeholder = st.empty()
        full_text = ""

        with st.spinner("Claude is analysing your data with extended thinking…"):
            try:
                output_container = st.container()
                with output_container:
                    stream_output = st.empty()
                    for chunk in stream_coaching_analysis(
                        stance, profile, st.session_state.filename
                    ):
                        full_text += chunk
                        stream_output.markdown(
                            f'<div class="coaching-text">{full_text}</div>',
                            unsafe_allow_html=True,
                        )
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"AI coaching failed: {e}")

    else:
        st.info(
            "Click **Generate AI Coaching Analysis** to get your personalized coaching report.\n\n"
            "The AI will analyze:\n"
            "- Your stance metrics and consistency\n"
            "- Strength and weakness delivery zones\n"
            "- Shot selection patterns\n"
            "- Head stability and trigger movements\n\n"
            "And provide a prioritized improvement plan with specific drills."
        )
