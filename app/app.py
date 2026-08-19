"""
streamlit_app.py — Multimodal Deepfake Detection System
5 Panels:
  1. Upload & Detect
  2. Video Score (Grad-CAM)
  3. Audio Score (Mel-Spectrogram)
  4. Fusion Explanation (SHAP)
  5. Confidence Breakdown (Gauge charts)
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent
ROOT    = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

from inference import load_models, run_inference, run_audio_inference, AUDIO_EXTENSIONS

# ══════════════════════════════════════════════════════════════════════════════
# Page Config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="DeepfakeDetect",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=Source+Sans+3:wght@300;400;600;700&display=swap');

    :root {
        --real:   #059669;
        --fake:   #dc2626;
        --accent: #4f46e5;
        --bg:     #f8fafc;
        --card:   #ffffff;
        --border: #e2e8f0;
        --text:   #1e293b;
        --muted:  #64748b;
        --surface: #f1f5f9;
    }

    html, body, [class*="css"] {
        font-family: 'Source Sans 3', sans-serif;
        background-color: var(--bg) !important;
        color: var(--text);
    }

    .main { background: var(--bg) !important; }
    section[data-testid="stSidebar"] { background: #ffffff !important; border-right: 1px solid var(--border); }
    section[data-testid="stSidebar"] * { color: var(--text) !important; }

    /* Header */
    .app-header {
        text-align: center;
        padding: 2.5rem 0 1.5rem;
        border-bottom: 2px solid var(--border);
        margin-bottom: 2rem;
        background: linear-gradient(180deg, #eef2ff 0%, #f8fafc 100%);
        border-radius: 16px;
    }
    .app-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -1px;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .app-subtitle {
        color: var(--muted);
        font-size: 0.95rem;
        margin-top: 0.4rem;
        font-weight: 400;
        letter-spacing: 0.3px;
    }

    /* Verdict banner */
    .verdict-fake {
        background: linear-gradient(135deg, rgba(220,38,38,0.08), rgba(220,38,38,0.03));
        border: 2px solid var(--fake);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 4px 20px rgba(220,38,38,0.1);
    }
    .verdict-real {
        background: linear-gradient(135deg, rgba(5,150,105,0.08), rgba(5,150,105,0.03));
        border: 2px solid var(--real);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 4px 20px rgba(5,150,105,0.1);
    }
    .verdict-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 3rem;
        font-weight: 700;
        letter-spacing: 4px;
        margin: 0;
    }
    .verdict-conf {
        font-size: 1.1rem;
        color: var(--muted);
        margin-top: 0.4rem;
    }

    /* Score cards */
    .score-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 1px 6px rgba(0,0,0,0.05);
    }
    .score-title {
        font-size: 0.75rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-family: 'IBM Plex Mono', monospace;
        margin-bottom: 0.5rem;
    }
    .score-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        color: var(--text);
    }

    /* Section headers */
    .section-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: 2px;
        border-left: 3px solid var(--accent);
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem;
    }

    /* Upload zone */
    .stFileUploader > div {
        background: var(--surface) !important;
        border: 2px dashed #cbd5e1 !important;
        border-radius: 12px !important;
    }

    /* Streamlit overrides */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.9rem !important;
        letter-spacing: 1px !important;
        padding: 0.6rem 2rem !important;
        width: 100%;
        box-shadow: 0 2px 8px rgba(79,70,229,0.3) !important;
    }
    .stButton > button:hover {
        opacity: 0.92 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(79,70,229,0.4) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: var(--surface);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--muted);
        border-radius: 8px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 0.3px;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background: var(--accent) !important;
        color: white !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stProgress .st-bo { background: var(--accent); }

    hr { border-color: var(--border); }

    /* Tables */
    .stMarkdown table { border-collapse: collapse; width: 100%; }
    .stMarkdown th {
        background: var(--surface);
        color: var(--text);
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        padding: 0.6rem 1rem;
        border: 1px solid var(--border);
    }
    .stMarkdown td {
        padding: 0.6rem 1rem;
        border: 1px solid var(--border);
        color: var(--text);
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Model Caching
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_model, audio_model, fusion_model = load_models(device)
    return video_model, audio_model, fusion_model, device


# ══════════════════════════════════════════════════════════════════════════════
# Helper: Gauge Chart
# ══════════════════════════════════════════════════════════════════════════════
def make_gauge(value, label, color):
    """Semicircular gauge chart using matplotlib."""
    fig, ax = plt.subplots(figsize=(3.5, 2.2),
                           subplot_kw=dict(aspect="equal"),
                           facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    # Background arc
    theta_bg = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg),
            color="#e2e8f0", lw=18, solid_capstyle="round")

    # Value arc
    theta_v = np.linspace(np.pi, np.pi - value * np.pi, 200)
    ax.plot(np.cos(theta_v), np.sin(theta_v),
            color=color, lw=18, solid_capstyle="round")

    # Center text
    ax.text(0, -0.15, f"{value*100:.1f}%",
            ha="center", va="center",
            fontsize=18, fontweight="bold",
            color=color,
            fontfamily="monospace")
    ax.text(0, -0.52, label,
            ha="center", va="center",
            fontsize=8, color="#64748b",
            fontfamily="monospace")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.7, 1.1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-family: IBM Plex Mono, monospace; font-size: 1.1rem;
                    color: #4f46e5; letter-spacing: 2px; font-weight: 700;'>🔍 DEEPFAKE</div>
        <div style='font-family: IBM Plex Mono, monospace; font-size: 1.1rem;
                    color: #7c3aed; letter-spacing: 2px; font-weight: 700;'>DETECTOR</div>
        <div style='font-size: 0.75rem; color: #64748b; margin-top: 0.5rem;'>
            Multimodal Audio-Video Analysis
        </div>
    </div>
    <hr style='border-color: #e2e8f0;'>
    """, unsafe_allow_html=True)

    st.markdown("**Models**")
    st.markdown("- 🎥 EfficientNet-B4 (Video)")
    st.markdown("- 🔊 ResNet-18 (Audio)")
    st.markdown("- 🔀 Fusion MLP")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**System Info**")
    device_str = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    st.markdown(f"- Device: `{device_str}`")

    st.markdown("<hr style='border-color: #e2e8f0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.75rem; color: #64748b; text-align: center;'>
        Academic Project · Multimodal Deepfake Detection<br>
        EfficientNet-B4 + ResNet-18 + Fusion MLP
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="app-header">
    <h1 class="app-title">MULTIMODAL DEEPFAKE DETECTION</h1>
    <p class="app-subtitle">
        Audio · Video · Fusion Analysis &nbsp;|&nbsp;
        EfficientNet-B4 · ResNet-18 · MLP &nbsp;|&nbsp;
        SHAP Explainability · Grad-CAM
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 — Upload & Detect
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">01 — Upload & Detect</div>',
            unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Drop a video or audio file here",
    type=["mp4", "avi", "mov", "mkv", "wav", "flac", "mp3"],
    help="Video: MP4, AVI, MOV, MKV · Audio: WAV, FLAC, MP3"
)

if uploaded:
    file_ext     = Path(uploaded.name).suffix.lower()
    is_audio     = file_ext in AUDIO_EXTENSIONS
    col_prev, col_info = st.columns([1, 1])
    with col_prev:
        if is_audio:
            st.audio(uploaded)
        else:
            st.video(uploaded)
    with col_info:
        st.markdown(f"""
        <div class="score-card">
            <div class="score-title">File</div>
            <div style='font-family: monospace; font-size: 0.95rem;
                        color: #1e293b; word-break: break-all;'>
                {uploaded.name}
            </div>
        </div>
        <div class="score-card" style='margin-top: 0.5rem;'>
            <div class="score-title">Size</div>
            <div class="score-value" style='font-size: 1.5rem;'>
                {uploaded.size / 1024 / 1024:.2f} MB
            </div>
        </div>
        <div class="score-card" style='margin-top: 0.5rem;'>
            <div class="score-title">Type</div>
            <div class="score-value" style='font-size: 1.2rem;'>
                {"🔊 Audio Only" if is_audio else "🎥 Video + Audio"}
            </div>
        </div>
        """, unsafe_allow_html=True)
        run_btn = st.button("🔍  ANALYSE FILE")

    if run_btn:
        # Save to temp file with correct extension
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        with st.spinner("Loading models..."):
            video_model, audio_model, fusion_model, device = get_models()

        progress = st.progress(0, text="Processing file...")
        results  = {}

        try:
            progress.progress(20, text="Running inference...")
            if is_audio:
                results = run_audio_inference(
                    tmp_path, audio_model, fusion_model, device
                )
            else:
                results = run_inference(
                    tmp_path, video_model, audio_model, fusion_model, device
                )
            progress.progress(100, text="Done!")
        except Exception as e:
            st.error(f"Inference error: {e}")
            progress.empty()
            st.stop()

        if "error" in results:
            st.error(results["error"])
            st.stop()

        progress.empty()

        # ── Verdict Banner ────────────────────────────────────────────────────
        label      = results["final_label"]
        conf       = results["confidence"]
        css_class  = "verdict-fake" if label == "FAKE" else "verdict-real"
        color_hex  = "#dc2626" if label == "FAKE" else "#059669"
        icon       = "⚠️" if label == "FAKE" else "✅"

        st.markdown(f"""
        <div class="{css_class}">
            <div class="verdict-label" style="color: {color_hex};">
                {icon} &nbsp; {label}
            </div>
            <div class="verdict-conf">
                Confidence: <strong style="color: {color_hex};">
                {conf * 100:.1f}%</strong>
                &nbsp;·&nbsp; Fusion Score: {results['fusion_prob']:.4f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Store in session state for tabs
        st.session_state["results"] = results

# ══════════════════════════════════════════════════════════════════════════════
# Panels 2–5 (shown only after inference)
# ══════════════════════════════════════════════════════════════════════════════
if "results" in st.session_state:
    res = st.session_state["results"]

    tab_video, tab_audio, tab_why, tab_shap, tab_scores = st.tabs([
        "🎥  Video Analysis",
        "🔊  Audio Analysis",
        "🔍  Why Fake?",
        "🧠  SHAP Explanation",
        "📊  Confidence Breakdown",
    ])

    # ── Panel 2 — Video Score + Grad-CAM ─────────────────────────────────────
    with tab_video:
        st.markdown('<div class="section-header">02 — Video CNN · EfficientNet-B4</div>',
                    unsafe_allow_html=True)

        if res.get("input_type") == "audio":
            st.info("🔊 Audio-only file uploaded — Video CNN analysis not available. "
                    "See Audio Analysis tab for results.")
        else:
            v_color = "#dc2626" if res["video_prob"] > 0.5 else "#059669"
            v_label = "FAKE" if res["video_prob"] > 0.5 else "REAL"

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="score-card">
                    <div class="score-title">Video Prediction</div>
                    <div class="score-value" style="color: {v_color};">{v_label}</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="score-card">
                    <div class="score-title">Fake Probability</div>
                    <div class="score-value" style="color: {v_color};">
                        {res['video_prob']*100:.1f}%
                    </div>
                </div>""", unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                <div class="score-card">
                    <div class="score-title">Frames Analysed</div>
                    <div class="score-value">{res['frame_count']}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("#### Grad-CAM — Facial Region Focus")
            st.image(res["gradcam_fig"], use_column_width=True)

            # Per-frame probabilities
            st.markdown("#### Per-Frame Fake Probability")
            fig, ax = plt.subplots(figsize=(10, 3), facecolor="#ffffff")
            ax.set_facecolor("#f8fafc")
            frame_ps = res["frame_probs"]
            xs = range(len(frame_ps))
            ax.bar(xs, frame_ps,
                   color=["#dc2626" if p > 0.5 else "#059669" for p in frame_ps],
                   alpha=0.85, width=0.7)
            ax.axhline(y=0.5, color="#64748b", linestyle="--", lw=1, alpha=0.6)
            ax.set_xlabel("Frame Index", color="#64748b", fontsize=10)
            ax.set_ylabel("Fake Probability", color="#64748b", fontsize=10)
            ax.tick_params(colors="#64748b")
            ax.set_ylim(0, 1.05)
            for spine in ax.spines.values():
                spine.set_color("#e2e8f0")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # ── Panel 3 — Audio Score + Mel-Spectrogram ───────────────────────────────
    with tab_audio:
        st.markdown('<div class="section-header">03 — Audio CNN · ResNet-18</div>',
                    unsafe_allow_html=True)

        a_color = "#dc2626" if res["audio_prob"] > 0.5 else "#059669"
        a_label = "FAKE" if res["audio_prob"] > 0.5 else "REAL"

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">Audio Prediction</div>
                <div class="score-value" style="color: {a_color};">{a_label}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">Fake Probability</div>
                <div class="score-value" style="color: {a_color};">
                    {res['audio_prob']*100:.1f}%
                </div>
            </div>""", unsafe_allow_html=True)
        with c3:
            s_color = "#4f46e5"
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">AV Sync Score</div>
                <div class="score-value" style="color: {s_color};">
                    {res['sync_score']:.4f}
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("#### Mel-Spectrogram")
        st.image(res["mel_fig"], use_column_width=True)

    # ── Panel 4 — Why Fake? ───────────────────────────────────────────────────
    with tab_why:
        st.markdown('<div class="section-header">04 — Why Is This Video Flagged?</div>',
                    unsafe_allow_html=True)

        reasoning = res.get("reasoning", {})
        if not reasoning:
            st.info("Reasoning data not available.")
        else:
            # ── Manipulation Type Banner ──────────────────────────────────────
            mtype = reasoning.get("manipulation_type", "Unknown")
            mdesc = reasoning.get("manipulation_desc", "")
            is_fake = res["final_label"] == "FAKE"
            banner_color = "#dc2626" if is_fake else "#059669"

            st.markdown(f"""
            <div style="background: rgba({'220,38,38' if is_fake else '5,150,105'},0.06);
                        border: 2px solid {banner_color}; border-radius: 12px;
                        padding: 1.2rem 1.5rem; margin-bottom: 1.5rem;
                        box-shadow: 0 2px 8px rgba(0,0,0,0.05);">
                <div style="font-family: IBM Plex Mono, monospace; font-size: 0.75rem;
                            color: {banner_color}; letter-spacing: 2px; text-transform: uppercase;">
                    Detected Manipulation Type
                </div>
                <div style="font-size: 1.4rem; font-weight: 700; color: {banner_color};
                            margin: 0.3rem 0; font-family: IBM Plex Mono, monospace;">
                    {mtype}
                </div>
                <div style="color: #64748b; font-size: 0.9rem;">{mdesc}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Signal Breakdown Bars ─────────────────────────────────────────
            st.markdown("#### Signal Breakdown")
            signal_breakdown = reasoning.get("signal_breakdown", {})
            signal_labels = {
                "Facial Artifacts":     ("👁️", "How much the Video CNN detected facial manipulation artifacts"),
                "Voice Authenticity":   ("🎙️", "How likely the audio is synthetic or cloned"),
                "Lip Sync Alignment":   ("👄", "How misaligned the lip movements are with the audio (higher = more suspicious)"),
                "Temporal Consistency": ("🎞️", "How inconsistent the fake probability is across frames (higher = more suspicious)"),
            }
            for signal, value in signal_breakdown.items():
                icon, tooltip = signal_labels.get(signal, ("📊", ""))
                pct = min(value * 100, 100)
                bar_color = "#dc2626" if pct > 60 else "#d97706" if pct > 35 else "#059669"
                st.markdown(f"""
                <div style="margin-bottom: 0.8rem;">
                    <div style="display: flex; justify-content: space-between;
                                align-items: center; margin-bottom: 0.3rem;">
                        <span style="font-size: 0.9rem; color: #1e293b;">
                            {icon} <b>{signal}</b>
                        </span>
                        <span style="font-family: IBM Plex Mono, monospace;
                                     font-size: 0.85rem; color: {bar_color};">
                            {pct:.1f}%
                        </span>
                    </div>
                    <div style="background: #e2e8f0; border-radius: 6px; height: 10px;">
                        <div style="background: {bar_color}; width: {pct}%;
                                    height: 10px; border-radius: 6px;
                                    transition: width 0.5s ease;"></div>
                    </div>
                    <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.2rem;">
                        {tooltip}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Detailed Reason Cards ─────────────────────────────────────────
            reasons = reasoning.get("reasons", [])
            if reasons:
                st.markdown("#### Detailed Detection Evidence")
                sev_colors = {
                    "high":   ("#dc2626", "rgba(220,38,38,0.06)"),
                    "medium": ("#d97706", "rgba(217,119,6,0.06)"),
                    "low":    ("#b45309", "rgba(180,83,9,0.06)"),
                }
                for r in reasons:
                    sev      = r.get("severity", "low")
                    color, bg = sev_colors.get(sev, ("#64748b", "rgba(100,116,139,0.06)"))
                    icon     = r.get("icon", "📌")
                    title    = r.get("title", "")
                    expl     = r.get("explanation", "")
                    score    = r.get("score", 0)
                    st.markdown(f"""
                    <div style="background: {bg}; border-left: 4px solid {color};
                                border-radius: 0 10px 10px 0; padding: 1rem 1.2rem;
                                margin-bottom: 1rem; border: 1px solid #e2e8f0;
                                border-left: 4px solid {color};">
                        <div style="display: flex; justify-content: space-between;
                                    align-items: flex-start;">
                            <div style="font-size: 1rem; font-weight: 700;
                                        color: {color}; margin-bottom: 0.4rem;">
                                {icon} &nbsp; {title}
                            </div>
                            <div style="font-family: IBM Plex Mono, monospace;
                                        font-size: 0.8rem; color: {color};
                                        background: rgba(0,0,0,0.06); padding: 2px 8px;
                                        border-radius: 4px; white-space: nowrap;
                                        border: 1px solid {color};">
                                {sev.upper()} · {score*100:.1f}%
                            </div>
                        </div>
                        <div style="color: #475569; font-size: 0.88rem;
                                    line-height: 1.6;">
                            {expl}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("✅ No significant manipulation signals detected across any modality.")

            # ── Primary Cause Summary ─────────────────────────────────────────
            if is_fake and reasons:
                primary = reasoning.get("primary_cause", "")
                st.markdown(f"""
                <div style="background: rgba(123,97,255,0.1); border: 1px solid #4f46e5;
                            border-radius: 10px; padding: 1rem 1.2rem; margin-top: 1rem;">
                    <div style="font-family: IBM Plex Mono, monospace; font-size: 0.75rem;
                                color: #4f46e5; letter-spacing: 1.5px;">PRIMARY DETECTION TRIGGER</div>
                    <div style="font-size: 1rem; color: #1e293b; margin-top: 0.3rem;
                                font-weight: 600;">
                        🎯 {primary}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Panel 5 — SHAP Explanation ────────────────────────────────────────────
    with tab_shap:
        st.markdown('<div class="section-header">05 — SHAP · Fusion MLP Explanation</div>',
                    unsafe_allow_html=True)

        st.markdown("""
        SHAP (SHapley Additive exPlanations) shows **why** the Fusion MLP made
        its decision — which features pushed the prediction towards **FAKE**
        (red, positive) or **REAL** (blue, negative).
        """)

        feat = res["feat_np"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">Video Fake Prob</div>
                <div class="score-value">{feat[0]:.4f}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">Audio Fake Prob</div>
                <div class="score-value">{feat[1]:.4f}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="score-card">
                <div class="score-title">AV Sync Score</div>
                <div class="score-value">{feat[2]:.4f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("#### Feature Contribution to Final Decision")
        st.image(res["shap_fig"], use_column_width=True)

        # Fusion decision summary
        f_color = "#dc2626" if res["fusion_prob"] > 0.5 else "#059669"
        f_label = "FAKE" if res["fusion_prob"] > 0.5 else "REAL"
        st.markdown(f"""
        <div class="score-card" style="margin-top: 1rem;">
            <div class="score-title">Fusion Final Decision</div>
            <div class="score-value" style="color: {f_color};">
                {f_label} &nbsp;·&nbsp; {res['fusion_prob']*100:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Panel 6 — Confidence Breakdown ───────────────────────────────────────
    with tab_scores:
        st.markdown('<div class="section-header">06 — Confidence Breakdown</div>',
                    unsafe_allow_html=True)

        def gauge_color(prob):
            if prob > 0.7:   return "#dc2626"
            elif prob > 0.5: return "#d97706"
            else:            return "#059669"

        g1, g2, g3, g4 = st.columns(4)
        gauges = [
            (g1, res["video_prob"],   "VIDEO CNN"),
            (g2, res["audio_prob"],   "AUDIO CNN"),
            (g3, res["sync_score"],   "AV SYNC"),
            (g4, res["fusion_prob"],  "FUSION MLP"),
        ]
        for col, val, lbl in gauges:
            with col:
                fig = make_gauge(val, lbl, gauge_color(val))
                st.pyplot(fig)
                plt.close()

        # Summary table
        st.markdown("#### Detailed Scores")
        st.markdown(f"""
        | Model | Fake Probability | Prediction |
        |---|---|---|
        | 🎥 Video CNN (EfficientNet-B4) | {res['video_prob']:.4f} | {'🔴 FAKE' if res['video_prob'] > 0.5 else '🟢 REAL'} |
        | 🔊 Audio CNN (ResNet-18) | {res['audio_prob']:.4f} | {'🔴 FAKE' if res['audio_prob'] > 0.5 else '🟢 REAL'} |
        | 🔀 AV Sync Score | {res['sync_score']:.4f} | — |
        | ✅ Fusion MLP (Final) | {res['fusion_prob']:.4f} | {'🔴 FAKE' if res['fusion_prob'] > 0.5 else '🟢 REAL'} |
        """)

        # Risk assessment
        st.markdown("#### Risk Assessment")
        risk_score = res["fusion_prob"]
        if risk_score > 0.9:
            risk_label, risk_color, risk_desc = "VERY HIGH", "#dc2626", \
                "All three models strongly agree this is a deepfake."
        elif risk_score > 0.7:
            risk_label, risk_color, risk_desc = "HIGH", "#d97706", \
                "Strong evidence of manipulation detected."
        elif risk_score > 0.5:
            risk_label, risk_color, risk_desc = "MODERATE", "#b45309", \
                "Some indicators of manipulation present."
        elif risk_score > 0.3:
            risk_label, risk_color, risk_desc = "LOW", "#059669", \
                "Likely authentic with minor anomalies."
        else:
            risk_label, risk_color, risk_desc = "VERY LOW", "#059669", \
                "Strong evidence this is an authentic video."

        st.markdown(f"""
        <div class="score-card">
            <div class="score-title">Risk Level</div>
            <div class="score-value" style="color: {risk_color}; font-size: 1.8rem;">
                {risk_label}
            </div>
            <div style="color: #64748b; margin-top: 0.5rem; font-size: 0.9rem;">
                {risk_desc}
            </div>
        </div>
        """, unsafe_allow_html=True)

else:
    # Placeholder when no video uploaded yet
    st.markdown("""
    <div style='text-align: center; padding: 4rem 2rem;
                color: #64748b; border: 2px dashed #cbd5e1;
                border-radius: 16px; margin-top: 2rem;
                background: #ffffff; box-shadow: 0 1px 6px rgba(0,0,0,0.04);'>
        <div style='font-size: 3rem; margin-bottom: 1rem;'>🎬</div>
        <div style='font-family: IBM Plex Mono, monospace; font-size: 1rem;
                    letter-spacing: 1px; color: #1e293b; font-weight: 600;'>
            Upload a video above to begin analysis
        </div>
        <div style='font-size: 0.85rem; margin-top: 0.8rem; color: #64748b;'>
            The system will analyse both the visual and audio streams<br>
            and provide an explainable deepfake detection result.
        </div>
    </div>
    """, unsafe_allow_html=True)
