"""
Page 1: Engine Monitor — Real-time RUL Prediction
Matches IPMS app.py design system: Bebas Neue · DM Sans · JetBrains Mono
Warm Cream + Ink Dark + Gold accent
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import os, sys

st.set_page_config(
    page_title="Engine Monitor | IPMS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_loader import (
    load_hybrid_model, load_autoencoder, load_config,
    predict_rul, compute_anomaly_score, get_demo_engines,
    SENSOR_NAMES, SENSOR_UNITS, DEVICE, WINDOW_SIZE
)

# ── Design system CSS (mirrors app.py) ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Bebas+Neue&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --cream:    #F5F0E8;
    --gold:     #C9973A;
    --gold-lt:  #E8B94A;
    --ink:      #1C1A17;
    --ink-soft: #3D3A35;
    --muted:    #8A8278;
    --border:   #E0D9CE;
    --card-bg:  #FFFFFF;
    --surface:  #FAF7F2;
    --red:      #C94040;
    --red-lt:   rgba(201,64,64,0.10);
    --amber:    #C9973A;
    --amber-lt: rgba(201,151,58,0.10);
    --green:    #2D8B60;
    --green-lt: rgba(45,139,96,0.10);
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--cream) !important;
    font-family: 'DM Sans', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"]    { display: none; }
[data-testid="stSidebarNav"] { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--ink) !important;
    border-right: 1px solid #2E2B26 !important;
}
[data-testid="stSidebar"] * { color: #D4CFC7 !important; }
.sidebar-logo {
    padding: 2rem 1.5rem 1rem;
    border-bottom: 1px solid #2E2B26;
    margin-bottom: 1.5rem;
}
.sidebar-logo .brand {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.2rem;
    letter-spacing: 0.12em;
    color: var(--gold-lt) !important;
    line-height: 1;
}
.sidebar-logo .sub {
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted) !important;
    margin-top: 0.4rem;
}
.nav-label {
    font-size: 0.65rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #5A5650 !important;
    padding: 0 1.5rem;
    margin-bottom: 0.6rem;
    font-weight: 600;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] a {
    display: flex !important;
    align-items: center !important;
    gap: 0.65rem !important;
    padding: 0.6rem 1.5rem !important;
    border-radius: 0 !important;
    font-size: 0.9rem !important;
    font-weight: 400 !important;
    color: #C8C3BB !important;
    text-decoration: none !important;
    transition: all 0.15s ease !important;
    border-left: 2px solid transparent !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover,
[data-testid="stSidebar"] a:hover {
    background: rgba(201,151,58,0.08) !important;
    color: var(--gold-lt) !important;
    border-left-color: var(--gold) !important;
}

/* ── Main ── */
[data-testid="stMain"] { background: var(--cream) !important; }
.block-container {
    padding: 2.5rem 3.5rem 2rem !important;
    max-width: 1280px !important;
}

/* ── Page eyebrow + title ── */
.page-eyebrow {
    font-size: 0.68rem;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: var(--gold);
    font-weight: 600;
    margin-bottom: 0.5rem;
}
.page-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 3rem;
    letter-spacing: 0.06em;
    color: var(--ink);
    line-height: 1;
    margin: 0 0 0.3rem;
}
.page-sub {
    font-size: 0.95rem;
    color: var(--muted);
    font-weight: 300;
    margin-bottom: 0;
}

/* ── Status banner ── */
.status-banner {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.6rem;
    border-radius: 12px;
    border: 1px solid;
    margin: 1.5rem 0 2rem;
}
.status-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
    animation: pulse-dot 2s infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}
.status-label {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.4rem;
    letter-spacing: 0.1em;
}
.status-detail {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    margin-left: auto;
}

/* ── Metric strip ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 2rem;
}
.metric-cell {
    background: var(--card-bg);
    padding: 1.3rem 1.5rem;
}
.metric-cell:first-child { border-radius: 11px 0 0 11px; }
.metric-cell:last-child  { border-radius: 0 11px 11px 0; }
.metric-label {
    font-size: 0.68rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    font-weight: 500;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.9rem;
    letter-spacing: 0.04em;
    color: var(--ink);
    line-height: 1;
}
.metric-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    border-radius: 4px;
    padding: 2px 7px;
    margin-top: 0.35rem;
}
.badge-gold  { color: var(--gold);  background: var(--amber-lt); border: 1px solid rgba(201,151,58,0.3); }
.badge-red   { color: var(--red);   background: var(--red-lt);   border: 1px solid rgba(201,64,64,0.3);  }
.badge-green { color: var(--green); background: var(--green-lt); border: 1px solid rgba(45,139,96,0.3);  }
.badge-muted { color: var(--muted); background: rgba(138,130,120,0.1); border: 1px solid rgba(138,130,120,0.25); }

/* ── Section headings ── */
.section-heading {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.5rem;
    letter-spacing: 0.08em;
    color: var(--ink);
    margin: 2rem 0 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}

/* ── Insight cards (summary) ── */
.summary-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.6rem;
    height: 100%;
}
.summary-card h4 {
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--ink);
    letter-spacing: 0.01em;
    margin: 0 0 1rem;
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.16em;
    color: var(--muted);
}
.summary-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0;
    border-bottom: 1px solid var(--surface);
    font-size: 0.88rem;
}
.summary-row:last-child { border-bottom: none; }
.summary-key   { color: var(--muted); font-weight: 400; }
.summary-val   { color: var(--ink);   font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }

/* ── Sensor heatmap pills ── */
.sensor-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 0.6rem;
    margin-top: 0.5rem;
}
.sensor-pill {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 0.7rem;
    text-align: center;
}
.sensor-pill .s-name {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
    font-weight: 600;
}
.sensor-pill .s-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    color: var(--ink);
    font-weight: 500;
    margin: 0.3rem 0 0.15rem;
}
.sensor-pill .s-unit {
    font-size: 0.62rem;
    color: var(--muted);
}

/* ── Progress bar ── */
.progress-wrap { margin-bottom: 1rem; }
.progress-header { display: flex; justify-content: space-between; margin-bottom: 0.35rem; }
.progress-key    { font-size: 0.8rem; color: var(--muted); }
.progress-pct    { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--ink); font-weight: 500; }
.progress-track  { background: var(--surface); border-radius: 4px; height: 6px; overflow: hidden; border: 1px solid var(--border); }
.progress-fill   { height: 100%; border-radius: 4px; transition: width 0.4s ease; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
        <div class='brand'>IPMS</div>
        <div class='sub'>Intelligent Predictive<br>Maintenance System</div>
    </div>
    <div class='nav-label'>Navigation</div>
    """, unsafe_allow_html=True)

    st.page_link("app.py",                       label="Home"           )
    st.page_link("pages/1_Engine_Monitor.py",     label="Engine Monitor" )
    st.page_link("pages/2_SHAP_Explainer.py",     label="SHAP Explainer" )
    st.page_link("pages/3_Manual_Input.py",       label="Manual Input"   )
    st.page_link("pages/4_Model_Overview.py",     label="Model Overview" )


# ── Load models ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_models():
    return load_hybrid_model(), load_autoencoder()

@st.cache_data
def get_engines():
    return get_demo_engines()

try:
    model, ae = get_models()
    engines    = get_engines()
    config     = load_config()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ── Engine selector ───────────────────────────────────────────────────────────
engine_names = list(engines.keys())

col_sel, col_spacer = st.columns([2, 5])
with col_sel:
    selected = st.selectbox("Select Engine", engine_names, label_visibility="collapsed")

engine   = engines[selected]
features = engine['features']
true_rul = engine['rul']
n_cycles = engine['cycles']
WS       = config['window_size']

# ── Compute predictions ───────────────────────────────────────────────────────
pred_ruls, anom_scores = [], []
for t in range(WS, n_cycles):
    window = features[t - WS:t]
    rul, anom = predict_rul(model, ae, window)
    pred_ruls.append(min(rul, 125))
    anom_scores.append(anom)

current_rul  = pred_ruls[-1]  if pred_ruls  else 0
current_anom = anom_scores[-1] if anom_scores else 0
true_rul_now = float(true_rul[-1])
pred_error   = abs(current_rul - true_rul_now)
health_pct   = min(current_rul / 125 * 100, 100)

# Degradation rate: slope of last 20 predictions
recent_ruls = pred_ruls[-20:] if len(pred_ruls) >= 20 else pred_ruls
deg_rate     = (recent_ruls[0] - recent_ruls[-1]) / max(len(recent_ruls) - 1, 1)

# Anomaly trend: is anomaly score rising?
recent_anom = anom_scores[-20:] if len(anom_scores) >= 20 else anom_scores
anom_trend  = (recent_anom[-1] - recent_anom[0]) / max(recent_anom[0], 1e-9) * 100  # % change

if current_rul > 60:
    status, s_color, s_bg, s_border = "HEALTHY",   "#2D8B60", "rgba(45,139,96,0.06)",   "rgba(45,139,96,0.3)"
elif current_rul > 25:
    status, s_color, s_bg, s_border = "DEGRADING", "#C9973A", "rgba(201,151,58,0.06)",  "rgba(201,151,58,0.3)"
else:
    status, s_color, s_bg, s_border = "CRITICAL",  "#C94040", "rgba(201,64,64,0.06)",   "rgba(201,64,64,0.3)"

# ── Page header ──────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='page-eyebrow'>Real-time Monitoring · {selected}</div>
<h1 class='page-title'>Engine Monitor</h1>
<p class='page-sub'>Remaining useful life prediction, anomaly tracking, and sensor diagnostics</p>
""", unsafe_allow_html=True)

# ── Status banner ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='status-banner' style='background:{s_bg};border-color:{s_border};'>
    <div class='status-dot' style='background:{s_color};box-shadow:0 0 6px {s_color};'></div>
    <div class='status-label' style='color:{s_color};'>{status}</div>
    <div style='font-size:0.88rem;color:var(--muted);'>
        Cycle {n_cycles} of {n_cycles} &nbsp;·&nbsp; RUL {current_rul:.1f} cycles remaining
        &nbsp;·&nbsp; Anomaly score {current_anom:.4f}
    </div>
    <div class='status-detail'>{selected} · Window {WS}ts</div>
</div>
""", unsafe_allow_html=True)

# ── Metric strip ──────────────────────────────────────────────────────────────
badge_rul   = "badge-red" if current_rul <= 25 else ("badge-gold" if current_rul <= 60 else "badge-green")
badge_err   = "badge-gold" if pred_error < 10 else "badge-red"
badge_anom  = "badge-red" if current_anom > 0.05 else "badge-green"
badge_deg   = "badge-red" if deg_rate > 1.5 else ("badge-gold" if deg_rate > 0.5 else "badge-green")

st.markdown(f"""
<div class='metric-grid'>
    <div class='metric-cell'>
        <div class='metric-label'>Predicted RUL</div>
        <div class='metric-value'>{current_rul:.1f}</div>
        <div class='metric-badge {badge_rul}'>cycles</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>True RUL</div>
        <div class='metric-value'>{true_rul_now:.0f}</div>
        <div class='metric-badge badge-muted'>ground truth</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>Prediction Error</div>
        <div class='metric-value'>{pred_error:.1f}</div>
        <div class='metric-badge {badge_err}'>cycles off</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>Anomaly Score</div>
        <div class='metric-value'>{current_anom:.4f}</div>
        <div class='metric-badge {badge_anom}'>recon error</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>Degradation Rate</div>
        <div class='metric-value'>{deg_rate:.2f}</div>
        <div class='metric-badge {badge_deg}'>cyc/step</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Gauge + Summary + Health breakdown ───────────────────────────────────────
st.markdown("<div class='section-heading'>Health Overview</div>", unsafe_allow_html=True)

gcol, scol, hcol = st.columns([1.3, 1.2, 1.2])

# Gauge
with gcol:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=current_rul,
        title={'text': 'Predicted RUL (cycles)', 'font': {'color': '#8A8278', 'size': 13, 'family': 'DM Sans'}},
        number={'font': {'color': '#1C1A17', 'size': 52, 'family': 'Bebas Neue'}, 'suffix': ''},
        gauge={
            'axis': {
                'range': [0, 125],
                'tickcolor': '#C0BAB0',
                'tickfont': {'size': 11, 'color': '#8A8278', 'family': 'JetBrains Mono'},
                'tickvals': [0, 25, 60, 125],
            },
            'bar': {'color': s_color, 'thickness': 0.22},
            'bgcolor': '#FAF7F2',
            'borderwidth': 1,
            'bordercolor': '#E0D9CE',
            'steps': [
                {'range': [0, 25],   'color': 'rgba(201,64,64,0.10)'},
                {'range': [25, 60],  'color': 'rgba(201,151,58,0.08)'},
                {'range': [60, 125], 'color': 'rgba(45,139,96,0.07)'},
            ],
            'threshold': {
                'line': {'color': '#8A8278', 'width': 2},
                'thickness': 0.75,
                'value': true_rul_now
            }
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        font={'color': '#1C1A17', 'family': 'DM Sans'},
        height=290,
        margin=dict(t=70, b=10, l=30, r=30)
    )
    st.plotly_chart(fig_gauge, use_container_width=True)
    st.markdown(
        "<p style='text-align:center;font-size:0.72rem;color:#8A8278;margin-top:-0.5rem;'>"
        "Gray tick = True RUL</p>",
        unsafe_allow_html=True
    )

# Engine summary
with scol:
    st.markdown(f"""
    <div class='summary-card'>
        <h4>Engine Diagnostics</h4>
        <div class='summary-row'>
            <span class='summary-key'>Total Cycles</span>
            <span class='summary-val'>{n_cycles}</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Window Size</span>
            <span class='summary-val'>{WS} time steps</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Sensor Channels</span>
            <span class='summary-val'>18</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Model Params</span>
            <span class='summary-val'>924K</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Anom Trend (20cy)</span>
            <span class='summary-val' style='color:{"#C94040" if anom_trend > 10 else "#2D8B60"};'>
                {"▲" if anom_trend > 0 else "▼"} {abs(anom_trend):.1f}%
            </span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Degradation Rate</span>
            <span class='summary-val' style='color:{"#C94040" if deg_rate > 1.5 else "#C9973A" if deg_rate > 0.5 else "#2D8B60"};'>
                {deg_rate:.3f} cyc/step
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Health breakdown bars
with hcol:
    rul_pct   = min(current_rul / 125 * 100, 100)
    anom_pct  = min(current_anom / 0.1 * 100, 100)   # normalised to 0.1 ceiling
    err_pct   = min(pred_error / 30 * 100, 100)       # normalised to 30 cycle ceiling
    deg_pct   = min(deg_rate   / 3.0 * 100, 100)      # normalised to 3.0 ceiling

    rul_col  = "#C94040" if rul_pct < 20 else "#C9973A" if rul_pct < 48 else "#2D8B60"
    anom_col = "#C94040" if anom_pct > 60 else "#C9973A" if anom_pct > 25 else "#2D8B60"
    err_col  = "#C94040" if err_pct  > 60 else "#C9973A" if err_pct  > 30 else "#2D8B60"
    deg_col  = "#C94040" if deg_pct  > 50 else "#C9973A" if deg_pct  > 17 else "#2D8B60"

    def bar(label, pct, color, display):
        return (
            "<div class='progress-wrap'>"
            "<div class='progress-header'>"
            f"<span class='progress-key'>{label}</span>"
            f"<span class='progress-pct'>{display}</span>"
            "</div>"
            "<div class='progress-track'>"
            f"<div class='progress-fill' style='width:{pct:.1f}%;background:{color};'></div>"
            "</div>"
            "</div>"
        )

    bars_html = (
        bar("RUL Remaining",    rul_pct,  rul_col,  f"{current_rul:.1f} / 125 cyc") +
        bar("Anomaly Level",    anom_pct, anom_col, f"{current_anom:.4f}") +
        bar("Prediction Error", err_pct,  err_col,  f"{pred_error:.1f} cyc") +
        bar("Degradation Rate", deg_pct,  deg_col,  f"{deg_rate:.3f} /step")
    )

    st.markdown(
        f"<div class='summary-card'><h4>Health Indicators</h4>{bars_html}</div>",
        unsafe_allow_html=True
    )


# ── RUL Prediction Timeline ────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>RUL Prediction Timeline</div>", unsafe_allow_html=True)

time_steps = list(range(WS, n_cycles))
true_vals  = [float(true_rul[t]) for t in time_steps]

# Compute error band (±10% of predicted)
upper = [min(r * 1.10, 125) for r in pred_ruls]
lower = [max(r * 0.90, 0)   for r in pred_ruls]

fig_tl = go.Figure()

# Confidence band
fig_tl.add_trace(go.Scatter(
    x=time_steps + time_steps[::-1],
    y=upper + lower[::-1],
    fill='toself',
    fillcolor='rgba(201,151,58,0.08)',
    line=dict(color='rgba(0,0,0,0)'),
    name='±10% band',
    hoverinfo='skip'
))

# True RUL
fig_tl.add_trace(go.Scatter(
    x=time_steps, y=true_vals,
    mode='lines', name='True RUL',
    line=dict(color='#B0A898', width=1.5, dash='dot')
))

# Predicted RUL
fig_tl.add_trace(go.Scatter(
    x=time_steps, y=pred_ruls,
    mode='lines', name='Predicted RUL',
    line=dict(color='#C9973A', width=2.5),
    hovertemplate='Cycle %{x}<br>Pred RUL: %{y:.1f}<extra></extra>'
))

# Zone lines
for yval, col, lbl in [(25, '#C94040', 'Critical'), (60, '#C9973A', 'Degrading')]:
    fig_tl.add_hline(
        y=yval, line=dict(color=col, width=1, dash='dash'),
        annotation_text=lbl,
        annotation_font=dict(size=10, color=col, family='JetBrains Mono'),
        annotation_position='right'
    )

fig_tl.update_layout(
    paper_bgcolor='#FFFFFF',
    plot_bgcolor='#FAF7F2',
    font=dict(color='#1C1A17', family='DM Sans', size=12),
    xaxis=dict(
        title='Cycle', gridcolor='#EAE4DA', linecolor='#E0D9CE',
        title_font=dict(size=12, color='#8A8278')
    ),
    yaxis=dict(
        title='RUL (cycles)', gridcolor='#EAE4DA', linecolor='#E0D9CE',
        title_font=dict(size=12, color='#8A8278'), range=[0, 130]
    ),
    height=360,
    margin=dict(t=20, b=50, l=60, r=80),
    legend=dict(
        font=dict(size=11, color='#8A8278', family='DM Sans'),
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='#E0D9CE', borderwidth=1,
        x=0.01, y=0.98
    )
)
st.plotly_chart(fig_tl, use_container_width=True)


# ── Anomaly Score Timeline ─────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Anomaly Score Timeline</div>", unsafe_allow_html=True)

# Rolling mean for context
window_roll = 10
rolling_anom = np.convolve(anom_scores, np.ones(window_roll)/window_roll, mode='valid')
roll_x = time_steps[window_roll-1:]

fig_an = go.Figure()

fig_an.add_trace(go.Scatter(
    x=time_steps, y=anom_scores,
    mode='lines', name='Anomaly Score',
    line=dict(color='rgba(201,64,64,0.4)', width=1),
    fill='tozeroy', fillcolor='rgba(201,64,64,0.05)',
    hovertemplate='Cycle %{x}<br>Score: %{y:.5f}<extra></extra>'
))

fig_an.add_trace(go.Scatter(
    x=roll_x, y=list(rolling_anom),
    mode='lines', name=f'{window_roll}-cycle avg',
    line=dict(color='#C94040', width=2),
))

# Threshold line (75th percentile of anom_scores)
thresh = float(np.percentile(anom_scores, 75))
fig_an.add_hline(
    y=thresh, line=dict(color='#8A8278', width=1, dash='dash'),
    annotation_text='75th pct',
    annotation_font=dict(size=10, color='#8A8278', family='JetBrains Mono'),
    annotation_position='right'
)

fig_an.update_layout(
    paper_bgcolor='#FFFFFF',
    plot_bgcolor='#FAF7F2',
    font=dict(color='#1C1A17', family='DM Sans', size=12),
    xaxis=dict(
        title='Cycle', gridcolor='#EAE4DA', linecolor='#E0D9CE',
        title_font=dict(size=12, color='#8A8278')
    ),
    yaxis=dict(
        title='Reconstruction Error', gridcolor='#EAE4DA', linecolor='#E0D9CE',
        title_font=dict(size=12, color='#8A8278')
    ),
    height=300,
    margin=dict(t=20, b=50, l=60, r=80),
    legend=dict(
        font=dict(size=11, color='#8A8278', family='DM Sans'),
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='#E0D9CE', borderwidth=1,
        x=0.01, y=0.98
    )
)
st.plotly_chart(fig_an, use_container_width=True)


# ── RUL Error Distribution ─────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Prediction Error Distribution</div>", unsafe_allow_html=True)

ecol1, ecol2 = st.columns([1.6, 1])

with ecol1:
    errors = [abs(pred_ruls[i] - float(true_rul[time_steps[i]])) for i in range(len(pred_ruls))]

    fig_err = go.Figure()
    fig_err.add_trace(go.Histogram(
        x=errors, nbinsx=30,
        marker_color='rgba(201,151,58,0.7)',
        marker_line=dict(color='#C9973A', width=0.8),
        name='Error distribution'
    ))
    mean_err = float(np.mean(errors))
    fig_err.add_vline(
        x=mean_err, line=dict(color='#C94040', width=1.5, dash='dash'),
        annotation_text=f'Mean {mean_err:.1f}',
        annotation_font=dict(size=10, color='#C94040', family='JetBrains Mono'),
        annotation_position='top right'
    )
    fig_err.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=12),
        xaxis=dict(title='|Predicted − True| (cycles)', gridcolor='#EAE4DA',
                   title_font=dict(size=12, color='#8A8278')),
        yaxis=dict(title='Frequency', gridcolor='#EAE4DA',
                   title_font=dict(size=12, color='#8A8278')),
        height=260, margin=dict(t=20, b=50, l=55, r=30),
        showlegend=False
    )
    st.plotly_chart(fig_err, use_container_width=True)

with ecol2:
    p25, p50, p75, p90 = (
        float(np.percentile(errors, 25)),
        float(np.percentile(errors, 50)),
        float(np.percentile(errors, 75)),
        float(np.percentile(errors, 90)),
    )
    within10 = sum(1 for e in errors if e <= 10) / len(errors) * 100
    within20 = sum(1 for e in errors if e <= 20) / len(errors) * 100

    st.markdown(f"""
    <div class='summary-card' style='margin-top:0;'>
        <h4>Error Statistics</h4>
        <div class='summary-row'>
            <span class='summary-key'>Mean Error</span>
            <span class='summary-val'>{mean_err:.2f} cyc</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Median (p50)</span>
            <span class='summary-val'>{p50:.2f} cyc</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>p25 / p75</span>
            <span class='summary-val'>{p25:.1f} / {p75:.1f}</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>p90</span>
            <span class='summary-val'>{p90:.1f} cyc</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Within ±10 cyc</span>
            <span class='summary-val' style='color:#2D8B60;'>{within10:.1f}%</span>
        </div>
        <div class='summary-row'>
            <span class='summary-key'>Within ±20 cyc</span>
            <span class='summary-val' style='color:#2D8B60;'>{within20:.1f}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Current Sensor Readings ────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Current Sensor Readings</div>", unsafe_allow_html=True)

# Compute z-scores vs full history to detect outlier sensors
sensor_history = features[:, :len(SENSOR_NAMES)]
sensor_means   = sensor_history.mean(axis=0)
sensor_stds    = sensor_history.std(axis=0) + 1e-9
last_vals      = features[-1][:len(SENSOR_NAMES)]
z_scores       = (last_vals - sensor_means) / sensor_stds

pills_html = "<div class='sensor-grid'>"
for i, name in enumerate(SENSOR_NAMES):
    val    = last_vals[i]
    unit   = SENSOR_UNITS.get(name, '')
    z      = z_scores[i]
    # Color by deviation
    if abs(z) > 2.0:
        pill_border = "#C94040"
        pill_bg     = "rgba(201,64,64,0.06)"
    elif abs(z) > 1.0:
        pill_border = "#C9973A"
        pill_bg     = "rgba(201,151,58,0.06)"
    else:
        pill_border = "#E0D9CE"
        pill_bg     = "#FFFFFF"

    pills_html += f"""
    <div class='sensor-pill' style='border-color:{pill_border};background:{pill_bg};'
         title='z-score: {z:.2f}'>
        <div class='s-name'>{name}</div>
        <div class='s-val'>{val:.3f}</div>
        <div class='s-unit'>{unit}</div>
    </div>"""

pills_html += "</div>"
pills_html += """
<p style='margin-top:0.8rem;font-size:0.72rem;color:#8A8278;'>
  <span style='display:inline-block;width:10px;height:10px;border-radius:3px;
  background:rgba(201,64,64,0.2);border:1px solid #C94040;margin-right:4px;'></span>
  Highlighted sensors deviate &gt;2σ from historical mean &nbsp;·&nbsp;
  <span style='display:inline-block;width:10px;height:10px;border-radius:3px;
  background:rgba(201,151,58,0.2);border:1px solid #C9973A;margin-right:4px;'></span>
  &gt;1σ deviation
</p>"""

st.markdown(pills_html, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='margin-top:2.5rem;padding-top:1.2rem;border-top:1px solid var(--border);
     display:flex;justify-content:space-between;align-items:center;'>
    <div style='font-family:"JetBrains Mono",monospace;font-size:0.68rem;color:#8A8278;'>
        {selected} &nbsp;·&nbsp; Cycle {n_cycles} &nbsp;·&nbsp; RUL {current_rul:.1f} &nbsp;·&nbsp; Anom {current_anom:.4f}
    </div>
    <div style='font-size:0.72rem;color:#8A8278;'>IPMS · Hybrid Multi-Path Fusion · N-CMAPSS</div>
</div>
""", unsafe_allow_html=True)