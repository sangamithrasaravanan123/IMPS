"""
Page 3: Manual Sensor Input — What-If RUL Prediction
Matches IPMS design system: Bebas Neue · DM Sans · JetBrains Mono
Warm Cream + Ink Dark + Gold accent
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import os, sys

st.set_page_config(
    page_title="Manual Input | IPMS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_loader import (
    load_hybrid_model, load_autoencoder, load_config,
    predict_rul, compute_anomaly_score,
    SENSOR_NAMES, SENSOR_UNITS, SENSOR_DESCRIPTIONS, DEVICE
)

# ── Design system CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Bebas+Neue&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --cream:    #F5F0E8;
    --gold:     #C9973A;
    --gold-lt:  #E8B94A;
    --ink:      #1C1A17;
    --muted:    #8A8278;
    --border:   #E0D9CE;
    --card-bg:  #FFFFFF;
    --surface:  #FAF7F2;
    --red:      #C94040;
    --green:    #2D8B60;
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
.sidebar-logo { padding: 2rem 1.5rem 1rem; border-bottom: 1px solid #2E2B26; margin-bottom: 1.5rem; }
.sidebar-logo .brand { font-family: 'Bebas Neue', sans-serif; font-size: 2.2rem; letter-spacing: 0.12em; color: var(--gold-lt) !important; line-height: 1; }
.sidebar-logo .sub { font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted) !important; margin-top: 0.4rem; }
.nav-label { font-size: 0.65rem; letter-spacing: 0.22em; text-transform: uppercase; color: #5A5650 !important; padding: 0 1.5rem; margin-bottom: 0.6rem; font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] a {
    display: flex !important; align-items: center !important; gap: 0.65rem !important;
    padding: 0.6rem 1.5rem !important; border-radius: 0 !important; font-size: 0.9rem !important;
    font-weight: 400 !important; color: #C8C3BB !important; text-decoration: none !important;
    transition: all 0.15s ease !important; border-left: 2px solid transparent !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover,
[data-testid="stSidebar"] a:hover {
    background: rgba(201,151,58,0.08) !important; color: var(--gold-lt) !important;
    border-left-color: var(--gold) !important;
}

/* ── Main ── */
[data-testid="stMain"] { background: var(--cream) !important; }
.block-container { padding: 2.5rem 3.5rem 2rem !important; max-width: 1280px !important; }

/* ── Page header ── */
.page-eyebrow { font-size: 0.68rem; letter-spacing: 0.28em; text-transform: uppercase; color: var(--gold); font-weight: 600; margin-bottom: 0.5rem; }
.page-title   { font-family: 'Bebas Neue', sans-serif; font-size: 3rem; letter-spacing: 0.06em; color: var(--ink); line-height: 1; margin: 0 0 0.3rem; }
.page-sub     { font-size: 0.95rem; color: var(--muted); font-weight: 300; }

/* ── Section heading ── */
.section-heading {
    font-family: 'Bebas Neue', sans-serif; font-size: 1.5rem; letter-spacing: 0.08em;
    color: var(--ink); margin: 2rem 0 1rem; padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}

/* ── Preset buttons ── */
.preset-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 1.2rem 0 2rem; }
.preset-btn {
    background: var(--card-bg); border: 1px solid var(--border); border-radius: 10px;
    padding: 0.85rem 1rem; cursor: pointer; text-align: center;
    transition: all 0.18s ease; text-decoration: none;
}
.preset-btn:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(28,26,23,0.08); }
.preset-icon  { font-size: 1.3rem; margin-bottom: 0.35rem; }
.preset-label { font-size: 0.82rem; font-weight: 600; color: var(--ink); letter-spacing: 0.02em; }
.preset-sub   { font-size: 0.7rem; color: var(--muted); margin-top: 0.15rem; }

/* ── Result card ── */
.result-strip {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px;
    background: var(--border); border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden; margin-bottom: 1.5rem;
}
.result-cell { background: var(--card-bg); padding: 1.3rem 1.5rem; }
.result-cell:first-child { border-radius: 11px 0 0 11px; }
.result-cell:last-child  { border-radius: 0 11px 11px 0; }
.result-label { font-size: 0.68rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted); font-weight: 500; margin-bottom: 0.4rem; }
.result-value { font-family: 'Bebas Neue', sans-serif; font-size: 1.9rem; letter-spacing: 0.04em; line-height: 1; }
.result-badge { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; border-radius: 4px; padding: 2px 7px; margin-top: 0.35rem; }

/* ── Alert cards ── */
.alert-card {
    border-radius: 10px; padding: 1.1rem 1.4rem;
    margin-bottom: 0.65rem; border: 1px solid; border-left-width: 3px;
}
.alert-sensor { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 600; }
.alert-value  { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; float: right; }
.alert-text   { font-size: 0.85rem; color: var(--ink); margin-top: 0.35rem; line-height: 1.6; }

/* ── Summary card ── */
.summary-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 1.5rem; }
.summary-card h4 { font-size: 0.7rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted); margin: 0 0 0.9rem; }
.summary-row { display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; border-bottom: 1px solid var(--surface); font-size: 0.84rem; }
.summary-row:last-child { border-bottom: none; }
.summary-key { color: var(--muted); }
.summary-val { color: var(--ink); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* ── Sensor state pills ── */
.sensor-state-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.5rem; margin-top: 0.6rem; }
.sensor-state-pill {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 0.65rem 0.5rem; text-align: center;
}
.ss-name { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); font-weight: 600; }
.ss-val  { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: var(--ink); margin: 0.25rem 0 0.15rem; }
.ss-bar  { height: 3px; border-radius: 2px; margin-top: 0.35rem; }

/* ── Tab overrides ── */
[data-testid="stTabs"] [role="tablist"] { border-bottom: 1px solid var(--border) !important; gap: 0 !important; }
[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Sans', sans-serif !important; font-size: 0.85rem !important;
    color: var(--muted) !important; padding: 0.5rem 1.2rem !important;
    border-radius: 0 !important; border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--ink) !important; border-bottom-color: var(--gold) !important; font-weight: 600 !important;
}

/* ── Slider overrides ── */
[data-testid="stSlider"] label { font-size: 0.82rem !important; color: var(--ink) !important; font-family: 'JetBrains Mono', sans-serif !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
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

try:
    model, ae = get_models()
    config    = load_config()
    WS        = config['window_size']
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ── Page header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-eyebrow'>What-If Analysis · Interactive Simulation</div>
<h1 class='page-title'>Manual Input</h1>
<p class='page-sub'>Adjust sensor values and observe instant RUL predictions — explore degradation scenarios</p>
""", unsafe_allow_html=True)


# ── Preset selector ───────────────────────────────────────────────────────────
PRESETS = {
    "healthy":   {
        "label": "Healthy Engine", "sub": "RUL ≈ 100+ cycles",
        "icon": "", "border": "#2D8B60", "bg": "rgba(45,139,96,0.06)",
        "vals": [0.5,0.4,0.3,0.3,0.3,0.3,0.3,0.3, 0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.6,0.6,0.3]
    },
    "degrading": {
        "label": "Degrading Engine", "sub": "RUL ≈ 30–60 cycles",
        "icon": "", "border": "#C9973A", "bg": "rgba(201,151,58,0.06)",
        "vals": [0.5,0.4,0.4,0.45,0.5,0.55,0.6,0.55, 0.4,0.45,0.4,0.38,0.38,0.4,0.38,0.5,0.45,0.5]
    },
    "critical":  {
        "label": "Critical Engine", "sub": "RUL ≈ 0–25 cycles",
        "icon": "", "border": "#C94040", "bg": "rgba(201,64,64,0.06)",
        "vals": [0.5,0.4,0.5,0.6,0.7,0.8,0.9,0.85, 0.3,0.35,0.3,0.25,0.25,0.3,0.25,0.35,0.3,0.75]
    },
    "reset":     {
        "label": "Mid-Range Reset", "sub": "All sensors = 0.5",
        "icon": "", "border": "#C0BAB0", "bg": "rgba(192,186,176,0.06)",
        "vals": [0.5] * 18
    },
}

st.markdown("<div class='section-heading'>Quick Presets</div>", unsafe_allow_html=True)

pcol1, pcol2, pcol3, pcol4 = st.columns(4)
preset_cols = [pcol1, pcol2, pcol3, pcol4]
preset_keys = list(PRESETS.keys())

chosen_preset = None
for i, (key, info) in enumerate(PRESETS.items()):
    with preset_cols[i]:
        if st.button(
            f"{info['icon']}  {info['label']}\n{info['sub']}",
            use_container_width=True,
            key=f"preset_{key}"
        ):
            chosen_preset = key

# Determine defaults
if chosen_preset:
    defaults = PRESETS[chosen_preset]["vals"]
elif "healthy" in str(chosen_preset):
    defaults = PRESETS["healthy"]["vals"]
else:
    defaults = [0.5] * 18


# ── Sensor sliders ────────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Sensor Values</div>", unsafe_allow_html=True)
st.markdown(
    "<p style='font-size:0.82rem;color:var(--muted);margin-bottom:1.2rem;'>"
    "All values normalized [0, 1] using MinMaxScaler fitted on training data. "
    "Slide to simulate operating conditions.</p>",
    unsafe_allow_html=True
)

cat_map = {
    'Flight Conditions': [0, 1, 2],
    'Temperatures':      [3, 4, 5, 6, 7],
    'Pressures':         [8, 9, 10, 11, 12, 13, 14],
    'Speed & Flow':      [15, 16, 17],
}

tab1, tab2, tab3, tab4 = st.tabs(list(cat_map.keys()))
all_values = list(defaults)

for tab, (cat_name, indices) in zip([tab1, tab2, tab3, tab4], cat_map.items()):
    with tab:
        n_cols = 3
        cols = st.columns(n_cols)
        for j, idx in enumerate(indices):
            with cols[j % n_cols]:
                name = SENSOR_NAMES[idx]
                desc = SENSOR_DESCRIPTIONS.get(name, '')
                unit = SENSOR_UNITS.get(name, '')
                label = f"{name}  ·  {desc}" if desc else name
                val = st.slider(
                    label, 0.0, 1.0, float(defaults[idx]), 0.01,
                    key=f"s_{idx}",
                    help=f"Unit: {unit}" if unit else None
                )
                all_values[idx] = val


# ── Run prediction ────────────────────────────────────────────────────────────
window     = np.array([all_values] * WS, dtype=np.float32)
rul_pred, anom_score = predict_rul(model, ae, window)
rul_pred   = min(rul_pred, 125)
health_pct = rul_pred / 125 * 100

# Risk index: blend of RUL and anomaly
risk_norm  = max(0, min(100, (1 - rul_pred / 125) * 70 + min(anom_score / 0.1, 1.0) * 30))

# Count anomalous sensors
temp_s   = {'T2','T24','T30','T48','T50'}
press_s  = {'P15','P2','P21','P24','Ps30','P40','P50'}
speed_s  = {'Nc','Nf'}
fuel_s   = {'Wf'}

def sensor_status(name, val):
    if name in temp_s:
        if val >= 0.85: return 'critical'
        if val >= 0.70: return 'warning'
    elif name in press_s:
        if val <= 0.15: return 'critical'
        if val <= 0.30: return 'warning'
    elif name in speed_s:
        if val <= 0.15: return 'critical'
        if val <= 0.30: return 'warning'
    elif name in fuel_s:
        if val >= 0.85: return 'critical'
        if val >= 0.70: return 'warning'
    return 'ok'

sensor_states = {SENSOR_NAMES[i]: sensor_status(SENSOR_NAMES[i], all_values[i]) for i in range(len(SENSOR_NAMES))}
n_critical = sum(1 for s in sensor_states.values() if s == 'critical')
n_warning  = sum(1 for s in sensor_states.values() if s == 'warning')
n_ok       = sum(1 for s in sensor_states.values() if s == 'ok')

if rul_pred > 60:
    status, s_color = "HEALTHY",   "#2D8B60"
elif rul_pred > 25:
    status, s_color = "DEGRADING", "#C9973A"
else:
    status, s_color = "CRITICAL",  "#C94040"

badge_rul  = f"background:rgba({','.join(str(int(s_color.lstrip('#')[i:i+2],16)) for i in (0,2,4)) + ',0.12)'};color:{s_color};border:1px solid {s_color}40;"
badge_anom = "background:rgba(201,64,64,0.1);color:#C94040;border:1px solid rgba(201,64,64,0.3);" if anom_score > 0.05 else "background:rgba(45,139,96,0.1);color:#2D8B60;border:1px solid rgba(45,139,96,0.3);"


# ── Result strip ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Prediction Result</div>", unsafe_allow_html=True)

st.markdown(f"""
<div class='result-strip'>
  <div class='result-cell'>
    <div class='result-label'>Predicted RUL</div>
    <div class='result-value' style='color:{s_color};'>{rul_pred:.1f}</div>
    <div class='result-badge' style='{badge_rul}'>cycles</div>
  </div>
  <div class='result-cell'>
    <div class='result-label'>Health Status</div>
    <div class='result-value' style='color:{s_color};font-size:1.5rem;'>{status}</div>
    <div class='result-badge' style='background:rgba(138,130,120,0.1);color:var(--muted);border:1px solid rgba(138,130,120,0.25);'>{health_pct:.1f}% life left</div>
  </div>
  <div class='result-cell'>
    <div class='result-label'>Anomaly Score</div>
    <div class='result-value' style='color:{"#C94040" if anom_score>0.05 else "#2D8B60"};font-size:1.5rem;'>{anom_score:.5f}</div>
    <div class='result-badge' style='{badge_anom}'>recon error</div>
  </div>
  <div class='result-cell'>
    <div class='result-label'>Risk Index</div>
    <div class='result-value' style='color:{"#C94040" if risk_norm>66 else "#C9973A" if risk_norm>33 else "#2D8B60"};'>{risk_norm:.0f}</div>
    <div class='result-badge' style='background:rgba(138,130,120,0.1);color:var(--muted);border:1px solid rgba(138,130,120,0.25);'>/ 100 composite</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Gauge + diagnosis ─────────────────────────────────────────────────────────
gcol, dcol = st.columns([1.3, 1])

with gcol:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=rul_pred,
        title={'text': 'Predicted RUL (cycles)', 'font': {'color': '#8A8278', 'size': 13, 'family': 'DM Sans'}},
        number={'font': {'color': s_color, 'size': 54, 'family': 'Bebas Neue'}, 'suffix': ''},
        gauge={
            'axis': {
                'range': [0, 125],
                'tickvals': [0, 25, 60, 125],
                'tickcolor': '#C0BAB0',
                'tickfont': {'size': 10, 'color': '#8A8278', 'family': 'JetBrains Mono'},
            },
            'bar': {'color': s_color, 'thickness': 0.22},
            'bgcolor': '#FAF7F2',
            'borderwidth': 1, 'bordercolor': '#E0D9CE',
            'steps': [
                {'range': [0, 25],   'color': 'rgba(201,64,64,0.10)'},
                {'range': [25, 60],  'color': 'rgba(201,151,58,0.08)'},
                {'range': [60, 125], 'color': 'rgba(45,139,96,0.07)'},
            ],
        }
    ))
    fig.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        font={'color': '#1C1A17', 'family': 'DM Sans'},
        height=280, margin=dict(t=65, b=10, l=30, r=30)
    )
    st.plotly_chart(fig, use_container_width=True)

with dcol:
    # Sensor status summary
    status_rows = "".join([
        f"<div class='summary-row'><span class='summary-key'>{k}</span><span class='summary-val'>{v}</span></div>"
        for k, v in [
            ("Critical sensors",  str(n_critical)),
            ("Warning sensors",   str(n_warning)),
            ("Normal sensors",    str(n_ok)),
            ("Anomaly score",     f"{anom_score:.5f}"),
            ("Risk index",        f"{risk_norm:.1f} / 100"),
            ("Life remaining",    f"{health_pct:.1f}%"),
        ]
    ])
    st.markdown(
        f"<div class='summary-card'><h4>Sensor Status Summary</h4>{status_rows}</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Risk gauge bar
    risk_color = "#C94040" if risk_norm > 66 else "#C9973A" if risk_norm > 33 else "#2D8B60"
    st.markdown(
        f"<div class='summary-card'>"
        f"<h4>Composite Risk Index</h4>"
        f"<div style='font-family:\"Bebas Neue\",sans-serif;font-size:2.2rem;color:{risk_color};line-height:1;'>{risk_norm:.0f}<span style='font-size:1rem;color:var(--muted);font-family:\"DM Sans\",sans-serif;font-weight:300;'> / 100</span></div>"
        f"<div style='height:8px;background:var(--surface);border-radius:6px;margin:0.8rem 0 0.5rem;border:1px solid var(--border);overflow:hidden;'>"
        f"<div style='height:100%;width:{risk_norm:.1f}%;background:{risk_color};border-radius:6px;transition:width 0.4s;'></div></div>"
        f"<div style='font-size:0.75rem;color:var(--muted);'>Blends RUL (70%) + anomaly score (30%)</div>"
        f"</div>",
        unsafe_allow_html=True
    )


# ── Sensor state overview ─────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Sensor State Overview</div>", unsafe_allow_html=True)

pills_html = "<div class='sensor-state-grid'>"
for i, name in enumerate(SENSOR_NAMES):
    val   = all_values[i]
    state = sensor_states[name]
    if   state == 'critical': pill_border, pill_bg, bar_col = "#C94040", "rgba(201,64,64,0.07)", "#C94040"
    elif state == 'warning':  pill_border, pill_bg, bar_col = "#C9973A", "rgba(201,151,58,0.07)", "#C9973A"
    else:                     pill_border, pill_bg, bar_col = "#E0D9CE", "#FFFFFF",               "#2D8B60"

    pills_html += (
        f"<div class='sensor-state-pill' style='border-color:{pill_border};background:{pill_bg};'>"
        f"<div class='ss-name'>{name}</div>"
        f"<div class='ss-val'>{val:.2f}</div>"
        f"<div class='ss-bar' style='background:var(--surface);'>"
        f"<div style='width:{val*100:.0f}%;height:100%;background:{bar_col};border-radius:2px;'></div></div>"
        f"</div>"
    )
pills_html += "</div>"
pills_html += (
    "<p style='margin-top:0.7rem;font-size:0.72rem;color:#8A8278;'>"
    "<span style='display:inline-block;width:10px;height:10px;border-radius:3px;background:rgba(201,64,64,0.2);border:1px solid #C94040;margin-right:4px;'></span>Critical "
    "<span style='display:inline-block;width:10px;height:10px;border-radius:3px;background:rgba(201,151,58,0.2);border:1px solid #C9973A;margin-right:4px;margin-left:8px;'></span>Warning "
    "<span style='display:inline-block;width:10px;height:10px;border-radius:3px;background:rgba(45,139,96,0.2);border:1px solid #2D8B60;margin-right:4px;margin-left:8px;'></span>Normal"
    "</p>"
)
st.markdown(pills_html, unsafe_allow_html=True)


# ── SHAP-based diagnosis ──────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Diagnostic Explanation</div>", unsafe_allow_html=True)

EXPLANATIONS = {
    'Nc':   {'high': 'Core Speed over-rotating — compensating for HPC blade erosion and increased tip clearance. A classic late-life signature.',
             'low':  'Core Speed below normal — rotational efficiency loss from fouling or shaft wear. Reduced thrust at current fuel burn.',
             'ok':   'Core Speed within normal operating range.'},
    'T48':  {'high': 'HPT Outlet Temperature elevated — thermal barrier coating wear or turbine blade erosion detected. Late-life degradation confirmed.',
             'low':  'HPT Outlet Temperature low.', 'ok': 'HPT Outlet Temperature normal.'},
    'T50':  {'high': 'LPT Outlet Temperature elevated — cascading heat from HPT degradation. Stage 2 degradation in progress.',
             'low':  'LPT Outlet Temperature low.', 'ok': 'LPT Outlet Temperature normal.'},
    'T24':  {'high': 'LPC Outlet Temperature elevated — low-pressure compressor aerodynamic efficiency degrading.',
             'low':  'LPC Outlet Temperature low.', 'ok': 'LPC Outlet Temperature normal.'},
    'T30':  {'high': 'HPC Outlet Temperature elevated — direct fault zone indicator, blade fouling or erosion confirmed.',
             'low':  'HPC Outlet Temperature low.', 'ok': 'HPC Outlet Temperature normal.'},
    'T2':   {'high': 'Fan Inlet Temperature high — thermal stress on intake components.',
             'low':  'Fan Inlet Temperature low.', 'ok': 'Fan Inlet Temperature normal.'},
    'Ps30': {'low':  'HPC Static Pressure falling — direct indicator of compressor discharge pressure loss. Blade erosion severity high.',
             'high': 'HPC Static Pressure elevated.', 'ok': 'HPC Static Pressure normal.'},
    'P40':  {'low':  'Burner Outlet Pressure falling — seal degradation or structural wear in combustion section.',
             'high': 'Burner Outlet Pressure elevated.', 'ok': 'Burner Outlet Pressure normal.'},
    'P50':  {'low':  'LPT Outlet Pressure falling — turbine failing to maintain exhaust pressure, likely blade wear.',
             'high': 'LPT Outlet Pressure elevated.', 'ok': 'LPT Outlet Pressure normal.'},
    'Nf':   {'low':  'Fan Speed below normal — fan blade degradation reducing bypass flow efficiency.',
             'high': 'Fan Speed elevated.', 'ok': 'Fan Speed normal.'},
    'Wf':   {'high': 'Fuel Flow elevated — engine consuming excess fuel to compensate for lost aerodynamic efficiency. Indirect degradation marker.',
             'low':  'Fuel Flow below normal.', 'ok': 'Fuel Flow normal.'},
    'P15':  {'low':  'Fan Outlet Pressure falling — bypass pressure drop indicating fan efficiency loss.',
             'high': 'Fan Outlet Pressure elevated.', 'ok': 'Fan Outlet Pressure normal.'},
    'P2':   {'high': 'Fan Inlet Pressure elevated.', 'low': 'Fan Inlet Pressure low.', 'ok': 'Fan Inlet Pressure normal.'},
    'P21':  {'low':  'Fan Bypass Pressure falling — fan blade deterioration or bypass duct leakage.',
             'high': 'Fan Bypass Pressure elevated.', 'ok': 'Fan Bypass Pressure normal.'},
    'P24':  {'low':  'LPC Outlet Pressure falling — low-pressure compressor losing compression effectiveness.',
             'high': 'LPC Outlet Pressure elevated.', 'ok': 'LPC Outlet Pressure normal.'},
}

SHAP_RANK = ['Nc','T48','T50','T24','T30','Ps30','P50','P40','Nf','P21','P15','Wf','P24','T2','P2','P40']

dangers, warnings_list, normals = [], [], []
for sensor in SHAP_RANK:
    if sensor not in SENSOR_NAMES: continue
    idx   = SENSOR_NAMES.index(sensor)
    val   = all_values[idx]
    state = sensor_states[sensor]
    ex    = EXPLANATIONS.get(sensor, {})
    key   = 'high' if val >= 0.7 else 'low' if val <= 0.3 else 'ok'
    text  = ex.get(key, ex.get('ok', f'{sensor} normal.'))
    if   state == 'critical': dangers.append((sensor, val, text))
    elif state == 'warning':  warnings_list.append((sensor, val, text))
    else:                     normals.append((sensor, val, text))

# Summary banner
n_issues = len(dangers) + len(warnings_list)
if n_issues == 0:
    banner_color, banner_bg, banner_title = "#2D8B60", "rgba(45,139,96,0.07)", "All Sensors Nominal"
    banner_body = (f"No degradation signatures detected. The model predicts <strong style='color:#2D8B60;'>RUL = {rul_pred:.1f} cycles</strong>. "
                   f"Temperatures are moderate, pressures stable, rotational speeds normal. Anomaly score ({anom_score:.5f}) confirms healthy behavior.")
elif dangers:
    banner_color, banner_bg, banner_title = "#C94040", "rgba(201,64,64,0.07)", f"Critical: {len(dangers)} sensor(s) at extreme levels"
    banner_body = (f"The model predicts <strong style='color:#C94040;'>RUL = {rul_pred:.1f} cycles</strong> — advanced degradation confirmed. "
                   f"Anomaly score ({anom_score:.5f}) indicates significant deviation from healthy operating patterns.")
else:
    banner_color, banner_bg, banner_title = "#C9973A", "rgba(201,151,58,0.07)", f"Warning: {len(warnings_list)} sensor(s) showing early degradation"
    banner_body = (f"The model predicts <strong style='color:#C9973A;'>RUL = {rul_pred:.1f} cycles</strong>. "
                   f"Early-stage degradation detected. Plan maintenance window. Anomaly score: {anom_score:.5f}.")

st.markdown(
    f"<div style='background:{banner_bg};border:1px solid {banner_color}40;border-left:3px solid {banner_color};"
    f"border-radius:0 12px 12px 0;padding:1.2rem 1.6rem;margin-bottom:1rem;'>"
    f"<div style='font-family:\"Bebas Neue\",sans-serif;font-size:1.2rem;letter-spacing:0.06em;color:{banner_color};margin-bottom:0.4rem;'>{banner_title}</div>"
    f"<div style='font-size:0.88rem;color:var(--muted);line-height:1.7;'>{banner_body}</div>"
    f"</div>",
    unsafe_allow_html=True
)

# Alert items — only if issues exist
if dangers or warnings_list:
    diag_c1, diag_c2 = st.columns(2)
    all_alerts = [(d, "#C94040", "rgba(201,64,64,0.06)", "rgba(201,64,64,0.3)", "CRITICAL") for d in dangers] + \
                 [(w, "#C9973A", "rgba(201,151,58,0.06)", "rgba(201,151,58,0.3)", "WARNING")  for w in warnings_list]
    for i, (item, fc, bg, bc, sev_label) in enumerate(all_alerts):
        sensor, val, text = item
        col = diag_c1 if i % 2 == 0 else diag_c2
        with col:
            st.markdown(
                f"<div class='alert-card' style='background:{bg};border-color:{bc};'>"
                f"<div><span class='alert-sensor' style='color:{fc};'>{sev_label} · {sensor}</span>"
                f"<span class='alert-value' style='color:var(--muted);'>val={val:.2f}</span></div>"
                f"<div class='alert-text'>{text}</div>"
                f"</div>",
                unsafe_allow_html=True
            )

if normals and n_issues > 0:
    with st.expander(f"✓  {len(normals)} sensors in normal range"):
        norm_cols = st.columns(3)
        for j, (sensor, val, text) in enumerate(normals):
            with norm_cols[j % 3]:
                st.markdown(
                    f"<div style='font-size:0.82rem;padding:0.4rem 0;border-bottom:1px solid var(--surface);'>"
                    f"<span style='font-family:\"JetBrains Mono\",monospace;color:#2D8B60;font-size:0.78rem;'>{sensor}</span>"
                    f"<span style='color:var(--muted);font-size:0.75rem;'> ({val:.2f}) — {text}</span></div>",
                    unsafe_allow_html=True
                )


# ── Sensitivity analysis ──────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Sensor Sensitivity Analysis</div>", unsafe_allow_html=True)
st.markdown(
    "<p style='font-size:0.82rem;color:var(--muted);margin-bottom:1rem;'>"
    "Effect of a +10% normalized perturbation on each sensor — how much does each sensor move the RUL prediction?</p>",
    unsafe_allow_html=True
)

with st.spinner("Computing sensitivities…"):
    sens_deltas = []
    for i in range(len(SENSOR_NAMES)):
        perturbed = all_values.copy()
        perturbed[i] = min(1.0, perturbed[i] + 0.1)
        pr, _ = predict_rul(model, ae, np.array([perturbed] * WS, dtype=np.float32))
        sens_deltas.append(pr - rul_pred)

sort_idx   = np.argsort(np.abs(sens_deltas))[::-1]
sens_names = [SENSOR_NAMES[i] for i in sort_idx]
sens_vals  = [sens_deltas[i]  for i in sort_idx]
sens_colors = ['#2D8B60' if v > 0 else '#C94040' for v in sens_vals]

sens_col, insight_col = st.columns([2, 1])

with sens_col:
    fig_s = go.Figure()
    fig_s.add_trace(go.Bar(
        y=sens_names[::-1], x=sens_vals[::-1], orientation='h',
        marker=dict(color=sens_colors[::-1], line=dict(color='rgba(0,0,0,0)', width=0)),
        text=[f'{v:+.2f}' for v in sens_vals[::-1]],
        textposition='outside',
        textfont=dict(color='#8A8278', size=10, family='JetBrains Mono'),
        hovertemplate='<b>%{y}</b><br>ΔRUL: %{x:+.2f} cycles<extra></extra>'
    ))
    fig_s.add_vline(x=0, line=dict(color='#C0BAB0', width=1))
    fig_s.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=11),
        xaxis=dict(
            title='ΔRUL per +10% sensor increase',
            gridcolor='#EAE4DA', linecolor='#E0D9CE', zeroline=False,
            title_font=dict(size=11, color='#8A8278'),
            tickfont=dict(family='JetBrains Mono', size=9, color='#8A8278')
        ),
        yaxis=dict(
            tickfont=dict(size=11, color='#1C1A17', family='JetBrains Mono'),
            linecolor='#E0D9CE'
        ),
        height=460,
        margin=dict(t=15, b=50, l=70, r=80),
        showlegend=False
    )
    st.plotly_chart(fig_s, use_container_width=True)

with insight_col:
    top_pos = [(n, v) for n, v in zip(sens_names, sens_vals) if v > 0][:3]
    top_neg = [(n, v) for n, v in zip(sens_names, sens_vals) if v < 0][:3]
    max_abs  = max(abs(v) for v in sens_vals) if sens_vals else 1

    pos_rows = "".join(
        f"<div class='summary-row'>"
        f"<span class='summary-key' style='font-family:\"JetBrains Mono\",monospace;font-size:0.78rem;'>{n}</span>"
        f"<span class='summary-val' style='color:#2D8B60;'>{v:+.2f} cyc</span>"
        f"</div>"
        for n, v in top_pos
    ) or "<div style='font-size:0.8rem;color:var(--muted);'>None</div>"

    neg_rows = "".join(
        f"<div class='summary-row'>"
        f"<span class='summary-key' style='font-family:\"JetBrains Mono\",monospace;font-size:0.78rem;'>{n}</span>"
        f"<span class='summary-val' style='color:#C94040;'>{v:+.2f} cyc</span>"
        f"</div>"
        for n, v in top_neg
    ) or "<div style='font-size:0.8rem;color:var(--muted);'>None</div>"

    st.markdown(
        f"<div class='summary-card'>"
        f"<h4>Top RUL-Extending (+)</h4>{pos_rows}"
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='summary-card'>"
        f"<h4>Top RUL-Reducing (−)</h4>{neg_rows}"
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='summary-card'>"
        f"<h4>Sensitivity Stats</h4>"
        f"<div class='summary-row'><span class='summary-key'>Max |ΔRUL|</span><span class='summary-val'>{max_abs:.2f} cyc</span></div>"
        f"<div class='summary-row'><span class='summary-key'>Mean |ΔRUL|</span><span class='summary-val'>{np.mean(np.abs(sens_vals)):.2f} cyc</span></div>"
        f"<div class='summary-row'><span class='summary-key'>+ve sensors</span><span class='summary-val'>{len(top_pos)}</span></div>"
        f"<div class='summary-row'><span class='summary-key'>−ve sensors</span><span class='summary-val'>{len(top_neg)}</span></div>"
        f"</div>",
        unsafe_allow_html=True
    )


# ── What-if trajectory ────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Degradation Trajectory Simulation</div>", unsafe_allow_html=True)
st.markdown(
    "<p style='font-size:0.82rem;color:var(--muted);margin-bottom:1rem;'>"
    "Simulated RUL as the most influential degradation sensors progressively worsen from current values.</p>",
    unsafe_allow_html=True
)

# Take top 3 negative sensitivity sensors — degrade them progressively
neg_sensors = [(n, i) for i, n in enumerate(SENSOR_NAMES)
               if sens_deltas[i] < -0.5 and n in temp_s | press_s | fuel_s][:3]

steps      = 20
step_size  = 0.025
traj_lines = []

for sens_name, sens_idx in neg_sensors:
    traj_ruls = [rul_pred]
    sim_vals  = all_values.copy()
    for step in range(1, steps + 1):
        if sens_name in temp_s or sens_name in fuel_s:
            sim_vals[sens_idx] = min(1.0, all_values[sens_idx] + step * step_size)
        else:
            sim_vals[sens_idx] = max(0.0, all_values[sens_idx] - step * step_size)
        pr, _ = predict_rul(model, ae, np.array([sim_vals] * WS, dtype=np.float32))
        traj_ruls.append(min(pr, 125))
    traj_lines.append((sens_name, traj_ruls))

if traj_lines:
    traj_colors = ['#C94040', '#C9973A', '#8A8278']
    fig_traj = go.Figure()
    for i, (name, ruls) in enumerate(traj_lines):
        fig_traj.add_trace(go.Scatter(
            x=list(range(steps + 1)),
            y=ruls,
            mode='lines+markers',
            name=f'{name} degrading',
            line=dict(color=traj_colors[i % len(traj_colors)], width=2),
            marker=dict(size=4),
            hovertemplate=f'<b>{name}</b><br>Step %{{x}}<br>RUL: %{{y:.1f}}<extra></extra>'
        ))
    for yval, col, lbl in [(25, '#C94040', 'Critical'), (60, '#C9973A', 'Degrading')]:
        fig_traj.add_hline(y=yval, line=dict(color=col, width=1, dash='dash'),
                           annotation_text=lbl,
                           annotation_font=dict(size=9, color=col, family='JetBrains Mono'),
                           annotation_position='right')
    fig_traj.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=12),
        xaxis=dict(title='Degradation Steps (+2.5% per step)', gridcolor='#EAE4DA',
                   title_font=dict(size=11, color='#8A8278'),
                   tickfont=dict(family='JetBrains Mono', size=9)),
        yaxis=dict(title='Predicted RUL (cycles)', gridcolor='#EAE4DA',
                   title_font=dict(size=11, color='#8A8278'),
                   tickfont=dict(family='JetBrains Mono', size=9), range=[0, 130]),
        height=320,
        margin=dict(t=15, b=50, l=60, r=80),
        legend=dict(font=dict(size=10, color='#8A8278'), bgcolor='rgba(255,255,255,0.9)',
                    bordercolor='#E0D9CE', borderwidth=1)
    )
    st.plotly_chart(fig_traj, use_container_width=True)
else:
    st.markdown(
        "<div style='background:var(--card-bg);border:1px solid var(--border);border-radius:12px;"
        "padding:1.5rem;text-align:center;color:var(--muted);font-size:0.88rem;'>"
        "No strongly negative sensors found at current values — engine in good health.</div>",
        unsafe_allow_html=True
    )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='margin-top:2.5rem;padding-top:1.2rem;border-top:1px solid var(--border);
     display:flex;justify-content:space-between;align-items:center;'>
    <div style='font-family:"JetBrains Mono",monospace;font-size:0.68rem;color:#8A8278;'>
        RUL {rul_pred:.1f} cyc &nbsp;·&nbsp; Anom {anom_score:.5f} &nbsp;·&nbsp; Risk {risk_norm:.0f}/100
        &nbsp;·&nbsp; {n_critical} critical · {n_warning} warning · {n_ok} normal
    </div>
    <div style='font-size:0.72rem;color:#8A8278;'>IPMS · Manual What-If Analysis</div>
</div>
""", unsafe_allow_html=True)