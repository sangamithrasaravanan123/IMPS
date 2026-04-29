"""
IPMS Dashboard — Main Landing Page
Refined Industrial / Luxury Dark Theme
"""
import streamlit as st
import os

st.set_page_config(
    page_title="IPMS Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Inject CSS ─────────────────────────────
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
}

/* ── Global reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--cream) !important;
    font-family: 'DM Sans', sans-serif;
}

/* ── Hide default Streamlit chrome ── */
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
    font-family: 'DM Sans', sans-serif;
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

/* Streamlit page links inside sidebar */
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

/* ── Main content area ── */
[data-testid="stMain"] { background: var(--cream) !important; }
.block-container {
    padding: 3rem 3.5rem 2rem !important;
    max-width: 1200px !important;
}

/* ── Hero section ── */
.hero-eyebrow {
    font-size: 0.7rem;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: var(--gold);
    font-weight: 600;
    margin-bottom: 0.75rem;
}
.hero-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(2.8rem, 5vw, 4.5rem);
    letter-spacing: 0.06em;
    color: var(--ink);
    line-height: 0.95;
    margin: 0 0 1.2rem;
}
.hero-title span { color: var(--gold); }
.hero-sub {
    font-size: 1.05rem;
    color: var(--muted);
    font-weight: 300;
    max-width: 520px;
    line-height: 1.65;
    margin-bottom: 2.5rem;
}

/* ── Divider ── */
.rule {
    border: none;
    border-top: 1px solid var(--border);
    margin: 2rem 0;
}

/* ── Metric tiles ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 3rem;
}
.metric-cell {
    background: var(--card-bg);
    padding: 1.4rem 1.6rem;
}
.metric-cell:first-child { border-radius: 11px 0 0 11px; }
.metric-cell:last-child  { border-radius: 0 11px 11px 0; }
.metric-label {
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--muted);
    font-weight: 500;
    margin-bottom: 0.45rem;
}
.metric-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2rem;
    letter-spacing: 0.04em;
    color: var(--ink);
    line-height: 1;
}
.metric-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--gold);
    background: rgba(201,151,58,0.1);
    border: 1px solid rgba(201,151,58,0.25);
    border-radius: 4px;
    padding: 2px 7px;
    margin-top: 0.4rem;
}

/* ── Nav cards ── */
.cards-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-top: 1.5rem;
}
.nav-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.8rem 1.6rem;
    cursor: pointer;
    transition: all 0.22s ease;
    text-decoration: none;
    display: block;
    position: relative;
    overflow: hidden;
}
.nav-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--gold);
    transform: scaleX(0);
    transform-origin: left;
    transition: transform 0.22s ease;
}
.nav-card:hover {
    border-color: rgba(201,151,58,0.4);
    box-shadow: 0 8px 32px rgba(28,26,23,0.1);
    transform: translateY(-3px);
}
.nav-card:hover::before { transform: scaleX(1); }

.card-icon {
    width: 44px; height: 44px;
    background: var(--ink);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 1.1rem;
    font-size: 1.2rem;
}
.card-title {
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    font-size: 1.05rem;
    color: var(--ink);
    margin-bottom: 0.5rem;
    letter-spacing: -0.01em;
}
.card-desc {
    font-size: 0.85rem;
    color: var(--muted);
    line-height: 1.6;
    font-weight: 300;
}
.card-arrow {
    position: absolute;
    bottom: 1.4rem; right: 1.4rem;
    font-size: 0.9rem;
    color: var(--border);
    transition: all 0.2s;
}
.nav-card:hover .card-arrow {
    color: var(--gold);
    transform: translate(2px, -2px);
}

/* ── Footer strip ── */
.footer-strip {
    margin-top: 3rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.footer-strip .left {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    letter-spacing: 0.05em;
}
.footer-strip .right {
    font-size: 0.75rem;
    color: var(--muted);
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
        <div class='brand'>IPMS</div>
        <div class='sub'>Intelligent Predictive<br>Maintenance System</div>
    </div>
    <div class='nav-label'>Navigation</div>
    """, unsafe_allow_html=True)

    # Use st.page_link for navigation (works with multi-page Streamlit apps)
    st.page_link("app.py",                       label="Home",           )
    st.page_link("pages/1_Engine_Monitor.py",     label="Engine Monitor"  )
    st.page_link("pages/2_SHAP_Explainer.py",     label="SHAP Explainer"  )
    st.page_link("pages/3_Manual_Input.py",       label="Manual Input"    )
    st.page_link("pages/4_Model_Overview.py",     label="Model Overview"  )


# ── Hero ─────────────────────────────────────────
st.markdown("""
<div class='hero-eyebrow'>N-CMAPSS Turbofan Dataset · Hybrid Deep Learning</div>
<h1 class='hero-title'>Predictive<br>Maintenance<br><span>Intelligence</span></h1>
<p class='hero-sub'>
    A hybrid multi-path fusion model for remaining useful life prediction
    on turbofan engines — with explainability built in.
</p>
""", unsafe_allow_html=True)

# ── Metric strip ─────────────────────────────────
st.markdown("""
<div class='metric-grid'>
    <div class='metric-cell'>
        <div class='metric-label'>Model Accuracy</div>
        <div class='metric-value'>86.9%</div>
        <div class='metric-badge'>R² Score</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>RMSE</div>
        <div class='metric-value'>8.13</div>
        <div class='metric-badge'>±0.13 cycles</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>Sensors Monitored</div>
        <div class='metric-value'>18</div>
        <div class='metric-badge'>channels</div>
    </div>
    <div class='metric-cell'>
        <div class='metric-label'>Architecture</div>
        <div class='metric-value'>3-Path</div>
        <div class='metric-badge'>Fusion Hybrid</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Navigation cards ─────────────────────────────
st.markdown("""
<div class='cards-grid'>
    <a class='nav-card' href='/Engine_Monitor'>
        <div class='card-icon'></div>
        <div class='card-title'>Engine Monitor</div>
        <div class='card-desc'>Real-time RUL prediction, anomaly detection, and live engine health status.</div>
        <div class='card-arrow'>↗</div>
    </a>
    <a class='nav-card' href='/SHAP_Explainer'>
        <div class='card-icon'></div>
        <div class='card-title'>SHAP Explainer</div>
        <div class='card-desc'>Understand which sensors drive each prediction — interactive feature attribution.</div>
        <div class='card-arrow'>↗</div>
    </a>
    <a class='nav-card' href='/Manual_Input'>
        <div class='card-icon'></div>
        <div class='card-title'>Manual Input</div>
        <div class='card-desc'>Adjust sensor readings manually and receive instant RUL predictions.</div>
        <div class='card-arrow'>↗</div>
    </a>
    <a class='nav-card' href='/Model_Overview'>
        <div class='card-icon'></div>
        <div class='card-title'>Model Overview</div>
        <div class='card-desc'>Performance metrics, baseline comparisons, ablation studies, and training history.</div>
        <div class='card-arrow'>↗</div>
    </a>
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────
st.markdown("""
<div class='footer-strip'>
    <div class='left'>RMSE 8.13 ± 0.13 &nbsp;·&nbsp; R² 0.869 &nbsp;·&nbsp; Hybrid Multi-Path Fusion</div>
    <div class='right'>N-CMAPSS Turbofan Engine Dataset</div>
</div>
""", unsafe_allow_html=True)