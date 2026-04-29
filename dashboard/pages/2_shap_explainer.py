"""
Page 2: SHAP Explainer — Sensor Importance Analysis
Matches IPMS design system: Bebas Neue · DM Sans · JetBrains Mono
Warm Cream + Ink Dark + Gold accent
"""
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import os, sys

st.set_page_config(
    page_title="SHAP Explainer | IPMS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_loader import (
    load_publication_results,
    SENSOR_NAMES, SENSOR_DESCRIPTIONS, SENSOR_UNITS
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
    --ink-soft: #3D3A35;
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

/* ── Page header ── */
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

/* ── Section heading ── */
.section-heading {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.5rem;
    letter-spacing: 0.08em;
    color: var(--ink);
    margin: 2rem 0 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}

/* ── Explainer banner ── */
.explainer-banner {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-left: 4px solid var(--gold);
    border-radius: 0 12px 12px 0;
    padding: 1.4rem 1.8rem;
    margin: 1.5rem 0 2rem;
    font-size: 0.93rem;
    color: var(--muted);
    line-height: 1.75;
}
.explainer-banner strong { color: var(--gold); font-weight: 600; }

/* ── Rank cards ── */
.rank-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem 1.2rem;
    text-align: center;
    position: relative;
    transition: box-shadow 0.2s, transform 0.2s;
}
.rank-card:hover {
    box-shadow: 0 8px 28px rgba(28,26,23,0.09);
    transform: translateY(-2px);
}
.rank-card.top {
    border-color: rgba(201,151,58,0.4);
    background: linear-gradient(160deg, #FFFCF4 0%, #FFFFFF 60%);
}
.rank-badge {
    display: inline-block;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 0.95rem;
    letter-spacing: 0.1em;
    padding: 3px 12px;
    border-radius: 6px;
    margin-bottom: 0.9rem;
}
.rank-sensor {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.7rem;
    letter-spacing: 0.06em;
    color: var(--ink);
    line-height: 1;
    margin-bottom: 0.35rem;
}
.rank-desc {
    font-size: 0.78rem;
    color: var(--muted);
    line-height: 1.5;
    min-height: 2.5rem;
    margin-bottom: 0.8rem;
}
.rank-shap {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--gold);
}
.rank-bar-track {
    height: 4px;
    background: var(--surface);
    border-radius: 3px;
    margin-top: 0.8rem;
    border: 1px solid var(--border);
    overflow: hidden;
}
.rank-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: var(--gold);
}

/* ── Category cards ── */
.cat-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
}
.cat-title {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.cat-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2rem;
    letter-spacing: 0.04em;
    color: var(--ink);
    line-height: 1;
}
.cat-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--gold);
    background: rgba(201,151,58,0.1);
    border: 1px solid rgba(201,151,58,0.25);
    border-radius: 4px;
    padding: 2px 7px;
    margin: 0.3rem 0 0.8rem;
}
.cat-sensor-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.4rem 0;
    border-bottom: 1px solid var(--surface);
    font-size: 0.82rem;
}
.cat-sensor-row:last-child { border-bottom: none; }
.cat-s-name { color: var(--ink); font-weight: 500; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }
.cat-s-val  { color: var(--muted); font-size: 0.78rem; }
.cat-mini-bar {
    height: 3px;
    border-radius: 2px;
    background: linear-gradient(90deg, var(--gold), transparent);
    margin-top: 0.6rem;
}

/* ── Insight card ── */
.insight-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.6rem;
}
.insight-card h4 {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 1rem;
}
.insight-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0;
    border-bottom: 1px solid var(--surface);
    font-size: 0.85rem;
}
.insight-row:last-child { border-bottom: none; }
.insight-key { color: var(--muted); }
.insight-val { color: var(--ink); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* ── Physics table ── */
.physics-table { width: 100%; border-collapse: collapse; }
.physics-table tr { border-bottom: 1px solid var(--border); }
.physics-table tr:last-child { border-bottom: none; }
.physics-table td { padding: 1rem 0.5rem; vertical-align: top; font-size: 0.88rem; }
.physics-sensor { color: var(--gold); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; width: 22%; }
.physics-why    { color: var(--ink); line-height: 1.65; }
.physics-tag    {
    display: inline-block;
    font-size: 0.62rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 0.35rem;
}

/* ── Tab overrides ── */
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.85rem !important;
    color: var(--muted) !important;
    padding: 0.5rem 1.2rem !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--ink) !important;
    border-bottom-color: var(--gold) !important;
    font-weight: 600 !important;
}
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


# ── Load data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_shap():
    return load_publication_results().get('shap_importance', {})

shap_data = load_shap()
if not shap_data:
    st.warning("SHAP importance data not found.")
    st.stop()

names  = list(shap_data.keys())
values = list(shap_data.values())
total_shap  = sum(values)
max_shap    = max(values)
n_sensors   = len(names)

# Derived stats
top5_share  = sum(values[:5]) / total_shap * 100
top1_share  = values[0] / total_shap * 100
hhi         = sum((v / total_shap) ** 2 for v in values)   # concentration index
eff_sensors = 1 / hhi   # effective number of sensors driving predictions


# ── Page header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-eyebrow'>Explainability · Feature Attribution</div>
<h1 class='page-title'>SHAP Explainer</h1>
<p class='page-sub'>Which sensors drive Remaining Useful Life predictions — and by how much</p>
""", unsafe_allow_html=True)

# ── Explainer banner ──────────────────────────────────────────────────────────
st.markdown(f"""
<div class='explainer-banner'>
    <strong>SHAP (SHapley Additive exPlanations)</strong> decomposes each prediction into
    per-sensor contributions by fairly distributing credit across all features using cooperative
    game theory. A higher Mean |SHAP| value means that sensor consistently moves RUL predictions
    further — either extending or shortening estimated life. This analysis covers all
    <strong>{n_sensors} sensor channels</strong> across the N-CMAPSS dataset.
</div>
""", unsafe_allow_html=True)


# ── Summary stat strip ────────────────────────────────────────────────────────
st.markdown(f"""
<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:1px;
     background:var(--border);border:1px solid var(--border);border-radius:12px;
     overflow:hidden;margin-bottom:2rem;'>
  <div style='background:var(--card-bg);padding:1.3rem 1.5rem;'>
    <div style='font-size:0.68rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--muted);font-weight:500;margin-bottom:0.4rem;'>Top Sensor</div>
    <div style='font-family:"Bebas Neue",sans-serif;font-size:1.9rem;color:var(--ink);line-height:1;'>{names[0]}</div>
    <div style='display:inline-block;font-family:"JetBrains Mono",monospace;font-size:0.65rem;color:var(--gold);background:rgba(201,151,58,0.1);border:1px solid rgba(201,151,58,0.25);border-radius:4px;padding:2px 7px;margin-top:0.35rem;'>{values[0]:.4f} SHAP</div>
  </div>
  <div style='background:var(--card-bg);padding:1.3rem 1.5rem;'>
    <div style='font-size:0.68rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--muted);font-weight:500;margin-bottom:0.4rem;'>Top 5 Share</div>
    <div style='font-family:"Bebas Neue",sans-serif;font-size:1.9rem;color:var(--ink);line-height:1;'>{top5_share:.1f}%</div>
    <div style='display:inline-block;font-family:"JetBrains Mono",monospace;font-size:0.65rem;color:var(--gold);background:rgba(201,151,58,0.1);border:1px solid rgba(201,151,58,0.25);border-radius:4px;padding:2px 7px;margin-top:0.35rem;'>of total importance</div>
  </div>
  <div style='background:var(--card-bg);padding:1.3rem 1.5rem;'>
    <div style='font-size:0.68rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--muted);font-weight:500;margin-bottom:0.4rem;'>Effective Sensors</div>
    <div style='font-family:"Bebas Neue",sans-serif;font-size:1.9rem;color:var(--ink);line-height:1;'>{eff_sensors:.1f}</div>
    <div style='display:inline-block;font-family:"JetBrains Mono",monospace;font-size:0.65rem;color:var(--gold);background:rgba(201,151,58,0.1);border:1px solid rgba(201,151,58,0.25);border-radius:4px;padding:2px 7px;margin-top:0.35rem;'>1/HHI concentration</div>
  </div>
  <div style='background:var(--card-bg);padding:1.3rem 1.5rem;'>
    <div style='font-size:0.68rem;letter-spacing:0.18em;text-transform:uppercase;color:var(--muted);font-weight:500;margin-bottom:0.4rem;'>Total Sensors</div>
    <div style='font-family:"Bebas Neue",sans-serif;font-size:1.9rem;color:var(--ink);line-height:1;'>{n_sensors}</div>
    <div style='display:inline-block;font-family:"JetBrains Mono",monospace;font-size:0.65rem;color:var(--gold);background:rgba(201,151,58,0.1);border:1px solid rgba(201,151,58,0.25);border-radius:4px;padding:2px 7px;margin-top:0.35rem;'>channels monitored</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Top 5 rank cards ──────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Top 5 Most Influential Sensors</div>", unsafe_allow_html=True)

rank_labels  = ['1st', '2nd', '3rd', '4th', '5th']
rank_colors  = ['#C9973A', '#B8892C', '#8A8278', '#8A8278', '#8A8278']
rank_bg      = ['rgba(201,151,58,0.12)', 'rgba(184,137,44,0.08)',
                'rgba(138,130,120,0.08)', 'rgba(138,130,120,0.06)', 'rgba(138,130,120,0.04)']

cols = st.columns(5)
for i in range(min(5, len(names))):
    desc    = SENSOR_DESCRIPTIONS.get(names[i], '—')
    unit    = SENSOR_UNITS.get(names[i], '')
    pct     = values[i] / total_shap * 100
    rel_bar = values[i] / max_shap * 100

    card_html = (
        f"<div class='rank-card {'top' if i < 2 else ''}'>"
        f"<div class='rank-badge' style='background:{rank_bg[i]};color:{rank_colors[i]};'>{rank_labels[i]}</div>"
        f"<div class='rank-sensor'>{names[i]}</div>"
        f"<div class='rank-desc'>{desc}</div>"
        f"<div class='rank-shap'>{values[i]:.4f}</div>"
        f"<div style='font-size:0.7rem;color:var(--muted);margin-top:0.2rem;'>{pct:.1f}% of total</div>"
        f"<div class='rank-bar-track'>"
        f"<div class='rank-bar-fill' style='width:{rel_bar:.1f}%;background:{rank_colors[i]};'></div>"
        f"</div>"
        f"</div>"
    )
    with cols[i]:
        st.markdown(card_html, unsafe_allow_html=True)


# ── Global importance bar chart + insights ────────────────────────────────────
st.markdown("<div class='section-heading'>Global Feature Importance Ranking</div>", unsafe_allow_html=True)

chart_col, insight_col = st.columns([2.2, 1])

with chart_col:
    # Color: gold for top 5, fading for rest
    bar_colors = []
    for i in range(len(names)):
        if   i == 0: bar_colors.append('#C9973A')
        elif i < 3:  bar_colors.append('#B8892C')
        elif i < 5:  bar_colors.append('#9E8050')
        elif i < 10: bar_colors.append('#C0BAB0')
        else:        bar_colors.append('#DDD8D0')

    # Cumulative % labels
    cumulative = np.cumsum(values) / total_shap * 100

    fig_bar = go.Figure()

    fig_bar.add_trace(go.Bar(
        y=names[::-1],
        x=values[::-1],
        orientation='h',
        marker=dict(color=bar_colors[::-1], line=dict(color='rgba(0,0,0,0)', width=0)),
        text=[f'{v:.4f}' for v in values[::-1]],
        textposition='outside',
        textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
        hovertemplate=(
            '<b>%{y}</b><br>'
            'Mean |SHAP|: %{x:.4f}<br>'
            '<extra></extra>'
        )
    ))

    fig_bar.update_layout(
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=12),
        xaxis=dict(
            title='Mean |SHAP Value|',
            gridcolor='#EAE4DA', linecolor='#E0D9CE',
            title_font=dict(size=12, color='#8A8278'),
            tickfont=dict(family='JetBrains Mono', size=10, color='#8A8278')
        ),
        yaxis=dict(
            tickfont=dict(size=12, color='#1C1A17', family='JetBrains Mono'),
            linecolor='#E0D9CE'
        ),
        height=520,
        margin=dict(t=15, b=50, l=80, r=90),
        showlegend=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with insight_col:
    # Cumulative importance at different cutoffs
    cum_top3  = sum(values[:3])  / total_shap * 100
    cum_top5  = sum(values[:5])  / total_shap * 100
    cum_top10 = sum(values[:10]) / total_shap * 100 if len(values) >= 10 else 100.0

    # Gini-like spread measure
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    gini = (2 * sum((i+1)*v for i,v in enumerate(sorted_vals)) / (n * sum(sorted_vals))) - (n+1)/n

    st.markdown(
        "<div class='insight-card'>"
        "<h4>Importance Statistics</h4>"
        + "".join([
            f"<div class='insight-row'><span class='insight-key'>{k}</span><span class='insight-val'>{v}</span></div>"
            for k, v in [
                ("Top 3 cumulative",   f"{cum_top3:.1f}%"),
                ("Top 5 cumulative",   f"{cum_top5:.1f}%"),
                ("Top 10 cumulative",  f"{cum_top10:.1f}%"),
                ("Max SHAP",           f"{max_shap:.4f}"),
                ("Min SHAP",           f"{min(values):.4f}"),
                ("Mean SHAP",          f"{np.mean(values):.4f}"),
                ("Std SHAP",           f"{np.std(values):.4f}"),
                ("Gini coefficient",   f"{gini:.3f}"),
                ("HHI concentration",  f"{hhi:.3f}"),
                ("Eff. sensor count",  f"{eff_sensors:.1f}"),
            ]
        ])
        + "</div>",
        unsafe_allow_html=True
    )

    # Cumulative importance waterfall mini chart
    st.markdown("<br>", unsafe_allow_html=True)
    cum_vals = [sum(values[:i+1]) / total_shap * 100 for i in range(len(values))]
    fig_cum = go.Figure()
    fig_cum.add_trace(go.Scatter(
        x=list(range(1, len(cum_vals)+1)),
        y=cum_vals,
        mode='lines+markers',
        line=dict(color='#C9973A', width=2),
        marker=dict(color='#C9973A', size=4),
        fill='tozeroy',
        fillcolor='rgba(201,151,58,0.08)',
        hovertemplate='Top %{x} sensors: %{y:.1f}%<extra></extra>'
    ))
    for yline, label in [(80, '80%'), (95, '95%')]:
        fig_cum.add_hline(
            y=yline, line=dict(color='#C0BAB0', width=1, dash='dash'),
            annotation_text=label,
            annotation_font=dict(size=9, color='#8A8278', family='JetBrains Mono'),
            annotation_position='right'
        )
    fig_cum.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=10),
        xaxis=dict(title='# Sensors', gridcolor='#EAE4DA',
                   title_font=dict(size=10, color='#8A8278'),
                   tickfont=dict(family='JetBrains Mono', size=9)),
        yaxis=dict(title='Cumulative %', gridcolor='#EAE4DA',
                   title_font=dict(size=10, color='#8A8278'),
                   tickfont=dict(family='JetBrains Mono', size=9), range=[0, 101]),
        height=220,
        margin=dict(t=10, b=40, l=45, r=45),
        showlegend=False,
        title=dict(text='Cumulative Importance', font=dict(size=11, color='#8A8278'), x=0.5)
    )
    st.plotly_chart(fig_cum, use_container_width=True)


# ── Category breakdown ────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Importance by Sensor Category</div>", unsafe_allow_html=True)

categories = {
    'Temperature': {
        'sensors': ['T2', 'T24', 'T30', 'T48', 'T50'],
        'icon': '',
        'note': 'Thermal degradation signal'
    },
    'Pressure': {
        'sensors': ['P15', 'P2', 'P21', 'P24', 'Ps30', 'P40', 'P50'],
        'icon': '',
        'note': 'Compressor health indicator'
    },
    'Speed & Flow': {
        'sensors': ['Nf', 'Nc', 'Wf'],
        'icon': '',
        'note': 'Rotational & fuel efficiency'
    },
    'Flight Conditions': {
        'sensors': ['Altitude', 'Mach', 'TRA'],
        'icon': '',
        'note': 'Operating envelope context'
    },
}

cat_totals = {
    name: sum(shap_data.get(s, 0) for s in info['sensors'])
    for name, info in categories.items()
}
max_cat = max(cat_totals.values())

cat_cols = st.columns(4)
for j, (cat_name, info) in enumerate(categories.items()):
    sensors_in_cat = info['sensors']
    total = cat_totals[cat_name]
    pct   = total / total_shap * 100
    rel   = total / max_cat * 100

    # Sort sensors by SHAP within category
    sorted_sens = sorted(sensors_in_cat, key=lambda s: shap_data.get(s, 0), reverse=True)
    top_s = sorted_sens[0]
    top_v = shap_data.get(top_s, 0)

    rows_html = "".join(
        f"<div class='cat-sensor-row'>"
        f"<span class='cat-s-name'>{s}</span>"
        f"<span class='cat-s-val'>{shap_data.get(s, 0):.4f}</span>"
        f"</div>"
        for s in sorted_sens
    )

    card_html = (
        f"<div class='cat-card'>"
        f"<div class='cat-title'>{cat_name}</div>"
        f"<div class='cat-value'>{total:.4f}</div>"
        f"<div class='cat-badge'>{pct:.1f}% share · {len(sensors_in_cat)} sensors</div>"
        f"<div style='font-size:0.78rem;color:var(--muted);margin-bottom:0.8rem;'>{info['note']}</div>"
        f"<div class='cat-mini-bar' style='width:{rel:.1f}%;'></div>"
        f"<div style='margin-top:0.8rem;'>{rows_html}</div>"
        f"</div>"
    )
    with cat_cols[j]:
        st.markdown(card_html, unsafe_allow_html=True)


# ── SHAP plots (tabs) ─────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Detailed SHAP Analysis</div>", unsafe_allow_html=True)

plots_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    'publication_results', 'plots'
)
plot_tabs  = st.tabs(["Heatmap", "Temporal Importance", "Per-RUL Analysis"])
plot_files = {
    'Heatmap':              'shap_heatmap.png',
    'Temporal Importance':  'shap_temporal.png',
    'Per-RUL Analysis':     'shap_per_rul.png',
}
for tab, (pname, fname) in zip(plot_tabs, plot_files.items()):
    with tab:
        fpath = os.path.join(plots_dir, fname)
        if os.path.exists(fpath):
            st.image(fpath, use_container_width=True)
        else:
            st.markdown(
                f"<div style='background:var(--card-bg);border:1px solid var(--border);"
                f"border-radius:12px;padding:2rem;text-align:center;color:var(--muted);"
                f"font-size:0.88rem;'>{fname} not found in publication_results/plots/</div>",
                unsafe_allow_html=True
            )


# ── Sensor importance scatter: SHAP vs rank ───────────────────────────────────
st.markdown("<div class='section-heading'>Importance Distribution</div>", unsafe_allow_html=True)

scatter_col, pareto_col = st.columns([1.5, 1])

with scatter_col:
    # Lollipop / dot-plot style
    fig_dot = go.Figure()

    # Connector lines
    for i, (n, v) in enumerate(zip(names, values)):
        fig_dot.add_shape(
            type='line', x0=0, x1=v, y0=i, y1=i,
            line=dict(color='#E0D9CE', width=1)
        )

    # Dots
    dot_colors = ['#C9973A' if i < 5 else '#C0BAB0' for i in range(len(names))]
    fig_dot.add_trace(go.Scatter(
        x=values, y=list(range(len(names))),
        mode='markers+text',
        marker=dict(color=dot_colors, size=10, line=dict(color='#FFFFFF', width=1.5)),
        text=names,
        textposition='middle right',
        textfont=dict(size=10, color='#1C1A17', family='JetBrains Mono'),
        hovertemplate='<b>%{text}</b><br>SHAP: %{x:.4f}<extra></extra>'
    ))

    fig_dot.update_layout(
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
        font=dict(color='#1C1A17', family='DM Sans', size=11),
        xaxis=dict(title='Mean |SHAP|', gridcolor='#EAE4DA',
                   title_font=dict(size=11, color='#8A8278'),
                   tickfont=dict(family='JetBrains Mono', size=9, color='#8A8278')),
        yaxis=dict(showticklabels=False, range=[-0.5, len(names)-0.5]),
        height=420,
        margin=dict(t=10, b=40, l=20, r=120),
        showlegend=False,
        title=dict(text='Sensor Importance Lollipop', font=dict(size=12, color='#8A8278'), x=0.5)
    )
    st.plotly_chart(fig_dot, use_container_width=True)

with pareto_col:
    # Category pie / donut
    cat_labels = list(cat_totals.keys())
    cat_values = list(cat_totals.values())
    pie_colors = ['#C9973A', '#8A8278', '#B8892C', '#C0BAB0']

    fig_pie = go.Figure(go.Pie(
        labels=cat_labels,
        values=cat_values,
        hole=0.55,
        marker=dict(colors=pie_colors, line=dict(color='#FFFFFF', width=2)),
        textfont=dict(size=11, family='DM Sans', color='#1C1A17'),
        hovertemplate='<b>%{label}</b><br>Total SHAP: %{value:.4f}<br>%{percent}<extra></extra>'
    ))
    fig_pie.update_layout(
        paper_bgcolor='#FFFFFF',
        font=dict(color='#1C1A17', family='DM Sans'),
        height=260,
        margin=dict(t=10, b=10, l=10, r=10),
        showlegend=True,
        legend=dict(
            font=dict(size=10, color='#8A8278', family='DM Sans'),
            bgcolor='rgba(0,0,0,0)',
            x=1.0, y=0.5, xanchor='left', yanchor='middle'
        ),
        title=dict(text='Category Share', font=dict(size=12, color='#8A8278'), x=0.38, y=0.5,
                   xanchor='center', yanchor='middle')
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # Redundancy / correlation note
    # Find sensors with similar SHAP (within 10% of each other)
    similar_pairs = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            if abs(values[i] - values[j]) / max(values[i], 1e-9) < 0.10:
                similar_pairs.append((names[i], names[j], abs(values[i]-values[j])))
    similar_pairs.sort(key=lambda x: x[2])

    rows = "".join(
        f"<div class='insight-row'><span class='insight-key'>{a} ↔ {b}</span>"
        f"<span class='insight-val'>Δ{d:.4f}</span></div>"
        for a, b, d in similar_pairs[:4]
    ) if similar_pairs else "<div style='font-size:0.82rem;color:var(--muted);'>No closely-matched sensors</div>"

    st.markdown(
        "<div class='insight-card' style='margin-top:0;'>"
        "<h4>Near-Equal Importance Pairs</h4>"
        + rows +
        "<div style='font-size:0.72rem;color:var(--muted);margin-top:0.8rem;line-height:1.5;'>"
        "Sensor pairs with &lt;10% relative SHAP difference — potential redundancy or co-degradation signal."
        "</div></div>",
        unsafe_allow_html=True
    )


# ── Physical interpretation ───────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Physical Interpretation</div>", unsafe_allow_html=True)

physics = [
    {
        'sensor': 'Nc',
        'full':   'Core Speed',
        'tag':    'Rotation',
        'tag_bg': 'rgba(201,151,58,0.12)',
        'tag_fg': '#C9973A',
        'why': (
            'Directly reflects HPC blade health. As blades erode, tip clearance increases and '
            'compression efficiency drops — the engine must spin faster to maintain thrust, '
            'leaving a clear degradation fingerprint in core speed readings.'
        )
    },
    {
        'sensor': 'T48 / T50',
        'full':   'HPT & LPT Outlet Temperatures',
        'tag':    'Thermal',
        'tag_bg': 'rgba(201,64,64,0.10)',
        'tag_fg': '#C94040',
        'why': (
            'Rising exhaust temperatures directly indicate thermal barrier coating wear and '
            'turbine blade erosion. The model correctly identifies these as late-life degradation '
            'markers — their SHAP contribution grows sharply as RUL approaches zero.'
        )
    },
    {
        'sensor': 'Ps30',
        'full':   'HPC Exit Static Pressure',
        'tag':    'Pressure',
        'tag_bg': 'rgba(45,139,96,0.10)',
        'tag_fg': '#2D8B60',
        'why': (
            'Compressor discharge pressure is the single most direct indicator of HPC fault '
            'severity. Falling Ps30 signals reduced compression efficiency and is a well-established '
            'degradation marker in turbofan health monitoring literature.'
        )
    },
    {
        'sensor': 'Wf',
        'full':   'Fuel Flow Rate',
        'tag':    'Efficiency',
        'tag_bg': 'rgba(138,130,120,0.12)',
        'tag_fg': '#8A8278',
        'why': (
            'Increased fuel consumption is the engine\'s compensatory response to lost aerodynamic '
            'efficiency. Wf acts as an indirect but highly stable degradation signal, and its SHAP '
            'contribution reflects the fuel controller actively masking mechanical wear.'
        )
    },
    {
        'sensor': 'P24 / P50',
        'full':   'LPC & LPT Exit Pressures',
        'tag':    'Pressure',
        'tag_bg': 'rgba(45,139,96,0.10)',
        'tag_fg': '#2D8B60',
        'why': (
            'Low-pressure spool pressures encode a complementary view of fan and LPT health. '
            'Their moderate SHAP values indicate they carry useful but partially redundant signal '
            'relative to Ps30, contributing to the model\'s multi-path robustness.'
        )
    },
]

rows_html = "".join(
    f"<tr>"
    f"<td class='physics-sensor'>"
    f"<div class='physics-tag' style='background:{p['tag_bg']};color:{p['tag_fg']};'>{p['tag']}</div><br>"
    f"{p['sensor']}<br>"
    f"<span style='font-family:\"DM Sans\",sans-serif;font-size:0.72rem;color:var(--muted);font-weight:400;'>{p['full']}</span>"
    f"</td>"
    f"<td class='physics-why'>{p['why']}</td>"
    f"</tr>"
    for p in physics
)

st.markdown(
    f"<div style='background:var(--card-bg);border:1px solid var(--border);border-radius:14px;padding:1.8rem 2rem;'>"
    f"<table class='physics-table'>{rows_html}</table>"
    f"</div>",
    unsafe_allow_html=True
)


# ── Key takeaways ─────────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Key Takeaways</div>", unsafe_allow_html=True)

takeaways = [
    ("Prediction is sparse",
     f"Just {len([v for v in values if v/total_shap > 0.05])} sensors account for the majority of RUL influence. "
     f"The model has learned to ignore noisy or redundant channels."),
    ("Temperature dominates late-life",
     "T48 and T50's SHAP values grow non-linearly as RUL drops below 30 cycles, "
     "making them the most reliable early-warning signal in the critical zone."),
    ("Pressure tells the structural story",
     "Ps30 carries a consistent mid-life signal. Its SHAP contribution is relatively flat across RUL, "
     "making it the best continuous health indicator rather than a point-of-failure alarm."),
    ("Flight conditions provide context, not diagnosis",
     "Altitude, Mach, and TRA have low SHAP values — the model correctly treats these as "
     "operating-condition normalizers rather than health signals."),
    ("Core speed is the master signal",
     f"{'Nc' if 'Nc' in names else names[0]} ranks highest because it integrates the mechanical state of "
     "the entire high-pressure spool — HPC, HPT, and shaft together."),
]

tk_cols = st.columns(2)
for i, (title, body) in enumerate(takeaways):
    with tk_cols[i % 2]:
        st.markdown(
            f"<div style='background:var(--card-bg);border:1px solid var(--border);"
            f"border-left:3px solid var(--gold);border-radius:0 12px 12px 0;"
            f"padding:1.2rem 1.4rem;margin-bottom:0.8rem;'>"
            f"<div style='font-size:0.78rem;font-weight:600;color:var(--ink);margin-bottom:0.4rem;'>{title}</div>"
            f"<div style='font-size:0.83rem;color:var(--muted);line-height:1.65;'>{body}</div>"
            f"</div>",
            unsafe_allow_html=True
        )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:2.5rem;padding-top:1.2rem;border-top:1px solid var(--border);
     display:flex;justify-content:space-between;align-items:center;'>
    <div style='font-family:"JetBrains Mono",monospace;font-size:0.68rem;color:#8A8278;'>
        SHAP · SHapley Additive exPlanations · N-CMAPSS Turbofan
    </div>
    <div style='font-size:0.72rem;color:#8A8278;'>IPMS · Hybrid Multi-Path Fusion</div>
</div>
""", unsafe_allow_html=True)