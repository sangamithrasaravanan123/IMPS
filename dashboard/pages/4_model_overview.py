"""
Page 4: Model Overview — Metrics, Training, Comparisons
Matches IPMS design system: Bebas Neue · DM Sans · JetBrains Mono
Warm Cream + Ink Dark + Gold accent
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import json, os, sys

st.set_page_config(
    page_title="Model Overview | IPMS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_loader import load_metrics, load_publication_results, RESULTS_DIR

# ── Design system CSS ─────────────────────────────────────────────────────────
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
[data-testid="stSidebar"] { background: var(--ink) !important; border-right: 1px solid #2E2B26 !important; }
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

/* ── Metric strip ── */
.metric-grid {
    display: grid; gap: 1px; background: var(--border);
    border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin-bottom: 2rem;
}
.metric-cell { background: var(--card-bg); padding: 1.3rem 1.5rem; }
.metric-cell:first-child { border-radius: 11px 0 0 11px; }
.metric-cell:last-child  { border-radius: 0 11px 11px 0; }
.metric-label { font-size: 0.68rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted); font-weight: 500; margin-bottom: 0.4rem; }
.metric-value { font-family: 'Bebas Neue', sans-serif; font-size: 1.9rem; letter-spacing: 0.04em; color: var(--ink); line-height: 1; }
.metric-badge { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: var(--gold); background: rgba(201,151,58,0.1); border: 1px solid rgba(201,151,58,0.25); border-radius: 4px; padding: 2px 7px; margin-top: 0.35rem; }

/* ── Summary / insight card ── */
.summary-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 14px; padding: 1.5rem; }
.summary-card h4 { font-size: 0.7rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted); margin: 0 0 0.9rem; }
.summary-row { display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; border-bottom: 1px solid var(--surface); font-size: 0.84rem; }
.summary-row:last-child { border-bottom: none; }
.summary-key { color: var(--muted); }
.summary-val { color: var(--ink); font-weight: 600; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* ── Architecture box ── */
.arch-box {
    background: var(--ink); border-radius: 14px; padding: 2rem 2.2rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
    color: #D4CFC7; line-height: 1.75; overflow-x: auto;
}
.arch-highlight { color: var(--gold-lt); }
.arch-dim       { color: #5A5650; }

/* ── Dataframe overrides ── */
[data-testid="stDataFrame"] { border-radius: 12px !important; overflow: hidden !important; }
[data-testid="stDataFrame"] th {
    font-family: 'DM Sans', sans-serif !important; font-size: 0.72rem !important;
    letter-spacing: 0.1em !important; text-transform: uppercase !important;
    color: var(--muted) !important; background: var(--surface) !important;
}
[data-testid="stDataFrame"] td {
    font-family: 'JetBrains Mono', monospace !important; font-size: 0.82rem !important;
    color: var(--ink) !important;
}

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
def get_all_data():
    return load_metrics(), load_publication_results()

try:
    metrics, pub = get_all_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Extract key values safely
rmse  = metrics.get('rmse')  or metrics.get('test_rmse')
mae   = metrics.get('mae')   or metrics.get('test_mae')
r2    = metrics.get('r2')    or metrics.get('test_r2')
PARAMS = 924225

# S-score context note
# S = sum of exp(-e/13) for early preds + exp(e/10) for late preds
# lower is better


# ── Page header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-eyebrow'>Performance Analysis · Experimental Results</div>
<h1 class='page-title'>Model Overview</h1>
<p class='page-sub'>Architecture details, training convergence, baseline comparisons, ablation results, and generalization analysis</p>
""", unsafe_allow_html=True)


# ── Headline metrics ──────────────────────────────────────────────────────────
rmse_str  = f"{rmse:.2f}"  if isinstance(rmse,  (int,float)) else "—"
mae_str   = f"{mae:.2f}"   if isinstance(mae,   (int,float)) else "—"
r2_str    = f"{r2:.4f}"    if isinstance(r2,    (int,float)) else "—"
r2_pct    = f"{r2*100:.1f}%" if isinstance(r2, (int,float)) else "—"

st.markdown(f"""
<div class='metric-grid' style='grid-template-columns:repeat(5,1fr);'>
  <div class='metric-cell'>
    <div class='metric-label'>RMSE</div>
    <div class='metric-value'>{rmse_str}</div>
    <div class='metric-badge'>cycles</div>
  </div>
  <div class='metric-cell'>
    <div class='metric-label'>MAE</div>
    <div class='metric-value'>{mae_str}</div>
    <div class='metric-badge'>cycles</div>
  </div>
  <div class='metric-cell'>
    <div class='metric-label'>R² Score</div>
    <div class='metric-value'>{r2_pct}</div>
    <div class='metric-badge'>variance explained</div>
  </div>
  <div class='metric-cell'>
    <div class='metric-label'>Parameters</div>
    <div class='metric-value'>924K</div>
    <div class='metric-badge'>trainable</div>
  </div>
  <div class='metric-cell'>
    <div class='metric-label'>Architecture</div>
    <div class='metric-value'>3-Path</div>
    <div class='metric-badge'>Fusion Hybrid</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Training convergence ──────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Training Convergence</div>", unsafe_allow_html=True)

if 'stable_training_history' in pub:
    hist    = pub['stable_training_history']
    train_l = hist.get('train_losses', [])
    val_l   = hist.get('val_losses',   [])
    epochs  = list(range(1, len(train_l) + 1))

    # Derived: best epoch, convergence epoch (val loss within 2% of min)
    best_epoch  = int(np.argmin(val_l)) + 1  if val_l else "—"
    best_val    = min(val_l)                  if val_l else None
    final_train = train_l[-1]                 if train_l else None
    final_val   = val_l[-1]                   if val_l else None
    overfit_gap = (final_val - final_train) / max(final_train, 1e-9) * 100 if (final_val and final_train) else None

    # Early convergence: first epoch where val loss < 110% of best
    conv_epoch = next((i+1 for i, v in enumerate(val_l) if v < best_val * 1.10), len(val_l)) if val_l else "—"

    chart_col, stat_col = st.columns([2.2, 1])

    with chart_col:
        fig_t = go.Figure()

        # Best epoch marker
        if val_l:
            fig_t.add_vline(
                x=best_epoch, line=dict(color='#C9973A', width=1, dash='dash'),
                annotation_text=f'Best epoch {best_epoch}',
                annotation_font=dict(size=9, color='#C9973A', family='JetBrains Mono'),
                annotation_position='top right'
            )

        fig_t.add_trace(go.Scatter(
            x=epochs, y=train_l, mode='lines', name='Train Loss',
            line=dict(color='#C9973A', width=2.5),
            hovertemplate='Epoch %{x}<br>Train: %{y:.4f}<extra></extra>'
        ))
        fig_t.add_trace(go.Scatter(
            x=epochs, y=val_l, mode='lines', name='Val Loss',
            line=dict(color='#2D8B60', width=2.5),
            hovertemplate='Epoch %{x}<br>Val: %{y:.4f}<extra></extra>'
        ))

        fig_t.update_layout(
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
            font=dict(color='#1C1A17', family='DM Sans', size=12),
            xaxis=dict(title='Epoch', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            yaxis=dict(title='Huber Loss', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            legend=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='#E0D9CE', borderwidth=1,
                        font=dict(size=11, color='#8A8278'), x=0.98, y=0.98, xanchor='right'),
            height=340,
            margin=dict(t=20, b=50, l=65, r=30),
            hovermode='x unified'
        )
        st.plotly_chart(fig_t, use_container_width=True)

        curve_path = os.path.join(RESULTS_DIR, 'plots', 'training_curve_stable.png')
        if os.path.exists(curve_path):
            with st.expander("Original Training Curve (Kaggle)"):
                st.image(curve_path, use_container_width=True)

    with stat_col:
        rows = [
            ("Total epochs",   str(len(train_l))),
            ("Best epoch",     str(best_epoch)),
            ("Conv. epoch",    str(conv_epoch)),
            ("Best val loss",  f"{best_val:.4f}" if best_val else "—"),
            ("Final train",    f"{final_train:.4f}" if final_train else "—"),
            ("Final val",      f"{final_val:.4f}" if final_val else "—"),
            ("Overfit gap",    f"{overfit_gap:+.1f}%" if overfit_gap is not None else "—"),
        ]
        st.markdown(
            "<div class='summary-card'><h4>Training Statistics</h4>"
            + "".join(
                f"<div class='summary-row'><span class='summary-key'>{k}</span>"
                
                for k, v in rows
            )
            + "</div>",
            unsafe_allow_html=True
        )

        # Train/val loss delta chart (gap over time)
        if train_l and val_l:
            gap = [v - t for v, t in zip(val_l, train_l)]
            fig_gap = go.Figure()
            fig_gap.add_trace(go.Scatter(
                x=epochs, y=gap, mode='lines',
                line=dict(color='#C94040' if (gap[-1] if gap else 0) > 0 else '#2D8B60', width=1.5),
                fill='tozeroy', fillcolor='rgba(201,64,64,0.06)',
                hovertemplate='Epoch %{x}<br>Gap: %{y:.4f}<extra></extra>'
            ))
            fig_gap.add_hline(y=0, line=dict(color='#C0BAB0', width=1))
            fig_gap.update_layout(
                paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
                font=dict(color='#1C1A17', family='DM Sans', size=10),
                xaxis=dict(title='Epoch', gridcolor='#EAE4DA',
                           tickfont=dict(family='JetBrains Mono', size=8, color='#8A8278')),
                yaxis=dict(title='Val−Train gap', gridcolor='#EAE4DA',
                           tickfont=dict(family='JetBrains Mono', size=8, color='#8A8278')),
                height=180, margin=dict(t=5, b=40, l=50, r=15),
                showlegend=False,
                title=dict(text='Generalisation Gap', font=dict(size=10, color='#8A8278'), x=0.5)
            )
            st.plotly_chart(fig_gap, use_container_width=True)


# ── Baseline comparison ────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Baseline Comparison (Gap 2)</div>", unsafe_allow_html=True)

if 'baseline_results' in pub:
    bl = pub['baseline_results']
    name_map = {
        'bilstm':       'BiLSTM',
        'cnn':          'CNN',
        'transformer':  'Transformer',
        'hybrid_ipms':  'Hybrid IPMS ★'
    }

    # Build rows
    rows, rmse_vals, mae_vals, r2_vals, s_vals, model_names = [], [], [], [], [], []
    for key, label in name_map.items():
        if key not in bl: continue
        d = bl[key]
        rows.append({
            'Model':     label,
            'Params':    f"{d['params']:,}",
            'RMSE':      f"{d['rmse']:.3f}",
            'MAE':       f"{d['mae']:.3f}",
            'R²':        f"{d['r2']:.4f}",
            'S-Score':   f"{d['s_score']:,.0f}",
            'Epochs':    str(d['epochs']),
        })
        rmse_vals.append(d['rmse']); mae_vals.append(d['mae'])
        r2_vals.append(d['r2']);     s_vals.append(d['s_score'])
        model_names.append(label)

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Best model index
    best_idx   = s_vals.index(min(s_vals)) if s_vals else -1
    bar_colors = ['#C9973A' if i == best_idx else '#C0BAB0' for i in range(len(model_names))]

    tab_s, tab_r, tab_r2 = st.tabs(["S-Score  (↓ better)", "RMSE  (↓ better)", "R²  (↑ better)"])

    with tab_s:
        fig_s = go.Figure(go.Bar(
            x=model_names, y=s_vals,
            marker=dict(color=bar_colors, line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:,.0f}' for v in s_vals], textposition='outside',
            textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
            hovertemplate='<b>%{x}</b><br>S-Score: %{y:,.0f}<extra></extra>'
        ))
        fig_s.update_layout(
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
            font=dict(color='#1C1A17', family='DM Sans', size=12),
            yaxis=dict(title='S-Score (asymmetric, lower = safer)', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            xaxis=dict(tickfont=dict(size=12)),
            height=320, margin=dict(t=15, b=50, l=70, r=30), showlegend=False
        )
        st.plotly_chart(fig_s, use_container_width=True)
        st.markdown(
            "<p style='font-size:0.78rem;color:var(--muted);'>"
            "S-Score penalises <em>late</em> predictions (under-estimating remaining life) more heavily than "
            "early ones — reflecting the asymmetric cost of sending an engine to failure vs. early retirement.</p>",
            unsafe_allow_html=True
        )

    with tab_r:
        fig_r = go.Figure(go.Bar(
            x=model_names, y=rmse_vals,
            marker=dict(color=bar_colors, line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:.3f}' for v in rmse_vals], textposition='outside',
            textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
        ))
        fig_r.update_layout(
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
            font=dict(color='#1C1A17', family='DM Sans', size=12),
            yaxis=dict(title='RMSE (cycles)', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            height=300, margin=dict(t=15, b=50, l=65, r=30), showlegend=False
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with tab_r2:
        fig_r2 = go.Figure(go.Bar(
            x=model_names, y=r2_vals,
            marker=dict(color=bar_colors, line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:.4f}' for v in r2_vals], textposition='outside',
            textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
        ))
        fig_r2.update_layout(
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
            font=dict(color='#1C1A17', family='DM Sans', size=12),
            yaxis=dict(title='R² Score', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            height=300, margin=dict(t=15, b=50, l=65, r=30), showlegend=False
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    # Improvement over best baseline
    if len(rmse_vals) >= 2:
        best_baseline_rmse = min(rmse_vals[:-1]) if len(rmse_vals) > 1 else None
        our_rmse           = rmse_vals[-1]        if rmse_vals else None
        if best_baseline_rmse and our_rmse:
            rmse_imp = (best_baseline_rmse - our_rmse) / best_baseline_rmse * 100
            best_baseline_s = min(s_vals[:-1]) if len(s_vals) > 1 else None
            our_s           = s_vals[-1]        if s_vals else None
            s_imp = (best_baseline_s - our_s) / best_baseline_s * 100 if (best_baseline_s and our_s) else None

            impcols = st.columns(3)
            for col, (label, val, unit) in zip(impcols, [
                ("RMSE improvement vs best baseline", rmse_imp,  "%"),
                ("S-Score improvement",                s_imp,     "%" if s_imp else ""),
                ("Model complexity",                  PARAMS / 1e6, "M params"),
            ]):
                if val is not None:
                    col.markdown(
                        f"<div style='background:var(--card-bg);border:1px solid var(--border);"
                        f"border-radius:12px;padding:1.2rem 1.4rem;text-align:center;'>"
                        f"<div style='font-size:0.68rem;letter-spacing:0.16em;text-transform:uppercase;"
                        f"color:var(--muted);font-weight:500;margin-bottom:0.4rem;'>{label}</div>"
                        f"<div style='font-family:\"Bebas Neue\",sans-serif;font-size:1.8rem;color:var(--green);'>"
                        f"{'↓' if 'improvement' in label else ''}{abs(val):.1f}{unit}</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )


# ── Ablation study ────────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Ablation Study (Gap 1)</div>", unsafe_allow_html=True)

if 'ablation_results' in pub:
    ab     = pub['ablation_results']
    ab_map = {
        'tf_only':   ('Transformer Only',    'Transformer'),
        'tf_stats':  ('TF + Statistics',     'Transformer + Statistics'),
        'tf_anom':   ('TF + Anomaly',        'Transformer + Anomaly'),
        'full':      ('Full Fusion ★',       'Transformer + Anomaly + Statistics'),
    }
    ab_rows, ab_rmse, ab_names = [], [], []
    for key, (label, pathways) in ab_map.items():
        if key not in ab: continue
        d = ab[key]
        ab_rows.append({'Variant': label, 'Pathways': pathways,
                        'RMSE': f"{d['rmse']:.3f}", 'R²': f"{d['r2']:.4f}",
                        'S-Score': f"{d['s_score']:,.0f}"})
        ab_rmse.append(d['rmse']); ab_names.append(label)

    abl_chart, abl_table = st.columns([1.4, 1])

    with abl_chart:
        ab_colors = ['#C9973A' if '★' in n else '#C0BAB0' for n in ab_names]
        fig_ab = go.Figure(go.Bar(
            x=ab_names, y=ab_rmse,
            marker=dict(color=ab_colors, line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:.3f}' for v in ab_rmse], textposition='outside',
            textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
        ))
        # Annotate RMSE delta from baseline
        if ab_rmse:
            base = ab_rmse[0]
            for i, (n, v) in enumerate(zip(ab_names, ab_rmse)):
                if i > 0:
                    delta = base - v
                    fig_ab.add_annotation(
                        x=n, y=v + 0.05,
                        text=f'−{delta:.3f}',
                        font=dict(size=9, color='#2D8B60', family='JetBrains Mono'),
                        showarrow=False, yanchor='bottom'
                    )
        fig_ab.update_layout(
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
            font=dict(color='#1C1A17', family='DM Sans', size=12),
            yaxis=dict(title='RMSE (cycles)', gridcolor='#EAE4DA',
                       title_font=dict(size=11, color='#8A8278'),
                       tickfont=dict(family='JetBrains Mono', size=9)),
            xaxis=dict(tickfont=dict(size=11)),
            height=320, margin=dict(t=35, b=50, l=65, r=30), showlegend=False,
            title=dict(text='RMSE by Ablation Variant', font=dict(size=12, color='#8A8278'), x=0.5)
        )
        st.plotly_chart(fig_ab, use_container_width=True)

    with abl_table:
        st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)

        # Contribution of each path
        if len(ab_rmse) >= 4:
            base_rmse   = ab_rmse[0] if ab_rmse else 0
            stats_gain  = ab_rmse[1] - ab_rmse[3] if len(ab_rmse) > 3 else 0  # full vs no-stats
            anom_gain   = ab_rmse[2] - ab_rmse[3] if len(ab_rmse) > 3 else 0  # full vs no-anom
            total_gain  = base_rmse  - ab_rmse[-1] if ab_rmse else 0

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                "<div class='summary-card'><h4>Path Contribution</h4>"
                + "".join(
                    f"<div class='summary-row'><span class='summary-key'>{k}</span>"
                    f"<span class='summary-val' style='color:#2D8B60;'>{v}</span></div>"
                    for k, v in [
                        ("Statistics path",  f"−{stats_gain:.3f} RMSE"),
                        ("Anomaly path",     f"−{anom_gain:.3f} RMSE"),
                        ("Combined gain",    f"−{total_gain:.3f} RMSE"),
                    ]
                )
                + "</div>",
                unsafe_allow_html=True
            )

    st.markdown(
        "<p style='font-size:0.78rem;color:var(--muted);margin-top:0.5rem;'>"
        "Each fusion path adds complementary signal — the anomaly encoder captures autoencoder reconstruction "
        "divergence (distribution shift), while statistics capture global sensor behaviour "
        "independent of the Transformer's sequential attention.</p>",
        unsafe_allow_html=True
    )


# ── Per-dataset generalization ─────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Per-Dataset Generalization (Gap 4)</div>", unsafe_allow_html=True)

if 'per_dataset_results' in pub:
    pdr    = pub['per_dataset_results']
    ds_map = {
        'DS01': ('DS01', 'Single HPC Fault',       '#C9973A'),
        'DS02': ('DS02', 'Different Conditions',    '#2D8B60'),
        'DS03': ('DS03', 'Dual Faults',             '#C94040'),
    }

    ds_rows, radar_data = [], {}
    for key, (short, desc, _) in ds_map.items():
        if key not in pdr: continue
        d = pdr[key]
        ds_rows.append({'Dataset': f'{short} — {desc}',
                        'RMSE': f"{d['rmse']:.3f}", 'MAE': f"{d['mae']:.3f}",
                        'R²': f"{d['r2']:.4f}", 'S-Score': f"{d['s_score']:,.0f}",
                        'Windows': f"{d.get('test_windows','N/A'):,}"})
        radar_data[key] = d

    table_col, radar_col = st.columns([1.2, 1])

    with table_col:
        st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)

        # Difficulty comparison bar
        if len(ds_rows) >= 2:
            ds_rmses  = [pdr[k]['rmse']  for k in ds_map if k in pdr]
            ds_labels = [f"{ds_map[k][0]}" for k in ds_map if k in pdr]
            ds_cols   = [ds_map[k][2]     for k in ds_map if k in pdr]

            fig_ds = go.Figure(go.Bar(
                x=ds_labels, y=ds_rmses,
                marker=dict(color=ds_cols, line=dict(color='rgba(0,0,0,0)')),
                text=[f'{v:.3f}' for v in ds_rmses], textposition='outside',
                textfont=dict(color='#8A8278', size=11, family='JetBrains Mono'),
            ))
            fig_ds.update_layout(
                paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
                font=dict(color='#1C1A17', family='DM Sans', size=12),
                yaxis=dict(title='RMSE per dataset', gridcolor='#EAE4DA',
                           title_font=dict(size=11, color='#8A8278'),
                           tickfont=dict(family='JetBrains Mono', size=9)),
                height=260, margin=dict(t=15, b=40, l=65, r=30), showlegend=False
            )
            st.plotly_chart(fig_ds, use_container_width=True)

    with radar_col:
        if radar_data:
            fig_radar = go.Figure()
            categories = ['RMSE', 'MAE', '1−R²', 'S-Score (×10⁻⁶)']
            for key, d in radar_data.items():
                r_vals = [
                    d['rmse'] / 15,
                    d['mae']  / 10,
                    (1 - d['r2']) * 10,
                    d['s_score'] / 5e6
                ]
                _, desc, col = ds_map[key]
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_vals + [r_vals[0]],
                    theta=categories + [categories[0]],
                    fill='toself',
                    fillcolor=col.replace('#', 'rgba(').replace('C94040', '201,64,64,0.08)').replace('C9973A','201,151,58,0.08)').replace('2D8B60','45,139,96,0.08)'),
                    line=dict(color=col, width=2),
                    name=f"{key} — {desc}"
                ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor='#FAF7F2',
                    radialaxis=dict(gridcolor='#E0D9CE', tickfont=dict(color='#8A8278', size=9, family='JetBrains Mono'), range=[0, 1]),
                    angularaxis=dict(gridcolor='#E0D9CE', tickfont=dict(color='#1C1A17', size=11))
                ),
                paper_bgcolor='#FFFFFF',
                font=dict(color='#1C1A17', family='DM Sans'),
                legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10, color='#8A8278')),
                height=340,
                margin=dict(t=30, b=30, l=50, r=50),
                title=dict(text='Multi-metric Radar', font=dict(size=11, color='#8A8278'), x=0.5)
            )
            st.plotly_chart(fig_radar, use_container_width=True)


# ── Multi-seed robustness ─────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Multi-Seed Robustness (Gap 5)</div>", unsafe_allow_html=True)

if 'multiseed_results' in pub:
    ms   = pub['multiseed_results']
    sm   = ms.get('summary', {})
    runs = ms.get('runs', [])

    # Headline stats
    rmse_m = sm.get('rmse_mean', 0); rmse_s = sm.get('rmse_std', 0)
    mae_m  = sm.get('mae_mean',  0); mae_s  = sm.get('mae_std',  0)
    r2_m   = sm.get('r2_mean',   0); r2_s   = sm.get('r2_std',   0)
    ss_m   = sm.get('s_score_mean', 0); ss_s = sm.get('s_score_std', 0)
    cv_rmse = rmse_s / rmse_m * 100 if rmse_m else 0  # coefficient of variation

    st.markdown(f"""
    <div class='metric-grid' style='grid-template-columns:repeat(5,1fr);'>
      <div class='metric-cell'>
        <div class='metric-label'>RMSE mean</div>
        <div class='metric-value'>{rmse_m:.2f}</div>
        <div class='metric-badge'>±{rmse_s:.2f}</div>
      </div>
      <div class='metric-cell'>
        <div class='metric-label'>MAE mean</div>
        <div class='metric-value'>{mae_m:.2f}</div>
        <div class='metric-badge'>±{mae_s:.2f}</div>
      </div>
      <div class='metric-cell'>
        <div class='metric-label'>R² mean</div>
        <div class='metric-value'>{r2_m:.4f}</div>
        <div class='metric-badge'>±{r2_s:.4f}</div>
      </div>
      <div class='metric-cell'>
        <div class='metric-label'>S-Score mean</div>
        <div class='metric-value'>{ss_m:,.0f}</div>
        <div class='metric-badge'>±{ss_s:,.0f}</div>
      </div>
      <div class='metric-cell'>
        <div class='metric-label'>RMSE CV</div>
        <div class='metric-value'>{cv_rmse:.1f}%</div>
        <div class='metric-badge'>coefficient of var.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if runs:
        run_table_col, run_chart_col = st.columns([1.2, 1])

        with run_table_col:
            st.dataframe(pd.DataFrame([{
                'Seed': r['seed'], 'RMSE': f"{r['rmse']:.4f}",
                'MAE': f"{r['mae']:.4f}", 'R²': f"{r['r2']:.4f}",
                'S-Score': f"{r['s_score']:,.0f}"
            } for r in runs]), use_container_width=True, hide_index=True)

        with run_chart_col:
            seed_labels = [str(r['seed'])  for r in runs]
            seed_rmses  = [r['rmse']       for r in runs]

            # Box-style scatter with mean line
            fig_seed = go.Figure()
            fig_seed.add_trace(go.Scatter(
                x=seed_labels, y=seed_rmses, mode='markers',
                marker=dict(color='#C9973A', size=10, line=dict(color='#FFFFFF', width=1.5)),
                hovertemplate='Seed %{x}<br>RMSE: %{y:.4f}<extra></extra>',
                name='Per-seed RMSE'
            ))
            fig_seed.add_hline(
                y=rmse_m, line=dict(color='#2D8B60', width=1.5, dash='dash'),
                annotation_text=f'Mean {rmse_m:.2f}',
                annotation_font=dict(size=9, color='#2D8B60', family='JetBrains Mono'),
                annotation_position='right'
            )
            # ±1 std band
            fig_seed.add_hrect(
                y0=rmse_m - rmse_s, y1=rmse_m + rmse_s,
                fillcolor='rgba(45,139,96,0.06)',
                line=dict(color='rgba(45,139,96,0.2)', width=1)
            )
            fig_seed.update_layout(
                paper_bgcolor='#FFFFFF', plot_bgcolor='#FAF7F2',
                font=dict(color='#1C1A17', family='DM Sans', size=12),
                xaxis=dict(title='Random Seed', tickfont=dict(family='JetBrains Mono', size=10)),
                yaxis=dict(title='RMSE', gridcolor='#EAE4DA',
                           tickfont=dict(family='JetBrains Mono', size=9)),
                height=280, margin=dict(t=15, b=50, l=60, r=60), showlegend=False,
                title=dict(text='Per-Seed RMSE (±1σ band)', font=dict(size=11, color='#8A8278'), x=0.5)
            )
            st.plotly_chart(fig_seed, use_container_width=True)


# ── Architecture ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-heading'>Model Architecture</div>", unsafe_allow_html=True)

# # ── Three-column path summary cards ─────────────────────────────────────────
# p1, p2, p3 = st.columns(3)

# path_cards = [
#     {
#         "title": "Path 1 · Transformer Encoder",
#         "color": "#3B82C4",
#         "bg":    "rgba(59,130,196,0.06)",
#         "border":"rgba(59,130,196,0.3)",
#         "output": "192d",
#         "rows": [
#             ("Projection",    "R³⁶ → R²⁵⁶ + LayerNorm + Drop(0.1)"),
#             ("Pos. Encoding", "Sinusoidal PE"),
#             ("Layers",        "×8 Enhanced (Pre-Norm)"),
#             ("Attention",     "Multi-Head, 8 heads, d_k=32"),
#             ("FFN",           "Linear(256→1024)→GELU→Linear(1024,256)"),
#             ("Stoch. Depth",  "p = 0.00 → 0.05 (linear)"),
#             ("Pooling",       "Multi-Head Attn. Pool, 4 query vectors"),
#             ("Output",        "4×48 = 192d → Linear(192→192d)"),
#         ]
#     },
#     {
#         "title": "Path 2 · Anomaly Score Embedding",
#         "color": "#2D8B60",
#         "bg":    "rgba(45,139,96,0.06)",
#         "border":"rgba(45,139,96,0.3)",
#         "output": "64d",
#         "rows": [
#             ("AE Input",      "Flatten 50×18 = 900d (raw only, no delta)"),
#             ("Encoder",       "900→512→256→64 (BN + GELU + Drop)"),
#             ("Decoder",       "64→256→512→900 (BN + GELU)"),
#             ("Anom. Score",   "MSE(decoded, original), norm [0,1]"),
#             ("Status",        "PRE-TRAINED · Frozen"),
#             ("Embedding MLP", "FC(1→64)→GELU→Drop, FC(64→64)→GELU→Drop"),
#             ("Output",        "64d anomaly embedding"),
#         ]
#     },
#     {
#         "title": "Path 3 · Statistical Feature Extraction",
#         "color": "#7C3AED",
#         "bg":    "rgba(124,58,237,0.06)",
#         "border":"rgba(124,58,237,0.3)",
#         "output": "128d",
#         "rows": [
#             ("Input",         "B × 50 × 36"),
#             ("Statistics",    "Mean, Std, Min, Max, Range, Skew, Kurt, Trend"),
#             ("Features",      "8 stats × 36 features = 288d"),
#             ("FC Layer 1",    "Linear(288→256) + GELU + Drop(0.2)"),
#             ("FC Layer 2",    "Linear(256→128) + GELU + Drop(0.2)"),
#             ("Output",        "128d statistics vector"),
#         ]
#     },
# ]

# for col, card in zip([p1, p2, p3], path_cards):
#     rows_html = "".join(
#         f"<div class='summary-row'>"
#         f"<span class='summary-key'>{k}</span>"
#         f"<span class='summary-val' style='font-size:0.72rem;max-width:60%;text-align:right;white-space:normal;line-height:1.4;'>{v}</span>"
#         f"</div>"
#         for k, v in card["rows"]
#     )
#     with col:
#         st.markdown(
#             f"<div style='background:{card['bg']};border:1px solid {card['border']};"
#             f"border-top:3px solid {card['color']};border-radius:0 0 12px 12px;padding:1.3rem 1.4rem;height:100%;'>"
#             f"<div style='font-size:0.7rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;"
#             f"color:{card['color']};margin-bottom:0.8rem;'>{card['title']}</div>"
#             f"{rows_html}"
#             f"<div style='margin-top:0.8rem;padding-top:0.6rem;border-top:1px solid {card['border']};'>"
#             f"<span style='font-family:\"Bebas Neue\",sans-serif;font-size:1.4rem;color:{card['color']};'>{card['output']}</span>"
#             f"<span style='font-size:0.72rem;color:var(--muted);margin-left:0.4rem;'>output dim</span>"
#             f"</div></div>",
#             unsafe_allow_html=True
#         )

# st.markdown("<br>", unsafe_allow_html=True)

# # ── Fusion + regression row ───────────────────────────────────────────────────
# fusion_col, reg_col = st.columns([1.2, 1])

# with fusion_col:
#     st.markdown(
#         "<div style='background:rgba(201,151,58,0.06);border:1px solid rgba(201,151,58,0.3);"
#         "border-top:3px solid #C9973A;border-radius:0 0 12px 12px;padding:1.3rem 1.5rem;'>"
#         "<div style='font-size:0.7rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;"
#         "color:#C9973A;margin-bottom:0.8rem;'>Adaptive Gated Fusion with Residual</div>"
#         "<div style='display:flex;gap:1rem;margin-bottom:1rem;'>"
#         + "".join(
#             f"<div style='flex:1;text-align:center;background:{bg};border:1px solid {bc};"
#             f"border-radius:8px;padding:0.5rem;'>"
#             f"<div style='font-family:\"Bebas Neue\",sans-serif;font-size:1.2rem;color:{fc};'>{dim}</div>"
#             f"<div style='font-size:0.65rem;color:var(--muted);'>{label}</div></div>"
#             for dim, label, fc, bg, bc in [
#                 ("192d", "Transformer",  "#3B82C4", "rgba(59,130,196,0.08)",  "rgba(59,130,196,0.25)"),
#                 ("64d",  "Anomaly",      "#2D8B60", "rgba(45,139,96,0.08)",   "rgba(45,139,96,0.25)"),
#                 ("128d", "Statistics",   "#7C3AED", "rgba(124,58,237,0.08)",  "rgba(124,58,237,0.25)"),
#             ]
#         )
#         + "</div>"
#         + "".join(
#             f"<div class='summary-row'><span class='summary-key'>{k}</span>"
#             f"<span class='summary-val'>{v}</span></div>"
#             for k, v in [
#                 ("Concatenate",    "[192+64+128] = 384 dimensions"),
#                 ("Gate Network",   "Linear(384→384)→GELU→Drop(0.2)→Linear(384→384)→Sigmoid"),
#                 ("Gated Fusion",   "fused = concat × gate + concat  (residual skip)"),
#                 ("Normalisation",  "LayerNorm(384)"),
#             ]
#         )
#         + "</div>",
#         unsafe_allow_html=True
#     )

# with reg_col:
#     st.markdown(
#         "<div style='background:rgba(28,26,23,0.04);border:1px solid rgba(28,26,23,0.15);"
#         "border-top:3px solid #1C1A17;border-radius:0 0 12px 12px;padding:1.3rem 1.5rem;'>"
#         "<div style='font-size:0.7rem;font-weight:600;letter-spacing:0.14em;text-transform:uppercase;"
#         "color:var(--ink);margin-bottom:0.8rem;'>Regression Head</div>"
#         + "".join(
#             f"<div class='summary-row'><span class='summary-key'>{k}</span>"
#             f"<span class='summary-val'>{v}</span></div>"
#             for k, v in [
#                 ("FC 1",           "Linear(384→256) → GELU → Drop(0.2)"),
#                 ("FC 2",           "Linear(256→128) → GELU → Drop(0.15)"),
#                 ("FC 3",           "Linear(128→64) → GELU"),
#                 ("Output",         "Linear(64→1) → nan_to_num()"),
#                 ("Output range",   "0 – 125 cycles"),
#                 ("Loss",           "Huber (δ=5.0) + Label Weighting"),
#                 ("Optimizer",      "AdamW (lr=2e-4)"),
#                 ("LR Schedule",    "CosineWarmRestarts (T₀=10)"),
#                 ("Total params",   "5,543,425"),
#             ]
#         )
#         + "<div style='margin-top:1rem;padding:0.6rem 0.8rem;background:rgba(201,64,64,0.08);"
#         "border:1px solid rgba(201,64,64,0.25);border-radius:8px;text-align:center;'>"
#         "<div style='font-family:\"Bebas Neue\",sans-serif;font-size:1.3rem;color:#C94040;letter-spacing:0.08em;'>RUL Prediction</div>"
#         "<div style='font-size:0.72rem;color:var(--muted);'>0 – 125 cycles</div>"
#         "</div>"
#         "</div>",
#         unsafe_allow_html=True
#     )

# ── Full architecture diagram ─────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    "<div style='font-size:0.7rem;font-weight:600;letter-spacing:0.18em;text-transform:uppercase;"
    "color:var(--muted);margin-bottom:0.8rem;'>Full Architecture Diagram</div>",
    unsafe_allow_html=True
)

arch_img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'architecture_diagram.jpg')
# fallback: check outputs folder
if not os.path.exists(arch_img_path):
    arch_img_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'architecture_diagram.jpg')

if os.path.exists(arch_img_path):
    st.markdown(
        "<div style='background:var(--card-bg);border:1px solid var(--border);"
        "border-radius:14px;padding:1.5rem;'>"
        "<p style='font-size:0.78rem;color:var(--muted);margin:0 0 1rem;'>"
        "IPMS: Hybrid Multi-Path Architecture for RUL Prediction</p>",
        unsafe_allow_html=True
    )
    st.image(arch_img_path, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Architecture diagram not found. Place `architecture_diagram.jpg` in the pages/ directory.")

# ── Design rationale ──────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
rationale = [
    ("Why 3 complementary paths?",
     "Each path encodes a different inductive bias: Path 1 captures temporal long-range dependencies via attention, Path 2 detects distributional anomalies via autoencoder reconstruction error, and Path 3 captures global statistical behavior. These signals are largely orthogonal."),
    ("Why freeze the autoencoder (Path 2)?",
     "The AE is pre-trained on healthy-engine windows and used purely as an anomaly detector. Fine-tuning it end-to-end would corrupt the calibrated healthy baseline it uses to measure reconstruction divergence."),
    ("Why adaptive gating with residual?",
     "Path contribution varies by engine age and operating condition. Sigmoid-gated fusion with a residual skip allows the model to dynamically re-weight each path while preserving gradient flow. The residual prevents gate saturation from zeroing out useful signal."),
    ("Why label weighting in the loss?",
     "The N-CMAPSS dataset has far more samples at high RUL than near end-of-life. Label weighting up-samples the critical zone (low RUL), making the model more conservative — it prefers early warnings over late ones."),
]
rat_cols = st.columns(2)
for i, (title, body) in enumerate(rationale):
    with rat_cols[i % 2]:
        st.markdown(
            f"<div style='background:var(--card-bg);border:1px solid var(--border);"
            f"border-left:3px solid var(--gold);border-radius:0 12px 12px 0;"
            f"padding:1rem 1.3rem;margin-bottom:0.8rem;'>"
            f"<div style='font-size:0.76rem;font-weight:600;color:var(--ink);margin-bottom:0.35rem;'>{title}</div>"
            f"<div style='font-size:0.8rem;color:var(--muted);line-height:1.65;'>{body}</div>"
            f"</div>",
            unsafe_allow_html=True
        )


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='margin-top:2.5rem;padding-top:1.2rem;border-top:1px solid var(--border);
     display:flex;justify-content:space-between;align-items:center;'>
    <div style='font-family:"JetBrains Mono",monospace;font-size:0.68rem;color:#8A8278;'>
        RMSE {rmse_str} &nbsp;·&nbsp; R² {r2_str} &nbsp;·&nbsp; 924K params &nbsp;·&nbsp; Hybrid 3-Path Fusion
    </div>
    <div style='font-size:0.72rem;color:#8A8278;'>IPMS · N-CMAPSS Turbofan Dataset</div>
</div>
""", unsafe_allow_html=True)