"""
IPMS Dashboard — Model Loader
Supports both v3 (original) and v4 (improved) architectures.
Auto-detects version from model_config.json.
"""
import os, math, json, pickle, warnings
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
WEIGHTS_DIR = os.path.join(PROJECT_DIR, 'model_weights')
RESULTS_DIR = os.path.join(PROJECT_DIR, 'publication_results')
DEVICE = torch.device('cpu')
WINDOW_SIZE = 30  # will be overridden by config

# ── Sensor names ────────────────────────────────────────────
SENSOR_NAMES = [
    'Altitude', 'Mach', 'TRA', 'T2',
    'T24', 'T30', 'T48', 'T50',
    'P15', 'P2', 'P21', 'P24',
    'Ps30', 'P40', 'P50', 'Nf',
    'Nc', 'Wf'
]

SENSOR_UNITS = {
    'Altitude': 'ft', 'Mach': '', 'TRA': '°', 'T2': '°R',
    'T24': '°R', 'T30': '°R', 'T48': '°R', 'T50': '°R',
    'P15': 'psia', 'P2': 'psia', 'P21': 'psia', 'P24': 'psia',
    'Ps30': 'psia', 'P40': 'psia', 'P50': 'psia', 'Nf': 'rpm',
    'Nc': 'rpm', 'Wf': 'pps'
}

SENSOR_DESCRIPTIONS = {
    'Altitude': 'Flight Altitude',
    'Mach': 'Mach Number',
    'TRA': 'Throttle Resolver Angle',
    'T2': 'Fan Inlet Temperature',
    'T24': 'LPC Outlet Temperature',
    'T30': 'HPC Outlet Temperature',
    'T48': 'HPT Outlet Temperature',
    'T50': 'LPT Outlet Temperature',
    'P15': 'Fan Outlet Pressure',
    'P2': 'Fan Inlet Pressure',
    'P21': 'Fan Outlet Pressure (bypass)',
    'P24': 'LPC Outlet Pressure',
    'Ps30': 'HPC Static Pressure',
    'P40': 'Burner Outlet Pressure',
    'P50': 'LPT Outlet Pressure',
    'Nf': 'Fan Speed',
    'Nc': 'Core Speed',
    'Wf': 'Fuel Flow'
}


# ══════════════════════════════════════════════════════════════
# v3 ARCHITECTURE (original)
# ══════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500, do=0.1, dropout=None):
        super().__init__()
        self.drop = nn.Dropout(dropout if dropout is not None else do)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.drop(x + self.pe[:, :x.size(1), :])


class HybridIPMS(nn.Module):
    """v3 architecture — 128d, 4 layers, weighted sum pooling"""
    def __init__(self, num_features, d_model=128, nhead=8, num_layers=4,
                 dim_ff=512, dropout=0.15):
        super().__init__()
        self.num_features = num_features
        self.input_proj = nn.Sequential(nn.Linear(num_features, d_model), nn.LayerNorm(d_model))
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout, 'gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.tf_proj = nn.Linear(d_model, 128)
        self.anomaly_embed = nn.Sequential(
            nn.Linear(1, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.GELU()
        )
        self.stat_embed = nn.Sequential(
            nn.Linear(num_features * 6, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU()
        )
        fusion_dim = 128 + 32 + 64
        self.gate = nn.Sequential(nn.Linear(fusion_dim, fusion_dim), nn.Sigmoid())
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )

    def _compute_stats(self, x):
        mn = x.mean(1); sd = x.std(1)
        mi = x.min(1).values; mx = x.max(1).values
        rng = mx - mi
        md = x.median(1).values
        sk = (mn - md) / (sd + 1e-8)
        return torch.cat([mn, sd, mi, mx, rng, sk], dim=-1)

    def forward(self, x, anomaly_score):
        proj = self.pos_encoder(self.input_proj(x))
        tf_out = self.transformer(proj)
        w = torch.linspace(0.5, 1.5, tf_out.size(1), device=tf_out.device)
        w = w.unsqueeze(0).unsqueeze(-1)
        tf_pooled = self.tf_proj((tf_out * w).sum(dim=1) / w.sum())
        anom_emb = self.anomaly_embed(anomaly_score)
        stat_emb = self.stat_embed(self._compute_stats(x))
        concat = torch.cat([tf_pooled, anom_emb, stat_emb], dim=-1)
        fused = concat * self.gate(concat)
        return self.regressor(fused).squeeze(-1)


# ══════════════════════════════════════════════════════════════
# v4 ARCHITECTURE (improved)
# ══════════════════════════════════════════════════════════════
class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.query = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, T, D = x.shape
        K = self.key_proj(x).view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.value_proj(x).view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        Q = self.query.expand(B, -1, -1, -1)
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ V).squeeze(2)
        out = out.reshape(B, D)
        return self.out_proj(out)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x.div(keep_prob) * random_tensor


class EnhancedTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout, drop_path_rate=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model), nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class HybridIPMS_v4(nn.Module):
    """v4 architecture — 256d, 6 layers, attention pooling, delta features"""
    def __init__(self, num_features, d_model=256, nhead=8, num_layers=6,
                 dim_ff=1024, dropout=0.2):
        super().__init__()
        self.num_features = num_features
        self.input_proj = nn.Sequential(
            nn.Linear(num_features, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout * 0.5)
        )
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        drop_rates = [0.05 * i / max(num_layers - 1, 1) for i in range(num_layers)]
        self.transformer_layers = nn.ModuleList([
            EnhancedTransformerLayer(d_model, nhead, dim_ff, dropout, drop_rates[i])
            for i in range(num_layers)
        ])
        self.tf_norm = nn.LayerNorm(d_model)
        self.attn_pool = MultiHeadAttentionPooling(d_model, n_heads=4)
        self.tf_proj = nn.Sequential(nn.Linear(d_model, 192), nn.GELU(), nn.Dropout(dropout * 0.5))

        self.anomaly_embed = nn.Sequential(
            nn.Linear(1, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64), nn.GELU(),
        )
        n_stats = 8
        self.stat_embed = nn.Sequential(
            nn.Linear(num_features * n_stats, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(),
        )

        fusion_dim = 192 + 64 + 128
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(fusion_dim, fusion_dim), nn.Sigmoid()
        )
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, 1),
        )

    def compute_stats(self, x):
        x_f = x.float()  # Force float32 — x^4 overflows float16
        x_mean = x_f.mean(dim=1); x_std = x_f.std(dim=1)
        x_min = x_f.min(dim=1).values; x_max = x_f.max(dim=1).values
        x_range = x_max - x_min
        x_med = x_f.median(dim=1).values
        x_skew = (x_mean - x_med) / (x_std + 1e-8)
        centered = x_f - x_mean.unsqueeze(1)
        x_kurt = (centered ** 4).mean(dim=1) / ((x_std + 1e-8) ** 4)
        x_kurt = x_kurt.clamp(-100, 100)
        x_trend = x_f[:, -1, :] - x_f[:, 0, :]
        return torch.cat([x_mean, x_std, x_min, x_max, x_range, x_skew, x_kurt, x_trend], dim=-1)

    def forward(self, x, anomaly_score):
        proj = self.pos_encoder(self.input_proj(x))
        for layer in self.transformer_layers:
            proj = layer(proj)
        proj = self.tf_norm(proj)
        tf_pooled = self.tf_proj(self.attn_pool(proj))
        anom_emb = self.anomaly_embed(anomaly_score)
        stat_emb = self.stat_embed(self.compute_stats(x))
        concat = torch.cat([tf_pooled, anom_emb, stat_emb], dim=-1)
        gate = self.gate_net(concat)
        fused = concat * gate + concat
        fused = self.fusion_norm(fused)
        out = self.regressor(fused).squeeze(-1)
        return torch.nan_to_num(out, nan=0.0, posinf=125.0, neginf=0.0)


# ══════════════════════════════════════════════════════════════
# AUTOENCODER (same for both versions)
# ══════════════════════════════════════════════════════════════
class AnomalyAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.GELU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        return self.decoder(self.encoder(x_flat)), x_flat


# ══════════════════════════════════════════════════════════════
# LOADING FUNCTIONS (auto-detect v3 vs v4)
# ══════════════════════════════════════════════════════════════
def load_config():
    with open(os.path.join(WEIGHTS_DIR, 'model_config.json'), 'r') as f:
        config = json.load(f)
    # Update global WINDOW_SIZE
    global WINDOW_SIZE
    WINDOW_SIZE = config.get('window_size', 30)
    return config


def load_scaler():
    pkl_path = os.path.join(WEIGHTS_DIR, 'scaler.pkl')
    try:
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        print("[WARN] scaler.pkl incompatible, creating default scaler")
        scaler = MinMaxScaler()
        config = load_config()
        nf = config.get('num_features_raw', config.get('num_features', 18))
        scaler.fit(np.random.randn(100, nf))
        scaler.data_min_ = np.zeros(nf)
        scaler.data_max_ = np.ones(nf)
        scaler.data_range_ = np.ones(nf)
        scaler.scale_ = np.ones(nf)
        scaler.min_ = np.zeros(nf)
        return scaler


def load_hybrid_model():
    """Auto-detects v3 vs v4 based on config and loads the correct model."""
    config = load_config()
    version = config.get('version', 'v3')

    if version == 'v4':
        model = HybridIPMS_v4(
            num_features=config['num_features'],
            d_model=config['d_model'],
            nhead=config['nhead'],
            num_layers=config['num_layers'],
            dim_ff=config['dim_ff'],
            dropout=config['dropout']
        )
        print(f"[MODEL] Loaded HybridIPMS v4 ({config.get('total_params', '~1.8M')} params)")
    else:
        model = HybridIPMS(
            num_features=config['num_features'],
            d_model=config['d_model'],
            nhead=config['nhead'],
            num_layers=config['num_layers'],
            dim_ff=config['dim_ff'],
            dropout=config['dropout']
        )
        print(f"[MODEL] Loaded HybridIPMS v3 (924K params)")

    weights = torch.load(
        os.path.join(WEIGHTS_DIR, 'ipms_model_weights.pth'),
        map_location=DEVICE
    )
    model.load_state_dict(weights)
    model.eval()
    return model


def load_autoencoder():
    config = load_config()
    ae = AnomalyAutoencoder(config['ae_input_dim'])
    weights = torch.load(
        os.path.join(WEIGHTS_DIR, 'autoencoder_weights.pth'),
        map_location=DEVICE
    )
    ae.load_state_dict(weights)
    ae.eval()
    return ae


def load_metrics():
    with open(os.path.join(WEIGHTS_DIR, 'metrics.json'), 'r') as f:
        return json.load(f)


def load_publication_results():
    results = {}
    for fname in ['ablation_results.json', 'baseline_results.json',
                   'multiseed_results.json', 'per_dataset_results.json',
                   'shap_importance.json', 'stable_training_history.json']:
        fpath = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath, 'r') as f:
                results[fname.replace('.json', '')] = json.load(f)
    return results


# ── Inference Pipeline ──────────────────────────────────────
def compute_anomaly_score(ae_model, window):
    """Compute anomaly score for a single window (WS, 18) — raw features only."""
    with torch.no_grad():
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
        decoded, original = ae_model(x)
        score = ((decoded - original) ** 2).mean().item()
    return score


def predict_rul(model, ae_model, window, scaler=None):
    """
    Predict RUL for a single window.
    Auto-detects v4 (delta features) from model type.
    """
    anom = compute_anomaly_score(ae_model, window)
    with torch.no_grad():
        x = torch.tensor(window, dtype=torch.float32)

        # If v4, add delta features
        if isinstance(model, HybridIPMS_v4):
            delta = torch.diff(x, dim=0, prepend=x[0:1])
            x = torch.cat([x, delta], dim=1)

        x = x.unsqueeze(0)
        a = torch.tensor([[anom]], dtype=torch.float32)
        rul = model(x, a).item()
    return max(0, rul), anom


# ── Simulated Engine Data ───────────────────────────────────
def generate_engine_sequence(n_cycles=200, degradation_rate=0.5, seed=42):
    rng = np.random.RandomState(seed)
    nf = 18
    base = rng.uniform(0.3, 0.7, size=(1, nf))
    t = np.linspace(0, 1, n_cycles).reshape(-1, 1)
    degradation = t ** 1.5 * degradation_rate
    noise = rng.normal(0, 0.02, size=(n_cycles, nf))
    degrad_dir = np.array([
        0.3, 0.0, 0.1, 0.4,
        0.6, 0.7, 0.9, 0.8,
       -0.3,-0.2,-0.3,-0.4,
       -0.5,-0.3,-0.4, -0.2,
        -0.6, 0.5
    ]).reshape(1, nf)
    features = base + degradation * degrad_dir + noise
    features = np.clip(features, 0, 1).astype(np.float32)
    rul = np.linspace(n_cycles - 1, 0, n_cycles).astype(np.float32)
    return features, rul


def get_demo_engines(n_engines=5):
    engines = {}
    configs = [
        {'name': 'Engine A — Gradual Degradation', 'cycles': 200, 'rate': 0.4, 'seed': 42},
        {'name': 'Engine B — Fast Degradation', 'cycles': 120, 'rate': 0.7, 'seed': 123},
        {'name': 'Engine C — Slow Degradation', 'cycles': 300, 'rate': 0.25, 'seed': 456},
        {'name': 'Engine D — Moderate Wear', 'cycles': 180, 'rate': 0.5, 'seed': 789},
        {'name': 'Engine E — Rapid Failure', 'cycles': 80, 'rate': 0.9, 'seed': 2024},
    ]
    for cfg in configs[:n_engines]:
        feats, rul = generate_engine_sequence(cfg['cycles'], cfg['rate'], cfg['seed'])
        engines[cfg['name']] = {'features': feats, 'rul': rul, 'cycles': cfg['cycles']}
    return engines
