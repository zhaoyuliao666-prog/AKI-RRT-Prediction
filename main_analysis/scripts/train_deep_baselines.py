# Deep-learning baselines (LSTM, simplified DuETT-style transformer) on the same split
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from fusion_train_validate import (  # noqa: E402
    load_and_prepare, fuse_and_split, compute_propensity_scores,
    leakage_safe_impute, TARGET, OUTPUT_DIR, BASE_FEATURES, DERIVED_FEATURES,
)

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

STATIC_FEATURES = [
    'admission_age', 'gender', 'weight', 'sofa_24hours',
    'aki_stage', 'aki_stage_creat', 'aki_stage_uo', 'creat',
]
TEMPORAL_BASE = ['uo', 'bun', 'pot', 'ph', 'creat', 'lactate', 'bicarbonate']
TEMPORAL_STEPS = ['k1', 'k2']  # k3 is not used


def build_tensors(df, scaler_static=None, scaler_temporal=None, fit=False):
    # Static features, time-series tensor [N, T, C] and labels; scalers fitted on training only
    d = df.copy()

    # Time-series tensor
    n = len(d)
    temporal = np.zeros((n, len(TEMPORAL_STEPS), len(TEMPORAL_BASE)), dtype=np.float32)
    for c_idx, base in enumerate(TEMPORAL_BASE):
        cols = [f'{base}_{k}' for k in TEMPORAL_STEPS]
        sub = pd.DataFrame({c: (d[c] if c in d.columns else np.nan) for c in cols})
        sub = sub.apply(pd.to_numeric, errors='coerce')
        sub = sub.ffill(axis=1).bfill(axis=1)  # fill k1 <-> k2
        sub = sub.fillna(0.0)
        for t_idx in range(len(TEMPORAL_STEPS)):
            temporal[:, t_idx, c_idx] = sub.iloc[:, t_idx].values

    if scaler_temporal is None:
        scaler_temporal = StandardScaler()
    flat = temporal.reshape(-1, len(TEMPORAL_BASE))
    if fit:
        flat_scaled = scaler_temporal.fit_transform(flat)
    else:
        flat_scaled = scaler_temporal.transform(flat)
    temporal = flat_scaled.reshape(n, len(TEMPORAL_STEPS), len(TEMPORAL_BASE))

    # Static features
    static_df = d[STATIC_FEATURES].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    if scaler_static is None:
        scaler_static = StandardScaler()
    static = scaler_static.fit_transform(static_df) if fit else scaler_static.transform(static_df)

    y = d[TARGET].values.astype(np.float32)
    return (
        torch.tensor(static, dtype=torch.float32),
        torch.tensor(temporal, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        scaler_static, scaler_temporal,
    )


class LSTMBaseline(nn.Module):
    # LSTM baseline: static-feature MLP + LSTM over (k1, k2), concatenated

    def __init__(self, n_static, n_channels, hidden=32, static_hidden=16, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_channels, hidden_size=hidden, batch_first=True)
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static, static_hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + static_hidden, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, static, temporal):
        _, (h_n, _) = self.lstm(temporal)
        seq_repr = h_n[-1]
        static_repr = self.static_mlp(static)
        return self.head(torch.cat([seq_repr, static_repr], dim=1)).squeeze(-1)


class DuETTStyleTransformer(nn.Module):
    # Simplified DuETT-style transformer (not the original architecture)

    def __init__(self, n_static, n_channels, n_steps, d_model=32, n_heads=4, n_layers=2,
                 static_hidden=16, dropout=0.3):
        super().__init__()
        self.value_proj = nn.Linear(1, d_model)
        self.channel_embed = nn.Embedding(n_channels, d_model)
        self.time_embed = nn.Embedding(n_steps, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static, static_hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + static_hidden, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        self.n_channels = n_channels
        self.n_steps = n_steps

    def forward(self, static, temporal):
        b, t, c = temporal.shape
        vals = temporal.reshape(b, t * c, 1)
        val_tok = self.value_proj(vals)  # (B, T*C, D)

        ch_idx = torch.arange(c, device=temporal.device).repeat(t)
        tm_idx = torch.arange(t, device=temporal.device).repeat_interleave(c)
        tok = val_tok + self.channel_embed(ch_idx) + self.time_embed(tm_idx)

        enc = self.encoder(tok)          # (B, T*C, D)
        pooled = enc.mean(dim=1)         # mean pooling
        static_repr = self.static_mlp(static)
        return self.head(torch.cat([pooled, static_repr], dim=1)).squeeze(-1)


def train_model(model, static_tr, temp_tr, y_tr, static_val, temp_val, y_val,
                 epochs=100, lr=1e-3, patience=15, batch_size=256, weight_decay=1e-4):
    model.to(DEVICE)
    static_tr, temp_tr, y_tr = static_tr.to(DEVICE), temp_tr.to(DEVICE), y_tr.to(DEVICE)
    static_val, temp_val = static_val.to(DEVICE), temp_val.to(DEVICE)

    pos_weight = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    n = static_tr.shape[0]
    best_auc, best_state, bad_epochs = -1.0, None, 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            logits = model(static_tr[idx], temp_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(static_val, temp_val).cpu().numpy()
        val_auc = roc_auc_score(y_val.numpy(), val_logits)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_auc


def bootstrap_auc_ci(y_true, y_prob, n_boot=2000, seed=42, alpha=0.05):
    # Percentile bootstrap CI of the AUC (resampling (y_true, y_prob) pairs, no refitting)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
    lo = float(np.percentile(aucs, 100 * alpha / 2))
    hi = float(np.percentile(aucs, 100 * (1 - alpha / 2)))
    return lo, hi


@torch.no_grad()
def evaluate(model, static, temporal, y, name=""):
    model.eval()
    logits = model(static.to(DEVICE), temporal.to(DEVICE)).cpu().numpy()
    proba = 1 / (1 + np.exp(-logits))
    y_np = y.numpy()
    auc = roc_auc_score(y_np, proba)
    ci_lo, ci_hi = bootstrap_auc_ci(y_np, proba)
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_np, pred)
    print(f"  {name}: AUC={auc:.4f} (95% CI {ci_lo:.4f}-{ci_hi:.4f}), Acc(threshold 0.5)={acc:.4f}, n={len(y)}")
    return {
        "auc": float(auc), "auc_ci95": [ci_lo, ci_hi],
        "accuracy_at_0.5": float(acc), "n": int(len(y)),
        "y_true": y_np.tolist(), "y_prob": proba.tolist(),
    }


def main():
    print("=" * 70)
    print("Deep-learning baselines: LSTM + DuETT-style transformer")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    mimic, eicu = load_and_prepare()
    train_df, test_df, val_df, eicu_external = fuse_and_split(mimic, eicu)
    all_features = BASE_FEATURES + DERIVED_FEATURES + ['ps_k1', 'ps_k2']
    train_df, test_df, val_df, eicu_external, _ = leakage_safe_impute(
        train_df, test_df, val_df, eicu_external, all_features
    )
    compute_propensity_scores(train_df, test_df, val_df, eicu_external)

    static_tr, temp_tr, y_tr, s_scaler, t_scaler = build_tensors(train_df, fit=True)
    static_val, temp_val, y_val, _, _ = build_tensors(val_df, s_scaler, t_scaler, fit=False)
    static_test, temp_test, y_test, _, _ = build_tensors(test_df, s_scaler, t_scaler, fit=False)
    static_ext, temp_ext, y_ext, _, _ = build_tensors(eicu_external, s_scaler, t_scaler, fit=False)

    print(f"\nTrain n={len(y_tr)}, validation n={len(y_val)}, internal test n={len(y_test)}, held-out eICU n={len(y_ext)}")
    print(f"Static features={static_tr.shape[1]}, time-series channels={temp_tr.shape[2]}, time steps={temp_tr.shape[1]}")

    results = {}

    print("\n" + "-" * 70)
    print("[1/2] LSTM baseline")
    print("-" * 70)
    lstm = LSTMBaseline(n_static=static_tr.shape[1], n_channels=temp_tr.shape[2])
    lstm, best_val_auc = train_model(lstm, static_tr, temp_tr, y_tr, static_val, temp_val, y_val)
    print(f"  Best validation AUC: {best_val_auc:.4f}")
    results['LSTM'] = {
        'val_auc': float(best_val_auc),
        'test': evaluate(lstm, static_test, temp_test, y_test, "Internal test"),
        'external': evaluate(lstm, static_ext, temp_ext, y_ext, "Held-out eICU"),
        'note': 'LSTM: static MLP + LSTM over (k1, k2), seven channels',
    }

    print("\n" + "-" * 70)
    print("[2/2] DuETT-style transformer baseline")
    print("-" * 70)
    duett = DuETTStyleTransformer(
        n_static=static_tr.shape[1], n_channels=temp_tr.shape[2], n_steps=temp_tr.shape[1]
    )
    duett, best_val_auc2 = train_model(duett, static_tr, temp_tr, y_tr, static_val, temp_val, y_val)
    print(f"  Best validation AUC: {best_val_auc2:.4f}")
    results['DuETT_style_transformer'] = {
        'val_auc': float(best_val_auc2),
        'test': evaluate(duett, static_test, temp_test, y_test, "Internal test"),
        'external': evaluate(duett, static_ext, temp_ext, y_ext, "Held-out eICU"),
        'note': (
            'Simplified DuETT-style re-implementation (channel + time embeddings, TransformerEncoder); '
            'not the original architecture or input granularity.'
        ),
    }

    results['_meta'] = {
        'n_train': len(y_tr), 'n_val': len(y_val), 'n_test': len(y_test), 'n_external': len(y_ext),
        'temporal_channels': TEMPORAL_BASE, 'temporal_steps': TEMPORAL_STEPS,
        'static_features': STATIC_FEATURES,
        'split_source': 'fusion_train_validate.fuse_and_split (same patient-level split as the stacking model)',
    }

    out_path = os.path.join(OUTPUT_DIR, 'deep_baselines.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")
    print("=" * 70)


if __name__ == '__main__':
    main()
