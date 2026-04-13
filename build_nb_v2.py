#!/usr/bin/env python3
"""build_nb_v2.py — builds MCS_Sleep_v2.ipynb (3 variants, full spec)"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md("""# MCS-Sleep: Multimodal Centralized-Signal Sleep Foundation Model
**ISRUC-Sleep | 5-class staging | 3 variants: SleepFM-base / +CoTAR / MCS-Sleep**

Exactly 3 changes from SleepFM (Nature Medicine 2026):
1. `AttentionChannelPool` → `CoTARChannelPool` O(C²)→O(C) (TeCh/CoTAR ICLR 2026 Eq.2)
2. `CrossSourceInteraction` 2-layer transformer over 4 modality core tokens O(M²)=O(16)
3. Cross-source residual update of modality embeddings""")

code("""
# SECTION 0 — Install and GPU Check
!pip install kagglehub scipy scikit-learn tqdm seaborn -q
import torch
assert torch.cuda.is_available(), 'Enable GPU: Runtime > Change runtime type > A100 GPU'
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'PyTorch: {torch.__version__}')
import torch, numpy as np, random
torch.manual_seed(42); np.random.seed(42); random.seed(42)
torch.backends.cudnn.deterministic = True
print('Seeds set. Ready.')
""")

code("""
# SECTION 1 — CONFIG
# Source: SleepFM paper Methods + MCS-Sleep PPT Slides 6-7
CONFIG = {
    'batch_size': 32,
    'lr': 0.001,
    'D': 128,
    'temporal_transformer_layers': 3,
    'temporal_nhead': 8,
    'temporal_ffn_dim': 512,
    'dropout': 0.3,
    'lstm_hidden': 64,
    'lstm_layers': 2,
    'Dc': 32,
    'cross_source_layers': 2,
    'cross_source_nhead': 4,
    'cross_source_ffn_dim': 128,
    'channels':      {'bas': 8, 'ecg': 1, 'emg': 1, 'respiratory': 3},
    'ch_idx':        {'bas': [0,1,2,3,4,5,6,7], 'ecg': [8], 'emg': [9], 'respiratory': [10,11,12]},
    'n_csv_channels': 13,
    'fs_source':     12.5,
    'resample_up':    256,
    'resample_down':   25,
    'fs_target':      128,
    'window_sec':       5,
    'window_samples': 640,
    'epoch_sec':       30,
    'tokens_per_epoch': 6,
    'epoch_samples':  3840,
    'n_stages':    5,
    'stage_names': ['Wake', 'N1', 'N2', 'N3', 'REM'],
    'train_frac':  0.70,
    'val_frac':    0.15,
    'test_frac':   0.15,
    'pretrain_seq_len': 72,
    'finetune_seq_len': 60,
    'pretrain_epochs':  25,
    'finetune_epochs':  10,
    'seed': 42,
}
import torch
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODALITIES = ['bas', 'ecg', 'emg', 'respiratory']
print(f'Device: {DEVICE}')
print(f'fs {CONFIG["fs_source"]}Hz -> resample({CONFIG["resample_up"]},{CONFIG["resample_down"]}) -> {CONFIG["fs_target"]}Hz')
print(f'Epoch samples: {CONFIG["epoch_samples"]}  Window samples: {CONFIG["window_samples"]}')
""")

code("""
# SECTION 2 — Download and Inspect Data
import kagglehub, os, numpy as np, pandas as pd
from pathlib import Path
from collections import Counter

path = kagglehub.dataset_download('rishitjakharia/isruc-processed')
print('Downloaded to:', path)

all_files = []
for root, dirs, fnames in os.walk(path):
    for f in sorted(fnames):
        all_files.append(os.path.join(root, f))

exts = Counter(Path(f).suffix for f in all_files)
print(f'Total files: {len(all_files)}  Extensions: {dict(exts)}')
for f in all_files[:6]:
    print(' ', os.path.relpath(f, path))

npy_files = [f for f in all_files if f.endswith('.npy')]
csv_files = [f for f in all_files if f.endswith('.csv')]

if npy_files:
    arr = np.load(npy_files[0], allow_pickle=True)
    print(f'\\nNPY sample {os.path.basename(npy_files[0])}: shape={arr.shape} dtype={arr.dtype}')
    if arr.ndim >= 2:
        print(f'  range=[{arr.min():.3f}, {arr.max():.3f}]')
        n_samp = arr.shape[-1]
        fs_est = n_samp / CONFIG['epoch_sec']
        print(f'  Estimated fs={fs_est} Hz (shape[-1]={n_samp} / {CONFIG["epoch_sec"]}s)')

if csv_files:
    df0 = pd.read_csv(csv_files[0])
    print(f'\\nCSV sample {os.path.basename(csv_files[0])}: shape={df0.shape}')
    fs_est = df0.shape[0] / CONFIG['epoch_sec']
    print(f'  Estimated fs={fs_est} Hz ({df0.shape[0]} rows / {CONFIG["epoch_sec"]}s)')

print(f'\\nnpy files: {len(npy_files)}  csv files: {len(csv_files)}')
""")


code("""
# SECTION 2b — Robust Data Loader
# Handles: per-epoch CSV (ISRUC processed), per-epoch NPY, per-night NPY
import re, functools, warnings
from collections import defaultdict
from multiprocessing import Pool
from scipy.signal import resample_poly
from tqdm import tqdm

STAGE_MAP = {'stagew': 0, 'stagen1': 1, 'stagen2': 2, 'stagen3': 3, 'stager': 4,
             'w': 0, 'n1': 1, 'n2': 2, 'n3': 3, 'r': 4, 'rem': 4,
             '0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 4}

def parse_csv_filename(fpath):
    \"\"\"Extract (patient_id, stage_int) from ISRUC CSV filename.
    Handles: S1_P1_StageW_Event001_Session1.csv and similar variants.
    Source: ISRUC-Sleep Group 1 naming convention.\"\"\"
    fname = os.path.basename(fpath).lower().replace('-','_')
    m = re.search(r'((?:s|subj|subject|p|pat|patient)\\_?\\d+[_\\.\\-]?(?:p\\d+)?)[_\\.].*?(stage\\w+|[wnr]\\d?).*?event(\\d+)', fname)
    if m is None:
        m2 = re.search(r'([a-z]+\\d+).*?(stagew|stagen1|stagen2|stagen3|stager)', fname)
        if m2 is None: return None
        pid, stage_str = m2.group(1), m2.group(2)
        return pid, STAGE_MAP.get(stage_str, -1), 0
    pid = m.group(1).rstrip('_.-')
    stage_str = m.group(2).replace('stage','')
    stage_str = 'stage' + stage_str if not stage_str.startswith('stage') else stage_str
    stage_int = STAGE_MAP.get(stage_str, STAGE_MAP.get(m.group(2), -1))
    return pid, stage_int, int(m.group(3))

def _load_csv_epoch(fp, cfg):
    \"\"\"Load one CSV epoch -> (13, 3840) float32. Source: ISRUC processed format.\"\"\"
    try:
        up, dn, tgt, C = cfg['resample_up'], cfg['resample_down'], cfg['epoch_samples'], cfg['n_csv_channels']
        data = pd.read_csv(fp, header=0).values[:, :C].astype(np.float32)
        rs   = np.stack([resample_poly(data[:, c], up, dn) for c in range(min(C, data.shape[1]))], axis=1)
        if rs.shape[0] >= tgt: rs = rs[:tgt]
        else: rs = np.pad(rs, ((0, tgt - rs.shape[0]), (0, 0)))
        if rs.shape[1] < C: rs = np.pad(rs, ((0,0),(0, C - rs.shape[1])))
        return fp, rs.T.astype(np.float32)
    except Exception: return fp, None

def _load_npy_epoch(fp, cfg):
    \"\"\"Load one NPY epoch -> (13, epoch_samples) float32.\"\"\"
    try:
        tgt, C = cfg['epoch_samples'], cfg['n_csv_channels']
        arr = np.load(fp).astype(np.float32)
        if arr.ndim == 1: arr = arr.reshape(1, -1)
        if arr.shape[0] > arr.shape[1]: arr = arr.T
        n_ch, n_samp = arr.shape
        fs_actual = n_samp / cfg['epoch_sec']
        if abs(fs_actual - cfg['fs_target']) > 1:
            up, dn = cfg['resample_up'], cfg['resample_down']
            arr = np.stack([resample_poly(arr[c], up, dn) for c in range(n_ch)])
        if arr.shape[1] >= tgt: arr = arr[:, :tgt]
        else: arr = np.pad(arr, ((0,0),(0, tgt - arr.shape[1])))
        if n_ch < C: arr = np.pad(arr, ((0, C - n_ch),(0,0)))
        elif n_ch > C: arr = arr[:C]
        return fp, arr.astype(np.float32)
    except Exception: return fp, None

def build_index_csv(csv_files):
    \"\"\"Group CSV files by patient. Returns {pid: [(event, stage, fp), ...]} sorted.\"\"\"
    pi, skipped = defaultdict(list), 0
    for fp in csv_files:
        r = parse_csv_filename(fp)
        if r is None: skipped += 1; continue
        pid, stage, ev = r
        if stage == -1: skipped += 1; continue
        pi[pid].append((ev, stage, fp))
    print(f'CSV files: {len(csv_files)}  skipped: {skipped}  patients: {len(pi)}')
    for pid in pi: pi[pid].sort(key=lambda x: x[0])
    return dict(pi)

def build_cache(needed_fps, cfg, loader_fn):
    \"\"\"Pre-load all epochs into RAM dict. Source: lazy-loading / memory fix.\"\"\"
    fn     = functools.partial(loader_fn, cfg=cfg)
    cache, failed = {}, 0
    with Pool(processes=4) as pool:
        for fp, arr in tqdm(pool.imap(fn, needed_fps, chunksize=32),
                            total=len(needed_fps), desc='Building cache'):
            cache[fp] = arr
            if arr is None: failed += 1
    gb = (len(cache)-failed) * cfg['n_csv_channels'] * cfg['epoch_samples'] * 4 / 1024**3
    print(f'Cache: {len(cache)-failed} ok / {failed} failed. RAM ~{gb:.2f} GB')
    return cache

def subsample_balanced(patient_list, n_total=3000, seed=42):
    \"\"\"Balance class distribution. Source: class-imbalance fix for N1 F1.\"\"\"
    rng, per_class = np.random.default_rng(seed), n_total // 5
    by_class = defaultdict(list)
    for p in patient_list:
        for ep in p['epochs']: by_class[ep[1]].append((p['patient_id'], ep))
    selected = defaultdict(list)
    for s in range(5):
        pool = by_class[s]; n = min(per_class, len(pool))
        for pid, ep in [pool[i] for i in rng.choice(len(pool), n, replace=False)]:
            selected[pid].append(ep)
    new_list = []
    for p in patient_list:
        eps = selected.get(p['patient_id'], [])
        if eps:
            eps.sort(key=lambda x: x[0])
            new_list.append({'patient_id': p['patient_id'], 'epochs': eps})
    lc = np.zeros(5, int)
    for p in new_list:
        for _, s, _ in p['epochs']: lc[s] += 1
    print(f'Balanced: {lc.sum()} epochs from {len(new_list)} patients | {dict(zip(CONFIG["stage_names"], lc))}')
    return new_list
""")


code("""
# SECTION 2c — Load Data, Split, Cache
# Auto-detect format; group by patient; split 70/15/15 by patient (no leakage)
if csv_files:
    patient_index = build_index_csv(csv_files)
    loader_fn     = _load_csv_epoch
else:
    # NPY: assume per-epoch files; try to infer patient/stage from directory name
    # Fallback: treat each file as an epoch, group by parent directory as patient
    patient_index = {}
    for fp in npy_files:
        pid = os.path.basename(os.path.dirname(fp)) or 'p0'
        fname = os.path.basename(fp).lower()
        stage = -1
        for k, v in STAGE_MAP.items():
            if k in fname: stage = v; break
        if stage == -1: continue
        if pid not in patient_index: patient_index[pid] = []
        ev = len(patient_index[pid])
        patient_index[pid].append((ev, stage, fp))
    print(f'NPY patients: {len(patient_index)}')
    loader_fn = _load_npy_epoch

all_patients = [{'patient_id': pid, 'epochs': eps}
                for pid, eps in sorted(patient_index.items()) if len(eps) >= 10]
print(f'Usable patients (>=10 epochs): {len(all_patients)}')

# Label distribution
lc = np.zeros(5, int)
for p in all_patients:
    for _, s, _ in p['epochs']: lc[s] += 1
print('Label distribution:', dict(zip(CONFIG['stage_names'], lc)))
print(f'Total epochs: {lc.sum()}')

# Balance for finetune/pretrain
ft_patients = subsample_balanced(all_patients, n_total=3000, seed=CONFIG['seed'])

# Patient-level split 70/15/15
np.random.seed(CONFIG['seed'])
perm    = np.random.permutation(len(all_patients))
n_train = int(len(all_patients) * CONFIG['train_frac'])
n_val   = int(len(all_patients) * CONFIG['val_frac'])
train_ids = {all_patients[i]['patient_id'] for i in perm[:n_train]}
val_ids   = {all_patients[i]['patient_id'] for i in perm[n_train:n_train+n_val]}
test_ids  = {all_patients[i]['patient_id'] for i in perm[n_train+n_val:]}

train_pts = [p for p in ft_patients if p['patient_id'] in train_ids]
val_pts   = [p for p in ft_patients if p['patient_id'] in val_ids]
test_pts  = [p for p in ft_patients if p['patient_id'] in test_ids]
print(f'Train: {len(train_pts)} patients | Val: {len(val_pts)} | Test: {len(test_pts)}')

# Build RAM cache (one-time cost, shared by all 3 variants)
needed = list({ep[2] for p in ft_patients for ep in p['epochs']})
EPOCH_CACHE = build_cache(needed, CONFIG, loader_fn)
""")

code("""
# SECTION 3 — ISRUCDataset and DataLoaders
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

class ISRUCDataset(Dataset):
    \"\"\"
    ISRUC-Sleep dataset for MCS-Sleep.
    mode='pretrain': returns modality dict (B,S,C_m,640), no labels.
    mode='finetune': returns (modality_dict, center_epoch_label).
    Source: SleepFM paper Methods, 'Dataset construction'.
    \"\"\"
    def __init__(self, patient_list, cfg, cache, mode='pretrain'):
        self.cfg, self.mode, self.cache = cfg, mode, cache
        self.ch_idx = cfg['ch_idx']
        self.W, self.TPE = cfg['window_samples'], cfg['tokens_per_epoch']
        seq_tok      = cfg['pretrain_seq_len'] if mode == 'pretrain' else cfg['finetune_seq_len']
        self.seq_tok = seq_tok
        self.seq_ep  = max(1, seq_tok // self.TPE)
        self.samples = []
        for pdata in patient_list:
            n    = len(pdata['epochs'])
            step = max(1, self.seq_ep // 2)
            for s in range(0, max(1, n - self.seq_ep + 1), step):
                self.samples.append((pdata, s))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        pdata, start = self.samples[idx]
        epochs = pdata['epochs']
        n      = len(epochs)
        end    = min(start + self.seq_ep, n)
        X_list = []
        for _, _, fp in epochs[start:end]:
            x = self.cache.get(fp)
            X_list.append(x if x is not None else
                          np.zeros((13, self.cfg['epoch_samples']), np.float32))
        X    = np.stack(X_list, 0)
        mu   = X.mean(axis=2, keepdims=True)
        sig  = X.std(axis=2,  keepdims=True) + 1e-8
        X    = (X - mu) / sig
        if self.mode == 'pretrain':
            sc = (0.9 + 0.2*np.random.rand(X.shape[0], X.shape[1], 1)).astype(np.float32)
            X  = X * sc + (0.05*np.random.randn(*X.shape)).astype(np.float32)
        tokens = X.reshape(X.shape[0], 13, self.TPE, self.W).transpose(0,2,1,3).reshape(-1, 13, self.W)
        S = self.seq_tok
        tokens = tokens[:S] if tokens.shape[0] >= S else np.pad(tokens, ((0,S-tokens.shape[0]),(0,0),(0,0)))
        mod = {m: torch.from_numpy(tokens[:, idxs, :]).float() for m, idxs in self.ch_idx.items()}
        if self.mode == 'pretrain':
            return mod
        center = min((start + end) // 2, n - 1)
        return mod, int(epochs[center][1])

pretrain_ds = ISRUCDataset(train_pts, CONFIG, EPOCH_CACHE, 'pretrain')
val_pre_ds  = ISRUCDataset(val_pts,   CONFIG, EPOCH_CACHE, 'pretrain')
train_ft_ds = ISRUCDataset(train_pts, CONFIG, EPOCH_CACHE, 'finetune')
val_ft_ds   = ISRUCDataset(val_pts,   CONFIG, EPOCH_CACHE, 'finetune')
test_ft_ds  = ISRUCDataset(test_pts,  CONFIG, EPOCH_CACHE, 'finetune')

# Weighted sampler for balanced fine-tuning
ft_labels = []
for pdata, start in train_ft_ds.samples:
    n = len(pdata['epochs']); end = min(start + train_ft_ds.seq_ep, n)
    ft_labels.append(pdata['epochs'][min((start+end)//2, n-1)][1])
ft_labels = np.array(ft_labels)
cc = np.bincount(ft_labels, minlength=5).astype(float)
sw = (1.0 / (cc + 1e-8))[ft_labels]
balanced_sampler = WeightedRandomSampler(torch.from_numpy(sw).float(), len(ft_labels), True)

_kw = dict(batch_size=CONFIG['batch_size'], num_workers=0, pin_memory=False)
pretrain_loader = DataLoader(pretrain_ds, shuffle=True,             **_kw)
val_pre_loader  = DataLoader(val_pre_ds,  shuffle=False,            **_kw)
train_ft_loader = DataLoader(train_ft_ds, sampler=balanced_sampler, **_kw)
val_ft_loader   = DataLoader(val_ft_ds,   shuffle=False,            **_kw)
test_ft_loader  = DataLoader(test_ft_ds,  shuffle=False,            **_kw)
print(f'Pretrain: {len(pretrain_ds)} | FT-train: {len(train_ft_ds)} | FT-val: {len(val_ft_ds)} | Test: {len(test_ft_ds)}')
print(f'Labels (train_ft): {dict(zip(CONFIG["stage_names"], cc.astype(int)))}')
""")


code("""
# SECTION 4 — CNN Encoder
# Source: SleepFM paper Methods, 'Architectural details'
# Shared across all modalities, channels, variants.
import torch.nn as nn, torch.nn.functional as F

class CNNEncoder(nn.Module):
    \"\"\"
    Per-channel 1D CNN. Source: SleepFM paper Methods.
    Input: (N, 1, 640)  Output: (N, 128)
    \"\"\"
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,  8,  7, padding=3), nn.BatchNorm1d(8),  nn.GELU(),
            nn.Conv1d(8,  16, 7, padding=3), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 128))
    def forward(self, x): return self.net(x)

assert CNNEncoder()(torch.randn(4,1,640)).shape == (4,128)
print('CNNEncoder OK')
""")

code("""
# SECTION 5 — SleepFM Attention Channel Pool (Baseline)
# Source: SleepFM paper, O(C^2) self-attention channel pooling. Baseline to beat.
class AttentionChannelPool(nn.Module):
    \"\"\"
    SleepFM baseline: O(C^2) self-attention over channels.
    Source: SleepFM paper Methods, 'channel pooling'.
    Input:  emb (B, S, C, D)
    Output: core_token=None, modality_emb (B, S, D)
    \"\"\"
    def __init__(self, D=128, nhead=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(D, nhead, batch_first=True)
    def forward(self, emb):
        B, S, C, D = emb.shape
        X    = emb.reshape(B*S, C, D)
        out, _ = self.attn(X, X, X)
        return None, out.mean(1).reshape(B, S, D)

_t = AttentionChannelPool()
_, e = _t(torch.randn(2,6,8,128))
assert e.shape == (2,6,128); del _t
print('AttentionChannelPool OK  (O(C^2) baseline)')
""")

code("""
# SECTION 6 — CoTAR Channel Pool
# Source: TeCh/CoTAR ICLR 2026, Equation (2) — exact 6-step algorithm
# MCS-Sleep change #1: replaces AttentionChannelPool, O(C^2)->O(C)
class CoTARChannelPool(nn.Module):
    \"\"\"
    MLP aggregation+redistribution. Source: TeCh/CoTAR ICLR 2026 Eq.(2).
    Input:  emb (B, S, C, D)
    Output: core_token (B*S, Dc),  modality_emb (B, S, D)
    \"\"\"
    def __init__(self, D=128, Dc=32):
        super().__init__()
        self.Dc = Dc
        self.W1 = nn.Linear(D,    D)
        self.W2 = nn.Linear(D,    Dc)
        self.W3 = nn.Linear(2*Dc, D)
        self.W4 = nn.Linear(D,    D)

    def forward(self, emb):
        B, S, C, D = emb.shape
        X = emb.reshape(B*S, C, D)
        # AGGREGATION (Eq.2 steps 1-3)
        O_tilde = self.W2(F.gelu(self.W1(X)))             # (B*S, C, Dc)
        O_w     = F.softmax(O_tilde, dim=1)               # softmax over channels
        C_o     = (O_tilde * O_w).sum(1)                  # (B*S, Dc)  core token
        # REDISTRIBUTION (Eq.2 steps 4-6)
        Co_exp  = C_o.unsqueeze(1).expand(-1, C, -1)      # (B*S, C, Dc)
        X_Dc    = X[..., :self.Dc]                        # (B*S, C, Dc)
        O_Co    = torch.cat([X_Dc, Co_exp], dim=-1)       # (B*S, C, 2*Dc)
        A       = self.W4(F.gelu(self.W3(O_Co)))          # (B*S, C, D)
        return C_o, A.mean(dim=1).reshape(B, S, D)

_t = CoTARChannelPool()
c, e = _t(torch.randn(2,6,8,128))
assert c.shape==(12,32) and e.shape==(2,6,128); del _t
print('CoTARChannelPool OK  (O(C) complexity, TeCh ICLR 2026 Eq.2)')
""")

code("""
# SECTION 7 — Cross-Source Interaction Layer
# Source: MCS-Sleep PPT Slide 6 — change #2 and #3
# O(M^2)=O(16): 4x4 attention over 4 modality core tokens
class CrossSourceInteraction(nn.Module):
    \"\"\"
    2-layer PreNorm transformer over 4 modality core tokens.
    Source: MCS-Sleep PPT Slide 6.
    Input:  core_tokens list[4 x (B*S,Dc)],  modality_embs list[4 x (B,S,D)]
    Output: updated modality_embs list[4 x (B,S,D)]  — change #3: residual add
    Stores: last_attn_weights (B*S,4,4) for interpretability (PPT Slide 8).
    \"\"\"
    def __init__(self, Dc=32, D=128, n_layers=2, nhead=4, ffn_dim=128):
        super().__init__()
        self.last_attn_weights = None
        self.layers = nn.ModuleList([nn.ModuleDict({
            'n1':   nn.LayerNorm(Dc),
            'attn': nn.MultiheadAttention(Dc, nhead, batch_first=True),
            'n2':   nn.LayerNorm(Dc),
            'ffn':  nn.Sequential(nn.Linear(Dc, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, Dc))
        }) for _ in range(n_layers)])
        self.proj = nn.ModuleDict({m: nn.Linear(Dc, D) for m in MODALITIES})

    def forward(self, core_tokens, modality_embs):
        x = torch.stack(core_tokens, dim=1)   # (B*S, 4, Dc)
        for i, layer in enumerate(self.layers):
            last = (i == len(self.layers)-1)
            xn   = layer['n1'](x)
            out, aw = layer['attn'](xn, xn, xn, need_weights=last, average_attn_weights=True)
            if last: self.last_attn_weights = aw
            x = x + out
            x = x + layer['ffn'](layer['n2'](x))
        # Change #3: cross-source residual update of each modality embedding
        B, S, D = modality_embs[0].shape
        result  = []
        for i, m in enumerate(MODALITIES):
            update   = self.proj[m](x[:, i, :])              # (B*S, D)
            emb_flat = modality_embs[i].reshape(B*S, D)      # (B*S, D)
            result.append((emb_flat + update).reshape(B, S, D))
        return result

_t  = CrossSourceInteraction()
ct  = [torch.randn(12,32) for _ in range(4)]
me  = [torch.randn(2,6,128) for _ in range(4)]
out = _t(ct, me)
assert out[0].shape == (2,6,128) and _t.last_attn_weights.shape == (12,4,4); del _t
print('CrossSourceInteraction OK  (O(M^2)=O(16), stores last_attn_weights)')
""")


code("""
# SECTION 8 — Temporal Transformer and Temporal Pooling
# Source: SleepFM paper Methods, 'Architectural details'
import math

class SinusoidalPE(nn.Module):
    \"\"\"Sinusoidal positional encoding. Source: Vaswani et al. 2017.\"\"\"
    def __init__(self, D, max_len=512):
        super().__init__()
        pe  = torch.zeros(max_len, D)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, D, 2).float() * (-math.log(10000.0)/D))
        pe[:, 0::2] = torch.sin(pos*div)
        pe[:, 1::2] = torch.cos(pos*div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class TemporalTransformer(nn.Module):
    \"\"\"3-layer PreNorm transformer per modality. Source: SleepFM Methods.\"\"\"
    def __init__(self, D=128, nhead=8, ffn=512, n_layers=3, dropout=0.3):
        super().__init__()
        self.pe = SinusoidalPE(D)
        layer   = nn.TransformerEncoderLayer(
            d_model=D, nhead=nhead, dim_feedforward=ffn,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True)
        self.tx = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
    def forward(self, x): return self.tx(self.pe(x))

class TemporalPooling(nn.Module):
    \"\"\"Attention-weighted temporal pooling S->1. Source: SleepFM Methods.\"\"\"
    def __init__(self, D=128):
        super().__init__()
        self.score = nn.Linear(D, 1)
    def forward(self, x):
        return (F.softmax(self.score(x), dim=1) * x).sum(1)

assert TemporalTransformer()(torch.randn(2,72,128)).shape == (2,72,128)
assert TemporalPooling()(torch.randn(2,72,128)).shape     == (2,128)
print('TemporalTransformer + TemporalPooling OK')
""")

code("""
# SECTION 9 — Full MCS-Sleep Model (3 Variants)
# Source: SleepFM backbone + TeCh/CoTAR + MCS-Sleep PPT
VARIANTS = ['baseline', 'cotar', 'mcs_sleep']

class MCSleepModel(nn.Module):
    \"\"\"
    3 variants controlled by 'variant' argument:
      'baseline'  : AttentionChannelPool, no CrossSource  (SleepFM-base)
      'cotar'     : CoTARChannelPool,     no CrossSource  (ablation)
      'mcs_sleep' : CoTARChannelPool + CrossSourceInteraction (full MCS-Sleep)
    pretrain=True  -> returns dict {mod: (B,D)} for LOO-CL loss
    pretrain=False -> returns (B,S,D) for StagingHead
    Source: SleepFM Methods + TeCh/CoTAR ICLR 2026 + MCS-Sleep PPT.
    \"\"\"
    def __init__(self, cfg, variant='mcs_sleep'):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        D, Dc = cfg['D'], cfg['Dc']
        self.D = D
        self.encoder = CNNEncoder()
        if variant == 'baseline':
            self.channel_pool = nn.ModuleDict({m: AttentionChannelPool(D, 4) for m in MODALITIES})
        else:
            self.channel_pool = nn.ModuleDict({m: CoTARChannelPool(D, Dc)    for m in MODALITIES})
        self.cross_source = (CrossSourceInteraction(Dc, D,
                               cfg['cross_source_layers'],
                               cfg['cross_source_nhead'],
                               cfg['cross_source_ffn_dim'])
                             if variant == 'mcs_sleep' else None)
        self.temporal_tx   = nn.ModuleDict({m: TemporalTransformer(
            D, cfg['temporal_nhead'], cfg['temporal_ffn_dim'],
            cfg['temporal_transformer_layers'], cfg['dropout']) for m in MODALITIES})
        self.temporal_pool = nn.ModuleDict({m: TemporalPooling(D) for m in MODALITIES})

    def _cnn_encode(self, x_mod):
        B, S, C, L = x_mod.shape
        return self.encoder(x_mod.reshape(B*S*C, 1, L)).reshape(B, S, C, self.D)

    def forward(self, mod_dict, pretrain=True):
        dev = next(self.parameters()).device
        core_tokens, mod_embs = [], []
        for m in MODALITIES:
            emb = self._cnn_encode(mod_dict[m].to(dev))
            c_m, e_m = self.channel_pool[m](emb)
            core_tokens.append(c_m)
            mod_embs.append(e_m)
        # Change #2: CrossSourceInteraction (mcs_sleep only)
        if self.variant == 'mcs_sleep' and self.cross_source is not None:
            mod_embs = self.cross_source(core_tokens, mod_embs)
        tx_outs = [self.temporal_tx[m](mod_embs[i]) for i, m in enumerate(MODALITIES)]
        if pretrain:
            return {m: self.temporal_pool[m](tx_outs[i]) for i, m in enumerate(MODALITIES)}
        return torch.stack(tx_outs, 0).mean(0)   # (B,S,D)

# Sanity check all 3 variants
for v in VARIANTS:
    m  = MCSleepModel(CONFIG, v).to(DEVICE)
    d  = {mod: torch.randn(2,10,CONFIG['channels'][mod],640).to(DEVICE) for mod in MODALITIES}
    z  = m(d, pretrain=True)
    f  = m(d, pretrain=False)
    np_ = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f'{v:<12} params={np_/1e6:.2f}M  z_bas={z["bas"].shape}  fused={f.shape}')
    del m, d, z, f
""")


code("""
# SECTION 10 — LOO-CL Pretraining Loss
# Source: SleepFM paper Methods, 'Pretraining' section
def loo_cl_loss(z: dict, temperature: float = 0.07) -> torch.Tensor:
    \"\"\"
    Leave-One-Out Contrastive Learning loss.
    For each modality i: positive = itself, negative = mean of other 3.
    Source: SleepFM paper Methods 'Pretraining'.
    \"\"\"
    mods   = list(z.keys())
    B      = z[mods[0]].shape[0]
    labels = torch.arange(B, device=z[mods[0]].device)
    losses = []
    for i, m in enumerate(mods):
        others = torch.stack([z[mods[j]] for j in range(len(mods)) if j != i], 0).mean(0)
        z_i    = F.normalize(z[m],   dim=-1)
        z_neg  = F.normalize(others, dim=-1)
        losses.append(F.cross_entropy(z_i @ z_neg.T / temperature, labels))
    return torch.stack(losses).mean()

_z = {m: torch.randn(4,128) for m in MODALITIES}
print(f'LOO-CL test: {loo_cl_loss(_z).item():.4f}  (expect ~log(4)={math.log(4):.4f})')
del _z
""")

code("""
# SECTION 11 — Pretraining Loop (all 3 variants)
# Source: SleepFM Methods — LOO-CL. Fix: AdamW + cosine LR + grad clip
import matplotlib.pyplot as plt
from tqdm import tqdm

print('='*60)
print('PRETRAINING — LOO-CL (AdamW + cosine LR + mixed precision)')
print('='*60)

pretrain_history = {}   # {variant: {'train': [], 'val': []}}

for variant in VARIANTS:
    print(f'\\n--- Pretrain: {variant} ---')
    model_pt = MCSleepModel(CONFIG, variant).to(DEVICE)
    opt      = torch.optim.AdamW(model_pt.parameters(), lr=CONFIG['lr'], weight_decay=1e-4)
    total_s  = CONFIG['pretrain_epochs'] * len(pretrain_loader)
    sched    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_s, eta_min=1e-5)
    scaler   = torch.amp.GradScaler('cuda')
    best_val, ckpt_path = float('inf'), f'/content/{variant}_pretrain.pt'
    tr_losses, vl_losses = [], []

    for epoch in range(CONFIG['pretrain_epochs']):
        model_pt.train()
        ep_loss, nb = 0.0, 0
        pbar = tqdm(pretrain_loader, desc=f'PT {variant} {epoch+1}/{CONFIG["pretrain_epochs"]}', leave=False)
        for batch in pbar:
            md = {k: v.to(DEVICE) for k, v in batch.items()}
            opt.zero_grad()
            with torch.amp.autocast('cuda'):
                loss = loo_cl_loss(model_pt(md, pretrain=True), 0.07)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model_pt.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ep_loss += loss.item(); nb += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        tr_losses.append(ep_loss / max(nb,1))

        model_pt.eval()
        vl, nv = 0.0, 0
        with torch.no_grad():
            for batch in val_pre_loader:
                md = {k: v.to(DEVICE) for k, v in batch.items()}
                with torch.amp.autocast('cuda'):
                    vl += loo_cl_loss(model_pt(md, pretrain=True), 0.07).item()
                nv += 1
        vl_losses.append(vl / max(nv,1))
        print(f'  Ep {epoch+1:2d} | Train={tr_losses[-1]:.4f} Val={vl_losses[-1]:.4f}')
        if vl_losses[-1] < best_val:
            best_val = vl_losses[-1]
            torch.save({'model_state': model_pt.state_dict(), 'epoch': epoch,
                        'val_loss': best_val, 'variant': variant}, ckpt_path)

    pretrain_history[variant] = {'train': tr_losses, 'val': vl_losses}
    print(f'  Best val_loss={best_val:.4f}  saved -> {ckpt_path}')
    del model_pt

fig, axes = plt.subplots(1, 3, figsize=(14,4), sharey=False)
for ax, variant in zip(axes, VARIANTS):
    h = pretrain_history[variant]
    ax.plot(h['train'], label='Train', c='steelblue')
    ax.plot(h['val'],   label='Val',   c='orange')
    ax.set_title(f'Pretrain Loss — {variant}'); ax.set_xlabel('Epoch')
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle('LOO-CL Pretraining Loss Curves', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('/content/pretrain_curves.png', dpi=100); plt.show()
print('Pretraining complete for all 3 variants.')
""")

code("""
# SECTION 12 — Staging Head
# Source: SleepFM paper Methods, fine-tuning. Replaces disease head (ISRUC has no disease labels).
class StagingHead(nn.Module):
    \"\"\"
    5-class sleep staging via BiLSTM + mean pool.
    Source: SleepFM paper Methods 'Fine-tuning'.
    Input:  emb (B,S,D), demo (B,2) [age_norm, sex; zeros if unavailable]
    Output: logits (B,5)
    \"\"\"
    def __init__(self, D=128, hidden=64, n_layers=2, n_classes=5, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(D, hidden, n_layers, bidirectional=True,
                            batch_first=True, dropout=dropout if n_layers>1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden*2 + 2, n_classes)   # +2 for demographics

    def forward(self, emb, demo=None):
        B = emb.size(0)
        if demo is None: demo = torch.zeros(B, 2, device=emb.device)
        out, _  = self.lstm(emb)
        pooled  = self.drop(out.mean(1))                  # (B, hidden*2)
        return self.fc(torch.cat([pooled, demo], dim=1))  # (B, n_classes)

assert StagingHead()(torch.randn(2,60,128)).shape == (2,5)
print('StagingHead OK  (BiLSTM + demographics)')
""")


code("""
# SECTION 13 — Fine-tuning Loop (all 3 variants)
# Source: SleepFM Methods — 2-phase freeze→unfreeze backbone
import warnings

print('='*60)
print('FINE-TUNING  (2-phase: freeze 3ep -> unfreeze all)')
print('='*60)

finetune_history = {}

for variant in VARIANTS:
    print(f'\\n--- Finetune: {variant} ---')
    model_ft = MCSleepModel(CONFIG, variant).to(DEVICE)
    ckpt     = torch.load(f'/content/{variant}_pretrain.pt', map_location=DEVICE)
    model_ft.load_state_dict(ckpt['model_state'])
    print(f'  Loaded pretrain ckpt (epoch={ckpt["epoch"]+1}, val={ckpt["val_loss"]:.4f})')

    head    = StagingHead(CONFIG['D'], CONFIG['lstm_hidden'],
                          CONFIG['lstm_layers'], CONFIG['n_stages'], CONFIG['dropout']).to(DEVICE)
    FREEZE  = 3
    crit    = nn.CrossEntropyLoss()
    ft_ckpt = f'/content/{variant}_finetune.pt'

    # Phase 1: backbone frozen
    for p in model_ft.parameters(): p.requires_grad = False
    opt_ft   = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    n_steps  = CONFIG['finetune_epochs'] * len(train_ft_loader)
    warmup   = int(0.1 * n_steps)
    sched_ft = torch.optim.lr_scheduler.LambdaLR(
        opt_ft, lambda s: s/max(warmup,1) if s < warmup
                          else 0.5*(1+math.cos(math.pi*(s-warmup)/max(n_steps-warmup,1))))
    scaler_ft = torch.amp.GradScaler('cuda')
    best_acc  = 0.0
    tr_ls, vl_ls, tr_ac, vl_ac = [], [], [], []

    for epoch in range(CONFIG['finetune_epochs']):
        if epoch == FREEZE:
            for p in model_ft.parameters(): p.requires_grad = True
            opt_ft    = torch.optim.AdamW(
                list(model_ft.parameters()) + list(head.parameters()), lr=1e-4, weight_decay=1e-4)
            remaining = (CONFIG['finetune_epochs']-FREEZE) * len(train_ft_loader)
            sched_ft  = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_ft, T_max=max(remaining,1), eta_min=1e-6)
            scaler_ft = torch.amp.GradScaler('cuda')
            print('  Backbone unfrozen at epoch 3')

        model_ft.train(); head.train()
        el, ek, en = 0.0, 0, 0
        pbar = tqdm(train_ft_loader, desc=f'FT {variant} {epoch+1}/{CONFIG["finetune_epochs"]}', leave=False)
        for mb, labels in pbar:
            md = {k: v.to(DEVICE) for k, v in mb.items()}
            lb = labels.to(DEVICE)
            opt_ft.zero_grad()
            with torch.amp.autocast('cuda'):
                logits = head(model_ft(md, pretrain=False))
                loss   = crit(logits, lb)
            scaler_ft.scale(loss).backward()
            scaler_ft.unscale_(opt_ft)
            clip_p = (list(model_ft.parameters())+list(head.parameters())
                      if epoch >= FREEZE else list(head.parameters()))
            torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
            scaler_ft.step(opt_ft); scaler_ft.update()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); sched_ft.step()
            el += loss.item(); ek += (logits.argmax(1)==lb).sum().item(); en += lb.size(0)
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{ek/max(en,1):.3f}'})
        tr_ls.append(el/max(len(train_ft_loader),1)); tr_ac.append(ek/max(en,1))

        model_ft.eval(); head.eval()
        vl, vk, vn = 0.0, 0, 0
        with torch.no_grad():
            for mb, labels in val_ft_loader:
                md = {k: v.to(DEVICE) for k, v in mb.items()}
                lb = labels.to(DEVICE)
                with torch.amp.autocast('cuda'):
                    logits = head(model_ft(md, pretrain=False))
                    vl    += crit(logits, lb).item()
                vk += (logits.argmax(1)==lb).sum().item(); vn += lb.size(0)
        vl_ls.append(vl/max(len(val_ft_loader),1)); vl_ac.append(vk/max(vn,1))
        print(f'  Ep {epoch+1:2d} | Train loss={tr_ls[-1]:.4f} acc={tr_ac[-1]:.3f} '
              f'| Val loss={vl_ls[-1]:.4f} acc={vl_ac[-1]:.3f}')
        if vl_ac[-1] > best_acc:
            best_acc = vl_ac[-1]
            torch.save({'model_state': model_ft.state_dict(), 'head_state': head.state_dict(),
                        'epoch': epoch, 'val_acc': best_acc, 'variant': variant}, ft_ckpt)

    finetune_history[variant] = {'tr_l':tr_ls,'vl_l':vl_ls,'tr_a':tr_ac,'vl_a':vl_ac}
    print(f'  Best val_acc={best_acc:.4f} ({best_acc*100:.1f}%) -> {ft_ckpt}')
    del model_ft, head

print('\\nFine-tuning complete for all 3 variants.')
""")


code("""
# SECTION 14 — Sleep Staging Evaluation (all 3 variants)
# Compare baseline / +CoTAR / MCS-Sleep on test set
import seaborn as sns
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import pandas as pd

print('='*62)
print('SLEEP STAGING EVALUATION — MCS-Sleep vs Baseline')
print('='*62)

all_results = {}   # {variant: {'y_true':[], 'y_pred':[]}}

for variant in VARIANTS:
    model_ev = MCSleepModel(CONFIG, variant).to(DEVICE)
    head_ev  = StagingHead(CONFIG['D'], CONFIG['lstm_hidden'],
                            CONFIG['lstm_layers'], CONFIG['n_stages'], CONFIG['dropout']).to(DEVICE)
    ckpt_ev  = torch.load(f'/content/{variant}_finetune.pt', map_location=DEVICE)
    model_ev.load_state_dict(ckpt_ev['model_state'])
    head_ev.load_state_dict(ckpt_ev['head_state'])
    model_ev.eval(); head_ev.eval()

    preds, gts = [], []
    with torch.no_grad():
        for mb, labels in tqdm(test_ft_loader, desc=f'Eval {variant}', leave=False):
            md = {k: v.to(DEVICE) for k, v in mb.items()}
            with torch.amp.autocast('cuda'):
                logits = head_ev(model_ev(md, pretrain=False))
            preds.extend(logits.argmax(1).cpu().numpy()); gts.extend(labels.numpy())
    all_results[variant] = {'y_true': np.array(gts), 'y_pred': np.array(preds)}
    del model_ev, head_ev

# Build comparison table
rows = {s: [] for s in CONFIG['stage_names'] + ['Macro F1', 'Accuracy']}
variant_labels = {'baseline': 'SleepFM-base', 'cotar': '+CoTAR only', 'mcs_sleep': 'MCS-Sleep'}
for variant in VARIANTS:
    yt, yp = all_results[variant]['y_true'], all_results[variant]['y_pred']
    f1s    = f1_score(yt, yp, average=None, labels=list(range(5)), zero_division=0)
    mf1    = f1_score(yt, yp, average='macro', zero_division=0)
    acc    = (yt == yp).mean()
    for i, s in enumerate(CONFIG['stage_names']): rows[s].append(f1s[i])
    rows['Macro F1'].append(mf1); rows['Accuracy'].append(acc)

df_res = pd.DataFrame(rows, index=[variant_labels[v] for v in VARIANTS]).T.round(4)
print()
print(df_res.to_string())
print()

# Confusion matrix for MCS-Sleep
yt, yp = all_results['mcs_sleep']['y_true'], all_results['mcs_sleep']['y_pred']
cm = confusion_matrix(yt, yp)
fig, ax = plt.subplots(figsize=(7,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CONFIG['stage_names'], yticklabels=CONFIG['stage_names'], ax=ax)
ax.set_title('MCS-Sleep Confusion Matrix'); ax.set_ylabel('True'); ax.set_xlabel('Predicted')
plt.tight_layout(); plt.savefig('/content/confusion_matrix.png', dpi=150); plt.show()
print(classification_report(yt, yp, target_names=CONFIG['stage_names'], zero_division=0))
""")

code("""
# SECTION 15 — Centralization Analysis (SCI & DIC)
# Justifies CoTAR for PSG signals. Source: TeCh paper Appendix C.6.

def compute_sci(X_mod):
    \"\"\"
    Spectral Centralization Index = lambda_max / sum(lambda).
    Source: TeCh paper Appendix C.6.
    High SCI (>0.5) -> one dominant eigenmode -> centralized structure -> CoTAR justified.
    \"\"\"
    n, C, T = X_mod.shape
    if C < 2: return float('nan')
    eigs = np.abs(np.linalg.eigvalsh(np.cov(X_mod.transpose(1,0,2).reshape(C,-1))))
    return float(eigs.max() / (eigs.sum() + 1e-10))

def compute_dic(X_mod, max_ep=80):
    \"\"\"
    Dynamic Influence Centralization via VAR(1).
    Source: TeCh paper Appendix C.6.
    High DIC -> one channel drives all others -> centralized dynamics.
    \"\"\"
    n, C, T = X_mod.shape
    if C < 2: return float('nan')
    Xseq = X_mod[:max_ep].transpose(0,2,1).reshape(-1, C)
    Z, Y = Xseq[:-1].T, Xseq[1:].T
    try:
        A = Y @ Z.T @ np.linalg.inv(Z @ Z.T + 1e-8*np.eye(C))
    except np.linalg.LinAlgError:
        return float('nan')
    s = np.abs(A).sum(0)
    return float((s.max() - s.mean()) / (s.mean() + 1e-10))

sig = {m: [] for m in MODALITIES}
for pdata in test_pts[:5]:
    for _, stage, fp in pdata['epochs'][:15]:
        x = EPOCH_CACHE.get(fp)
        if x is None: continue
        for m, idxs in CONFIG['ch_idx'].items():
            sig[m].append(x[idxs])

print('='*46)
print('CENTRALIZATION ANALYSIS (justifies CoTAR)')
print('='*46)
print(f'{"Modality":<18} {"C":>3} {"SCI":>8} {"DIC":>8}')
print('-'*46)
labels_mod = {'bas':'BAS (EEG+EOG)','ecg':'ECG','emg':'EMG','respiratory':'Respiratory'}
for m in MODALITIES:
    arr = np.stack(sig[m], 0) if sig[m] else np.zeros((1,CONFIG['channels'][m],CONFIG['epoch_samples']))
    C   = arr.shape[1]
    sci = compute_sci(arr); dic = compute_dic(arr)
    sci_s = f'{sci:.4f}' if not np.isnan(sci) else 'N/A'
    dic_s = f'{dic:.4f}' if not np.isnan(dic) else 'N/A'
    print(f'{labels_mod[m]:<18} {C:>3} {sci_s:>8} {dic_s:>8}')
print('='*46)
print('High SCI (>0.5) confirms centralized structure -> CoTAR justified.')
""")

code("""
# SECTION 16 — Efficiency Analysis
# Compare all 3 variants on params, complexity, memory, speed.
print('='*62)
print('EFFICIENCY ANALYSIS — All 3 Variants')
print('='*62)

eff_data = {}
for variant in VARIANTS:
    model_ef = MCSleepModel(CONFIG, variant).to(DEVICE).eval()
    head_ef  = StagingHead(CONFIG['D'], CONFIG['lstm_hidden'],
                            CONFIG['lstm_layers'], CONFIG['n_stages'], CONFIG['dropout']).to(DEVICE).eval()
    # Params
    total_p = (sum(p.numel() for p in model_ef.parameters() if p.requires_grad) +
               sum(p.numel() for p in head_ef.parameters()  if p.requires_grad))
    # Warmup
    B, S = CONFIG['batch_size'], 10
    dummy = {m: torch.randn(B,S,CONFIG['channels'][m],640).to(DEVICE) for m in MODALITIES}
    with torch.no_grad():
        for _ in range(3): head_ef(model_ef(dummy, pretrain=False))
    # Peak memory
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): head_ef(model_ef(dummy, pretrain=False))
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    # Inference time
    s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
    times = []
    with torch.no_grad():
        for _ in range(50):
            torch.cuda.synchronize(); s_ev.record()
            head_ef(model_ef(dummy, pretrain=False))
            e_ev.record(); torch.cuda.synchronize()
            times.append(s_ev.elapsed_time(e_ev))
    eff_data[variant] = {'params': total_p, 'mem_mb': mem_mb, 'time_ms': float(np.mean(times))}
    del model_ef, head_ef

C_b, C_r = CONFIG['channels']['bas'], CONFIG['channels']['respiratory']
VL = {'baseline': 'SleepFM-base', 'cotar': '+CoTAR only', 'mcs_sleep': 'MCS-Sleep'}
print(f'{"Metric":<28} {"SleepFM-base":>14} {"+CoTAR only":>14} {"MCS-Sleep":>14}')
print('-'*72)
print(f'{"Parameters":<28}' +
      ''.join(f'{eff_data[v]["params"]/1e6:>13.3f}M' for v in VARIANTS))
print(f'{"Channel pool complexity":<28}' +
      f'{"O(C^2)":>14}{"O(C)":>14}{"O(C)":>14}')
print(f'{"  BAS (C={C_b})":<28}' +
      f'{"O("+str(C_b**2)+")":>14}{"O("+str(C_b)+")":>14}{"O("+str(C_b)+")":>14}')
print(f'{"  Resp (C={C_r})":<28}' +
      f'{"O("+str(C_r**2)+")":>14}{"O("+str(C_r)+")":>14}{"O("+str(C_r)+")":>14}')
print(f'{"Cross-source":<28}{"None":>14}{"None":>14}{"O(M^2)=O(16)":>14}')
print(f'{"Peak GPU memory (MB)":<28}' +
      ''.join(f'{eff_data[v]["mem_mb"]:>14.1f}' for v in VARIANTS))
print(f'{"Inference ms/batch":<28}' +
      ''.join(f'{eff_data[v]["time_ms"]:>14.1f}' for v in VARIANTS))
print('='*72)
""")


code("""
# SECTION 17 — Cross-Source Attention Heatmap
# Source: MCS-Sleep PPT Slide 8 — interpretability experiment
import seaborn as sns

model_hm = MCSleepModel(CONFIG, 'mcs_sleep').to(DEVICE)
head_hm  = StagingHead(CONFIG['D'], CONFIG['lstm_hidden'],
                        CONFIG['lstm_layers'], CONFIG['n_stages'], CONFIG['dropout']).to(DEVICE)
ck = torch.load('/content/mcs_sleep_finetune.pt', map_location=DEVICE)
model_hm.load_state_dict(ck['model_state'])
head_hm.load_state_dict(ck['head_state'])
model_hm.eval(); head_hm.eval()

attn_accum = []
with torch.no_grad():
    for mb, _ in test_ft_loader:
        md = {k: v.to(DEVICE) for k, v in mb.items()}
        with torch.amp.autocast('cuda'):
            model_hm(md, pretrain=False)
        aw = model_hm.cross_source.last_attn_weights
        if aw is not None:
            attn_accum.append(aw.float().cpu().numpy())
        if len(attn_accum) >= 25: break

mean_attn = np.concatenate(attn_accum, 0).mean(0)   # (4,4)
lbs_hm    = ['Brain\\n(BAS)', 'Heart\\n(ECG)', 'Muscle\\n(EMG)', 'Brainstem\\n(Resp)']
fig, ax   = plt.subplots(figsize=(6,5))
sns.heatmap(mean_attn, annot=True, fmt='.3f', cmap='Blues',
            xticklabels=lbs_hm, yticklabels=lbs_hm, ax=ax)
ax.set_title('Cross-Source Attention Heatmap\\n(avg over test set — MCS-Sleep PPT Slide 8)')
ax.set_ylabel('Query'); ax.set_xlabel('Key')
plt.tight_layout(); plt.savefig('/content/cross_source_attn_heatmap.png', dpi=150); plt.show()
print('Mean attention matrix:')
print(np.round(mean_attn, 3))
print('\\nExpected physiological patterns (PPT Slide 8):')
print('  Brain <-> Brainstem: HIGH  (respiratory drive / sleep apnea)')
print('  Brain <-> Heart:     MED   (autonomic regulation / HRV)')
print('  Brainstem <-> Muscle: MED  (REM atonia)')
del model_hm, head_hm
""")

code("""
# SECTION 18 — Results Summary
import pandas as pd

# Training curves for all 3 variants
fig, axes = plt.subplots(2, 3, figsize=(15,8))
for col, variant in enumerate(VARIANTS):
    vl = variant_labels[variant] if 'variant_labels' in dir() else variant
    h  = finetune_history[variant]
    axes[0,col].plot(h['tr_l'], c='steelblue', label='Train')
    axes[0,col].plot(h['vl_l'], c='orange',    label='Val')
    axes[0,col].set_title(f'FT Loss — {variant}'); axes[0,col].legend(); axes[0,col].grid(alpha=0.3)
    axes[1,col].plot([a*100 for a in h['tr_a']], c='steelblue', label='Train')
    axes[1,col].plot([a*100 for a in h['vl_a']], c='orange',    label='Val')
    axes[1,col].set_title(f'FT Acc — {variant}'); axes[1,col].set_ylabel('%')
    axes[1,col].legend(); axes[1,col].grid(alpha=0.3)
plt.suptitle('Fine-tuning Curves — All 3 Variants', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('/content/finetune_curves.png', dpi=100); plt.show()

# Final summary table
print()
print('='*64)
print('FINAL RESULTS — MCS-Sleep on ISRUC-Sleep')
print('='*64)
print(df_res.to_string())

# Bar chart: macro F1 comparison
fig, ax = plt.subplots(figsize=(8,5))
macro_f1s = [f1_score(all_results[v]['y_true'], all_results[v]['y_pred'],
                      average='macro', zero_division=0) for v in VARIANTS]
bars = ax.bar([variant_labels[v] for v in VARIANTS], macro_f1s, color=['#4C72B0','#DD8452','#55A868'])
for bar, val in zip(bars, macro_f1s):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005,
            f'{val:.4f}', ha='center', va='bottom', fontsize=11)
ax.set_ylim(0, 1.0); ax.set_ylabel('Macro F1'); ax.set_title('Sleep Staging — Macro F1 Comparison')
ax.grid(axis='y', alpha=0.3); plt.tight_layout()
plt.savefig('/content/macro_f1_comparison.png', dpi=150); plt.show()

print('\\nSaved files:')
for fp_ in ['/content/pretrain_curves.png', '/content/finetune_curves.png',
            '/content/confusion_matrix.png', '/content/cross_source_attn_heatmap.png',
            '/content/macro_f1_comparison.png']:
    import os
    print(f'  {"ok" if os.path.exists(fp_) else "MISSING"} {fp_}')
""")

code("""
# SECTION 19 — Save / Load Checkpoint Utilities
def save_checkpoint(model, optimizer, epoch, metric, path):
    \"\"\"Save model + optimizer state. Source: standard PyTorch checkpoint pattern.\"\"\"
    torch.save({
        'epoch':               epoch,
        'model_state_dict':    model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metric':              metric,
        'config':              CONFIG,
    }, path)
    print(f'Checkpoint saved -> {path}')

def load_checkpoint(model, optimizer, path, device=DEVICE):
    \"\"\"Load checkpoint and restore state.\"\"\"
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    print(f'Loaded epoch={ckpt["epoch"]+1} metric={ckpt["metric"]:.4f} from {path}')
    return ckpt['epoch'], ckpt['metric']

print('Checkpoint utilities ready.')
print('Usage:')
print('  save_checkpoint(model, opt, epoch, val_f1, "/content/my_ckpt.pt")')
print('  epoch, val_f1 = load_checkpoint(model, opt, "/content/my_ckpt.pt")')
""")

code("""
# SECTION 20 — Real Data Notes (comments only — no code changes needed)
# ─────────────────────────────────────────────────────────────────────────────
# To swap in MESA/MrOS/SHHS when available:
#
# 1. Channel counts: update CONFIG['channels'] and CONFIG['ch_idx']:
#      MESA:  EEG x6, EOG x2, ECG x1, EMG x1, Resp x2 = 12 ch
#      MrOS:  EEG x6, EOG x2, ECG x3, EMG x1, Resp x4 = 16 ch
#      SHHS:  EEG x2, EOG x2, ECG x1, EMG x1, Resp x3 = 9 ch
#
# 2. Sampling rate: set CONFIG['fs_source'] and recompute resample_up/down
#      Most PSG recorders: 128, 256, or 512 Hz
#      If already at 128Hz: set resample_up=1, resample_down=1
#
# 3. Disease labels: add a CoxPH fine-tuning head
#      class DiseasePredictionHead(nn.Module):
#          def __init__(self, D=128, n_diseases=6):
#              self.lstm = nn.LSTM(D,64,2,bidirectional=True,batch_first=True)
#              self.fc   = nn.Linear(128+2, n_diseases)   # +2 demographics
#          def forward(self, emb, demo): ...   # returns (B, n_diseases) risk scores
#      Loss: CoxPH per disease (6 independent survival heads)
#      Eval: C-Index + AUROC@6yr per disease
#
# 4. Everything else (CNNEncoder, CoTARChannelPool, CrossSourceInteraction,
#    TemporalTransformer, MCSleepModel) unchanged — just update CONFIG.
#
# 5. Pretraining scale: SleepFM used 585,000+ hours. With MESA+MrOS+SHHS:
#      ~30,000 hours. Use pretrain_epochs=50, lr=3e-4, batch_size=64.
print('Section 20: Real data migration notes (read comments above).')
""")


# ── Finalize notebook ──────────────────────────────────────────────────────────
nb.cells = cells
import nbformat
nbformat.validate(nb)
with open('/home/user/MCS_Sleep/MCS_Sleep_v2.ipynb', 'w') as f:
    nbformat.write(nb, f)
print(f'Written: MCS_Sleep_v2.ipynb  ({len(cells)} cells)')
