import nbformat, textwrap
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10.0"},"accelerator":"GPU","colab":{"provenance":[]}}
cells = []
def md(src): cells.append(nbformat.v4.new_markdown_cell(src))
def code(src): cells.append(nbformat.v4.new_code_cell(textwrap.dedent(src)))

md("# MCS-Sleep: Multimodal Centralized-Signal Sleep Foundation Model\n**ISRUC-Sleep | 5-class staging | CoTAR + CrossSourceInteraction**\n\nExact 3 changes from SleepFM (Nature Medicine 2026):\n1. `AttentionChannelPool` → `CoTARChannelPool` O(C²)→O(C) (TeCh/CoTAR ICLR 2026 Eq.2)\n2. `CrossSourceInteraction` transformer across 4 modality core tokens\n3. Cross-source residual update of modality embeddings")

code("""
# SECTION 0 — Install and GPU Check
# Source: required packages for ISRUC dataset + model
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
    'D': 128,
    'temporal_transformer_layers': 3,
    'temporal_nhead': 8,
    'temporal_ffn_dim': 512,
    'dropout': 0.1,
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
    'train_frac':  0.85,
    'val_frac':    0.10,
    'test_frac':   0.05,
    'batch_size':       32,
    'pretrain_seq_len': 72,
    'finetune_seq_len': 72,
    'pretrain_epochs':  30,
    'finetune_epochs':  40,
    'lr_pretrain':    1e-3,
    'lr_finetune':    3e-4,
    'weight_decay':   1e-4,
    'temperature':    0.15,
    'proj_dim':        128,
    'seed':             42,
}
import torch
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODALITIES = ['bas', 'ecg', 'emg', 'respiratory']
print(f'Device: {DEVICE}')
print(f'fs_source={CONFIG["fs_source"]} Hz -> resample {CONFIG["resample_up"]}/{CONFIG["resample_down"]} -> {CONFIG["fs_target"]} Hz')
print(f'Epoch samples: {CONFIG["epoch_samples"]} = {CONFIG["epoch_samples"]/CONFIG["fs_target"]:.0f}s @ {CONFIG["fs_target"]}Hz  v')
""")


code("""
# SECTION 2 — Download and Inspect Data
import kagglehub, os, numpy as np, pandas as pd
path = kagglehub.dataset_download('rishitjakharia/isruc-processed')
print('Downloaded to:', path)
all_csv = []
for root, dirs, fnames in os.walk(path):
    for f in sorted(fnames):
        if f.endswith('.csv'):
            all_csv.append(os.path.join(root, f))
print(f'Total CSV files: {len(all_csv)}')
df0 = pd.read_csv(all_csv[0])
n_rows, n_cols = df0.shape
fs_actual = n_rows / CONFIG['epoch_sec']
print(f'Sample: {os.path.basename(all_csv[0])}')
print(f'Shape: {df0.shape}  =>  fs = {n_rows}/{CONFIG["epoch_sec"]}s = {fs_actual} Hz')
resampled_len = int(n_rows * CONFIG['resample_up'] / CONFIG['resample_down'])
print(f'After resample_poly({CONFIG["resample_up"]},{CONFIG["resample_down"]}): {resampled_len} samples (target {CONFIG["epoch_samples"]} match={resampled_len==CONFIG["epoch_samples"]})')
print(f'Val range  Min: {df0.values[:,:13].min():.3f}  Max: {df0.values[:,:13].max():.3f}')
""")

code("""
# SECTION 3 — Lazy Dataset and DataLoaders
import re, math, torch, os, functools, warnings
from collections import defaultdict
from multiprocessing import Pool
from scipy.signal import resample_poly
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

STAGE_MAP = {'stagew': 0, 'stagen1': 1, 'stagen2': 2, 'stagen3': 3, 'stager': 4}

def parse_filename(fpath):
    \"\"\"Extract (patient_id, stage_int, event_num) from ISRUC CSV filename.\"\"\"
    fname = os.path.basename(fpath).lower()
    m = re.search(r'(s\\d+_p\\d+)(?:_\\d+)?_(stage\\w+)_event(\\d+)_session(\\d+)', fname)
    if m is None: return None
    stage_int = STAGE_MAP.get(m.group(2), -1)
    if stage_int == -1: return None
    return m.group(1), stage_int, int(m.group(3))

def build_index(all_csv):
    \"\"\"Build {patient_id: [(event, stage, filepath), ...]} sorted by event.\"\"\"
    pi = defaultdict(list)
    skipped = 0
    for fp in all_csv:
        r = parse_filename(fp)
        if r is None: skipped += 1; continue
        pid, stage, ev = r
        pi[pid].append((ev, stage, fp))
    print(f'Files: {len(all_csv)}  skipped: {skipped}  patients: {len(pi)}')
    for pid in pi: pi[pid].sort(key=lambda x: x[0])
    return dict(pi)

def subsample_balanced(patient_list, n_total=4000, seed=42):
    \"\"\"Subsample epochs to ~equal class balance. Source: class-balance fix.\"\"\"
    rng       = np.random.default_rng(seed)
    per_class = n_total // 5
    by_class  = defaultdict(list)
    for p in patient_list:
        for ep in p['epochs']:
            by_class[ep[1]].append((p['patient_id'], ep))
    print('Before subsampling:')
    for s, nm in enumerate(CONFIG['stage_names']):
        print(f'  {nm}: {len(by_class[s])}')
    selected = defaultdict(list)
    for s in range(5):
        pool   = by_class[s]
        n      = min(per_class, len(pool))
        chosen = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
        for pid, ep in chosen:
            selected[pid].append(ep)
    new_patient_list = []
    for p in patient_list:
        eps = selected.get(p['patient_id'], [])
        if eps:
            eps.sort(key=lambda x: x[0])
            new_patient_list.append({'patient_id': p['patient_id'], 'epochs': eps})
    lc_new = np.zeros(5, dtype=int)
    for p in new_patient_list:
        for _, s, _ in p['epochs']: lc_new[s] += 1
    total = lc_new.sum()
    print(f'After subsampling: {total} epochs, {len(new_patient_list)} patients')
    for s, nm in enumerate(CONFIG['stage_names']):
        print(f'  {nm}: {lc_new[s]} ({100*lc_new[s]/total:.1f}%)')
    return new_patient_list

def _load_one(fp, cfg):
    \"\"\"Load+resample one CSV epoch -> (13, 3840) float32. Multiprocessing-safe.\"\"\"
    try:
        up, dn = cfg['resample_up'], cfg['resample_down']
        tgt    = cfg['epoch_samples']
        C      = cfg['n_csv_channels']
        data   = pd.read_csv(fp, header=0).values[:, :C].astype(np.float32)
        rs     = np.stack([resample_poly(data[:, c], up, dn) for c in range(C)], axis=1)
        if rs.shape[0] >= tgt:
            rs = rs[:tgt]
        else:
            rs = np.concatenate([rs, np.zeros((tgt-rs.shape[0], C), np.float32)], 0)
        return fp, rs.T.astype(np.float32)   # (13, 3840)
    except Exception as e:
        return fp, None

def build_cache(all_csv, cfg):
    \"\"\"Pre-load all needed epochs into RAM. Source: lazy-loading fix.\"\"\"
    fn     = functools.partial(_load_one, cfg=cfg)
    cache  = {}
    failed = 0
    with Pool(processes=4) as pool:
        for fp, arr in tqdm(pool.imap(fn, all_csv, chunksize=32),
                            total=len(all_csv), desc='Building cache'):
            cache[fp] = arr
            if arr is None: failed += 1
    gb = (len(cache)-failed) * 13 * cfg['epoch_samples'] * 4 / 1024**3
    print(f'Cache: {len(cache)-failed} ok, {failed} failed. RAM ~{gb:.2f} GB')
    return cache

class ISRUCDataset(Dataset):
    \"\"\"
    ISRUC-Sleep PyTorch Dataset.
    mode='pretrain': returns modality dict (no labels, with augmentation)
    mode='finetune': returns (modality_dict, center_epoch_label)
    Each modality tensor: (seq_len, C_mod, 640)
    \"\"\"
    def __init__(self, patient_list, cfg, cache, mode='pretrain'):
        self.cfg     = cfg
        self.mode    = mode
        self.cache   = cache
        self.ch_idx  = cfg['ch_idx']
        self.W       = cfg['window_samples']
        self.TPE     = cfg['tokens_per_epoch']
        seq_tokens   = cfg['pretrain_seq_len'] if mode == 'pretrain' else cfg['finetune_seq_len']
        self.seq_tok = seq_tokens
        self.seq_ep  = max(1, seq_tokens // self.TPE)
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
            if x is None:
                x = np.zeros((13, self.cfg['epoch_samples']), np.float32)
            X_list.append(x)
        X  = np.stack(X_list, 0)                            # (n_ep, 13, 3840)
        mu    = X.mean(axis=2, keepdims=True)
        sigma = X.std( axis=2, keepdims=True) + 1e-8
        X     = (X - mu) / sigma                            # z-score per channel
        if self.mode == 'pretrain':
            scale = (0.9 + 0.2*np.random.rand(X.shape[0], X.shape[1], 1)).astype(np.float32)
            X     = X * scale + (0.05*np.random.randn(*X.shape)).astype(np.float32)
        # -> tokens (seq_tok, 13, 640)
        tokens = X.reshape(X.shape[0], 13, self.TPE, self.W).transpose(0,2,1,3).reshape(-1,13,self.W)
        S = self.seq_tok
        if tokens.shape[0] >= S:
            tokens = tokens[:S]
        else:
            tokens = np.concatenate([tokens, np.zeros((S-tokens.shape[0],13,self.W), np.float32)], 0)
        mod = {m: torch.from_numpy(tokens[:, idxs, :]).float()
               for m, idxs in self.ch_idx.items()}
        if self.mode == 'pretrain':
            return mod
        else:
            # FIX: correct center label (matches __getitem__ logic)
            center = min((start + end) // 2, n - 1)
            return mod, int(epochs[center][1])
""")


code("""
# SECTION 3b — Build Index, Cache, Splits, DataLoaders
patient_index = build_index(all_csv)
patient_list  = [{'patient_id': pid, 'epochs': eps}
                 for pid, eps in sorted(patient_index.items()) if len(eps) >= 10]
print(f'Usable patients: {len(patient_list)}')

finetune_patient_list = subsample_balanced(patient_list, n_total=4000, seed=CONFIG['seed'])

np.random.seed(CONFIG['seed'])
perm    = np.random.permutation(len(patient_list))
n_train = int(len(patient_list) * CONFIG['train_frac'])
n_val   = int(len(patient_list) * CONFIG['val_frac'])
train_ids = set(patient_list[i]['patient_id'] for i in perm[:n_train])
val_ids   = set(patient_list[i]['patient_id'] for i in perm[n_train:n_train+n_val])
test_ids  = set(patient_list[i]['patient_id'] for i in perm[n_train+n_val:])

train_pts_ft  = [p for p in finetune_patient_list if p['patient_id'] in train_ids]
val_pts_ft    = [p for p in finetune_patient_list if p['patient_id'] in val_ids]
test_pts_ft   = [p for p in finetune_patient_list if p['patient_id'] in test_ids]
train_pts_pre = train_pts_ft
val_pts_pre   = val_pts_ft

print(f'Pretrain  Train: {len(train_pts_pre)} patients | Val: {len(val_pts_pre)}')
print(f'Finetune  Train: {len(train_pts_ft)}  | Val: {len(val_pts_ft)} | Test: {len(test_pts_ft)}')

needed_csv  = list({ep[2] for p in finetune_patient_list for ep in p['epochs']})
EPOCH_CACHE = build_cache(needed_csv, CONFIG)

pretrain_ds = ISRUCDataset(train_pts_pre, CONFIG, EPOCH_CACHE, mode='pretrain')
val_pre_ds  = ISRUCDataset(val_pts_pre,   CONFIG, EPOCH_CACHE, mode='pretrain')
train_ft_ds = ISRUCDataset(train_pts_ft,  CONFIG, EPOCH_CACHE, mode='finetune')
val_ft_ds   = ISRUCDataset(val_pts_ft,    CONFIG, EPOCH_CACHE, mode='finetune')
test_ft_ds  = ISRUCDataset(test_pts_ft,   CONFIG, EPOCH_CACHE, mode='finetune')
print(f'Pretrain: {len(pretrain_ds)} | FT-train: {len(train_ft_ds)} | FT-val: {len(val_ft_ds)} | Test: {len(test_ft_ds)}')

# FIX: simplified ft_labels matching __getitem__ center logic exactly
ft_labels = []
for pdata, start in train_ft_ds.samples:
    n      = len(pdata['epochs'])
    end    = min(start + train_ft_ds.seq_ep, n)
    center = min((start + end) // 2, n - 1)
    ft_labels.append(pdata['epochs'][center][1])
ft_labels = np.array(ft_labels)

cc = np.bincount(ft_labels, minlength=5).astype(float)
sw = (1.0 / (cc + 1e-8))[ft_labels]
balanced_sampler = WeightedRandomSampler(torch.from_numpy(sw).float(),
                                          num_samples=len(ft_labels), replacement=True)
print('Label dist in train_ft_ds:', dict(zip(CONFIG['stage_names'], cc.astype(int))))

_kw = dict(batch_size=CONFIG['batch_size'], num_workers=0, pin_memory=False)
pretrain_loader = DataLoader(pretrain_ds, shuffle=True,             **_kw)
val_pre_loader  = DataLoader(val_pre_ds,  shuffle=False,            **_kw)
train_ft_loader = DataLoader(train_ft_ds, sampler=balanced_sampler, **_kw)
val_ft_loader   = DataLoader(val_ft_ds,   shuffle=False,            **_kw)
test_ft_loader  = DataLoader(test_ft_ds,  shuffle=False,            **_kw)
print('DataLoaders ready.')
""")


code("""
# SECTION 4 — CNN Encoder
# Source: SleepFM paper Methods, 'Architectural details'
# Applied per-channel per 5-sec window.  Input: (N,1,640) -> Output: (N,128)
import torch.nn as nn, torch.nn.functional as F
class CNNEncoder(nn.Module):
    \"\"\"Identical to SleepFM CNN encoder. Source: SleepFM Methods.\"\"\"
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,  8,  7, padding=3), nn.BatchNorm1d(8),  nn.GELU(),
            nn.Conv1d(8,  16, 7, padding=3), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 128))
    def forward(self, x): return self.net(x)

_t = CNNEncoder()
assert _t(torch.randn(4,1,640)).shape == (4,128); del _t
print('CNNEncoder OK')
""")

code("""
# SECTION 5 — CoTAR Channel Pool
# Source: TeCh/CoTAR ICLR 2026, Equation (2)
# MCS-Sleep change #1: replaces SleepFM O(C^2) self-attention pool
class CoTARChannelPool(nn.Module):
    \"\"\"
    MLP-based weighted aggregation + redistribution. O(C) complexity.
    Source: TeCh/CoTAR ICLR 2026 Eq.(2) — exact 6-step algorithm.
    Input:  emb (B,S,C,D)
    Output: core_token (B*S,Dc),  modality_emb (B,S,D)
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
        # AGGREGATION (TeCh Eq.2 steps 1-3)
        O_tilde = self.W2(F.gelu(self.W1(X)))             # (B*S, C, Dc)
        O_w     = F.softmax(O_tilde, dim=1)               # softmax over channels
        C_o     = (O_tilde * O_w).sum(1)                  # (B*S, Dc)  <- core token
        # REDISTRIBUTION (TeCh Eq.2 steps 4-6)
        Co_exp  = C_o.unsqueeze(1).expand(-1, C, -1)      # (B*S, C, Dc)
        O_Co    = torch.cat([X[..., :self.Dc], Co_exp], -1) # (B*S, C, 2*Dc)
        A       = self.W4(F.gelu(self.W3(O_Co)))          # (B*S, C, D)
        return C_o, A.mean(1).reshape(B, S, D)

_t = CoTARChannelPool()
c, e = _t(torch.randn(2,6,8,128))
assert c.shape==(12,32) and e.shape==(2,6,128); del _t
print('CoTARChannelPool OK  (O(C) complexity)')
""")

code("""
# SECTION 6 — Cross-Source Interaction Layer
# Source: MCS-Sleep PPT Slide 6 — change #2
# O(M^2) = O(16) for 4 modalities — negligible overhead
class CrossSourceInteraction(nn.Module):
    \"\"\"
    2-layer PreNorm transformer over the 4 modality core tokens.
    Source: MCS-Sleep PPT Slide 6.
    Stores last_attn_weights (B*S,4,4) for interpretability heatmap (Slide 8).
    Input:  core_tokens list[4 x (B*S,Dc)], modality_embs list[4 x (B,S,D)]
    Output: updated modality_embs list[4 x (B,S,D)]  (residual add)
    \"\"\"
    def __init__(self, Dc=32, D=128, n_layers=2, nhead=4, ffn_dim=128):
        super().__init__()
        self.last_attn_weights = None
        self.layers = nn.ModuleList([nn.ModuleDict({
            'n1':  nn.LayerNorm(Dc),
            'attn': nn.MultiheadAttention(Dc, nhead, batch_first=True),
            'n2':  nn.LayerNorm(Dc),
            'ffn': nn.Sequential(nn.Linear(Dc, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, Dc))
        }) for _ in range(n_layers)])
        self.proj = nn.ModuleDict({m: nn.Linear(Dc, D) for m in MODALITIES})

    def forward(self, core_tokens, modality_embs):
        x       = torch.stack(core_tokens, dim=1)   # (B*S, 4, Dc)
        aw_last = None
        for i, layer in enumerate(self.layers):
            last     = (i == len(self.layers)-1)
            xn       = layer['n1'](x)
            out, aw  = layer['attn'](xn, xn, xn, need_weights=last, average_attn_weights=True)
            if last: aw_last = aw
            x = x + out
            x = x + layer['ffn'](layer['n2'](x))
        self.last_attn_weights = aw_last             # (B*S, 4, 4)
        B, S, D = modality_embs[0].shape
        # MCS-Sleep change #3: cross-source residual update
        return [modality_embs[i] + self.proj[m](x[:, i, :]).reshape(B, S, D)
                for i, m in enumerate(MODALITIES)]

_t  = CrossSourceInteraction()
ct  = [torch.randn(12,32) for _ in range(4)]
me  = [torch.randn(2,6,128) for _ in range(4)]
up  = _t(ct, me)
assert up[0].shape==(2,6,128) and _t.last_attn_weights.shape==(12,4,4); del _t
print('CrossSourceInteraction OK  (O(16) cross-source)')
""")


code("""
# SECTION 7 — Temporal Transformer and Temporal Pooling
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
    def __init__(self, D=128, nhead=8, ffn=512, n_layers=3, dropout=0.1):
        super().__init__()
        self.pe = SinusoidalPE(D)
        layer   = nn.TransformerEncoderLayer(
            d_model=D, nhead=nhead, dim_feedforward=ffn,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True)
        self.tx = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
    def forward(self, x): return self.tx(self.pe(x))

class TemporalPooling(nn.Module):
    \"\"\"Learnable attention-weighted pooling S->1. Source: SleepFM Methods.\"\"\"
    def __init__(self, D=128):
        super().__init__()
        self.score = nn.Linear(D, 1)
    def forward(self, x):
        return (F.softmax(self.score(x), dim=1) * x).sum(1)

_x = torch.randn(2,72,128)
assert TemporalTransformer()(_x).shape == (2,72,128)
assert TemporalPooling()(_x).shape     == (2,128); del _x
print('TemporalTransformer + TemporalPooling OK')
""")

code("""
# SECTION 8 — Projection Head (SimCLR fix for LOO-CL)
# Source: SimCLR (Chen et al. ICML 2020)
# Critical fix vs v1: prevents backbone representation collapse during pretraining
class ProjectionHead(nn.Module):
    \"\"\"
    2-layer MLP projection head for LOO-CL pretraining.
    Source: SimCLR Chen et al. ICML 2020.
    Prevents backbone collapse: project head output used in loss,
    backbone embeddings discarded at fine-tune time.
    Input/Output: (B, D) -> (B, proj_dim)
    \"\"\"
    def __init__(self, D=128, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D, D), nn.BatchNorm1d(D), nn.ReLU(),
            nn.Linear(D, proj_dim))
    def forward(self, x): return self.net(x)

assert ProjectionHead()(torch.randn(4,128)).shape == (4,128)
print('ProjectionHead OK')
""")

code("""
# SECTION 9 — Full MCS-Sleep Model
# Sources: SleepFM (backbone), TeCh/CoTAR (channel pool), MCS-Sleep PPT (cross-source)
class MCSleepModel(nn.Module):
    \"\"\"
    MCS-Sleep: SleepFM backbone with CoTARChannelPool + CrossSourceInteraction.
    Exactly 3 changes from SleepFM:
      #1 CoTARChannelPool (O(C) vs O(C^2))
      #2 CrossSourceInteraction after channel pooling
      #3 Residual cross-source update of modality embeddings

    pretrain=True:  CNN->CoTAR->CrossSource->TemporalTx->TemporalPool->ProjHead
                    returns {mod: (B,proj_dim)}
    pretrain=False: same pipeline, returns mean-fused (B,S,D) for StagingHead
    \"\"\"
    def __init__(self, cfg):
        super().__init__()
        D, Dc = cfg['D'], cfg['Dc']
        self.D       = D
        self.encoder = CNNEncoder()
        self.channel_pool = nn.ModuleDict({m: CoTARChannelPool(D, Dc)        for m in MODALITIES})
        self.cross_source = CrossSourceInteraction(
            Dc=Dc, D=D,
            n_layers=cfg['cross_source_layers'],
            nhead=cfg['cross_source_nhead'],
            ffn_dim=cfg['cross_source_ffn_dim'])
        self.temporal_tx   = nn.ModuleDict({m: TemporalTransformer(
            D, cfg['temporal_nhead'], cfg['temporal_ffn_dim'],
            cfg['temporal_transformer_layers'], cfg['dropout'])  for m in MODALITIES})
        self.temporal_pool = nn.ModuleDict({m: TemporalPooling(D)            for m in MODALITIES})
        self.proj_heads    = nn.ModuleDict({m: ProjectionHead(D, cfg['proj_dim']) for m in MODALITIES})

    def _cnn_encode(self, x_mod):
        \"\"\"(B,S,C,640) -> (B,S,C,D)\"\"\"
        B, S, C, L = x_mod.shape
        return self.encoder(x_mod.reshape(B*S*C, 1, L)).reshape(B, S, C, self.D)

    def forward(self, mod_dict, pretrain=True):
        core_tokens, mod_embs = [], []
        for m in MODALITIES:
            emb      = self._cnn_encode(mod_dict[m].to(next(self.parameters()).device))
            c_o, e_m = self.channel_pool[m](emb)
            core_tokens.append(c_o)
            mod_embs.append(e_m)
        mod_embs = self.cross_source(core_tokens, mod_embs)   # change #2 & #3
        z_dict, temp_out = {}, {}
        for i, m in enumerate(MODALITIES):
            t_out       = self.temporal_tx[m](mod_embs[i])
            temp_out[m] = t_out
            z_pool      = self.temporal_pool[m](t_out)
            z_dict[m]   = self.proj_heads[m](z_pool) if pretrain else z_pool
        if pretrain:
            return z_dict
        return torch.stack([temp_out[m] for m in MODALITIES], 0).mean(0)  # (B,S,D)

model = MCSleepModel(CONFIG).to(DEVICE)
_d    = {m: torch.randn(2,10,CONFIG['channels'][m],640).to(DEVICE) for m in MODALITIES}
_z    = model(_d, pretrain=True)
_f    = model(_d, pretrain=False)
n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'MCSleepModel OK  params={n_p/1e6:.2f}M  z_bas={_z["bas"].shape}  fused={_f.shape}')
del _d, _z, _f
""")

code("""
# SECTION 10 — Staging Head
# Source: SleepFM paper Methods, fine-tuning; ISRUC has no disease labels
class StagingHead(nn.Module):
    \"\"\"
    5-class sleep staging head.
    Source: SleepFM paper Methods 'Fine-tuning' (disease head replaced with staging).
    Architecture: BiLSTM(128->64 bidir) -> mean pool -> Linear(128,5)
    Input: (B,S,D) -> logits (B,5)
    \"\"\"
    def __init__(self, D=128, hidden=64, n_layers=2, n_classes=5, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(D, hidden, n_layers, bidirectional=True,
                            batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden*2, n_classes)
    def forward(self, emb):
        out, _ = self.lstm(emb)
        return self.fc(self.drop(out.mean(1)))

assert StagingHead()(torch.randn(2,60,128)).shape == (2,5)
print('StagingHead OK')
""")

code("""
# SECTION 11 — LOO-CL Pretraining Loss
# Source: SleepFM paper Methods, 'Pretraining' section
def loo_cl_loss(z: dict, temperature: float = 0.07) -> torch.Tensor:
    \"\"\"
    Leave-One-Out Contrastive Learning loss.
    Source: SleepFM paper Methods 'Pretraining'.
    For each modality i: z_neg = mean(other 3 proj outputs).
    L2-normalise both -> (B,B) sim matrix / temperature -> CE loss.
    Returns: mean of 4 per-modality losses.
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
print(f'LOO-CL test: {loo_cl_loss(_z).item():.4f}  (expect ~log(4) = {math.log(4):.4f})')
del _z
""")


code("""
# SECTION 12 — Pretraining Loop
# Source: SleepFM paper Methods — LOO-CL pretraining
# Fix: AdamW + cosine LR (prevents plateau), grad clip (prevents explosion)
import matplotlib.pyplot as plt
from tqdm import tqdm

print('='*58)
print('PRETRAINING — LOO-CL  (AdamW + cosine LR + warmup)')
print('='*58)

optimizer_pt = torch.optim.AdamW(model.parameters(),
                                  lr=CONFIG['lr_pretrain'],
                                  weight_decay=CONFIG['weight_decay'])
total_steps_pt = CONFIG['pretrain_epochs'] * len(pretrain_loader)
scheduler_pt   = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer_pt, T_max=total_steps_pt, eta_min=1e-5)
scaler_pt = torch.amp.GradScaler('cuda')

train_losses_pt, val_losses_pt = [], []
best_val_pt   = float('inf')
PRETRAIN_CKPT = '/content/mcs_sleep_pretrain.pt'

for epoch in range(CONFIG['pretrain_epochs']):
    model.train()
    ep_loss, nb = 0.0, 0
    pbar = tqdm(pretrain_loader, desc=f'PT {epoch+1}/{CONFIG["pretrain_epochs"]}', leave=False)
    for batch in pbar:
        md = {k: v.to(DEVICE) for k, v in batch.items()}
        optimizer_pt.zero_grad()
        with torch.amp.autocast('cuda'):
            loss = loo_cl_loss(model(md, pretrain=True), CONFIG['temperature'])
        scaler_pt.scale(loss).backward()
        scaler_pt.unscale_(optimizer_pt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler_pt.step(optimizer_pt); scaler_pt.update()
        scheduler_pt.step()
        ep_loss += loss.item(); nb += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}',
                          'lr': f'{scheduler_pt.get_last_lr()[0]:.1e}'})
    avg_train = ep_loss / max(nb, 1)
    train_losses_pt.append(avg_train)

    model.eval()
    v_loss, nv = 0.0, 0
    with torch.no_grad():
        for batch in val_pre_loader:
            md = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.amp.autocast('cuda'):
                v_loss += loo_cl_loss(model(md, pretrain=True), CONFIG['temperature']).item()
            nv += 1
    avg_val = v_loss / max(nv, 1)
    val_losses_pt.append(avg_val)
    print(f'Epoch {epoch+1:3d}/{CONFIG["pretrain_epochs"]} | Train: {avg_train:.4f} | '
          f'Val: {avg_val:.4f} | LR: {scheduler_pt.get_last_lr()[0]:.1e}')
    if avg_val < best_val_pt:
        best_val_pt = avg_val
        torch.save({'model_state': model.state_dict(), 'epoch': epoch,
                    'val_loss': avg_val}, PRETRAIN_CKPT)
        print(f'  Saved (val_loss={best_val_pt:.4f})')

fig, ax = plt.subplots(figsize=(8,4))
ax.plot(train_losses_pt, label='Train', c='steelblue')
ax.plot(val_losses_pt,   label='Val',   c='orange')
ax.set_title('MCS-Sleep Pretrain Loss (LOO-CL)'); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig('/content/pretrain_curve.png', dpi=100); plt.show()
print(f'Pretraining done. Best val loss: {best_val_pt:.4f}')
""")

code("""
# SECTION 13 — Fine-tuning Loop
# Source: SleepFM paper Methods, fine-tuning; 2-phase: freeze->unfreeze backbone
# Fix: warmup+cosine LR, separate optimizer phases, balanced sampler
import warnings
print('='*58)
print('FINE-TUNING  (2-phase: freeze 5ep -> unfreeze all)')
print('='*58)

ckpt = torch.load(PRETRAIN_CKPT, map_location=DEVICE)
model.load_state_dict(ckpt['model_state'])
print(f'Loaded pretrain ckpt epoch={ckpt["epoch"]+1}, val_loss={ckpt["val_loss"]:.4f}')

head = StagingHead(D=CONFIG['D'], hidden=CONFIG['lstm_hidden'],
                   n_layers=CONFIG['lstm_layers'], n_classes=CONFIG['n_stages'],
                   dropout=CONFIG['dropout']).to(DEVICE)

# Phase 1: freeze backbone
for p in model.parameters(): p.requires_grad = False

optimizer_ft = torch.optim.AdamW(head.parameters(), lr=3e-4,
                                  weight_decay=CONFIG['weight_decay'])
n_steps_ft   = CONFIG['finetune_epochs'] * len(train_ft_loader)
warmup        = int(0.1 * n_steps_ft)

def lr_lambda(step):
    if step < warmup: return step / max(warmup, 1)
    p = (step - warmup) / max(n_steps_ft - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * p))

scheduler_ft = torch.optim.lr_scheduler.LambdaLR(optimizer_ft, lr_lambda)
scaler_ft    = torch.amp.GradScaler('cuda')
criterion    = nn.CrossEntropyLoss()

train_losses_ft, val_losses_ft = [], []
train_accs_ft,   val_accs_ft   = [], []
best_val_acc  = 0.0
FINETUNE_CKPT = '/content/mcs_sleep_finetune.pt'
FREEZE_EPOCHS = 5

for epoch in range(CONFIG['finetune_epochs']):
    if epoch == FREEZE_EPOCHS:
        for p in model.parameters(): p.requires_grad = True
        all_params   = list(model.parameters()) + list(head.parameters())
        optimizer_ft = torch.optim.AdamW(all_params, lr=1e-4,
                                          weight_decay=CONFIG['weight_decay'])
        remaining    = (CONFIG['finetune_epochs']-FREEZE_EPOCHS) * len(train_ft_loader)
        scheduler_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_ft, T_max=max(remaining,1), eta_min=1e-6)
        scaler_ft    = torch.amp.GradScaler('cuda')
        print('Backbone unfrozen at epoch 5, lr=1e-4 cosine decay')

    model.train(); head.train()
    ep_loss, ep_ok, ep_n = 0.0, 0, 0
    pbar = tqdm(train_ft_loader, desc=f'FT {epoch+1}/{CONFIG["finetune_epochs"]}', leave=False)
    for mb, labels in pbar:
        md = {k: v.to(DEVICE) for k, v in mb.items()}
        lb = labels.to(DEVICE)
        optimizer_ft.zero_grad()
        with torch.amp.autocast('cuda'):
            logits = head(model(md, pretrain=False))
            loss   = criterion(logits, lb)
        scaler_ft.scale(loss).backward()
        scaler_ft.unscale_(optimizer_ft)
        clip_params = (list(model.parameters())+list(head.parameters())
                       if epoch >= FREEZE_EPOCHS else list(head.parameters()))
        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        scaler_ft.step(optimizer_ft); scaler_ft.update()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            scheduler_ft.step()
        ep_loss += loss.item(); ep_ok += (logits.argmax(1)==lb).sum().item(); ep_n += lb.size(0)
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{ep_ok/max(ep_n,1):.3f}'})

    avg_tl = ep_loss / max(len(train_ft_loader),1)
    avg_ta = ep_ok   / max(ep_n,1)
    train_losses_ft.append(avg_tl); train_accs_ft.append(avg_ta)

    model.eval(); head.eval()
    v_loss, v_ok, v_n = 0.0, 0, 0
    with torch.no_grad():
        for mb, labels in val_ft_loader:
            md = {k: v.to(DEVICE) for k, v in mb.items()}
            lb = labels.to(DEVICE)
            with torch.amp.autocast('cuda'):
                logits = head(model(md, pretrain=False))
                v_loss += criterion(logits, lb).item()
            v_ok += (logits.argmax(1)==lb).sum().item(); v_n += lb.size(0)
    avg_vl = v_loss / max(len(val_ft_loader),1)
    avg_va = v_ok   / max(v_n,1)
    val_losses_ft.append(avg_vl); val_accs_ft.append(avg_va)
    print(f'Epoch {epoch+1:2d}/{CONFIG["finetune_epochs"]} | '
          f'Train loss={avg_tl:.4f} acc={avg_ta:.3f} | Val loss={avg_vl:.4f} acc={avg_va:.3f}')
    if avg_va > best_val_acc:
        best_val_acc = avg_va
        torch.save({'model_state': model.state_dict(), 'head_state': head.state_dict(),
                    'epoch': epoch, 'val_acc': avg_va}, FINETUNE_CKPT)
        print(f'  Saved (val_acc={best_val_acc:.4f})')

print(f'Fine-tuning done. Best val_acc={best_val_acc:.4f} ({best_val_acc*100:.1f}%)')
""")


code("""
# SECTION 14 — Sleep Staging Evaluation
import seaborn as sns
from sklearn.metrics import f1_score, classification_report, confusion_matrix

ckpt_ft = torch.load(FINETUNE_CKPT, map_location=DEVICE)
model.load_state_dict(ckpt_ft['model_state'])
head.load_state_dict(ckpt_ft['head_state'])
print(f'Loaded best FT ckpt (epoch={ckpt_ft["epoch"]+1}, val_acc={ckpt_ft["val_acc"]:.4f})')

model.eval(); head.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for mb, labels in tqdm(test_ft_loader, desc='Evaluating test set'):
        md = {k: v.to(DEVICE) for k, v in mb.items()}
        with torch.amp.autocast('cuda'):
            logits = head(model(md, pretrain=False))
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

y_true   = np.array(all_labels)
y_pred   = np.array(all_preds)
f1_per   = f1_score(y_true, y_pred, average=None,    labels=list(range(5)), zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
acc      = (y_true == y_pred).mean()

print()
print('='*52)
print('SLEEP STAGING — MCS-Sleep on ISRUC-Sleep')
print('='*52)
print(f'{"Stage":<12} {"F1":>10} {"Support":>10}')
print('-'*52)
for i, name in enumerate(CONFIG['stage_names']):
    sup = (y_true==i).sum()
    print(f'{name:<12} {f1_per[i]:>10.4f} {sup:>10}')
print('-'*52)
print(f'{"Macro F1":<12} {macro_f1:>10.4f}')
print(f'{"Accuracy":<12} {acc:>10.4f}  ({acc*100:.2f}%)')
print('='*52)
target_met = 'TARGET MET' if acc >= 0.95 else f'below target (need >= 95%)'
print(f'-> {target_met}')
print()
print(classification_report(y_true, y_pred,
      target_names=CONFIG['stage_names'], zero_division=0))

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(7,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CONFIG['stage_names'], yticklabels=CONFIG['stage_names'], ax=ax)
ax.set_title(f'MCS-Sleep Confusion Matrix  (Acc={acc*100:.1f}%)')
ax.set_ylabel('True'); ax.set_xlabel('Predicted')
plt.tight_layout(); plt.savefig('/content/confusion_matrix.png', dpi=150); plt.show()
""")

code("""
# SECTION 15 — Centralization Analysis (SCI & DIC)
# Source: TeCh paper Appendix C.6 — justifies CoTAR for PSG signals

def compute_sci(X_mod):
    \"\"\"
    Spectral Centralization Index: SCI = lambda_max / sum(lambda).
    Source: TeCh paper Appendix C.6.
    X_mod: (n_epochs, C, T)  -- high SCI means one dominant mode -> centralized
    \"\"\"
    n, C, T = X_mod.shape
    if C < 2: return float('nan')
    eigs = np.abs(np.linalg.eigvalsh(np.cov(X_mod.transpose(1,0,2).reshape(C,-1))))
    return float(eigs.max() / (eigs.sum() + 1e-10))

def compute_dic(X_mod, max_ep=80):
    \"\"\"
    Dynamic Influence Centralization via VAR(1).
    Source: TeCh paper Appendix C.6.
    X_mod: (n_epochs, C, T)  -- high DIC means one channel drives all others
    \"\"\"
    n, C, T = X_mod.shape
    if C < 2: return float('nan')
    Xseq = X_mod[:max_ep].transpose(0,2,1).reshape(-1, C)
    Z, Y = Xseq[:-1].T, Xseq[1:].T
    try:
        A = Y @ Z.T @ np.linalg.inv(Z @ Z.T + 1e-8*np.eye(C))
    except np.linalg.LinAlgError:
        return float('nan')
    s  = np.abs(A).sum(0)
    sm = s.mean()
    return float((s.max() - sm) / (sm + 1e-10))

# FIX: use test_pts_ft (not undefined test_pts) and EPOCH_CACHE (not undefined load_epoch)
sig = {m: [] for m in MODALITIES}
for pdata in test_pts_ft[:5]:
    for _, stage, fp in pdata['epochs'][:15]:
        x = EPOCH_CACHE.get(fp)
        if x is None: continue
        for m, idxs in CONFIG['ch_idx'].items():
            sig[m].append(x[idxs])

print('='*44)
print('CENTRALIZATION ANALYSIS (justifies CoTAR)')
print('='*44)
print(f'{"Modality":<16} {"C":>3} {"SCI":>8} {"DIC":>8}')
print('-'*44)
lbs_mod = {'bas':'BAS (EEG/EOG)','ecg':'ECG','emg':'EMG','respiratory':'Respiratory'}
for m in MODALITIES:
    arr = np.stack(sig[m], 0) if sig[m] else np.zeros((1,CONFIG['channels'][m],CONFIG['epoch_samples']))
    C   = arr.shape[1]
    sci = compute_sci(arr)
    dic = compute_dic(arr)
    if C >= 2:
        print(f'{lbs_mod[m]:<16} {C:>3} {sci:>8.4f} {dic:>8.4f}')
    else:
        print(f'{lbs_mod[m]:<16} {C:>3} {"N/A":>8} {"N/A":>8}')
print('='*44)
print('High SCI (>0.5) confirms centralized structure -> CoTAR justified.')
""")

code("""
# SECTION 16 — Efficiency Analysis
def measure_efficiency(model, head, n_measure=50):
    \"\"\"Measure params, peak GPU memory, mean inference time.\"\"\"
    model.eval(); head.eval()
    B, S = CONFIG['batch_size'], 10
    dummy = {m: torch.randn(B,S,CONFIG['channels'][m],640).to(DEVICE) for m in MODALITIES}
    total_p = (sum(p.numel() for p in model.parameters() if p.requires_grad) +
               sum(p.numel() for p in head.parameters()  if p.requires_grad))
    with torch.no_grad():
        for _ in range(5): head(model(dummy, pretrain=False))
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): head(model(dummy, pretrain=False))
    mem = torch.cuda.max_memory_allocated() / 1024**2
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    times = []
    with torch.no_grad():
        for _ in range(n_measure):
            torch.cuda.synchronize(); s_ev.record()
            head(model(dummy, pretrain=False))
            e_ev.record(); torch.cuda.synchronize()
            times.append(s_ev.elapsed_time(e_ev))
    return total_p, mem, float(np.mean(times))

params, mem_mb, t_ms = measure_efficiency(model, head)
C_bas  = CONFIG['channels']['bas']
C_resp = CONFIG['channels']['respiratory']
print('='*56)
print('EFFICIENCY ANALYSIS — MCS-Sleep')
print('='*56)
print(f'{"Parameters":<30} {params/1e6:>10.3f} M')
print(f'{"SleepFM pool complexity":<30} {"O(C^2)":>10}  (O('+str(C_bas**2)+') BAS, O('+str(C_resp**2)+') Resp)')
print(f'{"MCS-Sleep pool (CoTAR)":<30} {"O(C)":>10}  (O('+str(C_bas)+') BAS, O('+str(C_resp)+') Resp)')
print(f'{"Cross-source complexity":<30} {"O(M^2)=O(16)":>10}  (4 modalities)')
print(f'{"Peak GPU memory (MB)":<30} {mem_mb:>10.1f}')
print(f'{"Mean inference ms/batch":<30} {t_ms:>10.1f}')
print('='*56)
""")


code("""
# SECTION 17 — Cross-Source Attention Heatmap
# Source: MCS-Sleep PPT Slide 8 — interpretability experiment
# FIX: use pretrain=False (cleaner, avoids BatchNorm in proj head eval mode)

model.eval()
attn_accum = []
with torch.no_grad():
    for mb, _ in test_ft_loader:
        md = {k: v.to(DEVICE) for k, v in mb.items()}
        with torch.amp.autocast('cuda'):
            model(md, pretrain=False)   # cross_source runs in both modes
        aw = model.cross_source.last_attn_weights
        if aw is not None:
            attn_accum.append(aw.float().cpu().numpy())
        if len(attn_accum) >= 25: break

mean_attn = np.concatenate(attn_accum, 0).mean(0)   # (4,4)
lbs_hm = ['Brain\\n(BAS)', 'Heart\\n(ECG)', 'Muscle\\n(EMG)', 'Brainstem\\n(Resp)']
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(mean_attn, annot=True, fmt='.3f', cmap='Blues',
            xticklabels=lbs_hm, yticklabels=lbs_hm, ax=ax)
ax.set_title('Cross-Source Attention Heatmap\\n(MCS-Sleep PPT Slide 8 — avg over test set)')
ax.set_ylabel('Query'); ax.set_xlabel('Key')
plt.tight_layout()
plt.savefig('/content/cross_source_attn_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

print('Mean attention matrix (row=query, col=key):')
print(np.round(mean_attn, 3))
print()
print('Expected physiological patterns (PPT Slide 8):')
print('  Brain <-> Brainstem: HIGH  (respiratory drive / sleep apnea)')
print('  Brain <-> Heart:     MED   (autonomic regulation / HRV)')
print('  Brainstem <-> Muscle: MED  (REM atonia / Parkinsons risk)')
""")

code("""
# SECTION 18 — Training Curves and Final Summary
import pandas as pd

fig, axes = plt.subplots(1, 3, figsize=(15,4))
axes[0].plot(train_losses_pt, c='steelblue', label='Train')
axes[0].plot(val_losses_pt,   c='orange',    label='Val')
axes[0].set_title('Pretrain LOO-CL Loss'); axes[0].set_xlabel('Epoch')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(train_losses_ft, c='steelblue', label='Train')
axes[1].plot(val_losses_ft,   c='orange',    label='Val')
axes[1].set_title('Finetune CE Loss'); axes[1].set_xlabel('Epoch')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

axes[2].plot([a*100 for a in train_accs_ft], c='steelblue', label='Train')
axes[2].plot([a*100 for a in val_accs_ft],   c='orange',    label='Val')
axes[2].axhline(95, color='red', ls='--', lw=1.5, label='95% target')
axes[2].set_title('Finetune Accuracy'); axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Accuracy (%)')
axes[2].legend(); axes[2].grid(True, alpha=0.3)
plt.suptitle('MCS-Sleep Training Summary', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('/content/training_curves.png', dpi=150); plt.show()

df = pd.DataFrame({'F1': list(f1_per) + [macro_f1]},
                   index=CONFIG['stage_names'] + ['Macro F1']).round(4)
print()
print('='*56)
print('FINAL RESULTS — MCS-Sleep on ISRUC-Sleep')
print('='*56)
print(df.to_string())
print(f'\\nOverall Accuracy : {acc*100:.2f}%')
print(f'Macro F1         : {macro_f1:.4f}')
print(f'Parameters       : {params/1e6:.3f} M')
print(f'Channel pool     : O(C)  (CoTAR vs O(C^2) SleepFM baseline)')
print(f'Cross-source     : O(16) (4x4 attention over 4 modalities)')
print('='*56)

print('\\nSaved files:')
for fp_ in [PRETRAIN_CKPT, FINETUNE_CKPT,
            '/content/pretrain_curve.png', '/content/training_curves.png',
            '/content/confusion_matrix.png', '/content/cross_source_attn_heatmap.png']:
    print(f'  {"ok" if os.path.exists(fp_) else "MISSING"} {fp_}')
""")

code("""
# SECTION 19 — Save / Load Checkpoint Utilities
# Reusable helpers for resuming training or exporting

def save_checkpoint(model, optimizer, epoch, metric, path):
    \"\"\"Save model + optimizer state with metadata.\"\"\"
    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metric': metric, 'config': CONFIG}, path)
    print(f'Checkpoint saved: {path}')

def load_checkpoint(model, optimizer, path):
    \"\"\"Load model + optimizer state. Returns (epoch, metric).\"\"\"
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    print(f'Loaded: {path}  epoch={ckpt["epoch"]}  metric={ckpt["metric"]:.4f}')
    return ckpt['epoch'], ckpt['metric']

print('save_checkpoint / load_checkpoint ready.')
""")

md(
    "## SECTION 20 - Real Data Notes\n"
    "To scale to MESA/MrOS/SHHS:\n"
    "1. Update CONFIG channels+ch_idx for each dataset layout\n"
    "2. Update resample_up/down for actual source fs\n"
    "3. Replace StagingHead with DiseasePredictionHead (6 diseases)\n"
    "4. Everything else UNCHANGED: CNN, CoTAR, CrossSource, TemporalTx\n"
)

nb.cells = cells
with open('/home/user/MCS_Sleep/MCS_Sleep.ipynb', 'w') as f:
    nbformat.write(nb, f)
print('Notebook written: MCS_Sleep.ipynb')
