"""
GNN-ProtoNet Configuration
--------------------------
Central config for all hyperparameters, paths, and EEG-domain constants.

Note: keeping EEG settings in one place makes ablations easier —
change TOP_K or K_SHOTS here and every module picks it up automatically.
"""

import os
from pathlib import Path
import torch

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).parent.parent
DATA_RAW      = PROJECT_ROOT / "data" / "raw"
DATA_PROC     = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR   = PROJECT_ROOT / "results"

for _p in [DATA_RAW, DATA_PROC, RESULTS_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

# ── EEG channel template (32-ch 10-20, same as MCPNet for fair comparison) ────
CANONICAL_CHANNELS = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
    'FT7', 'FC3', 'FCz', 'FC4', 'FT8',
    'T7',  'C3',  'Cz',  'C4',  'T8',
    'TP7', 'CP3', 'CPz', 'CP4', 'TP8',
    'P7',  'P3',  'Pz',  'P4',  'P8',
    'O1',  'Oz',  'O2',
    'F9',  'F10',
]
N_ELECTRODES = len(CANONICAL_CHANNELS)   # 32

# kept COMMON_CHANNELS as alias so old import paths don't break
COMMON_CHANNELS = CANONICAL_CHANNELS

# ── Frequency bands ────────────────────────────────────────────────────────────
FREQ_BANDS = {
    'delta': (0.5,  4.0),
    'theta': (4.0,  8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 50.0),
}
N_BANDS = len(FREQ_BANDS)

# ── Preprocessing ──────────────────────────────────────────────────────────────
TARGET_SFREQ    = 500       # resample all datasets to 500 Hz
BANDPASS_LOW    = 0.5
BANDPASS_HIGH   = 50.0
NOTCH_FREQS     = [50.0, 60.0]
EPOCH_DURATION  = 1.0       # seconds per epoch (non-overlapping)

# ── OpenNeuro datasets ─────────────────────────────────────────────────────────
DATASETS = {
    'UC': {
        'openneuro_id':  'ds003490',
        'native_sfreq':  512,
        'n_pd':  15,
        'n_hc':  16,
    },
    'UNM': {
        'openneuro_id':  'ds002778',
        'native_sfreq':  500,
        'n_pd':  14,
        'n_hc':  14,
    },
    'Iowa': {
        'openneuro_id':  'ds004584',
        'native_sfreq':  500,
        'n_pd':  14,
        'n_hc':  14,
    },
}

# ── Node features ──────────────────────────────────────────────────────────────
# Layout: [PSD×5 | time-domain×4 | Hjorth×3 | SampEn×1] = 13 dims per electrode
FEAT_PSD_DIM      = N_BANDS          # 5
FEAT_TD_DIM       = 4                # mean, std, skew, kurtosis
FEAT_HJORTH_DIM   = 3                # activity, mobility, complexity
FEAT_SAMPEN_DIM   = 1
N_NODE_FEATURES   = FEAT_PSD_DIM + FEAT_TD_DIM + FEAT_HJORTH_DIM + FEAT_SAMPEN_DIM  # 13

# ── Graph construction ─────────────────────────────────────────────────────────
GRAPH_TOPK         = 8      # top-k neighbors per electrode (sparsification)
USE_PLV_EDGE_ATTR  = False  # store per-band PLV as multi-dim edge attr?

# ── GNN encoder ───────────────────────────────────────────────────────────────
ENCODER_TYPE   = 'gat'      # 'gat' | 'gcn'
GAT_HEADS      = [4, 4, 1]  # attention heads per layer
GAT_HIDDEN_DIM = 64
GCN_HIDDEN_DIM = 256
N_GNN_LAYERS   = 3
DROPOUT_RATE   = 0.3
EMBED_DIM      = 128        # final graph-level embedding size

# ── Few-shot ───────────────────────────────────────────────────────────────────
N_WAY             = 2       # binary: PD vs HC
K_SHOTS           = [1, 5, 10, 20]
N_QUERY_PER_CLASS = 15
N_TRAIN_EPISODES  = 100
N_TEST_EPISODES   = 50
PROTO_CAL_WEIGHT  = 0.5     # α in: calibrated = α·proto + (1-α)·subject_mean

# ── Training ───────────────────────────────────────────────────────────────────
LR              = 1e-3
N_EPOCHS        = 50
LR_STEP         = 20
LR_GAMMA        = 0.5
GRAD_CLIP_NORM  = 5.0

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Backwards-compat aliases (used by older modules) ──────────────────────────
TOP_K                = GRAPH_TOPK
N_CHANNELS           = N_ELECTRODES
EMBEDDING_DIM        = EMBED_DIM
CALIBRATION_ALPHA    = PROTO_CAL_WEIGHT
GAT_HEADS_CFG        = GAT_HEADS
GAT_HIDDEN           = GAT_HIDDEN_DIM
GCN_HIDDEN           = GCN_HIDDEN_DIM
DROPOUT              = DROPOUT_RATE
N_QUERY              = N_QUERY_PER_CLASS
N_EPISODES_TRAIN     = N_TRAIN_EPISODES
LEARNING_RATE        = LR
N_TRAIN_EPOCHS       = N_EPOCHS
SCHEDULER_STEP       = LR_STEP
SCHEDULER_GAMMA      = LR_GAMMA
