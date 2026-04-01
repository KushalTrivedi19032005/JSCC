"""
Configuration for the JSCC Semantic Communication Model.
All hyper-parameters strictly follow the paper specifications.
"""

import os

# ──────────────────────────── Dataset Paths ────────────────────────────
# Point these to the actual dataset directories on your machine.
# Flickr2K: 2,650 high-quality 2K images  (training)
# DIV2K  : images 0801-0900               (testing)
FLICKR2K_DIR = os.getenv("FLICKR2K_DIR", r"C:\\Users\\kusha\\WCT\\Flickr2K.zip")
DIV2K_DIR    = os.getenv("DIV2K_DIR",    r"C:\\Users\\kusha\\WCT\\Div2K.zip")

# ──────────────────────────── Model Architecture ───────────────────────
M            = 4       # Number of DSIE modules
DIM          = 90      # Model / feature dimension (number of channels)
NUM_HEADS    = 6       # α – attention heads in W-MSA / SW-MSA
WINDOW_SIZE  = 8       # β – window size for Swin Transformer
MLP_RATIO    = 2       # η – MLP hidden-layer width multiplier
NUM_STB      = 6       # L – Swin Transformer Blocks per DSIE
C_IMG        = 3       # Image colour channels (RGB)

# Bandwidth compression ratio  R = k / (H * W * C)
# k is the number of complex symbols transmitted
R            = 1 / 6

# Resolution scaler  τ = 2^n, where n is a positive integer (1 → same res)
TAU          = 1       # Change to 2 or 4 for super-resolution

# ──────────────────────────── Training ─────────────────────────────────
IMG_SIZE     = 128     # Training patch size (must be divisible by WINDOW_SIZE)
BATCH_TRAIN  = 16      # Training batch size
BATCH_VAL    = 4       # Validation / test batch size
EPOCHS       = 700
LR           = 1e-3    # Adam learning rate
SNR_LOW      = 0       # Min SNR (dB) for uniform sampling during training
SNR_HIGH     = 12      # Max SNR (dB)

# Channel type: "awgn" or "fading"
CHANNEL_TYPE = "awgn"

# ──────────────────────────── Logging / Checkpointing ──────────────────
LOG_DIR      = os.path.join(os.path.dirname(__file__), "runs")
CKPT_DIR     = os.path.join(os.path.dirname(__file__), "checkpoints")
SAVE_EVERY   = 50      # Save checkpoint every N epochs
EVAL_EVERY   = 10      # Evaluate on test set every N epochs
NUM_WORKERS  = 4       # DataLoader workers
