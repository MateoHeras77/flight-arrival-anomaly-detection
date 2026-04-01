"""
Central configuration for the anomaly detection pipeline.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "output"

# ── Data generation ────────────────────────────────────────────────────────────

START_DATE = "2022-01-01"
END_DATE = "2024-12-31"
BASE_DAILY_FLIGHTS = 450
N_DISRUPTION_EVENTS = 25
SEED = 42

# ── Isolation Forest ──────────────────────────────────────────────────────────

IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS = 300

# ── LSTM Autoencoder ──────────────────────────────────────────────────────────

LSTM_SEQ_LENGTH = 14
LSTM_HIDDEN_DIM = 64
LSTM_N_LAYERS = 2
LSTM_EPOCHS = 80
LSTM_BATCH_SIZE = 32
LSTM_LR = 1e-3
LSTM_THRESHOLD_PERCENTILE = 95.0
