import os
from pathlib import Path

# Base Directory of the Project
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder Structure Configuration
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

MODELS_DIR = BASE_DIR / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
SAVED_ENCODERS_DIR = MODELS_DIR / "saved_encoders"

REPORTS_DIR = BASE_DIR / "reports"
LOG_FILE = REPORTS_DIR / "fraud_detection.log"

# ============================================================
# DATASET PATH — creditcard.csv (Kaggle Credit Card Fraud)
# ============================================================
DEFAULT_DATA_PATH = RAW_DATA_DIR / "creditcard.csv" / "creditcard.csv"

# ============================================================
# DATASET COLUMN SETTINGS
# Dataset: Kaggle Credit Card Fraud Detection
# 284,807 transactions | 492 fraud cases (0.17%)
# Features: Time, V1-V28 (PCA anonymized), Amount
# Target:   Class (0 = Legitimate, 1 = Fraud)
# ============================================================
TARGET_COLUMN = "Class"

# No timestamp string column — Time is numeric seconds elapsed
TIMESTAMP_COLUMN = None

# No categorical columns — ALL features are numerical in this dataset
CATEGORICAL_COLUMNS = []

# All 30 features are numerical
NUMERICAL_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8", "V9", "V10", "V11", "V12", "V13", "V14",
    "V15", "V16", "V17", "V18", "V19", "V20", "V21",
    "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]

# ============================================================
# PREPROCESSING SETTINGS
# ============================================================
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================================
# GAN (CTGAN / Fallback PyTorch) SETTINGS
# High imbalance (0.17%) — generate enough synthetic fraud
# ============================================================
GAN_EPOCHS = 10           # Increase for better quality synthetic data
GAN_BATCH_SIZE = 500
GAN_SAMPLE_MULTIPLIER = 10  # 492 fraud * 10 = ~4920 synthetic records

# ============================================================
# XGBoost Hyperparameter Tuning Grid
# scale_pos_weight handles 1:578 imbalance
# ============================================================
XGB_PARAM_GRID = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'scale_pos_weight': [50, 100, 200]  # ~284315/492 ≈ 578, tuning around that
}

# ============================================================
# ISOLATION FOREST SETTINGS
# contamination = fraud ratio in dataset ≈ 0.0017
# ============================================================
IFOREST_N_ESTIMATORS = 100
IFOREST_CONTAMINATION = 0.002   # Very low — dataset is highly skewed

# ============================================================
# HYBRID DECISION LOGIC CONFIGURATION
# ============================================================
# Fusion options: "OR", "WEIGHTED"
HYBRID_STRATEGY = "OR"
XGB_PROB_THRESHOLD = 0.3        # Lower threshold to maximize recall
IF_ANOMALY_SCORE_THRESHOLD = 0.6
WEIGHT_XGB = 0.75
WEIGHT_IF = 0.25
HYBRID_COMBINED_THRESHOLD = 0.4

