# AI-Based Financial Fraud Detection System (Hybrid & Explainable)

An end-to-end, production-style Financial Fraud Detection System. This system implements a hybrid framework that fuses supervised classification (XGBoost) for known fraud patterns with unsupervised anomaly detection (Isolation Forest) for unseen or zero-day fraud signatures. It addresses high class imbalance using Generative Adversarial Networks (CTGAN) to synthesize realistic minority class fraud transactions. Finally, the system leverages SHAP (Explainable AI) to explain predictions at both global and local transaction levels, wrapped in a high-fidelity Streamlit UI.

---

## 🏗️ Architecture & Decision Logic

```mermaid
graph TD
    A[Raw Ingestion CSV] --> B[Data Validation & Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Train-Test Split]
    D -->|Training Set| E[Minority Class GAN Synthesis]
    E --> F[Train Balanced XGBoost Supervised]
    D -->|Training Set| G[Train Isolation Forest Unsupervised]
    F -->|Fraud Probabilities| H[Hybrid Decision Fusion Logic]
    G -->|Anomaly Scores| H
    H -->|Threshold Optimizer| I[Persistence & Evaluation Reports]
    J[Inference Request] --> K[Fitted Preprocessing & Feature Engineering]
    K --> L[Model Inference: XGBoost & IForest]
    L --> M[Fused Hybrid Classification]
    M --> N[Local Explainability SHAP Waterfall]
```

1. **Supervised Classifier (XGBoost):** Trained on a training set balanced via GANs. Optimizes hyper-parameters to maximize average precision (PR-AUC) for class-imbalanced transactions.
2. **Unsupervised Outlier (Isolation Forest):** Fits on the natural distribution of training data. Captures unknown fraud behaviors that deviate from normal ledger records.
3. **Hybrid Decision Fusion:** Decision-level fusion:
   - **OR Gate:** Triggers an alert if XGBoost probability exceeds a tuned threshold $T_{xgb}$ OR if the Isolation Forest anomaly score exceeds $T_{anomaly}$. This maximizes recall of high-risk transactions while keeping false positives controlled.
   - **Weighted Fusion:** Computes a weighted sum: $Score = w_1 \cdot P_{xgb} + w_2 \cdot S_{anomaly}$, flagging transactions exceeding a combined threshold.
4. **Synthetic Balancing (CTGAN):** Leverages a conditional GAN to train on fraud instances, producing high-fidelity synthetic transactions, which are injected solely into the training split to prevent label leakage.

---

## 📂 Folder Structure

```
fraud_detection_project/
│
├── data/
│   ├── raw/               # Location for raw transaction files
│   ├── processed/         # Location for scaled/imputed files
│   └── synthetic/         # Persisted GAN synthetic datasets
│
├── models/
│   ├── trained/           # Serialized XGBoost, IForest, and hybrid configs
│   └── saved_encoders/    # Serialized LabelEncoders, Imputers, and Scalers
│
├── src/
│   ├── config.py              # Constants, hyperparameter grids, and paths
│   ├── data_loader.py         # CSV file validation and profiling reports
│   ├── preprocessing.py       # Data cleaning, imputation, scaling, label encoding
│   ├── feature_engineering.py  # Behavioral, statistical, and time-based feature extraction
│   ├── gan_generator.py       # CTGAN and PyTorch tabular GAN fallback models
│   ├── xgboost_model.py       # XGBoost classifier hyperparameter optimization
│   ├── anomaly_detection.py   # Isolation Forest anomaly score normalization
│   ├── hybrid_logic.py        # Fusing models and threshold grid-searches
│   ├── explainability.py      # SHAP global and local waterfall/force explainers
│   ├── evaluation.py          # Heatmaps, ROC/PR curves, and classifications
│   ├── prediction.py          # Unified production inference wrapper
│   ├── utils.py               # Serializers and directory bootstrappers
│   └── logging_config.py      # Log streams configuration
│
├── streamlit_app/
│   └── app.py             # Professional dark-theme Dashboard UI
│
├── notebooks/             # Scratch work/exploratory notebooks
├── reports/               # Diagnostic log files, validation plots, text reports
│
├── requirements.txt       # Pinpoint package requirements
├── generate_sample_data.py# Script to generate dummy transaction dataset
├── train.py               # End-to-end model pipeline orchestrator
├── predict.py             # CLI transaction inference script
├── README.md              # Documentation
└── .gitignore             # Git exclusions
```

---

## ⚙️ Installation & Setup

1. **Clone or locate** this project in your workspace.
2. **Create a virtual environment (Recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Unix/macOS:
   source venv/bin/activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running the System

### Step 1: Ingest Dataset
Place your transaction dataset inside the `data/raw/` directory.
*(Note: If no dataset is supplied, the system will automatically run the `generate_sample_data.py` script to build a high-fidelity credit transactions dataset at `data/raw/sample_transactions.csv` so the project works out-of-the-box.)*

### Step 2: Train the Pipeline
To run the entire preprocessing, feature engineering, GAN generation, dual-model training, hybrid tuning, and evaluation:
```bash
python train.py
```
This generates:
- Scale estimators and encoders in `models/saved_encoders/`.
- XGBoost, Isolation Forest models, and decision thresholds in `models/trained/`.
- ROC curves, Confusion Matrix heatmaps, and log file reports in `reports/`.

### Step 3: Launch the Streamlit Dashboard
```bash
streamlit run streamlit_app/app.py
```
Open the local URL displayed (default: `http://localhost:8501`) in your browser to interact with:
- Visual insights on raw dataset and fraud spreads.
- Performance scores and model validation curves.
- Manual entry interface with interactive gauges.
- SHAP local explanation waterfall and tabular feature contribution logs.
- Live system logs for pipeline diagnostics.

### Step 4: Batch/CLI Predictions
To run predictions directly from the command line on individual transactions or batch files:
- **For a single transaction (JSON format):**
  ```bash
  python predict.py --transaction "{\"amount\": 350.0, \"category\": \"travel\", \"merchant\": \"Merchant_A\", \"card_present\": 0, \"distance_from_home\": 120.0, \"old_balance\": 1000.0, \"new_balance\": 650.0, \"device_id\": \"Device_1\"}"
  ```
- **For a batch input CSV file:**
  ```bash
  python predict.py --file data/raw/sample_transactions.csv --output reports/batch_predictions.csv
  ```

---

## 📊 Core Features Implemented

*   **CTGAN Synthesizer:** Trains only on minority records, boosting training samples with synthetic data and plotting comparison distributions in `reports/gan_distribution_comparison.png`.
*   **Fallback PyTorch GAN:** Included automatically to support machines where the `ctgan` library fails to compile due to C++ compilation environments.
*   **Dual-Engine Decisioning:** XGBoost probabilities and Isolation Forest scores are normalized and combined. Optimal values are chosen via validation searches.
*   **Explainable AI (SHAP):** Renders individual contribution waterfalls for each predictor run.
*   **Diagnostic Logging:** Persists comprehensive system-level messages in `reports/fraud_detection.log`, readable directly in the UI.
