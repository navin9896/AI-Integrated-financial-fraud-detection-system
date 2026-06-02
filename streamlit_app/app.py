import streamlit as st
import pandas as pd
import numpy as np
import os
import subprocess
import sys
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Add project root to path to resolve src imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.prediction import FraudPredictionPipeline
from src.explainability import FraudExplainer

# Set page config
st.set_page_config(
    page_title="AI Financial Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Dark Theme CSS Injection
st.markdown("""
<style>
    /* Main Background and Text colors */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 600;
    }
    
    /* Gradient headers */
    .gradient-text {
        background: linear-gradient(90deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    /* Metrics blocks */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #58a6ff;
    }
    
    div[data-testid="stMetricLabel"] {
        color: #8b949e !important;
        font-size: 0.95rem;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }
    
    /* Buttons styling */
    .stButton>button {
        background: linear-gradient(135deg, #1f6feb 0%, #094cb5 100%);
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1.8rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #388bfd 0%, #1f6feb 100%);
        box-shadow: 0px 4px 15px rgba(56, 139, 253, 0.4);
        transform: translateY(-2px);
    }
    
    /* Custom status cards */
    .card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .card-fraud {
        border-left: 5px solid #ff7b72;
    }
    
    .card-legit {
        border-left: 5px solid #56d364;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models are trained
def are_models_trained() -> bool:
    xgb_path = config.TRAINED_MODELS_DIR / "xgboost_model.joblib"
    iforest_path = config.TRAINED_MODELS_DIR / "isolation_forest.joblib"
    encoders_path = config.SAVED_ENCODERS_DIR / "encoders.joblib"
    return xgb_path.exists() and iforest_path.exists() and encoders_path.exists()

# Initialize prediction pipeline (cached to prevent reloading models on every interaction)
@st.cache_resource
def get_prediction_pipeline():
    pipeline = FraudPredictionPipeline()
    pipeline.load_pipeline()
    return pipeline

# Function to run model training
def run_training():
    with st.spinner("🔄 Executing pipeline training (Preprocessing, CTGAN, XGBoost Tuning, Evaluation)..."):
        # Run train.py as a subprocess to capture terminal logs
        result = subprocess.run([sys.executable, "train.py"], capture_output=True, text=True)
        if result.returncode == 0:
            st.success("🎉 Model Pipeline Trained and Persisted Successfully!")
            st.cache_resource.clear() # Clear caches to force reloading
            return True
        else:
            st.error("❌ Model training failed. Check logs below.")
            st.code(result.stderr)
            return False

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.markdown("<h2 style='text-align: center;'>🛡️ Antigravity Fraud</h2>", unsafe_allow_html=True)
st.sidebar.write("---")

# Navigation Menu
nav_selection = st.sidebar.radio(
    "Navigation System",
    ["📊 Dashboard Overview", "📈 Model Performance", "🔍 Transaction Predictor", "📜 Live System Logs"]
)

st.sidebar.write("---")

# Pipeline Status Check
st.sidebar.subheader("System Status")
models_ready = are_models_trained()

if models_ready:
    st.sidebar.success("✅ Models Loaded & Active")
    # Quick info
    st.sidebar.info(f"Supervised Threshold: `{config.XGB_PROB_THRESHOLD}`\n\nAnomaly Threshold: `{config.IF_ANOMALY_SCORE_THRESHOLD}`")
else:
    st.sidebar.warning("⚠️ Models Not Trained")
    if st.sidebar.button("🚀 Train Model Pipeline"):
        if run_training():
            st.rerun()

# Default dataset load
@st.cache_data
def load_default_data():
    if config.DEFAULT_DATA_PATH.exists():
        return pd.read_csv(config.DEFAULT_DATA_PATH)
    return None

# ==========================================
# MAIN PAGE
# ==========================================

# HEADER
st.markdown("<div class='gradient-text'>Hybrid Financial Fraud Detection System</div>", unsafe_allow_html=True)
st.markdown("---")

# 📊 DASHBOARD OVERVIEW
if nav_selection == "📊 Dashboard Overview":
    st.subheader("Data Analysis & Ingestion Dashboard")
    
    # SECTION 1: Upload Dataset
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Upload CSV Transaction Dataset", type=["csv"])
    
    with col2:
        st.write("")
        st.write("")
        use_sample = st.checkbox("Use default sample dataset", value=True)
        
    df_raw = None
    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"Successfully uploaded: {uploaded_file.name}")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
    elif use_sample:
        df_raw = load_default_data()
        if df_raw is not None:
            st.success("Loaded default dataset: data/raw/sample_transactions.csv")
        else:
            st.warning("Default sample dataset not found. Please click 'Train Model Pipeline' in the sidebar to generate it.")
            
    if df_raw is not None:
        # SECTION 2: Dataset Overview
        st.write("### Dataset Profiling & Overview")
        
        # Display Key KPIs in columns
        total_rows = len(df_raw)
        total_cols = len(df_raw.columns)
        
        if config.TARGET_COLUMN in df_raw.columns:
            fraud_count = int(df_raw[config.TARGET_COLUMN].sum())
            fraud_pct = (fraud_count / total_rows) * 100
            legit_count = total_rows - fraud_count
        else:
            fraud_count = "N/A"
            fraud_pct = 0.0
            legit_count = "N/A"
            
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total Records", f"{total_rows:,}")
        kpi2.metric("Total Features", f"{total_cols}")
        kpi3.metric("Fraud Records Detected", f"{fraud_count}")
        kpi4.metric("Class Imbalance (Fraud %)", f"{fraud_pct:.3f}%")
        
        # SECTION 3: Visualizations
        st.write("---")
        st.write("### Interactive Transaction Visualizations")
        
        vis_col1, vis_col2 = st.columns(2)
        
        with vis_col1:
            # Category vs Fraud count (Interactive Bar)
            if "category" in df_raw.columns and config.TARGET_COLUMN in df_raw.columns:
                cat_df = df_raw.groupby(["category", config.TARGET_COLUMN]).size().reset_index(name="counts")
                cat_df[config.TARGET_COLUMN] = cat_df[config.TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})
                
                fig_cat = px.bar(
                    cat_df, 
                    x="category", 
                    y="counts", 
                    color=config.TARGET_COLUMN,
                    barmode="group",
                    title="Transaction Volumes by Category",
                    color_discrete_map={"Legitimate": "#1f6feb", "Fraudulent": "#ff7b72"},
                    template="plotly_dark"
                )
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("Visualizations require 'category' and target column to generate count charts.")
                
        with vis_col2:
            # Amount Distribution (Histogram)
            if "amount" in df_raw.columns:
                # Filter out extreme values for plotting readability
                q_99 = df_raw["amount"].quantile(0.99)
                plot_df = df_raw[df_raw["amount"] <= q_99].copy()
                
                if config.TARGET_COLUMN in plot_df.columns:
                    plot_df[config.TARGET_COLUMN] = plot_df[config.TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})
                    
                    fig_hist = px.histogram(
                        plot_df, 
                        x="amount", 
                        color=config.TARGET_COLUMN,
                        nbins=50,
                        barmode="overlay",
                        title="Transaction Amounts Distribution (Capped at 99th Percentile)",
                        color_discrete_map={"Legitimate": "#1f6feb", "Fraudulent": "#ff7b72"},
                        marginal="box",
                        template="plotly_dark"
                    )
                else:
                    fig_hist = px.histogram(
                        plot_df, 
                        x="amount", 
                        nbins=50, 
                        title="Transaction Amounts Distribution",
                        template="plotly_dark"
                    )
                st.plotly_chart(fig_hist, use_container_width=True)
                
        # Scatter Plot - Distance vs Amount
        if "distance_from_home" in df_raw.columns and "amount" in df_raw.columns and config.TARGET_COLUMN in df_raw.columns:
            st.write("#### Behavioral Scatter Profile: Amount vs Distance from Home")
            scatter_df = df_raw.sample(min(2000, len(df_raw)), random_state=42).copy()
            scatter_df[config.TARGET_COLUMN] = scatter_df[config.TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})
            
            fig_scatter = px.scatter(
                scatter_df, 
                x="distance_from_home", 
                y="amount", 
                color=config.TARGET_COLUMN,
                size="amount",
                hover_data=["category", "merchant"],
                color_discrete_map={"Legitimate": "#1f6feb", "Fraudulent": "#ff7b72"},
                title="Geographic vs Financial Scatter Matrix (Sampled 2000 records)",
                template="plotly_dark"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        # Display raw sample data
        st.write("#### Data Sample Preview")
        st.dataframe(df_raw.head(10), use_container_width=True)
        
    else:
        st.info("📥 Please upload a CSV dataset or check the box to load the default generated sample data.")

# 📈 MODEL PERFORMANCE
elif nav_selection == "📈 Model Performance":
    st.subheader("Model Validation & Metrics Dashboard")
    
    if not models_ready:
        st.warning("⚠️ System models are not trained yet. Please train models using the sidebar command.")
    else:
        # Load and display performance metrics
        metrics_file = config.REPORTS_DIR / "evaluation_report.txt"
        
        # Read F1, Precision, Recall from the text report
        precision, recall, f1, roc_auc, pr_auc = 0.0, 0.0, 0.0, 0.0, 0.0
        
        if metrics_file.exists():
            with open(metrics_file, "r") as f:
                lines = f.readlines()
                for line in lines:
                    if "Precision:" in line:
                        precision = float(line.split()[1])
                    elif "Recall:" in line:
                        recall = float(line.split()[1])
                    elif "F1-Score:" in line:
                        f1 = float(line.split()[1])
                    elif "ROC-AUC:" in line:
                        roc_auc = float(line.split()[1])
                    elif "PR-AUC:" in line:
                        pr_auc = float(line.split()[1])
                        
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        m_col1.metric("Precision Score", f"{precision:.4f}")
        m_col2.metric("Recall (Sensitivity)", f"{recall:.4f}")
        m_col3.metric("F1-Score", f"{f1:.4f}")
        m_col4.metric("ROC-AUC Score", f"{roc_auc:.4f}")
        m_col5.metric("PR-AUC Score", f"{pr_auc:.4f}")
        
        st.write("---")
        
        st.write("### Evaluation Curves & Plots")
        plot_col1, plot_col2 = st.columns(2)
        
        # Display Saved plots from evaluation phase
        cm_path = config.REPORTS_DIR / "confusion_matrix.png"
        curves_path = config.REPORTS_DIR / "roc_pr_curves.png"
        
        with plot_col1:
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion Matrix Heatmap", use_container_width=True)
            else:
                st.info("Confusion matrix plot not found. Re-run training.")
                
        with plot_col2:
            if curves_path.exists():
                st.image(str(curves_path), caption="ROC & Precision-Recall Curves", use_container_width=True)
            else:
                st.info("ROC & PR curves plot not found. Re-run training.")
                
        st.write("---")
        
        # SHAP Global Importance Plot
        st.write("### Explainable AI: Global Feature Importance (SHAP)")
        shap_path = config.REPORTS_DIR / "shap_global_summary.png"
        if shap_path.exists():
            st.image(str(shap_path), caption="SHAP Summary Plot (Trained Supervised Classifier)", use_container_width=True)
        else:
            st.info("SHAP global plot not found. Click Train Models in the sidebar to generate.")
            
        # Display Text Report
        st.write("### Classification Report Log Details")
        if metrics_file.exists():
            with open(metrics_file, "r") as f:
                report_txt = f.read()
            st.text_area("Persisted Evaluation Summary Log", report_txt, height=300)

# 🔍 TRANSACTION PREDICTOR
elif nav_selection == "🔍 Transaction Predictor":
    st.subheader("Real-Time Prediction Interface")
    
    if not models_ready:
        st.warning("⚠️ System models are not trained yet. Please train models using the sidebar command.")
    else:
        pipeline = get_prediction_pipeline()
        
        st.write("Enter the transaction attributes below to predict the probability of fraud and anomaly scores.")
        
        # Manual Form Inputs
        with st.form("manual_predict_form"):
            input_col1, input_col2, input_col3 = st.columns(3)
            
            with input_col1:
                amount = st.number_input("Transaction Amount ($)", min_value=0.01, max_value=100000.0, value=75.0, step=1.0)
                distance = st.number_input("Distance from home (miles)", min_value=0.0, max_value=10000.0, value=8.5, step=0.5)
                card_present = st.selectbox("Card Present at transaction?", [1, 0], format_func=lambda x: "Yes (In-Store)" if x == 1 else "No (Online/CNP)")
                
            with input_col2:
                category = st.selectbox("Transaction Category", ["shopping", "entertainment", "food", "travel", "utilities", "healthcare"])
                merchant = st.selectbox("Merchant Code", [f"Merchant_{chr(65 + i)}" for i in range(15)])
                device_id = st.selectbox("User Device Signature", [f"Device_{i}" for i in range(10)])
                
            with input_col3:
                old_balance = st.number_input("Customer Balance Before transaction ($)", min_value=0.0, max_value=1000000.0, value=2500.0, step=10.0)
                new_balance = st.number_input("Customer Balance After transaction ($)", min_value=0.0, max_value=1000000.0, value=2425.0, step=10.0)
                timestamp_str = st.text_input("Timestamp (YYYY-MM-DD HH:MM:SS)", value="2026-05-31 12:00:00")
                
            submit_button = st.form_submit_button("🛡️ Predict Fraud")
            
        if submit_button:
            # Build input dictionary
            tx_data = {
                "timestamp": timestamp_str,
                "amount": amount,
                "category": category,
                "merchant": merchant,
                "card_present": card_present,
                "distance_from_home": distance,
                "old_balance": old_balance,
                "new_balance": new_balance,
                "device_id": device_id
            }
            
            # Predict
            with st.spinner("Processing transaction..."):
                results = pipeline.predict_single(tx_data)
                
            # Displays results in custom HTML box
            is_fraud = results["is_fraud_flag"]
            card_class = "card-fraud" if is_fraud == 1 else "card-legit"
            bg_color = "#3a1d1d" if is_fraud == 1 else "#1b2c1d"
            
            st.markdown(f"""
            <div class="card {card_class}" style="background-color: {bg_color};">
                <h3>Prediction Outcome: {results['prediction']}</h3>
                <p style="font-size: 1.1rem; margin-bottom: 0px;">
                    Risk Profile: <strong>{results['risk_level']}</strong> | Confidence rating: <strong>{results['prediction_confidence']}</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Displays scores in charts/gauges
            res_col1, res_col2, res_col3 = st.columns(3)
            
            # Gauge 1: XGBoost Probability
            with res_col1:
                fig_xgb = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = results["xgb_fraud_probability"] * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "XGBoost Fraud Probability (%)"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#ff7b72" if results["xgb_fraud_probability"] > 0.5 else "#58a6ff"},
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': pipeline.hybrid_logic.xgb_threshold * 100
                        }
                    }
                ))
                fig_xgb.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=250)
                st.plotly_chart(fig_xgb, use_container_width=True)
                
            # Gauge 2: Isolation Forest Anomaly Score
            with res_col2:
                fig_if = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = results["anomaly_score"] * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Anomaly Score (%)"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#ff7b72" if results["anomaly_score"] > 0.6 else "#58a6ff"},
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': pipeline.hybrid_logic.if_threshold * 100
                        }
                    }
                ))
                fig_if.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=250)
                st.plotly_chart(fig_if, use_container_width=True)
                
            # Gauge 3: Combined Risk Score
            with res_col3:
                fig_comb = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = results["combined_risk_score"] * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Combined Risk Score (%)"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#bc8cff"},
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': pipeline.hybrid_logic.combined_threshold * 100
                        }
                    }
                ))
                fig_comb.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=250)
                st.plotly_chart(fig_comb, use_container_width=True)
                
            # Section 6: SHAP Explainability
            st.write("---")
            st.subheader("💡 Explainable AI (SHAP): Why this prediction?")
            
            exp_col1, exp_col2 = st.columns([3, 2])
            
            with exp_col1:
                # Waterfall plot matplotlib render
                st.write("#### Local Feature Impact Waterfall")
                try:
                    # Pass unscaled engineered features
                    eng_features = results["engineered_features"]
                    fig_waterfall = pipeline.explainer.explain_instance_waterfall(eng_features)
                    st.pyplot(fig_waterfall)
                except Exception as e:
                    st.error(f"Failed to generate SHAP Waterfall plot: {str(e)}")
                    
            with exp_col2:
                # Table of feature contributions
                st.write("#### Structured Contributions Table")
                try:
                    df_contribs = pipeline.explainer.get_local_contribution_table(results["engineered_features"])
                    
                    # Highlight positive/negative contributions
                    def color_contributions(val):
                        if isinstance(val, (int, float)):
                            color = '#ff7b72' if val > 0 else '#56d364' if val < 0 else 'inherit'
                            return f'color: {color}'
                        return ''
                    
                    st.dataframe(
                        df_contribs.style.applymap(color_contributions, subset=["SHAP Contribution (Log-Odds)"]),
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Failed to extract contribution table: {str(e)}")

# 📜 LIVE SYSTEM LOGS
elif nav_selection == "📜 Live System Logs":
    st.subheader("Live Pipeline Diagnostics & Logs")
    
    log_path = config.LOG_FILE
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            log_lines = f.readlines()
            
        # Reverse log lines to show newest first, cap at 200 lines
        latest_logs = "".join(log_lines[-200:])
        
        st.write("Showing the latest 200 log entries (auto-refreshes on tab load):")
        st.code(latest_logs, language="text")
        
        # Log refreshing buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🔄 Refresh Logs"):
                st.rerun()
        with col_btn2:
            if st.button("🗑️ Clear Log File"):
                open(log_path, "w", encoding="utf-8").close()
                st.success("Log file cleared.")
                st.rerun()
    else:
        st.info("Log file has not been created yet. Run training to generate logs.")
